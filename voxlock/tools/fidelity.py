#!/usr/bin/env python3
"""Scores numerics choices for the VoxLock engine against the float32 ONNX model.

Each recording runs through `voxlock.core.VoxLock.isolate` (voice sample = the
loudest 3 s of the first 15 s) once with `chunk.onnx` and once per choice with
`reference.Chunk`. The score is the SNR of each output against the ONNX one.

    fidelity.py --snapshot DIR --cache out/fp32 --audio 'krisp/*/*.wav' \
        --choice w8a16:weights=w8,activations=a16 \
        --choice poly:weights=w8,activations=a16,exp=poly
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from reference import Chunk, Numerics, load_safetensors

SR = 16000
_state: dict = {}


def parse_choice(spec: str) -> tuple[str, Numerics]:
    """`name:key=value,...`. `a8=`, `a16=` and `f32=` take `+`-joined layer patterns
    for per-layer activations; `float_weights=` takes them for float32 weights.
    `name:onnx=int8` scores a published ONNX precision instead of the reference,
    `name:bin=PATH` the `voxlock-isolate` engine binary."""
    name, _, body = spec.partition(":")
    num = Numerics()
    if body.startswith(("onnx=", "bin=")):
        return name, num
    for item in filter(None, body.split(",")):
        key, value = item.split("=", 1)
        if key in ("a8", "a16", "f32"):
            num.per_layer.update({pattern: key for pattern in value.split("+")})
        elif key == "float_weights":
            num.float_weights += value.split("+")
        elif value in Numerics.OPTIONS.get(key, ()):
            setattr(num, key, value)
        elif key in Numerics.OPTIONS:
            raise SystemExit(
                f"{key} must be one of {Numerics.OPTIONS[key]}, not {value!r} in {spec!r}"
            )
        else:
            raise SystemExit(f"unknown key {key!r} in {spec!r}")
    return name, num


def make_chunk(spec: str, num: Numerics):
    import onnxruntime as ort
    from voxlock.core import PRECISIONS

    body = spec.partition(":")[2]
    if not body.startswith("onnx="):
        return Chunk(_state["sd"], num)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    chunk_file = PRECISIONS[body.split("=", 1)[1]][1]
    return ort.InferenceSession(
        str(_state["snapshot"] / "onnx" / "v2" / f"{chunk_file}.onnx"), options
    )


def worker_init(snapshot: str) -> None:
    from voxlock.core import VoxLock

    _state["vl"] = VoxLock(Path(snapshot) / "onnx" / "v2", precision="fp32", threads=1)
    _state["onnx_chunk"] = _state["vl"].chunk
    _state["sd"] = load_safetensors(Path(snapshot) / "model.safetensors")
    _state["chunks"] = {}
    _state["snapshot"] = Path(snapshot)


def score(job: tuple[str, str, float, list[str], bool]) -> dict:
    import soundfile as sf
    from voxlock.core import load_audio

    path, cache, seconds, specs, write, against = job
    names = ["onnx-fp32"] + [parse_choice(spec)[0] for spec in specs]

    def written(name: str) -> Path:
        # Beside the recording, under its own stem: two in one folder keep theirs.
        return Path(path).with_name(f"{Path(path).stem}.{name}.wav")

    if write and all(written(n).exists() for n in names):
        return {"file": path}
    vl = _state["vl"]
    x = load_audio(path)[: int(seconds * SR)] if seconds else load_audio(path)
    # Keyed by the recording, the length and the reference model's file, so
    # another snapshot does not read this one's outputs.
    onnx = _state["snapshot"] / "onnx" / "v2"
    model = max((f.stat().st_mtime_ns, f.stat().st_size) for f in onnx.glob("*.onnx"))
    # A digest of the identity, as a long path would pass the name limit.
    identity = f"{Path(path).resolve()}\0{seconds:g}\0{model[0]}\0{model[1]}"
    ref_path = Path(cache) / (
        hashlib.sha256(identity.encode(errors="surrogateescape")).hexdigest() + ".npy"
    )
    if ref_path.exists():
        ref = np.load(ref_path)
    else:
        vl.chunk = _state["onnx_chunk"]
        ref = vl.isolate(x)
        # Published whole: another worker on the same recording reads no part.
        tmp = ref_path.with_name(f"{ref_path.name}.{os.getpid()}.tmp.npy")
        np.save(tmp, ref)
        os.replace(tmp, ref_path)
    if write:
        sf.write(written("onnx-fp32"), ref, SR)
    outputs = {}
    for spec in specs:
        name, num = parse_choice(spec)
        body = spec.partition(":")[2]
        if body.startswith("bin="):
            model = _state["snapshot"] / "model.safetensors"
            run = subprocess.run(
                [body[4:], "--model", str(model)],
                input=x.astype("<f4").tobytes(),
                capture_output=True,
                check=True,
            )
            y = np.frombuffer(run.stdout, "<f4")
        else:
            if spec not in _state["chunks"]:
                _state["chunks"][spec] = make_chunk(spec, num)
            vl.chunk = _state["chunks"][spec]
            y = vl.isolate(x)
        if write:
            sf.write(written(name), y, SR)
        outputs[name] = y
    if against:
        ref = outputs.pop(against)
    out = {"file": path}
    for name, y in outputs.items():
        out[name] = float(
            10 * np.log10((ref**2).sum() / max(((y - ref) ** 2).sum(), 1e-30))
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--snapshot",
        required=True,
        help="Hugging Face snapshot of arbazsiddiqui/voxlock",
    )
    p.add_argument("--audio", required=True, action="append", help="glob of recordings")
    p.add_argument(
        "--cache", required=True, type=Path, help="folder for the float32 ONNX outputs"
    )
    p.add_argument("--choice", required=True, action="append")
    p.add_argument(
        "--seconds",
        type=float,
        default=60,
        help="first seconds of each recording, 0 = all",
    )
    p.add_argument(
        "--limit", type=int, default=0, help="first N recordings per glob, 0 = all"
    )
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--log", type=Path, help="append one JSON line per recording")
    p.add_argument(
        "--against",
        metavar="NAME",
        help="score against this choice instead of chunk.onnx float32",
    )
    p.add_argument(
        "--write",
        action="store_true",
        help="save each output next to its recording as <choice>.wav, skipping recordings that have them all",
    )
    a = p.parse_args()
    files = []
    for pattern in a.audio:
        found = sorted(glob.glob(pattern))
        files += found[: a.limit] if a.limit else found
    # Overlapping globs name a recording once.
    files = list(dict.fromkeys(str(Path(f).resolve()) for f in files))
    if not files:
        raise SystemExit("no recordings match --audio")
    a.cache.mkdir(parents=True, exist_ok=True)
    chosen = [parse_choice(s)[0] for s in a.choice]
    clash = {n for n in chosen if chosen.count(n) > 1} | (
        {"file", "onnx-fp32"} & set(chosen)
    )
    if clash:
        raise SystemExit(
            f"--choice names must be unique and not file or onnx-fp32: {sorted(clash)}"
        )
    names = [n for n in chosen if n != a.against]
    if a.against and len(names) == len(a.choice):
        raise SystemExit(f"--against {a.against}: no such choice")
    rows = []
    # Spawned workers import numpy after this, so each runs one BLAS thread and the pool supplies the parallelism.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        a.jobs, mp_context=spawn, initializer=worker_init, initargs=(a.snapshot,)
    ) as pool:
        for row in pool.map(
            score,
            [(f, str(a.cache), a.seconds, a.choice, a.write, a.against) for f in files],
        ):
            if len(row) == 1:
                continue  # rendered by an earlier run; its scores are in that run's log
            rows.append(row)
            if a.log:
                with open(a.log, "a") as log:
                    log.write(json.dumps(row) + "\n")
    if not rows:
        print("every recording was rendered by an earlier run")
        return
    print(
        f"{len(rows)} recordings, {a.seconds:g} s each; SNR against {a.against or 'chunk.onnx float32'}"
    )
    print(f"{'choice':24s} {'mean dB':>8s} {'min dB':>8s}  worst recording")
    for name in names:
        v = np.array([r[name] for r in rows])
        worst = Path(rows[int(v.argmin())]["file"])
        print(
            f"{name:24s} {v.mean():8.1f} {v.min():8.1f}  {worst.parent.name}/{worst.name}"
        )


if __name__ == "__main__":
    main()
