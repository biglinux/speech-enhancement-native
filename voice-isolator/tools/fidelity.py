"""SNR of the native engine's output against the upstream PyTorch stream.

    fidelity.py --model denoiser_realtime.safetensors \\
        --engine target/release/voice-isolator-enhance [--source DIR] \\
        [--seconds N] AUDIO.wav...

Each recording, 48 kHz mono, runs through `Stream` of `inworld-voice-isolation`
in float32 on the CPU, pushed 20 ms at a time at a look-ahead of 20 ms, and
through the engine; the SNR of the engine's output against the reference's is
printed per file, then the mean and the minimum. `--seconds` takes only the start
of each file. `--source` names the `src` directory of a voice-isolator checkout,
whose inference modules are loaded without the package's `__init__` and its
torchaudio import; without it the installed package is used.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

PUSH = 960
LOOKAHEAD_FRAMES = 2


def upstream(source: Path | None):
    """The upstream `model` and `streaming` modules."""
    if source is not None:
        package = types.ModuleType("inworld.voice_isolation")
        package.__path__ = [str(source / "inworld" / "voice_isolation")]
        sys.modules["inworld.voice_isolation"] = package
        sys.path.insert(0, str(source))
    from inworld.voice_isolation import model, streaming

    return model, streaming


def load(model_module, checkpoint: Path):
    import safetensors
    import safetensors.torch

    with safetensors.safe_open(str(checkpoint), framework="pt") as f:
        config = json.loads(f.metadata()["config"])
    net = model_module.VoiceIsolatorNetwork(
        model_module.VoiceIsolatorConfig.from_dict(config)
    )
    missing, unexpected = net.load_state_dict(
        safetensors.torch.load_file(str(checkpoint)), strict=False
    )
    if missing or unexpected:
        raise SystemExit(
            f"{checkpoint}: {missing[:3]} missing, {unexpected[:3]} unexpected"
        )
    net.eval()
    net.set_lookahead(LOOKAHEAD_FRAMES)
    return net


@torch.inference_mode()
def reference(streaming_module, net, audio: np.ndarray) -> np.ndarray:
    stream = streaming_module.Stream(net, block_frames=4)
    out = [
        stream.push(torch.as_tensor(audio[i : i + PUSH]))
        for i in range(0, len(audio), PUSH)
    ]
    out.append(stream.flush())
    return torch.cat(out).numpy()


def engine(binary: Path, checkpoint: Path, audio: np.ndarray) -> np.ndarray:
    run = subprocess.run(
        [str(binary), "--model", str(checkpoint), "--lookahead", "20"],
        input=audio.astype("<f4").tobytes(),
        capture_output=True,
        check=True,
        timeout=3600,
    )
    return np.frombuffer(run.stdout, dtype="<f4")


def snr(ref: np.ndarray, out: np.ndarray) -> float:
    error = float(((ref - out) ** 2).sum())
    return 10 * math.log10(float((ref**2).sum()) / max(error, 1e-30))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SNR of the native engine against the upstream PyTorch stream"
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--seconds", type=float, help="the first seconds of each file")
    parser.add_argument("audio", type=Path, nargs="+")
    args = parser.parse_args()
    model_module, streaming_module = upstream(args.source)
    net = load(model_module, args.model)
    scores = []
    for path in args.audio:
        audio, rate = sf.read(path, dtype="float32")
        if rate != 48000 or audio.ndim != 1:
            raise SystemExit(
                f"{path}: {rate} Hz, {audio.ndim} dimensions; needs 48 kHz mono"
            )
        if args.seconds is not None:
            audio = audio[: int(args.seconds * rate)]
        ref = reference(streaming_module, net, audio)
        out = engine(args.engine, args.model, audio)
        if len(out) != len(ref):
            raise SystemExit(
                f"{path}: {len(out)} samples out, the reference {len(ref)}"
            )
        if not ref.any():
            print(f"{path.name}: the reference is silent, not scored", flush=True)
            continue
        scores.append(snr(ref, out))
        print(f"{path.name}: {scores[-1]:.1f} dB", flush=True)
    if scores:
        print(f"mean {np.mean(scores):.1f} dB, minimum {np.min(scores):.1f} dB")


if __name__ == "__main__":
    main()
