#!/usr/bin/env python3
"""Make the sounds the presence detector (docs/voxlock.md) learns from and is scored on.

    presence_sounds.py conversations LIBRISPEECH OUT
    presence_sounds.py meetings AMI OUT

`conversations` simulates an enrolled person and one other from LibriSpeech, whose
directory holds SPEAKERS.TXT, train-clean-100, dev-clean and test-clean. `meetings`
cuts each wearer's headset of four AMI meetings: AMI holds MEETING.H0.wav and on,
and in `annotations` the manual annotations' meetings.xml and MEETING.A.words.xml
and on.

Each sound is three files in OUT: NAME.mix, what VoxLock hears, and NAME.enr, the
voice sample, both raw f32le 16 kHz mono; and NAME.npy, whether the enrolled person
and whether anyone else speaks in each frame of 8 ms. Needs `numpy`, `soundfile`,
`ffmpeg` and DeepFilterNet3's LADSPA plugin.
"""

import argparse
import functools
import itertools
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

SR, HOP, N_FFT = 16000, 128, 512
DFN3 = "/usr/lib/ladspa/libdfn3_ladspa.so"
#: DeepFilterNet3's own delay and the resamplers', in samples at 16 kHz.
DFN3_DELAY = 640

CONVERSATION = 30 * SR
SPLITS = {"train": 1200, "val": 40, "test": 120}

MEETINGS = ("ES2004a", "IS1009a", "TS3003a", "EN2002a")
STRETCH = 150 * SR


def denoised(x: np.ndarray) -> np.ndarray:
    """`x` through DeepFilterNet3 without its voice gate or startup mute, in time."""
    chain = (
        f"aresample=48000,ladspa=file={DFN3}:plugin=deep_filter_net3_rs_mono"
        ":controls=c0=30|c6=0|c17=0,aresample=16000"
    )
    raw = ["-f", "f32le", "-ar", str(SR), "-ac", "1"]
    out = subprocess.run(
        ["ffmpeg", "-v", "error", *raw, "-i", "-", "-af", chain, "-f", "f32le", "-"],
        input=np.pad(x, (0, 2000)).astype("<f4").tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    return np.frombuffer(out, "<f4")[DFN3_DELAY : DFN3_DELAY + len(x)]


def bridged(active: np.ndarray) -> np.ndarray:
    """`active` with its gaps of up to 200 ms closed."""
    active = active.copy()
    at = np.flatnonzero(active)
    for a, b in itertools.pairwise(at):
        if 1 < b - a <= 25:
            active[a:b] = True
    return active


def write(name: Path, mix: np.ndarray, voice: np.ndarray, labels: np.ndarray) -> None:
    mix.astype("<f4").tofile(f"{name}.mix")
    voice.astype("<f4").tofile(f"{name}.enr")
    np.save(f"{name}.npy", labels)


@functools.cache
def sexes(corpus: Path) -> dict[str, str]:
    rows = (corpus / "SPEAKERS.TXT").read_text(encoding="utf-8").splitlines()
    fields = [row.split("|") for row in rows if not row.startswith(";")]
    return {f[0].strip(): f[1].strip() for f in fields}


@functools.cache
def voices(corpus: Path, split: str) -> dict[str, list[Path]]:
    """The recordings of each speaker of `split`; no speaker is in two."""

    def subset(name: str) -> dict[str, list[Path]]:
        return {d.name: sorted(d.rglob("*.flac")) for d in (corpus / name).iterdir()}

    if split == "test":
        return subset("test-clean")
    held_out = subset("dev-clean")
    chosen = {
        speaker: held_out[speaker]
        for k, speaker in enumerate(sorted(held_out))
        if (k % 5 == 4) == (split == "val")
    }
    return chosen if split == "val" else chosen | subset("train-clean-100")


def speech(rng: np.random.Generator, files: list[Path], n: int) -> np.ndarray:
    parts, total = [], 0
    for i in rng.permutation(len(files)):
        parts.append(sf.read(files[i], dtype="f4")[0])
        total += len(parts[-1])
        if total >= n:
            break
    x = np.concatenate(parts)
    return np.tile(x, n // len(x) + 1)[:n]


def room(rng: np.random.Generator, t60: float, direct_db: float) -> np.ndarray:
    """An impulse response: the direct sound and an exponential tail under it."""
    n = int(t60 * SR)
    h = rng.standard_normal(n) * 10 ** (-3 * np.arange(n) / n)
    h[: int(0.003 * SR)] = 0
    h *= 10 ** (-direct_db / 20) / np.sqrt((h**2).sum())
    h[0] = 1
    return h


def convolved(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    size = 2**19
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(h, size), size)[: len(x)]


def spoken(x: np.ndarray) -> np.ndarray:
    """The frames within 28 dB of the loud ones, short gaps closed."""
    padded = np.pad(x, (N_FFT // 2, N_FFT // 2))
    power = np.convolve(padded**2, np.ones(N_FFT), "valid")[::HOP]
    if not (power > 0).any():
        return np.zeros(len(power), bool)
    return bridged(power > np.percentile(power[power > 0], 95) * 10**-2.8)


def level_db(x: np.ndarray, active: np.ndarray) -> float:
    if not active.any():
        return 0.0
    heard = x[np.repeat(active, HOP)[: len(x)]]
    return 20 * np.log10(np.sqrt((heard**2).mean()) + 1e-9)


def turns(rng: np.random.Generator, absent: bool) -> tuple[np.ndarray, np.ndarray]:
    """The gains of the person, if not `absent`, and of the other: turns of 1 to 6 s
    of one, of the other, of both and of nobody, with 10 ms ramps."""
    ours, theirs = np.zeros(CONVERSATION), np.zeros(CONVERSATION)
    at = 0
    while at < CONVERSATION:
        n = int(rng.uniform(1, 6) * SR)
        turn = rng.choice(4, p=[0.38, 0.37, 0.15, 0.10])
        if turn in (0, 2) and not absent:
            ours[at : at + n] = 1
        if turn in (1, 2):
            theirs[at : at + n] = 1
        at += n
    ramp = np.hanning(161)
    ramp /= ramp.sum()
    return np.convolve(ours, ramp, "same"), np.convolve(theirs, ramp, "same")


def conversation(job: tuple[Path, Path, str, int]) -> None:
    corpus, out, split, i = job
    seed = {"train": [1, i, 7], "val": [2, i], "test": [3, i]}[split]
    rng = np.random.default_rng(seed)
    pool, sex = voices(corpus, split), sexes(corpus)
    speakers = sorted(pool)
    person = speakers[i % len(speakers)]
    others = [s for s in speakers if s != person]
    same = [s for s in others if sex[s] == sex[person]]
    other = rng.choice(same if rng.random() < 0.5 else others)

    files = pool[person]
    cut = max(1, len(files) // 4)
    voice = speech(rng, files[:cut], 6 * SR)
    ours = speech(rng, files[cut:], CONVERSATION).astype("f8")
    theirs = speech(rng, pool[other], CONVERSATION).astype("f8")

    absent = rng.random() < 0.15
    ours_on, theirs_on = turns(rng, absent)
    ours *= ours_on
    theirs *= theirs_on

    near = room(rng, rng.uniform(0.15, 0.4), rng.uniform(6, 18))
    far = room(rng, rng.uniform(0.2, 0.7), rng.uniform(-6, 8))
    we_speak = np.zeros(CONVERSATION // HOP + 1, bool) if absent else spoken(ours)
    they_speak = spoken(theirs)
    ours, theirs = convolved(ours, near), convolved(theirs, far)
    alone = np.r_[voice, np.zeros(CONVERSATION - len(voice))]
    voice = convolved(alone, near)[: len(voice)]

    loudness = rng.uniform(-34, -18)
    below = rng.choice([0, -5, -10, -15, -20])
    snr = rng.uniform(20, 45)
    ours_db = level_db(ours, we_speak) if we_speak.any() else -23
    noise = np.convolve(rng.standard_normal(CONVERSATION), [1, 0.7, 0.4, 0.2], "same")
    noise *= 10 ** ((loudness - snr) / 20) / noise.std()
    mix = ours * 10 ** ((loudness - ours_db) / 20) + noise
    if they_speak.any():
        gap = loudness + below - level_db(theirs, they_speak)
        mix += theirs * 10 ** (gap / 20)
    voice *= 10 ** ((loudness - 20 * np.log10(np.sqrt((voice**2).mean()))) / 20)
    voice += noise[: len(voice)]
    fits = min(1, 0.99 / max(abs(mix).max(), abs(voice).max()))
    mix, voice = mix * fits, voice * fits

    # A detector hears both what the microphone and what the denoiser gives.
    filtered = [rng.random() < 0.7] if split == "train" else [False, True]
    labels = np.stack([we_speak, they_speak])
    for through_dfn3 in filtered:
        name = out / f"{split}{i}{'-dfn3' if through_dfn3 else ''}"
        write(name, denoised(mix) if through_dfn3 else mix, voice, labels)


def words(path: Path, samples: int) -> np.ndarray:
    """The frames of an AMI speaker's annotated words, short gaps closed."""
    said = np.zeros(samples // HOP + 1, bool)
    per_second = SR / HOP
    for word in re.findall(r"<w [^>]*>", path.read_text(encoding="latin-1")):
        start = re.search(r'starttime="([\d.]+)"', word)
        end = re.search(r'endtime="([\d.]+)"', word)
        if start and end and 'punc="true"' not in word:
            first, last = (int(float(t[1]) * per_second) for t in (start, end))
            said[first : last + 1] = True
    return bridged(said)


def meeting(job: tuple[Path, Path, str]) -> None:
    corpus, out, name = job
    notes = corpus / "annotations"
    index = (notes / "meetings.xml").read_text(encoding="latin-1")
    entry = re.search(
        rf'<meeting [^>]*observation="{name}".*?</meeting>', index, re.DOTALL
    )
    if entry is None:
        raise SystemExit(f"{notes / 'meetings.xml'} does not name {name}")
    agents = {
        int(re.search(r'channel="(\d)"', speaker)[1]): re.search(
            r'nxt_agent="(\w)"', speaker
        )[1]
        for speaker in re.findall(r"<speaker [^>]*>", entry[0])
    }
    samples = min(sf.info(corpus / f"{name}.H{h}.wav").frames for h in agents)
    said = {
        h: words(notes / f"{name}.{a}.words.xml", samples) for h, a in agents.items()
    }
    for h, ours in said.items():
        x = sf.read(corpus / f"{name}.H{h}.wav", dtype="f4")[0][:samples]
        theirs = np.any([said[k] for k in said if k != h], axis=0)
        # The voice sample: the first 6 s the wearer speaks alone.
        alone = np.flatnonzero(ours & ~theirs)[: 6 * SR // HOP]
        if len(alone) < 6 * SR // HOP:
            continue
        voice = np.concatenate([x[i * HOP : (i + 1) * HOP] for i in alone])
        gain = min(4, 0.3 / (np.percentile(np.abs(voice), 99) + 1e-6))
        begin = max((alone[-1] + 1) * HOP, 300 * SR)
        for part in range(2):
            first = (begin + part * STRETCH) // HOP
            stretch = x[first * HOP : first * HOP + STRETCH]
            frames = slice(first, first + STRETCH // HOP + 1)
            labels = np.stack([ours[frames], theirs[frames]])
            if len(stretch) < STRETCH or labels[0].mean() < 0.03:
                continue
            mix = denoised(np.clip(stretch * gain, -1, 1))
            write(out / f"{name}-{h}-{part}", mix, np.clip(voice * gain, -1, 1), labels)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("kind", choices=("conversations", "meetings"))
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument(
        "--limit", type=int, help="conversations of each split at most, for a trial"
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.kind == "meetings":
        make, jobs = meeting, [(args.corpus, args.out, name) for name in MEETINGS]
    else:
        make = conversation
        jobs = [
            (args.corpus, args.out, split, i)
            for split, count in SPLITS.items()
            for i in range(min(count, args.limit or count))
        ]
    with ProcessPoolExecutor(args.jobs) as pool:
        for _ in pool.map(make, jobs):
            pass


if __name__ == "__main__":
    main()
