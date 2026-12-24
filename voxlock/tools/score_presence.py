#!/usr/bin/env python3
"""Score resting without the speaker and keeping some of the original (docs/voxlock.md).

    score_presence.py SOUNDS

SOUNDS holds the meetings of `presence_sounds.py` and, beside each, the outputs
NAME.whole, NAME.rest and NAME.keep of `examples/presence.rs`. The levels are compared
in frames of 8 ms no more than 25 dB below the person's loud speech, and only where one
side speaks alone. Needs `numpy`.
"""

import sys
from pathlib import Path

import numpy as np

HOP = 128
#: The share `examples/presence.rs` keeps.
KEPT = 0.35
SHARES_DB = (-20, -15, -12, -9)
#: Frames within 0.5 s of the person's speech.
NEAR = 121


def main(sounds: Path) -> None:
    mixes = sorted(p for p in sounds.glob("*.mix") if p.with_suffix(".whole").exists())
    if not mixes:
        raise SystemExit(f"{sounds} holds no outputs of examples/presence.rs")
    outputs = {"none": lambda whole, _, __: whole, "rest": lambda _, rest, __: rest}
    for db in SHARES_DB:
        share = 10 ** (db / 20) / KEPT
        outputs[f"{db} dB"] = lambda whole, _, keep, share=share: (
            whole + share * (keep - whole)
        )
    drops = {name: ([], [], []) for name in outputs}
    lost, matched = [], []
    for path in mixes:
        labels = np.load(path.with_suffix(".npy"))
        read = lambda ext, path=path: np.fromfile(path.with_suffix(ext), "<f4")
        mix, *runs = (
            read(e).astype("f8") for e in (".mix", ".whole", ".rest", ".keep")
        )
        frames = min(labels.shape[1], len(mix) // HOP)
        person, others = labels[:, :frames]

        def energy(x: np.ndarray, frames: int = frames) -> np.ndarray:
            return (x[: frames * HOP].reshape(frames, HOP) ** 2).sum(1) + 1e-9

        def audible(heard: np.ndarray, person: np.ndarray = person) -> np.ndarray:
            return heard > np.percentile(heard[person], 80) / 10**2.5

        heard = energy(mix)
        near = np.convolve(person, np.ones(NEAR), "same") > 0
        groups = (
            person & ~others & audible(heard),
            others & ~near & audible(heard),
            others & ~person & near & audible(heard),
        )
        for name, output in outputs.items():
            drop = 10 * np.log10(energy(output(*runs)) / heard)
            for part, group in zip(drops[name], groups, strict=True):
                part.append(drop[group])

        whole, rest = energy(runs[0]), energy(runs[1])
        spoken = person & audible(whole)
        lost.append((rest < whole / 10)[spoken])
        kept = spoken & (rest >= whole / 10)
        error = energy(runs[0] - runs[1])
        matched.append(10 * np.log10(whole[kept].sum() / error[kept].sum()))

    print(f"{len(mixes)} sounds")
    print("            person lowered by more than | others, median dB | others away")
    print("output         20 dB     10 dB          | away       near   | under 10 dB")
    for name, parts in drops.items():
        person, away, near = (np.concatenate(p) for p in parts)
        print(
            f"{name:10s} {100 * (person < -20).mean():7.2f}% {100 * (person < -10).mean():8.1f}%"
            f" {np.median(away):18.0f} {np.median(near):10.0f}"
            f" {100 * (away > -10).mean():13.1f}%"
        )
    print(
        f"rest against none: {100 * np.concatenate(lost).mean():.1f}% of the person's"
        f" speech lowered by more than 10 dB, {100 * max(x.mean() for x in lost):.1f}% in"
        f" the worst sound; the rest of it matches to {np.mean(matched):.0f} dB"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
