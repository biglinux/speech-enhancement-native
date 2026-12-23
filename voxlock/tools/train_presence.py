#!/usr/bin/env python3
"""Train the presence detector of docs/voxlock.md and choose its threshold.

    train_presence.py SOUNDS detector.pt

SOUNDS holds the conversations of `presence_sounds.py` and, beside each, the NAME.act
the engine writes for it (docs/voxlock.md, Tools). The checkpoint is of the epoch with
the lowest loss on the `val` voices, and the threshold printed last is what
`export_presence.py` takes. Needs `numpy`, PyTorch and a GPU of its own for some
minutes.
"""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

N_FFT, BANDS, FEATURES, REDUCED, HIDDEN = 512, 32, 128, 16, 96
#: Frames of 8 ms per step of the detector, and the steps it holds the speaker for.
STEP, HOLD = 4, 10
EPOCHS, BATCH = 14, 16
#: The share of the person's audible speech the threshold may miss.
MISS = 0.02


class Detector(nn.Module):
    def __init__(self, mean: torch.Tensor, deviation: torch.Tensor):
        super().__init__()
        self.mean, self.deviation = mean, deviation
        self.drop = nn.Dropout(0.3)
        self.band = nn.Linear(FEATURES, REDUCED)
        self.emb = nn.Parameter(torch.zeros(BANDS, REDUCED))
        self.rnn = nn.GRU(BANDS * REDUCED + 1, HIDDEN, batch_first=True)
        self.out = nn.Linear(HIDDEN, 1)

    def forward(self, activations: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        x = ((activations.float() - self.mean) / self.deviation).clamp(-8, 8)
        x = self.drop(x).unflatten(-1, (BANDS, FEATURES))
        x = torch.relu(self.band(x) + self.emb).flatten(-2)
        x = torch.cat([x, level[..., None].clamp(-4, 2)], -1)
        return self.out(self.drop(self.rnn(x)[0]))[..., 0]


def power(sound: Path) -> np.ndarray:
    """The mean power of the frame of each step."""
    x = np.pad(np.fromfile(sound, "<f4"), (N_FFT // 2, N_FFT // 2))
    total = np.r_[0, np.cumsum(x.astype("f8") ** 2)]
    at = np.arange(0, len(x) - N_FFT + 1, N_FFT)
    return (total[at + N_FFT] - total[at]) / N_FFT + 1e-10


def load(sound: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Its activations, its level against the voice sample's, and who speaks."""
    heard = np.fromfile(sound.with_suffix(".act"), "<f2")
    heard = heard.reshape(-1, BANDS * FEATURES + 1)
    labels = np.load(sound.with_suffix(".npy"))[:, ::STEP]
    return heard[:, :-1], heard[:, -1].astype("f4"), labels


def held(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Whether the detector keeps the speaker present at each step."""
    present = np.zeros_like(scores, bool)
    absent = np.full(len(scores), HOLD + 1)
    for t in range(scores.shape[1]):
        absent = np.where(scores[:, t] > threshold, 0, absent + 1)
        present[:, t] = absent <= HOLD
    return present


def threshold(sounds: list[Path], scores: np.ndarray, speaks: np.ndarray) -> float:
    """The highest that misses [`MISS`] of the speech within 25 dB of the loud."""
    level = 10 * np.log10(np.stack([power(s) for s in sounds]))
    loud = [
        np.percentile(row[on], 80) if on.any() else -30
        for row, on in zip(level, speaks, strict=True)
    ]
    audible = speaks & (level > np.array(loud)[:, None] - 25)
    fits = [
        t
        for t in np.quantile(scores, np.linspace(0.001, 0.95, 200))
        if (~held(scores, t) & audible).sum() <= MISS * audible.sum()
    ]
    if not fits:
        raise SystemExit("no threshold keeps enough of the person's speech")
    return float(max(fits))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("sounds", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    def split(name: str) -> list[Path]:
        def number(sound: Path) -> int:
            return int(re.search(r"\d+", sound.stem)[0])

        found = sorted(args.sounds.glob(f"{name}[0-9]*.mix"), key=number)
        if not found:
            raise SystemExit(f"{args.sounds} holds no {name} conversations")
        return found

    train, val = split("train"), split("val")
    readers = ThreadPoolExecutor(6)

    def batch(sounds: list[Path]) -> list[torch.Tensor]:
        parts = zip(*readers.map(load, sounds), strict=True)
        return [torch.from_numpy(np.stack(part)).cuda() for part in parts]

    sample = batch(train[:: max(1, len(train) // 60)])[0].float()
    net = Detector(sample.mean((0, 1)), sample.std((0, 1)) + 1e-3).cuda()
    del sample

    def loss(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        person, other = labels[:, 0], labels[:, 1]
        # Another voice taken for the person's costs double.
        weight = torch.where(other & ~person, 2.0, 1.0)
        return nn.functional.binary_cross_entropy_with_logits(
            scores, person.float(), weight=weight
        )

    def judge(sounds: list[Path]) -> tuple[np.ndarray, np.ndarray, float]:
        """The scores, whether the person and the other speak, and the loss."""
        net.eval()
        with torch.no_grad():
            parts = []
            for i in range(0, len(sounds), 8):
                activations, level, labels = batch(sounds[i : i + 8])
                parts.append((net(activations, level), labels))
        net.train()
        scores, labels = (torch.cat(part) for part in zip(*parts, strict=True))
        return scores.cpu().numpy(), labels.cpu().numpy(), loss(scores, labels).item()

    batches = -(-len(train) // BATCH)
    optimizer = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 3e-3, total_steps=EPOCHS * batches
    )
    best = np.inf
    for epoch in range(EPOCHS):
        for chosen in np.array_split(rng.permutation(len(train)), batches):
            activations, level, labels = batch([train[i] for i in chosen])
            # The voice sample may have been spoken louder or softer than the call.
            level = level + 0.3 * torch.randn(len(level), 1, device="cuda")
            optimizer.zero_grad()
            loss(net(activations, level), labels).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        scores, labels, error = judge(val)
        print(f"epoch {epoch}: loss {error:.4f} on val", flush=True)
        if error < best:
            best, chosen_threshold = error, threshold(val, scores, labels[:, 0])
            torch.save(
                {"net": net.state_dict(), "mu": net.mean, "sd": net.deviation},
                args.checkpoint,
            )

    net.load_state_dict(torch.load(args.checkpoint, weights_only=True)["net"])
    scores, labels, error = judge(split("test"))
    present, (person, other) = held(scores, chosen_threshold), labels.swapaxes(0, 1)
    print(
        f"loss {error:.4f} on test: {100 * (~present & person).sum() / person.sum():.1f}% of"
        f" the person's speech missed, {100 * (present & other & ~person).sum() / (other & ~person).sum():.1f}%"
        " of the other's alone taken for it"
    )
    print(f"{args.checkpoint}: threshold {chosen_threshold!r}")


if __name__ == "__main__":
    main()
