#!/usr/bin/env python3
"""Write the presence detector's weights as the raw f32 blob the crate embeds.

Input is a PyTorch checkpoint of the detector docs/voxlock.md describes: `net`,
its state dict, and `mu` and `sd`, the mean and deviation of its 4096 input
activations. THRESHOLD is the score from which the speaker counts as present; the
output bias takes it in, so the engine compares with 0. Tensors are written
little-endian f32 with nothing between them, in the order `src/presence.rs` reads
them: matrices as `[in][out]`, the GRU's gates as z, r, n. Needs `torch`.

    python3 export_presence.py detector.pt THRESHOLD ../model/presence.bin
"""

import sys

BANDS, FEATURES, REDUCED, HIDDEN = 32, 128, 16, 96


def main(src, threshold, dst):
    import torch

    checkpoint = torch.load(src, map_location="cpu", weights_only=True)
    net = {name: tensor.double() for name, tensor in checkpoint["net"].items()}

    def gates(name):
        """PyTorch's reset, update and new gates as update, reset and new."""
        reset, update, new = net[name].split(HIDDEN)
        return torch.cat([update, reset, new])

    parts = [
        (checkpoint["mu"], (BANDS * FEATURES,)),
        (1 / checkpoint["sd"], (BANDS * FEATURES,)),
        (net["band.weight"].T, (FEATURES, REDUCED)),
        (net["band.bias"] + net["emb"], (BANDS, REDUCED)),
        (gates("rnn.weight_ih_l0").T, (BANDS * REDUCED + 1, 3 * HIDDEN)),
        (gates("rnn.weight_hh_l0").T, (HIDDEN, 3 * HIDDEN)),
        (gates("rnn.bias_ih_l0"), (3 * HIDDEN,)),
        (gates("rnn.bias_hh_l0"), (3 * HIDDEN,)),
        (net["out.weight"][0], (HIDDEN,)),
        (net["out.bias"] - threshold, (1,)),
    ]
    out = bytearray()
    for index, (tensor, shape) in enumerate(parts):
        if tuple(tensor.shape) != shape:
            sys.exit(f"part {index}: expected {shape}, found {tuple(tensor.shape)}")
        out += tensor.contiguous().numpy().astype("<f4").tobytes()
    with open(dst, "wb") as blob:
        blob.write(out)
    print(f"{dst}: {len(out)} bytes, {len(out) // 4} weights")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3])
