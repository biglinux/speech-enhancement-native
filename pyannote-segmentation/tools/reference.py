#!/usr/bin/env python3
"""Write the parity fixture: the ONNX release's log-probabilities for the test window.

The window is built as `tests/parity.rs` builds it, from the shared test speech:
`speech.pcm` at 0.5 s, `continuous-speech.pcm` at 2 s over its end, `speech.pcm` at
half level at 6 s, and low noise from a linear congruential generator. Needs
`onnxruntime` and `numpy`.

    python3 reference.py model.onnx ../tests/fixtures/expected.f32
"""

import sys
from pathlib import Path

import numpy as np

SR = 16000


def window():
    data = Path(__file__).resolve().parent.parent.parent / "testdata"
    def speech(name):
        return np.fromfile(data / name, "<i2")[::3].astype(np.float32) / 32768
    x = np.zeros(10 * SR, np.float32)
    for name, at, gain in (("speech.pcm", 0.5, 1.0), ("continuous-speech.pcm", 2.0, 1.0), ("speech.pcm", 6.0, 0.5)):
        s = speech(name)[: 10 * SR - int(at * SR)]
        x[int(at * SR):int(at * SR) + len(s)] += gain * s
    state = 1
    for i in range(len(x)):
        state = (state * 1664525 + 1013904223) % (1 << 32)
        x[i] += np.float32(((state >> 8) / (1 << 24) - 0.5) * 0.002)
    return x


def main(src, dst):
    import onnxruntime as ort
    x = window()
    out = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).run(None, {"input_values": x[None, None]})[0][0]
    out.astype("<f4").tofile(dst)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
