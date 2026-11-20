#!/usr/bin/env python3
"""Write pyannote's segmentation-3.0 as the raw f32 blob the crate embeds.

Input is the ONNX export of the release (MIT, huggingface.co/pyannote/segmentation-3.0;
the ungated copy at huggingface.co/onnx-community/pyannote-segmentation-3.0 holds
the same weights), whose first convolution already holds the SincNet filters it
computes. Tensors are written little-endian f32 in the order below: convolutions
as `[tap][in][out]`, each LSTM direction's input and recurrent matrices as
`[in][gate·128]` in ONNX's gate order (input, output, forget, cell) with the two
biases summed, linear layers as `[in][out]`; `src/lib.rs` reads them back the
same way. Needs `onnx` and `numpy`.

    python3 export_weights.py model.onnx ../model/segmentation-3.0.bin
"""

import sys

import numpy as np


def main(src, dst):
    import onnx
    from onnx import numpy_helper

    w = {i.name: numpy_helper.to_array(i) for i in onnx.load(src).graph.initializer}
    tensors = []

    def take(name, shape):
        t = w[name]
        if t.shape != shape:
            sys.exit(f"{name}: expected {shape}, found {t.shape}")
        return t

    tensors += [take("sincnet.wav_norm1d.weight", (1,)), take("sincnet.wav_norm1d.bias", (1,))]
    tensors.append(take("/sincnet/conv1d.0/Concat_2_output_0", (80, 1, 251))[:, 0, :].T)
    tensors += [take("sincnet.norm1d.0.weight", (80,)), take("sincnet.norm1d.0.bias", (80,))]
    for k, cin in ((1, 80), (2, 60)):
        tensors.append(take(f"sincnet.conv1d.{k}.weight", (60, cin, 5)).transpose(2, 1, 0))
        tensors.append(take(f"sincnet.conv1d.{k}.bias", (60,)))
        tensors += [take(f"sincnet.norm1d.{k}.weight", (60,)), take(f"sincnet.norm1d.{k}.bias", (60,))]
    for layer, (i, r, b) in enumerate(((784, 785, 783), (827, 828, 826), (870, 871, 869), (913, 914, 912))):
        cin = 60 if layer == 0 else 256
        wi, wr, wb = take(f"onnx::LSTM_{i}", (2, 512, cin)), take(f"onnx::LSTM_{r}", (2, 512, 128)), take(f"onnx::LSTM_{b}", (2, 1024))
        for d in range(2):
            tensors += [wi[d].T, wr[d].T, wb[d, :512] + wb[d, 512:]]
    tensors += [take("onnx::MatMul_915", (256, 128)), take("linear.0.bias", (128,))]
    tensors += [take("onnx::MatMul_916", (128, 128)), take("linear.1.bias", (128,))]
    tensors += [take("onnx::MatMul_917", (128, 7)), take("classifier.bias", (7,))]
    with open(dst, "wb") as f:
        for t in tensors:
            f.write(np.ascontiguousarray(t, dtype="<f4").tobytes())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
