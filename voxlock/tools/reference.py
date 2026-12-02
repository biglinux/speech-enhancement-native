"""VoxLock's per-chunk network in numpy, with switchable numerics.

It reproduces `chunk.onnx` of the VoxLock release (frames of the padded call,
the voice sample's enroll_n, k and v, and the time-LSTM state in; windowed
output frames and the new state out) from `model.safetensors`, so the same
call can run in float32, as the W8A16 engine computes it, or with any single
choice changed. `Numerics` holds the choices; `Chunk.run` has the
onnxruntime session signature, so `voxlock.core.Stream` drives it unchanged.

Quantized products are float32 sums of the dequantized values. Their rounding
error is far below the quantization error being measured, but the sums are not
the engine's exact integers.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import ClassVar

import numpy as np

N_FFT, HOP, N_FREQ = 512, 128, 257
BAND_WIDTHS = [3] * 15 + [6] * 10 + [16] * 5 + [64, 8]
BLOCKS, FEAT, HIDDEN, HEADS = 6, 128, 256, 2
F32_EPS = float(np.finfo(np.float32).eps)
HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    dtypes = {"F32": np.float32, "I64": np.int64}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        blob = f.read()
    header.pop("__metadata__", None)
    out = {}
    for name, t in header.items():
        a, b = t["data_offsets"]
        out[name] = np.frombuffer(blob[a:b], dtypes[t["dtype"]]).reshape(t["shape"])
    return out


def round_away(v: np.ndarray) -> np.ndarray:
    """`f32::round`: ties away from zero (numpy.rint rounds them to even)."""
    m = np.abs(v)
    whole = np.floor(m)
    return np.copysign(whole + ((m - whole) >= 0.5), v)


def quantize_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 in [-127, 127], one scale per output row."""
    peak = np.abs(w).max(axis=-1, keepdims=True)
    scale = np.where(peak > 0, peak / np.float32(127), np.float32(1)).astype(np.float32)
    return np.clip(round_away(w / scale), -127, 127), scale


def quantize_vectors_i16(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`ops::quantize_i16` on every vector along the last axis."""
    peak = np.abs(x).max(axis=-1, keepdims=True)
    scale = np.where(peak > 0, peak / np.float32(16383), np.float32(1)).astype(
        np.float32
    )
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        q = round_away(x * (np.float32(1) / scale))
    return np.clip(np.nan_to_num(q), -16383, 16383), scale


def fake_u8(x: np.ndarray) -> np.ndarray:
    """Asymmetric uint8 per vector, the activation side of `vpdpbusd`."""
    lo, hi = x.min(axis=-1, keepdims=True), x.max(axis=-1, keepdims=True)
    scale = np.where(hi > lo, (hi - lo) / 255, 1).astype(np.float32)
    zero = round_away(-lo / scale)
    q = np.clip(round_away(x / scale) + zero, 0, 255)
    return ((q - zero) * scale).astype(np.float32)


def exp_poly(x: np.ndarray) -> np.ndarray:
    """`ops::gru::exp8` in float32: 2^r times a degree-5 Taylor polynomial."""
    x = np.clip(x.astype(np.float32), np.float32(-87), np.float32(88))
    r = np.rint(x * np.float32(np.log2(np.e)))
    f = x - r * np.float32(np.log(2))
    p = np.float32(1 / 120)
    for c in (1 / 24, 1 / 6, 0.5, 1.0, 1.0):
        p = p * f + np.float32(c)
    return np.ldexp(p, r.astype(np.int32)).astype(np.float32)


@dataclass
class Numerics:
    """`weights`: "f32" or "w8" (int8 per row); layers matching a
    `float_weights` pattern keep float32 weights. `activations`: "f32", "a16"
    (int16 per vector) or "a8" (uint8 per vector) for every weight product;
    `per_layer` maps layer-name patterns to another mode. `exp`: "exact" or
    "poly". `kv`: "f32", "f16" or "i16" for enroll_n, k and v. Patterns are
    shell globs over names such as `block3.band_comm.hh` or `masker.5.12`."""

    #: The values each mode may take.
    OPTIONS: ClassVar[dict[str, tuple[str, ...]]] = {
        "weights": ("f32", "w8"),
        "activations": ("f32", "a16", "a8"),
        "exp": ("exact", "poly"),
        "kv": ("f32", "f16", "i16"),
    }

    weights: str = "f32"
    float_weights: list[str] = field(default_factory=list)
    activations: str = "f32"
    per_layer: dict[str, str] = field(default_factory=dict)
    exp: str = "exact"
    kv: str = "f32"

    def act(self, name: str) -> str:
        for pattern, mode in self.per_layer.items():
            if fnmatchcase(name, pattern):
                return mode
        return self.activations

    def int8_weights(self, name: str) -> bool:
        return self.weights == "w8" and not any(
            fnmatchcase(name, p) for p in self.float_weights
        )


class Linear:
    """y = W x + b over the last axis of x."""

    def __init__(self, name: str, w: np.ndarray, b: np.ndarray | None, num: Numerics):
        self.b = None if b is None else b.astype(np.float32)
        self.mode = num.act(name)
        w = w.astype(np.float32)
        if num.int8_weights(name):
            q, scale = quantize_rows(w)
            w = (q * scale).astype(np.float32)
        self.w = np.ascontiguousarray(w.T)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.mode == "a16":
            xq, xs = quantize_vectors_i16(x)
            y = (xq * xs).astype(np.float32) @ self.w
        elif self.mode == "a8":
            y = fake_u8(x) @ self.w
        else:
            y = x @ self.w
        return y if self.b is None else y + self.b


class Chunk:
    def __init__(self, sd: dict[str, np.ndarray], num: Numerics):
        self.num = num
        self.offsets = np.concatenate([[0], np.cumsum(BAND_WIDTHS)])
        lin = lambda name, key, bias=True: Linear(
            name,
            sd[key + ".weight"].reshape(sd[key + ".weight"].shape[0], -1),
            sd[key + ".bias"] if bias else None,
            num,
        )
        self.sub_norm = [
            (
                sd[f"sep_model.subband_norm.BN.{i}.0.weight"],
                sd[f"sep_model.subband_norm.BN.{i}.0.bias"],
            )
            for i in range(len(BAND_WIDTHS))
        ]
        self.sub_in = [
            lin(f"subband.{i}", f"sep_model.subband_norm.BN.{i}.1")
            for i in range(len(BAND_WIDTHS))
        ]
        ctx = "spk_ft.context."
        w_in, b_in = (
            sd[ctx + "attenFuse.multihead_attn.in_proj_weight"],
            sd[ctx + "attenFuse.multihead_attn.in_proj_bias"],
        )
        dh = FEAT // HEADS
        self.q = Linear(
            "attention.q", w_in[:FEAT] / np.sqrt(dh), b_in[:FEAT] / np.sqrt(dh), num
        )
        fc_w, fc_b = (
            sd[ctx + "fusionLayer.fc.linear.weight"],
            sd[ctx + "fusionLayer.fc.linear.bias"],
        )
        out_w, out_b = (
            sd[ctx + "attenFuse.multihead_attn.out_proj.weight"],
            sd[ctx + "attenFuse.multihead_attn.out_proj.bias"],
        )
        self.out = Linear("attention.out", fc_w @ out_w, fc_w @ out_b + fc_b, num)
        self.blocks = []
        for j in range(BLOCKS):
            p = f"sep_model.separator.separation.{j}."
            rnn = lambda part, sfx="", j=j, p=p: (
                Linear(
                    f"block{j}.{part}.ih",
                    sd[p + f"{part}.rnn.weight_ih_l0{sfx}"],
                    None,
                    num,
                ),
                Linear(
                    f"block{j}.{part}.hh",
                    sd[p + f"{part}.rnn.weight_hh_l0{sfx}"],
                    None,
                    num,
                ),
                (
                    sd[p + f"{part}.rnn.bias_ih_l0{sfx}"]
                    + sd[p + f"{part}.rnn.bias_hh_l0{sfx}"]
                ).astype(np.float32),
            )
            self.blocks.append(
                {
                    "time_norm": (
                        sd[p + "band_rnn.norm.weight"],
                        sd[p + "band_rnn.norm.bias"],
                    ),
                    "time": rnn("band_rnn"),
                    "time_proj": lin(f"block{j}.band_rnn.proj", p + "band_rnn.proj"),
                    "band_norm": (
                        sd[p + "band_comm.norm.weight"],
                        sd[p + "band_comm.norm.bias"],
                    ),
                    "band_fwd": rnn("band_comm"),
                    "band_bwd": rnn("band_comm", "_reverse"),
                    "band_proj": lin(f"block{j}.band_comm.proj", p + "band_comm.proj"),
                }
            )
        m = "sep_model.band_masker.mask."
        self.mask = [
            (
                (sd[f"{m}{i}.0.weight"], sd[f"{m}{i}.0.bias"]),
                lin(f"masker.1.{i}", f"{m}{i}.1"),
                lin(f"masker.3.{i}", f"{m}{i}.3"),
                lin(f"masker.5.{i}", f"{m}{i}.5"),
            )
            for i in range(len(BAND_WIDTHS))
        ]

    def exp(self, x):
        return exp_poly(x) if self.num.exp == "poly" else np.exp(x)

    def sigmoid(self, x):
        with np.errstate(over="ignore"):
            return (np.float32(1) / (np.float32(1) + self.exp(-x))).astype(np.float32)

    def tanh(self, x):
        return (
            (np.float32(2) * self.sigmoid(np.float32(2) * x) - np.float32(1))
            if self.num.exp == "poly"
            else np.tanh(x)
        )

    def softmax(self, x):
        e = self.exp(x - x.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    def kv(self, x):
        if self.num.kv == "f16":
            return x.astype(np.float16).astype(np.float32)
        if self.num.kv == "i16":
            q, s = quantize_vectors_i16(x)
            return (q * s).astype(np.float32)
        return x

    @staticmethod
    def layer_norm(x, g, b, eps):
        mu = x.mean(-1, keepdims=True)
        var = ((x - mu) ** 2).mean(-1, keepdims=True)
        return (x - mu) / np.sqrt(var + np.float32(eps)) * g + b

    def lstm(self, cell, x, h, c, reverse=False):
        """x (batch, seq, in); h, c (batch, hidden). Gates in PyTorch order i, f, g, o."""
        ih, hh, bias = cell
        wx = ih(x) + bias
        out = np.empty(x.shape[:2] + (HIDDEN,), np.float32)
        steps = range(x.shape[1] - 1, -1, -1) if reverse else range(x.shape[1])
        for t in steps:
            g = wx[:, t] + hh(h)
            i, f = self.sigmoid(g[:, :HIDDEN]), self.sigmoid(g[:, HIDDEN : 2 * HIDDEN])
            u, o = (
                self.tanh(g[:, 2 * HIDDEN : 3 * HIDDEN]),
                self.sigmoid(g[:, 3 * HIDDEN :]),
            )
            c = f * c + i * u
            h = o * self.tanh(c)
            out[:, t] = h
        return out, h, c

    def run(self, _outputs, feeds):
        wav = feeds["wav"][0].astype(np.float32)
        enroll_n, k, v = (
            self.kv(feeds["enroll_n"]),
            self.kv(feeds["k"]),
            self.kv(feeds["v"]),
        )
        h_in, c_in = feeds["h"], feeds["c"]
        n_frames = 1 + (len(wav) - N_FFT) // HOP
        frames = np.lib.stride_tricks.sliding_window_view(wav, N_FFT)[::HOP][:n_frames]
        spec = np.fft.rfft(frames.astype(np.float64) * HANN, axis=-1).astype(
            np.complex64
        )  # (K, 257)
        re, im = spec.real, spec.imag
        mag = np.sqrt(re**2 + im**2)

        # TF map: attention of the normalized mixture spectrum over the voice sample's.
        mix_n = mag / np.maximum(np.linalg.norm(mag, axis=1, keepdims=True), 1e-12)
        att = self.softmax(mix_n @ enroll_n)  # (K, Fe)
        tf = att @ enroll_n.T  # (K, 257)
        tf = tf / np.linalg.norm(tf, axis=1, keepdims=True)
        tf = (mag * tf).sum(1, keepdims=True) * tf

        feats = []
        for i, w in enumerate(BAND_WIDTHS):
            f = slice(self.offsets[i], self.offsets[i] + w)
            x = np.concatenate([re[:, f], im[:, f], tf[:, f]], axis=1)  # (K, 3w)
            g, b = self.sub_norm[i]
            feats.append(self.sub_in[i](self.layer_norm(x, g, b, F32_EPS)))
        x = np.stack(feats)  # (bands, K, 128)

        nb, kf, d = x.shape
        q = (
            self.q(x).reshape(nb, kf, HEADS, d // HEADS).transpose(0, 2, 1, 3)
        )  # (bands, heads, K, dh)
        a = self.softmax(q @ k) @ v
        x = x * self.out(a.transpose(0, 2, 1, 3).reshape(nb, kf, d))

        h_out, c_out = np.empty_like(h_in), np.empty_like(c_in)
        for j, blk in enumerate(self.blocks):
            y = self.layer_norm(x, *blk["time_norm"], 1e-5)
            o, h_out[j], c_out[j] = self.lstm(blk["time"], y, h_in[j], c_in[j])
            x = x + blk["time_proj"](o)
            z = x.transpose(1, 0, 2)  # (K, bands, 128)
            mu = z.mean(axis=(1, 2), keepdims=True)
            var = ((z - mu) ** 2).mean(axis=(1, 2), keepdims=True)
            g, b = blk["band_norm"]
            zn = ((z - mu) / np.sqrt(var + np.float32(1e-5)) * g + b).astype(np.float32)
            zero = np.zeros((kf, HIDDEN), np.float32)
            fwd, _, _ = self.lstm(blk["band_fwd"], zn, zero, zero)
            bwd, _, _ = self.lstm(blk["band_bwd"], zn, zero, zero, reverse=True)
            z = z + blk["band_proj"](np.concatenate([fwd, bwd], axis=-1))
            x = z.transpose(1, 0, 2)

        est = np.empty((kf, N_FREQ), np.complex64)
        for i, w in enumerate(BAND_WIDTHS):
            (g, b), l1, l3, l5 = self.mask[i]
            y = self.tanh(l3(self.tanh(l1(self.layer_norm(x[i], g, b, F32_EPS)))))
            o = l5(y).reshape(kf, 2, 2, w)
            m = o[:, 0] * self.sigmoid(o[:, 1])  # (K, re/im, w)
            f = slice(self.offsets[i], self.offsets[i] + w)
            sr, si = re[:, f], im[:, f]
            est[:, f].real = sr * m[:, 0] - si * m[:, 1]
            est[:, f].imag = sr * m[:, 1] + si * m[:, 0]
        out = (np.fft.irfft(est.astype(np.complex128), N_FFT, axis=-1) * HANN).astype(
            np.float32
        )
        return out[None], h_out, c_out
