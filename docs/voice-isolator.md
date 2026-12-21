# Voice Isolator

Inworld Voice Isolator v1 realtime (`voice-isolator-v1-realtime`) keeps the
voice of a 48 kHz recording and removes everything around it. Its causal
band-split network has 58.2M parameters and runs every 10 ms (STFT 2048, hop
480) with a trained look-ahead of 0, 20 or 40 ms: 43, 63 or 83 ms of latency.
Each frame's spectrum becomes 46 band tokens of width 512, refined by seven
blocks: four of time attention (each frame over itself and the 1199 frames
before it, exclusive self attention) followed by attention across the bands,
three of Mamba along time (state carried) followed by Mamba across the bands
(both directions). Per-band heads predict a complex mask and a bounded residual
per bin, added to the input's spectrum.

## Cost

About 2.23G multiply-adds per frame, 223 G/s, seven times VoxLock's:

| Part | MAC per frame | Share |
|---|---|---|
| Transformer layers' projections and feed-forward (4 blocks × 2 layers, 46 tokens) | 1.16G | 52% |
| Mamba projections (3 blocks, time and both band directions) | 0.82G | 37% |
| Time attention over the 1200-frame window (4 blocks × 46 bands) | 0.23G | 10% |
| Band encoders, decoders, attention across bands | 0.02G | 1% |

The upstream package (PyTorch 2.15, float32) takes 540 s of CPU per minute of
audio on one i5-13400 P-core, 9 times real time.

## Numerics

Every matrix of a product is int8 per output row, as in the other engines
here; activations are int16 per vector, a part of up to 1024 columns at a time
(the feed-forward's second layer takes two), and the integer sums are exact.
The time attention keeps each band's keys and values of the last 1200 frames
as int8 per head with an f32 scale, the queries and the softmax weights times
each value's scale are int16, and the scores and the weighted sum are integer
products too. Layer norms, GELU (erf within 1.5e-7), the Mamba convolutions,
step projections, decays and scans, the attention across bands and the STFT
stay in f32.

SNR of the output against the upstream float32 stream at 20 ms look-ahead.
The screening fake-quantizes the upstream network in PyTorch, on the first 6 s
of eight of the demo's recordings (`demo/examples` of the upstream repository):

| Numerics | Mean | Minimum |
|---|---|---|
| int8 weights, f32 activations | 48.1 dB | 42.8 dB |
| int8 weights, int16 activations | 48.1 dB | 42.9 dB |
| as the engine: int8 weights, int16 activations, int8 keys and values | 48.1 dB | 42.6 dB |

The engine itself, by `voice-isolator/tools/fidelity.py`, on six of the demo's
recordings whole, 72 s, three of them longer than the 12 s attention window:
48.1 dB mean, 43.2 dB minimum. The bundle and the checkpoint give the same output bits, and so do 1 to
6 threads and any frames per call or push sizes.

### Rejected

uint8 activations, asymmetric per vector, which AVX-VNNI multiplies at twice
the int16 rate, each layer group alone over the engine's numerics:

| uint8 in | Share of the products | Mean | Minimum |
|---|---|---|---|
| none | | 48.1 dB | 42.6 dB |
| attention projections (`proj`, `out_proj`) | 4% | 48.1 dB | 42.2 dB |
| Mamba `output_proj` | 5% | 48.1 dB | 42.4 dB |
| Mamba `x_proj` | 1% | 48.1 dB | 42.3 dB |
| Mamba `out_proj` | 10% | 47.5 dB | 41.8 dB |
| feed-forward second layer | 17% | 47.4 dB | 42.1 dB |
| Mamba `in_proj` | 19% | 47.1 dB | 41.6 dB |
| feed-forward first layer | 17% | 47.0 dB | 41.7 dB |
| queries, keys and values | 13% | 46.7 dB | 41.6 dB |
| queries, keys and values and feed-forward first layer | 30% | 45.8 dB | 40.1 dB |
| band encoders and decoders | 1% | 40.3 dB | 37.6 dB |
| every layer | 90% | 39.6 dB | 36.0 dB |

The groups that cost nothing hold a tenth of the products, about 3% of the
time; the rest cost about a decibel each. Either way the output would differ
between CPUs with and without VNNI.

## Engine

The `voice-isolator` crate reads the checkpoint, or its bundle, checks its
`config` metadata against the realtime model's architecture and quantizes it
as it loads; it refuses CPUs without AVX2 and FMA. `Stream` takes 48 kHz mono
in pushes of any size and releases each output sample once every frame over it
is synthesized, as the upstream session does: a frame runs once its window is
complete, and is synthesized once the frame its look-ahead reads has run. The
output is the input plus the overlap-added correction. A network output that is
not finite restarts the network, and those frames pass dry.

A call runs a few frames, at most 8, in 29 phases on a team of threads
(`plugin_deferred::team`). What each token computes alone, from one block's
mixing step to the next block's, is one phase of token ranges, one range per
thread, whose int8 products share each weight load among the range's tokens;
each mixing step is a phase of its own, by band for the time attention and the
time Mamba (46 tasks), by frame and head for the attention across bands and by
frame and direction for the Mamba across bands. Every thread is pinned to a
physical core of its own, fastest first, the caller to the first during each
call: unpinned, the scheduler put two threads on the hardware threads of one
core, and four threads ran 10 ms blocks slower than two. The workers follow the
caller's real-time priority. No sum runs in another order with another split,
so the output does not depend on the threads.

On the i5-13400, with the machine otherwise idle:

| Frames per call | Threads | Wall time / audio | CPU per minute of audio | Per call, median and 99th percentile |
|---|---|---|---|---|
| 8 (`voice-isolator-enhance`) | 1 | 3.5 | 207 s | |
| 8 | 4 | 0.94 | 216 s | |
| 8 | 6 | 0.73 | 229 s | |
| 1 (10 ms) | 4 | 1.06 | 222 s | 10.0, 18.1 ms |
| 2 (20 ms) | 4 | 0.85 | 197 s | 16.4, 23.1 ms |
| 4 (40 ms) | 3 | 1.05 | 179 s | 42.2, 46.5 ms |
| 4 (40 ms) | 4 | 0.84 | 188 s | 32.1, 46.5 ms |
| 6 (60 ms) | 4 | 0.82 | 184 s | 47.0, 62.3 ms |
| 8 (80 ms) | 4 | 0.91 | 186 s | 63.6, 111.6 ms |

Four P-cores keep up from 20 ms a call on; three do not at any length. The
products take about two thirds of the cycles, at 100 to 115 GMAC/s on the
model's shapes against the 164 the P-core's `vpdpwssd` reaches. A stream holds
about 320 MB once 12 s have passed: the weights, 61 MB and shared by the
streams of a model, and the attention's keys and values, 242 MB.

`voice-isolator-enhance` streams raw f32 48 kHz mono from stdin to stdout;
`--threads` sets its threads, by default one per core of the fastest kind, at
most 8, and `--lookahead` 0, 20 or 40 ms:

```sh
ffmpeg -i in.m4a -ar 48000 -ac 1 -f f32le - |
    voice-isolator-enhance --model model.safetensors | ffmpeg -f f32le -ar 48000 -i - out.flac
```

`voice-isolator-bundle CHECKPOINT OUT` writes the engine's model file, 61 MB
against the checkpoint's 233 MB: the matrices as the int8 rows the engine
quantizes them to, the rest and the metadata unchanged.

## Plugin

`libvoice_isolator.so` holds the LADSPA plugin `voice_isolator_native` for 48
kHz mono and `voice_isolator_native_deferred`, which runs it on a worker thread
(README) at least 20 ms at a time and up to 80 ms when behind. Use the deferred
label for live audio: a call of one frame takes a P-core and three more for
10 ms, which a host's audio thread does not have. The output is silent for the
latency, then the stream's output that late.

The first five ports are DPDFNet's, so a host drives either through the same
ones.

| Port | Direction | Meaning |
|---|---|---|
| 0 `Input`, 1 `Output` | audio | |
| 2 `Attenuation Limit (dB)` | control in | 0 to 100: the output is the voice and what the model removes that many dB down. 100 (default) keeps the voice alone, 0 passes the input; read every run, without a ramp |
| 3 `latency` | control out | 2047 + 480 × look-ahead frames: 3007 samples (62.6 ms) at 20 ms |
| 4 `Processing fault` | control out | 1 after a panic: the input passes through unprocessed until `cleanup` |
| 5 `Look-ahead (0 none, 1 20 ms, 2 40 ms)` | control in | 1 by default. A change starts the stream again at the new latency |

The model is `$VOICE_ISOLATOR_NATIVE_MODEL`, else
`/usr/share/voice-isolator-native/model.safetensors`; `instantiate` fails
without it. `$VOICE_ISOLATOR_NATIVE_THREADS` sets the threads, 1 to 32, by
default one per core of the fastest kind, at most 4.

```text
filter.graph = {
    nodes = [ { type = ladspa name = isolator
                plugin = /usr/lib/ladspa/libvoice_isolator.so
                label = voice_isolator_native_deferred } ]
    outputs = [ "isolator:Output" ]
}
```
