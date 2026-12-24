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
here. The backbone's matrices (the seven blocks') come turned by a randomized
Hadamard rotation of their input space, `H·D` with `D` fixed signs
(`ops::rotation`), and each input vector is turned the same way before it is
quantized, which keeps every product: the rotation spreads a vector's peaks
over all its values, so 8-bit activations of it lose no more than 16-bit ones
of the plain vector. They are uint8, asymmetric per vector, which AVX-VNNI's
`vpdpbusd` multiplies at twice the int16 rate; a CPU without AVX-VNNI takes
int16 activations of the rotated vectors, at half that rate, and its output
differs slightly. The band encoders and decoders keep int16 activations: their
inputs are no power of two wide, and they lose most to 8 bits. The time
attention keeps each band's keys and values of the last 1200 frames as int8
per head with an f32 scale; the queries are int8 per head too, the softmax
weights times each value's scale int16, and the scores and the weighted sum
are exact integer products. Layer norms, GELU, the Mamba convolutions, step
sizes, decays and scans, the attention across bands and the STFT stay in f32,
their `exp`, `erf` and `log1p` polynomials within 3e-6, but for the `exp` of
the scan's decays and of the softmax over the window: a cubic within 8e-5,
which takes 2% off the engine's cycles and leaves its SNR where it was.

SNR of the output against the upstream float32 stream at 20 ms look-ahead,
the upstream network's linear layers fake-quantized in PyTorch, everything
else in f32, on the first 6 s of `sample_1` to `sample_3` of the demo
(`demo/examples` of the upstream repository):

| Linear layers | Mean | Minimum |
|---|---|---|
| bf16 inputs, the upstream default on a GPU | 56.9 dB | 54.1 dB |
| int8 weights, int16 activations | 59.1 dB | 47.9 dB |
| int8 activations per vector in the backbone | 47.7 dB | 41.1 dB |
| uint8 activations per vector in the backbone | 52.0 dB | 44.0 dB |
| int8 activations per 128 columns | 52.7 dB | 45.7 dB |
| SmoothQuant (α 0.5), int8 activations per vector | 54.1 dB | 47.3 dB |
| SmoothQuant, int8 activations per 128 columns | 57.4 dB | 50.8 dB |
| rotation, int8 activations per vector | 58.8 dB | 51.6 dB |
| rotation, uint8 activations per vector (the engine) | 58.6 dB | 50.6 dB |
| rotation, int8 activations per 128 columns | 58.9 dB | 50.8 dB |

SmoothQuant needs each layer's activation peaks from calibration audio; the
rotation needs nothing, and narrower scales gain nothing on top of it.

The engine itself, by `voice-isolator/tools/fidelity.py`, on `sample_1` to
`sample_5` and `sample_10`, 12 s each: 49.4 dB mean, 44.1 dB minimum. Int16
activations gain nothing over it: the int8 keys and values bound it. The bundle
and the checkpoint give the same output bits, and so do 1 to 6 threads and any
frames per call or push sizes.

### Rejected

Against the engine's own output over the first 8 s of `sample_1`, where a
change of rounding alone moves it by 51 to 53 dB:

| Change | SNR |
|---|---|
| 8-bit softmax weights, one `vpdpbusd` pass instead of two | 46.5 dB |
| 4-bit keys, half the attention's memory traffic | 37.6 dB |
| 4-bit values | 31.7 dB |

Left out for what they cost against what they save:

- The feed-forward units that hardly move the output, 11% of them, at 58 to
  70 dB: only recordings tell which they are, the weights alone do not, and a
  voice unlike those recordings would lose without notice. About 2% of the
  cycles.
- Each band Mamba's output projections multiplied into the projection after
  them, 2% of the multiply-adds, exact but for the quantization: 1% of the
  cycles, for a second model file format.
- One level of Strassen, seven block products for eight, its sums in f32
  before each is quantized: on 46 tokens, a thread's share of a live call, the
  seven products alone take 3% less time than the eight, the additions make
  the whole a third slower, and each product loses 5 dB. `vpdpbusd` adds as it
  multiplies, so trading multiplications for additions gains nothing.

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
frame and direction for the Mamba across bands. The threads are kept together
on one hardware thread of each fast core, the caller during each call: free to
run anywhere, two of them met on the hardware threads of one core, and four
threads ran 10 ms blocks slower than two. More threads than fast cores take
slower ones too. Which core each takes is the scheduler's choice, so that a
real-time thread moves off one that another stream, or the audio server, keeps
busy. The workers follow the caller's real-time priority and flush denormals as
it does. No sum runs in another order with another split, so the output does
not depend on the threads.

On the i5-13400, once the 12 s window is full, CPU time per minute of audio by
`perf stat`, with other processes on 0.6 to 3 cores:

| Frames per call | Threads | Wall time / audio | CPU per minute of audio |
|---|---|---|---|
| 8 (80 ms) | 1 | 1.9 | 113 s |
| 4 (40 ms) | 1 | 2.1 | 123 s |
| 4 (40 ms) | 3 | 0.76 | 132 s |
| 4 (40 ms) | 4 | 0.59 to 0.61 | 139 to 143 s |
| 2 (20 ms) | 4 | 0.72 | 171 s |

Three P-cores keep up from 40 ms a call on, four with 40% to spare. A stream's
first 12 s cost less, while the window fills: measure past them. On one core
at 40 ms a call the uint8 products take 41% of the cycles, at 58 multiply-adds
per cycle, nine tenths of what `vpdpbusd` reaches; the time attention about a
quarter, bound by memory, since every call reads the 226 MB of keys and values
once, whatever its frames; the Mamba scans 10%, bound by their exponentials.
More threads cost up to a sixth more CPU: the all-core clock is lower, and
each mixing phase reads tokens another core wrote. The scan's states and decays lie
eight channels at a time, and the step weights 32 at a time, off the 4 KiB
strides whose loads waited on the stores before them. A stream holds about
320 MB once 12 s have passed: the weights, 61 MB and shared by the streams of
a model, and the attention's keys and values with their scales and sums, 249 MB.

Two streams at once need more fast cores than the six of the i5-13400: a 40 ms call
of each takes 43 to 51 ms at the median, at ordinary priority, so neither keeps up.

`voice-isolator-enhance` streams raw f32 48 kHz mono from stdin to stdout;
`--threads` sets its threads, by default one per core of the fastest kind, at
most 8, and `--lookahead` 0, 20 or 40 ms:

```sh
ffmpeg -i in.m4a -ar 48000 -ac 1 -f f32le - |
    voice-isolator-enhance | ffmpeg -f f32le -ar 48000 -i - out.flac
```

It loads the model the [plugin](#plugin) does unless `--model` names the release
checkpoint or a bundle. Both commands end with status 0 when done, 1 when the work
failed and 2 for a usage error, the reason on stderr.

`voice-isolator-bundle CHECKPOINT OUT` writes the engine's model file, 61 MB
against the checkpoint's 233 MB, and refuses another model's checkpoint: the
matrices as the int8 rows the engine quantizes them to, the backbone's rotated
(`.qr`), the rest and the metadata unchanged. The engine refuses a bundle of
unrotated backbone rows by name.

## On a GPU

`Model::load_vulkan` moves the backbone and the decoders to a GPU through
Vulkan compute; the STFT and the band encoders stay on the CPU. The model file
is the same: its int8 rows are turned back from their rotation and stored as
half floats, which the GPU multiplies directly. Activations are half floats
too, sums and the Mamba states floats. The attention's keys and values are kept
as on the CPU, int8 per head with a float scale: as half floats they took twice
the memory for 0.4 dB more. Each Mamba's output projections are multiplied into
the projection after them as they load. On the recordings of the CPU engine's
49.4 dB, the output is at 49.6 dB mean, 45.1 dB minimum.

A call is one submission of about 110 steps over 7 compute shaders, waited
for by `poll` on the fence's descriptor: NVIDIA's `vkWaitForFences` spins. The
weights are shared by the streams of a model.

It needs Vulkan 1.3, 64-bit integers, 16-bit floats in storage and arithmetic,
bytes in storage, full subgroups of 4 to 64 invocations with arithmetic and quad
operations, buffer device addresses and `VK_KHR_external_fence_fd`, and a CPU
with F16C. It prefers a discrete GPU to an integrated one. It has run
on a GTX 1660 Ti with NVIDIA's driver and on a Ryzen 7 5700U's Radeon with
Mesa's. On the GTX 1660 Ti, at 30 ms a call:

| | |
|---|---|
| CPU per minute of audio | 2 s, against 139 to 143 s on the CPU |
| GPU use | about 22%, 6.3 ms a call |
| Board power | 42 W, against 35 W idle |
| Video memory | 114 MB of weights, and 264 MB a stream, 242 of them the attention's keys and values |

A call's commands are recorded once for each number of frames and submitted
again, which NVIDIA's driver needs. With commands recorded anew each call,
driver 620.85 on an idle machine swapped in other shaders 5 to 13 s into the
use, after which it recompiled them: three calls took 150 to 310 ms instead of
7, and the voice broke up for 350 to 440 ms, in 6 loads out of 7. Neither a warm
shader cache, a wait before the first call nor
`VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT` prevented it. Recorded once, it
happened in none of 15.

On the 5700U's Radeon, 8 compute units that share the laptop's memory, a call's
passes take 19 ms for 30 ms of audio, 21 for 40 and 32 for 80. The attention's
6.3 are the same whatever the frames: it reads its whole past, 230 MB, once a
call, and an eighth of its arithmetic takes as long. Live, in the power-saving
profile, 40 ms a call are 59% of the GPU, 15 W for the whole processor and 3.3 s
of CPU per minute of audio, without a gap; four
processes that do nothing but copy memory cost it short ones. A Ryzen 5 5600H,
with 7 compute units, is 65 to 70% busy. Four things decide the speed there:

- Waves at once. The products are bound by their arithmetic, and one wave alone
  cannot keep a SIMD unit busy: 1 workgroup of multiplications takes 134 us, 36
  take 153. 4 tokens an invocation, in 64 registers, beat 8 and 12.
- Registers. A loop unrolled until it holds all 256 of them leaves one wave a
  SIMD unit, waiting for memory: the attention took several times as long.
- Banks of the shared memory. Invocations that read 128 bytes apart meet in one
  bank and queue: side by side, the products took a third less.
- Addresses. Each computed 64-bit address costs as much as several
  multiplications; constant offsets from a moving pointer are free.

The products load each weight once for the four invocations that use it, which
takes 5% off a call on the GTX 1660 Ti and 4% on the Radeon. Steps of 256
columns instead of 64 take 4% more off on the GTX and add 2% on the Radeon, for
longer sums in half floats; reading the inputs without shared memory, or 2
tokens and 8 rows an invocation, is slower on both.

An integrated GPU attends to the last 6 s instead of the 12 the model was
trained with, and any other to all 12. That takes 13% off the Radeon's call, 16
to 24% when others fill its memory, and 110 MB of it; the GTX would gain
nothing. On a minute of speech in four mixes of noise the output came within 0.1
dB of that of 12 s against the clean speech, and at worst 1.5 dB below it for a
second.

An integrated GPU has some memory of its own, 512 MB on both laptops, which the
desktop shares; what does not fit goes to the rest of the memory. There the
5700U reads 20 GB/s instead of 36, more than one channel carries: its modules
differ in size, so only part of the memory spans both channels, the likely
reason. A 40 ms call takes 22 ms with all of the engine inside, 24.6 with the
weights outside, 29 with the attention's past outside and 31.5 with both. The
first stream's memory is therefore taken before the weights', in a buffer for each
attention block, 60 MB, so that a desktop that leaves room for some of them slows
down only the rest: 7% off a call with 321 to 431 MB taken by others.

NVIDIA's compiler wants the opposite of the second: `attend.comp` takes 1.3 ms a
call on the GTX 1660 Ti with its loops unrolled and 11 without. It is built both
ways.

There is no fallback to the CPU. Without such a GPU `load_vulkan` returns an
error; if the GPU fails later, or does not answer within 2 s, the input passes
as it is until `Stream::reset`, and `Stream::failed` tells. Where the driver lost
the GPU it keeps passing until every stream and the model on that GPU are gone.
`voice-isolator-enhance` stops there with status 1; in a pipeline, `set -o pipefail`
keeps that status, without which the shorter file the encoder finished looks whole.

`glslc` (the `shaderc` package) compiles the shaders of
`voice-isolator/shaders` as the crate builds. `voice-isolator-enhance --vulkan`
runs a recording on the GPU, and `voice-isolator-enhance --vulkan-device` names
the GPU or says why there is none, without a model.

## Plugin

`libvoice_isolator.so` holds the LADSPA plugin `voice_isolator_native` for 48
kHz mono and `voice_isolator_native_deferred`, which runs it on a
[worker thread](deferred-plugins.md) at least 40 ms at a time and up to 80 ms
when behind. Use the deferred label for live audio: a call of one frame keeps
four P-cores busy for about 7 ms of its 10, which a host's audio thread does not
have. The output is silent for the latency, then the stream's output that late.

`voice_isolator_native_deferred_20ms` is the same plugin at least 20 ms at a
time, for 40 ms less delay. On the i5-13400 with four threads, 20 ms
calls take a fifth more CPU than 40 ms ones, and up to 5% of them ran past
their 20 ms when fed in real time. On the CPU, prefer the 40 ms label.

`voice_isolator_vulkan_deferred` runs the network [on a GPU](#on-a-gpu), 40 ms at
a time. `instantiate` fails without one the network runs on, with the reason on
stderr, so a host can offer the CPU's label instead. There is no label without
the worker: a run sleeps until the GPU is done, which no audio thread may do.

The worker's queue adds the host block, the least run and as long again for its
computing: 80 ms over the host block, 40 ms under the 20 ms label. With 10 ms
for the computing, which takes 26 ms for a 40 ms run, the voice broke up for a
few milliseconds at a time on a worker that kept up.

The first five ports are DPDFNet's, so a host drives either through the same
ones.

| Port | Direction | Meaning |
|---|---|---|
| 0 `Input`, 1 `Output` | audio | |
| 2 `Attenuation Limit (dB)` | control in | 0 to 100: the output is the voice and what the model removes that many dB down. 100 (default) keeps the voice alone, 0 passes the input; read every run, without a ramp |
| 3 `latency` | control out | 2047 + 480 × look-ahead frames: 3007 samples (62.6 ms) at 20 ms |
| 4 `Processing fault` | control out | 1 after a panic: the input passes through unprocessed until `cleanup`; or once the GPU failed: until `activate`, or, when the driver lost the GPU, until the process has cleaned up every instance on it |
| 5 `Look-ahead (0 none, 1 20 ms, 2 40 ms)` | control in | 1 by default. A change starts the stream again at the new latency |
| 6 `Pause in silence` | control in | 0 by default. On, from 0.5, the network [rests while nobody speaks](#pause-in-silence); read every run |

### Pause in silence

With the port on, Silero VAD, as the [voice gate](deepfilternet3.md#voice-gate)
hears with it at sensitivity 1, listens to the input, and the network stops 1 s
after the detector last heard speech until it hears it again. Its state waits as
it is. The frames in between take a mask that removes them whole, so the output
fades through the synthesis windows and holds what the attenuation limit keeps
of the input. The latency stays. The network always runs for the first 3 s, to
learn the background.

In steady noise with nobody speaking it rests all the time after those 3 s; in
recordings that are mostly speech, 4 to 24% of it. The detector hears a word only
once it began: a breath 30 dB below the voice before a sentence was lost, 250 ms
of it, and once the first 60 ms of a word were up to 15 dB softer. At
sensitivity 2 the start of a word 23 dB below the voice went too.
`voice-isolator-enhance --pause` does the same to a recording.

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
