# VoxLock

VoxLock extracts one speaker, given a few seconds of their voice, from a 16 kHz
mixture. Its causal BSRNN network has 27M parameters and runs every 8 ms
(STFT 512, hop 128) with 24 ms of algorithmic latency. An ECAPA encoder (5.1M
parameters) turns the voice sample into attention keys and values once per
speaker; it costs 36 ms and stays in f32.

## Cost

About 260M multiply-adds per frame, 32.5 G/s:

| Part | MAC per frame | Share |
|---|---|---|
| Band BiLSTM (6 blocks, 128→256, over the 32 bands of one frame) | 151M | 58% |
| Time LSTM (6 blocks, 128→256, one per band, state carried) | 76M | 29% |
| Projections, attention, subband encoders | 19M | 7% |
| Masker (32 MLPs 128→512→512→4·width) | 11M | 4% |

The published ONNX `int8` (ORT dynamic quantization of the LSTMs only) costs on
one core:

| CPU | 20 ms quantum | 80 ms quantum |
|---|---|---|
| i5 P-core (AVX-VNNI) | 32–35 s/min | 20–21 s/min |
| Ryzen 7 5700U (AVX2, no VNNI) | 64–65 s/min | 45–46 s/min |

The 5700U does not run it in real time at 20 ms. Without VNNI, 41% of its cycles
go to ORT's u8×s8 kernel (`vpmaddubsw`, `vpmaddwd`, `vpaddd`) and 33% to f32 FMA
in the layers it leaves unquantized.

## Numerics

Every matrix product takes int8 weights, one scale per output row, and sums
exactly in `i32`. The activations are of one of three kinds:

| Layers | Activations |
|---|---|
| Time LSTM, both projections, masker | uint8 per vector, rotated first |
| Band BiLSTM | uint8 per vector |
| Subband encoders, attention query and output | int16 per vector |

```text
w scale[i] = max(|w[i,:]|) / 127      q in [-127, 127]

int16: x scale = max(|x|) / 16383     xq in [-16383, 16383], rounded half away from zero
       y[i]    = (Σj q[i,j] · xq[j]) · w scale[i] · x scale

uint8: x scale = (max(x) - min(x)) / peak     zero = round(-min(x) / x scale)
       xq      = clamp(round(x / x scale) + zero, 0, peak)
       y[i]    = (Σj q[i,j] · xq[j] - zero · Σj q[i,j]) · w scale[i] · x scale
```

- `peak` is 255 on a CPU with AVX-VNNI, whose `vpdpbusd` sums four such products
  exactly, and 127 on plain AVX2, whose `vpmaddubsw` adds them in pairs in 16
  bits: activations of 7 bits never saturate it.
- The rotation is a Hadamard transform with fixed random signs
  (`ops/src/rotation.rs`). It spreads a vector's peaks over all its values, so 8
  bits hold them, and the same rotation of the weight rows keeps every product.
  The band BiLSTM goes without: rotated, it is 2 dB further from f32 on the worst
  excerpt with 7 bits and 4 dB with 8.
- The attention keys and values are int16 per vector, half the 9.8 MB they take
  in f32. The query and the softmax weights are scaled to int16 so that their
  sums over them stay within `i32`.
- `exp` is the polynomial of `ops/src/gru.rs` (degree 5 after range reduction)
  in the softmax and the masker's sigmoid and tanh, and a cubic within 8e-5 in the
  LSTM gates.
- Biases, layer norms, group norms and the complex mask stay in f32.

### Fidelity

SNR of the output against ORT f32 over 20 excerpts of 20 s, eight of AMI meetings
and twelve of mixtures of LibriSpeech voices, half of these through DeepFilterNet3:

| Activations | CPU | Mean | 10th percentile | Minimum |
|---|---|---|---|---|
| The engine's | i5 (8 bits) | 47.3 dB | 34.1 dB | 31.6 dB |
| The engine's | Ryzen 5 5600H (7 bits) | 44.5 dB | 32.1 dB | 29.1 dB |
| int16 throughout | Ryzen 5 5600H | 47.4 dB | 33.1 dB | 32.6 dB |

The other measurements of this section and the next take int16 activations in every
layer, or in all but the band BiLSTM where a table says so. int16 activations, the degree-5 `exp` and int16 keys and
values each change the output by less than the weights do: alone, each matches f32
to 83–87 dB on the hardest recordings. What error remains comes from the int8
weights, and it is not chaotic error growing through the recurrent state.

SNR of the output against ORT f32, on the Krisp Voice Isolation benchmark
(265 recordings, 5.6 h, the voice sample taken from the loudest 3 s of the first
15 s):

| Numerics | Mean | 5th percentile | Minimum |
|---|---|---|---|
| int16 | 45.7 dB | 33.4 dB | 19.5 dB |
| int16, band BiLSTM uint8 | 45.6 dB | 33.4 dB | 19.1 dB |

On the first 60 s of 30 recordings, int16 scores 43.6 dB mean and
24.0 dB minimum against 42.0 and 22.0 for the published `int8`, 30.5 and 19.4
for `int8-full` and 40.6 and 0.2 for `fp16`, which loses one recording
(`phone_calls/116`) entirely. The 5700U gives the published `int8` the same
fidelity as the i5, so the saturating u8×s8 kernel does not cost it fidelity.

### Word error rate

Parakeet TDT 0.6B v2 on the same 265 recordings, NeMo text normalization, corpus
WER:

| Output | WER | Leaked words/min |
|---|---|---|
| Mixture | 23.21% | 66.49 |
| ORT f32 | 5.23% | 0.07 |
| int16 | 5.24% | 0.07 |
| int16, band BiLSTM uint8 | 5.24% | 0.07 |

The model card reports 4.95% for f32 and 5.11% for the published `int8`. The
mixture scores the same here, so the f32 gap most likely comes from the voice
sample; the rows of this table share one and compare with each other.

### Rejected

- 8-bit activations on the time LSTM inputs without the rotation: −7 dB on the
  worst recording.
- Tiles of 5 vectors in the uint8 product, for the 5 frames of a deferred run: no
  faster than one of 4 and one of 1.
- f32 weights for one group of layers: at most +1.5 dB mean, and no group fixes
  the worst recordings.
- Vulkan compute: a call is about 240 dependent recurrent steps, and a step of
  the LSTMs' size took 36 to 115 µs on a Radeon Vega 8 and a GTX 1660 Ti, so 6
  frames a call run slower than on the CPU. Batching 128 frames, which only a
  whole recording allows, would bring a 132 s call to about 20 s on the Vega and
  6 s on the GTX against 17 s on 8 threads of the 5700U. For `voxlock-diarize`
  only the speaker embeddings suit a GPU, under a third of its time.

## Engine

The `voxlock` crate reads `model.safetensors`, checking each tensor's name,
dtype and shape, and quantizes the separator as it loads; it refuses CPUs
without AVX2 and FMA. `Model::enroll` takes at least 3 s of the speaker (a
longer sample gives its loudest 3 s within the first 30 s) and computes the
voice's spectrum, keys and values once. Its speaker encoder and fusion
weights, about 21 MB in f32, are read again from the open model file at each
enrollment and released after it, so a model holds only the separator while it
runs; `Model::load_with_embeddings` keeps them for `Model::embed`.
`Separator::frames` runs up to
`MAX_FRAMES` (6) consecutive 512-sample frames for live audio, and `isolate` a
whole call with the reflected center padding, overlap-add and gain of the Python
package. `voxlock-isolate` wraps `isolate` for raw f32 16 kHz mono; `--threads`
sets its threads, by default one per core of the fastest kind, at most 8:

```sh
ffmpeg -i call.m4a -ar 16000 -ac 1 -f f32le - |
    voxlock-isolate | ffmpeg -f f32le -ar 16000 -i - out.flac
```

Without `--voice`, a file as the [plugin](#plugin) takes, it enrolls the loudest
3 s in the first 15 s of the call. This command and `voxlock-diarize` load the
model the plugin does unless `--model` names a release checkpoint or a bundle, and
every command ends with one of these statuses, the reason on stderr:

| Status | Meaning |
|---|---|
| 0 | done, or `--help` printed |
| 1 | the work failed: a file, the model, the audio or the output |
| 2 | usage error: nothing was read or written |

`voxlock-bundle CHECKPOINT OUT` writes the engine's own model file, 42 MB
against the checkpoint's 109 MB (37.5 MB with `xz -6`), and refuses a file that
is not a VoxLock checkpoint: the matrices of the separator and of the speaker
encoder's embedding head as the int8 rows the engine quantizes them to, rotated
where the layer is, the rest in f32 as the engine reads it. Either file loads
to the same output and the same embeddings, bit for bit, with activations of 8
bits and of 7.

The frames of one call share each weight load: every layer except the time
LSTM's recurrence takes all bands of all frames as one batch
(`ops::matmul_w8a16`, `ops::matmul_w8a8`), and the time LSTM 16 bands of each
frame. The integer sums are exact, so the number of frames per call does not
change the output. The LSTM gates, softmax and masker `tanh` run 8 lanes wide.

Each `Separator` keeps a second thread. A call runs in 15 phases, or 17 with the
presence detector below, each split
into two tasks (a half of the bands, or a direction of the band BiLSTM) or one
per frame, and either thread takes the next task of the current phase. The
worker sleeps between calls; a task it does not reach in time, the caller runs,
so without it the call still completes, with the same bits. A thread waiting
for the other's task spins for 50 µs and then sleeps on a futex, since a
real-time caller that only spun would keep a preempted worker off its CPU. The
worker may run on any CPU the process may use except the caller's core and its
SMT siblings, which share the multiplier the products wait on; the affinity
follows the caller's CPU, read at each call, and with no other core left the
caller runs every task. The worker follows the caller's real-time priority
at each call, as `SCHED_FIFO` where the process may set it; for a deferred
plugin's worker, whose own priority comes from RTKit, it is asked of RTKit
too, and the worker returns to ordinary priority when the caller does. On
two physical cores a call takes 54% of the wall time of one thread on the i5
and on the 5700U, for 4–5% more CPU; confined to one core it costs what one
thread does.

For whole recordings, `Separator::with_threads` splits each phase into one task
per thread, a group of bands or a direction of the BiLSTM over a group of
frames, and takes three frames per thread in a call, so that each thread's
products keep the rows per weight load of two threads at six frames. Every
thread is pinned to its own physical core, fastest first, the caller during
each call only, and a thread that works alone is not pinned; no sum is split, so the output is the same for any thread count.
Over a 132 s call on the 5700U:

| Threads | Wall time | CPU |
|---|---|---|
| 2 | 47.3 s | 93 s |
| 4 | 26.4–26.7 s | 103–104 s |
| 6 | 20.3–21.1 s | 113–118 s |
| 8 | 17.3–17.4 s | 133–135 s |

`tools/reference.py` has the network in numpy with int16 or uint8 activations,
not rotated. On the first 60 s of the 30 recordings, the engine with int16
activations matches it to 94.6 dB mean and 71.4 dB minimum
(`phone_calls/116`), where either one is 24 to 50 dB from f32: what separates
them is float rounding (sum order, FFT), far below the quantization error. With
uint8 band activations, the reference of those numerics matches the engine to
63.9 dB mean and 44.0 dB minimum, since a float difference that moves an
activation across a rounding boundary costs a whole uint8 step; against f32 both
score 43.4 dB mean, 25.1 and 25.0 dB minimum.

CPU time per minute of audio on one core with int16 activations, uint8 ones in
the band BiLSTM on the i5, by frames per call:

| CPU | 2 frames | 3 frames | 6 frames |
|---|---|---|---|
| i5 P-core (AVX-VNNI) | 25.5 s | 22.9 s | 20.2 s |
| Ryzen 7 5700U (AVX2) | 45.0 s | 42.1 s | 40.3 s |

A 20 ms quantum gives 2 to 3 frames per call. There the engine takes 21–34% less
CPU than the published `int8` at 20 ms on the i5, and 29–35% less on the 5700U,
where it runs in real time and `int8` does not. At 6 frames it costs what `int8`
does at 80 ms on the i5, and 11% less on the 5700U.

Against that, the engine's activations take 23% fewer cycles at 6 frames a call on
the 5600H, 103 G per minute of audio, and 26% fewer instructions on the i5. One i5
P-core then spends 20.7 s per minute of audio at 2 frames a call, 18.7 s at 3 and
16.0 s at 6.

Loading the model and enrolling a voice take 0.15 s more. The products
take about two thirds of the cycles. Each call streams the weights it uses
from memory once, the masker's 10.6 MB among them, so fewer frames per call cost
more.

### Resting without the speaker

`Separator::rest_absent`, off by default and experimental, stops a frame after the
second of the six blocks while the enrolled speaker is absent, and gives silence for
it. The decision comes from the activations there (`voxlock/src/presence.rs`): each
band's 128 values, normalized, become 16, and a GRU of 96 over all bands and the
frame's level against the voice sample's scores every fourth frame, 32 ms. The
speaker stays present for 320 ms after the last score above the threshold. It hears
no later frame, so it adds no delay; the overlap-add fades each edge. Blocks 3 to 6
keep their state across the frames that skip them.

The detector learned from 1200 conversations of 30 s of an enrolled person and one other
made of LibriSpeech voices: turns alone, together and silent, a simulated room for
each voice, the other of the same sex in three of four and 0 to 20 dB below, noise
20 to 45 dB below, and 70% of the conversations through DeepFilterNet3. The
threshold misses 2% of the person's audible speech on conversations of voices held
out. [Tools](#tools) tells how to make it again.

Over 29 stretches of 2.5 min of AMI meetings on the 5600H, 5 frames a call:

| | Whole network | Resting |
|---|---|---|
| Cycles | 100% | 58% |
| Frames past the detector | 100% | 35% |
| The person's speech lowered by more than 10 dB | 2.7% | 2.3% |
| Others' speech lowered by less than 10 dB | 12.3% | 12.1% |

It saves work and does not isolate better: which other voice leaks changes from
stretch to stretch, since the later blocks resume from an old state. Against the
whole network's output, resting lowers 1.2% of the person's speech by more than 10
dB, 10.8% in the worst stretch, and matches the rest to 27 dB on average. While the
person speaks it saves nothing.

### Keeping some of the original

`Separator::keep_original`, off by default, mixes a share of the input into each
frame in which the detector above hears the speaker, in place of as much of the
separated voice. What the network cuts from their speech then stays audible at that
level; the frames without them are the network's alone. The overlap-add fades each
change, and the detector costs 1% more cycles. Over the same 29 stretches:

| Original | The person's speech lowered by more than 20 dB | By more than 10 dB | Others' speech away from the person's, median | Within 0.5 s of it |
|---|---|---|---|---|
| none | 1.87% | 2.7% | -46 dB | -23 dB |
| -20 dB | 0.20% | 2.5% | -41 dB | -17 dB |
| -15 dB | 0.08% | 2.3% | -41 dB | -13 dB |
| -12 dB | 0.08% | 1.8% | -41 dB | -11 dB |
| -9 dB | 0.08% | 0.1% | -41 dB | -8 dB |

The price is the others around the person's words, and wherever the detector takes
them for the person: at -9 dB a third of their speech away from the person's is
lowered by less than 10 dB, against 12% with none.

## Plugin

`libvoxlock.so` holds three LADSPA plugins for 48 kHz mono, and the first two again
as `_deferred` labels on a [worker thread](deferred-plugins.md):

| Label | Inputs | Voice |
|---|---|---|
| `voxlock_native` | `Input` | the saved one, else the loudest of the first speech heard, saved |
| `voxlock_native_raw` | `Input`, `Raw` | as `voxlock_native`, with the voice gate on `Raw` below |
| `voxlock_native_media` | `Input` | the loudest of the first speech heard, kept in the process and never saved |

Build it with `cargo build --release -p voxlock`: unwinding, the release
default here, lets it catch a panic at the C ABI (`plugin-guard`), as every
plugin here does, and costs it nothing measurable. A panic fails `instantiate`, or turns a running
instance into a pass-through of its input until `cleanup`, with a fault file for
BigSound in `$XDG_RUNTIME_DIR/bigsound/faults`. It resamples to 16 kHz, streams through
the separator one hop to `MAX_FRAMES` frames per call, as many as the host's
block completes under one decision, and resamples back, so the
separated output stops at 7.6 kHz. While it does not separate, it passes the 48
kHz input through as late as the separated output, at full bandwidth. It fades
to the input over 8 ms, and to the separated output over 125 ms, a fade that
starts over whenever the voice gate on `Raw` hears speech start: the separator
removes 8 to 42 dB of a word's soft start, a breathy or unvoiced sound below the
voice, which the denoiser before it keeps, and the slower fade keeps it at the
cost of another voice's first syllable.

With the speech gate on, a frame is separated while Silero VAD hears speech,
with the voice gate's decision at its normal sensitivity (speech opens it, 320
ms of quiet closes it), or while any hop of its window reaches -60 dBFS. The
separator rests otherwise. A denoiser placed before the plugin, DPDFNet or
DeepFilterNet3, then leaves VoxLock only the speech to work on, anyone's, and
its pauses pass at full bandwidth. That needs the denoiser to leave the pauses
quiet: alone, VoxLock hears room noise above the level and separates
throughout, which also lowers that noise. VoxLock's detector adds no delay, as
it hears only chunks already in. The level needs no detector: a frame's window
holds a hop three hops before the frame's output does, so the first sample of
any audible onset already comes out separated, and so does the last before
silence. The detector bridges the quieter moments inside speech; each hop
follows its decision after the chunk before the hop's own, so the output does
not depend on the block size. When the separator starts again, it first runs
the three frames back, the frames whose overlap-add its first output completes,
with the state it had before the pause: started from zero, it would take a
while to hold the voice again and let other voices through meanwhile.

A denoiser's voice gate quiets its pauses but adds its look-ahead: DeepFilterNet3
delays 40 ms without its gate and 66 ms with it (DPDFNet 60 and 66), and VoxLock adds 36. VoxLock can run that gate itself, on the
microphone, with the look-ahead the denoiser's delay and its own already give:
turn the denoiser's gate off, use `voxlock_native_raw` with the microphone on
`Raw` as well, set `Raw
lead` to the denoiser's delay without its gate (DeepFilterNet3 1919 samples,
DPDFNet 2880) and `Voice gate depth` above 0. The gate is
the denoiser's (`silero_vad::VoiceGate`), with the same detector and
sensitivity. Its gain applies to the output, and a frame is separated while the
gate is open anywhere over the microphone samples its window stands for, or
while its window reaches -60 dBFS after the gain the gate applies; VoxLock's own
detector then only enrolls. Whether `Raw` gates, the lead and the detector are
read at the first run.

| Port | Direction | Meaning |
|---|---|---|
| 0 `Input`, 1 `Output` | audio | |
| 2 `latency` | control out | 1725 samples (35.9 ms): 511 at 16 kHz for the overlap-add and the hop, and 96 for each resampler |
| 3 `Processing fault` | control out | 1 after a panic: the input passes through unprocessed until `cleanup`. A non-finite separator output instead restarts the separator and fades to the input |
| 4 `Isolating` | control out | 1 once a voice is enrolled, also in the pauses the speech gate passes through; 0 before that and while a worker that fell behind passes the input |
| 5 `Speech gate` | control in | 1 (default): the separator rests while no one speaks; 0: it also works on the pauses, where alone it lowers the noise |
| 6 `Raw` | audio in | `voxlock_native_raw` only, as are the ports below: the microphone before the denoiser, for the voice gate; may stay unconnected |
| 7 `Raw lead (samples)` | control in | how far `Input` lags `Raw`: the denoiser's delay without its gate |
| 8 `Voice gate depth (dB)` | control in | 0 (default): no gate; above 0, the gate on `Raw` and how far it lowers the pauses |
| 9 `Voice detector (0 Silero, 1 FireRedVAD)` | control in | the gate's detector |
| 10 `Voice sensitivity (1 sensitive, 3 normal, 5 strict)` | control in | the gate's sensitivity, 3 by default |
| 11 `Rest while the voice is absent (experimental)` | control in | 1: silence, at less cost, while the enrolled voice is absent ([above](#resting-without-the-speaker)); 0 by default |
| 12 `Original kept with the voice (dB, -40 none)` | control in | -40 (default): none; up to -9, the level at which the input joins the output while the enrolled voice is present ([above](#keeping-some-of-the-original)), read at every run |

`voxlock_native_deferred` and `voxlock_native_raw_deferred` run the capture
plugins on a [worker thread](deferred-plugins.md) and end with one audio output
per audio input, `Input (delayed)` and `Raw (delayed)`: that input delayed by the
worker's queue as `Output` is, without VoxLock's own latency. Their `latency`
adds the worker's starting delay, one host block and 50 ms: the worker runs
the separator on 40 ms at a time, where it costs a fifth less per second than
on 10 ms (on the 5600H, 35 s of CPU per minute against 45), and a worker behind
runs every 10 ms block waiting, up to 80 ms, at once. A worker that falls more
than 60 ms behind rests the separator, passing the input as it does in pauses,
until it has caught up, and a separating run slower than its audio rests it
for 2 s, then 4, 8 and at most 16 while each next try is as slow, a pause
between tries leaving the backoff as it was: under a load
that leaves too little CPU, other voices come through instead of the voice
breaking up, and each try costs at most one short gap.

PipeWire 1.6 shows a filter-chain's input controls in the node's `Props` and
not its output controls, so an application cannot read `Isolating`; the saved
voice file below tells it instead.

The model is `$VOXLOCK_NATIVE_MODEL`, else
`/usr/share/voxlock-native/model.safetensors`; `instantiate` fails without it.
The voice is `$VOXLOCK_NATIVE_VOICE`, else
`$XDG_DATA_HOME/voxlock-native/voice.f32` (`~/.local/share/...`): 3 to 30 s of
the speaker, raw f32 little-endian 16 kHz mono, the format `voxlock-isolate
--voice` reads. A voice file that exists but does not enroll fails
`instantiate`. Without the default file, the plugin enrolls the first 6 s of
speech it hears, the chunks Silero VAD scores at 0.5 or more; a worker thread
keeps the loudest 3 s, enrolls them and saves them as the default file,
readable by its owner only, unless another instance saved one first, and run()
only hands it the samples. Where several people speak in those 6 s, the
loudest 3 s may be another's than the first speaker's, or hold more than one
voice. The next stream starts with that voice; deleting the file makes the
plugin learn the voice again. `voxlock_native_media` reads and writes no voice
file: it learns a voice from the audio in the same way and keeps it for the
instances the process makes later, as mpv does on each seek. The next file of a
playlist is one of those: it is separated for the voice of the file before until the
process ends. Over a noisy call
it learned the voice after 30–35 s; until then the audio passes through.

```text
filter.graph = {
    nodes = [ { type = ladspa name = voxlock
                plugin = /usr/lib/ladspa/libvoxlock.so label = voxlock_native_deferred } ]
    outputs = [ "voxlock:Output" ]
}
```

After DeepFilterNet3, both on worker threads, with the gate on `Raw`, fed
DeepFilterNet3's input as late as its output:

```text
filter.graph = {
    nodes = [
        { type = ladspa name = dfn plugin = /usr/lib/ladspa/libdfn3_ladspa.so
          label = deep_filter_net3_rs_mono_deferred control = { "Voice gate depth (dB)" = 0 } }
        { type = ladspa name = vox plugin = /usr/lib/ladspa/libvoxlock.so
          label = voxlock_native_raw_deferred
          control = { "Raw lead (samples)" = 1919 "Voice gate depth (dB)" = 40 } }
    ]
    links = [
        { output = "dfn:Audio In (delayed)" input = "vox:Raw" }
        { output = "dfn:Audio Out" input = "vox:Input" }
    ]
    inputs = [ "dfn:Audio In" ]
    outputs = [ "vox:Output" ]
}
```

ffmpeg's `ladspa` filter and mpv's `lavfi` run the mono plugins. They pass the
plugin the stream's rate and one instance per channel, so the chain resamples to
48 kHz and mixes to mono first; `latency=1` drops the plugin's latency from the
start and pads the end, so the output lines up with the input and the video.
Speaker isolation of a film in mpv, in `mpv.conf`:

```text
af=lavfi=[aresample=48000,aformat=channel_layouts=mono,ladspa=file=/usr/lib/ladspa/libvoxlock.so:plugin=voxlock_native_media:latency=1]
```

A whole file through ffmpeg needs a given voice: ffmpeg runs faster than the
plugin learns one in the background, and can reach the end with nothing
separated. With 3 to 30 s of the speaker, here from the 20th second, separating
throughout (`c0=0`, the speech gate off):

```sh
ffmpeg -ss 20 -t 10 -i in.mkv -ar 16000 -ac 1 -f f32le voice.f32
VOXLOCK_NATIVE_VOICE=voice.f32 ffmpeg -i in.mkv -af 'aresample=48000,aformat=channel_layouts=mono,ladspa=file=/usr/lib/ladspa/libvoxlock.so:plugin=voxlock_native:latency=1:c=c0=0' out.flac
```

`VOXLOCK_NATIVE_THREADS`, 1 to 32, separates on that many threads as
`with_threads` does; it is for converters, never live audio, and a value out of
range fails `instantiate`. Over a 132 s call on the 5700U, the ffmpeg chain
takes 52 s on the live two threads and 27 s on eight, for 173 s of CPU, more
than `voxlock-isolate` as each call holds only the frames of ffmpeg's block; a
larger block (`asetnsamples`) saves nothing on two threads, as ffmpeg's 3072
samples already complete a batch of six frames and one of two.

Under `applyplugin` the plugin takes 20 s of CPU per minute of audio on an i5
P-core. In a PipeWire filter-chain on the 5700U, with a 2048-sample quantum, it
keeps the audio thread busy 39–46% of each cycle, 70–85% on one thread, for 7%
more CPU, and its output matches the plugin run offline on the input the filter
received to 38–44 dB, the difference the recurrent state leaves from starting
at another sample.

DeepFilterNet3 then VoxLock gating on `Raw`, under PipeWire on the 5700U,
takes 43 s of CPU per minute of a call that speaks for 38 s; with one separator
call per chunk of the detector instead of per run of one decision, it took 49 s
for the same output.

CPU over a 10 min 39 s recording of 10 minutes of room noise and then 34 s of
speech, on the i5:

| Chain | Delay | CPU |
|---|---|---|
| VoxLock alone | 36 ms | 415 s |
| DeepFilterNet3 with its voice gate, VoxLock | 102 ms | 34 s, 11 s of it DeepFilterNet3's |
| DeepFilterNet3 without, VoxLock gating on `Raw` | 76 ms | 33 s, 9 s DeepFilterNet3's |
| DeepFilterNet3 without, VoxLock | 76 ms | 75 s, 10 s DeepFilterNet3's |
| DPDFNet without, VoxLock | 96 ms | 81 s, 40 s DPDFNet's |

Gating on `Raw`, the chain's output is the one with DeepFilterNet3's gate 26 ms
earlier, to 29 dB over that recording, and its pauses sit at -93 dB against -93.
Over a minute of a call that speaks for 38 s, it separates 4% more hops than the
chain with DeepFilterNet3's gate, for 3% more CPU on the 5700U: the gate stays
open over every microphone sample a frame's window stands for. In the stretches
of 10 Krisp recordings where only another person speaks, it leaves -83.7 dB of
them against -81.9, and the primary speaker comes out at 38.6 dB against 37.0
from the separator run throughout. A faint voice near the threshold can tip
either gate on the hop grid alone: shifting that call by 360 samples closes
DeepFilterNet3's own gate over its last 16 s and sends 30% fewer hops to the
separator.

Without its gate, DeepFilterNet3 leaves 3.7% of the noise's hops above -60
dBFS, and each wakes the separator for its frames and their warm-up. Over the
pauses the output is the denoiser's, sample for sample, but where the separator
woke. In the stretches of 10 Krisp recordings where only another person speaks,
DPDFNet then VoxLock leaves -80.7 dB of them on average with the gate, and -79.8
without; the worst recording, whose distant voice stays below the level and
Silero's threshold, leaves -71.6 dB against -87.2.

## Speakers of a recording

The speaker encoder is WeSpeaker's VoxCeleb ECAPA-TDNN, kept frozen while
VoxLock trained, and the checkpoint holds its embedding head, which the
separator does not use. `Model::embed` runs it, on a model from
`Model::load_with_embeddings`, which adds the 15 MB the plugin and
`voxlock-isolate` leave out: the three blocks' outputs joined
and mixed, attentive statistics pooling with the global context, batch norm and
the projection to 192, unit length. Against WeSpeaker's PyTorch model on 40
segments of a meeting, 0.5 to 10 s long, the cosine is 1.000000 with f32 head
weights and 0.9995 at least with the int8 rows both model files use, where two
different segments score 0.36 at the median. One core of the i5 takes about 23
ms per second of audio, two thirds of it in `ops::matmul_t`.

VoxLock alone does not split a meeting where everyone talks at the same level.
On AMI meeting ES2004a (17.5 min, two women and two men, 130 s of overlap), each
speaker's track from the headsets' mix passes the other speaker of the same
gender at 0 to -3 dB: the network isolates whoever is loudest and nearest, the
caller of its training, and confuses voices of one gender. The same happens with
the original package's f32 ONNX model, to the decimal.

`voxlock-diarize` tells who speaks when among speakers whose voice samples it is
given, and writes a track per speaker:

```sh
ffmpeg -i meeting.m4a -ar 16000 -ac 1 -f f32le - |
    voxlock-diarize --voice ana=ana.f32 --voice rui=rui.f32 --out tracks
```

It runs [pyannote's segmentation](pyannote-segmentation.md) over 10 s windows
every 2.5 s, which tells how many speak in each 17 ms and when they overlap, and
embeds each window's speakers' lone speech. The embeddings are clustered
(centroid linkage, cosine 0.6); each known voice claims the cluster of 10 or more
most like it, and every other such cluster stands for someone not enrolled. A
window's speaker takes the known voice nearest its embedding, or no name when an
unclaimed cluster is nearer or, outside the claimed clusters, when the cosine to
that voice is below 0.5. Each frame takes the mean speaker count of the
windows covering it, as pyannote does. A track is the recording itself where
its speaker talks alone, VoxLock's extraction, with 1 s of lead-in, where they
talk over someone, and silence elsewhere; `turns.tsv` lists each turn. On two
AMI test meetings, with 4 s of each speaker as their sample, on 8 threads of the
5700U, without that least cosine:

| Meeting | Speakers | Missed | False alarm | Confusion | Diarization error | Time |
|---|---|---|---|---|---|---|
| ES2004a, Silero VAD and embeddings | 2 women, 2 men | 24.7% | 9.0% | 9.4% | 43.1% | |
| ES2004a, `voxlock-diarize` | 2 women, 2 men | 14.6% | 3.9% | 3.9% | 22.4% | 71–75 s for 17.5 min |
| IS1009a, `voxlock-diarize` | 4 women | 8.9% | 6.3% | 6.7% | 22.0% | 60 s for 14 min |

On ES2004a the tracks keep their speaker at -0.1 to -0.7 dB and the others at
-12.7 to -41.9 dB; 35% of the overlap is found as such, and 76% of what is
marked as overlap is. On IS1009a the speaker who talks least, 72 s, leaks into
two tracks at -3.6 and -5.6 dB and loses 3.9 dB of her own; the others stay at
-9.8 to -67.3 dB. `voxlock-isolate` takes 139 s for one speaker of ES2004a.

With only two of the four enrolled, the time each track wrongly holds while only
the others talk stays at 5 to 27 s on ES2004a and 6 to 44 s on IS1009a, and on
ES2004a the others stay at -11.0 to -36.2 dB in the two tracks. Naming each
window by its nearest known voice alone gave FEE016's 159 windows to FEE013,
whose voice is the nearest to hers (cosine 0.66 against 0.76 for FEE013's own),
and her speech passed in that track at 0.0 dB.

Someone not enrolled who talks too little for a cluster of their own can still pass
as an enrolled voice like theirs. An 8 s guest in a minute of one enrolled man was
left out of his track for four voices of six and kept for two; without the least
cosine, all six were in it. In a scoring apart from the table's, the least cosine
moved the diarization error from 22.9% to 23.6% on ES2004a, from 23.5% to 23.0% on
IS1009a and from 16.9% to 17.2% on TS3003a. In TS3003a, where one cluster holds all
four speakers, enrolling only the three quiet ones gives them the 760 s in which the
fourth talks.

Live, only VoxLock fits. The segmentation needs 10 s windows and a
bidirectional LSTM, and an embedding needs about 1.5 s of speech: over 1.5 s
windows of VoxLock's output, a threshold on the similarity to the enrolled voice
that keeps 62% of the wearer's windows still keeps 16% of the others'. VoxLock
keeps the voice of whoever is nearest the microphone; with each AMI wearer's
own headset as the input, it lowers the others from -2.9, -10.0, -11.1 and -20.2
dB under the wearer to -4.0, -13.7, -14.9 and -42.3 dB.

## Tools

`voxlock/tools` holds a program for the engine's fidelity and those that made the
presence detector.

### Scoring the numerics

`reference.py` is a numpy reimplementation of `chunk.onnx` built from
`model.safetensors`, 127 dB against ORT f32, and `fidelity.py` the scorer. They need
`numpy` on OpenBLAS (netlib's reference BLAS is too slow), `onnxruntime`,
`soundfile` and the `voxlock` Python package.

```sh
fidelity.py --snapshot ~/.cache/huggingface/hub/models--arbazsiddiqui--voxlock/snapshots/<rev> \
    --cache out/fp32 --audio 'krisp16/*/*/mix.wav' --seconds 60 --jobs 6 \
    --choice 'engine:weights=w8,activations=a16,exp=poly,kv=i16' \
    --choice 'published:onnx=int8'
```

A choice is `name:key=value,...`: `weights` (`f32`, `w8`), `activations`
(`f32`, `a16`, `a8`), `exp` (`exact`, `poly`), `kv` (`f32`, `f16`, `i16`);
`a8=`, `a16=` and `f32=` set the activations of the layers matching `+`-joined
patterns (`block*.band_comm.ih`), `float_weights=` keeps those layers in f32.
`name:onnx=int8` scores a published ONNX file and `name:bin=PATH` the
`voxlock-isolate` binary; `--against NAME` scores every choice against that one
instead of ORT f32. `--limit N` scores the first N recordings of each glob, and
`--log FILE` appends each recording's scores to FILE, one JSON line each.
`--write` saves each output next to its recording for the WER run. The
reference sums dequantized values in f32, so it matches the engine to within
rounding, not bit for bit.

### Making the presence detector

This takes `numpy`, `soundfile`, PyTorch with a GPU, `ffmpeg` and the installed
DeepFilterNet3 plugin, [LibriSpeech](https://www.openslr.org/12)'s `dev-clean`,
`test-clean` and `train-clean-100`, and about 16 GB for the sounds and activations:

```sh
cd voxlock/tools
./presence_sounds.py conversations LibriSpeech sounds
PRESENCE_SOUNDS=$PWD/sounds cargo test --release -p voxlock --lib -- \
    --ignored write_presence_activations
./train_presence.py sounds detector.pt
./export_presence.py detector.pt THRESHOLD ../model/presence.bin
```

- The engine itself writes the activations and the level, with the model of
  `VOXLOCK_NATIVE_MODEL` or the installed one, so a detector is trained on what it
  will hear.
- `train_presence.py` prints the threshold; the shipped file has -1.6654.
- A new training gives another file. The figures `train_presence.py` prints for the
  `test` voices, which it neither learns from nor chooses by, compare the two: the
  shipped one misses 2.8% of the person's speech there and takes 17.1% of the other's
  alone for it, the 320 ms it holds the person for included. Seeds 0 to 2 miss 2.8 to
  3.7% and take 15.2 to 17.7%, and over the AMI meetings below each misses more than
  the shipped one: compare several seeds, on both.

The measurements over AMI take the headset recordings of ES2004a, IS1009a, TS3003a
and EN2002a and the manual annotations of the
[AMI corpus](https://groups.inf.ed.ac.uk/ami/corpus/), under the names
`presence_sounds.py --help` gives: two stretches of each wearer who speaks enough, 29
in all.

```sh
./presence_sounds.py meetings ami meetings
for mode in whole rest keep; do
    cargo run --release -p voxlock --example presence -- $mode meetings/*.mix
done
./score_presence.py meetings
```

The 20 excerpts of [Fidelity](#fidelity) are the first 20 s of every fourth of these
stretches by name, and of the conversations `test0`, `test20` and on to `test100`, with
and without DeepFilterNet3.
