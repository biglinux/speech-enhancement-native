# GTCRN-AEC

A Rust port of the LocalVQE GTCRN-AEC echo canceller (49 K parameters, 2.3 MB
f32 GGUF), exposed to PipeWire as an SPA AEC plugin. The source of the port is
LocalVQE `ggml/gtcrn.cpp` (network) and `ggml/daf_frontend.cpp` (delay-and-filter
front end).

## Why this model

`gtcrn-aec/eval` builds a synthetic test set (speech, a synthetic room response,
bulk delay, loudspeaker non-linearity, room noise; four 10 s scenarios) and
scores every candidate with the same aligned PESQ/STOI/ERLE pipeline. WebRTC runs
through the SPA interface PipeWire ships. The GTCRN-AEC row is the LocalVQE CLI
at 16 kHz, not this port or the 48 kHz plugin. Results:

| Candidate | Echo removed, dB | Near-end PESQ | Double-talk STOI | RTF | Frame |
|---|---:|---:|---:|---:|---:|
| none | 0.0 | 4.21 | 0.38 | – | – |
| WebRTC (PipeWire) | 18.7 | 4.02 | 0.30 | 0.008 | 10 ms |
| SpeexDSP | 3.9 | 4.09 | 0.40 | 0.008 | 16 ms |
| DTLN-aec 128 | 30.4 | 2.35 | 0.47 | 0.034 | 32 ms |
| GTCRN-AEC 49 K | 11.5 | 4.25 | 0.44 | 0.080 | 16 ms |

Method, commands and the full table: `gtcrn-aec/eval/RESULTS.md`. "Frame" is
the frame or hop length, not the delay through the plugin (see Latency). DTLN
removes the most echo but damages the speaker's own voice. GTCRN-AEC leaves the
near-end voice as intact as no processing at all and removes less echo than
WebRTC. For a microphone that is the right trade-off: the BigLinux microphone
app enables the AEC only while something is playing, so most of the time only
near-end quality matters.

## Network

- STFT and iSTFT, n_fft 512, hop 256, 257 bins at 16 kHz. The model stores them
  as DFT matrices with the window baked in; at load they are checked to be a
  sine-windowed real DFT, which the streaming path runs with `realfft`. A model
  whose matrices are anything else is rejected.
- ERB sub-bands: the upper 192 bins are merged into 64 bands and split back.
- Encoder of five convolution blocks; blocks 2–4 are GTConv (pointwise, PReLU,
  depthwise 3×3, pointwise, temporal GRU attention), dilations 1, 2, 5.
- Two dual-path grouped RNN blocks (intra bidirectional GRU, inter GRU, linear,
  LayerNorm).
- Mirrored decoder with skip additions and a complex (re/im) mask.
- DAF front end: a GCC-PHAT estimate of the bulk delay (up to 1 s, observed
  every 0.5 s and locked once confident, after at least 3.5 s of audio), then
  a partitioned frequency-domain Kalman filter steered by small GRUs, which
  removes the linear echo before the network. Where LocalVQE stops estimating
  once locked, the estimate keeps running for the whole stream, its cross
  spectrum forgetting old windows (about 2.5 s of memory); the phase
  normalization makes it deaf to the echo's level. The reference is aligned
  32 ms ahead of the locked delay, or half the delay when that is shorter,
  to the block below, where LocalVQE aligns one 8 ms block ahead: an echo
  that comes a little earlier stays within the filter's reach.
- Clock drift (`src/daf/drift.rs`): when the output's clock and the
  microphone's differ, the echo's delay moves steadily (about 3 ms a minute
  measured on Bluetooth headphones), and the Kalman filter cannot follow a
  moving path: on speech the echo removed fell from 43 dB to 25 dB at that
  rate and to 11 dB at 30 ms a minute. Once locked, the reference is read at
  a fractional delay through a 32-tap windowed sinc (`src/fractional.rs`)
  that moves with the echo, so the filter sees a still path. The overlap-save
  constraint hands over each partition's constrained spectrum once a sweep (a
  second); their cross spectrum against the last sweep that cancelled echo,
  summed over the partitions, is the correlation of the two impulse
  responses, whose peak says how far the whole response moved. A room is
  measured as one shape, so reflections as strong as the direct path change
  nothing. Only sweeps in which the filter cancels at least 3 dB count: a
  filter learning, holding noise or frozen by double talk says nothing of the
  clocks. The rate is the slope of the echo's delay measured over the last
  12 such sweeps; a fifth of the distance from where the path rests is
  corrected per second since the last measurement, at most half of it at
  once, so a far end that talks in short bursts, measured seconds apart, is
  followed too. A delay 4 samples off that line, once the line is settled or
  after sweeps that measured nothing, is a step: the path rests where it
  went, and the rate is kept. While the filter lags a path that moves fast
  (hundreds of ppm), it sees a share of the move; the delay estimates see
  all of it, and a clear line through 8 s of the estimates near the echo the
  filter cancels, away from the rate followed, sets the rate. The
  interpolator needs 1 ms of delay: an echo shorter than that (a loopback of
  the output) is read at whole samples. When the read can come no earlier at
  its shift (it was locked for a shorter echo, or the echo drifted earlier
  for long), it moves to a shift 32 ms before the echo and the filter learns
  the path afresh there.
- Echo jumps (`follow_estimate` in `src/daf/mod.rs`): a Bluetooth stack that
  resyncs, or another output device, moves the echo at once. While the filter
  cancels about as well as it has lately (within 18 dB of its best recent
  sweep, judged in the last 4 s), nothing moves: a reference that repeats
  itself (a phrase, a jingle) or near-end speech alike to the far end gives
  the estimate confident peaks where no echo moved. Once it stops, three
  confident estimates in a row more than 6 ms from where the filter holds the
  echo move it: within the filter's first half the path rests there and the
  filter relearns it with its uncertainty reset; elsewhere the reference is
  read at the new delay and the filter starts afresh. The path left behind, if
  the filter had learned it (12 dB), is kept, and an estimate that comes back
  to it takes it back at once: an echo gone a while (the speakers muted) is
  cancelled again as soon as it returns, wherever the estimate wandered
  meanwhile, with the drift of the clocks' rate since. Double talk can still
  move the alignment for a moment, when three stray estimates agree; the next
  ones take the path back. Measured offline on speech with 45 ppm of drift, an
  echo that comes 150 ms earlier is cancelled by 30 dB from 5 to 15 s after
  the jump, and by 43 dB after that.
- Residual echo suppression (`src/suppressor.rs`): Bluetooth headphones
  and speakers move their playout by about a millisecond several times a
  second, and a speaker close to the microphone clips it or plays distorted;
  either leaves the linear filter, and the network it feeds, a few dB to
  cancel. The network's output spectrum then goes through a suppressor that
  works from power alone: per band (about a fifth of an octave), the echo
  left is the reference's power around the echo's delay, with a 15 dB per
  100 ms tail, times a coupling gain, the 85th percentile of the residual's
  ratio to it. The coupling rises only while the residual's level follows
  the far end's at the echo's delay over about 4 s, by a correlation 0.25
  higher than 480 ms further back, so a near end talking over a far end the
  microphone does not hear teaches it nothing and passes untouched; a
  residual 10 dB under the echo expected lowers it anyway, so a speaker
  turned down stops being suppressed. The correlation decides only after
  2 s of frames and starts over when the echo's delay moves by more than a
  hop. A frame where bands 11 dB over the echo expected carry 30% of the
  power holds the near end, for 240 ms from that frame, and gets a Wiener
  gain that subtracts half the estimate; any other frame subtracts one and
  a half times it, which takes a band up to 2 dB over the echo expected to
  -30 dB and leaves a near end as quiet as the echo in the bands where it
  stands out.
  A frame whose window holds two samples in a row at full scale at 48 kHz
  while the far end plays is echo alone whatever the detector says, as in
  WebRTC AEC3: speakers that clip the microphone compress the echo against
  the reference, and a near end under that echo is lost already. Replayed
  from headphones at full volume by the laptop's microphone, through this
  plugin and the noise filter, the far end alone comes out 30-60 dB lower at
  its loudest 1% (-59 to -87 dBFS against -28.5), a near end in double talk
  keeps its SDR (15.1-15.5 dB against 15.1-15.8), and one as quiet as the
  echo goes from -6 to +5 dB SDR.
- Muted microphone: a 128-sample block below about -70 dBFS passes through
  the DAF unfiltered, and the Kalman filter and its controllers keep their
  state, so the echo path learned before a mute still cancels the first
  second after it. After 2 s of such input the network rests too and the
  output is silence until the microphone hears sound again.

One GCC-PHAT observation costs three 32768-point FFTs, about 1 ms. In the
streaming path it runs as 73 steps of similar size, four per 128-sample DAF
block, so no audio callback carries the whole cost; each observation window
closes 18 blocks (144 ms) before its result is applied, which keeps the
estimates and the lock on the same samples as a synchronous estimator. The
whole-file path (`run_aec`) runs each observation at once.

The GRUs stay f32. Together they are about 5% of the time; int8 would save about
2% and break the reference comparison.

## Plugin

`module-echo-cancel` loads it with `library.name = aec/libspa-aec-gtcrn`.

- Streams: the capture, playback and output streams must all be 48 kHz planar
  f32 (`F32P`); `init`/`init2` return `-EINVAL` otherwise. `init2` sets each
  stream to mono, and `module-echo-cancel` adopts that, so its stereo default
  needs no configuration; `init`, which older hosts call, requires mono. The plugin
  asks for blocks of 768 samples (`768/48000`) but accepts any block size,
  and the output is the same sample for sample whatever the block size:
  every decision happens on the pipeline's own hop and block boundaries.
- Quantum: `module-echo-cancel` works in the plugin's blocks and leaves holes in the
  microphone when the graph's quantum is above 768. Set `node.force-quantum = 768` in
  its `capture.props` and `source.props` where the graph can run above that.
- Properties: `gtcrn.model` sets the model path, default
  `/usr/share/gtcrn-aec-native/localvqe-pi-aec-v1-49k-f32.gguf`. A model that
  cannot be read or does not match the shipped model's tensors fails `init`
  with a message on stderr (the PipeWire log) and `-ENOENT`, `-EACCES` or
  `-EINVAL`.
- Bands: up to 8 kHz the signal is resampled to 16 kHz and goes through the
  network in 256-sample hops, buffered through FIFOs. Above 8 kHz, which the
  network never sees, a linear partitioned frequency-domain adaptive filter
  (`gtcrn-aec/gtcrn-aec/src/hbaec.rs`) cancels echo from the loopback
  reference, and the result is added back. Its overlap-save constraint visits
  one of the 64 partitions per block, which keeps the adapting filter at about
  2% of an i5-13400 core. Its 64 partitions cover 341 ms; once the DAF's
  delay locks, the reference is read 3 × (the delay − 50 ms) back, moved by
  the jumps and the drift, so an echo late by Bluetooth speakers and a room
  stays within that span. The 16 kHz loop holds the delay to a few tenths of
  a sample, a large phase error above 8 kHz, so under drift this band
  cancels a few dB where a still path gets 15. A jump moves the read by a
  delay the 16 kHz estimate knows only to a sample, so the filter learns
  afresh after one. A block in which the filter would add energy (weights
  frozen by double talk on a path that moved since, or a gain change) passes
  through as it came.
  Until the delay locks, and when it locks under 50 ms, the filter
  reads from zero delay; a delay that drifts past that line moves it to the
  aligned read once, where it learns afresh, and the aligned read is kept
  while the delay stays locked.
- High-band duck: each hop's output-to-input amplitude ratio of the low band,
  against the input hop the output completes (the one before the newest, so
  a rising word does not read as suppressed), drives the high band's gain, fully off at 0.15 or below and fully on at 0.45
  or above, smoothed over about 10 ms. Strong suppression means far-end echo
  dominates, so the high band is muted; near-end speech and double talk keep
  the low band and therefore the high band. A hop where the network rests
  counts as ratio 1: its silence measures no echo. The high-band filter
  adapts only while that ratio is below 0.5; each 256-sample block reads it
  from the newest hop whose input the block has entirely seen.
- Pause: `activate` and `deactivate` do nothing. `module-echo-cancel` calls
  them from the main thread while the data thread may be running, so they
  cannot reset the engine; after a pause it continues from its buffered and
  adapted state, including the locked delay.
- Faults: input samples take the plugins' shared policy (`plugin-guard`):
  NaN, ±Inf and subnormals become silence and the rest is clamped to ±8. A
  non-finite value inside the network path or the high-band filter resets that
  part and silences its output for one hop or block; the DAF then re-acquires
  the delay as at start-up. A block whose output or high-band gain is still not
  finite resets the whole engine and passes the microphone through for that
  block.
- Panics: every entry point with code that can panic catches it through
  `plugin-guard` (`activate`, `deactivate` and `get_size` only return a
  constant). A panic in `init` or `init2` makes it return `-EINVAL`, and
  `module-echo-cancel` fails to load as for a missing model. A panic in `run`
  fails the instance: it never calls the engine again and passes the
  microphone through uncancelled, so the echo comes back but the microphone
  keeps working, until `clear`. It also writes
  `$XDG_RUNTIME_DIR/bigsound/faults/<pid>-<instance>` holding `spa_aec_gtcrn`,
  which `clear` removes.
- Late reference: when the echo keeps arriving before its reference,
  `module-echo-cancel` read its reference ring past what was written, and only
  loading the module again realigns it. The plugin then leaves an empty file,
  `$XDG_RUNTIME_DIR/bigsound/canceler/<pid>-<instance>`, at most once per start,
  for BigSound to load the module again. `clear` removes a file nobody took.

`Engine::run`, `Streamer::process_hop` and the DAF allocate nothing after
warm-up, also on the first call from a thread other than the one that built
them, as on the PipeWire data thread
(`gtcrn-aec/gtcrn-aec/tests/rt_alloc.rs` and the `rt_alloc_tests` in
`spa-aec-gtcrn`).

## Latency

Both bands leave the plugin 1728 samples (36 ms) after they enter, whatever
the host block size:

- 768 samples (16 ms): one network hop, buffered before the first output.
- 768 samples (16 ms): the STFT overlap-add, which completes a sample one hop
  after it enters the 512-sample window.
- 2 × 96 samples (4 ms): the down- and up-sampling filters.

The network alone, at 16 kHz, accounts for the first two (32 ms); its 16 ms hop
is the "Frame" in the table above. `both_bands_have_the_documented_latency`
checks the total.

## DAF numerical note

The DAF trajectory forks on a one-ulp edge in the block Kalman clamp:

```rust
if s > 2.0 { m_ *= 2.0 / s; }                    // m_·x2 == 2.0 in exact arithmetic
let fac = (1.0 - 0.5 * m_ * sc.x2[k]).max(0.0);  // 0 ± 1 ulp: rounding picks 0 or ~6e-8
```

At onset this moves the Kalman prior by seven decades on every bin, so any change
in rounding (SIMD width, FMA, batching) produces a different sample stream. The
LocalVQE C++ reference has the same clamp. Both branches scored the same on the
evaluation set (within 0.1 dB) when this was measured, so the DAF is gated by
echo reduction (`run_aec_stream_cancels_echo` asserts more than 25 dB; it
measures 28.3 dB, a broken filter stays under 10) and by `gtcrn-aec/eval/`,
not by sample equality. Making the clamp exact would change the algorithm and
needs its own evaluation run.

## Verification

- Network stages against the LocalVQE reference run on the same GGUF: every
  stage within 1e-4 absolute (`core_stages_match_reference_dump`). The test is
  marked `#[ignore]` and its fixtures are not in the repository, so the
  ordinary test run does not cover this; see Reference dump below.
- Streaming network against the batch one: within 1e-5 of the output peak,
  measured 8e-7 (`streaming_core_matches_batch`).
- Measured during the port and not covered by a test, on input without
  silent microphone blocks, which the DAF passes through unfiltered and
  without adapting: the offline path matched the LocalVQE ggml CLI within
  8.5e-5 relative, the streaming path matched `localvqe --stream` within
  7e-5, and the `realfft` STFT was 131 dB SNR from the matrix path.

Every test of `gtcrn-aec` and `spa-aec-gtcrn` that needs the model takes it
from `gtcrn-aec/gtcrn-aec/src/test_model.rs`: the file in `gtcrn-aec/model/`,
or the one `AEC_GTCRN_GGUF` names.
`gtcrn-aec/gtcrn-aec/src/gtcrn_aec_schema.txt`, the tensor list `Model::load`
checks, is generated from the model: `schema_lists_the_shipped_model` fails and
prints the new text when it is out of date. Offline run:

```sh
cargo run --release -p gtcrn-aec --example aec_run -- \
    gtcrn-aec/model/localvqe-pi-aec-v1-49k-f32.gguf mic.f32 ref.f32 out.f32
```

Inputs are raw 16 kHz mono f32. The output has the microphone's length, silent past
the end of a shorter reference. `AEC_STREAM=1` selects the streaming path the plugin
uses.

### Reference dump

`core_stages_match_reference_dump` needs both the `--ignored` flag and a
fixture directory:

```sh
AEC_GTCRN_FIXTURES=<dir> cargo test -p gtcrn-aec \
    core_stages_match_reference_dump -- --ignored
```

`<dir>` holds `.npy` files of little-endian f32 in C order:

- `in_spec_e.npy` and `in_spec_y.npy`, the two input spectra, shape
  `(1, 257, T, 2)`. Nothing in this repository writes them.
- One `<stage>.npy` per network stage, which
  `gtcrn-aec/eval/dump_gtcrn.cpp` computes from those inputs with the
  reference network: `dump <gguf> <dir> <dir>`. It includes LocalVQE's
  `gtcrn.h` and `common.h` and builds only against the LocalVQE sources, which
  are not in this repository.

The comparison therefore cannot be repeated from this repository alone: it
takes a LocalVQE checkout to build the dump tool, and input spectra of the
shape above.
