# speech-enhancement-native

Native Rust inference engines for published speech-enhancement models, built as
LADSPA and PipeWire plugins for BigLinux.

The models come from their authors: DeepFilterNet3 (Schröter et al.), DPDFNet
(Ceva), GTCRN-AEC (LocalVQE), Silero VAD (Silero Team), FireRedVAD
(FireRedTeam), VoxLock (Arbaz Siddiqui), pyannote's segmentation (CNRS) and the
Voice Isolator (Inworld AI). This repository reimplements their inference path without ONNX Runtime, OpenVINO or PyTorch.
Recurrent weights are int8 with int16 activations (W8A16), and the kernels are
chosen at runtime for the CPU: scalar, SSE4.1, AVX or AVX2+FMA. The int8 matrix
products accumulate exactly in integers, so their result does not depend on the
tier.

## Packages

| Package | Plugin | File | Label / name |
|---|---|---|---|
| `deepfilternet3-native` | DeepFilterNet3 noise suppression (default) | `/usr/lib/ladspa/libdfn3_ladspa.so` | `deep_filter_net3_rs_mono` |
| | Lookahead peak limiter | `/usr/lib/ladspa/liblimiter_ladspa.so` | `biglinux_lookahead_limiter_mono` |
| `dpdfnet-native` | DPDFNet-2 48 kHz HR noise suppression | `/usr/lib/ladspa/libdpdfnet_native.so` | `dpdfnet_native_48hr` |
| | The same model over whole files, on several threads ([how](docs/dpdfnet.md#whole-recordings)) | `/usr/bin/dpdfnet-enhance` | |
| `gtcrn-aec-native` | GTCRN-AEC echo cancellation | `/usr/lib/spa-0.2/aec/libspa-aec-gtcrn.so` | `library.name = aec/libspa-aec-gtcrn` |
| `voxlock-native` | VoxLock target-speaker extraction ([which label](docs/voxlock.md#plugin)) | `/usr/lib/ladspa/libvoxlock.so` | `voxlock_native`, `voxlock_native_raw`, `voxlock_native_media` |
| | The same model over a whole call | `/usr/bin/voxlock-isolate` | |
| | The speakers of a recording, one file each ([how](docs/voxlock.md#speakers-of-a-recording)) | `/usr/bin/voxlock-diarize` | |
| `voice-isolator-native` | Inworld Voice Isolator v1 realtime voice isolation ([which label](docs/voice-isolator.md#plugin)) | `/usr/lib/ladspa/libvoice_isolator.so` | `voice_isolator_native`, `voice_isolator_vulkan_deferred` |
| | The same model over whole recordings | `/usr/bin/voice-isolator-enhance` | |

All plugins take mono at 48 kHz (the limiter at any rate) and accept any host
block size. They run on any x86-64 CPU, except VoxLock and the Voice Isolator,
which need AVX2 and FMA. The DeepFilterNet3
and DPDFNet plugins include a voice gate that mutes the output while nobody
speaks, with Silero or, by choice, FireRedVAD as its detector, at one of five
sensitivity levels. It raises the latency of every engine to 66 ms, from 40 ms
for DeepFilterNet3 and 60 ms for DPDFNet
([details](docs/deepfilternet3.md#voice-gate)). It is on by default in the
DeepFilterNet3 plugin and off in DPDFNet, where it costs nothing until a host
turns it on ([controls](docs/dpdfnet.md#voice-gate)).
Each LADSPA plugin reports its delay, in samples, on an output control port
named `latency`, which PipeWire's filter-chain adds to the node latency; a
deferred plugin below reports the delay it starts with.

DPDFNet, DeepFilterNet3, VoxLock's capture plugins and the Voice Isolator also
come as `<label>_deferred` for live hosts such as PipeWire's filter-chain: the model
runs on a worker thread of its own
([plugin-deferred](plugin-deferred/src/lib.rs)) and the host's audio thread
only copies samples, so a model late under load delays the voice instead of
making the audio server's cycle late. The delay starts the largest host block
and 20 ms over the model's own (50 ms for VoxLock and 80 ms for the Voice
Isolator, which run on 40 ms at a time, 30 ms on a GPU), grows while the worker is behind, and
returns in quiet stretches once the worker has kept up through 5 s of sound; `latency` adds that starting
delay. A VoxLock worker behind runs every 10 ms block waiting, up to 80 ms, at
once, which costs it less per second, and past 60 ms behind VoxLock rests its
separator until it catches up. One more audio output per audio input,
`Input (delayed)`, carries that input as late as the output, for a plugin
after it that compares the two (VoxLock's `Raw`). The worker takes real-time
priority 1, by itself or through RTKit. Hosts that run a plugin faster than
real time, ffmpeg and mpv, keep the plain labels.

## CPU cost

CPU seconds per minute of audio, one core, measured with `perf stat`
([method](docs/performance.md)):

| Engine | i5-13400 (AVX2) | i3-2375M (AVX, 2011) |
|---|---:|---:|
| DeepFilterNet3 | 0.8 | 5.2 |
| DPDFNet-2 48 kHz HR | 3.9 | 27.3 |
| GTCRN-AEC (16 kHz core) | 1.2 | 7.2 |
| Voice gate with Silero, added to any engine | 0.33 | not measured |
| Voice gate with FireRedVAD, added to any engine | 0.55 | not measured |
| VoxLock ([by block size](docs/voxlock.md#engine)) | 23 | does not run (no AVX2) |
| Voice Isolator, 80 ms a call ([on several threads](docs/voice-isolator.md#engine)) | 113 | does not run (no AVX2) |

## Build

Rust 1.98.1 or newer (`rust-toolchain.toml`), and `glslc` (the `shaderc`
package) for the Voice Isolator's Vulkan shaders.

```sh
cargo build --release --locked \
    -p dfn3-ladspa -p limiter-ladspa -p dpdfnet-native -p spa-aec-gtcrn -p voxlock \
    -p voice-isolator

cargo test --release --locked --workspace
```

Every plugin catches a panic at each entry point and passes the microphone
through instead of taking the audio server down (`plugin-guard`), which needs
unwinding: the plugins refuse to build with `panic = "abort"`.

The tests use the models in the repository.

`pkgbuild/PKGBUILD` builds the five packages the same way. It also downloads
the checkpoints of VoxLock and the Voice Isolator and turns each into the model
file its package installs (`voxlock-bundle`, `voice-isolator-bundle`); the other
models are in the repository.

## Layout

```text
ops/              int8/SIMD kernels and layers, the safetensors reader and
                  resampler shared by all engines
plugin-guard/     what every plugin does at its C entry points: catch a panic,
                  pass the input through, clean the host's samples
deepfilternet3/   DeepFilterNet3 engine, its LADSPA plugin crate, CLI and
                  benchmark, weight quantizer
silero-vad/       Silero VAD and the voice gate of the denoiser plugins
firered-vad/      FireRedVAD: the AED behind dpdfnet-enhance --speech-only and the
                  streaming model the voice gate can use instead of Silero
limiter-ladspa/   peak limiter
dpdfnet/          DPDFNet engine, model bundle, export tools
gtcrn-aec/        GTCRN-AEC engine, PipeWire SPA plugin, model, evaluation harness
voxlock/          VoxLock target-speaker extraction engine, LADSPA plugin, whole-call
                  and diarization tools, numpy reference and scorer
pyannote-segmentation/
                  pyannote's segmentation model, which voxlock-diarize uses to
                  find who speaks when
voice-isolator/   Inworld Voice Isolator v1 realtime engine, LADSPA plugin,
                  file tool, bundle writer and fidelity check
pkgbuild/         Arch/BigLinux split package
testdata/         synthetic speech and the allocation counter shared by the tests
docs/             design notes per engine and performance method
```

## Documentation

- [DeepFilterNet3](docs/deepfilternet3.md)
- [DPDFNet](docs/dpdfnet.md)
- [GTCRN-AEC](docs/gtcrn-aec.md)
- [FireRedVAD](docs/firered-vad.md)
- [VoxLock](docs/voxlock.md)
- [pyannote segmentation](docs/pyannote-segmentation.md)
- [Voice Isolator](docs/voice-isolator.md)
- [Performance and numerical rules](docs/performance.md)

## License

Code: MIT OR Apache-2.0 ([LICENSE-MIT](LICENSE-MIT),
[LICENSE-APACHE](LICENSE-APACHE)); the `gtcrn-aec` crates are Apache-2.0. Model
weights keep their upstream licenses. Sources, checksums and changes are listed
in [NOTICE](NOTICE).
