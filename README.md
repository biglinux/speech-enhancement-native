# speech-enhancement-native

Native Rust inference engines for published speech-enhancement models, built as
LADSPA and PipeWire plugins for BigLinux.

The models come from their authors: DeepFilterNet3 (Schröter et al.), DPDFNet
(Ceva), GTCRN-AEC (LocalVQE), Silero VAD (Silero Team), FireRedVAD
(FireRedTeam), VoxLock (Arbaz Siddiqui), pyannote's segmentation (CNRS) and the
Voice Isolator (Inworld AI). This repository reimplements their inference path
without ONNX Runtime, OpenVINO or PyTorch.

## Install

BigLinux has the packages below in its repositories, one per engine:

```sh
sudo pacman -S deepfilternet3-native
```

`voice-isolator-native` is only in the testing repository for now; on stable,
[build](#build) it with `pkgbuild/PKGBUILD`.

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

- **Input.** Every plugin takes mono at 48 kHz (the limiter 8 to 384 kHz) in host
  blocks of any size, up to 32768 samples for a `_deferred` label.
- **CPU.** They run on any x86-64 CPU, except VoxLock and the Voice Isolator, which
  need AVX2 and FMA.
- **Limiter.** It holds peaks under `Ceiling (dB)` (-20 to 0, default -5), looks
  ahead 3 ms and lets the gain recover over `Release (s)` (0.01 to 2, default 1.5).
- **Voice gate.** DeepFilterNet3, DPDFNet and `voxlock_native_raw` can attenuate the
  output while nobody speaks, with Silero or FireRedVAD as the detector
  ([details](docs/deepfilternet3.md#voice-gate)). It is on by default in
  DeepFilterNet3 only, and raises the latency of both denoisers to 66 ms.
- **Latency.** Each LADSPA plugin reports its delay, in samples, on an output control
  port named `latency`, which PipeWire's filter-chain adds to the node latency; for
  a `_deferred` label it does so
  [only once the stream starts again](docs/deferred-plugins.md).
- **Live hosts.** DeepFilterNet3, DPDFNet, VoxLock's two capture plugins and the Voice
  Isolator also come as `<label>_deferred`, which runs the model on a worker thread,
  so a slow model never makes the audio server late
  ([how](docs/deferred-plugins.md)).

## CPU cost

Kernels are chosen for the CPU at runtime: scalar, SSE4.1, AVX, AVX2 with FMA, and
AVX-VNNI for 8-bit activations. DeepFilterNet3 and DPDFNet use int8 weights with
int16 activations, GTCRN-AEC runs in f32, and VoxLock and the Voice Isolator also use
8-bit activations, coarser or replaced by int16 without AVX-VNNI, so the output of
those two differs slightly between CPUs.

CPU seconds per minute of audio, one core, measured with `perf stat`
([method](docs/performance.md)):

| Engine | i5-13400 (AVX2) | i3-2375M (AVX, 2011) |
|---|---:|---:|
| DeepFilterNet3 | 0.8 | 5.2 |
| DPDFNet-2 48 kHz HR | 3.9 | 27.3 |
| GTCRN-AEC (16 kHz core) | 1.2 | 7.2 |
| Voice gate with Silero, added to any engine | 0.33 | not measured |
| Voice gate with FireRedVAD, added to any engine | 0.55 | not measured |
| VoxLock ([by block size](docs/voxlock.md#engine)) | 19 | does not run (no AVX2) |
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
plugin-guard/     the plugins' C entry points: the LADSPA interface, the panic that
                  turns an instance into a pass-through, the policy for samples
plugin-deferred/  a LADSPA plugin run on a worker thread, and the threads one
                  model call shares
deepfilternet3/   DeepFilterNet3 engine, its LADSPA plugin crate, CLI and
                  benchmark, weight quantizer
silero-vad/       Silero VAD and the voice gate of the plugins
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
- [Plugins on a worker thread](docs/deferred-plugins.md)
- [Performance and numerical rules](docs/performance.md)

## License

Code: MIT OR Apache-2.0 ([LICENSE-MIT](LICENSE-MIT),
[LICENSE-APACHE](LICENSE-APACHE)); the `gtcrn-aec` crates are Apache-2.0. Model
weights keep their upstream licenses. Sources, checksums and changes are listed
in [NOTICE](NOTICE).
