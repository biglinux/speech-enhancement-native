# Shared test files

Speech the engines' tests read, and two Rust modules that test crates include with
`#[path]`.

## Speech

Synthetic speech generated with eSpeak NG; no person was recorded. Both files are
mono signed 16-bit little-endian PCM at 48 kHz. These commands reproduce them byte
for byte (eSpeak NG 1.52, FFmpeg 9):

```sh
espeak-ng -v en-us -s 150 --stdout 'Hello. This is a microphone test.' > speech.wav
ffmpeg -nostdin -v error -i speech.wav -ar 48000 -ac 1 -f s16le speech.pcm

espeak-ng -v en-us -s 130 -w continuous-speech.wav \
    'We are evaluating the microphone recording quality continuously during this conversation.'
ffmpeg -nostdin -v error -i continuous-speech.wav -ar 48000 -ac 1 -t 3 -f s16le continuous-speech.pcm
```

The parity fixtures hold what the reference models answer to a signal built from
both files, so a change to either file invalidates them. Each crate's
`tools/reference.py` writes its own:

- `silero-vad/tests/fixtures/expected_16k.f32` and `expected_48k.f32`
- `firered-vad/tests/fixtures/expected_aed.f32` and `expected_stream_vad.f32`
- `pyannote-segmentation/tests/fixtures/expected.f32`

## Modules

`heap_calls.rs` is the counting global allocator that the real-time tests and the
DPDFNet benchmark include to prove a processing path never touches the heap.

`plugin_faults.rs` injects a panic or a NaN state where a plugin's model runs, and
checks the fault contract of `plugin-guard` through the plugin's C ABI: a panic
passes the input through and leaves a fault file, hostile input stays finite, and
a poisoned state recovers. Every plugin crate includes it under `cfg(test)`. Its
input is `continuous-speech.pcm` over noise.
