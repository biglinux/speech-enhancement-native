# pyannote segmentation

A native port of pyannote's segmentation-3.0 (pyannote.audio, CNRS, MIT) in
`pyannote-segmentation/`, rebuilt from the release's ONNX export by
`tools/export_weights.py` into the 6 MB of f32 the crate embeds.

For each 10 s window at 16 kHz the network returns, for 589 frames 270 samples
apart, the log-probabilities of seven classes: no one, one of three speakers, or
one of the three pairs. The speakers are the window's own, so naming them across
windows takes a speaker embedding; `voxlock-diarize` uses VoxLock's
([how](voxlock.md#speakers-of-a-recording)).

## Network

The waveform is instance-normalized, then filtered by the 80 SincNet filters of
251 taps the export holds already computed, in steps of 10 samples. Their
magnitude, then two convolutions of 60 channels and 5 taps, each pass through max
pooling by 3, instance norm and a leaky ReLU (slope 0.01). Four bidirectional
LSTM layers of 128 units, two linear layers of 128 with leaky ReLU and the
classifier follow. Frame `f` hears samples `f·270..f·270+991`. The LSTM runs a
batch of windows together, its input products as one matrix product per
direction; the sinc filters are a matrix product over the waveform read in
overlapping rows (`ops::matmul_t`).

## Accuracy and cost

`tests/parity.rs` compares the network with the ONNX release, through
onnxruntime, on a window of the shared test speech with two voices overlapping:
the log-probabilities differ by less than 2e-3 and every frame has the same
class. `tools/reference.py` writes that fixture.

One window takes 0.1 s on one core of the i5-13400; `voxlock-diarize` segments
17.5 minutes, a window every 2.5 s, in 7 s on 8 threads of the Ryzen 7 5700U.

The weights and that fixture, from `pyannote-segmentation/`:

```sh
python3 tools/export_weights.py model.onnx model/segmentation-3.0.bin
python3 tools/reference.py model.onnx tests/fixtures/expected.f32
```
