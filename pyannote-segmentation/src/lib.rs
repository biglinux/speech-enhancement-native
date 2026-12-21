//! pyannote's segmentation-3.0 (pyannote.audio, MIT): for each 17 ms of a 10 s
//! window, which of up to three speakers talk, two at most at once. The
//! speakers are the window's own, numbered in the order the model picks them;
//! telling who they are is left to a speaker embedding. SincNet filters, two
//! more convolutions, each with max pooling and instance norm, a four-layer
//! BiLSTM and two linear layers lead to seven powerset classes.

use std::sync::OnceLock;

pub const SAMPLE_RATE: usize = 16_000;
/// Samples in a window: 10 s.
pub const WINDOW: usize = 10 * SAMPLE_RATE;
/// Output frames per window.
pub const FRAMES: usize = 589;
/// Samples between frames: the stride of the first convolution times the three
/// pools.
pub const STEP: usize = 270;
/// Samples a frame hears: frame `f` covers `f * STEP..f * STEP + FIELD`.
pub const FIELD: usize = 991;
pub const CLASSES: usize = 7;
/// The window's speakers each class holds: none, one of the three, or a pair.
pub const POWERSET: [[bool; 3]; CLASSES] = [
    [false, false, false],
    [true, false, false],
    [false, true, false],
    [false, false, true],
    [true, true, false],
    [true, false, true],
    [false, true, true],
];

const SINC: usize = 80;
const SINC_TAPS: usize = 251;
const SINC_STRIDE: usize = 10;
const CHANNELS: usize = 60;
const TAPS: usize = 5;
const POOL: usize = 3;
const HIDDEN: usize = 128;
const GATES: usize = 4 * HIDDEN;
const LAYERS: usize = 4;
const LINEAR: usize = 128;
const EPS: f32 = 1e-5;
const SLOPE: f32 = 0.01;
/// Frames after the sinc convolution and after each pool.
const T0: usize = (WINDOW - SINC_TAPS) / SINC_STRIDE + 1;
const T1: usize = T0 / POOL;
const T2: usize = (T1 - TAPS + 1) / POOL;
const _: () = assert!((T2 - TAPS + 1) / POOL == FRAMES);

const BLOB: &[u8] = include_bytes!("../model/segmentation-3.0.bin");

/// One direction of an LSTM layer: input and recurrent matrices `[in][gate]` in
/// ONNX's gate order (input, output, forget, cell), and the summed biases.
struct Direction {
    input: Vec<f32>,
    recurrent: Vec<f32>,
    bias: Vec<f32>,
}

struct Conv {
    /// `[tap][in][out]`.
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Weights {
    wav_norm: [f32; 2],
    /// `[tap][filter]`.
    sinc: Vec<f32>,
    norms: [(Vec<f32>, Vec<f32>); 3],
    convs: [Conv; 2],
    lstm: Vec<[Direction; 2]>,
    linear: [Conv; 3],
}

fn take(values: &mut impl Iterator<Item = f32>, n: usize) -> Vec<f32> {
    values.take(n).collect()
}

fn layer(values: &mut impl Iterator<Item = f32>, w: usize, b: usize) -> Conv {
    Conv {
        w: take(values, w),
        b: take(values, b),
    }
}

fn weights() -> &'static Weights {
    static WEIGHTS: OnceLock<Weights> = OnceLock::new();
    WEIGHTS.get_or_init(|| {
        let v = &mut BLOB
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b));
        let wav = take(v, 2);
        let sinc = take(v, SINC_TAPS * SINC);
        let norm0 = (take(v, SINC), take(v, SINC));
        let conv1 = layer(v, TAPS * SINC * CHANNELS, CHANNELS);
        let norm1 = (take(v, CHANNELS), take(v, CHANNELS));
        let conv2 = layer(v, TAPS * CHANNELS * CHANNELS, CHANNELS);
        let norm2 = (take(v, CHANNELS), take(v, CHANNELS));
        let lstm = (0..LAYERS)
            .map(|l| {
                let cin = if l == 0 { CHANNELS } else { 2 * HIDDEN };
                std::array::from_fn(|_| Direction {
                    input: take(v, cin * GATES),
                    recurrent: take(v, HIDDEN * GATES),
                    bias: take(v, GATES),
                })
            })
            .collect();
        let linear = [
            layer(v, 2 * HIDDEN * LINEAR, LINEAR),
            layer(v, LINEAR * LINEAR, LINEAR),
            layer(v, LINEAR * CLASSES, CLASSES),
        ];
        Weights {
            wav_norm: [wav[0], wav[1]],
            sinc,
            norms: [norm0, norm1, norm2],
            convs: [conv1, conv2],
            lstm,
            linear,
        }
    })
}

const _: () = assert!(
    BLOB.len()
        == 4 * (2
            + SINC_TAPS * SINC
            + 2 * SINC
            + TAPS * SINC * CHANNELS
            + TAPS * CHANNELS * CHANNELS
            + 6 * CHANNELS
            + 2 * (CHANNELS * GATES + HIDDEN * GATES + GATES)
            + 3 * 2 * (2 * HIDDEN * GATES + HIDDEN * GATES + GATES)
            + 2 * HIDDEN * LINEAR
            + LINEAR * LINEAR
            + LINEAR * CLASSES
            + 2 * LINEAR
            + CLASSES),
    "segmentation blob size"
);

/// Instance norm of each of `c` channels over the `t` rows of `x`, `[t][c]`,
/// then the affine and the leaky ReLU.
fn norm_leaky(x: &mut [f32], t: usize, c: usize, (g, b): &(Vec<f32>, Vec<f32>)) {
    for ch in 0..c {
        let mean = (0..t).map(|i| x[i * c + ch]).sum::<f32>() / t as f32;
        let var = (0..t).map(|i| (x[i * c + ch] - mean).powi(2)).sum::<f32>() / t as f32;
        let scale = g[ch] / (var + EPS).sqrt();
        for i in 0..t {
            let v = (x[i * c + ch] - mean) * scale + b[ch];
            x[i * c + ch] = if v > 0.0 { v } else { SLOPE * v };
        }
    }
}

/// Max over each [`POOL`] rows of `x`, `[t][c]`, into `t / POOL` rows.
fn pool(x: &[f32], t: usize, c: usize) -> Vec<f32> {
    let mut y = vec![0.0; t / POOL * c];
    for (i, row) in y.chunks_exact_mut(c).enumerate() {
        for (ch, v) in row.iter_mut().enumerate() {
            *v = (0..POOL)
                .map(|k| x[(i * POOL + k) * c + ch])
                .fold(f32::MIN, f32::max);
        }
    }
    y
}

/// `y = b + x·W` over `rows` rows of `cin`, `W` `[cin][cout]`.
fn dense(layer: &Conv, x: &[f32], rows: usize, cin: usize, cout: usize) -> Vec<f32> {
    let mut y: Vec<f32> = layer.b.iter().copied().cycle().take(rows * cout).collect();
    ops::matmul_t(&mut y, &layer.w, x, cin, rows, cin, cout);
    y
}

/// The front end of one window: `[FRAMES][CHANNELS]`.
fn front(w: &Weights, wav: &[f32]) -> Vec<f32> {
    let mean = wav.iter().map(|&v| f64::from(v)).sum::<f64>() / WINDOW as f64;
    let var = wav
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / WINDOW as f64;
    let scale = w.wav_norm[0] / (var as f32 + EPS).sqrt();
    let x: Vec<f32> = wav
        .iter()
        .map(|&v| (v - mean as f32) * scale + w.wav_norm[1])
        .collect();
    // The sinc filters slide in steps of 10 samples: rows of `x` 10 apart.
    let mut y = vec![0.0; T0 * SINC];
    ops::matmul_t(&mut y, &w.sinc, &x, SINC_STRIDE, T0, SINC_TAPS, SINC);
    y.iter_mut().for_each(|v| *v = v.abs());
    let mut x = pool(&y, T0, SINC);
    norm_leaky(&mut x, T1, SINC, &w.norms[0]);
    let (mut t, mut cin) = (T1, SINC);
    for (conv, norm) in w.convs.iter().zip(&w.norms[1..]) {
        let out = t - TAPS + 1;
        let mut y: Vec<f32> = conv
            .b
            .iter()
            .copied()
            .cycle()
            .take(out * CHANNELS)
            .collect();
        for k in 0..TAPS {
            let tap = &conv.w[k * cin * CHANNELS..(k + 1) * cin * CHANNELS];
            ops::matmul_t(&mut y, tap, &x[k * cin..], cin, out, cin, CHANNELS);
        }
        x = pool(&y, out, CHANNELS);
        t = out / POOL;
        norm_leaky(&mut x, t, CHANNELS, norm);
        cin = CHANNELS;
    }
    x
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// One bidirectional layer over `n` windows: `x` `[n][FRAMES][cin]` in,
/// `[n][FRAMES][2·HIDDEN]` out.
fn bilstm(layer: &[Direction; 2], x: &[f32], n: usize, cin: usize) -> Vec<f32> {
    let mut y = vec![0.0; n * FRAMES * 2 * HIDDEN];
    let (mut h, mut c) = (vec![0.0; n * HIDDEN], vec![0.0; n * HIDDEN]);
    let mut z = vec![0.0; n * GATES];
    for (d, dir) in layer.iter().enumerate() {
        let mut g: Vec<f32> = dir
            .bias
            .iter()
            .copied()
            .cycle()
            .take(n * FRAMES * GATES)
            .collect();
        ops::matmul_t(&mut g, &dir.input, x, cin, n * FRAMES, cin, GATES);
        h.fill(0.0);
        c.fill(0.0);
        for s in 0..FRAMES {
            let t = if d == 0 { s } else { FRAMES - 1 - s };
            for w in 0..n {
                z[w * GATES..(w + 1) * GATES]
                    .copy_from_slice(&g[(w * FRAMES + t) * GATES..(w * FRAMES + t + 1) * GATES]);
            }
            ops::matmul_t(&mut z, &dir.recurrent, &h, HIDDEN, n, HIDDEN, GATES);
            for w in 0..n {
                let gz = &z[w * GATES..(w + 1) * GATES];
                let out = &mut y[((w * FRAMES + t) * 2 + d) * HIDDEN..][..HIDDEN];
                for j in 0..HIDDEN {
                    let i = sigmoid(gz[j]);
                    let o = sigmoid(gz[HIDDEN + j]);
                    let f = sigmoid(gz[2 * HIDDEN + j]);
                    let cell = gz[3 * HIDDEN + j].tanh();
                    let cv = &mut c[w * HIDDEN + j];
                    *cv = f * *cv + i * cell;
                    let hv = o * cv.tanh();
                    h[w * HIDDEN + j] = hv;
                    out[j] = hv;
                }
            }
        }
    }
    y
}

/// Log-probabilities of the [`CLASSES`] for each of the [`FRAMES`] frames of
/// each window: `windows` holds `n` windows of [`WINDOW`] samples at 16 kHz,
/// `out` receives `n · FRAMES · CLASSES` values, window by window.
///
/// # Panics
/// If `windows` is not a whole number of windows or `out` not `n · FRAMES · CLASSES`
/// values long.
pub fn segment(windows: &[f32], out: &mut [f32]) {
    assert!(windows.len().is_multiple_of(WINDOW));
    let n = windows.len() / WINDOW;
    assert_eq!(out.len(), n * FRAMES * CLASSES);
    if n == 0 {
        return;
    }
    let w = weights();
    let mut x = Vec::with_capacity(n * FRAMES * CHANNELS);
    for wav in windows.as_chunks::<WINDOW>().0 {
        x.extend(front(w, wav));
    }
    let mut cin = CHANNELS;
    for layer in &w.lstm {
        x = bilstm(layer, &x, n, cin);
        cin = 2 * HIDDEN;
    }
    let rows = n * FRAMES;
    let leaky = |v: &mut f32| {
        if *v < 0.0 {
            *v *= SLOPE;
        }
    };
    let mut a = dense(&w.linear[0], &x, rows, 2 * HIDDEN, LINEAR);
    a.iter_mut().for_each(leaky);
    let mut b = dense(&w.linear[1], &a, rows, LINEAR, LINEAR);
    b.iter_mut().for_each(leaky);
    let z = dense(&w.linear[2], &b, rows, LINEAR, CLASSES);
    for (row, o) in z
        .as_chunks::<CLASSES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<CLASSES>().0)
    {
        let peak = row.iter().copied().fold(f32::MIN, f32::max);
        let sum = row.iter().map(|v| (v - peak).exp()).sum::<f32>().ln();
        for (o, v) in o.iter_mut().zip(row) {
            *o = v - peak - sum;
        }
    }
}
