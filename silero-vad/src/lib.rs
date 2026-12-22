//! The Silero VAD 16 kHz model (snakers4/silero-vad 6.3, MIT) run natively, and the
//! voice gate built on it or, by choice, on the FireRedVAD streaming model.
//!
//! The denoisers let short bursts of noise through while nobody speaks. The gate mutes
//! the denoiser's output whenever the detector hears no speech in the raw input: deciding
//! on the denoised signal mistakes those same bursts for speech.
//!
//! The network is small (~0.68 M multiply-adds per 32 ms), so it runs in f32: a recurrent
//! detector is the wrong place to take quantization risk. `vdot_f32` differs across SIMD
//! tiers in the last bits, which can only move a decision that sits exactly on a threshold.

use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::{Arc, OnceLock};

use firered_vad::StreamVad;
use ops::resample::{Down3, LPF_DELAY};
use ops::{relu_inplace, sigmoid, vdot_f32};

/// 16 kHz samples per decision (32 ms).
pub const CHUNK: usize = 512;
/// 48 kHz input samples per decision.
pub const CHUNK_48K: usize = CHUNK * 3;
const CONTEXT: usize = 64;
const REFLECT: usize = 64;
const PADDED: usize = CONTEXT + CHUNK + REFLECT;
const WINDOW: usize = 256;
const STRIDE: usize = 128;
const FRAMES: usize = (PADDED - WINDOW) / STRIDE + 1; // 4
const BINS: usize = 129;
const HIDDEN: usize = 128;

const BLOB: &[u8] = include_bytes!("../model/silero_vad_16k.bin");
/// f32 values in `BLOB`, tensor by tensor as `weights` reads them.
const BLOB_FLOATS: usize = 258 * WINDOW
    + (128 * BINS * 3 + 128)
    + (64 * 128 * 3 + 64)
    + (64 * 64 * 3 + 64)
    + (128 * 64 * 3 + 128)
    + 2 * 4 * HIDDEN * HIDDEN
    + 2 * 4 * HIDDEN
    + HIDDEN
    + 1;
const _: () = assert!(
    BLOB.len() == BLOB_FLOATS * 4,
    "Silero weight blob has the wrong size"
);

/// The weights, in the order `tools/export_weights.py` writes them.
struct Weights {
    /// The window the model's STFT basis applies to each frame.
    window: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
    conv: [(Vec<f32>, Vec<f32>); 4],
    w_ih: Vec<f32>, // [512][128]
    w_hh: Vec<f32>, // [512][128]
    bias: Vec<f32>, // b_ih + b_hh
    head: Vec<f32>, // [128]
    head_bias: f32,
}

fn weights() -> &'static Weights {
    static SHARED: OnceLock<Weights> = OnceLock::new();
    SHARED.get_or_init(|| {
        let mut all = BLOB
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b));
        let mut take = |n: usize| -> Vec<f32> { all.by_ref().take(n).collect() };
        // The STFT basis is the window times a DFT, rows 0..129 real and
        // 129..258 imaginary, so bin 0's real row is the window and an FFT of the
        // windowed frame gives the same spectrum.
        let window = take(258 * WINDOW)[..WINDOW].to_vec();
        let conv = [
            (take(128 * BINS * 3), take(128)),
            (take(64 * 128 * 3), take(64)),
            (take(64 * 64 * 3), take(64)),
            (take(128 * 64 * 3), take(128)),
        ];
        let w_ih = take(4 * HIDDEN * HIDDEN);
        let w_hh = take(4 * HIDDEN * HIDDEN);
        let b_ih = take(4 * HIDDEN);
        let bias = take(4 * HIDDEN)
            .iter()
            .zip(&b_ih)
            .map(|(a, b)| a + b)
            .collect();
        let head = take(HIDDEN);
        let head_bias = take(1)[0];
        Weights {
            window,
            fft: RealFftPlanner::new().plan_fft_forward(WINDOW),
            conv,
            w_ih,
            w_hh,
            bias,
            head,
            head_bias,
        }
    })
}

/// The network over 16 kHz audio: one speech probability per `CHUNK` samples.
pub struct Silero {
    w: &'static Weights,
    x: [f32; PADDED],
    /// One windowed frame, which the FFT overwrites.
    frame: [f32; WINDOW],
    spectrum: [Complex<f32>; BINS],
    fft_scratch: Vec<Complex<f32>>,
    spec: [f32; BINS * FRAMES], // [bin][frame]
    a: [f32; 128 * FRAMES],
    b: [f32; 128 * FRAMES],
    col: [f32; BINS * 3 * FRAMES],
    gates: [f32; 4 * HIDDEN],
    h: [f32; HIDDEN],
    c: [f32; HIDDEN],
}

impl Default for Silero {
    fn default() -> Self {
        Self::new()
    }
}

impl Silero {
    #[must_use]
    pub fn new() -> Self {
        let w = weights();
        Self {
            w,
            x: [0.0; PADDED],
            frame: [0.0; WINDOW],
            spectrum: [Complex::default(); BINS],
            fft_scratch: w.fft.make_scratch_vec(),
            spec: [0.0; BINS * FRAMES],
            a: [0.0; 128 * FRAMES],
            b: [0.0; 128 * FRAMES],
            col: [0.0; BINS * 3 * FRAMES],
            gates: [0.0; 4 * HIDDEN],
            h: [0.0; HIDDEN],
            c: [0.0; HIDDEN],
        }
    }

    /// Forget the audio heard so far, as at the start of a stream.
    pub fn reset(&mut self) {
        self.x[..CONTEXT].fill(0.0);
        self.h.fill(0.0);
        self.c.fill(0.0);
    }

    /// Speech probability of the next `CHUNK` samples.
    ///
    /// # Panics
    /// Never: the FFT refuses only buffers of other lengths than its plan's.
    pub fn process(&mut self, chunk: &[f32; CHUNK]) -> f32 {
        // [context | the chunk | the chunk's end reflected].
        self.x[CONTEXT..CONTEXT + CHUNK].copy_from_slice(chunk);
        let end = CONTEXT + CHUNK;
        for j in 0..REFLECT {
            self.x[end + j] = self.x[end - 2 - j];
        }

        // The STFT magnitude of each frame.
        for f in 0..FRAMES {
            let samples = &self.x[f * STRIDE..f * STRIDE + WINDOW];
            for ((y, &x), &w) in self.frame.iter_mut().zip(samples).zip(&self.w.window) {
                *y = x * w;
            }
            self.w
                .fft
                .process_with_scratch(&mut self.frame, &mut self.spectrum, &mut self.fft_scratch)
                .expect("the buffers have the plan's lengths");
            for (bin, c) in self.spectrum.iter().enumerate() {
                self.spec[bin * FRAMES + f] = (c.re * c.re + c.im * c.im).sqrt();
            }
        }

        // conv1..conv4 (kernel 3, padding 1, strides 1, 2, 2, 1), each with ReLU.
        conv(
            &self.w.conv[0],
            &self.spec,
            BINS,
            4,
            1,
            &mut self.a,
            &mut self.col,
        );
        conv(
            &self.w.conv[1],
            &self.a,
            128,
            4,
            2,
            &mut self.b,
            &mut self.col,
        );
        conv(
            &self.w.conv[2],
            &self.b,
            64,
            2,
            2,
            &mut self.a,
            &mut self.col,
        );
        conv(
            &self.w.conv[3],
            &self.a,
            64,
            1,
            1,
            &mut self.b,
            &mut self.col,
        );

        // LSTMCell(128, 128), gates in PyTorch's order i, f, g, o.
        for (r, gate) in self.gates.iter_mut().enumerate() {
            let row = r * HIDDEN..(r + 1) * HIDDEN;
            *gate = vdot_f32(&self.w.w_ih[row.clone()], &self.b[..HIDDEN])
                + vdot_f32(&self.w.w_hh[row], &self.h)
                + self.w.bias[r];
        }
        for k in 0..HIDDEN {
            let i = sigmoid(self.gates[k]);
            let f = sigmoid(self.gates[HIDDEN + k]);
            let g = self.gates[2 * HIDDEN + k].tanh();
            let o = sigmoid(self.gates[3 * HIDDEN + k]);
            self.c[k] = f * self.c[k] + i * g;
            self.h[k] = o * self.c[k].tanh();
        }

        // The next chunk's context is this one's last 64 samples.
        self.x.copy_within(CHUNK..CHUNK + CONTEXT, 0);

        let mut out = self.h;
        relu_inplace(&mut out);
        sigmoid(vdot_f32(&self.w.head, &out) + self.w.head_bias)
    }
}

/// Conv1d with kernel 3 and padding 1 over `[channel][time]`, then ReLU, as one dot
/// product per output: `col` gathers the input window in the weights' `[in][tap]` order.
fn conv(
    (w, bias): &(Vec<f32>, Vec<f32>),
    input: &[f32],
    c_in: usize,
    t_in: usize,
    stride: usize,
    out: &mut [f32],
    col: &mut [f32],
) {
    let c_out = bias.len();
    let t_out = (t_in - 1) / stride + 1;
    let span = c_in * 3;
    let col = &mut col[..span * t_out];
    for (t, window) in col.chunks_exact_mut(span).enumerate() {
        for ci in 0..c_in {
            for k in 0..3 {
                let at = (t * stride + k).checked_sub(1).filter(|&i| i < t_in);
                window[ci * 3 + k] = at.map_or(0.0, |i| input[ci * t_in + i]);
            }
        }
    }
    // Output channel outer: each weight row is read from memory once and stays
    // in L1 for every output step, where a step outer swept the whole matrix.
    for (co, row) in w.chunks_exact(span).take(c_out).enumerate() {
        for (t, window) in col.chunks_exact(span).enumerate() {
            out[co * t_out + t] = (vdot_f32(row, window) + bias[co]).max(0.0);
        }
    }
}

/// Probability at which the gate opens, per sensitivity level from 1, the most
/// sensitive, to 5; it closes after `HOLD_CHUNKS` below half of it. FireRedVAD is surer
/// of itself: at 0.9 it keeps steady room noise out, which lower levels let through.
const OPEN_AT: [f32; 5] = [0.05, 0.10, 0.20, 0.40, 0.60];
const FIRERED_OPEN_AT: [f32; 5] = [0.50, 0.65, 0.80, 0.90, 0.95];
/// 320 ms in a row below the closing probability closes, bridging the pauses between
/// words.
const HOLD_CHUNKS: u32 = 10;
/// Decisions remembered for outputs that lag the input (1.09 s at 32 ms each): the
/// voxlock plugin's output follows its raw input by up to a second and a latency.
const HISTORY: usize = 34;
/// A chunk this quiet is digital silence: never speech, and after ~1 s a fresh
/// state that runs no inference until sound returns.
const SILENT_PEAK: f32 = 1e-6;
const SILENT_RESET_CHUNKS: u32 = 32;
/// Chunks between restarts of each of the gate detector's two models (32.8 s): a model
/// restarted seconds ago takes steady room noise for speech.
const GATE_RESTART_CHUNKS: u32 = 1024;

/// Speech probabilities that stay reliable over hours of audio.
///
/// A model run for minutes over music or sound effects drifts until it stops hearing
/// speech; the official ONNX model does the same. Two models restart in turn, half a
/// period apart, and the one restarted longer ago answers: it always has between half a
/// period and a period of context.
pub struct Detector {
    models: [Silero; 2],
    restart: u32,
    chunks: u32,
}

impl Detector {
    /// # Panics
    ///
    /// If `restart_chunks` is not a power of two of at least 2.
    #[must_use]
    pub fn new(restart_chunks: u32) -> Self {
        // A power of two divides 2^32, so the wrapping chunk count keeps the phase.
        assert!(
            restart_chunks >= 2 && restart_chunks.is_power_of_two(),
            "the restart period must be a power of two"
        );
        Self {
            models: [Silero::new(), Silero::new()],
            restart: restart_chunks,
            chunks: 0,
        }
    }

    pub fn reset(&mut self) {
        self.models.iter_mut().for_each(Silero::reset);
        self.chunks = 0;
    }

    /// Speech probability of the next `CHUNK` samples. A chunk that leaves a model's
    /// state non-finite resets both models and hears no speech.
    pub fn process(&mut self, chunk: &[f32; CHUNK]) -> f32 {
        let p = self.probability(chunk);
        if p.is_finite() {
            p
        } else {
            self.reset();
            0.0
        }
    }

    fn probability(&mut self, chunk: &[f32; CHUNK]) -> f32 {
        let age = self.chunks % self.restart;
        if age == 0 {
            self.models[0].reset();
        } else if age == self.restart / 2 {
            self.models[1].reset();
        }
        self.chunks = self.chunks.wrapping_add(1);
        let first = self.models[0].process(chunk);
        let second = self.models[1].process(chunk);
        if age >= self.restart / 2 {
            first
        } else {
            second
        }
    }
}

/// Raw 48 kHz audio in, one speech probability per `CHUNK_48K` samples out. Probability
/// `k` covers the chunk of input that starts at `k * CHUNK_48K - LPF_DELAY`.
struct Listener {
    detector: Detector,
    /// Built with the gate, so choosing it on the real-time thread allocates nothing.
    firered: StreamVad,
    use_firered: bool,
    down: Down3,
    down_out: Vec<f32>,
    chunk: [f32; CHUNK],
    filled: usize,
    silent: u32,
}

impl Listener {
    fn new(max_block: usize, restart_chunks: u32) -> Self {
        Self {
            detector: Detector::new(restart_chunks),
            firered: StreamVad::new(CHUNK),
            use_firered: false,
            down: Down3::new(max_block),
            down_out: Vec::with_capacity(max_block / 3 + 2),
            chunk: [0.0; CHUNK],
            filled: 0,
            silent: 0,
        }
    }

    fn hear(&mut self, raw: &[f32], mut heard: impl FnMut(f32)) {
        self.down.process(raw, &mut self.down_out);
        let mut taken = 0;
        while taken < self.down_out.len() {
            let n = (CHUNK - self.filled).min(self.down_out.len() - taken);
            self.chunk[self.filled..self.filled + n]
                .copy_from_slice(&self.down_out[taken..taken + n]);
            self.filled += n;
            taken += n;
            if self.filled == CHUNK {
                self.filled = 0;
                heard(self.probability());
            }
        }
    }

    fn probability(&mut self) -> f32 {
        let peak = self.chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let silent = peak < SILENT_PEAK;
        if silent {
            self.silent = self.silent.saturating_add(1);
            if self.silent == SILENT_RESET_CHUNKS {
                self.detector.reset();
                self.firered.reset();
            }
            // Silero hears a short silence, so what follows is heard after
            // silence and not after the speech before; past the restart, or
            // for FireRedVAD at once, the detectors rest.
            if self.use_firered || self.silent >= SILENT_RESET_CHUNKS {
                return 0.0;
            }
            self.detector.process(&self.chunk);
            return 0.0;
        }
        // FireRedVAD's context still holds the sound before the silence it
        // skipped; it holds no other state, so a reset hears the silence as
        // gone, and the first words after it open the gate at once.
        if self.silent > 0 && self.use_firered {
            self.firered.reset();
        }
        self.silent = 0;
        if self.use_firered {
            // The surest of the frames completed in this chunk; the first chunk
            // completes one, later ones three or four.
            let mut most = 0.0f32;
            self.firered.push(&self.chunk, |p| most = most.max(p));
            most
        } else {
            self.detector.process(&self.chunk)
        }
    }
}

/// Opens at `open_at`; closes after `HOLD_CHUNKS` chunks in a row below half of it.
pub struct Hysteresis {
    open_at: f32,
    is_open: bool,
    quiet: u32,
}

impl Hysteresis {
    const fn new(open_at: f32) -> Self {
        Self {
            open_at,
            is_open: false,
            quiet: 0,
        }
    }

    /// The voice gate's decision at its normal sensitivity, for Silero.
    #[must_use]
    pub const fn normal() -> Self {
        Self::new(OPEN_AT[2])
    }

    /// Whether speech is on after a chunk of this probability.
    pub fn step(&mut self, probability: f32) -> bool {
        if probability >= self.open_at {
            self.is_open = true;
            self.quiet = 0;
        } else if probability >= self.open_at / 2.0 {
            self.quiet = 0;
        } else if self.is_open {
            self.quiet = self.quiet.saturating_add(1);
            if self.quiet >= HOLD_CHUNKS {
                self.is_open = false;
            }
        }
        self.is_open
    }
}

/// Mutes a denoiser's output while the raw 48 kHz input holds no speech.
///
/// `feed` takes the raw input; `gain` is asked, sample by sample, for the output that
/// stands for input sample `t`. Decision `k` covers 48 kHz input
/// `k * CHUNK_48K .. (k + 1) * CHUNK_48K`; the output for `t` opens if the chunk holding
/// `t`, or any up to the first that ends 32 ms past it, heard speech: a word starting
/// late in a chunk leaves that chunk below the opening probability, and hearing ahead
/// keeps its onset. An output that lags the input by less than `LAG` falls back to the
/// newest decision, and so does one more than [`VoiceGate::REMEMBERED`] behind the input.
pub struct VoiceGate {
    listener: Listener,
    hysteresis: Hysteresis,
    /// Index of the sensitivity level into `OPEN_AT` and `FIRERED_OPEN_AT`.
    sensitivity: usize,
    decided: u64,
    open: [bool; HISTORY],
    gain: f32,
    floor: f32,
    attack: f32,
    release: f32,
}

impl VoiceGate {
    /// `depth_db` of 60 or more mutes completely. Hears with Silero at sensitivity
    /// level 3, the normal one.
    #[must_use]
    pub fn new(depth_db: f32, max_block: usize) -> Self {
        let mut gate = Self {
            listener: Listener::new(max_block, GATE_RESTART_CHUNKS),
            hysteresis: Hysteresis::new(OPEN_AT[2]),
            sensitivity: 2,
            decided: 0,
            open: [false; HISTORY],
            gain: 0.0,
            floor: 0.0,
            attack: 1.0 - (-1.0f32 / (0.010 * 48_000.0)).exp(),
            release: 1.0 - (-1.0f32 / (0.150 * 48_000.0)).exp(),
        };
        gate.set_depth(depth_db);
        gate
    }

    /// Hears with FireRedVAD's streaming model instead of Silero. Choose before the
    /// first `feed`: switching later starts the new model mid-stream.
    pub fn use_firered(&mut self, firered: bool) {
        self.listener.use_firered = firered;
        self.hysteresis = Hysteresis::new(self.open_at());
    }

    /// Sets the sensitivity `level`, from 1, which opens on the faintest voice, to 5,
    /// which opens only on a clear one. Takes effect at the next chunk without
    /// closing an open gate, so it can follow a live control.
    ///
    /// # Panics
    ///
    /// If `level` is not 1 to 5.
    pub fn set_sensitivity(&mut self, level: u8) {
        assert!((1..=5).contains(&level), "sensitivity must be 1 to 5");
        self.sensitivity = usize::from(level - 1);
        self.hysteresis.open_at = self.open_at();
    }

    fn open_at(&self) -> f32 {
        if self.listener.use_firered {
            FIRERED_OPEN_AT[self.sensitivity]
        } else {
            OPEN_AT[self.sensitivity]
        }
    }

    pub fn set_depth(&mut self, depth_db: f32) {
        self.floor = if depth_db >= 60.0 {
            0.0
        } else {
            10f32.powf(-depth_db.max(0.0) / 20.0)
        };
    }

    /// How far input sample `t` must lie behind the input fed so far for `gain(t)` to
    /// have every decision it asks for: the last of them ends less than two chunks
    /// past `t`, plus the resampler's group delay.
    pub const LAG: usize = 2 * CHUNK_48K + LPF_DELAY;

    /// How far input sample `t` may lie behind the input fed so far for `gain(t)`, or
    /// `open_over(t, ..)`, still to find its decisions instead of the newest one.
    pub const REMEMBERED: usize = HISTORY * CHUNK_48K + LPF_DELAY;

    /// Feed raw 48 kHz input.
    pub fn feed(&mut self, raw: &[f32]) {
        let Self {
            listener,
            hysteresis,
            decided,
            open,
            ..
        } = self;
        listener.hear(raw, |probability| {
            open[(*decided % HISTORY as u64) as usize] = hysteresis.step(probability);
            *decided += 1;
        });
    }

    /// Whether the newest decision hears speech.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.hysteresis.is_open
    }

    /// The decisions `open_over(t0, t1)` combines: the chunk holding `t0` through
    /// the first one that ends 32 ms past `t1`.
    fn chunks(t0: i64, t1: i64) -> (i64, i64) {
        let len = CHUNK_48K as i64;
        let first = (t0 + LPF_DELAY as i64).div_euclid(len).max(0);
        (first, (t1 + LPF_DELAY as i64 + len - 1).div_euclid(len))
    }

    /// Whether the gate opens for any output standing for input samples `t0..=t1`:
    /// a decision from the chunk holding `t0` through the first that ends 32 ms
    /// past `t1` heard speech. Decisions not made yet, or forgotten, give way to
    /// the newest.
    #[must_use]
    pub fn open_over(&self, t0: i64, t1: i64) -> bool {
        let (first, last) = Self::chunks(t0, t1);
        if last < first {
            false
        } else if (last as u64) < self.decided && self.decided - (first as u64) <= HISTORY as u64 {
            (first..=last).any(|k| self.open[(k as u64 % HISTORY as u64) as usize])
        } else {
            self.hysteresis.is_open
        }
    }

    /// Gain for the output standing for input sample `t` (negative before the stream).
    pub fn gain(&mut self, t: i64) -> f32 {
        let target = if self.open_over(t, t) {
            1.0
        } else {
            self.floor
        };
        let rate = if target > self.gain {
            self.attack
        } else {
            self.release
        };
        self.gain += (target - self.gain) * rate;
        self.gain
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh detector is the oracle of the one a poisoned state resets.
    #[test]
    fn poisoned_detector_starts_over() {
        let pcm = include_bytes!("../../testdata/speech.pcm");
        let speech: Vec<f32> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .step_by(3)
            .map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0)
            .collect();
        let chunks = speech.as_chunks::<CHUNK>().0;
        let mut detector = Detector::new(GATE_RESTART_CHUNKS);
        for chunk in &chunks[..10] {
            detector.process(chunk);
        }
        for model in &mut detector.models {
            model.h.fill(f32::NAN);
        }
        assert_eq!(detector.process(&chunks[10]), 0.0);
        let mut fresh = Detector::new(GATE_RESTART_CHUNKS);
        for chunk in &chunks[11..] {
            assert_eq!(detector.process(chunk), fresh.process(chunk));
        }
    }

    #[test]
    fn silence_keeps_the_gate_closed() {
        let mut gate = VoiceGate::new(40.0, 4096);
        gate.feed(&vec![0.0; CHUNK_48K * 40]);
        assert_eq!(gate.decided, 40);
        assert!(!gate.hysteresis.is_open);
        assert!(gate.gain(CHUNK_48K as i64 * 39) <= 0.011);
    }

    fn speech_48k() -> Vec<f32> {
        include_bytes!("../../testdata/speech.pcm")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0)
            .collect()
    }

    /// A fresh stream model is the oracle of one that has heard nothing.
    fn firered_is_fresh(gate: &mut VoiceGate) -> bool {
        let chunk: [f32; CHUNK] = std::array::from_fn(|i| 0.1 * (i as f32 * 0.3).sin());
        let mut heard = Vec::new();
        gate.listener.firered.push(&chunk, |p| heard.push(p));
        let mut fresh = Vec::new();
        StreamVad::new(CHUNK).push(&chunk, |p| fresh.push(p));
        heard == fresh
    }

    /// Past the restart a digital silence costs no inference, and FireRedVAD
    /// runs none on it at all: a muted microphone pays for Silero's first
    /// second only.
    #[test]
    fn silence_past_restart_runs_no_detector() {
        for firered in [false, true] {
            let mut gate = VoiceGate::new(40.0, CHUNK_48K);
            gate.use_firered(firered);
            let chunks = SILENT_RESET_CHUNKS as usize + 50;
            gate.feed(&vec![0.0; CHUNK_48K * chunks]);
            assert_eq!(gate.decided, chunks as u64);
            assert_eq!(gate.listener.detector.chunks, 0, "FireRedVAD {firered}");
            assert!(firered_is_fresh(&mut gate), "FireRedVAD {firered}");
        }
    }

    /// After a digital silence too short to restart them, the detectors hear
    /// what follows after silence: near-silence does not reopen the gate on
    /// the speech heard before.
    #[test]
    fn near_silence_after_silence_stays_closed() {
        let speech = speech_48k();
        let mut seed = 3u32;
        let hush: Vec<f32> = (0..CHUNK_48K * 20)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                2e-5 * ((seed >> 8) as f32 / 8_388_608.0 - 1.0)
            })
            .collect();
        for firered in [false, true] {
            let mut gate = VoiceGate::new(40.0, CHUNK_48K);
            gate.use_firered(firered);
            gate.feed(&speech[..CHUNK_48K * 20]);
            gate.feed(&vec![0.0; CHUNK_48K * 20]);
            assert!(!gate.hysteresis.is_open, "FireRedVAD {firered}: still open");
            for chunk in hush.chunks(CHUNK_48K) {
                gate.feed(chunk);
                assert!(!gate.hysteresis.is_open, "FireRedVAD {firered}: reopened");
            }
        }
    }

    #[test]
    fn long_silence_restarts_detector() {
        let speech = speech_48k();
        for firered in [false, true] {
            let mut gate = VoiceGate::new(40.0, CHUNK_48K);
            gate.use_firered(firered);
            gate.feed(&speech[..CHUNK_48K * 20]);
            // The resampler's tail keeps the first silent chunk above the silence peak.
            gate.feed(&vec![0.0; CHUNK_48K * (SILENT_RESET_CHUNKS as usize + 1)]);
            assert_eq!(gate.listener.detector.chunks, 0, "FireRedVAD {firered}");
            assert!(firered_is_fresh(&mut gate), "FireRedVAD {firered}");
        }
    }

    #[test]
    fn output_lag_finds_its_decisions() {
        let mut gate = VoiceGate::new(40.0, 1);
        for fed in 1..=CHUNK_48K * 6 {
            gate.feed(&[0.01 * (fed as f32 * 0.3).sin()]);
            let Some(t) = fed.checked_sub(VoiceGate::LAG) else {
                continue;
            };
            let (first, last) = VoiceGate::chunks(t as i64, t as i64);
            assert!(
                (last as u64) < gate.decided,
                "input {t} undecided after {fed} fed"
            );
            assert!(gate.decided - first as u64 <= HISTORY as u64);
        }
    }

    #[test]
    fn oldest_remembered_decision_answers() {
        let speech = speech_48k();
        let mut gate = VoiceGate::new(40.0, CHUNK_48K);
        let mut chunks = speech.as_chunks::<CHUNK_48K>().0.iter();
        while !gate.hysteresis.is_open {
            gate.feed(chunks.next().expect("the gate opens on the speech"));
        }
        let opened = gate.decided - 1;
        // Silence until the opening decision is the oldest remembered, the gate closed.
        gate.feed(&vec![0.0; CHUNK_48K * (HISTORY - 1)]);
        assert_eq!(gate.decided - opened, HISTORY as u64);
        assert!(!gate.hysteresis.is_open);
        let fed = (gate.decided as usize * CHUNK_48K) as i64;
        let oldest = fed - VoiceGate::REMEMBERED as i64;
        assert!(gate.open_over(oldest, oldest));
        // One sample earlier lies in the chunk before, which the gate has forgotten.
        assert!(!gate.open_over(oldest - 1, oldest - 1));
    }

    #[test]
    fn chunks_span_32_ms_from_sample() {
        let len = CHUNK_48K as i64;
        for t in 0..len * 4 {
            let (first, last) = VoiceGate::chunks(t, t);
            let u = t + LPF_DELAY as i64;
            assert!(first * len <= u && u < (first + 1) * len, "t {t}");
            // The last chunk ends at least one chunk past `t`, by less than one chunk
            // more, which is what LAG pays for.
            let end = (last + 1) * len;
            assert!(end >= u + len && end < u + 2 * len, "t {t}");
        }
    }

    #[test]
    fn gate_without_depth_starts_closed() {
        // The plugins build the gate at instantiation and set the depth on first run.
        let mut gate = VoiceGate::new(0.0, 0);
        gate.set_depth(40.0);
        assert!(gate.gain(-1) <= 0.011);
    }

    #[test]
    fn depth_sets_floor_sixty_mutes() {
        let mut gate = VoiceGate::new(40.0, 0);
        assert!((gate.floor - 0.01).abs() < 1e-6);
        gate.set_depth(60.0);
        assert_eq!(gate.floor, 0.0);
        gate.set_depth(0.0);
        assert_eq!(gate.floor, 1.0);
    }

    #[test]
    fn gate_closes_after_quiet_hold() {
        let mut gate = Hysteresis::new(0.2);
        assert!(gate.step(0.9));
        assert!((0..HOLD_CHUNKS - 1).all(|_| gate.step(0.0)));
        // A chunk between the thresholds keeps the state and restarts the hold.
        assert!(gate.step(0.15));
        assert!((0..HOLD_CHUNKS - 1).all(|_| gate.step(0.0)));
        assert!(!gate.step(0.0));
        // Closed, it stays closed between the thresholds and opens at 0.2.
        assert!(!gate.step(0.15));
        assert!(gate.step(0.2));
    }

    #[test]
    fn sensitivity_follows_detector_choice() {
        let mut gate = VoiceGate::new(40.0, 0);
        gate.set_sensitivity(5);
        assert_eq!(gate.hysteresis.open_at, 0.6);
        gate.use_firered(true);
        assert_eq!(gate.hysteresis.open_at, 0.95);
        gate.set_sensitivity(1);
        assert_eq!(gate.hysteresis.open_at, 0.5);
    }

    #[test]
    fn sensitivity_change_keeps_gate_open() {
        let mut gate = VoiceGate::new(40.0, 0);
        assert!(gate.hysteresis.step(0.25));
        gate.set_sensitivity(5);
        // Between level 5's thresholds an open gate stays open.
        assert!(gate.hysteresis.step(0.3));
    }
}
