//! 48 kHz streaming as the reference's session runs it: a frame is computed
//! once its window of input is complete, synthesized once the frame its
//! look-ahead reads has been computed, and an output sample is released once
//! every frame over it has been synthesized. The output is the input plus the
//! overlap-added correction, divided by the summed squared window.

use crate::network::Network;
use crate::vulkan::Gpu;
use crate::{BINS, CORRECTION_BOUND, HOP, LOOKAHEADS, Model, N_FFT};
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use silero_vad::VoiceGate;
use std::sync::Arc;

/// The largest capacity of a [`Stream`], for whole recordings.
pub const MAX_FRAMES: usize = 8;
const HALF: usize = N_FFT / 2;
/// The longest push whose buffers a new stream holds room for: pushes up to it
/// never allocate.
pub const RESERVED_PUSH: usize = 8192;

/// Frames the network runs for before its first pause, to learn the background,
/// and after the last speech.
const LISTEN: usize = 300;
const HOLD: usize = 100;
/// A decoder output whose mask, `2 tanh` of it, takes the whole bin away.
const NOTHING: [f32; 4] = [-0.549_306_15, 0.0, 0.0, 0.0];

/// Where the network runs.
enum Engine {
    Cpu(Box<Network>),
    Gpu(Box<Gpu>),
}

impl Engine {
    fn capacity(&self) -> usize {
        match self {
            Self::Cpu(n) => n.capacity(),
            Self::Gpu(g) => g.capacity(),
        }
    }

    fn lookahead(&self) -> usize {
        match self {
            Self::Cpu(n) => n.lookahead(),
            Self::Gpu(g) => g.lookahead(),
        }
    }

    fn restart(&mut self, lookahead: usize) {
        match self {
            Self::Cpu(n) => n.restart(lookahead),
            Self::Gpu(g) => g.restart(lookahead),
        }
    }
}

pub struct Stream {
    network: Engine,
    /// Whether the GPU failed: from then on every frame passes dry.
    failed: bool,
    /// The look-ahead in frames.
    lookahead: usize,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    /// The periodic Hann window.
    window: Vec<f32>,
    /// Input samples from `audio_base` on.
    audio: Vec<f32>,
    audio_base: usize,
    /// Frames computed, and frames synthesized.
    computed: usize,
    emitted: usize,
    /// Spectra and decoder outputs of the frames not yet synthesized, by
    /// frame modulo `ring`.
    spectra: Vec<Complex<f32>>,
    raw: Vec<f32>,
    ring: usize,
    /// Overlap-add of the correction and of the squared window, from output
    /// position `ola_base`, where position `p` is sample `p - N_FFT / 2`.
    ola: Vec<f32>,
    envelope: Vec<f32>,
    ola_base: usize,
    released: usize,
    /// How much of the correction the output takes: 1 for the voice alone.
    correction: f32,
    /// Hears the raw input while `pauses`.
    gate: VoiceGate,
    pauses: bool,
    /// The frame from which the network rests unless speech is heard.
    rests_at: usize,
    batch_spectra: Vec<Complex<f32>>,
    batch_raw: Vec<f32>,
    frame: Vec<f32>,
    spectrum: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
}

impl Stream {
    /// A stream at look-ahead index `lookahead` of [`LOOKAHEADS`], computing up
    /// to `capacity` frames per call on `threads` threads, the caller's among
    /// them, kept on one hardware thread of each fast core; a model on a GPU
    /// runs there, on the caller's thread alone.
    ///
    /// # Errors
    /// If the GPU has no room for the stream.
    ///
    /// # Panics
    /// If `lookahead` is not an index of [`LOOKAHEADS`], `capacity` is 0 or
    /// above [`MAX_FRAMES`], or a thread cannot be started.
    pub fn new(
        model: &Model,
        lookahead: usize,
        capacity: usize,
        threads: usize,
    ) -> Result<Self, String> {
        assert!(lookahead < LOOKAHEADS.len() && (1..=MAX_FRAMES).contains(&capacity));
        let network = match &model.gpu {
            Some(backbone) => Engine::Gpu(Box::new(Gpu::new(backbone, capacity, lookahead)?)),
            None => Engine::Cpu(Box::new(Network::new(
                &model.weights,
                capacity,
                lookahead,
                threads,
            ))),
        };
        let mut gate = VoiceGate::new(0.0, RESERVED_PUSH);
        // Hears the faintest voice: at the next level a word's start was cut.
        gate.set_sensitivity(1);
        let mut planner = RealFftPlanner::new();
        let forward = planner.plan_fft_forward(N_FFT);
        let inverse = planner.plan_fft_inverse(N_FFT);
        let scratch_len = forward.get_scratch_len().max(inverse.get_scratch_len());
        // Room for the longest look-ahead, which `reset` may choose.
        let ring = LOOKAHEADS[LOOKAHEADS.len() - 1] + capacity + 1;
        let window = (0..N_FFT)
            .map(|n| {
                (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos()) as f32
            })
            .collect();
        Ok(Self {
            network,
            failed: false,
            lookahead: LOOKAHEADS[lookahead],
            forward,
            inverse,
            window,
            audio: Vec::with_capacity(2 * N_FFT + HOP * (ring + 1) + RESERVED_PUSH),
            audio_base: 0,
            computed: 0,
            emitted: 0,
            spectra: vec![Complex::default(); ring * BINS],
            raw: vec![0.0; ring * BINS * 4],
            ring,
            ola: Vec::with_capacity(2 * N_FFT + RESERVED_PUSH),
            envelope: Vec::with_capacity(2 * N_FFT + RESERVED_PUSH),
            ola_base: 0,
            released: 0,
            correction: 1.0,
            gate,
            pauses: false,
            rests_at: LISTEN,
            batch_spectra: vec![Complex::default(); capacity * BINS],
            batch_raw: vec![0.0; capacity * BINS * 4],
            frame: vec![0.0; N_FFT],
            spectrum: vec![Complex::default(); BINS],
            scratch: vec![Complex::default(); scratch_len],
        })
    }

    /// Input samples that follow an output sample before its release, at most.
    #[must_use]
    pub fn latency(&self) -> usize {
        N_FFT - 1 + HOP * self.lookahead
    }

    /// Starts a new stream at look-ahead index `lookahead`, keeping the buffers and
    /// what the voice detector last heard.
    ///
    /// # Panics
    /// If `lookahead` is not an index of [`LOOKAHEADS`].
    pub fn reset(&mut self, lookahead: usize) {
        self.network.restart(lookahead);
        self.failed = false;
        self.lookahead = LOOKAHEADS[lookahead];
        self.audio.clear();
        self.audio_base = 0;
        self.computed = 0;
        self.emitted = 0;
        self.ola.clear();
        self.envelope.clear();
        self.ola_base = 0;
        self.released = 0;
        self.rests_at = LISTEN;
    }

    /// Whether the GPU failed since the stream began: its frames pass dry until
    /// [`Stream::reset`], and after it too where the driver lost the GPU, until
    /// every stream and the model on it are gone.
    #[must_use]
    pub fn failed(&self) -> bool {
        self.failed
    }

    /// Makes the GPU's next call fail.
    #[cfg(test)]
    pub fn lose_gpu(&mut self) {
        if let Engine::Gpu(gpu) = &mut self.network {
            gpu.lost = true;
        }
    }

    /// Keeps the background the network removes `db` below its level, 0 to
    /// 100: the output is the voice and that much of the rest of the input. 100,
    /// the default, keeps the voice alone; 0 passes the input as it is.
    pub fn set_attenuation_db(&mut self, db: f32) {
        let db = if db.is_nan() {
            100.0
        } else {
            db.clamp(0.0, 100.0)
        };
        self.correction = if db >= 100.0 {
            1.0
        } else {
            1.0 - 10f32.powf(-db / 20.0)
        };
    }

    /// Whether the network rests from a second after the last speech a voice
    /// detector hears until the next; the output then holds what
    /// [`Stream::set_attenuation_db`] keeps of the input. The latency stays. Off
    /// by default.
    pub fn set_pauses(&mut self, pauses: bool) {
        if pauses && !self.pauses {
            self.rests_at = self.computed + LISTEN;
        }
        self.pauses = pauses;
    }

    /// Lets the network's threads ask RTKit for the caller's priority, on a
    /// caller that is no host's audio thread.
    pub fn allow_blocking(&mut self) {
        if let Engine::Cpu(network) = &mut self.network {
            network.allow_blocking();
        }
    }

    /// Feeds `input` and appends the output samples it completes to `out`.
    pub fn push(&mut self, model: &Model, input: &[f32], out: &mut Vec<f32>) {
        if !self.pauses {
            return self.take(model, input, out);
        }
        // Short enough that the detector's hold outlasts a piece.
        for piece in input.chunks(RESERVED_PUSH) {
            self.gate.feed(piece);
            self.take(model, piece, out);
        }
    }

    fn take(&mut self, model: &Model, input: &[f32], out: &mut Vec<f32>) {
        self.audio.extend_from_slice(input);
        let total = self.audio_base + self.audio.len();
        let computable = if total >= HALF {
            (total - HALF) / HOP + 1
        } else {
            0
        };
        self.advance(model, computable);
        let upto = (self.emitted * HOP).saturating_sub(HALF);
        self.release(upto, out);
        self.trim();
    }

    /// Ends the stream: computes the frames over its last samples, zeros past
    /// them, and appends every remaining output sample to `out`. Only
    /// [`Stream::reset`] and [`Stream::failed`] may follow.
    pub fn flush(&mut self, model: &Model, out: &mut Vec<f32>) {
        let total = self.audio_base + self.audio.len();
        self.advance(model, total / HOP + 1);
        let last = self.computed - 1;
        while self.emitted < self.computed {
            self.synthesize((self.emitted + self.lookahead).min(last));
        }
        self.release(total, out);
    }

    /// Computes every frame below `limit`, as many at once as the network
    /// takes, and synthesizes each frame whose look-ahead frame is computed.
    fn advance(&mut self, model: &Model, limit: usize) {
        while self.computed < limit {
            let count = (limit - self.computed).min(self.network.capacity());
            for k in 0..count {
                self.analyze(self.computed + k);
                self.batch_spectra[k * BINS..(k + 1) * BINS].copy_from_slice(&self.spectrum);
            }
            #[cfg(test)]
            if let Engine::Cpu(network) = &mut self.network {
                crate::plugin_faults::hit(network.poison_point());
            }
            let raw = &mut self.batch_raw[..count * BINS * 4];
            let spectra = &self.batch_spectra[..count * BINS];
            if self.pauses && self.gate.is_open() {
                self.rests_at = self.rests_at.max(self.computed + count + HOLD);
            }
            let rests = self.pauses && self.computed >= self.rests_at;
            match &mut self.network {
                _ if rests && !self.failed => {
                    raw.as_chunks_mut().0.fill(NOTHING);
                }
                // SAFETY: a `Model` exists only on a CPU with AVX2 and FMA.
                Engine::Cpu(network) => unsafe { network.run(&model.weights, spectra, raw) },
                Engine::Gpu(_) if self.failed => raw.fill(0.0),
                Engine::Gpu(gpu) => {
                    // SAFETY: as above.
                    if let Err(e) = unsafe { gpu.run(&model.weights, spectra, raw) } {
                        plugin_guard::log(
                            c"voice-isolator",
                            &format!("{e}; the input passes as it is"),
                        );
                        self.failed = true;
                        raw.fill(0.0);
                    }
                }
            }
            // A state gone non-finite starts the network again; these frames
            // pass dry, a zero correction.
            if !raw.iter().all(|v| v.is_finite()) {
                let lookahead = self.network.lookahead();
                self.network.restart(lookahead);
                raw.fill(0.0);
            }
            for k in 0..count {
                let slot = (self.computed + k) % self.ring;
                self.spectra[slot * BINS..(slot + 1) * BINS]
                    .copy_from_slice(&self.batch_spectra[k * BINS..(k + 1) * BINS]);
                self.raw[slot * BINS * 4..(slot + 1) * BINS * 4]
                    .copy_from_slice(&self.batch_raw[k * BINS * 4..(k + 1) * BINS * 4]);
            }
            self.computed += count;
            while self.emitted + self.lookahead < self.computed {
                self.synthesize(self.emitted + self.lookahead);
            }
        }
    }

    /// The spectrum of frame `g` into `self.spectrum`: its window of the input,
    /// zeros where there is none.
    fn analyze(&mut self, g: usize) {
        let start = (g * HOP) as isize - HALF as isize;
        for (n, v) in self.frame.iter_mut().enumerate() {
            let at = start + n as isize;
            let i = at - self.audio_base as isize;
            *v = if at >= 0 && i >= 0 && (i as usize) < self.audio.len() {
                self.audio[i as usize] * self.window[n]
            } else {
                0.0
            };
        }
        self.forward
            .process_with_scratch(&mut self.frame, &mut self.spectrum, &mut self.scratch)
            .expect("the buffers have the plan's lengths");
    }

    /// Synthesizes the next frame from the decoder output of frame `source`.
    fn synthesize(&mut self, source: usize) {
        let g = self.emitted;
        let slot = g % self.ring;
        let raw = &self.raw[(source % self.ring) * BINS * 4..][..BINS * 4];
        let spectrum = &self.spectra[slot * BINS..(slot + 1) * BINS];
        for ((out, x), r) in self
            .spectrum
            .iter_mut()
            .zip(spectrum)
            .zip(raw.as_chunks::<4>().0)
        {
            let mask = Complex::new(2.0 * r[0].tanh(), 2.0 * r[1].tanh());
            let (a, b) = (r[2].tanh(), r[3].tanh());
            let norm = (a * a + b * b).sqrt().max(1.0);
            let reach = CORRECTION_BOUND * x.norm() / norm;
            *out = x * mask + Complex::new(a * reach, b * reach);
        }
        // The inverse transform takes the real parts of the end bins only.
        self.spectrum[0].im = 0.0;
        self.spectrum[BINS - 1].im = 0.0;
        self.inverse
            .process_with_scratch(&mut self.spectrum, &mut self.frame, &mut self.scratch)
            .expect("the buffers have the plan's lengths");
        let at = g * HOP - self.ola_base;
        if self.ola.len() < at + N_FFT {
            self.ola.resize(at + N_FFT, 0.0);
            self.envelope.resize(at + N_FFT, 0.0);
        }
        let scale = 1.0 / N_FFT as f32;
        for n in 0..N_FFT {
            let w = self.window[n];
            self.ola[at + n] += self.frame[n] * scale * w;
            self.envelope[at + n] += w * w;
        }
        self.emitted += 1;
    }

    /// Appends output samples `released..upto` to `out`.
    fn release(&mut self, upto: usize, out: &mut Vec<f32>) {
        let total = self.audio_base + self.audio.len();
        let upto = upto.min(total);
        for n in self.released..upto {
            let p = n + HALF - self.ola_base;
            let delta = self.ola[p] / self.envelope[p].max(1e-11);
            out.push(self.audio[n - self.audio_base] + self.correction * delta);
        }
        self.released = self.released.max(upto);
    }

    /// Drops the input and overlap-add no frame or release still needs: the
    /// next frame overlaps from its start, which the first frames' outputs,
    /// half a window before it, do not reach yet.
    fn trim(&mut self) {
        let keep_ola = (self.released + HALF).min(self.emitted * HOP);
        if keep_ola > self.ola_base {
            let drop = (keep_ola - self.ola_base).min(self.ola.len());
            self.ola.drain(..drop);
            self.envelope.drain(..drop);
            self.ola_base += drop;
        }
        let needed = self
            .released
            .min((self.computed * HOP).saturating_sub(HALF));
        if needed > self.audio_base {
            self.audio.drain(..needed - self.audio_base);
            self.audio_base = needed;
        }
    }
}
