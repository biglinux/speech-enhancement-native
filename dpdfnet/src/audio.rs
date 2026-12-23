//! Mono 48 kHz streaming adapter. Arbitrary host block sizes, including in-place.
//! Two-hop framing delay + four-hop model delay = 2880 samples (60 ms).
use crate::{
    Bundle, Result,
    model::{BINS, FFT, HOP, MODEL_DELAY, Model},
};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::sync::Arc;
pub const LATENCY: usize = (2 + MODEL_DELAY) * HOP;

/// Windowed FFT of the newest hop over the one before it.
pub(crate) struct Analysis {
    fft: Arc<dyn RealToComplex<f32>>,
    scratch: Vec<Complex32>,
    window: Vec<f32>,
    history: Vec<f32>,
    real: Vec<f32>,
    complex: Vec<Complex32>,
    spectrum: Vec<f32>,
}
impl Analysis {
    pub(crate) fn new(window: &[f32]) -> Result<Self> {
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(FFT);
        let mut s = Self {
            scratch: fft.make_scratch_vec(),
            fft,
            window: window.to_vec(),
            history: vec![0.0; FFT],
            real: vec![0.0; FFT],
            complex: vec![Complex32::new(0.0, 0.0); BINS],
            spectrum: vec![0.0; BINS * 2],
        };
        // Prefault scratch + exercise FFT dispatch during initialization, outside the callback.
        s.fft
            .process_with_scratch(&mut s.real, &mut s.complex, &mut s.scratch)
            .map_err(|e| e.to_string())?;
        s.real.fill(0.0);
        s.complex.fill(Complex32::new(0.0, 0.0));
        Ok(s)
    }
    /// Forgets the previous hop, as at the start of a stream.
    pub(crate) fn reset(&mut self) {
        self.history.fill(0.0);
    }
    /// The interleaved spectrum, or `None` if the transform failed.
    pub(crate) fn run(&mut self, hop: &[f32]) -> Option<&[f32]> {
        self.history.copy_within(HOP..FFT, 0);
        self.history[HOP..].copy_from_slice(hop);
        for ((r, &x), &w) in self.real.iter_mut().zip(&self.history).zip(&self.window) {
            *r = x * w;
        }
        self.fft
            .process_with_scratch(&mut self.real, &mut self.complex, &mut self.scratch)
            .ok()?;
        for (o, c) in self
            .spectrum
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(&self.complex)
        {
            o[0] = c.re;
            o[1] = c.im;
        }
        Some(&self.spectrum)
    }
}

/// Inverse FFT and overlap-add of one enhanced spectrum.
pub(crate) struct Synthesis {
    ifft: Arc<dyn ComplexToReal<f32>>,
    scratch: Vec<Complex32>,
    window: Vec<f32>,
    real: Vec<f32>,
    complex: Vec<Complex32>,
    ola: Vec<f32>,
}
impl Synthesis {
    fn new(window: &[f32]) -> Result<Self> {
        let ifft = RealFftPlanner::<f32>::new().plan_fft_inverse(FFT);
        let mut s = Self {
            scratch: ifft.make_scratch_vec(),
            ifft,
            window: window.to_vec(),
            real: vec![0.0; FFT],
            complex: vec![Complex32::new(0.0, 0.0); BINS],
            ola: vec![0.0; FFT],
        };
        s.ifft
            .process_with_scratch(&mut s.complex, &mut s.real, &mut s.scratch)
            .map_err(|e| e.to_string())?;
        s.real.fill(0.0);
        s.complex.fill(Complex32::new(0.0, 0.0));
        Ok(s)
    }
    /// Writes the next output hop; false if the transform failed or the result is
    /// not finite, which also catches a non-finite spectrum.
    pub(crate) fn run(&mut self, spec: &[f32], hop: &mut [f32]) -> bool {
        for (o, x) in self.complex.iter_mut().zip(spec.as_chunks::<2>().0) {
            o.re = x[0];
            o.im = x[1];
        }
        // Real inverse transform requires real-valued DC and Nyquist bins.
        self.complex[0].im = 0.0;
        self.complex[BINS - 1].im = 0.0;
        if self
            .ifft
            .process_with_scratch(&mut self.complex, &mut self.real, &mut self.scratch)
            .is_err()
        {
            return false;
        }
        for ((o, &r), &w) in self.ola.iter_mut().zip(&self.real).zip(&self.window) {
            *o += r * w / FFT as f32;
            if !o.is_finite() {
                return false;
            }
        }
        hop.copy_from_slice(&self.ola[..HOP]);
        self.ola.copy_within(HOP..FFT, 0);
        self.ola[HOP..].fill(0.0);
        true
    }
}

/// The streaming engine behind the plugin: 48 kHz mono in, the enhanced signal
/// `LATENCY` samples later out, for any block size.
pub struct AudioProcessor {
    // Keeps the weights alive while this instance uses them, which is what lets
    // the plugin share one bundle between instances.
    _bundle: Arc<Bundle>,
    pub(crate) model: Model,
    analysis: Analysis,
    synthesis: Synthesis,
    pending_in: Vec<f32>,
    pending_out: Vec<f32>,
    position: usize,
    dry_mix: f32,
    target_mix: f32,
    last_control: f32,
    mix_step: f32,
    /// The next control applies at once instead of ramping: set by `new` and `reset`.
    snap: bool,
    fault: bool,
    silence: Silence,
    /// All zeros: the spectrum synthesis gets while the model rests.
    rest: Vec<f32>,
}

/// Silent hops the model still runs before it rests (2 s): its recurrent state
/// has settled on the input floor by then, and freezes there until sound returns.
const SILENCE_SKIP_AFTER: u32 = 200;
/// Hops the model then runs on silence, so the analysis window and its delay
/// lines let out the quiet sound they hold on time instead of freezing it
/// until the next sound: the deep filter's five frames, each masked two hops
/// late.
const SILENCE_DRAIN: u32 = 7;
/// The input hop the model drains on.
pub(crate) const DRAIN_HOP: [f32; HOP] = [0.0; HOP];

/// What the model does with one input hop.
pub(crate) enum Step {
    Run,
    /// Runs on [`DRAIN_HOP`] in place of the input.
    Drain,
    /// Skipped; the output is silence.
    Rest,
}

/// Decides, hop by hop, when the model rests on a muted input; the plugin and
/// the offline pipeline share it so their outputs stay identical.
#[derive(Default)]
pub(crate) struct Silence {
    /// Consecutive silent input hops ([`ops::is_silent`]).
    hops: u32,
}

impl Silence {
    pub(crate) fn step(&mut self, hop: &[f32]) -> Step {
        self.hops = if ops::is_silent(hop) {
            self.hops.saturating_add(1)
        } else {
            0
        };
        if self.hops <= SILENCE_SKIP_AFTER {
            Step::Run
        } else if self.hops <= SILENCE_SKIP_AFTER + SILENCE_DRAIN {
            Step::Drain
        } else {
            Step::Rest
        }
    }
}

impl AudioProcessor {
    /// # Errors
    /// If the bundle's weights do not build the model or its analysis and synthesis windows.
    pub fn new(bundle: Arc<Bundle>) -> Result<Self> {
        let mut model = Model::new(&bundle)?;
        model.set_input_floor(true);
        let analysis = Analysis::new(&model.window)?;
        let synthesis = Synthesis::new(&model.window)?;
        Ok(Self {
            _bundle: bundle,
            model,
            analysis,
            synthesis,
            pending_in: vec![0.0; HOP],
            pending_out: vec![0.0; HOP],
            position: 0,
            dry_mix: 0.0,
            target_mix: 0.0,
            last_control: 100.0,
            mix_step: 1.0 / 5.0,
            snap: true,
            fault: false,
            silence: Silence::default(),
            rest: vec![0.0; BINS * 2],
        })
    }
    /// The parts of a processor fresh from `reset`, for the offline pipeline.
    /// The dry mix stays constant while the control does not change.
    pub(crate) fn into_parts(self) -> (Analysis, Model, Synthesis, f32) {
        (self.analysis, self.model, self.synthesis, self.dry_mix)
    }
    /// Noise attenuation in dB: 0 keeps the input, 100 or a non-finite value
    /// is full enhancement. A change ramps over at most five hops, except the
    /// first control after `new` or `reset`, which applies at once. While the
    /// model rests the output is silence, whatever the attenuation.
    pub fn set_attenuation_db(&mut self, db: f32) {
        let db = if db.is_finite() {
            db.clamp(0.0, 100.0)
        } else {
            100.0
        };
        if db != self.last_control {
            self.target_mix = ops::atten_lim_from_db(db);
            self.last_control = db;
        }
        if self.snap {
            self.dry_mix = self.target_mix;
            self.snap = false;
        }
    }
    /// Clears the stream state and a latched fault, as LADSPA `activate` does.
    pub fn reset(&mut self) {
        // The spectrum test interface turns the floor off.
        self.model.set_input_floor(true);
        self.restart_model();
        self.pending_in.fill(0.0);
        self.pending_out.fill(0.0);
        self.position = 0;
        self.dry_mix = self.target_mix;
        self.snap = true;
        self.fault = false;
        self.silence = Silence::default();
    }
    /// Forgets the model's state and the transforms' overlap, as at the start of a
    /// stream, without allocating.
    fn restart_model(&mut self) {
        self.model.reset();
        self.analysis.reset();
        self.synthesis.ola.fill(0.0);
    }
    /// Whether a panic silenced the output until the next `reset`.
    pub fn faulted(&self) -> bool {
        self.fault
    }
    /// Silence until `reset`, after a panic left the state unknown.
    pub(crate) fn latch_fault(&mut self) {
        self.fault = true;
        self.pending_out.fill(0.0);
    }
    /// One sample in, one out: any block partition gives the same output, with no
    /// queues to grow. The caller sets FTZ/DAZ, as `process` does, to get the
    /// plugin's bits.
    #[inline]
    pub fn sample(&mut self, x: f32) -> f32 {
        // `process_hop` only emits finite hops, and a fault zeroes them.
        let y = self.pending_out[self.position];
        self.pending_in[self.position] = plugin_guard::input_sample(x);
        self.position += 1;
        if self.position == HOP {
            self.position = 0;
            self.process_hop();
        }
        if self.fault { 0.0 } else { y }
    }
    /// Processes a block under the plugin's FTZ/DAZ setting.
    ///
    /// # Panics
    /// If `input` and `output` differ in length.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), output.len());
        let _denormals = ops::DenormalGuard::new();
        for (y, &x) in output.iter_mut().zip(input) {
            *y = self.sample(x);
        }
    }
    /// Enhances the hop in `pending_in` into `pending_out`. A hop whose result or
    /// carried state is not finite restarts the model and passes the hop dry.
    fn process_hop(&mut self) {
        #[cfg(test)]
        crate::plugin_faults::hit(&mut self.synthesis.ola);
        if self.fault {
            self.pending_out.fill(0.0);
        } else if !self.enhance_hop() || !self.model.state_is_finite() {
            self.restart_model();
            self.pending_out.copy_from_slice(&self.pending_in);
        }
    }
    fn enhance_hop(&mut self) -> bool {
        let step = self.silence.step(&self.pending_in);
        let heard: &[f32] = match step {
            Step::Drain => &DRAIN_HOP,
            Step::Run | Step::Rest => &self.pending_in,
        };
        // Analysis and synthesis keep their history while the model rests, so
        // sound resumes in step.
        let Some(spectrum) = self.analysis.run(heard) else {
            return false;
        };
        self.dry_mix += (self.target_mix - self.dry_mix).clamp(-self.mix_step, self.mix_step);
        if matches!(step, Step::Rest) {
            return self.synthesis.run(&self.rest, &mut self.pending_out);
        }
        let spec = self.model.process_spectrum(spectrum, self.dry_mix);
        self.synthesis.run(spec, &mut self.pending_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// After 2 s of a muted microphone the model rests and the output is
    /// silence; sound after it comes out as from a model that never rested,
    /// within the residue its frozen state leaves.
    #[test]
    fn model_rests_in_silence_and_resumes() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/model/dpdfnet2_48khz_hr-w8a16");
        let open = || {
            let mut p = AudioProcessor::new(Bundle::open(dir).unwrap()).unwrap();
            p.set_attenuation_db(48.0);
            p
        };
        let (mut rested, mut awake) = (open(), open());
        let quiet = vec![0.0f32; 3 * 48_000];
        let mut out = vec![1.0f32; quiet.len()];
        rested.process(&quiet, &mut out);
        assert!(rested.silence.hops > SILENCE_SKIP_AFTER + SILENCE_DRAIN);
        let resting = (SILENCE_SKIP_AFTER + SILENCE_DRAIN + 1) as usize * HOP + LATENCY;
        assert!(out[resting..].iter().all(|&v| v == 0.0));
        // The same 3 s through a model that never rests: silence in, near
        // silence out, its state settled as the rested one's froze.
        for chunk in quiet.chunks(HOP) {
            awake.silence = Silence::default();
            awake.process(chunk, &mut vec![0.0; chunk.len()]);
        }
        let tone: Vec<f32> = (0..48_000).map(|i| 0.3 * (i as f32 * 0.07).sin()).collect();
        let (mut a, mut b) = (vec![0.0f32; tone.len()], vec![0.0f32; tone.len()]);
        rested.process(&tone, &mut a);
        awake.process(&tone, &mut b);
        assert_eq!(rested.silence.hops, 0);
        let error: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
        let power: f32 = b.iter().map(|y| y * y).sum();
        assert!(
            power > 0.0 && error < 1e-4 * power,
            "error {error} power {power}"
        );
    }

    /// A sound too quiet to keep the model awake, heard just before it rests,
    /// comes out on time and never again: the rest leaves no delay line
    /// holding it for the next sound.
    #[test]
    fn rest_leaves_no_sound_behind() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/model/dpdfnet2_48khz_hr-w8a16");
        // A click at the end of the last hop the model runs before resting,
        // below the silence threshold, then a loud click 1 s into the rest.
        let mut input = vec![0.0f32; 4 * 48_000];
        input[SILENCE_SKIP_AFTER as usize * HOP - 1] = 0.005;
        input[3 * 48_000] = 0.5;
        // Through a model that rests and one that never does, at `db`.
        let outputs = |db: f32| {
            let open = || {
                let mut p = AudioProcessor::new(Bundle::open(dir).unwrap()).unwrap();
                p.set_attenuation_db(db);
                p
            };
            let (mut rested, mut awake) = (open(), open());
            let (mut a, mut b) = (vec![0.0f32; input.len()], vec![0.0f32; input.len()]);
            for ((chunk, a), b) in input
                .chunks(HOP)
                .zip(a.chunks_mut(HOP))
                .zip(b.chunks_mut(HOP))
            {
                rested.process(chunk, a);
                awake.silence = Silence::default();
                awake.process(chunk, b);
            }
            (a, b)
        };
        let energy = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>();
        let diff =
            |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum() };
        let (quiet, wake) = (0..3 * 48_000, 3 * 48_000..input.len());
        // Fully enhanced, the drain lets out every filter tap that heard the
        // click, so the rested model's output matches exactly until it wakes.
        let (a, b) = outputs(100.0);
        let late = diff(&a[quiet.clone()], &b[quiet.clone()]);
        assert!(late == 0.0, "late {late} at 100 dB");
        // On the dry path the click comes out on time, and after the wake the
        // outputs match: no delay line kept it.
        let (a, b) = outputs(0.0);
        let click = energy(&b[quiet.clone()]);
        let late = diff(&a[quiet.clone()], &b[quiet]);
        let replay = diff(&a[wake.clone()], &b[wake]);
        assert!(
            click > 0.0 && late < 1e-2 * click,
            "late {late} click {click}"
        );
        assert!(replay < 1e-2 * click, "replay {replay} click {click}");
    }

    // The plugin's order: activate resets, then run reads the control. The mix
    // must land on the control exactly, as in the offline pipeline, rather than
    // ramp down from the previous control and stop an ulp away.
    #[test]
    fn first_control_after_reset_applies() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/model/dpdfnet2_48khz_hr-w8a16");
        let mut p = AudioProcessor::new(Bundle::open(dir).unwrap()).unwrap();
        p.set_attenuation_db(0.0);
        p.process(&[0.1; 2 * HOP], &mut [0.0; 2 * HOP]);
        p.reset();
        p.set_attenuation_db(48.0);
        assert_eq!(p.dry_mix.to_bits(), ops::atten_lim_from_db(48.0).to_bits());
    }

    // A NaN in the front's running mean can leave the output finite, since the gates'
    // clamps turn it into a finite gate, but would degrade every later hop.
    #[test]
    fn poisoned_model_state_restarts() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/model/dpdfnet2_48khz_hr-w8a16");
        let mut p = AudioProcessor::new(Bundle::open(dir).unwrap()).unwrap();
        let x: Vec<f32> = (0..4 * HOP)
            .map(|i| 0.1 * (i as f32 * 0.05).sin())
            .collect();
        let mut y = vec![0.0; x.len()];
        p.process(&x[..2 * HOP], &mut y[..2 * HOP]);
        p.model.recurrent_state().fill(f32::NAN);
        p.process(&x[2 * HOP..], &mut y[2 * HOP..]);
        assert!(
            p.model.state_is_finite(),
            "the model kept its poisoned state"
        );
        assert!(y.iter().all(|v| v.is_finite()));
    }
}
