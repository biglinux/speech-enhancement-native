//! VoxLock target-speaker extraction: given 3 s of a speaker's voice, keeps that
//! speaker from a 16 kHz mixture and removes everyone and everything else.
//!
//! [`Model::load`] reads the release checkpoint (`model.safetensors` of
//! `arbazsiddiqui/voxlock`) and quantizes its separator to int8 weights with 8-bit
//! or int16 activations by layer (see `docs/voxlock.md`). [`Model::enroll`] turns a
//! voice sample into a [`Voice`]; [`Separator`] runs the network a few frames at a
//! time, on a worker thread too that `placement` keeps off the caller's core, and
//! [`isolate`] a whole call. `presence` hears whether the enrolled speaker talks,
//! `math` is the separator's float math. The cdylib is also the LADSPA plugin, which
//! streams 48 kHz audio through it (`stream`); `voice_source` is where its instances
//! get their voice and keep one they learn.

#![expect(
    clippy::needless_range_loop,
    reason = "numeric kernels index by design"
)]

mod bundle;
pub mod diarize;
mod enroll;
mod ladspa;
mod math;
mod placement;
mod presence;
mod separator;
mod stream;
mod voice_source;

use ops::safetensors::Tensors;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use bundle::write_bundle;
pub use enroll::{EMBEDDING, MIN_EMBED, Voice};
pub use separator::{MAX_FRAMES, Separator};
pub use voice_source::read_voice;

pub const SAMPLE_RATE: usize = 16000;
/// The voice sample the network takes: 3 s.
pub const VOICE_LEN: usize = 3 * SAMPLE_RATE;
pub const N_FFT: usize = 512;
pub const HOP: usize = 128;
/// Centre padding of the STFT, reflected at both ends of a call.
const PAD: usize = N_FFT / 2;
/// The largest sample of a recording. Audio stored as full-scale 32-bit integers is
/// below it, and up to it no spectrum's power or sum of powers overflows `f32`, which
/// later layers would read as silence or another voice.
const MAX_SAMPLE: f32 = 1e10;
const N_FREQ: usize = N_FFT / 2 + 1;
const BAND_WIDTHS: [usize; BANDS] = [
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 16, 16, 16, 16, 16,
    64, 8,
];
const BANDS: usize = 32;
const BLOCKS: usize = 6;
const FEAT: usize = 128;
const HIDDEN: usize = 256;
const HEADS: usize = 2;
/// The network returns the speaker at about -2x the input level (it was
/// trained with a scale-invariant loss); this restores it.
const GAIN: f32 = -0.5;

pub(crate) struct Fft {
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
}

pub struct Model {
    sep: separator::Weights,
    enroll: EnrollWeights,
    fft: Fft,
    /// Periodic Hann window of the STFT and the inverse STFT.
    hann: Vec<f32>,
}

/// The voice enrollment's weights, about 21 MB the separator never reads.
enum EnrollWeights {
    /// Kept for [`Model::embed`], which runs them on every call.
    Resident(Box<enroll::Weights>),
    /// Read at each enrollment from the file the model loaded, which stays
    /// open: a model replaced on disk enrolls from the same file as its
    /// separator.
    OnDemand(Tensors),
}

impl Model {
    /// The separator and the voice enrollment.
    ///
    /// # Errors
    /// If the file cannot be read, a tensor's name, dtype or shape is not the model's,
    /// or the CPU lacks AVX2 and FMA.
    pub fn load(path: &Path) -> Result<Self, String> {
        Self::read(path, false)
    }

    /// As [`Model::load`], with the speaker embedding head for [`Model::embed`]:
    /// 15 MB more, which the separator does not use.
    ///
    /// # Errors
    /// As [`Model::load`].
    pub fn load_with_embeddings(path: &Path) -> Result<Self, String> {
        Self::read(path, true)
    }

    fn read(path: &Path, head: bool) -> Result<Self, String> {
        Self::from_tensors(Tensors::read(path)?, head)
    }

    /// Where every `Model` is built, so that one existing proves the CPU runs the
    /// separator's kernels.
    fn from_tensors(t: Tensors, head: bool) -> Result<Self, String> {
        cpu_support()?;
        let sep = separator::Weights::load(&t)?;
        // Loaded once either way, so a file that cannot enroll is refused here.
        let weights = enroll::Weights::load(&t, head)?;
        let enroll = if head {
            EnrollWeights::Resident(Box::new(weights))
        } else {
            drop(weights);
            plugin_deferred::release_freed();
            EnrollWeights::OnDemand(t)
        };
        let mut planner = RealFftPlanner::new();
        Ok(Self {
            sep,
            enroll,
            fft: Fft {
                forward: planner.plan_fft_forward(N_FFT),
                inverse: planner.plan_fft_inverse(N_FFT),
            },
            hann: (0..N_FFT)
                .map(|n| {
                    (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos())
                        as f32
                })
                .collect(),
        })
    }

    /// Enrolls a speaker from at least 3 s of their voice at 16 kHz; a longer
    /// sample gives its loudest 3 s within the first 30 s.
    ///
    /// # Errors
    /// If `sample` is shorter than 3 s, silent, or holds a sample that is not finite
    /// or beyond ±1e10, or the enrollment weights cannot be read again from the model
    /// file.
    pub fn enroll(&self, sample: &[f32]) -> Result<Voice, String> {
        if sample.len() < VOICE_LEN {
            return Err(format!(
                "the voice sample must be at least 3 s long, got {:.2} s",
                sample.len() as f32 / SAMPLE_RATE as f32
            ));
        }
        check_samples("the voice sample", sample)?;
        let sample = if sample.len() == VOICE_LEN {
            sample
        } else {
            &loud_sample(sample, 30)[..VOICE_LEN]
        };
        match &self.enroll {
            EnrollWeights::Resident(w) => Voice::enroll(w, &self.fft, &self.hann, sample),
            EnrollWeights::OnDemand(t) => {
                let w = enroll::Weights::load(t, false)?;
                let voice = Voice::enroll(&w, &self.fft, &self.hann, sample);
                drop(w);
                plugin_deferred::release_freed();
                voice
            }
        }
    }

    /// The speaker embedding of `audio`, 16 kHz mono of at least [`MIN_EMBED`]
    /// samples, unit length: two voices' cosine similarity is the dot product.
    /// Needs a model from [`Model::load_with_embeddings`].
    ///
    /// # Errors
    /// If the model has no embedding head, or `audio` is shorter than [`MIN_EMBED`] or
    /// holds a sample that is not finite or beyond ±1e10.
    pub fn embed(&self, audio: &[f32]) -> Result<[f32; EMBEDDING], String> {
        match &self.enroll {
            EnrollWeights::Resident(w) => enroll::embed(w, &self.fft, audio),
            EnrollWeights::OnDemand(_) => {
                Err("the model was loaded without the speaker embedding head".into())
            }
        }
    }
}

/// Refuses `audio`, named `what`, unless every sample is a number up to ±1e10.
///
/// # Errors
/// If a sample is not, with its index.
pub fn check_samples(what: &str, audio: &[f32]) -> Result<(), String> {
    match audio
        .iter()
        .position(|v| !v.is_finite() || v.abs() > MAX_SAMPLE)
    {
        Some(at) => Err(format!(
            "{what} holds {} at sample {at}, which is no audio",
            audio[at]
        )),
        None => Ok(()),
    }
}

/// The separator is compiled for AVX2 and FMA and has no other path.
fn cpu_support() -> Result<(), String> {
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        Ok(())
    } else {
        Err("VoxLock needs a CPU with AVX2 and FMA".into())
    }
}

/// The loudest 3 s of `audio` in its first `within` seconds, in 10 ms steps:
/// the voice sample VoxLock is benchmarked with (`within` = 15).
pub fn loud_sample(audio: &[f32], within: usize) -> &[f32] {
    let seg = &audio[..audio.len().min(within * SAMPLE_RATE)];
    let step = SAMPLE_RATE / 100;
    let n = seg.len() / step;
    let w = VOICE_LEN / step;
    if n <= w {
        return seg;
    }
    let energy: Vec<f64> = seg[..n * step]
        .chunks_exact(step)
        .map(|c| f64::from(c.iter().map(|v| v * v).sum::<f32>() / step as f32))
        .collect();
    let mut best = (f64::NEG_INFINITY, 0);
    for s in 0..=n - w {
        let sum: f64 = energy[s..s + w].iter().sum();
        if sum > best.0 {
            best = (sum, s);
        }
    }
    &seg[best.1 * step..best.1 * step + VOICE_LEN]
}

/// All of `reader`, or `None` once it gives more than `limit` bytes: it is read
/// one byte past the limit and no further.
pub(crate) fn read_within(reader: impl Read, limit: u64) -> std::io::Result<Option<Vec<u8>>> {
    let mut bytes = Vec::new();
    reader
        .take(limit.saturating_add(1))
        .read_to_end(&mut bytes)?;
    Ok((bytes.len() as u64 <= limit).then_some(bytes))
}

/// 16 kHz audio from `reader`, raw f32 little-endian samples up to its end, of
/// which it reads no more than `limit` samples and a byte.
///
/// # Errors
/// A failed read; more than `limit` samples; an end inside a sample. Each has a
/// message of its own.
pub fn read_f32le(reader: impl Read, limit: usize) -> Result<Vec<f32>, String> {
    let read = read_within(reader, (limit as u64).saturating_mul(4)).map_err(|e| e.to_string())?;
    let Some(bytes) = read else {
        return Err(format!(
            "longer than {} s ({limit} samples)",
            limit as f64 / SAMPLE_RATE as f64
        ));
    };
    let (samples, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err("not whole f32 samples".into());
    }
    Ok(samples.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// `x` with [`PAD`] samples reflected at both ends; needs more than `PAD` samples.
fn reflect_pad(x: &[f32]) -> Vec<f32> {
    let n = x.len();
    let mut out = Vec::with_capacity(n + 2 * PAD);
    out.extend((1..=PAD).rev().map(|i| x[i]));
    out.extend_from_slice(x);
    out.extend((n - 1 - PAD..n - 1).rev().map(|i| x[i]));
    out
}

/// The model file the plugin runs, and the commands unless told another:
/// `$VOXLOCK_NATIVE_MODEL`, else the installed one.
#[must_use]
pub fn default_model() -> PathBuf {
    ladspa::model_path(std::env::var_os("VOXLOCK_NATIVE_MODEL"))
}

/// Threads a whole recording takes by default: one per core of the fastest kind,
/// at most 8, the most measured.
pub fn default_threads() -> usize {
    match ops::cpus::by_speed().1 {
        0 => std::thread::available_parallelism().map_or(1, usize::from),
        n => n,
    }
    .clamp(1, 8)
}

/// The whole call in, the speaker out, same length, on `threads` threads.
///
/// # Errors
/// If the call is not longer than the padding, or holds a sample that is not finite
/// or beyond ±1e10.
pub fn isolate(
    model: &Model,
    voice: &Voice,
    audio: &[f32],
    threads: usize,
) -> Result<Vec<f32>, String> {
    if audio.len() <= PAD {
        return Err(format!("the call must be longer than {PAD} samples"));
    }
    check_samples("the call", audio)?;
    let x = reflect_pad(audio);
    let frames = 1 + (x.len() - N_FFT) / HOP;
    let mut sum = vec![0.0f32; x.len()];
    let mut env = vec![0.0f32; x.len()];
    let mut sep = Separator::with_threads(model, threads);
    let mut out = vec![0.0; sep.capacity() * N_FFT];
    let mut f = 0;
    while f < frames {
        let k = (frames - f).min(sep.capacity());
        let at = f * HOP;
        sep.frames(
            model,
            voice,
            &x[at..at + (k - 1) * HOP + N_FFT],
            &mut out[..k * N_FFT],
        );
        for (t, frame) in out[..k * N_FFT].as_chunks::<N_FFT>().0.iter().enumerate() {
            let at = at + t * HOP;
            for n in 0..N_FFT {
                sum[at + n] += frame[n];
                env[at + n] += model.hann[n] * model.hann[n];
            }
        }
        f += k;
    }
    Ok((PAD..PAD + audio.len())
        .map(|i| sum[i] / if env[i] > 1e-11 { env[i] } else { 1.0 } * GAIN)
        .collect())
}

#[cfg(test)]
#[path = "../../testdata/heap_calls.rs"]
mod heap_calls;

#[cfg(test)]
mod tests {
    use super::*;

    /// A model of deterministic weights the shape of the release checkpoint's.
    pub fn synthetic_model() -> Model {
        Model::from_tensors(Tensors::synthetic(), false).unwrap()
    }

    /// As [`synthetic_model`], with the embedding head.
    pub fn synthetic_embedder() -> Model {
        Model::from_tensors(Tensors::synthetic(), true).unwrap()
    }

    /// Whether the calling test must return at once, this CPU being unable to run
    /// the engine: it says so on stderr, past the harness's capture.
    pub fn skipped() -> bool {
        use std::io::Write;
        let Err(why) = cpu_support() else {
            return false;
        };
        let test = std::thread::current();
        let name = test.name().unwrap_or("a test");
        let _ = writeln!(std::io::stderr(), "skipped {name}: {why}");
        true
    }

    /// A new directory for test `name`'s files, private and created here, so
    /// nothing else can have planted it.
    pub fn private_dir(name: &str) -> std::path::PathBuf {
        use std::os::unix::fs::DirBuilderExt;
        let dir = std::env::temp_dir().join(format!("voxlock-{name}-{}", std::process::id()));
        std::fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        dir
    }

    /// A voiced tone with a slow envelope over a little noise.
    pub fn synthetic_speech(len: usize) -> Vec<f32> {
        let mut seed = 0x1234_5679_u32;
        (0..len)
            .map(|n| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let t = n as f32 / SAMPLE_RATE as f32;
                let tau = std::f32::consts::TAU;
                let voiced = (tau * 150.0 * t).sin() + 0.5 * (tau * 450.0 * t).sin();
                0.2 * voiced * (0.6 + 0.4 * (tau * 3.0 * t).sin())
                    + 0.01 * ((seed >> 8) as f32 / 16_777_216.0 - 0.5)
            })
            .collect()
    }

    /// The test recording: 3 s of someone talking without a pause, at 48 kHz.
    pub fn recorded_speech() -> Vec<f32> {
        let pcm = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../testdata/continuous-speech.pcm"
        ));
        let samples = pcm.as_chunks::<2>().0.iter();
        samples
            .map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0)
            .collect()
    }

    // `isolate` gives the inverse of the centered STFT: each frame of the call
    // behind its reflected edges, overlap-added and divided by the windows' sum,
    // whatever the batches and the threads the frames ran in.
    #[test]
    fn isolate_overlap_adds_every_frame() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(VOICE_LEN)).unwrap();
        for len in [PAD + 1, 5000] {
            let audio = synthetic_speech(len);
            let mut padded: Vec<f32> = (1..=PAD).rev().map(|i| audio[i]).collect();
            padded.extend_from_slice(&audio);
            padded.extend((len - 1 - PAD..len - 1).rev().map(|i| audio[i]));
            let mut sep = Separator::new(&model);
            let (mut sum, mut env) = (vec![0.0f32; padded.len()], vec![0.0f32; padded.len()]);
            let mut frame = vec![0.0; N_FFT];
            for at in (0..=padded.len() - N_FFT).step_by(HOP) {
                sep.frames(&model, &voice, &padded[at..at + N_FFT], &mut frame);
                for n in 0..N_FFT {
                    sum[at + n] += frame[n];
                    env[at + n] += model.hann[n] * model.hann[n];
                }
            }
            let want: Vec<f32> = (PAD..PAD + len).map(|i| sum[i] / env[i] * GAIN).collect();
            for threads in [1, 3] {
                let got = isolate(&model, &voice, &audio, threads).unwrap();
                assert_eq!(got, want, "{len} samples on {threads} threads");
            }
        }
    }

    #[test]
    fn isolate_refuses_unusable_calls() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(VOICE_LEN)).unwrap();
        let mut call = synthetic_speech(1000);
        assert!(isolate(&model, &voice, &call[..PAD], 1).is_err());
        for sample in [f32::NAN, f32::NEG_INFINITY, -1.1 * MAX_SAMPLE] {
            call[500] = sample;
            assert!(isolate(&model, &voice, &call, 1).is_err(), "{sample}");
        }
    }

    // An embedding has unit length, down to the two frames a deviation needs, and
    // ignores the level: the filterbank removes each band's mean over the audio.
    #[test]
    fn embedding_is_unit_at_any_level() {
        if skipped() {
            return;
        }
        let model = synthetic_embedder();
        let speech = synthetic_speech(SAMPLE_RATE);
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let whole = model.embed(&speech).unwrap();
        let shortest = model.embed(&speech[..MIN_EMBED]).unwrap();
        for e in [&whole, &shortest] {
            assert!((dot(e, e) - 1.0).abs() < 1e-5, "{}", dot(e, e));
        }
        let quiet: Vec<f32> = speech.iter().map(|v| v * 0.25).collect();
        let same = dot(&whole, &model.embed(&quiet).unwrap());
        assert!(same > 0.999, "{same}");
    }

    #[test]
    fn embed_refuses_what_it_cannot_embed() {
        if skipped() {
            return;
        }
        let model = synthetic_embedder();
        let mut speech = synthetic_speech(SAMPLE_RATE);
        assert!(synthetic_model().embed(&speech).is_err(), "no head");
        assert!(model.embed(&speech[..MIN_EMBED - 1]).is_err(), "too short");
        for sample in [f32::NAN, 1.1 * MAX_SAMPLE] {
            speech[100] = sample;
            assert!(model.embed(&speech).is_err(), "{sample}");
        }
    }

    // A model is built exactly where the CPU can run it, whichever CPU this is.
    #[test]
    fn model_needs_its_cpu() {
        let built = Model::from_tensors(Tensors::synthetic(), false);
        assert_eq!(built.is_ok(), cpu_support().is_ok());
    }

    #[test]
    fn enroll_refuses_unusable_samples() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let speech = synthetic_speech(VOICE_LEN);
        assert!(model.enroll(&speech).is_ok());
        let holding = |at: usize, v: f32| {
            let mut sample = speech.clone();
            sample[at] = v;
            sample
        };
        // The loudest a recording may be still gives a usable print.
        let square: Vec<f32> = (0..VOICE_LEN)
            .map(|i| {
                if i / 40 % 2 == 0 {
                    MAX_SAMPLE
                } else {
                    -MAX_SAMPLE
                }
            })
            .collect();
        let loudest = model.enroll(&square).unwrap();
        let output = isolate(&model, &loudest, &square[..5000], 1).unwrap();
        assert!(ops::all_finite(&output));
        for (what, sample) in [
            ("too short", speech[..VOICE_LEN - 1].to_vec()),
            ("silent", vec![0.0; VOICE_LEN]),
            ("almost silent", speech.iter().map(|v| v * 1e-22).collect()),
            ("NaN", holding(1000, f32::NAN)),
            ("infinite", holding(1000, f32::INFINITY)),
            ("too large", holding(VOICE_LEN - 1, 1.1 * MAX_SAMPLE)),
            (
                "NaN outside the loudest 3 s",
                [&speech[..], &[0.0; 1000], &[f32::NAN]].concat(),
            ),
        ] {
            assert!(model.enroll(&sample).is_err(), "{what}");
        }
    }

    #[test]
    fn bounded_read_stops_past_limit() {
        let mut source: &[u8] = &[7; 100];
        assert_eq!(read_within(&mut source, 10).unwrap(), None);
        assert_eq!(source.len(), 89);
        assert_eq!(read_within(&[7u8; 10][..], 10).unwrap(), Some(vec![7; 10]));
    }

    #[test]
    fn f32le_refusals_name_their_cause() {
        let bytes: Vec<u8> = [1.5f32, -2.0, 0.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(read_f32le(&bytes[..], 3).unwrap(), [1.5, -2.0, 0.25]);
        assert_eq!(read_f32le(&bytes[..0], 3).unwrap(), [0.0f32; 0]);
        let long = read_f32le(&bytes[..], 2).unwrap_err();
        let cut = read_f32le(&bytes[..7], 3).unwrap_err();
        assert!(long.contains("longer") && !long.contains("whole"), "{long}");
        assert!(cut.contains("whole") && !cut.contains("longer"), "{cut}");
    }
}
