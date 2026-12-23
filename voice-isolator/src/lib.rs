//! Inworld Voice Isolator v1, realtime: keeps the voice of a 48 kHz mono
//! stream and removes everything around it, with 20 ms of look-ahead by
//! default.
//!
//! [`Model::load`] reads the release checkpoint (`denoiser_realtime.safetensors`
//! of `inworld/voice-isolator`) and quantizes it to int8 rows (see
//! `docs/voice-isolator.md`); [`Stream`] runs it over audio in pieces of any
//! size, as the reference's streaming session does.

mod attention;
#[cfg(test)]
#[path = "../../testdata/heap_calls.rs"]
mod heap_calls;
mod ladspa;
mod lanes;
mod network;
#[cfg(test)]
#[path = "../../testdata/plugin_faults.rs"]
mod plugin_faults;
mod stream;
mod vulkan;
mod weights;

use ops::safetensors::Tensors;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use stream::{MAX_FRAMES, Stream};

pub const SAMPLE_RATE: usize = 48_000;
pub const N_FFT: usize = 2048;
pub const HOP: usize = 480;
const BINS: usize = N_FFT / 2 + 1;
const BANDS: usize = 46;
/// The widest band, in bins.
const MAX_BAND: usize = 85;
const WIDTH: usize = 512;
const HEADS: usize = 8;
const HEAD_DIM: usize = WIDTH / HEADS;
const FFN: usize = 4 * WIDTH;
/// Frames each time-attention query sees: itself and those before it.
const WINDOW: usize = 1200;
const INNER: usize = 2 * WIDTH;
const STATES: usize = 16;
const DT_RANK: usize = WIDTH / 16;
const CONV: usize = 4;
/// The trained look-aheads, in frames; the checkpoint embeds each by its index.
pub const LOOKAHEADS: [usize; 3] = [0, 2, 4];
/// How far the decoder's residual may move a bin, relative to its magnitude.
const CORRECTION_BOUND: f32 = 0.5;

/// The architecture the engine implements, as the checkpoint's `config`
/// metadata states it.
const CONFIG: &[(&str, &str)] = &[
    ("attention_window_frames", "1200"),
    (
        "band_plan",
        "[[100,1000],[250,4000],[500,8000],[1000,16000],[2000,24000]]",
    ),
    (
        "block_types",
        r#"["transformer","mamba","transformer","mamba","transformer","mamba","transformer"]"#,
    ),
    ("causal", "true"),
    ("correction_bound", "0.5"),
    ("dual_mode", "false"),
    ("exclusive_axes", r#""time""#),
    ("exclusive_self_attention", "true"),
    ("hop_length", "480"),
    ("lookahead_frames_choices", "[0,2,4]"),
    ("mamba_conv", "4"),
    ("mamba_expand", "2"),
    ("mamba_state", "16"),
    ("mode_film", "false"),
    ("n_fft", "2048"),
    ("num_heads", "8"),
    ("sample_rate", "48000"),
    ("width", "512"),
];

/// Bin ranges `[start, end)` of the bands, as the reference cuts the spectrum:
/// each plan step's width up to its limit, both rounded to bins half to even.
fn band_edges() -> Vec<(usize, usize)> {
    const PLAN: [(f64, f64); 5] = [
        (100.0, 1000.0),
        (250.0, 4000.0),
        (500.0, 8000.0),
        (1000.0, 16000.0),
        (2000.0, 24000.0),
    ];
    let hz_per_bin = SAMPLE_RATE as f64 / N_FFT as f64;
    let mut edges = Vec::with_capacity(BANDS);
    let mut start = 0;
    for (width, upto) in PLAN {
        let width = ((width / hz_per_bin).round_ties_even() as usize).max(1);
        let upto = ((upto / hz_per_bin).round_ties_even() as usize).min(BINS);
        while start < upto {
            let end = (start + width).min(upto);
            edges.push((start, end));
            start = end;
        }
    }
    if start < BINS {
        edges.push((start, BINS));
    }
    edges
}

/// Refuses a checkpoint whose architecture is not the one the engine runs.
fn check_config(t: &Tensors) -> Result<(), String> {
    let text = t
        .metadata("config")
        .ok_or("the checkpoint has no config metadata")?;
    let config: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("the checkpoint's config: {e}"))?;
    for &(key, want) in CONFIG {
        let want: serde_json::Value = serde_json::from_str(want).expect("a JSON literal");
        if config.get(key) != Some(&want) {
            return Err(format!(
                "this engine runs voice-isolator-v1-realtime: {key} is {}, not {want}",
                config
                    .get(key)
                    .map_or_else(|| "missing".to_owned(), ToString::to_string)
            ));
        }
    }
    Ok(())
}

/// The network's weights, as int8 rows where a product reads them.
pub struct Model {
    weights: weights::Weights,
    /// The backbone and the decoders on a GPU, for the streams to run there.
    gpu: Option<Arc<vulkan::Backbone>>,
}

impl Model {
    /// Reads a voice-isolator-v1-realtime checkpoint, or a bundle of it.
    ///
    /// # Errors
    /// If the CPU lacks AVX2 or FMA, the file cannot be read, its config is not
    /// the realtime model's, or a tensor is missing or has another shape.
    pub fn load(path: &Path) -> Result<Self, String> {
        let t = open(path)?;
        Ok(Self {
            weights: weights::Weights::load(&t, true)?,
            gpu: None,
        })
    }

    /// [`Model::load`] onto a GPU, where its streams run.
    ///
    /// # Errors
    /// As [`Model::load`], and if the CPU lacks F16C, there is no GPU with what the
    /// network needs, Vulkan 1.3 and 16-bit floats among it, or its memory is short.
    pub fn load_vulkan(path: &Path) -> Result<Self, String> {
        Self::on_gpu(&open(path)?)
    }

    fn on_gpu(t: &Tensors) -> Result<Self, String> {
        let weights = weights::Weights::load(t, false)?;
        let gpu = Some(Arc::new(vulkan::Backbone::load(t, &weights)?));
        Ok(Self { weights, gpu })
    }
}

/// The name of the GPU [`Model::load_vulkan`] would run on, without loading a
/// model.
///
/// # Errors
/// If the CPU lacks AVX2, FMA or F16C, or there is no GPU with what the network
/// needs.
pub fn vulkan_device() -> Result<String, String> {
    check_cpu()?;
    vulkan::device_name()
}

/// The model file the plugin runs, and the commands unless told another:
/// `$VOICE_ISOLATOR_NATIVE_MODEL`, else the installed one.
#[must_use]
pub fn default_model() -> PathBuf {
    std::env::var_os("VOICE_ISOLATOR_NATIVE_MODEL").map_or_else(
        || "/usr/share/voice-isolator-native/model.safetensors".into(),
        PathBuf::from,
    )
}

fn check_cpu() -> Result<(), String> {
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        Ok(())
    } else {
        Err("the voice isolator needs a CPU with AVX2 and FMA".into())
    }
}

/// The tensors of a model file this CPU and engine can run.
fn open(path: &Path) -> Result<Tensors, String> {
    check_cpu()?;
    let t = Tensors::read(path)?;
    check_config(&t)?;
    Ok(t)
}

/// Writes the engine's model file from the release checkpoint, replacing
/// `out`: its matrices as the int8 rows the engine makes of them, so either
/// file gives the same output, and the rest as it is.
///
/// # Errors
/// If the checkpoint cannot be read or is not one the engine loads, or writing
/// `out` fails.
pub fn write_bundle(checkpoint: &Path, out: &Path) -> Result<(), String> {
    let t = Tensors::read(checkpoint)?;
    check_config(&t)
        .and_then(|()| weights::Weights::load(&t, true))
        .map_err(|e| format!("{}: {e}", checkpoint.display()))?;
    ops::safetensors::write_bundle(checkpoint, out, weights::stored)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model of deterministic weights the shape of the release checkpoint's.
    pub fn synthetic_model() -> Model {
        Model {
            weights: weights::Weights::load(&Tensors::synthetic(), true).unwrap(),
            gpu: None,
        }
    }

    /// Whether the calling test must return at once, this CPU lacking AVX2 or
    /// FMA: it says so on stderr, past the harness's capture.
    pub fn skipped() -> bool {
        use std::io::Write;
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return false;
        }
        let test = std::thread::current();
        let name = test.name().unwrap_or("a test");
        let _ = writeln!(std::io::stderr(), "skipped {name}: no AVX2 and FMA");
        true
    }

    /// The test recording, 3 s at 48 kHz, over steady noise.
    pub fn noisy_speech() -> Vec<f32> {
        let pcm = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../testdata/continuous-speech.pcm"
        ));
        let mut state: u32 = 7;
        pcm.as_chunks::<2>()
            .0
            .iter()
            .map(|&b| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = ((f64::from(state >> 8) / 16_777_216.0 - 0.5) * 0.02) as f32;
                f32::from(i16::from_le_bytes(b)) / 32768.0 + noise
            })
            .collect()
    }

    /// `input` through a new stream in pushes of `push` samples, then flushed.
    fn stream(
        model: &Model,
        input: &[f32],
        push: usize,
        frames: usize,
        threads: usize,
    ) -> Vec<f32> {
        let mut s = Stream::new(model, 1, frames, threads).unwrap();
        let mut out = Vec::new();
        for piece in input.chunks(push) {
            s.push(model, piece, &mut out);
        }
        s.flush(model, &mut out);
        out
    }

    /// The reference's `band_edges` for the released plan, its widths in bins.
    #[test]
    fn band_edges_match_reference() {
        let widths: Vec<usize> = band_edges().iter().map(|(a, b)| b - a).collect();
        let want = [
            4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 7, 21, 21,
            21, 21, 21, 21, 21, 21, 2, 43, 43, 43, 43, 43, 43, 43, 41, 85, 85, 85, 85, 1, 1,
        ];
        assert_eq!(widths, want);
        assert_eq!(widths.iter().max(), Some(&MAX_BAND));
    }

    // Every token's arithmetic is the same however the frames are batched, the
    // tokens split among threads and the input pushed: the integer sums are
    // exact and nothing sums across tokens in another order.
    #[test]
    fn output_ignores_pushes_batches_and_threads() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let input = &noisy_speech()[..48_000];
        let reference = stream(&model, input, 4800, 8, 1);
        assert_eq!(reference.len(), input.len());
        assert!(reference.iter().all(|v| v.is_finite()));
        for (push, frames, threads) in [(333, 1, 3), (960, 3, 2), (48_000, 8, 4)] {
            let out = stream(&model, input, push, frames, threads);
            assert!(
                out.iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "push {push}, {frames} frames a call, {threads} threads"
            );
        }
    }

    // The correction is a mask and a residual bounded by each bin's magnitude,
    // so silence stays silent whatever the weights.
    #[test]
    fn silence_stays_silent() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let out = stream(&model, &vec![0.0; 9600], 960, 8, 2);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    // Before the first pause and through speech, pausing changes no sample;
    // after it, what is left of the noise is what the attenuation keeps.
    #[test]
    fn pauses_mute_noise_after_speech() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let speech = noisy_speech();
        let mut state: u32 = 7;
        let noise: Vec<f32> = (0..7 * 48_000)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((f64::from(state >> 8) / 16_777_216.0 - 0.5) * 0.02) as f32
            })
            .collect();
        let input = [&speech[..], &noise].concat();
        let run = |pauses: bool, attenuation: f32| {
            let mut s = Stream::new(&model, 1, 8, 4).unwrap();
            s.set_pauses(pauses);
            s.set_attenuation_db(attenuation);
            let mut out = Vec::new();
            for piece in input.chunks(1920) {
                s.push(&model, piece, &mut out);
            }
            out
        };
        let always = run(false, 100.0);
        let paused = run(true, 100.0);
        assert_eq!(always[..speech.len()], paused[..speech.len()]);
        let last = paused.len() - 48_000;
        assert!(always[last..].iter().any(|v| v.abs() > 1e-3));
        assert!(paused[last..].iter().all(|v| v.abs() < 1e-5));
        let partly = run(true, 20.0);
        for (&y, &x) in partly[last..].iter().zip(&input[last..]) {
            assert!((y - 0.1 * x).abs() < 1e-5, "{y} of {x}");
        }
    }

    #[test]
    #[should_panic(expected = "(1..=MAX_FRAMES).contains(&capacity)")]
    fn more_frames_than_a_call_takes_refused() {
        if skipped() {
            panic!("(1..=MAX_FRAMES).contains(&capacity)");
        }
        let _ = Stream::new(&synthetic_model(), 1, MAX_FRAMES + 1, 1);
    }

    // A reset stream gives what a new one does.
    #[test]
    fn reset_starts_over() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let input = &noisy_speech()[..24_000];
        let mut s = Stream::new(&model, 2, 4, 2).unwrap();
        let mut first = Vec::new();
        s.push(&model, input, &mut first);
        s.reset(1);
        let mut again = Vec::new();
        s.push(&model, input, &mut again);
        s.flush(&model, &mut again);
        assert_eq!(again, stream(&model, input, input.len(), 4, 2));
    }

    /// The synthetic model on this machine's GPU; without one, `None`, and the
    /// reason on stderr, past the harness's capture.
    pub fn synthetic_gpu_model() -> Option<Model> {
        use std::io::Write;
        if skipped() {
            return None;
        }
        Model::on_gpu(&Tensors::synthetic())
            .inspect_err(|e| {
                let _ = writeln!(std::io::stderr(), "skipped a GPU test: {e}");
            })
            .ok()
    }

    // The CPU engine is the oracle, for calls of any number of frames, and past
    // the attention window's length, where the past wraps, on a GPU that sees as
    // far back.
    #[test]
    fn gpu_agrees_with_cpu() {
        let Some(gpu) = synthetic_gpu_model() else {
            return;
        };
        let cpu = synthetic_model();
        let mut input = noisy_speech().repeat(5);
        let window = gpu.gpu.as_ref().unwrap().window;
        let frames = if window < WINDOW {
            window
        } else {
            WINDOW + 8 * MAX_FRAMES
        };
        input.truncate(frames * HOP);
        let want = stream(&cpu, &input, 48_000, 8, 4);
        // What the network took from the input, against what it should have.
        let agreement = |out: &[f32], from: usize, to: usize| {
            let (mut signal, mut error) = (0f32, 0f32);
            for k in from..to {
                signal += (want[k] - input[k]).powi(2);
                error += (out[k] - want[k]).powi(2);
            }
            10.0 * (signal / error).log10()
        };
        // The last second's past is the longest.
        let whole = input.len();
        for (push, frames, from, to) in [
            (48_000, 8, whole - 48_000, whole),
            (960, 3, 0, 48_000),
            (333, 1, 0, 48_000),
        ] {
            let out = stream(&gpu, &input[..to], push, frames, 1);
            let db = agreement(&out, from, to - 4 * N_FFT);
            assert!(db > 50.0, "{frames} frames a call: {db} dB");
        }
    }

    #[test]
    fn gpu_reset_starts_over() {
        let Some(model) = synthetic_gpu_model() else {
            return;
        };
        let input = &noisy_speech()[..24_000];
        let mut s = Stream::new(&model, 2, 4, 1).unwrap();
        let mut first = Vec::new();
        s.push(&model, input, &mut first);
        s.reset(1);
        let mut again = Vec::new();
        s.push(&model, input, &mut again);
        assert!(!s.failed());
        s.flush(&model, &mut again);
        assert_eq!(again, stream(&model, input, input.len(), 4, 1));
    }

    // One failed call is enough: the GPU is not asked again, and the frames of the
    // failed call and all later ones pass as they came, until a reset.
    #[test]
    fn lost_gpu_passes_the_input_until_reset() {
        let Some(model) = synthetic_gpu_model() else {
            return;
        };
        let input = &noisy_speech()[..48_000];
        let mut s = Stream::new(&model, 1, 4, 1).unwrap();
        let mut out = Vec::new();
        s.push(&model, &input[..24_000], &mut out);
        s.lose_gpu();
        // Four frames a call: one alone would hardly reach past the last good ones.
        for piece in input[24_000..].chunks(4 * HOP) {
            s.push(&model, piece, &mut out);
        }
        assert!(s.failed());
        // No frame computed before the loss reaches this far.
        for k in 24_000..out.len() {
            assert!((out[k] - input[k]).abs() < 1e-5, "sample {k}");
        }
        s.reset(1);
        assert!(!s.failed());
        let mut again = Vec::new();
        s.push(&model, input, &mut again);
        s.flush(&model, &mut again);
        assert_eq!(again, stream(&model, input, input.len(), 4, 1));
    }

    /// A safetensors file of f32 tensors in a new private directory.
    fn checkpoint(name: &str, config: &str, tensors: &[(&str, &[usize], &[f32])]) -> PathBuf {
        use std::os::unix::fs::DirBuilderExt;
        let mut header = serde_json::json!({"__metadata__": {"config": config}});
        let mut data = Vec::new();
        for (tensor, shape, values) in tensors {
            let start = data.len();
            data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            header[tensor] = serde_json::json!({
                "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()],
            });
        }
        let header = header.to_string();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&data);
        let dir = std::env::temp_dir().join(format!("isolator-{name}-{}", std::process::id()));
        std::fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let path = dir.join("model.safetensors");
        std::fs::write(&path, file).unwrap();
        path
    }

    #[test]
    fn other_architecture_refused() {
        let config = |changed: &str| {
            let keys = CONFIG.iter().map(|&(key, want)| {
                let value = if key == changed { "\"other\"" } else { want };
                format!("\"{key}\":{value}")
            });
            format!("{{{}}}", keys.collect::<Vec<_>>().join(","))
        };
        let check = |changed: &str| {
            let path = checkpoint("config", &config(changed), &[]);
            let checked = check_config(&Tensors::read(&path).unwrap());
            std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
            checked
        };
        assert_eq!(check(""), Ok(()));
        for (key, _) in CONFIG {
            assert!(check(key).is_err_and(|e| e.contains(key)), "{key}");
        }
    }

    // Each matrix is stored as its layer reads it: the backbone's rotated, the band
    // layers' not, and what no product reads in f32.
    #[test]
    fn bundle_stores_the_engines_rows() {
        let row = [0.5f32, -1.0, 0.25, 2.0, 0.0, -0.75, 1.5, 3.0];
        let shape: &[usize] = &[1, 8];
        let kept = [
            "blocks.1.time_mamba.forward_blocks.dt_proj.weight",
            "denoise_decoder.condition.weight",
            "lookahead_embedding.weight",
        ];
        let rotated = [
            "blocks.0.band_transformer.self_attn.in_proj_weight",
            "blocks.0.time_transformer.attn.qkv.weight",
            "blocks.1.freq_mamba.output_proj.weight",
        ];
        let plain = ["denoise_decoder.heads.0.1.weight", "encoders.0.1.weight"];
        let all = kept.iter().chain(&rotated).chain(&plain);
        let tensors: Vec<_> = all.map(|&name| (name, shape, &row[..])).collect();
        let path = checkpoint("bundle", "{}", &tensors);
        let out = path.with_file_name("bundle.safetensors");
        let refused = write_bundle(&path, &out).is_err() && !out.exists();
        let written = ops::safetensors::write_bundle(&path, &out, weights::stored);
        let t = Tensors::read(&out);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        assert!(refused, "not a checkpoint of the engine's");
        written.unwrap();
        let t = t.unwrap();
        for name in kept {
            assert_eq!(t.get(name, shape).as_deref(), Ok(&row[..]), "{name}");
        }
        for name in rotated {
            assert!(t.int8_rotated(name, shape).is_ok(), "{name}");
            assert!(t.get(name, shape).is_err(), "{name} in f32");
        }
        for name in plain {
            assert!(t.int8(name, shape).is_ok(), "{name}");
            assert!(t.get(name, shape).is_err(), "{name} in f32");
        }
    }
}
