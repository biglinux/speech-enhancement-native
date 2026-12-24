//! The behavior of the DeepFilterNet3 plugin through its LADSPA descriptor as a
//! host drives it, and of its bare engine. The plugin crate's
//! `tests/conformance.rs` includes this module next to its `Net`, `DESCRIPTOR` and
//! `ENGINE_DELAY`.
use std::ffi::CStr;
use std::os::raw::c_ulong;

use super::{DESCRIPTOR, ENGINE_DELAY, Net};
#[path = "../../../../testdata/heap_calls.rs"]
mod heap_calls;
use dfn3_plugin::{Denoiser, HOP, SILENCE_SKIP_MAX};
use heap_calls::heap_calls;
use plugin_guard::ladspa::{Descriptor, Handle};
use silero_vad::VoiceGate;

const ATTEN: c_ulong = 2;
const MIN_DB: c_ulong = 3;
const MAX_DB_ERB: c_ulong = 4;
const MAX_DB_DF: c_ulong = 5;
const DEPTH: c_ulong = 6;
const POST_FILTER: c_ulong = 7;
const STARTUP_MS: c_ulong = 8;
/// The first of the silence-floor ports, which end at the voice gate's.
const ANCHORS: c_ulong = 9;
const VOICE_GATE: c_ulong = 19;
const LATENCY: c_ulong = 20;
const VOICE_DETECTOR: c_ulong = 21;
const VOICE_SENSITIVITY: c_ulong = 22;
const GATE_ON: (c_ulong, f32) = (VOICE_GATE, 40.0);
const GATE_OFF: (c_ulong, f32) = (VOICE_GATE, 0.0);
const NO_STARTUP_MUTE: (c_ulong, f32) = (STARTUP_MS, 0.0);

/// The bare engine over `input` in hops, with `set` applied to its default settings.
fn engine(input: &[f32], set: impl Fn(&mut Denoiser<Net>)) -> Vec<f32> {
    let mut e = Denoiser::<Net>::new();
    set(&mut e);
    let mut out = vec![0.0; input.len() / HOP * HOP];
    for (x, y) in input
        .as_chunks::<HOP>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<HOP>().0)
    {
        e.process(x, y);
    }
    out
}

fn pcm(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&v| f32::from(i16::from_le_bytes(v)) / 32768.0)
        .collect()
}

/// Three seconds of synthetic speech (`testdata/README.md`).
fn speech() -> Vec<f32> {
    pcm(include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/continuous-speech.pcm"
    )))
}

fn lcg_noise(count: usize, level: f32) -> Vec<f32> {
    let mut state: u32 = 7;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((f64::from(state >> 8) / 16_777_216.0 - 0.5) as f32) * level
        })
        .collect()
}

/// Two seconds of steady noise, then speech over the same noise, then noise: the
/// voice gate opens and closes on it.
fn noisy_speech() -> Vec<f32> {
    let speech = speech();
    let mut input = lcg_noise(48_000 * 3 + speech.len(), 0.02);
    for (i, s) in speech.iter().enumerate() {
        input[48_000 * 2 + i] += s;
    }
    input
}

/// A running plugin instance with the given controls connected.
struct Run {
    d: &'static Descriptor,
    h: Handle,
    // Boxed so the host-side storage stays put while connected.
    controls: Box<[f32]>,
}

impl Run {
    fn new(controls: &[(c_ulong, f32)]) -> Self {
        let d = &DESCRIPTOR;
        // SAFETY: instantiate() takes no pointer it reads.
        let h = unsafe { (d.instantiate.expect("the descriptor has instantiate"))(d, 48000) };
        assert!(!h.is_null());
        let mut values: Box<[f32]> = controls.iter().map(|&(_, v)| v).collect();
        for (k, &(port, _)) in controls.iter().enumerate() {
            // SAFETY: `h` is live, and the boxed controls stay put while it is.
            unsafe {
                (d.connect_port.expect("the descriptor has connect_port"))(
                    h,
                    port,
                    values[k..].as_mut_ptr(),
                )
            };
        }
        Self {
            d,
            h,
            controls: values,
        }
    }

    fn activate(&self) {
        // SAFETY: `h` is live until drop.
        unsafe { (self.d.activate.expect("the descriptor has activate"))(self.h) };
    }

    /// Runs `input` in blocks of `block` through separate input and output buffers,
    /// or through one buffer when `in_place`.
    fn process(&self, input: &[f32], block: usize, in_place: bool) -> Vec<f32> {
        let (connect, run) = (
            self.d
                .connect_port
                .expect("the descriptor has connect_port"),
            self.d.run.expect("the descriptor has run"),
        );
        let mut inbuf = vec![0.0f32; block];
        let mut outbuf = vec![0.0f32; block];
        let out_ptr = if in_place {
            inbuf.as_mut_ptr()
        } else {
            outbuf.as_mut_ptr()
        };
        // SAFETY: `h` is live; both buffers hold `block` samples and outlive the runs.
        unsafe {
            connect(self.h, 0, inbuf.as_mut_ptr());
            connect(self.h, 1, out_ptr);
        }
        let mut out = Vec::with_capacity(input.len());
        for piece in input.chunks(block) {
            inbuf[..piece.len()].copy_from_slice(piece);
            // SAFETY: as above, and `piece` is at most `block` long.
            unsafe { run(self.h, piece.len() as c_ulong) };
            let result = if in_place { &inbuf } else { &outbuf };
            out.extend_from_slice(&result[..piece.len()]);
        }
        out
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        // SAFETY: `h` came from instantiate() and is reclaimed once, here.
        unsafe { (self.d.cleanup.expect("the descriptor has cleanup"))(self.h) };
    }
}

/// Instantiates, activates and runs `input` in 480-sample blocks.
fn run_with(controls: &[(c_ulong, f32)], input: &[f32]) -> Vec<f32> {
    let run = Run::new(controls);
    run.activate();
    run.process(input, 480, false)
}

#[test]
fn rates_other_than_48k_are_rejected() {
    let d = &DESCRIPTOR;
    let instantiate = d.instantiate.expect("the descriptor has instantiate");
    // SAFETY: instantiate() takes no pointer it reads.
    assert!(unsafe { instantiate(d, 44100) }.is_null());
}

#[test]
fn startup_mutes_the_first_second() {
    let out = run_with(&[], &speech());
    assert!(out[..48000].iter().all(|&v| v == 0.0));
    assert!(out[48000..72000].iter().any(|v| v.abs() > 0.01));
}

#[test]
fn zero_startup_mute_passes_everything() {
    let out = run_with(&[(POST_FILTER, 0.02), NO_STARTUP_MUTE], &speech()[..48000]);
    assert!(out.iter().all(|v| v.is_finite()));
    let peak = out.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    assert!(peak > 0.001, "speech was discarded");
}

#[test]
fn output_is_engine_one_hop_late() {
    let input = speech();
    let out = run_with(&[GATE_OFF, (DEPTH, 0.0)], &input);
    let mut bare = vec![0.0; HOP - 1];
    bare.extend(engine(&input, |_| ()));
    assert!(out[48000..].iter().any(|v| v.abs() > 0.01));
    assert!(out[48000..] == bare[48000..out.len()]);
}

/// The engine with the same setting is the oracle; the default output, that the
/// setting changes something here.
#[test]
fn engine_controls_reach_their_setting() {
    type Set = fn(&mut Denoiser<Net>);
    let input = noisy_speech();
    let default = engine(&input, |_| ());
    let settings: [(c_ulong, f32, Set); 4] = [
        (MIN_DB, 0.0, |e| e.min_db = 0.0),
        (MAX_DB_ERB, 5.0, |e| e.max_db_erb = 5.0),
        (MAX_DB_DF, 5.0, |e| e.max_db_df = 5.0),
        (POST_FILTER, 0.5, |e| e.post_filter_beta = 0.5),
    ];
    for (port, value, set) in settings {
        let bare = engine(&input, set);
        assert!(bare != default, "port {port} changes nothing");
        let controls = [NO_STARTUP_MUTE, GATE_OFF, (DEPTH, 0.0), (port, value)];
        let out = run_with(&controls, &input);
        assert!(
            out[HOP - 1..] == bare[..out.len() - (HOP - 1)],
            "port {port}"
        );
    }
}

/// A silence floor no speech reaches keeps the expander closed.
#[test]
fn silence_floor_ducks_speech_below_it() {
    let input = speech();
    let peak = |floor: f32| {
        let mut controls = vec![NO_STARTUP_MUTE, GATE_OFF, (DEPTH, 40.0)];
        controls.extend((ANCHORS..VOICE_GATE).map(|port| (port, floor)));
        let out = run_with(&controls, &input);
        out[96_000..].iter().fold(0.0f32, |a, v| a.max(v.abs()))
    };
    let (off, high) = (peak(-200.0), peak(0.0));
    assert!(
        high < 0.02 * off,
        "peak {high} under the floor, {off} without"
    );
}

#[test]
fn attenuation_limit_caps_the_ducking() {
    let input = speech();
    let ducked = |depth: f32| {
        let mut controls = vec![NO_STARTUP_MUTE, GATE_OFF, (ATTEN, 6.0), (DEPTH, depth)];
        controls.extend((ANCHORS..VOICE_GATE).map(|port| (port, 0.0)));
        run_with(&controls, &input)
    };
    assert!(ducked(40.0) == ducked(6.0));
    assert!(ducked(6.0) != ducked(0.0), "nothing was ducked");
}

#[test]
fn block_size_leaves_output_unchanged() {
    let input = noisy_speech();
    for gate in [GATE_OFF, GATE_ON] {
        let run = Run::new(&[(DEPTH, 20.0), gate]);
        run.activate();
        let reference = run.process(&input, 480, false);
        for (block, in_place) in [
            (1, false),
            (127, false),
            (1024, false),
            (16384, false),
            (65536, false),
            (480, true),
            (16384, true),
        ] {
            run.activate();
            let got = run.process(&input, block, in_place);
            assert!(
                got == reference,
                "gate {}: block {block}, in place {in_place}",
                gate.1
            );
        }
    }
}

#[test]
fn controls_tolerate_non_finite_values() {
    let input = noisy_speech();
    for v in [
        0.0f32,
        6.0,
        100.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let controls: Vec<_> = (2..DESCRIPTOR.port_count).map(|port| (port, v)).collect();
        let run = Run::new(&controls);
        run.activate();
        let out = run.process(&input[..48000 * 2], 480, false);
        assert!(out.iter().all(|y| y.is_finite()), "controls {v}");
        // A failed instance reports 0.
        assert!(run.controls[LATENCY as usize - 2] > 0.0, "controls {v}");
    }
}

#[test]
fn non_finite_gate_depth_stays_finite() {
    let input = noisy_speech();
    let mut run = Run::new(&[GATE_ON, NO_STARTUP_MUTE]);
    run.activate();
    let mut out = run.process(&input[..48000], 480, false);
    for v in [f32::NAN, f32::INFINITY, 40.0] {
        run.controls[0] = v;
        out.extend(run.process(&input[..24000], 480, false));
    }
    assert!(out.iter().all(|y| y.is_finite()));
}

#[test]
fn hostile_input_keeps_state_finite() {
    let mut input = noisy_speech();
    input[48_000 * 2 + 7] = f32::NAN;
    input[48_000 * 3] = f32::INFINITY;
    input[48_000 * 3 + 1] = 1e30;
    for gate in [GATE_OFF, GATE_ON] {
        let run = Run::new(&[gate]);
        run.activate();
        let out = run.process(&input, 480, true);
        assert!(out.iter().all(|v| v.is_finite()), "gate {}", gate.1);
        // The speech after it still passes: the state was not poisoned.
        assert!(
            out[48_000 * 3 + 9_600..48_000 * 4]
                .iter()
                .any(|v| v.abs() > 0.01)
        );
    }
}

#[test]
fn reactivation_restarts_with_same_controls() {
    let input = noisy_speech();
    for controls in [
        [(ATTEN, 0.0), GATE_OFF],
        [(ATTEN, 12.0), GATE_ON],
        [(ATTEN, 60.0), GATE_ON],
    ] {
        let run = Run::new(&controls);
        run.activate();
        let first = run.process(&input, 480, false);
        if let Some(deactivate) = run.d.deactivate {
            // SAFETY: `run.h` is live until drop.
            unsafe { deactivate(run.h) };
        }
        run.activate();
        let second = run.process(&input, 480, false);
        assert!(first == second, "controls {controls:?}");
    }
}

#[test]
fn run_before_activate_starts_fresh() {
    let input = noisy_speech();
    let activated = run_with(&[GATE_ON], &input);
    let unactivated = Run::new(&[GATE_ON]).process(&input, 480, false);
    assert!(activated == unactivated);
}

#[test]
fn attenuation_limit_sets_noise_removal() {
    let input = lcg_noise(480 * 300, 0.2);
    let energy =
        |out: Vec<f32>| -> f64 { out[480 * 100..].iter().map(|v| f64::from(*v).powi(2)).sum() };
    let bypass = energy(run_with(&[(ATTEN, 0.0), GATE_OFF], &input));
    let full = energy(run_with(&[(ATTEN, 100.0), GATE_OFF], &input));
    assert!(bypass > full * 2.0, "{bypass:.4} vs {full:.4}");
}

/// Lag of the strongest correlation between `input` and `output`, past the startup.
fn lag(input: &[f32], output: &[f32]) -> usize {
    let span = 48_000..input.len() - 4_000;
    (0..4_000)
        .max_by(|&a, &b| {
            let score = |l: usize| -> f64 {
                span.clone()
                    .map(|i| f64::from(input[i]) * f64::from(output[i + l]))
                    .sum()
            };
            score(a).total_cmp(&score(b))
        })
        .expect("a nonempty range of lags")
}

#[test]
fn latency_port_reports_gate_lag() {
    // Attenuation 0 passes the input through the analysis and synthesis unchanged,
    // so the correlation peak is the delay.
    let input = lcg_noise(48_000 * 3, 0.2);
    for (gate, delay) in [(GATE_OFF, ENGINE_DELAY), (GATE_ON, VoiceGate::LAG)] {
        let run = Run::new(&[(ATTEN, 0.0), NO_STARTUP_MUTE, gate, (LATENCY, -1.0)]);
        run.activate();
        assert_eq!(run.controls[3], delay as f32, "gate {}, activated", gate.1);
        let out = run.process(&input, 480, false);
        assert_eq!(lag(&input, &out), delay, "gate {}", gate.1);
        assert_eq!(run.controls[3], delay as f32, "gate {}", gate.1);
    }
}

#[test]
fn voice_gate_keeps_only_speech() {
    let input = noisy_speech();
    let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    let off = run_with(&[NO_STARTUP_MUTE, GATE_OFF], &input);
    let on = run_with(&[NO_STARTUP_MUTE, GATE_ON], &input);
    let quiet = 24_000..96_000 - 4_000;
    assert!(
        rms(&on[quiet.clone()]) <= rms(&off[quiet]) * 0.05,
        "noise not muted"
    );
    let talk = 96_000 + 9_600..96_000 + speech().len();
    let kept = rms(&on[talk.clone()]) / rms(&off[talk]);
    assert!(kept > 0.9, "speech energy kept {kept}");
}

#[test]
fn voice_sensitivity_sets_gate_opening() {
    // Attenuation 0 leaves the noise to the gate alone.
    let input = noisy_speech();
    let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    let quiet = 24_000..96_000 - 4_000;
    let noise_at = |level: f32| {
        let out = run_with(
            &[
                (ATTEN, 0.0),
                NO_STARTUP_MUTE,
                GATE_ON,
                (VOICE_SENSITIVITY, level),
            ],
            &input,
        );
        rms(&out[quiet.clone()])
    };
    let (sensitive, strict) = (noise_at(1.0), noise_at(5.0));
    assert!(sensitive > strict, "level 1 {sensitive}, level 5 {strict}");
}

#[test]
fn voice_sensitivity_port_is_last() {
    assert_eq!(DESCRIPTOR.port_count, VOICE_SENSITIVITY + 1);
    // SAFETY: `port_names` has `port_count` entries, each a C string.
    let name = unsafe { CStr::from_ptr(*DESCRIPTOR.port_names.add(VOICE_SENSITIVITY as usize)) };
    assert_eq!(name, c"Voice sensitivity (1 sensitive, 3 normal, 5 strict)");
    assert_eq!(hint_default(VOICE_SENSITIVITY), 3.0);
}

fn lcg(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    (*seed >> 9) as f32 / 8_388_608.0 - 1.0
}

#[test]
fn the_engine_output_is_finite() {
    let mut e = Denoiser::<Net>::new();
    let mut out = [0.0f32; HOP];
    for f in 0..80 {
        let inp: [f32; HOP] = std::array::from_fn(|i| 0.2 * ((f * HOP + i) as f32 * 0.05).sin());
        e.process(&inp, &mut out);
        assert!(out.iter().all(|v| v.is_finite()), "non-finite at frame {f}");
    }
}

#[test]
fn the_engine_suppresses_stationary_noise() {
    let mut e = Denoiser::<Net>::new();
    let mut out = [0.0f32; HOP];
    let mut seed = 12345u32;
    let (mut in_e, mut out_e) = (0.0f64, 0.0f64);
    for f in 0..300 {
        let inp: [f32; HOP] = std::array::from_fn(|_| 0.05 * lcg(&mut seed));
        e.process(&inp, &mut out);
        if f > 30 {
            in_e += inp.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
            out_e += out.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
        }
    }
    assert!(out_e < in_e * 0.5, "in {in_e:.3}, out {out_e:.3}");
}

/// A fresh engine is the oracle of `Denoiser::reset`.
#[test]
fn reset_engine_matches_a_fresh_one() {
    let input = noisy_speech();
    let (before, after) = input.as_chunks::<HOP>().0.split_at(250);
    let mut used = Denoiser::<Net>::new();
    let mut out = [0.0; HOP];
    for hop in before {
        used.process(hop, &mut out);
    }
    used.reset();
    let mut fresh = Denoiser::<Net>::new();
    let mut expected = [0.0; HOP];
    for (k, hop) in after.iter().enumerate() {
        used.process(hop, &mut out);
        fresh.process(hop, &mut expected);
        assert!(out == expected, "hop {k} after the reset");
    }
}

#[test]
fn speech_passes_after_long_noise() {
    let speech = speech();
    let hops = speech.as_chunks::<HOP>().0;
    let mut e = Denoiser::<Net>::new();
    let mut out = [0.0; HOP];
    let energy = |e: &mut Denoiser<Net>, frames: &[[f32; HOP]]| -> f64 {
        let mut out = [0.0; HOP];
        let mut sum = 0.0;
        for frame in frames {
            e.process(frame, &mut out);
            sum += out.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
        }
        sum
    };
    energy(&mut e, hops);
    let mut seed = 17_u32;
    let noise: Vec<[f32; HOP]> = (0..6000)
        .map(|_| {
            std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                0.001 * (2.0 * (seed >> 9) as f32 / 8_388_608.0 - 1.0)
            })
        })
        .collect();
    let mut gated = 0;
    for frame in &noise {
        e.process(frame, &mut out);
        if e.lsnr < e.min_db {
            gated += 1;
        }
    }
    assert!(gated > 100, "noise did not exercise the gate: {gated} hops");
    energy(&mut e, &[[0.0; HOP]; 60]);
    let burst = energy(&mut e, &hops[..50]);
    assert!(burst > 0.1, "a short utterance was muted: {burst}");
    let resumed = energy(&mut e, hops);
    assert!(resumed > 1.0, "speech did not resume: {resumed}");
}

#[test]
fn digital_silence_skips_the_network() {
    let speech = speech();
    let hops = speech.as_chunks::<HOP>().0;
    let mut e = Denoiser::<Net>::new();
    let mut out = [0.0; HOP];
    for frame in &hops[..100] {
        e.process(frame, &mut out);
    }
    let drain = Denoiser::<Net>::SILENCE_DRAIN;
    for k in 0..SILENCE_SKIP_MAX + drain + 100 {
        e.process(&[0.0; HOP], &mut out);
        // Past the skip threshold and the drain the network does not run: its
        // LSNR is the floor.
        if k >= SILENCE_SKIP_MAX + drain {
            assert_eq!(e.lsnr, -15.0, "hop {k} ran the network");
            assert!(out.iter().all(|&v| v == 0.0));
        }
    }
    let mut energy = 0.0;
    for frame in &hops[100..150] {
        e.process(frame, &mut out);
        energy += out.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    }
    assert!(energy > 0.1, "speech after silence was muted: {energy}");
}

/// A sound too quiet to keep the engine awake, heard at the end of the last
/// hop before it rests, comes out on time and never again. At full attenuation
/// limit the output is the delayed input, so the same input without that
/// sound is the oracle. The deep filter's taps: `rest_drains_the_oldest_tap`.
#[test]
fn rest_leaves_no_sound_behind() {
    let run = |quiet_click: bool| {
        let mut e = Denoiser::<Net>::new();
        e.atten_lim = 1.0;
        let mut input = vec![0.0f32; (SILENCE_SKIP_MAX as usize + 200) * HOP];
        if quiet_click {
            input[SILENCE_SKIP_MAX as usize * HOP - 1] = 0.005;
        }
        let wake = input.len() - 100 * HOP;
        input[wake] = 0.5;
        let mut out = vec![0.0f32; input.len()];
        for (x, y) in input
            .as_chunks::<HOP>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<HOP>().0)
        {
            e.process(x, y);
        }
        (out, wake)
    };
    let ((with, wake), (without, _)) = (run(true), run(false));
    let energy = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>();
    let click = energy(&with[..wake]);
    let replay: f32 = with[wake..]
        .iter()
        .zip(&without[wake..])
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    assert!(
        click > 0.5 * 0.005 * 0.005,
        "the quiet click was lost: {click}"
    );
    assert!(replay < 1e-2 * click, "replay {replay} click {click}");
}

/// Golden regression: the engine output on a fixed input must stay within 60 dB SDR
/// of `tests/fixtures/golden.bin`, this pipeline's own output. The thresholds run
/// every stage on every hop; 60 dB absorbs the FMA difference between SIMD tiers
/// and catches any real numeric regression, which lands far below.
///
/// After an intentional numeric change, regenerate the fixture with
/// `BLESS=1 cargo test --test conformance golden` and review the result.
#[test]
fn golden_output_matches_reference() {
    const NFRAMES: usize = 80;
    let mut seed = 1234u32;
    let input: Vec<f32> = (0..NFRAMES * HOP)
        .map(|i| {
            0.2 * (i as f32 * 0.02).sin() + 0.3 * (i as f32 * 0.005).sin() + 0.05 * lcg(&mut seed)
        })
        .collect();
    let mut e = Denoiser::<Net>::new();
    e.min_db = -100.0;
    e.max_db_erb = 100.0;
    e.max_db_df = 100.0;
    let mut out = vec![0.0f32; NFRAMES * HOP];
    for (x, y) in input
        .as_chunks::<HOP>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<HOP>().0)
    {
        e.process(x, y);
    }
    assert!(out.iter().all(|v| v.is_finite()), "non-finite output");

    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/golden.bin");
    if std::env::var_os("BLESS").is_some() {
        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes).expect("write the golden fixture");
        return;
    }
    let bytes = std::fs::read(path).expect("golden fixture missing; run once with BLESS=1");
    let reference: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(out.len(), reference.len(), "length changed");
    let (mut sig, mut err) = (0.0f64, 0.0f64);
    for (o, r) in out.iter().zip(&reference) {
        sig += f64::from(*r).powi(2);
        err += f64::from(o - r).powi(2);
    }
    let sdr = 10.0 * (sig / err.max(1e-30)).log10();
    assert!(sdr > 60.0, "golden SDR {sdr:.1} dB is below 60 dB");
}

#[test]
fn run_never_allocates() {
    let input = noisy_speech();
    for block in [1usize, 480, 1024, 16384] {
        for (gate, detector) in [(GATE_OFF, 0.0), (GATE_ON, 0.0), (GATE_ON, 1.0)] {
            let run = Run::new(&[
                gate,
                (DEPTH, 20.0),
                (LATENCY, 0.0),
                (VOICE_DETECTOR, detector),
                (VOICE_SENSITIVITY, 5.0),
            ]);
            run.activate();
            let (connect, plugin_run) = (
                run.d.connect_port.expect("the descriptor has connect_port"),
                run.d.run.expect("the descriptor has run"),
            );
            let mut buf = vec![0.0f32; block];
            // SAFETY: `run.h` is live; `buf` holds `block` samples and outlives the runs.
            unsafe {
                connect(run.h, 0, buf.as_mut_ptr());
                connect(run.h, 1, buf.as_mut_ptr());
            }
            let mut calls = 0;
            for piece in input.chunks(block) {
                buf[..piece.len()].copy_from_slice(piece);
                // SAFETY: as above, and `piece` is at most `block` long.
                calls += heap_calls(|| unsafe { plugin_run(run.h, piece.len() as c_ulong) });
            }
            assert_eq!(
                calls, 0,
                "block {block}, gate {}, detector {detector}",
                gate.1
            );
        }
    }
}

/// The value a host that applies the hints starts a control at.
fn hint_default(port: c_ulong) -> f32 {
    // SAFETY: `port_range_hints` has `port_count` entries.
    let hint = unsafe { *DESCRIPTOR.port_range_hints.add(port as usize) };
    hint.default_value()
        .expect("a control's hint has a default")
}

/// A host that leaves the controls unconnected gets what one that applies the hints
/// does.
#[test]
fn unconnected_controls_follow_hints() {
    let input = noisy_speech();
    let latency = (LATENCY, -1.0);
    let hinted: Vec<_> = (ATTEN..DESCRIPTOR.port_count)
        .map(|port| match port {
            LATENCY => latency,
            _ => (port, hint_default(port)),
        })
        .collect();
    let [unconnected, connected] = [&[latency][..], &hinted].map(|controls| {
        let run = Run::new(controls);
        run.activate();
        let out = run.process(&input, 480, false);
        let at = controls.iter().position(|c| c.0 == LATENCY).unwrap();
        (out, run.controls[at])
    });
    assert_eq!(unconnected.1, VoiceGate::LAG as f32);
    assert!(unconnected == connected);
}

/// A control that loses its value or its connection while running reads as its
/// default from that block on.
#[test]
fn lost_controls_return_to_defaults() {
    let input = noisy_speech();
    let (before, after) = input.split_at(48_000 * 3 / 2);
    let set = [
        (ATTEN, 6.0),
        (MIN_DB, 0.0),
        (DEPTH, 0.0),
        (POST_FILTER, 1.0),
        (VOICE_GATE, 10.0),
        (VOICE_SENSITIVITY, 5.0),
    ];
    let end = |lose: &dyn Fn(&mut Run, usize, c_ulong)| {
        let mut run = Run::new(&set);
        run.activate();
        run.process(before, 480, false);
        for (k, &(port, _)) in set.iter().enumerate() {
            lose(&mut run, k, port);
        }
        run.process(after, 480, false)
    };
    let defaults = end(&|run, k, port| run.controls[k] = hint_default(port));
    assert!(
        end(&|_, _, _| {}) != defaults,
        "the settings change nothing"
    );
    assert!(
        end(&|run, k, _| run.controls[k] = f32::NAN) == defaults,
        "NaN"
    );
    let disconnected = end(&|run, _, port| {
        let connect = run.d.connect_port.expect("the descriptor has connect_port");
        // SAFETY: `h` is live, and null disconnects the port.
        unsafe { connect(run.h, port, std::ptr::null_mut()) };
    });
    assert!(disconnected == defaults, "disconnected");
}

#[test]
fn engine_defaults_match_port_defaults() {
    // The plugin runs an unconnected control at its hint's default, the engine alone
    // at its own: both must be the same setting.
    let e = Denoiser::<Net>::new();
    assert_eq!(e.min_db, hint_default(MIN_DB));
    assert_eq!(e.max_db_erb, hint_default(MAX_DB_ERB));
    assert_eq!(e.max_db_df, hint_default(MAX_DB_DF));
    assert_eq!(e.post_filter_beta, hint_default(POST_FILTER));
}
