//! Mono lookahead peak limiter as a LADSPA 1.1 plugin.
//!
//! The audio is delayed by a 3 ms lookahead, so the gain can ramp down before a
//! peak reaches the output instead of clipping it. A final clamp at the ceiling
//! catches rounding. The `latency` output control reports the delay in samples,
//! which PipeWire's filter-chain adds to the node's latency.
//!
//! `plugin_faults` (tests only, from `testdata/`) injects a panic or a NaN state where
//! the model runs and checks the fault contract through the C ABI.

use plugin_guard::ladspa::{
    self, Descriptor, HINT_DEFAULT_HIGH, Handle, Hint, PORT_AUDIO, PORT_CONTROL, PORT_INPUT,
    PORT_OUTPUT, PortNames, control,
};
use std::collections::VecDeque;
use std::ffi::{c_int, c_ulong};
use std::ptr;

const LOOKAHEAD_MS: f32 = 3.0;

const CEILING_DB: (f32, f32) = (-20.0, 0.0);
const RELEASE_S: (f32, f32) = (0.01, 2.0);

struct Limiter {
    delay: Vec<f32>,            // audio delay ring, `look` samples
    mags: VecDeque<(u64, f32)>, // decreasing window of (index, |x|) over look + 1 inputs
    idx: u64,
    envelope: f32,     // gain the window needs, recovering by `release_step`
    history: Vec<f32>, // the last look + 1 envelope values
    sum: f64,          // sum of `history`
    ceiling: f32,      // linear peak ceiling
    release_step: f32, // per-sample linear gain recovery
    look: usize,
}

impl Limiter {
    fn new(sample_rate: f32, ceiling_db: f32, release_s: f32) -> Self {
        let look = ((sample_rate * LOOKAHEAD_MS / 1000.0).round() as usize).max(1);
        let mut limiter = Self {
            delay: vec![0.0; look],
            mags: VecDeque::with_capacity(look + 1),
            idx: 0,
            envelope: 1.0,
            history: vec![1.0; look + 1],
            sum: 0.0,
            ceiling: db_to_lin(ceiling_db),
            release_step: 0.0,
            look,
        };
        limiter.set_release_s(release_s, sample_rate);
        limiter.reset();
        limiter
    }

    /// Clears the signal history without allocating.
    fn reset(&mut self) {
        self.delay.fill(0.0);
        self.mags.clear();
        self.idx = 0;
        self.envelope = 1.0;
        self.history.fill(1.0);
        self.sum = self.history.len() as f64;
    }

    fn set_ceiling_db(&mut self, ceiling_db: f32) {
        self.ceiling = db_to_lin(ceiling_db);
    }

    fn set_release_s(&mut self, release_s: f32, sample_rate: f32) {
        self.release_step = 1.0 / (release_s.max(1e-3) * sample_rate);
    }

    #[cfg(test)]
    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), output.len());
        for (&x, out) in input.iter().zip(output) {
            *out = self.process_sample(x);
        }
    }

    fn process_sample(&mut self, x: f32) -> f32 {
        let x = plugin_guard::input_sample(x);
        // Sliding max of |x| over the sample leaving the delay line and the `look`
        // samples behind it.
        let oldest = self.idx.saturating_sub(self.look as u64);
        while self.mags.front().is_some_and(|&(j, _)| j < oldest) {
            self.mags.pop_front();
        }
        let mag = x.abs();
        while self.mags.back().is_some_and(|&(_, m)| m <= mag) {
            self.mags.pop_back();
        }
        // At most `look` old entries remain before this insertion.
        self.mags.push_back((self.idx, mag));
        let peak = self.mags.front().map_or(0.0, |&(_, m)| m);

        let need = if peak > self.ceiling {
            self.ceiling / peak
        } else {
            1.0
        };
        self.envelope = need.min(self.envelope + self.release_step);

        // The gain is the mean envelope over the window. Every envelope value in it
        // already allows for the sample leaving the delay line, so the mean does
        // too, and a new peak is approached in look + 1 equal steps.
        let slot = (self.idx % self.history.len() as u64) as usize;
        self.sum += f64::from(self.envelope) - f64::from(self.history[slot]);
        self.history[slot] = self.envelope;
        if slot == 0 {
            // Bound the rounding drift of the running sum.
            self.sum = self.history.iter().copied().map(f64::from).sum();
        }
        let gain = (self.sum / self.history.len() as f64) as f32;

        let slot = (self.idx % self.look as u64) as usize;
        let delayed = self.delay[slot];
        self.delay[slot] = x;
        self.idx += 1;
        (delayed * gain).clamp(-self.ceiling, self.ceiling)
    }
}

fn db_to_lin(db: f32) -> f32 {
    10.0_f32.powf(db / 20.0)
}

// Port indices are public contract: new ports are only appended.
const CEILING: usize = 2;
const RELEASE: usize = 3;
const LATENCY: usize = 4;
const PORT_COUNT: usize = 5;

struct Instance {
    lim: Limiter,
    sr: f32,
    ports: [*mut f32; PORT_COUNT],
    last_ceiling: f32,
    last_release: f32,
}

impl ladspa::Plugin for Instance {
    const LATENCY: usize = LATENCY;
    const FAILED: &'static [(usize, f32)] = &[(LATENCY, 0.0)];

    fn ports(&mut self) -> &mut [*mut f32] {
        &mut self.ports
    }

    unsafe fn reset(&mut self) {
        self.lim.reset();
    }

    unsafe fn latency(&self) -> usize {
        self.lim.look
    }

    /// Limits `n` samples. A sample the limiter's state turns non-finite resets
    /// it, and the rest of the block passes dry, clipped at the ceiling.
    unsafe fn run(&mut self, n: usize) {
        #[cfg(test)]
        crate::plugin_faults::hit(&mut self.lim.history);
        let [input, output, ceiling, release, _] = self.ports;
        // SAFETY: a connected control port is valid host storage during run().
        let (ceiling, release) = unsafe { (control(ceiling), control(release)) };
        // Control ports move rarely; convert only on change.
        if let Some(db) = ceiling
            && db != self.last_ceiling
        {
            self.lim
                .set_ceiling_db(db.clamp(CEILING_DB.0, CEILING_DB.1));
            self.last_ceiling = db;
        }
        if let Some(seconds) = release
            && seconds != self.last_release
        {
            self.lim
                .set_release_s(seconds.clamp(RELEASE_S.0, RELEASE_S.1), self.sr);
            self.last_release = seconds;
        }
        let mut poisoned = false;
        for i in 0..n {
            // LADSPA permits the same buffer for input and output: read each input
            // sample before writing its output, through raw pointers only.
            // SAFETY: both audio ports hold at least `n` samples.
            let x = unsafe { input.add(i).read() };
            let mut y = 0.0;
            if !poisoned {
                y = self.lim.process_sample(x);
                poisoned = !y.is_finite();
                if poisoned {
                    self.lim.reset();
                }
            }
            if poisoned {
                let ceiling = self.lim.ceiling;
                y = plugin_guard::input_sample(x).clamp(-ceiling, ceiling);
            }
            // SAFETY: as above.
            unsafe { output.add(i).write(y) };
        }
    }
}

/// The setting an unconnected control has: the one its hint gives a host.
const fn port_default(port: usize) -> f32 {
    PORT_HINTS[port]
        .default_value()
        .expect("a control's hint has a default")
}

extern "C" fn instantiate(_: *const Descriptor, sr: c_ulong) -> Handle {
    plugin_guard::instantiate(c"biglinux_lookahead_limiter_mono", || {
        // Reject nonsensical host formats before allocation or reciprocal arithmetic.
        if !(8_000..=384_000).contains(&sr) {
            return Err(format!("the plugin runs at 8000 to 384000 Hz, not {sr}"));
        }
        let sr = sr as f32;
        let (ceiling, release) = const { (port_default(CEILING), port_default(RELEASE)) };
        Ok(Instance {
            lim: Limiter::new(sr, ceiling, release),
            sr,
            ports: [ptr::null_mut(); PORT_COUNT],
            last_ceiling: ceiling,
            last_release: release,
        })
    })
}

static PORT_DESCRIPTORS: [c_int; PORT_COUNT] = [
    PORT_INPUT | PORT_AUDIO,
    PORT_OUTPUT | PORT_AUDIO,
    PORT_INPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
    PORT_OUTPUT | PORT_CONTROL,
];
static PORT_NAMES: PortNames<PORT_COUNT> = PortNames::new([
    c"Audio In",
    c"Audio Out",
    c"Ceiling (dB)",
    c"Release (s)",
    c"latency",
]);
static PORT_HINTS: [Hint; PORT_COUNT] = [
    Hint::NONE,
    Hint::NONE,
    // Defaults: -5 dB ceiling, 1.5 s release.
    Hint::bounded(HINT_DEFAULT_HIGH, CEILING_DB.0, CEILING_DB.1),
    Hint::bounded(HINT_DEFAULT_HIGH, RELEASE_S.0, RELEASE_S.1),
    Hint::LATENCY,
];
static DESCRIPTOR: Descriptor = Descriptor {
    unique_id: 0x00B6_4C31,
    label: c"biglinux_lookahead_limiter_mono".as_ptr(),
    properties: 0,
    name: c"BigLinux mono lookahead limiter".as_ptr(),
    maker: c"BigLinux".as_ptr(),
    copyright: c"Code: MIT OR Apache-2.0".as_ptr(),
    port_count: PORT_COUNT as c_ulong,
    port_descriptors: PORT_DESCRIPTORS.as_ptr(),
    port_names: PORT_NAMES.as_ptr(),
    port_range_hints: PORT_HINTS.as_ptr(),
    implementation_data: ptr::null_mut(),
    instantiate: Some(instantiate),
    connect_port: Some(ladspa::connect_port::<Instance>),
    activate: Some(ladspa::activate::<Instance>),
    run: Some(ladspa::run::<Instance>),
    run_adding: None,
    set_run_adding_gain: None,
    deactivate: None,
    cleanup: Some(ladspa::cleanup::<Instance>),
};

/// LADSPA host entry point.
#[unsafe(no_mangle)]
pub extern "C" fn ladspa_descriptor(index: c_ulong) -> *const Descriptor {
    if index == 0 { &DESCRIPTOR } else { ptr::null() }
}

#[cfg(test)]
#[path = "../../testdata/plugin_faults.rs"]
mod plugin_faults;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin_faults::Plugin;
    use plugin_guard::ladspa::{activate, cleanup, connect_port, run};

    fn plugin() -> Plugin {
        Plugin {
            descriptor: &DESCRIPTOR,
            instantiate: None,
            controls: &[],
            env: &[],
            recovery_blocks: 1,
            recovery_error: 0.08,
        }
    }

    #[test]
    fn panic_in_run_passes_input_through() {
        plugin_faults::panic_passes_input_through(
            &plugin(),
            concat!(module_path!(), "::panic_in_run_passes_input_through"),
        );
    }

    #[test]
    fn hostile_input_stays_finite() {
        plugin_faults::hostile_input_stays_finite(
            &plugin(),
            concat!(module_path!(), "::hostile_input_stays_finite"),
        );
    }

    #[test]
    fn poisoned_state_recovers() {
        plugin_faults::poisoned_state_recovers(
            &plugin(),
            concat!(module_path!(), "::poisoned_state_recovers"),
        );
    }

    #[test]
    fn latency_port_matches_impulse_delay() {
        for sr in [44_100, 48_000, 96_000] {
            let mut audio = vec![0.0f32; 1024];
            audio[10] = 0.5;
            let mut latency = -1.0f32;
            let h = instantiate(&DESCRIPTOR, sr);
            // SAFETY: `h` lives until cleanup() and the ports outlive the run.
            unsafe {
                connect_port::<Instance>(h, 0, audio.as_mut_ptr());
                connect_port::<Instance>(h, 1, audio.as_mut_ptr());
                connect_port::<Instance>(h, LATENCY as c_ulong, &raw mut latency);
                activate::<Instance>(h);
                assert_eq!(latency, (sr as f32 * 0.003).round(), "{sr} Hz, activated");
                run::<Instance>(h, audio.len() as c_ulong);
                cleanup::<Instance>(h);
            }
            let arrival = audio.iter().position(|&v| v != 0.0).unwrap();
            assert_eq!(arrival - 10, latency as usize, "{sr} Hz");
            // 3 ms at the host rate.
            assert_eq!(latency, (sr as f32 * 0.003).round(), "{sr} Hz");
        }
    }

    #[test]
    fn hint_defaults_are_the_instantiate_defaults() {
        // A host that applies the hints and one that leaves the controls
        // unconnected must run the same settings.
        let h = instantiate(&DESCRIPTOR, 48_000);
        // SAFETY: `h` is the live handle instantiate() just returned.
        let inst = unsafe { plugin_guard::instance::<Instance>(h) }
            .unwrap()
            .plugin();
        // A quarter of the lower bound and three of the upper (ladspa.h).
        assert_eq!((inst.last_ceiling, inst.last_release), (-5.0, 1.5025));
        // SAFETY: `h` came from instantiate() and is reclaimed once.
        unsafe { cleanup::<Instance>(h) };
    }

    /// Two 20 ms blocks through the C ABI, the controls at -12 dB and 50 ms for
    /// the first and at `second` for the second.
    fn two_blocks(second: [f32; 2]) -> Vec<f32> {
        const BLOCK: usize = 960;
        // Bursts over the ceiling with quiet stretches between them, so the ceiling
        // and the release both shape the output.
        let mut input: Vec<f32> = (0..2 * BLOCK)
            .map(|i| (i as f32 * 0.3).sin() * if i % 480 < 48 { 2.0 } else { 0.1 })
            .collect();
        let mut output = vec![0.0f32; input.len()];
        let mut settings = [-12.0f32, 0.05];
        // The host's pointers, taken once: a new borrow of a buffer would
        // invalidate the one the instance holds.
        let (audio_in, audio_out) = (input.as_mut_ptr(), output.as_mut_ptr());
        let controls = settings.as_mut_ptr();
        let h = instantiate(&DESCRIPTOR, 48_000);
        // SAFETY: `h` lives until cleanup(); each audio port holds a block and each
        // control port one value for every run.
        unsafe {
            connect_port::<Instance>(h, CEILING as c_ulong, controls);
            connect_port::<Instance>(h, RELEASE as c_ulong, controls.add(1));
            connect_port::<Instance>(h, 0, audio_in);
            connect_port::<Instance>(h, 1, audio_out);
            run::<Instance>(h, BLOCK as c_ulong);
            controls.cast::<[f32; 2]>().write(second);
            connect_port::<Instance>(h, 0, audio_in.add(BLOCK));
            connect_port::<Instance>(h, 1, audio_out.add(BLOCK));
            run::<Instance>(h, BLOCK as c_ulong);
            cleanup::<Instance>(h);
        }
        output
    }

    #[test]
    fn non_finite_controls_keep_last_setting() {
        let unchanged = two_blocks([-12.0, 0.05]);
        assert_ne!(unchanged, two_blocks([-6.0, 0.05]), "ceiling has no effect");
        assert_ne!(unchanged, two_blocks([-12.0, 0.5]), "release has no effect");
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(two_blocks([value, 0.05]), unchanged, "ceiling {value}");
            assert_eq!(two_blocks([-12.0, value]), unchanged, "release {value}");
        }
    }

    #[test]
    fn controls_stop_at_their_range() {
        for (past, limit) in [
            ([100.0, 0.05], [CEILING_DB.1, 0.05]),
            ([-100.0, 0.05], [CEILING_DB.0, 0.05]),
            ([-12.0, 100.0], [-12.0, RELEASE_S.1]),
            ([-12.0, -1.0], [-12.0, RELEASE_S.0]),
        ] {
            assert_eq!(two_blocks(past), two_blocks(limit), "{past:?}");
        }
    }

    #[test]
    fn output_never_exceeds_the_ceiling() {
        let mut lim = Limiter::new(48_000.0, -1.0, 0.2);
        let ceil = db_to_lin(-1.0);
        let mut ph = 0.0f32;
        let mut out = vec![0.0f32; 480];
        for block in 0..200 {
            // Loud sine (amp 2.0, ~+6 dBFS) plus occasional bigger transients.
            let input: Vec<f32> = (0..480)
                .map(|i| {
                    ph += 0.05;
                    let spike = if (block * 480 + i) % 997 == 0 {
                        8.0
                    } else {
                        0.0
                    };
                    2.0 * ph.sin() + spike
                })
                .collect();
            lim.process(&input, &mut out);
            for &s in &out {
                assert!(s.abs() <= ceil + 1e-6, "output {s} exceeds ceiling {ceil}");
            }
        }
    }

    #[test]
    fn sub_ceiling_signal_passes_through_delayed() {
        let mut lim = Limiter::new(48_000.0, -1.0, 0.2);
        let look = lim.look;
        let n = 4096;
        let input: Vec<f32> = (0..n).map(|i| 0.2 * (i as f32 * 0.03).sin()).collect();
        let mut out = vec![0.0f32; n];
        lim.process(&input, &mut out);
        let mut worst = 0.0f32;
        for i in (look + 100)..n {
            worst = worst.max((out[i] - input[i - look]).abs());
        }
        assert!(worst < 1e-6, "sub-ceiling signal altered by {worst}");
    }

    #[test]
    fn transient_attenuated_before_output() {
        let mut lim = Limiter::new(48_000.0, -1.0, 0.5);
        let n = 2048;
        let look = lim.look;
        let mut input = vec![0.1f32; n]; // quiet steady
        input[1000] = 6.0; // a big transient
        let mut out = vec![0.0f32; n];
        lim.process(&input, &mut out);
        // The peak leaves the delay line at 1000 + look; the carrier before it is
        // already attenuated.
        let arrival = 1000 + look;
        let pre = out[arrival - 2];
        assert!(
            pre.abs() < 0.1,
            "gain did not pre-duck before the peak: {pre}"
        );
    }

    #[test]
    fn gain_ramps_over_the_lookahead() {
        let mut lim = Limiter::new(48_000.0, -1.0, 0.5);
        let look = lim.look;
        let mut input = vec![0.1f32; 2048];
        input[1000] = 6.0;
        let mut out = vec![0.0f32; input.len()];
        lim.process(&input, &mut out);
        // The steady 0.1 carrier shows the gain. Reaching the peak's gain in `look`
        // equal steps bounds every step by the total drop over `look`.
        let target = db_to_lin(-1.0) / 6.0;
        let max_step = 0.1 * (1.0 - target) / look as f32;
        for i in 999..1000 + look - 1 {
            let step = (out[i] - out[i + 1]).abs();
            assert!(
                step <= max_step * 1.01,
                "step {step} at {i} exceeds {max_step}"
            );
        }
        assert!(out[1000 + look].abs() <= db_to_lin(-1.0) + 1e-6);
    }

    #[test]
    fn ladspa_in_place_matches_disjoint_buffers() {
        let input: Vec<f32> = (0..4096)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 20.0)
            .collect();
        let mut expected = vec![0.0; input.len()];
        let mut reference = Limiter::new(48_000.0, port_default(CEILING), port_default(RELEASE));
        reference.process(&input, &mut expected);
        let mut actual = input;
        let handle = instantiate(&DESCRIPTOR, 48_000);
        assert!(!handle.is_null());
        // SAFETY: `handle` lives until cleanup() and `actual` outlives the run.
        unsafe {
            connect_port::<Instance>(handle, 0, actual.as_mut_ptr());
            connect_port::<Instance>(handle, 1, actual.as_mut_ptr());
            run::<Instance>(handle, actual.len() as c_ulong);
            cleanup::<Instance>(handle);
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn decreasing_window_keeps_deque_capacity() {
        let mut limiter = Limiter::new(48_000.0, -1.0, 0.2);
        let capacity = limiter.mags.capacity();
        // A decreasing signal retains every candidate until it expires.
        for i in 0..4096 {
            limiter.process_sample(1.0 - i as f32 / 8192.0);
            assert_eq!(limiter.mags.capacity(), capacity);
            assert!(limiter.mags.len() <= limiter.look + 1);
        }
    }

    #[test]
    fn nonfinite_audio_keeps_history_finite() {
        let mut limiter = Limiter::new(48_000.0, -1.0, 0.2);
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(limiter.process_sample(x).is_finite());
        }
        for _ in 0..4096 {
            assert!(limiter.process_sample(0.25).is_finite());
        }
    }

    #[test]
    fn implausible_sample_rates_are_rejected() {
        assert!(instantiate(&DESCRIPTOR, 0).is_null());
        assert!(instantiate(&DESCRIPTOR, 1_000_000).is_null());
    }
}
