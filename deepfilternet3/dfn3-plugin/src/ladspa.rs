//! The LADSPA 1.1 mono plugin around a [`Denoiser`], hand-written against the C ABI.
//!
//! Buffers the host's block size into 480-sample hops, ducks the residual floor in
//! pauses (`SilenceExpander`) and mutes the output while Silero hears no speech
//! in the raw input ([`VoiceGate`]). Each plugin crate builds its descriptor with
//! [`descriptor`] and exports it from `ladspa_descriptor`. The entry points keep
//! `plugin-guard`'s contract: a panic fails the instance into passing its input
//! through.

use crate::expander::SilenceExpander;
use crate::{Denoiser, ERB_WIDTHS, FFT, HOP, NB_ERB, Network, SR};
use ops::{DenormalGuard, atten_lim_from_db};
use plugin_guard::input_sample;
use plugin_guard::ladspa::{
    self, Descriptor, HINT_DEFAULT_HIGH, HINT_DEFAULT_MAXIMUM, HINT_DEFAULT_MIDDLE,
    HINT_DEFAULT_MINIMUM, HINT_INTEGER, Handle, Hint, PORT_AUDIO, PORT_CONTROL, PORT_INPUT,
    PORT_OUTPUT, PortNames, control, report,
};
use silero_vad::VoiceGate;
use std::ffi::{CStr, c_int, c_ulong};
use std::ptr;

// Port indices are public contract: hosts address controls by index, so new ports
// are only appended.
const IN: usize = 0;
const OUT: usize = 1;
const ATTEN: usize = 2;
const MIN_DB: usize = 3;
const MAX_DB_ERB: usize = 4;
const MAX_DB_DF: usize = 5;
const DEPTH: usize = 6;
const POST_FILTER: usize = 7;
const STARTUP_MS: usize = 8;
const ANCHORS: usize = 9;
const VOICE_GATE: usize = ANCHORS + NUM_ANCHORS;
/// Output: the current input-to-output delay in samples. PipeWire's filter-chain
/// adds an output control named `latency` to the node's latency.
const LATENCY: usize = VOICE_GATE + 1;
/// 0 hears with Silero, 1 with FireRedVAD's streaming model.
const VOICE_DETECTOR: usize = LATENCY + 1;
/// The voice gate's sensitivity level, 1 to 5 (`VoiceGate::set_sensitivity`).
const VOICE_SENSITIVITY: usize = VOICE_DETECTOR + 1;
const PORT_COUNT: usize = VOICE_SENSITIVITY + 1;

/// Frequencies of the silence-floor curve's anchors.
const NUM_ANCHORS: usize = 10;
const ANCHOR_HZ: [f32; NUM_ANCHORS] = [
    60.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 12000.0, 16000.0,
];
/// An anchor at or below this level is off; with every anchor off there is no curve.
const ANCHOR_SENTINEL: f32 = -190.0;

static NAMES: PortNames<PORT_COUNT> = PortNames::new([
    c"Audio In",
    c"Audio Out",
    c"Attenuation Limit (dB)",
    c"Min SNR gate (dB)",
    c"Skip-all SNR (dB)",
    c"Skip-DF SNR (dB)",
    c"Silence expander depth (dB)",
    c"Post filter beta",
    c"Startup mute (ms)",
    c"Silence floor 60 Hz (dB)",
    c"Silence floor 125 Hz (dB)",
    c"Silence floor 250 Hz (dB)",
    c"Silence floor 500 Hz (dB)",
    c"Silence floor 1 kHz (dB)",
    c"Silence floor 2 kHz (dB)",
    c"Silence floor 4 kHz (dB)",
    c"Silence floor 8 kHz (dB)",
    c"Silence floor 12 kHz (dB)",
    c"Silence floor 16 kHz (dB)",
    c"Voice gate depth (dB)",
    c"latency",
    c"Voice detector (0 Silero, 1 FireRedVAD)",
    c"Voice sensitivity (1 sensitive, 3 normal, 5 strict)",
]);

static PORT_DESCRIPTORS: [c_int; PORT_COUNT] = {
    let mut d = [PORT_INPUT | PORT_CONTROL; PORT_COUNT];
    d[IN] = PORT_INPUT | PORT_AUDIO;
    d[OUT] = PORT_OUTPUT | PORT_AUDIO;
    d[LATENCY] = PORT_OUTPUT | PORT_CONTROL;
    d
};

static PORT_HINTS: [Hint; PORT_COUNT] = {
    // Silence-floor anchors: dBFS, default -200, below the sentinel.
    let mut h = [Hint::bounded(HINT_DEFAULT_MINIMUM, -200.0, 0.0); PORT_COUNT];
    h[IN] = Hint::NONE;
    h[OUT] = Hint::NONE;
    h[LATENCY] = Hint::NONE;
    // 100 dB is full noise reduction, 0 dB passes the input through.
    h[ATTEN] = Hint::bounded(HINT_DEFAULT_MAXIMUM, 0.0, 100.0);
    // -10 dB.
    h[MIN_DB] = Hint::bounded(HINT_DEFAULT_HIGH, -40.0, 0.0);
    // 40 dB: no stage is skipped (docs/deepfilternet3.md, Controls).
    h[MAX_DB_ERB] = Hint::bounded(HINT_DEFAULT_MAXIMUM, 0.0, 40.0);
    h[MAX_DB_DF] = Hint::bounded(HINT_DEFAULT_MAXIMUM, 0.0, 40.0);
    // 20 dB; capped at run time by the attenuation limit, so a low limit, which
    // keeps wanted background, also limits the ducking. 0 is an exact pass-through.
    h[DEPTH] = Hint::bounded(HINT_DEFAULT_MIDDLE, 0.0, 40.0);
    // Off: a host that applies the hints must not get a strong post filter.
    h[POST_FILTER] = Hint::bounded(HINT_DEFAULT_MINIMUM, 0.0, 1.0);
    // 1000 ms, read once per activation.
    h[STARTUP_MS] = Hint::bounded(HINT_DEFAULT_MAXIMUM, 0.0, 1000.0);
    // 40 dB, on; 60 or more mutes completely, 0 is off. On, it adds the delay that
    // brings the engine to `VoiceGate::LAG` (66 ms), read once per activation.
    h[VOICE_GATE] = Hint::bounded(HINT_DEFAULT_MIDDLE, 0.0, 80.0);
    // Silero, read once per activation like the gate.
    h[VOICE_DETECTOR] = Hint::bounded(HINT_INTEGER | HINT_DEFAULT_MINIMUM, 0.0, 1.0);
    // 3, the normal level; read every run, so it follows a live change.
    h[VOICE_SENSITIVITY] = Hint::bounded(HINT_INTEGER | HINT_DEFAULT_MIDDLE, 1.0, 5.0);
    h
};

/// The setting an unconnected control has: the one its hint gives a host.
const fn port_default(port: usize) -> f32 {
    PORT_HINTS[port]
        .default_value()
        .expect("a control's hint has a default")
}

/// The descriptor of a plugin over network `N`. Label, name and unique ID are what
/// hosts store in their configurations; they must never change.
pub const fn descriptor<N: Network>(
    unique_id: c_ulong,
    label: &'static CStr,
    name: &'static CStr,
) -> Descriptor {
    Descriptor {
        unique_id,
        label: label.as_ptr(),
        // Not HARD_RT_CAPABLE: the cost of a hop depends on the signal (silence
        // and stage skipping), which the hard-RT contract forbids.
        properties: 0,
        name: name.as_ptr(),
        maker: c"BigLinux".as_ptr(),
        copyright: c"Code: MIT OR Apache-2.0".as_ptr(),
        port_count: PORT_COUNT as c_ulong,
        port_descriptors: PORT_DESCRIPTORS.as_ptr(),
        port_names: NAMES.as_ptr(),
        port_range_hints: PORT_HINTS.as_ptr(),
        implementation_data: ptr::null_mut(),
        instantiate: Some(instantiate::<N>),
        connect_port: Some(ladspa::connect_port::<Instance<N>>),
        activate: Some(ladspa::activate::<Instance<N>>),
        run: Some(ladspa::run::<Instance<N>>),
        run_adding: None,
        set_run_adding_gain: None,
        deactivate: None,
        cleanup: Some(ladspa::cleanup::<Instance<N>>),
    }
}

struct Instance<N> {
    eng: Denoiser<N>,
    ports: [*mut f32; PORT_COUNT],
    /// The startup mute and whether the voice gate runs are read at the first run
    /// after activation.
    first_run: bool,
    startup_samples: usize,
    gate: VoiceGate,
    gate_on: bool,
    /// Delays the output to the input sample the gate has decided on.
    gate_line: Vec<f32>,
    gate_pos: usize,
    out_index: i64,
    expander: SilenceExpander,
    acc: [f32; HOP],
    acc_n: usize,
    /// The last processed hop, read out while the next one fills.
    frame: [f32; HOP],
    /// Last control values, so their powf conversions run only when they move.
    last_atten_db: f32,
    last_gate_db: f32,
}

impl<N: Network> Instance<N> {
    /// Input-to-output delay of the denoiser: HOP - 1 samples of buffering, FFT - HOP
    /// of overlap-add, and the network's lookahead.
    const ENGINE_DELAY: usize = FFT - 1 + N::LOOKAHEAD * HOP;

    fn new() -> Self {
        const { assert!(VoiceGate::LAG > Self::ENGINE_DELAY) };
        Self {
            eng: Denoiser::new(),
            ports: [ptr::null_mut(); PORT_COUNT],
            first_run: true,
            startup_samples: SR,
            gate: VoiceGate::new(0.0, HOP),
            gate_on: false,
            gate_line: vec![0.0; VoiceGate::LAG - Self::ENGINE_DELAY],
            gate_pos: 0,
            out_index: 0,
            expander: SilenceExpander::new(),
            acc: [0.0; HOP],
            acc_n: 0,
            frame: [0.0; HOP],
            last_atten_db: f32::NAN,
            last_gate_db: f32::NAN,
        }
    }

    /// The value of a control port; unconnected and non-finite both read as `None`.
    fn control(&self, port: usize) -> Option<f32> {
        // SAFETY: a connected port points at host control storage valid during run().
        unsafe { control(self.ports[port]) }
    }

    /// Applies the control ports for a run of `n` samples and writes the latency
    /// port. Returns the expander depth and the silence-floor anchors.
    fn read_controls(&mut self, n: usize) -> (f32, [f32; NUM_ANCHORS]) {
        if let Some(db) = self.control(ATTEN)
            && db != self.last_atten_db
        {
            self.eng.atten_lim = atten_lim_from_db(db);
            self.last_atten_db = db;
        }
        if let Some(beta) = self.control(POST_FILTER) {
            self.eng.post_filter_beta = beta.clamp(0.0, 1.0);
        }
        if let Some(v) = self.control(MIN_DB) {
            self.eng.min_db = v;
        }
        if let Some(v) = self.control(MAX_DB_ERB) {
            self.eng.max_db_erb = v;
        }
        if let Some(v) = self.control(MAX_DB_DF) {
            self.eng.max_db_df = v;
        }
        if let Some(level) = self.control(VOICE_SENSITIVITY) {
            self.gate
                .set_sensitivity(level.round().clamp(1.0, 5.0) as u8);
        }
        let gate_db = self
            .control(VOICE_GATE)
            .unwrap_or(const { port_default(VOICE_GATE) })
            .max(0.0);
        // Read once, so a live control change neither restarts the mute nor changes
        // the delay the gate adds.
        if self.first_run && n > 0 {
            if let Some(ms) = self.control(STARTUP_MS) {
                self.startup_samples =
                    (ms.clamp(0.0, 1000.0) * SR as f32 / 1000.0).round() as usize;
            }
            self.gate_on = gate_db > 0.0;
            self.gate
                .use_firered(self.control(VOICE_DETECTOR).is_some_and(|v| v >= 0.5));
            self.first_run = false;
        }
        let gate_on = if self.first_run {
            gate_db > 0.0
        } else {
            self.gate_on
        };
        let delay = if gate_on {
            VoiceGate::LAG
        } else {
            Self::ENGINE_DELAY
        };
        // SAFETY: a connected port points at host control storage valid during run().
        unsafe { report(self.ports[LATENCY], delay as f32) };
        if self.gate_on && gate_db != self.last_gate_db {
            self.gate.set_depth(gate_db);
            self.last_gate_db = gate_db;
        }
        // The attenuation limit caps the expander's depth; NaN while it is unset.
        let depth = self
            .control(DEPTH)
            .unwrap_or(const { port_default(DEPTH) })
            .min(self.last_atten_db);
        let anchors = std::array::from_fn(|k| self.control(ANCHORS + k).unwrap_or(ANCHOR_SENTINEL));
        (depth, anchors)
    }
}

impl<N: Network> ladspa::Plugin for Instance<N> {
    const FAILED: &'static [(usize, f32)] = &[(LATENCY, 0.0)];

    fn ports(&mut self) -> &mut [*mut f32] {
        &mut self.ports
    }

    fn reset(&mut self) {
        let ports = self.ports;
        *self = Self::new();
        self.ports = ports;
    }

    unsafe fn run(&mut self, n: usize) {
        let (input, output) = (self.ports[IN], self.ports[OUT]);
        let _fp_env = DenormalGuard::new();
        let (depth, anchors) = self.read_controls(n);

        // In slices of at most a hop: the detector hears each slice before any of it
        // leaves, so every decision an output waits for exists, and it never runs so
        // far ahead that the gate has forgotten the decisions the output needs.
        for start in (0..n).step_by(HOP) {
            let len = HOP.min(n - start);
            // Copied out first, since the host may pass one buffer as input and output.
            let mut slice = [0.0f32; HOP];
            for (k, s) in slice[..len].iter_mut().enumerate() {
                // SAFETY: the host connected the input to at least `n` samples.
                *s = input_sample(unsafe { *input.add(start + k) });
            }
            if self.gate_on {
                self.gate.feed(&slice[..len]);
            }
            for (k, &x) in slice[..len].iter().enumerate() {
                self.acc[self.acc_n] = x;
                self.acc_n += 1;
                if self.acc_n == HOP {
                    self.eng.process(&self.acc, &mut self.frame);
                    let open = floor_open(&self.eng.band_db, &anchors);
                    self.expander.process_hop(
                        &mut self.frame,
                        depth,
                        self.eng.lsnr,
                        self.eng.min_db,
                        open,
                    );
                    self.acc_n = 0;
                }
                // A hop is complete exactly when the previous one has been read out.
                let mut y = self.frame[self.acc_n];
                if self.gate_on {
                    let delayed = std::mem::replace(&mut self.gate_line[self.gate_pos], y);
                    self.gate_pos += 1;
                    if self.gate_pos == self.gate_line.len() {
                        self.gate_pos = 0;
                    }
                    y = delayed * self.gate.gain(self.out_index - VoiceGate::LAG as i64);
                }
                self.out_index += 1;
                // The muted audio is still processed, so it is discarded, not delayed.
                if self.startup_samples > 0 {
                    self.startup_samples -= 1;
                    y = 0.0;
                }
                // SAFETY: the host connected the output to at least `n` samples.
                unsafe { *output.add(start + k) = y };
            }
        }
    }
}

/// Whether the processed spectrum rises above the user's silence-floor curve this
/// hop, which leaving silence requires. Without a curve it always does.
fn floor_open(band_db: &[f32; NB_ERB], anchors: &[f32; NUM_ANCHORS]) -> bool {
    if !anchors.iter().any(|&a| a > ANCHOR_SENTINEL) {
        return true;
    }
    const EXCESS_MARGIN: f32 = 3.0;
    // The engine's 960-point peak-bin level reads ~8 dB below the GUI's 4096-point
    // windowed spectrum bars at residual levels, measured against the bars; the
    // curve is drawn against the bars.
    const FLOOR_CALIB_DB: f32 = 8.0;
    let bin_hz = SR as f32 / FFT as f32;
    // The curve at `f` Hz: linear in dB over log frequency, clamped at the ends.
    let interp = |f: f32| -> f32 {
        if f <= ANCHOR_HZ[0] {
            return anchors[0];
        }
        let lf = f.ln();
        for k in 1..NUM_ANCHORS {
            if f <= ANCHOR_HZ[k] {
                let t = (lf - ANCHOR_HZ[k - 1].ln()) / (ANCHOR_HZ[k].ln() - ANCHOR_HZ[k - 1].ln());
                return anchors[k - 1] + t * (anchors[k] - anchors[k - 1]);
            }
        }
        anchors[NUM_ANCHORS - 1]
    };
    let mut off = 0usize;
    let mut excess = 0.0f32;
    let mut run_over = 0i32;
    let mut adjacency = false;
    for b in 0..NB_ERB {
        let w = ERB_WIDTHS[b];
        let center = (off as f32 + w as f32 * 0.5) * bin_hz;
        off += w;
        // The voice band counts fully, so hum or hiss alone rarely opens.
        let weight = if (200.0..=4000.0).contains(&center) {
            1.0
        } else {
            0.3
        };
        let over = band_db[b] + FLOOR_CALIB_DB - interp(center);
        if over > 0.0 {
            excess += weight * over;
            run_over += 1;
            if run_over >= 3 {
                adjacency = true;
            }
        } else {
            run_over = 0;
        }
    }
    excess > EXCESS_MARGIN || adjacency
}

/// LADSPA `instantiate`: null for a rate other than 48 kHz or a panic.
///
/// # Safety
/// `d` is null or the descriptor [`descriptor`] built.
unsafe extern "C" fn instantiate<N: Network>(d: *const Descriptor, sr: c_ulong) -> Handle {
    // SAFETY: a descriptor from `descriptor` points at a static C string label.
    let label = unsafe { d.as_ref() }.map_or(c"unknown", |d| unsafe { CStr::from_ptr(d.label) });
    plugin_guard::instantiate(label, || {
        // The model is fixed at 48 kHz; hosts resample around it.
        if sr != SR as c_ulong {
            return Err(format!("the plugin runs at {SR} Hz, not {sr}"));
        }
        Ok(Instance::<N>::new())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against a flat floor at -50 dB on the spectrum bars' scale, 8 dB above the
    /// band levels: 3 dB of excess, or three bands in a row, open it, and bands
    /// outside 200 to 4000 Hz count for a third.
    #[test]
    fn floor_opens_on_excess_or_run() {
        type Levels<'a> = &'a [(usize, f32)];
        let cases: [(&str, Levels, bool); 6] = [
            ("nothing over", &[], false),
            ("1 kHz by 2 dB", &[(9, -56.0)], false),
            ("1 kHz by 4 dB", &[(9, -54.0)], true),
            ("60 Hz by 4 dB", &[(0, -54.0)], false),
            ("two bands by 1 dB", &[(9, -57.0), (10, -57.0)], false),
            (
                "three in a row",
                &[(9, -57.0), (10, -57.0), (11, -57.0)],
                true,
            ),
        ];
        for (name, over, open) in cases {
            let mut band_db = [-90.0; NB_ERB];
            for &(band, level) in over {
                band_db[band] = level;
            }
            assert_eq!(floor_open(&band_db, &[-50.0; NUM_ANCHORS]), open, "{name}");
        }
        let off = [ANCHOR_SENTINEL; NUM_ANCHORS];
        assert!(floor_open(&[-90.0; NB_ERB], &off), "no curve");
    }
}
