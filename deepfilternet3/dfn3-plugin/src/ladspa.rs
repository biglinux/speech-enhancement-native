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
use plugin_guard::{Guarded, input_sample};
use silero_vad::VoiceGate;
use std::ffi::CStr;
use std::os::raw::{c_char, c_ulong, c_void};
use std::ptr;

pub type Handle = *mut c_void;

/// `LADSPA_PortRangeHint`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PortRangeHint {
    pub hint_descriptor: i32,
    pub lower: f32,
    pub upper: f32,
}

/// `LADSPA_Descriptor`. The fields are public so the tests and fuzz targets can
/// drive a plugin the way a host does.
#[repr(C)]
pub struct Descriptor {
    pub unique_id: c_ulong,
    pub label: *const c_char,
    pub properties: i32,
    pub name: *const c_char,
    pub maker: *const c_char,
    pub copyright: *const c_char,
    pub port_count: c_ulong,
    pub port_descriptors: *const i32,
    pub port_names: *const *const c_char,
    pub port_range_hints: *const PortRangeHint,
    pub implementation_data: *mut c_void,
    pub instantiate: Option<unsafe extern "C" fn(*const Descriptor, c_ulong) -> Handle>,
    pub connect_port: Option<unsafe extern "C" fn(Handle, c_ulong, *mut f32)>,
    pub activate: Option<unsafe extern "C" fn(Handle)>,
    pub run: Option<unsafe extern "C" fn(Handle, c_ulong)>,
    pub run_adding: Option<unsafe extern "C" fn(Handle, c_ulong)>,
    pub set_run_adding_gain: Option<unsafe extern "C" fn(Handle, f32)>,
    pub deactivate: Option<unsafe extern "C" fn(Handle)>,
    pub cleanup: Option<unsafe extern "C" fn(Handle)>,
}
// SAFETY: immutable after construction; the pointers are to 'static data.
unsafe impl Sync for Descriptor {}

const PORT_INPUT: i32 = 0x1;
const PORT_OUTPUT: i32 = 0x2;
const PORT_CONTROL: i32 = 0x4;
const PORT_AUDIO: i32 = 0x8;
const HINT_BOUNDED: i32 = 0x1 | 0x2;
const HINT_INTEGER: i32 = 0x20;
// Defaults interpolate linearly between the bounds.
const DEFAULT_MINIMUM: i32 = 0x40;
const DEFAULT_MIDDLE: i32 = 0xC0;
const DEFAULT_HIGH: i32 = 0x100; // 0.25 * lower + 0.75 * upper
const DEFAULT_MAXIMUM: i32 = 0x140;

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

const NAMES: [&CStr; PORT_COUNT] = [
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
];

struct Names([*const c_char; PORT_COUNT]);
// SAFETY: pointers to 'static C string literals.
unsafe impl Sync for Names {}
static PORT_NAMES: Names = Names({
    let mut p = [ptr::null(); PORT_COUNT];
    let mut i = 0;
    while i < PORT_COUNT {
        p[i] = NAMES[i].as_ptr();
        i += 1;
    }
    p
});

static PORT_DESCRIPTORS: [i32; PORT_COUNT] = {
    let mut d = [PORT_INPUT | PORT_CONTROL; PORT_COUNT];
    d[IN] = PORT_INPUT | PORT_AUDIO;
    d[OUT] = PORT_OUTPUT | PORT_AUDIO;
    d[LATENCY] = PORT_OUTPUT | PORT_CONTROL;
    d
};

const fn bounded(default: i32, lower: f32, upper: f32) -> PortRangeHint {
    PortRangeHint {
        hint_descriptor: HINT_BOUNDED | default,
        lower,
        upper,
    }
}

static PORT_HINTS: [PortRangeHint; PORT_COUNT] = {
    // Silence-floor anchors: dBFS, default -200, below the sentinel.
    let mut h = [bounded(DEFAULT_MINIMUM, -200.0, 0.0); PORT_COUNT];
    let audio = PortRangeHint {
        hint_descriptor: 0,
        lower: 0.0,
        upper: 0.0,
    };
    h[IN] = audio;
    h[OUT] = audio;
    h[LATENCY] = audio;
    // 100 dB is full noise reduction, 0 dB passes the input through.
    h[ATTEN] = bounded(DEFAULT_MAXIMUM, 0.0, 100.0);
    // -10 dB.
    h[MIN_DB] = bounded(DEFAULT_HIGH, -40.0, 0.0);
    // 40 dB: no stage is skipped (docs/deepfilternet3.md, Controls).
    h[MAX_DB_ERB] = bounded(DEFAULT_MAXIMUM, 0.0, 40.0);
    h[MAX_DB_DF] = bounded(DEFAULT_MAXIMUM, 0.0, 40.0);
    // 20 dB; capped at run time by the attenuation limit, so a low limit, which
    // keeps wanted background, also limits the ducking. 0 is an exact pass-through.
    h[DEPTH] = bounded(DEFAULT_MIDDLE, 0.0, 40.0);
    // Off: a host that applies the hints must not get a strong post filter.
    h[POST_FILTER] = bounded(DEFAULT_MINIMUM, 0.0, 1.0);
    // 1000 ms, read once per activation.
    h[STARTUP_MS] = bounded(DEFAULT_MAXIMUM, 0.0, 1000.0);
    // 40 dB, on; 60 or more mutes completely, 0 is off. On, it adds the delay that
    // brings either engine to `VoiceGate::LAG` (66 ms), read once per activation.
    h[VOICE_GATE] = bounded(DEFAULT_MIDDLE, 0.0, 80.0);
    // Silero, read once per activation like the gate.
    h[VOICE_DETECTOR] = PortRangeHint {
        hint_descriptor: HINT_BOUNDED | HINT_INTEGER | DEFAULT_MINIMUM,
        lower: 0.0,
        upper: 1.0,
    };
    // 3, the normal level; read every run, so it follows a live change.
    h[VOICE_SENSITIVITY] = PortRangeHint {
        hint_descriptor: HINT_BOUNDED | HINT_INTEGER | DEFAULT_MIDDLE,
        lower: 1.0,
        upper: 5.0,
    };
    h
};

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
        port_names: PORT_NAMES.0.as_ptr(),
        port_range_hints: PORT_HINTS.as_ptr(),
        implementation_data: ptr::null_mut(),
        instantiate: Some(instantiate::<N>),
        connect_port: Some(connect_port::<N>),
        activate: Some(activate::<N>),
        run: Some(run::<N>),
        run_adding: None,
        set_run_adding_gain: None,
        deactivate: None,
        cleanup: Some(cleanup::<N>),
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
        let p = self.ports[port];
        // SAFETY: a connected port points at host control storage valid during run().
        (!p.is_null())
            .then(|| unsafe { *p })
            .filter(|v| v.is_finite())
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
        let gate_db = self.control(VOICE_GATE).map_or(0.0, |v| v.max(0.0));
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
        let p = self.ports[LATENCY];
        if !p.is_null() {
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
            unsafe { *p = delay as f32 };
        }
        if self.gate_on && gate_db != self.last_gate_db {
            self.gate.set_depth(gate_db);
            self.last_gate_db = gate_db;
        }
        // The attenuation limit caps the expander's depth; NaN while it is unset.
        let depth = self.control(DEPTH).unwrap_or(0.0).min(self.last_atten_db);
        let anchors = std::array::from_fn(|k| self.control(ANCHORS + k).unwrap_or(ANCHOR_SENTINEL));
        (depth, anchors)
    }

    /// Processes `n` samples.
    ///
    /// # Safety
    /// Each connected audio port holds at least `n` samples, each control port one.
    unsafe fn run(&mut self, n: usize) {
        let (input, output) = (self.ports[IN], self.ports[OUT]);
        if input.is_null() || output.is_null() {
            return;
        }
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
    // The model is fixed at 48 kHz; hosts resample around it.
    if sr != SR as c_ulong {
        return ptr::null_mut();
    }
    // SAFETY: a descriptor from `descriptor` points at a static C string label.
    let label = unsafe { d.as_ref() }.map_or(c"unknown", |d| unsafe { CStr::from_ptr(d.label) });
    plugin_guard::instantiate(label, || Some(Instance::<N>::new()))
}

/// The instance behind a handle from [`instantiate`].
///
/// # Safety
/// `h` is null or a live handle from `instantiate::<N>`, not used concurrently.
unsafe fn instance<'a, N: Network>(h: Handle) -> Option<&'a mut Guarded<Instance<N>>> {
    // SAFETY: the caller's contract.
    unsafe { plugin_guard::instance(h) }
}

unsafe extern "C" fn connect_port<N: Network>(h: Handle, port: c_ulong, data: *mut f32) {
    // SAFETY: the host passes a handle from instantiate(), alive until cleanup().
    if let Some(inst) = unsafe { instance::<N>(h) }
        && let Some(p) = inst.plugin().ports.get_mut(port as usize)
    {
        *p = data;
    }
}

unsafe extern "C" fn activate<N: Network>(h: Handle) {
    // SAFETY: the host passes a handle from instantiate(), alive until cleanup().
    if let Some(inst) = unsafe { instance::<N>(h) } {
        // A new stream: everything but the port connections starts over.
        inst.activate(|inst| {
            let ports = inst.ports;
            *inst = Instance::new();
            inst.ports = ports;
        });
    }
}

unsafe extern "C" fn run<N: Network>(h: Handle, n: c_ulong) {
    // SAFETY: the host passes a handle from instantiate(), alive until cleanup().
    let Some(inst) = (unsafe { instance::<N>(h) }) else {
        return;
    };
    let n = n as usize;
    inst.run(
        // SAFETY: the host connected the audio ports to at least `n` samples.
        |inst| unsafe { inst.run(n) },
        |inst| {
            // SAFETY: as above.
            unsafe { plugin_guard::pass_through(inst.ports[IN], inst.ports[OUT], n) };
            // SAFETY: a connected control port is one float.
            if let Some(latency) = unsafe { inst.ports[LATENCY].as_mut() } {
                *latency = 0.0;
            }
        },
    );
}

unsafe extern "C" fn cleanup<N: Network>(h: Handle) {
    // SAFETY: the host passes a handle from instantiate() and never uses it again.
    unsafe { plugin_guard::cleanup::<Instance<N>>(h) };
}
