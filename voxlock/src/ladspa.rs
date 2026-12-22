//! LADSPA 1.1 plugins: 48 kHz mono in, the enrolled speaker out. The ABI uses int
//! for bitfields and unsigned long for indices. run() allocates nothing, takes no
//! lock, touches no file and prints nothing. It does wait for the separator's
//! worker thread, which shares each batch of frames with it: spinning for 50 µs,
//! then asleep a millisecond at most at a time, until the worker has finished the
//! tasks it took (`separator.rs`).
//!
//! The model is `VOXLOCK_NATIVE_MODEL`, else `/usr/share/voxlock-native/model.safetensors`.
//! The voice is `VOXLOCK_NATIVE_VOICE`, else `$XDG_DATA_HOME/voxlock-native/voice.f32`:
//! 3 to 30 s of the speaker, raw f32 little-endian 16 kHz mono. Without the default
//! file the plugin enrolls the first speech it hears, on a worker thread, saves
//! that voice as the default file, and passes the input through, as late as the
//! separated output, until then. With the speech gate on, it also passes the input
//! through, without running the separator, while Silero VAD hears no speech.
//! `voxlock_native_raw`, fed the microphone ahead of a denoiser on `Raw`, applies
//! the denoisers' voice gate to its own output instead, the look-ahead it needs
//! coming from the denoiser's delay and its own. `voxlock_native_media` learns the
//! voice from the audio, keeps it for the process and touches no voice file.
use crate::stream::{DELAY, Separate, Stream};
use crate::voice_source::{
    COLLECTING, DONE, ENROLL_LEN, Enrollment, FULL, Keep, LEARNED, VoiceSource, voice_source,
};
use crate::{HOP, MAX_FRAMES, Model, Voice};
use ops::resample::{Down3, LPF_DELAY, Up3};
use plugin_guard::{Guarded, input_sample, no_unwind};
use silero_vad::{CHUNK, Detector, Hysteresis, VoiceGate};
use std::ffi::{CStr, OsStr, OsString, c_char, c_int, c_ulong, c_void};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const PORT_INPUT: c_int = 0x1;
const PORT_OUTPUT: c_int = 0x2;
const PORT_CONTROL: c_int = 0x4;
const PORT_AUDIO: c_int = 0x8;
const HINT_BOUNDED_BELOW: c_int = 0x1;
const HINT_BOUNDED_ABOVE: c_int = 0x2;
const HINT_TOGGLED: c_int = 0x4;
const HINT_INTEGER: c_int = 0x20;
const HINT_DEFAULT_MINIMUM: c_int = 0x40;
const HINT_DEFAULT_MIDDLE: c_int = 0xC0;
const HINT_DEFAULT_0: c_int = 0x200;
const HINT_DEFAULT_1: c_int = 0x240;
// Port indices are public contract: hosts address controls by index, so new ports
// are only appended.
const PORT_COUNT: usize = 13;
/// 48 kHz input to output: the low-pass of each resampler and the stream's delay.
const LATENCY: usize = LPF_DELAY + 3 * DELAY + LPF_DELAY;
/// Host samples handled at once, the separator's batch of hops; longer runs go
/// in slices.
const SLICE: usize = 3 * MAX_FRAMES * HOP;
/// The cross-fade from the separated output to the passed-through input (8 ms).
const FADE: f32 = 384.0;
/// The cross-fade from the passed-through input to the separated output (125 ms),
/// which starts over from the input, once [`FADE`] reached it, whenever the voice
/// gate hears speech start: the separator
/// takes the soft start of a word, a breathy or unvoiced sound below the voice, for
/// another sound and removes 8 to 40 dB of it, while the denoiser before it keeps
/// it.
const ONSET_FADE: f32 = 6_000.0;
/// A hop of this mean square or more (-60 dBFS) is audible after a denoiser: a
/// voice it leaves, a distant one included; what it leaves of noise is quieter.
const LOUD: f32 = 1e-6;
/// The probability a chunk needs to join the enrollment: Silero's usual
/// threshold, stricter than the gate's, so the voice sample holds clear speech.
const SPEECH: f32 = 0.5;
/// The original's level the port takes, in dB: none at the lowest. At the highest no
/// cut of the voice reaches 10 dB, and more would undo the isolation while it speaks.
const ORIGINAL_RANGE: (f32, f32) = (-40.0, -9.0);
/// The longest `Raw lead` the port takes: a second.
const MAX_LEAD: usize = 48000;
// The gate still remembers its decision for the output a whole slice, the
// latency and that lead behind the `Raw` it has heard.
const _: () = assert!(MAX_LEAD + LATENCY + SLICE <= VoiceGate::REMEMBERED);

#[repr(C)]
struct Hint {
    descriptor: c_int,
    lower: f32,
    upper: f32,
}
#[repr(C)]
pub struct Descriptor {
    unique_id: c_ulong,
    label: *const c_char,
    properties: c_int,
    name: *const c_char,
    maker: *const c_char,
    copyright: *const c_char,
    port_count: c_ulong,
    port_descriptors: *const c_int,
    port_names: *const *const c_char,
    port_range_hints: *const Hint,
    implementation_data: *mut c_void,
    instantiate: Option<unsafe extern "C" fn(*const Descriptor, c_ulong) -> *mut c_void>,
    connect_port: Option<unsafe extern "C" fn(*mut c_void, c_ulong, *mut f32)>,
    activate: Option<unsafe extern "C" fn(*mut c_void)>,
    run: Option<unsafe extern "C" fn(*mut c_void, c_ulong)>,
    run_adding: Option<unsafe extern "C" fn(*mut c_void, c_ulong)>,
    set_run_adding_gain: Option<unsafe extern "C" fn(*mut c_void, f32)>,
    deactivate: Option<unsafe extern "C" fn(*mut c_void)>,
    cleanup: Option<unsafe extern "C" fn(*mut c_void)>,
}
// SAFETY: descriptor and all pointed-to metadata are immutable statics. Host may not mutate them.
unsafe impl Sync for Descriptor {}
struct Names([*const c_char; PORT_COUNT]);
// SAFETY: the names point to immutable C string literals.
unsafe impl Sync for Names {}
static PORTS: [c_int; PORT_COUNT] = [
    PORT_INPUT | PORT_AUDIO,
    PORT_OUTPUT | PORT_AUDIO,
    PORT_OUTPUT | PORT_CONTROL,
    PORT_OUTPUT | PORT_CONTROL,
    PORT_OUTPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
    PORT_INPUT | PORT_AUDIO,
    PORT_INPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
];
static NAMES: Names = Names([
    c"Input".as_ptr(),
    c"Output".as_ptr(),
    c"latency".as_ptr(),
    c"Processing fault".as_ptr(),
    c"Isolating".as_ptr(),
    c"Speech gate".as_ptr(),
    c"Raw".as_ptr(),
    c"Raw lead (samples)".as_ptr(),
    c"Voice gate depth (dB)".as_ptr(),
    c"Voice detector (0 Silero, 1 FireRedVAD)".as_ptr(),
    c"Voice sensitivity (1 sensitive, 3 normal, 5 strict)".as_ptr(),
    c"Rest while the voice is absent (experimental)".as_ptr(),
    c"Original kept with the voice (dB, -40 none)".as_ptr(),
]);
static HINTS: [Hint; PORT_COUNT] = [
    Hint {
        descriptor: 0,
        lower: 0.0,
        upper: 0.0,
    },
    Hint {
        descriptor: 0,
        lower: 0.0,
        upper: 0.0,
    },
    Hint {
        descriptor: HINT_BOUNDED_BELOW | HINT_INTEGER,
        lower: 0.0,
        upper: 0.0,
    },
    Hint {
        descriptor: HINT_TOGGLED,
        lower: 0.0,
        upper: 1.0,
    },
    // 1 once a voice is enrolled; 0 while the input passes through.
    Hint {
        descriptor: HINT_TOGGLED,
        lower: 0.0,
        upper: 1.0,
    },
    // On: the separator rests while no one speaks, for a denoiser placed before
    // the plugin. Off: it also works on the pauses, where it lowers the noise.
    Hint {
        descriptor: HINT_TOGGLED | HINT_DEFAULT_1,
        lower: 0.0,
        upper: 1.0,
    },
    Hint {
        descriptor: 0,
        lower: 0.0,
        upper: 0.0,
    },
    // How many samples `Input` lags `Raw`: the latency the denoiser between them
    // reports. Read once per activation.
    Hint {
        descriptor: HINT_BOUNDED_BELOW | HINT_BOUNDED_ABOVE | HINT_INTEGER | HINT_DEFAULT_MINIMUM,
        lower: 0.0,
        upper: MAX_LEAD as f32,
    },
    // Off. Above 0, with `Raw` connected, it attenuates the output by that many dB
    // while the detector hears no speech in `Raw`, and the separator rests;
    // whether it is on is read once per activation.
    Hint {
        descriptor: HINT_BOUNDED_BELOW | HINT_BOUNDED_ABOVE | HINT_DEFAULT_MINIMUM,
        lower: 0.0,
        upper: 80.0,
    },
    // Silero, read once per activation.
    Hint {
        descriptor: HINT_BOUNDED_BELOW | HINT_BOUNDED_ABOVE | HINT_INTEGER | HINT_DEFAULT_MINIMUM,
        lower: 0.0,
        upper: 1.0,
    },
    // 3, the normal level; read every run.
    Hint {
        descriptor: HINT_BOUNDED_BELOW | HINT_BOUNDED_ABOVE | HINT_INTEGER | HINT_DEFAULT_MIDDLE,
        lower: 1.0,
        upper: 5.0,
    },
    // Off. On: a frame in which the presence detector does not hear the enrolled
    // voice stops after the second block and comes out silent; read every run.
    Hint {
        descriptor: HINT_TOGGLED | HINT_DEFAULT_0,
        lower: 0.0,
        upper: 1.0,
    },
    // None. Above the minimum, the input joins the output at this level while the
    // presence detector hears the enrolled voice; read every run.
    Hint {
        descriptor: HINT_BOUNDED_BELOW | HINT_BOUNDED_ABOVE | HINT_DEFAULT_MINIMUM,
        lower: ORIGINAL_RANGE.0,
        upper: ORIGINAL_RANGE.1,
    },
];
const RAW_PORT: usize = 6;
const LEAD_PORT: usize = 7;
const DEPTH_PORT: usize = 8;
const DETECTOR_PORT: usize = 9;
const SENSITIVITY_PORT: usize = 10;
const ABSENT_PORT: usize = 11;
const ORIGINAL_PORT: usize = 12;
/// The ports of the plugins without `Raw`: the first ones of the table.
const MONO_PORTS: usize = RAW_PORT;

const fn descriptor(
    unique_id: c_ulong,
    label: &'static CStr,
    name: &'static CStr,
    port_count: usize,
) -> Descriptor {
    Descriptor {
        unique_id,
        label: label.as_ptr(),
        // Not HARD_RT_CAPABLE: the run that completes a hop runs the whole network.
        properties: 0,
        name: name.as_ptr(),
        maker: c"BigLinux".as_ptr(),
        copyright: c"MIT OR Apache-2.0; VoxLock weights Apache-2.0".as_ptr(),
        port_count: port_count as c_ulong,
        port_descriptors: PORTS.as_ptr(),
        port_names: NAMES.0.as_ptr(),
        port_range_hints: HINTS.as_ptr(),
        implementation_data: std::ptr::null_mut(),
        instantiate: Some(instantiate),
        connect_port: Some(connect),
        activate: Some(activate),
        run: Some(run),
        run_adding: None,
        set_run_adding_gain: None,
        deactivate: None,
        cleanup: Some(cleanup),
    }
}

/// The microphone's speaker, with the saved voice. One audio input, so hosts that
/// map channels to inputs (ffmpeg, mpv) run it on mono.
static DESC: Descriptor = descriptor(
    0x00B6_564C,
    c"voxlock_native",
    c"VoxLock native speaker isolation",
    MONO_PORTS,
);
/// As `voxlock_native`, gated by the voice gate on `Raw`.
static RAW_DESC: Descriptor = descriptor(
    0x00B6_564D,
    c"voxlock_native_raw",
    c"VoxLock native speaker isolation, gated on the raw microphone",
    PORT_COUNT,
);
/// The loudest voice of the first speech it hears in the audio, a recording or a
/// film (see `Enrollment`), kept for the
/// rest of the process and never saved.
static MEDIA_DESC: Descriptor = descriptor(
    0x00B6_564E,
    c"voxlock_native_media",
    c"VoxLock native speaker isolation, voice learned from the audio",
    MONO_PORTS,
);

#[cfg(test)]
#[path = "../../testdata/plugin_faults.rs"]
mod plugin_faults;

// Weak cache: share a live model, release it when the last instance is destroyed.
// Only instantiate and cleanup take this mutex.
static CACHE: Mutex<Option<(PathBuf, Weak<Model>)>> = Mutex::new(None);

/// Silero VAD over the 16 kHz input, in chunks: it opens the speech gate and
/// feeds the automatic enrollment.
struct Listener {
    detector: Box<Detector>,
    chunk: [f32; CHUNK],
    in_chunk: usize,
    gate: Hysteresis,
    /// The gate's decision after the last complete chunk.
    speech: bool,
    /// Speech handed to the enrollment so far.
    filled: usize,
}

struct Instance {
    model: Arc<Model>,
    enrollment: Arc<Enrollment>,
    worker: Option<JoinHandle<()>>,
    listener: Listener,
    /// The speech gate control, read at each run.
    gated: bool,
    /// The voice gate on `Raw`, and whether it runs: chosen at the first run after
    /// an activation, with the lead of `Input` behind `Raw`.
    voice_gate: VoiceGate,
    raw_gated: bool,
    lead: usize,
    /// The voice gate's gain on the last output sample.
    gain: f32,
    /// Whether the voice gate heard speech for the last output sample.
    speaking: bool,
    /// A word started: the mix fades to the input over [`FADE`], then back to
    /// the separated output over [`ONSET_FADE`].
    onset: bool,
    first_run: bool,
    /// 16 kHz input and 48 kHz output samples since the activation.
    low_at: i64,
    out_at: i64,
    stream: Stream,
    down: Down3,
    up: Up3,
    low: Vec<f32>,
    separated: Vec<f32>,
    from_separator: Vec<bool>,
    high: Vec<f32>,
    /// 48 kHz output not yet handed to the host: the resamplers work in 16 kHz
    /// samples, so a run can produce up to two samples ahead.
    queue: [f32; 2 * SLICE],
    /// Whether each queued sample stands for a separated one.
    queue_separated: [bool; 2 * SLICE],
    head: usize,
    len: usize,
    /// The 16 kHz separation flags, the newest in bit 0: `Up3` delays its input
    /// by `LPF_DELAY`, 32 samples at 16 kHz.
    flags: u64,
    /// The 48 kHz input, [`LATENCY`] samples late: what the plugin passes through
    /// while it does not separate, at full bandwidth.
    dry: Box<[f32; LATENCY]>,
    dry_at: usize,
    /// The separated output's share of the output, rising over [`ONSET_FADE`]
    /// samples and falling over [`FADE`].
    wet: f32,
    /// Whether the separator rests because the worker thread fell behind.
    behind: bool,
    /// Whether it rests for input overdue, from past [`BEHIND`] until caught up.
    overdue_rest: bool,
    /// Until when it rests because a separating run took longer than its audio,
    /// and how long the next such rest lasts.
    slow_until: Option<Instant>,
    backoff: Duration,
    /// Whether a deferred plugin's worker runs this instance.
    on_worker: bool,
    ports: [*mut f32; PORT_COUNT],
}

impl Instance {
    /// With `voice`, isolates it from the first sample; without, enrolls the first
    /// speech it hears and keeps that voice as `keep` says. With `threads`, it
    /// separates as for whole recordings.
    fn new(model: Arc<Model>, voice: Option<Voice>, keep: Keep, threads: Option<usize>) -> Self {
        let auto = voice.is_none();
        let enrollment = Arc::new(Enrollment {
            voice: OnceLock::new(),
            state: AtomicU8::new(if auto { COLLECTING } else { DONE }),
            stop: AtomicBool::new(false),
            speech: (0..if auto { ENROLL_LEN } else { 0 })
                .map(|_| AtomicU32::new(0))
                .collect(),
            keep,
        });
        // The separator first: a spawn that fails there leaves no enrollment
        // worker parked with nothing to stop it.
        let stream =
            threads.map_or_else(|| Stream::new(&model), |n| Stream::with_threads(&model, n));
        let mut worker = None;
        match voice {
            Some(v) => {
                let _ = enrollment.voice.set(v);
            }
            None => {
                let (m, e) = (Arc::clone(&model), Arc::clone(&enrollment));
                worker = Some(std::thread::spawn(move || e.worker(&m)));
            }
        }
        let listener = Listener {
            detector: Box::new(Detector::new(1024)),
            chunk: [0.0; CHUNK],
            in_chunk: 0,
            gate: Hysteresis::normal(),
            speech: false,
            filled: 0,
        };
        let low_max = SLICE / 3 + 1;
        Self {
            stream,
            model,
            enrollment,
            worker,
            listener,
            gated: true,
            voice_gate: VoiceGate::new(0.0, SLICE),
            raw_gated: false,
            lead: 0,
            gain: 0.0,
            speaking: false,
            onset: false,
            first_run: true,
            low_at: 0,
            out_at: 0,
            down: Down3::new(SLICE),
            up: Up3::new(low_max),
            low: Vec::with_capacity(low_max),
            separated: vec![0.0; low_max],
            from_separator: vec![false; low_max],
            high: Vec::with_capacity(3 * low_max),
            queue: [0.0; 2 * SLICE],
            queue_separated: [false; 2 * SLICE],
            head: 0,
            len: 0,
            flags: 0,
            dry: Box::new([0.0; LATENCY]),
            dry_at: 0,
            wet: 0.0,
            behind: false,
            overdue_rest: false,
            slow_until: None,
            backoff: FIRST_BACKOFF,
            on_worker: false,
            ports: [std::ptr::null_mut(); PORT_COUNT],
        }
    }

    fn reset(&mut self) {
        self.behind = false;
        self.overdue_rest = false;
        self.slow_until = None;
        self.backoff = FIRST_BACKOFF;
        self.stream.reset();
        self.down.reset();
        self.up.reset();
        self.head = 0;
        self.len = 0;
        self.flags = 0;
        self.dry.fill(0.0);
        self.dry_at = 0;
        self.wet = 0.0;
        self.voice_gate = VoiceGate::new(0.0, SLICE);
        self.raw_gated = false;
        self.gain = 0.0;
        self.speaking = false;
        self.onset = false;
        self.first_run = true;
        self.low_at = 0;
        self.out_at = 0;
        let l = &mut self.listener;
        l.detector.reset();
        l.in_chunk = 0;
        l.gate = Hysteresis::normal();
        l.speech = false;
        if self.enrollment.state.load(Ordering::Acquire) == COLLECTING {
            l.filled = 0;
        }
    }

    /// Hears `low[at..at + n]`, which ends at or before the end of a chunk: a
    /// complete chunk updates the gate and, while the enrollment collects, joins it
    /// if it is clear speech. With the speech gate off or gated by `Raw`, only the
    /// enrollment needs it.
    fn listen(&mut self, at: usize, n: usize) {
        let l = &mut self.listener;
        l.chunk[l.in_chunk..l.in_chunk + n].copy_from_slice(&self.low[at..at + n]);
        l.in_chunk += n;
        if l.in_chunk < CHUNK {
            return;
        }
        l.in_chunk = 0;
        let e = &self.enrollment;
        let collecting = e.state.load(Ordering::Acquire) == COLLECTING;
        if (self.raw_gated || !self.gated) && !collecting {
            return;
        }
        let p = l.detector.process(&l.chunk);
        l.speech = l.gate.step(p);
        if p < SPEECH || !collecting {
            return;
        }
        let take = CHUNK.min(ENROLL_LEN - l.filled);
        for (d, &v) in e.speech[l.filled..l.filled + take].iter().zip(&l.chunk) {
            d.store(v.to_bits(), Ordering::Relaxed);
        }
        l.filled += take;
        if l.filled == ENROLL_LEN {
            l.filled = 0;
            e.state.store(FULL, Ordering::Release);
            if let Some(w) = &self.worker {
                w.thread().unpark();
            }
        }
    }

    /// Rests the separator while `overdue` frames of input wait, from past
    /// [`BEHIND`] until the worker has caught up within one block.
    /// And while a rest for a slow run lasts at `now` (see [`Self::note_run`]).
    fn follow_backlog(&mut self, overdue: usize, now: Instant) {
        if overdue > BEHIND {
            self.overdue_rest = true;
        } else if overdue < plugin_deferred::WORK_BLOCK {
            self.overdue_rest = false;
        }
        self.behind = self.overdue_rest || self.slow_until.is_some_and(|until| now < until);
    }

    /// A run of `n` samples in `took`, `separated` when it ran the
    /// separator: slower than its audio, the CPU cannot keep up, and the
    /// separator rests from `now` for the backoff, which doubles up to
    /// [`MAX_BACKOFF`] while each next try is as slow; a separating run that
    /// keeps up starts it over. A run in a pause says nothing about the CPU.
    fn note_run(&mut self, took: Duration, n: usize, separated: bool, now: Instant) {
        if self.behind || !separated {
            return;
        }
        if took > Duration::from_secs_f64(n as f64 / 48_000.0) {
            self.slow_until = Some(now + self.backoff);
            self.backoff = (self.backoff * 2).min(MAX_BACKOFF);
            self.behind = true;
        } else {
            self.backoff = FIRST_BACKOFF;
        }
    }

    /// Which frames the segment `low[at..at + len]` completes are separated.
    fn decide(&self, at: usize, len: usize) -> Separate {
        if self.behind {
            Separate::Never
        } else if self.raw_gated {
            // The frames this segment completes stand for 16 kHz input
            // `start - 512..end - 384`, and 16 kHz input `i` for `Raw` sample
            // `3·i - LPF_DELAY - lead`.
            let start = self.low_at + at as i64;
            let raw = |i: i64| 3 * i - LPF_DELAY as i64 - self.lead as i64;
            let span = (raw(start - 512), raw(start + len as i64 - 384));
            if self.voice_gate.open_over(span.0, span.1) {
                Separate::Always
            } else {
                // Loud after the gain the gate applies now, as the denoiser's own
                // gate would have let it reach this plugin.
                Separate::Loud(LOUD / (self.gain * self.gain))
            }
        } else if !self.gated || self.listener.speech {
            Separate::Always
        } else {
            Separate::Loud(LOUD)
        }
    }

    /// Streams `low[r]` with the decision `which`.
    fn separate(&mut self, r: std::ops::Range<usize>, which: Separate) {
        let voice = self.enrollment.voice.get();
        let (x, y) = (&self.low[r.clone()], &mut self.separated[r.clone()]);
        let sep = &mut self.from_separator[r];
        self.stream.process(&self.model, voice, which, x, y, sep);
    }

    /// Processes `n` samples.
    ///
    /// # Safety
    /// The audio ports are connected to at least `n` samples, each connected
    /// control port to one.
    unsafe fn run(&mut self, n: usize) {
        // Timed on a deferred plugin's worker only: the host's audio thread
        // has no time to spare for a rest.
        let started = self
            .on_worker
            .then(|| (Instant::now(), self.stream.frames_separated()));
        let [input, output, latency, fault, isolating, gate, ..] = self.ports;
        let raw = self.ports[RAW_PORT];
        // A control's value; unconnected and non-finite both read as `None`.
        let control = |p: *mut f32| {
            // SAFETY: a connected control port points to one float.
            (!p.is_null())
                .then(|| unsafe { *p })
                .filter(|v| v.is_finite())
        };
        self.gated = control(gate).is_none_or(|v| v >= 0.5);
        self.stream
            .rest_absent(control(self.ports[ABSENT_PORT]).is_some_and(|v| v >= 0.5));
        let original = control(self.ports[ORIGINAL_PORT])
            .filter(|&v| v > ORIGINAL_RANGE.0)
            .map_or(0.0, |v| 10f32.powf(v.min(ORIGINAL_RANGE.1) / 20.0));
        self.stream.keep_original(original);
        let depth = control(self.ports[DEPTH_PORT]).map_or(0.0, |v| v.max(0.0));
        // Read once, so a live control change never moves the gate against the output.
        if self.first_run && n > 0 {
            self.raw_gated = !raw.is_null() && depth > 0.0;
            self.lead = control(self.ports[LEAD_PORT])
                .map_or(0.0, |v| v.clamp(0.0, MAX_LEAD as f32).round())
                as usize;
            let firered = control(self.ports[DETECTOR_PORT]).is_some_and(|v| v >= 0.5);
            self.voice_gate.use_firered(firered);
            self.first_run = false;
        }
        if self.raw_gated {
            self.voice_gate.set_depth(depth);
            if let Some(level) = control(self.ports[SENSITIVITY_PORT]) {
                self.voice_gate
                    .set_sensitivity(level.round().clamp(1.0, 5.0) as u8);
            }
        }
        for start in (0..n).step_by(SLICE) {
            // SAFETY: the host connects audio buffers of at least `n` samples;
            // `raw` is only offset when connected.
            let (x, y) = unsafe { (input.add(start), output.add(start)) };
            let r = if raw.is_null() {
                raw
            } else {
                // SAFETY: as above, for the connected `Raw`.
                unsafe { raw.add(start) }
            };
            self.slice(x, r, y, SLICE.min(n - start));
        }
        if let Some((started, frames)) = started {
            let separated = self.stream.frames_separated() > frames;
            self.note_run(started.elapsed(), n, separated, Instant::now());
        }
        let isolating_now = f32::from(u8::from(
            self.enrollment.voice.get().is_some() && !self.behind,
        ));
        for (port, value) in [
            (latency, LATENCY as f32),
            (fault, 0.0),
            (isolating, isolating_now),
        ] {
            if !port.is_null() {
                // SAFETY: connected control ports point to one float each.
                unsafe { *port = value };
            }
        }
    }

    /// Up to [`SLICE`] samples from `input`, and `raw` if it is connected, to
    /// `output`, which may be either.
    fn slice(&mut self, input: *const f32, raw: *const f32, output: *mut f32, n: usize) {
        let read = |p: *const f32| -> [f32; SLICE] {
            let mut x = [0.0f32; SLICE];
            for (k, s) in x[..n].iter_mut().enumerate() {
                // SAFETY: the caller passes buffers of at least `n` samples.
                *s = input_sample(unsafe { p.add(k).read() });
            }
            x
        };
        let x = read(input);
        if self.raw_gated {
            // A host may disconnect `Raw` after the run that chose the gate: the
            // gate then hears silence, which keeps its timeline beside the output's.
            let heard = if raw.is_null() {
                [0.0; SLICE]
            } else {
                read(raw)
            };
            self.voice_gate.feed(&heard[..n]);
        }
        self.down.process(&x[..n], &mut self.low);
        let m = self.low.len();
        // Decided up to each chunk's end, so the decision a hop is separated by, the
        // one after the chunk before its own, does not depend on the block size; a
        // run of one decision goes to the stream at once, so that it batches frames.
        let (mut at, mut start) = (0, 0);
        let mut which = None;
        while at < m {
            let len = (CHUNK - self.listener.in_chunk).min(m - at);
            let next = self.decide(at, len);
            if let Some(w) = which.filter(|&w| w != next) {
                self.separate(start..at, w);
                start = at;
            }
            which = Some(next);
            self.listen(at, len);
            at += len;
        }
        if let Some(w) = which {
            self.separate(start..m, w);
        }
        self.low_at += m as i64;
        #[cfg(test)]
        plugin_faults::hit(&mut self.separated[..m]);
        if !self.separated[..m].iter().all(|v| v.is_finite()) {
            // A poisoned separator starts over, and the output fades to the input.
            self.stream.reset();
            self.separated[..m].fill(0.0);
            self.from_separator[..m].fill(false);
        }
        self.up.process(&self.separated[..m], &mut self.high);
        for (j, three) in self.high.as_chunks::<3>().0.iter().enumerate() {
            self.flags = (self.flags << 1) | u64::from(self.from_separator[j]);
            let separated = self.flags >> (LPF_DELAY / 3) & 1 == 1;
            for &v in three {
                let at = (self.head + self.len) % self.queue.len();
                (self.queue[at], self.queue_separated[at]) = (v, separated);
                self.len += 1;
            }
        }
        for k in 0..n {
            let dry = std::mem::replace(&mut self.dry[self.dry_at], x[k]);
            self.dry_at = (self.dry_at + 1) % LATENCY;
            // Output `out_at` stands for `Raw` sample `out_at - lead - LATENCY`.
            let heard_at = self.out_at - (self.lead + LATENCY) as i64;
            if self.raw_gated {
                let speaking = self.voice_gate.open_over(heard_at, heard_at);
                // A word's start fades in from the input: what is left of the
                // separated mix goes first, in a fade, never in one sample.
                if speaking && !self.speaking {
                    self.onset = true;
                }
                self.speaking = speaking;
            }
            let target = if self.queue_separated[self.head] && !self.onset {
                1.0
            } else {
                0.0
            };
            let step = (target - self.wet).clamp(-1.0 / FADE, 1.0 / ONSET_FADE);
            self.wet = (self.wet + step).clamp(0.0, 1.0);
            if self.wet == 0.0 {
                self.onset = false;
            }
            let mut v = self.wet * self.queue[self.head] + (1.0 - self.wet) * dry;
            if self.raw_gated {
                self.gain = self.voice_gate.gain(heard_at);
                v *= self.gain;
            }
            self.out_at += 1;
            self.head = (self.head + 1) % self.queue.len();
            self.len -= 1;
            // SAFETY: as above.
            unsafe { output.add(k).write(v) };
        }
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        if let Some(w) = self.worker.take() {
            self.enrollment.stop.store(true, Ordering::Release);
            w.thread().unpark();
            let _ = w.join();
        }
    }
}

/// The model file, given the value of `VOXLOCK_NATIVE_MODEL`.
fn model_path(model: Option<OsString>) -> PathBuf {
    model.map_or_else(
        || "/usr/share/voxlock-native/model.safetensors".into(),
        PathBuf::from,
    )
}

/// The value of `VOXLOCK_NATIVE_THREADS`, 1 to 32 threads as for whole
/// recordings: for a converter, never live audio. Unset, the live two.
fn threads(value: Option<&OsStr>) -> Result<Option<usize>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    value
        .to_str()
        .and_then(|v| v.parse().ok())
        .filter(|n| (1..=32).contains(n))
        .map(Some)
        .ok_or_else(|| format!("VOXLOCK_NATIVE_THREADS must be 1 to 32, not {value:?}"))
}

impl Instance {
    /// The instance a host asks for at `rate`, `media` for `voxlock_native_media`,
    /// with the settings `env` reads from the environment, or why there is none.
    fn open(
        media: bool,
        rate: c_ulong,
        env: impl Fn(&str) -> Option<OsString>,
    ) -> Result<Self, String> {
        if rate != 48000 {
            return Err(format!("the plugin runs at 48000 Hz, not {rate}"));
        }
        let path = model_path(env("VOXLOCK_NATIVE_MODEL"));
        let mut cache = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
        let cached = cache
            .as_ref()
            .filter(|(p, _)| p == &path)
            .and_then(|(_, weak)| weak.upgrade());
        let model = match cached {
            Some(m) => m,
            None => {
                let m = Arc::new(Model::load(&path)?);
                *cache = Some((path, Arc::downgrade(&m)));
                m
            }
        };
        drop(cache);
        let threads = threads(env("VOXLOCK_NATIVE_THREADS").as_deref())?;
        let source = if media {
            let learned = LEARNED
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            learned.map_or(VoiceSource::Heard(Keep::Process), VoiceSource::File)
        } else {
            voice_source(
                env("VOXLOCK_NATIVE_VOICE"),
                env("XDG_DATA_HOME"),
                env("HOME"),
            )?
        };
        Ok(match source {
            VoiceSource::File(sample) => {
                let voice = model.enroll(&sample)?;
                Self::new(model, Some(voice), Keep::Nowhere, threads)
            }
            VoiceSource::Heard(keep) => Self::new(model, None, keep, threads),
        })
    }
}

unsafe extern "C" fn instantiate(desc: *const Descriptor, rate: c_ulong) -> *mut c_void {
    // SAFETY: the host passes one of this library's static descriptors, whose
    // label is a static C string.
    let label = unsafe { desc.as_ref() }.map_or(c"unknown", |d| unsafe { CStr::from_ptr(d.label) });
    plugin_guard::instantiate(label, || {
        let media = std::ptr::eq(desc, &MEDIA_DESC);
        let refused = match Instance::open(media, rate, |key| std::env::var_os(key)) {
            Ok(instance) => return Some(instance),
            Err(reason) => reason,
        };
        // The reason quotes paths and tensor names from outside, whose control
        // characters must neither reach a terminal nor start a line of their own.
        let line: String = refused
            .chars()
            .map(|c| if c.is_control() { '?' } else { c })
            .collect();
        let _ = writeln!(std::io::stderr(), "{}: {line}", label.to_string_lossy());
        None
    })
}

/// The instance behind a handle from `instantiate`.
///
/// # Safety
/// `h` is null or a live handle from `instantiate`, not used concurrently (LADSPA
/// 1.1 instance contract).
unsafe fn instance<'a>(h: *mut c_void) -> Option<&'a mut Guarded<Instance>> {
    // SAFETY: the caller's contract.
    unsafe { plugin_guard::instance(h) }
}

unsafe extern "C" fn connect(h: *mut c_void, p: c_ulong, data: *mut f32) {
    // SAFETY: the host passes null or a handle from instantiate().
    if let Some(i) = unsafe { instance(h) }
        && let Some(port) = i.plugin().ports.get_mut(p as usize)
    {
        *port = data;
    }
}

unsafe extern "C" fn activate(h: *mut c_void) {
    // SAFETY: the host passes null or a handle from instantiate().
    if let Some(i) = unsafe { instance(h) } {
        i.activate(Instance::reset);
    }
}

unsafe extern "C" fn run(h: *mut c_void, n: c_ulong) {
    // SAFETY: the host passes null or a handle from instantiate().
    let Some(i) = (unsafe { instance(h) }) else {
        return;
    };
    let [input, output, latency, fault, isolating, ..] = i.plugin().ports;
    if input.is_null() || output.is_null() {
        return;
    }
    let n = n as usize;
    i.run(
        // SAFETY: the host connects audio buffers of at least `n` samples and
        // control ports of one float.
        |i| unsafe { i.run(n) },
        |_| {
            // SAFETY: as above.
            unsafe { plugin_guard::pass_through(input, output, n) };
            for (port, value) in [(latency, 0.0), (fault, 1.0), (isolating, 0.0)] {
                if !port.is_null() {
                    // SAFETY: as above.
                    unsafe { *port = value };
                }
            }
        },
    );
}

unsafe extern "C" fn cleanup(h: *mut c_void) {
    // SAFETY: the host calls cleanup once and never uses the handle afterwards.
    unsafe { plugin_guard::cleanup::<Instance>(h) };
    no_unwind((), || {
        let mut cache = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
        if cache.as_ref().is_some_and(|(_, w)| w.strong_count() == 0) {
            *cache = None;
        }
    });
}

/// The first rest after a separating run slower than its audio, and the longest.
const FIRST_BACKOFF: Duration = Duration::from_secs(2);
const MAX_BACKOFF: Duration = Duration::from_secs(16);

/// Frames of input a worker thread may leave overdue before the separator
/// rests, 60 ms: by then the worker's slack is spent and the output breaks up.
const BEHIND: usize = 2880;

/// Called by a deferred plugin's worker before each run: the separator may
/// ask RTKit's broker there, and rests while `overdue` frames of input wait.
///
/// # Safety
/// `h` is a live handle from `instantiate`, used by the calling worker alone.
unsafe fn before_run(h: *mut c_void, overdue: usize) {
    // SAFETY: the caller's contract.
    if let Some(guarded) = unsafe { instance(h) } {
        let instance = guarded.plugin();
        if !instance.on_worker {
            instance.on_worker = true;
            instance.stream.allow_blocking();
        }
        instance.follow_backlog(overdue, Instant::now());
    }
}

/// Worker blocks of 10 ms in each run on the worker thread: the separator
/// batches a run's frames and costs less per second in runs of 40 ms
/// (docs/voxlock.md), for 30 ms more delay.
const LEAST_BLOCKS: usize = 4;

/// LADSPA host entry point: the three plugins on the host's thread, then the
/// two capture plugins as `plugin_deferred` runs them, on a worker thread
/// behind elastic queues, their inputs' delayed copies appended.
#[unsafe(no_mangle)]
pub extern "C" fn ladspa_descriptor(index: c_ulong) -> *const Descriptor {
    static DEFERRED: [OnceLock<plugin_deferred::Deferred>; 2] = [const { OnceLock::new() }; 2];
    let (inner, label, id): (&'static Descriptor, &'static CStr, c_ulong) = match index {
        0 => return &raw const DESC,
        1 => return &raw const RAW_DESC,
        2 => return &raw const MEDIA_DESC,
        3 => (&DESC, c"voxlock_native_deferred", 0x00B6_564F),
        4 => (&RAW_DESC, c"voxlock_native_raw_deferred", 0x00B6_5650),
        _ => return std::ptr::null(),
    };
    // SAFETY: `Descriptor` has LADSPA 1.1's layout, `plugin_deferred`'s too,
    // and `inner` is static.
    let inner = unsafe { &*std::ptr::from_ref(inner).cast::<plugin_deferred::Descriptor>() };
    DEFERRED[index as usize - 3]
        .get_or_init(|| {
            let pacing = plugin_deferred::Pacing {
                least_blocks: LEAST_BLOCKS,
                compute_blocks: 1,
                most_blocks: plugin_deferred::BATCH_BLOCKS,
                before_run: Some(before_run),
            };
            // SAFETY: this library's own LADSPA descriptor, static, and
            // `before_run` takes the handles its `instantiate` makes.
            unsafe { plugin_deferred::wrap(inner, label, id, pacing) }
        })
        .descriptor()
        .cast()
}

#[cfg(test)]
mod tests {
    use super::plugin_faults::{self, Plugin};
    use super::*;
    use crate::VOICE_LEN;
    use crate::tests::{private_dir, skipped, synthetic_model, synthetic_speech};
    use crate::voice_source::{read_voice, save_voice};
    use std::path::Path;

    /// Hosts get the three plugins on their own thread, then the two capture
    /// plugins deferred, each audio input's delayed copy appended.
    #[test]
    fn deferred_plugins_follow_host_ones() {
        let published = |index| {
            // SAFETY: the entry point hands out static descriptors.
            let desc = unsafe { &*ladspa_descriptor(index) };
            // SAFETY: as above, `port_count` names.
            let (label, last) = unsafe {
                (
                    CStr::from_ptr(desc.label),
                    CStr::from_ptr(*desc.port_names.add(desc.port_count as usize - 1)),
                )
            };
            (label.to_owned(), desc.port_count as usize, last.to_owned())
        };
        for (index, desc) in [&DESC, &RAW_DESC, &MEDIA_DESC].into_iter().enumerate() {
            assert!(std::ptr::eq(ladspa_descriptor(index as c_ulong), desc));
        }
        let deferred =
            |label: &CStr, ports, last: &CStr| (label.to_owned(), ports, last.to_owned());
        assert_eq!(
            published(3),
            deferred(
                c"voxlock_native_deferred",
                MONO_PORTS + 1,
                c"Input (delayed)"
            )
        );
        assert_eq!(
            published(4),
            deferred(
                c"voxlock_native_raw_deferred",
                PORT_COUNT + 2,
                c"Raw (delayed)"
            )
        );
        assert!(ladspa_descriptor(5).is_null());
    }

    const LATENCY_PORT: usize = 2;
    const FAULT_PORT: usize = 3;
    const ISOLATING_PORT: usize = 4;
    const GATE_PORT: usize = 5;

    /// Runs `input` through `instance` in blocks of `block`, input and output in
    /// one buffer as hosts may pass them; returns the output and the latency,
    /// fault and isolating ports.
    fn run_plugin(instance: Instance, input: &[f32], block: usize) -> (Vec<f32>, [f32; 3]) {
        let h = plugin_guard::instantiate(c"voxlock_native", || Some(instance));
        let mut ports = [-1.0f32; 3];
        let mut buf = vec![0.0f32; block];
        let mut out = Vec::with_capacity(input.len());
        // SAFETY: `h` is live until cleanup below, and every connected buffer
        // outlives the runs.
        unsafe {
            for (k, port) in [LATENCY_PORT, FAULT_PORT, ISOLATING_PORT]
                .into_iter()
                .enumerate()
            {
                connect(h, port as c_ulong, &raw mut ports[k]);
            }
            connect(h, 0, buf.as_mut_ptr());
            connect(h, 1, buf.as_mut_ptr());
            activate(h);
            for piece in input.chunks(block) {
                buf[..piece.len()].copy_from_slice(piece);
                run(h, piece.len() as c_ulong);
                out.extend_from_slice(&buf[..piece.len()]);
            }
            cleanup(h);
        }
        (out, ports)
    }

    /// Tones below the resamplers' cutoff at 48 kHz.
    fn tones(len: usize) -> Vec<f32> {
        (0..len)
            .map(|n| {
                let t = n as f32 / 48000.0;
                [(300.0, 0.3), (1170.0, 0.2), (2930.0, 0.1), (5100.0, 0.05)]
                    .iter()
                    .map(|&(f, a)| a * (std::f32::consts::TAU * f * t).sin())
                    .sum()
            })
            .collect()
    }

    fn with_voice() -> Instance {
        let model = Arc::new(synthetic_model());
        let voice = model.enroll(&synthetic_speech(VOICE_LEN)).unwrap();
        Instance::new(model, Some(voice), Keep::Nowhere, None)
    }

    /// An instance without a voice that never enrolls one: the input passes through.
    fn passing() -> Instance {
        let instance = Instance::new(Arc::new(synthetic_model()), None, Keep::Nowhere, None);
        instance.enrollment.state.store(DONE, Ordering::Release);
        instance
    }

    /// VoxLock with the test model and a voice, which the plugin's `instantiate`
    /// would read from files.
    fn plugin() -> Plugin {
        Plugin {
            descriptor: (&raw const DESC).cast(),
            instantiate: Some(|| {
                plugin_guard::instantiate(c"voxlock_native", || Some(with_voice()))
            }),
            controls: &[],
            env: &[],
            recovery_blocks: 10,
        }
    }

    #[test]
    fn panic_in_run_passes_input_through() {
        if skipped() {
            return;
        }
        plugin_faults::panic_passes_input_through(
            &plugin(),
            concat!(module_path!(), "::panic_in_run_passes_input_through"),
        );
    }

    #[test]
    fn hostile_input_stays_finite() {
        if skipped() {
            return;
        }
        plugin_faults::hostile_input_stays_finite(
            &plugin(),
            concat!(module_path!(), "::hostile_input_stays_finite"),
        );
    }

    #[test]
    fn poisoned_state_recovers() {
        if skipped() {
            return;
        }
        plugin_faults::poisoned_state_recovers(
            &plugin(),
            concat!(module_path!(), "::poisoned_state_recovers"),
        );
    }

    /// The test speech, 48 kHz, repeated `times`.
    fn speech(times: usize) -> Vec<f32> {
        crate::tests::recorded_speech().repeat(times)
    }

    // Without a voice the output is the full-band input, `LATENCY` samples late.
    #[test]
    fn passthrough_reports_its_latency() {
        if skipped() {
            return;
        }
        let x = tones(24000);
        let (y, ports) = run_plugin(passing(), &x, 480);
        assert_eq!(ports, [LATENCY as f32, 0.0, 0.0]);
        assert_eq!(&y[LATENCY..], &x[..x.len() - LATENCY]);
    }

    // The 16 kHz round trip the separated output takes is `LATENCY` late too, so
    // the cross-fade joins aligned signals: its best match, and a close one.
    #[test]
    fn round_trip_has_the_same_latency() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let x = tones(24000);
        let (mut down, mut up, mut stream) =
            (Down3::new(x.len()), Up3::new(x.len()), Stream::new(&model));
        let (mut low, mut y) = (Vec::new(), Vec::new());
        down.process(&x, &mut low);
        let (mut mid, mut sep) = (vec![0.0; low.len()], vec![false; low.len()]);
        stream.process(&model, None, Separate::Always, &low, &mut mid, &mut sep);
        up.process(&mid, &mut y);
        let err = |lag: usize| -> f32 {
            let (a, b) = (&x[4000..x.len() - lag], &y[4000 + lag..x.len()]);
            let e: f32 = a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum();
            e / a.iter().map(|v| v * v).sum::<f32>()
        };
        let best = (0..3000)
            .min_by(|&a, &b| err(a).total_cmp(&err(b)))
            .unwrap();
        assert_eq!(best, LATENCY);
        assert!(err(LATENCY) < 1e-4, "{}", err(LATENCY));
    }

    #[test]
    fn output_ignores_block_size() {
        if skipped() {
            return;
        }
        let x = speech(1);
        let (want, ports) = run_plugin(with_voice(), &x, 480);
        assert_eq!(ports, [LATENCY as f32, 0.0, 1.0]);
        for block in [1, 7, 4096] {
            assert_eq!(run_plugin(with_voice(), &x, block).0, want, "block {block}");
        }
    }

    /// Runs all of `buf` in varying blocks; returns the heap calls it made.
    ///
    /// # Safety
    /// `h` must be a live instance.
    unsafe fn heap_calls_running(h: *mut c_void, buf: &mut [f32]) -> usize {
        let len = buf.len();
        crate::heap_calls::heap_calls(|| {
            let mut start = 0;
            for block in [1, 7, 480, 4096].into_iter().cycle() {
                let piece = &mut buf[start..(start + block).min(len)];
                // SAFETY: `h` is live, and `piece` outlives the run.
                unsafe {
                    connect(h, 0, piece.as_mut_ptr());
                    connect(h, 1, piece.as_mut_ptr());
                    run(h, piece.len() as c_ulong);
                }
                start += piece.len();
                if start == len {
                    break;
                }
            }
        })
    }

    // The control takes effect while the plugin runs, up to its limit, and mixes in
    // the input as late as the separated voice.
    #[test]
    fn original_follows_its_control() {
        if skipped() {
            return;
        }
        let x = tones(96_000);
        let half = x.len() / 2;
        let run = |later: f32| {
            let mut instance = with_voice();
            instance.stream.script_presence(|_| true);
            let mut buf = x.clone();
            let (first, second) = buf.split_at_mut(half);
            for (part, share) in [(first, -40.0), (second, later)] {
                let mut original: f32 = share;
                instance.ports[ORIGINAL_PORT] = &raw mut original;
                instance.ports[0] = part.as_mut_ptr();
                instance.ports[1] = part.as_mut_ptr();
                // SAFETY: the connected buffers hold the samples and outlive the run.
                unsafe { instance.run(part.len()) };
            }
            buf
        };
        let without = run(-40.0);
        for (level, share) in [(-20.0, 0.1), (0.0, 0.354_813)] {
            let with = run(level);
            assert_eq!(with[..half], without[..half]);
            for i in half + 2 * LATENCY..x.len() {
                let want = (1.0 - share) * without[i] + share * x[i - LATENCY];
                assert!((with[i] - want).abs() < 5e-3, "sample {i} at {level} dB");
            }
        }
    }

    // Isolating, collecting speech, handing it to the worker and isolating the
    // voice it enrolled all stay off the heap.
    #[test]
    fn run_never_allocates() {
        if skipped() {
            return;
        }
        for (instance, mut rest_absent, mut original) in [
            (with_voice(), 1.0, -20.0),
            (
                Instance::new(Arc::new(synthetic_model()), None, Keep::Nowhere, None),
                0.0,
                -40.0,
            ),
        ] {
            let h = plugin_guard::instantiate(c"voxlock_native", || Some(instance));
            let mut ports = [0.0f32; 3];
            // SAFETY: `h` is live until cleanup below, and every connected buffer
            // outlives the runs; input and output share one buffer, as hosts may.
            unsafe {
                for (k, port) in [LATENCY_PORT, FAULT_PORT, ISOLATING_PORT]
                    .into_iter()
                    .enumerate()
                {
                    connect(h, port as c_ulong, &raw mut ports[k]);
                }
                connect(h, ABSENT_PORT as c_ulong, &raw mut rest_absent);
                connect(h, ORIGINAL_PORT as c_ulong, &raw mut original);
                activate(h);
                assert_eq!(heap_calls_running(h, &mut speech(4)), 0);
                let enrollment = Arc::clone(&super::instance(h).unwrap().plugin().enrollment);
                while enrollment.voice.get().is_none() {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                assert_eq!(heap_calls_running(h, &mut speech(1)), 0);
                assert_eq!(ports[1..], [0.0, 1.0]);
                cleanup(h);
            }
        }
    }

    // Without a voice file the plugin enrolls the speech it hears, isolates it,
    // and saves the 3 s it enrolled, readable by its owner only.
    #[test]
    fn enrolls_from_speech_and_saves_it() {
        if skipped() {
            return;
        }
        use std::os::unix::fs::PermissionsExt;
        let dir = private_dir("enroll");
        let path = dir.join("voxlock-native/voice.f32");
        let instance = Instance::new(
            Arc::new(synthetic_model()),
            None,
            Keep::File(path.clone()),
            None,
        );
        let enrollment = Arc::clone(&instance.enrollment);
        let h = plugin_guard::instantiate(c"voxlock_native", || Some(instance));
        let mut isolating = -1.0f32;
        let mut buf = speech(4);
        // SAFETY: `h` is live until cleanup below, and every connected buffer
        // outlives the runs.
        unsafe {
            connect(h, ISOLATING_PORT as c_ulong, &raw mut isolating);
            connect(h, 0, buf.as_mut_ptr());
            connect(h, 1, buf.as_mut_ptr());
            activate(h);
            run(h, 480);
            assert_eq!(isolating, 0.0);
            run(h, buf.len() as c_ulong);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while enrollment.voice.get().is_none() {
                if std::time::Instant::now() > deadline {
                    cleanup(h);
                    let _ = std::fs::remove_dir_all(&dir);
                    panic!("no voice enrolled in 30 s");
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            run(h, 480);
            assert_eq!(isolating, 1.0);
            // Joins the worker, which saves the voice once it has set it.
            cleanup(h);
        }
        let saved = read_voice(&path).unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!((saved.len(), mode & 0o777), (VOICE_LEN, 0o600));
    }

    // A host that gets no instance finds the reason on stderr, once and on one
    // line, whatever the model's path holds. The child is this test, alone, with
    // the environment a host would have.
    #[test]
    fn instantiate_reports_refusal_once() {
        const CHILD: &str = "VOXLOCK_TEST_REFUSAL";
        if std::env::var_os(CHILD).is_some() {
            // SAFETY: a static descriptor, as a host passes it.
            assert!(unsafe { instantiate(&DESC, 48000) }.is_null());
            return;
        }
        let test = concat!(module_path!(), "::instantiate_reports_refusal_once");
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([test.split_once("::").unwrap().1, "--exact"])
            .env(CHILD, "1")
            .env(
                "VOXLOCK_NATIVE_MODEL",
                "/nonexistent/vox\u{1b}[2Jlock\nvoxlock_native: forged",
            )
            .output()
            .unwrap();
        assert!(child.status.success());
        let stderr = String::from_utf8_lossy(&child.stderr);
        let lines: Vec<&str> = stderr
            .lines()
            .filter(|line| line.contains("voxlock_native"))
            .collect();
        let [line] = lines[..] else {
            panic!("{stderr:?}");
        };
        assert!(line.starts_with("voxlock_native: "), "{line:?}");
        assert!(line.contains("/nonexistent/vox") && !line.contains('\u{1b}'));
    }

    // Each refusal names the setting or the file at fault. The cache holds the
    // model, as it does for a second instance, so its file is never read.
    #[test]
    fn refusals_name_their_cause() {
        if skipped() {
            return;
        }
        let model = Arc::new(synthetic_model());
        *CACHE.lock().unwrap() = Some(("/voxlock-test/model".into(), Arc::downgrade(&model)));
        let dir = private_dir("refusals");
        let [speech, silent, missing] =
            ["speech.f32", "silent.f32", "missing.f32"].map(|f| dir.join(f));
        save_voice(&speech, &synthetic_speech(VOICE_LEN)).unwrap();
        save_voice(&silent, &[0.0; VOICE_LEN]).unwrap();
        let open = |rate, settings: &[(&str, &OsStr)]| {
            let env = |key: &str| {
                let cached = ("VOXLOCK_NATIVE_MODEL", OsStr::new("/voxlock-test/model"));
                let mut all = settings.iter().chain([&cached]);
                all.find(|(k, _)| *k == key).map(|(_, v)| v.into())
            };
            Instance::open(false, rate, env).map(drop)
        };
        assert_eq!(
            open(48000, &[("VOXLOCK_NATIVE_VOICE", speech.as_os_str())]),
            Ok(())
        );
        for (rate, settings, fact) in [
            (44100, vec![], "44100"),
            (
                48000,
                vec![("VOXLOCK_NATIVE_MODEL", OsStr::new("/voxlock-test/none"))],
                "/voxlock-test/none",
            ),
            (
                48000,
                vec![("VOXLOCK_NATIVE_THREADS", OsStr::new("0"))],
                "VOXLOCK_NATIVE_THREADS",
            ),
            (
                48000,
                vec![("VOXLOCK_NATIVE_VOICE", missing.as_os_str())],
                "missing.f32",
            ),
            (
                48000,
                vec![("VOXLOCK_NATIVE_VOICE", silent.as_os_str())],
                "silent",
            ),
        ] {
            let reason = open(rate, &settings).unwrap_err();
            assert!(reason.contains(fact), "{reason}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn threads_take_1_to_32() {
        use std::os::unix::ffi::OsStrExt;
        assert_eq!(threads(None), Ok(None));
        for (value, count) in [("1", 1), ("8", 8), ("32", 32)] {
            assert_eq!(threads(Some(OsStr::new(value))), Ok(Some(count)));
        }
        for value in [&b""[..], b"0", b"33", b"-1", b"two", b" 2", b"2\xff"] {
            let value = OsStr::from_bytes(value);
            assert!(threads(Some(value)).is_err(), "{value:?}");
        }
    }

    #[test]
    fn model_path_keeps_non_utf8() {
        use std::os::unix::ffi::OsStrExt;
        let named = OsStr::from_bytes(b"/models/vox\xfflock");
        assert_eq!(model_path(Some(named.into())), Path::new(named));
    }

    // The media plugin keeps the voice it learned for the next instance in the
    // process, which the host makes on a seek.
    #[test]
    fn learned_voice_outlives_its_instance() {
        if skipped() {
            return;
        }
        let instance = Instance::new(Arc::new(synthetic_model()), None, Keep::Process, None);
        let h = plugin_guard::instantiate(c"voxlock_native", || Some(instance));
        let mut buf = speech(4);
        // SAFETY: `h` is live until cleanup below, and every connected buffer
        // outlives the runs.
        unsafe {
            connect(h, 0, buf.as_mut_ptr());
            connect(h, 1, buf.as_mut_ptr());
            activate(h);
            run(h, buf.len() as c_ulong);
            let enrollment = Arc::clone(&super::instance(h).unwrap().plugin().enrollment);
            while enrollment.state.load(Ordering::Acquire) != DONE {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            cleanup(h);
        }
        let learned = LEARNED.lock().unwrap().clone().unwrap();
        assert_eq!(learned.len(), VOICE_LEN);
    }

    // With the gate on, the separator rests through silence and starts again on
    // speech; off, it runs throughout.
    #[test]
    fn gate_rests_without_speech() {
        if skipped() {
            return;
        }
        let mut input = speech(1);
        let talk = input.len();
        input.resize(talk + 3 * 48000, 0.0);
        input.extend(speech(1));
        for (gate, rests) in [(1.0f32, true), (0.0, false)] {
            let h = plugin_guard::instantiate(c"voxlock_native", || Some(with_voice()));
            let mut gate = gate;
            let mut buf = input.clone();
            // SAFETY: `h` is live until cleanup below, and every connected buffer
            // outlives the runs.
            unsafe {
                connect(h, GATE_PORT as c_ulong, &raw mut gate);
                activate(h);
                let mut at = 0;
                for (len, separating, part) in [
                    (talk, true, "speech"),
                    (3 * 48000, !rests, "silence"),
                    (talk, true, "speech again"),
                ] {
                    let piece = buf[at..at + len].as_mut_ptr();
                    connect(h, 0, piece);
                    connect(h, 1, piece);
                    run(h, len as c_ulong);
                    let stream = &super::instance(h).unwrap().plugin().stream;
                    assert_eq!(stream.separating(), separating, "gate {gate}, {part}");
                    at += len;
                }
                cleanup(h);
            }
        }
    }

    /// A worker more than [`BEHIND`] late rests the separator until it has
    /// caught up within one block, not as soon as it is back under.
    #[test]
    fn worker_behind_rests_separator() {
        if skipped() {
            return;
        }
        let mut instance = with_voice();
        let block = plugin_deferred::WORK_BLOCK;
        for (backlog, rests) in [
            (0, false),
            (BEHIND + 1, true),
            (BEHIND, true),
            (block, true),
            (block - 1, false),
        ] {
            instance.follow_backlog(backlog, Instant::now());
            let never = instance.decide(0, 1) == Separate::Never;
            assert_eq!(never, rests, "backlog {backlog}");
        }
    }

    /// A separating run slower than its audio rests the separator for 2 s, a
    /// next try as slow for 4, and a run that keeps up starts the backoff over.
    #[test]
    fn slow_run_rests_with_backoff() {
        if skipped() {
            return;
        }
        let mut instance = with_voice();
        let t = Instant::now();
        let s = Duration::from_secs;
        let (slow, fast, n) = (Duration::from_millis(100), Duration::from_millis(10), 1920);
        let rests_at = |i: &mut Instance, at: Instant| {
            i.follow_backlog(0, at);
            i.behind
        };
        assert!(!rests_at(&mut instance, t));
        instance.note_run(slow, n, true, t);
        assert!(rests_at(&mut instance, t + s(1)));
        assert!(!rests_at(&mut instance, t + s(2)), "tried again after 2 s");
        instance.note_run(slow, n, true, t + s(2));
        assert!(
            rests_at(&mut instance, t + s(5)),
            "the second rest lasts 4 s"
        );
        assert!(!rests_at(&mut instance, t + s(6)));
        // A pause in the speech: the run separates nothing and keeps up.
        instance.note_run(fast, n, false, t + s(6));
        instance.note_run(slow, n, true, t + s(7));
        assert!(
            rests_at(&mut instance, t + s(14)),
            "the third rest lasts 8 s, a pause between"
        );
        assert!(!rests_at(&mut instance, t + s(15)));
        instance.note_run(fast, n, true, t + s(15));
        instance.note_run(slow, n, true, t + s(16));
        assert!(
            !rests_at(&mut instance, t + s(18)),
            "a fast separating run started the backoff over"
        );
    }

    /// Runs `main` through `instance` with `raw` on `Raw`, both in blocks of
    /// `block`, and `controls` connected; returns the output.
    fn run_with_raw(
        instance: Instance,
        main: &[f32],
        raw: &[f32],
        controls: &[(usize, f32)],
        block: usize,
    ) -> Vec<f32> {
        let h = plugin_guard::instantiate(c"voxlock_native", || Some(instance));
        let mut values: Vec<f32> = controls.iter().map(|&(_, v)| v).collect();
        let (mut buf, mut rbuf) = (vec![0.0f32; block], vec![0.0f32; block]);
        let mut out = Vec::with_capacity(main.len());
        // SAFETY: `h` is live until cleanup below, and every connected buffer
        // outlives the runs.
        unsafe {
            for (k, &(port, _)) in controls.iter().enumerate() {
                connect(h, port as c_ulong, &raw mut values[k]);
            }
            connect(h, 0, buf.as_mut_ptr());
            connect(h, 1, buf.as_mut_ptr());
            connect(h, RAW_PORT as c_ulong, rbuf.as_mut_ptr());
            activate(h);
            for (m, r) in main.chunks(block).zip(raw.chunks(block)) {
                buf[..m.len()].copy_from_slice(m);
                rbuf[..r.len()].copy_from_slice(r);
                run(h, m.len() as c_ulong);
                out.extend_from_slice(&buf[..m.len()]);
            }
            cleanup(h);
        }
        out
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    /// The separated output takes over gradually as speech starts, so a word's
    /// first syllable is the input's: the separator removed 8 to 42 dB of the
    /// soft starts of a recorded voice that the denoiser before it kept.
    #[test]
    fn speech_start_keeps_the_input() {
        if skipped() {
            return;
        }
        let mut x = vec![0.0f32; 48_000];
        x.extend(speech(1));
        let start = 48_000 + x[48_000..].iter().position(|v| v.abs() > 0.02).unwrap();
        let controls = [(DEPTH_PORT, 40.0)];
        let separated = run_with_raw(with_voice(), &x, &x, &controls, 480);
        let passed = run_with_raw(passing(), &x, &x, &controls, 480);
        let apart = |r: std::ops::Range<usize>| {
            let gap: Vec<f32> = separated[r.clone()]
                .iter()
                .zip(&passed[r.clone()])
                .map(|(a, b)| a - b)
                .collect();
            rms(&gap) / rms(&passed[r])
        };
        let at = start + LATENCY;
        assert!(apart(at..at + 960) < 0.5, "the first 20 ms are the input's");
        assert!(
            apart(at + 14_400..at + 24_000) > 0.5,
            "300 ms on, the separator's"
        );
    }

    // `Raw` unplugged mid-stream is heard as silence: the gate, open on the speech
    // before, closes on it.
    #[test]
    fn unplugged_raw_reads_as_silence() {
        if skipped() {
            return;
        }
        let dry = speech(2);
        let half = dry.len() / 2;
        let (mut buf, mut raw) = (dry.clone(), dry.clone());
        let (mut depth, mut fault) = (40.0f32, -1.0f32);
        let h = plugin_guard::instantiate(c"voxlock_native", || Some(passing()));
        // SAFETY: `h` is live until cleanup below, and every connected buffer
        // outlives the runs.
        unsafe {
            connect(h, DEPTH_PORT as c_ulong, &raw mut depth);
            connect(h, FAULT_PORT as c_ulong, &raw mut fault);
            connect(h, 0, buf.as_mut_ptr());
            connect(h, 1, buf.as_mut_ptr());
            connect(h, RAW_PORT as c_ulong, raw.as_mut_ptr());
            activate(h);
            run(h, half as c_ulong);
            connect(h, 0, buf[half..].as_mut_ptr());
            connect(h, 1, buf[half..].as_mut_ptr());
            connect(h, RAW_PORT as c_ulong, std::ptr::null_mut());
            run(h, (dry.len() - half) as c_ulong);
            cleanup(h);
        }
        assert_eq!(fault, 0.0);
        assert!(buf.iter().all(|v| v.is_finite()));
        // Output `t` is the input of `LATENCY` samples before, times the gate's gain.
        let kept = |r: std::ops::Range<usize>| {
            rms(&buf[r.clone()]) / rms(&dry[r.start - LATENCY..r.end - LATENCY])
        };
        assert!(kept(half - 48_000..half) > 0.9, "open while `Raw` speaks");
        assert!(
            kept(dry.len() - 48_000..dry.len()) < 0.05,
            "closed once it is unplugged"
        );
    }

    /// A microphone on `Raw`, faint noise with `talk` from its sample 96000 and
    /// `tail` samples after it, and on `Input` what a denoiser gives `lead` samples
    /// later: the plugin's output with the voice gate at 40 dB, and without it.
    fn gated_and_plain(talk: &[f32], tail: usize, lead: usize, block: usize) -> [Vec<f32>; 2] {
        let mut state: u32 = 7;
        let mut raw: Vec<f32> = (0..96_000 + talk.len() + tail)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((f64::from(state >> 8) / 16_777_216.0 - 0.5) as f32) * 0.02
            })
            .collect();
        for (r, s) in raw[96_000..].iter_mut().zip(talk) {
            *r += s;
        }
        let mut main = vec![0.0; lead];
        main.extend_from_slice(&raw[..raw.len() - lead]);
        let controls = [(LEAD_PORT, lead as f32), (DEPTH_PORT, 40.0)];
        [&controls[..], &controls[..1]]
            .map(|controls| run_with_raw(passing(), &main, &raw, controls, block))
    }

    /// The port silences what the detector does not take for the enrolled voice.
    #[test]
    fn absent_voice_comes_out_silent() {
        if skipped() {
            return;
        }
        let x = speech(1);
        let [off, on] = [0.0, 1.0].map(|rest| {
            let mut instance = with_voice();
            instance.stream.script_presence(|_| false);
            let controls = [(GATE_PORT, 0.0), (ABSENT_PORT, rest)];
            run_with_raw(instance, &x, &x, &controls, 480)
        });
        let separated = LATENCY + ONSET_FADE as usize..x.len();
        assert!(rms(&off[separated.clone()]) > 1e-3);
        assert!(on[separated].iter().all(|v| v.abs() < 1e-6));
    }

    // Fed the microphone on `Raw`, ahead of a denoiser that delays it by `lead`,
    // the plugin gates its output as the denoiser's voice gate would: the pauses
    // fall by the depth, and the speech stays from its first word on.
    #[test]
    fn raw_gate_keeps_only_speech() {
        if skipped() {
            return;
        }
        let lead = 1919;
        let talk = speech(1);
        let [on, off] = gated_and_plain(&talk, 48_000, lead, 480);
        // Raw sample `t` comes out at `t + lead + LATENCY`.
        let at = |t: usize| t + lead + LATENCY;
        let pause = at(24_000)..at(96_000 - 4_800);
        assert!(rms(&on[pause.clone()]) <= rms(&off[pause]) * 0.05);
        let onset = talk.iter().position(|v| v.abs() > 0.01).unwrap();
        for (len, kept) in [(1_440, 0.8), (talk.len() - onset, 0.9)] {
            let words = at(96_000 + onset)..at(96_000 + onset + len);
            let ratio = rms(&on[words.clone()]) / rms(&off[words]);
            assert!(ratio > kept, "{len} samples from the onset keep {ratio}");
        }
    }

    // At the largest lead each output still gets the decision made for its own
    // `Raw` sample. The newest decision, which a forgetful gate answers with,
    // differs twice: `Raw` already speaks during the end of the output's pause,
    // and has fallen silent during the output's last words.
    #[test]
    fn largest_lead_reads_its_decisions() {
        if skipped() {
            return;
        }
        let talk = speech(1);
        let [on, off] = gated_and_plain(&talk, MAX_LEAD + LATENCY + SLICE, MAX_LEAD, SLICE);
        let at = |t: usize| t + MAX_LEAD + LATENCY;
        let kept = |r: std::ops::Range<usize>| rms(&on[r.clone()]) / rms(&off[r]);
        let pause = kept(at(48_000)..at(96_000 - 4_800));
        assert!(pause <= 0.05, "the pause keeps {pause}");
        let end = 96_000 + talk.len();
        let words = kept(at(end - 24_000)..at(end - 2_000));
        assert!(words > 0.9, "the last words keep {words}");
    }
}
