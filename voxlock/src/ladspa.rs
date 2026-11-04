//! LADSPA 1.1 plugin: 48 kHz mono in, the enrolled speaker out. The ABI uses int
//! for bitfields and unsigned long for indices. No initialization, locks, files,
//! logging, worker waits or allocations in run().
//!
//! The model is `VOXLOCK_NATIVE_MODEL`, else `/usr/share/voxlock-native/model.safetensors`.
//! The voice is `VOXLOCK_NATIVE_VOICE`, else `$XDG_DATA_HOME/voxlock-native/voice.f32`:
//! 3 to 30 s of the speaker, raw f32 little-endian 16 kHz mono. Without the default
//! file the plugin enrolls the first speech it hears, on a worker thread, and passes
//! the input through, as late as the separated output, until then.
use crate::stream::{DELAY, Stream};
use crate::{Model, SAMPLE_RATE, VOICE_LEN, Voice};
use ops::resample::{Down3, LPF_DELAY, Up3};
use silero_vad::{CHUNK, Detector};
use std::ffi::{c_char, c_int, c_ulong, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::thread::JoinHandle;

const PORT_INPUT: c_int = 0x1;
const PORT_OUTPUT: c_int = 0x2;
const PORT_CONTROL: c_int = 0x4;
const PORT_AUDIO: c_int = 0x8;
const HINT_BOUNDED_BELOW: c_int = 0x1;
const HINT_TOGGLED: c_int = 0x4;
const HINT_INTEGER: c_int = 0x20;
// Port indices are public contract: hosts address controls by index, so new ports
// are only appended.
const PORT_COUNT: usize = 5;
/// 48 kHz input to output: the low-pass of each resampler and the stream's delay.
const LATENCY: usize = LPF_DELAY + 3 * DELAY + LPF_DELAY;
/// Host samples handled at once; longer runs go in slices.
const SLICE: usize = 1536;
/// Speech the automatic enrollment collects; `Model::enroll` keeps its loudest 3 s.
const ENROLL_LEN: usize = 2 * VOICE_LEN;
/// Silero's usual decision threshold.
const SPEECH: f32 = 0.5;
/// A voice file holds at most this many samples.
const VOICE_LIMIT: usize = 30 * SAMPLE_RATE;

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
];
static NAMES: Names = Names([
    c"Input".as_ptr(),
    c"Output".as_ptr(),
    c"latency".as_ptr(),
    c"Processing fault".as_ptr(),
    c"Isolating".as_ptr(),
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
];
static DESC: Descriptor = Descriptor {
    unique_id: 0x00B6_564C,
    label: c"voxlock_native".as_ptr(),
    // Not HARD_RT_CAPABLE: the run that completes a hop runs the whole network.
    properties: 0,
    name: c"VoxLock native speaker isolation".as_ptr(),
    maker: c"BigLinux".as_ptr(),
    copyright: c"MIT OR Apache-2.0; VoxLock weights Apache-2.0".as_ptr(),
    port_count: PORT_COUNT as c_ulong,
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
};

/// Runs the body of an `extern "C"` entry: a panic must not unwind into the host.
fn no_unwind<T>(on_panic: T, body: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or(on_panic)
}

// Weak cache: share a live model, release it when the last instance is destroyed.
// Only instantiate and cleanup take this mutex.
static CACHE: Mutex<Option<(PathBuf, Weak<Model>)>> = Mutex::new(None);

const COLLECTING: u8 = 0;
const FULL: u8 = 1;
const DONE: u8 = 2;

/// The voice, and the speech the automatic enrollment hands to its worker.
///
/// `state` says who owns `speech`: run() fills it while `COLLECTING` and stores
/// `FULL` with Release; the worker reads it after an Acquire load of `FULL` and
/// gives it back by storing `COLLECTING`, or sets `voice` and stores `DONE`.
struct Enrollment {
    voice: OnceLock<Voice>,
    state: AtomicU8,
    stop: AtomicBool,
    speech: Box<[AtomicU32]>,
}

impl Enrollment {
    fn worker(&self, model: &Model) {
        loop {
            while self.state.load(Ordering::Acquire) != FULL {
                if self.stop.load(Ordering::Acquire) {
                    return;
                }
                std::thread::park();
            }
            let sample: Vec<f32> = self
                .speech
                .iter()
                .map(|v| f32::from_bits(v.load(Ordering::Relaxed)))
                .collect();
            match no_unwind(Err(String::new()), || model.enroll(&sample)) {
                Ok(voice) => {
                    let _ = self.voice.set(voice);
                    self.state.store(DONE, Ordering::Release);
                    return;
                }
                // Hear more speech and try again.
                Err(_) => self.state.store(COLLECTING, Ordering::Release),
            }
        }
    }
}

/// Feeds the automatic enrollment the 16 kHz input, in Silero chunks.
struct Listener {
    detector: Box<Detector>,
    chunk: [f32; CHUNK],
    in_chunk: usize,
    filled: usize,
}

struct Instance {
    model: Arc<Model>,
    enrollment: Arc<Enrollment>,
    worker: Option<JoinHandle<()>>,
    listener: Option<Listener>,
    stream: Stream,
    down: Down3,
    up: Up3,
    low: Vec<f32>,
    separated: Vec<f32>,
    high: Vec<f32>,
    /// 48 kHz output not yet handed to the host: the resamplers work in 16 kHz
    /// samples, so a run can produce up to two samples ahead.
    queue: [f32; 2 * SLICE],
    head: usize,
    len: usize,
    ports: [*mut f32; PORT_COUNT],
    fault: bool,
}

impl Instance {
    /// With `voice`, isolates it from the first sample; without, enrolls the first
    /// speech it hears.
    fn new(model: Arc<Model>, voice: Option<Voice>) -> Self {
        let auto = voice.is_none();
        let enrollment = Arc::new(Enrollment {
            voice: OnceLock::new(),
            state: AtomicU8::new(if auto { COLLECTING } else { DONE }),
            stop: AtomicBool::new(false),
            speech: (0..if auto { ENROLL_LEN } else { 0 })
                .map(|_| AtomicU32::new(0))
                .collect(),
        });
        let mut worker = None;
        let mut listener = None;
        match voice {
            Some(v) => {
                let _ = enrollment.voice.set(v);
            }
            None => {
                let (m, e) = (Arc::clone(&model), Arc::clone(&enrollment));
                worker = Some(std::thread::spawn(move || e.worker(&m)));
                listener = Some(Listener {
                    detector: Box::new(Detector::new(1024)),
                    chunk: [0.0; CHUNK],
                    in_chunk: 0,
                    filled: 0,
                });
            }
        }
        let low_max = SLICE / 3 + 1;
        Self {
            stream: Stream::new(&model),
            model,
            enrollment,
            worker,
            listener,
            down: Down3::new(SLICE),
            up: Up3::new(low_max),
            low: Vec::with_capacity(low_max),
            separated: vec![0.0; low_max],
            high: Vec::with_capacity(3 * low_max),
            queue: [0.0; 2 * SLICE],
            head: 0,
            len: 0,
            ports: [std::ptr::null_mut(); PORT_COUNT],
            fault: false,
        }
    }

    fn reset(&mut self) {
        self.stream.reset();
        let low_max = SLICE / 3 + 1;
        self.down = Down3::new(SLICE);
        self.up = Up3::new(low_max);
        self.head = 0;
        self.len = 0;
        self.fault = false;
        if let Some(l) = &mut self.listener {
            l.detector.reset();
            l.in_chunk = 0;
            if self.enrollment.state.load(Ordering::Acquire) == COLLECTING {
                l.filled = 0;
            }
        }
    }

    /// Hands chunks of speech to the enrollment until it has [`ENROLL_LEN`].
    fn listen(&mut self) {
        let e = &self.enrollment;
        let Some(l) = &mut self.listener else {
            return;
        };
        if e.state.load(Ordering::Acquire) == DONE {
            return;
        }
        for &x in &self.low {
            l.chunk[l.in_chunk] = x;
            l.in_chunk += 1;
            if l.in_chunk < CHUNK {
                continue;
            }
            l.in_chunk = 0;
            if l.detector.process(&l.chunk) < SPEECH
                || e.state.load(Ordering::Acquire) != COLLECTING
            {
                continue;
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
    }

    /// Up to [`SLICE`] samples from `input` to `output`, which may be one buffer.
    fn slice(&mut self, input: *const f32, output: *mut f32, n: usize) {
        let mut x = [0.0f32; SLICE];
        for (k, s) in x[..n].iter_mut().enumerate() {
            // SAFETY: the caller passes buffers of at least `n` samples.
            let v = unsafe { input.add(k).read() };
            *s = if v.is_finite() {
                v.clamp(-1e6, 1e6)
            } else {
                0.0
            };
        }
        self.down.process(&x[..n], &mut self.low);
        self.listen();
        let m = self.low.len();
        let voice = self.enrollment.voice.get();
        self.stream
            .process(&self.model, voice, &self.low, &mut self.separated[..m]);
        if !self.separated[..m].iter().all(|v| v.is_finite()) {
            self.fault = true;
        }
        self.up.process(&self.separated[..m], &mut self.high);
        for &v in &self.high {
            self.queue[(self.head + self.len) % self.queue.len()] = v;
            self.len += 1;
        }
        for k in 0..n {
            let v = if self.fault {
                0.0
            } else {
                self.queue[self.head]
            };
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

fn model_path() -> PathBuf {
    std::env::var_os("VOXLOCK_NATIVE_MODEL").map_or_else(
        || "/usr/share/voxlock-native/model.safetensors".into(),
        Into::into,
    )
}

/// The configured voice sample; `None` when no file is configured and the
/// default one does not exist.
fn voice_sample() -> Result<Option<Vec<f32>>, String> {
    if let Some(path) = std::env::var_os("VOXLOCK_NATIVE_VOICE") {
        return read_voice(Path::new(&path)).map(Some);
    }
    let data = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".local/share")));
    let Some(data) = data else {
        return Ok(None);
    };
    let path = data.join("voxlock-native/voice.f32");
    match std::fs::metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        _ => read_voice(&path).map(Some),
    }
}

fn read_voice(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (samples, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() || samples.len() > VOICE_LIMIT {
        return Err(format!(
            "{}: not whole f32 samples, or longer than 30 s",
            path.display()
        ));
    }
    Ok(samples.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

unsafe extern "C" fn instantiate(_: *const Descriptor, rate: c_ulong) -> *mut c_void {
    if rate != 48000 {
        return std::ptr::null_mut();
    }
    no_unwind(std::ptr::null_mut(), || {
        let path = model_path();
        let mut cache = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
        let cached = cache
            .as_ref()
            .filter(|(p, _)| p == &path)
            .and_then(|(_, weak)| weak.upgrade());
        let model = match cached {
            Some(m) => m,
            None => {
                let Ok(m) = Model::load(&path) else {
                    return std::ptr::null_mut();
                };
                let m = Arc::new(m);
                *cache = Some((path, Arc::downgrade(&m)));
                m
            }
        };
        drop(cache);
        let voice = match voice_sample() {
            Ok(Some(sample)) => match model.enroll(&sample) {
                Ok(v) => Some(v),
                Err(_) => return std::ptr::null_mut(),
            },
            Ok(None) => None,
            Err(_) => return std::ptr::null_mut(),
        };
        Box::into_raw(Box::new(Instance::new(model, voice))).cast()
    })
}

unsafe extern "C" fn connect(h: *mut c_void, p: c_ulong, data: *mut f32) {
    // SAFETY: the host passes null or a handle from instantiate() that is not
    // used concurrently (LADSPA 1.1 instance contract).
    if let Some(i) = unsafe { h.cast::<Instance>().as_mut() }
        && (p as usize) < PORT_COUNT
    {
        i.ports[p as usize] = data;
    }
}

unsafe extern "C" fn activate(h: *mut c_void) {
    // SAFETY: the host passes null or a handle from instantiate() that is not
    // used concurrently (LADSPA 1.1 instance contract).
    if let Some(i) = unsafe { h.cast::<Instance>().as_mut() }
        && !no_unwind(false, || {
            i.reset();
            true
        })
    {
        i.fault = true;
    }
}

unsafe extern "C" fn run(h: *mut c_void, n: c_ulong) {
    // SAFETY: the host passes null or a handle from instantiate() that is not
    // used concurrently (LADSPA 1.1 instance contract).
    let Some(i) = (unsafe { h.cast::<Instance>().as_mut() }) else {
        return;
    };
    let [input, output, latency, fault, isolating] = i.ports;
    if input.is_null() || output.is_null() {
        return;
    }
    let n = n as usize;
    let ran = no_unwind(false, || {
        for start in (0..n).step_by(SLICE) {
            // SAFETY: the host connects audio buffers of at least `n` samples.
            let (x, y) = unsafe { (input.add(start), output.add(start)) };
            i.slice(x, y, SLICE.min(n - start));
        }
        true
    });
    if !ran {
        i.fault = true;
        // SAFETY: the output buffer holds at least `n` samples.
        unsafe { std::ptr::write_bytes(output, 0, n) };
    }
    let controls = [
        (latency, LATENCY as f32),
        (fault, f32::from(u8::from(i.fault))),
        (
            isolating,
            f32::from(u8::from(i.enrollment.voice.get().is_some())),
        ),
    ];
    for (port, value) in controls {
        if !port.is_null() {
            // SAFETY: connected control ports point to one float each.
            unsafe { *port = value };
        }
    }
}

unsafe extern "C" fn cleanup(h: *mut c_void) {
    no_unwind((), || {
        if !h.is_null() {
            // SAFETY: `h` came from `Box::into_raw` in instantiate(), and the host
            // calls cleanup once and never uses the handle afterwards.
            drop(unsafe { Box::from_raw(h.cast::<Instance>()) });
        }
        let mut cache = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
        if cache.as_ref().is_some_and(|(_, w)| w.strong_count() == 0) {
            *cache = None;
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn ladspa_descriptor(index: c_ulong) -> *const Descriptor {
    if index == 0 { &DESC } else { std::ptr::null() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{synthetic_model, synthetic_speech};

    const LATENCY_PORT: usize = 2;
    const FAULT_PORT: usize = 3;
    const ISOLATING_PORT: usize = 4;

    /// Runs `input` through `instance` in blocks of `block`, input and output in
    /// one buffer as hosts may pass them; returns the output and the latency,
    /// fault and isolating ports.
    fn run_plugin(instance: Instance, input: &[f32], block: usize) -> (Vec<f32>, [f32; 3]) {
        let h: *mut c_void = Box::into_raw(Box::new(instance)).cast();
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
        Instance::new(model, Some(voice))
    }

    /// The test speech, 48 kHz, repeated `times`.
    fn speech(times: usize) -> Vec<f32> {
        let pcm = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../testdata/continuous-speech.pcm"
        ));
        let one: Vec<f32> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0)
            .collect();
        one.repeat(times)
    }

    // Without a voice the output is the input, `LATENCY` samples late: the lag of
    // the best match, and a close one.
    #[test]
    fn passthrough_reports_its_latency() {
        let mut instance = Instance::new(Arc::new(synthetic_model()), None);
        instance.listener = None;
        let x = tones(24000);
        let (y, ports) = run_plugin(instance, &x, 480);
        assert_eq!(ports, [LATENCY as f32, 0.0, 0.0]);
        let err = |lag: usize| -> f32 {
            let (a, b) = (&x[4000..x.len() - lag], &y[4000 + lag..]);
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

    // Isolating, collecting speech, handing it to the worker and isolating the
    // voice it enrolled all stay off the heap.
    #[test]
    fn run_never_allocates() {
        for instance in [
            with_voice(),
            Instance::new(Arc::new(synthetic_model()), None),
        ] {
            let h: *mut c_void = Box::into_raw(Box::new(instance)).cast();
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
                activate(h);
                assert_eq!(heap_calls_running(h, &mut speech(4)), 0);
                let enrollment = &h.cast::<Instance>().as_ref().unwrap().enrollment;
                while enrollment.voice.get().is_none() {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                assert_eq!(heap_calls_running(h, &mut speech(1)), 0);
                assert_eq!(ports[1..], [0.0, 1.0]);
                cleanup(h);
            }
        }
    }

    // Without a voice file the plugin enrolls the speech it hears, then isolates.
    #[test]
    fn enrolls_from_speech() {
        let instance = Instance::new(Arc::new(synthetic_model()), None);
        let h: *mut c_void = Box::into_raw(Box::new(instance)).cast();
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
            let enrollment = &h.cast::<Instance>().as_ref().unwrap().enrollment;
            for _ in 0..600 {
                if enrollment.voice.get().is_some() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            run(h, 480);
            assert_eq!(isolating, 1.0);
            cleanup(h);
        }
    }
}
