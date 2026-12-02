//! A LADSPA plugin's processing on a worker thread of its own, behind
//! interleaved sample queues: the host's audio thread only copies frames and
//! wakes the worker, so a model that takes longer than the host's period
//! delays the voice instead of making the audio server's cycle late.
//!
//! [`wrap`] publishes the inner plugin under a label of its own, for live
//! hosts: a host that runs plugins faster than real time (ffmpeg, mpv) keeps
//! the inner one, as the worker keeps time. The ports are the inner plugin's,
//! then one audio output `<name> (delayed)` per audio input: that input,
//! delayed by the worker's queue as the outputs are, without the inner
//! plugin's own latency. A later plugin that compares a signal with its
//! processed copy (VoxLock's `Raw` against a denoiser's output) takes it from
//! there: the copy leads the processed output by the inner latency. A change
//! of the delay (silence while the worker is late, frames skipped in a quiet
//! stretch) moves both at once, so for one inner latency after it the lead
//! reaches across the change.
//!
//! The outputs start `slack` frames behind: the largest host block yet, the
//! least the inner plugin runs on, and one worker block for its computing. A
//! worker late past that plays silence and the delay grows; once the worker
//! has kept up for [`SETTLE`], frames are skipped while every processed
//! output is quiet until it is back within one worker block of the slack,
//! and past [`MAX_DELAY`] at once. The `latency` output control, when the
//! inner plugin has one, adds the slack.
//!
//! The worker runs at real-time priority 1, above every ordinary thread,
//! set by itself where the process may, else through RTKit, as PipeWire's
//! own threads get theirs on an account without realtime limits. Under
//! RTKit a real-time thread that computes 200 ms without blocking gets its
//! whole process killed, so a worker that is behind blocks a moment every
//! [`BLOCK_AT_LEAST`], and before each batch.
//!
//! A worker that keeps up runs the inner plugin on its least run; one behind
//! takes every whole [`WORK_BLOCK`] waiting, up to [`BATCH_BLOCKS`], in one
//! run, which costs a model that batches its frames less per second.

use std::cell::UnsafeCell;
use std::ffi::{CStr, CString, c_char, c_int, c_ulong, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

const PORT_INPUT: c_int = 0x1;
const PORT_OUTPUT: c_int = 0x2;
const PORT_AUDIO: c_int = 0x8;

/// Frames the worker hands the inner plugin at once: 10 ms.
pub const WORK_BLOCK: usize = 480;
/// The most worker blocks one inner run may take, 80 ms.
pub const BATCH_BLOCKS: usize = 8;
/// Past this many frames of delay beyond the slack the output skips ahead
/// even through sound: 200 ms.
pub const MAX_DELAY: usize = 9_600;
/// Frames without a late worker before quiet stretches take the delay back
/// down: 5 s, so a load that keeps returning keeps the delay it needs instead
/// of breaking the voice up again at each phrase.
pub const SETTLE: usize = 240_000;
/// Mean square of a quiet stretch, -60 dBFS.
const QUIET: f32 = 1e-6;
/// Samples each queue holds, all channels together.
const RING: usize = 1 << 17;
/// The longest host block taken at once; longer runs go in slices.
const MAX_BLOCK: usize = 8192;
/// The longest a worker that is behind computes without blocking.
pub const BLOCK_AT_LEAST: Duration = Duration::from_millis(50);
/// A park at least this long blocked the worker rather than consumed a token.
const RESTED: Duration = Duration::from_micros(50);

/// LADSPA 1.1's port range hint.
#[repr(C)]
pub struct Hint {
    descriptor: c_int,
    lower: f32,
    upper: f32,
}

/// LADSPA 1.1's descriptor, which every plugin of this repository declares
/// with this layout.
#[repr(C)]
pub struct Descriptor {
    pub unique_id: c_ulong,
    pub label: *const c_char,
    pub properties: c_int,
    pub name: *const c_char,
    pub maker: *const c_char,
    pub copyright: *const c_char,
    pub port_count: c_ulong,
    pub port_descriptors: *const c_int,
    pub port_names: *const *const c_char,
    pub port_range_hints: *const Hint,
    pub implementation_data: *mut c_void,
    pub instantiate: Option<unsafe extern "C" fn(*const Descriptor, c_ulong) -> *mut c_void>,
    pub connect_port: Option<unsafe extern "C" fn(*mut c_void, c_ulong, *mut f32)>,
    pub activate: Option<unsafe extern "C" fn(*mut c_void)>,
    pub run: Option<unsafe extern "C" fn(*mut c_void, c_ulong)>,
    pub run_adding: Option<unsafe extern "C" fn(*mut c_void, c_ulong)>,
    pub set_run_adding_gain: Option<unsafe extern "C" fn(*mut c_void, f32)>,
    pub deactivate: Option<unsafe extern "C" fn(*mut c_void)>,
    pub cleanup: Option<unsafe extern "C" fn(*mut c_void)>,
}

/// An inner plugin and the descriptor that publishes it deferred. The
/// descriptor comes first, so the host's pointer to it is one to this.
#[repr(C)]
pub struct Deferred {
    desc: Descriptor,
    inner: &'static Descriptor,
    audio_in: Vec<usize>,
    audio_out: Vec<usize>,
    control_in: Vec<usize>,
    control_out: Vec<usize>,
    /// The inner `latency` output, by its index among `control_out`.
    latency: Option<usize>,
    /// The fewest and the most frames one inner run takes, whole worker blocks.
    least: usize,
    most: usize,
    before_run: Option<unsafe fn(*mut c_void, usize)>,
    _name: CString,
    _strings: Vec<CString>,
    _names: Vec<*const c_char>,
    _kinds: Vec<c_int>,
    _hints: Vec<Hint>,
}

// SAFETY: every pointer in a `Deferred` points into its own vectors or into
// the inner plugin's static descriptor, and none is written after `wrap`.
unsafe impl Send for Deferred {}
// SAFETY: as above.
unsafe impl Sync for Deferred {}

impl Deferred {
    /// The descriptor to hand the host, for as long as `self` lives.
    pub fn descriptor(&self) -> *const Descriptor {
        // From the whole struct, so `deferred_of` may read past the descriptor.
        std::ptr::from_ref(self).cast::<Descriptor>()
    }
}

/// How a worker runs an inner plugin.
pub struct Pacing {
    /// The fewest worker blocks one inner run takes, 1 to [`BATCH_BLOCKS`]:
    /// more for a model that costs less per second in longer runs, at that
    /// much more delay.
    pub least_blocks: usize,
    /// The most worker blocks one run takes when that many wait, from
    /// `least_blocks` to [`BATCH_BLOCKS`]: more for a model that costs less
    /// per second in longer runs, whose longest run stays far within RTKit's
    /// 200 ms, as nothing makes a run block.
    pub most_blocks: usize,
    /// Called on the worker before each inner run with the inner instance and
    /// the frames of input overdue: waiting past the least run and the current
    /// host block.
    pub before_run: Option<unsafe fn(*mut c_void, usize)>,
}

impl Pacing {
    /// One worker block a run: for a model whose output and cost do not
    /// depend on the run's length.
    pub const PER_BLOCK: Pacing = Pacing {
        least_blocks: 1,
        most_blocks: 1,
        before_run: None,
    };
}

/// `inner`, published as `label` with `unique_id`, its name marked as run on a
/// worker thread, and the delayed copy of each audio input appended to its
/// ports, run as `pacing` says.
///
/// # Panics
/// When a name holds a NUL byte, which no LADSPA name can.
pub fn wrap(
    inner: &'static Descriptor,
    label: &'static CStr,
    unique_id: c_ulong,
    pacing: Pacing,
) -> Deferred {
    let count = usize::try_from(inner.port_count).unwrap_or(0);
    let (mut audio_in, mut audio_out, mut control_in, mut control_out) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut latency = None;
    let (mut strings, mut kinds, mut hints) = (Vec::new(), Vec::new(), Vec::new());
    for port in 0..count {
        // SAFETY: the inner descriptor lists `port_count` of each.
        let (kind, name, hint) = unsafe {
            (
                *inner.port_descriptors.add(port),
                CStr::from_ptr(*inner.port_names.add(port)),
                &*inner.port_range_hints.add(port),
            )
        };
        match (kind & PORT_AUDIO != 0, kind & PORT_INPUT != 0) {
            (true, true) => audio_in.push(port),
            (true, false) => audio_out.push(port),
            (false, true) => control_in.push(port),
            (false, false) => {
                if name.to_bytes() == b"latency" {
                    latency = Some(control_out.len());
                }
                control_out.push(port);
            }
        }
        kinds.push(kind);
        strings.push(name.to_owned());
        hints.push(Hint {
            descriptor: hint.descriptor,
            lower: hint.lower,
            upper: hint.upper,
        });
    }
    for &port in &audio_in {
        let mut delayed = strings[port].as_bytes().to_vec();
        delayed.extend_from_slice(b" (delayed)");
        strings.push(CString::new(delayed).expect("port names hold no NUL"));
        kinds.push(PORT_OUTPUT | PORT_AUDIO);
        hints.push(Hint {
            descriptor: 0,
            lower: 0.0,
            upper: 0.0,
        });
    }
    let names: Vec<*const c_char> = strings.iter().map(|name| name.as_ptr()).collect();
    let least_blocks = pacing.least_blocks.clamp(1, BATCH_BLOCKS);
    // SAFETY: the inner descriptor's name is a terminated string.
    let mut name = unsafe { CStr::from_ptr(inner.name) }.to_bytes().to_vec();
    name.extend_from_slice(b", on a worker thread");
    let name = CString::new(name).expect("names hold no NUL");
    let desc = Descriptor {
        unique_id,
        label: label.as_ptr(),
        properties: 0,
        name: name.as_ptr(),
        maker: inner.maker,
        copyright: inner.copyright,
        port_count: kinds.len() as c_ulong,
        port_descriptors: kinds.as_ptr(),
        port_names: names.as_ptr(),
        port_range_hints: hints.as_ptr(),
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
    Deferred {
        desc,
        inner,
        audio_in,
        audio_out,
        control_in,
        control_out,
        latency,
        least: least_blocks * WORK_BLOCK,
        most: pacing.most_blocks.clamp(least_blocks, BATCH_BLOCKS) * WORK_BLOCK,
        before_run: pacing.before_run,
        _name: name,
        _strings: strings,
        _names: names,
        _kinds: kinds,
        _hints: hints,
    }
}

/// A single-producer, single-consumer ring of samples. `written` and `read`
/// only grow; each side writes only its own counter.
struct Ring {
    samples: Box<[UnsafeCell<f32>]>,
    written: AtomicUsize,
    read: AtomicUsize,
}

// SAFETY: a slot is written only by the producer while it is outside
// `read..written`, and read only by the consumer while it is inside; the
// counters publish each side's progress with release and acquire.
unsafe impl Sync for Ring {}

impl Ring {
    fn new() -> Self {
        Self {
            samples: (0..RING).map(|_| UnsafeCell::new(0.0)).collect(),
            written: AtomicUsize::new(0),
            read: AtomicUsize::new(0),
        }
    }
    fn len(&self) -> usize {
        self.written.load(Ordering::Acquire) - self.read.load(Ordering::Acquire)
    }
    /// Producer: appends all of `data`, or nothing when it does not fit.
    fn push(&self, data: &[f32]) -> bool {
        let w = self.written.load(Ordering::Relaxed);
        if RING - (w - self.read.load(Ordering::Acquire)) < data.len() {
            return false;
        }
        for (k, &v) in data.iter().enumerate() {
            // SAFETY: the slot is outside the consumer's range (see `Sync`).
            unsafe { *self.samples[(w + k) % RING].get() = v };
        }
        self.written.store(w + data.len(), Ordering::Release);
        true
    }
    /// Consumer: copies `out.len()` samples without taking them; false when
    /// fewer are there.
    fn peek(&self, out: &mut [f32]) -> bool {
        let r = self.read.load(Ordering::Relaxed);
        if self.written.load(Ordering::Acquire) - r < out.len() {
            return false;
        }
        for (k, v) in out.iter_mut().enumerate() {
            // SAFETY: the slot is inside the consumer's range (see `Sync`).
            *v = unsafe { *self.samples[(r + k) % RING].get() };
        }
        true
    }
    /// Consumer: drops up to `n` samples; returns how many.
    fn skip(&self, n: usize) -> usize {
        let r = self.read.load(Ordering::Relaxed);
        let n = n.min(self.written.load(Ordering::Acquire) - r);
        self.read.store(r + n, Ordering::Release);
        n
    }
}

struct Shared {
    inbox: Ring,
    outbox: Ring,
    stop: AtomicBool,
    /// Raised by `activate`; the worker starts the inner plugin over at the
    /// next value it sees.
    generation: AtomicU32,
    /// How many samples the inbox had taken when `activate` ran: the worker
    /// drops those, the old stream's, and keeps the new one's.
    reset_at: AtomicUsize,
    /// The generation whose output the outbox holds from `out_reset_at` on,
    /// stored by the worker once it has started that generation.
    out_generation: AtomicU32,
    /// Samples the outbox had taken when the worker started `out_generation`:
    /// those before belong to an older stream.
    out_reset_at: AtomicUsize,
    /// Whether the host connects each audio input.
    audio_in_connected: Vec<AtomicBool>,
    /// The host's input controls, NaN while unconnected.
    control_in: Vec<AtomicU32>,
    control_out: Vec<AtomicU32>,
    /// The current host block.
    host_block: AtomicUsize,
    /// The worker, to wake, once it runs.
    thread: OnceLock<Thread>,
}

impl Shared {
    fn wake(&self) {
        if let Some(thread) = self.thread.get() {
            thread.unpark();
        }
    }
}

struct Instance {
    w: &'static Deferred,
    host: Vec<*mut f32>,
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    inner_handle: *mut c_void,
    /// The generation the last `activate` started.
    generation: u32,
    /// Whether the outbox was cut to `generation`'s first sample.
    synced: bool,
    slack: usize,
    lead_in: usize,
    /// Frames of sound played since the worker was last late.
    steady: usize,
    started: bool,
    frames_in: Vec<f32>,
    frames_out: Vec<f32>,
}

/// What the worker owns: the inner instance and the buffers its ports point
/// at, which keep their addresses.
struct Worker {
    w: &'static Deferred,
    handle: *mut c_void,
    audio_in: Vec<Box<[f32]>>,
    audio_out: Vec<Box<[f32]>>,
    control_in: Box<[f32]>,
    control_out: Box<[f32]>,
}

// SAFETY: the inner instance is used only by the worker thread until it is
// joined, and LADSPA instances may move between threads between calls.
unsafe impl Send for Worker {}

/// The `Deferred` behind a descriptor `wrap` made.
///
/// # Safety
/// `desc` is null or the descriptor of a `Deferred` that outlives the
/// process's use of it.
unsafe fn deferred_of(desc: *const Descriptor) -> Option<&'static Deferred> {
    // SAFETY: the descriptor is a `Deferred`'s first field (`repr(C)`).
    unsafe { desc.cast::<Deferred>().as_ref() }
}

unsafe extern "C" fn instantiate(desc: *const Descriptor, rate: c_ulong) -> *mut c_void {
    // SAFETY: the host passes one of the descriptors `wrap` made.
    let Some(w) = (unsafe { deferred_of(desc) }) else {
        return std::ptr::null_mut();
    };
    // The worker connects and runs the inner plugin: one without either is
    // refused here, not left to a worker that could only stop.
    let (Some(inner_instantiate), Some(_), Some(_)) =
        (w.inner.instantiate, w.inner.connect_port, w.inner.run)
    else {
        return std::ptr::null_mut();
    };
    // SAFETY: the inner descriptor's own entry point, with its descriptor.
    let handle = unsafe { inner_instantiate(w.inner, rate) };
    if handle.is_null() {
        return std::ptr::null_mut();
    }
    let worker = Worker {
        w,
        handle,
        audio_in: w
            .audio_in
            .iter()
            .map(|_| vec![0.0; BATCH_BLOCKS * WORK_BLOCK].into())
            .collect(),
        audio_out: w
            .audio_out
            .iter()
            .map(|_| vec![0.0; BATCH_BLOCKS * WORK_BLOCK].into())
            .collect(),
        control_in: vec![0.0; w.control_in.len()].into(),
        control_out: vec![0.0; w.control_out.len()].into(),
    };
    let shared = Arc::new(Shared {
        inbox: Ring::new(),
        outbox: Ring::new(),
        stop: AtomicBool::new(false),
        generation: AtomicU32::new(0),
        reset_at: AtomicUsize::new(0),
        out_generation: AtomicU32::new(u32::MAX),
        out_reset_at: AtomicUsize::new(0),
        host_block: AtomicUsize::new(0),
        audio_in_connected: w.audio_in.iter().map(|_| AtomicBool::new(true)).collect(),
        control_in: w
            .control_in
            .iter()
            .map(|_| AtomicU32::new(f32::NAN.to_bits()))
            .collect(),
        control_out: w.control_out.iter().map(|_| AtomicU32::new(0)).collect(),
        thread: OnceLock::new(),
    });
    let thread = {
        let shared = shared.clone();
        std::thread::Builder::new()
            .name("deferred".into())
            .spawn(move || {
                let _ = shared.thread.set(std::thread::current());
                realtime_self();
                work(&shared, worker);
            })
    };
    let Ok(thread) = thread else {
        if let Some(inner_cleanup) = w.inner.cleanup {
            // SAFETY: the worker never started, so the instance is unused.
            unsafe { inner_cleanup(handle) };
        }
        return std::ptr::null_mut();
    };
    let channels_out = w.audio_out.len() + w.audio_in.len();
    let instance = Box::new(Instance {
        w,
        host: vec![std::ptr::null_mut(); w.desc.port_count as usize],
        shared,
        worker: Some(thread),
        inner_handle: handle,
        generation: 0,
        synced: false,
        slack: 0,
        lead_in: 0,
        steady: 0,
        started: false,
        frames_in: vec![0.0; MAX_BLOCK * w.audio_in.len().max(1)],
        frames_out: vec![0.0; MAX_BLOCK * channels_out.max(1)],
    });
    Box::into_raw(instance).cast()
}

unsafe extern "C" fn connect(h: *mut c_void, port: c_ulong, data: *mut f32) {
    // SAFETY: the host passes a live handle from `instantiate`.
    let Some(instance) = (unsafe { h.cast::<Instance>().as_mut() }) else {
        return;
    };
    if let Some(slot) = instance.host.get_mut(port as usize) {
        *slot = data;
    }
}

unsafe extern "C" fn activate(h: *mut c_void) {
    // SAFETY: as in `connect`.
    let Some(instance) = (unsafe { h.cast::<Instance>().as_mut() }) else {
        return;
    };
    let s = &instance.shared;
    s.reset_at
        .store(s.inbox.written.load(Ordering::Relaxed), Ordering::Relaxed);
    instance.generation = s.generation.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
    instance.synced = false;
    instance.started = false;
    instance.shared.wake();
}

unsafe extern "C" fn run(h: *mut c_void, n: c_ulong) {
    // SAFETY: as in `connect`.
    let Some(instance) = (unsafe { h.cast::<Instance>().as_mut() }) else {
        return;
    };
    let n = n as usize;
    let mut start = 0;
    while start < n {
        let len = MAX_BLOCK.min(n - start);
        // SAFETY: the host connects audio buffers of at least `n` samples.
        unsafe { instance.block(start, len) };
        start += len;
    }
}

impl Instance {
    /// Frames `start..start + n` of the host's buffers.
    ///
    /// # Safety
    /// The host's connected audio buffers hold `start + n` samples, its
    /// control ports one each.
    unsafe fn block(&mut self, start: usize, n: usize) {
        let w = self.w;
        let s = &*self.shared;
        // The outbox must hold a whole host block of output before the worker
        // can have seen its input, so a larger block widens the slack at once.
        let slack = n + w.least + WORK_BLOCK;
        if !self.started {
            self.slack = slack;
            self.lead_in = slack;
            self.started = true;
        } else if slack > self.slack {
            self.lead_in += slack - self.slack;
            self.slack = slack;
        }
        if n != s.host_block.load(Ordering::Relaxed) {
            s.host_block.store(n, Ordering::Relaxed);
        }
        for (slot, &port) in s.control_in.iter().zip(&w.control_in) {
            let p = self.host[port];
            // SAFETY: a connected control port points to one float.
            let value = if p.is_null() { f32::NAN } else { unsafe { *p } };
            slot.store(value.to_bits(), Ordering::Relaxed);
        }
        let channels_in = w.audio_in.len();
        for (c, &port) in w.audio_in.iter().enumerate() {
            let p = self.host[port];
            s.audio_in_connected[c].store(!p.is_null(), Ordering::Relaxed);
            for k in 0..n {
                // An unconnected input reads silence. The delayed copy goes
                // out as the inner plugin hears it, through the shared policy.
                self.frames_in[k * channels_in + c] = if p.is_null() {
                    0.0
                } else {
                    // SAFETY: the caller's contract.
                    plugin_guard::input_sample(unsafe { p.add(start + k).read() })
                };
            }
        }
        // A full inbox means a worker seconds behind: what does not fit is lost.
        s.inbox.push(&self.frames_in[..n * channels_in]);
        if s.inbox.len() >= w.least * channels_in {
            s.wake();
        }

        let processed = w.audio_out.len();
        let channels_out = processed + channels_in;
        if !self.synced && s.out_generation.load(Ordering::Acquire) == self.generation {
            let reset_at = s.out_reset_at.load(Ordering::Relaxed);
            s.outbox
                .skip(reset_at.saturating_sub(s.outbox.read.load(Ordering::Relaxed)));
            self.synced = true;
        }
        // Until the worker has started this stream, the outbox holds the old one's.
        let ready = if self.synced { s.outbox.len() } else { 0 };
        let silent = self.lead_in.min(n);
        self.lead_in -= silent;
        let out = &mut self.frames_out[..n * channels_out];
        out[..silent * channels_out].fill(0.0);
        let got = (ready / channels_out).min(n - silent);
        s.outbox
            .peek(&mut out[silent * channels_out..(silent + got) * channels_out]);
        s.outbox.skip(got * channels_out);
        out[(silent + got) * channels_out..].fill(0.0);
        let late = silent + got < n;
        let inner_ports = w.inner.port_count as usize;
        let ports = w
            .audio_out
            .iter()
            .copied()
            .chain(inner_ports..inner_ports + channels_in);
        for (c, port) in ports.enumerate() {
            let p = self.host[port];
            if p.is_null() {
                continue;
            }
            for k in 0..n {
                // SAFETY: the caller's contract.
                unsafe { p.add(start + k).write(out[k * channels_out + c]) };
            }
        }
        let quiet = mean_square_of(out, channels_out, processed) < QUIET;
        // Only sound tells the worker keeps up: a model may cost next to
        // nothing in pauses.
        if late {
            self.steady = 0;
        } else if !quiet {
            self.steady = self.steady.saturating_add(n);
        }

        for (k, (slot, &port)) in s.control_out.iter().zip(&w.control_out).enumerate() {
            let p = self.host[port];
            if p.is_null() {
                continue;
            }
            let mut value = f32::from_bits(slot.load(Ordering::Relaxed));
            if Some(k) == w.latency {
                value += self.slack as f32;
            }
            // SAFETY: a connected control port points to one float.
            unsafe { *p = value };
        }

        if !self.synced {
            return;
        }
        let behind =
            s.inbox.len() / channels_in.max(1) + s.outbox.len() / channels_out + self.lead_in;
        // Behind by more than the slack and the hop in the worker's hands.
        let over = behind.saturating_sub(self.slack + WORK_BLOCK);
        if over > MAX_DELAY {
            s.outbox.skip((over - MAX_DELAY / 2) * channels_out);
        } else if over > 0 && quiet && self.steady > SETTLE {
            let k = over.min(256).min(s.outbox.len() / channels_out);
            let next = &mut self.frames_out[..k * channels_out];
            if s.outbox.peek(next) && mean_square_of(next, channels_out, processed) < QUIET {
                s.outbox.skip(k * channels_out);
            }
        }
    }
}

/// Mean square of the first `processed` channels of interleaved `frames`.
fn mean_square_of(frames: &[f32], channels: usize, processed: usize) -> f32 {
    if frames.is_empty() || processed == 0 {
        return 0.0;
    }
    let mut sum = 0.0;
    for frame in frames.chunks_exact(channels) {
        for v in &frame[..processed] {
            sum += v * v;
        }
    }
    sum / (frames.len() / channels * processed) as f32
}

fn work(s: &Shared, mut worker: Worker) {
    let w = worker.w;
    let channels_in = w.audio_in.len();
    let processed = w.audio_out.len();
    let channels_out = processed + channels_in;
    let mut frames_in = vec![0.0f32; BATCH_BLOCKS * WORK_BLOCK * channels_in];
    let mut frames_out = vec![0.0f32; BATCH_BLOCKS * WORK_BLOCK * channels_out];
    let mut generation = u32::MAX;
    let mut active = false;
    let mut busy_since = Instant::now();
    // Whether the worker blocked since its last run.
    let mut rested = true;
    let (Some(inner_run), Some(inner_connect)) = (w.inner.run, w.inner.connect_port) else {
        return;
    };
    // Connected on the thread that owns the buffers now: a pointer taken
    // before `worker` moved here would not survive the move. The audio inputs
    // are connected before each run, after they are filled.
    // SAFETY: every buffer is owned by `worker` and keeps its address while
    // the worker runs the inner instance. They drop before the inner
    // `cleanup`, and no plugin this crate wraps reads a port there.
    unsafe {
        for (buffer, &port) in worker.audio_out.iter_mut().zip(&w.audio_out) {
            inner_connect(worker.handle, port as c_ulong, buffer.as_mut_ptr());
        }
        for (k, &port) in w.control_out.iter().enumerate() {
            inner_connect(
                worker.handle,
                port as c_ulong,
                &raw mut worker.control_out[k],
            );
        }
    }
    while !s.stop.load(Ordering::Acquire) {
        let now = s.generation.load(Ordering::Acquire);
        if now != generation {
            generation = now;
            let old = s.reset_at.load(Ordering::Relaxed);
            s.inbox
                .skip(old.saturating_sub(s.inbox.read.load(Ordering::Relaxed)));
            s.out_reset_at
                .store(s.outbox.written.load(Ordering::Relaxed), Ordering::Relaxed);
            s.out_generation.store(now, Ordering::Release);
            // SAFETY: the inner instance is this thread's alone.
            unsafe {
                if active && let Some(deactivate) = w.inner.deactivate {
                    deactivate(worker.handle);
                }
                if let Some(activate) = w.inner.activate {
                    activate(worker.handle);
                }
            }
            active = true;
        }
        // Hopelessly behind: the oldest goes unprocessed, so the delay
        // stays bounded.
        let mut waiting = s.inbox.len() / channels_in.max(1);
        if waiting > MAX_DELAY {
            // An `activate` since the loop's top: the new stream's frames may
            // be among the oldest here, and its reset decides what goes.
            if s.generation.load(Ordering::Acquire) != generation {
                continue;
            }
            s.inbox.skip((waiting - MAX_DELAY / 2) * channels_in);
            waiting = MAX_DELAY / 2;
        }
        if waiting < w.least {
            // A wake-up token left by an earlier `unpark` returns at once
            // without blocking, which RTKit's limit does not count as a rest.
            let parked = Instant::now();
            std::thread::park();
            if parked.elapsed() >= RESTED {
                busy_since = Instant::now();
                rested = true;
            }
            continue;
        }
        // Whole worker blocks, all that wait up to a batch.
        let n = (waiting / WORK_BLOCK * WORK_BLOCK).min(w.most);
        let overdue = waiting.saturating_sub(w.least + s.host_block.load(Ordering::Relaxed));
        // A batch runs longer than a block: it starts after a rest, so its run
        // alone is all the computing between two.
        if (n > w.least && !rested) || busy_since.elapsed() > BLOCK_AT_LEAST {
            std::thread::sleep(Duration::from_micros(500));
            busy_since = Instant::now();
        }
        rested = false;
        let frames_in = &mut frames_in[..n * channels_in];
        let frames_out = &mut frames_out[..n * channels_out];
        s.inbox.peek(frames_in);
        // An `activate` since the loop's top: these may be the new stream's
        // first frames, which the reset keeps.
        if s.generation.load(Ordering::Acquire) != generation {
            continue;
        }
        s.inbox.skip(frames_in.len());
        for (c, (buffer, &port)) in worker.audio_in.iter_mut().zip(&w.audio_in).enumerate() {
            for (k, v) in buffer[..n].iter_mut().enumerate() {
                *v = frames_in[k * channels_in + c];
            }
            // Connected after the fill, which a pointer taken before would not
            // survive, and left unconnected where the host's port is.
            let p = if s.audio_in_connected[c].load(Ordering::Relaxed) {
                buffer.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            // SAFETY: the inner instance is this thread's alone, and the
            // buffer lives in `worker`.
            unsafe { inner_connect(worker.handle, port as c_ulong, p) };
        }
        for (k, (slot, &port)) in s.control_in.iter().zip(&w.control_in).enumerate() {
            let value = f32::from_bits(slot.load(Ordering::Relaxed));
            worker.control_in[k] = value;
            let p: *mut f32 = if value.is_nan() {
                std::ptr::null_mut()
            } else {
                &raw mut worker.control_in[k]
            };
            // SAFETY: the inner instance is this thread's alone, and the value
            // lives in `worker`.
            unsafe { inner_connect(worker.handle, port as c_ulong, p) };
        }
        if let Some(before_run) = w.before_run {
            // SAFETY: the inner instance is this thread's alone.
            unsafe { before_run(worker.handle, overdue) };
        }
        // SAFETY: every port is connected to a buffer of `BATCH_BLOCKS *
        // WORK_BLOCK` samples or a value `worker` owns, and `n` is no more.
        unsafe { inner_run(worker.handle, n as c_ulong) };
        for (slot, &value) in s.control_out.iter().zip(worker.control_out.iter()) {
            slot.store(value.to_bits(), Ordering::Relaxed);
        }
        for k in 0..n {
            for (c, buffer) in worker.audio_out.iter().enumerate() {
                frames_out[k * channels_out + c] = buffer[k];
            }
            for c in 0..channels_in {
                frames_out[k * channels_out + processed + c] = frames_in[k * channels_in + c];
            }
        }
        // A block of a stream `activate` ended goes unplayed; one the reset
        // overtakes after this check sits before `out_reset_at`.
        if s.generation.load(Ordering::Acquire) != generation {
            continue;
        }
        // A full outbox means an audio thread that stopped reading.
        s.outbox.push(frames_out);
    }
    if active && let Some(deactivate) = w.inner.deactivate {
        // SAFETY: as above; the instance is cleaned up after this thread ends.
        unsafe { deactivate(worker.handle) };
    }
}

unsafe extern "C" fn cleanup(h: *mut c_void) {
    if h.is_null() {
        return;
    }
    // SAFETY: the host calls cleanup once with a handle from `instantiate`.
    let mut instance = unsafe { Box::from_raw(h.cast::<Instance>()) };
    instance.shared.stop.store(true, Ordering::Release);
    instance.shared.wake();
    if let Some(worker) = instance.worker.take() {
        let _ = worker.join();
    }
    if let Some(inner_cleanup) = instance.w.inner.cleanup {
        // SAFETY: the worker that used the inner instance has ended.
        unsafe { inner_cleanup(instance.inner_handle) };
    }
}

/// The calling thread at real-time priority 1, above every ordinary thread:
/// by itself where the process may, else through RTKit. Without either it
/// stays an ordinary thread.
fn realtime_self() {
    // Miri runs no scheduler calls; the tests then check the queues alone.
    if cfg!(miri) {
        return;
    }
    let param = libc::sched_param { sched_priority: 1 };
    // SAFETY: plain values for the calling thread.
    let own = unsafe {
        libc::pthread_setschedparam(
            libc::pthread_self(),
            libc::SCHED_FIFO | libc::SCHED_RESET_ON_FORK,
            &param,
        )
    };
    if own != 0 {
        // SAFETY: no preconditions.
        rtkit_realtime(unsafe { libc::gettid() }, 1);
    }
}

/// Ask RTKit for real-time `priority` for thread `tid` of this process, over
/// the libdbus PipeWire's real-time module loads; whether it was granted.
/// Blocks until RTKit answers, a second at most.
pub fn rtkit_realtime(tid: libc::pid_t, priority: u32) -> bool {
    type BusGet = unsafe extern "C" fn(c_int, *mut c_void) -> *mut c_void;
    type NewCall = unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        *const c_char,
        *const c_char,
    ) -> *mut c_void;
    type AppendArgs = unsafe extern "C" fn(*mut c_void, c_int, ...) -> u32;
    type SendBlock =
        unsafe extern "C" fn(*mut c_void, *mut c_void, c_int, *mut c_void) -> *mut c_void;
    type Unref = unsafe extern "C" fn(*mut c_void);
    type SetExit = unsafe extern "C" fn(*mut c_void, u32);
    const BUS_SYSTEM: c_int = 1;
    const TYPE_UINT64: c_int = b't' as c_int;
    const TYPE_UINT32: c_int = b'u' as c_int;
    // The worker processes nothing until RTKit answers.
    const RTKIT_TIMEOUT_MS: c_int = 1000;
    // SAFETY: a terminated name; the library stays loaded for the process.
    let lib = unsafe {
        libc::dlopen(
            c"libdbus-1.so.3".as_ptr(),
            libc::RTLD_NOW | libc::RTLD_NOLOAD,
        )
    };
    if lib.is_null() {
        return false;
    }
    let symbol = |name: &CStr| {
        // SAFETY: as above.
        let found = unsafe { libc::dlsym(lib, name.as_ptr()) };
        (!found.is_null()).then_some(found)
    };
    let (
        Some(error_init),
        Some(error_free),
        Some(bus_get),
        Some(set_exit),
        Some(new_call),
        Some(append),
        Some(send),
        Some(unref_message),
        Some(close),
        Some(unref_connection),
    ) = (
        symbol(c"dbus_error_init"),
        symbol(c"dbus_error_free"),
        symbol(c"dbus_bus_get_private"),
        symbol(c"dbus_connection_set_exit_on_disconnect"),
        symbol(c"dbus_message_new_method_call"),
        symbol(c"dbus_message_append_args"),
        symbol(c"dbus_connection_send_with_reply_and_block"),
        symbol(c"dbus_message_unref"),
        symbol(c"dbus_connection_close"),
        symbol(c"dbus_connection_unref"),
    )
    else {
        return false;
    };
    // SAFETY: libdbus's documented signatures.
    let (
        error_init,
        error_free,
        bus_get,
        set_exit,
        new_call,
        append,
        send,
        unref_message,
        close,
        unref_connection,
    ): (
        Unref,
        Unref,
        BusGet,
        SetExit,
        NewCall,
        AppendArgs,
        SendBlock,
        Unref,
        Unref,
        Unref,
    ) = unsafe {
        (
            std::mem::transmute::<*mut c_void, Unref>(error_init),
            std::mem::transmute::<*mut c_void, Unref>(error_free),
            std::mem::transmute::<*mut c_void, BusGet>(bus_get),
            std::mem::transmute::<*mut c_void, SetExit>(set_exit),
            std::mem::transmute::<*mut c_void, NewCall>(new_call),
            std::mem::transmute::<*mut c_void, AppendArgs>(append),
            std::mem::transmute::<*mut c_void, SendBlock>(send),
            std::mem::transmute::<*mut c_void, Unref>(unref_message),
            std::mem::transmute::<*mut c_void, Unref>(close),
            std::mem::transmute::<*mut c_void, Unref>(unref_connection),
        )
    };
    // Room for a DBusError: a few pointers and flags.
    let mut error = [0u64; 8];
    let pid = u64::from(std::process::id());
    let tid = tid as u64;
    // SAFETY: every pointer comes from libdbus and goes back to it once; the
    // argument list ends with DBUS_TYPE_INVALID.
    unsafe {
        error_init(error.as_mut_ptr().cast());
        let connection = bus_get(BUS_SYSTEM, error.as_mut_ptr().cast());
        if connection.is_null() {
            error_free(error.as_mut_ptr().cast());
            return false;
        }
        set_exit(connection, 0);
        let call = new_call(
            c"org.freedesktop.RealtimeKit1".as_ptr(),
            c"/org/freedesktop/RealtimeKit1".as_ptr(),
            c"org.freedesktop.RealtimeKit1".as_ptr(),
            c"MakeThreadRealtimeWithPID".as_ptr(),
        );
        let reply = if call.is_null()
            || append(
                call,
                TYPE_UINT64,
                &raw const pid,
                TYPE_UINT64,
                &raw const tid,
                TYPE_UINT32,
                &raw const priority,
                0,
            ) == 0
        {
            std::ptr::null_mut()
        } else {
            send(
                connection,
                call,
                RTKIT_TIMEOUT_MS,
                error.as_mut_ptr().cast(),
            )
        };
        if !call.is_null() {
            unref_message(call);
        }
        if !reply.is_null() {
            unref_message(reply);
        }
        close(connection);
        unref_connection(connection);
        error_free(error.as_mut_ptr().cast());
        !reply.is_null()
    }
}

#[cfg(test)]
mod tests;
