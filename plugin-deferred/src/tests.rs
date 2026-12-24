use super::*;
use plugin_guard::ladspa::{PORT_CONTROL, PortNames};
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;

#[path = "../../testdata/heap_calls.rs"]
mod heap_calls;

/// The inner stand-in: `Output = Input × gain`, a `latency` of 7, and a
/// sleep of `STALL_MS` per run while it is set, and `BURN_MS` of computing.
const INNER_PORTS: usize = 4;
static STALL_MS: AtomicU64 = AtomicU64::new(0);
static BURN_MS: AtomicU64 = AtomicU64::new(0);
/// While set, a run waits in the inner plugin.
static HELD: AtomicBool = AtomicBool::new(false);
/// The frames of every run together.
static FRAMES_RUN: AtomicUsize = AtomicUsize::new(0);
/// The longest and the shortest run the inner plugin was given.
static LONGEST_RUN: AtomicUsize = AtomicUsize::new(0);
static SHORTEST_RUN: AtomicUsize = AtomicUsize::new(usize::MAX);
/// The most frames of input overdue that a run was told of.
static MOST_OVERDUE: AtomicUsize = AtomicUsize::new(0);
/// Whether a run found its input port unconnected.
static INPUT_UNCONNECTED: AtomicBool = AtomicBool::new(false);

/// The stand-in's `before_run`.
unsafe fn note_overdue(_: *mut c_void, overdue: usize) {
    MOST_OVERDUE.fetch_max(overdue, Ordering::Relaxed);
}
/// The stall is every instance's: the tests that run one take turns.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Inner {
    ports: [*mut f32; INNER_PORTS],
}

unsafe extern "C" fn inner_instantiate(_: *const Descriptor, _: c_ulong) -> *mut c_void {
    Box::into_raw(Box::new(Inner {
        ports: [std::ptr::null_mut(); INNER_PORTS],
    }))
    .cast()
}
unsafe extern "C" fn inner_connect(h: *mut c_void, port: c_ulong, data: *mut f32) {
    // SAFETY: a handle `inner_instantiate` made.
    unsafe { (*h.cast::<Inner>()).ports[port as usize] = data };
}
unsafe extern "C" fn inner_run(h: *mut c_void, n: c_ulong) {
    LONGEST_RUN.fetch_max(n as usize, Ordering::Relaxed);
    SHORTEST_RUN.fetch_min(n as usize, Ordering::Relaxed);
    FRAMES_RUN.fetch_add(n as usize, Ordering::Relaxed);
    while HELD.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let stall = STALL_MS.load(Ordering::Relaxed);
    if stall > 0 {
        std::thread::sleep(Duration::from_millis(stall));
    }
    let burn = Duration::from_millis(BURN_MS.load(Ordering::Relaxed));
    let started = Instant::now();
    while started.elapsed() < burn {
        std::hint::spin_loop();
    }
    // SAFETY: a handle `inner_instantiate` made, its audio ports connected to
    // `n` samples and its controls to one float or null.
    unsafe {
        let [input, output, gain, latency] = (*h.cast::<Inner>()).ports;
        let gain = if gain.is_null() { 1.0 } else { *gain };
        if input.is_null() {
            INPUT_UNCONNECTED.store(true, Ordering::Relaxed);
        }
        for k in 0..n as usize {
            let x = if input.is_null() { 0.0 } else { *input.add(k) };
            *output.add(k) = x * gain;
        }
        *latency = 7.0;
    }
}
unsafe extern "C" fn inner_cleanup(h: *mut c_void) {
    // SAFETY: a handle `inner_instantiate` made, cleaned up once.
    drop(unsafe { Box::from_raw(h.cast::<Inner>()) });
}

static KINDS: [c_int; INNER_PORTS] = [
    PORT_INPUT | PORT_AUDIO,
    PORT_OUTPUT | PORT_AUDIO,
    PORT_INPUT | PORT_CONTROL,
    PORT_OUTPUT | PORT_CONTROL,
];
static NAMES: PortNames<INNER_PORTS> = PortNames::new([c"Input", c"Output", c"gain", c"latency"]);
static HINTS: [Hint; INNER_PORTS] = [Hint::NONE; INNER_PORTS];
static INNER: Descriptor = Descriptor {
    unique_id: 1,
    label: c"stand_in".as_ptr(),
    properties: 0,
    name: c"stand-in".as_ptr(),
    maker: c"".as_ptr(),
    copyright: c"".as_ptr(),
    port_count: INNER_PORTS as c_ulong,
    port_descriptors: KINDS.as_ptr(),
    port_names: NAMES.as_ptr(),
    port_range_hints: HINTS.as_ptr(),
    implementation_data: std::ptr::null_mut(),
    instantiate: Some(inner_instantiate),
    connect_port: Some(inner_connect),
    activate: None,
    run: Some(inner_run),
    run_adding: None,
    set_run_adding_gain: None,
    deactivate: None,
    cleanup: Some(inner_cleanup),
};

fn wrapped() -> &'static Deferred {
    static WRAPPED: OnceLock<Deferred> = OnceLock::new();
    WRAPPED.get_or_init(|| {
        let pacing = Pacing {
            least_blocks: 1,
            compute_blocks: 1,
            most_blocks: BATCH_BLOCKS,
            before_run: Some(note_overdue),
        };
        // SAFETY: the stand-in's static descriptor, its `before_run` taking
        // no handle.
        unsafe { wrap(&INNER, c"stand_in_deferred", 2, pacing) }
    })
}

/// The longest block a test plays.
const MAX_TEST_BLOCK: usize = 2 * MAX_BLOCK;

/// How a test hands the worker time between runs.
#[derive(Clone, Copy)]
enum Pace {
    /// Each run waits until the worker has processed every whole worker
    /// block of input: a worker that keeps up however loaded the machine is.
    Drain,
    /// Each run comes one block of real time after the last.
    RealTime,
    /// Each run follows the last at once, whatever the worker has done.
    AtOnce,
}

/// Waits for a worker to bring about what `done` tells.
fn wait_until(done: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !done() {
        assert!(Instant::now() < deadline, "the worker stopped");
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// One host and one deferred instance.
struct Host {
    h: *mut c_void,
    input: Vec<f32>,
    output: Vec<f32>,
    delayed: Vec<f32>,
    gain: f32,
    latency: f32,
    /// Whether the host connects the audio input.
    input_connected: bool,
}

impl Host {
    fn new(gain: f32) -> Box<Self> {
        Self::of(wrapped(), gain)
    }

    fn of(w: &'static Deferred, gain: f32) -> Box<Self> {
        // SAFETY: the descriptor `wrap` made, as a host passes it.
        let h = unsafe { instantiate(w.descriptor(), 48_000) };
        assert!(!h.is_null());
        let mut host = Box::new(Host {
            h,
            input: vec![0.0; MAX_TEST_BLOCK],
            output: vec![0.0; MAX_TEST_BLOCK],
            delayed: vec![0.0; MAX_TEST_BLOCK],
            gain,
            latency: -1.0,
            input_connected: true,
        });
        host.connect_ports();
        // SAFETY: a live instance, every port connected.
        unsafe { activate(h) };
        host
    }

    /// Connects every port, as a host does before a run: a pointer taken
    /// before a write through `&mut self` would not survive it.
    fn connect_ports(&mut self) {
        // SAFETY: the buffers live in the box as long as the instance.
        unsafe {
            let input = if self.input_connected {
                self.input.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            connect(self.h, 0, input);
            connect(self.h, 1, self.output.as_mut_ptr());
            connect(self.h, 2, &raw mut self.gain);
            connect(self.h, 3, &raw mut self.latency);
            connect(self.h, 4, self.delayed.as_mut_ptr());
        }
    }

    /// Run `input` in blocks of `block` frames, paced by `pace`.
    fn play(&mut self, input: &[f32], block: usize, pace: Pace) -> (Vec<f32>, Vec<f32>) {
        let (mut out, mut delayed) = (Vec::new(), Vec::new());
        for piece in input.chunks(block) {
            if let Pace::Drain = pace {
                self.drain();
            }
            self.input[..piece.len()].copy_from_slice(piece);
            self.connect_ports();
            // SAFETY: a live instance, every port connected.
            unsafe { run(self.h, piece.len() as c_ulong) };
            out.extend_from_slice(&self.output[..piece.len()]);
            delayed.extend_from_slice(&self.delayed[..piece.len()]);
            if let Pace::RealTime = pace {
                std::thread::sleep(Duration::from_secs_f64(piece.len() as f64 / 48_000.0));
            }
        }
        (out, delayed)
    }

    /// Wait until the worker has taken all the input its least run allows
    /// and pushed the output of all it took: the stand-in has one input, the
    /// outbox two channels.
    fn drain(&self) {
        // SAFETY: a live instance.
        let instance = unsafe { &*self.h.cast::<Instance>() };
        let (shared, least) = (&instance.shared, instance.w.least);
        wait_until(|| {
            let pushed = shared.outbox.written.load(Ordering::Acquire) / 2;
            let taken = shared.inbox.read.load(Ordering::Acquire);
            let fed = shared.inbox.written.load(Ordering::Acquire);
            fed - taken < least && pushed == taken
        });
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        // SAFETY: the instance, cleaned up once.
        unsafe { cleanup(self.h) };
    }
}

fn ramp(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i % 1000) as f32 + 1.0) / 1000.0)
        .collect()
}

/// The published descriptor: its own label and id, the inner ports, then
/// the delayed copy of the input.
#[test]
fn delayed_input_port_appended() {
    let w = wrapped();
    // SAFETY: the descriptor `wrap` made.
    let desc = unsafe { &*w.descriptor() };
    assert_eq!(desc.port_count, 5);
    // SAFETY: as above.
    let (label, last) = unsafe {
        (
            CStr::from_ptr(desc.label),
            CStr::from_ptr(*desc.port_names.add(4)),
        )
    };
    assert_eq!((label, last), (c"stand_in_deferred", c"Input (delayed)"));
    assert_eq!(desc.unique_id, 2);
}

/// A worker that keeps up: the output is the inner plugin's, the slack
/// later, the delayed port the input as late, and `latency` says both, for
/// blocks past [`MAX_BLOCK`] too.
#[test]
fn output_is_inner_one_slack_late() {
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for block in [256, 2 * MAX_BLOCK] {
        let slack = block + 2 * WORK_BLOCK;
        let mut host = Host::new(2.0);
        let input = ramp(48_000.max(8 * block));
        let (out, delayed) = host.play(&input, block, Pace::Drain);
        for (k, &x) in input[..input.len() - slack].iter().enumerate() {
            assert_eq!(out[k + slack], 2.0 * x, "frame {k} of blocks of {block}");
            assert_eq!(delayed[k + slack], x, "frame {k} of blocks of {block}");
        }
        assert!(out[..slack].iter().all(|&v| v == 0.0));
        assert_eq!(host.latency, 7.0 + slack as f32);
    }
}

/// The delayed copy carries the input as the inner plugin hears it: what
/// is not finite as silence, and beyond ±8 clamped.
#[test]
fn delayed_input_is_sanitized() {
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let block = 256;
    let slack = block + 2 * WORK_BLOCK;
    let mut host = Host::new(1.0);
    let mut input = ramp(9_600);
    input[100] = f32::NAN;
    input[101] = 1e9;
    let (_, delayed) = host.play(&input, block, Pace::Drain);
    assert_eq!(delayed[100 + slack], 0.0);
    assert_eq!(delayed[101 + slack], 8.0);
}

/// An input the host leaves unconnected reaches the inner plugin
/// unconnected, not as a silent buffer it would take for a signal.
#[test]
fn unconnected_input_stays_unconnected() {
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut host = Host::new(1.0);
    host.play(&ramp(2_400), 480, Pace::Drain);
    assert!(!INPUT_UNCONNECTED.load(Ordering::Relaxed));
    host.input_connected = false;
    host.play(&ramp(4_800), 480, Pace::Drain);
    assert!(INPUT_UNCONNECTED.load(Ordering::Relaxed));
}

/// The audio thread's run allocates nothing.
#[test]
fn run_never_allocates() {
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut host = Host::new(1.0);
    let input = ramp(48_000);
    host.play(&input[..4096], 512, Pace::Drain);
    let mut calls = 0;
    for piece in input.as_chunks::<512>().0 {
        host.input[..512].copy_from_slice(piece);
        // SAFETY: a live instance, every port connected.
        calls += heap_calls::heap_calls(|| unsafe { run(host.h, 512) });
    }
    assert_eq!(calls, 0);
}

/// A worker that falls behind costs silence, never a lost frame, and the
/// delay grows; a quiet stretch takes it back to the slack.
#[test]
fn late_worker_delays_then_catches_up() {
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let block = 480;
    let slack = block + 2 * WORK_BLOCK;
    let mut host = Host::new(1.0);
    let loud = vec![0.5f32; 24_000];
    host.play(&loud, block, Pace::Drain);
    // A block that takes 200 ms while the host plays five, 50 ms: behind
    // the 30 ms slack unless a loaded machine sleeps the host four times as
    // long, and under `MAX_DELAY`, as the host then waits for the worker.
    STALL_MS.store(200, Ordering::Relaxed);
    let (stalled, _) = host.play(&loud[..5 * block], block, Pace::RealTime);
    STALL_MS.store(0, Ordering::Relaxed);
    assert!(stalled.contains(&0.0), "the stall played silence");
    let (rest, _) = host.play(&vec![0.5; 48_000], block, Pace::Drain);
    assert!(
        rest.iter().all(|&v| v == 0.5),
        "a loud frame was lost or late again"
    );
    // A pause soon after keeps the delay, so the next phrase is not cut again.
    host.play(&vec![0.0; 48_000], block, Pace::Drain);
    let (kept, _) = host.play(&vec![0.5; 9_600], block, Pace::Drain);
    let first = kept.iter().position(|&v| v == 0.5).expect("the loud part");
    assert!(
        first > slack + WORK_BLOCK,
        "{first} frames late, slack {slack}"
    );
    assert!(
        kept[first..].iter().all(|&v| v == 0.5),
        "the next phrase was cut"
    );
    // A long pause alone keeps it: the worker has to keep up through sound.
    host.play(&vec![0.0; SETTLE + 48_000], block, Pace::Drain);
    let (still, _) = host.play(&vec![0.5; 9_600], block, Pace::Drain);
    let first = still.iter().position(|&v| v == 0.5).expect("the loud part");
    assert!(
        first > slack + WORK_BLOCK,
        "{first} frames late, slack {slack}"
    );
    // `SETTLE` of sound without a late worker, then a pause: back to the slack.
    host.play(&vec![0.5; SETTLE], block, Pace::Drain);
    host.play(&vec![0.0; 48_000], block, Pace::Drain);
    let (back, _) = host.play(&vec![0.5; 9_600], block, Pace::Drain);
    let first = back.iter().position(|&v| v == 0.5).expect("the loud part");
    assert!(
        first <= slack + WORK_BLOCK,
        "{first} frames late, slack {slack}"
    );
}

/// A host block larger than the first widens the slack for good: speech
/// after a quiet stretch never starts with a gap.
#[test]
fn larger_block_widens_slack() {
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut host = Host::new(1.0);
    host.play(&vec![0.5; 24_000], 256, Pace::Drain);
    host.play(&vec![0.5; 48_000], 2048, Pace::Drain);
    host.play(&vec![0.0; 48_000], 2048, Pace::Drain);
    let (back, _) = host.play(&vec![0.5; 48_000], 2048, Pace::Drain);
    let first = back.iter().position(|&v| v == 0.5).expect("the loud part");
    assert!(
        back[first..].iter().all(|&v| v == 0.5),
        "a gap after the onset"
    );
    assert_eq!(host.latency, 7.0 + (2048 + 2 * WORK_BLOCK) as f32);
}

/// `activate` while the worker is inside a block of the old stream: that
/// block never plays in the new one.
#[test]
fn reactivation_drops_old_stream() {
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let block = 480;
    let mut host = Host::new(1.0);
    host.play(&vec![0.5; 9_600], block, Pace::Drain);
    STALL_MS.store(40, Ordering::Relaxed);
    host.play(&vec![0.5; 4_800], block, Pace::RealTime);
    // SAFETY: a live instance, between runs.
    unsafe { activate(host.h) };
    STALL_MS.store(0, Ordering::Relaxed);
    let (out, delayed) = host.play(&vec![0.25; 24_000], block, Pace::RealTime);
    assert!(
        !out.contains(&0.5) && !delayed.contains(&0.5),
        "the old stream played after activate"
    );
    assert!(out.contains(&0.25), "the new stream never played");
}

/// A worker that keeps up tells the plugin of no overdue input; one stalled
/// tells it how far behind it is before it claims the batch.
#[test]
fn before_run_tells_overdue() {
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let block = 480;
    let mut host = Host::new(1.0);
    host.play(&vec![0.5; 9_600], block, Pace::Drain);
    MOST_OVERDUE.store(0, Ordering::Relaxed);
    host.play(&vec![0.5; 9_600], block, Pace::Drain);
    assert_eq!(MOST_OVERDUE.load(Ordering::Relaxed), 0);
    STALL_MS.store(200, Ordering::Relaxed);
    host.play(&vec![0.5; 5 * block], block, Pace::RealTime);
    STALL_MS.store(0, Ordering::Relaxed);
    host.play(&vec![0.5; 9_600], block, Pace::Drain);
    // At least two blocks overdue, past the least run and the host block.
    assert!(MOST_OVERDUE.load(Ordering::Relaxed) >= 2 * WORK_BLOCK);
}

/// A worker behind takes the blocks waiting in one run, a batch at most, and
/// loses no frame: a keeping-up worker runs one block at a time.
#[test]
fn behind_worker_batches_blocks() {
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let block = 480;
    let mut host = Host::new(1.0);
    host.play(&vec![0.5; 9_600], block, Pace::Drain);
    LONGEST_RUN.store(0, Ordering::Relaxed);
    host.play(&vec![0.5; 9_600], block, Pace::Drain);
    assert_eq!(LONGEST_RUN.load(Ordering::Relaxed), WORK_BLOCK);
    STALL_MS.store(200, Ordering::Relaxed);
    host.play(&vec![0.5; 5 * block], block, Pace::RealTime);
    STALL_MS.store(0, Ordering::Relaxed);
    let (rest, _) = host.play(&vec![0.5; 48_000], block, Pace::Drain);
    let longest = LONGEST_RUN.load(Ordering::Relaxed);
    assert!(
        (2 * WORK_BLOCK..=BATCH_BLOCKS * WORK_BLOCK).contains(&longest),
        "longest run {longest}"
    );
    assert!(rest.iter().all(|&v| v == 0.5), "a frame was lost or late");
}

/// Input overdue past [`MAX_DELAY`] is dropped down to half of it.
#[test]
fn overdue_input_goes_unprocessed() {
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut host = Host::new(1.0);
    // SAFETY: a live instance.
    let shared = unsafe { &*host.h.cast::<Instance>() }.shared.clone();
    FRAMES_RUN.store(0, Ordering::Relaxed);
    HELD.store(true, Ordering::Relaxed);
    host.play(&[0.5; WORK_BLOCK], WORK_BLOCK, Pace::AtOnce);
    wait_until(|| FRAMES_RUN.load(Ordering::Relaxed) > 0);
    host.play(&[0.5; MAX_DELAY + WORK_BLOCK], WORK_BLOCK, Pace::AtOnce);
    HELD.store(false, Ordering::Relaxed);
    wait_until(|| shared.inbox.len() < WORK_BLOCK);
    // Joins the worker, so the last run has counted its frames.
    drop(host);
    let ran = FRAMES_RUN.load(Ordering::Relaxed);
    assert_eq!(ran, WORK_BLOCK + MAX_DELAY / 2);
}

/// A host block past [`MAX_DELAY`] is no delay of the worker's: it runs whole.
#[test]
fn block_past_the_limit_runs_whole() {
    const BLOCK: usize = 12_000;
    const { assert!(BLOCK > MAX_DELAY) };
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut host = Host::new(1.0);
    // SAFETY: a live instance.
    let shared = unsafe { &*host.h.cast::<Instance>() }.shared.clone();
    FRAMES_RUN.store(0, Ordering::Relaxed);
    HELD.store(true, Ordering::Relaxed);
    host.play(&[0.5; WORK_BLOCK], WORK_BLOCK, Pace::AtOnce);
    wait_until(|| FRAMES_RUN.load(Ordering::Relaxed) > 0);
    host.play(&[0.5; BLOCK], BLOCK, Pace::AtOnce);
    HELD.store(false, Ordering::Relaxed);
    wait_until(|| shared.inbox.len() < WORK_BLOCK);
    // Joins the worker, so the last run has counted its frames.
    drop(host);
    assert_eq!(FRAMES_RUN.load(Ordering::Relaxed), WORK_BLOCK + BLOCK);
}

/// Output further behind than [`MAX_DELAY`] past the slack skips ahead at once,
/// through sound.
#[test]
fn overdue_output_skips_through_sound() {
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut host = Host::new(1.0);
    host.play(&vec![0.5; 9_600], WORK_BLOCK, Pace::Drain);
    host.drain();
    // SAFETY: a live instance, between runs.
    let instance = unsafe { &mut *host.h.cast::<Instance>() };
    let shared = instance.shared.clone();
    shared.stop.store(true, Ordering::Release);
    instance.wake();
    instance.worker.take().unwrap().join().unwrap();
    let allowed = instance.shared.slack.load(Ordering::Relaxed) + WORK_BLOCK;
    // The stand-in's output and the delayed input, interleaved.
    let waiting = vec![0.5; 2 * (allowed + 2 * MAX_DELAY)];
    assert!(shared.outbox.push(&waiting));
    host.play(&[0.5; WORK_BLOCK], WORK_BLOCK, Pace::AtOnce);
    let behind = shared.inbox.len() + shared.outbox.len() / 2;
    assert_eq!(behind, allowed + MAX_DELAY / 2);
}

/// A NaN control, as one the host left unconnected travels, is a null port to
/// the inner plugin.
#[test]
fn nan_control_reaches_unconnected() {
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut host = Host::new(f32::NAN);
    let (out, _) = host.play(&[0.5; 9_600], 480, Pace::Drain);
    assert_eq!(out.last(), Some(&0.5));
}

#[test]
fn full_queue_refuses_samples() {
    let ring = Ring::new();
    assert!(ring.push(&vec![0.5; RING]));
    assert!(!ring.push(&[0.25]));
    let mut first = [0.0];
    assert!(ring.peek(&mut first));
    assert_eq!((first, ring.len()), ([0.5], RING));
}

/// Both threads of the team compute at once; only the worker's is flushed, as
/// the caller's floating-point environment is the host's.
#[test]
#[cfg(target_arch = "x86_64")]
fn team_workers_flush_denormals() {
    use std::hint::black_box;
    let mut team = team::Team::new(1, "team-test");
    let both = std::sync::Barrier::new(2);
    let halves = [const { AtomicU32::new(u32::MAX) }; 2];
    team.run(2, &|_, thread| {
        both.wait();
        let half = black_box(f32::MIN_POSITIVE) * black_box(0.5);
        halves[thread].store(half.to_bits(), Ordering::Relaxed);
    });
    let [caller, worker] = halves.map(|half| f32::from_bits(half.into_inner()));
    assert_eq!((caller, worker), (f32::MIN_POSITIVE / 2.0, 0.0));
}

/// A plugin wrapped to run on at least four blocks never runs on fewer, and
/// its output comes that and its computing's blocks late, exactly.
#[test]
fn least_run_sets_slack() {
    static LONG: OnceLock<Deferred> = OnceLock::new();
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let w = LONG.get_or_init(|| {
        let pacing = Pacing {
            least_blocks: 4,
            compute_blocks: 3,
            most_blocks: 4,
            before_run: None,
        };
        // SAFETY: the stand-in's static descriptor.
        unsafe { wrap(&INNER, c"stand_in_long_deferred", 3, pacing) }
    });
    let block = 256;
    let slack = block + (4 + 3) * WORK_BLOCK;
    let mut host = Host::of(w, 2.0);
    let input = ramp(48_000);
    SHORTEST_RUN.store(usize::MAX, Ordering::Relaxed);
    let (out, _) = host.play(&input, block, Pace::Drain);
    assert!(SHORTEST_RUN.load(Ordering::Relaxed) >= 4 * WORK_BLOCK);
    for (k, &x) in input[..input.len() - slack].iter().enumerate() {
        assert_eq!(out[k + slack], 2.0 * x, "frame {k}");
    }
    assert_eq!(host.latency, 7.0 + slack as f32);
}

/// A process whose real-time CPU limit fits no run keeps its workers at
/// ordinary priority, a worker that inherits real time included; at real-time
/// priority the kernel would kill it at the first tick.
#[test]
#[cfg_attr(miri, ignore = "starts a process")]
fn short_realtime_limit_stays_ordinary() {
    // Where the process cannot set real-time priority, workers stay ordinary
    // whatever the limit, and there is nothing to prove.
    let may = std::thread::spawn(|| {
        let param = libc::sched_param { sched_priority: 1 };
        // SAFETY: plain values; 0 is this scratch thread.
        unsafe { libc::sched_setscheduler(0, libc::SCHED_FIFO, &raw const param) == 0 }
    });
    if !may.join().unwrap() {
        eprintln!("skipped: this account cannot set SCHED_FIFO");
        return;
    }
    for mode in ["zero", "inherit"] {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tests::short_realtime_limit_child", "--ignored"])
            .env("DEFERRED_SHORT_RTTIME", mode)
            .output()
            .unwrap();
        let report = String::from_utf8_lossy(&child.stdout);
        assert!(
            child.status.success() && report.contains("1 passed"),
            "{mode}: the child ended with {}: {report}",
            child.status
        );
    }
}

#[test]
#[ignore = "run by short_realtime_limit_stays_ordinary in a process of its own"]
fn short_realtime_limit_child() {
    let Some(mode) = std::env::var_os("DEFERRED_SHORT_RTTIME") else {
        return;
    };
    // The instance is made on a real-time thread, whose worker inherits it,
    // under a limit whose half is below the shortest the guard accepts.
    let inherit = mode == "inherit";
    let micros = if inherit { 10_000 } else { 0 };
    let short = libc::rlimit {
        rlim_cur: micros,
        rlim_max: micros,
    };
    // SAFETY: a valid limit, for this process alone.
    let set = unsafe { libc::setrlimit(libc::RLIMIT_RTTIME, &raw const short) };
    assert_eq!(set, 0);
    BURN_MS.store(20, Ordering::Relaxed);
    let set_policy = |policy, priority| {
        let param = libc::sched_param {
            sched_priority: priority,
        };
        // SAFETY: plain values; 0 is the calling thread.
        let set = unsafe { libc::sched_setscheduler(0, policy, &raw const param) };
        assert_eq!(set, 0);
    };
    std::thread::scope(|scope| {
        scope.spawn(|| {
            if inherit {
                set_policy(libc::SCHED_FIFO, 1);
            }
            let mut host = Host::new(1.0);
            if inherit {
                set_policy(libc::SCHED_OTHER, 0);
            }
            host.play(&vec![0.5; 4_800], 480, Pace::Drain);
            LONGEST_RUN.store(0, Ordering::Relaxed);
            STALL_MS.store(200, Ordering::Relaxed);
            host.play(&vec![0.5; 5 * 480], 480, Pace::RealTime);
            STALL_MS.store(0, Ordering::Relaxed);
            let (rest, _) = host.play(&vec![0.5; 4_800], 480, Pace::Drain);
            assert!(rest.iter().all(|&v| v == 0.5), "a frame was lost or late");
            // Behind, and batching as no limit applies.
            assert!(LONGEST_RUN.load(Ordering::Relaxed) > WORK_BLOCK);
            // While the instance lives; a thread that ends meanwhile is not
            // its worker.
            for task in std::fs::read_dir("/proc/self/task").unwrap() {
                let task = task.unwrap();
                let Ok(comm) = std::fs::read_to_string(task.path().join("comm")) else {
                    continue;
                };
                let tid: libc::pid_t = task.file_name().to_str().unwrap().parse().unwrap();
                // SAFETY: plain value; a thread of this process.
                let policy = unsafe { libc::sched_getscheduler(tid) } & !libc::SCHED_RESET_ON_FORK;
                assert!(
                    comm.trim_end() != "deferred" || policy == libc::SCHED_OTHER,
                    "worker {tid} at policy {policy}"
                );
            }
        });
    });
}

/// A plugin without audio input gives the worker no frames to pace it, so no
/// instance of it is made.
#[test]
fn inputless_plugin_refused() {
    static OUTPUT_ONLY: Descriptor = Descriptor {
        unique_id: 4,
        label: c"output_only".as_ptr(),
        properties: 0,
        name: c"output only".as_ptr(),
        maker: c"".as_ptr(),
        copyright: c"".as_ptr(),
        port_count: (INNER_PORTS - 1) as c_ulong,
        // SAFETY: the stand-in's ports past its audio input.
        port_descriptors: unsafe { KINDS.as_ptr().add(1) },
        // SAFETY: as above.
        port_names: unsafe { NAMES.as_ptr().add(1) },
        // SAFETY: as above.
        port_range_hints: unsafe { HINTS.as_ptr().add(1) },
        implementation_data: std::ptr::null_mut(),
        instantiate: Some(inner_instantiate),
        connect_port: Some(inner_connect),
        activate: None,
        run: Some(inner_run),
        run_adding: None,
        set_run_adding_gain: None,
        deactivate: None,
        cleanup: Some(inner_cleanup),
    };
    static WRAPPED: OnceLock<Deferred> = OnceLock::new();
    // SAFETY: a static descriptor of the stand-in's own callbacks.
    let w = WRAPPED.get_or_init(|| unsafe {
        wrap(&OUTPUT_ONLY, c"output_only_deferred", 4, Pacing::PER_BLOCK)
    });
    // SAFETY: the descriptor `wrap` made, as a host passes it.
    assert!(unsafe { instantiate(w.descriptor(), 48_000) }.is_null());
}

/// The worker calls these three; one the inner plugin lacks is refused before a
/// worker starts.
#[test]
fn missing_entry_point_refused() {
    static LACKING: [Descriptor; 3] = [
        Descriptor {
            instantiate: None,
            ..INNER
        },
        Descriptor {
            connect_port: None,
            ..INNER
        },
        Descriptor { run: None, ..INNER },
    ];
    for (k, inner) in LACKING.iter().enumerate() {
        // SAFETY: a static descriptor of the stand-in's own callbacks.
        let w = unsafe { wrap(inner, c"lacking_deferred", 5, Pacing::PER_BLOCK) };
        let w: &'static Deferred = Box::leak(Box::new(w));
        // SAFETY: the descriptor `wrap` made, as a host passes it.
        let h = unsafe { instantiate(w.descriptor(), 48_000) };
        assert!(h.is_null(), "descriptor {k}");
    }
}

/// Blocks waiting within the starting delay are not overdue when the host's block
/// grows or shrinks in mid stream: the delay stays the largest block's.
#[test]
fn changed_block_is_not_overdue() {
    let _turn = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut host = Host::new(1.0);
    FRAMES_RUN.store(0, Ordering::Relaxed);
    MOST_OVERDUE.store(0, Ordering::Relaxed);
    HELD.store(true, Ordering::Relaxed);
    host.play(&[0.5; WORK_BLOCK], WORK_BLOCK, Pace::AtOnce);
    wait_until(|| FRAMES_RUN.load(Ordering::Relaxed) > 0);
    host.play(&[0.5; MAX_BLOCK], MAX_BLOCK, Pace::AtOnce);
    host.play(&[0.5; 256], 256, Pace::AtOnce);
    HELD.store(false, Ordering::Relaxed);
    host.drain();
    assert_eq!(MOST_OVERDUE.load(Ordering::Relaxed), 0);
}
