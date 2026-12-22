//! LADSPA 1.1 plugin. The ABI uses int for bitfields and unsigned long for
//! indices. Output is the stream's, [`Stream::latency`] samples late: silence
//! until the first output sample is final. A change of the look-ahead port
//! starts the stream again at the new latency. The first five ports are
//! DPDFNet's, so a host drives either plugin through the same ones.
//! No initialization, locks, files, logging, worker waits or allocations in
//! run() once the stream's buffers have grown to the host's block.

use crate::{LOOKAHEADS, Model, Stream};
use ops::DenormalGuard;
use plugin_guard::{Guarded, input_sample, no_unwind};
use std::collections::VecDeque;
use std::ffi::{CStr, OsStr, OsString, c_char, c_int, c_ulong, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

const PORT_INPUT: c_int = 0x1;
const PORT_OUTPUT: c_int = 0x2;
const PORT_CONTROL: c_int = 0x4;
const PORT_AUDIO: c_int = 0x8;
const HINT_BOUNDED_BELOW: c_int = 0x1;
const HINT_BOUNDED_ABOVE: c_int = 0x2;
const HINT_TOGGLED: c_int = 0x4;
const HINT_INTEGER: c_int = 0x20;
const HINT_DEFAULT_MIDDLE: c_int = 0xC0;
const HINT_DEFAULT_MAXIMUM: c_int = 0x140;
// Port indices are public contract: hosts address controls by index, so new
// ports are only appended.
const PORT_COUNT: usize = 7;
const ATTENUATION_PORT: usize = 2;
const LATENCY_PORT: usize = 3;
const FAULT_PORT: usize = 4;
const LOOKAHEAD_PORT: usize = 5;
const PAUSE_PORT: usize = 6;
/// Frames one network call computes at most: a deferred worker's longest run.
const FRAMES_PER_CALL: usize = 8;
/// Host samples taken into the stream at once.
const SLICE: usize = crate::stream::RESERVED_PUSH / 2;
/// The look-ahead index a stream starts at, 20 ms.
const DEFAULT_LOOKAHEAD: usize = 1;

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

// SAFETY: the descriptor and all it points to are immutable statics the host
// may not change.
unsafe impl Sync for Descriptor {}

struct Names([*const c_char; PORT_COUNT]);
// SAFETY: the names point to immutable C string literals.
unsafe impl Sync for Names {}

static PORTS: [c_int; PORT_COUNT] = [
    PORT_INPUT | PORT_AUDIO,
    PORT_OUTPUT | PORT_AUDIO,
    PORT_INPUT | PORT_CONTROL,
    PORT_OUTPUT | PORT_CONTROL,
    PORT_OUTPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
];

static NAMES: Names = Names([
    c"Input".as_ptr(),
    c"Output".as_ptr(),
    c"Attenuation Limit (dB)".as_ptr(),
    c"latency".as_ptr(),
    c"Processing fault".as_ptr(),
    c"Look-ahead (0 none, 1 20 ms, 2 40 ms)".as_ptr(),
    c"Pause in silence".as_ptr(),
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
    // The voice alone by default.
    Hint {
        descriptor: HINT_BOUNDED_BELOW | HINT_BOUNDED_ABOVE | HINT_DEFAULT_MAXIMUM,
        lower: 0.0,
        upper: 100.0,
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
    // 20 ms, the look-ahead the model card recommends.
    Hint {
        descriptor: HINT_BOUNDED_BELOW | HINT_BOUNDED_ABOVE | HINT_INTEGER | HINT_DEFAULT_MIDDLE,
        lower: 0.0,
        upper: 2.0,
    },
    Hint {
        descriptor: HINT_TOGGLED,
        lower: 0.0,
        upper: 1.0,
    },
];

type Instantiate = unsafe extern "C" fn(*const Descriptor, c_ulong) -> *mut c_void;

const fn describe(
    unique_id: c_ulong,
    label: &'static CStr,
    name: &'static CStr,
    instantiate: Instantiate,
) -> Descriptor {
    Descriptor {
        unique_id,
        label: label.as_ptr(),
        // Not HARD_RT_CAPABLE: the run that completes a frame computes it, so
        // its cost is not proportional to its sample count.
        properties: 0,
        name: name.as_ptr(),
        maker: c"BigLinux".as_ptr(),
        copyright: c"MIT OR Apache-2.0; Voice Isolator weights Apache-2.0".as_ptr(),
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
    }
}

static DESC: Descriptor = describe(
    0x00B6_5660,
    c"voice_isolator_native",
    c"Inworld Voice Isolator v1 realtime (native)",
    instantiate,
);

/// Published only deferred: a run waits for the GPU, which no audio thread may.
static VULKAN_DESC: Descriptor = describe(
    0x00B6_5664,
    c"voice_isolator_vulkan",
    c"Inworld Voice Isolator v1 realtime (Vulkan)",
    instantiate_vulkan,
);

// Weak caches, one an engine: instances share live weights, released with the last instance.
// Only instantiate and cleanup take these mutexes, never both at once.
static CACHE: Cache = Mutex::new(None);
static VULKAN_CACHE: Cache = Mutex::new(None);

type Cache = Mutex<Option<(PathBuf, Weak<Model>)>>;

struct Instance {
    model: Arc<Model>,
    stream: Stream,
    lookahead: usize,
    ports: [*mut f32; PORT_COUNT],
    /// Output samples the stream has released, not yet played.
    queue: VecDeque<f32>,
    released: Vec<f32>,
    /// Samples played since the stream started.
    played: usize,
}

impl Instance {
    fn new(model: Arc<Model>, threads: usize) -> Result<Self, String> {
        let stream = Stream::new(&model, DEFAULT_LOOKAHEAD, FRAMES_PER_CALL, threads)?;
        let longest = crate::N_FFT + crate::HOP * LOOKAHEADS[LOOKAHEADS.len() - 1];
        Ok(Self {
            model,
            stream,
            lookahead: DEFAULT_LOOKAHEAD,
            ports: [std::ptr::null_mut(); PORT_COUNT],
            queue: VecDeque::with_capacity(2 * longest + SLICE),
            released: Vec::with_capacity(longest + SLICE),
            played: 0,
        })
    }

    /// The value of a control port; unconnected and non-finite both read as
    /// `None`.
    fn control(&self, port: usize) -> Option<f32> {
        let p = self.ports[port];
        // SAFETY: a connected port points at host control storage valid during
        // run().
        (!p.is_null())
            .then(|| unsafe { *p })
            .filter(|v| v.is_finite())
    }

    fn reset(&mut self) {
        self.stream.reset(self.lookahead);
        self.queue.clear();
        self.played = 0;
    }

    /// Processes `n` samples.
    ///
    /// # Safety
    /// The audio ports are connected to at least `n` samples, each connected
    /// control port to one.
    unsafe fn run(&mut self, n: usize) {
        let _denormals = DenormalGuard::new();
        let [input, output, ..] = self.ports;
        let lookahead = self.control(LOOKAHEAD_PORT).map_or(DEFAULT_LOOKAHEAD, |v| {
            v.round().clamp(0.0, (LOOKAHEADS.len() - 1) as f32) as usize
        });
        if lookahead != self.lookahead {
            self.lookahead = lookahead;
            self.reset();
        }
        // Read every run and applied without a ramp, as DPDFNet's.
        self.stream
            .set_attenuation_db(self.control(ATTENUATION_PORT).unwrap_or(100.0));
        self.stream
            .set_pauses(self.control(PAUSE_PORT).is_some_and(|v| v > 0.0));
        let latency = self.stream.latency();
        for start in (0..n).step_by(SLICE) {
            let len = SLICE.min(n - start);
            // Copied out first, since the host may pass one buffer as input and
            // output.
            let mut slice = [0.0f32; SLICE];
            for (k, s) in slice[..len].iter_mut().enumerate() {
                // SAFETY: the host connects audio buffers of at least `n` samples.
                *s = input_sample(unsafe { input.add(start + k).read() });
            }
            self.released.clear();
            self.stream
                .push(&self.model, &slice[..len], &mut self.released);
            self.queue.extend(self.released.iter());
            for k in 0..len {
                let y = if self.played < latency {
                    0.0
                } else {
                    // `push` releases each sample within the latency.
                    self.queue.pop_front().expect("a released sample")
                };
                self.played += 1;
                // SAFETY: as above.
                unsafe { output.add(start + k).write(y) };
            }
        }
        let fault = f32::from(self.stream.failed());
        for (port, value) in [(LATENCY_PORT, latency as f32), (FAULT_PORT, fault)] {
            let p = self.ports[port];
            if !p.is_null() {
                // SAFETY: connected control ports point to one float each.
                unsafe { *p = value };
            }
        }
    }
}

/// The instance behind a handle from `instantiate`.
///
/// # Safety
/// `h` is null or a live handle from `instantiate`, not used concurrently
/// (LADSPA 1.1 instance contract).
unsafe fn instance<'a>(h: *mut c_void) -> Option<&'a mut Guarded<Instance>> {
    // SAFETY: the caller's contract.
    unsafe { plugin_guard::instance(h) }
}

/// The model file, given the value of `VOICE_ISOLATOR_NATIVE_MODEL`.
fn model_path(model: Option<OsString>) -> PathBuf {
    model.map_or_else(
        || "/usr/share/voice-isolator-native/model.safetensors".into(),
        PathBuf::from,
    )
}

/// The value of `VOICE_ISOLATOR_NATIVE_THREADS`, 1 to 32; unset, one per core
/// of the fastest kind, at most 4.
fn threads(value: Option<&OsStr>) -> Result<usize, String> {
    let Some(value) = value else {
        return Ok(ops::cpus::by_speed().1.clamp(1, 4));
    };
    value
        .to_str()
        .and_then(|v| v.parse().ok())
        .filter(|n| (1..=32).contains(n))
        .ok_or_else(|| format!("VOICE_ISOLATOR_NATIVE_THREADS must be 1 to 32, not {value:?}"))
}

/// An instance over the model `load` reads, or the one `cache` still has.
fn open(
    rate: c_ulong,
    cache: &Cache,
    load: fn(&Path) -> Result<Model, String>,
) -> Result<Instance, String> {
    if rate != crate::SAMPLE_RATE as c_ulong {
        return Err(format!("it runs at 48000 Hz, not {rate}"));
    }
    let path = model_path(std::env::var_os("VOICE_ISOLATOR_NATIVE_MODEL"));
    let threads = threads(std::env::var_os("VOICE_ISOLATOR_NATIVE_THREADS").as_deref())?;
    let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
    let cached = cache
        .as_ref()
        .filter(|(p, _)| p == &path)
        .and_then(|(_, weak)| weak.upgrade());
    let model = match cached {
        Some(model) => model,
        None => {
            let model = Arc::new(load(&path)?);
            *cache = Some((path, Arc::downgrade(&model)));
            model
        }
    };
    drop(cache);
    Instance::new(model, threads)
}

unsafe extern "C" fn instantiate(_: *const Descriptor, rate: c_ulong) -> *mut c_void {
    plugin_guard::instantiate(c"voice_isolator_native", || {
        open(rate, &CACHE, Model::load).ok()
    })
}

/// Null without a GPU the network runs on, with the reason on stderr: the host
/// chooses the CPU's plugin, which costs far more of it.
unsafe extern "C" fn instantiate_vulkan(_: *const Descriptor, rate: c_ulong) -> *mut c_void {
    plugin_guard::instantiate(c"voice_isolator_vulkan", || {
        open(rate, &VULKAN_CACHE, Model::load_vulkan)
            .inspect_err(|e| eprintln!("voice_isolator_vulkan: {e}"))
            .ok()
    })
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
    let [input, output, _, latency, fault, ..] = i.plugin().ports;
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
            for (port, value) in [(latency, 0.0), (fault, 1.0)] {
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
        for cache in [&CACHE, &VULKAN_CACHE] {
            let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
            if cache.as_ref().is_some_and(|(_, w)| w.strong_count() == 0) {
                *cache = None;
            }
        }
    });
}

/// Before each run of the deferred plugin, on its worker: the network's
/// threads may ask RTKit for the worker's priority there.
///
/// # Safety
/// `h` is a live handle from `instantiate`.
unsafe fn before_run(h: *mut c_void, _overdue: usize) {
    // SAFETY: the caller's contract.
    if let Some(i) = unsafe { instance(h) } {
        i.plugin().stream.allow_blocking();
    }
}

/// LADSPA host entry point: the plugin on the host's thread, then as
/// `plugin_deferred` runs it, on a worker thread behind elastic queues, its
/// input's delayed copy appended. The deferred plugin computes 40 ms at a time;
/// the next one 20 ms, for 40 ms less delay at a sixth more CPU time; the last
/// one 40 ms, on a GPU.
#[unsafe(no_mangle)]
pub extern "C" fn ladspa_descriptor(index: c_ulong) -> *const Descriptor {
    static DEFERRED: [OnceLock<plugin_deferred::Deferred>; 3] = [const { OnceLock::new() }; 3];
    // On four P-cores 40 ms take 26 ms to compute, 34 ms at the 99th
    // percentile, and 20 ms take 16 and 22: each gets its own length again. A
    // GPU's 40 ms take 7 on a GTX 1660 Ti, 21 on a laptop's Radeon.
    let (inner, label, id, blocks) = match index {
        0 => return &raw const DESC,
        1 => (
            &raw const DESC,
            c"voice_isolator_native_deferred",
            0x00B6_5661,
            4,
        ),
        2 => (
            &raw const DESC,
            c"voice_isolator_native_deferred_20ms",
            0x00B6_5662,
            2,
        ),
        3 => (
            &raw const VULKAN_DESC,
            c"voice_isolator_vulkan_deferred",
            0x00B6_5663,
            4,
        ),
        _ => return std::ptr::null(),
    };
    // SAFETY: `Descriptor` has LADSPA 1.1's layout, `plugin_deferred`'s too,
    // and the descriptors are static.
    let inner = unsafe { &*inner.cast::<plugin_deferred::Descriptor>() };
    DEFERRED[index as usize - 1]
        .get_or_init(|| {
            let pacing = plugin_deferred::Pacing {
                least_blocks: blocks,
                compute_blocks: blocks,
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
    use super::*;
    use crate::plugin_faults::{self, Plugin};
    use crate::tests::{noisy_speech, skipped, synthetic_gpu_model, synthetic_model};

    fn synthetic_instance() -> *mut c_void {
        plugin_guard::instantiate(c"voice_isolator_native", || {
            Instance::new(Arc::new(synthetic_model()), 2).ok()
        })
    }

    fn plugin() -> Plugin {
        Plugin {
            descriptor: (&raw const DESC).cast(),
            instantiate: Some(synthetic_instance),
            controls: &[],
            env: &[],
            recovery_blocks: 100,
        }
    }

    fn synthetic_gpu_instance() -> *mut c_void {
        plugin_guard::instantiate(c"voice_isolator_vulkan", || {
            Instance::new(Arc::new(synthetic_gpu_model()?), 1).ok()
        })
    }

    fn gpu_plugin() -> Plugin {
        Plugin {
            descriptor: (&raw const VULKAN_DESC).cast(),
            instantiate: Some(synthetic_gpu_instance),
            ..plugin()
        }
    }

    /// Runs `buf` through `h` in place in blocks of `block`, look-ahead port at
    /// `lookahead` and attenuation at `attenuation`; returns the latency it
    /// reported.
    ///
    /// # Safety
    /// `h` is a live handle from `instantiate`.
    unsafe fn run_blocks(
        h: *mut c_void,
        buf: &mut [f32],
        block: usize,
        lookahead: f32,
        mut attenuation: f32,
    ) -> f32 {
        let mut control = lookahead;
        let (mut latency, mut fault) = (-1.0f32, -1.0f32);
        // SAFETY: `h` is live, and every connected buffer outlives the runs;
        // input and output share one buffer, as hosts may.
        unsafe {
            connect(h, LOOKAHEAD_PORT as c_ulong, &raw mut control);
            connect(h, ATTENUATION_PORT as c_ulong, &raw mut attenuation);
            connect(h, LATENCY_PORT as c_ulong, &raw mut latency);
            connect(h, FAULT_PORT as c_ulong, &raw mut fault);
            for piece in buf.chunks_mut(block) {
                connect(h, 0, piece.as_mut_ptr());
                connect(h, 1, piece.as_mut_ptr());
                run(h, piece.len() as c_ulong);
            }
        }
        assert_eq!(fault, 0.0);
        latency
    }

    // The output is the stream's, as late as the port says, at each look-ahead.
    #[test]
    fn output_is_the_stream_late_by_latency() {
        if skipped() {
            return;
        }
        let model = Arc::new(synthetic_model());
        let input = &noisy_speech()[..24_000];
        for (lookahead, &frames) in LOOKAHEADS.iter().enumerate() {
            let h = plugin_guard::instantiate(c"voice_isolator_native", || {
                Instance::new(Arc::clone(&model), 2).ok()
            });
            let mut out = input.to_vec();
            // SAFETY: `h` is live until cleanup.
            let latency = unsafe {
                activate(h);
                let latency = run_blocks(h, &mut out, 333, lookahead as f32, 100.0);
                cleanup(h);
                latency
            };
            let mut s = Stream::new(&model, lookahead, 8, 2).unwrap();
            let mut want = Vec::new();
            s.push(&model, input, &mut want);
            let delay = crate::N_FFT - 1 + crate::HOP * frames;
            assert_eq!(latency as usize, delay, "look-ahead {lookahead}");
            assert!(out[..delay].iter().all(|&v| v == 0.0));
            assert_eq!(
                &out[delay..],
                &want[..input.len() - delay],
                "look-ahead {lookahead}"
            );
        }
    }

    // The attenuation keeps that much of what the model removes: none at 100
    // dB, all of it at 0, where the output is the input as late as the voice.
    #[test]
    fn attenuation_keeps_part_of_the_background() {
        if skipped() {
            return;
        }
        let model = Arc::new(synthetic_model());
        let input = &noisy_speech()[..24_000];
        let run_at = |attenuation: f32| {
            let h = plugin_guard::instantiate(c"voice_isolator_native", || {
                Instance::new(Arc::clone(&model), 2).ok()
            });
            let mut out = input.to_vec();
            // SAFETY: `h` is live until cleanup.
            unsafe {
                activate(h);
                let latency = run_blocks(h, &mut out, 480, 1.0, attenuation) as usize;
                cleanup(h);
                (out, latency)
            }
        };
        let (voice, latency) = run_at(100.0);
        let (dry, _) = run_at(0.0);
        assert_eq!(&dry[latency..], &input[..input.len() - latency]);
        let (part, _) = run_at(20.0);
        for ((&p, &v), &x) in part[latency..].iter().zip(&voice[latency..]).zip(input) {
            let want = x + 0.9 * (v - x);
            assert!(
                (p - want).abs() <= 1e-5 * (1.0 + want.abs()),
                "{p} vs {want}"
            );
        }
    }

    // After its buffers have grown to a block, run() takes nothing from the
    // heap, whatever the host's blocks.
    #[test]
    fn run_never_allocates() {
        if skipped() {
            return;
        }
        let h = synthetic_instance();
        let mut input = noisy_speech();
        let mut pause = 1.0f32;
        // SAFETY: `h` is live until cleanup.
        unsafe {
            activate(h);
            run_blocks(h, &mut input[..9600], 480, 1.0, 100.0);
            let calls = crate::heap_calls::heap_calls(|| {
                run_blocks(h, &mut input[9600..96_000], 4096, 1.0, 100.0);
                connect(h, PAUSE_PORT as c_ulong, &raw mut pause);
                run_blocks(h, &mut input[96_000..105_600], 1, 1.0, 100.0);
                run_blocks(h, &mut input[105_600..], 7, 1.0, 100.0);
            });
            cleanup(h);
            assert_eq!(calls, 0);
        }
    }

    /// Hosts get the plugin on their own thread, and under labels of their
    /// own the deferred ones: the same ports, then the input's delayed copy.
    #[test]
    fn published_deferred_with_delayed_input() {
        assert!(std::ptr::eq(ladspa_descriptor(0), &raw const DESC));
        for (index, want) in [
            (1, c"voice_isolator_native_deferred"),
            (2, c"voice_isolator_native_deferred_20ms"),
            (3, c"voice_isolator_vulkan_deferred"),
        ] {
            // SAFETY: the entry point hands out a static descriptor.
            let desc = unsafe { &*ladspa_descriptor(index) };
            assert_eq!(desc.port_count as usize, PORT_COUNT + 1);
            // SAFETY: as above, `port_count` names.
            let (label, last) = unsafe {
                (
                    CStr::from_ptr(desc.label),
                    CStr::from_ptr(*desc.port_names.add(PORT_COUNT)),
                )
            };
            assert_eq!((label, last), (want, c"Input (delayed)"));
        }
        assert!(ladspa_descriptor(4).is_null());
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

    #[test]
    fn hostile_input_stays_finite_on_gpu() {
        if synthetic_gpu_model().is_none() {
            return;
        }
        plugin_faults::hostile_input_stays_finite(
            &gpu_plugin(),
            concat!(module_path!(), "::hostile_input_stays_finite_on_gpu"),
        );
    }

    #[test]
    fn poisoned_state_recovers_on_gpu() {
        if synthetic_gpu_model().is_none() {
            return;
        }
        plugin_faults::poisoned_state_recovers(
            &gpu_plugin(),
            concat!(module_path!(), "::poisoned_state_recovers_on_gpu"),
        );
    }
}
