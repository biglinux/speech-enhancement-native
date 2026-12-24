//! LADSPA 1.1 plugin. The ABI uses int for bitfields and unsigned long for
//! indices. Output is the stream's, [`Stream::latency`] samples late: silence
//! until the first output sample is final. A change of the look-ahead port
//! starts the stream again at the new latency. The first five ports are
//! DPDFNet's, so a host drives either plugin through the same ones.
//! On a host's audio thread, no initialization, files or allocations in run() once
//! the stream's buffers have grown to the host's block; the deferred labels' worker
//! may ask for real-time priority, record GPU commands and log. run() does wait, for
//! the network's other threads or for the GPU, so an audio thread takes the deferred
//! labels.

use crate::{LOOKAHEADS, Model, Stream};
use ops::DenormalGuard;
use plugin_guard::ladspa::{
    self, Descriptor, HINT_DEFAULT_0, HINT_DEFAULT_MAXIMUM, HINT_DEFAULT_MIDDLE, HINT_INTEGER,
    Handle, Hint, PORT_AUDIO, PORT_CONTROL, PORT_INPUT, PORT_OUTPUT, PortNames, control, report,
};
use plugin_guard::{SharedModel, input_sample};
use std::collections::VecDeque;
use std::ffi::{CStr, OsStr, c_int, c_ulong};
use std::path::Path;
use std::sync::{Arc, OnceLock};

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

static PORTS: [c_int; PORT_COUNT] = [
    PORT_INPUT | PORT_AUDIO,
    PORT_OUTPUT | PORT_AUDIO,
    PORT_INPUT | PORT_CONTROL,
    PORT_OUTPUT | PORT_CONTROL,
    PORT_OUTPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
];

static NAMES: PortNames<PORT_COUNT> = PortNames::new([
    c"Input",
    c"Output",
    c"Attenuation Limit (dB)",
    c"latency",
    c"Processing fault",
    c"Look-ahead (0 none, 1 20 ms, 2 40 ms)",
    c"Pause in silence",
]);

static HINTS: [Hint; PORT_COUNT] = [
    Hint::NONE,
    Hint::NONE,
    // The voice alone by default.
    Hint::bounded(HINT_DEFAULT_MAXIMUM, 0.0, 100.0),
    Hint::LATENCY,
    Hint::toggled(0),
    // 20 ms, the look-ahead the model card recommends.
    Hint::bounded(HINT_INTEGER | HINT_DEFAULT_MIDDLE, 0.0, 2.0),
    Hint::toggled(HINT_DEFAULT_0),
];

type Instantiate = unsafe extern "C" fn(*const Descriptor, c_ulong) -> Handle;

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
        port_names: NAMES.as_ptr(),
        port_range_hints: HINTS.as_ptr(),
        implementation_data: std::ptr::null_mut(),
        instantiate: Some(instantiate),
        connect_port: Some(ladspa::connect_port::<Instance>),
        activate: Some(ladspa::activate::<Instance>),
        run: Some(ladspa::run::<Instance>),
        run_adding: None,
        set_run_adding_gain: None,
        deactivate: None,
        cleanup: Some(ladspa::cleanup::<Instance>),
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

static CPU_MODEL: SharedModel<Model> = SharedModel::new();
static VULKAN_MODEL: SharedModel<Model> = SharedModel::new();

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
        // SAFETY: a connected port points at host control storage valid during
        // activate() and run().
        unsafe { control(self.ports[port]) }
    }

    /// The look-ahead the control asks for, an index of [`LOOKAHEADS`].
    fn chosen_lookahead(&self) -> usize {
        self.control(LOOKAHEAD_PORT).map_or(DEFAULT_LOOKAHEAD, |v| {
            v.round().clamp(0.0, (LOOKAHEADS.len() - 1) as f32) as usize
        })
    }

    /// Starts a new stream at the look-ahead index `lookahead`.
    fn restart(&mut self, lookahead: usize) {
        self.lookahead = lookahead;
        self.stream.reset(lookahead);
        self.queue.clear();
        self.played = 0;
    }
}

impl ladspa::Plugin for Instance {
    const LATENCY: usize = LATENCY_PORT;
    const FAILED: &'static [(usize, f32)] = &[(LATENCY_PORT, 0.0), (FAULT_PORT, 1.0)];

    fn ports(&mut self) -> &mut [*mut f32] {
        &mut self.ports
    }

    unsafe fn reset(&mut self) {
        self.restart(self.chosen_lookahead());
    }

    unsafe fn latency(&self) -> usize {
        self.stream.latency()
    }

    unsafe fn run(&mut self, n: usize) {
        let _denormals = DenormalGuard::new();
        let [input, output, ..] = self.ports;
        let lookahead = self.chosen_lookahead();
        if lookahead != self.lookahead {
            self.restart(lookahead);
        }
        // Read every run and applied without a ramp, as DPDFNet's.
        self.stream
            .set_attenuation_db(self.control(ATTENUATION_PORT).unwrap_or(100.0));
        self.stream
            .set_pauses(self.control(PAUSE_PORT).is_some_and(|v| v >= 0.5));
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
        // SAFETY: a connected control port points to one float.
        unsafe { report(self.ports[FAULT_PORT], fault) };
    }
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

/// An instance over the model `load` reads, or the one `shared` still has.
fn open(
    rate: c_ulong,
    shared: &SharedModel<Model>,
    load: fn(&Path) -> Result<Model, String>,
) -> Result<Instance, String> {
    if rate != crate::SAMPLE_RATE as c_ulong {
        return Err(format!("it runs at 48000 Hz, not {rate}"));
    }
    let threads = threads(std::env::var_os("VOICE_ISOLATOR_NATIVE_THREADS").as_deref())?;
    let model = shared.get(crate::default_model(), |path| load(path).map(Arc::new))?;
    Instance::new(model, threads)
}

unsafe extern "C" fn instantiate(_: *const Descriptor, rate: c_ulong) -> Handle {
    plugin_guard::instantiate(c"voice_isolator_native", || {
        open(rate, &CPU_MODEL, Model::load)
    })
}

/// Null without a GPU the network runs on: the host chooses the CPU's plugin,
/// which costs far more of it.
unsafe extern "C" fn instantiate_vulkan(_: *const Descriptor, rate: c_ulong) -> Handle {
    plugin_guard::instantiate(c"voice_isolator_vulkan", || {
        open(rate, &VULKAN_MODEL, Model::load_vulkan)
    })
}

/// Before each run of the deferred plugin, on its worker: the network's
/// threads may ask RTKit for the worker's priority there.
///
/// # Safety
/// `h` is a live handle from `instantiate`.
unsafe fn before_run(h: Handle, _overdue: usize) {
    // SAFETY: the caller's contract.
    let guarded = unsafe { plugin_guard::instance::<Instance>(h) };
    if let Some(instance) = guarded.and_then(|g| g.healthy()) {
        instance.stream.allow_blocking();
    }
}

/// LADSPA host entry point: the plugin on the host's thread, then as
/// `plugin_deferred` runs it, on a worker thread behind elastic queues, its
/// input's delayed copy appended. The deferred plugin computes 40 ms at a time;
/// the next one 20 ms, for 40 ms less delay at a fifth more CPU time; the last
/// one 40 ms, on a GPU.
#[unsafe(no_mangle)]
pub extern "C" fn ladspa_descriptor(index: c_ulong) -> *const Descriptor {
    static DEFERRED: [OnceLock<plugin_deferred::Deferred>; 3] = [const { OnceLock::new() }; 3];
    // On four P-cores 40 ms take 26 ms to compute, 34 ms at the 99th
    // percentile, and 20 ms take 16 and 22: each gets its own length again. A
    // GPU's 40 ms take 7 on a GTX 1660 Ti, 21 on a laptop's Radeon.
    let (inner, label, id, blocks) = match index {
        0 => return &DESC,
        1 => (&DESC, c"voice_isolator_native_deferred", 0x00B6_5661, 4),
        2 => (
            &DESC,
            c"voice_isolator_native_deferred_20ms",
            0x00B6_5662,
            2,
        ),
        3 => (
            &VULKAN_DESC,
            c"voice_isolator_vulkan_deferred",
            0x00B6_5663,
            4,
        ),
        _ => return std::ptr::null(),
    };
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin_faults::{self, Plugin};
    use crate::tests::{noisy_speech, skipped, synthetic_gpu_model, synthetic_model};
    use plugin_guard::ladspa::{activate, cleanup, connect_port, run};

    fn synthetic_instance() -> Handle {
        plugin_guard::instantiate(c"voice_isolator_native", || {
            Instance::new(Arc::new(synthetic_model()), 2)
        })
    }

    fn plugin() -> Plugin {
        Plugin {
            descriptor: &DESC,
            instantiate: Some(synthetic_instance),
            controls: &[],
            env: &[],
            recovery_blocks: 100,
            recovery_error: 0.02,
        }
    }

    fn synthetic_gpu_instance() -> Handle {
        plugin_guard::instantiate(c"voice_isolator_vulkan", || {
            Instance::new(Arc::new(synthetic_gpu_model().ok_or("no GPU")?), 1)
        })
    }

    fn gpu_plugin() -> Plugin {
        Plugin {
            descriptor: &VULKAN_DESC,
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
        h: Handle,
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
            connect_port::<Instance>(h, LOOKAHEAD_PORT as c_ulong, &raw mut control);
            connect_port::<Instance>(h, ATTENUATION_PORT as c_ulong, &raw mut attenuation);
            connect_port::<Instance>(h, LATENCY_PORT as c_ulong, &raw mut latency);
            connect_port::<Instance>(h, FAULT_PORT as c_ulong, &raw mut fault);
            for piece in buf.chunks_mut(block) {
                connect_port::<Instance>(h, 0, piece.as_mut_ptr());
                connect_port::<Instance>(h, 1, piece.as_mut_ptr());
                run::<Instance>(h, piece.len() as c_ulong);
            }
        }
        assert_eq!(fault, 0.0);
        latency
    }

    #[test]
    fn refusals_name_their_cause() {
        let unread = |_: &Path| -> Result<Model, String> { Err("the model was read".into()) };
        let refusal = open(44_100, &CPU_MODEL, unread).err();
        assert!(refusal.is_some_and(|e| e.contains("44100")));
        for (value, count) in [("1", 1), ("32", 32)] {
            assert_eq!(threads(Some(OsStr::new(value))), Ok(count));
        }
        for value in ["", "0", "33", "-1", "two"] {
            let refusal = threads(Some(OsStr::new(value))).unwrap_err();
            assert!(
                refusal.contains("VOICE_ISOLATOR_NATIVE_THREADS"),
                "{value:?}"
            );
        }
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
                Instance::new(Arc::clone(&model), 2)
            });
            let mut out = input.to_vec();
            let (mut control, mut activated) = (lookahead as f32, -1.0f32);
            // SAFETY: `h` is live until cleanup, and the control ports outlive it.
            let latency = unsafe {
                connect_port::<Instance>(h, LOOKAHEAD_PORT as c_ulong, &raw mut control);
                connect_port::<Instance>(h, LATENCY_PORT as c_ulong, &raw mut activated);
                activate::<Instance>(h);
                let latency = run_blocks(h, &mut out, 333, control, 100.0);
                cleanup::<Instance>(h);
                latency
            };
            assert_eq!(activated, latency, "look-ahead {lookahead}, activated");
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
                Instance::new(Arc::clone(&model), 2)
            });
            let mut out = input.to_vec();
            // SAFETY: `h` is live until cleanup.
            unsafe {
                activate::<Instance>(h);
                let latency = run_blocks(h, &mut out, 480, 1.0, attenuation) as usize;
                cleanup::<Instance>(h);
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
            activate::<Instance>(h);
            run_blocks(h, &mut input[..9600], 480, 1.0, 100.0);
            let calls = crate::heap_calls::heap_calls(|| {
                run_blocks(h, &mut input[9600..96_000], 4096, 1.0, 100.0);
                connect_port::<Instance>(h, PAUSE_PORT as c_ulong, &raw mut pause);
                run_blocks(h, &mut input[96_000..105_600], 1, 1.0, 100.0);
                run_blocks(h, &mut input[105_600..], 7, 1.0, 100.0);
            });
            cleanup::<Instance>(h);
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
