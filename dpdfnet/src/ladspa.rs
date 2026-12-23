//! LADSPA 1.1 plugin. The ABI uses int for bitfields and unsigned long for indices.
//! No initialization, locks, files, logging, worker waits or allocations in run().
use crate::{AudioProcessor, Bundle, HOP, audio::LATENCY};
use ops::DenormalGuard;
use plugin_guard::ladspa::{
    self, Descriptor, HINT_DEFAULT_MAXIMUM, HINT_DEFAULT_MIDDLE, HINT_DEFAULT_MINIMUM,
    HINT_INTEGER, Handle, Hint, PORT_AUDIO, PORT_CONTROL, PORT_INPUT, PORT_OUTPUT, PortNames,
    control, report,
};
use plugin_guard::{SharedModel, input_sample};
use silero_vad::VoiceGate;
use std::{
    ffi::{c_int, c_ulong},
    sync::OnceLock,
};

// Port indices are public contract: hosts address controls by index, so new ports
// are only appended.
const PORT_COUNT: usize = 8;
const ATTENUATION: usize = 2;
const LATENCY_PORT: usize = 3;
const FAULT: usize = 4;
const VOICE_GATE: usize = 5;
const VOICE_DETECTOR: usize = 6;
const VOICE_SENSITIVITY: usize = 7;
static PORTS: [c_int; PORT_COUNT] = [
    PORT_INPUT | PORT_AUDIO,
    PORT_OUTPUT | PORT_AUDIO,
    PORT_INPUT | PORT_CONTROL,
    PORT_OUTPUT | PORT_CONTROL,
    PORT_OUTPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
    PORT_INPUT | PORT_CONTROL,
];
static NAMES: PortNames<PORT_COUNT> = PortNames::new([
    c"Input",
    c"Output",
    c"Attenuation Limit (dB)",
    c"latency",
    c"Processing fault",
    c"Voice gate depth (dB)",
    c"Voice detector (0 Silero, 1 FireRedVAD)",
    c"Voice sensitivity (1 sensitive, 3 normal, 5 strict)",
]);
static HINTS: [Hint; PORT_COUNT] = [
    Hint::NONE,
    Hint::NONE,
    // Full enhancement by default.
    Hint::bounded(HINT_DEFAULT_MAXIMUM, 0.0, 100.0),
    Hint::LATENCY,
    Hint::toggled(0),
    // Off. Above 0 it mutes the output while the detector hears no speech, by that
    // many dB (60 or more is silence), and the latency grows to `VoiceGate::LAG`
    // (66 ms); read once per activation.
    Hint::bounded(HINT_DEFAULT_MINIMUM, 0.0, 80.0),
    // Silero, read once per activation like the gate.
    Hint::bounded(HINT_INTEGER | HINT_DEFAULT_MINIMUM, 0.0, 1.0),
    // 3, the normal level; read every run, so it follows a live change.
    Hint::bounded(HINT_INTEGER | HINT_DEFAULT_MIDDLE, 1.0, 5.0),
];
static DESC: Descriptor = Descriptor {
    unique_id: 0xE255,
    label: c"dpdfnet_native_48hr".as_ptr(),
    // Not HARD_RT_CAPABLE: the run that completes a hop does the whole inference,
    // so its cost is not proportional to its sample count.
    properties: 0,
    name: c"DPDFNet native 48k HR".as_ptr(),
    maker: c"BigLinux".as_ptr(),
    copyright: c"MIT OR Apache-2.0; DPDFNet weights Apache-2.0".as_ptr(),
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
};
static MODEL: SharedModel<Bundle> = SharedModel::new();
struct Instance {
    audio: AudioProcessor,
    ports: [*mut f32; PORT_COUNT],
    /// Whether the voice gate runs and which detector it hears with are read at the
    /// first run after activation.
    first_run: bool,
    gate: VoiceGate,
    gate_on: bool,
    /// Delays the output to the input sample the gate has decided on.
    gate_line: Vec<f32>,
    gate_pos: usize,
    out_index: i64,
}
impl Instance {
    fn new(audio: AudioProcessor) -> Self {
        const { assert!(VoiceGate::LAG > LATENCY) };
        Self {
            audio,
            ports: [std::ptr::null_mut(); PORT_COUNT],
            first_run: true,
            gate: VoiceGate::new(0.0, HOP),
            gate_on: false,
            gate_line: vec![0.0; VoiceGate::LAG - LATENCY],
            gate_pos: 0,
            out_index: 0,
        }
    }
    /// The value of a control port; unconnected and non-finite both read as `None`.
    fn control(&self, port: usize) -> Option<f32> {
        // SAFETY: a connected port points at host control storage valid during
        // activate() and run().
        unsafe { control(self.ports[port]) }
    }

    /// The voice gate's depth, 0 for off.
    fn gate_db(&self) -> f32 {
        self.control(VOICE_GATE).map_or(0.0, |v| v.max(0.0))
    }
}
impl ladspa::Plugin for Instance {
    const LATENCY: usize = LATENCY_PORT;
    const FAILED: &'static [(usize, f32)] = &[(LATENCY_PORT, 0.0), (FAULT, 1.0)];
    fn ports(&mut self) -> &mut [*mut f32] {
        &mut self.ports
    }
    /// A new stream: the engine and the gate start over, and the gate is chosen
    /// again at the first run.
    unsafe fn reset(&mut self) {
        self.audio.reset();
        self.gate = VoiceGate::new(0.0, HOP);
        self.gate_line.fill(0.0);
        self.first_run = true;
        self.gate_on = false;
        self.gate_pos = 0;
        self.out_index = 0;
    }
    /// The first run settles whether the gate is on: until then its control tells.
    unsafe fn latency(&self) -> usize {
        let gate_on = if self.first_run {
            self.gate_db() > 0.0
        } else {
            self.gate_on
        };
        if gate_on { VoiceGate::LAG } else { LATENCY }
    }

    unsafe fn run(&mut self, n: usize) {
        let [input, output, ..] = self.ports;
        let _denormals = DenormalGuard::new();
        let db = self.control(ATTENUATION).unwrap_or(100.0);
        let gate_db = self.gate_db();
        let sensitivity = self.control(VOICE_SENSITIVITY);
        // Read once, so a live control change never changes the delay the gate adds.
        if self.first_run && n > 0 {
            self.gate_on = gate_db > 0.0;
            self.gate
                .use_firered(self.control(VOICE_DETECTOR).is_some_and(|v| v >= 0.5));
            self.first_run = false;
        }
        self.audio.set_attenuation_db(db);
        if self.gate_on {
            self.gate.set_depth(gate_db);
            if let Some(level) = sensitivity {
                self.gate
                    .set_sensitivity(level.round().clamp(1.0, 5.0) as u8);
            }
        }
        // In slices of at most a hop: the detector hears each slice before any of
        // it leaves, so every decision an output waits for exists.
        for start in (0..n).step_by(HOP) {
            let len = HOP.min(n - start);
            // Copied out first, since the host may pass one buffer as input and
            // output.
            let mut slice = [0.0f32; HOP];
            for (k, s) in slice[..len].iter_mut().enumerate() {
                // SAFETY: the host connects audio buffers of at least `n` samples.
                *s = input_sample(unsafe { input.add(start + k).read() });
            }
            if self.gate_on {
                self.gate.feed(&slice[..len]);
            }
            for (k, &x) in slice[..len].iter().enumerate() {
                let mut y = self.audio.sample(x);
                if self.gate_on {
                    let delayed = std::mem::replace(&mut self.gate_line[self.gate_pos], y);
                    self.gate_pos = (self.gate_pos + 1) % self.gate_line.len();
                    y = delayed * self.gate.gain(self.out_index - VoiceGate::LAG as i64);
                }
                self.out_index += 1;
                // SAFETY: as above.
                unsafe { output.add(start + k).write(y) };
            }
        }
        // SAFETY: a connected control port points to one float.
        unsafe { report(self.ports[FAULT], 0.0) };
    }
}
/// The instance a host asks for at `rate`, or why there is none.
fn open(rate: c_ulong) -> Result<Instance, String> {
    if rate != 48000 {
        return Err(format!("the plugin runs at 48000 Hz, not {rate}"));
    }
    let bundle = MODEL.get(Bundle::default_dir(), |dir| Bundle::open(dir))?;
    Ok(Instance::new(AudioProcessor::new(bundle)?))
}
unsafe extern "C" fn instantiate(_: *const Descriptor, rate: c_ulong) -> Handle {
    plugin_guard::instantiate(c"dpdfnet_native_48hr", || open(rate))
}

/// LADSPA host entry point: the plugin on the host's thread, then as
/// `plugin_deferred` runs it, on a worker thread behind elastic queues, its
/// input's delayed copy appended.
#[unsafe(no_mangle)]
pub extern "C" fn ladspa_descriptor(index: c_ulong) -> *const Descriptor {
    static DEFERRED: OnceLock<plugin_deferred::Deferred> = OnceLock::new();
    match index {
        0 => &raw const DESC,
        1 => {
            DEFERRED
                .get_or_init(|| {
                    // SAFETY: this library's own LADSPA descriptor, static.
                    unsafe {
                        plugin_deferred::wrap(
                            &DESC,
                            c"dpdfnet_native_48hr_deferred",
                            0xE256,
                            plugin_deferred::Pacing::PER_BLOCK,
                        )
                    }
                })
                .descriptor()
        }
        _ => std::ptr::null(),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin_faults::{self, Plugin};
    use plugin_guard::ladspa::{activate, cleanup, connect_port, run};
    use std::sync::Arc;

    fn bundle() -> Arc<Bundle> {
        Bundle::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/model/dpdfnet2_48khz_hr-w8a16"
        ))
        .expect("valid model bundle")
    }

    fn pcm(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&v| f32::from(i16::from_le_bytes(v)) / 32768.0)
            .collect()
    }

    fn noise(count: usize, level: f32) -> Vec<f32> {
        let mut state: u32 = 7;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((f64::from(state >> 8) / 16_777_216.0 - 0.5) as f32) * level
            })
            .collect()
    }

    /// Two seconds of noise, then speech over it, then a second of noise.
    fn noisy_speech() -> Vec<f32> {
        let speech = pcm(include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../testdata/continuous-speech.pcm"
        )));
        let mut input = noise(48_000 * 3 + speech.len(), 0.02);
        for (i, s) in speech.iter().enumerate() {
            input[48_000 * 2 + i] += s;
        }
        input
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    /// Runs `input` through a fresh plugin in blocks of `block`; returns the output
    /// and the latency it reported.
    fn run_plugin(controls: &[(usize, f32)], input: &[f32], block: usize) -> (Vec<f32>, f32) {
        let audio = AudioProcessor::new(bundle()).unwrap();
        let h = plugin_guard::instantiate(c"dpdfnet_native_48hr", || Ok(Instance::new(audio)));
        let mut values: Vec<f32> = controls.iter().map(|&(_, v)| v).collect();
        let mut latency = -1.0f32;
        let mut inbuf = vec![0.0f32; block];
        let mut outbuf = vec![0.0f32; block];
        let mut out = Vec::with_capacity(input.len());
        // SAFETY: `h` is live until cleanup below, and every connected buffer
        // outlives the runs.
        unsafe {
            for (k, &(port, _)) in controls.iter().enumerate() {
                connect_port::<Instance>(h, port as c_ulong, &raw mut values[k]);
            }
            connect_port::<Instance>(h, LATENCY_PORT as c_ulong, &raw mut latency);
            connect_port::<Instance>(h, 0, inbuf.as_mut_ptr());
            connect_port::<Instance>(h, 1, outbuf.as_mut_ptr());
            activate::<Instance>(h);
            let activated = latency;
            for piece in input.chunks(block) {
                inbuf[..piece.len()].copy_from_slice(piece);
                run::<Instance>(h, piece.len() as c_ulong);
                out.extend_from_slice(&outbuf[..piece.len()]);
            }
            assert_eq!(activated, latency, "the latency on activation");
            cleanup::<Instance>(h);
        }
        (out, latency)
    }

    #[test]
    fn rates_other_than_48k_refused() {
        let refused = open(44_100).err();
        assert!(refused.is_some_and(|reason| reason.contains("44100")));
    }

    #[test]
    fn gate_off_is_the_engine() {
        let input = noisy_speech()[..48_000].to_vec();
        let mut engine = AudioProcessor::new(bundle()).unwrap();
        engine.reset();
        let mut expected = vec![0.0; input.len()];
        engine.process(&input, &mut expected);
        let (out, latency) = run_plugin(&[], &input, 480);
        assert_eq!(out, expected);
        assert_eq!(latency, LATENCY as f32);
    }

    #[test]
    fn gate_keeps_only_speech() {
        // Attenuation 0 is the aligned dry signal, so the gate alone mutes.
        let input = noisy_speech();
        let (off, _) = run_plugin(&[(ATTENUATION, 0.0)], &input, 480);
        let (on, latency) = run_plugin(&[(ATTENUATION, 0.0), (VOICE_GATE, 40.0)], &input, 480);
        assert_eq!(latency, VoiceGate::LAG as f32);
        // The dry signal moved by the gate's extra delay.
        let shift = VoiceGate::LAG - LATENCY;
        assert!(rms(&off[48_000..96_000 - 4_000]) > 0.005);
        assert!(rms(&on[24_000..96_000 - 4_000]) <= rms(&off[24_000..96_000 - 4_000]) * 0.05);
        let talk = 96_000 + 9_600..input.len() - 48_000;
        let kept = rms(&on[talk.start + shift..talk.end + shift]) / rms(&off[talk]);
        assert!(kept > 0.9, "speech energy kept {kept}");
    }

    #[test]
    fn gated_output_ignores_block_size() {
        // Into the speech, so the gate both closes and opens.
        let input = noisy_speech()[96_000 - 24_000..96_000 + 24_000].to_vec();
        let controls = [(ATTENUATION, 0.0), (VOICE_GATE, 40.0)];
        let (expected, _) = run_plugin(&controls, &input, 480);
        for block in [1, 7, 8192] {
            assert_eq!(
                run_plugin(&controls, &input, block).0,
                expected,
                "block {block}"
            );
        }
    }

    #[test]
    fn run_never_allocates() {
        let input = noisy_speech()[96_000 - 24_000..96_000 + 24_000].to_vec();
        for detector in [0.0f32, 1.0] {
            let audio = AudioProcessor::new(bundle()).unwrap();
            let h = plugin_guard::instantiate(c"dpdfnet_native_48hr", || Ok(Instance::new(audio)));
            let mut controls = [48.0f32, 40.0, detector, 1.0];
            let ports = [ATTENUATION, VOICE_GATE, VOICE_DETECTOR, VOICE_SENSITIVITY];
            let (mut latency, mut fault) = (0.0f32, 0.0f32);
            let mut buf = input.clone();
            // SAFETY: `h` is live until cleanup below, and every connected buffer
            // outlives the runs; input and output share one buffer, as hosts may.
            unsafe {
                for (&port, value) in ports.iter().zip(&mut controls) {
                    connect_port::<Instance>(h, port as c_ulong, value);
                }
                connect_port::<Instance>(h, LATENCY_PORT as c_ulong, &raw mut latency);
                connect_port::<Instance>(h, FAULT as c_ulong, &raw mut fault);
                activate::<Instance>(h);
                let calls = crate::heap_calls::heap_calls(|| {
                    let mut start = 0;
                    for block in [1, 7, 480, 4096].into_iter().cycle() {
                        let piece = &mut buf[start..(start + block).min(input.len())];
                        connect_port::<Instance>(h, 0, piece.as_mut_ptr());
                        connect_port::<Instance>(h, 1, piece.as_mut_ptr());
                        run::<Instance>(h, piece.len() as c_ulong);
                        start += piece.len();
                        if start == input.len() {
                            break;
                        }
                    }
                });
                assert_eq!(calls, 0, "detector {detector}");
                assert_eq!(fault, 0.0);
                cleanup::<Instance>(h);
            }
        }
    }

    /// Hosts get the plugin on their own thread, and under a label of its
    /// own the deferred one: the same ports, then the input's delayed copy.
    #[test]
    fn published_deferred_with_delayed_input() {
        assert!(std::ptr::eq(ladspa_descriptor(0), &raw const DESC));
        // SAFETY: the entry point hands out a static descriptor.
        let desc = unsafe { &*ladspa_descriptor(1) };
        assert_eq!(desc.port_count as usize, PORT_COUNT + 1);
        // SAFETY: as above, `port_count` names.
        let (label, last) = unsafe {
            (
                std::ffi::CStr::from_ptr(desc.label),
                std::ffi::CStr::from_ptr(*desc.port_names.add(PORT_COUNT)),
            )
        };
        assert_eq!(
            (label, last),
            (c"dpdfnet_native_48hr_deferred", c"Input (delayed)")
        );
        assert!(ladspa_descriptor(2).is_null());
    }

    fn plugin() -> Plugin {
        Plugin {
            descriptor: &DESC,
            instantiate: None,
            controls: &[],
            env: &[(
                "DPDFNET_NATIVE_MODEL",
                concat!(env!("CARGO_MANIFEST_DIR"), "/model/dpdfnet2_48khz_hr-w8a16"),
            )],
            recovery_blocks: 100,
            recovery_error: 0.02,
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
    fn sensitivity_sets_gate_opening() {
        let input = noisy_speech()[..96_000].to_vec();
        let noise_at = |level: f32| {
            let controls = [
                (ATTENUATION, 0.0),
                (VOICE_GATE, 40.0),
                (VOICE_SENSITIVITY, level),
            ];
            rms(&run_plugin(&controls, &input, 480).0[24_000..96_000 - 4_000])
        };
        let (sensitive, strict) = (noise_at(1.0), noise_at(5.0));
        assert!(sensitive > strict, "level 1 {sensitive}, level 5 {strict}");
    }
}
