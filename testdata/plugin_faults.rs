//! Test-only fault injection, and the fault contract of `plugin-guard` checked
//! through a plugin's C ABI as a host calls it. Included with `#[path]` at a plugin
//! crate's root under `cfg(test)`: the plugin calls [`hit`] where its model runs, and
//! its tests call the three checks with a LADSPA [`Plugin`], or the `*_contract`
//! forms with any other [`Instance`], such as an SPA plugin's.
//!
//! Each check runs in a child process of the test binary whose `XDG_RUNTIME_DIR` is
//! a fresh directory: a fault file never reaches the session's own, where BigSound
//! would report it, and a panic that escapes the guard aborts the child, which
//! fails the test instead of the whole binary.

use plugin_guard::ladspa::{self, Descriptor, PORT_AUDIO, PORT_INPUT};
use std::cell::Cell;
use std::ffi::{CStr, c_ulong};
use std::os::unix::fs::DirBuilderExt;
use std::path::PathBuf;
use std::process::Command;

/// What [`hit`] does once armed.
#[derive(Clone, Copy)]
pub enum Fault {
    Panic,
    /// Fills the model state the plugin hands [`hit`] with NaN.
    Poison,
}

thread_local! {
    static ARMED: Cell<Option<Fault>> = const { Cell::new(None) };
    static HITS: Cell<usize> = const { Cell::new(0) };
}

/// Called where a plugin's model runs, once per block it computes, with recurrent
/// state the model keeps; the armed fault strikes once.
pub fn hit(state: &mut [f32]) {
    HITS.set(HITS.get() + 1);
    match ARMED.take() {
        Some(Fault::Panic) => panic!("injected fault"),
        Some(Fault::Poison) => state.fill(f32::NAN),
        None => {}
    }
}

/// A plugin as its tests hand it to the checks.
pub struct Plugin {
    /// Its `ladspa_descriptor` entry.
    pub descriptor: &'static Descriptor,
    /// Builds a guarded instance instead of the descriptor's `instantiate`, for a
    /// plugin whose model is a file the tests do not have.
    pub instantiate: Option<fn() -> ladspa::Handle>,
    /// Control values, by port; the other input controls get their hint's default.
    pub controls: &'static [(c_ulong, f32)],
    /// Environment of the child process, such as a model's path.
    pub env: &'static [(&'static str, &'static str)],
    /// 10 ms blocks after a poisoned one within which the output is normal again.
    pub recovery_blocks: usize,
    /// Greatest difference from an unpoisoned instance then, as a share of its level:
    /// above what a restarted model leaves, below what a state still NaN does.
    pub recovery_error: f32,
}

/// The host's block: 10 ms at 48 kHz.
pub const BLOCK: usize = 480;

/// A plugin instance as a host drives it through its C interface: built and
/// activated, cleaned up when dropped.
pub trait Instance {
    /// Runs one block of at most `BLOCK` samples; returns its output.
    fn run(&mut self, x: &[f32]) -> Vec<f32>;
    fn activate(&mut self);
    /// Runs one block with the audio input unconnected and one with the output,
    /// where the host may leave a port so.
    fn run_unconnected(&mut self) {}
    /// Sets every control to `value`.
    fn set_controls(&mut self, _value: f32) {}
    /// The label the instance's fault file holds.
    fn label(&self) -> &'static CStr;
}
const CHILD: &str = "PLUGIN_FAULTS_CHILD";

/// One instance, every port connected, activated.
struct Host {
    d: &'static Descriptor,
    h: ladspa::Handle,
    // Boxed so the buffers stay put while connected.
    controls: Box<[f32]>,
    input: Box<[f32; BLOCK]>,
    output: Box<[f32; BLOCK]>,
}

impl Host {
    fn new(plugin: &Plugin) -> Self {
        let d = plugin.descriptor;
        let h = match plugin.instantiate {
            Some(instantiate) => instantiate(),
            // SAFETY: `d` is the plugin's own descriptor.
            None => unsafe { d.instantiate.unwrap()(d, 48_000) },
        };
        assert!(!h.is_null(), "instantiate failed");
        let ports = d.port_count as usize;
        let mut controls = vec![0.0f32; ports].into_boxed_slice();
        let (mut input, mut output) = (Box::new([0.0; BLOCK]), Box::new([0.0; BLOCK]));
        let connect = d.connect_port.unwrap();
        for port in 0..ports {
            // SAFETY: the descriptor's arrays have `port_count` entries.
            let (kind, hint) = unsafe {
                (
                    *d.port_descriptors.add(port),
                    &*d.port_range_hints.add(port),
                )
            };
            let (is_input, is_audio) = (kind & PORT_INPUT != 0, kind & PORT_AUDIO != 0);
            let buffer = match (is_audio, is_input) {
                (true, true) => input.as_mut_ptr(),
                (true, false) => output.as_mut_ptr(),
                (false, _) => {
                    controls[port] = plugin
                        .controls
                        .iter()
                        .find(|&&(p, _)| p as usize == port)
                        .map_or_else(|| hint.default_value().unwrap_or(0.0), |&(_, v)| v);
                    &raw mut controls[port]
                }
            };
            // SAFETY: `h` is live; every buffer is boxed and outlives it.
            unsafe { connect(h, port as c_ulong, buffer) };
        }
        let mut host = Self {
            d,
            h,
            controls,
            input,
            output,
        };
        host.activate();
        host
    }
}

impl Instance for Host {
    fn set_controls(&mut self, value: f32) {
        self.controls.fill(value);
    }

    fn activate(&mut self) {
        // SAFETY: `h` is live until drop.
        unsafe { self.d.activate.unwrap()(self.h) };
    }

    fn run(&mut self, x: &[f32]) -> Vec<f32> {
        self.input[..x.len()].copy_from_slice(x);
        // SAFETY: `h` is live, and the connected buffers hold `BLOCK` samples.
        unsafe { self.d.run.unwrap()(self.h, x.len() as c_ulong) };
        self.output[..x.len()].to_vec()
    }

    fn run_unconnected(&mut self) {
        let connect = self.d.connect_port.unwrap();
        for (port, buffer) in [
            (ladspa::INPUT, self.input.as_mut_ptr()),
            (ladspa::OUTPUT, self.output.as_mut_ptr()),
        ] {
            // SAFETY: `h` is live, `run` takes null for a port left unconnected,
            // and the buffers hold `BLOCK` samples and outlive `h`.
            unsafe {
                connect(self.h, port as c_ulong, std::ptr::null_mut());
                self.d.run.unwrap()(self.h, BLOCK as c_ulong);
                connect(self.h, port as c_ulong, buffer);
            }
        }
    }

    fn label(&self) -> &'static CStr {
        // SAFETY: a descriptor's label is a static C string.
        unsafe { CStr::from_ptr(self.d.label) }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        // SAFETY: `h` came from instantiate and is cleaned up once, here.
        unsafe { self.d.cleanup.unwrap()(self.h) };
    }
}

/// `seconds` of synthetic speech (`testdata/README.md`) over steady noise.
fn noisy_speech(seconds: usize) -> Vec<f32> {
    let pcm = include_bytes!("continuous-speech.pcm");
    let speech: Vec<f32> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0)
        .collect();
    let mut state: u32 = 7;
    (0..seconds * 48_000)
        .map(|i| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = ((f64::from(state >> 8) / 16_777_216.0 - 0.5) * 0.02) as f32;
            speech[i % speech.len()] + noise
        })
        .collect()
}

fn faults_dir() -> PathBuf {
    PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR").expect("the child's runtime dir"))
        .join("bigsound/faults")
}

/// The fault files present, by name.
fn fault_files() -> Vec<String> {
    std::fs::read_dir(faults_dir()).map_or_else(
        |_| Vec::new(),
        |entries| {
            entries
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect()
        },
    )
}

/// Runs `check` in a child process of this test binary, test `test` (its
/// `module_path!()` and name) alone, with a fresh `XDG_RUNTIME_DIR`.
fn in_child(test: &str, env: &[(&str, &str)], check: impl FnOnce()) {
    if std::env::var_os(CHILD).is_some() {
        check();
        return;
    }
    let name = test.split_once("::").map_or(test, |(_, rest)| rest);
    let dir = std::env::temp_dir().join(format!(
        "plugin-faults-{}-{}",
        std::process::id(),
        name.replace("::", "-")
    ));
    // Created here and private, so nothing else can have planted it.
    std::fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
    let out = Command::new(std::env::current_exe().unwrap())
        .args([name, "--exact", "--test-threads=1"])
        .env(CHILD, "1")
        .env("XDG_RUNTIME_DIR", &dir)
        .envs(env.iter().copied())
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "{name} in a child process: {}\n{stdout}{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A panic in the model fails the instance into passing its input through, with a
/// fault file holding its label until cleanup, and its model never runs again.
pub fn panic_passes_input_through(plugin: &Plugin, test: &str) {
    panic_contract(test, plugin.env, || Host::new(plugin));
}

/// [`panic_passes_input_through`] for any instance `new` builds.
pub fn panic_contract<I: Instance>(test: &str, env: &[(&str, &str)], new: impl Fn() -> I) {
    in_child(test, env, || {
        let x = noisy_speech(2);
        let blocks = x.as_chunks::<BLOCK>().0;
        let mut host = new();
        for block in &blocks[..50] {
            host.run(block);
        }
        assert!(
            HITS.get() > 0,
            "the model never reached the injection point"
        );
        assert!(fault_files().is_empty(), "fault file of a healthy instance");
        ARMED.set(Some(Fault::Panic));
        assert_eq!(host.run(&blocks[50]), blocks[50], "the failing run");
        let hits = HITS.get();
        let files = fault_files();
        assert_eq!(files.len(), 1, "fault files {files:?}");
        assert!(files[0].starts_with(&format!("{}-", std::process::id())));
        let label = std::fs::read(faults_dir().join(&files[0])).unwrap();
        assert_eq!(label, host.label().to_bytes(), "fault file contents");
        for block in &blocks[51..60] {
            assert_eq!(host.run(block), block, "a later run");
        }
        host.activate();
        assert_eq!(host.run(&blocks[60]), blocks[60], "a run after activate");
        assert_eq!(HITS.get(), hits, "a failed instance ran its model");
        drop(host);
        assert!(fault_files().is_empty(), "cleanup left the fault file");
    });
}

/// NaN, ±Inf, subnormal, huge and full-scale square input never make the output
/// non-finite or fail the instance, and the model keeps running; an unconnected
/// audio port neither crashes the host nor fails the instance, and neither does a
/// control far out of its range.
pub fn hostile_input_stays_finite(plugin: &Plugin, test: &str) {
    hostile_contract(test, plugin.env, || Host::new(plugin));
}

/// [`hostile_input_stays_finite`] for any instance `new` builds.
pub fn hostile_contract<I: Instance>(test: &str, env: &[(&str, &str)], new: impl Fn() -> I) {
    in_child(test, env, || {
        let mut x = noisy_speech(4);
        let square = |i: usize| {
            if (i / 24).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        };
        let hostile: [(usize, &dyn Fn(usize) -> f32); 6] = [
            (20, &|_| f32::NAN),
            (30, &|_| f32::INFINITY),
            (40, &|_| f32::NEG_INFINITY),
            (50, &|i| if i % 2 == 0 { 1e-40 } else { -1e-40 }),
            (60, &|i| if i % 7 == 0 { 1e30 } else { square(i) }),
            (100, &square),
        ];
        for (block, sample) in hostile {
            let at = block * BLOCK;
            let len = if block == 100 { 100 * BLOCK } else { 2 * BLOCK };
            for (i, v) in x.iter_mut().enumerate().skip(at).take(len) {
                *v = sample(i);
            }
        }
        x[230 * BLOCK + 7] = f32::NAN;
        x[240 * BLOCK + 9] = f32::INFINITY;
        let mut host = new();
        for (k, block) in x.as_chunks::<BLOCK>().0.iter().enumerate() {
            let y = host.run(block);
            assert!(y.iter().all(|v| v.is_finite()), "block {k}");
        }
        host.run_unconnected();
        let hits = HITS.get();
        let speech = noisy_speech(1);
        for block in speech.as_chunks::<BLOCK>().0 {
            host.run(block);
        }
        assert!(HITS.get() > hits, "the model stopped running");
        assert!(fault_files().is_empty(), "the instance failed");
        drop(host);
        for value in [-1e9, 1e9] {
            let mut host = new();
            for block in speech.as_chunks::<BLOCK>().0 {
                // Each time, as a run writes the output controls again.
                host.set_controls(value);
                let y = host.run(block);
                assert!(y.iter().all(|v| v.is_finite()), "controls at {value}");
            }
            assert!(fault_files().is_empty(), "controls at {value}");
        }
    });
}

/// After NaN poisons the model's recurrent state the output stays finite and is
/// normal again within `recovery_blocks`: over the next second it differs from an
/// unpoisoned instance's by less than `recovery_error` of its level.
pub fn poisoned_state_recovers(plugin: &Plugin, test: &str) {
    let (blocks, error) = (plugin.recovery_blocks, plugin.recovery_error);
    poison_contract(test, plugin.env, blocks, error, || Host::new(plugin));
}

/// [`poisoned_state_recovers`] for any instance `new` builds.
pub fn poison_contract<I: Instance>(
    test: &str,
    env: &[(&str, &str)],
    recovery_blocks: usize,
    recovery_error: f32,
    new: impl Fn() -> I,
) {
    in_child(test, env, || {
        let x = noisy_speech(6);
        let blocks = x.as_chunks::<BLOCK>().0;
        let run = |poison_at: Option<usize>| -> Vec<f32> {
            let mut host = new();
            let mut out = Vec::with_capacity(x.len());
            for (k, block) in blocks.iter().enumerate() {
                if Some(k) == poison_at {
                    ARMED.set(Some(Fault::Poison));
                }
                out.extend(host.run(block));
            }
            out
        };
        let clean = run(None);
        let poison_at = 200;
        let poisoned = run(Some(poison_at));
        assert!(ARMED.get().is_none(), "the model never reached the poison");
        assert!(poisoned.iter().all(|v| v.is_finite()), "non-finite output");
        let start = (poison_at + recovery_blocks) * BLOCK;
        let window = start..start + 100 * BLOCK;
        let rms = |y: &[f32]| (y.iter().map(|v| v * v).sum::<f32>() / y.len() as f32).sqrt();
        let difference: Vec<f32> = poisoned[window.clone()]
            .iter()
            .zip(&clean[window.clone()])
            .map(|(p, c)| p - c)
            .collect();
        let error = rms(&difference) / rms(&clean[window]);
        assert!(error < recovery_error, "off the clean output by {error}");
        assert!(fault_files().is_empty(), "the instance failed");
    });
}
