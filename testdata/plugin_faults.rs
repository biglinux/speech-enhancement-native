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

use std::cell::Cell;
use std::ffi::{CStr, c_char, c_ulong, c_void};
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
    pub descriptor: *const c_void,
    /// Builds a guarded instance instead of the descriptor's `instantiate`, for a
    /// plugin whose model is a file the tests do not have.
    pub instantiate: Option<fn() -> *mut c_void>,
    /// Control values, by port; the other input controls get their hint's default.
    pub controls: &'static [(c_ulong, f32)],
    /// Environment of the child process, such as a model's path.
    pub env: &'static [(&'static str, &'static str)],
    /// 10 ms blocks after a poisoned one within which the output is normal again.
    pub recovery_blocks: usize,
}

/// The host's block: 10 ms at 48 kHz.
pub const BLOCK: usize = 480;

/// A plugin instance as a host drives it through its C interface: built and
/// activated, cleaned up when dropped.
pub trait Instance {
    /// Runs one block of at most `BLOCK` samples; returns its output.
    fn run(&mut self, x: &[f32]) -> Vec<f32>;
    fn activate(&mut self);
    /// The label the instance's fault file holds.
    fn label(&self) -> &'static CStr;
}
const CHILD: &str = "PLUGIN_FAULTS_CHILD";

#[repr(C)]
struct Hint {
    descriptor: i32,
    lower: f32,
    upper: f32,
}

/// `LADSPA_Descriptor` as a host reads it.
#[repr(C)]
struct Descriptor {
    unique_id: c_ulong,
    label: *const c_char,
    properties: i32,
    name: *const c_char,
    maker: *const c_char,
    copyright: *const c_char,
    port_count: c_ulong,
    port_descriptors: *const i32,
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

/// The value a host that applies the hints starts a control at (ladspa.h).
fn hint_default(h: &Hint) -> f32 {
    let (l, u) = (h.lower, h.upper);
    match h.descriptor & 0x3C0 {
        0x40 => l,
        0x80 => 0.75 * l + 0.25 * u,
        0xC0 => 0.5 * l + 0.5 * u,
        0x100 => 0.25 * l + 0.75 * u,
        0x140 => u,
        0x240 => 1.0,
        0x280 => 100.0,
        0x2C0 => 440.0,
        _ => 0.0,
    }
}

/// One instance, every port connected, activated.
struct Host {
    d: &'static Descriptor,
    h: *mut c_void,
    // Boxed so the buffers stay put while connected.
    _controls: Box<[f32]>,
    input: Box<[f32; BLOCK]>,
    output: Box<[f32; BLOCK]>,
}

impl Host {
    fn new(plugin: &Plugin) -> Self {
        // SAFETY: a plugin's descriptor is a static `LADSPA_Descriptor`.
        let d = unsafe { &*plugin.descriptor.cast::<Descriptor>() };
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
            let (is_input, is_audio) = (kind & 0x1 != 0, kind & 0x8 != 0);
            let buffer = match (is_audio, is_input) {
                (true, true) => input.as_mut_ptr(),
                (true, false) => output.as_mut_ptr(),
                (false, _) => {
                    controls[port] = plugin
                        .controls
                        .iter()
                        .find(|&&(p, _)| p as usize == port)
                        .map_or_else(|| hint_default(hint), |&(_, v)| v);
                    &raw mut controls[port]
                }
            };
            // SAFETY: `h` is live; every buffer is boxed and outlives it.
            unsafe { connect(h, port as c_ulong, buffer) };
        }
        let mut host = Self {
            d,
            h,
            _controls: controls,
            input,
            output,
        };
        host.activate();
        host
    }
}

impl Instance for Host {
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
/// non-finite or fail the instance, and the model keeps running.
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
        let hits = HITS.get();
        let speech = noisy_speech(1);
        for block in speech.as_chunks::<BLOCK>().0 {
            host.run(block);
        }
        assert!(HITS.get() > hits, "the model stopped running");
        assert!(fault_files().is_empty(), "the instance failed");
    });
}

/// After NaN poisons the model's recurrent state the output stays finite and is
/// normal again within `recovery_blocks`: its level within 6 dB of an unpoisoned
/// instance's over the next second.
pub fn poisoned_state_recovers(plugin: &Plugin, test: &str) {
    poison_contract(test, plugin.env, plugin.recovery_blocks, || {
        Host::new(plugin)
    });
}

/// [`poisoned_state_recovers`] for any instance `new` builds.
pub fn poison_contract<I: Instance>(
    test: &str,
    env: &[(&str, &str)],
    recovery_blocks: usize,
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
        let ratio = rms(&poisoned[window.clone()]) / rms(&clean[window]);
        assert!((0.5..=2.0).contains(&ratio), "level after recovery {ratio}");
        assert!(fault_files().is_empty(), "the instance failed");
    });
}
