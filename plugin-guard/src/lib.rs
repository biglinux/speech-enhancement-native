//! The contract every plugin of this repository keeps at its C entry points, the
//! one BigSound's own plugins keep.
//!
//! # Panics
//! The plugins run inside the audio server, in each capture device's converter,
//! and a panic that reaches an `extern "C"` boundary aborts that process with every
//! device in it. [`instantiate`] returns null on a panic; a panic in
//! [`Guarded::activate`] or [`Guarded::run`] marks the instance failed. A failed
//! instance never calls the DSP again: its `run` passes the input through
//! ([`pass_through`]), so the microphone keeps working unfiltered until `cleanup`.
//! Catching needs `panic = "unwind"`, the release profile's. The default panic hook
//! still reports the panic on stderr. `plugin-deferred`'s own entry points and worker
//! run no model code outside these guards, the inner plugin's.
//!
//! # Faults
//! At the panic a failed instance writes `$XDG_RUNTIME_DIR/bigsound/faults/
//! <pid>-<instance>`, holding its plugin label, and [`cleanup`] removes it.
//! BigSound reports the files whose process still runs and never reloads a plugin
//! that failed. The write happens once, on the audio thread, at the panic, whose hook
//! has already written to stderr there. Beside it a `run` on that thread
//! allocates or does blocking I/O only for a notice it gives once: the echo canceller's
//! late reference, and the GPU that failed Voice Isolator.
//!
//! # Input
//! [`input_sample`] is all a model sees of a host sample.
//!
//! [`ladspa`] is the C interface of the LADSPA plugins and [`SharedModel`] the model
//! file their instances share.

#[cfg(panic = "abort")]
compile_error!(
    "plugin-guard cannot catch a panic with panic = \"abort\": keep unwinding in the release profile"
);

use std::ffi::{CStr, c_void};
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

pub mod ladspa;
mod shared_model;
pub use shared_model::SharedModel;

/// The largest host sample a model takes, +18 dBFS: anything beyond is not audio,
/// and a value large enough overflows a spectrum.
pub const MAX_INPUT: f32 = 8.0;

/// A host sample as the models take it. NaN, ±Inf and subnormals become 0: a
/// non-finite value carries no amplitude to keep, and a subnormal costs microcode
/// assists wherever FTZ/DAZ is off. A finite sample is clamped to ±[`MAX_INPUT`]: a
/// clipped signal keeps its sign and size.
#[inline]
#[must_use]
pub fn input_sample(x: f32) -> f32 {
    if x.is_finite() && x.abs() >= f32::MIN_POSITIVE {
        x.clamp(-MAX_INPUT, MAX_INPUT)
    } else {
        0.0
    }
}

/// Copies `n` host samples from `input` to `output` through [`input_sample`], so the
/// output is finite; nothing while either is null. The two may be one buffer.
///
/// # Safety
/// Non-null pointers are live host buffers of at least `n` samples.
pub unsafe fn pass_through(input: *const f32, output: *mut f32, n: usize) {
    if input.is_null() || output.is_null() {
        return;
    }
    for i in 0..n {
        // SAFETY: both buffers hold `n` samples, and each sample is read before
        // it is written, so a shared buffer works too.
        unsafe { output.add(i).write(input_sample(input.add(i).read())) };
    }
}

/// Runs the body of a C entry point: a panic gives `on_panic` instead of unwinding
/// into the host.
#[expect(
    clippy::disallowed_methods,
    reason = "the one place a C entry point catches a panic"
)]
pub fn no_unwind<T>(on_panic: T, body: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or(on_panic)
}

/// A plugin instance behind its guard: the handle a host holds.
pub struct Guarded<P> {
    plugin: P,
    failed: bool,
    /// The plugin label, written into the fault file.
    label: &'static CStr,
    /// `$XDG_RUNTIME_DIR` when the instance was made; `None` if unset or relative.
    runtime_dir: Option<PathBuf>,
    /// The fault file this instance wrote, removed with it.
    fault_file: Option<PathBuf>,
}

/// LADSPA `instantiate`: the instance `new` builds behind its guard, or null when
/// `new` panics or refuses, with its reason on stderr. `label` names the plugin
/// there and in its fault file.
pub fn instantiate<P>(
    label: &'static CStr,
    new: impl FnOnce() -> Result<P, String>,
) -> *mut c_void {
    let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute());
    no_unwind(std::ptr::null_mut(), || {
        let plugin = match new() {
            Ok(plugin) => plugin,
            Err(reason) => {
                log(label, &reason);
                return std::ptr::null_mut();
            }
        };
        let guarded = Guarded {
            plugin,
            failed: false,
            label,
            runtime_dir,
            fault_file: None,
        };
        Box::into_raw(Box::new(guarded)).cast::<c_void>()
    })
}

/// Writes `message` of the plugin `label` to stderr, the host's log, in one line. It
/// may quote a path or a file from outside, whose control characters must neither
/// reach a terminal nor start a line of their own. A stderr that takes no more loses
/// the message: `eprintln!` would panic there.
pub fn log(label: &CStr, message: &str) {
    let line: String = message
        .chars()
        .map(|c| if c.is_control() { '?' } else { c })
        .collect();
    let _ = writeln!(std::io::stderr(), "{}: {line}", label.to_string_lossy());
}

/// The instance behind `handle`; `None` for null.
///
/// # Safety
/// `handle` is null or came from [`instantiate`] with the same `P`, has not been
/// cleaned up, and no other call uses it meanwhile (the LADSPA instance contract).
pub unsafe fn instance<'a, P>(handle: *mut c_void) -> Option<&'a mut Guarded<P>> {
    // SAFETY: the caller's contract.
    unsafe { handle.cast::<Guarded<P>>().as_mut() }
}

/// LADSPA `cleanup`: drops the instance and removes its fault file. A panic while
/// dropping leaks the rest of the instance.
///
/// # Safety
/// As for [`instance`], and `handle` is not used again.
pub unsafe fn cleanup<P>(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    no_unwind((), || {
        // SAFETY: `handle` came from `Box::into_raw` in `instantiate`, and the
        // host cleans it up once.
        drop(unsafe { Box::from_raw(handle.cast::<Guarded<P>>()) });
    });
}

impl<P> Guarded<P> {
    /// The plugin, for `connect_port`, which runs no plugin code and stores a buffer
    /// on a failed instance too. Once failed, only its port pointers may be used.
    pub fn plugin(&mut self) -> &mut P {
        &mut self.plugin
    }

    /// The plugin while it has not failed, for calls beside the entry points.
    pub fn healthy(&mut self) -> Option<&mut P> {
        (!self.failed).then_some(&mut self.plugin)
    }

    /// LADSPA `activate`: runs `reset`, unless the instance failed; a panic fails it.
    pub fn activate(&mut self, reset: impl FnOnce(&mut P)) {
        if !self.failed {
            let plugin = &mut self.plugin;
            if !no_unwind(false, || {
                reset(plugin);
                true
            }) {
                self.fail();
            }
        }
    }

    /// LADSPA `run`: `process` on a healthy instance. A panic in it fails the
    /// instance, and a failed one runs `pass_through` instead, which may read only
    /// the plugin's port pointers: a panic can leave the rest broken.
    pub fn run(&mut self, process: impl FnOnce(&mut P), pass_through: impl FnOnce(&mut P)) {
        if !self.failed {
            let plugin = &mut self.plugin;
            if !no_unwind(false, || {
                process(plugin);
                true
            }) {
                self.fail();
            }
        }
        if self.failed {
            let plugin = &mut self.plugin;
            no_unwind((), || pass_through(plugin));
        }
    }

    /// Marks the instance failed and writes its fault file; a failed write goes to
    /// stderr, as the panic did.
    fn fail(&mut self) {
        self.failed = true;
        let Some(runtime_dir) = &self.runtime_dir else {
            return;
        };
        let dir = runtime_dir.join("bigsound/faults");
        // The instance's address names its file among the process's own, as for
        // BigSound's plugins.
        let instance = std::ptr::from_ref(self).addr();
        let file = dir.join(format!("{}-{instance:x}", std::process::id()));
        let written = DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)
            .and_then(|()| match fs::remove_file(&file) {
                // A dead process had this pid and address, or the path was planted.
                Err(e) if e.kind() != ErrorKind::NotFound => Err(e),
                _ => Ok(()),
            })
            // `create_new` never opens through a link.
            .and_then(|()| {
                OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&file)
            })
            .and_then(|mut fault| fault.write_all(self.label.to_bytes()));
        match written {
            Ok(()) => self.fault_file = Some(file),
            Err(e) => log(self.label, &format!("writing {}: {e}", file.display())),
        }
    }
}

impl<P> Drop for Guarded<P> {
    fn drop(&mut self) {
        if let Some(file) = &self.fault_file
            && let Err(e) = fs::remove_file(file)
        {
            log(self.label, &format!("removing {}: {e}", file.display()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;

    /// Doubles its input into its output, counts its resets and runs, and panics
    /// in the call `panic_in` names.
    struct Probe {
        ports: [*mut f32; 2],
        resets: usize,
        runs: usize,
        panic_in: &'static str,
    }

    impl Probe {
        fn new() -> Self {
            Self {
                ports: [std::ptr::null_mut(); 2],
                resets: 0,
                runs: 0,
                panic_in: "",
            }
        }
    }

    /// A probe behind its guard, and the runtime directory its fault files go under,
    /// named for `test`.
    fn probe(test: &str) -> (PathBuf, *mut c_void) {
        let dir =
            std::env::temp_dir().join(format!("plugin-guard-test-{}-{test}", std::process::id()));
        // Created here and private, so nothing else can have planted it.
        DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let handle = instantiate(c"probe_label", || Ok(Probe::new()));
        // SAFETY: a live handle from `instantiate` over a `Probe`.
        unsafe { instance::<Probe>(handle) }.unwrap().runtime_dir = Some(dir.clone());
        (dir, handle)
    }

    fn guarded<'a>(handle: *mut c_void) -> &'a mut Guarded<Probe> {
        // SAFETY: the tests pass live handles over a `Probe`.
        unsafe { instance::<Probe>(handle) }.unwrap()
    }

    fn run(handle: *mut c_void, n: usize) {
        guarded(handle).run(
            |p| {
                p.runs += 1;
                assert!(p.panic_in != "run", "probe panics in run");
                for i in 0..n {
                    // SAFETY: the test connects buffers of `n` samples.
                    unsafe { *p.ports[1].add(i) = *p.ports[0].add(i) * 2.0 };
                }
            },
            // SAFETY: as above.
            |p| unsafe { pass_through(p.ports[0], p.ports[1], n) },
        );
    }

    fn activate(handle: *mut c_void) {
        guarded(handle).activate(|p| {
            p.resets += 1;
            assert!(p.panic_in != "activate", "probe panics in activate");
        });
    }

    #[test]
    fn panicking_new_returns_null() {
        let handle = instantiate::<Probe>(c"probe_label", || panic!("probe panics in new"));
        assert!(handle.is_null());
        assert!(instantiate::<Probe>(c"probe_label", || Err("refused".into())).is_null());
        // SAFETY: the null handle a host was given.
        unsafe { cleanup::<Probe>(handle) };
    }

    #[test]
    fn panic_fails_instance_to_pass_through() {
        for entry in ["activate", "run"] {
            let (dir, handle) = probe(entry);
            let file = dir.join(format!(
                "bigsound/faults/{}-{:x}",
                std::process::id(),
                handle.addr()
            ));
            let mut input = [0.25_f32, -0.5, 1.0];
            let mut output = [0.0_f32; 3];
            // The host's pointers, taken once: a new borrow of the arrays would
            // invalidate the ones the instance holds.
            let (input_ptr, output_ptr) = (input.as_mut_ptr(), output.as_mut_ptr());
            guarded(handle).plugin().ports = [input_ptr, output_ptr];
            run(handle, 3);
            assert_eq!(output, [0.5, -1.0, 2.0], "{entry}: healthy run");
            assert!(!file.exists(), "{entry}: fault file of a healthy instance");

            guarded(handle).plugin().panic_in = entry;
            if entry == "activate" {
                activate(handle);
            }
            run(handle, 3);
            assert!(guarded(handle).healthy().is_none(), "{entry}: not failed");
            assert_eq!(
                fs::read(&file).unwrap(),
                b"probe_label",
                "{entry}: fault file"
            );
            let faults = fs::metadata(file.parent().unwrap()).unwrap();
            assert_eq!(faults.permissions().mode() & 0o777, 0o700, "{entry}");
            assert_eq!(output, input, "{entry}: failing run");

            // SAFETY: the instance holds these pointers; nothing else borrows them.
            unsafe { input_ptr.cast::<[f32; 3]>().write([0.1, f32::NAN, 0.3]) };
            activate(handle);
            run(handle, 3);
            assert_eq!(output, [0.1, 0.0, 0.3], "{entry}: later run");
            let runs = if entry == "run" { 2 } else { 1 };
            assert_eq!(guarded(handle).plugin().runs, runs, "{entry}: DSP called");
            let resets = usize::from(entry == "activate");
            assert_eq!(guarded(handle).plugin().resets, resets, "{entry}: reset");
            // SAFETY: the handle is live and not used again.
            unsafe { cleanup::<Probe>(handle) };
            assert!(!file.exists(), "{entry}: fault file left behind");
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn fault_file_replaces_planted_path() {
        for planted in ["link", "leftover"] {
            let (dir, handle) = probe(planted);
            let faults = dir.join("bigsound/faults");
            let file = faults.join(format!("{}-{:x}", std::process::id(), handle.addr()));
            let victim = dir.join("victim");
            fs::create_dir_all(&faults).unwrap();
            fs::write(&victim, b"kept").unwrap();
            if planted == "link" {
                std::os::unix::fs::symlink(&victim, &file).unwrap();
            } else {
                fs::write(&file, b"an earlier process's label").unwrap();
            }

            guarded(handle).plugin().panic_in = "activate";
            activate(handle);
            let metadata = fs::symlink_metadata(&file).unwrap();
            assert!(metadata.is_file(), "{planted}: not a regular file");
            assert_eq!(metadata.permissions().mode() & 0o777, 0o600, "{planted}");
            assert_eq!(fs::read(&file).unwrap(), b"probe_label", "{planted}");
            assert_eq!(fs::read(&victim).unwrap(), b"kept", "{planted}");
            // SAFETY: the handle is live and not used again.
            unsafe { cleanup::<Probe>(handle) };
            fs::remove_dir_all(dir).unwrap();
        }
    }

    /// A fault under a relative `$XDG_RUNTIME_DIR` would land in the host's
    /// working directory.
    #[test]
    fn relative_runtime_dir_stays_unwritten() {
        const TEST: &str = "tests::relative_runtime_dir_stays_unwritten";
        if std::env::var_os("PLUGIN_GUARD_CHILD").is_some() {
            let handle = instantiate(c"probe_label", || Ok(Probe::new()));
            guarded(handle).plugin().panic_in = "activate";
            activate(handle);
            // SAFETY: the handle is live and not used again.
            unsafe { cleanup::<Probe>(handle) };
            return;
        }
        let dir = std::env::temp_dir().join(format!("plugin-guard-cwd-{}", std::process::id()));
        // Created here and private, so nothing else can have planted it.
        DirBuilder::new().mode(0o700).create(&dir).unwrap();
        for (runtime_dir, written) in [(Path::new("."), false), (&dir, true)] {
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([TEST, "--exact"])
                .env("PLUGIN_GUARD_CHILD", "1")
                .env("XDG_RUNTIME_DIR", runtime_dir)
                .current_dir(&dir)
                .output()
                .unwrap();
            let report = String::from_utf8_lossy(&child.stdout);
            assert!(
                child.status.success() && report.contains("1 passed"),
                "{runtime_dir:?}: {report}"
            );
            assert_eq!(dir.join("bigsound").exists(), written, "{runtime_dir:?}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn pass_through_skips_null_buffers() {
        let (input, mut output) = ([0.5_f32; 4], [0.25_f32; 4]);
        // SAFETY: each buffer is null or holds 4 samples.
        unsafe {
            pass_through(std::ptr::null(), output.as_mut_ptr(), 4);
            pass_through(input.as_ptr(), std::ptr::null_mut(), 4);
        }
        assert_eq!(output, [0.25; 4]);
    }

    #[test]
    fn input_policy_bounds_every_sample() {
        // The policy: non-finite and subnormal to 0, finite to ±MAX_INPUT.
        for (x, expected) in [
            (0.5, 0.5),
            (-1.0, -1.0),
            (8.0, 8.0),
            (9.0, 8.0),
            (-1e30, -8.0),
            (f32::MAX, 8.0),
            (f32::MIN_POSITIVE, f32::MIN_POSITIVE),
            (1e-40, 0.0),
            (-1e-40, 0.0),
            (f32::NAN, 0.0),
            (f32::INFINITY, 0.0),
            (f32::NEG_INFINITY, 0.0),
        ] {
            assert_eq!(input_sample(x).to_bits(), expected.to_bits(), "{x:e}");
        }
    }
}
