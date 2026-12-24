//! LADSPA 1.1's C interface (ladspa.h) and the entry points of a guarded plugin.
//!
//! A plugin implements [`Plugin`] and lists [`connect_port`], [`activate`], [`run`]
//! and [`cleanup`] over it in its [`Descriptor`]; its own `instantiate` builds the
//! instance through [`crate::instantiate`].

use std::ffi::{CStr, c_char, c_int, c_ulong, c_void};

use crate::pass_through;

pub const PORT_INPUT: c_int = 0x1;
pub const PORT_OUTPUT: c_int = 0x2;
pub const PORT_CONTROL: c_int = 0x4;
pub const PORT_AUDIO: c_int = 0x8;

pub const HINT_BOUNDED_BELOW: c_int = 0x1;
pub const HINT_BOUNDED_ABOVE: c_int = 0x2;
pub const HINT_TOGGLED: c_int = 0x4;
pub const HINT_INTEGER: c_int = 0x20;
pub const HINT_DEFAULT_MINIMUM: c_int = 0x40;
pub const HINT_DEFAULT_MIDDLE: c_int = 0xC0;
/// A quarter of the lower bound and three of the upper.
pub const HINT_DEFAULT_HIGH: c_int = 0x100;
pub const HINT_DEFAULT_MAXIMUM: c_int = 0x140;
pub const HINT_DEFAULT_0: c_int = 0x200;
pub const HINT_DEFAULT_1: c_int = 0x240;

/// An instance as the host holds it.
pub type Handle = *mut c_void;

/// `LADSPA_PortRangeHint`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Hint {
    pub descriptor: c_int,
    pub lower: f32,
    pub upper: f32,
}

impl Hint {
    /// No range and no default, as for an audio port.
    pub const NONE: Self = Self {
        descriptor: 0,
        lower: 0.0,
        upper: 0.0,
    };

    /// A whole number of samples, for an output named `latency`.
    pub const LATENCY: Self = Self {
        descriptor: HINT_BOUNDED_BELOW | HINT_INTEGER,
        lower: 0.0,
        upper: 0.0,
    };

    /// `lower` to `upper`, with `hints`, further `HINT_*` bits, the default among them.
    #[must_use]
    pub const fn bounded(hints: c_int, lower: f32, upper: f32) -> Self {
        Self {
            descriptor: HINT_BOUNDED_BELOW | HINT_BOUNDED_ABOVE | hints,
            lower,
            upper,
        }
    }

    /// Off below 0.5 and on from there, with `default`, a `HINT_DEFAULT_*` or 0 for none.
    #[must_use]
    pub const fn toggled(default: c_int) -> Self {
        Self {
            descriptor: HINT_TOGGLED | default,
            lower: 0.0,
            upper: 1.0,
        }
    }

    /// The value a host that applies the hint starts the control at, on the linear
    /// scale; `None` without a default.
    #[must_use]
    pub const fn default_value(&self) -> Option<f32> {
        let (lower, upper) = (self.lower, self.upper);
        Some(match self.descriptor & 0x3C0 {
            HINT_DEFAULT_MINIMUM => lower,
            0x80 => 0.75 * lower + 0.25 * upper,
            HINT_DEFAULT_MIDDLE => 0.5 * lower + 0.5 * upper,
            HINT_DEFAULT_HIGH => 0.25 * lower + 0.75 * upper,
            HINT_DEFAULT_MAXIMUM => upper,
            HINT_DEFAULT_0 => 0.0,
            HINT_DEFAULT_1 => 1.0,
            0x280 => 100.0,
            0x2C0 => 440.0,
            _ => return None,
        })
    }
}

/// The names of `N` ports, as a descriptor points at them.
pub struct PortNames<const N: usize>([*const c_char; N]);

// SAFETY: the pointers are to static C strings, which nothing writes.
unsafe impl<const N: usize> Sync for PortNames<N> {}

impl<const N: usize> PortNames<N> {
    #[must_use]
    pub const fn new(names: [&'static CStr; N]) -> Self {
        let mut pointers = [std::ptr::null(); N];
        let mut port = 0;
        while port < N {
            pointers[port] = names[port].as_ptr();
            port += 1;
        }
        Self(pointers)
    }

    #[must_use]
    pub const fn as_ptr(&self) -> *const *const c_char {
        self.0.as_ptr()
    }
}

/// `LADSPA_Descriptor`.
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
    pub instantiate: Option<unsafe extern "C" fn(*const Descriptor, c_ulong) -> Handle>,
    pub connect_port: Option<unsafe extern "C" fn(Handle, c_ulong, *mut f32)>,
    pub activate: Option<unsafe extern "C" fn(Handle)>,
    pub run: Option<unsafe extern "C" fn(Handle, c_ulong)>,
    pub run_adding: Option<unsafe extern "C" fn(Handle, c_ulong)>,
    pub set_run_adding_gain: Option<unsafe extern "C" fn(Handle, f32)>,
    pub deactivate: Option<unsafe extern "C" fn(Handle)>,
    pub cleanup: Option<unsafe extern "C" fn(Handle)>,
}

// SAFETY: nothing writes a descriptor or what it points at once it is made, and a
// host may only read them.
unsafe impl Sync for Descriptor {}

/// The value of a control port; unconnected and non-finite both read as `None`.
///
/// # Safety
/// `port` is null or points at a float the host keeps valid, as it does during `run`.
#[must_use]
pub unsafe fn control(port: *const f32) -> Option<f32> {
    // SAFETY: the caller's contract.
    unsafe { port.as_ref() }.copied().filter(|v| v.is_finite())
}

/// Writes a control output, unless the host left it unconnected.
///
/// # Safety
/// As for [`control`], and nothing else borrows the float.
pub unsafe fn report(port: *mut f32, value: f32) {
    // SAFETY: the caller's contract.
    if let Some(port) = unsafe { port.as_mut() } {
        *port = value;
    }
}

/// The port of the input that passes through a failed instance.
pub const INPUT: usize = 0;
/// The port of the output it passes to.
pub const OUTPUT: usize = 1;

/// What the entry points drive behind a [`crate::Guarded`].
pub trait Plugin {
    /// The port of the `latency` output, which [`activate`] and [`run`] write.
    const LATENCY: usize;
    /// What each control output reads once the instance failed, by port.
    const FAILED: &'static [(usize, f32)];

    /// The buffers the host connected, by port, null while unconnected.
    fn ports(&mut self) -> &mut [*mut f32];

    /// `activate`: a new stream, the connections kept.
    ///
    /// # Safety
    /// Every connected control port holds one float.
    unsafe fn reset(&mut self);

    /// Samples from input to output under the controls as they stand.
    ///
    /// # Safety
    /// As for [`Self::reset`].
    unsafe fn latency(&self) -> usize;

    /// Processes `n` samples.
    ///
    /// # Safety
    /// [`INPUT`] and [`OUTPUT`] are connected, every connected audio port holds at
    /// least `n` samples and every connected control port one float.
    unsafe fn run(&mut self, n: usize);
}

/// `connect_port`; a port past the plugin's is ignored.
///
/// # Safety
/// As for [`crate::instance`].
pub unsafe extern "C" fn connect_port<P: Plugin>(h: Handle, port: c_ulong, data: *mut f32) {
    // SAFETY: the caller's contract.
    if let Some(guarded) = unsafe { crate::instance::<P>(h) }
        && let Some(slot) = guarded.plugin().ports().get_mut(port as usize)
    {
        *slot = data;
    }
}

/// `activate`; it reports the latency already, since PipeWire's filter-chain reads the
/// port here, once, before the first run.
///
/// # Safety
/// As for [`crate::instance`], and the connected control ports hold one float each.
pub unsafe extern "C" fn activate<P: Plugin>(h: Handle) {
    // SAFETY: the caller's contract.
    if let Some(guarded) = unsafe { crate::instance::<P>(h) } {
        // SAFETY: the caller answers for the control ports.
        guarded.activate(|plugin| unsafe {
            plugin.reset();
            report_latency(plugin);
        });
        if guarded.healthy().is_none() {
            // SAFETY: as above.
            unsafe { report_failure(guarded.plugin()) };
        }
    }
}

/// Writes the latency port.
///
/// # Safety
/// As for [`Plugin::latency`].
unsafe fn report_latency<P: Plugin>(plugin: &mut P) {
    // SAFETY: the caller's contract; no other borrow of the port is alive.
    unsafe {
        let latency = plugin.latency() as f32;
        report(plugin.ports()[P::LATENCY], latency);
    }
}

/// Writes what the control outputs of a failed instance read.
///
/// # Safety
/// Every connected control port holds one float.
unsafe fn report_failure<P: Plugin>(plugin: &mut P) {
    for &(port, value) in P::FAILED {
        // SAFETY: the caller's contract; no other borrow of the port is alive.
        unsafe { report(plugin.ports()[port], value) };
    }
}

/// `run`; without [`INPUT`] the output is silence, and without either the control
/// outputs alone are written.
///
/// # Safety
/// As for [`crate::instance`], and the connected ports hold what [`Plugin::run`]
/// asks for.
pub unsafe extern "C" fn run<P: Plugin>(h: Handle, n: c_ulong) {
    // SAFETY: the caller's contract.
    let Some(guarded) = (unsafe { crate::instance::<P>(h) }) else {
        return;
    };
    let ports = guarded.plugin().ports();
    let (input, output) = (ports[INPUT], ports[OUTPUT]);
    let n = n as usize;
    if input.is_null() && !output.is_null() {
        // SAFETY: the caller answers for the output's size.
        unsafe { std::ptr::write_bytes(output, 0, n) };
    }
    guarded.run(
        // SAFETY: `run` has both buffers, and the caller answers for the sizes.
        |plugin| unsafe {
            if !input.is_null() && !output.is_null() {
                plugin.run(n);
            }
            report_latency(plugin);
        },
        |plugin| {
            // SAFETY: as above.
            unsafe {
                pass_through(input, output, n);
                report_failure(plugin);
            }
        },
    );
}

/// `cleanup`.
///
/// # Safety
/// As for [`crate::cleanup`].
pub unsafe extern "C" fn cleanup<P: Plugin>(h: Handle) {
    // SAFETY: the caller's contract.
    unsafe { crate::cleanup::<P>(h) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Panics on a first sample of [`PANIC`] or more.
    struct Copies([*mut f32; 4]);

    const FAULT: usize = 2;
    const DELAY: usize = 3;
    const PANIC: f32 = 2.0;

    impl Plugin for Copies {
        const LATENCY: usize = DELAY;
        const FAILED: &'static [(usize, f32)] = &[(FAULT, 1.0), (DELAY, 0.0)];
        fn ports(&mut self) -> &mut [*mut f32] {
            &mut self.0
        }
        unsafe fn reset(&mut self) {}
        unsafe fn latency(&self) -> usize {
            7
        }
        unsafe fn run(&mut self, n: usize) {
            // SAFETY: the caller's contract; the tests connect 4 samples.
            unsafe {
                assert!(*self.0[INPUT] < PANIC, "copies panics in run");
                pass_through(self.0[INPUT], self.0[OUTPUT], n);
            }
        }
    }

    #[test]
    fn lost_input_plays_silence() {
        let (mut input, mut output) = ([0.5f32; 4], [0.0f32; 4]);
        let h = crate::instantiate(c"copies", || Ok(Copies([std::ptr::null_mut(); 4])));
        let mut play = |input: *mut f32| {
            // SAFETY: a live handle, and each buffer null or of 4 samples.
            unsafe {
                connect_port::<Copies>(h, INPUT as c_ulong, input);
                connect_port::<Copies>(h, OUTPUT as c_ulong, output.as_mut_ptr());
                run::<Copies>(h, 4);
            }
            output
        };
        assert_eq!(play(input.as_mut_ptr()), [0.5; 4]);
        assert_eq!(play(std::ptr::null_mut()), [0.0; 4]);
        // SAFETY: the handle is used no more.
        unsafe { cleanup::<Copies>(h) };
    }

    #[test]
    fn panic_sets_the_fault_port() {
        let (mut input, mut output) = ([PANIC; 4], [0.0f32; 4]);
        let mut fault = 0.0f32;
        let h = crate::instantiate(c"copies", || Ok(Copies([std::ptr::null_mut(); 4])));
        // SAFETY: a live handle until its cleanup, and the buffers hold 4 samples.
        unsafe {
            // No fault file: BigSound watches the folder of the session's.
            crate::instance::<Copies>(h).unwrap().runtime_dir = None;
            connect_port::<Copies>(h, INPUT as c_ulong, input.as_mut_ptr());
            connect_port::<Copies>(h, OUTPUT as c_ulong, output.as_mut_ptr());
            connect_port::<Copies>(h, FAULT as c_ulong, &raw mut fault);
            run::<Copies>(h, 4);
            cleanup::<Copies>(h);
        }
        assert_eq!((fault, output), (1.0, input));
    }

    /// A host may keep the port's float from an instance before.
    #[test]
    fn failed_instance_activates_without_latency() {
        let (mut input, mut output) = ([PANIC; 4], [0.0f32; 4]);
        let mut latency = -1.0f32;
        let h = crate::instantiate(c"copies", || Ok(Copies([std::ptr::null_mut(); 4])));
        // SAFETY: a live handle until its cleanup, and the buffers hold 4 samples.
        unsafe {
            // No fault file: BigSound watches the folder of the session's.
            crate::instance::<Copies>(h).unwrap().runtime_dir = None;
            connect_port::<Copies>(h, INPUT as c_ulong, input.as_mut_ptr());
            connect_port::<Copies>(h, OUTPUT as c_ulong, output.as_mut_ptr());
            run::<Copies>(h, 4);
            connect_port::<Copies>(h, DELAY as c_ulong, &raw mut latency);
            activate::<Copies>(h);
            cleanup::<Copies>(h);
        }
        assert_eq!(latency, 0.0);
    }

    #[test]
    fn latency_needs_no_audio() {
        let mut latency = -1.0f32;
        let h = crate::instantiate(c"copies", || Ok(Copies([std::ptr::null_mut(); 4])));
        // SAFETY: a live handle until its cleanup, and `latency` outlives it.
        unsafe {
            connect_port::<Copies>(h, DELAY as c_ulong, &raw mut latency);
            run::<Copies>(h, 0);
            cleanup::<Copies>(h);
        }
        assert_eq!(latency, 7.0);
    }

    #[test]
    fn activate_reports_the_latency() {
        let mut latency = -1.0f32;
        let h = crate::instantiate(c"copies", || Ok(Copies([std::ptr::null_mut(); 4])));
        // SAFETY: a live handle until its cleanup, and `latency` outlives it.
        unsafe {
            // Unconnected, the port is left alone.
            activate::<Copies>(h);
            connect_port::<Copies>(h, DELAY as c_ulong, &raw mut latency);
            activate::<Copies>(h);
            cleanup::<Copies>(h);
        }
        assert_eq!(latency, 7.0);
    }

    /// The values are `ladspa.h`'s, by the numbers of its `LADSPA_HINT_DEFAULT_*`.
    #[test]
    fn hint_defaults_follow_ladspa_h() {
        for (default, expected) in [
            (0x0, None),
            (0x40, Some(-20.0)),
            (0x80, Some(-10.0)),
            (0xC0, Some(0.0)),
            (0x100, Some(10.0)),
            (0x140, Some(20.0)),
            (0x200, Some(0.0)),
            (0x240, Some(1.0)),
            (0x280, Some(100.0)),
            (0x2C0, Some(440.0)),
        ] {
            let hint = Hint::bounded(default, -20.0, 20.0);
            assert_eq!(hint.default_value(), expected, "default {default:#x}");
        }
        let gate = Hint::bounded(HINT_DEFAULT_MIDDLE, 0.0, 80.0);
        assert_eq!(gate.default_value(), Some(40.0));
    }
}
