//! C API for reference comparison and embedding. No Rust references are formed
//! over simultaneous input/output memory: exact in-place operation is supported.
use crate::{AudioProcessor, Bundle, model::BINS};
use ops::DenormalGuard;
use plugin_guard::no_unwind;
use std::ffi::{CStr, c_char, c_void};

/// # Safety
/// path must point to a NUL-terminated UTF-8 directory. Returns NULL on any load error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dpdfnet_native_create(path: *const c_char) -> *mut c_void {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    no_unwind(std::ptr::null_mut(), || {
        // SAFETY: non-null, and the caller guarantees a NUL-terminated string.
        let Some(audio) = unsafe { CStr::from_ptr(path) }
            .to_str()
            .ok()
            .and_then(|path| Bundle::open(path).ok())
            .and_then(|bundle| AudioProcessor::new(bundle).ok())
        else {
            return std::ptr::null_mut();
        };
        Box::into_raw(Box::new(audio)).cast()
    })
}
/// # Safety
/// h is a live handle from create(), not concurrently used or already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dpdfnet_native_destroy(h: *mut c_void) {
    if !h.is_null() {
        no_unwind((), || {
            // SAFETY: `h` came from `Box::into_raw` in create() and the caller
            // guarantees it is not used again.
            drop(unsafe { Box::from_raw(h.cast::<AudioProcessor>()) })
        });
    }
}
/// # Safety
/// Same handle contract. Only between independent streams; not concurrently with processing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dpdfnet_native_reset(h: *mut c_void) {
    // SAFETY: null or a live handle from create() with no other user.
    if let Some(audio) = unsafe { h.cast::<AudioProcessor>().as_mut() }
        && !no_unwind(false, || {
            audio.reset();
            true
        })
    {
        audio.latch_fault();
    }
}
/// 0; -1 for a null pointer, with `output` left alone; -2 once the handle has failed,
/// from then on with silence in `output` until reset().
/// # Safety
/// Input/output each cover n f32 values; either disjoint or exactly identical.
/// Partial overlap is not supported. No concurrent calls on the same handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dpdfnet_native_process(
    h: *mut c_void,
    input: *const f32,
    output: *mut f32,
    n: usize,
    db: f32,
) -> i32 {
    // SAFETY: null or a live handle from create() with no other user.
    let Some(audio) = (unsafe { h.cast::<AudioProcessor>().as_mut() }) else {
        return -1;
    };
    if input.is_null() || output.is_null() {
        return -1;
    }
    let _denormals = DenormalGuard::new();
    let ran = no_unwind(false, || {
        audio.set_attenuation_db(db);
        for i in 0..n {
            // SAFETY: both buffers cover `n` floats. Sample `i` is read before it
            // is written and never again, so exact aliasing is fine.
            let x = unsafe { input.add(i).read() };
            let y = audio.sample(x);
            // SAFETY: as above.
            unsafe { output.add(i).write(y) };
        }
        true
    });
    if !ran {
        audio.latch_fault();
        // SAFETY: `output` covers `n` floats.
        unsafe { std::ptr::write_bytes(output, 0, n) };
    }
    if audio.faulted() { -2 } else { 0 }
}
/// 0; -1 for a null pointer, with `output` left alone; -2 when the result is not finite,
/// with it in `output`, or when the handle has failed, with zeros there until reset().
/// # Safety
/// Buffers cover 962 floats, disjoint or exactly identical. Spectrum test API;
/// do not mix spectrum calls and audio calls without reset().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dpdfnet_native_spectrum(
    h: *mut c_void,
    input: *const f32,
    output: *mut f32,
) -> i32 {
    // SAFETY: null or a live handle from create() with no other user.
    let Some(audio) = (unsafe { h.cast::<AudioProcessor>().as_mut() }) else {
        return -1;
    };
    if input.is_null() || output.is_null() {
        return -1;
    }
    let mut spec = [0.0f32; BINS * 2];
    // SAFETY: `input` covers BINS * 2 floats; `spec` is a local array.
    unsafe { std::ptr::copy_nonoverlapping(input, spec.as_mut_ptr(), BINS * 2) };
    if audio.faulted() {
        // SAFETY: `output` covers BINS * 2 floats.
        unsafe { std::ptr::write_bytes(output, 0, BINS * 2) };
        return -2;
    }
    let _denormals = DenormalGuard::new();
    let finite = no_unwind(None, || {
        // The reference has no input floor.
        audio.model.set_input_floor(false);
        let y = audio.model.process_spectrum(&spec, 0.0);
        assert_eq!(y.len(), BINS * 2);
        // SAFETY: `output` covers BINS * 2 floats, `y` holds as many (asserted)
        // and is owned by the model, so the copy cannot overlap even when
        // `output == input`.
        unsafe { std::ptr::copy_nonoverlapping(y.as_ptr(), output, BINS * 2) };
        Some(y.iter().all(|v| v.is_finite()))
    });
    match finite {
        Some(true) => 0,
        Some(false) => -2,
        None => {
            audio.latch_fault();
            // SAFETY: `output` covers BINS * 2 floats.
            unsafe { std::ptr::write_bytes(output, 0, BINS * 2) };
            -2
        }
    }
}
/// Returns the required length, copying only when capacity suffices; 0 for a null
/// handle or an unknown id.
/// # Safety
/// Same handle contract; output may be null for length query. Otherwise valid for capacity floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dpdfnet_native_trace(
    h: *const c_void,
    id: usize,
    output: *mut f32,
    capacity: usize,
) -> usize {
    // SAFETY: null or a live handle from create().
    let Some(audio) = (unsafe { h.cast::<AudioProcessor>().as_ref() }) else {
        return 0;
    };
    no_unwind(0, || {
        let Some(v) = audio.model.trace(id) else {
            return 0;
        };
        if !output.is_null() && capacity >= v.len() {
            // SAFETY: the caller guarantees `capacity` floats at `output`.
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), output, v.len()) };
        }
        v.len()
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn dpdfnet_native_latency_samples() -> usize {
    crate::audio::LATENCY
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    const MODEL: *const c_char = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/model/dpdfnet2_48khz_hr-w8a16\0"
    )
    .as_ptr()
    .cast();

    #[test]
    fn null_pointers_are_refused() {
        let input = [0.0f32; BINS * 2];
        let mut output = [0.0f32; BINS * 2];
        let (i, o) = (input.as_ptr(), output.as_mut_ptr());
        // SAFETY: every pointer is null or covers the floats the call asks for, and
        // the handle is destroyed once.
        unsafe {
            assert!(dpdfnet_native_create(null()).is_null());
            dpdfnet_native_reset(null_mut());
            dpdfnet_native_destroy(null_mut());
            let h = dpdfnet_native_create(MODEL);
            for (h, i, o, status) in [
                (h, i, o, 0),
                (null_mut(), i, o, -1),
                (h, null(), o, -1),
                (h, i, null_mut(), -1),
            ] {
                let case = (h.is_null(), i.is_null(), o.is_null());
                assert_eq!(dpdfnet_native_spectrum(h, i, o), status, "{case:?}");
                assert_eq!(
                    dpdfnet_native_process(h, i, o, 480, 0.0),
                    status,
                    "{case:?}"
                );
            }
            dpdfnet_native_destroy(h);
        }
    }

    #[test]
    fn failed_handle_gives_zeros_until_reset() {
        let input = [0.5f32; BINS * 2];
        let mut output = [1.0f32; BINS * 2];
        // SAFETY: the buffers cover the floats each call asks for, and the handle is
        // live until it is destroyed once.
        unsafe {
            let h = dpdfnet_native_create(MODEL);
            (*h.cast::<AudioProcessor>()).latch_fault();
            let o = output.as_mut_ptr();
            assert_eq!(dpdfnet_native_spectrum(h, input.as_ptr(), o), -2);
            assert_eq!(output, [0.0; BINS * 2]);
            output.fill(1.0);
            let o = output.as_mut_ptr();
            assert_eq!(
                dpdfnet_native_process(h, input.as_ptr(), o, BINS * 2, 100.0),
                -2
            );
            assert_eq!(output, [0.0; BINS * 2]);
            dpdfnet_native_reset(h);
            let o = output.as_mut_ptr();
            assert_eq!(dpdfnet_native_spectrum(h, input.as_ptr(), o), 0);
            dpdfnet_native_destroy(h);
        }
    }

    #[test]
    fn trace_writes_within_capacity() {
        const UNWRITTEN: f32 = -7.0;
        // SAFETY: `out` covers the capacity given, and the handle is destroyed once.
        unsafe {
            let h = dpdfnet_native_create(MODEL);
            let len = dpdfnet_native_trace(h, 0, null_mut(), usize::MAX);
            assert!(len > 0);
            let mut out = vec![UNWRITTEN; len];
            let p = out.as_mut_ptr();
            assert_eq!(dpdfnet_native_trace(null(), 0, p, len), 0);
            assert_eq!(dpdfnet_native_trace(h, 0, p, len - 1), len);
            assert_eq!(out, vec![UNWRITTEN; len]);
            assert_eq!(dpdfnet_native_trace(h, 0, out.as_mut_ptr(), len), len);
            assert!(!out.contains(&UNWRITTEN));
            dpdfnet_native_destroy(h);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[expect(deprecated, reason = "_mm_getcsr is the only stable reader of MXCSR")]
    fn process_restores_caller_fp_environment() {
        use std::arch::x86_64::_mm_getcsr;
        // SAFETY: `x` covers `n` floats, and the handle is destroyed once.
        unsafe {
            let h = dpdfnet_native_create(MODEL);
            assert!(!h.is_null());
            let before = _mm_getcsr();
            assert_eq!(before & 0x8040, 0, "FTZ/DAZ already set");
            let mut x = vec![1e-3f32; 4800];
            let n = x.len();
            let p = x.as_mut_ptr();
            assert_eq!(dpdfnet_native_process(h, p, p, n, 100.0), 0);
            assert_eq!(_mm_getcsr(), before);
            dpdfnet_native_destroy(h);
        }
    }
}
