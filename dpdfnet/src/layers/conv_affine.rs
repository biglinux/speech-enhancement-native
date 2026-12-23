//! AVX kernel for the 1x1 depthwise convolutions over 64 channels: a scale and
//! bias per channel, then the activation, with the generic path's FMA policy.
use super::{Activation, Conv, View};
use std::arch::x86_64::*;

/// # Safety
/// The CPU must support AVX, and `y` must be valid for writing eight values.
#[target_feature(enable = "avx")]
unsafe fn relu_store(y: *mut f32, x: __m256) {
    // `_mm256_max_ps` returns its second operand on a NaN, as `f32::max` returns 0.
    let positive = _mm256_max_ps(x, _mm256_setzero_ps());
    // SAFETY: the store covers `y[..8]`, which the caller guarantees.
    unsafe { _mm256_storeu_ps(y, positive) };
}

/// # Safety
/// The CPU must support AVX, and the kernel contract of `conv_fast` must hold for
/// a 64-channel depthwise 1x1 convolution.
#[target_feature(enable = "avx")]
pub(super) unsafe fn affine(
    c: &Conv,
    x: View<'_>,
    out: &mut [f32],
    of: usize,
    spacing: usize,
    offset: usize,
) {
    // SAFETY: `c.w` and `c.b` hold 64 values, read in 8-wide groups below 64; a
    // valid input position reads row `xi - c.pad < x.f` of 64 values, and each
    // store covers 32 channels of output position `f < of`, inside `out`.
    unsafe {
        for j in (0..64).step_by(32) {
            let w0 = _mm256_loadu_ps(c.w.as_ptr().add(j));
            let b0 = _mm256_loadu_ps(c.b.as_ptr().add(j));
            let w1 = _mm256_loadu_ps(c.w.as_ptr().add(j + 8));
            let b1 = _mm256_loadu_ps(c.b.as_ptr().add(j + 8));
            let w2 = _mm256_loadu_ps(c.w.as_ptr().add(j + 16));
            let b2 = _mm256_loadu_ps(c.b.as_ptr().add(j + 16));
            let w3 = _mm256_loadu_ps(c.w.as_ptr().add(j + 24));
            let b3 = _mm256_loadu_ps(c.b.as_ptr().add(j + 24));
            for f in 0..of {
                let xi = f * c.stride;
                let y = out.as_mut_ptr().add(f * spacing + offset + j);
                let valid = xi >= c.pad && xi - c.pad < x.f;
                let row = if valid {
                    x.data.as_ptr().add((xi - c.pad) * 64 + j)
                } else {
                    std::ptr::null()
                };
                let a0 = if valid {
                    _mm256_add_ps(b0, _mm256_mul_ps(_mm256_loadu_ps(row.add(0)), w0))
                } else {
                    b0
                };
                let a1 = if valid {
                    _mm256_add_ps(b1, _mm256_mul_ps(_mm256_loadu_ps(row.add(8)), w1))
                } else {
                    b1
                };
                let a2 = if valid {
                    _mm256_add_ps(b2, _mm256_mul_ps(_mm256_loadu_ps(row.add(16)), w2))
                } else {
                    b2
                };
                let a3 = if valid {
                    _mm256_add_ps(b3, _mm256_mul_ps(_mm256_loadu_ps(row.add(24)), w3))
                } else {
                    b3
                };
                if matches!(c.act, Activation::Relu) {
                    relu_store(y.add(0), a0);
                    relu_store(y.add(8), a1);
                    relu_store(y.add(16), a2);
                    relu_store(y.add(24), a3);
                } else {
                    _mm256_storeu_ps(y.add(0), a0);
                    _mm256_storeu_ps(y.add(8), a1);
                    _mm256_storeu_ps(y.add(16), a2);
                    _mm256_storeu_ps(y.add(24), a3);
                }
            }
        }
    }
}

#[cfg(test)]
mod activation_tests {
    use super::*;
    #[test]
    fn relu_keeps_nan_out() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        let tiny = f32::from_bits(1);
        let (inf, nan) = (f32::INFINITY, f32::NAN);
        let values = [-0.0f32, 0.0, nan, inf, -inf, tiny, -tiny, -2.0];
        let mut out = [f32::NAN; 8];
        // SAFETY: AVX was just detected; both buffers hold eight values.
        unsafe { relu_store(out.as_mut_ptr(), _mm256_loadu_ps(values.as_ptr())) };
        assert_eq!(out, [0.0, 0.0, 0.0, inf, 0.0, tiny, 0.0, 0.0]);
    }
}
