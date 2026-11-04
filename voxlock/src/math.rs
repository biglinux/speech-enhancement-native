//! Float math of the separator. `exp` is `ops::exp8` lane for lane, so the
//! 8-lane [`softmax`] and [`tanh_all`] give the scalar functions' bits.

use std::arch::x86_64::*;
use std::f32::consts::{LN_2, LOG2_E};

/// `2^r · p(f)` with `r = round(x·log2 e)` and `p` the degree-5 Taylor polynomial
/// of `e^f` on `|f| <= ln2/2`: under 4e-6 relative error, 7e-6 near the clamp,
/// which keeps `2^r` a normal number.
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let r = round_even(x * LOG2_E);
    let f = x - r * LN_2;
    let mut p = 1.0 / 120.0;
    for c in [1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = p * f + c;
    }
    // `r` is an integer in [-126, 127].
    p * f32::from_bits(((r as i32 + 127) as u32) << 23)
}

/// Rounds `|v| < 2^22` to the nearest integer, ties to even, as `roundps` does:
/// adding and removing 1.5·2^23 leaves no fraction bits. `round_ties_even` is a
/// libm call on baseline x86-64.
fn round_even(v: f32) -> f32 {
    const SHIFT: f32 = 12_582_912.0;
    (v + SHIFT) - SHIFT
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

pub fn tanh(x: f32) -> f32 {
    2.0 * sigmoid(2.0 * x) - 1.0
}

/// Softmax in place, [`exp`] 8 lanes at a time; the sum keeps the scalar order.
#[target_feature(enable = "avx")]
pub fn softmax(x: &mut [f32]) {
    let (chunks, tail) = x.as_chunks::<8>();
    let mut m = _mm256_set1_ps(f32::NEG_INFINITY);
    for c in chunks {
        // SAFETY: `c` holds 8 values.
        m = _mm256_max_ps(unsafe { _mm256_loadu_ps(c.as_ptr()) }, m);
    }
    let mut lanes = [0f32; 8];
    // SAFETY: `lanes` holds 8 values.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), m) };
    // The maximum is order-independent: this is the scalar fold's value.
    let max = lanes
        .iter()
        .chain(tail)
        .fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let (chunks, tail) = x.as_chunks_mut::<8>();
    for c in chunks {
        // SAFETY: `c` holds 8 values.
        unsafe {
            let e = ops::exp8(_mm256_sub_ps(
                _mm256_loadu_ps(c.as_ptr()),
                _mm256_set1_ps(max),
            ));
            _mm256_storeu_ps(c.as_mut_ptr(), e);
        }
    }
    for v in tail {
        *v = exp(*v - max);
    }
    let sum = x.iter().fold(0.0, |s, &v| s + v);
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// [`tanh`] over a slice, 8 lanes at a time.
#[target_feature(enable = "avx")]
pub fn tanh_all(x: &mut [f32]) {
    let (chunks, tail) = x.as_chunks_mut::<8>();
    for c in chunks {
        // SAFETY: `c` holds 8 values.
        unsafe { _mm256_storeu_ps(c.as_mut_ptr(), ops::tanh8(_mm256_loadu_ps(c.as_ptr()))) };
    }
    for v in tail {
        *v = tanh(*v);
    }
}

#[inline]
pub fn mean_var(x: &[f32]) -> (f32, f32) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    (mean, var)
}

/// Normalizes `x` over its whole length into `out`, with one gain and bias per value.
#[inline]
pub fn layer_norm(x: &[f32], g: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let (mean, var) = mean_var(x);
    let d = (var + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) / d * g[i] + b[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_ties_to_even() {
        for i in -2540..=2540 {
            let v = i as f32 / 20.0;
            assert_eq!(round_even(v), v.round_ties_even(), "{v}");
        }
    }

    #[test]
    fn exp_tracks_libm() {
        let mut worst = [0f32; 2];
        for i in -8700..=8800 {
            let x = i as f32 / 100.0;
            let rel = (exp(x) - x.exp()).abs() / x.exp();
            let w = &mut worst[usize::from(x.abs() > 20.0)];
            *w = w.max(rel);
        }
        // The Taylor remainder, (ln2/2)^6 / 6! = 2.4e-6, plus rounding; r·ln2 loses
        // bits as |x| grows.
        assert!(worst[0] < 5e-6 && worst[1] < 1e-5, "{worst:?}");
    }
}
