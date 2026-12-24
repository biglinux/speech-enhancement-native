//! Float math of the separator. `exp` is `ops::exp8` lane for lane, so the
//! 8-lane [`softmax`] and [`tanh_all`] give the scalar functions' bits. The LSTM
//! gates, whose 8-bit products err far more, take the shorter [`exp_neg`].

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

/// `exp(-x)`, 8 lanes, within 8e-5 relative for `|x| <= 40` and held there: the
/// minimax cubic of `2^f` on `[-0.5, 0.5]`. A NaN stays one.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn exp_neg(x: __m256) -> __m256 {
    // `_mm256_max_ps` and `_mm256_min_ps` return their second operand on a NaN.
    let x = _mm256_max_ps(_mm256_set1_ps(-40.0), x);
    let x = _mm256_min_ps(_mm256_set1_ps(40.0), x);
    let to_power = _mm256_set1_ps(-LOG2_E);
    // At 1.5 · 2²³ the sum rounds to an integer, held in its low bits.
    let magic = _mm256_set1_ps(12_582_912.0);
    let shifted = _mm256_fmadd_ps(x, to_power, magic);
    let f = _mm256_fmsub_ps(x, to_power, _mm256_sub_ps(shifted, magic));
    let mut p = _mm256_set1_ps(0.055_171_775);
    for c in [0.242_611_37, 0.693_260_97, 0.999_928_03] {
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(c));
    }
    let power = _mm256_slli_epi32::<23>(_mm256_castps_si256(shifted));
    _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), power))
}

/// The sigmoids of `a` and `b`, 8 lanes each, for one division: `exp_neg` stops
/// at e⁴⁰, whose square an f32 holds.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn sigmoids(a: __m256, b: __m256) -> (__m256, __m256) {
    let one = _mm256_set1_ps(1.0);
    let (da, db) = (
        _mm256_add_ps(one, exp_neg(a)),
        _mm256_add_ps(one, exp_neg(b)),
    );
    let inv = _mm256_div_ps(one, _mm256_mul_ps(da, db));
    (_mm256_mul_ps(inv, db), _mm256_mul_ps(inv, da))
}

/// Mean and variance over every value of `parts`, summed in 32 independent lanes
/// so the sums vectorize.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn mean_var<'a>(parts: impl Iterator<Item = &'a [f32]> + Clone) -> (f32, f32) {
    #[inline(always)]
    fn sum<'a>(parts: impl Iterator<Item = &'a [f32]>, f: impl Fn(f32) -> f32) -> f32 {
        let (mut lanes, mut rest) = ([0f32; 32], 0f32);
        for part in parts {
            let (chunks, tail) = part.as_chunks::<32>();
            for c in chunks {
                for (l, &v) in lanes.iter_mut().zip(c) {
                    *l += f(v);
                }
            }
            rest += tail.iter().map(|&v| f(v)).sum::<f32>();
        }
        lanes.iter().sum::<f32>() + rest
    }
    let n = parts.clone().map(<[f32]>::len).sum::<usize>() as f32;
    let mean = sum(parts.clone(), |v| v) / n;
    (mean, sum(parts, |v| (v - mean) * (v - mean)) / n)
}

/// `(x - mean) / √(var + eps)` with one gain and bias per value, into `out`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn normalize(
    x: &[f32],
    (mean, var): (f32, f32),
    eps: f32,
    g: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    let inv = 1.0 / (var + eps).sqrt();
    let n = x.len();
    let (g, b, out) = (&g[..n], &b[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * g[i] + b[i];
    }
}

/// Normalizes `x` over its whole length into `out`, with one gain and bias per value.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn layer_norm(x: &[f32], g: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    normalize(x, mean_var(std::iter::once(x)), eps, g, b, out);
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

    /// The sigmoids of any pair stay near f64's, and a NaN reaches its own only.
    #[test]
    fn sigmoids_track_f64() {
        if crate::tests::skipped() {
            return;
        }
        let run = |a: [f32; 8], b: [f32; 8]| {
            let (mut p, mut q) = ([0f32; 8], [0f32; 8]);
            // SAFETY: the CPU has AVX2 and FMA; every array holds 8 values.
            unsafe {
                let (x, y) = sigmoids(_mm256_loadu_ps(a.as_ptr()), _mm256_loadu_ps(b.as_ptr()));
                _mm256_storeu_ps(p.as_mut_ptr(), x);
                _mm256_storeu_ps(q.as_mut_ptr(), y);
            }
            (p, q)
        };
        let near = |got: f32, x: f32| {
            let want = 1.0 / (1.0 + (-f64::from(x)).exp());
            // The absolute part covers inputs past the ±40 `exp_neg` holds.
            (f64::from(got) - want).abs() <= 1e-4 * want + 1e-16
        };
        for i in -600..600 {
            let a: [f32; 8] = std::array::from_fn(|l| (i as f32 + l as f32 / 8.0) / 10.0);
            let b = a.map(|v| -v);
            let (p, q) = run(a, b);
            for l in 0..8 {
                assert!(
                    near(p[l], a[l]) && near(q[l], b[l]),
                    "{}: {} {}",
                    a[l],
                    p[l],
                    q[l]
                );
            }
        }
        let (p, _) = run([f32::NAN; 8], [f32::INFINITY; 8]);
        assert!(p.iter().all(|v| v.is_nan()));
        let (p, q) = run([f32::INFINITY; 8], [f32::NEG_INFINITY; 8]);
        assert!(p.iter().all(|&v| v == 1.0) && q.iter().all(|&v| (0.0..1e-16).contains(&v)));
    }

    /// The parts count as one vector, their lengths no multiple of the lanes.
    #[test]
    fn moments_match_f64() {
        if crate::tests::skipped() {
            return;
        }
        let x: Vec<f32> = (0..211)
            .map(|i| (i * 37 % 101) as f32 / 10.0 - 3.0)
            .collect();
        let n = x.len() as f64;
        let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var = x
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / n;
        for cut in [0, 1, 40, 128] {
            let (a, b) = x.split_at(cut);
            // SAFETY: the CPU has AVX2 and FMA.
            let got = unsafe { mean_var([a, b].into_iter()) };
            assert!(
                (f64::from(got.0) - mean).abs() < 1e-5,
                "{cut}: {got:?}, {mean}"
            );
            assert!(
                (f64::from(got.1) - var).abs() < 1e-4,
                "{cut}: {got:?}, {var}"
            );
        }
    }
}
