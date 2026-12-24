//! Float math of the network, 8 lanes wide: layer norm, GELU, SiLU, softplus
//! and the reductions they need. `exp` of a value at most zero is
//! [`exp8_nonpositive`], within 3e-6; `erf` is Abramowitz and Stegun 7.1.26,
//! within 1.5e-7 before that `exp`; both far below the int8 weights' error.
//! [`exp8_cubic`] is the shorter one of the two hottest loops.

use std::arch::x86_64::*;

const LN_EPS: f32 = 1e-5;

#[inline]
#[target_feature(enable = "avx2,fma")]
fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

/// Loads `x[i..]`, a whole 8-lane group or the zero-padded tail.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn load_lanes(x: &[f32], i: usize) -> __m256 {
    if i + 8 <= x.len() {
        // SAFETY: eight values from `i` lie in `x`.
        unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) }
    } else {
        let mut tail = [0.0; 8];
        tail[..x.len() - i].copy_from_slice(&x[i..]);
        // SAFETY: `tail` holds eight values.
        unsafe { _mm256_loadu_ps(tail.as_ptr()) }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn store_lanes(x: &mut [f32], i: usize, v: __m256) {
    if i + 8 <= x.len() {
        // SAFETY: eight values from `i` lie in `x`.
        unsafe { _mm256_storeu_ps(x.as_mut_ptr().add(i), v) }
    } else {
        let mut tail = [0.0; 8];
        // SAFETY: `tail` holds eight values.
        unsafe { _mm256_storeu_ps(tail.as_mut_ptr(), v) };
        let n = x.len() - i;
        x[i..].copy_from_slice(&tail[..n]);
    }
}

/// `f(x)` lane for lane over `x` in place.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn map_lanes(x: &mut [f32], f: impl Fn(__m256) -> __m256) {
    for i in (0..x.len()).step_by(8) {
        store_lanes(x, i, f(load_lanes(x, i)));
    }
}

/// `out = (x - mean) / sqrt(var + eps) · weight + bias` over the whole of `x`,
/// the variance taken about the mean. A tail lane adds zero to both sums.
#[target_feature(enable = "avx2,fma")]
pub fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], out: &mut [f32]) {
    let n = x.len();
    let mut sum = _mm256_setzero_ps();
    for i in (0..n).step_by(8) {
        sum = _mm256_add_ps(sum, load_lanes(x, i));
    }
    let mean = hsum(sum) / n as f32;
    let m = _mm256_set1_ps(mean);
    let mut squares = _mm256_setzero_ps();
    for i in (0..n).step_by(8) {
        let mut d = _mm256_sub_ps(load_lanes(x, i), m);
        if i + 8 > n {
            let keep = _mm256_cmp_ps::<_CMP_LT_OQ>(
                _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0),
                _mm256_set1_ps((n - i) as f32),
            );
            d = _mm256_and_ps(d, keep);
        }
        squares = _mm256_fmadd_ps(d, d, squares);
    }
    let inv = _mm256_set1_ps(1.0 / (hsum(squares) / n as f32 + LN_EPS).sqrt());
    for i in (0..n).step_by(8) {
        let y = _mm256_mul_ps(_mm256_sub_ps(load_lanes(x, i), m), inv);
        store_lanes(
            out,
            i,
            _mm256_fmadd_ps(y, load_lanes(weight, i), load_lanes(bias, i)),
        );
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn erf8(x: __m256) -> __m256 {
    let sign = _mm256_and_ps(x, _mm256_set1_ps(-0.0));
    let a = _mm256_andnot_ps(_mm256_set1_ps(-0.0), x);
    let u = _mm256_fmadd_ps(_mm256_set1_ps(0.327_591_1), a, _mm256_set1_ps(1.0));
    // `1 / u` from the 12-bit estimate and a Newton step, `r (2 - u r)`, within
    // 2e-7 and off the divider.
    let r = _mm256_rcp_ps(u);
    let t = _mm256_mul_ps(r, _mm256_fnmadd_ps(u, r, _mm256_set1_ps(2.0)));
    let mut p = _mm256_set1_ps(1.061_405_4);
    for c in [-1.453_152_1, 1.421_413_7, -0.284_496_74, 0.254_829_6] {
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(c));
    }
    p = _mm256_mul_ps(p, t);
    let e = exp8_nonpositive(_mm256_mul_ps(_mm256_sub_ps(_mm256_setzero_ps(), a), a));
    let y = _mm256_fnmadd_ps(p, e, _mm256_set1_ps(1.0));
    _mm256_or_ps(y, sign)
}

/// `x · Φ(x)` in place, the exact GELU.
#[target_feature(enable = "avx2,fma")]
pub fn gelu(x: &mut [f32]) {
    map_lanes(x, |v| {
        let phi = _mm256_fmadd_ps(
            erf8(_mm256_mul_ps(
                v,
                _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2),
            )),
            _mm256_set1_ps(0.5),
            _mm256_set1_ps(0.5),
        );
        _mm256_mul_ps(v, phi)
    });
}

/// `exp(x)` for `x <= 0`, 8 lanes: the remainder's degree-5 Taylor polynomial
/// times a power of two set in the exponent bits, within 3e-6 relative, and
/// clamped at -87 where the power would leave the normal range.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn exp8_nonpositive(x: __m256) -> __m256 {
    let x = _mm256_max_ps(_mm256_set1_ps(-87.0), x);
    let r = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
    ));
    let f = _mm256_fnmadd_ps(r, _mm256_set1_ps(std::f32::consts::LN_2), x);
    let mut p = _mm256_set1_ps(1.0 / 120.0);
    for c in [1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(c));
    }
    let power = _mm256_slli_epi32::<23>(_mm256_cvtps_epi32(r));
    _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), power))
}

/// `exp(x)` for `x <= 0`, 8 lanes, within 8e-5 relative: the minimax cubic of
/// `2^f` on `[-0.5, 0.5]`. For the scan's decays and the softmax over the
/// window, whose int8 operands err far more. Clamped at -86.6, before the
/// power leaves the normal range.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn exp8_cubic(x: __m256) -> __m256 {
    let x = _mm256_max_ps(_mm256_set1_ps(-86.6), x);
    let log2_e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    // At 1.5 · 2²³ the sum rounds to an integer, held in its low bits.
    let magic = _mm256_set1_ps(12_582_912.0);
    let shifted = _mm256_fmadd_ps(x, log2_e, magic);
    let f = _mm256_fmsub_ps(x, log2_e, _mm256_sub_ps(shifted, magic));
    let mut p = _mm256_set1_ps(0.055_171_775);
    for c in [0.242_611_37, 0.693_260_97, 0.999_928_03] {
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(c));
    }
    let power = _mm256_slli_epi32::<23>(_mm256_castps_si256(shifted));
    _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), power))
}

/// `x / (1 + exp(-x))`, 8 lanes.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn silu8(x: __m256) -> __m256 {
    _mm256_mul_ps(x, ops::sigmoid8(x))
}

/// `log(1 + exp(x))`, 8 lanes, as `max(x, 0) + log(1 + y)` with `y =
/// exp(-|x|)` in `(0, 1]`, where `log(1 + y)` is `y` times a degree-8
/// polynomial fit on that range, within 3e-7 relative; `x` itself above 20 as
/// PyTorch takes it.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn softplus8(v: __m256) -> __m256 {
    let magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
    let y = exp8_nonpositive(_mm256_sub_ps(_mm256_setzero_ps(), magnitude));
    let mut p = _mm256_set1_ps(0.005_126_102_4);
    for c in [
        -0.029_074_065,
        0.077_516_09,
        -0.136_022_48,
        0.190_768_81,
        -0.248_353_99,
        0.333_181_2,
        -0.499_994_46,
        0.999_999_94,
    ] {
        p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(c));
    }
    let small = _mm256_fmadd_ps(p, y, _mm256_max_ps(_mm256_setzero_ps(), v));
    let big = _mm256_cmp_ps::<_CMP_GT_OQ>(v, _mm256_set1_ps(20.0));
    _mm256_blendv_ps(small, v, big)
}

/// `y += x`.
#[target_feature(enable = "avx2,fma")]
pub fn add(y: &mut [f32], x: &[f32]) {
    for i in (0..y.len()).step_by(8) {
        store_lanes(y, i, _mm256_add_ps(load_lanes(y, i), load_lanes(x, i)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn erf(x: f64) -> f64 {
        // Taylor series, converging fast for |x| < 3.
        let mut term = x;
        let mut sum = x;
        for n in 1..80 {
            term *= -x * x / f64::from(n);
            sum += term / f64::from(2 * n + 1);
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    }

    #[test]
    fn functions_match_f64() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let x: Vec<f32> = (0..801).map(|i| (i as f32 - 400.0) / 100.0).collect();
        let (mut g, mut s, mut p) = (x.clone(), x.clone(), x.clone());
        // SAFETY: the CPU has AVX2 and FMA.
        unsafe {
            gelu(&mut g);
            map_lanes(&mut s, |v| silu8(v));
            map_lanes(&mut p, |v| softplus8(v));
        }
        for (i, &v) in x.iter().enumerate() {
            let v64 = f64::from(v);
            let want_g = v64 * 0.5 * (1.0 + erf(v64 / 2f64.sqrt()));
            let want_s = v64 / (1.0 + (-v64).exp());
            let want_p = v64.exp().ln_1p();
            assert!((f64::from(g[i]) - want_g).abs() < 2e-6, "gelu({v})");
            assert!(
                (f64::from(s[i]) - want_s).abs() < 2e-5 * want_s.abs().max(1e-3),
                "silu({v})"
            );
            assert!(
                (f64::from(p[i]) - want_p).abs() < 2e-6 * want_p.max(1.0),
                "softplus({v})"
            );
        }
    }

    #[test]
    fn exp_cubic_matches_f64() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let mut x: Vec<f32> = (0..8656).map(|i| i as f32 * -0.01).collect();
        x.extend([-86.6, -87.0, -200.0, f32::NEG_INFINITY]);
        let mut y = x.clone();
        // SAFETY: the CPU has AVX2 and FMA.
        unsafe { map_lanes(&mut y, |v| exp8_cubic(v)) };
        for (&x, &y) in x.iter().zip(&y) {
            let want = f64::from(x.max(-86.6)).exp();
            assert!((f64::from(y) / want - 1.0).abs() < 8e-5, "exp({x}) = {y}");
        }
    }

    /// Guards: recovery: the stream restarts the network on a NaN it can see.
    #[test]
    fn nan_stays_nan() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let nan = [f32::NAN; 8];
        let (mut e, mut c, mut p) = (nan, nan, nan);
        // SAFETY: the CPU has AVX2 and FMA.
        unsafe {
            map_lanes(&mut e, |v| exp8_nonpositive(v));
            map_lanes(&mut c, |v| exp8_cubic(v));
            map_lanes(&mut p, |v| softplus8(v));
        }
        assert!(
            [e, c, p].iter().flatten().all(|v| v.is_nan()),
            "{e:?} {c:?} {p:?}"
        );
    }

    #[test]
    fn layer_norm_matches_f64() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        for n in [8, 21, 512] {
            let x: Vec<f32> = (0..n).map(|i| ((i * 37 % 23) as f32 - 9.0) * 0.3).collect();
            let w: Vec<f32> = (0..n).map(|i| 1.0 + i as f32 * 0.01).collect();
            let b: Vec<f32> = (0..n).map(|i| i as f32 * -0.02).collect();
            let mut out = vec![0.0; n];
            // SAFETY: the CPU has AVX2 and FMA.
            unsafe { layer_norm(&x, &w, &b, &mut out) };
            let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
            let var = x
                .iter()
                .map(|&v| (f64::from(v) - mean).powi(2))
                .sum::<f64>()
                / n as f64;
            for i in 0..n {
                let want = (f64::from(x[i]) - mean) / (var + 1e-5).sqrt() * f64::from(w[i])
                    + f64::from(b[i]);
                assert!((f64::from(out[i]) - want).abs() < 1e-5, "n {n} at {i}");
            }
        }
    }
}
