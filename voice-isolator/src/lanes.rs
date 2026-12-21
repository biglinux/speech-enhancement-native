//! Float math of the network, 8 lanes wide: layer norm, GELU, SiLU, softplus
//! and the reductions they need. `exp` is `ops::exp8`; `erf` is Abramowitz and
//! Stegun 7.1.26, within 1.5e-7, far below the int8 weights' error.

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
    let t = _mm256_div_ps(
        _mm256_set1_ps(1.0),
        _mm256_fmadd_ps(_mm256_set1_ps(0.327_591_1), a, _mm256_set1_ps(1.0)),
    );
    let mut p = _mm256_set1_ps(1.061_405_4);
    for c in [-1.453_152_1, 1.421_413_7, -0.284_496_74, 0.254_829_6] {
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(c));
    }
    p = _mm256_mul_ps(p, t);
    let e = ops::exp8(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(a, a)));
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

/// `x / (1 + exp(-x))`, 8 lanes.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn silu8(x: __m256) -> __m256 {
    _mm256_mul_ps(x, ops::sigmoid8(x))
}

/// `log(1 + exp(x))`, and `x` itself above 20 as PyTorch takes it, in place.
#[target_feature(enable = "avx2,fma")]
pub fn softplus(x: &mut [f32]) {
    map_lanes(x, |v| {
        let e = ops::exp8(v);
        let small = log1p8(e);
        let big = _mm256_cmp_ps::<_CMP_GT_OQ>(v, _mm256_set1_ps(20.0));
        _mm256_blendv_ps(small, v, big)
    });
}

/// `log(1 + y)` for `y >= 0`: `log(u) + (y - (u - 1)) / u` with `u = 1 + y`,
/// which corrects the rounding of `u`, and `log` from the exponent and a
/// degree-7 atanh series of the mantissa in `[√½, √2)`, within 3e-8.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn log1p8(y: __m256) -> __m256 {
    let one = _mm256_set1_ps(1.0);
    let u = _mm256_add_ps(one, y);
    let bits = _mm256_castps_si256(u);
    let mut exponent = _mm256_sub_epi32(_mm256_srli_epi32::<23>(bits), _mm256_set1_epi32(127));
    let mut mantissa = _mm256_castsi256_ps(_mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi32(0x007f_ffff)),
        _mm256_set1_epi32(0x3f80_0000),
    ));
    let high = _mm256_cmp_ps::<_CMP_GT_OQ>(mantissa, _mm256_set1_ps(std::f32::consts::SQRT_2));
    mantissa = _mm256_blendv_ps(mantissa, _mm256_mul_ps(mantissa, _mm256_set1_ps(0.5)), high);
    exponent = _mm256_sub_epi32(exponent, _mm256_castps_si256(high));
    // log m = 2 atanh((m - 1) / (m + 1)).
    let s = _mm256_div_ps(_mm256_sub_ps(mantissa, one), _mm256_add_ps(mantissa, one));
    let s2 = _mm256_mul_ps(s, s);
    let mut p = _mm256_set1_ps(2.0 / 7.0);
    for c in [2.0 / 5.0, 2.0 / 3.0, 2.0] {
        p = _mm256_fmadd_ps(p, s2, _mm256_set1_ps(c));
    }
    let log_m = _mm256_mul_ps(p, s);
    let log_u = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(exponent),
        _mm256_set1_ps(std::f32::consts::LN_2),
        log_m,
    );
    let correction = _mm256_div_ps(_mm256_sub_ps(y, _mm256_sub_ps(u, one)), u);
    _mm256_add_ps(log_u, correction)
}

/// `Σ a·b`.
#[target_feature(enable = "avx2,fma")]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for i in (0..a.len()).step_by(8) {
        acc = _mm256_fmadd_ps(load_lanes(a, i), load_lanes(b, i), acc);
    }
    hsum(acc)
}

/// `y += a · x`.
#[target_feature(enable = "avx2,fma")]
pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    let s = _mm256_set1_ps(a);
    for i in (0..y.len()).step_by(8) {
        store_lanes(y, i, _mm256_fmadd_ps(s, load_lanes(x, i), load_lanes(y, i)));
    }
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
            softplus(&mut p);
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
