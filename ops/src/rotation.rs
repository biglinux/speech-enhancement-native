//! A randomized Hadamard rotation of a layer's input space, `x ↦ H·D·x / √n`
//! with `H` the Walsh–Hadamard matrix and `D` fixed signs. It spreads a vector's
//! peaks over all its values, so 8-bit activations of it lose far less, and
//! rotating the weight rows the same way keeps every product:
//! `(H·D·w)·(H·D·x) = w·x`, `H·D` being orthogonal.
//!
//! The scalar and AVX2 paths run the same butterflies in the same order and
//! give the same bits.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// The longest vector [`rotate`] takes.
pub const MAX_LEN: usize = 4096;

/// The sign bit of each value's `D` entry, from a fixed hash of its index, the
/// same for every length. Part of the bundle format: a file's `.qr` rows are stored
/// turned by these signs, so another hash makes every installed model noise.
fn signs() -> &'static [u32; MAX_LEN] {
    static SIGNS: OnceLock<[u32; MAX_LEN]> = OnceLock::new();
    SIGNS.get_or_init(|| {
        std::array::from_fn(|i| {
            let mut z = (i as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (((z ^ (z >> 31)) & 1) as u32) << 31
        })
    })
}

/// `x ← H·D·x / √n` in place.
///
/// # Panics
/// If `x.len()` is not a power of two from 8 to [`MAX_LEN`].
pub fn rotate(x: &mut [f32]) {
    check(x.len());
    turn(x);
    let norm = 1.0 / (x.len() as f32).sqrt();
    for v in x.iter_mut() {
        *v *= norm;
    }
}

/// Undoes [`rotate`]: `x ← D·H·x / √n` in place.
///
/// # Panics
/// As [`rotate`] does.
pub fn unrotate(x: &mut [f32]) {
    check(x.len());
    let flip = |x: &mut [f32]| {
        for (v, sign) in x.iter_mut().zip(signs()) {
            *v = f32::from_bits(v.to_bits() ^ sign);
        }
    };
    // `rotate` applies `D` first: a second one cancels it.
    flip(x);
    rotate(x);
    flip(x);
}

/// Rotates each row of `w`, row-major with `cols` columns, as [`rotate`] does.
///
/// # Panics
/// If `cols` is not a length [`rotate`] takes or `w` is not whole rows.
pub fn rotate_rows(w: &mut [f32], cols: usize) {
    assert!(cols > 0 && w.len().is_multiple_of(cols));
    for row in w.chunks_exact_mut(cols) {
        rotate(row);
    }
}

/// `x` rotated as [`rotate`] does, through `turned`, then quantized into
/// `out[..x.len()]` as asymmetric uint8, `q = clamp(round(t / scale) + zero, 0,
/// peak)` over the rotated values `t` before their `1/√n`, rounding half to even;
/// returns `(scale / √n, zero)`, the scale of the rotated `x`. The scale is
/// [`crate::quantize_u8`]'s, constant and narrow ranges included, but a range that is
/// not finite gives a NaN one, so the product it scales is NaN too.
///
/// # Panics
/// If `x.len()` is not a length [`rotate`] takes, or `turned` or `out` is
/// shorter.
pub fn quantize_rotated(x: &[f32], turned: &mut [f32], out: &mut [u8], peak: u8) -> (f32, f32) {
    let n = x.len();
    check(n);
    assert!(
        turned.len() >= n && out.len() >= n,
        "quantize_rotated: buffers too short"
    );
    let (t, out) = (&mut turned[..n], &mut out[..n]);
    #[cfg(target_arch = "x86_64")]
    let (lo, hi) = if crate::simd_levels().fma {
        // SAFETY: `simd_levels` found AVX2 and FMA; `x` and `t` hold `n` values,
        // which passed `check`.
        unsafe { turn_avx2(x.as_ptr(), t.as_mut_ptr(), n) }
    } else {
        t.copy_from_slice(x);
        turn_scalar(t);
        crate::quad::range(t)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (lo, hi) = {
        t.copy_from_slice(x);
        turn_scalar(t);
        crate::quad::range(t)
    };
    if !(lo.is_finite() && hi.is_finite()) {
        out.fill(0);
        return (f32::NAN, 0.0);
    }
    let Some(scale) = crate::quad::uint8_scale(lo, hi, f32::from(peak)) else {
        out.fill(0);
        return (0.0, 0.0);
    };
    let zero = (-lo / scale).round();
    let inv = 1.0 / scale;
    #[cfg(target_arch = "x86_64")]
    if crate::simd_levels().avx2 {
        // SAFETY: `simd_levels` found AVX2; `out` holds `n` values, a multiple
        // of 8.
        unsafe { quantize_avx2(t, out, inv, zero, peak) };
        return (scale / (n as f32).sqrt(), zero);
    }
    quantize_scalar(t, out, inv, zero, peak);
    (scale / (n as f32).sqrt(), zero)
}

/// [`quantize_rotated`]'s quantizer without SIMD.
fn quantize_scalar(t: &[f32], out: &mut [u8], inv: f32, zero: f32, peak: u8) {
    for (o, &v) in out.iter_mut().zip(t) {
        *o = ((v * inv).round_ties_even() + zero).clamp(0.0, f32::from(peak)) as u8;
    }
}

/// Whether vectors of `n` values can be rotated: a power of two from 8 to
/// [`MAX_LEN`].
pub(crate) fn takes(n: usize) -> bool {
    (8..=MAX_LEN).contains(&n) && n.is_power_of_two()
}

fn check(n: usize) {
    assert!(takes(n), "rotate: {n} values");
}

/// `x ← H·D·x`, without the `1/√n`.
fn turn(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd_levels().fma {
        let p = x.as_mut_ptr();
        // SAFETY: `simd_levels` found AVX2 and FMA; every caller checked the
        // length.
        unsafe { turn_avx2(p, p, x.len()) };
        return;
    }
    turn_scalar(x);
}

/// [`turn`] without SIMD: the butterflies of each step, the step `h` adding
/// and subtracting the values `h` apart.
fn turn_scalar(x: &mut [f32]) {
    let n = x.len();
    for (v, &s) in x.iter_mut().zip(signs()) {
        *v = f32::from_bits(v.to_bits() ^ s);
    }
    let mut h = 1;
    while h < n {
        for block in x.chunks_exact_mut(2 * h) {
            let (a, b) = block.split_at_mut(h);
            for (a, b) in a.iter_mut().zip(b) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        h *= 2;
    }
}

/// [`turn`]'s steps from the `n` values at `src` into those at `dst`, which may
/// be the same: the first three within each run of eight values, the rest two
/// at a time where two remain. Returns the result's `(min, max)`, NaN skipped,
/// taken in the last pass.
///
/// # Safety
/// The CPU must support AVX2 and FMA; `n` must be a power of two from 8 to
/// [`MAX_LEN`], and `src` and `dst` valid for `n` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn turn_avx2(src: *const f32, dst: *mut f32, n: usize) -> (f32, f32) {
    let p = dst;
    let signs = signs();
    let (mut lo, mut hi) = (
        _mm256_set1_ps(f32::INFINITY),
        _mm256_set1_ps(f32::NEG_INFINITY),
    );
    // `_mm256_min_ps` and `_mm256_max_ps` return their second operand on a NaN.
    let mut track = |v: __m256| {
        lo = _mm256_min_ps(v, lo);
        hi = _mm256_max_ps(v, hi);
    };
    // `a·1 + b` and `b·(-1) + a`: one rounding each, as the scalar sum and
    // difference.
    let pairs = _mm256_setr_ps(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    let quads = _mm256_setr_ps(1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0);
    let halves = _mm256_setr_ps(1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0);
    // SAFETY: every access is below `n`, the length of `x` and at most that
    // of `signs`.
    unsafe {
        for i in (0..n).step_by(8) {
            let s = _mm256_loadu_si256(signs.as_ptr().add(i).cast());
            let mut v = _mm256_xor_ps(_mm256_loadu_ps(src.add(i)), _mm256_castsi256_ps(s));
            v = _mm256_fmadd_ps(v, pairs, _mm256_permute_ps::<0b10_11_00_01>(v));
            v = _mm256_fmadd_ps(v, quads, _mm256_permute_ps::<0b01_00_11_10>(v));
            v = _mm256_fmadd_ps(v, halves, _mm256_permute2f128_ps::<1>(v, v));
            _mm256_storeu_ps(p.add(i), v);
            if n == 8 {
                track(v);
            }
        }
        let mut h = 8;
        while h < n {
            if 4 * h <= n {
                let last = 4 * h == n;
                // Steps `h` and `2h` in one pass over each four values `h` apart.
                for i in (0..n).step_by(4 * h) {
                    for j in (i..i + h).step_by(8) {
                        let a = _mm256_loadu_ps(p.add(j));
                        let b = _mm256_loadu_ps(p.add(j + h));
                        let c = _mm256_loadu_ps(p.add(j + 2 * h));
                        let d = _mm256_loadu_ps(p.add(j + 3 * h));
                        let (a, b) = (_mm256_add_ps(a, b), _mm256_sub_ps(a, b));
                        let (c, d) = (_mm256_add_ps(c, d), _mm256_sub_ps(c, d));
                        let out = [
                            _mm256_add_ps(a, c),
                            _mm256_add_ps(b, d),
                            _mm256_sub_ps(a, c),
                            _mm256_sub_ps(b, d),
                        ];
                        for (k, v) in out.into_iter().enumerate() {
                            _mm256_storeu_ps(p.add(j + k * h), v);
                            if last {
                                track(v);
                            }
                        }
                    }
                }
                h *= 4;
            } else {
                for i in (0..n).step_by(2 * h) {
                    for j in (i..i + h).step_by(8) {
                        let a = _mm256_loadu_ps(p.add(j));
                        let b = _mm256_loadu_ps(p.add(j + h));
                        let (a, b) = (_mm256_add_ps(a, b), _mm256_sub_ps(a, b));
                        _mm256_storeu_ps(p.add(j), a);
                        _mm256_storeu_ps(p.add(j + h), b);
                        // This step is the last: two steps more would fit.
                        track(a);
                        track(b);
                    }
                }
                h *= 2;
            }
        }
    }
    let fold = |v: __m256, op: fn(f32, f32) -> f32| {
        let mut lanes = [0f32; 8];
        // SAFETY: `lanes` holds 8 values.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), v) };
        lanes.into_iter().reduce(op).unwrap_or_default()
    };
    (fold(lo, f32::min), fold(hi, f32::max))
}

/// [`quantize_rotated`]'s quantizer: `cvtps` rounds half to even as the
/// scalar path does, and the signed then unsigned packs saturate to `0..=255`
/// before the minimum with `peak`, as its clamp does.
///
/// # Safety
/// The CPU must support AVX2; `t` and `out` must have one length, a multiple
/// of 8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_avx2(t: &[f32], out: &mut [u8], inv: f32, zero: f32, peak: u8) {
    let n = t.len();
    let (inv, zero) = (_mm256_set1_ps(inv), _mm256_set1_epi32(zero as i32));
    let peak = _mm256_set1_epi8(peak as i8);
    // SAFETY: every read and write is below `n`, the length of both.
    unsafe {
        let q = |i: usize| {
            _mm256_add_epi32(
                _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(t.as_ptr().add(i)), inv)),
                zero,
            )
        };
        // The packs work within 128-bit lanes: put the eight runs of four
        // bytes back in order.
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let mut i = 0;
        while i + 32 <= n {
            let low = _mm256_packs_epi32(q(i), q(i + 8));
            let high = _mm256_packs_epi32(q(i + 16), q(i + 24));
            let bytes = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(low, high), order);
            _mm256_storeu_si256(out.as_mut_ptr().add(i).cast(), _mm256_min_epu8(bytes, peak));
            i += 32;
        }
        while i < n {
            let v = q(i);
            let w = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            let b = _mm_min_epu8(_mm_packus_epi16(w, w), _mm256_castsi256_si128(peak));
            std::ptr::write_unaligned(out.as_mut_ptr().add(i).cast::<i64>(), _mm_cvtsi128_si64(b));
            i += 8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    /// Rotated rows against rotated inputs keep the product, within f32
    /// rounding, against the plain f64 sum.
    #[test]
    fn rotation_keeps_products() {
        for n in [8, 64, 512, 2048] {
            let (mut w, mut x) = (vector(n, 3), vector(n, 7));
            let want: f64 = w
                .iter()
                .zip(&x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            rotate(&mut w);
            rotate(&mut x);
            let got: f64 = w
                .iter()
                .zip(&x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            assert!(
                (got - want).abs() < 1e-4 * (n as f64).sqrt(),
                "{n}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn unrotate_undoes_rotate() {
        for n in [8, 512, 2048] {
            let x = vector(n, 5);
            let mut y = x.clone();
            rotate(&mut y);
            unrotate(&mut y);
            for (a, b) in x.iter().zip(&y) {
                assert!((a - b).abs() < 1e-5, "{n}: {a} vs {b}");
            }
        }
    }

    /// A unit vector comes out flat: every value ±1/√n.
    #[test]
    fn rotation_spreads_a_peak() {
        let mut x = vec![0.0; 256];
        x[37] = 1.0;
        rotate(&mut x);
        for v in x {
            assert!((v.abs() - 1.0 / 16.0).abs() < 1e-6, "{v}");
        }
    }

    /// The AVX2 rotation, range and quantizer give the scalar path's bytes and
    /// scale, on inputs of one sign and of both.
    #[test]
    fn quantized_avx2_matches_scalar() {
        if !crate::simd_levels().fma {
            return;
        }
        for (n, offset) in [(8, 0.0), (64, 3.0), (512, 0.0), (1024, -2.0), (2048, 0.0)] {
            let x: Vec<f32> = vector(n, n as u32 + 1)
                .iter()
                .map(|v| v * 4.0 + offset)
                .collect();
            let (mut turned, mut fast) = (vec![0.0; n], vec![0u8; n]);
            let mut t = x.clone();
            turn_scalar(&mut t);
            let (lo, hi) = crate::quad::range(&t);
            for peak in [255, 127] {
                let got = quantize_rotated(&x, &mut turned, &mut fast, peak);
                let scale = (hi - lo) / f32::from(peak);
                let zero = (-lo / scale).round();
                let mut slow = vec![0u8; n];
                quantize_scalar(&t, &mut slow, 1.0 / scale, zero, peak);
                assert_eq!(fast, slow, "{n} values up to {peak}");
                assert_eq!(got, (scale / (n as f32).sqrt(), zero), "{n}");
            }
        }
    }

    /// FNV-1a over the 4096 signs, as the installed bundles were written with.
    /// Guards: persisted format.
    #[test]
    fn signs_keep_the_bundle_format() {
        let hash = signs().iter().fold(0xcbf2_9ce4_8422_2325u64, |h, s| {
            (h ^ u64::from(s >> 31)).wrapping_mul(0x0100_0000_01b3)
        });
        assert_eq!(hash, 0x6fc0_4337_d5c1_b763);
    }

    /// One value repeated comes back from its bytes, as it is and turned; a range
    /// whose scale underflows counts as zero, denormals flushed or not.
    #[test]
    fn narrow_ranges_keep_their_value() {
        let back = |q: u8, (scale, zero): (f32, f32)| (f32::from(q) - zero) * scale;
        for value in [0.3f32, -0.3, 0.5, 2.0, 0.0, -0.0] {
            let (x, mut q) = ([value; 16], [9u8; 16]);
            let scale = crate::quantize_u8(&x, &mut q, 255);
            for q in q {
                assert!((back(q, scale) - value).abs() < 1e-6, "{value}: {q}");
            }
            // The values whose turn is `value` in every place.
            let mut turned = [value; 16];
            unrotate(&mut turned);
            let scale = quantize_rotated(&turned, &mut [0.0; 16], &mut q, 255);
            for q in q {
                assert!((back(q, scale) - value).abs() < 1e-5, "{value} turned");
            }
        }
        let tiny: Vec<f32> = vector(16, 3).iter().map(|v| v * 1e-37).collect();
        let check = || {
            let mut q = [9u8; 16];
            let scale = crate::quantize_u8(&tiny, &mut q, 255);
            assert_eq!((scale, q), ((0.0, 0.0), [0; 16]));
            let scale = quantize_rotated(&tiny, &mut [0.0; 16], &mut q, 255);
            assert_eq!((scale, q), ((0.0, 0.0), [0; 16]));
        };
        check();
        let _denormals = crate::DenormalGuard::new();
        check();
    }

    /// A NaN input gives a NaN scale, so the product it scales says so.
    #[test]
    fn nan_input_gives_nan_scale() {
        let mut x = vec![1.0; 64];
        x[5] = f32::NAN;
        let (mut turned, mut out) = (vec![0.0; 64], vec![0u8; 64]);
        assert!(quantize_rotated(&x, &mut turned, &mut out, 255).0.is_nan());
    }

    /// The AVX2 path gives the scalar path's bits.
    #[test]
    fn avx2_matches_scalar() {
        if !crate::simd_levels().fma {
            return;
        }
        for n in [8, 16, 32, 1024, 4096] {
            let x = vector(n, n as u32);
            let mut fast = x.clone();
            rotate(&mut fast);
            let mut slow = x;
            turn_scalar(&mut slow);
            let norm = 1.0 / (n as f32).sqrt();
            for v in &mut slow {
                *v *= norm;
            }
            let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&fast), bits(&slow), "{n}");
        }
    }
}
