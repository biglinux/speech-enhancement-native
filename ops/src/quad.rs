//! Exact W8A8 products: int8 weights with one scale per row against asymmetric
//! uint8 activations with one scale and zero point per vector. AVX-VNNI's
//! `vpdpbusd` multiplies 4 uint8 × int8 pairs per 32-bit lane, so the matrices
//! are quad-packed, `[rows/8, cols/4, lane, quad member]`. AVX2's `vpmaddubsw`
//! adds such products in pairs in 16 bits, which hold them only for activations
//! of 7 bits.
//!
//! The scalar quantizer and product define the results; the SIMD paths give
//! their bits.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    /// Calls on this thread that took a SIMD path: the paths give the scalar bits,
    /// so no result shows which one ran.
    static SIMD_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Repacks a row-major `rows × cols` matrix, `rows` a multiple of 8 and `cols`
/// of 4.
///
/// # Panics
/// If `rows` or `cols` breaks the layout above or `w` is not `rows × cols` long.
pub fn pack_quads(w: &[i8], rows: usize, cols: usize) -> Vec<i8> {
    assert!(
        rows.is_multiple_of(8)
            && cols.is_multiple_of(4)
            && w.len() == crate::matrix_len(rows, cols)
    );
    let mut out = vec![0; w.len()];
    for r in 0..rows {
        for j in 0..cols {
            out[(r / 8) * (8 * cols) + (j / 4) * 32 + (r % 8) * 4 + j % 4] = w[r * cols + j];
        }
    }
    out
}

/// The greatest activation `vpmaddubsw` takes exactly: 2 · 127 · 128 < 2¹⁵.
const PEAK_7_BIT: u8 = 127;

/// The greatest uint8 activation this CPU multiplies fast by [`matmul_w8a8`]: 8
/// bits with AVX-VNNI, else 7.
pub fn fast_peak() -> u8 {
    if crate::simd_levels().avx_vnni {
        u8::MAX
    } else {
        PEAK_7_BIT
    }
}

/// The asymmetric uint8 scale of values from `lo` to `hi`, `(hi - lo) / peak`: the
/// size of the one value where all are equal, which a zero point of ±1 then gives back
/// exactly, and 1 for zeros. `None` for a range too narrow for a normal scale, whose
/// values all count as zero.
pub(crate) fn uint8_scale(lo: f32, hi: f32, peak: f32) -> Option<f32> {
    let scale = if hi > lo {
        (hi - lo) / peak
    } else if hi != 0.0 {
        hi.abs()
    } else {
        1.0
    };
    (!(scale.is_subnormal() || scale == 0.0)).then_some(scale)
}

/// Quantizes `x` into `out[..x.len()]` and returns `(scale, zero)`:
/// `q = clamp(round(x / scale) + zero, 0, peak)` with `scale = (max - min) / peak`
/// and `zero = round(-min / scale)`, rounding half away from zero. Where all values are
/// equal the scale is their size, 1 for zeros, and a range too narrow for a normal scale
/// gives zeros and `(0, 0)`. NaN is skipped, so a state it is in must be checked by
/// itself.
///
/// # Panics
/// If `out` is shorter than `x`.
pub fn quantize_u8(x: &[f32], out: &mut [u8], peak: u8) -> (f32, f32) {
    assert!(out.len() >= x.len(), "quantize_u8: output too short");
    let peak = f32::from(peak);
    #[cfg(target_arch = "x86_64")]
    if crate::simd_levels().avx2 {
        #[cfg(test)]
        SIMD_CALLS.set(SIMD_CALLS.get() + 1);
        // SAFETY: `simd_levels` found AVX2.
        let (lo, hi) = unsafe { range_avx2(x) };
        let Some(scale) = uint8_scale(lo, hi, peak) else {
            out[..x.len()].fill(0);
            return (0.0, 0.0);
        };
        let zero = (-lo / scale).round();
        if lo.is_finite() && hi.is_finite() && scale.is_normal() {
            // SAFETY: `simd_levels` found AVX2, and `out` holds `x.len()` values.
            unsafe { quantize_avx2(x, out, scale, zero, peak) };
            return (scale, zero);
        }
    }
    let lo = x.iter().fold(f32::INFINITY, |m, &v| m.min(v));
    let hi = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let Some(scale) = uint8_scale(lo, hi, peak) else {
        out[..x.len()].fill(0);
        return (0.0, 0.0);
    };
    let zero = (-lo / scale).round();
    for (o, &v) in out.iter_mut().zip(x) {
        *o = ((v / scale).round() + zero).clamp(0.0, peak) as u8;
    }
    (scale, zero)
}

/// `(min, max)` of `x`, NaN skipped, an empty `x` giving `(∞, -∞)`.
pub(crate) fn range(x: &[f32]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd_levels().avx2 {
        // SAFETY: `simd_levels` found AVX2.
        return unsafe { range_avx2(x) };
    }
    let lo = x.iter().fold(f32::INFINITY, |m, &v| m.min(v));
    let hi = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    (lo, hi)
}

/// `(min, max)` of `x`, as the scalar folds give them: both are order-independent,
/// and `_mm256_min_ps` and `_mm256_max_ps` return their second operand when either
/// is NaN, so a NaN is skipped as `f32::min` and `f32::max` skip it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn range_avx2(x: &[f32]) -> (f32, f32) {
    let (chunks, tail) = x.as_chunks::<8>();
    let mut lo = _mm256_set1_ps(f32::INFINITY);
    let mut hi = _mm256_set1_ps(f32::NEG_INFINITY);
    for c in chunks {
        // SAFETY: `c` holds 8 values.
        let v = unsafe { _mm256_loadu_ps(c.as_ptr()) };
        lo = _mm256_min_ps(v, lo);
        hi = _mm256_max_ps(v, hi);
    }
    let (mut l, mut h) = ([0f32; 8], [0f32; 8]);
    // SAFETY: both arrays hold 8 values.
    unsafe {
        _mm256_storeu_ps(l.as_mut_ptr(), lo);
        _mm256_storeu_ps(h.as_mut_ptr(), hi);
    }
    let lo = l.iter().chain(tail).fold(f32::INFINITY, |m, &v| m.min(v));
    let hi = h
        .iter()
        .chain(tail)
        .fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    (lo, hi)
}

/// # Safety
/// The CPU must support AVX2, and `out` must be at least as long as `x`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_avx2(x: &[f32], out: &mut [u8], scale: f32, zero: f32, peak: f32) {
    let s = _mm256_set1_ps(scale);
    let z = _mm256_set1_ps(zero);
    let half = _mm256_set1_ps(0.5);
    let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let sign = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
    let one = _mm256_set1_ps(1.0);
    let (lo, hi) = (_mm256_setzero_ps(), _mm256_set1_ps(peak));
    let mut i = 0;
    while i + 8 <= x.len() {
        // SAFETY: `i + 8 <= x.len() <= out.len()`.
        unsafe {
            let v = _mm256_div_ps(_mm256_loadu_ps(x.as_ptr().add(i)), s);
            // `f32::round`: truncate, then step away from zero on a fraction of a half.
            let t = _mm256_round_ps::<0x0B>(v);
            let ge = _mm256_cmp_ps::<_CMP_GE_OQ>(_mm256_and_ps(_mm256_sub_ps(v, t), abs), half);
            let bump = _mm256_and_ps(_mm256_or_ps(one, _mm256_and_ps(v, sign)), ge);
            let q = _mm256_min_ps(
                _mm256_max_ps(_mm256_add_ps(_mm256_add_ps(t, bump), z), lo),
                hi,
            );
            let q = _mm256_cvtps_epi32(q);
            // Each value is in 0..=255, so both packs are exact.
            let w = _mm_packus_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
            let b = _mm_packus_epi16(w, w);
            std::ptr::write_unaligned(out.as_mut_ptr().add(i).cast::<i64>(), _mm_cvtsi128_si64(b));
        }
        i += 8;
    }
    for (o, &v) in out[i..x.len()].iter_mut().zip(&x[i..]) {
        *o = ((v / scale).round() + zero).clamp(0.0, peak) as u8;
    }
}

/// `y[n·ys + r] = ((Σj w[r,j] · q[n·qs + j]) − zero[n] · sums[r]) · s[r] · sx[n]`
/// over a quad-packed `rows × cols` matrix whose row sums are `sums`: `rows` a
/// multiple of 8, `cols` of 4 and at most 4096, so the integer sums are exact. The
/// zero-point term is taken in f64, exact for any zero point [`quantize_u8`] returns,
/// and the difference rounded once. No value of `q` is above `peak`; without AVX-VNNI,
/// a `peak` above 127 is slow.
///
/// # Panics
/// If the dimensions break the bounds above or a slice is shorter than they need.
pub fn matmul_w8a8(
    y: &mut [f32],
    ys: usize,
    w: &[i8],
    sums: &[i32],
    s: &[f32],
    q: &[u8],
    qs: usize,
    sx: &[f32],
    zero: &[f32],
    rows: usize,
    cols: usize,
    peak: u8,
) {
    let n = sx.len();
    assert!(
        rows > 0 && rows.is_multiple_of(8) && cols > 0 && cols.is_multiple_of(4) && cols <= 4096
    );
    assert!(ys >= rows && qs >= cols && zero.len() == n);
    assert!(sums.len() >= rows && s.len() >= rows && w.len() >= crate::matrix_len(rows, cols));
    if n == 0 {
        return;
    }
    assert!(y.len() >= crate::batch_span(n, ys, rows) && q.len() >= crate::batch_span(n, qs, cols));
    #[cfg(target_arch = "x86_64")]
    if crate::simd_levels().avx_vnni {
        #[cfg(test)]
        SIMD_CALLS.set(SIMD_CALLS.get() + 1);
        // SAFETY: `simd_levels` found AVX2 and AVX-VNNI; the asserts above give the
        // shapes.
        unsafe { vnni_many(y, ys, w, sums, s, q, qs, sx, zero, rows, cols) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd_levels().avx2 && peak <= PEAK_7_BIT {
        #[cfg(test)]
        SIMD_CALLS.set(SIMD_CALLS.get() + 1);
        // SAFETY: `simd_levels` found AVX2; the asserts above give the shapes.
        unsafe { avx2_many(y, ys, w, sums, s, q, qs, sx, zero, rows, cols) };
        return;
    }
    for v in 0..n {
        for r in 0..rows {
            let mut acc = 0i32;
            for j in 0..cols {
                let off = (r / 8) * (8 * cols) + (j / 4) * 32 + (r % 8) * 4 + j % 4;
                acc += i32::from(w[off]) * i32::from(q[v * qs + j]);
            }
            y[v * ys + r] = finish(acc, zero[v], sums[r], s[r], sx[v]);
        }
    }
}

fn finish(acc: i32, zero: f32, sum: i32, s: f32, sx: f32) -> f32 {
    ((f64::from(acc) - f64::from(zero) * f64::from(sum)) as f32 * s) * sx
}

/// `vpdpbusd` through `asm!`, as `packed::dpwssd`.
#[cfg(target_arch = "x86_64")]
macro_rules! dpbusd {
    ($acc:expr, $x:expr, $w:expr) => {{
        let mut acc: __m256i = $acc;
        std::arch::asm!(
            "{{vex}} vpdpbusd {acc}, {x}, {w}",
            acc = inout(ymm_reg) acc,
            x = in(ymm_reg) $x,
            w = in(ymm_reg) $w,
            options(pure, nomem, nostack, preserves_flags),
        );
        acc
    }};
}

/// `y, ys, w, sums, s, q, qs, sx, zero, r0, v0, cols` of one tile.
#[cfg(target_arch = "x86_64")]
type TileArgs<'a> = (
    &'a mut [f32],
    usize,
    &'a [i8],
    &'a [i32],
    &'a [f32],
    &'a [u8],
    usize,
    &'a [f32],
    &'a [f32],
    usize,
    usize,
    usize,
);

/// Scales the sums of a tile into `y`, as [`finish`] does for one.
///
/// # Safety
/// The CPU must support AVX2. The tile's rows and vectors must lie inside the
/// shapes [`matmul_w8a8`] asserts.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn finish_tile<const RB: usize, const NV: usize>(acc: &[[__m256i; NV]; RB], a: TileArgs) {
    let (y, ys, _, sums, s, _, _, sx, zero, r0, v0, _) = a;
    // SAFETY: rows `r0..r0 + 8·RB` of `sums` and `s`, and of vectors
    // `v0..v0 + NV` of `y`, are inside the lengths `matmul_w8a8` asserts.
    unsafe {
        for v in 0..NV {
            let z = _mm256_set1_pd(f64::from(zero[v0 + v]));
            let xs = _mm256_set1_ps(sx[v0 + v]);
            for b in 0..RB {
                let r = r0 + 8 * b;
                let sum = _mm256_loadu_si256(sums.as_ptr().add(r).cast());
                let exact = |a: __m128i, s: __m128i| {
                    _mm256_cvtpd_ps(_mm256_sub_pd(
                        _mm256_cvtepi32_pd(a),
                        _mm256_mul_pd(z, _mm256_cvtepi32_pd(s)),
                    ))
                };
                let lo = exact(
                    _mm256_castsi256_si128(acc[b][v]),
                    _mm256_castsi256_si128(sum),
                );
                let hi = exact(
                    _mm256_extracti128_si256::<1>(acc[b][v]),
                    _mm256_extracti128_si256::<1>(sum),
                );
                let t = _mm256_set_m128(hi, lo);
                let ws = _mm256_loadu_ps(s.as_ptr().add(r));
                _mm256_storeu_ps(
                    y.as_mut_ptr().add((v0 + v) * ys + r),
                    _mm256_mul_ps(_mm256_mul_ps(t, ws), xs),
                );
            }
        }
    }
}

/// Rows `r0..r0 + 8·RB` of vectors `v0..v0 + NV`.
///
/// # Safety
/// The CPU must support AVX2 and AVX-VNNI. The tile's rows and vectors must lie
/// inside the shapes [`matmul_w8a8`] asserts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn vnni_tile<const RB: usize, const NV: usize>(a: TileArgs) {
    let (_, _, w, _, _, q, qs, _, _, r0, v0, cols) = a;
    // SAFETY: the tile reads `8·RB` packed rows from `w[r0*cols..]`, quads below
    // `cols` of vectors `v0..v0 + NV` of `q`, inside the lengths `matmul_w8a8`
    // asserts, as are the rows `finish_tile` writes.
    unsafe {
        let mut acc = [[_mm256_setzero_si256(); NV]; RB];
        let wp = w.as_ptr().add(r0 * cols);
        let qp = q.as_ptr().add(v0 * qs);
        for j in (0..cols).step_by(4) {
            let mut wv = [_mm256_setzero_si256(); RB];
            for b in 0..RB {
                wv[b] = _mm256_loadu_si256(wp.add(b * 8 * cols + j * 8).cast());
            }
            for v in 0..NV {
                let x =
                    _mm256_set1_epi32(std::ptr::read_unaligned(qp.add(v * qs + j).cast::<i32>()));
                for b in 0..RB {
                    acc[b][v] = dpbusd!(acc[b][v], x, wv[b]);
                }
            }
        }
        finish_tile(&acc, a);
    }
}

/// As [`vnni_tile`], each sum of 4 products taken in two steps, exact for
/// activations up to [`PEAK_7_BIT`].
///
/// # Safety
/// The CPU must support AVX2. The tile's rows and vectors must lie inside the
/// shapes [`matmul_w8a8`] asserts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_tile<const RB: usize, const NV: usize>(a: TileArgs) {
    let (_, _, w, _, _, q, qs, _, _, r0, v0, cols) = a;
    // SAFETY: the tile reads `8·RB` packed rows from `w[r0*cols..]`, quads below
    // `cols` of vectors `v0..v0 + NV` of `q`, inside the lengths `matmul_w8a8`
    // asserts, as are the rows `finish_tile` writes.
    unsafe {
        let mut acc = [[_mm256_setzero_si256(); NV]; RB];
        let wp = w.as_ptr().add(r0 * cols);
        let qp = q.as_ptr().add(v0 * qs);
        for j in (0..cols).step_by(4) {
            let mut wv = [_mm256_setzero_si256(); RB];
            for b in 0..RB {
                wv[b] = _mm256_loadu_si256(wp.add(b * 8 * cols + j * 8).cast());
            }
            for v in 0..NV {
                let x =
                    _mm256_set1_epi32(std::ptr::read_unaligned(qp.add(v * qs + j).cast::<i32>()));
                for b in 0..RB {
                    let pairs = _mm256_maddubs_epi16(x, wv[b]);
                    let quads = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
                    acc[b][v] = _mm256_add_epi32(acc[b][v], quads);
                }
            }
        }
        finish_tile(&acc, a);
    }
}

/// Walks [`matmul_w8a8`] in tiles of 16 rows by 6 vectors, as `packed::matmul`
/// does for AVX-VNNI.
///
/// # Safety
/// The CPU must support AVX2 and AVX-VNNI; the shapes must pass
/// [`matmul_w8a8`]'s asserts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn vnni_many(
    y: &mut [f32],
    ys: usize,
    w: &[i8],
    sums: &[i32],
    s: &[f32],
    q: &[u8],
    qs: usize,
    sx: &[f32],
    zero: &[f32],
    rows: usize,
    cols: usize,
) {
    let n = sx.len();
    let mut r0 = 0;
    while r0 < rows {
        let rb = if rows - r0 >= 16 { 2 } else { 1 };
        let mut v0 = 0;
        while v0 < n {
            let nv = if n - v0 >= 6 { 6 } else { (n - v0).min(4) };
            let args = (&mut *y, ys, w, sums, s, q, qs, sx, zero, r0, v0, cols);
            // SAFETY: every tile lies inside `rows` and `sx.len()` vectors.
            unsafe {
                match (rb, nv) {
                    (2, 6) => vnni_tile::<2, 6>(args),
                    (2, 4) => vnni_tile::<2, 4>(args),
                    (2, 3) => vnni_tile::<2, 3>(args),
                    (2, 2) => vnni_tile::<2, 2>(args),
                    (2, _) => vnni_tile::<2, 1>(args),
                    (_, 6) => vnni_tile::<1, 6>(args),
                    (_, 4) => vnni_tile::<1, 4>(args),
                    (_, 3) => vnni_tile::<1, 3>(args),
                    (_, 2) => vnni_tile::<1, 2>(args),
                    _ => vnni_tile::<1, 1>(args),
                }
            }
            v0 += nv;
        }
        r0 += 8 * rb;
    }
}

/// Walks [`matmul_w8a8`] in tiles of 16 rows by 4 vectors.
///
/// # Safety
/// The CPU must support AVX2; the shapes must pass [`matmul_w8a8`]'s asserts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_many(
    y: &mut [f32],
    ys: usize,
    w: &[i8],
    sums: &[i32],
    s: &[f32],
    q: &[u8],
    qs: usize,
    sx: &[f32],
    zero: &[f32],
    rows: usize,
    cols: usize,
) {
    let n = sx.len();
    let mut r0 = 0;
    while r0 < rows {
        let rb = if rows - r0 >= 16 { 2 } else { 1 };
        let mut v0 = 0;
        while v0 < n {
            let nv = (n - v0).min(4);
            let args = (&mut *y, ys, w, sums, s, q, qs, sx, zero, r0, v0, cols);
            // SAFETY: every tile lies inside `rows` and `sx.len()` vectors.
            unsafe {
                match (rb, nv) {
                    (2, 4) => avx2_tile::<2, 4>(args),
                    (2, 3) => avx2_tile::<2, 3>(args),
                    (2, 2) => avx2_tile::<2, 2>(args),
                    (2, _) => avx2_tile::<2, 1>(args),
                    (_, 4) => avx2_tile::<1, 4>(args),
                    (_, 3) => avx2_tile::<1, 3>(args),
                    (_, 2) => avx2_tile::<1, 2>(args),
                    _ => avx2_tile::<1, 1>(args),
                }
            }
            v0 += nv;
        }
        r0 += 8 * rb;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(mut seed: u32) -> impl FnMut() -> u32 {
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        }
    }

    // Under a diagnostic cap both entry points stay scalar; without one, each takes
    // the path the CPU has.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn caps_keep_paths_scalar() {
        let capped = cfg!(any(feature = "force-sse41", feature = "force-avx1"));
        let avx2 = !capped && is_x86_feature_detected!("avx2");
        let vnni = avx2 && is_x86_feature_detected!("avxvnni");
        quantize_u8(&[0.0, 1.0], &mut [0; 2], 255);
        assert_eq!(SIMD_CALLS.get(), usize::from(avx2), "quantize_u8");
        for (peak, fast) in [(255, vnni), (127, avx2)] {
            SIMD_CALLS.set(0);
            let (mut y, w, q) = ([0.0; 8], [1; 32], [1; 4]);
            matmul_w8a8(
                &mut y,
                8,
                &w,
                &[4; 8],
                &[1.0; 8],
                &q,
                4,
                &[1.0],
                &[0.0],
                8,
                4,
                peak,
            );
            assert_eq!(SIMD_CALLS.get(), usize::from(fast), "up to {peak}");
        }
    }

    // The SIMD quantizer gives the formula's bits. `0..=255` makes the scale 1,
    // so the halves are exact ties.
    #[test]
    fn quantizer_matches_formula() {
        let mut next = rng(0x2545_f491);
        let ties: Vec<f32> = [0.0, 255.0, 2.5, 3.5, 100.5, 254.5, 0.5, 1.5, 7.25]
            .into_iter()
            .chain((0..20).map(|i| i as f32 + 0.5))
            .collect();
        let mut cases = vec![ties, vec![4.0; 9], vec![-2.0, 1e-3]];
        let mut nan: Vec<f32> = (0..24).map(|i| i as f32 - 9.0).collect();
        // The minimum and the NaN share a SIMD lane, the NaN after it.
        (nan[1], nan[9]) = (-100.0, f32::NAN);
        cases.push(nan);
        for len in [1, 7, 8, 9, 128, 257] {
            for shift in [0.0, 3.0, -40.0] {
                cases.push(
                    (0..len)
                        .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0 + shift)
                        .collect(),
                );
            }
        }
        for (x, peak) in cases.iter().flat_map(|x| [(x, 255), (x, 127)]) {
            let mut got = vec![0u8; x.len()];
            let (scale, zero) = quantize_u8(x, &mut got, peak);
            let peak = f32::from(peak);
            let lo = x.iter().fold(f32::INFINITY, |m, &v| m.min(v));
            let hi = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            let want_scale = if hi > lo {
                (hi - lo) / peak
            } else {
                hi.abs() // the constant vector's, 4
            };
            assert_eq!((scale, zero), (want_scale, (-lo / want_scale).round()));
            let want: Vec<u8> = x
                .iter()
                .map(|&v| ((v / scale).round() + zero).clamp(0.0, peak) as u8)
                .collect();
            assert_eq!(got, want, "up to {peak}: {x:?}");
        }
    }

    // Every vector of a batch gives the scalar product's bits. The first row and
    // vector hold the extreme weights and activations, whose pairs `vpmaddubsw`
    // must not saturate.
    #[test]
    fn product_matches_scalar() {
        let mut next = rng(0x7f4a_7c15);
        for (rows, cols, n) in [
            (8, 4, 1),
            (16, 8, 3),
            (24, 128, 5),
            (1024, 256, 4),
            (64, 512, 13),
        ] {
            let (ys, qs) = (rows + 8, cols + 4);
            let mut w: Vec<i8> = (0..rows * cols).map(|_| next() as i8).collect();
            w[..cols].fill(i8::MIN);
            let sums: Vec<i32> = (0..rows)
                .map(|r| {
                    w[r * cols..(r + 1) * cols]
                        .iter()
                        .map(|&v| i32::from(v))
                        .sum()
                })
                .collect();
            let packed = pack_quads(&w, rows, cols);
            let s: Vec<f32> = (0..rows).map(|i| 0.001 * (i % 9 + 1) as f32).collect();
            let sx: Vec<f32> = (0..n).map(|v| 0.004 + 0.001 * v as f32).collect();
            let zero: Vec<f32> = (0..n)
                .map(|v| [0.0, 17.0, 255.0, -3.0, 1e6][v % 5])
                .collect();
            for peak in [255, PEAK_7_BIT] {
                let mut q: Vec<u8> = (0..n * qs).map(|_| next() as u8 & peak).collect();
                q[..cols].fill(peak);
                let mut want = vec![0.0; n * ys];
                for v in 0..n {
                    for r in 0..rows {
                        let acc: i32 = (0..cols)
                            .map(|j| i32::from(w[r * cols + j]) * i32::from(q[v * qs + j]))
                            .sum();
                        want[v * ys + r] = finish(acc, zero[v], sums[r], s[r], sx[v]);
                    }
                }
                let bits = |y: &[f32]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                let mut got = vec![0.0; n * ys];
                matmul_w8a8(
                    &mut got, ys, &packed, &sums, &s, &q, qs, &sx, &zero, rows, cols, peak,
                );
                assert_eq!(bits(&got), bits(&want), "{rows}x{cols}x{n} up to {peak}");
                // A CPU with AVX-VNNI never takes this path by itself.
                #[cfg(target_arch = "x86_64")]
                if peak == PEAK_7_BIT && is_x86_feature_detected!("avx2") {
                    got.fill(0.0);
                    // SAFETY: the CPU has AVX2; the product above took these shapes.
                    unsafe {
                        avx2_many(
                            &mut got, ys, &packed, &sums, &s, &q, qs, &sx, &zero, rows, cols,
                        );
                    }
                    assert_eq!(bits(&got), bits(&want), "{rows}x{cols}x{n} on AVX2");
                }
            }
        }
    }
}
