//! Transposed f32 matrix-vector product `y = Aᵀ·x` (`A` row-major `[m][n]`) and
//! the grouped linear built on it. Every path sums each output column over
//! `i = 0..m` in order, starting from zero, so the SSE, AVX and scalar results are
//! bit-identical; AVX2 differs only by the single rounding of FMA, which
//! [`matvec_t`] applies in its 8-wide tiles and not in its scalar tail.

use crate::simd_tier;

/// `y[..n] = A[m][n]ᵀ · x[..m]`.
#[inline]
pub fn matvec_t(y: &mut [f32], a: &[f32], x: &[f32], m: usize, n: usize) {
    matvec_on(simd_tier(), y, a, x, m, n);
}

#[inline]
fn matvec_on(tier: u8, y: &mut [f32], a: &[f32], x: &[f32], m: usize, n: usize) {
    assert!(y.len() >= n && x.len() >= m);
    assert!(a.len() >= m.checked_mul(n).expect("matvec_t dimensions overflow"));
    #[cfg(target_arch = "x86_64")]
    {
        // Tests pass a tier the host supports, as `simd_tier` does.
        match tier {
            // SAFETY: tier 3 means AVX2+FMA; the asserts above give the lengths.
            3 => return unsafe { matvec_avx2(y, a, x, m, n) },
            // SAFETY: tier 2 means AVX; the asserts above give the lengths.
            2 => return unsafe { matvec_avx(y, a, x, m, n) },
            // SAFETY: tier 1 means SSE4.1; the asserts above give the lengths.
            1 => return unsafe { matvec_sse(y, a, x, m, n) },
            _ => {}
        }
    }
    let _ = tier;
    y[..n].fill(0.0);
    for i in 0..m {
        let row = &a[i * n..i * n + n];
        for j in 0..n {
            y[j] += x[i] * row[j];
        }
    }
}

/// `y[r][..n] += x[r·xs..][..m] · A[m][n]` for each of `rows` rows, `y`
/// row-major; rows of `x` may overlap, as a strided convolution's windows do. Each output sums over `i = 0..m` in
/// order onto its value; AVX2 fuses each step's multiply and add. Its tiles of 6
/// rows by 16 columns share each load of `A` among 6 rows and keep 12
/// accumulators, enough to cover the FMA latency.
pub fn matmul_t(y: &mut [f32], a: &[f32], x: &[f32], xs: usize, rows: usize, m: usize, n: usize) {
    matmul_on(simd_tier(), y, a, x, xs, rows, m, n);
}

#[allow(clippy::too_many_arguments)]
fn matmul_on(
    tier: u8,
    y: &mut [f32],
    a: &[f32],
    x: &[f32],
    xs: usize,
    rows: usize,
    m: usize,
    n: usize,
) {
    if rows == 0 {
        return;
    }
    const OVERFLOW: &str = "matmul_t dimensions overflow";
    let y_len = rows.checked_mul(n).expect(OVERFLOW);
    let last_row = (rows - 1).checked_mul(xs).expect(OVERFLOW);
    let x_len = last_row.checked_add(m).expect(OVERFLOW);
    let a_len = m.checked_mul(n).expect(OVERFLOW);
    assert!(y.len() >= y_len && x.len() >= x_len && a.len() >= a_len);
    #[cfg(target_arch = "x86_64")]
    if tier == 3 {
        // SAFETY: tier 3 means AVX2+FMA; the assert above gives the lengths.
        return unsafe { matmul_avx2(y, a, x, xs, rows, m, n) };
    }
    let _ = tier;
    for r in 0..rows {
        let (xr, yr) = (&x[r * xs..r * xs + m], &mut y[r * n..r * n + n]);
        for i in 0..m {
            let row = &a[i * n..i * n + n];
            for j in 0..n {
                yr[j] += xr[i] * row[j];
            }
        }
    }
}

/// # Safety
/// AVX2 and FMA, and the lengths [`matmul_on`] asserts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_avx2(
    y: &mut [f32],
    a: &[f32],
    x: &[f32],
    xs: usize,
    rows: usize,
    m: usize,
    n: usize,
) {
    let mut r = 0;
    while r < rows {
        // SAFETY: rows `r..r + R` are in bounds by the caller's lengths.
        unsafe {
            match rows - r {
                1 => tile::<1>(y, a, x, xs, r, m, n),
                2 => tile::<2>(y, a, x, xs, r, m, n),
                3 => tile::<3>(y, a, x, xs, r, m, n),
                4 => tile::<4>(y, a, x, xs, r, m, n),
                5 => tile::<5>(y, a, x, xs, r, m, n),
                _ => tile::<6>(y, a, x, xs, r, m, n),
            }
        }
        r += 6;
    }
}

/// Rows `r..r + R` of [`matmul_avx2`].
///
/// # Safety
/// As [`matmul_avx2`], with `r + R <= rows`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile<const R: usize>(
    y: &mut [f32],
    a: &[f32],
    x: &[f32],
    xs: usize,
    r: usize,
    m: usize,
    n: usize,
) {
    use std::arch::x86_64::*;
    let wide = n / 16 * 16;
    for j in (0..wide).step_by(16) {
        // SAFETY: every index stays below the asserted lengths: rows `r..r + R`,
        // columns `j..j + 16` of `y` and of each row of `A`.
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 2]; R];
            for (q, acc) in acc.iter_mut().enumerate() {
                let p = y.as_ptr().add((r + q) * n + j);
                *acc = [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8))];
            }
            for i in 0..m {
                let p = a.as_ptr().add(i * n + j);
                let (w0, w1) = (_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)));
                for (q, acc) in acc.iter_mut().enumerate() {
                    let v = _mm256_set1_ps(*x.get_unchecked((r + q) * xs + i));
                    acc[0] = _mm256_fmadd_ps(v, w0, acc[0]);
                    acc[1] = _mm256_fmadd_ps(v, w1, acc[1]);
                }
            }
            for (q, acc) in acc.iter().enumerate() {
                let p = y.as_mut_ptr().add((r + q) * n + j);
                _mm256_storeu_ps(p, acc[0]);
                _mm256_storeu_ps(p.add(8), acc[1]);
            }
        }
    }
    for q in 0..R {
        for j in wide..n {
            let mut s = y[(r + q) * n + j];
            for i in 0..m {
                s = x[(r + q) * xs + i].mul_add(a[i * n + j], s);
            }
            y[(r + q) * n + j] = s;
        }
    }
}

/// Grouped linear (einsum `g i -> g o`): per group, `y_g = W_gᵀ · x_g`, with `W_g`
/// laid out `[in_per_group][out_per_group]`.
pub fn grouped_linear(
    y: &mut [f32],
    x: &[f32],
    w: &[f32],
    groups: usize,
    in_pg: usize,
    out_pg: usize,
) {
    for g in 0..groups {
        let xg = &x[g * in_pg..g * in_pg + in_pg];
        let wg = &w[g * in_pg * out_pg..g * in_pg * out_pg + in_pg * out_pg];
        let yg = &mut y[g * out_pg..g * out_pg + out_pg];
        matvec_t(yg, wg, xg, in_pg, out_pg);
    }
}

/// 256-bit body: 64 outputs stay in eight registers across the whole reduction,
/// then 32- and 8-wide tiles and a scalar tail. `$fma` selects FMA or a multiply
/// and add.
#[cfg(target_arch = "x86_64")]
macro_rules! matvec_256 {
    ($y:expr, $a:expr, $x:expr, $m:expr, $n:expr, $fma:tt) => {{
        use std::arch::x86_64::*;
        let (y, a, x, m, n) = ($y, $a, $x, $m, $n);
        let (ap, xp, yp) = (a.as_ptr(), x.as_ptr(), y.as_mut_ptr());
        let mut j = 0usize;
        while j + 64 <= n {
            let z = _mm256_setzero_ps();
            let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7) =
                (z, z, z, z, z, z, z, z);
            for i in 0..m {
                let xi = _mm256_set1_ps(*xp.add(i));
                let row = ap.add(i * n + j);
                s0 = fma_sel!($fma, _mm256_loadu_ps(row), xi, s0);
                s1 = fma_sel!($fma, _mm256_loadu_ps(row.add(8)), xi, s1);
                s2 = fma_sel!($fma, _mm256_loadu_ps(row.add(16)), xi, s2);
                s3 = fma_sel!($fma, _mm256_loadu_ps(row.add(24)), xi, s3);
                s4 = fma_sel!($fma, _mm256_loadu_ps(row.add(32)), xi, s4);
                s5 = fma_sel!($fma, _mm256_loadu_ps(row.add(40)), xi, s5);
                s6 = fma_sel!($fma, _mm256_loadu_ps(row.add(48)), xi, s6);
                s7 = fma_sel!($fma, _mm256_loadu_ps(row.add(56)), xi, s7);
            }
            _mm256_storeu_ps(yp.add(j), s0);
            _mm256_storeu_ps(yp.add(j + 8), s1);
            _mm256_storeu_ps(yp.add(j + 16), s2);
            _mm256_storeu_ps(yp.add(j + 24), s3);
            _mm256_storeu_ps(yp.add(j + 32), s4);
            _mm256_storeu_ps(yp.add(j + 40), s5);
            _mm256_storeu_ps(yp.add(j + 48), s6);
            _mm256_storeu_ps(yp.add(j + 56), s7);
            j += 64;
        }
        while j + 32 <= n {
            let z = _mm256_setzero_ps();
            let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
            for i in 0..m {
                let xi = _mm256_set1_ps(*xp.add(i));
                let row = ap.add(i * n + j);
                s0 = fma_sel!($fma, _mm256_loadu_ps(row), xi, s0);
                s1 = fma_sel!($fma, _mm256_loadu_ps(row.add(8)), xi, s1);
                s2 = fma_sel!($fma, _mm256_loadu_ps(row.add(16)), xi, s2);
                s3 = fma_sel!($fma, _mm256_loadu_ps(row.add(24)), xi, s3);
            }
            _mm256_storeu_ps(yp.add(j), s0);
            _mm256_storeu_ps(yp.add(j + 8), s1);
            _mm256_storeu_ps(yp.add(j + 16), s2);
            _mm256_storeu_ps(yp.add(j + 24), s3);
            j += 32;
        }
        while j + 8 <= n {
            let mut s = _mm256_setzero_ps();
            for i in 0..m {
                let xi = _mm256_set1_ps(*xp.add(i));
                s = fma_sel!($fma, _mm256_loadu_ps(ap.add(i * n + j)), xi, s);
            }
            _mm256_storeu_ps(yp.add(j), s);
            j += 8;
        }
        while j < n {
            let mut s = 0.0f32;
            for i in 0..m {
                s += *xp.add(i) * *ap.add(i * n + j);
            }
            *yp.add(j) = s;
            j += 1;
        }
    }};
}

/// # Safety
/// The CPU must support AVX; `y` must hold `n` values, `x` `m` and `a` `m*n`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn matvec_avx(y: &mut [f32], a: &[f32], x: &[f32], m: usize, n: usize) {
    // SAFETY: row `i` reads `a[i*n + j..]` for `j < n` and `x[i]` for `i < m`, and
    // the stores write `y[..n]`, all inside the caller's lengths.
    unsafe { matvec_256!(y, a, x, m, n, false) }
}

/// # Safety
/// The CPU must support AVX2 and FMA; `y` must hold `n` values, `x` `m` and `a` `m*n`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_avx2(y: &mut [f32], a: &[f32], x: &[f32], m: usize, n: usize) {
    // SAFETY: row `i` reads `a[i*n + j..]` for `j < n` and `x[i]` for `i < m`, and
    // the stores write `y[..n]`, all inside the caller's lengths.
    unsafe { matvec_256!(y, a, x, m, n, true) }
}

/// 128-bit body of [`matvec_t`]: 32 outputs in eight registers, then 4-wide tiles.
///
/// # Safety
/// The CPU must support SSE4.1; `y` must hold `n` values, `x` `m` and `a` `m*n`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn matvec_sse(y: &mut [f32], a: &[f32], x: &[f32], m: usize, n: usize) {
    // SAFETY: row `i` reads `a[i*n + j..]` for `j < n` and `x[i]` for `i < m`, and
    // the stores write `y[..n]`, all inside the caller's lengths.
    unsafe {
        use std::arch::x86_64::*;
        let (ap, xp, yp) = (a.as_ptr(), x.as_ptr(), y.as_mut_ptr());
        let mut j = 0usize;
        while j + 32 <= n {
            let mut s = [_mm_setzero_ps(); 8];
            for i in 0..m {
                let xi = _mm_set1_ps(*xp.add(i));
                let row = ap.add(i * n + j);
                for (k, v) in s.iter_mut().enumerate() {
                    *v = _mm_add_ps(*v, _mm_mul_ps(_mm_loadu_ps(row.add(4 * k)), xi));
                }
            }
            for (k, v) in s.iter().enumerate() {
                _mm_storeu_ps(yp.add(j + 4 * k), *v);
            }
            j += 32;
        }
        while j + 4 <= n {
            let mut s = _mm_setzero_ps();
            for i in 0..m {
                let xi = _mm_set1_ps(*xp.add(i));
                s = _mm_add_ps(s, _mm_mul_ps(_mm_loadu_ps(ap.add(i * n + j)), xi));
            }
            _mm_storeu_ps(yp.add(j), s);
            j += 4;
        }
        while j < n {
            let mut s = 0.0f32;
            for i in 0..m {
                s += *xp.add(i) * *ap.add(i * n + j);
            }
            *yp.add(j) = s;
            j += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::Lcg;

    // Every row count of a tile, every column tail and overlapping input rows,
    // onto existing values.
    #[test]
    fn matmul_matches_reference_bits() {
        let mut values = Lcg(0x6d61_746d_756c);
        for rows in [1usize, 2, 3, 4, 5, 6, 7, 11, 13] {
            for (m, n) in [(1usize, 16usize), (7, 32), (64, 48), (130, 21), (33, 192)] {
                for xs in [m, m + 3, m.div_ceil(2)] {
                    let (a, x) = (values.vec(m * n), values.vec((rows - 1) * xs + m));
                    let start = values.vec(rows * n);
                    for tier in 0..=simd_tier() {
                        let mut y = start.clone();
                        matmul_on(tier, &mut y, &a, &x, xs, rows, m, n);
                        for r in 0..rows {
                            for j in 0..n {
                                let mut want = start[r * n + j];
                                for i in 0..m {
                                    let (p, q) = (x[r * xs + i], a[i * n + j]);
                                    want = if tier == 3 {
                                        p.mul_add(q, want)
                                    } else {
                                        want + p * q
                                    };
                                }
                                assert_eq!(
                                    y[r * n + j].to_bits(),
                                    want.to_bits(),
                                    "tier {tier} {rows}x{m}x{n} stride {xs}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // One case per product and sum of the length check.
    #[test]
    fn matmul_refuses_wrapping_dimensions() {
        let half = usize::MAX / 2 + 1;
        for (xs, rows, m, n) in [
            (0, 2, 1, half),
            (half, 3, 1, 1),
            (usize::MAX, 2, 2, 1),
            (0, 1, 2, half),
        ] {
            let call = move || matmul_t(&mut [0.0; 4], &[0.0; 4], &[0.0; 4], xs, rows, m, n);
            let panic = std::thread::spawn(call).join().unwrap_err();
            let message = panic.downcast_ref::<String>().map(String::as_str);
            assert_eq!(
                message.or_else(|| panic.downcast_ref::<&str>().copied()),
                Some("matmul_t dimensions overflow"),
                "stride {xs}, {rows}x{m}x{n}"
            );
        }
    }

    // Covers every tile boundary of both widths, and checks that nothing past `n`
    // is written.
    #[test]
    fn every_tier_matches_reference_bits() {
        let mut values = Lcg(0x6d61_7476_6563);
        for m in [0usize, 1, 3, 16, 64, 128, 256] {
            for n in [0usize, 1, 4, 7, 8, 15, 31, 32, 33, 63, 64, 65, 96, 130, 192] {
                let a = values.vec(m * n);
                let x = values.vec(m);
                let mut plain = vec![0.0f32; n];
                let mut fused = vec![0.0f32; n];
                for j in 0..n {
                    for i in 0..m {
                        plain[j] += x[i] * a[i * n + j];
                        fused[j] = a[i * n + j].mul_add(x[i], fused[j]);
                    }
                }
                for tier in 0..=simd_tier() {
                    let mut y = vec![7.0f32; n + 1];
                    matvec_on(tier, &mut y, &a, &x, m, n);
                    // Tier 3 fuses in its 8-wide tiles; its scalar tail does not.
                    let tiled = if tier == 3 { n / 8 * 8 } else { 0 };
                    let want = fused[..tiled].iter().chain(&plain[tiled..]);
                    let same = y[..n]
                        .iter()
                        .zip(want)
                        .all(|(g, w)| g.to_bits() == w.to_bits());
                    assert!(same, "tier {tier} m={m} n={n}");
                    assert_eq!(y[n], 7.0, "tier {tier} wrote past n");
                }
            }
        }
    }
}
