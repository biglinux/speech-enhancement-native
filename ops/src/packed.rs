//! Exact W8A16 GEMV over pair-packed int8 matrices, laid out
//! `[rows/8, cols/2, lane, pair member]` (see `pack_format::pack_matrix`). AVX2
//! keeps 64 output accumulators per tile, SSE 32. The integer sums are exact, so
//! every tier gives the scalar product's bits.
#[cfg(target_arch = "x86_64")]
use crate::simd_levels;

/// `y[r] = (Σj w[r,j] · q[j]) · s[r] · sx` over a pair-packed `rows × cols`
/// matrix: `rows` a multiple of 8, `cols` even and at most 1024.
///
/// # Panics
/// If the dimensions break the bounds above or a slice is shorter than they need.
pub fn matvec(y: &mut [f32], w: &[i8], s: &[f32], q: &[i16], sx: f32, rows: usize, cols: usize) {
    assert!(
        rows > 0 && rows.is_multiple_of(8) && cols > 0 && cols.is_multiple_of(2) && cols <= 1024
    );
    assert!(
        y.len() >= rows
            && s.len() >= rows
            && q.len() >= cols
            && w.len() >= crate::matrix_len(rows, cols)
    );
    #[cfg(target_arch = "x86_64")]
    if fits_i32(&q[..cols]) {
        let levels = simd_levels();
        if levels.avx2 {
            // SAFETY: `simd_levels` found AVX2; the asserts above give the shapes.
            unsafe { avx2_one(y, w, s, q, sx, rows, cols) };
            return;
        }
        if levels.sse41 {
            if levels.avx {
                // SAFETY: `simd_levels` found SSE4.1 and AVX; the asserts above give the
                // shapes.
                unsafe { vex_one(y, w, s, q, sx, rows, cols) };
            } else {
                // SAFETY: `simd_levels` found SSE4.1; the asserts above give the shapes.
                unsafe { sse_one(y, w, s, q, sx, rows, cols) };
            }
            return;
        }
    }
    scalar(y, w, s, q, sx, rows, cols);
}

/// `y[n·ys + r] = (Σj w[r,j] · q[n·qs + j]) · s[r] · sx[n]` for each of the
/// `sx.len()` vectors, over a pair-packed `rows × cols` matrix: `rows` a multiple
/// of 8, `cols` even and at most 1024. Every tier gives the scalar product's bits.
/// The AVX2 and AVX-VNNI tiles share each weight load among 4 or 6 vectors and
/// each activation load among 16 rows; SSE4.1 and AVX share weights among 4 vectors.
///
/// # Panics
/// If the dimensions break the bounds above or a slice is shorter than they need.
pub fn matmul(
    y: &mut [f32],
    ys: usize,
    w: &[i8],
    s: &[f32],
    q: &[i16],
    qs: usize,
    sx: &[f32],
    rows: usize,
    cols: usize,
) {
    let n = sx.len();
    assert!(
        rows > 0 && rows.is_multiple_of(8) && cols > 0 && cols.is_multiple_of(2) && cols <= 1024
    );
    assert!(
        ys >= rows && qs >= cols && s.len() >= rows && w.len() >= crate::matrix_len(rows, cols)
    );
    if n == 0 {
        return;
    }
    if n == 1 {
        // Its tile keeps 64 accumulators where a batch's keep 16, and one vector
        // shares no weight load.
        matvec(y, w, s, q, sx[0], rows, cols);
        return;
    }
    assert!(y.len() >= crate::batch_span(n, ys, rows) && q.len() >= crate::batch_span(n, qs, cols));
    #[cfg(target_arch = "x86_64")]
    let one_by_one = {
        let levels = simd_levels();
        if !(0..n).all(|v| fits_i32(&q[v * qs..v * qs + cols])) {
            0..n
        } else if levels.avx_vnni {
            // SAFETY: `simd_levels` found AVX2 and AVX-VNNI; the asserts above give the
            // shapes.
            unsafe { vnni_many(y, ys, w, s, q, qs, sx, rows, cols) };
            return;
        } else if levels.avx2 {
            // SAFETY: `simd_levels` found AVX2; the asserts above give the shapes.
            unsafe { avx2_many(y, ys, w, s, q, qs, sx, rows, cols) };
            return;
        } else if levels.sse41 {
            if levels.avx {
                // SAFETY: `simd_levels` found SSE4.1 and AVX; the asserts above give the
                // shapes.
                unsafe { vex_fours(y, ys, w, s, q, qs, sx, rows, cols) };
            } else {
                // SAFETY: `simd_levels` found SSE4.1; the asserts above give the shapes.
                unsafe { sse_fours(y, ys, w, s, q, qs, sx, rows, cols) };
            }
            n - n % 4..n
        } else {
            0..n
        }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let one_by_one = 0..n;
    for v in one_by_one {
        matvec(
            &mut y[v * ys..v * ys + rows],
            w,
            s,
            &q[v * qs..v * qs + cols],
            sx[v],
            rows,
            cols,
        );
    }
}

/// Whether the SIMD kernels, which accumulate in i32, sum `q` exactly with any
/// weights: always up to 511 columns, beyond that for small enough activations, as
/// the quantizer's ±16383 are at 1024.
#[cfg(target_arch = "x86_64")]
fn fits_i32(q: &[i16]) -> bool {
    q.len() <= 511
        || q.iter().fold(0u64, |a, &x| a + u64::from(x.unsigned_abs())) <= i32::MAX as u64 / 128
}

fn scalar(y: &mut [f32], w: &[i8], s: &[f32], q: &[i16], sx: f32, rows: usize, cols: usize) {
    for r in 0..rows {
        // At most 1024 · 128 · 32768 = 2^32 in magnitude.
        let mut sum = 0i64;
        for j in 0..cols {
            let off = (r / 8) * (8 * cols) + (j / 2) * 16 + (r % 8) * 2 + j % 2;
            sum += i64::from(w[off]) * i64::from(q[j]);
        }
        y[r] = (sum as f32 * s[r]) * sx;
    }
}
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// # Safety
/// The CPU must support AVX2. `rows` must be a multiple of 8 and `cols` of 2,
/// `out` and `sw` must hold `rows` values, `q` `cols` and `w` `rows*cols`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_one(
    out: &mut [f32],
    w: &[i8],
    sw: &[f32],
    q: &[i16],
    sx: f32,
    rows: usize,
    cols: usize,
) {
    // SAFETY: row tile `r` reads `w[r*cols..]` for `cols*8` bytes per 8 rows, `q`
    // in pairs below `cols`, and `sw[r..]`/`out[r..]` for its rows, all below
    // `rows`, inside the caller's lengths.
    unsafe {
        let mut r = 0usize;
        while r + 64 <= rows {
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut a4 = _mm256_setzero_si256();
            let mut a5 = _mm256_setzero_si256();
            let mut a6 = _mm256_setzero_si256();
            let mut a7 = _mm256_setzero_si256();
            for j in (0..cols).step_by(2) {
                let xx =
                    _mm256_set1_epi32(std::ptr::read_unaligned(q.as_ptr().add(j).cast::<i32>()));
                let w0 =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(w.as_ptr().add(r * cols + j * 8).cast()));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(w0, xx));
                let w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    w.as_ptr().add((r + 8) * cols + j * 8).cast(),
                ));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(w1, xx));
                let w2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    w.as_ptr().add((r + 16) * cols + j * 8).cast(),
                ));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(w2, xx));
                let w3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    w.as_ptr().add((r + 24) * cols + j * 8).cast(),
                ));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(w3, xx));
                let w4 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    w.as_ptr().add((r + 32) * cols + j * 8).cast(),
                ));
                a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(w4, xx));
                let w5 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    w.as_ptr().add((r + 40) * cols + j * 8).cast(),
                ));
                a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(w5, xx));
                let w6 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    w.as_ptr().add((r + 48) * cols + j * 8).cast(),
                ));
                a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(w6, xx));
                let w7 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    w.as_ptr().add((r + 56) * cols + j * 8).cast(),
                ));
                a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(w7, xx));
            }
            let xs = _mm256_set1_ps(sx);
            _mm256_storeu_ps(
                out.as_mut_ptr().add(r),
                _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(a0), _mm256_loadu_ps(sw.as_ptr().add(r))),
                    xs,
                ),
            );
            _mm256_storeu_ps(
                out.as_mut_ptr().add(r + 8),
                _mm256_mul_ps(
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(a1),
                        _mm256_loadu_ps(sw.as_ptr().add(r + 8)),
                    ),
                    xs,
                ),
            );
            _mm256_storeu_ps(
                out.as_mut_ptr().add(r + 16),
                _mm256_mul_ps(
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(a2),
                        _mm256_loadu_ps(sw.as_ptr().add(r + 16)),
                    ),
                    xs,
                ),
            );
            _mm256_storeu_ps(
                out.as_mut_ptr().add(r + 24),
                _mm256_mul_ps(
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(a3),
                        _mm256_loadu_ps(sw.as_ptr().add(r + 24)),
                    ),
                    xs,
                ),
            );
            _mm256_storeu_ps(
                out.as_mut_ptr().add(r + 32),
                _mm256_mul_ps(
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(a4),
                        _mm256_loadu_ps(sw.as_ptr().add(r + 32)),
                    ),
                    xs,
                ),
            );
            _mm256_storeu_ps(
                out.as_mut_ptr().add(r + 40),
                _mm256_mul_ps(
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(a5),
                        _mm256_loadu_ps(sw.as_ptr().add(r + 40)),
                    ),
                    xs,
                ),
            );
            _mm256_storeu_ps(
                out.as_mut_ptr().add(r + 48),
                _mm256_mul_ps(
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(a6),
                        _mm256_loadu_ps(sw.as_ptr().add(r + 48)),
                    ),
                    xs,
                ),
            );
            _mm256_storeu_ps(
                out.as_mut_ptr().add(r + 56),
                _mm256_mul_ps(
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(a7),
                        _mm256_loadu_ps(sw.as_ptr().add(r + 56)),
                    ),
                    xs,
                ),
            );
            r += 64;
        }
        if r < rows {
            avx2_tail(
                &mut out[r..],
                &w[r * cols..],
                &sw[r..],
                q,
                sx,
                rows - r,
                cols,
            );
        }
    }
}

/// # Safety
/// The CPU must support AVX2. `rows` must be a multiple of 8 and `cols` of 2,
/// `y` and `s` must hold `rows` values, `q` `cols` and `w` `rows*cols`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_tail(
    y: &mut [f32],
    w: &[i8],
    s: &[f32],
    q: &[i16],
    sx: f32,
    rows: usize,
    cols: usize,
) {
    // SAFETY: row tile `r` reads `w[r*cols..]` for `cols*8` bytes per 8 rows, `q`
    // in pairs below `cols`, and `s[r..]`/`y[r..]` for its rows, all below
    // `rows`, inside the caller's lengths.
    unsafe {
        for r in (0..rows).step_by(8) {
            let mut a = _mm256_setzero_si256();
            for j in (0..cols).step_by(2) {
                let x =
                    _mm256_set1_epi32(std::ptr::read_unaligned(q.as_ptr().add(j).cast::<i32>()));
                let ww =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(w.as_ptr().add(r * cols + j * 8).cast()));
                a = _mm256_add_epi32(a, _mm256_madd_epi16(ww, x));
            }
            _mm256_storeu_ps(
                y.as_mut_ptr().add(r),
                _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(a), _mm256_loadu_ps(s.as_ptr().add(r))),
                    _mm256_set1_ps(sx),
                ),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! one_body {
    ($out:ident,$w:ident,$sw:ident,$q:ident,$sx:ident,$rows:ident,$cols:ident) => {{
        let (out, w, sw, q, sx, rows, cols) = ($out, $w, $sw, $q, $sx, $rows, $cols);
        let mut r = 0usize;
        while r + 32 <= rows {
            let mut a0 = _mm_setzero_si128();
            let mut a1 = _mm_setzero_si128();
            let mut a2 = _mm_setzero_si128();
            let mut a3 = _mm_setzero_si128();
            let mut a4 = _mm_setzero_si128();
            let mut a5 = _mm_setzero_si128();
            let mut a6 = _mm_setzero_si128();
            let mut a7 = _mm_setzero_si128();
            let mut j = 0usize;
            while j < cols {
                // One broadcast serves all 32 outputs.
                let x = _mm_set1_epi32(std::ptr::read_unaligned(q.as_ptr().add(j).cast::<i32>()));
                a0 = _mm_add_epi32(
                    a0,
                    _mm_madd_epi16(
                        _mm_cvtepi8_epi16(_mm_loadl_epi64(
                            w.as_ptr().add((r + 0) * cols + j * 8 + 0).cast(),
                        )),
                        x,
                    ),
                );
                a1 = _mm_add_epi32(
                    a1,
                    _mm_madd_epi16(
                        _mm_cvtepi8_epi16(_mm_loadl_epi64(
                            w.as_ptr().add((r + 0) * cols + j * 8 + 8).cast(),
                        )),
                        x,
                    ),
                );
                a2 = _mm_add_epi32(
                    a2,
                    _mm_madd_epi16(
                        _mm_cvtepi8_epi16(_mm_loadl_epi64(
                            w.as_ptr().add((r + 8) * cols + j * 8 + 0).cast(),
                        )),
                        x,
                    ),
                );
                a3 = _mm_add_epi32(
                    a3,
                    _mm_madd_epi16(
                        _mm_cvtepi8_epi16(_mm_loadl_epi64(
                            w.as_ptr().add((r + 8) * cols + j * 8 + 8).cast(),
                        )),
                        x,
                    ),
                );
                a4 = _mm_add_epi32(
                    a4,
                    _mm_madd_epi16(
                        _mm_cvtepi8_epi16(_mm_loadl_epi64(
                            w.as_ptr().add((r + 16) * cols + j * 8 + 0).cast(),
                        )),
                        x,
                    ),
                );
                a5 = _mm_add_epi32(
                    a5,
                    _mm_madd_epi16(
                        _mm_cvtepi8_epi16(_mm_loadl_epi64(
                            w.as_ptr().add((r + 16) * cols + j * 8 + 8).cast(),
                        )),
                        x,
                    ),
                );
                a6 = _mm_add_epi32(
                    a6,
                    _mm_madd_epi16(
                        _mm_cvtepi8_epi16(_mm_loadl_epi64(
                            w.as_ptr().add((r + 24) * cols + j * 8 + 0).cast(),
                        )),
                        x,
                    ),
                );
                a7 = _mm_add_epi32(
                    a7,
                    _mm_madd_epi16(
                        _mm_cvtepi8_epi16(_mm_loadl_epi64(
                            w.as_ptr().add((r + 24) * cols + j * 8 + 8).cast(),
                        )),
                        x,
                    ),
                );
                j += 2;
            }
            let xs = _mm_set1_ps(sx);
            _mm_storeu_ps(
                out.as_mut_ptr().add(r + 0),
                _mm_mul_ps(
                    _mm_mul_ps(_mm_cvtepi32_ps(a0), _mm_loadu_ps(sw.as_ptr().add(r + 0))),
                    xs,
                ),
            );
            _mm_storeu_ps(
                out.as_mut_ptr().add(r + 4),
                _mm_mul_ps(
                    _mm_mul_ps(_mm_cvtepi32_ps(a1), _mm_loadu_ps(sw.as_ptr().add(r + 4))),
                    xs,
                ),
            );
            _mm_storeu_ps(
                out.as_mut_ptr().add(r + 8),
                _mm_mul_ps(
                    _mm_mul_ps(_mm_cvtepi32_ps(a2), _mm_loadu_ps(sw.as_ptr().add(r + 8))),
                    xs,
                ),
            );
            _mm_storeu_ps(
                out.as_mut_ptr().add(r + 12),
                _mm_mul_ps(
                    _mm_mul_ps(_mm_cvtepi32_ps(a3), _mm_loadu_ps(sw.as_ptr().add(r + 12))),
                    xs,
                ),
            );
            _mm_storeu_ps(
                out.as_mut_ptr().add(r + 16),
                _mm_mul_ps(
                    _mm_mul_ps(_mm_cvtepi32_ps(a4), _mm_loadu_ps(sw.as_ptr().add(r + 16))),
                    xs,
                ),
            );
            _mm_storeu_ps(
                out.as_mut_ptr().add(r + 20),
                _mm_mul_ps(
                    _mm_mul_ps(_mm_cvtepi32_ps(a5), _mm_loadu_ps(sw.as_ptr().add(r + 20))),
                    xs,
                ),
            );
            _mm_storeu_ps(
                out.as_mut_ptr().add(r + 24),
                _mm_mul_ps(
                    _mm_mul_ps(_mm_cvtepi32_ps(a6), _mm_loadu_ps(sw.as_ptr().add(r + 24))),
                    xs,
                ),
            );
            _mm_storeu_ps(
                out.as_mut_ptr().add(r + 28),
                _mm_mul_ps(
                    _mm_mul_ps(_mm_cvtepi32_ps(a7), _mm_loadu_ps(sw.as_ptr().add(r + 28))),
                    xs,
                ),
            );
            r += 32;
        }
        // Rows past the last 32-row tile; the shipped 768- and 1536-row matrices have none.
        while r < rows {
            let mut a = _mm_setzero_si128();
            let mut b = _mm_setzero_si128();
            let mut j = 0usize;
            while j < cols {
                let x = _mm_set1_epi32(std::ptr::read_unaligned(q.as_ptr().add(j).cast::<i32>()));
                let wp = w.as_ptr().add(r * cols + j * 8);
                a = _mm_add_epi32(
                    a,
                    _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(wp.cast())), x),
                );
                b = _mm_add_epi32(
                    b,
                    _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(wp.add(8).cast())), x),
                );
                j += 2;
            }
            let xs = _mm_set1_ps(sx);
            _mm_storeu_ps(
                out.as_mut_ptr().add(r),
                _mm_mul_ps(
                    _mm_mul_ps(_mm_cvtepi32_ps(a), _mm_loadu_ps(sw.as_ptr().add(r))),
                    xs,
                ),
            );
            _mm_storeu_ps(
                out.as_mut_ptr().add(r + 4),
                _mm_mul_ps(
                    _mm_mul_ps(_mm_cvtepi32_ps(b), _mm_loadu_ps(sw.as_ptr().add(r + 4))),
                    xs,
                ),
            );
            r += 8;
        }
    }};
}

/// # Safety
/// The CPU must support SSE4.1. `rows` must be a multiple of 8 and `cols` of 2,
/// `out` and `sw` must hold `rows` values, `q` `cols` and `w` `rows*cols`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse_one(
    out: &mut [f32],
    w: &[i8],
    sw: &[f32],
    q: &[i16],
    sx: f32,
    rows: usize,
    cols: usize,
) {
    // SAFETY: row tile `r` reads `w[r*cols..]` for `cols*8` bytes per 8 rows, `q`
    // in pairs below `cols`, and `sw[r..]`/`out[r..]` for its rows, all below
    // `rows`, inside the caller's lengths.
    unsafe {
        one_body!(out, w, sw, q, sx, rows, cols);
    }
}

/// [`sse_one`] compiled with AVX enabled, so it uses VEX encodings: on AVX CPUs,
/// legacy SSE instructions between the 256-bit kernels of the same hop pay a
/// state-transition penalty.
///
/// # Safety
/// The CPU must support AVX and SSE4.1. `rows` must be a multiple of 8 and `cols` of 2,
/// `out` and `sw` must hold `rows` values, `q` `cols` and `w` `rows*cols`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,sse4.1")]
unsafe fn vex_one(
    out: &mut [f32],
    w: &[i8],
    sw: &[f32],
    q: &[i16],
    sx: f32,
    rows: usize,
    cols: usize,
) {
    // SAFETY: row tile `r` reads `w[r*cols..]` for `cols*8` bytes per 8 rows, `q`
    // in pairs below `cols`, and `sw[r..]`/`out[r..]` for its rows, all below
    // `rows`, inside the caller's lengths.
    unsafe {
        one_body!(out, w, sw, q, sx, rows, cols);
    }
}

/// The whole fours of vectors of [`matmul`], 8 rows at a time: 8 accumulators, two
/// halves of the weights and an activation pair fit SSE's 16 registers.
#[cfg(target_arch = "x86_64")]
macro_rules! fours_body {
    ($y:ident, $ys:ident, $w:ident, $s:ident, $q:ident, $qs:ident, $sx:ident, $rows:ident, $cols:ident) => {{
        for v0 in (0..$sx.len() / 4 * 4).step_by(4) {
            let qp = $q.as_ptr().add(v0 * $qs);
            for r in (0..$rows).step_by(8) {
                let wp = $w.as_ptr().add(r * $cols);
                let mut low = [_mm_setzero_si128(); 4];
                let mut high = [_mm_setzero_si128(); 4];
                for j in (0..$cols).step_by(2) {
                    let wl = _mm_cvtepi8_epi16(_mm_loadl_epi64(wp.add(j * 8).cast()));
                    let wh = _mm_cvtepi8_epi16(_mm_loadl_epi64(wp.add(j * 8 + 8).cast()));
                    for v in 0..4 {
                        let x = qp.add(v * $qs + j).cast::<i32>();
                        let x = _mm_set1_epi32(std::ptr::read_unaligned(x));
                        low[v] = _mm_add_epi32(low[v], _mm_madd_epi16(wl, x));
                        high[v] = _mm_add_epi32(high[v], _mm_madd_epi16(wh, x));
                    }
                }
                let sl = _mm_loadu_ps($s.as_ptr().add(r));
                let sh = _mm_loadu_ps($s.as_ptr().add(r + 4));
                for v in 0..4 {
                    let xs = _mm_set1_ps($sx[v0 + v]);
                    let yp = $y.as_mut_ptr().add((v0 + v) * $ys + r);
                    let yl = _mm_mul_ps(_mm_mul_ps(_mm_cvtepi32_ps(low[v]), sl), xs);
                    let yh = _mm_mul_ps(_mm_mul_ps(_mm_cvtepi32_ps(high[v]), sh), xs);
                    _mm_storeu_ps(yp, yl);
                    _mm_storeu_ps(yp.add(4), yh);
                }
            }
        }
    }};
}

/// # Safety
/// The CPU must support SSE4.1; the shapes must pass [`matmul`]'s asserts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse_fours(
    y: &mut [f32],
    ys: usize,
    w: &[i8],
    s: &[f32],
    q: &[i16],
    qs: usize,
    sx: &[f32],
    rows: usize,
    cols: usize,
) {
    // SAFETY: row tile `r` reads its `8 * cols` packed bytes and pairs below `cols` of
    // vectors below `sx.len()`, and writes its rows of those vectors, inside the
    // lengths `matmul` asserts.
    unsafe { fours_body!(y, ys, w, s, q, qs, sx, rows, cols) }
}

/// [`sse_fours`] in VEX encodings, as [`vex_one`] is [`sse_one`].
///
/// # Safety
/// The CPU must support AVX and SSE4.1; the shapes must pass [`matmul`]'s asserts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,sse4.1")]
unsafe fn vex_fours(
    y: &mut [f32],
    ys: usize,
    w: &[i8],
    s: &[f32],
    q: &[i16],
    qs: usize,
    sx: &[f32],
    rows: usize,
    cols: usize,
) {
    // SAFETY: as in `sse_fours`.
    unsafe { fours_body!(y, ys, w, s, q, qs, sx, rows, cols) }
}

#[cfg(target_arch = "x86_64")]
macro_rules! madd_add {
    ($acc:expr, $w:expr, $x:expr) => {
        _mm256_add_epi32($acc, _mm256_madd_epi16($w, $x))
    };
}

/// `vpdpwssd` through `asm!`: LLVM splits the intrinsic back into `vpmaddwd` and
/// `vpaddd` when it tunes for baseline x86-64, which puts the multiply and the add
/// on the same three ports again.
#[cfg(target_arch = "x86_64")]
macro_rules! dpwssd {
    ($acc:expr, $w:expr, $x:expr) => {{
        let mut acc: __m256i = $acc;
        std::arch::asm!(
            "{{vex}} vpdpwssd {acc}, {w}, {x}",
            acc = inout(ymm_reg) acc,
            w = in(ymm_reg) $w,
            x = in(ymm_reg) $x,
            options(pure, nomem, nostack, preserves_flags),
        );
        acc
    }};
}

/// Rows `r0..r0 + 8·RB` of vectors `v0..v0 + NV` of [`matmul`]. `$dot` adds the
/// pair products of its last two operands to the first, wrapping as both
/// instructions do; the sums stay within `i32`, so they are exact.
#[cfg(target_arch = "x86_64")]
macro_rules! tile_body {
    ($dot:ident, $rb:ident, $nv:ident, $y:ident, $ys:ident, $w:ident, $s:ident, $q:ident, $qs:ident, $sx:ident, $r0:ident, $v0:ident, $cols:ident) => {{
        let mut acc = [[_mm256_setzero_si256(); $nv]; $rb];
        let wp = $w.as_ptr().add($r0 * $cols);
        let qp = $q.as_ptr().add($v0 * $qs);
        for j in (0..$cols).step_by(2) {
            let mut wv = [_mm256_setzero_si256(); $rb];
            for b in 0..$rb {
                wv[b] = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp.add(b * 8 * $cols + j * 8).cast()));
            }
            for v in 0..$nv {
                let x =
                    _mm256_set1_epi32(std::ptr::read_unaligned(qp.add(v * $qs + j).cast::<i32>()));
                for b in 0..$rb {
                    acc[b][v] = $dot!(acc[b][v], wv[b], x);
                }
            }
        }
        for v in 0..$nv {
            let xs = _mm256_set1_ps($sx[$v0 + v]);
            for b in 0..$rb {
                let r = $r0 + 8 * b;
                let ws = _mm256_loadu_ps($s.as_ptr().add(r));
                _mm256_storeu_ps(
                    $y.as_mut_ptr().add(($v0 + v) * $ys + r),
                    _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc[b][v]), ws), xs),
                );
            }
        }
    }};
}

/// Walks [`matmul`] in tiles of 16 rows by `$wide` vectors, with smaller tiles at
/// the edges. AVX2 takes 4 vectors, limited by its multiply and add ports.
/// AVX-VNNI takes 6: its fused multiply-add has a 5-cycle latency, so it needs 12
/// accumulators to fill two ports. A 24 × 4 tile has 12 too, but with its three
/// weight registers LLVM spills one of them.
#[cfg(target_arch = "x86_64")]
macro_rules! many_body {
    ($tile:ident, $wide:literal, $y:ident, $ys:ident, $w:ident, $s:ident, $q:ident, $qs:ident, $sx:ident, $rows:ident, $cols:ident) => {{
        let n = $sx.len();
        let mut r0 = 0;
        while r0 < $rows {
            let rb = if $rows - r0 >= 16 { 2 } else { 1 };
            let mut v0 = 0;
            while v0 < n {
                let nv = if n - v0 >= $wide {
                    $wide
                } else {
                    (n - v0).min(4)
                };
                let args = (&mut *$y, $ys, $w, $s, $q, $qs, $sx, r0, v0, $cols);
                match (rb, nv) {
                    (2, 6) => $tile::<2, 6>(args),
                    (2, 4) => $tile::<2, 4>(args),
                    (2, 3) => $tile::<2, 3>(args),
                    (2, 2) => $tile::<2, 2>(args),
                    (2, _) => $tile::<2, 1>(args),
                    (_, 6) => $tile::<1, 6>(args),
                    (_, 4) => $tile::<1, 4>(args),
                    (_, 3) => $tile::<1, 3>(args),
                    (_, 2) => $tile::<1, 2>(args),
                    _ => $tile::<1, 1>(args),
                }
                v0 += nv;
            }
            r0 += 8 * rb;
        }
    }};
}

/// `y, ys, w, s, q, qs, sx, r0, v0, cols` of one tile.
#[cfg(target_arch = "x86_64")]
type TileArgs<'a> = (
    &'a mut [f32],
    usize,
    &'a [i8],
    &'a [f32],
    &'a [i16],
    usize,
    &'a [f32],
    usize,
    usize,
    usize,
);

/// # Safety
/// The CPU must support AVX2. The tile's rows and vectors must lie inside the
/// shapes [`matmul`] asserts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_tile<const RB: usize, const NV: usize>(a: TileArgs) {
    let (y, ys, w, s, q, qs, sx, r0, v0, cols) = a;
    // SAFETY: the tile reads `8·RB` packed rows from `w[r0*cols..]`, pairs below
    // `cols` of vectors `v0..v0 + NV` of `q`, and writes those rows of the same
    // vectors of `y`, inside the lengths `matmul` asserts.
    unsafe { tile_body!(madd_add, RB, NV, y, ys, w, s, q, qs, sx, r0, v0, cols) }
}

/// # Safety
/// The CPU must support AVX2 and AVX-VNNI. The tile's rows and vectors must lie
/// inside the shapes [`matmul`] asserts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn vnni_tile<const RB: usize, const NV: usize>(a: TileArgs) {
    let (y, ys, w, s, q, qs, sx, r0, v0, cols) = a;
    // SAFETY: as in `avx2_tile`.
    unsafe { tile_body!(dpwssd, RB, NV, y, ys, w, s, q, qs, sx, r0, v0, cols) }
}

/// # Safety
/// The CPU must support AVX2; the shapes must pass [`matmul`]'s asserts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_many(
    y: &mut [f32],
    ys: usize,
    w: &[i8],
    s: &[f32],
    q: &[i16],
    qs: usize,
    sx: &[f32],
    rows: usize,
    cols: usize,
) {
    // SAFETY: every tile lies inside `rows` and `sx.len()` vectors.
    unsafe { many_body!(avx2_tile, 4, y, ys, w, s, q, qs, sx, rows, cols) }
}

/// # Safety
/// The CPU must support AVX2 and AVX-VNNI; the shapes must pass [`matmul`]'s
/// asserts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn vnni_many(
    y: &mut [f32],
    ys: usize,
    w: &[i8],
    s: &[f32],
    q: &[i16],
    qs: usize,
    sx: &[f32],
    rows: usize,
    cols: usize,
) {
    // SAFETY: every tile lies inside `rows` and `sx.len()` vectors.
    unsafe { many_body!(vnni_tile, 6, y, ys, w, s, q, qs, sx, rows, cols) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stride whose batch span wraps a `usize` is refused before any
    /// kernel reads: two vectors `usize::MAX` apart once wrapped to one.
    #[test]
    #[should_panic(expected = "batch extents overflow")]
    fn wrapping_stride_refused() {
        let (rows, cols) = (8, 2);
        let w = vec![0i8; rows * cols];
        let (mut y, s, q) = (vec![0.0f32; 2 * rows], vec![1.0f32; rows], vec![0i16; cols]);
        matmul(
            &mut y,
            rows,
            &w,
            &s,
            &q,
            usize::MAX,
            &[1.0, 1.0],
            rows,
            cols,
        );
    }

    // Products through the packed layout equal the plain row-major product,
    // including activations past the exact-i32 bound that take the scalar path.
    #[test]
    fn packed_matches_row_major_product() {
        for n in [2, 6, 64, 256, 512, 1024] {
            for m in [8, 24, 32, 64, 72, 192, 768, 1536] {
                let w: Vec<i8> = (0..m * n).map(|i| ((i * 79 % 256) as u8) as i8).collect();
                let bytes: Vec<u8> = w.iter().map(|&x| x as u8).collect();
                let packed = crate::pack_format::pack_matrix(&bytes, m, n).unwrap();
                let packed: Vec<i8> = packed.into_iter().map(|x| x as i8).collect();
                let scales: Vec<f32> = (0..m).map(|i| 0.001 * (i % 9 + 1) as f32).collect();
                for mode in 0..3 {
                    let q: Vec<i16> = (0..n)
                        .map(|j| match mode {
                            0 => 16383,
                            1 => ((j * 193 % 32767) as i32 - 16383) as i16,
                            _ => i16::MIN,
                        })
                        .collect();
                    let mut y = vec![0.0; m];
                    matvec(&mut y, &packed, &scales, &q, 0.004, m, n);
                    for r in 0..m {
                        let v: i64 = (0..n)
                            .map(|j| i64::from(w[r * n + j]) * i64::from(q[j]))
                            .sum();
                        let v = (v as f32 * scales[r]) * 0.004;
                        assert_eq!(v.to_bits(), y[r].to_bits(), "m={m} n={n} row={r}");
                    }
                }
            }
        }
    }

    // Extreme weights against extreme activations sum to 2^32 over 1024 columns,
    // which wraps an i32 accumulator to 0; the batch's other vector stays in range.
    #[test]
    fn sum_past_i32_stays_exact() {
        let (rows, cols) = (16, 1024);
        let w = vec![i8::MIN; rows * cols];
        let s: Vec<f32> = (0..rows).map(|i| 0.001 * (i % 9 + 1) as f32).collect();
        let mut q = vec![1i16; 2 * cols];
        q[cols..].fill(i16::MIN);
        let sx = [0.004, 0.005];
        let want: Vec<u32> = [-131_072.0f32, 4_294_967_296.0]
            .iter()
            .zip(sx)
            .flat_map(|(&sum, sx)| s.iter().map(move |&s| ((sum * s) * sx).to_bits()))
            .collect();
        let bits = |y: &[f32]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let mut y = vec![0.0; 2 * rows];
        matmul(&mut y, rows, &w, &s, &q, cols, &sx, rows, cols);
        assert_eq!(bits(&y), want, "batch");
        matvec(&mut y, &w, &s, &q[cols..], sx[1], rows, cols);
        assert_eq!(bits(&y[..rows]), want[rows..], "one vector");
    }

    // The dispatch only runs the host's tier, so call every kernel the host supports.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn every_tier_matches_scalar_product() {
        let mut seed = 0x1234_5678_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for (rows, cols) in [
            (8, 2),
            (24, 6),
            (72, 64),
            (768, 256),
            (1536, 512),
            (64, 1024),
        ] {
            let w: Vec<i8> = (0..rows * cols).map(|_| next() as i8).collect();
            let s: Vec<f32> = (0..rows).map(|i| 0.001 * (i % 9 + 1) as f32).collect();
            let q: Vec<i16> = (0..cols).map(|_| (next() % 32767) as i16 - 16383).collect();
            let mut want = vec![0.0; rows];
            scalar(&mut want, &w, &s, &q, 0.004, rows, cols);
            let bits = |y: &[f32]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let mut got = vec![0.0; rows];
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 was just detected; every shape has rows divisible by 8,
                // even cols and buffers of exactly that size.
                unsafe { avx2_one(&mut got, &w, &s, &q, 0.004, rows, cols) };
                assert_eq!(bits(&got), bits(&want), "avx2 {rows}x{cols}");
            }
            if is_x86_feature_detected!("avx") && is_x86_feature_detected!("sse4.1") {
                // SAFETY: AVX and SSE4.1 were just detected; shapes as above.
                unsafe { vex_one(&mut got, &w, &s, &q, 0.004, rows, cols) };
                assert_eq!(bits(&got), bits(&want), "avx {rows}x{cols}");
            }
            if is_x86_feature_detected!("sse4.1") {
                // SAFETY: SSE4.1 was just detected; shapes as above.
                unsafe { sse_one(&mut got, &w, &s, &q, 0.004, rows, cols) };
                assert_eq!(bits(&got), bits(&want), "sse4.1 {rows}x{cols}");
            }
        }
    }

    // Each vector of a batch, at any stride and tile edge, gives the scalar
    // product's bits.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn batched_tiers_match_scalar_product() {
        let mut seed = 0x9e37_79b9_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for (rows, cols, n) in [
            (8, 2, 1),
            (16, 6, 3),
            (24, 128, 5),
            (136, 256, 9),
            (1024, 128, 32),
            (64, 1024, 6),
        ] {
            let (ys, qs) = (rows + 8, cols + 4);
            let w: Vec<i8> = (0..rows * cols).map(|_| next() as i8).collect();
            let s: Vec<f32> = (0..rows).map(|i| 0.001 * (i % 9 + 1) as f32).collect();
            let q: Vec<i16> = (0..n * qs)
                .map(|_| (next() % 32767) as i16 - 16383)
                .collect();
            let sx: Vec<f32> = (0..n).map(|v| 0.004 + 0.001 * v as f32).collect();
            let mut want = vec![0.0; n * ys];
            for v in 0..n {
                let q = &q[v * qs..v * qs + cols];
                scalar(&mut want[v * ys..], &w, &s, q, sx[v], rows, cols);
            }
            let bits = |y: &[f32]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let mut got = vec![0.0; n * ys];
            matmul(&mut got, ys, &w, &s, &q, qs, &sx, rows, cols);
            assert_eq!(bits(&got), bits(&want), "dispatch {rows}x{cols}x{n}");
            if is_x86_feature_detected!("avx2") {
                got.fill(0.0);
                // SAFETY: AVX2 was just detected; the shapes pass `matmul`'s asserts.
                unsafe { avx2_many(&mut got, ys, &w, &s, &q, qs, &sx, rows, cols) };
                assert_eq!(bits(&got), bits(&want), "avx2 {rows}x{cols}x{n}");
            }
            let fours = n / 4 * 4 * ys;
            if is_x86_feature_detected!("sse4.1") {
                got.fill(0.0);
                // SAFETY: SSE4.1 was just detected; shapes as above.
                unsafe { sse_fours(&mut got, ys, &w, &s, &q, qs, &sx, rows, cols) };
                assert_eq!(bits(&got[..fours]), bits(&want[..fours]), "sse4.1");
            }
            if is_x86_feature_detected!("avx") && is_x86_feature_detected!("sse4.1") {
                got.fill(0.0);
                // SAFETY: AVX and SSE4.1 were just detected; shapes as above.
                unsafe { vex_fours(&mut got, ys, &w, &s, &q, qs, &sx, rows, cols) };
                assert_eq!(bits(&got[..fours]), bits(&want[..fours]), "avx");
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni") {
                got.fill(0.0);
                // SAFETY: AVX2 and AVX-VNNI were just detected; shapes as above.
                unsafe { vnni_many(&mut got, ys, &w, &s, &q, qs, &sx, rows, cols) };
                assert_eq!(bits(&got), bits(&want), "avx-vnni {rows}x{cols}x{n}");
            }
        }
    }
}
