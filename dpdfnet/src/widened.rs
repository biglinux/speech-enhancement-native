//! AVX2 product of one vector with a 192x64 matrix widened to i16: bounded i32
//! sums and the (sum as f32 * sw) * sx epilogue of the int8 kernels, without FMA.
use std::arch::x86_64::*;

/// `y = W·q · sw · sx` over the pair-packed 192x64 weights widened to i16.
///
/// # Panics
/// If a slice has another length than the shape gives, or the CPU has no AVX2 and FMA.
pub(crate) fn matvec(y: &mut [f32], w: &[i16], sw: &[f32], q: &[i16], sx: f32) {
    assert_eq!(y.len(), 192);
    assert_eq!(w.len(), 192 * 64);
    assert_eq!(sw.len(), 192);
    assert_eq!(q.len(), 64);
    // Tier 3 is AVX2 with FMA; a cached atomic load, beside 12288 products.
    assert_eq!(ops::simd_tier(), 3, "the widened kernel needs AVX2");
    // SAFETY: the asserts above checked AVX2 and every length.
    unsafe { avx2(y, w, sw, q, sx) }
}

/// # Safety
/// The CPU must support AVX2; `out` and `sw` must hold 192 values, `q` 64 and `w`
/// the `192 * 64` widened weights.
#[target_feature(enable = "avx2")]
unsafe fn avx2(out: &mut [f32], w: &[i16], sw: &[f32], q: &[i16], sx: f32) {
    // SAFETY: tile `r < 192` reads the widened rows `w[r * 64..]` for 64 pairs and
    // `q` in pairs below 64, and writes outputs below 192.
    unsafe {
        for r in (0..192).step_by(64) {
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut a4 = _mm256_setzero_si256();
            let mut a5 = _mm256_setzero_si256();
            let mut a6 = _mm256_setzero_si256();
            let mut a7 = _mm256_setzero_si256();
            for j in (0..64).step_by(2) {
                let x =
                    _mm256_set1_epi32(std::ptr::read_unaligned(q.as_ptr().add(j).cast::<i32>()));
                let ww = _mm256_loadu_si256(w.as_ptr().add(r * 64 + j * 8).cast());
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(ww, x));
                let ww = _mm256_loadu_si256(w.as_ptr().add((r + 8) * 64 + j * 8).cast());
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(ww, x));
                let ww = _mm256_loadu_si256(w.as_ptr().add((r + 16) * 64 + j * 8).cast());
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(ww, x));
                let ww = _mm256_loadu_si256(w.as_ptr().add((r + 24) * 64 + j * 8).cast());
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(ww, x));
                let ww = _mm256_loadu_si256(w.as_ptr().add((r + 32) * 64 + j * 8).cast());
                a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(ww, x));
                let ww = _mm256_loadu_si256(w.as_ptr().add((r + 40) * 64 + j * 8).cast());
                a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(ww, x));
                let ww = _mm256_loadu_si256(w.as_ptr().add((r + 48) * 64 + j * 8).cast());
                a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(ww, x));
                let ww = _mm256_loadu_si256(w.as_ptr().add((r + 56) * 64 + j * 8).cast());
                a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(ww, x));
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
        }
    }
}
