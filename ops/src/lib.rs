//! Numeric kernels shared by the DeepFilterNet3, DPDFNet, GTCRN-AEC, Silero,
//! VoxLock and Voice Isolator engines: f32, W8A16 and W8A8 matrix products and
//! the int8 layers over them (`linear`), GRU cells, convolutions on the frequency
//! axis, activation quantization and the Hadamard rotation that eases it
//! (`rotation`), the 48/16 kHz resamplers, and the safetensors
//! reader and bundle writer of the checkpoints the engines load (`safetensors`);
//! also the command line their file tools share (`args`).
//!
//! [`simd_tier`] picks each kernel once per CPU: scalar, SSE4.1, AVX or AVX2+FMA;
//! the integer products read [`simd_levels`], where AVX2 needs no FMA, and the
//! batched ones also take AVX-VNNI where it exists. The scalar fallbacks use exact
//! libm math; the SIMD GRU gates and `log10` use range-reduced polynomials. Each
//! kernel's docs say which tiers give the same bits.

#![expect(
    clippy::needless_range_loop,
    reason = "numeric kernels index by design"
)]
#![expect(
    clippy::too_many_arguments,
    reason = "kernels take weights, bias and dimensions explicitly"
)]

/// Picks the multiply-add inside the 256-bit kernels: real FMA in the AVX2
/// expansion, a separate multiply and add in the AVX one. A const generic cannot do
/// this because `_mm256_fmadd_ps` is gated on a target feature at compile time and
/// would reject the non-FMA monomorphization.
#[cfg(target_arch = "x86_64")]
macro_rules! fma_sel {
    (true, $x:expr, $y:expr, $acc:expr) => {
        std::arch::x86_64::_mm256_fmadd_ps($x, $y, $acc)
    };
    (false, $x:expr, $y:expr, $acc:expr) => {
        std::arch::x86_64::_mm256_add_ps($acc, std::arch::x86_64::_mm256_mul_ps($x, $y))
    };
}

pub mod args;
mod conv;
pub mod cpus;
mod gru;
pub mod linear;
mod matvec;
pub mod pack_format;
mod packed;
mod quad;
mod quant;
pub mod resample;
pub mod rotation;
pub mod safetensors;

pub use conv::{depthwise_1x3, dw_row_k3s1_accum, dw_row_k3s2_accum, pointwise_conv2d};
#[cfg(target_arch = "x86_64")]
pub use gru::{exp8, sigmoid8, tanh8};
pub use gru::{gru_cell_packed, gru_update, gru8};
pub use matvec::{grouped_linear, matmul_t, matvec_t};
pub use packed::{matmul as matmul_w8a16, matvec as matvec_w8a16};
pub use quad::{fast_peak, matmul_w8a8, pack_quads, quantize_u8};
pub use quant::quantize_i16;

/// Sets flush-to-zero and denormals-are-zero on the calling thread and restores
/// the previous MXCSR when dropped, so the host and the other plugins on its audio
/// thread keep their floating-point environment. Recurrent state decays toward
/// denormals in silence, and denormal arithmetic on x86 is slow enough to push a
/// hop into an xrun.
///
/// The guard is not `Send`: dropping it on another thread would load this
/// thread's MXCSR there.
#[must_use]
pub struct DenormalGuard {
    #[cfg(target_arch = "x86_64")]
    saved: u32,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl DenormalGuard {
    #[inline]
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let saved = read_mxcsr();
            // FTZ = bit 15, DAZ = bit 6.
            write_mxcsr(saved | 0x8040);
            Self {
                saved,
                _not_send: std::marker::PhantomData,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        Self {
            _not_send: std::marker::PhantomData,
        }
    }
}

impl Default for DenormalGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DenormalGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        write_mxcsr(self.saved);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn read_mxcsr() -> u32 {
    let mut csr = 0u32;
    // SAFETY: stmxcsr stores the 32-bit MXCSR to a valid, writable u32.
    unsafe {
        std::arch::asm!("stmxcsr [{p}]", p = in(reg) &mut csr, options(nostack, preserves_flags));
    }
    csr
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn write_mxcsr(csr: u32) {
    // SAFETY: the value comes from stmxcsr with at most FTZ/DAZ changed, so ldmxcsr
    // cannot fault. Rust assumes the default FP environment (see `_mm_setcsr`): a
    // denormal folded at compile time may differ from one computed at run time,
    // which only changes values and never a memory access.
    unsafe {
        std::arch::asm!("ldmxcsr [{p}]", p = in(reg) &csr, options(nostack, readonly, preserves_flags));
    }
}

/// Whether no value of `x` is NaN or infinite, read to its end without a branch.
#[must_use]
pub fn all_finite(x: &[f32]) -> bool {
    let magnitude = |v: &f32| (v.to_bits() & 0x7fff_ffff) as i32;
    x.iter().fold(0, |m: i32, v| m.max(magnitude(v))) < f32::INFINITY.to_bits() as i32
}

#[inline]
pub fn relu_inplace(x: &mut [f32]) {
    // An unconditional store of a select vectorizes; a store only when negative
    // branches on every element. -0.0 and NaN pass through.
    for v in x {
        *v = if *v < 0.0 { 0.0 } else { *v };
    }
}

/// Best-effort page-lock of a slice so it cannot be swapped or evicted during
/// realtime processing. A page fault in the audio callback costs milliseconds,
/// a guaranteed xrun; locking the weights removes that worst case under memory
/// pressure. Failure (e.g. a low `RLIMIT_MEMLOCK`) is ignored: the plugin still
/// runs, just without the guarantee.
pub fn mlock_slice<T>(s: &[T]) {
    if s.is_empty() {
        return;
    }
    // SAFETY: the pointer/length describe exactly this slice's allocation; mlock
    // only pins those pages in the page table and never dereferences the pointer.
    unsafe {
        libc::mlock(s.as_ptr().cast(), std::mem::size_of_val(s));
    }
}

/// Attenuation-limit control (dB) to the engine's noisy-mix fraction, so every
/// plugin, CLI and test converts the same way. DeepFilterNet semantics: 0 dB (or
/// below) keeps the input (1.0), >=100 dB is full reduction (0.0), and a
/// non-finite control is treated as full reduction rather than poisoning the
/// output with NaN gains.
#[inline]
#[must_use]
pub fn atten_lim_from_db(db: f32) -> f32 {
    if !db.is_finite() || db >= 100.0 {
        0.0
    } else if db <= 0.0 {
        1.0
    } else {
        10f32.powf(-db / 20.0)
    }
}

/// Whether `samples` are silence: a mean square below 1e-7, about -70 dBFS
/// RMS, as a muted microphone gives. The engines rest their models on it. A
/// non-finite sample counts as silence too, so nothing adapts to it.
#[inline]
#[must_use]
pub fn is_silent(samples: &[f32]) -> bool {
    is_silent_parts(&[samples])
}

/// [`is_silent`] over `parts` taken as one run of samples.
#[inline]
#[must_use]
pub fn is_silent_parts(parts: &[&[f32]]) -> bool {
    let len: usize = parts.iter().map(|part| part.len()).sum();
    let energy: f32 = parts
        .iter()
        .flat_map(|part| part.iter())
        .map(|v| v * v)
        .sum();
    let mean_square = energy / (len as f32);
    !mean_square.is_finite() || mean_square < 1e-7
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn vadd(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += *s;
    }
}

/// Dot product summed left to right, for callers that need the same bits on every
/// tier. [`vdot_f32`] is the faster SIMD form.
#[inline]
pub fn vdot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The CPU features the kernels may use. `avx` implies `sse41` and `avx2` implies
/// `avx`; `fma` and `avx_vnni` each imply `avx2` and not each other, so the integer
/// kernels take AVX2 and AVX-VNNI on a CPU without FMA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimdLevels {
    pub sse41: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
    pub avx_vnni: bool,
}

impl SimdLevels {
    /// What a CPU with these features may use when capped at `tier` of
    /// [`simd_tier`].
    fn capped(self, tier: u8) -> Self {
        let avx = self.avx && tier >= 2;
        let avx2 = avx && self.avx2 && tier >= 3;
        Self {
            sse41: self.sse41,
            avx,
            avx2,
            fma: avx2 && self.fma,
            avx_vnni: avx2 && self.avx_vnni,
        }
    }

    fn tier(self) -> u8 {
        if self.avx2 && self.fma {
            3
        } else if self.avx {
            2
        } else if self.sse41 {
            1
        } else {
            0
        }
    }
}

/// Elements a batch of `count` vectors of `len` spaced `stride` apart spans,
/// `(count - 1) · stride + len`; at least 1 vector.
///
/// # Panics
/// When the span does not fit a `usize`: no slice can hold it.
pub(crate) fn batch_span(count: usize, stride: usize, len: usize) -> usize {
    (count - 1)
        .checked_mul(stride)
        .and_then(|before| before.checked_add(len))
        .expect("batch extents overflow")
}

/// Elements a `rows × cols` matrix holds.
///
/// # Panics
/// When the product does not fit a `usize`.
pub(crate) fn matrix_len(rows: usize, cols: usize) -> usize {
    rows.checked_mul(cols).expect("matrix extents overflow")
}

/// The [`SimdLevels`] of this CPU, resolved once. The `force-sse41` and
/// `force-avx1` diagnostic features cap them at tier 1 and tier 2 of
/// [`simd_tier`], to compare tiers on one machine: a dispatch that detects a CPU
/// feature by itself escapes the caps.
#[inline]
#[must_use]
pub fn simd_levels() -> SimdLevels {
    static LEVELS: std::sync::OnceLock<SimdLevels> = std::sync::OnceLock::new();
    *LEVELS.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        let cpu = SimdLevels {
            sse41: is_x86_feature_detected!("sse4.1"),
            avx: is_x86_feature_detected!("avx"),
            avx2: is_x86_feature_detected!("avx2"),
            fma: is_x86_feature_detected!("fma"),
            avx_vnni: is_x86_feature_detected!("avxvnni"),
        };
        #[cfg(not(target_arch = "x86_64"))]
        let cpu = SimdLevels::default();
        let cap = if cfg!(feature = "force-sse41") {
            1
        } else if cfg!(feature = "force-avx1") {
            2
        } else {
            3
        };
        cpu.capped(cap)
    })
}

/// SIMD tier, resolved once: 3 = AVX2+FMA (Haswell+), 2 = AVX (Sandy Bridge),
/// 1 = SSE4.1 (pre-AVX Core 2, Atom-class Celeron/Pentium), 0 = scalar. The int8
/// GEMV only needs SSE4.1, so tier 1 keeps cheap no-AVX CPUs off the scalar path.
///
/// Tier 3 needs both AVX2 and FMA of [`simd_levels`]: they are independent
/// features and its kernels need both.
#[inline]
pub fn simd_tier() -> u8 {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHE: AtomicU8 = AtomicU8::new(u8::MAX);
    let c = CACHE.load(Ordering::Relaxed);
    if c != u8::MAX {
        return c;
    }
    let t = simd_levels().tier();
    CACHE.store(t, Ordering::Relaxed);
    t
}

/// f32 dot product, 8-wide with 4 independent accumulators to hide the multiply
/// latency on long vectors. `$fma` picks FMA or a multiply and add.
#[cfg(target_arch = "x86_64")]
macro_rules! vdot_body {
    ($a:expr, $b:expr, $fma:tt) => {{
        use std::arch::x86_64::*;
        let (a, b) = ($a, $b);
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0usize;
        while i + 32 <= n {
            for l in 0..4 {
                let x = _mm256_loadu_ps(pa.add(i + l * 8));
                let y = _mm256_loadu_ps(pb.add(i + l * 8));
                acc[l] = fma_sel!($fma, x, y, acc[l]);
            }
            i += 32;
        }
        while i + 8 <= n {
            let x = _mm256_loadu_ps(pa.add(i));
            let y = _mm256_loadu_ps(pb.add(i));
            acc[0] = fma_sel!($fma, x, y, acc[0]);
            i += 8;
        }
        let s = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let lo = _mm256_castps256_ps128(s);
        let hi = _mm256_extractf128_ps::<1>(s);
        let q = _mm_add_ps(lo, hi);
        let q = _mm_hadd_ps(q, q);
        let q = _mm_hadd_ps(q, q);
        let mut out = _mm_cvtss_f32(q);
        while i < n {
            out += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        out
    }};
}

/// # Safety
/// The CPU must support AVX2 and FMA, and `b` must be at least as long as `a`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vdot_avx2(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: every load reads below `a.len()`, which `b` covers too.
    unsafe { vdot_body!(a, b, true) }
}

/// # Safety
/// The CPU must support AVX, and `b` must be at least as long as `a`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn vdot_avx(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: every load reads below `a.len()`, which `b` covers too.
    unsafe { vdot_body!(a, b, false) }
}

/// f32 dot product. The SIMD tiers reassociate the sum, so they are not
/// bit-identical to each other or to [`vdot`].
///
/// # Panics
/// If `a` and `b` differ in length.
#[must_use]
pub fn vdot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vdot_f32: shape mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        match simd_tier() {
            // SAFETY: tier 3 guarantees AVX2+FMA; the lengths are equal.
            3 => return unsafe { vdot_avx2(a, b) },
            // SAFETY: tier 2 guarantees AVX; the lengths are equal.
            2 => return unsafe { vdot_avx(a, b) },
            _ => {}
        }
    }
    vdot(a, b)
}

/// In-place AXPY `y[i] += a * x[i]`, 8-wide. Element-wise, so the accumulation
/// order matches the scalar loop; only FMA rounding differs on tier 3.
#[cfg(target_arch = "x86_64")]
macro_rules! axpy_body {
    ($y:expr, $x:expr, $a:expr, $fma:tt) => {{
        use std::arch::x86_64::*;
        let (y, x, a) = ($y, $x, $a);
        let n = y.len();
        let av = _mm256_set1_ps(a);
        let mut i = 0usize;
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(i));
            let yv = _mm256_loadu_ps(y.as_ptr().add(i));
            _mm256_storeu_ps(y.as_mut_ptr().add(i), fma_sel!($fma, av, xv, yv));
            i += 8;
        }
        while i < n {
            y[i] += a * x[i];
            i += 1;
        }
    }};
}

/// # Safety
/// The CPU must support AVX2 and FMA, and `x` must be at least as long as `y`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(y: &mut [f32], x: &[f32], a: f32) {
    // SAFETY: every load and store stays below `y.len()`, which `x` covers too.
    unsafe { axpy_body!(y, x, a, true) }
}

/// # Safety
/// The CPU must support AVX, and `x` must be at least as long as `y`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn axpy_avx(y: &mut [f32], x: &[f32], a: f32) {
    // SAFETY: every load and store stays below `y.len()`, which `x` covers too.
    unsafe { axpy_body!(y, x, a, false) }
}

/// In-place AXPY `y += a*x` over equal-length slices.
///
/// # Panics
/// If `y` and `x` differ in length.
pub fn axpy_f32(y: &mut [f32], x: &[f32], a: f32) {
    assert_eq!(y.len(), x.len(), "axpy_f32: shape mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        match simd_tier() {
            // SAFETY: tier 3 guarantees AVX2+FMA; the lengths are equal.
            3 => return unsafe { axpy_avx2(y, x, a) },
            // SAFETY: tier 2 guarantees AVX; the lengths are equal.
            2 => return unsafe { axpy_avx(y, x, a) },
            _ => {}
        }
    }
    for i in 0..y.len() {
        y[i] += a * x[i];
    }
}

/// 8-wide log10 for normal positive input. Splits off the IEEE exponent with
/// 128-bit integer halves, so AVX suffices, then a degree-7 atanh series gives
/// log2 of the mantissa. Within 1.1e-5 of the logarithm, absolute.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn log10_8(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let bits = _mm256_castps_si256(x);
    let lo = _mm256_castsi256_si128(bits);
    let hi = _mm256_extractf128_si256::<1>(bits);
    let exp_half =
        |b: __m128i| _mm_cvtepi32_ps(_mm_sub_epi32(_mm_srli_epi32::<23>(b), _mm_set1_epi32(127)));
    let e = _mm256_set_m128(exp_half(hi), exp_half(lo));
    let mant_half = |b: __m128i| {
        _mm_castsi128_ps(_mm_or_si128(
            _mm_and_si128(b, _mm_set1_epi32(0x007f_ffff)),
            _mm_set1_epi32(0x3f80_0000),
        ))
    };
    let m = _mm256_set_m128(mant_half(hi), mant_half(lo)); // mantissa in [1,2)
    let one = _mm256_set1_ps(1.0);
    let t = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one)); // (m-1)/(m+1), |t|<=1/3
    let t2 = _mm256_mul_ps(t, t);
    // log2(m) = (2/ln2)·(t + t^3/3 + t^5/5 + t^7/7)
    let mut p = _mm256_set1_ps(1.0 / 7.0);
    p = _mm256_add_ps(_mm256_mul_ps(p, t2), _mm256_set1_ps(1.0 / 5.0));
    p = _mm256_add_ps(_mm256_mul_ps(p, t2), _mm256_set1_ps(1.0 / 3.0));
    p = _mm256_add_ps(_mm256_mul_ps(p, t2), one);
    let log2m = _mm256_mul_ps(
        _mm256_mul_ps(p, t),
        _mm256_set1_ps(2.0 / std::f32::consts::LN_2),
    );
    let log2x = _mm256_add_ps(e, log2m);
    _mm256_mul_ps(log2x, _mm256_set1_ps(std::f32::consts::LOG10_2))
}

/// In-place `out[i] = log10(out[i])`. On tiers 2 and 3, groups of eight normal
/// positive values take the AVX polynomial (within 1.1e-5, absolute); everything
/// else keeps libm's result and IEEE edge cases. Callers that need exact log10
/// must use `f32::log10`.
pub fn log10_slice(out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if simd_tier() >= 2 {
        use std::arch::x86_64::*;
        let (chunks, rest) = out.as_chunks_mut::<8>();
        for c in chunks {
            if c.iter().all(|x| x.is_normal() && *x > 0.0) {
                // SAFETY: tier 2 guarantees AVX; `c` holds exactly eight values.
                unsafe { _mm256_storeu_ps(c.as_mut_ptr(), log10_8(_mm256_loadu_ps(c.as_ptr()))) };
            } else {
                for x in c {
                    *x = x.log10();
                }
            }
        }
        for v in rest {
            *v = v.log10();
        }
        return;
    }
    for v in out {
        *v = v.log10();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A short loud part and a long silent one are silence together when
    /// the whole run is, whichever part holds the sound.
    #[test]
    fn parts_are_judged_as_one_run() {
        let mut pulse = vec![0.0f32; 128];
        pulse[0] = 0.02;
        let rest = vec![0.0f32; 16_256];
        assert!(is_silent_parts(&[&pulse, &rest]));
        assert!(is_silent_parts(&[&rest, &pulse]));
        assert!(!is_silent(&pulse));
        assert!(!is_silent_parts(&[&[0.1; 128], &rest[..128]]));
    }

    #[test]
    fn any_non_finite_value_is_found() {
        assert!(all_finite(&[]));
        assert!(all_finite(&[f32::MAX, f32::MIN, -0.0, 1e-40]));
        for bad in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for at in [0, 5, 16] {
                let mut x = [1.0; 17];
                x[at] = bad;
                assert!(!all_finite(&x), "{bad} at {at}");
            }
        }
    }

    /// -70 dBFS RMS is the edge; a non-finite sample is never sound.
    #[test]
    fn silence_edge_and_non_finite() {
        let level = |rms: f32| [rms, -rms].repeat(240);
        assert!(is_silent(&level(3.0e-4)));
        assert!(!is_silent(&level(3.5e-4)));
        let mut loud = level(0.5);
        loud[7] = f32::NAN;
        assert!(is_silent(&loud));
        loud[7] = f32::INFINITY;
        assert!(is_silent(&loud));
    }

    /// Values in `[-1, 1)` with up to 24 significant bits: their products round, so
    /// a fused multiply-add or another summation order changes a sum's bits.
    pub(crate) struct Lcg(pub(crate) u64);

    impl Lcg {
        pub(crate) fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }

        pub(crate) fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next()).collect()
        }
    }

    #[test]
    fn caps_and_fma_bound_levels() {
        let none = SimdLevels::default();
        let sse41 = SimdLevels {
            sse41: true,
            ..none
        };
        let avx = SimdLevels { avx: true, ..sse41 };
        let avx2 = SimdLevels { avx2: true, ..avx };
        let vnni = SimdLevels {
            avx_vnni: true,
            ..avx2
        };
        let all = SimdLevels { fma: true, ..vnni };
        // An FMA3 CPU of the AVX generation: no kernel takes FMA without AVX2.
        let fma_without_avx2 = SimdLevels { fma: true, ..avx };
        for (cpu, cap, levels, tier) in [
            (all, 3, all, 3),
            (all, 2, avx, 2),
            (all, 1, sse41, 1),
            (vnni, 3, vnni, 2),
            (fma_without_avx2, 3, avx, 2),
            (sse41, 3, sse41, 1),
            (none, 3, none, 0),
        ] {
            assert_eq!(cpu.capped(cap), levels, "{cpu:?} capped at {cap}");
            assert_eq!(levels.tier(), tier, "{levels:?}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn denormal_guard_restores_fp_environment() {
        let before = read_mxcsr();
        {
            let _guard = DenormalGuard::new();
            assert_eq!(read_mxcsr() & 0x8040, 0x8040);
            assert_eq!(std::hint::black_box(f32::from_bits(1)) * 1.0, 0.0);
        }
        assert_eq!(read_mxcsr(), before);
        assert_ne!(std::hint::black_box(f32::from_bits(1)) * 1.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "vdot_f32: shape mismatch")]
    fn vdot_rejects_mismatched_shape_before_dispatch() {
        let _ = vdot_f32(&[0.0; 8], &[]);
    }

    #[test]
    #[should_panic(expected = "axpy_f32: shape mismatch")]
    fn axpy_rejects_mismatched_shape_before_dispatch() {
        axpy_f32(&mut [0.0; 8], &[], 1.0);
    }

    #[test]
    fn log10_matches_libm() {
        let mut seed = 3u32;
        let mut g = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16_777_216.0
        };
        // Positive inputs spanning a wide range, as the DAF features do.
        let x: Vec<f32> = (0..133)
            .map(|_| (g() * 2.0 - 1.0).exp() * (1.0 + g() * 1e4) + 1e-10)
            .collect();
        let mut y = x.clone();
        log10_slice(&mut y);
        for (a, r) in y.iter().zip(&x) {
            let want = r.log10();
            assert!(
                (a - want).abs() <= 1e-3 * want.abs().max(1.0),
                "log10 {r}: {a} vs {want}"
            );
        }
    }

    #[test]
    fn log10_edges_match_scalar_semantics() {
        let input = [
            0.0f32,
            -1.0,
            f32::INFINITY,
            f32::NAN,
            f32::from_bits(1),
            f32::MIN_POSITIVE / 2.0,
            1.0,
            10.0,
        ];
        // Alone among ones, so no other edge sends its group to libm.
        for x in input {
            let mut group = [1.0f32; 8];
            group[3] = x;
            log10_slice(&mut group);
            let (got, expected) = (group[3], x.log10());
            assert!(
                got == expected
                    || (got.is_nan() && expected.is_nan())
                    || (got - expected).abs() <= 1.1e-5,
                "log10 {x}: {got} vs {expected}"
            );
        }
    }
}
