//! Time attention's past: each band's keys and values of the last
//! [`WINDOW`] frames as int8 per head with an f32 scale, in a ring that also
//! holds the frames of the call being computed, so the call's queries read it
//! once together. Rotary positions are the frames' own, counted from the
//! stream's first frame; only their differences matter.
//!
//! Scores and the weighted sum are integer products: a query is int8 per head
//! against the int8 keys, and the softmax weights, scaled by each value's
//! scale, are int16 per query and head against the int8 values. With AVX-VNNI,
//! whose `vpdpbusd` takes an unsigned operand, a query goes in offset by 128
//! and a weight as its two bytes; the exact sums equal those of the AVX2
//! products.

use crate::lanes::exp8_nonpositive;
use crate::{BANDS, HEAD_DIM, HEADS, WIDTH, WINDOW};
use std::arch::x86_64::*;

/// Slots of one key group: eight lanes of scores.
const GROUP: usize = 8;
/// Slots an int32 sum of weighted values takes before it moves to f32:
/// 256 · 127 · 32767 < 2³¹.
const SUM_SPAN: usize = 256;

/// The 32 rotary frequencies `10000^(-i / 32)` of a head.
fn frequencies() -> [f64; HEAD_DIM / 2] {
    std::array::from_fn(|i| 10000f64.powf(-(i as f64) / (HEAD_DIM / 2) as f64))
}

/// The rotation of frame `position`: cosines and sines of its 32 angles.
pub struct Rotation {
    cos: [f32; HEAD_DIM / 2],
    sin: [f32; HEAD_DIM / 2],
}

impl Rotation {
    pub fn at(position: u64) -> Self {
        let mut cos = [0.0; HEAD_DIM / 2];
        let mut sin = [0.0; HEAD_DIM / 2];
        for (i, f) in frequencies().into_iter().enumerate() {
            // In f64, whose angle stays exact to well under 1e-6 rad for
            // centuries of frames.
            let (s, c) = (position as f64 * f).sin_cos();
            cos[i] = c as f32;
            sin[i] = s as f32;
        }
        Self { cos, sin }
    }

    /// Rotates each head of `x` (`[HEADS][HEAD_DIM]`) in place: the first half of
    /// a head by the second, as `apply_rope` pairs them.
    pub fn apply(&self, x: &mut [f32]) {
        let half = HEAD_DIM / 2;
        for head in x.as_chunks_mut::<HEAD_DIM>().0 {
            let (a, b) = head.split_at_mut(half);
            for i in 0..half {
                let (x1, x2) = (a[i], b[i]);
                a[i] = x1 * self.cos[i] - x2 * self.sin[i];
                b[i] = x1 * self.sin[i] + x2 * self.cos[i];
            }
        }
    }
}

/// `x` as int8 at `q` and its scale, the peak at ±127.
fn quantize_i8(x: &[f32], q: &mut [i8]) -> f32 {
    let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let inv = if peak > 0.0 { 127.0 / peak } else { 0.0 };
    for (o, &v) in q.iter_mut().zip(x) {
        *o = (v * inv).round() as i8;
    }
    peak / 127.0
}

/// Buffers of one call's time attention.
pub struct AttendScratch {
    /// `[query][slot from the first group]`.
    scores: Vec<f32>,
    weights: Vec<i16>,
    /// The weights' low and high bytes, as the AVX-VNNI weighted sum takes them.
    low: Vec<u8>,
    high: Vec<u8>,
    query: Vec<i8>,
    span: usize,
}

impl AttendScratch {
    /// For calls of up to `frames` queries.
    pub fn new(frames: usize) -> Self {
        let span = (WINDOW + frames + 2 * GROUP).next_multiple_of(GROUP);
        Self {
            scores: vec![0.0; frames * span],
            weights: vec![0; frames * span],
            low: vec![0; frames * span],
            high: vec![0; frames * span],
            query: vec![0; frames * HEAD_DIM],
            span,
        }
    }
}

/// One band's past for one attention block.
pub struct AttentionPast {
    /// Per head, `[slot / 8][HEAD_DIM / 4][8][4]`: a group's keys four
    /// dimensions at a time, so eight scores sum in eight lanes.
    keys: Vec<i8>,
    /// Per head, `[slot / 4][HEAD_DIM][4]`: four slots' values dimension by
    /// dimension, so four weights multiply them in one step.
    values: Vec<i8>,
    /// `[HEADS][slot]`.
    key_scales: Vec<f32>,
    value_scales: Vec<f32>,
    /// `[HEADS][slot]`: each key's sum, which the AVX-VNNI scores take back
    /// from their unsigned query bytes.
    key_sums: Vec<i32>,
    /// A multiple of [`GROUP`]: positions `8k..8k + 8` share a group.
    slots: usize,
    vnni: bool,
}

impl AttentionPast {
    /// Room for the window and `frames` more, the most one call computes.
    pub fn new(frames: usize) -> Self {
        let slots = (WINDOW + frames).next_multiple_of(GROUP);
        Self {
            keys: vec![0; HEADS * slots * HEAD_DIM],
            values: vec![0; HEADS * slots * HEAD_DIM],
            key_scales: vec![0.0; HEADS * slots],
            value_scales: vec![0.0; HEADS * slots],
            key_sums: vec![0; HEADS * slots],
            slots,
            vnni: ops::simd_levels().avx_vnni,
        }
    }

    /// Stores frame `position`'s rotated key and its value, `[HEADS][HEAD_DIM]`
    /// each.
    pub fn write(&mut self, position: u64, key: &[f32], value: &[f32]) {
        let slot = (position % self.slots as u64) as usize;
        let mut q = [0i8; HEAD_DIM];
        for h in 0..HEADS {
            let head = h * self.slots * HEAD_DIM;
            self.key_scales[h * self.slots + slot] =
                quantize_i8(&key[h * HEAD_DIM..(h + 1) * HEAD_DIM], &mut q);
            self.key_sums[h * self.slots + slot] = q.iter().map(|&v| i32::from(v)).sum();
            let group = head + slot / GROUP * GROUP * HEAD_DIM + slot % GROUP * 4;
            for (j, quad) in q.as_chunks::<4>().0.iter().enumerate() {
                self.keys[group + j * 4 * GROUP..][..4].copy_from_slice(quad);
            }
            self.value_scales[h * self.slots + slot] =
                quantize_i8(&value[h * HEAD_DIM..(h + 1) * HEAD_DIM], &mut q);
            let quad = head + slot / 4 * 4 * HEAD_DIM + slot % 4;
            for (d, &v) in q.iter().enumerate() {
                self.values[quad + 4 * d] = v;
            }
        }
    }

    /// Attention of the rotated queries of frames `first..first + frames`,
    /// `[frame][WIDTH]`, each over itself and the `WINDOW - 1` frames before it
    /// that exist, into `out`, `[frame][WIDTH]`. Every frame's key must be
    /// written.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub fn attend(
        &self,
        first: u64,
        frames: usize,
        queries: &[f32],
        out: &mut [f32],
        s: &mut AttendScratch,
    ) {
        let last = first + frames as u64 - 1;
        let start = first.saturating_sub(WINDOW as u64 - 1) / GROUP as u64 * GROUP as u64;
        let span = (last + 1 - start) as usize;
        let groups = span.div_ceil(GROUP);
        assert!(groups * GROUP <= s.span && frames * s.span <= s.scores.len());
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        for h in 0..HEADS {
            let keys = &self.keys[h * self.slots * HEAD_DIM..(h + 1) * self.slots * HEAD_DIM];
            let values = &self.values[h * self.slots * HEAD_DIM..(h + 1) * self.slots * HEAD_DIM];
            let key_scales = &self.key_scales[h * self.slots..(h + 1) * self.slots];
            let value_scales = &self.value_scales[h * self.slots..(h + 1) * self.slots];
            let key_sums = &self.key_sums[h * self.slots..(h + 1) * self.slots];
            for f in 0..frames {
                let q = &queries[f * WIDTH + h * HEAD_DIM..][..HEAD_DIM];
                let query = &mut s.query[f * HEAD_DIM..(f + 1) * HEAD_DIM];
                let qs = quantize_i8(q, query) * scale;
                let span = f * s.span..f * s.span + groups * GROUP;
                let row = &mut s.scores[span.clone()];
                if self.vnni {
                    // SAFETY: `simd_levels` found AVX2 and AVX-VNNI.
                    unsafe { self.scores_vnni(query, qs, keys, key_sums, key_scales, start, row) };
                } else {
                    self.scores(query, qs, keys, key_scales, start, row);
                }
                // Each query sees positions `p - WINDOW + 1 ..= p`.
                let p = first + f as u64;
                let lo = (p.saturating_sub(WINDOW as u64 - 1) - start) as usize;
                let hi = (p - start) as usize;
                let o = &mut out[f * WIDTH + h * HEAD_DIM..][..HEAD_DIM];
                if self.vnni {
                    let (low, high) = (&mut s.low[span.clone()], &mut s.high[span]);
                    let weights = Weights::Bytes(low, high);
                    let ws = self.softmax_weights(row, lo, hi, value_scales, start, weights);
                    // SAFETY: `simd_levels` found AVX2 and AVX-VNNI.
                    unsafe { self.weighted_sum_vnni(low, high, ws, values, start, o) };
                } else {
                    let weights = &mut s.weights[span];
                    let ws = self.softmax_weights(
                        row,
                        lo,
                        hi,
                        value_scales,
                        start,
                        Weights::Int16(weights),
                    );
                    self.weighted_sum(weights, ws, values, start, o);
                }
            }
        }
    }

    /// The softmax of `row` over `lo..=hi`, zero elsewhere, each weight times
    /// its value's scale, as int16 into `weights`; returns their scale.
    #[target_feature(enable = "avx2,fma")]
    fn softmax_weights(
        &self,
        row: &mut [f32],
        lo: usize,
        hi: usize,
        value_scales: &[f32],
        start: u64,
        weights: Weights<'_>,
    ) -> f32 {
        row[..lo].fill(f32::NEG_INFINITY);
        row[hi + 1..].fill(f32::NEG_INFINITY);
        let mut peak = _mm256_set1_ps(f32::NEG_INFINITY);
        for g in row.as_chunks::<GROUP>().0 {
            // SAFETY: a chunk holds eight values.
            peak = _mm256_max_ps(peak, unsafe { _mm256_loadu_ps(g.as_ptr()) });
        }
        let peak = _mm256_set1_ps(fold(peak, f32::max));
        // Each weight before the sum divides it, `exp(score - peak)` times its
        // value's scale: the masked scores' exp, at the clamp, rounds to a zero
        // weight.
        let (mut total, mut top) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for (g, chunk) in row.as_chunks_mut::<GROUP>().0.iter_mut().enumerate() {
            let slot = ((start + (g * GROUP) as u64) % self.slots as u64) as usize;
            // SAFETY: a chunk holds eight values, and a group's eight slots lie
            // inside `value_scales`, whose length is a multiple of eight.
            unsafe {
                let e = exp8_nonpositive(_mm256_sub_ps(_mm256_loadu_ps(chunk.as_ptr()), peak));
                total = _mm256_add_ps(total, e);
                let w = _mm256_mul_ps(e, _mm256_loadu_ps(value_scales.as_ptr().add(slot)));
                top = _mm256_max_ps(top, w);
                _mm256_storeu_ps(chunk.as_mut_ptr(), w);
            }
        }
        let (total, top) = (fold(total, |a, b| a + b), fold(top, f32::max));
        let inv = _mm256_set1_ps(if top > 0.0 { 32767.0 / top } else { 0.0 });
        let row = row.as_chunks::<GROUP>().0;
        match weights {
            Weights::Int16(out) => {
                for (w, v) in out.as_chunks_mut::<GROUP>().0.iter_mut().zip(row) {
                    // SAFETY: each chunk holds eight values.
                    unsafe { _mm_storeu_si128(w.as_mut_ptr().cast(), int16(v, inv)) };
                }
            }
            Weights::Bytes(low, high) => {
                let (low, high) = (
                    low.as_chunks_mut::<GROUP>().0,
                    high.as_chunks_mut::<GROUP>().0,
                );
                let mask = _mm_set1_epi16(0xff);
                for ((l, h), v) in low.iter_mut().zip(high.iter_mut()).zip(row) {
                    // SAFETY: each chunk holds eight values.
                    unsafe {
                        let w = int16(v, inv);
                        let bytes = |x| _mm_packus_epi16(x, x);
                        _mm_storel_epi64(l.as_mut_ptr().cast(), bytes(_mm_and_si128(w, mask)));
                        _mm_storel_epi64(h.as_mut_ptr().cast(), bytes(_mm_srli_epi16::<8>(w)));
                    }
                }
            }
        }
        top / total / 32767.0
    }

    /// Scores of one query (`q` int8, scale `qs`) against the groups from
    /// position `start`, as many as `row` holds.
    #[target_feature(enable = "avx2,fma")]
    fn scores(
        &self,
        q: &[i8],
        qs: f32,
        keys: &[i8],
        key_scales: &[f32],
        start: u64,
        row: &mut [f32],
    ) {
        let groups = row.len() / GROUP;
        // Each quad of the query in every 64-bit lane: a 16-byte half of a
        // group's quad row holds four slots' four dimensions.
        let quads: [__m256i; HEAD_DIM / 4] = std::array::from_fn(|j| {
            let bits = q[4 * j..4 * j + 4]
                .iter()
                .enumerate()
                .fold(0u64, |b, (i, &v)| {
                    b | u64::from(i16::from(v) as u16) << (16 * i)
                });
            _mm256_set1_epi64x(bits as i64)
        });
        let order = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
        let qs = _mm256_set1_ps(qs);
        for g in 0..groups {
            let slot = ((start + (g * GROUP) as u64) % self.slots as u64) as usize;
            let group = &keys[slot * HEAD_DIM..(slot + GROUP) * HEAD_DIM];
            let (mut first, mut second) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for (j, quad) in quads.iter().enumerate() {
                // SAFETY: a group holds `HEAD_DIM / 4` runs of 32 bytes.
                let (a, b) = unsafe {
                    let at = group.as_ptr().add(32 * j);
                    (
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(at.cast())),
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(at.add(16).cast())),
                    )
                };
                first = _mm256_add_epi32(first, _mm256_madd_epi16(a, *quad));
                second = _mm256_add_epi32(second, _mm256_madd_epi16(b, *quad));
            }
            // Slots 0 to 3 and 4 to 7 as pairs of halves, summed and put in order.
            let acc = _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(first, second), order);
            // SAFETY: `slot + GROUP <= slots`, the length of `key_scales`.
            let ks = unsafe { _mm256_loadu_ps(key_scales.as_ptr().add(slot)) };
            let v = _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc), ks), qs);
            // SAFETY: `row` holds `groups · GROUP` values.
            unsafe { _mm256_storeu_ps(row.as_mut_ptr().add(g * GROUP), v) };
        }
    }

    /// [`Self::scores`] with AVX-VNNI: `q + 128`, unsigned, against the keys,
    /// and each key's sum takes the offset back.
    ///
    /// # Safety
    /// The CPU must support AVX2 and AVX-VNNI.
    #[expect(clippy::too_many_arguments, reason = "the operands of one kernel")]
    #[target_feature(enable = "avx2,fma,avxvnni")]
    unsafe fn scores_vnni(
        &self,
        q: &[i8],
        qs: f32,
        keys: &[i8],
        key_sums: &[i32],
        key_scales: &[f32],
        start: u64,
        row: &mut [f32],
    ) {
        let groups = row.len() / GROUP;
        let quads: [__m256i; HEAD_DIM / 4] = std::array::from_fn(|j| {
            let lanes = q[4 * j..4 * j + 4]
                .iter()
                .enumerate()
                .fold(0u32, |b, (i, &v)| b | u32::from(v as u8 ^ 0x80) << (8 * i));
            _mm256_set1_epi32(lanes as i32)
        });
        let qs = _mm256_set1_ps(qs);
        for g in 0..groups {
            let slot = ((start + (g * GROUP) as u64) % self.slots as u64) as usize;
            let group = &keys[slot * HEAD_DIM..(slot + GROUP) * HEAD_DIM];
            let mut acc = _mm256_setzero_si256();
            for (j, quad) in quads.iter().enumerate() {
                // SAFETY: a group holds `HEAD_DIM / 4` runs of 32 bytes.
                let k = unsafe { _mm256_loadu_si256(group.as_ptr().add(32 * j).cast()) };
                acc = _mm256_dpbusd_avx_epi32(acc, *quad, k);
            }
            // SAFETY: `slot + GROUP <= slots`, the length of `key_sums` and
            // `key_scales`.
            let (sums, ks) = unsafe {
                (
                    _mm256_loadu_si256(key_sums.as_ptr().add(slot).cast()),
                    _mm256_loadu_ps(key_scales.as_ptr().add(slot)),
                )
            };
            let acc = _mm256_sub_epi32(acc, _mm256_slli_epi32::<7>(sums));
            let v = _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc), ks), qs);
            // SAFETY: `row` holds `groups · GROUP` values.
            unsafe { _mm256_storeu_ps(row.as_mut_ptr().add(g * GROUP), v) };
        }
    }

    /// `out = Σ weight · value` over the groups from position `start`, the
    /// weights int16 of scale `ws`, in int32 runs of [`SUM_SPAN`] slots.
    #[target_feature(enable = "avx2,fma")]
    fn weighted_sum(&self, weights: &[i16], ws: f32, values: &[i8], start: u64, out: &mut [f32]) {
        let mut total = [_mm256_setzero_ps(); HEAD_DIM / 8];
        let order = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
        for run in (0..weights.len()).step_by(SUM_SPAN) {
            let end = weights.len().min(run + SUM_SPAN);
            // Half the dimensions at a time: each lane pair of an accumulator
            // holds one dimension's two halves of four slots.
            for half in 0..2 {
                let mut acc = [_mm256_setzero_si256(); HEAD_DIM / 8];
                for i in (run..end).step_by(4) {
                    let slot = ((start + i as u64) % self.slots as u64) as usize;
                    let bits = weights[i..i + 4]
                        .iter()
                        .enumerate()
                        .fold(0u64, |b, (k, &v)| b | u64::from(v as u16) << (16 * k));
                    let w = _mm256_set1_epi64x(bits as i64);
                    let quad = &values[slot * HEAD_DIM + half * 2 * HEAD_DIM..][..2 * HEAD_DIM];
                    for (d, a) in acc.iter_mut().enumerate() {
                        // SAFETY: half a quad of slots holds `HEAD_DIM / 8` runs of 16 bytes.
                        let v = unsafe {
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(quad.as_ptr().add(16 * d).cast()))
                        };
                        *a = _mm256_add_epi32(*a, _mm256_madd_epi16(v, w));
                    }
                }
                for (k, pair) in acc.as_chunks::<2>().0.iter().enumerate() {
                    let sum =
                        _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(pair[0], pair[1]), order);
                    let t = &mut total[half * HEAD_DIM / 16 + k];
                    *t = _mm256_add_ps(*t, _mm256_cvtepi32_ps(sum));
                }
            }
        }
        let ws = _mm256_set1_ps(ws);
        for (d, t) in total.iter().enumerate() {
            // SAFETY: `out` holds `HEAD_DIM` values.
            unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(8 * d), _mm256_mul_ps(*t, ws)) };
        }
    }

    /// [`Self::weighted_sum`] with AVX-VNNI, from the weights' `low` and `high`
    /// bytes: every weight is at least zero, so both are unsigned.
    ///
    /// # Safety
    /// The CPU must support AVX2 and AVX-VNNI.
    #[target_feature(enable = "avx2,fma,avxvnni")]
    unsafe fn weighted_sum_vnni(
        &self,
        low: &[u8],
        high: &[u8],
        ws: f32,
        values: &[i8],
        start: u64,
        out: &mut [f32],
    ) {
        let mut total = [_mm256_setzero_ps(); HEAD_DIM / 8];
        let four = |bytes: &[u8], i: usize| {
            _mm256_set1_epi32(i32::from_le_bytes([
                bytes[i],
                bytes[i + 1],
                bytes[i + 2],
                bytes[i + 3],
            ]))
        };
        for run in (0..low.len()).step_by(SUM_SPAN) {
            let end = low.len().min(run + SUM_SPAN);
            for half in 0..2 {
                let mut lo = [_mm256_setzero_si256(); HEAD_DIM / 16];
                let mut hi = [_mm256_setzero_si256(); HEAD_DIM / 16];
                for i in (run..end).step_by(4) {
                    let slot = ((start + i as u64) % self.slots as u64) as usize;
                    let (wl, wh) = (four(low, i), four(high, i));
                    let quad = &values[slot * HEAD_DIM + half * 2 * HEAD_DIM..][..2 * HEAD_DIM];
                    for k in 0..HEAD_DIM / 16 {
                        // SAFETY: half a quad of slots holds `HEAD_DIM / 16` runs of 32 bytes.
                        let v = unsafe { _mm256_loadu_si256(quad.as_ptr().add(32 * k).cast()) };
                        lo[k] = _mm256_dpbusd_avx_epi32(lo[k], wl, v);
                        hi[k] = _mm256_dpbusd_avx_epi32(hi[k], wh, v);
                    }
                }
                for k in 0..HEAD_DIM / 16 {
                    let sum = _mm256_add_epi32(lo[k], _mm256_slli_epi32::<8>(hi[k]));
                    let t = &mut total[half * HEAD_DIM / 16 + k];
                    *t = _mm256_add_ps(*t, _mm256_cvtepi32_ps(sum));
                }
            }
        }
        let ws = _mm256_set1_ps(ws);
        for (d, t) in total.iter().enumerate() {
            // SAFETY: `out` holds `HEAD_DIM` values.
            unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(8 * d), _mm256_mul_ps(*t, ws)) };
        }
    }
}

/// Where [`AttentionPast::softmax_weights`] writes its int16 weights: whole,
/// or as their low and high bytes for the AVX-VNNI weighted sum.
enum Weights<'a> {
    Int16(&'a mut [i16]),
    Bytes(&'a mut [u8], &'a mut [u8]),
}

/// Eight lanes folded into one value by `op`.
#[target_feature(enable = "avx2")]
fn fold(v: __m256, op: impl Fn(f32, f32) -> f32) -> f32 {
    let mut lanes = [0.0; GROUP];
    // SAFETY: `lanes` holds eight values.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), v) };
    lanes.into_iter().reduce(op).unwrap_or_default()
}

/// Eight weights of at least zero times `inv`, rounded to the nearest int16.
#[target_feature(enable = "avx2")]
fn int16(v: &[f32; GROUP], inv: __m256) -> __m128i {
    // SAFETY: `v` holds eight values.
    let n = _mm256_cvtps_epi32(_mm256_mul_ps(unsafe { _mm256_loadu_ps(v.as_ptr()) }, inv));
    _mm_packs_epi32(_mm256_castsi256_si128(n), _mm256_extracti128_si256::<1>(n))
}

/// Removes from each head of `out` its component along the same head of the
/// token's own `value`, in f32, as `exclusive` does.
pub fn exclusive(out: &mut [f32], value: &[f32]) {
    for (o, v) in out
        .as_chunks_mut::<HEAD_DIM>()
        .0
        .iter_mut()
        .zip(value.as_chunks::<HEAD_DIM>().0)
    {
        let ov: f32 = o.iter().zip(v).map(|(a, b)| a * b).sum();
        let vv: f32 = v.iter().map(|a| a * a).sum();
        let c = ov / vv.max(1e-6);
        for (a, &b) in o.iter_mut().zip(v) {
            *a -= c * b;
        }
    }
}

/// Lanes of a band's scores: the bands rounded up to whole runs of eight.
pub const BAND_LANES: usize = BANDS.next_multiple_of(GROUP);

/// Head `h` of the attention across the bands of one frame: `qkv` holds each
/// band's `[3][HEADS][HEAD_DIM]` every `stride` values, `out` receives
/// `[band][HEAD_DIM]`, and `keys`, `[HEAD_DIM][BAND_LANES]`, takes the head's
/// keys transposed, so eight bands' scores sum in eight lanes.
///
/// # Safety
/// The CPU must support AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
pub fn attention_across(qkv: &[f32], stride: usize, h: usize, out: &mut [f32], keys: &mut [f32]) {
    assert!(keys.len() >= HEAD_DIM * BAND_LANES && out.len() >= BANDS * HEAD_DIM);
    let column =
        |j: usize, part: usize| &qkv[j * stride + part * WIDTH + h * HEAD_DIM..][..HEAD_DIM];
    for j in 0..BAND_LANES {
        for d in 0..HEAD_DIM {
            keys[d * BAND_LANES + j] = if j < BANDS { column(j, 1)[d] } else { 0.0 };
        }
    }
    // Past the bands, a score of -∞ gives no weight.
    let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let padding = _mm256_cmpgt_epi32(
        lanes,
        _mm256_set1_epi32((BANDS - (BAND_LANES - GROUP) - 1) as i32),
    );
    let groups = BAND_LANES / GROUP;
    for (i, o) in out
        .as_chunks_mut::<HEAD_DIM>()
        .0
        .iter_mut()
        .take(BANDS)
        .enumerate()
    {
        let q = column(i, 0);
        let mut scores = [_mm256_setzero_ps(); BAND_LANES / GROUP];
        for (d, &qd) in q.iter().enumerate() {
            // 1/√HEAD_DIM is a power of two: scaling the query first is exact.
            let qd = _mm256_set1_ps(qd * 0.125);
            for (g, score) in scores.iter_mut().enumerate() {
                // SAFETY: `d · BAND_LANES + 8g + 8 <= keys.len()`.
                let k = unsafe { _mm256_loadu_ps(keys.as_ptr().add(d * BAND_LANES + g * GROUP)) };
                *score = _mm256_fmadd_ps(qd, k, *score);
            }
        }
        scores[groups - 1] = _mm256_blendv_ps(
            scores[groups - 1],
            _mm256_set1_ps(f32::NEG_INFINITY),
            _mm256_castsi256_ps(padding),
        );
        let peak = scores
            .iter()
            .fold(_mm256_set1_ps(f32::NEG_INFINITY), |m, &v| {
                _mm256_max_ps(m, v)
            });
        let peak = _mm256_set1_ps(fold(peak, f32::max));
        let mut total = _mm256_setzero_ps();
        let mut weights = [0.0; BAND_LANES];
        for (g, score) in scores.iter().enumerate() {
            let e = exp8_nonpositive(_mm256_sub_ps(*score, peak));
            total = _mm256_add_ps(total, e);
            // SAFETY: `weights` holds `BAND_LANES` values.
            unsafe { _mm256_storeu_ps(weights.as_mut_ptr().add(g * GROUP), e) };
        }
        let inv_total = 1.0 / fold(total, |a, b| a + b);
        let mut acc = [_mm256_setzero_ps(); HEAD_DIM / 8];
        for (j, &w) in weights.iter().take(BANDS).enumerate() {
            let w = _mm256_set1_ps(w * inv_total);
            let v = column(j, 2);
            for (k, a) in acc.iter_mut().enumerate() {
                // SAFETY: `v` holds `HEAD_DIM` values.
                *a = _mm256_fmadd_ps(w, unsafe { _mm256_loadu_ps(v.as_ptr().add(8 * k)) }, *a);
            }
        }
        for (k, a) in acc.into_iter().enumerate() {
            // SAFETY: `o` holds `HEAD_DIM` values.
            unsafe { _mm256_storeu_ps(o.as_mut_ptr().add(8 * k), a) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector(seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..WIDTH)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    /// `x` as `write` stores it: int8 per head, dequantized.
    fn stored(x: &[f32]) -> Vec<f64> {
        let mut q = [0i8; HEAD_DIM];
        x.as_chunks::<HEAD_DIM>()
            .0
            .iter()
            .flat_map(|head| {
                let scale = quantize_i8(head, &mut q);
                q.iter()
                    .map(move |&v| f64::from(v) * f64::from(scale))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// The AVX2 and AVX-VNNI products give the same bits, both summing
    /// exactly, through a turn of the ring.
    #[test]
    fn products_agree_across_kernels() {
        if !(ops::simd_levels().avx_vnni && is_x86_feature_detected!("fma")) {
            return;
        }
        let frames = 3;
        let (mut vnni, mut avx2) = (AttentionPast::new(frames), AttentionPast::new(frames));
        avx2.vnni = false;
        let mut scratch = AttendScratch::new(frames);
        let mut out = [vec![0.0; frames * WIDTH], vec![0.0; frames * WIDTH]];
        for first in (0..1500u64).step_by(frames) {
            let mut queries = Vec::new();
            for p in first..first + frames as u64 {
                let (k, v) = (vector(3 * p), vector(3 * p + 1));
                vnni.write(p, &k, &v);
                avx2.write(p, &k, &v);
                queries.extend(vector(3 * p + 2));
            }
            for (past, out) in [&vnni, &avx2].into_iter().zip(&mut out) {
                // SAFETY: the CPU has AVX2, FMA and AVX-VNNI.
                unsafe { past.attend(first, frames, &queries, out, &mut scratch) };
            }
            let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&out[0]), bits(&out[1]), "frames from {first}");
        }
    }

    // Against softmax attention in f64 over the stored keys and values, each
    // query over itself and the WINDOW - 1 positions before it, through two
    // turns of the ring, three frames a call.
    #[test]
    fn matches_windowed_attention() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let frames = 3;
        let mut past = AttentionPast::new(frames);
        let mut scratch = AttendScratch::new(frames);
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        let mut out = vec![0.0; frames * WIDTH];
        for first in (0..2600u64).step_by(frames) {
            let mut queries = Vec::new();
            for f in 0..frames as u64 {
                let p = first + f;
                let (k, v) = (vector(3 * p), vector(3 * p + 1));
                past.write(p, &k, &v);
                keys.push(stored(&k));
                values.push(stored(&v));
                queries.extend(vector(3 * p + 2));
            }
            if first % 300 != 0 && first < 2400 {
                continue;
            }
            // SAFETY: the CPU has AVX2 and FMA.
            unsafe { past.attend(first, frames, &queries, &mut out, &mut scratch) };
            for f in 0..frames {
                let p = first as usize + f;
                let window = p.saturating_sub(WINDOW - 1)..=p;
                for h in 0..HEADS {
                    let q = &queries[f * WIDTH + h * HEAD_DIM..][..HEAD_DIM];
                    let head = h * HEAD_DIM..(h + 1) * HEAD_DIM;
                    let scores: Vec<f64> = window
                        .clone()
                        .map(|s| {
                            let k = &keys[s][head.clone()];
                            q.iter()
                                .zip(k)
                                .map(|(&a, &b)| f64::from(a) * b)
                                .sum::<f64>()
                                / 8.0
                        })
                        .collect();
                    let peak = scores.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
                    let weights: Vec<f64> = scores.iter().map(|s| (s - peak).exp()).collect();
                    let total: f64 = weights.iter().sum();
                    for d in 0..HEAD_DIM {
                        let want: f64 = window
                            .clone()
                            .zip(&weights)
                            .map(|(s, w)| w / total * values[s][h * HEAD_DIM + d])
                            .sum();
                        let got = f64::from(out[f * WIDTH + h * HEAD_DIM + d]);
                        assert!(
                            (got - want).abs() < 2e-3,
                            "position {p} head {h} dim {d}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }
}
