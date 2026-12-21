//! Time attention's past: each band's keys and values of the last
//! [`WINDOW`] frames as int8 per head with an f32 scale, in a ring that also
//! holds the frames of the call being computed, so the call's queries read it
//! once together. Rotary positions are the frames' own, counted from the
//! stream's first frame; only their differences matter.
//!
//! Scores and the weighted sum are integer products: a query is int16 per head
//! against the int8 keys, and the softmax weights, scaled by each value's
//! scale, are int16 per query and head against the int8 values.

use crate::lanes::{axpy, dot};
use crate::{HEAD_DIM, HEADS, WIDTH, WINDOW};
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

/// `x` as int16 at `q` and its scale, the peak at ±32767.
fn quantize_i16(x: &[f32], q: &mut [i16]) -> f32 {
    let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let inv = if peak > 0.0 { 32767.0 / peak } else { 0.0 };
    for (o, &v) in q.iter_mut().zip(x) {
        *o = (v * inv).round() as i16;
    }
    peak / 32767.0
}

/// Buffers of one call's time attention.
pub struct AttendScratch {
    /// `[query][slot from the first group]`.
    scores: Vec<f32>,
    weights: Vec<i16>,
    query: Vec<i16>,
    span: usize,
}

impl AttendScratch {
    /// For calls of up to `frames` queries.
    pub fn new(frames: usize) -> Self {
        let span = (WINDOW + frames + 2 * GROUP).next_multiple_of(GROUP);
        Self {
            scores: vec![0.0; frames * span],
            weights: vec![0; frames * span],
            query: vec![0; frames * HEAD_DIM],
            span,
        }
    }
}

/// One band's past for one attention block.
pub struct AttentionPast {
    /// Per head, `[slot / 8][HEAD_DIM / 2][8][2]`: a group's keys dimension
    /// pair by dimension pair, so eight scores sum in eight lanes.
    keys: Vec<i8>,
    /// Per head, `[slot / 2][HEAD_DIM][2]`: two slots' values dimension by
    /// dimension, so a pair of weights multiplies them in one step.
    values: Vec<i8>,
    /// `[HEADS][slot]`.
    key_scales: Vec<f32>,
    value_scales: Vec<f32>,
    /// A multiple of [`GROUP`]: positions `8k..8k + 8` share a group.
    slots: usize,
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
            slots,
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
            let group = head + slot / GROUP * GROUP * HEAD_DIM + slot % GROUP * 2;
            for (j, pair) in q.as_chunks::<2>().0.iter().enumerate() {
                self.keys[group + j * 2 * GROUP..][..2].copy_from_slice(pair);
            }
            self.value_scales[h * self.slots + slot] =
                quantize_i8(&value[h * HEAD_DIM..(h + 1) * HEAD_DIM], &mut q);
            let pair = head + slot / 2 * 2 * HEAD_DIM + slot % 2;
            for (d, &v) in q.iter().enumerate() {
                self.values[pair + 2 * d] = v;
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
            for f in 0..frames {
                let q = &queries[f * WIDTH + h * HEAD_DIM..][..HEAD_DIM];
                let query = &mut s.query[f * HEAD_DIM..(f + 1) * HEAD_DIM];
                let qs = quantize_i16(q, query) * scale;
                let row = &mut s.scores[f * s.span..f * s.span + groups * GROUP];
                self.scores(query, qs, keys, key_scales, start, row);
                // Each query sees positions `p - WINDOW + 1 ..= p`.
                let p = first + f as u64;
                let lo = (p.saturating_sub(WINDOW as u64 - 1) - start) as usize;
                let hi = (p - start) as usize;
                let weights = &mut s.weights[f * s.span..f * s.span + groups * GROUP];
                let ws = self.softmax_weights(row, lo, hi, value_scales, start, weights);
                let o = &mut out[f * WIDTH + h * HEAD_DIM..][..HEAD_DIM];
                self.weighted_sum(weights, ws, values, start, o);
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
        weights: &mut [i16],
    ) -> f32 {
        row[..lo].fill(f32::NEG_INFINITY);
        row[hi + 1..].fill(f32::NEG_INFINITY);
        let mut peak = _mm256_set1_ps(f32::NEG_INFINITY);
        for g in row.as_chunks::<GROUP>().0 {
            // SAFETY: a chunk holds eight values.
            peak = _mm256_max_ps(peak, unsafe { _mm256_loadu_ps(g.as_ptr()) });
        }
        let mut lanes = [0.0; GROUP];
        // SAFETY: `lanes` holds eight values.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), peak) };
        let peak = _mm256_set1_ps(lanes.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)));
        let mut total = _mm256_setzero_ps();
        for g in row.as_chunks_mut::<GROUP>().0 {
            // SAFETY: a chunk holds eight values.
            unsafe {
                let e = ops::exp8(_mm256_sub_ps(_mm256_loadu_ps(g.as_ptr()), peak));
                _mm256_storeu_ps(g.as_mut_ptr(), e);
                total = _mm256_add_ps(total, e);
            }
        }
        // The masked lanes' exp of a clamped -87 is not quite zero.
        row[..lo].fill(0.0);
        row[hi + 1..].fill(0.0);
        // SAFETY: `lanes` holds eight values.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), total) };
        let inv_total = 1.0 / lanes.iter().sum::<f32>();
        let mut weight_peak = 0f32;
        for (g, chunk) in row.as_chunks_mut::<GROUP>().0.iter_mut().enumerate() {
            let slot = ((start + (g * GROUP) as u64) % self.slots as u64) as usize;
            for (v, &vs) in chunk.iter_mut().zip(&value_scales[slot..slot + GROUP]) {
                *v *= vs * inv_total;
                weight_peak = weight_peak.max(*v);
            }
        }
        let inv = if weight_peak > 0.0 {
            32767.0 / weight_peak
        } else {
            0.0
        };
        for (w, &v) in weights.iter_mut().zip(row.iter()) {
            *w = (v * inv).round() as i16;
        }
        weight_peak / 32767.0
    }

    /// Scores of one query (`q` int16, scale `qs`) against the groups from
    /// position `start`, as many as `row` holds.
    #[target_feature(enable = "avx2,fma")]
    fn scores(
        &self,
        q: &[i16],
        qs: f32,
        keys: &[i8],
        key_scales: &[f32],
        start: u64,
        row: &mut [f32],
    ) {
        let groups = row.len() / GROUP;
        let mut pairs = [_mm256_setzero_si256(); HEAD_DIM / 2];
        for (j, p) in pairs.iter_mut().enumerate() {
            *p = _mm256_set1_epi32(i32::from(q[2 * j] as u16) | (i32::from(q[2 * j + 1]) << 16));
        }
        let qs = _mm256_set1_ps(qs);
        for g in 0..groups {
            let slot = ((start + (g * GROUP) as u64) % self.slots as u64) as usize;
            let group = &keys[slot * HEAD_DIM..(slot + GROUP) * HEAD_DIM];
            let mut acc = _mm256_setzero_si256();
            for (j, p) in pairs.iter().enumerate() {
                // SAFETY: a group holds `HEAD_DIM / 2` runs of 16 bytes.
                let k = unsafe {
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(group.as_ptr().add(16 * j).cast()))
                };
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(k, *p));
            }
            // SAFETY: `slot + GROUP <= slots`, the length of `key_scales`.
            let ks = unsafe { _mm256_loadu_ps(key_scales.as_ptr().add(slot)) };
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
        for run in (0..weights.len()).step_by(SUM_SPAN) {
            let mut acc = [_mm256_setzero_si256(); HEAD_DIM / 8];
            for i in (run..weights.len().min(run + SUM_SPAN)).step_by(2) {
                let slot = ((start + i as u64) % self.slots as u64) as usize;
                let w = _mm256_set1_epi32(
                    i32::from(weights[i] as u16) | (i32::from(weights[i + 1]) << 16),
                );
                let pair = &values[slot * HEAD_DIM..(slot + 2) * HEAD_DIM];
                for (d, a) in acc.iter_mut().enumerate() {
                    // SAFETY: a pair of slots holds `HEAD_DIM / 8` runs of 16 bytes.
                    let v = unsafe {
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(pair.as_ptr().add(16 * d).cast()))
                    };
                    *a = _mm256_add_epi32(*a, _mm256_madd_epi16(v, w));
                }
            }
            for (t, a) in total.iter_mut().zip(&acc) {
                *t = _mm256_add_ps(*t, _mm256_cvtepi32_ps(*a));
            }
        }
        let ws = _mm256_set1_ps(ws);
        for (d, t) in total.iter().enumerate() {
            // SAFETY: `out` holds `HEAD_DIM` values.
            unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(8 * d), _mm256_mul_ps(*t, ws)) };
        }
    }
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

/// Head `h` of the attention across the bands of one frame: `qkv` holds each
/// band's `[3][HEADS][HEAD_DIM]` every `stride` values, `out` receives
/// `[band][HEAD_DIM]`, `scores` holds a value per band.
///
/// # Safety
/// The CPU must support AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
pub fn attention_across(qkv: &[f32], stride: usize, h: usize, out: &mut [f32], scores: &mut [f32]) {
    let bands = scores.len();
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let column =
        |j: usize, part: usize| &qkv[j * stride + part * WIDTH + h * HEAD_DIM..][..HEAD_DIM];
    for (i, o) in out
        .as_chunks_mut::<HEAD_DIM>()
        .0
        .iter_mut()
        .enumerate()
        .take(bands)
    {
        let q = column(i, 0);
        let mut peak = f32::NEG_INFINITY;
        for (j, score) in scores.iter_mut().enumerate() {
            *score = dot(q, column(j, 1)) * scale;
            peak = peak.max(*score);
        }
        let mut total = 0.0;
        for score in scores.iter_mut() {
            *score = (*score - peak).exp();
            total += *score;
        }
        o.fill(0.0);
        for (j, &p) in scores.iter().enumerate() {
            axpy(o, p / total, column(j, 2));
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
