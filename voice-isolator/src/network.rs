//! The network over the new frames of one call: band encoders, the seven
//! blocks with the state they carry from call to call (each band's attention
//! past and time-Mamba state), and the band decoders. Tokens are frame-major,
//! token `f · BANDS + b` the band `b` of the call's frame `f`.
//!
//! A call runs in phases on a [`Team`]: what each token computes alone, from
//! one block's mixing step to the next block's, is one phase of token ranges;
//! each mixing step is one phase of its own, by band for the time attention
//! and the time Mamba, by frame for the attention and the Mamba across bands.
//! The integer products of a token range share each weight load among its
//! tokens.

use crate::attention::{
    AttendScratch, AttentionPast, BAND_LANES, Rotation, attention_across, exclusive,
};
use crate::lanes::{add, exp8_cubic, gelu, layer_norm, silu8, softplus8};
use crate::weights::{Block, DualMamba, Mamba, Norm, Transformer, Weights};
use crate::{BANDS, BINS, CONV, DT_RANK, FFN, HEAD_DIM, HEADS, INNER, MAX_BAND, STATES, WIDTH};
use ops::linear::Work;
use plugin_deferred::team::Team;
use realfft::num_complex::Complex;
use std::arch::x86_64::*;
use std::ops::Range;
use std::sync::{Mutex, PoisonError};

const PROJECTED: usize = DT_RANK + 2 * STATES;
/// Values per token of the wide buffer: queries, keys and values, the
/// feed-forward's hidden layer, or both band Mambas' inputs and gates.
const WIDE: usize = 2 * FFN;
/// Token ranges are whole tiles of the int8 products.
const TOKENS_PER_TASK: usize = 6;

/// A band's time-Mamba state between calls.
struct TimeState {
    /// The last `CONV - 1` inputs of the convolution, `[CONV - 1][INNER]`,
    /// oldest first.
    tail: Vec<f32>,
    /// `[INNER / 8][STATES][8]`, as [`Mamba::decay`].
    h: Vec<f32>,
}

enum Carried {
    Attention(Vec<Mutex<AttentionPast>>),
    Mamba(Vec<Mutex<TimeState>>),
}

/// One thread's buffers.
struct ThreadScratch {
    work: Work,
    attend: AttendScratch,
    /// `[vector][WIDTH]` queries and outputs of one band's time attention, or
    /// one head's outputs across the bands.
    queries: Vec<f32>,
    attended: Vec<f32>,
    /// One head's keys across the bands, transposed.
    keys: Vec<f32>,
    /// `[vector][INNER]`: a Mamba's convolved inputs, then its outputs.
    u: Vec<f32>,
    projected: Vec<f32>,
    delta: Vec<f32>,
    h: Vec<f32>,
    tail: Vec<f32>,
    encoded: Vec<f32>,
    normed: Vec<f32>,
    hidden: Vec<f32>,
    head: Vec<f32>,
}

/// A buffer the tasks of one phase share: each writes only parts no other
/// task of the phase reads or writes.
#[derive(Clone, Copy)]
struct Shared {
    ptr: *mut f32,
    len: usize,
}

// SAFETY: the buffer outlives every phase that reaches it through `Shared`
// (`Network::run` holds it mutably borrowed throughout), and the tasks of a
// phase split it as `part` and `all` require.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

impl Shared {
    fn new(v: &mut [f32]) -> Self {
        Self {
            ptr: v.as_mut_ptr(),
            len: v.len(),
        }
    }

    /// # Safety
    /// No other task of this phase reads or writes `r`.
    #[expect(
        clippy::mut_from_ref,
        reason = "each task of a phase takes a disjoint part"
    )]
    unsafe fn part(&self, r: Range<usize>) -> &mut [f32] {
        assert!(r.start <= r.end && r.end <= self.len);
        // SAFETY: in bounds by the assert; exclusive by the caller's contract.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(r.start), r.len()) }
    }

    /// # Safety
    /// No task of this phase writes any of it.
    unsafe fn all(&self) -> &[f32] {
        // SAFETY: the whole buffer; shared by the caller's contract.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// What every task of a call reads: the weights, the call's shape and the
/// shared buffers, each `[token][width]` for its width.
#[derive(Clone, Copy)]
struct Call<'a> {
    weights: &'a Weights,
    spectra: &'a [Complex<f32>],
    frames: usize,
    position: u64,
    lookahead: usize,
    /// Each frame's.
    rotations: &'a [Rotation],
    x: Shared,
    normed: Shared,
    /// `[token][WIDE]`.
    wide: Shared,
    attended: Shared,
    /// `[token][2][INNER]`: each direction's Mamba output.
    inner: Shared,
    /// `[token][2 · WIDTH]`.
    joined: Shared,
    /// `[frame][BINS][4]`.
    raw: Shared,
}

pub struct Network {
    carried: Vec<Carried>,
    /// Frames computed since the stream began, the next frame's position.
    position: u64,
    capacity: usize,
    lookahead: usize,
    rotations: Vec<Rotation>,
    x: Vec<f32>,
    normed: Vec<f32>,
    wide: Vec<f32>,
    attended: Vec<f32>,
    inner: Vec<f32>,
    joined: Vec<f32>,
    threads: Vec<Mutex<ThreadScratch>>,
    team: Team,
    /// Whether the team may ask RTKit for the caller's priority: on no host's
    /// audio thread.
    may_block: bool,
    /// The CPUs the threads run on, the caller during each call.
    cores: Vec<usize>,
}

impl Network {
    /// A stream from its first frame, computing up to `capacity` frames per call
    /// at look-ahead index `lookahead` of [`crate::LOOKAHEADS`], on `threads`
    /// threads: the caller and `threads - 1` workers, kept together on one
    /// hardware thread of each fast core, the caller during each call. The
    /// scheduler, waking a thread near the one that woke it, would put two on the
    /// hardware threads of one core, where each runs the products at about half
    /// speed, and a token range on a slower core holds up its phase. Which core
    /// each takes is the scheduler's choice, so that a stream leaves the cores that
    /// another keeps busy. More threads than fast cores take the next CPUs of
    /// [`ops::cpus::by_speed`] too, and one alone runs anywhere.
    pub fn new(weights: &Weights, capacity: usize, lookahead: usize, threads: usize) -> Self {
        let tokens = capacity * BANDS;
        let carried = weights
            .blocks
            .iter()
            .map(|block| match block {
                Block::Attention { .. } => Carried::Attention(
                    (0..BANDS)
                        .map(|_| Mutex::new(AttentionPast::new(capacity)))
                        .collect(),
                ),
                Block::Mamba(_) => Carried::Mamba(
                    (0..BANDS)
                        .map(|_| {
                            Mutex::new(TimeState {
                                tail: vec![0.0; (CONV - 1) * INNER],
                                h: vec![0.0; STATES * INNER],
                            })
                        })
                        .collect(),
                ),
            })
            .collect();
        let vectors = tokens.max(BANDS);
        let threads = threads.max(1);
        let (mut cores, fast) = ops::cpus::by_speed();
        cores.truncate(threads.max(fast));
        let team = {
            // Started under it, the workers inherit it.
            let _kept = ops::cpus::Pinned::new(&cores);
            Team::new(threads - 1, "voice-isolator")
        };
        Self {
            carried,
            position: 0,
            capacity,
            lookahead,
            rotations: Vec::with_capacity(capacity),
            x: vec![0.0; tokens * WIDTH],
            normed: vec![0.0; tokens * WIDTH],
            wide: vec![0.0; tokens * WIDE],
            attended: vec![0.0; tokens * WIDTH],
            inner: vec![0.0; tokens * 2 * INNER],
            joined: vec![0.0; tokens * 2 * WIDTH],
            threads: (0..threads)
                .map(|_| {
                    Mutex::new(ThreadScratch {
                        work: Work::new(vectors, FFN, WIDE),
                        attend: AttendScratch::new(capacity),
                        queries: vec![0.0; BANDS.max(capacity) * WIDTH],
                        attended: vec![0.0; BANDS.max(capacity) * WIDTH],
                        keys: vec![0.0; HEAD_DIM * BAND_LANES],
                        u: vec![0.0; BANDS.max(capacity) * INNER],
                        projected: vec![0.0; BANDS.max(capacity) * PROJECTED],
                        delta: vec![0.0; BANDS.max(capacity) * INNER],
                        h: vec![0.0; STATES * INNER],
                        tail: vec![0.0; (CONV - 1) * INNER],
                        encoded: vec![0.0; 2 * MAX_BAND],
                        normed: vec![0.0; 2 * MAX_BAND.max(WIDTH)],
                        hidden: vec![0.0; WIDTH],
                        head: vec![0.0; (4 * MAX_BAND).next_multiple_of(8)],
                    })
                })
                .collect(),
            team,
            may_block: false,
            cores,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The look-ahead index the network runs at.
    pub fn lookahead(&self) -> usize {
        self.lookahead
    }

    /// Lets the team ask RTKit for the caller's priority, on a caller that is
    /// no host's audio thread.
    pub fn allow_blocking(&mut self) {
        self.may_block = true;
    }

    /// A new stream from its first frame, at look-ahead index `lookahead`. The
    /// attention pasts keep their old keys, which no query of the new stream
    /// reads: a query sees only positions the new stream has written.
    pub fn restart(&mut self, lookahead: usize) {
        self.position = 0;
        self.lookahead = lookahead;
        for carried in &mut self.carried {
            if let Carried::Mamba(states) = carried {
                for state in states {
                    let state = state.get_mut().unwrap_or_else(PoisonError::into_inner);
                    state.tail.fill(0.0);
                    state.h.fill(0.0);
                }
            }
        }
    }

    /// The recurrent state a test's injected fault poisons: the first band's
    /// time-Mamba state.
    #[cfg(test)]
    pub fn poison_point(&mut self) -> &mut [f32] {
        let states = self.carried.iter_mut().find_map(|c| match c {
            Carried::Mamba(states) => Some(states),
            Carried::Attention(_) => None,
        });
        let state = states.expect("a Mamba block")[0]
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        &mut state.h
    }

    /// Runs `spectra.len() / BINS` new frames, at most the capacity, and writes
    /// each one's decoder output, `[frame][bin][4]`, to `raw`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn run(&mut self, weights: &Weights, spectra: &[Complex<f32>], raw: &mut [f32]) {
        let _denormals = ops::DenormalGuard::new();
        let frames = spectra.len() / BINS;
        assert!((1..=self.capacity).contains(&frames) && raw.len() >= frames * BINS * 4);
        self.team.follow_caller(self.may_block);
        // Kept for the call only, so threads the caller starts later are not
        // kept there. One alone goes where the scheduler puts it.
        let _kept = (self.threads.len() > 1).then(|| ops::cpus::Pinned::new(&self.cores));
        let tokens = frames * BANDS;
        self.rotations.clear();
        self.rotations
            .extend((self.position..).take(frames).map(Rotation::at));
        let call = Call {
            weights,
            spectra,
            frames,
            position: self.position,
            lookahead: self.lookahead,
            rotations: &self.rotations,
            x: Shared::new(&mut self.x),
            normed: Shared::new(&mut self.normed),
            wide: Shared::new(&mut self.wide),
            attended: Shared::new(&mut self.attended),
            inner: Shared::new(&mut self.inner),
            joined: Shared::new(&mut self.joined),
            raw: Shared::new(raw),
        };
        let threads = &self.threads;
        let team = &mut self.team;
        // One range per thread: each streams the weights of every product, so
        // more ranges would only read them more often.
        let per_task = tokens
            .div_ceil(self.threads.len())
            .next_multiple_of(TOKENS_PER_TASK);
        let token_tasks = tokens.div_ceil(per_task);
        let range = move |task: usize| task * per_task..tokens.min((task + 1) * per_task);
        let scratch = |thread: usize| {
            threads[thread]
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        };
        let blocks = &weights.blocks;
        // SAFETY (every phase below): a `Network` runs only on a CPU with AVX2
        // and FMA, the caller's promise; a token task writes only its tokens'
        // rows, a band task only its band's, a frame task only its frame's
        // (and head's or direction's) columns, and a phase reads only what no
        // task of it writes.
        // SAFETY: as the note before the first phase says.
        team.run(token_tasks, &|task, thread| unsafe {
            let s = &mut *scratch(thread);
            encode(&call, range(task), s);
            start_block(&call, &blocks[0], range(task), s);
        });
        for (i, (block, carried)) in blocks.iter().zip(&self.carried).enumerate() {
            let next = blocks.get(i + 1);
            match (block, carried) {
                (Block::Attention { time, band }, Carried::Attention(past)) => {
                    // SAFETY: as the note before the first phase says.
                    team.run(BANDS, &|b, thread| unsafe {
                        let past = &mut *past[b].lock().unwrap_or_else(PoisonError::into_inner);
                        time_attention(&call, b, past, &mut scratch(thread));
                    });
                    // SAFETY: as the note before the first phase says.
                    team.run(token_tasks, &|task, thread| unsafe {
                        let s = &mut *scratch(thread);
                        finish_transformer(&call, time, range(task), s);
                        start_transformer(&call, band, range(task), s);
                    });
                    // SAFETY: as the note before the first phase says.
                    team.run(frames * HEADS, &|i, thread| unsafe {
                        band_attention(&call, i / HEADS, i % HEADS, &mut scratch(thread));
                    });
                    // SAFETY: as the note before the first phase says.
                    team.run(token_tasks, &|task, thread| unsafe {
                        let s = &mut *scratch(thread);
                        finish_transformer(&call, band, range(task), s);
                        start_next(&call, next, range(task), s);
                    });
                }
                (Block::Mamba(m), Carried::Mamba(states)) => {
                    // SAFETY: as the note before the first phase says.
                    team.run(BANDS, &|b, thread| unsafe {
                        let state = &mut *states[b].lock().unwrap_or_else(PoisonError::into_inner);
                        time_scan(&call, &m.time, b, state, &mut scratch(thread));
                    });
                    // SAFETY: as the note before the first phase says.
                    team.run(token_tasks, &|task, thread| unsafe {
                        let s = &mut *scratch(thread);
                        finish_time_mamba(&call, m, range(task), s);
                    });
                    // SAFETY: as the note before the first phase says.
                    team.run(frames * 2, &|i, thread| unsafe {
                        let direction = if i % 2 == 0 { &m.forward } else { &m.backward };
                        band_scan(&call, direction, i / 2, i % 2, &mut scratch(thread));
                    });
                    // SAFETY: as the note before the first phase says.
                    team.run(token_tasks, &|task, thread| unsafe {
                        let s = &mut *scratch(thread);
                        finish_band_mamba(&call, m, range(task), s);
                        start_next(&call, next, range(task), s);
                    });
                }
                _ => unreachable!("the carried state follows the blocks"),
            }
        }
        self.position += frames as u64;
    }
}

/// The rows `r` of a `[token][width]` buffer.
fn rows(r: &Range<usize>, width: usize) -> Range<usize> {
    r.start * width..r.end * width
}

/// The band tokens of `r`, embedded.
///
/// # Safety
/// No other task of the phase touches rows `r`.
#[target_feature(enable = "avx2,fma")]
unsafe fn encode(c: &Call, r: Range<usize>, s: &mut ThreadScratch) {
    let w = c.weights;
    let lookahead = &w.lookahead_embedding[c.lookahead * WIDTH..][..WIDTH];
    // SAFETY: rows `r` are this task's.
    let x = unsafe { c.x.part(rows(&r, WIDTH)) };
    for (t, x) in r.zip(x.as_chunks_mut::<WIDTH>().0) {
        let (f, b) = (t / BANDS, t % BANDS);
        let band = &w.bands[b];
        let inputs = 2 * (band.end - band.start);
        let spectrum = &c.spectra[f * BINS..(f + 1) * BINS];
        for (pair, v) in s
            .encoded
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(&spectrum[band.start..band.end])
        {
            pair[0] = v.re;
            pair[1] = v.im;
        }
        layer_norm(
            &s.encoded[..inputs],
            &band.norm.weight,
            &band.norm.bias,
            &mut s.normed[..inputs],
        );
        band.encode
            .apply(&s.normed, inputs, x, WIDTH, 1, &mut s.work);
        add(x, &w.band_embedding[b * WIDTH..(b + 1) * WIDTH]);
        add(x, lookahead);
    }
}

/// `out = LayerNorm(x)` token by token.
#[target_feature(enable = "avx2,fma")]
fn norm_rows(x: &[f32], norm: &Norm, out: &mut [f32]) {
    for (x, out) in x
        .as_chunks::<WIDTH>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<WIDTH>().0)
    {
        layer_norm(x, &norm.weight, &norm.bias, out);
    }
}

/// What a block computes token by token before its first mixing step: the
/// time attention's queries, keys and values, or the time Mamba's inputs and
/// gates.
///
/// # Safety
/// No other task of the phase touches rows `r`.
#[target_feature(enable = "avx2,fma")]
unsafe fn start_block(c: &Call, block: &Block, r: Range<usize>, s: &mut ThreadScratch) {
    match block {
        // SAFETY: as this function's.
        Block::Attention { time, .. } => unsafe { start_transformer(c, time, r, s) },
        Block::Mamba(m) => {
            // SAFETY: rows `r` are this task's.
            let (x, wide) = unsafe { (c.x.part(rows(&r, WIDTH)), c.wide.part(rows(&r, WIDE))) };
            m.time
                .in_proj
                .apply(x, WIDTH, wide, WIDE, r.len(), &mut s.work);
        }
    }
}

/// The next block's start, or the decoders after the last block.
///
/// # Safety
/// No other task of the phase touches rows `r`.
#[target_feature(enable = "avx2,fma")]
unsafe fn start_next(c: &Call, next: Option<&Block>, r: Range<usize>, s: &mut ThreadScratch) {
    // SAFETY: as this function's.
    unsafe {
        match next {
            Some(block) => start_block(c, block, r, s),
            None => decode(c, r, s),
        }
    }
}

/// `norm1` and the queries, keys and values of a transformer layer.
///
/// # Safety
/// No other task of the phase touches rows `r`.
#[target_feature(enable = "avx2,fma")]
unsafe fn start_transformer(c: &Call, layer: &Transformer, r: Range<usize>, s: &mut ThreadScratch) {
    // SAFETY: rows `r` are this task's.
    let (x, normed, wide) = unsafe {
        (
            c.x.part(rows(&r, WIDTH)),
            c.normed.part(rows(&r, WIDTH)),
            c.wide.part(rows(&r, WIDE)),
        )
    };
    norm_rows(x, &layer.norm1, normed);
    layer
        .qkv
        .apply(normed, WIDTH, wide, WIDE, r.len(), &mut s.work);
}

/// The rest of a transformer layer after its attention: the projection and
/// the feed-forward half, each added to `x`.
///
/// # Safety
/// No other task of the phase touches rows `r`.
#[target_feature(enable = "avx2,fma")]
unsafe fn finish_transformer(
    c: &Call,
    layer: &Transformer,
    r: Range<usize>,
    s: &mut ThreadScratch,
) {
    let n = r.len();
    // SAFETY: rows `r` are this task's.
    let (x, normed, wide, attended) = unsafe {
        (
            c.x.part(rows(&r, WIDTH)),
            c.normed.part(rows(&r, WIDTH)),
            c.wide.part(rows(&r, WIDE)),
            c.attended.part(rows(&r, WIDTH)),
        )
    };
    layer
        .proj
        .apply(attended, WIDTH, normed, WIDTH, n, &mut s.work);
    add(x, normed);
    norm_rows(x, &layer.norm2, normed);
    layer.ffn1.apply(normed, WIDTH, wide, WIDE, n, &mut s.work);
    for hidden in wide.as_chunks_mut::<WIDE>().0 {
        gelu(&mut hidden[..FFN]);
    }
    layer
        .ffn2
        .apply(wide, WIDE, attended, WIDTH, n, &mut s.work);
    add(x, attended);
}

/// Band `b`'s time attention over the call's frames: rotates its queries and
/// keys, stores its keys and values, and writes each frame's output, without
/// its component along the frame's own value.
///
/// # Safety
/// No other task of the phase touches band `b`'s tokens.
#[target_feature(enable = "avx2,fma")]
unsafe fn time_attention(c: &Call, b: usize, past: &mut AttentionPast, s: &mut ThreadScratch) {
    for f in 0..c.frames {
        let t = f * BANDS + b;
        let p = c.position + f as u64;
        // SAFETY: token `t` is band `b`'s.
        let qkv = unsafe { c.wide.part(t * WIDE..t * WIDE + 3 * WIDTH) };
        let (query, rest) = qkv.split_at_mut(WIDTH);
        let (key, value) = rest.split_at_mut(WIDTH);
        let rotation = &c.rotations[f];
        rotation.apply(query);
        rotation.apply(key);
        past.write(p, key, value);
        s.queries[f * WIDTH..(f + 1) * WIDTH].copy_from_slice(query);
    }
    // Every key of the call is written before any query reads: the ring holds
    // the window behind the call's first frame as well as the call itself.
    past.attend(
        c.position,
        c.frames,
        &s.queries,
        &mut s.attended,
        &mut s.attend,
    );
    for f in 0..c.frames {
        let t = f * BANDS + b;
        let out = &mut s.attended[f * WIDTH..(f + 1) * WIDTH];
        // SAFETY: token `t` is band `b`'s.
        let value = unsafe { c.wide.part(t * WIDE + 2 * WIDTH..t * WIDE + 3 * WIDTH) };
        exclusive(out, value);
        // SAFETY: token `t` is band `b`'s.
        unsafe { c.attended.part(t * WIDTH..(t + 1) * WIDTH) }.copy_from_slice(out);
    }
}

/// Head `h` of the attention across the bands of frame `f`.
///
/// # Safety
/// No other task of the phase touches head `h` of frame `f`.
#[target_feature(enable = "avx2,fma")]
unsafe fn band_attention(c: &Call, f: usize, h: usize, s: &mut ThreadScratch) {
    // SAFETY: no task writes the queries, keys and values now.
    let wide = unsafe { &c.wide.all()[f * BANDS * WIDE..(f + 1) * BANDS * WIDE] };
    let out = &mut s.attended[..BANDS * HEAD_DIM];
    attention_across(wide, WIDE, h, out, &mut s.keys);
    for (i, head) in out.as_chunks::<HEAD_DIM>().0.iter().enumerate() {
        let t = f * BANDS + i;
        let at = t * WIDTH + h * HEAD_DIM;
        // SAFETY: head `h` of frame `f` is this task's.
        unsafe { c.attended.part(at..at + HEAD_DIM) }.copy_from_slice(head);
    }
}

/// One step of a Mamba's convolution, `out = bias + Σ weight[j] · history[j]`
/// over the last `CONV` inputs, the newest `u`, then SiLU.
#[target_feature(enable = "avx2,fma")]
fn convolve(m: &Mamba, tail: &[f32], u: &[f32], out: &mut [f32]) {
    assert!(tail.len() >= (CONV - 1) * INNER && u.len() >= INNER && out.len() >= INNER);
    for c in (0..INNER).step_by(8) {
        // SAFETY: `c + 8 <= INNER`; `conv_weight` holds `CONV` rows of `INNER`,
        // `conv_bias` one, and the slices what the assert says.
        unsafe {
            let tap = |j: usize| _mm256_loadu_ps(m.conv_weight.as_ptr().add(j * INNER + c));
            let mut v = _mm256_fmadd_ps(
                tap(CONV - 1),
                _mm256_loadu_ps(u.as_ptr().add(c)),
                _mm256_loadu_ps(m.conv_bias.as_ptr().add(c)),
            );
            for j in 0..CONV - 1 {
                v = _mm256_fmadd_ps(tap(j), _mm256_loadu_ps(tail.as_ptr().add(j * INNER + c)), v);
            }
            _mm256_storeu_ps(out.as_mut_ptr().add(c), silu8(v));
        }
    }
}

/// `tail` moves on by one input, `u`.
fn shift_tail(tail: &mut [f32], u: &[f32]) {
    tail.copy_within(INNER.., 0);
    tail[(CONV - 2) * INNER..].copy_from_slice(&u[..INNER]);
}

/// The step sizes `softplus(dt_proj · dt + bias)` of `tokens` tokens, each
/// `dt` the first `DT_RANK` values of its row of `projected`, into `delta`,
/// `[token][INNER]`; a run of 32 channels keeps its weights in cache across
/// the tokens.
#[target_feature(enable = "avx2,fma")]
fn steps(m: &Mamba, projected: &[f32], tokens: usize, delta: &mut [f32]) {
    assert!(projected.len() >= tokens * PROJECTED && delta.len() >= tokens * INNER);
    for c0 in (0..INNER).step_by(32) {
        for t in 0..tokens {
            let dt = &projected[t * PROJECTED..t * PROJECTED + DT_RANK];
            // SAFETY: `c0 + 32 <= INNER`; `dt_bias` holds `INNER` values,
            // `dt_weight` `DT_RANK` of each channel, and `delta` `tokens` rows.
            unsafe {
                let mut acc: [__m256; 4] =
                    std::array::from_fn(|k| _mm256_loadu_ps(m.dt_bias.as_ptr().add(c0 + 8 * k)));
                for (j, &d) in dt.iter().enumerate() {
                    let d = _mm256_set1_ps(d);
                    let row = m.dt_weight.as_ptr().add(c0 * DT_RANK + j * 32);
                    for (k, a) in acc.iter_mut().enumerate() {
                        *a = _mm256_fmadd_ps(d, _mm256_loadu_ps(row.add(8 * k)), *a);
                    }
                }
                for (k, a) in acc.into_iter().enumerate() {
                    _mm256_storeu_ps(delta.as_mut_ptr().add(t * INNER + c0 + 8 * k), softplus8(a));
                }
            }
        }
    }
}

/// One step of the selective scan for one token:
/// `h = exp(δ·A) h + δ·u·B`, `y = (C·h + D·u) · silu(z)`, written over `u`.
/// Two runs of eight channels go through the states together, so their
/// chains overlap.
#[target_feature(enable = "avx2,fma")]
fn scan(m: &Mamba, h: &mut [f32], delta: &[f32], bc: &[f32], u: &mut [f32], z: &[f32]) {
    let (b, c) = bc.split_at(STATES);
    assert!(
        h.len() >= STATES * INNER && delta.len() >= INNER && u.len() >= INNER && z.len() >= INNER
    );
    for c0 in (0..INNER).step_by(16) {
        // SAFETY: `c0 + 16 <= INNER`, which every slice read here holds, and `h`
        // and `decay` hold `STATES` values of each channel.
        unsafe {
            let lanes = |k: usize| c0 + 8 * k;
            let d: [__m256; 2] =
                std::array::from_fn(|k| _mm256_loadu_ps(delta.as_ptr().add(lanes(k))));
            let x: [__m256; 2] = std::array::from_fn(|k| _mm256_loadu_ps(u.as_ptr().add(lanes(k))));
            let du: [__m256; 2] = std::array::from_fn(|k| _mm256_mul_ps(d[k], x[k]));
            let mut y: [__m256; 2] = std::array::from_fn(|k| {
                _mm256_mul_ps(_mm256_loadu_ps(m.skip.as_ptr().add(lanes(k))), x[k])
            });
            for n in 0..STATES {
                let bn = _mm256_set1_ps(b[n]);
                let cn = _mm256_set1_ps(c[n]);
                for k in 0..2 {
                    let at = lanes(k) * STATES + n * 8;
                    let decay = exp8_cubic(_mm256_mul_ps(
                        d[k],
                        _mm256_loadu_ps(m.decay.as_ptr().add(at)),
                    ));
                    let hn = _mm256_fmadd_ps(
                        decay,
                        _mm256_loadu_ps(h.as_ptr().add(at)),
                        _mm256_mul_ps(du[k], bn),
                    );
                    _mm256_storeu_ps(h.as_mut_ptr().add(at), hn);
                    y[k] = _mm256_fmadd_ps(hn, cn, y[k]);
                }
            }
            for (k, y) in y.into_iter().enumerate() {
                let gate = silu8(_mm256_loadu_ps(z.as_ptr().add(lanes(k))));
                _mm256_storeu_ps(u.as_mut_ptr().add(lanes(k)), _mm256_mul_ps(y, gate));
            }
        }
    }
}

/// Band `b`'s time Mamba over the call's frames, from the state it carries,
/// into the forward half of its tokens' `inner`.
///
/// # Safety
/// No other task of the phase touches band `b`'s tokens.
#[target_feature(enable = "avx2,fma")]
unsafe fn time_scan(c: &Call, m: &Mamba, b: usize, state: &mut TimeState, s: &mut ThreadScratch) {
    let frames = c.frames;
    // SAFETY: no task writes the inputs and gates now.
    let wide = unsafe { c.wide.all() };
    for f in 0..frames {
        let t = f * BANDS + b;
        let u = &wide[t * WIDE..t * WIDE + INNER];
        convolve(m, &state.tail, u, &mut s.u[f * INNER..(f + 1) * INNER]);
        shift_tail(&mut state.tail, u);
    }
    m.x_proj.apply(
        &s.u,
        INNER,
        &mut s.projected,
        PROJECTED,
        frames,
        &mut s.work,
    );
    steps(m, &s.projected, frames, &mut s.delta);
    for f in 0..frames {
        let t = f * BANDS + b;
        let u = &mut s.u[f * INNER..(f + 1) * INNER];
        scan(
            m,
            &mut state.h,
            &s.delta[f * INNER..(f + 1) * INNER],
            &s.projected[f * PROJECTED + DT_RANK..(f + 1) * PROJECTED],
            u,
            &wide[t * WIDE + INNER..t * WIDE + 2 * INNER],
        );
        // SAFETY: token `t` is band `b`'s.
        unsafe { c.inner.part(t * 2 * INNER..t * 2 * INNER + INNER) }.copy_from_slice(u);
    }
}

/// The time Mamba's projection, added to `x` through its norm, and both band
/// Mambas' inputs and gates.
///
/// # Safety
/// No other task of the phase touches rows `r`.
#[target_feature(enable = "avx2,fma")]
unsafe fn finish_time_mamba(c: &Call, m: &DualMamba, r: Range<usize>, s: &mut ThreadScratch) {
    let n = r.len();
    // SAFETY: rows `r` are this task's.
    let (x, normed, wide, attended, inner) = unsafe {
        (
            c.x.part(rows(&r, WIDTH)),
            c.normed.part(rows(&r, WIDTH)),
            c.wide.part(rows(&r, WIDE)),
            c.attended.part(rows(&r, WIDTH)),
            c.inner.part(rows(&r, 2 * INNER)),
        )
    };
    m.time
        .out_proj
        .apply(inner, 2 * INNER, attended, WIDTH, n, &mut s.work);
    add(attended, x);
    m.time_out
        .apply(attended, WIDTH, normed, WIDTH, n, &mut s.work);
    norm_rows(normed, &m.time_norm, attended);
    add(x, attended);
    m.forward
        .in_proj
        .apply(x, WIDTH, wide, WIDE, n, &mut s.work);
    m.backward
        .in_proj
        .apply(x, WIDTH, &mut wide[2 * INNER..], WIDE, n, &mut s.work);
}

/// One direction of the Mamba across the bands of frame `f`, from a zero
/// state: band order forward (`side` 0), reversed backward (1), into that
/// side of the frame's tokens' `inner`.
///
/// # Safety
/// No other task of the phase touches side `side` of frame `f`.
#[target_feature(enable = "avx2,fma")]
unsafe fn band_scan(c: &Call, m: &Mamba, f: usize, side: usize, s: &mut ThreadScratch) {
    // SAFETY: no task writes the inputs and gates now.
    let wide = unsafe { &c.wide.all()[f * BANDS * WIDE..(f + 1) * BANDS * WIDE] };
    let order = |i: usize| if side == 0 { i } else { BANDS - 1 - i };
    s.tail.fill(0.0);
    for i in 0..BANDS {
        let b = order(i);
        let u = &wide[b * WIDE + side * 2 * INNER..][..INNER];
        convolve(m, &s.tail, u, &mut s.u[b * INNER..(b + 1) * INNER]);
        shift_tail(&mut s.tail, u);
    }
    m.x_proj
        .apply(&s.u, INNER, &mut s.projected, PROJECTED, BANDS, &mut s.work);
    steps(m, &s.projected, BANDS, &mut s.delta);
    s.h.fill(0.0);
    for i in 0..BANDS {
        let b = order(i);
        let u = &mut s.u[b * INNER..(b + 1) * INNER];
        scan(
            m,
            &mut s.h,
            &s.delta[b * INNER..(b + 1) * INNER],
            &s.projected[b * PROJECTED + DT_RANK..(b + 1) * PROJECTED],
            u,
            &wide[b * WIDE + side * 2 * INNER + INNER..][..INNER],
        );
        let t = f * BANDS + b;
        let at = t * 2 * INNER + side * INNER;
        // SAFETY: side `side` of frame `f` is this task's.
        unsafe { c.inner.part(at..at + INNER) }.copy_from_slice(u);
    }
}

/// Both band Mambas' projections, each added to `x`, joined, projected and
/// added to `x` through their norm.
///
/// # Safety
/// No other task of the phase touches rows `r`.
#[target_feature(enable = "avx2,fma")]
unsafe fn finish_band_mamba(c: &Call, m: &DualMamba, r: Range<usize>, s: &mut ThreadScratch) {
    let n = r.len();
    // SAFETY: rows `r` are this task's.
    let (x, normed, attended, inner, joined) = unsafe {
        (
            c.x.part(rows(&r, WIDTH)),
            c.normed.part(rows(&r, WIDTH)),
            c.attended.part(rows(&r, WIDTH)),
            c.inner.part(rows(&r, 2 * INNER)),
            c.joined.part(rows(&r, 2 * WIDTH)),
        )
    };
    m.forward
        .out_proj
        .apply(inner, 2 * INNER, joined, 2 * WIDTH, n, &mut s.work);
    m.backward.out_proj.apply(
        &inner[INNER..],
        2 * INNER,
        &mut joined[WIDTH..],
        2 * WIDTH,
        n,
        &mut s.work,
    );
    for (pair, x) in joined
        .as_chunks_mut::<{ 2 * WIDTH }>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<WIDTH>().0)
    {
        add(&mut pair[..WIDTH], x);
        add(&mut pair[WIDTH..], x);
    }
    m.band_out
        .apply(joined, 2 * WIDTH, normed, WIDTH, n, &mut s.work);
    norm_rows(normed, &m.band_norm, attended);
    add(x, attended);
}

/// The band decoders of tokens `r`, into their bins of `raw`.
///
/// # Safety
/// No other task of the phase touches rows `r`.
#[target_feature(enable = "avx2,fma")]
unsafe fn decode(c: &Call, r: Range<usize>, s: &mut ThreadScratch) {
    let w = c.weights;
    // SAFETY: rows `r` are this task's.
    let x = unsafe { c.x.part(rows(&r, WIDTH)) };
    for (t, x) in r.zip(x.as_chunks_mut::<WIDTH>().0) {
        let (f, b) = (t / BANDS, t % BANDS);
        let band = &w.bands[b];
        let bins = band.end - band.start;
        for ((v, scale), shift) in x.iter_mut().zip(&w.decoder_scale).zip(&w.decoder_shift) {
            *v = *v * scale + shift;
        }
        let normed = &mut s.normed[..WIDTH];
        layer_norm(x, &band.head_norm.weight, &band.head_norm.bias, normed);
        let [hidden, outputs] = &w.heads[b];
        hidden.apply(normed, WIDTH, &mut s.hidden, WIDTH, 1, &mut s.work);
        gelu(&mut s.hidden);
        let rows_p = (4 * bins).next_multiple_of(8);
        outputs.apply(
            &s.hidden,
            WIDTH,
            &mut s.head[..rows_p],
            rows_p,
            1,
            &mut s.work,
        );
        let at = (f * BINS + band.start) * 4;
        // SAFETY: token `t`'s bins are its own.
        unsafe { c.raw.part(at..at + 4 * bins) }.copy_from_slice(&s.head[..4 * bins]);
    }
}
