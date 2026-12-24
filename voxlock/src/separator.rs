//! The separator, a batch of 512-sample frames at a time: STFT,
//! time-frequency map of the mixture against the voice sample, per-band features
//! and cross-attention to the speaker, six blocks of a time LSTM per band and a
//! BiLSTM across the bands, the per-band mask estimator and the windowed inverse
//! STFT. Only the time LSTMs carry state from frame to frame, so every product
//! but their recurrent one takes all bands of all frames as one batch.

use crate::enroll::{SAMPLE_FRAMES, SPK_FRAMES, Voice};
use crate::math::{exp_neg, layer_norm, mean_var, normalize, sigmoid, sigmoids, softmax, tanh_all};
use crate::placement::Placement;
use crate::presence::Presence;
use crate::{BAND_WIDTHS, BANDS, BLOCKS, FEAT, GAIN, HEADS, HIDDEN, HOP, Model, N_FFT, N_FREQ};
use ops::linear::{Int8, Linear, Work};
use ops::safetensors::Tensors;
use plugin_deferred::team::{caller_priority, futex_wait, futex_wake, share_priority};
use plugin_guard::no_unwind;
use realfft::num_complex::Complex;
use std::arch::x86_64::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Frames per call of [`Separator::frames`] for live audio.
pub const MAX_FRAMES: usize = 6;
const DH: usize = FEAT / HEADS;
const GATES: usize = 4 * HIDDEN;
const MASK_HIDDEN: usize = 512;
const MAX_BAND: usize = 64;

/// One LSTM layer in PyTorch gate order i, f, g, o; `ih` carries both biases.
struct Lstm {
    ih: Linear,
    hh: Linear,
}

struct Band {
    start: usize,
    width: usize,
    norm_g: Vec<f32>,
    norm_b: Vec<f32>,
    input: Linear,
    mask_g: Vec<f32>,
    mask_b: Vec<f32>,
    mask1: Linear,
    mask2: Linear,
    mask3: Linear,
}

struct Block {
    time_g: Vec<f32>,
    time_b: Vec<f32>,
    time: Lstm,
    time_proj: Linear,
    band_g: Vec<f32>,
    band_b: Vec<f32>,
    forward: Lstm,
    backward: Lstm,
    band_proj: Linear,
}

pub(crate) struct Weights {
    bands: Vec<Band>,
    query: Linear,
    /// The attention output projection fused with the speaker fusion layer.
    fuse: Linear,
    blocks: Vec<Block>,
}

/// Whether the layer of matrix `name` takes its input rotated: the time LSTMs, the
/// projections and the masker, whose activations' peaks 8 bits do not hold
/// otherwise. The band BiLSTM's need no rotation, and the subbands' widths allow
/// none.
pub(crate) fn rotated(name: &str) -> bool {
    [
        ".band_rnn.rnn.",
        ".band_rnn.proj.",
        ".band_comm.proj.",
        ".band_masker.",
    ]
    .iter()
    .any(|part| name.contains(part))
}

/// The layer of the matrix `name`: rotated with uint8 activations if [`rotated`]
/// says so, else with uint8 or int16 ones.
fn layer(
    t: &Tensors,
    name: &str,
    shape: &[usize],
    bias: Vec<f32>,
    uint8: bool,
) -> Result<Linear, String> {
    Ok(if rotated(name) {
        Linear::rotated_uint8(&t.int8_rotated(name, shape)?, bias)
    } else {
        Linear::new(&t.int8(name, shape)?, bias, uint8)
    })
}

/// The linear layer `name`, its weight shaped `[rows, cols]` or `[rows, cols, 1]`.
fn linear(t: &Tensors, name: &str, shape: &[usize]) -> Result<Linear, String> {
    let b = t.get(&format!("{name}.bias"), &shape[..1])?;
    layer(t, &format!("{name}.weight"), shape, b, false)
}

impl Lstm {
    fn load(t: &Tensors, rnn: &str, suffix: &str) -> Result<Self, String> {
        let b_ih = t.get(&format!("{rnn}.bias_ih_l0{suffix}"), &[GATES])?;
        let b_hh = t.get(&format!("{rnn}.bias_hh_l0{suffix}"), &[GATES])?;
        let b = b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect();
        let (ih, hh) = (
            format!("{rnn}.weight_ih_l0{suffix}"),
            format!("{rnn}.weight_hh_l0{suffix}"),
        );
        Ok(Self {
            ih: layer(t, &ih, &[GATES, FEAT], b, true)?,
            hh: layer(t, &hh, &[GATES, HIDDEN], Vec::new(), true)?,
        })
    }
}

impl Weights {
    pub fn load(t: &Tensors) -> Result<Self, String> {
        let mut bands = Vec::with_capacity(BANDS);
        let mut start = 0;
        for (i, &width) in BAND_WIDTHS.iter().enumerate() {
            let sub = format!("sep_model.subband_norm.BN.{i}");
            let mask = format!("sep_model.band_masker.mask.{i}");
            bands.push(Band {
                start,
                width,
                norm_g: t.get(&format!("{sub}.0.weight"), &[3 * width])?,
                norm_b: t.get(&format!("{sub}.0.bias"), &[3 * width])?,
                input: linear(t, &format!("{sub}.1"), &[FEAT, 3 * width, 1])?,
                mask_g: t.get(&format!("{mask}.0.weight"), &[FEAT])?,
                mask_b: t.get(&format!("{mask}.0.bias"), &[FEAT])?,
                mask1: linear(t, &format!("{mask}.1"), &[MASK_HIDDEN, FEAT, 1])?,
                mask2: linear(t, &format!("{mask}.3"), &[MASK_HIDDEN, MASK_HIDDEN, 1])?,
                mask3: linear(t, &format!("{mask}.5"), &[4 * width, MASK_HIDDEN, 1])?,
            });
            start += width;
        }

        let ctx = "spk_ft.context";
        let in_w = t.get(
            &format!("{ctx}.attenFuse.multihead_attn.in_proj_weight"),
            &[3 * FEAT, FEAT],
        )?;
        let in_b = t.get(
            &format!("{ctx}.attenFuse.multihead_attn.in_proj_bias"),
            &[3 * FEAT],
        )?;
        // The 1/sqrt(d_h) of the attention scores, folded into the query.
        let inv = 1.0 / (DH as f32).sqrt();
        let scaled: Vec<f32> = in_w[..FEAT * FEAT].iter().map(|v| v * inv).collect();
        let query = Linear::new(
            &Int8::quantize(&scaled, FEAT, FEAT),
            in_b[..FEAT].iter().map(|v| v * inv).collect(),
            false,
        );
        let out_w = t.get(
            &format!("{ctx}.attenFuse.multihead_attn.out_proj.weight"),
            &[FEAT, FEAT],
        )?;
        let out_b = t.get(
            &format!("{ctx}.attenFuse.multihead_attn.out_proj.bias"),
            &[FEAT],
        )?;
        let fc_w = t.get(
            &format!("{ctx}.fusionLayer.fc.linear.weight"),
            &[FEAT, FEAT],
        )?;
        let fc_b = t.get(&format!("{ctx}.fusionLayer.fc.linear.bias"), &[FEAT])?;
        let mut fuse_w = vec![0.0; FEAT * FEAT];
        let mut fuse_b = vec![0.0; FEAT];
        for r in 0..FEAT {
            for c in 0..FEAT {
                let sum: f64 = (0..FEAT)
                    .map(|k| f64::from(fc_w[r * FEAT + k]) * f64::from(out_w[k * FEAT + c]))
                    .sum();
                fuse_w[r * FEAT + c] = sum as f32;
            }
            let sum: f64 = (0..FEAT)
                .map(|k| f64::from(fc_w[r * FEAT + k]) * f64::from(out_b[k]))
                .sum();
            fuse_b[r] = (sum + f64::from(fc_b[r])) as f32;
        }

        let mut blocks = Vec::with_capacity(BLOCKS);
        for j in 0..BLOCKS {
            let p = format!("sep_model.separator.separation.{j}");
            blocks.push(Block {
                time_g: t.get(&format!("{p}.band_rnn.norm.weight"), &[FEAT])?,
                time_b: t.get(&format!("{p}.band_rnn.norm.bias"), &[FEAT])?,
                time: Lstm::load(t, &format!("{p}.band_rnn.rnn"), "")?,
                time_proj: linear(t, &format!("{p}.band_rnn.proj"), &[FEAT, HIDDEN])?,
                band_g: t.get(&format!("{p}.band_comm.norm.weight"), &[FEAT])?,
                band_b: t.get(&format!("{p}.band_comm.norm.bias"), &[FEAT])?,
                forward: Lstm::load(t, &format!("{p}.band_comm.rnn"), "")?,
                backward: Lstm::load(t, &format!("{p}.band_comm.rnn"), "_reverse")?,
                band_proj: linear(t, &format!("{p}.band_comm.proj"), &[FEAT, 2 * HIDDEN])?,
            });
        }
        Ok(Self {
            bands,
            query,
            fuse: Linear::new(&Int8::quantize(&fuse_w, FEAT, FEAT), fuse_b, false),
            blocks,
        })
    }
}

/// One LSTM step of one vector: `g` holds its input products with both biases,
/// `r` its recurrent ones.
#[target_feature(enable = "avx2,fma")]
fn cell(g: &[f32], r: &[f32], h: &mut [f32], c: &mut [f32]) {
    let (g, r) = (&g[..GATES], &r[..GATES]);
    let (h, c) = (&mut h[..HIDDEN], &mut c[..HIDDEN]);
    let (one, two) = (_mm256_set1_ps(1.0), _mm256_set1_ps(2.0));
    for j in (0..HIDDEN).step_by(8) {
        // SAFETY: `j + 8 <= HIDDEN`, so every load and store stays inside the
        // `GATES` and `HIDDEN` slices above.
        unsafe {
            let gp = g.as_ptr().add(j);
            let rp = r.as_ptr().add(j);
            let gate = [0, 1, 2, 3].map(|k| {
                _mm256_add_ps(
                    _mm256_loadu_ps(gp.add(k * HIDDEN)),
                    _mm256_loadu_ps(rp.add(k * HIDDEN)),
                )
            });
            let (i, f) = sigmoids(gate[0], gate[1]);
            // tanh(x) = 2 sigmoid(2x) - 1
            let (u, o) = sigmoids(_mm256_add_ps(gate[2], gate[2]), gate[3]);
            let u = _mm256_fmsub_ps(u, two, one);
            let cn = _mm256_fmadd_ps(f, _mm256_loadu_ps(c.as_ptr().add(j)), _mm256_mul_ps(i, u));
            _mm256_storeu_ps(c.as_mut_ptr().add(j), cn);
            // tanh(c) = (1 - e) / (1 + e) with e = exp(-2c)
            let e = exp_neg(_mm256_add_ps(cn, cn));
            let up = _mm256_mul_ps(o, _mm256_sub_ps(one, e));
            _mm256_storeu_ps(
                h.as_mut_ptr().add(j),
                _mm256_div_ps(up, _mm256_add_ps(one, e)),
            );
        }
    }
}

/// The int32 lane `vpmaddwd` takes `x` and `y` from.
fn pair(x: i16, y: i16) -> i32 {
    i32::from(x as u16) | (i32::from(y) << 16)
}

/// One head's attention from query `q` over the voice sample's frames into
/// `out`, in exact int32 sums: the query and then the softmax weights become
/// int16, scaled so that no sum over keys or values of at most 16383 leaves i32.
#[target_feature(enable = "avx2,fma")]
fn attend(q: &[f32], voice: &Voice, head: usize, scores: &mut [f32], out: &mut [f32]) {
    /// Bound of a sum of int16 weights, `SUM_TOP · 16383 < 2³¹` with room for
    /// the rounding of each.
    const SUM_TOP: f32 = 130_000.0;
    let k = &voice.k[head * DH * SPK_FRAMES..(head + 1) * DH * SPK_FRAMES];
    let v = &voice.v[head * SPK_FRAMES * DH..(head + 1) * SPK_FRAMES * DH];
    let v_scale = &voice.v_scale[head * SPK_FRAMES..(head + 1) * SPK_FRAMES];
    let a: [f32; DH] = std::array::from_fn(|d| q[d] * voice.k_scale[head * DH + d]);
    let (sum, top) = a
        .iter()
        .fold((0f32, 0f32), |(s, m), v| (s + v.abs(), m.max(v.abs())));
    let up = if top > 0.0 {
        (SUM_TOP / sum).min(32767.0 / top)
    } else {
        1.0
    };
    let a = a.map(|v| (v * up).round_ties_even() as i16);
    let att = &mut scores[..SPK_FRAMES];
    let down = _mm256_set1_ps(1.0 / up);
    let mut t0 = 0;
    while t0 + 8 <= SPK_FRAMES {
        let c = if t0 + 64 <= SPK_FRAMES { 8 } else { 1 };
        let mut acc = [_mm256_setzero_si256(); 8];
        for d in 0..DH / 2 {
            let ad = _mm256_set1_epi32(pair(a[2 * d], a[2 * d + 1]));
            let row = &k[2 * (d * SPK_FRAMES + t0)..][..16 * c];
            for j in 0..c {
                // SAFETY: `row` holds `16·c` values.
                let kv = unsafe { _mm256_loadu_si256(row.as_ptr().add(16 * j).cast()) };
                acc[j] = _mm256_add_epi32(acc[j], _mm256_madd_epi16(ad, kv));
            }
        }
        for j in 0..c {
            let s = _mm256_mul_ps(_mm256_cvtepi32_ps(acc[j]), down);
            // SAFETY: `t0 + 8·c <= SPK_FRAMES`.
            unsafe { _mm256_storeu_ps(att.as_mut_ptr().add(t0 + 8 * j), s) };
        }
        t0 += 8 * c;
    }
    for t in t0..SPK_FRAMES {
        let sum: i32 = (0..DH)
            .map(|d| i32::from(a[d]) * i32::from(k[2 * (d / 2 * SPK_FRAMES + t) + d % 2]))
            .sum();
        att[t] = sum as f32 * (1.0 / up);
    }
    softmax(att);
    let mut sum = 0f32;
    for (p, scale) in att.iter_mut().zip(v_scale) {
        *p *= scale;
        sum += *p;
    }
    // The weights are positive: one of them is at most their sum.
    let up = 32000.0 / sum;
    let mut acc = [_mm256_setzero_si256(); DH / 8];
    for t in 0..SPK_FRAMES / 2 {
        let p = [att[2 * t], att[2 * t + 1]].map(|p| (p * up).round_ties_even() as i16);
        if p == [0, 0] {
            continue;
        }
        let p = _mm256_set1_epi32(pair(p[0], p[1]));
        let row = &v[2 * t * DH..][..2 * DH];
        for j in 0..DH / 8 {
            // SAFETY: `row` holds `2·DH` values.
            let vv = unsafe { _mm256_loadu_si256(row.as_ptr().add(16 * j).cast()) };
            acc[j] = _mm256_add_epi32(acc[j], _mm256_madd_epi16(p, vv));
        }
    }
    let down = _mm256_set1_ps(1.0 / up);
    for j in 0..DH / 8 {
        let o = &mut out[8 * j..][..8];
        // SAFETY: `o` holds 8 values.
        unsafe {
            _mm256_storeu_ps(
                o.as_mut_ptr(),
                _mm256_mul_ps(_mm256_cvtepi32_ps(acc[j]), down),
            )
        };
    }
}

/// The scratch buffers of one thread.
struct Scratch {
    work: Work,
    signal: Vec<f32>,
    fft_scratch: Vec<Complex<f32>>,
    ifft_scratch: Vec<Complex<f32>>,
    mag: Vec<f32>,
    scores: Vec<f32>,
    band_in: Vec<f32>,
    normed: Vec<f32>,
    query: Vec<f32>,
    attended: Vec<f32>,
    proj: Vec<f32>,
    gates: Vec<f32>,
    /// Recurrent products of the bands of one frame, or of the frames of one band.
    recurrent: Vec<f32>,
    /// Band BiLSTM state, `[frame][hidden]`.
    hb: Vec<f32>,
    cb: Vec<f32>,
    /// Masker activations, `[frame][..]`.
    hidden: Vec<f32>,
    hidden2: Vec<f32>,
    mask: Vec<f32>,
}

impl Scratch {
    /// Buffers for calls of up to `frames` frames.
    fn new(model: &Model, frames: usize) -> Self {
        let vectors = frames * BANDS;
        Self {
            work: Work::new(vectors, 1024, 1024),
            signal: vec![0.0; N_FFT],
            fft_scratch: model.fft.forward.make_scratch_vec(),
            ifft_scratch: model.fft.inverse.make_scratch_vec(),
            mag: vec![0.0; N_FREQ],
            scores: vec![0.0; SAMPLE_FRAMES.max(SPK_FRAMES)],
            band_in: vec![0.0; 3 * MAX_BAND],
            normed: vec![0.0; vectors * FEAT],
            query: vec![0.0; vectors * FEAT],
            attended: vec![0.0; vectors * FEAT],
            proj: vec![0.0; vectors * FEAT],
            gates: vec![0.0; vectors * GATES],
            recurrent: vec![0.0; BANDS.max(frames) * GATES],
            hb: vec![0.0; frames * HIDDEN],
            cb: vec![0.0; frames * HIDDEN],
            hidden: vec![0.0; frames * MASK_HIDDEN],
            hidden2: vec![0.0; frames * MASK_HIDDEN],
            mask: vec![0.0; frames * 4 * MAX_BAND],
        }
    }
}

/// A buffer both threads use during one call. A part one task writes, no other
/// task of its phase reads or writes.
#[derive(Clone, Copy)]
struct Plane<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> Plane<T> {
    fn new(v: &mut [T]) -> Self {
        Self {
            ptr: v.as_mut_ptr(),
            len: v.len(),
        }
    }

    /// # Safety
    /// No other task of this phase touches `r`.
    #[expect(
        clippy::mut_from_ref,
        reason = "each task of a phase takes a disjoint range, as the caller guarantees"
    )]
    unsafe fn part(&self, r: std::ops::Range<usize>) -> &mut [T] {
        assert!(r.start <= r.end && r.end <= self.len);
        // SAFETY: in bounds by the assert; exclusive by the caller's contract.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(r.start), r.len()) }
    }

    /// # Safety
    /// No task of this phase writes any of it.
    unsafe fn all(&self) -> &[T] {
        // SAFETY: the whole buffer; shared by the caller's contract.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// One call of [`Separator::frames`], on the calling thread's stack until the
/// worker reports `done`.
struct Job<'a> {
    model: &'a Model,
    voice: &'a Voice,
    wav: &'a [f32],
    k: usize,
    out: Plane<f32>,
    /// Band features, `[band][frame][128]`: vector `v = band · k + frame`, the
    /// index of every per-vector buffer.
    x: Plane<f32>,
    /// `[frame][frequency]`.
    spec: Plane<Complex<f32>>,
    re: Plane<f32>,
    im: Plane<f32>,
    tf: Plane<f32>,
    /// Both directions of the band BiLSTM, `[vector][direction][hidden]`.
    both: Plane<f32>,
    /// Time-LSTM state, `[band][block][hidden]`.
    h: Plane<f32>,
    c: Plane<f32>,
    /// The presence detector, if a control needs it.
    presence: Option<Plane<Presence>>,
    /// Whether the frames without the speaker stop after it.
    rest_absent: bool,
    /// The input's share of the frames with the speaker.
    original: f32,
    /// Whether the detector heard the speaker in each frame.
    present: Plane<bool>,
    /// The frames that go past the detector, in order: the first [`Self::late`]
    /// values, whose vectors then fill `x` as if the call held them alone.
    kept: Plane<usize>,
    late: AtomicUsize,
    /// Tasks taken and tasks finished in each phase.
    claimed: [AtomicUsize; PHASES],
    finished: [AtomicUsize; PHASES],
    /// Counts finished tasks of every phase, the word a waiting thread sleeps on.
    progress: AtomicU32,
    sleepers: AtomicU32,
    failed: AtomicBool,
    /// Workers that finished the call.
    done: AtomicUsize,
    /// Tasks of the per-band phases: one per group of bands.
    groups: usize,
    /// Frame groups of each BiLSTM direction, of a frame at least.
    frame_groups: usize,
}

/// How long a thread spins for the other's task before it sleeps: a real-time
/// caller that only spins would keep a preempted worker off its CPU.
const SPIN: Duration = Duration::from_micros(50);

impl Job<'_> {
    /// Frames that block `j` runs on.
    fn block_frames(&self, j: usize) -> usize {
        if j < HEARD_AFTER {
            self.k
        } else {
            self.late.load(Ordering::Acquire)
        }
    }

    /// Tasks of phase `p`.
    fn tasks(&self, p: Phase) -> usize {
        let split = |k: usize, tasks: usize| if k == 0 { 0 } else { tasks };
        match p {
            Phase::Spectrum | Phase::Synthesis => self.k,
            Phase::Front => self.groups,
            Phase::Bands(j) => {
                let k = self.block_frames(j);
                split(k, 2 * self.frame_groups.min(k))
            }
            Phase::Projection(j) => split(self.block_frames(j), self.groups),
            Phase::Presence => usize::from(self.presence.is_some()),
            Phase::Resume if self.presence.is_some() => {
                split(self.block_frames(HEARD_AFTER), self.groups)
            }
            Phase::Resume => 0,
        }
    }

    /// Returns once phase `p`'s `tasks` have all finished.
    fn wait(&self, p: usize, tasks: usize) {
        let start = Instant::now();
        loop {
            let seen = self.progress.load(Ordering::Acquire);
            if self.finished[p].load(Ordering::Acquire) >= tasks {
                return;
            }
            assert!(
                !self.failed.load(Ordering::Acquire),
                "the other separator thread failed"
            );
            if start.elapsed() < SPIN {
                std::hint::spin_loop();
                continue;
            }
            self.sleepers.fetch_add(1, Ordering::AcqRel);
            if self.finished[p].load(Ordering::Acquire) < tasks {
                // `failed` is raised without a wake.
                futex_wait(&self.progress, seen, Some(Duration::from_millis(1)));
            }
            self.sleepers.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

// SAFETY: the planes point into buffers the `Separator` owns for the whole call,
// and the threads split them as `Plane` documents; the rest is shared reads.
unsafe impl Send for Job<'_> {}
// SAFETY: as above.
unsafe impl Sync for Job<'_> {}

/// A worker thread's side: it waits parked for a job.
struct Mailbox {
    job: AtomicPtr<Job<'static>>,
    stop: AtomicBool,
    /// The worker's thread id, 0 until it runs.
    tid: AtomicI32,
}

struct Worker {
    thread: JoinHandle<()>,
    mailbox: Arc<Mailbox>,
}

/// The state and buffers of one stream through the separator, and worker threads
/// that take the tasks of each call they reach first. It borrows no model or
/// voice, so the voice can arrive after the stream starts.
pub struct Separator {
    scratch: Scratch,
    x: Vec<f32>,
    spec: Vec<Complex<f32>>,
    re: Vec<f32>,
    im: Vec<f32>,
    tf: Vec<f32>,
    both: Vec<f32>,
    h: Vec<f32>,
    c: Vec<f32>,
    presence: Presence,
    /// Whether the last call ran the detector.
    heard: bool,
    /// Whether frames without the speaker stop at the detector.
    rest_absent: bool,
    /// The input's share of the frames with the speaker.
    original: f32,
    present: Vec<bool>,
    kept: Vec<usize>,
    workers: Vec<Worker>,
    /// Frames per call at most.
    capacity: usize,
    /// Whether the workers were given the caller's priority yet.
    shared: bool,
    /// The caller's real-time priority they were last given, `None` for none.
    shared_priority: Option<u32>,
    /// Each worker's claim on that priority.
    claims: Vec<Option<plugin_deferred::Realtime>>,
    /// Whether the caller may ask RTKit's broker, which allocates: a deferred
    /// plugin's worker, no host's audio thread.
    may_block: bool,
    /// Live audio's one worker follows the caller; pinned workers stay put.
    placement: Option<Placement>,
    /// The CPU the caller takes during each call, beside the pinned workers.
    caller_cpu: Option<usize>,
}

impl Separator {
    /// For live audio: two threads, the worker kept off the caller's core, and
    /// [`MAX_FRAMES`] frames per call.
    pub fn new(model: &Model) -> Self {
        let mut sep = Self::spawn(model, 2, MAX_FRAMES, &[]);
        sep.placement = Some(Placement::new());
        sep
    }

    /// For whole recordings: `threads` threads pinned one per physical core,
    /// fastest first, the thread that calls [`Self::frames`] on the first during each
    /// call (one thread alone goes where the scheduler puts it, so that several
    /// recordings at once do not share a core), and batches of three frames per
    /// thread, so that each thread's products keep the rows per weight load of two
    /// threads at [`MAX_FRAMES`].
    pub fn with_threads(model: &Model, threads: usize) -> Self {
        let threads = threads.max(1);
        let cpus = ops::cpus::by_speed().0;
        let mut sep = Self::spawn(
            model,
            threads,
            MAX_FRAMES.max(3 * threads),
            &cpus[1.min(cpus.len())..],
        );
        if threads > 1 {
            sep.caller_cpu = cpus.first().copied();
        }
        sep
    }

    fn spawn(model: &Model, threads: usize, capacity: usize, pins: &[usize]) -> Self {
        let state = BLOCKS * BANDS * HIDDEN;
        let vectors = capacity * BANDS;
        let workers = (1..threads)
            .map(|i| {
                let mailbox = Arc::new(Mailbox {
                    job: AtomicPtr::new(std::ptr::null_mut()),
                    stop: AtomicBool::new(false),
                    tid: AtomicI32::new(0),
                });
                let mut scratch = Scratch::new(model, capacity);
                let mb = Arc::clone(&mailbox);
                let pin = (!pins.is_empty()).then(|| pins[(i - 1) % pins.len()]);
                let thread = std::thread::Builder::new()
                    .name("voxlock".into())
                    .spawn(move || {
                        // SAFETY: no preconditions.
                        mb.tid.store(unsafe { libc::gettid() }, Ordering::Release);
                        if let Some(cpu) = pin {
                            ops::cpus::pin(&[cpu]);
                        }
                        serve(&mb, &mut scratch);
                    })
                    .expect("spawn a separator thread");
                Worker { thread, mailbox }
            })
            .collect();
        let claims = (1..threads).map(|_| None).collect();
        Self {
            scratch: Scratch::new(model, capacity),
            x: vec![0.0; vectors * FEAT],
            spec: vec![Complex::default(); capacity * N_FREQ],
            re: vec![0.0; capacity * N_FREQ],
            im: vec![0.0; capacity * N_FREQ],
            tf: vec![0.0; capacity * N_FREQ],
            both: vec![0.0; vectors * 2 * HIDDEN],
            h: vec![0.0; state],
            c: vec![0.0; state],
            presence: Presence::new(),
            heard: false,
            rest_absent: false,
            original: 0.0,
            present: vec![false; capacity],
            kept: vec![0; capacity],
            workers,
            capacity,
            shared: false,
            shared_priority: None,
            claims,
            may_block: false,
            placement: None,
            caller_cpu: None,
        }
    }

    /// Frames per call at most.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Lets [`Self::frames`] ask RTKit's broker to raise the workers, on a
    /// caller that is no host's audio thread.
    pub fn allow_blocking(&mut self) {
        self.may_block = true;
    }

    /// Forgets the stream: the time LSTMs start again from zero.
    pub fn reset(&mut self) {
        self.h.fill(0.0);
        self.c.fill(0.0);
        self.presence.reset();
    }

    /// Whether a frame in which the speaker is absent stops at the presence
    /// detector, after the second of six blocks, and comes out silent; off at
    /// first. The later blocks keep their state across such frames.
    pub fn rest_absent(&mut self, on: bool) {
        self.rest_absent = on;
    }

    /// Mixes `share` of the input, 0 to 1, into each frame in which the presence
    /// detector hears the speaker, in place of as much of the separated voice; 0
    /// at first. It keeps what the network cuts from their speech audible, and lets
    /// as much of the others through while they speak.
    pub fn keep_original(&mut self, share: f32) {
        self.original = share;
    }

    /// Makes `present` decide each frame of a stream, by its index, in the presence
    /// detector's place.
    #[cfg(test)]
    pub fn script_presence(&mut self, present: crate::presence::Script) {
        self.presence.scripted = Some((0, present));
    }

    /// Separates `out.len() / 512` consecutive frames, at most [`Self::capacity`], for
    /// `voice`: `wav` holds them at a hop of 128 samples, and `out` receives each
    /// Hann-windowed output frame to overlap-add. Returns how many frames ran the
    /// whole network, all of them unless [`Self::rest_absent`] is on. Once the time
    /// LSTMs' state is not finite, `out` is NaN until [`Self::reset`]: their gates
    /// would turn it into a finite mask that is wrong for good.
    ///
    /// # Panics
    /// If `out` is not 1 to [`Self::capacity`] frames, `wav` does not hold them at
    /// the hop, or a separator thread failed.
    pub fn frames(&mut self, model: &Model, voice: &Voice, wav: &[f32], out: &mut [f32]) -> usize {
        let k = out.len() / N_FFT;
        assert!(
            (1..=self.capacity).contains(&k)
                && out.len() == k * N_FFT
                && wav.len() == (k - 1) * HOP + N_FFT
        );
        #[cfg(test)]
        crate::ladspa::plugin_faults::hit(&mut self.h);
        // Kept beside its pinned workers for the call only, so that a separator
        // made later on this thread does not spawn its workers onto this CPU.
        let _pinned = self.caller_cpu.map(|cpu| ops::cpus::Pinned::new(&[cpu]));
        // The workers follow the caller's priority as it changes: raised once
        // RTKit answers it, ordinary again once it gives real time up.
        let priority = caller_priority();
        let tid = |w: &Worker| w.mailbox.tid.load(Ordering::Acquire);
        // A worker that has not run yet gets its priority on a later call.
        if (!self.shared || self.shared_priority != priority)
            && self.workers.iter().all(|w| tid(w) != 0)
        {
            for (w, claim) in self.workers.iter().zip(&mut self.claims) {
                share_priority(tid(w), priority, claim, self.may_block);
            }
            self.shared = true;
            self.shared_priority = priority;
        }
        for (t, kept) in self.kept[..k].iter_mut().enumerate() {
            *kept = t;
        }
        let hears = self.rest_absent || self.original > 0.0;
        if hears && !self.heard {
            self.presence.reset();
        }
        self.heard = hears;
        let job = Job {
            model,
            voice,
            wav,
            k,
            out: Plane::new(out),
            x: Plane::new(&mut self.x),
            spec: Plane::new(&mut self.spec),
            re: Plane::new(&mut self.re),
            im: Plane::new(&mut self.im),
            tf: Plane::new(&mut self.tf),
            both: Plane::new(&mut self.both),
            h: Plane::new(&mut self.h),
            c: Plane::new(&mut self.c),
            presence: hears.then(|| Plane::new(std::slice::from_mut(&mut self.presence))),
            rest_absent: self.rest_absent,
            original: self.original,
            present: Plane::new(&mut self.present),
            kept: Plane::new(&mut self.kept),
            late: AtomicUsize::new(k),
            claimed: std::array::from_fn(|_| AtomicUsize::new(0)),
            finished: std::array::from_fn(|_| AtomicUsize::new(0)),
            progress: AtomicU32::new(0),
            sleepers: AtomicU32::new(0),
            failed: AtomicBool::new(false),
            done: AtomicUsize::new(0),
            groups: self.workers.len() + 1,
            frame_groups: (self.workers.len() + 1).div_ceil(2),
        };
        let placed = match (&mut self.placement, self.workers.first()) {
            (Some(p), Some(w)) => p.place(&w.thread),
            _ => true,
        };
        let workers = if placed { &self.workers[..] } else { &[] };
        let scratch = &mut self.scratch;
        let mut handoff = Handoff::new(&job, workers);
        // SAFETY: a `Model` exists, and `Model::from_tensors`, which builds every
        // one, refuses CPUs without AVX2 and FMA.
        unsafe { work(scratch, &job) };
        handoff.finished = true;
        drop(handoff);
        let late = job.late.into_inner();
        if !(ops::all_finite(&self.h) && ops::all_finite(&self.c)) {
            out.fill(f32::NAN);
        }
        late
    }
}

/// The workers' hold on a job, from handing it to them until the last one that
/// took it has let go. Dropped by a panic in the caller's share too, which then
/// goes on unwinding: the job, on the caller's stack, must outlive that hold.
struct Handoff<'a> {
    job: &'a Job<'a>,
    /// The job as the mailboxes hold it.
    shared: *mut Job<'static>,
    workers: &'a [Worker],
    /// Whether the caller's share returned; if not, the job has failed.
    finished: bool,
}

impl<'a> Handoff<'a> {
    fn new(job: &'a Job<'a>, workers: &'a [Worker]) -> Self {
        let shared = std::ptr::from_ref(job).cast_mut().cast::<Job<'static>>();
        for w in workers {
            w.mailbox.job.store(shared, Ordering::Release);
            w.thread.thread().unpark();
        }
        Self {
            job,
            shared,
            workers,
            finished: false,
        }
    }
}

impl Drop for Handoff<'_> {
    fn drop(&mut self) {
        if !self.finished {
            // A worker would wait forever for the task the caller left undone.
            self.job.failed.store(true, Ordering::Release);
        }
        // A worker that has not taken the job never will; one that has drops its
        // reference before it counts itself done.
        let taken = self
            .workers
            .iter()
            .filter(|w| {
                w.mailbox
                    .job
                    .compare_exchange(
                        self.shared,
                        std::ptr::null_mut(),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_err()
            })
            .count();
        // A worker counts itself done right after its last task, unless it was
        // preempted in between; then sleeping lets it run on this CPU.
        let start = Instant::now();
        while self.job.done.load(Ordering::Acquire) < taken {
            if start.elapsed() < SPIN {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(Duration::from_micros(100));
            }
        }
    }
}

impl Drop for Separator {
    fn drop(&mut self) {
        // Ended while their threads live, so the broker asks nothing for an id that
        // another thread takes after them.
        self.claims.clear();
        for w in self.workers.drain(..) {
            w.mailbox.stop.store(true, Ordering::Release);
            w.thread.thread().unpark();
            let _ = w.thread.join();
        }
    }
}

/// The worker's loop: parked until a job or the stop flag arrives.
fn serve(mb: &Mailbox, scratch: &mut Scratch) {
    loop {
        let job = mb.job.swap(std::ptr::null_mut(), Ordering::AcqRel);
        if job.is_null() {
            if mb.stop.load(Ordering::Acquire) {
                return;
            }
            std::thread::park();
            continue;
        }
        // SAFETY: `frames` keeps the job alive until this worker counts itself done.
        let job = unsafe { &*job };
        if !no_unwind(false, || {
            // SAFETY: a job holds a `Model`, which `Model::from_tensors` builds
            // only on a CPU with AVX2 and FMA.
            unsafe { work(scratch, job) };
            true
        }) {
            job.failed.store(true, Ordering::Release);
        }
        job.done.fetch_add(1, Ordering::AcqRel);
    }
}

/// Blocks the presence detector hears the output of.
const HEARD_AFTER: usize = 2;

/// A step of a call that starts once every task of the one before has finished.
#[derive(Clone, Copy)]
enum Phase {
    /// The STFT, one task per frame.
    Spectrum,
    /// The band front end and the first time LSTM, per band group.
    Front,
    /// The BiLSTM of a block, one task per direction of each frame group.
    Bands(usize),
    /// The band projection of a block, then the next block's time LSTM or, after
    /// the last block, the masker, per band group.
    Projection(usize),
    /// The presence detector over every frame, in one task; none without it.
    Presence,
    /// With the detector, the time LSTM after it, on the frames it kept.
    Resume,
    /// The inverse STFT, one task per frame.
    Synthesis,
}

const PHASES: usize = 2 * BLOCKS + 5;

/// The phases in the order they run.
const ORDER: [Phase; PHASES] = {
    let mut order = [Phase::Spectrum; PHASES];
    order[1] = Phase::Front;
    let (mut p, mut j) = (2, 0);
    while j < BLOCKS {
        if j == HEARD_AFTER {
            order[p] = Phase::Presence;
            order[p + 1] = Phase::Resume;
            p += 2;
        }
        order[p] = Phase::Bands(j);
        order[p + 1] = Phase::Projection(j);
        p += 2;
        j += 1;
    }
    order[p] = Phase::Synthesis;
    order
};

/// Runs every phase of `job`, taking whatever tasks the other threads have not
/// taken: without them, this thread does them all. Tasks of one phase write
/// disjoint parts of the planes, and a phase starts once every task of the one
/// before has finished.
///
/// # Safety
/// The CPU must support AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn work(me: &mut Scratch, job: &Job) {
    let _denormals = ops::DenormalGuard::new();
    for (p, phase) in ORDER.into_iter().enumerate() {
        let tasks = job.tasks(phase);
        loop {
            let task = job.claimed[p].fetch_add(1, Ordering::AcqRel);
            if task >= tasks {
                break;
            }
            // SAFETY: the phase gives task `task` to this thread alone.
            unsafe { run_task(me, job, phase, task) };
            job.finished[p].fetch_add(1, Ordering::AcqRel);
            job.progress.fetch_add(1, Ordering::AcqRel);
            if job.sleepers.load(Ordering::Acquire) > 0 {
                futex_wake(&job.progress);
            }
        }
        job.wait(p, tasks);
    }
}

/// Task `task` of a phase: a frame, BiLSTM direction `task % 2` over frame group
/// `task / 2`, or a band group.
///
/// # Safety
/// The CPU must support AVX2 and FMA, and no other thread may run the same task
/// or a task of another phase meanwhile.
#[target_feature(enable = "avx2,fma")]
unsafe fn run_task(me: &mut Scratch, job: &Job, phase: Phase, task: usize) {
    // SAFETY: the caller's contract.
    unsafe {
        match phase {
            Phase::Spectrum => spectrum(me, job, task),
            Phase::Front => {
                front(me, job, task);
                time_lstm(me, job, task, 0);
            }
            Phase::Bands(j) => band_lstm(me, job, task, j),
            Phase::Projection(j) => {
                band_proj(me, job, task, j);
                if j + 1 == BLOCKS {
                    masker(me, job, task);
                } else if j + 1 != HEARD_AFTER || job.presence.is_none() {
                    time_lstm(me, job, task, j + 1);
                }
            }
            Phase::Presence => hear(job),
            Phase::Resume => time_lstm(me, job, task, HEARD_AFTER),
            Phase::Synthesis => synthesis(me, job, task),
        }
    }
}

/// The bands of group `g`.
fn group_bands(job: &Job, g: usize) -> std::ops::Range<usize> {
    g * BANDS / job.groups..(g + 1) * BANDS / job.groups
}

/// The vectors of band group `g` over `k` frames, `[band][frame]`.
fn group_vectors(job: &Job, g: usize, k: usize) -> std::ops::Range<usize> {
    let b = group_bands(job, g);
    b.start * k..b.end * k
}

/// The presence detector over the call's frames. If the others rest, `kept` and
/// `late` become the frames with the speaker, and `x` their vectors.
///
/// # Safety
/// As [`run_task`]: this phase's only task has every plane to itself.
unsafe fn hear(job: &Job) {
    let k = job.k;
    let Some(presence) = &job.presence else {
        return;
    };
    // SAFETY: no other task runs in this phase.
    let (presence, present, kept, x) = unsafe {
        (
            &mut presence.part(0..1)[0],
            job.present.part(0..k),
            job.kept.part(0..k),
            job.x.part(0..BANDS * k * FEAT),
        )
    };
    let mut late = 0;
    for t in 0..k {
        let band = |i: usize| &x[(i * k + t) * FEAT..(i * k + t + 1) * FEAT];
        present[t] = presence.frame(band, &job.wav[t * HOP..t * HOP + N_FFT], job.voice.level);
        if present[t] || !job.rest_absent {
            kept[late] = t;
            late += 1;
        }
    }
    if late < k {
        // Each vector moves to its own place or an earlier one, already moved.
        for i in 0..BANDS {
            for (n, &t) in kept[..late].iter().enumerate() {
                let from = (i * k + t) * FEAT;
                x.copy_within(from..from + FEAT, (i * late + n) * FEAT);
            }
        }
    }
    job.late.store(late, Ordering::Release);
}

/// The STFT of frame `t` and its time-frequency map.
///
/// # Safety
/// As [`run_task`]: frame `t` of the spectra is this task's.
#[target_feature(enable = "avx2,fma")]
unsafe fn spectrum(me: &mut Scratch, job: &Job, t: usize) {
    let model = job.model;
    let wav = &job.wav[t * HOP..t * HOP + N_FFT];
    for i in 0..N_FFT {
        me.signal[i] = wav[i] * model.hann[i];
    }
    let row = t * N_FREQ..(t + 1) * N_FREQ;
    // SAFETY: frame `t` is this task's.
    let (spec, re, im, tf) = unsafe {
        (
            job.spec.part(row.clone()),
            job.re.part(row.clone()),
            job.im.part(row.clone()),
            job.tf.part(row),
        )
    };
    model
        .fft
        .forward
        .process_with_scratch(&mut me.signal, spec, &mut me.fft_scratch)
        .expect("FFT sizes match");
    for f in 0..N_FREQ {
        let c = spec[f];
        (re[f], im[f]) = (c.re, c.im);
        me.mag[f] = (c.re * c.re + c.im * c.im).sqrt();
    }
    tf_map(me, job.voice, tf);
}

/// Band features of group `g`, then cross-attention to the speaker per band.
///
/// # Safety
/// As [`run_task`]: the vectors of group `g` are this task's.
#[target_feature(enable = "avx2,fma")]
unsafe fn front(me: &mut Scratch, job: &Job, g: usize) {
    let (w, k) = (&job.model.sep, job.k);
    let (bands, mine) = (group_bands(job, g), group_vectors(job, g, k));
    // SAFETY: no task writes the spectra in this phase.
    let (re, im, tf) = unsafe { (job.re.all(), job.im.all(), job.tf.all()) };
    // SAFETY: the vectors of group `g` are this task's.
    let x = unsafe { job.x.part(mine.start * FEAT..mine.end * FEAT) };
    for b in 0..bands.len() {
        let band = &w.bands[bands.start + b];
        let (s, bw) = (band.start, band.width);
        for t in 0..k {
            let at = t * N_FREQ + s;
            let v = &mut me.band_in[..3 * bw];
            v[..bw].copy_from_slice(&re[at..at + bw]);
            v[bw..2 * bw].copy_from_slice(&im[at..at + bw]);
            v[2 * bw..].copy_from_slice(&tf[at..at + bw]);
            layer_norm(
                v,
                &band.norm_g,
                &band.norm_b,
                f32::EPSILON,
                &mut me.normed[t * 3 * bw..(t + 1) * 3 * bw],
            );
        }
        band.input.apply(
            &me.normed,
            3 * bw,
            &mut x[b * k * FEAT..],
            FEAT,
            k,
            &mut me.work,
        );
    }
    let m = mine.len();
    w.query.apply(x, FEAT, &mut me.query, FEAT, m, &mut me.work);
    for v in 0..m {
        let i = bands.start + v / k;
        for hd in 0..HEADS {
            let at = v * FEAT + hd * DH..v * FEAT + (hd + 1) * DH;
            attend(
                &me.query[at.clone()],
                job.voice,
                i * HEADS + hd,
                &mut me.scores,
                &mut me.attended[at],
            );
        }
    }
    w.fuse
        .apply(&me.attended, FEAT, &mut me.proj, FEAT, m, &mut me.work);
    for (x, p) in x.iter_mut().zip(&me.proj[..m * FEAT]) {
        *x *= p;
    }
}

/// Block `j`'s time LSTM over the bands of group `g`, every frame in turn.
///
/// # Safety
/// As [`run_task`]: the vectors and time-LSTM state of group `g` are this task's.
#[target_feature(enable = "avx2,fma")]
unsafe fn time_lstm(me: &mut Scratch, job: &Job, g: usize, j: usize) {
    let (blk, k) = (&job.model.sep.blocks[j], job.block_frames(j));
    let (bands, mine) = (group_bands(job, g), group_vectors(job, g, k));
    let (nb, m) = (bands.len(), mine.len());
    // SAFETY: group `g` is this task's.
    let (x, hs, cs) = unsafe {
        let r = bands.start * BLOCKS * HIDDEN..bands.end * BLOCKS * HIDDEN;
        (
            job.x.part(mine.start * FEAT..mine.end * FEAT),
            job.h.part(r.clone()),
            job.c.part(r),
        )
    };
    for v in 0..m {
        let at = v * FEAT..(v + 1) * FEAT;
        layer_norm(
            &x[at.clone()],
            &blk.time_g,
            &blk.time_b,
            1e-5,
            &mut me.normed[at],
        );
    }
    blk.time
        .ih
        .apply(&me.normed, FEAT, &mut me.gates, GATES, m, &mut me.work);
    let state = j * HIDDEN;
    for t in 0..k {
        blk.time.hh.apply(
            &hs[state..],
            BLOCKS * HIDDEN,
            &mut me.recurrent,
            GATES,
            nb,
            &mut me.work,
        );
        for b in 0..nb {
            let at = b * BLOCKS * HIDDEN + state..b * BLOCKS * HIDDEN + state + HIDDEN;
            cell(
                &me.gates[(b * k + t) * GATES..],
                &me.recurrent[b * GATES..],
                &mut hs[at.clone()],
                &mut cs[at],
            );
        }
        blk.time_proj.apply(
            &hs[state..],
            BLOCKS * HIDDEN,
            &mut me.proj,
            FEAT,
            nb,
            &mut me.work,
        );
        for b in 0..nb {
            let v = b * k + t;
            ops::vadd(
                &mut x[v * FEAT..(v + 1) * FEAT],
                &me.proj[b * FEAT..(b + 1) * FEAT],
            );
        }
    }
}

/// Block `j`'s group norm over each whole frame, then direction `task % 2` of
/// its BiLSTM across the bands, for frame group `task / 2`.
///
/// # Safety
/// As [`run_task`]: that direction of the group's frames in `both` is this
/// task's, and `x` is only read in this phase.
#[target_feature(enable = "avx2,fma")]
unsafe fn band_lstm(me: &mut Scratch, job: &Job, task: usize, j: usize) {
    let (blk, k) = (&job.model.sep.blocks[j], job.block_frames(j));
    let (d, fg) = (task % 2, task / 2);
    let frame_groups = job.frame_groups.min(k);
    let first = fg * k / frame_groups;
    let kg = (fg + 1) * k / frame_groups - first;
    // SAFETY: no task writes `x` in this phase.
    let all = unsafe { job.x.all() };
    // `normed`, `gates`: the group's vectors, `[band][frame of the group]`.
    for tg in 0..kg {
        let t = first + tg;
        let frame = |i: usize| &all[(i * k + t) * FEAT..(i * k + t + 1) * FEAT];
        let moments = mean_var((0..BANDS).map(frame));
        for i in 0..BANDS {
            let u = i * kg + tg;
            let out = &mut me.normed[u * FEAT..(u + 1) * FEAT];
            normalize(frame(i), moments, 1e-5, &blk.band_g, &blk.band_b, out);
        }
    }
    let lstm = if d == 0 { &blk.forward } else { &blk.backward };
    lstm.ih.apply(
        &me.normed,
        FEAT,
        &mut me.gates,
        GATES,
        BANDS * kg,
        &mut me.work,
    );
    me.hb.fill(0.0);
    me.cb.fill(0.0);
    for step in 0..BANDS {
        let i = if d == 0 { step } else { BANDS - 1 - step };
        lstm.hh
            .apply(&me.hb, HIDDEN, &mut me.recurrent, GATES, kg, &mut me.work);
        for tg in 0..kg {
            let at = tg * HIDDEN..(tg + 1) * HIDDEN;
            cell(
                &me.gates[(i * kg + tg) * GATES..],
                &me.recurrent[tg * GATES..],
                &mut me.hb[at.clone()],
                &mut me.cb[at.clone()],
            );
            let o = (i * k + first + tg) * 2 * HIDDEN + d * HIDDEN;
            // SAFETY: direction `d` of this group's frames is this task's.
            unsafe { job.both.part(o..o + HIDDEN) }.copy_from_slice(&me.hb[at]);
        }
    }
}

/// Block `j`'s band projection, added to the vectors of group `g`.
///
/// # Safety
/// As [`run_task`]: the vectors of group `g` are this task's, and `both` is only
/// read in this phase.
#[target_feature(enable = "avx2,fma")]
unsafe fn band_proj(me: &mut Scratch, job: &Job, g: usize, j: usize) {
    let mine = group_vectors(job, g, job.block_frames(j));
    let m = mine.len();
    // SAFETY: no task writes `both` in this phase.
    let both = unsafe { job.both.all() };
    // SAFETY: the vectors of group `g` are this task's.
    let x = unsafe { job.x.part(mine.start * FEAT..mine.end * FEAT) };
    job.model.sep.blocks[j].band_proj.apply(
        &both[mine.start * 2 * HIDDEN..],
        2 * HIDDEN,
        &mut me.proj,
        FEAT,
        m,
        &mut me.work,
    );
    ops::vadd(x, &me.proj[..m * FEAT]);
}

/// The complex mask of each band of group `g`, a magnitude part times a sigmoid
/// gate, applied to the mixture.
///
/// # Safety
/// As [`run_task`]: the vectors of group `g` and the frequencies of its bands are
/// this task's.
#[target_feature(enable = "avx2,fma")]
unsafe fn masker(me: &mut Scratch, job: &Job, g: usize) {
    const MASK: usize = 4 * MAX_BAND;
    let (w, k) = (&job.model.sep, job.block_frames(BLOCKS - 1));
    let (bands, mine) = (group_bands(job, g), group_vectors(job, g, k));
    // SAFETY: only the presence phase writes the kept frames.
    let kept = unsafe { &job.kept.all()[..k] };
    // SAFETY: the vectors of group `g` are this task's.
    let x = unsafe { job.x.part(mine.start * FEAT..mine.end * FEAT) };
    // SAFETY: only the first phase writes the real and imaginary parts.
    let (re, im) = unsafe { (job.re.all(), job.im.all()) };
    for b in 0..bands.len() {
        let band = &w.bands[bands.start + b];
        let (s, bw) = (band.start, band.width);
        for t in 0..k {
            let v = b * k + t;
            layer_norm(
                &x[v * FEAT..(v + 1) * FEAT],
                &band.mask_g,
                &band.mask_b,
                f32::EPSILON,
                &mut me.normed[t * FEAT..(t + 1) * FEAT],
            );
        }
        band.mask1.apply(
            &me.normed,
            FEAT,
            &mut me.hidden,
            MASK_HIDDEN,
            k,
            &mut me.work,
        );
        tanh_all(&mut me.hidden[..k * MASK_HIDDEN]);
        band.mask2.apply(
            &me.hidden,
            MASK_HIDDEN,
            &mut me.hidden2,
            MASK_HIDDEN,
            k,
            &mut me.work,
        );
        tanh_all(&mut me.hidden2[..k * MASK_HIDDEN]);
        band.mask3.apply(
            &me.hidden2,
            MASK_HIDDEN,
            &mut me.mask,
            MASK,
            k,
            &mut me.work,
        );
        for t in 0..k {
            let m = &me.mask[t * MASK..(t + 1) * MASK];
            let at = kept[t] * N_FREQ + s;
            // SAFETY: the frequencies of this task's bands are its own.
            let spec = unsafe { job.spec.part(at..at + bw) };
            for b in 0..bw {
                let m_re = m[b] * sigmoid(m[2 * bw + b]);
                let m_im = m[bw + b] * sigmoid(m[3 * bw + b]);
                let (sr, si) = (re[at + b], im[at + b]);
                spec[b] = Complex::new(sr * m_re - si * m_im, sr * m_im + si * m_re);
            }
        }
    }
}

/// The inverse STFT of frame `t`, windowed.
///
/// # Safety
/// As [`run_task`]: frame `t` of the spectra and the output is this task's.
#[target_feature(enable = "avx2,fma")]
unsafe fn synthesis(me: &mut Scratch, job: &Job, t: usize) {
    let model = job.model;
    // SAFETY: frame `t` is this task's.
    let (spec, out) = unsafe {
        (
            job.spec.part(t * N_FREQ..(t + 1) * N_FREQ),
            job.out.part(t * N_FFT..(t + 1) * N_FFT),
        )
    };
    // SAFETY: only the presence phase writes the kept frames.
    let kept = unsafe { &job.kept.all()[..job.late.load(Ordering::Acquire)] };
    if !kept.contains(&t) {
        out.fill(0.0);
        return;
    }
    // The inverse real FFT ignores the imaginary parts of DC and Nyquist.
    spec[0].im = 0.0;
    spec[N_FREQ - 1].im = 0.0;
    model
        .fft
        .inverse
        .process_with_scratch(spec, out, &mut me.ifft_scratch)
        .expect("FFT sizes match");
    for i in 0..N_FFT {
        out[i] = out[i] / N_FFT as f32 * model.hann[i];
    }
    // SAFETY: only the presence phase writes the decisions.
    if job.original > 0.0 && unsafe { job.present.all()[t] } {
        // Windowed twice as the voice is, and scaled so that `GAIN` restores it.
        let (voice, input) = (1.0 - job.original, job.original / GAIN);
        let wav = &job.wav[t * HOP..t * HOP + N_FFT];
        for ((o, &x), &w) in out.iter_mut().zip(wav).zip(&model.hann) {
            *o = voice * *o + input * x * w * w;
        }
    }
}

/// The mixture spectrum of one frame, `me.mag`, re-expressed by attention over
/// the voice sample's frames into `tf`, scaled to the mixture's projection on it.
/// The loops run along the contiguous axis and keep the scalar sums' order and
/// bits.
#[target_feature(enable = "avx2,fma")]
fn tf_map(me: &mut Scratch, voice: &Voice, tf: &mut [f32]) {
    let norm = me.mag.iter().map(|m| m * m).sum::<f32>().sqrt().max(1e-12);
    let scores = &mut me.scores[..SAMPLE_FRAMES];
    scores.fill(0.0);
    for f in 0..N_FREQ {
        let a = me.mag[f] / norm * voice.spec_scale[f];
        for (s, &e) in scores
            .iter_mut()
            .zip(&voice.spec[f * SAMPLE_FRAMES..(f + 1) * SAMPLE_FRAMES])
        {
            *s += a * f32::from(e);
        }
    }
    softmax(scores);
    // `-0.0` is where `Iterator::sum` starts.
    tf.fill(-0.0);
    for (s, &p) in scores.iter().enumerate() {
        for (o, &e) in tf
            .iter_mut()
            .zip(&voice.spec_t[s * N_FREQ..(s + 1) * N_FREQ])
        {
            *o += p * f32::from(e);
        }
    }
    for (o, &scale) in tf.iter_mut().zip(&voice.spec_scale) {
        *o *= scale;
    }
    let n = tf.iter().map(|v| v * v).sum::<f32>().sqrt();
    tf.iter_mut().for_each(|v| *v /= n);
    let dot: f32 = me.mag.iter().zip(tf.iter()).map(|(m, t)| m * t).sum();
    tf.iter_mut().for_each(|v| *v *= dot);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presence::Script;
    use crate::tests::{skipped, synthetic_model, synthetic_speech};

    // The int32 sums of a head stay near the f64 attention over the same keys and
    // values, for a query of any size.
    #[test]
    fn attention_matches_f64() {
        if skipped() {
            return;
        }
        let voice = synthetic_model()
            .enroll(&synthetic_speech(crate::VOICE_LEN))
            .unwrap();
        let mut scores = vec![0.0; SPK_FRAMES];
        for (head, size) in [(0, 0.3f32), (17, 3.0), (2 * BANDS - 1, 0.0)] {
            let q: [f32; DH] = std::array::from_fn(|d| size * ((d * 37 % 19) as f32 / 9.0 - 1.0));
            let at = head * DH * SPK_FRAMES;
            let logits: Vec<f64> = (0..SPK_FRAMES)
                .map(|t| {
                    (0..DH)
                        .map(|d| {
                            let k = voice.k[at + 2 * (d / 2 * SPK_FRAMES + t) + d % 2];
                            f64::from(q[d]) * f64::from(k) * f64::from(voice.k_scale[head * DH + d])
                        })
                        .sum()
                })
                .collect();
            let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = logits.iter().map(|s| (s - top).exp()).sum();
            let want: Vec<f64> = (0..DH)
                .map(|d| {
                    (0..SPK_FRAMES)
                        .map(|t| {
                            let v = voice.v[at + 2 * (t / 2 * DH + d) + t % 2];
                            (logits[t] - top).exp() / total
                                * f64::from(v)
                                * f64::from(voice.v_scale[head * SPK_FRAMES + t])
                        })
                        .sum()
                })
                .collect();
            let mut out = [0f32; DH];
            // SAFETY: the CPU has AVX2 and FMA.
            unsafe { attend(&q, &voice, head, &mut scores, &mut out) };
            let peak = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            for (got, want) in out.iter().zip(&want) {
                assert!(
                    (f64::from(*got) - want).abs() < 1e-3 * peak,
                    "head {head}, size {size}: {got} vs {want}"
                );
            }
        }
    }

    // Every task a worker never takes, the caller runs, with the same bits.
    #[test]
    fn runs_alone_without_its_worker() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let wav = synthetic_speech(20 * HOP + N_FFT);
        let mut pair = Separator::new(&model);
        let mut alone = Separator::new(&model);
        let w = &alone.workers[0];
        w.mailbox.stop.store(true, Ordering::Release);
        w.thread.thread().unpark();
        while !w.thread.is_finished() {
            std::thread::yield_now();
        }
        for k in [1, 3, MAX_FRAMES] {
            let (mut a, mut b) = (vec![0.0; k * N_FFT], vec![0.0; k * N_FFT]);
            for at in (0..=20 - k).step_by(k) {
                let wav = &wav[at * HOP..at * HOP + (k - 1) * HOP + N_FFT];
                pair.frames(&model, &voice, wav, &mut a);
                alone.frames(&model, &voice, wav, &mut b);
                assert_eq!(a, b, "{k} frames at {at}");
            }
        }
    }

    // A panic in a call, on either thread, panics the call and leaves no thread
    // waiting on it: the separator then gives a fresh one's bits. The voice's
    // upper bands have no keys, so the task that attends to them panics while the
    // other thread, done with the lower bands, waits for it.
    #[test]
    fn panic_releases_both_threads() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let mut keyless = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        keyless.k.truncate(keyless.k.len() / 2);
        let wav = synthetic_speech((MAX_FRAMES - 1) * HOP + N_FFT);
        let mut want = vec![0.0; MAX_FRAMES * N_FFT];
        Separator::new(&model).frames(&model, &voice, &wav, &mut want);
        let mut sep = Separator::new(&model);
        let mut out = vec![0.0; MAX_FRAMES * N_FFT];
        // Often enough for each thread to take the panicking task.
        for call in 0..16 {
            let panicked = std::thread::scope(|s| {
                s.spawn(|| sep.frames(&model, &keyless, &wav, &mut out))
                    .join()
                    .is_err()
            });
            assert!(panicked, "call {call}");
        }
        // The detector is one task: the thread without it waits for one that
        // never finishes.
        sep.rest_absent(true);
        sep.script_presence(|_| panic!("injected fault"));
        for call in 0..16 {
            let panicked = std::thread::scope(|s| {
                s.spawn(|| sep.frames(&model, &voice, &wav, &mut out))
                    .join()
                    .is_err()
            });
            assert!(panicked, "call {call}");
        }
        sep.rest_absent(false);
        sep.reset();
        sep.frames(&model, &voice, &wav, &mut out);
        assert_eq!(out, want);
    }

    // An infinite cell gives finite gates and so a finite, wrong mask: the state,
    // not the output, shows it.
    #[test]
    fn infinite_cell_gives_nan_until_reset() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let wav = synthetic_speech(N_FFT);
        let mut sep = Separator::new(&model);
        let mut out = vec![0.0; N_FFT];
        sep.c[HIDDEN / 2] = f32::INFINITY;
        for call in 0..2 {
            sep.frames(&model, &voice, &wav, &mut out);
            assert!(out.iter().all(|v| v.is_nan()), "call {call}");
        }
        sep.reset();
        sep.frames(&model, &voice, &wav, &mut out);
        assert!(ops::all_finite(&out));
    }

    #[test]
    #[should_panic(expected = "r.end <= self.len")]
    fn part_past_the_plane_refused() {
        let mut buffer = [0.0f32; 4];
        // SAFETY: no other thread uses the plane.
        unsafe { Plane::new(&mut buffer).part(2..5) };
    }

    #[test]
    #[should_panic(expected = "(1..=self.capacity).contains(&k)")]
    fn audio_past_the_frames_refused() {
        if skipped() {
            panic!("(1..=self.capacity).contains(&k)");
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let wav = synthetic_speech(N_FFT + HOP);
        let mut out = vec![0.0; N_FFT];
        Separator::new(&model).frames(&model, &voice, &wav, &mut out);
    }

    // A whole-recording separator pins its caller during a call only, so a
    // separator made after it on the same thread still spreads its workers.
    #[test]
    fn caller_keeps_its_cpus() {
        if skipped() {
            return;
        }
        let cpus = || {
            // SAFETY: zero is an empty set, and the kernel fills at most its size.
            let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            // SAFETY: `set` is a valid, writable `cpu_set_t` of the size passed.
            unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) };
            // SAFETY: `set` is a valid `cpu_set_t`.
            (0..libc::CPU_SETSIZE as usize)
                .filter(|&c| unsafe { libc::CPU_ISSET(c, &set) })
                .collect::<Vec<_>>()
        };
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let wav = synthetic_speech(N_FFT);
        let before = cpus();
        Separator::with_threads(&model, 4).frames(&model, &voice, &wav, &mut vec![0.0; N_FFT]);
        assert_eq!(cpus(), before);
    }

    // No sum is split between threads, so neither the thread count nor the
    // frames per call change a bit.
    #[test]
    fn output_ignores_thread_count() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let frames = 24;
        let wav = synthetic_speech((frames - 1) * HOP + N_FFT);
        let run = |sep: &mut Separator, k: usize| {
            sep.reset();
            let mut out = vec![0.0; frames * N_FFT];
            for at in (0..frames).step_by(k) {
                let n = k.min(frames - at);
                let wav = &wav[at * HOP..at * HOP + (n - 1) * HOP + N_FFT];
                sep.frames(&model, &voice, wav, &mut out[at * N_FFT..(at + n) * N_FFT]);
            }
            out
        };
        let want = run(&mut Separator::new(&model), MAX_FRAMES);
        for threads in [1, 3, 8] {
            let mut sep = Separator::with_threads(&model, threads);
            assert_eq!(run(&mut sep, 3), want, "{threads} threads, 3 frames");
            let k = sep.capacity();
            assert_eq!(run(&mut sep, k), want, "{threads} threads, {k} frames");
        }
    }

    // Frames without the speaker come out silent and leave the state of the later
    // blocks alone, whatever frames share their call and threads: one frame a call
    // on one thread, where nothing is left to skip or move, gives the same bits.
    #[test]
    fn absent_frames_rest() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let frames = 36;
        let wav = synthetic_speech((frames - 1) * HOP + N_FFT);
        let run = |threads: usize, k: usize, present: Option<Script>| {
            let mut sep = Separator::with_threads(&model, threads);
            if let Some(present) = present {
                sep.rest_absent(true);
                sep.script_presence(present);
            }
            let mut out = vec![0.0; frames * N_FFT];
            let mut ran = 0;
            for at in (0..frames).step_by(k) {
                let n = k.min(frames - at);
                let wav = &wav[at * HOP..at * HOP + (n - 1) * HOP + N_FFT];
                ran += sep.frames(&model, &voice, wav, &mut out[at * N_FFT..(at + n) * N_FFT]);
            }
            (out, ran)
        };
        // Whole calls present and absent, and frames of both in one call.
        let some = |t: usize| (8..20).contains(&t) || t % 5 == 3;
        let want = run(1, 1, Some(some));
        assert_eq!(want.1, (0..frames).filter(|&t| some(t)).count());
        for (t, frame) in want.0.as_chunks::<N_FFT>().0.iter().enumerate() {
            assert_eq!(frame.iter().any(|&v| v != 0.0), some(t), "frame {t}");
        }
        for (threads, k) in [(1, 6), (2, 5), (3, 9), (8, 24)] {
            assert!(
                run(threads, k, Some(some)) == want,
                "{threads} threads, {k} frames"
            );
        }
        let whole = run(2, 5, None);
        assert_eq!(whole.1, frames);
        assert!(run(2, 5, Some(|_| true)) == whole);
        assert!(run(2, 5, Some(|_| false)) == (vec![0.0; frames * N_FFT], 0));
    }

    /// Writes what `tools/train_presence.py` learns from: what the presence detector
    /// hears at each step of each `NAME.mix` of the directory, as f16 in `NAME.act`.
    #[test]
    #[ignore = "a training step: needs PRESENCE_SOUNDS, a directory of tools/presence_sounds.py"]
    fn write_presence_activations() {
        let sounds = std::env::var_os("PRESENCE_SOUNDS").expect("PRESENCE_SOUNDS is set");
        let mixes: Vec<_> = std::fs::read_dir(sounds)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|e| e == "mix"))
            .collect();
        assert!(!mixes.is_empty(), "PRESENCE_SOUNDS holds no .mix file");
        let model = Model::load(&crate::default_model()).unwrap();
        let read = |path: &std::path::Path| {
            crate::read_f32le(std::fs::File::open(path).unwrap(), usize::MAX).unwrap()
        };
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..crate::default_threads() {
                scope.spawn(|| {
                    while let Some(path) = mixes.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let voice = model.enroll(&read(&path.with_extension("enr"))).unwrap();
                        let wav = crate::reflect_pad(&read(path));
                        let mut sep = Separator::with_threads(&model, 1);
                        // The blocks past the detector rest.
                        sep.rest_absent(true);
                        sep.presence.recorded = Some(Vec::new());
                        let mut out = vec![0.0; MAX_FRAMES * N_FFT];
                        let frames = 1 + (wav.len() - N_FFT) / HOP;
                        for first in (0..frames).step_by(MAX_FRAMES) {
                            let k = MAX_FRAMES.min(frames - first);
                            let heard = &wav[first * HOP..][..(k - 1) * HOP + N_FFT];
                            sep.frames(&model, &voice, heard, &mut out[..k * N_FFT]);
                        }
                        let activations = sep.presence.recorded.take().unwrap();
                        let bytes: Vec<u8> = activations
                            .iter()
                            .flat_map(|&v| half(v).to_le_bytes())
                            .collect();
                        std::fs::write(path.with_extension("act"), bytes).unwrap();
                    }
                });
            }
        });
    }

    /// The bits of `v` as an f16, rounded toward zero; what is too small gives zero
    /// and what is too large the largest.
    fn half(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = (bits >> 16) as u16 & 0x8000;
        match (bits >> 23 & 0xff) as i32 - 112 {
            ..=0 => sign,
            exponent @ 1..=30 => sign | (exponent as u16) << 10 | (bits >> 13) as u16 & 0x3ff,
            _ => sign | 0x7bff,
        }
    }

    // The frames with the speaker hold the input's share, those without are the
    // network's alone, or silent if they rest, whatever shares their call.
    #[test]
    fn original_joins_present_frames() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let frames = 20;
        let wav = synthetic_speech((frames - 1) * HOP + N_FFT);
        let present = |t: usize| (6..13).contains(&t);
        let run = |threads: usize, share: f32, rest: bool| {
            let mut sep = Separator::with_threads(&model, threads);
            sep.keep_original(share);
            sep.rest_absent(rest);
            sep.script_presence(present);
            let mut out = vec![0.0; frames * N_FFT];
            for at in (0..frames).step_by(5) {
                let wav = &wav[at * HOP..at * HOP + 4 * HOP + N_FFT];
                sep.frames(&model, &voice, wav, &mut out[at * N_FFT..(at + 5) * N_FFT]);
            }
            out
        };
        for rest in [false, true] {
            let mut want = run(1, 0.0, rest);
            for (t, frame) in want.as_chunks_mut::<N_FFT>().0.iter_mut().enumerate() {
                if present(t) {
                    for (i, o) in frame.iter_mut().enumerate() {
                        let x = wav[t * HOP + i] * model.hann[i] * model.hann[i];
                        *o = 0.75 * *o + 0.25 * x / GAIN;
                    }
                }
            }
            for threads in [1, 2] {
                let got = run(threads, 0.25, rest);
                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    assert!((a - b).abs() < 1e-5, "rest {rest}, sample {i}: {a} vs {b}");
                }
            }
        }
    }
}
