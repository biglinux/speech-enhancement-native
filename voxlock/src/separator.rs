//! The separator, a batch of 512-sample frames at a time: STFT,
//! time-frequency map of the mixture against the voice sample, per-band features
//! and cross-attention to the speaker, six blocks of a time LSTM per band and a
//! BiLSTM across the bands, the per-band mask estimator and the windowed inverse
//! STFT. Only the time LSTMs carry state from frame to frame, so every product
//! but their recurrent one takes all bands of all frames as one batch.

use crate::enroll::{SAMPLE_FRAMES, SPK_FRAMES, Voice};
use crate::linear::{Int8, Linear, Work};
use crate::math::{layer_norm, sigmoid, softmax, tanh_all};
use crate::tensors::Tensors;
use crate::{BAND_WIDTHS, BANDS, BLOCKS, FEAT, HEADS, HIDDEN, HOP, Model, N_FFT, N_FREQ};
use plugin_guard::no_unwind;
use realfft::num_complex::Complex;
use std::arch::x86_64::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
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

/// The linear layer `name`, its weight shaped `[rows, cols]` or `[rows, cols, 1]`.
fn linear(t: &Tensors, name: &str, shape: &[usize]) -> Result<Linear, String> {
    let w = t.int8(&format!("{name}.weight"), shape)?;
    let b = t.get(&format!("{name}.bias"), &shape[..1])?;
    Ok(Linear::new(&w, b, false))
}

impl Lstm {
    /// `uint8` gives both matrices uint8 activations.
    fn load(t: &Tensors, rnn: &str, suffix: &str, uint8: bool) -> Result<Self, String> {
        let b_ih = t.get(&format!("{rnn}.bias_ih_l0{suffix}"), &[GATES])?;
        let b_hh = t.get(&format!("{rnn}.bias_hh_l0{suffix}"), &[GATES])?;
        let ih = t.int8(&format!("{rnn}.weight_ih_l0{suffix}"), &[GATES, FEAT])?;
        let hh = t.int8(&format!("{rnn}.weight_hh_l0{suffix}"), &[GATES, HIDDEN])?;
        Ok(Self {
            ih: Linear::new(
                &ih,
                b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect(),
                uint8,
            ),
            hh: Linear::new(&hh, Vec::new(), uint8),
        })
    }
}

impl Weights {
    pub fn load(t: &Tensors) -> Result<Self, String> {
        // The band BiLSTM takes uint8 activations where `vpdpbusd` multiplies them
        // exactly; plain AVX2 has only the saturating `vpmaddubsw`.
        let band_u8 = std::is_x86_feature_detected!("avxvnni");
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
                time: Lstm::load(t, &format!("{p}.band_rnn.rnn"), "", false)?,
                time_proj: linear(t, &format!("{p}.band_rnn.proj"), &[FEAT, HIDDEN])?,
                band_g: t.get(&format!("{p}.band_comm.norm.weight"), &[FEAT])?,
                band_b: t.get(&format!("{p}.band_comm.norm.bias"), &[FEAT])?,
                forward: Lstm::load(t, &format!("{p}.band_comm.rnn"), "", band_u8)?,
                backward: Lstm::load(t, &format!("{p}.band_comm.rnn"), "_reverse", band_u8)?,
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
/// `r` its recurrent ones. `ops::sigmoid8` and `tanh8` give `math::sigmoid` and
/// `tanh` lane for lane.
#[target_feature(enable = "avx")]
fn cell(g: &[f32], r: &[f32], h: &mut [f32], c: &mut [f32]) {
    let (g, r) = (&g[..GATES], &r[..GATES]);
    let (h, c) = (&mut h[..HIDDEN], &mut c[..HIDDEN]);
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
            let i = ops::sigmoid8(gate[0]);
            let f = ops::sigmoid8(gate[1]);
            let u = ops::tanh8(gate[2]);
            let o = ops::sigmoid8(gate[3]);
            let cn = _mm256_add_ps(
                _mm256_mul_ps(f, _mm256_loadu_ps(c.as_ptr().add(j))),
                _mm256_mul_ps(i, u),
            );
            _mm256_storeu_ps(c.as_mut_ptr().add(j), cn);
            _mm256_storeu_ps(h.as_mut_ptr().add(j), _mm256_mul_ps(o, ops::tanh8(cn)));
        }
    }
}

/// One head's attention from query `q` over the voice sample's frames into `out`:
/// keys `[d][frame]` and values `[frame][d]` of `head`, int16 with their scales.
/// Each accumulator sums in the order of the plain loops, so the bits match them.
#[target_feature(enable = "avx2")]
fn attend(q: &[f32], voice: &Voice, head: usize, scores: &mut [f32], out: &mut [f32]) {
    let k = &voice.k[head * DH * SPK_FRAMES..(head + 1) * DH * SPK_FRAMES];
    let v = &voice.v[head * SPK_FRAMES * DH..(head + 1) * SPK_FRAMES * DH];
    let v_scale = &voice.v_scale[head * SPK_FRAMES..(head + 1) * SPK_FRAMES];
    let a: [f32; DH] = std::array::from_fn(|d| q[d] * voice.k_scale[head * DH + d]);
    let att = &mut scores[..SPK_FRAMES];
    let mut t0 = 0;
    while t0 + 8 <= SPK_FRAMES {
        let c = if t0 + 32 <= SPK_FRAMES { 4 } else { 1 };
        let mut acc = [_mm256_setzero_ps(); 4];
        for d in 0..DH {
            let ad = _mm256_set1_ps(a[d]);
            for j in 0..c {
                let row = &k[d * SPK_FRAMES + t0 + 8 * j..][..8];
                // SAFETY: `row` holds 8 values.
                let kv = unsafe { _mm_loadu_si128(row.as_ptr().cast()) };
                let kv = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(kv));
                acc[j] = _mm256_add_ps(acc[j], _mm256_mul_ps(ad, kv));
            }
        }
        for j in 0..c {
            // SAFETY: `t0 + 8·c <= SPK_FRAMES`.
            unsafe { _mm256_storeu_ps(att.as_mut_ptr().add(t0 + 8 * j), acc[j]) };
        }
        t0 += 8 * c;
    }
    for t in t0..SPK_FRAMES {
        let mut s = 0.0;
        for d in 0..DH {
            s += a[d] * f32::from(k[d * SPK_FRAMES + t]);
        }
        att[t] = s;
    }
    softmax(att);
    let mut acc = [_mm256_setzero_ps(); DH / 8];
    for t in 0..SPK_FRAMES {
        let p = _mm256_set1_ps(att[t] * v_scale[t]);
        for j in 0..DH / 8 {
            let row = &v[t * DH + 8 * j..][..8];
            // SAFETY: `row` holds 8 values.
            let vv = unsafe { _mm_loadu_si128(row.as_ptr().cast()) };
            let vv = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(vv));
            acc[j] = _mm256_add_ps(acc[j], _mm256_mul_ps(p, vv));
        }
    }
    for j in 0..DH / 8 {
        let o = &mut out[8 * j..][..8];
        // SAFETY: `o` holds 8 values.
        unsafe { _mm256_storeu_ps(o.as_mut_ptr(), acc[j]) };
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
            work: Work::new(vectors),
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
    #[allow(clippy::mut_from_ref)]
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
    /// Frame groups of each BiLSTM direction.
    frame_groups: usize,
}

/// How long a thread spins for the other's task before it sleeps: a real-time
/// caller that only spins would keep a preempted worker off its CPU.
const SPIN: Duration = Duration::from_micros(50);

impl Job<'_> {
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
                futex_wait(&self.progress, seen);
            }
            self.sleepers.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Sleeps while `word` holds `seen`, at most a millisecond, so a missed wake or
/// a failure flag costs no more.
fn futex_wait(word: &AtomicU32, seen: u32) {
    let timeout = libc::timespec {
        tv_sec: 0,
        tv_nsec: 1_000_000,
    };
    // SAFETY: `word` is a live, aligned u32 and `timeout` a valid timespec; the
    // kernel only reads them. Any return, a wake, a timeout or a changed word,
    // sends the caller back to its checks.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
            seen,
            &raw const timeout,
        );
    }
}

fn futex_wake(word: &AtomicU32) {
    // SAFETY: `word` is a live, aligned u32.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
            i32::MAX,
        );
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
    workers: Vec<Worker>,
    /// Frames per call at most.
    capacity: usize,
    /// Whether the workers run at the caller's scheduling priority yet.
    prioritized: bool,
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
    /// fastest first, the thread that calls [`Self::frames`] on the first during
    /// each call, and batches of three frames per thread, so that each thread's
    /// products keep the rows per weight load of two threads at [`MAX_FRAMES`].
    pub fn with_threads(model: &Model, threads: usize) -> Self {
        let threads = threads.max(1);
        let cpus = ops::cpus::by_speed().0;
        let mut sep = Self::spawn(
            model,
            threads,
            MAX_FRAMES.max(3 * threads),
            &cpus[1.min(cpus.len())..],
        );
        sep.caller_cpu = cpus.first().copied();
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
                });
                let mut scratch = Scratch::new(model, capacity);
                let mb = Arc::clone(&mailbox);
                let pin = (!pins.is_empty()).then(|| pins[(i - 1) % pins.len()]);
                let thread = std::thread::Builder::new()
                    .name("voxlock".into())
                    .spawn(move || {
                        if let Some(cpu) = pin {
                            ops::cpus::pin(cpu);
                        }
                        serve(&mb, &mut scratch);
                    })
                    .expect("spawn a separator thread");
                Worker { thread, mailbox }
            })
            .collect();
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
            workers,
            capacity,
            prioritized: false,
            placement: None,
            caller_cpu: None,
        }
    }

    /// Frames per call at most.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Forgets the stream: the time LSTMs start again from zero.
    pub fn reset(&mut self) {
        self.h.fill(0.0);
        self.c.fill(0.0);
    }

    /// Separates `out.len() / 512` consecutive frames, at most [`Self::capacity`], for
    /// `voice`: `wav` holds them at a hop of 128 samples, and `out` receives each
    /// Hann-windowed output frame to overlap-add.
    pub fn frames(&mut self, model: &Model, voice: &Voice, wav: &[f32], out: &mut [f32]) {
        let k = out.len() / N_FFT;
        assert!(
            (1..=self.capacity).contains(&k)
                && out.len() == k * N_FFT
                && wav.len() == (k - 1) * HOP + N_FFT
        );
        // Kept beside its pinned workers for the call only, so that a separator
        // made later on this thread does not spawn its workers onto this CPU.
        let _pinned = self.caller_cpu.map(ops::cpus::Pinned::new);
        if !self.prioritized {
            for w in &self.workers {
                share_priority(&w.thread);
            }
            self.prioritized = true;
        }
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
            claimed: std::array::from_fn(|_| AtomicUsize::new(0)),
            finished: std::array::from_fn(|_| AtomicUsize::new(0)),
            progress: AtomicU32::new(0),
            sleepers: AtomicU32::new(0),
            failed: AtomicBool::new(false),
            done: AtomicUsize::new(0),
            groups: self.workers.len() + 1,
            frame_groups: (self.workers.len() + 1).div_ceil(2).min(k),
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
        assert!(
            !job.failed.load(Ordering::Acquire),
            "the separator thread failed"
        );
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
        for w in self.workers.drain(..) {
            w.mailbox.stop.store(true, Ordering::Release);
            w.thread.thread().unpark();
            let _ = w.thread.join();
        }
    }
}

/// Where the worker may run while the caller is on each CPU: the CPUs this
/// process may use, less the caller's core and its SMT siblings, which share
/// the multiplier the products wait on.
struct Placement {
    /// By CPU; `None` where no other core is left.
    away: Vec<Option<libc::cpu_set_t>>,
    /// The caller's CPU the worker's affinity was last set for.
    last: Option<usize>,
}

impl Placement {
    fn new() -> Self {
        // SAFETY: zero is an empty `cpu_set_t`, and the call fills `allowed`.
        let mut allowed: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of::<libc::cpu_set_t>();
        // SAFETY: `allowed` is a valid, writable `cpu_set_t` of `size` bytes.
        if unsafe { libc::sched_getaffinity(0, size, &mut allowed) } != 0 {
            return Self {
                away: Vec::new(),
                last: None,
            };
        }
        let cpus = 8 * size;
        let away = (0..cpus)
            .map(|cpu| {
                // SAFETY: `cpu` is below the set's `cpus` bits.
                if !unsafe { libc::CPU_ISSET(cpu, &allowed) } {
                    return None;
                }
                let mut set = allowed;
                for s in siblings(cpu).into_iter().filter(|&s| s < cpus) {
                    // SAFETY: `s` is below the set's `cpus` bits.
                    unsafe { libc::CPU_CLR(s, &mut set) };
                }
                // SAFETY: `set` is a valid `cpu_set_t`.
                (unsafe { libc::CPU_COUNT(&set) } > 0).then_some(set)
            })
            .collect();
        Self { away, last: None }
    }

    /// Keeps the worker off the caller's core; false when no other core is left,
    /// and the caller runs the call alone.
    fn place(&mut self, worker: &JoinHandle<()>) -> bool {
        use std::os::unix::thread::JoinHandleExt;
        // SAFETY: no preconditions; it reads the CPU from the vDSO.
        let Ok(cpu) = usize::try_from(unsafe { libc::sched_getcpu() }) else {
            return true;
        };
        let Some(Some(set)) = self.away.get(cpu) else {
            return self.away.is_empty();
        };
        if self.last != Some(cpu) {
            // SAFETY: the worker's handle is live while its `JoinHandle` exists,
            // and `set` is a valid `cpu_set_t` of the size passed.
            unsafe {
                libc::pthread_setaffinity_np(
                    worker.as_pthread_t(),
                    std::mem::size_of::<libc::cpu_set_t>(),
                    set,
                );
            }
            self.last = Some(cpu);
        }
        true
    }
}

/// `cpu` and its SMT siblings, from sysfs; `cpu` alone if that is unreadable.
fn siblings(cpu: usize) -> Vec<usize> {
    let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
    let list = std::fs::read_to_string(path).unwrap_or_default();
    let mut out = Vec::new();
    for part in list.trim().split(',') {
        let mut ends = part.splitn(2, '-').map(|v| v.parse::<usize>());
        match (ends.next(), ends.next()) {
            (Some(Ok(a)), None) => out.push(a),
            (Some(Ok(a)), Some(Ok(b))) if a <= b => out.extend(a..=b),
            _ => {}
        }
    }
    if !out.contains(&cpu) {
        out.push(cpu);
    }
    out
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

/// Runs the worker at the calling thread's real-time policy and priority, which
/// the audio thread of a host has, where the process may set it: the caller
/// waits for any task the worker has taken.
fn share_priority(worker: &JoinHandle<()>) {
    use std::os::unix::thread::JoinHandleExt;
    let mut policy = 0;
    // SAFETY: plain value types; zero is a valid `sched_param`.
    let mut param: libc::sched_param = unsafe { std::mem::zeroed() };
    // SAFETY: `pthread_self` is the live calling thread and the out-parameters
    // are valid; the worker's handle is live while `JoinHandle` exists.
    unsafe {
        if libc::pthread_getschedparam(libc::pthread_self(), &mut policy, &mut param) == 0
            && policy != libc::SCHED_OTHER
        {
            libc::pthread_setschedparam(worker.as_pthread_t(), policy, &param);
        }
    }
}

/// Phases of a call: the spectra, the band front end with the first time LSTM,
/// then per block the BiLSTM directions and the band projection with the next
/// block's time LSTM, or the masker after the last, and the inverse STFT.
const PHASES: usize = 2 * BLOCKS + 3;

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
    let k = job.k;
    for p in 0..PHASES {
        let tasks = if p == 0 || p == PHASES - 1 {
            k
        } else if p % 2 == 0 {
            2 * job.frame_groups
        } else {
            job.groups
        };
        loop {
            assert!(
                !job.failed.load(Ordering::Acquire),
                "another separator thread failed"
            );
            let task = job.claimed[p].fetch_add(1, Ordering::AcqRel);
            if task >= tasks {
                break;
            }
            // SAFETY: phase `p` gives task `task` to this thread alone.
            unsafe { run_task(me, job, p, task) };
            job.finished[p].fetch_add(1, Ordering::AcqRel);
            job.progress.fetch_add(1, Ordering::AcqRel);
            if job.sleepers.load(Ordering::Acquire) > 0 {
                futex_wake(&job.progress);
            }
        }
        job.wait(p, tasks);
    }
}

/// Task `task` of phase `p`: frame `task` in the first and last phases, BiLSTM
/// direction `task % 2` over frame group `task / 2`, or band group `task`.
///
/// # Safety
/// The CPU must support AVX2 and FMA, and no other thread may run the same task
/// or a task of another phase meanwhile.
#[target_feature(enable = "avx2,fma")]
unsafe fn run_task(me: &mut Scratch, job: &Job, p: usize, task: usize) {
    // SAFETY: the caller's contract.
    unsafe {
        match p {
            0 => spectrum(me, job, task),
            1 => {
                front(me, job, task);
                time_lstm(me, job, task, 0);
            }
            p if p == PHASES - 1 => synthesis(me, job, task),
            p if p % 2 == 0 => band_lstm(me, job, task, p / 2 - 1),
            p => {
                let j = p / 2 - 1;
                band_proj(me, job, task, j);
                if j + 1 < BLOCKS {
                    time_lstm(me, job, task, j + 1);
                } else {
                    masker(me, job, task);
                }
            }
        }
    }
}

/// The bands of group `g`.
fn group_bands(job: &Job, g: usize) -> std::ops::Range<usize> {
    g * BANDS / job.groups..(g + 1) * BANDS / job.groups
}

/// The vectors of band group `g`, `[band][frame]`.
fn group_vectors(job: &Job, g: usize) -> std::ops::Range<usize> {
    let b = group_bands(job, g);
    b.start * job.k..b.end * job.k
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
    let (bands, mine) = (group_bands(job, g), group_vectors(job, g));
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
    let (blk, k) = (&job.model.sep.blocks[j], job.k);
    let (bands, mine) = (group_bands(job, g), group_vectors(job, g));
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
    let (blk, k) = (&job.model.sep.blocks[j], job.k);
    let (d, fg) = (task % 2, task / 2);
    let first = fg * k / job.frame_groups;
    let kg = (fg + 1) * k / job.frame_groups - first;
    // SAFETY: no task writes `x` in this phase.
    let all = unsafe { job.x.all() };
    // `normed`, `gates`: the group's vectors, `[band][frame of the group]`.
    for tg in 0..kg {
        let t = first + tg;
        let frame = |i: usize| &all[(i * k + t) * FEAT..(i * k + t + 1) * FEAT];
        let count = (BANDS * FEAT) as f32;
        let mean = (0..BANDS).flat_map(frame).sum::<f32>() / count;
        let var = (0..BANDS)
            .flat_map(frame)
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f32>()
            / count;
        let sd = (var + 1e-5).sqrt();
        for i in 0..BANDS {
            let (v, u) = (i * k + t, i * kg + tg);
            for e in 0..FEAT {
                me.normed[u * FEAT + e] =
                    (all[v * FEAT + e] - mean) / sd * blk.band_g[e] + blk.band_b[e];
            }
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
    let mine = group_vectors(job, g);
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
    let (w, k) = (&job.model.sep, job.k);
    let (bands, mine) = (group_bands(job, g), group_vectors(job, g));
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
            let at = t * N_FREQ + s;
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
    use crate::tests::{skipped, synthetic_model, synthetic_speech};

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
        sep.reset();
        sep.frames(&model, &voice, &wav, &mut out);
        assert_eq!(out, want);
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
}
