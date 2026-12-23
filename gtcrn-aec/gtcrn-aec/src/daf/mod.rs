//! DAF (delay-and-filter) AEC front end, a scalar Rust port of LocalVQE
//! `daf_frontend.cpp`. A frequency-domain block Kalman filter (N = 128
//! partitions of M = 128 samples) steered by three small GRU controllers, after
//! a GCC-PHAT coarse delay estimate. It produces the error `e` and the echo
//! estimate `yhat` that feed the GTCRN core.

#![expect(
    clippy::needless_range_loop,
    reason = "numeric kernels index by design"
)]

mod block;
mod drift;
mod gcc;

use crate::gguf::Gguf;
use block::Scratch;
use drift::Drift;
use gcc::GccEstimator;

const M: usize = 128;
const N: usize = 128;
const NFFT: usize = 256;
const NB: usize = 129;
const NBP: usize = 136; // NB padded to a multiple of 8 for the batched per-bin GRU
const K_ITER: usize = 2;
const A_DECAY: f32 = 0.999;
const P_INIT: f32 = 1e3;
const G_WIN: usize = 16384;
const G_HOP: usize = 8000;
const G_NFFT: usize = 32768;
const G_MAXLAG: usize = 16384;
const G_CONF_THR: f32 = 8.0;
const LOCK_AFTER: i64 = 56000;
/// Samples the reference is read ahead of where the delay estimate puts the
/// echo's direct path (32 ms), or half the delay when that is shorter: room
/// in the filter for the path to arrive a little earlier.
const REST: i64 = 4 * M as i64;
/// The fractional read's bounds, in samples of delay: the interpolator needs
/// half its taps after the position, and the ring holds `G_MAXLAG + M`. The
/// drift's offset is held within them, so `echo_delay` is the delay read.
/// An echo shorter than the interpolator's lookahead (a loopback) is read at
/// whole samples from its own delay instead, where nothing drifts.
const MIN_READ_DELAY: f64 = crate::fractional::LOOKAHEAD;
const MAX_READ_DELAY: f64 = (G_MAXLAG - 32) as f64;
/// A delay estimate this far (6 ms) from where the filter holds the echo is
/// the echo having moved, once `MOVE_AFTER` confident observations in a row
/// agree on it and the filter no longer holds the echo.
const MOVED: i64 = 96;
const MOVE_AFTER: u32 = 3;
/// Observations in a row (3 s of the far end talking) that find the echo
/// before the reference by one lag, within `MOVED`, after which the
/// reference counts as late: a ring read past its writes leads by a lag that
/// holds. A microphone played back or a voice the far end returns can lead
/// as steadily, so whoever reloads on it limits how often.
const LATE_AFTER: u32 = 6;
/// How alike the reference must be to itself, across the distance from a
/// lead to the causal echo's peak, for the lead to be that echo's alias: a
/// reference that repeats (a loop, a held tone) leads by a period.
const REPEATS: f64 = 0.5;
/// A filter that cancelled this much echo (dB) learned a path worth keeping
/// when the alignment moves away from it.
const LEARNED: f64 = 12.0;
/// GCC-PHAT steps per DAF block while an observation runs, so no callback
/// carries more than a small share of one.
const GCC_STEPS_PER_BLOCK: usize = 4;
/// Samples between the block that starts an observation and the block that
/// applies its result (18 blocks, 144 ms). Windows close this much earlier
/// than the delay schedule, so estimates and the lock take effect on the same
/// samples as a synchronous estimator would.
const GCC_LEAD: i64 = ((gcc::STEPS.div_ceil(GCC_STEPS_PER_BLOCK) - 1) * M) as i64;
// An observation must finish before the next window closes.
const _: () = assert!(gcc::STEPS.div_ceil(GCC_STEPS_PER_BLOCK) < G_HOP / M);

/// The read offsets the delay line serves beyond `shift`.
fn read_room(shift: i64) -> std::ops::RangeInclusive<f64> {
    let shift = shift as f64;
    (MIN_READ_DELAY - shift).min(0.0)..=MAX_READ_DELAY - shift
}

/// Where the filter held an echo path it had learned when the delay
/// estimate moved the alignment away from it.
#[derive(Clone, Copy)]
struct LeftPath {
    /// The echo's delay, in samples after the reference.
    lag: f64,
    /// The read's shift and fractional offset.
    shift: i64,
    offset: f64,
    /// Where the direct path was in the filter.
    position: f64,
    /// The stream position, for the drift since.
    seen: i64,
}

/// DAF front-end state + weights.
pub struct Daf {
    // weights
    g_ln_w: Vec<f32>,
    g_ln_b: Vec<f32>,
    g_wih: Vec<f32>,
    g_whh: Vec<f32>,
    g_bih: Vec<f32>,
    g_bhh: Vec<f32>,
    b_ln_w: Vec<f32>,
    b_ln_b: Vec<f32>,
    b_wih: Vec<f32>,
    b_whh: Vec<f32>,
    b_bih: Vec<f32>,
    b_bhh: Vec<f32>,
    p_ln_w: Vec<f32>,
    p_ln_b: Vec<f32>,
    p_wih: Vec<f32>,
    p_whh: Vec<f32>,
    p_bih: Vec<f32>,
    p_bhh: Vec<f32>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
    p_head_w: Vec<f32>,
    p_head_b: Vec<f32>,
    // adaptive filter state
    hr: Vec<f32>,
    hi: Vec<f32>,
    xr_r: Vec<f32>,
    xr_i: Vec<f32>,
    p: Vec<f32>,
    x_old: Vec<f32>,
    p_idx: usize,
    hg: Vec<f32>,
    hb: Vec<f32>,
    hp: Vec<f32>,
    // coarse delay
    estimator: GccEstimator,
    /// The last `G_WIN` samples the estimator observes, written at `ring_pos`.
    mic_ring: Vec<f32>,
    ref_ring: Vec<f32>,
    ring_pos: usize,
    /// A delay the estimator found away from the one followed, and how many
    /// observations in a row agreed on it.
    moved_to: Option<(i64, u32)>,
    /// The filter cancelled echo since the alignment last moved.
    learned: bool,
    /// The path learned before the last move, and the filter's weights and
    /// uncertainty for it: an estimate that returns there (the echo was gone
    /// a while, and near-end speech put the estimate elsewhere) gets the
    /// path back instead of learning it again.
    left: Option<LeftPath>,
    left_hr: Vec<f32>,
    left_hi: Vec<f32>,
    left_p: Vec<f32>,
    gcc_conf: f32,
    /// The lag the echo led its reference by, and the observations in a row
    /// that found it there.
    lead: Option<(i64, u32)>,
    cur_shift: i64,
    gcc_locked: bool,
    n_seen: i64,
    ref_dline: Vec<f32>,
    ref_dpos: usize,
    // clock drift, followed once locked
    drift: Drift,
    sc: Scratch,
}

impl Daf {
    /// # Errors
    /// If the model lacks a DAF tensor.
    pub fn new(gg: &Gguf) -> Result<Self, String> {
        let g = |n: &str| {
            gg.tensor(n)
                .map(|(d, _)| d.to_vec())
                .ok_or_else(|| format!("model lacks DAF tensor {n}"))
        };
        Ok(Self {
            g_ln_w: g("daf.glob.norm.ln.weight")?,
            g_ln_b: g("daf.glob.norm.ln.bias")?,
            g_wih: g("daf.glob.gru.weight_ih")?,
            g_whh: g("daf.glob.gru.weight_hh")?,
            g_bih: g("daf.glob.gru.bias_ih")?,
            g_bhh: g("daf.glob.gru.bias_hh")?,
            b_ln_w: g("daf.bins.norm.ln.weight")?,
            b_ln_b: g("daf.bins.norm.ln.bias")?,
            b_wih: g("daf.bins.gru.weight_ih")?,
            b_whh: g("daf.bins.gru.weight_hh")?,
            b_bih: g("daf.bins.gru.bias_ih")?,
            b_bhh: g("daf.bins.gru.bias_hh")?,
            p_ln_w: g("daf.part.ln.weight")?,
            p_ln_b: g("daf.part.ln.bias")?,
            p_wih: g("daf.part.gru.weight_ih")?,
            p_whh: g("daf.part.gru.weight_hh")?,
            p_bih: g("daf.part.gru.bias_ih")?,
            p_bhh: g("daf.part.gru.bias_hh")?,
            head_w: g("daf.head.weight")?,
            head_b: g("daf.head.bias")?,
            p_head_w: g("daf.part.head.weight")?,
            p_head_b: g("daf.part.head.bias")?,
            hr: vec![0.0; N * NB],
            hi: vec![0.0; N * NB],
            xr_r: vec![0.0; N * NB],
            xr_i: vec![0.0; N * NB],
            p: vec![P_INIT; N * NB],
            x_old: vec![0.0; M],
            p_idx: 0,
            hg: vec![0.0; 8],
            hb: vec![0.0; NBP * 16],
            hp: vec![0.0; N * 8],
            estimator: GccEstimator::new(),
            mic_ring: vec![0.0; G_WIN],
            ref_ring: vec![0.0; G_WIN],
            ring_pos: 0,
            moved_to: None,
            learned: false,
            left: None,
            left_hr: vec![0.0; N * NB],
            left_hi: vec![0.0; N * NB],
            left_p: vec![0.0; N * NB],
            gcc_conf: 0.0,
            lead: None,
            cur_shift: 0,
            gcc_locked: false,
            n_seen: 0,
            ref_dline: vec![0.0; G_MAXLAG + M],
            ref_dpos: 0,
            drift: Drift::new(),
            sc: Scratch::new(),
        })
    }

    /// Return to the freshly built state without allocating.
    pub fn reset(&mut self) {
        self.forget_echo_path();
        self.estimator.reset();
        self.mic_ring.fill(0.0);
        self.ref_ring.fill(0.0);
        self.ring_pos = 0;
        self.moved_to = None;
        self.learned = false;
        self.left = None;
        self.gcc_conf = 0.0;
        self.lead = None;
        self.cur_shift = 0;
        self.gcc_locked = false;
        self.n_seen = 0;
        self.ref_dline.fill(0.0);
        self.ref_dpos = 0;
        self.drift.reset();
    }

    /// Clear the Kalman filter, the reference spectra it holds and its
    /// controllers: what they learned belongs to another alignment.
    fn forget_echo_path(&mut self) {
        self.hr.fill(0.0);
        self.hi.fill(0.0);
        self.xr_r.fill(0.0);
        self.xr_i.fill(0.0);
        self.p.fill(P_INIT);
        self.x_old.fill(0.0);
        self.p_idx = 0;
        self.hg.fill(0.0);
        self.hb.fill(0.0);
        self.hp.fill(0.0);
    }

    /// Whether the states the output does not show are finite: with a broken one
    /// the filter's steps freeze, or the delay never locks.
    pub fn hidden_state_is_finite(&self) -> bool {
        [&self.hg, &self.hb, &self.hp]
            .into_iter()
            .all(|h| ops::all_finite(h))
            && self.estimator.is_finite()
    }

    fn apply_estimate(&mut self, e: gcc::DelayEstimate) {
        self.gcc_conf = e.confidence;
        let alias = e.confidence > G_CONF_THR
            && self.reference_repeats((e.lag + e.early_lag).unsigned_abs() as usize) >= REPEATS;
        self.lead = match self.lead {
            _ if !e.leads || alias => None,
            Some((lag, n)) if (lag - e.early_lag).abs() <= MOVED => {
                Some((lag, n.saturating_add(1)))
            }
            _ => Some((e.early_lag, 1)),
        };
        if self.gcc_locked {
            // Only estimates of the echo the filter holds tell the clocks'
            // rate; stray peaks in double talk or while the echo is gone do
            // not.
            let delay = e.lag_fine - self.cur_shift as f64;
            let held = self.drift.position().map(|at| at + self.drift.offset());
            // Without a recent verdict, as when the far end resumes after a
            // pause, an estimate at the held path neither counts nor clears.
            let at_held = held.is_some_and(|held| (delay - held).abs() <= MOVED as f64);
            match self.drift.cancelled() {
                Some(true) if e.confidence > G_CONF_THR && at_held => self.drift.estimate(delay),
                None if e.confidence > G_CONF_THR && at_held => {}
                _ => self.drift.forget_estimates(),
            }
            self.learned |= self.drift.erle().is_some_and(|erle| erle >= LEARNED);
            self.follow_estimate(e);
            return;
        }
        self.cur_shift = e.shift;
        if e.locked {
            self.lock_drift(e);
        }
        self.gcc_locked = e.locked;
    }

    /// Once locked, the delay controller. While the filter cancels echo about
    /// as well as it has, the echo it holds is where the estimate's other
    /// peaks are not: a reference that repeats itself (a phrase, a jingle) or
    /// near-end speech alike to it puts them there. Once it stops, `MOVE_AFTER`
    /// confident estimates in a row away from the echo it held move it:
    /// within the filter's first half, the filter learns the path there;
    /// elsewhere the read moves and the filter starts afresh. The path it
    /// leaves, if learned, is kept: an estimate that comes back to it (the
    /// echo was gone a while, and near-end speech moved the estimate) takes
    /// it back at once.
    fn follow_estimate(&mut self, e: gcc::DelayEstimate) {
        let read = self.cur_shift as f64 + self.drift.offset();
        let position = e.lag as f64 - read;
        let held = self.drift.position().unwrap_or(position);
        if e.confidence <= G_CONF_THR || (position - held).abs() <= MOVED as f64 {
            self.moved_to = None;
            return;
        }
        let agreed = match self.moved_to {
            Some((lag, n)) if (lag - e.lag).abs() <= MOVED => n + 1,
            _ => 1,
        };
        self.moved_to = Some((e.lag, agreed));
        if self.drift.holds() {
            return;
        }
        // A wrong return costs only until the next estimates move away. The
        // read must reach where the path was learned, drift included: a read
        // the delay line clamps would play the saved taps at another delay.
        if let Some(left) = self.left
            && (e.lag as f64 - (left.lag + self.drifted_since(left.seen))).abs() <= MOVED as f64
            && read_room(left.shift).contains(&(left.offset + self.drifted_since(left.seen)))
        {
            self.moved_to = None;
            self.return_to(left);
            return;
        }
        if agreed < MOVE_AFTER {
            return;
        }
        self.moved_to = None;
        if std::mem::take(&mut self.learned) {
            self.left = Some(LeftPath {
                lag: read + held,
                shift: self.cur_shift,
                offset: self.drift.offset(),
                position: held,
                seen: self.n_seen,
            });
            self.left_hr.copy_from_slice(&self.hr);
            self.left_hi.copy_from_slice(&self.hi);
            self.left_p.copy_from_slice(&self.p);
        }
        if (0.0..=(N * M / 2) as f64).contains(&position) {
            self.drift.forget_sweeps();
            self.drift.rest_at(position);
            // The filter is sure of a path that moved: uncertain again, it
            // learns the new one at its first speed.
            self.p.fill(P_INIT);
            return;
        }
        self.cur_shift = e.shift;
        self.forget_echo_path();
        self.drift.realign();
        self.lock_drift(e);
    }

    /// The echo is back where the filter had learned it: read there, the
    /// clocks' drift since included, with the weights it had.
    fn return_to(&mut self, left: LeftPath) {
        let drifted = self.drifted_since(left.seen);
        if left.shift != self.cur_shift {
            // The reference spectra held belong to the other alignment.
            self.forget_echo_path();
            self.cur_shift = left.shift;
        }
        self.hr.copy_from_slice(&self.left_hr);
        self.hi.copy_from_slice(&self.left_hi);
        self.p.copy_from_slice(&self.left_p);
        self.drift.realign();
        self.drift.lock_at(
            left.offset + drifted + left.position,
            left.offset + drifted,
            read_room(left.shift),
        );
        self.left = None;
        self.learned = true;
    }

    /// The read reached the earliest it can be at this shift while the echo
    /// keeps drifting earlier (it was locked for a shorter path, or drifted
    /// for long): read from a shift `REST` before the echo, the filter
    /// learning afresh there, when that leaves the read a block more room.
    fn make_room_earlier(&mut self) {
        let Some(delay) = self.echo_delay() else {
            return;
        };
        let shift = ((delay as i64 - REST).max(0) / M as i64) * M as i64;
        if (shift as f64) < self.cur_shift as f64 + self.drift.offset() + M as f64 {
            return;
        }
        self.cur_shift = shift;
        self.forget_echo_path();
        self.drift.realign();
        self.drift
            .lock_at(delay - shift as f64, 0.0, read_room(shift));
        self.learned = false;
    }

    /// How far the clocks moved the echo since stream position `seen`.
    fn drifted_since(&self, seen: i64) -> f64 {
        (self.n_seen - seen) as f64 * self.drift.rate()
    }

    /// Write one block into the estimator's rings.
    fn feed_rings(&mut self, mic: &[f32], reference: &[f32]) {
        let at = self.ring_pos;
        self.mic_ring[at..at + M].copy_from_slice(mic);
        self.ref_ring[at..at + M].copy_from_slice(reference);
        self.ring_pos = (at + M) % G_WIN;
    }

    /// How alike the reference in the observed window is to itself
    /// `distance` samples apart, from -1 to 1; 0 where the window is too
    /// short to tell.
    fn reference_repeats(&self, distance: usize) -> f64 {
        if distance == 0 || distance >= G_WIN {
            return 0.0;
        }
        // Oldest first from `ring_pos`.
        let at = |k: usize| f64::from(self.ref_ring[(self.ring_pos + k) % G_WIN]);
        let (mut cross, mut late, mut early) = (0.0, 0.0, 0.0);
        for k in distance..G_WIN {
            let (x, y) = (at(k), at(k - distance));
            cross += x * y;
            late += x * x;
            early += y * y;
        }
        cross / ((late * early).sqrt() + 1e-30)
    }

    /// Start an observation of the rings' window, effective at `seen`.
    fn observe(&mut self, seen: i64) -> bool {
        let (mic_newer, mic_older) = self.mic_ring.split_at(self.ring_pos);
        let (ref_newer, ref_older) = self.ref_ring.split_at(self.ring_pos);
        self.estimator
            .start([mic_older, mic_newer], [ref_older, ref_newer], seen)
    }

    /// The clocks' rate the drift loop follows, in samples per sample.
    #[cfg(test)]
    pub(crate) fn drift_rate(&self) -> f64 {
        self.drift.rate()
    }

    /// Whether the echo has kept arriving before the reference: the host
    /// hands the reference late, which no filter can cancel, until it
    /// realigns its buffers.
    pub fn reference_late(&self) -> bool {
        self.lead.is_some_and(|(_, n)| n >= LATE_AFTER)
    }

    /// Where the echo's direct path arrives now, in samples after the
    /// reference; `None` until the delay locks.
    pub fn echo_delay(&self) -> Option<f64> {
        let rest = self.drift.rest().filter(|_| self.gcc_locked)?;
        Some(self.cur_shift as f64 + self.drift.offset() + rest)
    }

    /// Follow the drift from where the estimate locking found the echo's
    /// direct path.
    fn lock_drift(&mut self, e: gcc::DelayEstimate) {
        self.drift
            .lock_at((e.lag - e.shift) as f64, 0.0, read_room(e.shift));
    }

    /// Whether an observation window closes in this block, on a schedule
    /// advanced by `lead` samples.
    fn window_closes(&self, lead: i64) -> bool {
        let n = self.n_seen + lead;
        n >= G_WIN as i64 && ((n - G_WIN as i64) % G_HOP as i64) < M as i64
    }

    /// Process `hop` samples (a multiple of M): mic+ref -> e (echo removed) + yhat.
    pub fn process(
        &mut self,
        mic: &[f32],
        r#ref: &[f32],
        hop: usize,
        e_out: &mut [f32],
        yhat_out: &mut [f32],
    ) {
        let dl = self.ref_dline.len();
        let mut o = 0;
        while o < hop {
            self.feed_rings(&mic[o..o + M], &r#ref[o..o + M]);
            for i in 0..M {
                self.ref_dline[(self.ref_dpos + i) % dl] = r#ref[o + i];
            }
            self.n_seen += M as i64;
            if self.window_closes(GCC_LEAD) && !self.estimator.busy() {
                self.observe(self.n_seen + GCC_LEAD);
            }
            if let Some(e) = self.estimator.advance(GCC_STEPS_PER_BLOCK) {
                self.apply_estimate(e);
            }
            let mut xs = [0.0f32; M];
            let delay = self.cur_shift as f64 + self.drift.offset();
            if self.gcc_locked && delay >= MIN_READ_DELAY {
                for i in 0..M {
                    let pos = self.ref_dpos as i64 + i as i64;
                    xs[i] = self.drift.reader.read(&self.ref_dline, pos, delay);
                }
            } else {
                let whole = if self.gcc_locked {
                    delay.round() as i64
                } else {
                    self.cur_shift
                };
                for i in 0..M {
                    let idx = self.ref_dpos as i64 + i as i64 - whole;
                    xs[i] = if self.n_seen - M as i64 + i as i64 >= whole {
                        self.ref_dline[(idx.rem_euclid(dl as i64)) as usize]
                    } else {
                        0.0
                    };
                }
            }
            self.ref_dpos = (self.ref_dpos + M) % dl;
            // A muted microphone holds no echo to learn from: adapting on it
            // would unlearn the echo path the voice needs when it returns.
            let d = &mic[o..o + M];
            let adapt = !ops::is_silent(d);
            self.block(d, &xs, &mut e_out[o..o + M], adapt);
            self.drift.block(&xs, d, &e_out[o..o + M], adapt);
            if self.drift.advance_block() {
                self.make_room_earlier();
            }
            o += M;
        }
        for i in 0..hop {
            yhat_out[i] = mic[i] - e_out[i];
        }
    }

    /// Whole-clip GCC to freeze the bulk delay before filtering (removes onset).
    ///
    /// # Panics
    /// If `n` exceeds the length of `mic` or `ref`.
    pub fn prime_delay(&mut self, mic: &[f32], r#ref: &[f32], n: usize) {
        self.reset();
        let (mut best, mut best_conf) = (gcc::DelayEstimate::default(), 0.0f32);
        let mut o = 0;
        while o + M <= n {
            self.feed_rings(&mic[o..o + M], &r#ref[o..o + M]);
            self.n_seen += M as i64;
            if self.window_closes(0) {
                // Every observation counts here, so reopen the lock first.
                self.estimator.estimate.locked = false;
                if self.observe(self.n_seen) {
                    let e = self.estimator.advance(gcc::STEPS);
                    self.apply_estimate(e.expect("an observation completes in STEPS"));
                }
                self.gcc_locked = false;
                if self.gcc_conf > best_conf {
                    best_conf = self.gcc_conf;
                    best = self.estimator.estimate;
                }
            }
            o += M;
        }
        self.reset();
        if best_conf > G_CONF_THR {
            self.cur_shift = best.shift;
            self.gcc_locked = true;
            self.lock_drift(best);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Streamer, test_model};

    #[test]
    fn hidden_fault_resets_the_streamer() {
        let m = test_model::model();
        let mut s = Streamer::new(&m).unwrap();
        for value in [f32::NAN, f32::INFINITY] {
            for at in 0..8 + 16 + 8 {
                s.reset();
                match at {
                    0..8 => s.daf.hg[at] = value,
                    8..24 => s.daf.hb[at - 8] = value,
                    _ => s.daf.hp[at - 24] = value,
                }
                s.process_hop(&m, &[0.1; Streamer::HOP], &[0.1; Streamer::HOP]);
                let mut states = s.daf.hg.iter().chain(&s.daf.hb).chain(&s.daf.hp);
                assert!(states.all(|v| v.is_finite()), "{value} at {at}");
            }
        }
        s.daf.estimator.estimate.confidence = f32::NAN;
        s.process_hop(&m, &[0.1; Streamer::HOP], &[0.1; Streamer::HOP]);
        assert!(s.daf.estimator.is_finite());
    }
}
