//! Clock drift between the reference and the microphone, followed once the
//! bulk delay locks: the reference is read at a fractional delay that moves
//! with the echo, so the Kalman filter sees a still echo path.
//!
//! The round-robin constraint hands over each partition's constrained
//! spectrum once per sweep. Summed over the partitions, their cross spectrum
//! against the last sweep that cancelled echo is the correlation of the two
//! impulse responses, whose peak says how far the whole response moved: the
//! room is measured as one shape, so no single tap among comparable ones
//! decides. Only sweeps in which the filter cancels echo count: a filter
//! learning, holding noise, or frozen by double talk says nothing of the
//! clocks.

use super::{M, N, NB, NFFT};
use crate::fractional::FractionalDelay;
use std::f64::consts::PI;
use std::ops::RangeInclusive;

/// Share of the position error corrected per second between the sweeps
/// that measured it (a far end in short bursts measures seconds apart), and
/// the most one measurement corrects.
const KP: f64 = 0.2;
const MAX_CORRECTION: f64 = 0.5;
/// Sweeps whose measured delay the rate is fitted to, and the fewest that
/// make a fit.
const TRACK: usize = 12;
const MIN_TRACK: usize = 5;
/// Delay estimates (every 0.5 s) whose line seeds the rate, and the fewest
/// that do: a filter lagging fast drift measures a share of the move.
const COARSE: usize = 16;
const MIN_COARSE: usize = 8;
/// The estimates seed the rate when they lie within this RMS of their line,
/// in samples, and their slope differs from the rate by `RESEED` plus three
/// standard errors, as both halves' slopes agree.
const COARSE_FIT: f64 = 4.0;
const RESEED: f64 = 10e-6;
/// An estimate this far from the estimates' line, in samples, starts the
/// line again: the path jumped, or the estimate is a stray peak.
const COARSE_JUMP: f64 = 12.0;
/// The largest drift followed, 1000 ppm, as samples per sample.
const MAX_RATE: f64 = 1e-3;
/// Lags searched for the response's move between two sweeps: what the
/// largest drift moves it in one, and some.
const SEARCH: i64 = 24;
/// A sweep cancels echo when, over its blocks with the far end playing, the
/// residual is this many dB under the microphone...
const CANCEL_DB: f64 = 3.0;
/// ...and the far end played in at least this many of its blocks.
const ACTIVE_BLOCKS: u32 = N as u32 / 4;
/// A block whose reference energy is under this share of the loudest recent
/// one is the far end quiet.
const QUIET_REFERENCE: f64 = 0.01;
/// Per block, how much of the loudest reference energy is kept (about 6 s).
const LOUDEST_DECAY: f64 = 0.999;
/// The filter holds the echo while a sweep cancels within this many dB of
/// the best recent one, which loses this many dB per sweep.
const HOLD_RANGE: f64 = 18.0;
const BEST_DECAY: f64 = 0.2;
/// Samples a judged sweep's verdict lasts (4 s): an echo that moved may leave
/// no sweep to judge.
const HOLD_FOR: f64 = 4.0 * 16000.0;
/// A move whose correlation peak is under this share of the responses'
/// energy is a response that changed shape, not one that moved.
const COHERENT: f64 = 0.5;
/// A measured delay this far in samples from where the measured delays put
/// the echo is a step, once they lie within `SETTLED` of their line, or
/// after sweeps that measured none (double talk, the far end quiet, a muted
/// microphone): the path moved, it did not drift.
const STEP: f64 = 4.0;
const SETTLED: f64 = 1.0;

/// Samples a sweep takes while the filter adapts throughout.
const SWEEP: f64 = (N * M) as f64;

/// Weight of bin `k` of a real spectrum's half: the bins between DC and
/// Nyquist stand for their mirror too.
fn bin_weight(k: usize) -> f64 {
    if k == 0 || k == NB - 1 { 1.0 } else { 2.0 }
}

/// Delays measured at stream positions, and the line through them.
struct Track<const LEN: usize> {
    points: [(f64, f64); LEN],
    len: usize,
    at: usize,
}

/// A track's line: its slope and the slope's standard error, its value at
/// the position asked, and the points' RMS distance from it.
struct Line {
    slope: f64,
    slope_error: f64,
    value: f64,
    rms: f64,
}

impl<const LEN: usize> Track<LEN> {
    fn new() -> Self {
        Self {
            points: [(0.0, 0.0); LEN],
            len: 0,
            at: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.at = 0;
    }

    fn push(&mut self, t: f64, delay: f64) {
        self.points[self.at] = (t, delay);
        self.at = (self.at + 1) % LEN;
        self.len = (self.len + 1).min(LEN);
    }

    /// Move every delay by `by`: the path stepped, and its drift goes on.
    fn shift(&mut self, by: f64) {
        for (_, d) in &mut self.points[..self.len] {
            *d += by;
        }
    }

    /// The points from the oldest, skipping `skip` and taking `take`.
    fn span(&self, skip: usize, take: usize) -> impl Iterator<Item = (f64, f64)> + Clone + '_ {
        let oldest = if self.len < LEN { 0 } else { self.at };
        (skip..(skip + take).min(self.len)).map(move |i| self.points[(oldest + i) % LEN])
    }

    /// The least-squares line through the points, once there are two.
    fn line(&self, t: f64) -> Option<Line> {
        fit(self.span(0, self.len), t)
    }

    /// The lines through the older and the newer half of the points.
    fn halves(&self, t: f64) -> Option<(Line, Line)> {
        let half = self.len / 2;
        Some((
            fit(self.span(0, half), t)?,
            fit(self.span(half, self.len - half), t)?,
        ))
    }
}

/// The least-squares line through `points`, once there are two at different
/// positions; its value is taken at `t`.
fn fit(points: impl Iterator<Item = (f64, f64)> + Clone, t: f64) -> Option<Line> {
    let count = points.clone().count() as f64;
    if count < 2.0 {
        return None;
    }
    let mean_t = points.clone().map(|p| p.0).sum::<f64>() / count;
    let mean_d = points.clone().map(|p| p.1).sum::<f64>() / count;
    let (mut cross, mut spread) = (0.0, 0.0);
    for (pt, d) in points.clone() {
        cross += (pt - mean_t) * (d - mean_d);
        spread += (pt - mean_t) * (pt - mean_t);
    }
    if spread <= 0.0 {
        return None;
    }
    let slope = cross / spread;
    let squares = points
        .map(|(pt, d)| (d - mean_d - slope * (pt - mean_t)).powi(2))
        .sum::<f64>();
    let slope_error = if count > 2.0 {
        (squares / (count - 2.0) / spread).sqrt()
    } else {
        f64::INFINITY
    };
    Some(Line {
        slope,
        slope_error,
        value: mean_d + slope * (t - mean_t),
        rms: (squares / count).sqrt(),
    })
}

/// The fractional reference read and the loop that moves it with the echo.
pub(super) struct Drift {
    pub reader: FractionalDelay,
    /// Extra delay of the read beyond the locked shift, in samples, within
    /// `room`, the offsets the delay line can serve.
    offset: f64,
    room: RangeInclusive<f64>,
    /// Samples per sample the offset moves by: the slope of `track`.
    rate: f64,
    /// Correction per block, and the blocks left to apply it: a correction
    /// belongs to the sweep that measured it.
    slew: f64,
    slew_blocks: u32,
    /// Where the echo's direct path rests in the filter, in samples, and how
    /// far the response has moved from there since.
    rest: Option<f64>,
    error: f64,
    /// Samples streamed, the echo's delay beyond the locked shift as the
    /// filter held it at the last sweeps that measured it, and as the delay
    /// estimates found it.
    stream: f64,
    track: Track<TRACK>,
    coarse: Track<COARSE>,
    /// Sweeps ended without measuring the delay since the last one did.
    unmeasured: bool,
    /// Constrained partition spectra of the last sweep that cancelled echo,
    /// and of the sweep running: across sweeps that cancelled nothing, the
    /// path is compared with where the filter last held it.
    old_re: Box<[f32]>,
    old_im: Box<[f32]>,
    new_re: Box<[f32]>,
    new_im: Box<[f32]>,
    have_old: bool,
    /// Partitions of the filter's response read since the comparison was
    /// last cleared: a sweep judges a whole response only.
    partitions: usize,
    /// Cross spectrum of the sweep against the old one, and the two
    /// responses' energies.
    cross_re: Box<[f64]>,
    cross_im: Box<[f64]>,
    energy_new: f64,
    energy_old: f64,
    /// The evidence since the last judged sweep: microphone and residual
    /// energy where the far end played, in how many blocks, and the loudest
    /// recent reference.
    mic_energy: f64,
    residual_energy: f64,
    active: u32,
    loudest: f64,
    /// The last judged sweep's echo cancelled, in dB, where in the stream,
    /// and the best recent one's.
    erle: Option<f64>,
    erle_at: f64,
    best: f64,
    /// Where in the stream the last sweep measured the path.
    measured_at: f64,
    /// `cos` and `sin` of 2π n / NFFT.
    unit_cos: Box<[f64]>,
    unit_sin: Box<[f64]>,
}

impl Drift {
    pub fn new() -> Self {
        let unit = |f: fn(f64) -> f64| {
            (0..NFFT)
                .map(|n| f(2.0 * PI * n as f64 / NFFT as f64))
                .collect()
        };
        Self {
            reader: FractionalDelay::new(),
            offset: 0.0,
            room: 0.0..=0.0,
            rate: 0.0,
            slew: 0.0,
            slew_blocks: 0,
            rest: None,
            error: 0.0,
            stream: 0.0,
            track: Track::new(),
            coarse: Track::new(),
            unmeasured: false,
            old_re: vec![0.0; N * NB].into(),
            old_im: vec![0.0; N * NB].into(),
            new_re: vec![0.0; N * NB].into(),
            new_im: vec![0.0; N * NB].into(),
            have_old: false,
            partitions: 0,
            cross_re: vec![0.0; NB].into(),
            cross_im: vec![0.0; NB].into(),
            energy_new: 0.0,
            energy_old: 0.0,
            mic_energy: 0.0,
            residual_energy: 0.0,
            active: 0,
            loudest: 0.0,
            erle: None,
            erle_at: 0.0,
            measured_at: 0.0,
            best: 0.0,
            unit_cos: unit(f64::cos),
            unit_sin: unit(f64::sin),
        }
    }

    pub fn reset(&mut self) {
        self.realign();
        self.rate = 0.0;
        self.loudest = 0.0;
    }

    /// The read moved to a new alignment and the filter forgot the path:
    /// what the loop held of the old one goes, the clocks' rate stays.
    pub fn realign(&mut self) {
        self.offset = 0.0;
        self.room = 0.0..=0.0;
        self.rest = None;
        self.have_old = false;
        self.forget_sweeps();
        self.coarse.clear();
    }

    /// The filter is relearning: the delays measured before say nothing of
    /// where it will hold the path, nor its verdicts of how well it cancels.
    pub fn forget_sweeps(&mut self) {
        self.erle = None;
        self.best = 0.0;
        self.measured_at = self.stream;
        self.error = 0.0;
        self.slew_blocks = 0;
        self.track.clear();
        self.clear_sweep();
    }

    fn clear_comparison(&mut self) {
        self.partitions = 0;
        self.cross_re.fill(0.0);
        self.cross_im.fill(0.0);
        self.energy_new = 0.0;
        self.energy_old = 0.0;
    }

    fn clear_sweep(&mut self) {
        self.clear_comparison();
        self.mic_energy = 0.0;
        self.residual_energy = 0.0;
        self.active = 0;
    }

    /// Read at `offset` beyond the locked shift, within the offsets the delay
    /// line can serve there, with the echo `delay` samples beyond the shift:
    /// an echo shorter than the interpolator's lookahead is read that much
    /// late, nearer the filter's start.
    pub fn lock_at(&mut self, delay: f64, offset: f64, room: RangeInclusive<f64>) {
        self.offset = offset.clamp(*room.start(), *room.end());
        self.room = room;
        self.rest_at(delay - self.offset);
    }

    /// The echo's direct path is at `position` in the filter now.
    pub fn rest_at(&mut self, position: f64) {
        self.rest = Some(position);
        self.error = 0.0;
        self.slew_blocks = 0;
    }

    /// Extra delay of the read beyond the locked shift, in samples.
    pub fn offset(&self) -> f64 {
        self.offset
    }

    /// Where the echo's direct path is in the filter now, once locked.
    pub fn position(&self) -> Option<f64> {
        self.rest.map(|rest| rest + self.error)
    }

    /// The echo the last sweep with the far end playing cancelled, in dB.
    pub fn erle(&self) -> Option<f64> {
        self.erle
    }

    /// Whether the last judged sweep, within [`HOLD_FOR`], cancelled echo;
    /// `None` without such a sweep, as after a pause of the far end.
    pub fn cancelled(&self) -> Option<bool> {
        let erle = self
            .erle
            .filter(|_| self.stream - self.erle_at <= HOLD_FOR)?;
        Some(erle >= CANCEL_DB)
    }

    /// Whether the filter cancels echo about as well as it has lately: the
    /// path it holds is still the echo's.
    pub fn holds(&self) -> bool {
        self.stream - self.erle_at <= HOLD_FOR
            && self
                .erle
                .is_some_and(|erle| erle >= CANCEL_DB.max(self.best - HOLD_RANGE))
    }

    /// The clocks' rate followed, in samples per sample.
    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// Count one block's evidence: the reference read, the microphone and
    /// what the filter left of it; `adapted` when the filter learned on it.
    pub fn block(&mut self, reference: &[f32], mic: &[f32], residual: &[f32], adapted: bool) {
        let energy = |x: &[f32]| x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
        let far = energy(reference);
        self.loudest = (self.loudest * LOUDEST_DECAY).max(far);
        if adapted && far > QUIET_REFERENCE * self.loudest {
            self.mic_energy += energy(mic);
            self.residual_energy += energy(residual);
            self.active += 1;
        }
    }

    /// Partition `p`'s constrained spectrum, as the sweep reaches it.
    pub fn partition(&mut self, p: usize, re: &[f32], im: &[f32]) {
        let at = p * NB;
        if self.have_old {
            let (old_re, old_im) = (&self.old_re[at..at + NB], &self.old_im[at..at + NB]);
            for k in 0..NB {
                let (a, b) = (f64::from(re[k]), f64::from(im[k]));
                let (c, d) = (f64::from(old_re[k]), f64::from(old_im[k]));
                self.cross_re[k] += a * c + b * d;
                self.cross_im[k] += b * c - a * d;
                self.energy_new += bin_weight(k) * (a * a + b * b);
                self.energy_old += bin_weight(k) * (c * c + d * d);
            }
        }
        self.new_re[at..at + NB].copy_from_slice(re);
        self.new_im[at..at + NB].copy_from_slice(im);
        self.partitions += 1;
    }

    /// The sweep ended: if the filter cancelled echo, measure how far its
    /// response moved and correct the read.
    pub fn sweep(&mut self) {
        // A sweep cleared partway, as a retarget does, read part of the
        // response and the blocks since: its evidence goes, the next is whole.
        if self.partitions < N {
            self.clear_sweep();
            return;
        }
        if self.active < ACTIVE_BLOCKS {
            // The far end played too little to judge the filter: its
            // evidence carries over to the next sweep, and the move is
            // measured against the old sweep once there is enough.
            self.unmeasured = true;
            self.clear_comparison();
            return;
        }
        let erle = 10.0 * (self.mic_energy / self.residual_energy.max(f64::MIN_POSITIVE)).log10();
        self.erle = Some(erle);
        self.erle_at = self.stream;
        self.best = (self.best - BEST_DECAY).max(erle);
        if erle < CANCEL_DB {
            self.unmeasured = true;
            self.clear_sweep();
            return;
        }
        let moved = if self.have_old {
            self.response_move()
        } else {
            None
        };
        std::mem::swap(&mut self.old_re, &mut self.new_re);
        std::mem::swap(&mut self.old_im, &mut self.new_im);
        self.have_old = true;
        self.clear_sweep();
        let (Some(moved), Some(rest), Some(position)) = (moved, self.rest, self.position()) else {
            // The response changed shape (the path is being relearned), or
            // nothing is locked: the delays measured before say nothing of
            // where the path will be.
            self.track.clear();
            self.slew_blocks = 0;
            return;
        };
        let now = position + moved;
        let delay = self.offset + now;
        let mut rest = rest;
        let unmeasured = std::mem::take(&mut self.unmeasured);
        if self.track.len >= MIN_TRACK
            && let Some(line) = self.track.line(self.stream)
            && (unmeasured || line.rms <= SETTLED)
            && (delay - line.value).abs() > STEP
        {
            // A step: the path rests where it went, and the delays measured
            // before carry over by it.
            let step = delay - line.value;
            rest += step;
            self.track.shift(step);
        }
        self.rest = Some(rest);
        self.error = now - rest;
        self.track.push(self.stream, delay);
        if self.track.len >= MIN_TRACK
            && let Some(line) = self.track.line(self.stream)
        {
            self.rate = line.slope.clamp(-MAX_RATE, MAX_RATE);
        }
        let elapsed = (self.stream - std::mem::replace(&mut self.measured_at, self.stream)) / SWEEP;
        self.slew = (KP * elapsed).min(MAX_CORRECTION) * self.error / N as f64;
        self.slew_blocks = N as u32;
    }

    /// The estimates say nothing of the echo the filter holds (it holds
    /// none, or they found something else): their line starts again.
    pub fn forget_estimates(&mut self) {
        self.coarse.clear();
    }

    /// A confident delay estimate put the echo `delay` samples beyond the
    /// locked shift: once their line is clear and away from the rate
    /// followed, it becomes the rate.
    pub fn estimate(&mut self, delay: f64) {
        if let Some(line) = self.coarse.line(self.stream)
            && (delay - line.value).abs() > COARSE_JUMP
        {
            self.coarse.clear();
        }
        self.coarse.push(self.stream, delay);
        if self.coarse.len < MIN_COARSE {
            return;
        }
        if let Some(line) = self.coarse.line(self.stream)
            && let Some((older, newer)) = self.coarse.halves(self.stream)
            && line.rms <= COARSE_FIT
            && (line.slope - self.rate).abs() > RESEED + 3.0 * line.slope_error
            && [older, newer].iter().all(|half| {
                (half.slope - line.slope).abs()
                    <= RESEED + 3.0 * half.slope_error.hypot(line.slope_error)
            })
        {
            // The seed's evidence is spent: a step inside it, too small to
            // restart the line, seeds once at most.
            self.rate = line.slope.clamp(-MAX_RATE, MAX_RATE);
            self.track.clear();
            self.coarse.clear();
        }
    }

    /// How far, in samples, the filter's response moved since the old sweep,
    /// if it kept its shape: the peak of the two responses' correlation
    /// within `SEARCH`, refined between lags by Newton steps on the
    /// band-limited correlation.
    fn response_move(&self) -> Option<f64> {
        let correlation = |lag: i64| {
            let mut sum = 0.0;
            for k in 0..NB {
                let n = (k as i64 * lag).rem_euclid(NFFT as i64) as usize;
                sum += bin_weight(k)
                    * (self.cross_re[k] * self.unit_cos[n] - self.cross_im[k] * self.unit_sin[n]);
            }
            sum
        };
        let (mut lag, mut peak) = (0, f64::MIN);
        for l in -SEARCH..=SEARCH {
            let c = correlation(l);
            if c > peak {
                (lag, peak) = (l, c);
            }
        }
        let scale = (self.energy_new * self.energy_old).sqrt();
        if scale <= 0.0 || peak < COHERENT * scale || lag.abs() == SEARCH {
            return None;
        }
        // R(t) = Σ w Re(C e^{iωt}), and its first two derivatives.
        let mut t = lag as f64;
        for _ in 0..3 {
            let (mut slope, mut curve) = (0.0, 0.0);
            for k in 1..NB {
                let w = 2.0 * PI * k as f64 / NFFT as f64;
                let (s, c) = (w * t).sin_cos();
                let re = self.cross_re[k] * c - self.cross_im[k] * s;
                let im = self.cross_re[k] * s + self.cross_im[k] * c;
                slope -= bin_weight(k) * w * im;
                curve -= bin_weight(k) * w * w * re;
            }
            if curve >= 0.0 {
                break;
            }
            t = (t - slope / curve).clamp(lag as f64 - 1.0, lag as f64 + 1.0);
        }
        Some(t)
    }

    /// Advance the read by one block of `M` samples; returns true when the
    /// read reached the earliest the delay line serves at this shift.
    pub fn advance_block(&mut self) -> bool {
        self.stream += M as f64;
        let mut moved = self.offset + self.rate * M as f64;
        if self.slew_blocks > 0 {
            self.slew_blocks -= 1;
            moved += self.slew;
        }
        self.offset = moved.clamp(*self.room.start(), *self.room.end());
        if self.offset == moved {
            return false;
        }
        // The read can follow no further: the path rests where the filter
        // holds it.
        self.rest = self.position();
        self.error = 0.0;
        self.slew_blocks = 0;
        self.track.clear();
        moved < *self.room.start()
    }

    /// Where the echo's direct path rests in the filter, without the move
    /// the last sweep measured and the read is still correcting.
    pub fn rest(&self) -> Option<f64> {
        self.rest
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::{fill_twiddles, rfft};

    /// Hand `taps`, cut into the filter's partitions, to `drift` as one sweep
    /// of the constraint does.
    fn sweep_of(drift: &mut Drift, taps: &[f64]) {
        let (mut twc, mut tws) = (vec![0.0; NFFT / 2], vec![0.0; NFFT / 2]);
        let (mut twhc, mut twhs) = (vec![0.0; NFFT / 4], vec![0.0; NFFT / 4]);
        fill_twiddles(NFFT, &mut twc, &mut tws);
        fill_twiddles(NFFT / 2, &mut twhc, &mut twhs);
        let (mut re, mut im) = (vec![0.0; NB], vec![0.0; NB]);
        let (mut sre, mut sim) = (vec![0.0; NFFT], vec![0.0; NFFT]);
        let mut block = vec![0.0f32; NFFT];
        for p in 0..N {
            for i in 0..M {
                block[i] = taps[p * M + i] as f32;
            }
            rfft(
                &block, NFFT, &mut re, &mut im, &mut sre, &mut sim, &twc, &tws, &twhc, &twhs,
            );
            drift.partition(p, &re, &im);
        }
    }

    /// A room's response with its direct path at `at`: band-limited
    /// arrivals, a decaying tail 18 dB stronger than the direct path.
    fn response(at: f64) -> Vec<f64> {
        let mut seed = 7u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from(seed >> 9) / 8_388_608.0 - 1.0
        };
        let tail: Vec<f64> = (0..4000)
            .map(|i| noise() * (-f64::from(i) / 900.0).exp())
            .collect();
        let gain = (10f64.powf(1.8) / tail.iter().map(|v| v * v).sum::<f64>()).sqrt();
        let mut taps = vec![0.0; N * M];
        let mut arrival = |gain: f64, pos: f64| {
            for n in (pos - 24.0).ceil() as usize..=(pos + 24.0).floor() as usize {
                let x = n as f64 - pos;
                let sinc = if x == 0.0 {
                    1.0
                } else {
                    (PI * x).sin() / (PI * x)
                };
                taps[n] += gain * sinc * (0.5 + 0.5 * (PI * x / 24.0).cos());
            }
        };
        arrival(1.0, at);
        for (i, t) in tail.iter().enumerate() {
            arrival(gain * t, at + 32.0 + i as f64);
        }
        taps
    }

    /// A reverberant response moved by a fraction of a sample, or by several,
    /// is measured to within a tenth of the move, whatever its strongest tap:
    /// close enough for a loop that drives the move to nothing.
    #[test]
    fn a_moved_response_is_measured() {
        for (from, to) in [
            (600.0, 600.0),
            (600.0, 600.37),
            (600.25, 603.9),
            (900.5, 891.2),
        ] {
            let mut drift = Drift::new();
            sweep_of(&mut drift, &response(from));
            std::mem::swap(&mut drift.old_re, &mut drift.new_re);
            std::mem::swap(&mut drift.old_im, &mut drift.new_im);
            drift.have_old = true;
            sweep_of(&mut drift, &response(to));
            let moved = drift.response_move().expect("the response kept its shape");
            assert!(
                (moved - (to - from)).abs() < 0.02 + 0.1 * (to - from).abs(),
                "{from} -> {to}: measured {moved:.3}"
            );
        }
    }

    /// `blocks` blocks of far-end playback the filter cancelled by 20 dB.
    fn cancelling(drift: &mut Drift, blocks: usize) {
        let (far, mic) = (vec![0.3f32; M], vec![0.1f32; M]);
        let residual = vec![0.01f32; M];
        for _ in 0..blocks {
            drift.block(&far, &mic, &residual, true);
        }
    }

    /// Guards: regression: a cancelling verdict stands for [`HOLD_FOR`],
    /// then none does, as after the far end paused.
    #[test]
    fn a_verdict_ages_out() {
        let mut drift = Drift::new();
        cancelling(&mut drift, ACTIVE_BLOCKS as usize);
        sweep_of(&mut drift, &response(600.0));
        drift.sweep();
        assert_eq!(drift.cancelled(), Some(true));
        for _ in 0..=(HOLD_FOR as usize / M) {
            drift.advance_block();
        }
        assert_eq!(drift.cancelled(), None);
    }

    /// Guards: regression: a sweep a retarget cut short is not judged, and
    /// the blocks it held go with it.
    #[test]
    fn a_cut_sweep_is_not_judged() {
        let mut drift = Drift::new();
        cancelling(&mut drift, ACTIVE_BLOCKS as usize);
        sweep_of(&mut drift, &response(600.0));
        // A retarget cleared the comparison halfway through.
        drift.partitions = N / 2;
        drift.sweep();
        assert_eq!(drift.erle(), None);
        sweep_of(&mut drift, &response(600.0));
        drift.sweep();
        assert_eq!(drift.erle(), None, "the cut sweep's blocks went with it");
    }
}
