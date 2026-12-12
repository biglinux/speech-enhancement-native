//! Residual echo suppression on the network's output spectrum, from power
//! alone. The echo left after the DAF and the network is estimated per band
//! as the reference's power around the echo's delay, times a coupling gain
//! learned where the far end plays alone, and a Wiener gain takes it out,
//! subtracting one and a half times the estimate, or half of it while the
//! near end talks. A frame
//! whose microphone clips while the far end plays gets the floor.
//!
//! Power over 32 ms frames, the strongest of the frames around the delay,
//! does not care where within a millisecond the echo arrives: Bluetooth
//! headphones and speakers move their playout by that much several times a
//! second, which leaves the linear filter, and the network it feeds, little
//! to cancel. A clipped microphone or a speaker driven into distortion is
//! the same case: the echo keeps the reference's power, not its waveform.

use crate::stft::N_FREQ;

/// Reference hops kept: the longest echo delay the DAF locks (1 s, 63 hops)
/// plus the frames compared with it.
const RING: usize = 100;
/// Frames on each side of the echo's delay whose reference power counts: the
/// delay is known to a few samples, the playout moves within a hop.
const SPREAD: usize = 1;
/// The echo's tail: the reference's power counts this share less each hop
/// after it played (15 dB per 100 ms), for `TAIL_HOPS` hops.
const TAIL: f32 = 0.575;
const TAIL_HOPS: usize = 8;
/// The reference plays in a band while its power is over this share of the
/// band's loudest recent power, which loses `LOUDEST_DECAY` per hop (about
/// 10 s).
const ACTIVE: f32 = 1e-3;
const LOUDEST_DECAY: f32 = 0.9985;
/// The coupling is this quantile of the residual-to-reference ratio, moved
/// `RATE` (natural log) per hop: high enough to cover most echo frames,
/// whose ratio spreads 8-13 dB, low enough to leave the near end alone.
const QUANTILE: f32 = 0.85;
const RATE: f32 = 0.075;
/// The rate while it first learns, from `START` up within a second.
const FIRST_RATE: f32 = 0.3;
/// The coupling it starts from, -40 dB, before any frame measured it: low
/// enough to leave a near end alone until an echo is heard. It never falls
/// under that, nor rises past `MOST` (+30 dB, an echo louder than any
/// speaker makes it).
const START: f32 = -9.2;
const MOST: f32 = 6.9;
/// A residual this far (natural log, 10 dB) under the echo expected lowers
/// the coupling even while it does not follow the far end.
const FAR_BELOW: f32 = 2.3;
/// The coupling learns only while the residual's level has followed the
/// reference's at the echo's delay over about 4 s (the correlation of their
/// log powers, 300-4000 Hz) by `FOLLOWS` more than at `ASIDE` hops (480 ms)
/// further back: an echo follows the far end at its delay, while a near end
/// talking, alike to the far end by chance, follows it at any delay.
const FOLLOWS: f32 = 0.25;
const ASIDE: usize = 30;
const ENVELOPE_DECAY: f32 = 1.0 / 256.0;
/// Frames (2 s) the statistics take before they decide.
const ENVELOPE_FRAMES: u32 = 125;
/// The power under which a band counts as silence, in the envelope and for
/// the far end playing (about
/// -120 dB under a full-scale sine's).
const SILENCE: f32 = 1e-6;
/// Hops of learning (2 s) after which the near-end detector also gates it.
const LEARNED: u32 = 125;
/// Bins of the envelope's band, 300-4000 Hz at 16 kHz.
const ENVELOPE_BINS: std::ops::Range<usize> = 10..129;
/// The estimate is subtracted this many times over, and fewer while the
/// near end talks.
const OVER: f32 = 1.5;
const OVER_NEAR: f32 = 0.5;
/// A frame holds the near end when the bands over `NEAR_OVER` times the echo
/// subtracted (`OVER` times the echo expected, 11 dB in all) carry this
/// share of its power; the verdict holds `HANG` hops (240 ms) from that
/// frame, so a word's quiet end is not taken for echo.
const NEAR_OVER: f32 = 8.0;
const NEAR_SHARE: f32 = 0.3;
const HANG: u32 = 15;
/// The deepest gain, -30 dB.
const FLOOR: f32 = 0.031_6;
/// The share of a clipped frame's power the echo expected must reach for the
/// clipping to be the echo's (-10 dB): a near end that clips the microphone
/// over a weak echo keeps its voice.
const CLIPPING_ECHO_SHARE: f32 = 0.1;
/// Bands: bin edges about a fifth of an octave apart, one bin each at the
/// bottom.
const BANDS: usize = 40;

pub struct Suppressor {
    /// Per bin, the reference's power in the last `RING` hops, newest at
    /// `head`.
    ring: Box<[[f32; N_FREQ]; RING]>,
    head: usize,
    filled: usize,
    /// Per band: the bins it spans, its loudest recent reference power, and
    /// the natural log of the coupling gain.
    band_of: [u8; N_FREQ],
    bands: usize,
    loudest: [f32; BANDS],
    log_coupling: [f32; BANDS],
    hang: u32,
    /// Hops the coupling has learned in.
    learned: u32,
    /// Running means, variances and covariance of the residual's and the
    /// reference's log power in the envelope band.
    mean: [f32; 3],
    var: [f32; 3],
    cov: [f32; 2],
    /// Frames the statistics have taken since they started, and the delay,
    /// in hops, of the last frame.
    frames: u32,
    last_lag: Option<usize>,
}

impl Suppressor {
    pub fn new() -> Self {
        let mut band_of = [0u8; N_FREQ];
        let mut band = 0usize;
        let mut edge = 1.0f64;
        let ratio = (N_FREQ as f64).powf(1.0 / BANDS as f64);
        for (k, b) in band_of.iter_mut().enumerate() {
            while (k as f64) >= edge && band < BANDS - 1 {
                edge = (edge * ratio).max(edge + 1.0);
                band += 1;
            }
            *b = band as u8;
        }
        Self {
            ring: Box::new([[0.0; N_FREQ]; RING]),
            head: 0,
            filled: 0,
            band_of,
            bands: band + 1,
            loudest: [0.0; BANDS],
            log_coupling: [START; BANDS],
            hang: 0,
            learned: 0,
            mean: [0.0; 3],
            var: [0.0; 3],
            cov: [0.0; 2],
            frames: 0,
            last_lag: None,
        }
    }

    pub fn reset(&mut self) {
        for frame in self.ring.iter_mut() {
            frame.fill(0.0);
        }
        self.head = 0;
        self.filled = 0;
        self.loudest = [0.0; BANDS];
        self.log_coupling = [START; BANDS];
        self.hang = 0;
        self.learned = 0;
        self.restart_envelope();
        self.last_lag = None;
    }

    /// Keep the reference frame of this hop (the same window as the
    /// microphone's).
    pub fn push_reference(&mut self, re: &[f32; N_FREQ], im: &[f32; N_FREQ]) {
        self.head = (self.head + 1) % RING;
        self.filled = (self.filled + 1).min(RING);
        for ((p, &r), &i) in self.ring[self.head].iter_mut().zip(re).zip(im) {
            let power = r * r + i * i;
            *p = if power.is_finite() { power } else { 0.0 };
        }
    }

    /// Whether the residual's level has followed the reference's: updates
    /// the running statistics with this frame, while the reference plays.
    fn follows(
        &mut self,
        re: &[f32; N_FREQ],
        im: &[f32; N_FREQ],
        unscale: f32,
        lag: usize,
    ) -> bool {
        if self.filled <= lag + ASIDE {
            return false;
        }
        let band = |back: usize| -> f32 {
            self.ring[(self.head + RING - back) % RING][ENVELOPE_BINS]
                .iter()
                .sum()
        };
        let (at, aside) = (band(lag), band(lag + ASIDE));
        let residual: f32 = re[ENVELOPE_BINS]
            .iter()
            .zip(&im[ENVELOPE_BINS])
            .map(|(r, i)| r * r + i * i)
            .sum::<f32>()
            * unscale;
        // Silence counts, at a floor: an echo in bursts follows the far
        // end's gaps as much as its words.
        let x = [
            (residual + SILENCE).ln(),
            (at + SILENCE).ln(),
            (aside + SILENCE).ln(),
        ];
        // The statistics decide only once `ENVELOPE_FRAMES` are in.
        self.frames = self.frames.saturating_add(1);
        let a = ENVELOPE_DECAY;
        let mut d = [0.0f32; 3];
        for k in 0..3 {
            d[k] = x[k] - self.mean[k];
            self.mean[k] += a * d[k];
            self.var[k] = (1.0 - a) * (self.var[k] + a * d[k] * d[k]);
        }
        for k in 0..2 {
            self.cov[k] = (1.0 - a) * (self.cov[k] + a * d[0] * d[k + 1]);
        }
        let corr = |k: usize| self.cov[k] / (self.var[0] * self.var[k + 1]).sqrt().max(1e-20);
        self.frames >= ENVELOPE_FRAMES && corr(0) > corr(1) + FOLLOWS
    }

    /// Forget the envelope statistics: they were of another delay.
    fn restart_envelope(&mut self) {
        self.mean = [0.0; 3];
        self.var = [0.0; 3];
        self.cov = [0.0; 2];
        self.frames = 0;
    }

    /// Suppress the echo left in the network's output frame, `scale` times
    /// the microphone's level, with the echo `delay` 16 kHz samples after the
    /// reference. No delay yet (the DAF has not locked) or one past the
    /// ring leaves the frame as it is.
    pub fn apply(
        &mut self,
        re: &mut [f32; N_FREQ],
        im: &mut [f32; N_FREQ],
        scale: f32,
        delay: Option<f64>,
        saturated: bool,
    ) {
        let Some(delay) = delay else { return };
        let lag = (delay / crate::Streamer::HOP as f64).round();
        if !(0.0..=(RING - ASIDE - 1) as f64).contains(&lag) {
            return;
        }
        let lag = lag as usize;
        if self.filled <= lag + SPREAD {
            return;
        }
        if re.iter().chain(im.iter()).any(|v| !v.is_finite()) {
            self.reset();
            return;
        }
        // The synthesis takes no imaginary part at DC and Nyquist.
        im[0] = 0.0;
        im[N_FREQ - 1] = 0.0;
        // Per band: the reference's power the echo of this frame comes from,
        // with its tail, and the frame's own power at the microphone's level.
        let mut reference = [0.0f32; BANDS];
        let mut residual = [0.0f32; BANDS];
        let unscale = 1.0 / (scale * scale);
        let oldest = (lag + SPREAD + TAIL_HOPS).min(self.filled - 1);
        for back in (lag.saturating_sub(SPREAD)..=oldest).rev() {
            let frame = &self.ring[(self.head + RING - back) % RING];
            let weight = if back > lag + SPREAD {
                TAIL.powi((back - lag - SPREAD) as i32)
            } else {
                1.0
            };
            let mut power = [0.0f32; BANDS];
            for (&p, &b) in frame.iter().zip(&self.band_of) {
                power[b as usize] += p;
            }
            for (r, p) in reference.iter_mut().zip(power) {
                *r = r.max(p * weight);
            }
        }
        for ((&r, &i), &b) in re.iter().zip(im.iter()).zip(&self.band_of) {
            residual[b as usize] += (r * r + i * i) * unscale;
        }
        // Until the coupling has learned for a while the near-end detector
        // judges by a guess, so only the envelope decides.
        if self
            .last_lag
            .is_some_and(|last| last.abs_diff(lag) > SPREAD)
        {
            self.restart_envelope();
        }
        self.last_lag = Some(lag);
        let follows = self.follows(re, im, unscale, lag);
        let learning = follows && (self.hang == 0 || self.learned < LEARNED);
        if learning {
            self.learned = self.learned.saturating_add(1);
        }
        let rate = if self.learned < LEARNED {
            FIRST_RATE
        } else {
            RATE
        };
        // Per band where the far end plays: the coupling, then the echo
        // expected (in logs, so neither factor overflows alone).
        let mut active = [false; BANDS];
        let mut echo = [0.0f32; BANDS];
        let mut near = 0.0f32;
        let mut total = 0.0f32;
        for b in 0..self.bands {
            self.loudest[b] = (self.loudest[b] * LOUDEST_DECAY).max(reference[b]);
            active[b] = reference[b] > SILENCE && reference[b] > ACTIVE * self.loudest[b];
            if !active[b] {
                continue;
            }
            total += residual[b];
            let log_reference = reference[b].ln();
            let log_ratio = (residual[b] + 1e-30).ln() - log_reference;
            // The coupling rises only while the residual follows the far end;
            // a residual far under the echo expected lowers it anyway, so a
            // speaker turned down or a path gone stops being suppressed.
            let below = log_ratio < self.log_coupling[b];
            if learning {
                let step = if below { QUANTILE - 1.0 } else { QUANTILE };
                self.log_coupling[b] += step * rate;
            } else if log_ratio < self.log_coupling[b] - FAR_BELOW {
                self.log_coupling[b] += (QUANTILE - 1.0) * rate;
            }
            self.log_coupling[b] = self.log_coupling[b].clamp(START, MOST);
            echo[b] = (self.log_coupling[b] + log_reference).exp().min(f32::MAX);
            if residual[b] > NEAR_OVER * OVER * echo[b] {
                near += residual[b];
            }
        }
        // This frame's verdict counts for it already: a word's first frame is
        // the near end's too.
        if near > NEAR_SHARE * total {
            self.hang = HANG;
        }
        let talking = self.hang > 0;
        let over = if talking { OVER_NEAR } else { OVER };
        let mut gains = [1.0f32; BANDS];
        for b in 0..self.bands {
            if echo[b] > 0.0 && residual[b] > 0.0 {
                // The Wiener gain SNR / (1 + SNR), as the share of the
                // residual left once the echo is taken out.
                gains[b] = ((residual[b] - over * echo[b]) / residual[b]).max(FLOOR);
            }
        }
        // A microphone at full scale while a loud echo is expected is the
        // echo clipping it: the near end is lost in it already, and the
        // echo's power no longer scales with the reference's. That holds for
        // this frame only.
        let expected: f32 = (0..self.bands)
            .filter(|&b| active[b])
            .map(|b| echo[b])
            .sum();
        if saturated && expected > CLIPPING_ECHO_SHARE * total {
            for (g, &a) in gains.iter_mut().zip(&active) {
                if a {
                    *g = FLOOR;
                }
            }
        }
        self.hang = self.hang.saturating_sub(1);
        for ((r, i), &b) in re.iter_mut().zip(im.iter_mut()).zip(&self.band_of) {
            let g = gains[b as usize];
            *r *= g;
            *i *= g;
        }
        if !self
            .cov
            .iter()
            .chain(&self.var)
            .chain(&self.mean)
            .all(|v| v.is_finite())
        {
            self.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames of noise whose level follows `envelope`, one per hop.
    struct Frames {
        state: u32,
    }

    impl Frames {
        fn next(&mut self, level: f32) -> ([f32; N_FREQ], [f32; N_FREQ]) {
            let mut re = [0.0f32; N_FREQ];
            let mut im = [0.0f32; N_FREQ];
            for v in re.iter_mut().chain(im.iter_mut()) {
                self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = level * ((self.state >> 9) as f32 / 4_194_304.0 - 1.0);
            }
            (re, im)
        }
    }

    /// Syllable-like levels, one per hop: bursts of 6-25 hops at their own
    /// level, gaps of 3-19.
    fn envelope(hops: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        let mut uniform = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 9) as f32 / 8_388_608.0
        };
        let mut out = vec![0.0f32; hops];
        let mut i = 0;
        while i < hops {
            let on = 6 + (uniform() * 19.0) as usize;
            let level = 0.2 + uniform();
            for o in &mut out[i..(i + on).min(hops)] {
                *o = level;
            }
            i += on + 3 + (uniform() * 16.0) as usize;
        }
        out
    }

    fn energy(re: &[f32; N_FREQ], im: &[f32; N_FREQ]) -> f64 {
        re.iter().chain(im).map(|&v| f64::from(v).powi(2)).sum()
    }

    /// Runs `hops` frames with the echo `lag` hops after the reference, the
    /// residual's level per hop from `residual_of`, and returns the
    /// residual's energy before and after the suppressor per hop.
    fn run(
        suppressor: &mut Suppressor,
        residual_of: impl Fn(usize, &[f32]) -> f32,
        hops: usize,
        lag: usize,
    ) -> Vec<(f64, f64)> {
        run_clipping(suppressor, residual_of, hops, lag, |_| false)
    }

    /// As [`run`], the microphone clipped in the hops `clipped` names.
    fn run_clipping(
        suppressor: &mut Suppressor,
        residual_of: impl Fn(usize, &[f32]) -> f32,
        hops: usize,
        lag: usize,
        clipped: impl Fn(usize) -> bool,
    ) -> Vec<(f64, f64)> {
        let far = envelope(hops, 0x1111);
        let mut reference = Frames { state: 0x2222 };
        let mut residual = Frames { state: 0x3333 };
        (0..hops)
            .map(|t| {
                let (re, im) = reference.next(far[t]);
                suppressor.push_reference(&re, &im);
                let (mut re, mut im) = residual.next(residual_of(t, &far));
                let before = energy(&re, &im);
                suppressor.apply(
                    &mut re,
                    &mut im,
                    1.0,
                    Some((lag * crate::Streamer::HOP) as f64),
                    clipped(t),
                );
                (before, energy(&re, &im))
            })
            .collect()
    }

    /// The change in dB over `hops`.
    fn change(frames: &[(f64, f64)]) -> f64 {
        let (before, after) = frames
            .iter()
            .fold((0.0, 0.0), |(b, a), &(x, y)| (b + x, a + y));
        10.0 * (after / before).log10()
    }

    const LAG: usize = 12;

    /// The far end's echo, a tenth of its level, `LAG` hops late.
    fn echo(t: usize, far: &[f32]) -> f32 {
        0.1 * far[t.saturating_sub(LAG)]
    }

    /// A residual whose level follows the far end at the echo's delay is
    /// echo, and goes down by most of the floor.
    #[test]
    fn residual_following_the_far_end_is_suppressed() {
        let frames = run(&mut Suppressor::new(), echo, 2500, LAG);
        let db = change(&frames[1250..]);
        assert!(db < -20.0, "changed {db:.1} dB");
    }

    /// A near end talking while the far end plays, alike in level but not in
    /// rhythm, passes untouched: nothing follows the far end, so no coupling
    /// is learned.
    #[test]
    fn residual_unlike_the_far_end_is_kept() {
        let near = envelope(2500, 0x4444);
        let frames = run(&mut Suppressor::new(), |t, _| near[t], 2500, LAG);
        let db = change(&frames[1250..]);
        assert!(db.abs() < 0.2, "changed {db:.2} dB");
    }

    /// Double talk once the echo is learned: a near end 20 dB over the echo
    /// keeps its words from their first frame to their last.
    #[test]
    fn near_end_over_a_learned_echo_is_kept() {
        let near = envelope(4000, 0x5555);
        let frames = run(
            &mut Suppressor::new(),
            |t, far| {
                let talk = if t >= 2500 { 10.0 * near[t] } else { 0.0 };
                (echo(t, far).powi(2) + (0.1 * talk).powi(2)).sqrt()
            },
            4000,
            LAG,
        );
        let onsets: Vec<(f64, f64)> = (2501..4000)
            .filter(|&t| near[t] > 0.0 && near[t - 1] == 0.0)
            .map(|t| frames[t])
            .collect();
        let at_onset = change(&onsets);
        let talking = change(&frames[2500..]);
        assert!(at_onset > -3.0, "word onsets changed {at_onset:.1} dB");
        assert!(talking > -3.0, "double talk changed {talking:.1} dB");
    }

    /// A loud near end clipping the microphone over a weak echo keeps its
    /// voice; the echo itself clipping it is taken out.
    #[test]
    fn clipping_is_cut_only_when_it_is_the_echo() {
        let near = envelope(4000, 0x6666);
        let talker = run_clipping(
            &mut Suppressor::new(),
            |t, far| {
                let talk = if t >= 2500 { 2.0 * near[t] } else { 0.0 };
                (echo(t, far).powi(2) + talk.powi(2)).sqrt()
            },
            4000,
            LAG,
            |t| t >= 2500 && near[t] > 0.0,
        );
        let clipped: Vec<(f64, f64)> = (2500..4000)
            .filter(|&t| near[t] > 0.0)
            .map(|t| talker[t])
            .collect();
        let db = change(&clipped);
        assert!(db > -3.0, "a clipping talker changed {db:.1} dB");
        let echo_clipping = run_clipping(&mut Suppressor::new(), echo, 2500, LAG, |t| t >= 1250);
        let db = change(&echo_clipping[1250..]);
        assert!(db < -25.0, "a clipping echo changed {db:.1} dB");
    }

    /// The speaker turned down: the far end plays on, nothing reaches the
    /// microphone but the near end, and within 10 s the coupling learned
    /// before stops taking it for echo.
    #[test]
    fn coupling_falls_once_the_echo_is_gone() {
        let near = envelope(4000, 0x6666);
        let frames = run(
            &mut Suppressor::new(),
            |t, far| {
                if t < 2000 {
                    echo(t, far)
                } else {
                    0.1 * near[t]
                }
            },
            4000,
            LAG,
        );
        let db = change(&frames[2625..]);
        assert!(db > -1.0, "near end changed {db:.1} dB");
    }

    /// A near end as quiet as the echo, missed by the frame's verdict, still
    /// keeps the bands where it stands over the echo; the rest get the floor.
    #[test]
    fn bands_over_the_echo_keep_their_gain() {
        let mut suppressor = Suppressor::new();
        let _ = run(&mut suppressor, echo, 2500, LAG);
        let far = envelope(2600, 0x1111);
        let mut reference = Frames { state: 0x7777 };
        let mut residual = Frames { state: 0x8888 };
        let (mut kept, mut speech, mut floored, mut rest) = (0.0, 0.0, 0.0, 0.0);
        for t in 2500..2600 {
            let (re, im) = reference.next(far[t]);
            suppressor.push_reference(&re, &im);
            let (mut re, mut im) = residual.next(echo(t, &far));
            for k in 40..48 {
                re[k] *= 4.0;
                im[k] *= 4.0;
            }
            let before: Vec<f32> = re.iter().zip(&im).map(|(r, i)| r * r + i * i).collect();
            suppressor.apply(
                &mut re,
                &mut im,
                1.0,
                Some((LAG * crate::Streamer::HOP) as f64),
                false,
            );
            for k in 0..N_FREQ {
                let after = re[k] * re[k] + im[k] * im[k];
                if (40..48).contains(&k) {
                    (speech, kept) = (speech + f64::from(before[k]), kept + f64::from(after));
                } else if k > 4 {
                    (rest, floored) = (rest + f64::from(before[k]), floored + f64::from(after));
                }
            }
        }
        let kept = 10.0 * (kept / speech).log10();
        let floored = 10.0 * (floored / rest).log10();
        assert!(kept > -10.0, "bands over the echo changed {kept:.1} dB");
        assert!(floored < -20.0, "the other bands changed {floored:.1} dB");
    }

    /// A word's first frame is judged the near end's before its gains are
    /// taken: a band the near end carries less strongly gets the same gain
    /// on that frame as on the next, both under the near end's gentler
    /// subtraction.
    #[test]
    fn word_onset_frame_is_the_near_ends() {
        let mut suppressor = Suppressor::new();
        let _ = run(&mut suppressor, echo, 2500, LAG);
        let far = envelope(2600, 0x1111);
        let mut reference = Frames { state: 0x9999 };
        let mut residual = Frames { state: 0xaaaa };
        let mut band_gain = Vec::new();
        for t in 2500..2560 {
            let (re, im) = reference.next(far[t]);
            suppressor.push_reference(&re, &im);
            let (mut re, mut im) = residual.next(echo(t, &far).max(0.02));
            // From hop 2550, a near end: strong in bins 40-47, as loud as the
            // echo in bins 100-109.
            if t >= 2550 {
                for k in 40..48 {
                    re[k] *= 20.0;
                    im[k] *= 20.0;
                }
                for k in 100..110 {
                    re[k] *= 1.5;
                    im[k] *= 1.5;
                }
            }
            let before: f64 = (100..110)
                .map(|k| f64::from(re[k] * re[k] + im[k] * im[k]))
                .sum();
            suppressor.apply(
                &mut re,
                &mut im,
                1.0,
                Some((LAG * crate::Streamer::HOP) as f64),
                false,
            );
            let after: f64 = (100..110)
                .map(|k| f64::from(re[k] * re[k] + im[k] * im[k]))
                .sum();
            band_gain.push(10.0 * (after / before).log10());
        }
        let (onset, next) = (band_gain[50], band_gain[51]);
        assert!(
            (onset - next).abs() < 2.0,
            "onset {onset:.1} dB, next frame {next:.1} dB"
        );
    }

    /// After a reset the suppressor is the one just built: it answers the same
    /// frames the same way.
    #[test]
    fn reset_forgets_what_was_learned() {
        let mut used = Suppressor::new();
        let _ = run(&mut used, echo, 2500, LAG);
        used.reset();
        let again = run(&mut used, echo, 600, LAG);
        let fresh = run(&mut Suppressor::new(), echo, 600, LAG);
        assert_eq!(again, fresh);
    }
}
