//! The split-band canceller: the band up to 8 kHz through the neural model at
//! 16 kHz, the band above through a linear adaptive filter, recombined at 48 kHz.

use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;

use gtcrn_aec::fractional::{FractionalDelay, LOOKAHEAD};
use gtcrn_aec::{Model, Streamer, hbaec::HbAec};
use ops::resample::{Down3, Up3};

pub(crate) const MAX_CHUNK: usize = 768; // one 16 kHz neural hop at 48 kHz
// Input-to-output delay of both bands, independent of the host block size:
// the pre-filled output hop, the STFT overlap-add hop, and the down- and
// up-sampling filters. 2 * 768 + 2 * 96 = 1728 samples, 36 ms.
const AEC_LATENCY_48K: usize = 2 * MAX_CHUNK + 2 * ops::resample::LPF_DELAY;
const MIC_RING: usize = 8192; // > 2·latency + LPF span + one bounded chunk
/// The high band of the reference, kept for the longest alignment: the
/// DAF's 1 s span at 48 kHz, plus the low-pass span and a bounded chunk.
const REF_RING: usize = 65536;
/// The high band's reference is read this far ahead of where the echo's
/// direct path arrives (50 ms, in 16 kHz samples), so its filter's 341 ms
/// start before the echo, reflections arriving a little earlier included,
/// instead of at zero delay.
const HB_MARGIN_16K: f64 = 800.0;
/// The longest delay the high band's reference is read at, within its ring.
const MAX_HB_DELAY: f64 = (REF_RING - 4 * MAX_CHUNK) as f64;
/// A move of the high band's read between two blocks past one 16 kHz sample
/// (in 48 kHz samples) is the DAF moving its alignment: drift moves it far
/// less.
const HB_READ_JUMP: f64 = 3.0;

/// High-band filter block size and partition count (48 kHz): 64 partitions of
/// 256 samples ≈ 341 ms of echo-tail coverage.
const HB_BLOCK: usize = 256;
const HB_PARTS: usize = 64;

pub(crate) struct Engine {
    model: Model,
    streamer: Streamer,
    down_mic: Down3,
    down_ref: Down3,
    up_out: Up3,
    fifo_mic: Vec<f32>, // 16 kHz, awaiting a full hop
    fifo_ref: Vec<f32>,
    fifo_out: Vec<f32>,      // 48 kHz, awaiting emit
    lpf_reversed: Vec<f32>, // 7.6 kHz low-pass prototype, last tap first (complement gives the hi band)
    mic_hist: Box<[f32]>,   // raw 48 kHz mic ring, indexed by absolute sample count
    in_count: usize,        // total mic samples pushed
    out_count: usize,       // total samples emitted
    rs: Vec<f32>,           // reused resampler output
    fifo_gain: Vec<f32>,    // per-output-sample low-band suppression ratio, parallel to fifo_out
    gain_scratch: Vec<f32>, // reused per-emit gain buffer
    hb_gain: f32,           // smoothed high-band gain
    ref_hist: Box<[f32]>,   // raw 48 kHz reference ring
    hb_ref_hist: Box<[f32]>, // high band of the reference, indexed by absolute sample count
    hb: HbAec,              // high-band linear echo canceller
    hb_mic: Vec<f32>,       // accumulating high-band mic block (HB_BLOCK)
    hb_ref: Vec<f32>,       // accumulating high-band reference block
    hbout: Box<[f32]>,      // echo-cancelled high band, indexed by absolute sample count
    hb_t: usize,            // next absolute sample fed into the high-band filter
    hop_gain: [f32; 4],     // low-band output/input amplitude ratio of recent hops
    // The high band's reference delay (48 kHz) after recent hops.
    hop_delay: [Option<f64>; 4],
    // Where the high band's reference was last read; None: the direct read.
    hb_delay: Option<f64>,
    // The delay while it is locked with the direct read, which it keeps until
    // it unlocks or jumps, as a new path makes it.
    hb_direct_at: Option<f64>,
    delay_read: FractionalDelay,
    hops: usize, // neural hops processed
    /// Per neural hop not processed yet (by its index modulo the length):
    /// whether the microphone clipped within it.
    clipped: [bool; 8],
    /// The last microphone sample of the previous call, for a clip that
    /// spans two.
    last_sample: f32,
    previous_mic_energy: f64,
    hb_blk: Vec<f32>, // reused per-block output
    /// The file that tells BigSound the host hands the reference late (see
    /// [`Self::tell_late`]); `None` without a runtime directory.
    late_notice: Option<PathBuf>,
    /// The late reference was told since the engine last started.
    late_told: bool,
    /// A notice of this engine stands, or did until BigSound took it: a
    /// reset does not forget it, so the engine's end still removes it.
    notice_left: bool,
}

// `init` builds the engine on the main thread and `run` uses it on the data
// thread through a raw pointer, which the compiler cannot check.
const _: () = {
    const fn is_send<T: Send>() {}
    is_send::<Engine>()
};

impl Engine {
    pub(crate) fn new(model: Model, late_notice: Option<PathBuf>) -> Result<Self, String> {
        let streamer = Streamer::new(&model)?;
        // Reserve a complete hop before emitting audio. Starting empty inserts
        // zeros at callback boundaries until enough slack accumulates, making
        // latency depend on the callback size and desynchronizing the bands.
        // Most queued before an emit: the pre-filled hop of slack, the hop the
        // block completes, and the two samples by which the down-sampler's
        // phase lets a hop complete before its last input arrives.
        let mut fifo_out = Vec::with_capacity(2 * MAX_CHUNK + 2);
        fifo_out.resize(MAX_CHUNK, 0.0);
        let mut fifo_gain = Vec::with_capacity(2 * MAX_CHUNK + 2);
        fifo_gain.resize(MAX_CHUNK, 1.0);
        Ok(Self {
            model,
            streamer,
            down_mic: Down3::new(MAX_CHUNK),
            down_ref: Down3::new(MAX_CHUNK),
            up_out: Up3::new(Streamer::HOP),
            fifo_mic: Vec::with_capacity(2 * Streamer::HOP),
            fifo_ref: Vec::with_capacity(2 * Streamer::HOP),
            fifo_out,
            lpf_reversed: ops::resample::lpf_prototype_48k()
                .into_iter()
                .rev()
                .collect(),
            mic_hist: vec![0.0; MIC_RING].into_boxed_slice(),
            in_count: 0,
            out_count: 0,
            rs: Vec::with_capacity(MAX_CHUNK),
            fifo_gain,
            gain_scratch: Vec::with_capacity(MAX_CHUNK),
            hb_gain: 1.0,
            ref_hist: vec![0.0; MIC_RING].into_boxed_slice(),
            hb_ref_hist: vec![0.0; REF_RING].into_boxed_slice(),
            hb: HbAec::new(HB_BLOCK, HB_PARTS),
            hb_mic: Vec::with_capacity(HB_BLOCK),
            hb_ref: Vec::with_capacity(HB_BLOCK),
            hbout: vec![0.0; MIC_RING].into_boxed_slice(),
            hb_t: 0,
            hop_gain: [1.0; 4],
            hop_delay: [None; 4],
            hb_delay: None,
            hb_direct_at: None,
            delay_read: FractionalDelay::new(),
            hops: 0,
            clipped: [false; 8],
            last_sample: 0.0,
            previous_mic_energy: 0.0,
            hb_blk: vec![0.0; HB_BLOCK],
            late_notice,
            late_told: false,
            notice_left: false,
        })
    }

    /// Returns to the state `new` leaves, keeping the model, without allocating.
    pub(crate) fn reset(&mut self) {
        // Every field is named, so a new one cannot be left out.
        let Self {
            model: _,
            streamer,
            down_mic,
            down_ref,
            up_out,
            fifo_mic,
            fifo_ref,
            fifo_out,
            lpf_reversed: _,
            mic_hist,
            in_count,
            out_count,
            rs,
            fifo_gain,
            gain_scratch,
            hb_gain,
            ref_hist,
            hb_ref_hist,
            hb,
            hb_mic,
            hb_ref,
            hbout,
            hb_t,
            hop_gain,
            hop_delay,
            hb_delay,
            hb_direct_at,
            delay_read: _,
            hops,
            clipped,
            last_sample,
            previous_mic_energy,
            hb_blk,
            late_notice: _,
            late_told,
            notice_left: _,
        } = self;
        streamer.reset();
        down_mic.reset();
        down_ref.reset();
        up_out.reset();
        hb.reset();
        for buffer in [fifo_mic, fifo_ref, rs, gain_scratch, hb_mic, hb_ref] {
            buffer.clear();
        }
        fifo_out.clear();
        fifo_out.resize(MAX_CHUNK, 0.0);
        fifo_gain.clear();
        fifo_gain.resize(MAX_CHUNK, 1.0);
        for ring in [mic_hist, ref_hist, hb_ref_hist, hbout] {
            ring.fill(0.0);
        }
        *hop_delay = [None; 4];
        *hb_delay = None;
        *hb_direct_at = None;
        hb_blk.fill(0.0);
        (*in_count, *out_count, *hb_t, *hops) = (0, 0, 0, 0);
        *clipped = [false; 8];
        *last_sample = 0.0;
        *hb_gain = 1.0;
        *hop_gain = [1.0; 4];
        *previous_mic_energy = 0.0;
        *late_told = false;
    }

    /// High band (above ~8 kHz) of `hist[bi]`: the sample minus its zero-phase
    /// low-pass. Reads forward to `bi + LPF_DELAY`, so the caller must have
    /// that much history.
    fn band_hi(&self, hist: &[f32], bi: i64) -> f32 {
        let d = ops::resample::LPF_DELAY as i64;
        if bi < d {
            return 0.0; // startup: not enough history yet
        }
        // The window ends at `bi + d`; oldest first, it meets the taps reversed.
        let taps = self.lpf_reversed.len();
        let start = (bi + d + 1) as usize - taps;
        let s = start % MIC_RING;
        let lp = if s + taps <= MIC_RING {
            ops::vdot_f32(&self.lpf_reversed, &hist[s..s + taps])
        } else {
            let (old, new) = self.lpf_reversed.split_at(MIC_RING - s);
            ops::vdot_f32(old, &hist[s..]) + ops::vdot_f32(new, &hist[..new.len()])
        };
        hist[bi as usize % MIC_RING] - lp
    }

    /// Run the high-band canceller over every sample whose low-pass window is
    /// complete, filling `hbout`. The filter adapts only while the low band is
    /// strongly suppressed, a sign that echo dominates (see `hbaec`).
    ///
    /// Each block reads the ratio and the echo delay of the newest hop whose
    /// input it has entirely seen, a choice fixed by sample counts alone, so
    /// the output does not depend on how the host splits the stream. Once the
    /// delay locks, the reference is read that far back (less a margin), so
    /// an echo past the filter's span from zero is still within its reach.
    fn feed_high_band(&mut self) {
        let d = ops::resample::LPF_DELAY;
        while (self.hb_t + d) < self.in_count {
            let t = self.hb_t as i64;
            self.hb_mic.push(self.band_hi(&self.mic_hist, t));
            self.hb_ref_hist[self.hb_t % REF_RING] = self.band_hi(&self.ref_hist, t);
            self.hb_t += 1;
            if self.hb_mic.len() == HB_BLOCK {
                // The block needed `hb_t + d` input samples; hop k is complete
                // once `(k + 1) * MAX_CHUNK` have arrived.
                let (g, delay) = match ((self.hb_t + d) / MAX_CHUNK).checked_sub(1) {
                    Some(k) => {
                        debug_assert!(k < self.hops && k + self.hop_gain.len() >= self.hops);
                        let at = k % self.hop_gain.len();
                        (self.hop_gain[at], self.hop_delay[at])
                    }
                    None => (1.0, None),
                };
                // The mode is chosen when the delay locks and kept while it
                // stays locked: an echo too short for the margin keeps the
                // direct read, and a delay drifting across that line does not
                // flip it. Weights learned at one read mean nothing at
                // another, a phase off at these frequencies: a mode change, or
                // a move of the read faster than drift's, starts them afresh.
                let direct = match (delay, self.hb_direct_at) {
                    (Some(now), Some(at)) => (now - at).abs() <= HB_READ_JUMP,
                    _ => false,
                };
                let aligned =
                    delay.is_some_and(|d| !direct && (self.hb_delay.is_some() || d >= LOOKAHEAD));
                self.hb_direct_at = delay.filter(|_| !aligned);
                let delay = delay.filter(|_| aligned);
                let moved = match (delay, self.hb_delay) {
                    (Some(now), Some(before)) => (now - before).abs() > HB_READ_JUMP,
                    (now, before) => now.is_some() != before.is_some(),
                };
                if moved {
                    self.hb.reset();
                }
                self.hb_delay = delay;
                let start = self.hb_t - HB_BLOCK;
                for i in start..self.hb_t {
                    self.hb_ref.push(match delay {
                        Some(delay) => self.delay_read.read(
                            &self.hb_ref_hist,
                            i as i64,
                            delay.clamp(LOOKAHEAD, MAX_HB_DELAY),
                        ),
                        None => self.hb_ref_hist[i % REF_RING],
                    });
                }
                let adapt = g < 0.5;
                self.hb
                    .process_block(&self.hb_mic, &self.hb_ref, adapt, &mut self.hb_blk);
                for (i, &v) in self.hb_blk.iter().enumerate() {
                    self.hbout[(start + i) % MIC_RING] = v;
                }
                self.hb_mic.clear();
                self.hb_ref.clear();
            }
        }
    }

    /// Process one host block of at most `MAX_CHUNK` samples; the bound keeps
    /// the history rings from wrapping before the high band has consumed them.
    /// A block that the state turns non-finite resets the engine and passes
    /// `rec`, which the caller has made finite, through.
    pub(crate) fn run(&mut self, rec: &[f32], play: &[f32], out: &mut [f32]) {
        #[cfg(test)]
        crate::plugin_faults::hit(std::slice::from_mut(&mut self.hb_gain));
        self.cancel(rec, play, out);
        if !self.hb_gain.is_finite() || out.iter().any(|v| !v.is_finite()) {
            self.reset();
            out.copy_from_slice(rec);
        }
        if !self.late_told && self.streamer.reference_late() {
            self.late_told = true;
            self.tell_late();
        }
    }

    /// Leave the notice that the echo keeps arriving before its reference:
    /// `module-echo-cancel` read its reference ring past what was written,
    /// and only loading it again realigns the ring, which BigSound does on
    /// the notice. The one file `run` writes, once per start; the path was
    /// made at init, short enough for the open to need no allocation (see
    /// [`crate::LONGEST_NOTICE`]).
    fn tell_late(&mut self) {
        let Some(path) = &self.late_notice else {
            return;
        };
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
        {
            // One left before a reset and not taken yet stands for this one.
            Ok(_) => self.notice_left = true,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                self.notice_left = true;
            }
            Err(error) => {
                // The PipeWire log, as for a fault; a failed write must not abort.
                let _ = writeln!(
                    std::io::stderr(),
                    "spa-aec-gtcrn: cannot leave the late reference notice {}: {error}",
                    path.display()
                );
            }
        }
    }

    fn cancel(&mut self, rec: &[f32], play: &[f32], out: &mut [f32]) {
        assert!(rec.len() <= MAX_CHUNK && play.len() == rec.len() && out.len() == rec.len());
        // A 48 kHz sample reaches the 16 kHz hops `LPF_DELAY` later; hops not
        // processed yet are at most two chunks ahead, within the ring.
        for at in gtcrn_aec::clips(self.last_sample, rec) {
            let hop = (self.in_count + at + ops::resample::LPF_DELAY) / (3 * Streamer::HOP);
            if hop >= self.hops && hop < self.hops + self.clipped.len() {
                self.clipped[hop % self.clipped.len()] = true;
            }
        }
        if let Some(&last) = rec.last() {
            self.last_sample = last;
        }
        for (&m, &r) in rec.iter().zip(play.iter()) {
            self.mic_hist[self.in_count % MIC_RING] = m;
            self.ref_hist[self.in_count % MIC_RING] = r;
            self.in_count += 1;
        }
        self.down_mic.process(rec, &mut self.rs);
        self.fifo_mic.extend_from_slice(&self.rs);
        self.down_ref.process(play, &mut self.rs);
        self.fifo_ref.extend_from_slice(&self.rs);
        let mut consumed = 0;
        while let (Some(m), Some(r)) = (
            self.fifo_mic[consumed..].first_chunk(),
            self.fifo_ref[consumed..].first_chunk(),
        ) {
            let slot = self.hops % self.clipped.len();
            if std::mem::take(&mut self.clipped[slot]) {
                self.streamer.mark_clipped();
            }
            let mut o16 = self.streamer.process_hop(&self.model, m, r);
            // Suppression ratio of this hop, which drives the high-band duck. The
            // output frame need not describe the same instant as the input.
            let energy =
                |samples: &[f32]| samples.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
            let me = energy(m);
            let oe = energy(&o16);
            // The STFT's overlap-add completes the previous microphone hop:
            // the ratio is taken over that hop, as a rising word would
            // otherwise read as suppressed, and the ceiling keeps both so a
            // speech offset is not cut short.
            const MAX_GROWTH: f64 = 4.0; // energy ratio, i.e. 2x amplitude
            let described = self.previous_mic_energy;
            let ceiling = me.max(described) * MAX_GROWTH;
            self.previous_mic_energy = me;
            let oe = if oe > ceiling {
                let s = (ceiling / oe).sqrt() as f32;
                for v in &mut o16 {
                    *v *= s;
                }
                ceiling
            } else {
                oe
            };
            let g = if !self.streamer.resting() && described > 1e-9 {
                (oe / described).sqrt().clamp(0.0, 50.0) as f32
            } else {
                1.0
            };
            self.hop_gain[self.hops % self.hop_gain.len()] = g;
            self.hop_delay[self.hops % self.hop_delay.len()] = self
                .streamer
                .echo_delay()
                .map(|delay| 3.0 * (delay - HB_MARGIN_16K));
            self.hops += 1;
            self.up_out.process(&o16, &mut self.rs);
            self.fifo_out.extend_from_slice(&self.rs);
            self.fifo_gain.resize(self.fifo_out.len(), g);
            consumed += Streamer::HOP;
        }
        if consumed > 0 {
            self.fifo_mic.drain(..consumed);
            self.fifo_ref.drain(..consumed);
        }
        self.feed_high_band();
        // emit out.len() samples; zero-fill during the startup fill
        let n = out.len();
        let avail = self.fifo_out.len().min(n);
        out[..avail].copy_from_slice(&self.fifo_out[..avail]);
        out[avail..].fill(0.0);
        // Gains aligned with the emitted samples (passthrough where zero-filled).
        self.gain_scratch.clear();
        self.gain_scratch.resize(n, 1.0);
        self.gain_scratch[..avail].copy_from_slice(&self.fifo_gain[..avail]);
        self.fifo_out.drain(..avail);
        self.fifo_gain.drain(..avail);
        // Add the high band delayed by the same latency as the low band (output
        // sample p aligns with mic[p - latency]). It is ducked while the low
        // band is strongly suppressed, which means far-end echo dominates, and
        // passes while the low band is kept (near-end speech, double talk).
        // The one-pole smoothing avoids zipper noise on gain changes.
        const G_LO: f32 = 0.15; // full duck at/below this low-band ratio
        const G_HI: f32 = 0.45; // full passthrough at/above
        const SMOOTH: f32 = 0.0021; // ~10 ms one-pole at 48 kHz
        let mut hb = self.hb_gain;
        for (j, o) in out.iter_mut().enumerate() {
            let target = ((self.gain_scratch[j] - G_LO) / (G_HI - G_LO)).clamp(0.0, 1.0);
            hb += (target - hb) * SMOOTH;
            // The latency exceeds the high-band filter's lag (LPF_DELAY plus
            // one block), so the sample is always ready; before it, silence.
            let hi = match (self.out_count + j).checked_sub(AEC_LATENCY_48K) {
                Some(idx) => {
                    debug_assert!(idx + HB_BLOCK + ops::resample::LPF_DELAY < self.in_count);
                    self.hbout[idx % MIC_RING]
                }
                None => 0.0,
            };
            *o += hb * hi;
        }
        self.hb_gain = hb;
        self.out_count += n;
    }
}

impl Drop for Engine {
    /// A notice left for this engine goes with it: the canceller it asked to
    /// load again is gone already.
    fn drop(&mut self) {
        if self.notice_left
            && let Some(path) = &self.late_notice
            && let Err(error) = std::fs::remove_file(path)
            // BigSound took it already.
            && error.kind() != std::io::ErrorKind::NotFound
        {
            let _ = writeln!(
                std::io::stderr(),
                "spa-aec-gtcrn: cannot remove {}: {error}",
                path.display()
            );
        }
    }
}

#[cfg(test)]
pub(crate) fn test_engine() -> Engine {
    Engine::new(crate::test_model::model(), None).unwrap()
}

#[cfg(test)]
mod split_band_tests {
    use super::{Engine, test_engine};

    /// Run `mic`/`far` through the engine in 480-sample host blocks.
    fn drive(eng: &mut Engine, mic: &[f32], far: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; mic.len()];
        let blocks = mic
            .as_chunks::<480>()
            .0
            .iter()
            .zip(far.as_chunks::<480>().0);
        for ((m, r), o) in blocks.zip(out.as_chunks_mut::<480>().0) {
            eng.run(m, r, o);
        }
        out
    }

    fn sine(freq: f32, amplitude: f32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| amplitude * (2.0 * std::f32::consts::PI * freq * i as f32 / 48_000.0).sin())
            .collect()
    }

    // Split `x` into (low, high) band energy with the plugin's own low-pass.
    fn band_energies(x: &[f32]) -> (f64, f64) {
        let lpf = ops::resample::lpf_prototype_48k();
        let d = ops::resample::LPF_DELAY;
        let taps = lpf.len();
        let (mut lo, mut hi) = (0.0f64, 0.0f64);
        for bi in taps..x.len().saturating_sub(d) {
            let mut low = 0.0f32;
            for k in 0..taps {
                low += lpf[k] * x[bi + d - k];
            }
            let high = x[bi] - low;
            lo += f64::from(low) * f64::from(low);
            hi += f64::from(high) * f64::from(high);
        }
        (lo, hi)
    }

    /// A fresh engine is the oracle of `Engine::reset`.
    #[test]
    fn reset_engine_matches_a_fresh_one() {
        let mic = sine(300.0, 0.2, 4 * 48_000);
        let far = sine(1_000.0, 0.3, 4 * 48_000);
        let (before, after) = (2 * 48_000, 2 * 48_000..);
        let mut used = test_engine();
        drive(&mut used, &mic[..before], &far[..before]);
        used.reset();
        let mut fresh = test_engine();
        let expected = drive(&mut fresh, &mic[after.clone()], &far[after.clone()]);
        assert!(drive(&mut used, &mic[after.clone()], &far[after]) == expected);
    }

    #[test]
    fn host_block_size_leaves_output_unchanged() {
        let mic: Vec<f32> = (0..48_000)
            .map(|i| 0.1 * (i as f32 * 0.037).sin() + 0.03 * (i as f32 * 1.7).sin())
            .collect();
        let reference = vec![0.0; mic.len()];
        let render = |mut engine: Engine, quantum: usize| {
            let mut out = vec![0.0; mic.len()];
            for ((rec, play), out) in mic
                .chunks(quantum)
                .zip(reference.chunks(quantum))
                .zip(out.chunks_mut(quantum))
            {
                engine.run(rec, play, out);
            }
            out
        };
        let expected = render(test_engine(), 768);
        for quantum in [1, 128, 256, 480, 767] {
            let actual = render(test_engine(), quantum);
            let error = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(error < 1e-6, "quantum {quantum}: max sample error {error}");
        }
    }

    /// The same with an echo that clips the microphone once the delay locks:
    /// a clip straddling two host blocks is found as in one.
    #[test]
    fn host_block_size_leaves_clipped_echo_unchanged() {
        let n: usize = 6 * 48_000;
        let reference: Vec<f32> = (0..n)
            .map(|i| 0.3 * (i as f32 * 0.021).sin() * (i as f32 * 0.00031).sin())
            .collect();
        let mic: Vec<f32> = (0..n)
            .map(|i: usize| {
                (12.0 * i.checked_sub(4800).map_or(0.0, |j| reference[j])).clamp(-1.0_f32, 1.0)
            })
            .collect();
        let render = |mut engine: Engine, quantum: usize| {
            let mut out = vec![0.0; n];
            for ((rec, play), out) in mic
                .chunks(quantum)
                .zip(reference.chunks(quantum))
                .zip(out.chunks_mut(quantum))
            {
                engine.run(rec, play, out);
            }
            out
        };
        let expected: Vec<f32> = render(test_engine(), 768);
        for quantum in [1, 480, 767] {
            let actual: Vec<f32> = render(test_engine(), quantum);
            let error = actual
                .iter()
                .zip(&expected)
                .map(|(a, b): (&f32, &f32)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(error < 1e-6, "quantum {quantum}: max sample error {error}");
        }
    }

    #[test]
    fn both_bands_have_the_documented_latency() {
        // One click with a quiet bed: the output's strongest sample is the
        // click, delayed by the plugin latency.
        let mut mic = sine(300.0, 1e-3, 3 * 48_000);
        let click = 2 * 48_000;
        mic[click] = 0.5;
        let out = drive(&mut test_engine(), &mic, &vec![0.0; mic.len()]);
        let peak = (0..out.len())
            .max_by(|&a, &b| out[a].abs().total_cmp(&out[b].abs()))
            .unwrap();
        assert_eq!(peak - click, super::AEC_LATENCY_48K);
    }

    #[test]
    fn silent_microphone_emits_no_echo() {
        let mut seed = 17_u32;
        let reference: Vec<f32> = (0..3 * 48_000)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                0.2 * ((seed >> 9) as f32 / 8_388_608.0 - 1.0)
            })
            .collect();
        let mic: Vec<f32> = reference
            .iter()
            .enumerate()
            .map(|(i, &r)| if i < 48_000 { 0.4 * r } else { 0.0 })
            .collect();
        let out = drive(&mut test_engine(), &mic, &reference);
        let peak = out[2 * 48_000..]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f32, f32::max);
        assert!(peak < 1e-7, "silent microphone emitted echo: peak {peak}");
    }

    // The high band must be the mic's complement above 8 kHz: ~0 for an
    // in-band tone, ~full for a tone above it. Isolates the split filter.
    fn hiband_rms(freq: f32) -> f32 {
        let mut eng = test_engine();
        let mic = sine(freq, 0.2, 48_000);
        let (s, e) = (24_000, 43_200);
        let mut acc = 0.0f32;
        let delay = ops::resample::LPF_DELAY;
        for (i, &sample) in mic.iter().enumerate() {
            eng.mic_hist[eng.in_count % super::MIC_RING] = sample;
            eng.in_count += 1;
            // Consume while the FIR window is still present in the ring.
            if i >= delay {
                let bi = i - delay;
                if (s..e).contains(&bi) {
                    let value = eng.band_hi(&eng.mic_hist, bi as i64);
                    acc += value * value;
                }
            }
        }
        (acc / (e - s) as f32).sqrt()
    }

    /// The high band is the sample minus the direct 193-tap low-pass sum,
    /// for windows that wrap the ring and windows that do not.
    #[test]
    fn hi_band_matches_direct_convolution() {
        let eng = test_engine();
        let lpf = ops::resample::lpf_prototype_48k();
        let d = ops::resample::LPF_DELAY;
        let mut state = 5u32;
        let x: Vec<f32> = (0..2 * super::MIC_RING)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / 16_777_216.0 - 0.5
            })
            .collect();
        // The ring holds absolute samples MIC_RING / 2 .. 3 * MIC_RING / 2.
        let span = super::MIC_RING / 2..3 * super::MIC_RING / 2;
        let mut hist = vec![0.0f32; super::MIC_RING];
        for i in span.clone() {
            hist[i % super::MIC_RING] = x[i];
        }
        for bi in span.start + lpf.len()..span.end - d {
            let low: f64 = (0..lpf.len())
                .map(|k| f64::from(lpf[k]) * f64::from(x[bi + d - k]))
                .sum();
            let want = f64::from(x[bi]) - low;
            let got = f64::from(eng.band_hi(&hist, bi as i64));
            assert!((got - want).abs() < 1e-5, "sample {bi}: {got} vs {want}");
        }
    }

    #[test]
    fn hi_band_is_the_complement() {
        let inrms = 0.2 / 2f32.sqrt();
        let lo = hiband_rms(1000.0);
        let hi = hiband_rms(12000.0);
        assert!(lo < 0.05 * inrms, "1 kHz leaked into hi band: {lo:.4}");
        assert!(hi > 0.9 * inrms, "12 kHz missing from hi band: {hi:.4}");
    }

    // The network cancels only up to 8 kHz; on far-end-only echo the high band
    // must still be removed, by the linear filter and the duck.
    #[test]
    fn far_end_echo_cancelled_in_both_bands() {
        let n = 4 * 48_000;
        let mut seed = 99u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 9) as f32 / 8_388_608.0 - 1.0
        };
        let far: Vec<f32> = (0..n)
            .map(|i| {
                let tau = 2.0 * std::f32::consts::PI * i as f32 / 48_000.0;
                0.12 * ((tau * 500.0).sin()
                    + (tau * 3000.0).sin()
                    + (tau * 11000.0).sin()
                    + (tau * 14000.0).sin())
                    + 0.02 * rng()
            })
            .collect();
        let delay = 240;
        let mic: Vec<f32> = (0..n)
            .map(|i| {
                if i >= delay {
                    0.4 * far[i - delay]
                } else {
                    0.0
                }
            })
            .collect();
        let out = drive(&mut test_engine(), &mic, &far);
        // Measure the converged tail only.
        let tail = 2 * 48_000;
        let (mic_lo, mic_hi) = band_energies(&mic[tail..]);
        let (out_lo, out_hi) = band_energies(&out[tail..]);
        let erle = |i: f64, o: f64| 10.0 * (i / o.max(1e-12)).log10();
        let (erle_lo, erle_hi) = (erle(mic_lo, out_lo), erle(mic_hi, out_hi));
        eprintln!("per-band ERLE: <8kHz = {erle_lo:.1} dB, >8kHz = {erle_hi:.1} dB");
        assert!(erle_lo > 12.0, "low band not cancelled: {erle_lo:.1} dB");
        assert!(erle_hi > 12.0, "high band not cancelled: {erle_hi:.1} dB");
    }

    // An echo 400 ms late, past the high-band filter's 341 ms from zero delay
    // (Bluetooth speakers and a room), is within its reach once the reference
    // is aligned to the locked delay: while the near end talks, which opens
    // the duck, its high band is cancelled.
    #[test]
    fn late_high_band_echo_is_cancelled() {
        let n: usize = 12 * 48_000;
        let mut seed = 0x2468u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 9) as f32 / 8_388_608.0 - 1.0
        };
        let far: Vec<f32> = (0..n).map(|_| 0.1 * rng()).collect();
        let delay = 19_200usize;
        let echo: Vec<f32> = (0..n)
            .map(|i| i.checked_sub(delay).map_or(0.0, |j| 0.4 * far[j]))
            .collect();
        // The near end, a low tone with nothing above 8 kHz, from the 8th second.
        let near = sine(300.0, 0.3, n);
        let mic: Vec<f32> = (0..n)
            .map(|i| echo[i] + if i >= 8 * 48_000 { near[i] } else { 0.0 })
            .collect();
        let out = drive(&mut test_engine(), &mic, &far);
        let tail = 10 * 48_000;
        let (_, echo_hi) = band_energies(&echo[tail..]);
        let (_, out_hi) = band_energies(&out[tail..]);
        let erle = 10.0 * (echo_hi / out_hi.max(1e-12)).log10();
        eprintln!("late high-band echo: {erle:.1} dB cancelled");
        assert!(erle > 10.0, "late high-band echo: {erle:.1} dB cancelled");
    }

    /// The high band's weights belong to the read they were learned at: after
    /// the echo jumps, double talk freezes them, and stale ones must not add
    /// echo.
    #[test]
    fn high_band_echo_after_a_jump_is_not_amplified() {
        let n: usize = 24 * 48_000;
        let mut seed = 0x1357u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 9) as f32 / 8_388_608.0 - 1.0
        };
        let far: Vec<f32> = (0..n).map(|_| 0.1 * rng()).collect();
        let jump = 10 * 48_000;
        let echo: Vec<f32> = (0..n)
            .map(|i| {
                let delay = if i < jump { 19_200 } else { 25_003 };
                i.checked_sub(delay).map_or(0.0, |j| 0.4 * far[j])
            })
            .collect();
        // Double talk from the jump on: a low tone with nothing above 8 kHz.
        let near = sine(300.0, 0.3, n);
        let mic: Vec<f32> = (0..n)
            .map(|i| echo[i] + if i >= jump { near[i] } else { 0.0 })
            .collect();
        let out = drive(&mut test_engine(), &mic, &far);
        let tail = 18 * 48_000;
        let (_, echo_hi) = band_energies(&echo[tail..]);
        let (_, out_hi) = band_energies(&out[tail..]);
        let erle = 10.0 * (echo_hi / out_hi.max(1e-12)).log10();
        eprintln!("high-band echo after a jump: {erle:.1} dB cancelled");
        assert!(
            erle > -1.0,
            "high-band echo after a jump: {erle:.1} dB cancelled"
        );
    }

    /// A 2 ms jump, under what moves the alignment, while the near end
    /// talks: the high band's frozen weights must not add echo.
    #[test]
    fn high_band_echo_after_a_small_jump_is_not_amplified() {
        let n: usize = 24 * 48_000;
        let mut seed = 0x2468u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 9) as f32 / 8_388_608.0 - 1.0
        };
        let far: Vec<f32> = (0..n).map(|_| 0.1 * rng()).collect();
        let jump = 10 * 48_000;
        let echo: Vec<f32> = (0..n)
            .map(|i| {
                let delay = if i < jump { 19_200 } else { 19_296 };
                i.checked_sub(delay).map_or(0.0, |j| 0.4 * far[j])
            })
            .collect();
        let near = sine(300.0, 0.3, n);
        let mic: Vec<f32> = (0..n)
            .map(|i| echo[i] + if i >= jump { near[i] } else { 0.0 })
            .collect();
        let out = drive(&mut test_engine(), &mic, &far);
        let tail = 12 * 48_000;
        let (_, echo_hi) = band_energies(&echo[tail..]);
        let (_, out_hi) = band_energies(&out[tail..]);
        let erle = 10.0 * (echo_hi / out_hi.max(1e-12)).log10();
        assert!(
            erle > -1.0,
            "high-band echo after a small jump: {erle:.1} dB cancelled"
        );
    }

    // A 12 kHz tone, above the network's band, must reach the output.
    #[test]
    fn high_band_survives() {
        let mic = sine(12000.0, 0.2, 48_000);
        let out = drive(&mut test_engine(), &mic, &vec![0.0; mic.len()]);
        let rms = |x: &[f32]| (x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        let (mi, oi) = (rms(&mic[24_000..]), rms(&out[24_000..]));
        assert!(
            oi > 0.5 * mi,
            "12 kHz tone lost: out RMS {oi:.4} vs in {mi:.4}"
        );
    }

    /// A low band quiet enough to rest the network says nothing about echo,
    /// so the high band above it passes undiminished.
    #[test]
    fn high_band_survives_a_resting_network() {
        let n = 4 * 48_000;
        // The tone leaks into the 16 kHz band about 62 dB down: low enough.
        let mic: Vec<f32> = sine(12000.0, 0.05, n)
            .iter()
            .zip(sine(1000.0, 1e-4, n))
            .map(|(h, l)| h + l)
            .collect();
        let out = drive(&mut test_engine(), &mic, &vec![0.0; n]);
        let tail = 3 * 48_000;
        let (_, mhi) = band_energies(&mic[tail..]);
        let (_, ohi) = band_energies(&out[tail..]);
        let keep_hi = (ohi / mhi.max(1e-12)).sqrt();
        assert!(
            keep_hi > 0.8,
            "high band ducked while resting: {keep_hi:.2}x"
        );
    }

    // Without a far-end reference the low band is kept (ratio ~1), so the duck
    // must leave the near-end high band alone.
    #[test]
    fn near_end_high_band_is_preserved() {
        let low = sine(1000.0, 0.2, 2 * 48_000);
        let mic: Vec<f32> = sine(12000.0, 0.2, low.len())
            .iter()
            .zip(&low)
            .map(|(h, l)| h + l)
            .collect();
        let out = drive(&mut test_engine(), &mic, &vec![0.0; mic.len()]);
        let half = mic.len() / 2;
        let (_, mhi) = band_energies(&mic[half..]);
        let (_, ohi) = band_energies(&out[half..]);
        let keep_hi = (ohi / mhi.max(1e-12)).sqrt();
        assert!(keep_hi > 0.8, "near-end >8 kHz was ducked: {keep_hi:.2}x");
    }

    /// A word that rises out of far-end echo keeps its high band: the duck
    /// reads the low band's ratio over the input its output describes, which
    /// on a rising level is the hop before the newest.
    #[test]
    fn rising_near_end_keeps_its_high_band() {
        const HOP: usize = super::MAX_CHUNK;
        let n = 4 * 48_000;
        let onset = 3 * 48_000;
        let mut seed = 0x1357u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 9) as f32 / 8_388_608.0 - 1.0
        };
        let far: Vec<f32> = (0..n).map(|_| 0.1 * rng()).collect();
        // 12 dB a hop for four hops, as a plosive opens a syllable.
        let rise = |i: usize| 4f32.powf(((i - onset) / HOP).min(4) as f32 - 4.0);
        let low = sine(300.0, 0.2, n);
        let high = sine(12000.0, 0.1, n);
        let near: Vec<f32> = (0..n)
            .map(|i| {
                if i < onset {
                    0.0
                } else {
                    rise(i) * (low[i] + high[i])
                }
            })
            .collect();
        let mic: Vec<f32> = (0..n)
            .map(|i| near[i] + i.checked_sub(240).map_or(0.0, |j| 0.4 * far[j]))
            .collect();
        let out = drive(&mut test_engine(), &mic, &far);
        // The rise's last two hops, from where the word outgrows the echo,
        // with the band filter's span before them.
        let span = onset + 2 * HOP - 300..onset + 4 * HOP;
        let late = span.start + super::AEC_LATENCY_48K..span.end + super::AEC_LATENCY_48K;
        let (_, near_hi) = band_energies(&near[span]);
        let (_, out_hi) = band_energies(&out[late]);
        let keep_hi = (out_hi / near_hi.max(1e-12)).sqrt();
        assert!(
            keep_hi > 0.7,
            "rising near end lost its >8 kHz: {keep_hi:.2}x"
        );
    }
}

#[cfg(test)]
mod late_reference_tests {
    use super::Engine;
    use std::path::PathBuf;

    /// White noise, zero mean, at -16 dBFS, from a fixed seed.
    fn noise(n: usize) -> Vec<f32> {
        let mut seed = 11u32;
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * 0.27
            })
            .collect()
    }

    /// Eight seconds of the far end, its echo `lag` samples after it
    /// (negative: before it), each 480-sample block through `eng`.
    fn play(eng: &mut Engine, lag: isize) {
        play_far(eng, &noise(8 * 48_000 + 24_000), lag);
    }

    /// As [`play`], of `far`.
    fn play_far(eng: &mut Engine, far: &[f32], lag: isize) {
        let start = 12_000;
        let far_end = &far[start..start + 8 * 48_000];
        let echo: Vec<f32> = (0..far_end.len())
            .map(|i| 0.5 * far[(start as isize + i as isize - lag) as usize])
            .collect();
        let mut out = [0.0f32; 480];
        for (m, r) in echo
            .as_chunks::<480>()
            .0
            .iter()
            .zip(far_end.as_chunks::<480>().0)
        {
            eng.run(m, r, &mut out);
        }
    }

    /// A folder of its own for a test's notice, removed with it.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("spa-aec-gtcrn-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn notice(&self) -> PathBuf {
            self.0.join("notice")
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Guards: regression: PipeWire's echo-cancel module handing the
    /// reference 234 ms late, its ring read past what was written; the
    /// notice is what makes BigSound load the canceller again.
    #[test]
    fn a_late_reference_leaves_a_notice() {
        let folder = Folder::new("late");
        let path = folder.notice();
        let mut eng = Engine::new(crate::test_model::model(), Some(path.clone())).unwrap();
        play(&mut eng, -11_232);
        assert!(
            path.exists(),
            "no notice for an echo 234 ms before its reference"
        );
        drop(eng);
        assert!(!path.exists(), "the notice outlived its engine");
    }

    /// A far end that loops every 250 ms, its echo 200 ms after it, leads
    /// by the loop's period too: an alias of the echo, which leaves none.
    #[test]
    fn a_looping_far_end_leaves_none() {
        let folder = Folder::new("loop");
        let path = folder.notice();
        let looped = noise(12_000);
        let far: Vec<f32> = looped
            .iter()
            .copied()
            .cycle()
            .take(8 * 48_000 + 24_000)
            .collect();
        let mut eng = Engine::new(crate::test_model::model(), Some(path.clone())).unwrap();
        play_far(&mut eng, &far, 9_600);
        assert!(!path.exists(), "a notice for a looping far end");
    }

    #[test]
    fn an_echo_after_its_reference_leaves_none() {
        let folder = Folder::new("causal");
        let path = folder.notice();
        let mut eng = Engine::new(crate::test_model::model(), Some(path.clone())).unwrap();
        play(&mut eng, 2_880);
        assert!(
            !path.exists(),
            "a notice for an echo 60 ms after its reference"
        );
    }
}
