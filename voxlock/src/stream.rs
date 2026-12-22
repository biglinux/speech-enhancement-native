//! 16 kHz streaming through the separator: any block size in, the same number
//! of samples out, [`DELAY`] samples late. Frames run as soon as their hop is
//! complete, up to [`MAX_FRAMES`] per call, and overlap-add with the gain of
//! [`isolate`](crate::isolate). Without a voice the input passes through with
//! the same delay, and the separator does not run; when one returns mid-stream,
//! the separator runs again from three frames back, the frames whose overlap-add
//! the next output completes, with the state it had before the pause.

use crate::{GAIN, HOP, MAX_FRAMES, Model, N_FFT, Separator, Voice};

/// Input to output delay: a window less a hop for the overlap-add, and a hop
/// less a sample for collecting the hop.
pub const DELAY: usize = N_FFT - 1;
/// Input history each frame needs besides its new hop.
const HISTORY: usize = N_FFT - HOP;
/// Frames before the first output hop that overlap it.
const WARMUP: usize = N_FFT / HOP - 1;
/// Input kept before the next hop: one window's history for each warm-up frame too.
const KEEP: usize = HISTORY + WARMUP * HOP;
/// The output queue: its prefill and what one batch adds.
const QUEUE: usize = HOP - 1 + MAX_FRAMES * HOP;

/// Which frames the stream separates, given a voice.
#[derive(Clone, Copy, PartialEq)]
pub enum Separate {
    Always,
    /// Those with a hop of this mean square or more in their window, which shows
    /// it three hops before the frame's output does.
    Loud(f32),
    /// None: the input passes, as late as separated output.
    Never,
}

pub struct Stream {
    sep: Separator,
    /// [`KEEP`] samples, then the input of hops not run yet.
    input: Vec<f32>,
    frames: Vec<f32>,
    ola: Vec<f32>,
    /// `Σ hann²` over the four frames overlapping each position of a hop, summed
    /// in frame order as `isolate` sums it.
    env: [f32; HOP],
    queue: [f32; QUEUE],
    /// Whether each queued sample came from the separator.
    from_separator: [bool; QUEUE],
    head: usize,
    len: usize,
    /// Whether the last hop was separated, and whether no hop has run since the
    /// stream started.
    separating: bool,
    fresh: bool,
    frames_separated: u64,
}

impl Stream {
    /// For live audio, with [`Separator::new`].
    pub fn new(model: &Model) -> Self {
        Self::with(model, Separator::new(model))
    }

    /// For whole recordings, with [`Separator::with_threads`].
    pub fn with_threads(model: &Model, threads: usize) -> Self {
        Self::with(model, Separator::with_threads(model, threads))
    }

    fn with(model: &Model, sep: Separator) -> Self {
        let env = std::array::from_fn(|r| {
            (0..N_FFT / HOP).rev().fold(0.0, |s, j| {
                s + model.hann[j * HOP + r] * model.hann[j * HOP + r]
            })
        });
        let mut s = Self {
            sep,
            input: Vec::with_capacity(KEEP + MAX_FRAMES * HOP),
            frames: vec![0.0; MAX_FRAMES * N_FFT],
            ola: vec![0.0; N_FFT],
            env,
            queue: [0.0; QUEUE],
            from_separator: [false; QUEUE],
            head: 0,
            len: 0,
            separating: false,
            fresh: true,
            frames_separated: 0,
        };
        s.reset();
        s
    }

    /// Lets the separator ask RTKit for its workers' priority (see
    /// [`Separator::allow_blocking`]).
    pub fn allow_blocking(&mut self) {
        self.sep.allow_blocking();
    }

    /// Whether separated output is silent, and cheaper, while the speaker is absent
    /// (see [`Separator::rest_absent`]).
    pub fn rest_absent(&mut self, on: bool) {
        self.sep.rest_absent(on);
    }

    /// The input's share of the separated output while the speaker is present (see
    /// [`Separator::keep_original`]).
    pub fn keep_original(&mut self, share: f32) {
        self.sep.keep_original(share);
    }

    /// See [`Separator::script_presence`].
    #[cfg(test)]
    pub fn script_presence(&mut self, present: crate::presence::Script) {
        self.sep.script_presence(present);
    }

    /// Starts a new stream: silent history, empty overlap-add, fresh LSTM state.
    pub fn reset(&mut self) {
        self.sep.reset();
        self.input.clear();
        self.input.resize(KEEP, 0.0);
        self.ola.fill(0.0);
        self.queue.fill(0.0);
        self.from_separator.fill(false);
        self.head = 0;
        self.len = HOP - 1;
        self.separating = false;
        self.fresh = true;
    }

    /// `y[i]` is the separated input from [`DELAY`] samples before `x[i]`, or that
    /// input itself; `separated[i]` says which. All three slices have the same
    /// length.
    pub fn process(
        &mut self,
        model: &Model,
        voice: Option<&Voice>,
        which: Separate,
        x: &[f32],
        y: &mut [f32],
        separated: &mut [bool],
    ) {
        assert!(x.len() == y.len() && x.len() == separated.len());
        let mut done = 0;
        while done < x.len() {
            // At most a batch of hops at a time, so the queue never overflows.
            let room = KEEP + MAX_FRAMES * HOP - self.input.len();
            let take = room.min(x.len() - done);
            self.input.extend_from_slice(&x[done..done + take]);
            let k = (self.input.len() - KEEP) / HOP;
            if k > 0 {
                self.run(model, voice, which, k);
            }
            for (o, s) in y[done..done + take]
                .iter_mut()
                .zip(&mut separated[done..done + take])
            {
                (*o, *s) = (self.queue[self.head], self.from_separator[self.head]);
                self.head = (self.head + 1) % QUEUE;
                self.len -= 1;
            }
            done += take;
        }
    }

    /// Frames run through the whole separator since the stream was made.
    pub fn frames_separated(&self) -> u64 {
        self.frames_separated
    }

    /// Whether the last hop ran through the separator.
    #[cfg(test)]
    pub fn separating(&self) -> bool {
        self.separating
    }

    /// Runs the `k` complete hops in `input` and queues their output.
    fn run(&mut self, model: &Model, voice: Option<&Voice>, which: Separate, k: usize) {
        let wav = &self.input[WARMUP * HOP..KEEP + k * HOP];
        let floor = match which {
            Separate::Loud(floor) => floor,
            _ => f32::INFINITY,
        };
        let loud: [bool; MAX_FRAMES + WARMUP] = std::array::from_fn(|j| {
            j < k + WARMUP
                && wav[j * HOP..(j + 1) * HOP]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
                    >= floor * HOP as f32
        });
        let on: [bool; MAX_FRAMES] = std::array::from_fn(|t| {
            voice.is_some()
                && match which {
                    Separate::Always => true,
                    Separate::Loud(_) => loud[t..t + WARMUP + 1].contains(&true),
                    Separate::Never => false,
                }
        });
        let mut t = 0;
        while t < k {
            let end = (t + 1..k).find(|&e| on[e] != on[t]).unwrap_or(k);
            match voice.filter(|_| on[t]) {
                Some(voice) => self.separate(model, voice, t, end),
                None => self.pass(t, end),
            }
            t = end;
        }
        self.fresh = false;
        self.input.drain(..k * HOP);
    }

    /// Separates frames `a..b`, running the three frames before them first if the
    /// frame before passed through. The separator keeps its state across the
    /// pause: started from zero, it would take a while to hold the voice again and
    /// let others through meanwhile.
    fn separate(&mut self, model: &Model, voice: &Voice, a: usize, b: usize) {
        if !self.separating {
            self.ola.fill(0.0);
            if !(self.fresh && a == 0) {
                // Frame `a - WARMUP` starts at `input[a·HOP..]`.
                let warm = &self.input[a * HOP..a * HOP + (WARMUP - 1) * HOP + N_FFT];
                let out = &mut self.frames[..WARMUP * N_FFT];
                self.sep.frames(model, voice, warm, out);
                for t in 0..WARMUP {
                    add(&mut self.ola, &out[t * N_FFT..(t + 1) * N_FFT]);
                    // Their own hops went out passed through.
                    self.ola.copy_within(HOP.., 0);
                    self.ola[N_FFT - HOP..].fill(0.0);
                }
            }
            self.separating = true;
        }
        let at = (WARMUP + a) * HOP;
        let wav = &self.input[at..at + (b - a - 1) * HOP + N_FFT];
        let out = &mut self.frames[..(b - a) * N_FFT];
        self.frames_separated += self.sep.frames(model, voice, wav, out) as u64;
        for t in 0..b - a {
            add(&mut self.ola, &self.frames[t * N_FFT..(t + 1) * N_FFT]);
            let mut hop = [0.0; HOP];
            for r in 0..HOP {
                hop[r] = self.ola[r] / self.env[r] * GAIN;
            }
            self.ola.copy_within(HOP.., 0);
            self.ola[N_FFT - HOP..].fill(0.0);
            self.push(&hop, true);
        }
    }

    /// Passes the hops of frames `a..b` through: the oldest hop of each frame's
    /// window, where the overlap-add completes its output.
    fn pass(&mut self, a: usize, b: usize) {
        self.separating = false;
        for t in a..b {
            let at = (WARMUP + t) * HOP;
            let hop: [f32; HOP] = self.input[at..at + HOP].try_into().expect("one hop");
            self.push(&hop, false);
        }
    }

    fn push(&mut self, hop: &[f32; HOP], separated: bool) {
        for &v in hop {
            let at = (self.head + self.len) % QUEUE;
            (self.queue[at], self.from_separator[at]) = (v, separated);
            self.len += 1;
        }
    }
}

fn add(ola: &mut [f32], frame: &[f32]) {
    for (o, &f) in ola.iter_mut().zip(frame) {
        *o += f;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{skipped, synthetic_model, synthetic_speech};

    // Any block partition gives the samples `isolate`'s arithmetic gives for the
    // input behind a window of silence, `DELAY` samples late.
    #[test]
    fn matches_whole_signal_overlap_add() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let x = synthetic_speech(16000 + 77);
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let mut padded = vec![0.0; HISTORY];
        padded.extend_from_slice(&x);
        let frames = 1 + (padded.len() - N_FFT) / HOP;
        let (mut sum, mut env) = (vec![0.0f32; padded.len()], vec![0.0f32; padded.len()]);
        let mut sep = Separator::new(&model);
        let mut out = vec![0.0; N_FFT];
        for f in 0..frames {
            let at = f * HOP;
            sep.frames(&model, &voice, &padded[at..at + N_FFT], &mut out);
            for n in 0..N_FFT {
                sum[at + n] += out[n];
                env[at + n] += model.hann[n] * model.hann[n];
            }
        }
        // Positions every frame of a full window covers and the stream has output.
        let want: Vec<f32> = (HISTORY..HISTORY + x.len() - DELAY)
            .map(|p| sum[p] / env[p] * GAIN)
            .collect();
        for block in [1, 7, 128, 500, 4000] {
            let mut stream = Stream::new(&model);
            let (mut y, mut sep) = (vec![0.0; x.len()], vec![false; x.len()]);
            for ((xs, ys), ss) in x
                .chunks(block)
                .zip(y.chunks_mut(block))
                .zip(sep.chunks_mut(block))
            {
                stream.process(&model, Some(&voice), Separate::Always, xs, ys, ss);
            }
            assert!(sep[..HOP - 1].iter().all(|&s| !s) && sep[HOP - 1..].iter().all(|&s| s));
            assert_eq!(&y[DELAY..], &want[..], "block {block}");
        }
    }

    // A voice that arrives mid-stream separates from the hop after, exactly as a
    // separator started three frames before it; the hops before pass through.
    #[test]
    fn resumes_three_frames_back() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let x = synthetic_speech(12000);
        let start = 40 * HOP;
        let mut stream = Stream::new(&model);
        let (mut y, mut sep) = (vec![0.0; x.len()], vec![false; x.len()]);
        stream.process(
            &model,
            None,
            Separate::Always,
            &x[..start],
            &mut y[..start],
            &mut sep[..start],
        );
        let (xs, ys, ss) = (&x[start..], &mut y[start..], &mut sep[start..]);
        stream.process(&model, Some(&voice), Separate::Always, xs, ys, ss);
        // Frame f runs on `padded[f·HOP..][..N_FFT]` once input hop f is in, and
        // completes output position `f·HOP` of `padded`, which leaves the queue as
        // output `f·HOP + HOP - 1`: the first separated output is `start + HOP - 1`.
        let resumed = start + HOP - 1;
        assert_eq!(&y[DELAY..resumed], &x[..resumed - DELAY]);
        assert!(sep[..resumed].iter().all(|&s| !s) && sep[resumed..].iter().all(|&s| s));
        let mut padded = vec![0.0; HISTORY];
        padded.extend_from_slice(&x);
        let first = start / HOP;
        let mut sep = Separator::new(&model);
        let (mut sum, mut out) = (vec![0.0f32; padded.len()], vec![0.0; N_FFT]);
        for f in first - WARMUP..(padded.len() - N_FFT) / HOP + 1 {
            sep.frames(&model, &voice, &padded[f * HOP..f * HOP + N_FFT], &mut out);
            add(&mut sum[f * HOP..], &out);
        }
        for i in resumed..x.len() {
            let p = i - (HOP - 1);
            assert_eq!(y[i], sum[p] / stream.env[p % HOP] * GAIN, "sample {i}");
        }
    }

    // With the gate closed, loud input between silences is separated from its
    // first sample to its last: a frame's window holds a loud hop three hops before
    // the frame's output does, and still while the output reaches it.
    #[test]
    fn separates_loud_input_unprompted() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let (onset, end) = (30 * HOP + 17, 30 * HOP + 17 + 6000);
        let mut x = vec![0.0; onset];
        x.extend(synthetic_speech(end - onset));
        x.resize(end + 20 * HOP, 0.0);
        for block in [1, 100, 1000] {
            let mut stream = Stream::new(&model);
            let (mut y, mut sep) = (vec![0.0; x.len()], vec![false; x.len()]);
            for ((xs, ys), ss) in x
                .chunks(block)
                .zip(y.chunks_mut(block))
                .zip(sep.chunks_mut(block))
            {
                stream.process(&model, Some(&voice), Separate::Loud(1e-6), xs, ys, ss);
            }
            assert!(
                sep[onset + DELAY..end + DELAY].iter().all(|&s| s),
                "block {block}"
            );
            assert!(!sep[DELAY] && !sep[x.len() - 1], "block {block}");
        }
    }

    // `Never` passes even loud speech, which `Always` separates.
    #[test]
    fn never_passes_loud_input() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let x = synthetic_speech(20 * HOP);
        for (which, separates) in [(Separate::Never, false), (Separate::Always, true)] {
            let mut stream = Stream::new(&model);
            let (mut y, mut sep) = (vec![0.0; x.len()], vec![false; x.len()]);
            stream.process(&model, Some(&voice), which, &x, &mut y, &mut sep);
            assert_eq!(sep[DELAY..].iter().any(|&s| s), separates);
        }
    }

    // The original joins the separated voice in time and in sign: a share of 1 is
    // the delayed input.
    #[test]
    fn whole_original_is_the_input() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let x = synthetic_speech(40 * HOP);
        let mut stream = Stream::new(&model);
        stream.keep_original(1.0);
        stream.script_presence(|_| true);
        let (mut y, mut sep) = (vec![0.0; x.len()], vec![false; x.len()]);
        stream.process(&model, Some(&voice), Separate::Always, &x, &mut y, &mut sep);
        // The first frames of a stream overlap ones that never ran.
        for i in DELAY + N_FFT..x.len() {
            let want = x[i - DELAY];
            assert!((y[i] - want).abs() < 1e-5, "sample {i}: {} vs {want}", y[i]);
        }
    }

    // Separating, pausing and separating again gives what one separator running
    // through the pause gives, from the hop after it on: its state carries over,
    // and the three frames before the hop warm the overlap-add up.
    #[test]
    fn keeps_its_state_across_a_rest() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let voice = model.enroll(&synthetic_speech(crate::VOICE_LEN)).unwrap();
        let x = synthetic_speech(16_000);
        let (rest, back) = (40 * HOP, 70 * HOP);
        let mut stream = Stream::new(&model);
        let (mut y, mut sep) = (vec![0.0; x.len()], vec![false; x.len()]);
        for (r, voice) in [
            (0..rest, Some(&voice)),
            (rest..back, None),
            (back..x.len(), Some(&voice)),
        ] {
            stream.process(
                &model,
                voice,
                Separate::Always,
                &x[r.clone()],
                &mut y[r.clone()],
                &mut sep[r],
            );
        }
        let mut padded = vec![0.0; HISTORY];
        padded.extend_from_slice(&x);
        let mut sep = Separator::new(&model);
        let (mut sum, mut out) = (vec![0.0f32; padded.len()], vec![0.0; N_FFT]);
        let last = (padded.len() - N_FFT) / HOP;
        for f in (0..rest / HOP).chain(back / HOP - WARMUP..=last) {
            sep.frames(&model, &voice, &padded[f * HOP..f * HOP + N_FFT], &mut out);
            if f >= back / HOP - WARMUP {
                add(&mut sum[f * HOP..], &out);
            }
        }
        for i in back + HOP - 1..x.len() {
            let p = i - (HOP - 1);
            assert_eq!(y[i], sum[p] / stream.env[p % HOP] * GAIN, "sample {i}");
        }
    }

    #[test]
    fn passes_input_through_without_voice() {
        if skipped() {
            return;
        }
        let model = synthetic_model();
        let x = synthetic_speech(3000);
        let mut stream = Stream::new(&model);
        let (mut y, mut sep) = (vec![1.0; x.len()], vec![true; x.len()]);
        for ((xs, ys), ss) in x
            .chunks(300)
            .zip(y.chunks_mut(300))
            .zip(sep.chunks_mut(300))
        {
            stream.process(&model, None, Separate::Always, xs, ys, ss);
        }
        assert!(sep.iter().all(|&s| !s));
        assert!(y[..DELAY].iter().all(|&v| v == 0.0));
        assert_eq!(&y[DELAY..], &x[..x.len() - DELAY]);
    }
}
