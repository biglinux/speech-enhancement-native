//! 16 kHz streaming through the separator: any block size in, the same number
//! of samples out, [`DELAY`] samples late. Frames run as soon as their hop is
//! complete, up to [`MAX_FRAMES`] per call, and overlap-add with the gain of
//! [`isolate`](crate::isolate). Without a voice the input passes through with
//! the same delay.

use crate::{GAIN, HOP, MAX_FRAMES, Model, N_FFT, Separator, Voice};

/// Input to output delay: a window less a hop for the overlap-add, and a hop
/// less a sample for collecting the hop.
pub const DELAY: usize = N_FFT - 1;
/// Input history each frame needs besides its new hop.
const HISTORY: usize = N_FFT - HOP;
/// The output queue: its prefill and what one batch adds.
const QUEUE: usize = HOP - 1 + MAX_FRAMES * HOP;

pub struct Stream {
    sep: Separator,
    /// [`HISTORY`] samples, then the input of hops not run yet.
    input: Vec<f32>,
    frames: Vec<f32>,
    ola: Vec<f32>,
    /// `Σ hann²` over the four frames overlapping each position of a hop, summed
    /// in frame order as `isolate` sums it.
    env: [f32; HOP],
    queue: [f32; QUEUE],
    head: usize,
    len: usize,
}

impl Stream {
    pub fn new(model: &Model) -> Self {
        let env = std::array::from_fn(|r| {
            (0..N_FFT / HOP).rev().fold(0.0, |s, j| {
                s + model.hann[j * HOP + r] * model.hann[j * HOP + r]
            })
        });
        let mut s = Self {
            sep: Separator::new(model),
            input: Vec::with_capacity(HISTORY + MAX_FRAMES * HOP),
            frames: vec![0.0; MAX_FRAMES * N_FFT],
            ola: vec![0.0; N_FFT],
            env,
            queue: [0.0; QUEUE],
            head: 0,
            len: 0,
        };
        s.reset();
        s
    }

    /// Starts a new stream: silent history, empty overlap-add, fresh LSTM state.
    pub fn reset(&mut self) {
        self.sep.reset();
        self.input.clear();
        self.input.resize(HISTORY, 0.0);
        self.ola.fill(0.0);
        self.queue.fill(0.0);
        self.head = 0;
        self.len = HOP - 1;
    }

    /// `y[i]` is the separated input from [`DELAY`] samples before `x[i]`, or that
    /// input itself without a voice. `x` and `y` have the same length.
    pub fn process(&mut self, model: &Model, voice: Option<&Voice>, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), y.len());
        let mut done = 0;
        while done < x.len() {
            // At most a batch of hops at a time, so the queue never overflows.
            let room = HISTORY + MAX_FRAMES * HOP - self.input.len();
            let take = room.min(x.len() - done);
            self.input.extend_from_slice(&x[done..done + take]);
            let k = (self.input.len() - HISTORY) / HOP;
            if k > 0 {
                self.run(model, voice, k);
            }
            for o in &mut y[done..done + take] {
                *o = self.queue[self.head];
                self.head = (self.head + 1) % QUEUE;
                self.len -= 1;
            }
            done += take;
        }
    }

    /// Runs the `k` complete hops in `input` and queues their output.
    fn run(&mut self, model: &Model, voice: Option<&Voice>, k: usize) {
        let wav = &self.input[..HISTORY + k * HOP];
        let frames = &mut self.frames[..k * N_FFT];
        if let Some(voice) = voice {
            self.sep.frames(model, voice, wav, frames);
        }
        for t in 0..k {
            let mut hop = [0.0; HOP];
            if voice.is_some() {
                for (o, &f) in self.ola.iter_mut().zip(&frames[t * N_FFT..(t + 1) * N_FFT]) {
                    *o += f;
                }
                for r in 0..HOP {
                    hop[r] = self.ola[r] / self.env[r] * GAIN;
                }
                self.ola.copy_within(HOP.., 0);
                self.ola[N_FFT - HOP..].fill(0.0);
            } else {
                // The oldest hop of the frame's window, where the overlap-add
                // completes its output.
                hop.copy_from_slice(&wav[t * HOP..(t + 1) * HOP]);
            }
            for v in hop {
                self.queue[(self.head + self.len) % QUEUE] = v;
                self.len += 1;
            }
        }
        self.input.drain(..k * HOP);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{synthetic_model, synthetic_speech};

    // Any block partition gives the samples `isolate`'s arithmetic gives for the
    // input behind a window of silence, `DELAY` samples late.
    #[test]
    fn matches_whole_signal_overlap_add() {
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
            let mut y = vec![0.0; x.len()];
            for (xs, ys) in x.chunks(block).zip(y.chunks_mut(block)) {
                stream.process(&model, Some(&voice), xs, ys);
            }
            assert_eq!(&y[DELAY..], &want[..], "block {block}");
        }
    }

    #[test]
    fn passes_input_through_without_voice() {
        let model = synthetic_model();
        let x = synthetic_speech(3000);
        let mut stream = Stream::new(&model);
        let mut y = vec![1.0; x.len()];
        for (xs, ys) in x.chunks(300).zip(y.chunks_mut(300)) {
            stream.process(&model, None, xs, ys);
        }
        assert!(y[..DELAY].iter().all(|&v| v == 0.0));
        assert_eq!(&y[DELAY..], &x[..x.len() - DELAY]);
    }
}
