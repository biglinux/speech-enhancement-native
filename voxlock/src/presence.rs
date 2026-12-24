//! Whether the enrolled speaker is talking, from the activations after the
//! separator's second block: by then the network has told their voice from
//! others', and the four blocks left can rest without it. A small GRU over all
//! bands steps every fourth frame, 32 ms, on that frame alone, so it adds no delay.
//! `tools/export_presence.py` writes its weights.

use crate::{BANDS, FEAT, N_FFT};

/// Frames per step.
const STEP: usize = 4;
/// Steps the speaker stays present after the last one that heard them: 320 ms,
/// the pauses inside speech.
const HOLD: usize = 10;
/// Values each band is reduced to.
const REDUCED: usize = 16;
const HIDDEN: usize = 96;
const GATES: usize = 3 * HIDDEN;
/// The GRU's input: every band's values and the level.
const INPUT: usize = BANDS * REDUCED + 1;

/// The lengths of the blob's parts, in order.
const PARTS: [usize; 9] = [
    BANDS * FEAT,
    BANDS * FEAT,
    FEAT * REDUCED,
    BANDS * REDUCED,
    INPUT * GATES,
    HIDDEN * GATES,
    2 * GATES,
    HIDDEN,
    1,
];

#[repr(C, align(4))]
struct Aligned<T: ?Sized>(T);
static BLOB: &Aligned<[u8]> = &Aligned(*include_bytes!("../model/presence.bin"));
const _: () = {
    let (mut floats, mut i) = (0, 0);
    while i < PARTS.len() {
        floats += PARTS[i];
        i += 1;
    }
    assert!(BLOB.0.len() == 4 * floats, "the blob has the wrong size");
};

/// The blob's parts: input mean and inverse deviation, the bands' reduction and
/// its bias per band, the GRU's input and recurrent matrices and biases, and the
/// output's weights and bias, which places the decision at a score of 0.
fn weights() -> [&'static [f32]; PARTS.len()] {
    // SAFETY: any bytes are valid f32s, little-endian as x86-64 is.
    let (head, mut rest, tail) = unsafe { BLOB.0.align_to::<f32>() };
    debug_assert!(head.is_empty() && tail.is_empty());
    PARTS.map(|len| {
        let (part, after) = rest.split_at(len);
        rest = after;
        part
    })
}

/// The decimal logarithm of the mean power of `x`.
pub fn level(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-10).log10()
}

/// Whether the speaker is present in a frame, given how many came before it.
#[cfg(test)]
pub type Script = fn(usize) -> bool;

/// The detector's state over one stream.
pub struct Presence {
    hidden: [f32; HIDDEN],
    /// Frames since the last step.
    since_step: usize,
    /// Steps since one heard the speaker, held at [`HOLD`] and one.
    absent: usize,
    features: [f32; FEAT],
    input: [f32; INPUT],
    from_input: [f32; GATES],
    from_hidden: [f32; GATES],
    /// Decides in the network's place, with the frames it has decided.
    #[cfg(test)]
    pub scripted: Option<(usize, Script)>,
    /// Takes what the network hears at each step, the activations and the level, in
    /// its place, and never tells of the speaker.
    #[cfg(test)]
    pub recorded: Option<Vec<f32>>,
}

impl Presence {
    /// A stream about to begin, the speaker absent.
    pub fn new() -> Self {
        Self {
            hidden: [0.0; HIDDEN],
            since_step: 0,
            absent: HOLD + 1,
            features: [0.0; FEAT],
            input: [0.0; INPUT],
            from_input: [0.0; GATES],
            from_hidden: [0.0; GATES],
            #[cfg(test)]
            scripted: None,
            #[cfg(test)]
            recorded: None,
        }
    }

    /// Forgets the stream.
    pub fn reset(&mut self) {
        *self = Self {
            #[cfg(test)]
            scripted: self.scripted.map(|(_, present)| (0, present)),
            #[cfg(test)]
            recorded: self.recorded.take(),
            ..Self::new()
        };
    }

    /// Whether the speaker is present in the stream's next frame, of samples `wav`
    /// and activations `band(i)` of each band, for a voice sample of `voice_level`.
    pub fn frame<'a>(
        &mut self,
        band: impl Fn(usize) -> &'a [f32],
        wav: &[f32],
        voice_level: f32,
    ) -> bool {
        debug_assert_eq!(wav.len(), N_FFT);
        #[cfg(test)]
        if let Some((frame, present)) = &mut self.scripted {
            *frame += 1;
            return present(*frame - 1);
        }
        #[cfg(test)]
        if let Some(recorded) = &mut self.recorded {
            if self.since_step == 0 {
                (0..BANDS).for_each(|i| recorded.extend_from_slice(band(i)));
                recorded.push(level(wav) - voice_level);
            }
            self.since_step = (self.since_step + 1) % STEP;
            return false;
        }
        if self.since_step == 0 {
            // Activations that are not finite count as speech: the caller sees
            // them in the output and starts the stream over.
            let heard = self
                .score(band, level(wav) - voice_level)
                .is_none_or(|score| score > 0.0);
            self.absent = if heard {
                0
            } else {
                (self.absent + 1).min(HOLD + 1)
            };
        }
        self.since_step = (self.since_step + 1) % STEP;
        self.absent <= HOLD
    }

    /// One step of the network, or `None` for activations that are not finite.
    fn score<'a>(&mut self, band: impl Fn(usize) -> &'a [f32], level: f32) -> Option<f32> {
        let [
            mean,
            scale,
            reduce,
            reduce_bias,
            input,
            recurrent,
            bias,
            out,
            out_bias,
        ] = weights();
        for i in 0..BANDS {
            let at = i * FEAT..(i + 1) * FEAT;
            let (x, mean, scale) = (band(i), &mean[at.clone()], &scale[at]);
            if !x.iter().all(|v| v.is_finite()) {
                return None;
            }
            for ((f, &v), (m, s)) in self.features.iter_mut().zip(x).zip(mean.iter().zip(scale)) {
                *f = ((v - m) * s).clamp(-8.0, 8.0);
            }
            let y = &mut self.input[i * REDUCED..(i + 1) * REDUCED];
            ops::matvec_t(y, reduce, &self.features, FEAT, REDUCED);
            for (y, b) in y.iter_mut().zip(&reduce_bias[i * REDUCED..]) {
                *y = (*y + b).max(0.0);
            }
        }
        self.input[INPUT - 1] = level.clamp(-4.0, 2.0);
        ops::matvec_t(&mut self.from_input, input, &self.input, INPUT, GATES);
        ops::matvec_t(
            &mut self.from_hidden,
            recurrent,
            &self.hidden,
            HIDDEN,
            GATES,
        );
        ops::gru_update(&mut self.hidden, &self.from_input, &self.from_hidden, bias);
        let score: f32 = self.hidden.iter().zip(out).map(|(h, w)| h * w).sum();
        Some(score + out_bias[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scores PyTorch's GRU and linear layers give for the same weights and
    /// input, less the threshold. The levels pass both ends of the range it takes.
    #[test]
    fn scores_match_pytorch() {
        let want = [
            0.9370, 0.8912, 3.1202, 2.7844, 3.3570, 1.7234, 2.7570, 2.9123, 3.8768, 5.3149, 3.4005,
            2.7221,
        ];
        let mut presence = Presence::new();
        for (t, want) in want.into_iter().enumerate() {
            let x: Vec<f32> = (0..BANDS * FEAT)
                .map(|i| ((i * 37 + t * 101) % 97) as f32 / 8.0 - 6.0)
                .collect();
            let band = |i: usize| &x[i * FEAT..(i + 1) * FEAT];
            let got = presence.score(band, (t % 5) as f32 * 2.5 - 6.0).unwrap();
            assert!((got - want).abs() < 2e-3, "step {t}: {got} vs {want}");
        }
    }

    /// Silence leaves the speaker absent. A NaN counts as speech, so that it reaches
    /// the output, and holds the frames of its step and of the hold after it.
    #[test]
    fn speaker_stays_for_the_hold() {
        let mean = weights()[0];
        let quiet = |i: usize| &mean[i * FEAT..(i + 1) * FEAT];
        let broken = [f32::NAN; FEAT];
        let wav = [0.0; N_FFT];
        let mut presence = Presence::new();
        for t in 0..20 {
            assert!(!presence.frame(quiet, &wav, 0.0), "frame {t}");
        }
        let held = (0..100)
            .map(|t| {
                if t == 0 {
                    presence.frame(|_| &broken, &wav, 0.0)
                } else {
                    presence.frame(quiet, &wav, 0.0)
                }
            })
            .take_while(|&present| present)
            .count();
        assert_eq!(held, STEP * (HOLD + 1));
    }
}
