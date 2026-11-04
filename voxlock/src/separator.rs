//! The separator, one 512-sample frame at a time: STFT, time-frequency map of
//! the mixture against the voice sample, per-band features and cross-attention
//! to the speaker, six blocks of a time LSTM per band and a BiLSTM across the
//! bands, the per-band mask estimator and the windowed inverse STFT. Only the
//! time LSTMs carry state from frame to frame.

use crate::enroll::{SAMPLE_FRAMES, SPK_FRAMES, Voice};
use crate::linear::{Linear, Work};
use crate::math::{layer_norm, mean_var, sigmoid, softmax, tanh};
use crate::tensors::Tensors;
use crate::{BAND_WIDTHS, BANDS, BLOCKS, FEAT, HEADS, HIDDEN, Model, N_FFT, N_FREQ};
use realfft::num_complex::Complex;

const DH: usize = FEAT / HEADS;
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
    let w = t.get(&format!("{name}.weight"), shape)?;
    let b = t.get(&format!("{name}.bias"), &shape[..1])?;
    Ok(Linear::new(&w, b, shape[0], shape[1]))
}

impl Lstm {
    fn load(t: &Tensors, rnn: &str, suffix: &str) -> Result<Self, String> {
        let gates = 4 * HIDDEN;
        let b_ih = t.get(&format!("{rnn}.bias_ih_l0{suffix}"), &[gates])?;
        let b_hh = t.get(&format!("{rnn}.bias_hh_l0{suffix}"), &[gates])?;
        let ih = t.get(&format!("{rnn}.weight_ih_l0{suffix}"), &[gates, FEAT])?;
        let hh = t.get(&format!("{rnn}.weight_hh_l0{suffix}"), &[gates, HIDDEN])?;
        Ok(Self {
            ih: Linear::new(
                &ih,
                b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect(),
                gates,
                FEAT,
            ),
            hh: Linear::new(&hh, vec![0.0; gates], gates, HIDDEN),
        })
    }

    /// One step: updates `h` and `c` from input `x`.
    fn step(&self, x: &[f32], h: &mut [f32], c: &mut [f32], s: &mut Scratch) {
        self.ih.apply(x, &mut s.gates, &mut s.work);
        self.hh.apply(h, &mut s.recurrent, &mut s.work);
        for j in 0..HIDDEN {
            let g = |k: usize| s.gates[k * HIDDEN + j] + s.recurrent[k * HIDDEN + j];
            let (i, f, u, o) = (sigmoid(g(0)), sigmoid(g(1)), tanh(g(2)), sigmoid(g(3)));
            c[j] = f * c[j] + i * u;
            h[j] = o * tanh(c[j]);
        }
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
        let query = Linear::new(
            &in_w[..FEAT * FEAT]
                .iter()
                .map(|v| v * inv)
                .collect::<Vec<_>>(),
            in_b[..FEAT].iter().map(|v| v * inv).collect(),
            FEAT,
            FEAT,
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
            fuse: Linear::new(&fuse_w, fuse_b, FEAT, FEAT),
            blocks,
        })
    }
}

/// Buffers of one frame, allocated once.
struct Scratch {
    work: Work,
    gates: Vec<f32>,
    recurrent: Vec<f32>,
}

/// One speaker's stream through the separator.
pub struct Separator<'a> {
    model: &'a Model,
    voice: &'a Voice,
    /// Time-LSTM state, `[block][band][hidden]`.
    h: Vec<f32>,
    c: Vec<f32>,
    s: Scratch,
    signal: Vec<f32>,
    spec: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    ifft_scratch: Vec<Complex<f32>>,
    re: Vec<f32>,
    im: Vec<f32>,
    mag: Vec<f32>,
    tf: Vec<f32>,
    scores: Vec<f32>,
    /// Band features, `[band][128]`.
    x: Vec<f32>,
    normed: Vec<f32>,
    band_in: Vec<f32>,
    query: Vec<f32>,
    attended: Vec<f32>,
    proj: Vec<f32>,
    forward: Vec<f32>,
    backward: Vec<f32>,
    both: Vec<f32>,
    hb: Vec<f32>,
    cb: Vec<f32>,
    hidden: Vec<f32>,
    hidden2: Vec<f32>,
    mask: Vec<f32>,
}

impl<'a> Separator<'a> {
    pub fn new(model: &'a Model, voice: &'a Voice) -> Self {
        let state = BLOCKS * BANDS * HIDDEN;
        Self {
            model,
            voice,
            h: vec![0.0; state],
            c: vec![0.0; state],
            s: Scratch {
                work: Work::new(),
                gates: vec![0.0; 4 * HIDDEN],
                recurrent: vec![0.0; 4 * HIDDEN],
            },
            signal: vec![0.0; N_FFT],
            spec: model.fft.forward.make_output_vec(),
            fft_scratch: model.fft.forward.make_scratch_vec(),
            ifft_scratch: model.fft.inverse.make_scratch_vec(),
            re: vec![0.0; N_FREQ],
            im: vec![0.0; N_FREQ],
            mag: vec![0.0; N_FREQ],
            tf: vec![0.0; N_FREQ],
            scores: vec![0.0; SAMPLE_FRAMES.max(SPK_FRAMES)],
            x: vec![0.0; BANDS * FEAT],
            normed: vec![0.0; BANDS * FEAT],
            band_in: vec![0.0; 3 * MAX_BAND],
            query: vec![0.0; FEAT],
            attended: vec![0.0; FEAT],
            proj: vec![0.0; FEAT],
            forward: vec![0.0; BANDS * HIDDEN],
            backward: vec![0.0; BANDS * HIDDEN],
            both: vec![0.0; 2 * HIDDEN],
            hb: vec![0.0; HIDDEN],
            cb: vec![0.0; HIDDEN],
            hidden: vec![0.0; MASK_HIDDEN],
            hidden2: vec![0.0; MASK_HIDDEN],
            mask: vec![0.0; 4 * MAX_BAND],
        }
    }

    /// Separates one frame: `wav` is 512 samples of the padded call, `out` the
    /// Hann-windowed output frame to overlap-add.
    pub fn frame(&mut self, wav: &[f32], out: &mut [f32]) {
        assert!(wav.len() == N_FFT && out.len() == N_FFT);
        let _denormals = ops::DenormalGuard::new();
        let (model, voice) = (self.model, self.voice);
        let w = &model.sep;
        let fft = &model.fft;

        for n in 0..N_FFT {
            self.signal[n] = wav[n] * model.hann[n];
        }
        fft.forward
            .process_with_scratch(&mut self.signal, &mut self.spec, &mut self.fft_scratch)
            .expect("FFT sizes match");
        for f in 0..N_FREQ {
            let c = self.spec[f];
            (self.re[f], self.im[f]) = (c.re, c.im);
            self.mag[f] = (c.re * c.re + c.im * c.im).sqrt();
        }
        self.tf_map();

        // Band features, then cross-attention to the speaker per band.
        for (i, band) in w.bands.iter().enumerate() {
            let (s, bw) = (band.start, band.width);
            let v = &mut self.band_in[..3 * bw];
            v[..bw].copy_from_slice(&self.re[s..s + bw]);
            v[bw..2 * bw].copy_from_slice(&self.im[s..s + bw]);
            v[2 * bw..].copy_from_slice(&self.tf[s..s + bw]);
            layer_norm(
                v,
                &band.norm_g,
                &band.norm_b,
                f32::EPSILON,
                &mut self.normed[..3 * bw],
            );
            let xi = &mut self.x[i * FEAT..(i + 1) * FEAT];
            band.input.apply(&self.normed, xi, &mut self.s.work);
            w.query.apply(xi, &mut self.query, &mut self.s.work);
            for h in 0..HEADS {
                let att = &mut self.scores[..SPK_FRAMES];
                att.fill(0.0);
                for d in 0..DH {
                    let row = (i * HEADS + h) * DH + d;
                    let a = self.query[h * DH + d] * voice.k_scale[row];
                    for (s, &k) in att
                        .iter_mut()
                        .zip(&voice.k[row * SPK_FRAMES..(row + 1) * SPK_FRAMES])
                    {
                        *s += a * f32::from(k);
                    }
                }
                softmax(att);
                let out = &mut self.attended[h * DH..(h + 1) * DH];
                out.fill(0.0);
                for (t, &p) in att.iter().enumerate() {
                    let row = (i * HEADS + h) * SPK_FRAMES + t;
                    let p = p * voice.v_scale[row];
                    for (o, &v) in out.iter_mut().zip(&voice.v[row * DH..(row + 1) * DH]) {
                        *o += p * f32::from(v);
                    }
                }
            }
            w.fuse
                .apply(&self.attended, &mut self.proj, &mut self.s.work);
            for (x, p) in xi.iter_mut().zip(&self.proj) {
                *x *= p;
            }
        }

        for (j, blk) in w.blocks.iter().enumerate() {
            for i in 0..BANDS {
                let xi = &mut self.x[i * FEAT..(i + 1) * FEAT];
                layer_norm(xi, &blk.time_g, &blk.time_b, 1e-5, &mut self.normed[..FEAT]);
                let st = (j * BANDS + i) * HIDDEN..(j * BANDS + i + 1) * HIDDEN;
                blk.time.step(
                    &self.normed[..FEAT],
                    &mut self.h[st.clone()],
                    &mut self.c[st.clone()],
                    &mut self.s,
                );
                blk.time_proj
                    .apply(&self.h[st], &mut self.proj, &mut self.s.work);
                ops::vadd(xi, &self.proj);
            }
            // Group norm over the whole frame, then a BiLSTM across the bands.
            let (mean, var) = mean_var(&self.x);
            let d = (var + 1e-5).sqrt();
            for (k, (n, &v)) in self.normed.iter_mut().zip(&self.x).enumerate() {
                *n = (v - mean) / d * blk.band_g[k % FEAT] + blk.band_b[k % FEAT];
            }
            self.hb.fill(0.0);
            self.cb.fill(0.0);
            for i in 0..BANDS {
                blk.forward.step(
                    &self.normed[i * FEAT..(i + 1) * FEAT],
                    &mut self.hb,
                    &mut self.cb,
                    &mut self.s,
                );
                self.forward[i * HIDDEN..(i + 1) * HIDDEN].copy_from_slice(&self.hb);
            }
            self.hb.fill(0.0);
            self.cb.fill(0.0);
            for i in (0..BANDS).rev() {
                blk.backward.step(
                    &self.normed[i * FEAT..(i + 1) * FEAT],
                    &mut self.hb,
                    &mut self.cb,
                    &mut self.s,
                );
                self.backward[i * HIDDEN..(i + 1) * HIDDEN].copy_from_slice(&self.hb);
            }
            for i in 0..BANDS {
                self.both[..HIDDEN].copy_from_slice(&self.forward[i * HIDDEN..(i + 1) * HIDDEN]);
                self.both[HIDDEN..].copy_from_slice(&self.backward[i * HIDDEN..(i + 1) * HIDDEN]);
                blk.band_proj
                    .apply(&self.both, &mut self.proj, &mut self.s.work);
                ops::vadd(&mut self.x[i * FEAT..(i + 1) * FEAT], &self.proj);
            }
        }

        // Complex mask per band: magnitude part times a sigmoid gate, applied to the mixture.
        for (i, band) in w.bands.iter().enumerate() {
            let (s, bw) = (band.start, band.width);
            layer_norm(
                &self.x[i * FEAT..(i + 1) * FEAT],
                &band.mask_g,
                &band.mask_b,
                f32::EPSILON,
                &mut self.normed[..FEAT],
            );
            band.mask1
                .apply(&self.normed, &mut self.hidden, &mut self.s.work);
            self.hidden.iter_mut().for_each(|v| *v = tanh(*v));
            band.mask2
                .apply(&self.hidden, &mut self.hidden2, &mut self.s.work);
            self.hidden2.iter_mut().for_each(|v| *v = tanh(*v));
            band.mask3
                .apply(&self.hidden2, &mut self.mask, &mut self.s.work);
            for k in 0..bw {
                let m_re = self.mask[k] * sigmoid(self.mask[2 * bw + k]);
                let m_im = self.mask[bw + k] * sigmoid(self.mask[3 * bw + k]);
                let (sr, si) = (self.re[s + k], self.im[s + k]);
                self.spec[s + k] = Complex::new(sr * m_re - si * m_im, sr * m_im + si * m_re);
            }
        }

        // The inverse real FFT ignores the imaginary parts of DC and Nyquist.
        self.spec[0].im = 0.0;
        self.spec[N_FREQ - 1].im = 0.0;
        fft.inverse
            .process_with_scratch(&mut self.spec, out, &mut self.ifft_scratch)
            .expect("FFT sizes match");
        for n in 0..N_FFT {
            out[n] = out[n] / N_FFT as f32 * model.hann[n];
        }
    }

    /// The mixture spectrum re-expressed by attention over the voice sample's
    /// frames, scaled to the mixture's projection on it.
    fn tf_map(&mut self) {
        let voice = self.voice;
        let norm = self
            .mag
            .iter()
            .map(|m| m * m)
            .sum::<f32>()
            .sqrt()
            .max(1e-12);
        let scores = &mut self.scores[..SAMPLE_FRAMES];
        scores.fill(0.0);
        for f in 0..N_FREQ {
            let a = self.mag[f] / norm * voice.spec_scale[f];
            for (s, &e) in scores
                .iter_mut()
                .zip(&voice.spec[f * SAMPLE_FRAMES..(f + 1) * SAMPLE_FRAMES])
            {
                *s += a * f32::from(e);
            }
        }
        softmax(scores);
        for f in 0..N_FREQ {
            let row = &voice.spec[f * SAMPLE_FRAMES..(f + 1) * SAMPLE_FRAMES];
            let sum: f32 = scores
                .iter()
                .zip(row)
                .map(|(&p, &e)| p * f32::from(e))
                .sum();
            self.tf[f] = sum * voice.spec_scale[f];
        }
        let n = self.tf.iter().map(|v| v * v).sum::<f32>().sqrt();
        self.tf.iter_mut().for_each(|v| *v /= n);
        let dot: f32 = self.mag.iter().zip(&self.tf).map(|(m, t)| m * t).sum();
        self.tf.iter_mut().for_each(|v| *v *= dot);
    }
}
