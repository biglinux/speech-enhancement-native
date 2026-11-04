//! The separator, up to [`MAX_FRAMES`] 512-sample frames at a time: STFT,
//! time-frequency map of the mixture against the voice sample, per-band features
//! and cross-attention to the speaker, six blocks of a time LSTM per band and a
//! BiLSTM across the bands, the per-band mask estimator and the windowed inverse
//! STFT. Only the time LSTMs carry state from frame to frame, so every product
//! but their recurrent one takes all bands of all frames as one batch.

use crate::enroll::{SAMPLE_FRAMES, SPK_FRAMES, Voice};
use crate::linear::{Linear, Work};
use crate::math::{layer_norm, mean_var, sigmoid, softmax, tanh_all};
use crate::tensors::Tensors;
use crate::{BAND_WIDTHS, BANDS, BLOCKS, FEAT, HEADS, HIDDEN, HOP, Model, N_FFT, N_FREQ};
use realfft::num_complex::Complex;
use std::arch::x86_64::*;

/// Frames per call of [`Separator::frames`].
pub const MAX_FRAMES: usize = 6;
const VECTORS: usize = MAX_FRAMES * BANDS;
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
    let w = t.get(&format!("{name}.weight"), shape)?;
    let b = t.get(&format!("{name}.bias"), &shape[..1])?;
    Ok(Linear::new(&w, b, shape[0], shape[1]))
}

impl Lstm {
    /// `uint8` picks [`Linear::new_u8`] for both matrices.
    fn load(t: &Tensors, rnn: &str, suffix: &str, uint8: bool) -> Result<Self, String> {
        let linear = if uint8 { Linear::new_u8 } else { Linear::new };
        let b_ih = t.get(&format!("{rnn}.bias_ih_l0{suffix}"), &[GATES])?;
        let b_hh = t.get(&format!("{rnn}.bias_hh_l0{suffix}"), &[GATES])?;
        let ih = t.get(&format!("{rnn}.weight_ih_l0{suffix}"), &[GATES, FEAT])?;
        let hh = t.get(&format!("{rnn}.weight_hh_l0{suffix}"), &[GATES, HIDDEN])?;
        Ok(Self {
            ih: linear(
                &ih,
                b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect(),
                GATES,
                FEAT,
            ),
            hh: linear(&hh, Vec::new(), GATES, HIDDEN),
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
            fuse: Linear::new(&fuse_w, fuse_b, FEAT, FEAT),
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

/// The state and buffers of one stream through the separator. It borrows no
/// model or voice, so the voice can arrive after the stream starts.
pub struct Separator {
    /// Time-LSTM state, `[block][band][hidden]`.
    h: Vec<f32>,
    c: Vec<f32>,
    work: Work,
    signal: Vec<f32>,
    /// Mixture, then masked, spectrum of each frame, `[frame][frequency]`.
    spec: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    ifft_scratch: Vec<Complex<f32>>,
    /// `[frame][frequency]`.
    re: Vec<f32>,
    im: Vec<f32>,
    tf: Vec<f32>,
    mag: Vec<f32>,
    scores: Vec<f32>,
    band_in: Vec<f32>,
    /// Band features, `[frame][band][128]`; each buffer below is indexed by the
    /// same vector, `frame · BANDS + band`.
    x: Vec<f32>,
    normed: Vec<f32>,
    query: Vec<f32>,
    attended: Vec<f32>,
    proj: Vec<f32>,
    gates: Vec<f32>,
    /// Both directions of the band BiLSTM.
    both: Vec<f32>,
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

impl Separator {
    pub fn new(model: &Model) -> Self {
        let state = BLOCKS * BANDS * HIDDEN;
        Self {
            h: vec![0.0; state],
            c: vec![0.0; state],
            work: Work::new(VECTORS),
            signal: vec![0.0; N_FFT],
            spec: vec![Complex::default(); MAX_FRAMES * N_FREQ],
            fft_scratch: model.fft.forward.make_scratch_vec(),
            ifft_scratch: model.fft.inverse.make_scratch_vec(),
            re: vec![0.0; MAX_FRAMES * N_FREQ],
            im: vec![0.0; MAX_FRAMES * N_FREQ],
            tf: vec![0.0; MAX_FRAMES * N_FREQ],
            mag: vec![0.0; N_FREQ],
            scores: vec![0.0; SAMPLE_FRAMES.max(SPK_FRAMES)],
            band_in: vec![0.0; 3 * MAX_BAND],
            x: vec![0.0; VECTORS * FEAT],
            normed: vec![0.0; VECTORS * FEAT],
            query: vec![0.0; VECTORS * FEAT],
            attended: vec![0.0; VECTORS * FEAT],
            proj: vec![0.0; VECTORS * FEAT],
            gates: vec![0.0; VECTORS * GATES],
            both: vec![0.0; VECTORS * 2 * HIDDEN],
            recurrent: vec![0.0; BANDS.max(MAX_FRAMES) * GATES],
            hb: vec![0.0; MAX_FRAMES * HIDDEN],
            cb: vec![0.0; MAX_FRAMES * HIDDEN],
            hidden: vec![0.0; MAX_FRAMES * MASK_HIDDEN],
            hidden2: vec![0.0; MAX_FRAMES * MASK_HIDDEN],
            mask: vec![0.0; MAX_FRAMES * 4 * MAX_BAND],
        }
    }

    /// Forgets the stream: the time LSTMs start again from zero.
    pub fn reset(&mut self) {
        self.h.fill(0.0);
        self.c.fill(0.0);
    }

    /// Separates `out.len() / 512` consecutive frames, at most [`MAX_FRAMES`], for
    /// `voice`: `wav` holds them at a hop of 128 samples, and `out` receives each
    /// Hann-windowed output frame to overlap-add.
    pub fn frames(&mut self, model: &Model, voice: &Voice, wav: &[f32], out: &mut [f32]) {
        let k = out.len() / N_FFT;
        assert!(
            (1..=MAX_FRAMES).contains(&k)
                && out.len() == k * N_FFT
                && wav.len() == (k - 1) * HOP + N_FFT
        );
        // SAFETY: a `Model` exists, and `Model::load` refuses CPUs without AVX2
        // and FMA.
        unsafe { self.run(model, voice, k, wav, out) }
    }

    #[target_feature(enable = "avx2,fma")]
    fn run(&mut self, model: &Model, voice: &Voice, k: usize, wav: &[f32], out: &mut [f32]) {
        let _denormals = ops::DenormalGuard::new();
        let w = &model.sep;
        let fft = &model.fft;
        let n = k * BANDS;

        for t in 0..k {
            let wav = &wav[t * HOP..t * HOP + N_FFT];
            for i in 0..N_FFT {
                self.signal[i] = wav[i] * model.hann[i];
            }
            let spec = &mut self.spec[t * N_FREQ..(t + 1) * N_FREQ];
            fft.forward
                .process_with_scratch(&mut self.signal, spec, &mut self.fft_scratch)
                .expect("FFT sizes match");
            for f in 0..N_FREQ {
                let c = spec[f];
                (self.re[t * N_FREQ + f], self.im[t * N_FREQ + f]) = (c.re, c.im);
                self.mag[f] = (c.re * c.re + c.im * c.im).sqrt();
            }
            self.tf_map(voice, t);
        }

        // Band features, then cross-attention to the speaker per band.
        for (i, band) in w.bands.iter().enumerate() {
            let (s, bw) = (band.start, band.width);
            for t in 0..k {
                let at = t * N_FREQ + s;
                let v = &mut self.band_in[..3 * bw];
                v[..bw].copy_from_slice(&self.re[at..at + bw]);
                v[bw..2 * bw].copy_from_slice(&self.im[at..at + bw]);
                v[2 * bw..].copy_from_slice(&self.tf[at..at + bw]);
                layer_norm(
                    v,
                    &band.norm_g,
                    &band.norm_b,
                    f32::EPSILON,
                    &mut self.normed[t * 3 * bw..(t + 1) * 3 * bw],
                );
            }
            band.input.apply(
                &self.normed,
                3 * bw,
                &mut self.x[i * FEAT..],
                BANDS * FEAT,
                k,
                &mut self.work,
            );
        }
        w.query
            .apply(&self.x, FEAT, &mut self.query, FEAT, n, &mut self.work);
        // Frames inside bands, so each band's keys and values stay in cache.
        for v in (0..BANDS).flat_map(|i| (0..k).map(move |t| t * BANDS + i)) {
            for h in 0..HEADS {
                let head = (v % BANDS) * HEADS + h;
                let at = v * FEAT + h * DH..v * FEAT + (h + 1) * DH;
                attend(
                    &self.query[at.clone()],
                    voice,
                    head,
                    &mut self.scores,
                    &mut self.attended[at],
                );
            }
        }
        w.fuse.apply(
            &self.attended,
            FEAT,
            &mut self.proj,
            FEAT,
            n,
            &mut self.work,
        );
        for (x, p) in self.x[..n * FEAT].iter_mut().zip(&self.proj) {
            *x *= p;
        }

        for (j, blk) in w.blocks.iter().enumerate() {
            for v in 0..n {
                let at = v * FEAT..(v + 1) * FEAT;
                layer_norm(
                    &self.x[at.clone()],
                    &blk.time_g,
                    &blk.time_b,
                    1e-5,
                    &mut self.normed[at],
                );
            }
            blk.time.ih.apply(
                &self.normed,
                FEAT,
                &mut self.gates,
                GATES,
                n,
                &mut self.work,
            );
            let st = j * BANDS * HIDDEN..(j + 1) * BANDS * HIDDEN;
            for t in 0..k {
                blk.time.hh.apply(
                    &self.h[st.clone()],
                    HIDDEN,
                    &mut self.recurrent,
                    GATES,
                    BANDS,
                    &mut self.work,
                );
                for i in 0..BANDS {
                    let v = t * BANDS + i;
                    let at = st.start + i * HIDDEN..st.start + (i + 1) * HIDDEN;
                    cell(
                        &self.gates[v * GATES..],
                        &self.recurrent[i * GATES..],
                        &mut self.h[at.clone()],
                        &mut self.c[at],
                    );
                }
                blk.time_proj.apply(
                    &self.h[st.clone()],
                    HIDDEN,
                    &mut self.proj,
                    FEAT,
                    BANDS,
                    &mut self.work,
                );
                let x = &mut self.x[t * BANDS * FEAT..(t + 1) * BANDS * FEAT];
                ops::vadd(x, &self.proj[..BANDS * FEAT]);
            }

            // Group norm over each whole frame, then a BiLSTM across the bands.
            for t in 0..k {
                let at = t * BANDS * FEAT..(t + 1) * BANDS * FEAT;
                let (mean, var) = mean_var(&self.x[at.clone()]);
                let d = (var + 1e-5).sqrt();
                for (e, (o, &v)) in self.normed[at.clone()]
                    .iter_mut()
                    .zip(&self.x[at])
                    .enumerate()
                {
                    *o = (v - mean) / d * blk.band_g[e % FEAT] + blk.band_b[e % FEAT];
                }
            }
            for (dir, lstm) in [&blk.forward, &blk.backward].into_iter().enumerate() {
                lstm.ih.apply(
                    &self.normed,
                    FEAT,
                    &mut self.gates,
                    GATES,
                    n,
                    &mut self.work,
                );
                self.hb.fill(0.0);
                self.cb.fill(0.0);
                for step in 0..BANDS {
                    let i = if dir == 0 { step } else { BANDS - 1 - step };
                    lstm.hh.apply(
                        &self.hb,
                        HIDDEN,
                        &mut self.recurrent,
                        GATES,
                        k,
                        &mut self.work,
                    );
                    for t in 0..k {
                        let v = t * BANDS + i;
                        let at = t * HIDDEN..(t + 1) * HIDDEN;
                        cell(
                            &self.gates[v * GATES..],
                            &self.recurrent[t * GATES..],
                            &mut self.hb[at.clone()],
                            &mut self.cb[at.clone()],
                        );
                        let o = v * 2 * HIDDEN + dir * HIDDEN;
                        self.both[o..o + HIDDEN].copy_from_slice(&self.hb[at]);
                    }
                }
            }
            blk.band_proj.apply(
                &self.both,
                2 * HIDDEN,
                &mut self.proj,
                FEAT,
                n,
                &mut self.work,
            );
            ops::vadd(&mut self.x[..n * FEAT], &self.proj[..n * FEAT]);
        }

        // Complex mask per band: magnitude part times a sigmoid gate, applied to the mixture.
        const MASK: usize = 4 * MAX_BAND;
        for (i, band) in w.bands.iter().enumerate() {
            let (s, bw) = (band.start, band.width);
            for t in 0..k {
                let v = t * BANDS + i;
                layer_norm(
                    &self.x[v * FEAT..(v + 1) * FEAT],
                    &band.mask_g,
                    &band.mask_b,
                    f32::EPSILON,
                    &mut self.normed[t * FEAT..(t + 1) * FEAT],
                );
            }
            band.mask1.apply(
                &self.normed,
                FEAT,
                &mut self.hidden,
                MASK_HIDDEN,
                k,
                &mut self.work,
            );
            tanh_all(&mut self.hidden[..k * MASK_HIDDEN]);
            band.mask2.apply(
                &self.hidden,
                MASK_HIDDEN,
                &mut self.hidden2,
                MASK_HIDDEN,
                k,
                &mut self.work,
            );
            tanh_all(&mut self.hidden2[..k * MASK_HIDDEN]);
            band.mask3.apply(
                &self.hidden2,
                MASK_HIDDEN,
                &mut self.mask,
                MASK,
                k,
                &mut self.work,
            );
            for t in 0..k {
                let m = &self.mask[t * MASK..(t + 1) * MASK];
                for b in 0..bw {
                    let m_re = m[b] * sigmoid(m[2 * bw + b]);
                    let m_im = m[bw + b] * sigmoid(m[3 * bw + b]);
                    let f = t * N_FREQ + s + b;
                    let (sr, si) = (self.re[f], self.im[f]);
                    self.spec[f] = Complex::new(sr * m_re - si * m_im, sr * m_im + si * m_re);
                }
            }
        }

        for t in 0..k {
            let spec = &mut self.spec[t * N_FREQ..(t + 1) * N_FREQ];
            // The inverse real FFT ignores the imaginary parts of DC and Nyquist.
            spec[0].im = 0.0;
            spec[N_FREQ - 1].im = 0.0;
            let out = &mut out[t * N_FFT..(t + 1) * N_FFT];
            fft.inverse
                .process_with_scratch(spec, out, &mut self.ifft_scratch)
                .expect("FFT sizes match");
            for i in 0..N_FFT {
                out[i] = out[i] / N_FFT as f32 * model.hann[i];
            }
        }
    }

    /// The mixture spectrum of frame `t` re-expressed by attention over the voice
    /// sample's frames, scaled to the mixture's projection on it. The loops run
    /// along the contiguous axis and keep the scalar sums' order and bits.
    #[target_feature(enable = "avx2,fma")]
    fn tf_map(&mut self, voice: &Voice, t: usize) {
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
        let tf = &mut self.tf[t * N_FREQ..(t + 1) * N_FREQ];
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
        let dot: f32 = self.mag.iter().zip(tf.iter()).map(|(m, t)| m * t).sum();
        tf.iter_mut().for_each(|v| *v *= dot);
    }
}
