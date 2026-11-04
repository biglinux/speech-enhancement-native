//! The voice sample's side of the network, computed once per speaker in f32:
//! its normalized spectrum for the time-frequency map, and each band's attention
//! keys and values from the ECAPA-TDNN frame features (layers 1 to 4, the
//! output of the last SE-Res2Block).

use crate::tensors::Tensors;
use crate::{BANDS, FEAT, Fft, HEADS, HOP, N_FFT, N_FREQ, VOICE_LEN, reflect_pad};

/// STFT frames of the padded 3 s sample.
pub const SAMPLE_FRAMES: usize = 1 + VOICE_LEN / HOP;
/// ECAPA frames: 25 ms windows every 10 ms.
pub const SPK_FRAMES: usize = 1 + (VOICE_LEN - FBANK_WIN) / FBANK_HOP;
const DH: usize = FEAT / HEADS;
const FBANK_WIN: usize = 400;
const FBANK_HOP: usize = 160;
const MELS: usize = 80;
const CHANNELS: usize = 512;
const SCALE: usize = 8;
const WIDTH: usize = CHANNELS / SCALE;
const BN_EPS: f32 = 1e-5;

/// The enrolled speaker. Every vector is int16 with one scale, as the separator
/// reads it.
pub struct Voice {
    /// `[frequency][frame]` normalized sample spectrum, one scale per frequency,
    /// and the same values `[frame][frequency]`.
    pub(crate) spec: Vec<i16>,
    pub(crate) spec_t: Vec<i16>,
    pub(crate) spec_scale: Vec<f32>,
    /// `[band][head][d][frame]` keys, one scale per `d`.
    pub(crate) k: Vec<i16>,
    pub(crate) k_scale: Vec<f32>,
    /// `[band][head][frame][d]` values, one scale per frame.
    pub(crate) v: Vec<i16>,
    pub(crate) v_scale: Vec<f32>,
}

/// 1-D convolution over time-major `[t][channel]` activations, zero padded to
/// keep the length. Weights are `[tap][in][out]` for `ops::matvec_t`.
struct Conv {
    w: Vec<f32>,
    b: Vec<f32>,
    cin: usize,
    cout: usize,
    taps: usize,
    dilation: usize,
}

/// Inference batch norm as `x·scale + shift`.
struct Norm {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

/// Conv, ReLU, then batch norm.
struct ConvReluBn {
    conv: Conv,
    bn: Norm,
}

struct SeRes2Block {
    pre: ConvReluBn,
    res: Vec<ConvReluBn>,
    post: ConvReluBn,
    se1: Conv,
    se2: Conv,
}

pub(crate) struct Weights {
    mel: Vec<f32>,
    hamming: Vec<f32>,
    layer1: ConvReluBn,
    blocks: Vec<SeRes2Block>,
    /// Per band `[512][128]`, then the shared key and value projection `[128][256]`.
    band: Vec<f32>,
    band_b: Vec<f32>,
    kv: Vec<f32>,
    kv_b: Vec<f32>,
}

impl Conv {
    fn load(
        t: &Tensors,
        name: &str,
        cin: usize,
        cout: usize,
        taps: usize,
        dilation: usize,
    ) -> Result<Self, String> {
        let raw = t.get(&format!("{name}.weight"), &[cout, cin, taps])?;
        Ok(Self::new(
            &raw,
            t.get(&format!("{name}.bias"), &[cout])?,
            cin,
            cout,
            taps,
            dilation,
        ))
    }

    /// `raw` is PyTorch's `[out][in][tap]`.
    fn new(
        raw: &[f32],
        b: Vec<f32>,
        cin: usize,
        cout: usize,
        taps: usize,
        dilation: usize,
    ) -> Self {
        let mut w = vec![0.0; taps * cin * cout];
        for o in 0..cout {
            for i in 0..cin {
                for k in 0..taps {
                    w[(k * cin + i) * cout + o] = raw[(o * cin + i) * taps + k];
                }
            }
        }
        Self {
            w,
            b,
            cin,
            cout,
            taps,
            dilation,
        }
    }

    fn apply(&self, x: &[f32], frames: usize, y: &mut [f32], tmp: &mut [f32]) {
        let half = self.taps / 2 * self.dilation;
        for t in 0..frames {
            let out = &mut y[t * self.cout..(t + 1) * self.cout];
            out.copy_from_slice(&self.b);
            for k in 0..self.taps {
                let Some(src) = (t + k * self.dilation)
                    .checked_sub(half)
                    .filter(|&s| s < frames)
                else {
                    continue;
                };
                let w = &self.w[k * self.cin * self.cout..(k + 1) * self.cin * self.cout];
                ops::matvec_t(
                    tmp,
                    w,
                    &x[src * self.cin..(src + 1) * self.cin],
                    self.cin,
                    self.cout,
                );
                ops::vadd(out, &tmp[..self.cout]);
            }
        }
    }
}

impl Norm {
    fn load(t: &Tensors, name: &str, n: usize) -> Result<Self, String> {
        let g = t.get(&format!("{name}.weight"), &[n])?;
        let b = t.get(&format!("{name}.bias"), &[n])?;
        let mean = t.get(&format!("{name}.running_mean"), &[n])?;
        let var = t.get(&format!("{name}.running_var"), &[n])?;
        let scale: Vec<f32> = (0..n).map(|i| g[i] / (var[i] + BN_EPS).sqrt()).collect();
        let shift = (0..n).map(|i| b[i] - mean[i] * scale[i]).collect();
        Ok(Self { scale, shift })
    }
}

impl ConvReluBn {
    fn load(
        t: &Tensors,
        conv: &str,
        bn: &str,
        cin: usize,
        cout: usize,
        taps: usize,
        dilation: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            conv: Conv::load(t, conv, cin, cout, taps, dilation)?,
            bn: Norm::load(t, bn, cout)?,
        })
    }

    fn apply(&self, x: &[f32], frames: usize, y: &mut [f32], tmp: &mut [f32]) {
        self.conv.apply(x, frames, y, tmp);
        let c = self.conv.cout;
        for (i, v) in y[..frames * c].iter_mut().enumerate() {
            *v = v.max(0.0) * self.bn.scale[i % c] + self.bn.shift[i % c];
        }
    }
}

impl SeRes2Block {
    fn load(t: &Tensors, layer: usize, dilation: usize) -> Result<Self, String> {
        let p = format!("spk_ft.context.encoder.spk_model.layer{layer}.se_res2block");
        let res = (0..SCALE - 1)
            .map(|i| {
                ConvReluBn::load(
                    t,
                    &format!("{p}.1.convs.{i}"),
                    &format!("{p}.1.bns.{i}"),
                    WIDTH,
                    WIDTH,
                    3,
                    dilation,
                )
            })
            .collect::<Result<_, _>>()?;
        let linear = |n: &str, cin, cout| {
            let w = t.get(&format!("{p}.3.{n}.weight"), &[cout, cin])?;
            Ok::<_, String>(Conv::new(
                &w,
                t.get(&format!("{p}.3.{n}.bias"), &[cout])?,
                cin,
                cout,
                1,
                1,
            ))
        };
        Ok(Self {
            pre: ConvReluBn::load(
                t,
                &format!("{p}.0.conv"),
                &format!("{p}.0.bn"),
                CHANNELS,
                CHANNELS,
                1,
                1,
            )?,
            res,
            post: ConvReluBn::load(
                t,
                &format!("{p}.2.conv"),
                &format!("{p}.2.bn"),
                CHANNELS,
                CHANNELS,
                1,
                1,
            )?,
            se1: linear("linear1", CHANNELS, 128)?,
            se2: linear("linear2", 128, CHANNELS)?,
        })
    }

    /// `x += SE(post(Res2(pre(x))))` over `[t][512]`.
    fn apply(&self, x: &mut [f32], frames: usize, a: &mut [f32], b: &mut [f32], tmp: &mut [f32]) {
        let n = frames * CHANNELS;
        self.pre.apply(x, frames, a, tmp);
        // Res2Net: group i is conv(group i + output i-1); the last group passes through.
        let mut sp = vec![0.0; frames * WIDTH];
        let mut out = vec![0.0; frames * WIDTH];
        for g in 0..SCALE {
            for t in 0..frames {
                let src = &a[t * CHANNELS + g * WIDTH..t * CHANNELS + (g + 1) * WIDTH];
                let s = &mut sp[t * WIDTH..(t + 1) * WIDTH];
                if g == 0 {
                    s.copy_from_slice(src);
                } else if g < SCALE - 1 {
                    ops::vadd(s, src);
                }
            }
            if g == SCALE - 1 {
                for t in 0..frames {
                    b[t * CHANNELS + g * WIDTH..t * CHANNELS + (g + 1) * WIDTH].copy_from_slice(
                        &a[t * CHANNELS + g * WIDTH..t * CHANNELS + (g + 1) * WIDTH],
                    );
                }
                break;
            }
            self.res[g].apply(&sp, frames, &mut out, tmp);
            sp.copy_from_slice(&out);
            for t in 0..frames {
                b[t * CHANNELS + g * WIDTH..t * CHANNELS + (g + 1) * WIDTH]
                    .copy_from_slice(&out[t * WIDTH..(t + 1) * WIDTH]);
            }
        }
        self.post.apply(&b[..n], frames, a, tmp);
        let mut mean = vec![0.0; CHANNELS];
        for t in 0..frames {
            ops::vadd(&mut mean, &a[t * CHANNELS..(t + 1) * CHANNELS]);
        }
        mean.iter_mut().for_each(|m| *m /= frames as f32);
        let mut hidden = vec![0.0; 128];
        self.se1.apply(&mean, 1, &mut hidden, tmp);
        hidden.iter_mut().for_each(|h| *h = h.max(0.0));
        let mut gate = vec![0.0; CHANNELS];
        self.se2.apply(&hidden, 1, &mut gate, tmp);
        gate.iter_mut().for_each(|g| *g = 1.0 / (1.0 + (-*g).exp()));
        for (i, v) in x[..n].iter_mut().enumerate() {
            *v += a[i] * gate[i % CHANNELS];
        }
    }
}

/// Kaldi's triangular mel filters (`torchaudio.compliance.kaldi.get_mel_banks`,
/// 20 Hz to Nyquist, no VTLN warp) as `[mel][257]`, the Nyquist bin zero.
fn mel_banks() -> Vec<f32> {
    let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
    let (low, high) = (mel(20.0), mel(8000.0));
    let delta = (high - low) / (MELS + 1) as f64;
    let mut banks = vec![0.0; MELS * N_FREQ];
    for b in 0..MELS {
        let left = low + b as f64 * delta;
        let (center, right) = (left + delta, left + 2.0 * delta);
        for k in 0..N_FFT / 2 {
            let m = mel(16000.0 / N_FFT as f64 * k as f64);
            let w = ((m - left) / (center - left)).min((right - m) / (right - center));
            banks[b * N_FREQ + k] = w.max(0.0) as f32;
        }
    }
    banks
}

impl Weights {
    pub fn load(t: &Tensors) -> Result<Self, String> {
        let p = "spk_ft.context.encoder.spk_model";
        let ctx = "spk_ft.context.attenFuse";
        let mut band = vec![0.0; BANDS * CHANNELS * FEAT];
        let mut band_b = Vec::with_capacity(BANDS * FEAT);
        for i in 0..BANDS {
            let w = t.get(&format!("{ctx}.Linear.{i}.weight"), &[FEAT, CHANNELS])?;
            for o in 0..FEAT {
                for c in 0..CHANNELS {
                    band[(i * CHANNELS + c) * FEAT + o] = w[o * CHANNELS + c];
                }
            }
            band_b.extend(t.get(&format!("{ctx}.Linear.{i}.bias"), &[FEAT])?);
        }
        let in_w = t.get(
            &format!("{ctx}.multihead_attn.in_proj_weight"),
            &[3 * FEAT, FEAT],
        )?;
        let in_b = t.get(&format!("{ctx}.multihead_attn.in_proj_bias"), &[3 * FEAT])?;
        let mut kv = vec![0.0; FEAT * 2 * FEAT];
        for o in 0..2 * FEAT {
            for i in 0..FEAT {
                kv[i * 2 * FEAT + o] = in_w[(FEAT + o) * FEAT + i];
            }
        }
        let hamming = (0..FBANK_WIN)
            .map(|n| {
                (0.54
                    - 0.46 * (2.0 * std::f64::consts::PI * n as f64 / (FBANK_WIN - 1) as f64).cos())
                    as f32
            })
            .collect();
        Ok(Self {
            mel: mel_banks(),
            hamming,
            layer1: ConvReluBn::load(
                t,
                &format!("{p}.layer1.conv"),
                &format!("{p}.layer1.bn"),
                MELS,
                CHANNELS,
                5,
                1,
            )?,
            blocks: (2..=4)
                .map(|l| SeRes2Block::load(t, l, l))
                .collect::<Result<_, _>>()?,
            band,
            band_b,
            kv,
            kv_b: in_b[FEAT..].to_vec(),
        })
    }
}

/// Log mel filterbank with per-utterance mean removal, as the model computes it
/// (`torchaudio.compliance.kaldi.fbank` on samples scaled to 16 bits, no dither).
fn fbank(w: &Weights, fft: &Fft, sample: &[f32]) -> Vec<f32> {
    let mut feats = vec![0.0; SPK_FRAMES * MELS];
    let mut frame = vec![0.0; N_FFT];
    let mut spec = fft.forward.make_output_vec();
    let mut scratch = fft.forward.make_scratch_vec();
    let mut power = vec![0.0; N_FREQ];
    for t in 0..SPK_FRAMES {
        let src = &sample[t * FBANK_HOP..t * FBANK_HOP + FBANK_WIN];
        let mean = src.iter().map(|&v| v * 32768.0).sum::<f32>() / FBANK_WIN as f32;
        frame.fill(0.0);
        let mut prev = src[0] * 32768.0 - mean;
        for n in 0..FBANK_WIN {
            let v = src[n] * 32768.0 - mean;
            frame[n] = (v - 0.97 * prev) * w.hamming[n];
            prev = v;
        }
        fft.forward
            .process_with_scratch(&mut frame, &mut spec, &mut scratch)
            .expect("FFT sizes match");
        for (p, c) in power.iter_mut().zip(&spec) {
            *p = c.re * c.re + c.im * c.im;
        }
        for m in 0..MELS {
            let e = ops::vdot(&w.mel[m * N_FREQ..(m + 1) * N_FREQ], &power);
            feats[t * MELS + m] = e.max(f32::EPSILON).ln();
        }
    }
    for m in 0..MELS {
        let mean = (0..SPK_FRAMES).map(|t| feats[t * MELS + m]).sum::<f32>() / SPK_FRAMES as f32;
        for t in 0..SPK_FRAMES {
            feats[t * MELS + m] -= mean;
        }
    }
    feats
}

/// Quantizes each `len`-long vector of `x` to int16, returning one scale per vector.
fn quantize_rows(x: &[f32], len: usize) -> (Vec<i16>, Vec<f32>) {
    let mut q = vec![0; x.len()];
    let scales = x
        .chunks_exact(len)
        .zip(q.chunks_exact_mut(len))
        .map(|(row, out)| ops::quantize_i16(row, out))
        .collect();
    (q, scales)
}

impl Voice {
    /// Enrolls exactly [`VOICE_LEN`] samples of the speaker at 16 kHz.
    pub(crate) fn enroll(
        w: &Weights,
        fft: &Fft,
        hann: &[f32],
        sample: &[f32],
    ) -> Result<Self, String> {
        assert_eq!(sample.len(), VOICE_LEN);
        if sample.iter().all(|&v| v == 0.0) {
            return Err("the voice sample is silent".into());
        }
        if !sample.iter().all(|v| v.is_finite()) {
            return Err("the voice sample holds a non-finite value".into());
        }
        let _denormals = ops::DenormalGuard::new();

        // Normalized magnitude spectrum, `[frequency][frame]`.
        let padded = reflect_pad(sample);
        let mut spec = vec![0.0; N_FREQ * SAMPLE_FRAMES];
        let mut frame = vec![0.0; N_FFT];
        let mut out = fft.forward.make_output_vec();
        let mut scratch = fft.forward.make_scratch_vec();
        for t in 0..SAMPLE_FRAMES {
            for (n, f) in frame.iter_mut().enumerate() {
                *f = padded[t * HOP + n] * hann[n];
            }
            fft.forward
                .process_with_scratch(&mut frame, &mut out, &mut scratch)
                .expect("FFT sizes match");
            let mag: Vec<f32> = out
                .iter()
                .map(|c| (c.re * c.re + c.im * c.im).sqrt())
                .collect();
            let norm = mag.iter().map(|m| m * m).sum::<f32>().sqrt().max(1e-12);
            for f in 0..N_FREQ {
                spec[f * SAMPLE_FRAMES + t] = mag[f] / norm;
            }
        }
        let (spec, spec_scale) = quantize_rows(&spec, SAMPLE_FRAMES);
        let mut spec_t = vec![0; N_FREQ * SAMPLE_FRAMES];
        for f in 0..N_FREQ {
            for t in 0..SAMPLE_FRAMES {
                spec_t[t * N_FREQ + f] = spec[f * SAMPLE_FRAMES + t];
            }
        }

        // ECAPA frame features, `[t][512]`.
        let feats = fbank(w, fft, sample);
        let n = SPK_FRAMES * CHANNELS;
        let (mut x, mut a, mut b) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let mut tmp = vec![0.0; CHANNELS];
        w.layer1.apply(&feats, SPK_FRAMES, &mut x, &mut tmp);
        for block in &w.blocks {
            block.apply(&mut x, SPK_FRAMES, &mut a, &mut b, &mut tmp);
        }

        // Keys and values: each band's linear, then the shared key and value projection.
        let mut k = vec![0.0; BANDS * FEAT * SPK_FRAMES];
        let mut v = vec![0.0; BANDS * FEAT * SPK_FRAMES];
        let (mut u, mut kv) = (vec![0.0; FEAT], vec![0.0; 2 * FEAT]);
        for i in 0..BANDS {
            let bw = &w.band[i * CHANNELS * FEAT..(i + 1) * CHANNELS * FEAT];
            for t in 0..SPK_FRAMES {
                ops::matvec_t(
                    &mut u,
                    bw,
                    &x[t * CHANNELS..(t + 1) * CHANNELS],
                    CHANNELS,
                    FEAT,
                );
                ops::vadd(&mut u, &w.band_b[i * FEAT..(i + 1) * FEAT]);
                ops::matvec_t(&mut kv, &w.kv, &u, FEAT, 2 * FEAT);
                ops::vadd(&mut kv, &w.kv_b);
                for h in 0..HEADS {
                    for d in 0..DH {
                        k[((i * HEADS + h) * DH + d) * SPK_FRAMES + t] = kv[h * DH + d];
                        v[((i * HEADS + h) * SPK_FRAMES + t) * DH + d] = kv[FEAT + h * DH + d];
                    }
                }
            }
        }
        let (k, k_scale) = quantize_rows(&k, SPK_FRAMES);
        let (v, v_scale) = quantize_rows(&v, DH);
        Ok(Self {
            spec,
            spec_t,
            spec_scale,
            k,
            k_scale,
            v,
            v_scale,
        })
    }
}
