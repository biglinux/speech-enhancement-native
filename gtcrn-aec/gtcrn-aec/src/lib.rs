//! Native Rust port of GTCRN-AEC, the 49K-parameter echo canceller from
//! LocalVQE (Apache-2.0): the network from `ggml/gtcrn.cpp` and the DAF front
//! end from `ggml/daf_frontend.cpp`, at 16 kHz in 256-sample hops. `run_aec`
//! mirrors LocalVQE's whole-file mode; `Streamer` is the per-hop path the
//! PipeWire plugin drives. Accuracy against the reference: `docs/gtcrn-aec.md`.
//!
//! `test_model` (tests only) loads the model every test runs on.

pub mod daf;
mod erb;
mod fft;
pub mod fractional;
pub mod gguf;
pub mod hbaec;
pub mod model;
pub mod stft;
mod suppressor;
#[cfg(test)]
mod test_model;

use gguf::Gguf;

/// Full offline AEC: mic + far-end reference -> echo-cancelled mic.
/// Mirrors LocalVQE `localvqe_process_f32` file mode: prime the bulk delay,
/// run the DAF adaptive front-end, AGC-normalize, GTCRN mask, iSTFT, un-gain.
/// Unlike LocalVQE, the DAF neither filters nor adapts on a silent microphone
/// block ([`ops::is_silent`]).
///
/// # Errors
/// If the model lacks a DAF tensor.
pub fn run_aec(m: &Model, mic: &[f32], reference: &[f32]) -> Result<Vec<f32>, String> {
    const MBLK: usize = 128; // DAF block
    let n = (mic.len().min(reference.len()) / MBLK) * MBLK;
    let mut out = vec![0.0f32; mic.len()];
    if n == 0 {
        return Ok(out);
    }
    let mut daf = daf::Daf::new(&m.w)?;
    daf.prime_delay(&mic[..n], &reference[..n], n);
    let mut e = vec![0.0f32; n];
    let mut yh = vec![0.0f32; n];
    daf.process(&mic[..n], &reference[..n], n, &mut e, &mut yh);

    // AGC: scale the error to ~0.05 RMS so the net sees a consistent level.
    let ms: f64 = e.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n as f64;
    let gain = (0.05 / (ms.sqrt() as f32 + 1e-6)).clamp(0.05, 50.0);
    for i in 0..n {
        e[i] *= gain;
        yh[i] *= gain;
    }

    let [wcos, wsin, icos, isin, win2] = m.stft_tensors();
    let t_n = stft::n_frames(n);
    let spec_e = stft_freq_major(&e, wcos, wsin, t_n);
    let spec_y = stft_freq_major(&yh, wcos, wsin, t_n);
    let enh = model::forward(&m.net, &spec_e, &spec_y, t_n);
    let (re, im) = freq_major_to_time(&enh, t_n);
    let y = stft::istft(&re, &im, t_n, n, icos, isin, win2);
    let inv = 1.0 / gain;
    for i in 0..n {
        out[i] = y[i] * inv;
    }
    Ok(out)
}

/// Live per-hop AEC (16 kHz, 256-sample hop), mirroring LocalVQE
/// `process_gtcrn_frame`: DAF hop, running-RMS AGC, 512-sample window, STFT
/// frame, streaming GTCRN, iSTFT frame, un-gain, 50% overlap-add. Recurrent
/// state carries across `process_hop` calls, which never allocate.
pub struct Streamer {
    daf: daf::Daf,
    core: model::StreamCore,
    buf_e: [f32; 512],
    buf_y: [f32; 512],
    /// The far end's last 512 samples, whose power the suppressor keeps.
    buf_x: [f32; 512],
    suppressor: suppressor::Suppressor,
    acc: [f32; 512],
    wenv: [f32; 512],
    pow: f32,
    pow_init: bool,
    fft: stft::RealFft,
    win2: [f32; 512],
    /// Consecutive silent microphone hops ([`ops::is_silent`]).
    silent_hops: u32,
    /// Frames left whose window holds a clipped microphone sample that the
    /// adaptive filter took for echo ([`Streamer::mark_clipped`]).
    clipped_hops: u32,
    /// The next hop holds a clipped microphone sample, not judged yet.
    clip_pending: bool,
}

/// The share of a clipped hop's energy the adaptive filter's echo estimate
/// must carry for the clipping to be the echo's (-10 dB): a near end that
/// clips the microphone over a weak echo keeps its voice. The linear
/// estimate follows the reference whatever the converter cut.
const CLIPPING_ECHO_SHARE: f32 = 0.1;

/// Silent microphone hops (2 s) after which the network rests and the output
/// is silence: a muted microphone has no voice to keep, whatever the far end
/// plays.
const SILENCE_SKIP_AFTER: u32 = 125;

/// Where `samples` clip: each sample that follows one at the same rail of
/// full scale (0.999 or more, which a float capture of a clipped integer
/// converter reaches), `previous` being the sample before the first. A
/// converter driven past its range holds its limit, where a loud but whole
/// waveform only touches it.
pub fn clips(previous: f32, samples: &[f32]) -> impl Iterator<Item = usize> + '_ {
    let rail = |v: f32| {
        if v >= 0.999 {
            1
        } else if v <= -0.999 {
            -1
        } else {
            0
        }
    };
    std::iter::once(previous)
        .chain(samples.iter().copied())
        .zip(samples)
        .enumerate()
        .filter(move |&(_, (before, &now))| rail(now) != 0 && rail(now) == rail(before))
        .map(|(at, _)| at)
}

impl Streamer {
    pub const HOP: usize = 256;

    /// # Errors
    /// If the model lacks a DAF tensor or its `stft.win2` is not 512 samples.
    pub fn new(m: &Model) -> Result<Self, String> {
        let _ = ops::simd_tier(); // resolve ISA dispatch off the callback
        let [.., win2] = m.stft_tensors();
        Ok(Self {
            daf: daf::Daf::new(&m.w)?,
            core: model::StreamCore::prepared(&m.net),
            buf_e: [0.0; 512],
            buf_y: [0.0; 512],
            buf_x: [0.0; 512],
            suppressor: suppressor::Suppressor::new(),
            acc: [0.0; 512],
            wenv: [0.0; 512],
            pow: 0.0,
            pow_init: false,
            fft: stft::RealFft::new(&m.window),
            win2: win2
                .try_into()
                .map_err(|_| "stft.win2 is not 512 samples")?,
            silent_hops: 0,
            clipped_hops: 0,
            clip_pending: false,
        })
    }

    /// Return to the freshly built state without allocating.
    pub fn reset(&mut self) {
        self.daf.reset();
        self.core.reset();
        self.buf_e.fill(0.0);
        self.buf_y.fill(0.0);
        self.buf_x.fill(0.0);
        self.suppressor.reset();
        self.acc.fill(0.0);
        self.wenv.fill(0.0);
        self.pow = 0.0;
        self.pow_init = false;
        self.silent_hops = 0;
        self.clipped_hops = 0;
        self.clip_pending = false;
    }

    /// Process one hop of mic + far-end reference. A non-finite intermediate
    /// (an overflow inside the adaptive filter, for instance) resets the
    /// streamer and yields one hop of silence, so a fault never outlives a hop.
    pub fn process_hop(
        &mut self,
        m: &Model,
        mic: &[f32; Self::HOP],
        reference: &[f32; Self::HOP],
    ) -> [f32; Self::HOP] {
        const H: usize = Streamer::HOP;
        let mut e = [0.0f32; H];
        let mut yh = [0.0f32; H];
        self.daf.process(mic, reference, H, &mut e, &mut yh);
        let energy = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>();
        // Judged on the hop that clipped: a talker over weak echo is kept,
        // in this frame and the next, whatever the next hop holds.
        if std::mem::take(&mut self.clip_pending)
            && energy(&yh) >= CLIPPING_ECHO_SHARE * energy(mic)
        {
            self.clipped_hops = 2;
        }
        // running RMS gain (EMA) toward the 0.05 training level
        let p = (e.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / H as f64) as f32;
        self.pow = if self.pow_init {
            0.95 * self.pow + 0.05 * p
        } else {
            p
        };
        self.pow_init = true;
        let gain = (0.05 / (self.pow.sqrt() + 1e-6)).clamp(0.05, 50.0);
        // slide 512 windows, append raw hop
        self.buf_e.copy_within(H.., 0);
        self.buf_y.copy_within(H.., 0);
        self.buf_e[H..].copy_from_slice(&e);
        self.buf_y[H..].copy_from_slice(&yh);
        self.buf_x.copy_within(H.., 0);
        self.buf_x[H..].copy_from_slice(reference);
        let (mut re_x, mut im_x) = ([0.0f32; 257], [0.0f32; 257]);
        self.fft.analyze(&self.buf_x, &mut re_x, &mut im_x);
        self.suppressor.push_reference(&re_x, &im_x);
        self.silent_hops = if ops::is_silent(mic) {
            self.silent_hops.saturating_add(1)
        } else {
            0
        };
        // The overlap-add still takes the resting hop's window, so the hops
        // around it are scaled as before. A fault in the adaptive filter runs
        // the network, so the output check below sees it.
        let sound = yh.iter().all(|v| v.is_finite());
        let ft = if self.resting() && sound {
            [0.0; 512]
        } else {
            self.enhance_frame(m, gain)
        };
        self.clipped_hops = self.clipped_hops.saturating_sub(1);
        for ((acc, wenv), (&v, &w2)) in self
            .acc
            .iter_mut()
            .zip(&mut self.wenv)
            .zip(ft.iter().zip(&self.win2))
        {
            *acc += v;
            *wenv += w2;
        }
        let mut out = [0.0f32; H];
        for (i, o) in out.iter_mut().enumerate() {
            *o = if self.wenv[i] > 1e-11 {
                self.acc[i] / self.wenv[i]
            } else {
                0.0
            };
        }
        self.acc.copy_within(H.., 0);
        self.acc[H..].fill(0.0);
        self.wenv.copy_within(H.., 0);
        self.wenv[H..].fill(0.0);
        // Every stage feeds the overlap-add, so its output and carried tail show
        // a non-finite value, but for the level, which the gain's clamp hides, and
        // what the adaptive filter hides behind its gates and its delay's choice.
        if out.iter().chain(&self.acc).any(|v| !v.is_finite())
            || !self.pow.is_finite()
            || !self.daf.hidden_state_is_finite()
        {
            self.reset();
            return [0.0; H];
        }
        out
    }

    /// The microphone clipped within the next hop given to
    /// [`Streamer::process_hop`] (see [`clips`]): that hop's frame and the
    /// next, whose window still holds it, take the clip for echo while the
    /// adaptive filter hears a loud echo in it.
    pub fn mark_clipped(&mut self) {
        self.clip_pending = true;
    }

    /// Where the echo's direct path arrives now, in 16 kHz samples after the
    /// reference; `None` until the delay locks.
    #[must_use]
    pub fn echo_delay(&self) -> Option<f64> {
        self.daf.echo_delay()
    }

    /// Whether the echo has kept arriving before the reference, which the
    /// host then hands late (see [`daf::Daf::reference_late`]).
    #[must_use]
    pub fn reference_late(&self) -> bool {
        self.daf.reference_late()
    }

    /// Whether the network rested on the last hop: its silence then says
    /// nothing about how much of the microphone was echo.
    #[must_use]
    pub fn resting(&self) -> bool {
        self.silent_hops > SILENCE_SKIP_AFTER
    }

    /// Runs the network on the current windows and returns its iSTFT frame at
    /// the input's level.
    fn enhance_frame(&mut self, m: &Model, gain: f32) -> [f32; 512] {
        let mut win_e = [0.0f32; 512];
        let mut win_y = [0.0f32; 512];
        for n in 0..512 {
            win_e[n] = self.buf_e[n] * gain;
            win_y[n] = self.buf_y[n] * gain;
        }
        let (mut re_e, mut im_e) = ([0.0f32; 257], [0.0f32; 257]);
        let (mut re_y, mut im_y) = ([0.0f32; 257], [0.0f32; 257]);
        self.fft.analyze(&win_e, &mut re_e, &mut im_e);
        self.fft.analyze(&win_y, &mut re_y, &mut im_y);
        let mut spe = [0.0f32; 514];
        let mut spy = [0.0f32; 514];
        for f in 0..257 {
            spe[f * 2] = re_e[f];
            spe[f * 2 + 1] = im_e[f];
            spy[f * 2] = re_y[f];
            spy[f * 2 + 1] = im_y[f];
        }
        let osp = self.core.process_frame(&m.net, &spe, &spy);
        let (mut ore, mut oim) = ([0.0f32; 257], [0.0f32; 257]);
        for f in 0..257 {
            ore[f] = osp[f * 2];
            oim[f] = osp[f * 2 + 1];
        }
        self.suppressor.apply(
            &mut ore,
            &mut oim,
            gain,
            self.daf.echo_delay(),
            self.clipped_hops > 0,
        );
        let mut ft = [0.0f32; 512];
        self.fft.synthesize(&ore, &oim, &mut ft);
        let inv = 1.0 / gain;
        for v in &mut ft {
            *v *= inv;
        }
        ft
    }
}

/// Whole-signal convenience over the streaming path (16 kHz), for offline use and
/// parity with `localvqe --stream`.
///
/// # Errors
/// What [`Streamer::new`] refuses.
pub fn run_aec_stream(m: &Model, mic: &[f32], reference: &[f32]) -> Result<Vec<f32>, String> {
    let n = mic.len().min(reference.len());
    let mut s = Streamer::new(m)?;
    let mut out = vec![0.0f32; mic.len()];
    let hops = mic[..n]
        .as_chunks()
        .0
        .iter()
        .zip(reference[..n].as_chunks().0)
        .zip(out.as_chunks_mut().0);
    let mut previous = 0.0;
    for ((mic, reference), out) in hops {
        if clips(previous, mic).next().is_some() {
            s.mark_clipped();
        }
        previous = mic[Streamer::HOP - 1];
        *out = s.process_hop(m, mic, reference);
    }
    Ok(out)
}

/// STFT into the core's freq-major interleaved layout `[(f*T+t)*2 + {re,im}]`.
fn stft_freq_major(sig: &[f32], wcos: &[f32], wsin: &[f32], t_n: usize) -> Vec<f32> {
    let (re, im) = stft::stft(sig, wcos, wsin);
    let fb = stft::N_FREQ;
    let mut spec = vec![0.0f32; fb * t_n * 2];
    for t in 0..t_n {
        for f in 0..fb {
            spec[(f * t_n + t) * 2] = re[t * fb + f];
            spec[(f * t_n + t) * 2 + 1] = im[t * fb + f];
        }
    }
    spec
}

fn freq_major_to_time(spec: &[f32], t_n: usize) -> (Vec<f32>, Vec<f32>) {
    let fb = stft::N_FREQ;
    let mut re = vec![0.0f32; t_n * fb];
    let mut im = vec![0.0f32; t_n * fb];
    for t in 0..t_n {
        for f in 0..fb {
            re[t * fb + f] = spec[(f * t_n + t) * 2];
            im[t * fb + f] = spec[(f * t_n + t) * 2 + 1];
        }
    }
    (re, im)
}

/// Model geometry read from the GGUF metadata.
#[derive(Debug, PartialEq)]
struct Geometry {
    n_fft: usize,
    hop: usize,
    n_freq: usize,
    is_aec: bool,
}

pub struct Model {
    /// The DAF and STFT tensors; the network's moved into `net`.
    pub w: Gguf,
    net: model::Net,
    /// Analysis window of the STFT matrices.
    window: Vec<f32>,
}

/// Tensor names and GGUF dims of the shipped model, one `name d0,d1,...` per
/// line. The test `schema_lists_the_shipped_model` regenerates it from the GGUF
/// and prints the new text when the file is out of date.
const SCHEMA: &str = include_str!("gtcrn_aec_schema.txt");

/// Check a model's tensors against [`SCHEMA`]. A model that passes has every
/// name and shape of the shipped one, so the forward path's weight lookups and
/// kernels behave as tested and cannot fail later, in the audio callback.
fn validate_schema(dims_of: impl Fn(&str) -> Option<Vec<usize>>) -> Result<(), String> {
    for (n, line) in SCHEMA.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (name, dims) = line
            .split_once(' ')
            .ok_or_else(|| format!("malformed schema line {}", n + 1))?;
        let expected: Vec<usize> = dims
            .split(',')
            .map(|d| {
                d.parse::<usize>()
                    .map_err(|_| format!("bad schema dim on line {}", n + 1))
            })
            .collect::<Result<_, _>>()?;
        match dims_of(name) {
            None => return Err(format!("model missing tensor {name}")),
            Some(got) if got != expected => {
                return Err(format!(
                    "tensor {name}: dims {got:?} != expected {expected:?}"
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

fn validate_geometry(geometry: &Geometry) -> Result<(), String> {
    let supported = Geometry {
        n_fft: 512,
        hop: 256,
        n_freq: 257,
        is_aec: true,
    };
    if *geometry != supported {
        return Err(
            "unsupported GTCRN-AEC geometry: requires FFT=512, hop=256, bins=257, is_aec=1".into(),
        );
    }
    Ok(())
}

impl Model {
    /// Load and check the weights of a GTCRN-AEC `.gguf`.
    ///
    /// # Errors
    /// If the file is not a GGUF file, lacks a hyperparameter or tensor of the schema,
    /// or its STFT matrices are not a sine-windowed real DFT.
    pub fn load(path: &str) -> Result<Self, String> {
        let mut w = Gguf::load(path)?;
        let size = |key: &str| -> Result<usize, String> {
            usize::try_from(w.meta_u64(key).ok_or_else(|| format!("missing {key}"))?)
                .map_err(|_| format!("{key} exceeds addressable size"))
        };
        validate_geometry(&Geometry {
            n_fft: size("gtcrn.n_fft")?,
            hop: size("gtcrn.hop_length")?,
            n_freq: size("gtcrn.n_freq_bins")?,
            is_aec: w.meta_u64("gtcrn.is_aec") == Some(1),
        })?;
        validate_schema(|name| w.tensor(name).map(|(_, d)| d.to_vec()))?;
        let net = model::Net::take(&mut w)?;
        let mut m = Self {
            w,
            net,
            window: Vec::new(),
        };
        let [wcos, wsin, icos, isin, _] = m.stft_tensors();
        m.window = stft::dft_window(wcos, wsin, icos, isin)
            .ok_or("STFT matrices are not a sine-windowed real DFT")?;
        Ok(m)
    }

    /// `stft.wcos`, `stft.wsin`, `stft.icos`, `stft.isin` and `stft.win2`,
    /// present since `load` checked the schema.
    fn stft_tensors(&self) -> [&[f32]; 5] {
        [
            "stft.wcos",
            "stft.wsin",
            "stft.icos",
            "stft.isin",
            "stft.win2",
        ]
        .map(|name| self.w.tensor(name).map_or(&[][..], |(data, _)| data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, mut seed: u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 9) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// Pure echo: the microphone hears a delayed, halved copy of the reference.
    fn echo_only(n: usize, seed: u32) -> (Vec<f32>, Vec<f32>) {
        let reference: Vec<f32> = noise(n, seed).iter().map(|v| 0.3 * v).collect();
        let delay = 300;
        let mic = (0..n)
            .map(|i| {
                if i >= delay {
                    0.5 * reference[i - delay]
                } else {
                    0.0
                }
            })
            .collect();
        (mic, reference)
    }

    /// Echo reduction over the converged second half, in dB.
    fn erle_db(mic: &[f32], out: &[f32]) -> f64 {
        let h = mic.len() / 2;
        let me: f64 = mic[h..].iter().map(|&v| f64::from(v).powi(2)).sum();
        let oe: f64 = out[h..].iter().map(|&v| f64::from(v).powi(2)).sum();
        10.0 * (me / (oe + 1e-12)).log10()
    }

    #[test]
    fn non_dft_stft_matrices_are_rejected() {
        let m = test_model::model();
        let [wcos, wsin, icos, isin, _] = m.stft_tensors();
        assert!(stft::dft_window(wcos, wsin, icos, isin).is_some());
        let mut bent = wcos.to_vec();
        bent[N_BENT] += 1e-3;
        assert!(stft::dft_window(&bent, wsin, icos, isin).is_none());
    }
    const N_BENT: usize = 3 * stft::N_FFT + 7;

    #[test]
    fn stft_istft_round_trips() {
        let m = test_model::model();
        let [wcos, wsin, icos, isin, win2] = m.stft_tensors();
        let l = stft::HOP * 40;
        let sig = noise(l, 0x1234_5678);
        let (re, im) = stft::stft(&sig, wcos, wsin);
        let t_n = stft::n_frames(l);
        let y = stft::istft(&re, im.as_slice(), t_n, l, icos, isin, win2);
        // Interior only: the edges carry padding artifacts.
        let (a, b) = (stft::N_FFT, l - stft::N_FFT);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for i in a..b {
            num += f64::from(y[i] - sig[i]).powi(2);
            den += f64::from(sig[i]).powi(2);
        }
        let rel = (num / den).sqrt();
        assert!(rel < 1e-3, "STFT round-trip rel error {rel:.2e}");
    }

    /// Minimal .npy reader for C-order little-endian <f4 fixtures.
    fn npy_f32(path: &str) -> (Vec<usize>, Vec<f32>) {
        let b = std::fs::read(path).expect("read npy");
        assert_eq!(&b[..6], b"\x93NUMPY");
        let hlen = u16::from_le_bytes([b[8], b[9]]) as usize;
        let header = std::str::from_utf8(&b[10..10 + hlen]).unwrap();
        assert!(header.contains("'<f4'"), "npy not <f4: {header}");
        assert!(header.contains("False"), "npy must be C-order");
        let sh = &header[header.find('(').unwrap() + 1..header.find(')').unwrap()];
        let shape: Vec<usize> = sh
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        let raw = &b[10 + hlen..];
        assert_eq!(raw.len() % 4, 0, "truncated f32 fixture");
        let f = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        (shape, f)
    }

    // The oracle is the LocalVQE `gtcrn.cpp` reference run on the same GGUF by
    // gtcrn-aec/eval/dump_gtcrn.cpp: AEC_GTCRN_FIXTURES holds its input spectra
    // (in_spec_e.npy, in_spec_y.npy) and the stage dumps it wrote for them.
    #[test]
    #[ignore = "needs AEC_GTCRN_FIXTURES, a reference dump from eval/dump_gtcrn.cpp"]
    fn core_stages_match_reference_dump() {
        let fix = std::env::var("AEC_GTCRN_FIXTURES").expect("AEC_GTCRN_FIXTURES");
        let m = test_model::model();
        let (she, e) = npy_f32(&format!("{fix}/in_spec_e.npy"));
        let (_, y) = npy_f32(&format!("{fix}/in_spec_y.npy"));
        let t_n = she[2];
        for (name, val) in model::forward_capture(&m.net, &e, &y, t_n) {
            let (_, wref) = npy_f32(&format!("{fix}/{name}.npy"));
            assert_eq!(val.len(), wref.len(), "{name} length");
            let max = val
                .iter()
                .zip(&wref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max < 1e-4, "{name} max abs diff {max:.2e} vs reference");
        }
    }

    #[test]
    fn streaming_core_matches_batch() {
        // The core is causal over time, so feeding frames one by one through
        // the stateful core must reproduce the batch forward.
        let m = test_model::model();
        let [wcos, wsin, ..] = m.stft_tensors();
        let l = stft::HOP * 60;
        let t_n = stft::n_frames(l);
        let e = stft_freq_major(&noise(l, 11), wcos, wsin, t_n);
        let y = stft_freq_major(&noise(l, 12), wcos, wsin, t_n);
        let want = model::forward(&m.net, &e, &y, t_n);
        let mut sc = model::StreamCore::prepared(&m.net);
        let mut got = vec![0.0f32; 257 * t_n * 2];
        let mut ef = vec![0.0f32; 257 * 2];
        let mut yf = vec![0.0f32; 257 * 2];
        for t in 0..t_n {
            for fb in 0..257 {
                ef[fb * 2] = e[(fb * t_n + t) * 2];
                ef[fb * 2 + 1] = e[(fb * t_n + t) * 2 + 1];
                yf[fb * 2] = y[(fb * t_n + t) * 2];
                yf[fb * 2 + 1] = y[(fb * t_n + t) * 2 + 1];
            }
            let o = sc.process_frame(&m.net, &ef, &yf);
            for fb in 0..257 {
                got[(fb * t_n + t) * 2] = o[fb * 2];
                got[(fb * t_n + t) * 2 + 1] = o[fb * 2 + 1];
            }
        }
        let max = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // The batch and streaming kernels round differently, so the
        // bound is relative to the output peak.
        let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            max <= 1e-5 * peak,
            "streaming vs batch max abs diff {max:.2e}, output peak {peak:.2e}"
        );
    }

    #[test]
    fn run_aec_cancels_echo() {
        let m = test_model::model();
        let (mic, reference) = echo_only(16000 * 3, 0xABCD_1234);
        let out = run_aec(&m, &mic, &reference).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        let erle = erle_db(&mic, &out);
        eprintln!("run_aec_cancels_echo ERLE = {erle:.1} dB");
        assert!(erle > 10.0, "echo not cancelled, ERLE {erle:.1} dB");
    }

    #[test]
    fn infinite_level_resets_the_streamer() {
        let m = test_model::model();
        let mut s = Streamer::new(&m).unwrap();
        s.process_hop(&m, &[0.1; Streamer::HOP], &[0.0; Streamer::HOP]);
        s.pow = f32::INFINITY;
        s.process_hop(&m, &[0.1; Streamer::HOP], &[0.0; Streamer::HOP]);
        assert!(s.pow.is_finite());
    }

    #[test]
    fn stft_frame_matches_batch() {
        // The per-frame primitive must equal the batch STFT on the same
        // 512-sample window.
        let m = test_model::model();
        let [wcos, wsin, ..] = m.stft_tensors();
        let l = stft::HOP * 20;
        let sig = noise(l, 0x2468);
        let (re, im) = stft::stft(&sig, wcos, wsin);
        // rebuild the reflect-padded buffer the batch STFT used
        let mut pad = vec![0.0f32; l + stft::N_FFT];
        pad[stft::HOP..stft::HOP + l].copy_from_slice(&sig);
        for j in 0..stft::HOP {
            pad[j] = sig[stft::HOP - j];
            pad[stft::HOP + l + j] = sig[l - 2 - j];
        }
        let t = 7; // an interior frame
        let mut fre = vec![0.0f32; stft::N_FREQ];
        let mut fim = vec![0.0f32; stft::N_FREQ];
        stft::stft_frame(
            &pad[t * stft::HOP..t * stft::HOP + stft::N_FFT],
            wcos,
            wsin,
            &mut fre,
            &mut fim,
        );
        for f in 0..stft::N_FREQ {
            assert!((fre[f] - re[t * stft::N_FREQ + f]).abs() < 1e-4);
            assert!((fim[f] - im[t * stft::N_FREQ + f]).abs() < 1e-4);
        }
    }

    #[test]
    fn run_aec_stream_cancels_echo() {
        let m = test_model::model();
        let (mic, reference) = echo_only(16000 * 3, 0x5151);
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        let erle = erle_db(&mic, &out);
        eprintln!("run_aec_stream_cancels_echo ERLE = {erle:.1} dB");
        // The DAF's sample stream depends on rounding (docs/gtcrn-aec.md, DAF
        // numerical note), so the gate is echo reduction, not sample equality.
        assert!(
            erle > 25.0,
            "streaming echo not cancelled, ERLE {erle:.1} dB"
        );
    }

    /// An echo that comes 25 ms earlier once the delay locked, as when the
    /// output's clock drifts from the microphone's (Bluetooth: about 3 ms a
    /// minute), is still cancelled: the alignment leaves room before the echo.
    #[test]
    fn earlier_echo_after_the_lock_is_cancelled() {
        let m = test_model::model();
        let n = 16000 * 10;
        let reference: Vec<f32> = noise(n, 0x7a7a).iter().map(|v| 0.3 * v).collect();
        let mic: Vec<f32> = (0..n)
            .map(|i| {
                let delay = if i < 16000 * 5 { 4800 } else { 4400 };
                i.checked_sub(delay).map_or(0.0, |j| 0.5 * reference[j])
            })
            .collect();
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        // The second half of the last 4 s: from 3 s after the change.
        let last = n - 16000 * 4;
        let erle = erle_db(&mic[last..], &out[last..]);
        assert!(
            erle > 25.0,
            "an earlier echo not cancelled, ERLE {erle:.1} dB"
        );
    }

    /// The reference `delay(i)` samples (fractional) late, halved: a 64-tap
    /// Hann-windowed sinc, an oracle apart from the engine's interpolator.
    fn drifting_echo(reference: &[f32], delay: impl Fn(usize) -> f64) -> Vec<f32> {
        use std::f64::consts::PI;
        (0..reference.len())
            .map(|i| {
                let pos = i as f64 - delay(i);
                let base = pos.floor() as i64;
                let mut acc = 0.0f64;
                for j in base - 31..=base + 32 {
                    let Some(&x) = usize::try_from(j).ok().and_then(|j| reference.get(j)) else {
                        continue;
                    };
                    let t = j as f64 - pos;
                    let sinc = if t == 0.0 {
                        1.0
                    } else {
                        (PI * t).sin() / (PI * t)
                    };
                    acc += sinc * (0.5 + 0.5 * (PI * t / 32.0).cos()) * f64::from(x);
                }
                (0.5 * acc) as f32
            })
            .collect()
    }

    /// Clocks 500 ppm apart either way (30 ms a minute; Bluetooth headphones
    /// measured about 45 ppm): over a minute's last 10 s the echo is cancelled
    /// as the plain echo test asks; without the loop, by 7 dB.
    #[test]
    fn drifting_echo_is_cancelled() {
        let m = test_model::model();
        let n = 16000 * 60;
        let reference: Vec<f32> = noise(n, 0x3c3c).iter().map(|v| 0.3 * v).collect();
        for ppm in [500.0, -500.0] {
            let mic = drifting_echo(&reference, |i| 4800.0 + ppm * 1e-6 * i as f64);
            let out = run_aec_stream(&m, &mic, &reference).unwrap();
            let erle = erle_over(&mic, &out, 40..60);
            assert!(erle > 25.0, "{ppm} ppm, 50-60 s: ERLE {erle:.1} dB");
        }
    }

    /// The clocks keep drifting while the far end is silent: 15 s of silence
    /// at 500 ppm once the loop followed it, the near end talking, and from
    /// 2 s after the far end talks again the echo is cancelled as the plain
    /// echo test asks.
    #[test]
    fn drift_is_followed_through_far_end_silence() {
        let m = test_model::model();
        let n = 16000 * 64;
        let mut reference: Vec<f32> = noise(n, 0x5a5a).iter().map(|v| 0.3 * v).collect();
        reference[16000 * 45..16000 * 60].fill(0.0);
        // The near end talks meanwhile, so the filter keeps running.
        let near = noise(n, 0x6b6b);
        let talk = |mut mic: Vec<f32>| {
            for i in 16000 * 45..16000 * 60 {
                mic[i] += 0.1 * near[i];
            }
            mic
        };
        let mic = talk(drifting_echo(&reference, |i| 4800.0 + 500e-6 * i as f64));
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 60..64);
        assert!(erle > 25.0, "62-64 s: ERLE {erle:.1} dB");
    }

    /// The output's volume turned 14 dB down, then the echo jumping 40 ms
    /// later, while the clocks drift 500 ppm: the weaker path is trusted
    /// again once relearned, so the jump is followed, and from 5 s after it
    /// the echo is cancelled as the plain echo test asks.
    #[test]
    fn echo_jump_after_a_volume_drop_is_followed() {
        let m = test_model::model();
        let n = 16000 * 50;
        let reference: Vec<f32> = noise(n, 0x3c3c).iter().map(|v| 0.3 * v).collect();
        let jump = |i: usize| if i >= 16000 * 35 { 640.0 } else { 0.0 };
        let mut mic = drifting_echo(&reference, |i| 4800.0 + 500e-6 * i as f64 + jump(i));
        for v in &mut mic[16000 * 20..] {
            *v *= 0.2;
        }
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        // `erle_db` scores the second half: 5 to 10 s after the jump.
        let span = 16000 * 35..16000 * 45;
        let erle = erle_db(&mic[span.clone()], &out[span]);
        assert!(erle > 25.0, "jump after the volume drop: ERLE {erle:.1} dB");
    }

    /// ERLE over `span` seconds of a run, scored as `erle_db` scores: its
    /// second half.
    fn erle_over(mic: &[f32], out: &[f32], span: std::ops::Range<usize>) -> f64 {
        let span = 16000 * span.start..16000 * span.end;
        erle_db(&mic[span.clone()], &out[span])
    }

    /// An echo that moves 375 ms later with the clocks steady (another
    /// output device) lands past the filter's middle: the read follows it
    /// once, and the echo is cancelled again.
    #[test]
    fn jump_past_the_filter_middle_is_followed() {
        let m = test_model::model();
        let n = 16000 * 60;
        let reference: Vec<f32> = noise(n, 0x4d4d).iter().map(|v| 0.3 * v).collect();
        let mic = drifting_echo(
            &reference,
            |i| if i < 16000 * 30 { 4800.0 } else { 10800.0 },
        );
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 40..60);
        assert!(erle > 25.0, "50-60 s: ERLE {erle:.1} dB");
    }

    /// An echo that comes 150 ms earlier with the clocks steady is found
    /// at its new place within seconds.
    #[test]
    fn earlier_jump_without_drift_is_followed() {
        let m = test_model::model();
        let n = 16000 * 45;
        let reference: Vec<f32> = noise(n, 0x5e5e).iter().map(|v| 0.3 * v).collect();
        let mic = drifting_echo(&reference, |i| if i < 16000 * 30 { 4800.0 } else { 2400.0 });
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 35..45);
        assert!(erle > 25.0, "40-45 s: ERLE {erle:.1} dB");
    }

    /// An echo that comes 250 ms earlier, ahead of where the reference is
    /// read, is out of the filter's reach: the delay is estimated again.
    #[test]
    fn echo_ahead_of_the_read_is_found_again() {
        let m = test_model::model();
        let n = 16000 * 60;
        let reference: Vec<f32> = noise(n, 0x6f6f).iter().map(|v| 0.3 * v).collect();
        let mic = drifting_echo(&reference, |i| if i < 16000 * 30 { 8000.0 } else { 4000.0 });
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 40..60);
        assert!(erle > 25.0, "50-60 s: ERLE {erle:.1} dB");
    }

    /// A listener's microphone muted for 100 s while the far end talks and
    /// the clocks drift 500 ppm: the read keeps following the clocks, and
    /// the echo is cancelled once the microphone returns.
    #[test]
    fn drift_is_kept_through_a_muted_microphone() {
        let m = test_model::model();
        let n = 16000 * 140;
        let reference: Vec<f32> = noise(n, 0x7a7b).iter().map(|v| 0.3 * v).collect();
        let mut mic = drifting_echo(&reference, |i| 4800.0 + 500e-6 * i as f64);
        mic[16000 * 20..16000 * 120].fill(0.0);
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 120..140);
        assert!(erle > 25.0, "130-140 s: ERLE {erle:.1} dB");
    }

    /// A short echo (50 ms, wired speakers) drifting 500 ppm either way is
    /// followed: the alignment leaves the read half the delay to move
    /// earlier, here 20 ms of it in 40 s.
    #[test]
    fn short_echo_drift_is_followed() {
        let m = test_model::model();
        let n = 16000 * 40;
        let reference: Vec<f32> = noise(n, 0x8c8c).iter().map(|v| 0.3 * v).collect();
        for ppm in [500.0, -500.0] {
            let mic = drifting_echo(&reference, |i| 800.0 + ppm * 1e-6 * i as f64);
            let out = run_aec_stream(&m, &mic, &reference).unwrap();
            let erle = erle_over(&mic, &out, 20..40);
            assert!(erle > 25.0, "{ppm} ppm: ERLE {erle:.1} dB");
        }
    }

    /// A fixed path whose strongest tap is not where the delay estimate put
    /// the direct path (a weaker direct sound, a louder reflection 0.5 ms
    /// later) is read at the rate the clocks have: none.
    #[test]
    fn fixed_dispersive_path_drifts_nowhere() {
        let m = test_model::model();
        let n = 16000 * 30;
        let reference: Vec<f32> = noise(n, 0x9d9d).iter().map(|v| 0.3 * v).collect();
        let taps = [(4800usize, 0.3f32), (4806, 0.4), (4808, 0.5), (4810, 0.4)];
        let mic: Vec<f32> = (0..n)
            .map(|i| {
                taps.iter()
                    .map(|&(d, g)| i.checked_sub(d).map_or(0.0, |j| g * reference[j]))
                    .sum()
            })
            .collect();
        let mut s = Streamer::new(&m).unwrap();
        let mut out = vec![0.0f32; n];
        let hops = mic
            .as_chunks()
            .0
            .iter()
            .zip(reference.as_chunks().0)
            .zip(out.as_chunks_mut().0);
        for ((mic, far), out) in hops {
            *out = s.process_hop(&m, mic, far);
        }
        // The rate is fitted to measured delays, whose noise leaves it a few
        // ppm about nothing: a hundredth of a sample a second.
        let ppm = s.daf.drift_rate() * 1e6;
        assert!(ppm.abs() < 5.0, "a fixed path read at {ppm:.2} ppm");
        let erle = erle_over(&mic, &out, 10..30);
        assert!(erle > 25.0, "20-30 s: ERLE {erle:.1} dB");
    }

    /// The output's volume turned 20 dB down with the clocks steady: the
    /// quieter echo is still the same path, cancelled again within seconds,
    /// never mistaken for an echo that left.
    #[test]
    fn deep_volume_drop_keeps_the_path() {
        let m = test_model::model();
        let n = 16000 * 40;
        let reference: Vec<f32> = noise(n, 0xa1a1).iter().map(|v| 0.3 * v).collect();
        let mut mic = drifting_echo(&reference, |_| 4800.0);
        for v in &mut mic[16000 * 20..] {
            *v *= 0.1;
        }
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 20..30);
        assert!(erle > 25.0, "25-30 s: ERLE {erle:.1} dB");
    }

    /// A microphone whose gate leaves 16 ms of digital silence every 0.8 s
    /// while the clocks drift 500 ppm: the drift is still followed.
    #[test]
    fn drift_is_followed_through_gated_silences() {
        let m = test_model::model();
        let n = 16000 * 60;
        let reference: Vec<f32> = noise(n, 0xb2b2).iter().map(|v| 0.3 * v).collect();
        let mut mic = drifting_echo(&reference, |i| 4800.0 + 500e-6 * i as f64);
        for start in (0..n - 256).step_by(12_800) {
            mic[start..start + 256].fill(0.0);
        }
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 40..60);
        assert!(erle > 25.0, "50-60 s: ERLE {erle:.1} dB");
    }

    /// A Bluetooth stack that resyncs moves the echo at once: 40 ms later, then
    /// 40 ms earlier, while the clocks drift 500 ppm. From 5 s after each jump
    /// the echo is cancelled as the plain echo test asks.
    #[test]
    fn echo_jumps_under_drift_are_followed() {
        let m = test_model::model();
        let n = 16000 * 70;
        let reference: Vec<f32> = noise(n, 0x1f1f).iter().map(|v| 0.3 * v).collect();
        let jump = |i: usize| match i / 16000 {
            0..30 => 0.0,
            30..50 => 640.0,
            _ => 0.0,
        };
        let mic = drifting_echo(&reference, |i| 4800.0 + 500e-6 * i as f64 + jump(i));
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        for (jumped, after) in [(30, "later"), (50, "earlier")] {
            // `erle_db` scores the second half: 5 to 10 s after the jump.
            let span = 16000 * jumped..16000 * (jumped + 10);
            let erle = erle_db(&mic[span.clone()], &out[span]);
            assert!(erle > 25.0, "{after} jump: ERLE {erle:.1} dB");
        }
    }

    /// Independent noise whose level swings 4 times a second, as a talker's
    /// does: the near end, or a voice that is no echo.
    fn talker(n: usize, seed: u32) -> Vec<f32> {
        noise(n, seed)
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let swing = (std::f32::consts::TAU * 4.0 * i as f32 / 16000.0).sin();
                0.1 * (0.5 + 0.5 * swing).powi(2) * v
            })
            .collect()
    }

    /// A room whose reflections carry 18 dB more energy than the direct
    /// path, the clocks 45 ppm apart: the loop follows the whole response,
    /// which keeps its shape, where its strongest tap hops between
    /// reflections.
    #[test]
    fn reverberant_drift_is_followed() {
        let m = test_model::model();
        let n = 16000 * 90;
        let reference: Vec<f32> = talker(n, 0x2e2e).iter().map(|v| 3.0 * v).collect();
        let mut seed = 0x3f3fu32;
        let mut uniform = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 9) as f32 / 8_388_608.0
        };
        // 2000 reflections over 300 ms, decaying 60 dB in 0.4 s.
        let mut reflections: Vec<(usize, f32)> = (0..2000)
            .map(|_| {
                let at = 32 + (uniform() * 4800.0) as usize;
                let sign = if uniform() < 0.5 { -1.0 } else { 1.0 };
                (at, sign * 10f32.powf(-3.0 * at as f32 / 6400.0))
            })
            .collect();
        let energy: f32 = reflections.iter().map(|(_, g)| g * g).sum();
        let gain = (10f32.powf(1.8) / energy).sqrt();
        for (_, g) in &mut reflections {
            *g *= gain;
        }
        let room: Vec<f32> = (0..n)
            .map(|i| {
                reflections
                    .iter()
                    .filter_map(|&(at, g)| i.checked_sub(at).map(|j| g * reference[j]))
                    .sum::<f32>()
                    + reference[i]
            })
            .collect();
        let mic: Vec<f32> = drifting_echo(&room, |i| 4800.0 + 45e-6 * i as f64)
            .iter()
            .map(|v| 0.1 * v)
            .collect();
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 60..90);
        assert!(erle > 25.0, "75-90 s: ERLE {erle:.1} dB");
    }

    /// An echo 1 ms later, the clocks 45 ppm apart: a step the filter
    /// relearns where it is, not a rate the read runs away with.
    #[test]
    fn small_jump_under_drift_is_relearned() {
        let m = test_model::model();
        let n = 16000 * 60;
        let reference: Vec<f32> = noise(n, 0x4c4c).iter().map(|v| 0.3 * v).collect();
        let mic = drifting_echo(&reference, |i| {
            4800.0 + 45e-6 * i as f64 + if i < 16000 * 30 { 0.0 } else { 16.0 }
        });
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 30..50);
        assert!(erle > 25.0, "40-50 s: ERLE {erle:.1} dB");
    }

    /// The near end talks for 20 s before any echo, the clocks 45 ppm
    /// apart: the filter holding no echo teaches the loop nothing, and the
    /// echo is cancelled once it comes.
    #[test]
    fn echo_that_comes_late_is_cancelled() {
        let m = test_model::model();
        let n = 16000 * 60;
        let reference: Vec<f32> = talker(n, 0x5d5d).iter().map(|v| 3.0 * v).collect();
        let echo = drifting_echo(&reference, |i| 4800.0 + 45e-6 * i as f64);
        let near = talker(n, 0x6e6e);
        let mic: Vec<f32> = (0..n)
            .map(|i| if i < 16000 * 20 { near[i] } else { echo[i] })
            .collect();
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 30..60);
        assert!(erle > 25.0, "45-60 s: ERLE {erle:.1} dB");
    }

    /// The echo comes through another path for 30 s (another output
    /// device), earlier than the filter reaches, then through the first
    /// again: the path learned before is taken back at once instead of
    /// learned again.
    #[test]
    fn echo_path_is_taken_back() {
        let m = test_model::model();
        let n = 16000 * 70;
        let reference: Vec<f32> = talker(n, 0x7f7f).iter().map(|v| 3.0 * v).collect();
        let first = drifting_echo(&reference, |i| 4800.0 + 45e-6 * i as f64);
        let other = drifting_echo(&reference, |i| 2000.0 + 45e-6 * i as f64);
        let mic: Vec<f32> = (0..n)
            .map(|i| match i / 16000 {
                30..60 => other[i],
                _ => first[i],
            })
            .collect();
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        // `erle_db` scores the second half: 3 to 6 s after the path returns.
        let span = 16000 * 60..16000 * 66;
        let erle = erle_db(&mic[span.clone()], &out[span]);
        assert!(erle > 25.0, "63-66 s: ERLE {erle:.1} dB");
    }

    /// A Bluetooth stack resyncs from 500 ms to 200 ms while the far end
    /// plays in bursts too short for a sweep to judge the filter: the
    /// echo is found again at its new delay.
    #[test]
    fn resync_between_short_bursts_is_followed() {
        let m = test_model::model();
        let n = 16000 * 70;
        let reference: Vec<f32> = noise(n, 0x9191)
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let loud = i < 16000 * 20 || i % 16000 < 2500;
                if loud { 0.3 * v } else { 0.0 }
            })
            .collect();
        let mic = drifting_echo(&reference, |i| if i < 16000 * 30 { 8000.0 } else { 3200.0 });
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 50..70);
        assert!(erle > 25.0, "60-70 s: ERLE {erle:.1} dB");
    }

    /// An echo with no delay at all (a loopback of the output) stays within
    /// the filter's reach.
    #[test]
    fn echo_without_delay_is_cancelled() {
        let m = test_model::model();
        let n = 16000 * 20;
        let reference: Vec<f32> = noise(n, 0xa2a2).iter().map(|v| 0.3 * v).collect();
        let mic: Vec<f32> = reference.iter().map(|v| 0.5 * v).collect();
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 10..20);
        assert!(erle > 40.0, "15-20 s: ERLE {erle:.1} dB");
    }

    /// The far end talks in short bursts (0.15 s every 3 s) while the clocks
    /// drift 45 ppm earlier: sweeps with too little of it to judge correct
    /// nothing, and the read keeps the clocks' rate.
    #[test]
    fn bursty_far_end_drift_is_followed() {
        let m = test_model::model();
        let n = 16000 * 180;
        let reference: Vec<f32> = talker(n, 0xb3b3)
            .iter()
            .enumerate()
            .map(|(i, v)| if i % 48000 < 2400 { 3.0 * v } else { 0.0 })
            .collect();
        // The room's noise at -66 dBFS keeps the filter running between bursts.
        let room = noise(n, 0xb4b4);
        let mic: Vec<f32> = drifting_echo(&reference, |i| 4800.0 - 45e-6 * i as f64)
            .iter()
            .zip(&room)
            .map(|(echo, hiss)| echo + 8e-4 * hiss)
            .collect();
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 60..180);
        assert!(erle > 25.0, "60-180 s: ERLE {erle:.1} dB");
    }

    /// Wired speakers 6 ms away, then a Bluetooth device 250 ms away whose
    /// clock runs 100 ppm slow: the echo drifts earlier than where the read
    /// was locked for the short path, and is followed all the same.
    #[test]
    fn echo_moved_from_a_short_path_drifts_earlier() {
        let m = test_model::model();
        let n = 16000 * 180;
        let reference: Vec<f32> = noise(n, 0xc4c4).iter().map(|v| 0.3 * v).collect();
        let mic = drifting_echo(&reference, |i| {
            if i < 16000 * 30 {
                96.0
            } else {
                4000.0 - 100e-6 * (i - 16000 * 30) as f64
            }
        });
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let erle = erle_over(&mic, &out, 120..180);
        assert!(erle > 25.0, "150-180 s: ERLE {erle:.1} dB");
    }

    /// Noise in bursts of 100-400 ms with gaps of 50-300 ms, each burst at
    /// its own level, as syllables come: unlike [`talker`], two seeds share
    /// no rhythm, so one voice's envelope says nothing of another's.
    fn speaker(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed ^ 0x9e37_79b9;
        let mut uniform = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 9) as f32 / 8_388_608.0
        };
        let carrier = noise(n, seed);
        let mut out = vec![0.0f32; n];
        let mut i = 0;
        while i < n {
            let on = 1600 + (uniform() * 4800.0) as usize;
            let level = 0.03 + 0.12 * uniform();
            for (o, &c) in out[i..(i + on).min(n)].iter_mut().zip(&carrier[i..]) {
                *o = level * c;
            }
            i += on + 800 + (uniform() * 4000.0) as usize;
        }
        out
    }

    /// Bluetooth playout that moves the echo half a millisecond either way
    /// once a second, as measured on headphones over AAC and SBC-XQ: too fast
    /// for the linear filter, which cancels a few dB of it, while the
    /// suppressor takes the far end alone, which is most of it, down by power.
    #[test]
    fn echo_with_moving_playout_is_suppressed() {
        let m = test_model::model();
        let n = 16000 * 60;
        let reference: Vec<f32> = speaker(n, 0x5d5d).iter().map(|v| 3.0 * v).collect();
        let mic = drifting_echo(&reference, |i| {
            4800.0 + 8.0 * (std::f64::consts::TAU * i as f64 / 16000.0).sin()
        });
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        // `erle_over` scores the second half of the span: 40-60 s.
        let erle = erle_over(&mic, &out, 20..60);
        assert!(erle > 30.0, "40-60 s: ERLE {erle:.1} dB");
    }

    /// Laptop speakers by the microphone drive it past full scale: the echo
    /// clips, and its power stops following the reference's, so frames
    /// where the microphone clips while the far end plays are taken for echo
    /// alone.
    #[test]
    fn clipped_echo_is_suppressed() {
        let m = test_model::model();
        let n = 16000 * 40;
        let reference: Vec<f32> = speaker(n, 0x8a8a).iter().map(|v| 3.0 * v).collect();
        let mic: Vec<f32> = drifting_echo(&reference, |_| 4800.0)
            .iter()
            .map(|v| (40.0 * v).clamp(-1.0, 1.0))
            .collect();
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        // `erle_over` scores the second half of the span: 20-40 s.
        let erle = erle_over(&mic, &out, 0..40);
        assert!(erle > 30.0, "20-40 s: ERLE {erle:.1} dB");
    }

    /// A loud near end clipping the microphone over a weak echo keeps its
    /// voice: the clipping is not the echo's.
    #[test]
    fn clipping_talker_is_kept() {
        let m = test_model::model();
        let n = 16000 * 30;
        let reference = speaker(n, 0x8a8a);
        let echo = drifting_echo(&reference, |_| 960.0);
        let voice = talker(n, 0x5b5b);
        let mic: Vec<f32> = (0..n)
            .map(|i| {
                let near = if i >= n / 2 { 20.0 * voice[i] } else { 0.0 };
                (0.05 * echo[i] + near).clamp(-1.0, 1.0)
            })
            .collect();
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let span = n / 2..n;
        let level = |x: &[f32]| {
            x[span.clone()]
                .iter()
                .map(|v| f64::from(v * v))
                .sum::<f64>()
        };
        let kept = 10.0 * (level(&out) / level(&mic)).log10();
        assert!(kept > -6.0, "a clipping talker changed {kept:.1} dB");
    }

    /// Clipping is a converter held at one limit, two samples in a row; a
    /// loud whole waveform that touches 0.96, a lone full-scale sample or a
    /// swing from one rail to the other is not.
    #[test]
    fn clips_finds_held_full_scale() {
        let sine: Vec<f32> = (0..480)
            .map(|i| 0.96 * (std::f32::consts::TAU * i as f32 / 48.0).sin())
            .collect();
        assert_eq!(clips(0.0, &sine).count(), 0);
        assert_eq!(clips(0.0, &[0.2, 1.0, 0.3, -1.0, 0.1]).count(), 0);
        assert_eq!(clips(0.0, &[0.9995, -0.9995, 1.0, -1.0]).count(), 0);
        assert_eq!(
            clips(0.0, &[0.2, 1.0, 1.0, 0.4, -0.9995, -1.0]).collect::<Vec<_>>(),
            [2, 5]
        );
        // The pair across a buffer's start counts.
        assert_eq!(clips(1.0, &[1.0, 0.2]).collect::<Vec<_>>(), [0]);
    }

    /// After 2 s of a muted microphone the network rests and the output is
    /// silence; a second after the voice returns the output is within 30 dB
    /// of a streamer that never rested, the far end playing throughout.
    #[test]
    fn network_rests_while_muted() {
        let m = test_model::model();
        // 3 s in whole hops, so no hop mixes the muted part with the voice.
        let n = Streamer::HOP * 188;
        let (echo, reference) = echo_only(2 * n, 0x3131);
        let mut mic = vec![0.0f32; n];
        mic.extend((n..2 * n).map(|i| echo[i] + 0.1 * (i as f32 * 0.05).sin()));
        let run = |rest: bool| -> Vec<f32> {
            let mut s = Streamer::new(&m).unwrap();
            let mut out = Vec::new();
            for (mic, reference) in mic.as_chunks().0.iter().zip(reference.as_chunks().0) {
                if !rest {
                    s.silent_hops = 0;
                }
                out.extend(s.process_hop(&m, mic, reference));
            }
            out
        };
        let (rested, awake) = (run(true), run(false));
        // 2 s, then the two hops the last inferred frame overlaps.
        let resting = 16000 * 2 + 2 * Streamer::HOP;
        assert!(rested[resting..n].iter().all(|&v| v == 0.0));
        let tail = 2 * n - 16000 * 2..;
        let error: f32 = rested[tail.clone()]
            .iter()
            .zip(&awake[tail.clone()])
            .map(|(x, y)| (x - y) * (x - y))
            .sum();
        let power: f32 = awake[tail].iter().map(|y| y * y).sum();
        assert!(
            power > 0.0 && error < 1e-3 * power,
            "error {error} power {power}"
        );
    }

    /// A microphone muted for 5 s while the far end plays keeps the echo
    /// path it learned: the first second after unmuting is cancelled.
    #[test]
    fn unmute_keeps_the_echo_path() {
        let m = test_model::model();
        let k = 16000;
        // The delay locks after 3.5 s; the mute starts after it.
        let (echo, reference) = echo_only(k * 12, 9);
        let mut mic = echo.clone();
        mic[6 * k..11 * k].fill(0.0);
        let out = run_aec_stream(&m, &mic, &reference).unwrap();
        let after = 11 * k..12 * k;
        let me: f64 = echo[after.clone()]
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum();
        let oe: f64 = out[after].iter().map(|&v| f64::from(v).powi(2)).sum();
        let erle = 10.0 * (me / (oe + 1e-12)).log10();
        assert!(erle > 30.0, "echo after unmuting, ERLE {erle:.1} dB");
    }

    #[test]
    fn fault_resets_to_the_fresh_state() {
        let m = test_model::model();
        let (mic, reference) = echo_only(Streamer::HOP * 40, 0x77);
        let hops = |s: &mut Streamer| -> Vec<[f32; Streamer::HOP]> {
            mic.as_chunks()
                .0
                .iter()
                .zip(reference.as_chunks().0)
                .map(|(m_, r)| s.process_hop(&m, m_, r))
                .collect()
        };
        let poison = [f32::NAN; Streamer::HOP];
        let quiet = [0.0; Streamer::HOP];
        // Poisoned while running, and while resting on silence.
        for rest in [0, SILENCE_SKIP_AFTER + 1] {
            let mut faulted = Streamer::new(&m).unwrap();
            hops(&mut faulted);
            for _ in 0..rest {
                faulted.process_hop(&m, &quiet, &quiet);
            }
            assert_eq!(
                faulted.process_hop(&m, &poison, &poison),
                [0.0; Streamer::HOP]
            );
            let after = hops(&mut faulted);
            assert_eq!(after, hops(&mut Streamer::new(&m).unwrap()), "rest {rest}");
        }
    }

    fn schema_of(w: &Gguf) -> String {
        let mut names = w.tensor_names();
        names.sort_unstable();
        names
            .into_iter()
            .map(|name| {
                let dims: Vec<String> = w
                    .tensor(name)
                    .unwrap()
                    .1
                    .iter()
                    .map(usize::to_string)
                    .collect();
                format!("{name} {}\n", dims.join(","))
            })
            .collect()
    }

    #[test]
    fn schema_lists_the_shipped_model() {
        let generated = schema_of(&Gguf::load(&test_model::model_path()).unwrap());
        assert!(
            generated == SCHEMA,
            "src/gtcrn_aec_schema.txt is out of date; replace it with:\n{generated}"
        );
    }

    fn schema_map() -> std::collections::HashMap<String, Vec<usize>> {
        SCHEMA
            .lines()
            .map(|l| {
                let (name, dims) = l.split_once(' ').unwrap();
                (
                    name.to_string(),
                    dims.split(',').map(|d| d.parse().unwrap()).collect(),
                )
            })
            .collect()
    }

    #[test]
    fn missing_tensor_fails_to_load() {
        let mut map = schema_map();
        map.remove("stft.wcos");
        let err = validate_schema(|n| map.get(n).cloned()).unwrap_err();
        assert!(err.contains("missing tensor stft.wcos"), "{err}");
    }

    #[test]
    fn misshaped_tensor_fails_to_load() {
        let mut map = schema_map();
        map.insert("stft.wcos".into(), vec![1, 2]);
        let err = validate_schema(|n| map.get(n).cloned()).unwrap_err();
        assert!(
            err.contains("stft.wcos") && err.contains("expected"),
            "{err}"
        );
    }

    /// The model file with the two dims of `erb.bm` swapped keeps its bytes and
    /// element counts, so the GGUF reader accepts it and only the schema can refuse.
    #[test]
    fn reshaped_tensor_fails_model_load() {
        let mut bytes = std::fs::read(test_model::model_path()).unwrap();
        // A tensor record: the name as a length-prefixed string, the rank, the dims.
        let name = b"erb.bm";
        let mut record = (name.len() as u64).to_le_bytes().to_vec();
        record.extend(name);
        record.extend(2u32.to_le_bytes());
        let dims = bytes
            .windows(record.len())
            .position(|window| window == record)
            .expect("erb.bm record")
            + record.len();
        let (first, second) = bytes[dims..dims + 16].split_at_mut(8);
        first.swap_with_slice(second);
        let path = std::env::temp_dir().join(format!(
            "gtcrn-aec-reshaped-tensor-{}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let loaded = Model::load(path.to_str().unwrap());
        std::fs::remove_file(&path).unwrap();
        let error = loaded.err().expect("a model with a reshaped tensor loaded");
        assert!(error.contains("erb.bm"), "{error}");
    }

    #[test]
    fn semantically_wrong_model_fails_to_load() {
        let mut geometry = Geometry {
            n_fft: 512,
            hop: 256,
            n_freq: 257,
            is_aec: true,
        };
        assert!(validate_geometry(&geometry).is_ok());
        geometry.hop = 128;
        assert!(validate_geometry(&geometry).is_err());
        geometry.hop = 256;
        geometry.is_aec = false;
        assert!(validate_geometry(&geometry).is_err());
    }
}
