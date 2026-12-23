//! Runs VoxLock over the sounds of `tools/presence_sounds.py` for
//! `tools/score_presence.py`, on one thread and five frames a call as the plugin does,
//! so that `perf stat` over two modes compares their cost.
//!
//!     cargo run --release -p voxlock --example presence -- MODE SOUND...
//!
//! SOUND is a `.mix` file with its `.enr` beside it, and the output goes to its name
//! with MODE as the extension: `whole` runs the whole network, `rest` rests it while
//! the speaker is absent, and `keep` keeps [`KEPT`] of the original with their voice.
//! Each line of stdout is a sound, its frames past the detector and all of them.

use std::error::Error;
use std::f32::consts::TAU;
use std::fs::File;
use std::path::Path;
use voxlock::{HOP, Model, N_FFT, Separator, default_model, read_f32le};

const FRAMES: usize = 5;
/// The output is linear in the share, so the scorer derives any other from this one.
const KEPT: f32 = 0.35;

fn read(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    Ok(read_f32le(File::open(path)?, usize::MAX)?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let mode = args.next().ok_or("MODE is required")?;
    let (rests, kept) = match mode.to_str() {
        Some("whole") => (false, 0.0),
        Some("rest") => (true, 0.0),
        Some("keep") => (false, KEPT),
        _ => return Err("MODE is whole, rest or keep".into()),
    };
    let model = Model::load(&default_model())?;
    let hann: Vec<f32> = (0..N_FFT)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / N_FFT as f32).cos())
        .collect();
    for sound in args {
        let sound = Path::new(&sound);
        let voice = model.enroll(&read(&sound.with_extension("enr"))?)?;
        let mix = read(sound)?;
        let mut wav = vec![0.0; N_FFT / 2];
        wav.extend_from_slice(&mix);
        wav.resize(mix.len() + N_FFT, 0.0);
        let mut separator = Separator::with_threads(&model, 1);
        separator.rest_absent(rests);
        separator.keep_original(kept);

        let (mut sum, mut windows) = (vec![0.0f32; wav.len()], vec![0.0f32; wav.len()]);
        let mut out = [0.0; FRAMES * N_FFT];
        let frames = 1 + (wav.len() - N_FFT) / HOP;
        let mut past = 0;
        for first in (0..frames).step_by(FRAMES) {
            let out = &mut out[..FRAMES.min(frames - first) * N_FFT];
            let at = first * HOP;
            let heard = &wav[at..at + out.len() / N_FFT * HOP - HOP + N_FFT];
            past += separator.frames(&model, &voice, heard, out);
            for (t, frame) in out.as_chunks::<N_FFT>().0.iter().enumerate() {
                for (i, (y, h)) in frame.iter().zip(&hann).enumerate() {
                    sum[at + t * HOP + i] += y;
                    windows[at + t * HOP + i] += h * h;
                }
            }
        }
        // The network returns the speaker inverted, at twice the input's level.
        let voice: Vec<u8> = (N_FFT / 2..N_FFT / 2 + mix.len())
            .flat_map(|i| (sum[i] / windows[i].max(1e-9) * -0.5).to_le_bytes())
            .collect();
        std::fs::write(sound.with_extension(&mode), voice)?;
        println!("{} {past} {frames}", sound.display());
    }
    Ok(())
}
