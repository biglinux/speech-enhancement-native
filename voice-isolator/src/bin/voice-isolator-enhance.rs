//! Keeps the voice of a recording: raw f32 little-endian 48 kHz mono on stdin,
//! the voice, same length, on stdout, streamed as it is read.
//!
//! ffmpeg -i in.m4a -ar 48000 -ac 1 -f f32le - |
//!     voice-isolator-enhance --model model.safetensors | ffmpeg -f f32le -ar 48000 -i - out.flac
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage: voice-isolator-enhance --model FILE [--lookahead MS] [--threads N] [--pause] [--vulkan] < f32le > f32le
       voice-isolator-enhance --vulkan-device

  --model FILE    denoiser_realtime.safetensors of inworld/voice-isolator, or its bundle
  --lookahead MS  0, 20 or 40 (default: 20)
  --threads N     1 to 32 (default: one per core of the fastest kind, at most 8)
  --pause         rest the network while a voice detector hears no speech
  --vulkan        run the network on the GPU, on one thread
  --vulkan-device print the GPU --vulkan runs on; without one, say why and exit 1";

/// Samples read at once: one second.
const CHUNK: usize = voice_isolator::SAMPLE_RATE;

fn run() -> Result<(), String> {
    let mut model = None;
    let mut vulkan = false;
    let mut lookahead = 1;
    let mut pauses = false;
    let mut threads = ops::cpus::by_speed().1.clamp(1, 8);
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => {
                println!("{USAGE}");
                return Ok(());
            }
            Some("--vulkan-device") => {
                println!("{}", voice_isolator::vulkan_device()?);
                return Ok(());
            }
            Some("--vulkan") => vulkan = true,
            Some("--model") => model = args.next().map(PathBuf::from),
            Some("--lookahead") => {
                let ms = args.next().and_then(|v| v.to_str()?.parse::<usize>().ok());
                lookahead = voice_isolator::LOOKAHEADS
                    .iter()
                    .position(|&frames| Some(frames * 10) == ms)
                    .ok_or_else(|| format!("--lookahead takes 0, 20 or 40\n{USAGE}"))?;
            }
            Some("--threads") => {
                threads = args
                    .next()
                    .and_then(|v| v.to_str()?.parse().ok())
                    .filter(|n| (1..=32).contains(n))
                    .ok_or_else(|| format!("--threads takes 1 to 32\n{USAGE}"))?;
            }
            Some("--pause") => pauses = true,
            _ => return Err(format!("unknown argument {arg:?}\n{USAGE}")),
        }
    }
    let model = model.ok_or_else(|| format!("--model is required\n{USAGE}"))?;
    let model = if vulkan {
        voice_isolator::Model::load_vulkan(&model)?
    } else {
        voice_isolator::Model::load(&model)?
    };
    let mut stream =
        voice_isolator::Stream::new(&model, lookahead, voice_isolator::MAX_FRAMES, threads)?;
    stream.set_pauses(pauses);
    let mut stdin = std::io::stdin().lock();
    let mut stdout = std::io::stdout().lock();
    let mut bytes = vec![0u8; 4 * CHUNK];
    let mut filled = 0;
    let mut samples = Vec::with_capacity(CHUNK);
    let mut out = Vec::with_capacity(2 * CHUNK);
    let mut write = |out: &mut Vec<f32>| -> Result<(), String> {
        let raw: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        out.clear();
        stdout.write_all(&raw).map_err(|e| format!("stdout: {e}"))
    };
    loop {
        let n = stdin
            .read(&mut bytes[filled..])
            .map_err(|e| format!("stdin: {e}"))?;
        filled += n;
        let whole = filled / 4 * 4;
        if n == 0 || whole == bytes.len() {
            samples.clear();
            for b in bytes[..whole].as_chunks::<4>().0 {
                let v = f32::from_le_bytes(*b);
                if !v.is_finite() {
                    return Err("stdin holds a non-finite sample".into());
                }
                samples.push(v);
            }
            bytes.copy_within(whole..filled, 0);
            filled -= whole;
            stream.push(&model, &samples, &mut out);
            write(&mut out)?;
        }
        if n == 0 {
            if filled != 0 {
                return Err("stdin ends inside a sample".into());
            }
            stream.flush(&model, &mut out);
            write(&mut out)?;
            break;
        }
    }
    std::io::stdout()
        .lock()
        .flush()
        .map_err(|e| format!("stdout: {e}"))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("voice-isolator-enhance: {e}");
            ExitCode::FAILURE
        }
    }
}
