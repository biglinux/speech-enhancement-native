//! Keeps one speaker from a whole call: raw f32 little-endian 16 kHz mono on
//! stdin, the isolated speaker, same length, on stdout.
//!
//! ffmpeg -i call.m4a -ar 16000 -ac 1 -f f32le - |
//!     voxlock-isolate --model model.safetensors | ffmpeg -f f32le -ar 16000 -i - out.flac
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage: voxlock-isolate --model FILE [--voice FILE] [--threads N] < f32le > f32le

  --model FILE  model.safetensors of arbazsiddiqui/voxlock
  --voice FILE  at least 3 s of the speaker, raw f32le 16 kHz mono
                (default: the loudest 3 s in the first 15 s of the call)
  --threads N   1 to 32 (default: one per core of the fastest kind, at most 8)";

fn read_f32(mut r: impl Read, what: &str) -> Result<Vec<f32>, String> {
    let mut bytes = Vec::new();
    r.read_to_end(&mut bytes)
        .map_err(|e| format!("{what}: {e}"))?;
    let (samples, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(format!(
            "{what}: length is not a whole number of f32 samples"
        ));
    }
    Ok(samples.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

fn run() -> Result<(), String> {
    let mut model = None;
    let mut voice = None;
    let mut threads = voxlock::default_threads();
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => {
                println!("{USAGE}");
                return Ok(());
            }
            Some("--model") => model = args.next().map(PathBuf::from),
            Some("--voice") => voice = args.next().map(PathBuf::from),
            Some("--threads") => {
                threads = args
                    .next()
                    .and_then(|v| v.to_str()?.parse().ok())
                    .filter(|n| (1..=32).contains(n))
                    .ok_or_else(|| format!("--threads takes 1 to 32\n{USAGE}"))?;
            }
            _ => return Err(format!("unknown argument {arg:?}\n{USAGE}")),
        }
    }
    let model = model.ok_or_else(|| format!("--model is required\n{USAGE}"))?;
    let call = read_f32(std::io::stdin().lock(), "stdin")?;
    let sample = match &voice {
        Some(path) => read_f32(
            std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?,
            &path.display().to_string(),
        )?,
        None if call.len() < voxlock::VOICE_LEN => {
            return Err(
                "the call is shorter than 3 s, too short for a voice sample; pass --voice".into(),
            );
        }
        None => voxlock::loud_sample(&call, 15).to_vec(),
    };
    let model = voxlock::Model::load(&model)?;
    let voice = model.enroll(&sample)?;
    let out = voxlock::isolate(&model, &voice, &call, threads)?;
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut stdout = std::io::stdout().lock();
    stdout
        .write_all(&bytes)
        .and_then(|()| stdout.flush())
        .map_err(|e| format!("stdout: {e}"))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("voxlock-isolate: {e}");
            ExitCode::FAILURE
        }
    }
}
