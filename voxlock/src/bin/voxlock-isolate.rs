//! Keeps one speaker from a whole call: raw f32 little-endian 16 kHz mono on
//! stdin, the isolated speaker, same length, on stdout.
//!
//! ffmpeg -i call.m4a -ar 16000 -ac 1 -f f32le - |
//!     voxlock-isolate | ffmpeg -f f32le -ar 16000 -i - out.flac
use std::ffi::OsString;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage: voxlock-isolate [--model FILE] [--voice FILE] [--threads N] < f32le > f32le

  --model FILE  model.safetensors of arbazsiddiqui/voxlock, or its bundle
                (default: $VOXLOCK_NATIVE_MODEL, else the installed bundle)
  --voice FILE  3 to 30 s of the speaker, raw f32le 16 kHz mono
                (default: the loudest 3 s in the first 15 s of the call)
  --threads N   1 to 32 (default: one per core of the fastest kind, at most 8)";

struct Options {
    model: PathBuf,
    voice: Option<PathBuf>,
    threads: usize,
}

fn parse(args: &mut impl Iterator<Item = OsString>) -> Result<Option<Options>, String> {
    let (mut model, mut voice, mut threads) = (None, None, None);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => return Ok(None),
            Some("--model") => model = Some(ops::args::value(args, "--model")?.into()),
            Some("--voice") => voice = Some(ops::args::value(args, "--voice")?.into()),
            Some("--threads") => threads = Some(ops::args::number(args, "--threads", 1..=32)?),
            _ => return Err(format!("unknown argument {arg:?}")),
        }
    }
    Ok(Some(Options {
        model: model.unwrap_or_else(voxlock::default_model),
        voice,
        threads: threads.unwrap_or_else(voxlock::default_threads),
    }))
}

fn isolate(options: Options) -> Result<(), String> {
    let voice = options
        .voice
        .as_deref()
        .map(voxlock::read_voice)
        .transpose()?;
    let call = voxlock::read_f32le(std::io::stdin().lock(), usize::MAX)
        .map_err(|e| format!("stdin: {e}"))?;
    voxlock::check_samples("the call", &call)?;
    let sample = match &voice {
        Some(voice) => voice,
        None if call.len() < voxlock::VOICE_LEN => {
            return Err(
                "the call is shorter than 3 s, too short for a voice sample; pass --voice".into(),
            );
        }
        None => voxlock::loud_sample(&call, 15),
    };
    let model = voxlock::Model::load(&options.model)?;
    let voice = model.enroll(sample)?;
    let out = voxlock::isolate(&model, &voice, &call, options.threads)?;
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut stdout = std::io::stdout().lock();
    stdout
        .write_all(&bytes)
        .and_then(|()| stdout.flush())
        .map_err(|e| format!("stdout: {e}"))
}

fn main() -> ExitCode {
    ops::args::run("voxlock-isolate", USAGE, parse, isolate)
}
