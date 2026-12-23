//! Enhances a whole recording on several threads: raw f32 little-endian 48 kHz
//! interleaved frames on stdin, the same frames enhanced and aligned on stdout.
//!
//! ffmpeg -i in.m4a -ar 48000 -f f32le - | dpdfnet-enhance --channels 2 |
//!     ffmpeg -f f32le -ar 48000 -ac 2 -i - out.flac
use dpdfnet_native::{Bundle, offline};
use std::{
    ffi::OsString, fmt::Display, io::IsTerminal, ops::RangeInclusive, process::ExitCode,
    str::FromStr,
};

const USAGE: &str = "\
usage: dpdfnet-enhance [--channels N] [--threads N] [--attenuation DB] [--speech-only]
                       [--voice-sensitivity N] < f32le > f32le

  --channels N      interleaved channels, 1-64 (default 1)
  --threads N       stage threads, 1-256 (default: cores of the fastest kind)
  --attenuation DB  0 keeps the input, 100 removes all noise (default 100)
  --speech-only     silence what the voice detector does not hear as speech,
                    to find the pauses between words
  --voice-sensitivity N
                    with --speech-only, 1-5: 1 keeps the faintest voice,
                    5 only a clear one (default 3)

The model is read from $DPDFNET_NATIVE_MODEL, else the installed bundle.";

struct Options {
    channels: usize,
    threads: usize,
    attenuation: f32,
    /// The voice sensitivity level, with `--speech-only`.
    speech_only: Option<u8>,
}

/// The value after `name`, within `range`.
fn value<T: FromStr + PartialOrd + Display>(
    args: &mut impl Iterator<Item = OsString>,
    name: &str,
    range: RangeInclusive<T>,
) -> Result<T, String> {
    let value = args.next().ok_or_else(|| format!("{name} needs a value"))?;
    value
        .to_str()
        .and_then(|v| v.parse().ok())
        .filter(|v| range.contains(v))
        .ok_or_else(|| {
            let (start, end) = range.into_inner();
            format!("{name} must be {start} to {end}, not {value:?}")
        })
}

/// The options, `None` for `--help`, or a usage error.
fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Option<Options>, String> {
    let mut channels = 1;
    let mut threads = None;
    let mut attenuation = 100.0;
    let mut speech_only = false;
    let mut sensitivity = None;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => return Ok(None),
            Some("--channels") => channels = value(&mut args, "--channels", 1..=64)?,
            Some("--threads") => threads = Some(value(&mut args, "--threads", 1..=256)?),
            Some("--attenuation") => {
                attenuation = value(&mut args, "--attenuation", 0.0..=100.0)?;
            }
            Some("--speech-only") => speech_only = true,
            Some("--voice-sensitivity") => {
                sensitivity = Some(value(&mut args, "--voice-sensitivity", 1..=5)?);
            }
            _ => return Err(format!("unknown argument {arg:?}")),
        }
    }
    if sensitivity.is_some() && !speech_only {
        return Err("--voice-sensitivity needs --speech-only".into());
    }
    Ok(Some(Options {
        channels,
        threads: threads.unwrap_or_else(offline::default_threads),
        attenuation,
        speech_only: speech_only.then_some(sensitivity.unwrap_or(3)),
    }))
}

fn main() -> ExitCode {
    let options = match parse(std::env::args_os().skip(1)) {
        Ok(Some(options)) => options,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(message) => {
            eprintln!("dpdfnet-enhance: {message}\nTry 'dpdfnet-enhance --help'.");
            // The conventional status for a usage error.
            return ExitCode::from(2);
        }
    };
    let stdout = std::io::stdout().lock();
    if stdout.is_terminal() {
        eprintln!(
            "dpdfnet-enhance: refusing to write raw f32 samples to a terminal; redirect stdout"
        );
        return ExitCode::from(2);
    }
    let result = Bundle::open(Bundle::default_dir()).and_then(|bundle| {
        offline::enhance(
            &bundle,
            std::io::stdin(),
            stdout,
            options.channels,
            options.threads,
            options.attenuation,
            options.speech_only,
        )
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dpdfnet-enhance: {e}");
            ExitCode::FAILURE
        }
    }
}
