//! Keeps the voice of a recording: raw f32 little-endian 48 kHz mono on stdin,
//! the voice, same length, on stdout, streamed as it is read.
//!
//! ffmpeg -i in.m4a -ar 48000 -ac 1 -f f32le - |
//!     voice-isolator-enhance | ffmpeg -f f32le -ar 48000 -i - out.flac
use std::ffi::OsString;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage: voice-isolator-enhance [--model FILE] [--lookahead MS] [--threads N] [--pause] [--vulkan] < f32le > f32le
       voice-isolator-enhance --vulkan-device

  --model FILE    denoiser_realtime.safetensors of inworld/voice-isolator, or its bundle
                  (default: $VOICE_ISOLATOR_NATIVE_MODEL, else the installed bundle)
  --lookahead MS  0, 20 or 40 (default: 20)
  --threads N     1 to 32 (default: one per core of the fastest kind, at most 8)
  --pause         rest the network while a voice detector hears no speech
  --vulkan        run the network on the GPU, on one thread
  --vulkan-device print the GPU --vulkan runs on; without one, say why and exit 1";

/// The largest sample taken for audio; one near `f32`'s own limit overflows the
/// spectrum.
const MAX_SAMPLE: f32 = 1e10;

/// Samples read at once: one second.
const CHUNK: usize = voice_isolator::SAMPLE_RATE;

enum Work {
    NameDevice,
    Enhance(Options),
}

struct Options {
    model: PathBuf,
    /// An index into [`voice_isolator::LOOKAHEADS`].
    lookahead: usize,
    threads: usize,
    pauses: bool,
    vulkan: bool,
}

fn parse(args: &mut impl Iterator<Item = OsString>) -> Result<Option<Work>, String> {
    let (mut model, mut threads) = (None, None);
    let (mut lookahead, mut pauses, mut vulkan) = (1, false, false);
    let (mut options, mut name_device) = (0, false);
    while let Some(arg) = args.next() {
        options += 1;
        match arg.to_str() {
            Some("-h" | "--help") => return Ok(None),
            Some("--vulkan-device") => name_device = true,
            Some("--vulkan") => vulkan = true,
            Some("--model") => model = Some(ops::args::value(args, "--model")?.into()),
            Some("--lookahead") => {
                let ms = ops::args::value(args, "--lookahead")?;
                lookahead = voice_isolator::LOOKAHEADS
                    .iter()
                    .position(|&frames| ms == (frames * 10).to_string().as_str())
                    .ok_or_else(|| format!("--lookahead must be 0, 20 or 40, not {ms:?}"))?;
            }
            Some("--threads") => threads = Some(ops::args::number(args, "--threads", 1..=32)?),
            Some("--pause") => pauses = true,
            _ => return Err(format!("unknown argument {arg:?}")),
        }
    }
    if name_device {
        return if options == 1 {
            Ok(Some(Work::NameDevice))
        } else {
            Err("--vulkan-device takes no other argument".into())
        };
    }
    if vulkan && threads.is_some() {
        return Err("--threads does not apply to --vulkan".into());
    }
    Ok(Some(Work::Enhance(Options {
        model: model.unwrap_or_else(voice_isolator::default_model),
        lookahead,
        threads: threads.unwrap_or_else(|| ops::cpus::by_speed().1.clamp(1, 8)),
        pauses,
        vulkan,
    })))
}

fn run(work: Work) -> Result<(), String> {
    match work {
        Work::NameDevice => {
            println!("{}", voice_isolator::vulkan_device()?);
            Ok(())
        }
        Work::Enhance(options) => enhance(&options),
    }
}

fn enhance(options: &Options) -> Result<(), String> {
    let model = if options.vulkan {
        voice_isolator::Model::load_vulkan(&options.model)?
    } else {
        voice_isolator::Model::load(&options.model)?
    };
    let mut stream = voice_isolator::Stream::new(
        &model,
        options.lookahead,
        voice_isolator::MAX_FRAMES,
        options.threads,
    )?;
    stream.set_pauses(options.pauses);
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
                if !v.is_finite() || v.abs() > MAX_SAMPLE {
                    return Err(format!("stdin holds the sample {v:e}, which is no audio"));
                }
                samples.push(v);
            }
            bytes.copy_within(whole..filled, 0);
            filled -= whole;
            stream.push(&model, &samples, &mut out);
            check_gpu(&stream)?;
            write(&mut out)?;
        }
        if n == 0 {
            if filled != 0 {
                return Err("stdin ends inside a sample".into());
            }
            stream.flush(&model, &mut out);
            check_gpu(&stream)?;
            write(&mut out)?;
            break;
        }
    }
    std::io::stdout()
        .lock()
        .flush()
        .map_err(|e| format!("stdout: {e}"))
}

/// The stream passes the input dry once its GPU failed, which keeps a call alive
/// but would leave a recording half cleaned.
fn check_gpu(stream: &voice_isolator::Stream) -> Result<(), String> {
    if stream.failed() {
        return Err("the GPU failed, so the rest of the recording is not written".into());
    }
    Ok(())
}

fn main() -> ExitCode {
    ops::args::run("voice-isolator-enhance", USAGE, parse, run)
}
