//! Splits a recording into a track per known speaker and tells when each talks:
//! raw f32 little-endian 16 kHz mono on stdin, a voice sample of each speaker.
//!
//! ffmpeg -i meeting.m4a -ar 16000 -ac 1 -f f32le - |
//!     voxlock-diarize --voice ana=ana.f32 --voice rui=rui.f32 --out tracks
use std::ffi::OsString;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage: voxlock-diarize --voice NAME=FILE... --out DIR [--model FILE] [--threads N] < f32le

  --voice NAME=FILE  3 to 30 s of the speaker alone, raw f32le 16 kHz mono;
                     once per speaker
  --out DIR          gets NAME.f32 per speaker, the recording's length, and
                     turns.tsv: NAME, start and end in seconds of each turn
  --model FILE       model.safetensors of arbazsiddiqui/voxlock, or its bundle
                     (default: $VOXLOCK_NATIVE_MODEL, else the installed bundle)
  --threads N        1 to 32 (default: one per core of the fastest kind, at most 8)";

struct Options {
    model: PathBuf,
    /// Each speaker's name and voice file.
    voices: Vec<(String, PathBuf)>,
    out: PathBuf,
    threads: usize,
}

fn parse(args: &mut impl Iterator<Item = OsString>) -> Result<Option<Options>, String> {
    let (mut model, mut out, mut threads) = (None, None, None);
    let mut voices: Vec<(String, PathBuf)> = Vec::new();
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => return Ok(None),
            Some("--model") => model = Some(ops::args::value(args, "--model")?.into()),
            Some("--out") => out = Some(ops::args::value(args, "--out")?.into()),
            Some("--voice") => {
                let v = ops::args::value(args, "--voice")?;
                let v = v.to_str().ok_or("--voice is not valid UTF-8")?;
                let (name, file) = v
                    .split_once('=')
                    .ok_or_else(|| format!("--voice takes NAME=FILE, not {v:?}"))?;
                let valid = !name.is_empty()
                    && name
                        .chars()
                        .all(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.'))
                    && !name.starts_with('.');
                if !valid || voices.iter().any(|(n, _)| n == name) {
                    return Err(format!("--voice: {name:?} is not a new plain name"));
                }
                voices.push((name.to_owned(), PathBuf::from(file)));
            }
            Some("--threads") => threads = Some(ops::args::number(args, "--threads", 1..=32)?),
            _ => return Err(format!("unknown argument {arg:?}")),
        }
    }
    let out = out.ok_or("--out is required")?;
    if voices.is_empty() {
        return Err("at least one --voice is required".into());
    }
    Ok(Some(Options {
        model: model.unwrap_or_else(voxlock::default_model),
        voices,
        out,
        threads: threads.unwrap_or_else(voxlock::default_threads),
    }))
}

fn diarize(options: Options) -> Result<(), String> {
    let Options {
        model,
        voices,
        out,
        threads,
    } = options;
    let samples = voices
        .iter()
        .map(|(_, file)| voxlock::read_voice(file))
        .collect::<Result<Vec<_>, _>>()?;
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let audio = voxlock::read_f32le(std::io::stdin().lock(), usize::MAX)
        .map_err(|e| format!("stdin: {e}"))?;
    if audio.is_empty() {
        return Err("stdin holds no audio".into());
    }
    let model = voxlock::Model::load_with_embeddings(&model)?;
    let enrolled = samples
        .iter()
        .zip(&voices)
        .map(|(s, (name, _))| model.enroll(s).map_err(|e| format!("{name}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    // Opened before the long work, so that a folder that takes no files fails first.
    let create = |name: &str| {
        let path = out.join(name);
        match File::options()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
        {
            Ok(file) => Ok((path, file)),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    };
    let track_files = voices
        .iter()
        .map(|(name, _)| create(&format!("{name}.f32")))
        .collect::<Result<Vec<_>, _>>()?;
    let table_file = create("turns.tsv")?;
    let refs: Vec<&[f32]> = samples.iter().map(Vec::as_slice).collect();
    let d = voxlock::diarize::diarize(&model, &enrolled, &refs, &audio, threads)?;
    let write = |(path, mut file): (PathBuf, File), bytes: &[u8]| {
        file.set_len(0)
            .and_then(|()| file.write_all(bytes))
            .map_err(|e| format!("{}: {e}", path.display()))
    };
    let mut turns = Vec::new();
    // The last frame may reach past the end.
    let secs = |g: usize| (g * voxlock::diarize::FRAME).min(audio.len()) as f64 / 16000.0;
    let found = track_files.into_iter().zip(d.tracks.iter().zip(&d.talks));
    for ((name, _), (file, (track, talks))) in voices.iter().zip(found) {
        let bytes: Vec<u8> = track.iter().flat_map(|v| v.to_le_bytes()).collect();
        write(file, &bytes)?;
        let mut g = 0;
        while g < talks.len() {
            if !talks[g] {
                g += 1;
                continue;
            }
            let start = g;
            while g < talks.len() && talks[g] {
                g += 1;
            }
            turns.push((secs(start), secs(g), name.as_str()));
        }
    }
    turns.sort_by(|a, b| a.0.total_cmp(&b.0));
    let table: String = turns
        .iter()
        .map(|(a, b, name)| format!("{name}\t{a:.2}\t{b:.2}\n"))
        .collect();
    write(table_file, table.as_bytes())
}

fn main() -> ExitCode {
    ops::args::run("voxlock-diarize", USAGE, parse, diarize)
}
