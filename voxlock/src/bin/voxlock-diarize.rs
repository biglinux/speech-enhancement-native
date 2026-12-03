//! Splits a recording into a track per known speaker and tells when each talks:
//! raw f32 little-endian 16 kHz mono on stdin, a voice sample of each speaker.
//!
//! ffmpeg -i meeting.m4a -ar 16000 -ac 1 -f f32le - |
//!     voxlock-diarize --model model.safetensors --voice ana=ana.f32 --voice rui=rui.f32 --out tracks
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "\
usage: voxlock-diarize --model FILE --voice NAME=FILE... --out DIR [--threads N] < f32le

  --model FILE       model.safetensors of arbazsiddiqui/voxlock, or its bundle
  --voice NAME=FILE  at least 3 s of the speaker alone, raw f32le 16 kHz mono;
                     once per speaker
  --out DIR          gets NAME.f32 per speaker, the recording's length, and
                     turns.tsv: NAME, start and end in seconds of each turn
  --threads N        1 to 32 (default: one per core of the fastest kind, at most 8)";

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
    let (mut model, mut out) = (None, None);
    let mut voices: Vec<(String, PathBuf)> = Vec::new();
    let mut threads = voxlock::default_threads();
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => {
                println!("{USAGE}");
                return Ok(());
            }
            Some("--model") => model = args.next().map(PathBuf::from),
            Some("--out") => out = args.next().map(PathBuf::from),
            Some("--voice") => {
                let v = args
                    .next()
                    .ok_or_else(|| format!("--voice needs NAME=FILE\n{USAGE}"))?;
                let v = v.to_str().ok_or("--voice is not valid UTF-8")?;
                let (name, file) = v
                    .split_once('=')
                    .ok_or_else(|| format!("--voice takes NAME=FILE, got {v:?}"))?;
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
    let out = out.ok_or_else(|| format!("--out is required\n{USAGE}"))?;
    if voices.is_empty() {
        return Err(format!("at least one --voice is required\n{USAGE}"));
    }
    let samples = voices
        .iter()
        .map(|(_, f)| {
            std::fs::File::open(f)
                .map_err(|e| format!("{}: {e}", f.display()))
                .and_then(|r| read_f32(r, &f.display().to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let audio = read_f32(std::io::stdin().lock(), "stdin")?;
    if !audio.iter().all(|v| v.is_finite()) {
        return Err("the recording holds a non-finite sample".into());
    }
    let model = voxlock::Model::load_with_embeddings(&model)?;
    let enrolled = samples
        .iter()
        .zip(&voices)
        .map(|(s, (name, _))| model.enroll(s).map_err(|e| format!("{name}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let refs: Vec<&[f32]> = samples.iter().map(Vec::as_slice).collect();
    let d = voxlock::diarize::diarize(&model, &enrolled, &refs, &audio, threads)?;
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let write = |path: &Path, bytes: &[u8]| {
        std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
    };
    let mut turns = Vec::new();
    let secs = |g: usize| (g * voxlock::diarize::FRAME) as f64 / 16000.0;
    for ((name, _), (track, talks)) in voices.iter().zip(d.tracks.iter().zip(&d.talks)) {
        let bytes: Vec<u8> = track.iter().flat_map(|v| v.to_le_bytes()).collect();
        write(&out.join(format!("{name}.f32")), &bytes)?;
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
    write(&out.join("turns.tsv"), table.as_bytes())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("voxlock-diarize: {e}");
            ExitCode::FAILURE
        }
    }
}
