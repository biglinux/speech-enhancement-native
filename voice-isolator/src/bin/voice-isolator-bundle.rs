//! Writes the engine's model file from the release checkpoint: the same output,
//! from a file a quarter the size that loads faster.
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "\
usage: voice-isolator-bundle CHECKPOINT OUT

  CHECKPOINT  denoiser_realtime.safetensors of inworld/voice-isolator
  OUT         the bundle to write, a model file for --model and the plugin";

fn main() -> ExitCode {
    ops::args::run(
        "voice-isolator-bundle",
        USAGE,
        |args| {
            let args: Vec<_> = args.collect();
            match args.as_slice() {
                [help] if help == "-h" || help == "--help" => Ok(None),
                [checkpoint, out] => Ok(Some((checkpoint.clone(), out.clone()))),
                _ => Err("takes CHECKPOINT and OUT".into()),
            }
        },
        |(checkpoint, out)| voice_isolator::write_bundle(Path::new(&checkpoint), Path::new(&out)),
    )
}
