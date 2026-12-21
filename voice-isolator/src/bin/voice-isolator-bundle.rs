//! Writes the engine's model file from the release checkpoint: the same output,
//! from a file a quarter the size that loads faster.
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: voice-isolator-bundle CHECKPOINT OUT

  CHECKPOINT  denoiser_realtime.safetensors of inworld/voice-isolator
  OUT         the bundle to write, a model file for --model and the plugin";

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [checkpoint, out] = args.as_slice() else {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };
    match voice_isolator::write_bundle(Path::new(checkpoint), Path::new(out)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("voice-isolator-bundle: {e}");
            ExitCode::FAILURE
        }
    }
}
