//! Writes the engine's model file from the release checkpoint: the same output,
//! from a smaller file that loads faster.
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: voxlock-bundle CHECKPOINT OUT

  CHECKPOINT  model.safetensors of arbazsiddiqui/voxlock
  OUT         the bundle to write, a model file for --model and the plugin";

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [checkpoint, out] = args.as_slice() else {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };
    match voxlock::write_bundle(Path::new(checkpoint), Path::new(out)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("voxlock-bundle: {e}");
            ExitCode::FAILURE
        }
    }
}
