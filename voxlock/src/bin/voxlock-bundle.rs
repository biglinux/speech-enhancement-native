//! Writes the engine's model file from the release checkpoint: the same output,
//! from a smaller file that loads faster.
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "\
usage: voxlock-bundle CHECKPOINT OUT

  CHECKPOINT  model.safetensors of arbazsiddiqui/voxlock
  OUT         the bundle to write, a model file for --model and the plugin";

fn main() -> ExitCode {
    ops::args::run(
        "voxlock-bundle",
        USAGE,
        |args| {
            let args: Vec<_> = args.collect();
            match args.as_slice() {
                [help] if help == "-h" || help == "--help" => Ok(None),
                [checkpoint, out] => Ok(Some((checkpoint.clone(), out.clone()))),
                _ => Err("takes CHECKPOINT and OUT".into()),
            }
        },
        |(checkpoint, out)| voxlock::write_bundle(Path::new(&checkpoint), Path::new(&out)),
    )
}
