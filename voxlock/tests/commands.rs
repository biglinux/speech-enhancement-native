//! The commands' arguments: what they refuse, and with which status.
use std::process::{Command, Stdio};

const BUNDLE: &str = env!("CARGO_BIN_EXE_voxlock-bundle");
const ISOLATE: &str = env!("CARGO_BIN_EXE_voxlock-isolate");
const DIARIZE: &str = env!("CARGO_BIN_EXE_voxlock-diarize");

/// The exit status and the output of `tool` with `args` and no input, where the
/// default model does not exist.
fn run(tool: &str, args: &str) -> (i32, String) {
    let out = Command::new(tool)
        .args(args.split_whitespace())
        .env("VOXLOCK_NATIVE_MODEL", "/nonexistent/model")
        .stdin(Stdio::null())
        .output()
        .expect("the command runs");
    let output = [out.stdout, out.stderr].concat();
    (
        out.status.code().expect("an exit status"),
        String::from_utf8_lossy(&output).into_owned(),
    )
}

/// Guards: contract: the exit status and what stderr or stdout says.
#[test]
fn arguments_decide_the_status() {
    let cases: [(&str, &str, i32, &str); 16] = [
        (BUNDLE, "--help", 0, "usage"),
        (BUNDLE, "", 2, "CHECKPOINT and OUT"),
        (
            BUNDLE,
            "/nonexistent/checkpoint out",
            1,
            "/nonexistent/checkpoint",
        ),
        (ISOLATE, "--help", 0, "usage"),
        (ISOLATE, "", 1, "shorter than 3 s"),
        (ISOLATE, "--voice", 2, "--voice needs a value"),
        (ISOLATE, "--model", 2, "--model needs a value"),
        (ISOLATE, "--threads 33", 2, "1 to 32"),
        (ISOLATE, "--voice /dev/zero", 1, "longer than 30 s"),
        (ISOLATE, "--loud", 2, "--loud"),
        (DIARIZE, "--help", 0, "usage"),
        (DIARIZE, "--voice ana=a.f32", 2, "--out is required"),
        (DIARIZE, "--out tracks", 2, "at least one --voice"),
        (
            DIARIZE,
            "--out tracks --voice ../ana=a.f32",
            2,
            "not a new plain name",
        ),
        (DIARIZE, "--out tracks --voice ana", 2, "NAME=FILE"),
        (
            DIARIZE,
            "--out /proc/none --voice ana=/dev/null",
            1,
            "/proc/none",
        ),
    ];
    for (tool, args, status, says) in cases {
        let (code, output) = run(tool, args);
        assert_eq!(code, status, "{tool} {args}: {output}");
        assert!(output.contains(says), "{tool} {args}: {output}");
    }
}
