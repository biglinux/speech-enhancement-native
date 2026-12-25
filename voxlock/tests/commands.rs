//! The commands' arguments: what they refuse, and with which status.
use std::ffi::OsStr;
use std::io::Write;
use std::process::{Command, Stdio};

const BUNDLE: &str = env!("CARGO_BIN_EXE_voxlock-bundle");
const ISOLATE: &str = env!("CARGO_BIN_EXE_voxlock-isolate");
const DIARIZE: &str = env!("CARGO_BIN_EXE_voxlock-diarize");

/// The exit status and the output of `tool` with `args` and no input, where the
/// default model does not exist.
fn run(tool: &str, args: impl IntoIterator<Item: AsRef<OsStr>>) -> (i32, String) {
    let out = Command::new(tool)
        .args(args)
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

#[test]
fn bad_sample_is_the_calls() {
    let mut call = vec![0.1f32; 3 * 16_000];
    call[7] = f32::NAN;
    let bytes: Vec<u8> = call.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut tool = Command::new(ISOLATE)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .env("VOXLOCK_NATIVE_MODEL", "/nonexistent/model")
        .spawn()
        .expect("the command runs");
    let mut stdin = tool.stdin.take().expect("a piped stdin");
    stdin.write_all(&bytes).expect("the command reads it whole");
    drop(stdin);
    let out = tool.wait_with_output().expect("the command ends");
    let said = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{said}");
    assert!(said.contains("the call holds NaN at sample 7"), "{said}");
}

/// Guards: contract: a failed producer before the pipe is no silent recording.
#[test]
fn empty_recording_is_refused() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let voice = dir.join("empty-recording-voice.f32");
    let tracks = dir.join("empty-recording-tracks");
    let sample: Vec<u8> = (0..3 * 16_000).flat_map(|_| 0.1f32.to_le_bytes()).collect();
    std::fs::write(&voice, sample).expect("the voice is written");
    let mut named = std::ffi::OsString::from("ana=");
    named.push(&voice);
    let args = [
        "--voice".as_ref(),
        named.as_os_str(),
        "--out".as_ref(),
        tracks.as_os_str(),
    ];
    let (code, output) = run(DIARIZE, args);
    assert_eq!(code, 1, "{output}");
    assert!(output.contains("stdin holds no audio"), "{output}");
}

/// Guards: recovery: a reader that left early ends the help quietly, a full disk is reported.
#[test]
fn unwritable_help_is_no_panic() {
    let full = std::fs::File::create("/dev/full").expect("/dev/full opens");
    let (reader, closed) = std::io::pipe().expect("a pipe");
    drop(reader);
    for (stdout, status) in [(Stdio::from(full), 1), (Stdio::from(closed), 0)] {
        let out = Command::new(ISOLATE)
            .arg("--help")
            .stdout(stdout)
            .output()
            .expect("the command runs");
        let said = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(status), "{said}");
    }
}

/// Guards: contract: the exit status and what stderr or stdout says.
#[test]
fn arguments_decide_the_status() {
    let cases: [(&str, &str, i32, &str); 17] = [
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
        (
            DIARIZE,
            "--out /proc/self --voice ana=/dev/null",
            1,
            "/proc/self",
        ),
    ];
    for (tool, args, status, says) in cases {
        let (code, output) = run(tool, args.split_whitespace());
        assert_eq!(code, status, "{tool} {args}: {output}");
        assert!(output.contains(says), "{tool} {args}: {output}");
    }
}
