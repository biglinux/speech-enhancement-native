//! `dpdfnet-enhance`'s command line: what it refuses, and with which status.
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::process::{Command, Stdio};

/// The exit status and stderr with `args` and a model that does not exist, so
/// options that are accepted end in status 1.
fn enhance(args: &[&OsStr]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_dpdfnet-enhance"))
        .args(args)
        .env("DPDFNET_NATIVE_MODEL", "/nonexistent/model")
        .stdin(Stdio::null())
        .output()
        .expect("the command runs");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (out.status.code().expect("an exit status"), stderr)
}

#[test]
fn options_decide_the_status() {
    let cases: [(&str, i32, &str); 13] = [
        ("--help", 0, ""),
        ("", 1, "/nonexistent/model"),
        (
            "--channels 64 --threads 256 --attenuation 0 --speech-only --voice-sensitivity 5",
            1,
            "/nonexistent/model",
        ),
        ("--channels 0", 2, "1 to 64"),
        ("--channels 65", 2, "1 to 64"),
        ("--threads 257", 2, "1 to 256"),
        ("--attenuation nan", 2, "0 to 100"),
        ("--attenuation -1", 2, "0 to 100"),
        ("--speech-only --voice-sensitivity 300", 2, "1 to 5"),
        ("--voice-sensitivity 3", 2, "--speech-only"),
        ("--channels", 2, "needs a value"),
        ("--channels two", 2, "1 to 64"),
        ("--loud", 2, "--loud"),
    ];
    for (args, status, says) in cases {
        let split: Vec<&OsStr> = args.split_whitespace().map(OsStr::new).collect();
        let (code, stderr) = enhance(&split);
        assert_eq!(code, status, "{args:?}: {stderr}");
        assert!(stderr.contains(says), "{args:?}: {stderr}");
    }
    assert_eq!(enhance(&[OsStr::from_bytes(b"\xff")]).0, 2, "not UTF-8");
}

/// Guards: recovery: a system out of threads, or of address space for their stacks,
/// gets a reason and status 1, not a panic.
#[test]
fn unstartable_thread_is_an_error() {
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/model/dpdfnet2_48khz_hr-w8a16");
    let out = Command::new(env!("CARGO_BIN_EXE_dpdfnet-enhance"))
        .env("DPDFNET_NATIVE_MODEL", model)
        .env("RUST_MIN_STACK", (1_u64 << 50).to_string())
        .stdin(Stdio::null())
        .output()
        .expect("the command runs");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("starting a thread"), "{stderr}");
}
