//! The commands' arguments: what they refuse, and with which status.
use std::process::{Command, Stdio};

const BUNDLE: &str = env!("CARGO_BIN_EXE_voice-isolator-bundle");
const ENHANCE: &str = env!("CARGO_BIN_EXE_voice-isolator-enhance");

/// The exit status and the output of `tool` with `args` and no input, where the
/// default model does not exist.
fn run(tool: &str, args: &str) -> (i32, String) {
    let out = Command::new(tool)
        .args(args.split_whitespace())
        .env("VOICE_ISOLATOR_NATIVE_MODEL", "/nonexistent/model")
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
    // The engine names what its CPU lacks before it opens a model.
    let no_model = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        "/nonexistent/model"
    } else {
        "AVX2 and FMA"
    };
    let cases: [(&str, &str, i32, &str); 13] = [
        (BUNDLE, "--help", 0, "usage"),
        (BUNDLE, "", 2, "CHECKPOINT and OUT"),
        (
            BUNDLE,
            "/nonexistent/checkpoint out",
            1,
            "/nonexistent/checkpoint",
        ),
        (ENHANCE, "--help", 0, "usage"),
        (ENHANCE, "", 1, no_model),
        (ENHANCE, "--model", 2, "--model needs a value"),
        (ENHANCE, "--lookahead 10", 2, "0, 20 or 40"),
        (ENHANCE, "--lookahead 40 --pause --threads 32", 1, no_model),
        (ENHANCE, "--threads 0", 2, "1 to 32"),
        (ENHANCE, "--vulkan --threads 2", 2, "--threads"),
        (ENHANCE, "--vulkan-device --pause", 2, "--vulkan-device"),
        (ENHANCE, "--pause --vulkan-device", 2, "--vulkan-device"),
        (ENHANCE, "--loud", 2, "--loud"),
    ];
    for (tool, args, status, says) in cases {
        let (code, output) = run(tool, args);
        assert_eq!(code, status, "{tool} {args}: {output}");
        assert!(output.contains(says), "{tool} {args}: {output}");
    }
}
