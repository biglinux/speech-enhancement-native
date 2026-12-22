//! Compiles the compute shaders to SPIR-V with `glslc`.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo::rerun-if-changed=shaders");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    for (name, file, define) in [
        ("across", "across", None),
        ("attend", "attend", Some("-DLOADS=dont_unroll")),
        ("attend_unrolled", "attend", Some("-DLOADS=unroll")),
        ("convolve", "convolve", None),
        ("matmul", "matmul", None),
        ("matmul_shared", "matmul_shared", None),
        ("norm", "norm", None),
        ("remember", "remember", None),
        ("scan", "scan", None),
    ] {
        let status = Command::new("glslc")
            .args(["-O", "--target-env=vulkan1.3"])
            .args(define)
            .arg("-o")
            .arg(out.join(format!("{name}.spv")))
            .arg(format!("shaders/{file}.comp"))
            .status()
            .expect("glslc, of the shaderc package, compiles the shaders");
        assert!(status.success(), "glslc refused shaders/{file}.comp");
    }
}
