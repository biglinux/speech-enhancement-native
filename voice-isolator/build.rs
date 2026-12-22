//! Compiles the compute shaders to SPIR-V with `glslc`.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo::rerun-if-changed=shaders");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    for name in [
        "across", "attend", "convolve", "matmul", "norm", "remember", "scan",
    ] {
        let status = Command::new("glslc")
            .args(["-O", "--target-env=vulkan1.3", "-o"])
            .arg(out.join(format!("{name}.spv")))
            .arg(format!("shaders/{name}.comp"))
            .status()
            .expect("glslc, of the shaderc package, compiles the shaders");
        assert!(status.success(), "glslc refused shaders/{name}.comp");
    }
}
