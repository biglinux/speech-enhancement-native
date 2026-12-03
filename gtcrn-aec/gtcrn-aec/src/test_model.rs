//! The model every test of `gtcrn-aec` and `spa-aec-gtcrn` loads: the shipped
//! GGUF, or the file `AEC_GTCRN_GGUF` names. `tests/rt_alloc.rs` and
//! `spa-aec-gtcrn` include this file with `#[path]`; their manifests sit beside
//! this crate's, so the relative path to `model/` holds for all three.

use super::Model;

pub(crate) fn model_path() -> String {
    match std::env::var("AEC_GTCRN_GGUF") {
        Ok(path) => path,
        Err(std::env::VarError::NotPresent) => concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../model/localvqe-pi-aec-v1-49k-f32.gguf"
        )
        .into(),
        Err(error) => panic!("AEC_GTCRN_GGUF: {error}"),
    }
}

pub(crate) fn model() -> Model {
    let path = model_path();
    Model::load(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}
