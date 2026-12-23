//! The model the integration tests run on.
use dpdfnet_native::Bundle;

/// The bundle in `DPDFNET_TEST_MODEL`, else the shipped one.
pub fn load() -> std::sync::Arc<Bundle> {
    let dir = std::env::var_os("DPDFNET_TEST_MODEL").map_or_else(
        || concat!(env!("CARGO_MANIFEST_DIR"), "/model/dpdfnet2_48khz_hr-w8a16").into(),
        std::path::PathBuf::from,
    );
    Bundle::open(dir).expect("valid model bundle")
}
