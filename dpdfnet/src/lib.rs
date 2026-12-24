//! Streaming DPDFNet-2 48 kHz HR engine, its LADSPA plugin and a C API.
//!
//! `plugin_faults` (tests only, from `testdata/`) injects a panic or a NaN state where
//! the model runs and checks the fault contract through the C ABI.
pub mod audio;
mod ffi;
mod kernels;
mod ladspa;
mod layers;
mod model;
pub mod offline;
mod weights;
#[cfg(target_arch = "x86_64")]
mod widened;
pub use audio::AudioProcessor;
pub use model::HOP;
pub use weights::{Bundle, Error, Result};

#[cfg(test)]
#[path = "../../testdata/heap_calls.rs"]
mod heap_calls;
#[cfg(test)]
#[path = "../../testdata/plugin_faults.rs"]
mod plugin_faults;
#[cfg(test)]
mod test_support;
