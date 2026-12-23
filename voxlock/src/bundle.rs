//! The engine's model file: the release checkpoint less what the engine does not
//! read, with every matrix of the separator and of the speaker encoder's
//! embedding head stored as the int8 rows the engine quantizes it to, rotated
//! first where its layer takes a rotated input. The engine
//! loads either file to the same bits.

use ops::safetensors::{Stored, Tensors};
use std::path::Path;

/// Writes the bundle of `checkpoint` to `out`, replacing it.
///
/// # Errors
/// If the checkpoint cannot be read or is not one the engine loads, or writing
/// `out` fails.
pub fn write_bundle(checkpoint: &Path, out: &Path) -> Result<(), String> {
    let t = Tensors::read(checkpoint)?;
    crate::separator::Weights::load(&t)
        .and_then(|_| crate::enroll::Weights::load(&t, true))
        .map_err(|e| format!("{}: not a VoxLock checkpoint: {e}", checkpoint.display()))?;
    ops::safetensors::write_bundle(checkpoint, out, stored)
}

/// How the engine reads tensor `name`, of `dtype` and `shape`.
fn stored(name: &str, dtype: &str, shape: &[usize]) -> Stored {
    if unread(name) {
        Stored::Dropped
    } else if dtype == "F32" && shape.len() >= 2 && crate::separator::rotated(name) {
        Stored::RotatedInt8
    } else if (name.starts_with("sep_model.") || HEAD.contains(&name))
        && dtype == "F32"
        && shape.len() >= 2
    {
        Stored::Int8
    } else {
        Stored::Copied
    }
}

/// The embedding head's matrices, read as int8 rows.
const HEAD: [&str; 4] = [
    "spk_ft.context.encoder.spk_model.conv.weight",
    "spk_ft.context.encoder.spk_model.pool.linear1.weight",
    "spk_ft.context.encoder.spk_model.pool.linear2.weight",
    "spk_ft.context.encoder.spk_model.linear.weight",
];

/// Tensors no loader reads: batch-norm step counters.
fn unread(name: &str) -> bool {
    name.ends_with("num_batches_tracked")
}

#[cfg(test)]
mod tests {
    use super::*;
    use ops::linear::Int8;

    // Separator and head matrices become int8 rows with the engine's bits, step
    // counters go, and everything else is copied.
    #[test]
    fn stores_the_engines_rows() {
        let dir = crate::tests::private_dir("bundle");
        let w = [0.5f32, -1.0, 0.25, 2.0, 0.0, -0.75];
        let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut data = f32s(&w);
        data.extend(f32s(&[1.0, 2.0]));
        data.extend(f32s(&[3.0]));
        data.extend(f32s(&[4.0, -8.0]));
        let proj = [0.5f32, -1.0, 0.25, 2.0, 0.0, -0.75, 1.5, 3.0];
        data.extend(f32s(&proj));
        let header = r#"{"sep_model.a.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},
            "sep_model.b.band_rnn.proj.weight":{"dtype":"F32","shape":[1,8],"data_offsets":[44,76]},
            "spk_ft.context.encoder.spk_model.bn.num_batches_tracked":{"dtype":"F32","shape":[2],"data_offsets":[24,32]},
            "spk_ft.b":{"dtype":"F32","shape":[1],"data_offsets":[32,36]},
            "spk_ft.context.encoder.spk_model.linear.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[36,44]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&data);
        let (src, out) = (
            dir.join("model.safetensors"),
            dir.join("bundle.safetensors"),
        );
        std::fs::write(&src, file).unwrap();
        let refused = write_bundle(&src, &out).unwrap_err();
        assert!(refused.contains("not a VoxLock checkpoint"), "{refused}");
        assert!(!out.exists(), "a refused checkpoint left a file");
        ops::safetensors::write_bundle(&src, &out, stored).unwrap();
        let t = Tensors::read(&out).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let names: Vec<&str> = t.entries().iter().map(|e| e.0).collect();
        assert_eq!(
            names,
            [
                "sep_model.a.weight.q",
                "sep_model.a.weight.scale",
                "sep_model.b.band_rnn.proj.weight.qr",
                "sep_model.b.band_rnn.proj.weight.scale",
                "spk_ft.b",
                "spk_ft.context.encoder.spk_model.linear.weight.q",
                "spk_ft.context.encoder.spk_model.linear.weight.scale",
            ]
        );
        let (got, want) = (
            t.int8("sep_model.a.weight", &[2, 3]).unwrap(),
            Int8::quantize(&w, 2, 3),
        );
        assert_eq!((got.q, got.scale), (want.q, want.scale));
        let mut turned = proj;
        ops::rotation::rotate(&mut turned);
        let (got, want) = (
            t.int8_rotated("sep_model.b.band_rnn.proj.weight", &[1, 8])
                .unwrap(),
            Int8::quantize(&turned, 1, 8),
        );
        assert_eq!((got.q, got.scale), (want.q, want.scale));
        assert_eq!(t.get("spk_ft.b", &[1]).unwrap(), [3.0]);
    }
}
