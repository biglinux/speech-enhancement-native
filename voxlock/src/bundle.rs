//! The engine's model file: the release checkpoint less what the engine does not
//! read, with every matrix of the separator and of the speaker encoder's
//! embedding head stored as the int8 rows the engine quantizes it to. The engine
//! loads either file to the same bits.

use crate::tensors::Tensors;
use std::path::Path;

/// Writes the bundle of `checkpoint` to `out`, replacing it.
///
/// # Errors
/// If the checkpoint cannot be read or lacks a tensor of the expected shape, or
/// writing `out` fails.
pub fn write_bundle(checkpoint: &Path, out: &Path) -> Result<(), String> {
    let t = Tensors::read(checkpoint)?;
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut put = |name: String, dtype: &str, shape: &[usize], bytes: &[u8]| {
        let entry = serde_json::json!({
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [data.len(), data.len() + bytes.len()],
        });
        header.insert(name, entry);
        data.extend_from_slice(bytes);
    };
    for (name, dtype, shape) in t.entries() {
        if unread(name) {
            continue;
        }
        let bytes = t.raw(name)?;
        if (name.starts_with("sep_model.") || HEAD.contains(&name))
            && dtype == "F32"
            && shape.len() >= 2
        {
            let m = t.int8(name, shape)?;
            let q: Vec<u8> = m.q.iter().map(|&v| v as u8).collect();
            let scale: Vec<u8> = m.scale.iter().flat_map(|v| v.to_le_bytes()).collect();
            put(format!("{name}.q"), "I8", &[m.rows, m.cols], &q);
            put(format!("{name}.scale"), "F32", &[m.rows], &scale);
        } else {
            put(name.to_owned(), dtype, shape, &bytes);
        }
    }
    let mut head = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    // The format pads the header with spaces to an 8-byte boundary.
    head.resize(head.len().next_multiple_of(8), b' ');
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&head);
    file.extend_from_slice(&data);
    // Made new beside `out` for this process alone, so neither the checkpoint
    // nor another conversion's file is overwritten or renamed away.
    let tmp = out.with_added_extension(format!("{}.tmp", std::process::id()));
    let failed = |e: std::io::Error| format!("{}: {e}", out.display());
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(failed)?;
    // Removed on failure only once this call made it: one that exists
    // already is another's.
    let written =
        std::io::Write::write_all(&mut f, &file).and_then(|()| std::fs::rename(&tmp, out));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written.map_err(failed)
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
    use crate::linear::Int8;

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
        let header = r#"{"sep_model.a.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},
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
        write_bundle(&src, &out).unwrap();
        let t = Tensors::read(&out).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let names: Vec<&str> = t.entries().iter().map(|e| e.0).collect();
        assert_eq!(
            names,
            [
                "sep_model.a.weight.q",
                "sep_model.a.weight.scale",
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
        assert_eq!(t.get("spk_ft.b", &[1]).unwrap(), [3.0]);
    }
}
