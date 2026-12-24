//! `model.safetensors`: an 8-byte little-endian header length, a JSON header
//! giving each tensor's dtype, shape and byte range, then the tensor bytes.

use crate::linear::Int8;
use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// The largest checkpoint an engine reads is 233 MB; anything far larger is no
/// model of theirs.
const FILE_LIMIT: u64 = 512 << 20;
const HEADER_LIMIT: usize = 16 << 20;

struct Entry {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// Where the tensor bytes are, from the given offset on: the file, read one
/// tensor at a time so a load never holds the whole file beside the weights
/// it makes, or a test's buffer.
enum Source {
    File(std::fs::File, u64),
    #[cfg(any(test, feature = "synthetic-weights"))]
    Memory(Vec<u8>, usize),
}

/// The index of a safetensors file, read one tensor at a time.
pub struct Tensors {
    source: Source,
    index: HashMap<String, Entry>,
    /// The string values of the header's `__metadata__`.
    metadata: HashMap<String, String>,
    /// Test weights: any name gives deterministic values scaled to its fan-in.
    #[cfg(any(test, feature = "synthetic-weights"))]
    synthetic: bool,
}

impl Tensors {
    /// Indexes the safetensors file at `path`; tensors are read when asked for.
    ///
    /// # Errors
    /// If the file cannot be read, exceeds 512 MB, or its header is not a valid
    /// safetensors index of tensors inside the file.
    pub fn read(path: &Path) -> Result<Self, String> {
        let failed = |e: String| format!("{}: {e}", path.display());
        let file = std::fs::File::open(path).map_err(|e| failed(e.to_string()))?;
        let len = file.metadata().map_err(|e| failed(e.to_string()))?.len();
        if len > FILE_LIMIT {
            return Err(failed(format!(
                "more than {FILE_LIMIT} bytes, not a model of these engines"
            )));
        }
        let mut head = [0u8; 8];
        file.read_exact_at(&mut head, 0)
            .map_err(|_| failed("not a safetensors file".into()))?;
        let n = header_len(head, len).map_err(failed)?;
        let mut header = vec![0u8; n];
        file.read_exact_at(&mut header, 8)
            .map_err(|e| failed(e.to_string()))?;
        let (index, metadata) = index_of(&header, len - 8 - n as u64).map_err(failed)?;
        Ok(Self {
            source: Source::File(file, 8 + n as u64),
            index,
            metadata,
            #[cfg(any(test, feature = "synthetic-weights"))]
            synthetic: false,
        })
    }

    #[cfg(test)]
    fn parse(bytes: Vec<u8>) -> Result<Self, String> {
        let head: [u8; 8] = bytes
            .get(..8)
            .and_then(|b| b.try_into().ok())
            .ok_or("not a safetensors file")?;
        let n = header_len(head, bytes.len() as u64)?;
        let (index, metadata) = index_of(&bytes[8..8 + n], (bytes.len() - 8 - n) as u64)?;
        Ok(Self {
            source: Source::Memory(bytes, 8 + n),
            index,
            metadata,
            synthetic: false,
        })
    }

    /// Weights for tests: any name gives deterministic values scaled to its fan-in.
    #[cfg(any(test, feature = "synthetic-weights"))]
    pub fn synthetic() -> Self {
        Self {
            source: Source::Memory(Vec::new(), 0),
            index: HashMap::new(),
            metadata: HashMap::new(),
            synthetic: true,
        }
    }

    /// The f32 tensor `name`, which must have exactly `shape`.
    ///
    /// # Errors
    /// If the tensor is missing, is not F32 of exactly `shape`, cannot be read, or holds
    /// a value that is not finite.
    pub fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        #[cfg(any(test, feature = "synthetic-weights"))]
        if self.synthetic {
            let mut seed = name.bytes().fold(0x811c_9dc5_u32, |h, b| {
                (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
            });
            let fan_in = shape[1..].iter().product::<usize>().max(1) as f32;
            return Ok((0..shape.iter().product::<usize>())
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    let u = (seed >> 8) as f32 / 8_388_608.0 - 1.0;
                    // Batch-norm variances must be positive.
                    if name.ends_with("running_var") {
                        0.5 + u.abs()
                    } else {
                        u / fan_in.sqrt()
                    }
                })
                .collect());
        }
        let values: Vec<f32> = self
            .bytes(name, "F32", shape, 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        if !crate::all_finite(&values) {
            return Err(format!("tensor {name} holds a value that is not finite"));
        }
        Ok(values)
    }

    /// The matrix `name` shaped `shape`, its axes after the first taken as columns,
    /// quantized per row: as a bundle stores it, in `name.q` and `name.scale`, or
    /// from the f32 tensor.
    ///
    /// # Errors
    /// If the tensor is missing, has another shape or no columns, or a stored int8
    /// matrix has a row that is not one the engine writes.
    pub fn int8(&self, name: &str, shape: &[usize]) -> Result<Int8, String> {
        let (rows, cols) = (shape[0], value_count(name, &shape[1..])?);
        // With a column, every row has a value in the file, whose size bounds them.
        if cols == 0 {
            return Err(format!("tensor {name}: a matrix without columns"));
        }
        let q_name = format!("{name}.q");
        if !self.index.contains_key(&q_name) {
            return Ok(Int8::quantize(&self.get(name, shape)?, rows, cols));
        }
        self.stored_int8(name, &q_name, rows, cols)
    }

    /// Tensor `name` as [`Tensors::int8`] gives it, its rows first turned by
    /// [`crate::rotation::rotate`]: a checkpoint's f32 matrix, rotated and
    /// quantized, or the rows a bundle stores rotated, `name.qr` and
    /// `name.scale`. A bundle's unrotated `name.q` is refused by name.
    ///
    /// # Errors
    /// As [`Tensors::int8`] does, and if the matrix has a column count
    /// [`crate::rotation::rotate`] refuses.
    pub fn int8_rotated(&self, name: &str, shape: &[usize]) -> Result<Int8, String> {
        let (rows, cols) = (shape[0], value_count(name, &shape[1..])?);
        if !crate::rotation::takes(cols) {
            return Err(format!("tensor {name}: rows of {cols} are not rotated"));
        }
        let q_name = format!("{name}.qr");
        if self.index.contains_key(&format!("{name}.q")) {
            return Err(format!(
                "tensor {name}: int8 rows stored unrotated, by an older bundle tool; rebuild the file"
            ));
        }
        if !self.index.contains_key(&q_name) {
            let mut w = self.get(name, shape)?;
            crate::rotation::rotate_rows(&mut w, cols);
            return Ok(Int8::quantize(&w, rows, cols));
        }
        self.stored_int8(name, &q_name, rows, cols)
    }

    /// The int8 rows a bundle stores as `q_name` with `name.scale`.
    fn stored_int8(
        &self,
        name: &str,
        q_name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Int8, String> {
        let q = self.bytes(q_name, "I8", &[rows, cols], 1)?;
        let scale = self.get(&format!("{name}.scale"), &[rows])?;
        if !scale.iter().all(|s| *s > 0.0) || q.contains(&0x80) {
            return Err(format!("tensor {name}: not int8 rows of the engine"));
        }
        Ok(Int8 {
            q: q.into_iter().map(|b| b as i8).collect(),
            scale,
            rows,
            cols,
        })
    }

    /// The bytes of tensor `name`, which must be `dtype`, `size` bytes per value,
    /// and have exactly `shape`.
    fn bytes(
        &self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        size: usize,
    ) -> Result<Vec<u8>, String> {
        let e = self
            .index
            .get(name)
            .ok_or_else(|| format!("tensor {name} is missing"))?;
        if e.dtype != dtype || e.shape != shape {
            return Err(format!(
                "tensor {name}: {} {:?}, expected {dtype} {shape:?}",
                e.dtype, e.shape
            ));
        }
        if value_count(name, shape)?.checked_mul(size) != Some(e.end - e.start) {
            return Err(format!(
                "tensor {name}: byte range does not match its shape"
            ));
        }
        self.range(e)
    }

    /// The bytes of `e`, read from the file now.
    fn range(&self, e: &Entry) -> Result<Vec<u8>, String> {
        match &self.source {
            Source::File(file, base) => {
                let mut bytes = vec![0u8; e.end - e.start];
                file.read_exact_at(&mut bytes, base + e.start as u64)
                    .map_err(|err| format!("reading a tensor: {err}"))?;
                Ok(bytes)
            }
            #[cfg(any(test, feature = "synthetic-weights"))]
            Source::Memory(bytes, base) => Ok(bytes[base + e.start..base + e.end].to_vec()),
        }
    }

    /// The string value of `key` in the header's `__metadata__`.
    #[must_use]
    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    /// Every tensor's name, dtype and shape, in name order.
    pub fn entries(&self) -> Vec<(&str, &str, &[usize])> {
        let mut out: Vec<_> = self
            .index
            .iter()
            .map(|(n, e)| (n.as_str(), e.dtype.as_str(), e.shape.as_slice()))
            .collect();
        out.sort_by_key(|e| e.0);
        out
    }

    /// The bytes of tensor `name` as the file stores them.
    ///
    /// # Errors
    /// If the tensor is missing or cannot be read.
    pub fn raw(&self, name: &str) -> Result<Vec<u8>, String> {
        let e = self
            .index
            .get(name)
            .ok_or_else(|| format!("tensor {name} is missing"))?;
        self.range(e)
    }
}

/// How [`write_bundle`] stores one tensor of a checkpoint.
pub enum Stored {
    /// Left out: no loader reads it.
    Dropped,
    Copied,
    /// As the int8 rows [`Tensors::int8`] makes of it, `name.q` and
    /// `name.scale`, which it reads back to the same bits.
    Int8,
    /// As [`Tensors::int8_rotated`] makes them, `name.qr` and `name.scale`.
    RotatedInt8,
}

/// Writes `checkpoint` to `out`, replacing it: its metadata, and each tensor as
/// `store` says by its name, dtype and shape.
///
/// # Errors
/// If the checkpoint cannot be read, a tensor to store as int8 is not an f32
/// matrix, or writing `out` fails.
pub fn write_bundle(
    checkpoint: &Path,
    out: &Path,
    store: impl Fn(&str, &str, &[usize]) -> Stored,
) -> Result<(), String> {
    let t = Tensors::read(checkpoint)?;
    let mut header = serde_json::Map::new();
    if !t.metadata.is_empty() {
        let mut metadata: Vec<_> = t.metadata.iter().collect();
        metadata.sort();
        let metadata: serde_json::Map<_, _> = metadata
            .into_iter()
            .map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone())))
            .collect();
        header.insert("__metadata__".into(), metadata.into());
    }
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
        match store(name, dtype, shape) {
            Stored::Dropped => {}
            Stored::Copied => put(name.to_owned(), dtype, shape, &t.raw(name)?),
            kind @ (Stored::Int8 | Stored::RotatedInt8) => {
                if dtype != "F32" || shape.len() < 2 {
                    return Err(format!("tensor {name}: {dtype} {shape:?} is no f32 matrix"));
                }
                let (m, suffix) = if matches!(kind, Stored::Int8) {
                    (t.int8(name, shape)?, "q")
                } else {
                    (t.int8_rotated(name, shape)?, "qr")
                };
                let q: Vec<u8> = m.q.iter().map(|&v| v as u8).collect();
                let scale: Vec<u8> = m.scale.iter().flat_map(|v| v.to_le_bytes()).collect();
                put(format!("{name}.{suffix}"), "I8", &[m.rows, m.cols], &q);
                put(format!("{name}.scale"), "F32", &[m.rows], &scale);
            }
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

/// The header's length, from the file's first 8 bytes, within a file of `len`.
fn header_len(head: [u8; 8], len: u64) -> Result<usize, String> {
    let n = u64::from_le_bytes(head);
    if n > HEADER_LIMIT as u64 || n > len.saturating_sub(8) {
        return Err("header length out of range".into());
    }
    Ok(n as usize)
}

/// The tensors by name, and the header's metadata.
type Index = (HashMap<String, Entry>, HashMap<String, String>);

/// Each tensor's entry in the JSON `header`, whose byte ranges must lie in
/// `data_len` bytes of tensor data, and the string values of its metadata.
fn index_of(header: &[u8], data_len: u64) -> Result<Index, String> {
    let header: serde_json::Value =
        serde_json::from_slice(header).map_err(|e| format!("header: {e}"))?;
    let header = header.as_object().ok_or("header is not an object")?;
    let mut index = HashMap::new();
    let mut metadata = HashMap::new();
    for (name, t) in header {
        if name == "__metadata__" {
            let fields = t.as_object().ok_or("__metadata__ is not an object")?;
            for (key, value) in fields {
                if let Some(value) = value.as_str() {
                    metadata.insert(key.clone(), value.to_owned());
                }
            }
            continue;
        }
        let bad = || format!("tensor {name}: malformed entry");
        let dtype = t["dtype"].as_str().ok_or_else(bad)?.to_owned();
        let shape = t["shape"]
            .as_array()
            .ok_or_else(bad)?
            .iter()
            .map(|d| {
                d.as_u64()
                    .and_then(|d| usize::try_from(d).ok())
                    .ok_or_else(bad)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let offsets = t["data_offsets"].as_array().ok_or_else(bad)?;
        let [start, end] = offsets.as_slice() else {
            return Err(bad());
        };
        let offset = |v: &serde_json::Value| v.as_u64().and_then(|v| usize::try_from(v).ok());
        let (start, end) = offset(start).zip(offset(end)).ok_or_else(bad)?;
        if start > end || end as u64 > data_len {
            return Err(format!("tensor {name}: byte range outside the file"));
        }
        index.insert(
            name.clone(),
            Entry {
                dtype,
                shape,
                start,
                end,
            },
        );
    }
    Ok((index, metadata))
}

/// How many values `shape` holds; a product past `usize` is refused.
fn value_count(name: &str, shape: &[usize]) -> Result<usize, String> {
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| format!("tensor {name}: shape {shape:?} is too large"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(header.as_bytes());
        b.extend_from_slice(data);
        b
    }

    #[test]
    fn reads_a_tensor() {
        let data: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let t = Tensors::parse(file(
            r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
            &data,
        ))
        .unwrap();
        assert_eq!(t.get("a", &[2]).unwrap(), [1.5, -2.0]);
        assert_eq!(t.metadata("format"), Some("pt"));
        assert_eq!(t.metadata("config"), None);
        assert!(t.get("a", &[1, 2]).is_err());
        assert!(t.get("b", &[2]).is_err());
        for bad in [f32::NAN, f32::INFINITY] {
            let data = [1.5f32.to_le_bytes(), bad.to_le_bytes()].concat();
            let header = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
            let t = Tensors::parse(file(header, &data)).unwrap();
            assert!(t.get("a", &[2]).unwrap_err().contains("not finite"));
        }
    }

    #[test]
    fn rejects_out_of_range_offsets() {
        let h = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,16]}}"#;
        assert!(Tensors::parse(file(h, &[0; 8])).is_err());
    }

    #[test]
    fn rejects_mismatched_byte_count() {
        let h = r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#;
        assert!(
            Tensors::parse(file(h, &[0; 8]))
                .unwrap()
                .get("a", &[3])
                .is_err()
        );
    }

    // A shape sizes nothing before its values are known to be in the file: one
    // whose product overflows is refused, and so are rows without columns.
    #[test]
    fn refuses_hostile_shapes() {
        for (shape, readable) in [
            ("[4294967296,4294967296]", false),
            ("[4611686018427387904,4]", false),
            ("[4611686018427387904,2]", false),
            ("[18446744073709551615,0]", true),
        ] {
            let h = format!(r#"{{"a":{{"dtype":"F32","shape":{shape},"data_offsets":[0,0]}}}}"#);
            let t = Tensors::parse(file(&h, &[])).unwrap();
            let dims = t.entries()[0].2.to_vec();
            assert_eq!(t.get("a", &dims).is_ok(), readable, "{shape}");
            assert!(t.int8("a", &dims).is_err(), "{shape}");
            assert!(t.int8_rotated("a", &dims).is_err(), "{shape}");
        }
    }

    /// Rotated rows read from a checkpoint and from the bundle written of it
    /// are the same bits; a bundle's unrotated rows and a width that does not rotate
    /// are refused.
    #[test]
    fn rotated_rows_round_trip() {
        let w: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) / 4.0).collect();
        let data: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let h = r#"{"a":{"dtype":"F32","shape":[2,8],"data_offsets":[0,64]}}"#;
        let dir = std::env::temp_dir().join(format!("ops-rotated-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, out) = (
            dir.join("model.safetensors"),
            dir.join("bundle.safetensors"),
        );
        std::fs::write(&src, file(h, &data)).unwrap();
        write_bundle(&src, &out, |_, _, _| Stored::RotatedInt8).unwrap();
        let bundle = Tensors::read(&out).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let mut turned = w;
        crate::rotation::rotate_rows(&mut turned, 8);
        let want = Int8::quantize(&turned, 2, 8);
        let got = bundle.int8_rotated("a", &[2, 8]).unwrap();
        assert_eq!((&got.q, &got.scale), (&want.q, &want.scale));
        let direct = Tensors::parse(file(h, &data))
            .unwrap()
            .int8_rotated("a", &[2, 8])
            .unwrap();
        assert_eq!((direct.q, direct.scale), (want.q, want.scale));
        let unrotated = r#"{"a.q":{"dtype":"I8","shape":[1,8],"data_offsets":[0,8]},
            "a.scale":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"#;
        let mut bytes = vec![1u8; 8];
        bytes.extend(0.5f32.to_le_bytes());
        let old = Tensors::parse(file(unrotated, &bytes)).unwrap();
        assert!(old.int8_rotated("a", &[1, 8]).is_err());
        let narrow = r#"{"a":{"dtype":"F32","shape":[1,3],"data_offsets":[0,12]}}"#;
        let narrow = Tensors::parse(file(narrow, &data[..12])).unwrap();
        assert!(narrow.int8_rotated("a", &[1, 3]).is_err());
    }

    // A bundle's rows are read only as the engine writes them: positive finite
    // scales, and never -128.
    #[test]
    fn refuses_foreign_int8_rows() {
        let bundle = |q: [u8; 2], scale: f32| {
            let h = r#"{"a.q":{"dtype":"I8","shape":[1,2],"data_offsets":[0,2]},
                "a.scale":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}"#;
            let mut bytes = q.to_vec();
            bytes.extend(scale.to_le_bytes());
            Tensors::parse(file(h, &bytes)).unwrap()
        };
        let read = bundle([1, 0xff], 0.5).int8("a", &[1, 2]).unwrap();
        assert_eq!((read.q, read.scale), (vec![1, -1], vec![0.5]));
        for (q, scale) in [
            ([1, 0x80], 0.5),
            ([1, 2], 0.0),
            ([1, 2], -0.5),
            ([1, 2], f32::NAN),
            ([1, 2], f32::INFINITY),
        ] {
            let refused = bundle(q, scale).int8("a", &[1, 2]).is_err();
            assert!(refused, "{q:?} at scale {scale}");
        }
    }

    /// Each damaged file is refused by the check made for it, so none stands in
    /// for another that is gone.
    #[test]
    fn damaged_files_name_their_defect() {
        let entry = |dtype: &str, start: usize| {
            format!(r#"{{"a":{{"dtype":"{dtype}","shape":[2],"data_offsets":[{start},8]}}}}"#)
        };
        let read = |header: &str| Tensors::parse(file(header, &[0; 8]))?.get("a", &[2]);
        let good = entry("F32", 0);
        assert_eq!(read(&good).unwrap(), [0.0, 0.0]);
        let padded = good.clone() + &" ".repeat(HEADER_LIMIT);
        let reversed = good.replace("[0,8]", "[8,0]");
        for (defect, header) in [
            ("header length out of range", padded),
            ("byte range outside the file", reversed),
            ("expected F32", entry("I32", 0)),
            ("does not match its shape", entry("F32", 4)),
        ] {
            let error = read(&header).err().unwrap_or_default();
            assert!(error.contains(defect), "{defect}: got {error:?}");
        }
    }

    #[test]
    fn oversized_file_refused_unread() {
        let path = std::env::temp_dir().join(format!("ops-oversized-{}", std::process::id()));
        std::fs::write(&path, file("{}", &[])).unwrap();
        assert!(Tensors::read(&path).is_ok());
        let sparse = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        sparse.set_len(FILE_LIMIT + 1).unwrap();
        let refused = Tensors::read(&path).err();
        std::fs::remove_file(&path).unwrap();
        assert!(refused.is_some_and(|e| e.contains("not a model of these engines")));
    }

    /// Only an f32 matrix is stored as int8 rows.
    #[test]
    fn bundle_refuses_non_matrix_as_int8() {
        let dir = std::env::temp_dir().join(format!("ops-bundle-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, out) = (dir.join("model.safetensors"), dir.join("bundle"));
        let mut errors = Vec::new();
        for (dtype, shape) in [("I32", "[1,2]"), ("F32", "[2]")] {
            let h =
                format!(r#"{{"a":{{"dtype":"{dtype}","shape":{shape},"data_offsets":[0,8]}}}}"#);
            std::fs::write(&src, file(&h, &[0; 8])).unwrap();
            errors.push(write_bundle(&src, &out, |_, _, _| Stored::Int8));
        }
        let written = out.exists();
        std::fs::remove_dir_all(&dir).unwrap();
        for error in errors {
            assert!(error.is_err_and(|e| e.contains("is no f32 matrix")));
        }
        assert!(!written);
    }

    #[test]
    fn rejects_bad_header_length() {
        let mut b = file("{}", &[]);
        b[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(Tensors::parse(b).is_err());
        assert!(Tensors::parse(vec![1, 2, 3]).is_err());
    }
}
