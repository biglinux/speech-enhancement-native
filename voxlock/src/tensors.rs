//! `model.safetensors`: an 8-byte little-endian header length, a JSON header
//! giving each tensor's dtype, shape and byte range, then the tensor bytes.

use crate::linear::Int8;
use std::collections::HashMap;
use std::path::Path;

/// The release checkpoint is 109 MB; anything far larger is not a VoxLock model.
const FILE_LIMIT: u64 = 512 << 20;
const HEADER_LIMIT: usize = 16 << 20;

struct Entry {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

pub struct Tensors {
    data: Vec<u8>,
    index: HashMap<String, Entry>,
    /// Test weights: any name gives deterministic values scaled to its fan-in.
    #[cfg(test)]
    synthetic: bool,
}

impl Tensors {
    pub fn read(path: &Path) -> Result<Self, String> {
        let failed = |e: String| format!("{}: {e}", path.display());
        let bytes = std::fs::File::open(path)
            .and_then(|file| crate::read_within(file, FILE_LIMIT))
            .map_err(|e| failed(e.to_string()))?
            .ok_or_else(|| failed(format!("more than {FILE_LIMIT} bytes, not a VoxLock model")))?;
        Self::parse(bytes).map_err(failed)
    }

    fn parse(mut bytes: Vec<u8>) -> Result<Self, String> {
        let head: [u8; 8] = bytes
            .get(..8)
            .and_then(|b| b.try_into().ok())
            .ok_or("not a safetensors file")?;
        let n = usize::try_from(u64::from_le_bytes(head)).map_err(|_| "header too large")?;
        if n > HEADER_LIMIT || n > bytes.len() - 8 {
            return Err("header length out of range".into());
        }
        let header: serde_json::Value =
            serde_json::from_slice(&bytes[8..8 + n]).map_err(|e| format!("header: {e}"))?;
        let header = header.as_object().ok_or("header is not an object")?;
        let data_len = bytes.len() - 8 - n;
        let mut index = HashMap::new();
        for (name, t) in header {
            if name == "__metadata__" {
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
            if start > end || end > data_len {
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
        bytes.drain(..8 + n);
        Ok(Self {
            data: bytes,
            index,
            #[cfg(test)]
            synthetic: false,
        })
    }

    #[cfg(test)]
    pub fn synthetic() -> Self {
        Self {
            data: Vec::new(),
            index: HashMap::new(),
            synthetic: true,
        }
    }

    /// The f32 tensor `name`, which must have exactly `shape`.
    pub fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        #[cfg(test)]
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
        Ok(self
            .bytes(name, "F32", shape, 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    /// The matrix `name` shaped `shape`, its axes after the first taken as columns,
    /// quantized per row: as a bundle stores it, in `name.q` and `name.scale`, or
    /// from the f32 tensor.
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
        let q = self.bytes(&q_name, "I8", &[rows, cols], 1)?;
        let scale = self.get(&format!("{name}.scale"), &[rows])?;
        if !scale.iter().all(|s| s.is_finite() && *s > 0.0) || q.contains(&0x80) {
            return Err(format!("tensor {name}: not int8 rows of the engine"));
        }
        Ok(Int8 {
            q: q.iter().map(|&b| b as i8).collect(),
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
    ) -> Result<&[u8], String> {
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
        Ok(&self.data[e.start..e.end])
    }

    /// Every tensor: name, dtype, shape and bytes, in name order.
    pub fn entries(&self) -> Vec<(&str, &str, &[usize], &[u8])> {
        let mut out: Vec<_> = self
            .index
            .iter()
            .map(|(n, e)| {
                (
                    n.as_str(),
                    e.dtype.as_str(),
                    e.shape.as_slice(),
                    &self.data[e.start..e.end],
                )
            })
            .collect();
        out.sort_by_key(|e| e.0);
        out
    }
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
            r#"{"__metadata__":{},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
            &data,
        ))
        .unwrap();
        assert_eq!(t.get("a", &[2]).unwrap(), [1.5, -2.0]);
        assert!(t.get("a", &[1, 2]).is_err());
        assert!(t.get("b", &[2]).is_err());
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
        }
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

    #[test]
    fn rejects_bad_header_length() {
        let mut b = file("{}", &[]);
        b[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(Tensors::parse(b).is_err());
        assert!(Tensors::parse(vec![1, 2, 3]).is_err());
    }
}
