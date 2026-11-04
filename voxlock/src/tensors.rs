//! `model.safetensors`: an 8-byte little-endian header length, a JSON header
//! giving each tensor's dtype, shape and byte range, then the tensor bytes.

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
        let len = std::fs::metadata(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        if len > FILE_LIMIT {
            return Err(format!(
                "{}: {len} bytes is too large for a VoxLock model",
                path.display()
            ));
        }
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(bytes).map_err(|e| format!("{}: {e}", path.display()))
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
        let e = self
            .index
            .get(name)
            .ok_or_else(|| format!("tensor {name} is missing"))?;
        if e.dtype != "F32" || e.shape != shape {
            return Err(format!(
                "tensor {name}: {} {:?}, expected F32 {shape:?}",
                e.dtype, e.shape
            ));
        }
        let count = shape.iter().product::<usize>();
        if e.end - e.start != count * 4 {
            return Err(format!(
                "tensor {name}: byte range does not match its shape"
            ));
        }
        Ok(self.data[e.start..e.end]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }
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

    #[test]
    fn rejects_bad_header_length() {
        let mut b = file("{}", &[]);
        b[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(Tensors::parse(b).is_err());
        assert!(Tensors::parse(vec![1, 2, 3]).is_err());
    }
}
