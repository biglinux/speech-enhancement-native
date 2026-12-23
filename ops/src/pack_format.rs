//! `DFNPAIR1` container for the embedded DeepFilterNet3 weights: the int8
//! GRU matrices reordered into 8-row, 2-column tiles for the packed GEMV. Only
//! bytes move; floats, scales, gate rows and biases are unchanged. `build.rs` and
//! the runtime share this parser.
use std::ops::Range;
pub const MAGIC: &[u8; 8] = b"DFNPAIR1";
#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub hidden: usize,
    pub floats: usize,
    pub integers: usize,
    pub scales: usize,
}
impl Geometry {
    pub const DFN3: Self = Self {
        hidden: 256,
        floats: 168561,
        integers: 1966080,
        scales: 7680,
    };
    pub fn raw_len(self) -> usize {
        4 * self.floats + self.integers + 4 * self.scales
    }
    pub fn matrix_len(self) -> usize {
        3 * self.hidden * self.hidden
    }
    pub fn matrices(self) -> usize {
        self.integers / self.matrix_len()
    }
}
#[derive(Debug)]
pub struct Sections {
    pub f: Range<usize>,
    pub i: Range<usize>,
    pub s: Range<usize>,
    pub packed: bool,
}
fn a64(n: usize) -> usize {
    (n + 63) & !63
}
fn u32at(b: &[u8], o: usize) -> u32 {
    let mut bytes = [0; 4];
    bytes.copy_from_slice(&b[o..o + 4]);
    u32::from_le_bytes(bytes)
}
fn u64at(b: &[u8], o: usize) -> u64 {
    let mut bytes = [0; 8];
    bytes.copy_from_slice(&b[o..o + 8]);
    u64::from_le_bytes(bytes)
}
/// The byte ranges of the floats, integers and scales of a raw or `DFNPAIR1` file.
///
/// # Errors
/// A raw file of another length than `g` gives, or a `DFNPAIR1` header that is
/// truncated, has another geometry, noncanonical offsets or nonzero padding.
pub fn sections(b: &[u8], g: Geometry) -> Result<Sections, String> {
    if !b.starts_with(MAGIC) {
        if b.len() != g.raw_len() {
            return Err(format!(
                "raw weight length {}, expected {}",
                b.len(),
                g.raw_len()
            ));
        }
        return Ok(Sections {
            f: 0..4 * g.floats,
            i: 4 * g.floats..4 * g.floats + g.integers,
            s: 4 * g.floats + g.integers..g.raw_len(),
            packed: false,
        });
    }
    if b.len() < 64 {
        return Err("truncated DFNPAIR1 header".into());
    }
    if u32at(b, 8) != 1
        || u32at(b, 12) != 64
        || u32at(b, 16) as usize != g.hidden
        || u32at(b, 20) as usize != g.floats
        || u32at(b, 24) as usize != g.integers
        || u32at(b, 28) as usize != g.scales
    {
        return Err("DFNPAIR1 geometry/version mismatch".into());
    }
    // Use canonical offsets, never trust unchecked offsets/lengths from a file.
    let f = 64..64 + 4 * g.floats;
    let i = a64(f.end)..a64(f.end) + g.integers;
    let s = a64(i.end)..a64(i.end) + 4 * g.scales;
    if u64at(b, 32) != f.start as u64
        || u64at(b, 40) != i.start as u64
        || u64at(b, 48) != s.start as u64
        || u64at(b, 56) != s.end as u64
        || b.len() != s.end
    {
        return Err("DFNPAIR1 noncanonical offsets/length".into());
    }
    if b[f.end..i.start]
        .iter()
        .chain(b[i.end..s.start].iter())
        .any(|&x| x != 0)
    {
        return Err("nonzero DFNPAIR1 padding".into());
    }
    Ok(Sections {
        f,
        i,
        s,
        packed: true,
    })
}
/// Reorders a row-major `rows × cols` int8 matrix into 8-row, 2-column tiles.
///
/// # Errors
/// If `rows` is not a positive multiple of 8, `cols` not a positive even number,
/// or `src` not `rows × cols` long.
pub fn pack_matrix(src: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    if rows == 0
        || cols == 0
        || !rows.is_multiple_of(8)
        || !cols.is_multiple_of(2)
        || rows.checked_mul(cols) != Some(src.len())
    {
        return Err("invalid pack geometry".into());
    }
    let mut dst = vec![0; src.len()];
    for r in 0..rows {
        for j in 0..cols {
            dst[(r / 8) * (8 * cols) + (j / 2) * 16 + (r % 8) * 2 + j % 2] = src[r * cols + j];
        }
    }
    Ok(dst)
}
#[cfg(test)]
pub(crate) fn unpack_matrix(src: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    if rows == 0
        || cols == 0
        || !rows.is_multiple_of(8)
        || !cols.is_multiple_of(2)
        || rows.checked_mul(cols) != Some(src.len())
    {
        return Err("invalid unpack geometry".into());
    }
    let mut dst = vec![0; src.len()];
    for r in 0..rows {
        for j in 0..cols {
            dst[r * cols + j] = src[(r / 8) * (8 * cols) + (j / 2) * 16 + (r % 8) * 2 + j % 2];
        }
    }
    Ok(dst)
}
/// A raw weight file as `DFNPAIR1`; a `DFNPAIR1` file is returned as it is.
///
/// # Errors
/// What [`sections`] refuses.
pub fn convert(raw: &[u8], g: Geometry) -> Result<Vec<u8>, String> {
    let old = sections(raw, g)?;
    if old.packed {
        return Ok(raw.to_vec());
    }
    let f = 64;
    let i = a64(f + 4 * g.floats);
    let s = a64(i + g.integers);
    let end = s + 4 * g.scales;
    let mut b = vec![0; end];
    b[..8].copy_from_slice(MAGIC);
    for (o, n) in [
        (8, 1),
        (12, 64),
        (16, g.hidden as u32),
        (20, g.floats as u32),
        (24, g.integers as u32),
        (28, g.scales as u32),
    ] {
        b[o..o + 4].copy_from_slice(&n.to_le_bytes());
    }
    for (o, n) in [(32, f), (40, i), (48, s), (56, end)] {
        b[o..o + 8].copy_from_slice(&(n as u64).to_le_bytes());
    }
    b[f..f + 4 * g.floats].copy_from_slice(&raw[old.f]);
    b[s..end].copy_from_slice(&raw[old.s]);
    let len = g.matrix_len();
    for m in 0..g.matrices() {
        let packed = pack_matrix(
            &raw[old.i.start + m * len..old.i.start + (m + 1) * len],
            3 * g.hidden,
            g.hidden,
        )?;
        b[i + m * len..i + (m + 1) * len].copy_from_slice(&packed);
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_header_validation() {
        for g in [Geometry::DFN3] {
            let raw: Vec<u8> = (0..g.raw_len()).map(|i| (i * 79 % 256) as u8).collect();
            let packed = convert(&raw, g).unwrap();
            let s = sections(&packed, g).unwrap();
            let old = sections(&raw, g).unwrap();
            assert_eq!(&packed[s.f], &raw[old.f]);
            assert_eq!(&packed[s.s], &raw[old.s]);
            for m in 0..g.matrices() {
                let k = m * g.matrix_len();
                let u = unpack_matrix(
                    &packed[s.i.start + k..s.i.start + k + g.matrix_len()],
                    3 * g.hidden,
                    g.hidden,
                )
                .unwrap();
                assert_eq!(u, raw[old.i.start + k..old.i.start + k + g.matrix_len()]);
            }
            let mut broken = packed.clone();
            broken[16] ^= 1;
            assert!(sections(&broken, g).is_err());
            assert!(sections(&packed[..packed.len() - 1], g).is_err());
        }
    }

    /// Each damaged file is refused by the check made for it, so none stands in
    /// for another that is gone.
    #[test]
    fn damaged_files_name_their_defect() {
        let g = Geometry {
            hidden: 8,
            floats: 3,
            integers: 192,
            scales: 24,
        };
        let raw = vec![1u8; g.raw_len()];
        let packed = convert(&raw, g).unwrap();
        assert!(sections(&packed, g).is_ok());
        let flipped = |at: usize| {
            let mut b = packed.clone();
            b[at] ^= 1;
            b
        };
        let mut damaged = vec![
            ("raw weight length", raw[1..].to_vec()),
            ("truncated DFNPAIR1 header", packed[..63].to_vec()),
            ("nonzero DFNPAIR1 padding", flipped(64 + 4 * g.floats)),
            ("noncanonical offsets/length", [&packed[..], &[0]].concat()),
        ];
        damaged.extend([8, 12, 16, 20, 24, 28].map(|at| ("geometry/version", flipped(at))));
        damaged.extend([32, 40, 48, 56].map(|at| ("noncanonical offsets/length", flipped(at))));
        for (k, (defect, bytes)) in damaged.iter().enumerate() {
            let error = sections(bytes, g).err().unwrap_or_default();
            assert!(error.contains(defect), "row {k}, {defect}: got {error:?}");
        }
    }
}
