//! W8A16 linear layer: int8 weights with one scale per output row, int16
//! activations with one scale per input vector, exact i32 sums
//! (`ops::matmul_w8a16`) and an f32 bias, or asymmetric uint8 activations
//! instead (`ops::matmul_w8a8`, AVX-VNNI).

/// Widest input and output of any layer.
pub const MAX_DIM: usize = 1024;

pub struct Linear {
    /// Padded to a multiple of 8 rows; pair-packed with an even column count,
    /// or quad-packed with a multiple of 4 when `sums` is set.
    w: Vec<i8>,
    /// Row sums of the int8 weights of a uint8 layer, empty otherwise.
    sums: Vec<i32>,
    scale: Vec<f32>,
    bias: Vec<f32>,
    rows: usize,
    cols: usize,
}

/// Quantized inputs of one batched product.
pub struct Work {
    q: Vec<i16>,
    q8: Vec<u8>,
    sx: Vec<f32>,
    zero: Vec<f32>,
}

impl Work {
    /// Room for `vectors` inputs of any layer.
    pub fn new(vectors: usize) -> Self {
        Self {
            q: vec![0; vectors * MAX_DIM],
            q8: vec![0; vectors * MAX_DIM],
            sx: vec![0.0; vectors],
            zero: vec![0.0; vectors],
        }
    }
}

/// A matrix quantized per row: `q` row-major `rows × cols`, the row `r` of the
/// matrix being about `q[r] · scale[r]`.
pub struct Int8 {
    pub q: Vec<i8>,
    pub scale: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl Int8 {
    /// `w` row-major `rows × cols`: each row's peak becomes ±127.
    pub fn quantize(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols);
        let mut q = vec![0i8; rows * cols];
        let mut scale = vec![1.0; rows];
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let peak = row.iter().fold(0f32, |m, v| m.max(v.abs()));
            if peak > 0.0 {
                scale[r] = peak / 127.0;
            }
            for (j, &v) in row.iter().enumerate() {
                q[r * cols + j] = (v / scale[r]).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Self {
            q,
            scale,
            rows,
            cols,
        }
    }

    /// `q` zero-padded to `rows_p × cols_p`, and the scales to `rows_p` with ones.
    fn padded(&self, rows_p: usize, cols_p: usize) -> (Vec<i8>, Vec<f32>) {
        let mut q = vec![0i8; rows_p * cols_p];
        for r in 0..self.rows {
            q[r * cols_p..r * cols_p + self.cols]
                .copy_from_slice(&self.q[r * self.cols..(r + 1) * self.cols]);
        }
        let mut scale = self.scale.clone();
        scale.resize(rows_p, 1.0);
        (q, scale)
    }
}

impl Linear {
    /// `bias` has one value per row, or none. `uint8` takes asymmetric uint8
    /// activations, which needs AVX-VNNI to be fast; else int16.
    pub fn new(m: &Int8, bias: Vec<f32>, uint8: bool) -> Self {
        let (rows, cols) = (m.rows, m.cols);
        assert!(m.q.len() == rows * cols && m.scale.len() == rows);
        assert!(rows <= MAX_DIM && cols <= MAX_DIM);
        assert!(bias.is_empty() || bias.len() == rows);
        let rows_p = rows.next_multiple_of(8);
        let (w, sums, scale) = if uint8 {
            let cols_p = cols.next_multiple_of(4);
            let (q, scale) = m.padded(rows_p, cols_p);
            let sums = q
                .chunks_exact(cols_p)
                .map(|row| row.iter().map(|&v| i32::from(v)).sum())
                .collect();
            (ops::pack_quads(&q, rows_p, cols_p), sums, scale)
        } else {
            let cols_p = cols.next_multiple_of(2);
            let (q, scale) = m.padded(rows_p, cols_p);
            let bytes: Vec<u8> = q.iter().map(|&v| v as u8).collect();
            let packed =
                ops::pack_format::pack_matrix(&bytes, rows_p, cols_p).expect("padded geometry");
            (
                packed.into_iter().map(|b| b as i8).collect(),
                Vec::new(),
                scale,
            )
        };
        Self {
            w,
            sums,
            scale,
            bias,
            rows,
            cols,
        }
    }

    /// `y[v·ys..][..rows] = W·x[v·xs..][..cols] + bias` for `v < n`. The rows
    /// padded to a multiple of 8 are written too: `ys` and the end of `y` leave
    /// room for them.
    #[inline]
    pub fn apply(&self, x: &[f32], xs: usize, y: &mut [f32], ys: usize, n: usize, work: &mut Work) {
        let rows_p = self.rows.next_multiple_of(8);
        if self.sums.is_empty() {
            let cols_p = self.cols.next_multiple_of(2);
            for v in 0..n {
                let q = &mut work.q[v * cols_p..(v + 1) * cols_p];
                work.sx[v] = ops::quantize_i16(&x[v * xs..v * xs + self.cols], q);
                q[self.cols..].fill(0);
            }
            ops::matmul_w8a16(
                y,
                ys,
                &self.w,
                &self.scale,
                &work.q,
                cols_p,
                &work.sx[..n],
                rows_p,
                cols_p,
            );
        } else {
            let cols_p = self.cols.next_multiple_of(4);
            for v in 0..n {
                let q = &mut work.q8[v * cols_p..(v + 1) * cols_p];
                (work.sx[v], work.zero[v]) = ops::quantize_u8(&x[v * xs..v * xs + self.cols], q);
                // Zero weights pad the columns, so any padding value works.
                q[self.cols..].fill(0);
            }
            ops::matmul_w8a8(
                y,
                ys,
                &self.w,
                &self.sums,
                &self.scale,
                &work.q8,
                cols_p,
                &work.sx[..n],
                &work.zero[..n],
                rows_p,
                cols_p,
            );
        }
        if !self.bias.is_empty() {
            for v in 0..n {
                for (o, b) in y[v * ys..v * ys + self.rows].iter_mut().zip(&self.bias) {
                    *o += b;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `W·x + b` in f64 over the weights and input as the layer quantizes them:
    /// int8 per row, then int16 per vector or asymmetric uint8.
    fn dequantized(w: &[f32], b: &[f32], x: &[f32], cols: usize, uint8: bool) -> Vec<f64> {
        let xq: Vec<f64> = if uint8 {
            let lo = x.iter().fold(f32::INFINITY, |m, &v| m.min(v));
            let hi = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            let scale = (hi - lo) / 255.0;
            let zero = (-lo / scale).round();
            x.iter()
                .map(|&v| {
                    let q = ((v / scale).round() + zero).clamp(0.0, 255.0);
                    f64::from(q - zero) * f64::from(scale)
                })
                .collect()
        } else {
            let scale = x.iter().fold(0f32, |m, v| m.max(v.abs())) / 16383.0;
            let inv = 1.0 / scale;
            x.iter()
                .map(|&v| f64::from((v * inv).round()) * f64::from(scale))
                .collect()
        };
        w.chunks_exact(cols)
            .zip(b)
            .map(|(row, &b)| {
                let s = row.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                let dot: f64 = row
                    .iter()
                    .zip(&xq)
                    .map(|(&w, &x)| f64::from((w / s).round()) * f64::from(s) * x)
                    .sum();
                dot + f64::from(b)
            })
            .collect()
    }

    #[test]
    fn matches_dequantized_product() {
        let (rows, cols, n) = (12, 9, 3);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let x: Vec<f32> = (0..n * cols)
            .map(|i| (i as f32 - 4.0) / 3.0 * if i % 2 == 0 { 1.0 } else { -0.5 })
            .collect();
        let bias: Vec<f32> = (0..rows).map(|r| r as f32).collect();
        for uint8 in [false, true] {
            let layer = Linear::new(&Int8::quantize(&w, rows, cols), bias.clone(), uint8);
            let ys = 16;
            let mut y = vec![0.0; n * ys];
            layer.apply(&x, cols, &mut y, ys, n, &mut Work::new(n));
            for v in 0..n {
                let want = dequantized(&w, &bias, &x[v * cols..(v + 1) * cols], cols, uint8);
                for r in 0..rows {
                    let got = f64::from(y[v * ys + r]);
                    assert!(
                        (got - want[r]).abs() < 1e-5 * want[r].abs().max(1.0),
                        "uint8 {uint8} vector {v} row {r}: {got} vs {}",
                        want[r]
                    );
                }
            }
        }
    }
}
