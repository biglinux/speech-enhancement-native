//! W8A16 linear layer: int8 weights with one scale per output row, int16
//! activations with one scale per input vector, exact i32 sums
//! (`crate::matmul_w8a16`) and an f32 bias, or asymmetric uint8 activations
//! instead (`crate::matmul_w8a8`, AVX-VNNI).

/// Columns whose int16 product sums exactly in i32: 1024 · 127 · 16383 < 2³¹. A
/// wider layer sums such parts in f32, each with its own activation scale.
const PART: usize = 1024;

/// A layer of [`Int8`] rows applied to batches of vectors.
pub struct Linear {
    /// Padded to a multiple of 8 rows. Pair-packed parts of [`PART`] columns,
    /// each an even count, one after another; or one quad-packed matrix with a
    /// multiple of 4 columns when `sums` is set.
    w: Vec<i8>,
    /// Row sums of the int8 weights of a uint8 layer, empty otherwise.
    sums: Vec<i32>,
    scale: Vec<f32>,
    bias: Vec<f32>,
    rows: usize,
    cols: usize,
}

/// Quantized inputs of one batched product, and the partial sums of a wide one.
pub struct Work {
    q: Vec<i16>,
    q8: Vec<u8>,
    sx: Vec<f32>,
    zero: Vec<f32>,
    partial: Vec<f32>,
}

impl Work {
    /// Room for `vectors` inputs of layers of at most `cols` columns and `rows`
    /// rows.
    #[must_use]
    pub fn new(vectors: usize, cols: usize, rows: usize) -> Self {
        let wide = cols > PART;
        Self {
            q: vec![0; vectors * cols.min(PART).next_multiple_of(4)],
            q8: vec![0; vectors * cols.next_multiple_of(4)],
            sx: vec![0.0; vectors],
            zero: vec![0.0; vectors],
            partial: vec![
                0.0;
                if wide {
                    vectors * rows.next_multiple_of(8)
                } else {
                    0
                }
            ],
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
    ///
    /// # Panics
    /// If `w` does not hold `rows × cols` values.
    #[must_use]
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

    /// Columns `c0..c1` zero-padded to `rows_p × cols_p`.
    fn padded(&self, c0: usize, c1: usize, rows_p: usize, cols_p: usize) -> Vec<i8> {
        let mut q = vec![0i8; rows_p * cols_p];
        for r in 0..self.rows {
            q[r * cols_p..r * cols_p + c1 - c0]
                .copy_from_slice(&self.q[r * self.cols + c0..r * self.cols + c1]);
        }
        q
    }
}

impl Linear {
    /// `bias` has one value per row, or none. `uint8` takes asymmetric uint8
    /// activations, which needs AVX-VNNI to be fast, and at most 4096 columns;
    /// else int16.
    ///
    /// # Panics
    /// If `m` is not `rows × cols` values with a scale per row, has no rows or
    /// columns, or `bias` is neither empty nor one value per row.
    #[must_use]
    pub fn new(m: &Int8, bias: Vec<f32>, uint8: bool) -> Self {
        let (rows, cols) = (m.rows, m.cols);
        assert!(m.q.len() == rows * cols && m.scale.len() == rows && rows > 0 && cols > 0);
        assert!(bias.is_empty() || bias.len() == rows);
        let rows_p = rows.next_multiple_of(8);
        let mut scale = m.scale.clone();
        scale.resize(rows_p, 1.0);
        let (w, sums) = if uint8 {
            assert!(cols <= 4096, "a uint8 layer takes at most 4096 columns");
            let cols_p = cols.next_multiple_of(4);
            let q = m.padded(0, cols, rows_p, cols_p);
            let sums = q
                .chunks_exact(cols_p)
                .map(|row| row.iter().map(|&v| i32::from(v)).sum())
                .collect();
            (crate::pack_quads(&q, rows_p, cols_p), sums)
        } else {
            let mut w = Vec::with_capacity(rows_p * cols.next_multiple_of(2));
            for c0 in (0..cols).step_by(PART) {
                let c1 = cols.min(c0 + PART);
                let cols_p = (c1 - c0).next_multiple_of(2);
                let bytes: Vec<u8> = m
                    .padded(c0, c1, rows_p, cols_p)
                    .iter()
                    .map(|&v| v as u8)
                    .collect();
                let packed = crate::pack_format::pack_matrix(&bytes, rows_p, cols_p)
                    .expect("padded geometry");
                w.extend(packed.into_iter().map(|b| b as i8));
            }
            (w, Vec::new())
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

    /// Output values per vector.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Input values per vector.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// `y[v·ys..][..rows] = W·x[v·xs..][..cols] + bias` for `v < n`. The rows
    /// padded to a multiple of 8 are written too: `ys` and the end of `y` leave
    /// room for them.
    ///
    /// # Panics
    /// If `work` has no room for `n` vectors of this layer, or `x` and `y` are
    /// shorter than the strides need.
    #[inline]
    pub fn apply(&self, x: &[f32], xs: usize, y: &mut [f32], ys: usize, n: usize, work: &mut Work) {
        if n == 0 {
            return;
        }
        let rows_p = self.rows.next_multiple_of(8);
        if self.sums.is_empty() {
            let mut packed = 0;
            for c0 in (0..self.cols).step_by(PART) {
                let c1 = self.cols.min(c0 + PART);
                let cols_p = (c1 - c0).next_multiple_of(2);
                for v in 0..n {
                    let q = &mut work.q[v * cols_p..(v + 1) * cols_p];
                    work.sx[v] = crate::quantize_i16(&x[v * xs + c0..v * xs + c1], q);
                    q[c1 - c0..].fill(0);
                }
                let w = &self.w[packed..packed + rows_p * cols_p];
                packed += rows_p * cols_p;
                if c0 == 0 {
                    crate::matmul_w8a16(
                        y,
                        ys,
                        w,
                        &self.scale,
                        &work.q,
                        cols_p,
                        &work.sx[..n],
                        rows_p,
                        cols_p,
                    );
                } else {
                    let part = &mut work.partial[..n * rows_p];
                    crate::matmul_w8a16(
                        part,
                        rows_p,
                        w,
                        &self.scale,
                        &work.q,
                        cols_p,
                        &work.sx[..n],
                        rows_p,
                        cols_p,
                    );
                    for v in 0..n {
                        for (o, p) in y[v * ys..v * ys + self.rows]
                            .iter_mut()
                            .zip(&part[v * rows_p..])
                        {
                            *o += p;
                        }
                    }
                }
            }
        } else {
            let cols_p = self.cols.next_multiple_of(4);
            for v in 0..n {
                let q = &mut work.q8[v * cols_p..(v + 1) * cols_p];
                (work.sx[v], work.zero[v]) = crate::quantize_u8(&x[v * xs..v * xs + self.cols], q);
                // Zero weights pad the columns, so any padding value works.
                q[self.cols..].fill(0);
            }
            crate::matmul_w8a8(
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
            x.chunks(PART)
                .flat_map(|part| {
                    let scale = part.iter().fold(0f32, |m, v| m.max(v.abs())) / 16383.0;
                    let inv = 1.0 / scale;
                    part.iter()
                        .map(move |&v| f64::from((v * inv).round()) * f64::from(scale))
                })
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
        for cols in [9, 1500] {
            matches_dequantized(cols);
        }
    }

    /// `cols` past [`PART`] sums two int16 parts, each with its own scale.
    fn matches_dequantized(cols: usize) {
        let (rows, n) = (12, 3);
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
            layer.apply(&x, cols, &mut y, ys, n, &mut Work::new(n, cols, rows));
            for v in 0..n {
                let want = dequantized(&w, &bias, &x[v * cols..(v + 1) * cols], cols, uint8);
                for r in 0..rows {
                    let got = f64::from(y[v * ys + r]);
                    assert!(
                        (got - want[r]).abs() < 1e-5 * want[r].abs().max(1.0),
                        "uint8 {uint8} cols {cols} vector {v} row {r}: {got} vs {}",
                        want[r]
                    );
                }
            }
        }
    }
}
