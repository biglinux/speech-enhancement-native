//! W8A16 linear layer: int8 weights with one scale per output row, int16
//! activations with one scale per input vector, exact i32 sums
//! (`ops::matvec_w8a16`) and an f32 bias.

/// Widest input and output of any layer.
pub const MAX_DIM: usize = 1024;

pub struct Linear {
    /// Pair-packed, padded to a multiple of 8 rows and an even column count.
    w: Vec<i8>,
    scale: Vec<f32>,
    bias: Vec<f32>,
    rows: usize,
    cols: usize,
}

/// Quantized input and padded output of one product.
pub struct Work {
    q: Vec<i16>,
    y: Vec<f32>,
}

impl Work {
    pub fn new() -> Self {
        Self {
            q: vec![0; MAX_DIM],
            y: vec![0.0; MAX_DIM],
        }
    }
}

impl Linear {
    /// `w` is row-major `rows × cols`.
    pub fn new(w: &[f32], bias: Vec<f32>, rows: usize, cols: usize) -> Self {
        assert!(w.len() == rows * cols && bias.len() == rows && rows <= MAX_DIM && cols <= MAX_DIM);
        let (rows_p, cols_p) = (rows.next_multiple_of(8), cols.next_multiple_of(2));
        let mut q = vec![0u8; rows_p * cols_p];
        let mut scale = vec![1.0; rows_p];
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let peak = row.iter().fold(0f32, |m, v| m.max(v.abs()));
            if peak > 0.0 {
                scale[r] = peak / 127.0;
            }
            for (j, &v) in row.iter().enumerate() {
                q[r * cols_p + j] = (v / scale[r]).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
        let packed = ops::pack_format::pack_matrix(&q, rows_p, cols_p).expect("padded geometry");
        Self {
            w: packed.into_iter().map(|b| b as i8).collect(),
            scale,
            bias,
            rows,
            cols,
        }
    }

    /// `y[..rows] = W·x[..cols] + bias`.
    pub fn apply(&self, x: &[f32], y: &mut [f32], work: &mut Work) {
        let cols_p = self.cols.next_multiple_of(2);
        let rows_p = self.rows.next_multiple_of(8);
        let sx = ops::quantize_i16(&x[..self.cols], &mut work.q[..self.cols]);
        work.q[self.cols..cols_p].fill(0);
        ops::matvec_w8a16(
            &mut work.y,
            &self.w,
            &self.scale,
            &work.q,
            sx,
            rows_p,
            cols_p,
        );
        for r in 0..self.rows {
            y[r] = work.y[r] + self.bias[r];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_f32_product_within_quantization() {
        let (rows, cols) = (12, 9);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 - 4.0) / 3.0).collect();
        let bias: Vec<f32> = (0..rows).map(|r| r as f32).collect();
        let layer = Linear::new(&w, bias.clone(), rows, cols);
        let mut y = vec![0.0; rows];
        layer.apply(&x, &mut y, &mut Work::new());
        // Half an int8 step per weight (peaks are 1) over the input's L1 norm, plus
        // the int16 rounding of the input.
        let l1: f32 = x.iter().map(|v| v.abs()).sum();
        for r in 0..rows {
            let exact: f32 = (0..cols).map(|j| w[r * cols + j] * x[j]).sum::<f32>() + bias[r];
            assert!(
                (y[r] - exact).abs() < 0.5 / 127.0 * l1 + 1e-3,
                "row {r}: {} vs {exact}",
                y[r]
            );
        }
    }
}
