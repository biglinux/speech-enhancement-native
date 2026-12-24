//! A kernel refuses a buffer one value short of what its dimensions need, and a
//! dimension its SIMD paths do not take: past those checks they read and write
//! without bounds.
#![expect(
    clippy::disallowed_methods,
    reason = "the test asks whether each call panics"
)]

use std::panic::{AssertUnwindSafe, catch_unwind};

/// `call` takes the lengths of a kernel's buffers: it accepts `exact` and panics
/// with any one of them a value shorter.
fn refuses_short(kernel: &str, exact: &[usize], call: impl Fn(&[usize])) {
    call(exact);
    for i in 0..exact.len() {
        let mut lengths = exact.to_vec();
        lengths[i] -= 1;
        let refused = catch_unwind(AssertUnwindSafe(|| call(&lengths))).is_err();
        assert!(refused, "{kernel} took buffer {i} a value short");
    }
}

fn f(len: usize) -> Vec<f32> {
    vec![0.5; len]
}

/// `call` panics with `message`, its own check's: past that check a kernel can
/// write out of bounds and still panic on a later slice.
fn refuses_with(message: &str, call: impl FnOnce()) {
    let panic = catch_unwind(AssertUnwindSafe(call)).expect_err(message);
    let text = panic
        .downcast_ref::<&str>()
        .map(ToString::to_string)
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .expect("the panic carries a message");
    assert!(text.contains(message), "{text}, not {message}");
}

#[test]
fn integer_products_refuse_other_dimensions() {
    // The buffers hold the next dimensions the kernels take, so only the check
    // of the dimensions refuses.
    let (w, sums, s) = (vec![1i8; 1024], vec![0i32; 32], f(32));
    for (rows, cols) in [(12, 8), (0, 8), (8, 7), (8, 0)] {
        refuses_with("is_multiple_of(8)", || {
            ops::matvec_w8a16(&mut f(32), &w, &s, &[1; 32], 0.5, rows, cols);
        });
        refuses_with("is_multiple_of(8)", || {
            let (y, q) = (&mut f(64), &[1; 64]);
            ops::matmul_w8a16(y, 32, &w, &s, q, 32, &[0.5; 2], rows, cols);
        });
    }
    for (rows, cols) in [(12, 8), (0, 8), (8, 6), (8, 0)] {
        refuses_with("is_multiple_of(8)", || {
            let (y, q, x) = (&mut f(64), &[1; 64], &[0.5; 2]);
            ops::matmul_w8a8(y, 32, &w, &sums, &s, q, 32, x, x, rows, cols, 127);
        });
    }
}

#[test]
fn rotation_refuses_other_lengths() {
    for len in [0, 4, 12, 63, 8192] {
        refuses_with("rotate:", || ops::rotation::rotate(&mut f(len)));
    }
}

#[test]
fn integer_products_refuse_short_buffers() {
    let (rows, cols) = (24, 12);
    refuses_short("matvec_w8a16", &[rows, rows * cols, rows, cols], |l| {
        let (w, q) = (vec![1i8; l[1]], vec![1i16; l[3]]);
        ops::matvec_w8a16(&mut f(l[0]), &w, &f(l[2]), &q, 0.5, rows, cols);
    });
    for n in [1, 4, 7] {
        let (y, q) = ((n - 1) * 32 + rows, (n - 1) * 16 + cols);
        refuses_short("matmul_w8a16", &[y, rows * cols, rows, q], |l| {
            let (w, q) = (vec![1i8; l[1]], vec![1i16; l[3]]);
            ops::matmul_w8a16(&mut f(l[0]), 32, &w, &f(l[2]), &q, 16, &f(n), rows, cols);
        });
        for peak in [127, 255] {
            refuses_short("matmul_w8a8", &[y, rows * cols, rows, rows, q, n], |l| {
                let (w, sums, q) = (vec![1i8; l[1]], vec![12i32; l[2]], vec![1u8; l[4]]);
                let (s, sx, zero) = (f(l[3]), f(n), f(l[5]));
                let y = &mut f(l[0]);
                ops::matmul_w8a8(y, 32, &w, &sums, &s, &q, 16, &sx, &zero, rows, cols, peak);
            });
        }
    }
}

#[test]
fn quantizers_refuse_short_buffers() {
    let x = f(64);
    refuses_with("quantize_i16: output too short", || {
        ops::quantize_i16(&x, &mut [0; 63]);
    });
    refuses_with("quantize_u8: output too short", || {
        ops::quantize_u8(&x, &mut [0; 63], 255);
    });
    refuses_short("quantize_rotated", &[64, 64], |l| {
        ops::rotation::quantize_rotated(&x, &mut f(l[0]), &mut vec![0; l[1]], 255);
    });
}

#[test]
fn float_products_refuse_short_buffers() {
    let (m, n) = (9, 40);
    refuses_short("matvec_t", &[n, m * n, m], |l| {
        ops::matvec_t(&mut f(l[0]), &f(l[1]), &f(l[2]), m, n);
    });
    let rows = 7;
    let lengths = [rows * n, m * n, (rows - 1) * 4 + m];
    refuses_short("matmul_t", &lengths, |l| {
        ops::matmul_t(&mut f(l[0]), &f(l[1]), &f(l[2]), 4, rows, m, n);
    });
    let (c_in, c_out, width) = (3, 5, 33);
    let lengths = [c_out * width, c_in * width, c_out * c_in, c_out];
    refuses_short("pointwise_conv2d", &lengths, |l| {
        let (x, w, b) = (f(l[1]), f(l[2]), f(l[3]));
        ops::pointwise_conv2d(&mut f(l[0]), &x, &w, &b, c_in, c_out, width);
    });
    let (co, of) = (16, 8);
    let lengths = [(of - 1) * 20 + 2 + co, of * co, 3 * co, co];
    refuses_short("depthwise_1x3", &lengths, |l| {
        let (x, w, b) = (f(l[1]), f(l[2]), f(l[3]));
        ops::depthwise_1x3(&mut f(l[0]), &x, &w, &b, co, of, of, 1, 1, 20, 2);
    });
}

#[test]
fn recurrent_cells_refuse_short_buffers() {
    let hs = 16;
    refuses_short("gru_update", &[3 * hs, 3 * hs, 6 * hs], |l| {
        ops::gru_update(&mut f(hs), &f(l[0]), &f(l[1]), &f(l[2]));
    });
    let input = 8;
    let lengths = [
        hs,
        input,
        3 * hs * input,
        3 * hs,
        3 * hs * hs,
        3 * hs,
        6 * hs,
        6 * hs,
        hs,
    ];
    refuses_short("gru_cell_packed", &lengths, |l| {
        let (h, x, b) = (&mut f(l[0]), &f(l[1]), &f(l[6]));
        let (wq, ws, rq, rs) = (&vec![1; l[2]], &f(l[3]), &vec![1; l[4]], &f(l[5]));
        let (scratch, xq16) = (&mut f(l[7]), &mut vec![0; l[8]]);
        ops::gru_cell_packed(h, x, wq, ws, rq, rs, b, hs, input, scratch, xq16);
    });
    let (nin, nh) = (5, 8);
    let gates = 3 * nh;
    let lengths = [nin * 8, nh * 8, gates * nin, gates * nh, gates, gates];
    refuses_short("gru8", &lengths, |l| {
        let (wih, whh, bih, bhh) = (f(l[2]), f(l[3]), f(l[4]), f(l[5]));
        ops::gru8(&f(l[0]), nin, &mut f(l[1]), nh, &wih, &whh, &bih, &bhh);
    });
}

/// 4096 columns of 255 · 128 are the most an i32 sum holds with room for its offset.
#[test]
fn uint8_layer_refuses_more_columns() {
    let layer = |cols| {
        let m = ops::linear::Int8::quantize(&f(cols), 1, cols);
        catch_unwind(|| ops::linear::Linear::new(&m, Vec::new(), true)).is_ok()
    };
    assert!(layer(4096));
    assert!(!layer(4097));
}
