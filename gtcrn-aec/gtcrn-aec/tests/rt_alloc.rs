//! Real-time gate: `Daf::process` and `Streamer::process_hop` run on the
//! PipeWire data thread and must not touch the heap after warm-up, also on the
//! first call from a thread other than the one that built them. A counting
//! global allocator is armed around runs long enough for a GCC-PHAT update.
#[path = "../../../testdata/heap_calls.rs"]
mod heap_calls;
#[path = "../src/test_model.rs"]
mod test_model;

use gtcrn_aec::daf::Daf;
use gtcrn_aec::{Model, Streamer};
use heap_calls::heap_calls;

const HOP: usize = Streamer::HOP;

/// Deterministic echo plus near-end speech stand-in, `n` samples at 16 kHz.
fn fixed_io(n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut seed = 1234u32;
    let mut rng = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 9) as f32 / 8_388_608.0 - 1.0
    };
    let reference: Vec<f32> = (0..n)
        .map(|i| 0.3 * (i as f32 * 0.02).sin() + 0.1 * rng())
        .collect();
    let delay = 137;
    let mic: Vec<f32> = (0..n)
        .map(|i| {
            let echo = if i >= delay {
                0.5 * reference[i - delay]
            } else {
                0.0
            };
            echo + 0.2 * (i as f32 * 0.011).sin() + 0.02 * rng()
        })
        .collect();
    (mic, reference)
}

#[test]
fn warm_daf_process_never_allocates() {
    let m = test_model::model();
    let mut daf = Daf::new(&m.w).expect("daf");
    let block = 128;
    let (mic, reference) = fixed_io(64_000);
    let mut e = vec![0.0f32; block];
    let mut y = vec![0.0f32; block];
    let mut blocks = mic.chunks_exact(block).zip(reference.chunks_exact(block));
    // 200 blocks pass the first GCC-PHAT update (16384 samples); the next
    // 200 contain another one (every 8000 samples).
    for (mic, reference) in blocks.by_ref().take(200) {
        daf.process(mic, reference, block, &mut e, &mut y);
    }
    let calls = heap_calls(|| {
        for (mic, reference) in blocks.take(200) {
            daf.process(mic, reference, block, &mut e, &mut y);
        }
    });
    assert_eq!(calls, 0, "Daf::process used the heap");
}

#[test]
fn warm_process_hop_never_allocates() {
    let m = test_model::model();
    let mut s = Streamer::new(&m).unwrap();
    let (mic, reference) = fixed_io(HOP * 550);
    let mut hops = mic.as_chunks().0.iter().zip(reference.as_chunks().0);
    // 400 hops lock the echo's delay, so the measured ones run the residual
    // suppressor's whole path.
    for (mic, reference) in hops.by_ref().take(400) {
        s.process_hop(&m, mic, reference);
    }
    assert!(s.echo_delay().is_some(), "the delay did not lock");
    let calls = heap_calls(|| {
        for (mic, reference) in hops {
            s.process_hop(&m, mic, reference);
        }
    });
    assert_eq!(calls, 0, "Streamer::process_hop used the heap");
}

// The plugin builds the streamer on the main thread and PipeWire runs it on the
// data thread, so its scratch must belong to the instance, not to a thread.
#[test]
fn other_thread_first_hops_never_allocate() {
    let m = test_model::model();
    let mut s = Streamer::new(&m).unwrap();
    let (mic, reference) = fixed_io(HOP * 450);
    for (mic, reference) in mic
        .as_chunks()
        .0
        .iter()
        .zip(reference.as_chunks().0)
        .take(400)
    {
        s.process_hop(&m, mic, reference);
    }
    assert!(s.echo_delay().is_some(), "the delay did not lock");
    let calls = std::thread::spawn(move || {
        let hops = mic.as_chunks().0.iter().zip(reference.as_chunks().0);
        heap_calls(|| {
            for (mic, reference) in hops.skip(400) {
                s.process_hop(&m, mic, reference);
            }
        })
    })
    .join()
    .unwrap();
    assert_eq!(
        calls, 0,
        "process_hop used the heap on its first calls from a new thread"
    );
}
