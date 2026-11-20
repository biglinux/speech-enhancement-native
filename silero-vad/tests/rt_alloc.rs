//! The gate runs inside the plugins' real-time `run()`: feeding input, choosing the
//! detector and setting the controls must not touch the heap, at any host block size.
#[path = "../../testdata/heap_calls.rs"]
mod heap_calls;

use heap_calls::heap_calls;
use silero_vad::{CHUNK_48K, VoiceGate};

fn tone(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.1 * (i as f32 * 0.05).sin() * (i as f32 * 0.0007).sin())
        .collect()
}

#[test]
fn gate_never_allocates() {
    for (block, firered) in [1usize, 128, 480, 1024, 4096]
        .into_iter()
        .flat_map(|b| [(b, false), (b, true)])
    {
        let mut gate = VoiceGate::new(0.0, 4096);
        // Long enough silence in the middle for the gate to restart its detector.
        let mut input = tone(CHUNK_48K * 12);
        input.extend(std::iter::repeat_n(0.0, CHUNK_48K * 36));
        input.extend(tone(CHUNK_48K * 4));
        let mut t = 0i64;
        // From construction on, as the plugins drive it: detector, depth and
        // sensitivity chosen on the audio thread, the level following its control.
        let calls = heap_calls(|| {
            gate.use_firered(firered);
            gate.set_depth(40.0);
            for (k, piece) in input.chunks(block).enumerate() {
                gate.set_sensitivity(1 + (k % 5) as u8);
                gate.feed(piece);
                for _ in piece {
                    gate.gain(t - VoiceGate::LAG as i64);
                    t += 1;
                }
            }
        });
        assert_eq!(calls, 0, "block {block}, FireRedVAD {firered} allocated");
    }
}

#[test]
fn invalid_input_is_heard_as_silence() {
    let mut gate = VoiceGate::new(40.0, 4096);
    gate.feed(&vec![f32::NAN; CHUNK_48K * 4]);
    gate.feed(&vec![f32::INFINITY; CHUNK_48K * 4]);
    let g = gate.gain(CHUNK_48K as i64 * 7);
    assert!(g.is_finite() && g <= 0.011);
}
