//! The native network against the ONNX release on a window of the shared test
//! speech, built as `tools/reference.py` builds it.

use pyannote_segmentation::{CLASSES, FRAMES, SAMPLE_RATE, WINDOW, segment};

fn speech(name: &str) -> Vec<f32> {
    let path = format!("{}/../testdata/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .as_chunks::<2>()
        .0
        .iter()
        .step_by(3)
        .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
        .collect()
}

fn window() -> Vec<f32> {
    let mut x = vec![0.0f32; WINDOW];
    for (name, at, gain) in [
        ("speech.pcm", 0.5, 1.0),
        ("continuous-speech.pcm", 2.0, 1.0),
        ("speech.pcm", 6.0, 0.5),
    ] {
        let start = (at * SAMPLE_RATE as f64) as usize;
        for (d, s) in x[start..].iter_mut().zip(speech(name)) {
            *d += gain * s;
        }
    }
    let mut state: u64 = 1;
    for v in &mut x {
        state = (state * 1_664_525 + 1_013_904_223) % (1 << 32);
        *v += (((state >> 8) as f64 / f64::from(1 << 24) - 0.5) * 0.002) as f32;
    }
    x
}

// Within float rounding of the release, and the same class for every frame.
#[test]
fn matches_the_release() {
    let bytes = include_bytes!("fixtures/expected.f32");
    let want: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(want.len(), FRAMES * CLASSES);
    let mut got = vec![0.0; FRAMES * CLASSES];
    segment(&window(), &mut got);
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let argmax = |r: &[f32; CLASSES]| (0..CLASSES).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap();
    let same = got
        .as_chunks::<CLASSES>()
        .0
        .iter()
        .zip(want.as_chunks::<CLASSES>().0)
        .filter(|(a, b)| argmax(a) == argmax(b))
        .count();
    assert!(worst < 2e-3, "largest difference {worst}");
    assert_eq!(same, FRAMES, "frames of another class");
}
