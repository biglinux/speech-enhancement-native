//! A fractional delay read: a 32-tap Kaiser-windowed sinc, its phases held in
//! a table and blended linearly, flat to 4 kHz at 16 kHz within -60 dB. The
//! DAF follows clock drift with it, and the plugin aligns its high band.

/// Interpolator taps, centred on the read position.
const TAPS: usize = 32;
/// Fractional positions the table holds; the read blends the two nearest.
const PHASES: usize = 128;
/// Kaiser window shape of the sinc.
const KAISER_BETA: f64 = 8.0;
/// Reads at `pos` need this many samples after `pos - delay`.
pub const LOOKAHEAD: f64 = (TAPS / 2) as f64;

/// The interpolator's table, built once.
pub struct FractionalDelay {
    table: Vec<f32>,
}

impl Default for FractionalDelay {
    fn default() -> Self {
        Self::new()
    }
}

impl FractionalDelay {
    pub fn new() -> Self {
        // Row `phase` holds the taps for a read `phase / PHASES` of a sample
        // later than the integer position; one extra row closes the table.
        let mut table = vec![0.0f32; (PHASES + 1) * TAPS];
        let half = (TAPS / 2) as f64;
        for phase in 0..=PHASES {
            let frac = phase as f64 / PHASES as f64;
            let mut sum = 0.0;
            for k in 0..TAPS {
                let x = k as f64 - half + 1.0 - frac;
                let sinc = if x == 0.0 {
                    1.0
                } else {
                    (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
                };
                let r = x / half;
                let window = if r.abs() <= 1.0 {
                    bessel_i0(KAISER_BETA * (1.0 - r * r).sqrt()) / bessel_i0(KAISER_BETA)
                } else {
                    0.0
                };
                table[phase * TAPS + k] = (sinc * window) as f32;
                sum += sinc * window;
            }
            // Unit gain at DC for every phase.
            for k in 0..TAPS {
                table[phase * TAPS + k] = (f64::from(table[phase * TAPS + k]) / sum) as f32;
            }
        }
        Self { table }
    }

    /// The sample `delay` samples (fractional, at least [`LOOKAHEAD`])
    /// before position `pos` of the ring `line`.
    pub fn read(&self, line: &[f32], pos: i64, delay: f64) -> f32 {
        let len = line.len() as i64;
        let whole = delay.floor();
        let frac = delay - whole;
        // Reading `frac` later is the phase `1 - frac` of the sample before.
        let (base, phase) = if frac == 0.0 {
            (pos - whole as i64, 0.0)
        } else {
            (pos - whole as i64 - 1, (1.0 - frac) * PHASES as f64)
        };
        let lower = phase.floor() as usize;
        let blend = (phase - lower as f64) as f32;
        let (a, b) = (
            &self.table[lower * TAPS..][..TAPS],
            &self.table[(lower + 1).min(PHASES) * TAPS..][..TAPS],
        );
        let first = (base - (TAPS / 2) as i64 + 1).rem_euclid(len) as usize;
        // The taps' samples, split where they wrap around the ring.
        let (head, tail) = if first + TAPS <= line.len() {
            (&line[first..first + TAPS], &line[..0])
        } else {
            (&line[first..], &line[..first + TAPS - line.len()])
        };
        let mut acc = 0.0f32;
        for (k, &x) in head.iter().chain(tail).enumerate() {
            acc += x * (a[k] + blend * (b[k] - a[k]));
        }
        acc
    }
}

/// The modified Bessel function of the first kind, order 0, by its series.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > 1e-12 * sum {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        k += 1.0;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sine read at a fractional delay comes back as the sine shifted by
    /// that delay.
    #[test]
    fn the_read_delays_by_a_fraction() {
        let drift = FractionalDelay::new();
        // Within -60 dB to 4 kHz, where speech and its echo are; the band
        // edge rolls off, as any short interpolator's does.
        for (freq, bound) in [
            (200.0f64, 1e-3),
            (1000.0, 1e-3),
            (4000.0, 1e-3),
            (7000.0, 2e-2),
        ] {
            let line: Vec<f32> = (0..4096)
                .map(|i| (2.0 * std::f64::consts::PI * freq * f64::from(i) / 16000.0).sin() as f32)
                .collect();
            for delay in [20.0, 20.25, 20.5, 33.875] {
                let mut err = 0.0f64;
                for pos in 1000..1200i64 {
                    let want =
                        (2.0 * std::f64::consts::PI * freq * (pos as f64 - delay) / 16000.0).sin();
                    let got = f64::from(drift.read(&line, pos, delay));
                    assert!(got.is_finite(), "{freq} Hz at {delay}: {got}");
                    err = err.max((got - want).abs());
                }
                assert!(err < bound, "{freq} Hz at {delay}: error {err:.2e}");
            }
        }
    }
}
