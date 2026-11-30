//! The tone stack after the model, the high-pass before it, and the noise gate (ADR 0005).

use std::f32::consts::PI;

/// Bass shelf, Middle peak and Treble shelf frequencies.
pub const BASS_HZ: f32 = 120.0;
pub const MIDDLE_HZ: f32 = 650.0;
pub const TREBLE_HZ: f32 = 2_800.0;
const MIDDLE_Q: f32 = 0.7;
/// The most the tone controls cut or boost.
pub const TONE_RANGE_DB: f32 = 12.0;

/// A biquad's coefficients, normalised so `a0` is 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coefficients {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
}

impl Coefficients {
    pub const IDENTITY: Self = Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0 };

    fn normalised(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Self {
        Self { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
    }

    /// A low shelf with a slope of 1, from the Audio EQ Cookbook.
    pub fn low_shelf(hz: f32, db: f32, sample_rate: f32) -> Self {
        if db.abs() < 0.01 {
            return Self::IDENTITY;
        }
        let a = 10f32.powf(db / 40.0);
        let w = 2.0 * PI * hz.min(sample_rate * 0.45) / sample_rate;
        let (cos, alpha) = (w.cos(), w.sin() / 2.0 * 2f32.sqrt());
        let s = 2.0 * a.sqrt() * alpha;
        Self::normalised(
            a * ((a + 1.0) - (a - 1.0) * cos + s),
            2.0 * a * ((a - 1.0) - (a + 1.0) * cos),
            a * ((a + 1.0) - (a - 1.0) * cos - s),
            (a + 1.0) + (a - 1.0) * cos + s,
            -2.0 * ((a - 1.0) + (a + 1.0) * cos),
            (a + 1.0) + (a - 1.0) * cos - s,
        )
    }

    /// A high shelf with a slope of 1.
    pub fn high_shelf(hz: f32, db: f32, sample_rate: f32) -> Self {
        if db.abs() < 0.01 {
            return Self::IDENTITY;
        }
        let a = 10f32.powf(db / 40.0);
        let w = 2.0 * PI * hz.min(sample_rate * 0.45) / sample_rate;
        let (cos, alpha) = (w.cos(), w.sin() / 2.0 * 2f32.sqrt());
        let s = 2.0 * a.sqrt() * alpha;
        Self::normalised(
            a * ((a + 1.0) + (a - 1.0) * cos + s),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * cos),
            a * ((a + 1.0) + (a - 1.0) * cos - s),
            (a + 1.0) - (a - 1.0) * cos + s,
            2.0 * ((a - 1.0) - (a + 1.0) * cos),
            (a + 1.0) - (a - 1.0) * cos - s,
        )
    }

    /// A peak or dip.
    pub fn peak(hz: f32, db: f32, q: f32, sample_rate: f32) -> Self {
        if db.abs() < 0.01 {
            return Self::IDENTITY;
        }
        let a = 10f32.powf(db / 40.0);
        let w = 2.0 * PI * hz.min(sample_rate * 0.45) / sample_rate;
        let (cos, alpha) = (w.cos(), w.sin() / (2.0 * q));
        Self::normalised(1.0 + alpha * a, -2.0 * cos, 1.0 - alpha * a, 1.0 + alpha / a, -2.0 * cos, 1.0 - alpha / a)
    }

    /// A 12 dB per octave high-pass, Butterworth.
    pub fn high_pass(hz: f32, sample_rate: f32) -> Self {
        let w = 2.0 * PI * hz / sample_rate;
        let (cos, alpha) = (w.cos(), w.sin() / (2.0 * std::f32::consts::FRAC_1_SQRT_2));
        Self::normalised((1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0, 1.0 + alpha, -2.0 * cos, 1.0 - alpha)
    }

    pub fn bass(db: f32, sample_rate: f32) -> Self {
        Self::low_shelf(BASS_HZ, db, sample_rate)
    }

    pub fn middle(db: f32, sample_rate: f32) -> Self {
        Self::peak(MIDDLE_HZ, db, MIDDLE_Q, sample_rate)
    }

    pub fn treble(db: f32, sample_rate: f32) -> Self {
        Self::high_shelf(TREBLE_HZ, db, sample_rate)
    }

    /// The gain in dB at `hz`, for the editor's tone curve.
    pub fn gain_db(&self, hz: f32, sample_rate: f32) -> f32 {
        let w = 2.0 * PI * hz / sample_rate;
        let (c1, s1, c2, s2) = (w.cos(), w.sin(), (2.0 * w).cos(), (2.0 * w).sin());
        let num = ((self.b0 + self.b1 * c1 + self.b2 * c2).powi(2) + (self.b1 * s1 + self.b2 * s2).powi(2)).sqrt();
        let den = ((1.0 + self.a1 * c1 + self.a2 * c2).powi(2) + (self.a1 * s1 + self.a2 * s2).powi(2)).sqrt();
        20.0 * (num / den).max(1e-6).log10()
    }
}

/// One biquad in transposed direct form II.
#[derive(Clone, Copy, Debug, Default)]
pub struct Biquad {
    s1: f32,
    s2: f32,
}

impl Biquad {
    #[inline]
    pub fn process(&mut self, c: &Coefficients, x: f32) -> f32 {
        let y = c.b0 * x + self.s1;
        self.s1 = c.b1 * x - c.a1 * y + self.s2;
        self.s2 = c.b2 * x - c.a2 * y;
        y
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// The lowest Gate setting, where it reads "Off".
pub const GATE_OFF_DB: f32 = -100.0;
pub const GATE_MAX_DB: f32 = -20.0;
/// How far below the threshold the input must fall before the gate closes.
const HYSTERESIS_DB: f32 = 6.0;
const HOLD_SECONDS: f32 = 0.05;
const OPEN_SECONDS: f32 = 0.001;
const CLOSE_SECONDS: f32 = 0.08;

/// A noise gate on the model's input, so the amp doesn't amplify the guitar's hiss and hum while
/// nothing's played. Opens at once when the input passes the threshold and closes smoothly once
/// it's been under it for a moment.
#[derive(Clone, Debug)]
pub struct Gate {
    envelope: f32,
    gain: f32,
    held: usize,
    open: bool,
    sample_rate: f32,
}

impl Gate {
    pub fn new(sample_rate: f32) -> Self {
        Self { envelope: 0.0, gain: 1.0, held: 0, open: true, sample_rate }
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.sample_rate);
    }

    /// The gain to apply to `x` for a threshold of `threshold_db`.
    #[inline]
    pub fn gain(&mut self, x: f32, threshold_db: f32) -> f32 {
        if threshold_db <= GATE_OFF_DB {
            self.gain = 1.0;
            self.open = true;
            return 1.0;
        }
        let sr = self.sample_rate;
        // A peak follower that falls by about 1 dB per millisecond.
        let level = x.abs();
        self.envelope = if level > self.envelope { level } else { self.envelope * (-1.0 / (0.01 * sr)).exp() };
        let open_at = 10f32.powf(threshold_db / 20.0);
        let close_at = 10f32.powf((threshold_db - HYSTERESIS_DB) / 20.0);
        if self.envelope >= open_at {
            self.open = true;
            self.held = (HOLD_SECONDS * sr) as usize;
        } else if self.envelope < close_at {
            if self.held > 0 {
                self.held -= 1;
            } else {
                self.open = false;
            }
        }
        let (target, seconds) = if self.open { (1.0, OPEN_SECONDS) } else { (0.0, CLOSE_SECONDS) };
        let coefficient = 1.0 - (-1.0 / (seconds * sr)).exp();
        self.gain += (target - self.gain) * coefficient;
        self.gain
    }

    /// How open the gate is, from 0 to 1, for the editor's light.
    pub fn openness(&self) -> f32 {
        self.gain
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tone_controls_boost_and_cut_where_they_should() {
        let sr = 48_000.0;
        let bass = Coefficients::bass(6.0, sr);
        assert!((bass.gain_db(20.0, sr) - 6.0).abs() < 0.3);
        assert!(bass.gain_db(5_000.0, sr).abs() < 0.1);
        let treble = Coefficients::treble(-6.0, sr);
        assert!((treble.gain_db(15_000.0, sr) + 6.0).abs() < 0.5);
        assert!(treble.gain_db(100.0, sr).abs() < 0.1);
        let middle = Coefficients::middle(9.0, sr);
        assert!((middle.gain_db(MIDDLE_HZ, sr) - 9.0).abs() < 0.05);
        assert_eq!(Coefficients::middle(0.0, sr), Coefficients::IDENTITY);
    }

    #[test]
    fn filters_the_signal_like_its_response() {
        let sr = 48_000.0;
        let c = Coefficients::treble(8.0, sr);
        let mut f = Biquad::default();
        let x: Vec<f32> = (0..48_000).map(|i| (2.0 * PI * 6_000.0 * i as f32 / sr).sin()).collect();
        let y: Vec<f32> = x.iter().map(|&v| f.process(&c, v)).collect();
        // RMS, since a 6 kHz sine's samples miss its peaks.
        let tail = &y[24_000..];
        let amplitude = (tail.iter().map(|v| v * v).sum::<f32>() / tail.len() as f32).sqrt() * 2f32.sqrt();
        let expected = 10f32.powf(c.gain_db(6_000.0, sr) / 20.0);
        assert!((amplitude - expected).abs() < 0.02, "{amplitude} against {expected}");
    }

    #[test]
    fn gate_closes_on_quiet_input_and_opens_on_playing() {
        let sr = 48_000.0;
        let mut g = Gate::new(sr);
        let mut last = 1.0;
        for _ in 0..(sr as usize / 2) {
            last = g.gain(0.0005, -50.0); // -66 dB of hiss
        }
        assert!(last < 0.01, "closed: {last}");
        for _ in 0..(sr as usize / 100) {
            last = g.gain(0.3, -50.0);
        }
        assert!(last > 0.99, "open: {last}");
        let mut off = Gate::new(sr);
        assert_eq!(off.gain(0.0, GATE_OFF_DB), 1.0);
    }
}
