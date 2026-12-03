//! Pitch detection with the McLeod Pitch Method (MPM).
//!
//! MPM computes the normalized square difference function (NSDF) of a frame and picks the first
//! strong peak. Unlike FFT peak-picking it finds the fundamental even when a harmonic is louder,
//! which is common on bass. The autocorrelation inside the NSDF is computed with an FFT, so a
//! frame of a few thousand samples costs well under a millisecond.
//!
//! Every buffer is allocated up front, so [`PitchDetector::detect`] is safe to call on the audio
//! thread.

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::sync::Arc;

/// The lowest pitch looked for: below a 5-string bass's low B (30.87 Hz).
pub const MIN_FREQ: f32 = 25.0;
/// The highest pitch looked for: above a guitar's 24th fret on the high E string (1318.5 Hz).
pub const MAX_FREQ: f32 = 1500.0;

/// How close a peak must be to the highest peak to be chosen. The first peak above this share
/// wins, which avoids picking a multiple of the period (an octave too low).
const PEAK_THRESHOLD: f32 = 0.9;

/// A detected pitch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pitch {
    /// The fundamental frequency in Hz.
    pub freq: f32,
    /// How periodic the frame is, from 0 to 1. Clean notes score above 0.9.
    pub clarity: f32,
}

pub struct PitchDetector {
    size: usize,
    sample_rate: f32,
    fft: Arc<dyn RealToComplex<f32>>,
    ifft: Arc<dyn ComplexToReal<f32>>,
    centered: Vec<f32>,
    time: Vec<f32>,
    spectrum: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    ifft_scratch: Vec<Complex<f32>>,
    nsdf: Vec<f32>,
}

impl PitchDetector {
    /// Creates a detector for frames of `size` samples.
    pub fn new(size: usize, sample_rate: f32) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        // Zero-padding to twice the frame size makes the FFT's circular correlation linear.
        let fft = planner.plan_fft_forward(size * 2);
        let ifft = planner.plan_fft_inverse(size * 2);
        let fft_scratch = fft.make_scratch_vec();
        let ifft_scratch = ifft.make_scratch_vec();
        Self {
            size,
            sample_rate,
            time: fft.make_input_vec(),
            spectrum: fft.make_output_vec(),
            fft,
            ifft,
            centered: vec![0.0; size],
            fft_scratch,
            ifft_scratch,
            nsdf: vec![0.0; size],
        }
    }

    /// A frame size that holds at least 2.5 periods of [`MIN_FREQ`] at this sample rate.
    pub fn frame_size_for(sample_rate: f32) -> usize {
        ((sample_rate / MIN_FREQ) * 2.5).ceil().max(1024.0) as usize
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Finds the pitch of `frame`, which must hold exactly [`size()`][Self::size()] samples.
    pub fn detect(&mut self, frame: &[f32]) -> Option<Pitch> {
        assert_eq!(frame.len(), self.size);
        let n = self.size;

        let mean = frame.iter().sum::<f32>() / n as f32;
        for (c, &x) in self.centered.iter_mut().zip(frame) {
            *c = x - mean;
        }

        // Autocorrelation r(tau) via the power spectrum.
        self.time[..n].copy_from_slice(&self.centered);
        self.time[n..].fill(0.0);
        self.fft
            .process_with_scratch(&mut self.time, &mut self.spectrum, &mut self.fft_scratch)
            .ok()?;
        for bin in self.spectrum.iter_mut() {
            *bin = Complex::new(bin.norm_sqr(), 0.0);
        }
        self.ifft
            .process_with_scratch(&mut self.spectrum, &mut self.time, &mut self.ifft_scratch)
            .ok()?;
        // `time` now holds r(tau) scaled by the FFT length; the scale cancels below.

        let min_tau = (self.sample_rate / MAX_FREQ).floor().max(1.0) as usize;
        let max_tau = ((self.sample_rate / MIN_FREQ).ceil() as usize).min(n - 2);

        // NSDF: n(tau) = 2 r(tau) / m(tau), where m(tau) is the energy of both overlapping parts.
        let mut m = 2.0 * self.centered.iter().map(|x| x * x).sum::<f32>();
        if m <= f32::EPSILON {
            return None;
        }
        // realfft doesn't normalize, so the round trip scales r by the FFT length.
        let r_scale = 1.0 / (2 * n) as f32;
        for tau in 0..=max_tau + 1 {
            if tau > 0 {
                let a = self.centered[tau - 1];
                let b = self.centered[n - tau];
                m -= a * a + b * b;
            }
            self.nsdf[tau] = if m > 0.0 {
                2.0 * self.time[tau] * r_scale / m
            } else {
                0.0
            };
        }

        let (tau, clarity) = self.pick_peak(min_tau, max_tau)?;
        Some(Pitch {
            freq: self.sample_rate / tau,
            clarity: clarity.min(1.0),
        })
    }

    /// Returns the interpolated lag and height of the chosen NSDF peak.
    fn pick_peak(&self, min_tau: usize, max_tau: usize) -> Option<(f32, f32)> {
        let nsdf = &self.nsdf;

        // Skip the lobe around lag 0, which is always the highest.
        let mut tau = 1;
        while tau <= max_tau && nsdf[tau] > 0.0 {
            tau += 1;
        }

        // One key maximum per positive region; at most a few dozen fit in the lag range.
        let mut keys = [(0usize, 0.0f32); 64];
        let mut count = 0;
        let mut best: Option<(usize, f32)> = None;
        while tau <= max_tau {
            let v = nsdf[tau];
            if v > 0.0 {
                if best.map_or(true, |(_, b)| v > b) {
                    best = Some((tau, v));
                }
            } else if let Some(key) = best.take() {
                if count < keys.len() {
                    keys[count] = key;
                    count += 1;
                }
            }
            tau += 1;
        }
        if let Some(key) = best {
            if count < keys.len() {
                keys[count] = key;
                count += 1;
            }
        }

        let keys = &keys[..count];
        let keys_in_range = || keys.iter().filter(|(t, _)| *t >= min_tau);
        let highest = keys_in_range().map(|(_, v)| *v).fold(0.0f32, f32::max);
        if highest <= 0.0 {
            return None;
        }
        let &(t, _) = keys_in_range().find(|(_, v)| *v >= PEAK_THRESHOLD * highest)?;

        // Parabolic interpolation through the peak and its neighbours.
        let (a, b, c) = (nsdf[t - 1], nsdf[t], nsdf[t + 1]);
        let denom = a - 2.0 * b + c;
        if denom.abs() < f32::EPSILON {
            return Some((t as f32, b));
        }
        let shift = 0.5 * (a - c) / denom;
        Some((t as f32 + shift, b - 0.25 * (a - c) * shift))
    }
}

/// Steadies the detector's output for display: drops unclear or quiet frames and takes the
/// median of recent readings, so one bad frame doesn't make the needle jump.
pub struct PitchTracker {
    recent: [f32; Self::LEN],
    filled: usize,
    next: usize,
    misses: u32,
}

impl PitchTracker {
    const LEN: usize = 5;
    /// Readings below this clarity are ignored.
    pub const MIN_CLARITY: f32 = 0.8;
    /// Consecutive misses after which the pitch is forgotten.
    const MAX_MISSES: u32 = 4;

    pub fn new() -> Self {
        Self {
            recent: [0.0; Self::LEN],
            filled: 0,
            next: 0,
            misses: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Feeds one reading and returns the current pitch in Hz, or `None` when there's no note.
    pub fn update(&mut self, reading: Option<Pitch>) -> Option<f32> {
        match reading {
            Some(p) if p.clarity >= Self::MIN_CLARITY => {
                // A new note (more than a semitone away from the median) restarts the window, so
                // the display follows a string change at once.
                if let Some(current) = self.median() {
                    if (12.0 * (p.freq / current).log2()).abs() > 1.0 {
                        self.filled = 0;
                        self.next = 0;
                    }
                }
                self.recent[self.next] = p.freq;
                self.next = (self.next + 1) % Self::LEN;
                self.filled = (self.filled + 1).min(Self::LEN);
                self.misses = 0;
            }
            _ => {
                self.misses += 1;
                if self.misses >= Self::MAX_MISSES {
                    self.filled = 0;
                    self.next = 0;
                }
            }
        }
        self.median()
    }

    fn median(&self) -> Option<f32> {
        if self.filled == 0 {
            return None;
        }
        let mut sorted = [0.0f32; Self::LEN];
        let values = &mut sorted[..self.filled];
        if self.filled == Self::LEN {
            values.copy_from_slice(&self.recent);
        } else {
            // While filling, the readings sit just before `next`.
            for (i, v) in values.iter_mut().enumerate() {
                *v = self.recent[(self.next + Self::LEN - self.filled + i) % Self::LEN];
            }
        }
        values.sort_by(|a, b| a.total_cmp(b));
        Some(values[values.len() / 2])
    }
}

impl Default for PitchTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn cents(a: f32, b: f32) -> f32 {
        1200.0 * (a / b).log2()
    }

    /// A tone made of `(harmonic, amplitude)` partials.
    fn tone(freq: f32, sample_rate: f32, size: usize, partials: &[(f32, f32)]) -> Vec<f32> {
        (0..size)
            .map(|i| {
                let t = i as f32 / sample_rate;
                partials
                    .iter()
                    .map(|&(h, a)| a * (TAU * freq * h * t + h).sin())
                    .sum()
            })
            .collect()
    }

    fn detect(freq: f32, sample_rate: f32, partials: &[(f32, f32)]) -> Pitch {
        let size = PitchDetector::frame_size_for(sample_rate);
        let mut detector = PitchDetector::new(size, sample_rate);
        detector
            .detect(&tone(freq, sample_rate, size, partials))
            .unwrap_or_else(|| panic!("no pitch found for {freq} Hz"))
    }

    // Open strings of a 5-string bass and a guitar, plus A4 and a high fret.
    const FREQS: [f32; 10] = [
        30.87, 41.20, 55.00, 73.42, 82.41, 110.0, 146.83, 246.94, 440.0, 1046.5,
    ];

    #[test]
    fn finds_pure_tones_within_a_cent() {
        for sample_rate in [44_100.0, 48_000.0, 96_000.0] {
            for freq in FREQS {
                let p = detect(freq, sample_rate, &[(1.0, 0.5)]);
                assert!(
                    cents(p.freq, freq).abs() < 1.0,
                    "{freq} Hz at {sample_rate}: got {} Hz",
                    p.freq
                );
                assert!(p.clarity > 0.95);
            }
        }
    }

    #[test]
    fn finds_the_fundamental_when_a_harmonic_is_louder() {
        // Like a bass string picked near the bridge: a weak fundamental and strong overtones.
        let partials = [(1.0, 0.25), (2.0, 1.0), (3.0, 0.6), (4.0, 0.3)];
        for freq in FREQS {
            let p = detect(freq, 48_000.0, &partials);
            assert!(
                cents(p.freq, freq).abs() < 2.0,
                "{freq} Hz: got {} Hz",
                p.freq
            );
        }
    }

    #[test]
    fn finds_a_detuned_string() {
        let freq = 82.41 * 2f32.powf(13.0 / 1200.0); // E2, 13 cents sharp
        let p = detect(freq, 48_000.0, &[(1.0, 0.6), (2.0, 0.4)]);
        assert!(cents(p.freq, freq).abs() < 1.0);
    }

    #[test]
    fn finds_nothing_in_silence() {
        let mut detector = PitchDetector::new(4096, 48_000.0);
        assert_eq!(detector.detect(&[0.0; 4096]), None);
    }

    #[test]
    fn noise_is_unclear() {
        let mut detector = PitchDetector::new(4096, 48_000.0);
        // A simple LCG, so the test needs no extra dependency.
        let mut state = 12345u32;
        let noise: Vec<f32> = (0..4096)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / (1 << 24) as f32 - 0.5
            })
            .collect();
        let clarity = detector.detect(&noise).map_or(0.0, |p| p.clarity);
        assert!(clarity < PitchTracker::MIN_CLARITY, "clarity {clarity}");
    }

    #[test]
    fn tracker_ignores_one_bad_reading() {
        let mut tracker = PitchTracker::new();
        let good = Some(Pitch { freq: 110.0, clarity: 0.95 });
        for _ in 0..4 {
            tracker.update(good);
        }
        let glitch = Some(Pitch { freq: 111.0, clarity: 0.95 });
        tracker.update(glitch);
        assert_eq!(tracker.update(good), Some(110.0));
    }

    #[test]
    fn tracker_follows_a_new_note_at_once() {
        let mut tracker = PitchTracker::new();
        for _ in 0..5 {
            tracker.update(Some(Pitch { freq: 110.0, clarity: 0.95 }));
        }
        let next = tracker.update(Some(Pitch { freq: 146.8, clarity: 0.95 }));
        assert_eq!(next, Some(146.8));
    }

    #[test]
    fn tracker_forgets_the_note_after_silence() {
        let mut tracker = PitchTracker::new();
        tracker.update(Some(Pitch { freq: 110.0, clarity: 0.95 }));
        for _ in 0..3 {
            assert_eq!(tracker.update(None), Some(110.0));
        }
        assert_eq!(tracker.update(None), None);
    }
}
