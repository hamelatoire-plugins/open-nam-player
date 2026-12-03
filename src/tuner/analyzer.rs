//! Turns a stream of samples into a steady pitch reading.

use super::pitch::{PitchDetector, PitchTracker};
use nice_plug::util;

/// How often the pitch is measured.
const ANALYSES_PER_SECOND: f32 = 60.0;
/// Frames quieter than this (RMS) count as silence, so hum and noise don't move the needle.
const GATE_DB: f32 = -55.0;

/// Keeps the most recent frame of input and measures its pitch at a fixed rate. Allocates only
/// in [`new()`][Self::new()], so [`push()`][Self::push()] is safe on the audio thread.
pub struct Analyzer {
    detector: PitchDetector,
    tracker: PitchTracker,
    /// The last `detector.size()` samples as a circular buffer; `ring_pos` is the oldest.
    ring: Vec<f32>,
    ring_pos: usize,
    /// The same samples in order, handed to the detector.
    frame: Vec<f32>,
    hop: usize,
    since_analysis: usize,
    freq: Option<f32>,
    level_db: f32,
}

impl Analyzer {
    pub fn new(sample_rate: f32) -> Self {
        let size = PitchDetector::frame_size_for(sample_rate);
        Self {
            detector: PitchDetector::new(size, sample_rate),
            tracker: PitchTracker::new(),
            ring: vec![0.0; size],
            ring_pos: 0,
            frame: vec![0.0; size],
            hop: (sample_rate / ANALYSES_PER_SECOND).round().max(1.0) as usize,
            since_analysis: 0,
            freq: None,
            level_db: util::MINUS_INFINITY_DB,
        }
    }

    pub fn reset(&mut self) {
        self.ring.fill(0.0);
        self.ring_pos = 0;
        self.since_analysis = 0;
        self.tracker.reset();
        self.freq = None;
        self.level_db = util::MINUS_INFINITY_DB;
    }

    /// Adds one mono sample. Returns true when this sample triggered a new measurement.
    pub fn push(&mut self, sample: f32) -> bool {
        self.ring[self.ring_pos] = sample;
        self.ring_pos = (self.ring_pos + 1) % self.ring.len();
        self.since_analysis += 1;
        if self.since_analysis < self.hop {
            return false;
        }
        self.since_analysis = 0;
        self.analyse();
        true
    }

    /// The current pitch in Hz, or `None` when no clear note is playing.
    pub fn freq(&self) -> Option<f32> {
        self.freq
    }

    /// The RMS level of the last frame in dBFS.
    pub fn level_db(&self) -> f32 {
        self.level_db
    }

    fn analyse(&mut self) {
        let (newer, older) = self.ring.split_at(self.ring_pos);
        self.frame[..older.len()].copy_from_slice(older);
        self.frame[older.len()..].copy_from_slice(newer);

        let energy = self.frame.iter().map(|x| x * x).sum::<f32>();
        self.level_db = util::gain_to_db((energy / self.frame.len() as f32).sqrt());

        let reading = if self.level_db > GATE_DB {
            self.detector.detect(&self.frame)
        } else {
            None
        };
        self.freq = self.tracker.update(reading);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    /// Feeds `seconds` of a plucked-string-like tone and returns the last reading.
    fn feed(analyzer: &mut Analyzer, freq: f32, amplitude: f32, seconds: f32, start: &mut usize) {
        let sample_rate = 48_000.0;
        let count = (seconds * sample_rate) as usize;
        for i in *start..*start + count {
            let t = i as f32 / sample_rate;
            let s = amplitude
                * (0.6 * (TAU * freq * t).sin()
                    + 0.3 * (TAU * 2.0 * freq * t).sin()
                    + 0.1 * (TAU * 3.0 * freq * t).sin());
            analyzer.push(s);
        }
        *start += count;
    }

    fn cents(a: f32, b: f32) -> f32 {
        1200.0 * (a / b).log2()
    }

    #[test]
    fn reads_a_steady_note_across_many_frames() {
        let mut analyzer = Analyzer::new(48_000.0);
        let mut t = 0;
        // Long enough to wrap the ring buffer several times.
        feed(&mut analyzer, 41.2, 0.3, 1.0, &mut t);
        let freq = analyzer.freq().expect("a note");
        assert!(cents(freq, 41.2).abs() < 1.0, "got {freq}");
        assert!(analyzer.level_db() < 0.0 && analyzer.level_db() > -20.0);
    }

    #[test]
    fn follows_a_change_of_string() {
        let mut analyzer = Analyzer::new(48_000.0);
        let mut t = 0;
        feed(&mut analyzer, 82.41, 0.3, 0.5, &mut t);
        feed(&mut analyzer, 110.0, 0.3, 0.3, &mut t);
        let freq = analyzer.freq().expect("a note");
        assert!(cents(freq, 110.0).abs() < 1.0, "got {freq}");
    }

    #[test]
    fn quiet_input_reads_no_note() {
        let mut analyzer = Analyzer::new(48_000.0);
        let mut t = 0;
        feed(&mut analyzer, 110.0, 0.0005, 0.5, &mut t);
        assert_eq!(analyzer.freq(), None);
    }

    #[test]
    fn forgets_the_note_once_it_stops() {
        let mut analyzer = Analyzer::new(48_000.0);
        let mut t = 0;
        feed(&mut analyzer, 110.0, 0.3, 0.5, &mut t);
        assert!(analyzer.freq().is_some());
        // The frame needs to empty out before the gate closes, then the tracker lets go.
        feed(&mut analyzer, 110.0, 0.0, 0.5, &mut t);
        assert_eq!(analyzer.freq(), None);
    }
}
