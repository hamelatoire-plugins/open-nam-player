//! A guitar tuner that listens to the input before the model (ADR 0014).
//!
//! The pitch detector and the analyzer are copied from Open Guitar Tuner, not depended on, so
//! each plugin builds on its own. They only read the samples: the output is never changed here.

pub mod analyzer;
pub mod pitch;

pub use analyzer::Analyzer;

const NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

/// The reference pitch the tuner measures against: A4 at 440 Hz.
const A4: f32 = 440.0;

/// The nearest equal-tempered note to `freq`: its MIDI number, and how far the pitch is from it
/// in cents, positive when sharp.
pub fn nearest_note(freq: f32) -> (i32, f32) {
    let midi = 69.0 + 12.0 * (freq / A4).log2();
    let note = midi.round();
    (note as i32, (midi - note) * 100.0)
}

/// The note's name in scientific pitch notation, such as `"E2"`, where middle C is C4.
pub fn note_name(midi: i32) -> String {
    let letter = NAMES[midi.rem_euclid(12) as usize];
    format!("{letter}{}", midi.div_euclid(12) - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_notes_in_scientific_pitch() {
        assert_eq!(note_name(69), "A4");
        assert_eq!(note_name(60), "C4");
        assert_eq!(note_name(40), "E2");
        assert_eq!(note_name(23), "B0");
        assert_eq!(note_name(66), "F#4");
    }

    #[test]
    fn reads_the_nearest_note_and_its_cents() {
        let (note, cents) = nearest_note(440.0);
        assert_eq!(note, 69);
        assert!(cents.abs() < 1e-3);
        // E2 (82.41 Hz) 13 cents sharp.
        let (note, cents) = nearest_note(82.41 * 2f32.powf(13.0 / 1200.0));
        assert_eq!(note, 40);
        assert!((cents - 13.0).abs() < 0.1, "got {cents}");
        // 30 cents flat of A4 is still A4, not G#4.
        let (note, cents) = nearest_note(440.0 * 2f32.powf(-30.0 / 1200.0));
        assert_eq!(note, 69);
        assert!((cents + 30.0).abs() < 0.1);
    }
}
