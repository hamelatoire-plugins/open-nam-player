---
status: accepted (built)
---

# The gate is before the model and the tone stack after it

The signal goes: the channels' average (the model is mono), Input gain, the noise gate, the model (with Normalize's gain), a 10 Hz high-pass that takes out any DC the network's biases leave, Bass, Middle and Treble, the cabinet IR, and Output gain.

- **The gate works on the model's input.** A high-gain capture turns the guitar's hiss and hum into a roar, so the gate stops it going in. It opens within a millisecond when the input passes the threshold, holds 50 ms, and closes over 80 ms once the input is 6 dB below it. On the input it needs no lining up with the resampling delay ([ADR 0004](0004-the-model-runs-at-its-own-rate.md)).
- **The tone stack is after the model**, like a mixing EQ: a low shelf at 120 Hz, a wide peak at 650 Hz and a high shelf at 2.8 kHz, each ±12 dB. These are original choices, not a model of any amp's tone stack, since a capture already includes its amp's own controls as they were set.
- **Normalize** uses the loudness the trainer measured and wrote in the file to bring every model to -18 dB, so switching captures doesn't jump in volume. A file without that metadata plays at its own level, and the editor says so.

## Considered Options

- **Gating the model's output, as NAM's plugin does:** catches noise the model makes itself, but with resampling the gain would need delaying to line up.
- **A tone stack before the model:** shapes how the amp distorts, which is interesting but not what people expect from Bass, Middle and Treble on a capture.

## Consequences

- Input calibration (`input_level_dbu` in newer files) isn't used yet; Input gain does the same job by ear.
