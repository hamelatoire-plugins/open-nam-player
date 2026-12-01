---
status: accepted (built)
---

# The model runs at the rate it was trained at

A NAM network learned its sound at one sample rate, nearly always 48 kHz. Its dilations count samples, so running it at 44.1 kHz stretches every delay inside it by 9% and changes the tone; at 96 kHz it sounds like a different amp. When the session's rate differs from the model's, `resample::RateBridge` converts the input to the model's rate, runs the model there, and converts back.

- Both directions are windowed-sinc filters (16 zero crossings at the lower rate, Blackman window, passband to 92% of the lower Nyquist), streamed with exact integer timing, so they stay locked together however long the session plays. Each output's position between two inputs repeats in a cycle (160 positions between 44.1 and 48 kHz), so the filter for every position is computed when the bridge is built and each output is one dot product; a rate pair with over a million filter taps' worth of positions interpolates the filter instead. The bridge converts up to 64 session samples at a time and hands the model the matching samples at its rate, at most 64, which is one of its blocks.
- The output queue is filled with the bridge's whole delay at the start, so the delay is a fixed number of samples: about 40 at 44.1 kHz, or 0.9 ms. The plugin reports it to the host with `set_latency_samples`, when it's activated and whenever a new model changes it, and the editor's header shows it.
- At the model's own rate there's no bridge and no latency.

## Considered Options

- **Running the model at the session's rate:** what NAM's plugin did before it added resampling. No latency, but the sound is wrong at any other rate.
- **A resampling crate such as rubato:** works in blocks with its own buffering; a sample-at-a-time bridge with a fixed delay is simpler to keep real-time safe and to report.

## Consequences

- `round_trip_returns_the_signal_delayed_by_the_latency` checks the bridge at several rate pairs, and `removes_what_the_lower_rate_cant_carry` that nothing aliases.
- A model whose file has no sample rate runs at the session's rate, as NAM Core does.
