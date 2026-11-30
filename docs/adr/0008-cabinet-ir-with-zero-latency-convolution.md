---
status: accepted (built)
---

# The cabinet IR uses Open IR Loader's zero-latency convolution

Most captures are of an amp or a pedal alone and need a speaker cabinet after them. The plugin has an IR slot, convolved with the partitioned convolution from Open IR Loader (`src/convolver.rs`, copied as is): the first block of the response is convolved directly and the rest by FFT, so it adds no latency.

- The WAV is read with hound, at most 500 ms of it (a cabinet rings for far less), and resampled to the session's rate when it loads.
- It's always normalized to unit energy, so noise comes out at the level it went in and switching cabinets doesn't jump in volume. Open IR Loader's Start, Length, filters and Mix are left out: for those, use Open IR Loader after this plugin with the slot empty.
- A mono IR serves both channels. A stereo IR gives each output channel its own, so a mono guitar comes out in stereo.
- **Cab** turns the cabinet off without unloading it, fading over 30 ms, for captures that already include one.

## Consequences

- Fixes to the convolution in Open IR Loader should be copied here, and the other way round.
- A stereo IR doubles the convolution's cost.
