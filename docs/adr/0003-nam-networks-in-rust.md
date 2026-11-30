---
status: accepted (built)
---

# The NAM networks are run by our own Rust code, following NAM Core

A .nam file is JSON: an architecture name, its configuration, a flat list of weights and some metadata. Playing one means building the network the configuration describes, reading the weights in exactly the order the trainer wrote them, and running it one sample at a time. `src/nam/` does this in plain Rust, following NeuralAmpModelerCore's C++ structure by structure so the same file gives the same output:

- **WaveNet** (`wavenet.rs`), which nearly every capture is, including the 0.7 format: per-layer kernel sizes and activations, a bottleneck, gated and blended layers, grouped convolutions, optional layer and head 1x1s, a convolutional head rechannel with its own kernel and dilation, FiLM at any of its eight places, and the post-stack head. The last weight is the head scale, which overrides the config's.
- **LSTM** and **Linear** (`lstm.rs`).
- **SlimmableContainer:** a file holding the same capture at several sizes. The player runs the largest.
- Versions 0.5.0 to 0.7.x, as NAM Core accepts. Anything else is refused with the reason in the editor.

What isn't supported says so when loading: ConvNet, slimmable WaveNet layers, a condition DSP, and models with more than one input or output channel. A file whose weight count doesn't match its layers is refused rather than played wrongly.

Each layer runs one frame at a time with its own ring buffer of past inputs, so there's no block size to manage and no latency. Matrices are stored input-major so the inner loop runs over contiguous outputs, with fixed-size versions for the common widths that the compiler unrolls. A model is prewarmed with silence when it's loaded, as NAM Core does, and the prewarmed state is kept so a host's reset goes back to it by copying, not by running the network again.

## Considered Options

- **Linking NeuralAmpModelerCore through C++ bindings:** exact by definition, but it brings Eigen, a C++ toolchain on every CI runner and unsafe FFI into a Rust project.
- **An existing Rust port:** none covered the 0.7 format when this was written.
- **Processing in blocks, as NAM Core does:** faster for wide networks, but more state to manage. The frame-at-a-time version costs about 11% of one core for an 8-channel, 23-layer model at 48 kHz, which is fine for now.

## Consequences

- The NAM file format moves on. A new feature in NAM Core needs adding here, in the same weight order, before files that use it load.
- `tests/real_model.rs` checks a real file: that it runs, that a reset replays it exactly, that a slimmable file's sizes agree (they're different networks trained on the same gear, so a wrong layout makes them disagree completely), and, given a render from NAM Core's `render` tool, that the output matches it.
- The unit tests check the layers by hand-computed values and the weight counting.
