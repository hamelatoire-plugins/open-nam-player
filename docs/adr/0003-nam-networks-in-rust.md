---
status: accepted (built)
---

# The NAM networks are run by our own Rust code, following NAM Core

A .nam file is JSON: an architecture name, its configuration, a flat list of weights and some metadata. Playing one means building the network the configuration describes, reading the weights in exactly the order the trainer wrote them, and running it over the audio. `src/nam/` does this in plain Rust, following NeuralAmpModelerCore's C++ structure by structure so the same file gives the same output:

- **WaveNet** (`wavenet.rs`), which nearly every capture is, including the 0.7 format: per-layer kernel sizes and activations, a bottleneck, gated and blended layers, grouped convolutions, optional layer and head 1x1s, a convolutional head rechannel with its own kernel and dilation, FiLM at any of its eight places, and the post-stack head. The last weight is the head scale, which overrides the config's.
- **LSTM** and **Linear** (`lstm.rs`).
- **SlimmableContainer:** a file holding the same capture at several sizes. The player runs the largest.
- Versions 0.5.0 to 0.7.x, as NAM Core accepts. Anything else is refused with the reason in the editor.

What isn't supported says so when loading: ConvNet, slimmable WaveNet layers, a condition DSP, and models with more than one input or output channel. A file whose weight count doesn't match its layers is refused rather than played wrongly.

The network runs on blocks of 64 frames, as NAM Core does, which adds no latency: each layer computes a whole block before the next layer starts, and every frame's output depends only on that frame and earlier ones. Each buffer holds 64 frames of each channel side by side, so the inner loop multiplies one weight into 32 consecutive frames held in registers, which the compiler vectorises whatever the network's width. A dilated convolution keeps each input channel's history in one run, with room for many blocks after it, so every tap reads a contiguous slice; when it's full, the last receptive field's worth moves back to the start. A block shorter than 64 frames is rounded up to 32 or 64, the extra frames computed and ignored. The output is the same, bit for bit, as running the network one frame at a time, which the code did first.

Tanh is NAM Core's fast rational approximation, in the layers and in the LSTM's gates, because NAM's plugin turns it on (`enable_fast_tanh`) and captures should sound as they do there. It's also several times cheaper than the exact tanh.

A model is prewarmed with silence when it's loaded, as NAM Core does, and the prewarmed state is kept so a host's reset goes back to it by copying, not by running the network again.

## Considered Options

- **Linking NeuralAmpModelerCore through C++ bindings:** exact by definition, but it brings Eigen, a C++ toolchain on every CI runner and unsafe FFI into a Rust project.
- **An existing Rust port:** none covered the 0.7 format when this was written.
- **One frame at a time:** the first version. Simplest, with no block size to manage, but each frame's small matrix products couldn't be vectorised well: a standard WaveNet cost 16% of a core at 48 kHz, and an 8-channel 0.7 model 11%. In blocks they cost about 4.5% and 3.7%.
- **The exact tanh:** what NAM Core's `render` tool uses, but not what NAM's plugin plays, and a third of the frame-at-a-time version's time.
- **AVX2 chosen at run time:** the builds target the baseline x86-64 CPU (SSE2). Compiling the network a second time for AVX2 came out slower, because the layer code wasn't inlined into it. Worth another look with explicit SIMD.

## Consequences

- The NAM file format moves on. A new feature in NAM Core needs adding here, in the same weight order, before files that use it load.
- `tests/real_model.rs` checks a real file: that it runs, that a reset replays it exactly, that a slimmable file's sizes agree (they're different networks trained on the same gear, so a wrong layout makes them disagree completely), and, given a render from NAM Core's `render` tool, that the output matches it.
- The unit tests check the layers by hand-computed values and the weight counting.
