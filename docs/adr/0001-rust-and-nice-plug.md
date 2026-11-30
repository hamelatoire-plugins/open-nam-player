---
status: accepted (built)
---

# Rust and nice-plug for the plugin

Open NAM Player ships as VST3 and CLAP plugins for Windows, macOS and Linux, plus a standalone app. We chose Rust with [nice-plug](https://codeberg.org/RustAudio/nice-plug), the RustAudio community's maintained fork of nih-plug, and an egui editor: the same stack as the other plugins in the family, so they share their build, release and installer setup. nice-plug builds both formats and the standalone from one crate. egui redraws every frame, which suits the tone curve and the level meters.

## Considered Options

- **JUCE (C++) with NeuralAmpModelerCore linked in:** the official network code with no porting, but C++ and a heavy framework, none of the family's shared code, and Eigen as a build dependency.
- **The official NAM plugin (iPlug2):** already exists, but it's a separate code base with its own build; the point here is a NAM player that fits the family.

## Consequences

- The networks are reimplemented in Rust ([ADR 0003](0003-nam-networks-in-rust.md)).
- No native AU or AAX. The Audio Unit is the CLAP wrapped by clap-wrapper ([ADR 0012](0012-audio-unit-through-clap-wrapper.md)).
- nice-plug isn't on crates.io, so it's pinned to a git commit on Codeberg in `Cargo.toml`, the same commit as the other plugins.
- egui is a direct dependency, kept on the version nice-plug-egui uses (0.37).
