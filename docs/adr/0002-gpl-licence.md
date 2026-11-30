---
status: accepted (built)
---

# GPL-3.0-or-later licence

The project is GPL-3.0-or-later, like every plugin in the family. nice-plug's VST3 bindings are MIT/Apache-2.0, so the framework no longer forces the GPL; it's a choice, made so that the plugins and the code they share (the editor's knobs and colours, the build and installer scripts) stay free together. The JSON reader (serde_json), the FFT crates (realfft and rustfft), the WAV reader (hound) and the file dialog (rfd) are MIT or Apache-2.0, which the GPL accepts.

The network code in `src/nam/` is written in Rust from reading [NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore) (MIT, © Steven Atkinson), so that it reads the same files the same way ([ADR 0003](0003-nam-networks-in-rust.md)). The MIT licence allows that in a GPL project as long as its notice is kept, which the README's credits do.

## Consequences

- Every new dependency needs a GPL-compatible licence.
- Code copied from the other plugins can move freely, since they share the licence.
- Keep NAM Core's copyright notice in the README while `src/nam/` follows its code.
