# Open NAM Player

A player for Neural Amp Modeler (.nam) captures with a cabinet IR loader (VST3 and CLAP, plus an Audio Unit on macOS) in Rust, built with nice-plug and egui. `README.md` covers the features, how to build it and the release process. `docs/adr/` records why things are the way they are: read the ADR before changing what it covers. An ADR marked `proposed` isn't built on `main`.

## Commands

```sh
cargo test --lib                                      # networks, resampling, tone, gate, convolution, loading and allocation tests
NAM_TEST_MODEL=model.nam cargo test --release --test real_model -- --ignored --nocapture   # a real capture: CPU, sizes, NAM Core match
cargo xtask bundle nam_player --release               # target/bundled/NAMPlayer.vst3 and .clap
cargo run --release --bin nam-player-standalone -- --input-device ""
```

Check changes to the editor in a host or the standalone, since the tests only cover the processing. Listen to changes to the networks, the resampling or the loading through real captures and cabinets: the tests check the numbers, not the sound.

## Where things are

- `src/nam/`: reading .nam files (`mod.rs`), the layers and weight order (`layers.rs`), WaveNet (`wavenet.rs`), LSTM and Linear (`lstm.rs`), activations (ADR 0003).
- `src/resample.rs`: the rate bridge to the model's own rate, and its latency (ADR 0004).
- `src/tone.rs`: the tone stack, the DC high-pass and the noise gate (ADR 0005).
- `src/engine.rs`: `ModelEngine`, `CabEngine` and the `Mailbox` that hands them to the audio thread and back (ADR 0006). `src/loader.rs`: reads, caches and builds them and fills the editor's statuses.
- `src/convolver.rs` and `src/ir.rs`: the cabinet's zero-latency convolution and WAV reading, copied from Open IR Loader (ADR 0008).
- `src/lib.rs`: parameters, the saved file paths (ADR 0007), the engine swaps and crossfades, latency reporting and `process`. `src/editor.rs`: the window, the file dialogs and the tuner strip.
- `installer/`: the Windows wizard (`windows/`, ADR 0011), the macOS package (`macos/`, ADR 0013) and the Linux packages (`linux/build.sh`: .deb, .rpm and Arch, system-wide, ADR 0015).
- `src/tuner/`: the tuner's pitch detector (`pitch.rs`), analyzer (`analyzer.rs`) and note names (`mod.rs`), copied from Open Guitar Tuner (ADR 0014). `listen_to_tuner` in `src/lib.rs` feeds it the raw input before the model, and only while the editor shows it.

## Rules the code depends on

- **Real-time safe `process`:** never allocate, free or lock on the audio thread. Engines are built and prewarmed by the loader and handed over through the mailboxes; the audio thread retires old ones instead of dropping them. Every network buffer is sized when it's built. `assert_process_allocs` fails debug builds that allocate in `process`, and `processing_never_allocates` makes the same check in the tests; keep it passing.
- **Same weights, same order, same output as NAM Core:** `src/nam/` reads weights in NeuralAmpModelerCore's order and must use every one (`Weights::finish`). When adding a NAM feature, follow NAM Core's code for it and check a real file with `tests/real_model.rs`, against a NAM Core render when possible.
- **Latency is reported:** the rate bridge's delay goes to the host with `set_latency_samples` in `activate()` and whenever a new model changes it. Anything else that adds delay must be added to it.
- **Only the loader and the editor lock the statuses and the caches.** The audio thread reads parameters, the mailboxes and writes the meters' atomics, nothing else that's shared. The tuner's `Analyzer` is owned by the audio thread and shares only the `tuner` and `tuner_shown` atomics (ADR 0014); it reads the input and never changes the output.
- **Saved identities are permanent:** hosts save the parameter `#[id]`s, the `model-path` and `ir-path` persisted fields, `CLAP_ID`, `VST3_CLASS_ID`, the AU's manufacturer and subtype codes in `au/CMakeLists.txt` (ADR 0012), the installer's `AppId` (ADR 0011), the macOS package identifiers (ADR 0013) and the Linux package names (ADR 0015). Renaming one breaks every saved session or install, so add new ones beside the old ones. The family's registry of them is ADR 0008 in hamelatoire-plugins/open-plugins-bundle.
- **GPL-3.0-or-later:** the project's licence (ADR 0002). A new dependency needs a GPL-compatible licence. Keep NAM Core's MIT notice in the README while `src/nam/` follows its code.

## Pull requests

- `main` only accepts pull requests, and a ruleset requires the checks `Build windows`, `Build linux` and `Build macos-universal` by name. Renaming the build job in `.github/workflows/build.yml` means updating the ruleset. Auto-merge is on, so a pull request can be set to merge once those checks pass.
- A merged pull request publishes a release only when it has a `release:patch`, `release:minor` or `release:major` label (ADR 0010). Leave the label to the user unless they name one.
- Commit with the GitHub noreply address. The repository is public, so personal email addresses, local paths, credentials and .nam or IR files whose licence doesn't allow it stay out of commits.
- Stage files by exact path.
- Show visible changes with screenshots in the pull request description. For changes with nothing visible, say so instead.
- After a release, `/update-website` brings `site/` up to date with it.
