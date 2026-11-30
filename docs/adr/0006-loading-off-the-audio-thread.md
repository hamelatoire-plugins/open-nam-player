---
status: accepted (built)
---

# Models and IRs are loaded off the audio thread and handed over lock-free

Parsing a .nam file, building and prewarming its network, reading and resampling a WAV and computing its partition spectra all allocate and take milliseconds, which the audio thread can't afford. `src/loader.rs` does all of it on nice-plug's background thread, or on the host's thread in `activate()`, and builds a complete engine: a `ModelEngine` (the network, its prewarmed state and its rate bridge) or a `CabEngine` (the IR's kernels and convolution state). A `Mailbox` for each hands it to the audio thread through two atomic pointers:

- The loader **posts** the new engine into `incoming`, freeing any the audio thread never took.
- The audio thread **takes** it with one atomic swap, then crossfades from the old engine to the new one over 30 ms so a change doesn't click.
- When the fade ends it **retires** the old engine into `retired` with a compare-and-swap. If that slot is still full it keeps the engine, tries again next block, and takes no new engine until then.
- The loader and the editor **collect** the retired engine and free it, so the audio thread never allocates or frees.

The parsed .nam file and the resampled IR are cached, so a change of sample rate rebuilds the engines without reading the files again. Requests coalesce, so clicking through a folder quickly doesn't queue a load per click.

## Considered Options

- **A mutex around the engines:** simplest, but the audio thread could wait on the loader.
- **A channel or a ring buffer:** also lock-free, but the old engine still needs a way back to be freed off the audio thread. Two atomic slots do both, with no dependency.

## Consequences

- `processing_never_allocates` runs a WaveNet through the rate bridge, the gate, a tone filter, the cabinet and swaps of both engines under the allocator check. Keep it passing.
- During a crossfade both models run, so a model change briefly costs twice the CPU.
- A file that fails to load leaves the current engine playing and shows the error in the editor.
