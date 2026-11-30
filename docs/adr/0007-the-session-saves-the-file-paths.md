---
status: accepted (built)
---

# The session saves the files' paths

The plugin saves the model's and the IR's paths in its state (`#[persist = "model-path"]` and `#[persist = "ir-path"]`), not their contents. nice-plug restores state before it calls `activate()`, and `activate()` builds both engines on the spot, so a session that opens plays its sound from the first block.

The editor picks files with rfd's native dialog. On Windows and Linux the dialog runs on its own thread, so the host isn't blocked while it's open. macOS only allows dialogs on the main thread, which is where the editor runs there. The ◀ and ▶ buttons load the previous or next file of the same kind in the same folder, for auditioning captures and cabinets quickly.

## Considered Options

- **Saving the model in the state:** a session would open on any computer, but a .nam file is a few hundred kilobytes of JSON, added to every session and preset.
- **Drag and drop onto the editor:** baseview doesn't hand file drops to egui yet.

## Consequences

- Moving or renaming a file, or opening the session on another computer, leaves that slot empty, with "Couldn't load it" and the reason in the editor. Loading the file again fixes it.
- `model-path` and `ir-path` are saved identities like the parameter IDs: renaming one loses the files in every saved session.
