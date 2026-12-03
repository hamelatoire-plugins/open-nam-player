---
status: accepted (built)
---

# A tuner strip in the editor reads the input before the model

Players tune their guitar between takes, and the plugin's window is already open when they do. A tuner in the same window saves reaching for a second plugin or the phone. Open Guitar Tuner has a tuner (its ADRs cover the pitch method and the display). This plugin needs the same pitch reading and a small display, so the question is where the tuner listens and how much of Open Guitar Tuner to bring over.

## The decision

- **A strip under the file bars**, showing the nearest equal-tempered note, its cents deviation (positive when sharp), the frequency, and a needle from −50 to +50 cents. The strip turns green within 5 cents, amber within 20.
- **It listens to the input before the model and the gate.** The mono sum of the channels, before the Input gain, goes to the tuner. The tuner reads the string as it was played, so the amp's drive, the gate and the tone controls don't affect the reading. A player who tunes with the gate closed still sees the note.
- **It reads only: the output is never changed.** The tuner's pass over the buffer writes nothing, so the sound is the same with the tuner open or closed.
- **It runs only while the editor is open.** The editor sets `Meters::tuner_shown` each frame and clears it when it closes. The audio thread listens only while the flag is set and resets the analyzer when it turns off, so the pitch detector costs nothing in a session with the window closed.
- **The pitch detection is copied from Open Guitar Tuner** (`src/tuner/pitch.rs`, `src/tuner/analyzer.rs`), not depended on. Each plugin is a single crate built from its own repository, and the tuner's code is small. The copies keep the same tests.
- **A4 is fixed at 440 Hz.** The tuner's reference pitch is not a parameter here, so the plugin gains no new saved parameter.
- **The window is taller**, 620 px by default (580 minimum), so the strip fits without squeezing the levels and the tone curve.

## Considered Options

- **A tuner in the header, beside the rate note:** no room for a needle and the cents reading at a readable size.
- **Depending on the Open Guitar Tuner crate:** it would tie this plugin's release to that repository's, and it isn't a library crate.
- **A tuner after the model, on the output:** the output's sound depends on the amp and the gate, so a player playing a heavy distortion would read the wrong note, and a gate that's closed would show nothing.
- **Running the tuner whenever the plugin is loaded:** it would cost CPU in sessions where nobody's looking at the window.

## Consequences

- The analyzer runs at 60 readings a second with an FFT of about 9600 points at 48 kHz while the editor is open. It allocates only when the plugin is activated, not in `process`, and the test `processing_never_allocates` still covers the audio path.
- The tuner reads the raw input, so with a model loaded and a very loud input the reading is still the string's pitch. Its level gate (−55 dBFS) is the same as Open Guitar Tuner's.
- The tuner is an editor feature: a host that drives the plugin with no window open never runs it.
- The screenshot in the README shows the layout before this change and is out of date until a new one is taken.
- Changing the reference pitch or adding a tuning list later would be a new decision, and a new parameter would need a new `#[id]` beside the old ones.
