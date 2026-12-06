# Open NAM Player

A player for [Neural Amp Modeler](https://www.neuralampmodeler.com/) captures of amps, pedals
and whole rigs, with a cabinet IR loader, in VST3 and CLAP formats (plus Audio Unit on macOS),
written in Rust with [nice-plug](https://codeberg.org/RustAudio/nice-plug) and egui.

<img src="docs/screenshots/plugin.png" alt="Open NAM Player with a bass amp capture and a cabinet IR loaded: the model's name, gear and author, the IR's details with the Cab switch, the tone curve drawn over the cabinet's response, input and output level meters, and the Input, Gate, Bass, Middle, Treble and Output knobs beside the Normalize switch" width="720">

- Load any **.nam** file with **Load model…**, and step through the other captures in its folder
  with **◀** and **▶**. WaveNet (including the 0.7 format with its bottleneck, per-layer kernel
  sizes, gating, FiLM and convolutional head), LSTM and Linear models are supported, and
  slimmable files play their largest size. The editor shows the gear, the author and the
  architecture from the file.
- **Plays the model at the rate it was trained at.** In a session at another rate, the plugin
  converts to the model's rate and back, adding under a millisecond of latency, which it reports
  to the host. At the model's own rate there's no latency at all.
- **Normalize** brings every capture to the same loudness, from the loudness its file records,
  so switching models doesn't jump in volume.
- **Input** drives the model harder or softer, **Gate** silences the guitar's hiss and hum
  before the model amplifies it, and **Bass**, **Middle** and **Treble** (±12 dB) shape the sound
  after it.
- **Load IR…** adds a speaker cabinet: any mono or stereo WAV, resampled to your session's rate,
  normalized and convolved with zero latency. **Cab** turns it off for captures that already
  include one. A stereo IR turns a mono guitar into stereo.
- Level meters for the model's input and the output, and the tone curve drawn over the
  cabinet's response.
- A **tuner** strip under the file bars shows the nearest note to what the guitar plays, how many
  cents sharp or flat it is, and a needle that turns green within 5 cents. It listens to the
  input before the model and the gate, so it reads the string whatever the amp does to it, and it
  doesn't change the sound. It only runs while the editor is open (ADR 0014).
- The session saves both files' paths and loads them again when it opens. With no model loaded,
  the sound goes through the tone controls and the cabinet unchanged.
- Drag the corner to resize the window. Drag a knob up or down to turn it, hold Shift for fine
  steps, and double-click to reset it.

## How it works

`src/nam/` reads the .nam file's JSON and builds the network it describes, following
[NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore) layer by layer so
the same file sounds the same, and runs it in blocks of 64 samples with no added latency. `src/resample.rs` bridges the
session's rate to the model's. `src/loader.rs` reads, builds and prewarms models and IRs on a
background thread and hands them to the audio thread without locks, crossfading from the
previous one, so the audio thread never allocates, frees or waits. `src/tuner/` is the tuner: a
pitch detector copied from Open Guitar Tuner (ADR 0014), reading the input before the model.

Decisions behind the design, and the alternatives that were turned down, are recorded in
[`docs/adr/`](docs/adr). Check there before changing how something works. An ADR marked
`proposed` isn't built on `main` yet.

## Building

```sh
cargo xtask bundle nam_player --release
```

This writes `target/bundled/NAMPlayer.vst3` and `NAMPlayer.clap`. On Windows, copy them to
`C:\Program Files\Common Files\VST3` and `C:\Program Files\Common Files\CLAP`, or use the
installer below.

Every push to `main` and every pull request is built for Windows, Linux and macOS (universal:
Apple Silicon and Intel) by `.github/workflows/build.yml`. The bundles are attached to each run
as artifacts. A pull request that only changes the website or documentation (`site/`, `docs/`,
`.claude/`, `.github/workflows/pages.yml` or any `.md` file) skips the build steps, so its
required checks pass at once.

The macOS build also has `NAMPlayer.component`, an Audio Unit for Logic, GarageBand and other
hosts that only load Audio Units. It's the CLAP wrapped with
[clap-wrapper](https://github.com/free-audio/clap-wrapper), with the CLAP inside it, so it works
on its own. To build it on a Mac, run `./au/build.sh` after
`cargo xtask bundle-universal nam_player --release`. CI checks it with Apple's `auval`.

The macOS builds aren't signed, so macOS blocks them at first. After copying them to
`~/Library/Audio/Plug-Ins/VST3`, `~/Library/Audio/Plug-Ins/CLAP` and
`~/Library/Audio/Plug-Ins/Components`, clear the quarantine flag with
`xattr -dr com.apple.quarantine` on each bundle.

There's also a standalone app:

```sh
cargo run --release --bin nam-player-standalone -- --input-device ""
```

An empty `--input-device` lists the available inputs. Pass one of the names to play through it.
If WASAPI complains about the buffer size, pass `--sample-rate` and `--period-size` to match the
interface, such as `--sample-rate 48000 --period-size 256`.

On Linux, the file dialog uses the XDG desktop portal, which GNOME, KDE and most other desktops
provide.

### Installing on Windows with the wizard

Download `open-nam-player-<version>-windows-setup.exe` from the
[latest release](https://github.com/hamelatoire-plugins/open-nam-player/releases/latest) and run
it. It asks for administrator rights, then has a checkbox for each format: VST3 goes to
`C:\Program Files\Common Files\VST3` and CLAP to `C:\Program Files\Common Files\CLAP`. Run it
again to update. The installer isn't signed, so SmartScreen may warn about it. Choose
"More info", then "Run anyway".

To build the installer yourself, install [Inno Setup](https://jrsoftware.org/isinfo.php) 6,
bundle the plugin, then run `installer/windows/build.ps1`:

```powershell
cargo xtask bundle nam_player --release
./installer/windows/build.ps1
```

It writes the installer to `target/installer/`.

### Installing on macOS with the installer

Download `open-nam-player-<version>-macos.pkg` from the
[latest release](https://github.com/hamelatoire-plugins/open-nam-player/releases/latest) and open it.
Choose **Customize** to untick formats. The plugin (universal: Apple Silicon and Intel) goes to
`/Library/Audio/Plug-Ins/VST3`, `.../CLAP` and `.../Components` (the Audio Unit),
so the installer asks for an administrator password. Open a newer one to update.

The package isn't signed or notarized yet, so macOS refuses to open it at first:

- **macOS 15 Sequoia and later:** click **Done**, open **System Settings → Privacy & Security**,
  scroll down to the message about the package and click **Open Anyway**, then confirm with your
  password.
- **macOS 14 and earlier:** Control-click (or right-click) the package in Finder, choose
  **Open**, then **Open** again in the dialog.

Plugins installed by the package aren't quarantined, so they load without the `xattr` step the
zip needs. If you copied the plugin to `~/Library/Audio/Plug-Ins` before, delete that copy so
your host doesn't list it twice. macOS has no uninstaller for packages: to remove the plugin,
delete its bundles from the folders above, then forget its receipts:

```sh
pkgutil --pkgs | grep com.hamelatoire.open-nam-player
sudo pkgutil --forget com.hamelatoire.open-nam-player.vst3   # and .clap, .au
```

To build the package yourself on a Mac, bundle the plugin and the Audio Unit as above, then run
`./installer/macos/build.sh`. It writes the package to `target/installer/`. See
[ADR 0013](docs/adr/0013-macos-installer-with-pkgbuild.md).

### Installing on Linux with a package

Each release has a package for each distribution family, from the
[latest release](https://github.com/hamelatoire-plugins/open-nam-player/releases/latest):

- Debian and Ubuntu: `open-nam-player-<version>-linux-amd64.deb`, with `sudo apt install ./<file>`
- Fedora: `open-nam-player-<version>-linux-x86_64.rpm`, with `sudo dnf install ./<file>`
- Arch: `open-nam-player-<version>-linux-x86_64.pkg.tar.zst`, with `sudo pacman -U ./<file>`

The plugins go to `/usr/lib/vst3/NAMPlayer.vst3` and `/usr/lib/clap/NAMPlayer.clap`, where hosts
look by default. Installing needs root. Remove the plugin with the same package manager:
`sudo apt remove open-nam-player`, `sudo dnf remove open-nam-player` or `sudo pacman -R open-nam-player`.

Without root, copy the bundles into `~/.vst3` and `~/.clap` from the zip instead. Then your host
may list the plugin twice if the package is installed too.

To build the packages yourself, bundle the plugin, then run `./installer/linux/build.sh`. It
builds whichever of `dpkg-deb`, `rpmbuild` and `makepkg` is installed, and writes to
`target/installer/`. Run `makepkg` as a normal user. See
[ADR 0015](docs/adr/0015-linux-packages.md).

## Tests

```sh
cargo test --lib
```

The tests check the layers against hand-computed outputs, reading weights in NAM's order and
refusing a file whose weight count doesn't match, activations, versions, metadata and slimmable
files, the rate bridge's delay and anti-aliasing at several rate pairs, the tone controls and
the gate, the cabinet's convolution, the tuner's pitch detection and note reading, the hand-over
of engines between threads, and that processing never allocates.

To check a real capture (not in the repository), point `NAM_TEST_MODEL` at it:

```sh
NAM_TEST_MODEL=path/to/model.nam cargo test --release --test real_model -- --ignored --nocapture
```

It reports the CPU use, checks that a reset replays the output exactly and that a slimmable
file's sizes agree, and with `NAM_TEST_INPUT` (a mono WAV) and `NAM_TEST_REFERENCE` (that WAV
rendered by NeuralAmpModelerCore's `render` tool), that the output matches NAM Core's.

## Releases

To publish a [release](https://github.com/hamelatoire-plugins/open-nam-player/releases), add a
label to the pull request before merging it:

| Label           | Example         |
| --------------- | --------------- |
| `release:patch` | 0.1.4 → 0.1.5   |
| `release:minor` | 0.1.4 → 0.2.0   |
| `release:major` | 0.1.4 → 1.0.0   |

A merge without one of these labels publishes nothing. The release has the VST3 and CLAP
bundles for Windows, Linux and macOS attached, the Audio Unit in the macOS zip, the Windows and macOS
installers, and the Linux packages (.deb, .rpm and Arch). To publish a specific version, push a tag such as `v0.2.0`. See
[ADR 0010](docs/adr/0010-release-label-on-the-pull-request.md).

After a release, run `/update-website` in Claude Code. The skill in
`.claude/skills/update-website/` compares the site in `site/` with what the release contains,
then opens a pull request for whatever is out of date.

## Credits

Neural Amp Modeler and the .nam format are by Steven Atkinson. The network code in `src/nam/`
follows [NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore), which is
MIT-licensed:

> Copyright (c) 2023 Steven Atkinson
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software
> and associated documentation files (the "Software"), to deal in the Software without
> restriction, including without limitation the rights to use, copy, modify, merge, publish,
> distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
> Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or
> substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
> BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
> NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
> DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Open NAM Player isn't affiliated with or endorsed by the Neural Amp Modeler project.

## Licence

GPL-3.0-or-later; see `COPYING`.
