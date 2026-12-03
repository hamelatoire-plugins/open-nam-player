use nice_plug::prelude::*;
use nice_plug_egui::EguiEditorState;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub mod convolver;
mod editor;
pub mod engine;
pub mod ir;
pub mod loader;
pub mod nam;
pub mod resample;
pub mod tone;
pub mod tuner;

use engine::{CabEngine, Mailbox, ModelEngine, MAX_CHANNELS};
use loader::Loader;
use tone::{Biquad, Coefficients, Gate, GATE_MAX_DB, GATE_OFF_DB, TONE_RANGE_DB};
use tuner::Analyzer;

/// How long a new model or IR crossfades with the old one, and Cab fades in and out, in seconds.
const CROSSFADE_SECONDS: f32 = 0.03;
/// How often the tone stack follows its smoothed controls, in samples.
const TONE_UPDATE: usize = 16;
/// How many samples the model runs at once: one block of its network.
const CHUNK: usize = nam::layers::BLOCK;
/// The high-pass after the model that takes out any DC its biases leave.
const DC_BLOCK_HZ: f32 = 10.0;

/// The plugin's background tasks: rebuild the model or the cabinet from their files.
#[derive(Clone, Copy, Debug)]
pub enum Task {
    LoadModel,
    LoadCab,
}

#[derive(Params)]
pub struct NamPlayerParams {
    /// The .nam file, saved with the session and loaded again when it opens (ADR 0007).
    #[persist = "model-path"]
    pub model_path: Mutex<String>,
    /// The cabinet IR's WAV file.
    #[persist = "ir-path"]
    pub ir_path: Mutex<String>,

    /// The gain into the model: how hard the amp is driven.
    #[id = "input"]
    pub input: FloatParam,
    /// The noise gate's threshold on the model's input.
    #[id = "gate"]
    pub gate: FloatParam,
    #[id = "bass"]
    pub bass: FloatParam,
    #[id = "middle"]
    pub middle: FloatParam,
    #[id = "treble"]
    pub treble: FloatParam,
    /// The gain after everything else.
    #[id = "output"]
    pub output: FloatParam,
    /// Bring every model to the same loudness, from the loudness its file records.
    #[id = "normalize"]
    pub normalize: BoolParam,
    /// Play through the cabinet IR, when one is loaded.
    #[id = "cab"]
    pub cab: BoolParam,
}

fn decibels(name: &str, min: f32, max: f32) -> FloatParam {
    FloatParam::new(
        name,
        util::db_to_gain(0.0),
        FloatRange::Skewed {
            min: util::db_to_gain(min),
            max: util::db_to_gain(max),
            factor: FloatRange::gain_skew_factor(min, max),
        },
    )
    .with_smoother(SmoothingStyle::Logarithmic(30.0))
    .with_unit(" dB")
    .with_value_to_string(formatters::v2s_f32_gain_to_db(1))
    .with_string_to_value(formatters::s2v_f32_gain_to_db())
}

fn tone(name: &str) -> FloatParam {
    FloatParam::new(name, 0.0, FloatRange::Linear { min: -TONE_RANGE_DB, max: TONE_RANGE_DB })
        .with_smoother(SmoothingStyle::Linear(30.0))
        .with_unit(" dB")
        .with_value_to_string(Arc::new(|v| if v.abs() < 0.05 { "0.0".to_owned() } else { format!("{v:+.1}") }))
}

impl Default for NamPlayerParams {
    fn default() -> Self {
        Self {
            model_path: Mutex::new(String::new()),
            ir_path: Mutex::new(String::new()),
            input: decibels("Input", -24.0, 24.0),
            gate: FloatParam::new("Gate", GATE_OFF_DB, FloatRange::Linear { min: GATE_OFF_DB, max: GATE_MAX_DB })
                .with_value_to_string(Arc::new(|v| if v <= GATE_OFF_DB { "Off".to_owned() } else { format!("{v:.0} dB") }))
                .with_string_to_value(Arc::new(|s| {
                    let s = s.trim().trim_end_matches("dB").trim();
                    if s.eq_ignore_ascii_case("off") {
                        Some(GATE_OFF_DB)
                    } else {
                        s.parse().ok()
                    }
                })),
            bass: tone("Bass"),
            middle: tone("Middle"),
            treble: tone("Treble"),
            output: decibels("Output", -24.0, 24.0),
            normalize: BoolParam::new("Normalize", true),
            cab: BoolParam::new("Cab", true),
        }
    }
}

/// Levels the editor's meters show, written by the audio thread.
#[derive(Default)]
pub struct Meters {
    /// The peak into the model since the editor last read it.
    pub input: AtomicF32,
    pub output: AtomicF32,
    /// How open the gate is, from 0 to 1.
    pub gate: AtomicF32,
    /// The tuner's pitch in Hz, or 0 when no clear note is playing (ADR 0014).
    pub tuner: AtomicF32,
    /// Set by the editor while it shows the tuner, so the audio thread only listens then.
    pub tuner_shown: AtomicBool,
}

impl Meters {
    fn raise(meter: &AtomicF32, peak: f32) {
        if peak > meter.load(Ordering::Relaxed) {
            meter.store(peak, Ordering::Relaxed);
        }
    }
}

/// An engine playing, and the one it replaced while they crossfade.
struct Slot<T> {
    current: Option<Box<T>>,
    fading: Option<Box<T>>,
    /// An engine done with, waiting for the mailbox's retired slot to be free.
    retiring: Option<Box<T>>,
    fade_pos: usize,
}

impl<T> Default for Slot<T> {
    fn default() -> Self {
        Self { current: None, fading: None, retiring: None, fade_pos: 0 }
    }
}

impl<T> Slot<T> {
    fn retire(&mut self, mailbox: &Mailbox<T>, engine: Box<T>) {
        if let Err(engine) = mailbox.retire(engine) {
            self.retiring = Some(engine);
        }
    }

    /// Picks up a new engine, unless one is still fading out or waiting to be retired. Says
    /// whether it did.
    fn swap(&mut self, mailbox: &Mailbox<T>) -> bool {
        if let Some(engine) = self.retiring.take() {
            self.retire(mailbox, engine);
        }
        if self.fading.is_some() || self.retiring.is_some() {
            return false;
        }
        let Some(new) = mailbox.take() else { return false };
        if let Some(old) = self.current.replace(new) {
            self.fading = Some(old);
            self.fade_pos = 0;
        }
        true
    }

    /// Moves the crossfade on one sample and gives the new engine's share, or 1 when there's no
    /// crossfade.
    #[inline]
    fn fade(&mut self, mailbox: &Mailbox<T>, len: usize) -> f32 {
        if self.fading.is_none() {
            return 1.0;
        }
        self.fade_pos += 1;
        if self.fade_pos >= len {
            if let Some(old) = self.fading.take() {
                self.retire(mailbox, old);
            }
            return 1.0;
        }
        self.fade_pos as f32 / len as f32
    }

    fn clear_fade(&mut self, mailbox: &Mailbox<T>) {
        if let Some(old) = self.fading.take() {
            self.retire(mailbox, old);
        }
    }
}

pub struct NamPlayer {
    params: Arc<NamPlayerParams>,
    editor_state: Arc<EguiEditorState>,
    loader: Arc<Loader>,
    meters: Arc<Meters>,
    sample_rate: f32,
    fade_len: usize,
    model: Slot<ModelEngine>,
    cab: Slot<CabEngine>,
    /// How much of the cabinet is heard, following the Cab switch.
    cab_mix: f32,
    gate: Gate,
    dc: Biquad,
    dc_coefficients: Coefficients,
    tone: [Biquad; 3],
    tone_coefficients: [Coefficients; 3],
    latency: u32,
    /// The tuner, which reads the input before the model. Replaced in `activate()` for the rate.
    tuner: Analyzer,
    /// Whether the tuner heard anything last block, so it can be reset when the editor closes.
    tuner_listening: bool,
}

impl Default for NamPlayer {
    fn default() -> Self {
        let params = Arc::new(NamPlayerParams::default());
        Self {
            loader: Arc::new(Loader::new(params.clone())),
            params,
            editor_state: editor::default_state(),
            meters: Arc::new(Meters::default()),
            sample_rate: 48_000.0,
            fade_len: 1,
            model: Slot::default(),
            cab: Slot::default(),
            cab_mix: 1.0,
            gate: Gate::new(48_000.0),
            dc: Biquad::default(),
            dc_coefficients: Coefficients::IDENTITY,
            tone: [Biquad::default(); 3],
            tone_coefficients: [Coefficients::IDENTITY; 3],
            latency: 0,
            tuner: Analyzer::new(48_000.0),
            tuner_listening: false,
        }
    }
}

impl NamPlayer {
    fn update_tone(&mut self, step: u32) {
        let sr = self.sample_rate;
        let p = &self.params;
        self.tone_coefficients = [
            Coefficients::bass(p.bass.smoothed.next_step(step), sr),
            Coefficients::middle(p.middle.smoothed.next_step(step), sr),
            Coefficients::treble(p.treble.smoothed.next_step(step), sr),
        ];
    }

    fn model_latency(&self) -> u32 {
        self.model.current.as_ref().map_or(0, |m| m.latency() as u32)
    }

    /// Reads the input for the tuner, before the model, and leaves the buffer as it is. Runs
    /// only while the editor shows the tuner (ADR 0014).
    fn listen_to_tuner(&mut self, buffer: &mut Buffer) {
        if !self.meters.tuner_shown.load(Ordering::Relaxed) {
            if self.tuner_listening {
                self.tuner.reset();
                self.tuner_listening = false;
                self.meters.tuner.store(0.0, Ordering::Relaxed);
            }
            return;
        }
        self.tuner_listening = true;
        let channels = buffer.channels().min(MAX_CHANNELS);
        if channels == 0 {
            return;
        }
        let samples = buffer.samples();
        let io = buffer.as_slice();
        for i in 0..samples {
            // The tuner hears the mono sum of the channels, as the model does.
            let mut v = 0.0;
            for channel in io.iter().take(channels) {
                v += channel[i];
            }
            self.tuner.push(v / channels as f32);
        }
        self.meters.tuner.store(self.tuner.freq().unwrap_or(0.0), Ordering::Relaxed);
    }
}

impl Plugin for NamPlayer {
    const NAME: &'static str = "Open NAM Player";
    const VENDOR: &'static str = "hamelatoire";
    const URL: &'static str = "";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(2),
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(1),
            main_output_channels: NonZeroU32::new(1),
            ..AudioIOLayout::const_default()
        },
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(1),
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
    ];

    const SAMPLE_ACCURATE_AUTOMATION: bool = false;

    type Editor = editor::Editor;
    type SysExMessage = ();
    type BackgroundTask = Task;

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn task_executor(&mut self) -> TaskExecutor<Self> {
        let loader = self.loader.clone();
        Box::new(move |task| match task {
            Task::LoadModel => loader.run_model(),
            Task::LoadCab => loader.run_cab(),
        })
    }

    fn editor(&mut self, async_executor: AsyncExecutor<Self>) -> Option<Self::Editor> {
        editor::create(self.editor_state.clone(), self.params.clone(), self.loader.clone(), self.meters.clone(), async_executor)
    }

    fn activate(
        &mut self,
        audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        context: &mut impl ActivateContext<Self>,
    ) -> bool {
        self.sample_rate = buffer_config.sample_rate;
        self.fade_len = ((CROSSFADE_SECONDS * self.sample_rate) as usize).max(1);
        let channels = audio_io_layout.main_output_channels.map_or(2, NonZeroU32::get) as usize;
        self.loader.sample_rate.store(self.sample_rate, Ordering::Relaxed);
        self.loader.bus_channels.store(channels, Ordering::Relaxed);
        // Not on the audio thread, so the tuner's buffers are made here too.
        self.tuner = Analyzer::new(self.sample_rate);
        // Not on the audio thread, so build the engines here and start with them: a session
        // that's opening (whose state was restored before this) plays from the first block.
        self.loader.build_model();
        self.loader.build_cab();
        self.model = Slot { current: self.loader.models.take(), ..Slot::default() };
        self.cab = Slot { current: self.loader.cabs.take(), ..Slot::default() };
        self.loader.collect();
        self.latency = self.model_latency();
        context.set_latency_samples(self.latency);
        self.gate = Gate::new(self.sample_rate);
        self.dc_coefficients = Coefficients::high_pass(DC_BLOCK_HZ, self.sample_rate);
        self.cab_mix = if self.params.cab.value() { 1.0 } else { 0.0 };
        for p in [&self.params.bass, &self.params.middle, &self.params.treble] {
            p.smoothed.reset(p.value());
        }
        self.update_tone(1);
        true
    }

    fn reset(&mut self) {
        if let Some(m) = self.model.current.as_mut() {
            m.reset();
        }
        if let Some(c) = self.cab.current.as_mut() {
            c.reset();
        }
        self.model.clear_fade(&self.loader.models);
        self.cab.clear_fade(&self.loader.cabs);
        self.gate.reset();
        self.dc.reset();
        for f in &mut self.tone {
            f.reset();
        }
        self.tuner.reset();
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        // First, so the tuner hears the input even when no model is loaded yet.
        self.listen_to_tuner(buffer);
        if self.model.swap(&self.loader.models) {
            let latency = self.model_latency();
            if latency != self.latency {
                self.latency = latency;
                context.set_latency_samples(latency);
            }
        }
        self.cab.swap(&self.loader.cabs);
        let (Some(mut model), Some(mut cab)) = (self.model.current.take(), self.cab.current.take()) else {
            return ProcessStatus::Normal;
        };
        let normalize = self.params.normalize.value();
        let cab_target = if self.params.cab.value() && !cab.is_empty() { 1.0 } else { 0.0 };
        let cab_step = 1.0 / self.fade_len as f32;
        let (mut input_peak, mut output_peak) = (0.0f32, 0.0f32);

        let channels = buffer.channels().min(MAX_CHANNELS);
        let samples = buffer.samples();
        let io = buffer.as_slice();
        // The model runs a chunk at a time, which is much faster than one sample at a time: the
        // input of a chunk first, then the model, then everything after it, sample by sample.
        let (mut xs, mut ys, mut olds) = ([0.0f32; CHUNK], [0.0f32; CHUNK], [0.0f32; CHUNK]);
        let mut start = 0;
        while channels > 0 && start < samples {
            let n = (samples - start).min(CHUNK);
            for (t, x) in xs[..n].iter_mut().enumerate() {
                let input_gain = self.params.input.smoothed.next();
                // The model is mono: it plays the channels' average.
                let mut v = 0.0;
                for channel in io.iter().take(channels) {
                    v += channel[start + t];
                }
                v = v / channels as f32 * input_gain;
                input_peak = input_peak.max(v.abs());
                *x = v * self.gate.gain(v, self.params.gate.value());
            }

            // The model, crossfading from the one it replaced.
            model.process_block(&xs[..n], &mut ys[..n]);
            let fading = self.model.fading.is_some();
            if let Some(old) = self.model.fading.as_mut() {
                old.process_block(&xs[..n], &mut olds[..n]);
            }

            for t in 0..n {
                let i = start + t;
                if i % TONE_UPDATE == 0 {
                    self.update_tone(TONE_UPDATE as u32);
                }
                let output_gain = self.params.output.smoothed.next();
                let level = |m: &ModelEngine| if normalize && !m.is_empty() { m.normalize_gain } else { 1.0 };
                let mut y = ys[t] * level(&model);
                if fading && self.model.fading.is_some() {
                    let share = self.model.fade(&self.loader.models, self.fade_len);
                    if let Some(old) = self.model.fading.as_ref() {
                        let o = olds[t] * level(old);
                        y = o + (y - o) * share;
                    }
                }
                y = self.dc.process(&self.dc_coefficients, y);
                for (f, c) in self.tone.iter_mut().zip(&self.tone_coefficients) {
                    y = f.process(c, y);
                }

                // The cabinet, crossfading from the one it replaced and following the Cab switch.
                let mut cabbed = [y; MAX_CHANNELS];
                let share = if self.cab.fading.is_some() { self.cab.fade(&self.loader.cabs, self.fade_len) } else { 1.0 };
                let stereo = cab.is_stereo() || self.cab.fading.as_ref().is_some_and(|o| o.is_stereo());
                for (c, out) in cabbed.iter_mut().enumerate().take(if stereo { channels } else { 1 }) {
                    let mut v = cab.process(c, y);
                    if let Some(old) = self.cab.fading.as_mut() {
                        let o = old.process(c, y);
                        v = o + (v - o) * share;
                    }
                    *out = v;
                }
                if !stereo {
                    cabbed[1] = cabbed[0];
                }
                self.cab_mix += (cab_target - self.cab_mix).clamp(-cab_step, cab_step);

                for (c, cabbed) in cabbed.iter().enumerate().take(channels) {
                    let v = (y + (cabbed - y) * self.cab_mix) * output_gain;
                    output_peak = output_peak.max(v.abs());
                    io[c][i] = v;
                }
            }
            start += n;
        }

        self.model.current = Some(model);
        self.cab.current = Some(cab);
        Meters::raise(&self.meters.input, input_peak);
        Meters::raise(&self.meters.output, output_peak);
        self.meters.gate.store(self.gate.openness(), Ordering::Relaxed);
        ProcessStatus::Normal
    }
}

impl ClapPlugin for NamPlayer {
    const CLAP_ID: &'static str = "com.hamelatoire.nam-player";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("Plays Neural Amp Modeler captures of amps and pedals, with a cabinet IR loader");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::AudioEffect,
        ClapFeature::Distortion,
        ClapFeature::Mono,
        ClapFeature::Stereo,
    ];
}

impl Vst3Plugin for NamPlayer {
    const VST3_CLASS_ID: [u8; 16] = *b"HamelatoireNAMPl";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[Vst3SubCategory::Fx, Vst3SubCategory::Distortion];
}

nice_export_clap!(NamPlayer);
nice_export_vst3!(NamPlayer);

#[cfg(test)]
mod tests {
    use super::engine::{block_for, CabEngine, Mailbox, ModelEngine};
    use super::nam::NamFile;
    use super::tone::{Biquad, Coefficients, Gate};
    use serde_json::json;

    /// Everything the audio thread does, under the allocator check: a WaveNet through the rate
    /// bridge, the gate, the tone stack, the cabinet, and swapping engines through the mailboxes.
    #[test]
    fn processing_never_allocates() {
        let file = NamFile::from_json(&json!({
            "version": "0.5.0", "architecture": "WaveNet", "sample_rate": 48000,
            "config": {
                "layers": [{
                    "input_size": 1, "condition_size": 1, "channels": 2, "head_size": 1,
                    "kernel_size": 3, "dilations": [1, 2, 4], "activation": "Tanh", "gated": true, "head_bias": false
                }],
                "head_scale": 0.1
            },
            "weights": vec![0.1f32; 2 + 3 * (4 * 2 * 3 + 4 + 4 + 2 * 2 + 2) + 2 + 1]
        }))
        .expect("a small WaveNet");
        let mut model = Box::new(ModelEngine::new(file.model.clone(), file.sample_rate, 44_100.0, None));
        let models = Mailbox::default();
        models.post(Box::new(ModelEngine::new(file.model, file.sample_rate, 44_100.0, None)));
        let cabs = Mailbox::default();
        let ir: Vec<f32> = (0..20_000).map(|i| (-(i as f32) / 2000.0).exp() * ((i * 7) % 13) as f32 / 13.0).collect();
        let mut cab = Box::new(CabEngine::new(&[ir.clone(), ir], 2, block_for(44_100.0)));
        cabs.post(Box::new(CabEngine::empty()));
        let mut gate = Gate::new(44_100.0);
        let mut biquad = Biquad::default();
        let c = Coefficients::bass(4.0, 44_100.0);
        let mut sum = 0.0;

        nice_assert_no_alloc::assert_no_alloc(|| {
            let (mut xs, mut ys) = ([0.0; 100], [0.0; 100]);
            for block in 0..100 {
                for (t, x) in xs.iter_mut().enumerate() {
                    let v = ((block * 100 + t) as f32 * 0.03).sin() * 0.3;
                    *x = v * gate.gain(v, -60.0);
                }
                model.process_block(&xs, &mut ys);
                for y in ys {
                    let y = biquad.process(&c, y);
                    sum += cab.process(0, y) + cab.process(1, y);
                }
            }
            let new = models.take().expect("posted");
            let old = std::mem::replace(&mut model, new);
            assert!(models.retire(old).is_ok());
            let new = cabs.take().expect("posted");
            let old = std::mem::replace(&mut cab, new);
            assert!(cabs.retire(old).is_ok());
            model.reset();
            sum += model.process(0.1);
        });
        assert!(sum.is_finite());
    }
}
