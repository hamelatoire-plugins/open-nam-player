use crate::ir::response_frequency;
use crate::loader::{CabStatus, Loader, ModelStatus};
use crate::tone::{Coefficients, GATE_OFF_DB};
use crate::tuner::{nearest_note, note_name};
use crate::{Meters, NamPlayer, NamPlayerParams, Task};
use egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, Vec2};
use nice_plug::{context::gui::GuiContext, editor::dpi::LogicalSize, prelude::*};
use nice_plug_egui::{
    create_egui_editor, resizable_window::ResizableWindow, EguiEditor, EguiEditorState,
    EguiNiceSettings, NiceEguiApp, RepaintNotifier,
};
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const BACKGROUND: Color32 = Color32::from_rgb(20, 19, 24);
const PANEL: Color32 = Color32::from_rgb(33, 31, 39);
const GRAPH: Color32 = Color32::from_rgb(14, 13, 18);
const GRID: Color32 = Color32::from_rgb(52, 49, 60);
const FAINT_GRID: Color32 = Color32::from_rgb(32, 30, 38);
const LABEL: Color32 = Color32::from_rgb(146, 140, 156);
const TEXT: Color32 = Color32::from_gray(222);
const ACCENT: Color32 = Color32::from_rgb(240, 164, 64);
const CAB: Color32 = Color32::from_rgb(110, 170, 230);
const WARM: Color32 = Color32::from_rgb(236, 96, 80);
const GOOD: Color32 = Color32::from_rgb(110, 200, 120);
const DIM: Color32 = Color32::from_gray(84);

const WINDOW_SIZE: LogicalSize<f32> = LogicalSize::new(900.0, 620.0);
const MIN_SIZE: LogicalSize<f32> = LogicalSize::new(820.0, 580.0);

pub type Editor = EguiEditor<NamPlayerEditor>;

pub fn default_state() -> Arc<EguiEditorState> {
    EguiEditorState::from_size(WINDOW_SIZE, 1.0)
}

pub fn create(
    editor_state: Arc<EguiEditorState>,
    params: Arc<NamPlayerParams>,
    loader: Arc<Loader>,
    meters: Arc<Meters>,
    executor: AsyncExecutor<NamPlayer>,
) -> Option<Editor> {
    create_egui_editor(
        editor_state,
        RepaintNotifier::new(),
        EguiNiceSettings::new().with_resize_hint(ResizeHint::resizable().with_min_logical_size(MIN_SIZE)),
        NamPlayerEditor {
            params,
            loader,
            meters,
            executor,
            gui: None,
            picked: Arc::new(Mutex::new(None)),
            dialog_open: Arc::new(AtomicBool::new(false)),
            shown: [0.0; 2],
        },
    )
}

/// Which file a button, the dialog or a step through a folder is about.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Model,
    Cab,
}

impl Kind {
    fn extensions(self) -> &'static [&'static str] {
        match self {
            Self::Model => &["nam", "NAM"],
            Self::Cab => &["wav", "wave", "WAV"],
        }
    }

    fn matches(self, path: &Path) -> bool {
        path.extension().is_some_and(|e| self.extensions().iter().any(|x| e.eq_ignore_ascii_case(x)))
    }
}

pub struct NamPlayerEditor {
    params: Arc<NamPlayerParams>,
    loader: Arc<Loader>,
    meters: Arc<Meters>,
    executor: AsyncExecutor<NamPlayer>,
    /// Only set while the window is open.
    gui: Option<GuiContext>,
    /// The file the dialog returned, picked up on the next frame.
    picked: Arc<Mutex<Option<(Kind, PathBuf)>>>,
    dialog_open: Arc<AtomicBool>,
    /// The meters' displayed peaks, falling back slowly.
    shown: [f32; 2],
}

impl NamPlayerEditor {
    fn path(&self, kind: Kind) -> String {
        let m = match kind {
            Kind::Model => &self.params.model_path,
            Kind::Cab => &self.params.ir_path,
        };
        m.lock().map(|p| p.clone()).unwrap_or_default()
    }

    /// Saves the path in the plugin's state and loads it on the background thread.
    fn load(&self, kind: Kind, path: String) {
        let (m, task) = match kind {
            Kind::Model => (&self.params.model_path, Task::LoadModel),
            Kind::Cab => (&self.params.ir_path, Task::LoadCab),
        };
        if let Ok(mut p) = m.lock() {
            *p = path;
        }
        let executor = &self.executor;
        match kind {
            Kind::Model => self.loader.request_model(|| executor.execute_background(task)),
            Kind::Cab => self.loader.request_cab(|| executor.execute_background(task)),
        }
    }

    /// Opens the file dialog. It blocks, so on Windows and Linux it runs on its own thread and
    /// the host stays responsive. macOS only allows dialogs on the main thread, which is where
    /// the editor runs there.
    fn open_dialog(&self, kind: Kind) {
        if self.dialog_open.swap(true, Ordering::AcqRel) {
            return;
        }
        let current = self.path(kind);
        let folder = Path::new(&current).parent().filter(|p| p.is_dir()).map(Path::to_owned);
        let picked = self.picked.clone();
        let open = self.dialog_open.clone();
        let pick = move || {
            let (title, filter) = match kind {
                Kind::Model => ("Load a NAM model", "NAM models"),
                Kind::Cab => ("Load a cabinet IR", "WAV impulse responses"),
            };
            let mut dialog = rfd::FileDialog::new().set_title(title).add_filter(filter, kind.extensions());
            if let Some(folder) = folder {
                dialog = dialog.set_directory(folder);
            }
            if let Some(path) = dialog.pick_file() {
                if let Ok(mut p) = picked.lock() {
                    *p = Some((kind, path));
                }
            }
            open.store(false, Ordering::Release);
        };
        if cfg!(target_os = "macos") {
            pick();
        } else {
            std::thread::spawn(pick);
        }
    }

    /// Loads the previous or next file of the same kind in the same folder, wrapping around.
    fn step(&self, kind: Kind, direction: isize) {
        let current = PathBuf::from(self.path(kind));
        let Some(folder) = current.parent() else { return };
        let Ok(entries) = std::fs::read_dir(folder) else { return };
        let mut files: Vec<PathBuf> =
            entries.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file() && kind.matches(p)).collect();
        if files.is_empty() {
            return;
        }
        files.sort_by_key(|p| p.file_name().map(|n| n.to_string_lossy().to_lowercase()));
        let n = files.len() as isize;
        let next = match files.iter().position(|p| *p == current) {
            Some(i) => (i as isize + direction).rem_euclid(n),
            None => 0,
        };
        self.load(kind, files[next as usize].to_string_lossy().into_owned());
    }
}

impl NiceEguiApp for NamPlayerEditor {
    fn build(
        &mut self,
        ctx: egui::Context,
        gui: GuiContext,
        _frame: &mut nice_plug_egui::Frame,
    ) -> Result<(), nice_plug_egui::baseview::HandlerError> {
        let mut style = (*ctx.global_style()).clone();
        style.visuals = egui::Visuals::dark();
        style.visuals.panel_fill = BACKGROUND;
        style.visuals.selection.bg_fill = ACCENT.gamma_multiply(0.55);
        ctx.set_global_style(style);
        self.gui = Some(gui);
        Ok(())
    }

    fn editor_closed(&mut self) {
        self.gui = None;
        self.meters.tuner_shown.store(false, Ordering::Relaxed);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut nice_plug_egui::Frame) {
        let Some(gui) = self.gui.clone() else {
            return;
        };
        let setter = &gui.param_setter();
        ui.ctx().request_repaint();
        // The audio thread listens to the input for the tuner only while this is set.
        self.meters.tuner_shown.store(true, Ordering::Relaxed);
        let tuner_hz = self.meters.tuner.load(Ordering::Relaxed);
        // Free the engines the audio thread last replaced.
        self.loader.collect();
        if let Some((kind, path)) = self.picked.lock().ok().and_then(|mut p| p.take()) {
            self.load(kind, path.to_string_lossy().into_owned());
        }
        let model = self.loader.model_status.lock().map(|s| s.clone()).unwrap_or_default();
        let cab = self.loader.cab_status.lock().map(|s| s.clone()).unwrap_or_default();
        let sample_rate = self.loader.sample_rate.load(Ordering::Relaxed);
        for (shown, meter) in self.shown.iter_mut().zip([&self.meters.input, &self.meters.output]) {
            let peak = meter.swap(0.0, Ordering::Relaxed);
            *shown = peak.max(*shown * 0.9);
        }
        let gate = self.meters.gate.load(Ordering::Relaxed);
        let params = self.params.clone();

        ResizableWindow::new("resize")
            .min_size(Vec2::new(MIN_SIZE.width, MIN_SIZE.height))
            .show(ui, |ui| {
                egui::Frame::default().inner_margin(10.0).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("OPEN NAM PLAYER").size(17.0).strong().color(Color32::from_gray(228)));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let (text, hover) = rate_note(&model, sample_rate);
                            ui.label(RichText::new(text).color(LABEL)).on_hover_text(hover);
                        });
                    });
                    ui.add_space(6.0);

                    let full = ui.available_rect_before_wrap();
                    ui.allocate_rect(full, Sense::hover());
                    let gap = 10.0;
                    let bar = 58.0;
                    let model_rect = Rect::from_min_size(full.min, Vec2::new(full.width(), bar));
                    let cab_rect = Rect::from_min_size(Pos2::new(full.left(), model_rect.bottom() + gap), Vec2::new(full.width(), bar));
                    let tuner_rect = Rect::from_min_size(Pos2::new(full.left(), cab_rect.bottom() + gap), Vec2::new(full.width(), 64.0));
                    let bottom = Rect::from_min_max(Pos2::new(full.left(), full.bottom() - 108.0), full.max);
                    let middle = Rect::from_min_max(
                        Pos2::new(full.left(), tuner_rect.bottom() + gap),
                        Pos2::new(full.right(), bottom.top() - gap),
                    );
                    let meter_rect = Rect::from_min_max(Pos2::new(middle.right() - 150.0, middle.top()), middle.max);
                    let curve_rect = Rect::from_min_max(middle.min, Pos2::new(meter_rect.left() - gap, middle.bottom()));
                    let switch_rect = Rect::from_min_max(Pos2::new(bottom.right() - 150.0, bottom.top()), bottom.max);
                    let knobs_rect = Rect::from_min_max(bottom.min, Pos2::new(switch_rect.left() - gap, bottom.bottom()));

                    self.file_bar(ui, setter, model_rect, Kind::Model, &model.name, model.error.as_deref(), &model_details(&model));
                    self.file_bar(ui, setter, cab_rect, Kind::Cab, &cab.name, cab.error.as_deref(), &cab_details(&cab));
                    tuner_strip(ui, tuner_rect, tuner_hz);
                    tone_curve(ui, curve_rect, &params, &cab, sample_rate);
                    meters(ui, meter_rect, self.shown, gate, params.gate.value() > GATE_OFF_DB);
                    knobs(ui, setter, knobs_rect, &params);
                    normalize_switch(ui, setter, switch_rect, &params, model.metadata.loudness.is_some() || model.name.is_empty());
                });
            });
    }
}

impl NamPlayerEditor {
    /// The buttons to load, step through and clear a file, and its name and details. The
    /// cabinet's bar also has the Cab switch.
    #[allow(clippy::too_many_arguments)]
    fn file_bar(&self, ui: &mut egui::Ui, setter: &ParamSetter, rect: Rect, kind: Kind, name: &str, error: Option<&str>, details: &str) {
        ui.painter().rect_filled(rect, 6.0, PANEL);
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect.shrink2(Vec2::new(12.0, 10.0))));
        let ui = &mut child;
        let loaded = !self.path(kind).is_empty();
        let (button, hover, empty, empty_hint, tag) = match kind {
            Kind::Model => (
                "Load model…",
                "Choose a .nam file: a capture of an amp, a pedal or a whole rig",
                "No model loaded",
                "The sound passes through the tone controls unchanged until you load one",
                "AMP",
            ),
            Kind::Cab => (
                "Load IR…",
                "Choose a WAV impulse response of a speaker cabinet",
                "No cabinet loaded",
                "Load an IR when the model is an amp or pedal on its own",
                "CAB",
            ),
        };
        ui.horizontal_centered(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.add_sized([34.0, 30.0], egui::Label::new(RichText::new(tag).size(12.0).strong().color(if kind == Kind::Model { ACCENT } else { CAB })));
            let dialog_open = self.dialog_open.load(Ordering::Acquire);
            if ui
                .add_enabled(!dialog_open, egui::Button::new(RichText::new(button).size(14.0)).min_size(Vec2::new(104.0, 30.0)))
                .on_hover_text(hover)
                .clicked()
            {
                self.open_dialog(kind);
            }
            if ui.add_enabled(loaded, egui::Button::new("◀").min_size(Vec2::new(30.0, 30.0))).on_hover_text("The previous file in this folder").clicked() {
                self.step(kind, -1);
            }
            if ui.add_enabled(loaded, egui::Button::new("▶").min_size(Vec2::new(30.0, 30.0))).on_hover_text("The next file in this folder").clicked() {
                self.step(kind, 1);
            }
            ui.add_space(8.0);
            ui.vertical(|ui| {
                ui.set_max_width((ui.available_width() - 160.0).max(100.0));
                ui.spacing_mut().item_spacing.y = 2.0;
                if name.is_empty() {
                    ui.label(RichText::new(empty).size(15.0).color(LABEL));
                    ui.label(RichText::new(empty_hint).color(DIM));
                    return;
                }
                ui.add(egui::Label::new(RichText::new(name).size(15.0).color(TEXT)).truncate()).on_hover_text(self.path(kind));
                match error {
                    Some(error) => {
                        ui.add(egui::Label::new(RichText::new(format!("Couldn't load it: {error}")).color(WARM)).truncate());
                    }
                    None => {
                        ui.add(egui::Label::new(RichText::new(details).color(LABEL)).truncate()).on_hover_text(details);
                    }
                }
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add_enabled(loaded, egui::Button::new("Clear").min_size(Vec2::new(60.0, 30.0))).on_hover_text("Unload the file").clicked() {
                    self.load(kind, String::new());
                }
                if kind == Kind::Cab {
                    let on = self.params.cab.value();
                    if ui
                        .add_sized([60.0, 30.0], egui::Button::selectable(on, if on { "Cab on" } else { "Cab off" }))
                        .on_hover_text("Play through the cabinet, or hear the model without it")
                        .clicked()
                    {
                        set(setter, &self.params.cab, !on);
                    }
                }
            });
        });
    }
}

/// The header's note on the rates and the delay resampling adds.
fn rate_note(model: &ModelStatus, sample_rate: f32) -> (String, String) {
    match model.sample_rate {
        Some(rate) if !model.name.is_empty() && model.error.is_none() && rate.round() != sample_rate.round() => (
            format!("resampled to {} · {:.1} ms latency", khz(rate), model.latency as f32 / sample_rate * 1000.0),
            format!(
                "The model was trained at {}, so it runs at that rate and the plugin converts to and from the session's {}. That adds {} samples of latency, which the host compensates.",
                khz(rate),
                khz(sample_rate),
                model.latency
            ),
        ),
        _ => ("zero latency".to_owned(), "The model runs at the session's rate, so nothing is delayed".to_owned()),
    }
}

fn khz(hz: f32) -> String {
    let k = hz / 1000.0;
    if k.fract().abs() < 0.01 {
        format!("{k:.0} kHz")
    } else {
        format!("{k:.1} kHz")
    }
}

/// "Fender Deluxe Reverb · amp · by Someone · WaveNet, 48 kHz".
fn model_details(s: &ModelStatus) -> String {
    let m = &s.metadata;
    let mut parts = Vec::new();
    let gear = [m.gear_make.as_deref(), m.gear_model.as_deref()].into_iter().flatten().collect::<Vec<_>>();
    let gear = match gear.as_slice() {
        [make, model] if model.starts_with(make) => model.to_string(),
        _ => gear.join(" "),
    };
    if !gear.is_empty() {
        parts.push(gear);
    }
    if let Some(t) = &m.gear_type {
        parts.push(t.replace('_', " + "));
    }
    if let Some(by) = &m.modeled_by {
        parts.push(format!("by {by}"));
    }
    let mut arch = s.architecture.clone();
    if let Some(rate) = s.sample_rate {
        arch = format!("{arch}, {}", khz(rate));
    }
    if s.sizes > 1 {
        arch = format!("{arch}, largest of {} sizes", s.sizes);
    }
    parts.push(arch);
    parts.join(" · ")
}

/// "Mono · 48 kHz · 200 ms".
fn cab_details(s: &CabStatus) -> String {
    let channels = if s.channels > 1 { "Stereo" } else { "Mono" };
    let more = if s.truncated { ", cut to" } else { "" };
    format!("{channels} · {} ·{more} {:.0} ms", khz(s.file_sample_rate), s.seconds * 1000.0)
}

fn panel_title(painter: &egui::Painter, rect: Rect, title: &str) {
    painter.text(rect.left_top() + Vec2::new(12.0, 10.0), Align2::LEFT_TOP, title, FontId::proportional(12.0), LABEL);
}

/// The tone stack's response, and the cabinet's when one is loaded and on.
fn tone_curve(ui: &mut egui::Ui, rect: Rect, params: &NamPlayerParams, cab: &CabStatus, sample_rate: f32) {
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, GRAPH);
    panel_title(&painter, rect, "TONE");
    let plot = Rect::from_min_max(rect.min + Vec2::new(36.0, 30.0), rect.max - Vec2::new(12.0, 26.0));
    let (top_db, bottom_db) = (15.0, -15.0);
    let y_of = |db: f32| plot.top() + (top_db - db.clamp(bottom_db, top_db)) / (top_db - bottom_db) * plot.height();
    let x_of = |hz: f32| plot.left() + plot.width() * (hz / 20.0).ln() / (1000.0f32).ln();
    for db in [-12.0f32, -6.0, 0.0, 6.0, 12.0] {
        let y = y_of(db);
        painter.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], Stroke::new(1.0, if db == 0.0 { GRID } else { FAINT_GRID }));
        painter.text(Pos2::new(plot.left() - 6.0, y), Align2::RIGHT_CENTER, format!("{db:+.0}"), FontId::proportional(10.0), DIM);
    }
    for (hz, label) in [(50.0, ""), (100.0, "100"), (200.0, ""), (500.0, ""), (1000.0, "1k"), (2000.0, ""), (5000.0, ""), (10_000.0, "10k")] {
        let x = x_of(hz);
        painter.line_segment([Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())], Stroke::new(1.0, if label.is_empty() { FAINT_GRID } else { GRID }));
        if !label.is_empty() {
            painter.text(Pos2::new(x, rect.bottom() - 14.0), Align2::CENTER_CENTER, label, FontId::proportional(11.0), DIM);
        }
    }
    let n = 160;
    let stack = [
        Coefficients::bass(params.bass.value(), sample_rate),
        Coefficients::middle(params.middle.value(), sample_rate),
        Coefficients::treble(params.treble.value(), sample_rate),
    ];
    let tone_at = |hz: f32| stack.iter().map(|c| c.gain_db(hz, sample_rate)).sum::<f32>();

    // The cabinet, centred on its level around 1 kHz, behind the tone curve.
    if params.cab.value() && cab.response.len() > 1 && cab.error.is_none() {
        let m = cab.response.len();
        let reference = (0..m).filter(|&i| (500.0..2000.0).contains(&response_frequency(i, m))).map(|i| cab.response[i]).fold(-200.0f32, f32::max);
        let points: Vec<Pos2> = (0..m)
            .map(|i| {
                let hz = response_frequency(i, m);
                Pos2::new(x_of(hz), y_of(cab.response[i] - reference + tone_at(hz)))
            })
            .filter(|p| p.x <= plot.right())
            .collect();
        painter.add(Shape::line(points, Stroke::new(1.5, CAB.gamma_multiply(0.8))));
        painter.text(rect.right_top() + Vec2::new(-12.0, 10.0), Align2::RIGHT_TOP, "with the cabinet", FontId::proportional(11.0), CAB.gamma_multiply(0.8));
    }

    let points: Vec<Pos2> = (0..n)
        .map(|i| {
            let hz = 20.0 * 1000f32.powf(i as f32 / (n - 1) as f32);
            Pos2::new(x_of(hz), y_of(tone_at(hz)))
        })
        .collect();
    let zero = y_of(0.0);
    for pair in points.windows(2) {
        let quad = vec![Pos2::new(pair[0].x, zero), pair[0], pair[1], Pos2::new(pair[1].x, zero)];
        painter.add(Shape::convex_polygon(quad, ACCENT.gamma_multiply(0.1), Stroke::NONE));
    }
    painter.add(Shape::line(points, Stroke::new(2.0, ACCENT)));
}

/// The tuner: the nearest note to the input, how many cents it is off, and a needle from flat
/// to sharp. `hz` is 0 when no clear note is playing (ADR 0014).
fn tuner_strip(ui: &mut egui::Ui, rect: Rect, hz: f32) {
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, PANEL);
    let mid_y = rect.center().y;
    let left = rect.left() + 14.0;
    let track = Rect::from_min_max(Pos2::new(rect.left() + 200.0, mid_y - 1.0), Pos2::new(rect.right() - 24.0, mid_y + 1.0));
    let x_of = |cents: f32| track.center().x + track.width() / 2.0 * cents.clamp(-50.0, 50.0) / 50.0;

    if hz > 0.0 {
        let (midi, cents) = nearest_note(hz);
        let color = if cents.abs() < 5.0 {
            GOOD
        } else if cents.abs() < 20.0 {
            ACCENT
        } else {
            WARM
        };
        painter.text(Pos2::new(left, mid_y), Align2::LEFT_CENTER, note_name(midi), FontId::proportional(28.0), color);
        painter.text(Pos2::new(left + 80.0, mid_y - 9.0), Align2::LEFT_CENTER, format!("{cents:+.0} ¢"), FontId::proportional(14.0), TEXT);
        painter.text(Pos2::new(left + 80.0, mid_y + 10.0), Align2::LEFT_CENTER, format!("{hz:.1} Hz"), FontId::proportional(11.0), LABEL);
        painter.circle_filled(Pos2::new(x_of(cents), mid_y), 6.0, color);
    } else {
        painter.text(Pos2::new(left, mid_y), Align2::LEFT_CENTER, "Play a note", FontId::proportional(15.0), DIM);
    }

    painter.line_segment([track.left_center(), track.right_center()], Stroke::new(2.0, GRID));
    for cents in [-50.0f32, -25.0, 0.0, 25.0, 50.0] {
        let x = x_of(cents);
        let tick = if cents == 0.0 { TEXT } else { LABEL };
        painter.line_segment([Pos2::new(x, mid_y - 9.0), Pos2::new(x, mid_y + 9.0)], Stroke::new(1.0, tick));
        let label = match cents as i32 {
            -50 => "−50",
            0 => "0",
            50 => "+50",
            _ => "",
        };
        if !label.is_empty() {
            painter.text(Pos2::new(x, rect.bottom() - 6.0), Align2::CENTER_BOTTOM, label, FontId::proportional(10.0), DIM);
        }
    }
    painter.text(Pos2::new(rect.right() - 14.0, rect.top() + 8.0), Align2::RIGHT_TOP, "TUNER", FontId::proportional(11.0), LABEL);
}

/// Input and output peak meters, and a light for the gate.
fn meters(ui: &mut egui::Ui, rect: Rect, shown: [f32; 2], gate: f32, gate_on: bool) {
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, PANEL);
    panel_title(&painter, rect, "LEVELS");
    let floor = -60.0;
    let top = rect.top() + 32.0;
    let bottom = rect.bottom() - 30.0;
    let y_of = |db: f32| bottom - (db.clamp(floor, 0.0) - floor) / -floor * (bottom - top);
    for db in [0.0f32, -12.0, -24.0, -36.0, -48.0] {
        let y = y_of(db);
        painter.text(Pos2::new(rect.center().x, y), Align2::CENTER_CENTER, format!("{db:.0}"), FontId::proportional(10.0), DIM);
    }
    for (i, (value, label)) in shown.into_iter().zip(["IN", "OUT"]).enumerate() {
        let x = if i == 0 { rect.left() + 34.0 } else { rect.right() - 34.0 };
        let bar = Rect::from_min_max(Pos2::new(x - 9.0, top), Pos2::new(x + 9.0, bottom));
        painter.rect_filled(bar, 2.0, GRAPH);
        let db = 20.0 * value.max(1e-6).log10();
        let color = if db > -1.0 { WARM } else if db > -12.0 { ACCENT } else { GOOD };
        if db > floor {
            painter.rect_filled(Rect::from_min_max(Pos2::new(bar.left(), y_of(db)), bar.max), 2.0, color);
        }
        painter.text(Pos2::new(x, rect.bottom() - 16.0), Align2::CENTER_CENTER, label, FontId::proportional(11.0), LABEL);
    }
    if gate_on {
        let centre = Pos2::new(rect.center().x, rect.top() + 16.0);
        let closed = 1.0 - gate.clamp(0.0, 1.0);
        painter.circle_filled(centre + Vec2::new(30.0, 0.0), 4.0, if closed > 0.5 { WARM } else { DIM });
        painter.text(centre + Vec2::new(26.0, 0.0), Align2::RIGHT_CENTER, "gate", FontId::proportional(11.0), LABEL);
    }
}

fn set<P: Param>(setter: &ParamSetter, param: &P, value: P::Plain) {
    setter.begin_set_parameter(param);
    setter.set_parameter(param, value);
    setter.end_set_parameter(param);
}

fn knobs(ui: &mut egui::Ui, setter: &ParamSetter, rect: Rect, params: &NamPlayerParams) {
    ui.painter().rect_filled(rect, 6.0, PANEL);
    let knobs: [(&FloatParam, &str, &str, Centre); 6] = [
        (&params.input, "INPUT", "How hard the model is driven. Captures are made for a DI guitar around -18 dBFS", Centre::Unity),
        (&params.gate, "GATE", "Silences the input while it's below this level, so the amp doesn't amplify hiss and hum", Centre::Min),
        (&params.bass, "BASS", "A shelf below about 120 Hz, after the model", Centre::Middle),
        (&params.middle, "MIDDLE", "A wide peak or dip around 650 Hz, after the model", Centre::Middle),
        (&params.treble, "TREBLE", "A shelf above about 2.8 kHz, after the model", Centre::Middle),
        (&params.output, "OUTPUT", "The level after everything else", Centre::Unity),
    ];
    let cell = rect.width() / knobs.len() as f32;
    for (i, (param, label, hover, centre)) in knobs.into_iter().enumerate() {
        let area = Rect::from_min_size(Pos2::new(rect.left() + cell * i as f32, rect.top() + 10.0), Vec2::new(cell, rect.height() - 20.0));
        knob(ui, setter, param, label, hover, centre, area);
    }
}

fn normalize_switch(ui: &mut egui::Ui, setter: &ParamSetter, rect: Rect, params: &NamPlayerParams, available: bool) {
    ui.painter().rect_filled(rect, 6.0, PANEL);
    let hover = if available {
        "Brings every model to the same loudness, from the loudness its file records, so switching models doesn't jump in volume"
    } else {
        "This model's file doesn't record its loudness, so it plays at its own level"
    };
    ui.painter().text(rect.center_top() + Vec2::new(0.0, 16.0), Align2::CENTER_CENTER, "NORMALIZE", FontId::proportional(13.0), Color32::from_gray(225));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(Rect::from_center_size(rect.center() + Vec2::new(0.0, 10.0), Vec2::new(124.0, 28.0))));
    child.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let on = params.normalize.value();
        for (text, value) in [("ON", true), ("OFF", false)] {
            if ui.add_sized([60.0, 26.0], egui::Button::selectable(on == value, text)).on_hover_text(hover).clicked() && on != value {
                set(setter, &params.normalize, value);
            }
        }
    });
    if !available {
        ui.painter().text(rect.center_bottom() - Vec2::new(0.0, 14.0), Align2::CENTER_CENTER, "no loudness in file", FontId::proportional(11.0), DIM);
    }
}

/// Where a knob's arc fills from.
#[derive(Clone, Copy)]
enum Centre {
    Min,
    Middle,
    /// 0 dB on a gain knob.
    Unity,
}

/// A knob with its name and value under it. Drag up and down to turn it (hold Shift for fine
/// steps), double-click to reset it.
fn knob(ui: &mut egui::Ui, setter: &ParamSetter, param: &FloatParam, label: &str, hover: &str, centre: Centre, area: Rect) {
    let size = 44.0;
    let knob_rect = Rect::from_center_size(Pos2::new(area.center().x, area.top() + size / 2.0), Vec2::splat(size));
    let id = ui.scope_id().with(label);
    let response = ui.interact(knob_rect, id, Sense::click_and_drag()).on_hover_text(hover);

    if response.double_clicked() {
        set(setter, param, param.default_plain_value());
    } else if response.drag_started() {
        setter.begin_set_parameter(param);
        let start = param.unmodulated_normalized_value();
        ui.data_mut(|d| d.insert_temp(id, start));
    } else if response.dragged() {
        let fine = ui.input(|i| i.modifiers.shift);
        let delta = -response.drag_delta().y / if fine { 1000.0 } else { 200.0 };
        let normalized = ui.data_mut(|d| {
            let value = d.get_temp_mut_or(id, param.unmodulated_normalized_value());
            *value = (*value + delta).clamp(0.0, 1.0);
            *value
        });
        setter.set_parameter_normalized(param, normalized);
    }
    if response.drag_stopped() {
        setter.end_set_parameter(param);
    }

    let painter = ui.painter();
    let c = knob_rect.center();
    let radius = size / 2.0 - 3.0;
    let (start, sweep) = (0.75 * PI, 1.5 * PI);
    let arc = |from: f32, to: f32| -> Vec<Pos2> {
        (0..=32).map(|i| c + Vec2::angled(start + sweep * (from + (to - from) * i as f32 / 32.0)) * radius).collect()
    };
    let value = param.unmodulated_normalized_value();
    let origin = match centre {
        Centre::Min => 0.0,
        Centre::Middle => 0.5,
        Centre::Unity => param.preview_normalized(1.0),
    };
    painter.add(Shape::line(arc(0.0, 1.0), Stroke::new(4.0, GRID)));
    painter.add(Shape::line(arc(origin.min(value), origin.max(value)), Stroke::new(4.0, ACCENT)));
    let hovered = response.hovered() || response.dragged();
    painter.circle_filled(c, radius - 6.0, Color32::from_gray(if hovered { 72 } else { 56 }));
    let angle = start + sweep * value;
    painter.line_segment(
        [c + Vec2::angled(angle) * (radius - 14.0), c + Vec2::angled(angle) * (radius - 7.0)],
        Stroke::new(3.0, Color32::WHITE),
    );
    painter.text(Pos2::new(area.center().x, knob_rect.bottom() + 6.0), Align2::CENTER_TOP, label, FontId::proportional(13.0), Color32::from_gray(225));
    painter.text(Pos2::new(area.center().x, knob_rect.bottom() + 23.0), Align2::CENTER_TOP, param.to_string(), FontId::proportional(12.0), LABEL);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nam::Metadata;

    #[test]
    fn describes_the_files() {
        let model = ModelStatus {
            name: "amp.nam".into(),
            architecture: "WaveNet".into(),
            sample_rate: Some(48_000.0),
            sizes: 2,
            metadata: Metadata {
                gear_make: Some("Mark Bass".into()),
                gear_model: Some("Mark Bass Little Mark Tube 800".into()),
                gear_type: Some("amp_cab".into()),
                modeled_by: Some("someone".into()),
                ..Metadata::default()
            },
            ..ModelStatus::default()
        };
        assert_eq!(model_details(&model), "Mark Bass Little Mark Tube 800 · amp + cab · by someone · WaveNet, 48 kHz, largest of 2 sizes");
        let cab = CabStatus { channels: 1, file_sample_rate: 44_100.0, seconds: 0.2, ..CabStatus::default() };
        assert_eq!(cab_details(&cab), "Mono · 44.1 kHz · 200 ms");
        let (note, _) = rate_note(&ModelStatus { latency: 40, ..model }, 44_100.0);
        assert_eq!(note, "resampled to 48 kHz · 0.9 ms latency");
    }
}
