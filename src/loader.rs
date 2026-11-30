//! Loads the chosen model and cabinet IR, builds their engines and posts them to the audio
//! thread. Runs on the background thread, or on the host's thread in `activate()` (ADR 0006).

use crate::engine::{block_for, CabEngine, Mailbox, ModelEngine};
use crate::ir::{self, Ir};
use crate::nam::{Metadata, NamFile};
use crate::NamPlayerParams;
use nice_plug::prelude::AtomicF32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// The longest cabinet IR the plugin convolves. Cabinets ring for well under this.
pub const MAX_IR_MS: f32 = 500.0;
/// Points in the cabinet's frequency response display.
pub const RESPONSE_POINTS: usize = 200;
/// The largest .nam file it reads. Big captures are a few megabytes.
const MAX_MODEL_BYTES: u64 = 64 << 20;

/// What the editor shows about the loaded model. Only the loader and the editor lock it.
#[derive(Clone, Debug, Default)]
pub struct ModelStatus {
    /// The file's name, or empty when none is loaded.
    pub name: String,
    pub error: Option<String>,
    pub architecture: String,
    pub version: String,
    pub sample_rate: Option<f32>,
    pub sizes: usize,
    pub metadata: Metadata,
    /// The delay resampling adds, in samples at the session's rate.
    pub latency: usize,
}

/// What the editor shows about the loaded cabinet IR.
#[derive(Clone, Debug, Default)]
pub struct CabStatus {
    pub name: String,
    pub error: Option<String>,
    pub channels: usize,
    pub file_sample_rate: f32,
    pub seconds: f32,
    pub truncated: bool,
    /// The response's magnitude in dB at [`ir::response_frequency`]'s points.
    pub response: Vec<f32>,
}

/// Coalesces requests to rebuild one engine, so turning a knob or clicking quickly doesn't pile
/// up background tasks.
#[derive(Default)]
struct Requests {
    /// Bumped by every request, so a build that started before a change runs again.
    requested: AtomicU32,
    /// A build is queued or running.
    busy: AtomicBool,
}

impl Requests {
    fn request(&self, schedule: impl FnOnce()) {
        self.requested.fetch_add(1, Ordering::AcqRel);
        if !self.busy.swap(true, Ordering::AcqRel) {
            schedule();
        }
    }

    fn run(&self, build: impl Fn()) {
        loop {
            let seen = self.requested.load(Ordering::Acquire);
            build();
            if self.requested.load(Ordering::Acquire) == seen {
                self.busy.store(false, Ordering::Release);
                // A request between the check and the store saw `busy` and scheduled nothing.
                if self.requested.load(Ordering::Acquire) == seen || self.busy.swap(true, Ordering::AcqRel) {
                    return;
                }
            }
        }
    }
}

struct CachedCab {
    path: PathBuf,
    sample_rate: f32,
    ir: Ir,
    file_channels: usize,
    file_sample_rate: f32,
    truncated: bool,
}

pub struct Loader {
    params: Arc<NamPlayerParams>,
    pub models: Mailbox<ModelEngine>,
    pub cabs: Mailbox<CabEngine>,
    pub model_status: Mutex<ModelStatus>,
    pub cab_status: Mutex<CabStatus>,
    pub sample_rate: AtomicF32,
    pub bus_channels: AtomicUsize,
    model_cache: Mutex<Option<(PathBuf, NamFile)>>,
    cab_cache: Mutex<Option<CachedCab>>,
    model_requests: Requests,
    cab_requests: Requests,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

impl Loader {
    pub fn new(params: Arc<NamPlayerParams>) -> Self {
        Self {
            params,
            models: Mailbox::default(),
            cabs: Mailbox::default(),
            model_status: Mutex::new(ModelStatus::default()),
            cab_status: Mutex::new(CabStatus::default()),
            sample_rate: AtomicF32::new(48_000.0),
            bus_channels: AtomicUsize::new(2),
            model_cache: Mutex::new(None),
            cab_cache: Mutex::new(None),
            model_requests: Requests::default(),
            cab_requests: Requests::default(),
        }
    }

    /// Asks for the model to be rebuilt. `schedule` queues [`run_model`](Self::run_model) on
    /// the background thread, and is only called when no build is queued or running.
    pub fn request_model(&self, schedule: impl FnOnce()) {
        self.model_requests.request(schedule);
    }

    pub fn request_cab(&self, schedule: impl FnOnce()) {
        self.cab_requests.request(schedule);
    }

    pub fn run_model(&self) {
        self.model_requests.run(|| self.build_model());
    }

    pub fn run_cab(&self) {
        self.cab_requests.run(|| self.build_cab());
    }

    /// Frees engines the audio thread is done with. Not for the audio thread.
    pub fn collect(&self) {
        self.models.collect();
        self.cabs.collect();
    }

    /// Reads the model file if it changed, prewarms a copy at the current rate and posts it.
    pub fn build_model(&self) {
        self.models.collect();
        let path = lock(&self.params.model_path).clone();
        let host_rate = self.sample_rate.load(Ordering::Relaxed);
        let mut cache = lock(&self.model_cache);
        if path.is_empty() {
            *cache = None;
            *lock(&self.model_status) = ModelStatus::default();
            self.models.post(Box::new(ModelEngine::empty()));
            return;
        }
        let path = PathBuf::from(path);
        if cache.as_ref().is_none_or(|(p, _)| *p != path) {
            match read_model(&path) {
                Ok(file) => *cache = Some((path.clone(), file)),
                Err(error) => {
                    // Keep playing what's loaded, and say why the new file isn't.
                    let mut status = lock(&self.model_status);
                    status.name = file_name(&path);
                    status.error = Some(error);
                    return;
                }
            }
        }
        let Some((_, file)) = cache.as_ref() else { return };
        let engine = ModelEngine::new(file.model.clone(), file.sample_rate, host_rate, file.metadata.loudness);
        let status = ModelStatus {
            name: file_name(&path),
            error: None,
            architecture: file.architecture.clone(),
            version: file.version.clone(),
            sample_rate: file.sample_rate,
            sizes: file.sizes,
            metadata: file.metadata.clone(),
            latency: engine.latency(),
        };
        self.models.post(Box::new(engine));
        *lock(&self.model_status) = status;
    }

    /// Reads the IR file if it or the rate changed, normalizes it and posts its engine.
    pub fn build_cab(&self) {
        self.cabs.collect();
        let path = lock(&self.params.ir_path).clone();
        let sample_rate = self.sample_rate.load(Ordering::Relaxed);
        let bus_channels = self.bus_channels.load(Ordering::Relaxed);
        let mut cache = lock(&self.cab_cache);
        if path.is_empty() {
            *cache = None;
            *lock(&self.cab_status) = CabStatus::default();
            self.cabs.post(Box::new(CabEngine::empty()));
            return;
        }
        let path = PathBuf::from(path);
        if cache.as_ref().is_none_or(|c| c.path != path || c.sample_rate != sample_rate) {
            match read_cab(&path, sample_rate) {
                Ok(c) => *cache = Some(c),
                Err(error) => {
                    let mut status = lock(&self.cab_status);
                    status.name = file_name(&path);
                    status.error = Some(error);
                    return;
                }
            }
        }
        let Some(c) = cache.as_ref() else { return };
        let shaped = ir::shape(&c.ir, 0.0, MAX_IR_MS, true);
        let status = CabStatus {
            name: file_name(&path),
            error: None,
            channels: c.file_channels,
            file_sample_rate: c.file_sample_rate,
            seconds: shaped.first().map_or(0, Vec::len) as f32 / sample_rate,
            truncated: c.truncated,
            response: ir::response(&shaped, sample_rate, RESPONSE_POINTS),
        };
        self.cabs.post(Box::new(CabEngine::new(&shaped, bus_channels, block_for(sample_rate))));
        *lock(&self.cab_status) = status;
    }
}

fn read_model(path: &Path) -> Result<NamFile, String> {
    let size = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if size > MAX_MODEL_BYTES {
        return Err("the file is too big to be a model".to_owned());
    }
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    NamFile::parse(&text)
}

fn read_cab(path: &Path, sample_rate: f32) -> Result<CachedCab, String> {
    let max_seconds = MAX_IR_MS / 1000.0;
    let file = ir::read_wav(path, max_seconds + 0.01)?;
    let truncated = file.seconds() > max_seconds;
    let channels = file.channels.iter().map(|c| ir::resample(c, file.sample_rate, sample_rate)).collect();
    Ok(CachedCab {
        path: path.to_owned(),
        sample_rate,
        ir: Ir { channels, sample_rate },
        file_channels: file.channels.len(),
        file_sample_rate: file.sample_rate,
        truncated,
    })
}
