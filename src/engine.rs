//! What the audio thread runs for a loaded model and a loaded cabinet IR, and the lock-free
//! handover from the loader to the audio thread and back (ADR 0006).

use crate::convolver::{Convolver, Kernel};
use crate::nam::Model;
use crate::resample::RateBridge;
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};

pub const MAX_CHANNELS: usize = 2;

/// The loudness Normalize brings every model to, in dB, as NAM's own plugin does.
pub const TARGET_LOUDNESS_DB: f32 = -18.0;

/// The partition size of the IR's convolution for a sample rate: 128 samples at 44.1 and 48 kHz,
/// doubled for each doubling of the rate.
pub fn block_for(sample_rate: f32) -> usize {
    128 * ((sample_rate / 48_000.0).ceil().max(1.0) as usize).next_power_of_two()
}

/// A model ready to play: the network, the state it starts from, and the bridge to its own rate.
pub struct ModelEngine {
    model: Option<Model>,
    /// The network just after prewarming, to go back to on reset without running it again.
    rest: Option<Model>,
    bridge: Option<RateBridge>,
    /// The gain that brings the model to [`TARGET_LOUDNESS_DB`], or 1 if it doesn't say how loud it is.
    pub normalize_gain: f32,
}

impl ModelEngine {
    /// No model: the input passes through.
    pub fn empty() -> Self {
        Self { model: None, rest: None, bridge: None, normalize_gain: 1.0 }
    }

    /// Prewarms the model and builds the bridge from `host_rate` to `model_rate`, if they differ.
    /// Not for the audio thread.
    pub fn new(mut model: Model, model_rate: Option<f32>, host_rate: f32, loudness: Option<f32>) -> Self {
        let bridge = model_rate
            .map(|r| r.round() as u32)
            .filter(|&r| r > 0 && r != host_rate.round() as u32)
            .map(|r| RateBridge::new(host_rate.round() as u32, r));
        model.prewarm();
        let normalize_gain = loudness.map_or(1.0, |l| 10f32.powf((TARGET_LOUDNESS_DB - l) / 20.0));
        Self { rest: Some(model.clone()), model: Some(model), bridge, normalize_gain }
    }

    pub fn is_empty(&self) -> bool {
        self.model.is_none()
    }

    /// The delay resampling adds, in samples at the session's rate.
    pub fn latency(&self) -> usize {
        self.bridge.as_ref().map_or(0, RateBridge::latency)
    }

    pub fn reset(&mut self) {
        if let (Some(m), Some(r)) = (&mut self.model, &self.rest) {
            m.copy_state(r);
        }
        if let Some(b) = &mut self.bridge {
            b.reset();
        }
    }

    /// Runs `input` through the model into `output`, at the model's rate.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        let Some(model) = &mut self.model else {
            output.copy_from_slice(input);
            return;
        };
        match &mut self.bridge {
            Some(bridge) => bridge.process_block(input, output, |io| model.process_block(io)),
            None => {
                output.copy_from_slice(input);
                model.process_block(output);
            }
        }
    }

    /// One sample, for tests.
    pub fn process(&mut self, x: f32) -> f32 {
        let mut y = [0.0];
        self.process_block(&[x], &mut y);
        y[0]
    }
}

/// A cabinet IR's convolution. With no response it passes the input through.
pub struct CabEngine {
    kernels: Vec<Kernel>,
    convolvers: Vec<Convolver>,
}

impl CabEngine {
    pub fn empty() -> Self {
        Self { kernels: Vec::new(), convolvers: Vec::new() }
    }

    /// One or two channels of response. A stereo response gives the two output channels each
    /// their own cabinet, or the average on a mono bus.
    pub fn new(response: &[Vec<f32>], bus_channels: usize, block: usize) -> Self {
        let kernels: Vec<Kernel> = match (response.len(), bus_channels.clamp(1, MAX_CHANNELS)) {
            (0, _) => return Self::empty(),
            (1, _) => vec![Kernel::new(&response[0], block)],
            (_, 1) => {
                let mid: Vec<f32> = response[0].iter().zip(&response[1]).map(|(l, r)| 0.5 * (l + r)).collect();
                vec![Kernel::new(&mid, block)]
            }
            _ => vec![Kernel::new(&response[0], block), Kernel::new(&response[1], block)],
        };
        let convolvers = kernels.iter().map(Convolver::new).collect();
        Self { kernels, convolvers }
    }

    pub fn is_empty(&self) -> bool {
        self.kernels.is_empty()
    }

    /// Whether each output channel gets its own response.
    pub fn is_stereo(&self) -> bool {
        self.kernels.len() > 1
    }

    pub fn tail(&self) -> usize {
        self.kernels.iter().map(Kernel::len).max().unwrap_or(0)
    }

    pub fn reset(&mut self) {
        for c in &mut self.convolvers {
            c.reset();
        }
    }

    /// Convolves one sample with the response of `channel` (0 for a mono response).
    #[inline]
    pub fn process(&mut self, channel: usize, x: f32) -> f32 {
        if self.kernels.is_empty() {
            return x;
        }
        let c = channel.min(self.kernels.len() - 1);
        self.convolvers[c].process(&self.kernels[c], x)
    }
}

/// Hands engines from the loader to the audio thread and back without locks or allocation on
/// the audio thread. The loader [`post`](Self::post)s a new engine. The audio thread
/// [`take`](Self::take)s it and later [`retire`](Self::retire)s the one it replaced, which the
/// loader or the editor frees with [`collect`](Self::collect), so the audio thread never frees
/// memory either.
pub struct Mailbox<T> {
    incoming: AtomicPtr<T>,
    retired: AtomicPtr<T>,
}

impl<T> Default for Mailbox<T> {
    fn default() -> Self {
        Self { incoming: AtomicPtr::new(ptr::null_mut()), retired: AtomicPtr::new(ptr::null_mut()) }
    }
}

impl<T> Mailbox<T> {
    /// Offers a new engine, replacing one the audio thread hasn't taken yet. Not for the audio
    /// thread, since it may free that one.
    pub fn post(&self, engine: Box<T>) {
        let old = self.incoming.swap(Box::into_raw(engine), Ordering::AcqRel);
        if !old.is_null() {
            // SAFETY: only `post` and `take` swap pointers out of `incoming`, and each pointer
            // came from `Box::into_raw`, so whoever swaps it out owns it.
            drop(unsafe { Box::from_raw(old) });
        }
        self.collect();
    }

    /// The newest posted engine, if there's one. Real-time safe.
    pub fn take(&self) -> Option<Box<T>> {
        let engine = self.incoming.swap(ptr::null_mut(), Ordering::AcqRel);
        // SAFETY: as in `post`.
        (!engine.is_null()).then(|| unsafe { Box::from_raw(engine) })
    }

    /// Hands back an engine the audio thread is done with. Real-time safe. Gives it back if the
    /// last one hasn't been collected yet, so the caller can try again later.
    pub fn retire(&self, engine: Box<T>) -> Result<(), Box<T>> {
        let raw = Box::into_raw(engine);
        match self.retired.compare_exchange(ptr::null_mut(), raw, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => Ok(()),
            // SAFETY: the exchange failed, so `raw` is still only ours.
            Err(_) => Err(unsafe { Box::from_raw(raw) }),
        }
    }

    /// Frees a retired engine. Not for the audio thread.
    pub fn collect(&self) {
        let old = self.retired.swap(ptr::null_mut(), Ordering::AcqRel);
        if !old.is_null() {
            // SAFETY: only `collect` swaps pointers out of `retired`.
            drop(unsafe { Box::from_raw(old) });
        }
    }
}

impl<T> Drop for Mailbox<T> {
    fn drop(&mut self) {
        drop(self.take());
        self.collect();
    }
}

// SAFETY: the mailbox only moves owned boxes between threads.
unsafe impl<T: Send> Send for Mailbox<T> {}
unsafe impl<T: Send> Sync for Mailbox<T> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nam::NamFile;
    use serde_json::json;

    fn gain_model(gain: f32, rate: u32) -> NamFile {
        NamFile::from_json(&json!({
            "version": "0.5.0", "architecture": "Linear", "sample_rate": rate,
            "config": {"receptive_field": 1, "bias": false}, "weights": [gain],
            "metadata": {"loudness": -12.0}
        }))
        .unwrap()
    }

    #[test]
    fn empty_engines_pass_the_input_through() {
        assert_eq!(ModelEngine::empty().process(0.3), 0.3);
        assert_eq!(CabEngine::empty().process(1, -0.7), -0.7);
    }

    #[test]
    fn model_at_the_session_rate_has_no_latency() {
        let f = gain_model(0.5, 48_000);
        let mut e = ModelEngine::new(f.model, f.sample_rate, 48_000.0, f.metadata.loudness);
        assert_eq!(e.latency(), 0);
        assert_eq!(e.process(1.0), 0.5);
        // -12 dB loud, brought to -18 dB.
        assert!((e.normalize_gain - 0.5012).abs() < 1e-3);
    }

    #[test]
    fn model_at_another_rate_is_bridged() {
        let f = gain_model(0.5, 48_000);
        let mut e = ModelEngine::new(f.model, f.sample_rate, 44_100.0, None);
        let l = e.latency();
        assert!(l > 0);
        let x: Vec<f32> = (0..20_000).map(|i| (i as f32 * 0.05).sin()).collect();
        let y: Vec<f32> = x.iter().map(|&v| e.process(v)).collect();
        let worst = (l + 1000..x.len()).map(|i| (y[i] - 0.5 * x[i - l]).abs()).fold(0.0f32, f32::max);
        assert!(worst < 2e-3, "{worst}");
        e.reset();
        assert_eq!(e.process(1.0), 0.0, "reset empties the bridge");
    }

    #[test]
    fn stereo_response_keeps_the_channels_apart() {
        let mut e = CabEngine::new(&[vec![1.0], vec![0.5]], 2, 128);
        assert!(e.is_stereo());
        assert_eq!(e.process(0, 1.0), 1.0);
        assert_eq!(e.process(1, 1.0), 0.5);
        let mut mono = CabEngine::new(&[vec![1.0], vec![0.5]], 1, 128);
        assert_eq!(mono.process(0, 1.0), 0.75);
    }

    #[test]
    fn mailbox_hands_over_the_newest_engine_and_takes_back_the_old() {
        let mailbox = Mailbox::<CabEngine>::default();
        assert!(mailbox.take().is_none());
        mailbox.post(Box::new(CabEngine::new(&[vec![1.0]], 1, 128)));
        mailbox.post(Box::new(CabEngine::new(&[vec![0.5]], 1, 128)));
        let mut newest = mailbox.take().unwrap();
        assert_eq!(newest.process(0, 1.0), 0.5);
        assert!(mailbox.take().is_none());
        assert!(mailbox.retire(newest).is_ok());
        let second = mailbox.retire(Box::new(CabEngine::empty()));
        assert!(second.is_err(), "the slot is full until it's collected");
        mailbox.collect();
        assert!(mailbox.retire(second.unwrap_err()).is_ok());
    }
}
