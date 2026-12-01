//! Reading .nam files and running the networks in them (ADR 0003).

pub mod activations;
pub mod layers;
pub mod lstm;
pub mod wavenet;

use lstm::{Linear, Lstm};
use serde_json::Value;
use wavenet::WaveNet;

/// The oldest and newest .nam versions this player reads, as NAM Core does.
const EARLIEST: (u64, u64, u64) = (0, 5, 0);
const LATEST: (u64, u64) = (0, 7);

/// A network ready to run, one sample at a time.
#[derive(Clone)]
pub enum Model {
    WaveNet(Box<WaveNet>),
    Lstm(Box<Lstm>),
    Linear(Box<Linear>),
}

impl Model {
    /// Replaces each sample of `io` with the model's output for it.
    #[inline]
    pub fn process_block(&mut self, io: &mut [f32]) {
        match self {
            Self::WaveNet(m) => m.process_block(io),
            Self::Lstm(m) => io.iter_mut().for_each(|v| *v = m.process(*v)),
            Self::Linear(m) => io.iter_mut().for_each(|v| *v = m.process(*v)),
        }
    }

    /// One sample. A WaveNet runs far faster in blocks, through [`process_block`](Self::process_block).
    pub fn process(&mut self, x: f32) -> f32 {
        let mut io = [x];
        self.process_block(&mut io);
        io[0]
    }

    pub fn prewarm_samples(&self) -> usize {
        match self {
            Self::WaveNet(m) => m.prewarm_samples(),
            Self::Lstm(m) => m.prewarm_samples(),
            Self::Linear(m) => m.prewarm_samples(),
        }
    }

    /// Runs silence through the network so it starts from its resting state, not from zeros.
    pub fn prewarm(&mut self) {
        let mut left = self.prewarm_samples();
        while left > 0 {
            let mut silence = [0.0; layers::BLOCK];
            let n = left.min(layers::BLOCK);
            self.process_block(&mut silence[..n]);
            left -= n;
        }
    }

    /// Goes back to `from`'s state without allocating. Both must be copies of the same network.
    pub fn copy_state(&mut self, from: &Self) {
        match (self, from) {
            (Self::WaveNet(a), Self::WaveNet(b)) => a.copy_state(b),
            (Self::Lstm(a), Self::Lstm(b)) => a.copy_state(b),
            (Self::Linear(a), Self::Linear(b)) => a.copy_state(b),
            _ => {}
        }
    }
}

/// What the file says about the capture.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Metadata {
    pub name: Option<String>,
    pub modeled_by: Option<String>,
    pub gear_make: Option<String>,
    pub gear_model: Option<String>,
    pub gear_type: Option<String>,
    pub tone_type: Option<String>,
    /// How loud the model plays a standard test signal, in dB.
    pub loudness: Option<f32>,
    /// The level in dBu that a full-scale input to the model stands for, if it was calibrated.
    pub input_level_dbu: Option<f32>,
    pub output_level_dbu: Option<f32>,
}

impl Metadata {
    fn from_json(v: Option<&Value>) -> Self {
        let Some(v) = v.filter(|v| v.is_object()) else { return Self::default() };
        let text = |k: &str| v.get(k).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned);
        let number = |k: &str| v.get(k).and_then(Value::as_f64).map(|n| n as f32);
        Self {
            name: text("name"),
            modeled_by: text("modeled_by"),
            gear_make: text("gear_make"),
            gear_model: text("gear_model"),
            gear_type: text("gear_type"),
            tone_type: text("tone_type"),
            loudness: number("loudness"),
            input_level_dbu: number("input_level_dbu"),
            output_level_dbu: number("output_level_dbu"),
        }
    }
}

/// A loaded .nam file.
#[derive(Clone)]
pub struct NamFile {
    pub model: Model,
    pub metadata: Metadata,
    /// The rate the model was trained at, if the file says.
    pub sample_rate: Option<f32>,
    /// "WaveNet", "LSTM" or "Linear".
    pub architecture: String,
    pub version: String,
    /// How many sizes a slimmable file offers; the largest is the one played.
    pub sizes: usize,
}

fn parse_version(v: &str) -> Option<(u64, u64, u64)> {
    let mut parts = v.trim().split('.').map(|p| p.parse::<u64>().ok());
    let version = (parts.next()??, parts.next()??, parts.next()??);
    parts.next().is_none().then_some(version)
}

impl NamFile {
    pub fn parse(text: &str) -> Result<Self, String> {
        let json: Value = serde_json::from_str(text).map_err(|e| format!("not a .nam file ({e})"))?;
        Self::from_json(&json)
    }

    pub fn from_json(json: &Value) -> Result<Self, String> {
        let version = json.get("version").and_then(Value::as_str).ok_or("the file has no version")?;
        let parsed = parse_version(version).ok_or_else(|| format!("the version {version} isn't valid"))?;
        if parsed < EARLIEST || (parsed.0, parsed.1) > LATEST {
            return Err(format!("version {version} isn't supported (0.5 to 0.7 are)"));
        }
        let architecture = json.get("architecture").and_then(Value::as_str).ok_or("the file has no architecture")?;
        let config = json.get("config").ok_or("the file has no config")?;
        let sample_rate = json.get("sample_rate").and_then(Value::as_f64).filter(|r| *r > 0.0).map(|r| r as f32);
        let metadata = Metadata::from_json(json.get("metadata"));

        if architecture == "SlimmableContainer" {
            // Each submodel is a whole .nam model, sorted from smallest to largest.
            let submodels = config.get("submodels").and_then(Value::as_array).filter(|s| !s.is_empty()).ok_or("the container has no models")?;
            let largest = submodels.last().and_then(|s| s.get("model")).ok_or("the container's model is missing")?;
            let mut inner = Self::from_json(largest)?;
            if inner.metadata == Metadata::default() || metadata.name.is_some() {
                inner.metadata = Metadata { loudness: metadata.loudness.or(inner.metadata.loudness), ..metadata };
            }
            inner.sample_rate = sample_rate.or(inner.sample_rate);
            inner.sizes = submodels.len();
            inner.version = version.to_owned();
            return Ok(inner);
        }

        let weights: Vec<f32> = json
            .get("weights")
            .and_then(Value::as_array)
            .ok_or("the file has no weights")?
            .iter()
            .map(|w| w.as_f64().map(|v| v as f32).ok_or("a weight isn't a number"))
            .collect::<Result<_, _>>()?;
        let model = match architecture {
            "WaveNet" => Model::WaveNet(Box::new(WaveNet::new(config, &weights)?)),
            "LSTM" => Model::Lstm(Box::new(Lstm::new(config, &weights, sample_rate.unwrap_or(48_000.0))?)),
            "Linear" => Model::Linear(Box::new(Linear::new(config, &weights)?)),
            other => return Err(format!("the {other} architecture isn't supported yet")),
        };
        Ok(Self { model, metadata, sample_rate, architecture: architecture.to_owned(), version: version.to_owned(), sizes: 1 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn linear(version: &str) -> Value {
        json!({
            "version": version, "architecture": "Linear", "sample_rate": 44100,
            "config": {"receptive_field": 2, "bias": false}, "weights": [0.5, 0.25],
            "metadata": {"loudness": -20.5, "gear_make": "Acme", "modeled_by": " "}
        })
    }

    #[test]
    fn reads_versions_metadata_and_rate() {
        let f = NamFile::from_json(&linear("0.5.4")).unwrap();
        assert_eq!(f.sample_rate, Some(44_100.0));
        assert_eq!(f.metadata.loudness, Some(-20.5));
        assert_eq!(f.metadata.gear_make.as_deref(), Some("Acme"));
        assert_eq!(f.metadata.modeled_by, None);
        assert!(NamFile::from_json(&linear("0.4.0")).is_err());
        assert!(NamFile::from_json(&linear("0.8.0")).is_err());
        assert!(NamFile::from_json(&linear("1.0")).is_err());
        assert!(NamFile::from_json(&linear("0.7.3")).is_ok());
    }

    #[test]
    fn container_plays_its_largest_model() {
        let small = json!({"version": "0.7.0", "architecture": "Linear", "config": {"receptive_field": 1, "bias": false}, "weights": [0.1]});
        let large = json!({"version": "0.7.0", "architecture": "Linear", "config": {"receptive_field": 1, "bias": false}, "weights": [0.9]});
        let file = json!({
            "version": "0.7.0", "architecture": "SlimmableContainer", "sample_rate": 48000, "weights": [],
            "config": {"submodels": [{"max_value": 0.5, "model": small}, {"max_value": 1, "model": large}]},
            "metadata": {"name": "Amp", "loudness": -27.0}
        });
        let mut f = NamFile::from_json(&file).unwrap();
        assert_eq!(f.sizes, 2);
        assert_eq!(f.model.process(1.0), 0.9);
        assert_eq!(f.metadata.name.as_deref(), Some("Amp"));
        assert_eq!(f.sample_rate, Some(48_000.0));
    }
}
