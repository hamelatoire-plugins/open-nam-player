//! The activation functions a .nam file can name, with the formulas of NAM Core (ADR 0003).

use super::layers::BLOCK;
use serde_json::Value;

#[derive(Clone, Debug, PartialEq)]
pub enum Activation {
    /// What a layer without gating has as its unused secondary activation.
    Identity,
    Tanh,
    Fasttanh,
    Hardtanh,
    ReLU,
    LeakyReLU(f32),
    /// One negative slope per channel, repeating if there are fewer slopes than channels.
    PReLU(Vec<f32>),
    Sigmoid,
    SiLU,
    Hardswish,
    LeakyHardtanh { min: f32, max: f32, min_slope: f32, max_slope: f32 },
    Softsign,
}

impl Activation {
    /// Reads `"Tanh"` or `{"type": "LeakyReLU", "negative_slope": 0.01}`. `null` is the identity,
    /// which is what an ungated layer's secondary activation is written as.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let (name, object) = match value {
            Value::Null => return Ok(Self::Identity),
            Value::String(s) => (s.as_str(), None),
            Value::Object(o) => (o.get("type").and_then(Value::as_str).ok_or("an activation has no type")?, Some(o)),
            _ => return Err("an activation is neither a name nor an object".to_owned()),
        };
        let number = |key: &str, default: f32| {
            object.and_then(|o| o.get(key)).and_then(Value::as_f64).map_or(default, |v| v as f32)
        };
        Ok(match name {
            "Tanh" => Self::Tanh,
            "Fasttanh" => Self::Fasttanh,
            "Hardtanh" => Self::Hardtanh,
            "ReLU" => Self::ReLU,
            "LeakyReLU" => Self::LeakyReLU(number("negative_slope", 0.01)),
            "PReLU" => {
                let slopes = object.and_then(|o| o.get("negative_slopes")).and_then(Value::as_array);
                match slopes {
                    Some(s) if !s.is_empty() => Self::PReLU(s.iter().map(|v| v.as_f64().unwrap_or(0.01) as f32).collect()),
                    _ => Self::PReLU(vec![number("negative_slope", 0.01)]),
                }
            }
            "Sigmoid" => Self::Sigmoid,
            "SiLU" => Self::SiLU,
            "Hardswish" => Self::Hardswish,
            "LeakyHardtanh" | "LeakyHardTanh" => Self::LeakyHardtanh {
                min: number("min_val", -1.0),
                max: number("max_val", 1.0),
                min_slope: number("min_slope", 0.01),
                max_slope: number("max_slope", 0.01),
            },
            "Softsign" => Self::Softsign,
            other => return Err(format!("the activation {other} isn't supported")),
        })
    }

    /// Applies the activation to `x`, which is channel `channel` of its layer.
    #[inline]
    pub fn one(&self, x: f32, channel: usize) -> f32 {
        match self {
            Self::Identity => x,
            // NAM's plugin switches NAM Core to its fast tanh, so captures sound as they do there.
            Self::Tanh => fast_tanh(x),
            Self::Fasttanh => fast_tanh(x),
            Self::Hardtanh => x.clamp(-1.0, 1.0),
            Self::ReLU => x.max(0.0),
            Self::LeakyReLU(slope) => leaky_relu(x, *slope),
            Self::PReLU(slopes) => leaky_relu(x, slopes[channel % slopes.len()]),
            Self::Sigmoid => sigmoid(x),
            Self::SiLU => x * sigmoid(x),
            Self::Hardswish => x * (x + 3.0).clamp(0.0, 6.0) * (1.0 / 6.0),
            Self::LeakyHardtanh { min, max, min_slope, max_slope } => {
                if x < *min {
                    (x - min) * min_slope + min
                } else if x > *max {
                    (x - max) * max_slope + max
                } else {
                    x
                }
            }
            Self::Softsign => x / (1.0 + x.abs()),
        }
    }

    /// Applies the activation to a run of frames of channel `channel`, choosing the formula once
    /// for the whole run.
    #[inline]
    pub fn apply_row(&self, row: &mut [f32], channel: usize) {
        match self {
            Self::Identity => {}
            Self::Tanh | Self::Fasttanh => row.iter_mut().for_each(|v| *v = fast_tanh(*v)),
            Self::Hardtanh => row.iter_mut().for_each(|v| *v = v.clamp(-1.0, 1.0)),
            Self::ReLU => row.iter_mut().for_each(|v| *v = v.max(0.0)),
            Self::LeakyReLU(slope) => row.iter_mut().for_each(|v| *v = leaky_relu(*v, *slope)),
            Self::PReLU(slopes) => {
                let slope = slopes[channel % slopes.len()];
                row.iter_mut().for_each(|v| *v = leaky_relu(*v, slope));
            }
            Self::Sigmoid => row.iter_mut().for_each(|v| *v = sigmoid(*v)),
            _ => row.iter_mut().for_each(|v| *v = self.one(*v, channel)),
        }
    }

    /// Applies the activation to the first `channels` channels of a block, `n` frames of each.
    #[inline]
    pub fn apply_block(&self, block: &mut [f32], channels: usize, n: usize) {
        if *self == Self::Identity {
            return;
        }
        for c in 0..channels {
            self.apply_row(&mut block[c * BLOCK..c * BLOCK + n], c);
        }
    }
}

#[inline]
fn leaky_relu(x: f32, slope: f32) -> f32 {
    if x > 0.0 {
        x
    } else {
        slope * x
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// NAM Core's sigmoid from [`fast_tanh`], which its LSTM uses when fast tanh is on.
#[inline]
pub fn fast_sigmoid(x: f32) -> f32 {
    0.5 * (fast_tanh(x * 0.5) + 1.0)
}

/// NAM Core's rational approximation of tanh.
#[inline]
pub fn fast_tanh(x: f32) -> f32 {
    let ax = x.abs();
    let x2 = x * x;
    (x * (2.455_507_5 + 2.455_507_5 * ax + (0.893_229_85 + 0.821_226_7 * ax) * x2))
        / (2.445_066_4 + (2.445_066_4 + x2) * (x + 0.814_642_7 * x * ax).abs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reads_names_and_objects() {
        assert_eq!(Activation::from_json(&json!("Tanh")).unwrap(), Activation::Tanh);
        assert_eq!(
            Activation::from_json(&json!({"type": "LeakyReLU", "negative_slope": 0.2})).unwrap(),
            Activation::LeakyReLU(0.2)
        );
        assert_eq!(Activation::from_json(&json!(null)).unwrap(), Activation::Identity);
        assert!(Activation::from_json(&json!("Mish")).is_err());
    }

    #[test]
    fn formulas() {
        assert_eq!(Activation::LeakyReLU(0.01).one(-2.0, 0), -0.02);
        assert_eq!(Activation::PReLU(vec![0.1, 0.5]).one(-1.0, 3), -0.5);
        assert_eq!(Activation::Hardswish.one(1.0, 0), 1.0 * 4.0 / 6.0);
        assert!((fast_tanh(0.5) - 0.5f32.tanh()).abs() < 1e-3);
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
    }
}
