//! The LSTM and Linear architectures, as NAM Core runs them.

use super::activations::{fast_sigmoid, fast_tanh};
use super::layers::Weights;
use serde_json::Value;

#[derive(Clone)]
struct Cell {
    inputs: usize,
    hidden: usize,
    /// (4·hidden) × (inputs + hidden), row-major: the input, forget, cell and output gates.
    w: Vec<f32>,
    b: Vec<f32>,
    /// The input followed by the hidden state.
    xh: Vec<f32>,
    c: Vec<f32>,
    ifgo: Vec<f32>,
}

impl Cell {
    fn read(weights: &mut Weights, inputs: usize, hidden: usize) -> Result<Self, String> {
        let cols = inputs + hidden;
        let w = (0..4 * hidden * cols).map(|_| weights.next()).collect::<Result<_, _>>()?;
        let b = (0..4 * hidden).map(|_| weights.next()).collect::<Result<_, _>>()?;
        let mut xh = vec![0.0; cols];
        for v in &mut xh[inputs..] {
            *v = weights.next()?;
        }
        let c = (0..hidden).map(|_| weights.next()).collect::<Result<_, _>>()?;
        Ok(Self { inputs, hidden, w, b, xh, c, ifgo: vec![0.0; 4 * hidden] })
    }

    #[inline]
    fn process(&mut self, x: &[f32]) {
        let (n, h) = (self.inputs, self.hidden);
        self.xh[..n].copy_from_slice(x);
        let cols = n + h;
        for (r, g) in self.ifgo.iter_mut().enumerate() {
            let row = &self.w[r * cols..(r + 1) * cols];
            *g = self.b[r] + row.iter().zip(&self.xh).map(|(w, x)| w * x).sum::<f32>();
        }
        for i in 0..h {
            let (ig, fg, gg, og) = (self.ifgo[i], self.ifgo[h + i], self.ifgo[2 * h + i], self.ifgo[3 * h + i]);
            self.c[i] = fast_sigmoid(fg) * self.c[i] + fast_sigmoid(ig) * fast_tanh(gg);
            self.xh[n + i] = fast_sigmoid(og) * fast_tanh(self.c[i]);
        }
    }

    fn hidden_state(&self) -> &[f32] {
        &self.xh[self.inputs..]
    }
}

#[derive(Clone)]
pub struct Lstm {
    cells: Vec<Cell>,
    head: Vec<f32>,
    bias: f32,
    prewarm: usize,
}

impl Lstm {
    pub fn new(config: &Value, weights: &[f32], sample_rate: f32) -> Result<Self, String> {
        let get = |k: &str| config.get(k).and_then(Value::as_u64).map(|n| n as usize).ok_or(format!("the LSTM has no {k}"));
        let (layers, input, hidden) = (get("num_layers")?, get("input_size")?, get("hidden_size")?);
        if input != 1 || config.get("out_channels").and_then(Value::as_u64).unwrap_or(1) != 1 {
            return Err("only LSTMs with one input and one output are supported".to_owned());
        }
        if layers == 0 || hidden == 0 {
            return Err("the LSTM has no layers".to_owned());
        }
        let mut w = Weights::new(weights);
        let cells = (0..layers).map(|i| Cell::read(&mut w, if i == 0 { input } else { hidden }, hidden)).collect::<Result<_, _>>()?;
        let head = (0..hidden).map(|_| w.next()).collect::<Result<_, _>>()?;
        let bias = w.next()?;
        w.finish()?;
        Ok(Self { cells, head, bias, prewarm: ((0.5 * sample_rate) as usize).max(1) })
    }

    pub fn prewarm_samples(&self) -> usize {
        self.prewarm
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        self.cells[0].process(&[x]);
        for i in 1..self.cells.len() {
            let (before, after) = self.cells.split_at_mut(i);
            after[0].process(before[i - 1].hidden_state());
        }
        let last = self.cells[self.cells.len() - 1].hidden_state();
        self.bias + last.iter().zip(&self.head).map(|(h, w)| h * w).sum::<f32>()
    }

    pub fn copy_state(&mut self, from: &Self) {
        for (a, b) in self.cells.iter_mut().zip(&from.cells) {
            a.xh.copy_from_slice(&b.xh);
            a.c.copy_from_slice(&b.c);
        }
    }
}

/// A plain FIR filter: `y[t] = bias + Σ h[i] x[t - i]`.
#[derive(Clone)]
pub struct Linear {
    h: Vec<f32>,
    bias: f32,
    history: Vec<f32>,
    mask: usize,
    pos: usize,
}

impl Linear {
    pub fn new(config: &Value, weights: &[f32]) -> Result<Self, String> {
        let n = config.get("receptive_field").and_then(Value::as_u64).ok_or("the Linear model has no receptive_field")? as usize;
        let bias = config.get("bias").and_then(Value::as_bool).unwrap_or(false);
        if n == 0 || weights.len() != n + bias as usize {
            return Err(format!("the Linear model has {} weights for a receptive field of {n}", weights.len()));
        }
        let size = n.next_power_of_two();
        Ok(Self {
            h: weights[..n].to_vec(),
            bias: if bias { weights[n] } else { 0.0 },
            history: vec![0.0; size],
            mask: size - 1,
            pos: 0,
        })
    }

    pub fn prewarm_samples(&self) -> usize {
        self.h.len()
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        self.pos = (self.pos + 1) & self.mask;
        self.history[self.pos] = x;
        let mut y = self.bias;
        for (i, h) in self.h.iter().enumerate() {
            y += h * self.history[self.pos.wrapping_sub(i) & self.mask];
        }
        y
    }

    pub fn copy_state(&mut self, from: &Self) {
        self.history.copy_from_slice(&from.history);
        self.pos = from.pos;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn linear_is_an_fir_filter() {
        let mut l = Linear::new(&json!({"receptive_field": 3, "bias": true}), &[1.0, 0.5, 0.25, 0.1]).unwrap();
        let out: Vec<f32> = [1.0, 0.0, 0.0, 0.0].iter().map(|&x| l.process(x)).collect();
        for (y, e) in out.iter().zip([1.1, 0.6, 0.35, 0.1]) {
            assert!((y - e).abs() < 1e-6, "{out:?}");
        }
    }

    #[test]
    fn lstm_with_zero_weights_outputs_its_bias() {
        let hidden = 2;
        // One cell: w 4h×(1+h), b 4h, h0 h, c0 h; then head h and bias.
        let n = 4 * hidden * (1 + hidden) + 4 * hidden + 2 * hidden + hidden + 1;
        let mut weights = vec![0.0; n];
        weights[n - 1] = 0.3;
        let mut l = Lstm::new(&json!({"num_layers": 1, "input_size": 1, "hidden_size": hidden}), &weights, 48_000.0).unwrap();
        assert_eq!(l.process(0.7), 0.3);
        assert!(Lstm::new(&json!({"num_layers": 1, "input_size": 1, "hidden_size": hidden}), &weights[1..], 48_000.0).is_err());
    }
}
