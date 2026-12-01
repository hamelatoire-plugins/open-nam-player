//! The building blocks of the networks: 1x1 and dilated convolutions and FiLM, a block of
//! frames at a time. Weights are read in NAM Core's order (ADR 0003). Nothing here allocates after it's built.

/// Reads a model's flat weight list in order, and says so when it runs out.
pub struct Weights<'a> {
    data: &'a [f32],
    pos: usize,
}

impl<'a> Weights<'a> {
    pub fn new(data: &'a [f32]) -> Self {
        Self { data, pos: 0 }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<f32, String> {
        let v = *self.data.get(self.pos).ok_or_else(|| {
            format!("the file has {} weights, fewer than its layers need", self.data.len())
        })?;
        self.pos += 1;
        Ok(v)
    }

    /// Fails unless every weight was used, which catches a layout this player reads wrongly.
    pub fn finish(&self) -> Result<(), String> {
        if self.pos == self.data.len() {
            Ok(())
        } else {
            Err(format!("the file has {} weights but its layers use {}", self.data.len(), self.pos))
        }
    }
}

/// How many frames the networks process at once. Every buffer holds this many frames of each
/// channel, one channel after another: frame `t` of channel `c` is at `c * BLOCK + t`.
pub const BLOCK: usize = 64;

/// The frames the inner loops handle together, kept in registers. A block's frames are rounded
/// up to a whole number of these: the frames past the end are computed and ignored, which is
/// cheaper than a separate loop for the remainder. Each frame's arithmetic is independent of
/// the others', so this doesn't change the ones that count.
pub const LANES: usize = 32;

/// The frames to compute for `n` frames of a block: `n` rounded up to whole [`LANES`].
#[inline]
pub fn padded(n: usize) -> usize {
    n.div_ceil(LANES) * LANES
}

/// `acc[t] += w * x[t]`, which the compiler turns into vector multiplies and adds.
#[inline(always)]
fn mac(acc: &mut [f32; LANES], w: f32, x: &[f32]) {
    let x: &[f32; LANES] = x[..LANES].try_into().unwrap();
    for t in 0..LANES {
        acc[t] += w * x[t];
    }
}

/// Reads a grouped matrix's weights into output-major storage, `w[(o * taps + k) * inputs + i]`,
/// so each output's weights are contiguous in the order they're applied. NAM writes each
/// group's (out/groups × in/groups) block row by row, with `taps` values per entry, one for each
/// kernel tap (1 for a 1x1 convolution).
fn read_grouped(
    weights: &mut Weights,
    inputs: usize,
    outputs: usize,
    groups: usize,
    taps: usize,
) -> Result<Vec<f32>, String> {
    if groups == 0 || !inputs.is_multiple_of(groups) || !outputs.is_multiple_of(groups) {
        return Err(format!("{inputs} inputs and {outputs} outputs can't be split into {groups} groups"));
    }
    let (in_per, out_per) = (inputs / groups, outputs / groups);
    let mut w = vec![0.0; taps * inputs * outputs];
    for g in 0..groups {
        for i in 0..out_per {
            for j in 0..in_per {
                for k in 0..taps {
                    let (o, inp) = (g * out_per + i, g * in_per + j);
                    w[(o * taps + k) * inputs + inp] = weights.next()?;
                }
            }
        }
    }
    Ok(w)
}

/// A 1x1 convolution: a matrix and an optional bias.
#[derive(Clone)]
pub struct Dense {
    pub inputs: usize,
    pub outputs: usize,
    w: Vec<f32>,
    bias: Vec<f32>,
}

impl Dense {
    pub fn read(weights: &mut Weights, inputs: usize, outputs: usize, bias: bool, groups: usize) -> Result<Self, String> {
        let w = read_grouped(weights, inputs, outputs, groups, 1)?;
        let bias = if bias { (0..outputs).map(|_| weights.next()).collect::<Result<_, _>>()? } else { vec![0.0; outputs] };
        Ok(Self { inputs, outputs, w, bias })
    }

    /// `y = W x + b` for the first `n` frames of a block (`n` a multiple of [`LANES`]).
    #[inline]
    pub fn process(&self, x: &[f32], y: &mut [f32], n: usize) {
        let ni = self.inputs;
        for o in 0..self.outputs {
            let w = &self.w[o * ni..(o + 1) * ni];
            for t in (0..n).step_by(LANES) {
                let mut acc = [self.bias[o]; LANES];
                for (i, &wi) in w.iter().enumerate() {
                    mac(&mut acc, wi, &x[i * BLOCK + t..]);
                }
                y[o * BLOCK + t..o * BLOCK + t + LANES].copy_from_slice(&acc);
            }
        }
    }
}

/// A causal dilated convolution with its own history of inputs. Tap `k` of `K` reads the input
/// from `dilation * (K - 1 - k)` frames ago, as in NAM Core.
#[derive(Clone)]
pub struct Conv1D {
    pub inputs: usize,
    pub outputs: usize,
    kernel: usize,
    dilation: usize,
    /// Output-major, then tap, then input: `w[(o * kernel + k) * inputs + i]`.
    w: Vec<f32>,
    bias: Vec<f32>,
    /// Each input channel's past frames, `capacity` of them, one channel after another. The
    /// block being processed is written at `pos`, after at least `receptive_field` frames of
    /// history, so every tap reads a contiguous run. When the next block wouldn't fit, the
    /// history is moved back to the start, which happens once every many blocks.
    history: Vec<f32>,
    capacity: usize,
    pos: usize,
}

impl Conv1D {
    pub fn read(
        weights: &mut Weights,
        inputs: usize,
        outputs: usize,
        kernel: usize,
        dilation: usize,
        bias: bool,
        groups: usize,
    ) -> Result<Self, String> {
        if kernel == 0 || dilation == 0 {
            return Err("a convolution has a kernel or dilation of 0".to_owned());
        }
        let w = read_grouped(weights, inputs, outputs, groups, kernel)?;
        let bias = if bias { (0..outputs).map(|_| weights.next()).collect::<Result<_, _>>()? } else { vec![0.0; outputs] };
        let field = dilation * (kernel - 1);
        let capacity = field + BLOCK + field.max(16 * BLOCK);
        Ok(Self { inputs, outputs, kernel, dilation, w, bias, history: vec![0.0; capacity * inputs], capacity, pos: field })
    }

    /// How many frames back it looks.
    pub fn receptive_field(&self) -> usize {
        self.dilation * (self.kernel - 1)
    }

    /// Takes `n` frames of input (`n` up to [`BLOCK`], a multiple of [`LANES`]) and writes `n`
    /// frames of output. `advance` is how many of them are real: the history moves on by that
    /// many, so the padding is overwritten by the next block.
    #[inline]
    pub fn process(&mut self, x: &[f32], y: &mut [f32], n: usize, advance: usize) {
        let (ni, cap, field) = (self.inputs, self.capacity, self.receptive_field());
        if self.pos + BLOCK > cap {
            for i in 0..ni {
                let base = i * cap;
                self.history.copy_within(base + self.pos - field..base + self.pos, base);
            }
            self.pos = field;
        }
        let pos = self.pos;
        for i in 0..ni {
            self.history[i * cap + pos..i * cap + pos + n].copy_from_slice(&x[i * BLOCK..i * BLOCK + n]);
        }
        let (kernel, dilation) = (self.kernel, self.dilation);
        for o in 0..self.outputs {
            let w = &self.w[o * kernel * ni..(o + 1) * kernel * ni];
            for t in (0..n).step_by(LANES) {
                let mut acc = [self.bias[o]; LANES];
                for k in 0..kernel {
                    let start = pos + t - dilation * (kernel - 1 - k);
                    for i in 0..ni {
                        mac(&mut acc, w[k * ni + i], &self.history[i * cap + start..]);
                    }
                }
                y[o * BLOCK + t..o * BLOCK + t + LANES].copy_from_slice(&acc);
            }
        }
        self.pos += advance;
    }

    /// Copies another copy's history, to go back to a saved state without allocating.
    pub fn copy_state(&mut self, from: &Self) {
        self.history.copy_from_slice(&from.history);
        self.pos = from.pos;
    }
}

/// Feature-wise linear modulation: the condition sets a scale, and optionally a shift, for each
/// channel of a signal.
#[derive(Clone)]
pub struct Film {
    dense: Dense,
    shift: bool,
    scratch: Vec<f32>,
}

impl Film {
    pub fn read(weights: &mut Weights, condition: usize, channels: usize, shift: bool, groups: usize) -> Result<Self, String> {
        let outputs = if shift { 2 * channels } else { channels };
        Ok(Self { dense: Dense::read(weights, condition, outputs, true, groups)?, shift, scratch: vec![0.0; outputs * BLOCK] })
    }

    /// Modulates the first `channels` channels of `x` in place, for `n` frames.
    #[inline]
    pub fn apply(&mut self, x: &mut [f32], channels: usize, condition: &[f32], n: usize) {
        self.dense.process(condition, &mut self.scratch, n);
        for c in 0..channels {
            let row = &mut x[c * BLOCK..c * BLOCK + n];
            let scale = &self.scratch[c * BLOCK..c * BLOCK + n];
            if self.shift {
                let shift = &self.scratch[(channels + c) * BLOCK..(channels + c) * BLOCK + n];
                for ((v, s), h) in row.iter_mut().zip(scale).zip(shift) {
                    *v = *v * s + h;
                }
            } else {
                for (v, s) in row.iter_mut().zip(scale) {
                    *v = *v * s + 0.0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One frame through a 1x1 convolution.
    fn run_dense(d: &Dense, x: &[f32]) -> Vec<f32> {
        let mut input = vec![0.0; d.inputs * BLOCK];
        for (i, v) in x.iter().enumerate() {
            input[i * BLOCK] = *v;
        }
        let mut y = vec![0.0; d.outputs * BLOCK];
        d.process(&input, &mut y, LANES);
        (0..d.outputs).map(|o| y[o * BLOCK]).collect()
    }

    #[test]
    fn dense_reads_rows_of_the_matrix() {
        // W = [[1, 2], [3, 4]] (outputs × inputs), bias [10, 20].
        let data = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0];
        let mut w = Weights::new(&data);
        let d = Dense::read(&mut w, 2, 2, true, 1).unwrap();
        w.finish().unwrap();
        let y = run_dense(&d, &[1.0, 1.0]);
        assert_eq!(y, [13.0, 27.0]);
    }

    #[test]
    fn grouped_dense_is_block_diagonal() {
        let data = [2.0, 3.0];
        let d = Dense::read(&mut Weights::new(&data), 2, 2, false, 2).unwrap();
        let y = run_dense(&d, &[1.0, 1.0]);
        assert_eq!(y, [2.0, 3.0]);
    }

    #[test]
    fn conv_taps_look_back_by_the_dilation() {
        // One channel, kernel 3, dilation 2: y[t] = 1·x[t-4] + 10·x[t-2] + 100·x[t].
        let data = [1.0, 10.0, 100.0];
        let mut c = Conv1D::read(&mut Weights::new(&data), 1, 1, 3, 2, false, 1).unwrap();
        let mut out = Vec::new();
        // One frame at a time, then a block whose taps reach back into the earlier blocks.
        for t in 0..3 {
            let mut x = [0.0; BLOCK];
            x[0] = if t == 0 { 1.0 } else { 0.0 };
            let mut y = [0.0; BLOCK];
            c.process(&x, &mut y, LANES, 1);
            out.push(y[0]);
        }
        let mut y = [0.0; BLOCK];
        c.process(&[0.0; BLOCK], &mut y, LANES, 4);
        out.extend_from_slice(&y[..4]);
        assert_eq!(out, [100.0, 0.0, 10.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(c.receptive_field(), 4);
    }

    #[test]
    fn running_out_of_weights_is_an_error() {
        assert!(Dense::read(&mut Weights::new(&[1.0]), 2, 1, false, 1).is_err());
        let data = [1.0, 2.0];
        let mut w = Weights::new(&data);
        Dense::read(&mut w, 1, 1, false, 1).unwrap();
        assert!(w.finish().is_err());
    }
}
