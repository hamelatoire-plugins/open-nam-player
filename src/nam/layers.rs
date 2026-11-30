//! The building blocks of the networks: 1x1 and dilated convolutions and FiLM, one frame at a
//! time. Weights are read in NAM Core's order (ADR 0003). Nothing here allocates after it's built.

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

/// `y += W x` for a matrix stored input-major: `w[i * outputs + o]`. Laid out so the inner loop
/// runs over contiguous outputs, which the compiler vectorises.
#[inline]
fn accumulate(w: &[f32], outputs: usize, x: &[f32], y: &mut [f32]) {
    // The common widths get a version whose length the compiler knows, which it unrolls.
    match outputs {
        1 => return accumulate_n::<1>(w, x, y),
        2 => return accumulate_n::<2>(w, x, y),
        3 => return accumulate_n::<3>(w, x, y),
        4 => return accumulate_n::<4>(w, x, y),
        6 => return accumulate_n::<6>(w, x, y),
        8 => return accumulate_n::<8>(w, x, y),
        12 => return accumulate_n::<12>(w, x, y),
        16 => return accumulate_n::<16>(w, x, y),
        32 => return accumulate_n::<32>(w, x, y),
        _ => {}
    }
    for (i, &xi) in x.iter().enumerate() {
        let row = &w[i * outputs..(i + 1) * outputs];
        for (yo, &wo) in y.iter_mut().zip(row) {
            *yo += wo * xi;
        }
    }
}

#[inline]
fn accumulate_n<const N: usize>(w: &[f32], x: &[f32], y: &mut [f32]) {
    let (Ok(y), true) = (<&mut [f32; N]>::try_from(y), w.len() >= x.len() * N) else { return };
    let mut acc = *y;
    for (row, &xi) in w.as_chunks::<N>().0.iter().zip(x) {
        for o in 0..N {
            acc[o] += row[o] * xi;
        }
    }
    *y = acc;
}

/// Reads a grouped matrix's weights into input-major storage. NAM writes each group's
/// (out/groups × in/groups) block row by row, with `taps` values per entry, one for each kernel
/// tap (1 for a 1x1 convolution).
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
                    w[(k * inputs + inp) * outputs + o] = weights.next()?;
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

    /// `y = W x + b`.
    #[inline]
    pub fn process(&self, x: &[f32], y: &mut [f32]) {
        y.copy_from_slice(&self.bias);
        accumulate(&self.w, self.outputs, x, y);
    }

    /// `y += W x + b`.
    #[inline]
    pub fn add(&self, x: &[f32], y: &mut [f32]) {
        for (v, b) in y.iter_mut().zip(&self.bias) {
            *v += b;
        }
        accumulate(&self.w, self.outputs, x, y);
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
    /// Tap-major, then input-major: `w[(k * inputs + i) * outputs + o]`.
    w: Vec<f32>,
    bias: Vec<f32>,
    /// The last frames of input, a power of two of them so the index wraps with a mask.
    history: Vec<f32>,
    mask: usize,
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
        let frames = (dilation * (kernel - 1) + 1).next_power_of_two();
        Ok(Self { inputs, outputs, kernel, dilation, w, bias, history: vec![0.0; frames * inputs], mask: frames - 1, pos: 0 })
    }

    /// How many frames back it looks.
    pub fn receptive_field(&self) -> usize {
        self.dilation * (self.kernel - 1)
    }

    /// Takes one frame of input and writes one frame of output.
    #[inline]
    pub fn process(&mut self, x: &[f32], y: &mut [f32]) {
        let n = self.inputs;
        self.pos = (self.pos + 1) & self.mask;
        self.history[self.pos * n..(self.pos + 1) * n].copy_from_slice(x);
        y.copy_from_slice(&self.bias);
        let tap_size = n * self.outputs;
        for k in 0..self.kernel {
            let back = self.dilation * (self.kernel - 1 - k);
            let frame = self.pos.wrapping_sub(back) & self.mask;
            accumulate(&self.w[k * tap_size..(k + 1) * tap_size], self.outputs, &self.history[frame * n..(frame + 1) * n], y);
        }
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
        Ok(Self { dense: Dense::read(weights, condition, outputs, true, groups)?, shift, scratch: vec![0.0; outputs] })
    }

    /// Modulates `x` in place.
    #[inline]
    pub fn apply(&mut self, x: &mut [f32], condition: &[f32]) {
        self.dense.process(condition, &mut self.scratch);
        let n = x.len();
        for (i, v) in x.iter_mut().enumerate() {
            *v = *v * self.scratch[i] + if self.shift { self.scratch[n + i] } else { 0.0 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_reads_rows_of_the_matrix() {
        // W = [[1, 2], [3, 4]] (outputs × inputs), bias [10, 20].
        let data = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0];
        let mut w = Weights::new(&data);
        let d = Dense::read(&mut w, 2, 2, true, 1).unwrap();
        w.finish().unwrap();
        let mut y = [0.0; 2];
        d.process(&[1.0, 1.0], &mut y);
        assert_eq!(y, [13.0, 27.0]);
    }

    #[test]
    fn grouped_dense_is_block_diagonal() {
        let data = [2.0, 3.0];
        let d = Dense::read(&mut Weights::new(&data), 2, 2, false, 2).unwrap();
        let mut y = [0.0; 2];
        d.process(&[1.0, 1.0], &mut y);
        assert_eq!(y, [2.0, 3.0]);
    }

    #[test]
    fn conv_taps_look_back_by_the_dilation() {
        // One channel, kernel 3, dilation 2: y[t] = 1·x[t-4] + 10·x[t-2] + 100·x[t].
        let data = [1.0, 10.0, 100.0];
        let mut c = Conv1D::read(&mut Weights::new(&data), 1, 1, 3, 2, false, 1).unwrap();
        let mut out = Vec::new();
        for t in 0..7 {
            let mut y = [0.0];
            c.process(&[if t == 0 { 1.0 } else { 0.0 }], &mut y);
            out.push(y[0]);
        }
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
