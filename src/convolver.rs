//! Zero-latency partitioned convolution (ADR 0008).
//!
//! The impulse response is split at `block` samples. The head, `h[..block]`, is convolved
//! directly, one sample at a time. The tail, `h[block..]`, is cut into partitions of `block`
//! samples and convolved by uniform partitioned overlap-save: every `block` input samples, one
//! FFT of the last two blocks of input goes into a frequency-domain delay line, each partition's
//! spectrum multiplies the input spectrum from that many blocks ago, and one inverse FFT gives the
//! tail's output for the *next* block. The tail starts `block` samples into the response, so
//! that one block of delay is exactly what it needs, and the sum has no latency.
//!
//! [`Kernel`] holds what depends only on the impulse response and is shared between channels.
//! [`Convolver`] holds one channel's running state. Both allocate everything in `new`, so
//! [`Convolver::process`] never allocates.

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::sync::Arc;

/// The prepared impulse response: the direct head and the tail's partition spectra.
pub struct Kernel {
    block: usize,
    bins: usize,
    partitions: usize,
    /// The head, reversed, so the direct convolution reads the history forwards.
    head_reversed: Box<[f32]>,
    /// Each tail partition's spectrum, `bins` values per partition, scaled by `1 / (2 * block)`
    /// so the unnormalised inverse FFT comes back at unit gain.
    spectra: Box<[Complex32]>,
    len: usize,
    fft: Arc<dyn RealToComplex<f32>>,
    ifft: Arc<dyn ComplexToReal<f32>>,
}

impl Kernel {
    /// Prepares `ir` for convolution in blocks of `block` samples (a power of two). Allocates and
    /// runs FFTs, so call it off the audio thread.
    pub fn new(ir: &[f32], block: usize) -> Self {
        assert!(block.is_power_of_two() && block >= 2);
        let size = 2 * block;
        let bins = block + 1;
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(size);
        let ifft = planner.plan_fft_inverse(size);

        let mut head_reversed = vec![0.0; block].into_boxed_slice();
        for (j, &h) in ir.iter().take(block).enumerate() {
            head_reversed[block - 1 - j] = h;
        }

        let tail = ir.get(block..).unwrap_or(&[]);
        let partitions = tail.len().div_ceil(block);
        let mut spectra = vec![Complex32::default(); partitions * bins].into_boxed_slice();
        let mut time = vec![0.0; size];
        let mut scratch = fft.make_scratch_vec();
        let scale = 1.0 / size as f32;
        for (p, chunk) in tail.chunks(block).enumerate() {
            time.fill(0.0);
            for (t, &h) in time.iter_mut().zip(chunk) {
                *t = h * scale;
            }
            let out = &mut spectra[p * bins..(p + 1) * bins];
            let _ = fft.process_with_scratch(&mut time, out, &mut scratch);
        }

        Self { block, bins, partitions, head_reversed, spectra, len: ir.len(), fft, ifft }
    }

    /// The impulse response's length in samples.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn block(&self) -> usize {
        self.block
    }
}

/// One channel's convolution state for a [`Kernel`].
pub struct Convolver {
    block: usize,
    /// The last `block` inputs, written twice (at `pos` and `pos + block`) so the direct
    /// convolution reads one contiguous slice.
    history: Box<[f32]>,
    pos: usize,
    /// The previous block of input and the one being filled, the overlap-save window.
    window: Box<[f32]>,
    fill: usize,
    /// The input spectra of the last `partitions` blocks, a ring that `slot` points into.
    delay_line: Box<[Complex32]>,
    slot: usize,
    /// The tail's output for the block being filled.
    tail_out: Box<[f32]>,
    time: Box<[f32]>,
    sum: Box<[Complex32]>,
    fft_scratch: Box<[Complex32]>,
    ifft_scratch: Box<[Complex32]>,
}

impl Convolver {
    pub fn new(kernel: &Kernel) -> Self {
        let block = kernel.block;
        let zeros = |n: usize| vec![0.0f32; n].into_boxed_slice();
        let complex = |n: usize| vec![Complex32::default(); n].into_boxed_slice();
        Self {
            block,
            history: zeros(2 * block),
            pos: 0,
            window: zeros(2 * block),
            fill: 0,
            delay_line: complex(kernel.partitions.max(1) * kernel.bins),
            slot: 0,
            tail_out: zeros(block),
            time: zeros(2 * block),
            sum: complex(kernel.bins),
            fft_scratch: complex(kernel.fft.get_scratch_len()),
            ifft_scratch: complex(kernel.ifft.get_scratch_len()),
        }
    }

    /// Clears the state, as if the input had always been silent.
    pub fn reset(&mut self) {
        self.history.fill(0.0);
        self.window.fill(0.0);
        self.delay_line.fill(Complex32::default());
        self.tail_out.fill(0.0);
        self.pos = 0;
        self.fill = 0;
        self.slot = 0;
    }

    /// Convolves one sample. `kernel` must be the one this convolver was made for.
    #[inline]
    pub fn process(&mut self, kernel: &Kernel, x: f32) -> f32 {
        let block = self.block;
        debug_assert_eq!(block, kernel.block);

        // The head, directly: x[n - j] for j in 0..block sits at history[pos + block - j].
        self.pos = (self.pos + 1) % block;
        self.history[self.pos] = x;
        self.history[self.pos + block] = x;
        let recent = &self.history[self.pos + 1..self.pos + 1 + block];
        let mut y = recent.iter().zip(kernel.head_reversed.iter()).map(|(a, b)| a * b).sum::<f32>();

        if kernel.partitions == 0 {
            return y;
        }
        y += self.tail_out[self.fill];
        self.window[block + self.fill] = x;
        self.fill += 1;
        if self.fill == block {
            self.fill = 0;
            self.tail_block(kernel);
        }
        y
    }

    /// Runs the tail for the block that just filled, writing the output for the next one.
    fn tail_block(&mut self, kernel: &Kernel) {
        let (block, bins, partitions) = (self.block, kernel.bins, kernel.partitions);
        self.time.copy_from_slice(&self.window);
        let spectrum = &mut self.delay_line[self.slot * bins..(self.slot + 1) * bins];
        let _ = kernel.fft.process_with_scratch(&mut self.time, spectrum, &mut self.fft_scratch);

        self.sum.fill(Complex32::default());
        for p in 0..partitions {
            let slot = (self.slot + partitions - p) % partitions;
            let x = &self.delay_line[slot * bins..(slot + 1) * bins];
            let h = &kernel.spectra[p * bins..(p + 1) * bins];
            for ((s, x), h) in self.sum.iter_mut().zip(x).zip(h) {
                *s += x * h;
            }
        }
        // A real signal's spectrum has real values at DC and Nyquist, which realfft checks.
        self.sum[0].im = 0.0;
        self.sum[bins - 1].im = 0.0;
        let _ = kernel.ifft.process_with_scratch(&mut self.sum, &mut self.time, &mut self.ifft_scratch);
        self.tail_out.copy_from_slice(&self.time[block..]);

        self.window.copy_within(block.., 0);
        self.slot = (self.slot + 1) % partitions;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A repeatable noise source, so failures can be reproduced.
    pub fn noise(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as f32 / u32::MAX as f32 * 2.0 - 1.0
            })
            .collect()
    }

    fn direct(x: &[f32], h: &[f32]) -> Vec<f32> {
        (0..x.len())
            .map(|n| (0..h.len().min(n + 1)).map(|j| h[j] as f64 * x[n - j] as f64).sum::<f64>() as f32)
            .collect()
    }

    fn convolve(x: &[f32], h: &[f32], block: usize) -> Vec<f32> {
        let kernel = Kernel::new(h, block);
        let mut conv = Convolver::new(&kernel);
        x.iter().map(|&s| conv.process(&kernel, s)).collect()
    }

    #[test]
    fn matches_direct_convolution() {
        // Shorter than a block, exactly one block, a few partitions and a ragged last one.
        for (ir_len, block) in [(5, 64), (64, 64), (65, 64), (1000, 64), (3001, 128), (777, 32)] {
            let h: Vec<f32> = noise(ir_len, ir_len as u32).iter().enumerate()
                .map(|(i, v)| v * (-(i as f32) / ir_len as f32 * 4.0).exp())
                .collect();
            let x = noise(5000, 7);
            let expected = direct(&x, &h);
            let got = convolve(&x, &h, block);
            let worst = expected.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let peak = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(worst < 1e-4 * peak.max(1.0), "IR {ir_len}, block {block}: error {worst}");
        }
    }

    #[test]
    fn unit_impulse_passes_the_input_through() {
        let x = noise(2000, 3);
        for block in [32, 128, 512] {
            let got = convolve(&x, &[1.0], block);
            assert_eq!(got, x, "block {block}");
        }
        // An impulse with a long, silent tail still passes the input through, without latency.
        let mut h = vec![0.0; 4000];
        h[0] = 1.0;
        let got = convolve(&x, &h, 128);
        let worst = x.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-5, "error {worst}");
    }

    #[test]
    fn a_delayed_impulse_delays_the_input() {
        let x = noise(3000, 11);
        let mut h = vec![0.0; 1500];
        h[700] = 0.5;
        let got = convolve(&x, &h, 64);
        for n in 0..x.len() {
            let expected = if n >= 700 { 0.5 * x[n - 700] } else { 0.0 };
            assert!((got[n] - expected).abs() < 1e-5, "sample {n}: {} against {expected}", got[n]);
        }
    }

    #[test]
    fn reset_clears_the_tail() {
        let h = noise(900, 5);
        let kernel = Kernel::new(&h, 64);
        let mut conv = Convolver::new(&kernel);
        for s in noise(1000, 9) {
            conv.process(&kernel, s);
        }
        conv.reset();
        let out: Vec<f32> = (0..2000).map(|_| conv.process(&kernel, 0.0)).collect();
        assert!(out.iter().all(|&v| v == 0.0));
    }
}
