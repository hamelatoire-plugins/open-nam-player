//! Streaming windowed-sinc resampling, so a model trained at 48 kHz plays at the rate it was
//! trained at whatever the session's rate (ADR 0004). Exact integer timing, so the two
//! directions stay locked together forever, and nothing allocates after it's built.

use std::f64::consts::PI;

/// Zero crossings of the sinc on each side, at the lower of the two rates.
const ZERO_CROSSINGS: f64 = 16.0;
/// Passband edge as a fraction of the lower Nyquist frequency.
const PASSBAND: f64 = 0.92;
/// Kernel table points per input sample.
const RESOLUTION: usize = 256;

/// One direction of conversion, `from` Hz to `to` Hz.
#[derive(Clone)]
pub struct Resampler {
    from: i64,
    to: i64,
    /// The kernel's half-width, in input samples.
    half: f64,
    table: Vec<f32>,
    /// The kernel for each position an output can fall at between two inputs, `taps` values
    /// each, when there aren't too many positions (two rates with a large common divisor, as
    /// all the usual ones have). Empty otherwise, and the kernel is interpolated from `table`.
    phases: Vec<f32>,
    taps: usize,
    /// The greatest common divisor of the rates: `next` is always a multiple of it.
    step: i64,
    /// The input history, written twice, `size` apart, so any run of it is contiguous.
    history: Vec<f32>,
    mask: usize,
    pos: usize,
    /// Where the next output falls, relative to the newest input, in 1/`to` input samples.
    next: i64,
}

impl Resampler {
    pub fn new(from: u32, to: u32) -> Self {
        let cutoff = PASSBAND * (to as f64 / from as f64).min(1.0);
        let half = ZERO_CROSSINGS / cutoff;
        let points = (half * RESOLUTION as f64).ceil() as usize + 2;
        let table = (0..points)
            .map(|i| {
                let d = i as f64 / RESOLUTION as f64;
                let w = d / half;
                if w >= 1.0 {
                    return 0.0;
                }
                // Blackman window.
                let window = 0.42 + 0.5 * (PI * w).cos() + 0.08 * (2.0 * PI * w).cos();
                let arg = PI * cutoff * d;
                let sinc = if arg.abs() < 1e-12 { 1.0 } else { arg.sin() / arg };
                (cutoff * sinc * window) as f32
            })
            .collect();
        let size = ((2.0 * half).ceil() as usize + 4).next_power_of_two();
        let step = gcd(from as i64, to as i64);
        let mut r = Self {
            from: from as i64,
            to: to as i64,
            half,
            table,
            phases: Vec::new(),
            taps: 0,
            step,
            history: vec![0.0; 2 * size],
            mask: size - 1,
            pos: 0,
            next: to as i64,
        };
        // Tap j of a phase weighs the input j samples after the one at or before the output.
        let (first, last) = (r.first_tap(), half.ceil() as i64);
        let taps = (last - first + 1) as usize;
        let count = (to as i64 / step) as usize;
        if count * taps <= 1 << 20 {
            r.phases = (0..count)
                .flat_map(|p| {
                    let f = (p as i64 * step) as f64 / to as f64;
                    let r = &r;
                    (first..=last).map(move |j| r.kernel(f - j as f64))
                })
                .collect();
            r.taps = taps;
        }
        r
    }

    fn first_tap(&self) -> i64 {
        -(self.half.floor() as i64)
    }

    /// How long after an input sample arrives the outputs around it are all out, in input samples.
    pub fn delay(&self) -> f64 {
        self.half
    }

    pub fn reset(&mut self) {
        self.history.fill(0.0);
        self.pos = 0;
        // The first input arrives at time 0, so the first output falls exactly on it.
        self.next = self.to;
    }

    #[inline]
    fn kernel(&self, d: f64) -> f32 {
        if d.abs() >= self.half {
            return 0.0;
        }
        let x = d.abs() * RESOLUTION as f64;
        let i = x as usize;
        if i + 1 >= self.table.len() {
            return 0.0;
        }
        let frac = (x - i as f64) as f32;
        self.table[i] + (self.table[i + 1] - self.table[i]) * frac
    }

    /// Takes one input sample and calls `emit` with each output sample that's now complete.
    #[inline]
    pub fn push(&mut self, x: f32, mut emit: impl FnMut(f32)) {
        self.pos = (self.pos + 1) & self.mask;
        let size = self.mask + 1;
        self.history[self.pos] = x;
        self.history[self.pos + size] = x;
        self.next -= self.to;
        let ready = -((self.half * self.to as f64).ceil() as i64);
        if self.taps > 0 {
            let first = self.first_tap();
            while self.next <= ready {
                // The output falls `phase` steps after input `whole` (counting back from 0, the
                // newest), and every tap is at or before the newest input.
                let (whole, phase) = (self.next.div_euclid(self.to), self.next.rem_euclid(self.to) / self.step);
                let start = (self.pos as i64 + whole + first) as usize & self.mask;
                let kernel = &self.phases[phase as usize * self.taps..(phase as usize + 1) * self.taps];
                emit(dot(&self.history[start..start + self.taps], kernel));
                self.next += self.from;
            }
            return;
        }
        while self.next <= ready {
            let t = self.next as f64 / self.to as f64;
            let first = (t - self.half).ceil() as i64;
            let last = (t + self.half).floor().min(0.0) as i64;
            let mut sum = 0.0;
            for r in first..=last {
                let v = self.history[(self.pos as i64 + r) as usize & self.mask];
                sum += v * self.kernel(t - r as f64);
            }
            emit(sum);
            self.next += self.from;
        }
    }
}

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// A dot product in eight running sums, which the compiler vectorises.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0f32; 8];
    let (a8, a_rest) = a.as_chunks::<8>();
    let (b8, b_rest) = b.as_chunks::<8>();
    for (x, y) in a8.iter().zip(b8) {
        for k in 0..8 {
            sums[k] += x[k] * y[k];
        }
    }
    let mut sum = sums.iter().sum::<f32>();
    for (x, y) in a_rest.iter().zip(b_rest) {
        sum += x * y;
    }
    sum
}

/// A queue of samples, sized when it's built.
#[derive(Clone)]
pub struct Fifo {
    data: Vec<f32>,
    read: usize,
    len: usize,
}

impl Fifo {
    pub fn new(capacity: usize) -> Self {
        Self { data: vec![0.0; capacity.max(1)], read: 0, len: 0 }
    }

    pub fn clear(&mut self) {
        self.read = 0;
        self.len = 0;
    }

    #[inline]
    pub fn push(&mut self, v: f32) {
        let n = self.data.len();
        if self.len < n {
            self.data[(self.read + self.len) % n] = v;
            self.len += 1;
        }
    }

    #[inline]
    pub fn pop(&mut self) -> f32 {
        if self.len == 0 {
            return 0.0;
        }
        let v = self.data[self.read];
        self.read = (self.read + 1) % self.data.len();
        self.len -= 1;
        v
    }
}

/// Runs a process at another rate: the session's rate in, `inner` Hz through `process`, the
/// session's rate out, delayed by exactly [`latency`](Self::latency) samples.
#[derive(Clone)]
pub struct RateBridge {
    up: Resampler,
    down: Resampler,
    queue: Fifo,
    latency: usize,
    /// The samples at the inner rate for one chunk of session samples.
    inner: Vec<f32>,
    /// Session samples per chunk: as many as give at most [`MAX_CHUNK`] inner samples, so a
    /// process that works in blocks of that size gets full ones.
    chunk: usize,
}

/// The most samples at either rate [`RateBridge::process_block`] handles in one go: a block of
/// the networks.
pub const MAX_CHUNK: usize = crate::nam::layers::BLOCK;

impl RateBridge {
    pub fn new(outer: u32, inner: u32) -> Self {
        let up = Resampler::new(outer, inner);
        let down = Resampler::new(inner, outer);
        // The up side's delay in session samples, the down side's in inner samples converted,
        // and the longest wait for the next inner sample, by which each output can be late.
        let wait = (outer as f64 / inner as f64).ceil() as usize + 2;
        let latency = (up.delay().ceil() + (down.delay() * outer as f64 / inner as f64).ceil()) as usize + wait;
        // A chunk's outputs all arrive before any of them leave.
        let queue = Fifo::new(latency + 2 * wait + 8 + MAX_CHUNK);
        let chunk = (((MAX_CHUNK - 2) as f64 * outer as f64 / inner as f64) as usize).clamp(1, MAX_CHUNK);
        let inner_len = (chunk as f64 * inner as f64 / outer as f64).ceil() as usize + 4;
        let mut bridge = Self { up, down, queue, latency, inner: vec![0.0; inner_len], chunk };
        bridge.reset();
        bridge
    }

    pub fn latency(&self) -> usize {
        self.latency
    }

    pub fn reset(&mut self) {
        self.up.reset();
        self.down.reset();
        self.queue.clear();
        for _ in 0..self.latency {
            self.queue.push(0.0);
        }
    }

    /// Runs `input` through `process` at the inner rate, a chunk at a time, into `output`.
    /// `process` replaces each sample of its slice with its output. The same samples come out as
    /// from [`process`](Self::process) one at a time.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32], mut process: impl FnMut(&mut [f32])) {
        let chunk = self.chunk;
        for (input, output) in input.chunks(chunk).zip(output.chunks_mut(chunk)) {
            let Self { up, down, queue, inner, .. } = self;
            let mut count = 0;
            for &x in input {
                up.push(x, |v| {
                    if count < inner.len() {
                        inner[count] = v;
                        count += 1;
                    }
                });
            }
            process(&mut inner[..count]);
            for &y in &inner[..count] {
                down.push(y, |out| queue.push(out));
            }
            for y in output.iter_mut() {
                *y = queue.pop();
            }
        }
    }

    #[inline]
    pub fn process(&mut self, x: f32, mut inner: impl FnMut(f32) -> f32) -> f32 {
        let Self { up, down, queue, .. } = self;
        up.push(x, |v| {
            let y = inner(v);
            down.push(y, |out| queue.push(out));
        });
        queue.pop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(f: f32, sr: f32, n: usize) -> Vec<f32> {
        (0..n).map(|i| (2.0 * std::f32::consts::PI * f * i as f32 / sr).sin() * 0.5).collect()
    }

    #[test]
    fn converts_the_number_of_samples() {
        let mut r = Resampler::new(44_100, 48_000);
        let mut count = 0;
        for _ in 0..44_100 {
            r.push(0.0, |_| count += 1);
        }
        // All but the last kernel half-width's worth are out.
        let expected = 48_000 - (r.delay() * 48_000.0 / 44_100.0) as i64;
        assert!((count as i64 - expected).abs() <= 2, "{count}");
    }

    #[test]
    fn round_trip_returns_the_signal_delayed_by_the_latency() {
        // The last pair has too many phases to precompute, so it interpolates the kernel.
        for (outer, inner) in [(44_100u32, 48_000u32), (96_000, 48_000), (48_000, 44_100), (192_000, 44_100), (22_050, 48_000), (44_100, 47_999)] {
            let x = sine(1000.0, outer as f32, outer as usize / 2);
            let mut bridge = RateBridge::new(outer, inner);
            let y: Vec<f32> = x.iter().map(|&v| bridge.process(v, |s| s)).collect();
            let l = bridge.latency();
            let worst = (l + 2000..x.len()).map(|i| (y[i] - x[i - l]).abs()).fold(0.0f32, f32::max);
            assert!(worst < 2e-3, "{outer}->{inner}: error {worst}, latency {l}");
        }
    }

    #[test]
    fn blocks_give_the_same_samples_as_one_at_a_time() {
        for (outer, inner) in [(44_100u32, 48_000u32), (96_000, 48_000), (22_050, 48_000), (192_000, 44_100)] {
            let x = sine(440.0, outer as f32, 5000);
            let mut one = RateBridge::new(outer, inner);
            let expected: Vec<f32> = x.iter().map(|&v| one.process(v, |s| s.tanh())).collect();
            let mut blocks = RateBridge::new(outer, inner);
            let mut y = vec![0.0; x.len()];
            let mut start = 0;
            for (i, len) in [1usize, 64, 13, 200, 512, 7].iter().cycle().enumerate() {
                if start >= x.len() || i > 1000 {
                    break;
                }
                let end = (start + len).min(x.len());
                blocks.process_block(&x[start..end], &mut y[start..end], |io| io.iter_mut().for_each(|v| *v = v.tanh()));
                start = end;
            }
            assert_eq!(y, expected, "{outer}->{inner}");
        }
    }

    #[test]
    fn removes_what_the_lower_rate_cant_carry() {
        // 30 kHz at 96 kHz can't pass through 48 kHz.
        let x = sine(30_000.0, 96_000.0, 48_000);
        let mut bridge = RateBridge::new(96_000, 48_000);
        let y: Vec<f32> = x.iter().map(|&v| bridge.process(v, |s| s)).collect();
        let peak = y[4000..].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak < 0.005, "{peak}");
    }

    #[test]
    fn never_allocates() {
        let mut bridge = RateBridge::new(44_100, 48_000);
        let mut sum = 0.0;
        nice_assert_no_alloc::assert_no_alloc(|| {
            for i in 0..10_000 {
                sum += bridge.process((i as f32 * 0.01).sin(), |s| s * 0.5);
            }
            bridge.reset();
        });
        assert!(sum.is_finite());
    }
}
