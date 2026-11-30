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
        Self { from: from as i64, to: to as i64, half, table, history: vec![0.0; size], mask: size - 1, pos: 0, next: to as i64 }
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
        self.history[self.pos] = x;
        self.next -= self.to;
        let ready = -((self.half * self.to as f64).ceil() as i64);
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
}

impl RateBridge {
    pub fn new(outer: u32, inner: u32) -> Self {
        let up = Resampler::new(outer, inner);
        let down = Resampler::new(inner, outer);
        // The up side's delay in session samples, the down side's in inner samples converted,
        // and the longest wait for the next inner sample, by which each output can be late.
        let wait = (outer as f64 / inner as f64).ceil() as usize + 2;
        let latency = (up.delay().ceil() + (down.delay() * outer as f64 / inner as f64).ceil()) as usize + wait;
        let mut bridge = Self { up, down, queue: Fifo::new(latency + 2 * wait + 8), latency };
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
        for (outer, inner) in [(44_100u32, 48_000u32), (96_000, 48_000), (48_000, 44_100), (192_000, 44_100), (22_050, 48_000)] {
            let x = sine(1000.0, outer as f32, outer as usize / 2);
            let mut bridge = RateBridge::new(outer, inner);
            let y: Vec<f32> = x.iter().map(|&v| bridge.process(v, |s| s)).collect();
            let l = bridge.latency();
            let worst = (l + 2000..x.len()).map(|i| (y[i] - x[i - l]).abs()).fold(0.0f32, f32::max);
            assert!(worst < 2e-3, "{outer}->{inner}: error {worst}, latency {l}");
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
