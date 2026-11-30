//! Reading, resampling and shaping impulse responses, off the audio thread (ADR 0006, ADR 0008).

use realfft::RealFftPlanner;
use std::f64::consts::PI;
use std::path::Path;

/// The longest response the plugin convolves, after Start and Length.
pub const MAX_LENGTH_MS: f32 = 2000.0;
pub const MIN_LENGTH_MS: f32 = 10.0;
/// How much of the start Start can skip.
pub const MAX_START_MS: f32 = 200.0;
/// The fade at the end when Length cuts a response short, at most.
const END_FADE_MS: f32 = 10.0;

/// An impulse response: one or two channels at a sample rate.
#[derive(Clone, Debug)]
pub struct Ir {
    pub channels: Vec<Vec<f32>>,
    pub sample_rate: f32,
}

impl Ir {
    pub fn len(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn seconds(&self) -> f32 {
        self.len() as f32 / self.sample_rate
    }
}

/// Reads a WAV file's first two channels, at most `max_seconds` of them.
pub fn read_wav(path: &Path, max_seconds: f32) -> Result<Ir, String> {
    let mut reader = hound::WavReader::open(path).map_err(|e| match e {
        hound::Error::IoError(io) => io.to_string(),
        other => format!("not a WAV file this plugin can read ({other})"),
    })?;
    let spec = reader.spec();
    let file_channels = spec.channels as usize;
    if file_channels == 0 || spec.sample_rate == 0 {
        return Err("the file has no audio".to_owned());
    }
    let channels = file_channels.min(2);
    let max_frames = (max_seconds * spec.sample_rate as f32).ceil() as usize;
    let mut out = vec![Vec::new(); channels];
    let mut push = |i: usize, v: f32| {
        let c = i % file_channels;
        if c < channels {
            out[c].push(v);
        }
    };
    let limit = max_frames * file_channels;
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for (i, s) in reader.samples::<f32>().take(limit).enumerate() {
                push(i, s.map_err(|e| e.to_string())?);
            }
        }
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            for (i, s) in reader.samples::<i32>().take(limit).enumerate() {
                push(i, s.map_err(|e| e.to_string())? as f32 * scale);
            }
        }
    }
    let len = out.iter().map(Vec::len).min().unwrap_or(0);
    if len == 0 {
        return Err("the file has no audio".to_owned());
    }
    for c in &mut out {
        c.truncate(len);
    }
    Ok(Ir { channels: out, sample_rate: spec.sample_rate as f32 })
}

/// Windowed-sinc resampling from one rate to another. Slow but clean, which suits an impulse
/// response that's resampled once when it's loaded.
pub fn resample(input: &[f32], from: f32, to: f32) -> Vec<f32> {
    if (from - to).abs() < 0.5 || input.is_empty() {
        return input.to_vec();
    }
    let ratio = to as f64 / from as f64;
    // Below the lower Nyquist, with a little room for the window's transition band.
    let cutoff = ratio.min(1.0) * 0.94;
    let half_width = 32.0 / cutoff;
    let out_len = (input.len() as f64 * ratio - 1e-6).ceil() as usize;
    (0..out_len)
        .map(|i| {
            let t = i as f64 / ratio;
            let first = (t - half_width).ceil().max(0.0) as usize;
            let last = ((t + half_width).floor() as usize).min(input.len() - 1);
            let mut sum = 0.0;
            for (k, &x) in input.iter().enumerate().take(last + 1).skip(first) {
                let d = t - k as f64;
                let w = d / half_width;
                if w.abs() >= 1.0 {
                    continue;
                }
                // Blackman window over the kernel's width.
                let window = 0.42 + 0.5 * (PI * w).cos() + 0.08 * (2.0 * PI * w).cos();
                let arg = PI * cutoff * d;
                let sinc = if arg.abs() < 1e-9 { 1.0 } else { arg.sin() / arg };
                sum += x as f64 * cutoff * sinc * window;
            }
            sum as f32
        })
        .collect()
}

/// Skips `start_ms`, keeps `length_ms` with a short fade-out if that cuts the response short,
/// and with `normalize` scales the response to unit energy, so noise comes out at the level it
/// went in. Both channels get the same gain, which keeps a stereo response's balance.
pub fn shape(ir: &Ir, start_ms: f32, length_ms: f32, normalize: bool) -> Vec<Vec<f32>> {
    let sr = ir.sample_rate;
    let start = ((start_ms.clamp(0.0, MAX_START_MS) / 1000.0 * sr) as usize).min(ir.len());
    let length = ((length_ms.clamp(MIN_LENGTH_MS, MAX_LENGTH_MS) / 1000.0 * sr) as usize).max(1);
    let end = (start + length).min(ir.len());
    let cut = end < ir.len();
    let fade = ((END_FADE_MS / 1000.0 * sr) as usize).min((end - start) / 4).max(1);
    let mut out: Vec<Vec<f32>> = ir.channels.iter().map(|c| c[start..end].to_vec()).collect();
    if cut {
        for c in &mut out {
            let n = c.len();
            for (i, v) in c[n - fade..].iter_mut().enumerate() {
                let x = (i + 1) as f32 / fade as f32;
                *v *= 0.5 + 0.5 * (std::f32::consts::PI * x).cos();
            }
        }
    }
    if normalize {
        let energy = out
            .iter()
            .map(|c| c.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>())
            .fold(0.0, f64::max);
        if energy > 1e-12 {
            let gain = (1.0 / energy.sqrt()) as f32;
            for v in out.iter_mut().flatten() {
                *v *= gain;
            }
        }
    }
    out
}

/// The peak of each of `points` equal slices across all channels, for the waveform display.
pub fn peaks(channels: &[Vec<f32>], points: usize) -> Vec<f32> {
    let len = channels.first().map_or(0, Vec::len);
    if len == 0 {
        return vec![0.0; points];
    }
    (0..points)
        .map(|i| {
            let from = i * len / points;
            let to = ((i + 1) * len / points).max(from + 1).min(len);
            channels.iter().flat_map(|c| &c[from..to]).fold(0.0f32, |m, v| m.max(v.abs()))
        })
        .collect()
}

/// The lowest and highest frequencies the response display covers.
pub const RESPONSE_LOW_HZ: f32 = 20.0;
pub const RESPONSE_HIGH_HZ: f32 = 20_000.0;

/// The frequency at point `i` of `points`, spaced evenly in octaves.
pub fn response_frequency(i: usize, points: usize) -> f32 {
    let t = i as f32 / (points - 1) as f32;
    RESPONSE_LOW_HZ * (RESPONSE_HIGH_HZ / RESPONSE_LOW_HZ).powf(t)
}

/// The magnitude response in dB, averaged across channels, at `points` frequencies from
/// [`response_frequency`], smoothed over a sixth of an octave so a cabinet's shape reads well.
pub fn response(channels: &[Vec<f32>], sample_rate: f32, points: usize) -> Vec<f32> {
    let len = channels.first().map_or(0, Vec::len);
    if len == 0 {
        return vec![-100.0; points];
    }
    let size = len.next_power_of_two().max(8192);
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(size);
    let mut power = vec![0.0f64; size / 2 + 1];
    for c in channels {
        let mut time = vec![0.0; size];
        time[..len].copy_from_slice(c);
        let mut spectrum = fft.make_output_vec();
        let _ = fft.process(&mut time, &mut spectrum);
        for (p, s) in power.iter_mut().zip(&spectrum) {
            *p += s.norm_sqr() as f64 / channels.len() as f64;
        }
    }
    let bin_hz = sample_rate / size as f32;
    let smoothing = 2f32.powf(1.0 / 12.0);
    (0..points)
        .map(|i| {
            let f = response_frequency(i, points);
            if f >= sample_rate / 2.0 {
                return -100.0;
            }
            let lo = ((f / smoothing / bin_hz).floor() as usize).max(1);
            let hi = ((f * smoothing / bin_hz).ceil() as usize).clamp(lo + 1, power.len());
            let mean = power[lo..hi].iter().sum::<f64>() / (hi - lo) as f64;
            (10.0 * mean.max(1e-12).log10()) as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f32, sr: f32, len: usize) -> Vec<f32> {
        (0..len).map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / sr).sin()).collect()
    }

    /// The frequency of a sine from its zero crossings.
    fn frequency(x: &[f32], sr: f32) -> f32 {
        let crossings: Vec<usize> = (1..x.len()).filter(|&i| x[i - 1] < 0.0 && x[i] >= 0.0).collect();
        let (first, last) = (crossings[0], *crossings.last().unwrap());
        (crossings.len() - 1) as f32 * sr / (last - first) as f32
    }

    #[test]
    fn resampling_keeps_the_pitch_and_level() {
        for (from, to) in [(44_100.0, 48_000.0), (48_000.0, 44_100.0), (96_000.0, 48_000.0), (48_000.0, 192_000.0)] {
            let x = sine(1000.0, from, from as usize / 2);
            let y = resample(&x, from, to);
            assert_eq!(y.len(), (x.len() as f64 * to as f64 / from as f64).round() as usize);
            let middle = &y[y.len() / 4..y.len() * 3 / 4];
            let f = frequency(middle, to);
            assert!((f - 1000.0).abs() < 0.5, "{from} to {to}: {f} Hz");
            let peak = middle.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!((peak - 1.0).abs() < 0.01, "{from} to {to}: peak {peak}");
        }
    }

    #[test]
    fn resampling_an_impulse_keeps_its_energy_at_dc() {
        let mut x = vec![0.0; 1000];
        x[100] = 1.0;
        let y = resample(&x, 44_100.0, 48_000.0);
        let dc: f32 = y.iter().sum();
        assert!((dc * 44_100.0 / 48_000.0 - 1.0).abs() < 0.01, "DC gain {dc}");
    }

    #[test]
    fn shape_trims_fades_and_normalizes() {
        let ir = Ir { channels: vec![vec![0.5; 48_000], vec![0.25; 48_000]], sample_rate: 48_000.0 };
        let out = shape(&ir, 10.0, 100.0, false);
        assert_eq!(out[0].len(), 4800);
        assert_eq!(out[0][0], 0.5);
        assert!(out[0][4799].abs() < 1e-6, "the end fades out");
        let normalized = shape(&ir, 0.0, 2000.0, true);
        assert_eq!(normalized[0].len(), 48_000, "Length past the end keeps everything, without a fade");
        let energy: f32 = normalized[0].iter().map(|v| v * v).sum();
        assert!((energy - 1.0).abs() < 1e-3);
        assert!((normalized[1][0] / normalized[0][0] - 0.5).abs() < 1e-6, "the balance stays");
    }

    #[test]
    fn response_of_an_impulse_is_flat() {
        let mut h = vec![0.0; 256];
        h[0] = 1.0;
        let r = response(&[h], 48_000.0, 64);
        assert!(r.iter().all(|db| db.abs() < 0.01), "{r:?}");
    }

    #[test]
    fn reads_what_it_wrote() {
        let path = std::env::temp_dir().join(format!("open-nam-player-test-{}.wav", std::process::id()));
        let spec = hound::WavSpec { channels: 2, sample_rate: 44_100, bits_per_sample: 24, sample_format: hound::SampleFormat::Int };
        let mut writer = hound::WavWriter::create(&path, spec).unwrap();
        for i in 0..1000 {
            writer.write_sample(i * 1000).unwrap();
            writer.write_sample(-i * 1000).unwrap();
        }
        writer.finalize().unwrap();
        let ir = read_wav(&path, 10.0).unwrap();
        let short = read_wav(&path, 0.01).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(ir.channels.len(), 2);
        assert_eq!(ir.len(), 1000);
        assert_eq!(ir.sample_rate, 44_100.0);
        assert!((ir.channels[0][999] - 999_000.0 / 8_388_608.0).abs() < 1e-6);
        assert_eq!(ir.channels[1][1], -1000.0 / 8_388_608.0);
        assert_eq!(short.len(), 441);
        assert!(read_wav(Path::new("no such file.wav"), 1.0).is_err());
    }
}
