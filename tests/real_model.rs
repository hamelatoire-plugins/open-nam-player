//! Checks against real .nam files, which aren't in the repository. Run with
//! `NAM_TEST_MODEL=path/to/model.nam cargo test --release --test real_model -- --ignored --nocapture`.
//! With `NAM_TEST_REFERENCE=path/to/output.wav`, the output is also compared with that render
//! of `NAM_TEST_INPUT` (a mono WAV) by NAM Core's `render` tool. The player uses NAM Core's fast
//! tanh, as NAM's plugin does, and `render` doesn't: for a model with Tanh activations, add
//! `nam::activations::Activation::enable_fast_tanh();` at the start of `render`'s `main` first.

use nam_player::nam::{Model, NamFile};
use serde_json::Value;
use std::time::Instant;

fn model_path() -> Option<String> {
    std::env::var("NAM_TEST_MODEL").ok().filter(|p| !p.is_empty())
}

/// Plucked notes with a few harmonics, about where a DI guitar or bass peaks.
fn test_signal(sr: f32, seconds: f32) -> Vec<f32> {
    let n = (sr * seconds) as usize;
    let notes = [82.4, 110.0, 146.8, 196.0, 55.0, 220.0];
    (0..n)
        .map(|i| {
            let t = i as f32 / sr;
            let note = (t / 0.5) as usize;
            let since = t - note as f32 * 0.5;
            let f = notes[note % notes.len()];
            let env = (-since * 6.0).exp() * 0.25;
            env * (1..5).map(|h| (2.0 * std::f32::consts::PI * f * h as f32 * t).sin() / h as f32).sum::<f32>()
        })
        .collect()
}

/// Runs the model as the plugin does: prewarmed, then in blocks.
fn run(model: &mut Model, input: &[f32]) -> Vec<f32> {
    model.prewarm();
    run_blocks(model, input)
}

fn run_blocks(model: &mut Model, input: &[f32]) -> Vec<f32> {
    let mut io = input.to_vec();
    for block in io.chunks_mut(64) {
        model.process_block(block);
    }
    io
}

/// Error-to-signal ratio, the measure NAM trains with.
fn esr(reference: &[f32], other: &[f32]) -> f64 {
    let num: f64 = reference.iter().zip(other).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let den: f64 = reference.iter().map(|a| (*a as f64).powi(2)).sum();
    num / den.max(1e-30)
}

#[test]
#[ignore]
fn real_model_runs_and_its_sizes_agree() {
    let Some(path) = model_path() else {
        eprintln!("NAM_TEST_MODEL isn't set; skipping");
        return;
    };
    let text = std::fs::read_to_string(&path).expect("read the model");
    let mut file = NamFile::parse(&text).expect("load the model");
    let sr = file.sample_rate.unwrap_or(48_000.0);
    println!("{} {} at {sr} Hz, {} size(s), loudness {:?}", file.architecture, file.version, file.sizes, file.metadata.loudness);

    let input = test_signal(sr, 3.0);
    let start = Instant::now();
    let output = run(&mut file.model, &input);
    let seconds = start.elapsed().as_secs_f64();
    println!("{:.1}% of a core in real time", seconds / 3.0 * 100.0);
    assert!(output.iter().all(|v| v.is_finite()));
    let rms = (output.iter().map(|v| v * v).sum::<f32>() / output.len() as f32).sqrt();
    println!("output RMS {:.1} dB", 20.0 * rms.log10());
    assert!(rms > 1e-4, "the model is silent");

    // The same output again after going back to the prewarmed state.
    let mut model = file.model.clone();
    let fresh = NamFile::parse(&text).unwrap();
    let mut prewarmed = fresh.model.clone();
    prewarmed.prewarm();
    model.copy_state(&prewarmed);
    let again = run_blocks(&mut model, &input);
    assert_eq!(again, output, "restoring the prewarmed state replays exactly");

    // A slimmable file's smaller networks were trained on the same gear, so they should sound
    // nearly the same: a wrong layout would make them disagree completely.
    let json: Value = serde_json::from_str(&text).unwrap();
    if let Some(subs) = json.pointer("/config/submodels").and_then(Value::as_array) {
        for (i, sub) in subs.iter().enumerate().take(subs.len() - 1) {
            let mut small = NamFile::from_json(&sub["model"]).expect("load a smaller size").model;
            let e = esr(&output, &run(&mut small, &input));
            println!("size {i} against the largest: ESR {e:.5}");
            assert!(e < 0.05, "ESR {e} between sizes");
        }
    }

    if let (Ok(input_wav), Ok(reference_wav)) = (std::env::var("NAM_TEST_INPUT"), std::env::var("NAM_TEST_REFERENCE")) {
        let read = |p: &str| -> Vec<f32> {
            let mut r = hound::WavReader::open(p).expect("read a WAV");
            match r.spec().sample_format {
                hound::SampleFormat::Float => r.samples::<f32>().map(Result::unwrap).collect(),
                hound::SampleFormat::Int => {
                    let scale = 1.0 / (1u64 << (r.spec().bits_per_sample - 1)) as f32;
                    r.samples::<i32>().map(|s| s.unwrap() as f32 * scale).collect()
                }
            }
        };
        let x = read(&input_wav);
        let reference = read(&reference_wav);
        let mut m = NamFile::parse(&text).unwrap().model;
        let ours = run(&mut m, &x);
        let n = ours.len().min(reference.len());
        let e = esr(&reference[..n], &ours[..n]);
        let worst = reference[..n].iter().zip(&ours[..n]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("against NAM Core: ESR {e:.3e}, largest difference {worst:.3e}");
        assert!(e < 1e-6, "ESR {e} against NAM Core");
    }
}

/// The CPU the plugin's model engine uses in a 44.1 kHz session, through the rate bridge, in
/// the host's blocks.
#[test]
#[ignore]
fn real_model_cpu_in_a_session_at_another_rate() {
    let Some(path) = model_path() else {
        eprintln!("NAM_TEST_MODEL isn't set; skipping");
        return;
    };
    let file = NamFile::parse(&std::fs::read_to_string(&path).expect("read the model")).expect("load the model");
    for host in [44_100.0, 48_000.0, 96_000.0] {
        let mut engine = nam_player::engine::ModelEngine::new(file.model.clone(), file.sample_rate, host, None);
        let input = test_signal(host, 3.0);
        let mut output = vec![0.0; input.len()];
        let start = Instant::now();
        for (x, y) in input.chunks(256).zip(output.chunks_mut(256)) {
            engine.process_block(x, y);
        }
        let seconds = start.elapsed().as_secs_f64();
        println!("{host} Hz session: {:.1}% of a core", seconds / 3.0 * 100.0);
        assert!(output.iter().all(|v| v.is_finite()));
    }
}
