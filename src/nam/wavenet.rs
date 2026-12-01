//! The WaveNet architecture: what nearly every .nam capture is. Follows NAM Core's
//! `wavenet/model.cpp`, including the 0.7 additions (bottleneck, per-layer kernel sizes and
//! activations, gating and blending, grouped convolutions, layer and head 1x1s, a convolutional
//! head rechannel, FiLM and the post-stack head), one frame at a time (ADR 0003).

use super::activations::Activation;
use super::layers::{padded, Conv1D, Dense, Film, Weights, BLOCK};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Gating {
    None,
    /// `act(top) * secondary(bottom)`.
    Gated,
    /// `alpha * act(top) + (1 - alpha) * top`, with `alpha = secondary(bottom)`.
    Blended,
}

/// Where a layer can have a FiLM, in the order their weights are stored.
const FILM_KEYS: [&str; 8] = [
    "conv_pre_film",
    "conv_post_film",
    "input_mixin_pre_film",
    "input_mixin_post_film",
    "activation_pre_film",
    "activation_post_film",
    "layer1x1_post_film",
    "head1x1_post_film",
];

#[derive(Clone, Copy, Debug)]
struct FilmConfig {
    active: bool,
    shift: bool,
    groups: usize,
}

/// One layer array's settings, as the file gives them.
struct ArrayConfig {
    input_size: usize,
    condition_size: usize,
    channels: usize,
    bottleneck: usize,
    head_size: usize,
    head_kernel: usize,
    head_dilation: usize,
    head_bias: bool,
    kernels: Vec<usize>,
    dilations: Vec<usize>,
    activations: Vec<Activation>,
    gating: Vec<Gating>,
    secondary: Vec<Activation>,
    groups_input: usize,
    groups_mixin: usize,
    layer1x1: Option<usize>,
    head1x1: Option<(usize, usize)>,
    films: [FilmConfig; 8],
}

fn uint(v: &Value, key: &str) -> Result<usize, String> {
    v.get(key).and_then(Value::as_u64).map(|n| n as usize).ok_or_else(|| format!("the layer array has no {key}"))
}

fn uint_or(v: &Value, key: &str, default: usize) -> usize {
    v.get(key).and_then(Value::as_u64).map_or(default, |n| n as usize)
}

fn uints(v: &Value) -> Option<Vec<usize>> {
    v.as_array()?.iter().map(|x| x.as_u64().map(|n| n as usize)).collect()
}

/// A setting that's either one value for every layer or an array with one per layer.
fn per_layer<T: Clone>(v: Option<&Value>, n: usize, what: &str, parse: impl Fn(&Value) -> Result<T, String>) -> Result<Option<Vec<T>>, String> {
    match v {
        None => Ok(None),
        Some(Value::Array(items)) => {
            if items.len() != n {
                return Err(format!("{what} has {} entries for {n} layers", items.len()));
            }
            items.iter().map(&parse).collect::<Result<Vec<_>, _>>().map(Some)
        }
        Some(one) => Ok(Some(vec![parse(one)?; n])),
    }
}

fn gating_from(v: &Value) -> Result<Gating, String> {
    match v.as_str() {
        Some("none") => Ok(Gating::None),
        Some("gated") => Ok(Gating::Gated),
        Some("blended") => Ok(Gating::Blended),
        _ => Err(format!("the gating mode {v} isn't supported")),
    }
}

impl ArrayConfig {
    fn parse(v: &Value) -> Result<Self, String> {
        if v.get("slimmable").is_some_and(Value::is_object) {
            return Err("slimmable WaveNet layers aren't supported yet".to_owned());
        }
        let channels = uint(v, "channels")?;
        let bottleneck = uint_or(v, "bottleneck", channels);
        let dilations = v.get("dilations").and_then(uints).ok_or("the layer array has no dilations")?;
        let n = dilations.len();
        if n == 0 {
            return Err("a layer array has no layers".to_owned());
        }
        let kernels = match (v.get("kernel_sizes"), v.get("kernel_size")) {
            (Some(ks), None) => uints(ks).filter(|k| k.len() == n).ok_or("kernel_sizes doesn't match the layers")?,
            (None, Some(k)) => vec![k.as_u64().ok_or("kernel_size isn't a number")? as usize; n],
            _ => return Err("the layer array needs one of kernel_size and kernel_sizes".to_owned()),
        };
        let activations = per_layer(v.get("activation"), n, "activation", Activation::from_json)?
            .ok_or("the layer array has no activation")?;

        let (gating, secondary) = if let Some(modes) = per_layer(v.get("gating_mode"), n, "gating_mode", gating_from)? {
            let given = per_layer(v.get("secondary_activation"), n, "secondary_activation", Activation::from_json)?;
            let secondary = modes
                .iter()
                .enumerate()
                .map(|(i, &m)| match (m, &given) {
                    (Gating::None, _) => Activation::Identity,
                    (_, Some(s)) if s[i] != Activation::Identity => s[i].clone(),
                    _ => Activation::Sigmoid,
                })
                .collect();
            (modes, secondary)
        } else if v.get("gated").and_then(Value::as_bool) == Some(true) {
            (vec![Gating::Gated; n], vec![Activation::Sigmoid; n])
        } else {
            (vec![Gating::None; n], vec![Activation::Identity; n])
        };

        let (head_size, head_kernel, head_dilation, head_bias) = match v.get("head").filter(|h| !h.is_null()) {
            Some(h) => (
                uint(h, "out_channels")?,
                uint(h, "kernel_size")?,
                uint_or(h, "head_dilation", 1),
                h.get("bias").and_then(Value::as_bool).ok_or("the head has no bias setting")?,
            ),
            None => (
                uint(v, "head_size")?,
                1,
                1,
                v.get("head_bias").and_then(Value::as_bool).ok_or("the layer array has no head_bias")?,
            ),
        };

        let layer1x1 = match v.get("layer1x1") {
            Some(l) if l.get("active").and_then(Value::as_bool) == Some(false) => None,
            Some(l) => Some(uint_or(l, "groups", 1)),
            None => Some(1),
        };
        if layer1x1.is_none() && bottleneck != channels {
            return Err("without layer1x1 the bottleneck must equal the channels".to_owned());
        }
        let head1x1 = match v.get("head1x1") {
            Some(h) if h.get("active").and_then(Value::as_bool) == Some(true) => {
                Some((uint_or(h, "out_channels", channels), uint_or(h, "groups", 1)))
            }
            _ => None,
        };

        let mut films = [FilmConfig { active: false, shift: false, groups: 1 }; 8];
        for (film, key) in films.iter_mut().zip(FILM_KEYS) {
            match v.get(key) {
                None | Some(Value::Bool(false)) | Some(Value::Null) => {}
                Some(f) => {
                    *film = FilmConfig {
                        active: f.get("active").and_then(Value::as_bool).unwrap_or(true),
                        shift: f.get("shift").and_then(Value::as_bool).unwrap_or(true),
                        groups: uint_or(f, "groups", 1),
                    };
                }
            }
        }
        if films[6].active && layer1x1.is_none() {
            return Err("layer1x1_post_film needs layer1x1".to_owned());
        }
        if films[7].active && head1x1.is_none() {
            films[7].active = false;
        }

        Ok(Self {
            input_size: uint(v, "input_size")?,
            condition_size: uint(v, "condition_size")?,
            channels,
            bottleneck,
            head_size,
            head_kernel,
            head_dilation,
            head_bias,
            kernels,
            dilations,
            activations,
            gating,
            secondary,
            groups_input: uint_or(v, "groups_input", 1),
            groups_mixin: uint_or(v, "groups_input_mixin", 1),
            layer1x1,
            head1x1,
            films,
        })
    }

    /// What each layer adds to the head: the head 1x1's outputs, or the activated bottleneck.
    fn head_output(&self) -> usize {
        self.head1x1.map_or(self.bottleneck, |(out, _)| out)
    }
}

#[derive(Clone)]
struct Layer {
    conv: Conv1D,
    mixin: Dense,
    layer1x1: Option<Dense>,
    head1x1: Option<Dense>,
    films: [Option<Film>; 8],
    activation: Activation,
    secondary: Activation,
    gating: Gating,
    bottleneck: usize,
    channels: usize,
    z_size: usize,
    head_size: usize,
    // Scratch, a block of each, sized once.
    conv_in: Vec<f32>,
    pre: Vec<f32>,
    z: Vec<f32>,
    mix: Vec<f32>,
    cond: Vec<f32>,
    out1x1: Vec<f32>,
    head: Vec<f32>,
}

impl Layer {
    fn read(weights: &mut Weights, c: &ArrayConfig, i: usize) -> Result<Self, String> {
        let z = if c.gating[i] == Gating::None { c.bottleneck } else { 2 * c.bottleneck };
        let conv = Conv1D::read(weights, c.channels, z, c.kernels[i], c.dilations[i], true, c.groups_input)?;
        let mixin = Dense::read(weights, c.condition_size, z, false, c.groups_mixin)?;
        let layer1x1 = c.layer1x1.map(|g| Dense::read(weights, c.bottleneck, c.channels, true, g)).transpose()?;
        let head1x1 = c.head1x1.map(|(out, g)| Dense::read(weights, c.bottleneck, out, true, g)).transpose()?;
        // The size of what each FiLM modulates, in the order of FILM_KEYS.
        let sizes = [c.channels, z, c.condition_size, z, z, c.bottleneck, c.channels, c.head_output()];
        let mut films: [Option<Film>; 8] = Default::default();
        for ((film, cfg), size) in films.iter_mut().zip(c.films).zip(sizes) {
            if cfg.active {
                *film = Some(Film::read(weights, c.condition_size, size, cfg.shift, cfg.groups)?);
            }
        }
        Ok(Self {
            conv,
            mixin,
            layer1x1,
            head1x1,
            films,
            activation: c.activations[i].clone(),
            secondary: c.secondary[i].clone(),
            gating: c.gating[i],
            bottleneck: c.bottleneck,
            channels: c.channels,
            z_size: z,
            head_size: c.head_output(),
            conv_in: vec![0.0; c.channels * BLOCK],
            pre: vec![0.0; BLOCK],
            z: vec![0.0; z * BLOCK],
            mix: vec![0.0; z * BLOCK],
            cond: vec![0.0; c.condition_size * BLOCK],
            out1x1: vec![0.0; c.channels * BLOCK],
            head: vec![0.0; c.head_output() * BLOCK],
        })
    }

    /// `n` frames (padded, see [`padded`]), of which `advance` are real: reads `input`
    /// (channels), writes the residual output to `next` and adds this layer's contribution to
    /// `head`. Every buffer holds a block per channel, as in `layers`.
    #[inline]
    fn process(&mut self, input: &[f32], condition: &[f32], next: &mut [f32], head: &mut [f32], n: usize, advance: usize) {
        let [conv_pre, conv_post, mixin_pre, mixin_post, act_pre, act_post, l1_post, h1_post] = &mut self.films;
        let (channels, zs, b, conditions) = (self.channels, self.z_size, self.bottleneck, condition.len() / BLOCK);

        if let Some(f) = conv_pre {
            self.conv_in.copy_from_slice(input);
            f.apply(&mut self.conv_in, channels, condition, n);
            self.conv.process(&self.conv_in, &mut self.z, n, advance);
        } else {
            self.conv.process(input, &mut self.z, n, advance);
        }
        if let Some(f) = conv_post {
            f.apply(&mut self.z, zs, condition, n);
        }

        if let Some(f) = mixin_pre {
            self.cond.copy_from_slice(condition);
            f.apply(&mut self.cond, conditions, condition, n);
            self.mixin.process(&self.cond, &mut self.mix, n);
        } else {
            self.mixin.process(condition, &mut self.mix, n);
        }
        if let Some(f) = mixin_post {
            f.apply(&mut self.mix, zs, condition, n);
        }
        for c in 0..zs {
            let rows = c * BLOCK..c * BLOCK + n;
            for (z, m) in self.z[rows.clone()].iter_mut().zip(&self.mix[rows]) {
                *z += m;
            }
        }
        if let Some(f) = act_pre {
            f.apply(&mut self.z, zs, condition, n);
        }

        match self.gating {
            Gating::None => self.activation.apply_block(&mut self.z, b, n),
            Gating::Gated => {
                for c in 0..b {
                    let (top, bottom) = self.z.split_at_mut((b + c) * BLOCK);
                    let (top, bottom) = (&mut top[c * BLOCK..c * BLOCK + n], &mut bottom[..n]);
                    self.activation.apply_row(top, c);
                    self.secondary.apply_row(bottom, c);
                    for (t, s) in top.iter_mut().zip(bottom.iter()) {
                        *t *= s;
                    }
                }
            }
            Gating::Blended => {
                for c in 0..b {
                    let (top, bottom) = self.z.split_at_mut((b + c) * BLOCK);
                    let (top, alpha) = (&mut top[c * BLOCK..c * BLOCK + n], &mut bottom[..n]);
                    let pre = &mut self.pre[..n];
                    pre.copy_from_slice(top);
                    self.activation.apply_row(top, c);
                    self.secondary.apply_row(alpha, c);
                    for ((t, a), p) in top.iter_mut().zip(alpha.iter()).zip(pre.iter()) {
                        *t = a * *t + (1.0 - a) * p;
                    }
                }
            }
        }
        if let Some(f) = act_post {
            f.apply(&mut self.z, b, condition, n);
        }
        let activated = &self.z[..b * BLOCK];

        match &self.layer1x1 {
            Some(l) => {
                l.process(activated, &mut self.out1x1, n);
                if let Some(f) = l1_post {
                    f.apply(&mut self.out1x1, channels, condition, n);
                }
                for c in 0..channels {
                    let rows = c * BLOCK..c * BLOCK + n;
                    for ((o, x), l) in next[rows.clone()].iter_mut().zip(&input[rows.clone()]).zip(&self.out1x1[rows]) {
                        *o = x + l;
                    }
                }
            }
            None => next.copy_from_slice(input),
        }

        let (added, rows) = match &self.head1x1 {
            Some(h) => {
                h.process(activated, &mut self.head, n);
                if let Some(f) = h1_post {
                    f.apply(&mut self.head, self.head_size, condition, n);
                }
                (&self.head[..], self.head_size)
            }
            None => (activated, b),
        };
        for c in 0..rows {
            let r = c * BLOCK..c * BLOCK + n;
            for (acc, v) in head[r.clone()].iter_mut().zip(&added[r]) {
                *acc += v;
            }
        }
    }
}

#[derive(Clone)]
struct LayerArray {
    rechannel: Dense,
    layers: Vec<Layer>,
    head_rechannel: Conv1D,
    /// Ping-pong buffers for the residual path; `outputs` ends up holding the last layer's.
    residual: Vec<f32>,
    outputs: Vec<f32>,
    head_inputs: Vec<f32>,
    head_outputs: Vec<f32>,
}

impl LayerArray {
    fn read(weights: &mut Weights, c: &ArrayConfig) -> Result<Self, String> {
        let rechannel = Dense::read(weights, c.input_size, c.channels, false, 1)?;
        let layers = (0..c.dilations.len()).map(|i| Layer::read(weights, c, i)).collect::<Result<_, _>>()?;
        let head_rechannel = Conv1D::read(weights, c.head_output(), c.head_size, c.head_kernel, c.head_dilation, c.head_bias, 1)?;
        Ok(Self {
            rechannel,
            layers,
            head_rechannel,
            residual: vec![0.0; c.channels * BLOCK],
            outputs: vec![0.0; c.channels * BLOCK],
            head_inputs: vec![0.0; c.head_output() * BLOCK],
            head_outputs: vec![0.0; c.head_size * BLOCK],
        })
    }

    fn receptive_field(&self) -> usize {
        self.layers.iter().map(|l| l.conv.receptive_field()).sum::<usize>() + self.head_rechannel.receptive_field()
    }

    /// `n` frames, `advance` of them real. `head_in` is the previous array's head output, or
    /// zero for the first array.
    #[inline]
    fn process(&mut self, input: &[f32], condition: &[f32], head_in: Option<&[f32]>, n: usize, advance: usize) {
        match head_in {
            Some(h) => self.head_inputs.copy_from_slice(h),
            None => self.head_inputs.fill(0.0),
        }
        self.rechannel.process(input, &mut self.outputs, n);
        for layer in &mut self.layers {
            std::mem::swap(&mut self.residual, &mut self.outputs);
            layer.process(&self.residual, condition, &mut self.outputs, &mut self.head_inputs, n, advance);
        }
        self.head_rechannel.process(&self.head_inputs, &mut self.head_outputs, n, advance);
    }
}

/// The optional stack of convolutions after the layer arrays, each after an activation.
#[derive(Clone)]
struct PostHead {
    convs: Vec<Conv1D>,
    activation: Activation,
    buffers: Vec<Vec<f32>>,
}

#[derive(Clone)]
pub struct WaveNet {
    arrays: Vec<LayerArray>,
    post_head: Option<PostHead>,
    head_scale: f32,
    prewarm: usize,
    /// The input, as the block every layer is conditioned on.
    condition: Vec<f32>,
}

impl WaveNet {
    pub fn new(config: &Value, weights: &[f32]) -> Result<Self, String> {
        if config.get("condition_dsp").is_some_and(|c| !c.is_null()) {
            return Err("models with a condition DSP aren't supported yet".to_owned());
        }
        if uint_or(config, "in_channels", 1) != 1 {
            return Err("only models with one input channel are supported".to_owned());
        }
        let configs = config
            .get("layers")
            .and_then(Value::as_array)
            .ok_or("the WaveNet has no layers")?
            .iter()
            .map(ArrayConfig::parse)
            .collect::<Result<Vec<_>, _>>()?;
        if configs.is_empty() {
            return Err("the WaveNet has no layer arrays".to_owned());
        }
        for (i, c) in configs.iter().enumerate() {
            if c.condition_size != 1 {
                return Err("only models conditioned on their input are supported".to_owned());
            }
            if i == 0 && c.input_size != 1 {
                return Err("the first layer array must take the one input channel".to_owned());
            }
            if i > 0 {
                let prev = &configs[i - 1];
                if c.input_size != prev.channels || c.head_output() != prev.head_size {
                    return Err(format!("layer array {i} doesn't fit the one before it"));
                }
            }
        }
        if configs.last().is_some_and(|c| c.head_size != 1) && config.get("head").is_none_or(Value::is_null) {
            return Err("the model has more than one output channel".to_owned());
        }

        let mut w = Weights::new(weights);
        let arrays: Vec<LayerArray> = configs.iter().map(|c| LayerArray::read(&mut w, c)).collect::<Result<_, _>>()?;

        let post_head = match config.get("head").filter(|h| !h.is_null()) {
            None => None,
            Some(h) => {
                let channels = uint(h, "channels")?;
                let out = uint(h, "out_channels")?;
                if out != 1 {
                    return Err("the model has more than one output channel".to_owned());
                }
                let kernels = h.get("kernel_sizes").and_then(uints).filter(|k| !k.is_empty()).ok_or("the head has no kernel_sizes")?;
                let activation = Activation::from_json(h.get("activation").unwrap_or(&Value::Null))?;
                let mut inputs = configs.last().map_or(1, |c| c.head_size);
                let mut convs = Vec::new();
                let mut buffers = vec![vec![0.0; inputs * BLOCK]];
                for (i, &k) in kernels.iter().enumerate() {
                    let outputs = if i + 1 == kernels.len() { out } else { channels };
                    convs.push(Conv1D::read(&mut w, inputs, outputs, k, 1, true, 1)?);
                    buffers.push(vec![0.0; outputs * BLOCK]);
                    inputs = outputs;
                }
                Some(PostHead { convs, activation, buffers })
            }
        };
        // The last weight is the head scale, which overrides the config's.
        let head_scale = w.next()?;
        w.finish()?;

        let mut prewarm = 1 + arrays.iter().map(LayerArray::receptive_field).sum::<usize>();
        if let Some(h) = &post_head {
            prewarm += h.convs.iter().map(Conv1D::receptive_field).sum::<usize>();
        }
        Ok(Self { arrays, post_head, head_scale, prewarm, condition: vec![0.0; BLOCK] })
    }

    /// How many samples of silence settle the network after it's built.
    pub fn prewarm_samples(&self) -> usize {
        self.prewarm
    }

    /// Replaces each sample of `io` with the model's output for it.
    pub fn process_block(&mut self, io: &mut [f32]) {
        for chunk in io.chunks_mut(BLOCK) {
            let advance = chunk.len();
            let n = padded(advance);
            self.condition[..advance].copy_from_slice(chunk);
            for i in 0..self.arrays.len() {
                let (done, rest) = self.arrays.split_at_mut(i);
                let array = &mut rest[0];
                match done.last() {
                    None => array.process(&self.condition, &self.condition, None, n, advance),
                    Some(prev) => array.process(&prev.outputs, &self.condition, Some(&prev.head_outputs), n, advance),
                }
            }
            let last = &self.arrays[self.arrays.len() - 1].head_outputs;
            match &mut self.post_head {
                None => {
                    for (y, v) in chunk.iter_mut().zip(last) {
                        *y = self.head_scale * v;
                    }
                }
                Some(h) => {
                    for (b, v) in h.buffers[0].iter_mut().zip(last) {
                        *b = self.head_scale * v;
                    }
                    for i in 0..h.convs.len() {
                        let (before, after) = h.buffers.split_at_mut(i + 1);
                        let input = &mut before[i];
                        h.activation.apply_block(input, h.convs[i].inputs, n);
                        h.convs[i].process(input, &mut after[0], n, advance);
                    }
                    chunk.copy_from_slice(&h.buffers[h.buffers.len() - 1][..advance]);
                }
            }
        }
    }

    /// One sample. Slow: for tests.
    pub fn process(&mut self, x: f32) -> f32 {
        let mut io = [x];
        self.process_block(&mut io);
        io[0]
    }

    /// Goes back to another copy's state (the prewarmed one) without allocating.
    pub fn copy_state(&mut self, from: &Self) {
        for (a, b) in self.arrays.iter_mut().zip(&from.arrays) {
            for (l, m) in a.layers.iter_mut().zip(&b.layers) {
                l.conv.copy_state(&m.conv);
            }
            a.head_rechannel.copy_state(&b.head_rechannel);
        }
        if let (Some(h), Some(g)) = (&mut self.post_head, &from.post_head) {
            for (c, d) in h.convs.iter_mut().zip(&g.convs) {
                c.copy_state(d);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// One array, one layer, one channel, kernel 1: every weight is visible in the output.
    #[test]
    fn smallest_network_by_hand() {
        let config = json!({
            "layers": [{
                "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
                "kernel_size": 1, "dilations": [1], "activation": "ReLU", "gated": false, "head_bias": true
            }],
            "head_scale": 1.0
        });
        // rechannel 2; conv w 3, b 0.5; mixin 1; layer1x1 w 1, b 0; head rechannel w 4, b 0.25;
        // head scale 0.5.
        let weights = [2.0, 3.0, 0.5, 1.0, 1.0, 0.0, 4.0, 0.25, 0.5];
        let mut net = WaveNet::new(&config, &weights).unwrap();
        // x = 1: v = 2; z = 3·2 + 0.5 + 1·1 = 7.5; relu → 7.5; head = 4·7.5 + 0.25 = 30.25; ·0.5.
        assert_eq!(net.process(1.0), 15.125);
        // x = -1: v = -2; z = -6 + 0.5 - 1 = -6.5 → 0; head = 0.25; ·0.5.
        assert_eq!(net.process(-1.0), 0.125);
    }

    #[test]
    fn wrong_weight_count_is_an_error() {
        let config = json!({
            "layers": [{
                "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
                "kernel_size": 1, "dilations": [1], "activation": "ReLU", "head_bias": true
            }],
            "head_scale": 1.0
        });
        assert!(WaveNet::new(&config, &[1.0; 8]).is_err());
        assert!(WaveNet::new(&config, &[1.0; 10]).is_err());
        assert!(WaveNet::new(&config, &[1.0; 9]).is_ok());
    }
}
