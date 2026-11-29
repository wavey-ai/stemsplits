//! The full HTDemucs forward pass.
//!
//! Mirrors `HTDemucs.forward` with the STFT moved outside: the caller supplies
//! the CaC magnitude and the waveform, exactly as the Core ML model does. The
//! output is the denormalised frequency branch (16 channels: 4 stems × 2
//! audio channels × real/imag) and the denormalised waveform branch (8
//! channels). The caller does `time + iSTFT(freq) * sqrt(fft_size)` per stem.

use anyhow::Result;

use crate::decoder::DecLayer;
use crate::encoder::{EncLayer, FrequencyEmbedding};
use crate::ops::ConvWeights;
use crate::tensor::Tensor;
use crate::transformer::CrossTransformer;
use stemsplits_model::Weights;

/// A 1x1 convolution over channels.
struct ChannelConv {
    conv: ConvWeights,
}

impl ChannelConv {
    fn load(weights: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            conv: ConvWeights::load(weights, prefix)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        self.conv.conv1d(x, 1, 1, (0, 0), 1)
    }

    fn out_channels(&self) -> usize {
        self.conv.out_channels()
    }
}

pub struct HtDemucs {
    encoders: Vec<EncLayer>,
    tencoders: Vec<EncLayer>,
    frequency_embedding: FrequencyEmbedding,
    channel_upsampler: ChannelConv,
    channel_upsampler_t: ChannelConv,
    channel_downsampler: ChannelConv,
    channel_downsampler_t: ChannelConv,
    transformer: CrossTransformer,
    decoders: Vec<DecLayer>,
    tdecoders: Vec<DecLayer>,
}

const CHANNELS: [usize; 4] = [48, 96, 192, 384];

impl HtDemucs {
    pub fn load(weights: &Weights) -> Result<Self> {
        let mut encoders = Vec::new();
        let mut tencoders = Vec::new();
        let mut decoders = Vec::new();
        let mut tdecoders = Vec::new();
        for (index, &chout) in CHANNELS.iter().enumerate() {
            encoders.push(EncLayer::load(
                weights,
                &format!("encoder.{index}"),
                true,
                chout,
                8,
                2,
            )?);
            tencoders.push(EncLayer::load(
                weights,
                &format!("tencoder.{index}"),
                false,
                chout,
                8,
                2,
            )?);
            // Decoder modules are stored in reverse: decoder.0 is the deepest,
            // so its input channels are the last encoder's output.
            let chin = CHANNELS[CHANNELS.len() - 1 - index];
            let last = index == 3;
            decoders.push(DecLayer::load(
                weights,
                &format!("decoder.{index}"),
                true,
                last,
                chin,
                8,
                2,
            )?);
            tdecoders.push(DecLayer::load(
                weights,
                &format!("tdecoder.{index}"),
                false,
                last,
                chin,
                8,
                2,
            )?);
        }
        Ok(Self {
            encoders,
            tencoders,
            frequency_embedding: FrequencyEmbedding::load(weights, 10.0)?,
            channel_upsampler: ChannelConv::load(weights, "channel_upsampler")?,
            channel_upsampler_t: ChannelConv::load(weights, "channel_upsampler_t")?,
            channel_downsampler: ChannelConv::load(weights, "channel_downsampler")?,
            channel_downsampler_t: ChannelConv::load(weights, "channel_downsampler_t")?,
            transformer: CrossTransformer::load(weights, "crosstransformer", 8, 10_000.0, 1.0)?,
            decoders,
            tdecoders,
        })
    }

    /// `magnitude` is `[B, 4, Fr, T]` (CaC), `waveform` is `[B, 2, N]`.
    /// Returns `(freq [B, 16, Fr, T], time [B, 8, N])`, both denormalised.
    pub fn forward(&self, magnitude: Tensor, waveform: Tensor) -> (Tensor, Tensor) {
        // wasm32-unknown-unknown has no clock, so it has no profile.
        let profile =
            cfg!(not(target_arch = "wasm32")) && std::env::var_os("STEMSPLITS_PROFILE").is_some();
        let mut mark = profile.then(std::time::Instant::now);
        let mut lap = |name: &str| {
            if let Some(start) = mark.as_mut() {
                eprintln!("  {name}: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
                *start = std::time::Instant::now();
            }
        };

        let (x, mean, std) = normalise(magnitude);
        let (xt, mean_t, std_t) = normalise(waveform);
        lap("normalise");

        // Each encoder output is the next encoder's input and a decoder's
        // skip, so it is kept once, in `saved`.
        let mut saved: Vec<Tensor> = Vec::with_capacity(self.encoders.len());
        let mut saved_t: Vec<Tensor> = Vec::with_capacity(self.tencoders.len());
        let mut lengths = Vec::with_capacity(self.encoders.len());
        let mut lengths_t = Vec::with_capacity(self.tencoders.len());
        let (mut x, mut xt) = (Some(x), Some(xt));
        for index in 0..self.encoders.len() {
            let input_t = xt.as_ref().or(saved_t.last()).expect("time input");
            lengths_t.push(input_t.dim(2));
            let output_t = self.tencoders[index].forward(input_t);
            xt = None;
            saved_t.push(output_t);
            let input = x.as_ref().or(saved.last()).expect("frequency input");
            lengths.push(input.dim(2));
            let mut output = self.encoders[index].forward(input);
            x = None;
            if index == 0 {
                output = self.frequency_embedding.apply(output, 0.2);
            }
            saved.push(output);
        }
        lap("encode");

        let x = upsample(
            &self.channel_upsampler,
            saved.last().expect("encoder output"),
        );
        let xt = self
            .channel_upsampler_t
            .forward(saved_t.last().expect("time encoder output"));
        let (transformed_x, transformed_t) = self.transformer.forward(x, xt);
        lap("transformer");
        let mut x = upsample_owned(&self.channel_downsampler, transformed_x);
        let mut xt = self.channel_downsampler_t.forward(&transformed_t);
        drop(transformed_t);
        for index in 0..self.decoders.len() {
            let skip = saved.pop().expect("freq skip");
            let length = lengths.pop().expect("freq length");
            x = self.decoders[index].forward(x, skip, length);
            let skip_t = saved_t.pop().expect("time skip");
            let length_t = lengths_t.pop().expect("time length");
            xt = self.tdecoders[index].forward(xt, skip_t, length_t);
        }
        lap("decode");

        (denormalise(x, mean, std), denormalise(xt, mean_t, std_t))
    }
}

/// Per-sample mean/std over every element, matching `x.mean(dim=(1,2,3))` and
/// `x.std(...)` (unbiased) in the reference. Normalises in place.
fn normalise(mut x: Tensor) -> (Tensor, f32, f32) {
    let count = x.numel() as f64;
    let sum: f64 = x.data.iter().map(|v| *v as f64).sum();
    let mean = sum / count;
    let variance: f64 = x
        .data
        .iter()
        .map(|v| (*v as f64 - mean).powi(2))
        .sum::<f64>()
        / (count - 1.0);
    let std = variance.sqrt() as f32;
    let mean = mean as f32;
    for value in x.data.iter_mut() {
        *value = (*value - mean) / (1e-5 + std);
    }
    (x, mean, std)
}

fn denormalise(mut x: Tensor, mean: f32, std: f32) -> Tensor {
    for value in x.data.iter_mut() {
        *value = *value * std + mean;
    }
    x
}

/// `[B, C, Fr, T] -> [B, C, Fr*T]` (frequency-major, which row-major already
/// is), conv, back. The downsampler is the same operation.
fn upsample(conv: &ChannelConv, x: &Tensor) -> Tensor {
    let batch = x.dim(0);
    let channels = x.dim(1);
    let frequency = x.dim(2);
    let time = x.dim(3);
    let flat = Tensor::new(vec![batch, channels, frequency * time], x.data.clone());
    let out = conv.forward(&flat);
    drop(flat);
    Tensor::new(vec![batch, conv.out_channels(), frequency, time], out.data)
}

/// Same as `upsample`, consuming `x` without cloning its buffer.
fn upsample_owned(conv: &ChannelConv, x: Tensor) -> Tensor {
    let batch = x.dim(0);
    let channels = x.dim(1);
    let frequency = x.dim(2);
    let time = x.dim(3);
    let flat = Tensor::new(vec![batch, channels, frequency * time], x.data);
    let out = conv.forward(&flat);
    drop(flat);
    Tensor::new(vec![batch, conv.out_channels(), frequency, time], out.data)
}
