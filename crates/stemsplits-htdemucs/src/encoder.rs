//! `HEncLayer` from `demucs/hdemucs.py`, both branches.
//!
//! The frequency branch is `[B, C, Fr, T]` and convolves over both axes with
//! a `(8, 1)` kernel; the time branch is `[B, C, T]` and convolves over time.
//! With `norm_starts = 4` and `depth = 4` the layer's own GroupNorms are
//! identities, so only GELU, DConv and the GLU rewrite are active.

use anyhow::{Context, Result};

use crate::dconv::DConv;
use crate::ops::{gelu, ConvWeights};
use crate::tensor::Tensor;
use stemsplits_model::Weights;

pub struct EncLayer {
    freq: bool,
    conv: ConvWeights,
    dconv: DConv,
    rewrite: ConvWeights,
}

fn load(weights: &Weights, name: &str) -> Result<Vec<f32>> {
    weights
        .tensor(name)
        .with_context(|| format!("missing weight {name}"))
        .map(|tensor| tensor.into_data())
}

fn load_conv(weights: &Weights, prefix: &str) -> Result<ConvWeights> {
    Ok(ConvWeights::new(
        &load(weights, &format!("{prefix}.weight"))?,
        load(weights, &format!("{prefix}.bias"))?,
    ))
}

impl EncLayer {
    /// `prefix` is `encoder.i` or `tencoder.i`. `chout` is the output
    /// channels; `context_enc` is 0 for HTDemucs, so the rewrite is 1x1.
    pub fn load(
        weights: &Weights,
        prefix: &str,
        freq: bool,
        chout: usize,
        compress: usize,
        depth: usize,
    ) -> Result<Self> {
        Ok(Self {
            freq,
            conv: load_conv(weights, &format!("{prefix}.conv"))?,
            dconv: DConv::load(weights, &format!("{prefix}.dconv"), chout, compress, depth)?,
            rewrite: load_conv(weights, &format!("{prefix}.rewrite"))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        if self.freq {
            self.forward_freq(x)
        } else {
            self.forward_time(x)
        }
    }

    fn forward_freq(&self, x: &Tensor) -> Tensor {
        let y = self.conv.conv2d(x, (8, 1), (4, 1), (2, 0));
        let y = gelu(y);
        // The reference flattens frequency into the batch for the DConv,
        // `y.permute(0, 2, 1, 3).reshape(-1, C, T)`; this is the same work,
        // one frequency row at a time.
        let mut y = self.dconv.forward_rows(y);
        // The 1x1 rewrite and its GLU, over `y`.
        self.rewrite.conv2d_1x1_glu_in_place(&mut y);
        y
    }

    fn forward_time(&self, x: &Tensor) -> Tensor {
        // `le % stride` is padded away so the output is exactly length/stride.
        // The convolution reads the padding as zeros past the end.
        let time = x.dim(2);
        let stride = 4;
        let extra = (stride - time % stride) % stride;
        let y = self.conv.conv1d(x, 8, stride, (2, 2 + extra), 1);
        let y = gelu(y);
        let mut y = self.dconv.forward(y);
        self.rewrite.conv1d_1x1_glu_in_place(&mut y);
        y
    }
}

/// `ScaledEmbedding` added after the first encoder layer: a learned vector per
/// frequency, scaled by `freq_emb_scale`. The stored parameter is the raw
/// embedding weight, which `forward` multiplies by `scale`.
pub struct FrequencyEmbedding {
    weight: Vec<f32>,
    dim: usize,
    scale: f32,
}

impl FrequencyEmbedding {
    pub fn load(weights: &Weights, scale: f32) -> Result<Self> {
        let tensor = weights
            .tensor("freq_emb.embedding.weight")
            .context("missing freq_emb.embedding.weight")?;
        let shape = tensor.shape();
        Ok(Self {
            weight: tensor.data().to_vec(),
            dim: shape[1],
            scale,
        })
    }

    /// Adds `weight_scale * scale * weight[freq, channel]` to `[B, C, Fr, T]`,
    /// in place.
    pub fn apply(&self, mut x: Tensor, weight_scale: f32) -> Tensor {
        let batch = x.dim(0);
        let channels = x.dim(1);
        let frequency = x.dim(2);
        let time = x.dim(3);
        assert_eq!(channels, self.dim, "frequency embedding channels");
        assert_eq!(
            frequency * self.dim,
            self.weight.len(),
            "frequency embedding length"
        );
        let factor = weight_scale * self.scale;
        for b in 0..batch {
            for c in 0..channels {
                for f in 0..frequency {
                    let add = factor * self.weight[f * self.dim + c];
                    let base = (b * channels + c) * frequency * time + f * time;
                    for value in &mut x.data[base..base + time] {
                        *value += add;
                    }
                }
            }
        }
        x
    }
}
