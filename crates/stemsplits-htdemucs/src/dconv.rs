//! The DConv residual branch from `demucs/demucs.py`.
//!
//! Two dilated convolutions with GroupNorm(1) and GLU, each wrapped in a
//! LayerScale residual. It runs on `[N, C, T]`; the frequency branch runs it
//! on each frequency row, which is what the reference's flattening of the
//! frequency axis into the batch does.

use anyhow::{Context, Result};

use crate::ops::{add_scaled, gelu, glu, group_norm, ConvWeights};
use crate::tensor::Tensor;
use stemsplits_model::Weights;

const NORM_EPS: f32 = 1e-5;

struct DConvLayer {
    conv1: ConvWeights,
    norm1_weight: Vec<f32>,
    norm1_bias: Vec<f32>,
    conv2: ConvWeights,
    norm2_weight: Vec<f32>,
    norm2_bias: Vec<f32>,
    scale: Vec<f32>,
    dilation: usize,
}

pub struct DConv {
    layers: Vec<DConvLayer>,
}

fn load(weights: &Weights, name: &str) -> Result<Vec<f32>> {
    weights
        .tensor(name)
        .with_context(|| format!("missing weight {name}"))
        .map(|tensor| tensor.into_data())
}

/// The DConv weights stay f32 in each build: the frequency branch runs each
/// DConv convolution once for each frequency row, and f16 weights would
/// widen again for each row.
fn load_conv(weights: &Weights, prefix: &str) -> Result<ConvWeights> {
    Ok(ConvWeights::new(
        &load(weights, &format!("{prefix}.weight"))?,
        load(weights, &format!("{prefix}.bias"))?,
    ))
}

impl DConv {
    /// `prefix` is the module path, e.g. `encoder.0.dconv`.
    pub fn load(
        weights: &Weights,
        prefix: &str,
        channels: usize,
        compress: usize,
        depth: usize,
    ) -> Result<Self> {
        let hidden = channels / compress;
        let mut layers = Vec::with_capacity(depth);
        for index in 0..depth {
            let base = format!("{prefix}.layers.{index}");
            let layer = DConvLayer {
                conv1: load_conv(weights, &format!("{base}.0"))?,
                norm1_weight: load(weights, &format!("{base}.1.weight"))?,
                norm1_bias: load(weights, &format!("{base}.1.bias"))?,
                conv2: load_conv(weights, &format!("{base}.3"))?,
                norm2_weight: load(weights, &format!("{base}.4.weight"))?,
                norm2_bias: load(weights, &format!("{base}.4.bias"))?,
                scale: load(weights, &format!("{base}.6.scale"))?,
                dilation: 1 << index,
            };
            anyhow::ensure!(
                layer.conv1.out_channels() == hidden && layer.conv2.out_channels() == 2 * channels,
                "{base}: unexpected channel counts"
            );
            layers.push(layer);
        }
        Ok(Self { layers })
    }

    /// `x` is `[N, C, T]`. Each layer adds its residual to `x` in place.
    pub fn forward(&self, mut x: Tensor) -> Tensor {
        for layer in &self.layers {
            let residual = layer.residual(&x);
            add_scaled(&mut x, &residual, &layer.scale);
        }
        x
    }

    /// `y` is `[B, C, F, T]`. Runs the DConv on each frequency row `[C, T]`
    /// and writes the result back in place. This gives the bits of
    /// `y.permute(0, 2, 1, 3).reshape(-1, C, T)` through the DConv and back,
    /// because each operation of the DConv treats each batch item alone.
    pub fn forward_rows(&self, mut y: Tensor) -> Tensor {
        let (batch, channels, frequency, time) = (y.dim(0), y.dim(1), y.dim(2), y.dim(3));
        let mut row = Tensor::zeros(vec![1, channels, time]);
        for b in 0..batch {
            for f in 0..frequency {
                for c in 0..channels {
                    let source = ((b * channels + c) * frequency + f) * time;
                    row.data[c * time..(c + 1) * time]
                        .copy_from_slice(&y.data[source..source + time]);
                }
                row = self.forward(row);
                for c in 0..channels {
                    let destination = ((b * channels + c) * frequency + f) * time;
                    y.data[destination..destination + time]
                        .copy_from_slice(&row.data[c * time..(c + 1) * time]);
                }
            }
        }
        y
    }
}

impl DConvLayer {
    fn residual(&self, x: &Tensor) -> Tensor {
        // kernel 3, so `dilation * (kernel // 2)` is just the dilation.
        let padding = self.dilation;
        let y = self
            .conv1
            .conv1d(x, 3, 1, (padding, padding), self.dilation);
        let y = group_norm(y, 1, &self.norm1_weight, &self.norm1_bias, NORM_EPS);
        let y = gelu(y);
        let z = self.conv2.conv1d(&y, 1, 1, (0, 0), 1);
        drop(y);
        let z = group_norm(z, 1, &self.norm2_weight, &self.norm2_bias, NORM_EPS);
        glu(z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(count: usize, mut state: u32) -> Vec<f32> {
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    fn dconv(channels: usize, compress: usize, depth: usize) -> DConv {
        let hidden = channels / compress;
        let layers = (0..depth)
            .map(|index| {
                let seed = 100 * index as u32;
                DConvLayer {
                    conv1: ConvWeights::new(
                        &values(hidden * channels * 3, seed + 1),
                        values(hidden, seed + 2),
                    ),
                    norm1_weight: values(hidden, seed + 3),
                    norm1_bias: values(hidden, seed + 4),
                    conv2: ConvWeights::new(
                        &values(2 * channels * hidden, seed + 5),
                        values(2 * channels, seed + 6),
                    ),
                    norm2_weight: values(2 * channels, seed + 7),
                    norm2_bias: values(2 * channels, seed + 8),
                    scale: values(channels, seed + 9),
                    dilation: 1 << index,
                }
            })
            .collect();
        DConv { layers }
    }

    /// One row at a time against the reference's whole flattened batch.
    #[test]
    fn rows_give_the_bits_of_the_flattened_batch() {
        let (batch, channels, frequency, time) = (2, 16, 5, 64);
        let dconv = dconv(channels, 8, 2);
        let y = Tensor::new(
            vec![batch, channels, frequency, time],
            values(batch * channels * frequency * time, 42),
        );
        // `y.permute(0, 2, 1, 3).reshape(-1, C, T)`.
        let mut flat = Tensor::zeros(vec![batch * frequency, channels, time]);
        for b in 0..batch {
            for c in 0..channels {
                for f in 0..frequency {
                    for t in 0..time {
                        flat.data[((b * frequency + f) * channels + c) * time + t] =
                            y.data[((b * channels + c) * frequency + f) * time + t];
                    }
                }
            }
        }
        let flat = dconv.forward(flat);
        let rows = dconv.forward_rows(y);
        for b in 0..batch {
            for c in 0..channels {
                for f in 0..frequency {
                    for t in 0..time {
                        assert_eq!(
                            rows.data[((b * channels + c) * frequency + f) * time + t].to_bits(),
                            flat.data[((b * frequency + f) * channels + c) * time + t].to_bits(),
                        );
                    }
                }
            }
        }
    }
}
