//! `HDecLayer` from `demucs/hdemucs.py`.
//!
//! Add the skip, rewrite through a GLU, run the DConv residual, then a
//! transposed convolution. The frequency branch crops the padded frequency
//! axis symmetrically; the time branch crops to the encoder's length. GELU is
//! applied except in the final layer.

use anyhow::{Context, Result};

use crate::dconv::DConv;
use crate::matmul::Matrix;
use crate::ops::{
    add_in_place, conv_transpose1d_by, conv_transpose2d_by, gelu, load_matrix, ConvWeights,
};
use crate::tensor::Tensor;
use stemsplits_model::Weights;

pub struct DecLayer {
    freq: bool,
    last: bool,
    conv_tr_weight: Matrix,
    conv_tr_bias: Vec<f32>,
    dconv: DConv,
    rewrite: ConvWeights,
    pad: usize,
}

fn load(weights: &Weights, name: &str) -> Result<Vec<f32>> {
    weights
        .tensor(name)
        .with_context(|| format!("missing weight {name}"))
        .map(|tensor| tensor.into_data())
}

impl DecLayer {
    pub fn load(
        weights: &Weights,
        prefix: &str,
        freq: bool,
        last: bool,
        chin: usize,
        compress: usize,
        depth: usize,
    ) -> Result<Self> {
        let conv_tr_weight = load_matrix(weights, &format!("{prefix}.conv_tr.weight"))
            .with_context(|| format!("missing weight {prefix}.conv_tr.weight"))?;
        let conv_tr_cols = conv_tr_weight.as_ref().len() / chin;
        let conv_tr_weight = conv_tr_weight.pack_for_matmul(chin, conv_tr_cols);
        Ok(Self {
            freq,
            last,
            conv_tr_weight,
            conv_tr_bias: load(weights, &format!("{prefix}.conv_tr.bias"))?,
            dconv: DConv::load(weights, &format!("{prefix}.dconv"), chin, compress, depth)?,
            rewrite: ConvWeights::load(weights, &format!("{prefix}.rewrite"))?,
            pad: 2,
        })
    }

    /// `x` is the decoder input, `skip` the matching encoder output. `length`
    /// is the time branch's target; the frequency branch ignores it.
    pub fn forward(&self, mut x: Tensor, skip: Tensor, length: usize) -> Tensor {
        assert_eq!(x.shape, skip.shape, "decoder skip shape");
        add_in_place(&mut x, &skip);
        drop(skip);
        // The 3x3 or three-tap rewrite convolution and its GLU, `norm1`
        // being an identity.
        let y = if self.freq {
            self.rewrite.conv2d_glu(&x, (3, 3), (1, 1), (1, 1))
        } else {
            self.rewrite.conv1d_glu(&x, 3, 1, (1, 1), 1)
        };
        drop(x);

        let y = if self.freq {
            // The reference flattens frequency into the batch for the DConv.
            self.dconv.forward_rows(y)
        } else {
            self.dconv.forward(y)
        };

        let out_channels = self.conv_tr_bias.len();
        let z = if self.freq {
            let z = conv_transpose2d_by(
                &y,
                self.conv_tr_weight.as_ref(),
                &self.conv_tr_bias,
                out_channels,
                (8, 1),
                (4, 1),
            );
            drop(y);
            crop_frequency(z, self.pad)
        } else {
            let z = conv_transpose1d_by(
                &y,
                self.conv_tr_weight.as_ref(),
                &self.conv_tr_bias,
                out_channels,
                8,
                4,
            );
            drop(y);
            crop_time(z, self.pad, length)
        };
        if self.last {
            z
        } else {
            gelu(z)
        }
    }
}

/// Removes `pad` rows from each end of the frequency axis, in place. Each
/// row moves to an earlier position, so the rows move in order.
fn crop_frequency(mut x: Tensor, pad: usize) -> Tensor {
    let batch = x.dim(0);
    let channels = x.dim(1);
    let height = x.dim(2);
    let width = x.dim(3);
    let out_height = height - 2 * pad;
    for plane in 0..batch * channels {
        let source = (plane * height + pad) * width;
        let destination = plane * out_height * width;
        x.data
            .copy_within(source..source + out_height * width, destination);
    }
    x.data.truncate(batch * channels * out_height * width);
    x.data.shrink_to_fit();
    x.shape[2] = out_height;
    x
}

/// Keeps `length` positions of each channel from position `pad`, in place.
fn crop_time(mut x: Tensor, pad: usize, length: usize) -> Tensor {
    let batch = x.dim(0);
    let channels = x.dim(1);
    let time = x.dim(2);
    for plane in 0..batch * channels {
        let source = plane * time + pad;
        x.data.copy_within(source..source + length, plane * length);
    }
    x.data.truncate(batch * channels * length);
    x.data.shrink_to_fit();
    x.shape[2] = length;
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crops_in_place_keep_the_middle_of_each_plane() {
        let x = Tensor::new(vec![2, 3, 9, 4], (0..216).map(|v| v as f32).collect());
        let cropped = crop_frequency(x.clone(), 2);
        assert_eq!(cropped.shape, vec![2, 3, 5, 4]);
        for plane in 0..6 {
            for row in 0..5 {
                for w in 0..4 {
                    assert_eq!(
                        cropped.data[(plane * 5 + row) * 4 + w],
                        x.data[(plane * 9 + row + 2) * 4 + w]
                    );
                }
            }
        }
        let x = Tensor::new(vec![1, 3, 20], (0..60).map(|v| v as f32).collect());
        let cropped = crop_time(x.clone(), 2, 15);
        assert_eq!(cropped.shape, vec![1, 3, 15]);
        for plane in 0..3 {
            assert_eq!(
                &cropped.data[plane * 15..(plane + 1) * 15],
                &x.data[plane * 20 + 2..plane * 20 + 17]
            );
        }
    }
}
