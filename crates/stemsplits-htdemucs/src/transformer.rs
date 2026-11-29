//! `CrossTransformerEncoder` from `demucs/transformer.py`.
//!
//! Five layers on each branch. Even layers self-attend; odd layers
//! cross-attend, the frequency branch querying the time branch and the time
//! branch querying the *pre-update* frequency branch. The frequency branch
//! carries a 2D (frequency × time) sinusoidal positional embedding, the time
//! branch a 1D one.
//!
//! Sequences are `[B, T, C]` here, matching `batch_first = True`.

use anyhow::{Context, Result};

use crate::ops::{add_scaled_last, gelu, group_norm_sequence, layer_norm, load_matrix, Linear};
use crate::tensor::Tensor;
use stemsplits_model::Weights;

const LAYER_NORM_EPS: f32 = 1e-5;
const NORM_OUT_EPS: f32 = 1e-5;

struct AttentionWeights {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
}

struct FeedForward {
    linear1: Linear,
    linear2: Linear,
}

struct Norms {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct ClassicLayer {
    norm1: Norms,
    norm2: Norms,
    norm_out: Norms,
    gamma1: Vec<f32>,
    gamma2: Vec<f32>,
    attention: AttentionWeights,
    feed_forward: FeedForward,
}

struct CrossLayer {
    norm1: Norms,
    norm2: Norms,
    norm3: Norms,
    norm_out: Norms,
    gamma1: Vec<f32>,
    gamma2: Vec<f32>,
    attention: AttentionWeights,
    feed_forward: FeedForward,
}

enum Layer {
    Classic(ClassicLayer),
    Cross(CrossLayer),
}

impl Layer {
    fn forward(&self, x: Tensor, other: Option<&Tensor>, heads: usize) -> Tensor {
        match self {
            Layer::Classic(layer) => layer.forward(x, heads),
            Layer::Cross(layer) => {
                layer.forward(x, other.expect("cross layer needs its pair"), heads)
            }
        }
    }
}

impl ClassicLayer {
    fn forward(&self, mut x: Tensor, heads: usize) -> Tensor {
        let normed = layer_norm(
            x.clone(),
            &self.norm1.weight,
            &self.norm1.bias,
            LAYER_NORM_EPS,
        );
        let attended = attention(normed, None, &self.attention, heads);
        add_scaled_last(&mut x, &attended, &self.gamma1);
        drop(attended);

        let normed = layer_norm(
            x.clone(),
            &self.norm2.weight,
            &self.norm2.bias,
            LAYER_NORM_EPS,
        );
        let forwarded = feed_forward(normed, &self.feed_forward);
        add_scaled_last(&mut x, &forwarded, &self.gamma2);
        drop(forwarded);
        group_norm_sequence(x, &self.norm_out.weight, &self.norm_out.bias, NORM_OUT_EPS)
    }
}

impl CrossLayer {
    fn forward(&self, mut q: Tensor, k: &Tensor, heads: usize) -> Tensor {
        let query = layer_norm(
            q.clone(),
            &self.norm1.weight,
            &self.norm1.bias,
            LAYER_NORM_EPS,
        );
        let key = layer_norm(
            k.clone(),
            &self.norm2.weight,
            &self.norm2.bias,
            LAYER_NORM_EPS,
        );
        let attended = attention(query, Some(key), &self.attention, heads);
        add_scaled_last(&mut q, &attended, &self.gamma1);
        drop(attended);

        let normed = layer_norm(
            q.clone(),
            &self.norm3.weight,
            &self.norm3.bias,
            LAYER_NORM_EPS,
        );
        let forwarded = feed_forward(normed, &self.feed_forward);
        add_scaled_last(&mut q, &forwarded, &self.gamma2);
        drop(forwarded);
        group_norm_sequence(q, &self.norm_out.weight, &self.norm_out.bias, NORM_OUT_EPS)
    }
}

pub struct CrossTransformer {
    dim: usize,
    heads: usize,
    max_period: f32,
    weight_pos_embed: f32,
    norm_in: Norms,
    norm_in_t: Norms,
    layers: Vec<Layer>,
    layers_t: Vec<Layer>,
}

fn load(weights: &Weights, name: &str) -> Result<Vec<f32>> {
    weights
        .tensor(name)
        .with_context(|| format!("missing weight {name}"))
        .map(|tensor| tensor.data().to_vec())
}

fn load_norms(weights: &Weights, prefix: &str) -> Result<Norms> {
    Ok(Norms {
        weight: load(weights, &format!("{prefix}.weight"))?,
        bias: load(weights, &format!("{prefix}.bias"))?,
    })
}

fn load_attention(weights: &Weights, prefix: &str) -> Result<AttentionWeights> {
    let name = format!("{prefix}.in_proj_weight");
    let weight = load_matrix(weights, &name).with_context(|| format!("missing weight {name}"))?;
    let bias = load(weights, &format!("{prefix}.in_proj_bias"))?;
    assert_eq!(bias.len() % 3, 0, "attention projection shape");
    let dim = bias.len() / 3;
    let weight = weight.as_ref();
    assert_eq!(weight.len(), 3 * dim * dim, "attention projection weight");
    let projection = |offset: usize| {
        Linear::new(
            weight.slice(offset * dim * dim..(offset + 1) * dim * dim),
            bias[offset * dim..(offset + 1) * dim].to_vec(),
        )
    };
    Ok(AttentionWeights {
        query: projection(0),
        key: projection(1),
        value: projection(2),
        output: load_linear(weights, &format!("{prefix}.out_proj"))?,
    })
}

fn load_linear(weights: &Weights, prefix: &str) -> Result<Linear> {
    let name = format!("{prefix}.weight");
    let weight = load_matrix(weights, &name).with_context(|| format!("missing weight {name}"))?;
    Ok(Linear::new(
        weight.as_ref(),
        load(weights, &format!("{prefix}.bias"))?,
    ))
}

fn load_feed_forward(weights: &Weights, prefix: &str) -> Result<FeedForward> {
    Ok(FeedForward {
        linear1: load_linear(weights, &format!("{prefix}.linear1"))?,
        linear2: load_linear(weights, &format!("{prefix}.linear2"))?,
    })
}

impl CrossTransformer {
    pub fn load(
        weights: &Weights,
        prefix: &str,
        heads: usize,
        max_period: f32,
        weight_pos_embed: f32,
    ) -> Result<Self> {
        let dim = weights
            .tensor(&format!("{prefix}.norm_in.weight"))
            .context("missing transformer norm_in")?
            .shape()[0];
        let mut layers = Vec::new();
        let mut layers_t = Vec::new();
        for index in 0..5 {
            let classic = index % 2 == 0;
            layers.push(load_layer(
                weights,
                &format!("{prefix}.layers.{index}"),
                classic,
            )?);
            layers_t.push(load_layer(
                weights,
                &format!("{prefix}.layers_t.{index}"),
                classic,
            )?);
        }
        Ok(Self {
            dim,
            heads,
            max_period,
            weight_pos_embed,
            norm_in: load_norms(weights, &format!("{prefix}.norm_in"))?,
            norm_in_t: load_norms(weights, &format!("{prefix}.norm_in_t"))?,
            layers,
            layers_t,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// `x` is `[B, C, Fr, T1]`, `xt` is `[B, C, T2]`; returns the same shapes.
    pub fn forward(&self, x: Tensor, xt: Tensor) -> (Tensor, Tensor) {
        let batch = x.dim(0);
        let frequency = x.dim(2);
        let time = x.dim(3);
        let time_t = xt.dim(2);

        let mut x_tokens = arrange_freq(&x);
        drop(x);
        x_tokens = layer_norm(
            x_tokens,
            &self.norm_in.weight,
            &self.norm_in.bias,
            LAYER_NORM_EPS,
        );
        let pos_2d = sin_embedding_2d(self.dim, frequency, time, self.max_period);
        add_scaled_in_place(&mut x_tokens, &pos_2d, self.weight_pos_embed);
        drop(pos_2d);

        let mut xt_tokens = arrange_time(&xt);
        drop(xt);
        xt_tokens = layer_norm(
            xt_tokens,
            &self.norm_in_t.weight,
            &self.norm_in_t.bias,
            LAYER_NORM_EPS,
        );
        let pos_1d = sin_embedding_1d(time_t, self.dim, self.max_period);
        add_scaled_in_place(&mut xt_tokens, &pos_1d, self.weight_pos_embed);
        drop(pos_1d);

        for (index, layer) in self.layers.iter().enumerate() {
            let layer_t = &self.layers_t[index];
            match layer {
                Layer::Classic(_) => {
                    x_tokens = layer.forward(x_tokens, None, self.heads);
                    xt_tokens = layer_t.forward(xt_tokens, None, self.heads);
                }
                Layer::Cross(_) => {
                    // Each branch attends to the other branch as it was before
                    // this layer. The time branch is the smaller copy.
                    let previous_t = xt_tokens.clone();
                    xt_tokens = layer_t.forward(xt_tokens, Some(&x_tokens), self.heads);
                    x_tokens = layer.forward(x_tokens, Some(&previous_t), self.heads);
                }
            }
        }

        let x_out = unarrange_freq(&x_tokens, batch, self.dim, frequency, time);
        drop(x_tokens);
        let xt_out = unarrange_time(&xt_tokens, batch, self.dim, time_t);
        (x_out, xt_out)
    }
}

fn load_layer(weights: &Weights, prefix: &str, classic: bool) -> Result<Layer> {
    let feed_forward = load_feed_forward(weights, prefix)?;
    let gamma1 = load(weights, &format!("{prefix}.gamma_1.scale"))?;
    let gamma2 = load(weights, &format!("{prefix}.gamma_2.scale"))?;
    if classic {
        Ok(Layer::Classic(ClassicLayer {
            norm1: load_norms(weights, &format!("{prefix}.norm1"))?,
            norm2: load_norms(weights, &format!("{prefix}.norm2"))?,
            norm_out: load_norms(weights, &format!("{prefix}.norm_out"))?,
            gamma1,
            gamma2,
            attention: load_attention(weights, &format!("{prefix}.self_attn"))?,
            feed_forward,
        }))
    } else {
        Ok(Layer::Cross(CrossLayer {
            norm1: load_norms(weights, &format!("{prefix}.norm1"))?,
            norm2: load_norms(weights, &format!("{prefix}.norm2"))?,
            norm3: load_norms(weights, &format!("{prefix}.norm3"))?,
            norm_out: load_norms(weights, &format!("{prefix}.norm_out"))?,
            gamma1,
            gamma2,
            attention: load_attention(weights, &format!("{prefix}.cross_attn"))?,
            feed_forward,
        }))
    }
}

/// `nn.MultiheadAttention` with `batch_first = True`, `need_weights = False`.
/// The keys and values come from `kv`, or from `q` for self-attention.
fn attention(q: Tensor, kv: Option<Tensor>, weights: &AttentionWeights, heads: usize) -> Tensor {
    let batch = q.dim(0);
    let dim = q.dim(2);
    let queries = q.dim(1);
    let source = kv.as_ref().unwrap_or(&q);
    let keys = source.dim(1);
    let head_dim = dim / heads;
    let scale = 1.0 / (head_dim as f32).sqrt();

    // Head-major, so each head's queries and keys are contiguous.
    let k_proj = to_heads(&weights.key.forward(source).data, batch, keys, dim, heads);
    let v_proj = to_heads(&weights.value.forward(source).data, batch, keys, dim, heads);
    drop(kv);
    let mut q_proj = to_heads(&weights.query.forward(&q).data, batch, queries, dim, heads);
    drop(q);
    // The reference scales the queries once: `q / sqrt(head_dim)`.
    for value in q_proj.iter_mut() {
        *value *= scale;
    }

    let mut head_output = vec![0.0f32; batch * heads * queries * head_dim];
    // Multiples of four preserve the GEMM row groups and scalar remainder.
    const QUERY_TILE: usize = 64;
    let mut scores = vec![0.0f32; queries.min(QUERY_TILE) * keys];
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let use_prepacked =
        queries.is_multiple_of(4) && keys.is_multiple_of(16) && head_dim.is_multiple_of(16);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let mut k_packed = if use_prepacked {
        vec![0.0f32; head_dim * keys]
    } else {
        Vec::new()
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let mut v_packed = if use_prepacked {
        vec![0.0f32; keys * head_dim]
    } else {
        Vec::new()
    };
    let mut keys_transposed = {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if use_prepacked {
            Vec::new()
        } else {
            vec![0.0f32; head_dim * keys]
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        vec![0.0f32; head_dim * keys]
    };
    for head in 0..batch * heads {
        let q_head = &q_proj[head * queries * head_dim..(head + 1) * queries * head_dim];
        let k_head = &k_proj[head * keys * head_dim..(head + 1) * keys * head_dim];
        let v_head = &v_proj[head * keys * head_dim..(head + 1) * keys * head_dim];
        let out = &mut head_output[head * queries * head_dim..(head + 1) * queries * head_dim];

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if use_prepacked {
            pack_k_transposed_16(k_head, &mut k_packed, keys, head_dim);
            pack_v_16(v_head, &mut v_packed, keys, head_dim);
            attention_head_prepacked(
                q_head,
                &k_packed,
                &v_packed,
                out,
                &mut scores,
                keys,
                head_dim,
            );
            continue;
        }

        // Transpose the keys so the scores matmul is the vectorisable form.
        for key in 0..keys {
            for d in 0..head_dim {
                keys_transposed[d * keys + key] = k_head[key * head_dim + d];
            }
        }
        attention_head(
            q_head,
            &keys_transposed,
            v_head,
            out,
            &mut scores,
            keys,
            head_dim,
        );
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    drop((k_packed, v_packed));
    drop((q_proj, k_proj, v_proj, scores, keys_transposed));

    let merged = from_heads(&head_output, batch, heads, queries, head_dim);
    drop(head_output);
    let attended = Tensor::new(vec![batch, queries, dim], merged);
    weights.output.forward(&attended)
}

/// Packs `k_head` `[keys, head_dim]` directly into transposed `[keys / 16, head_dim, 16]`
/// panels for `gemm_f32_prepacked`, using 4x4 SIMD transposes.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn pack_k_transposed_16(k_head: &[f32], k_packed: &mut [f32], keys: usize, head_dim: usize) {
    use core::arch::wasm32::*;
    let panels = keys / 16;
    // SAFETY: keys % 16 == 0, head_dim % 16 == 0, and buffer sizes match.
    unsafe {
        let src_base = k_head.as_ptr();
        let dst_base = k_packed.as_mut_ptr();
        for q in 0..panels {
            let panel_dst = dst_base.add(q * head_dim * 16);
            for grp in 0..4 {
                let k0 = src_base.add((q * 16 + grp * 4) * head_dim);
                let k1 = k0.add(head_dim);
                let k2 = k1.add(head_dim);
                let k3 = k2.add(head_dim);
                let mut d = 0;
                while d < head_dim {
                    let r0 = v128_load(k0.add(d) as *const v128);
                    let r1 = v128_load(k1.add(d) as *const v128);
                    let r2 = v128_load(k2.add(d) as *const v128);
                    let r3 = v128_load(k3.add(d) as *const v128);
                    let t0 = i32x4_shuffle::<0, 4, 1, 5>(r0, r1);
                    let t1 = i32x4_shuffle::<2, 6, 3, 7>(r0, r1);
                    let t2 = i32x4_shuffle::<0, 4, 1, 5>(r2, r3);
                    let t3 = i32x4_shuffle::<2, 6, 3, 7>(r2, r3);
                    let c0 = i32x4_shuffle::<0, 1, 4, 5>(t0, t2);
                    let c1 = i32x4_shuffle::<2, 3, 6, 7>(t0, t2);
                    let c2 = i32x4_shuffle::<0, 1, 4, 5>(t1, t3);
                    let c3 = i32x4_shuffle::<2, 3, 6, 7>(t1, t3);
                    v128_store(panel_dst.add(d * 16 + grp * 4) as *mut v128, c0);
                    v128_store(panel_dst.add((d + 1) * 16 + grp * 4) as *mut v128, c1);
                    v128_store(panel_dst.add((d + 2) * 16 + grp * 4) as *mut v128, c2);
                    v128_store(panel_dst.add((d + 3) * 16 + grp * 4) as *mut v128, c3);
                    d += 4;
                }
            }
        }
    }
}

/// Packs `v_head` `[keys, head_dim]` into `[head_dim / 16, keys, 16]` panels.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn pack_v_16(v_head: &[f32], v_packed: &mut [f32], keys: usize, head_dim: usize) {
    use core::arch::wasm32::*;
    let panels = head_dim / 16;
    // SAFETY: head_dim % 16 == 0 and buffer sizes match.
    unsafe {
        let src_base = v_head.as_ptr();
        let dst_base = v_packed.as_mut_ptr();
        for q in 0..panels {
            let mut src = src_base.add(q * 16);
            let mut dst = dst_base.add(q * keys * 16);
            for _ in 0..keys {
                v128_store(dst as *mut v128, v128_load(src as *const v128));
                v128_store(
                    dst.add(4) as *mut v128,
                    v128_load(src.add(4) as *const v128),
                );
                v128_store(
                    dst.add(8) as *mut v128,
                    v128_load(src.add(8) as *const v128),
                );
                v128_store(
                    dst.add(12) as *mut v128,
                    v128_load(src.add(12) as *const v128),
                );
                src = src.add(head_dim);
                dst = dst.add(16);
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn attention_head_prepacked(
    q: &[f32],
    k_packed: &[f32],
    v_packed: &[f32],
    out: &mut [f32],
    scores: &mut [f32],
    keys: usize,
    head_dim: usize,
) {
    let rows_per_tile = scores.len() / keys;
    for (query, output) in q
        .chunks(rows_per_tile * head_dim)
        .zip(out.chunks_mut(rows_per_tile * head_dim))
    {
        let rows = query.len() / head_dim;
        let scores = &mut scores[..rows * keys];
        // SAFETY: shapes are verified by `use_prepacked` and chunk lengths.
        unsafe {
            crate::matmul::simd128::gemm_f32_prepacked(
                query.as_ptr(),
                k_packed.as_ptr(),
                scores.as_mut_ptr(),
                rows,
                head_dim,
                keys,
            );
        }
        softmax_rows(scores, keys);
        // SAFETY: shapes are verified by `use_prepacked` and chunk lengths.
        unsafe {
            crate::matmul::simd128::gemm_f32_prepacked(
                scores.as_ptr(),
                v_packed.as_ptr(),
                output.as_mut_ptr(),
                rows,
                keys,
                head_dim,
            );
        }
    }
}

fn attention_head(
    q: &[f32],
    keys_transposed: &[f32],
    v: &[f32],
    out: &mut [f32],
    scores: &mut [f32],
    keys: usize,
    head_dim: usize,
) {
    let rows_per_tile = scores.len() / keys;
    for (query, output) in q
        .chunks(rows_per_tile * head_dim)
        .zip(out.chunks_mut(rows_per_tile * head_dim))
    {
        let rows = query.len() / head_dim;
        let scores = &mut scores[..rows * keys];
        crate::matmul::matmul(query, keys_transposed, scores, rows, head_dim, keys);
        softmax_rows(scores, keys);
        crate::matmul::matmul(scores, v, output, rows, keys, head_dim);
    }
}

/// Softmax of each row of `scores` in place. Each row subtracts its maximum,
/// exponentiates with SIMD128 `exp4_nonpos`, sums in 4 lanes, and multiplies
/// by `1 / sum`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn softmax_rows(scores: &mut [f32], keys: usize) {
    use core::arch::wasm32::*;
    for row in scores.chunks_mut(keys) {
        let max = row_max_simd(row);
        let mv = f32x4_splat(max);
        let mut s0 = f32x4_splat(0.0);
        let mut s1 = f32x4_splat(0.0);
        let mut i = 0;
        // SAFETY: loop bounds guarantee valid 128-bit accesses inside `row`.
        unsafe {
            let p = row.as_mut_ptr();
            while i + 8 <= keys {
                let e0 = crate::ops::exp4_nonpos(f32x4_sub(v128_load(p.add(i) as *const v128), mv));
                let e1 =
                    crate::ops::exp4_nonpos(f32x4_sub(v128_load(p.add(i + 4) as *const v128), mv));
                v128_store(p.add(i) as *mut v128, e0);
                v128_store(p.add(i + 4) as *mut v128, e1);
                s0 = f32x4_add(s0, e0);
                s1 = f32x4_add(s1, e1);
                i += 8;
            }
            if i + 4 <= keys {
                let e0 = crate::ops::exp4_nonpos(f32x4_sub(v128_load(p.add(i) as *const v128), mv));
                v128_store(p.add(i) as *mut v128, e0);
                s0 = f32x4_add(s0, e0);
                i += 4;
            }
        }
        let s = f32x4_add(s0, s1);
        let mut sum = (f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s))
            + (f32x4_extract_lane::<2>(s) + f32x4_extract_lane::<3>(s));
        while i < keys {
            let e = crate::ops::exp(row[i] - max);
            row[i] = e;
            sum += e;
            i += 1;
        }
        let inv = 1.0 / sum;
        let iv = f32x4_splat(inv);
        let mut j = 0;
        // SAFETY: loop bounds guarantee valid 128-bit accesses inside `row`.
        unsafe {
            let p = row.as_mut_ptr();
            while j + 8 <= keys {
                let v0 = v128_load(p.add(j) as *const v128);
                let v1 = v128_load(p.add(j + 4) as *const v128);
                v128_store(p.add(j) as *mut v128, f32x4_mul(v0, iv));
                v128_store(p.add(j + 4) as *mut v128, f32x4_mul(v1, iv));
                j += 8;
            }
            if j + 4 <= keys {
                let v0 = v128_load(p.add(j) as *const v128);
                v128_store(p.add(j) as *mut v128, f32x4_mul(v0, iv));
                j += 4;
            }
        }
        while j < keys {
            row[j] *= inv;
            j += 1;
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn row_max_simd(row: &[f32]) -> f32 {
    use core::arch::wasm32::*;
    let mut m0 = f32x4_splat(f32::MIN);
    let mut m1 = f32x4_splat(f32::MIN);
    let mut i = 0;
    let len = row.len();
    // SAFETY: bounds checked by loop conditions.
    unsafe {
        let p = row.as_ptr();
        while i + 8 <= len {
            m0 = f32x4_pmax(m0, v128_load(p.add(i) as *const v128));
            m1 = f32x4_pmax(m1, v128_load(p.add(i + 4) as *const v128));
            i += 8;
        }
        if i + 4 <= len {
            m0 = f32x4_pmax(m0, v128_load(p.add(i) as *const v128));
            i += 4;
        }
    }
    let m = f32x4_pmax(m0, m1);
    let mut max = f32x4_extract_lane::<0>(m)
        .max(f32x4_extract_lane::<1>(m))
        .max(f32x4_extract_lane::<2>(m))
        .max(f32x4_extract_lane::<3>(m));
    while i < len {
        max = max.max(row[i]);
        i += 1;
    }
    max
}

/// Softmax of each row of `scores` in place. Each row subtracts its
/// maximum, sums its exponentials in column order and divides by the sum.
/// Four rows run side by side, so the four sums do not wait on each other.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn softmax_rows(scores: &mut [f32], keys: usize) {
    let mut groups = scores.chunks_exact_mut(4 * keys);
    for group in &mut groups {
        let mut sums = [0.0f32; 4];
        for row in group.chunks_mut(keys) {
            shift_and_exp(row);
        }
        let (r0, rest) = group.split_at(keys);
        let (r1, rest) = rest.split_at(keys);
        let (r2, r3) = rest.split_at(keys);
        for i in 0..keys {
            sums[0] += r0[i];
            sums[1] += r1[i];
            sums[2] += r2[i];
            sums[3] += r3[i];
        }
        for (row, sum) in group.chunks_mut(keys).zip(sums) {
            for value in row.iter_mut() {
                *value /= sum;
            }
        }
    }
    for row in groups.into_remainder().chunks_mut(keys) {
        shift_and_exp(row);
        let mut sum = 0.0f32;
        for value in row.iter() {
            sum += *value;
        }
        for value in row.iter_mut() {
            *value /= sum;
        }
    }
}

/// `exp(value - maximum)` over a row. The maximum of a set does not depend
/// on the order of comparison, so it is taken over four lanes.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn shift_and_exp(row: &mut [f32]) {
    let mut lanes = [f32::MIN; 4];
    let mut chunks = row.chunks_exact(4);
    for chunk in &mut chunks {
        for lane in 0..4 {
            lanes[lane] = lanes[lane].max(chunk[lane]);
        }
    }
    let maximum = chunks
        .remainder()
        .iter()
        .copied()
        .fold(lanes.into_iter().fold(f32::MIN, f32::max), f32::max);
    for value in row.iter_mut() {
        *value -= maximum;
    }
    crate::ops::exp_in_place(row);
}

/// `[B, T, C]` -> `[B * H, T, D]`, head-major and contiguous.
fn to_heads(x: &[f32], batch: usize, time: usize, dim: usize, heads: usize) -> Vec<f32> {
    let head_dim = dim / heads;
    let mut output = vec![0.0f32; batch * heads * time * head_dim];
    for b in 0..batch {
        for head in 0..heads {
            for t in 0..time {
                let source = (b * time + t) * dim + head * head_dim;
                let destination = ((b * heads + head) * time + t) * head_dim;
                output[destination..destination + head_dim]
                    .copy_from_slice(&x[source..source + head_dim]);
            }
        }
    }
    output
}

/// `[B * H, T, D]` -> `[B, T, C]`.
fn from_heads(x: &[f32], batch: usize, heads: usize, time: usize, head_dim: usize) -> Vec<f32> {
    let dim = heads * head_dim;
    let mut output = vec![0.0f32; batch * time * dim];
    for b in 0..batch {
        for head in 0..heads {
            for t in 0..time {
                let source = ((b * heads + head) * time + t) * head_dim;
                let destination = (b * time + t) * dim + head * head_dim;
                output[destination..destination + head_dim]
                    .copy_from_slice(&x[source..source + head_dim]);
            }
        }
    }
    output
}

fn feed_forward(x: Tensor, ff: &FeedForward) -> Tensor {
    let hidden = ff.linear1.forward(&x);
    drop(x);
    let hidden = gelu(hidden);
    ff.linear2.forward(&hidden)
}

fn add_scaled_in_place(x: &mut Tensor, addend: &Tensor, scale: f32) {
    for (value, extra) in x.data.iter_mut().zip(&addend.data) {
        *value += scale * extra;
    }
}

/// `[B, C, Fr, T] -> [B, T * Fr, C]`, token index `t * Fr + fr`.
fn arrange_freq(x: &Tensor) -> Tensor {
    let batch = x.dim(0);
    let channels = x.dim(1);
    let frequency = x.dim(2);
    let time = x.dim(3);
    let mut output = Tensor::zeros(vec![batch, time * frequency, channels]);
    for b in 0..batch {
        for t in 0..time {
            for f in 0..frequency {
                let token = t * frequency + f;
                for c in 0..channels {
                    output.data[(b * time * frequency + token) * channels + c] =
                        x.data[((b * channels + c) * frequency + f) * time + t];
                }
            }
        }
    }
    output
}

fn unarrange_freq(
    tokens: &Tensor,
    batch: usize,
    channels: usize,
    frequency: usize,
    time: usize,
) -> Tensor {
    let mut output = Tensor::zeros(vec![batch, channels, frequency, time]);
    for b in 0..batch {
        for t in 0..time {
            for f in 0..frequency {
                let token = t * frequency + f;
                for c in 0..channels {
                    output.data[((b * channels + c) * frequency + f) * time + t] =
                        tokens.data[(b * time * frequency + token) * channels + c];
                }
            }
        }
    }
    output
}

/// `[B, C, T] -> [B, T, C]`.
fn arrange_time(x: &Tensor) -> Tensor {
    let batch = x.dim(0);
    let channels = x.dim(1);
    let time = x.dim(2);
    let mut output = Tensor::zeros(vec![batch, time, channels]);
    for b in 0..batch {
        for t in 0..time {
            for c in 0..channels {
                output.data[(b * time + t) * channels + c] = x.data[(b * channels + c) * time + t];
            }
        }
    }
    output
}

fn unarrange_time(tokens: &Tensor, batch: usize, channels: usize, time: usize) -> Tensor {
    let mut output = Tensor::zeros(vec![batch, channels, time]);
    for b in 0..batch {
        for t in 0..time {
            for c in 0..channels {
                output.data[(b * channels + c) * time + t] =
                    tokens.data[(b * time + t) * channels + c];
            }
        }
    }
    output
}

/// `create_sin_embedding`: `[T, 1, C]`, cosine half then sine half.
fn sin_embedding_1d(time: usize, dim: usize, max_period: f32) -> Tensor {
    let half = dim / 2;
    let denom: Vec<f32> = (0..half)
        .map(|i| max_period.powf(i as f32 / (half - 1) as f32))
        .collect();
    let mut output = Tensor::zeros(vec![1, time, dim]);
    for t in 0..time {
        let tf = t as f32;
        let row = &mut output.data[t * dim..(t + 1) * dim];
        for (i, &d) in denom.iter().enumerate() {
            let angle = tf / d;
            row[i] = angle.cos();
            row[half + i] = angle.sin();
        }
    }
    output
}

/// `create_2d_sin_embedding`: `[1, T1 * Fr, C]`, frequency half then height
/// half, as the reference's `b c fr t1 -> b (t1 fr) c`.
fn sin_embedding_2d(dim: usize, frequency: usize, time: usize, max_period: f32) -> Tensor {
    let half = dim / 2;
    let frequencies = half / 2;
    let log_period = max_period.ln() / half as f32;
    let div_term: Vec<f32> = (0..frequencies)
        .map(|i| (-((2 * i) as f32) * log_period).exp())
        .collect();

    let mut freq_half = vec![0.0f32; frequency * half];
    for f in 0..frequency {
        let ff = f as f32;
        let dst = &mut freq_half[f * half..(f + 1) * half];
        for (i, &term) in div_term.iter().enumerate() {
            let angle = ff * term;
            dst[2 * i] = angle.sin();
            dst[2 * i + 1] = angle.cos();
        }
    }

    let mut time_row = vec![0.0f32; half];
    let mut output = Tensor::zeros(vec![1, time * frequency, dim]);
    for t in 0..time {
        let tf = t as f32;
        for (i, &term) in div_term.iter().enumerate() {
            let angle = tf * term;
            time_row[2 * i] = angle.sin();
            time_row[2 * i + 1] = angle.cos();
        }
        for f in 0..frequency {
            let token = t * frequency + f;
            let dst = &mut output.data[token * dim..(token + 1) * dim];
            dst[..half].copy_from_slice(&time_row);
            dst[half..].copy_from_slice(&freq_half[f * half..(f + 1) * half]);
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::attention_head;

    fn values(count: usize, mut state: u32) -> Vec<f32> {
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / 16_777_216.0 - 0.5
            })
            .collect()
    }

    #[test]
    fn query_tiles_preserve_output_bits_at_tile_and_kernel_boundaries() {
        for queries in [1, 3, 4, 63, 64, 65, 67, 129] {
            for keys in [7, 19, 64] {
                for head_dim in [4, 16, 64] {
                    let q = values(queries * head_dim, 1);
                    let k = values(head_dim * keys, 2);
                    let v = values(keys * head_dim, 3);
                    let mut expected = vec![0.0; q.len()];
                    let mut actual = vec![0.0; q.len()];
                    attention_head(
                        &q,
                        &k,
                        &v,
                        &mut expected,
                        &mut vec![0.0; queries * keys],
                        keys,
                        head_dim,
                    );
                    attention_head(
                        &q,
                        &k,
                        &v,
                        &mut actual,
                        &mut vec![0.0; queries.min(64) * keys],
                        keys,
                        head_dim,
                    );
                    for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{queries}/{keys}/{head_dim} at {index}"
                        );
                    }
                }
            }
        }
    }
}
