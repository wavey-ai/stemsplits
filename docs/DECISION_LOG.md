# Decision log

Why this repository exists, what it is made of, and the order it is being
built in. Newest decisions at the top of each section. Dates are when the
decision was made.

## 2026-11-29 — Aggressive WASM kernel pass and optional relaxed-SIMD

### Context

On Apple M4 in Node 26, a single 7.8 s segment at `b10d463` took 8.21 s
(RTF 1.05, 187.7 B instructions, 33.9 B cycles). V8 CPU profiling showed:

- 69.7% of samples in the GEMM (`kernel_4x16` + panel packing + f16 widening),
  including repacking `K`/`V` 42× per attention head and widening f16 weights
  with a 14-op NaN/Inf/subnormal check on every `b` pack;
- 14.3% in non-GEMM elementwise and layout loops (`im2col`, `conv_transpose`,
  `store_tile`, `group_norm`, `layer_norm`, `glu`, `softmax`, `gelu`, and
  `rustfft` scalar FFTs);
- 2,720 DConv calls falling through to unblocked/scalar edge paths for
  `n = 6, 12, 24` and repacking F32 weights every call.

### Decision: pre-packed weights, SIMD128 kernels across the whole pipeline, and spill-free `kernel_4x16`

- **Pre-packed weight matrices**: `Matrix::F16Packed` stores f16 weights in
  `[n/16, k, 16]` panel-major layout at load time (zero extra memory) with a
  load-time finiteness flag so `widen4_finite` replaces 14-op `widen4` with
  4 ops. `Matrix::F32Packed` pre-packs small F32 DConv weights into full
  `[k, 16]` panels plus a 4-aligned tail panel, eliminating runtime `b`
  packing and routing `n % 16 != 0` through `kernel_4x_partial` instead of
  scalar `dot`.
- **Spill-free `kernel_4x16`**: marked `#[inline(never)]` with column-outer
  unroll×2 (`16` accumulators + `8` broadcasts + `2` panel vectors = `26`
  live `v128` registers), eliminating V8 TurboFan ARM64 NEON stack spills
  while halving loop interrupt checks. `pack_a4` uses SIMD128 4×4 transposes;
  `NC` increases from `512` to `1024`; `tail_rows_f16` / `tail_rows_f32`
  eliminate `WIDE` allocation for `m % 4 != 0`.
- **Attention & softmax**: `pack_k_transposed_16` and `pack_v_16` pre-pack
  `K` and `V` once per head into `gemm_f32_prepacked` (eliminating
  `keys_transposed` and 42× repacking). `softmax_rows` uses L1-friendly
  single-row SIMD128 `row_max_simd` + `exp4_nonpos` + reciprocal multiply.
- **Convolutions, norms, GLU, GELU, STFT**: vectorized `exp_in_place`,
  `glu`, fused `add_scaled_glu` (no intermediate tensor in DConv),
  `group_norm` / `layer_norm` / `group_norm_sequence` (4× `f64x2` lanes),
  4×4 SIMD `transpose_ch_to_pos` and `store_tile`, branchless interior
  `im2col_1d` / `im2col_2d`, SIMD `conv_transpose1d_by` /
  `conv_transpose2d_by`, reusable `SMALL_CONV1D` scratch for DConv, 2× ILP
  `erf4_small_pair` in `gelu_in_place`, hoisted trig in `sin_embedding_*`,
  `upsample_owned` (eliminating a 5.5 MB clone), and `rustfft`'s `wasm_simd`
  feature with precomputed inverse STFT weights and SIMD overlap-add.
- **Optional `+relaxed-simd` build with Safari fallback**: `madd(a, b, acc)`
  uses `f32x4_relaxed_madd` under `target_feature = "relaxed-simd"` and
  separate `f32x4_add(acc, f32x4_mul(a, b))` under standard `+simd128`.
  `browser/local.mjs` adds `supportsRelaxedSimd()` (`WebAssembly.validate`
  on a 36-byte probe module) and an optional `relaxedWasmUrl` parameter on
  `splitSegmentsLocal`, automatically choosing hardware FMA on Chrome, Edge,
  and Firefox while keeping Safari/WebKit on the standard `+simd128` binary.

### Result

- **Standard `+simd128` (Safari-safe)**: 6.58 s/segment (RTF 0.84, **1.25×
  faster** than `b10d463`), −20.3% instructions, −19.9% cycles, 2.3× faster
  model load (0.056 s vs 0.131 s), WASM peak memory 247.1 MiB (vs 240.4 MiB),
  parity −120.9 dB (`1.61e-6` max diff) against single-thread native.
- **`+simd128,+relaxed-simd` (Chrome/Edge/Firefox/Node)**: 4.64 s/segment
  (RTF 0.59, **1.77× faster** than `b10d463` and **1.70× faster** than
  single-thread native C `kernels/gemm.c`), −37.0% instructions, −42.7%
  cycles (IPC 6.08), WASM peak memory 247.1 MiB, parity −121.0 dB (`1.73e-6`
  max diff) against native. See [`BENCHMARKS.md`](BENCHMARKS.md),
  "WASM kernel pass (2026-11-29)".

## 2026-10-20 — Speed of the WASM kernels

### Context

The browser package of BITNEEDLE was built from `cf999d0`. Of the aarch64
changes after it, only the softmax of four rows side by side also applies
to wasm32. A profile of a WASM segment gave 71% of the time to the GEMM.
The wasm32 kernel read all of `b` for each group of four rows, at a row
stride of `n` floats.

### Decision: cache-blocked GEMM in SIMD128

- The wasm32 kernel takes the cache blocks and the packing of the aarch64 C
  kernel. A panel of `b` is 256 rows by 16 columns, a block of `a` is 64
  rows, and 512 columns of `b` are packed at a time.
- The micro-kernel works on four rows by 16 columns. It broadcasts each
  value of `a` with a lane shuffle of the packed rows. A splat load of each
  value was slower in V8.
- Each output adds its products in `k` order from zero, with a separate
  multiply and add. The scalar loop does the same, so each block size and
  each edge path gives the same bits. The test
  `matmul_keeps_the_bits_of_the_wasm32_sums` checks each output for shapes
  that cross each block and each edge.
- `cargo test --target wasm32-wasip1` runs the tests in WASM, through the
  WASI of Node.

### Decision: GELU four values at a time in SIMD128

- GELU was the largest part of a WASM segment after the GEMM, with
  `libm::erff` for each value.
- `simd128_erf::erf4` computes each branch of `libm::erff`, and of the
  `libm::expf` that it calls, with the f32 operations of `neon_erf` in each
  lane. Each lane keeps the result of its own branch. The test
  `simd128_erf4_equals_libm_erff_for_every_finite_f32` checks each finite
  f32 in WASM.
- When each lane is below 1.25, `erf4` skips the branch of `erfc2`, with its
  two exponentials and three divisions.
- A SIMD128 `exp` of the same form took 2.10 ns for each value in V8,
  against 1.93 ns for the scalar `exp`. The softmax and the GLU keep the
  scalar `exp`.

### Result

- With the GEMM, a segment takes 0.735 of the CPU time of the build before,
  with 0.876 of the instructions, in Node on an M1. The GEMM alone runs two
  to four times as fast for the largest shapes of the model.
- With GELU, a segment takes 0.969 of the user time of the build before,
  with 0.950 of the instructions. The GELU pass alone is 1.39 to 1.57
  times as fast on normal inputs with a standard deviation of 1 and of 2.
- With all the changes of this date, a segment takes 0.711 of the user
  time of `b6eb249` in Node, and a split in WebKit takes 0.78 of its time.
- Five segments gave the output bits of `b6eb249` in WASM. The native
  kernels are the same as before. The measurements are in
  [`BENCHMARKS.md`](BENCHMARKS.md), "WASM memory".

## 2026-10-20 — Memory of a browser model worker

### Context

Each browser model worker had 681.1 MiB of WASM memory after one segment.
WASM memory does not shrink, so each worker kept this size for its life.
iPhone Safari ends a tab at about 1.2 to 1.5 GB, and the model worker of an
iPhone 13 mini stopped during its first segment. A count of live heap bytes
in the native build gave 450.2 MiB above the model at the peak of a segment.
That peak was in the frequency DConv of the last decoder layer.

### Decision: keep each activation once

- Each encoder output is the input of the next encoder and the skip of a
  decoder. The forward pass keeps one copy of it.
- GELU, GroupNorm, LayerNorm, GLU, the normalisation and the crops work in
  place. GLU writes its result over the first half of the channels, and the
  buffer then shrinks to that half.
- Each LayerScale residual adds `y * scale` to its input in place.
- The frequency branch runs the DConv on one frequency row at a time, in
  place. Each DConv operation treats each batch item alone, so the rows give
  the bits of the flattened batch.
- The 1x1 rewrite of an encoder writes its GLU over its input. The rewrite
  of a decoder stores each tile of its product as its GLU.
- Each GEMM call keeps its shape. The native output therefore keeps its bits
  for each thread count, as the WASM output does.

### Decision: widen one tensor at a time

- The f16 blob held 80 MiB, and its f32 copy held 160 MiB more, while the
  model took a third copy of each tensor. After the activation change, this
  load set the peak of the WASM memory.
- `Weights` keeps the blob as stored. `tensor` widens one tensor when the
  model asks for it, and the model takes that vector without a copy.
- `Separator::new` takes the `Uint8Array` of the weights. `Weights` reads
  each tensor from it with a reader, so the WASM memory holds one tensor of
  the blob at a time.
- f16 widens to the f32 of the same value, so the weights and the output
  bits stay the same.

### Decision: transfer a weights buffer to each worker

- `splitSegmentsLocal` sent each worker a structured clone of the one
  `model.weights` buffer. In WebKit, a split with four such workers kept
  1,088 MB in the WebContent process after the workers ended. Workers that
  get their own buffers as transfers free their memory when they end.
- Each worker now takes a copy of the buffer as a transfer, and the last
  worker takes the buffer itself. A phone, with one worker, makes no copy.
- Each worker detaches its buffer with `transfer(0)` once its model is
  built, so the browser frees it at once.

### Decision: keep the weight matrices f16 in WASM

- After the earlier changes, the f32 weights were 160 MiB of the 332 MiB of
  a worker.
- On wasm32, each matrix that the GEMM takes as `b` keeps its f16 bits: the
  Linear layers, the convolutions of the encoders and the decoders, the
  transposed convolutions and the channel convolutions.
- The GEMM widens 16 values at a time as it packs a panel of `b`. The
  SIMD128 widening gives the bits of `half::f16::to_f32`, and a test checks
  each of the 65,536 f16 values. Shapes outside the blocks widen all of `b`
  first.
- The DConv weights and the vectors stay f32. The frequency branch runs each
  DConv convolution once for each frequency row.
- The native build keeps f32 weights.

### Result

- The peak of live heap bytes above the model fell from 450.2 MiB to
  125.4 MiB. The peak is now in a transformer feed-forward, and the eight
  skips are 88.5 MiB of it.
- The WASM memory after five segments fell from 681.1 MiB to 335.2 MiB with
  the activation change, to 332.4 MiB with the load change, and to
  240.4 MiB with the f16 weight matrices. After the load, it is 90.4 MiB,
  against 334.1 MiB before.
- In WebKit, the WebContent process of a split with four workers peaked at
  1,048 MB, against 3,312 MB, and kept 43 MB after the split, against
  1,088 MB. With one worker, it peaked at 378 MB, against 961 MB. These
  figures include the speed changes of this date.
- Five segments gave the same output bits as before in WASM, and four of
  them are real music. The native build kept its output bits with one and
  two threads. The measurements are in [`BENCHMARKS.md`](BENCHMARKS.md),
  "WASM memory".

## 2026-10-02 — Cache-blocked GEMM on aarch64

### Context

On Graviton2, one segment took 64.7 s on one thread. The GEMM was 81% of
that time. The kernel read all of `b` for each group of four rows. A Linear
`b` of 1 to 4 MB is larger than the 1 MB L2 cache of Neoverse N1.

### Decision: block and pack the operands, and keep each sum

The aarch64 kernel packs a panel of `b` of 256 rows by 16 columns for L1
and a block of `a` of 64 rows for L2. It packs 512 columns of `b` at a time.
Between blocks of `k`, each partial sum goes to `out` and comes back
unchanged. Each output adds its products in `k` order, as before.

gcc builds `vmlaq_n_f32` as a separate multiply and add, and builds the
scalar tail as a fused multiply-add. The new kernel writes these operations
explicitly: `vmulq_laneq_f32` and `vaddq_f32` in the blocks of four rows by
four columns, and `fmaf` for the other outputs. `build.rs` sets
`-ffp-contract=off` on aarch64, so the compiler keeps this split. clang
fused `vmlaq_n_f32` on macOS, so a macOS build now gives the bits of the
Linux build.

### Result

One segment takes 32.0 s on one thread, and 34.5 s for two threads on one
core. The output bits are the same as before for one thread and for two
threads. `matmul_keeps_the_bits_of_the_aarch64_sums` checks the bits of
each output against the old kernel's arithmetic. The old kernel, built by
gcc, passes the same test. The measurements are in
[`BENCHMARKS.md`](BENCHMARKS.md), "Graviton2".

### Decision: `exp` and `erf` four values at a time, with the same bits

After the GEMM, the softmax `exp`, the GLU sigmoid and the GELU `erff` were
about 15% of a segment. Each is a scalar call for each value. On Linux,
`f32::exp` calls the glibc `expf`. GELU calls `libm::erff`.

`exp_in_place` copies the glibc `expf` arithmetic into NEON for Linux on
aarch64. It uses the same table, constants and fused multiply-adds. Values
outside the fast range of glibc go to `f32::exp`. `neon_erf::erf4` computes
each branch of `libm::erff` and `libm::expf` in each lane, and keeps the
branch of the lane. Rust does not contract f32 operations, so each lane has
the operations of the scalar code. Exhaustive tests check both functions.
A segment takes 29.9 s on one Graviton2 core after these changes. The softmax then sums four rows side by side, and GELU computes only the small-value branch when all four values are in it: 29.1 s.

## 2026-09-23 — Port HTDemucs to pure Rust, no ONNX at runtime

### Context

Wavey separates tracks on device with a Core ML HTDemucs package
(`StemSeparator.swift`). The question was whether the same work can
run on a server — the ECDC service already fans out ECDC encoding one independent
segment per Lambda invocation — and whether the seam can be shared so the
phone and the cloud cannot disagree.

The ECDC work (`the ECDC cloud-offload work`) set the shape: one
independent segment per invocation, fan out, concatenate. EnCodec's segments
are fixed-context, so they are byte-exact and order-free. HTDemucs is not: its
segment is the model's own inference unit and its output depends on the
overlap plan, so the plan is part of the format and must be pinned once.

### Decision: a separate private repo, `wavey-ai/stemsplits`

It owns everything stem-related: the STFT contract, the chunk plan, the
overlap-add seam, the model weights and inference, the segment API, and
deployment. This mirrors `wavey-ai/encodec-rs` (the ECDC codec) and
`wavey-ai/beatmaker` (the shared composition engine). Wavey calls it; it
does not keep a second copy of the seam.

### Decision: no ONNX at runtime

`encodec-rs` removed ONNX from the shipping path: it extracts weights and
drives its own C SIMD kernels, with a portable Rust reference beside them and
FP contraction pinned off (`-ffp-contract=off`) so backends agree. We follow
that rule. PyTorch and ONNX are **oracles for parity tests**, not runtime
dependencies. The plan is portable Rust first, then kernels for the hot ops.

### Decision: the STFT is a faithful port, quirks included

`stemsplits-stft` reproduces `StemSeparator.swift` exactly, because the Core
ML model was converted against it:

- forward is the true `rfft` of a periodic-Hann-windowed, reflect-padded
  signal, scaled by `1/sqrt(fft_size)`;
- the Nyquist bin is **dropped** (Demucs keeps `fft_size / 2` bins);
- the inverse is the true inverse DFT with Nyquist forced to zero;
- overlap-add accumulates the squared window over **every** inverse frame,
  including the two leading and two trailing zero frames that carry no audio.

The last one is not tidiness: it changes the normalisation at the edges.
The low forward-then-inverse reconstruction SNR (~34 dB at the shipped
geometry) is expected — it is Demucs' lossy pair, not a bug.

Parity is proven against a golden generated by `tools/oracle-stft/main.swift`,
a copy of the Swift/vDSP implementation. The Rust matches it to ~2e-7.

### Decision: the chunk plan and seam live here, pinned

`stemsplits-demucs` holds `StemKind`, the `ChunkPlan` (segment 343,980 frames,
overlap 0.25, stride 257,985) and the triangular overlap-add. Tests prove a
constant reconstructs across seams and, importantly, that **streaming flush
equals batch flush** — the property that makes streaming stems possible with
one-segment lookahead.

### The model

The on-device Core ML package is standard `htdemucs` (Demucs v4, checkpoint
`955717e8`), the MIT-licensed 4-stem hybrid transformer. The Core ML graph is
an ML Program with **f16** weights (`tencoder_0_conv_weight_to_fp16`), 104.6 MB
— the same model, smaller storage, not a different model. The PyTorch
checkpoint is therefore the correct source of weights and the oracle for
activations. The config is pinned in
`tools/reference/demucs_config.json`.

Shape: 48-channel convolutional encoder and decoder over both a spectrogram
branch (complex-as-channels, `cac=true`) and a waveform branch, joined by a
5-layer cross-domain transformer at 512 channels (`bottom_channels=512`).
41,984,456 parameters. `norm_starts=4` with `depth=4` means the encoder and
decoder layers carry **no** GroupNorm; the GroupNorms in the graph come from
DConv and the transformer's `norm_out`.

### The forward, exactly

1. `_spec`: reflect-pad by `hop/2*3`, STFT (normalized), drop Nyquist, take
   `le = ceil(length/hop)` frames. Our `stemsplits-stft` reproduces this.
2. Normalise the CaC magnitude per sample (mean/std over channels, freq, time)
   and the waveform per sample (mean/std over channels, time). This
   normalisation is **inside** the Core ML graph, so the Rust must do it too.
3. Encoder: 4 freq layers (Fr 2048→512→128→32→8) and 4 time layers. A
   frequency embedding is added after layer 0.
4. Upsample both branches 384→512, run the cross-transformer: layers 0,2,4 are
   self-attention on each branch, layers 1,3 cross-attend (freq queries time,
   time queries the pre-update freq). Then downsample back 512→384.
5. Decoder: 4 freq layers and 4 time layers with skip connections.
6. Output the freq branch as 16 channels (4 stems × 2 audio channels ×
   real/imag) and the time branch as 8 channels (4 stems × 2 channels), both
   denormalised. The caller does `time + iSTFT(freq) * sqrt(fft_size)`.

### Decision: build the port layer by layer, against dumped activations

`tools/reference/reference_stems.py` runs the reference on the fixed
deterministic segment and dumps the stems and activations:

```
stems                  (1, 4, 2, 343980)
encoder.0              (1, 48, 512, 336)
encoder.1              (1, 96, 128, 336)
encoder.2              (1, 192, 32, 336)
encoder.3              (1, 384, 8, 336)
channel_upsampler      (1, 512, 2688)
channel_upsampler_t    (1, 512, 1344)
```

Each Rust module is checked against the matching activation before the next is
started, in this order:

1. encoder stack — conv2d/conv1d, GroupNorm, GELU, GLU, DConv, frequency
   embedding;
2. cross-transformer — linear, LayerNorm, multi-head attention, `norm_out`,
   sinusoidal positional embeddings (2D for freq, 1D for time), LayerScale;
3. decoder — conv_transpose2d, skips, final CaC reshape;
4. the full segment: stems in, compared to the reference stems per stem.

Parity is tolerance-based, not byte-exact: the device runs f16, the reference
runs f32, and our Rust starts in f32. The first meaningful number is the
arm64 CPU real-time factor for one 7.8-second segment — that decides whether
cloud stems beat the phone (see `bench/README.md`).

### Status

Done: STFT contract, seam, weight bundle and loader, reference harness, and
the full encoder stack in both branches.

The Rust encoder matches the reference to ~2e-6 relative:

```
encoder.0            5.9e-7
encoder.0 + freq_emb 4.9e-7
encoder.3            1.9e-6
tencoder.0           3.3e-7
tencoder.3           1.5e-6
```

`crates/stemsplits-htdemucs` holds `tensor`, `ops` (conv1d/conv2d, GroupNorm,
LayerNorm, Linear, GELU, GLU, LayerScale), `dconv`, and `encoder`. The
activation tests are ignored by default (they need the 168 MB export) and run
with `cargo test --release -p stemsplits-htdemucs -- --ignored --nocapture`.

The cross-transformer also matches:

```
crosstransformer.x  2.2e-6
crosstransformer.t  2.6e-6
```

`transformer.rs` holds the 2D/1D sinusoidal positional embeddings, multi-head
attention (self on layers 0/2/4, cross on 1/3), LayerNorm, LayerScale
(channel-last) and the `MyGroupNorm` `norm_out`.

The decoder and the full pass also match:

```
decoder.0           1.9e-6
tdecoder.0          1.0e-6
stems (end to end)  3.1e-6
```

`decoder.rs` adds `conv_transpose1d/2d`, the skip add, the rewrite GLU, the
DConv residual and the frequency/time crops. `model.rs` assembles the whole
pass and does the per-sample mean/std normalisation the Core ML graph bakes
in. The end-to-end test feeds the raw CaC magnitude and waveform, runs the
model, and reconstructs stems with `stemsplits-stft`, matching PyTorch.

### The baseline: ONNX Runtime, PyTorch, and the naive Rust port

`tools/reference/export_onnx.py` exports the same I/O contract (mag +
waveform in, freq/time out) to ONNX; `bench_onnx.py` measures it and checks
it against PyTorch. `cargo run --release -p stemsplits-htdemucs --bin bench`
times the Rust port. One 7.8 s segment, on this machine:

| implementation | threads | s/segment | RTF | artifact |
| --- | ---: | ---: | ---: | ---: |
| Rust, naive scalar | 1 | 343 | 44.0 | 987 KB binary |
| ONNX Runtime | 1 | 20.4 | 2.61 | 174.3 MB onnx + 58.4 MB lib |
| ONNX Runtime | 8 | 8.79 | 1.13 | |
| PyTorch CPU | 8 | 8.49 | 1.09 | |

Accuracy against PyTorch, on the same input:

| implementation | freq_output | time_output |
| --- | ---: | ---: |
| Rust port | (end to end) 3.1e-6 | |
| ONNX Runtime | 5.6e-4 | 5.0e-5 |

Two things follow.

**Smaller: yes.** The Rust artifact is a 987 KB binary with no ONNX Runtime
(58.4 MB here, ~15–20 MB for the shared library alone). The f32 weights are
168 MB either way, so the honest total is 987 KB + weights against 174.3 MB +
58.4 MB. An f16 bundle halves our weights, matching the device.

**Faster: no, not yet.** We are 17× slower than ONNX Runtime on one thread
and 40× slower than the 8-thread run. Nothing is SIMD, nothing is threaded,
and the attention materialises its score matrix. The port is also *more*
accurate than the ONNX export relative to PyTorch (3e-6 against 5.6e-4),
which suggests the export is folding constants more aggressively.

**The larger finding stands.** EnCodec's ECDC runs at RTF 0.04 on Lambda
because its kernel is small and hand-optimised. HTDemucs is a ~42 M-parameter
transformer; even optimised CPU implementations land near RTF ~1 on many
cores. Cloud stem separation is **not** obviously the same win as cloud ECDC,
and streaming stems inherits that cost. The bench exists to make this
measurable before more is built on the assumption.

### The kernel pass: single-threaded, to RTF 1.6

Threading is deferred: a Lambda at 1769 MB gets a single vCPU, so it would
only pay on a larger function. The work went into the single-threaded
kernels instead, each step measured with `bench`:

| change | RTF |
| --- | ---: |
| naive scalar | 44.0 |
| blocked matmul, four independent accumulation chains | 20.7 |
| conv2d as im2col + matmul (the decoder's 3x3 rewrites were ~28 GFLOP of serial accumulation) | 13.9 |
| conv_transpose1d/2d as matmul + scatter | 7.65 |
| `Linear` transposes its weight so the matmul's inner loop is the vectorisable one | 3.28 |
| C NEON micro-kernel, four rows × one vector, k innermost | 2.26 |
| micro-kernel widened to eight columns with `vmlaq_n_f32` | **1.61** |

The lesson repeated from `encodec-rs`: **the Rust scalar loop does not
vectorise.** A reduction cannot be reassociated without changing the result,
and the compiler will not do it, so neither blocking nor `target-cpu=native`
helped until the SIMD was explicit. The C kernel (`kernels/gemm.c`) is
compiled by `build.rs` with AVX2/FMA on x86 and NEON on aarch64; its
per-output accumulation order is unchanged, so only FMA contraction moves the
result, inside the parity tolerance (stems stay at 2.99e-6 against PyTorch).

At RTF 1.61 the port is now faster than ONNX Runtime on one thread (2.61) and
close to ONNX Runtime on eight (1.13) and PyTorch on eight (1.09), while
single-threaded. The artifact remains a ~1 MB binary with no ONNX Runtime.

Next: the arm64/Graviton measurement that decides cloud versus phone, then
f16 weights, then threading (only if a multi-vCPU function is chosen).
