# Benchmarks

One 7.8-second segment (343,980 frames) on an Apple Silicon machine. Lower RTF
is faster; the real-time factor is wall seconds per audio second.

## Against ONNX Runtime and PyTorch

| implementation | threads | s/segment | RTF | artifact |
| --- | ---: | ---: | ---: | ---: |
| Rust, naive scalar (first port) | 1 | 343 | 44.0 | ~1 MB binary |
| Rust, after the kernel pass | 1 | 12.6 | **1.61** | ~1 MB binary |
| ONNX Runtime | 1 | 20.4 | 2.61 | 174.3 MB onnx + 58.4 MB lib |
| ONNX Runtime | 8 | 8.79 | 1.13 | |
| PyTorch CPU | 8 | 8.49 | 1.09 | |

Accuracy against PyTorch on the same input:

| implementation | freq_output | time_output | stems (end to end) |
| --- | ---: | ---: | ---: |
| Rust port | | | **2.99e-6** |
| ONNX Runtime | 5.6e-4 | 5.0e-5 | |

The Rust port is currently the more accurate of the two against PyTorch; the
ONNX export folds constants more aggressively.

Artifact size: the Rust binary is ~1 MB and self-contained; ONNX Runtime adds
58.4 MB here as a Python extension (~15–20 MB for the bare shared library).
The f32 weights are 168 MB either way. The f16 bundle is 84 MB and gives
the same weights.

## The kernel pass

Each step was measured with `cargo run --release -p stemsplits-htdemucs --bin
bench`. The Rust scalar loop stays scalar: reassociating a reduction changes
the result, so the compiler preserves the accumulation order, and blocking
with `target-cpu=native` held performance steady until the SIMD was explicit.

| change | RTF |
| --- | ---: |
| naive scalar | 44.0 |
| blocked matmul, four independent accumulation chains | 20.7 |
| conv2d as im2col + matmul (the decoder's 3×3 rewrites were ~28 GFLOP of serial accumulation) | 13.9 |
| conv_transpose1d/2d as matmul + scatter | 7.65 |
| `Linear` transposes its weight so the matmul inner loop vectorises | 3.28 |
| C NEON micro-kernel, four rows × one vector, k innermost | 2.26 |
| micro-kernel widened to eight columns with `vmlaq_n_f32` | **1.61** |

The GEMM is `crates/stemsplits-htdemucs/kernels/gemm.c`, compiled by
`build.rs` with AVX2/FMA on x86 and NEON on aarch64. Its per-output
accumulation order is preserved, so FMA contraction alone moves the result,
inside the parity tolerance (stems stay at 2.99e-6). The approach mirrors
[encodec-rs](https://github.com/wavey-ai/encodec-rs).

## WASM

One 7.8 s segment on an Apple M-series Mac with 8 cores, in Node 26 with one
thread. The input is the seeded segment of the `segment` example.

| change | seconds | RTF |
| --- | ---: | ---: |
| native build, one thread | 9.25 | 1.19 |
| WASM SIMD128, one row by 16 columns | 25.7 | 3.29 |
| WASM SIMD128, four rows by 16 columns | 15.3 | 1.96 |
| polynomial `exp` in the softmax, `f32.nearest` rounding | 13.8 | 1.77 |

The WASM output is −121 dB from the native output. The largest sample
difference is 1.8e-6.

Model load in WASM took 9.7 s with the f32 bundle. SHA-256 in WASM used 9.5 s
of that time. With the f16 bundle and a WebCrypto digest, the load takes
0.33 s.

Workers in Node, two segments for each worker:

| workers | seconds per segment |
| ---: | ---: |
| 1 | 14.1 |
| 2 | 7.8 |
| 4 | 5.7 |
| 6 | 5.9 |

A 193 s track (33 segments) through `splitSegmentsLocal` with four workers:

| browser | seconds | RTF |
| --- | ---: | ---: |
| Chromium, headless | 173 | 0.90 |
| WebKit, headless | 183 | 0.95 |

The two browsers gave the same 16-bit stems, byte for byte. The sum of the
browser stems was −31.4 dB from the mix. The sum of the cloud stems for the
same mix, with Opus in both directions, was −17.6 dB from the mix.

## WASM kernel pass (2026-11-29)

Recorded 2026-11-29 on an Apple M4 Mac (10 cores), in Node v26.13.1 with one
thread, using the seeded 7.8 s segment of the `segment` example and the 84 MB
f16 weight bundle. Two interleaved A/B/C rounds measured back-to-back with
`/usr/bin/time -l`; variance between rounds was under 1%.

| build | load | s/segment | RTF | instructions | cycles | IPC | WASM peak | vs native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native C (`STEMSPLITS_THREADS=1`) | — | 7.87 s | 1.01 | — | — | — | — | reference |
| WASM baseline (`b10d463`, `+simd128`) | 0.131 s | 8.21 s | 1.05 | 187.69 B | 33.92 B | 5.53 | 240.4 MiB | 1.82e-6 (−121.4 dB) |
| WASM `+simd128` (Safari-safe) | 0.056 s | 6.58 s | **0.84** | 149.55 B (−20.3%) | 27.16 B (−19.9%) | 5.51 | 247.1 MiB | 1.61e-6 (−120.9 dB) |
| WASM `+simd128,+relaxed-simd` | 0.057 s | **4.64 s** | **0.59** | 118.17 B (−37.0%) | 19.45 B (−42.7%) | **6.08** | 247.1 MiB | 1.73e-6 (−121.0 dB) |

- Standard `+simd128` is **1.25× faster** than `b10d463` (crossing below real
  time on a single core) and stays compatible with Safari/WebKit.
- `+simd128,+relaxed-simd` is **1.77× faster** than `b10d463` and **1.70×
  faster** than single-thread native C `kernels/gemm.c` (`-ffp-contract=off`),
  selected automatically by `supportsRelaxedSimd()` in `browser/local.mjs`
  when `relaxedWasmUrl` is supplied.
- Model load drops from 0.131 s to 0.056 s (**2.3× faster**), while WASM
  linear memory after load stays 90.4 MiB and peak memory after a segment is
  247.1 MiB (+6.7 MiB vs 240.4 MiB).
- `.wasm` binary size (`wasm-opt -O`): 662 KB (`b10d463`) → 921 KB (both
  final builds, with `rustfft`'s `wasm_simd` feature enabled).

## WASM memory

Recorded 2026-10-20 on an Apple M1 Mac with 8 cores, in Node 26. Other jobs
held the load average of the machine between 60 and 200 during these runs.
The inputs are the seeded segment of the `segment` example and four 7.8 s
segments of real music, decoded from 44.1 kHz MP3 with ffmpeg.

`memory_bytes()` gives the size of the WASM memory. WASM memory does not
shrink, so the size after a segment is the peak of the load and of each
segment before it. The native figure is the peak of live heap bytes above
the model during one segment, from a counting allocator, with one thread.

| build | after the load | after five segments | native, above the model |
| --- | ---: | ---: | ---: |
| `b6eb249` | 334.1 MiB | 681.1 MiB | 450.2 MiB |
| each activation kept once | 335.2 MiB | 335.2 MiB | 125.4 MiB |
| each tensor widened alone | 169.3 MiB | 332.4 MiB | 125.4 MiB |
| f16 weight matrices in WASM | 90.4 MiB | 240.4 MiB | 125.4 MiB |

- Each change gave the output bits of `b6eb249` for the five segments in
  WASM. The native build kept its output bits with one and two threads: for
  the five segments with the activation change, and for one or two of them
  with each other change that reaches the native build.
- After the load, the native build has 244.5 MiB of live heap at its peak,
  against 324.6 MiB before.
- A counting allocator in WASM gave 288.2 MiB live at the peak of a segment
  in 332.4 MiB of memory after the load change, and 213.4 MiB live in
  240.4 MiB of memory with the f16 weight matrices.
- The WASM output is −119.6 to −122.2 dB from the native output for the five
  segments. The largest sample difference is 3.0e-6.

Speed, with A and B in turn and one Node process for each run of three or
five segments. Instructions retired, cycles and user time come from
`/usr/bin/time -l`. Each ratio is the change over the build before it, and a
ratio below 1 is a gain. The load change keeps the code of a segment, so it
has no row.

| change | runs | instructions | cycles | user time |
| --- | ---: | ---: | ---: | ---: |
| each activation kept once | 2 | 0.975 | 0.938 | 0.945 |
| cache-blocked GEMM in SIMD128 | 2 | 0.876 | 0.739 | 0.735 |
| f16 weight matrices in WASM | 2 | 1.002 | 0.981 | 0.973 |
| GELU in SIMD128 | 2 | 0.950 | 0.966 | 0.969 |
| all changes, against `b6eb249` | 2 | 0.811 | 0.711 | 0.711 |

With all changes, a segment took 21.3 s of CPU time, against 29.8 s for
`b6eb249`: the median of ten segments for each build at this load.

In WebKit, with one worker and three segments, the split with all changes
took 50.3 s, against 64.4 s with the JS and WASM of `b6eb249`. Each figure
is the mean of three runs, in turn, and includes the model load. The
footprint peaked at 389 to 406 MB, against 986 to 996 MB.

The GEMM alone, in Node, for shapes of the model. Each figure is the
fastest of three runs of the kernel, in CPU time for one call.

| shape (m × k × n) | layer | four rows by 16 columns | cache-blocked |
| --- | --- | ---: | ---: |
| 2688 × 512 × 2048 | transformer linear1 | 598.9 ms | 275.1 ms |
| 2688 × 2048 × 512 | transformer linear2 | 470.3 ms | 256.2 ms |
| 2688 × 512 × 512 | attention projection | 86.4 ms | 63.5 ms |
| 336 × 3456 × 768 | `decoder.0` rewrite, one tile | 387.9 ms | 89.1 ms |
| 2688 × 384 × 1536 | `decoder.0` transposed convolution | 285.5 ms | 147.4 ms |
| 4368 × 432 × 96 | `decoder.3` rewrite, one tile | 21.2 ms | 17.2 ms |
| 64 × 64 × 2688 | attention scores, one tile | 1.30 ms | 1.11 ms |
| 64 × 2688 × 64 | attention values, one tile | 1.40 ms | 1.16 ms |

WebKit footprint, in Playwright WebKit 2359 on the same Mac.
`splitSegmentsLocal` runs in a dedicated worker, as the stems worker of
BITNEEDLE runs it. The figure is the footprint of the WebContent process,
from `footprint`, sampled every 1.5 s. "After the split" is 10 s after the
page ends the split worker.

| JS | WASM | workers | segments | peak | after the split |
| --- | --- | ---: | ---: | ---: | ---: |
| `b6eb249` | `b6eb249` | 4 | 4 | 3,312 MB | 1,088 MB |
| transfers | `b6eb249` | 4 | 4 | 2,832 MB | 399 MB |
| transfers | each tensor widened alone | 4 | 4 | 1,454 MB | 42 MB |
| transfers | GELU in SIMD128 | 4 | 4 | 1,048 MB | 43 MB |
| `b6eb249` | `b6eb249` | 1 | 2 | 961 MB | 26 MB |
| transfers | each tensor widened alone | 1 | 2 | 460 MB | 26 MB |
| transfers | GELU in SIMD128 | 1 | 2 | 378 MB | 26 MB |

The same footprint on a build of the BITNEEDLE site, with its stems worker
and a 60 s WAV, in Playwright WebKit. The pool size of one worker is the
size on a phone. The f16 build has the f16 weight matrices and the earlier
changes.

| JS | WASM | workers | before the split | peak | after the split |
| --- | --- | ---: | ---: | ---: | ---: |
| `cf999d0` | `cf999d0` | 1 | 334 MB | 1,364 MB | 198 MB |
| transfers | the f16 build | 1 | 256 MB | 751 MB | 194 MB |
| transfers | `b6eb249` | 4 | 254 MB | 3,221 MB | 876 MB |
| transfers | the f16 build | 4 | 261 MB | 1,331 MB | 205 MB |

The browser package of BITNEEDLE was built from `cf999d0`. On WASM, `b6eb249`
gives the output bits of `cf999d0` for the five segments. Its CPU time for
each segment is 0.916 ± 0.034 of the time of `cf999d0`, over ten pairs in one
process.

## Graviton2

Recorded 2026-10-02. The host is an m6g.large (Graviton2, Neoverse N1, two
cores), the processor of Lambda arm64. The input is the seeded segment of
`bench`. The C kernel is compiled by gcc 13; gcc 12 of the Lambda image
gives the same instructions.

| Kernel | One thread | Two threads on one core | Two threads on two cores |
| --- | ---: | ---: | ---: |
| Four rows by 16 columns over all of `b` | 64.7 s | 66.3 s | 38.8 s |
| Cache-blocked and packed | 32.0 s | 34.5 s | 21.7 s |

- The two threads on one core model a Lambda function of 1,769 MB.
- The GEMM was 81% of the segment before the change and 61% after. It does
  about 300 GFLOP for each segment.
- The new kernel gives the output bits of the old kernel at one thread and
  at two threads. `STEMSPLITS_DUMP` writes the bits. The output of one
  thread differs from the output of two threads, because `matmul` splits the
  rows by thread.
- The segment function of 1,769 MB took 73 to 76 s for each segment before
  the change, with the Opus decode and encode.

Changes after the GEMM, one thread. Each change gives the output bits of
the old kernel at one thread and at two threads.

| Change | Segment |
| --- | ---: |
| Cache-blocked GEMM | 32.0 s |
| Softmax `exp` in NEON, four values at a time | 31.2 s |
| GLU sigmoid with the same `exp` | 30.6 s |
| GELU `erff` in NEON, four values at a time | 29.9 s |
| Softmax of four rows side by side; GELU with only the small-value branch when all four values are small | 29.1 s |

- On Linux, `f32::exp` is the glibc `expf`. `exp_in_place` uses the
  arithmetic of that `expf` in NEON. Its fast range covers 2,130,706,432
  inputs, and the test `exp_fast_range_equals_glibc_for_every_f32` checks
  each one against glibc 2.39. glibc 2.34 of Amazon Linux 2023 has the same
  operations, table and constants.
- `neon_erf::erf4` computes each branch of `libm::erff`, and of the
  `libm::expf` that it calls, with the same f32 operations. The test
  `erf4_equals_libm_erff_for_every_finite_f32` checks each finite f32.

Two changes did not make a segment faster, and the code does not use them:

| Change | Segment | Output |
| --- | ---: | --- |
| Fused multiply-add in the GEMM blocks | 29.7 s | −120 dB from the exact output |
| Eight rows by 12 columns in the GEMM micro-kernel | 31.1 s | Same bits |
| `conv1d` patches copied by tap range | 29.3 s | Same bits |

- The samples of the GEMM fall mostly on the loads of the inner loop. The
  fused multiply-add halves the arithmetic instructions and gives the same
  time.

Block sizes, one thread:

| `KC` | `MC` | `NC` | Segment |
| ---: | ---: | ---: | ---: |
| 256 | 64 | 512 | 32.0 s |
| 128 | 64 | 512 | 33.0 s |
| 512 | 64 | 512 | 31.8 s |
| 256 | 128 | 512 | 32.1 s |
| 256 | 32 | 512 | 32.1 s |
| 256 | 64 | 1024 | 32.0 s |
| 256 | 64 | 256 | 32.2 s |
| 384 | 96 | 768 | 31.9 s |

All block sizes gave the same output bits.

## Reproduce

The bench needs the weight bundle; see `tools/reference/README.md`.

```sh
cargo run --release -p stemsplits-htdemucs --bin bench
```

The ONNX baseline:

```sh
tools/reference/.venv/bin/python tools/reference/export_onnx.py
tools/reference/.venv/bin/python tools/reference/bench_onnx.py 3 1
```
