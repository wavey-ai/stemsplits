//! The single GEMM the port is built on.
//!
//! Every Linear, the attention matmuls and every convolution (through im2col)
//! reduce to `out = a @ b`. The Rust scalar loop does not vectorise — a
//! reduction cannot be reassociated without changing the result, and the
//! compiler will not do it — so the kernel is C with explicit AVX2/FMA or
//! NEON, compiled by `build.rs`, as in `encodec-rs`.
//!
//! The GEMM splits its rows across threads, since a Lambda's vCPU count
//! scales with its memory and the model is embarrassingly parallel over rows.

#[cfg(not(target_arch = "wasm32"))]
extern "C" {
    fn stemsplits_gemm(a: *const f32, b: *const f32, out: *mut f32, m: usize, k: usize, n: usize);
}

/// The kernel for wasm32. It sums each output in `k` order from zero, with
/// a separate multiply and add for each product, as the scalar loop does.
/// So the cache blocks, the packing and the edge paths all give the bits of
/// the scalar loop.
#[cfg(target_arch = "wasm32")]
unsafe fn stemsplits_gemm(
    a: *const f32,
    b: *const f32,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) {
    #[cfg(target_feature = "simd128")]
    simd128::gemm(a, b, out, m, k, n);
    #[cfg(not(target_feature = "simd128"))]
    for i in 0..m {
        for column in 0..n {
            *out.add(i * n + column) = dot(a.add(i * k), b, k, n, column);
        }
    }
}

/// One output of `a_row @ b`: the products in `k` order, from zero.
#[cfg(target_arch = "wasm32")]
unsafe fn dot(a_row: *const f32, b: *const f32, k: usize, n: usize, column: usize) -> f32 {
    let mut sum = 0.0f32;
    for inner in 0..k {
        sum += *a_row.add(inner) * *b.add(inner * n + column);
    }
    sum
}

/// The cache blocks of the aarch64 C kernel in SIMD128: a panel of `b` of
/// `KC` rows by 16 columns, a block of `a` of `MC` rows by `KC`, and `NC`
/// columns of `b` packed at a time. Between blocks of `k`, each partial sum
/// goes to `out` and comes back unchanged.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd128 {
    use core::arch::wasm32::*;
    use std::cell::RefCell;

    const KC: usize = 256;
    const MC: usize = 64;
    const NC: usize = 512;
    const NR: usize = 16;

    thread_local! {
        /// The packed blocks of `a` and `b`, kept between calls.
        static PACKS: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    }

    pub(super) unsafe fn gemm(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if k == 0 {
            std::slice::from_raw_parts_mut(out, m * n).fill(0.0);
            return;
        }
        let m4 = m - m % 4;
        let n16 = n - n % NR;
        if m4 > 0 && n16 > 0 {
            PACKS.with(|packs| {
                let (apack, bpack) = &mut *packs.borrow_mut();
                apack.resize(KC.min(k) * MC.min(m4), 0.0);
                bpack.resize(KC.min(k) * NC.min(n16), 0.0);
                blocks(a, b, out, (m4, k, n), n16, apack, bpack);
            });
        }
        edges(a, b, out, (m, k, n), m4, n16);
    }

    /// The first `m4` rows by the first `n16` columns.
    unsafe fn blocks(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        (m4, k, n): (usize, usize, usize),
        n16: usize,
        apack: &mut [f32],
        bpack: &mut [f32],
    ) {
        for jc in (0..n16).step_by(NC) {
            let nc = NC.min(n16 - jc);
            for pc in (0..k).step_by(KC) {
                let kc = KC.min(k - pc);
                for q in 0..nc / NR {
                    let panel = bpack.as_mut_ptr().add(q * kc * NR);
                    for p in 0..kc {
                        let row = b.add((pc + p) * n + jc + q * NR);
                        for v in 0..4 {
                            v128_store(
                                panel.add(p * NR + 4 * v) as *mut v128,
                                v128_load(row.add(4 * v) as *const v128),
                            );
                        }
                    }
                }
                for ic in (0..m4).step_by(MC) {
                    let mc = MC.min(m4 - ic);
                    for r in (0..mc).step_by(4) {
                        let block = apack.as_mut_ptr().add(r * kc);
                        for p in 0..kc {
                            for lane in 0..4 {
                                *block.add(4 * p + lane) = *a.add((ic + r + lane) * k + pc + p);
                            }
                        }
                    }
                    for q in 0..nc / NR {
                        for r in (0..mc).step_by(4) {
                            kernel_4x16(
                                kc,
                                apack.as_ptr().add(r * kc),
                                bpack.as_ptr().add(q * kc * NR),
                                out.add((ic + r) * n + jc + q * NR),
                                n,
                                pc == 0,
                            );
                        }
                    }
                }
            }
        }
    }

    /// Four rows by 16 columns over `kc` steps. `ap` holds the four rows
    /// interleaved, `bp` 16 columns for each step. With `first`, the sums
    /// start at zero; otherwise they continue from `c`.
    #[inline(always)]
    unsafe fn kernel_4x16(
        kc: usize,
        ap: *const f32,
        bp: *const f32,
        c: *mut f32,
        ldc: usize,
        first: bool,
    ) {
        let mut acc = [[f32x4_splat(0.0); 4]; 4];
        if !first {
            for (r, row) in acc.iter_mut().enumerate() {
                for (v, sum) in row.iter_mut().enumerate() {
                    *sum = v128_load(c.add(r * ldc + 4 * v) as *const v128);
                }
            }
        }
        for p in 0..kc {
            let lanes = v128_load(ap.add(4 * p) as *const v128);
            let x = [
                v128_load(bp.add(NR * p) as *const v128),
                v128_load(bp.add(NR * p + 4) as *const v128),
                v128_load(bp.add(NR * p + 8) as *const v128),
                v128_load(bp.add(NR * p + 12) as *const v128),
            ];
            let rows = [
                i32x4_shuffle::<0, 0, 0, 0>(lanes, lanes),
                i32x4_shuffle::<1, 1, 1, 1>(lanes, lanes),
                i32x4_shuffle::<2, 2, 2, 2>(lanes, lanes),
                i32x4_shuffle::<3, 3, 3, 3>(lanes, lanes),
            ];
            for (sums, &v) in acc.iter_mut().zip(&rows) {
                for (sum, &x) in sums.iter_mut().zip(&x) {
                    *sum = f32x4_add(*sum, f32x4_mul(v, x));
                }
            }
        }
        for (r, row) in acc.iter().enumerate() {
            for (v, &sum) in row.iter().enumerate() {
                v128_store(c.add(r * ldc + 4 * v) as *mut v128, sum);
            }
        }
    }

    /// The columns from `n16` and the rows from `m4`: four columns at a time
    /// where four fit, and one at a time after that.
    unsafe fn edges(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        (m, k, n): (usize, usize, usize),
        m4: usize,
        n16: usize,
    ) {
        for i in (0..m4).step_by(4) {
            let rows = [
                a.add(i * k),
                a.add((i + 1) * k),
                a.add((i + 2) * k),
                a.add((i + 3) * k),
            ];
            let mut j = n16;
            while j + 4 <= n {
                let mut c = [f32x4_splat(0.0); 4];
                for inner in 0..k {
                    let x = v128_load(b.add(inner * n + j) as *const v128);
                    for (sum, row) in c.iter_mut().zip(&rows) {
                        *sum = f32x4_add(*sum, f32x4_mul(f32x4_splat(*row.add(inner)), x));
                    }
                }
                for (r, &sum) in c.iter().enumerate() {
                    v128_store(out.add((i + r) * n + j) as *mut v128, sum);
                }
                j += 4;
            }
            for (r, row) in rows.iter().enumerate() {
                for column in j..n {
                    *out.add((i + r) * n + column) = super::dot(*row, b, k, n, column);
                }
            }
        }
        for i in m4..m {
            for column in 0..n {
                *out.add(i * n + column) = super::dot(a.add(i * k), b, k, n, column);
            }
        }
    }
}

/// How many threads the kernels use: every vCPU by default, since a Lambda's
/// vCPU count scales with its memory. `STEMSPLITS_THREADS` overrides.
pub fn thread_count() -> usize {
    if let Ok(value) = std::env::var("STEMSPLITS_THREADS") {
        if let Ok(count) = value.parse::<usize>() {
            return count.max(1);
        }
    }
    std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
}

/// Below this much work, the threads cost more than they save.
const PARALLEL_THRESHOLD: usize = 1 << 20;

/// Runs `f` over disjoint chunks of `values`, across threads. For elementwise
/// work (GELU, softmax) that would otherwise be serial beside the matmuls.
pub fn parallel_chunks(values: &mut [f32], f: impl Fn(&mut [f32]) + Sync) {
    let threads = thread_count();
    if threads <= 1 || values.len() < 8192 {
        f(values);
        return;
    }
    let chunk = values.len().div_ceil(threads);
    std::thread::scope(|scope| {
        for part in values.chunks_mut(chunk) {
            let body = &f;
            scope.spawn(move || body(part));
        }
    });
}

/// Runs `f` over disjoint groups of `rows_per_call` rows of `values`.
pub fn parallel_rows(values: &mut [f32], row_len: usize, f: impl Fn(&mut [f32]) + Sync) {
    let rows = values.len() / row_len.max(1);
    let threads = thread_count();
    if threads <= 1 || rows < threads * 2 {
        f(values);
        return;
    }
    let group = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for part in values.chunks_mut(group * row_len) {
            let body = &f;
            scope.spawn(move || body(part));
        }
    });
}

/// `out = a @ b`, with `a` `[m, k]`, `b` `[k, n]`, `out` `[m, n]`.
///
/// Rows are independent, so they split across threads without changing any
/// per-row summation order — a threaded run is bit-identical to a serial one.
/// Each thread calls the C kernel on its own row block.
pub fn matmul(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);

    let threads = thread_count();
    let work = m.saturating_mul(k).saturating_mul(n);
    if threads <= 1 || m < threads * 2 || work < PARALLEL_THRESHOLD {
        // SAFETY: the lengths above are checked; the slices are disjoint by
        // Rust's aliasing rules and the kernel writes only `out`.
        unsafe {
            stemsplits_gemm(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), m, k, n);
        }
        return;
    }

    // Raw addresses so the disjoint row blocks can move into the threads.
    let a_address = a.as_ptr() as usize;
    let b_address = b.as_ptr() as usize;
    let out_address = out.as_mut_ptr() as usize;
    let rows_per_thread = m.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut start = 0;
        while start < m {
            let rows = rows_per_thread.min(m - start);
            let a_offset = start * k * std::mem::size_of::<f32>();
            let out_offset = start * n * std::mem::size_of::<f32>();
            scope.spawn(move || {
                // SAFETY: each thread writes a disjoint row block of `out` and
                // reads only `a` and `b`.
                unsafe {
                    stemsplits_gemm(
                        (a_address + a_offset) as *const f32,
                        b_address as *const f32,
                        (out_address + out_offset) as *mut f32,
                        rows,
                        k,
                        n,
                    );
                }
            });
            start += rows;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_matches_a_hand_computation() {
        // [2,3] @ [3,2]
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut out = [0.0; 4];
        matmul(&a, &b, &mut out, 2, 3, 2);
        assert_eq!(out, [58.0, 64.0, 139.0, 154.0]);
    }

    /// On aarch64 the kernel sums the blocks of four rows by four columns with
    /// a separate multiply and add and the rest with a fused multiply-add, in
    /// `k` order. The shape crosses each cache block of the kernel.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn matmul_keeps_the_bits_of_the_aarch64_sums() {
        let (m, k, n) = (70, 600, 531);
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 2654435761) % 1999) as f32 / 999.0 - 1.0)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i * 40503) % 997) as f32 / 497.0 - 1.0)
            .collect();
        let mut got = vec![0.0f32; m * n];
        // SAFETY: the lengths match the shape.
        unsafe { stemsplits_gemm(a.as_ptr(), b.as_ptr(), got.as_mut_ptr(), m, k, n) };
        let (m4, n4) = (m - m % 4, n - n % 4);
        for row in 0..m {
            for column in 0..n {
                let mut expected = 0.0f32;
                for inner in 0..k {
                    let (x, y) = (a[row * k + inner], b[inner * n + column]);
                    expected = if row < m4 && column < n4 {
                        expected + x * y
                    } else {
                        x.mul_add(y, expected)
                    };
                }
                assert_eq!(
                    got[row * n + column].to_bits(),
                    expected.to_bits(),
                    "at {row},{column}"
                );
            }
        }
    }

    /// On wasm32 each output is the sum of its products in `k` order from
    /// zero, with a separate multiply and add. The shapes cross each cache
    /// block and each edge path of the kernel.
    #[cfg(target_arch = "wasm32")]
    #[test]
    fn matmul_keeps_the_bits_of_the_wasm32_sums() {
        let shapes = [
            (70, 600, 531),
            (37, 130, 19),
            (64, 513, 1040),
            (129, 1025, 33),
            (68, 256, 512),
            (5, 1, 17),
            (3, 7, 5),
            (8, 0, 16),
        ];
        for (m, k, n) in shapes {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 2654435761) % 1999) as f32 / 999.0 - 1.0)
                .collect();
            let b: Vec<f32> = (0..k * n)
                .map(|i| ((i * 40503) % 997) as f32 / 497.0 - 1.0)
                .collect();
            let mut got = vec![f32::NAN; m * n];
            matmul(&a, &b, &mut got, m, k, n);
            for row in 0..m {
                for column in 0..n {
                    let mut expected = 0.0f32;
                    for inner in 0..k {
                        expected += a[row * k + inner] * b[inner * n + column];
                    }
                    assert_eq!(
                        got[row * n + column].to_bits(),
                        expected.to_bits(),
                        "{m}x{k}x{n} at {row},{column}"
                    );
                }
            }
        }
    }

    #[test]
    fn matmul_agrees_with_a_direct_loop_past_the_simd_width() {
        let (m, k, n) = (37, 130, 19);
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 2654435761) % 1000) as f32 / 1000.0)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i * 40503) % 997) as f32 / 997.0)
            .collect();
        let mut got = vec![0.0f32; m * n];
        matmul(&a, &b, &mut got, m, k, n);
        for row in 0..m {
            for column in 0..n {
                let mut expected = 0.0f32;
                for inner in 0..k {
                    expected += a[row * k + inner] * b[inner * n + column];
                }
                assert!(
                    (got[row * n + column] - expected).abs() < 1e-3,
                    "at {row},{column}: {} vs {expected}",
                    got[row * n + column]
                );
            }
        }
    }
}
