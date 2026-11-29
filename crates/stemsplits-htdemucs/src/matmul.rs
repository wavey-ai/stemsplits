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

/// `stemsplits_gemm` for a `b` of f16 bits. Each value widens to the f32 of
/// the same value, so the sums are those of the widened `b`.
#[cfg(target_arch = "wasm32")]
unsafe fn stemsplits_gemm_f16(
    a: *const f32,
    b: *const u16,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) {
    #[cfg(target_feature = "simd128")]
    simd128::gemm_f16(a, b, out, m, k, n);
    #[cfg(not(target_feature = "simd128"))]
    {
        let wide: Vec<f32> = std::slice::from_raw_parts(b, k * n)
            .iter()
            .map(|&bits| half::f16::from_bits(bits).to_f32())
            .collect();
        stemsplits_gemm(a, wide.as_ptr(), out, m, k, n);
    }
}

/// `stemsplits_gemm` for a `b` of f16 bits pre-packed into `[n / 16, k, 16]`
/// panels (requires `n % 16 == 0`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn stemsplits_gemm_f16_packed(
    a: *const f32,
    b: *const u16,
    finite: bool,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) {
    simd128::gemm_f16_packed(a, b, finite, out, m, k, n);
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
#[allow(clippy::needless_range_loop)]
pub(crate) mod simd128 {
    use core::arch::wasm32::*;
    use std::cell::RefCell;

    pub(crate) const KC: usize = 256;
    pub(crate) const MC: usize = 64;
    pub(crate) const NC: usize = 1024;
    pub(crate) const NR: usize = 16;

    thread_local! {
        /// The packed blocks of `a` and `b`, kept between calls.
        static PACKS: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
        /// An f16 `b` widened whole, for rare non-16-column f16 shapes.
        static WIDE: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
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
        if m4 > 0 && n > 0 {
            let panels_max = NC.min(n).div_ceil(NR);
            with_packs(m4, k, panels_max * NR, |apack, bpack| {
                blocks_f32(a, b, out, (m4, k, n), apack, bpack);
            });
        }
        if m4 < m {
            tail_rows_f32(a, b, out, (m, k, n), m4);
        }
    }

    /// `gemm` for a `b` of row-major f16 bits. When `n` is a multiple of `NR`,
    /// widens panels on the fly (including `m % 4 != 0` tail rows) without
    /// allocating a full widened copy.
    pub(super) unsafe fn gemm_f16(
        a: *const f32,
        b: *const u16,
        out: *mut f32,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if k == 0 {
            std::slice::from_raw_parts_mut(out, m * n).fill(0.0);
            return;
        }
        if n.is_multiple_of(NR) {
            let m4 = m - m % 4;
            if m4 > 0 {
                let pack_panel = |pc: usize, kc: usize, col: usize, panel: *mut f32| {
                    let mut src = b.add(pc * n + col);
                    let mut dst = panel;
                    for _ in 0..kc {
                        let w0 = widen8(v128_load(src as *const v128));
                        let w1 = widen8(v128_load(src.add(8) as *const v128));
                        v128_store(dst as *mut v128, w0[0]);
                        v128_store(dst.add(4) as *mut v128, w0[1]);
                        v128_store(dst.add(8) as *mut v128, w1[0]);
                        v128_store(dst.add(12) as *mut v128, w1[1]);
                        src = src.add(n);
                        dst = dst.add(NR);
                    }
                };
                with_packs(m4, k, NC.min(n), |apack, bpack| {
                    blocks_16(a, pack_panel, out, (m4, k, n), apack, bpack);
                });
            }
            if m4 < m {
                tail_rows_f16(a, b, false, false, out, (m, k, n), m4);
            }
            return;
        }
        WIDE.with(|wide| {
            let wide = &mut *wide.borrow_mut();
            wide.resize(k * n, 0.0);
            widen(std::slice::from_raw_parts(b, k * n), wide);
            gemm(a, wide.as_ptr(), out, m, k, n);
        });
    }

    /// `gemm` for a `b` of f16 bits pre-packed as `[n / 16, k, 16]`.
    pub(super) unsafe fn gemm_f16_packed(
        a: *const f32,
        b: *const u16,
        finite: bool,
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
        if m4 > 0 {
            if finite {
                let pack_panel = |pc: usize, kc: usize, col: usize, panel: *mut f32| {
                    let panel_idx = col / NR;
                    let mut src = b.add((panel_idx * k + pc) * NR);
                    let mut dst = panel;
                    for _ in 0..kc {
                        let w0 = widen8_finite(v128_load(src as *const v128));
                        let w1 = widen8_finite(v128_load(src.add(8) as *const v128));
                        v128_store(dst as *mut v128, w0[0]);
                        v128_store(dst.add(4) as *mut v128, w0[1]);
                        v128_store(dst.add(8) as *mut v128, w1[0]);
                        v128_store(dst.add(12) as *mut v128, w1[1]);
                        src = src.add(NR);
                        dst = dst.add(NR);
                    }
                };
                with_packs(m4, k, NC.min(n), |apack, bpack| {
                    blocks_16(a, pack_panel, out, (m4, k, n), apack, bpack);
                });
            } else {
                let pack_panel = |pc: usize, kc: usize, col: usize, panel: *mut f32| {
                    let panel_idx = col / NR;
                    let mut src = b.add((panel_idx * k + pc) * NR);
                    let mut dst = panel;
                    for _ in 0..kc {
                        let w0 = widen8(v128_load(src as *const v128));
                        let w1 = widen8(v128_load(src.add(8) as *const v128));
                        v128_store(dst as *mut v128, w0[0]);
                        v128_store(dst.add(4) as *mut v128, w0[1]);
                        v128_store(dst.add(8) as *mut v128, w1[0]);
                        v128_store(dst.add(12) as *mut v128, w1[1]);
                        src = src.add(NR);
                        dst = dst.add(NR);
                    }
                };
                with_packs(m4, k, NC.min(n), |apack, bpack| {
                    blocks_16(a, pack_panel, out, (m4, k, n), apack, bpack);
                });
            }
        }
        if m4 < m {
            tail_rows_f16(a, b, true, finite, out, (m, k, n), m4);
        }
    }

    /// Runs `a @ b_packed` where `b_packed` is already packed in `[n / 16, k, 16]`
    /// f32 layout (with `m % 4 == 0` and `n % 16 == 0`), avoiding all `b` repacking.
    /// Used by attention across query tiles of the same head.
    pub(crate) unsafe fn gemm_f32_prepacked(
        a: *const f32,
        b_packed: *const f32,
        out: *mut f32,
        m: usize,
        k: usize,
        n: usize,
    ) {
        debug_assert!(m.is_multiple_of(4) && n.is_multiple_of(NR));
        if k == 0 {
            std::slice::from_raw_parts_mut(out, m * n).fill(0.0);
            return;
        }
        PACKS.with(|packs| {
            let (apack, _) = &mut *packs.borrow_mut();
            apack.resize(KC.min(k) * MC.min(m), 0.0);
            let panels = n / NR;
            for jc_panel in (0..panels).step_by(NC / NR) {
                let p_count = (NC / NR).min(panels - jc_panel);
                for pc in (0..k).step_by(KC) {
                    let kc = KC.min(k - pc);
                    for ic in (0..m).step_by(MC) {
                        let mc = MC.min(m - ic);
                        for r in (0..mc).step_by(4) {
                            pack_a4(
                                a.add((ic + r) * k + pc),
                                k,
                                kc,
                                apack.as_mut_ptr().add(r * kc),
                            );
                        }
                        for q in 0..p_count {
                            let panel_idx = jc_panel + q;
                            let bp = b_packed.add((panel_idx * k + pc) * NR);
                            let col = panel_idx * NR;
                            for r in (0..mc).step_by(4) {
                                kernel_4x16(
                                    kc,
                                    apack.as_ptr().add(r * kc),
                                    bp,
                                    out.add((ic + r) * n + col),
                                    n,
                                    pc == 0,
                                );
                            }
                        }
                    }
                }
            }
        });
    }

    unsafe fn with_packs(
        m4: usize,
        k: usize,
        b_cols: usize,
        f: impl FnOnce(&mut [f32], &mut [f32]),
    ) {
        PACKS.with(|packs| {
            let (apack, bpack) = &mut *packs.borrow_mut();
            apack.resize(KC.min(k) * MC.min(m4), 0.0);
            bpack.resize(KC.min(k) * b_cols, 0.0);
            f(apack, bpack);
        });
    }

    /// f16 bits to the f32 of the same value, eight at a time: the bits of
    /// `half::f16::to_f32`.
    #[inline(always)]
    pub(crate) fn widen8(bits: v128) -> [v128; 2] {
        [
            widen4(u32x4_extend_low_u16x8(bits)),
            widen4(u32x4_extend_high_u16x8(bits)),
        ]
    }

    /// Finite f16 bits to f32, eight at a time (exact for all finite f16
    /// values, including zeros and subnormals).
    #[inline(always)]
    fn widen8_finite(bits: v128) -> [v128; 2] {
        [
            widen4_finite(u32x4_extend_low_u16x8(bits)),
            widen4_finite(u32x4_extend_high_u16x8(bits)),
        ]
    }

    #[inline(always)]
    fn widen4_finite(bits: v128) -> v128 {
        let sign = i32x4_shl(v128_and(bits, u32x4_splat(0x8000)), 16);
        let magnitude = v128_and(bits, u32x4_splat(0x7fff));
        let finite = f32x4_mul(
            i32x4_shl(magnitude, 13),
            f32x4_splat(f32::from_bits(0x7780_0000)),
        );
        v128_or(sign, finite)
    }

    #[inline(always)]
    fn widen4(bits: v128) -> v128 {
        let sign = i32x4_shl(v128_and(bits, u32x4_splat(0x8000)), 16);
        let magnitude = v128_and(bits, u32x4_splat(0x7fff));
        // The shifted bits of a finite value are its value times 2^-112, and
        // the product with 2^112 is exact.
        let finite = f32x4_mul(
            i32x4_shl(magnitude, 13),
            f32x4_splat(f32::from_bits(0x7780_0000)),
        );
        // Infinity, and NaN with the quiet bit set, as `half` gives them.
        let mantissa = v128_and(bits, u32x4_splat(0x03ff));
        let quiet = v128_and(i32x4_ne(mantissa, i32x4_splat(0)), u32x4_splat(0x0040_0000));
        let special = v128_or(
            v128_or(u32x4_splat(0x7f80_0000), i32x4_shl(mantissa, 13)),
            quiet,
        );
        let special_lanes = u32x4_ge(magnitude, u32x4_splat(0x7c00));
        v128_or(sign, v128_bitselect(special, finite, special_lanes))
    }

    /// Each f16 of `bits` as f32 in `out`.
    pub(crate) fn widen(bits: &[u16], out: &mut [f32]) {
        let mut source = bits.chunks_exact(8);
        let mut target = out.chunks_exact_mut(8);
        for (eight, wide) in (&mut source).zip(&mut target) {
            // SAFETY: each chunk holds eight values.
            unsafe {
                let halves = widen8(v128_load(eight.as_ptr() as *const v128));
                v128_store(wide.as_mut_ptr() as *mut v128, halves[0]);
                v128_store(wide.as_mut_ptr().add(4) as *mut v128, halves[1]);
            }
        }
        for (&bits, value) in source.remainder().iter().zip(target.into_remainder()) {
            *value = half::f16::from_bits(bits).to_f32();
        }
    }

    /// Packs 4 rows x `kc` columns of `a` (row stride `k`) into `dst` with the
    /// 4 rows interleaved per step, using a 4x4 SIMD transpose.
    #[inline(always)]
    unsafe fn pack_a4(a: *const f32, k: usize, kc: usize, dst: *mut f32) {
        let a0 = a;
        let a1 = a.add(k);
        let a2 = a.add(2 * k);
        let a3 = a.add(3 * k);
        let mut p = 0;
        while p + 4 <= kc {
            let r0 = v128_load(a0.add(p) as *const v128);
            let r1 = v128_load(a1.add(p) as *const v128);
            let r2 = v128_load(a2.add(p) as *const v128);
            let r3 = v128_load(a3.add(p) as *const v128);
            let t0 = i32x4_shuffle::<0, 4, 1, 5>(r0, r1);
            let t1 = i32x4_shuffle::<2, 6, 3, 7>(r0, r1);
            let t2 = i32x4_shuffle::<0, 4, 1, 5>(r2, r3);
            let t3 = i32x4_shuffle::<2, 6, 3, 7>(r2, r3);
            let c0 = i32x4_shuffle::<0, 1, 4, 5>(t0, t2);
            let c1 = i32x4_shuffle::<2, 3, 6, 7>(t0, t2);
            let c2 = i32x4_shuffle::<0, 1, 4, 5>(t1, t3);
            let c3 = i32x4_shuffle::<2, 3, 6, 7>(t1, t3);
            let d = dst.add(4 * p);
            v128_store(d as *mut v128, c0);
            v128_store(d.add(4) as *mut v128, c1);
            v128_store(d.add(8) as *mut v128, c2);
            v128_store(d.add(12) as *mut v128, c3);
            p += 4;
        }
        while p < kc {
            let d = dst.add(4 * p);
            *d = *a0.add(p);
            *d.add(1) = *a1.add(p);
            *d.add(2) = *a2.add(p);
            *d.add(3) = *a3.add(p);
            p += 1;
        }
    }

    /// Cache-blocked GEMM for `m4` rows (`m4 % 4 == 0`) and `n` columns
    /// (`n % 16 == 0`). `pack_panel(pc, kc, col, panel)` fills a `kc x 16`
    /// panel of `b`.
    unsafe fn blocks_16(
        a: *const f32,
        pack_panel: impl Fn(usize, usize, usize, *mut f32),
        out: *mut f32,
        (m4, k, n): (usize, usize, usize),
        apack: &mut [f32],
        bpack: &mut [f32],
    ) {
        for jc in (0..n).step_by(NC) {
            let nc = NC.min(n - jc);
            let panels = nc / NR;
            for pc in (0..k).step_by(KC) {
                let kc = KC.min(k - pc);
                for q in 0..panels {
                    let panel = bpack.as_mut_ptr().add(q * kc * NR);
                    pack_panel(pc, kc, jc + q * NR, panel);
                }
                for ic in (0..m4).step_by(MC) {
                    let mc = MC.min(m4 - ic);
                    for r in (0..mc).step_by(4) {
                        pack_a4(
                            a.add((ic + r) * k + pc),
                            k,
                            kc,
                            apack.as_mut_ptr().add(r * kc),
                        );
                    }
                    for q in 0..panels {
                        let bp = bpack.as_ptr().add(q * kc * NR);
                        let col = jc + q * NR;
                        for r in (0..mc).step_by(4) {
                            kernel_4x16(
                                kc,
                                apack.as_ptr().add(r * kc),
                                bp,
                                out.add((ic + r) * n + col),
                                n,
                                pc == 0,
                            );
                        }
                    }
                }
            }
        }
    }

    /// Cache-blocked f32 GEMM for `m4` rows (`m4 % 4 == 0`) and any `n > 0`,
    /// handling partial trailing panels (`width < 16`, such as DConv `n=6, 12, 24`)
    /// inside the blocked loop without falling back to unblocked scalar code.
    unsafe fn blocks_f32(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        (m4, k, n): (usize, usize, usize),
        apack: &mut [f32],
        bpack: &mut [f32],
    ) {
        for jc in (0..n).step_by(NC) {
            let nc = NC.min(n - jc);
            let panels = nc.div_ceil(NR);
            for pc in (0..k).step_by(KC) {
                let kc = KC.min(k - pc);
                for q in 0..panels {
                    let col = jc + q * NR;
                    let width = (nc - q * NR).min(NR);
                    let panel = bpack.as_mut_ptr().add(q * kc * NR);
                    if width == NR {
                        let mut src = b.add(pc * n + col);
                        let mut dst = panel;
                        for _ in 0..kc {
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
                            src = src.add(n);
                            dst = dst.add(NR);
                        }
                    } else {
                        let stride = width.div_ceil(4) * 4;
                        let mut src = b.add(pc * n + col);
                        let mut dst = panel;
                        for _ in 0..kc {
                            let mut c = 0;
                            while c + 4 <= width {
                                v128_store(
                                    dst.add(c) as *mut v128,
                                    v128_load(src.add(c) as *const v128),
                                );
                                c += 4;
                            }
                            while c < width {
                                *dst.add(c) = *src.add(c);
                                c += 1;
                            }
                            while c < stride {
                                *dst.add(c) = 0.0;
                                c += 1;
                            }
                            src = src.add(n);
                            dst = dst.add(stride);
                        }
                    }
                }
                for ic in (0..m4).step_by(MC) {
                    let mc = MC.min(m4 - ic);
                    for r in (0..mc).step_by(4) {
                        pack_a4(
                            a.add((ic + r) * k + pc),
                            k,
                            kc,
                            apack.as_mut_ptr().add(r * kc),
                        );
                    }
                    for q in 0..panels {
                        let col = jc + q * NR;
                        let width = (nc - q * NR).min(NR);
                        let bp = bpack.as_ptr().add(q * kc * NR);
                        if width == NR {
                            for r in (0..mc).step_by(4) {
                                kernel_4x16(
                                    kc,
                                    apack.as_ptr().add(r * kc),
                                    bp,
                                    out.add((ic + r) * n + col),
                                    n,
                                    pc == 0,
                                );
                            }
                        } else if width > 8 {
                            for r in (0..mc).step_by(4) {
                                kernel_4x_partial::<3>(
                                    kc,
                                    apack.as_ptr().add(r * kc),
                                    bp,
                                    out.add((ic + r) * n + col),
                                    n,
                                    width,
                                    pc == 0,
                                );
                            }
                        } else if width > 4 {
                            for r in (0..mc).step_by(4) {
                                kernel_4x_partial::<2>(
                                    kc,
                                    apack.as_ptr().add(r * kc),
                                    bp,
                                    out.add((ic + r) * n + col),
                                    n,
                                    width,
                                    pc == 0,
                                );
                            }
                        } else {
                            for r in (0..mc).step_by(4) {
                                kernel_4x_partial::<1>(
                                    kc,
                                    apack.as_ptr().add(r * kc),
                                    bp,
                                    out.add((ic + r) * n + col),
                                    n,
                                    width,
                                    pc == 0,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// `a * b + acc`. Uses hardware FMA when compiled with `+relaxed-simd`, and
    /// separate multiply and add under baseline `+simd128` to preserve exact
    /// scalar summation order.
    #[inline(always)]
    fn madd(a: v128, b: v128, acc: v128) -> v128 {
        #[cfg(target_feature = "relaxed-simd")]
        {
            f32x4_relaxed_madd(a, b, acc)
        }
        #[cfg(not(target_feature = "relaxed-simd"))]
        {
            f32x4_add(acc, f32x4_mul(a, b))
        }
    }

    /// Four rows by 16 columns over `kc` steps, unrolled by 2 with pointer
    /// increments and minimized live broadcast registers.
    /// Kept out-of-line so V8 TurboFan compiles one compact register-clean loop.
    #[inline(never)]
    unsafe fn kernel_4x16(
        kc: usize,
        mut ap: *const f32,
        mut bp: *const f32,
        c: *mut f32,
        ldc: usize,
        first: bool,
    ) {
        let mut c00 = f32x4_splat(0.0);
        let mut c01 = f32x4_splat(0.0);
        let mut c02 = f32x4_splat(0.0);
        let mut c03 = f32x4_splat(0.0);
        let mut c10 = f32x4_splat(0.0);
        let mut c11 = f32x4_splat(0.0);
        let mut c12 = f32x4_splat(0.0);
        let mut c13 = f32x4_splat(0.0);
        let mut c20 = f32x4_splat(0.0);
        let mut c21 = f32x4_splat(0.0);
        let mut c22 = f32x4_splat(0.0);
        let mut c23 = f32x4_splat(0.0);
        let mut c30 = f32x4_splat(0.0);
        let mut c31 = f32x4_splat(0.0);
        let mut c32 = f32x4_splat(0.0);
        let mut c33 = f32x4_splat(0.0);
        if !first {
            let r0 = c;
            let r1 = c.add(ldc);
            let r2 = c.add(2 * ldc);
            let r3 = c.add(3 * ldc);
            c00 = v128_load(r0 as *const v128);
            c01 = v128_load(r0.add(4) as *const v128);
            c02 = v128_load(r0.add(8) as *const v128);
            c03 = v128_load(r0.add(12) as *const v128);
            c10 = v128_load(r1 as *const v128);
            c11 = v128_load(r1.add(4) as *const v128);
            c12 = v128_load(r1.add(8) as *const v128);
            c13 = v128_load(r1.add(12) as *const v128);
            c20 = v128_load(r2 as *const v128);
            c21 = v128_load(r2.add(4) as *const v128);
            c22 = v128_load(r2.add(8) as *const v128);
            c23 = v128_load(r2.add(12) as *const v128);
            c30 = v128_load(r3 as *const v128);
            c31 = v128_load(r3.add(4) as *const v128);
            c32 = v128_load(r3.add(8) as *const v128);
            c33 = v128_load(r3.add(12) as *const v128);
        }
        macro_rules! step1 {
            ($ap_ptr:expr, $bp_ptr:expr) => {{
                let lanes = v128_load($ap_ptr as *const v128);
                let x0 = v128_load($bp_ptr as *const v128);
                let x1 = v128_load($bp_ptr.add(4) as *const v128);
                let x2 = v128_load($bp_ptr.add(8) as *const v128);
                let x3 = v128_load($bp_ptr.add(12) as *const v128);
                let v0 = i32x4_shuffle::<0, 0, 0, 0>(lanes, lanes);
                c00 = madd(v0, x0, c00);
                c01 = madd(v0, x1, c01);
                c02 = madd(v0, x2, c02);
                c03 = madd(v0, x3, c03);
                let v1 = i32x4_shuffle::<1, 1, 1, 1>(lanes, lanes);
                c10 = madd(v1, x0, c10);
                c11 = madd(v1, x1, c11);
                c12 = madd(v1, x2, c12);
                c13 = madd(v1, x3, c13);
                let v2 = i32x4_shuffle::<2, 2, 2, 2>(lanes, lanes);
                c20 = madd(v2, x0, c20);
                c21 = madd(v2, x1, c21);
                c22 = madd(v2, x2, c22);
                c23 = madd(v2, x3, c23);
                let v3 = i32x4_shuffle::<3, 3, 3, 3>(lanes, lanes);
                c30 = madd(v3, x0, c30);
                c31 = madd(v3, x1, c31);
                c32 = madd(v3, x2, c32);
                c33 = madd(v3, x3, c33);
            }};
        }
        // Unrolled by 2, column-group outer so only 2 `x` vectors are live at a time
        // (16 acc + 8 broadcasts + 2 `x` = 26 regs <= 29 allocatable NEON regs in V8: zero spills).
        let mut p = 0;
        while p + 2 <= kc {
            let la = v128_load(ap as *const v128);
            let lb = v128_load(ap.add(4) as *const v128);
            let a0 = i32x4_shuffle::<0, 0, 0, 0>(la, la);
            let b0 = i32x4_shuffle::<0, 0, 0, 0>(lb, lb);
            let a1 = i32x4_shuffle::<1, 1, 1, 1>(la, la);
            let b1 = i32x4_shuffle::<1, 1, 1, 1>(lb, lb);
            let a2 = i32x4_shuffle::<2, 2, 2, 2>(la, la);
            let b2 = i32x4_shuffle::<2, 2, 2, 2>(lb, lb);
            let a3 = i32x4_shuffle::<3, 3, 3, 3>(la, la);
            let b3 = i32x4_shuffle::<3, 3, 3, 3>(lb, lb);

            let bp2 = bp.add(NR);
            let xa0 = v128_load(bp as *const v128);
            let xb0 = v128_load(bp2 as *const v128);
            c00 = madd(a0, xa0, c00);
            c00 = madd(b0, xb0, c00);
            c10 = madd(a1, xa0, c10);
            c10 = madd(b1, xb0, c10);
            c20 = madd(a2, xa0, c20);
            c20 = madd(b2, xb0, c20);
            c30 = madd(a3, xa0, c30);
            c30 = madd(b3, xb0, c30);

            let xa1 = v128_load(bp.add(4) as *const v128);
            let xb1 = v128_load(bp2.add(4) as *const v128);
            c01 = madd(a0, xa1, c01);
            c01 = madd(b0, xb1, c01);
            c11 = madd(a1, xa1, c11);
            c11 = madd(b1, xb1, c11);
            c21 = madd(a2, xa1, c21);
            c21 = madd(b2, xb1, c21);
            c31 = madd(a3, xa1, c31);
            c31 = madd(b3, xb1, c31);

            let xa2 = v128_load(bp.add(8) as *const v128);
            let xb2 = v128_load(bp2.add(8) as *const v128);
            c02 = madd(a0, xa2, c02);
            c02 = madd(b0, xb2, c02);
            c12 = madd(a1, xa2, c12);
            c12 = madd(b1, xb2, c12);
            c22 = madd(a2, xa2, c22);
            c22 = madd(b2, xb2, c22);
            c32 = madd(a3, xa2, c32);
            c32 = madd(b3, xb2, c32);

            let xa3 = v128_load(bp.add(12) as *const v128);
            let xb3 = v128_load(bp2.add(12) as *const v128);
            c03 = madd(a0, xa3, c03);
            c03 = madd(b0, xb3, c03);
            c13 = madd(a1, xa3, c13);
            c13 = madd(b1, xb3, c13);
            c23 = madd(a2, xa3, c23);
            c23 = madd(b2, xb3, c23);
            c33 = madd(a3, xa3, c33);
            c33 = madd(b3, xb3, c33);

            ap = ap.add(8);
            bp = bp.add(2 * NR);
            p += 2;
        }
        if p < kc {
            step1!(ap, bp);
        }
        let r0 = c;
        let r1 = c.add(ldc);
        let r2 = c.add(2 * ldc);
        let r3 = c.add(3 * ldc);
        v128_store(r0 as *mut v128, c00);
        v128_store(r0.add(4) as *mut v128, c01);
        v128_store(r0.add(8) as *mut v128, c02);
        v128_store(r0.add(12) as *mut v128, c03);
        v128_store(r1 as *mut v128, c10);
        v128_store(r1.add(4) as *mut v128, c11);
        v128_store(r1.add(8) as *mut v128, c12);
        v128_store(r1.add(12) as *mut v128, c13);
        v128_store(r2 as *mut v128, c20);
        v128_store(r2.add(4) as *mut v128, c21);
        v128_store(r2.add(8) as *mut v128, c22);
        v128_store(r2.add(12) as *mut v128, c23);
        v128_store(r3 as *mut v128, c30);
        v128_store(r3.add(4) as *mut v128, c31);
        v128_store(r3.add(8) as *mut v128, c32);
        v128_store(r3.add(12) as *mut v128, c33);
    }

    /// Four rows by `width` columns (`1 <= width <= 4 * VECS`) over `kc` steps.
    /// `bp` holds `4 * VECS` columns per step (trailing columns padded with 0).
    #[inline(always)]
    unsafe fn kernel_4x_partial<const VECS: usize>(
        kc: usize,
        mut ap: *const f32,
        mut bp: *const f32,
        c: *mut f32,
        ldc: usize,
        width: usize,
        first: bool,
    ) {
        let mut acc = [[f32x4_splat(0.0); VECS]; 4];
        let full_vecs = width / 4;
        let rem = width % 4;
        if !first {
            for r in 0..4 {
                let row = c.add(r * ldc);
                for v in 0..full_vecs {
                    acc[r][v] = v128_load(row.add(4 * v) as *const v128);
                }
                if rem > 0 {
                    let mut tmp = [0.0f32; 4];
                    for t in 0..rem {
                        tmp[t] = *row.add(4 * full_vecs + t);
                    }
                    acc[r][full_vecs] = v128_load(tmp.as_ptr() as *const v128);
                }
            }
        }
        let stride = 4 * VECS;
        for _ in 0..kc {
            let lanes = v128_load(ap as *const v128);
            let mut x = [f32x4_splat(0.0); VECS];
            for v in 0..VECS {
                x[v] = v128_load(bp.add(4 * v) as *const v128);
            }
            let v0 = i32x4_shuffle::<0, 0, 0, 0>(lanes, lanes);
            for v in 0..VECS {
                acc[0][v] = madd(v0, x[v], acc[0][v]);
            }
            let v1 = i32x4_shuffle::<1, 1, 1, 1>(lanes, lanes);
            for v in 0..VECS {
                acc[1][v] = madd(v1, x[v], acc[1][v]);
            }
            let v2 = i32x4_shuffle::<2, 2, 2, 2>(lanes, lanes);
            for v in 0..VECS {
                acc[2][v] = madd(v2, x[v], acc[2][v]);
            }
            let v3 = i32x4_shuffle::<3, 3, 3, 3>(lanes, lanes);
            for v in 0..VECS {
                acc[3][v] = madd(v3, x[v], acc[3][v]);
            }
            ap = ap.add(4);
            bp = bp.add(stride);
        }
        for r in 0..4 {
            let row = c.add(r * ldc);
            for v in 0..full_vecs {
                v128_store(row.add(4 * v) as *mut v128, acc[r][v]);
            }
            if rem > 0 {
                let mut tmp = [0.0f32; 4];
                v128_store(tmp.as_mut_ptr() as *mut v128, acc[r][full_vecs]);
                for t in 0..rem {
                    *row.add(4 * full_vecs + t) = tmp[t];
                }
            }
        }
    }

    /// Remaining `m - m4` (`<= 3`) rows for f32 `b`, vectorized 16 and 4 columns at a time.
    unsafe fn tail_rows_f32(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        (m, k, n): (usize, usize, usize),
        m4: usize,
    ) {
        for i in m4..m {
            let a_row = a.add(i * k);
            let out_row = out.add(i * n);
            let mut j = 0;
            while j + 16 <= n {
                let mut c0 = f32x4_splat(0.0);
                let mut c1 = f32x4_splat(0.0);
                let mut c2 = f32x4_splat(0.0);
                let mut c3 = f32x4_splat(0.0);
                let mut bp = b.add(j);
                for inner in 0..k {
                    let v = f32x4_splat(*a_row.add(inner));
                    c0 = f32x4_add(c0, f32x4_mul(v, v128_load(bp as *const v128)));
                    c1 = f32x4_add(c1, f32x4_mul(v, v128_load(bp.add(4) as *const v128)));
                    c2 = f32x4_add(c2, f32x4_mul(v, v128_load(bp.add(8) as *const v128)));
                    c3 = f32x4_add(c3, f32x4_mul(v, v128_load(bp.add(12) as *const v128)));
                    bp = bp.add(n);
                }
                v128_store(out_row.add(j) as *mut v128, c0);
                v128_store(out_row.add(j + 4) as *mut v128, c1);
                v128_store(out_row.add(j + 8) as *mut v128, c2);
                v128_store(out_row.add(j + 12) as *mut v128, c3);
                j += 16;
            }
            while j + 4 <= n {
                let mut c0 = f32x4_splat(0.0);
                let mut bp = b.add(j);
                for inner in 0..k {
                    let v = f32x4_splat(*a_row.add(inner));
                    c0 = f32x4_add(c0, f32x4_mul(v, v128_load(bp as *const v128)));
                    bp = bp.add(n);
                }
                v128_store(out_row.add(j) as *mut v128, c0);
                j += 4;
            }
            for column in j..n {
                *out_row.add(column) = super::dot(a_row, b, k, n, column);
            }
        }
    }

    /// Remaining `m - m4` (`<= 3`) rows for f16 `b` (`n % 16 == 0`), either
    /// packed `[n/16, k, 16]` or row-major `[k, n]`.
    unsafe fn tail_rows_f16(
        a: *const f32,
        b: *const u16,
        packed: bool,
        finite: bool,
        out: *mut f32,
        (m, k, n): (usize, usize, usize),
        m4: usize,
    ) {
        let rows = m - m4;
        let panels = n / NR;
        for q in 0..panels {
            let col = q * NR;
            let mut acc = [[f32x4_splat(0.0); 4]; 3];
            let mut bp = if packed {
                b.add(q * k * NR)
            } else {
                b.add(col)
            };
            let stride = if packed { NR } else { n };
            for inner in 0..k {
                let (w0, w1) = if finite {
                    (
                        widen8_finite(v128_load(bp as *const v128)),
                        widen8_finite(v128_load(bp.add(8) as *const v128)),
                    )
                } else {
                    (
                        widen8(v128_load(bp as *const v128)),
                        widen8(v128_load(bp.add(8) as *const v128)),
                    )
                };
                for r in 0..rows {
                    let v = f32x4_splat(*a.add((m4 + r) * k + inner));
                    acc[r][0] = f32x4_add(acc[r][0], f32x4_mul(v, w0[0]));
                    acc[r][1] = f32x4_add(acc[r][1], f32x4_mul(v, w0[1]));
                    acc[r][2] = f32x4_add(acc[r][2], f32x4_mul(v, w1[0]));
                    acc[r][3] = f32x4_add(acc[r][3], f32x4_mul(v, w1[1]));
                }
                bp = bp.add(stride);
            }
            for r in 0..rows {
                let dst = out.add((m4 + r) * n + col);
                v128_store(dst as *mut v128, acc[r][0]);
                v128_store(dst.add(4) as *mut v128, acc[r][1]);
                v128_store(dst.add(8) as *mut v128, acc[r][2]);
                v128_store(dst.add(12) as *mut v128, acc[r][3]);
            }
        }
    }

    /// Runs `a @ b_packed` where `b_packed` holds `n / 16` full `[k, 16]` panels
    /// followed by an optional `[k, tail_stride]` panel (`tail_stride = ceil((n%16)/4)*4`)
    /// for any `m`, `k`, `n` with zero `b` repacking.
    pub(super) unsafe fn gemm_f32_packed_any(
        a: *const f32,
        b_packed: *const f32,
        out: *mut f32,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if k == 0 {
            std::slice::from_raw_parts_mut(out, m * n).fill(0.0);
            return;
        }
        let full_panels = n / NR;
        let rem = n % NR;
        let tail_stride = rem.div_ceil(4) * 4;
        let m4 = m - m % 4;
        if m4 > 0 && n > 0 {
            PACKS.with(|packs| {
                let (apack, _) = &mut *packs.borrow_mut();
                apack.resize(KC.min(k) * MC.min(m4), 0.0);
                // Full 16-column panels in NC-sized groups.
                for jc_panel in (0..full_panels).step_by(NC / NR) {
                    let p_count = (NC / NR).min(full_panels - jc_panel);
                    let has_tail =
                        rem > 0 && jc_panel + p_count == full_panels && p_count < NC / NR;
                    for pc in (0..k).step_by(KC) {
                        let kc = KC.min(k - pc);
                        for ic in (0..m4).step_by(MC) {
                            let mc = MC.min(m4 - ic);
                            for r in (0..mc).step_by(4) {
                                pack_a4(
                                    a.add((ic + r) * k + pc),
                                    k,
                                    kc,
                                    apack.as_mut_ptr().add(r * kc),
                                );
                            }
                            for q in 0..p_count {
                                let panel_idx = jc_panel + q;
                                let bp = b_packed.add((panel_idx * k + pc) * NR);
                                let col = panel_idx * NR;
                                for r in (0..mc).step_by(4) {
                                    kernel_4x16(
                                        kc,
                                        apack.as_ptr().add(r * kc),
                                        bp,
                                        out.add((ic + r) * n + col),
                                        n,
                                        pc == 0,
                                    );
                                }
                            }
                            if has_tail {
                                let bp = b_packed.add(full_panels * k * NR + pc * tail_stride);
                                let col = full_panels * NR;
                                for r in (0..mc).step_by(4) {
                                    if rem > 8 {
                                        kernel_4x_partial::<3>(
                                            kc,
                                            apack.as_ptr().add(r * kc),
                                            bp,
                                            out.add((ic + r) * n + col),
                                            n,
                                            rem,
                                            pc == 0,
                                        );
                                    } else if rem > 4 {
                                        kernel_4x_partial::<2>(
                                            kc,
                                            apack.as_ptr().add(r * kc),
                                            bp,
                                            out.add((ic + r) * n + col),
                                            n,
                                            rem,
                                            pc == 0,
                                        );
                                    } else {
                                        kernel_4x_partial::<1>(
                                            kc,
                                            apack.as_ptr().add(r * kc),
                                            bp,
                                            out.add((ic + r) * n + col),
                                            n,
                                            rem,
                                            pc == 0,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                // Tail-only case (when full_panels == 0 or full_panels was an exact multiple of NC/NR).
                if rem > 0 && (full_panels == 0 || full_panels.is_multiple_of(NC / NR)) {
                    let col = full_panels * NR;
                    for pc in (0..k).step_by(KC) {
                        let kc = KC.min(k - pc);
                        let bp = b_packed.add(full_panels * k * NR + pc * tail_stride);
                        for ic in (0..m4).step_by(MC) {
                            let mc = MC.min(m4 - ic);
                            for r in (0..mc).step_by(4) {
                                pack_a4(
                                    a.add((ic + r) * k + pc),
                                    k,
                                    kc,
                                    apack.as_mut_ptr().add(r * kc),
                                );
                            }
                            for r in (0..mc).step_by(4) {
                                if rem > 8 {
                                    kernel_4x_partial::<3>(
                                        kc,
                                        apack.as_ptr().add(r * kc),
                                        bp,
                                        out.add((ic + r) * n + col),
                                        n,
                                        rem,
                                        pc == 0,
                                    );
                                } else if rem > 4 {
                                    kernel_4x_partial::<2>(
                                        kc,
                                        apack.as_ptr().add(r * kc),
                                        bp,
                                        out.add((ic + r) * n + col),
                                        n,
                                        rem,
                                        pc == 0,
                                    );
                                } else {
                                    kernel_4x_partial::<1>(
                                        kc,
                                        apack.as_ptr().add(r * kc),
                                        bp,
                                        out.add((ic + r) * n + col),
                                        n,
                                        rem,
                                        pc == 0,
                                    );
                                }
                            }
                        }
                    }
                }
            });
        }
        if m4 < m {
            let rows = m - m4;
            for q in 0..full_panels {
                let col = q * NR;
                let mut acc = [[f32x4_splat(0.0); 4]; 3];
                let mut bp = b_packed.add(q * k * NR);
                for inner in 0..k {
                    let x0 = v128_load(bp as *const v128);
                    let x1 = v128_load(bp.add(4) as *const v128);
                    let x2 = v128_load(bp.add(8) as *const v128);
                    let x3 = v128_load(bp.add(12) as *const v128);
                    for r in 0..rows {
                        let v = f32x4_splat(*a.add((m4 + r) * k + inner));
                        acc[r][0] = f32x4_add(acc[r][0], f32x4_mul(v, x0));
                        acc[r][1] = f32x4_add(acc[r][1], f32x4_mul(v, x1));
                        acc[r][2] = f32x4_add(acc[r][2], f32x4_mul(v, x2));
                        acc[r][3] = f32x4_add(acc[r][3], f32x4_mul(v, x3));
                    }
                    bp = bp.add(NR);
                }
                for r in 0..rows {
                    let dst = out.add((m4 + r) * n + col);
                    v128_store(dst as *mut v128, acc[r][0]);
                    v128_store(dst.add(4) as *mut v128, acc[r][1]);
                    v128_store(dst.add(8) as *mut v128, acc[r][2]);
                    v128_store(dst.add(12) as *mut v128, acc[r][3]);
                }
            }
            if rem > 0 {
                let col = full_panels * NR;
                let vecs = tail_stride / 4;
                let mut acc = [[f32x4_splat(0.0); 3]; 3];
                let mut bp = b_packed.add(full_panels * k * NR);
                for inner in 0..k {
                    let mut x = [f32x4_splat(0.0); 3];
                    for v in 0..vecs {
                        x[v] = v128_load(bp.add(4 * v) as *const v128);
                    }
                    for r in 0..rows {
                        let sv = f32x4_splat(*a.add((m4 + r) * k + inner));
                        for v in 0..vecs {
                            acc[r][v] = f32x4_add(acc[r][v], f32x4_mul(sv, x[v]));
                        }
                    }
                    bp = bp.add(tail_stride);
                }
                let full_v = rem / 4;
                let rem_s = rem % 4;
                for r in 0..rows {
                    let dst = out.add((m4 + r) * n + col);
                    for v in 0..full_v {
                        v128_store(dst.add(4 * v) as *mut v128, acc[r][v]);
                    }
                    if rem_s > 0 {
                        let mut tmp = [0.0f32; 4];
                        v128_store(tmp.as_mut_ptr() as *mut v128, acc[r][full_v]);
                        for t in 0..rem_s {
                            *dst.add(4 * full_v + t) = tmp[t];
                        }
                    }
                }
            }
        }
    }
}

/// A fixed `b` operand of `matmul`, `[k, n]` row-major. On wasm32 it can
/// hold the bits of f16 values, which widen as the kernel packs them, so
/// WASM memory keeps half the bytes.
pub(crate) enum Matrix {
    F32(Vec<f32>),
    /// Pre-packed f32 panels (`n / 16` full `[k, 16]` panels + optional padded tail panel).
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    F32Packed {
        data: Vec<f32>,
        len: usize,
    },
    #[cfg(target_arch = "wasm32")]
    F16(Vec<u16>),
    /// Pre-packed `[n / 16, k, 16]` f16 bits (same byte size as `F16`).
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    F16Packed {
        bits: Vec<u16>,
        finite: bool,
    },
}

/// The values of a `Matrix`, or of part of one.
#[derive(Clone, Copy)]
pub(crate) enum MatrixRef<'a> {
    F32(&'a [f32]),
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    F32Packed {
        data: &'a [f32],
        len: usize,
    },
    #[cfg(target_arch = "wasm32")]
    F16(&'a [u16]),
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    F16Packed {
        bits: &'a [u16],
        finite: bool,
    },
}

impl Matrix {
    pub(crate) fn as_ref(&self) -> MatrixRef<'_> {
        match self {
            Matrix::F32(values) => MatrixRef::F32(values),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Matrix::F32Packed { data, len } => MatrixRef::F32Packed { data, len: *len },
            #[cfg(target_arch = "wasm32")]
            Matrix::F16(bits) => MatrixRef::F16(bits),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Matrix::F16Packed { bits, finite } => MatrixRef::F16Packed {
                bits,
                finite: *finite,
            },
        }
    }

    /// On wasm32+simd128, repacks an `[k, n]` row-major f16 weight matrix
    /// into `[n / 16, k, 16]` panels when `n % 16 == 0`.
    pub(crate) fn pack_for_matmul(self, _k: usize, _n: usize) -> Self {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Matrix::F16(bits) = self {
            if _n > 0 && _n.is_multiple_of(simd128::NR) && bits.len() == _k * _n {
                let panels = _n / simd128::NR;
                let mut packed = vec![0u16; _k * _n];
                let mut finite = true;
                for q in 0..panels {
                    let col = q * simd128::NR;
                    let dst_base = q * _k * simd128::NR;
                    for p in 0.._k {
                        let src = &bits[p * _n + col..p * _n + col + simd128::NR];
                        let dst = &mut packed
                            [dst_base + p * simd128::NR..dst_base + (p + 1) * simd128::NR];
                        for (&v, out) in src.iter().zip(dst.iter_mut()) {
                            if (v & 0x7fff) >= 0x7c00 {
                                finite = false;
                            }
                            *out = v;
                        }
                    }
                }
                return Matrix::F16Packed {
                    bits: packed,
                    finite,
                };
            }
            return Matrix::F16(bits);
        }
        self
    }
}

impl<'a> MatrixRef<'a> {
    pub(crate) fn len(self) -> usize {
        match self {
            MatrixRef::F32(values) => values.len(),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            MatrixRef::F32Packed { len, .. } => len,
            #[cfg(target_arch = "wasm32")]
            MatrixRef::F16(bits) => bits.len(),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            MatrixRef::F16Packed { bits, .. } => bits.len(),
        }
    }

    pub(crate) fn slice(self, range: std::ops::Range<usize>) -> MatrixRef<'a> {
        match self {
            MatrixRef::F32(values) => MatrixRef::F32(&values[range]),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            MatrixRef::F32Packed { .. } => unreachable!("cannot slice packed matrix"),
            #[cfg(target_arch = "wasm32")]
            MatrixRef::F16(bits) => MatrixRef::F16(&bits[range]),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            MatrixRef::F16Packed { .. } => unreachable!("cannot slice packed matrix"),
        }
    }

    /// `[rows, columns]` to `[columns, rows]`, in the same format (and
    /// panel-packed on wasm32+simd128).
    pub(crate) fn transposed(self, rows: usize, columns: usize) -> Matrix {
        #[allow(dead_code)]
        fn transpose<T: Copy + Default>(values: &[T], rows: usize, columns: usize) -> Vec<T> {
            assert_eq!(values.len(), rows * columns, "matrix shape");
            let mut out = vec![T::default(); rows * columns];
            for row in 0..rows {
                for (column, &value) in values[row * columns..(row + 1) * columns]
                    .iter()
                    .enumerate()
                {
                    out[column * rows + row] = value;
                }
            }
            out
        }
        match self {
            MatrixRef::F32(values) => {
                assert_eq!(values.len(), rows * columns, "matrix shape");
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                if rows > 0 && columns > 0 {
                    let full_panels = rows / simd128::NR;
                    let rem = rows % simd128::NR;
                    let tail_stride = rem.div_ceil(4) * 4;
                    let total = full_panels * columns * simd128::NR + columns * tail_stride;
                    let mut packed = vec![0.0f32; total];
                    for q in 0..full_panels {
                        let dst_base = q * columns * simd128::NR;
                        for lane in 0..simd128::NR {
                            let src = &values[(q * simd128::NR + lane) * columns
                                ..(q * simd128::NR + lane + 1) * columns];
                            for (p, &v) in src.iter().enumerate() {
                                packed[dst_base + p * simd128::NR + lane] = v;
                            }
                        }
                    }
                    if rem > 0 {
                        let dst_base = full_panels * columns * simd128::NR;
                        for lane in 0..rem {
                            let src = &values[(full_panels * simd128::NR + lane) * columns
                                ..(full_panels * simd128::NR + lane + 1) * columns];
                            for (p, &v) in src.iter().enumerate() {
                                packed[dst_base + p * tail_stride + lane] = v;
                            }
                        }
                    }
                    return Matrix::F32Packed {
                        data: packed,
                        len: rows * columns,
                    };
                }
                Matrix::F32(transpose(values, rows, columns))
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            MatrixRef::F32Packed { .. } => unreachable!("cannot transpose packed matrix"),
            #[cfg(target_arch = "wasm32")]
            MatrixRef::F16(bits) => {
                assert_eq!(bits.len(), rows * columns, "matrix shape");
                #[cfg(target_feature = "simd128")]
                if rows > 0 && rows.is_multiple_of(simd128::NR) {
                    // Transpose [n=rows, k=columns] directly into [n/16, k, 16]!
                    let panels = rows / simd128::NR;
                    let mut packed = vec![0u16; rows * columns];
                    let mut finite = true;
                    for q in 0..panels {
                        let dst_base = q * columns * simd128::NR;
                        for lane in 0..simd128::NR {
                            let src = &bits[(q * simd128::NR + lane) * columns
                                ..(q * simd128::NR + lane + 1) * columns];
                            for (p, &v) in src.iter().enumerate() {
                                if (v & 0x7fff) >= 0x7c00 {
                                    finite = false;
                                }
                                packed[dst_base + p * simd128::NR + lane] = v;
                            }
                        }
                    }
                    return Matrix::F16Packed {
                        bits: packed,
                        finite,
                    };
                }
                Matrix::F16(transpose(bits, rows, columns))
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            MatrixRef::F16Packed { .. } => unreachable!("cannot transpose packed matrix"),
        }
    }
}

/// `matmul` with a fixed `b`. On wasm32 an f16 `b` goes to the kernel as
/// it is, in one thread.
pub(crate) fn matmul_by(
    a: &[f32],
    b: MatrixRef<'_>,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    match b {
        MatrixRef::F32(b) => matmul(a, b, out, m, k, n),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        MatrixRef::F32Packed { data, len } => {
            assert_eq!(a.len(), m * k);
            assert_eq!(len, k * n);
            assert_eq!(out.len(), m * n);
            // SAFETY: lengths are checked and the kernel writes only `out`.
            unsafe {
                simd128::gemm_f32_packed_any(a.as_ptr(), data.as_ptr(), out.as_mut_ptr(), m, k, n);
            }
        }
        #[cfg(target_arch = "wasm32")]
        MatrixRef::F16(b) => {
            assert_eq!(a.len(), m * k);
            assert_eq!(b.len(), k * n);
            assert_eq!(out.len(), m * n);
            // SAFETY: the lengths are checked and the kernel writes only `out`.
            unsafe { stemsplits_gemm_f16(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), m, k, n) }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        MatrixRef::F16Packed { bits, finite } => {
            assert_eq!(a.len(), m * k);
            assert_eq!(bits.len(), k * n);
            assert_eq!(out.len(), m * n);
            assert_eq!(n % simd128::NR, 0);
            // SAFETY: the lengths are checked and the kernel writes only `out`.
            unsafe {
                stemsplits_gemm_f16_packed(
                    a.as_ptr(),
                    bits.as_ptr(),
                    finite,
                    out.as_mut_ptr(),
                    m,
                    k,
                    n,
                )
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

    /// On wasm32 (without relaxed-simd FMA) each output is the sum of its
    /// products in `k` order from zero, with a separate multiply and add. The
    /// shapes cross each cache block and each edge path of the kernel.
    #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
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

    /// Every f16 bit pattern widens to the f32 of `half`.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[test]
    fn widen_gives_the_f32_of_half_for_every_f16() {
        let bits: Vec<u16> = (0..=u16::MAX).collect();
        let mut wide = vec![0.0f32; bits.len()];
        simd128::widen(&bits, &mut wide);
        for (&bits, wide) in bits.iter().zip(&wide) {
            assert_eq!(
                wide.to_bits(),
                half::f16::from_bits(bits).to_f32().to_bits(),
                "{bits:04x}"
            );
        }
    }

    /// An f16 `b` gives the bits of the same `b` widened to f32, in the
    /// blocks and outside them.
    #[cfg(target_arch = "wasm32")]
    #[test]
    fn matmul_by_an_f16_matrix_gives_the_bits_of_its_f32_values() {
        for (m, k, n) in [(68, 600, 528), (64, 300, 1040), (37, 130, 19), (8, 0, 16)] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 2654435761) % 1999) as f32 / 999.0 - 1.0)
                .collect();
            let bits: Vec<u16> = (0..k * n)
                .map(|i| half::f16::from_f32(((i * 40503) % 997) as f32 / 497.0 - 1.0).to_bits())
                .collect();
            let wide: Vec<f32> = bits
                .iter()
                .map(|&b| half::f16::from_bits(b).to_f32())
                .collect();
            let mut expected = vec![0.0f32; m * n];
            matmul(&a, &wide, &mut expected, m, k, n);
            let mut got = vec![f32::NAN; m * n];
            matmul_by(&a, MatrixRef::F16(&bits), &mut got, m, k, n);
            let same = got
                .iter()
                .zip(&expected)
                .all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same, "{m}x{k}x{n}");
        }
    }

    /// Pre-packed `Matrix::F16Packed` and `Matrix::F32Packed` give the exact
    /// bits of `matmul` across full panels, partial panels (`n % 16 != 0`),
    /// and tail rows (`m % 4 != 0`).
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[test]
    fn packed_matrices_give_the_bits_of_f32_matmul() {
        for (m, k, n) in [(68, 300, 528), (37, 130, 24), (17, 96, 12), (9, 48, 6)] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 2654435761) % 1999) as f32 / 999.0 - 1.0)
                .collect();
            let b: Vec<f32> = (0..k * n)
                .map(|i| ((i * 40503) % 997) as f32 / 497.0 - 1.0)
                .collect();
            let mut expected = vec![0.0f32; m * n];
            matmul(&a, &b, &mut expected, m, k, n);

            let packed_f32 = Matrix::F32(b.clone()).pack_for_matmul(k, n);
            let mut got = vec![f32::NAN; m * n];
            matmul_by(&a, packed_f32.as_ref(), &mut got, m, k, n);
            assert!(
                got.iter()
                    .zip(&expected)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "F32Packed {m}x{k}x{n}"
            );

            if n.is_multiple_of(16) {
                let bits: Vec<u16> = b
                    .iter()
                    .map(|&v| half::f16::from_f32(v).to_bits())
                    .collect();
                let wide: Vec<f32> = bits
                    .iter()
                    .map(|&v| half::f16::from_bits(v).to_f32())
                    .collect();
                matmul(&a, &wide, &mut expected, m, k, n);
                let packed_f16 = Matrix::F16(bits).pack_for_matmul(k, n);
                got.fill(f32::NAN);
                matmul_by(&a, packed_f16.as_ref(), &mut got, m, k, n);
                assert!(
                    got.iter()
                        .zip(&expected)
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                    "F16Packed {m}x{k}x{n}"
                );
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
