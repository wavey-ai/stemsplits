//! The primitive operations HTDemucs is made of, written to match PyTorch.
//!
//! Scalar and obvious first. A SIMD kernel replaces the hot ones later; the
//! reference activation tests are what make that safe.

// Numeric kernels read better with explicit index loops, and the convolutions
// carry their geometry as arguments rather than a config struct.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use crate::matmul::{matmul_by, Matrix, MatrixRef};
use crate::tensor::Tensor;
use stemsplits_model::Weights;

const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// `F.gelu`, the exact (`approximate = "none"`) form, in place.
pub fn gelu(mut x: Tensor) -> Tensor {
    crate::matmul::parallel_chunks(&mut x.data, gelu_in_place);
    x
}

fn gelu_one(value: f32) -> f32 {
    0.5 * value * (1.0 + libm::erff(value * FRAC_1_SQRT_2))
}

#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
fn gelu_in_place(values: &mut [f32]) {
    for value in values {
        *value = gelu_one(*value);
    }
}

/// `gelu_one` four values at a time with `neon_erf::erf4`.
#[cfg(target_arch = "aarch64")]
fn gelu_in_place(values: &mut [f32]) {
    use core::arch::aarch64::*;
    let mut chunks = values.chunks_exact_mut(4);
    for chunk in &mut chunks {
        if chunk.iter().any(|value| !value.is_finite()) {
            for value in chunk {
                *value = gelu_one(*value);
            }
            continue;
        }
        // SAFETY: NEON is part of the aarch64 base architecture, and the
        // chunk holds four values.
        unsafe {
            let v = vld1q_f32(chunk.as_ptr());
            let erf = neon_erf::erf4(vmulq_n_f32(v, FRAC_1_SQRT_2));
            let y = vmulq_f32(vmulq_n_f32(v, 0.5), vaddq_f32(vdupq_n_f32(1.0), erf));
            vst1q_f32(chunk.as_mut_ptr(), y);
        }
    }
    for value in chunks.into_remainder() {
        *value = gelu_one(*value);
    }
}

/// `gelu_one` four values at a time with `simd128_erf::erf4`, processing two
/// vectors in parallel on the common `|x| < 0.84375` fast path to hide `f32x4_div`
/// latency while staying bit-identical to `libm::erff`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn gelu_in_place(values: &mut [f32]) {
    use core::arch::wasm32::*;
    let frac = f32x4_splat(FRAC_1_SQRT_2);
    let half = f32x4_splat(0.5);
    let one = f32x4_splat(1.0);
    let abs_mask = u32x4_splat(0x7fff_ffff);
    let inf_bits = u32x4_splat(0x7f80_0000);
    let small_hi = u32x4_splat(0x3f58_0000);
    let tiny_hi = u32x4_splat(0x3180_0000);
    let mut i = 0;
    let len = values.len();
    // SAFETY: bounds checked by loop conditions.
    unsafe {
        let p = values.as_mut_ptr();
        while i + 8 <= len {
            let v0 = v128_load(p.add(i) as *const v128);
            let v1 = v128_load(p.add(i + 4) as *const v128);
            let x0 = f32x4_mul(v0, frac);
            let x1 = f32x4_mul(v1, frac);
            let ix0 = v128_and(x0, abs_mask);
            let ix1 = v128_and(x1, abs_mask);
            // Common path: all 8 scaled values are in [2^-28, 0.84375).
            let both_small = v128_and(u32x4_lt(ix0, small_hi), u32x4_lt(ix1, small_hi));
            let any_tiny = v128_or(u32x4_lt(ix0, tiny_hi), u32x4_lt(ix1, tiny_hi));
            if u32x4_all_true(both_small) && !v128_any_true(any_tiny) {
                let (e0, e1) = simd128_erf::erf4_small_pair(x0, x1);
                let y0 = f32x4_mul(f32x4_mul(v0, half), f32x4_add(one, e0));
                let y1 = f32x4_mul(f32x4_mul(v1, half), f32x4_add(one, e1));
                v128_store(p.add(i) as *mut v128, y0);
                v128_store(p.add(i + 4) as *mut v128, y1);
                i += 8;
                continue;
            }
            for off in [0usize, 4] {
                let v = if off == 0 { v0 } else { v1 };
                let av = v128_and(v, abs_mask);
                if u32x4_all_true(u32x4_lt(av, inf_bits)) {
                    let x = if off == 0 { x0 } else { x1 };
                    let erf = simd128_erf::erf4(x);
                    let y = f32x4_mul(f32x4_mul(v, half), f32x4_add(one, erf));
                    v128_store(p.add(i + off) as *mut v128, y);
                } else {
                    for lane in 0..4 {
                        let ptr = p.add(i + off + lane);
                        *ptr = gelu_one(*ptr);
                    }
                }
            }
            i += 8;
        }
        while i + 4 <= len {
            let v = v128_load(p.add(i) as *const v128);
            let av = v128_and(v, abs_mask);
            if u32x4_all_true(u32x4_lt(av, inf_bits)) {
                let erf = simd128_erf::erf4(f32x4_mul(v, frac));
                let y = f32x4_mul(f32x4_mul(v, half), f32x4_add(one, erf));
                v128_store(p.add(i) as *mut v128, y);
            } else {
                for lane in 0..4 {
                    let ptr = p.add(i + lane);
                    *ptr = gelu_one(*ptr);
                }
            }
            i += 4;
        }
    }
    while i < len {
        values[i] = gelu_one(values[i]);
        i += 1;
    }
}

/// `libm::erff` and the `libm::expf` it calls, in SIMD128: the operations of
/// `neon_erf`, lane for lane. Each lane gives the bits of `libm::erff`. The
/// lanes must be finite.
// The constants keep the digits of `libm`, so each f32 is the same.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::excessive_precision)]
pub(crate) mod simd128_erf {
    use core::arch::wasm32::*;

    const ERX: f32 = 8.4506291151e-01;
    const EFX8: f32 = 1.0270333290e+00;
    const PP: [f32; 5] = [
        1.2837916613e-01,
        -3.2504209876e-01,
        -2.8481749818e-02,
        -5.7702702470e-03,
        -2.3763017452e-05,
    ];
    const QQ: [f32; 5] = [
        3.9791721106e-01,
        6.5022252500e-02,
        5.0813062117e-03,
        1.3249473704e-04,
        -3.9602282413e-06,
    ];
    const PA: [f32; 7] = [
        -2.3621185683e-03,
        4.1485610604e-01,
        -3.7220788002e-01,
        3.1834661961e-01,
        -1.1089469492e-01,
        3.5478305072e-02,
        -2.1663755178e-03,
    ];
    const QA: [f32; 6] = [
        1.0642088205e-01,
        5.4039794207e-01,
        7.1828655899e-02,
        1.2617121637e-01,
        1.3637083583e-02,
        1.1984500103e-02,
    ];
    const RA: [f32; 8] = [
        -9.8649440333e-03,
        -6.9385856390e-01,
        -1.0558626175e+01,
        -6.2375331879e+01,
        -1.6239666748e+02,
        -1.8460508728e+02,
        -8.1287437439e+01,
        -9.8143291473e+00,
    ];
    const SA: [f32; 8] = [
        1.9651271820e+01,
        1.3765776062e+02,
        4.3456588745e+02,
        6.4538726807e+02,
        4.2900814819e+02,
        1.0863500214e+02,
        6.5702495575e+00,
        -6.0424413532e-02,
    ];
    const RB: [f32; 7] = [
        -9.8649431020e-03,
        -7.9928326607e-01,
        -1.7757955551e+01,
        -1.6063638306e+02,
        -6.3756646729e+02,
        -1.0250950928e+03,
        -4.8351919556e+02,
    ];
    const SB: [f32; 7] = [
        3.0338060379e+01,
        3.2579251099e+02,
        1.5367296143e+03,
        3.1998581543e+03,
        2.5530502930e+03,
        4.7452853394e+02,
        -2.2440952301e+01,
    ];

    #[inline(always)]
    fn n(value: f32) -> v128 {
        f32x4_splat(value)
    }

    #[inline(always)]
    fn add(a: v128, b: v128) -> v128 {
        f32x4_add(a, b)
    }

    #[inline(always)]
    fn mul(a: v128, b: v128) -> v128 {
        f32x4_mul(a, b)
    }

    /// `c[0] + s * (c[1] + s * (... + s * c[last]))`, innermost first.
    #[inline(always)]
    fn horner(s: v128, c: &[f32]) -> v128 {
        let mut acc = n(c[c.len() - 1]);
        for &coefficient in c[..c.len() - 1].iter().rev() {
            acc = add(n(coefficient), mul(s, acc));
        }
        acc
    }

    /// `1 + s * (c[0] + s * (... + s * c[last]))`.
    #[inline(always)]
    fn one_plus(s: v128, c: &[f32]) -> v128 {
        add(n(1.0), mul(s, horner(s, c)))
    }

    /// `libm::expf` for `|x| < 87.33` with a result above 2^-126.
    #[inline(always)]
    fn expf4(x: v128) -> v128 {
        const LN2_HI: f32 = 6.9314575195e-01;
        const LN2_LO: f32 = 1.4286067653e-06;
        const INV_LN2: f32 = 1.4426950216e+00;
        const P1: f32 = 1.6666625440e-1;
        const P2: f32 = -2.7667332906e-3;
        let sign = u32x4_shr(x, 31);
        let hx = v128_and(x, u32x4_splat(0x7fff_ffff));
        // k for |x| > 1.5 ln 2: `(INV_LN2 * x + HALF[sign]) as i32`.
        let half = v128_bitselect(n(0.5), n(-0.5), u32x4_eq(sign, u32x4_splat(0)));
        let k_far = i32x4_trunc_sat_f32x4(add(mul(n(INV_LN2), x), half));
        // k for 0.5 ln 2 < |x| <= 1.5 ln 2: `1 - sign - sign`.
        let k_near = i32x4_sub(i32x4_sub(i32x4_splat(1), sign), sign);
        let far = u32x4_gt(hx, u32x4_splat(0x3f85_1592));
        let reduce = u32x4_gt(hx, u32x4_splat(0x3eb1_7218));
        let k = v128_bitselect(k_far, k_near, far);
        let k = v128_bitselect(k, i32x4_splat(0), reduce);
        let kf = f32x4_convert_i32x4(k);
        let hi_reduced = f32x4_sub(x, mul(kf, n(LN2_HI)));
        let lo_reduced = mul(kf, n(LN2_LO));
        let hi = v128_bitselect(hi_reduced, x, reduce);
        let lo = v128_bitselect(lo_reduced, n(0.0), reduce);
        let r = v128_bitselect(f32x4_sub(hi_reduced, lo_reduced), x, reduce);
        let xx = mul(r, r);
        let c = f32x4_sub(r, mul(xx, add(n(P1), mul(xx, n(P2)))));
        let q = f32x4_div(mul(r, c), f32x4_sub(n(2.0), c));
        let y = add(n(1.0), add(f32x4_sub(q, lo), hi));
        // `scalbnf(y, k)` for k in the normal range.
        let scale = i32x4_shl(i32x4_add(k, i32x4_splat(0x7f)), 23);
        let y = mul(y, scale);
        // |x| <= 2^-14: `1 + x`.
        let tiny = u32x4_le(hx, u32x4_splat(0x3900_0000));
        v128_bitselect(add(n(1.0), x), y, tiny)
    }

    /// Fast path for two vectors whose lanes all lie in `[2^-28, 0.84375)`.
    /// Interleaves the Horner chains and divisions to double ILP while
    /// producing the exact bits of `libm::erff`.
    #[inline(always)]
    pub(crate) fn erf4_small_pair(x0: v128, x1: v128) -> (v128, v128) {
        let z0 = mul(x0, x0);
        let z1 = mul(x1, x1);
        let r0 = horner(z0, &PP);
        let r1 = horner(z1, &PP);
        let s0 = one_plus(z0, &QQ);
        let s1 = one_plus(z1, &QQ);
        let q0 = f32x4_div(r0, s0);
        let q1 = f32x4_div(r1, s1);
        (add(x0, mul(x0, q0)), add(x1, mul(x1, q1)))
    }

    #[inline(always)]
    pub(crate) fn erf4(x: v128) -> v128 {
        let ix = v128_and(x, u32x4_splat(0x7fff_ffff));
        let sign_bit = v128_and(x, u32x4_splat(0x8000_0000));
        let ax = ix;

        let is_small = u32x4_lt(ix, u32x4_splat(0x3f58_0000));
        // |x| < 0.84375.
        let z = mul(x, x);
        let r = horner(z, &PP);
        let s = one_plus(z, &QQ);
        let small = add(x, mul(x, f32x4_div(r, s)));
        let is_tiny = u32x4_lt(ix, u32x4_splat(0x3180_0000));
        let small = if v128_any_true(is_tiny) {
            let tiny = mul(add(mul(n(8.0), x), mul(n(EFX8), x)), n(0.125));
            v128_bitselect(tiny, small, is_tiny)
        } else {
            small
        };
        if u32x4_all_true(is_small) {
            return small;
        }

        let is_lt_125 = u32x4_lt(ix, u32x4_splat(0x3fa0_0000));
        // |x| < 1.25: `1 - erfc1(x)`.
        let erfc1 = if v128_any_true(v128_andnot(is_lt_125, is_small)) {
            let s1 = f32x4_sub(ax, n(1.0));
            let p = horner(s1, &PA);
            let q = one_plus(s1, &QA);
            f32x4_sub(n(1.0 - ERX), f32x4_div(p, q))
        } else {
            n(0.0)
        };
        // Each lane below 1.25 takes one of the branches above, so the
        // result is complete here.
        if u32x4_all_true(is_lt_125) {
            let large = v128_xor(f32x4_sub(n(1.0), erfc1), sign_bit);
            return v128_bitselect(small, large, is_small);
        }

        let is_lt_6 = u32x4_lt(ix, u32x4_splat(0x40c0_0000));
        let needs_erfc2 = v128_andnot(is_lt_6, is_lt_125);
        let erfc2 = if v128_any_true(needs_erfc2) {
            // |x| < 6: `1 - erfc2(x)`.
            let s2 = f32x4_div(n(1.0), mul(ax, ax));
            let near = u32x4_lt(ix, u32x4_splat(0x4036_db6d));
            let (r2, big_s) = if u32x4_all_true(v128_or(near, v128_not(needs_erfc2))) {
                (horner(s2, &RA), one_plus(s2, &SA))
            } else if !v128_any_true(v128_and(near, needs_erfc2)) {
                (horner(s2, &RB), one_plus(s2, &SB))
            } else {
                (
                    v128_bitselect(horner(s2, &RA), horner(s2, &RB), near),
                    v128_bitselect(one_plus(s2, &SA), one_plus(s2, &SB), near),
                )
            };
            let z2 = v128_and(ix, u32x4_splat(0xffff_e000));
            let first = expf4(f32x4_sub(mul(f32x4_neg(z2), z2), n(0.5625)));
            let second = expf4(add(
                mul(f32x4_sub(z2, ax), add(z2, ax)),
                f32x4_div(r2, big_s),
            ));
            f32x4_div(mul(first, second), ax)
        } else {
            n(0.0)
        };
        let erfc = v128_bitselect(erfc1, erfc2, is_lt_125);
        let large = f32x4_sub(n(1.0), erfc);
        // |x| >= 6.
        let large = v128_bitselect(large, n(1.0 - f32::from_bits(0x0380_0000)), is_lt_6);
        // `-y` for a negative x.
        let large = v128_xor(large, sign_bit);

        v128_bitselect(small, large, is_small)
    }
}

/// `libm::erff` and the `libm::expf` it calls, in NEON. Each lane computes
/// every branch of `erff` with the same f32 operations in the same order,
/// and keeps the branch of its value, so each lane gives the bits of
/// `libm::erff`. The lanes must be finite.
// The constants keep the digits of `libm`, so each f32 is the same.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::excessive_precision)]
pub(crate) mod neon_erf {
    use core::arch::aarch64::*;

    const ERX: f32 = 8.4506291151e-01;
    const EFX8: f32 = 1.0270333290e+00;
    const PP: [f32; 5] = [
        1.2837916613e-01,
        -3.2504209876e-01,
        -2.8481749818e-02,
        -5.7702702470e-03,
        -2.3763017452e-05,
    ];
    const QQ: [f32; 5] = [
        3.9791721106e-01,
        6.5022252500e-02,
        5.0813062117e-03,
        1.3249473704e-04,
        -3.9602282413e-06,
    ];
    const PA: [f32; 7] = [
        -2.3621185683e-03,
        4.1485610604e-01,
        -3.7220788002e-01,
        3.1834661961e-01,
        -1.1089469492e-01,
        3.5478305072e-02,
        -2.1663755178e-03,
    ];
    const QA: [f32; 6] = [
        1.0642088205e-01,
        5.4039794207e-01,
        7.1828655899e-02,
        1.2617121637e-01,
        1.3637083583e-02,
        1.1984500103e-02,
    ];
    const RA: [f32; 8] = [
        -9.8649440333e-03,
        -6.9385856390e-01,
        -1.0558626175e+01,
        -6.2375331879e+01,
        -1.6239666748e+02,
        -1.8460508728e+02,
        -8.1287437439e+01,
        -9.8143291473e+00,
    ];
    const SA: [f32; 8] = [
        1.9651271820e+01,
        1.3765776062e+02,
        4.3456588745e+02,
        6.4538726807e+02,
        4.2900814819e+02,
        1.0863500214e+02,
        6.5702495575e+00,
        -6.0424413532e-02,
    ];
    const RB: [f32; 7] = [
        -9.8649431020e-03,
        -7.9928326607e-01,
        -1.7757955551e+01,
        -1.6063638306e+02,
        -6.3756646729e+02,
        -1.0250950928e+03,
        -4.8351919556e+02,
    ];
    const SB: [f32; 7] = [
        3.0338060379e+01,
        3.2579251099e+02,
        1.5367296143e+03,
        3.1998581543e+03,
        2.5530502930e+03,
        4.7452853394e+02,
        -2.2440952301e+01,
    ];

    #[inline(always)]
    unsafe fn n(value: f32) -> float32x4_t {
        vdupq_n_f32(value)
    }

    #[inline(always)]
    unsafe fn add(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        vaddq_f32(a, b)
    }

    #[inline(always)]
    unsafe fn mul(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        vmulq_f32(a, b)
    }

    /// `c[0] + s * (c[1] + s * (... + s * c[last]))`, innermost first.
    #[inline(always)]
    unsafe fn horner(s: float32x4_t, c: &[f32]) -> float32x4_t {
        let mut acc = n(c[c.len() - 1]);
        for &coefficient in c[..c.len() - 1].iter().rev() {
            acc = add(n(coefficient), mul(s, acc));
        }
        acc
    }

    /// `1 + s * (c[0] + s * (... + s * c[last]))`.
    #[inline(always)]
    unsafe fn one_plus(s: float32x4_t, c: &[f32]) -> float32x4_t {
        add(n(1.0), mul(s, horner(s, c)))
    }

    /// `libm::expf` for `|x| < 87.33` with a result above 2^-126.
    #[inline(always)]
    unsafe fn expf4(x: float32x4_t) -> float32x4_t {
        const LN2_HI: f32 = 6.9314575195e-01;
        const LN2_LO: f32 = 1.4286067653e-06;
        const INV_LN2: f32 = 1.4426950216e+00;
        const P1: f32 = 1.6666625440e-1;
        const P2: f32 = -2.7667332906e-3;
        let bits = vreinterpretq_u32_f32(x);
        let sign = vshrq_n_u32::<31>(bits);
        let hx = vandq_u32(bits, vdupq_n_u32(0x7fff_ffff));
        // k for |x| > 1.5 ln 2: `(INV_LN2 * x + HALF[sign]) as i32`.
        let half = vbslq_f32(vceqq_u32(sign, vdupq_n_u32(0)), n(0.5), n(-0.5));
        let k_far = vcvtq_s32_f32(add(mul(n(INV_LN2), x), half));
        // k for 0.5 ln 2 < |x| <= 1.5 ln 2: `1 - sign - sign`.
        let sign_i = vreinterpretq_s32_u32(sign);
        let k_near = vsubq_s32(vsubq_s32(vdupq_n_s32(1), sign_i), sign_i);
        let far = vcgtq_u32(hx, vdupq_n_u32(0x3f85_1592));
        let reduce = vcgtq_u32(hx, vdupq_n_u32(0x3eb1_7218));
        let k = vbslq_s32(far, k_far, k_near);
        let k = vbslq_s32(reduce, k, vdupq_n_s32(0));
        let kf = vcvtq_f32_s32(k);
        let hi_reduced = vsubq_f32(x, mul(kf, n(LN2_HI)));
        let lo_reduced = mul(kf, n(LN2_LO));
        let hi = vbslq_f32(reduce, hi_reduced, x);
        let lo = vbslq_f32(reduce, lo_reduced, n(0.0));
        let r = vbslq_f32(reduce, vsubq_f32(hi_reduced, lo_reduced), x);
        let xx = mul(r, r);
        let c = vsubq_f32(r, mul(xx, add(n(P1), mul(xx, n(P2)))));
        let q = vdivq_f32(mul(r, c), vsubq_f32(n(2.0), c));
        let y = add(n(1.0), add(vsubq_f32(q, lo), hi));
        // `scalbnf(y, k)` for k in the normal range.
        let scale = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k, vdupq_n_s32(0x7f))));
        let y = mul(y, scale);
        // |x| <= 2^-14: `1 + x`.
        let tiny = vcleq_u32(hx, vdupq_n_u32(0x3900_0000));
        vbslq_f32(tiny, add(n(1.0), x), y)
    }

    #[inline(always)]
    pub(crate) unsafe fn erf4(x: float32x4_t) -> float32x4_t {
        let bits = vreinterpretq_u32_f32(x);
        let ix = vandq_u32(bits, vdupq_n_u32(0x7fff_ffff));
        let sign_bit = vandq_u32(bits, vdupq_n_u32(0x8000_0000));
        let ax = vreinterpretq_f32_u32(ix);

        // |x| < 2^-28.
        let tiny = vmulq_n_f32(add(mul(n(8.0), x), mul(n(EFX8), x)), 0.125);
        // |x| < 0.84375.
        let z = mul(x, x);
        let r = horner(z, &PP);
        let s = one_plus(z, &QQ);
        let small = add(x, mul(x, vdivq_f32(r, s)));
        if vmaxvq_u32(ix) < 0x3f58_0000 {
            return vbslq_f32(vcltq_u32(ix, vdupq_n_u32(0x3180_0000)), tiny, small);
        }
        // |x| < 1.25: `1 - erfc1(x)`.
        let s1 = vsubq_f32(ax, n(1.0));
        let p = horner(s1, &PA);
        let q = one_plus(s1, &QA);
        let erfc1 = vsubq_f32(n(1.0 - ERX), vdivq_f32(p, q));
        // |x| < 6: `1 - erfc2(x)`.
        let s2 = vdivq_f32(n(1.0), mul(ax, ax));
        let near = vcltq_u32(ix, vdupq_n_u32(0x4036_db6d));
        let r2 = vbslq_f32(near, horner(s2, &RA), horner(s2, &RB));
        let big_s = vbslq_f32(near, one_plus(s2, &SA), one_plus(s2, &SB));
        let z2 = vreinterpretq_f32_u32(vandq_u32(ix, vdupq_n_u32(0xffff_e000)));
        let first = expf4(vsubq_f32(mul(vnegq_f32(z2), z2), n(0.5625)));
        let second = expf4(add(
            mul(vsubq_f32(z2, ax), add(z2, ax)),
            vdivq_f32(r2, big_s),
        ));
        let erfc2 = vdivq_f32(mul(first, second), ax);
        let erfc = vbslq_f32(vcltq_u32(ix, vdupq_n_u32(0x3fa0_0000)), erfc1, erfc2);
        let large = vsubq_f32(n(1.0), erfc);
        // |x| >= 6.
        let large = vbslq_f32(
            vcltq_u32(ix, vdupq_n_u32(0x40c0_0000)),
            large,
            n(1.0 - f32::from_bits(0x0380_0000)),
        );
        // `-y` for a negative x.
        let large = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(large), sign_bit));

        let result = vbslq_f32(vcltq_u32(ix, vdupq_n_u32(0x3f58_0000)), small, large);
        vbslq_f32(vcltq_u32(ix, vdupq_n_u32(0x3180_0000)), tiny, result)
    }
}

pub fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + exp(-value))
}

/// `e^x`. On wasm32, `f32::exp` is a slow software routine, so this is a
/// range reduction to `[-ln 2 / 2, ln 2 / 2]` and a degree-6 polynomial,
/// within about 1 ulp of it.
#[cfg(target_arch = "wasm32")]
#[inline]
pub fn exp(x: f32) -> f32 {
    if x < -87.33 {
        return 0.0;
    }
    if x > 88.72 {
        return f32::INFINITY;
    }
    if x.is_nan() {
        return x;
    }
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = (x - n * 0.693_145_75) - n * 1.428_606_8e-6;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    // 2^n for n in [-126, 127]; below that, scale in two steps.
    let n = n as i32;
    if n < -126 {
        return p
            * f32::from_bits(((n + 127 + 64) as u32) << 23)
            * f32::from_bits(((127 - 64) as u32) << 23);
    }
    p * f32::from_bits(((n + 127) as u32) << 23)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn exp(x: f32) -> f32 {
    x.exp()
}

/// `exp` of each value in place.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub fn exp_in_place(values: &mut [f32]) {
    use core::arch::wasm32::*;
    let mut chunks = values.chunks_exact_mut(4);
    for chunk in &mut chunks {
        // SAFETY: chunk holds four f32 values.
        unsafe {
            let x = v128_load(chunk.as_ptr() as *const v128);
            let in_range = v128_and(
                f32x4_ge(x, f32x4_splat(-87.33)),
                f32x4_le(x, f32x4_splat(88.0)),
            );
            if u32x4_all_true(in_range) {
                v128_store(chunk.as_mut_ptr() as *mut v128, exp4_normal(x));
            } else {
                for value in chunk {
                    *value = exp(*value);
                }
            }
        }
    }
    for value in chunks.into_remainder() {
        *value = exp(*value);
    }
}

/// Vectorized `ops::exp` for four lanes guaranteed to lie in `[-87.33, 88.0]`,
/// matching the scalar degree-6 polynomial bit for bit.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(crate) fn exp4_normal(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let n = f32x4_nearest(f32x4_mul(x, f32x4_splat(std::f32::consts::LOG2_E)));
    let r = f32x4_sub(
        f32x4_sub(x, f32x4_mul(n, f32x4_splat(0.693_145_75))),
        f32x4_mul(n, f32x4_splat(1.428_606_8e-6)),
    );
    let mut p = f32x4_add(
        f32x4_splat(1.0 / 120.0),
        f32x4_mul(r, f32x4_splat(1.0 / 720.0)),
    );
    p = f32x4_add(f32x4_splat(1.0 / 24.0), f32x4_mul(r, p));
    p = f32x4_add(f32x4_splat(1.0 / 6.0), f32x4_mul(r, p));
    p = f32x4_add(f32x4_splat(0.5), f32x4_mul(r, p));
    p = f32x4_add(f32x4_splat(1.0), f32x4_mul(r, p));
    p = f32x4_add(f32x4_splat(1.0), f32x4_mul(r, p));
    let ni = i32x4_trunc_sat_f32x4(n);
    let scale = i32x4_shl(i32x4_add(ni, i32x4_splat(127)), 23);
    f32x4_mul(p, scale)
}

/// Vectorized `ops::exp` for four finite non-positive lanes (`x <= 0.0`, as
/// in softmax after subtracting the row maximum). Matches `ops::exp` bit for bit.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(crate) fn exp4_nonpos(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let lo = f32x4_splat(-87.33);
    let mask = f32x4_ge(x, lo);
    let clamped = f32x4_max(x, lo);
    v128_and(exp4_normal(clamped), mask)
}

/// `exp` of each value in place.
#[cfg(not(any(
    all(target_arch = "aarch64", target_os = "linux"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub fn exp_in_place(values: &mut [f32]) {
    for value in values {
        *value = exp(*value);
    }
}

/// `exp` of each value in place, four values at a time. On Linux, `f32::exp`
/// is the glibc `expf` of ARM's optimized routines. This is the same
/// arithmetic in NEON: the same constants and table, and the same fused
/// multiply-adds. Values outside its fast range go to `f32::exp`.
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
pub fn exp_in_place(values: &mut [f32]) {
    let mut chunks = values.chunks_exact_mut(4);
    for chunk in &mut chunks {
        let input: [f32; 4] = [chunk[0], chunk[1], chunk[2], chunk[3]];
        if input.iter().all(|value| glibc_exp::in_fast_range(*value)) {
            // SAFETY: NEON is part of the aarch64 base architecture.
            chunk.copy_from_slice(&unsafe { glibc_exp::four(input) });
        } else {
            for value in chunk {
                *value = value.exp();
            }
        }
    }
    for value in chunks.into_remainder() {
        *value = value.exp();
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
pub(crate) mod glibc_exp {
    use core::arch::aarch64::*;

    /// `N / ln 2` with `N = 32`.
    const INV_LN2_N: f64 = f64::from_bits(0x4047_1547_652b_82fe);
    /// The polynomial, highest degree first.
    const C0: f64 = f64::from_bits(0x3ebc_6af8_4b91_2394);
    const C1: f64 = f64::from_bits(0x3f2e_bfce_50fa_c4f3);
    const C2: f64 = f64::from_bits(0x3f96_2e42_ff0c_52d6);
    /// `2^(i / 32)` with `i << 47` taken from the bits.
    const TABLE: [u64; 32] = [
        0x3ff0000000000000,
        0x3fefd9b0d3158574,
        0x3fefb5586cf9890f,
        0x3fef9301d0125b51,
        0x3fef72b83c7d517b,
        0x3fef54873168b9aa,
        0x3fef387a6e756238,
        0x3fef1e9df51fdee1,
        0x3fef06fe0a31b715,
        0x3feef1a7373aa9cb,
        0x3feedea64c123422,
        0x3feece086061892d,
        0x3feebfdad5362a27,
        0x3feeb42b569d4f82,
        0x3feeab07dd485429,
        0x3feea47eb03a5585,
        0x3feea09e667f3bcd,
        0x3fee9f75e8ec5f74,
        0x3feea11473eb0187,
        0x3feea589994cce13,
        0x3feeace5422aa0db,
        0x3feeb737b0cdc5e5,
        0x3feec49182a3f090,
        0x3feed503b23e255d,
        0x3feee89f995ad3ad,
        0x3feeff76f2fb5e47,
        0x3fef199bdd85529c,
        0x3fef3720dcef9069,
        0x3fef5818dcfba487,
        0x3fef7c97337b9b5f,
        0x3fefa4afa2a490da,
        0x3fefd0765b6e4540,
    ];

    /// glibc takes the fast path when the top 12 bits of `|x|` are at most
    /// those of 88.0.
    #[inline(always)]
    pub(crate) fn in_fast_range(x: f32) -> bool {
        (x.to_bits() >> 20) & 0x7ff <= 0x42a
    }

    #[inline(always)]
    unsafe fn two(x: float64x2_t) -> float64x2_t {
        let z = vmulq_f64(x, vdupq_n_f64(INV_LN2_N));
        let kd = vrndaq_f64(z);
        let ki = vcvtaq_s64_f64(z);
        let r = vsubq_f64(z, kd);
        let index = vandq_s64(ki, vdupq_n_s64(31));
        let table = vcombine_u64(
            vcreate_u64(TABLE[vgetq_lane_s64::<0>(index) as usize]),
            vcreate_u64(TABLE[vgetq_lane_s64::<1>(index) as usize]),
        );
        let s = vreinterpretq_f64_u64(vaddq_u64(
            table,
            vshlq_n_u64::<47>(vreinterpretq_u64_s64(ki)),
        ));
        let p = vfmaq_f64(vdupq_n_f64(C1), vdupq_n_f64(C0), r);
        let y = vfmaq_f64(vdupq_n_f64(1.0), vdupq_n_f64(C2), r);
        let y = vfmaq_f64(y, p, vmulq_f64(r, r));
        vmulq_f64(y, s)
    }

    /// `expf` of four values in the fast range.
    #[inline(always)]
    pub(crate) unsafe fn four(x: [f32; 4]) -> [f32; 4] {
        let x = vld1q_f32(x.as_ptr());
        let low = two(vcvt_f64_f32(vget_low_f32(x)));
        let high = two(vcvt_high_f64_f32(x));
        let y = vcvt_high_f32_f64(vcvt_f32_f64(low), high);
        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), y);
        out
    }
}

/// `F.glu(x, dim = 1)`: `a * sigmoid(b)` where the channel axis is split in
/// half. Works for any rank; the channel axis is the second.
///
/// The result goes over the first half of the channels, and the buffer then
/// shrinks to the result.
pub fn glu(mut x: Tensor) -> Tensor {
    let batch = x.dim(0);
    let channels = x.dim(1);
    let half = channels / 2;
    let spatial: usize = x.shape[2..].iter().product();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let one = f32x4_splat(1.0);
        let lo = f32x4_splat(-87.33);
        let hi = f32x4_splat(88.0);
        for index in 0..batch {
            for channel in 0..half {
                let a = (index * channels + channel) * spatial;
                let b = (index * channels + channel + half) * spatial;
                let destination = (index * half + channel) * spatial;
                let mut offset = 0;
                // SAFETY: `destination <= a < b` and all offsets stay in `x.data`.
                unsafe {
                    let base = x.data.as_mut_ptr();
                    while offset + 4 <= spatial {
                        let av = v128_load(base.add(a + offset) as *const v128);
                        let neg_b = f32x4_neg(v128_load(base.add(b + offset) as *const v128));
                        let in_range = v128_and(f32x4_ge(neg_b, lo), f32x4_le(neg_b, hi));
                        let y = if u32x4_all_true(in_range) {
                            let e = exp4_normal(neg_b);
                            f32x4_mul(av, f32x4_div(one, f32x4_add(one, e)))
                        } else {
                            let mut tmp = [0.0f32; 4];
                            for lane in 0..4 {
                                let av_s = *base.add(a + offset + lane);
                                let bv_s = *base.add(b + offset + lane);
                                tmp[lane] = av_s * (1.0 / (1.0 + exp(-bv_s)));
                            }
                            v128_load(tmp.as_ptr() as *const v128)
                        };
                        v128_store(base.add(destination + offset) as *mut v128, y);
                        offset += 4;
                    }
                }
                while offset < spatial {
                    let av = x.data[a + offset];
                    let bv = x.data[b + offset];
                    x.data[destination + offset] = av * (1.0 / (1.0 + exp(-bv)));
                    offset += 1;
                }
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        // `sigmoid` with its exponentials taken together, a block at a time.
        let mut gate = [0.0f32; 256];
        for index in 0..batch {
            for channel in 0..half {
                let a = (index * channels + channel) * spatial;
                let b = (index * channels + channel + half) * spatial;
                // The destination is at or before `a` and before every later
                // source, so each block is read before it is overwritten.
                let destination = (index * half + channel) * spatial;
                let mut offset = 0;
                while offset < spatial {
                    let count = gate.len().min(spatial - offset);
                    let gate = &mut gate[..count];
                    for (value, &b) in gate.iter_mut().zip(&x.data[b + offset..b + offset + count])
                    {
                        *value = -b;
                    }
                    exp_in_place(gate);
                    for (position, value) in gate.iter_mut().enumerate() {
                        *value = x.data[a + offset + position] * (1.0 / (1.0 + *value));
                    }
                    x.data[destination + offset..destination + offset + count]
                        .copy_from_slice(gate);
                    offset += count;
                }
            }
        }
    }
    x.data.truncate(batch * half * spatial);
    x.data.shrink_to_fit();
    x.shape[1] = half;
    x
}

/// Sums `values` in `f64` using four SIMD128 `f64x2` lanes.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn sum_f64_simd(values: &[f32]) -> f64 {
    use core::arch::wasm32::*;
    let mut s0 = f64x2_splat(0.0);
    let mut s1 = f64x2_splat(0.0);
    let mut s2 = f64x2_splat(0.0);
    let mut s3 = f64x2_splat(0.0);
    let mut i = 0;
    let len = values.len();
    // SAFETY: bounds checked by loop conditions.
    unsafe {
        let p = values.as_ptr();
        while i + 8 <= len {
            let v0 = v128_load(p.add(i) as *const v128);
            let v1 = v128_load(p.add(i + 4) as *const v128);
            s0 = f64x2_add(s0, f64x2_promote_low_f32x4(v0));
            s1 = f64x2_add(
                s1,
                f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(v0, v0)),
            );
            s2 = f64x2_add(s2, f64x2_promote_low_f32x4(v1));
            s3 = f64x2_add(
                s3,
                f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(v1, v1)),
            );
            i += 8;
        }
        while i + 4 <= len {
            let v0 = v128_load(p.add(i) as *const v128);
            s0 = f64x2_add(s0, f64x2_promote_low_f32x4(v0));
            s1 = f64x2_add(
                s1,
                f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(v0, v0)),
            );
            i += 4;
        }
    }
    let s = f64x2_add(f64x2_add(s0, s1), f64x2_add(s2, s3));
    let mut total = f64x2_extract_lane::<0>(s) + f64x2_extract_lane::<1>(s);
    while i < len {
        total += values[i] as f64;
        i += 1;
    }
    total
}

/// Sums `(v - mean)^2` in `f64` (with `v - mean` in `f32`, matching `group_norm`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn var_f32_delta_f64_simd(values: &[f32], mean: f32) -> f64 {
    use core::arch::wasm32::*;
    let mv = f32x4_splat(mean);
    let mut s0 = f64x2_splat(0.0);
    let mut s1 = f64x2_splat(0.0);
    let mut s2 = f64x2_splat(0.0);
    let mut s3 = f64x2_splat(0.0);
    let mut i = 0;
    let len = values.len();
    // SAFETY: bounds checked by loop conditions.
    unsafe {
        let p = values.as_ptr();
        while i + 8 <= len {
            let d0 = f32x4_sub(v128_load(p.add(i) as *const v128), mv);
            let d1 = f32x4_sub(v128_load(p.add(i + 4) as *const v128), mv);
            let q0 = f32x4_mul(d0, d0);
            let q1 = f32x4_mul(d1, d1);
            s0 = f64x2_add(s0, f64x2_promote_low_f32x4(q0));
            s1 = f64x2_add(
                s1,
                f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(q0, q0)),
            );
            s2 = f64x2_add(s2, f64x2_promote_low_f32x4(q1));
            s3 = f64x2_add(
                s3,
                f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(q1, q1)),
            );
            i += 8;
        }
        while i + 4 <= len {
            let d0 = f32x4_sub(v128_load(p.add(i) as *const v128), mv);
            let q0 = f32x4_mul(d0, d0);
            s0 = f64x2_add(s0, f64x2_promote_low_f32x4(q0));
            s1 = f64x2_add(
                s1,
                f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(q0, q0)),
            );
            i += 4;
        }
    }
    let s = f64x2_add(f64x2_add(s0, s1), f64x2_add(s2, s3));
    let mut total = f64x2_extract_lane::<0>(s) + f64x2_extract_lane::<1>(s);
    while i < len {
        let delta = values[i] - mean;
        total += (delta * delta) as f64;
        i += 1;
    }
    total
}

/// Sums `(v as f64 - mean)^2` in `f64`, matching `layer_norm` and `group_norm_sequence`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn var_f64_simd(values: &[f32], mean: f64) -> f64 {
    use core::arch::wasm32::*;
    let mv = f64x2_splat(mean);
    let mut s0 = f64x2_splat(0.0);
    let mut s1 = f64x2_splat(0.0);
    let mut s2 = f64x2_splat(0.0);
    let mut s3 = f64x2_splat(0.0);
    let mut i = 0;
    let len = values.len();
    // SAFETY: bounds checked by loop conditions.
    unsafe {
        let p = values.as_ptr();
        while i + 8 <= len {
            let v0 = v128_load(p.add(i) as *const v128);
            let v1 = v128_load(p.add(i + 4) as *const v128);
            let d0 = f64x2_sub(f64x2_promote_low_f32x4(v0), mv);
            let d1 = f64x2_sub(
                f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(v0, v0)),
                mv,
            );
            let d2 = f64x2_sub(f64x2_promote_low_f32x4(v1), mv);
            let d3 = f64x2_sub(
                f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(v1, v1)),
                mv,
            );
            s0 = f64x2_add(s0, f64x2_mul(d0, d0));
            s1 = f64x2_add(s1, f64x2_mul(d1, d1));
            s2 = f64x2_add(s2, f64x2_mul(d2, d2));
            s3 = f64x2_add(s3, f64x2_mul(d3, d3));
            i += 8;
        }
        while i + 4 <= len {
            let v0 = v128_load(p.add(i) as *const v128);
            let d0 = f64x2_sub(f64x2_promote_low_f32x4(v0), mv);
            let d1 = f64x2_sub(
                f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(v0, v0)),
                mv,
            );
            s0 = f64x2_add(s0, f64x2_mul(d0, d0));
            s1 = f64x2_add(s1, f64x2_mul(d1, d1));
            i += 4;
        }
    }
    let s = f64x2_add(f64x2_add(s0, s1), f64x2_add(s2, s3));
    let mut total = f64x2_extract_lane::<0>(s) + f64x2_extract_lane::<1>(s);
    while i < len {
        let delta = values[i] as f64 - mean;
        total += delta * delta;
        i += 1;
    }
    total
}

/// `nn.GroupNorm`: normalise over each group's channels and all spatial
/// positions, then scale per channel, in place. Used with one group by
/// DConv, so the whole channel axis and the time axis share a statistic.
pub fn group_norm(mut x: Tensor, groups: usize, weight: &[f32], bias: &[f32], eps: f32) -> Tensor {
    let batch = x.dim(0);
    let channels = x.dim(1);
    assert_eq!(
        channels % groups,
        0,
        "channels {channels} not divisible by {groups}"
    );
    let per_group = channels / groups;
    let spatial: usize = x.shape[2..].iter().product();
    let count = (per_group * spatial) as f32;
    for index in 0..batch {
        for group in 0..groups {
            let base = index * channels + group * per_group;
            let values = &mut x.data[base * spatial..(base + per_group) * spatial];
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            let mean = (sum_f64_simd(values) / count as f64) as f32;
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            let mean = {
                let mut sum = 0.0f64;
                for value in values.iter() {
                    sum += *value as f64;
                }
                (sum / count as f64) as f32
            };
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            let variance = var_f32_delta_f64_simd(values, mean);
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            let variance = {
                let mut variance = 0.0f64;
                for value in values.iter() {
                    let delta = *value - mean;
                    variance += (delta * delta) as f64;
                }
                variance
            };
            let inverse = 1.0 / ((variance / count as f64) as f32 + eps).sqrt();
            for (channel, plane) in values.chunks_mut(spatial).enumerate() {
                let global = group * per_group + channel;
                let (scale, shift) = (weight[global], bias[global]);
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    use core::arch::wasm32::*;
                    let mv = f32x4_splat(mean);
                    let iv = f32x4_splat(inverse);
                    let sv = f32x4_splat(scale);
                    let bv = f32x4_splat(shift);
                    let mut i = 0;
                    let len = plane.len();
                    // SAFETY: bounds checked by loop conditions.
                    unsafe {
                        let p = plane.as_mut_ptr();
                        while i + 8 <= len {
                            let v0 = v128_load(p.add(i) as *const v128);
                            let v1 = v128_load(p.add(i + 4) as *const v128);
                            let y0 = f32x4_add(f32x4_mul(f32x4_mul(f32x4_sub(v0, mv), iv), sv), bv);
                            let y1 = f32x4_add(f32x4_mul(f32x4_mul(f32x4_sub(v1, mv), iv), sv), bv);
                            v128_store(p.add(i) as *mut v128, y0);
                            v128_store(p.add(i + 4) as *mut v128, y1);
                            i += 8;
                        }
                        if i + 4 <= len {
                            let v0 = v128_load(p.add(i) as *const v128);
                            let y0 = f32x4_add(f32x4_mul(f32x4_mul(f32x4_sub(v0, mv), iv), sv), bv);
                            v128_store(p.add(i) as *mut v128, y0);
                            i += 4;
                        }
                    }
                    while i < len {
                        plane[i] = (plane[i] - mean) * inverse * scale + shift;
                        i += 1;
                    }
                }
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                for value in plane {
                    *value = (*value - mean) * inverse * scale + shift;
                }
            }
        }
    }
    x
}

/// `MyGroupNorm(1, channels)` on a `[B, T, C]` sequence: transpose to
/// `[B, C, T]`, normalise over all channels and time per sample, scale per
/// channel, transpose back, in place. The transformer's `norm_out` is this.
pub fn group_norm_sequence(mut x: Tensor, weight: &[f32], bias: &[f32], eps: f32) -> Tensor {
    let batch = x.dim(0);
    let time = x.dim(1);
    let channels = x.dim(2);
    assert_eq!(weight.len(), channels);
    let count = (time * channels) as f64;
    for values in x.data.chunks_mut(time * channels).take(batch) {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let mean = sum_f64_simd(values) / count;
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let mean = {
            let mut sum = 0.0f64;
            for value in values.iter() {
                sum += *value as f64;
            }
            sum / count
        };
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let variance = var_f64_simd(values, mean) / count;
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let variance = {
            let mut variance = 0.0f64;
            for value in values.iter() {
                let delta = *value as f64 - mean;
                variance += delta * delta;
            }
            variance / count
        };
        let inverse = 1.0 / ((variance as f32) + eps).sqrt();
        let mean_f32 = mean as f32;
        for row in values.chunks_mut(channels) {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                use core::arch::wasm32::*;
                let mv = f32x4_splat(mean_f32);
                let iv = f32x4_splat(inverse);
                let mut c = 0;
                // SAFETY: weight and bias have length `channels`, `c + 4 <= channels`.
                unsafe {
                    let rp = row.as_mut_ptr();
                    let wp = weight.as_ptr();
                    let bp = bias.as_ptr();
                    while c + 4 <= channels {
                        let v = v128_load(rp.add(c) as *const v128);
                        let w = v128_load(wp.add(c) as *const v128);
                        let b = v128_load(bp.add(c) as *const v128);
                        let y = f32x4_add(f32x4_mul(f32x4_mul(f32x4_sub(v, mv), iv), w), b);
                        v128_store(rp.add(c) as *mut v128, y);
                        c += 4;
                    }
                }
                while c < channels {
                    let normalised = (row[c] - mean_f32) * inverse;
                    row[c] = normalised * weight[c] + bias[c];
                    c += 1;
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            for (c, value) in row.iter_mut().enumerate() {
                let normalised = (*value - mean_f32) * inverse;
                *value = normalised * weight[c] + bias[c];
            }
        }
    }
    x
}

/// `nn.LayerNorm` over the last axis, with affine weight and bias, in place.
pub fn layer_norm(mut x: Tensor, weight: &[f32], bias: &[f32], eps: f32) -> Tensor {
    let features = *x.shape.last().unwrap();
    assert_eq!(weight.len(), features);
    crate::matmul::parallel_rows(&mut x.data, features, |chunk| {
        for row in chunk.chunks_mut(features) {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            let mean = sum_f64_simd(row) / features as f64;
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            let mean = {
                let mut mean = 0.0f64;
                for value in row.iter() {
                    mean += *value as f64;
                }
                mean / features as f64
            };
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            let variance = var_f64_simd(row, mean) / features as f64;
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            let variance = {
                let mut variance = 0.0f64;
                for value in row.iter() {
                    let delta = *value as f64 - mean;
                    variance += delta * delta;
                }
                variance / features as f64
            };
            let inverse = 1.0 / ((variance as f32) + eps).sqrt();
            let mean_f32 = mean as f32;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                use core::arch::wasm32::*;
                let mv = f32x4_splat(mean_f32);
                let iv = f32x4_splat(inverse);
                let mut c = 0;
                // SAFETY: weight and bias have length `features`.
                unsafe {
                    let rp = row.as_mut_ptr();
                    let wp = weight.as_ptr();
                    let bp = bias.as_ptr();
                    while c + 4 <= features {
                        let v = v128_load(rp.add(c) as *const v128);
                        let w = v128_load(wp.add(c) as *const v128);
                        let b = v128_load(bp.add(c) as *const v128);
                        let y = f32x4_add(f32x4_mul(f32x4_mul(f32x4_sub(v, mv), iv), w), b);
                        v128_store(rp.add(c) as *mut v128, y);
                        c += 4;
                    }
                }
                while c < features {
                    row[c] = (row[c] - mean_f32) * inverse * weight[c] + bias[c];
                    c += 1;
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            for (feature, value) in row.iter_mut().enumerate() {
                *value = (*value - mean_f32) * inverse * weight[feature] + bias[feature];
            }
        }
    });
    x
}

/// `nn.Linear` over the last axis: `x @ weight^T + bias`.
///
/// Transposes the weight to `[features, out]` before multiplication.
pub fn linear(x: &Tensor, weight: &[f32], bias: &[f32]) -> Tensor {
    let features = *x.shape.last().unwrap();
    let out_features = weight.len() / features;
    assert_eq!(weight.len() % features, 0, "linear weight shape");
    assert_eq!(bias.len(), out_features);
    let transposed = transpose_weight(weight, features, out_features);
    linear_transposed(x, MatrixRef::F32(&transposed), bias)
}

fn transpose_weight(weight: &[f32], features: usize, out_features: usize) -> Vec<f32> {
    let mut transposed = vec![0.0f32; features * out_features];
    for out in 0..out_features {
        let row = &weight[out * features..(out + 1) * features];
        for (feature, &value) in row.iter().enumerate() {
            transposed[feature * out_features + out] = value;
        }
    }
    transposed
}

/// A weight for the matrix kernel's `b`: on wasm32 the stored f16 bits when
/// the blob is f16, so the WASM memory keeps half the bytes; otherwise the
/// f32 values.
pub(crate) fn load_matrix(weights: &Weights, name: &str) -> Option<Matrix> {
    #[cfg(target_arch = "wasm32")]
    if let Some(bits) = weights.tensor_f16(name) {
        return Some(Matrix::F16(bits));
    }
    weights
        .tensor(name)
        .map(|tensor| Matrix::F32(tensor.into_data()))
}

/// Stores fixed weights in the matrix kernel's input layout.
pub(crate) struct Linear {
    transposed: Matrix,
    bias: Vec<f32>,
    features: usize,
}

impl Linear {
    /// `weight` is `[out, features]`, in either format of `Matrix`.
    pub(crate) fn new(weight: MatrixRef<'_>, bias: Vec<f32>) -> Self {
        assert!(!bias.is_empty(), "linear output features");
        assert_eq!(weight.len() % bias.len(), 0, "linear weight shape");
        let features = weight.len() / bias.len();
        Self {
            transposed: weight.transposed(bias.len(), features),
            bias,
            features,
        }
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Tensor {
        assert_eq!(*x.shape.last().unwrap(), self.features);
        linear_transposed(x, self.transposed.as_ref(), &self.bias)
    }
}

fn linear_transposed(x: &Tensor, transposed: MatrixRef<'_>, bias: &[f32]) -> Tensor {
    let features = *x.shape.last().unwrap();
    let out_features = bias.len();
    let rows = x.numel() / features;
    let mut shape = x.shape.clone();
    *shape.last_mut().unwrap() = out_features;
    let mut data = vec![0.0f32; rows * out_features];
    matmul_by(&x.data, transposed, &mut data, rows, features, out_features);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        for row in data.chunks_exact_mut(out_features) {
            let mut out = 0;
            // SAFETY: `bias.len() == out_features`.
            unsafe {
                let rp = row.as_mut_ptr();
                let bp = bias.as_ptr();
                while out + 8 <= out_features {
                    let v0 = v128_load(rp.add(out) as *const v128);
                    let v1 = v128_load(rp.add(out + 4) as *const v128);
                    let b0 = v128_load(bp.add(out) as *const v128);
                    let b1 = v128_load(bp.add(out + 4) as *const v128);
                    v128_store(rp.add(out) as *mut v128, f32x4_add(v0, b0));
                    v128_store(rp.add(out + 4) as *mut v128, f32x4_add(v1, b1));
                    out += 8;
                }
                while out + 4 <= out_features {
                    let v0 = v128_load(rp.add(out) as *const v128);
                    let b0 = v128_load(bp.add(out) as *const v128);
                    v128_store(rp.add(out) as *mut v128, f32x4_add(v0, b0));
                    out += 4;
                }
            }
            while out < out_features {
                row[out] += bias[out];
                out += 1;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for row in 0..rows {
        let base = row * out_features;
        for out in 0..out_features {
            data[base + out] += bias[out];
        }
    }
    Tensor::new(shape, data)
}

/// `x + y * scale` in place, with `scale` over the last axis of `[B, T, C]`:
/// LayerScale with `channel_last = True` and its residual add. The
/// transformer's gamma uses this form.
pub fn add_scaled_last(x: &mut Tensor, y: &Tensor, scale: &[f32]) {
    let channels = *x.shape.last().unwrap();
    assert_eq!(scale.len(), channels);
    assert_eq!(x.shape, y.shape, "residual shape");
    for (row, other) in x.data.chunks_mut(channels).zip(y.data.chunks(channels)) {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            let mut c = 0;
            // SAFETY: lengths equal `channels`.
            unsafe {
                let rp = row.as_mut_ptr();
                let op = other.as_ptr();
                let sp = scale.as_ptr();
                while c + 4 <= channels {
                    let xv = v128_load(rp.add(c) as *const v128);
                    let yv = v128_load(op.add(c) as *const v128);
                    let sv = v128_load(sp.add(c) as *const v128);
                    v128_store(rp.add(c) as *mut v128, f32x4_add(xv, f32x4_mul(yv, sv)));
                    c += 4;
                }
            }
            while c < channels {
                row[c] += other[c] * scale[c];
                c += 1;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for ((value, &y), &factor) in row.iter_mut().zip(other).zip(scale) {
            *value += y * factor;
        }
    }
}

/// `x + y * scale` in place, with `scale` over the second axis of
/// `[B, C, ...]`: LayerScale with `channel_last = False` and its residual add.
/// DConv uses this form.
pub fn add_scaled(x: &mut Tensor, y: &Tensor, scale: &[f32]) {
    let channels = x.dim(1);
    assert_eq!(scale.len(), channels);
    assert_eq!(x.shape, y.shape, "residual shape");
    let spatial: usize = x.shape[2..].iter().product();
    let planes = x.data.chunks_mut(spatial).zip(y.data.chunks(spatial));
    for (plane, (values, other)) in planes.enumerate() {
        let factor = scale[plane % channels];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            let fv = f32x4_splat(factor);
            let mut i = 0;
            // SAFETY: lengths equal `spatial`.
            unsafe {
                let vp = values.as_mut_ptr();
                let op = other.as_ptr();
                while i + 4 <= spatial {
                    let xv = v128_load(vp.add(i) as *const v128);
                    let yv = v128_load(op.add(i) as *const v128);
                    v128_store(vp.add(i) as *mut v128, f32x4_add(xv, f32x4_mul(yv, fv)));
                    i += 4;
                }
            }
            while i < spatial {
                values[i] += other[i] * factor;
                i += 1;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for (value, &y) in values.iter_mut().zip(other) {
            *value += y * factor;
        }
    }
}

/// Fuses `glu(z)` and `add_scaled(x, &residual, scale)`: computes
/// `x += (a * (1 / (1 + exp(-b)))) * scale` in place without shrinking `z`
/// or materializing the intermediate GLU tensor.
pub fn add_scaled_glu(x: &mut Tensor, z: &Tensor, scale: &[f32]) {
    let batch = x.dim(0);
    let channels = x.dim(1);
    assert_eq!(z.dim(0), batch);
    assert_eq!(z.dim(1), 2 * channels);
    assert_eq!(scale.len(), channels);
    let spatial: usize = x.shape[2..].iter().product();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let one = f32x4_splat(1.0);
        let lo = f32x4_splat(-87.33);
        let hi = f32x4_splat(88.0);
        for index in 0..batch {
            for channel in 0..channels {
                let factor = scale[channel];
                let fv = f32x4_splat(factor);
                let dst_base = (index * channels + channel) * spatial;
                let a_base = (index * 2 * channels + channel) * spatial;
                let b_base = (index * 2 * channels + channel + channels) * spatial;
                let mut i = 0;
                // SAFETY: all slices have length `spatial`.
                unsafe {
                    let xp = x.data.as_mut_ptr().add(dst_base);
                    let ap = z.data.as_ptr().add(a_base);
                    let bp = z.data.as_ptr().add(b_base);
                    while i + 4 <= spatial {
                        let xv = v128_load(xp.add(i) as *const v128);
                        let av = v128_load(ap.add(i) as *const v128);
                        let neg_b = f32x4_neg(v128_load(bp.add(i) as *const v128));
                        let in_range = v128_and(f32x4_ge(neg_b, lo), f32x4_le(neg_b, hi));
                        let g = if u32x4_all_true(in_range) {
                            let e = exp4_normal(neg_b);
                            f32x4_mul(av, f32x4_div(one, f32x4_add(one, e)))
                        } else {
                            let mut tmp = [0.0f32; 4];
                            for lane in 0..4 {
                                let av_s = *ap.add(i + lane);
                                let bv_s = *bp.add(i + lane);
                                tmp[lane] = av_s * (1.0 / (1.0 + exp(-bv_s)));
                            }
                            v128_load(tmp.as_ptr() as *const v128)
                        };
                        v128_store(xp.add(i) as *mut v128, f32x4_add(xv, f32x4_mul(g, fv)));
                        i += 4;
                    }
                }
                while i < spatial {
                    let av = z.data[a_base + i];
                    let bv = z.data[b_base + i];
                    let g = av * (1.0 / (1.0 + exp(-bv)));
                    x.data[dst_base + i] += g * factor;
                    i += 1;
                }
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut gate = [0.0f32; 256];
        for index in 0..batch {
            for channel in 0..channels {
                let factor = scale[channel];
                let dst_base = (index * channels + channel) * spatial;
                let a_base = (index * 2 * channels + channel) * spatial;
                let b_base = (index * 2 * channels + channel + channels) * spatial;
                let mut offset = 0;
                while offset < spatial {
                    let count = gate.len().min(spatial - offset);
                    let gate = &mut gate[..count];
                    for (value, &b) in gate
                        .iter_mut()
                        .zip(&z.data[b_base + offset..b_base + offset + count])
                    {
                        *value = -b;
                    }
                    exp_in_place(gate);
                    for (pos, &g) in gate.iter().enumerate() {
                        let r = z.data[a_base + offset + pos] * (1.0 / (1.0 + g));
                        x.data[dst_base + offset + pos] += r * factor;
                    }
                    offset += count;
                }
            }
        }
    }
}

/// `x + y` in place.
pub fn add_in_place(x: &mut Tensor, y: &Tensor) {
    assert_eq!(x.shape, y.shape, "residual shape");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let len = x.data.len();
        let mut i = 0;
        // SAFETY: lengths match.
        unsafe {
            let xp = x.data.as_mut_ptr();
            let yp = y.data.as_ptr();
            while i + 4 <= len {
                let xv = v128_load(xp.add(i) as *const v128);
                let yv = v128_load(yp.add(i) as *const v128);
                v128_store(xp.add(i) as *mut v128, f32x4_add(xv, yv));
                i += 4;
            }
        }
        while i < len {
            x.data[i] += y.data[i];
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for (value, &y) in x.data.iter_mut().zip(&y.data) {
        *value += y;
    }
}

/// A convolution's weight in the matrix kernel's input layout,
/// `[in_channels * taps, out_channels]`, and its bias.
pub(crate) struct ConvWeights {
    transposed: Matrix,
    bias: Vec<f32>,
}

/// How a convolution writes each tile of its matrix product.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Store {
    /// Each output channel: the sum plus the bias.
    Plain,
    /// `F.glu` of the plain output over the channel axis, so the output has
    /// half the channels.
    Glu,
}

impl ConvWeights {
    /// `weight` is `[out_channels, in_channels, taps...]`, in f32.
    pub(crate) fn new(weight: &[f32], bias: Vec<f32>) -> Self {
        Self::from_matrix(MatrixRef::F32(weight), bias)
    }

    /// `{prefix}.weight` and `{prefix}.bias`, the weight as `load_matrix`
    /// gives it.
    pub(crate) fn load(weights: &Weights, prefix: &str) -> anyhow::Result<Self> {
        use anyhow::Context;
        let weight = load_matrix(weights, &format!("{prefix}.weight"))
            .with_context(|| format!("missing weight {prefix}.weight"))?;
        let bias = weights
            .tensor(&format!("{prefix}.bias"))
            .with_context(|| format!("missing weight {prefix}.bias"))?
            .into_data();
        Ok(Self::from_matrix(weight.as_ref(), bias))
    }

    fn from_matrix(weight: MatrixRef<'_>, bias: Vec<f32>) -> Self {
        assert!(!bias.is_empty(), "convolution output channels");
        assert_eq!(weight.len() % bias.len(), 0, "convolution weight shape");
        let columns = weight.len() / bias.len();
        Self {
            transposed: weight.transposed(bias.len(), columns),
            bias,
        }
    }

    pub(crate) fn out_channels(&self) -> usize {
        self.bias.len()
    }

    /// `conv1d` with this weight. `padding` is `(left, right)`.
    pub(crate) fn conv1d(
        &self,
        x: &Tensor,
        kernel: usize,
        stride: usize,
        padding: (usize, usize),
        dilation: usize,
    ) -> Tensor {
        conv1d_columns(
            x,
            self.transposed.as_ref(),
            &self.bias,
            (kernel, stride, dilation),
            padding,
            Store::Plain,
        )
    }

    /// `glu(conv1d(x))`, with each tile of the convolution stored as its GLU.
    pub(crate) fn conv1d_glu(
        &self,
        x: &Tensor,
        kernel: usize,
        stride: usize,
        padding: (usize, usize),
        dilation: usize,
    ) -> Tensor {
        conv1d_columns(
            x,
            self.transposed.as_ref(),
            &self.bias,
            (kernel, stride, dilation),
            padding,
            Store::Glu,
        )
    }

    /// `conv2d` with this weight.
    pub(crate) fn conv2d(
        &self,
        x: &Tensor,
        kernel: (usize, usize),
        stride: (usize, usize),
        pad: (usize, usize),
    ) -> Tensor {
        conv2d_columns(
            x,
            self.transposed.as_ref(),
            &self.bias,
            kernel,
            stride,
            pad,
            Store::Plain,
        )
    }

    /// `glu(conv2d(x))`, with each tile of the convolution stored as its GLU.
    pub(crate) fn conv2d_glu(
        &self,
        x: &Tensor,
        kernel: (usize, usize),
        stride: (usize, usize),
        pad: (usize, usize),
    ) -> Tensor {
        conv2d_columns(
            x,
            self.transposed.as_ref(),
            &self.bias,
            kernel,
            stride,
            pad,
            Store::Glu,
        )
    }

    /// `glu(conv2d(x))` for a 1x1 `conv2d` of `[B, C, H, W]` with `2 * C`
    /// outputs, written over `x`. Each output position reads only its own
    /// input position, and each matrix product covers the positions of one
    /// tile of `conv2d`, so the sums are the sums of `conv2d`.
    pub(crate) fn conv2d_1x1_glu_in_place(&self, x: &mut Tensor) {
        let (channels, height, width) = (x.dim(1), x.dim(2), x.dim(3));
        let tile = conv2d_tile_rows(width, channels, height) * width;
        self.pointwise_glu_in_place(x, tile);
    }

    /// `glu(conv1d(x))` for a `conv1d` of `[B, C, T]` with one tap and
    /// `2 * C` outputs, written over `x`, with the tiles of `conv1d`.
    pub(crate) fn conv1d_1x1_glu_in_place(&self, x: &mut Tensor) {
        let (channels, time) = (x.dim(1), x.dim(2));
        let tile = conv1d_tile_rows(channels, time);
        self.pointwise_glu_in_place(x, tile);
    }

    fn pointwise_glu_in_place(&self, x: &mut Tensor, tile: usize) {
        let batch = x.dim(0);
        let channels = x.dim(1);
        let spatial: usize = x.shape[2..].iter().product();
        let out_channels = self.bias.len();
        assert_eq!(out_channels, 2 * channels, "pointwise GLU channels");
        assert_eq!(
            self.transposed.as_ref().len(),
            channels * out_channels,
            "pointwise weight"
        );
        let tile = tile.clamp(1, spatial.max(1));
        let mut patches = vec![0.0f32; tile * channels];
        let mut tile_output = vec![0.0f32; tile * out_channels];
        let mut gate = Vec::new();
        for values in x.data.chunks_mut(channels * spatial).take(batch) {
            let mut start = 0;
            while start < spatial {
                let rows = tile.min(spatial - start);
                let patches = &mut patches[..rows * channels];
                transpose_ch_to_pos(values, spatial, start, channels, rows, patches);
                let tile_output = &mut tile_output[..rows * out_channels];
                matmul_by(
                    patches,
                    self.transposed.as_ref(),
                    tile_output,
                    rows,
                    channels,
                    out_channels,
                );
                store_tile(
                    tile_output,
                    &self.bias,
                    Store::Glu,
                    values,
                    spatial,
                    start,
                    &mut gate,
                );
                start += rows;
            }
        }
    }
}

/// Gathers `channels` planes (each of stride `spatial`, starting at `start`)
/// into `[rows, channels]` row-major `dst`, using 4x4 SIMD transposes on wasm32.
fn transpose_ch_to_pos(
    src: &[f32],
    spatial: usize,
    start: usize,
    channels: usize,
    rows: usize,
    dst: &mut [f32],
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let mut r = 0;
        // SAFETY: all accesses are bounded by `channels * spatial` and `rows * channels`.
        unsafe {
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            while r + 4 <= rows {
                let mut c = 0;
                while c + 4 <= channels {
                    let s0 = sp.add(c * spatial + start + r);
                    let s1 = s0.add(spatial);
                    let s2 = s1.add(spatial);
                    let s3 = s2.add(spatial);
                    let v0 = v128_load(s0 as *const v128);
                    let v1 = v128_load(s1 as *const v128);
                    let v2 = v128_load(s2 as *const v128);
                    let v3 = v128_load(s3 as *const v128);
                    let t0 = i32x4_shuffle::<0, 4, 1, 5>(v0, v1);
                    let t1 = i32x4_shuffle::<2, 6, 3, 7>(v0, v1);
                    let t2 = i32x4_shuffle::<0, 4, 1, 5>(v2, v3);
                    let t3 = i32x4_shuffle::<2, 6, 3, 7>(v2, v3);
                    let d0 = dp.add(r * channels + c);
                    v128_store(d0 as *mut v128, i32x4_shuffle::<0, 1, 4, 5>(t0, t2));
                    v128_store(
                        d0.add(channels) as *mut v128,
                        i32x4_shuffle::<2, 3, 6, 7>(t0, t2),
                    );
                    v128_store(
                        d0.add(2 * channels) as *mut v128,
                        i32x4_shuffle::<0, 1, 4, 5>(t1, t3),
                    );
                    v128_store(
                        d0.add(3 * channels) as *mut v128,
                        i32x4_shuffle::<2, 3, 6, 7>(t1, t3),
                    );
                    c += 4;
                }
                while c < channels {
                    let s = sp.add(c * spatial + start + r);
                    *dp.add(r * channels + c) = *s;
                    *dp.add((r + 1) * channels + c) = *s.add(1);
                    *dp.add((r + 2) * channels + c) = *s.add(2);
                    *dp.add((r + 3) * channels + c) = *s.add(3);
                    c += 1;
                }
                r += 4;
            }
            while r < rows {
                let d = dp.add(r * channels);
                for c in 0..channels {
                    *d.add(c) = *sp.add(c * spatial + start + r);
                }
                r += 1;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for (row, patch) in dst.chunks_exact_mut(channels).take(rows).enumerate() {
        for (channel, value) in patch.iter_mut().enumerate() {
            *value = src[channel * spatial + start + row];
        }
    }
}

/// Output rows in each tile of `conv2d`, so the patch tile stays near 8 MB
/// of f32.
fn conv2d_tile_rows(out_width: usize, columns: usize, out_height: usize) -> usize {
    (2_000_000 / (out_width * columns).max(1))
        .max(1)
        .min(out_height)
}

/// Output positions in each tile of `conv1d`.
fn conv1d_tile_rows(columns: usize, out_time: usize) -> usize {
    (2_000_000 / columns.max(1)).max(1).min(out_time)
}

/// Writes one tile of a convolution's matrix product, `[rows, out_channels]`
/// position-major, to the channel planes of `output`, each `plane` values
/// long, starting at `dst_offset`. With `Store::Glu`, `output` has
/// `out_channels / 2` planes and each value is `a * (1 / (1 + exp(-b)))`, as
/// `glu` computes it from the plain output.
#[allow(clippy::ptr_arg)]
fn store_tile(
    tile: &[f32],
    bias: &[f32],
    store: Store,
    output: &mut [f32],
    plane: usize,
    dst_offset: usize,
    #[allow(unused_variables)] gate: &mut Vec<f32>,
) {
    let out_channels = bias.len();
    let rows = tile.len() / out_channels;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        match store {
            Store::Plain => {
                let mut r = 0;
                // SAFETY: all offsets stay within `tile`, `bias`, and `output`.
                unsafe {
                    let tp = tile.as_ptr();
                    let bp = bias.as_ptr();
                    let op = output.as_mut_ptr();
                    while r + 4 <= rows {
                        let mut c = 0;
                        while c + 4 <= out_channels {
                            let bv = v128_load(bp.add(c) as *const v128);
                            let r0 = f32x4_add(
                                v128_load(tp.add(r * out_channels + c) as *const v128),
                                bv,
                            );
                            let r1 = f32x4_add(
                                v128_load(tp.add((r + 1) * out_channels + c) as *const v128),
                                bv,
                            );
                            let r2 = f32x4_add(
                                v128_load(tp.add((r + 2) * out_channels + c) as *const v128),
                                bv,
                            );
                            let r3 = f32x4_add(
                                v128_load(tp.add((r + 3) * out_channels + c) as *const v128),
                                bv,
                            );
                            let t0 = i32x4_shuffle::<0, 4, 1, 5>(r0, r1);
                            let t1 = i32x4_shuffle::<2, 6, 3, 7>(r0, r1);
                            let t2 = i32x4_shuffle::<0, 4, 1, 5>(r2, r3);
                            let t3 = i32x4_shuffle::<2, 6, 3, 7>(r2, r3);
                            let d0 = op.add(c * plane + dst_offset + r);
                            v128_store(d0 as *mut v128, i32x4_shuffle::<0, 1, 4, 5>(t0, t2));
                            v128_store(
                                d0.add(plane) as *mut v128,
                                i32x4_shuffle::<2, 3, 6, 7>(t0, t2),
                            );
                            v128_store(
                                d0.add(2 * plane) as *mut v128,
                                i32x4_shuffle::<0, 1, 4, 5>(t1, t3),
                            );
                            v128_store(
                                d0.add(3 * plane) as *mut v128,
                                i32x4_shuffle::<2, 3, 6, 7>(t1, t3),
                            );
                            c += 4;
                        }
                        while c < out_channels {
                            let b = *bp.add(c);
                            let d = op.add(c * plane + dst_offset + r);
                            *d = *tp.add(r * out_channels + c) + b;
                            *d.add(1) = *tp.add((r + 1) * out_channels + c) + b;
                            *d.add(2) = *tp.add((r + 2) * out_channels + c) + b;
                            *d.add(3) = *tp.add((r + 3) * out_channels + c) + b;
                            c += 1;
                        }
                        r += 4;
                    }
                    while r < rows {
                        let src = tp.add(r * out_channels);
                        for c in 0..out_channels {
                            *op.add(c * plane + dst_offset + r) = *src.add(c) + *bp.add(c);
                        }
                        r += 1;
                    }
                }
            }
            Store::Glu => {
                let half = out_channels / 2;
                let one = f32x4_splat(1.0);
                let lo = f32x4_splat(-87.33);
                let hi = f32x4_splat(88.0);
                let mut r = 0;
                // SAFETY: all offsets stay within `tile`, `bias`, and `output`.
                unsafe {
                    let tp = tile.as_ptr();
                    let bp = bias.as_ptr();
                    let op = output.as_mut_ptr();
                    let glu4 = |a: v128, b: v128| -> v128 {
                        let neg_b = f32x4_neg(b);
                        let in_range = v128_and(f32x4_ge(neg_b, lo), f32x4_le(neg_b, hi));
                        if u32x4_all_true(in_range) {
                            let e = exp4_normal(neg_b);
                            f32x4_mul(a, f32x4_div(one, f32x4_add(one, e)))
                        } else {
                            let mut aa = [0.0f32; 4];
                            let mut bb = [0.0f32; 4];
                            v128_store(aa.as_mut_ptr() as *mut v128, a);
                            v128_store(bb.as_mut_ptr() as *mut v128, b);
                            let mut out = [0.0f32; 4];
                            for lane in 0..4 {
                                out[lane] = aa[lane] * (1.0 / (1.0 + exp(-bb[lane])));
                            }
                            v128_load(out.as_ptr() as *const v128)
                        }
                    };
                    while r + 4 <= rows {
                        let mut c = 0;
                        while c + 4 <= half {
                            let ba = v128_load(bp.add(c) as *const v128);
                            let bb = v128_load(bp.add(c + half) as *const v128);
                            let s0 = tp.add(r * out_channels + c);
                            let s1 = s0.add(out_channels);
                            let s2 = s1.add(out_channels);
                            let s3 = s2.add(out_channels);
                            let y0 = glu4(
                                f32x4_add(v128_load(s0 as *const v128), ba),
                                f32x4_add(v128_load(s0.add(half) as *const v128), bb),
                            );
                            let y1 = glu4(
                                f32x4_add(v128_load(s1 as *const v128), ba),
                                f32x4_add(v128_load(s1.add(half) as *const v128), bb),
                            );
                            let y2 = glu4(
                                f32x4_add(v128_load(s2 as *const v128), ba),
                                f32x4_add(v128_load(s2.add(half) as *const v128), bb),
                            );
                            let y3 = glu4(
                                f32x4_add(v128_load(s3 as *const v128), ba),
                                f32x4_add(v128_load(s3.add(half) as *const v128), bb),
                            );
                            let t0 = i32x4_shuffle::<0, 4, 1, 5>(y0, y1);
                            let t1 = i32x4_shuffle::<2, 6, 3, 7>(y0, y1);
                            let t2 = i32x4_shuffle::<0, 4, 1, 5>(y2, y3);
                            let t3 = i32x4_shuffle::<2, 6, 3, 7>(y2, y3);
                            let d0 = op.add(c * plane + dst_offset + r);
                            v128_store(d0 as *mut v128, i32x4_shuffle::<0, 1, 4, 5>(t0, t2));
                            v128_store(
                                d0.add(plane) as *mut v128,
                                i32x4_shuffle::<2, 3, 6, 7>(t0, t2),
                            );
                            v128_store(
                                d0.add(2 * plane) as *mut v128,
                                i32x4_shuffle::<0, 1, 4, 5>(t1, t3),
                            );
                            v128_store(
                                d0.add(3 * plane) as *mut v128,
                                i32x4_shuffle::<2, 3, 6, 7>(t1, t3),
                            );
                            c += 4;
                        }
                        while c < half {
                            let ba = *bp.add(c);
                            let bb = *bp.add(c + half);
                            for t in 0..4 {
                                let a = *tp.add((r + t) * out_channels + c) + ba;
                                let b = *tp.add((r + t) * out_channels + c + half) + bb;
                                *op.add(c * plane + dst_offset + r + t) =
                                    a * (1.0 / (1.0 + exp(-b)));
                            }
                            c += 1;
                        }
                        r += 4;
                    }
                    while r < rows {
                        let src = tp.add(r * out_channels);
                        for c in 0..half {
                            let a = *src.add(c) + *bp.add(c);
                            let b = *src.add(c + half) + *bp.add(c + half);
                            *op.add(c * plane + dst_offset + r) = a * (1.0 / (1.0 + exp(-b)));
                        }
                        r += 1;
                    }
                }
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    match store {
        Store::Plain => {
            for (row, sums) in tile.chunks_exact(out_channels).enumerate() {
                let at = dst_offset + row;
                for (channel, (&sum, &bias)) in sums.iter().zip(bias).enumerate() {
                    output[channel * plane + at] = sum + bias;
                }
            }
        }
        Store::Glu => {
            let half = out_channels / 2;
            gate.resize(rows, 0.0);
            for channel in 0..half {
                for (value, sums) in gate.iter_mut().zip(tile.chunks_exact(out_channels)) {
                    *value = -(sums[channel + half] + bias[channel + half]);
                }
                exp_in_place(gate);
                for (row, (sums, &gate)) in
                    tile.chunks_exact(out_channels).zip(gate.iter()).enumerate()
                {
                    let a = sums[channel] + bias[channel];
                    output[channel * plane + dst_offset + row] = a * (1.0 / (1.0 + gate));
                }
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
std::thread_local! {
    /// Small reusable scratch buffers for `conv1d_columns` (covers all
    /// `DConv::forward_rows` calls without holding large buffers across stages).
    static SMALL_CONV1D: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// `nn.Conv1d` over `[N, C, T]`, as im2col plus the blocked matmul. The
/// encoder's time convolutions and every DConv use this.
pub fn conv1d(
    x: &Tensor,
    weight: &[f32],
    bias: &[f32],
    out_channels: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> Tensor {
    assert_eq!(bias.len(), out_channels, "conv1d bias");
    let columns = x.dim(1) * kernel;
    let transposed = transpose_weight(weight, columns, out_channels);
    conv1d_columns(
        x,
        MatrixRef::F32(&transposed),
        bias,
        (kernel, stride, dilation),
        (padding, padding),
        Store::Plain,
    )
}

/// Fills `[rows, in_channels * kernel]` im2col patches for `conv1d` positions `start..end`.
fn im2col_1d(
    src: &[f32],
    in_channels: usize,
    time: usize,
    start: usize,
    end: usize,
    taps: (usize, usize, usize),
    left: usize,
    patches: &mut [f32],
) {
    let (kernel, stride, dilation) = taps;
    let columns = in_channels * kernel;
    let rows = end - start;
    if kernel == 1 && stride == 1 && left == 0 {
        transpose_ch_to_pos(src, time, start, in_channels, rows, patches);
        return;
    }
    let span = dilation * (kernel - 1);
    let inner_start = start.max(left.div_ceil(stride));
    let inner_end = if time + left > span {
        end.min((time + left - span - 1) / stride + 1)
    } else {
        inner_start
    };
    let inner_end = inner_end.max(inner_start);

    // Helper for boundary positions that may read outside `[0, time)`.
    let fill_boundary = |out_range: std::ops::Range<usize>, patches: &mut [f32]| {
        if out_range.is_empty() {
            return;
        }
        let r0 = out_range.start - start;
        let r1 = out_range.end - start;
        patches[r0 * columns..r1 * columns].fill(0.0);
        for out in out_range {
            let row = out - start;
            for c in 0..in_channels {
                let plane = &src[c * time..(c + 1) * time];
                let dst =
                    &mut patches[row * columns + c * kernel..row * columns + (c + 1) * kernel];
                for tap in 0..kernel {
                    let pos = out * stride + tap * dilation;
                    if pos >= left && pos - left < time {
                        dst[tap] = plane[pos - left];
                    }
                }
            }
        }
    };

    fill_boundary(start..inner_start, patches);

    if inner_start < inner_end {
        if kernel == 3 && stride == 1 {
            // Fast path for DConv conv1 and decoder 3-tap rewrites: block `out`
            // by 4 so each channel plane stays hot in L1 cache, zero bounds checks.
            // SAFETY: for `out` in `inner_start..inner_end`, `out - left`,
            // `out + dilation - left`, and `out + 2*dilation - left` are in `0..time`.
            unsafe {
                let sp = src.as_ptr();
                let dp = patches.as_mut_ptr();
                let mut out = inner_start;
                while out + 4 <= inner_end {
                    let r0 = out - start;
                    let base_pos = out - left;
                    let d0 = dp.add(r0 * columns);
                    let d1 = d0.add(columns);
                    let d2 = d1.add(columns);
                    let d3 = d2.add(columns);
                    for c in 0..in_channels {
                        let p = sp.add(c * time + base_pos);
                        let p_mid = p.add(dilation);
                        let p_hi = p_mid.add(dilation);
                        let o = c * 3;
                        *d0.add(o) = *p;
                        *d0.add(o + 1) = *p_mid;
                        *d0.add(o + 2) = *p_hi;
                        *d1.add(o) = *p.add(1);
                        *d1.add(o + 1) = *p_mid.add(1);
                        *d1.add(o + 2) = *p_hi.add(1);
                        *d2.add(o) = *p.add(2);
                        *d2.add(o + 1) = *p_mid.add(2);
                        *d2.add(o + 2) = *p_hi.add(2);
                        *d3.add(o) = *p.add(3);
                        *d3.add(o + 1) = *p_mid.add(3);
                        *d3.add(o + 2) = *p_hi.add(3);
                    }
                    out += 4;
                }
                while out < inner_end {
                    let dst = dp.add((out - start) * columns);
                    let base_pos = out - left;
                    for c in 0..in_channels {
                        let p = sp.add(c * time + base_pos);
                        let o = c * 3;
                        *dst.add(o) = *p;
                        *dst.add(o + 1) = *p.add(dilation);
                        *dst.add(o + 2) = *p.add(2 * dilation);
                    }
                    out += 1;
                }
            }
        } else if kernel == 8 && dilation == 1 {
            // Fast path for tencoder `kernel=8, stride=4`: 8 contiguous floats per channel.
            // SAFETY: for `out` in `inner_start..inner_end`, `out * stride - left .. +8` is in `0..time`.
            unsafe {
                let sp = src.as_ptr();
                let dp = patches.as_mut_ptr();
                for out in inner_start..inner_end {
                    let dst = dp.add((out - start) * columns);
                    let base_pos = out * stride - left;
                    for c in 0..in_channels {
                        let p = sp.add(c * time + base_pos);
                        let d = dst.add(c * 8);
                        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                        {
                            use core::arch::wasm32::*;
                            v128_store(d as *mut v128, v128_load(p as *const v128));
                            v128_store(d.add(4) as *mut v128, v128_load(p.add(4) as *const v128));
                        }
                        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                        std::ptr::copy_nonoverlapping(p, d, 8);
                    }
                }
            }
        } else {
            for out in inner_start..inner_end {
                let row = out - start;
                let base_pos = out * stride - left;
                for c in 0..in_channels {
                    let plane = &src[c * time..(c + 1) * time];
                    let dst =
                        &mut patches[row * columns + c * kernel..row * columns + (c + 1) * kernel];
                    for tap in 0..kernel {
                        dst[tap] = plane[base_pos + tap * dilation];
                    }
                }
            }
        }
    }

    fill_boundary(inner_end..end, patches);
}

/// `conv1d` with the weight already `[in_channels * kernel, out_channels]`.
/// `taps` is `(kernel, stride, dilation)`. The input reads as zero
/// `padding.0` positions before its start and `padding.1` positions after
/// its end.
fn conv1d_columns(
    x: &Tensor,
    weight_transposed: MatrixRef<'_>,
    bias: &[f32],
    taps: (usize, usize, usize),
    padding: (usize, usize),
    store: Store,
) -> Tensor {
    let (kernel, stride, dilation) = taps;
    let batch = x.dim(0);
    let in_channels = x.dim(1);
    let time = x.dim(2);
    let out_channels = bias.len();
    let (left, right) = padding;
    let effective = dilation * (kernel - 1) + 1;
    assert!(time + left + right >= effective, "conv1d input too short");
    let out_time = (time + left + right - effective) / stride + 1;
    let columns = in_channels * kernel;
    assert_eq!(
        weight_transposed.len(),
        columns * out_channels,
        "conv1d weight"
    );
    let stored = if store == Store::Glu {
        out_channels / 2
    } else {
        out_channels
    };
    let mut output = Tensor::zeros(vec![batch, stored, out_time]);

    let rows_per_tile = conv1d_tile_rows(columns, out_time);
    let patches_len = rows_per_tile * columns;
    let tile_len = rows_per_tile * out_channels;

    let mut run = |patches: &mut [f32], tile_output: &mut [f32]| {
        let mut gate = Vec::new();
        for (index, output) in output.data.chunks_mut(stored * out_time).enumerate() {
            let src = &x.data[index * in_channels * time..(index + 1) * in_channels * time];
            let mut start = 0;
            while start < out_time {
                let end = (start + rows_per_tile).min(out_time);
                let rows = end - start;
                let patches = &mut patches[..rows * columns];
                im2col_1d(src, in_channels, time, start, end, taps, left, patches);
                let tile_output = &mut tile_output[..rows * out_channels];
                matmul_by(
                    patches,
                    weight_transposed,
                    tile_output,
                    rows,
                    columns,
                    out_channels,
                );
                store_tile(tile_output, bias, store, output, out_time, start, &mut gate);
                start = end;
            }
        }
    };

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if patches_len <= 512 * 1024 && tile_len <= 512 * 1024 {
        SMALL_CONV1D.with(|bufs| {
            let (patches, tile_output) = &mut *bufs.borrow_mut();
            if patches.len() < patches_len {
                patches.resize(patches_len, 0.0);
            }
            if tile_output.len() < tile_len {
                tile_output.resize(tile_len, 0.0);
            }
            run(&mut patches[..patches_len], &mut tile_output[..tile_len]);
        });
        return output;
    }

    let mut patches = vec![0.0f32; patches_len];
    let mut tile_output = vec![0.0f32; tile_len];
    run(&mut patches, &mut tile_output);
    output
}

/// `nn.Conv2d` over `[N, C, H, W]` with zero padding, as im2col plus the
/// blocked matmul. `kernel`, `stride` and `pad` are `(height, width)`.
///
/// The direct form is a serial accumulation over `cin * kh * kw` per output
/// pixel; the decoder's 3x3 rewrites alone are ~28 GFLOP of it. Laying the
/// patches out and calling `matmul_transposed` gets the same arithmetic with
/// independent accumulation and vectorisation. The patch buffer is tiled over
/// output rows so it stays a few MB.
pub fn conv2d(
    x: &Tensor,
    weight: &[f32],
    bias: &[f32],
    out_channels: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
    pad: (usize, usize),
) -> Tensor {
    assert_eq!(bias.len(), out_channels, "conv2d bias");
    let columns = x.dim(1) * kernel.0 * kernel.1;
    let transposed = transpose_weight(weight, columns, out_channels);
    conv2d_columns(
        x,
        MatrixRef::F32(&transposed),
        bias,
        kernel,
        stride,
        pad,
        Store::Plain,
    )
}

/// Fills im2col patches for `conv2d` output rows `start_row..end_row`.
fn im2col_2d(
    src: &[f32],
    in_channels: usize,
    height: usize,
    width: usize,
    start_row: usize,
    end_row: usize,
    out_width: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
    pad: (usize, usize),
    patches: &mut [f32],
) {
    let (kernel_h, kernel_w) = kernel;
    let (stride_h, stride_w) = stride;
    let (pad_h, pad_w) = pad;
    let columns = in_channels * kernel_h * kernel_w;

    if kernel_h == 8 && kernel_w == 1 && stride_w == 1 && pad_w == 0 {
        // Fast path for encoder frequency conv2d `(8, 1), stride=(4, 1), pad=(2, 0)`.
        // Every valid tap_h reads a contiguous row of `width` floats.
        // SAFETY: bounds checked per `source_h` and `out_w`.
        unsafe {
            let sp = src.as_ptr();
            let dp = patches.as_mut_ptr();
            for out_h in start_row..end_row {
                let row_base = (out_h - start_row) * width * columns;
                let mut valid = [false; 8];
                let mut src_rows = [0usize; 8];
                for tap_h in 0..8 {
                    let sh = out_h * stride_h + tap_h;
                    if sh >= pad_h && sh - pad_h < height {
                        valid[tap_h] = true;
                        src_rows[tap_h] = sh - pad_h;
                    }
                }
                for c in 0..in_channels {
                    let c_base = c * height * width;
                    let col_off = c * 8;
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    {
                        use core::arch::wasm32::*;
                        let zero = f32x4_splat(0.0);
                        let mut w = 0;
                        while w + 4 <= width {
                            for half in 0..2 {
                                let t_off = half * 4;
                                let v0 = if valid[t_off] {
                                    v128_load(
                                        sp.add(c_base + src_rows[t_off] * width + w) as *const v128
                                    )
                                } else {
                                    zero
                                };
                                let v1 = if valid[t_off + 1] {
                                    v128_load(sp.add(c_base + src_rows[t_off + 1] * width + w)
                                        as *const v128)
                                } else {
                                    zero
                                };
                                let v2 = if valid[t_off + 2] {
                                    v128_load(sp.add(c_base + src_rows[t_off + 2] * width + w)
                                        as *const v128)
                                } else {
                                    zero
                                };
                                let v3 = if valid[t_off + 3] {
                                    v128_load(sp.add(c_base + src_rows[t_off + 3] * width + w)
                                        as *const v128)
                                } else {
                                    zero
                                };
                                let t0 = i32x4_shuffle::<0, 4, 1, 5>(v0, v1);
                                let t1 = i32x4_shuffle::<2, 6, 3, 7>(v0, v1);
                                let t2 = i32x4_shuffle::<0, 4, 1, 5>(v2, v3);
                                let t3 = i32x4_shuffle::<2, 6, 3, 7>(v2, v3);
                                let d0 = dp.add(row_base + w * columns + col_off + t_off);
                                v128_store(d0 as *mut v128, i32x4_shuffle::<0, 1, 4, 5>(t0, t2));
                                v128_store(
                                    d0.add(columns) as *mut v128,
                                    i32x4_shuffle::<2, 3, 6, 7>(t0, t2),
                                );
                                v128_store(
                                    d0.add(2 * columns) as *mut v128,
                                    i32x4_shuffle::<0, 1, 4, 5>(t1, t3),
                                );
                                v128_store(
                                    d0.add(3 * columns) as *mut v128,
                                    i32x4_shuffle::<2, 3, 6, 7>(t1, t3),
                                );
                            }
                            w += 4;
                        }
                        while w < width {
                            let d = dp.add(row_base + w * columns + col_off);
                            for tap_h in 0..8 {
                                *d.add(tap_h) = if valid[tap_h] {
                                    *sp.add(c_base + src_rows[tap_h] * width + w)
                                } else {
                                    0.0
                                };
                            }
                            w += 1;
                        }
                    }
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    for w in 0..width {
                        let d = dp.add(row_base + w * columns + col_off);
                        for tap_h in 0..8 {
                            *d.add(tap_h) = if valid[tap_h] {
                                *sp.add(c_base + src_rows[tap_h] * width + w)
                            } else {
                                0.0
                            };
                        }
                    }
                }
            }
        }
        return;
    }

    if kernel_h == 3
        && kernel_w == 3
        && stride_h == 1
        && stride_w == 1
        && pad_h == 1
        && pad_w == 1
        && width >= 2
    {
        // Fast path for decoder 3x3 rewrite convolutions: loop channel outside `out_w`
        // so the 3 input rows stream sequentially from L1 cache, zero branches on interior.
        // SAFETY: `width >= 2` and all row/column indices are checked.
        unsafe {
            let sp = src.as_ptr();
            let dp = patches.as_mut_ptr();
            for out_h in start_row..end_row {
                let row_base = (out_h - start_row) * width * columns;
                let has_top = out_h > 0;
                let has_bot = out_h + 1 < height;
                for c in 0..in_channels {
                    let c_base = c * height * width;
                    let col_off = c * 9;
                    let p_mid = sp.add(c_base + out_h * width);
                    let p_top = if has_top { p_mid.sub(width) } else { p_mid };
                    let p_bot = if has_bot { p_mid.add(width) } else { p_mid };

                    // Left edge w = 0
                    let d0 = dp.add(row_base + col_off);
                    if has_top {
                        *d0 = 0.0;
                        *d0.add(1) = *p_top;
                        *d0.add(2) = *p_top.add(1);
                    } else {
                        *d0 = 0.0;
                        *d0.add(1) = 0.0;
                        *d0.add(2) = 0.0;
                    }
                    *d0.add(3) = 0.0;
                    *d0.add(4) = *p_mid;
                    *d0.add(5) = *p_mid.add(1);
                    if has_bot {
                        *d0.add(6) = 0.0;
                        *d0.add(7) = *p_bot;
                        *d0.add(8) = *p_bot.add(1);
                    } else {
                        *d0.add(6) = 0.0;
                        *d0.add(7) = 0.0;
                        *d0.add(8) = 0.0;
                    }

                    // Interior w = 1 .. width - 1
                    if has_top && has_bot {
                        let mut d = dp.add(row_base + columns + col_off);
                        for w in 1..width - 1 {
                            let tm = p_top.add(w - 1);
                            let mm = p_mid.add(w - 1);
                            let bm = p_bot.add(w - 1);
                            *d = *tm;
                            *d.add(1) = *tm.add(1);
                            *d.add(2) = *tm.add(2);
                            *d.add(3) = *mm;
                            *d.add(4) = *mm.add(1);
                            *d.add(5) = *mm.add(2);
                            *d.add(6) = *bm;
                            *d.add(7) = *bm.add(1);
                            *d.add(8) = *bm.add(2);
                            d = d.add(columns);
                        }
                    } else {
                        let mut d = dp.add(row_base + columns + col_off);
                        for w in 1..width - 1 {
                            if has_top {
                                let tm = p_top.add(w - 1);
                                *d = *tm;
                                *d.add(1) = *tm.add(1);
                                *d.add(2) = *tm.add(2);
                            } else {
                                *d = 0.0;
                                *d.add(1) = 0.0;
                                *d.add(2) = 0.0;
                            }
                            let mm = p_mid.add(w - 1);
                            *d.add(3) = *mm;
                            *d.add(4) = *mm.add(1);
                            *d.add(5) = *mm.add(2);
                            if has_bot {
                                let bm = p_bot.add(w - 1);
                                *d.add(6) = *bm;
                                *d.add(7) = *bm.add(1);
                                *d.add(8) = *bm.add(2);
                            } else {
                                *d.add(6) = 0.0;
                                *d.add(7) = 0.0;
                                *d.add(8) = 0.0;
                            }
                            d = d.add(columns);
                        }
                    }

                    // Right edge w = width - 1
                    let dr = dp.add(row_base + (width - 1) * columns + col_off);
                    if has_top {
                        *dr = *p_top.add(width - 2);
                        *dr.add(1) = *p_top.add(width - 1);
                        *dr.add(2) = 0.0;
                    } else {
                        *dr = 0.0;
                        *dr.add(1) = 0.0;
                        *dr.add(2) = 0.0;
                    }
                    *dr.add(3) = *p_mid.add(width - 2);
                    *dr.add(4) = *p_mid.add(width - 1);
                    *dr.add(5) = 0.0;
                    if has_bot {
                        *dr.add(6) = *p_bot.add(width - 2);
                        *dr.add(7) = *p_bot.add(width - 1);
                        *dr.add(8) = 0.0;
                    } else {
                        *dr.add(6) = 0.0;
                        *dr.add(7) = 0.0;
                        *dr.add(8) = 0.0;
                    }
                }
            }
        }
        return;
    }

    patches.fill(0.0);
    for out_h in start_row..end_row {
        for out_w in 0..out_width {
            let row = (out_h - start_row) * out_width + out_w;
            for input_channel in 0..in_channels {
                for tap_h in 0..kernel_h {
                    let source_h = out_h * stride_h + tap_h;
                    if source_h < pad_h {
                        continue;
                    }
                    let source_h = source_h - pad_h;
                    if source_h >= height {
                        continue;
                    }
                    for tap_w in 0..kernel_w {
                        let source_w = out_w * stride_w + tap_w;
                        if source_w < pad_w {
                            continue;
                        }
                        let source_w = source_w - pad_w;
                        if source_w >= width {
                            continue;
                        }
                        patches[row * columns
                            + (input_channel * kernel_h + tap_h) * kernel_w
                            + tap_w] = src[(input_channel * height + source_h) * width + source_w];
                    }
                }
            }
        }
    }
}

/// `conv2d` with the weight already `[in_channels * kh * kw, out_channels]`.
fn conv2d_columns(
    x: &Tensor,
    weight_transposed: MatrixRef<'_>,
    bias: &[f32],
    kernel: (usize, usize),
    stride: (usize, usize),
    pad: (usize, usize),
    store: Store,
) -> Tensor {
    let batch = x.dim(0);
    let in_channels = x.dim(1);
    let height = x.dim(2);
    let width = x.dim(3);
    let out_channels = bias.len();
    let (kernel_h, kernel_w) = kernel;
    let (stride_h, stride_w) = stride;
    let (pad_h, pad_w) = pad;
    let out_height = (height + 2 * pad_h - kernel_h) / stride_h + 1;
    let out_width = (width + 2 * pad_w - kernel_w) / stride_w + 1;
    let columns = in_channels * kernel_h * kernel_w;
    assert_eq!(
        weight_transposed.len(),
        columns * out_channels,
        "conv2d weight"
    );
    let stored = if store == Store::Glu {
        out_channels / 2
    } else {
        out_channels
    };
    let mut output = Tensor::zeros(vec![batch, stored, out_height, out_width]);
    let plane = out_height * out_width;

    let rows_per_tile = conv2d_tile_rows(out_width, columns, out_height);
    let mut patches = vec![0.0f32; rows_per_tile * out_width * columns];
    let mut tile_output = vec![0.0f32; rows_per_tile * out_width * out_channels];
    let mut gate = Vec::new();

    for (index, output) in output.data.chunks_mut(stored * plane).enumerate() {
        let src = &x.data
            [index * in_channels * height * width..(index + 1) * in_channels * height * width];
        let mut start_row = 0;
        while start_row < out_height {
            let end_row = (start_row + rows_per_tile).min(out_height);
            let rows = (end_row - start_row) * out_width;
            let patches = &mut patches[..rows * columns];
            im2col_2d(
                src,
                in_channels,
                height,
                width,
                start_row,
                end_row,
                out_width,
                kernel,
                stride,
                pad,
                patches,
            );

            let tile_output = &mut tile_output[..rows * out_channels];
            matmul_by(
                patches,
                weight_transposed,
                tile_output,
                rows,
                columns,
                out_channels,
            );
            store_tile(
                tile_output,
                bias,
                store,
                output,
                plane,
                start_row * out_width,
                &mut gate,
            );
            start_row = end_row;
        }
    }
    output
}

/// Adds scalar `bias` to every element of `slice` in place, using SIMD128 on wasm32.
#[inline(always)]
fn add_bias_plane(slice: &mut [f32], bias: f32) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let bv = f32x4_splat(bias);
        let len = slice.len();
        let mut i = 0;
        // SAFETY: loop bounds ensure valid 128-bit accesses.
        unsafe {
            let p = slice.as_mut_ptr();
            while i + 8 <= len {
                let v0 = v128_load(p.add(i) as *const v128);
                let v1 = v128_load(p.add(i + 4) as *const v128);
                v128_store(p.add(i) as *mut v128, f32x4_add(v0, bv));
                v128_store(p.add(i + 4) as *mut v128, f32x4_add(v1, bv));
                i += 8;
            }
            if i + 4 <= len {
                let v0 = v128_load(p.add(i) as *const v128);
                v128_store(p.add(i) as *mut v128, f32x4_add(v0, bv));
                i += 4;
            }
        }
        while i < len {
            slice[i] += bias;
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for value in slice {
        *value += bias;
    }
}

/// `nn.ConvTranspose1d` over `[N, C, T]`. Weight is `[Cin, Cout, kernel]`.
/// Each input position's contribution is a matmul against the reshaped
/// weight, then scattered into the output.
pub fn conv_transpose1d(
    x: &Tensor,
    weight: &[f32],
    bias: &[f32],
    out_channels: usize,
    kernel: usize,
    stride: usize,
) -> Tensor {
    conv_transpose1d_by(
        x,
        MatrixRef::F32(weight),
        bias,
        out_channels,
        kernel,
        stride,
    )
}

/// `conv_transpose1d` with a weight in either format of `Matrix`.
pub(crate) fn conv_transpose1d_by(
    x: &Tensor,
    weight: MatrixRef<'_>,
    bias: &[f32],
    out_channels: usize,
    kernel: usize,
    stride: usize,
) -> Tensor {
    let batch = x.dim(0);
    let in_channels = x.dim(1);
    let time = x.dim(2);
    let out_time = (time - 1) * stride + kernel;
    let contributions = out_channels * kernel;
    let mut output = Tensor::zeros(vec![batch, out_channels, out_time]);

    let positions_per_tile = (2_000_000 / contributions.max(1)).max(1).min(time);
    let mut block = vec![0.0f32; positions_per_tile * contributions];
    let mut input_block = vec![0.0f32; positions_per_tile * in_channels];
    for index in 0..batch {
        let src = &x.data[index * in_channels * time..(index + 1) * in_channels * time];
        let out_batch = &mut output.data
            [index * out_channels * out_time..(index + 1) * out_channels * out_time];
        let mut start = 0;
        while start < time {
            let end = (start + positions_per_tile).min(time);
            let rows = end - start;
            // The input is channel-major; gather it position-major for the matmul.
            let input = &mut input_block[..rows * in_channels];
            transpose_ch_to_pos(src, time, start, in_channels, rows, input);
            // `weight` is [Cin, Cout, kernel], i.e. already [Cin, Cout*kernel].
            let block = &mut block[..rows * contributions];
            matmul_by(input, weight, block, rows, in_channels, contributions);
            if kernel == 8 {
                // SAFETY: `position * stride + 8 <= out_time` and `channel * 8 + 8 <= contributions`.
                unsafe {
                    let bp = block.as_ptr();
                    let op = out_batch.as_mut_ptr();
                    for channel in 0..out_channels {
                        let out_ch = op.add(channel * out_time);
                        let ch_off = channel * 8;
                        for row in 0..rows {
                            let d = out_ch.add((start + row) * stride);
                            let s = bp.add(row * contributions + ch_off);
                            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                            {
                                use core::arch::wasm32::*;
                                let d0 = v128_load(d as *const v128);
                                let d1 = v128_load(d.add(4) as *const v128);
                                let s0 = v128_load(s as *const v128);
                                let s1 = v128_load(s.add(4) as *const v128);
                                v128_store(d as *mut v128, f32x4_add(d0, s0));
                                v128_store(d.add(4) as *mut v128, f32x4_add(d1, s1));
                            }
                            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                            for tap in 0..8 {
                                *d.add(tap) += *s.add(tap);
                            }
                        }
                    }
                }
            } else {
                for position in start..end {
                    let row = position - start;
                    for channel in 0..out_channels {
                        for tap in 0..kernel {
                            out_batch[channel * out_time + position * stride + tap] +=
                                block[row * contributions + channel * kernel + tap];
                        }
                    }
                }
            }
            start = end;
        }
        for channel in 0..out_channels {
            let base = channel * out_time;
            add_bias_plane(&mut out_batch[base..base + out_time], bias[channel]);
        }
    }
    output
}

/// `nn.ConvTranspose2d` over `[N, C, H, W]`, no padding. Weight is
/// `[Cin, Cout, kH, kW]`.
pub fn conv_transpose2d(
    x: &Tensor,
    weight: &[f32],
    bias: &[f32],
    out_channels: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
) -> Tensor {
    conv_transpose2d_by(
        x,
        MatrixRef::F32(weight),
        bias,
        out_channels,
        kernel,
        stride,
    )
}

/// `conv_transpose2d` with a weight in either format of `Matrix`.
pub(crate) fn conv_transpose2d_by(
    x: &Tensor,
    weight: MatrixRef<'_>,
    bias: &[f32],
    out_channels: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
) -> Tensor {
    let batch = x.dim(0);
    let in_channels = x.dim(1);
    let height = x.dim(2);
    let width = x.dim(3);
    let (kernel_h, kernel_w) = kernel;
    let (stride_h, stride_w) = stride;
    let out_height = (height - 1) * stride_h + kernel_h;
    let out_width = (width - 1) * stride_w + kernel_w;
    let contributions = out_channels * kernel_h * kernel_w;
    let out_plane = out_height * out_width;
    let mut output = Tensor::zeros(vec![batch, out_channels, out_height, out_width]);

    let positions = height * width;
    let positions_per_tile = (2_000_000 / contributions.max(1)).max(1).min(positions);
    let mut block = vec![0.0f32; positions_per_tile * contributions];
    let mut input_block = vec![0.0f32; positions_per_tile * in_channels];
    for index in 0..batch {
        let src = &x.data[index * in_channels * positions..(index + 1) * in_channels * positions];
        let out_batch = &mut output.data
            [index * out_channels * out_plane..(index + 1) * out_channels * out_plane];
        let mut start = 0;
        while start < positions {
            let end = (start + positions_per_tile).min(positions);
            let rows = end - start;
            // Gather the channel planes into a position-major block.
            let input = &mut input_block[..rows * in_channels];
            transpose_ch_to_pos(src, positions, start, in_channels, rows, input);
            // `weight` is [Cin, Cout, kH, kW], i.e. already [Cin, Cout*kH*kW].
            let block = &mut block[..rows * contributions];
            matmul_by(input, weight, block, rows, in_channels, contributions);
            if kernel_h == 8 && kernel_w == 1 && stride_w == 1 {
                // Fast path for decoder frequency conv_transpose2d `(8, 1), stride=(4, 1)`.
                // Scatter in runs within each row `source_h` so 4 consecutive `source_w`
                // positions transpose with SIMD128 and add contiguously into `output`.
                // SAFETY: all source/destination indices are bounded by tensor dimensions.
                unsafe {
                    let bp = block.as_ptr();
                    let op = out_batch.as_mut_ptr();
                    let mut pos = start;
                    while pos < end {
                        let source_h = pos / width;
                        let w_start = pos % width;
                        let run_end = ((source_h + 1) * width).min(end);
                        let run_len = run_end - pos;
                        let row_base = pos - start;
                        let out_h_base = source_h * stride_h;
                        for channel in 0..out_channels {
                            let ch_out = op.add(channel * out_plane);
                            let ch_off = channel * 8;
                            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                            {
                                use core::arch::wasm32::*;
                                let mut k = 0;
                                while k + 4 <= run_len {
                                    let w = w_start + k;
                                    let s0 = bp.add((row_base + k) * contributions + ch_off);
                                    let s1 = s0.add(contributions);
                                    let s2 = s1.add(contributions);
                                    let s3 = s2.add(contributions);
                                    for half in 0..2 {
                                        let toff = half * 4;
                                        let r0 = v128_load(s0.add(toff) as *const v128);
                                        let r1 = v128_load(s1.add(toff) as *const v128);
                                        let r2 = v128_load(s2.add(toff) as *const v128);
                                        let r3 = v128_load(s3.add(toff) as *const v128);
                                        let t0 = i32x4_shuffle::<0, 4, 1, 5>(r0, r1);
                                        let t1 = i32x4_shuffle::<2, 6, 3, 7>(r0, r1);
                                        let t2 = i32x4_shuffle::<0, 4, 1, 5>(r2, r3);
                                        let t3 = i32x4_shuffle::<2, 6, 3, 7>(r2, r3);
                                        let c0 = i32x4_shuffle::<0, 1, 4, 5>(t0, t2);
                                        let c1 = i32x4_shuffle::<2, 3, 6, 7>(t0, t2);
                                        let c2 = i32x4_shuffle::<0, 1, 4, 5>(t1, t3);
                                        let c3 = i32x4_shuffle::<2, 3, 6, 7>(t1, t3);
                                        let d0 = ch_out.add((out_h_base + toff) * out_width + w);
                                        let d1 = d0.add(out_width);
                                        let d2 = d1.add(out_width);
                                        let d3 = d2.add(out_width);
                                        v128_store(
                                            d0 as *mut v128,
                                            f32x4_add(v128_load(d0 as *const v128), c0),
                                        );
                                        v128_store(
                                            d1 as *mut v128,
                                            f32x4_add(v128_load(d1 as *const v128), c1),
                                        );
                                        v128_store(
                                            d2 as *mut v128,
                                            f32x4_add(v128_load(d2 as *const v128), c2),
                                        );
                                        v128_store(
                                            d3 as *mut v128,
                                            f32x4_add(v128_load(d3 as *const v128), c3),
                                        );
                                    }
                                    k += 4;
                                }
                                while k < run_len {
                                    let w = w_start + k;
                                    let s = bp.add((row_base + k) * contributions + ch_off);
                                    for tap_h in 0..8 {
                                        *ch_out.add((out_h_base + tap_h) * out_width + w) +=
                                            *s.add(tap_h);
                                    }
                                    k += 1;
                                }
                            }
                            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                            for k in 0..run_len {
                                let w = w_start + k;
                                let s = bp.add((row_base + k) * contributions + ch_off);
                                for tap_h in 0..8 {
                                    *ch_out.add((out_h_base + tap_h) * out_width + w) +=
                                        *s.add(tap_h);
                                }
                            }
                        }
                        pos = run_end;
                    }
                }
            } else {
                for position in start..end {
                    let row = position - start;
                    let source_h = position / width;
                    let source_w = position % width;
                    for channel in 0..out_channels {
                        for tap_h in 0..kernel_h {
                            for tap_w in 0..kernel_w {
                                out_batch[(channel * out_height + source_h * stride_h + tap_h)
                                    * out_width
                                    + source_w * stride_w
                                    + tap_w] += block[row * contributions
                                    + (channel * kernel_h + tap_h) * kernel_w
                                    + tap_w];
                            }
                        }
                    }
                }
            }
            start = end;
        }
        for channel in 0..out_channels {
            let base = channel * out_plane;
            add_bias_plane(&mut out_batch[base..base + out_plane], bias[channel]);
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_in_place_equals_exp_at_the_edges_of_its_range() {
        let mut values: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            87.9,
            -87.9,
            88.0,
            -88.0,
            88.8,
            -103.5,
            -104.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
            -1e-30,
        ];
        values.extend((0..997).map(|i| i as f32 * 0.21 - 105.0));
        let expected: Vec<u32> = values.iter().map(|value| exp(*value).to_bits()).collect();
        exp_in_place(&mut values);
        let got: Vec<u32> = values.iter().map(|value| value.to_bits()).collect();
        assert_eq!(got, expected);
    }

    /// Every f32 in the fast range against glibc `expf`. Run on the Lambda
    /// processor: `cargo test --release -- --ignored exp_fast_range`.
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[test]
    #[ignore]
    fn exp_fast_range_equals_glibc_for_every_f32() {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let span = (1u64 << 32) / threads as u64;
        let failures: usize = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads as u64)
                .map(|t| {
                    scope.spawn(move || {
                        let mut failures = 0;
                        let mut bits = t * span;
                        let end = if t + 1 == threads as u64 {
                            1 << 32
                        } else {
                            (t + 1) * span
                        };
                        while bits < end {
                            let x: [f32; 4] =
                                std::array::from_fn(|i| f32::from_bits((bits + i as u64) as u32));
                            bits += 4;
                            if !x.iter().all(|v| glibc_exp::in_fast_range(*v)) {
                                continue;
                            }
                            // SAFETY: NEON is part of the aarch64 base architecture.
                            let got = unsafe { glibc_exp::four(x) };
                            for i in 0..4 {
                                if got[i].to_bits() != x[i].exp().to_bits() {
                                    failures += 1;
                                }
                            }
                        }
                        failures
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).sum()
        });
        assert_eq!(failures, 0);
    }

    /// Every finite f32 against `libm::erff`:
    /// `cargo test --release --target wasm32-wasip1 -p stemsplits-htdemucs -- --ignored simd128_erf4`.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[test]
    #[ignore]
    fn simd128_erf4_equals_libm_erff_for_every_finite_f32() {
        use core::arch::wasm32::*;
        let mut failures = Vec::new();
        for bits in (0..=u32::MAX).step_by(4) {
            let x: [f32; 4] = std::array::from_fn(|i| f32::from_bits(bits + i as u32));
            if x.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let mut got = [0.0f32; 4];
            // SAFETY: both arrays hold four values.
            unsafe {
                v128_store(
                    got.as_mut_ptr() as *mut v128,
                    simd128_erf::erf4(v128_load(x.as_ptr() as *const v128)),
                )
            };
            for i in 0..4 {
                if got[i].to_bits() != libm::erff(x[i]).to_bits() && failures.len() < 8 {
                    failures.push(x[i].to_bits());
                }
            }
        }
        assert!(failures.is_empty(), "{failures:08x?}");
    }

    #[test]
    fn gelu_in_place_equals_gelu_one() {
        let mut values: Vec<f32> = (0..4001).map(|i| (i as f32 - 2000.0) * 0.0047).collect();
        values.extend([
            0.0,
            -0.0,
            1e-30,
            -1e-30,
            8.0,
            -8.0,
            1e30,
            f32::NAN,
            f32::INFINITY,
        ]);
        let expected: Vec<u32> = values.iter().map(|v| gelu_one(*v).to_bits()).collect();
        gelu_in_place(&mut values);
        let got: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, expected);
    }

    /// Every finite f32 against `libm::erff`:
    /// `cargo test --release -- --ignored erf4`.
    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore]
    fn erf4_equals_libm_erff_for_every_finite_f32() {
        use core::arch::aarch64::*;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let span = (1u64 << 32) / threads as u64;
        let failures: Vec<u32> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads as u64)
                .map(|t| {
                    scope.spawn(move || {
                        let mut failures = Vec::new();
                        let end = if t + 1 == threads as u64 {
                            1 << 32
                        } else {
                            (t + 1) * span
                        };
                        let mut bits = t * span;
                        while bits < end {
                            let x: [f32; 4] =
                                std::array::from_fn(|i| f32::from_bits((bits + i as u64) as u32));
                            bits += 4;
                            if x.iter().any(|v| !v.is_finite()) {
                                continue;
                            }
                            let mut got = [0.0f32; 4];
                            // SAFETY: NEON is part of the aarch64 base architecture.
                            unsafe {
                                vst1q_f32(got.as_mut_ptr(), neon_erf::erf4(vld1q_f32(x.as_ptr())))
                            };
                            for i in 0..4 {
                                if got[i].to_bits() != libm::erff(x[i]).to_bits()
                                    && failures.len() < 8
                                {
                                    failures.push(x[i].to_bits());
                                }
                            }
                        }
                        failures
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|w| w.join().unwrap())
                .collect()
        });
        assert!(failures.is_empty(), "{failures:08x?}");
    }

    #[test]
    fn group_norm_matches_a_hand_computation() {
        // One group, two channels, two positions: normalise all four values.
        let x = Tensor::new(vec![1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let out = group_norm(x, 1, &[1.0, 1.0], &[0.0, 0.0], 0.0);
        let mean = 2.5;
        let std = (1.25f32).sqrt();
        assert!((out.data[0] - (1.0 - mean) / std).abs() < 1e-6);
        assert!((out.data[3] - (4.0 - mean) / std).abs() < 1e-6);
    }

    #[test]
    fn conv2d_matches_a_hand_computation() {
        let x = Tensor::new(vec![1, 1, 3, 3], (1..=9).map(|v| v as f32).collect());
        let weight = vec![1.0, 1.0, 1.0, 1.0]; // [1, 1, 2, 2]
        let out = conv2d(&x, &weight, &[0.0], 1, (2, 2), (1, 1), (0, 0));
        assert_eq!(out.shape, vec![1, 1, 2, 2]);
        assert_eq!(out.data, vec![12.0, 16.0, 24.0, 28.0]);
    }

    #[test]
    fn conv_transpose2d_matches_a_hand_computation() {
        let x = Tensor::new(vec![1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let weight = vec![1.0, 0.0, 0.0, 1.0]; // [1, 1, 2, 2]
        let out = conv_transpose2d(&x, &weight, &[0.0], 1, (2, 2), (1, 1));
        assert_eq!(out.shape, vec![1, 1, 3, 3]);
        assert_eq!(out.data, vec![1.0, 2.0, 0.0, 3.0, 5.0, 2.0, 0.0, 3.0, 4.0]);
    }

    fn values(count: usize, mut state: u32) -> Vec<f32> {
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    fn bits(x: &Tensor) -> Vec<u32> {
        x.data.iter().map(|v| v.to_bits()).collect()
    }

    /// `glu` as the reference computes it, into a new tensor.
    fn glu_reference(x: &Tensor) -> Tensor {
        let (batch, channels) = (x.dim(0), x.dim(1));
        let half = channels / 2;
        let spatial: usize = x.shape[2..].iter().product();
        let mut shape = x.shape.clone();
        shape[1] = half;
        let mut out = Tensor::zeros(shape);
        for b in 0..batch {
            for c in 0..half {
                for p in 0..spatial {
                    let a = x.data[(b * channels + c) * spatial + p];
                    let g = x.data[(b * channels + c + half) * spatial + p];
                    out.data[(b * half + c) * spatial + p] = a * (1.0 / (1.0 + exp(-g)));
                }
            }
        }
        out
    }

    #[test]
    fn glu_in_place_gives_the_bits_of_a_new_tensor() {
        let x = Tensor::new(vec![3, 6, 2, 300], values(3 * 6 * 600, 7));
        let expected = glu_reference(&x);
        let got = glu(x);
        assert_eq!(got.shape, expected.shape);
        assert_eq!(bits(&got), bits(&expected));
    }

    /// The fused and in-place forms against `glu` of the plain convolution.
    /// Each shape spans three tiles of its convolution.
    #[test]
    fn fused_glu_convolutions_give_the_bits_of_glu_after_the_convolution() {
        // A 3x3 conv2d of 4 to 8 channels: 11 output rows of 5,000 a tile.
        let x = Tensor::new(vec![1, 4, 25, 5000], values(4 * 25 * 5000, 1));
        let conv = ConvWeights::new(&values(8 * 4 * 9, 2), values(8, 3));
        let plain = glu_reference(&conv.conv2d(&x, (3, 3), (1, 1), (1, 1)));
        let fused = conv.conv2d_glu(&x, (3, 3), (1, 1), (1, 1));
        assert_eq!(fused.shape, plain.shape);
        assert_eq!(bits(&fused), bits(&plain));

        // A 1x1 conv2d of 8 to 16 channels: 8 rows of 30,000 a tile.
        let x = Tensor::new(vec![1, 8, 20, 30_000], values(8 * 20 * 30_000, 4));
        let conv = ConvWeights::new(&values(16 * 8, 5), values(16, 6));
        let plain = glu_reference(&conv.conv2d(&x, (1, 1), (1, 1), (0, 0)));
        let mut fused = x.clone();
        conv.conv2d_1x1_glu_in_place(&mut fused);
        assert_eq!(bits(&fused), bits(&plain));

        // A three-tap conv1d of 8 to 16 channels: 83,333 positions a tile.
        let x = Tensor::new(vec![1, 8, 200_000], values(8 * 200_000, 7));
        let conv = ConvWeights::new(&values(16 * 8 * 3, 8), values(16, 9));
        let plain = glu_reference(&conv.conv1d(&x, 3, 1, (1, 1), 1));
        let fused = conv.conv1d_glu(&x, 3, 1, (1, 1), 1);
        assert_eq!(bits(&fused), bits(&plain));

        // A one-tap conv1d of 8 to 16 channels: 250,000 positions a tile.
        let x = Tensor::new(vec![1, 8, 600_000], values(8 * 600_000, 10));
        let conv = ConvWeights::new(&values(16 * 8, 11), values(16, 12));
        let plain = glu_reference(&conv.conv1d(&x, 1, 1, (0, 0), 1));
        let mut fused = x.clone();
        conv.conv1d_1x1_glu_in_place(&mut fused);
        assert_eq!(bits(&fused), bits(&plain));
    }

    /// Zero padding past the end gives the bits of a zero-padded input.
    #[test]
    fn conv1d_right_padding_equals_a_padded_input() {
        let (channels, time, extra) = (3, 997, 3);
        let x = Tensor::new(vec![1, channels, time], values(channels * time, 13));
        let mut padded = Tensor::zeros(vec![1, channels, time + extra]);
        for c in 0..channels {
            padded.data[c * (time + extra)..c * (time + extra) + time]
                .copy_from_slice(&x.data[c * time..(c + 1) * time]);
        }
        let conv = ConvWeights::new(&values(5 * channels * 8, 14), values(5, 15));
        let expected = conv.conv1d(&padded, 8, 4, (2, 2), 1);
        let got = conv.conv1d(&x, 8, 4, (2, 2 + extra), 1);
        assert_eq!(got.shape, expected.shape);
        assert_eq!(bits(&got), bits(&expected));
    }

    #[test]
    fn glu_splits_the_channel_axis() {
        let x = Tensor::new(vec![1, 4, 1], vec![1.0, 2.0, 0.0, 0.0]);
        let out = glu(x);
        // sigmoid(0) = 0.5
        assert_eq!(out.shape, vec![1, 2, 1]);
        assert!((out.data[0] - 0.5).abs() < 1e-6);
        assert!((out.data[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn add_scaled_glu_gives_the_bits_of_glu_and_add_scaled() {
        let x = Tensor::new(vec![2, 6, 137], values(2 * 6 * 137, 21));
        let z = Tensor::new(vec![2, 12, 137], values(2 * 12 * 137, 22));
        let scale = values(6, 23);

        let mut expected = x.clone();
        let residual = glu(z.clone());
        add_scaled(&mut expected, &residual, &scale);

        let mut got = x;
        add_scaled_glu(&mut got, &z, &scale);

        assert_eq!(got.shape, expected.shape);
        assert_eq!(bits(&got), bits(&expected));
    }

    #[test]
    fn conv_transpose2d_fast_path_matches_direct_scatter() {
        let (batch, cin, cout, h, w) = (1, 8, 6, 5, 19);
        let x = Tensor::new(vec![batch, cin, h, w], values(batch * cin * h * w, 31));
        let weight = values(cin * cout * 8, 32);
        let bias = values(cout, 33);
        let got = conv_transpose2d(&x, &weight, &bias, cout, (8, 1), (4, 1));

        let out_h = (h - 1) * 4 + 8;
        let out_w = w;
        let mut expected = Tensor::zeros(vec![batch, cout, out_h, out_w]);
        for c_out in 0..cout {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let mut sum = bias[c_out];
                    for c_in in 0..cin {
                        for sh in 0..h {
                            if oh >= sh * 4 && oh - sh * 4 < 8 {
                                let kh = oh - sh * 4;
                                sum += x.data[(c_in * h + sh) * w + ow]
                                    * weight[(c_in * cout + c_out) * 8 + kh];
                            }
                        }
                    }
                    expected.data[(c_out * out_h + oh) * out_w + ow] = sum;
                }
            }
        }
        assert_eq!(got.shape, expected.shape);
        for (a, b) in got.data.iter().zip(&expected.data) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }
}
