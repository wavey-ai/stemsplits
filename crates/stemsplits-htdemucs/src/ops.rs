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

/// `gelu_one` four values at a time with `simd128_erf::erf4`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn gelu_in_place(values: &mut [f32]) {
    use core::arch::wasm32::*;
    let mut chunks = values.chunks_exact_mut(4);
    for chunk in &mut chunks {
        if chunk.iter().any(|value| !value.is_finite()) {
            for value in chunk {
                *value = gelu_one(*value);
            }
            continue;
        }
        // SAFETY: the chunk holds four values.
        unsafe {
            let v = v128_load(chunk.as_ptr() as *const v128);
            let erf = simd128_erf::erf4(f32x4_mul(v, f32x4_splat(FRAC_1_SQRT_2)));
            let y = f32x4_mul(
                f32x4_mul(v, f32x4_splat(0.5)),
                f32x4_add(f32x4_splat(1.0), erf),
            );
            v128_store(chunk.as_mut_ptr() as *mut v128, y);
        }
    }
    for value in chunks.into_remainder() {
        *value = gelu_one(*value);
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

    #[inline(always)]
    pub(crate) fn erf4(x: v128) -> v128 {
        let ix = v128_and(x, u32x4_splat(0x7fff_ffff));
        let sign_bit = v128_and(x, u32x4_splat(0x8000_0000));
        let ax = ix;

        // |x| < 2^-28.
        let tiny = mul(add(mul(n(8.0), x), mul(n(EFX8), x)), n(0.125));
        // |x| < 0.84375.
        let z = mul(x, x);
        let r = horner(z, &PP);
        let s = one_plus(z, &QQ);
        let small = add(x, mul(x, f32x4_div(r, s)));
        if u32x4_all_true(u32x4_lt(ix, u32x4_splat(0x3f58_0000))) {
            return v128_bitselect(tiny, small, u32x4_lt(ix, u32x4_splat(0x3180_0000)));
        }
        // |x| < 1.25: `1 - erfc1(x)`.
        let s1 = f32x4_sub(ax, n(1.0));
        let p = horner(s1, &PA);
        let q = one_plus(s1, &QA);
        let erfc1 = f32x4_sub(n(1.0 - ERX), f32x4_div(p, q));
        // Each lane below 1.25 takes one of the branches above, so the
        // result is complete here.
        if u32x4_all_true(u32x4_lt(ix, u32x4_splat(0x3fa0_0000))) {
            let large = v128_xor(f32x4_sub(n(1.0), erfc1), sign_bit);
            let result = v128_bitselect(small, large, u32x4_lt(ix, u32x4_splat(0x3f58_0000)));
            return v128_bitselect(tiny, result, u32x4_lt(ix, u32x4_splat(0x3180_0000)));
        }
        // |x| < 6: `1 - erfc2(x)`.
        let s2 = f32x4_div(n(1.0), mul(ax, ax));
        let near = u32x4_lt(ix, u32x4_splat(0x4036_db6d));
        let r2 = v128_bitselect(horner(s2, &RA), horner(s2, &RB), near);
        let big_s = v128_bitselect(one_plus(s2, &SA), one_plus(s2, &SB), near);
        let z2 = v128_and(ix, u32x4_splat(0xffff_e000));
        let first = expf4(f32x4_sub(mul(f32x4_neg(z2), z2), n(0.5625)));
        let second = expf4(add(
            mul(f32x4_sub(z2, ax), add(z2, ax)),
            f32x4_div(r2, big_s),
        ));
        let erfc2 = f32x4_div(mul(first, second), ax);
        let erfc = v128_bitselect(erfc1, erfc2, u32x4_lt(ix, u32x4_splat(0x3fa0_0000)));
        let large = f32x4_sub(n(1.0), erfc);
        // |x| >= 6.
        let large = v128_bitselect(
            large,
            n(1.0 - f32::from_bits(0x0380_0000)),
            u32x4_lt(ix, u32x4_splat(0x40c0_0000)),
        );
        // `-y` for a negative x.
        let large = v128_xor(large, sign_bit);

        let result = v128_bitselect(small, large, u32x4_lt(ix, u32x4_splat(0x3f58_0000)));
        v128_bitselect(tiny, result, u32x4_lt(ix, u32x4_splat(0x3180_0000)))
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
#[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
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
                for (value, &b) in gate.iter_mut().zip(&x.data[b + offset..b + offset + count]) {
                    *value = -b;
                }
                exp_in_place(gate);
                for (position, value) in gate.iter_mut().enumerate() {
                    *value = x.data[a + offset + position] * (1.0 / (1.0 + *value));
                }
                x.data[destination + offset..destination + offset + count].copy_from_slice(gate);
                offset += count;
            }
        }
    }
    x.data.truncate(batch * half * spatial);
    x.data.shrink_to_fit();
    x.shape[1] = half;
    x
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
            let mut sum = 0.0f64;
            for value in values.iter() {
                sum += *value as f64;
            }
            let mean = (sum / count as f64) as f32;
            let mut variance = 0.0f64;
            for value in values.iter() {
                let delta = *value - mean;
                variance += (delta * delta) as f64;
            }
            let inverse = 1.0 / ((variance / count as f64) as f32 + eps).sqrt();
            for (channel, plane) in values.chunks_mut(spatial).enumerate() {
                let global = group * per_group + channel;
                let (scale, shift) = (weight[global], bias[global]);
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
        let mut sum = 0.0f64;
        for value in values.iter() {
            sum += *value as f64;
        }
        let mean = sum / count;
        let mut variance = 0.0f64;
        for value in values.iter() {
            let delta = *value as f64 - mean;
            variance += delta * delta;
        }
        variance /= count;
        let inverse = 1.0 / ((variance as f32) + eps).sqrt();
        for row in values.chunks_mut(channels) {
            for (c, value) in row.iter_mut().enumerate() {
                let normalised = (*value - mean as f32) * inverse;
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
            let mut mean = 0.0f64;
            for value in row.iter() {
                mean += *value as f64;
            }
            mean /= features as f64;
            let mut variance = 0.0f64;
            for value in row.iter() {
                let delta = *value as f64 - mean;
                variance += delta * delta;
            }
            variance /= features as f64;
            let inverse = 1.0 / ((variance as f32) + eps).sqrt();
            for (feature, value) in row.iter_mut().enumerate() {
                *value = (*value - mean as f32) * inverse * weight[feature] + bias[feature];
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
        for (value, &y) in values.iter_mut().zip(other) {
            *value += y * factor;
        }
    }
}

/// `x + y` in place.
pub fn add_in_place(x: &mut Tensor, y: &Tensor) {
    assert_eq!(x.shape, y.shape, "residual shape");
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
        let mut gate = vec![0.0f32; tile];
        for values in x.data.chunks_mut(channels * spatial).take(batch) {
            let mut start = 0;
            while start < spatial {
                let rows = tile.min(spatial - start);
                let patches = &mut patches[..rows * channels];
                for (row, patch) in patches.chunks_mut(channels).enumerate() {
                    for (channel, value) in patch.iter_mut().enumerate() {
                        *value = values[channel * spatial + start + row];
                    }
                }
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
                    |row| start + row,
                    &mut gate,
                );
                start += rows;
            }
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
/// long, at the positions `position(row)`. With `Store::Glu`, `output` has
/// `out_channels / 2` planes and each value is `a * (1 / (1 + exp(-b)))`, as
/// `glu` computes it from the plain output.
fn store_tile(
    tile: &[f32],
    bias: &[f32],
    store: Store,
    output: &mut [f32],
    plane: usize,
    position: impl Fn(usize) -> usize,
    gate: &mut Vec<f32>,
) {
    let out_channels = bias.len();
    let rows = tile.len() / out_channels;
    match store {
        Store::Plain => {
            for (row, sums) in tile.chunks_exact(out_channels).enumerate() {
                let at = position(row);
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
                    output[channel * plane + position(row)] = a * (1.0 / (1.0 + gate));
                }
            }
        }
    }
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
    let mut patches = vec![0.0f32; rows_per_tile * columns];
    let mut tile_output = vec![0.0f32; rows_per_tile * out_channels];
    let mut gate = Vec::new();

    for (index, output) in output.data.chunks_mut(stored * out_time).enumerate() {
        let mut start = 0;
        while start < out_time {
            let end = (start + rows_per_tile).min(out_time);
            let rows = end - start;
            let patches = &mut patches[..rows * columns];
            patches.fill(0.0);
            for out in start..end {
                let row = out - start;
                for input_channel in 0..in_channels {
                    for tap in 0..kernel {
                        let position = out * stride + tap * dilation;
                        if position < left {
                            continue;
                        }
                        let position = position - left;
                        if position >= time {
                            continue;
                        }
                        patches[row * columns + input_channel * kernel + tap] =
                            x.data[(index * in_channels + input_channel) * time + position];
                    }
                }
            }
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
                out_time,
                |row| start + row,
                &mut gate,
            );
            start = end;
        }
    }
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
        let mut start_row = 0;
        while start_row < out_height {
            let end_row = (start_row + rows_per_tile).min(out_height);
            let rows = (end_row - start_row) * out_width;
            let patches = &mut patches[..rows * columns];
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
                                    + tap_w] = x.data[((index * in_channels + input_channel)
                                    * height
                                    + source_h)
                                    * width
                                    + source_w];
                            }
                        }
                    }
                }
            }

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
                |row| start_row * out_width + row,
                &mut gate,
            );
            start_row = end_row;
        }
    }
    output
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
        let mut start = 0;
        while start < time {
            let end = (start + positions_per_tile).min(time);
            let rows = end - start;
            // The input is channel-major; gather it position-major for the matmul.
            let input = &mut input_block[..rows * in_channels];
            for row in 0..rows {
                for input_channel in 0..in_channels {
                    input[row * in_channels + input_channel] =
                        x.data[(index * in_channels + input_channel) * time + start + row];
                }
            }
            // `weight` is [Cin, Cout, kernel], i.e. already [Cin, Cout*kernel].
            let block = &mut block[..rows * contributions];
            matmul_by(input, weight, block, rows, in_channels, contributions);
            for position in start..end {
                let row = position - start;
                for channel in 0..out_channels {
                    for tap in 0..kernel {
                        output.data[(index * out_channels + channel) * out_time
                            + position * stride
                            + tap] += block[row * contributions + channel * kernel + tap];
                    }
                }
            }
            start = end;
        }
        for channel in 0..out_channels {
            let base = (index * out_channels + channel) * out_time;
            for position in 0..out_time {
                output.data[base + position] += bias[channel];
            }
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
    let mut output = Tensor::zeros(vec![batch, out_channels, out_height, out_width]);

    let positions = height * width;
    let positions_per_tile = (2_000_000 / contributions.max(1)).max(1).min(positions);
    let mut block = vec![0.0f32; positions_per_tile * contributions];
    let mut input_block = vec![0.0f32; positions_per_tile * in_channels];
    for index in 0..batch {
        let mut start = 0;
        while start < positions {
            let end = (start + positions_per_tile).min(positions);
            let rows = end - start;
            // Gather the channel planes into a position-major block.
            let input = &mut input_block[..rows * in_channels];
            for row in 0..rows {
                let position = start + row;
                for input_channel in 0..in_channels {
                    input[row * in_channels + input_channel] =
                        x.data[index * in_channels * height * width
                            + input_channel * height * width
                            + position];
                }
            }
            // `weight` is [Cin, Cout, kH, kW], i.e. already [Cin, Cout*kH*kW].
            let block = &mut block[..rows * contributions];
            matmul_by(input, weight, block, rows, in_channels, contributions);
            for position in start..end {
                let row = position - start;
                let source_h = position / width;
                let source_w = position % width;
                for channel in 0..out_channels {
                    for tap_h in 0..kernel_h {
                        for tap_w in 0..kernel_w {
                            output.data[((index * out_channels + channel) * out_height
                                + source_h * stride_h
                                + tap_h)
                                * out_width
                                + source_w * stride_w
                                + tap_w] += block[row * contributions
                                + (channel * kernel_h + tap_h) * kernel_w
                                + tap_w];
                        }
                    }
                }
            }
            start = end;
        }
        for channel in 0..out_channels {
            let base = (index * out_channels + channel) * out_height * out_width;
            for position in 0..(out_height * out_width) {
                output.data[base + position] += bias[channel];
            }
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
}
