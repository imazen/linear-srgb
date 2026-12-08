//! PQ (SMPTE ST 2084) transfer function (scalar + generic SIMD).

use super::polynomial;
use super::polynomial::{Mla, fast_sqrt_f32, mla_scalar};
#[allow(unused_imports)]
use num_traits::Float; // provides powf/sqrt via libm in no_std

// =============================================================================
// Scalar
// =============================================================================

/// PQ EOTF for normalized signal values. Uses the ST 2084 formula in the dark
/// toe and a two-segment rational approximation over the remainder of the range.
#[inline]
pub fn pq_to_linear(v: f32) -> f32 {
    archmage::attuned!(pq_to_linear_scalar(v))
}

#[archmage::attune(_*_t, define(f32x4))]
fn pq_to_linear_scalar(token: Token, v: f32) -> f32 {
    pq_to_linear_with_token(token, v)
}

#[inline(always)]
pub(crate) fn pq_to_linear_with_token<T: magetypes::scalar::F32ScalarBackend>(
    token: T,
    v: f32,
) -> f32 {
    if v.is_nan() || v <= 0.0 || v >= 1.0 || v < EOTF_POLY_FLOOR {
        return pq_to_linear_precise(v);
    }
    let x = mla_scalar(token, v, v, v);
    if v < 0.25 {
        polynomial::eval_rational_poly(token, x, PQ_EOTF_P_SMALL, PQ_EOTF_Q_SMALL)
    } else {
        polynomial::eval_rational_poly(token, x, PQ_EOTF_P_LARGE, PQ_EOTF_Q_LARGE)
    }
}

/// PQ inverse EOTF for normalized linear light. Uses the ST 2084 formula for
/// values below 1e-7 and a rational approximation above that threshold.
#[inline]
pub fn linear_to_pq(v: f32) -> f32 {
    archmage::attuned!(linear_to_pq_scalar(v))
}

#[archmage::attune(_*_t, define(f32x4))]
fn linear_to_pq_scalar(token: Token, v: f32) -> f32 {
    linear_to_pq_with_token(token, v)
}

#[inline(always)]
pub(crate) fn linear_to_pq_with_token<T: magetypes::scalar::F32ScalarBackend>(
    token: T,
    v: f32,
) -> f32 {
    if v.is_nan() || v <= 0.0 || v >= 1.0 || v < OETF_POLY_FLOOR {
        return linear_to_pq_precise(v);
    }
    let a = fast_sqrt_f32(fast_sqrt_f32(v));
    if a < 0.1 {
        polynomial::eval_rational_poly(token, a, PQ_INV_P_SMALL, PQ_INV_Q_SMALL)
    } else {
        polynomial::eval_rational_poly(token, a, PQ_INV_P_LARGE, PQ_INV_Q_LARGE)
    }
}

const M1: f64 = 2610.0 / 16384.0;
const M2: f64 = 2523.0 / 32.0;
const C1: f64 = 3424.0 / 4096.0;
const C2: f64 = 2413.0 / 128.0;
const C3: f64 = 2392.0 / 128.0;

const EOTF_POLY_FLOOR: f32 = 0.02;
const OETF_POLY_FLOOR: f32 = 1e-7;

#[inline]
fn pq_to_linear_precise(v: f32) -> f32 {
    if v.is_nan() {
        return v;
    }
    if v <= 0.0 {
        return 0.0;
    }
    if v >= 1.0 {
        return 1.0;
    }
    let vp = f64::from(v).powf(1.0 / M2);
    (((vp - C1).max(0.0) / (C2 - C3 * vp)).powf(1.0 / M1)) as f32
}

#[inline]
fn linear_to_pq_precise_f64(v: f32) -> f64 {
    let vp = f64::from(v).powf(M1);
    ((C1 + C2 * vp) / (1.0 + C3 * vp)).powf(M2)
}

#[inline]
fn linear_to_pq_precise(v: f32) -> f32 {
    if v.is_nan() {
        return v;
    }
    if v <= 0.0 {
        return 0.0;
    }
    if v >= 1.0 {
        return 1.0;
    }
    linear_to_pq_precise_f64(v) as f32
}

#[cold]
#[inline(never)]
fn linear_to_pq_u8_precise_cold(linear: f32) -> u8 {
    let scaled = linear_to_pq_precise_f64(linear) * 255.0;
    let floor = scaled as u8;
    floor.saturating_add(u8::from(scaled - f64::from(floor) >= 0.5))
}

#[cold]
#[inline(never)]
fn linear_to_pq_u16_precise_cold(linear: f32) -> u16 {
    let scaled = linear_to_pq_precise_f64(linear) * 65535.0;
    let floor = scaled as u16;
    floor.saturating_add(u16::from(scaled - f64::from(floor) >= 0.5))
}

/// Convert linear light normalized to 10,000 nits to a full-range 8-bit ST 2084
/// (PQ) code matching `f64` ST 2084 evaluation with single nearest-integer
/// rounding (ties upward).
///
/// Uses the fast rational approximation away from quantization half-steps and
/// falls back to exact `f64` ST 2084 powers inside the proven error guard band
/// and dark toe (`< 1e-7`), matching direct `f64` evaluation across every `f32`
/// input. `NaN` and nonpositive inputs return `0`; inputs `>= 1.0` (including
/// `+infinity`) return `255`.
#[inline]
pub fn linear_to_pq_u8_precise(linear: f32) -> u8 {
    if linear.is_nan() || linear <= 0.0 {
        return 0;
    }
    if linear >= 1.0 {
        return u8::MAX;
    }
    if linear < OETF_POLY_FLOOR {
        return linear_to_pq_u8_precise_cold(linear);
    }
    // Exhaustive over all 195,641,451 f32 inputs in [1e-7, 1.0): max rational
    // error is 7.101e-7 (both FMA and non-FMA), so 7.101e-7 * 255 = 0.0001811
    // steps. Guarding ±0.00025 around half-steps guarantees exact f64 rounding.
    let pq = linear_to_pq(linear);
    let scaled = f64::from(pq) * 255.0;
    let floor = scaled as u32;
    let frac = scaled - f64::from(floor);
    if (frac - 0.5).abs() < 0.00025 {
        return linear_to_pq_u8_precise_cold(linear);
    }
    (floor + u32::from(frac >= 0.5)).min(u32::from(u8::MAX)) as u8
}

/// Convert linear light normalized to 10,000 nits to a full-range 16-bit
/// ST 2084 (PQ) code matching `f64` ST 2084 evaluation with single
/// nearest-integer rounding (ties upward).
///
/// Uses the fast rational approximation away from quantization half-steps and
/// falls back to exact `f64` ST 2084 powers inside the proven error guard band
/// and dark toe (`< 1e-7`), matching direct `f64` evaluation across every `f32`
/// input. `NaN` and nonpositive inputs return `0`; inputs `>= 1.0` (including
/// `+infinity`) return `65535`.
#[inline]
pub fn linear_to_pq_u16_precise(linear: f32) -> u16 {
    if linear.is_nan() || linear <= 0.0 {
        return 0;
    }
    if linear >= 1.0 {
        return u16::MAX;
    }
    if linear < OETF_POLY_FLOOR {
        return linear_to_pq_u16_precise_cold(linear);
    }
    // Exhaustive over all 195,641,451 f32 inputs in [1e-7, 1.0): max rational
    // error is 8.521e-8 for a < 0.1 (linear < 1e-4, 0.00558 u16 steps) and
    // 7.101e-7 for a >= 0.1 (0.04654 u16 steps), both FMA and non-FMA.
    let pq = linear_to_pq(linear);
    let eps = if linear < 0.00009999_f32 {
        0.007_f64
    } else {
        0.050_f64
    };
    let scaled = f64::from(pq) * 65535.0;
    let floor = scaled as u32;
    let frac = scaled - f64::from(floor);
    if (frac - 0.5).abs() < eps {
        return linear_to_pq_u16_precise_cold(linear);
    }
    (floor + u32::from(frac >= 0.5)).min(u32::from(u16::MAX)) as u16
}

#[inline(always)]
pub(crate) fn linear_to_pq_u16_with_token<T: magetypes::scalar::F32ScalarBackend>(
    token: T,
    v: f32,
) -> u16 {
    if v.is_nan() || v <= 0.0 {
        return 0;
    }
    if v >= 1.0 {
        return u16::MAX;
    }
    let pq = linear_to_pq_with_token(token, v).min(1.0);
    mla_scalar(token, pq, 65535.0, 0.5) as u16
}

#[inline(always)]
pub(crate) fn linear_alpha_u16_with_token<T: magetypes::scalar::F32ScalarBackend>(
    token: T,
    a: f32,
) -> u16 {
    let clamped = if a.is_nan() || a <= 0.0 {
        0.0
    } else {
        a.min(1.0)
    };
    mla_scalar(token, clamped, 65535.0, 0.5) as u16
}

#[archmage::attune(_*_t)]
fn linear_to_pq_u16_scalar(token: Token, v: f32) -> u16 {
    linear_to_pq_u16_with_token(token, v)
}

#[cold]
#[inline(never)]
pub(crate) fn linear_to_pq_u16_scalar_slice(input: &[f32], output: &mut [u16]) {
    for (inp, out) in input.iter().zip(output.iter_mut()) {
        *out = linear_to_pq_u16_with_token(archmage::ScalarToken, *inp);
    }
}

#[cold]
#[inline(never)]
pub(crate) fn linear_to_pq_u16_rgba_scalar_slice(input: &[f32], output: &mut [u16]) {
    for (src, dst) in input
        .as_chunks::<4>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<4>().0.iter_mut())
    {
        dst[0] = linear_to_pq_u16_with_token(archmage::ScalarToken, src[0]);
        dst[1] = linear_to_pq_u16_with_token(archmage::ScalarToken, src[1]);
        dst[2] = linear_to_pq_u16_with_token(archmage::ScalarToken, src[2]);
        dst[3] = linear_alpha_u16_with_token(archmage::ScalarToken, src[3]);
    }
}

/// Convert linear light normalized to 10,000 nits to a full-range 16-bit
/// ST 2084 (PQ) code via rational polynomial.
///
/// Perfect `0/65536` roundtrip with [`pq_to_linear`]; max ±1 level on
/// continuous inputs straddling a half-step (use
/// [`crate::precise::linear_to_pq_u16`] for exact `f64`-rounded tie-breaking).
/// `NaN` and nonpositive inputs return `0`; inputs `>= 1.0` return `65535`.
///
/// Matches the corresponding lane of [`crate::default::linear_to_pq_u16_slice`].
#[inline]
pub fn linear_to_pq_u16(linear: f32) -> u16 {
    archmage::attuned!(linear_to_pq_u16_scalar(linear))
}

/// Convert normalized ST 2084 signals to linear light normalized to 10,000 nits.
/// Uses the reference formula with f64 intermediates throughout the range.
/// Inputs clip to [0, 1], NaNs propagate, and black and white are exact.
pub fn pq_to_linear_precise_slice(values: &mut [f32]) {
    for value in values {
        *value = pq_to_linear_precise(*value);
    }
}

/// Convert linear light normalized to 10,000 nits to normalized ST 2084 signals.
/// Uses the reference formula with f64 intermediates throughout the range.
/// Inputs clip to [0, 1], NaNs propagate, and zero encodes to exact zero.
pub fn linear_to_pq_precise_slice(values: &mut [f32]) {
    for value in values {
        *value = linear_to_pq_precise(*value);
    }
}

// =============================================================================
// Coefficients
// =============================================================================

// Two-range EOTF: split at signal = 0.25 for sub-U16-step roundtrip accuracy.
// Fitted with relative-error weighting (minimax in signal-space roundtrip).
pub(crate) const PQ_EOTF_P_SMALL: [f32; 5] = [
    4.36033203e-10,
    -1.53651077e-07,
    2.06864196e-06,
    2.80304711e-03,
    1.47809948e-02,
];
pub(crate) const PQ_EOTF_Q_SMALL: [f32; 5] = [
    -9.89955022e-03,
    1.89911767e+00,
    -1.34828020e+00,
    -7.10547502e-01,
    1.00000000e+00,
];
pub(crate) const PQ_EOTF_P_LARGE: [f32; 5] = [
    5.43046166e-04,
    -6.31017431e-03,
    2.90480734e-01,
    9.80363032e-01,
    2.22819483e-01,
];
pub(crate) const PQ_EOTF_Q_LARGE: [f32; 5] = [
    1.58688561e+02,
    -1.60764060e+02,
    6.51370372e+01,
    -1.26438391e+01,
    1.00000000e+00,
];

pub(crate) const PQ_INV_P_LARGE: [f32; 5] =
    [1.351392e-2, -1.095778, 5.522776e1, 1.492516e2, 4.838434e1];
pub(crate) const PQ_INV_Q_LARGE: [f32; 5] =
    [1.012416, 2.016708e1, 9.26371e1, 1.120607e2, 2.590418e1];

pub(crate) const PQ_INV_P_SMALL: [f32; 5] = [
    9.863406e-6,
    3.881234e-1,
    1.352821e2,
    6.889862e4,
    -2.864824e5,
];
pub(crate) const PQ_INV_Q_SMALL: [f32; 5] =
    [3.371868e1, 1.477719e3, 1.608477e4, -4.389884e4, -2.072546e5];

use magetypes::simd::{backends::*, generic::*};

#[cold]
#[inline(never)]
fn pq_to_linear_fallback<const N: usize>(source: [f32; N], mut result: [f32; N]) -> [f32; N] {
    for (s, o) in source.into_iter().zip(&mut result) {
        if s.is_nan() || (0.0 < s && s < EOTF_POLY_FLOOR) {
            *o = pq_to_linear_precise(s);
        }
    }
    result
}

#[cold]
#[inline(never)]
fn linear_to_pq_fallback<const N: usize>(source: [f32; N], mut result: [f32; N]) -> [f32; N] {
    for (s, o) in source.into_iter().zip(&mut result) {
        if s.is_nan() || (0.0 < s && s < OETF_POLY_FLOOR) {
            *o = linear_to_pq_precise(s);
        }
    }
    result
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
#[cold]
#[inline(never)]
fn linear_to_pq_int_fallback<const N: usize>(source: [f32; N], mut result: [f32; N]) -> [f32; N] {
    for (s, o) in source.into_iter().zip(&mut result) {
        if 0.0 < s && s < OETF_POLY_FLOOR {
            *o = linear_to_pq_precise(s);
        }
    }
    result
}

macro_rules! pq_for {
    (
        $decode_poly:ident,
        $decode_cfg:ident,
        $decode:ident,
        $decode_slice_cfg:ident,
        $decode_slice:ident,
        $encode_poly:ident,
        $encode_cfg:ident,
        $encode:ident,
        $encode_slice_cfg:ident,
        $encode_slice:ident,
        $float:ident,
        $backend:ident,
        $blend_poly:ident,
        $width:literal
    ) => {
        #[inline(always)]
        fn $decode_poly<T: $backend>(t: T, v: $float<T>) -> ($float<T>, $float<T>) {
            let floor = $float::splat_t(t, EOTF_POLY_FLOOR);
            let one = $float::splat_t(t, 1.0);
            // Keep the small fit above its pole even on lanes replaced below.
            let a = polynomial::clamp_non_nan_bounds!($float, v, floor, one);
            let x = a.mla(a, a);
            let small = a.simd_lt($float::splat_t(t, 0.25));
            let p = polynomial::$blend_poly(t, x, small, PQ_EOTF_P_SMALL, PQ_EOTF_P_LARGE);
            let q = polynomial::$blend_poly(t, x, small, PQ_EOTF_Q_SMALL, PQ_EOTF_Q_LARGE);
            let zero = $float::zero_t(t);
            let positive = v.simd_gt(zero);
            let result = $float::blend(v.simd_ge(one), one, (p / q) & positive);
            let fallback = (positive & v.simd_lt(floor)) | v.simd_ne(v);
            (fallback, result)
        }

        #[allow(dead_code)]
        #[inline(always)]
        pub(crate) fn $decode_cfg<T: $backend, const RAILS: bool>(t: T, v: $float<T>) -> $float<T> {
            if !RAILS {
                let x = v.mla(v, v);
                let small = v.simd_lt($float::splat_t(t, 0.25));
                let p = polynomial::$blend_poly(t, x, small, PQ_EOTF_P_SMALL, PQ_EOTF_P_LARGE);
                let q = polynomial::$blend_poly(t, x, small, PQ_EOTF_Q_SMALL, PQ_EOTF_Q_LARGE);
                return p / q;
            }
            let (fallback, result) = $decode_poly(t, v);
            if fallback.bitcast_to_i32().any_true() {
                $float::from_array_t(t, pq_to_linear_fallback(v.to_array(), result.to_array()))
            } else {
                result
            }
        }

        #[allow(dead_code)]
        #[inline(always)]
        pub(crate) fn $decode<T: $backend>(t: T, v: $float<T>) -> $float<T> {
            $decode_cfg::<T, true>(t, v)
        }

        #[allow(dead_code)]
        #[inline(always)]
        pub(crate) fn $decode_slice_cfg<T: $backend, const RAILS: bool>(t: T, values: &mut [f32]) {
            if !RAILS {
                fn tail<T: $backend>(t: T, chunk: [f32; $width]) -> [f32; $width] {
                    $decode_cfg::<T, false>(t, $float::from_array_t(t, chunk)).to_array()
                }
                crate::kernels::map_slice_inline!(
                    values,
                    $width,
                    t,
                    |chunk| $decode_cfg::<T, false>(t, $float::from_array_t(t, chunk)).to_array(),
                    tail::<T>
                );
                return;
            }
            // The block kernel reuses its polynomial result when patching
            // exceptional lanes with the reference formula.
            fn slow<T: $backend>(t: T, chunk: [f32; $width]) -> [f32; $width] {
                $decode(t, $float::from_array_t(t, chunk)).to_array()
            }
            crate::kernels::map_slice_inline!(
                values,
                $width,
                t,
                |chunk| $decode(t, $float::from_array_t(t, chunk)).to_array(),
                slow::<T>
            );
        }

        #[allow(dead_code)]
        #[inline(always)]
        pub(crate) fn $decode_slice<T: $backend>(t: T, values: &mut [f32]) {
            $decode_slice_cfg::<T, true>(t, values);
        }

        #[inline(always)]
        fn $encode_poly<T: $backend>(t: T, v: $float<T>) -> ($float<T>, $float<T>) {
            let floor = $float::splat_t(t, OETF_POLY_FLOOR);
            let one = $float::splat_t(t, 1.0);
            let a = polynomial::clamp_non_nan_bounds!($float, v, floor, one);
            let a4 = a.fast_sqrt().fast_sqrt();
            let small = a4.simd_lt($float::splat_t(t, 0.1));
            let p = polynomial::$blend_poly(t, a4, small, PQ_INV_P_SMALL, PQ_INV_P_LARGE);
            let q = polynomial::$blend_poly(t, a4, small, PQ_INV_Q_SMALL, PQ_INV_Q_LARGE);
            let zero = $float::zero_t(t);
            let positive = v.simd_gt(zero);
            let result = $float::blend(v.simd_ge(one), one, (p / q) & positive);
            let fallback = (positive & v.simd_lt(floor)) | v.simd_ne(v);
            (fallback, result)
        }

        #[allow(dead_code)]
        #[inline(always)]
        pub(crate) fn $encode_cfg<T: $backend, const RAILS: bool>(t: T, v: $float<T>) -> $float<T> {
            if !RAILS {
                let a4 = v.fast_sqrt().fast_sqrt();
                let small = a4.simd_lt($float::splat_t(t, 0.1));
                let p = polynomial::$blend_poly(t, a4, small, PQ_INV_P_SMALL, PQ_INV_P_LARGE);
                let q = polynomial::$blend_poly(t, a4, small, PQ_INV_Q_SMALL, PQ_INV_Q_LARGE);
                return p / q;
            }
            let (fallback, result) = $encode_poly(t, v);
            if fallback.bitcast_to_i32().any_true() {
                $float::from_array_t(t, linear_to_pq_fallback(v.to_array(), result.to_array()))
            } else {
                result
            }
        }

        #[allow(dead_code)]
        #[inline(always)]
        pub(crate) fn $encode<T: $backend>(t: T, v: $float<T>) -> $float<T> {
            $encode_cfg::<T, true>(t, v)
        }

        #[allow(dead_code)]
        #[inline(always)]
        pub(crate) fn $encode_slice_cfg<T: $backend, const RAILS: bool>(t: T, values: &mut [f32]) {
            if !RAILS {
                fn tail<T: $backend>(t: T, chunk: [f32; $width]) -> [f32; $width] {
                    $encode_cfg::<T, false>(t, $float::from_array_t(t, chunk)).to_array()
                }
                crate::kernels::map_slice_inline!(
                    values,
                    $width,
                    t,
                    |chunk| $encode_cfg::<T, false>(t, $float::from_array_t(t, chunk)).to_array(),
                    tail::<T>
                );
                return;
            }
            fn slow<T: $backend>(t: T, chunk: [f32; $width]) -> [f32; $width] {
                $encode(t, $float::from_array_t(t, chunk)).to_array()
            }
            crate::kernels::map_slice_inline!(
                values,
                $width,
                t,
                |chunk| $encode(t, $float::from_array_t(t, chunk)).to_array(),
                slow::<T>
            );
        }

        #[allow(dead_code)]
        #[inline(always)]
        pub(crate) fn $encode_slice<T: $backend>(t: T, values: &mut [f32]) {
            $encode_slice_cfg::<T, true>(t, values);
        }
    };
}

pq_for!(
    pq_to_linear_poly_x4,
    pq_to_linear_x4_cfg,
    pq_to_linear_x4,
    pq_to_linear_slice_x4_cfg,
    pq_to_linear_slice_x4,
    linear_to_pq_poly_x4,
    linear_to_pq_x4_cfg,
    linear_to_pq_x4,
    linear_to_pq_slice_x4_cfg,
    linear_to_pq_slice_x4,
    f32x4,
    F32x4Convert,
    eval_blended_poly_x4,
    4
);
pq_for!(
    pq_to_linear_poly_x8,
    pq_to_linear_x8_cfg,
    pq_to_linear_x8,
    pq_to_linear_slice_x8_cfg,
    pq_to_linear_slice_x8,
    linear_to_pq_poly_x8,
    linear_to_pq_x8_cfg,
    linear_to_pq_x8,
    linear_to_pq_slice_x8_cfg,
    linear_to_pq_slice_x8,
    f32x8,
    F32x8Convert,
    eval_blended_poly_x8,
    8
);
pq_for!(
    pq_to_linear_poly_x16,
    pq_to_linear_x16_cfg,
    pq_to_linear_x16,
    pq_to_linear_slice_x16_cfg,
    pq_to_linear_slice_x16,
    linear_to_pq_poly_x16,
    linear_to_pq_x16_cfg,
    linear_to_pq_x16,
    linear_to_pq_slice_x16_cfg,
    linear_to_pq_slice_x16,
    f32x16,
    F32x16Convert,
    eval_blended_poly_x16,
    16
);

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
macro_rules! pq_u16_for {
    (
        $encode_clamped:ident,
        $encode_u16_slice:ident,
        $float:ident,
        $backend:ident,
        $blend_poly:ident,
        $width:literal
    ) => {
        #[inline(always)]
        fn $encode_clamped<T: $backend, const RGBA: bool>(t: T, v: $float<T>) -> $float<T> {
            let floor = $float::splat_t(t, OETF_POLY_FLOOR);
            let one = $float::splat_t(t, 1.0);
            let a = polynomial::clamp_non_nan_bounds!($float, v, floor, one);
            let a4 = a.fast_sqrt().fast_sqrt();
            let small = a4.simd_lt($float::splat_t(t, 0.1));
            let p = polynomial::$blend_poly(t, a4, small, PQ_INV_P_SMALL, PQ_INV_P_LARGE);
            let q = polynomial::$blend_poly(t, a4, small, PQ_INV_Q_SMALL, PQ_INV_Q_LARGE);
            let zero = $float::zero_t(t);
            let positive = v.simd_gt(zero);
            let clamped = (p / q).min_fast(one) & positive;
            let mut result = $float::blend(v.simd_ge(one), one, clamped);
            let mut dark_toe = positive & v.simd_lt(floor);
            if RGBA {
                dark_toe = dark_toe.with_rgba_alpha(zero);
            }
            if dark_toe.bitcast_to_i32().any_true() {
                result = $float::from_array_t(
                    t,
                    linear_to_pq_int_fallback(v.to_array(), result.to_array()),
                );
            }
            if RGBA {
                let alpha = polynomial::clamp_zero_one!(v, zero, one);
                result = result.with_rgba_alpha(alpha);
            }
            result
        }

        #[inline(always)]
        pub(crate) fn $encode_u16_slice<T: $backend, const RGBA: bool>(
            t: T,
            input: &[f32],
            output: &mut [u16],
        ) {
            const TRUNC: u32 = magetypes::numerics::IntConvert::new()
                .trunc()
                .in_range()
                .bits();
            let (in_chunks, in_rem) = input.as_chunks::<$width>();
            let (out_chunks, out_rem) = output.as_chunks_mut::<$width>();
            let scale = $float::splat_t(t, 65535.0);
            let bias = $float::splat_t(t, 0.5);
            for (inp, out) in in_chunks.iter().zip(out_chunks.iter_mut()) {
                let pq = $encode_clamped::<T, RGBA>(t, $float::from_array_t(t, *inp));
                *out = pq.mla(scale, bias).to_u16_with::<TRUNC>();
            }
            if !in_rem.is_empty() {
                if RGBA {
                    linear_to_pq_u16_rgba_scalar_slice(in_rem, out_rem);
                } else {
                    linear_to_pq_u16_scalar_slice(in_rem, out_rem);
                }
            }
        }
    };
}

#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
pq_u16_for!(
    linear_to_pq_clamped_x4,
    linear_to_pq_u16_slice_x4,
    f32x4,
    F32x4Convert,
    eval_blended_poly_x4,
    4
);

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pq_u16_for!(
    linear_to_pq_clamped_x8,
    linear_to_pq_u16_slice_x8,
    f32x8,
    F32x8Convert,
    eval_blended_poly_x8,
    8
);

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
pq_u16_for!(
    linear_to_pq_clamped_x16,
    linear_to_pq_u16_slice_x16,
    f32x16,
    F32x16Convert,
    eval_blended_poly_x16,
    16
);
