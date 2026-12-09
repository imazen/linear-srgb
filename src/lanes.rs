//! One sample through the same operations as the vector kernels, with every multiply-add fused.
//!
//! Native and precise-portable scalar tiers use these. Default WASM uses the relaxed
//! generic vector kernels for float entry points and slice tails. These are
//! crate-private kernels written out per lane. Keep their operations paired with
//! the private vector copies; `tests/tier_parity.rs` holds them together.

#![cfg_attr(
    all(
        target_arch = "wasm32",
        target_feature = "relaxed-simd",
        not(feature = "precise-portable")
    ),
    allow(dead_code)
)]

use archmage::ScalarToken;
use magetypes::scalar::F32ScalarBackend;

use crate::rational_poly::{
    EXT_L2S_MAX, EXT_L2S_P, EXT_L2S_Q, EXT_S2L_MAX, EXT_S2L_P, EXT_S2L_Q, L2S_P, L2S_Q,
    LINEAR_SCALE, LINEAR_THRESHOLD, S2L_P, S2L_Q, SRGB_THRESHOLD, TWELVE_92,
};
use crate::tf::polynomial::{eval_rational_poly, fast_sqrt_f32, mla_scalar};

#[inline(always)]
fn unit(v: f32) -> f32 {
    if v > 0.0 { v.min(1.0) } else { 0.0 }
}

pub(crate) fn srgb_to_linear(v: f32) -> f32 {
    srgb_to_linear_with_token(ScalarToken, v)
}

#[inline(always)]
pub(crate) fn srgb_to_linear_with_token<T: F32ScalarBackend>(token: T, v: f32) -> f32 {
    let clamped = unit(v);
    if v >= 1.0 {
        return 1.0;
    }
    if clamped <= SRGB_THRESHOLD {
        return clamped * LINEAR_SCALE;
    }
    // Exhaustively verified over all 2^32 f32 values (FMA & non-FMA):
    // max S2L_P(x)/S2L_Q(x) on (SRGB_THRESHOLD, 1.0] is 0.99999964 (0x3f7ffffa < 1.0).
    eval_rational_poly(token, clamped, S2L_P, S2L_Q)
}

pub(crate) fn linear_to_srgb(v: f32) -> f32 {
    linear_to_srgb_with_token(ScalarToken, v)
}

#[inline(always)]
pub(crate) fn linear_to_srgb_with_token<T: F32ScalarBackend>(token: T, v: f32) -> f32 {
    let clamped = unit(v);
    if v >= 1.0 {
        return 1.0;
    }
    if clamped <= LINEAR_THRESHOLD {
        return clamped * TWELVE_92;
    }
    // Exhaustively verified over all 2^32 f32 values (FMA & non-FMA):
    // max L2S_P(sqrt(v))/L2S_Q(sqrt(v)) on (LINEAR_THRESHOLD, 1.0] is 0.99999958 (0x3f7ffff9 < 1.0).
    eval_rational_poly(token, fast_sqrt_f32(clamped), L2S_P, L2S_Q)
}

#[inline(always)]
pub(crate) fn linear_to_srgb_u16_with_token<T: F32ScalarBackend>(token: T, v: f32) -> u16 {
    mla_scalar(token, linear_to_srgb_with_token(token, v), 65535.0, 0.5) as u16
}

pub(crate) fn srgb_to_linear_extended(v: f32) -> f32 {
    let magnitude = v.abs();
    if magnitude > EXT_S2L_MAX {
        return crate::scalar::srgb_to_linear_extended_power(v);
    }
    let result = if magnitude < SRGB_THRESHOLD {
        magnitude * LINEAR_SCALE
    } else {
        eval_rational_poly(ScalarToken, magnitude, EXT_S2L_P, EXT_S2L_Q)
    };
    result.copysign(v)
}

pub(crate) fn linear_to_srgb_extended(v: f32) -> f32 {
    let magnitude = v.abs();
    if magnitude > EXT_L2S_MAX {
        return crate::scalar::linear_to_srgb_extended_power(ScalarToken, v);
    }
    let result = if magnitude < LINEAR_THRESHOLD {
        magnitude * TWELVE_92
    } else {
        eval_rational_poly(ScalarToken, fast_sqrt_f32(magnitude), EXT_L2S_P, EXT_L2S_Q)
    };
    result.copysign(v)
}

pub(crate) fn gamma_to_linear(v: f32, gamma: f32) -> f32 {
    crate::tf::math::gamma(v, gamma)
}

#[cfg(feature = "transfer")]
#[cold]
#[inline(never)]
pub(crate) fn bt709_to_linear(v: f32) -> f32 {
    crate::tf::bt709::bt709_to_linear_with_token(ScalarToken, v)
}

#[cfg(feature = "transfer")]
#[cold]
#[inline(never)]
pub(crate) fn linear_to_bt709(v: f32) -> f32 {
    crate::tf::bt709::linear_to_bt709_with_token(ScalarToken, v)
}

#[cfg(feature = "transfer")]
#[cold]
#[inline(never)]
pub(crate) fn pq_to_linear(v: f32) -> f32 {
    crate::tf::pq::pq_to_linear_with_token(ScalarToken, v)
}

#[cfg(feature = "transfer")]
#[cold]
#[inline(never)]
pub(crate) fn linear_to_pq(v: f32) -> f32 {
    crate::tf::pq::linear_to_pq_with_token(ScalarToken, v)
}

#[cfg(feature = "transfer")]
#[cold]
#[inline(never)]
pub(crate) fn hlg_to_linear(v: f32) -> f32 {
    crate::tf::hlg::hlg_to_linear_with_token(ScalarToken, v)
}

#[cfg(feature = "transfer")]
#[cold]
#[inline(never)]
pub(crate) fn linear_to_hlg(v: f32) -> f32 {
    crate::tf::hlg::linear_to_hlg_with_token(ScalarToken, v)
}
