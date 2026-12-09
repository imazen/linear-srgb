//! HLG (ARIB STD-B67) transfer function (scalar + width-generic SIMD with const-generic rail ablation).

use super::math;
use super::polynomial::{SimdF32Mask, mla_scalar};
use magetypes::simd::backends::F32x4Convert;

// =============================================================================
// Scalar
// =============================================================================

const HLG_A: f32 = 0.17883277;
pub(crate) const HLG_B: f32 = 0.28466892; // 1 - 4 * A
pub(crate) const HLG_C: f32 = 0.55991073; // 0.5 - A * ln(4 * A)
pub(crate) const HLG_A_INV_LOG2E: f32 = HLG_A * core::f32::consts::LN_2; // A * ln(2) for log2 conversion
pub(crate) const HLG_INV_A_LOG2E: f32 = core::f32::consts::LOG2_E / HLG_A; // log2(e) / A for exp2 conversion

/// HLG inverse OETF: signal → scene linear. Uses Magemath for the exponential segment.
#[inline]
pub fn hlg_to_linear(v: f32) -> f32 {
    archmage::attuned!(hlg_to_linear_scalar(v), [_v3, _neon, _wasm128, _scalar])
}

#[archmage::attune(make(_v3_t, _neon_t, _wasm128_t, _scalar_t))]
fn hlg_to_linear_scalar(token: Token, v: f32) -> f32 {
    hlg_to_linear_with_token(token, v)
}

#[inline(always)]
pub(crate) fn hlg_to_linear_with_token<T: F32x4Convert>(token: T, v: f32) -> f32 {
    if v <= 0.0 || v.is_nan() {
        0.0
    } else if v <= 0.5 {
        (v * v) * (1.0 / 3.0)
    } else {
        (math::exp2_with_token(token, (v - HLG_C) * HLG_INV_A_LOG2E) + HLG_B) * (1.0 / 12.0)
    }
}

/// HLG OETF: scene linear → signal. Uses Magemath for the logarithmic segment.
#[inline]
pub fn linear_to_hlg(v: f32) -> f32 {
    archmage::attuned!(linear_to_hlg_scalar(v), [_v3, _neon, _wasm128, _scalar])
}

#[archmage::attune(make(_v3_t, _neon_t, _wasm128_t, _scalar_t))]
fn linear_to_hlg_scalar(token: Token, v: f32) -> f32 {
    linear_to_hlg_with_token(token, v)
}

#[inline(always)]
pub(crate) fn linear_to_hlg_with_token<T: F32x4Convert>(token: T, v: f32) -> f32 {
    if v <= 0.0 || v.is_nan() {
        0.0
    } else if v <= 1.0 / 12.0 {
        super::polynomial::fast_sqrt_f32(3.0 * v)
    } else {
        mla_scalar(
            token,
            HLG_A_INV_LOG2E,
            math::log2_with_token(token, 12.0 * v - HLG_B),
            HLG_C,
        )
        .max(0.5)
    }
}

// =============================================================================
// Width-generic SIMD (x4 / x8 / x16, const-generic RAILS)
// =============================================================================

#[cold]
#[inline(never)]
fn hlg_to_linear_fallback<T: F32x4Convert, const N: usize>(t: T, v: [f32; N]) -> [f32; N] {
    v.map(|x| hlg_to_linear_with_token(t, x))
}

#[inline(always)]
pub(crate) fn try_hlg_to_linear<V: SimdF32Mask<N>, const N: usize>(t: V::Token, v: V) -> Option<V> {
    let zero = V::zero(t);
    let half = V::splat(t, 0.5);
    let third = V::splat(t, 1.0 / 3.0);
    let inv_12 = V::splat(t, 1.0 / 12.0);
    let hlg_b = V::splat(t, HLG_B);
    let hlg_c = V::splat(t, HLG_C);
    let hlg_inv_a_log2e = V::splat(t, HLG_INV_A_LOG2E);

    // Nonpositive and unordered inputs become +0 ⇒ low = 0; `a <= 0.5` blends
    // `exp_arg` to 0.0, and `a > 0.5` keeps `exp_arg >= -0.4833 > -126.0` with no NaN.
    // Thus a single `exp_arg <= 127.0` check catches all overflow lanes.
    let a = v.floor_zero_int();
    let low = (a * a) * third;

    let mask = a.simd_le(half);
    let exp_arg = V::blend(mask, zero, (a - hlg_c) * hlg_inv_a_log2e);
    if !exp_arg.simd_le(V::splat(t, 127.0)).all_true() {
        return None;
    }
    let exp_val = exp_arg.exp2::<{ math::HLG_EXP_FAST }>();
    let high = (exp_val + hlg_b) * inv_12;

    Some(V::blend(mask, low, high))
}

#[inline(always)]
pub(crate) fn hlg_to_linear_vec_cfg<V, const N: usize, const RAILS: bool>(t: V::Token, v: V) -> V
where
    V: SimdF32Mask<N>,
    V::Token: F32x4Convert,
{
    if !RAILS {
        let zero = V::zero(t);
        let half = V::splat(t, 0.5);
        let third = V::splat(t, 1.0 / 3.0);
        let inv_12 = V::splat(t, 1.0 / 12.0);
        let hlg_b = V::splat(t, HLG_B);
        let hlg_c = V::splat(t, HLG_C);
        let hlg_inv_a_log2e = V::splat(t, HLG_INV_A_LOG2E);
        let low = (v * v) * third;
        let mask = v.simd_le(half);
        let exp_arg = V::blend(mask, zero, (v - hlg_c) * hlg_inv_a_log2e);
        let exp_val = exp_arg.exp2::<{ math::HLG_EXP_FAST }>();
        let high = (exp_val + hlg_b) * inv_12;
        return V::blend(mask, low, high);
    }
    match try_hlg_to_linear(t, v) {
        Some(out) => out,
        None => V::from_array(t, hlg_to_linear_fallback(t, v.to_array())),
    }
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
#[inline(always)]
pub(crate) fn hlg_to_linear_vec<V, const N: usize>(t: V::Token, v: V) -> V
where
    V: SimdF32Mask<N>,
    V::Token: F32x4Convert,
{
    hlg_to_linear_vec_cfg::<V, N, true>(t, v)
}

fn hlg_decode_tail<V, const N: usize, const RAILS: bool>(t: V::Token, chunk: [f32; N]) -> [f32; N]
where
    V: SimdF32Mask<N>,
    V::Token: F32x4Convert,
{
    hlg_to_linear_vec_cfg::<V, N, RAILS>(t, V::from_array(t, chunk)).to_array()
}

#[inline(always)]
pub(crate) fn hlg_to_linear_slice_cfg<V, const N: usize, const RAILS: bool>(
    t: V::Token,
    values: &mut [f32],
) where
    V: SimdF32Mask<N>,
    V::Token: F32x4Convert,
{
    if !RAILS {
        crate::kernels::map_slice_inline!(
            values,
            N,
            t,
            |chunk| hlg_to_linear_vec_cfg::<V, N, false>(t, V::from_array(t, chunk)).to_array(),
            hlg_decode_tail::<V, N, false>
        );
        return;
    }
    crate::kernels::map_slice_try_inline!(
        values,
        N,
        t,
        |chunk| try_hlg_to_linear::<V, N>(t, V::from_array(t, chunk)).map(V::to_array),
        hlg_decode_tail::<V, N, true>
    );
}

#[inline(always)]
pub(crate) fn hlg_to_linear_slice<V, const N: usize>(t: V::Token, values: &mut [f32])
where
    V: SimdF32Mask<N>,
    V::Token: F32x4Convert,
{
    hlg_to_linear_slice_cfg::<V, N, true>(t, values);
}

/// Branchless, fallback-free HLG OETF (`linear_to_hlg`).
///
/// When `RAILS == true`, `floor_zero` maps all `<= 0` and `NaN` to `+0.0`,
/// and `mask = a.simd_le(1/12)` blends `arg` to `1.0`, guaranteeing
/// `arg >= 0.715331` for every non-overflowing lane; the only non-normal
/// possible `arg` is `+inf` (when `12*a` overflows `f32::MAX`), handled
/// inline by a single `simd_eq(+inf)` blend with zero branches or fallbacks.
#[inline(always)]
pub(crate) fn linear_to_hlg_vec_cfg<V: SimdF32Mask<N>, const N: usize, const RAILS: bool>(
    t: V::Token,
    v: V,
) -> V {
    let threshold = V::splat(t, 1.0 / 12.0);
    let three = V::splat(t, 3.0);
    let twelve = V::splat(t, 12.0);
    let hlg_a_ln2 = V::splat(t, HLG_A_INV_LOG2E);
    let hlg_b = V::splat(t, HLG_B);
    let hlg_c = V::splat(t, HLG_C);

    let a = if RAILS { v.floor_zero_int() } else { v };
    let low = (three * a).fast_sqrt();
    let mask = a.simd_le(threshold);
    let arg = V::blend(mask, V::splat(t, 1.0), twelve * a - hlg_b);
    let log2_val = arg.log2::<{ math::HLG_LOG_FAST }>();
    let high = hlg_a_ln2.mla(log2_val, hlg_c).max_fast(V::splat(t, 0.5));
    let high = if RAILS {
        let inf = V::splat(t, f32::INFINITY);
        V::blend(arg.simd_eq(inf), inf, high)
    } else {
        high
    };
    V::blend(mask, low, high)
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
#[inline(always)]
pub(crate) fn linear_to_hlg_vec<V: SimdF32Mask<N>, const N: usize>(t: V::Token, v: V) -> V {
    linear_to_hlg_vec_cfg::<V, N, true>(t, v)
}

fn hlg_encode_tail<V: SimdF32Mask<N>, const N: usize, const RAILS: bool>(
    t: V::Token,
    chunk: [f32; N],
) -> [f32; N] {
    linear_to_hlg_vec_cfg::<V, N, RAILS>(t, V::from_array(t, chunk)).to_array()
}

#[inline(always)]
pub(crate) fn linear_to_hlg_slice_cfg<V: SimdF32Mask<N>, const N: usize, const RAILS: bool>(
    t: V::Token,
    values: &mut [f32],
) {
    crate::kernels::map_slice_inline!(
        values,
        N,
        t,
        |chunk| linear_to_hlg_vec_cfg::<V, N, RAILS>(t, V::from_array(t, chunk)).to_array(),
        hlg_encode_tail::<V, N, RAILS>
    );
}

#[inline(always)]
pub(crate) fn linear_to_hlg_slice<V: SimdF32Mask<N>, const N: usize>(
    t: V::Token,
    values: &mut [f32],
) {
    linear_to_hlg_slice_cfg::<V, N, true>(t, values);
}
