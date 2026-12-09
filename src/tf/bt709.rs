//! BT.709 transfer function (scalar + width-generic SIMD with const-generic rail ablation).

use super::math;
use super::polynomial::{SimdF32Mask, mla_scalar};
use magetypes::simd::backends::F32x4Convert;

pub(crate) const BT709_ALPHA: f32 = 0.09929682680944;
pub(crate) const BT709_BETA: f32 = 0.018053968510807;
const BT709_DECODE_MIN: f32 = (4.5 * BT709_BETA) * (1.0 / 4.5);

/// BT.709 EOTF: encoded → linear. Uses the configured Magemath power profile.
#[inline]
pub fn bt709_to_linear(v: f32) -> f32 {
    archmage::attuned!(bt709_to_linear_scalar(v), [_v3, _neon, _wasm128, _scalar])
}

#[archmage::attune(make(_v3_t, _neon_t, _wasm128_t, _scalar_t))]
fn bt709_to_linear_scalar(token: Token, v: f32) -> f32 {
    bt709_to_linear_with_token(token, v)
}

#[inline(always)]
pub(crate) fn bt709_to_linear_with_token<T: F32x4Convert>(token: T, v: f32) -> f32 {
    if v.is_nan() {
        v
    } else if v < 4.5 * BT709_BETA {
        v * (1.0 / 4.5)
    } else {
        math::fixed_pow::<{ math::BT709_DECODE_POWER }, _>(
            token,
            (v + BT709_ALPHA) / (1.0 + BT709_ALPHA),
            1.0 / 0.45,
        )
        .max(BT709_DECODE_MIN)
    }
}

/// BT.709 inverse EOTF: linear → encoded. Uses the configured Magemath power profile.
#[inline]
pub fn linear_to_bt709(v: f32) -> f32 {
    archmage::attuned!(linear_to_bt709_scalar(v), [_v3, _neon, _wasm128, _scalar])
}

#[archmage::attune(make(_v3_t, _neon_t, _wasm128_t, _scalar_t))]
fn linear_to_bt709_scalar(token: Token, v: f32) -> f32 {
    linear_to_bt709_with_token(token, v)
}

#[inline(always)]
pub(crate) fn linear_to_bt709_with_token<T: F32x4Convert>(token: T, v: f32) -> f32 {
    if v.is_nan() {
        v
    } else if v < BT709_BETA {
        4.5 * v
    } else {
        mla_scalar(
            token,
            1.0 + BT709_ALPHA,
            math::fixed_pow::<{ math::BT709_ENCODE_POWER }, _>(token, v, 0.45),
            -BT709_ALPHA,
        )
    }
}

// =============================================================================
// Width-generic SIMD (x4 / x8 / x16, const-generic RAILS)
// =============================================================================

#[cold]
#[inline(never)]
fn bt709_to_linear_fallback<T: F32x4Convert, const N: usize>(t: T, v: [f32; N]) -> [f32; N] {
    v.map(|x| bt709_to_linear_with_token(t, x))
}

#[cold]
#[inline(never)]
fn linear_to_bt709_fallback<T: F32x4Convert, const N: usize>(t: T, v: [f32; N]) -> [f32; N] {
    v.map(|x| linear_to_bt709_with_token(t, x))
}

#[inline(always)]
pub(crate) fn try_bt709_to_linear<V: SimdF32Mask<N>, const N: usize>(
    t: V::Token,
    v: V,
) -> Option<V> {
    let threshold = V::splat(t, 4.5 * BT709_BETA);
    let inv_4_5 = V::splat(t, 1.0 / 4.5);
    let alpha = V::splat(t, BT709_ALPHA);
    let one_plus_alpha = V::splat(t, 1.0 + BT709_ALPHA);

    let linear = v * inv_4_5;
    let normalized = (v + alpha) / one_plus_alpha;
    let mask = v.simd_lt(threshold);
    // Lanes < threshold (including <= 0, subnormals, and -inf) are blended to 1.0;
    // remaining finite non-NaN lanes have `input >= 0.164232 > 2^-16`. Thus a single
    // ordered `<= 65_536.0` check suffices to reject both `> 65_536.0` and `NaN`
    // while eliding subnormal flushing and lower-bound checks.
    let input = V::blend(mask, V::splat(t, 1.0), normalized);
    if !input.simd_le(V::splat(t, 65_536.0)).all_true() {
        return None;
    }
    let power = input
        .powf_const::<{ math::BT709_DECODE_FAST }>()
        .max_fast(V::splat(t, BT709_DECODE_MIN));
    Some(V::blend(mask, linear, power))
}

#[inline(always)]
pub(crate) fn bt709_to_linear_vec_cfg<V, const N: usize, const RAILS: bool>(t: V::Token, v: V) -> V
where
    V: SimdF32Mask<N>,
    V::Token: F32x4Convert,
{
    if !RAILS {
        let threshold = V::splat(t, 4.5 * BT709_BETA);
        let inv_4_5 = V::splat(t, 1.0 / 4.5);
        let alpha = V::splat(t, BT709_ALPHA);
        let one_plus_alpha = V::splat(t, 1.0 + BT709_ALPHA);
        let linear = v * inv_4_5;
        let normalized = (v + alpha) / one_plus_alpha;
        let mask = v.simd_lt(threshold);
        let input = V::blend(mask, V::splat(t, 1.0), normalized);
        let power = input
            .powf_const::<{ math::BT709_DECODE_FAST }>()
            .max_fast(V::splat(t, BT709_DECODE_MIN));
        return V::blend(mask, linear, power);
    }
    match try_bt709_to_linear(t, v) {
        Some(out) => out,
        None => V::from_array(t, bt709_to_linear_fallback(t, v.to_array())),
    }
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
#[inline(always)]
pub(crate) fn bt709_to_linear_vec<V, const N: usize>(t: V::Token, v: V) -> V
where
    V: SimdF32Mask<N>,
    V::Token: F32x4Convert,
{
    bt709_to_linear_vec_cfg::<V, N, true>(t, v)
}

fn bt709_decode_tail<V, const N: usize, const RAILS: bool>(t: V::Token, chunk: [f32; N]) -> [f32; N]
where
    V: SimdF32Mask<N>,
    V::Token: F32x4Convert,
{
    bt709_to_linear_vec_cfg::<V, N, RAILS>(t, V::from_array(t, chunk)).to_array()
}

#[inline(always)]
pub(crate) fn bt709_to_linear_slice_cfg<V, const N: usize, const RAILS: bool>(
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
            |chunk| bt709_to_linear_vec_cfg::<V, N, false>(t, V::from_array(t, chunk)).to_array(),
            bt709_decode_tail::<V, N, false>
        );
        return;
    }
    crate::kernels::map_slice_try_inline!(
        values,
        N,
        t,
        |chunk| try_bt709_to_linear::<V, N>(t, V::from_array(t, chunk)).map(V::to_array),
        bt709_decode_tail::<V, N, true>
    );
}

#[inline(always)]
pub(crate) fn bt709_to_linear_slice<V, const N: usize>(t: V::Token, values: &mut [f32])
where
    V: SimdF32Mask<N>,
    V::Token: F32x4Convert,
{
    bt709_to_linear_slice_cfg::<V, N, true>(t, values);
}

#[inline(always)]
pub(crate) fn try_linear_to_bt709<V: SimdF32Mask<N>, const N: usize>(
    t: V::Token,
    v: V,
) -> Option<V> {
    let threshold = V::splat(t, BT709_BETA);
    let scale_4_5 = V::splat(t, 4.5);
    let one_plus_alpha = V::splat(t, 1.0 + BT709_ALPHA);
    let alpha = V::splat(t, BT709_ALPHA);

    let linear = v * scale_4_5;
    let mask = v.simd_lt(threshold);
    // Lanes < BT709_BETA (0.018054) are blended to 1.0; remaining finite non-NaN
    // lanes are >= 0.018054 > 2^-16. Ordered `<= 65_536.0` rejects both `> 65_536.0`
    // and `NaN` in one check.
    let input = V::blend(mask, V::splat(t, 1.0), v);
    if !input.simd_le(V::splat(t, 65_536.0)).all_true() {
        return None;
    }
    let power = input.powf_const::<{ math::BT709_ENCODE_FAST }>();
    let power = one_plus_alpha.mla(power, -alpha);
    Some(V::blend(mask, linear, power))
}

#[inline(always)]
pub(crate) fn linear_to_bt709_vec_cfg<V, const N: usize, const RAILS: bool>(t: V::Token, v: V) -> V
where
    V: SimdF32Mask<N>,
    V::Token: F32x4Convert,
{
    if !RAILS {
        let threshold = V::splat(t, BT709_BETA);
        let scale_4_5 = V::splat(t, 4.5);
        let one_plus_alpha = V::splat(t, 1.0 + BT709_ALPHA);
        let alpha = V::splat(t, BT709_ALPHA);
        let linear = v * scale_4_5;
        let mask = v.simd_lt(threshold);
        let input = V::blend(mask, V::splat(t, 1.0), v);
        let power = input.powf_const::<{ math::BT709_ENCODE_FAST }>();
        let power = one_plus_alpha.mla(power, -alpha);
        return V::blend(mask, linear, power);
    }
    match try_linear_to_bt709(t, v) {
        Some(out) => out,
        None => V::from_array(t, linear_to_bt709_fallback(t, v.to_array())),
    }
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
#[inline(always)]
pub(crate) fn linear_to_bt709_vec<V, const N: usize>(t: V::Token, v: V) -> V
where
    V: SimdF32Mask<N>,
    V::Token: F32x4Convert,
{
    linear_to_bt709_vec_cfg::<V, N, true>(t, v)
}

fn bt709_encode_tail<V, const N: usize, const RAILS: bool>(t: V::Token, chunk: [f32; N]) -> [f32; N]
where
    V: SimdF32Mask<N>,
    V::Token: F32x4Convert,
{
    linear_to_bt709_vec_cfg::<V, N, RAILS>(t, V::from_array(t, chunk)).to_array()
}

#[inline(always)]
pub(crate) fn linear_to_bt709_slice_cfg<V, const N: usize, const RAILS: bool>(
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
            |chunk| linear_to_bt709_vec_cfg::<V, N, false>(t, V::from_array(t, chunk)).to_array(),
            bt709_encode_tail::<V, N, false>
        );
        return;
    }
    crate::kernels::map_slice_try_inline!(
        values,
        N,
        t,
        |chunk| try_linear_to_bt709::<V, N>(t, V::from_array(t, chunk)).map(V::to_array),
        bt709_encode_tail::<V, N, true>
    );
}

#[inline(always)]
pub(crate) fn linear_to_bt709_slice<V, const N: usize>(t: V::Token, values: &mut [f32])
where
    V: SimdF32Mask<N>,
    V::Token: F32x4Convert,
{
    linear_to_bt709_slice_cfg::<V, N, true>(t, values);
}
