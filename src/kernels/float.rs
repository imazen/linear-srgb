//! Width-generic sRGB and custom-gamma kernels parameterized by `const` rail flags.
//! Public adapters own no math.

use crate::rational_poly::{
    EXT_L2S_MAX, EXT_L2S_P, EXT_L2S_Q, EXT_S2L_MAX, EXT_S2L_P, EXT_S2L_Q, L2S_P, L2S_Q,
    LINEAR_SCALE, LINEAR_THRESHOLD, S2L_P, S2L_Q, SRGB_THRESHOLD as SRGB_LINEAR_THRESHOLD,
    TWELVE_92,
};
use crate::tf::polynomial::{SimdF32, SimdF32Mask, eval_poly};
use magetypes::scalar::F32ScalarBackend;

/// Compile-time rail flags for const-generic sRGB vector evaluation.
///
/// Specializing at compile time ablates redundant input/output clamps when a
/// caller's domain is already narrower (e.g. `u16 * (1/65535)` in `[0, 1]`),
/// and enables direct codegen/latency ablation benchmarks without duplicating
/// polynomial bodies.
pub(crate) mod cfg {
    /// Clamp negative and unordered (`NaN`) inputs to `+0.0`.
    pub(crate) const CLAMP_LO: u32 = 1 << 0;
    /// Clamp inputs `> 1.0` to `1.0` before polynomial evaluation.
    pub(crate) const CLAMP_HI: u32 = 1 << 1;
    /// Force exact `1.0` for inputs `>= 1.0` (`P(1)/Q(1)` lands 6–7 ULPs below `1.0`).
    pub(crate) const SNAP_ONE: u32 = 1 << 2;
    /// Legacy post-division `.min(1.0)` clamp (proven redundant over all `2^32`
    /// `f32` inputs for the current C0 coefficients; retained for ablation tests).
    #[allow(dead_code)]
    pub(crate) const POST_DIV_MIN_ONE: u32 = 1 << 3;

    /// Full public clamped `f32` contract (`[0, 1]` clip, `NaN -> 0`, exact `1.0`).
    pub(crate) const SRGB_CLAMPED: u32 = CLAMP_LO | CLAMP_HI | SNAP_ONE;
    /// Normalized non-negative `[0, 1]` integer decode (`u16 / 65535`): elides
    /// lower/upper pre-clamps while preserving exact `1.0` at `65535`.
    pub(crate) const SRGB_UNIT_NONNEG: u32 = SNAP_ONE;
    /// Pure in-domain `[0, 1)` evaluation with all boundary clamps ablated.
    #[allow(dead_code)]
    pub(crate) const SRGB_IN_OPEN_UNIT: u32 = 0;
    /// Legacy 0.6.13-pre configuration including the redundant post-div `.min(1.0)`.
    #[allow(dead_code)]
    pub(crate) const SRGB_LEGACY_POST_MIN: u32 = SRGB_CLAMPED | POST_DIV_MIN_ONE;
}

#[cold]
#[inline(never)]
fn extended_fallback<T: F32ScalarBackend, const N: usize, const DECODE: bool>(
    token: T,
    source: [f32; N],
    result: [f32; N],
) -> [f32; N] {
    #[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(v3) = token.try_v3() {
        return extended_fallback_v3::<N, DECODE>(v3, source, result);
    }
    extended_fallback_lanes::<T, N, DECODE>(token, source, result)
}

#[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::arcane]
fn extended_fallback_v3<const N: usize, const DECODE: bool>(
    token: archmage::X64V3Token,
    source: [f32; N],
    result: [f32; N],
) -> [f32; N] {
    // Magemath's std scalar Highp graph uses f64::mul_add. Keep it in
    // this FMA context so LLVM can emit instructions instead of calls.
    extended_fallback_lanes::<_, N, DECODE>(token, source, result)
}

#[inline(always)]
fn extended_fallback_lanes<T: F32ScalarBackend, const N: usize, const DECODE: bool>(
    token: T,
    source: [f32; N],
    mut result: [f32; N],
) -> [f32; N] {
    let fit = if DECODE { EXT_S2L_MAX } else { EXT_L2S_MAX };
    for (s, o) in source.into_iter().zip(&mut result) {
        if s.abs() > fit {
            *o = if DECODE {
                crate::scalar::srgb_to_linear_extended_power(s)
            } else {
                crate::scalar::linear_to_srgb_extended_power(token, s)
            };
        }
    }
    result
}

// ============================================================================
// Clamped sRGB ↔ Linear
// ============================================================================

#[inline(always)]
pub(crate) fn srgb_to_linear_vector_cfg<V: SimdF32<N>, const N: usize, const CFG: u32>(
    token: V::Token,
    v: V,
) -> V {
    let one = V::splat(token, 1.0);
    let x = if (CFG & cfg::CLAMP_LO) != 0 {
        let lo = v.floor_zero();
        if (CFG & cfg::CLAMP_HI) != 0 {
            lo.min_fast(one)
        } else {
            lo
        }
    } else if (CFG & cfg::CLAMP_HI) != 0 {
        v.min_fast(one)
    } else {
        v
    };
    let linear_result = x * V::splat(token, LINEAR_SCALE);
    let yp = eval_poly(token, x, S2L_P);
    let yq = eval_poly(token, x, S2L_Q);
    let div = yp / yq;
    let power_result = if (CFG & cfg::POST_DIV_MIN_ONE) != 0 {
        div.min_val(one)
    } else {
        div
    };
    let mask = x.simd_le(V::splat(token, SRGB_LINEAR_THRESHOLD));
    let result = V::blend(mask, linear_result, power_result);
    if (CFG & cfg::SNAP_ONE) != 0 {
        V::blend(v.simd_ge(one), one, result)
    } else {
        result
    }
}

#[inline(always)]
pub(crate) fn srgb_to_linear_vector<V: SimdF32<N>, const N: usize>(token: V::Token, v: V) -> V {
    srgb_to_linear_vector_cfg::<V, N, { cfg::SRGB_CLAMPED }>(token, v)
}

#[inline(always)]
pub(crate) fn srgb_to_linear_cfg<V: SimdF32<N>, const N: usize, const CFG: u32>(
    token: V::Token,
    srgb: [f32; N],
) -> [f32; N] {
    srgb_to_linear_vector_cfg::<V, N, CFG>(token, V::from_array(token, srgb)).to_array()
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn srgb_to_linear<V: SimdF32<N>, const N: usize>(
    token: V::Token,
    srgb: [f32; N],
) -> [f32; N] {
    srgb_to_linear_cfg::<V, N, { cfg::SRGB_CLAMPED }>(token, srgb)
}

fn srgb_to_linear_tail<V: SimdF32<N>, const N: usize, const CFG: u32>(
    token: V::Token,
    chunk: [f32; N],
) -> [f32; N] {
    srgb_to_linear_cfg::<V, N, CFG>(token, chunk)
}

#[inline(always)]
pub(crate) fn srgb_to_linear_slice_cfg<V: SimdF32<N>, const N: usize, const CFG: u32>(
    token: V::Token,
    values: &mut [f32],
) {
    crate::kernels::map_slice_inline!(
        values,
        N,
        token,
        |chunk| srgb_to_linear_cfg::<V, N, CFG>(token, chunk),
        srgb_to_linear_tail::<V, N, CFG>
    );
}

#[inline(always)]
pub(crate) fn srgb_to_linear_slice<V: SimdF32<N>, const N: usize>(
    token: V::Token,
    values: &mut [f32],
) {
    srgb_to_linear_slice_cfg::<V, N, { cfg::SRGB_CLAMPED }>(token, values);
}

#[inline(always)]
pub(crate) fn linear_to_srgb_vector_cfg<V: SimdF32<N>, const N: usize, const CFG: u32>(
    token: V::Token,
    v: V,
) -> V {
    let one = V::splat(token, 1.0);
    let clamped = if (CFG & cfg::CLAMP_LO) != 0 {
        let lo = v.floor_zero();
        if (CFG & cfg::CLAMP_HI) != 0 {
            lo.min_fast(one)
        } else {
            lo
        }
    } else if (CFG & cfg::CLAMP_HI) != 0 {
        v.min_fast(one)
    } else {
        v
    };
    let linear_result = clamped * V::splat(token, TWELVE_92);
    let x = clamped.fast_sqrt();
    let yp = eval_poly(token, x, L2S_P);
    let yq = eval_poly(token, x, L2S_Q);
    let div = yp / yq;
    let power_result = if (CFG & cfg::POST_DIV_MIN_ONE) != 0 {
        div.min_val(one)
    } else {
        div
    };
    let mask = clamped.simd_le(V::splat(token, LINEAR_THRESHOLD));
    let result = V::blend(mask, linear_result, power_result);
    if (CFG & cfg::SNAP_ONE) != 0 {
        V::blend(v.simd_ge(one), one, result)
    } else {
        result
    }
}

#[inline(always)]
pub(crate) fn linear_to_srgb_vector<V: SimdF32<N>, const N: usize>(token: V::Token, v: V) -> V {
    linear_to_srgb_vector_cfg::<V, N, { cfg::SRGB_CLAMPED }>(token, v)
}

#[inline(always)]
pub(crate) fn linear_to_srgb_cfg<V: SimdF32<N>, const N: usize, const CFG: u32>(
    token: V::Token,
    linear: [f32; N],
) -> [f32; N] {
    linear_to_srgb_vector_cfg::<V, N, CFG>(token, V::from_array(token, linear)).to_array()
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn linear_to_srgb<V: SimdF32<N>, const N: usize>(
    token: V::Token,
    linear: [f32; N],
) -> [f32; N] {
    linear_to_srgb_cfg::<V, N, { cfg::SRGB_CLAMPED }>(token, linear)
}

fn linear_to_srgb_tail<V: SimdF32<N>, const N: usize, const CFG: u32>(
    token: V::Token,
    chunk: [f32; N],
) -> [f32; N] {
    linear_to_srgb_cfg::<V, N, CFG>(token, chunk)
}

#[inline(always)]
pub(crate) fn linear_to_srgb_slice_cfg<V: SimdF32<N>, const N: usize, const CFG: u32>(
    token: V::Token,
    values: &mut [f32],
) {
    crate::kernels::map_slice_inline!(
        values,
        N,
        token,
        |chunk| linear_to_srgb_cfg::<V, N, CFG>(token, chunk),
        linear_to_srgb_tail::<V, N, CFG>
    );
}

#[inline(always)]
pub(crate) fn linear_to_srgb_slice<V: SimdF32<N>, const N: usize>(
    token: V::Token,
    values: &mut [f32],
) {
    linear_to_srgb_slice_cfg::<V, N, { cfg::SRGB_CLAMPED }>(token, values);
}

// ============================================================================
// Custom gamma
// ============================================================================

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn gamma_to_linear<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    encoded: [f32; N],
    gamma: f32,
) -> [f32; N] {
    crate::tf::math::gamma_vec::<V, N>(token, V::from_array(token, encoded), gamma).to_array()
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn gamma_to_linear_cfg<V: SimdF32Mask<N>, const N: usize, const RAILS: bool>(
    token: V::Token,
    encoded: [f32; N],
    gamma: f32,
) -> [f32; N] {
    crate::tf::math::gamma_vec_cfg::<V, N, RAILS>(token, V::from_array(token, encoded), gamma)
        .to_array()
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn linear_to_gamma<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    linear: [f32; N],
    gamma: f32,
) -> [f32; N] {
    gamma_to_linear::<V, N>(token, linear, 1.0 / gamma)
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn linear_to_gamma_cfg<V: SimdF32Mask<N>, const N: usize, const RAILS: bool>(
    token: V::Token,
    linear: [f32; N],
    gamma: f32,
) -> [f32; N] {
    gamma_to_linear_cfg::<V, N, RAILS>(token, linear, 1.0 / gamma)
}

#[inline(always)]
pub(crate) fn gamma_to_linear_slice<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    values: &mut [f32],
    gamma: f32,
) {
    crate::tf::math::gamma_slice::<V, N>(token, values, gamma);
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn gamma_to_linear_slice_cfg<V: SimdF32Mask<N>, const N: usize, const RAILS: bool>(
    token: V::Token,
    values: &mut [f32],
    gamma: f32,
) {
    crate::tf::math::gamma_slice_cfg::<V, N, RAILS>(token, values, gamma);
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn linear_to_gamma_slice<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    values: &mut [f32],
    gamma: f32,
) {
    gamma_to_linear_slice::<V, N>(token, values, 1.0 / gamma);
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn linear_to_gamma_slice_cfg<V: SimdF32Mask<N>, const N: usize, const RAILS: bool>(
    token: V::Token,
    values: &mut [f32],
    gamma: f32,
) {
    gamma_to_linear_slice_cfg::<V, N, RAILS>(token, values, 1.0 / gamma);
}

// ============================================================================
// Extended-range sRGB ↔ Linear
// ============================================================================

#[inline(always)]
fn srgb_to_linear_extended_poly<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    v: V,
) -> (V, V) {
    let sign = V::splat(token, -0.0);
    let abs_v = v.abs();
    let linear_result = abs_v * V::splat(token, LINEAR_SCALE);
    let yp = eval_poly(token, abs_v, EXT_S2L_P);
    let yq = eval_poly(token, abs_v, EXT_S2L_Q);
    let power_result = yp / yq;
    let thresh_mask = abs_v.simd_lt(V::splat(token, SRGB_LINEAR_THRESHOLD));
    let result = V::blend(thresh_mask, linear_result, power_result);
    (abs_v, result.abs() | (v & sign))
}

#[inline(always)]
pub(crate) fn try_srgb_to_linear_extended_vector<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    v: V,
) -> Option<V> {
    let (abs_v, result) = srgb_to_linear_extended_poly(token, v);
    if abs_v.simd_gt(V::splat(token, EXT_S2L_MAX)).any_true() {
        None
    } else {
        Some(result)
    }
}

#[inline(always)]
pub(crate) fn srgb_to_linear_extended_vector_cfg<
    V: SimdF32Mask<N>,
    const N: usize,
    const FALLBACK: bool,
>(
    token: V::Token,
    v: V,
) -> V {
    let (abs_v, result) = srgb_to_linear_extended_poly(token, v);
    if FALLBACK && abs_v.simd_gt(V::splat(token, EXT_S2L_MAX)).any_true() {
        V::from_array(
            token,
            extended_fallback::<V::Token, N, true>(token, v.to_array(), result.to_array()),
        )
    } else {
        result
    }
}

#[inline(always)]
pub(crate) fn srgb_to_linear_extended_vector<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    v: V,
) -> V {
    srgb_to_linear_extended_vector_cfg::<V, N, true>(token, v)
}

#[inline(always)]
pub(crate) fn srgb_to_linear_extended<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    srgb: [f32; N],
) -> [f32; N] {
    srgb_to_linear_extended_vector(token, V::from_array(token, srgb)).to_array()
}

fn srgb_to_linear_extended_tail<V: SimdF32Mask<N>, const N: usize, const FALLBACK: bool>(
    token: V::Token,
    chunk: [f32; N],
) -> [f32; N] {
    srgb_to_linear_extended_vector_cfg::<V, N, FALLBACK>(token, V::from_array(token, chunk))
        .to_array()
}

#[inline(always)]
pub(crate) fn srgb_to_linear_extended_slice_cfg<
    V: SimdF32Mask<N>,
    const N: usize,
    const FALLBACK: bool,
>(
    token: V::Token,
    values: &mut [f32],
) {
    if !FALLBACK {
        crate::kernels::map_slice_inline!(
            values,
            N,
            token,
            |chunk| srgb_to_linear_extended_vector_cfg::<V, N, false>(
                token,
                V::from_array(token, chunk)
            )
            .to_array(),
            srgb_to_linear_extended_tail::<V, N, false>
        );
        return;
    }
    crate::kernels::map_slice_try_inline!(
        values,
        N,
        token,
        |chunk| try_srgb_to_linear_extended_vector::<V, N>(token, V::from_array(token, chunk))
            .map(V::to_array),
        srgb_to_linear_extended_tail::<V, N, true>
    );
}

#[inline(always)]
pub(crate) fn srgb_to_linear_extended_slice<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    values: &mut [f32],
) {
    srgb_to_linear_extended_slice_cfg::<V, N, true>(token, values);
}

#[inline(always)]
fn linear_to_srgb_extended_poly<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    v: V,
) -> (V, V) {
    let sign = V::splat(token, -0.0);
    let abs_v = v.abs();
    let linear_result = abs_v * V::splat(token, TWELVE_92);
    let x = abs_v.fast_sqrt();
    let yp = eval_poly(token, x, EXT_L2S_P);
    let yq = eval_poly(token, x, EXT_L2S_Q);
    let power_result = yp / yq;
    let thresh_mask = abs_v.simd_lt(V::splat(token, LINEAR_THRESHOLD));
    let result = V::blend(thresh_mask, linear_result, power_result);
    (abs_v, result.abs() | (v & sign))
}

#[inline(always)]
pub(crate) fn try_linear_to_srgb_extended_vector<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    v: V,
) -> Option<V> {
    let (abs_v, result) = linear_to_srgb_extended_poly(token, v);
    if abs_v.simd_gt(V::splat(token, EXT_L2S_MAX)).any_true() {
        None
    } else {
        Some(result)
    }
}

#[inline(always)]
pub(crate) fn linear_to_srgb_extended_vector_cfg<
    V: SimdF32Mask<N>,
    const N: usize,
    const FALLBACK: bool,
>(
    token: V::Token,
    v: V,
) -> V {
    let (abs_v, result) = linear_to_srgb_extended_poly(token, v);
    if FALLBACK && abs_v.simd_gt(V::splat(token, EXT_L2S_MAX)).any_true() {
        V::from_array(
            token,
            extended_fallback::<V::Token, N, false>(token, v.to_array(), result.to_array()),
        )
    } else {
        result
    }
}

#[inline(always)]
pub(crate) fn linear_to_srgb_extended_vector<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    v: V,
) -> V {
    linear_to_srgb_extended_vector_cfg::<V, N, true>(token, v)
}

#[inline(always)]
pub(crate) fn linear_to_srgb_extended<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    linear: [f32; N],
) -> [f32; N] {
    linear_to_srgb_extended_vector(token, V::from_array(token, linear)).to_array()
}

fn linear_to_srgb_extended_tail<V: SimdF32Mask<N>, const N: usize, const FALLBACK: bool>(
    token: V::Token,
    chunk: [f32; N],
) -> [f32; N] {
    linear_to_srgb_extended_vector_cfg::<V, N, FALLBACK>(token, V::from_array(token, chunk))
        .to_array()
}

#[inline(always)]
pub(crate) fn linear_to_srgb_extended_slice_cfg<
    V: SimdF32Mask<N>,
    const N: usize,
    const FALLBACK: bool,
>(
    token: V::Token,
    values: &mut [f32],
) {
    if !FALLBACK {
        crate::kernels::map_slice_inline!(
            values,
            N,
            token,
            |chunk| linear_to_srgb_extended_vector_cfg::<V, N, false>(
                token,
                V::from_array(token, chunk)
            )
            .to_array(),
            linear_to_srgb_extended_tail::<V, N, false>
        );
        return;
    }
    crate::kernels::map_slice_try_inline!(
        values,
        N,
        token,
        |chunk| try_linear_to_srgb_extended_vector::<V, N>(token, V::from_array(token, chunk))
            .map(V::to_array),
        linear_to_srgb_extended_tail::<V, N, true>
    );
}

#[inline(always)]
pub(crate) fn linear_to_srgb_extended_slice<V: SimdF32Mask<N>, const N: usize>(
    token: V::Token,
    values: &mut [f32],
) {
    linear_to_srgb_extended_slice_cfg::<V, N, true>(token, values);
}
