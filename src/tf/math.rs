//! Transfer profiles, const-generic rail ablation, and exceptional-lane fallbacks.
use super::polynomial::SimdF32Mask;
use archmage::ScalarToken;
use magemath::powf::{Powf, PowfDomain, PowfOptions};
#[cfg(feature = "transfer")]
use magetypes::simd::backends::F32x4Convert;

pub(crate) const MATH_PORTABILITY: magemath::Portability = if super::polynomial::USE_FUSED_MATH {
    magemath::Portability::BitExact
} else {
    magemath::Portability::BackendDependent
};

const GAMMA_OPTIONS: PowfOptions = PowfOptions::new()
    .domain(PowfDomain::Unit)
    .exponent_range(0.0, 4.0)
    .clamp_finite()
    .portability(MATH_PORTABILITY)
    .caller();
const GAMMA: u128 = GAMMA_OPTIONS.bits();

/// Unchecked custom-gamma profile for verified finite inputs in `[1e-9, 1.0]`
/// and exponents in `(0.0, 4.0]`. Statically proves `|n * log2(x)| <= 120 <= 125`,
/// eliding all input clamps, NaN masks, subnormal checks, and `exp2` output saturation.
const GAMMA_UNCHECKED: u128 = PowfOptions::new()
    .domain(PowfDomain::PositiveUnit)
    .base_range(1.0e-9, 1.0)
    .exponent_range(0.0, 4.0)
    .reject_subnormals()
    .portability(MATH_PORTABILITY)
    .assume_in_bounds()
    .caller()
    .bits();

const FULL_POW: u128 = PowfOptions::new()
    .full_domain()
    .highp()
    .bit_exact()
    .caller()
    .bits();

#[cfg(feature = "transfer")]
pub(crate) const BT709_DECODE_POWER: u128 = PowfOptions::new()
    .positive_gamma()
    .const_exponent(1.0 / 0.45)
    .portability(MATH_PORTABILITY)
    .caller()
    .bits();
#[cfg(feature = "transfer")]
pub(crate) const BT709_ENCODE_POWER: u128 = PowfOptions::new()
    .positive_gamma()
    .const_exponent(0.45)
    .portability(MATH_PORTABILITY)
    .caller()
    .bits();
#[cfg(feature = "transfer")]
pub(crate) const BT709_DECODE_FAST: u128 = PowfOptions::new()
    .positive_gamma()
    .reject_subnormals()
    .const_exponent(1.0 / 0.45)
    .portability(MATH_PORTABILITY)
    .assume_in_bounds()
    .caller()
    .bits();
#[cfg(feature = "transfer")]
pub(crate) const BT709_ENCODE_FAST: u128 = PowfOptions::new()
    .positive_gamma()
    .reject_subnormals()
    .const_exponent(0.45)
    .portability(MATH_PORTABILITY)
    .assume_in_bounds()
    .caller()
    .bits();

#[cfg(feature = "transfer")]
pub(crate) const EXP: u128 = magemath::expf::ExpfOptions::new()
    .full_domain()
    .portability(MATH_PORTABILITY)
    .caller()
    .bits();
#[cfg(feature = "transfer")]
pub(crate) const HLG_EXP_FAST: u128 = magemath::expf::ExpfOptions::new()
    .unclamped_exp2_range()
    .portability(MATH_PORTABILITY)
    .assume_in_bounds()
    .caller()
    .bits();
#[cfg(feature = "transfer")]
pub(crate) const LOG: u128 = magemath::logf::LogfOptions::new()
    .full_domain()
    .portability(MATH_PORTABILITY)
    .caller()
    .bits();
#[cfg(feature = "transfer")]
pub(crate) const HLG_LOG_FAST: u128 = magemath::logf::LogfOptions::new()
    .reject_subnormals()
    .portability(MATH_PORTABILITY)
    .assume_in_bounds()
    .caller()
    .bits();

#[cfg(all(test, feature = "transfer"))]
pub(crate) fn exp2(x: f32) -> f32 {
    exp2_with_token(ScalarToken, x)
}

#[cfg(feature = "transfer")]
#[inline(always)]
pub(crate) fn exp2_with_token<T: F32x4Convert>(token: T, x: f32) -> f32 {
    // Expf's Midp graph flushes subnormal outputs. HLG's vector argument
    // stays above this range, but callers of this scalar helper may enter it.
    if x < -126.0 {
        return num_traits::Float::exp2(x);
    }
    magemath::expf::Expf::<EXP>::exp2_with_token(token, x).expect("full exp2 domain")
}

#[cfg(all(test, feature = "transfer"))]
pub(crate) fn log2(x: f32) -> f32 {
    log2_with_token(ScalarToken, x)
}

#[cfg(feature = "transfer")]
#[inline(always)]
pub(crate) fn log2_with_token<T: F32x4Convert>(token: T, x: f32) -> f32 {
    magemath::logf::Logf::<LOG>::log2_with_token(token, x).expect("full log2 domain")
}

#[inline(always)]
pub(crate) fn full_pow(base: f32, n: f32) -> f32 {
    Powf::<FULL_POW>::scalar_with_token(ScalarToken, base, n).expect("full power domain")
}

#[cfg(feature = "transfer")]
#[inline(always)]
pub(crate) fn fixed_pow<const CFG: u128, T: F32x4Convert>(token: T, x: f32, exponent: f32) -> f32 {
    Powf::<CFG>::scalar_const_with_token(token, x).unwrap_or_else(|_| {
        Powf::<FULL_POW>::scalar_with_token(ScalarToken, x, exponent).expect("full power domain")
    })
}

#[inline(always)]
pub(crate) fn gamma(x: f32, n: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if x.is_nan() {
        return x;
    }
    if (0.0..=4.0).contains(&n) {
        #[cfg(all(
            target_arch = "wasm32",
            target_feature = "relaxed-simd",
            not(feature = "precise-portable")
        ))]
        {
            use archmage::SimdToken;
            if let Some(w) = archmage::Wasm128Token::summon() {
                return Powf::<GAMMA>::scalar_with_token(w, x, n).expect("infallible gamma");
            }
        }
        Powf::<GAMMA>::scalar_with_token(ScalarToken, x, n).expect("infallible gamma")
    } else {
        full_pow(x, n)
    }
}

#[cold]
#[inline(never)]
pub(crate) fn gamma_outside_fit<const N: usize>(values: [f32; N], exponent: f32) -> [f32; N] {
    values.map(|x| gamma(x, exponent))
}

#[cold]
#[inline(never)]
pub(crate) fn gamma_outside_fit_slice(values: &mut [f32], exponent: f32) {
    for x in values {
        *x = gamma(*x, exponent);
    }
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn preserve_nans_patch<const N: usize>(src: &[f32; N], out: &mut [f32; N]) {
    for (&s, o) in src.iter().zip(out.iter_mut()) {
        if s.is_nan() {
            *o = s;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn store_gamma_avx2<V: SimdF32Mask<N>, const N: usize>(v: V, result: V, slot: &mut [f32; N]) {
    // A full store avoids AVX2's masked-store lowering on the finite hot path.
    if v.simd_ne(v).any_true() {
        let mut out = result.to_array();
        preserve_nans_patch(slot, &mut out);
        *slot = out;
    } else {
        result.store(slot);
    }
}

#[inline(always)]
pub(crate) fn gamma_zero<V: SimdF32Mask<N>, const N: usize>(t: V::Token, v: V) -> V {
    let result = v.simd_gt(V::zero(t)) & V::splat(t, 1.0);
    V::blend(v.simd_ne(v), v, result)
}

#[inline(always)]
pub(crate) fn gamma_in_range<V: SimdF32Mask<N>, const N: usize>(_t: V::Token, v: V, n: f32) -> V {
    let result = v.powf::<GAMMA>(n);
    V::blend(v.simd_ne(v), v, result)
}

#[inline(always)]
pub(crate) fn gamma_vec_cfg<V: SimdF32Mask<N>, const N: usize, const RAILS: bool>(
    t: V::Token,
    v: V,
    n: f32,
) -> V {
    if !RAILS {
        return v.powf::<GAMMA_UNCHECKED>(n);
    }
    if !(0.0..=4.0).contains(&n) {
        return V::from_array(t, gamma_outside_fit(v.to_array(), n));
    }
    if n == 0.0 {
        return gamma_zero(t, v);
    }
    gamma_in_range(t, v, n)
}

#[inline(always)]
pub(crate) fn gamma_vec<V: SimdF32Mask<N>, const N: usize>(t: V::Token, v: V, n: f32) -> V {
    gamma_vec_cfg::<V, N, true>(t, v, n)
}

fn gamma_tail_unchecked<V: SimdF32Mask<N>, const N: usize>(
    (t, n): (V::Token, f32),
    chunk: [f32; N],
) -> [f32; N] {
    V::from_array(t, chunk)
        .powf::<GAMMA_UNCHECKED>(n)
        .to_array()
}

fn gamma_tail_zero<V: SimdF32Mask<N>, const N: usize>(t: V::Token, chunk: [f32; N]) -> [f32; N] {
    gamma_zero::<V, N>(t, V::from_array(t, chunk)).to_array()
}

fn gamma_tail_in_range<V: SimdF32Mask<N>, const N: usize>(
    (t, n): (V::Token, f32),
    chunk: [f32; N],
) -> [f32; N] {
    gamma_in_range::<V, N>(t, V::from_array(t, chunk), n).to_array()
}

#[inline(always)]
pub(crate) fn gamma_slice_cfg<V: SimdF32Mask<N>, const N: usize, const RAILS: bool>(
    t: V::Token,
    values: &mut [f32],
    n: f32,
) {
    if !RAILS {
        crate::kernels::map_slice_inline!(
            values,
            N,
            (t, n),
            |chunk| V::from_array(t, chunk)
                .powf::<GAMMA_UNCHECKED>(n)
                .to_array(),
            gamma_tail_unchecked::<V, N>
        );
        return;
    }
    if !(0.0..=4.0).contains(&n) {
        gamma_outside_fit_slice(values, n);
        return;
    }
    if n == 0.0 {
        #[cfg(target_arch = "x86_64")]
        if N == 8 {
            let (chunks, remainder) = values.as_chunks_mut::<N>();
            let zero = V::zero(t);
            let one = V::splat(t, 1.0);
            for slot in chunks {
                let v = V::load(t, slot);
                let result = v.simd_gt(zero) & one;
                store_gamma_avx2(v, result, slot);
            }
            if !remainder.is_empty() {
                crate::kernels::finish_tail_cold(remainder, t, gamma_tail_zero::<V, N>);
            }
            return;
        }
        crate::kernels::map_slice_inline!(
            values,
            N,
            t,
            |chunk| gamma_zero::<V, N>(t, V::from_array(t, chunk)).to_array(),
            gamma_tail_zero::<V, N>
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if N == 8 {
        let (chunks, remainder) = values.as_chunks_mut::<N>();
        for slot in chunks {
            let v = V::load(t, slot);
            let result = v.powf::<GAMMA>(n);
            store_gamma_avx2(v, result, slot);
        }
        if !remainder.is_empty() {
            crate::kernels::finish_tail_cold(remainder, (t, n), gamma_tail_in_range::<V, N>);
        }
        return;
    }
    crate::kernels::map_slice_inline!(
        values,
        N,
        (t, n),
        |chunk| gamma_in_range::<V, N>(t, V::from_array(t, chunk), n).to_array(),
        gamma_tail_in_range::<V, N>
    );
}

#[inline(always)]
pub(crate) fn gamma_slice<V: SimdF32Mask<N>, const N: usize>(
    t: V::Token,
    values: &mut [f32],
    n: f32,
) {
    gamma_slice_cfg::<V, N, true>(t, values, n);
}
