//! Rational polynomial evaluation, transfer-kernel rounding policy, and the
//! crate-private `SimdF32` abstraction shared across x4/x8/x16 kernels.

use core::ops::{Add, BitAnd, BitOr, Div, Mul, Neg, Sub};
use magetypes::{
    scalar::F32ScalarBackend,
    simd::{backends::*, generic::*},
};

/// Evaluate a rational polynomial P(x)/Q(x) using Horner's method.
///
/// Coefficients are stored lowest-degree-first: `p[0] + p[1]*x + p[2]*x^2 + ...`
#[inline(always)]
pub(crate) fn eval_rational_poly<T: F32ScalarBackend, const P: usize, const Q: usize>(
    token: T,
    x: f32,
    p: [f32; P],
    q: [f32; Q],
) -> f32 {
    let mut yp = p[P - 1];
    for i in (0..P - 1).rev() {
        yp = mla_scalar(token, yp, x, p[i]);
    }
    let mut yq = q[Q - 1];
    for i in (0..Q - 1).rev() {
        yq = mla_scalar(token, yq, x, q[i]);
    }
    yp / yq
}

/// Existing arithmetic contract: fused on native, opt-in guaranteed fusion on WASM.
/// Magetypes owns the hardware/engine probe and software fallback behind `_fused`.
pub(crate) const USE_FUSED_MATH: bool = !cfg!(all(
    target_arch = "wasm32",
    not(feature = "precise-portable")
));

#[inline(always)]
pub(crate) fn mla_scalar<T: F32ScalarBackend>(token: T, a: f32, b: f32, c: f32) -> f32 {
    if USE_FUSED_MATH {
        crate::mlaf::fmla_f32_with_token(token, a, b, c)
    } else {
        #[cfg(all(
            target_arch = "wasm32",
            target_feature = "relaxed-simd",
            not(feature = "precise-portable")
        ))]
        if token.as_scalar().is_some() {
            use archmage::SimdToken;
            if let Some(w) = archmage::Wasm128Token::summon() {
                return magetypes::scalar::mul_add_relaxed_f32(w, a, b, c);
            }
        }
        magetypes::scalar::mul_add_relaxed_f32(token, a, b, c)
    }
}

pub(crate) use crate::mlaf::hw_sqrt_f32 as fast_sqrt_f32;

/// Width-generic `f32` SIMD vector operations for shared x4/x8/x16 kernels.
///
/// Every method is `#[inline(always)]` so LLVM monomorphizes and inlines the
/// generic kernels directly into the enclosing `#[target_feature]` function
/// with zero abstraction overhead.
pub(crate) trait SimdF32<const N: usize>:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + Neg<Output = Self>
{
    type Token: Copy + F32ScalarBackend;

    fn zero(t: Self::Token) -> Self;
    fn splat(t: Self::Token, v: f32) -> Self;
    fn from_array(t: Self::Token, a: [f32; N]) -> Self;
    fn load(t: Self::Token, src: &[f32; N]) -> Self;
    fn from_u16(t: Self::Token, src: &[u16; N]) -> Self;
    fn to_array(self) -> [f32; N];
    fn store(self, dst: &mut [f32; N]);

    fn broadcast_rgba_alpha(self) -> Self;
    fn with_rgba_alpha(self, original: Self) -> Self;

    fn abs(self) -> Self;
    fn round_nearest(self) -> Self;
    fn recip_approx(self) -> Self;
    fn min_val(self, rhs: Self) -> Self;
    fn min_fast(self, rhs: Self) -> Self;
    #[cfg(feature = "transfer")]
    fn max_fast(self, rhs: Self) -> Self;
    #[cfg(feature = "transfer")]
    fn clamp_non_nan_bounds(self, lo: Self, hi: Self) -> Self;
    /// Clamp to `[0.0, 1.0]`, mapping `<= 0.0` and all `NaN` (including sNaN)
    /// to `+0.0`.
    ///
    /// On AArch64, `min_fast(one)` runs before (and in parallel with) the
    /// ordered `> 0.0` mask so LLVM 22 cannot fold `v & (v > 0.0)` back into
    /// `fmaxnm` (issue #42).
    fn clamp_zero_one(self, one: Self) -> Self;
    /// Clamp `<= 0.0` and `NaN` to `+0.0`.
    ///
    /// x86 and WASM select the non-NaN right operand directly; NEON uses an
    /// ordered mask so signalling NaNs also map to `+0.0`.
    fn floor_zero(self) -> Self;

    fn simd_lt(self, rhs: Self) -> Self;
    fn simd_le(self, rhs: Self) -> Self;
    fn simd_gt(self, rhs: Self) -> Self;
    fn simd_ge(self, rhs: Self) -> Self;
    #[cfg(feature = "transfer")]
    fn simd_eq(self, rhs: Self) -> Self;
    fn simd_ne(self, rhs: Self) -> Self;
    fn blend(mask: Self, if_true: Self, if_false: Self) -> Self;

    /// Multiply-add with the crate's rounding policy: fused on native and
    /// `precise-portable`, relaxed on default WASM.
    fn mla(self, a: Self, b: Self) -> Self;
    fn mul_add_relaxed(self, a: Self, b: Self) -> Self;
    fn mul_neg_add_relaxed(self, a: Self, b: Self) -> Self;
    /// Hardware square root (consistent across SIMD and scalar tiers).
    fn fast_sqrt(self) -> Self;
}

/// Extension of [`SimdF32`] for mask reductions, integer conversions, and
/// `magemath::SimdMath` operations (requires `F32xNConvert`).
pub(crate) trait SimdF32Mask<const N: usize>: SimdF32<N> + magemath::SimdMath {
    #[cfg(feature = "transfer")]
    fn all_true(self) -> bool;
    fn any_true(self) -> bool;
    /// Clamp `<= 0.0` and all `NaN` (including sNaN) to `+0.0` in the integer
    /// domain on AArch64 (`cmhi` + `and`) so LLVM 22 cannot fold it to `fmaxnm`.
    #[cfg(feature = "transfer")]
    fn floor_zero_int(self) -> Self;
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ))]
    fn to_u16_trunc(self) -> [u16; N];
    fn to_i32_trunc_masked_12(self) -> [i32; N];
}

macro_rules! impl_simd_f32 {
    ($vector:ident, $ivector:ident, $backend:ident, $convert:ident, $lanes:literal) => {
        impl<T: $backend> SimdF32<$lanes> for $vector<T> {
            type Token = T;

            #[inline(always)]
            fn zero(t: T) -> Self {
                Self::zero_t(t)
            }
            #[inline(always)]
            fn splat(t: T, v: f32) -> Self {
                Self::splat_t(t, v)
            }
            #[inline(always)]
            fn from_array(t: T, a: [f32; $lanes]) -> Self {
                Self::from_array_t(t, a)
            }
            #[inline(always)]
            fn load(t: T, src: &[f32; $lanes]) -> Self {
                Self::load_t(t, src)
            }
            #[inline(always)]
            fn from_u16(t: T, src: &[u16; $lanes]) -> Self {
                Self::from_u16_t(t, src)
            }
            #[inline(always)]
            fn to_array(self) -> [f32; $lanes] {
                $vector::to_array(self)
            }
            #[inline(always)]
            fn store(self, dst: &mut [f32; $lanes]) {
                $vector::store(self, dst);
            }
            #[inline(always)]
            fn broadcast_rgba_alpha(self) -> Self {
                $vector::broadcast_rgba_alpha(self)
            }
            #[inline(always)]
            fn with_rgba_alpha(self, original: Self) -> Self {
                $vector::with_rgba_alpha(self, original)
            }
            #[inline(always)]
            fn abs(self) -> Self {
                $vector::abs(self)
            }
            #[inline(always)]
            fn round_nearest(self) -> Self {
                $vector::round(self)
            }
            #[inline(always)]
            fn recip_approx(self) -> Self {
                const APPROX: u32 = magetypes::numerics::RecipOptions::new().approx().bits();
                self.recip_with::<APPROX>()
            }
            #[inline(always)]
            fn min_val(self, rhs: Self) -> Self {
                $vector::min(self, rhs)
            }
            #[inline(always)]
            fn min_fast(self, rhs: Self) -> Self {
                $vector::min_fast(self, rhs)
            }
            #[cfg(feature = "transfer")]
            #[inline(always)]
            fn max_fast(self, rhs: Self) -> Self {
                $vector::max_fast(self, rhs)
            }
            #[cfg(feature = "transfer")]
            #[inline(always)]
            fn clamp_non_nan_bounds(self, lo: Self, hi: Self) -> Self {
                #[cfg(target_arch = "aarch64")]
                {
                    Self::blend(self.simd_gt(lo), self.min_fast(hi), lo)
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    const NON_NAN_RHS: u32 = magetypes::numerics::ExtremaOptions::new()
                        .non_nan_rhs()
                        .bits();
                    self.max_with::<NON_NAN_RHS>(lo).min_fast(hi)
                }
            }
            #[inline(always)]
            fn clamp_zero_one(self, one: Self) -> Self {
                let zero = Self::zero_t(self.token());
                #[cfg(target_arch = "aarch64")]
                {
                    self.min_fast(one) & self.simd_gt(zero)
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    const NON_NAN_RHS: u32 = magetypes::numerics::ExtremaOptions::new()
                        .non_nan_rhs()
                        .bits();
                    self.max_with::<NON_NAN_RHS>(zero).min_fast(one)
                }
            }
            #[inline(always)]
            fn floor_zero(self) -> Self {
                let zero = Self::zero_t(self.token());
                #[cfg(target_arch = "aarch64")]
                {
                    self & self.simd_gt(zero)
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    const NON_NAN_RHS: u32 = magetypes::numerics::ExtremaOptions::new()
                        .non_nan_rhs()
                        .bits();
                    self.max_with::<NON_NAN_RHS>(zero)
                }
            }
            #[inline(always)]
            fn simd_lt(self, rhs: Self) -> Self {
                $vector::simd_lt(self, rhs)
            }
            #[inline(always)]
            fn simd_le(self, rhs: Self) -> Self {
                $vector::simd_le(self, rhs)
            }
            #[inline(always)]
            fn simd_gt(self, rhs: Self) -> Self {
                $vector::simd_gt(self, rhs)
            }
            #[inline(always)]
            fn simd_ge(self, rhs: Self) -> Self {
                $vector::simd_ge(self, rhs)
            }
            #[cfg(feature = "transfer")]
            #[inline(always)]
            fn simd_eq(self, rhs: Self) -> Self {
                $vector::simd_eq(self, rhs)
            }
            #[inline(always)]
            fn simd_ne(self, rhs: Self) -> Self {
                $vector::simd_ne(self, rhs)
            }
            #[inline(always)]
            fn blend(mask: Self, if_true: Self, if_false: Self) -> Self {
                $vector::blend(mask, if_true, if_false)
            }
            #[inline(always)]
            fn mla(self, a: Self, b: Self) -> Self {
                if USE_FUSED_MATH {
                    self.mul_add_fused(a, b)
                } else {
                    #[cfg(all(
                        target_arch = "wasm32",
                        target_feature = "relaxed-simd",
                        not(feature = "precise-portable")
                    ))]
                    if self.token().as_scalar().is_some() {
                        use archmage::SimdToken;
                        if let Some(w) = archmage::Wasm128Token::summon() {
                            let (sa, aa, ba) = (self.to_array(), a.to_array(), b.to_array());
                            let mut out = [0.0f32; $lanes];
                            for i in 0..$lanes {
                                out[i] =
                                    magetypes::scalar::mul_add_relaxed_f32(w, sa[i], aa[i], ba[i]);
                            }
                            return Self::from_array_t(self.token(), out);
                        }
                    }
                    self.mul_add_relaxed(a, b)
                }
            }
            #[inline(always)]
            fn mul_add_relaxed(self, a: Self, b: Self) -> Self {
                $vector::mul_add_relaxed(self, a, b)
            }
            #[inline(always)]
            fn mul_neg_add_relaxed(self, a: Self, b: Self) -> Self {
                $vector::mul_neg_add_relaxed(self, a, b)
            }
            #[inline(always)]
            fn fast_sqrt(self) -> Self {
                let t = self.token();
                if t.as_scalar().is_some() {
                    Self::from_array_t(t, self.to_array().map(crate::mlaf::hw_sqrt_f32))
                } else {
                    self.sqrt()
                }
            }
        }

        impl<T: $convert> SimdF32Mask<$lanes> for $vector<T> {
            #[cfg(feature = "transfer")]
            #[inline(always)]
            fn all_true(self) -> bool {
                self.bitcast_to_i32().all_true()
            }
            #[inline(always)]
            fn any_true(self) -> bool {
                self.bitcast_to_i32().any_true()
            }
            #[cfg(feature = "transfer")]
            #[inline(always)]
            fn floor_zero_int(self) -> Self {
                #[cfg(target_arch = "aarch64")]
                {
                    let t = self.token();
                    let bits = self.bitcast_to_i32();
                    let flip = $ivector::splat_t(t, i32::MIN);
                    let limit = $ivector::splat_t(t, (0x7f80_0000_u32 as i32) ^ i32::MIN);
                    let keep = (bits ^ flip).simd_le(limit);
                    (bits & keep).bitcast_to_f32()
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    const NON_NAN_RHS: u32 = magetypes::numerics::ExtremaOptions::new()
                        .non_nan_rhs()
                        .bits();
                    self.max_with::<NON_NAN_RHS>(Self::zero_t(self.token()))
                }
            }
            #[cfg(any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                target_arch = "aarch64",
                target_arch = "wasm32"
            ))]
            #[inline(always)]
            fn to_u16_trunc(self) -> [u16; $lanes] {
                const TRUNC: u32 = magetypes::numerics::IntConvert::new()
                    .trunc()
                    .in_range()
                    .bits();
                self.to_u16_with::<TRUNC>()
            }
            #[inline(always)]
            fn to_i32_trunc_masked_12(self) -> [i32; $lanes] {
                const TRUNC: u32 = magetypes::numerics::IntConvert::new()
                    .trunc()
                    .in_range()
                    .bits();
                let mask = $ivector::splat_t(self.token(), 0xFFF);
                (self.to_i32_with::<TRUNC>() & mask).to_array()
            }
        }
    };
}

impl_simd_f32!(f32x4, i32x4, F32x4Backend, F32x4Convert, 4);
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl_simd_f32!(f32x8, i32x8, F32x8Backend, F32x8Convert, 8);
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl_simd_f32!(f32x16, i32x16, F32x16Backend, F32x16Convert, 16);

/// Evaluate a polynomial using Horner's method on any width `SimdF32<N>`.
#[inline(always)]
pub(crate) fn eval_poly<V: SimdF32<N>, const N: usize, const P: usize>(
    t: V::Token,
    x: V,
    coefficients: [f32; P],
) -> V {
    let mut acc = V::splat(t, coefficients[P - 1]);
    let mut i = P - 1;
    while i > 0 {
        i -= 1;
        acc = acc.mla(x, V::splat(t, coefficients[i]));
    }
    acc
}

/// Evaluate one of two polynomials selected per lane by `mask`.
#[cfg(feature = "transfer")]
#[inline(always)]
pub(crate) fn eval_blended_poly<V: SimdF32<N>, const N: usize, const P: usize>(
    t: V::Token,
    x: V,
    mask: V,
    when_true: [f32; P],
    when_false: [f32; P],
) -> V {
    let last_t = when_true[P - 1];
    let last_f = when_false[P - 1];
    let mut acc = if last_t.to_bits() == last_f.to_bits() {
        V::splat(t, last_t)
    } else {
        V::blend(mask, V::splat(t, last_t), V::splat(t, last_f))
    };
    let mut i = P - 1;
    while i > 0 {
        i -= 1;
        let ct = when_true[i];
        let cf = when_false[i];
        let c = if ct.to_bits() == cf.to_bits() {
            V::splat(t, ct)
        } else {
            V::blend(mask, V::splat(t, ct), V::splat(t, cf))
        };
        acc = acc.mla(x, c);
    }
    acc
}
