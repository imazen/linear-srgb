//! Scalar (single-value) sRGB conversion functions.
//!
//! Implements the sRGB transfer function with C0-continuous (moxcms) constants
//! that eliminate the tiny discontinuity in the IEC 61966-2-1 textbook version.
//! Optimizations:
//! - Piecewise function avoids pow() for ~1.2% of values in the linear segment
//! - Early exit for out-of-range values (0 and 1) avoids transcendentals
//! - FMA instructions for the encoding formula

use crate::mlaf::{fmla_f32, fmla_f64};
use crate::rational_poly::{EXT_L2S_MAX, EXT_S2L_MAX};
use magemath::powf::{Powf, PowfOptions};
#[allow(unused_imports)]
use num_traits::Float; // provides powf/sqrt via libm in no_std

// sRGB C0-continuous constants (moxcms reference).
// These eliminate the ~2.3e-9 discontinuity in the IEC 61966-2-1 textbook values.
// Quantized u8 round trips agree; the intermediate f32 values generally differ.

/// Linear threshold for linearization: 12.92 * 0.0030412825601275209 ≈ 0.03929
const SRGB_LINEAR_THRESHOLD: f64 = 12.92 * 0.003_041_282_560_127_521;
pub(crate) const SRGB_LINEAR_THRESHOLD_F32: f32 = SRGB_LINEAR_THRESHOLD as f32;

/// Linear threshold for encoding (the inverse cutoff point)
const LINEAR_THRESHOLD: f64 = 0.003_041_282_560_127_521;
pub(crate) const LINEAR_THRESHOLD_F32: f32 = LINEAR_THRESHOLD as f32;

/// Linear scale factor (1/12.92)
const LINEAR_SCALE: f64 = 1.0 / 12.92;
pub(crate) const LINEAR_SCALE_F32: f32 = LINEAR_SCALE as f32;

/// sRGB encoding constants
const SRGB_A: f64 = 0.055_010_718_947_586_6;
const SRGB_A_F32: f32 = SRGB_A as f32;
const SRGB_A_PLUS_1: f64 = 1.055_010_718_947_586_6;
const SRGB_A_PLUS_1_F32: f32 = SRGB_A_PLUS_1 as f32;

/// Gamma exponent
const GAMMA: f64 = 2.4;
const INV_GAMMA: f64 = 1.0 / GAMMA;
const INV_GAMMA_F32: f32 = INV_GAMMA as f32;

/// Convert sRGB gamma-encoded value to linear light (f64).
///
/// Input: sRGB value in \[0, 1\]
/// Output: Linear light value in \[0, 1\]
///
/// **Clamps** inputs to \[0, 1\]. No extended-range f64 variant exists.
#[inline]
pub fn srgb_to_linear_f64(gamma: f64) -> f64 {
    if gamma <= 0.0 || gamma.is_nan() {
        0.0
    } else if gamma <= SRGB_LINEAR_THRESHOLD {
        // Linear segment (cheap multiply)
        gamma * LINEAR_SCALE
    } else if gamma < 1.0 {
        // Power segment
        ((gamma + SRGB_A) / SRGB_A_PLUS_1).powf(GAMMA)
    } else {
        1.0
    }
}

/// Convert sRGB gamma-encoded value to linear light (f32).
///
/// Input: sRGB value in \[0, 1\]
/// Output: Linear light value in \[0, 1\]
///
/// **Clamps** inputs to \[0, 1\]. For HDR/ICC workflows with out-of-range
/// values, use [`srgb_to_linear_extended`] instead.
#[inline]
pub fn srgb_to_linear(gamma: f32) -> f32 {
    if gamma <= 0.0 || gamma.is_nan() {
        0.0
    } else if gamma <= SRGB_LINEAR_THRESHOLD_F32 {
        gamma * LINEAR_SCALE_F32
    } else if gamma < 1.0 {
        ((gamma + SRGB_A_F32) / SRGB_A_PLUS_1_F32).powf(GAMMA as f32)
    } else {
        1.0
    }
}

/// Convert linear light value to sRGB gamma-encoded (f64).
///
/// Input: Linear light value in \[0, 1\]
/// Output: sRGB value in \[0, 1\]
///
/// **Clamps** inputs to \[0, 1\]. No extended-range f64 variant exists.
#[inline]
pub fn linear_to_srgb_f64(linear: f64) -> f64 {
    if linear <= 0.0 || linear.is_nan() {
        0.0
    } else if linear <= LINEAR_THRESHOLD {
        // Linear segment (cheap multiply)
        linear * 12.92
    } else if linear < 1.0 {
        // Power segment with FMA: 1.055 * pow(linear, 1/2.4) - 0.055
        fmla_f64(SRGB_A_PLUS_1, linear.powf(INV_GAMMA), -SRGB_A)
    } else {
        1.0
    }
}

/// Convert linear light value to sRGB gamma-encoded (f32).
///
/// Input: Linear light value in \[0, 1\]
/// Output: sRGB value in \[0, 1\]
///
/// **Clamps** inputs to \[0, 1\]. For HDR/ICC workflows with out-of-range
/// values, use [`linear_to_srgb_extended`] instead.
#[inline]
pub fn linear_to_srgb(linear: f32) -> f32 {
    if linear <= 0.0 || linear.is_nan() {
        0.0
    } else if linear <= LINEAR_THRESHOLD_F32 {
        linear * 12.92
    } else if linear < 1.0 {
        fmla_f32(SRGB_A_PLUS_1_F32, linear.powf(INV_GAMMA_F32), -SRGB_A_F32)
    } else {
        1.0
    }
}

// ============================================================================
// Fast rational polynomial variants (no powf — see function docs for ULP accuracy)
// ============================================================================

/// Convert sRGB gamma-encoded value to linear light using a rational polynomial (f32).
///
/// Same as [`srgb_to_linear`] but replaces `powf()` with a 5/5 rational
/// polynomial (Horner's method). Faster than powf on all platforms and
/// identical to the SIMD path.
///
/// Max error vs f64 reference (exhaustive over all f32):
/// - Full power segment: ~8 ULP max, ~1 ULP avg
///
/// Coefficients from libjxl (BSD-3-Clause).
///
/// **Clamps** inputs to \[0, 1\].
#[inline]
#[allow(dead_code)] // used by tests and alt::accuracy
pub fn srgb_to_linear_fast(gamma: f32) -> f32 {
    crate::rational_poly::srgb_to_linear_fast(gamma)
}

/// Convert linear light value to sRGB gamma-encoded using a rational polynomial (f32).
///
/// Same as [`linear_to_srgb`] but replaces `powf()` with sqrt + 5/5 rational
/// polynomial (Horner's method). Faster than powf on all platforms and
/// identical to the SIMD path.
///
/// Max error vs f64 reference (exhaustive over all f32):
/// - Full power segment: ~8 ULP max, ~1 ULP avg
///
/// Coefficients from libjxl (BSD-3-Clause).
///
/// **Clamps** inputs to \[0, 1\].
#[inline]
#[allow(dead_code)] // used by tests and alt::accuracy
pub fn linear_to_srgb_fast(linear: f32) -> f32 {
    crate::rational_poly::linear_to_srgb_fast(linear)
}

/// Convert sRGB gamma-encoded value to linear light without clamping (f32).
///
/// Unlike [`srgb_to_linear`], this does **not** clamp to \[0, 1\]. Use this for:
/// - **HDR content** where values exceed 1.0
/// - **Cross-gamut conversion** (P3 → sRGB, BT.2020 → sRGB) where 3×3 matrix
///   output may be negative
/// - **Scene-referred** workflows with unbounded linear light
///
/// Uses sign-preserving extension per CSS Color 4: `sign(v) * eotf(|v|)`.
/// The power curve is applied to the magnitude and the sign is restored.
#[inline]
pub fn srgb_to_linear_extended(gamma: f32) -> f32 {
    let sign = gamma.signum();
    let abs_v = gamma.abs();
    if abs_v < SRGB_LINEAR_THRESHOLD_F32 {
        gamma * LINEAR_SCALE_F32
    } else if abs_v > EXT_S2L_MAX {
        precise_extended_power::<true>(gamma)
    } else {
        sign * ((abs_v + SRGB_A_F32) / SRGB_A_PLUS_1_F32).powf(GAMMA as f32)
    }
}

/// Convert linear light value to sRGB gamma-encoded without clamping (f32).
///
/// Unlike [`linear_to_srgb`], this does **not** clamp to \[0, 1\]. Use this for:
/// - **HDR content** where linear values exceed 1.0
/// - **Cross-gamut conversion** (P3 → sRGB, BT.2020 → sRGB) where 3×3 matrix
///   output may be negative
/// - **Scene-referred** workflows with unbounded linear light
///
/// Uses sign-preserving extension per CSS Color 4: `sign(v) * oetf(|v|)`.
/// The power curve is applied to the magnitude and the sign is restored.
#[inline]
pub fn linear_to_srgb_extended(linear: f32) -> f32 {
    let sign = linear.signum();
    let abs_v = linear.abs();
    if abs_v < LINEAR_THRESHOLD_F32 {
        linear * 12.92
    } else if abs_v > EXT_L2S_MAX {
        precise_extended_power::<false>(linear)
    } else {
        sign * fmla_f32(SRGB_A_PLUS_1_F32, abs_v.powf(INV_GAMMA_F32), -SRGB_A_F32)
    }
}

#[inline]
fn precise_extended_power<const DECODE: bool>(sample: f32) -> f32 {
    #[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use archmage::SimdToken;
        if let Some(token) = archmage::X64V3Token::summon() {
            return precise_extended_power_v3::<DECODE>(token, sample);
        }
    }
    precise_extended_power_with_token::<_, DECODE>(archmage::ScalarToken, sample)
}

// Keep Magemath's f64 power evaluation in the hardware FMA context on x86.
#[cfg(all(feature = "std", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::arcane]
fn precise_extended_power_v3<const DECODE: bool>(token: archmage::X64V3Token, sample: f32) -> f32 {
    precise_extended_power_with_token::<_, DECODE>(token, sample)
}

#[inline(always)]
fn precise_extended_power_with_token<T: magetypes::scalar::F32ScalarBackend, const DECODE: bool>(
    token: T,
    sample: f32,
) -> f32 {
    if DECODE {
        srgb_to_linear_extended_power(sample)
    } else {
        linear_to_srgb_extended_power(token, sample)
    }
}

// The power segment is reached only for magnitudes above the rational fits.
// These bounds keep the bases and powered results positive and normal.
// 2^51 leaves headroom below overflow at exponent 2.4. The encode limit is
// the largest finite bf16 bound representable by Magemath's builder.
const DECODE_POWER_LIMIT: f32 = (1u64 << 51) as f32;
const ENCODE_POWER_LIMIT: f32 = magemath::bf16::MAX_BF16;
const DECODE_POWER: u128 = PowfOptions::new()
    .base_range(4.0, DECODE_POWER_LIMIT)
    .const_exponent(GAMMA as f32)
    .highp()
    .bit_exact()
    .assume_in_bounds()
    .caller()
    .bits();
const ENCODE_POWER: u128 = PowfOptions::new()
    .base_range(EXT_L2S_MAX, ENCODE_POWER_LIMIT)
    .const_exponent(INV_GAMMA_F32)
    .highp()
    .bit_exact()
    .assume_in_bounds()
    .caller()
    .bits();

#[inline]
pub(crate) fn srgb_to_linear_extended_power(gamma: f32) -> f32 {
    let magnitude = gamma.abs();
    let base = (magnitude + SRGB_A_F32) / SRGB_A_PLUS_1_F32;
    let result = if magnitude <= DECODE_POWER_LIMIT {
        Powf::<DECODE_POWER>::scalar_const_infallible(base)
    } else {
        crate::tf::math::full_pow(base, GAMMA as f32)
    };
    result.copysign(gamma)
}

#[inline]
pub(crate) fn linear_to_srgb_extended_power<T: magetypes::scalar::F32ScalarBackend>(
    token: T,
    linear: f32,
) -> f32 {
    let magnitude = linear.abs();
    let power = if magnitude <= ENCODE_POWER_LIMIT {
        Powf::<ENCODE_POWER>::scalar_const_infallible(magnitude)
    } else {
        crate::tf::math::full_pow(magnitude, INV_GAMMA_F32)
    };
    crate::mlaf::fmla_f32_with_token(token, SRGB_A_PLUS_1_F32, power, -SRGB_A_F32).copysign(linear)
}

/// Convert linear to 8-bit sRGB using const LUT.
///
/// Uses a 4096-entry lookup table (4KB, fits L1 cache). No transcendental math.
/// Bitmask indexing (`& 0xFFF`) guarantees bounds safety with zero overhead.
/// Max error: ±1 u8 level vs exact computation.
#[inline]
pub fn linear_to_srgb_u8(linear: f32) -> u8 {
    let idx = (linear.clamp(0.0, 1.0) * 4095.0 + 0.5) as usize & 0xFFF;
    crate::const_luts::linear_to_srgb_u8()[idx]
}

// ============================================================================
// u16 LUT-based conversions
// ============================================================================

/// Convert 16-bit sRGB to linear f32 using a 65536-entry LUT.
///
/// Zero math — pure table lookup. The LUT is lazily initialized on first call
/// via `OnceLock`, using the scalar f64-intermediate polynomial.
///
/// Without `std`, falls back to the rational polynomial.
#[inline]
pub fn srgb_u16_to_linear(value: u16) -> f32 {
    #[cfg(feature = "std")]
    {
        crate::u16_lut::decode_lut()[value as usize]
    }
    #[cfg(not(feature = "std"))]
    {
        crate::rational_poly::srgb_to_linear_fast(value as f32 / 65535.0)
    }
}

/// Convert linear f32 to 16-bit sRGB via rational polynomial.
///
/// Perfect roundtrip with any decode method (LUT, polynomial, or precise).
/// ~89 Mops/s. For 10× faster encode with ±1 max roundtrip error, use
/// [`linear_to_srgb_u16_fast`].
#[inline]
pub fn linear_to_srgb_u16(linear: f32) -> u16 {
    let srgb = crate::rational_poly::linear_to_srgb_fast(linear);
    (srgb * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16
}

/// Convert linear f32 to 16-bit sRGB using a sqrt-indexed LUT (~10× faster).
///
/// The sqrt indexing concentrates table resolution where the sRGB curve is
/// steepest (near black), giving max ±1 u16 roundtrip error with 94.2%
/// exact. The LUT is lazily initialized on first call via `OnceLock`.
///
/// Use this in image pipelines where encode throughput matters more than
/// bit-perfect roundtrip. Use [`linear_to_srgb_u16`] for lossless roundtrip.
///
/// Without `std`, falls back to the rational polynomial (same as
/// [`linear_to_srgb_u16`]).
#[inline]
pub fn linear_to_srgb_u16_fast(linear: f32) -> u16 {
    #[cfg(feature = "std")]
    {
        let idx =
            (linear.clamp(0.0, 1.0).sqrt() * crate::u16_lut::ENCODE_SQRT_SCALE + 0.5) as usize;
        crate::u16_lut::encode_lut()[idx.min(crate::u16_lut::ENCODE_LUT_N - 1)]
    }
    #[cfg(not(feature = "std"))]
    {
        let srgb = crate::rational_poly::linear_to_srgb_fast(linear);
        (srgb * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16
    }
}

// ============================================================================
// Custom Gamma Functions (pure power, no linear segment)
// ============================================================================

/// Convert gamma-encoded value to linear using a custom gamma exponent (f32).
///
/// This is a pure power function: `linear = gamma_encoded.powf(gamma)`
///
/// Unlike sRGB, there is no linear segment near black. Common gamma values:
/// - 2.2: Traditional "gamma 2.2" used in many applications
/// - 2.4: The power portion of sRGB (but sRGB also has a linear segment)
/// - 1.8: Historic Mac gamma
///
/// Input values are clamped to [0, 1].
///
/// # Example
/// ```
/// use linear_srgb::default::gamma_to_linear;
///
/// let linear = gamma_to_linear(0.5, 2.2);
/// assert!((linear - 0.218).abs() < 0.001);
/// ```
#[inline]
pub fn gamma_to_linear(encoded: f32, gamma: f32) -> f32 {
    if encoded.is_nan() {
        encoded
    } else if encoded <= 0.0 {
        0.0
    } else if encoded >= 1.0 {
        1.0
    } else if encoded.is_subnormal() {
        crate::tf::math::gamma(encoded, gamma)
    } else {
        encoded.powf(gamma)
    }
}

/// Convert linear value to gamma-encoded using a custom gamma exponent (f32).
///
/// This is a pure power function: `gamma_encoded = linear.powf(1.0 / gamma)`
///
/// Unlike sRGB, there is no linear segment near black.
///
/// Input values are clamped to [0, 1].
///
/// # Example
/// ```
/// use linear_srgb::default::linear_to_gamma;
///
/// let encoded = linear_to_gamma(0.218, 2.2);
/// assert!((encoded - 0.5).abs() < 0.01);
/// ```
#[inline]
pub fn linear_to_gamma(linear: f32, gamma: f32) -> f32 {
    if linear.is_nan() {
        linear
    } else if linear <= 0.0 {
        0.0
    } else if linear >= 1.0 {
        1.0
    } else if linear.is_subnormal() {
        crate::tf::math::gamma(linear, 1.0 / gamma)
    } else {
        linear.powf(1.0 / gamma)
    }
}

/// Convert gamma-encoded value to linear using a custom gamma exponent (f64).
///
/// High-precision version of [`gamma_to_linear`].
#[inline]
pub fn gamma_to_linear_f64(encoded: f64, gamma: f64) -> f64 {
    if encoded.is_nan() {
        encoded
    } else if encoded <= 0.0 {
        0.0
    } else if encoded >= 1.0 {
        1.0
    } else {
        encoded.powf(gamma)
    }
}

/// Convert linear value to gamma-encoded using a custom gamma exponent (f64).
///
/// High-precision version of [`linear_to_gamma`].
#[inline]
pub fn linear_to_gamma_f64(linear: f64, gamma: f64) -> f64 {
    if linear.is_nan() {
        linear
    } else if linear <= 0.0 {
        0.0
    } else if linear >= 1.0 {
        1.0
    } else {
        linear.powf(1.0 / gamma)
    }
}

// ============================================================================
// u8 LUT-based conversion (moved from simd.rs — pure table lookup, not SIMD)
// ============================================================================

/// Precomputed sRGB u8 → linear f32 lookup table.
/// Uses C0-continuous (moxcms) constants for the compile-time Newton's method computation.
static SRGB_U8_TO_LINEAR_LUT: [f32; 256] = {
    // C0-continuous constants (must match the module-level constants)
    const THRESHOLD: f64 = 12.92 * 0.003_041_282_560_127_521; // ≈ 0.03929
    const A: f64 = 0.055_010_718_947_586_6;
    const A_PLUS_1: f64 = 1.055_010_718_947_586_6;

    let mut lut = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        let srgb = i as f64 / 255.0;
        let linear = if srgb <= THRESHOLD {
            srgb / 12.92
        } else {
            // pow(base, 2.4) via Newton's method since powf isn't const
            let base = (srgb + A) / A_PLUS_1;
            // Square-and-multiply for 2.4 = 2 + 0.4
            let sq = base * base; // base^2
            // base^0.4 = (base^2)^(1/5) via Newton: find x where x^5 = base^2
            let target = sq;
            let mut x = 0.5f64;
            let mut iter = 0;
            while iter < 100 {
                let x4 = x * x * x * x;
                let x5 = x4 * x;
                x = x - (x5 - target) / (5.0 * x4);
                iter += 1;
            }
            sq * x // base^2 * base^0.4 = base^2.4
        };
        lut[i] = linear as f32;
        i += 1;
    }
    lut
};

#[inline]
fn get_lut() -> &'static [f32; 256] {
    &SRGB_U8_TO_LINEAR_LUT
}

/// Convert a single sRGB u8 value to linear f32 using LUT lookup.
///
/// This is the fastest method for u8 input as it uses a precomputed lookup table
/// embedded in the binary. For batch conversions, use [`crate::default::srgb_u8_to_linear_slice`].
///
/// # Example
/// ```
/// use linear_srgb::default::srgb_u8_to_linear;
///
/// let linear = srgb_u8_to_linear(128);
/// assert!((linear - 0.2158).abs() < 0.001);
/// ```
#[inline]
pub fn srgb_u8_to_linear(value: u8) -> f32 {
    get_lut()[value as usize]
}

/// Convert 8 sRGB u8 values to linear f32 using LUT lookup.
///
/// # Example
/// ```ignore
/// use linear_srgb::scalar::srgb_u8_to_linear_x8;
///
/// let srgb = [0u8, 64, 128, 192, 255, 32, 96, 160];
/// let linear = srgb_u8_to_linear_x8(srgb);
/// ```
#[inline]
pub fn srgb_u8_to_linear_x8(srgb: [u8; 8]) -> [f32; 8] {
    let lut = get_lut();
    [
        lut[srgb[0] as usize],
        lut[srgb[1] as usize],
        lut[srgb[2] as usize],
        lut[srgb[3] as usize],
        lut[srgb[4] as usize],
        lut[srgb[5] as usize],
        lut[srgb[6] as usize],
        lut[srgb[7] as usize],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_srgb_to_linear_boundaries() {
        assert_eq!(srgb_to_linear(-0.1), 0.0);
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert_eq!(srgb_to_linear(1.0), 1.0);
        assert_eq!(srgb_to_linear(1.1), 1.0);
    }

    #[test]
    fn test_linear_to_srgb_boundaries() {
        assert_eq!(linear_to_srgb(-0.1), 0.0);
        assert_eq!(linear_to_srgb(0.0), 0.0);
        assert_eq!(linear_to_srgb(1.0), 1.0);
        assert_eq!(linear_to_srgb(1.1), 1.0);
    }

    #[test]
    fn test_roundtrip_f32() {
        for i in 0..=255 {
            let srgb = i as f32 / 255.0;
            let linear = srgb_to_linear(srgb);
            let back = linear_to_srgb(linear);
            assert!(
                (srgb - back).abs() < 1e-5,
                "Roundtrip failed for {}: {} -> {} -> {}",
                i,
                srgb,
                linear,
                back
            );
        }
    }

    #[test]
    fn test_roundtrip_f64() {
        for i in 0..=255 {
            let srgb = i as f64 / 255.0;
            let linear = srgb_to_linear_f64(srgb);
            let back = linear_to_srgb_f64(linear);
            assert!(
                (srgb - back).abs() < 1e-10,
                "Roundtrip failed for {}: {} -> {} -> {}",
                i,
                srgb,
                linear,
                back
            );
        }
    }

    #[test]
    fn test_linear_segment() {
        // Values below threshold should use linear formula
        let test_val = 0.02f32;
        let linear = srgb_to_linear(test_val);
        let expected = test_val / 12.92;
        assert!((linear - expected).abs() < 1e-7);
    }

    #[test]
    fn test_known_values() {
        // Middle gray (sRGB 0.5 ≈ linear 0.214)
        let linear = srgb_to_linear(0.5);
        assert!((linear - 0.214).abs() < 0.001);

        // 18% gray is roughly linear 0.18, sRGB ~0.46
        let srgb = linear_to_srgb(0.18);
        assert!((srgb - 0.46).abs() < 0.01);
    }

    #[test]
    #[allow(deprecated)]
    fn test_u8_conversion() {
        assert_eq!(srgb_u8_to_linear(0), 0.0);
        assert_eq!(linear_to_srgb_u8(0.0), 0);
        assert_eq!(linear_to_srgb_u8(1.0), 255);

        // Roundtrip
        for i in 0..=255u8 {
            let linear = srgb_u8_to_linear(i);
            let back = linear_to_srgb_u8(linear);
            assert!(
                (i as i32 - back as i32).abs() <= 1,
                "u8 roundtrip failed for {}",
                i
            );
        }
    }

    #[test]
    fn test_u16_conversion() {
        // Boundary values
        assert_eq!(srgb_u16_to_linear(0), 0.0);
        assert_eq!(srgb_u16_to_linear(65535), 1.0);
        assert_eq!(linear_to_srgb_u16(0.0), 0);
        assert_eq!(linear_to_srgb_u16(1.0), 65535);

        // Clamping
        assert_eq!(linear_to_srgb_u16(-0.1), 0);
        assert_eq!(linear_to_srgb_u16(1.1), 65535);

        // Monotonicity
        let mut prev = 0.0f32;
        for i in 0..=65535u16 {
            let linear = srgb_u16_to_linear(i);
            assert!(
                linear >= prev,
                "non-monotonic at {}: {} < {}",
                i,
                linear,
                prev
            );
            prev = linear;
        }

        // Roundtrip: polynomial encode is exact (100% roundtrip with LUT decode)
        for i in 0..=255u16 {
            let val = i * 257; // 0, 257, 514, ..., 65535
            let linear = srgb_u16_to_linear(val);
            let back = linear_to_srgb_u16(linear);
            assert_eq!(
                val, back,
                "u16 roundtrip failed for {val}: {val} -> {linear} -> {back}",
            );
        }

        // Fast encode roundtrip: sqrt LUT, max ±1
        for i in 0..=255u16 {
            let val = i * 257;
            let linear = srgb_u16_to_linear(val);
            let back = linear_to_srgb_u16_fast(linear);
            let diff = (val as i32 - back as i32).unsigned_abs();
            assert!(
                diff <= 1,
                "u16 fast roundtrip failed for {val}: {val} -> {linear} -> {back} (diff {diff})",
            );
        }
        // High values should roundtrip exactly
        assert_eq!(linear_to_srgb_u16(srgb_u16_to_linear(65535)), 65535);
    }

    #[test]
    fn test_custom_gamma_boundaries() {
        // Test clamping
        assert_eq!(gamma_to_linear(-0.1, 2.2), 0.0);
        assert_eq!(gamma_to_linear(0.0, 2.2), 0.0);
        assert_eq!(gamma_to_linear(1.0, 2.2), 1.0);
        assert_eq!(gamma_to_linear(1.1, 2.2), 1.0);

        assert_eq!(linear_to_gamma(-0.1, 2.2), 0.0);
        assert_eq!(linear_to_gamma(0.0, 2.2), 0.0);
        assert_eq!(linear_to_gamma(1.0, 2.2), 1.0);
        assert_eq!(linear_to_gamma(1.1, 2.2), 1.0);
    }

    #[test]
    fn test_custom_gamma_known_values() {
        // gamma 2.2: 0.5^2.2 ≈ 0.2176
        let linear = gamma_to_linear(0.5, 2.2);
        assert!(
            (linear - 0.2176).abs() < 0.001,
            "gamma_to_linear(0.5, 2.2) = {}, expected ~0.2176",
            linear
        );

        // Inverse: 0.2176^(1/2.2) ≈ 0.5
        let encoded = linear_to_gamma(0.2176, 2.2);
        assert!(
            (encoded - 0.5).abs() < 0.01,
            "linear_to_gamma(0.2176, 2.2) = {}, expected ~0.5",
            encoded
        );
    }

    #[test]
    fn test_custom_gamma_roundtrip() {
        for gamma in [1.8, 2.0, 2.2, 2.4, 2.6] {
            for i in 0..=255 {
                let encoded = i as f32 / 255.0;
                let linear = gamma_to_linear(encoded, gamma);
                let back = linear_to_gamma(linear, gamma);
                assert!(
                    (encoded - back).abs() < 1e-5,
                    "Roundtrip failed for gamma={}, value={}: {} -> {} -> {}",
                    gamma,
                    i,
                    encoded,
                    linear,
                    back
                );
            }
        }
    }

    #[test]
    fn test_custom_gamma_f64_precision() {
        // f64 should have higher precision
        let encoded = 0.5_f64;
        let gamma = 2.2_f64;
        let linear = gamma_to_linear_f64(encoded, gamma);
        let back = linear_to_gamma_f64(linear, gamma);
        assert!(
            (encoded - back).abs() < 1e-14,
            "f64 roundtrip: {} -> {} -> {}",
            encoded,
            linear,
            back
        );
    }

    #[test]
    fn test_srgb_to_linear_fast_boundaries() {
        assert_eq!(srgb_to_linear_fast(-0.1), 0.0);
        assert_eq!(srgb_to_linear_fast(0.0), 0.0);
        assert_eq!(srgb_to_linear_fast(1.0), 1.0);
        assert_eq!(srgb_to_linear_fast(1.1), 1.0);
    }

    #[test]
    fn test_linear_to_srgb_fast_boundaries() {
        assert_eq!(linear_to_srgb_fast(-0.1), 0.0);
        assert_eq!(linear_to_srgb_fast(0.0), 0.0);
        assert_eq!(linear_to_srgb_fast(1.0), 1.0);
        assert_eq!(linear_to_srgb_fast(1.1), 1.0);
    }

    #[test]
    fn test_fast_vs_powf() {
        // _fast should closely match powf-based functions
        for i in 0..=255 {
            let srgb = i as f32 / 255.0;
            let exact = srgb_to_linear(srgb);
            let fast = srgb_to_linear_fast(srgb);
            assert!(
                (exact - fast).abs() < 1e-5,
                "srgb_to_linear_fast mismatch at {}/255: exact={}, fast={}, diff={}",
                i,
                exact,
                fast,
                (exact - fast).abs()
            );
        }
        for i in 0..=255 {
            let linear = i as f32 / 255.0;
            let exact = linear_to_srgb(linear);
            let fast = linear_to_srgb_fast(linear);
            assert!(
                (exact - fast).abs() < 1e-5,
                "linear_to_srgb_fast mismatch at {}/255: exact={}, fast={}, diff={}",
                i,
                exact,
                fast,
                (exact - fast).abs()
            );
        }
    }

    #[test]
    fn test_fast_roundtrip() {
        for i in 0..=255 {
            let srgb = i as f32 / 255.0;
            let linear = srgb_to_linear_fast(srgb);
            let back = linear_to_srgb_fast(linear);
            assert!(
                (srgb - back).abs() < 1e-4,
                "Fast roundtrip failed at {}/255: {} -> {} -> {}, diff={}",
                i,
                srgb,
                linear,
                back,
                (srgb - back).abs()
            );
        }
    }

    #[test]
    fn test_fast_linear_segment() {
        // Below threshold, _fast should use the same linear formula
        let test_val = 0.02f32;
        let fast = srgb_to_linear_fast(test_val);
        let expected = test_val / 12.92;
        assert!((fast - expected).abs() < 1e-7);
    }
}
