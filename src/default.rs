//! Recommended API for sRGB ↔ linear conversion.
//!
//! - **Clamped sRGB f32** uses the same rational polynomial for single values
//!   and slices, with runtime SIMD dispatch where available.
//! - **8-bit sRGB** uses small lookup tables in both directions.
//! - **16-bit sRGB** uses a lazy decode table for single values and RGBA
//!   slices with `std`. Plain slice decode and ordinary encode evaluate the
//!   curve directly. The opt-in `_fast` encoders use a lazy table with `std`
//!   and can differ by one u16 code on an integer round trip.
//!
//! For formula-based conversions with C0-continuous constants, see [`crate::precise`].
//!
//! # Quick Start
//!
//! ```rust
//! use linear_srgb::default::{srgb_to_linear, linear_to_srgb};
//!
//! let linear = srgb_to_linear(0.5);
//! let srgb = linear_to_srgb(linear);
//! ```
//!
//! # Batch Processing
//!
//! ```rust
//! use linear_srgb::default::{srgb_to_linear_slice, linear_to_srgb_slice};
//!
//! let mut values = vec![0.5f32; 10000];
//! srgb_to_linear_slice(&mut values);  // SIMD-accelerated
//! linear_to_srgb_slice(&mut values);
//! ```

//! # Matching batch results in a tail
//!
//! The clamped single-value functions match their slice forms bit for bit
//! under the same arithmetic policy. Native paths use fused multiply-add.
//! On WASM, enable `precise-portable` to require fused rounding even if the
//! engine lacks hardware fusion. The f32 polynomial can have small reversals
//! between adjacent inputs.
//!
//! Slices handle partial final vectors. A caller with its own chunking loop
//! can process a remainder with the single-value functions or with the same
//! slice function it used for the bulk.
//!
//! ```rust
//! use linear_srgb::default::{srgb_to_linear, srgb_to_linear_slice};
//!
//! let mut bulk = [0.125_f32; 16];
//! srgb_to_linear_slice(&mut bulk);
//! assert_eq!(bulk[0].to_bits(), srgb_to_linear(0.125).to_bits());
//! ```

//! # Extended-range sRGB
//!
//! Extended slice and RGBA conversions use a rational fit through magnitude
//! 8 for decode and 64 for encode. Beyond those limits they use a portable
//! power calculation with the same rounding on each backend. Within the fit,
//! enable `precise-portable` on WASM to match the native fused rounding policy.
//! The extended functions in [`crate::precise`] share the portable power
//! calculation beyond the fit. Through the fit they use the formula with
//! platform `powf()`.

#[archmage::attune(_*_t)]
fn srgb_to_linear_tier(token: Token, gamma: f32) -> f32 {
    crate::lanes::srgb_to_linear_with_token(token, gamma)
}

/// Convert a clamped sRGB sample to linear light.
///
/// The result matches the corresponding lane of [`srgb_to_linear_slice`].
#[inline]
pub fn srgb_to_linear(gamma: f32) -> f32 {
    archmage::attuned!(srgb_to_linear_tier(gamma), [_v3, _neon, _wasm128, _scalar])
}

#[archmage::attune(_*_t)]
fn linear_to_srgb_tier(token: Token, linear: f32) -> f32 {
    crate::lanes::linear_to_srgb_with_token(token, linear)
}

/// Convert a clamped linear-light sample to sRGB.
///
/// The result matches the corresponding lane of [`linear_to_srgb_slice`].
#[inline]
pub fn linear_to_srgb(linear: f32) -> f32 {
    archmage::attuned!(linear_to_srgb_tier(linear), [_v3, _neon, _wasm128, _scalar])
}

// ============================================================================
// Single-value integer sRGB
// ============================================================================

pub use crate::scalar::{
    linear_to_srgb_u8, linear_to_srgb_u16, linear_to_srgb_u16_fast, srgb_u8_to_linear,
    srgb_u16_to_linear,
};

// ============================================================================
// Slice functions (SIMD-dispatched)
// ============================================================================

pub use crate::simd::{
    // Custom gamma RGBA slices (alpha-preserving)
    gamma_to_linear_rgba_slice,
    // Custom gamma slices
    gamma_to_linear_slice,
    linear_to_gamma_rgba_slice,
    linear_to_gamma_slice,
    // Extended-range f32 RGBA slices (no clamping, alpha-preserving)
    linear_to_srgb_extended_rgba_slice,
    // Extended-range f32 slices (no clamping, sign-preserving)
    linear_to_srgb_extended_slice,
    // f32 RGBA slices (alpha-preserving)
    linear_to_srgb_rgba_slice,
    // f32 slices (in-place)
    linear_to_srgb_slice,
    linear_to_srgb_u8_rgba_slice,
    // u8 slices
    linear_to_srgb_u8_slice,
    linear_to_srgb_u16_rgba_slice,
    linear_to_srgb_u16_rgba_slice_fast,
    // u16 slices
    linear_to_srgb_u16_slice,
    srgb_to_linear_extended_rgba_slice,
    srgb_to_linear_extended_slice,
    // Fused premultiply/unpremultiply
    srgb_to_linear_premultiply_rgba_slice,
    // f32 RGBA slices (alpha-preserving)
    srgb_to_linear_rgba_slice,
    // f32 slices (in-place)
    srgb_to_linear_slice,
    srgb_u8_to_linear_premultiply_rgba_slice,
    srgb_u8_to_linear_rgba_slice,
    // u8 slices
    srgb_u8_to_linear_slice,
    srgb_u16_to_linear_rgba_slice,
    // u16 slices
    srgb_u16_to_linear_slice,
    unpremultiply_linear_to_srgb_rgba_slice,
    unpremultiply_linear_to_srgb_u8_rgba_slice,
};

/// Encode linear samples to U16 sRGB with a square-root-indexed table.
///
/// The table path can differ by one U16 code on an integer round trip.
#[deprecated(since = "0.6.14", note = "use linear_to_srgb_u16_slice")]
#[inline]
pub fn linear_to_srgb_u16_slice_fast(input: &[f32], output: &mut [u16]) {
    crate::simd::linear_to_srgb_u16_slice_fast(input, output)
}

// Deprecated gamma premultiply/unpremultiply re-exports
#[allow(deprecated)]
pub use crate::simd::{
    gamma_to_linear_premultiply_rgba_slice, unpremultiply_linear_to_gamma_rgba_slice,
};

// ============================================================================
// Custom gamma (scalar)
// ============================================================================

pub use crate::scalar::{gamma_to_linear, linear_to_gamma};

// ============================================================================
// Transfer functions (behind `transfer` feature)
// ============================================================================

#[cfg(feature = "transfer")]
pub use crate::tf::bt709::{bt709_to_linear, linear_to_bt709};
#[cfg(feature = "transfer")]
pub use crate::tf::hlg::{hlg_to_linear, linear_to_hlg};
#[cfg(feature = "transfer")]
pub use crate::tf::pq::{linear_to_pq, linear_to_pq_u16, pq_to_linear};

/// Decode normalized ST 2084 PQ to linear light using the reference formula.
/// Linear 1.0 represents 10,000 cd/m².
#[cfg(feature = "transfer")]
#[deprecated(
    since = "0.6.14",
    note = "use precise::pq_to_linear_precise_slice for the same results"
)]
#[inline]
pub fn pq_to_linear_precise_slice(values: &mut [f32]) {
    crate::precise::pq_to_linear_precise_slice(values)
}

/// Encode linear light to normalized ST 2084 PQ using the reference formula.
/// Linear 1.0 represents 10,000 cd/m².
#[cfg(feature = "transfer")]
#[deprecated(
    since = "0.6.14",
    note = "use precise::linear_to_pq_precise_slice for the same results"
)]
#[inline]
pub fn linear_to_pq_precise_slice(values: &mut [f32]) {
    crate::precise::linear_to_pq_precise_slice(values)
}

// ============================================================================
// Transfer function slice operations (behind `transfer` feature)
// ============================================================================

#[cfg(feature = "transfer")]
pub use crate::simd::{
    // RGBA variants (alpha-preserving; every 4th element left unchanged)
    bt709_to_linear_rgba_slice,
    // Channel-agnostic slice (applies TF to every element — including alpha
    // if RGBA data is passed; use the *_rgba_slice variants for alpha-preserving)
    bt709_to_linear_slice,
    hlg_to_linear_rgba_slice,
    hlg_to_linear_slice,
    linear_to_bt709_rgba_slice,
    linear_to_bt709_slice,
    linear_to_hlg_rgba_slice,
    linear_to_hlg_slice,
    linear_to_pq_rgba_slice,
    linear_to_pq_slice,
    linear_to_pq_u16_rgba_slice,
    linear_to_pq_u16_slice,
    pq_to_linear_rgba_slice,
    pq_to_linear_slice,
};

// ============================================================================
// LUT converter (zero-cost const tables)
// ============================================================================

#[allow(deprecated)]
pub use crate::lut::SrgbConverter;
