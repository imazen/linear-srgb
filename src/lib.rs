//! Fast, safe SIMD transfer functions between display-encoded and linear light.
//!
//! Covers **sRGB** (clamped & extended/scRGB, `f32`/`u8`/`u16`, RGBA, fused
//! premultiply/unpremultiply), **custom gamma**, and — behind the `transfer`
//! feature — **BT.709**, **PQ (ST 2084)**, and **HLG**. Written in safe Rust
//! (`#![forbid(unsafe_code)]`) with `no_std` support and runtime SIMD dispatch.
//!
//! # Module Organization
//!
//! - [`default`] — **Start here.** Scalar and SIMD slice conversions for sRGB,
//!   custom gamma, and (with `transfer`) BT.709, PQ (including fast `u16`
//!   slice/RGBA encode), and HLG, plus integer sRGB paths and RGBA helpers.
//! - [`precise`] — Formula-based `f32`/`f64` sRGB, extended range, custom
//!   gamma, and (with `transfer`) reference PQ slices and exact `f64`-rounded
//!   PQ `u8`/`u16` encoders.
//! - [`target_features`] — Token-free `x4`/`x8` array and slice conversions
//!   for callers already inside a matching CPU-feature context.
//! - [`lut`] — Lookup tables for custom bit depths (10-bit, 12-bit, 16-bit).
//! - **`iec`** — IEC 61966-2-1 textbook constants (legacy interop). Requires `iec` feature.
//!
//! # Quick Start
//!
//! ```rust
//! use linear_srgb::default::{srgb_to_linear, linear_to_srgb};
//!
//! // Convert sRGB 0.5 to linear
//! let linear = srgb_to_linear(0.5);
//! assert!((linear - 0.214).abs() < 0.001);
//!
//! // Convert back to sRGB
//! let srgb = linear_to_srgb(linear);
//! assert!((srgb - 0.5).abs() < 0.001);
//! ```
//!
//! # Batch Processing (SIMD)
//!
//! For maximum throughput on slices:
//!
//! ```rust
//! use linear_srgb::default::{srgb_to_linear_slice, linear_to_srgb_slice};
//!
//! let mut values = vec![0.5f32; 10000];
//! srgb_to_linear_slice(&mut values);  // SIMD-accelerated
//! linear_to_srgb_slice(&mut values);
//! ```
//!
//! # Custom Gamma
//!
//! For non-sRGB gamma (pure power function without linear segment):
//!
//! ```rust
//! use linear_srgb::default::{gamma_to_linear, linear_to_gamma};
//!
//! let linear = gamma_to_linear(0.5, 2.2);  // gamma 2.2
//! let encoded = linear_to_gamma(linear, 2.2);
//! ```
//!
//! # Custom sRGB Tables
//!
//! Use [`default`] for standard integer conversions. To precompute the value
//! of every code at a custom sRGB bit depth, choose the table size explicitly.
//!
//! ```rust
//! use linear_srgb::lut::LinearizationTable;
//!
//! let decode = LinearizationTable::<1024>::new();
//! assert_eq!(decode.lookup(0), 0.0);
//! assert_eq!(decode.lookup(1023), 1.0);
//! ```
//!
//! [`lut::EncodingTable`] samples the inverse curve on a uniform linear-light grid.
//!
//! # Choosing the Right API
//!
//! | Use Case | Recommended Function |
//! |----------|---------------------|
//! | Single f32 value | [`default::srgb_to_linear`] |
//! | Single u8 value | [`default::srgb_u8_to_linear`] |
//! | f32 slice (in-place) | [`default::srgb_to_linear_slice`] |
//! | RGBA f32 slice (alpha-preserving) | [`default::srgb_to_linear_rgba_slice`] |
//! | u8 slice → f32 slice | [`default::srgb_u8_to_linear_slice`] |
//! | RGBA u8 → f32 (alpha-preserving) | [`default::srgb_u8_to_linear_rgba_slice`] |
//! | RGBA f32 sRGB → linear premul | [`default::srgb_to_linear_premultiply_rgba_slice`] |
//! | RGBA u8 sRGB → linear premul f32 | [`default::srgb_u8_to_linear_premultiply_rgba_slice`] |
//! | RGBA f32 linear premul → sRGB | [`default::unpremultiply_linear_to_srgb_rgba_slice`] |
//! | RGBA f32 linear premul → sRGB u8 | [`default::unpremultiply_linear_to_srgb_u8_rgba_slice`] |
//! | u16 → f32 slice | [`default::srgb_u16_to_linear_slice`] |
//! | f32 → u16 | [`default::linear_to_srgb_u16`] |
//! | Platform powf f32/f64 | [`precise::srgb_to_linear`] |
//! | Extended range (HDR) | [`precise::srgb_to_linear_extended`] |
//! | Extended range f32 slice (SIMD) | [`default::srgb_to_linear_extended_slice`] |
//! | Extended range RGBA f32 slice (alpha-preserving) | [`default::srgb_to_linear_extended_rgba_slice`] |
//! | Custom gamma f32 slice | [`default::gamma_to_linear_slice`] |
//! | Custom gamma RGBA f32 slice (alpha-preserving) | [`default::gamma_to_linear_rgba_slice`] |
//! | BT.709 / PQ / HLG (`transfer` feature) | `default::{bt709,pq,hlg}_to_linear{,_slice,_rgba_slice}` |
//! | Fast 16-bit PQ encode (`transfer` feature) | `default::linear_to_pq_u16{,_slice,_rgba_slice}` |
//! | Exact `f64`-rounded PQ `u8`/`u16` (`transfer`) | `precise::linear_to_pq_{u8,u16}` |
//! | Inside `#[arcane]` | `target_features::x8::srgb_to_linear_v3` |
//! | Custom bit depth LUT | [`lut::LinearizationTable`] or [`lut::EncodingTable`] |
//!
//! # Clamping and Extended Range
//!
//! The f32↔f32 conversion functions come in two flavors: **clamped** (default)
//! and **extended** (unclamped). Integer paths (u8, u16) always clamp since
//! out-of-range values can't be represented in the output format.
//!
//! ## Clamped (default) — use for same-gamut pipelines
//!
//! The ordinary sRGB and custom-gamma APIs clamp inputs to \[0, 1\]:
//! negatives become 0, values above 1 become 1. BT.709/PQ/HLG helpers have
//! curve-specific domains and do not share this general upper clamp.
//!
//! This is correct whenever the source and destination share the same color
//! space (gamut + transfer function). The typical pipeline:
//!
//! 1. Decode sRGB image (u8 → linear f32 via LUT, or f32 via TRC)
//! 2. Process in linear light (resize, blur, blend, composite)
//! 3. Re-encode to sRGB (linear f32 → sRGB f32 or u8)
//!
//! In this pipeline, out-of-range values only come from processing artifacts:
//! resize filters with negative lobes (Lanczos, Mitchell, etc.) produce small
//! negatives near dark edges and values slightly above 1.0 near bright edges.
//! These are ringing artifacts, not real colors — clamping is correct.
//!
//! Float decoders like jpegli can also produce small out-of-range values from
//! YCbCr quantization noise. When the image is sRGB, these are compression
//! artifacts and clamping is correct — gives the same result as decoding to
//! u8 first.
//!
//! ## Extended (unclamped) — use for cross-gamut pipelines
//!
//! [`precise::srgb_to_linear_extended`] and [`precise::linear_to_srgb_extended`]
//! do not clamp. They follow the mathematical sRGB transfer function for all
//! inputs: negatives pass through the linear segment, values above 1.0 pass
//! through the power segment.
//!
//! Use these when the sRGB transfer function is applied to values from a
//! **different, wider gamut**. A 3×3 matrix converting Rec. 2020 linear or
//! Display P3 linear to sRGB linear can produce values well outside \[0, 1\]:
//! a saturated Rec. 2020 green maps to deeply negative sRGB red and blue.
//! These are real out-of-gamut colors, not artifacts — clamping destroys
//! information that downstream gamut mapping or compositing may need.
//!
//! This matters in practice: JPEG and JPEG XL images can carry Rec. 2020 or
//! Display P3 ICC profiles. Phones shoot Rec. 2020 HLG, cameras embed
//! wide-gamut profiles. Decoding such an image and converting to sRGB for
//! display produces out-of-gamut values that should survive until final
//! output.
//!
//! If a float decoder (jpegli, libjxl) outputs wide-gamut data directly to
//! f32, the output contains both small compression artifacts and real
//! out-of-gamut values. The artifacts are tiny; the gamut excursions
//! dominate. Using `_extended` preserves both — the artifacts are harmless
//! noise that vanishes at quantization.
//!
//! The `_extended` variants also cover **scRGB** (float sRGB with values
//! outside \[0, 1\] for HDR and wide color) and any pipeline where
//! intermediate f32 values are not yet at the final output stage.
//!
//! ## Summary
//!
//! | Function | Range | Pipeline |
//! |----------|-------|----------|
//! | Ordinary sRGB/custom-gamma slices and integer LUT helpers | \[0, 1\] | Same-gamut batch processing |
//! | [`default::srgb_to_linear`] | \[0, 1\] | Same-gamut single values |
//! | [`default::linear_to_srgb`] | \[0, 1\] | Same-gamut single values |
//! | [`precise::srgb_to_linear_extended`] | Unbounded | Cross-gamut, scRGB, HDR |
//! | [`precise::linear_to_srgb_extended`] | Unbounded | Cross-gamut, scRGB, HDR |
//! | [`default::srgb_to_linear_extended_slice`] / [`default::srgb_to_linear_extended_rgba_slice`] | Unbounded (SIMD) | Cross-gamut, scRGB batch |
//! | [`default::linear_to_srgb_extended_slice`] / [`default::linear_to_srgb_extended_rgba_slice`] | Unbounded (SIMD) | Cross-gamut, scRGB batch |
//! | All u8/u16 paths | \[0, 1\] | Final quantization (clamp inherent) |
//!
//! The SIMD `_extended_slice` variants use a wider-domain rational
//! polynomial (fitted to \[0, 8\] / \[0, 64\] — see the per-function
//! accuracy tables) rather than the \[0, 1\] polynomial of the clamped
//! path, so they stay accurate on the out-of-gamut values a 3×3 gamut
//! matrix produces. The `_rgba_slice` forms leave alpha bit-identical.
//!
//! # Feature Flags
//!
//! - **`std`** (default) — Enable runtime SIMD dispatch and lazy u16 LUTs.
//! - **`avx512`** (default) — Enable internal AVX-512 (16-lane) dispatch paths on x86-64.
//! - **`transfer`** — BT.709, PQ, and HLG transfer functions in [`default`], [`precise`], and [`target_features`].
//! - **`iec`** — IEC 61966-2-1 textbook sRGB functions for legacy interop.
//! - **`precise-portable`** — Request single-rounding fused arithmetic on WASM.
//!
//! # `no_std` Support
//!
//! This crate is `no_std` compatible. Without `std`, u16 functions use the
//! rational polynomial instead of LUT (slower but no heap allocation).
//! Disable the `std` feature:
//!
//! ```toml
//! linear-srgb = { version = "0.7", default-features = false }
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(not(feature = "std"))]
extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

// ============================================================================
// Public modules
// ============================================================================

/// Recommended API for single values and SIMD-dispatched batch conversion.
///
/// The clamped f32 sRGB functions use the same rational polynomial for
/// single values and slices.
pub mod default;

/// Platform `powf()`-based conversions with C0-continuous constants.
///
/// Uses C0-continuous constants (from the moxcms reference implementation) that
/// eliminate the IEC 61966-2-1 piecewise discontinuity. ~6 ULP max error
/// vs f64 reference. See the module docs for the constant comparison table.
///
/// Also provides f64, extended-range (unclamped), and custom gamma functions.
/// For faster alternatives, use [`default`].
pub mod precise;

/// Lookup table types for sRGB conversion.
///
/// Generate tables for a chosen resolution. For standard integer conversion,
/// use the scalar and slice functions in [`default`].
pub mod lut;

pub mod target_features;

/// IEC 61966-2-1:1999 textbook sRGB transfer functions.
///
/// Provides the original specification constants (threshold 0.04045, offset 0.055)
/// for interoperability with software that implements IEC 61966-2-1 verbatim.
/// The default module uses C0-continuous constants that eliminate the spec's
/// ~2.3e-9 piecewise discontinuity.
///
/// Requires the `iec` feature.
#[cfg(feature = "iec")]
pub mod iec;

// ============================================================================
// Constants
// ============================================================================

/// Alpha threshold for unpremultiply operations.
///
/// Pixels with alpha at or below this value skip the divide-by-alpha step;
/// their RGB channels are zeroed instead. This prevents division by
/// near-zero alpha from amplifying filter-ringing noise into bright
/// white fringe artifacts at transparent edges.
///
/// The value `1.0 / 1024.0` (~0.000977) is well below the smallest alpha
/// that rounds to u8=1 (`0.5 / 255.0` ≈ 0.00196), so it never affects
/// visible pixels in u8 output. It matches the threshold used by
/// zenresize's SIMD unpremultiply and Chrome Skia's approach.
pub const UNPREMUL_ALPHA_THRESHOLD: f32 = 1.0 / 1024.0;

// ============================================================================
// Internal modules
// ============================================================================

mod kernels;
mod lanes;
pub(crate) mod scalar;
pub(crate) mod simd;
pub(crate) mod tf;

mod mlaf;

// Rational polynomial sRGB approximation (shared coefficients + scalar evaluator)
pub(crate) mod rational_poly;

// Pre-computed const lookup tables (embedded in binary)
mod const_luts;

// Lazily-initialized u16 sRGB LUTs (OnceLock, allocated on first use)
#[cfg(feature = "std")]
mod u16_lut;

#[cfg(linear_srgb_bench_internal)]
#[doc(hidden)]
#[allow(missing_docs)]
pub mod __bench_rails;

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use crate::default::*;
    use crate::lut::LinearizationTable;

    #[cfg(not(feature = "std"))]
    use alloc::vec::Vec;

    #[test]
    fn test_api_consistency() {
        // Ensure direct and LUT-based conversions are consistent
        let table = LinearizationTable::<256>::new();

        for i in 0..=255u8 {
            let direct = srgb_u8_to_linear(i);
            let lut = table.lookup(i as usize);
            assert!(
                (direct - lut).abs() < 1e-5,
                "Mismatch at {}: direct={}, lut={}",
                i,
                direct,
                lut
            );
        }
    }

    #[test]
    fn test_slice_conversion() {
        let mut values: Vec<f32> = (0..=10).map(|i| i as f32 / 10.0).collect();
        let original = values.clone();

        srgb_to_linear_slice(&mut values);
        linear_to_srgb_slice(&mut values);

        for (i, (orig, conv)) in original.iter().zip(values.iter()).enumerate() {
            assert!(
                (orig - conv).abs() < 1e-5,
                "Slice roundtrip failed at {}: {} -> {}",
                i,
                orig,
                conv
            );
        }
    }
}
