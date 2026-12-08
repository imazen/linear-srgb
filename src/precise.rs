//! Formula-based conversion functions.
//!
//! These functions evaluate the mathematical sRGB transfer function. The
//! clamped functions use platform `powf()` (sampled max 6 ULP vs the f64 reference).
//! For faster alternatives, use [`crate::default`] which provides rational
//! polynomial approximations for clamped sRGB.
//!
//! # Constants: C0-continuous (moxcms)
//!
//! Both this module and [`crate::default`] use C0-continuous constants (from the
//! moxcms reference implementation) that eliminate the ~2.3×10⁻⁹ discontinuity
//! present in the IEC 61966-2-1 textbook constants:
//!
//! | Constant | IEC textbook | This crate |
//! |----------|-------------|------------|
//! | Gamma threshold | 0.04045 | 0.039293... |
//! | Linear threshold | 0.0031308 | 0.003041... |
//! | Offset (*a*) | 0.055 | 0.055011... |
//!
//! The adjusted constants solve `12.92 × threshold = (1+a) × threshold^(1/2.4) − a`
//! exactly, making the piecewise function mathematically continuous. The difference
//! is unmeasurable at u8 precision and within 1 LSB at u16.
//!
//! # Extended-range variants
//!
//! The `_extended` functions do not clamp to \[0, 1\], making them suitable
//! for HDR, ICC, and cross-gamut pipelines. They use platform `powf()`
//! through magnitude 8 for decode or 64 for encode. Beyond those limits
//! they share the portable power calculation used by the default slices.

// sRGB f32 (powf, clamped)
pub use crate::scalar::{linear_to_srgb, srgb_to_linear};

// sRGB f32 (extended/unclamped)
pub use crate::scalar::{linear_to_srgb_extended, srgb_to_linear_extended};

// sRGB f64 (powf)
pub use crate::scalar::{linear_to_srgb_f64, srgb_to_linear_f64};

// Custom gamma f64
pub use crate::scalar::{gamma_to_linear_f64, linear_to_gamma_f64};

// Full-range ST 2084 (PQ) reference f64-intermediate conversions (behind `transfer` feature)
#[cfg(feature = "transfer")]
pub use crate::tf::pq::{
    linear_to_pq_precise_slice, linear_to_pq_u8_precise as linear_to_pq_u8,
    linear_to_pq_u16_precise as linear_to_pq_u16, pq_to_linear_precise_slice,
};
