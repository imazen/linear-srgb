//! Internal benchmark & codegen-audit entry points exposing the crate-private
//! const-generic rail-ablated (`RAILS = false` / `CFG = 0`) kernels.
//!
//! Compiled **only** when `--cfg linear_srgb_bench_internal` is passed (`just asm-*`,
//! `just bench-rail-ablation`). Absent from all consumer builds and public API snapshots.

#![allow(dead_code)]

use crate::kernels::float::{self as kf, cfg};
use archmage::{attune, incant, magetypes};
use magetypes::simd::generic::{f32x4, f32x8, f32x16};

macro_rules! unclamped_slice_dispatcher {
    ($pub_name:ident, $tier_name:ident, $($slice:ident)::+, $flag:expr) => {
        #[magetypes(v4(cfg(avx512)), v3, neon, wasm128, scalar)]
        fn $tier_name(token: Token, values: &mut [f32]) {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
            if let Some(t) = archmage::IntoConcreteToken::as_x64v4(token) {
                $($slice)::+::<f32x16<_>, 16, { $flag }>(t, values);
                return;
            }
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if let Some(t) = archmage::IntoConcreteToken::as_x64v3(token) {
                $($slice)::+::<f32x8<_>, 8, { $flag }>(t, values);
                return;
            }
            $($slice)::+::<f32x4<_>, 4, { $flag }>(token, values);
        }

        #[inline]
        pub fn $pub_name(values: &mut [f32]) {
            incant!($tier_name(values), [v4, v3, neon, wasm128, scalar])
        }
    };
}

unclamped_slice_dispatcher!(
    srgb_to_linear_slice_unclamped,
    srgb_to_linear_slice_unclamped_tier,
    kf::srgb_to_linear_slice_cfg,
    cfg::SRGB_IN_OPEN_UNIT
);

unclamped_slice_dispatcher!(
    srgb_to_linear_slice_unit_nonneg,
    srgb_to_linear_slice_unit_nonneg_tier,
    kf::srgb_to_linear_slice_cfg,
    cfg::SRGB_UNIT_NONNEG
);

unclamped_slice_dispatcher!(
    linear_to_srgb_slice_unclamped,
    linear_to_srgb_slice_unclamped_tier,
    kf::linear_to_srgb_slice_cfg,
    cfg::SRGB_IN_OPEN_UNIT
);

unclamped_slice_dispatcher!(
    srgb_to_linear_extended_slice_unclamped,
    srgb_to_linear_extended_slice_unclamped_tier,
    kf::srgb_to_linear_extended_slice_cfg,
    false
);

unclamped_slice_dispatcher!(
    linear_to_srgb_extended_slice_unclamped,
    linear_to_srgb_extended_slice_unclamped_tier,
    kf::linear_to_srgb_extended_slice_cfg,
    false
);

#[magetypes(v4(cfg(avx512)), v3, neon, wasm128, scalar)]
fn gamma_to_linear_slice_unclamped_tier(token: Token, values: &mut [f32], gamma: f32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(t) = archmage::IntoConcreteToken::as_x64v4(token) {
        kf::gamma_to_linear_slice_cfg::<f32x16<_>, 16, false>(t, values, gamma);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(t) = archmage::IntoConcreteToken::as_x64v3(token) {
        kf::gamma_to_linear_slice_cfg::<f32x8<_>, 8, false>(t, values, gamma);
        return;
    }
    kf::gamma_to_linear_slice_cfg::<f32x4<_>, 4, false>(token, values, gamma);
}

#[inline]
pub fn gamma_to_linear_slice_unclamped(values: &mut [f32], gamma: f32) {
    incant!(
        gamma_to_linear_slice_unclamped_tier(values, gamma),
        [v4, v3, neon, wasm128, scalar]
    )
}

#[inline]
pub fn linear_to_gamma_slice_unclamped(values: &mut [f32], gamma: f32) {
    gamma_to_linear_slice_unclamped(values, 1.0 / gamma);
}

#[cfg(feature = "transfer")]
unclamped_slice_dispatcher!(
    bt709_to_linear_slice_unclamped,
    bt709_to_linear_slice_unclamped_tier,
    crate::tf::bt709::bt709_to_linear_slice_cfg,
    false
);

#[cfg(feature = "transfer")]
unclamped_slice_dispatcher!(
    linear_to_bt709_slice_unclamped,
    linear_to_bt709_slice_unclamped_tier,
    crate::tf::bt709::linear_to_bt709_slice_cfg,
    false
);

#[cfg(feature = "transfer")]
unclamped_slice_dispatcher!(
    pq_to_linear_slice_unclamped,
    pq_to_linear_slice_unclamped_tier,
    crate::tf::pq::pq_to_linear_slice_cfg,
    false
);

#[cfg(feature = "transfer")]
unclamped_slice_dispatcher!(
    linear_to_pq_slice_unclamped,
    linear_to_pq_slice_unclamped_tier,
    crate::tf::pq::linear_to_pq_slice_cfg,
    false
);

#[cfg(feature = "transfer")]
unclamped_slice_dispatcher!(
    hlg_to_linear_slice_unclamped,
    hlg_to_linear_slice_unclamped_tier,
    crate::tf::hlg::hlg_to_linear_slice_cfg,
    false
);

#[cfg(feature = "transfer")]
unclamped_slice_dispatcher!(
    linear_to_hlg_slice_unclamped,
    linear_to_hlg_slice_unclamped_tier,
    crate::tf::hlg::linear_to_hlg_slice_cfg,
    false
);

// ============================================================================
// In-register SIMD array kernels (`RAILS = false` / `SRGB_IN_OPEN_UNIT`)
// ============================================================================

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub mod x8 {
    use super::*;
    use archmage::X64V3Token;

    #[attune(v3, inline(hint))]
    pub fn srgb_to_linear_v3_unclamped(t: X64V3Token, v: [f32; 8]) -> [f32; 8] {
        kf::srgb_to_linear_cfg::<f32x8<_>, 8, { cfg::SRGB_IN_OPEN_UNIT }>(t, v)
    }

    #[attune(v3, inline(hint))]
    pub fn srgb_to_linear_v3_unit_nonneg(t: X64V3Token, v: [f32; 8]) -> [f32; 8] {
        kf::srgb_to_linear_cfg::<f32x8<_>, 8, { cfg::SRGB_UNIT_NONNEG }>(t, v)
    }

    #[attune(v3, inline(hint))]
    pub fn linear_to_srgb_v3_unclamped(t: X64V3Token, v: [f32; 8]) -> [f32; 8] {
        kf::linear_to_srgb_cfg::<f32x8<_>, 8, { cfg::SRGB_IN_OPEN_UNIT }>(t, v)
    }

    #[attune(v3, inline(hint))]
    pub fn gamma_to_linear_v3_unclamped(t: X64V3Token, v: [f32; 8], g: f32) -> [f32; 8] {
        kf::gamma_to_linear_cfg::<f32x8<_>, 8, false>(t, v, g)
    }

    #[attune(v3, inline(hint))]
    pub fn linear_to_gamma_v3_unclamped(t: X64V3Token, v: [f32; 8], g: f32) -> [f32; 8] {
        kf::linear_to_gamma_cfg::<f32x8<_>, 8, false>(t, v, g)
    }

    #[cfg(feature = "transfer")]
    #[attune(v3, inline(hint))]
    pub fn bt709_to_linear_v3_unclamped(t: X64V3Token, v: [f32; 8]) -> [f32; 8] {
        crate::tf::bt709::bt709_to_linear_vec_cfg::<_, 8, false>(t, f32x8::from_array_t(t, v))
            .to_array()
    }

    #[cfg(feature = "transfer")]
    #[attune(v3, inline(hint))]
    pub fn linear_to_bt709_v3_unclamped(t: X64V3Token, v: [f32; 8]) -> [f32; 8] {
        crate::tf::bt709::linear_to_bt709_vec_cfg::<_, 8, false>(t, f32x8::from_array_t(t, v))
            .to_array()
    }

    #[cfg(feature = "transfer")]
    #[attune(v3, inline(hint))]
    pub fn pq_to_linear_v3_unclamped(t: X64V3Token, v: [f32; 8]) -> [f32; 8] {
        crate::tf::pq::pq_to_linear_vec_cfg::<_, 8, false>(t, f32x8::from_array_t(t, v)).to_array()
    }

    #[cfg(feature = "transfer")]
    #[attune(v3, inline(hint))]
    pub fn linear_to_pq_v3_unclamped(t: X64V3Token, v: [f32; 8]) -> [f32; 8] {
        crate::tf::pq::linear_to_pq_vec_cfg::<_, 8, false>(t, f32x8::from_array_t(t, v)).to_array()
    }

    #[cfg(feature = "transfer")]
    #[attune(v3, inline(hint))]
    pub fn hlg_to_linear_v3_unclamped(t: X64V3Token, v: [f32; 8]) -> [f32; 8] {
        crate::tf::hlg::hlg_to_linear_vec_cfg::<_, 8, false>(t, f32x8::from_array_t(t, v))
            .to_array()
    }

    #[cfg(feature = "transfer")]
    #[attune(v3, inline(hint))]
    pub fn linear_to_hlg_v3_unclamped(t: X64V3Token, v: [f32; 8]) -> [f32; 8] {
        crate::tf::hlg::linear_to_hlg_vec_cfg::<_, 8, false>(t, f32x8::from_array_t(t, v))
            .to_array()
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
pub mod x16 {
    use super::*;
    use archmage::X64V4Token;

    #[attune(v4, inline(hint))]
    pub fn srgb_to_linear_v4_unclamped(t: X64V4Token, v: [f32; 16]) -> [f32; 16] {
        kf::srgb_to_linear_cfg::<f32x16<_>, 16, { cfg::SRGB_IN_OPEN_UNIT }>(t, v)
    }

    #[attune(v4, inline(hint))]
    pub fn linear_to_srgb_v4_unclamped(t: X64V4Token, v: [f32; 16]) -> [f32; 16] {
        kf::linear_to_srgb_cfg::<f32x16<_>, 16, { cfg::SRGB_IN_OPEN_UNIT }>(t, v)
    }

    #[attune(v4, inline(hint))]
    pub fn gamma_to_linear_v4_unclamped(t: X64V4Token, v: [f32; 16], g: f32) -> [f32; 16] {
        kf::gamma_to_linear_cfg::<f32x16<_>, 16, false>(t, v, g)
    }

    #[cfg(feature = "transfer")]
    #[attune(v4, inline(hint))]
    pub fn bt709_to_linear_v4_unclamped(t: X64V4Token, v: [f32; 16]) -> [f32; 16] {
        crate::tf::bt709::bt709_to_linear_vec_cfg::<_, 16, false>(t, f32x16::from_array_t(t, v))
            .to_array()
    }

    #[cfg(feature = "transfer")]
    #[attune(v4, inline(hint))]
    pub fn linear_to_bt709_v4_unclamped(t: X64V4Token, v: [f32; 16]) -> [f32; 16] {
        crate::tf::bt709::linear_to_bt709_vec_cfg::<_, 16, false>(t, f32x16::from_array_t(t, v))
            .to_array()
    }

    #[cfg(feature = "transfer")]
    #[attune(v4, inline(hint))]
    pub fn pq_to_linear_v4_unclamped(t: X64V4Token, v: [f32; 16]) -> [f32; 16] {
        crate::tf::pq::pq_to_linear_vec_cfg::<_, 16, false>(t, f32x16::from_array_t(t, v))
            .to_array()
    }

    #[cfg(feature = "transfer")]
    #[attune(v4, inline(hint))]
    pub fn linear_to_pq_v4_unclamped(t: X64V4Token, v: [f32; 16]) -> [f32; 16] {
        crate::tf::pq::linear_to_pq_vec_cfg::<_, 16, false>(t, f32x16::from_array_t(t, v))
            .to_array()
    }

    #[cfg(feature = "transfer")]
    #[attune(v4, inline(hint))]
    pub fn hlg_to_linear_v4_unclamped(t: X64V4Token, v: [f32; 16]) -> [f32; 16] {
        crate::tf::hlg::hlg_to_linear_vec_cfg::<_, 16, false>(t, f32x16::from_array_t(t, v))
            .to_array()
    }

    #[cfg(feature = "transfer")]
    #[attune(v4, inline(hint))]
    pub fn linear_to_hlg_v4_unclamped(t: X64V4Token, v: [f32; 16]) -> [f32; 16] {
        crate::tf::hlg::linear_to_hlg_vec_cfg::<_, 16, false>(t, f32x16::from_array_t(t, v))
            .to_array()
    }
}

pub mod x4 {
    #[allow(unused_imports)]
    use super::*;

    #[cfg(target_arch = "aarch64")]
    #[attune(neon, inline(hint))]
    pub fn srgb_to_linear_neon_unclamped(t: archmage::NeonToken, v: [f32; 4]) -> [f32; 4] {
        kf::srgb_to_linear_cfg::<f32x4<_>, 4, { cfg::SRGB_IN_OPEN_UNIT }>(t, v)
    }
    #[cfg(target_arch = "aarch64")]
    #[attune(neon, inline(hint))]
    pub fn linear_to_srgb_neon_unclamped(t: archmage::NeonToken, v: [f32; 4]) -> [f32; 4] {
        kf::linear_to_srgb_cfg::<f32x4<_>, 4, { cfg::SRGB_IN_OPEN_UNIT }>(t, v)
    }
    #[cfg(target_arch = "aarch64")]
    #[attune(neon, inline(hint))]
    pub fn gamma_to_linear_neon_unclamped(t: archmage::NeonToken, v: [f32; 4], g: f32) -> [f32; 4] {
        kf::gamma_to_linear_cfg::<f32x4<_>, 4, false>(t, v, g)
    }
    #[cfg(all(target_arch = "aarch64", feature = "transfer"))]
    #[attune(neon, inline(hint))]
    pub fn bt709_to_linear_neon_unclamped(t: archmage::NeonToken, v: [f32; 4]) -> [f32; 4] {
        crate::tf::bt709::bt709_to_linear_vec_cfg::<_, 4, false>(t, f32x4::from_array_t(t, v))
            .to_array()
    }
    #[cfg(all(target_arch = "aarch64", feature = "transfer"))]
    #[attune(neon, inline(hint))]
    pub fn linear_to_bt709_neon_unclamped(t: archmage::NeonToken, v: [f32; 4]) -> [f32; 4] {
        crate::tf::bt709::linear_to_bt709_vec_cfg::<_, 4, false>(t, f32x4::from_array_t(t, v))
            .to_array()
    }
    #[cfg(all(target_arch = "aarch64", feature = "transfer"))]
    #[attune(neon, inline(hint))]
    pub fn pq_to_linear_neon_unclamped(t: archmage::NeonToken, v: [f32; 4]) -> [f32; 4] {
        crate::tf::pq::pq_to_linear_vec_cfg::<_, 4, false>(t, f32x4::from_array_t(t, v)).to_array()
    }
    #[cfg(all(target_arch = "aarch64", feature = "transfer"))]
    #[attune(neon, inline(hint))]
    pub fn linear_to_pq_neon_unclamped(t: archmage::NeonToken, v: [f32; 4]) -> [f32; 4] {
        crate::tf::pq::linear_to_pq_vec_cfg::<_, 4, false>(t, f32x4::from_array_t(t, v)).to_array()
    }
    #[cfg(all(target_arch = "aarch64", feature = "transfer"))]
    #[attune(neon, inline(hint))]
    pub fn hlg_to_linear_neon_unclamped(t: archmage::NeonToken, v: [f32; 4]) -> [f32; 4] {
        crate::tf::hlg::hlg_to_linear_vec_cfg::<_, 4, false>(t, f32x4::from_array_t(t, v))
            .to_array()
    }
    #[cfg(all(target_arch = "aarch64", feature = "transfer"))]
    #[attune(neon, inline(hint))]
    pub fn linear_to_hlg_neon_unclamped(t: archmage::NeonToken, v: [f32; 4]) -> [f32; 4] {
        crate::tf::hlg::linear_to_hlg_vec_cfg::<_, 4, false>(t, f32x4::from_array_t(t, v))
            .to_array()
    }

    #[cfg(target_arch = "wasm32")]
    #[attune(wasm128, inline(hint))]
    pub fn srgb_to_linear_wasm128_unclamped(t: archmage::Wasm128Token, v: [f32; 4]) -> [f32; 4] {
        kf::srgb_to_linear_cfg::<f32x4<_>, 4, { cfg::SRGB_IN_OPEN_UNIT }>(t, v)
    }
    #[cfg(target_arch = "wasm32")]
    #[attune(wasm128, inline(hint))]
    pub fn linear_to_srgb_wasm128_unclamped(t: archmage::Wasm128Token, v: [f32; 4]) -> [f32; 4] {
        kf::linear_to_srgb_cfg::<f32x4<_>, 4, { cfg::SRGB_IN_OPEN_UNIT }>(t, v)
    }
    #[cfg(target_arch = "wasm32")]
    #[attune(wasm128, inline(hint))]
    pub fn gamma_to_linear_wasm128_unclamped(
        t: archmage::Wasm128Token,
        v: [f32; 4],
        g: f32,
    ) -> [f32; 4] {
        kf::gamma_to_linear_cfg::<f32x4<_>, 4, false>(t, v, g)
    }
    #[cfg(all(target_arch = "wasm32", feature = "transfer"))]
    #[attune(wasm128, inline(hint))]
    pub fn bt709_to_linear_wasm128_unclamped(t: archmage::Wasm128Token, v: [f32; 4]) -> [f32; 4] {
        crate::tf::bt709::bt709_to_linear_vec_cfg::<_, 4, false>(t, f32x4::from_array_t(t, v))
            .to_array()
    }
    #[cfg(all(target_arch = "wasm32", feature = "transfer"))]
    #[attune(wasm128, inline(hint))]
    pub fn linear_to_bt709_wasm128_unclamped(t: archmage::Wasm128Token, v: [f32; 4]) -> [f32; 4] {
        crate::tf::bt709::linear_to_bt709_vec_cfg::<_, 4, false>(t, f32x4::from_array_t(t, v))
            .to_array()
    }
    #[cfg(all(target_arch = "wasm32", feature = "transfer"))]
    #[attune(wasm128, inline(hint))]
    pub fn pq_to_linear_wasm128_unclamped(t: archmage::Wasm128Token, v: [f32; 4]) -> [f32; 4] {
        crate::tf::pq::pq_to_linear_vec_cfg::<_, 4, false>(t, f32x4::from_array_t(t, v)).to_array()
    }
    #[cfg(all(target_arch = "wasm32", feature = "transfer"))]
    #[attune(wasm128, inline(hint))]
    pub fn linear_to_pq_wasm128_unclamped(t: archmage::Wasm128Token, v: [f32; 4]) -> [f32; 4] {
        crate::tf::pq::linear_to_pq_vec_cfg::<_, 4, false>(t, f32x4::from_array_t(t, v)).to_array()
    }
    #[cfg(all(target_arch = "wasm32", feature = "transfer"))]
    #[attune(wasm128, inline(hint))]
    pub fn hlg_to_linear_wasm128_unclamped(t: archmage::Wasm128Token, v: [f32; 4]) -> [f32; 4] {
        crate::tf::hlg::hlg_to_linear_vec_cfg::<_, 4, false>(t, f32x4::from_array_t(t, v))
            .to_array()
    }
    #[cfg(all(target_arch = "wasm32", feature = "transfer"))]
    #[attune(wasm128, inline(hint))]
    pub fn linear_to_hlg_wasm128_unclamped(t: archmage::Wasm128Token, v: [f32; 4]) -> [f32; 4] {
        crate::tf::hlg::linear_to_hlg_vec_cfg::<_, 4, false>(t, f32x4::from_array_t(t, v))
            .to_array()
    }
}
