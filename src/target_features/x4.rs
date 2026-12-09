//! Four-lane target-feature entry points.

use crate::kernels::float as kf;
use magetypes::simd::generic::f32x4;

macro_rules! x4_tier {
    (
        $(#[$cfg:meta])+
        tier = $tier:ident,
        token = $token:path;
        srgb_to_linear = $s2l:ident,
        srgb_to_linear_slice = $s2l_s:ident,
        linear_to_srgb = $l2s:ident,
        linear_to_srgb_slice = $l2s_s:ident,
        srgb_to_linear_extended = $s2l_e:ident,
        linear_to_srgb_extended = $l2s_e:ident,
        gamma_to_linear = $g2l:ident,
        gamma_to_linear_slice = $g2l_s:ident,
        linear_to_gamma = $l2g:ident,
        linear_to_gamma_slice = $l2g_s:ident,
        bt709_to_linear = $b2l:ident,
        bt709_to_linear_slice = $b2l_s:ident,
        linear_to_bt709 = $l2b:ident,
        linear_to_bt709_slice = $l2b_s:ident,
        pq_to_linear = $p2l:ident,
        pq_to_linear_slice = $p2l_s:ident,
        linear_to_pq = $l2p:ident,
        linear_to_pq_slice = $l2p_s:ident,
        hlg_to_linear = $h2l:ident,
        hlg_to_linear_slice = $h2l_s:ident,
        linear_to_hlg = $l2h:ident,
        linear_to_hlg_slice = $l2h_s:ident $(,)?
    ) => {
        tf_entry!($(#[$cfg])+ x4, $tier, $token; fn $s2l(values: [f32; 4]) -> [f32; 4] => |t| kf::srgb_to_linear::<f32x4<_>, 4>(t, values));
        tf_entry!($(#[$cfg])+ x4, $tier, $token; fn $s2l_s(values: &mut [f32]) => |t| kf::srgb_to_linear_slice::<f32x4<_>, 4>(t, values));
        tf_entry!($(#[$cfg])+ x4, $tier, $token; fn $l2s(values: [f32; 4]) -> [f32; 4] => |t| kf::linear_to_srgb::<f32x4<_>, 4>(t, values));
        tf_entry!($(#[$cfg])+ x4, $tier, $token; fn $l2s_s(values: &mut [f32]) => |t| kf::linear_to_srgb_slice::<f32x4<_>, 4>(t, values));
        tf_entry!($(#[$cfg])+ x4, $tier, $token; fn $s2l_e(values: [f32; 4]) -> [f32; 4] => |t| kf::srgb_to_linear_extended::<f32x4<_>, 4>(t, values));
        tf_entry!($(#[$cfg])+ x4, $tier, $token; fn $l2s_e(values: [f32; 4]) -> [f32; 4] => |t| kf::linear_to_srgb_extended::<f32x4<_>, 4>(t, values));
        tf_entry!($(#[$cfg])+ x4, $tier, $token; fn $g2l(values: [f32; 4], gamma: f32) -> [f32; 4] => |t| kf::gamma_to_linear::<f32x4<_>, 4>(t, values, gamma));
        tf_entry!($(#[$cfg])+ x4, $tier, $token; fn $g2l_s(values: &mut [f32], gamma: f32) => |t| kf::gamma_to_linear_slice::<f32x4<_>, 4>(t, values, gamma));
        tf_entry!($(#[$cfg])+ x4, $tier, $token; fn $l2g(values: [f32; 4], gamma: f32) -> [f32; 4] => |t| kf::linear_to_gamma::<f32x4<_>, 4>(t, values, gamma));
        tf_entry!($(#[$cfg])+ x4, $tier, $token; fn $l2g_s(values: &mut [f32], gamma: f32) => |t| kf::linear_to_gamma_slice::<f32x4<_>, 4>(t, values, gamma));

        tf_entry!($(#[$cfg])+ #[cfg(feature = "transfer")] x4, $tier, $token; fn $b2l(values: [f32; 4]) -> [f32; 4] => |t| crate::tf::bt709::bt709_to_linear_vec(t, f32x4::from_array_t(t, values)).to_array());
        tf_entry!($(#[$cfg])+ #[cfg(feature = "transfer")] x4, $tier, $token; fn $b2l_s(values: &mut [f32]) => |t| crate::tf::bt709::bt709_to_linear_slice::<f32x4<_>, 4>(t, values));
        tf_entry!($(#[$cfg])+ #[cfg(feature = "transfer")] x4, $tier, $token; fn $l2b(values: [f32; 4]) -> [f32; 4] => |t| crate::tf::bt709::linear_to_bt709_vec(t, f32x4::from_array_t(t, values)).to_array());
        tf_entry!($(#[$cfg])+ #[cfg(feature = "transfer")] x4, $tier, $token; fn $l2b_s(values: &mut [f32]) => |t| crate::tf::bt709::linear_to_bt709_slice::<f32x4<_>, 4>(t, values));
        tf_entry!($(#[$cfg])+ #[cfg(feature = "transfer")] x4, $tier, $token; fn $p2l(values: [f32; 4]) -> [f32; 4] => |t| crate::tf::pq::pq_to_linear_vec(t, f32x4::from_array_t(t, values)).to_array());
        tf_entry!($(#[$cfg])+ #[cfg(feature = "transfer")] x4, $tier, $token; fn $p2l_s(values: &mut [f32]) => |t| crate::tf::pq::pq_to_linear_slice::<f32x4<_>, 4>(t, values));
        tf_entry!($(#[$cfg])+ #[cfg(feature = "transfer")] x4, $tier, $token; fn $l2p(values: [f32; 4]) -> [f32; 4] => |t| crate::tf::pq::linear_to_pq_vec(t, f32x4::from_array_t(t, values)).to_array());
        tf_entry!($(#[$cfg])+ #[cfg(feature = "transfer")] x4, $tier, $token; fn $l2p_s(values: &mut [f32]) => |t| crate::tf::pq::linear_to_pq_slice::<f32x4<_>, 4>(t, values));
        tf_entry!($(#[$cfg])+ #[cfg(feature = "transfer")] x4, $tier, $token; fn $h2l(values: [f32; 4]) -> [f32; 4] => |t| crate::tf::hlg::hlg_to_linear_vec(t, f32x4::from_array_t(t, values)).to_array());
        tf_entry!($(#[$cfg])+ #[cfg(feature = "transfer")] x4, $tier, $token; fn $h2l_s(values: &mut [f32]) => |t| crate::tf::hlg::hlg_to_linear_slice::<f32x4<_>, 4>(t, values));
        tf_entry!($(#[$cfg])+ #[cfg(feature = "transfer")] x4, $tier, $token; fn $l2h(values: [f32; 4]) -> [f32; 4] => |t| crate::tf::hlg::linear_to_hlg_vec(t, f32x4::from_array_t(t, values)).to_array());
        tf_entry!($(#[$cfg])+ #[cfg(feature = "transfer")] x4, $tier, $token; fn $l2h_s(values: &mut [f32]) => |t| crate::tf::hlg::linear_to_hlg_slice::<f32x4<_>, 4>(t, values));
    };
}

x4_tier!(
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    tier = v3,
    token = archmage::X64V3Token;
    srgb_to_linear = srgb_to_linear_v3,
    srgb_to_linear_slice = srgb_to_linear_slice_v3,
    linear_to_srgb = linear_to_srgb_v3,
    linear_to_srgb_slice = linear_to_srgb_slice_v3,
    srgb_to_linear_extended = srgb_to_linear_extended_v3,
    linear_to_srgb_extended = linear_to_srgb_extended_v3,
    gamma_to_linear = gamma_to_linear_v3,
    gamma_to_linear_slice = gamma_to_linear_slice_v3,
    linear_to_gamma = linear_to_gamma_v3,
    linear_to_gamma_slice = linear_to_gamma_slice_v3,
    bt709_to_linear = bt709_to_linear_v3,
    bt709_to_linear_slice = bt709_to_linear_slice_v3,
    linear_to_bt709 = linear_to_bt709_v3,
    linear_to_bt709_slice = linear_to_bt709_slice_v3,
    pq_to_linear = pq_to_linear_v3,
    pq_to_linear_slice = pq_to_linear_slice_v3,
    linear_to_pq = linear_to_pq_v3,
    linear_to_pq_slice = linear_to_pq_slice_v3,
    hlg_to_linear = hlg_to_linear_v3,
    hlg_to_linear_slice = hlg_to_linear_slice_v3,
    linear_to_hlg = linear_to_hlg_v3,
    linear_to_hlg_slice = linear_to_hlg_slice_v3,
);

x4_tier!(
    #[cfg(target_arch = "aarch64")]
    tier = neon,
    token = archmage::NeonToken;
    srgb_to_linear = srgb_to_linear_neon,
    srgb_to_linear_slice = srgb_to_linear_slice_neon,
    linear_to_srgb = linear_to_srgb_neon,
    linear_to_srgb_slice = linear_to_srgb_slice_neon,
    srgb_to_linear_extended = srgb_to_linear_extended_neon,
    linear_to_srgb_extended = linear_to_srgb_extended_neon,
    gamma_to_linear = gamma_to_linear_neon,
    gamma_to_linear_slice = gamma_to_linear_slice_neon,
    linear_to_gamma = linear_to_gamma_neon,
    linear_to_gamma_slice = linear_to_gamma_slice_neon,
    bt709_to_linear = bt709_to_linear_neon,
    bt709_to_linear_slice = bt709_to_linear_slice_neon,
    linear_to_bt709 = linear_to_bt709_neon,
    linear_to_bt709_slice = linear_to_bt709_slice_neon,
    pq_to_linear = pq_to_linear_neon,
    pq_to_linear_slice = pq_to_linear_slice_neon,
    linear_to_pq = linear_to_pq_neon,
    linear_to_pq_slice = linear_to_pq_slice_neon,
    hlg_to_linear = hlg_to_linear_neon,
    hlg_to_linear_slice = hlg_to_linear_slice_neon,
    linear_to_hlg = linear_to_hlg_neon,
    linear_to_hlg_slice = linear_to_hlg_slice_neon,
);

x4_tier!(
    #[cfg(target_arch = "wasm32")]
    tier = wasm128,
    token = archmage::Wasm128Token;
    srgb_to_linear = srgb_to_linear_wasm128,
    srgb_to_linear_slice = srgb_to_linear_slice_wasm128,
    linear_to_srgb = linear_to_srgb_wasm128,
    linear_to_srgb_slice = linear_to_srgb_slice_wasm128,
    srgb_to_linear_extended = srgb_to_linear_extended_wasm128,
    linear_to_srgb_extended = linear_to_srgb_extended_wasm128,
    gamma_to_linear = gamma_to_linear_wasm128,
    gamma_to_linear_slice = gamma_to_linear_slice_wasm128,
    linear_to_gamma = linear_to_gamma_wasm128,
    linear_to_gamma_slice = linear_to_gamma_slice_wasm128,
    bt709_to_linear = bt709_to_linear_wasm128,
    bt709_to_linear_slice = bt709_to_linear_slice_wasm128,
    linear_to_bt709 = linear_to_bt709_wasm128,
    linear_to_bt709_slice = linear_to_bt709_slice_wasm128,
    pq_to_linear = pq_to_linear_wasm128,
    pq_to_linear_slice = pq_to_linear_slice_wasm128,
    linear_to_pq = linear_to_pq_wasm128,
    linear_to_pq_slice = linear_to_pq_slice_wasm128,
    hlg_to_linear = hlg_to_linear_wasm128,
    hlg_to_linear_slice = hlg_to_linear_slice_wasm128,
    linear_to_hlg = linear_to_hlg_wasm128,
    linear_to_hlg_slice = linear_to_hlg_slice_wasm128,
);

/// Scalar fallback entry point for extended-range sRGB to linear (`[f32; 4]`).
#[inline]
pub fn srgb_to_linear_extended_scalar(values: [f32; 4]) -> [f32; 4] {
    kf::srgb_to_linear_extended::<f32x4<_>, 4>(archmage::ScalarToken, values)
}

/// Scalar fallback entry point for extended-range linear to sRGB (`[f32; 4]`).
#[inline]
pub fn linear_to_srgb_extended_scalar(values: [f32; 4]) -> [f32; 4] {
    kf::linear_to_srgb_extended::<f32x4<_>, 4>(archmage::ScalarToken, values)
}
