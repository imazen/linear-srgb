//! Direct `target_features` slice hooks have the same row-length contract as dispatched slices.
#[cfg(target_arch = "aarch64")]
use archmage::NeonToken;
#[cfg(target_arch = "wasm32")]
use archmage::Wasm128Token;
#[cfg(target_arch = "x86_64")]
use archmage::X64V3Token;
use archmage::{SimdToken, arcane};

macro_rules! hooks {
    ($entry:ident, $token:ident, $module:path, [$($fun:ident),+]) => {
        #[arcane]
        fn $entry(_token: $token, input: &[f32]) {
            use $module as m;
            $(
                let mut whole = input.to_vec();
                m::$fun(&mut whole);
                for width in [1, 3, 7, 17] {
                    let mut split = input.to_vec();
                    for row in split.chunks_mut(width) { m::$fun(row); }
                    for (i,(a,b)) in whole.iter().zip(&split).enumerate() {
                        assert_eq!(a.to_bits(),b.to_bits(), "{} index={i} width={width}", stringify!($fun));
                    }
                }
            )+
        }
    };
}

#[cfg(target_arch = "x86_64")]
hooks!(
    v3,
    X64V3Token,
    linear_srgb::target_features::x8,
    [
        srgb_to_linear_slice_v3,
        linear_to_srgb_slice_v3,
        srgb_to_linear_extended_slice_v3,
        linear_to_srgb_extended_slice_v3
    ]
);
#[cfg(all(target_arch = "x86_64", feature = "transfer"))]
hooks!(
    tf_v3,
    X64V3Token,
    linear_srgb::target_features::x4,
    [
        bt709_to_linear_slice_v3,
        linear_to_bt709_slice_v3,
        pq_to_linear_slice_v3,
        linear_to_pq_slice_v3,
        hlg_to_linear_slice_v3,
        linear_to_hlg_slice_v3
    ]
);
#[cfg(target_arch = "aarch64")]
hooks!(
    neon,
    NeonToken,
    linear_srgb::target_features::x4,
    [srgb_to_linear_slice_neon, linear_to_srgb_slice_neon]
);
#[cfg(all(target_arch = "aarch64", feature = "transfer"))]
hooks!(
    tf_neon,
    NeonToken,
    linear_srgb::target_features::x4,
    [
        bt709_to_linear_slice_neon,
        linear_to_bt709_slice_neon,
        pq_to_linear_slice_neon,
        linear_to_pq_slice_neon,
        hlg_to_linear_slice_neon,
        linear_to_hlg_slice_neon
    ]
);

#[cfg(target_arch = "wasm32")]
hooks!(
    wasm,
    Wasm128Token,
    linear_srgb::target_features::x4,
    [srgb_to_linear_slice_wasm128, linear_to_srgb_slice_wasm128]
);
#[cfg(all(target_arch = "wasm32", feature = "transfer"))]
hooks!(
    tf_wasm,
    Wasm128Token,
    linear_srgb::target_features::x4,
    [
        bt709_to_linear_slice_wasm128,
        linear_to_bt709_slice_wasm128,
        pq_to_linear_slice_wasm128,
        linear_to_pq_slice_wasm128,
        hlg_to_linear_slice_wasm128,
        linear_to_hlg_slice_wasm128
    ]
);

#[test]
fn target_feature_slice_rows_match() {
    let input: Vec<f32> = (0..1600).map(|i| (i as f32 / 1600.0).powi(4)).collect();
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = archmage::X64V3Token::summon() {
        v3(t, &input);
        #[cfg(feature = "transfer")]
        tf_v3(t, &input);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = archmage::NeonToken::summon() {
        neon(t, &input);
        #[cfg(feature = "transfer")]
        tf_neon(t, &input);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        wasm(t, &input);
        #[cfg(feature = "transfer")]
        tf_wasm(t, &input);
    }
}
