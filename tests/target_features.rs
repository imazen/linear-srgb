//! Consumer-side verification of the public `target_features::{x4, x8}` entry points.
#![forbid(unsafe_code)]

use archmage::{SimdToken, arcane};

macro_rules! check_matches_default {
    ($test:ident, $token:ident, $width:ident, $n:literal, $name:ident) => {
        #[test]
        fn $test() {
            #[arcane]
            fn run(_token: archmage::$token) {
                for offset in 0..256 {
                    let values: [f32; $n] = core::array::from_fn(|i| (offset + i) as f32 / 255.0);
                    let got = linear_srgb::target_features::$width::$name(values);
                    let mut expected = values;
                    linear_srgb::default::srgb_to_linear_slice(&mut expected);
                    assert_eq!(got.map(f32::to_bits), expected.map(f32::to_bits));
                }
            }
            let token = archmage::$token::summon();
            let required = std::env::var("LINEAR_SRGB_REQUIRE_TIERS").unwrap_or_default();
            if required.split(',').any(|name| name == stringify!($token)) {
                assert!(
                    token.is_some(),
                    "required CPU tier {} unavailable",
                    stringify!($token)
                );
            }
            if let Some(token) = token {
                run(token);
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
check_matches_default!(x4_v3, X64V3Token, x4, 4, srgb_to_linear_v3);
#[cfg(target_arch = "x86_64")]
check_matches_default!(x8_v3, X64V3Token, x8, 8, srgb_to_linear_v3);
#[cfg(target_arch = "aarch64")]
check_matches_default!(x4_neon, NeonToken, x4, 4, srgb_to_linear_neon);
#[cfg(target_arch = "wasm32")]
check_matches_default!(x4_wasm128, Wasm128Token, x4, 4, srgb_to_linear_wasm128);
