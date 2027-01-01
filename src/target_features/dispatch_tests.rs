//! Public fixed-array entry points compose through the caller's own archmage version.
#![forbid(unsafe_code)]

use crate::target_features::x4;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::target_features::x8;
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64"
    ),
    not(feature = "std")
))]
use alloc::vec::Vec;
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64"
))]
use archmage::SimdToken;
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64"
    ),
    feature = "std"
))]
use std::vec::Vec;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::arcane]
fn check_x86_v3(_token: archmage::X64V3Token) {
    for offset in 0..256 {
        let values4 = core::array::from_fn(|i| (offset + i) as f32 / 255.0);
        let got4 = x4::srgb_to_linear_v3(values4);
        for (i, (&got, &inp)) in got4.iter().zip(values4.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                crate::default::srgb_to_linear(inp).to_bits(),
                "x4 s2l mismatch at {offset}+{i}"
            );
        }
        let rt4 = x4::linear_to_srgb_v3(got4);
        for (i, (&orig, &rt)) in values4.iter().zip(rt4.iter()).enumerate() {
            assert!(
                (orig.clamp(0.0, 1.0) - rt).abs() < 1e-4,
                "x4 roundtrip at {offset}+{i}"
            );
        }

        let values8 = core::array::from_fn(|i| (offset + i) as f32 / 255.0);
        let got8 = x8::srgb_to_linear_v3(values8);
        for (i, (&got, &inp)) in got8.iter().zip(values8.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                crate::default::srgb_to_linear(inp).to_bits(),
                "x8 s2l mismatch at {offset}+{i}"
            );
        }
        let rt8 = x8::linear_to_srgb_v3(got8);
        for (i, (&orig, &rt)) in values8.iter().zip(rt8.iter()).enumerate() {
            assert!(
                (orig.clamp(0.0, 1.0) - rt).abs() < 1e-4,
                "x8 roundtrip at {offset}+{i}"
            );
        }
    }

    let u8_in = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0];
    let u8_got = x8::linear_to_srgb_u8_v3(u8_in);
    for (i, (&got, &inp)) in u8_got.iter().zip(u8_in.iter()).enumerate() {
        let expected = crate::scalar::linear_to_srgb_u8(inp);
        assert_eq!(got, expected, "u8 mismatch at {i}");
    }
    for code in 1..=255 {
        let (mut lo, mut hi) = (0, 1.0f32.to_bits());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if crate::scalar::linear_to_srgb_u8(f32::from_bits(mid)) < code {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let edge = core::array::from_fn(|i| f32::from_bits(lo - 4 + i as u32));
        assert_eq!(
            x8::linear_to_srgb_u8_v3(edge),
            [
                code - 1,
                code - 1,
                code - 1,
                code - 1,
                code,
                code,
                code,
                code
            ]
        );
    }

    for len in 0..=65 {
        let input: Vec<f32> = (0..len).map(|i| i as f32 / 64.0).collect();
        let mut s4 = input.clone();
        let mut s8 = input.clone();
        let mut def = input.clone();
        x4::srgb_to_linear_slice_v3(&mut s4);
        x8::srgb_to_linear_slice_v3(&mut s8);
        crate::default::srgb_to_linear_slice(&mut def);
        assert_eq!(
            s4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            def.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "x4 slice mismatch at len={len}"
        );
        assert_eq!(
            s8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            def.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "x8 slice mismatch at len={len}"
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[archmage::arcane]
fn check_aarch64_neon(_token: archmage::NeonToken) {
    let input = [0.0, 0.3, 0.7, 1.0];
    let linear = x4::srgb_to_linear_neon(input);
    let roundtrip = x4::linear_to_srgb_neon(linear);
    for (i, (&orig, &rt)) in input.iter().zip(roundtrip.iter()).enumerate() {
        assert!((orig - rt).abs() < 1e-4, "neon roundtrip at {i}");
    }
    let mut values: Vec<f32> = (0..100).map(|i| i as f32 / 99.0).collect();
    let mut def = values.clone();
    x4::srgb_to_linear_slice_neon(&mut values);
    crate::default::srgb_to_linear_slice(&mut def);
    assert_eq!(
        values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        def.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn target_features_match_default_dispatch() {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(token) = archmage::X64V3Token::summon() {
        check_x86_v3(token);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(token) = archmage::NeonToken::summon() {
        check_aarch64_neon(token);
    }

    // Scalar extended entry points are available on every target.
    let ext = [-0.5, 0.0, 0.5, 2.0];
    let mut def_s2l = ext;
    crate::default::srgb_to_linear_extended_slice(&mut def_s2l);
    assert_eq!(
        x4::srgb_to_linear_extended_scalar(ext).map(f32::to_bits),
        def_s2l.map(f32::to_bits)
    );
    let mut def_l2s = ext;
    crate::default::linear_to_srgb_extended_slice(&mut def_l2s);
    assert_eq!(
        x4::linear_to_srgb_extended_scalar(ext).map(f32::to_bits),
        def_l2s.map(f32::to_bits)
    );
}
