//! A value converts to the same bits wherever it sits in a slice.
use linear_srgb::default as d;

/// Issue #32's exact witness must be covered independently of a sampling grid.
#[test]
fn issue_32_srgb_scalar_body_and_tail_share_arithmetic() {
    type Conversion = (&'static str, fn(f32) -> f32, fn(&mut [f32]));
    let conversions: [Conversion; 2] = [
        ("decode", d::srgb_to_linear, d::srgb_to_linear_slice),
        ("encode", d::linear_to_srgb, d::linear_to_srgb_slice),
    ];
    for (name, scalar, convert) in conversions {
        for input in [
            0.125,
            0.9,
            1.0,
            -0.0,
            f32::from_bits(1),
            f32::from_bits(0x3b66_0957),
            f32::from_bits(0x3d21_e791),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7f80_0001),
        ] {
            let mut whole = [input; 65];
            convert(&mut whole);
            let expected = whole[0].to_bits();
            assert_eq!(
                scalar(input).to_bits(),
                expected,
                "{name} scalar differs at {:08x}",
                input.to_bits()
            );
            for len in 0..=65 {
                let mut values = vec![input; len];
                convert(&mut values);
                for (i, value) in values.iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        expected,
                        "issue #32: {name} input={:08x} len={len} index={i}",
                        input.to_bits()
                    );
                }
            }
        }
    }
}

#[test]
fn extended_srgb_power_matches_across_slice_shapes() {
    type Conversion = (
        fn(&mut [f32]),
        fn(&mut [f32]),
        fn(f32) -> f32,
        &'static [(u32, u32)],
    );
    let conversions: [Conversion; 2] = [
        (
            d::srgb_to_linear_extended_slice,
            d::srgb_to_linear_extended_rgba_slice,
            linear_srgb::precise::srgb_to_linear_extended,
            &[
                (0x4100_0001, 0x4303_71cc), // First sample above the decode fit.
                (0x4100_636b, 0x4304_65a6), // Previously differed on macOS.
                (0x5900_0000, 0x7c94_870c), // Last input for the bounded power.
                (0x5900_0001, 0x7c94_870f), // First input for the full-domain power.
                (0x5a2a_2426, 0x7f7f_ffff), // Last finite decode result.
                (0x5a2a_2427, 0x7f80_0000), // First overflowing decode result.
                (0xff7f_ffff, 0xff80_0000), // Negative overflow.
            ],
        ),
        (
            d::linear_to_srgb_extended_slice,
            d::linear_to_srgb_extended_rgba_slice,
            linear_srgb::precise::linear_to_srgb_extended,
            &[
                (0x4280_0001, 0x40bd_378c), // First sample above the encode fit.
                (0x4280_4992, 0x40bd_6540), // Previously differed on macOS.
                (0xc282_0000, 0xc0be_7468), // Previously differed on s390x.
                (0xde4c_c95a, 0xcc5b_3f44), // Wide negative encode witness.
                (0x7f7f_0000, 0x5a29_dd34), // Last input for the bounded power.
                (0x7f7f_0001, 0x5a29_dd34), // First input for the full-domain power.
                (0x7f7f_ffff, 0x5a2a_242c), // Largest finite input.
                (0xff80_0000, 0xff80_0000), // Negative infinity.
            ],
        ),
    ];
    let alpha = f32::from_bits(0x7fc0_1234);
    let check_tier = |tier: &str| {
        for (slice, rgba_slice, precise, cases) in conversions {
            for &(input, expected) in cases {
                let input = std::hint::black_box(f32::from_bits(input));
                assert_eq!(
                    precise(input).to_bits(),
                    expected,
                    "{tier}: precise input {:08x}",
                    input.to_bits()
                );
                for len in [1, 17, 33] {
                    let mut values = vec![input; len];
                    slice(&mut values);
                    for (index, value) in values.into_iter().enumerate() {
                        assert_eq!(
                            value.to_bits(),
                            expected,
                            "{tier}: input {:08x}, length {len}, index {index}",
                            input.to_bits()
                        );
                    }

                    let mut rgba = vec![[input, input, input, alpha]; len];
                    rgba_slice(rgba.as_flattened_mut());
                    for pixel in rgba {
                        assert_eq!(
                            pixel.map(f32::to_bits),
                            [expected, expected, expected, alpha.to_bits()],
                            "{tier}: RGBA input {:08x}, length {len}",
                            input.to_bits()
                        );
                    }
                }
            }
        }
    };
    check_tier("default");
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
        let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            check_tier(&perm.label);
        });
    }
}

fn check(name: &str, f: &dyn Fn(&mut [f32])) {
    let input: Vec<f32> = (0..67).map(|i| (i as f32 * 0.7371).fract()).collect();
    let mut whole = input.clone();
    f(&mut whole);
    for len in 1..input.len() {
        let mut part = input[..len].to_vec();
        f(&mut part);
        let same = part
            .iter()
            .zip(&whole)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "{name} differs at length {len}");
    }
}

#[test]
fn slice_output_does_not_depend_on_position() {
    check("srgb_to_linear", &|v| d::srgb_to_linear_slice(v));
    check("linear_to_srgb", &|v| d::linear_to_srgb_slice(v));
    check("gamma_to_linear", &|v| d::gamma_to_linear_slice(v, 2.2));
    check("linear_to_gamma", &|v| d::linear_to_gamma_slice(v, 2.2));
}

#[cfg(feature = "transfer")]
#[test]
fn transfer_slice_output_does_not_depend_on_position() {
    check("bt709_to_linear", &|v| d::bt709_to_linear_slice(v));
    check("linear_to_bt709", &|v| d::linear_to_bt709_slice(v));
    check("pq_to_linear", &|v| d::pq_to_linear_slice(v));
    check("linear_to_pq", &|v| d::linear_to_pq_slice(v));
    check("hlg_to_linear", &|v| d::hlg_to_linear_slice(v));
    check("linear_to_hlg", &|v| d::linear_to_hlg_slice(v));
}

/// ST 2084 in f64, the reference for the slices.
#[cfg(feature = "transfer")]
mod st2084 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = 2523.0 / 4096.0 * 128.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = 2413.0 / 4096.0 * 32.0;
    const C3: f64 = 2392.0 / 4096.0 * 32.0;
    pub fn eotf(v: f64) -> f64 {
        if v <= 0.0 {
            return 0.0;
        }
        let p = v.powf(1.0 / M2);
        ((p - C1).max(0.0) / (C2 - C3 * p)).powf(1.0 / M1)
    }
    pub fn oetf(l: f64) -> f64 {
        if l <= 0.0 {
            return 0.0;
        }
        let p = l.powf(M1);
        ((C1 + C2 * p) / (1.0 + C3 * p)).powf(M2)
    }
}

/// Across the whole range, near black included, rounded to 16 bits.
#[cfg(feature = "transfer")]
#[test]
fn pq_slices_stay_within_one_u16_code_of_st2084() {
    let code = |v: f64| (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as i64;
    let signal: Vec<f32> = (0..=1_000_000).map(|i| i as f32 / 1e6).collect();
    let mut out = signal.clone();
    d::pq_to_linear_slice(&mut out);
    for (x, y) in signal.iter().zip(&out) {
        let want = st2084::eotf(f64::from(*x));
        assert!(
            (code(f64::from(*y)) - code(want)).abs() <= 1,
            "eotf({x}) = {y}, want {want}"
        );
    }
    let linear: Vec<f32> = (0..=1_000_000)
        .map(|i| {
            let t = i as f32 / 1e6;
            t * t * t * t
        })
        .collect();
    let mut out = linear.clone();
    d::linear_to_pq_slice(&mut out);
    for (x, y) in linear.iter().zip(&out) {
        let want = st2084::oetf(f64::from(*x));
        assert!(
            (code(f64::from(*y)) - code(want)).abs() <= 1,
            "oetf({x}) = {y}, want {want}"
        );
    }
}
