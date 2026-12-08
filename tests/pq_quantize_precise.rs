//! Independent boundary, endpoint, and witness tests for
//! `precise::linear_to_pq_u8` and `precise::linear_to_pq_u16`.

use linear_srgb::default::{linear_to_pq, linear_to_pq_slice, pq_to_linear, pq_to_linear_slice};
use linear_srgb::precise::{linear_to_pq_u8, linear_to_pq_u16};

/// Independent ST 2084 EOTF (signal -> normalized linear light) in f64.
/// Used to locate each integer half-step's preimage without calling the
/// forward inverse-EOTF formula.
fn st2084_eotf_f64(signal: f64) -> f64 {
    let m1 = 2610.0 / 16384.0;
    let m2 = 2523.0 / 32.0;
    let c1 = 3424.0 / 4096.0;
    let c2 = 2413.0 / 128.0;
    let c3 = 2392.0 / 128.0;
    let vp = signal.powf(1.0 / m2);
    ((vp - c1).max(0.0) / (c2 - c3 * vp)).powf(1.0 / m1)
}

/// Independent ST 2084 inverse EOTF (normalized linear light -> signal) in f64,
/// used only to check whether a representable binary32 value lands strictly
/// below, strictly above, or exactly on a half-step tie.
fn st2084_inv_f64(linear: f64) -> f64 {
    let m1 = 2610.0 / 16384.0;
    let m2 = 2523.0 / 32.0;
    let c1 = 3424.0 / 4096.0;
    let c2 = 2413.0 / 128.0;
    let c3 = 2392.0 / 128.0;
    let vp = linear.powf(m1);
    ((c1 + c2 * vp) / (1.0 + c3 * vp)).powf(m2)
}

#[test]
fn named_issue_50_witnesses() {
    // Regression witnesses: 80-digit ST 2084 scaled values are
    // 3.499999866091... -> 3 (u8) and 516.4999368955... -> 516 (u16).
    assert_eq!(linear_to_pq_u8(f32::from_bits(0x34e0_6325)), 3);
    assert_eq!(linear_to_pq_u16(f32::from_bits(0x3420_7e9e)), 516);

    // Improvement witnesses: 1.500000008919... -> 2 (u8),
    // 128.4999954576... -> 128 (u16).
    assert_eq!(linear_to_pq_u8(f32::from_bits(0x33bd_ede2)), 2);
    assert_eq!(linear_to_pq_u16(f32::from_bits(0x3262_618e)), 128);

    // Tightest boundary witnesses verified at 70 decimal digits:
    // k=0 u8 half-step (0.5/255): 0x3262_618e is below (0.499999982...),
    // 0x3262_618f is above (0.500000002114...).
    assert_eq!(linear_to_pq_u8(f32::from_bits(0x3262_618e)), 0);
    assert_eq!(linear_to_pq_u8(f32::from_bits(0x3262_618f)), 1);
}

#[test]
fn endpoints_and_nonfinite_inputs() {
    let qnan = f32::NAN;
    let neg_qnan = -f32::NAN;
    let snan = f32::from_bits(0x7f80_0001);

    for v in [
        qnan,
        neg_qnan,
        snan,
        f32::NEG_INFINITY,
        -1e30,
        -1.0,
        -1e-30,
        f32::from_bits(0x8000_0001), // negative min subnormal
        -0.0,
        0.0,
        f32::from_bits(0x0000_0001), // positive min subnormal
    ] {
        assert_eq!(
            linear_to_pq_u8(v),
            0,
            "u8 failed for bits 0x{:08x}",
            v.to_bits()
        );
        assert_eq!(
            linear_to_pq_u16(v),
            0,
            "u16 failed for bits 0x{:08x}",
            v.to_bits()
        );
    }

    for v in [
        1.0,
        f32::from_bits(0x3f80_0001), // 1.0 + 1 ULP
        2.0,
        1e30,
        f32::INFINITY,
    ] {
        assert_eq!(
            linear_to_pq_u8(v),
            u8::MAX,
            "u8 failed for bits 0x{:08x}",
            v.to_bits()
        );
        assert_eq!(
            linear_to_pq_u16(v),
            u16::MAX,
            "u16 failed for bits 0x{:08x}",
            v.to_bits()
        );
    }

    // 1.0 - 1 ULP stays at max code (signal > 1 - 1e-7)
    let below_one = f32::from_bits(0x3f7f_ffff);
    assert_eq!(linear_to_pq_u8(below_one), u8::MAX);
    assert_eq!(linear_to_pq_u16(below_one), u16::MAX);
}

#[test]
fn all_255_u8_half_step_boundaries_straddled() {
    for k in 0u8..255 {
        let half = (f64::from(k) + 0.5) / 255.0;
        let x_mid = st2084_eotf_f64(half);
        let approx = x_mid as f32;

        // Walk to the exact straddling binary32 pair (x_lo, x_hi) where
        // f64::from(x_lo) < x_mid <= f64::from(x_hi) (with any exact tie in x_hi).
        let (x_lo, x_hi) = if f64::from(approx) < x_mid {
            (approx, approx.next_up())
        } else {
            (approx.next_down(), approx)
        };
        assert!(
            f64::from(x_lo) < x_mid,
            "u8 k={k}: x_lo not below threshold"
        );
        assert!(f64::from(x_hi) >= x_mid, "u8 k={k}: x_hi not >= threshold");

        // Confirm forward half-step ordering agrees with inverse threshold.
        assert!(
            st2084_inv_f64(f64::from(x_lo)) * 255.0 < f64::from(k) + 0.5,
            "u8 k={k}: x_lo forward value not < half-step"
        );
        assert!(
            st2084_inv_f64(f64::from(x_hi)) * 255.0 >= f64::from(k) + 0.5,
            "u8 k={k}: x_hi forward value not >= half-step"
        );

        assert_eq!(
            linear_to_pq_u8(x_lo),
            k,
            "u8 boundary k={k} lower neighbor 0x{:08x}",
            x_lo.to_bits()
        );
        assert_eq!(
            linear_to_pq_u8(x_hi),
            k + 1,
            "u8 boundary k={k} upper/tie neighbor 0x{:08x}",
            x_hi.to_bits()
        );
    }
}

#[test]
fn all_65535_u16_half_step_boundaries_straddled() {
    for k in 0u16..65535 {
        let half = (f64::from(k) + 0.5) / 65535.0;
        let x_mid = st2084_eotf_f64(half);
        let approx = x_mid as f32;

        let (x_lo, x_hi) = if f64::from(approx) < x_mid {
            (approx, approx.next_up())
        } else {
            (approx.next_down(), approx)
        };
        assert!(
            f64::from(x_lo) < x_mid,
            "u16 k={k}: x_lo not below threshold"
        );
        assert!(f64::from(x_hi) >= x_mid, "u16 k={k}: x_hi not >= threshold");

        assert_eq!(
            linear_to_pq_u16(x_lo),
            k,
            "u16 boundary k={k} lower neighbor 0x{:08x}",
            x_lo.to_bits()
        );
        assert_eq!(
            linear_to_pq_u16(x_hi),
            k + 1,
            "u16 boundary k={k} upper/tie neighbor 0x{:08x}",
            x_hi.to_bits()
        );
    }
}

#[test]
fn preserves_existing_pq_decode_roundtrip_and_transition_witnesses() {
    // Dark decode witness 0x3baacd1c
    let dark = f32::from_bits(0x3baa_cd1c);
    let d_sc = pq_to_linear(dark);
    let mut d_sl = [dark; 9];
    pq_to_linear_slice(&mut d_sl);
    assert_eq!(d_sc.to_bits(), 0x3399_5368);
    assert!(d_sl.iter().all(|v| v.to_bits() == 0x3399_5368));

    // All 65,536 u16 normalized PQ codes roundtrip exactly through
    // pq_to_linear_slice -> linear_to_pq_u16.
    let mut vals: Vec<f32> = (0..=65535u16).map(|i| f32::from(i) / 65535.0).collect();
    pq_to_linear_slice(&mut vals);
    for (i, &lin) in vals.iter().enumerate() {
        assert!(lin >= 0.0, "negative decoded linear for code {i}: {lin}");
        assert_eq!(
            linear_to_pq_u16(lin),
            i as u16,
            "u16 PQ decode->encode roundtrip failed at code {i}"
        );
    }

    // Transition triplets remain unchanged across scalar and slice paths.
    for &(bits, expected_u8, expected_u16) in &[
        (0x33d6_bf94u32, 2u8, 413u16),
        (0x33d6_bf95, 2, 413),
        (0x33d6_bf96, 2, 413),
        (0x38d1_b716, 38, 9827),
        (0x38d1_b717, 38, 9827),
        (0x38d1_b718, 38, 9827),
    ] {
        let x = f32::from_bits(bits);
        let sc = linear_to_pq(x);
        let mut sl = [x; 9];
        linear_to_pq_slice(&mut sl);
        assert!(sl.iter().all(|v| v.to_bits() == sc.to_bits()));
        assert_eq!(linear_to_pq_u8(x), expected_u8);
        assert_eq!(linear_to_pq_u16(x), expected_u16);
    }
}

#[test]
fn default_pq_u16_exact_roundtrip() {
    use linear_srgb::default as d;

    let mut lin16: Vec<f32> = (0..=65535u16).map(|i| f32::from(i) / 65535.0).collect();
    pq_to_linear_slice(&mut lin16);
    let mut out16 = vec![0u16; lin16.len()];
    d::linear_to_pq_u16_slice(&lin16, &mut out16);
    for (i, (&lin, &got)) in lin16.iter().zip(&out16).enumerate() {
        assert_eq!(
            d::linear_to_pq_u16(lin),
            i as u16,
            "scalar u16 roundtrip {i}"
        );
        assert_eq!(got, i as u16, "slice u16 roundtrip {i}");
    }
}

#[test]
fn default_pq_u16_scalar_slice_parity_and_rails() {
    use linear_srgb::default as d;

    let inputs = [
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7f80_0001), // +sNaN
        f32::from_bits(0xff80_0001), // -sNaN
        f32::NEG_INFINITY,
        -1.0,
        -0.0,
        0.0,
        f32::from_bits(1),
        5e-8,
        1e-7_f32.next_down(),
        1e-7_f32,
        1e-7_f32.next_up(),
        1e-4_f32.next_down(),
        1e-4_f32,
        1e-4_f32.next_up(),
        0.001,
        0.01,
        0.1,
        0.25,
        0.5,
        0.9,
        1.0_f32.next_down(),
        1.0,
        1.0_f32.next_up(),
        2.0,
        f32::INFINITY,
    ];

    for &v in &inputs {
        let exp16 = d::linear_to_pq_u16(v);
        if v.is_nan() || v <= 0.0 {
            assert_eq!(exp16, 0, "u16 rail 0x{:08x}", v.to_bits());
        } else if v >= 1.0 {
            assert_eq!(exp16, u16::MAX, "u16 rail 0x{:08x}", v.to_bits());
        }
        // Check slice parity across uniform lengths 0..=33 (covers x4/x8/x16 + tails).
        for len in 0..=33 {
            let src = vec![v; len];
            let mut dst16 = vec![0xAAAAu16; len];
            d::linear_to_pq_u16_slice(&src, &mut dst16);
            assert!(
                dst16.iter().all(|&x| x == exp16),
                "u16 slice mismatch len={len} bits=0x{:08x}",
                v.to_bits()
            );
        }
    }

    // Mixed chunk + tail parity across all lengths 0..=65.
    let mixed: Vec<f32> = inputs.iter().copied().cycle().take(65).collect();
    for len in 0..=65 {
        let src = &mixed[..len];
        let mut dst16 = vec![0u16; len];
        d::linear_to_pq_u16_slice(src, &mut dst16);
        for (i, &v) in src.iter().enumerate() {
            assert_eq!(
                dst16[i],
                d::linear_to_pq_u16(v),
                "mixed u16 len={len} idx={i} bits=0x{:08x}",
                v.to_bits()
            );
        }
    }
}

#[test]
fn default_pq_u16_rgba_slice_alpha_and_trailing() {
    use linear_srgb::default as d;

    let rgbs = [
        0.0f32,
        -0.5,
        5e-8,
        1e-7,
        1e-4,
        0.01,
        0.25,
        0.75,
        1.0,
        1.5,
        f32::NAN,
        f32::from_bits(0x7f80_0001),
    ];
    let alphas = [
        -0.5f32,
        -0.0,
        0.0,
        1e-9, // dark-toe alpha must stay 0 without triggering PQ dark-toe
        1.0 / 255.0,
        0.25,
        0.5,
        0.75,
        0.99,
        1.0,
        1.5,
        f32::NAN,
        f32::from_bits(0x7f80_0001),
        f32::INFINITY,
    ];

    // 70 RGBA pixels (280 floats, crosses the 256-float chunk boundary) + 0..=3 trailing.
    for trailing in 0..=3usize {
        let mut src = Vec::with_capacity(70 * 4 + trailing);
        for px in 0..70 {
            src.push(rgbs[px % rgbs.len()]);
            src.push(rgbs[(px * 3 + 1) % rgbs.len()]);
            src.push(rgbs[(px * 5 + 2) % rgbs.len()]);
            src.push(alphas[px % alphas.len()]);
        }
        src.extend(core::iter::repeat_n(0.5, trailing));

        let mut dst16 = vec![0x5A5Au16; src.len()];
        d::linear_to_pq_u16_rgba_slice(&src, &mut dst16);

        for px in 0..70 {
            let base = px * 4;
            for c in 0..3 {
                assert_eq!(dst16[base + c], d::linear_to_pq_u16(src[base + c]));
            }
            let a = src[base + 3];
            let exp_a16 = (f64::from(a).clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            assert_eq!(dst16[base + 3], exp_a16, "rgba u16 alpha px={px}");
        }
        for t in 0..trailing {
            assert_eq!(dst16[70 * 4 + t], 0x5A5A, "u16 trailing {t} mutated");
        }
    }
}

#[test]
fn default_pq_u16_within_one_lsb_of_precise() {
    use linear_srgb::default as d;

    for i in 0..=10_000u32 {
        let t = i as f64 / 10_000.0;
        // Sweep across 9 decades in linear space plus uniform PQ space
        let v = if i % 2 == 0 {
            (10.0_f64.powf(-9.0 + 9.0 * t)) as f32
        } else {
            st2084_eotf_f64(t) as f32
        };
        let p16 = linear_to_pq_u16(v);
        let d16 = d::linear_to_pq_u16(v);
        assert!(
            d16.abs_diff(p16) <= 1,
            "u16 diff > 1 at 0x{:08x}: {d16} vs {p16}",
            v.to_bits()
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn default_pq_u16_all_tiers_match() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
    use linear_srgb::default as d;

    // 71 RGBA pixels + 3 trailing = 287 floats (exercises x16/x8/x4 chunks,
    // scalar tails, dark-toe fallback, non-finite inputs, and RGBA alpha).
    let special = [
        f32::NAN,
        f32::NEG_INFINITY,
        -0.5,
        -0.0,
        0.0,
        1e-9,
        5e-8,
        1e-7,
        1e-5,
        1e-4,
        0.01,
        0.25,
        0.75,
        1.0,
        1.5,
        f32::INFINITY,
    ];
    let mut input = Vec::with_capacity(287);
    for i in 0..287 {
        input.push(special[i % special.len()]);
    }

    let mut want_u16: Option<Vec<u16>> = None;
    let mut want_u16_rgba: Option<Vec<u16>> = None;

    let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
        let mut out_u16 = vec![0xA5A5u16; input.len()];
        let mut out_u16_rgba = vec![0xA5A5u16; input.len()];

        d::linear_to_pq_u16_slice(&input, &mut out_u16);
        d::linear_to_pq_u16_rgba_slice(&input, &mut out_u16_rgba);

        for (i, &v) in input.iter().enumerate() {
            assert_eq!(
                out_u16[i],
                d::linear_to_pq_u16(v),
                "u16 scalar/slice {}",
                perm.label
            );
        }

        if let Some(ref w) = want_u16 {
            assert_eq!(&out_u16, w, "u16 slice mismatch at {}", perm.label);
        } else {
            want_u16 = Some(out_u16);
        }
        if let Some(ref w) = want_u16_rgba {
            assert_eq!(&out_u16_rgba, w, "u16 rgba mismatch at {}", perm.label);
        } else {
            want_u16_rgba = Some(out_u16_rgba);
        }
    });
}
