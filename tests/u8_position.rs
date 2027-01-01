use linear_srgb::default as d;

#[test]
fn u8_index_boundaries_match_scalar_and_row_splits() {
    let mut input = vec![f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -0.0, 0.0, 1.0];
    for i in 0..4095 {
        let center = ((i as f64 + 0.5) / 4095.0) as f32;
        input.extend((0..=8).map(|k| f32::from_bits(center.to_bits() - 4 + k)));
    }
    let want: Vec<u8> = input.iter().map(|&x| d::linear_to_srgb_u8(x)).collect();
    for width in [1, 7, 8, 16, 31, input.len()] {
        let mut out = vec![0; input.len()];
        for (s, o) in input.chunks(width).zip(out.chunks_mut(width)) {
            d::linear_to_srgb_u8_slice(s, o);
        }
        for (i, (&a, &b)) in out.iter().zip(&want).enumerate() {
            assert_eq!(a, b, "input={} index={i} width={width}", input[i]);
        }
    }
}

// Independent forward evaluation avoids sharing the generator's inverse
// rounding or the encoder's cell layout.
fn reference(x: f32) -> u8 {
    let x = f64::from(x).clamp(0.0, 1.0);
    let a = 0.055_010_718_947_586_6;
    let y = if x <= 0.003_041_282_560_127_521 {
        12.92 * x
    } else {
        (1.0 + a) * x.powf(1.0 / 2.4) - a
    };
    (y * 255.0 + 0.5) as u8
}

#[test]
fn u8_rounding_matches_c0_at_every_transition() {
    let mut values = vec![
        0.00013,
        -0.0,
        -1.0,
        1.0,
        2.0,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7f80_0001),
    ];
    for code in 1..=255 {
        let mut lo = 0;
        let mut hi = 1.0f32.to_bits();
        while lo < hi {
            let mid = (lo + hi) / 2;
            if reference(f32::from_bits(mid)) < code {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        values.extend((lo - 4..=lo + 4).map(f32::from_bits));
    }
    let want: Vec<_> = values.iter().copied().map(reference).collect();
    for (&v, &expected) in values.iter().zip(&want) {
        assert_eq!(d::linear_to_srgb_u8(v), expected, "{v:?}");
    }
    for n in 1..=33 {
        for (src, expected) in values.chunks(n).zip(want.chunks(n)) {
            let mut out = vec![0; src.len()];
            d::linear_to_srgb_u8_slice(src, &mut out);
            assert_eq!(out, expected);
        }
    }
    for alpha in [
        0.,
        1. / 1024.,
        (1f32 / 1024.).next_up(),
        0.125,
        0.7,
        1.,
        1.5,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
    ] {
        let input: Vec<_> = values
            .iter()
            .flat_map(|&x| [x, x * alpha, x * 0.3, alpha])
            .collect();
        for (op, inv) in [
            (d::linear_to_srgb_u8_rgba_slice as fn(&[f32], &mut [u8]), 1.),
            (
                d::unpremultiply_linear_to_srgb_u8_rgba_slice,
                if alpha > 1. / 1024. { 1. / alpha } else { 0. },
            ),
        ] {
            let expected: Vec<_> = input
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| {
                    [
                        reference(p[0] * inv),
                        reference(p[1] * inv),
                        reference(p[2] * inv),
                        (f64::from(alpha).clamp(0., 1.) * 255. + 0.5) as u8,
                    ]
                })
                .collect();
            for n in 1..=17 {
                for (src, want) in input.chunks(n * 4).zip(expected.chunks(n * 4)) {
                    let mut out = vec![0; src.len()];
                    op(src, &mut out);
                    assert_eq!(out, want, "width {n}, alpha {alpha:?}");
                }
            }
            for len in 0..=68 {
                let mut out = [123; 68];
                op(&input[..len], &mut out[..len]);
                let complete = len & !3;
                assert_eq!(&out[..complete], &expected[..complete]);
                assert!(out[complete..].iter().all(|&v| v == 123));
            }
        }
    }
}

#[test]
fn rgba_alpha_rounds_once_at_every_half_code() {
    let mut input = Vec::new();
    for low in 0..255 {
        let middle = ((f64::from(low) + 0.5) / 255.0) as f32;
        for a in [middle.next_down(), middle, middle.next_up()] {
            input.extend([a * 0.9, a * 0.4, a * 0.01, a]);
        }
    }
    for (op, premul) in [
        (
            d::linear_to_srgb_u8_rgba_slice as fn(&[f32], &mut [u8]),
            false,
        ),
        (d::unpremultiply_linear_to_srgb_u8_rgba_slice, true),
    ] {
        for width in [1, 3, 4, 7, 8, 15, 16, 17, 31, 65] {
            let mut output = vec![0; input.len()];
            for (src, dst) in input.chunks(4 * width).zip(output.chunks_mut(4 * width)) {
                op(src, dst);
            }
            for (s, d) in input
                .as_chunks::<4>()
                .0
                .iter()
                .zip(output.as_chunks::<4>().0)
            {
                // Even the smallest alpha in this grid is above 1/1024.
                let scale = if premul { 1.0 / s[3] } else { 1.0 };
                assert_eq!(d[3], (f64::from(s[3]) * 255.0 + 0.5) as u8);
                for c in 0..3 {
                    assert_eq!(d[c], reference(s[c] * scale));
                }
            }
        }
    }
}
