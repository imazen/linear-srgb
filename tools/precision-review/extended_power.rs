use highp::default as highp;
use midp::default as midp;
use platform::default as platform;
use std::time::Duration;
use zenbench::prelude::*;

type Convert = fn(&mut [f32]);

const PROFILES: [&str; 3] = ["platform", "highp", "midp"];

struct Direction {
    name: &'static str,
    fit: f32,
    plain: [Convert; 3],
    rgba: [Convert; 3],
}

const DIRECTIONS: [Direction; 2] = [
    Direction {
        name: "decode",
        fit: 8.0,
        plain: [
            platform::srgb_to_linear_extended_slice,
            highp::srgb_to_linear_extended_slice,
            midp::srgb_to_linear_extended_slice,
        ],
        rgba: [
            platform::srgb_to_linear_extended_rgba_slice,
            highp::srgb_to_linear_extended_rgba_slice,
            midp::srgb_to_linear_extended_rgba_slice,
        ],
    },
    Direction {
        name: "encode",
        fit: 64.0,
        plain: [
            platform::linear_to_srgb_extended_slice,
            highp::linear_to_srgb_extended_slice,
            midp::linear_to_srgb_extended_slice,
        ],
        rgba: [
            platform::linear_to_srgb_extended_rgba_slice,
            highp::linear_to_srgb_extended_rgba_slice,
            midp::linear_to_srgb_extended_rgba_slice,
        ],
    },
];

fn accuracy(direction: &Direction, label: &str, mut inputs: impl Iterator<Item = f32>) {
    let [_, highp, midp] = direction.plain;
    let mut source = Vec::with_capacity(4096);
    let mut reference = source.clone();
    let mut mid = source.clone();
    let (mut count, mut changed, mut over_ten) = (0, 0, 0);
    let (mut max_ulp, mut worst, mut max_ppm) = (0, 0.0, 0.0_f64);
    let mut reversals = 0;
    let mut previous = 0.0;
    loop {
        source.clear();
        source.extend(inputs.by_ref().take(4096));
        if source.is_empty() {
            break;
        }
        reference.clone_from(&source);
        mid.clone_from(&source);
        highp(&mut reference);
        midp(&mut mid);
        for (i, &x) in source.iter().enumerate() {
            let expected = reference[i];
            let candidate = mid[i];
            if !expected.is_finite() {
                assert_eq!(candidate.to_bits(), expected.to_bits(), "Midp at {x}");
                continue;
            }
            assert!(candidate.is_finite(), "Midp at {x}");
            count += 1;
            let ulp = candidate.to_bits().abs_diff(expected.to_bits());
            changed += usize::from(ulp > 0);
            over_ten += usize::from(ulp > 10);
            if ulp > max_ulp {
                max_ulp = ulp;
                worst = x;
            }
            max_ppm = max_ppm.max((f64::from(candidate) / f64::from(expected) - 1.0).abs() * 1e6);
            reversals += usize::from(candidate < previous);
            previous = candidate;
        }
    }
    println!(
        "{} {label}: finite={count}, changed={changed}, >10 ULP={over_ten}, \
         max ULP={max_ulp} at {worst} ({:08x}), max ppm={max_ppm:.4}, \
         Midp reversals between tested inputs={reversals}",
        direction.name,
        worst.to_bits()
    );
}

const ROW_LEN: usize = 16_384;

fn row(rgba: bool, fit: f32, spacing: Option<usize>) -> &'static [f32] {
    (0..ROW_LEN)
        .map(|i| {
            if rgba && i % 4 == 3 {
                return 0.5;
            }
            let channel = if rgba { i - i / 4 } else { i };
            let fraction = ((channel * 7349 + 31) % 65536) as f32 / 65535.0;
            let sign = if channel % 2 == 0 { 1.0 } else { -1.0 };
            sign * if spacing.is_some_and(|n| channel % n == 0) {
                fit * (1.0 + 31.0 * fraction) + 0.01
            } else {
                fraction * 1.5 + 0.001
            }
        })
        .collect::<Vec<_>>()
        .leak()
}

mod timing {
    use super::*;

    fn bench(suite: &mut Suite) {
        for direction in DIRECTIONS {
            for (layout, convert) in [("plain", direction.plain), ("rgba", direction.rgba)] {
                let rgba = layout == "rgba";
                let channels = if rgba { ROW_LEN * 3 / 4 } else { ROW_LEN };
                for (label, spacing) in [
                    ("in-fit", None),
                    ("1-in-256", Some(256)),
                    ("all-fallback", Some(1)),
                ] {
                    let input = row(rgba, direction.fit, spacing);
                    suite.compare(format!("{}/{layout}/{label}", direction.name), |g| {
                        g.config()
                            .warmup_time(Duration::from_millis(90))
                            .max_time(Duration::from_secs(1));
                        g.throughput(Throughput::Elements(channels as u64));
                        for (name, convert) in PROFILES.into_iter().zip(convert) {
                            g.bench(name, move |b| {
                                b.with_input(move || input.to_vec()).run(move |mut data| {
                                    convert(&mut data);
                                    data
                                })
                            });
                        }
                    });
                }
            }
        }
    }

    zenbench::main!(bench);

    pub(super) fn run() {
        main();
    }
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--accuracy") {
        for direction in &DIRECTIONS {
            let first = direction.fit.to_bits() + 1;
            let last = (32.0 * direction.fit).to_bits();
            accuracy(direction, "dense", (first..=last).map(f32::from_bits));
            let wide = (first..=f32::MAX.to_bits()).step_by(509);
            accuracy(direction, "wide", wide.map(f32::from_bits));
        }
    } else {
        timing::run();
    }
}
