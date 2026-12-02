use after::default as after;
use before::default as before;
use std::time::Duration;
use zenbench::prelude::*;

type Convert = fn(&mut [f32]);

const N: usize = 16_384;

fn unit(i: usize) -> f32 {
    ((i * 7349 + 31) % 65536) as f32 / 65535.0
}

fn signed(i: usize, magnitude: f32) -> f32 {
    if i % 2 == 0 { magnitude } else { -magnitude }
}

fn compare(
    suite: &mut Suite,
    name: &str,
    n: usize,
    input: impl Fn(usize) -> f32,
    before: Convert,
    after: Convert,
) {
    let row: &'static [f32] = (0..n).map(input).collect::<Vec<_>>().leak();
    suite.compare(name, |group| {
        group
            .config()
            .warmup_time(Duration::from_millis(90))
            .max_time(Duration::from_secs(2));
        group.throughput(Throughput::Elements(n as u64));
        for (version, convert) in [("0.6.13", before), ("0.6.14", after)] {
            group.bench(version, move |b| {
                b.with_input(move || row.to_vec()).run(move |mut data| {
                    convert(&mut data);
                    data
                })
            });
        }
    });
}

fn bench(suite: &mut Suite) {
    compare(
        suite,
        "sRGB/precise-extended-decode",
        N,
        |i| signed(i, 8.01 + 247.99 * unit(i)),
        |row| {
            row.iter_mut()
                .for_each(|v| *v = ::before::precise::srgb_to_linear_extended(*v))
        },
        |row| {
            row.iter_mut()
                .for_each(|v| *v = ::after::precise::srgb_to_linear_extended(*v))
        },
    );
    compare(
        suite,
        "sRGB/precise-extended-encode",
        N,
        |i| signed(i, 64.01 + 1983.99 * unit(i)),
        |row| {
            row.iter_mut()
                .for_each(|v| *v = ::before::precise::linear_to_srgb_extended(*v))
        },
        |row| {
            row.iter_mut()
                .for_each(|v| *v = ::after::precise::linear_to_srgb_extended(*v))
        },
    );
    compare(
        suite,
        "sRGB/clamped-scalar-decode",
        N,
        unit,
        |row| row.iter_mut().for_each(|v| *v = before::srgb_to_linear(*v)),
        |row| row.iter_mut().for_each(|v| *v = after::srgb_to_linear(*v)),
    );
    compare(
        suite,
        "sRGB/clamped-rgba-decode-15-pixels",
        60,
        unit,
        before::srgb_to_linear_rgba_slice,
        after::srgb_to_linear_rgba_slice,
    );
    compare(
        suite,
        "sRGB/extended-decode-sparse",
        N,
        |i| {
            signed(
                i,
                if i % 256 == 0 {
                    8.01 + 247.99 * unit(i)
                } else {
                    0.001 + 1.5 * unit(i)
                },
            )
        },
        before::srgb_to_linear_extended_slice,
        after::srgb_to_linear_extended_slice,
    );
    compare(
        suite,
        "sRGB/extended-encode-sparse",
        N,
        |i| {
            signed(
                i,
                if i % 256 == 0 {
                    64.01 + 1983.99 * unit(i)
                } else {
                    0.001 + 1.5 * unit(i)
                },
            )
        },
        before::linear_to_srgb_extended_slice,
        after::linear_to_srgb_extended_slice,
    );
    compare(
        suite,
        "PQ/decode-mixed",
        N,
        |i| {
            if i % 32 == 0 {
                0.00075
            } else {
                0.15 + 0.75 * unit(i)
            }
        },
        before::pq_to_linear_slice,
        after::pq_to_linear_slice,
    );
    compare(
        suite,
        "PQ/encode-mixed",
        N,
        |i| {
            if i % 32 == 0 {
                1e-8
            } else {
                0.05 + 0.9 * unit(i)
            }
        },
        before::linear_to_pq_slice,
        after::linear_to_pq_slice,
    );
    compare(
        suite,
        "gamma/2.2-decode",
        N,
        unit,
        |row| before::gamma_to_linear_slice(row, 2.2),
        |row| after::gamma_to_linear_slice(row, 2.2),
    );
}

zenbench::main!(bench);
