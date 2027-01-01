//! Verify the embedded C0 tables. Pass --write to regenerate them offline.
//! Run from the crate root with cargo run --example generate_all_luts -- --write.

use std::fs;

const A: f64 = 0.055_010_718_947_586_6;

fn decode(s: f64) -> f64 {
    if s <= 12.92 * 0.003_041_282_560_127_521 {
        s / 12.92
    } else {
        ((s + A) / (1.0 + A)).powf(2.4)
    }
}

fn cell(bits: u32) -> u32 {
    (f32::from_bits(bits) + 1.0 / 128.0).to_bits() >> 16
}

fn first_in_cell(key: u32) -> u32 {
    let (mut lo, mut hi) = (0, 1.0f32.to_bits() + 1);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if cell(mid) < key {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn packed() -> [u32; 1024] {
    let cuts: [u32; 255] = std::array::from_fn(|k| {
        let x = decode((k as f64 + 0.5) / 255.0);
        let near = x as f32;
        // The first representable input on the upper side, including ties.
        near.to_bits() + u32::from(f64::from(near) < x)
    });
    let mut table = [0; 1024];
    let mut code = 0;
    let last = cell(1.0f32.to_bits());
    assert!(last - cell(0) < table.len() as u32);
    for key in cell(0)..=last {
        let mut residual = 0;
        if code < cuts.len() && cell(cuts[code]) == key {
            let lo = first_in_cell(key);
            let hi = first_in_cell(key + 1) - 1;
            // The biased low bits must increase without wrapping across a cut.
            assert_eq!((lo + 0x2a_0000) >> 24, (hi + 0x2a_0000) >> 24);
            residual = (cuts[code] + 0x2a_0000) & 0xff_ffff;
            code += 1;
            assert!(code == cuts.len() || cell(cuts[code]) > key);
        }
        table[key as usize & 1023] = ((code as u32) << 24) - residual;
    }
    assert_eq!(code, 255);
    table
}

fn main() {
    let write = std::env::args().nth(1).as_deref() == Some("--write");
    let decode_bytes: Vec<_> = (0..=255)
        .flat_map(|v| (decode(f64::from(v) / 255.0) as f32).to_le_bytes())
        .collect();
    let encode_bytes: Vec<_> = packed().into_iter().flat_map(u32::to_le_bytes).collect();
    for (file, bytes) in [
        ("src/data/linear_table_8.bin", decode_bytes),
        ("src/data/linear_to_srgb_u8.bin", encode_bytes),
    ] {
        if write {
            fs::write(file, &bytes).unwrap();
        }
        assert_eq!(fs::read(file).unwrap(), bytes, "{file}");
    }
}
