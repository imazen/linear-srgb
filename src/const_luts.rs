//! Pre-computed lookup tables embedded in the binary.
//!
//! The little-endian bytes in `src/data/` are decoded at compile time into
//! aligned native-endian arrays. Looking up an entry needs no runtime
//! conversion or allocation.
//!
//! Generated using C0-continuous sRGB constants (moxcms).

const fn decode_f32<const N: usize>(bytes: &[u8]) -> [f32; N] {
    let (words, remainder) = bytes.as_chunks::<4>();
    assert!(words.len() == N && remainder.is_empty());
    let mut result = [0.0; N];
    let mut i = 0;
    while i < N {
        result[i] = f32::from_bits(u32::from_le_bytes(words[i]));
        i += 1;
    }
    result
}

// LinearTable8: sRGB u8 → linear f32 (256 entries, 1 KB)
static LINEAR_TABLE_8: [f32; 256] = decode_f32(include_bytes!("data/linear_table_8.bin"));

// EncodeTable12: linear → sRGB f32 (4096 entries, 16 KB)
static ENCODE_TABLE_12: [f32; 4096] = decode_f32(include_bytes!("data/encode_table_12.bin"));

// LinearToSrgbU8: linear (12-bit index) → sRGB u8 (4096 entries, 4 KB)
static LINEAR_TO_SRGB_U8: [u8; 4096] = *include_bytes!("data/linear_to_srgb_u8.bin");

/// sRGB u8 → linear f32 lookup table (256 entries).
#[inline]
pub(crate) fn linear_table_8() -> &'static [f32; 256] {
    &LINEAR_TABLE_8
}

/// Linear → sRGB f32 lookup table (4096 entries, 12-bit resolution).
#[inline]
pub(crate) fn encode_table_12() -> &'static [f32; 4096] {
    &ENCODE_TABLE_12
}

/// Linear (12-bit index) → sRGB u8 lookup table (4096 entries).
#[inline]
pub(crate) fn linear_to_srgb_u8() -> &'static [u8; 4096] {
    &LINEAR_TO_SRGB_U8
}
