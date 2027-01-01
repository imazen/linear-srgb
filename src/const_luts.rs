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

// sRGB u8 → linear f32 (256 entries, 1 KB)
static LINEAR_TABLE_8: [f32; 256] = decode_f32(include_bytes!("data/linear_table_8.bin"));

/// sRGB u8 → linear f32 lookup table (256 entries).
#[inline]
pub(crate) fn linear_table_8() -> &'static [f32; 256] {
    &LINEAR_TABLE_8
}

// Decode once at compile time, including on big-endian targets.
static ENCODE: [u32; 1024] = {
    let bytes = include_bytes!("data/linear_to_srgb_u8.bin");
    let (words, remainder) = bytes.as_chunks::<4>();
    assert!(words.len() == 1024 && remainder.is_empty());
    let mut table = [0; 1024];
    let mut i = 0;
    while i < table.len() {
        table[i] = u32::from_le_bytes(words[i]);
        i += 1;
    }
    table
};

/// Encode a finite, clamped input. The offset spaces cells densely near
/// black. Each contains at most one byte transition. The table word is
/// (upper code << 24) minus the low 24 bits of the biased transition.
/// Adding the input residual carries into the upper code exactly at the
/// cut. In constant cells the subtracted residual is zero.
///
/// examples/generate_all_luts.rs verifies that the residual never wraps
/// within a transition cell and the masked keys never alias.
#[inline(always)]
pub(crate) fn encode_unit(x: f32) -> u8 {
    let key = ((x + 1.0 / 128.0).to_bits() >> 16) & 1023;
    let residual = (x.to_bits() + 0x2a_0000) & 0xff_ffff;
    ((ENCODE[key as usize] + residual) >> 24) as u8
}
