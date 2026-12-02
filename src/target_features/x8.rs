//! Eight-lane x86-64 AVX2+FMA target-feature entry points.

use crate::kernels::float::x8 as f8;
use crate::tf::polynomial::Mla;
use archmage::{ScalarToken, X64V3Token};
use magetypes::simd::{backends::F32x8Convert, generic::f32x8 as gen_f32x8};

tf_entry!(x8, v3, X64V3Token; fn srgb_to_linear_v3(values: [f32; 8]) -> [f32; 8] => |t| f8::srgb_to_linear(t, values));
tf_entry!(x8, v3, X64V3Token; fn srgb_to_linear_slice_v3(values: &mut [f32]) => |t| f8::srgb_to_linear_slice(t, values));
tf_entry!(x8, v3, X64V3Token; fn linear_to_srgb_v3(values: [f32; 8]) -> [f32; 8] => |t| f8::linear_to_srgb(t, values));
tf_entry!(x8, v3, X64V3Token; fn linear_to_srgb_slice_v3(values: &mut [f32]) => |t| f8::linear_to_srgb_slice(t, values));
tf_entry!(x8, v3, X64V3Token; fn srgb_to_linear_extended_v3(values: [f32; 8]) -> [f32; 8] => |t| f8::srgb_to_linear_extended(t, values));
tf_entry!(x8, v3, X64V3Token; fn srgb_to_linear_extended_slice_v3(values: &mut [f32]) => |t| f8::srgb_to_linear_extended_slice(t, values));
tf_entry!(x8, v3, X64V3Token; fn linear_to_srgb_extended_v3(values: [f32; 8]) -> [f32; 8] => |t| f8::linear_to_srgb_extended(t, values));
tf_entry!(x8, v3, X64V3Token; fn linear_to_srgb_extended_slice_v3(values: &mut [f32]) => |t| f8::linear_to_srgb_extended_slice(t, values));
tf_entry!(x8, v3, X64V3Token; fn gamma_to_linear_v3(values: [f32; 8], gamma: f32) -> [f32; 8] => |t| f8::gamma_to_linear(t, values, gamma));
tf_entry!(x8, v3, X64V3Token; fn gamma_to_linear_slice_v3(values: &mut [f32], gamma: f32) => |t| f8::gamma_to_linear_slice(t, values, gamma));
tf_entry!(x8, v3, X64V3Token; fn linear_to_gamma_v3(values: [f32; 8], gamma: f32) -> [f32; 8] => |t| f8::linear_to_gamma(t, values, gamma));
tf_entry!(x8, v3, X64V3Token; fn linear_to_gamma_slice_v3(values: &mut [f32], gamma: f32) => |t| f8::linear_to_gamma_slice(t, values, gamma));

tf_entry!(#[cfg(feature = "transfer")] x8, v3, X64V3Token; fn bt709_to_linear_v3(values: [f32; 8]) -> [f32; 8] => |t| crate::tf::bt709::bt709_to_linear_x8(t, gen_f32x8::from_array_t(t, values)).to_array());
tf_entry!(#[cfg(feature = "transfer")] x8, v3, X64V3Token; fn bt709_to_linear_slice_v3(values: &mut [f32]) => |t| crate::tf::bt709::bt709_to_linear_slice_x8(t, values));
tf_entry!(#[cfg(feature = "transfer")] x8, v3, X64V3Token; fn linear_to_bt709_v3(values: [f32; 8]) -> [f32; 8] => |t| crate::tf::bt709::linear_to_bt709_x8(t, gen_f32x8::from_array_t(t, values)).to_array());
tf_entry!(#[cfg(feature = "transfer")] x8, v3, X64V3Token; fn linear_to_bt709_slice_v3(values: &mut [f32]) => |t| crate::tf::bt709::linear_to_bt709_slice_x8(t, values));
tf_entry!(#[cfg(feature = "transfer")] x8, v3, X64V3Token; fn pq_to_linear_v3(values: [f32; 8]) -> [f32; 8] => |t| crate::tf::pq::pq_to_linear_x8(t, gen_f32x8::from_array_t(t, values)).to_array());
tf_entry!(#[cfg(feature = "transfer")] x8, v3, X64V3Token; fn pq_to_linear_slice_v3(values: &mut [f32]) => |t| crate::tf::pq::pq_to_linear_slice_x8(t, values));
tf_entry!(#[cfg(feature = "transfer")] x8, v3, X64V3Token; fn linear_to_pq_v3(values: [f32; 8]) -> [f32; 8] => |t| crate::tf::pq::linear_to_pq_x8(t, gen_f32x8::from_array_t(t, values)).to_array());
tf_entry!(#[cfg(feature = "transfer")] x8, v3, X64V3Token; fn linear_to_pq_slice_v3(values: &mut [f32]) => |t| crate::tf::pq::linear_to_pq_slice_x8(t, values));
tf_entry!(#[cfg(feature = "transfer")] x8, v3, X64V3Token; fn hlg_to_linear_v3(values: [f32; 8]) -> [f32; 8] => |t| crate::tf::hlg::hlg_to_linear_x8(t, gen_f32x8::from_array_t(t, values)).to_array());
tf_entry!(#[cfg(feature = "transfer")] x8, v3, X64V3Token; fn hlg_to_linear_slice_v3(values: &mut [f32]) => |t| crate::tf::hlg::hlg_to_linear_slice_x8(t, values));
tf_entry!(#[cfg(feature = "transfer")] x8, v3, X64V3Token; fn linear_to_hlg_v3(values: [f32; 8]) -> [f32; 8] => |t| crate::tf::hlg::linear_to_hlg_x8(t, gen_f32x8::from_array_t(t, values)).to_array());
tf_entry!(#[cfg(feature = "transfer")] x8, v3, X64V3Token; fn linear_to_hlg_slice_v3(values: &mut [f32]) => |t| crate::tf::hlg::linear_to_hlg_slice_x8(t, values));

#[inline(always)]
fn srgb_u16_to_linear_impl<T: F32x8Convert>(token: T, srgb: [u16; 8]) -> [f32; 8] {
    let mut f = [0.0f32; 8];
    for i in 0..8 {
        f[i] = srgb[i] as f32;
    }
    let v = gen_f32x8::from_array_t(token, f) * gen_f32x8::splat_t(token, 1.0 / 65535.0);
    f8::srgb_to_linear_vector_cfg::<_, { crate::kernels::float::cfg::SRGB_UNIT_NONNEG }>(token, v)
        .to_array()
}

#[inline(always)]
fn linear_to_srgb_u16_impl<T: F32x8Convert>(token: T, linear: [f32; 8]) -> [u16; 8] {
    const TRUNC: u32 = magetypes::numerics::IntConvert::new()
        .trunc()
        .in_range()
        .bits();
    let v = gen_f32x8::from_array_t(token, linear);
    let srgb = f8::linear_to_srgb_vector(token, v);
    let scaled = srgb.mla(
        gen_f32x8::splat_t(token, 65535.0),
        gen_f32x8::splat_t(token, 0.5),
    );
    let idx = scaled.to_i32_with::<TRUNC>().to_array();
    idx.map(|x| x as u16)
}

tf_entry!(x8, v3, X64V3Token; fn srgb_u8_to_linear_v3(values: [u8; 8]) -> [f32; 8] => |_t| {
    crate::scalar::srgb_u8_to_linear_x8(values)
});

tf_entry!(x8, v3, X64V3Token; fn srgb_u8_to_linear_slice_v3(input: &[u8], output: &mut [f32]) => |_t| {
    crate::simd::srgb_u8_to_linear_slice(input, output);
});

tf_entry!(x8, v3, X64V3Token; fn linear_to_srgb_u8_v3(values: [f32; 8]) -> [u8; 8] => |t| {
    const TRUNC: u32 = magetypes::numerics::IntConvert::new()
        .trunc()
        .in_range()
        .bits();
    let v = magetypes::simd::f32x8::from_array_t(t, values);
    let zero = magetypes::simd::f32x8::zero_t(t);
    let one = magetypes::simd::f32x8::splat_t(t, 1.0);
    let clamped = crate::tf::polynomial::floor_zero!(v, zero).min_fast(one);
    let scaled = clamped * magetypes::simd::f32x8::splat_t(t, 4095.0)
        + magetypes::simd::f32x8::splat_t(t, 0.5);
    let idx = (scaled.to_i32_with::<TRUNC>()
        & magetypes::simd::i32x8::splat_t(t, 0xFFF))
        .to_array();
    let lut = crate::const_luts::linear_to_srgb_u8();
    idx.map(|i| lut[i as u32 as usize])
});

tf_entry!(x8, v3, X64V3Token; fn linear_to_srgb_u8_slice_v3(input: &[f32], output: &mut [u8]) => |_t| {
    assert_eq!(input.len(), output.len());
    let (in_chunks, in_remainder) = input.as_chunks::<8>();
    let (out_chunks, out_remainder) = output.as_chunks_mut::<8>();
    for (inp, out) in in_chunks.iter().zip(out_chunks.iter_mut()) {
        *out = linear_to_srgb_u8_v3(*inp);
    }
    for (inp, out) in in_remainder.iter().zip(out_remainder.iter_mut()) {
        *out = crate::scalar::linear_to_srgb_u8(*inp);
    }
});

tf_entry!(x8, v3, X64V3Token; fn srgb_u16_to_linear_v3(values: [u16; 8]) -> [f32; 8] => |t| {
    srgb_u16_to_linear_impl(t, values)
});

tf_entry!(x8, v3, X64V3Token; fn linear_to_srgb_u16_v3(values: [f32; 8]) -> [u16; 8] => |t| {
    linear_to_srgb_u16_impl(t, values)
});

/// Scalar fallback entry point for 8-lane u16 sRGB to linear (`[u16; 8]`).
#[inline]
pub fn srgb_u16_to_linear_scalar(values: [u16; 8]) -> [f32; 8] {
    srgb_u16_to_linear_impl(ScalarToken, values)
}

/// Scalar fallback entry point for 8-lane linear to u16 sRGB (`[f32; 8]`).
#[inline]
pub fn linear_to_srgb_u16_scalar(values: [f32; 8]) -> [u16; 8] {
    linear_to_srgb_u16_impl(ScalarToken, values)
}
