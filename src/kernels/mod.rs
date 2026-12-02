//! Private numerical kernels shared by target-feature entry points and runtime dispatch.
pub(crate) mod float;

#[cold]
#[inline(never)]
pub(crate) fn finish_tail_cold<C: Copy, const N: usize>(
    remainder: &mut [f32],
    ctx: C,
    convert: fn(C, [f32; N]) -> [f32; N],
) {
    const { assert!(N.is_power_of_two()) };
    let n = remainder.len() & (N - 1);
    let rem = &mut remainder[..n];
    let mut block = [0.0; N];
    block[..n].copy_from_slice(rem);
    let converted = convert(ctx, block);
    rem.copy_from_slice(&converted[..n]);
}

/// Closure-free slice loop macro so the loop body stays directly inside the
/// enclosing `#[target_feature]` / `#[arcane]` / `#[attune]` function (Rust
/// closures do not inherit caller `#[target_feature]`, e.g. `evex512` on V4).
///
/// The `< N` remainder block is outlined into `finish_tail_cold` so the hot
/// function contains only a single copy of the SIMD loop body and no stack
/// tail buffer.
macro_rules! map_slice_inline {
    ($values:expr, $width:literal, $ctx:expr, |$chunk:ident| $body:expr, $tail_fn:expr) => {{
        let (chunks, remainder) = ($values).as_chunks_mut::<$width>();
        for slot in chunks {
            let $chunk: [f32; $width] = *slot;
            *slot = $body;
        }
        if !remainder.is_empty() {
            $crate::kernels::finish_tail_cold(remainder, $ctx, $tail_fn);
        }
    }};
}
pub(crate) use map_slice_inline;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline(never)]
pub(crate) fn finish_rgba_tail_cold<C: Copy>(
    remainder: &mut [f32],
    ctx: C,
    convert: fn(C, &mut [f32; 16]),
) {
    let n = remainder.len() & 12;
    let rem = &mut remainder[..n];
    let mut block = [0.0; 16];
    block[..n].copy_from_slice(rem);
    convert(ctx, &mut block);
    rem.copy_from_slice(&block[..n]);
}

/// Closure-free 16-lane RGBA slice loop macro (preserves caller `#[target_feature]`).
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! map_rgba_slice_inline {
    ($values:expr, $ctx:expr, |$chunk:ident| $body:block, $tail_fn:expr) => {{
        let (chunks, remainder) = ($values).as_chunks_mut::<16>();
        for $chunk in chunks {
            $body
        }
        let remainder = remainder.as_chunks_mut::<4>().0.as_flattened_mut();
        if !remainder.is_empty() {
            $crate::kernels::finish_rgba_tail_cold(remainder, $ctx, $tail_fn);
        }
    }};
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) use map_rgba_slice_inline;

#[cold]
#[inline(never)]
pub(crate) fn slow_chunk_cold<C: Copy, const N: usize>(
    chunk: [f32; N],
    ctx: C,
    slow: fn(C, [f32; N]) -> [f32; N],
) -> [f32; N] {
    slow(ctx, chunk)
}

/// Closure-free call-free SIMD slice fast-path macro with cold `fn` pointer
/// fallback when any single chunk contains an exceptional (`NaN` / out-of-fit)
/// lane or a `< N` trailing remainder. Patches only the failing chunk and
/// continues the fast SIMD loop for the rest of the slice.
macro_rules! map_slice_try_inline {
    ($values:expr, $width:literal, $ctx:expr, |$chunk:ident| $fast:expr, $slow_fn:expr) => {{
        let (chunks, remainder) = ($values).as_chunks_mut::<$width>();
        for slot in chunks {
            let $chunk: [f32; $width] = *slot;
            *slot = match $fast {
                Some(converted) => converted,
                None => $crate::kernels::slow_chunk_cold($chunk, $ctx, $slow_fn),
            };
        }
        if !remainder.is_empty() {
            $crate::kernels::finish_tail_cold(remainder, $ctx, $slow_fn);
        }
    }};
}
pub(crate) use map_slice_try_inline;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[cold]
#[inline(never)]
pub(crate) fn slow_rgba_chunk_cold<C: Copy>(
    chunk: &mut [f32; 16],
    ctx: C,
    slow: fn(C, &mut [f32; 16]),
) {
    slow(ctx, chunk);
}

/// Closure-free RGBA slice fast-path macro with cold `fn` pointer fallback.
/// Patches only the failing 16-float chunk and continues the fast SIMD loop.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! map_rgba_slice_try_inline {
    ($values:expr, $ctx:expr, |$chunk:ident| $fast:expr, $slow_fn:expr) => {{
        let (chunks, remainder) = ($values).as_chunks_mut::<16>();
        let remainder = remainder.as_chunks_mut::<4>().0.as_flattened_mut();
        for slot in chunks {
            let ok = {
                let $chunk = &mut *slot;
                $fast
            };
            if !ok {
                $crate::kernels::slow_rgba_chunk_cold(slot, $ctx, $slow_fn);
            }
        }
        if !remainder.is_empty() {
            $crate::kernels::finish_rgba_tail_cold(remainder, $ctx, $slow_fn);
        }
    }};
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) use map_rgba_slice_try_inline;
