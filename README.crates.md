<!-- GENERATED FROM README.md by zenutils gen-readme-crates.sh — DO NOT EDIT. -->

# linear-srgb

Convert sRGB samples to linear light for operations like resizing and blending,
then encode them for display. `linear-srgb` provides scalar and SIMD slice
conversions, integer lookup paths, and RGBA operations that preserve alpha.
It is written in safe Rust and supports `no_std`.

## Quick start

```toml
[dependencies]
linear-srgb = "0.6.15"
```

```rust
use linear_srgb::default::{linear_to_srgb_slice, srgb_to_linear_slice};

let mut samples = [0.0, 0.5, 1.0];
srgb_to_linear_slice(&mut samples);
assert!((samples[1] - 0.214).abs() < 0.001);

linear_to_srgb_slice(&mut samples);
assert!((samples[1] - 0.5).abs() < 0.001);
```

For interleaved RGBA, use `srgb_to_linear_rgba_slice` or
`linear_to_srgb_rgba_slice`. Both leave alpha and incomplete trailing
pixels unchanged. Use an
`*_extended_*` function to keep negative and above-white values.

Enable `features = ["transfer"]` for BT.709, PQ, and HLG.
`linear_srgb::precise::pq_to_linear_precise_slice(&mut samples)` decodes
normalized PQ values to linear light, where 1.0 represents 10,000 nits. For
integer PQ encoding, use `default::linear_to_pq_u16*` (fast SIMD slices and
single-pass RGBA with `0/65,536` roundtrip) or `precise::linear_to_pq_{u8,u16}`
(exact `f64` ST 2084 tie-breaking). The
`precise-portable` feature requests the native fused rounding policy on WASM.

Version 0.6.13 deprecates `tokens`, `tf`, and the legacy compatibility
features ahead of removal in the next breaking release. CPU-feature callers
can migrate x4 and x8 calls to `target_features`. The public `tokens::x16`
API has no direct replacement. Dispatched slices still use AVX-512 on
supported CPUs.

The [changelog](https://github.com/imazen/linear-srgb/blob/main/CHANGELOG.md)
lists replacements for deprecated lookup and transfer APIs.

- [Default conversions](https://docs.rs/linear-srgb/latest/linear_srgb/default/)
- [Higher-precision conversions](https://docs.rs/linear-srgb/latest/linear_srgb/precise/)
- [Precision and rounding](https://github.com/imazen/linear-srgb/blob/main/docs/precision.md)
- [CPU-feature APIs and migration](https://github.com/imazen/linear-srgb/blob/main/docs/SIMD_TRANSITION.md)

## License

MIT OR Apache-2.0

## AI-Generated Code Notice

Developed with AI coding assistance. Review critical paths for your use case.
