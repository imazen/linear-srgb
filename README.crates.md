<!-- GENERATED FROM README.md by zenutils gen-readme-crates.sh — DO NOT EDIT. -->

# <img src="https://raw.githubusercontent.com/imazen/linear-srgb/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> linear-srgb


<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/linear-srgb-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/linear-srgb-light.svg">
    <img alt="Imazen-Supported linear-srgb spec plate" src="https://www.imazen.io/badges/linear-srgb.svg">
  </picture>
</a>

Fast, `#![forbid(unsafe_code)]`, `no_std` transfer functions between
display-encoded and linear light: **sRGB** (clamped & extended/scRGB),
**custom gamma**, and — behind `transfer` — **BT.709, PQ (ST 2084), and HLG**.

## Quick start

```toml
[dependencies]
linear-srgb = "0.7"
```

```rust
use linear_srgb::default::{linear_to_srgb_slice, srgb_to_linear_slice};

let mut samples = [0.0, 0.5, 1.0];
srgb_to_linear_slice(&mut samples);
assert!((samples[1] - 0.214).abs() < 0.001);

linear_to_srgb_slice(&mut samples);
assert!((samples[1] - 0.5).abs() < 0.001);
```

## What's included

| Scope | Feature | Coverage |
|---|---|---|
| **sRGB** (`default`) | default | `f32`, `u8`, `u16` scalar & slice; alpha-preserving RGBA; fused premul/unpremul RGBA; extended/scRGB |
| **Custom gamma** (`default`) | default | Pure power `x^γ` (`gamma_to_linear*`, `linear_to_gamma*`) scalar, slice, and alpha-preserving RGBA |
| **HDR & broadcast** (`default`, `precise`) | `transfer` | BT.709, PQ (ST 2084, 1.0 = 10,000 nits, incl. fast SIMD `u16`/RGBA & exact `f64` `u8`/`u16`), HLG |
| **Reference & legacy** (`precise`, `iec`) | default / `iec` | Exact `f32`/`f64` formulas (`precise::*`); textbook IEC 61966-2-1 constants (`iec::*`) |
| **Custom LUTs** (`lut`) | default | `LinearizationTable<N>` and `EncodingTable<N>` for arbitrary bit depths |
| **Caller SIMD** (`target_features`) | default / `transfer` | Token-free `x4`/`x8` array & slice entry points for `#[target_feature]` / `#[arcane]` callers |

Dispatched slices in `default` automatically select AVX-512 (16-lane),
AVX2+FMA (8-lane), NEON, WASM SIMD128 (4-lane), or scalar, with bit-exact
scalar/slice parity on native targets. Enable `precise-portable` to enforce
the native fused rounding policy on WASM.

The [changelog](https://github.com/imazen/linear-srgb/blob/main/CHANGELOG.md)
lists all 0.7 breaking changes and migration paths from 0.6.

- [Default conversions](https://docs.rs/linear-srgb/latest/linear_srgb/default/)
- [Higher-precision conversions](https://docs.rs/linear-srgb/latest/linear_srgb/precise/)
- [Precision and rounding](https://github.com/imazen/linear-srgb/blob/main/docs/precision.md)
- [CPU-feature APIs and migration](https://github.com/imazen/linear-srgb/blob/main/docs/SIMD_TRANSITION.md)

## License & Support
MIT OR Apache-2.0

## AI-Generated Code Notice

Developed with AI coding assistance. Review critical paths for your use case.
