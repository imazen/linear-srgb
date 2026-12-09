# linear-srgb [![CI](https://img.shields.io/github/actions/workflow/status/imazen/linear-srgb/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/linear-srgb/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/linear-srgb?style=flat-square)](https://crates.io/crates/linear-srgb) [![lib.rs](https://img.shields.io/crates/v/linear-srgb?style=flat-square&label=lib.rs&color=blue)](https://lib.rs/crates/linear-srgb) [![docs.rs](https://img.shields.io/docsrs/linear-srgb?style=flat-square)](https://docs.rs/linear-srgb) [![MSRV](https://img.shields.io/badge/MSRV-1.89-blue?style=flat-square)](https://doc.rust-lang.org/cargo/reference/manifest.html#the-rust-version-field) [![license](https://img.shields.io/crates/l/linear-srgb?style=flat-square)](#license) [![codecov](https://img.shields.io/codecov/c/github/imazen/linear-srgb?style=flat-square)](https://codecov.io/gh/imazen/linear-srgb)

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

## License

MIT OR Apache-2.0

## AI-Generated Code Notice

Developed with AI coding assistance. Review critical paths for your use case.
