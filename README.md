# <img src="https://raw.githubusercontent.com/imazen/linear-srgb/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> linear-srgb

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/linear-srgb/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/linear-srgb/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/linear-srgb?style=flat-square)](https://crates.io/crates/linear-srgb)
[![docs.rs](https://img.shields.io/docsrs/linear-srgb/latest?style=flat-square)](https://docs.rs/linear-srgb/latest/linear_srgb/)
[![deps.rs](https://deps.rs/crate/linear-srgb/latest/status.svg?style=flat-square)](https://deps.rs/crate/linear-srgb)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/linear-srgb/blob/main/Cargo.toml)
[![codecov](https://img.shields.io/codecov/c/github/imazen/linear-srgb/main?style=flat-square)](https://codecov.io/gh/imazen/linear-srgb)
[![crates.io dependents](https://img.shields.io/crates/dependents/linear-srgb?style=flat-square)](https://crates.io/crates/linear-srgb/reverse_dependencies)
[![crates.io downloads](https://img.shields.io/crates/d/linear-srgb?style=flat-square)](https://crates.io/crates/linear-srgb)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/linear-srgb-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/linear-srgb-light.svg">
    <img alt="Imazen-Supported linear-srgb spec plate" src="https://www.imazen.io/badges/linear-srgb.svg">
  </picture>
</a>

Convert sRGB samples to linear light for operations like resizing and blending,
then encode them for display. `linear-srgb` provides scalar and SIMD slice
conversions, integer lookup paths, and RGBA operations that preserve alpha.
It is written in safe Rust and supports `no_std`.

## Quick start

```toml
[dependencies]
linear-srgb = "0.6.14"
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
normalized PQ values to linear light, where 1.0 represents 10,000 nits. The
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

## License & Support
**Imazen-Supported:** Tier 1 — Core Production · **API (Semver):** Settled

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

MIT OR Apache-2.0

## AI-Generated Code Notice

Developed with AI coding assistance. Review critical paths for your use case.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · **linear-srgb** · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
