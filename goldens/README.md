# Numerical goldens

These fixtures capture the reviewed 0.6.13 library from revision
[`70dcb103`](https://github.com/imazen/linear-srgb/commit/70dcb1031b2b0624c7aad211c53a71514e98ae22).
The standalone, unpublished harness calls the library's public APIs and
pins its dependencies in its own lockfile. Cargo excludes it from the crate.

The capture uses Rust 1.99.1 (`58cf8f9c3`), archmage and magetypes 0.9.33,
magemath 0.1.1, and libm 0.2.16. WASM uses Wasmtime 49.0.2 with `+simd128`.
Linux x86-64 was captured with and without AVX-512 dispatch. The ordinary
fixtures matched exactly in both configurations. The explicit V4 token
fixture requires AVX-512. The Linux ARM64 capture was checked against
the native CI results.

Compared with the previous fixtures, 522 x86-64, 444 ARM64, 459 strict WASM
default, and 444 strict WASM `precise-portable` hashes changed. The optional
x16 V4 token fixture changed 81 additional hashes. Integer fixtures and all
256 explicit u8 decode outputs matched.

An x86-64 check of 65,536 normalized inputs found identical sRGB decode
outputs for both slice decoders versus 0.6.12 and the previous main.
Changed edge cases include choosing the linear branch at the continuous
junction, mapping clamped NaN to black, preserving negative zero for
extended sRGB, and using the reference formula beyond the extended fit.
For example, extended decode of 64 changes from 13,465.002 to 19,050.709.
Plain and RGBA paths produced identical RGB bits across that grid and
27 explicit edge inputs. Single-lane slices agreed with full vectors.

The [pre-merge PR #30 comparison](PR30.md) preserves the output history
from the original fixtures at `c5b83e3e`.

The clamped single-value `default::srgb_to_linear` and
`default::linear_to_srgb` fixture rows now use the already frozen hashes from
their corresponding slice grids. All other rows retain their 0.6.13 hashes.

In 0.7.1, retired 0.6 compatibility rows (`lut/linear_to_srgb`,
`gamma_to_linear_premultiply/*`, `unpremultiply_linear_to_gamma/*`,
`linear_to_srgb_u16_fast`, `linear_to_srgb_u16_slice_fast`,
`linear_to_srgb_u16_rgba_slice_fast`, `tokens::x16`, and `tf_srgb_*` aliases)
were removed, and `tokens.txt` was renamed to `target_features.txt` calling
`linear_srgb::target_features::{x4,x8}` directly. Every retained row matched
its frozen 0.6.14 hashes bit-for-bit across `x86_64` (with and without AVX-512),
Linux `aarch64`, `wasm32-default`, and `wasm32-precise`.

## Continuous sRGB byte rounding

The change from a uniform 12-bit index to exact u8 rounding updates 56
chunk hashes per profile. Only the scalar, plain slice, straight RGBA and
unpremultiplying RGBA u8 encoders change. All other rows, including the
complete decode table, retain the previous hashes.

The expected words were computed independently from the forward f64
formula on the frozen inputs, using f32 reciprocal then multiply for
visible premultiplied pixels and linear f64 scaling for alpha. The
`u8_reference` test checks the fixture rows directly against that formula.
See [precision](../docs/precision.md) for the exhaustive comparison.

## Stored data and coverage

Large output arrays are never stored. Each row records a case name, output-word
count and FNV-1a/64 hashes of successive **4,096-word chunks**. Hashes consume
the explicit little-endian bytes of u32 words, so they are independent of host
endianness and Rust's hash implementation. F32 values use their exact output
bits. Finite values and signed zero remain distinct; NaNs are canonicalized to
`0x7fc00000`, matching the existing cross-tier NaN contract.

The exception is `u8_decode.txt`: it stores all **256 inputs' output bits**,
indexed by input byte. No fixture file exceeds 30 KB.

The main input grid contains every `i / 65535.0` for `i = 0..65535`, followed
by 256 deterministic edge inputs. Edges include signed zero, subnormals,
infinities, NaNs, extended values, neighbors of transfer/alpha junctions and
integer-generated bit patterns. Tail rows independently run lengths 0..65
(pixels for RGBA), rotating the edge inputs; each length is prefixed into its
output stream. A failing hash reports the operation and exact word range.

Fixtures cover default scalar rational conversions, scalar transfer functions,
LUT interpolation, dispatched sRGB/extended/gamma/BT.709/PQ/HLG slices,
RGBA preservation and premultiplication, u8/u16 encode/decode, and direct
token arrays. Five gamma exponents are separate cases. The direct calls cover
x4/x8 V3, x4 NEON/SIMD128, and an explicitly selected x16 V4 mode.

These are drift detectors for the captured behavior, not an assertion that
every output is mathematically correct. Platform `precise`/IEC `powf` APIs,
experimental alternatives, no-std builds and relaxed-SIMD engines are outside
this fixture set. Existing accuracy, parity, monotonicity and row tests remain
necessary. Native profiles were captured on Linux; other OS math backends are
not silently assigned a Linux baseline.

## Portability limits

The hash encoding is portable across ISAs, but the test selects an independent
golden profile for each ISA/arithmetic policy. Passing those checks detects
drift within a profile; it does **not** enforce cross-ISA output equality.

Comparing the current fixtures, normalizing only corresponding x4 token
function suffixes and excluding x86-only x8/x16 APIs:

| Compared with x86-64 | Regular-grid streams identical | Changed edge chunks | Changed tail streams |
| --- | --- | --- | --- |
| ARM64 | 83/83 | 0 | 0 |
| Strict WASM precise-portable | 83/83 | 0 | 0 |
| Strict WASM default | 10/83 | 70 | 42 |

The regular-grid comparison covers the first 65,536 outputs of each common
grid stream, excluding the appended 256 edge inputs and the separate tail
streams. All 256 explicit u8 decode outputs match across these profiles.
Default WASM also differs in the u16 encode and decode grid cases. These counts cover the operations and inputs in the fixtures.

Run `just numerical-goldens-portability` to reproduce this comparison. It
only reads the committed captures and does not bless their differences or
change expected values. Relaxed-SIMD and non-Linux native math backends remain
outside the captured profiles.

## Running and reviewing changes

```sh
rustup toolchain install 1.99.1 --profile minimal --component clippy,rustfmt
rustup target add --toolchain 1.99.1 wasm32-wasip1
just numerical-goldens-check
just numerical-goldens-wasm
just numerical-goldens-wasm precise-portable
just numerical-goldens-v4 # requires AVX-512; unavailable hardware is an error
```

CI independently checks Linux x86-64, Linux ARM64, strict WASM default and
strict WASM precise-portable. Native checks also run without AVX-512 enabled.
The explicit V4 mode was checked using a prebuilt test binary on AVX-512
hardware; GitHub's ordinary runners are not required to provide AVX-512.
Mutation tests verify detection of a one-bit change in the final partial
chunk, signed-zero changes, and missing/extra/truncated cases. Missing fixture
files fail compilation through `include_str!`; no test blesses or skips them.

For an authorized future baseline change, capture candidates into a **new**
directory and review the changed cases before copying anything into fixtures:

```sh
just numerical-goldens-capture "$HOME/tmp/new-golden-candidates"
```

The capture tool refuses an existing output directory. Dependency updates use
the standalone lock: `cargo update --manifest-path goldens/Cargo.toml`.
Updating a compiler, dependency or expected output requires reviewing the
resulting drift; normal checks never write fixture files.
