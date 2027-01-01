# Changelog

## [Unreleased]

### Numerical fixes

- Linear-to-sRGB byte encoding now rounds directly to the nearest code on
  the continuous curve. The 4 KiB table preserves transitions near black
  that the previous 12-bit linear grid missed. RGB bytes can change by one
  in `linear_to_srgb_u8`, its slice and RGBA variants, the fused
  unpremultiply encoder and the x8 target-feature entry points. Review
  downstream byte fixtures when upgrading. Alpha rounding is unchanged.

## [0.7.1] - 2026-12-09

Version `0.7.1` ships the breaking 0.7 release (`0.7.0` on crates.io was yanked),
removes the compatibility surfaces deprecated in `0.6.4`, `0.6.13`, and `0.6.14`,
simplifies internal SIMD macros, adapters, and kernels with zero numerical drift
on retained operations, and updates crate docs for the full transfer scope.

### Fixed

- **Bare-metal `x86_64-unknown-none` (`-D warnings`):** Properly cfg-gated
  SIMD-only transfer helpers (`to_u16_trunc` and `*_vec` helpers) so
  soft-float `no_std` builds compile warning-free under all feature
  combinations.

### Breaking changes & migrations

- **Removed `tokens` module** (`tokens::{x4, x8, x16}` and re-exported archmage
  CPU tokens):
  - Replace `tokens::x4::*` and `tokens::x8::*` calls inside a matching
    CPU-feature context with `target_features::x4::*` and
    `target_features::x8::*`, dropping the leading token argument.
  - Import any CPU tokens still needed for your own dispatch directly from
    `archmage`.
  - `tokens::x16` has no public replacement; use `default::*` for dispatched
    slices (`avx512` remains enabled by default and continues to dispatch
    internal 16-lane kernels on AVX-512 CPUs).
- **Removed deprecated `tf` compatibility module:**
  - Replace `linear_srgb::tf::*` calls with `linear_srgb::default::*` (keep
    `features = ["transfer"]` enabled for BT.709, PQ, and HLG).
  - Replace `tf::pq_to_linear_precise_slice` / `tf::linear_to_pq_precise_slice`
    (and the deprecated `default::*` aliases) with `linear_srgb::precise::*`.
- **Removed Cargo features `alt` and `unsafe_simd`:**
  - Delete `unsafe_simd` (a no-op since 0.6.2) and `alt` (experimental
    benchmark module) from `Cargo.toml`.
- **Made `u16_lut` private:**
  - Use the `u16` conversion functions in `linear_srgb::default`.
- **Removed deprecated `target_features` and `default` aliases:**
  - Drop the `tf_` prefix on `target_features::{x4,x8}::tf_srgb_to_linear_*`
    and `tf_linear_to_srgb_*` (use `srgb_to_linear_*` / `linear_to_srgb_*`).
  - Replace `default::linear_to_srgb_u16_fast`,
    `default::linear_to_srgb_u16_slice_fast`, and
    `default::linear_to_srgb_u16_rgba_slice_fast` with
    `default::linear_to_srgb_u16`, `default::linear_to_srgb_u16_slice`, and
    `default::linear_to_srgb_u16_rgba_slice` (exact polynomial encoding without
    the 128 KB lazy sqrt-indexed table, and faster on SIMD slices).
  - Replace `default::gamma_to_linear_premultiply_rgba_slice` and
    `default::unpremultiply_linear_to_gamma_rgba_slice` with sRGB fused helpers
    for sRGB data, or compose custom-gamma conversion with linear-light alpha
    operations separately.
- **Removed deprecated `lut` items:**
  - Replace `lut::SrgbConverter` with `default::*` scalar/slice functions.
  - Replace fixed-size aliases (`LinearTable8`/`10`/`12`/`16`,
    `EncodeTable8`/`12`/`16`) with `LinearizationTable<N>` and
    `EncodingTable<N>` (`N` = `256`, `1024`, `4096`, `65536`).
  - Removed standalone `lut_interp_linear_float` / `lut_interp_linear_u16`
    helpers and embedded 12-bit encode table data.

### Architecture, compile time, and codegen

- Replaced width-stamped kernel macros across `kernels/float.rs`, `tf/bt709.rs`,
  `tf/hlg.rs`, `tf/pq.rs`, `tf/math.rs`, `tf/polynomial.rs`, and `lanes.rs`
  with a crate-private `SimdF32<const N: usize>` trait, unified slice
  dispatchers, and plain generic bodies.
- Removed generated portable `target_features` shims, dead `if cfg!()` branches,
  duplicate scalar/SIMD `magemath` profiles (BT.709 and HLG), and redundant
  per-width wrapper modules; runtime slice dispatch targets each ISA's native
  width directly (`V4 -> x16`, `V3 -> x8`, `NEON`/`WASM128 -> x4`, `Scalar ->
  lanes`), cutting `--release --features transfer` `-j2` build time by 48–62%
  and `.rlib` size by 45–52% across x86_64, aarch64, and wasm128 vs `0.6.15`.
- Deduplicated `scalar::SRGB_U8_TO_LINEAR_LUT` to reuse `const_luts::linear_table_8()`.
- Updated `Cargo.toml`, `README.md`, and crate docs to reflect full scope
  (sRGB, custom gamma, BT.709, PQ, and HLG).
- Verified bit-for-bit output identity on all retained numerical golden rows
  across `x86_64` (AVX-512 and AVX2-only), Linux `aarch64`, `wasm32-default`,
  and `wasm32-precise`.

## [0.6.15] - 2026-12-08

Adds fast SIMD and exact `f64`-rounded PQ (ST 2084) integer encoders under
`transfer` and fixes an AArch64 LLVM 22 signalling-NaN clamp miscompilation.

### Added

- **Fast 16-bit PQ integer encoders (`transfer` feature):**
  `default::linear_to_pq_u16`, `default::linear_to_pq_u16_slice`, and
  `default::linear_to_pq_u16_rgba_slice`. Encode normalized linear light
  (`1.0` = 10,000 nits) to full-range `u16` ST 2084 codes via rational
  polynomial with exact `0/65,536` roundtrip against `pq_to_linear*`,
  scalar/slice bit parity, and single-pass SIMD RGBA linear alpha
  quantization.
- **Exact `f64`-rounded PQ integer scalars (`transfer` feature):**
  `precise::linear_to_pq_u8` and `precise::linear_to_pq_u16`. Match direct
  `f64` ST 2084 evaluation with single nearest-integer rounding (ties upward)
  across every `f32` input, using the fast rational polynomial outside a
  proven error guard band around half-steps and falling back to `f64` ST 2084
  powers only inside the guard band and dark toe (`< 1e-7`).

### Fixed

- **AArch64 LLVM 22 (`rustc 1.96.0`) signalling-NaN clamp (#42):** Rewrote
  AArch64 NEON `[0, 1]` and `[lo, hi]` clamps (`clamp_zero_one`,
  `clamp_non_nan_bounds`, and HLG `floor_zero_int`) so LLVM 22 cannot fold
  them into `fmaxnm` (which quiets sNaNs to qNaN instead of clamping to the
  bound). Keeps a 3-cycle NEON critical path (`fminnm` ‖ `fcmgt` → `and`) and
  preserves zero diffs on all x86, ARM64, and WASM numerical goldens.

## [0.6.14] - 2026-12-02

Caller-written scalar sRGB tails now agree bit for bit with the corresponding
clamped slices. Extended sRGB also uses a shared power implementation across
CPU tiers.

### Numerical changes

- `default::srgb_to_linear` and `default::linear_to_srgb` now return the same
  clamped f32 bits as their slice counterparts, so caller-written scalar tails
  match the vectorized body. They use one-lane f32 evaluation with hardware
  FMA on supported native CPUs. Some single-value results change by a few
  ULPs and inherit the slice polynomial's small reversals at adjacent inputs.

- Extended sRGB slices, CPU-feature functions, and `precise` f32 functions
  now use the same portable Magemath power calculation above magnitude 8
  for decode and 64 for encode, including RGBA. Callers can see
  small rounding changes where platform `powf` previously differed. Bounded
  inputs use fixed-exponent Highp profiles with inline hardware FMA in
  supported x86 slice tiers. Very large inputs retain full-domain handling
  for infinity and decode overflow.

### Deprecations

- Use the scalar and slice functions in `default` in place of `SrgbConverter`.
  Its F32 encoder interpolates a lookup table, so switching to
  `default::linear_to_srgb` can change the result bits.
- Use `LinearizationTable<N>` and `EncodingTable<N>` in place of the
  fixed-size aliases. The corresponding entry counts are 256, 1,024, 4,096,
  and 65,536. The standalone LUT interpolation helpers are also deprecated.
  Callers that need the same interpolation can keep it alongside their tables.
- Use `default::linear_to_srgb_u16_slice` in place of
  `default::linear_to_srgb_u16_slice_fast`. The ordinary slice encoder evaluates
  the curve directly and can round to a different U16 code.
- Use `precise::{pq_to_linear_precise_slice, linear_to_pq_precise_slice}`
  in place of the aliases in `default`. Remove the `tf_` prefix from the
  corresponding `target_features` sRGB names. Both name changes retain the
  same numerical results.

### Performance and portability

- PQ slice kernels reuse the polynomial result when an outlier needs the
  reference formula. The near-black correction still uses that formula.
- AVX2 custom-gamma slices use full stores for finite blocks and preserve
  NaN payloads in a separate path.
- Clamped RGBA tails run in the active x86 SIMD tier. Soft-float x86-64
  builds use the portable path.
- Extended sRGB keeps inline FMA on supported x86 tiers. Benchmarks include
  plain and RGBA rows on Ryzen and Apple silicon, with sparse and dense
  out-of-range samples. See the [extended sRGB measurements](benchmarks/README.md#extended-srgb-before-and-after).

## [0.6.13] - 2026-12-02

This release improves near-black PQ conversion and makes slice results
independent of where a sample lands in a SIMD block. It adds four
alpha-preserving RGBA slice functions. Existing callers of
`linear_srgb::default` and `linear_srgb::precise` can keep their imports.
If you compare output bits or hashes, review the numerical changes below.

### Deprecations and migration

Legacy APIs remain available in 0.6.13. Their removal is planned for the
next breaking release.

- **`tokens`** is deprecated in full, including `x4`, `x8`, `x16`, and
  the re-exported CPU tokens. In a matching CPU-feature function, switch
  `tokens::x4` and `tokens::x8` calls to the same names in
  `target_features::x4` and `target_features::x8` and drop the token argument.
  Import any tokens still needed by your own dispatch from `archmage`.
- **`tokens::x16`** has no direct public replacement. Use `default` for
  dispatched slices. The `avx512` feature stays enabled by default in 0.6.13
  and continues to select the internal 16-lane kernels on supported CPUs.
  See the [CPU-feature calling convention](docs/SIMD_TRANSITION.md#calling-convention).
- **`tf`** calls move to `default`. The reference PQ slices are also in
  `precise`. Continue enabling `transfer` for BT.709, PQ, and HLG.
- **Cargo features `unsafe_simd` and `alt`** warn when enabled. Remove
  `unsafe_simd`, which has been a no-op since 0.6.2, and drop `alt` with
  its experimental benchmark APIs. The hidden `u16_lut` module will become
  private. Use the u16 conversion functions in `default`.
- **Custom-gamma fused RGBA operations** were deprecated in 0.6.4 and are
  now scheduled for removal. Replace `gamma_to_linear_premultiply_rgba_slice`
  and `unpremultiply_linear_to_gamma_rgba_slice` with the sRGB fused operations
  for sRGB data. For custom gamma, perform the gamma conversion and alpha
  operation separately, with premultiplication and unpremultiplication in
  linear light.

### Added

- **Alpha-preserving RGBA slices in `default`.**
  `srgb_to_linear_extended_rgba_slice` and
  `linear_to_srgb_extended_rgba_slice` keep negative and above-white RGB.
  `gamma_to_linear_rgba_slice` and `linear_to_gamma_rgba_slice` apply custom
  gamma to RGB. All four leave alpha and incomplete trailing pixels untouched.
- **Reference ST 2084 slices.** With `transfer`, use
  `precise::pq_to_linear_precise_slice` or `precise::linear_to_pq_precise_slice`.
  Both are also exported by `default`. They use f64 intermediates, clip
  inputs to the unit interval, propagate NaNs, and preserve exact black
  and white endpoints. Linear 1.0 represents 10,000 nits.
- **`precise-portable`** opts into native-style single-rounding arithmetic
  on WASM. It can cost throughput when fusion must be emulated. Default
  WASM uses separate operations on strict SIMD and follows the engine's
  rounding on relaxed SIMD. See the [precision contracts](docs/precision.md).

### Numerical fixes

- **PQ near black.** SIMD decode uses the reference formula in the dark
  interval and preserves NaNs. The encode formula covers positive linear
  values below `1e-7`, where the small rational fit takes over. In the
  5,242,880-point precision study, the sampled maximum absolute error of
  PQ slice decode fell from 369.129 to 0.331441 normalized u16 code units.
  See the [precision measurements](benchmarks/precision_f32_2026-11-05.md).
- **Consistent slice arithmetic.** Partial vectors follow the same transfer
  arithmetic as full vectors, including token-taking slice calls. HDR RGBA
  RGB uses the plain slice kernels. u16 decode tails and RGBA u16 encode
  share arithmetic with their corresponding plain slice paths. Expect
  changes in trailing f32 samples, scalar-tier results, and some u16 RGBA
  samples compared with 0.6.12.
- **sRGB and HDR boundaries.** Clamped sRGB maps white and above to exactly
  1.0 across widths. Extended sRGB preserves signed zero and uses the
  analytic curve outside its fitted range. HLG encode and BT.709 decode
  avoid downward steps at their branch junctions.
- **Rounding.** Float LUT interpolation uses a fused expression starting
  from the lower endpoint to preserve precision near black. RGBA alpha
  quantization widens before scaling to avoid double rounding. The optional
  `iec` module uses the published 0.0031308 encode cutoff and inclusive
  junction comparisons, maps NaNs to zero, and canonicalizes negative zero.
  See the [rounding and edge behavior](docs/precision.md#row-and-tier-fixes).

### Performance, build, and verification

- **SIMD kernels.** Shared kernels handle x4, x8, and internal x16 paths.
  Other changes keep float RGBA in registers, simplify integer LUT and
  alpha quantization, reduce work in PQ polynomial evaluation, and outline
  partial tails. AVX-512 slice dispatch uses the V4 tier.
- **Near-black PQ costs more.** The dark-interval correction evaluates
  the reference formula. On a 2,097,152-sample all-dark AVX2 buffer, a
  Ryzen 9 7900X run took roughly 97 ms in either direction, up from
  0.6 ms for decode and 1.0 ms for encode in 0.6.12. These are indicative
  timings from a noisy host and a workload with every value in the
  fallback interval. Typical image cost depends on the share of dark samples.
- **Other throughput changes.** An earlier Ryzen 9 7900X benchmark
  candidate increased large-buffer sRGB RGBA decode from 4.25 to 14.9 GiB/s,
  with plain sRGB roughly flat. HLG encode fell from 14.0 to 12.2 GiB/s,
  BT.709 decode from 9.08 to 8.40 GiB/s, and BT.709 encode from 10.7 to
  9.36 GiB/s. See the [benchmark and codegen report](benchmarks/codegen_and_ablation_2026-11-21.md)
  for the tested revision and strict and relaxed WASM sizes.
- **Build requirements.** `archmage` and `magetypes` now require 0.9.33 or a
  compatible newer version, and shared transcendental code uses `magemath`
  0.1.0. Projects pinning older Archmage or Magetypes versions may need to
  update those pins together. `bytemuck` is a dev dependency. The deprecated
  `alt` feature also builds in `no_std`.
- **Verification and packaging.** Per-target API inventories and expanded
  sources cover x86-64, ARM64, and WASM. Frozen numerical fixtures record
  pre-change results for comparison, including both strict WASM rounding
  policies. Benchmarks, test fixtures, and generated review material stay
  in the source repository. See the [API inventories](docs/public-api/README.md)
  and [numerical fixtures](goldens/README.md).

## [0.6.12] - 2026-04-25

Internally a major refactor of `src/simd.rs` (issue #23) that **does not
change the public API surface in any breaking way** — `cargo semver-checks`
reports 196/196 pass against 0.6.11. The only API diff vs 0.6.11 is
additive: 4 new `pub fn`s in `tokens::x8` (listed below). Plus several
SIMD perf improvements on existing public functions and the polynomial-
coefficient refit that landed between 0.6.10 and 0.6.11 but never made
the changelog.

> **Note on `linear_srgb::tf`:** the module remains `pub` for compatibility
> with 0.6.11 callers that import through it. New code should prefer
> `linear_srgb::default::*` — every scalar function in `tf` is also
> re-exported there with the same name. The `tf` path is documented as a
> backward-compat path; a future major release may make it `pub(crate)`.

### Added

- **Public API surface gate** via `cargo-public-api` snapshots in
  `api-snapshots/` (default + all-features) plus a `cargo semver-checks`
  job in `.github/workflows/api-surface.yml`. Locks the `pub` surface
  so internal refactors cannot introduce unintentional additions or
  removals without an explicit snapshot update (4c743ab).

- **Per-target ASM snapshot CI gate** in `.github/workflows/asm-snapshots.yml`
  + `scripts/dump-asm.sh` + `examples/asm-stub.rs`. Cross-compiles to
  `aarch64-unknown-linux-gnu` (NEON) and `wasm32-unknown-unknown`
  (SIMD128), dumps codegen for each public dispatcher via `cargo asm`,
  and `git diff --exit-code`s against committed baselines (6ad5d99, 26e6b09).

- **Cross-tier f32 RGBA consistency tests** (`tests/rgba_premultiply_consistency.rs`).
  Drives each tier permutation via `archmage::testing::for_each_token_permutation`
  and asserts all tiers produce equivalent f32 output within
  architecture-appropriate tolerance (FMA vs separate mul+add accounts
  for ~1 ULP at unit magnitude; bounds calibrated per family). Closes
  the gap where u8 RGBA cross-tier tests existed but f32 RGBA didn't,
  letting sub-LSB f32 drift escape detection (54f4a5c).

- **Tango paired-benchmark regression gate** in `tango/`. Compares the
  local WIP against the published `=0.6.11` crate via `tango-bench`,
  interleaving both versions in the same process for paired statistics.
  Six TF slice dispatchers × four input distributions × three sizes
  (d6ee566, c9f3f83).

- **Alpha-preserving RGBA variants for BT.709 / PQ / HLG slices:**
  `bt709_to_linear_rgba_slice`, `linear_to_bt709_rgba_slice`,
  `pq_to_linear_rgba_slice`, `linear_to_pq_rgba_slice`,
  `hlg_to_linear_rgba_slice`, `linear_to_hlg_rgba_slice`. Applies the TF
  to every RGB lane while leaving alpha bit-identical (9924683).

- **`tokens::x8` u16 polynomial rites** are now `pub`:
  `srgb_u16_to_linear_v3`, `srgb_u16_to_linear_scalar`,
  `linear_to_srgb_u16_v3`, `linear_to_srgb_u16_scalar`. Lets downstream
  pipelines invoke u16↔linear inside their own `#[arcane]` blocks
  without going through the slice dispatcher (4172913, closes #20).
  Closes #18 (HLG regression on small slices).

- **Fitter script `scripts/fit_srgb_fast.py`** committed with the inputs
  used to produce the current rational-polynomial coefficients (degrees,
  domain, weights, restarts). Reproducible from a clean checkout:
  `python scripts/fit_srgb_fast.py` (dcee15d).

### Changed

- **Internal dedup of `src/simd.rs` via archmage 0.9.22 magetypes flags**
  (issue #23). simd.rs went from 4153 → 3472 lines (-681, -16%). Public
  API unchanged.
  - Pattern 3 — `define(f32x16)`: 18 manual
    `type f32x16 = g_f32x16<Token>;` boilerplate sites collapsed into the
    new `define(...)` flag inside the existing `#[magetypes(...)]`
    attributes (41ff430).
  - Pattern 1 — `rite, define`: 8 hand-written `#[rite]` helpers
    (`srgb_to_linear_mt`/`_x16`, `linear_to_srgb_mt`/`_x16`,
    `gamma_to_linear_mt`/`_x16_2x8`, `linear_to_gamma_mt`/`_x16_2x8`)
    collapsed into 4 unified `#[magetypes(rite, define(f32x16), ...)]`
    functions. The `pow_midp` polyfill on `f32x16<X64V4Token>` eliminates
    the `token.v3()` 2×x8 split helpers (b08c1da, eb25e7b cross-arch fix).
  - Pattern 2 — family-level magetypes: 8 dispatcher families collapsed
    from 5 hand-written tier dispatchers each (V3, V4, NEON, WASM, scalar)
    into single `#[magetypes(...)]` bodies. NEON / WASM outer loop changes
    from 4-wide → 16-wide via `f32x16` polyfill = 4× f32x4; same per-pixel
    SIMD ops, expected unrolling difference verified by ASM snapshots
    (4921d01).

- **`linear_to_srgb_u8_slice` / `_rgba` / `linear_to_srgb_u16_slice` / `_rgba`
  now SIMD-dispatched.** Previously scalar loops that serialized on
  `cvtss2si` → LUT load or on the per-pixel polynomial. Now dispatch
  through `incant!` over `[v4, v3, neon, wasm128, scalar]`, evaluating
  the polynomial / LUT index 4/8/16-wide per chunk. On Ryzen 7950X,
  N=10000 elements (1dd6585):
  - `linear_to_srgb_u8_slice`: 10.5µs → 2.9µs (**3.6×**)
  - `linear_to_srgb_u16_slice`: 117µs → 2.3µs (**~51×**)
  - `linear_to_srgb_u8_rgba_slice`: 8.3µs → 3.6µs (**2.3×**)
  - `linear_to_srgb_u16_rgba_slice`: 86µs → 5.6µs (**~15×**)

  u8 paths use the 4096-entry LUT with SIMD-computed indices (bit-exact
  across tiers). u16 paths evaluate the rational polynomial in SIMD then
  quantize — cross-tier output may differ by ±1 u16 LSB at polynomial
  boundaries. Alpha lanes in the RGBA variants remain bit-exact.

- **Base 4/4 scalar rational polynomial coefficients refit** via polyfit
  (Sanathanan-Koerner + Levenberg-Marquardt with Nielsen damping, 8 restarts,
  f32 ULP local search). Exhaustive sweep over all 1.07B f32 values in
  `[0, 1]` (68924c1):
  - `srgb_to_linear` fast: 11 → **8** ULP max (−27%)
  - `linear_to_srgb` fast: 14 → **10** ULP max (−29%)
  - `fast vs precise linear_to_srgb`: 16 → **12** ULP max (−25%)
  - `fast vs precise srgb_to_linear`: 12 → 12 ULP max (unchanged)

- **`archmage` 0.9.19 → 0.9.22 / `magetypes` 0.9.21 → 0.9.22** to access
  the new `magetypes(rite, define(...))` flags used by the issue #23
  refactor (b359ba3).

- **Refactor commits collapsing per-tier slice wrappers via `#[magetypes]`**
  (no behavior change, structural cleanup) — gamma slice tier wrappers
  (e2c7cde), tokens/x4.rs core helpers (0fcfefe), sRGB extended-range
  slice tier wrappers (3e2dfe4), BT.709/PQ/HLG slice tier wrappers
  (029ec14).

### Fixed

- **BT.709 / PQ / HLG slice APIs now SIMD-dispatched.** The public
  `bt709_to_linear_slice`, `linear_to_bt709_slice`, `pq_to_linear_slice`,
  `linear_to_pq_slice`, `hlg_to_linear_slice`, and `linear_to_hlg_slice`
  functions were scalar loops with only `#[autoversion]`, so HDR/video
  callers never reached the AVX-512 / AVX2+FMA / NEON / WASM SIMD128
  rites in `tokens::{x4,x8,x16}` that already existed. They now dispatch
  through `incant!` over `[v4, v3, neon, wasm128, scalar]` like
  `srgb_to_linear_slice`. Closes #10 (61c08d5).

- **Alpha threshold for unpremultiply** moved from a stricter cutoff to
  the spec'd 1/1024 (b3214e9 — actually shipped in 0.6.11 but not noted
  there).

### Tradeoffs (honest)

- **Roundtrip absolute error grew** in a narrow region from the polynomial
  refit: fwd 4.17e-7 → 6.56e-7 (+57%), inverse 1.01e-6 → 1.49e-6 (+47%).
  Still well under 1 u16 step (1.53e-5). No u16 roundtrip regression: 0
  values round-trip to a different u16, same as before.
- **L2S piecewise threshold gap widened** 1 → 3 ULP (under the 4 ULP test
  tolerance, but the margin is narrower).
- **30,273 of 65,536 u16 inputs** produce different f32 linear values vs
  0.6.10. Any caller with baked test-vector hashes will see failures.
  Maximum absolute change: 4.99e-7 (well below u16 LSB).
- **NEON / WASM outer-loop unrolling** changed from 4-wide to 16-wide via
  `f32x16` polyfill. Same per-pixel SIMD instruction sequences; ASM-diff
  CI gate verified equivalence (no `panic_bounds_check`, no scalar fallback,
  same `fmla`/`fmin`/`fmax`/`fcmgt`/`bsl` ops on aarch64; same `f32x4.*`
  on wasm32). Bench verification on aarch64 / wasm32 runtime lives in CI.

## 0.6.10

Also published as 0.7.0 (unnecessarily bumped — no API was broken).

### Fixed

- **`srgb_to_linear_extended` / `linear_to_srgb_extended` now use sign-preserving
  semantics** per CSS Color 4: `sign(v) * f(|v|)`. Previously, negatives passed
  through the linear segment only, giving wrong results for out-of-gamut values
  from 3×3 gamut matrix conversions (e.g., -0.5 mapped to -0.039 instead of
  -0.214). The old behavior was a bug.

### Added

- **`srgb_to_linear_extended_slice` / `linear_to_srgb_extended_slice`** — SIMD
  extended-range conversion for cross-gamut pipelines (P3→sRGB, BT.2020→sRGB).
  Uses 6/6 rational polynomials fitted to wider domains via abs+sign, dispatching
  to AVX2+FMA (8-wide), NEON (4-wide), WASM SIMD128 (4-wide), or scalar.

- **6/6 extended-range polynomial coefficients** in `rational_poly.rs`:
  - S2L fitted to [0, 8]: 8 ULP max in [0,1] via SIMD FMA, u8-safe to 8×, u16-safe to ~4.2×
  - L2S fitted on √x to [0, 64]: 8 ULP max in [0,1], u16-safe across full domain

- Token rites: `srgb_to_linear_extended_v3` / `linear_to_srgb_extended_v3` in
  `tokens::x4` (via `#[magetypes]` generics) and `tokens::x8`.

- `extended_simd_doc_accuracy_claims` test: exhaustive ~1B-value sweep via SIMD
  dispatch, pinning all README/doc accuracy claims to measured values.

### Changed

- `archmage` / `magetypes` updated to 0.9.19.

### Dependencies

- `archmage`: 0.9.15 → 0.9.19
- `magetypes`: 0.9.15 → 0.9.19

## 0.6.9

No public API changes.

### Changed

- **Const LUT tables replaced with binary blobs.** The three embedded lookup
  tables (21 KB total) are now stored as raw little-endian bytes loaded via
  `include_bytes!` + `bytemuck::cast_slice`, replacing 4,581 lines of float/u8
  literals. A `#[repr(C, align(4))]` wrapper guarantees f32 alignment; LLVM
  optimizes the cast to a direct static address load (zero runtime cost,
  verified via `cargo asm`). Bit-exact with the previous const arrays.

### Added

- `compile_error!` on big-endian targets — the binary LUT blobs are
  little-endian and would silently produce wrong values without byte-swapping.
- Three new tests verifying binary blobs match runtime-computed tables
  bit-for-bit.

### Historical AVX-512 plan

This release proposed making AVX-512 opt-in and measured about 175 ms of
additional cold build time with it enabled. See the 0.6.13 upgrade notes for
the current default and the public token API plan.

## 0.6.5

u16 LUT overhaul: zero binary bloat, sqrt-indexed encode, two-tier encode API.

### Breaking (behavioral)

- **`linear_to_srgb_u16()` is now polynomial (was uniform LUT).** Perfect
  roundtrip but ~10× slower than the previous LUT path. Callers who need
  the old speed should switch to `linear_to_srgb_u16_fast()`.
- **u16 LUTs are now lazily initialized** via `OnceLock` instead of compiled
  into the binary. First call to any u16 function pays ~200µs init.

### Added

- **`linear_to_srgb_u16_fast()`** — sqrt-indexed LUT encode. 10× faster than
  polynomial, max ±1 u16 roundtrip error, 94.2% exact. The sqrt indexing
  concentrates resolution where the sRGB curve is steepest (near black).
- **`linear_to_srgb_u16_slice_fast()`**, **`linear_to_srgb_u16_rgba_slice_fast()`**
  — slice variants of the fast encode path.
- Systematic length-variant tests for all public slice functions at 12 element
  counts (1–100) exercising scalar, AVX2, and AVX-512 SIMD boundaries.
- CI: code coverage via `cargo-llvm-cov` → Codecov.
- README: CI, codecov, and MSRV badges.
- Examples: `roundtrip_matrix`, `encode_lut_strategies`, `encode_perf`,
  `lut_init_time`, `u16_roundtrip_audit`.

### Changed

- **Deleted 1.8MB `const_luts_u16.rs`** (70,570 lines). u16 LUTs are now
  generated at runtime via `OnceLock` using SIMD-accelerated slice functions
  in L1-sized chunks. ~200µs init, zero binary bloat, only allocated if u16
  API is called.
- Decode LUT (`srgb_u16_to_linear`) unchanged in behavior — still a direct
  65536-entry lookup, now lazily initialized instead of const.
- `no_std`: u16 functions fall back to rational polynomial (no LUT, no heap).
- Updated all doc comments referencing "const LUT" or "f64 powf".
- Tightened u16 roundtrip test tolerance.

### Accuracy

| Path | vs f64 reference | Roundtrip |
|------|-----------------|-----------|
| `srgb_u16_to_linear` (LUT decode) | ≤12 ULP | exact input |
| `linear_to_srgb_u16` (polynomial) | ≤14 ULP | 100% exact |
| `linear_to_srgb_u16_fast` (sqrt LUT) | ≤14 ULP | 94.2% exact, max ±1 |

### Closed

- **Issue #3**: u16 LUT design resolved — OnceLock lazy init, sqrt-indexed
  encode, no feature gate needed.

## 0.6.4

SIMD premultiply fused into single-pass, PQ/HLG slice operations added.

### Deprecated

- `gamma_to_linear_premultiply_rgba_slice` — use `srgb_to_linear_premultiply_rgba_slice` instead.
- `unpremultiply_linear_to_gamma_rgba_slice` — use `unpremultiply_linear_to_srgb_rgba_slice` instead.

These gamma-based premultiply functions are retained for backward compatibility
but will be removed in a future release.

### Changed

- **`srgb_to_linear_premultiply_rgba_slice` is now truly single-pass SIMD.**
  Previously two passes (sRGB→linear, then premultiply loop). Now fused into
  one memory traversal with dedicated AVX-512 (4 px), AVX2+FMA (2 px), and
  scalar tiers.
- **`unpremultiply_linear_to_srgb_rgba_slice` is now truly single-pass SIMD.**
  Previously unpremultiplied in a scalar loop then called
  `linear_to_srgb_rgba_slice`. Now fused with the same three-tier dispatch.
- All `incant!` dispatch calls now include `scalar` in tier lists, fixing
  deprecation warnings from archmage 0.9.12.
- `gamma_to_linear_premultiply_rgba_slice` and
  `unpremultiply_linear_to_gamma_rgba_slice` retained for backwards
  compatibility with 0.6.x.

### Added

- **`default::hlg_to_linear_slice`** — HLG signal f32 → linear in-place.
  Requires `transfer` feature.
- **`default::linear_to_hlg_slice`** — linear → HLG signal in-place.
  Requires `transfer` feature.
- **`default::pq_to_linear_slice`** — PQ (ST 2084) signal f32 → linear
  in-place. Requires `transfer` feature.
- **`default::linear_to_pq_slice`** — linear → PQ signal in-place.
  Requires `transfer` feature.
- CI: MSRV verification job via `cargo hack check --rust-version`.

### Removed

- 24 internal per-tier test wrappers (`tokens/x8.rs`, `tokens/x16.rs`,
  `lut.rs`). Redundant with public dispatch-layer tests in `simd.rs`.

### Dependencies

- `archmage`: 0.9.5 → 0.9.12
- `magetypes`: 0.9.5 → 0.9.12

### Tests

200+ tests passing. Net reduction of ~24 test functions from
internal tier-wrapper cleanup; public API coverage unchanged.

## 0.6.3

### Added

- **Fused premultiply/unpremultiply SIMD** — `srgb_to_linear_premultiply_rgba_slice` and
  `unpremultiply_linear_to_srgb_rgba_slice` now run in a single SIMD pass (conversion + alpha
  multiply in one memory traversal). AVX-512 (16-wide), AVX2 (8-wide), and scalar fallback.
- **u8 premultiply round-trips** — `srgb_u8_to_linear_premultiply_rgba_slice` converts u8 sRGB
  straight-alpha directly to linear premultiplied f32. `unpremultiply_linear_to_srgb_u8_rgba_slice`
  converts back.
- **Custom gamma premultiply/unpremultiply** — `gamma_to_linear_premultiply_rgba_slice` and
  `unpremultiply_linear_to_gamma_rgba_slice` for arbitrary gamma (2.2, 1.8, etc.) with the same
  fused single-pass SIMD treatment.
- Benchmark suite for RGBA premultiply approaches (`rgba_approach`).

### Changed

- Updated `archmage` and `magetypes` dependencies to 0.9.4.

## 0.6.2

### Changed

- `unsafe_simd` feature is now a no-op — all paths use safe Rust. Feature kept for backward
  compatibility; will be removed in 0.7.
- Removed all `unsafe` code. The crate is now `#![forbid(unsafe_code)]`.

### Fixed

- Eliminated sRGB piecewise discontinuity in fast/SIMD paths.
- Eliminated monotonicity violations in scalar rational polynomial.
- Regenerated all LUTs with C0-continuous constants.
- Two-range PQ EOTF for sub-U16 roundtrip accuracy (with `transfer` feature).

## 0.6.1

### Fixed

- `no_std` compatibility: added missing `num_traits::Float` imports.
- Feature-combination CI coverage.

## 0.6.0

Initial public release with rational polynomial sRGB conversion, SIMD dispatch via archmage,
LUT-based u8/u16 paths, precise powf paths, extended-range support, and transfer functions
(BT.709, PQ, HLG).
