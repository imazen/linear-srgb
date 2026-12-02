# linear-srgb — Project Notes

## Current transition

See [docs/SIMD_TRANSITION.md](docs/SIMD_TRANSITION.md) for the historical
branch and issue inventory. PR #33 supersedes closed PR #30 and contains its
`target_features` API and `tokens` deprecations. Ordinary code uses
`default`. SIMD contexts can use `target_features::x4`/`x8` array and slice
APIs without sharing dependency tokens. `tokens::x16` has no direct public
replacement. The 0.6 release keeps the deprecated token APIs for compatibility.

PR #35 branches before the big-endian LUT fix in #33. On x86-64, a locked
build of main at `c103c1ce` passed its frozen numerical goldens. The #33
release stack and #35 each differed in 522 chunks or cases against the same
fixtures. Compared with the #33 stack, #35 produced different results in
23 of those PQ chunks across scalar, slice, RGBA and token entry points.
The release stack keeps #35 pending numerical review.

## Known Bugs

- Fixed in `3612caee`. The `alt` feature used inherent floating-point power methods that require `std`. The existing `num-traits` implementation now supplies those methods in `no_std` builds. The feature powerset includes `--no-default-features --features alt`.

- Open: default WASM built with `+relaxed-simd` fails existing scalar/SIMD dispatch equality on a fusing Wasmtime engine (originally `tests/target_features_dispatch.rs:46` at numerical source `69eb17ca`; now `src/target_features/dispatch_tests.rs`). `precise-portable` passes with fusion on and off. Reproduce with `just probe-relaxed-wasm true std,transfer`; see the remainder/FMA review in [docs/SIMD_TRANSITION.md](docs/SIMD_TRANSITION.md). Strict-SIMD CI does not cover this configuration.

- Resolved during the ownership refactor: default WASM scalar HDR entry points and u16 tails used fused arithmetic while SIMD blocks used relaxed arithmetic. `src/target_features/dispatch_tests.rs` and `tests/remaining_parity.rs` expose the mismatch; `just verify-target-features-wasm-default` runs both without `precise-portable`. The fix aligns evaluation without changing assertions.

- Resolved in the wider-dispatch change: x8/x16 token hooks missed the exact-white endpoint rescue already present at x4. Cross-width dispatch now checks bit equality, including values at and above 1.0; the wider hooks blend those lanes to exactly 1.0.

- [Issue 29](https://github.com/imazen/linear-srgb/issues/29): reported LLVM failure on soft-float `x86_64-unknown-none`. Normal-target no-std checks do not resolve this; no new reproduction was run during the documentation inventory.

## Historical assembly drift

The May/June WASM drift and October ARM/WASM drift remain historical reports, not current “every push is red” claims. Both target checks pass on main `1340e864` ([run 41986870385](https://github.com/imazen/linear-srgb/actions/runs/41986870385)) and API PR #30 ([run 41985914165](https://github.com/imazen/linear-srgb/actions/runs/41985914165)). [Issue 28](https://github.com/imazen/linear-srgb/issues/28) retains the old evidence. Do not infer its cause from current green checks, regenerate expected snapshots blindly, or weaken the existing gates.

The original toolchain/codegen observations are retained in [docs/ASM_HISTORY.md](docs/ASM_HISTORY.md).
