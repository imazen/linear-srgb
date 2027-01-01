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

## Frozen numerical baseline

`goldens/` uses the numerical source at `c5b83e3e` before PR #30 as its baseline.
Four u8 encoders use reference-derived rows for exact byte rounding as
described in [the fixture history](goldens/README.md).
It stores per-operation chunk hashes and complete output bits only for 256 u8
inputs. See [goldens/README.md](goldens/README.md) for pinned dependencies,
captured arithmetic policies, coverage and review commands. Check new code
against these committed main fixtures; do not recapture the PR to accept drift.

## Known Bugs

- Fixed in `3612caee`. The `alt` feature used inherent floating-point power methods that require `std`. The existing `num-traits` implementation now supplies those methods in `no_std` builds. The feature powerset includes `--no-default-features --features alt`.

- Open: default WASM built with `+relaxed-simd` fails existing scalar/SIMD dispatch equality on a fusing Wasmtime engine (originally `tests/target_features_dispatch.rs:46` at numerical source `69eb17ca`; now `src/target_features/dispatch_tests.rs`). `precise-portable` passes with fusion on and off. Reproduce with `just probe-relaxed-wasm true std,transfer`; see the remainder/FMA review in [docs/SIMD_TRANSITION.md](docs/SIMD_TRANSITION.md). Strict-SIMD CI does not cover this configuration.

- Resolved during the ownership refactor: default WASM scalar HDR entry points and u16 tails used fused arithmetic while SIMD blocks used relaxed arithmetic. `src/target_features/dispatch_tests.rs` and `tests/remaining_parity.rs` expose the mismatch; `just verify-target-features-wasm-default` runs both without `precise-portable`. The fix aligns evaluation without changing assertions.

- Resolved in the wider-dispatch change: x8/x16 token hooks missed the exact-white endpoint rescue already present at x4. Cross-width dispatch now checks bit equality, including values at and above 1.0; the wider hooks blend those lanes to exactly 1.0.

- [Issue 29](https://github.com/imazen/linear-srgb/issues/29): reported LLVM failure on soft-float `x86_64-unknown-none`. Normal-target no-std checks do not resolve this; no new reproduction was run during the documentation inventory.

## Historical assembly reports

The observations below describe the dated May/June and October failures, not
current open failures. Main `01e77b5b` passes the
[ASM snapshot workflow](https://github.com/imazen/linear-srgb/actions/runs/42833666685).
Keep the old measurements as history; do not infer current codegen from them.

- **"ASM snapshots" workflow red on every push since 2026-05-31** (8+ consecutive
  failures through 2026-06-11). Job `ASM snapshot diff (informational)
  (wasm32-unknown-unknown)`, step `Assert essence unchanged (hard gate)`: the
  committed wasm32 ASM snapshots no longer match output under the runner's
  rustc (1.96.0 as of run 27375675758) — diff hunks around `I32.AND` /
  `LOCAL.TEE` show both shrinking and growing regions, i.e. upstream codegen
  drift, not a single added bounds check. The aarch64 matrix leg passes.
  Unrelated to the 2026-06-11 api-doc migration (1bcf6e52 touched ci.yml +
  api-surface.yml only; failures predate it by 11 days). Fix requires
  re-blessing the wasm snapshots after a human reviews the new codegen for
  regressions — do NOT regen blindly; the gate exists to catch exactly that.

  **2026-06-12 characterization (local repro, rustc 1.96.0):** the essence
  delta is NOT benign reshuffling. Per slice stub the f32 polynomial branch
  tree shrinks (−42 F32.CONST, −22 F32.LT, −16 BR_IF, −13 BLOCK) and is
  replaced by +48 CALL — including 7× `call fma` per slice stub — plus
  +72 F64.CONST and +8 each of F64.PROMOTE_F32 / F64.DIV / F64.ADD /
  F32.DEMOTE_F64. I.e. f32 `mul_add` paths (`src/mlaf.rs` `MulAdd`) now
  lower to software libm fma with f64 arithmetic on wasm32 — a real
  per-element perf regression, worst in hot conversion loops. Re-blessing
  the snapshots as-is would enshrine it. Likely fix: target-gate mlaf to
  plain mul+add on ISAs without hardware FMA (wasm32 SIMD128 has none),
  then regen + re-bless. The aarch64 leg is unaffected (native FMLA).
  Repro: `scripts/dump-asm.sh wasm32-unknown-unknown && git diff --stat`.

## Historical assembly snapshot drift (2026-10-19)

The unchanged-source CI commit 595dfcbc passes regular CI but fails both ARM64
and WASM opcode-essence snapshot checks. The dumps complete; their generated
assembly differs from the committed fingerprints. The cause has not been
attributed. Expectations remain unchanged pending review; see
[issue 28](https://github.com/imazen/linear-srgb/issues/28) and
[run 39293065161](https://github.com/imazen/linear-srgb/actions/runs/39293065161).
