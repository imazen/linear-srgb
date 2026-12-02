# linear-srgb development recipes

# Match the public-api parser and preserve correct const-generic auto traits.
api_doc_toolchain := env_var_or_default("ZEN_API_DOC_TOOLCHAIN", "nightly-2026-07-13")
api_doc_targets := "x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu wasm32-wasip1"

# Format + regenerate the public-API surface snapshots (docs/public-api/).
# The snapshot runner lives in the standalone apidoc/ package, so plain
# `cargo test` never compiles its dependency tree or runs rustdoc.
fmt:
    cargo fmt --all
    just api-doc

# Regenerate the public-API surface snapshots only
api-doc:
    for target in {{api_doc_targets}}; do ZEN_API_DOC_TARGET="$target" ZEN_API_DOC_TOOLCHAIN={{api_doc_toolchain}} cargo test --manifest-path apidoc/Cargo.toml -- --nocapture || exit $?; done
    python3 scripts/check_target_features_api.py
    python3 scripts/test_target_features_api.py

# Verify the committed snapshots are current
api-doc-check:
    for target in {{api_doc_targets}}; do ZEN_API_DOC_TARGET="$target" ZEN_API_DOC_TOOLCHAIN={{api_doc_toolchain}} ZEN_API_DOC=check cargo test --manifest-path apidoc/Cargo.toml -- --nocapture || exit $?; done
    python3 scripts/check_target_features_api.py
    python3 scripts/test_target_features_api.py

# Record real expanded SIMD modules, with pinned Rust and macro dependencies.
expand-snapshots:
    python3 scripts/expand_snapshots.py

expand-snapshots-check:
    python3 scripts/expand_snapshots.py --check

# Validate the owner-requested archmage beta constraint update.
beta-check:
    cargo fmt --check
    cargo clippy --locked --lib -- -D warnings
    cargo test --locked --lib

beta-library-check:
    cargo test --locked --all-features --lib

# Verify CPU-feature entry points, compatibility, docs and feature combinations.
verify-target-features:
    python3 scripts/check_target_feature_ownership.py
    cargo fmt --check
    cargo clippy --all-targets --features transfer,iec,precise-portable -- -D warnings
    cargo clippy --all-targets --all-features -- -D warnings -A deprecated
    cargo test --all-features --release
    cargo test --doc --all-features
    cargo test --no-default-features --features std,transfer --test target_features
    cargo check --no-default-features

# Type-check ARM and execute the portable SIMD entry points under WASI.
verify-target-features-portable:
    cargo check --all-features --tests --target aarch64-unknown-linux-gnu
    CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime run --env LINEAR_SRGB_REQUIRE_TIERS=Wasm128Token" CARGO_TARGET_WASM32_WASIP1_RUSTFLAGS="-C target-feature=+simd128" cargo test --all-features --lib --test target_features --test target_features_dispatch --target wasm32-wasip1

# Run after regenerating snapshots; includes aliases collapsed by the renderer.
check-target-features-surface:
    python3 scripts/check_target_features_api.py
    python3 scripts/test_target_features_api.py

# Require both x86 SIMD tiers to execute, rather than accept unavailable hardware.
verify-target-features-native-v4:
    LINEAR_SRGB_REQUIRE_TIERS=X64V3Token,X64V4Token cargo test --all-features --lib target_features::compatibility_tests

# Regenerate private internal dispatch helpers; public replacements stay explicit.
generate-portable-target-features:
    python3 scripts/generate_portable_target_features.py

# Caller-owned runtime dispatch with token-free x8/x16 library boundaries.
verify-wide-dispatch:
    cargo test --all-features --release --test target_features_dispatch

# Check immutable output chunks, captured from main before PR #30 merges.
issue-32-probe revision output:
    python3 tools/precision-review/reproduce_tail.py {{revision}} {{output}}

issue-32-check:
    cargo test --release --all-features --test slice_position issue_32_srgb_scalar_body_and_tail_share_arithmetic

expand-whole-crate source output:
    python3 tools/precision-review/expand_all.py {{source}} {{output}}

verify-whole-crate directory:
    python3 tools/precision-review/expand_all.py --verify {{directory}}

# Run these development recipes through scripts/run-heavy; no shipped dependency changes.
magemath-probe-prepare archmage output:
    python3 tools/precision-review/magemath_probe.py '{{archmage}}' '{{output}}'

magemath-probe output target="x86_64-unknown-linux-gnu" flags="" runner="":
    env -u CARGO_ENCODED_RUSTFLAGS RUSTFLAGS='{{flags}}' CARGO_TARGET_WASM32_WASIP1_RUNNER='{{runner}}' cargo +1.99.1 run --locked --release --manifest-path '{{output}}/Cargo.toml' --target '{{target}}' --bin probe

magemath-contracts source target="x86_64-unknown-linux-gnu" flags="" runner="" features="std,w512":
    env -u CARGO_ENCODED_RUSTFLAGS RUSTFLAGS='{{flags}}' CARGO_TARGET_WASM32_WASIP1_RUNNER='{{runner}}' cargo +1.99.1 test --locked --release --manifest-path '{{source}}/Cargo.toml' -p magemath --no-default-features --features '{{features}}' --target '{{target}}' --test contracts --test powf_highp

magemath-wasm-token-check source runner:
    env -u CARGO_ENCODED_RUSTFLAGS RUSTFLAGS='-C target-feature=+simd128,+relaxed-simd' CARGO_TARGET_WASM32_WASIP1_RUNNER='{{runner}}' cargo +1.99.1 test --locked --release --manifest-path '{{source}}/Cargo.toml' -p magetypes --features std,w512,archmage/testable_dispatch --target wasm32-wasip1 --test subtier_ops wasm_relaxed_fma_backend_and_dispatch -- --nocapture

numerical-goldens-portability:
    python3 goldens/compare_profiles.py

numerical-goldens-check:
    env -u CARGO_ENCODED_RUSTFLAGS RUSTFLAGS="" RUSTUP_TOOLCHAIN=1.99.1 CARGO_TARGET_DIR=target/goldens cargo test --locked --release --manifest-path goldens/Cargo.toml

numerical-goldens-capture new_directory:
    env -u CARGO_ENCODED_RUSTFLAGS RUSTFLAGS="" RUSTUP_TOOLCHAIN=1.99.1 CARGO_TARGET_DIR=target/goldens cargo run --locked --release --manifest-path goldens/Cargo.toml --example capture -- {{new_directory}}

numerical-goldens-wasm features="":
    env -u CARGO_ENCODED_RUSTFLAGS RUSTFLAGS="-C target-feature=+simd128" RUSTUP_TOOLCHAIN=1.99.1 CARGO_TARGET_DIR=target/goldens CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime run" cargo test --locked --release --manifest-path goldens/Cargo.toml --no-default-features --features "{{features}}" --target wasm32-wasip1 -- --nocapture

# This explicit mode fails when the caller lacks AVX-512; it never skips it.
numerical-goldens-v4:
    env -u CARGO_ENCODED_RUSTFLAGS RUSTFLAGS="" RUSTUP_TOOLCHAIN=1.99.1 CARGO_TARGET_DIR=target/goldens cargo test --locked --release --manifest-path goldens/Cargo.toml --features v4

# Precision experiments; these do not change the library's encode policy.
precision-u8:
    cargo run --release --example u8_encode_accuracy -- --exhaustive

precision-u8-bench:
    cargo bench --bench u8_encode_options

precision-parity-check:
    cargo test --features transfer --test remaining_parity --test u8_position

# Emit standalone candidates and measure their linked executable/section sizes.
precision-u8-size output_dir:
    cargo run --release --example u8_encode_accuracy -- --emit-size {{output_dir}}
    bash scripts/measure-encode-size.sh {{output_dir}}

precision-release-check:
    cargo test --all-targets --all-features
    cargo test --doc --all-features
    cargo +1.98.1 semver-checks --baseline-version 0.6.12

precision-audit output_dir:
    bash tools/precision-review/run.sh {{output_dir}} ../garb

precision-inventory workspace output_json:
    python3 tools/precision-review/inventory.py {{workspace}} {{output_json}}

precision-native-summary before after output_tsv:
    python3 tools/precision-review/summarize.py {{before}} {{after}} {{output_tsv}}

precision-policy output_dir:
    python3 tools/precision-review/generate.py {{output_dir}} ../garb
    POLICIES=1 cargo run --release --manifest-path {{output_dir}}/Cargo.toml --bin oracle

# Print portable/native array and tail fingerprints for an ownership refactor.
ownership-fingerprint:
    LINEAR_SRGB_REQUIRE_TIERS=X64V3Token cargo test --release --all-features --lib target_features::fingerprint::entry_point_fingerprint -- --nocapture

# Capture the existing dispatcher stubs without changing committed ASM snapshots.
ownership-codegen:
    cargo rustc --release --all-features --example asm-stub -- --emit=asm

# Enforce dependency direction without relying on public-signature snapshots.
check-target-feature-ownership:
    python3 scripts/check_target_feature_ownership.py

# Compare captured probe output against the pre-refactor numerical fingerprints.
ownership-fingerprint-check output:
    python3 scripts/check_entry_point_fingerprints.py {{output}}

# Isolated API render: compare original/current without replacing expectations.
ownership-api workspace output_dir target="x86_64-unknown-linux-gnu":
    ZEN_API_DOC_TARGET={{target}} ZEN_API_DOC_TOOLCHAIN={{api_doc_toolchain}} ZEN_API_DOC=regen cargo run --manifest-path apidoc/Cargo.toml --example capture -- {{workspace}} {{output_dir}}

ownership-asm-compare before after:
    python3 scripts/compare_entry_point_asm.py {{before}} {{after}} --require-identical

# Render assembly to an isolated review directory; preserve committed expectations.
ownership-asm output_dir:
    bash scripts/dump-asm.sh "" {{output_dir}}

# Default WASM policy must compose through the scalar and SIMD entry families too.
verify-target-features-wasm-default:
    CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime run --env LINEAR_SRGB_REQUIRE_TIERS=Wasm128Token" CARGO_TARGET_WASM32_WASIP1_RUSTFLAGS="-C target-feature=+simd128" cargo test --no-default-features --features std,transfer --release --lib --test target_features --test target_features_dispatch --test tier_parity --test remaining_parity --target wasm32-wasip1

# Full ownership regression matrix, including both WASM rounding policies.
verify-ownership-regressions:
    just verify-target-features
    cargo clippy --no-default-features --features transfer -- -D warnings
    cargo check --all-features --tests --target aarch64-unknown-linux-gnu
    just verify-target-features-wasm-default
    CARGO_TARGET_WASM32_WASIP1_RUSTFLAGS="-C target-feature=+simd128" cargo clippy --no-default-features --features std,transfer --target wasm32-wasip1 --lib --test target_features --test target_features_dispatch --test tier_parity --test remaining_parity -- -D warnings
    CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime run --env LINEAR_SRGB_REQUIRE_TIERS=Wasm128Token" CARGO_TARGET_WASM32_WASIP1_RUSTFLAGS="-C target-feature=+simd128" cargo test --all-features --release --target wasm32-wasip1 --lib --test target_features --test target_features_dispatch --test tier_parity --test remaining_parity

# Capture the portable fingerprints with the frozen precise-portable policy.
ownership-fingerprint-wasm:
    CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime run" CARGO_TARGET_WASM32_WASIP1_RUSTFLAGS="-C target-feature=+simd128" cargo test --release --all-features --target wasm32-wasip1 --lib target_features::fingerprint::entry_point_fingerprint -- --nocapture

# Exercise relaxed SIMD with an explicitly fusing or nonfusing Wasmtime engine.
probe-relaxed-wasm fma="true" features="std,transfer":
    CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime run -W relaxed-simd=true -C cranelift-has-fma={{fma}}" CARGO_TARGET_WASM32_WASIP1_RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" cargo test --no-default-features --features "{{features}}" --release --target wasm32-wasip1 --lib --test target_features --test target_features_dispatch --test remaining_parity --test tier_parity -- --nocapture

# Inspect downstream-exercised x86-64-v3 (AVX2+FMA) assembly via cargo-show-asm (omit symbol to list all).
asm-v3 symbol="":
    RUSTFLAGS="-C target-cpu=x86-64-v3 --cfg linear_srgb_bench_internal" cargo asm --example downstream_codegen --features transfer --target x86_64-unknown-linux-gnu {{symbol}}

# Inspect downstream-exercised x86-64-v4 (AVX-512) assembly via cargo-show-asm (omit symbol to list all).
asm-v4 symbol="":
    RUSTFLAGS="-C target-cpu=x86-64-v4 --cfg linear_srgb_bench_internal" cargo asm --example downstream_codegen --features "transfer,avx512" --target x86_64-unknown-linux-gnu {{symbol}}

# Inspect downstream-exercised AArch64 NEON assembly via cargo-show-asm (omit symbol to list all).
asm-neon symbol="":
    RUSTFLAGS="--cfg linear_srgb_bench_internal" CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc cargo asm --example downstream_codegen --features transfer --target aarch64-unknown-linux-gnu {{symbol}}

# Inspect downstream-exercised WebAssembly SIMD128 assembly via cargo-show-asm (omit symbol to list all).
asm-wasm128 symbol="":
    RUSTFLAGS="-C target-feature=+simd128 --cfg linear_srgb_bench_internal" cargo asm --example downstream_codegen --features transfer --target wasm32-unknown-unknown --wasm {{symbol}}

# Inspect downstream-exercised WebAssembly Relaxed-SIMD assembly via cargo-show-asm (omit symbol to list all).
asm-wasm128-relaxed symbol="":
    RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd --cfg linear_srgb_bench_internal" cargo asm --example downstream_codegen --features transfer --target wasm32-unknown-unknown --wasm {{symbol}}

# Dump a downstream-exercised symbol across all 5 SIMD tiers (v3, v4, neon, wasm128, wasm128-relaxed).
asm-all symbol:
    @echo "=== x86-64-v3 ===" && just asm-v3 {{symbol}}
    @echo "=== x86-64-v4 ===" && just asm-v4 {{symbol}}
    @echo "=== aarch64-neon ===" && just asm-neon {{symbol}}
    @echo "=== wasm128 ===" && just asm-wasm128 {{symbol}}
    @echo "=== wasm128-relaxed ===" && just asm-wasm128-relaxed {{symbol}}

# Run const-generic rail-ablation latency & memory-hierarchy benchmarks (`RAILS = true` vs `RAILS = false`).
bench-rail-ablation *args:
    RUSTFLAGS="--cfg linear_srgb_bench_internal" cargo bench --bench downstream_exercised --features transfer -- --group=rail_ablation {{args}}
