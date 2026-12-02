#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    printf 'Usage: bash %s NEW_OUTPUT_DIR [AFTER_REVISION]\n' "$0" >&2
    exit 2
fi

root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
output=$1
before=f8767ea96c888cdf4d92b83eecfb44c63e2c1bff
after=$(git -C "$root" rev-parse --verify "${2:-HEAD}^{commit}")
mkdir "$output"

archive() {
    local revision=$1 name=$2
    mkdir "$output/$name"
    git -C "$root" archive "$revision" Cargo.toml src tests benches examples | tar -x -C "$output/$name"
    sed "s/^name = \"linear-srgb\"$/name = \"linear-srgb-$name\"/" \
        "$output/$name/Cargo.toml" > "$output/$name/Cargo.toml.new"
    mv "$output/$name/Cargo.toml.new" "$output/$name/Cargo.toml"
}

archive "$before" platform
archive "$after" highp
archive "$after" midp

# Both bounded profiles live here. The full-domain fallback stays Highp.
scalar="$output/midp/src/scalar.rs"
test "$(grep -c '^    \.highp()$' "$scalar")" -eq 2
sed 's/^    \.highp()$/    .midp()/' "$scalar" > "$scalar.new"
mv "$scalar.new" "$scalar"

cat > "$output/Cargo.toml" <<'EOF'
[package]
name = "extended-srgb-review"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]

[dependencies]
platform = { package = "linear-srgb-platform", path = "platform" }
highp = { package = "linear-srgb-highp", path = "highp" }
midp = { package = "linear-srgb-midp", path = "midp" }
archmage = "=0.9.33"
magemath = "=0.1.1"
magetypes = "=0.9.33"
zenbench = { version = "=0.1.11", features = ["cpu-time"] }

[[bin]]
name = "extended-srgb-review"
path = "review.rs"
EOF

cp "$root/tools/precision-review/extended_power.rs" "$output/review.rs"
printf 'Platform revision %s\nPortable revision %s\n' "$before" "$after"
