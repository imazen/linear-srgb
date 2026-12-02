#!/usr/bin/env python3
"""Check each architecture's complete, exact token-free replacement surface."""
from pathlib import Path
import argparse
import re

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "x86_64-unknown-linux-gnu": ("x86_64", "v3", {"x4", "x8"}),
    "aarch64-unknown-linux-gnu": ("aarch64", "neon", {"x4"}),
    "wasm32-wasip1": ("wasm32", "wasm128", {"x4"}),
}
FILES = ["linear-srgb.txt", "linear-srgb.features.txt", "linear-srgb.internal.txt"]


def read_surface(directory: Path, target: str) -> set[str]:
    arch, _, _ = TARGETS[target]
    items = set()
    observed_arches = set()
    for filename in FILES:
        snapshot = directory / filename
        assert snapshot.is_file(), f"Missing {target} snapshot: {snapshot}"
        text = snapshot.read_text()
        observed_arches.update(re.findall(r"^## arch surface: (\w+)", text, re.M))
        for line in text.splitlines():
            if line.startswith("pub mod "):
                items.add(line)
            if not line.startswith("pub fn "):
                continue
            line, _, aliases = line.partition(" [also: ")
            items.add(line)
            if aliases:
                name, signature = line[7:].split("(", 1)
                for alias in aliases.rstrip("]").split(", "):
                    items.add(f"pub fn {alias}::{name.rsplit('::', 1)[1]}({signature}")
    assert observed_arches == {arch}, f"{target}: wrong architecture sections: {observed_arches}"
    return items


def expected_surface(target: str) -> set[str]:
    _, tier, widths = TARGETS[target]
    expected = set()
    x4_ops = [
        ("srgb_to_linear", "[f32; 4]) -> [f32; 4]"),
        ("srgb_to_linear_slice", "&mut [f32])"),
        ("linear_to_srgb", "[f32; 4]) -> [f32; 4]"),
        ("linear_to_srgb_slice", "&mut [f32])"),
        ("srgb_to_linear_extended", "[f32; 4]) -> [f32; 4]"),
        ("linear_to_srgb_extended", "[f32; 4]) -> [f32; 4]"),
        ("gamma_to_linear", "[f32; 4], f32) -> [f32; 4]"),
        ("gamma_to_linear_slice", "&mut [f32], f32)"),
        ("linear_to_gamma", "[f32; 4], f32) -> [f32; 4]"),
        ("linear_to_gamma_slice", "&mut [f32], f32)"),
        ("bt709_to_linear", "[f32; 4]) -> [f32; 4]"),
        ("bt709_to_linear_slice", "&mut [f32])"),
        ("linear_to_bt709", "[f32; 4]) -> [f32; 4]"),
        ("linear_to_bt709_slice", "&mut [f32])"),
        ("pq_to_linear", "[f32; 4]) -> [f32; 4]"),
        ("pq_to_linear_slice", "&mut [f32])"),
        ("linear_to_pq", "[f32; 4]) -> [f32; 4]"),
        ("linear_to_pq_slice", "&mut [f32])"),
        ("hlg_to_linear", "[f32; 4]) -> [f32; 4]"),
        ("hlg_to_linear_slice", "&mut [f32])"),
        ("linear_to_hlg", "[f32; 4]) -> [f32; 4]"),
        ("linear_to_hlg_slice", "&mut [f32])"),
    ]
    for name, sig in x4_ops:
        expected.add(f"pub fn target_features::x4::{name}_{tier}({sig}")
    expected.add("pub fn target_features::x4::srgb_to_linear_extended_scalar([f32; 4]) -> [f32; 4]")
    expected.add("pub fn target_features::x4::linear_to_srgb_extended_scalar([f32; 4]) -> [f32; 4]")
    if "x8" in widths:
        for name, sig in x4_ops:
            sig8 = sig.replace("[f32; 4]", "[f32; 8]")
            expected.add(f"pub fn target_features::x8::{name}_{tier}({sig8}")
        expected.update({
            f"pub fn target_features::x8::srgb_to_linear_extended_slice_{tier}(&mut [f32])",
            f"pub fn target_features::x8::linear_to_srgb_extended_slice_{tier}(&mut [f32])",
            f"pub fn target_features::x8::srgb_u8_to_linear_{tier}([u8; 8]) -> [f32; 8]",
            f"pub fn target_features::x8::srgb_u8_to_linear_slice_{tier}(&[u8], &mut [f32])",
            f"pub fn target_features::x8::linear_to_srgb_u8_{tier}([f32; 8]) -> [u8; 8]",
            f"pub fn target_features::x8::linear_to_srgb_u8_slice_{tier}(&[f32], &mut [u8])",
            f"pub fn target_features::x8::srgb_u16_to_linear_{tier}([u16; 8]) -> [f32; 8]",
            "pub fn target_features::x8::srgb_u16_to_linear_scalar([u16; 8]) -> [f32; 8]",
            f"pub fn target_features::x8::linear_to_srgb_u16_{tier}([f32; 8]) -> [u16; 8]",
            "pub fn target_features::x8::linear_to_srgb_u16_scalar([f32; 8]) -> [u16; 8]",
        })
    return expected


def check_surface(items: set[str], target: str) -> int:
    _, tier, widths = TARGETS[target]
    legacy = {line for line in items if line.startswith(("pub mod tokens", "pub fn tokens::"))}
    assert not legacy, f"{target}: retired tokens surface reappeared:\n" + "\n".join(sorted(legacy))
    expected = expected_surface(target)
    actual = {line for line in items if line.startswith("pub fn target_features::")}
    missing, extra = expected - actual, actual - expected
    assert not missing, f"{target}: missing replacements:\n" + "\n".join(sorted(missing))
    assert not extra, f"{target}: extra public functions:\n" + "\n".join(sorted(extra))
    modules = {line.removeprefix("pub mod target_features::") for line in items if line.startswith("pub mod target_features::")}
    assert modules == widths, f"{target}: expected width modules {widths}, got {modules}"
    required = f"pub fn target_features::x4::srgb_to_linear_{tier}([f32; 4]) -> [f32; 4]"
    assert required in actual, f"{target}: missing native {tier} entry point"
    for line in actual:
        assert "archmage::" not in line and "magetypes::" not in line, line
        suffix = line.split("(", 1)[0].rsplit("_", 1)[1]
        assert suffix in {tier, "scalar"}, f"{target}: unexpected tier: {line}"
    return len(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, help="check only this CI matrix target")
    args = parser.parse_args()
    for target in [args.target] if args.target else TARGETS:
        items = read_surface(ROOT / "docs/public-api" / target, target)
        count = check_surface(items, target)
        print(f"{target}: exactly {count} token-free replacements; no public x16 or extra tier families")


if __name__ == "__main__":
    main()
