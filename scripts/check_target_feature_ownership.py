#!/usr/bin/env python3
"""Verify target_features and private kernels stay free of legacy token surfaces."""
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]


def code(path):
    source = path.read_text().split("#[cfg(test)]", 1)[0]
    source = re.sub(r"#\[doc[^\n]*", "", source)
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    return re.sub(r"//[^\n]*", "", source)


assert not (root / "src/tokens").exists(), "Retired src/tokens module must stay absent"
assert "\nmod kernels;" in (root / "src/lib.rs").read_text()
assert "\npub(crate) mod tf;" in (root / "src/lib.rs").read_text() or "\nmod tf;" in (root / "src/lib.rs").read_text()
for directory in ["target_features", "kernels"]:
    for path in (root / "src" / directory).glob("*.rs"):
        if directory == "target_features" and path.stem in {"dispatch_tests", "fingerprint"}:
            assert f"#[cfg(test)]\nmod {path.stem};" in (path.parent / "mod.rs").read_text()
            continue
        assert "crate::tokens" not in code(path), f"Legacy dependency in {path}"
print("Canonical target_features and private kernels stay decoupled from legacy token APIs")
