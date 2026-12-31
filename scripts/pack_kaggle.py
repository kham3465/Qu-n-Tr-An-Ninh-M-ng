#!/usr/bin/env python3
"""Zip the files Kaggle needs: code + SFT + configs (no Slither JSON)."""

from __future__ import annotations

import zipfile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = ROOT / "slatriage_kaggle.zip"

KEEP_PREFIXES = (
    "src/",
    "scripts/",
    "configs/",
    "data/sft/",
    "data/retrain/",
    "data/dappscan/",
    "notebooks/",
)
KEEP_FILES = {
    "data/labels/holdout_sources.json",
    "data/labels/labels_v1.jsonl",
    "data/labels/labels_v2.jsonl",
    "data/labels/v2/lock.json",
    "pyproject.toml",
    "requirements-train.txt",
    "README.md",
}


def main() -> None:
    n = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in KEEP_FILES:
            p = ROOT / rel
            if p.exists():
                zf.write(p, rel)
                n += 1
        for prefix in KEEP_PREFIXES:
            base = ROOT / prefix
            if not base.exists():
                continue
            for f in base.rglob("*"):
                if not f.is_file():
                    continue
                if f.suffix in {".pyc", ".safetensors", ".bin"}:
                    continue
                if "checkpoints" in f.parts or "__pycache__" in f.parts:
                    continue
                if "slither" in f.parts:
                    continue
                arc = f.relative_to(ROOT).as_posix()
                zf.write(f, arc)
                n += 1
    print(f"wrote {OUT.name} files={n} bytes={OUT.stat().st_size}")


if __name__ == "__main__":
    main()
