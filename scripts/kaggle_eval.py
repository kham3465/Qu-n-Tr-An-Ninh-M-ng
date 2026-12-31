#!/usr/bin/env python3
"""Kaggle eval after train: council A–E–G + figures. Needs labels_v1 + adapters."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path


def _first_existing(paths: list[Path]) -> Path | None:
    for p in paths:
        if p and p.exists() and (p.is_file() or p.is_dir()):
            return p
    return None


def _is_adapters(d: Path) -> bool:
    return (d / "R" / "adapter_config.json").exists() or (d / "R" / "adapter_model.safetensors").exists()


def _dump_kaggle() -> None:
    for base in (Path("/kaggle/input"), Path("/kaggle/working")):
        if not base.exists():
            print(f"ls {base}: missing")
            continue
        print(f"ls {base}:")
        for p in sorted(base.iterdir())[:40]:
            print(f"  {p.name}{'/' if p.is_dir() else ''}")


def _unzip_adapters(zpath: Path, dest: Path) -> Path | None:
    print(f"unzip {zpath} -> {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        if not any(n.replace("\\", "/").endswith("R/adapter_config.json") or n.replace("\\", "/").startswith("R/") for n in names):
            print(f"WARN zip has no adapters/R: {zpath.name}")
            return None
        zf.extractall(dest)
    if _is_adapters(dest):
        return dest
    nested = dest / "adapters"
    if _is_adapters(nested):
        return nested
    for p in dest.rglob("R/adapter_config.json"):
        return p.parent.parent
    return None


def _find_gold(root: Path) -> Path:
    searched = [
        root / "data" / "labels" / "labels_v1.jsonl",
        Path("/kaggle/working/labels_v1.jsonl"),
        Path("/kaggle/working/slatriage/data/labels/labels_v1.jsonl"),
        Path("/kaggle/working/results/labels_v1.jsonl"),
    ]
    found = _first_existing(searched)
    if found:
        return found
    inp = Path("/kaggle/input")
    if inp.exists():
        hits = sorted(inp.glob("**/labels_v1.jsonl"))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        "missing labels_v1.jsonl — git pull mới hoặc upload file vào /kaggle/working"
    )


def _find_adapters(root: Path) -> Path:
    work = Path("/kaggle/working") if Path("/kaggle/working").exists() else root
    candidates = [
        Path(os.environ.get("SLATRIAGE_ADAPTERS") or ""),
        work / "adapters",
        work / "results" / "adapters",
        root / "adapters",
    ]
    for c in candidates:
        if c and _is_adapters(c):
            return c
    for base in (Path("/kaggle/input"), work):
        if not base.exists():
            continue
        for p in sorted(base.rglob("R/adapter_config.json")):
            return p.parent.parent
    zips: list[Path] = []
    for base in (Path("/kaggle/input"), work):
        if not base.exists():
            continue
        zips.extend(sorted(base.rglob("slatriage_adapters.zip")))
        zips.extend(sorted(base.glob("*.zip")))
    seen: set[str] = set()
    dest = work / "adapters"
    for z in zips:
        key = str(z.resolve())
        if key in seen:
            continue
        seen.add(key)
        found = _unzip_adapters(z, dest)
        if found:
            return found
    _dump_kaggle()
    raise FileNotFoundError(
        "missing adapters/R — Add Data: zip train cũ (Output) hoặc upload slatriage_adapters.zip"
    )


NEEDS_ADAPTERS = {"D", "E", "E_noR", "H", "Hd"}  # B, C, G, F, FB run on the plain 7B/14B


def _configs_set(raw: str) -> set[str]:
    raw = (raw or "").strip()
    if raw.lower() in {"remaining", "rest", "con-lai"}:
        return {"B", "C", "D", "E_noR", "G"}
    return {x.strip() for x in raw.split(",") if x.strip()} or {"B", "C", "D", "E", "E_noR", "G"}


def _has_adapter(d: Path, role: str) -> bool:
    return (d / role / "adapter_config.json").exists()


def _ensure_adapter_m(adapters: Path, work: Path) -> Path:
    """Make `adapters/M` available (multi-family LoRA, from its own zip or folder). Returns the adapters dir."""
    if _has_adapter(adapters, "M"):
        return adapters
    src: Path | None = None
    bases = [b for b in (Path("/kaggle/input"), work) if b.exists()]
    for base in bases:
        for p in sorted(base.rglob("M/adapter_config.json")):
            src = p.parent
            break
        if src:
            break
    if src is None:
        for base in bases:
            for z in sorted(base.rglob("slatriage_adapters_M.zip")):
                dest = work / "_m_unzip"
                dest.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(dest)
                if _has_adapter(dest, "M"):
                    src = dest / "M"
                    break
            if src:
                break
    if src is None:
        _dump_kaggle()
        raise FileNotFoundError("missing adapters/M: Add Data slatriage_adapters_M.zip (output of the M training run)")
    import shutil

    try:
        shutil.copytree(src, adapters / "M", dirs_exist_ok=True)
        return adapters
    except OSError:  # adapters live under read-only /kaggle/input: build a writable merged copy
        merged = work / "adapters_all"
        shutil.copytree(adapters, merged, dirs_exist_ok=True)
        shutil.copytree(src, merged / "M", dirs_exist_ok=True)
        return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--configs",
        default="remaining",
        help="HF configs. remaining = B,C,D,E_noR,G (skip E if already full). All: B,C,D,E,E_noR,G. "
        "Extension: F,FB (no adapters needed), H,Hd (need adapters/M from slatriage_adapters_M.zip)",
    )
    ap.add_argument("--shots", type=int, default=4, help="demos per family for F/FB")
    ap.add_argument("--force", action="store_true", help="re-run from scratch even if pred exists")
    ap.add_argument("--holdout-only", action="store_true", help="only 34 hold-out files (not the same set as pred_E)")
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ["ACCELERATE_MIXED_PRECISION"] = "no"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    here = Path(__file__).resolve()
    root = here.parents[1]
    src = root / "src"
    if src.exists():
        sys.path.insert(0, str(src))

    gold = _find_gold(root)
    work = Path(os.environ.get("SLATRIAGE_WORK", "/kaggle/working" if Path("/kaggle/working").exists() else str(root)))
    wanted = _configs_set(args.configs)
    if wanted & NEEDS_ADAPTERS:
        adapters = _find_adapters(root)
        if wanted & {"H", "Hd"}:
            adapters = _ensure_adapter_m(adapters, work)
    else:  # F / FB / B / C / G only: nothing to load, do not demand adapters
        adapters = work / "adapters"
    pred_dir = work / "reports"
    pred_dir.mkdir(parents=True, exist_ok=True)
    print(f"gold={gold}")
    print(f"adapters={adapters}")
    print(f"pred_dir={pred_dir}")

    cmd = [
        sys.executable,
        str(root / "scripts" / "after_train.py"),
        "--adapters",
        str(adapters),
        "--pred-dir",
        str(pred_dir),
        "--gold",
        str(gold),
        "--run-hf",
        "--resume",
        "--skip-baseline-a",
        "--configs",
        args.configs,
        "--shots",
        str(args.shots),
    ]
    if args.force:
        cmd.append("--force")
    if args.holdout_only:
        cmd.append("--holdout-only")
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(rc)
    print("EVAL DONE — download reports/ from Output")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from slatriage.legacy_gate import legacy_gate

    legacy_gate("kaggle_eval.py", "holdout --restore auto")
    main()
