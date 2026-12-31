"""File-level hold-out on Curated (never mix SolidiFI into F1)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


def holdout_sources(labels: list[dict[str, Any]], *, seed: int = 0, frac: float = 0.3) -> list[str]:
    srcs = sorted({str(r.get("source") or "") for r in labels if r.get("source")})
    rng = random.Random(seed)
    rng.shuffle(srcs)
    n = max(1, int(round(len(srcs) * frac)))
    return sorted(srcs[:n])


def write_holdout(path: Path, sources: list[str], *, seed: int, frac: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"seed": seed, "frac": frac, "n": len(sources), "sources": sources}, indent=2),
        encoding="utf-8",
    )


def load_or_make_holdout(path: Path, labels: list[dict[str, Any]], *, seed: int = 0, frac: float = 0.3) -> list[str]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            srcs = [str(s) for s in (data.get("sources") or [])]
            if srcs:
                return srcs
        except json.JSONDecodeError:
            pass
    srcs = holdout_sources(labels, seed=seed, frac=frac)
    write_holdout(path, srcs, seed=seed, frac=frac)
    return srcs


def read_holdout(path: Path) -> set[str]:
    """Hold-out sources if the file exists, else empty set (nothing excluded)."""
    path = Path(path)
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return set()
    return {str(s) for s in (data.get("sources") or [])}


def require_holdout(path: Path) -> set[str]:
    """Hold-out sources for training. Fails instead of silently training on everything."""
    held = read_holdout(path)
    if not held:
        raise SystemExit(f"ERROR: missing or empty hold-out list {path}; refusing to train")
    return held


def assert_no_holdout(rows: list[dict[str, Any]], held: set[str], held_ids: set[str] = frozenset()) -> None:
    """Stop if any training row comes from a hold-out file (checked by source and by alert id)."""
    for r in rows:
        src, aid = str(r.get("source") or ""), str(r.get("alert_id") or "")
        if src in held or (aid and aid in held_ids):
            raise SystemExit(f"ERROR: hold-out leakage in training data: {src or aid}")
        if not src and r.get("split") != "solidifi":
            raise SystemExit(f"ERROR: training row without source, cannot verify hold-out: {aid}")
