"""Dataset for retraining: frozen v2 labels, cleaned context, grouped CV folds, leakage guards."""

from __future__ import annotations

import collections
import hashlib
import json
import random
import re
from pathlib import Path

from ..io_utils import read_jsonl
from .context import Source, build_context, clean_description, fingerprint

FAMILIES = ("R", "A", "C")
LEAK_MARKERS = re.compile(r"<report>|<yes>|@vulnerable|slatriage_slither|dataset/|Users/|\.sol#")


class LeakageError(RuntimeError):
    pass


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def labels_digest(rows: list[dict]) -> str:
    return digest([[r["alert_id"], r["label"]] for r in rows])


def load_holdout(path: Path) -> set[str]:
    """Unlike split.read_holdout, a missing or empty file is an error."""
    held = set(json.loads(Path(path).read_text(encoding="utf-8")).get("sources") or [])
    if not held:
        raise LeakageError(f"no hold-out sources in {path}")
    return held


def _read(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def _row(alert: dict, src: Source) -> dict:
    ctx = build_context(alert, src)
    return {"alert_id": alert["alert_id"], "source": alert["source"], "family": alert["family"],
            "detector": alert["detector"], "impact": alert.get("impact"), "confidence": alert.get("confidence"),
            "n_lines": len(alert.get("lines") or []), "label": alert["label"],
            "description": clean_description(alert.get("description") or ""), "code": ctx["code"],
            "points": ctx["points"], "scope": ctx["scope"], "full_file": ctx["full"],
            "fingerprint": fingerprint(alert, src)}


def group_sources(rows: list[dict], file_hash: dict[str, str]) -> dict[str, str]:
    """Files sharing an identical alert (or identical content) end up in one group."""
    parent = {s: s for s in sorted({r["source"] for r in rows})}

    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    first: dict[str, str] = {}
    keys = [(r["fingerprint"], r["source"]) for r in rows] + [("f" + file_hash[s], s) for s in parent]
    for k, s in keys:
        a, b = find(first.setdefault(k, s)), find(s)
        if a != b:
            parent[max(a, b)] = min(a, b)
    return {s: find(s) for s in parent}


def assign_folds(rows: list[dict], k: int = 5, seed: int = 0) -> dict[str, int]:
    """Greedy group k-fold that balances (family, label) counts and total size."""
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        by[r["group"]][(r["family"], r["label"])] += 1
    total = sum(by.values(), collections.Counter())
    groups = sorted(by)
    random.Random(seed).shuffle(groups)
    groups.sort(key=lambda g: -max(c / total[key] for key, c in by[g].items()))
    load = [collections.Counter() for _ in range(k)]
    out = {}
    for g in groups:
        def cost(f):
            grow = sum(((load[f][key] + c) ** 2 - load[f][key] ** 2) / total[key] ** 2 for key, c in by[g].items())
            size, add = sum(load[f].values()), sum(by[g].values())
            return grow + 3 * ((size + add) ** 2 - size ** 2) / len(rows) ** 2
        f = min(range(k), key=cost)
        out[g] = f
        load[f].update(by[g])
    return out


def build(labels: list[dict], held: set[str], src_root: Path, k: int = 5, seed: int = 0) -> list[dict]:
    sources = {s: Source(_read(Path(src_root) / s)) for s in sorted({a["source"] for a in labels})}
    file_hash = {s: hashlib.sha1(re.sub(r"\s+", "", v.text).encode()).hexdigest() for s, v in sources.items()}
    rows = []
    for i, a in enumerate(labels):
        if a["label"] not in ("keep", "drop"):
            continue
        r = _row(a, sources[a["source"]])
        r.update(n=i, split="holdout" if a["source"] in held else "train", label_v1=a.get("label_v1"),
                 label_confidence=a.get("multi_confidence"))
        rows.append(r)
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "holdout"]
    seen = {r["fingerprint"] for r in train}
    for part in (train, test):
        g = group_sources(part, file_hash)
        for r in part:
            r["group"] = g[r["source"]]
    folds = assign_folds(train, k, seed)
    for r in train:
        r["fold"] = folds[r["group"]]
    for r in test:
        r["fold"] = None
        r["twin_in_train"] = r["fingerprint"] in seen
    check(rows, held)
    return rows


def check(rows: list[dict], held: set[str]) -> None:
    ids = [r["alert_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise LeakageError("duplicate alert ids")
    fold_of: dict[str, int] = {}
    for r in rows:
        if r["split"] not in ("train", "holdout") or (r["split"] == "holdout") != (r["source"] in held):
            raise LeakageError(f"{r['alert_id']}: split={r['split']} disagrees with holdout_sources.json")
        if r["split"] == "train" and fold_of.setdefault(r["group"], r["fold"]) != r["fold"]:
            raise LeakageError(f"group {r['group']} spans several folds")
        m = LEAK_MARKERS.search(r["description"] + "\n" + r["code"])
        if m or r["alert_id"] in r["description"] + r["code"]:
            raise LeakageError(f"{r['alert_id']}: identifying text in model input ({m.group() if m else 'alert_id'})")


def assert_trainable(rows: list[dict], held: set[str], forbidden: list[dict] = ()) -> None:
    """Called right before every training run."""
    banned = {r["group"] for r in forbidden}
    for r in rows:
        if r["source"] in held or r["split"] not in ("train",):
            raise LeakageError(f"refusing to train on {r['alert_id']} ({r['split']})")
        if r["group"] in banned:
            raise LeakageError(f"{r['alert_id']} belongs to the validation fold")


def load(data_dir: Path, held_path: Path) -> tuple[list[dict], list[dict], set[str]]:
    held = load_holdout(held_path)
    rows = read_jsonl(Path(data_dir) / "dataset.jsonl")
    if not rows:
        raise SystemExit(f"missing {data_dir}/dataset.jsonl; run `python scripts/retrain.py build`")
    check(rows, held)
    return [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "holdout"], held


def hard_detectors(train: list[dict]) -> list[str]:
    """Detectors whose training labels are mixed, i.e. where the name alone does not settle the answer."""
    seen = collections.defaultdict(set)
    for r in train:
        seen[r["detector"]].add(r["label"])
    return sorted(d for d, v in seen.items() if len(v) > 1)
