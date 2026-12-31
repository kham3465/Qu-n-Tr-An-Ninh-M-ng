#!/usr/bin/env python3
"""Retrain SlaTriage on labels v2 without leakage. See docs/RETRAIN.md.

  build      freeze labels v2 and write data/retrain/ (needs data/raw, CPU)
  baselines  cross-validate the non-LLM baselines on train (CPU)
  cv         out-of-fold expert scores on train (GPU, resumable)
  select     choose and fit the judge on those scores (CPU)
  final      train the final experts on the whole train split (GPU)
  holdout    score the hold-out once (GPU)
"""

from __future__ import annotations

import argparse
import collections
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["ACCELERATE_MIXED_PRECISION"] = "no"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from slatriage.io_utils import read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from slatriage.retrain import data as D  # noqa: E402

LABELS = ROOT / "data" / "labels"
HELD = LABELS / "holdout_sources.json"
V2 = LABELS / "labels_v2.jsonl"
LOCK = LABELS / "v2" / "lock.json"


def freeze(relock: bool) -> list[dict]:
    src = LABELS / "v2_multi" / "labels_v2_multi.jsonl"
    rows = read_jsonl(src if src.exists() else V2)
    v1 = read_jsonl(LABELS / "labels_v1.jsonl")
    if [r["alert_id"] for r in rows] != [r["alert_id"] for r in v1]:
        raise SystemExit("v2 and v1 alerts differ")
    if any((a["label"] == "unknown") != (b["label"] == "unknown") or a["label_v1"] != b["label"] for a, b in zip(rows, v1)):
        raise SystemExit("v2 must score the same alerts as v1")
    new = D.labels_digest(rows)
    if LOCK.exists() and read_json(LOCK)["labels"] != new and not relock:
        raise SystemExit("labels v2 are frozen and differ from v2_multi; pass --relock only on purpose")
    write_jsonl(V2, rows)
    LOCK.parent.mkdir(exist_ok=True)
    shutil.copyfile(LABELS / "v2_draft" / "criteria.md", LOCK.parent / "criteria.md")
    if not LOCK.exists() or read_json(LOCK)["labels"] != new:
        c = collections.Counter(r["label"] for r in rows)
        write_json(LOCK, {"labels": new, "frozen": "2026-12-31", "source": "v2_multi/labels_v2_multi.jsonl",
                          "counts": dict(c), "labeling": "multi-model AI review, accepted as a whole by the team"})
    return rows


def cmd_build(a):
    rows = freeze(a.relock)
    held = D.load_holdout(HELD)
    ds = D.build(rows, held, ROOT / "data" / "raw" / "smartbugs-curated", k=a.folds)
    write_jsonl(a.data / "dataset.jsonl", ds)
    train = [r for r in ds if r["split"] == "train"]
    count = lambda part: {f: dict(collections.Counter(r["label"] for r in part if r["family"] == f)) for f in D.FAMILIES}
    meta = {"labels": D.labels_digest(rows), "folds": a.folds, "hard_detectors": D.hard_detectors(train),
            "train": count(train), "holdout": count([r for r in ds if r["split"] == "holdout"]),
            "per_fold": {f: count([r for r in train if r["fold"] == f]) for f in range(a.folds)},
            "n_train_groups": len({r["group"] for r in train}),
            "holdout_twins_in_train": sum(bool(r.get("twin_in_train")) for r in ds),
            "full_file_context": sum(r["full_file"] for r in ds)}
    write_json(a.data / "meta.json", meta)
    print(meta)



def cmd_baselines(a):
    from slatriage.retrain import baselines as B
    from slatriage.retrain.evaluate import report, table
    train, _, _ = D.load(a.data, HELD)
    res = {k: report(train, B.oof(k, train), D.hard_detectors(train)) for k in B.BASELINES}
    print(table(res))
    if a.save:
        write_json(a.save, res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "baselines", "cv", "select", "final", "holdout"])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "retrain")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "retrain")
    ap.add_argument("--folds", type=int, default=5, help="build: number of CV folds")
    ap.add_argument("--relock", action="store_true")
    ap.add_argument("--save", type=Path, help="baselines: write results here")
    ap.add_argument("--only-folds", help="cv: e.g. 0,1")
    ap.add_argument("--only-roles", help="cv: e.g. R")
    ap.add_argument("--judge", default="auto", choices=["auto", "expert", "calibrated", "blend", "stack"])
    ap.add_argument("--prior", default="logreg", choices=["detector_majority", "logreg", "random_forest"])
    for k, t in (("base", str), ("roles", str), ("epochs", int), ("lr", float), ("accum", int), ("r", int),
                 ("dropout", float), ("max_len", int), ("balance", float), ("seeds", str),
                 ("backend", str)):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, type=t, default=None)
    ap.add_argument("--no-quant", dest="quantize", action="store_false", default=None)
    a = ap.parse_args()

    if a.cmd == "build":
        return cmd_build(a)
    if a.cmd == "baselines":
        return cmd_baselines(a)
    from slatriage.retrain.pipeline import DEFAULTS, Run
    if LOCK.exists() and read_json(a.data / "meta.json")["labels"] != D.labels_digest(read_jsonl(V2)):
        raise SystemExit("data/retrain does not match labels_v2.jsonl; rerun build")
    run = Run(a.out, a.data, HELD, {k: getattr(a, k) for k in DEFAULTS if getattr(a, k) is not None})
    if a.cmd == "cv":
        run.cv([int(f) for f in a.only_folds.split(",")] if a.only_folds else None,
               a.only_roles.split(",") if a.only_roles else None)
    elif a.cmd == "select":
        run.select(a.judge, a.prior)
    elif a.cmd == "final":
        run.final()
    else:
        run.holdout()


if __name__ == "__main__":
    main()
