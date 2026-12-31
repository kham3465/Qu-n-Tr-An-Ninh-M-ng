"""Scoring for the retrain pipeline."""

from __future__ import annotations

import collections
import random

import numpy as np

from ..metrics import binary_prf


def _prf(y, p) -> dict:
    lab = lambda v: ["keep" if t else "drop" for t in v]
    m = binary_prf(lab(y), lab(p))
    m["n_keep"] = m["tp"] + m["fn"]
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}


def group_ci(y, p, groups, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """95% interval resampling whole file groups, since alerts of one file are correlated."""
    idx = collections.defaultdict(list)
    for i, g in enumerate(groups):
        idx[g].append(i)
    keys, rng, out = sorted(idx), random.Random(seed), []
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    for _ in range(n_boot):
        s = [i for _ in keys for i in idx[rng.choice(keys)]]
        d = y[s].sum() + p[s].sum()
        out.append(2 * (y[s] & p[s]).sum() / d if d else 0.0)
    out.sort()
    return [round(float(out[int(0.025 * n_boot)]), 4), round(float(out[int(0.975 * n_boot) - 1]), 4)]


def auc(y, s) -> float | None:
    from sklearn.metrics import roc_auc_score
    return round(float(roc_auc_score(y, s)), 4) if len(set(np.asarray(y).tolist())) == 2 else None


def report(rows: list[dict], scores, hard: list[str], ci: bool = True) -> dict:
    s = np.asarray(scores, float)
    y = np.array([r["label"] == "keep" for r in rows])
    p = s > 0.5
    out = {"all": {**_prf(y, p), "auc": auc(y, s)}}
    if ci:
        out["all"]["f1_ci95_by_file"] = group_ci(y, p, [r["group"] for r in rows])

    def sub(name, mask):
        mask = np.array(mask, bool)
        if mask.any():
            out[name] = {**_prf(y[mask], p[mask]), "auc": auc(y[mask], s[mask])}

    for f in "RAC":
        sub(f, [r["family"] == f for r in rows])
    sub("hard_detectors", [r["detector"] in hard for r in rows])
    sub("without_can_xem", [r.get("label_confidence") != "can_xem" for r in rows])
    if any("twin_in_train" in r for r in rows):
        sub("without_twins_in_train", [not r.get("twin_in_train") for r in rows])
    if any("near_copy_in_train" in r for r in rows):
        sub("without_near_copies", [not r.get("near_copy_in_train") for r in rows])
    if all(r.get("label_v1") in ("keep", "drop") for r in rows):
        out["on_v1_labels"] = _prf([r["label_v1"] == "keep" for r in rows], p)
    return out


def table(results: dict[str, dict]) -> str:
    cols = ["all", "R", "A", "C", "hard_detectors", "on_v1_labels"]
    if any("without_near_copies" in r for r in results.values()):
        cols.insert(5, "without_near_copies")
    lines = ["| model | " + " | ".join(cols) + " | 95% CI | TP/FP/FN |", "|" + "---|" * (len(cols) + 3)]
    for name, r in results.items():
        a = r["all"]
        cells = [f"{r[c]['f1']:.3f}" if c in r else "-" for c in cols]
        ci = a.get("f1_ci95_by_file")
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {f'{ci[0]:.2f}-{ci[1]:.2f}' if ci else '-'} | "
                     f"{a['tp']}/{a['fp']}/{a['fn']} |")
    return "\n".join(lines)
