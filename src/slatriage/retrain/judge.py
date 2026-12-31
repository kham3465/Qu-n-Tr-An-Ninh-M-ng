"""Judge: combines out-of-fold expert scores with a non-LLM prior.

It only decides keep/drop for alerts that already exist, so it cannot invent findings.
The variant is chosen by nested cross-validation inside the training split.
"""

from __future__ import annotations

import numpy as np

from .baselines import logit

VARIANTS = ("expert", "calibrated", "blend", "stack")


def _sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def _lr(X, y, C=1.0):
    from sklearn.linear_model import LogisticRegression
    if len(set(y.tolist())) < 2:
        return None
    m = LogisticRegression(C=C, max_iter=5000).fit(X, y)
    return {"w": m.coef_[0].tolist(), "b": float(m.intercept_[0])}


def _apply(m, X, fallback):
    return np.asarray(fallback, float) if m is None else X @ np.array(m["w"]) + m["b"]


def f1(y, pred) -> float:
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp = (y & pred).sum()
    d = y.sum() + pred.sum()
    return float(2 * tp / d) if d else 0.0


def logloss(y, p) -> float:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _fam(fams):
    return np.array([[f == k for k in "RAC"] for f in fams], float).reshape(-1, 3)


def fit(variant: str, expert, prior, fams, y) -> dict:
    """`expert` holds logit margins (NaN where the family has no expert); `prior` holds probabilities."""
    expert, z, fams, y = np.asarray(expert, float), logit(prior), np.asarray(fams), np.asarray(y, int)
    has = ~np.isnan(expert)
    j = {"variant": variant, "threshold": 0.5}
    if variant == "expert" or not has.any():
        return j
    e, zz, F, yy = expert[has], z[has], _fam(fams[has]), y[has]
    if variant in ("calibrated", "blend"):
        j["cal"] = _lr(np.c_[e, F], yy)
    if variant == "blend":
        c = _apply(j["cal"], np.c_[e, F], e)
        grid = [i / 10 for i in range(11)]
        j["alpha"] = min(grid, key=lambda a: logloss(yy, _sig(a * c + (1 - a) * zz)))
    if variant == "stack":
        j["stack"] = _lr(np.c_[e, zz, F], yy)
    return j


def predict(j: dict, expert, prior, fams) -> np.ndarray:
    expert, prior = np.asarray(expert, float), np.asarray(prior, float)
    out = prior.copy()
    has = ~np.isnan(expert)
    if not has.any():
        return out
    e, z, F = expert[has], logit(prior[has]), _fam(np.asarray(fams)[has])
    v = j["variant"]
    if v == "expert":
        s = e
    elif v == "calibrated":
        s = _apply(j.get("cal"), np.c_[e, F], e)
    elif v == "blend":
        a = j.get("alpha", 0.0)
        s = a * _apply(j.get("cal"), np.c_[e, F], e) + (1 - a) * z
    else:
        s = _apply(j.get("stack"), np.c_[e, z, F], e)
    out[has] = _sig(s)
    return out


def nested(variant, expert, prior, fams, y, folds) -> np.ndarray:
    expert, prior, fams, y, folds = map(np.asarray, (expert, prior, fams, y, folds))
    out = np.zeros(len(y))
    for f in np.unique(folds):
        te = folds == f
        out[te] = predict(fit(variant, expert[~te], prior[~te], fams[~te], y[~te]), expert[te], prior[te], fams[te])
    return out


def select(expert, prior, fams, y, folds, variant: str = "auto") -> tuple[dict, dict, dict]:
    """Returns the fitted judge, the nested scores of every variant and their nested predictions."""
    preds = {v: nested(v, expert, prior, fams, y, folds) for v in VARIANTS}
    table = {v: {"f1": round(f1(y, p > 0.5), 4), "logloss": round(logloss(np.asarray(y), p), 4)}
             for v, p in preds.items()}
    if variant == "auto":
        # Differences under 0.01 F1 are about one alert; prefer the better calibrated variant then.
        best = max(t["f1"] for t in table.values())
        variant = min((v for v in VARIANTS if table[v]["f1"] >= best - 0.01), key=lambda v: table[v]["logloss"])
    return fit(variant, expert, prior, fams, y), table, preds
