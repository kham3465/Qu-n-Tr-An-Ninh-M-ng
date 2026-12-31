"""Non-LLM reference models, fitted on exactly the same folds as the experts."""

from __future__ import annotations

import collections
import math
import re

import numpy as np

IMPACT = {"Informational": 0, "Optimization": 0, "Low": 1, "Medium": 2, "High": 3}
CONF = {"Low": 0, "Medium": 1, "High": 2}
# Keyword list of the group's earlier non-LLM baseline (feature group G4), applied to cleaned text.
PATTERNS = [re.compile(p, re.I) for p in (
    r"\.call\.value\s*\(|\.call\s*\{[^}]*value", r"\.send\s*\(", r"\.transfer\s*\(", r"delegatecall",
    r"tx\.origin", r"selfdestruct|suicide", r"\brequire\s*\(", r"\bassert\s*\(",
    r"onlyOwner|onlyowner|msg\.sender\s*==\s*owner", r"msg\.sender", r"\.call\s*\(|\.call\s*\{",
)]


def y_of(rows) -> np.ndarray:
    return np.array([r["label"] == "keep" for r in rows], dtype=int)


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 0.02, 0.98)
    return np.log(p / (1 - p))


class KeepAll:
    def fit(self, rows):
        return self

    def predict(self, rows):
        return np.ones(len(rows))


class DetectorMajority:
    """Smoothed keep rate of each detector; unseen detectors fall back to their family's rate."""

    def fit(self, rows):
        self.det, self.fam = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0])
        for r in rows:
            for c in (self.det[r["detector"]], self.fam[r["family"]]):
                c[0] += r["label"] == "keep"
                c[1] += 1
        return self

    def predict(self, rows):
        out = []
        for r in rows:
            k, n = self.fam[r["family"]]
            prior = (k + 1) / (n + 2)
            k, n = self.det[r["detector"]]
            out.append((k + prior) / (n + 1))
        return np.array(out)


class Features:
    def __init__(self, det_scale: float = 1.0):
        self.det_scale = det_scale  # >1 shrinks detector weights less than keyword weights

    def fit(self, rows):
        self.dets = sorted({r["detector"] for r in rows})
        return self

    def transform(self, rows):
        out = []
        for r in rows:
            text = r["scope"] + "\n" + r["description"]
            out.append([self.det_scale * (r["detector"] == d) for d in self.dets]
                       + [float(r["family"] == f) for f in "RAC"]
                       + [math.log1p(v) for v in (
                           IMPACT.get(r.get("impact"), 0), CONF.get(r.get("confidence"), 0), r["n_lines"],
                           *[len(p.findall(text)) for p in PATTERNS], len(text), text.count("\n"))])
        return np.array(out, dtype=float)


class _Sk:
    det_scale = 1.0

    def _make(self):
        raise NotImplementedError

    def fit(self, rows):
        self.f = Features(self.det_scale).fit(rows)
        self.m = self._make().fit(self.f.transform(rows), y_of(rows))
        return self

    def predict(self, rows):
        return self.m.predict_proba(self.f.transform(rows))[:, 1]


class LogReg(_Sk):
    det_scale = 3.0
    def _make(self):
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=1.0, max_iter=5000)


class Forest(_Sk):
    def _make(self):
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, random_state=0, n_jobs=2)


BASELINES = {"keep_all": KeepAll, "detector_majority": DetectorMajority, "logreg": LogReg, "random_forest": Forest}


def oof(kind: str, train: list[dict]) -> np.ndarray:
    out = np.zeros(len(train))
    folds = np.array([r["fold"] for r in train])
    for f in sorted(set(folds.tolist())):
        tr = [r for r in train if r["fold"] != f]
        te = [r for r in train if r["fold"] == f]
        out[folds == f] = BASELINES[kind]().fit(tr).predict(te)
    return out
