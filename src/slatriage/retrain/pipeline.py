"""Cross-validation on train, judge selection, final training and one-shot hold-out scoring."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..io_utils import read_json, read_jsonl, write_json, write_jsonl
from . import baselines as B
from . import judge as J
from .data import FAMILIES, LeakageError, assert_trainable, digest, hard_detectors, load
from .evaluate import report, table

DEFAULTS = {"base": "Qwen/Qwen2.5-Coder-7B-Instruct", "roles": "R,A,C", "epochs": 3, "lr": 1e-4, "accum": 4,
            "r": 16, "dropout": 0.05, "max_len": 2048, "balance": 0.5, "seeds": "0",
            "backend": "hf", "quantize": True}


def roles_of(cfg) -> dict[str, tuple[str, ...]]:
    """'R,A,C' = one expert per family; 'M' = one shared expert; families left out use the prior only."""
    out = {}
    for r in filter(None, cfg["roles"].split(",")):
        if r not in (*FAMILIES, "M"):
            raise SystemExit(f"unknown role {r}")
        out[r] = FAMILIES if r == "M" else (r,)
    covered = [f for v in out.values() for f in v]
    if len(covered) != len(set(covered)):
        raise SystemExit("a family is assigned to more than one role")
    return out


class Run:
    def __init__(self, out: Path, data_dir: Path, held_path: Path, cfg: dict | None = None):
        self.out, self.data_dir = Path(out), Path(data_dir)
        self.train, self.test, self.held = load(self.data_dir, held_path)
        assert_trainable(self.train, self.held)
        self.hard = hard_detectors(self.train)
        path = self.out / "config.json"
        if path.exists():
            saved = read_json(path)
            diff = {k: v for k, v in (cfg or {}).items() if saved["cfg"].get(k) != v}
            if diff:
                raise SystemExit(f"{self.out} was started with another config ({diff}); use a new --out")
            self.cfg = saved["cfg"]
            if saved["data"] != self._data_id():
                raise SystemExit("dataset changed since this run started; use a new --out")
        else:
            self.cfg = {**DEFAULTS, **(cfg or {})}
            roles_of(self.cfg)
            write_json(path, {"cfg": self.cfg, "data": self._data_id()})
        self.roles = roles_of(self.cfg)
        self.seeds = [int(s) for s in str(self.cfg["seeds"]).split(",")]
        self.folds = sorted({r["fold"] for r in self.train})
        self._expert = None

    def _data_id(self):
        return digest([[r["alert_id"], r["label"], r["fold"], r["code"], r["description"]] for r in self.train + self.test])

    @property
    def expert(self):
        if self._expert is None:
            from .expert import HFExpert, MockExpert
            if self.cfg["backend"] == "hf" and self.cfg["quantize"]:
                from ..train_qlora import require_cuda
                require_cuda()
            self._expert = (MockExpert if self.cfg["backend"] == "mock" else HFExpert)(self.cfg)
        return self._expert

    def _mine(self, role, rows):
        return [r for r in rows if r["family"] in self.roles[role]]

    def _fit(self, role, seed, rows, forbidden=()):
        assert_trainable(rows, self.held, forbidden)
        self.expert.reset(seed)
        return self.expert.train(rows, seed)

    @staticmethod
    def _scores(rows, s):
        return {r["alert_id"]: v for r, v in zip(rows, s)}

    # ---- stage 1: out-of-fold scores on train -------------------------------------------------
    def zero_shot(self, rows, name):
        path = self.out / f"zeroshot_{name}.json"
        if not path.exists():
            print(f"[zero-shot] {name} n={len(rows)}", flush=True)
            self.expert.release()
            write_json(path, self._scores(rows, self.expert.score(rows, use_base=True)))
        return read_json(path)

    def cv(self, only_folds=None, only_roles=None):
        print(f"train={len(self.train)} alerts; {len(self.held)} hold-out files ({len(self.test)} alerts) excluded",
              flush=True)
        self.zero_shot(self.train, "train")
        for seed in self.seeds:
            for f in self.folds:
                if only_folds is not None and f not in only_folds:
                    continue
                for role in self.roles:
                    if only_roles and role not in only_roles:
                        continue
                    path = self.out / "cv" / f"{role}_f{f}_s{seed}.json"
                    if path.exists():
                        continue
                    tr = self._mine(role, [r for r in self.train if r["fold"] != f])
                    va = self._mine(role, [r for r in self.train if r["fold"] == f])
                    print(f"[cv] {role} fold={f} seed={seed} train={len(tr)} val={len(va)}", flush=True)
                    t0 = time.time()
                    hist = self._fit(role, seed, tr, va)
                    write_json(path, {"scores": self._scores(va, self.expert.score(va)), "loss": hist,
                                      "seconds": round(time.time() - t0), "n_truncated": self.expert.n_cut,
                                      "train_ids": digest(sorted(r["alert_id"] for r in tr))})

    def _collect(self, rows, pattern):
        """Mean expert margin over seeds; NaN for families without an expert."""
        acc = {}
        for seed in self.seeds:
            for role in self.roles:
                for key in pattern(role, seed):
                    path = self.out / key
                    if not path.exists():
                        raise SystemExit(f"missing {path}; finish the previous stage first")
                    for k, v in read_json(path)["scores"].items():
                        acc.setdefault(k, []).append(v)
        return np.array([np.mean(acc[r["alert_id"]]) if r["alert_id"] in acc else np.nan for r in rows])

    def oof_expert(self):
        return self._collect(self.train, lambda role, s: [f"cv/{role}_f{f}_s{s}.json" for f in self.folds])

    # ---- stage 2: choose the judge on train only ----------------------------------------------
    def select(self, variant="auto", prior="logreg"):
        if (self.out / "holdout" / "lock.json").exists():
            raise SystemExit("hold-out already scored for this run; the judge is frozen")
        y, fams, folds = B.y_of(self.train), [r["family"] for r in self.train], [r["fold"] for r in self.train]
        base = {k: B.oof(k, self.train) for k in B.BASELINES}
        e = self.oof_expert()
        judge, sel, preds = J.select(e, base[prior], fams, y, folds, variant)
        judge.update(prior=prior, selection=variant, hard_detectors=self.hard)
        zs = self.zero_shot(self.train, "train")
        res = {k: report(self.train, v, self.hard) for k, v in base.items()}
        res["zero_shot"] = report(self.train, J._sig(np.array([zs[r["alert_id"]] for r in self.train])), self.hard)
        res.update({f"judge_{v}": report(self.train, p, self.hard) for v, p in preds.items()})
        write_json(self.out / "judge.json", judge)
        write_json(self.out / "cv_report.json", {"selected": judge["variant"], "selection": sel, "results": res})
        md = (f"# Cross-validation on train ({len(self.train)} alerts, {len(self.folds)} grouped folds)\n\n"
              f"Selected judge: **{judge['variant']}** (prior: {prior}). Hard detectors: {', '.join(self.hard)}.\n\n"
              + table(res) + "\n")
        (self.out / "cv_report.md").write_text(md, encoding="utf-8")
        write_jsonl(self.out / "cv_oof.jsonl", [
            {"alert_id": r["alert_id"], "fold": r["fold"], "label": r["label"],
             "expert": None if np.isnan(e[i]) else float(e[i]), "prior": float(base[prior][i]),
             "judge": float(preds[judge["variant"]][i])} for i, r in enumerate(self.train)])
        print(md)
        return judge

    # ---- stage 3: final experts on the whole train split --------------------------------------
    def _judge(self):
        path = self.out / "judge.json"
        if not path.exists():
            raise SystemExit("run `select` before training the final experts")
        return read_json(path)

    def final(self):
        self._judge()
        for seed in self.seeds:
            for role in self.roles:
                path = self.out / "final" / f"{role}_s{seed}"
                if (path / "done.json").exists():
                    continue
                rows = self._mine(role, self.train)
                print(f"[final] {role} seed={seed} n={len(rows)}", flush=True)
                hist = self._fit(role, seed, rows)
                self.expert.save(path)
                write_json(path / "done.json", {"loss": hist, "n": len(rows),
                                                "train_sources": sorted({r["source"] for r in rows})})

    # ---- stage 4: hold-out, once --------------------------------------------------------------
    def holdout(self):
        judge, d = self._judge(), self.out / "holdout"
        lock = {"judge": digest(judge), "data": self._data_id(), "cfg": digest(self.cfg)}
        if (d / "lock.json").exists():
            old = read_json(d / "lock.json")
            if {k: old.get(k) for k in lock} != lock:
                raise SystemExit("hold-out was already scored with a different setup")
            if (d / "report.json").exists():
                print("hold-out already scored; showing the saved report")
                print((d / "report.md").read_text(encoding="utf-8"))
                return read_json(d / "report.json")
        for seed in self.seeds:
            for role in self.roles:
                done = self.out / "final" / f"{role}_s{seed}" / "done.json"
                if not done.exists():
                    raise SystemExit("run `final` first")
                if set(read_json(done)["train_sources"]) & self.held:
                    raise LeakageError(f"{done.parent} was trained on hold-out files")
        write_json(d / "lock.json", {**lock, "time": time.strftime("%Y-%m-%d %H:%M:%S")})

        blind = [{k: v for k, v in r.items() if k not in ("label", "label_v1", "label_confidence")} for r in self.test]
        zs = self.zero_shot(blind, "holdout")
        for seed in self.seeds:
            for role in self.roles:
                path = d / f"{role}_s{seed}.json"
                if not path.exists():
                    rows = self._mine(role, blind)
                    self.expert.load(self.out / "final" / f"{role}_s{seed}")
                    write_json(path, {"scores": self._scores(rows, self.expert.score(rows))})
        e = self._collect(self.test, lambda role, s: [f"holdout/{role}_s{s}.json"])
        assert_trainable(self.train, self.held)
        base = {k: m().fit(self.train).predict(blind) for k, m in B.BASELINES.items()}
        fams = [r["family"] for r in self.test]
        prior = base[judge["prior"]]
        scores = {**base, "zero_shot": J._sig(np.array([zs[r["alert_id"]] for r in self.test])),
                  "expert_only": J.predict({"variant": "expert"}, e, prior, fams),
                  f"slatriage_v2 ({judge['variant']})": J.predict(judge, e, prior, fams)}
        res = {k: report(self.test, v, self.hard) for k, v in scores.items()}
        final = list(scores.values())[-1]
        write_jsonl(d / "pred_retrain.jsonl", [
            {"alert_id": r["alert_id"], "source": r["source"], "family": r["family"], "detector": r["detector"],
             "decision": "keep" if final[i] > 0.5 else "drop", "score": round(float(final[i]), 5),
             "expert": None if np.isnan(e[i]) else float(e[i]), "prior": round(float(prior[i]), 5)}
            for i, r in enumerate(self.test)])
        md = (f"# Hold-out ({len(self.test)} alerts, labels v2)\n\nJudge `{judge['variant']}` chosen on train CV. "
              f"Seeds: {self.cfg['seeds']}. Roles: {self.cfg['roles']}.\n\n" + table(res) + "\n")
        if self.cfg["backend"] == "mock":
            md = "MOCK BACKEND - NOT A RESULT\n\n" + md
        (d / "report.md").write_text(md, encoding="utf-8")
        write_json(d / "report.json", {"config": self.cfg, "judge": judge, "results": res})
        print(md)
        return read_json(d / "report.json")
