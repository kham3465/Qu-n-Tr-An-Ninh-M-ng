"""Inputs and SFT samples for the original four-LoRA council (slatriage.council).

`strict` feeds the original prompts and the original SolidiFI samples, minus copies of hold-out code.
`clean` keeps the same roles, JSON answers and Judge, but shows the cleaned context of
data/retrain/dataset.jsonl, the v2 criteria and short opaque alert ids.
"""

from __future__ import annotations

import collections
import json
import random
import re
from pathlib import Path

from .. import dataset as legacy
from .. import prompts as P
from ..fewshot import FAMILIES, ShotBank, select_shots
from ..io_utils import read_jsonl
from ..schema import Alert, ExpertDecision
from .prompts import CRITERIA

DEMO_DESC, DEMO_CODE = 300, 900


class CleanStyle:
    def criteria(self, family: str | None) -> str:
        return CRITERIA[family] if family else "\n".join(CRITERIA[f] for f in FAMILIES)

    def alert_block(self, a: Alert) -> str:
        head = json.dumps({"alert_id": a.alert_id, "detector": a.detector, "family": a.family,
                           "lines": a.lines, "description": a.description}, ensure_ascii=False)
        return f"{head}\nSource code (lines marked > are referenced by the alert):\n{a.snippet}"


def style_of(preset: str):
    return P.use_style(CleanStyle() if preset == "clean" else None)


def attach(rows: list[dict], labels: list[dict]) -> list[dict]:
    """Add the original Slither fields to dataset rows and number the alerts inside each file."""
    by_id = {x["alert_id"]: x for x in labels}
    seen = collections.Counter()
    out = []
    for r in rows:
        x = by_id.get(r["alert_id"])
        if x is None and r.get("split") != "aux":
            raise SystemExit(f"{r['alert_id']}: dataset row is not in labels_v2")
        if x is not None and (x["label"] != r["label"] or x["source"] != r["source"]):
            raise SystemExit(f"{r['alert_id']}: dataset and labels_v2 disagree")
        seen[r["source"]] += 1
        lines = list(x["lines"]) if x else [r["line"]]
        raw = {k: x.get(k) for k in ("alert_id", "detector", "family", "lines", "source", "description",
                                     "snippet", "impact", "confidence")} if x else {}
        out.append({**r, "lines": lines, "raw": raw, "pid": f"a{seen[r['source']]}"})
    return out


def to_alert(r: dict, preset: str) -> Alert:
    """What the council sees. Labels are never copied."""
    if preset == "strict":
        return Alert.from_dict(r["raw"])
    return Alert(alert_id=r["pid"], detector=r["detector"], family=r["family"], lines=r["lines"][:1],
                 source="", description=r["description"], snippet=r["code"])


def by_source(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["source"], []).append(r)
    return out


def _chat(system: str, user: str, assistant: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user},
            {"role": "assistant", "content": assistant}]


def expert_samples(rows: list[dict], preset: str) -> list[dict]:
    out = []
    with style_of(preset):
        for r in rows:
            if preset == "strict":
                rec = P.training_record(legacy.compact_alert(r["raw"]), r["label"])
            else:
                rec = P.training_record(to_alert(r, preset).to_dict(), r["label"])
            out.append({"messages": _chat(rec["system"], rec["user"], rec["assistant"]), "family": r["family"],
                        "alert_id": r["alert_id"], "label": r["label"], "source": r["source"], "split": r["split"]})
    return out


def _judge_sample(chunk: list[dict], seed: int, tag: str, mixed: bool = False) -> dict:
    """Same rule as dataset._judge_rows; ids and reasons look like the ones seen at inference."""
    chunk = sorted(chunk, key=lambda r: r["pid_n"])
    experts, alerts = [], []
    for r in chunk:
        a = to_alert({**r, "pid": f"a{r['pid_n']}"}, "clean")
        e = legacy._simulated_expert({**a.to_dict(), "alert_id": f"{tag}:{r['alert_id']}", "label": r["label"]},
                                     noise=legacy.EXPERT_NOISE, seed=seed)
        e.alert_id = a.alert_id
        e.reason = f"Labeled {e.decision} for family {r['family']}."
        experts.append(e)
        alerts.append(a)
    experts.sort(key=lambda e: FAMILIES.index(e.family))  # council._run_experts goes family by family
    findings = [{"alert_id": e.alert_id, "detector": e.detector, "line": e.line, "decision": "keep"}
                for e in experts if e.decision == "keep"]
    return {"messages": _chat(P.judge_system(forbid_invent=True), P.judge_user(experts, alerts),
                              json.dumps({"findings": findings, "invented_count": 0}, ensure_ascii=False)),
            "family": "J", "source": chunk[0]["source"], "sources": sorted({r["source"] for r in chunk}),
            "alert_ids": [r["alert_id"] for r in chunk], "split": "mixed" if mixed else chunk[0]["split"]}


def judge_samples(rows: list[dict], preset: str, seed: int = 0, extra: int = 120) -> list[dict]:
    size = legacy.MAX_JUDGE_ITEMS
    if preset == "strict":
        out = legacy._judge_rows({s: [{**r["raw"], "label": r["label"]} for r in g] for s, g in by_source(rows).items()},
                                 max_items=size, noise=legacy.EXPERT_NOISE, seed=seed)
        return [{**s, "alert_ids": [e["alert_id"] for e in _judge_parts(s)[0]]} for s in out]
    real = [r for r in rows if r["split"] == "train"]
    out = []
    for g in by_source(real).values():
        g = [{**r, "pid_n": i + 1} for i, r in enumerate(g)]
        out += [_judge_sample(g[i:i + size], seed, "f") for i in range(0, len(g), size)]
    # Most files hold one or two alerts. Mixed groups show the Judge longer lists with several keeps.
    rng = random.Random(seed)
    for k in range(extra):
        n = rng.randint(2, size)
        start = rng.choice([0, 0, 0, size * rng.randint(1, 6)])
        pick = [{**r, "pid_n": start + i + 1} for i, r in enumerate(rng.sample(rows, min(n, len(rows))))]
        out.append(_judge_sample(pick, seed, f"m{k}", mixed=True))
    return out


def _judge_parts(s: dict) -> tuple[list[dict], list[dict]]:
    e, a = s["messages"][1]["content"].split("Expert decisions:\n", 1)[1].split("\n\nOriginal alerts:", 1)
    return json.loads(e), json.loads(a.rsplit("\n", 1)[0])


def legacy_solidifi(sft_dir: Path, role: str, banned=(), banned_rx=None) -> list[dict]:
    """Original SolidiFI samples without `banned` alerts and without prompts that show their code."""
    path = Path(sft_dir) / f"sft_solidifi_{role}.jsonl"
    rows = read_jsonl(path)
    if not rows:
        raise SystemExit(f"missing {path}")
    out = []
    for r in rows:
        r = {**r, "split": "aux"}
        user = r["messages"][1]["content"]
        if role != "J":
            if r["alert_id"] in banned or (banned_rx is not None and banned_rx.search(user)):
                continue
            m = re.search(r'"source": "([^"]+)"', user)
            out.append({**r, "source": r.get("source") or (m.group(1) if m else "")})
            continue
        experts, alerts = _judge_parts(r)
        keep = [e for e in experts if e["alert_id"] not in banned]
        if not keep:
            continue
        if len(keep) < len(experts):
            ans = json.loads(r["messages"][2]["content"])
            ans["findings"] = [f for f in ans["findings"] if f["alert_id"] not in banned]
            text = P.judge_user([ExpertDecision(**e) for e in keep],
                                [Alert.from_dict(a) for a in alerts if a["alert_id"] not in banned])
            r["messages"] = _chat(r["messages"][0]["content"], text, json.dumps(ans, ensure_ascii=False))
        out.append({**r, "alert_ids": [e["alert_id"] for e in keep]})
    return out


def short_code(code: str, budget: int = DEMO_CODE) -> str:
    """Keep the marked lines and their neighbours for few-shot demos."""
    if len(code) <= budget:
        return code
    lines = [ln for ln in code.split("\n") if re.match(r"[ >]\d+:", ln)]
    marks = [i for i, ln in enumerate(lines) if ln.startswith(">")] or [0]
    keep = set(marks[:8])
    size = sum(len(lines[i]) + 1 for i in keep)
    for d in range(1, len(lines)):
        for i in sorted({j for m in marks[:8] for j in (m - d, m + d)} - keep):
            if 0 <= i < len(lines) and size + len(lines[i]) < budget:
                keep.add(i)
                size += len(lines[i]) + 1
        if size > budget - 40:
            break
    out, prev = [], None
    for i in sorted(keep):
        if prev is not None and i > prev + 1:
            out.append("  ...")
        out.append(lines[i])
        prev = i
    return "\n".join(out)


def _demo(r: dict, i: int, preset: str) -> dict:
    if preset == "strict":
        return {**r["raw"], "label": r["label"]}
    desc = r["description"] if len(r["description"]) <= DEMO_DESC else r["description"][:DEMO_DESC] + "\n..."
    a = to_alert({**r, "pid": f"d{i}", "description": desc, "code": short_code(r["code"])}, preset)
    return {**a.to_dict(), "label": r["label"], "source": r["source"], "origin": r["alert_id"]}


class CleanBank(ShotBank):
    def _pair(self, r):
        a = Alert.from_dict(r)
        ans = {"alert_id": a.alert_id, "decision": r["label"], "line": a.lines[0] if a.lines else None,
               "reason": f"Labeled {r['label']} for family {a.family}."}
        return a, ans

    def expert(self, family, exclude_id=None):
        return [(P.expert_user(a), json.dumps(ans, ensure_ascii=False))
                for a, ans in map(self._pair, self._rows(family, exclude_id))]

    def single(self, family, exclude_id=None):
        return [(P.single_prompt_user([a]), json.dumps([ans], ensure_ascii=False))
                for a, ans in map(self._pair, self._rows(family, exclude_id))]

    def describe(self):
        d = super().describe()
        for f, rows in self.by_family.items():
            for item, r in zip(d["demos"][f], rows):
                item["alert_id"] = r["origin"]
        return d


def shot_bank(rows: list[dict], preset: str, k: int = 4, seed: int = 0) -> ShotBank:
    if preset == "strict":
        pool = [_demo(r, 0, preset) for r in rows]
        return ShotBank({f: select_shots(pool, f, k, seed=seed) for f in FAMILIES}, k=k, seed=seed)
    # Prefer demos whose whole context fits.
    pool = [{**r, "snippet": f"{r['lines'][0]}:" if r["lines"] and len(r["code"]) <= DEMO_CODE else ""} for r in rows]
    return CleanBank({f: [_demo(r, i + 1, preset) for i, r in enumerate(select_shots(pool, f, k, seed=seed))]
                      for f in FAMILIES}, k=k, seed=seed)
