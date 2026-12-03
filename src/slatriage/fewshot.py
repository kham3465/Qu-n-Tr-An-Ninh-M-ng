"""In-context examples for the 7B base (configs F / FB).

Purpose: separate what LoRA adds from what plain labelled examples add. The demos are drawn from the
same Curated labels that feed SFT, never from hold-out files, and use the same prompt and answer
format as the SFT targets (`prompts.training_record`), so E vs F differs only in how the labels
reach the model: weights (LoRA) or context (few-shot).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .io_utils import iter_jsonl
from .prompts import expert_user, single_prompt_user
from .schema import Alert

FAMILIES = ("R", "A", "C")
DEMO_DESC_CHARS = 250
DEMO_SNIP_CHARS = 400
DEFAULT_SHOTS = 4
# Longer prompts need more room than the 2048-token default used for zero-shot runs.
# Measured on Kaggle T4: k=4 demos + query reach ~3.3-3.4k tokens, so 3072 truncated the
# system prompt/first demos (left truncation). 6144 fixed that but OOM'd on T4 (6.5k-token alert,
# SDPA prefill). 4608 is memory-safe; alerts that still do not fit run with fewer demos
# (counted as n_shot_reduced_prompts in the report) rather than cutting the system prompt.
FEWSHOT_INPUT_CAP = 4608


def _clip(text: Any, n: int) -> str:
    s = str(text or "")
    return s if len(s) <= n else s[:n] + "\n..."


def _demo_alert(row: dict[str, Any]) -> Alert:
    """Row -> Alert with shorter text so k demos fit the context window."""
    r = dict(row)
    r["description"] = _clip(r.get("description"), DEMO_DESC_CHARS)
    r["snippet"] = _clip(r.get("snippet"), DEMO_SNIP_CHARS)
    return Alert.from_dict(r)


def _answer(row: dict[str, Any], alert: Alert) -> dict[str, Any]:
    fam = row.get("family") or "R"
    label = row["label"]
    return {
        "alert_id": alert.alert_id,
        "decision": label,
        "line": alert.lines[0] if alert.lines else None,
        # Same wording as the SFT target, so LoRA and few-shot see identical supervision.
        "reason": f"Labeled {label} for family {fam}.",
    }


def expert_pair(row: dict[str, Any]) -> tuple[str, str]:
    """One demo in the per-alert expert format (config F)."""
    alert = _demo_alert(row)
    return expert_user(alert), json.dumps(_answer(row, alert), ensure_ascii=False)


def single_pair(row: dict[str, Any]) -> tuple[str, str]:
    """One demo in the single-prompt array format (config FB)."""
    alert = _demo_alert(row)
    return single_prompt_user([alert]), json.dumps([_answer(row, alert)], ensure_ascii=False)


def load_demo_pool(labels_path: str | Path, exclude_sources: set[str] | None = None) -> list[dict[str, Any]]:
    """keep/drop rows of RAC from labels_v1, minus hold-out files (never demo what we score)."""
    pool = []
    for row in iter_jsonl(labels_path):
        if row.get("label") not in ("keep", "drop") or row.get("family") not in FAMILIES:
            continue
        if exclude_sources and str(row.get("source") or "") in exclude_sources:
            continue
        pool.append(row)
    return pool


def _first_line_visible(row: dict[str, Any]) -> bool:
    """True if the flagged line is inside the clipped snippet; otherwise the demo teaches nothing."""
    lines = row.get("lines") or []
    if not lines:
        return False
    head = str(row.get("snippet") or "")[:DEMO_SNIP_CHARS]
    prefix = f"{lines[0]}:"
    return any(ln.strip().startswith(prefix) for ln in head.splitlines())


def select_shots(
    pool: list[dict[str, Any]],
    family: str,
    k: int,
    *,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """k demos for one family: balanced keep/drop, distinct detectors/files first, deterministic.

    Order alternates keep/drop so the last demo is not always the same class (recency bias).
    """
    if k <= 0:
        return []
    rng = random.Random(f"{seed}:{family}")
    by_label: dict[str, list[dict[str, Any]]] = {"keep": [], "drop": []}
    for r in pool:
        if r.get("family") == family:
            by_label[r["label"]].append(r)
    n_keep = k // 2 + (k % 2)  # odd k: one extra keep, the rarer class in A
    quota = {"keep": n_keep, "drop": k - n_keep}
    picked: dict[str, list[dict[str, Any]]] = {}
    for label, rows in by_label.items():
        rows = sorted(rows, key=lambda r: str(r.get("alert_id")))
        rng.shuffle(rows)
        rows.sort(key=lambda r: not _first_line_visible(r))  # stable: visible demos first
        chosen: list[dict[str, Any]] = []
        seen_det: set[str] = set()
        seen_src: set[str] = set()
        for r in rows:  # pass 1: new detector and new file
            if len(chosen) >= quota[label]:
                break
            if r.get("detector") in seen_det or r.get("source") in seen_src:
                continue
            chosen.append(r)
            seen_det.add(str(r.get("detector")))
            seen_src.add(str(r.get("source")))
        for r in rows:  # pass 2: fill up
            if len(chosen) >= quota[label]:
                break
            if r not in chosen:
                chosen.append(r)
        picked[label] = chosen
    out: list[dict[str, Any]] = []
    keeps, drops = list(picked.get("keep", [])), list(picked.get("drop", []))
    while keeps or drops:
        if drops:
            out.append(drops.pop(0))
        if keeps:
            out.append(keeps.pop(0))
    return out


class ShotBank:
    """Fixed demos per family. The same demos are used for every scored alert (no per-query cherry-picking)."""

    def __init__(self, by_family: dict[str, list[dict[str, Any]]], *, k: int, seed: int = 0):
        self.by_family = by_family
        self.k = k
        self.seed = seed

    def _rows(self, family: str | None, exclude_id: str | None) -> list[dict[str, Any]]:
        # A scored alert must never see itself as a demo (only matters when scoring train files).
        return [r for r in self.by_family.get(family or "", []) if not exclude_id or r.get("alert_id") != exclude_id]

    def expert(self, family: str | None, exclude_id: str | None = None) -> list[tuple[str, str]]:
        return [expert_pair(r) for r in self._rows(family, exclude_id)]

    def single(self, family: str | None, exclude_id: str | None = None) -> list[tuple[str, str]]:
        return [single_pair(r) for r in self._rows(family, exclude_id)]

    def describe(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "seed": self.seed,
            "demos": {
                fam: [
                    {"alert_id": r.get("alert_id"), "detector": r.get("detector"), "label": r.get("label"),
                     "source": r.get("source")}
                    for r in rows
                ]
                for fam, rows in self.by_family.items()
            },
        }


def build_shot_bank(
    labels_path: str | Path,
    *,
    k: int = DEFAULT_SHOTS,
    seed: int = 0,
    exclude_sources: set[str] | None = None,
) -> ShotBank:
    pool = load_demo_pool(labels_path, exclude_sources)
    by_family = {fam: select_shots(pool, fam, k, seed=seed) for fam in FAMILIES}
    return ShotBank(by_family, k=k, seed=seed)
