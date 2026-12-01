"""FPShield triage agent: LLM API + chain-of-thought false-positive filtering."""
from __future__ import annotations

from typing import Any

from .llm import LLMBackend, extract_json_object
from .fpshield_prompts import (
    fpshield_batch_system,
    fpshield_batch_user,
    fpshield_system,
    fpshield_user,
)
from .schema import Alert

BATCH_SIZE = 4  # alerts per API call in batch mode


class FPShieldAgent:
    """Triage Slither alerts using an API-backed LLM with FPShield-style CoT prompts.

    mode="per_family": one API call per alert, family-scoped system prompt (more focused, higher cost)
    mode="batch": one API call per BATCH_SIZE alerts (cheaper, less focused)
    """

    def __init__(self, llm: LLMBackend, *, mode: str = "per_family"):
        if mode not in ("per_family", "batch"):
            raise ValueError(f"mode must be 'per_family' or 'batch', got {mode!r}")
        self.llm = llm
        self.mode = mode

    def triage_one(self, alert: Alert) -> dict[str, Any]:
        family = alert.family or "R"
        raw = self.llm.generate(
            fpshield_system(family),
            fpshield_user(alert),
            temperature=0.0,
            max_new_tokens=512,
        )
        return _parse_one(raw, alert)

    def triage_batch(self, alerts: list[Alert]) -> list[dict[str, Any]]:
        if not alerts:
            return []
        if self.mode == "per_family":
            return [self.triage_one(a) for a in alerts]
        out: list[dict[str, Any]] = []
        for i in range(0, len(alerts), BATCH_SIZE):
            chunk = alerts[i : i + BATCH_SIZE]
            raw = self.llm.generate(
                fpshield_batch_system(),
                fpshield_batch_user(chunk),
                temperature=0.0,
                max_new_tokens=BATCH_SIZE * 300,
            )
            out.extend(_parse_batch(raw, chunk))
        return out


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def _parse_one(raw: str, alert: Alert) -> dict[str, Any]:
    try:
        data = extract_json_object(raw)
    except ValueError:
        return {
            "alert_id": alert.alert_id,
            "decision": "drop",
            "line": None,
            "reason": "parse_fail",
            "cot": raw[:200],
            "family": alert.family,
        }
    if isinstance(data, list):
        data = data[0] if data else {}
    if not isinstance(data, dict):
        data = {}
    d = data.get("decision", "drop")
    if d not in ("keep", "drop"):
        d = "drop"
    return {
        "alert_id": str(data.get("alert_id") or alert.alert_id),
        "decision": d,
        "line": data.get("line"),
        "reason": str(data.get("reason") or ""),
        "cot": str(data.get("cot") or ""),
        "family": alert.family,
    }


def _parse_batch(raw: str, alerts: list[Alert]) -> list[dict[str, Any]]:
    try:
        data = extract_json_object(raw)
    except ValueError:
        return [
            {"alert_id": a.alert_id, "decision": "drop", "line": None, "reason": "parse_fail", "family": a.family}
            for a in alerts
        ]
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        data = []

    results: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        d = item.get("decision", "drop")
        if d not in ("keep", "drop"):
            d = "drop"
        results.append(
            {
                "alert_id": str(item.get("alert_id") or ""),
                "decision": d,
                "line": item.get("line"),
                "reason": str(item.get("reason") or ""),
                "cot": str(item.get("cot") or ""),
            }
        )

    result_ids = {r["alert_id"] for r in results}
    for a in alerts:
        if a.alert_id not in result_ids:
            results.append(
                {
                    "alert_id": a.alert_id,
                    "decision": "drop",
                    "line": None,
                    "reason": "missing_from_batch",
                    "cot": "",
                    "family": a.family,
                }
            )
        else:
            for r in results:
                if r["alert_id"] == a.alert_id and "family" not in r:
                    r["family"] = a.family
    return results
