"""Match Slither alerts to human labels → keep | drop | unknown (P1)."""

from __future__ import annotations

from typing import Any, Iterable


def match_alert(
    alert: dict[str, Any],
    human_findings: Iterable[dict[str, Any]],
    *,
    line_window: int = 5,
    family: str | None = None,
    multi_hit: str = "unknown",
) -> str:
    """
    human_finding keys expected: type/family, lines (list[int]) or line (int).
    Returns keep | drop | unknown.
    """
    alert_lines = set(alert.get("lines") or [])
    if not alert_lines:
        return "unknown"

    from .curated import DASP_TO_FAMILY

    candidates = []
    for h in human_findings:
        h_fam = h.get("family")
        raw = str(h.get("type") or h.get("category") or "")
        if not h_fam:
            h_fam = raw if raw in ("R", "A", "C") else DASP_TO_FAMILY.get(raw)
        # A finding of a known category outside R/A/C (e.g. bad_randomness) never confirms an alert.
        if family and (h_fam or raw) and str(h_fam).upper() != str(family).upper():
            continue
        h_lines = set(h.get("lines") or [])
        if "line" in h:
            h_lines.add(int(h["line"]))
        if not h_lines:
            continue
        # any line within window
        hit = any(abs(a - b) <= line_window for a in alert_lines for b in h_lines)
        if hit:
            candidates.append(h)

    if len(candidates) == 1:
        return "keep"
    if len(candidates) > 1:
        # SolidiFI: one folder = one bug type, overlapping injections still keep.
        if multi_hit == "keep":
            return "keep"
        return "unknown"
    return "drop"
