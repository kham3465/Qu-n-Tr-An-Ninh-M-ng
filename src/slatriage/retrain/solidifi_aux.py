"""SolidiFI as auxiliary training data, relabelled with the v2 criteria.

SolidiFI repeats a few dozen injected functions. Its own labels depend on the folder, so here each
injected template gets the label that data/labels/v2/criteria.md implies. Alerts on the host
contract, ambiguous templates and near copies of hold-out functions are left out.
"""

from __future__ import annotations

import collections
import difflib
import random
import re
from pathlib import Path

from .context import Source, clean_description, split_refs, strip_comments

SUFFIX = re.compile(r"_(re_ent|txorigin|unchk_send|unchk|uncheck)\d+")
INJECTED = re.compile(r"(\w+?)_(re_ent|txorigin|unchk_send|unchk|uncheck)\d+\(")
NEAR_COPY = 0.9
PER_TEMPLATE = 4
# Upper bound per (detector, label). Family C is already 47:4 in train, so it gets few extra keeps.
CAP = {("reentrancy-eth", "keep"): 20, ("reentrancy-unlimited-gas", "drop"): 16,
       ("arbitrary-send-eth", "keep"): 16, ("arbitrary-send-eth", "drop"): 8,
       ("tx-origin", "keep"): 8, ("unchecked-send", "keep"): 6, ("unchecked-lowlevel", "keep"): 4}

# arbitrary-send-eth templates. Anyone may take ETH or choose the recipient -> keep.
SEND_ETH = {
    ("bug", "re_ent"): "keep", ("bug", "unchk"): "keep", ("bug", "unchk_send"): "keep",
    ("callme", "re_ent"): "keep", ("cash", "unchk"): "keep", ("unhandledsend", "unchk"): "keep",
    ("sendto", "txorigin"): "keep", ("withdrawAll", "txorigin"): "keep",
    ("withdrawLeftOver", "unchk"): "keep",
    ("buyTicket", "re_ent"): "drop",  # payout to the previous player by the game rule
    ("withdrawBal", "unchk"): "drop",  # sends 0 wei
}
REENTRANT = {"bug", "buyTicket", "withdrawBalance", "withdrawFunds", "withdraw_balances"}


def rule_label(detector: str, name: str, kind: str, body: str) -> str | None:
    """Label under the v2 criteria, or None when the template is not covered."""
    call = bool(re.search(r"\.call\b", body))
    low_gas = bool(re.search(r"\.(send|transfer)\s*\(", body))
    if detector == "reentrancy-eth":
        return "keep" if call and kind == "re_ent" and name in REENTRANT else None
    if detector == "reentrancy-unlimited-gas":
        return "drop" if low_gas and not call else None
    if detector == "arbitrary-send-eth":
        return SEND_ETH.get((name, kind))
    if detector == "tx-origin":
        # The bare `bug` template checks tx.origin and does nothing else.
        return "keep" if "tx.origin" in body and name != "bug" else None
    if detector in ("unchecked-send", "unchecked-lowlevel"):
        checked = re.search(r"require\s*\([^;]*\.(send|call)|\bif\s*\(|=\s*[\w.\[\]]+\.(send|call)", body)
        return "keep" if (call or low_gas) and not checked else None
    return None


def tokens(code: str) -> list[str]:
    code = SUFFIX.sub("", code).replace("address(this).balance", "this.balance")
    return [t for t in re.findall(r"\w+|[^\s\w]", code) if t not in ("payable", "public")]


def nearest(code: list[str], others: list[tuple[str, list[str]]]) -> tuple[float, str]:
    best = (0.0, "")
    for name, o in others:
        sm = difflib.SequenceMatcher(None, code, o, autojunk=False)
        if sm.real_quick_ratio() > best[0] and sm.quick_ratio() > best[0]:
            best = max(best, (sm.ratio(), name))
    return best


def _read(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def _neutral(text: str) -> str:
    text = re.sub(r"\bbug(?=_(?:re_ent|txorigin|unchk))", "withdraw", text)
    return SUFFIX.sub("", text.replace("unhandledsend_", "payout_"))


def build(labels: list[dict], solidifi_root: Path, curated_root: Path, held: set[str], seed: int = 0):
    """Return (rows, stats)."""
    held_funcs = [(f"{s}:{b.name}", tokens(b.header + b.body))
                  for s in sorted(held) for b in Source(_read(Path(curated_root) / s)).blocks]
    files: dict[str, list[str]] = {}
    groups: dict[tuple, list[dict]] = {}
    stats = collections.Counter()
    copies: dict[str, tuple[float, str]] = {}
    for x in labels:
        m = INJECTED.search(x["description"].split(" (")[0])
        if not m:
            stats["host_contract"] += 1
            continue
        name, kind = m.groups()
        if x["source"] not in files:
            files[x["source"]] = strip_comments(_read(Path(solidifi_root) / x["source"].split("/", 1)[1])).split("\n")
        lines = files[x["source"]]
        (a, b), points, _ = split_refs(x["description"])
        body = "\n".join(lines[a - 1:b])
        if "function" not in body:
            stats["no_rule"] += 1
            continue
        body = body[body.index("function"):]
        label = rule_label(x["detector"], name, kind, body)
        if label is None:
            stats["no_rule"] += 1
            continue
        key = " ".join(tokens(body))
        if key not in copies:
            copies[key] = nearest(key.split(), held_funcs)
        if copies[key][0] >= NEAR_COPY:
            stats["near_copy_of_holdout"] += 1
            continue
        groups.setdefault((x["detector"], label, name, kind), []).append(
            {**x, "label_v1": x["label"], "label": label, "_span": (a, b), "_points": points})

    rng = random.Random(seed)
    buckets: dict[tuple, list[list[dict]]] = collections.defaultdict(list)
    for (det, label, name, kind), items in sorted(groups.items()):
        rng.shuffle(items)
        buckets[(det, label)].append([{**i, "template": f"{name}/{kind}"} for i in items[:PER_TEMPLATE]])
    rows = []
    for (det, label), parts in sorted(buckets.items()):
        # Round robin over templates so that no single one dominates.
        mixed = [p[i] for i in range(PER_TEMPLATE) for p in parts if i < len(p)]
        for x in mixed[:CAP.get((det, label), 0)]:
            lines = files[x["source"]]
            a, b = x["_span"]
            tag = re.search(r"_(?:re_ent|txorigin|unchk_send|unchk|uncheck)\d+", x["description"].split(" (")[0]).group()
            decl = [n for n in range(max(1, a - 6), a)
                    if re.search(tag + r"\b", lines[n - 1]) and lines[n - 1].rstrip().endswith(";")
                    and "{" not in lines[n - 1] and not any("function" in lines[k - 1] for k in range(n, a))]
            src = Source(_neutral("\n".join(lines)))
            rows.append({
                "alert_id": x["alert_id"], "source": x["source"], "family": x["family"], "detector": det,
                "label": label, "label_v1": x["label_v1"], "template": x["template"], "line": a,
                "description": clean_description(_neutral(x["description"])),
                "code": src.render([*decl, *range(a, b + 1)], set(x["_points"])),
                "split": "aux", "group": "solidifi", "fold": None,
            })
    stats["kept"] = len(rows)
    stats["relabelled"] = sum(r["label"] != r["label_v1"] for r in rows)
    stats["not_sampled"] = len(labels) - sum(stats[k] for k in ("host_contract", "no_rule", "near_copy_of_holdout", "kept"))
    counts = collections.Counter(f"{r['family']} {r['detector']} {r['label']}" for r in rows)
    return rows, {**stats, "counts": dict(sorted(counts.items())),
                  "excluded_copies": sorted({v[1] for v in copies.values() if v[0] >= NEAR_COPY})}
