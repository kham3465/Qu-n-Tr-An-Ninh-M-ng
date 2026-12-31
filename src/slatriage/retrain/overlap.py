"""Content overlap between hold-out and training data, measured once where data/raw exists.

The split is by file, but SmartBugs Curated holds cloned contracts and SolidiFI injects functions taken
from the same public sources. `build` writes data/retrain/overlap.json, which the pipeline reads on
machines without data/raw. Only code is compared; labels play no part.
"""

from __future__ import annotations

import collections
import difflib
import re
from pathlib import Path

from .context import Source, split_refs, strip_comments
from .data import digest
from .solidifi_aux import INJECTED, NEAR_COPY, _read, nearest, tokens

LINE = re.compile(r"^[ >]?\d+: ?", re.M)


def plain(code: str) -> str:
    """Rendered context -> bare code."""
    return LINE.sub("", code or "")


def scope_code(alert: dict, src: Source) -> str:
    scope = split_refs(alert.get("description") or "")[0]
    ls = alert.get("lines") or [1]
    a, b = scope or (min(ls), max(ls))
    return "\n".join(src.lines[a - 1:b])


def similar(code: list[str], other: list[str], floor: float = NEAR_COPY) -> float:
    """Similarity in [floor, 1], or 0 below `floor`."""
    sm = difflib.SequenceMatcher(None, code, other, autojunk=False)
    if sm.real_quick_ratio() < floor or sm.quick_ratio() < floor:
        return 0.0
    r = sm.ratio()
    return r if r >= floor else 0.0


def held_functions(curated_root: Path, held) -> list[tuple[str, list[str]]]:
    return [(f"{s}:{b.name}", tokens(b.header + b.body))
            for s in sorted(held) for b in Source(_read(Path(curated_root) / s)).blocks]


def _best(table: dict, key: str, sim: float, other: str) -> None:
    if sim > table.get(key, {}).get("sim", 0.0):
        table[key] = {"sim": round(sim, 3), "other": other}


def curated_overlap(labels: list[dict], held, curated_root: Path) -> dict:
    """Alerts of the same detector whose function is nearly the same on both sides of the split."""
    scored = [x for x in labels if x["label"] in ("keep", "drop")]
    srcs = {s: Source(_read(Path(curated_root) / s)) for s in sorted({x["source"] for x in scored} | set(held))}
    by_det = collections.defaultdict(lambda: ([], []))
    for x in scored:
        by_det[x["detector"]][x["source"] in held].append((x["alert_id"], tokens(scope_code(x, srcs[x["source"]]))))
    in_test, in_train = {}, {}
    for train, test in by_det.values():
        for t, tt in test:
            for r, rt in train:
                sim = similar(tt, rt)
                if sim:
                    _best(in_test, t, sim, r)
                    _best(in_train, r, sim, t)
    files = {}
    train_files = [(s, tokens(v.text)) for s, v in srcs.items() if s not in held]
    for s in sorted(held):
        st = tokens(srcs[s].text)
        for t, tt in train_files:
            sim = similar(st, tt)
            if sim:
                _best(files, s, sim, t)
    return {"holdout": dict(sorted(in_test.items())), "train": dict(sorted(in_train.items())),
            "files": dict(sorted(files.items()))}


def solidifi_copies(labels: list[dict], solidifi_root: Path, funcs) -> dict:
    """alert id -> nearest hold-out function, for every SolidiFI alert whose code nearly copies one."""
    files, cache, out = {}, {}, {}
    for x in labels:
        if x["source"] not in files:
            files[x["source"]] = strip_comments(_read(Path(solidifi_root) / x["source"].split("/", 1)[1])).split("\n")
        scope = split_refs(x["description"])[0]
        if scope is None:
            continue
        body = "\n".join(files[x["source"]][scope[0] - 1:scope[1]])
        if "function" in body[:200]:
            body = body[body.index("function"):]
        key = " ".join(tokens(body))
        if key not in cache:
            cache[key] = nearest(key.split(), funcs)
        if cache[key][0] >= NEAR_COPY:
            m = INJECTED.search(x["description"].split(" (")[0])
            out[x["alert_id"]] = {"sim": round(cache[key][0], 3), "held": cache[key][1],
                                  "template": "/".join(m.groups()) if m else "host"}
    return out


def build(labels, held, curated_root, solidifi_labels, solidifi_root, aux_rows) -> dict:
    funcs = held_functions(curated_root, held)
    copies = solidifi_copies(solidifi_labels, solidifi_root, funcs)
    groups: dict[str, dict] = {}
    for i, c in sorted(copies.items()):
        g = groups.setdefault(c["template"], {"held": c["held"], "sim": c["sim"], "ids": []})
        g["sim"] = max(g["sim"], c["sim"])
        g["ids"].append(i)
    kept = {r["alert_id"]: round(nearest(tokens(plain(r["code"])), funcs)[0], 3) for r in aux_rows}
    return {"threshold": NEAR_COPY, "holdout_id": digest(sorted(held)), **curated_overlap(labels, held, curated_root),
            "solidifi": {"n_alerts": len(solidifi_labels), "copies": dict(sorted(groups.items())),
                         "aux_max_sim": max(kept.values(), default=0.0)}}


def banned_ids(overlap: dict) -> set[str]:
    return {i for g in overlap["solidifi"]["copies"].values() for i in g["ids"]}
