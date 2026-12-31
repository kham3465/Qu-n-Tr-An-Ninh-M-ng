"""New contracts -> rows the retrained council understands (ingest_sol.py, run_slither_batch.py, assign_families.py).

`ingest` needs Slither and a CPU only. Its output carries the cleaned context, so `infer` can run on a GPU
machine that has neither Slither nor the .sol files.
"""

from __future__ import annotations

import collections
from pathlib import Path

from ..curated import pick_solc_version, snap_solc
from ..families import assign_family, load_mapping
from ..io_utils import read_json, read_jsonl, write_json, write_jsonl
from ..schema import Alert
from ..slither_runner import make_alert_id, normalize_detectors, run_slither_json, snippet_around
from . import data as D
from .context import Source

RAW = ("alert_id", "detector", "family", "lines", "source", "description", "snippet", "impact", "confidence")


def to_rows(alerts: list[dict], map_path: Path, sol_for=lambda src: None, need_code: bool = True) -> list[dict]:
    """Alert dicts (or rows already made by `ingest`) -> council rows. Labels, if any, are kept aside."""
    mapping = load_mapping(map_path)
    out, seen, cache, skipped = [], collections.Counter(), {}, 0
    for i, a in enumerate(alerts):
        if "raw" in a and "pid" in a:
            row = {**a}
        else:
            al = Alert.from_dict(a)
            fam = al.family or assign_family(al.detector, mapping, allow_other=False)
            if fam not in D.FAMILIES:
                skipped += 1
                continue
            src = al.source or "_"
            raw = {**al.to_dict(), "family": fam, "source": src,
                   "alert_id": al.alert_id or make_alert_id(src, al.detector, i)}
            sol = sol_for(src)
            row = {"alert_id": raw["alert_id"], "source": src, "family": fam, "detector": al.detector,
                   "lines": raw["lines"], "split": "new", "code": "", "description": raw["description"]}
            if sol is not None and Path(sol).is_file():
                if src not in cache:
                    cache[src] = Source(D._read(sol))
                built = D._row({**raw, "label": None}, cache[src])
                row.update({k: built[k] for k in ("code", "description", "fingerprint")})
                raw["snippet"] = raw["snippet"] or snippet_around(Path(sol), raw["lines"])
            elif need_code:
                raise SystemExit(f"cannot find the source of {src!r}; pass --sol or --src-root, "
                                 "or build the rows first with `ingest`")
            row["raw"] = {k: raw.get(k) for k in RAW}
            if a.get("label") in ("keep", "drop"):
                row["label"] = a["label"]
        seen[row["source"]] += 1
        row["pid"] = f"a{seen[row['source']]}"
        out.append(row)
    ids = [(r["source"], r["alert_id"]) for r in out]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate alert ids inside one source")
    if skipped:
        print(f"{skipped} alerts outside families R/A/C skipped", flush=True)
    return out


def scan(target: Path, out: Path, map_path: Path, limit: int | None = None) -> list[dict]:
    """Run Slither on one .sol file or a folder and write <out>/alerts.jsonl."""
    target, out = Path(target), Path(out)
    if not target.exists():
        raise SystemExit(f"missing {target}")
    base = target if target.is_dir() else target.parent
    sols = sorted(target.rglob("*.sol"))[:limit] if target.is_dir() else [target]
    rows, summary = [], []
    for i, sol in enumerate(sols, 1):
        src = sol.relative_to(base).as_posix()
        dest = out / "slither" / (src.replace("/", "_") + ".slither.json")
        if dest.exists():
            res = {"ok": True, "detectors": normalize_detectors(read_json(dest))}
        else:
            ver = pick_solc_version(None, sol)
            print(f"[slither {i}/{len(sols)}] {src} solc {ver}", flush=True)
            try:
                res = run_slither_json(sol, dest, solc_version=ver, solc_fallbacks=[snap_solc(ver)])
            except FileNotFoundError:
                raise SystemExit("slither not on PATH. pip install slither-analyzer solc-select")
        alerts = [{**a, "source": src, "alert_id": make_alert_id(src, a.get("detector"), k)}
                  for k, a in enumerate(res.get("detectors") or [])]
        got = to_rows(alerts, map_path, lambda s: base / s)
        rows += got
        summary.append({"source": src, "ok": bool(res.get("ok")), "alerts": len(alerts), "in_scope": len(got)})
        if not res.get("ok"):
            print(f"WARN Slither failed on {src}: {(res.get('stderr_tail') or res.get('error') or '')[-300:]}")
    write_jsonl(out / "alerts.jsonl", rows)
    write_json(out / "summary.json", summary)
    print(f"ingest: {sum(s['ok'] for s in summary)}/{len(sols)} files ok, {len(rows)} alerts -> {out / 'alerts.jsonl'}",
          flush=True)
    if sols and not any(s["ok"] for s in summary):
        raise SystemExit("Slither analysed no file")
    return rows


def load_rows(alerts: Path, map_path: Path, sol: Path | None = None, src_root: Path | None = None,
              need_code: bool = True) -> list[dict]:
    items = read_jsonl(alerts)
    if not items:
        raise SystemExit(f"no alerts in {alerts}")
    if sol is not None:
        items = [{**a, "source": Path(sol).name} if "raw" not in a else a for a in items]

    def find(src):
        if sol is not None:
            return sol
        for c in ([Path(src_root) / src] if src_root else []) + [Path(alerts).parent / src, Path(src)]:
            if c.suffix == ".sol" and c.is_file():
                return c
        return None

    return to_rows(items, map_path, find, need_code)
