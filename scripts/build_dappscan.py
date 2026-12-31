#!/usr/bin/env python3
"""Build the DAppSCAN target set for hướng 1. CPU + Slither. Does not score the council."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slatriage.families import load_mapping
from slatriage.io_utils import read_json, write_json, write_jsonl
from slatriage.retrain import dappscan as DS
from slatriage.retrain.ingest import to_rows


def _default_root() -> Path:
    env = os.environ.get("DAPPSCAN_ROOT")
    if env:
        return Path(env)
    for cand in (Path(r"C:\dappscan"), ROOT / "data" / "raw" / "DAppSCAN"):
        if (cand / "DAppSCAN-source" / "contracts").exists():
            return cand
    return Path(r"C:\dappscan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=_default_root())
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "dappscan")
    ap.add_argument("--probe", type=int, default=0, help="scan only N projects; 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-files", type=int, default=0, help="max .sol files per project; 0 = all")
    ap.add_argument("--swc-files-only", action="store_true", help="only scan files that have a SWC json")
    ap.add_argument("--force", action="store_true", help="rerun Slither even if a cached json exists")
    ap.add_argument("--workers", type=int, default=max(1, min(6, os.cpu_count() or 1)))
    args = ap.parse_args()

    contracts = args.root / "DAppSCAN-source" / "contracts"
    swc_root = args.root / "DAppSCAN-source" / "SWCsource"
    if not contracts.exists() or not swc_root.exists():
        raise SystemExit(f"missing DAppSCAN under {args.root}")

    mapping = load_mapping(ROOT / "configs" / "detectors_map.yaml")
    swc_index = DS.load_swc_index(swc_root)
    projects = DS.list_projects(contracts)
    if args.probe:
        projects = DS.pick_probe(projects, swc_index, n=args.probe, seed=args.seed)

    banned = DS.hash_sol_tree(ROOT / "data" / "raw" / "smartbugs-curated")
    banned |= DS.hash_sol_tree(ROOT / "data" / "raw" / "SolidiFI-benchmark")

    rows, files = [], []
    print_lock = Lock()

    def one_file(project: Path, staged: Path, sol: Path) -> tuple[list, dict]:
        source = f"DAppSCAN-source/contracts/{project.name}/{sol.relative_to(project).as_posix()}"
        dest = args.out / "slither" / (hashlib.sha1(source.encode("utf-8")).hexdigest() + ".json")
        cached = read_json(dest) if dest.exists() and not args.force else None
        if cached and cached.get("ok"):
            result = cached
        else:
            result = DS.run_slither_in_project(sol, project, dest, staged_proj=staged)
        findings = DS.findings_for(source, swc_index)
        got = DS.alerts_from_slither(sol, source, result, mapping, findings, project) if result.get("ok") else []
        info = {
            "source": source,
            "project": project.name,
            "ok": bool(result.get("ok")),
            "alerts": len(result.get("detectors") or []),
            "in_scope": len(got),
            "solc": result.get("solc"),
            "error": None if result.get("ok") else (result.get("error") or result.get("stderr_tail") or "")[-200:],
        }
        if not result.get("ok"):
            with print_lock:
                print(f"  FAIL {sol.name}: {(result.get('error') or result.get('stderr_tail') or '')[-160:]}", flush=True)
        return got, info

    workers = max(1, args.workers)
    for pi, project in enumerate(projects, 1):
        sols = sorted(project.rglob("*.sol"))
        if args.swc_files_only:
            sols = [s for s in sols if DS.findings_for(
                f"DAppSCAN-source/contracts/{project.name}/{s.relative_to(project).as_posix()}", swc_index
            ) or DS.findings_for(s.as_posix(), swc_index)]
        if args.limit_files:
            sols = sols[: args.limit_files]
        print(f"[project {pi}/{len(projects)}] {project.name} files={len(sols)} workers={workers}", flush=True)
        staged = DS._stage_project(project, Path(r"C:\ds_stage"))
        if workers == 1 or len(sols) <= 1:
            done = [one_file(project, staged, sol) for sol in sols]
        else:
            done = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(one_file, project, staged, sol) for sol in sols]
                for fut in as_completed(futs):
                    done.append(fut.result())
        for got, info in done:
            rows.extend(got)
            files.append(info)

    kept, dup = DS.dedupe(rows, banned)
    summary = DS.write_outputs(args.out, kept, files, extra={
        "probe_projects": args.probe or len(projects),
        "swc_files_only": args.swc_files_only,
        "dedupe": dup,
        "root": str(args.root),
        "libs": str(DS.libs_root()),
    })
    scored = [r for r in kept if r.get("label") in ("keep", "drop")]
    try:
        council = to_rows(scored, ROOT / "configs" / "detectors_map.yaml", lambda src: args.root / src)
        split = {r["alert_id"]: r.get("split") for r in kept}
        project = {r["alert_id"]: r.get("project") for r in kept}
        for row in council:
            row["split"] = split.get(row["alert_id"], "target-test")
            row["project"] = project.get(row["alert_id"])
        write_jsonl(args.out / "council_rows.jsonl", council)
        summary["council_rows"] = len(council)
        summary["missing_code"] = sum(1 for r in council if not r.get("code"))
    except SystemExit as exc:
        summary["council_error"] = str(exc)
        summary["council_rows"] = 0
    write_json(args.out / "summary.json", summary)
    print(
        f"files_ok={summary['files_ok']}/{summary['files']} compile_rate={summary['compile_rate']:.3f} "
        f"projects_rac={summary['projects_with_rac_alerts']} keep_drop={summary['keep_drop']} "
        f"unknown={summary['unknown']} go_compile={summary['go_compile']} go_scale={summary['go_scale']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
