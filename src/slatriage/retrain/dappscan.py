"""Build a DAppSCAN target set for hướng 1: Slither alerts, SWC labels, dedupe, project split.

Labels follow the v1 rule in Huong-1: keep if the same family is within 5 lines, drop if no
matching region, unknown if lines are missing or several regions overlap. SWC findings are
mapped with the table in that note. This module does not train or score the council.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from slatriage.curated import parse_pragma_from_sol, snap_solc
from slatriage.families import assign_family, load_mapping
from slatriage.io_utils import write_json, write_jsonl
from slatriage.label_match import match_alert
from slatriage.retrain.context import COMMENT, strip_comments
from slatriage.slither_runner import ensure_solc, make_alert_id, normalize_detectors

COMMIT = "66a56619c44770e05c2db600fa6468115ff0dcd5"
SWC_TO_FAMILY = {
    "SWC-107": "R",
    "SWC-105": "A",
    "SWC-106": "A",
    "SWC-115": "A",
    "SWC-124": "A",
    "SWC-104": "C",
    "SWC-112": "C",
}
PRAGMA_SPEC = re.compile(r"pragma\s+solidity\s+([^;]+);", re.I)
LINE_NUM = re.compile(r"\d+")
RANGE = re.compile(r"L?(\d+)\s*-\s*L?(\d+)", re.I)
FILE_LEVEL = re.compile(r"all(\s+contract)?", re.I)
MAX_RANGE = 40
IMPORT_RE = re.compile(r"""import\s+(?:[^'"]+from\s+)?['"]([^'"]+)['"]""")
OZ_ORDER = {
    4: ("oz-v2.5.1", "oz-v3.4.2"),
    5: ("oz-v2.5.1", "oz-v3.4.2"),
    6: ("oz-v3.4.2", "oz-v4.9.6", "oz-v2.5.1"),
    7: ("oz-v3.4.2", "oz-v4.9.6"),
    8: ("oz-v4.9.6", "oz-v3.4.2"),
}


def swc_family(category: str) -> str | None:
    key = (category or "").strip().upper()[:7]
    return SWC_TO_FAMILY.get(key)


def parse_swc_lines(text: str) -> tuple[list[int], bool]:
    """Return (lines, file_level). file_level means the finding has no usable line span."""
    raw = (text or "").strip().replace("，", ",").replace("、", ",").replace("–", "-").replace("—", "-")
    if not raw or FILE_LEVEL.search(raw):
        return [], True
    lines: set[int] = set()
    used = raw
    for a, b in RANGE.findall(raw):
        start, end = int(a), int(b)
        if start > end:
            start, end = end, start
        if end - start > MAX_RANGE:
            return [], True
        lines.update(range(start, end + 1))
        used = used.replace(f"{a}-{b}", " ").replace(f"{a} - {b}", " ")
    lines.update(int(x) for x in LINE_NUM.findall(used))
    return sorted(lines), not lines


def load_swc_index(swc_root: Path) -> dict[str, list[dict[str, Any]]]:
    """Map posix source path -> findings with family and parsed lines."""
    out: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(Path(swc_root).rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        src = str(payload.get("filePath") or "").replace("\\", "/")
        if not src:
            continue
        findings = []
        for item in payload.get("SWCs") or []:
            fam = swc_family(str(item.get("category") or ""))
            if not fam:
                continue
            lines, file_level = parse_swc_lines(str(item.get("lineNumber") or ""))
            findings.append({
                "family": fam,
                "category": item.get("category"),
                "function": item.get("function"),
                "lines": lines,
                "file_level": file_level,
                "raw_line": item.get("lineNumber"),
            })
        if findings:
            out[src] = findings
            out[src.split("contracts/", 1)[-1]] = findings
    return out


def findings_for(source: str, index: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    src = source.replace("\\", "/")
    return index.get(src) or index.get(src.split("contracts/", 1)[-1]) or []


def label_alert(alert: dict[str, Any], findings: list[dict[str, Any]], family: str, window: int = 5) -> str:
    if not (alert.get("lines") or []):
        return "unknown"
    usable = [f for f in findings if f.get("family") == family and not f.get("file_level")]
    file_level = [f for f in findings if f.get("family") == family and f.get("file_level")]
    label = match_alert(alert, usable, line_window=window, family=family)
    if label == "drop" and file_level:
        return "unknown"
    return label


def code_hash(text: str) -> str:
    cleaned = COMMENT.sub(lambda m: m.group() if m.group()[0] in "\"'" else " ", text or "")
    compact = re.sub(r"\s+", "", cleaned)
    return hashlib.sha1(compact.encode("utf-8", errors="ignore")).hexdigest()


def project_of(source: str) -> str:
    parts = source.replace("\\", "/").split("/")
    if "contracts" in parts:
        i = parts.index("contracts")
        if i + 1 < len(parts):
            return parts[i + 1]
    return parts[0] if parts else "_"


def list_projects(contracts_root: Path) -> list[Path]:
    return sorted(p for p in Path(contracts_root).iterdir() if p.is_dir())


def pick_probe(projects: list[Path], swc_index: dict[str, list], n: int = 40, seed: int = 0) -> list[Path]:
    hot = {project_of(k) for k in swc_index}
    ranked = [p for p in projects if p.name in hot] or list(projects)
    rng = random.Random(seed)
    rng.shuffle(ranked)
    return sorted(ranked[:n], key=lambda p: p.name)


def solc_binary(version: str) -> Path | None:
    """Return a versioned solc binary so workers do not fight over solc-select."""
    if not version or not ensure_solc(version):
        return None
    root = Path.home() / ".solc-select" / "artifacts" / f"solc-{version}"
    for name in (f"solc-{version}.exe", f"solc-{version}", "solc.exe", "solc"):
        path = root / name
        if path.exists():
            return path
    return None


def libs_root() -> Path:
    env = os.environ.get("DAPPSCAN_LIBS")
    if env:
        return Path(env)
    for cand in (Path(r"C:\dappscan_libs"), Path(__file__).resolve().parents[3] / "data" / "dappscan_libs"):
        if cand.exists():
            return cand
    return Path(r"C:\dappscan_libs")


def pragma_allows_snap(sol: Path) -> bool:
    """Exact `pragma solidity 0.6.11;` cannot be compiled with a snapped neighbor version."""
    try:
        text = sol.read_text(encoding="utf-8", errors="ignore")[:2000]
    except OSError:
        return True
    match = PRAGMA_SPEC.search(text)
    if not match:
        return True
    return re.fullmatch(r"\d+\.\d+\.\d+", match.group(1).strip()) is None


def pragma_minor(version: str | None) -> int:
    m = re.match(r"(\d+)\.(\d+)", version or "")
    if not m:
        return 6
    return int(m.group(2)) if m.group(1) == "0" else int(m.group(1))


def oz_candidates(pragma: str | None, root: Path | None = None) -> list[Path]:
    root = root or libs_root()
    names = OZ_ORDER.get(pragma_minor(pragma), OZ_ORDER[6])
    return [root / name for name in names if (root / name / "contracts").exists()]


def remap_arg(oz: Path) -> str:
    contracts = (oz / "contracts").as_posix()
    root = oz.as_posix()
    return " ".join([
        f"@openzeppelin/contracts={contracts}",
        f"@openzeppelin={root}",
        f"openzeppelin-solidity={root}",
        f"zeppelin-solidity={root}",
        f"openzeppelin-zos={root}",
    ])


def external_imports(text: str) -> list[str]:
    out = []
    for src in IMPORT_RE.findall(text or ""):
        if src.startswith(".") or src.startswith("/"):
            continue
        out.append(src)
    return out


def alert_in_file(alert: dict[str, Any], sol: Path, project: Path) -> bool:
    """Keep alerts whose Slither source is the scanned file, not an imported library."""
    src = str(alert.get("source") or "").replace("\\", "/").lower()
    if not src:
        return True
    if "dappscan_libs" in src or "/openzeppelin" in src or src.startswith("@"):
        return False
    rel = sol.relative_to(project).as_posix().lower()
    return src.endswith(rel) or src.endswith("/" + sol.name.lower()) or Path(src).name == sol.name.lower()


def _stage_project(project: Path, stage_root: Path) -> Path:
    dest = stage_root / hashlib.sha1(str(project).encode("utf-8", errors="ignore")).hexdigest()[:12]
    if dest.exists():
        return dest
    shutil.copytree(project, dest, dirs_exist_ok=False)
    return dest


def run_slither_in_project(
    sol: Path,
    project: Path,
    out_json: Path,
    timeout: int = 300,
    staged_proj: Path | None = None,
) -> dict[str, Any]:
    """Run Slither on one file with the project folder as cwd so imports can resolve."""
    text = sol.read_text(encoding="utf-8", errors="ignore") if sol.exists() else ""
    rel = sol.relative_to(project)
    return _run_slither_target(
        target=str(rel).replace("\\", "/"),
        project=project,
        out_json=out_json,
        timeout=timeout,
        staged_proj=staged_proj,
        pragma_sol=sol,
        text=text,
        sol_path=str(sol),
        tmp_name=f"_slither_{hashlib.sha1(rel.as_posix().encode('utf-8')).hexdigest()[:12]}.json",
    )


def run_slither_dir(
    project: Path,
    out_json: Path,
    timeout: int = 600,
    staged_proj: Path | None = None,
    pragma_sol: Path | None = None,
) -> dict[str, Any]:
    """Run Slither once on a staged project folder."""
    sols = sorted(project.rglob("*.sol"))
    sample = pragma_sol or (sols[0] if sols else project)
    text = "\n".join(
        s.read_text(encoding="utf-8", errors="ignore")[:2000] for s in sols[:40] if s.exists()
    )
    return _run_slither_target(
        target=".",
        project=project,
        out_json=out_json,
        timeout=timeout,
        staged_proj=staged_proj,
        pragma_sol=sample,
        text=text,
        sol_path=str(project),
        tmp_name="_slither_project.json",
    )


def _run_slither_target(
    target: str,
    project: Path,
    out_json: Path,
    timeout: int,
    staged_proj: Path | None,
    pragma_sol: Path,
    text: str,
    sol_path: str,
    tmp_name: str,
) -> dict[str, Any]:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    ver = parse_pragma_from_sol(pragma_sol) if pragma_sol.exists() else None
    versions = []
    snap = snap_solc(ver) if ver and pragma_allows_snap(pragma_sol) else None
    for v in (ver, snap):
        if v and v not in versions:
            versions.append(v)
    if not versions:
        versions = [None]

    if staged_proj is None:
        staged_proj = _stage_project(project, Path(r"C:\ds_stage"))
    tmp_json = staged_proj / tmp_name
    last = {"sol_path": sol_path, "ok": False, "detectors": [], "solc": ver, "error": "not_run"}
    first_fail = None
    oz_list = oz_candidates(ver) if external_imports(text) else [None]
    if not oz_list:
        oz_list = [None]
    tried = []

    for candidate in versions:
        binary = solc_binary(candidate) if candidate else None
        if candidate and binary is None:
            continue
        for oz in oz_list:
            tried.append({"solc": candidate, "oz": None if oz is None else oz.name})
            if tmp_json.exists():
                tmp_json.unlink()
            cmd = [
                "slither", target, "--json", str(tmp_json),
                "--disable-color", "--compile-force-framework", "solc",
            ]
            if binary is not None:
                cmd.extend(["--solc", str(binary)])
            if oz is not None:
                cmd.extend(["--solc-remaps", remap_arg(oz)])
            try:
                proc = subprocess.run(cmd, cwd=staged_proj, capture_output=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                last = {**last, "ok": False, "error": "timeout", "solc": candidate, "tried": tried}
                first_fail = first_fail or last
                continue
            except FileNotFoundError:
                raise SystemExit("slither not on PATH")
            payload = None
            if tmp_json.exists() and tmp_json.stat().st_size > 2:
                try:
                    payload = json.loads(tmp_json.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    payload = None
            detectors = normalize_detectors(payload) if payload else []
            stderr = (proc.stderr or b"").decode("utf-8", errors="replace")
            analyzed = bool(payload) and (isinstance(payload.get("results"), dict) or payload.get("success") is True)
            if "No contract was analyzed" in stderr or "analyzed (0 contracts" in stderr:
                analyzed = False
            last = {
                "sol_path": sol_path,
                "ok": analyzed or bool(detectors),
                "detectors": detectors,
                "solc": candidate,
                "oz": None if oz is None else oz.name,
                "returncode": proc.returncode,
                "stderr_tail": (proc.stderr or b"").decode("utf-8", errors="replace")[-400:],
                "tried": tried,
            }
            if last["ok"]:
                write_json(out_json, {**last, "success": payload.get("success") if payload else False})
                return last
            first_fail = first_fail or last
    saved = first_fail or last
    write_json(out_json, saved)
    return saved


def alerts_from_slither(
    sol: Path, source: str, result: dict[str, Any], mapping: dict, findings: list[dict], project: Path | None = None,
) -> list[dict]:
    rows = []
    text = sol.read_text(encoding="utf-8", errors="ignore") if sol.exists() else ""
    digest = code_hash(text)
    project = project or sol.parent
    for i, alert in enumerate(result.get("detectors") or []):
        if not alert_in_file(alert, sol, project):
            continue
        det = alert.get("detector") or ""
        fam = assign_family(det, mapping, allow_other=False)
        if fam not in ("R", "A", "C"):
            continue
        label = label_alert(alert, findings, fam)
        rows.append({
            **alert,
            "alert_id": make_alert_id(source, det, i),
            "family": fam,
            "label": label,
            "source": source,
            "project": project_of(source),
            "code_hash": digest,
            "snippet": "",
        })
    return rows


def dedupe(rows: list[dict], banned_hashes: set[str] | None = None) -> tuple[list[dict], dict[str, int]]:
    banned_hashes = banned_hashes or set()
    kept, seen = [], set()
    stats = {"input": len(rows), "dup_alert": 0, "dup_code": 0, "banned_code": 0}
    for row in rows:
        key = (row.get("code_hash"), row.get("detector"), tuple(row.get("lines") or []), row.get("family"))
        if row.get("code_hash") in banned_hashes:
            stats["banned_code"] += 1
            continue
        if key in seen:
            stats["dup_alert"] += 1
            continue
        seen.add(key)
        kept.append(row)
    stats["kept"] = len(kept)
    return kept, stats


def split_projects(rows: list[dict], seed: int = 0, train_frac: float = 0.3) -> dict[str, str]:
    projects = sorted({r["project"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(projects)
    n_train = max(1, int(round(len(projects) * train_frac))) if projects else 0
    train = set(projects[:n_train])
    return {p: ("target-train" if p in train else "target-test") for p in projects}


def hash_sol_tree(root: Path) -> set[str]:
    out = set()
    if not root.exists():
        return out
    for sol in root.rglob("*.sol"):
        try:
            out.add(code_hash(sol.read_text(encoding="utf-8", errors="ignore")))
        except OSError:
            continue
    return out


def summarize(rows: list[dict], files: list[dict]) -> dict[str, Any]:
    scored = [r for r in rows if r.get("label") in ("keep", "drop")]
    by_fam = {}
    for fam in ("R", "A", "C"):
        part = [r for r in scored if r.get("family") == fam]
        by_fam[fam] = {
            "keep": sum(r["label"] == "keep" for r in part),
            "drop": sum(r["label"] == "drop" for r in part),
            "unknown": sum(r.get("family") == fam and r.get("label") == "unknown" for r in rows),
        }
    ok_files = sum(1 for f in files if f.get("ok"))
    projects_ok = {f["project"] for f in files if f.get("ok") and f.get("in_scope")}
    return {
        "commit": COMMIT,
        "files": len(files),
        "files_ok": ok_files,
        "compile_rate": (ok_files / len(files)) if files else 0.0,
        "projects_with_rac_alerts": len(projects_ok),
        "alerts": len(rows),
        "keep_drop": len(scored),
        "unknown": sum(r.get("label") == "unknown" for r in rows),
        "by_family": by_fam,
        "go_compile": (ok_files / len(files) >= 0.5) if files else False,
        "go_scale": len(projects_ok) >= 30 and len(scored) >= 300,
        "label_note": "keep/drop gan theo SWC DAppSCAN, cua so 5 dong; chua phai cham tay tung alert",
    }


def write_outputs(out: Path, rows: list[dict], files: list[dict], extra: dict | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    split = split_projects(rows)
    for row in rows:
        row["split"] = split.get(row["project"], "target-test")
    write_jsonl(out / "alerts.jsonl", rows)
    write_jsonl(out / "labels.jsonl", [
        {k: r.get(k) for k in ("alert_id", "source", "project", "family", "detector", "lines", "label", "split")}
        for r in rows
    ])
    summary = summarize(rows, files)
    summary.update(extra or {})
    summary["splits"] = {
        "target-train": sum(r.get("split") == "target-train" for r in rows),
        "target-test": sum(r.get("split") == "target-test" for r in rows),
    }
    write_json(out / "summary.json", summary)
    write_json(out / "files.json", files)
    return summary
