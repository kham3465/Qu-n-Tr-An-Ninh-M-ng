"""Checks before spending GPU time: SFT samples (audit_sft.py) and environment (preflight.py, check_env.py)."""

from __future__ import annotations

import collections
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

from ..dataset import validate_sft_row
from ..io_utils import write_json
from .data import FAMILIES

# Same limits as scripts/audit_sft.py for max_seq=2048, scaled with max_len.
MAX_ROW_CHARS, MAX_JUDGE_CHARS = 12000, 16000


def _answer_error(role: str, row: dict) -> str | None:
    try:
        obj = json.loads(row["messages"][-1]["content"])
    except ValueError:
        return "assistant is not JSON"
    if not isinstance(obj, dict):
        return "assistant is not a JSON object"
    if role == "J":
        if not isinstance(obj.get("findings"), list) or "invented_count" not in obj:
            return "Judge answer lacks findings/invented_count"
        return None
    if obj.get("decision") not in ("keep", "drop"):
        return f"bad decision={obj.get('decision')}"
    if "alert_id" not in obj:
        return "expert answer lacks alert_id"
    if row.get("label") != obj["decision"]:
        return f"label={row.get('label')} but answer says {obj['decision']}"
    return None


def audit_samples(role: str, rows: list[dict], max_len: int = 2048) -> dict:
    errors, warns = [], []
    labels, splits, fams, lengths = collections.Counter(), collections.Counter(), collections.Counter(), []
    cap = int((MAX_JUDGE_CHARS if role == "J" else MAX_ROW_CHARS) * max(1.0, max_len / 2048))
    allowed = ("J",) if role == "J" else FAMILIES if role == "M" else (role,)
    if not rows:
        errors.append(f"{role}: no samples")
    for i, row in enumerate(rows):
        try:
            validate_sft_row(row)
        except ValueError as e:
            errors.append(f"{role}#{i}: {e}")
            continue
        fams[row.get("family")] += 1
        splits[row.get("split") or "curated"] += 1
        if row.get("family") not in allowed:
            errors.append(f"{role}#{i}: family={row.get('family')}")
        if row.get("label"):
            labels[row["label"]] += 1
        n = sum(len(str(m.get("content") or "")) for m in row["messages"])
        lengths.append(n)
        if n > cap:
            errors.append(f"{role}#{i}: {n} chars > {cap}")
        err = _answer_error(role, row)
        if err:
            errors.append(f"{role}#{i}: {err}")
    if rows and len(rows) < 8:
        warns.append(f"{role}: only {len(rows)} samples")
    if role != "J" and rows:
        if not labels["keep"]:
            errors.append(f"{role}: zero keep")
        elif labels["keep"] < 8:
            warns.append(f"{role}: only {labels['keep']} keep")
        if not labels["drop"]:
            warns.append(f"{role}: zero drop (adapter will always keep)")
        elif labels["drop"] < 25:
            warns.append(f"{role}: only {labels['drop']} drop (LoRA will bias keep)")
    lengths.sort()
    return {"n": len(rows), "splits": dict(splits), "labels": dict(labels), "families": dict(fams),
            "max_chars": lengths[-1] if lengths else 0,
            "p95_chars": lengths[int(0.95 * (len(lengths) - 1))] if lengths else 0,
            "errors": errors[:20], "warns": warns}


def _version(pkg: str) -> str | None:
    try:
        return getattr(__import__(pkg), "__version__", "ok")
    except Exception:  # a broken bitsandbytes raises more than ImportError
        return None


def environment(cfg: dict, need_gpu: bool, min_vram: float = 10.0, out: Path | None = None) -> dict:
    errors, warns, pkgs = [], [], {}
    need = ["yaml", "numpy", "sklearn"]
    gpu = [] if cfg["backend"] == "mock" else ["torch", "transformers", "peft", "accelerate"]
    if gpu and cfg.get("quantize", True):
        gpu.append("bitsandbytes")
    if gpu and cfg.get("trainer") == "trl":
        gpu += ["datasets", "trl"]
    for p in need + gpu + ["matplotlib"]:
        pkgs[p] = _version(p)
        if pkgs[p] is None:
            (errors if p in need or (need_gpu and p in gpu) else warns).append(f"{p} not installed")
    env = {"pkgs": pkgs, "cuda": False, "slither": importlib.util.find_spec("slither") is not None}
    if pkgs.get("torch"):
        import torch
        env["cuda"] = bool(torch.cuda.is_available())
        if env["cuda"]:
            env["gpu"] = torch.cuda.get_device_name(0)
            env["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2)
            if env["vram_gb"] < min_vram:
                warns.append(f"VRAM < {min_vram}GB: 7B QLoRA may run out of memory")
    if need_gpu and gpu and cfg.get("quantize", True) and not env["cuda"]:
        errors.append("CUDA is not available. Enable a GPU, then retry.")
    if out is not None:
        env["disk_free_gb"] = round(shutil.disk_usage(out).free / 1024 ** 3, 1)
        if gpu and env["disk_free_gb"] < 2:
            warns.append(f"only {env['disk_free_gb']} GB free on disk")
    return {**env, "errors": errors, "warns": warns}


def git_commit(root: Path) -> str | None:
    if not (Path(root) / ".git").exists():
        return None
    try:
        return subprocess.run(["git", "-C", str(root), "log", "-1", "--oneline"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=20).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def run_preflight(run, roles, need_gpu: bool = False, verbose: bool = True) -> dict:
    leak = run.check()
    rep = {"git": git_commit(run.root), "config": run.cfg, "lora": run.lora(), "sft": {}, "errors": [], "warns": []}
    for r in roles:
        a = audit_samples(r, run.samples(r, run.train), run.cfg["max_len"])
        rep["errors"] += a.pop("errors")
        rep["warns"] += a.pop("warns")
        rep["sft"][r] = a
    if not run.models_yaml.exists():
        rep["warns"].append(f"missing {run.models_yaml}; using built-in LoRA defaults")
    env = environment(run.cfg, need_gpu, run.models.get("hardware_notes", {}).get("min_vram_gb_qlora_7b", 10), run.out)
    rep["errors"] += env.pop("errors")
    rep["warns"] += env.pop("warns")
    rep.update(env=env, leak=leak, ok=not rep["errors"])
    write_json(run.out / "preflight.json", rep)
    if verbose:
        print(f"git={rep['git'] or 'missing'} trainer={run.cfg.get('trainer', 'torch')} lora={rep['lora']}")
        print(" ".join(f"{k}={v or '-'}" for k, v in env["pkgs"].items()))
        print(f"cuda={env['cuda']} {env.get('gpu', '')} {env.get('vram_gb', '')} disk_free_gb={env.get('disk_free_gb')}")
        for r, a in rep["sft"].items():
            print(f"  {r}: n={a['n']} {a['labels']} max_chars={a['max_chars']}")
    for w in rep["warns"]:
        if verbose or "not installed" not in w:
            print(f"WARN {w}")
    for e in rep["errors"]:
        print(f"ERROR {e}")
    print("PREFLIGHT OK" if rep["ok"] else "PREFLIGHT FAIL", flush=True)
    if not rep["ok"]:
        raise SystemExit(1)
    return rep
