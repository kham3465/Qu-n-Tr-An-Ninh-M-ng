#!/usr/bin/env python3
"""Export SFT if needed, then QLoRA one role or all of R/A/C/J."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["ACCELERATE_MIXED_PRECISION"] = "no"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from slatriage.dataset import build_multifamily_sft, export_judge_sft, export_sft_jsonl, load_sft_jsonl
from slatriage.io_utils import read_jsonl
from slatriage.split import assert_no_holdout, require_holdout
from slatriage.train_qlora import (
    adapter_complete,
    default_sft_dir,
    find_sft,
    load_lora_cfg,
    require_cuda,
    train_one_role,
)


HOLDOUT = ROOT / "data" / "labels" / "holdout_sources.json"


def _guard(sft_path: Path) -> None:
    held = require_holdout(HOLDOUT)
    ids = {r["alert_id"] for r in read_jsonl(ROOT / "data" / "labels" / "labels_v1.jsonl") if r.get("source") in held}
    assert_no_holdout(load_sft_jsonl(sft_path), held, ids)


def _build_multifamily(sft_dir: Path, sft_path: Path, cap: int | None, seed: int) -> int:
    """Role M = one LoRA for R+A+C: union of the three per-family SFT files, shuffled."""

    parts = []
    for fam in ("R", "A", "C"):
        try:
            parts.append(find_sft(sft_dir, fam))
        except FileNotFoundError:
            print(f"ERROR: role M needs sft_{fam}.jsonl in {sft_dir}")
            sys.exit(1)
    held = require_holdout(HOLDOUT)
    counts = build_multifamily_sft(parts, sft_path, seed=seed, cap_per_family=cap, exclude_sources=held)
    print(f"built multi-family SFT {sft_path.name}: {counts}")
    return counts["total"]


def _export_if_needed(
    role: str, labels: Path | None, sft_path: Path, *, sft_dir: Path | None = None,
    mf_cap: int | None = None, seed: int = 0,
) -> int:
    if sft_path.exists() and sft_path.stat().st_size > 2:
        n = sum(1 for line in sft_path.open(encoding="utf-8") if line.strip())
        print(f"use existing SFT {sft_path.name} ({n} rows)")
        return n
    if role == "M":
        return _build_multifamily(sft_dir or sft_path.parent, sft_path, mf_cap, seed)
    if labels is None or not labels.exists():
        print(f"ERROR: no SFT at {sft_path} and no --data labels")
        sys.exit(1)
    held = require_holdout(HOLDOUT)
    if role == "J":
        n = export_judge_sft(labels, sft_path, exclude_sources=held)
    else:
        n = export_sft_jsonl(labels, sft_path, family=role, exclude_sources=held)
    print(f"exported {n} rows -> {sft_path}")
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["R", "A", "C", "J", "M"], default=None)
    ap.add_argument("--roles", default=None, help="comma list, e.g. M or R,A. M = one LoRA for all three families")
    ap.add_argument("--mf-cap", type=int, default=None, help="role M: max rows per family (default: no cap)")
    ap.add_argument("--all", action="store_true", help="Train R then A then C then J (M is NOT included)")
    ap.add_argument("--data", type=Path, default=None, help="labels_v1.jsonl (only if SFT missing)")
    ap.add_argument("--sft", type=Path, default=None, help="one SFT jsonl")
    ap.add_argument("--sft-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--base", default=os.environ.get("SLATRIAGE_BASE", "Qwen/Qwen2.5-Coder-7B-Instruct"))
    ap.add_argument("--models-yaml", type=Path, default=ROOT / "configs" / "models.yaml")
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-steps", type=int, default=None, help="checkpoint every N steps (default: ~1/6 of the run)")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--do-train", action="store_true")
    ap.add_argument("--resume", action="store_true", default=True, help="skip finished roles / continue checkpoint")
    ap.add_argument("--no-resume", action="store_false", dest="resume")
    ap.add_argument("--force", action="store_true", help="retrain even if adapter exists")
    args = ap.parse_args()

    if args.all:
        roles = ["R", "A", "C", "J"]
    elif args.roles:
        roles = [r.strip() for r in args.roles.split(",") if r.strip()]
        bad = [r for r in roles if r not in ("R", "A", "C", "J", "M")]
        if bad:
            print(f"ERROR: unknown roles {bad}")
            sys.exit(1)
    elif args.role:
        roles = [args.role]
    else:
        print("ERROR: pass --role R|A|C|J|M, --roles M,... or --all")
        sys.exit(1)
    multi = args.all or len(roles) > 1

    if args.sft_dir is None:
        args.sft_dir = default_sft_dir(ROOT)
        print(f"sft_dir={args.sft_dir}")
    out_root = args.out_dir or args.out or (ROOT / "adapters")
    lora_cfg = load_lora_cfg(args.models_yaml) if args.models_yaml.exists() else {}

    prepared = []
    for role in roles:
        if args.sft and not multi:
            sft_path = args.sft
        else:
            sft_path = args.sft_dir / f"sft_{role}.jsonl"
            try:
                sft_path = find_sft(args.sft_dir, role)
            except FileNotFoundError:
                pass
        if role == "M" and not sft_path.exists():
            # Generated, not versioned: write next to the adapters (the repo may be read-only on Kaggle).
            sft_path = out_root / "_sft" / "sft_M.jsonl"
        n = _export_if_needed(
            role, args.data, sft_path, sft_dir=args.sft_dir, mf_cap=args.mf_cap, seed=args.seed
        )
        if n == 0:
            print(f"ERROR: zero rows for {role}")
            sys.exit(1)
        _guard(sft_path)
        prepared.append((role, sft_path, n))

    if args.prepare_only and not args.do_train:
        print("prepare-only done")
        return
    if not args.do_train:
        print("SFT ready. Add --do-train to start QLoRA.")
        return

    jobs = []
    for role, sft_path, n in prepared:
        dest = out_root / role if multi or args.out_dir or args.out is None else Path(args.out)
        if multi:
            dest = out_root / role
        elif args.out and not multi:
            dest = args.out
        else:
            dest = out_root / role
        if args.resume and not args.force and adapter_complete(dest):
            print(f"RESUME skip {role} (adapter already complete)")
            continue
        jobs.append((role, sft_path, n, dest))

    if not jobs:
        print("DONE all roles already complete")
        return

    from slatriage.legacy_gate import legacy_gate

    legacy_gate("train_lora.py", "train")
    require_cuda()
    print("QLORA_GUARD amp=off leftover=fp32")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        os.environ.setdefault("HF_TOKEN", token)

    for role, sft_path, n, dest in jobs:
        print(f"TRAIN {role} n={n} base={args.base} resume={args.resume} force={args.force}")
        train_one_role(
            sft_path=sft_path,
            out_dir=dest,
            base_model=args.base,
            lora_cfg=lora_cfg,
            max_seq=args.max_seq,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
            resume=args.resume,
            force=args.force,
            save_steps_override=args.save_steps,
        )
        print(f"SAVED {role} -> {dest.name}")
    print("DONE roles=" + ",".join(roles))


if __name__ == "__main__":
    main()
