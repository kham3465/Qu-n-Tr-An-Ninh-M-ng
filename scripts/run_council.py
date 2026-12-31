#!/usr/bin/env python3
"""Run council configs A–E–G (default backend=mock for smoke)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from slatriage.council import run_config
from slatriage.fewshot import DEFAULT_SHOTS, FEWSHOT_INPUT_CAP, build_shot_bank
from slatriage.io_utils import read_jsonl, write_json, write_jsonl
from slatriage.llm import get_backend, pool_shot_reduced, pool_truncated
from slatriage.schema import Alert
from slatriage.split import read_holdout


def load_alerts(path: Path) -> list[Alert]:
    rows = read_jsonl(path)
    return [Alert.from_dict(r) for r in rows]


def report_path_for(out: Path) -> Path:
    return out.with_suffix(".report.json") if out.suffix == ".jsonl" else Path(str(out) + ".report.json")


def load_resume(out: Path) -> tuple[list[dict], set[str], list[dict], int]:
    preds = read_jsonl(out) if out.exists() else []
    done = {str(p.get("source")) for p in preds if p.get("source")}
    per_source: list[dict] = []
    rp = report_path_for(out)
    if rp.exists():
        try:
            old = json.loads(rp.read_text(encoding="utf-8"))
            per_source = list(old.get("per_source") or [])
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    # The preds file is the source of truth for "done". Keep one report entry per done source and
    # recompute the invent total from them, so a session cut between the two writes can neither
    # lose nor double-count a source (a stored aggregate could not be trusted after such a cut).
    latest: dict[str, dict] = {}
    for ps in per_source:
        key = str(ps.get("sol_path"))
        if key in done:
            latest[key] = ps
    per_source = list(latest.values())
    invent = sum(int(((ps.get("judge") or {}).get("invented_count")) or 0) for ps in per_source)
    return preds, done, per_source, invent


def flush_progress(
    out: Path,
    preds: list[dict],
    *,
    config: str,
    invent_total: int,
    per_source: list[dict],
    n_sources: int,
    extra: dict | None = None,
) -> None:
    parse_fail = sum(1 for p in preds if p.get("reason") == "parse_fail")
    # Report first, preds last: `preds` decides what is done on resume. If the session dies in between,
    # the report just holds one extra entry for a source that will be re-run (dropped by load_resume).
    write_json(
        report_path_for(out),
        {
            "config": config,
            "invented_count": invent_total,
            "parse_fail": parse_fail,
            "judge": {"invented_count": invent_total},
            "n_sources": n_sources,
            "n_preds": len(preds),
            "per_source": per_source,
            **(extra or {}),
        },
    )
    write_jsonl(out, preds)


def main() -> None:
    ap = argparse.ArgumentParser(description="SlaTriage council runner")
    ap.add_argument("--alerts", type=Path, required=True, help="JSONL alerts or labels")
    ap.add_argument(
        "--config",
        choices=["A", "B", "C", "D", "E", "G", "F", "FB", "H", "Hd"],
        required=True,
        help="F/FB: 7B base + k demos (no LoRA). H/Hd: one multi-family LoRA (--adapter-m); "
        "H also uses the trained Judge (--adapter-j), Hd keeps the Judge untrained.",
    )
    ap.add_argument("--map", type=Path, default=ROOT / "configs" / "detectors_map.yaml")
    ap.add_argument("--backend", choices=["mock", "hf"], default="mock")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--g-model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B")
    ap.add_argument("--adapter-r", type=Path, default=None)
    ap.add_argument("--adapter-a", type=Path, default=None)
    ap.add_argument("--adapter-c", type=Path, default=None)
    ap.add_argument("--adapter-j", type=Path, default=None)
    ap.add_argument("--adapter-m", type=Path, default=None, help="multi-family LoRA used for R, A and C (H/Hd)")
    ap.add_argument("--shots", type=int, default=DEFAULT_SHOTS, help="F/FB: demos per family (balanced keep/drop)")
    ap.add_argument("--shot-seed", type=int, default=0)
    ap.add_argument(
        "--shot-labels",
        type=Path,
        default=ROOT / "data" / "labels" / "labels_v1.jsonl",
        help="where demos are drawn from; hold-out files are always excluded",
    )
    ap.add_argument(
        "--shot-holdout",
        type=Path,
        default=ROOT / "data" / "labels" / "holdout_sources.json",
        help="hold-out list excluded from demos (independent of --holdout, which filters scored alerts)",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sol-path", default="")
    ap.add_argument(
        "--holdout",
        type=Path,
        default=None,
        help="holdout_sources.json: run only on those files (report F1 is still hold-out even without this)",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="skip sources already in --out (default on). --force to start over.",
    )
    ap.add_argument("--force", action="store_true", help="wipe --out and rerun every source")
    args = ap.parse_args()

    alerts = load_alerts(args.alerts)
    if args.holdout:
        held = read_holdout(args.holdout)
        alerts = [a for a in alerts if a.source in held]
        print(f"holdout filter: {len(held)} files -> {len(alerts)} alerts")
    bank = None
    if args.config in ("F", "FB"):
        if not args.shot_holdout.exists():
            raise SystemExit(f"missing {args.shot_holdout}: demos must exclude hold-out files")
        bank = build_shot_bank(
            args.shot_labels,
            k=args.shots,
            seed=args.shot_seed,
            exclude_sources=read_holdout(args.shot_holdout),
        )
        print(f"few-shot k={args.shots} seed={args.shot_seed} demos={ {f: len(v) for f, v in bank.by_family.items()} }")
    if args.config in ("H", "Hd") and args.backend == "hf" and not args.adapter_m:
        raise SystemExit("config H/Hd needs --adapter-m (multi-family LoRA)")
    if args.config == "H" and args.backend == "hf" and not args.adapter_j:
        raise SystemExit("config H needs --adapter-j (trained Judge); use Hd for an untrained Judge")

    if args.backend == "hf" and __name__ == "__main__":
        from slatriage.legacy_gate import legacy_gate

        legacy_gate("run_council.py", "holdout")
    if args.backend == "mock":
        base = get_backend("mock")
        g_llm = base
        experts = None
        judge = base
    elif args.config in ("H", "Hd"):
        # One adapter name "M" for all three families: the family only enters through the prompt.
        base = get_backend("hf", model_id=args.model, adapter_path=None, adapter_name="base")
        g_llm = base
        mf = get_backend("hf", model_id=args.model, adapter_path=str(args.adapter_m), adapter_name="M")
        experts = {"R": mf, "A": mf, "C": mf}
        judge = get_backend(
            "hf",
            model_id=args.model,
            adapter_path=str(args.adapter_j) if args.config == "H" and args.adapter_j else None,
            adapter_name="J",
        )
    else:
        # One HF process loads several 7B copies if all adapters are set — needs >16GB.
        # On T4: train one role per session; infer E on a bigger GPU or sequentially later.
        # One 4-bit 7B + swap LoRA (T4 16GB). Config G is a separate 14B process.
        base = get_backend("hf", model_id=args.model, adapter_path=None, adapter_name="base")
        g_llm = (
            get_backend("hf", model_id=args.g_model, adapter_path=None, adapter_name="base")
            if args.config == "G"
            else base
        )
        experts = {
            "R": get_backend(
                "hf",
                model_id=args.model,
                adapter_path=str(args.adapter_r) if args.adapter_r else None,
                adapter_name="R",
            ),
            "A": get_backend(
                "hf",
                model_id=args.model,
                adapter_path=str(args.adapter_a) if args.adapter_a else None,
                adapter_name="A",
            ),
            "C": get_backend(
                "hf",
                model_id=args.model,
                adapter_path=str(args.adapter_c) if args.adapter_c else None,
                adapter_name="C",
            ),
        }
        judge = get_backend(
            "hf",
            model_id=args.model,
            adapter_path=str(args.adapter_j) if args.adapter_j else None,
            adapter_name="J",
        )

    if bank is not None and args.backend == "hf":
        # k demos + query do not fit the zero-shot 2048-token cap; truncation is counted in the report.
        getattr(base, "_pool").input_cap = FEWSHOT_INPUT_CAP

    prior_truncated = 0  # prompts cut in earlier sessions of this same run (set after the resume load)
    prior_reduced = 0  # few-shot prompts that ran with fewer than k demos in earlier sessions

    def run_meta() -> dict:
        meta: dict = {
            "n_truncated_prompts": prior_truncated + pool_truncated(),
            "n_shot_reduced_prompts": prior_reduced + pool_shot_reduced(),
        }
        if bank is not None:
            meta["fewshot"] = bank.describe()
        if args.config in ("H", "Hd"):
            meta["multifamily_adapter"] = str(args.adapter_m)
        return meta

    by_src: dict[str, list[Alert]] = defaultdict(list)
    for a in alerts:
        by_src[a.source or args.sol_path or "_"].append(a)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    preds: list[dict] = []
    invent_total = 0
    per_source: list[dict] = []
    done: set[str] = set()
    # Existing pred file always resumes unless --force. Never overwrite a partial G/B run.
    use_resume = (args.out.exists() or args.resume) and not args.force
    if use_resume:
        preds, done, per_source, invent_total = load_resume(args.out)
        try:
            old_report = json.loads(report_path_for(args.out).read_text(encoding="utf-8"))
            prior_truncated = int(old_report.get("n_truncated_prompts") or 0)
            prior_reduced = int(old_report.get("n_shot_reduced_prompts") or 0)
        except (OSError, ValueError, TypeError):
            prior_truncated = 0
            prior_reduced = 0
        if done:
            print(
                f"RESUME {len(preds)} preds from {len(done)} sources in {args.out} — will SKIP those files",
                flush=True,
            )
        elif args.out.exists():
            print(f"WARN {args.out} exists but no source field; continuing without skip", flush=True)
    elif args.force and args.out.exists():
        print(f"FORCE wipe {args.out.name}", flush=True)

    src_items = list(by_src.items())
    n_total = len(src_items)
    for i, (src, group) in enumerate(src_items, 1):
        if src in done:
            print(f"council {args.config} {i}/{n_total} SKIP {src}", flush=True)
            continue
        print(f"council {args.config} {i}/{n_total} n={len(group)} {src}", flush=True)
        report = run_config(
            args.config,  # type: ignore[arg-type]
            group,
            map_path=args.map,
            base_llm=base,
            expert_llms=experts,
            judge_llm=judge,
            g_llm=g_llm,
            sol_path=src,
            bank=bank,
        )
        for p in report.predictions:
            p.setdefault("source", src)
            preds.append(p)
        if report.judge:
            invent_total += int(report.judge.invented_count or 0)
        per_source.append(report.to_dict())
        flush_progress(
            args.out,
            preds,
            config=args.config,
            invent_total=invent_total,
            per_source=per_source,
            n_sources=n_total,
            extra=run_meta(),
        )
        print(
            f"  saved {len(preds)}/{sum(len(g) for _, g in src_items)} preds sources_done={len({p.get('source') for p in preds})}/{n_total}",
            flush=True,
        )

    flush_progress(
        args.out,
        preds,
        config=args.config,
        invent_total=invent_total,
        per_source=per_source,
        n_sources=n_total,
        extra=run_meta(),
    )
    parse_fail = sum(1 for p in preds if p.get("reason") == "parse_fail")
    n = len(preds)
    print(
        f"config={args.config} predictions={n} invented={invent_total} parse_fail={parse_fail} sources={len({p.get('source') for p in preds})}/{n_total} out={args.out.name}"
    )


if __name__ == "__main__":
    main()
