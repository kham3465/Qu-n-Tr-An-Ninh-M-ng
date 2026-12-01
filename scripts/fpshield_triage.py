#!/usr/bin/env python3
"""FPShield triage: LLM API + chain-of-thought false-positive filtering for Slither alerts.

Usage examples:
  # OpenAI GPT-4o-mini
  python scripts/fpshield_triage.py --data data/labels/labels_v1.jsonl \
      --provider openai --model gpt-4o-mini --mode per_family --score

  # Anthropic Claude Haiku
  python scripts/fpshield_triage.py --data data/labels/labels_v1.jsonl \
      --provider anthropic --model claude-3-5-haiku-20241022 --score

  # Local vLLM/Ollama (OpenAI-compatible)
  python scripts/fpshield_triage.py --data data/labels/labels_v1.jsonl \
      --provider openai --model Qwen/Qwen2.5-Coder-7B-Instruct \
      --base-url http://localhost:8000/v1 --api-key dummy
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slatriage.api_llm import get_api_backend
from slatriage.config_utils import load_yaml
from slatriage.families import assign_family
from slatriage.fpshield_agent import FPShieldAgent
from slatriage.schema import Alert


def load_alerts(path: Path) -> list[Alert]:
    alerts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                alerts.append(Alert.from_dict(json.loads(line)))
    return alerts


def compute_scores(preds: list[dict], labels: dict[str, str]) -> dict:
    tp = fp = fn = tn = 0
    for p in preds:
        pred = p.get("decision", "drop")
        gold = labels.get(p["alert_id"])
        if gold is None:
            continue
        if pred == "keep" and gold == "keep":
            tp += 1
        elif pred == "keep" and gold == "drop":
            fp += 1
        elif pred == "drop" and gold == "keep":
            fn += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main() -> None:
    ap = argparse.ArgumentParser(
        description="FPShield: triage Slither alerts via LLM API with chain-of-thought"
    )
    ap.add_argument("--data", type=Path, required=True, help="JSONL with alerts (labels_v1.jsonl or similar)")
    ap.add_argument("--out", type=Path, default=None, help="Output JSONL for predictions")
    ap.add_argument(
        "--provider",
        default="openai",
        choices=["openai", "anthropic", "mock"],
        help="LLM API provider",
    )
    ap.add_argument("--model", default=None, help="Model name override")
    ap.add_argument("--api-key", default=None, help="API key (or set OPENAI_API_KEY / ANTHROPIC_API_KEY)")
    ap.add_argument("--base-url", default=None, help="Custom API base URL (vLLM/Ollama)")
    ap.add_argument(
        "--mode",
        default="per_family",
        choices=["per_family", "batch"],
        help="per_family: one call per alert with family-scoped CoT; batch: batched calls (cheaper)",
    )
    ap.add_argument("--family", default=None, choices=["R", "A", "C"], help="Restrict to one family")
    ap.add_argument(
        "--detectors-map",
        type=Path,
        default=ROOT / "configs" / "detectors_map.yaml",
    )
    ap.add_argument("--score", action="store_true", help="Compute P/R/F1 against label column in input")
    ap.add_argument("--verbose", action="store_true", help="Print each prediction as it arrives")
    args = ap.parse_args()

    if not args.data.exists():
        print(f"ERROR: data file not found: {args.data}", file=sys.stderr)
        sys.exit(1)

    alerts = load_alerts(args.data)

    if args.detectors_map.exists():
        mapping = load_yaml(args.detectors_map)
        for a in alerts:
            if not a.family:
                a.family = assign_family(a.detector, mapping, allow_other=False)

    scoped = [a for a in alerts if a.family in ("R", "A", "C")]
    if args.family:
        scoped = [a for a in scoped if a.family == args.family]

    print(f"Loaded {len(scoped)} scoped alerts | provider={args.provider} mode={args.mode}")

    llm = get_api_backend(
        args.provider,
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
    )
    agent = FPShieldAgent(llm, mode=args.mode)

    preds: list[dict] = []
    if args.mode == "per_family":
        for i, alert in enumerate(scoped, 1):
            pred = agent.triage_one(alert)
            preds.append(pred)
            if args.verbose:
                print(f"  [{i}/{len(scoped)}] {alert.alert_id} -> {pred['decision']}")
            elif i % 10 == 0:
                print(f"  {i}/{len(scoped)} done...")
    else:
        preds = agent.triage_batch(scoped)

    out_path = args.out
    if out_path is None:
        model_slug = (args.model or "default").replace("/", "-").replace(":", "-")
        out_path = args.data.parent / f"fpshield_{args.provider}_{model_slug}_{args.mode}.jsonl"

    with open(out_path, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Saved {len(preds)} predictions -> {out_path}")

    if args.score:
        labels: dict[str, str] = {}
        with open(args.data, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line.strip())
                lbl = row.get("label")
                if lbl in ("keep", "drop"):
                    labels[row["alert_id"]] = lbl

        if not labels:
            print("WARNING: no labels found in input data for scoring")
            return

        scores = compute_scores(preds, labels)
        print(
            f"\nPrecision={scores['precision']:.3f}  "
            f"Recall={scores['recall']:.3f}  "
            f"F1={scores['f1']:.3f}"
        )
        print(f"TP={scores['tp']}  FP={scores['fp']}  FN={scores['fn']}  TN={scores['tn']}")

        per_family: dict[str, dict] = {}
        for fam in ("R", "A", "C"):
            fam_preds = [p for p in preds if p.get("family") == fam]
            if fam_preds:
                per_family[fam] = compute_scores(fam_preds, labels)
                s = per_family[fam]
                print(
                    f"  {fam}: P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
                    f"(TP={s['tp']} FP={s['fp']} FN={s['fn']})"
                )


if __name__ == "__main__":
    main()
