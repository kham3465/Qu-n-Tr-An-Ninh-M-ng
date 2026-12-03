"""In F1 (hold-out va full) cua cac file pred_*.jsonl. Khong ghi gi ra dia, chi in ra man hinh.

Hold-out: chi tinh gold + pred thuoc 34 file trong data/labels/holdout_sources.json.
Cot `shot_reduced` la so alert thuoc nguon nao co log "few-shot reduced" (xem --reduced-sources).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slatriage.io_utils import read_jsonl  # noqa: E402
from slatriage.metrics import filter_by_sources, score_aligned  # noqa: E402
from slatriage.split import read_holdout  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+", type=Path)
    ap.add_argument("--gold", type=Path, default=ROOT / "data" / "labels" / "labels_v1.jsonl")
    ap.add_argument("--holdout", type=Path, default=ROOT / "data" / "labels" / "holdout_sources.json")
    ap.add_argument(
        "--exclude-sources",
        nargs="*",
        default=[],
        help="loai cac nguon chua chuoi nay (vd smart_billions blackjack) de kiem tra do nhay",
    )
    args = ap.parse_args()

    gold_all = read_jsonl(args.gold)
    held = read_holdout(args.holdout)
    gold_ho = filter_by_sources(gold_all, held)

    def drop_ex(rows: list[dict]) -> list[dict]:
        return [r for r in rows if not any(x in str(r.get("source") or "") for x in args.exclude_sources)]

    def line(name: str, tag: str, s: dict) -> str:
        ci = s.get("f1_ci")
        return (
            f"{name:8s} {tag:9s} n={s.get('n_scored')} P={s.get('precision')} R={s.get('recall')} "
            f"F1={s.get('f1')} CI={ci} missing={s.get('n_missing')} parse_fail={s.get('parse_fail')}"
        )

    for path in args.preds:
        name = path.stem.replace("pred_", "")
        preds = read_jsonl(path)
        rep_path = path.with_suffix(".report.json")
        meta = {}
        if rep_path.exists():
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            meta = {k: rep.get(k) for k in ("n_truncated_prompts", "n_shot_reduced_prompts")}
        print(f"== {name} {meta}")
        print(line(name, "holdout", score_aligned(gold_ho, filter_by_sources(preds, held))))
        print(line(name, "full", score_aligned(gold_all, preds)))
        if args.exclude_sources:
            print(
                line(
                    name,
                    "ho-excl",
                    score_aligned(drop_ex(gold_ho), drop_ex(filter_by_sources(preds, held))),
                )
            )
            print(line(name, "full-excl", score_aligned(drop_ex(gold_all), drop_ex(preds))))


if __name__ == "__main__":
    main()
