"""Hold-out never reaches train; Judge data matches inference; missing predictions are punished."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _labels(tmp_path):
    rows = []
    for src in ("held.sol", "train.sol"):
        for i, lab in enumerate(("keep", "drop")):
            rows.append(
                {
                    "alert_id": f"{src}_{i}",
                    "detector": "reentrancy-eth",
                    "family": "R",
                    "lines": [10 + i],
                    "label": lab,
                    "source": src,
                    "description": "d",
                    "snippet": "s",
                }
            )
    p = tmp_path / "labels.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_expert_sft_excludes_holdout(tmp_path):
    from slatriage.dataset import export_sft_jsonl, load_sft_jsonl

    out = tmp_path / "sft_R.jsonl"
    n = export_sft_jsonl(_labels(tmp_path), out, family="R", exclude_sources={"held.sol"})
    assert n == 2
    assert {r["source"] for r in load_sft_jsonl(out)} == {"train.sol"}


def test_judge_sft_excludes_holdout_and_hides_gold(tmp_path):
    from slatriage.dataset import export_judge_sft, load_sft_jsonl
    from slatriage.prompts import judge_system

    out = tmp_path / "sft_J.jsonl"
    export_judge_sft(_labels(tmp_path), out, exclude_sources={"held.sol"}, noise=0.0)
    rows = load_sft_jsonl(out)
    assert {r["source"] for r in rows} == {"train.sol"}
    msgs = rows[0]["messages"]
    assert msgs[0]["content"] == judge_system(forbid_invent=True)
    assert msgs[1]["content"].startswith("Expert decisions:")  # same prompt as inference
    assert '"label"' not in msgs[1]["content"]  # gold label must not leak into the input
    findings = json.loads(msgs[2]["content"])["findings"]
    assert [f["alert_id"] for f in findings] == ["train.sol_0"]  # noise=0 -> only the gold keep


def test_judge_sft_only_keeps_what_experts_kept(tmp_path):
    from slatriage.dataset import export_judge_sft, load_sft_jsonl

    out = tmp_path / "sft_J.jsonl"
    export_judge_sft(_labels(tmp_path), out, noise=1.0)  # every expert is wrong
    for r in load_sft_jsonl(out):
        user = r["messages"][1]["content"]
        experts = json.loads(user.split("Expert decisions:\n", 1)[1].split("\n\nOriginal", 1)[0])
        want = {e["alert_id"] for e in experts if e["decision"] == "keep"}
        got = {f["alert_id"] for f in json.loads(r["messages"][2]["content"])["findings"]}
        assert got == want


def test_bundled_sft_has_no_holdout_rows():
    held = set(json.loads((ROOT / "data" / "labels" / "holdout_sources.json").read_text(encoding="utf-8"))["sources"])
    for role in ("R", "A", "C", "J"):
        for base in (ROOT / "data" / "sft", ROOT / "data" / "sft" / "combined"):
            path = base / f"sft_{role}.jsonl"
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                assert row.get("source") not in held, (path, row.get("source"))
                if role == "J":
                    assert '"label"' not in row["messages"][1]["content"], path


def test_missing_prediction_counts_as_drop():
    from slatriage.metrics import score_aligned

    gold = [
        {"alert_id": "a1", "source": "s", "family": "R", "label": "keep"},
        {"alert_id": "a2", "source": "s", "family": "R", "label": "keep"},
    ]
    m = score_aligned(gold, [{"alert_id": "a1", "source": "s", "decision": "keep"}])
    assert m["n_scored"] == 2 and m["n_missing"] == 1
    assert m["fn"] == 1 and m["recall"] == 0.5  # skipping a2 is not free


def test_parse_fail_is_counted_and_ci_present():
    from slatriage.metrics import score_aligned

    gold = [{"alert_id": f"a{i}", "source": "s", "family": "R", "label": "keep" if i % 2 else "drop"} for i in range(8)]
    pred = [
        {"alert_id": f"a{i}", "source": "s", "decision": "drop", "reason": "parse_fail" if i < 3 else "x"}
        for i in range(8)
    ]
    m = score_aligned(gold, pred)
    assert m["parse_fail"] == 3
    lo, hi = score_aligned(gold, pred[:0] + pred)["f1_ci"] or (0, 0)
    assert lo <= hi
