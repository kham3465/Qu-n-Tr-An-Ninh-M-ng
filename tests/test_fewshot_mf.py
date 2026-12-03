"""Extension tests: few-shot 7B base (F/FB) and the single multi-family LoRA (M, H/Hd)."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "configs" / "detectors_map.yaml"
LABELS = ROOT / "data" / "labels" / "labels_v1.jsonl"
HOLDOUT = ROOT / "data" / "labels" / "holdout_sources.json"


def _row(i, fam, label, source, detector=None, line=3):
    det = detector or {"R": "reentrancy-eth", "A": "tx-origin", "C": "unchecked-lowlevel"}[fam]
    return {
        "alert_id": f"{source}__{det}_{i}",
        "detector": det,
        "family": fam,
        "label": label,
        "lines": [line],
        "source": source,
        "description": "d" * 50,
        "snippet": f"{line}: call.value(x)()\n{line + 1}: y = 1",
    }


def _pool():
    rows = []
    for fam in ("R", "A", "C"):
        for i in range(6):
            rows.append(_row(i, fam, "keep" if i % 2 else "drop", f"train_{fam}_{i}.sol"))
        rows.append(_row(99, fam, "keep", "held_out.sol"))
    return rows


def test_select_shots_balanced_deterministic_and_alternating():
    from slatriage.fewshot import select_shots

    pool = _pool()
    a = select_shots(pool, "R", 4, seed=0)
    b = select_shots(pool, "R", 4, seed=0)
    assert [r["alert_id"] for r in a] == [r["alert_id"] for r in b]
    assert sorted(r["label"] for r in a) == ["drop", "drop", "keep", "keep"]
    assert [r["label"] for r in a] == ["drop", "keep", "drop", "keep"]
    assert all(r["family"] == "R" for r in a)
    assert select_shots(pool, "R", 0) == []


def test_bank_never_uses_holdout_sources():
    from slatriage.fewshot import build_shot_bank

    path = ROOT / "tests" / "_tmp_labels.jsonl"
    try:
        path.write_text("\n".join(json.dumps(r) for r in _pool()) + "\n", encoding="utf-8")
        bank = build_shot_bank(path, k=4, exclude_sources={"held_out.sol"})
    finally:
        path.unlink(missing_ok=True)
    used = {r["source"] for rows in bank.by_family.values() for r in rows}
    assert "held_out.sol" not in used
    assert set(bank.by_family) == {"R", "A", "C"}
    assert all(len(v) == 4 for v in bank.by_family.values())


def test_demo_pair_matches_sft_answer_format():
    from slatriage.fewshot import expert_pair, single_pair
    from slatriage.llm import extract_json_object
    from slatriage.prompts import training_record

    row = _row(1, "R", "keep", "x.sol")
    user, assistant = expert_pair(row)
    assert row["alert_id"] in user
    ans = extract_json_object(assistant)
    assert ans["decision"] == "keep" and ans["alert_id"] == row["alert_id"]
    # Same wording as the SFT target: LoRA and few-shot get identical supervision.
    assert ans["reason"] == json.loads(training_record(row, "keep")["assistant"])["reason"]
    user_b, assistant_b = single_pair(row)
    assert user_b.startswith("Alerts:") and isinstance(extract_json_object(assistant_b), list)


def test_shots_to_messages_order():
    from slatriage.llm import shots_to_messages

    msgs = shots_to_messages([("u1", "a1"), ("u2", "a2")])
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert shots_to_messages(None) == []


from slatriage.llm import MockLLM  # noqa: E402


class RecordingLLM(MockLLM):
    """MockLLM that remembers which calls carried demos."""

    def __init__(self):
        self.calls = []

    def generate(self, system, user, **kw):
        self.calls.append({"system": system, "user": user, "shots": kw.get("shots")})
        return super().generate(system, user, **kw)


def _demo_alerts():
    from slatriage.schema import Alert

    return [
        Alert(alert_id="q1", detector="reentrancy-eth", family="R", lines=[4], source="t.sol"),
        Alert(alert_id="q2", detector="tx-origin", family="A", lines=[7], source="t.sol"),
    ]


def _bank():
    from slatriage.fewshot import ShotBank, select_shots

    pool = _pool()
    return ShotBank({f: select_shots(pool, f, 2) for f in ("R", "A", "C")}, k=2)


def test_config_f_gives_demos_to_experts_not_judge():
    from slatriage.council import run_config

    llm = RecordingLLM()
    report = run_config("F", _demo_alerts(), map_path=MAP, base_llm=llm, bank=_bank())
    assert report.config == "F"
    expert_calls = [c for c in llm.calls if "Adjudicate this Slither alert" in c["user"]]
    judge_calls = [c for c in llm.calls if "Expert decisions" in c["user"]]
    assert len(expert_calls) == 2 and all(len(c["shots"]) == 2 for c in expert_calls)
    assert judge_calls and all(not c["shots"] for c in judge_calls)
    # Each family gets its own demos: the R query sees R demos.
    r_call = next(c for c in expert_calls if '"q1"' in c["user"])
    assert all("reentrancy" in u for u, _ in r_call["shots"])


def test_config_fb_and_missing_bank():
    from slatriage.council import run_config

    llm = RecordingLLM()
    report = run_config("FB", _demo_alerts(), map_path=MAP, base_llm=llm, bank=_bank())
    assert report.config == "FB" and len(report.predictions) == 2
    assert all(len(c["shots"]) == 2 for c in llm.calls)
    for cfg in ("F", "FB"):
        with pytest.raises(ValueError):
            run_config(cfg, _demo_alerts(), map_path=MAP, base_llm=RecordingLLM())


def test_config_c_zero_shot_unchanged():
    from slatriage.council import run_config

    llm = RecordingLLM()
    run_config("C", _demo_alerts(), map_path=MAP, base_llm=llm)
    assert all(not c["shots"] for c in llm.calls)


def test_config_h_and_hd_use_one_backend_for_all_families():
    from slatriage.council import run_config
    from slatriage.llm import MockLLM

    mf, judge = RecordingLLM(), MockLLM()
    experts = {"R": mf, "A": mf, "C": mf}
    for cfg in ("H", "Hd"):
        report = run_config(
            cfg, _demo_alerts(), map_path=MAP, base_llm=judge, expert_llms=experts, judge_llm=judge
        )
        assert report.config == cfg and report.judge is not None
    assert len(mf.calls) == 4  # 2 alerts x 2 configs, every family through the same backend
    # The family is conditioned through the prompt, so R and A queries use different system prompts.
    assert len({c["system"] for c in mf.calls}) == 2


def _sft_row(fam, i, split="solidifi", source=None):
    return {
        "messages": [
            {"role": "system", "content": f"Your family is {fam}"},
            {"role": "user", "content": f"u{i}"},
            {"role": "assistant", "content": '{"decision":"keep"}'},
        ],
        "family": fam,
        "alert_id": f"{fam}{i}",
        "label": "keep",
        "split": split,
        "source": source or f"{fam}{i}.sol",
    }


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_build_multifamily_sft_union_shuffle_and_holdout(tmp_path):
    from slatriage.dataset import build_multifamily_sft, load_sft_jsonl

    parts = []
    for fam, n in (("R", 5), ("A", 7), ("C", 3)):
        p = tmp_path / f"sft_{fam}.jsonl"
        _write(p, [_sft_row(fam, i) for i in range(n)])
        parts.append(p)
    out = tmp_path / "sft_M.jsonl"
    counts = build_multifamily_sft(parts, out, seed=0)
    rows = load_sft_jsonl(out)
    assert counts == {"R": 5, "A": 7, "C": 3, "total": 15} and len(rows) == 15
    fams = [r["family"] for r in rows]
    assert fams != sorted(fams)  # mixed, not three blocks
    # Every row keeps its own family-conditioned system prompt.
    assert all(r["family"] in r["messages"][0]["content"] for r in rows)
    held = build_multifamily_sft(parts, out, exclude_sources={"R0.sol", "A0.sol"})
    assert held["total"] == 13


def test_build_multifamily_sft_cap_keeps_curated_first(tmp_path):
    from slatriage.dataset import build_multifamily_sft, load_sft_jsonl

    rows = [_sft_row("A", i, split="curated") for i in range(3)] + [_sft_row("A", i + 10) for i in range(20)]
    p = tmp_path / "sft_A.jsonl"
    _write(p, rows)
    out = tmp_path / "sft_M.jsonl"
    counts = build_multifamily_sft([p], out, cap_per_family=8)
    assert counts["A"] == 8
    assert sum(1 for r in load_sft_jsonl(out) if r["split"] == "curated") == 3


def test_pool_switches_lora_off_persistently():
    """`PeftModel.disable_adapter()` is a context manager; a bare call leaves the old LoRA active."""
    from slatriage.llm import HFModelPool

    class FakePeft:
        def __init__(self):
            self.off = 0

        def disable_adapter(self):  # context manager in PEFT: calling it bare must not be relied on
            raise AssertionError("bare disable_adapter() is a no-op in PEFT")

        def disable_adapter_layers(self):
            self.off += 1

    pool = HFModelPool("unit-test/model")
    pool._model = object()
    pool._peft = FakePeft()
    pool.select(None, None)
    assert pool._peft.off == 1 and pool._current is None


@pytest.mark.skipif(not (LABELS.exists() and HOLDOUT.exists()), reason="labels not bundled")
def test_real_bank_is_leak_free_and_fits_context():
    from slatriage.fewshot import build_shot_bank
    from slatriage.split import read_holdout

    held = read_holdout(HOLDOUT)
    bank = build_shot_bank(LABELS, k=4, exclude_sources=held)
    for fam, rows in bank.by_family.items():
        assert len(rows) == 4, fam
        assert {r["label"] for r in rows} == {"keep", "drop"}, fam
        assert not ({r["source"] for r in rows} & held), fam
        chars = sum(len(u) + len(a) for u, a in bank.expert(fam))
        # Code is ~3 chars/token: <=6200 chars is ~2.1k tokens by estimate; real Kaggle runs reached ~3.4k with the query, so the cap is 6144.
        assert chars < 6200, (fam, chars)
