import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slatriage.io_utils import read_json, read_jsonl, write_json, write_jsonl
from slatriage.label_match import match_alert
from slatriage.retrain import data as D
from slatriage.retrain import expert as E
from slatriage.retrain import judge as J
from slatriage.retrain.context import Source, build_context, clean_description, split_refs
from slatriage.retrain.pipeline import Run
from slatriage.retrain.prompts import messages
from slatriage.split import assert_no_holdout, require_holdout

ROOT = Path(__file__).resolve().parents[1]
DATA, LAB = ROOT / "data" / "retrain", ROOT / "data" / "labels"
HELD = LAB / "holdout_sources.json"


@pytest.fixture(scope="module")
def ds():
    return D.load(DATA, HELD)


def test_split_matches_original_holdout(ds):
    train, test, held = ds
    assert (len(train), len(test), len(held)) == (192, 108, 34)
    assert not {r["source"] for r in train} & held
    assert all(r["source"] in held for r in test)


def test_dataset_matches_frozen_labels(ds):
    labels = read_jsonl(LAB / "labels_v2.jsonl")
    assert read_json(LAB / "v2" / "lock.json")["labels"] == D.labels_digest(labels) == read_json(DATA / "meta.json")["labels"]
    gold = {r["alert_id"]: r["label"] for r in labels if r["label"] != "unknown"}
    assert {r["alert_id"]: r["label"] for r in ds[0] + ds[1]} == gold


def test_prompts_hide_identity_and_show_call_site(ds):
    labels = read_jsonl(LAB / "labels_v2.jsonl")
    for r in ds[0] + ds[1]:
        text = messages(r)[1]["content"]
        assert r["alert_id"] not in text and r["source"] not in text and ".sol#" not in r["description"]
        assert "<report>" not in text
        for p in split_refs(labels[r["n"]]["description"])[1]:
            assert f">{p}:" in r["code"], r["alert_id"]


def test_guards_reject_holdout(ds, tmp_path):
    train, test, held = ds
    with pytest.raises(D.LeakageError):
        D.assert_trainable([test[0]], held)
    with pytest.raises(D.LeakageError):
        D.assert_trainable([{**test[0], "split": "train"}], held)
    with pytest.raises(D.LeakageError):
        D.check([{**test[0], "split": "train", "fold": 0}], held)
    with pytest.raises(D.LeakageError):
        D.assert_trainable(train[:1], held, train[:1])
    write_json(tmp_path / "h.json", {"sources": []})
    with pytest.raises(D.LeakageError):
        D.load_holdout(tmp_path / "h.json")


def test_context_strips_comments_and_adds_modifier():
    filler = "\n".join(f"  uint v{i};" for i in range(300))
    src = Source("/* @vulnerable_at_lines: 310 */\ncontract Reentrancy_insecure {\n  address owner;\n"
                 "  modifier onlyOwner() { require(msg.sender == owner); _; }\n" + filler +
                 "\n  function w() onlyOwner {\n    // <yes> <report> REENTRANCY\n    msg.sender.call.value(1)(); // x\n"
                 "    s = \"http://a\";\n  }\n}")
    a = {"detector": "reentrancy-eth", "family": "R", "description": "Reentrancy in Reentrancy_insecure.w() (../x/a.sol#305-309):\n\t- c (../x/a.sol#307)"}
    code = build_context(a, src)["code"]
    assert ">307:   msg.sender.call.value(1)();" in code and "modifier onlyOwner" in code and "http://a" in code
    assert "report" not in code and "// x" not in code
    d = clean_description(a["description"])
    assert d.startswith("Reentrancy in C") and "a.sol" not in d and "(#307)" in d


def test_label_match_rejects_other_categories():
    assert match_alert({"lines": [10]}, [{"category": "bad_randomness", "family": None, "lines": [10]}], family="R") == "drop"
    assert match_alert({"lines": [10]}, [{"lines": [10]}], family="R") == "keep"


def test_legacy_trainer_blocks_holdout(ds, tmp_path):
    with pytest.raises(SystemExit):
        require_holdout(tmp_path / "none.json")
    with pytest.raises(SystemExit):
        assert_no_holdout([{"source": next(iter(ds[2]))}], ds[2])
    cli = [sys.executable, str(ROOT / "scripts" / "train_lora.py"), "--role", "R", "--prepare-only", "--sft"]
    out = tmp_path / "sft.jsonl"
    r = subprocess.run([*cli, str(out), "--data", str(LAB / "labels_v2.jsonl")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert len(read_jsonl(out)) == 97
    row = read_jsonl(out)[0]
    write_jsonl(out, [{**row, "source": ds[1][0]["source"]}])
    r = subprocess.run([*cli, str(out)], capture_output=True, text=True)
    assert r.returncode != 0 and "leakage" in r.stderr


def test_training_helpers():
    rows = [{"label": "keep"}] + [{"label": "drop"}] * 9
    w = E.class_weights(rows)
    assert w["keep"] > w["drop"] and abs((w["keep"] + 9 * w["drop"]) / 10 - 1) < 1e-9
    assert E.lr_at(0, 100, 1.0) < E.lr_at(10, 100, 1.0) and E.lr_at(99, 100, 1.0) < 0.2


def test_judge_falls_back_to_prior_and_learns_signal():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 2, 200)
    e = (y * 2 - 1) * 2 + rng.randn(200)
    prior = np.full(200, 0.5) + rng.randn(200) * 0.05
    fams = ["R"] * 200
    j, table, _ = J.select(e, prior, fams, y, np.arange(200) % 5)
    assert table[j["variant"]]["f1"] > 0.9
    assert J.predict(json.loads(json.dumps(j)), [np.nan], [0.8], ["C"])[0] == 0.8


def test_full_pipeline_never_trains_on_holdout(ds, tmp_path):
    seen = []

    class Spy(E.MockExpert):
        def train(self, rows, seed):
            seen.extend(r["source"] for r in rows)
            return super().train(rows, seed)

    run = Run(tmp_path, DATA, HELD, {"backend": "mock", "roles": "R,A"})
    run._expert = Spy(run.cfg)
    with pytest.raises(SystemExit):
        run.final()
    run.cv(only_folds=[0])
    with pytest.raises(SystemExit):
        run.select()
    run.cv()
    run.select()
    run.final()
    assert seen and not set(seen) & ds[2]
    rep = run.holdout()
    assert len(read_jsonl(tmp_path / "holdout" / "pred_retrain.jsonl")) == 108
    assert "MOCK" in (tmp_path / "holdout" / "report.md").read_text(encoding="utf-8")
    assert run.holdout() == rep
    with pytest.raises(SystemExit):
        run.select("stack")
    with pytest.raises(SystemExit):
        Run(tmp_path, DATA, HELD, {"epochs": 9})
