"""Operating features carried over from the original scripts into the council retrain pipeline."""

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from slatriage import agents, metrics
from slatriage import dataset as legacy
from slatriage.io_utils import read_json, read_jsonl, write_json, write_jsonl
from slatriage.retrain import bundle, evaluate, ingest, preflight
from slatriage.retrain import council_run as R
from slatriage.retrain import data as D

ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable, str(ROOT / "scripts" / "retrain_council.py")]


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(metrics, "bootstrap_f1_ci", lambda *a, **k: [0.0, 1.0])
    monkeypatch.setattr(evaluate, "group_ci", lambda *a, **k: [0.0, 1.0])
    monkeypatch.setattr(R.CouncilRun, "_figures", lambda self: None)
    monkeypatch.setattr(R.CouncilRun, "_refs", lambda self, *a: {})


def make(path, **cfg):
    return R.CouncilRun(path, ROOT, {"backend": "mock", **cfg})


def test_preflight_and_audit(tmp_path):
    run = make(tmp_path)
    rep = run.preflight(R.ROLES)
    assert rep["ok"] and any("C: only 4 drop" in w for w in rep["warns"])
    assert read_json(tmp_path / "preflight.json")["lora"]["lora_alpha"] == 32
    rows = run.samples("R", run.train)
    assert preflight.audit_samples("R", [s for s in rows if s["label"] == "drop"])["errors"] == ["R: zero keep"]
    assert preflight.audit_samples("A", rows[:3])["errors"]
    bad = {**rows[0], "messages": [*rows[0]["messages"][:2], {"role": "assistant", "content": "nope"}]}
    assert "not JSON" in preflight.audit_samples("R", [bad])["errors"][0]
    assert make(tmp_path / "s", preset="strict").preflight(R.ROLES)["ok"]


def test_config_from_yaml_and_trainer_choice(tmp_path):
    y = tmp_path / "m.yaml"
    y.write_text("council_base: {id: x/y}\nlora: {r: 8, lora_alpha: 24, lora_dropout: 0.1, target_modules: [q_proj]}\n")
    run = R.CouncilRun(tmp_path / "r", ROOT, {"backend": "mock"}, models_yaml=y)
    assert run.cfg["base"] == "x/y"
    assert run.lora() == {"r": 8, "lora_alpha": 24, "lora_dropout": 0.1, "target_modules": ["q_proj"]}
    assert make(tmp_path / "d").lora() == {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
                                           "target_modules": ["q_proj", "v_proj"]}
    assert R.make_cfg({"preset": "strict"})["trainer"] == "trl"
    assert R.make_cfg({"preset": "strict", "loss": "answer"})["trainer"] == "torch"
    with pytest.raises(SystemExit):
        R.make_cfg({"trainer": "trl"})


def test_mf_cap_matches_legacy(tmp_path):
    run = make(tmp_path / "r", preset="strict", mf_cap=200)
    parts = []
    for f in "RAC":
        parts.append(tmp_path / f"{f}.jsonl")
        write_jsonl(parts[-1], [{**s, "split": "solidifi" if s["split"] == "aux" else "curated"}
                                for s in run.samples(f, run.train)])
    legacy.build_multifamily_sft(parts, tmp_path / "m.jsonl", cap_per_family=200)
    assert [s["messages"] for s in run.samples("M", run.train)] == [s["messages"] for s in read_jsonl(tmp_path / "m.jsonl")]


def test_custom_sft_only_accepts_verified_samples(tmp_path):
    rows = read_jsonl(ROOT / "data" / "retrain" / "sft" / "sft_R.jsonl")[:40]
    write_jsonl(tmp_path / "ok.jsonl", rows)
    run = R.CouncilRun(tmp_path / "r", ROOT, {"backend": "mock"}, custom={"R": tmp_path / "ok.jsonl"})
    assert run.samples("R", run.train) == rows
    assert R.CouncilRun(tmp_path / "r", ROOT).samples("R", run.train) == rows
    with pytest.raises(SystemExit):
        run.cv()
    forged = json.loads(json.dumps(rows[0]))
    forged["messages"][1]["content"] += " extra"
    write_jsonl(tmp_path / "bad.jsonl", [forged])
    for f in (tmp_path / "bad.jsonl", ROOT / "data" / "sft" / "sft_R.jsonl"):
        with pytest.raises(D.LeakageError):
            R.CouncilRun(tmp_path / "x", ROOT, {"backend": "mock"}, custom={"R": f})
    assert not (tmp_path / "x" / "config.json").exists()


def test_failed_config_does_not_stop_the_rest(tmp_path, monkeypatch):
    run = make(tmp_path)
    real = run._council

    def flaky(n, *a, **k):
        if n == "B":
            raise RuntimeError("CUDA out of memory")
        return real(n, *a, **k)

    monkeypatch.setattr(run, "_council", flaky)
    rep = run.holdout("B,C,E")
    assert set(rep["results"]) == {"C"} and set(rep["failed"]) == {"B", "E"}
    assert "FAILED" in (tmp_path / "holdout" / "report.md").read_text(encoding="utf-8")
    monkeypatch.setattr(run, "_council", real)
    assert set(run.holdout("B,C")["results"]) == {"B", "C"} and not run.failed
    run.fail_fast = True
    with pytest.raises(SystemExit):
        run.holdout("A,E")
    assert R.parse_configs("G,E,B") == ["E", "B", "G"]


def test_reports_force_and_reparse(tmp_path, monkeypatch):
    run = make(tmp_path)
    run.fit()
    run.force = True
    run.fit(["R"])
    assert list((tmp_path / "_archive").glob("*/adapters/R/done.json"))
    run.force = False
    run.holdout("B,E,F,G")
    d = tmp_path / "holdout"
    rep = read_json(d / "pred_E.report.json")
    assert rep["n_preds"] == 108 and rep["judge"]["invented_count"] == 0
    one = rep["per_source"][0]
    assert one["expert_decisions"][0]["raw"] and one["judge"]["raw"] is not None
    assert set(one["id_map"].values()) <= {r["alert_id"] for r in run.test}
    assert read_json(d / "pred_F.report.json")["fewshot"]["k"] == 4
    assert read_json(d / "meta_G.json")["g_model"] == R.G_MODEL
    assert (tmp_path / "adapters" / "R" / "train_meta.json").exists()

    run.force = True
    with pytest.raises(SystemExit):
        run.fit(["R"])
    before = read_jsonl(d / "pred_B.jsonl")
    run.holdout("B")
    assert read_jsonl(d / "pred_B.jsonl") == before and list((tmp_path / "_archive").glob("*/holdout/pred_B.jsonl"))
    run.force = False

    assert run.reparse() == {"B": 0, "E": 0, "F": 0, "G": 0}
    monkeypatch.setattr(agents, "_parse_single_shot", lambda raw, al: [
        {"alert_id": al[0].alert_id, "decision": "keep", "line": None, "reason": "new"}])
    assert run.reparse("B") == {"B": 108}


def test_full_and_unknown(tmp_path):
    run = make(tmp_path / "a")
    res = run.full("A")["results"]["A"]
    assert res["all"]["n"] == 300 and "WARNING" in (tmp_path / "a" / "full" / "report.md").read_text(encoding="utf-8")
    from slatriage.retrain.figures import payload
    assert payload(run)["eval_full"]["A"]["n_scored"] == 300 and not payload(run)["eval"]
    u = make(tmp_path / "b", with_unknown=True)
    res = u.full("A")["results"]["A"]
    assert res["all"]["n"] == 300 and len(read_jsonl(tmp_path / "b" / "full" / "pred_A.jsonl")) == 343


def test_restore_and_merge(tmp_path):
    src = tmp_path / "in"
    a = make(tmp_path / "w1" / "c1")
    a.fit()
    bundle.pack(a.out, src / "ds" / "whatever.zip")
    m = make(tmp_path / "w2" / "m", mf_cap=20)
    m.fit(["M"])
    bundle.pack(m.out, src / "m.zip", ["M"], adapters_only=True)
    other = make(src / "other", epochs=9)
    other.fit(["C"])
    write_json(src / "old" / "R" / "adapter_config.json", {})

    out = tmp_path / "new" / "c1"
    with pytest.raises(SystemExit, match="several"):
        bundle.restore(out, ["auto"], {}, [src])
    found = bundle.restore(out, ["auto"], {"epochs": 3}, [src])
    run = R.CouncilRun(out, ROOT)
    assert bundle.merge(run, found) == []  # M was trained with another cap
    with pytest.raises(SystemExit, match="old pipeline"):
        bundle.restore(tmp_path / "z", [str(src / "old")])

    m2 = make(tmp_path / "w3" / "m")
    m2.fit(["M"])
    z = bundle.pack(m2.out, roles=["M"], adapters_only=True)
    assert bundle.merge(run, bundle.restore(out, [str(z)])) == ["M"]
    assert "H" in run.holdout("H")["results"]
    with zipfile.ZipFile(z) as zf:
        assert "adapters/M/done.json" in zf.namelist() and not any("report" in n for n in zf.namelist())


def test_infer_on_new_alerts(tmp_path):
    sol = tmp_path / "Bank.sol"
    sol.write_text("// <yes> <report> REENTRANCY\ncontract Bank {\n  mapping(address=>uint) b;\n"
                   "  function w() public {\n    msg.sender.call.value(b[msg.sender])();\n    b[msg.sender] = 0;\n  }\n}\n")
    alerts = [{"alert_id": "x1", "detector": "reentrancy-eth", "lines": [4, 5, 6], "label": "keep",
               "description": f"Reentrancy in Bank.w() ({sol.as_posix()}#4-7):\n\t- call ({sol.as_posix()}#5)"},
              {"alert_id": "x2", "detector": "naming-convention", "lines": [1]}]
    write_jsonl(tmp_path / "al.jsonl", alerts)
    run = make(tmp_path / "r")
    run.fit()
    rows = ingest.load_rows(tmp_path / "al.jsonl", run.map_path, sol)
    assert len(rows) == 1 and "<report>" not in rows[0]["code"] and ">5:" in rows[0]["code"]
    s = run.infer(rows, "A,E", "bank")
    assert s["configs"]["E"]["score"]["tp"] == 1
    assert ingest.load_rows(tmp_path / "al.jsonl", run.map_path, sol) == rows
    with pytest.raises(SystemExit):
        ingest.load_rows(tmp_path / "al.jsonl", run.map_path)


def test_cli_one_shot(tmp_path, monkeypatch, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("retrain_council_cli", CLI[1])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def call(*args):
        monkeypatch.setattr(sys, "argv", ["retrain_council.py", *map(str, args)])
        mod.main()
        return capsys.readouterr().out

    out = tmp_path / "c1"
    monkeypatch.setenv("SLATRIAGE_SAVE_STEPS", "7")
    call("all", "--out", out, "--backend", "mock", "--configs", "A,E,B", "--epochs", "1.5")
    assert read_json(out / "config.json")["cfg"]["epochs"] == 1.5
    assert (tmp_path / "c1.zip").exists() and (tmp_path / "c1_adapters_R_A_C_J.zip").exists()
    assert "ho-excl" in call("score", "--out", out, "--exclude-sources", "reentrancy", "--dest", tmp_path / "s.json")
    assert "relative_gain_E_vs_B" in read_json(tmp_path / "s.json")
    with pytest.raises(SystemExit, match="FAILED"):
        call("holdout", "--out", tmp_path / "c2", "--restore", tmp_path / "c1.zip", "--configs", "E,H")
    assert "E already done" in capsys.readouterr().out


def test_notebooks_are_valid():
    for name in ("kaggle_retrain_council", "kaggle_retrain_eval", "kaggle_retrain_mf", "colab_retrain_council"):
        nb = read_json(ROOT / "notebooks" / f"{name}.ipynb")
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                compile("".join(c["source"]), name, "exec")


@pytest.mark.parametrize("args", [["kaggle_train.py"], ["kaggle_eval.py"], ["after_train.py"], ["colab_eval_rest.py"],
                                  ["colab_remaining.py"], ["train_lora.py", "--role", "R", "--do-train"]])
def test_legacy_scripts_are_blocked(tmp_path, args):
    extra = ["--out", tmp_path] if args[0] == "train_lora.py" else []
    env = {k: v for k, v in os.environ.items() if k != "SLATRIAGE_LEGACY"}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / args[0]), *map(str, args[1:] + extra)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    assert r.returncode != 0 and "retrain_council.py" in r.stdout + r.stderr
