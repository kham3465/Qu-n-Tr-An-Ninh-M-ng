"""Extension tests, second layer: CLI scripts, error paths, HF pool plumbing (with fakes), real data."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "labels" / "labels_v1.jsonl"
HOLDOUT = ROOT / "data" / "labels" / "holdout_sources.json"
SFT_DIR = ROOT / "data" / "sft" / "combined"

needs_data = pytest.mark.skipif(not (LABELS.exists() and HOLDOUT.exists()), reason="labels not bundled")
needs_sft = pytest.mark.skipif(not (SFT_DIR / "sft_R.jsonl").exists(), reason="combined SFT not bundled")


def _run(*args, **kw):
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True, **kw)


def _jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


# --- exclude-self -----------------------------------------------------------------------------------


def test_demo_never_sees_itself():
    from slatriage.fewshot import ShotBank, select_shots
    from tests.test_fewshot_mf import _pool  # noqa: PLC0415

    pool = _pool()
    bank = ShotBank({"R": select_shots(pool, "R", 4)}, k=4)
    victim = bank.by_family["R"][0]["alert_id"]
    full, cut = bank.expert("R"), bank.expert("R", exclude_id=victim)
    assert len(full) == 4 and len(cut) == 3
    assert all(victim not in u for u, _ in cut)
    assert bank.expert("R", exclude_id="nope") == full


def test_scoring_a_demo_alert_drops_it_from_its_own_prompt():
    from slatriage.council import run_config
    from slatriage.fewshot import ShotBank, select_shots
    from slatriage.schema import Alert
    from tests.test_fewshot_mf import MAP, RecordingLLM, _pool  # noqa: PLC0415

    pool = _pool()
    bank = ShotBank({f: select_shots(pool, f, 2) for f in ("R", "A", "C")}, k=2)
    demo = bank.by_family["R"][0]
    alert = Alert(alert_id=demo["alert_id"], detector="reentrancy-eth", family="R", lines=[3], source=demo["source"])
    llm = RecordingLLM()
    run_config("F", [alert], map_path=MAP, base_llm=llm, bank=bank)
    call = next(c for c in llm.calls if "Adjudicate this Slither alert" in c["user"])
    assert len(call["shots"]) == 1
    assert all(demo["alert_id"] not in u for u, _ in call["shots"])


# --- select_shots edge cases --------------------------------------------------------------------------


def test_select_shots_odd_small_and_missing_family():
    from slatriage.fewshot import select_shots
    from tests.test_fewshot_mf import _pool  # noqa: PLC0415

    pool = _pool()
    assert len(select_shots(pool, "R", 1)) == 1
    three = select_shots(pool, "R", 3)
    assert sorted(r["label"] for r in three) == ["drop", "keep", "keep"]  # odd k: extra keep
    assert len(select_shots(pool, "R", 50)) <= len([r for r in pool if r["family"] == "R"])  # no crash/dups
    ids = [r["alert_id"] for r in select_shots(pool, "R", 50)]
    assert len(ids) == len(set(ids))
    assert select_shots(pool, "O", 4) == []
    assert select_shots([], "R", 4) == []


def test_empty_bank_means_zero_shot_and_old_stub_still_works():
    """A backend without a `shots` parameter must keep working whenever there are no demos."""
    from slatriage.agents import ExpertAgent
    from slatriage.fewshot import ShotBank
    from slatriage.llm import LLMBackend
    from slatriage.schema import Alert

    class OldStub(LLMBackend):
        def generate(self, system, user, *, temperature=0.0, max_new_tokens=512):
            return '{"alert_id":"a1","decision":"keep","line":1,"reason":"ok"}'

    alert = Alert(alert_id="a1", detector="reentrancy-eth", family="R", lines=[1], source="x.sol")
    assert ExpertAgent("R", OldStub(), prompt_only=True).decide(alert).decision == "keep"
    assert ExpertAgent("R", OldStub(), prompt_only=True, bank=ShotBank({}, k=0)).decide(alert).decision == "keep"


# --- HF pool plumbing with fakes (no GPU, no torch) -------------------------------------------------


def _fake_pool(n_tokens):
    import numpy as np

    from slatriage.llm import HFModelPool

    seen = {}

    class Batch(dict):
        def to(self, _device):
            return self

    class Tok:
        pad_token_id = 0
        truncation_side = "right"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            seen["messages"] = messages
            return "PROMPT"

        def __call__(self, text, add_special_tokens=True, return_tensors=None, truncation=False, max_length=None):
            if return_tensors:
                seen["max_length"] = max_length
                return Batch(input_ids=np.zeros((1, min(n_tokens, max_length or n_tokens)), dtype=int))
            return {"input_ids": list(range(n_tokens))}

        def decode(self, ids, skip_special_tokens=True):
            return "decoded"

    class Param:
        device = "cpu"

    class Model:
        def parameters(self):
            return iter([Param()])

        def generate(self, **kw):
            n = kw["input_ids"].shape[-1]
            return np.zeros((1, n + 3), dtype=int)

    pool = HFModelPool("unit-test/model-7b")
    pool._tokenizer, pool._model = Tok(), Model()
    return pool, seen


def test_pool_puts_shots_between_system_and_user():
    pool, seen = _fake_pool(100)
    out = pool.generate("SYS", "QUERY", shots=[("u1", "a1"), ("u2", "a2")])
    assert out == "decoded"
    assert [m["role"] for m in seen["messages"]] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert seen["messages"][0]["content"] == "SYS" and seen["messages"][-1]["content"] == "QUERY"
    pool.generate("SYS", "QUERY")  # zero-shot path unchanged
    assert [m["role"] for m in seen["messages"]] == ["system", "user"]


def test_pool_input_cap_override_and_truncation_counter():
    pool, seen = _fake_pool(2500)
    pool.generate("S", "Q")
    assert seen["max_length"] == 2048 and pool.n_truncated == 1  # zero-shot default: 2500 > 2048
    pool.input_cap = 3072
    pool.generate("S", "Q")
    assert seen["max_length"] == 3072 and pool.n_truncated == 1  # fits now, counter unchanged
    from slatriage.llm import _HF_POOLS, pool_truncated, release_hf_pools

    release_hf_pools()
    _HF_POOLS["x"] = pool
    assert pool_truncated() == 1
    release_hf_pools()
    assert pool_truncated() == 0


def test_pool_select_reenables_adapter_after_base_role():
    """Base role switches LoRA off; the next adapter role must switch it back on."""
    from slatriage.llm import HFModelPool

    log = []

    class Peft:
        def disable_adapter_layers(self):
            log.append("off")

        def enable_adapter_layers(self):
            log.append("on")

        def set_adapter(self, name):
            log.append(f"set:{name}")

        def load_adapter(self, path, adapter_name):
            log.append(f"load:{adapter_name}")

    pool = HFModelPool("unit-test/model")
    pool._model, pool._peft, pool._loaded = object(), Peft(), {"M", "J"}
    pool.select("M", "/x/M")
    pool.select(None, None)
    pool.select("J", "/x/J")
    assert log == ["on", "set:M", "off", "on", "set:J"]


# --- run_council CLI ------------------------------------------------------------------------------------


@needs_data
@pytest.mark.parametrize("cfg", ["F", "FB", "H", "Hd"])
def test_cli_mock_new_configs_cover_every_gold_alert(tmp_path, cfg):
    out = tmp_path / f"pred_{cfg}.jsonl"
    r = _run("scripts/run_council.py", "--alerts", LABELS, "--config", cfg, "--backend", "mock",
             "--holdout", HOLDOUT, "--out", out)
    assert r.returncode == 0, r.stdout + r.stderr
    from slatriage.io_utils import read_jsonl
    from slatriage.metrics import filter_by_sources, score_aligned
    from slatriage.split import read_holdout

    held = read_holdout(HOLDOUT)
    gold = filter_by_sources(read_jsonl(LABELS), held)
    score = score_aligned(gold, read_jsonl(out))
    assert score["n_missing"] == 0 and score["parse_fail"] == 0 and score["n_scored"] > 100
    rep = json.loads(out.with_suffix(".report.json").read_text(encoding="utf-8"))
    assert rep["config"] == cfg and rep["n_truncated_prompts"] == 0
    if cfg in ("F", "FB"):
        demos = rep["fewshot"]["demos"]
        assert {f: len(v) for f, v in demos.items()} == {"R": 4, "A": 4, "C": 4}
        assert not ({d["source"] for v in demos.values() for d in v} & held)  # no hold-out demo, ever
    else:
        assert "fewshot" not in rep


@needs_data
def test_cli_shots_flag_and_bank_is_stable_across_runs(tmp_path):
    reps = []
    for i, k in enumerate((2, 2, 6)):
        out = tmp_path / f"p{i}.jsonl"
        r = _run("scripts/run_council.py", "--alerts", LABELS, "--config", "F", "--backend", "mock",
                 "--holdout", HOLDOUT, "--shots", k, "--out", out)
        assert r.returncode == 0, r.stdout + r.stderr
        reps.append(json.loads(out.with_suffix(".report.json").read_text(encoding="utf-8"))["fewshot"])
    assert reps[0] == reps[1]  # deterministic across processes (no hash randomisation leak)
    assert all(len(v) == 6 for v in reps[2]["demos"].values())


@needs_data
def test_cli_error_paths(tmp_path):
    out = tmp_path / "x.jsonl"
    base = ["scripts/run_council.py", "--alerts", LABELS, "--out", out]
    r = _run(*base, "--config", "H", "--backend", "hf")
    assert r.returncode != 0 and "--adapter-m" in (r.stdout + r.stderr)
    r = _run(*base, "--config", "H", "--backend", "hf", "--adapter-m", tmp_path)
    assert r.returncode != 0 and "--adapter-j" in (r.stdout + r.stderr)
    r = _run(*base, "--config", "F", "--backend", "mock", "--shot-holdout", tmp_path / "missing.json")
    assert r.returncode != 0 and "hold-out" in (r.stdout + r.stderr)
    assert not out.exists()  # failed before any prediction was written


# --- train_lora CLI / multi-family SFT -----------------------------------------------------------------


@needs_sft
def test_cli_roles_m_builds_sft_outside_repo_and_matches_union(tmp_path):
    from slatriage.dataset import load_sft_jsonl
    from slatriage.split import read_holdout

    r = _run("scripts/train_lora.py", "--roles", "M", "--prepare-only", "--out-dir", tmp_path / "ad")
    assert r.returncode == 0, r.stdout + r.stderr
    built = tmp_path / "ad" / "_sft" / "sft_M.jsonl"
    rows = load_sft_jsonl(built)
    total = sum(len(load_sft_jsonl(SFT_DIR / f"sft_{f}.jsonl")) for f in "RAC")
    assert len(rows) == total
    assert {r["family"] for r in rows} == {"R", "A", "C"}
    assert not ({str(r.get("source")) for r in rows} & read_holdout(HOLDOUT))
    for row in rows[:200]:  # family conditioning is in the system prompt of every row
        assert f"Your family is {row['family']}" in row["messages"][0]["content"]
        assert json.loads(row["messages"][-1]["content"])["decision"] == row["label"]
    assert not (SFT_DIR / "sft_M.jsonl").exists()  # never written into the versioned data dir


@needs_sft
def test_cli_roles_validation_and_all_excludes_m(tmp_path):
    r = _run("scripts/train_lora.py", "--roles", "R,X", "--prepare-only")
    assert r.returncode != 0 and "unknown roles" in (r.stdout + r.stderr)
    r = _run("scripts/train_lora.py", "--all", "--prepare-only", "--out-dir", tmp_path)
    assert r.returncode == 0 and "built multi-family" not in r.stdout
    r = _run("scripts/train_lora.py", "--roles", "R,M", "--prepare-only", "--out-dir", tmp_path)
    assert r.returncode == 0 and "built multi-family" in r.stdout
    r = _run("scripts/train_lora.py", "--roles", "M", "--prepare-only", "--mf-cap", "50", "--out-dir", tmp_path / "c")
    assert r.returncode == 0
    assert len(_jsonl(tmp_path / "c" / "_sft" / "sft_M.jsonl")) <= 150


@needs_sft
def test_merge_sft_cli_builds_m_beside_combined(tmp_path):
    from slatriage.dataset import load_sft_jsonl

    out = tmp_path / "combined"
    r = _run("scripts/merge_sft.py", "--out-dir", out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "combined M:" in r.stdout
    assert len(load_sft_jsonl(out / "sft_M.jsonl")) == sum(len(load_sft_jsonl(out / f"sft_{f}.jsonl")) for f in "RAC")
    r = _run("scripts/merge_sft.py", "--out-dir", tmp_path / "nomf", "--no-mf")
    assert r.returncode == 0 and not (tmp_path / "nomf" / "sft_M.jsonl").exists()


# --- after_train job table ------------------------------------------------------------------------------


def _after_train():
    spec = importlib.util.spec_from_file_location("after_train_under_test", ROOT / "scripts" / "after_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _plan(monkeypatch, tmp_path, *extra):
    mod = _after_train()
    cmds = []
    monkeypatch.setattr(mod, "_run", lambda cmd: cmds.append(cmd) or 0)
    monkeypatch.setattr(mod, "write_report", lambda **kw: {})
    monkeypatch.setattr(
        sys, "argv",
        ["after_train.py", "--run-hf", "--skip-baseline-a", "--pred-dir", str(tmp_path), "--adapters", "AD", *extra],
    )
    mod.main()
    return {c[c.index("--out") + 1].split("pred_")[-1].removesuffix(".jsonl"): c for c in cmds}


def test_after_train_default_jobs_unchanged(monkeypatch, tmp_path):
    plan = _plan(monkeypatch, tmp_path)
    assert set(plan) == {"B", "C", "D", "E", "E_noR", "G"}


def test_after_train_extension_jobs(monkeypatch, tmp_path):
    plan = _plan(monkeypatch, tmp_path, "--configs", "F,FB,H,Hd", "--shots", "6")
    assert set(plan) == {"F", "FB", "H", "Hd"}
    for cfg in ("F", "FB"):
        assert plan[cfg][plan[cfg].index("--config") + 1] == cfg
        assert plan[cfg][plan[cfg].index("--shots") + 1] == "6"
        assert "--adapter-m" not in plan[cfg]
    h, hd = plan["H"], plan["Hd"]
    assert h[h.index("--adapter-m") + 1].endswith("M") and h[h.index("--adapter-j") + 1].endswith("J")
    assert hd[hd.index("--adapter-m") + 1].endswith("M") and "--adapter-j" not in hd  # Judge untrained
    only = _plan(monkeypatch, tmp_path, "--configs", "E_noR")
    assert only["E_noR"][only["E_noR"].index("--config") + 1] == "E"  # noR is still config E


# --- kaggle_train role plumbing (pure logic, read from source) ---------------------------------------------


def test_kaggle_train_default_still_trains_all_four():
    src = (ROOT / "scripts" / "kaggle_train.py").read_text(encoding="utf-8")
    assert '"R,A,C,J"' in src and 'role_args = ["--all"] if roles == ["R", "A", "C", "J"]' in src
    assert "SLATRIAGE_ROLES" in src
