import json
from pathlib import Path

import pytest

from slatriage import metrics
from slatriage import prompts as P
from slatriage.io_utils import read_json, read_jsonl, write_json
from slatriage.retrain import council_prompts as CP
from slatriage.retrain import council_run as R
from slatriage.retrain import data as D
from slatriage.retrain import evaluate, sft, solidifi_aux
from slatriage.schema import Alert

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "retrain"


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(metrics, "bootstrap_f1_ci", lambda *a, **k: [0.0, 1.0])
    monkeypatch.setattr(evaluate, "group_ci", lambda *a, **k: [0.0, 1.0])


@pytest.fixture
def run(tmp_path):
    return R.CouncilRun(tmp_path / "run", ROOT, {"backend": "mock"})


def test_saved_sft_has_no_holdout(run):
    held_ids = {r["alert_id"] for r in run.test}
    for role in R.ROLES:
        rows = read_jsonl(DATA / "sft" / f"sft_{role}.jsonl")
        assert rows == run.samples(role, run.train)
        for s in rows:
            assert not {s["source"], *s.get("sources", [])} & run.held
            assert s.get("alert_id") not in held_ids
            assert not D.LEAK_MARKERS.search(s["messages"][1]["content"])


def test_guards(run):
    with pytest.raises(D.LeakageError):
        run.samples("R", run.train + run.test[:1])
    with pytest.raises(D.LeakageError):
        run.samples("J", run.train, run.train[:1])
    with pytest.raises(SystemExit):
        R.make_cfg({"solidifi": "v1"})


def test_strict_preset_reproduces_original_sft(tmp_path):
    run = R.CouncilRun(tmp_path, ROOT, {"preset": "strict", "backend": "mock"})
    v1 = [{**r, "label": r["label_v1"]} for r in run.train]
    for role in "RACJ":
        old = [s["messages"] for s in read_jsonl(ROOT / "data" / "sft" / "combined" / f"sft_{role}.jsonl")]
        new = [s["messages"] for s in run._generate(role, v1)]
        n = sum(s.get("split") != "aux" for s in run._generate(role, v1))
        assert new[:n] == old[:n]  # Curated part is identical
        assert len(new) < len(old)  # SolidiFI copies of hold-out code are gone
        if role != "J":
            kept = {json.dumps(m) for m in old}
            assert all(json.dumps(m) in kept for m in new)
    a = run.test[0]
    with CP.style_of("strict"):
        assert a["alert_id"] in P.expert_user(CP.to_alert(a, "strict"))


def test_clean_prompt_keeps_format_and_hides_identity(run):
    r = run.test[0]
    a = CP.to_alert(r, "clean")
    with CP.style_of("clean"):
        user, system = P.expert_user(a), P.expert_system(r["family"])
        assert "SWC-104" in P.single_prompt_system()
    assert r["alert_id"] not in user and r["source"] not in user and r["code"] in user
    assert "Reply with ONLY one JSON object" in system and f"Family {r['family']}:" in system
    assert "Family R:" not in P.expert_system("R") and '"source"' in P.expert_user(Alert.from_dict(r["raw"]))


def test_judge_samples_follow_experts(run):
    for s in run.samples("J", run.train):
        user = s["messages"][1]["content"]
        experts = json.loads(user.split("Expert decisions:\n")[1].split("\n\nOriginal alerts:")[0])
        ans = json.loads(s["messages"][2]["content"])
        assert [f["alert_id"] for f in ans["findings"]] == [e["alert_id"] for e in experts if e["decision"] == "keep"]
        assert ans["invented_count"] == 0 and len(experts) <= 6


def test_solidifi_rules():
    assert solidifi_aux.rule_label("reentrancy-unlimited-gas", "callme", "re_ent", "msg.sender.send(1);") == "drop"
    assert solidifi_aux.rule_label("reentrancy-eth", "withdrawFunds", "re_ent", "msg.sender.call.value(1)();") == "keep"
    assert solidifi_aux.rule_label("arbitrary-send-eth", "withdrawBal", "unchk", "msg.sender.send(b);") == "drop"
    assert solidifi_aux.rule_label("unchecked-send", "x", "unchk", "require(a.send(1));") is None
    rows = read_jsonl(DATA / "solidifi_v2.jsonl")
    assert rows and all(r["split"] == "aux" and not solidifi_aux.SUFFIX.search(r["code"] + r["description"]) for r in rows)
    assert not any(r["template"].startswith(("withdrawLeftOver", "sendToWinner", "sendto")) for r in rows)


def test_demos_come_from_train(run):
    for preset in ("clean", "strict"):
        bank = CP.shot_bank(run.train, preset)
        ids = {r["alert_id"] for r in run.train}
        assert all(d["alert_id"] in ids for v in bank.describe()["demos"].values() for d in v)
    code = "\n".join(f"{'>' if i == 80 else ' '}{i}: x = {i};" for i in range(100))
    assert ">80:" in CP.short_code(code, 200) and len(CP.short_code(code, 200)) < 230


def test_encode_masks_prompt():
    class Tok:
        eos_token_id = 0

        def apply_chat_template(self, m, **k):
            return "PPPP"

        def __call__(self, t, **k):
            return {"input_ids": [ord(c) for c in t], "offset_mapping": [(i, i + 1) for i in range(len(t))]}

    msgs = [{}, {}, {"content": '{"decision": "keep"}'}]
    ids, w, cut = sft.encode(Tok(), msgs, 100, "answer", 5.0)
    assert w[:4] == [0.0] * 4 and chr(ids[w.index(5.0)]) == "k" and ids[-1] == 0 and not cut
    ids, w, cut = sft.encode(Tok(), msgs, 22, "answer")
    assert cut and len(ids) == 22 and ids[-1] == 0
    assert set(sft.encode(Tok(), msgs, 100, "full")[1]) == {1.0}


def test_end_to_end(run, monkeypatch):
    seen = []

    class Spy(sft.MockTrainer):
        def fit(self, samples, out, seed, val=None):
            seen.append({x for s in samples for x in (s["source"], *s.get("sources", []))})
            return super().fit(samples, out, seed, val)

    monkeypatch.setattr(sft, "MockTrainer", Spy)
    with pytest.raises(SystemExit):
        run.holdout("E")
    assert run.cv(only_folds=[0]) is None
    assert not set().union(*seen) & {r["source"] for r in run.train if r["fold"] == 0}
    assert "experts_RAC" in run.cv()["results"]
    run.fit()
    assert not set().union(*seen) & run.held
    with pytest.raises(SystemExit):
        run.holdout("H")
    res = run.holdout("A,B,E,E_noR,F")["results"]
    assert res["E"]["paper"]["n_missing"] == 0 and res["E"]["paper"]["judge_changed"] == 0
    assert res["A"]["all"]["tp"] == 34
    assert {p["alert_id"] for p in read_jsonl(run.out / "holdout" / "pred_E.jsonl")} == {r["alert_id"] for r in run.test}
    assert "MOCK" in (run.out / "holdout" / "report.md").read_text(encoding="utf-8")
    stats = read_json(run.out / "report" / "paper_stats.json")
    assert set(stats["eval"]) == {"A", "B", "E", "E_noR", "F"} and stats["eval"]["E"]["n_scored"] == 108
    assert stats["sft"]["R"] == 133 and sum(stats["coverage"]["reentrancy"].values()) == 143
    assert stats["eval_loss"]["R"] and not stats["figures_missing"]
    assert (run.out / "report" / "figures" / "fig19_cv_train.png").exists()
    assert run.check()["J"]["adapter_verified"]
    done = run.out / "adapters" / "J" / "done.json"
    write_json(done, {**read_json(done), "train_sources": [next(iter(run.held))]})
    with pytest.raises(D.LeakageError):
        run.holdout("E")
    with pytest.raises(SystemExit):
        R.CouncilRun(run.out, ROOT, {"epochs": 9})


def test_guard_scans_samples(run):
    ok = run.samples("R", run.train)[0]
    h = run.test[0]
    for bad in ({**ok, "source": h["source"]}, {**ok, "alert_id": h["alert_id"]}, {**ok, "source": "x.sol"},
                {**ok, "messages": [{"content": h["alert_id"]}]}, {**ok, "messages": [{"content": h["source"]}]}):
        with pytest.raises(D.LeakageError):
            run.guard.check([bad])


def test_foreign_adapter_is_rejected(run):
    write_json(run.out / "adapters" / "M" / "done.json", {"train_sources": [], "sft": "other"})
    with pytest.raises(D.LeakageError):
        run.holdout("Hd")
    with pytest.raises(D.LeakageError):
        run.fit(["M"])
