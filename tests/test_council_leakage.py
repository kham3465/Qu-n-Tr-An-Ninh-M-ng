"""Hold-out data must never reach training, few-shot demos or CV, and labels must never reach inference."""

import copy
import json
import re
import shutil
from pathlib import Path

import pytest

from slatriage import metrics
from slatriage.io_utils import read_json, read_jsonl, write_json, write_jsonl
from slatriage.retrain import audit as AU
from slatriage.retrain import baselines as B
from slatriage.retrain import bundle, evaluate, sft, solidifi_aux
from slatriage.retrain import council_prompts as CP
from slatriage.retrain import council_run as R
from slatriage.retrain import data as D
from slatriage.retrain import overlap as OV
from slatriage.retrain.prompts import CRITERIA

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "retrain"
LABELS = read_jsonl(ROOT / "data" / "labels" / "labels_v2.jsonl")
HELD = D.load_holdout(ROOT / "data" / "labels" / "holdout_sources.json")
HELD_IDS = {x["alert_id"] for x in LABELS if x["source"] in HELD}
TRAIN_IDS = {x["alert_id"] for x in LABELS if x["source"] not in HELD and x["label"] in ("keep", "drop")}
ROWS = read_jsonl(DATA / "dataset.jsonl")
OVERLAP = read_json(DATA / "overlap.json")
LEAK = D.LeakageError


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(metrics, "bootstrap_f1_ci", lambda *a, **k: [0.0, 1.0])
    monkeypatch.setattr(evaluate, "group_ci", lambda *a, **k: [0.0, 1.0])
    monkeypatch.setattr(R.CouncilRun, "_figures", lambda self: None)


def make(path, data=None, root=ROOT, **cfg):
    return R.CouncilRun(path, root, {"backend": "mock", **cfg}, data)


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    return make(tmp_path_factory.mktemp("clean"))


@pytest.fixture(scope="module")
def strict(tmp_path_factory):
    return make(tmp_path_factory.mktemp("strict"), preset="strict")


@pytest.fixture(params=["clean", "strict"])
def any_run(request):
    return request.getfixturevalue(request.param)


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    for f in DATA.iterdir():
        if f.is_file():
            shutil.copy(f, d / f.name)
    return d


@pytest.fixture
def unsealed(monkeypatch):
    """Switch the fingerprint off, to prove the structural checks stand on their own."""
    monkeypatch.setattr(AU, "check_seal", lambda got: None)


def fake_root(tmp_path):
    root = tmp_path / "root"
    (root / "data" / "labels" / "v2").mkdir(parents=True)
    shutil.copytree(ROOT / "configs", root / "configs")
    for f in ("holdout_sources.json", "labels_v2.jsonl", "v2/lock.json"):
        shutil.copy(ROOT / "data" / "labels" / f, root / "data" / "labels" / f)
    return root


def ids_of(samples):
    return {i for s in samples for i in (s.get("alert_id"), *s.get("alert_ids", [])) if i}


def srcs_of(samples):
    return {x for s in samples for x in (s["source"], *s.get("sources", []))}


def flip(label):
    return {"keep": "drop", "drop": "keep"}.get(label, label)


def unique_held(run):
    """A hold-out alert whose code exists nowhere in train."""
    return next(r for r in run.test if not r["near_copy_in_train"] and len(r["code"]) > 600)


def with_user(s, text):
    s = copy.deepcopy(s)
    s["messages"][1]["content"] = text
    return s


# ---- 1. the split itself ------------------------------------------------------------------------
def test_split_is_the_fixed_one():
    assert len(HELD) == 34 and AU.holdout_id(HELD) == AU.HOLDOUT_ID
    train = [r for r in ROWS if r["split"] == "train"]
    test = [r for r in ROWS if r["split"] == "holdout"]
    assert (len(train), len(test)) == (192, 108)
    assert {r["alert_id"] for r in train} == TRAIN_IDS
    assert {r["source"] for r in test} <= HELD and not {r["source"] for r in train} & HELD
    assert not {r["group"] for r in train} & {r["group"] for r in test}
    assert all(r["fold"] is None for r in test)


def test_folds_never_split_a_file_or_identical_code():
    seen = {}
    for r in ROWS:
        if r["split"] == "train":
            for k in (r["source"], r["group"], r["fingerprint"]):
                assert seen.setdefault(k, r["fold"]) == r["fold"]


def test_data_matches_the_audited_version():
    AU.check_seal(AU.seal_of(ROOT, DATA))
    AU.check_dataset(ROWS, LABELS, HELD, ROOT / "data" / "labels" / "v2" / "lock.json")


# ---- 2. what training actually receives ---------------------------------------------------------
def test_no_holdout_in_any_training_sample(any_run):
    prefixes = {i.rsplit("__", 1)[0] for i in HELD_IDS}
    for role in R.ROLES:
        s = any_run.samples(role, any_run.train)
        assert s and all(x.get("alert_id") or x.get("alert_ids") for x in s)
        assert not ids_of(s) & HELD_IDS and not srcs_of(s) & HELD
        assert not ids_of(s) & OV.banned_ids(OVERLAP)
        text = "\n".join(AU.sample_text(x) for x in s)
        assert not any(h in text for h in HELD)
        assert not any(p + "__" in text or p + ".sol" in text for p in prefixes)


def test_training_uses_every_train_alert_and_v2_labels(any_run):
    gold = {x["alert_id"]: x["label"] for x in LABELS}
    s = [x for x in any_run.samples("M", any_run.train) if x["split"] != "aux"]
    assert ids_of(s) == TRAIN_IDS
    assert all(x["label"] == gold[x["alert_id"]] == json.loads(x["messages"][2]["content"])["decision"] for x in s)


def test_clean_training_prompts_share_no_private_code_with_holdout(clean):
    """Independent of the guard: no long code line found only in hold-out appears in training text."""
    norm = lambda c: {re.sub(r"\s+", "", ln) for ln in OV.plain(c).split("\n")}
    legit = set().union(*(norm(r["code"]) for r in clean.train + clean.aux))
    private = {ln for r in clean.test for ln in norm(r["code"]) if len(ln) > 40} - legit
    assert len(private) > 100
    for role in "RAC":
        for s in clean.samples(role, clean.train):
            assert not norm(s["messages"][1]["content"]) & private


def test_trainer_never_sees_holdout_or_the_scored_fold(tmp_path, monkeypatch):
    calls = []

    class Spy(sft.MockTrainer):
        def fit(self, samples, out, seed, val=None):
            calls.append((Path(out), ids_of(samples), srcs_of(samples), ids_of(val or [])))
            return super().fit(samples, out, seed, val)

    monkeypatch.setattr(sft, "MockTrainer", Spy)
    run = make(tmp_path)
    run.cv(roles=("R", "A", "C", "M"))
    run.fit(R.ROLES)
    assert len(calls) == 25
    for out, ids, srcs, val in calls:
        assert not (ids | val) & HELD_IDS and not srcs & HELD
        if "cv" in out.parts:
            fold = {r["alert_id"] for r in run.train if f"f{r['fold']}" == out.parent.name}
            assert not ids & fold and val and val <= fold
        else:
            assert not val


def test_changing_holdout_changes_nothing_upstream(tmp_path, unsealed):
    """Flip every hold-out label and alter hold-out code: training, demos, CV and baselines stay identical."""
    root, d = fake_root(tmp_path), tmp_path / "d"
    shutil.copytree(DATA, d)
    labels = [{**x, "label": flip(x["label"])} if x["source"] in HELD else x for x in LABELS]
    write_jsonl(root / "data" / "labels" / "labels_v2.jsonl", labels)
    write_json(root / "data" / "labels" / "v2" / "lock.json", {"labels": D.labels_digest(labels)})
    write_jsonl(d / "dataset.jsonl", [{**r, "label": flip(r["label"]), "code": r["code"] + "\n 99999: zzz = 1;"}
                                      if r["split"] == "holdout" else r for r in ROWS])
    a, b = make(tmp_path / "a"), make(tmp_path / "b", d, root)
    assert a.test[0]["label"] != b.test[0]["label"]
    for role in R.ROLES:
        assert a.samples(role, a.train) == b.samples(role, b.train)
    assert a.bank().describe() == b.bank().describe() and a.hard == b.hard
    assert a._refs(a.train) == b._refs(b.train)


def test_reference_models_fit_on_train_only(clean, monkeypatch):
    fitted = []

    class Spy(B.DetectorMajority):
        def fit(self, rows):
            fitted.extend(r["alert_id"] for r in rows)
            return super().fit(rows)

    monkeypatch.setattr(B, "BASELINES", {"detector_majority": Spy, "logreg": Spy})
    clean._refs(clean.test, clean.train)
    assert fitted and set(fitted) <= TRAIN_IDS


def test_criteria_in_prompts_name_no_contract():
    text = " ".join(CRITERIA.values())
    names = {Path(h).stem.lower() for h in HELD}
    assert not any(n in text.lower() for n in names) and "0x" not in text


# ---- 3. tampered data files ---------------------------------------------------------------------
def _edit(fn):
    rows = copy.deepcopy(ROWS)
    tr = next(r for r in rows if r["split"] == "train")
    te = next(r for r in rows if r["split"] == "holdout")
    fn(rows, tr, te)
    return rows


TAMPER = {
    "holdout marked as train": lambda rows, tr, te: te.update(split="train", fold=0),
    "holdout under a new id": lambda rows, tr, te: rows.append({**te, "alert_id": "new", "source": tr["source"],
                                                                "split": "train", "fold": tr["fold"],
                                                                "group": tr["group"]}),
    "holdout content under a train id": lambda rows, tr, te: tr.update(code=te["code"], scope=te["scope"],
                                                                       description=te["description"]),
    "holdout code under a train id": lambda rows, tr, te: tr.update(code=te["code"]),
    "flipped label": lambda rows, tr, te: te.update(label=flip(te["label"])),
    "dropped hard alert": lambda rows, tr, te: rows.remove(te),
    "holdout in a fold": lambda rows, tr, te: te.update(fold=0),
    "hidden twin": lambda rows, tr, te: next(r for r in rows if r.get("twin_in_train")).update(twin_in_train=False),
    "file split over folds": lambda rows, tr, te: _split_file(rows),
}


def _split_file(rows):
    srcs = [r["source"] for r in rows if r["split"] == "train"]
    r = next(r for r in rows if srcs.count(r["source"]) > 1)
    r.update(fold=(r["fold"] + 1) % 5, group="solo")


@pytest.mark.parametrize("case", TAMPER)
def test_tampered_dataset_is_refused(case, tmp_path, data, unsealed):
    write_jsonl(data / "dataset.jsonl", _edit(TAMPER[case]))
    with pytest.raises(LEAK):
        make(tmp_path / "r", data)


def test_seal_catches_what_structure_cannot(tmp_path, data):
    write_jsonl(data / "dataset.jsonl", _edit(lambda rows, tr, te: tr.update(code=tr["code"] + "\n 99999: x = 1;")))
    with pytest.raises(LEAK, match="audited version"):
        make(tmp_path / "r", data)


def test_edited_holdout_list_or_labels_are_refused(tmp_path, unsealed):
    root = fake_root(tmp_path)
    lab = root / "data" / "labels"
    write_json(lab / "holdout_sources.json", {"sources": sorted(HELD)[1:]})
    with pytest.raises(LEAK):
        make(tmp_path / "r", DATA, root)
    write_json(lab / "holdout_sources.json", {"sources": []})
    with pytest.raises(LEAK):
        make(tmp_path / "r", DATA, root)
    (lab / "holdout_sources.json").unlink()
    with pytest.raises(FileNotFoundError):
        make(tmp_path / "r", DATA, root)
    shutil.copy(ROOT / "data" / "labels" / "holdout_sources.json", lab)
    write_jsonl(lab / "labels_v2.jsonl", [{**x, "label": flip(x["label"])} for x in LABELS])
    with pytest.raises(LEAK, match="lock.json"):
        make(tmp_path / "r", DATA, root)


def test_unknown_file_cannot_smuggle_scored_alerts(tmp_path, data, unsealed):
    write_jsonl(data / "unknown.jsonl", [*read_jsonl(data / "unknown.jsonl"), ROWS[0]])
    with pytest.raises(LEAK):
        make(tmp_path / "r", data)


# ---- 4. auxiliary SolidiFI data -----------------------------------------------------------------
def test_aux_data_holds_no_copy_of_holdout(clean):
    assert OVERLAP["solidifi"]["aux_max_sim"] < solidifi_aux.NEAR_COPY
    assert len(OV.banned_ids(OVERLAP)) == 1246
    AU.check_aux(read_jsonl(DATA / "solidifi_v2.jsonl"), clean.test, OVERLAP)


@pytest.mark.parametrize("case", ["curated source", "banned id", "banned template", "copied code", "holdout id"])
def test_bad_aux_rows_are_refused(case, clean):
    aux, h = copy.deepcopy(read_jsonl(DATA / "solidifi_v2.jsonl")[:2]), unique_held(clean)
    aux[0].update({"curated source": {"source": h["source"]},
                   "banned id": {"alert_id": sorted(OV.banned_ids(OVERLAP))[0]},
                   "banned template": {"template": "sendto/txorigin"},
                   "copied code": {"code": h["scope"]},
                   "holdout id": {"alert_id": h["alert_id"]}}[case])
    with pytest.raises(LEAK):
        AU.check_aux(aux, clean.test, OVERLAP)


def test_aux_builder_drops_copies_of_holdout(tmp_path):
    body = "function withdrawLeftOver() public {\n  while (paid) {\n    msg.sender.send(this.balance);\n  }\n}\n"
    (tmp_path / "h.sol").write_text("contract L {\n" + body + "}\n")
    (tmp_path / "F").mkdir()
    (tmp_path / "F" / "buggy_1.sol").write_text(
        "contract X {\n" + body.replace("withdrawLeftOver", "withdrawLeftOver_unchk3") + "}\n")
    alert = {"alert_id": "F_buggy_1__unchecked-send_0", "source": "solidifi/F/buggy_1.sol", "family": "C",
             "detector": "unchecked-send", "label": "keep", "lines": [4],
             "description": "X.withdrawLeftOver_unchk3() (a.sol#2-6) ignores return value by "
                            "msg.sender.send(this.balance) (a.sol#4)"}
    assert len(solidifi_aux.build([alert], tmp_path, tmp_path, set())[0]) == 1
    rows, stats = solidifi_aux.build([alert], tmp_path, tmp_path, {"h.sol"})
    assert not rows and stats["near_copy_of_holdout"] == 1
    assert list(OV.solidifi_copies([alert], tmp_path, OV.held_functions(tmp_path, {"h.sol"}))) == [alert["alert_id"]]


def test_strict_preset_filters_legacy_solidifi(strict):
    for role in "RACJ":
        text = "\n".join(AU.sample_text(s) for s in strict.legacy[role])
        assert not re.search(r"sendto_txorigin|sendToWinner_unchk|withdrawLeftOver_unchk", text)
    for s in strict.legacy["J"]:
        kept = {e["alert_id"] for e in CP._judge_parts(s)[0] if e["decision"] == "keep"}
        assert {f["alert_id"] for f in json.loads(s["messages"][2]["content"])["findings"]} == kept
    bad = next(s for s in CP.legacy_solidifi(ROOT / "data" / "sft", "A") if s["alert_id"] in strict.guard.banned)
    with pytest.raises(LEAK):
        strict.guard.check([bad])


def test_missing_overlap_file_stops(tmp_path, data):
    (data / "overlap.json").unlink()
    with pytest.raises(LEAK):
        make(tmp_path / "r", data, preset="strict")


def test_drop_near_copies_option(tmp_path):
    run = make(tmp_path, drop_near_copies=True)
    assert len(run.train) == 192 - len(OVERLAP["train"]) and len(run.test) == 108
    for role in R.ROLES:
        assert not ids_of(run.samples(role, run.train)) & set(OVERLAP["train"])
    assert not {d["alert_id"] for v in run.bank().describe()["demos"].values() for d in v} & set(OVERLAP["train"])
    assert run.check()["holdout_near_copies_in_train"] == 0


# ---- 5. the guard on generated samples ----------------------------------------------------------
def test_guard_rejects_disguised_samples(any_run):
    ok = any_run.samples("R", any_run.train)[0]
    h = unique_held(any_run)
    other = next(r for r in any_run.train if r["source"] != ok["source"])
    user = ok["messages"][1]["content"]
    bad = [{**ok, "source": h["source"]}, {**ok, "sources": [h["source"]]}, {**ok, "alert_id": h["alert_id"]},
           {**ok, "alert_ids": [h["alert_id"]]}, {**ok, "source": other["source"]},
           {**ok, "label": flip(ok["label"])}, {k: v for k, v in ok.items() if k != "alert_id"},
           {**ok, "split": "aux", "source": "solidifi/x/buggy_1.sol", "alert_id": "x_buggy_1__reentrancy-eth_0"},
           {**ok, "split": "aux", "alert_id": "made_up"},
           with_user(ok, user + h["alert_id"]), with_user(ok, user + h["source"]),
           with_user(ok, user + h["source"].replace("/", "\\"))]
    for s in bad:
        with pytest.raises(LEAK):
            any_run.guard.check([s])


def test_guard_recognises_holdout_code_without_ids(any_run):
    ok = any_run.samples("R", any_run.train)[0]
    fresh = [r for r in any_run.test if not r["near_copy_in_train"]]
    for s in CP.expert_samples(fresh, any_run.preset):
        text = s["messages"][1]["content"]
        if any_run.preset == "strict":  # keep only the snippet, so ids cannot give it away
            text = json.loads(text.split("\n", 1)[1].rsplit("\n", 1)[0])["snippet"]
        with pytest.raises(LEAK, match="hold-out code"):
            any_run.guard.check([with_user(ok, text)])


def test_guard_rejects_foreign_alerts_in_judge_prompts(any_run):
    ok = any_run.samples("J", any_run.train)[0]
    with pytest.raises(LEAK):
        any_run.guard.check([{**ok, "alert_ids": [*ok["alert_ids"], ok["alert_ids"][0] + "x"]}])
    stolen = CP.judge_samples(any_run.test[:3], any_run.preset)[0]
    with pytest.raises(LEAK):
        any_run.guard.check([{**stolen, "source": ok["source"], "sources": [ok["source"]]}])
    if any_run.preset == "strict":
        with pytest.raises(LEAK):
            any_run.guard.check([with_user(ok, stolen["messages"][1]["content"])])


def test_rows_passed_to_training_must_be_genuine(clean):
    h, t = unique_held(clean), clean.train[0]
    for row in (h, {**h, "split": "train"}, {**t, "code": h["code"]}, {**t, "label": flip(t["label"])}):
        with pytest.raises(LEAK):
            clean.samples("M", [row])
    with pytest.raises(LEAK):
        clean._fit("R", clean.train, clean.out / "never" / "R", [h])  # hold-out as validation loss


def test_custom_sft_cannot_carry_holdout(tmp_path, clean):
    h = unique_held(clean)
    t = next(r for r in clean.train if r["family"] == h["family"])
    write_jsonl(tmp_path / "c.jsonl", CP.expert_samples([{**h, "alert_id": t["alert_id"], "source": t["source"],
                                                          "label": t["label"], "split": "train"}], "clean"))
    with pytest.raises(LEAK):
        R.CouncilRun(tmp_path / "r", ROOT, {"backend": "mock"}, custom={h["family"]: tmp_path / "c.jsonl"})


def test_saved_config_cannot_bypass_validation(tmp_path):
    run = make(tmp_path)
    cfg = read_json(tmp_path / "config.json")
    write_json(tmp_path / "config.json", {**cfg, "cfg": {**run.cfg, "solidifi": "v1"}})
    with pytest.raises(SystemExit):
        R.CouncilRun(tmp_path, ROOT)


# ---- 6. few-shot demos --------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(5))
def test_demos_are_training_alerts_for_any_seed(any_run, seed):
    bank = CP.shot_bank(any_run.train, any_run.preset, 8, seed)
    any_run.check_bank(bank)
    assert {d["alert_id"] for v in bank.describe()["demos"].values() for d in v} <= TRAIN_IDS


def test_holdout_demo_is_refused(any_run):
    with pytest.raises(LEAK):
        any_run.check_bank(CP.shot_bank(any_run.test, any_run.preset))
    bank = any_run.bank()
    rows = copy.deepcopy(bank.by_family)
    rows["R"][0]["snippet"] = unique_held(any_run)["code"]
    with pytest.raises(LEAK):
        any_run.check_bank(type(bank)(rows, k=4))


# ---- 7. inference sees no labels ----------------------------------------------------------------
def _prompts(run, monkeypatch, rows, tmp):
    seen, real = [], R.DryLLM.generate

    def spy(self, system, user, **k):
        seen.append((system, user, json.dumps(k.get("shots"))))
        return real(self, system, user, **k)

    with monkeypatch.context() as m:
        m.setattr(R.DryLLM, "generate", spy)
        bank = run.bank()
        for n in ("B", "C", "F", "FB", "G"):
            run._council(n, rows, tmp, R.Store(tmp / f"{n}.jsonl"), bank if n in ("F", "FB") else None)
    return seen


def test_inference_prompts_do_not_depend_on_labels(tmp_path, monkeypatch, any_run):
    rows = any_run.test[:30]
    other = [{**r, "label": flip(r["label"]), "label_v1": flip(r["label_v1"]), "label_confidence": "x"} for r in rows]
    a = _prompts(any_run, monkeypatch, rows, tmp_path / "a")
    assert a and a == _prompts(any_run, monkeypatch, other, tmp_path / "b")
    for _, user, shots in a:
        assert '"label"' not in user and "Labeled" not in user
        if any_run.preset == "clean":
            assert not D.LEAK_MARKERS.search(user) and not any(r["alert_id"] in user for r in rows)
        if shots != "null":
            assert not any_run.guard.rx.search(shots) and not any_run.guard.copied(json.loads(shots)[0][0])


def test_blind_removes_every_label_field(clean):
    for r in clean._feed(clean.test, "holdout"):
        assert not {"label", "label_v1", "label_confidence"} & (set(r) | set(r["raw"]))


# ---- 8. adapters, caches and results ------------------------------------------------------------
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(metrics, "bootstrap_f1_ci", lambda *a, **k: [0.0, 1.0])
    mp.setattr(evaluate, "group_ci", lambda *a, **k: [0.0, 1.0])
    mp.setattr(R.CouncilRun, "_figures", lambda self: None)
    run = make(tmp_path_factory.mktemp("t") / "run")
    run.fit(("R", "A", "C", "M"))
    run.holdout("Hd")
    run.cv([0], ("C",))
    mp.undo()
    return run.out


@pytest.fixture
def done(trained, tmp_path):
    shutil.copytree(trained, tmp_path / "run")
    return R.CouncilRun(tmp_path / "run", ROOT)


def _patch(path, **kw):
    write_json(path, {**read_json(path), **kw})


def test_report_has_score_without_near_copies(done):
    res = read_json(done.out / "holdout" / "report.json")["results"]["Hd"]
    assert res["without_near_copies"]["n"] == 108 - len(OVERLAP["holdout"])


def test_swapped_weights_are_refused(done):
    (done.out / "adapters" / "M" / "mock.json").write_text('{"n": "old leaked adapter"}')
    for call in (lambda: done.holdout("Hd"), lambda: done.holdout("A"), lambda: done.reparse("Hd"), done.check):
        with pytest.raises(LEAK):
            call()
    from slatriage.retrain.figures import payload
    with pytest.raises(LEAK):
        payload(done)


@pytest.mark.parametrize("change", [{"train_sources": [sorted(HELD)[0]]}, {"sft": "x"}, {"role": "R"},
                                    {"holdout_id": None}, {"weights": ""}])
def test_adapter_with_bad_provenance_is_refused(done, change):
    _patch(done.out / "adapters" / "M" / "done.json", **change)
    with pytest.raises(LEAK):
        done.holdout("Hd")


def test_edited_training_log_is_refused(done):
    f = done.out / "adapters" / "M" / "sft_M.jsonl"
    write_jsonl(f, read_jsonl(f)[1:])
    with pytest.raises(LEAK):
        done.holdout("Hd")


def test_planted_results_are_refused(done):
    d = done.out / "holdout"
    write_jsonl(d / "pred_D.jsonl", [{"alert_id": r["alert_id"], "source": r["source"], "decision": r["label"]}
                                     for r in done.test])
    write_json(d / "meta_D.json", {})
    with pytest.raises(LEAK):
        done.holdout("D")
    (d / "meta_D.json").unlink()
    write_jsonl(d / "pred_Hd.jsonl", read_jsonl(d / "pred_D.jsonl"))
    with pytest.raises(LEAK):
        done.holdout("Hd")


def test_cache_of_another_adapter_is_ignored(done):
    cache = done.out / "holdout" / "cache.jsonl"
    mine = done._check_adapter(done.out / "adapters" / "M")
    assert {v[3] for v in R.Store(cache).mem.values()} == {mine, "base"}
    # Answers left behind by an earlier adapter M must not be replayed for the current one.
    (done.out / "adapters" / "M" / "mock.json").write_text('{"n": 1}')
    _patch(done.out / "adapters" / "M" / "done.json", weights=AU.weights_id(done.out / "adapters" / "M"))
    (done.out / "holdout" / "meta_Hd.json").unlink()
    done._replay = True
    with pytest.raises(R.CacheMiss):
        done._council("Hd", R.blind(done.test), done.out / "adapters", R.Store(cache))


def test_edited_config_after_scoring_is_refused(done):
    cfg = read_json(done.out / "config.json")
    write_json(done.out / "config.json", {**cfg, "cfg": {**cfg["cfg"], "shots": 2}})
    with pytest.raises(LEAK):
        R.CouncilRun(done.out, ROOT).holdout("A")


def test_planted_cv_result_is_refused(done):
    f = done.out / "cv" / "C_f0.json"
    _patch(f, train_sources=[r["source"] for r in done.train if r["fold"] == 0])
    with pytest.raises(LEAK):
        done.cv([0], ("C",))


def test_merge_refuses_tampered_adapter(done, tmp_path):
    (done.out / "adapters" / "M" / "mock.json").write_text("{}")
    new = make(tmp_path / "new")
    with pytest.raises(LEAK):
        bundle.merge(new, bundle.restore(new.out, [str(done.out)]))
    assert not (new.out / "adapters" / "M").exists()


def test_leftover_weights_are_discarded_before_training(tmp_path, monkeypatch):
    seen = []

    class Spy(sft.MockTrainer):
        def fit(self, samples, out, seed, val=None):
            seen.append((Path(out) / "adapter_model.safetensors").exists())
            return super().fit(samples, out, seed, val)

    monkeypatch.setattr(sft, "MockTrainer", Spy)
    run = make(tmp_path)
    (tmp_path / "adapters" / "C").mkdir(parents=True)
    (tmp_path / "adapters" / "C" / "adapter_model.safetensors").write_text("old")
    run.fit(["C"])
    assert seen == [False]


def test_trl_checkpoint_from_other_data_is_dropped(tmp_path, monkeypatch):
    from slatriage import train_qlora
    (tmp_path / "checkpoints" / "checkpoint-5").mkdir(parents=True)
    write_json(tmp_path / "ckpt_sig.json", {"sig": "other"})
    seen = []

    def fake(**k):
        seen.append(sft.has_checkpoint(tmp_path))
        write_json(tmp_path / "train_meta.json", {"n_train": 1, "n_val": 0})

    monkeypatch.setattr(train_qlora, "train_one_role", fake)
    sft.TRLTrainer(R.make_cfg({"preset": "strict"})).fit([{"messages": []}], tmp_path, 0)
    assert seen == [False]


# ---- 9. recomputation from raw sources (only where data/raw exists) -----------------------------
RAW = ROOT / "data" / "raw" / "smartbugs-curated"


@pytest.mark.skipif(not (RAW / "dataset").exists(), reason="data/raw is not in git")
def test_dataset_is_reproducible_from_raw_sources():
    assert D.build(LABELS, HELD, RAW) == ROWS
