"""Resume safety: atomic progress files and a report that cannot drift from the preds file."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _council():
    spec = importlib.util.spec_from_file_location("run_council_under_test", ROOT / "scripts" / "run_council.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_write_jsonl_is_atomic_when_the_writer_dies(tmp_path):
    from slatriage.io_utils import read_jsonl, write_jsonl

    p = tmp_path / "pred.jsonl"
    write_jsonl(p, [{"i": 1}, {"i": 2}])

    def dying():
        yield {"i": 3}
        raise RuntimeError("session killed")

    with pytest.raises(RuntimeError):
        write_jsonl(p, dying())
    assert read_jsonl(p) == [{"i": 1}, {"i": 2}]  # old progress intact, not truncated
    assert not list(tmp_path.glob("*.tmp"))  # no stray temp file


def test_write_json_is_atomic_and_roundtrips(tmp_path):
    from slatriage.io_utils import read_json, write_json

    p = tmp_path / "r.report.json"
    write_json(p, {"a": "tiếng Việt", "n": 1})
    assert read_json(p) == {"a": "tiếng Việt", "n": 1}

    class Boom:
        pass

    with pytest.raises(TypeError):
        write_json(p, {"x": Boom()})
    assert read_json(p) == {"a": "tiếng Việt", "n": 1}
    assert not list(tmp_path.glob("*.tmp"))


def _ps(src, invented):
    return {"sol_path": src, "judge": {"invented_count": invented}}


def _write_state(tmp_path, preds_sources, per_source, stored_total):
    out = tmp_path / "pred_E.jsonl"
    out.write_text(
        "\n".join(json.dumps({"alert_id": f"a_{s}", "source": s, "decision": "keep"}) for s in preds_sources) + "\n",
        encoding="utf-8",
    )
    out.with_suffix(".report.json").write_text(
        json.dumps({"invented_count": stored_total, "per_source": per_source}), encoding="utf-8"
    )
    return out


def test_resume_drops_report_entries_for_sources_not_in_preds(tmp_path):
    """Killed after the report write but before the preds write: that source is re-run, not double counted."""
    rc = _council()
    out = _write_state(tmp_path, ["a.sol"], [_ps("a.sol", 2), _ps("b.sol", 5)], stored_total=7)
    preds, done, per_source, invent = rc.load_resume(out)
    assert done == {"a.sol"} and [p["sol_path"] for p in per_source] == ["a.sol"]
    assert invent == 2  # b.sol's 5 will be recomputed when b.sol runs again


def test_resume_recomputes_invent_when_report_lags_behind_preds(tmp_path):
    """Old write order (preds first) could leave a done source out of the report: aggregate was trusted blindly."""
    rc = _council()
    out = _write_state(tmp_path, ["a.sol", "b.sol"], [_ps("a.sol", 2), _ps("b.sol", 4)], stored_total=2)
    _, _, per_source, invent = rc.load_resume(out)
    assert invent == 6 and len(per_source) == 2  # follows the per-source entries, not the stale aggregate


def test_resume_dedups_sources_and_survives_bad_report(tmp_path):
    rc = _council()
    out = _write_state(tmp_path, ["a.sol"], [_ps("a.sol", 1), _ps("a.sol", 3)], stored_total=4)
    _, _, per_source, invent = rc.load_resume(out)
    assert len(per_source) == 1 and invent == 3  # last entry wins, no double count
    out.with_suffix(".report.json").write_text("{not json", encoding="utf-8")
    preds, done, per_source, invent = rc.load_resume(out)
    assert done == {"a.sol"} and per_source == [] and invent == 0


def test_resume_handles_judge_null_for_non_council_configs(tmp_path):
    rc = _council()
    out = _write_state(tmp_path, ["a.sol"], [{"sol_path": "a.sol", "judge": None}], stored_total=0)
    assert rc.load_resume(out)[3] == 0


@pytest.mark.parametrize("name", ["E", "D", "C", "E_noR", "B"])
def test_recomputed_invent_matches_stored_total_on_real_reports(name):
    """Sanity on the reports that produced the published numbers: the new rule must not change them."""
    rc = _council()
    out = ROOT / "reports" / f"pred_{name}.jsonl"
    rp = out.with_suffix(".report.json")
    if not (out.exists() and rp.exists()):
        pytest.skip("report not present locally")
    stored = json.loads(rp.read_text(encoding="utf-8"))
    preds, done, per_source, invent = rc.load_resume(out)
    assert invent == int(stored.get("invented_count") or 0), name
    assert len(per_source) == len(done) == len({str(p.get("source")) for p in preds})


def _run_main(rc, monkeypatch, argv):
    monkeypatch.setattr("sys.argv", ["run_council.py", *map(str, argv)])
    rc.main()


@pytest.mark.parametrize("config", ["E", "F", "H"])
def test_interrupted_run_resumes_to_the_same_result_as_a_clean_run(tmp_path, monkeypatch, config):
    """Kill after N sources, resume, compare with an uninterrupted run (preds, invent, per-source report)."""
    from slatriage.io_utils import read_jsonl

    labels = ROOT / "data" / "labels" / "labels_v1.jsonl"
    holdout = ROOT / "data" / "labels" / "holdout_sources.json"
    if not labels.exists():
        pytest.skip("labels not bundled")
    common = ["--alerts", labels, "--config", config, "--backend", "mock", "--holdout", holdout]

    clean = tmp_path / "clean.jsonl"
    _run_main(_council(), monkeypatch, [*common, "--out", clean])

    rc = _council()
    real, calls = rc.run_config, {"n": 0}

    def dying(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 11:
            raise KeyboardInterrupt("session killed")
        return real(*a, **kw)

    monkeypatch.setattr(rc, "run_config", dying)
    cut = tmp_path / "cut.jsonl"
    with pytest.raises(KeyboardInterrupt):
        _run_main(rc, monkeypatch, [*common, "--out", cut])
    half = read_jsonl(cut)
    assert 0 < len({p["source"] for p in half}) == 10  # progress survived the kill

    _run_main(_council(), monkeypatch, [*common, "--out", cut])  # fresh process, same command
    key = lambda p: (p["source"], p["alert_id"])  # noqa: E731
    a, b = sorted(read_jsonl(clean), key=key), sorted(read_jsonl(cut), key=key)
    assert a == b
    ra = json.loads(clean.with_suffix(".report.json").read_text(encoding="utf-8"))
    rb = json.loads(cut.with_suffix(".report.json").read_text(encoding="utf-8"))
    assert ra["invented_count"] == rb["invented_count"] and ra["n_preds"] == rb["n_preds"]
    assert sorted(p["sol_path"] for p in ra["per_source"]) == sorted(p["sol_path"] for p in rb["per_source"])
