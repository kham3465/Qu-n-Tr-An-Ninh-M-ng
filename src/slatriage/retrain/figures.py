"""The paper's 18 figures and report, rebuilt from one council run on labels v2."""

from __future__ import annotations

import collections

from .. import charts
from ..coverage import build_matrix, load_closed, matrix_summary
from ..io_utils import read_json, read_jsonl, write_json, write_jsonl
from ..metrics import relative_gain, score_aligned
from ..report import _fam_table, write_markdown

ROLES = ("R", "A", "C", "J", "M")
WAIT = {
    "fig02_labels_solidifi": "SolidiFI is off in this run", "fig05_coverage": "curated_sources.json",
    "fig06_prf_configs": "holdout", "fig07_f1_by_family": "holdout", "fig08_invent": "holdout C/D/E",
    "fig09_gain": "holdout B + E", "fig10_ablation": "holdout E + E_noR", "fig11_train_loss": "train",
    "fig12_tp_fp_fn": "holdout", "fig14_confusion": "holdout", "fig15_absent_share": "curated_sources.json",
    "fig17_eval_loss": "cv (or preset strict)", "fig18_holdout_f1": "holdout",
}


def _mean(curves):
    curves = [c for c in curves if c]
    n = min(map(len, curves), default=0)
    return [round(sum(c[i] for c in curves) / len(curves), 5) for i in range(n)]


def _smooth(ys, k=5):
    return [sum(ys[max(0, i - k + 1):i + 1]) / len(ys[max(0, i - k + 1):i + 1]) for i in range(len(ys))]


def coverage(run, rows=None):
    src_file = run.data_dir / "curated_sources.json"
    if not src_file.exists():
        return []
    return build_matrix(run.labels if rows is None else rows, load_closed(run.root / "configs" / "closed_list.yaml"),
                        all_sources=read_json(src_file))


def _flat(table):
    return {f"{f}/{k}": n for f, v in table.items() for k, n in v.items() if n}


def payload(run, only=None) -> dict:
    labels, d = run.labels, run.out / "holdout"
    sft = {r: run.samples(r, run.train) for r in ROLES[:4]}
    aux = [s for r in "RAC" for s in sft[r] if s.get("split") == "aux"]
    cov = matrix_summary(coverage(run))
    evals, invent, full = {}, {}, {}
    for meta in sorted(d.glob("meta_*.json")):
        name = meta.stem[5:]
        if only and name not in only:
            continue
        evals[name] = score_aligned(run.test, read_jsonl(d / f"pred_{name}.jsonl"))
        m = run.verify_result(d, name)
        if "invented_count" in m:
            invent[name] = m["invented_count"]
    for meta in sorted((run.out / "full").glob("meta_*.json")):
        name = meta.stem[5:]
        if not only or name in only:
            run.verify_result(meta.parent, name)
            full[name] = score_aligned(run.everything, read_jsonl(meta.parent / f"pred_{name}.jsonl"))
    gain = None
    if "E" in evals and "B" in evals:
        gain = {k: relative_gain(evals["E"][k], evals["B"][k]) for k in ("precision", "f1")}
    loss, ev = {}, {}
    for r in ROLES:
        done = run.out / "adapters" / r / "done.json"
        if done.exists():
            info = read_json(done)
            loss[r] = _smooth(info.get("step_loss") or info.get("loss") or [])
            if info.get("eval_loss"):
                ev[r] = info["eval_loss"]
        if r not in ev:
            curve = _mean([read_json(f).get("eval_loss") for f in (run.out / "cv").glob(f"{r}_f*.json")])
            if curve:
                ev[r] = curve
    sources = {x["source"] for x in labels}
    return {
        "labels": "v2", "config": run.cfg, "n_labels": len(labels), "unique_source": len(sources),
        "labels_curated_fam": _fam_table(labels),
        "labels_solidifi_fam": _fam_table(aux) if aux else {},
        "keep_by_detector": dict(collections.Counter(x["detector"] for x in labels if x["label"] == "keep").most_common()),
        "sft": {r: len(v) for r, v in sft.items()},
        "sft_curated": {r: sum(s.get("split") not in ("aux", "mixed") for s in v) for r, v in sft.items()},
        "sft_aux_label": "SolidiFI aux / mixed J groups" if run.preset == "clean" else "SolidiFI aux",
        "unique_alert_id": len({x["alert_id"] for x in labels}),
        "by_family_label": _flat(_fam_table(labels)),
        "solidifi": {"n_labels": len(aux), "by_family_label": _flat(_fam_table(aux))}, "coverage": cov,
        "eval": evals, "eval_holdout": evals, "eval_full": full, "eval_scope": "holdout",
        "pred_files": [f"pred_{n}.jsonl" for n in evals],
        "invented_count_by_config": invent, "relative_gain_E_vs_B": gain,
        "train_loss": loss, "eval_loss": ev,
        "holdout": {"seed": 0, "frac": 0.3, "n_test_src": len(run.held), "n_train_src": len(sources - run.held),
                    "n_test_alerts": len(run.test)},
        "figure_waiting": WAIT,
    }


def _cv_chart(run, path):
    res = read_json(run.out / "cv" / "report.json")["results"]
    plt = charts._plt()
    cols = ["all", "R", "A", "C", "hard_detectors"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.8 / len(res)
    for i, (name, r) in enumerate(res.items()):
        ax.bar([j + i * w for j in range(len(cols))], [r.get(c, {}).get("f1", 0) for c in cols], w, label=name)
    ax.set_xticks([j + 0.4 - w / 2 for j in range(len(cols))], cols)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title("Cross-validation on train (experts before Judge)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    return charts._save(fig, path)


def draw(run, only=None) -> dict:
    out = run.out / "report"
    figs = out / "figures"
    p = payload(run, only)
    write_jsonl(out / "coverage_matrix.jsonl", coverage(run))
    for n in p["eval_full"]:
        write_jsonl(out / "coverage" / f"coverage_{n}.jsonl", coverage(run, read_jsonl(run.out / "full" / f"pred_{n}.jsonl")))
    written, pending = charts.render_all(figs, p)
    p.update(figures=written, figures_missing=pending)
    write_json(out / "paper_stats.json", p)
    write_json(figs / "manifest.json", {"written": written, "pending": pending, "need": WAIT})
    md = out / "BAO-CAO-CHI-SO.md"
    write_markdown(p, written, md)
    text = md.read_text(encoding="utf-8").replace("# Chi so SlaTriage", "# Chi so SlaTriage (nhan v2)", 1)
    text = text.replace("Toan tap labels_v1", "Toan tap labels_v2")
    text = "\n".join(f"- `{ln[3:].split('`')[0]}`: {WAIT.get(ln[3:].split('`')[0], '')}"
                     if ln.startswith("- `fig") else ln for ln in text.split("\n"))
    if (run.out / "cv" / "report.json").exists():
        _cv_chart(run, figs / "fig19_cv_train.png")
        text += "\n![fig19_cv_train](figures/fig19_cv_train.png)\n"
    if run.cfg["backend"] == "mock":
        text = "MOCK BACKEND - NOT A RESULT\n\n" + text
    md.write_text(text, encoding="utf-8")
    print(f"charts: {len(written) - len(pending)}/{len(written)} ready in {figs}", flush=True)
    return p
