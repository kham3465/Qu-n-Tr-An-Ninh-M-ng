#!/usr/bin/env python3
"""Retrain the original SlaTriage council (LoRA R/A/C + LoRA Judge) on labels v2. See docs/RETRAIN_COUNCIL.md.

  prepare    write the SFT files to data/retrain/sft/ (CPU; rebuilds SolidiFI and overlap data if data/raw exists)
  check      verify that no hold-out data reaches training (CPU)
  preflight  check + SFT audit + packages, GPU, VRAM, disk
  smoke      run the whole pipeline with the mock backend in a temp folder (CPU)
  cv         out-of-fold expert decisions on train, to compare settings (GPU, resumable)
  train      train adapters R, A, C, J (and M) on the whole train split (GPU, resumable)
  holdout    run the paper's configs on the 108 hold-out alerts (GPU, resumable)
  full       same on all 300 labelled alerts, train included; kept apart from the main F1
  all        one shot: preflight, train, zip adapters, holdout if --configs is given, report, zip run
  report     redraw the 18 paper figures in <out>/report (CPU; also runs after the other steps)
  score      print P/R/F1 of prediction files; --exclude-sources for sensitivity checks (CPU)
  reparse    rebuild predictions from cached raw answers (CPU)
  status     show what this run has finished
  restore    copy an earlier run (folder or zip) into --out and merge compatible adapters
  pack       zip the run (or only adapters with --adapters-only)
  ingest     Slither on --sol (file or folder) -> alerts with context (CPU, needs Slither)
  infer      run the council on new alerts (--alerts) or contracts (--sol)
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["ACCELERATE_MIXED_PRECISION"] = "no"
if os.name == "posix":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if os.environ.get("HUGGING_FACE_HUB_TOKEN"):
    os.environ.setdefault("HF_TOKEN", os.environ["HUGGING_FACE_HUB_TOKEN"])
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

from slatriage.io_utils import read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from slatriage.retrain import data as D  # noqa: E402

LABELS = ROOT / "data" / "labels"
CMDS = ["prepare", "check", "preflight", "smoke", "cv", "train", "holdout", "full", "all", "report", "score",
        "reparse", "status", "restore", "pack", "ingest", "infer"]


def epochs(v):
    f = float(v)
    return int(f) if f.is_integer() else f


FLAGS = (("preset", str), ("solidifi", str), ("loss", str), ("boost", float), ("balance", float),
         ("epochs", epochs), ("accum", int), ("warmup", float), ("base", str), ("r", int), ("alpha", int),
         ("dropout", float), ("targets", str), ("lr", float), ("max_len", int), ("seed", int), ("shots", int),
         ("shot_seed", int), ("backend", str), ("trainer", str), ("optim", str), ("mf_cap", int), ("g_model", str))
ALIASES = {"base": ["--model"], "max_len": ["--max-seq"]}
ENV = {"base": "SLATRIAGE_BASE", "mf_cap": "SLATRIAGE_MF_CAP", "preset": "SLATRIAGE_PRESET"}


def prepare(a, over):
    from slatriage.retrain import audit as AU
    from slatriage.retrain import overlap as OV
    from slatriage.retrain.context import Source
    from slatriage.retrain.council_run import ROLES, CouncilRun
    raw, src = ROOT / "data" / "raw", LABELS / "labels_solidifi.jsonl"
    sol = raw / "SolidiFI-benchmark" / "buggy_contracts"
    cur = raw / "smartbugs-curated"
    if src.exists() and sol.exists() and cur.exists():
        from slatriage.retrain import solidifi_aux
        rows, stats = solidifi_aux.build(read_jsonl(src), sol, cur, D.load_holdout(LABELS / "holdout_sources.json"))
        write_jsonl(a.data / "solidifi_v2.jsonl", rows)
        write_json(a.data / "solidifi_v2_stats.json", stats)
        print(stats)
        write_json(a.data / "overlap.json", OV.build(read_jsonl(LABELS / "labels_v2.jsonl"),
                                                     D.load_holdout(LABELS / "holdout_sources.json"), cur,
                                                     read_jsonl(src), sol, rows))
        from slatriage.curated import load_curated_index
        index = load_curated_index(cur / "vulnerabilities.json")
        write_json(a.data / "curated_sources.json", sorted(e["path"] for e in index if e.get("path")))
    if cur.exists():  # only read with --with-unknown, never trained on or scored
        unk = [x for x in read_jsonl(LABELS / "labels_v2.jsonl") if x["label"] not in ("keep", "drop")]
        rows = [{**D._row(x, Source(D._read(cur / x["source"]))), "split": "unknown"} for x in unk]
        write_jsonl(a.data / "unknown.jsonl", rows)
    if a.seal:
        print("Put these values into SEAL in src/slatriage/retrain/audit.py:")
        for k, v in AU.seal_of(ROOT, a.data).items():
            print(f'    "{k}": "{v}",')
        return
    with tempfile.TemporaryDirectory() as tmp:
        run = CouncilRun(Path(tmp), ROOT, over, a.data, a.models_yaml)
        summary = {"preset": run.preset, "solidifi": run.cfg["solidifi"]}
        dest = a.sft_dir or a.data / "sft"
        for role in ROLES:
            s = run.samples(role, run.train)
            write_jsonl(dest / f"sft_{role}.jsonl", s)
            summary[role] = {"n": len(s), "aux": sum(x.get("split") == "aux" for x in s),
                             **collections.Counter(x["label"] for x in s if "label" in x)}
            if role == "J" and run.preset == "clean":
                summary[role]["mixed"] = sum(x.get("split") == "mixed" for x in s)
        write_json(dest / "summary.json", summary)
        print(summary)


def score(a):
    from slatriage.metrics import relative_gain, score_aligned
    gold, held = read_jsonl(LABELS / "labels_v2.jsonl"), D.load_holdout(LABELS / "holdout_sources.json")
    files = a.pred or sorted((a.out / "holdout").glob("pred_*.jsonl")) + sorted((a.out / "full").glob("pred_*.jsonl"))
    if not files:
        raise SystemExit("no prediction files; pass --pred FILE ... or --out RUN")
    keep = lambda rows: [r for r in rows if not any(x in str(r.get("source") or "") for x in a.exclude_sources)]

    def line(name, tag, s):
        if "f1" not in s:
            return f"{name:8s} {tag:9s} no alerts"
        return (f"{name:8s} {tag:9s} n={s['n_scored']} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
                f"CI={s['f1_ci']} missing={s['n_missing']} parse_fail={s['parse_fail']}")

    summary, ho = {}, [g for g in gold if g["source"] in held]
    for f in files:
        if not Path(f).exists():
            raise SystemExit(f"missing {f}")
        name, preds = Path(f).stem.removeprefix("pred_"), read_jsonl(f)
        rep = Path(f).with_suffix(".report.json")
        meta = read_json(rep) if rep.exists() else {}
        info = {k: meta.get(k) for k in ("invented_count", "n_truncated_prompts", "n_shot_reduced_prompts")}
        print(f"== {name} {info}")
        mine = [p for p in preds if p.get("source") in held]
        summary[name] = {**score_aligned(ho, mine), **info}
        print(line(name, "holdout", summary[name]))
        wide = len(mine) < len(preds)
        if wide:
            summary[name]["full"] = score_aligned(gold, preds)
            print(line(name, "full", summary[name]["full"]))
        if a.exclude_sources:
            summary[name]["holdout_excl"] = score_aligned(keep(ho), keep(mine))
            print(line(name, "ho-excl", summary[name]["holdout_excl"]))
            if wide:
                print(line(name, "full-excl", score_aligned(keep(gold), keep(preds))))
    if "E" in summary and "B" in summary:
        summary["relative_gain_E_vs_B"] = {k: relative_gain(summary["E"][k], summary["B"][k])
                                           for k in ("precision", "f1")}
        print("gain E vs B:", summary["relative_gain_E_vs_B"])
    if a.dest:
        write_json(a.dest, summary)


def smoke(a, over):
    import contextlib
    import io
    from slatriage.retrain import bundle
    from slatriage.retrain.council_run import CONFIGS, CouncilRun
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as log:
        try:
            run = CouncilRun(Path(tmp) / "run", ROOT, {**over, "backend": "mock"}, a.data, a.models_yaml)
            run.fit(("R", "A", "C", "J", "M"))
            res = run.holdout("all")["results"]
            bundle.restore(Path(tmp) / "copy", [str(bundle.pack(run.out))])
            again = CouncilRun(Path(tmp) / "copy", ROOT, {}, a.data, a.models_yaml)
            changed = again.reparse("B,E")
            figs = list((run.out / "report" / "figures").glob("fig*.png"))
        except BaseException:
            sys.stderr.write(log.getvalue()[-3000:])
            raise
    bad = [n for n in CONFIGS if n not in res or res[n]["paper"]["n_missing"]]
    if bad or any(changed.values()) or len(figs) < 18:
        raise SystemExit(f"SMOKE FAIL configs={bad} reparse={changed} figures={len(figs)}")
    print(f"SMOKE OK: {len(CONFIGS)} configs, {len(figs)} figures, restore and reparse work")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=CMDS)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "retrain")
    ap.add_argument("--out", "--out-dir", dest="out", type=Path,
                    default=Path(os.environ.get("SLATRIAGE_OUT") or ROOT / "runs" / "council"))
    ap.add_argument("--roles", "--role", dest="roles", default=os.environ.get("SLATRIAGE_ROLES"),
                    help="cv: default R,A,C (M optional). train: default R,A,C,J")
    ap.add_argument("--all", action="store_true", help="train: R,A,C,J")
    ap.add_argument("--only-folds", help="cv: e.g. 0,1")
    ap.add_argument("--configs", "--config", dest="configs", default=os.environ.get("SLATRIAGE_CONFIGS"),
                    help="default A,E,B,C,D,E_noR,F,FB; also H,Hd,G or a group: default, ext, all")
    for k, t in FLAGS:
        ap.add_argument("--" + k.replace("_", "-"), *ALIASES.get(k, []), dest=k, type=t,
                        default=os.environ.get(ENV.get(k, "")) or None)
    ap.add_argument("--no-quant", dest="quantize", action="store_false", default=None)
    ap.add_argument("--hold-back", action="store_true", default=None, help="keep 10%% of samples for eval loss")
    ap.add_argument("--with-unknown", action="store_true", default=None,
                    help="feed unlabelled alerts to the council too, as the old run did")
    ap.add_argument("--models-yaml", type=Path, help="default configs/models.yaml")
    ap.add_argument("--sft", type=Path, help="custom SFT for one role: a subset of the samples from `prepare`")
    ap.add_argument("--sft-dir", type=Path, help="folder of custom sft_<role>.jsonl (prepare: where to write)")
    ap.add_argument("--save-steps", type=int, default=os.environ.get("SLATRIAGE_SAVE_STEPS") or None,
                    help="checkpoint every N steps (default about 6 per run)")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", action="store_false", dest="resume", help="ignore unfinished checkpoints")
    ap.add_argument("--force", action="store_true", help="redo finished work; old results move to <out>/_archive")
    ap.add_argument("--fail-fast", action="store_true", help="stop at the first failing config")
    ap.add_argument("--require-cuda", action="store_true", help="preflight: fail without GPU")
    ap.add_argument("--restore", "--from", dest="restore", nargs="+", default=None,
                    help="auto, or folders/zips of earlier runs")
    ap.add_argument("--adapters-only", action="store_true", help="pack: only adapters")
    ap.add_argument("--dest", type=Path, help="pack: zip path. score: write JSON here")
    ap.add_argument("--pred", type=Path, nargs="+", help="score: prediction files")
    ap.add_argument("--exclude-sources", nargs="*", default=[], help="score: leave out files containing this text")
    ap.add_argument("--scope", choices=["holdout", "full"], default="holdout", help="reparse")
    ap.add_argument("--sol", type=Path, help="ingest/infer: .sol file or folder")
    ap.add_argument("--alerts", type=Path, help="infer: alerts jsonl")
    ap.add_argument("--src-root", type=Path, help="infer: folder the `source` fields are relative to")
    ap.add_argument("--name", help="infer: name of this batch")
    ap.add_argument("--limit", type=int, help="ingest: max files")
    ap.add_argument("--drop-near-copies", action="store_true", default=None,
                    help="leave out training alerts whose function nearly copies a hold-out alert")
    ap.add_argument("--seal", action="store_true", help="prepare: print the fingerprints of the rebuilt data")
    a = ap.parse_args()
    keys = [*(k for k, _ in FLAGS), "quantize", "hold_back", "with_unknown", "drop_near_copies"]
    over = {k: getattr(a, k) for k in keys if getattr(a, k) is not None}

    if read_json(a.data / "meta.json")["labels"] != D.labels_digest(read_jsonl(LABELS / "labels_v2.jsonl")):
        raise SystemExit("data/retrain does not match labels_v2.jsonl; rerun `python scripts/retrain.py build`")
    if a.cmd == "prepare":
        return prepare(a, over)
    if a.cmd == "score":
        return score(a)
    if a.cmd == "smoke":
        return smoke(a, over)
    from slatriage.retrain import bundle, ingest
    if a.cmd == "ingest":
        if not a.sol:
            raise SystemExit("ingest needs --sol")
        return ingest.scan(a.sol, a.out, ROOT / "configs" / "detectors_map.yaml", a.limit)

    roles = ["R", "A", "C", "J"] if a.all else [r.strip() for r in a.roles.split(",") if r.strip()] if a.roles else None
    kw = {"roles": roles} if roles else {}
    sources = a.restore or ([os.environ["SLATRIAGE_ADAPTERS"]] if os.environ.get("SLATRIAGE_ADAPTERS") else None)
    if a.cmd == "restore":
        sources = sources or ["auto"]
    found = bundle.restore(a.out, sources, over) if sources else []
    if a.cmd in ("pack", "status", "reparse", "report", "infer") and not (a.out / "config.json").exists():
        raise SystemExit(f"no run in {a.out}")
    custom = {}
    if a.sft:
        if not roles or len(roles) != 1:
            raise SystemExit("--sft needs exactly one --role")
        custom[roles[0]] = a.sft
    if a.sft_dir:
        custom.update({f.stem[4:]: f for f in sorted(a.sft_dir.glob("sft_*.jsonl"))})
        if not custom:
            raise SystemExit(f"no sft_<role>.jsonl in {a.sft_dir}")

    from slatriage.retrain.council_run import CouncilRun, parse_configs
    run = CouncilRun(a.out, ROOT, over, a.data, a.models_yaml, custom)
    run.save_steps, run.resume, run.force, run.fail_fast = a.save_steps, a.resume, a.force, a.fail_fast
    if found:
        bundle.merge(run, found)
    cfg = {"configs": a.configs} if a.configs else {}

    if a.cmd == "check":
        run.check()
    elif a.cmd == "preflight":
        run.preflight(need_gpu=a.require_cuda, **kw)
    elif a.cmd == "report":
        from slatriage.retrain.figures import draw
        draw(run, parse_configs(a.configs) if a.configs else None)
    elif a.cmd == "cv":
        run.cv([int(f) for f in a.only_folds.split(",")] if a.only_folds else None, **kw)
    elif a.cmd == "train":
        run.fit(**kw)
    elif a.cmd == "holdout":
        run.holdout(**cfg)
    elif a.cmd == "full":
        run.full(**cfg)
    elif a.cmd == "reparse":
        run.reparse(a.configs, a.scope)
    elif a.cmd == "status":
        print(f"run={a.out} preset={run.preset} trainer={run.cfg.get('trainer', 'torch')}")
        print("adapters done:", ",".join(r for r in bundle.ROLES if (a.out / "adapters" / r / "done.json").exists()) or "-")
        print("cv parts done:", len(list((a.out / "cv").glob("*_f*.json"))))
        run.status()
    elif a.cmd == "restore":
        run.check()
    elif a.cmd == "pack":
        bundle.pack(a.out, a.dest, roles, a.adapters_only)
    elif a.cmd == "infer":
        if not (a.alerts or a.sol):
            raise SystemExit("infer needs --alerts or --sol")
        name = a.name or (a.alerts.parent.name if a.alerts and a.alerts.name == "alerts.jsonl"
                          else (a.alerts or a.sol).stem)
        if a.alerts:
            rows = ingest.load_rows(a.alerts, run.map_path, a.sol, a.src_root, run.preset == "clean")
        else:
            rows = ingest.scan(a.sol, a.out / "ingest" / name, run.map_path, a.limit)
        run.infer(rows, a.configs or "E", name)
    elif a.cmd == "all":
        run.preflight(need_gpu=True, **kw)
        run.fit(**kw)
        bundle.pack(a.out, roles=roles or ["R", "A", "C", "J"], adapters_only=True)
        try:
            if a.configs:
                run.force = False
                run.holdout(a.configs)
        finally:
            bundle.pack(a.out)
    if run.failed:
        raise SystemExit("FAILED: " + "; ".join(f"{k} ({v})" for k, v in run.failed.items())
                         + ". Finished configs are saved; rerun the same command to continue.")


if __name__ == "__main__":
    main()
