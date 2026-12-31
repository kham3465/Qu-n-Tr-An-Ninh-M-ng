"""Retrain the original SlaTriage council (LoRA R/A/C + LoRA Judge) on labels v2.

Inference goes through slatriage.council.run_config, the same code as the paper.
"""

from __future__ import annotations

import gc
import json
import os
import random
import re
import shutil
import time
import traceback
from pathlib import Path

import numpy as np

from ..agents import ExpertAgent
from ..council import run_config
from ..fewshot import FEWSHOT_INPUT_CAP
from ..io_utils import read_json, read_jsonl, write_json, write_jsonl
from ..llm import HFModelPool, HuggingFaceLLM, LLMBackend, MockLLM
from ..metrics import relative_gain, score_aligned
from . import audit as AU
from . import baselines as B
from . import council_prompts as CP
from . import overlap as OV
from . import sft as S
from .data import FAMILIES, LEAK_MARKERS, LeakageError, assert_trainable, digest, hard_detectors, load

ROOT = Path(__file__).resolve().parents[3]
G_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"
COMMON = {"base": "Qwen/Qwen2.5-Coder-7B-Instruct", "r": 16, "dropout": 0.05, "targets": "qv", "lr": 2e-4,
          "max_len": 2048, "seed": 0, "shots": 4, "backend": "hf", "quantize": True}
PRESETS = {
    "clean": {"preset": "clean", "solidifi": "v2", "loss": "answer", "boost": 5.0, "balance": 0.5,
              "epochs": 3, "accum": 4, "warmup": 0.1, "hold_back": False, "max_len": 2560, "trainer": "torch"},
    "strict": {"preset": "strict", "solidifi": "v1", "loss": "full", "boost": 1.0, "balance": 0.0,
               "epochs": 2, "accum": 8, "warmup": 0.03, "hold_back": True, "trainer": "trl"},
}
ROLES = ("R", "A", "C", "J", "M")
# config -> (id for run_config, expert adapters, judge adapter)
CONFIGS = {
    "A": ("A", None, None), "B": ("B", None, None), "C": ("C", None, None),
    "D": ("D", "RAC", None), "E": ("E", "RAC", "J"), "E_noR": ("E", "-AC", "J"),
    "F": ("F", None, None), "FB": ("FB", None, None),
    "H": ("H", "MMM", "J"), "Hd": ("Hd", "MMM", None), "G": ("G", None, None),
}
# E and B first, so a session that dies early still leaves the main comparison.
DEFAULT_CONFIGS = "A,E,B,C,D,E_noR,F,FB"
GROUPS = {"default": DEFAULT_CONFIGS, "remaining": DEFAULT_CONFIGS, "rest": DEFAULT_CONFIGS,
          "con-lai": DEFAULT_CONFIGS, "ext": "F,FB,H,Hd", "all": DEFAULT_CONFIGS + ",H,Hd,G"}
SINGLE = ("B", "FB", "G")


def read_models(path: Path) -> dict:
    if not Path(path).exists():
        return {}
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def from_models(models: dict, over: dict) -> dict:
    """Defaults taken from configs/models.yaml, as train_lora.py did."""
    lora, out = models.get("lora") or {}, {}
    if (models.get("council_base") or {}).get("id"):
        out["base"] = models["council_base"]["id"]
    if "r" in lora:
        out["r"] = int(lora["r"])
    if "lora_dropout" in lora:
        out["dropout"] = float(lora["lora_dropout"])
    t = list(lora.get("target_modules") or [])
    if t:
        out["targets"] = next((k for k, v in S.TARGET_SETS.items() if sorted(v) == sorted(t)), ",".join(t))
    if "lora_alpha" in lora and "r" not in over and int(lora["lora_alpha"]) != 2 * out.get("r", 16):
        out["alpha"] = int(lora["lora_alpha"])
    if "seed" in (models.get("hardware_notes") or {}):
        out["seed"] = int(models["hardware_notes"]["seed"])
    g = (models.get("baseline_g") or {}).get("id")
    if g and g != G_MODEL:
        out["g_model"] = g
    return out


def make_cfg(over: dict | None, models: dict | None = None) -> dict:
    over = dict(over or {})
    preset = over.get("preset", "clean")
    if preset not in PRESETS:
        raise SystemExit(f"unknown preset {preset}")
    cfg = {**COMMON, **from_models(models or {}, over), **PRESETS[preset], **over}
    allowed = {"clean": ("v2", "none"), "strict": ("v1", "none")}[preset]
    if cfg["solidifi"] not in allowed:
        raise SystemExit(f"--solidifi for preset {preset} must be one of {allowed}")
    if cfg["loss"] not in ("answer", "full") or not (cfg["targets"] in S.TARGET_SETS or cfg["targets"].endswith("_proj")):
        raise SystemExit("--loss answer|full, --targets qv|all")
    if cfg["backend"] not in ("hf", "mock"):
        raise SystemExit("--backend hf|mock")
    if cfg["epochs"] <= 0 or cfg["accum"] < 1 or cfg.get("mf_cap", 1) < 1:
        raise SystemExit("--epochs, --accum and --mf-cap must be positive")
    if cfg["trainer"] not in ("torch", "trl") or cfg.get("optim", "adamw_torch") not in ("adamw_torch", "paged_adamw_8bit"):
        raise SystemExit("--trainer torch|trl, --optim adamw_torch|paged_adamw_8bit")
    if cfg["trainer"] == "trl":
        if cfg["loss"] != "full" or cfg["balance"] or not cfg["hold_back"] or "optim" in cfg:
            if "trainer" in over:
                raise SystemExit("--trainer trl needs --loss full, --balance 0, --hold-back and no --optim")
            cfg["trainer"] = "torch"  # settings TRL cannot express
    return cfg


def needs(name: str) -> list[str]:
    _, exp, jud = CONFIGS[name]
    return sorted({*(exp or ""), *([jud] if jud else [])} - {"-"})


def parse_configs(configs) -> list[str]:
    names = configs.split(",") if isinstance(configs, str) else list(configs)
    out = []
    for n in (c.strip() for c in names):
        for c in GROUPS.get(n.lower(), n).split(","):
            if c and c not in CONFIGS:
                raise SystemExit(f"unknown config {c}; choose from {','.join(CONFIGS)} or {','.join(GROUPS)}")
            if c and c not in out:
                out.append(c)
    return sorted(out, key=lambda c: c == "G")  # G loads another model, so it goes last


class DryLLM(MockLLM):
    """Mock backend that also understands the cleaned prompt. Its output means nothing."""

    def generate(self, system, user, *, temperature=0.0, max_new_tokens=512, shots=None):
        if "Expert decisions" in user:
            return super().generate(system, user)
        i = re.search(r'"alert_id": "([^"]+)"', user).group(1)
        det = re.search(r'"detector": "([^"]+)"', user).group(1)
        ln = re.search(r'"lines": \[(\d*)', user).group(1)
        ans = {"alert_id": i, "decision": "keep" if re.search("eth|unchecked-(send|low)|origin", det) else "drop",
               "line": int(ln) if ln else None, "reason": "mock"}
        return json.dumps([ans] if user.startswith("Alerts:") else ans)


class CacheMiss(RuntimeError):
    pass


class Cached(LLMBackend):
    """Greedy decoding is deterministic, so D, E and E_noR share expert answers and runs can resume."""

    def __init__(self, inner, store: "Store", tag: str, pool=None, cap=None):
        self.inner, self.store, self.tag, self.pool, self.cap = inner, store, tag, pool, cap

    def generate(self, system, user, *, temperature=0.0, max_new_tokens=512, shots=None):
        key = digest([self.tag, system, user, max_new_tokens, shots])
        if key not in self.store.mem or (key in self.store.stale):
            if self.inner is None:
                raise CacheMiss("an answer is missing from the cache")
            cut = red = 0
            if self.pool is not None:
                self.pool.input_cap = FEWSHOT_INPUT_CAP if shots else self.cap
                cut, red = -self.pool.n_truncated, -self.pool.n_shot_reduced
            text = self.inner.generate(system, user, temperature=0.0, max_new_tokens=max_new_tokens, shots=shots)
            if self.pool is not None:
                cut, red = cut + self.pool.n_truncated, red + self.pool.n_shot_reduced
            self.store.put(key, [text, cut, red, self.tag])
            self.store.stale.discard(key)
        text, cut, red = self.store.mem[key][:3]
        self.store.cut += cut
        self.store.reduced += red
        self.store.last = text
        return text


class Store:
    def __init__(self, path: Path):
        self.path, self.mem, self.cut, self.reduced, self.last, self.stale = Path(path), {}, 0, 0, "", set()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            good = []
            for ln in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    k, v = json.loads(ln)
                except ValueError:
                    continue  # half-written last line
                self.mem[k] = v
                good.append(ln)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text("".join(g + "\n" for g in good), encoding="utf-8")
            os.replace(tmp, self.path)

    def put(self, k, v):
        self.mem[k] = v
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps([k, v], ensure_ascii=False) + "\n")

    def forget(self, tag: str):
        """Drop answers of one adapter. Entries written before tags existed cannot be told apart and go too."""
        self.mem = {k: v for k, v in self.mem.items() if len(v) > 3 and v[3].split("@")[0] != tag}
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text("".join(json.dumps([k, v], ensure_ascii=False) + "\n" for k, v in self.mem.items()),
                       encoding="utf-8")
        os.replace(tmp, self.path)


def blind(rows):
    hide = ("label", "label_v1", "label_confidence", "twin_in_train", "near_copy_in_train")
    return [{k: v for k, v in r.items() if k not in hide} for r in rows]


class CouncilRun:
    def __init__(self, out: Path, root: Path, cfg: dict | None = None, data_dir: Path | None = None,
                 models_yaml: Path | None = None, custom: dict | None = None):
        self.out, self.root = Path(out), Path(root)
        self.data_dir = Path(data_dir or self.root / "data" / "retrain")
        self.models_yaml = Path(models_yaml or self.root / "configs" / "models.yaml")
        if models_yaml and not self.models_yaml.exists():
            raise SystemExit(f"missing {models_yaml}")
        self.models = read_models(self.models_yaml)
        labels = self.root / "data" / "labels"
        train, test, self.held = load(self.data_dir, labels / "holdout_sources.json")
        assert_trainable(train, self.held)
        self.plain = {r["alert_id"]: r for r in train + test}
        v2 = read_jsonl(labels / "labels_v2.jsonl")
        AU.check_dataset(train + test, v2, self.held, labels / "v2" / "lock.json")
        self.unknown = read_jsonl(self.data_dir / "unknown.jsonl")
        AU.check_unknown(self.unknown, v2)
        self.overlap = AU.load_overlap(self.data_dir, self.held)
        self.labels, self.guard = v2, AU.Guard(v2, self.held)
        self.train, self.test = CP.attach(train, v2), CP.attach(test, v2)
        self.hard = hard_detectors(self.train)
        for r in self.test:
            r["near_copy_in_train"] = r["alert_id"] in self.overlap["holdout"]
        self.map_path = self.root / "configs" / "detectors_map.yaml"
        # Runtime switches: they change how a run proceeds, never what it computes.
        self.save_steps, self.resume, self.force, self.fail_fast, self.failed = None, True, False, False, {}

        cfg = dict(cfg or {})
        custom = {r: read_jsonl(p) for r, p in (custom or {}).items()}
        if custom:
            cfg["custom_sft"] = {r: self._sig(v) for r, v in custom.items()}
        path = self.out / "config.json"
        saved = read_json(path) if path.exists() else None
        if saved:
            if "preset" not in saved["cfg"]:
                raise SystemExit(f"{self.out} belongs to scripts/retrain.py; use a new --out")
            diff = {k: v for k, v in cfg.items() if saved["cfg"].get(k) != v}
            if diff:
                raise SystemExit(f"{self.out} was started with another config ({diff}); use a new --out")
            self.cfg = saved["cfg"]
            make_cfg(self.cfg)  # a saved config passes the same validation
        else:
            self.cfg = make_cfg(cfg, self.models)
        self.preset = self.cfg["preset"]
        self.everything = self.train + self.test
        if self.cfg.get("drop_near_copies"):
            self.train = [r for r in self.train if r["alert_id"] not in self.overlap["train"]]
            self.guard.train = {r["alert_id"]: self.guard.train[r["alert_id"]] for r in self.train}
            self.guard.train_ids = set(self.guard.train)
            self.guard.train_src = {r["source"] for r in self.train}
        self._rows = {r["alert_id"]: r for r in self.train}
        self.guard.strict = self.preset == "strict"
        self.aux, self.legacy, self._memo = [], {}, {}
        allowed = [AU._code_of(r) for r in self.train]
        if self.cfg["solidifi"] == "v2":
            aux = read_jsonl(self.data_dir / "solidifi_v2.jsonl")
            if not aux:
                raise SystemExit("missing solidifi_v2.jsonl; run `prepare`")
            AU.check_aux(aux, self.test, self.overlap)
            self.aux = CP.attach(aux, [])
            self.guard.allow_aux({r["alert_id"]: r for r in self.aux}, overlap=self.overlap)
            allowed += [r["code"] for r in self.aux]
        elif self.cfg["solidifi"] == "v1":
            AU.check_seal({"solidifi_v1": digest(AU.legacy_files(self.root))})
            self.guard.allow_aux({}, overlap=self.overlap)
            self.legacy = {r: CP.legacy_solidifi(self.root / "data" / "sft", r, self.guard.banned,
                                                 self.guard.banned_rx) for r in "RACJ"}
            known = {s["alert_id"]: s for r in "RAC" for s in self.legacy[r]}
            # Judge prompts carry ids only, so alerts dropped for a neighbour in their snippet may stay there.
            for s in self.legacy["J"]:
                for i in s["alert_ids"]:
                    known.setdefault(i, {"source": s["source"], "label": None})
            self.guard.allow_aux(known, overlap=self.overlap)
            allowed += [s["messages"][1]["content"] for r in "RAC" for s in self.legacy[r]]
        AU.check_seal(AU.seal_of(self.root, self.data_dir, legacy=False))
        held_unknown = CP.attach([r for r in self.unknown if r["source"] in self.held], v2)
        self.guard.learn_content(self.test + held_unknown, allowed)
        data_id = digest([[r["alert_id"], r["label"], r["fold"], r["code"], r["description"], r["raw"]]
                          for r in self.train + self.test + self.aux]
                         + [self._sig(v) for v in self.legacy.values()])
        if saved and saved["data"] != data_id:
            raise SystemExit("dataset changed since this run started; use a new --out")
        self.custom = {}
        for r, sig in (self.cfg.get("custom_sft") or {}).items():
            rows = custom.get(r) or read_jsonl(self.out / "sft_custom" / f"sft_{r}.jsonl")
            if self._sig(rows) != sig:
                raise SystemExit(f"custom SFT for {r} is missing or changed in {self.out / 'sft_custom'}")
            self.custom[r] = self._verified(r, rows)
        if not saved:
            for r, rows in self.custom.items():
                write_jsonl(self.out / "sft_custom" / f"sft_{r}.jsonl", rows)
            write_json(path, {"cfg": self.cfg, "data": data_id})
        self._trainer = self._pool = None
        self._replay = False

    def lora(self) -> dict:
        return S.lora_kwargs(self.cfg)

    @property
    def g_model(self) -> str:
        return self.cfg.get("g_model", G_MODEL)

    def bank(self):
        self._own(self.train)
        bank = CP.shot_bank(self.train, self.preset, self.cfg["shots"], self.cfg.get("shot_seed", self.cfg["seed"]))
        self.check_bank(bank)
        return bank

    def check_bank(self, bank):
        """Every few-shot demo must be a training alert, and its text must be that alert's text."""
        with CP.style_of(self.preset):
            for f, rows in bank.by_family.items():
                shown = bank.expert(f) + bank.single(f)
                for i, d in enumerate(rows):
                    src = self._rows.get(d.get("origin", d.get("alert_id")))
                    if src is None:
                        raise LeakageError(f"few-shot demo {d.get('origin', d.get('alert_id'))} is not a training alert")
                    want = CP._demo(src, i + 1, self.preset)
                    if d != want:
                        raise LeakageError(f"few-shot demo {src['alert_id']} was altered")
                    msgs = [{"role": "user", "content": shown[i][0] + "\n" + shown[len(rows) + i][0]}]
                    self.guard.check([{"source": src["source"], "alert_id": src["alert_id"], "label": d["label"],
                                       "messages": msgs}], "few-shot")
                    if self.guard.copied(msgs[0]["content"]):
                        raise LeakageError(f"few-shot demo {src['alert_id']} contains hold-out code")

    # ---- training data ------------------------------------------------------------------------
    def _own(self, rows):
        """Rows handed to training must be the audited training rows themselves."""
        assert_trainable(rows, self.held)
        for r in rows:
            if self._rows.get(r["alert_id"]) != r:
                raise LeakageError(f"{r['alert_id']} is not one of the audited training rows")

    def _generate(self, role: str, rows: list[dict]) -> list[dict]:
        fams = FAMILIES if role in ("J", "M") else (role,)
        cap = self.cfg.get("mf_cap")
        if role == "M" and (cap or self.preset == "strict"):
            # Same order, cap and shuffle as dataset.build_multifamily_sft.
            rng, out = random.Random(self.cfg["seed"]), []
            for f in FAMILIES:
                part = self._generate(f, rows)
                if cap and len(part) > cap:
                    own = [s for s in part if s.get("split") != "aux"]
                    rest = [s for s in part if s.get("split") == "aux"]
                    rng.shuffle(rest)
                    part = (own + rest)[:cap]
                out += part
            rng.shuffle(out)
            return out
        mine = [r for r in rows if r["family"] in fams]
        aux = [r for r in self.aux if r["family"] in fams]
        if role == "J":
            out = CP.judge_samples(mine + aux, self.preset, self.cfg["seed"])
        else:
            out = CP.expert_samples(mine + aux, self.preset)
        if self.cfg["solidifi"] == "v1":
            for f in (("J",) if role == "J" else fams):
                out += self.legacy[f]
        return out

    def _verified(self, role: str, rows: list[dict]) -> list[dict]:
        """Custom SFT may select, reorder or repeat samples this run would generate, and nothing else."""
        if role not in ROLES or not rows:
            raise SystemExit(f"custom SFT for {role}: unknown role or empty file")
        self.guard.check(rows, f"custom {role}")
        known = {digest(s["messages"]): s for s in self._generate(role, self.train)}
        out = []
        for i, s in enumerate(rows):
            hit = known.get(digest(s["messages"]))
            if hit is None:
                raise LeakageError(f"custom {role} row {i} is not one of the verified samples of preset "
                                   f"{self.preset}; only subsets of `prepare` output are accepted")
            out.append(hit)
        return out

    def samples(self, role: str, rows: list[dict], forbidden=()) -> list[dict]:
        assert_trainable(rows, self.held, forbidden)
        self._own(rows)
        key = (role, tuple(r["alert_id"] for r in rows), tuple(r["alert_id"] for r in forbidden))
        if key in self._memo:
            return list(self._memo[key])
        if role in self.custom:
            if forbidden:
                raise SystemExit("cv is not available with custom SFT")
            out = list(self.custom[role])
        else:
            out = self._generate(role, rows)
        banned = self.held | {r["source"] for r in forbidden}
        banned_ids = {r["alert_id"] for r in forbidden}
        for s in out:
            if banned & {s["source"], *s.get("sources", [])} or banned_ids & {s.get("alert_id"), *s.get("alert_ids", [])}:
                raise LeakageError(f"refusing to train {role} on {s['source']}")
            if self.preset == "clean" and LEAK_MARKERS.search(s["messages"][1]["content"]):
                raise LeakageError(f"identifying text in a training prompt of {role}")
        self.guard.check(out, role)
        self._memo[key] = out
        return list(out)

    @staticmethod
    def _sig(data):
        return digest([s["messages"] for s in data])

    def _archive(self, *paths: Path):
        """Move results aside before redoing them, so nothing is lost silently."""
        paths = [p for p in paths if p.exists()]
        if not paths:
            return
        dest = self.out / "_archive" / time.strftime("%Y%m%d-%H%M%S")
        for p in paths:
            t = dest / p.relative_to(self.out)
            t.parent.mkdir(parents=True, exist_ok=True)
            if t.exists():
                shutil.rmtree(t) if t.is_dir() else t.unlink()
            shutil.move(str(p), str(t))
        print(f"moved previous results to {dest}", flush=True)

    def _fit(self, role, rows, path: Path, forbidden=()):
        done = path / "done.json"
        data = self.samples(role, rows, forbidden)
        if done.exists() and not self.force:
            info = read_json(done)
            if info.get("sft") != self._sig(data):
                raise LeakageError(f"{path} was trained on other data; use a new --out")
            print(f"[train] {role} already done, skipping", flush=True)
            return info
        if self.force:
            self._archive(path)
        elif not self.resume and S.has_checkpoint(path):
            print(f"[train] --no-resume: {role} starts over", flush=True)
            S.drop_checkpoints(path)
        # Validation loss on the held-out CV fold is only logged; it never changes training.
        self._own(forbidden)
        val = CP.expert_samples([r for r in forbidden if role == "M" or r["family"] == role], self.preset)
        self.guard.check(val, f"{role} validation")
        print(f"[train] {role} -> {path} samples={len(data)}", flush=True)
        self._close_pool()
        if self._trainer is None:
            self._need_gpu()
            kind = S.MockTrainer if self.cfg["backend"] == "mock" else \
                S.TRLTrainer if self.cfg.get("trainer") == "trl" else S.SFTTrainer
            self._trainer = kind(self.cfg)
            self._trainer.save_steps = self.save_steps
        for name in (*AU.WEIGHTS, "train_meta.json"):  # leftovers of an interrupted run have no provenance
            (path / name).unlink(missing_ok=True)
        write_jsonl(path / f"sft_{role}.jsonl", data)
        info = self._trainer.fit(data, path, self.cfg["seed"], val or None)
        info.update(role=role, n=len(data), sft=self._sig(data), n_aux=sum(s.get("split") == "aux" for s in data),
                    weights=AU.weights_id(path), holdout_id=AU.HOLDOUT_ID,
                    train_sources=sorted({x for s in data for x in (s["source"], *s.get("sources", []))}))
        if not (path / "train_meta.json").exists():  # layout read by report.load_train_curves
            write_json(path / "train_meta.json", {
                "base": self.cfg["base"], "sft": f"sft_{role}.jsonl", "n": len(data), "n_train": info.get("n_used"),
                "n_val": info.get("n_val", 0), "max_seq": self.cfg["max_len"], "epochs": self.cfg["epochs"],
                "resumed_from": info.get("resumed_from"), "loss": info.get("step_loss"),
                "eval_loss": info.get("eval_loss")})
        write_json(done, info)
        S.drop_checkpoints(path)
        return info

    def _need_gpu(self):
        if self.cfg["backend"] == "hf" and self.cfg["quantize"]:
            from ..train_qlora import require_cuda
            require_cuda()

    def _close_trainer(self):
        if self._trainer is not None:
            self._trainer.close()
            self._trainer = None

    def _close_pool(self):
        if self._pool is not None:
            from ..llm import release_hf_pools
            self._pool._model = self._pool._peft = None
            self._pool = None
            release_hf_pools()

    # ---- inference ----------------------------------------------------------------------------
    def _backend(self, store: Store, adapter: Path | None, tag: str, model: str | None = None):
        if self._replay:
            return Cached(None, store, tag)
        if self.cfg["backend"] == "mock":
            return Cached(DryLLM(), store, tag)
        self._close_trainer()
        model = model or self.cfg["base"]
        if self._pool is not None and self._pool.model_id != model:
            self._close_pool()
        if self._pool is None:
            self._need_gpu()
            q = self.cfg["quantize"]
            self._pool = HFModelPool(model, load_in_4bit=q, device_map=None if q else {"": "cpu"})
        name = re.sub(r"\W", "_", tag)
        inner = HuggingFaceLLM(model, adapter_path=str(adapter) if adapter else None,
                               adapter_name=name, pool=self._pool)
        return Cached(inner, store, tag, self._pool, self.cfg["max_len"] if self.preset == "clean" else None)

    def _check_adapter(self, path: Path) -> str:
        """Return the identity of a verified adapter. Cached answers and results are tied to it."""
        if not (path / "done.json").exists():
            raise SystemExit(f"missing adapter {path}; run `train --roles {path.name}` first")
        info = read_json(path / "done.json")
        if set(info.get("train_sources") or []) & self.held:
            raise LeakageError(f"{path} was trained on hold-out files")
        if path.name not in ROLES or info.get("sft") != self._sig(self.samples(path.name, self.train)):
            raise LeakageError(f"{path} was not trained on this run's training data")
        if info.get("role") != path.name or info.get("holdout_id") != AU.HOLDOUT_ID:
            raise LeakageError(f"{path} has no valid provenance")
        kept = read_jsonl(path / f"sft_{path.name}.jsonl")
        self.guard.check(kept, path.name)
        if self._sig(kept) != info["sft"]:
            raise LeakageError(f"{path}: the stored training samples differ from the ones it claims")
        if self.cfg["backend"] == "hf" and not any((path / n).exists() for n in
                                                   ("adapter_model.safetensors", "adapter_model.bin")):
            raise SystemExit(f"{path} has no adapter weights")
        w = AU.weights_id(path)
        if not w or w != info.get("weights"):
            raise LeakageError(f"{path}: adapter weights were replaced after training")
        return f"{path.name}@{digest([info['sft'], w])}"

    def _origin(self, name) -> dict:
        return {r: self._check_adapter(self.out / "adapters" / r) for r in needs(name)}

    def verify_result(self, d: Path, name: str) -> dict:
        """A finished result counts only if it came from the verified adapters now in place."""
        meta = read_json(d / f"meta_{name}.json")
        if meta.get("adapters") != self._origin(name):
            raise LeakageError(f"{d.name}/{name} was not produced by the adapters of this run")
        if meta.get("preds") != digest(read_jsonl(d / f"pred_{name}.jsonl")):
            raise LeakageError(f"{d.name}/pred_{name}.jsonl was changed after scoring")
        return meta

    def check(self):
        """Leak audit of everything that can reach training or few-shot prompts (CPU)."""
        out = {"holdout_files": len(self.held), "holdout_alerts": len(self.test), "train_alerts": len(self.train)}
        for r in ROLES:
            data = self.samples(r, self.train)
            out[r] = {"samples": len(data), "holdout_overlap": 0}
            if (self.out / "adapters" / r / "done.json").exists():
                self._check_adapter(self.out / "adapters" / r)
                out[r]["adapter_verified"] = True
        demos = [d for v in self.bank().describe()["demos"].values() for d in v]
        out["fewshot_demos"] = len(demos)
        out["holdout_twins_in_train"] = sum(bool(r.get("twin_in_train")) for r in self.test)
        out["holdout_near_copies_in_train"] = 0 if self.cfg.get("drop_near_copies") else len(self.overlap["holdout"])
        out["train_near_copies_dropped"] = len(self.overlap["train"]) if self.cfg.get("drop_near_copies") else 0
        out["solidifi_copies_excluded"] = len(self.guard.banned)
        out["content_fingerprints"] = len(self.guard.secret)
        out["seal"] = AU.SEAL
        for scope in ("holdout", "full"):
            for n in CONFIGS:
                if (self.out / scope / f"meta_{n}.json").exists():
                    self.verify_result(self.out / scope, n)
        write_json(self.out / "leak_check.json", out)
        print(f"LEAK CHECK OK: 0 of {len(self.held)} hold-out files in training data "
              + " ".join(f"{r}={out[r]['samples']}" for r in ROLES), flush=True)
        return out

    def preflight(self, roles=("R", "A", "C", "J"), need_gpu=False, verbose=True):
        from .preflight import run_preflight
        return run_preflight(self, roles, need_gpu, verbose)

    def _council(self, name, rows, adapters: Path, store: Store, bank=None, out: Path | None = None, extra=None):
        """Run one config. With `out`, preds and a per-file report in the layout of run_council.py are saved."""
        cid, exp, jud = CONFIGS[name]
        if cid == "A":
            base = None
        elif cid == "G":
            base = self._backend(store, None, f"G:{self.g_model}", self.g_model)
        else:
            base = self._backend(store, None, "base")
        origin = self._origin(name)
        get = lambda r: base if r in (None, "-") else self._backend(store, adapters / r, origin[r])
        experts = {f: get(r) for f, r in zip(FAMILIES, exp)} if exp else None
        judge = get(jud)
        store.cut = store.reduced = 0
        preds, per_source, invented, changed, fallback = [], [], 0, 0, 0
        groups = list(CP.by_source(rows).items())
        single = self.preset == "clean" and cid in SINGLE
        extra = {**(extra or {}), "adapters": origin}

        def meta():
            m = {"n_truncated_prompts": store.cut, "n_shot_reduced_prompts": store.reduced}
            if cid not in ("A", *SINGLE):
                m.update(invented_count=invented, judge_changed=changed, judge_fallback=fallback)
            return m

        def flush():
            if out is None:
                return
            write_json(out.with_suffix(".report.json"), {
                "config": name, "invented_count": invented,
                "parse_fail": sum(p.get("reason") == "parse_fail" for p in preds),
                "judge": {"invented_count": invented}, "n_sources": len(groups), "n_preds": len(preds),
                "per_source": per_source, **meta(), **extra})
            write_jsonl(out, preds)

        last = time.time()
        with CP.style_of(self.preset):
            for i, (src, g) in enumerate(groups, 1):
                alerts = [CP.to_alert(r, self.preset) for r in g]
                back = {a.alert_id: r for a, r in zip(alerts, g)}
                cut0, red0 = store.cut, store.reduced
                call = lambda part: run_config(cid, part, map_path=self.map_path, base_llm=base, expert_llms=experts,
                                               judge_llm=judge, g_llm=base, sol_path=src, bank=bank)
                if single:  # one alert per prompt, so its id is known whatever the model wrote
                    rep, raws = None, []
                    for a in alerts:
                        one = call([a])
                        raws.append(store.last)
                        one.predictions = [{**p, "alert_id": a.alert_id} for p in one.predictions[:1]]
                        if rep is None:
                            rep = one
                        else:
                            rep.alerts += one.alerts
                            rep.predictions += one.predictions
                    detail = {**rep.to_dict(), "raw": raws}
                else:
                    rep = call(alerts)
                    detail = rep.to_dict()
                said = {e.alert_id: e.decision for e in rep.expert_decisions}
                if rep.judge:
                    invented += int(rep.judge.invented_count or 0)
                    fallback += sum(f.reason == "fallback_no_parse" for f in rep.judge.findings)
                for p in rep.predictions:
                    r = back.get(p.get("alert_id"))
                    if r is None:
                        continue
                    q = {"alert_id": r["alert_id"], "source": src, "family": r["family"],
                         "detector": r["detector"], "decision": p["decision"], "line": p.get("line"),
                         "reason": p.get("reason")}
                    if p.get("raw"):
                        q["raw"] = p["raw"]
                    if rep.judge:
                        q["expert"] = said.get(p["alert_id"], "drop")
                        changed += q["expert"] != q["decision"]
                    preds.append(q)
                detail["config"] = name
                if self.preset == "clean":
                    detail["id_map"] = {k: r["alert_id"] for k, r in back.items()}
                if store.cut > cut0 or store.reduced > red0:
                    detail.update(n_truncated_prompts=store.cut - cut0, n_shot_reduced_prompts=store.reduced - red0)
                per_source.append(detail)
                if cid != "A" and time.time() - last > 30:
                    flush()
                    last = time.time()
                if cid != "A" and (i % 10 == 0 or i == len(groups)):
                    print(f"  [{name}] {i}/{len(groups)} files, {len(preds)}/{len(rows)} preds", flush=True)
        flush()
        return preds, {**meta(), **extra, "preds": digest(preds)}

    # ---- reporting ----------------------------------------------------------------------------
    def _score(self, rows, preds, extra=None):
        from .evaluate import report
        m = score_aligned(rows, preds)
        got = {p["alert_id"]: p["decision"] for p in preds}
        s = np.array([float(got.get(r["alert_id"]) == "keep") for r in rows])
        res = report(rows, s, self.hard)
        res["paper"] = {k: m[k] for k in ("precision", "recall", "f1", "f1_ci", "tp", "fp", "fn", "tn",
                                          "n_missing", "parse_fail")}
        res["paper"]["by_family"] = m["by_family"]
        res["paper"].update(extra or {})
        return res

    def _report(self, d: Path, title: str, rows, results: dict, note: str = ""):
        from .evaluate import table
        lines = ["| Config | P | R | F1 | CI F1 | TP / FP / FN | invent | parse_fail | missing | judge changed |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for k, r in results.items():
            m = r["paper"]
            ci = m["f1_ci"] or [0, 0]
            lines.append(f"| {k} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                         f"{ci[0]:.2f}-{ci[1]:.2f} | {m['tp']} / {m['fp']} / {m['fn']} | "
                         f"{m.get('invented_count', '-')} | {m['parse_fail']} | {m['n_missing']} | "
                         f"{m.get('judge_changed', '-')} |")
        c = self.cfg
        more = "".join(f", {k}={c[k]}" for k in ("trainer", "mf_cap", "optim", "with_unknown", "shot_seed", "drop_near_copies") if k in c)
        if c.get("custom_sft"):
            more += f", custom SFT for {','.join(c['custom_sft'])}"
        gain = None
        if "E" in results and "B" in results:
            gain = {k: relative_gain(results["E"]["paper"][k], results["B"]["paper"][k]) for k in ("precision", "f1")}
        cut = [f"{k}: {r['paper'].get('n_truncated_prompts', 0)} truncated, "
               f"{r['paper'].get('n_shot_reduced_prompts', 0)} with fewer demos" for k, r in results.items()
               if r["paper"].get("n_truncated_prompts") or r["paper"].get("n_shot_reduced_prompts")]
        tail = ""
        if gain:
            tail += f"\nRelative gain E vs B: P={gain['precision']}, F1={gain['f1']}\n"
        if cut:
            tail += "\nPrompts over the input limit: " + "; ".join(cut) + "\n"
        if self.failed:
            tail += "\nFAILED configs (rerun to continue): " + "; ".join(f"{k}: {v}" for k, v in self.failed.items()) + "\n"
        md = (f"# {title}\n\n{len(rows)} alerts, labels v2 (AI-assisted). Preset `{c['preset']}`, "
              f"SolidiFI `{c['solidifi']}`, loss `{c['loss']}`, {c['epochs']} epochs, seed {c['seed']}{more}.\n"
              f"{note}\nCI F1 uses the per-alert bootstrap of the paper.\n\n" + "\n".join(lines) + "\n" + tail +
              "\n## F1 by subset (CI resamples whole files)\n\n" + table(results) + "\n")
        if c["backend"] == "mock":
            md = "MOCK BACKEND - NOT A RESULT\n\n" + md
        write_json(d / "report.json", {"config": c, "results": results, "relative_gain_E_vs_B": gain,
                                       "failed": self.failed})
        (d / "report.md").write_text(md, encoding="utf-8")
        print(md)
        return read_json(d / "report.json")

    def _refs(self, rows, fit_rows=None):
        out = {}
        for k in ("detector_majority", "logreg"):
            plain = [self.plain[r["alert_id"]] for r in rows]
            if fit_rows is None:
                s = B.oof(k, plain)
            else:
                s = B.BASELINES[k]().fit([self.plain[r["alert_id"]] for r in fit_rows]).predict(plain)
            out[f"ref_{k}"] = self._score(rows, [{"alert_id": r["alert_id"], "source": r["source"],
                                                  "decision": "keep" if v > 0.5 else "drop"} for r, v in zip(rows, s)])
        return out

    # ---- stages -------------------------------------------------------------------------------
    def _check_cv(self, info, role, tr, va):
        if set(info.get("train_sources") or []) & (self.held | {r["source"] for r in va}):
            raise LeakageError(f"cv result of {role} was trained on held-back files")
        if info.get("sft") != self._sig(self.samples(role, tr, va)):
            raise LeakageError(f"cv result of {role} comes from other training data")
        if not {p["alert_id"] for p in info["preds"]} <= {r["alert_id"] for r in va}:
            raise LeakageError(f"cv result of {role} predicts alerts outside its fold")

    def cv(self, only_folds=None, roles=("R", "A", "C")):
        """Out-of-fold expert decisions on train. The Judge is left out: it only filters expert keeps."""
        if any(r not in (*FAMILIES, "M") for r in roles):
            raise SystemExit("cv roles: R,A,C,M")
        if self.custom:
            raise SystemExit("cv is not available with custom SFT")
        d = self.out / "cv"
        folds = sorted({r["fold"] for r in self.train})
        todo = [f for f in folds if only_folds is None or f in only_folds]
        print(f"train={len(self.train)} alerts; {len(self.held)} hold-out files excluded", flush=True)
        split = lambda f: ([r for r in self.train if r["fold"] != f], [r for r in self.train if r["fold"] == f])
        if self.force:
            self._archive(*[d / f"{r}_f{f}.json" for f in todo for r in roles], d / "report.json", d / "report.md")
            store = Store(d / "cache.jsonl")
            for f in todo:
                for r in roles:
                    store.forget(f"{r}_f{f}")
        for f in folds:
            for r in (*FAMILIES, "M"):
                if (d / f"{r}_f{f}.json").exists():
                    self._check_cv(read_json(d / f"{r}_f{f}.json"), r, *split(f))
        pending = [(f, r) for f in todo for r in roles if not (d / f"{r}_f{f}.json").exists()]
        for f, r in pending:
            tr, va = split(f)
            self._fit(r, tr, d / f"f{f}" / r, va)
        self._close_trainer()
        store = Store(d / "cache.jsonl")
        for f, r in pending:
            va = [x for x in split(f)[1] if r == "M" or x["family"] == r]
            info = read_json(d / f"f{f}" / r / "done.json")
            llm = self._backend(store, d / f"f{f}" / r, f"{r}_f{f}@{digest([info['sft'], info['weights']])}")
            preds = []
            with CP.style_of(self.preset):
                for x in va:
                    e = ExpertAgent(x["family"], llm).decide(CP.to_alert(x, self.preset))
                    preds.append({"alert_id": x["alert_id"], "source": x["source"], "decision": e.decision,
                                  "reason": e.reason, "raw": e.raw})
            write_json(d / f"{r}_f{f}.json", {"preds": preds, **info})
            print(f"[cv] {r} fold {f} done", flush=True)
        self._close_pool()
        for f, r in pending:
            shutil.rmtree(d / f"f{f}" / r, ignore_errors=True)

        have = lambda rs: all((d / f"{r}_f{f}.json").exists() for f in folds for r in rs)
        grab = lambda rs: [p for f in folds for r in rs for p in read_json(d / f"{r}_f{f}.json")["preds"]]
        if not (have(FAMILIES) or have("M")):
            print("cv incomplete; rerun `cv` for the remaining folds/roles to get the report")
            return None
        res = {}
        if have(FAMILIES):
            res["experts_RAC"] = self._score(self.train, grab(FAMILIES))
        if have("M"):
            res["expert_M"] = self._score(self.train, grab("M"))
        res.update(self._refs(self.train))
        rep = self._report(d, "Cross-validation on train", self.train, res,
                           "Expert decisions before the Judge, on grouped folds.\n")
        self._figures()
        return rep

    def fit(self, roles=("R", "A", "C", "J")):
        for r in roles:
            if r not in ROLES:
                raise SystemExit(f"unknown role {r}")
        if self.force:
            used = [n for n in CONFIGS if set(needs(n)) & set(roles)
                    and any((self.out / s / f"pred_{n}.jsonl").exists() for s in ("holdout", "full"))]
            if used:
                raise SystemExit(f"--force refused: {','.join(used)} already scored with these adapters. "
                                 "Use a new --out.")
        todo = [r for r in roles if self.force or not (self.out / "adapters" / r / "done.json").exists()]
        self.preflight(roles, need_gpu=bool(todo), verbose=False)
        if self.force and (self.out / "holdout" / "cache.jsonl").exists():
            store = Store(self.out / "holdout" / "cache.jsonl")
            for r in roles:
                store.forget(r)
        for r in roles:
            self._fit(r, self.train, self.out / "adapters" / r)
        self._close_trainer()
        self._figures()

    def _figures(self):
        from .figures import draw
        try:
            draw(self)
        except Exception as e:  # charts must never cost a finished GPU run
            print(f"WARN charts failed ({type(e).__name__}: {e}); rerun `report`", flush=True)

    def _feed(self, rows, scope: str):
        """Alerts shown to the council. With --with-unknown, unlabelled alerts join their file as in the old run."""
        if not self.cfg.get("with_unknown"):
            return blind(rows)
        extra = [r for r in self.unknown if scope == "full" or r["source"] in self.held]
        order = {x["alert_id"]: i for i, x in enumerate(self.labels)}
        both = sorted([*rows, *extra], key=lambda r: order[r["alert_id"]])
        return blind(CP.attach(both, self.labels))

    def _extra(self, n, bank):
        if n in ("F", "FB"):
            return {"fewshot": bank.describe()}
        if n in ("H", "Hd"):
            return {"multifamily_adapter": "M", **({"mf_cap": self.cfg["mf_cap"]} if "mf_cap" in self.cfg else {})}
        return {"g_model": self.g_model} if n == "G" else {}

    def _run_all(self, names, rows, d: Path, store: Store):
        """Run configs one by one. A failing config is recorded and the others go on, as in after_train.py."""
        adapters = self.out / "adapters"
        self.failed = {}
        ready = []
        for n in names:
            miss = [r for r in needs(n) if not (adapters / r / "done.json").exists()]
            for r in needs(n):
                if r not in miss:
                    self._check_adapter(adapters / r)
            if miss:
                msg = f"missing adapter {','.join(miss)}; run `train --roles {','.join(miss)}` first"
                if self.fail_fast:
                    raise SystemExit(msg)
                self.failed[n] = msg
                print(f"WARN {n} skipped: {msg}", flush=True)
            else:
                ready.append(n)
        if not ready:
            raise SystemExit("; ".join(f"{k}: {v}" for k, v in self.failed.items()) or "no configs given")
        if any(n != "A" and (self.force or not (d / f"meta_{n}.json").exists()) for n in ready):
            self._need_gpu()
        bank = self.bank()
        if self.force:
            store.stale = set(store.mem)
        for n in ready:
            files = (d / f"meta_{n}.json", d / f"pred_{n}.jsonl", d / f"pred_{n}.report.json")
            if files[0].exists():
                if not self.force:
                    self.verify_result(d, n)
                    print(f"[{d.name}] {n} already done, skipping", flush=True)
                    continue
                self._archive(*files)
            print(f"[{d.name}] {n}", flush=True)
            err = None
            try:
                _, meta = self._council(n, rows, adapters, store, bank if n in ("F", "FB") else None,
                                        files[1], self._extra(n, bank))
                write_json(files[0], meta)
            except LeakageError:
                raise
            except Exception as e:
                if self.fail_fast:
                    raise
                traceback.print_exc()
                err = f"{type(e).__name__}: {str(e)[:200]}"
            if err:  # outside `except`, so the traceback no longer holds GPU memory
                self.failed[n] = err
                gc.collect()
                self._close_pool()
                print(f"WARN {n} failed ({err}); the next config still runs", flush=True)
        store.stale = set()
        self._close_pool()
        self.status(d)

    def status(self, d: Path | None = None):
        for d in ([d] if d else [self.out / "holdout", self.out / "full"]):
            files = sorted(d.glob("pred_*.jsonl"))
            if files:
                print(f"PRED STATUS {d.name}", flush=True)
            for p in files:
                rows = read_jsonl(p)
                done = "done" if (d / f"meta_{p.stem[5:]}.json").exists() else "partial"
                print(f"  {p.name}: n={len(rows)} sources={len({r['source'] for r in rows})} "
                      f"parse_fail={sum(r.get('reason') == 'parse_fail' for r in rows)} {done}", flush=True)

    def _results(self, d: Path, rows):
        res = {}
        for n in CONFIGS:
            if (d / f"meta_{n}.json").exists():
                meta = {k: v for k, v in self.verify_result(d, n).items() if k not in ("fewshot", "adapters", "preds")}
                res[n] = self._score(rows, read_jsonl(d / f"pred_{n}.jsonl"), meta)
        return res

    def _finish(self, scope: str):
        d = self.out / scope
        if scope == "holdout":
            res = self._results(d, self.test)
            res.update(self._refs(self.test, self.train))
            rep = self._report(d, "Hold-out", self.test, res,
                               "Rows starting with ref_ are non-LLM reference models, outside the council.\n")
        else:
            rows = self.everything
            rep = self._report(d, "All labelled alerts (train + hold-out)", rows, self._results(d, rows),
                               "WARNING: includes alerts the adapters and few-shot demos were built from. "
                               "Use holdout/report.md for the main F1.\n")
        self._figures()
        return rep

    def _evaluate(self, scope: str, configs):
        names = parse_configs(configs)
        rows = self._feed(self.test if scope == "holdout" else self.everything, scope)
        lock = self.out / "holdout" / "lock.json"
        if lock.exists() and read_json(lock).get("cfg") != digest(self.cfg):
            raise LeakageError("config.json was edited after hold-out scoring started; use a new --out")
        if not lock.exists() and any(all((self.out / "adapters" / r / "done.json").exists() for r in needs(n))
                                     for n in names):
            write_json(lock, {"cfg": digest(self.cfg), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        assert_trainable(self.train, self.held)
        self._run_all(names, rows, self.out / scope, Store(self.out / "holdout" / "cache.jsonl"))
        return self._finish(scope)

    def holdout(self, configs=DEFAULT_CONFIGS):
        return self._evaluate("holdout", configs)

    def full(self, configs=DEFAULT_CONFIGS):
        """Every labelled alert, like the old default run. Reuses the answers cached by `holdout`."""
        return self._evaluate("full", configs)

    def reparse(self, configs=None, scope="holdout"):
        """Rebuild predictions from cached raw answers with the current parser (CPU), like reparse_pred.py."""
        d = self.out / scope
        names = parse_configs(configs) if configs else [n for n in CONFIGS if (d / f"meta_{n}.json").exists()]
        if not names:
            raise SystemExit(f"nothing to reparse in {d}")
        rows = self._feed(self.test if scope == "holdout" else self.everything, scope)
        store, bank = Store(self.out / "holdout" / "cache.jsonl"), self.bank()
        self.failed, self._replay, changed = {}, True, {}
        try:
            for n in names:
                pred = d / f"pred_{n}.jsonl"
                if not (d / f"meta_{n}.json").exists():
                    raise SystemExit(f"{n} has not finished in {d}")
                self.verify_result(d, n)
                old = {p["alert_id"]: (p["decision"], p.get("reason")) for p in read_jsonl(pred)}
                tmp = d / f"_reparse_{n}.jsonl"
                try:
                    new, meta = self._council(n, rows, self.out / "adapters", store,
                                              bank if n in ("F", "FB") else None, tmp, self._extra(n, bank))
                except CacheMiss:
                    self.failed[n] = "the new parse needs answers that were never generated; rerun with --force"
                    print(f"WARN {n}: {self.failed[n]}")
                    continue
                changed[n] = sum(old.get(p["alert_id"]) != (p["decision"], p.get("reason")) for p in new)
                if changed[n] or len(new) != len(old):
                    self._archive(pred, pred.with_suffix(".report.json"), d / f"meta_{n}.json")
                os.replace(tmp.with_suffix(".report.json"), pred.with_suffix(".report.json"))
                os.replace(tmp, pred)
                write_json(d / f"meta_{n}.json", meta)
                print(f"[reparse] {n}: {changed[n]} predictions changed, "
                      f"{sum(p.get('reason') == 'parse_fail' for p in new)} still unparsed", flush=True)
        finally:
            self._replay = False
        self._finish(scope)
        return changed

    def infer(self, rows, configs="E", name="new"):
        """Run the council on alerts of new contracts, like run_council.py --alerts."""
        names = parse_configs(configs)
        if not rows:
            raise SystemExit("no alerts of families R/A/C to judge")
        d = self.out / "infer" / re.sub(r"[^\w.-]", "_", name)
        sig = digest([[r["alert_id"], r["source"], r["code"], r["description"], r["raw"]] for r in rows])
        mark = d / "input.json"
        if mark.exists() and read_json(mark)["sig"] != sig:
            if not self.force:
                raise SystemExit(f"{d} holds results for other alerts; pass another --name or --force")
            self._archive(d)
        write_json(mark, {"sig": sig, "n": len(rows)})
        known = {r["fingerprint"] for r in self.train}
        seen = sum(r.get("fingerprint") in known for r in rows)
        if seen:
            print(f"WARN {seen}/{len(rows)} alerts are identical to training alerts", flush=True)
        self._run_all(names, blind(rows), d, Store(d / "cache.jsonl"))
        gold = [r for r in rows if r.get("label") in ("keep", "drop")]
        summary = {"n_alerts": len(rows), "identical_to_train": seen, "failed": self.failed, "configs": {}}
        for n in CONFIGS:
            if (d / f"meta_{n}.json").exists():
                preds = read_jsonl(d / f"pred_{n}.jsonl")
                s = {"keep": sum(p["decision"] == "keep" for p in preds), "n": len(preds),
                     **{k: v for k, v in self.verify_result(d, n).items() if k not in ("fewshot", "adapters", "preds")}}
                if gold:
                    s["score"] = score_aligned(gold, preds)
                summary["configs"][n] = s
                print(f"  {n}: keep {s['keep']}/{s['n']}" + (f" F1={s['score']['f1']:.3f}" if gold else ""))
        write_json(d / "summary.json", summary)
        print(f"predictions in {d}", flush=True)
        return summary
