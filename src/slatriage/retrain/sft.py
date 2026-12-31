"""QLoRA SFT on chat samples for the original council, in a plain PyTorch loop (no TRL).

loss="full"   : every token counts, as in train_qlora.py.
loss="answer" : only the assistant JSON counts; the keep/drop token gets extra weight.
AMP stays off (T4 has no BF16).
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path

from .data import digest
from .expert import TARGETS, class_weights

TARGET_SETS = {"qv": ["q_proj", "v_proj"], "all": TARGETS}
DECISION = re.compile(r'"decision": "(keep|drop)"')


def cosine(step: int, total: int, lr: float, warmup: float) -> float:
    w = int(math.ceil(total * warmup))
    if step < w:
        return lr * (step + 1) / (w + 1)
    return lr * max(0.0, 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w))))


def encode(tok, messages: list[dict], max_len: int, mode: str, boost: float = 1.0):
    """(input ids, per-token loss weights, truncated?). Weight i applies to predicting token i."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    answer = messages[-1]["content"]
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    enc = tok(answer, add_special_tokens=False, return_offsets_mapping=True)
    a = list(enc["input_ids"]) + [tok.eos_token_id]
    if mode == "full":
        ids = p + a
        return ids[:max_len], [1.0] * min(len(ids), max_len), len(ids) > max_len
    w = [1.0] * len(a)
    m = DECISION.search(answer)
    if m and boost != 1.0:
        for i, (s, e) in enumerate(enc["offset_mapping"]):
            if s < m.end(1) and e > m.start(1):
                w[i] = boost
                break
    cut = len(p) + len(a) > max_len
    if cut:  # same side as inference: keep the end of the prompt
        p = p[len(p) + len(a) - max_len:]
    return p + a, [0.0] * len(p) + w, cut


def hold_back(n: int, seed: int) -> set[int]:
    """The random 10% that train_qlora.py kept out of training."""
    k = min(max(8, int(n * 0.1)), max(0, n - 8)) if n >= 16 else 0
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return set(idx[:k])


CKPTS = ("checkpoint.pt", "checkpoint.prev.pt")


def lora_kwargs(c: dict) -> dict:
    t = c["targets"]
    return {"r": c["r"], "lora_alpha": c.get("alpha") or 2 * c["r"], "lora_dropout": c["dropout"],
            "target_modules": TARGET_SETS[t] if t in TARGET_SETS else t.split(",")}


def drop_checkpoints(out: Path) -> None:
    for name in CKPTS:
        (Path(out) / name).unlink(missing_ok=True)
    shutil.rmtree(Path(out) / "checkpoints", ignore_errors=True)


def has_checkpoint(out: Path) -> bool:
    return any((Path(out) / n).exists() for n in CKPTS) or any((Path(out) / "checkpoints").glob("checkpoint-*"))


def _is_oom(e: Exception) -> bool:
    return "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"


class SFTTrainer:
    save_steps = None  # checkpoint interval; does not change the result, so it stays out of the config

    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoTokenizer
        from ..train_qlora import _build_bnb, _load_causal, _strip_bfloat16, pin_single_gpu

        self.cfg, self.torch = cfg, torch
        pin_single_gpu()
        self.tok = AutoTokenizer.from_pretrained(cfg["base"], trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        ckpt = {"use_reentrant": False}
        if cfg.get("quantize", True):
            from peft import prepare_model_for_kbit_training
            print("QLORA_GUARD amp=off leftover=fp32 (T4 has no BF16 GradScaler)", flush=True)
            base = _strip_bfloat16(_load_causal(cfg["base"], _build_bnb()))
            if hasattr(base, "enable_input_require_grads"):
                base.enable_input_require_grads()
            try:
                base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                                       gradient_checkpointing_kwargs=ckpt)
            except TypeError:
                base = prepare_model_for_kbit_training(base)
            self.base = _strip_bfloat16(base)
        else:
            from transformers import AutoModelForCausalLM
            self.base = AutoModelForCausalLM.from_pretrained(cfg["base"])
            self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs=ckpt)
        self.base.config.use_cache = False
        params = inspect.signature(self.base.forward).parameters
        self._keep = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None)
        self.direct = 512  # longer loss spans go through the vocabulary in pieces
        self.optim = cfg.get("optim") or "adamw_torch"

    def _loss(self, model, ids, w):
        torch, F = self.torch, self.torch.nn.functional
        dev = next(model.parameters()).device
        x = torch.tensor([ids], device=dev)
        first = next(i for i in range(1, len(w)) if w[i] > 0)
        n = len(ids) - first
        target = x[0, first:]
        weight = torch.tensor(w[first:], device=dev, dtype=torch.float32)
        if n <= self.direct:
            kw = {self._keep: n + 1} if self._keep else {}
            logits = model(input_ids=x, use_cache=False, **kw).logits[0, -(n + 1):-1].float()
            per = F.cross_entropy(logits, target, reduction="none")
        else:
            # Long spans: project to the 150k vocabulary piece by piece to stay inside 16 GB.
            from torch.utils.checkpoint import checkpoint
            lm = model.get_base_model()
            h = lm.model(input_ids=x, use_cache=False).last_hidden_state[0, first - 1:-1]
            head = lm.get_output_embeddings()
            piece = lambda hh, tt: F.cross_entropy(head(hh).float(), tt, reduction="none")
            k = 256 if self.direct else 64
            per = torch.cat([checkpoint(piece, h[i:i + k], target[i:i + k], use_reentrant=False)
                             for i in range(0, n, k)])
        return (per * weight).sum() / weight.sum()

    def _eval(self, model, data):
        model.eval()
        with self.torch.no_grad():
            v = sum(self._loss(model, ids, w).item() for ids, w, _ in data) / len(data)
        model.train()
        return round(v, 5)

    def _optimizer(self, params):
        if self.optim == "paged_adamw_8bit":
            try:
                from bitsandbytes.optim import PagedAdamW8bit
                return PagedAdamW8bit(params, lr=self.cfg["lr"], weight_decay=0.0)
            except Exception as e:
                print(f"WARN paged_adamw_8bit unavailable ({type(e).__name__}: {e}); using adamw_torch", flush=True)
                self.optim = "adamw_torch"
        return self.torch.optim.AdamW(params, lr=self.cfg["lr"], weight_decay=0.0)

    def _save_ckpt(self, path, named, opt, state):
        tmp = path.with_suffix(".tmp")
        self.torch.save({"lora": {n: p.detach().cpu() for n, p in named}, "opt": opt.state_dict(),
                         "rng": self.torch.get_rng_state(),
                         "cuda_rng": self.torch.cuda.get_rng_state() if self.torch.cuda.is_available() else None,
                         **state}, tmp)
        if path.exists():  # keep two, as save_total_limit=2 did in train_qlora.py
            os.replace(path, path.with_name(CKPTS[1]))
        os.replace(tmp, path)

    def _load_ckpt(self, out: Path, sig: str):
        for name in CKPTS:
            path = out / name
            if not path.exists():
                continue
            try:
                old = self.torch.load(path, map_location="cpu", weights_only=True)
            except Exception as e:
                print(f"WARN unreadable {name} ({type(e).__name__}); trying an older checkpoint", flush=True)
                continue
            if old["sig"] != sig:
                print(f"WARN {name} belongs to other data or settings; starting over", flush=True)
                return None
            return old
        return None

    def fit(self, samples: list[dict], out: Path, seed: int, val: list[dict] | None = None) -> dict:
        """Train one adapter. A checkpoint in `out` lets an interrupted run continue where it stopped."""
        try:
            return self._fit(samples, Path(out), seed, val)
        except Exception as e:
            if self.optim != "adamw_torch":
                print(f"WARN train retry optim=adamw_torch after {type(e).__name__}: {e}", flush=True)
                self.optim = "adamw_torch"
                drop_checkpoints(out)  # optimizer state of the other kind cannot be reused
            elif _is_oom(e) and self.direct:
                print("WARN out of memory; retrying from the last checkpoint with smaller loss pieces", flush=True)
                self.direct = 0
            else:
                raise
        self._free()
        return self._fit(samples, Path(out), seed, val)

    def _fit(self, samples, out: Path, seed: int, val) -> dict:
        from peft import LoraConfig, get_peft_model
        torch, c = self.torch, self.cfg
        out.mkdir(parents=True, exist_ok=True)
        judge = samples[0]["family"] == "J"
        sig = digest([c, seed, [s["messages"] for s in samples]])
        val = list(val or [])
        if c["hold_back"]:
            skip = hold_back(len(samples), seed)
            val = val or [s for i, s in enumerate(samples) if i in skip]
            samples = [s for i, s in enumerate(samples) if i not in skip]
        boost = 1.0 if judge else c["boost"]
        enc = lambda rows: [encode(self.tok, s["messages"], c["max_len"], c["loss"], boost) for s in rows]
        data, vdata = enc(samples), enc(val)
        n_cut = sum(d[2] for d in data)
        if n_cut:
            print(f"WARN {n_cut}/{len(data)} training samples longer than max_len={c['max_len']}", flush=True)
        cw = {"keep": 1.0, "drop": 1.0} if judge or not c["balance"] else class_weights(samples, c["balance"])
        sw = [1.0 if judge else cw[s["label"]] for s in samples]

        torch.manual_seed(seed)
        model = get_peft_model(self.base, LoraConfig(**lora_kwargs(c), bias="none", task_type="CAUSAL_LM"))
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        params = [p for _, p in named]
        opt = loss = None
        try:
            for p in params:
                if p.dtype != torch.float32:
                    p.data = p.data.float()
            opt = self._optimizer(params)
            acc, epochs = c["accum"], c["epochs"]
            per_ep = math.ceil(len(data) / acc)
            total, t0 = max(1, math.ceil(epochs * per_ep - 1e-9)), time.time()
            every = max(5, total // 6)
            save_every = int(self.save_steps or every)
            ckpt = out / CKPTS[0]
            st = {"sig": sig, "step": 0, "hist": [], "curve": [], "eval": [], "run": 0.0, "spent": 0.0}
            resumed = None
            old = self._load_ckpt(out, sig)
            if old is not None:
                with torch.no_grad():
                    for n, p in named:
                        p.copy_(old["lora"][n])
                opt.load_state_dict(old["opt"])
                torch.set_rng_state(old["rng"])
                if old["cuda_rng"] is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state(old["cuda_rng"])
                st = {k: old[k] for k in st}
                resumed = st["step"]
                print(f"  resume from step {resumed}/{total}", flush=True)
            del old
            rng = random.Random(seed)
            model.train()
            step = 0
            for ep in range(math.ceil(total / per_ep)):
                order = list(range(len(data)))
                rng.shuffle(order)
                for i in range(0, len(order), acc):
                    if step >= total:
                        break
                    if step < st["step"]:
                        step += 1
                        continue
                    batch = order[i:i + acc]
                    for g in opt.param_groups:
                        g["lr"] = cosine(step, total, c["lr"], c["warmup"])
                    tot = 0.0
                    for j in batch:
                        loss = self._loss(model, data[j][0], data[j][1])
                        if not torch.isfinite(loss):
                            raise RuntimeError("non-finite loss")
                        (loss * sw[j] / len(batch)).backward()
                        tot += loss.item()
                    loss = None
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    st["step"] = step
                    st["run"] += tot
                    st["curve"].append(round(tot / len(batch), 5))
                    end = step % per_ep == 0
                    if vdata and (step % every == 0 or step == total):
                        st["eval"].append(self._eval(model, vdata))
                    if end or step == total:
                        st["hist"].append(round(st["run"] / (len(data) if end else i + len(batch)), 4))
                        st["run"] = 0.0
                        print(f"  epoch {ep + 1}/{epochs} loss={st['hist'][-1]} ({time.time() - t0:.0f}s)", flush=True)
                    elif step % 20 == 0:
                        print(f"  step {step}/{total} loss={st['curve'][-1]} ({time.time() - t0:.0f}s)", flush=True)
                    if step % save_every == 0 or end or step == total:
                        st["spent"] += time.time() - t0
                        t0 = time.time()
                        self._save_ckpt(ckpt, named, opt, st)
            model.save_pretrained(str(out))
        finally:
            del opt, params, named, loss
            self.base = model.unload()
            if hasattr(self.base, "peft_config"):
                del self.base.peft_config
            del model
            self._free()
        return {"loss": st["hist"], "step_loss": st["curve"], "eval_loss": st["eval"], "steps": total,
                "n_used": len(data), "n_val": len(vdata), "n_truncated": n_cut, "resumed_from": resumed,
                "seconds": round(st["spent"]), "trainer": "torch", "optim": self.optim}

    def _free(self):
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def close(self):
        self.base = None
        self._free()


class TRLTrainer:
    """The trainer of the original run (train_qlora.train_one_role): TRL, paged_adamw_8bit, 2 checkpoints."""

    save_steps = None

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def fit(self, samples, out, seed, val=None):
        from ..io_utils import read_json, write_json, write_jsonl
        from ..train_qlora import train_one_role
        c, out = self.cfg, Path(out)
        sig = digest([c, seed, [s["messages"] for s in samples]])
        mark = out / "ckpt_sig.json"
        if has_checkpoint(out) and (not mark.exists() or read_json(mark)["sig"] != sig):
            print("WARN checkpoints belong to other data or settings; starting over", flush=True)
            drop_checkpoints(out)
        write_json(mark, {"sig": sig})
        (out / "train_meta.json").unlink(missing_ok=True)
        path = next(iter(sorted(out.glob('sft_*.jsonl'))), out / 'sft_in.jsonl')
        write_jsonl(path, samples)
        t0 = time.time()
        train_one_role(sft_path=path, out_dir=out, base_model=c["base"], lora_cfg=lora_kwargs(c),
                       max_seq=c["max_len"], epochs=float(c["epochs"]), lr=c["lr"], seed=seed, resume=True,
                       save_steps_override=self.save_steps, accum=c["accum"], warmup=c["warmup"],
                       quantize=c.get("quantize", True), keep_warmup=True)
        meta = read_json(out / "train_meta.json")
        logs = [x for x in meta.get("logs") or [] if "loss" in x]
        by_ep: dict[int, list] = {}
        for x in logs:
            by_ep.setdefault(max(0, math.ceil(float(x.get("epoch") or 1) - 1e-6) - 1), []).append(float(x["loss"]))
        return {"loss": [round(sum(v) / len(v), 4) for _, v in sorted(by_ep.items())],
                "step_loss": [float(x["loss"]) for x in logs], "eval_loss": meta.get("eval_loss") or [],
                "steps": max((x.get("step", 0) for x in logs), default=0), "n_used": meta["n_train"],
                "n_val": meta["n_val"], "n_truncated": None, "resumed_from": meta.get("resumed_from"),
                "seconds": round(time.time() - t0), "trainer": "trl"}

    def close(self):
        pass


class MockTrainer:
    save_steps = None

    def __init__(self, cfg):
        self.cfg = cfg

    def fit(self, samples, out, seed, val=None):
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "mock.json").write_text(json.dumps({"n": len(samples)}))
        return {"loss": [0.0], "step_loss": [0.0], "eval_loss": [0.0] if val else [], "steps": 0, "n_used": len(samples), "n_truncated": 0, "seconds": 0}

    def close(self):
        pass
