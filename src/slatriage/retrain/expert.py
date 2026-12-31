"""QLoRA experts trained and scored on a single answer token (keep / drop).

The loss covers only that token. The score is logit(keep) - logit(drop), so there is no generation
and no JSON parsing. A plain PyTorch loop avoids TRL API drift. AMP stays off (T4 has no BF16).
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import math
import random
import time
from pathlib import Path

from .prompts import messages

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def class_weights(rows: list[dict], power: float = 0.5) -> dict[str, float]:
    """Mildly up-weight the rarer label; mean weight over the rows is 1."""
    n = {k: sum(r["label"] == k for r in rows) for k in ("keep", "drop")}
    if not all(n.values()):
        return {"keep": 1.0, "drop": 1.0}
    w = {k: (len(rows) / (2 * c)) ** power for k, c in n.items()}
    mean = sum(w[k] * c for k, c in n.items()) / len(rows)
    return {k: v / mean for k, v in w.items()}


def lr_at(step: int, total: int, lr: float, warmup: float = 0.1) -> float:
    w = max(1, int(total * warmup))
    if step < w:
        return lr * (step + 1) / w
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w))))


def encode(tok, row: dict, max_len: int) -> tuple[list[int], bool]:
    """Token ids of the prompt. If too long, trim the code from the end; criteria and question stay."""
    def ids(r):
        text = tok.apply_chat_template(messages(r), tokenize=False, add_generation_prompt=True)
        return tok(text, add_special_tokens=False)["input_ids"]

    out, cut, code = ids(row), False, row["code"]
    while len(out) > max_len and len(code) > 200:
        cut = True
        code = code[: int(len(code) * min(0.95, max_len / len(out)))]
        code = code[: code.rfind("\n")] if "\n" in code else code
        out = ids({**row, "code": code + "\n  ..."})
    return out, cut


def answer_ids(tok) -> tuple[int, int]:
    k, d = (tok(w, add_special_tokens=False)["input_ids"][0] for w in ("keep", "drop"))
    if k == d:
        raise ValueError("tokenizer gives keep and drop the same first token")
    return k, d


class HFExpert:
    """One 4-bit base model kept in memory; a fresh LoRA adapter per training run."""

    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoTokenizer
        from ..train_qlora import _build_bnb, _load_causal, _strip_bfloat16, pin_single_gpu

        self.cfg, self.torch = cfg, torch
        pin_single_gpu()
        self.tok = AutoTokenizer.from_pretrained(cfg["base"])
        self.keep, self.drop = answer_ids(self.tok)
        if cfg.get("quantize", True):
            from peft import prepare_model_for_kbit_training
            base = _strip_bfloat16(_load_causal(cfg["base"], _build_bnb()))
            base = prepare_model_for_kbit_training(
                base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
            self.base = _strip_bfloat16(base)
        else:
            from transformers import AutoModelForCausalLM
            self.base = AutoModelForCausalLM.from_pretrained(cfg["base"])
            self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.base.config.use_cache = False
        # Only the last position is needed; full-vocabulary logits for every token waste GBs.
        params = inspect.signature(self.base.forward).parameters
        self._last = next(({k: 1} for k in ("logits_to_keep", "num_logits_to_keep") if k in params), {})
        self.model = None
        self.n_cut = 0
        self._cache: dict[str, list[int]] = {}

    def _ids(self, row):
        key = row["alert_id"]
        if key not in self._cache:
            self._cache[key], cut = encode(self.tok, row, self.cfg["max_len"])
            self.n_cut += cut
        return self._cache[key]

    def _pair(self, model, row):
        """[logit(drop), logit(keep)] at the answer position."""
        x = self.torch.tensor([self._ids(row)], device=next(model.parameters()).device)
        out = model(input_ids=x, use_cache=False, **self._last)
        return out.logits[0, -1, [self.drop, self.keep]].float()

    def reset(self, seed: int):
        from peft import LoraConfig, get_peft_model
        self.release()
        self.torch.manual_seed(seed)
        self.model = get_peft_model(self.base, LoraConfig(
            r=self.cfg["r"], lora_alpha=2 * self.cfg["r"], lora_dropout=self.cfg["dropout"],
            target_modules=TARGETS, bias="none", task_type="CAUSAL_LM"))
        for p in self.model.parameters():
            if p.requires_grad and p.dtype != self.torch.float32:
                p.data = p.data.float()

    def release(self):
        if self.model is not None:
            self.base = self.model.unload()
            self.model = None
            if hasattr(self.base, "peft_config"):
                del self.base.peft_config
            gc.collect()
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()

    def train(self, rows: list[dict], seed: int) -> list[float]:
        torch, c = self.torch, self.cfg
        epochs, lr, acc = c["epochs"], c["lr"], c["accum"]
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        w = class_weights(rows, c["balance"])
        total, step, hist, t0 = epochs * math.ceil(len(rows) / acc), 0, [], time.time()
        rng = random.Random(seed)
        self.model.train()
        for ep in range(epochs):
            order = rows[:]
            rng.shuffle(order)
            run = 0.0
            for i in range(0, len(order), acc):
                batch = order[i:i + acc]
                for g in opt.param_groups:
                    g["lr"] = lr_at(step, total, lr)
                for r in batch:
                    target = torch.tensor([int(r["label"] == "keep")], device=params[0].device)
                    loss = torch.nn.functional.cross_entropy(self._pair(self.model, r)[None], target)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"non-finite loss on {r['alert_id']}")
                    (loss * w[r["label"]] / len(batch)).backward()
                    run += loss.item()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            hist.append(round(run / len(rows), 4))
            print(f"  epoch {ep + 1}/{epochs} loss={hist[-1]} ({time.time() - t0:.0f}s)", flush=True)
        del opt
        return hist

    def score(self, rows: list[dict], use_base: bool = False) -> list[float]:
        model = self.base if use_base or self.model is None else self.model
        model.eval()
        out = []
        with self.torch.no_grad():
            for r in rows:
                d, k = self._pair(model, r).tolist()
                if not math.isfinite(k - d):
                    raise RuntimeError(f"non-finite score on {r['alert_id']}")
                out.append(round(k - d, 5))
        return out

    def save(self, path: Path):
        self.model.save_pretrained(str(path))

    def load(self, path: Path):
        from peft import PeftModel
        self.release()
        self.model = PeftModel.from_pretrained(self.base, str(path))


class MockExpert:
    """Deterministic stand-in for tests and dry runs. Its scores mean nothing."""

    def __init__(self, cfg: dict):
        self.cfg, self.n_cut, self.rate = cfg, 0, {}

    def reset(self, seed):
        self.rate = {}

    def release(self):
        pass

    def train(self, rows, seed):
        for r in rows:
            self.rate[r["detector"]] = self.rate.get(r["detector"], 0) + (1 if r["label"] == "keep" else -1)
        return [0.0]

    def score(self, rows, use_base=False):
        noise = lambda r: int(hashlib.md5(r["alert_id"].encode()).hexdigest()[:4], 16) / 65535 - 0.5
        return [noise(r) + (0 if use_base else max(-3, min(3, self.rate.get(r["detector"], 0)))) for r in rows]

    def save(self, path):
        import json
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "mock.json").write_text(json.dumps(self.rate))

    def load(self, path):
        import json
        self.rate = json.loads((Path(path) / "mock.json").read_text())
