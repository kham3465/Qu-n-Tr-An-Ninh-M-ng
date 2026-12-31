"""Independent leak checks: on the data files at load time and on the SFT samples that reach the trainer."""

from __future__ import annotations

import functools
import hashlib
import json
import re
from pathlib import Path

from ..io_utils import read_json, read_jsonl
from .context import anonymize, clean_description
from .data import FAMILIES, LEAK_MARKERS, LeakageError, digest, labels_digest
from .overlap import banned_ids, plain, similar
from .solidifi_aux import NEAR_COPY, tokens

# Fingerprint of the 34 hold-out files fixed before any retraining.
HOLDOUT_ID = "94e883120adfc5c9"
# Fingerprints of the audited inputs. `prepare --seal` prints new values after a deliberate rebuild.
SEAL = {
    "labels": "6f739b8c6deb03ac",
    "dataset": "5ef3f285d9ba4b69",
    "unknown": "030e3c7bb83c9ac6",
    "solidifi_v2": "24f903efaa3435b6",
    "overlap": "1bc8806ecc8c7e6c",
    "solidifi_v1": "bd38e10e0e659e81",
}
AUX_SOURCE = re.compile(r"solidifi/[\w.-]+/buggy_\d+\.sol")
AUX_ID = re.compile(r"[\w.-]+_buggy_\d+__[\w-]+_\d+")
WEIGHTS = ("adapter_model.safetensors", "adapter_model.bin", "adapter_config.json", "mock.json")
SHINGLE, MIN_HITS = 12, 4


def holdout_id(held) -> str:
    return digest(sorted(held))


# ---- sealed inputs ------------------------------------------------------------------------------
def legacy_files(root: Path) -> dict[str, list[dict]]:
    return {r: read_jsonl(Path(root) / "data" / "sft" / f"sft_solidifi_{r}.jsonl") for r in "RACJ"}


def seal_of(root: Path, data_dir: Path, legacy: bool = True) -> dict[str, str]:
    d = Path(data_dir)
    out = {"labels": digest(read_jsonl(Path(root) / "data" / "labels" / "labels_v2.jsonl")),
           "dataset": digest(read_jsonl(d / "dataset.jsonl")),
           "unknown": digest(read_jsonl(d / "unknown.jsonl")),
           "solidifi_v2": digest(read_jsonl(d / "solidifi_v2.jsonl")),
           "overlap": digest(read_json(d / "overlap.json")) if (d / "overlap.json").exists() else ""}
    if legacy:
        out["solidifi_v1"] = digest(legacy_files(root))
    return out


def check_seal(got: dict[str, str]) -> None:
    bad = [k for k, v in got.items() if SEAL.get(k) != v]
    if bad:
        raise LeakageError(f"data differs from the audited version: {', '.join(bad)}. "
                           "After a deliberate rebuild, run `prepare --seal` and update SEAL in retrain/audit.py")


# ---- structure of the data files ----------------------------------------------------------------
def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def _lines(text: str, rx: str) -> dict[int, str]:
    return {int(m[1]): m[2] for m in (re.match(rx, ln) for ln in (text or "").split("\n")) if m}


def check_row(r: dict, x: dict) -> None:
    """A dataset row must show the alert its id names: same fields, same text, code of the same file."""
    i = r["alert_id"]
    for k in ("source", "label", "family", "detector", "impact", "confidence"):
        if r.get(k) != x.get(k):
            raise LeakageError(f"{i}: `{k}` in the dataset disagrees with labels_v2")
    if r["description"] != clean_description(x.get("description") or ""):
        raise LeakageError(f"{i}: description is not the one of this alert")
    snip = {n: _norm(t) for n, t in _lines(anonymize(x.get("snippet") or ""), r"(\d+): ?(.*)").items()}
    for k in ("code", "scope"):
        code = _lines(r.get(k), r"[ >](\d+): ?(.*)")
        both = code.keys() & snip.keys()
        if snip and not both:
            raise LeakageError(f"{i}: `{k}` shares no line with the snippet of this alert")
        for n in both:
            if not snip[n].startswith(_norm(code[n]).removesuffix("...")):
                raise LeakageError(f"{i}: line {n} of `{k}` is not the code of this file")


def check_dataset(rows: list[dict], labels: list[dict], held: set[str], lock: Path | None = None) -> None:
    if holdout_id(held) != HOLDOUT_ID:
        raise LeakageError("holdout_sources.json differs from the fixed list of 34 files")
    if lock is not None:
        if not Path(lock).exists():
            raise LeakageError(f"missing {lock}")
        if read_json(lock).get("labels") != labels_digest(labels):
            raise LeakageError("labels_v2.jsonl differs from the frozen labels in v2/lock.json")
    by_id = {x["alert_id"]: (n, x) for n, x in enumerate(labels)}
    want = {i for i, (_, x) in by_id.items() if x["label"] in ("keep", "drop")}
    got = {r["alert_id"] for r in rows}
    if got != want:
        raise LeakageError(f"dataset and labels_v2 list different alerts ({len(got - want)} extra, "
                           f"{len(want - got)} missing)")
    train = [r for r in rows if r["split"] == "train"]
    seen = {r["fingerprint"] for r in train}
    fold_fp, fold_src = {}, {}
    for r in rows:
        n, x = by_id[r["alert_id"]]
        check_row(r, x)
        if r.get("n") != n or r.get("label_v1") != x.get("label_v1") \
                or r.get("label_confidence") != x.get("multi_confidence"):
            raise LeakageError(f"{r['alert_id']}: metadata disagrees with labels_v2")
        if r["split"] == "train":
            if not isinstance(r.get("fold"), int):
                raise LeakageError(f"{r['alert_id']}: training alert without a fold")
            if fold_fp.setdefault(r["fingerprint"], r["fold"]) != r["fold"] \
                    or fold_src.setdefault(r["source"], r["fold"]) != r["fold"]:
                raise LeakageError(f"{r['alert_id']}: the same file or identical code spans several folds")
        else:
            if r.get("fold") is not None:
                raise LeakageError(f"{r['alert_id']}: hold-out alert inside a CV fold")
            if bool(r.get("twin_in_train")) != (r["fingerprint"] in seen):
                raise LeakageError(f"{r['alert_id']}: wrong twin_in_train flag")


def check_unknown(rows: list[dict], labels: list[dict]) -> None:
    by_id = {x["alert_id"]: x for x in labels if x["label"] not in ("keep", "drop")}
    if {r["alert_id"] for r in rows} != set(by_id):
        raise LeakageError("unknown.jsonl does not list exactly the unlabelled alerts")
    for r in rows:
        check_row(r, by_id[r["alert_id"]])


def load_overlap(data_dir: Path, held: set[str]) -> dict:
    path = Path(data_dir) / "overlap.json"
    if not path.exists():
        raise LeakageError(f"missing {path}; run `prepare` where data/raw exists")
    o = read_json(path)
    if o.get("holdout_id") != holdout_id(held):
        raise LeakageError("overlap.json was measured against another hold-out list")
    return o


def check_aux(rows: list[dict], test: list[dict], overlap: dict) -> None:
    """Auxiliary rows must be SolidiFI alerts and must not copy hold-out code."""
    banned, templates = banned_ids(overlap), set(overlap["solidifi"]["copies"])
    held_code = tuple(dict.fromkeys((r["alert_id"], tuple(tokens(plain(r["scope"])))) for r in test))
    for r in rows:
        i = r.get("alert_id", "")
        if r.get("split") != "aux" or not AUX_SOURCE.fullmatch(str(r.get("source"))) or not AUX_ID.fullmatch(i):
            raise LeakageError(f"{i}: not a SolidiFI alert")
        if r.get("family") not in FAMILIES or r.get("label") not in ("keep", "drop"):
            raise LeakageError(f"{i}: bad family or label")
        if i in banned or r.get("template") in templates:
            raise LeakageError(f"{i}: SolidiFI copy of a hold-out function")
        if LEAK_MARKERS.search(r["description"] + "\n" + r["code"]):
            raise LeakageError(f"{i}: identifying text in model input")
        code = plain(r["code"])
        hit = _near(tuple(tokens(code[max(0, code.find("function")):])), held_code)
        if hit:
            raise LeakageError(f"{i}: code nearly copies hold-out alert {hit}")


@functools.lru_cache(maxsize=512)
def _near(code: tuple, others: tuple) -> str | None:
    return next((t for t, o in others if similar(code, o, NEAR_COPY)), None)


# ---- content fingerprints -----------------------------------------------------------------------
@functools.lru_cache(maxsize=20000)
def shingles(text: str) -> frozenset:
    """Hashes of overlapping token runs. Line numbers and JSON escaping are ignored."""
    text = text.replace("\\n", "\n").replace("\\t", " ").replace('\\"', '"')
    t = re.findall(r"\w+|[^\s\w]", plain(text))
    return frozenset(hash(tuple(t[i:i + SHINGLE])) for i in range(len(t) - SHINGLE + 1))


def _code_of(r: dict) -> str:
    return "\n".join([r.get("code") or "", r.get("scope") or "", (r.get("raw") or {}).get("snippet") or ""])


def sample_text(s: dict) -> str:
    return "\n".join(str(m.get("content") or "") for m in s.get("messages") or [])


def judge_ids(user: str) -> list[str]:
    """Alert ids a Judge prompt shows."""
    try:
        e, a = user.split("Expert decisions:\n", 1)[1].split("\n\nOriginal alerts:", 1)
        return [x["alert_id"] for x in json.loads(e)] + [x["alert_id"] for x in json.loads(a.rsplit("\n", 1)[0])]
    except (IndexError, ValueError, KeyError, TypeError):
        raise LeakageError("unreadable Judge prompt")


class Guard:
    def __init__(self, labels: list[dict], held: set[str]):
        self.held = set(held)
        self.held_ids = {x["alert_id"] for x in labels if x["source"] in self.held}
        self.train = {x["alert_id"]: x for x in labels
                      if x["source"] not in self.held and x["label"] in ("keep", "drop")}
        self.train_ids = set(self.train)
        self.train_src = {x["source"] for x in self.train.values()}
        # Original ids look like `<folder>_<file>__<detector>_<n>`; the prefix names the file.
        self.prefixes = {i.rsplit("__", 1)[0] for i in self.held_ids} - {i.rsplit("__", 1)[0] for i in self.train_ids}
        pats = [re.escape(p) + r"(?:__|\.sol)" for p in sorted(self.prefixes)]
        pats += [re.escape(h) for h in sorted(self.held)]
        self.rx = re.compile("|".join(pats) or r"(?!x)x")
        self.aux: dict[str, dict] = {}
        self.aux_src: set[str] = set()
        self.banned: set[str] = set()
        self.banned_rx = None
        self.secret: set[int] = set()
        self._passed: set[str] = set()
        self.strict = False

    def allow_aux(self, rows: dict[str, dict], sources=(), overlap: dict | None = None) -> None:
        """Only these auxiliary alerts may be trained on."""
        self.aux, self.aux_src = dict(rows), {r["source"] for r in rows.values()} | set(sources)
        if overlap:
            self.banned = banned_ids(overlap)
            names = [t.split("/") for t in overlap["solidifi"]["copies"] if "/" in t]
            self.banned_rx = re.compile("|".join(rf"\b{n}_{k}\d+" for n, k in names)) if names else None

    def learn_content(self, test: list[dict], allowed: list[str]) -> None:
        """Remember code runs that exist in hold-out and nowhere in the legitimate training text."""
        secret = set()
        for r in test:
            secret |= shingles(_code_of(r))
        for text in allowed:
            secret -= shingles(text)
        self.secret, self._passed = secret, set()

    def copied(self, text: str) -> bool:
        return bool(self.secret) and len(self.secret & shingles(text)) >= MIN_HITS

    def _known(self, i: str, what: str) -> dict:
        if i in self.held_ids:
            raise LeakageError(f"{what}: hold-out alert {i} in training data")
        if i in self.banned:
            raise LeakageError(f"{what}: {i} is a SolidiFI copy of a hold-out function")
        x = self.train.get(i) or self.aux.get(i)
        if x is None:
            raise LeakageError(f"{what}: alert {i} is not a training alert")
        return x

    def check(self, samples: list[dict], what: str = "") -> None:
        for s in samples:
            key = json.dumps(s, sort_keys=True)
            if key in self._passed:
                continue
            srcs = {s.get("source"), *s.get("sources", [])}
            for src in srcs:
                if src in self.held:
                    raise LeakageError(f"{what}: hold-out file {src} in training data")
                if src not in self.train_src and src not in self.aux_src:
                    raise LeakageError(f"{what}: unknown training source {src!r}")
            text = sample_text(s)
            hit = self.rx.search(text.replace("\\", "/"))
            if hit:
                raise LeakageError(f"{what}: hold-out reference in a training prompt ({hit.group()})")
            if self.banned_rx is not None and self.banned_rx.search(text):
                raise LeakageError(f"{what}: SolidiFI copy of a hold-out function in a training prompt")
            ids = [i for i in (s.get("alert_id"), *s.get("alert_ids", [])) if i]
            if not ids:
                raise LeakageError(f"{what}: training sample without alert ids")
            known = [self._known(i, what) for i in ids]
            if {x["source"] for x in known} != srcs:
                raise LeakageError(f"{what}: sources of a sample disagree with its alerts")
            if s.get("alert_id") and s.get("label") != known[0]["label"]:
                raise LeakageError(f"{what}: label of {ids[0]} disagrees with the frozen labels")
            msgs = s.get("messages") or []
            if len(msgs) == 3 and s.get("family") == "J":
                shown = judge_ids(msgs[1]["content"])
                if self.strict:
                    if set(shown) != set(ids):
                        raise LeakageError(f"{what}: Judge prompt shows other alerts than it declares")
                elif not all(re.fullmatch(r"a\d+", str(i)) for i in shown) or len(shown) != 2 * len(ids):
                    raise LeakageError(f"{what}: Judge prompt shows other alerts than it declares")
            elif len(msgs) == 3 and s.get("family") != "J" and self.copied(msgs[1]["content"]):
                raise LeakageError(f"{what}: training prompt of {ids[0]} contains hold-out code")
            self._passed.add(key)


# ---- provenance of adapters ---------------------------------------------------------------------
def weights_id(path: Path) -> str:
    h, found = hashlib.sha256(), False
    for name in WEIGHTS:
        f = Path(path) / name
        if f.exists():
            found = True
            h.update(name.encode())
            with f.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
    return h.hexdigest()[:16] if found else ""
