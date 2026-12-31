"""Move a run between sessions: zip it, find it again in folders or zips, merge separately trained adapters.

Replaces the discovery code of kaggle_eval.py. Only runs written by this pipeline are recognised, and an
adapter is taken from another run only when data and training settings are identical.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path

ROLES = ("R", "A", "C", "J", "M")
SKIP = {".git", "__pycache__", "node_modules", "_archive", "site-packages", "slatriage_src"}
# Settings that do not change the weights of an adapter.
INFER_ONLY = {"shots", "shot_seed", "g_model", "with_unknown"}


def search_roots() -> list[Path]:
    env = os.environ.get("SLATRIAGE_SEARCH")
    if env:
        return [Path(p) for p in env.split(os.pathsep) if p]
    return [Path(p) for p in ("/kaggle/input", "/content/drive/MyDrive/slatriage_retrain", "/content/uploads")
            if Path(p).exists()]


def _is_run(obj) -> bool:
    return isinstance(obj, dict) and isinstance(obj.get("cfg"), dict) and "preset" in obj["cfg"] and "data" in obj


def _is_ckpt(rel: Path) -> bool:
    return "checkpoints" in rel.parts or rel.name.startswith("checkpoint.") or rel.suffix == ".tmp"


def pack(out: Path, dest: Path | None = None, roles=None, adapters_only: bool = False) -> Path:
    """Zip a run. Checkpoints of finished adapters are left out; unfinished ones travel with a full zip."""
    out = Path(out)
    roles = list(roles or [])
    if dest is None:
        dest = out.parent / (f"{out.name}_adapters_{'_'.join(roles)}.zip" if adapters_only else f"{out.name}.zip")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    n = 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out.rglob("*")):
            rel = f.relative_to(out)
            if not f.is_file() or f.resolve() in (dest.resolve(), tmp.resolve()) or rel.parts[0] == "_archive":
                continue
            if f.suffix == ".tmp":
                continue
            in_ad = rel.parts[0] == "adapters" and len(rel.parts) > 2
            if in_ad and _is_ckpt(rel) and (out / "adapters" / rel.parts[1] / "done.json").exists():
                continue
            if adapters_only and not (rel.as_posix() in ("config.json", "leak_check.json") or rel.parts[0] == "sft_custom"
                                      or (in_ad and (not roles or rel.parts[1] in roles))):
                continue
            zf.write(f, rel.as_posix())
            n += 1
    os.replace(tmp, dest)
    print(f"zip={dest} files={n} size={dest.stat().st_size / 1e6:.1f}MB", flush=True)
    return dest


def _walk(base: Path, depth: int = 6):
    base = Path(base)
    for d, dirs, files in os.walk(base):
        here = Path(d)
        dirs[:] = [] if len(here.relative_to(base).parts) >= depth else sorted(x for x in dirs if x not in SKIP)
        yield here, dirs, files


def _zip_prefix(zf: zipfile.ZipFile) -> str | None:
    for name in sorted(zf.namelist(), key=len):
        norm = name.replace("\\", "/")
        if norm == "config.json" or norm.endswith("/config.json"):
            try:
                if _is_run(json.loads(zf.read(name))):
                    return norm[: -len("config.json")]
            except (ValueError, KeyError):
                pass
    return None


class Found:
    """One run found in a folder or inside a zip."""

    def __init__(self, path: Path, prefix: str | None = None):
        self.path, self.prefix = Path(path), prefix
        self.info = json.loads(self.read("config.json"))
        if prefix is None:
            self.files = [f.relative_to(self.path).as_posix() for f in self.path.rglob("*") if f.is_file()]
            self.name = self.path.name
        else:
            with zipfile.ZipFile(self.path) as zf:
                self.files = [n.replace("\\", "/")[len(prefix):] for n in zf.namelist()
                              if n.replace("\\", "/").startswith(prefix) and not n.endswith("/")]
            self.name = prefix.rstrip("/").split("/")[-1] if prefix else self.path.stem
        self.files = [f for f in self.files if not f.startswith("_archive/")]
        self.roles = [r for r in ROLES if f"adapters/{r}/done.json" in self.files]

    def read(self, rel: str) -> bytes:
        if self.prefix is None:
            return (self.path / rel).read_bytes()
        with zipfile.ZipFile(self.path) as zf:
            names = {n.replace("\\", "/"): n for n in zf.namelist()}
            return zf.read(names[self.prefix + rel])

    def copy(self, dest: Path, under: str = "") -> None:
        dest = Path(dest).resolve()
        zf = zipfile.ZipFile(self.path) if self.prefix is not None else None
        names = {n.replace("\\", "/"): n for n in zf.namelist()} if zf else {}
        try:
            for rel in self.files:
                if not rel.startswith(under):
                    continue
                target = (dest / rel).resolve()
                if dest not in target.parents:
                    raise SystemExit(f"unsafe path {rel} in {self.path}")
                target.parent.mkdir(parents=True, exist_ok=True)
                src = zf.open(names[self.prefix + rel]) if zf else (self.path / rel).open("rb")
                with src, target.open("wb") as w:
                    shutil.copyfileobj(src, w)
                os.chmod(target, stat.S_IREAD | stat.S_IWRITE)  # /kaggle/input is read-only
        finally:
            if zf:
                zf.close()

    def progress(self) -> int:
        return sum(f.endswith("done.json") or "/meta_" in f or f.startswith("cv/") for f in self.files) * 1000 \
            + sum(f.endswith("cache.jsonl") or "checkpoint" in f for f in self.files)

    def __str__(self):
        return f"{self.path} (adapters: {','.join(self.roles) or 'none'})"


def _open(path: Path) -> Found | None:
    path = Path(path)
    try:
        if path.is_file() and zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as zf:
                prefix = _zip_prefix(zf)
            return Found(path, prefix) if prefix is not None else None
        if (path / "config.json").is_file() and _is_run(json.loads((path / "config.json").read_text(encoding="utf-8"))):
            return Found(path)
    except (ValueError, OSError, zipfile.BadZipFile):
        pass
    return None


def discover(roots, exclude: Path | None = None, legacy: list | None = None) -> list[Found]:
    found = []
    skip = Path(exclude).resolve() if exclude else None
    for base in roots:
        base = Path(base)
        if not base.exists():
            continue
        if base.is_file():
            hit = _open(base)
            found += [hit] if hit else []
            continue
        for d, dirs, files in _walk(base):
            if skip and d.resolve() == skip:
                dirs[:] = []
                continue
            if "config.json" in files:
                hit = _open(d)
                if hit:
                    found.append(hit)
                    dirs[:] = []
                    continue
            if legacy is not None and "adapter_config.json" in files and "done.json" not in files:
                legacy.append(d)
            for f in sorted(files):
                if f.endswith(".zip"):
                    hit = _open(d / f)
                    if hit:
                        found.append(hit)
                    elif legacy is not None and "adapter" in f:
                        legacy.append(d / f)
    return found


def train_key(cfg: dict, role: str) -> dict:
    drop = INFER_ONLY | ({"mf_cap"} if role != "M" else set())
    key = {k: v for k, v in cfg.items() if k not in drop and k != "custom_sft"}
    custom = (cfg.get("custom_sft") or {}).get(role)
    return {**key, "custom_sft": custom} if custom else key


def compatible(a: dict, b: dict, role: str) -> bool:
    return a["data"] == b["data"] and train_key(a["cfg"], role) == train_key(b["cfg"], role)


def restore(out: Path, sources, over: dict | None = None, roots=None) -> list[Found]:
    """Bring an earlier run into `out` if `out` is new. Returns every run found, for merge()."""
    out = Path(out)
    legacy: list[Path] = []
    explicit = [Path(s) for s in sources if s != "auto"]
    found: list[Found] = []
    for s in explicit:
        hits = discover([s], out, legacy)
        if not hits:
            why = " (it holds adapters of the old pipeline, which are refused)" if legacy else ""
            raise SystemExit(f"no council run found in {s}{why}")
        found += hits
    if "auto" in [str(s) for s in sources]:
        roots = search_roots() if roots is None else roots
        seen = {f.path.resolve() for f in found}
        found += [f for f in discover(roots, out, legacy) if f.path.resolve() not in seen]
    for p in legacy[:5]:
        print(f"ignore {p}: adapter without provenance from the old pipeline", flush=True)

    if (out / "config.json").exists():
        return found
    fits = [f for f in found if all(f.info["cfg"].get(k) == v for k, v in (over or {}).items())]
    if explicit:
        pick = next((f for f in found if f.path == explicit[0] or explicit[0] in f.path.parents), None)
    else:
        named = [f for f in fits if f.name == out.name]
        pool = named or fits
        kinds = {json.dumps(f.info, sort_keys=True) for f in pool}
        if len(kinds) > 1 and len({json.dumps([f.info["data"], train_key(f.info["cfg"], "R")], sort_keys=True)
                                   for f in pool}) > 1:
            raise SystemExit("several different runs found; choose one with --restore PATH\n"
                             + "\n".join(f"  {f}" for f in pool))
        pick = max(pool, key=lambda f: f.progress()) if pool else None
    if pick is None:
        print("no earlier run to restore; starting fresh" + "".join(f"\n  other settings: {f}" for f in found),
              flush=True)
        return found
    tmp = Path(tempfile.mkdtemp(prefix=".restore_", dir=_parent(out)))
    try:
        pick.copy(tmp)
        if out.exists():
            if any(out.iterdir()):
                raise SystemExit(f"{out} is not empty and has no config.json")
            out.rmdir()
        os.replace(tmp, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"restored {pick} -> {out}", flush=True)
    return found


def _parent(out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    return out.parent


def merge(run, found: list[Found]) -> list[str]:
    """Copy finished adapters that this run lacks from compatible runs (e.g. M trained in another session)."""
    from ..io_utils import read_json
    mine, added = read_json(run.out / "config.json"), []
    for f in sorted(found, key=lambda f: -f.progress()):
        for r in f.roles:
            dest = run.out / "adapters" / r
            if (dest / "done.json").exists():
                continue
            if not compatible(mine, f.info, r):
                print(f"skip adapter {r} from {f.path}: other data or training settings", flush=True)
                continue
            tmp = Path(tempfile.mkdtemp(prefix=".merge_", dir=run.out))
            try:
                f.copy(tmp, f"adapters/{r}/")
                run._check_adapter(tmp / "adapters" / r)
                if dest.exists():
                    shutil.rmtree(dest)
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp / "adapters" / r, dest)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            added.append(r)
            print(f"merged adapter {r} from {f.path}", flush=True)
    return added
