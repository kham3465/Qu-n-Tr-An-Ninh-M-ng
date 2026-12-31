"""Build the code context an expert sees for one Slither alert.

The context never contains the file path, the alert id or source comments (SmartBugs Curated marks
vulnerabilities with `// <yes> <report> ...` and the folder name is the annotated category).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

REF = re.compile(r"\([^()]*?\.sol#(\d+)(?:-(\d+))?\)")
PATH = re.compile(r"\([^()]*?\.sol#")
COMMENT = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', re.S)
STRING = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'')
# Contract names in textbook examples that state the answer.
TELLING = re.compile(r"\b\w*(?:[Rr]eentran|[Vv]ulnerab|[Ii]nsecure)\w*\b")
KEYWORDS = {"function", "public", "private", "internal", "external", "payable", "view", "pure",
            "constant", "returns", "virtual", "override", "memory", "storage", "calldata", "if",
            "for", "while", "require", "assert", "revert", "emit", "return", "new", "address",
            "uint", "uint256", "bytes32", "keccak256", "sha3", "now", "this", "super"}
PRIV = re.compile(r"own|admin|creat|auth|master|manag|wizard|operator|boss|ceo|founder|benef", re.I)

MAX_DESC = 1100
MAX_CODE = 3600
MAX_LINE = 240


def strip_comments(text: str) -> str:
    """Remove comments but keep every newline, so line numbers stay valid."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = COMMENT.sub(lambda m: m.group() if m.group()[0] in "\"'" else re.sub(r"[^\n]", "", m.group()), text)
    return re.sub(r"(?<=\S)[ \t]{20,}", " ", text)


def anonymize(text: str) -> str:
    return TELLING.sub(lambda m: m.group() if m.group() in ("Reentrancy", "reentrancies", "reentrancy")
                       else "C" + hashlib.sha1(m.group().encode()).hexdigest()[:4], text)


def refs(description: str) -> list[tuple[int, int]]:
    return [(int(a), int(b or a)) for a, b in REF.findall(description)]


def clean_description(description: str, limit: int = MAX_DESC) -> str:
    """Drop paths, keep line references, and shorten the long cross-function tail first."""
    lines = [" ".join(PATH.sub("(#", ln).split()) for ln in description.splitlines()]
    text = anonymize("\n".join(ln for ln in lines if ln))
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit)
    return text[: cut if cut > limit // 2 else limit] + "\n..."


def split_refs(description: str) -> tuple[tuple[int, int] | None, list[int], list[tuple[int, int]]]:
    """(scope of the alert, exact lines it points at, related functions for cross-function reentrancy)."""
    all_refs = refs(description)
    if not all_refs:
        return None, [], []
    head, _, tail = description.partition("can be used in cross function")
    first = refs(head)
    points = [a for a, b in first[1:] if b - a < 4]
    related = [r for r in first[1:] if r[1] - r[0] >= 4] + [r for r in refs(tail) if r[1] > r[0]]
    return all_refs[0], sorted(set(points)), related


@dataclass
class Block:
    kind: str  # function | modifier
    name: str
    start: int  # 1-based, inclusive
    end: int
    header: str
    body: str
    contract: str = ""


class Source:
    def __init__(self, text: str):
        self.text = anonymize(strip_comments(text))
        self.lines = self.text.split("\n")
        self.blocks = self._blocks()
        self.parents: dict[str, list[str]] = {}
        heads = [(self.text.count("\n", 0, m.start()) + 1, m.group(1), m.group(2) or "")
                 for m in re.finditer(r"\b(?:contract|library|interface)\s+(\w+)(?:\s+is\s+([^{]+))?\s*\{", self.text)]
        for _, name, bases in heads:
            self.parents[name] = re.findall(r"(?:^|,)\s*(\w+)", bases)
        for b in self.blocks:
            b.contract = next((name for n, name, _ in reversed(heads) if n <= b.start), "")

    def visible(self, contract: str) -> list[Block]:
        """Blocks of `contract` and of the contracts it inherits from."""
        todo, seen = [contract], set()
        while todo:
            c = todo.pop()
            if c not in seen:
                seen.add(c)
                todo += self.parents.get(c, [])
        return [b for b in self.blocks if b.contract in seen] or self.blocks

    def _blocks(self) -> list[Block]:
        masked = STRING.sub(lambda m: " " * len(m.group()), self.text)
        out = []
        for m in re.finditer(r"\b(function|modifier|constructor|fallback|receive)\b\s*(\w*)", masked):
            i = m.end()
            while i < len(masked) and masked[i] not in "{;":
                i += 1
            if i >= len(masked) or masked[i] == ";":
                continue
            depth, j = 0, i
            while j < len(masked):
                depth += (masked[j] == "{") - (masked[j] == "}")
                if depth == 0:
                    break
                j += 1
            kind = "modifier" if m.group(1) == "modifier" else "function"
            name = m.group(2) if m.group(1) in ("function", "modifier") else m.group(1)
            out.append(Block(kind, name or "fallback", masked.count("\n", 0, m.start()) + 1,
                             masked.count("\n", 0, j) + 1, " ".join(self.text[m.start():i].split()),
                             self.text[i:j + 1]))
        return out

    def enclosing(self, line: int) -> Block | None:
        hits = [b for b in self.blocks if b.start <= line <= b.end]
        return min(hits, key=lambda b: b.end - b.start) if hits else None

    def line(self, n: int) -> str:
        return self.lines[n - 1] if 0 < n <= len(self.lines) else ""

    def render(self, nums, marked=()) -> str:
        nums = sorted(n for n in set(nums) if self.line(n).strip())
        if not nums:
            return ""
        out, prev = [], None
        indent = min(len(self.line(n).expandtabs(4)) - len(self.line(n).expandtabs(4).lstrip()) for n in nums)
        for n in nums:
            if prev is not None and any(self.line(k).strip() for k in range(prev + 1, n)):
                out.append("  ...")
            code = self.line(n).expandtabs(4).rstrip()[indent:]
            if len(code) > MAX_LINE:
                code = code[:MAX_LINE] + " ..."
            out.append(f"{'>' if n in marked else ' '}{n}: {code}")
            prev = n
        return "\n".join(out)


def _span(a: int, b: int) -> set[int]:
    return set(range(a, b + 1))


def _window(src: Source, a: int, b: int, points: list[int], budget: int) -> set[int]:
    """Whole range if it fits, otherwise the header plus a growing window around the pointed lines."""
    full = _span(a, b)
    if len(src.render(full)) <= budget:
        return full
    anchors = [p for p in points if a <= p <= b] or [a]
    keep = _span(a, min(b, a + 1)) | set(anchors)
    for r in range(1, 60):
        nxt = keep | {k for p in anchors for k in (p - r, p + r) if a <= k <= b}
        if len(src.render(nxt)) > budget:
            break
        keep = nxt
    return keep


def _called(block: Block) -> list[str]:
    names = re.findall(r"(?<![.\w])([A-Za-z_]\w*)\s*\(", block.body)
    return [n for n in dict.fromkeys(names) if n not in KEYWORDS]


def _modifiers(src: Source, block: Block) -> list[Block]:
    words = set(re.findall(r"[A-Za-z_]\w*", block.header.split("returns")[0]))
    return [b for b in src.visible(block.contract) if b.kind == "modifier" and b.name in words and b is not block]


def _related(src: Source, alert: dict, main: list[Block], related) -> list[Block]:
    """Other blocks needed to judge the alert, most useful first."""
    det = alert["detector"]
    blocks = src.visible(main[0].contract) if main else src.blocks
    funcs = {b.name: b for b in blocks if b.kind == "function"}
    mods = [m for b in main for m in _modifiers(src, b)]
    out = list(mods)
    if det == "controlled-array-length":
        # Every place that changes the length of the same array.
        for arr in sorted(set(re.findall(r"-\s*(\w+)\s*(?:\.|\[)", alert["description"]))):
            rx = re.compile(rf"\b{arr}\s*(?:\.\s*(?:length\s*(?:[-+]?=(?!=)|\+\+|--)|push|pop)|\[[^\]]*\]\s*=(?!=))"
                            rf"|(?:\+\+|--)\s*{arr}\s*\.\s*length")
            hits = [b for b in blocks if rx.search(b.body)]
            hits.sort(key=lambda b: not re.search(rf"\b{arr}\s*\.\s*length\s*(?:[-+]?=(?!=)|--)", b.body))
            out += hits
    if alert.get("family") == "A" or mods:
        # Who can take over the privileged variable that guards this function?
        guard = " ".join(b.body for b in main + mods)
        names = {n for n in re.findall(r"[A-Za-z_]\w*", guard) if PRIV.search(n) and n not in funcs}
        if names or det == "suicidal":
            target = "|".join(sorted(names)) if names else r"\w*(?:own|Own|admin|Admin)\w*"
            rx = re.compile(rf"(?<![\w.])(?:{target})(?:\[[^\]]*\])?\s*=(?!=)")
            setters = [b for b in blocks if b.kind == "function" and rx.search(b.body)]
            setters.sort(key=lambda b: bool(_modifiers(src, b) or re.search(r"require|throw|revert|\bif\b", b.body)))
            out += setters[:3]
    for b in main:
        if re.search(r"\b(internal|private)\b", b.header) and b.name != "fallback":
            rx = re.compile(rf"(?<![.\w]){b.name}\s*\(")
            out += [c for c in blocks if c is not b and rx.search(c.body)][:2]
        out += [funcs[n] for n in _called(b) if n in funcs]
    out += [blk for a, _ in related if (blk := src.enclosing(a))]
    seen, uniq = {b.start for b in main}, []
    for b in out:
        if b.start not in seen:
            seen.add(b.start)
            uniq.append(b)
    return uniq


def _state(src: Source, used: str, near: int) -> list[int]:
    """Declarations of state variables mentioned in `used`, closest to the alert first."""
    inside = set().union(*[_span(b.start, b.end) for b in src.blocks]) if src.blocks else set()
    words = set(re.findall(r"[A-Za-z_]\w*", used))
    best: dict[str, int] = {}
    for n, ln in enumerate(src.lines, 1):
        s = ln.strip()
        if n in inside or not s.endswith(";") or re.match(r"(pragma|import|event|using|function|emit)\b", s):
            continue
        m = re.search(r"([A-Za-z_]\w*)\s*(?:=.*)?;$", s)
        if m and m.group(1) in words and (m.group(1) not in best or abs(n - near) < abs(best[m.group(1)] - near)):
            best[m.group(1)] = n
    return sorted(best.values(), key=lambda n: abs(n - near))[:10]


def build_context(alert: dict, src: Source, budget: int = MAX_CODE) -> dict:
    scope, points, related = split_refs(alert.get("description") or "")
    if scope is None:
        ls = alert.get("lines") or [1]
        scope = (min(ls), max(ls))
    a, b = scope
    marked = set(points)
    whole = src.render(range(1, len(src.lines) + 1), marked)
    if alert.get("family") == "C":
        budget = min(budget, 1400)  # only the call site matters for unchecked calls
    elif len(whole) <= budget:
        return {"code": whole, "points": _points(src, points), "scope": src.render(_span(a, b))[:budget], "full": True}

    main = []
    for blk in [src.enclosing(a)] + [src.enclosing(p) for p in points]:
        if blk and blk not in main:
            main.append(blk)
    if src.enclosing(a) is None:  # contract-level alert: start from the functions holding the points
        main_budget = budget * 2 // 5
        core = set().union(*[_window(src, m.start, m.end, points, main_budget // max(1, len(main))) for m in main]) \
            if main else _window(src, a, b, points, main_budget)
    else:
        core = _window(src, a, b, points, budget * 2 // 3 if alert.get("family") != "C" else budget)
        for m in main:
            if not (a <= m.start <= b):
                core |= _window(src, m.start, m.end, points, budget // 5)
    chosen = set(core)
    if alert.get("family") != "C":
        extra = _related(src, alert, main, related)
        used = " ".join(src.line(n) for n in core) + " ".join(e.header + e.body for e in extra[:3])
        chosen |= set(_state(src, used, a)) | {p for p in points if src.enclosing(p) is None}
        for e in extra:
            left = budget - len(src.render(chosen, marked))
            if left < 200:
                break
            part = _window(src, e.start, e.end, points, min(left, budget // 3))
            if len(part) >= min(6, e.end - e.start):
                chosen |= part
    return {"code": src.render(chosen, marked)[: budget + 600], "points": _points(src, points),
            "scope": src.render(core)[:budget], "full": False}


def _points(src: Source, points: list[int]) -> str:
    return "\n".join(src.line(p).strip()[:MAX_LINE] for p in points[:12])


def fingerprint(alert: dict, src: Source) -> str:
    """Same detector, same function body and same alert text -> same fingerprint."""
    scope, _, _ = split_refs(alert.get("description") or "")
    ls = alert.get("lines") or [1]
    a, b = scope or (min(ls), max(ls))
    body = re.sub(r"\s+", "", "".join(src.lines[a - 1:b]))
    desc = re.sub(r"#\d+(?:-\d+)?", "", " ".join(PATH.sub("(#", alert.get("description") or "").split()))
    return hashlib.sha1(f"{alert['detector']}\0{body}\0{desc}".encode()).hexdigest()[:16]
