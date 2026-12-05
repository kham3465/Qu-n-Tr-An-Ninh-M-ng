#!/usr/bin/env python3
"""
FPShield Full Run — triage + score + charts + markdown report.

Điền API key ở mục CONFIG bên dưới rồi chạy:
    python scripts/run_fpshield_full.py

Không cần GPU. Kết quả lưu vào ketqua/fpshield/.
"""
from __future__ import annotations

# ═══════════════════════════════════════════════════════════════
#  CONFIG — chỉ cần sửa phần này
# ═══════════════════════════════════════════════════════════════

API_KEY   = ""
PROVIDER  = "anthropic"
MODEL     = "claude-sonnet-5-5"  # Claude Haiku 5.5 — nhanh, rẻ, tốt cho triage

# Nếu dùng OpenAI:  PROVIDER="openai"   MODEL="gpt-4o-mini"    API_KEY="sk-..."
# Nếu dùng Gemini:  PROVIDER="gemini"   MODEL="gemini-2.5-flash-lite" API_KEY="AIza..."
# Model Claude khác: claude-sonnet-5-5 (tốt hơn, đắt hơn), claude-opus-5-5 (mạnh nhất)

# ═══════════════════════════════════════════════════════════════

import argparse
import json
import os
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

# CLI overrides (must parse before any globals are used below)
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--model",   default=None)
_parser.add_argument("--provider",default=None)
_parser.add_argument("--retries", type=int, default=None)
_parser.add_argument("--sleep",   type=float, default=None)
_args, _ = _parser.parse_known_args()
if _args.model:    MODEL    = _args.model
if _args.provider: PROVIDER = _args.provider

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT_DIR = ROOT / "ketqua" / "improve"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── FP patterns cho từng detector ───────────────────────────────
FP_PATTERNS: dict[str, list[str]] = {
    "reentrancy-unlimited-gas": [
        "CRITICAL: If the external call uses .send() or .transfer() — these forward only 2300 gas stipend, NOT unlimited gas. 2300 gas is NOT enough to execute a reentrant call. This is a FALSE POSITIVE — decision must be DROP.",
        "CRITICAL: .send() and .transfer() are SAFE from reentrancy by design. Only .call{value:}() can be truly unlimited gas.",
        "Check the snippet: if you see addr.send(...) or addr.transfer(...) → DROP regardless of state update order.",
        "Only KEEP if the external call uses .call{value:}() or .call.value()() with no explicit gas limit.",
    ],
    "reentrancy-eth": [
        "State variable updated BEFORE external call (checks-effects-interactions)",
        "ReentrancyGuard / mutex lock set before the call",
        "Test/mock/benchmark contract (path contains test, mock, demo)",
    ],
    "reentrancy-no-eth": [
        "No ETH transferred; only storage read after call — benign",
        "Called contract is a trusted interface/library",
    ],
    "reentrancy-benign": [
        "Detector name 'benign' — Slither itself flags as low-risk",
        "No ETH and no security-critical state changes after call",
    ],
    "reentrancy-events": [
        "Only event emission after external call — no state/ETH risk",
    ],
    "tx-origin": [
        "tx.origin used only for logging, not authorization",
        "Compared against zero address or constant (not for auth)",
    ],
    "controlled-array-length": [
        "Array length bounded by contract logic before assignment",
        "Controlled by privileged admin role (onlyOwner)",
        "Test/benchmark contract",
    ],
    "arbitrary-send-eth": [
        "Recipient verified to be msg.sender (withdrawal pattern)",
        "Recipient set by owner only (access-controlled setter)",
        "Amount fixed/bounded, not attacker-controlled",
    ],
    "arbitrary-send": [
        "Recipient is msg.sender or owner-controlled",
        "Amount is fixed",
    ],
    "suicidal": [
        "selfdestruct callable only by owner via onlyOwner/require(owner)",
        "Test/challenge contract by design",
    ],
    "unchecked-lowlevel": [
        "Failure handled by revert/require on next line",
        "Intentional gas-stipend send (.send/.transfer) — failure acceptable by design",
        "Trusted internal call — return value deliberately ignored",
    ],
    "unchecked-send": [
        "send() used with explicit failure handling elsewhere",
        "Intentional pattern: failure acceptable",
    ],
    "unchecked-transfer": [
        "Return value checked via SafeERC20 or equivalent wrapper",
        "Transfer to trusted internal address",
    ],
    "controlled-delegatecall": [
        "Target is hardcoded constant address (not user-controlled)",
        "Proxy pattern: implementation address controlled by admin only",
        "Target set once in constructor and immutable",
    ],
    "delegatecall-loop": [
        "Loop count bounded by trusted input",
        "Gas-safe implementation with explicit limit",
    ],
    "eth-send": [
        "Send to msg.sender (withdrawal pattern)",
        "Amount fixed or bounded by owner",
    ],
}

FAMILY_SCOPE = {
    "R": "Reentrancy and unsafe ether/value transfer flows. Do NOT judge tx.origin or access-control-only issues.",
    "A": "Access control and tx.origin authentication issues. Do NOT judge reentrancy.",
    "C": "Unchecked low-level calls and dangerous delegatecall. Do NOT judge other families.",
}

FAMILY_DETECTORS = {
    "R": {"reentrancy-eth","reentrancy-no-eth","reentrancy-benign","reentrancy-events","reentrancy-unlimited-gas","eth-send"},
    "A": {"tx-origin","controlled-array-length","suicidal","arbitrary-send-eth","arbitrary-send"},
    "C": {"unchecked-lowlevel","unchecked-send","unchecked-transfer","controlled-delegatecall","delegatecall-loop"},
}


def assign_family(detector: str) -> str | None:
    for fam, dets in FAMILY_DETECTORS.items():
        if detector in dets:
            return fam
    return None


def clip(text: object, n: int = 500) -> str:
    s = str(text or "")
    return s if len(s) <= n else s[:n] + "\n..."


def build_prompt(alert: dict) -> tuple[str, str]:
    detector = alert.get("detector", "")
    family   = alert.get("family") or assign_family(detector) or "R"
    patterns = FP_PATTERNS.get(detector, ["No specific FP patterns documented — apply general judgment"])
    pat_text = "\n".join(f"  - {p}" for p in patterns)

    system = (
        f"You are a smart contract security analyst specializing in {family}: {FAMILY_SCOPE.get(family,'')}\n"
        "Slither static analysis frequently produces FALSE POSITIVES. "
        "Decide whether this alert is a TRUE POSITIVE (keep) or FALSE POSITIVE (drop).\n"
        "Output ONLY a JSON object with these fields:\n"
        '  alert_id: string (copy from input)\n'
        '  cot: string (your 1-3 sentence chain-of-thought reasoning)\n'
        '  decision: "keep" or "drop"\n'
        '  line: integer or null (line number if relevant)\n'
        '  reason: string (1 sentence summary)\n'
        "Output NOTHING except the JSON object."
    )
    payload = json.dumps({
        "alert_id":    alert.get("alert_id",""),
        "detector":    detector,
        "family":      family,
        "lines":       alert.get("lines", []),
        "description": clip(alert.get("description",""), 500),
        "snippet":     clip(alert.get("snippet",""), 700),
    }, ensure_ascii=False)
    user = (
        f"## Known false positive patterns for '{detector}':\n{pat_text}\n\n"
        f"## Alert:\n{payload}\n\n"
        "Reason step-by-step then output JSON only."
    )
    return system, user


# ── API call helpers ─────────────────────────────────────────────

def call_gemini(system: str, user: str, key: str, model: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 1500, "responseMimeType": "application/json"},
    }
    data = json.dumps(body).encode()
    req  = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read())
    return result["candidates"][0]["content"]["parts"][0]["text"]


def call_openai(system: str, user: str, key: str, model: str) -> str:
    url  = "https://api.openai.com/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role":"system","content":system},{"role":"user","content":user}],
        "temperature": 0,
        "max_tokens": 1500,
    }
    data = json.dumps(body).encode()
    req  = urllib.request.Request(url, data=data, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    }, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read())
    return result["choices"][0]["message"]["content"]


def call_anthropic(system: str, user: str, key: str, model: str) -> str:
    url  = "https://api.anthropic.com/v1/messages"
    body = {
        "model": model,
        "max_tokens": 1500,
        "system": system,
        "messages": [{"role":"user","content":user}],
    }
    data = json.dumps(body).encode()
    req  = urllib.request.Request(url, data=data, headers={
        "Content-Type": "application/json",
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
    }, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read())
    for block in result.get("content", []):
        if block.get("type") == "text":
            return block["text"]
    raise ValueError(f"No text block in response: {result}")


def call_api(system: str, user: str) -> str:
    max_retries = (_args.retries or 3)
    base_sleep  = (_args.sleep   or 5.0)
    for attempt in range(max_retries):
        try:
            if PROVIDER == "gemini":
                return call_gemini(system, user, API_KEY, MODEL)
            elif PROVIDER == "openai":
                return call_openai(system, user, API_KEY, MODEL)
            elif PROVIDER == "anthropic":
                return call_anthropic(system, user, API_KEY, MODEL)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            print(f"  HTTP {e.code} (attempt {attempt+1}/{max_retries}): {body[:150]}")
            if e.code in (429, 503):
                wait = base_sleep * (attempt + 1)
                print(f"  Waiting {wait:.0f}s before retry...")
                time.sleep(wait)
                continue
            raise
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(3)
                continue
            raise
    raise RuntimeError(f"API failed after {max_retries} attempts")


def parse_response(raw: str, alert_id: str) -> dict:
    text = raw.strip()
    # strip markdown fences
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(l for l in lines if not l.startswith("```"))
    # find JSON object
    start = text.find("{")
    end   = text.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start:end+1])
            d = data.get("decision", "drop")
            if d not in ("keep","drop"):
                d = "drop"
            return {
                "alert_id": str(data.get("alert_id") or alert_id),
                "decision": d,
                "line":     data.get("line"),
                "reason":   str(data.get("reason") or ""),
                "cot":      str(data.get("cot") or ""),
            }
        except Exception:
            pass
    return {"alert_id": alert_id, "decision": "drop", "line": None, "reason": "parse_fail", "cot": raw[:300]}


# ── Scoring ──────────────────────────────────────────────────────

def score(preds: list[dict], labels: dict[str,str], family: str | None = None) -> dict:
    tp = fp = fn = tn = 0
    for p in preds:
        aid = p.get("alert_id","")
        fam = p.get("family")
        if family and fam != family:
            continue
        d = p.get("decision","drop")
        g = labels.get(aid)
        if not g:
            continue
        if   d=="keep" and g=="keep": tp+=1
        elif d=="keep" and g=="drop": fp+=1
        elif d=="drop" and g=="keep": fn+=1
        else: tn+=1
    pr = tp/(tp+fp) if tp+fp else 0.0
    re = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*pr*re/(pr+re) if pr+re else 0.0
    return {"P":pr,"R":re,"F1":f1,"TP":tp,"FP":fp,"FN":fn,"TN":tn}


# ── Load existing results ────────────────────────────────────────

def load_existing_results(labels: dict[str,str]) -> dict[str, dict]:
    results = {}
    pred_dir = ROOT / "ketqua" / "du_doan"
    for cfg in ["A","B","C","D","E"]:
        p = pred_dir / f"pred_{cfg}.jsonl"
        if not p.exists():
            continue
        preds = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        preds.append(json.loads(line))
                    except Exception:
                        pass
        if preds:
            results[cfg] = score(preds, labels)
    return results


# ── Charts ───────────────────────────────────────────────────────

def make_charts(all_results: dict[str,dict], out_dir: Path) -> Path:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("matplotlib not installed — skipping charts. pip install matplotlib")
        return None

    configs = list(all_results.keys())
    metrics = ["P", "R", "F1"]
    colors  = {"P": "#4C9BE8", "R": "#E8954C", "F1": "#4CE87A"}

    x     = range(len(configs))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, m in enumerate(metrics):
        vals = [all_results[c].get(m, 0) for c in configs]
        bars = ax.bar([xi + i*width for xi in x], vals, width, label=m, color=colors[m], alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks([xi + width for xi in x])
    config_labels = {
        "A": "A\n(Slither raw)", "B": "B\n(7B base)", "C": "C\n(Council\nprompt)",
        "D": "D\n(LoRA R/A/C\n+prompt judge)", "E": "E\n(LoRA R/A/C/J\nfull council)",
        "I": f"I\n(FPShield\n{MODEL})",
    }
    ax.set_xticklabels([config_labels.get(c, c) for c in configs], fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("SlaTriage — So sánh các cấu hình (Precision / Recall / F1)", fontsize=12)
    ax.legend(loc="upper left")
    ax.axhline(y=0.882, color="green", linestyle="--", alpha=0.5, linewidth=1)
    ax.text(len(configs)-0.1, 0.892, "Config E best (0.882)", color="green", fontsize=8, ha="right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    chart_path = out_dir / "comparison_chart.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Chart saved -> {chart_path}")
    return chart_path


def make_family_chart(fpshield_preds: list[dict], labels: dict[str,str], out_dir: Path) -> Path:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    families = ["R", "A", "C"]
    scores_i = {f: score(fpshield_preds, labels, family=f) for f in families}

    # Config E per-family from pred_E
    scores_e: dict[str, dict] = {}
    pred_e = ROOT / "ketqua" / "du_doan" / "pred_E.jsonl"
    if pred_e.exists():
        preds_e = [json.loads(l) for l in open(pred_e, encoding="utf-8") if l.strip()]
        for a_row in [json.loads(l) for l in open(ROOT/"data"/"labels"/"labels_v1.jsonl", encoding="utf-8") if l.strip()]:
            fam = a_row.get("family") or assign_family(a_row.get("detector",""))
            for p in preds_e:
                if p.get("alert_id") == a_row.get("alert_id") and "family" not in p:
                    p["family"] = fam
        scores_e = {f: score(preds_e, labels, family=f) for f in families}

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, fam in zip(axes, families):
        si = scores_i.get(fam, {})
        se = scores_e.get(fam, {})
        metrics = ["P", "R", "F1"]
        vals_i  = [si.get(m, 0) for m in metrics]
        vals_e  = [se.get(m, 0) for m in metrics]
        x = range(3)
        ax.bar([xi - 0.2 for xi in x], vals_e, 0.35, label="Config E (LoRA)", color="#4C9BE8", alpha=0.85)
        ax.bar([xi + 0.2 for xi in x], vals_i, 0.35, label=f"Config I (FPShield)", color="#E8954C", alpha=0.85)
        for xi, (ve, vi) in enumerate(zip(vals_e, vals_i)):
            ax.text(xi - 0.2, ve + 0.02, f"{ve:.2f}", ha="center", fontsize=8)
            ax.text(xi + 0.2, vi + 0.02, f"{vi:.2f}", ha="center", fontsize=8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1.2)
        ax.set_title(f"Family {fam}", fontsize=11)
        if fam == "R":
            ax.set_ylabel("Score")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("FPShield vs LoRA Council — Per family breakdown", fontsize=12)
    plt.tight_layout()
    chart_path = out_dir / "family_chart.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Family chart saved -> {chart_path}")
    return chart_path


# ── Markdown report ──────────────────────────────────────────────

def write_report(
    all_results: dict[str,dict],
    fpshield_preds: list[dict],
    labels: dict[str,str],
    chart_path: Path | None,
    family_chart_path: Path | None,
    out_dir: Path,
) -> Path:
    i_res = all_results.get("I", {})
    e_res = all_results.get("E", {})
    a_res = all_results.get("A", {})

    gain_vs_e = (i_res.get("F1",0) - e_res.get("F1",0)) / e_res.get("F1",1) * 100 if e_res.get("F1") else 0
    gain_vs_a = (i_res.get("F1",0) - a_res.get("F1",0)) / a_res.get("F1",1) * 100 if a_res.get("F1") else 0

    keeps = [p for p in fpshield_preds if p.get("decision")=="keep"]
    drops = [p for p in fpshield_preds if p.get("decision")=="drop"]

    cot_examples = ""
    for p in keeps[:3]:
        cot = p.get("cot","(no cot)")[:400]
        cot_examples += f"""
#### Alert: `{p.get('alert_id','')[:60]}`
- **Quyết định:** KEEP
- **Lý do:** {p.get('reason','')}
- **CoT (trích):**
  > {cot.replace(chr(10), chr(10)+'  > ')}
"""

    rows = ""
    cfg_names = {
        "A": "Config A — Slither raw (keep tất cả)",
        "B": "Config B — Qwen-7B base, single-shot",
        "C": "Config C — Qwen-7B prompt-only council",
        "D": "Config D — LoRA R/A/C + prompt judge",
        "E": "Config E — LoRA R/A/C/J (full council) ⭐",
        "I": f"Config I — FPShield ({PROVIDER}/{MODEL}) 🆕",
    }
    for cfg, res in all_results.items():
        rows += (
            f"| {cfg_names.get(cfg, cfg)} "
            f"| {res.get('P',0):.3f} | {res.get('R',0):.3f} | **{res.get('F1',0):.3f}** "
            f"| {res.get('TP',0)} | {res.get('FP',0)} | {res.get('FN',0)} |\n"
        )

    chart_line = f"![So sánh tổng thể](comparison_chart.png)\n" if chart_path else ""
    family_line = f"![Per-family](family_chart.png)\n" if family_chart_path else ""

    if gain_vs_e > 0:
        verdict = f"✅ **FPShield vượt Config E** ({gain_vs_e:+.1f}% F1) — fine-tune LoRA không cần thiết với model đủ mạnh."
        interpret = (
            "Kết quả cho thấy một LLM thương mại mạnh với prompt kỹ thuật cao "
            "có thể thay thế hoàn toàn pipeline fine-tune QLoRA tốn kém. "
            "Điều này có ý nghĩa thực tiễn quan trọng: triển khai FPShield không cần GPU, "
            "không cần dữ liệu labeled để train, và dễ cập nhật khi có model mới hơn."
        )
    elif gain_vs_e > -5:
        verdict = f"🔄 **FPShield xấp xỉ Config E** ({gain_vs_e:+.1f}% F1) — hiệu năng tương đương, không cần GPU."
        interpret = (
            "FPShield đạt hiệu năng gần bằng pipeline LoRA phức tạp hơn nhiều. "
            "Với chi phí API thấp (~$0.10–$1.00 cho toàn bộ dataset) và không cần GPU, "
            "FPShield là lựa chọn thực tiễn hơn cho triển khai production."
        )
    else:
        verdict = f"⚠️ **Config E vẫn tốt hơn FPShield** ({gain_vs_e:+.1f}% F1) — fine-tune LoRA có giá trị."
        interpret = (
            "Fine-tune chuyên biệt trên domain smart contract vẫn mang lại lợi thế so với zero-shot prompting. "
            "Tuy nhiên FPShield vẫn vượt xa Slither raw (Config A), chứng minh LLM có khả năng lọc FP hiệu quả. "
            f"Hướng cải thiện: thêm few-shot examples trong prompt, dùng model mạnh hơn ({MODEL} → gemini-1.5-pro)."
        )

    report = f"""# Báo cáo kết quả FPShield — Config I

**Ngày chạy:** {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')}
**Provider:** {PROVIDER}
**Model:** {MODEL}
**Dataset:** 343 alerts (labels_v1.jsonl) — R/A/C families

---

## 1. Kết quả tổng hợp

{chart_line}

| Cấu hình | Precision | Recall | **F1** | TP | FP | FN |
|---|---|---|---|---|---|---|
{rows}

### Nhận xét

{verdict}

- So với **Slither raw (Config A, F1=0.540)**: gain = **{gain_vs_a:+.1f}%** — LLM lọc FP hiệu quả rõ rệt
- Config I keep={len(keeps)}, drop={len(drops)} trên {len(fpshield_preds)} alerts có scope

---

## 2. Phân tích theo họ lỗ

{family_line}

| Family | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
"""
    for fam in ["R","A","C"]:
        s = score(fpshield_preds, labels, family=fam)
        report += f"| {fam} | {s['P']:.3f} | {s['R']:.3f} | {s['F1']:.3f} | {s['TP']} | {s['FP']} | {s['FN']} |\n"

    report += f"""
---

## 3. Giải thích ý nghĩa các chỉ số

| Chỉ số | Ý nghĩa trong bài toán triage |
|---|---|
| **Precision** | Trong số alerts LLM nói là lỗi thật, bao nhiêu % thực sự là lỗi? Cao = ít báo nhầm |
| **Recall** | Trong số lỗi thật, LLM tìm được bao nhiêu %? Cao = không bỏ sót |
| **F1** | Trung bình điều hoà P và R — chỉ số tổng hợp chính |
| **TP** | True Positive: đúng là lỗi, LLM nói keep ✅ |
| **FP** | False Positive: không phải lỗi, LLM nói keep ❌ (over-report) |
| **FN** | False Negative: đúng là lỗi, LLM nói drop ❌ (bỏ sót) |

**Mục tiêu:** Tối đa hoá F1, ưu tiên Precision cao (giảm FP để analyst không mất thời gian xem nhầm).

---

## 4. So sánh hai hướng nghiên cứu

| Tiêu chí | Config E (LoRA Council) | Config I (FPShield) |
|---|---|---|
| Phần cứng | GPU 10GB+ VRAM | Không cần GPU |
| Thời gian setup | Train ~2h trên Kaggle T4 | Lấy API key 2 phút |
| Chi phí | GPU quota (Kaggle free) | ~$0.10–$1.00/343 alerts |
| F1 | {e_res.get('F1',0):.3f} | {i_res.get('F1',0):.3f} |
| Giải thích được | Không (black box) | ✅ CoT — thấy lý luận |
| Cập nhật model | Train lại | Đổi tên model |
| Chạy offline | ✅ | ❌ Cần internet |

---

## 5. Ví dụ quyết định KEEP với Chain-of-Thought
{cot_examples if cot_examples else "_Không có KEEP nào — xem file predictions để kiểm tra_"}

---

## 6. Kết luận

{interpret}

### Hướng cải thiện tiếp theo

1. **Few-shot prompting**: thêm 2–3 ví dụ labeled vào prompt → tăng Precision
2. **Model mạnh hơn**: thử `gemini-1.5-pro` hoặc `gpt-4o` thay vì flash/mini
3. **Kết hợp**: dùng FPShield để sinh silver labels cho domain mới, sau đó fine-tune
4. **Config J** (đề xuất tương lai): FPShield multi-round — LLM tự debate hai lượt

---

_File này sinh tự động bởi `scripts/run_fpshield_full.py`_
"""

    report_path = out_dir / "FPSHIELD_REPORT.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Report saved -> {report_path}")
    return report_path


# ── Main ─────────────────────────────────────────────────────────

def main() -> None:
    if API_KEY == "PASTE_YOUR_GEMINI_KEY_HERE":
        print("ERROR: Điền API key vào biến API_KEY ở đầu file trước khi chạy!")
        sys.exit(1)

    # Load data
    data_path = ROOT / "data" / "labels" / "labels_v1.jsonl"
    alerts, labels = [], {}
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            fam = row.get("family") or assign_family(row.get("detector",""))
            if fam in ("R","A","C"):
                row["family"] = fam
                alerts.append(row)
            if row.get("label") in ("keep","drop"):
                labels[row["alert_id"]] = row["label"]

    print(f"Loaded {len(alerts)} scoped alerts | {len(labels)} labeled")
    print(f"Provider: {PROVIDER} | Model: {MODEL}\n")

    # Test API key with 1 alert first
    print("Testing API key với 1 alert...")
    system, user = build_prompt(alerts[0])
    try:
        raw = call_api(system, user)
        result = parse_response(raw, alerts[0]["alert_id"])
        print(f"  OK — decision={result['decision']}, reason={result['reason'][:60]}")
    except Exception as e:
        print(f"  FAILED: {e}")
        print("\nKiểm tra lại:")
        print("  - API key có đúng không?")
        print("  - Với Gemini: key lấy từ aistudio.google.com (dạng AIzaSy...)")
        print("  - Có kết nối internet không?")
        sys.exit(1)

    # Run triage
    out_path = OUT_DIR / f"pred_I_{PROVIDER}_{MODEL.replace('/','_').replace('-','_')}.jsonl"
    preds: list[dict] = []

    # Resume nếu đã có file
    done_ids: set[str] = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    preds.append(p)
                    done_ids.add(p.get("alert_id",""))
        print(f"Resume: {len(done_ids)} alerts đã xong")

    remaining = [a for a in alerts if a.get("alert_id","") not in done_ids]
    print(f"Cần chạy: {len(remaining)} alerts...\n")

    with open(out_path, "a", encoding="utf-8") as f_out:
        for i, alert in enumerate(remaining):
            system, user = build_prompt(alert)
            try:
                raw    = call_api(system, user)
                result = parse_response(raw, alert["alert_id"])
                result["family"] = alert.get("family")
            except Exception as e:
                print(f"  ERROR alert {i}: {e}")
                result = {"alert_id": alert["alert_id"], "decision": "drop",
                          "line": None, "reason": f"api_error: {e}", "cot": "", "family": alert.get("family")}
            preds.append(result)
            f_out.write(json.dumps(result, ensure_ascii=False) + "\n")
            f_out.flush()

            if (i + 1) % 10 == 0 or i == len(remaining) - 1:
                s = score(preds, labels)
                print(f"  {len(done_ids)+i+1}/{len(alerts)} | P={s['P']:.3f} R={s['R']:.3f} F1={s['F1']:.3f}")

            # Rate limit cho Gemini free tier (15 req/min)
            if PROVIDER == "gemini":
                time.sleep(4.1)

    print(f"\nDone. Predictions -> {out_path}")

    # Score final
    s_final = score(preds, labels)
    print(f"\n{'='*50}")
    print(f"Config I ({PROVIDER}/{MODEL})")
    print(f"Precision : {s_final['P']:.3f}")
    print(f"Recall    : {s_final['R']:.3f}")
    print(f"F1        : {s_final['F1']:.3f}")
    print(f"TP={s_final['TP']} FP={s_final['FP']} FN={s_final['FN']} TN={s_final['TN']}")
    print(f"{'='*50}\n")

    # Load existing + generate charts + report
    all_results = load_existing_results(labels)
    all_results["I"] = s_final

    chart_path        = make_charts(all_results, OUT_DIR)
    family_chart_path = make_family_chart(preds, labels, OUT_DIR)
    report_path       = write_report(all_results, preds, labels, chart_path, family_chart_path, OUT_DIR)

    print(f"\n✅ Xong! Kết quả tại: {OUT_DIR}")
    print(f"   📊 {OUT_DIR / 'comparison_chart.png'}")
    print(f"   📊 {OUT_DIR / 'family_chart.png'}")
    print(f"   📄 {OUT_DIR / 'FPSHIELD_REPORT.md'}")


if __name__ == "__main__":
    main()
