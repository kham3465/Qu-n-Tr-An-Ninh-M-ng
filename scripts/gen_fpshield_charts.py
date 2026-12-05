#!/usr/bin/env python3
"""
Sinh chart so sánh kết quả FPShield từ các file pred_*.jsonl.

Chạy:
    python scripts/gen_fpshield_charts.py

Output: ketqua/figures/holdout_chart1–5.png
"""
import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Đường dẫn ──────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parents[1]

LABELS_FILE   = ROOT / "data/labels/labels_v1.jsonl"
HOLDOUT_FILE  = ROOT / "data/labels/holdout_sources.json"
OUT_DIR       = ROOT / "ketqua/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PRED_FILES = {
    "Gemini Flash\n(prompt v1)":   ROOT / "ketqua/improve/v1_baseline_flash_lite.jsonl",
    "Gemini Flash\n(FP hints)":    ROOT / "ketqua/improve/pred_I_gemini_gemini_3.5_flash_lite.jsonl",
    "Claude Haiku 5.5\n(API)":     ROOT / "ketqua/improve/pred_I_anthropic_claude_haiku_5_5.jsonl",
    "Claude Sonnet 5.5\n(API)":    ROOT / "ketqua/improve/pred_I_anthropic_claude_sonnet_5_5.jsonl",
    "Qwen2.5-7B\n(local GPU)":     ROOT / "ketqua/fpshield_results/pred_local_Qwen_Qwen2.5_7B_Instruct.jsonl",
    "Qwen2.5-Coder-7B\n(local GPU)": ROOT / "ketqua/fpshield_results/pred_local_Qwen_Qwen2.5_Coder_7B_Instruct.jsonl",
}

# Kết quả Config A–E từ paper_stats.json (hold-out, đã tính sẵn)
def _fp_red(fp, tn):
    return round(tn / (tn + fp), 3) if (tn + fp) > 0 else 0.0

COUNCIL_RESULTS = {
    "Config A\n(Slither raw)": dict(P=0.324, R=1.000, F1=0.490, TP=35, FP=73, FN=0,  TN=0,  group="baseline"),
    "Config B\n(Qwen single)": dict(P=0.394, R=0.743, F1=0.515, TP=26, FP=40, FN=9,  TN=33, group="council"),
    "Config C\n(Qwen council)":dict(P=0.447, R=0.971, F1=0.613, TP=34, FP=42, FN=1,  TN=31, group="council"),
    "Config D\n(LoRA partial)":dict(P=0.718, R=0.800, F1=0.757, TP=28, FP=11, FN=7,  TN=62, group="council"),
    "Config E\n(LoRA full)":   dict(P=0.838, R=0.886, F1=0.861, TP=31, FP=6,  FN=4,  TN=67, group="council"),
}
for v in COUNCIL_RESULTS.values():
    v["FP_Red"] = _fp_red(v["FP"], v["TN"])

# ── Màu theo nhóm ──────────────────────────────────────────────
COLOR = {
    "baseline": "#9E9E9E",
    "council":  "#1565C0",
    "local":    "#2E7D32",
    "api":      "#E65100",
}


# ── Load dữ liệu ───────────────────────────────────────────────
def load_holdout_labels():
    with open(HOLDOUT_FILE, encoding="utf-8") as f:
        holdout_sources = set(json.load(f)["sources"])
    labels = {}
    with open(LABELS_FILE, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["label"] in ("keep", "drop") and r.get("source") in holdout_sources:
                labels[r["alert_id"]] = {"label": r["label"], "family": r.get("family", "?")}
    return labels


def score(pred_path, labels, baseline=False):
    if baseline:
        preds = {aid: "keep" for aid in labels}
    else:
        preds = {}
        with open(pred_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                preds[r["alert_id"]] = r["decision"]

    result = {}
    for scope in ["overall", "R", "A", "C"]:
        tp = fp = fn = tn = 0
        for aid, info in labels.items():
            if scope != "overall" and info["family"] != scope:
                continue
            pred = preds.get(aid, "keep")
            lbl  = info["label"]
            if   lbl == "keep" and pred == "keep": tp += 1
            elif lbl == "drop" and pred == "keep": fp += 1
            elif lbl == "keep" and pred == "drop": fn += 1
            elif lbl == "drop" and pred == "drop": tn += 1
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        fp_red = tn / (tn + fp) if (tn + fp) > 0 else 0
        result[scope] = dict(TP=tp, FP=fp, FN=fn, TN=tn,
                             P=round(prec, 3), R=round(rec, 3),
                             F1=round(f1, 3), FP_Red=round(fp_red, 3))
    return result


def build_all_results(labels):
    all_results = {}

    # Config A–E (hardcoded từ paper_stats)
    for name, vals in COUNCIL_RESULTS.items():
        all_results[name] = {
            "overall": vals,
            "group":   vals["group"],
        }

    # FPShield models (tính từ file)
    group_map = {
        "Gemini Flash\n(prompt v1)":       "api",
        "Gemini Flash\n(FP hints)":        "api",
        "Claude Haiku 5.5\n(API)":         "api",
        "Claude Sonnet 5.5\n(API)":        "api",
        "Qwen2.5-7B\n(local GPU)":         "local",
        "Qwen2.5-Coder-7B\n(local GPU)":   "local",
    }
    for name, path in PRED_FILES.items():
        r = score(path, labels)
        r["overall"]["group"] = group_map[name]
        all_results[name] = r

    return all_results


# ── Chart helpers ───────────────────────────────────────────────
def _style(fig, ax):
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")
    ax.yaxis.grid(True, alpha=0.4, zorder=1)
    ax.set_axisbelow(True)


def _group_legend(ax, loc="upper left"):
    patches = [
        mpatches.Patch(color=COLOR["baseline"], label="Baseline (Slither raw)"),
        mpatches.Patch(color=COLOR["council"],  label="Council / LoRA"),
        mpatches.Patch(color=COLOR["local"],    label="Local GPU (FPShield)"),
        mpatches.Patch(color=COLOR["api"],      label="API (FPShield)"),
    ]
    ax.legend(handles=patches, fontsize=8.5, loc=loc)


# ── CHART 1 — Precision / Recall / F1 grouped bar ──────────────
def chart1_prf1(all_results):
    # Sắp xếp theo F1
    items = sorted(all_results.items(), key=lambda x: x[1]["overall"]["F1"])
    labels_x = [n for n, _ in items]
    f1s   = [v["overall"]["F1"] for _, v in items]
    precs = [v["overall"]["P"]  for _, v in items]
    recs  = [v["overall"]["R"]  for _, v in items]
    colors = [COLOR[v["overall"]["group"]] for _, v in items]

    x = np.arange(len(labels_x))
    w = 0.26
    fig, ax = plt.subplots(figsize=(16, 6))
    _style(fig, ax)

    ax.bar(x - w, precs, w, label="Precision", color="#1976D2", alpha=0.85, zorder=3)
    ax.bar(x,     recs,  w, label="Recall",    color="#388E3C", alpha=0.85, zorder=3)
    bars = ax.bar(x + w, f1s, w, label="F1", color=colors, alpha=0.90, zorder=3)

    for bar, v in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.013, f"{v:.3f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.axhline(0.490, color=COLOR["baseline"], lw=1.4, ls="--", alpha=0.7, label="Baseline F1=0.490")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x, fontsize=8)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Hold-out Test (108 alerts) — Precision / Recall / F1", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim(0, 1.13)

    handles, lbls = ax.get_legend_handles_labels()
    patches = [mpatches.Patch(color=c, label=l) for c, l in [
        (COLOR["baseline"], "Baseline"), (COLOR["council"], "Council/LoRA"),
        (COLOR["local"], "Local GPU"),   (COLOR["api"],     "API"),
    ]]
    ax.legend(handles=handles[:4] + patches, labels=lbls[:4] + [p.get_label() for p in patches],
              loc="upper left", fontsize=8, ncol=2)

    plt.tight_layout()
    out = OUT_DIR / "holdout_chart1_prf1.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ── CHART 2 — F1 xep hang ngang ────────────────────────────────
def chart2_f1_ranking(all_results):
    items = sorted(all_results.items(), key=lambda x: x[1]["overall"]["F1"])
    labels_x = [n for n, _ in items]
    f1s      = [v["overall"]["F1"] for _, v in items]
    colors   = [COLOR[v["overall"]["group"]] for _, v in items]
    baseline = 0.490

    fig, ax = plt.subplots(figsize=(10, 7))
    _style(fig, ax)
    ax.xaxis.grid(True, alpha=0.4, zorder=1)

    ax.barh(range(len(labels_x)), f1s, color=colors, alpha=0.88, zorder=3, height=0.65)
    ax.axvline(baseline, color=COLOR["baseline"], lw=1.5, ls="--", alpha=0.7)

    for i, v in enumerate(f1s):
        gain = round((v - baseline) / baseline * 100)
        sign = "+" if gain >= 0 else ""
        ax.text(v + 0.005, i, f"{v:.3f}  ({sign}{gain}%)", va="center", fontsize=8.5, fontweight="bold")

    ax.set_yticks(range(len(labels_x)))
    ax.set_yticklabels(labels_x, fontsize=8.5)
    ax.set_xlabel("F1 Score", fontsize=11)
    ax.set_title("F1 Ranking — Hold-out · % Gain vs Slither Baseline", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlim(0, 1.13)
    _group_legend(ax, "lower right")

    plt.tight_layout()
    out = OUT_DIR / "holdout_chart2_f1_ranking.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ── CHART 3 — Heatmap F1 theo ho loi ───────────────────────────
def chart3_family_heatmap(all_results, labels):
    # Chi lay nhung model co du lieu per-family
    rows = []
    row_labels = []
    order = [
        "Config A\n(Slither raw)", "Config B\n(Qwen single)", "Config C\n(Qwen council)",
        "Qwen2.5-7B\n(local GPU)", "Qwen2.5-Coder-7B\n(local GPU)",
        "Gemini Flash\n(prompt v1)", "Gemini Flash\n(FP hints)",
        "Claude Haiku 5.5\n(API)", "Claude Sonnet 5.5\n(API)",
        "Config D\n(LoRA partial)", "Config E\n(LoRA full)",
    ]
    # Per-family F1 cho council models (hardcoded tu paper_stats)
    council_family = {
        "Config A\n(Slither raw)": (0.301, 0.467, 0.850),
        "Config B\n(Qwen single)": (0.489, 0.364, 0.647),
        "Config C\n(Qwen council)":(0.444, 0.538, 0.850),
        "Config D\n(LoRA partial)":(0.667, 0.545, 0.872),
        "Config E\n(LoRA full)":   (0.857, 0.833, 0.872),
    }
    for name in order:
        if name in council_family:
            rows.append(council_family[name])
        elif name in all_results and "R" in all_results[name]:
            r = all_results[name]
            rows.append((r["R"]["F1"], r["A"]["F1"], r["C"]["F1"]))
        else:
            continue
        row_labels.append(name.replace("\n", " "))

    matrix = np.array(rows)
    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor("#FAFAFA")
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(
        ["Family R\n(Reentrancy)\n62 alerts",
         "Family A\n(Access Control)\n23 alerts",
         "Family C\n(Controlled)\n23 alerts"],
        fontsize=10,
    )
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.set_title("F1 Theo Ho Loi — Hold-out Test", fontsize=13, fontweight="bold", pad=12)

    for i in range(len(row_labels)):
        for j in range(3):
            v = matrix[i, j]
            color = "white" if v < 0.45 or v > 0.85 else "black"
            ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                    fontsize=9, fontweight="bold", color=color)

    plt.colorbar(im, ax=ax, label="F1 Score", shrink=0.8)
    plt.tight_layout()
    out = OUT_DIR / "holdout_chart3_family_heatmap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ── CHART 4 — Precision vs Recall scatter ──────────────────────
def chart4_pr_scatter(all_results):
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")

    for name, vals in all_results.items():
        s = vals["overall"]
        p, r = s["P"], s["R"]
        grp = s["group"]
        sz = 150 if "Config E" in name else 90
        ax.scatter(p, r, s=sz, color=COLOR[grp], alpha=0.85, zorder=3,
                   edgecolors="white", linewidth=0.8)
        short = name.replace("\n", " ")
        ax.annotate(short, (p, r), xytext=(p + 0.008, r + 0.010),
                    fontsize=7.5, ha="left", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.1", facecolor="white", alpha=0.6, edgecolor="none"))

    # Iso-F1 curves
    for f1_val in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        p_range = np.linspace(0.01, 1.0, 300)
        r_curve = f1_val * p_range / (2 * p_range - f1_val)
        mask = (r_curve > 0) & (r_curve <= 1.05)
        ax.plot(p_range[mask], r_curve[mask], "--", color="#BDBDBD", lw=0.9, alpha=0.7, zorder=1)
        idx = np.where(mask)[0]
        if len(idx) > 20:
            mid = idx[len(idx) // 2]
            ax.text(p_range[mid] + 0.01, r_curve[mid], f"F1={f1_val}", fontsize=7, color="#9E9E9E")

    ax.set_xlim(0.15, 1.05)
    ax.set_ylim(0.1, 1.08)
    ax.set_xlabel("Precision", fontsize=12)
    ax.set_ylabel("Recall", fontsize=12)
    ax.set_title("Precision vs Recall Trade-off — Hold-out 108 alerts", fontsize=13, fontweight="bold", pad=12)
    ax.xaxis.grid(True, alpha=0.3)
    ax.yaxis.grid(True, alpha=0.3)
    _group_legend(ax, "lower right")

    plt.tight_layout()
    out = OUT_DIR / "holdout_chart4_pr_scatter.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ── CHART 5 — FP con lai ────────────────────────────────────────
def chart5_fp_reduction(all_results):
    items = sorted(all_results.items(), key=lambda x: x[1]["overall"]["FP"], reverse=True)
    labels_x = [n for n, _ in items]
    fp_counts = [v["overall"]["FP"] for _, v in items]
    colors    = [COLOR[v["overall"]["group"]] for _, v in items]
    baseline_fp = all_results["Config A\n(Slither raw)"]["overall"]["FP"]  # 73

    x = np.arange(len(labels_x))
    fig, ax = plt.subplots(figsize=(14, 5))
    _style(fig, ax)

    bars = ax.bar(x, fp_counts, color=colors, alpha=0.88, zorder=3, width=0.65)
    ax.axhline(baseline_fp, color=COLOR["baseline"], lw=1.4, ls="--", alpha=0.7,
               label=f"Slither raw: {baseline_fp} FP")

    for bar, v in zip(bars, fp_counts):
        pct = round((baseline_fp - v) / baseline_fp * 100)
        sign = "-" if pct >= 0 else "+"
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5,
                f"{v}\n({sign}{abs(pct)}%)",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels_x, fontsize=8)
    ax.set_ylabel("So FP con lai (thap = tot)", fontsize=10)
    ax.set_title(f"FP Con Lai Sau Loc — Hold-out ({baseline_fp} FP goc)", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim(0, baseline_fp * 1.25)
    _group_legend(ax, "upper right")

    plt.tight_layout()
    out = OUT_DIR / "holdout_chart5_fp_reduction.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ── Main ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading labels...")
    labels = load_holdout_labels()
    n_keep = sum(1 for v in labels.values() if v["label"] == "keep")
    n_drop = sum(1 for v in labels.values() if v["label"] == "drop")
    print(f"Hold-out: {len(labels)} alerts | TP={n_keep} | FP={n_drop}")

    print("Scoring models...")
    all_results = build_all_results(labels)

    print("\n=== Overall Results ===")
    print(f"{'Model':<35} {'P':>6} {'R':>6} {'F1':>6} {'FP_Red':>7}")
    print("-" * 60)
    for name, r in sorted(all_results.items(), key=lambda x: x[1]["overall"]["F1"]):
        s = r["overall"]
        print(f"{name.replace(chr(10),' '):<35} {s['P']:>6.3f} {s['R']:>6.3f} {s['F1']:>6.3f} {s['FP_Red']:>7.3f}")

    print("\nGenerating charts...")
    chart1_prf1(all_results)
    chart2_f1_ranking(all_results)
    chart3_family_heatmap(all_results, labels)
    chart4_pr_scatter(all_results)
    chart5_fp_reduction(all_results)

    print(f"\nDone! Charts saved to: {OUT_DIR}")
