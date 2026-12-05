# Tổng Hợp Kết Quả — Hệ Thống Phân Loại Cảnh Báo Slither Bằng LLM

**Ngày tổng hợp:** 2026-12-05  
**Tập đánh giá (hold-out):** 34 file · 108 alerts có nhãn · 35 TP (lỗi thật) · 73 FP (cảnh báo nhầm)  
**Phân họ lỗi:** R (Reentrancy) · A (Access Control) · C (Controlled Flow)

> **Lưu ý phương pháp:** Toàn bộ số liệu đánh giá trong báo cáo này được tính trên **tập hold-out** (30% dataset, 34 file chưa dùng trong training). Mô hình LoRA (Config D/E) được train trên 70% còn lại — đảm bảo không rò rỉ dữ liệu.

---

## 1. Mô tả bài toán

Slither là công cụ phân tích tĩnh phát hiện lỗ hổng smart contract Solidity. Tỷ lệ cảnh báo nhầm (False Positive) cao — trong tập hold-out **68%** (73/108 cảnh báo là FP). Mục tiêu: dùng LLM để **lọc FP tự động**, giúp analyst chỉ cần xem xét cảnh báo thực sự nguy hiểm.

**Chỉ số đánh giá:**

| Chỉ số | Ý nghĩa |
|--------|---------|
| **Precision** | Trong số alerts LLM nói là lỗi thật → bao nhiêu % thực sự là lỗi? |
| **Recall** | Trong số lỗi thật → LLM bắt được bao nhiêu %? |
| **F1** | Trung bình điều hoà P và R — chỉ số tổng hợp chính |
| **FP_Red** | % FP của Slither được lọc đúng = TN / (TN + FP) |

---

## 2. Tổng Quan Cấu Hình Thử Nghiệm

| Nhóm | Cấu hình | Mô tả |
|------|----------|-------|
| Baseline | Config A | Slither raw — keep tất cả |
| Council | Config B | Qwen-7B, single-shot triage |
| Council | Config C | Qwen-7B, prompt-only council (R/A/C + Judge) |
| Council + LoRA | Config D | LoRA fine-tune Expert R/A/C + prompt Judge |
| Council + LoRA | **Config E** | LoRA fine-tune Expert R/A/C/J (full council) |
| FPShield (local) | Qwen2.5-7B | FPShield prompt, model local GPU 7B |
| FPShield (local) | Qwen2.5-Coder-7B | FPShield prompt, model local GPU Coder 7B |
| FPShield (API) | Gemini Flash v1 | Prompt đơn giản, không có FP hints |
| FPShield (API) | Gemini Flash | Prompt đầy đủ với FP hints chuyên biệt |
| FPShield (API) | Claude Haiku 5.5 | Anthropic API, model nhỏ nhất |
| FPShield (API) | Claude Sonnet 5.5 | Anthropic API, model tầm trung |

---

## 3. Kết Quả Tổng Hợp — Hold-out Test (108 alerts)

![Precision / Recall / F1 toàn bộ cấu hình](figures/holdout_chart1_prf1.png)

![Xếp hạng F1 với % gain so với baseline](figures/holdout_chart2_f1_ranking.png)

| # | Cấu hình | Precision | Recall | **F1** | FP_Red | TP | FP | FN | TN |
|---|----------|-----------|--------|--------|--------|----|----|----|----|
| A | Slither raw *(baseline)* | 0.324 | 1.000 | 0.490 | 0.000 | 35 | 73 | 0 | 0 |
| B | Qwen-7B, single-shot | 0.394 | 0.743 | 0.515 | 0.452 | 26 | 40 | 9 | 33 |
| — | Qwen2.5-7B *(local GPU)* | 0.500 | 0.200 | 0.286 | 0.904 | 7 | 7 | 28 | 66 |
| C | Qwen-7B, prompt council | 0.447 | 0.971 | 0.613 | 0.425 | 34 | 42 | 1 | 31 |
| — | Qwen2.5-Coder-7B *(local GPU)* | 0.613 | 0.543 | 0.576 | 0.836 | 19 | 12 | 16 | 61 |
| — | Gemini Flash Lite *(prompt v1)* | 0.651 | 0.800 | 0.718 | 0.795 | 28 | 15 | 7 | 58 |
| — | Claude Sonnet 5.5 *(API)* | 0.711 | 0.771 | 0.740 | 0.849 | 27 | 11 | 8 | 62 |
| D | LoRA Expert R/A/C + prompt Judge | 0.718 | 0.800 | 0.757 | 0.849 | 28 | 11 | 7 | 62 |
| — | Claude Haiku 5.5 *(API)* | 0.757 | 0.800 | **0.778** | 0.877 | 28 | 9 | 7 | 64 |
| — | **Gemini Flash Lite** *(FP hints)* | **0.794** | 0.771 | **0.783** | **0.904** | 27 | 7 | 8 | 66 |
| **E** | **LoRA Expert R/A/C/J *(full council)* ⭐** | **0.838** | **0.886** | **0.861** | **0.918** | **31** | **6** | **4** | **67** |

> Config E đạt FP_Red = **91.8%** — chỉ còn 6/73 FP bị giữ lại.

---

## 4. Phân Tích Theo Họ Lỗi

![Heatmap F1 theo họ lỗi — Hold-out](figures/holdout_chart3_family_heatmap.png)

**Thống kê tập hold-out theo họ:**
- **Family R** (Reentrancy): 11 TP / 51 FP — FP chiếm 82%, thách thức nhất
- **Family A** (Access Control): 7 TP / 16 FP — FP chiếm 70%, ít alerts nhất
- **Family C** (Controlled Flow): 17 TP / 6 FP — FP chỉ 26%, dễ nhất

### 4.1 Family R — Reentrancy (62 alerts: 11 TP · 51 FP)

| Cấu hình | Precision | Recall | F1 | TP | FP | FN | TN |
|----------|-----------|--------|----|----|----|----|-----|
| Slither raw | 0.177 | 1.000 | 0.301 | 11 | 51 | 0 | 0 |
| Qwen2.5-7B (local) | 0.556 | 0.455 | 0.500 | 5 | 4 | 6 | 47 |
| Qwen2.5-Coder (local) | 0.778 | 0.636 | **0.700** | 7 | 2 | 4 | 49 |
| Config C | 0.294 | 0.909 | 0.444 | 10 | 24 | 1 | 27 |
| Gemini Flash v1 | 0.500 | 0.818 | 0.621 | 9 | 9 | 2 | 42 |
| Config D | 0.615 | 0.727 | 0.667 | 8 | 5 | 3 | 46 |
| **Claude Haiku 5.5** | 0.800 | 0.727 | **0.762** | 8 | 2 | 3 | 49 |
| **Gemini Flash FP hints** | **0.889** | 0.727 | **0.800** | 8 | 1 | 3 | 50 |
| **Claude Sonnet 5.5** | **0.889** | 0.727 | **0.800** | 8 | 1 | 3 | 50 |
| **Config E** | **0.900** | **0.818** | **0.857** | 9 | 1 | 2 | 50 |

> Family R khó nhất — tất cả model đều yếu hơn các họ khác. FP hints (`.send()` = 2300 gas) giúp Gemini Flash tăng Precision từ 0.500 → 0.889.

### 4.2 Family A — Access Control (23 alerts: 7 TP · 16 FP)

| Cấu hình | Precision | Recall | F1 | TP | FP | FN | TN |
|----------|-----------|--------|----|----|----|----|-----|
| Slither raw | 0.304 | 1.000 | 0.467 | 7 | 16 | 0 | 0 |
| Qwen2.5-7B (local) | 0.000 | 0.000 | 0.000 | 0 | 2 | 7 | 14 |
| Qwen2.5-Coder (local) | 0.333 | 0.571 | 0.421 | 4 | 8 | 3 | 8 |
| Gemini Flash v1 | **1.000** | 0.429 | 0.600 | 3 | 0 | 4 | 16 |
| **Gemini Flash FP hints** | **1.000** | 0.429 | **0.600** | 3 | 0 | 4 | 16 |
| Claude Haiku 5.5 | 0.600 | 0.429 | 0.500 | 3 | 2 | 4 | 14 |
| Config D | 0.750 | 0.429 | 0.545 | 3 | 1 | 4 | 15 |
| Claude Sonnet 5.5 | 0.375 | 0.429 | 0.400 | 3 | 5 | 4 | 11 |
| **Config E** | **1.000** | **0.714** | **0.833** | 5 | 0 | 2 | 16 |

> Family A có ít TP nhất (7). Config E là model duy nhất đạt F1=0.833 với Precision=1.000 (không báo nhầm). Tất cả API model đều có Recall thấp ở họ này.

### 4.3 Family C — Controlled Flow (23 alerts: 17 TP · 6 FP)

| Cấu hình | Precision | Recall | F1 | TP | FP | FN | TN |
|----------|-----------|--------|----|----|----|----|-----|
| Slither raw | 0.739 | 1.000 | 0.850 | 17 | 6 | 0 | 0 |
| Qwen2.5-7B (local) | 0.667 | 0.118 | 0.200 | 2 | 1 | 15 | 5 |
| Qwen2.5-Coder (local) | 0.800 | 0.471 | 0.593 | 8 | 2 | 9 | 4 |
| Gemini Flash v1 | 0.727 | 0.941 | 0.821 | 16 | 6 | 1 | 0 |
| Gemini Flash FP hints | 0.727 | 0.941 | 0.821 | 16 | 6 | 1 | 0 |
| **Claude Haiku 5.5** | 0.773 | **1.000** | **0.872** | 17 | 5 | 0 | 1 |
| Config D | 0.773 | **1.000** | **0.872** | 17 | 5 | 0 | 1 |
| Claude Sonnet 5.5 | 0.762 | 0.941 | 0.842 | 16 | 5 | 1 | 1 |
| Config E | 0.773 | **1.000** | **0.872** | 17 | 5 | 0 | 1 |

> Family C là dễ nhất — Slither đã Precision 0.739. Claude Haiku 5.5 đạt Recall=1.000 (không bỏ sót lỗi thật nào), ngang Config D và E.

---

## 5. Phân Tích Precision vs Recall Trade-off

![Precision vs Recall Trade-off](figures/holdout_chart4_pr_scatter.png)

Biểu đồ cho thấy các đường iso-F1 (đường nét đứt xám). Điểm lý tưởng là góc trên phải (P=1, R=1). Nhận xét:

- **Config E** (LoRA full) gần góc lý tưởng nhất — cân bằng tốt giữa P và R
- **Config A** (Slither raw) nằm trên trục R=1 — không lọc gì cả
- **Qwen2.5-7B local** nằm góc dưới trái — cả P và R đều thấp, không có giá trị thực tế
- **Nhóm API** (Gemini, Claude) tập trung quanh F1=0.75–0.80

---

## 6. Đóng Góp Của FP Hints (Ablation Study)

So sánh Gemini Flash Lite **không có** vs **có** FP_PATTERNS trên hold-out:

| | Gemini Flash Lite *(prompt v1)* | Gemini Flash Lite *(FP hints)* | Cải thiện |
|---|---|---|---|
| Precision | 0.651 | **0.794** | +21.9% |
| Recall | 0.800 | 0.771 | -3.6% |
| **F1** | 0.718 | **0.783** | **+9.1%** |
| FP còn lại | 15 | **7** | Giảm 53% |
| FP_Red | 0.795 | **0.904** | +13.7% |

> **Kết luận:** Chỉ bằng cải tiến prompt (thêm FP hints), Gemini Flash tăng F1 +9.1% và giảm FP thêm 53% — không tốn thêm chi phí API.

---

## 7. FP Còn Lại Sau Khi Lọc

![FP con lai sau loc — Hold-out](figures/holdout_chart5_fp_reduction.png)

| Cấu hình | FP còn lại | FP đã lọc | FP_Red |
|----------|-----------|-----------|--------|
| Config A (baseline) | 73 | 0 | 0.0% |
| Config B | 40 | 33 | 45.2% |
| Config C | 42 | 31 | 42.5% |
| Qwen2.5-Coder (local) | 12 | 61 | 83.6% |
| Gemini Flash v1 | 15 | 58 | 79.5% |
| Claude Sonnet 5.5 | 11 | 62 | 84.9% |
| Config D | 11 | 62 | 84.9% |
| Claude Haiku 5.5 | 9 | 64 | 87.7% |
| Gemini Flash FP hints | **7** | 66 | **90.4%** |
| Qwen2.5-7B (local) | 7 | 66 | 90.4% |
| **Config E** | **6** | **67** | **91.8%** |

> Qwen2.5-7B local cũng đạt FP_Red=90.4% nhưng do Recall quá thấp (0.200) — chỉ giữ được 7/35 lỗi thật, không có giá trị thực tế.

---

## 8. So Sánh Hai Hướng Nghiên Cứu Chính

| Tiêu chí | Council + LoRA (Config E) | FPShield API (Gemini Flash) |
|----------|--------------------------|------------------------------|
| **F1 (hold-out)** | **0.861** | 0.783 |
| **Precision** | **0.838** | 0.794 |
| **Recall** | **0.886** | 0.771 |
| FP còn lại | **6/73** | 7/73 |
| Phần cứng | GPU 10GB+ VRAM | Không cần GPU |
| Thời gian setup | ~2h train LoRA | ~5 phút |
| Chi phí mỗi lần chạy | Miễn phí (Kaggle GPU) | ~$0.01 |
| Khả năng giải thích | Không có CoT | ✅ Chain-of-Thought |
| Cập nhật model | Train lại | Đổi tên model |
| Chạy offline | ✅ | Cần internet |

---

## 9. Tiến Trình Cải Thiện F1 (Hold-out)

```
Qwen2.5-7B  (local GPU)       F1 = 0.286  ███░░░░░░░░░░░░░░░░░░░  (-42% vs baseline)
Config A    (Slither raw)     F1 = 0.490  █████░░░░░░░░░░░░░░░░░  [baseline]
Config B    (Qwen single)     F1 = 0.515  █████░░░░░░░░░░░░░░░░░  (+5%)
Qwen-Coder  (local GPU)       F1 = 0.576  ██████░░░░░░░░░░░░░░░░  (+18%)
Config C    (Qwen council)    F1 = 0.613  ██████░░░░░░░░░░░░░░░░  (+25%)
Gemini Flash  (prompt v1)     F1 = 0.718  ███████░░░░░░░░░░░░░░░  (+47%)
Claude Sonnet 5.5  (API)      F1 = 0.740  ████████░░░░░░░░░░░░░░  (+51%)
Config D    (LoRA partial)    F1 = 0.757  ████████░░░░░░░░░░░░░░  (+55%)
Claude Haiku 5.5   (API)      F1 = 0.778  ████████░░░░░░░░░░░░░░  (+59%)
Gemini Flash  (FP hints)      F1 = 0.783  ████████░░░░░░░░░░░░░░  (+60%)
Config E    (LoRA full) ⭐    F1 = 0.861  █████████░░░░░░░░░░░░░  (+76%)
```

---

## 10. Điểm Mạnh / Điểm Yếu Theo Họ Lỗi (Hold-out)

| Họ lỗi | Khó khăn chính | Model tốt nhất (FPShield) | Config E |
|--------|----------------|--------------------------|----------|
| **R** (Reentrancy) | 82% FP — Slither quá nhạy | Gemini/Claude Sonnet (F1=0.800) | **0.857** |
| **A** (Access Control) | Chỉ 7 TP thật, context phức tạp | Gemini Flash (P=1.000, F1=0.600) | **0.833** |
| **C** (Controlled Flow) | FP ít — Slither đã tốt | Claude Haiku (F1=0.872) | 0.872 |

---

## 11. Kết Luận

1. **Tất cả cấu hình có LLM đều cải thiện so với Slither raw** (trừ Qwen2.5-7B local — Recall quá thấp).

2. **Config E (LoRA full council) vẫn tốt nhất** — F1=0.861, vượt baseline +76%.

3. **FPShield với Gemini Flash Lite (FP hints) đạt F1=0.783** — tốt hơn Config D (LoRA partial, F1=0.757), không cần GPU, triển khai 5 phút, chi phí ~$0.01.

4. **FP hints tăng F1 +9.1%** chỉ từ cải tiến prompt (Gemini Flash v1 → v2).

5. **Claude Haiku 5.5 ≈ Gemini Flash** (F1=0.778 vs 0.783) với chi phí cao hơn 5× — Gemini Flash là lựa chọn cost-efficient nhất cho FPShield.

6. **Family A vẫn là thách thức** — tất cả API model Recall ≤ 0.429. Config E giải quyết tốt hơn nhờ fine-tune chuyên biệt (Precision=1.000, Recall=0.714).

---

## 12. Hướng Cải Thiện Tiếp Theo

| Hướng | Dự kiến | Độ khó |
|-------|---------|--------|
| Few-shot prompting cho Family A | +5-10% F1 trên A | Thấp |
| Ensemble FPShield + Config E vote | +3-5% F1 overall | Trung bình |
| Fine-tune Qwen-Coder với FPShield labels | Cải thiện offline | Trung bình |
| Config J: FPShield multi-round (self-debate) | Unknown | Cao |

---

*Đánh giá trên hold-out 34 file (seed=0, frac=0.3) · Nguồn: `data/labels/holdout_sources.json`*  
*Ngày tổng hợp: 2026-12-05*
