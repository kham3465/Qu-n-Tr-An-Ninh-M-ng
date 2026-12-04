# Báo cáo chi tiết 2 hướng mở rộng: Few-shot 7B (F/FB) và LoRA đa họ (H/Hd)

Nhóm 19 — Quản trị An ninh mạng, Đại học Bách khoa Hà Nội  
Tác giả: Nguyễn Gia Khảm, Nguyễn Thị Diễm Anh, Đàm Đức Mạnh  
Ngày: 04/12/2026

**Phạm vi.** Bài toán gốc: phân xử alert Slither (keep/drop) bằng hội đồng 4 vai R/A/C + Judge, mỗi vai là QLoRA trên Qwen2.5-Coder-7B-Instruct (4-bit NF4, r=16), train/eval trên T4, tắt AMP. Hai hướng mở rộng được chọn (trong 4 hướng đề xuất):

1. **Một LoRA đa họ (M)** thay cho ba LoRA chuyên gia riêng (R/A/C), điều kiện theo họ qua prompt — cấu hình **H** (so với E) và **Hd** (so với D/F).
2. **Few-shot cho nền 7B** (k ví dụ mẫu trong ngữ cảnh) để tách đóng góp của LoRA khỏi ví dụ — cấu hình **F** (hội đồng prompt-only + demo, so với C) và **FB** (một prompt + demo, so với B).

Hai hướng còn lại (bộ phân loại không-LLM; triage bằng LLM qua API kiểu FPShield) **không được triển khai** trong đợt này.

**Nguyên tắc báo cáo:** mọi số liệu dưới đây đều đo thật từ `pred_*.jsonl` bằng `scripts/score_preds.py`. Không bịa F1, không nhận SOTA, không nhận zero miss. F1 chính luôn là hold-out (34 file, 108 alert keep/drop); full-set (300 keep/drop) chỉ tham khảo.

---

## 1. Thiết lập chung

| Hạng mục | Giá trị |
|---|---|
| Gold | `data/labels/labels_v1.jsonl`: 343 alert / 112 file (111 keep, 189 drop, 43 unknown) |
| Hold-out | 34 file / 108 alert keep-drop (seed 0, file-level) |
| Model nền | Qwen/Qwen2.5-Coder-7B-Instruct, 4-bit NF4, nhiệt độ 0 |
| Phần cứng | GPU T4 (Kaggle), 1 session tại một thời điểm |
| Metric | `score_aligned` theo vàng; thiếu pred = drop + `n_missing`; `parse_fail` tách riêng; CI 95% bootstrap |
| Trần prompt few-shot | 4608 token; vượt thì giảm demo ở cuối (mỗi lần 2 demo) thay vì cắt system prompt; đếm vào `n_shot_reduced_prompts` |

Cấu hình tham chiếu (đã có từ trước):

| Config | Hold-out F1 | Full F1 |
|---|---:|---:|
| A (Slither raw, keep hết) | 0,490 | 0,540 |
| B (7B một prompt) | 0,515 | 0,560 |
| C (4 vai prompt-only) | 0,613 | 0,629 |
| D (3 LoRA + Judge chưa học) | 0,757 | 0,800 |
| E (3 LoRA + Judge đã học) | 0,861 | 0,882 |
| E_noR (E tắt chuyên gia R) | 0,831 | 0,786 |

---

## 2. Hướng 2 — Few-shot cho nền 7B (F, FB)

### 2.1. Thiết kế

- **k = 4 demo/họ** (mặc định), lấy từ `labels_v1.jsonl` trừ các file hold-out, cân bằng keep/drop, luân phiên, seed cố định. Demo có cùng định dạng đáp án SFT.
- Demo được chèn thành **turn chat thật** qua tham số `shots`, không nối chuỗi thô vào prompt.
- **Không bao giờ dùng chính alert đang chấm** (`exclude_id`): khi eval full-set, alert đó bị loại khỏi bank.
- Trần đầu vào **4608 token** (đã đo thực tế: prompt k=4 dài 3,3–6,5k token). Trần 3072 cắt mất system prompt/demo đầu; 6144 gây OOM trên T4 tại `smart_billions.sol` (6,5k token). Khi còn vượt, hệ thống **bỏ bớt demo ở cuối** và ghi vào `n_shot_reduced_prompts` trong report.

### 2.2. Cấu hình

- **FB** = B + 4 demo (một prompt, không chia vai). Trả lời câu: demo có tự nó nâng được LLM đơn?
- **F** = C + 4 demo cho mỗi chuyên gia, Judge chưa học. Trả lời câu: demo có thay được LoRA trong hội đồng?

Chạy: `python scripts/kaggle_eval.py --configs F,FB --shots 4`. Không cần adapter.

### 2.3. Kết quả đo thật (Kaggle T4, cap 4608)

| Config | Set | P | R | F1 | CI 95% | TP/FP/FN | invent | parse_fail |
|---|---|---:|---:|---:|---|---:|---:|---:|
| F | hold-out | 0,698 | 0,857 | **0,769** | [0,657–0,860] | 30/13/5 | 34 | 0 |
| F | full | 0,621 | 0,946 | 0,750 | [0,690–0,802] | 105/64/6 | — | 0 |
| FB | hold-out | 0,788 | 0,743 | **0,765** | [0,646–0,864] | 26/7/9 | 0 | 0 |
| FB | full | 0,734 | 0,820 | 0,774 | [0,705–0,828] | 91/33/20 | — | 0 |

Cụ thể (giữ số chính xác):

- **F hold-out**: P = 0,6977, R = 0,8571, F1 = 0,7692, CI [0,6571–0,8602], TP 30 / FP 13 / FN 5, `invented_count = 34`, `parse_fail = 0`, `n_truncated = 0`, `n_shot_reduced = 4`.
- **F full**: P = 0,6213, R = 0,9459, F1 = 0,7500, CI [0,6899–0,8015], TP 105 / FP 64 / FN 6.
- **FB hold-out**: P = 0,7879, R = 0,7429, F1 = 0,7647, CI [0,6462–0,8642], TP 26 / FP 7 / FN 9, `invented_count = 0`, `parse_fail = 0`, `n_shot_reduced = 3`.
- **FB full**: P = 0,7339, R = 0,8198, F1 = 0,7745, CI [0,7053–0,8284], TP 91 / FP 33 / FN 20.

### 2.4. Phân tích

- **So với mốc (hold-out)**: F (0,769) và FB (0,765) đều vượt xa B (0,515) và C (0,613). Mỗi 4 ví dụ mẫu cho gần như toàn bộ lợi ích của chia vai + demo mà **không cần học LoRA**.
- **So với E (0,861)**: cả F/FB vẫn thấp hơn rõ rệt. Kết luận: ví dụ trong ngữ cảnh không thay được LoRA đã học — LoRA vẫn cần khi muốn F1 tối đa.
- **F vs FB**: trên hold-out gần bằng nhau (0,769 vs 0,765, CI giao đậm). Chia vai prompt-only + demo không hơn một prompt + demo khi đã có demo tốt. Trên full-set FB (0,774) nhỉnh hơn F (0,750) — phù hợp với việc F có `invented = 34` vì Judge chưa học của hội đồng bịa thêm finding, trong khi FB một prompt không bịa.
- **Giới hạn demo**: F có 4 alert và FB có 3 alert phải giảm số demo do prompt vượt trần 4608 token; tập trung ở `smart_billions.sol`/`blackjack.sol`, **không thuộc hold-out**. Loại hai file đó, full thay đổi nhưng hold-out không đổi (F full-excl ≈ 0,781, FB full-excl ≈ 0,805 theo phép kiểm độ nhạy đã chạy). `n_truncated_prompts = 0` cả hai — không có prompt nào bị cắt mất đầu.

### 2.5. Hạn chế của few-shot

- Prompt dài, tốn KV cache; trần hội đồng k=4 không vừa mọi file.
- Số demo tối đa bị chặn bởi trần token, không tăng theo ý muốn.
- Ví dụ mẫu lấy từ cùng Curated — phân bố hẹp; không chứng minh được trên tập ngoài Curated.

---

## 3. Hướng 1 — Một LoRA đa họ (H, Hd)

### 3.1. Thiết kế

- **Dữ liệu SFT M**: hợp (shuffled) của R/A/C SFT = **7147 mẫu** (R 1785, A 4380, C 982). File `adapters/_sft/sft_M.jsonl` được dựng lúc chạy, có tùy chọn `--mf-cap`.
- **Điều kiện theo họ qua prompt**: cùng một adapter M, họ chỉ vào qua system prompt (`expert_system(family)`). Không có adapter riêng cho từng họ.
- **Hd** = M + Judge chưa học → so với D (3 LoRA + Judge chưa học): tách đóng góp của cấu trúc adapter khỏi Judge.
- **H** = M + Judge đã học (J) → so với E: kiểm tra xem Judge học cho hội đồng cũ có chuyển được sang chuyên gia M.

### 3.2. Đào tạo M (Kaggle T4)

- Notebook `kaggle_train_mf.ipynb`, `SLATRIAGE_SAVE_STEPS=100`, checkpoint mỗi 100 bước.
- SEG: 6433 mẫu train, 714 mẫu eval; **1610 bước**, ~21–22 giây/bước → ~9 giờ.
- Adapter M ≈ 21 MB, đóng thành `slatriage_adapters_M.zip`, upload dataset `khamng/slatriage-adapters-v2` (cùng `slatriage_adapters.zip` chứa R/A/C/J).
- Eval: `python scripts/kaggle_eval.py --configs H,Hd`. `_ensure_adapter_m` tự tìm M trong `/kaggle/input` hoặc `slatriage_adapters_M.zip` và copy vào `work/adapters_all` khi cần.

### 3.3. Kết quả đo thật

| Config | Set | P | R | F1 | CI 95% | TP/FP/FN | invent | parse_fail |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Hd | hold-out | 0,765 | 0,743 | **0,754** | [0,623–0,851] | 26/8/9 | 45 | 0 |
| Hd | full | 0,795 | 0,874 | 0,833 | [0,780–0,884] | 97/25/14 | — | 3 (full) |
| H | hold-out | 0,394 | 0,743 | **0,515** | [0,396–0,631] | 26/40/9 | 0 | 0 |
| H | full | 0,418 | 0,847 | 0,560 | [0,495–0,621] | 94/131/17 | — | 0 |

Cụ thể:

- **Hd hold-out**: P = 0,7647, R = 0,7429, F1 = 0,7536, CI [0,6230–0,8506], TP 26 / FP 8 / FN 9, `invented_count = 45`, `n_truncated_prompts = 3`.
- **Hd full**: P = 0,7951, R = 0,8739, F1 = 0,8326, CI [0,7800–0,8841], TP 97 / FP 25 / FN 14, `parse_fail = 3` toàn tập (hold-out 0).
- **H hold-out**: P = 0,3939, R = 0,7429, F1 = 0,5149, CI [0,3958–0,6306], TP 26 / FP 40 / FN 9, `invented_count = 0`, `parse_fail = 0`, `n_truncated_prompts = 3`.
- **H full**: P = 0,4178, R = 0,8468, F1 = 0,5595, CI [0,4952–0,6207], TP 94 / FP 131 / FN 17.

### 3.4. Phân tích

- **Hd ≈ D**: hold-out 0,754 (CI [0,62–0,85]) so với D 0,757 (CI [0,64–0,85]) — không khác biệt đo được; full 0,833 > 0,800 của D. **Một adapter đa họ không tệ hơn ba adapter riêng** trên phép đo này. Giảm 3/4 số adapter cần lưu và train, đơn giản hóa vận hành, không mất F1 đo được. FP hold-out của Hd là 8 (D là 11), FN cùng 9 — cấu trúc M không làm lệch hướng quyết định.
- **H ≪ E**: 0,515 (hold-out) so với 0,861 của E. P tụt xuống 0,394, FP = 40 (D là 11): Judge đã học **giữ quá nhiều alert** khi chuyên gia là M. Nó không bịa thêm (`invented = 0`) nhưng cũng không lọc FP — nó học thói quen "đồng ý với chuyên gia cũ".
- **Nguyên nhân (đọc từ cơ chế, không suy đoán ngoài phạm vi):** Judge J được SFT trên đầu ra của hội đồng **ba LoRA riêng** (R/A/C chuyên biệt). Khi chuyên gia đổi thành một adapter đa họ điều kiện bằng prompt, phân bố quyết định chuyên gia khác đi, Judge giữ theo quán tính cũ. Judge và kiến trúc chuyên gia phải học cùng nhau — đây là bằng chứng phủ định cho việc tái dùng Judge chéo kiến trúc, không phải lỗi pipeline (H: `parse_fail = 0`, đủ 343/343 preds, 112/112 sources).
- **Truncation**: cả H/Hd đều `n_truncated_prompts = 3`, tập trung ở `smart_billions.sol` (3682 token > trần 2048 của pipeline zero-shot). File đó không thuộc hold-out — giả thuyết ảnh hưởng chỉ full-set, cần chạy lại dạng không-truncate để khẳng định (không nằm trong đợt này).

### 3.5. Hạn chế của LoRA đa họ

- Một adapter phải gánh 3 họ — có thể mất tính chuyên biệt mà F1 tổng không lộ; hold-out A/C mỗi họ chỉ 23 alert nên không đo được theo họ.
- Học M ~9 giờ trên T4 cho một adapter; tiết kiệm chỉ ở số adapter, không ở thời gian train.
- Kết luận Judge chỉ có giá trị trên Curated 108 alert hold-out; chưa kiểm trên tập ngoài.

---

## 4. Tổng hợp hai hướng

| Hướng | Đóng góp đo được | Không đo được / lưu ý |
|---|---|---|
| Few-shot (F/FB) | Nâng B 0,515 → ~0,766 không cần train; thay prompt hội đồng + demo đạt 0,769 | Không thay LoRA; tốn token, bị trần 4608 |
| LoRA đa họ (Hd) | Một adapter ≈ ba adapter (0,754 ≈ 0,757) | Tiết kiệm adapter, không tiết kiệm giờ train |
| Judge chéo (H) | — | Phủ định: 0,515 ≪ 0,861; Judge phải học cùng chuyên gia |

Không có cấu hình nào vượt E (0,861). Hai hướng trả được câu hỏi khoa học của chúng: (2) demo không thay LoRA; (1) đa họ không mất F1 nhưng Judge cũ không chuyển được.

---

## 5. Tái lập

```bash
# Few-shot (không cần adapter)
python scripts/kaggle_eval.py --configs F,FB --shots 4

# LoRA đa họ (cần dataset slatriage-adapters-v2 chứa R/A/C/J và M)
python scripts/kaggle_eval.py --configs H,Hd

# chấm điểm (chỉ in, không ghi file)
python scripts/score_preds.py reports/pred_F.jsonl reports/pred_FB.jsonl
python scripts/score_preds.py reports/pred_H.jsonl reports/pred_Hd.jsonl
```

- Pred/report: `slatriage/reports/pred_{F,FB,H,Hd}.jsonl` (+ `*.report.json` mang `n_truncated_prompts`, `n_shot_reduced_prompts`, `invented_count`).
- Adapter: Drive `slatriage_adapters.zip` (R/A/C/J), `slatriage_adapters_M.zip` (M); dataset Kaggle `khamng/slatriage-adapters-v2`.
- Số liệu đã đưa vào `Report_Quản_trị_An_Ninh_Mạng/DoAn.tex` (Bảng hold-out, Bảng toàn tập, §Quy gain theo thang) và `slatriage/docs/SlaTriage_Bao_Khoa_Hoc.md`.

## 6. Việc còn lại ngoài 2 hướng (không nằm trong báo cáo này)

- Ô C (đã chạy xong trên Kaggle T4 sau fix bug PEFT `disable_adapter()` → `disable_adapter_layers()`, lưu `reports/pred_D_fixed.jsonl` và `reports/pred_E_noR_fixed.jsonl`):
  - `D_fixed`: hold-out F1 **0,779** (P 0,714 / R 0,857, TP/FP/FN 30/12/5, CI [0,667–0,868]), full **0,847** (105/32/6), `invented_count=54`, `parse_fail=0`, `n_truncated_prompts=3` (so với D cũ 0,757 / 0,800: +0,022 / +0,047).
  - `E_noR_fixed`: hold-out F1 **0,674** (P 0,533 / R 0,914, TP/FP/FN 32/28/3, CI [0,560–0,771]), full **0,667** (105/99/6), `invented_count=51`, `parse_fail=0`, `n_truncated_prompts=3` (so với E_noR cũ 0,831 / 0,786: −0,157 / −0,119; đóng góp của chuyên gia họ R trong E=0,861 lớn hơn nhiều so với số cũ).
- Ghi chú `n_shot_reduced_prompts` (F=4, FB=3) đã nằm trong bảng phụ lục; chi tiết file dài ở §2.4.
