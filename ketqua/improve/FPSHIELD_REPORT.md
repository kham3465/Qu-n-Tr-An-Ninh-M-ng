# Báo cáo kết quả FPShield — Config I

**Ngày chạy:** 2026-12-05 01:22
**Provider:** anthropic
**Model:** claude-sonnet-5-5
**Dataset:** 343 alerts (labels_v1.jsonl) — R/A/C families

---

## 1. Kết quả tổng hợp

![So sánh tổng thể](comparison_chart.png)


| Cấu hình | Precision | Recall | **F1** | TP | FP | FN |
|---|---|---|---|---|---|---|
| Config A — Slither raw (keep tất cả) | 0.370 | 1.000 | **0.540** | 111 | 189 | 0 |
| Config B — Qwen-7B base, single-shot | 0.418 | 0.847 | **0.560** | 94 | 131 | 17 |
| Config C — Qwen-7B prompt-only council | 0.460 | 0.991 | **0.629** | 110 | 129 | 1 |
| Config D — LoRA R/A/C + prompt judge | 0.744 | 0.865 | **0.800** | 96 | 33 | 15 |
| Config E — LoRA R/A/C/J (full council) ⭐ | 0.890 | 0.874 | **0.882** | 97 | 12 | 14 |
| Config I — FPShield (anthropic/claude-sonnet-5-5) 🆕 | 0.722 | 0.865 | **0.787** | 96 | 37 | 15 |


### Nhận xét

⚠️ **Config E vẫn tốt hơn FPShield** (-10.8% F1) — fine-tune LoRA có giá trị.

- So với **Slither raw (Config A, F1=0.540)**: gain = **+45.7%** — LLM lọc FP hiệu quả rõ rệt
- Config I keep=159, drop=184 trên 343 alerts có scope

---

## 2. Phân tích theo họ lỗ

![Per-family](family_chart.png)


| Family | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| R | 0.718 | 0.778 | 0.747 | 28 | 11 | 8 |
| A | 0.375 | 0.643 | 0.474 | 9 | 15 | 5 |
| C | 0.843 | 0.967 | 0.901 | 59 | 11 | 2 |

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
| F1 | 0.882 | 0.787 |
| Giải thích được | Không (black box) | ✅ CoT — thấy lý luận |
| Cập nhật model | Train lại | Đổi tên model |
| Chạy offline | ✅ | ❌ Cần internet |

---

## 5. Ví dụ quyết định KEEP với Chain-of-Thought

#### Alert: `access_control_arbitrary_location_write_simple__controlled-a`
- **Quyết định:** KEEP
- **Lý do:** Unrestricted public functions let anyone change the array length (pop underflow), enabling arbitrary storage writes.
- **CoT (trích):**
  > This is the known SWC-124 arbitrary storage write contract. PushBonusCode is public with no access control, and PopBonusCode can underflow the array length (the require is always true), which lets anyone make the array length huge and then write to arbitrary storage slots via UpdateBonusCodeAt. The push itself only appends, but the alert covers the contract's length manipulation, which is exploita

#### Alert: `access_control_FibonacciBalance__arbitrary-send-eth_0`
- **Quyết định:** KEEP
- **Lý do:** Although the recipient is msg.sender, the payout amount is attacker-manipulable through the unprotected delegatecall/storage collision, which allows draining the contract.
- **CoT (trích):**
  > The recipient is msg.sender, which normally matches a withdrawal-pattern false positive. However, the amount calculatedFibNumber * 1 ether is set via delegatecall to a library with storage collision, and the fallback lets anyone call library functions to manipulate state. There is no balance accounting or access control, so the amount is attacker-controlled and unbounded, and any caller can drain 

#### Alert: `access_control_FibonacciBalance__controlled-delegatecall_1`
- **Quyết định:** KEEP
- **Lý do:** Unrestricted delegatecall with user-controlled calldata lets anyone overwrite the library address through the storage collision and take over the contract.
- **CoT (trích):**
  > The fallback delegatecalls to fibonacciLibrary with arbitrary msg.data from any caller and no access control. Anyone can call setStart via the fallback, overwriting storage slot 0 (the fibonacciLibrary address) because of the storage layout collision, which leads to arbitrary code execution. The known false-positive patterns do not apply, since the calldata is user-controlled.


---

## 6. Kết luận

Fine-tune chuyên biệt trên domain smart contract vẫn mang lại lợi thế so với zero-shot prompting. Tuy nhiên FPShield vẫn vượt xa Slither raw (Config A), chứng minh LLM có khả năng lọc FP hiệu quả. Hướng cải thiện: thêm few-shot examples trong prompt, dùng model mạnh hơn (claude-sonnet-5-5 → gemini-1.5-pro).

### Hướng cải thiện tiếp theo

1. **Few-shot prompting**: thêm 2–3 ví dụ labeled vào prompt → tăng Precision
2. **Model mạnh hơn**: thử `gemini-1.5-pro` hoặc `gpt-4o` thay vì flash/mini
3. **Kết hợp**: dùng FPShield để sinh silver labels cho domain mới, sau đó fine-tune
4. **Config J** (đề xuất tương lai): FPShield multi-round — LLM tự debate hai lượt

---

_File này sinh tự động bởi `scripts/run_fpshield_full.py`_
