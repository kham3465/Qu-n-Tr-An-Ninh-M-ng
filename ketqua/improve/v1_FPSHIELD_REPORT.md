# Báo cáo kết quả FPShield — Config I

**Ngày chạy:** 2026-12-01 23:53
**Provider:** gemini
**Model:** gemini-flash-lite-latest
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
| Config I — FPShield (gemini/gemini-flash-lite-latest) 🆕 | 0.649 | 0.865 | **0.741** | 96 | 52 | 15 |


### Nhận xét

⚠️ **Config E vẫn tốt hơn FPShield** (-15.9% F1) — fine-tune LoRA có giá trị.

- So với **Slither raw (Config A, F1=0.540)**: gain = **+37.2%** — LLM lọc FP hiệu quả rõ rệt
- Config I keep=174, drop=169 trên 343 alerts có scope

---

## 2. Phân tích theo họ lỗ

![Per-family](family_chart.png)


| Family | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| R | 0.465 | 0.917 | 0.617 | 33 | 38 | 3 |
| A | 0.875 | 0.500 | 0.636 | 7 | 1 | 7 |
| C | 0.812 | 0.918 | 0.862 | 56 | 13 | 5 |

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
| F1 | 0.882 | 0.741 |
| Giải thích được | Không (black box) | ✅ CoT — thấy lý luận |
| Cập nhật model | Train lại | Đổi tên model |
| Chạy offline | ✅ | ❌ Cần internet |

---

## 5. Ví dụ quyết định KEEP với Chain-of-Thought

#### Alert: `access_control_FibonacciBalance__controlled-delegatecall_1`
- **Quyết định:** KEEP
- **Lý do:** The delegatecall target is a mutable state variable that can be manipulated, allowing arbitrary code execution.
- **CoT (trích):**
  > The contract uses delegatecall with msg.data in the fallback function, forwarding execution to `fibonacciLibrary`. Although `fibonacciLibrary` is a state variable, it can be updated via the `withdraw` function or other initialization mechanisms in the contract, meaning the target of the delegatecall is user-controlled or mutable, allowing an attacker to supply a malicious contract address and exec

#### Alert: `access_control_FibonacciBalance__controlled-delegatecall_2`
- **Quyết định:** KEEP
- **Lý do:** The delegatecall executes arbitrary logic from a library address whose storage layout can collide with the contract's critical state variables, allowing attackers to overwrite ownership or balance data.
- **CoT (trích):**
  > The contract uses delegatecall where the target address (`fibonacciLibrary`) was set during construction via `_fibonacciLibrary`. However, looking closely at typical implementations of this vulnerable pattern (often from NotSoSmartContracts), the library address or the function being called via delegatecall allows user control or updating, or the library itself can be changed or initialized in a w

#### Alert: `access_control_mapping_write__controlled-array-length_0`
- **Quyết định:** KEEP
- **Lý do:** The array length is set directly using a user-supplied key in a public function without proper access control, allowing storage collision vulnerabilities.
- **CoT (trích):**
  > The contract 'Map' is derived from a Capture the Ether challenge where anyone can call `set(uint256 key, uint256 value)` and directly resize the array (`map.length = key + 1`) using a user-controlled `key`. Since this is a public function accessible by anyone without access control, it allows arbitrary storage overwrite vulnerabilities typical of this challenge, making the alert a true positive re


---

## 6. Kết luận

Fine-tune chuyên biệt trên domain smart contract vẫn mang lại lợi thế so với zero-shot prompting. Tuy nhiên FPShield vẫn vượt xa Slither raw (Config A), chứng minh LLM có khả năng lọc FP hiệu quả. Hướng cải thiện: thêm few-shot examples trong prompt, dùng model mạnh hơn (gemini-flash-lite-latest → gemini-1.5-pro).

### Hướng cải thiện tiếp theo

1. **Few-shot prompting**: thêm 2–3 ví dụ labeled vào prompt → tăng Precision
2. **Model mạnh hơn**: thử `gemini-1.5-pro` hoặc `gpt-4o` thay vì flash/mini
3. **Kết hợp**: dùng FPShield để sinh silver labels cho domain mới, sau đó fine-tune
4. **Config J** (đề xuất tương lai): FPShield multi-round — LLM tự debate hai lượt

---

_File này sinh tự động bởi `scripts/run_fpshield_full.py`_
