# Báo cáo kết quả FPShield — Config I

**Ngày chạy:** 2026-12-05 00:53
**Provider:** anthropic
**Model:** claude-haiku-5-5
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
| Config I — FPShield (anthropic/claude-haiku-5-5) 🆕 | 0.736 | 0.856 | **0.792** | 95 | 34 | 16 |


### Nhận xét

⚠️ **Config E vẫn tốt hơn FPShield** (-10.2% F1) — fine-tune LoRA có giá trị.

- So với **Slither raw (Config A, F1=0.540)**: gain = **+46.6%** — LLM lọc FP hiệu quả rõ rệt
- Config I keep=154, drop=189 trên 343 alerts có scope

---

## 2. Phân tích theo họ lỗ

![Per-family](family_chart.png)


| Family | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| R | 0.651 | 0.778 | 0.709 | 28 | 15 | 8 |
| A | 0.438 | 0.500 | 0.467 | 7 | 9 | 7 |
| C | 0.857 | 0.984 | 0.916 | 60 | 10 | 1 |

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
| F1 | 0.882 | 0.792 |
| Giải thích được | Không (black box) | ✅ CoT — thấy lý luận |
| Cập nhật model | Train lại | Đổi tên model |
| Chạy offline | ✅ | ❌ Cần internet |

---

## 5. Ví dụ quyết định KEEP với Chain-of-Thought

#### Alert: `access_control_arbitrary_location_write_simple__controlled-a`
- **Quyết định:** KEEP
- **Lý do:** Anyone can call the unrestricted public PushBonusCode to control array length, and the unrestricted pop enables underflow, so the alert reflects a genuine access-control weakness.
- **CoT (trích):**
  > PushBonusCode(uint c) is public with no access check, so any caller can grow bonusCodes by arbitrary amounts, and PopBonusCode is likewise unrestricted and can underflow the length. The known false-positive patterns (onlyOwner gating, bounded length) do not apply, even though the file looks like a benchmark. The missing access control on a length-mutating array is a real issue.

#### Alert: `access_control_FibonacciBalance__arbitrary-send-eth_0`
- **Quyết định:** KEEP
- **Lý do:** The ETH amount is controllable by an attacker via the fallback's unprotected delegatecall into the library, which can corrupt storage, so the transfer is not a safe bounded withdrawal.
- **CoT (trích):**
  > The recipient is msg.sender, so the withdrawal-pattern false-positive exemption looks applicable at first. However, calculatedFibNumber is set by a delegatecall to fibonacciLibrary, and the public fallback exposes delegatecall into that library, so an attacker can overwrite storage (including fibonacciLibrary and calculatedFibNumber) and control the sent amount. The amount is therefore attacker-in

#### Alert: `access_control_FibonacciBalance__controlled-delegatecall_1`
- **Quyết định:** KEEP
- **Lý do:** The fallback delegatecalls user-supplied calldata into a non-constant library address, letting attackers execute library code in the contract's storage context and overwrite critical state.
- **CoT (trích):**
  > The fallback forwards arbitrary msg.data via delegatecall to fibonacciLibrary, a storage variable set at construction rather than a hardcoded constant. Because any caller can invoke library functions in the contract's own storage context, a library function such as setStart can overwrite the fibonacciLibrary slot, which is the known exploit path. This is not one of the listed false-positive patter


---

## 6. Kết luận

Fine-tune chuyên biệt trên domain smart contract vẫn mang lại lợi thế so với zero-shot prompting. Tuy nhiên FPShield vẫn vượt xa Slither raw (Config A), chứng minh LLM có khả năng lọc FP hiệu quả. Hướng cải thiện: thêm few-shot examples trong prompt, dùng model mạnh hơn (claude-haiku-5-5 → gemini-1.5-pro).

### Hướng cải thiện tiếp theo

1. **Few-shot prompting**: thêm 2–3 ví dụ labeled vào prompt → tăng Precision
2. **Model mạnh hơn**: thử `gemini-1.5-pro` hoặc `gpt-4o` thay vì flash/mini
3. **Kết hợp**: dùng FPShield để sinh silver labels cho domain mới, sau đó fine-tune
4. **Config J** (đề xuất tương lai): FPShield multi-round — LLM tự debate hai lượt

---

_File này sinh tự động bởi `scripts/run_fpshield_full.py`_
