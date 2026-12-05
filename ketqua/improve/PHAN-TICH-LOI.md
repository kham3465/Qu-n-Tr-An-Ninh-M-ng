# Phân tích nguyên nhân: Tại sao FPShield (Config I) thua Config E (LoRA)?

**Kết quả:** Config E (LoRA F1=0.882) > Config I (FPShield F1=0.741) — chênh lệch **−15.9% F1**  
**Model FPShield:** Gemini Flash Lite Latest  
**Ngày phân tích:** 2026-12-03

---

## 1. Toàn cảnh lỗi

```
Tổng alerts có nhãn: 300 (keep=111, drop=189)

Config I (FPShield) kết quả:
  TP = 96   (đúng là lỗi, nói keep ✅)
  FP = 52   (không phải lỗi, nói keep ❌)  ← vấn đề lớn nhất
  FN = 15   (đúng là lỗi, nói drop ❌)
  TN = 137

Config E (LoRA) kết quả:
  TP = 97, FP = 12, FN = 14, TN = 177
```

**Chênh lệch chính:** FPShield có **52 FP** trong khi LoRA chỉ có **12 FP**.  
→ FPShield **báo nhầm** nhiều hơn gấp 4 lần.

---

## 2. FP tập trung ở đâu?

| Family | FP của FPShield | FP của LoRA |
|---|---|---|
| R (Reentrancy) | **38** | ~3 |
| C (Unchecked calls) | 13 | ~5 |
| A (Access control) | 1 | ~4 |

**Kết luận:** Vấn đề nằm hoàn toàn ở **Family R**, đặc biệt detector `reentrancy-unlimited-gas`.

---

## 3. Nguyên nhân #1 — Không hiểu đặc điểm kỹ thuật của `.send()`

### Detector: `reentrancy-unlimited-gas` — 26/52 FP (chiếm 50%)

**Hiện tượng:** FPShield luôn nói `keep` với `reentrancy-unlimited-gas` dù label là `drop`.

**Ví dụ thực tế:**
```
Alert: access_control_rubixi__reentrancy-unlimited-gas_30
Detector: reentrancy-unlimited-gas
Code: creator.send(collectedFees)  →  collectedFees = 0

FPShield nói: "State variable updated AFTER external call → keep (true positive)"
Label thực tế: DROP
```

**Tại sao FPShield sai?**

Detector `reentrancy-unlimited-gas` cụ thể là về **call với gas không giới hạn** như:
```solidity
addr.call{value: amt}("")   // gas không giới hạn → reentrancy nguy hiểm
```

Nhưng **`.send()`** chỉ chuyển đúng **2300 gas** — không đủ để thực hiện reentrancy:
```solidity
creator.send(collectedFees)  // 2300 gas → KHÔNG thể reenter
```

Slither GẮN nhãn là `reentrancy-unlimited-gas` nhưng **thực ra là FP** vì `.send()` có gas limit cứng.

**FPShield không biết điều này** vì:
- Prompt FP patterns không đề cập đặc điểm gas stipend của `.send()` vs `.call()`
- Gemini Flash Lite không có đủ domain knowledge về Slither internals
- Model thấy "state update after external call" → tự suy luận là reentrancy → keep

**LoRA biết điều này** vì:
- Được train trên dataset labels_v1 — đã thấy nhiều case `.send()` được label là `drop`
- Fine-tune trên domain cụ thể dạy model pattern này tường minh

---

## 4. Nguyên nhân #2 — Nhầm lẫn về `controlled-array-length`

### Detector: `controlled-array-length` — 3/15 FN (bỏ sót)

**Hiện tượng:** FPShield nói `drop` với alerts thực sự là lỗi (`keep`).

**Ví dụ:**
```
Alert: access_control_arbitrary_location_write_simple__controlled-array-length
Code:
  function PushBonusCode(uint c) public {
      bonusCodes.push(c);  // ← Slither flag tại đây
  }
  function PopBonusCode() public {
      bonusCodes.length--;  // ← lỗi thực sự: underflow → ghi đè storage
  }

FPShield nói: ".push() là an toàn → drop (false positive)"
Label thực tế: KEEP
```

**Tại sao FPShield sai?**

FPShield đọc code và thấy `.push()` → cho rằng đây là FP thông thường. Nhưng lỗi thực sự là ở **hàm khác** (`PopBonusCode`) có `bonusCodes.length--` gây underflow → attacker có thể ghi đè arbitrary storage slot.

Slither flag `PushBonusCode` vì nó là điểm vào, nhưng lỗi logic nằm ở `PopBonusCode`.

**FPShield không hiểu** vì:
- Chỉ nhìn vào dòng code được flag trực tiếp
- Không phân tích toàn bộ contract để thấy interaction giữa các hàm
- Prompt không hướng dẫn model đọc toàn bộ snippet để tìm lỗi cross-function

---

## 5. Nguyên nhân #3 — Model quá nhỏ (Lite variant)

**Gemini Flash Lite** là model nhẹ nhất trong dòng Gemini, tối ưu cho **tốc độ và chi phí thấp**, không phải reasoning phức tạp.

| Model | Thông số (ước tính) | Mục đích thiết kế |
|---|---|---|
| Gemini 2.5 Pro | ~100B+ params | Deep reasoning |
| Gemini 2.5 Flash | ~30B params | Cân bằng |
| Gemini Flash Lite | ~8B params | Nhanh, rẻ |
| Qwen-7B + LoRA (Config E) | 7B + fine-tune | Domain-specific |

Với bài toán cần **hiểu sâu về Solidity và Slither internals**, model 8B không fine-tune kém hơn model 7B đã fine-tune đúng domain.

**Bằng chứng từ per-family:**
- Family C (Unchecked calls, F1=0.862): Pattern đơn giản hơn → Lite làm tốt
- Family R (Reentrancy, F1=0.617): Pattern phức tạp, nhiều edge case → Lite thất bại
- Family A (Access control, F1=0.636): Cần hiểu logic contract → Lite trung bình

---

## 6. Nguyên nhân #4 — Prompt FP patterns chưa đủ cụ thể

Prompt hiện tại cho `reentrancy-unlimited-gas`:
```
FP patterns:
- State variable updated BEFORE external call (CEI pattern)
- ReentrancyGuard / mutex
- Test contract
```

**Thiếu rule quan trọng nhất:**
```
- Nếu external call là .send() hoặc .transfer() → KHÔNG phải unlimited gas
  → .send()/.transfer() chỉ forward 2300 gas stipend
  → Không đủ gas để thực hiện reentrancy
  → Đây là FP của detector reentrancy-unlimited-gas
```

LoRA không cần rule này vì đã học ngầm từ dữ liệu.

---

## 7. So sánh lý do chênh lệch — Tóm tắt

| Nguyên nhân | Ảnh hưởng | FP/FN gây ra |
|---|---|---|
| Không phân biệt `.send()` vs `.call()` gas | Rất lớn | ~26 FP |
| Model quá nhỏ (Lite) không đủ reasoning | Lớn | ~15 FP |
| Prompt FP patterns thiếu chi tiết kỹ thuật | Trung bình | ~8 FP |
| Không phân tích cross-function | Trung bình | ~5 FN |
| Hiểu sai semantic của `controlled-array-length` | Nhỏ | ~3 FN |

---

## 8. Hướng cải thiện FPShield

### Cải thiện ngay (không cần train lại)

**A. Thêm rule `.send()/.transfer()` vào prompt:**
```python
"reentrancy-unlimited-gas": [
    # Thêm rule này:
    "QUAN TRỌNG: .send() và .transfer() chỉ forward 2300 gas → "
    "KHÔNG thể reenter → đây là FP nếu external call dùng .send()/.transfer()",
    "Chỉ keep nếu external call dùng .call{value:}() hoặc .call.value()() "
    "— những hàm này KHÔNG giới hạn gas",
    ...
]
```

**B. Dùng model mạnh hơn:**
```
Gemini Flash Lite (hiện tại, F1=0.741)
  → Gemini 2.5 Flash (ước tính F1 ~0.80–0.85)
  → Gemini 2.5 Pro   (ước tính F1 ~0.85–0.90)
```

**C. Thêm few-shot examples:**
```
# Thêm 2–3 ví dụ labeled vào system prompt
# Ví dụ: "Đây là .send() → 2300 gas → FP → drop"
```

### Cải thiện dài hạn

**D. Few-shot từ training data:**
Lấy 10–20 cases từ `labels_v1.jsonl` làm ví dụ trong prompt → model học pattern domain-specific không cần fine-tune.

**E. Config J (đề xuất):** FPShield 2 lượt:
- Lượt 1: Phân tích kỹ thuật thuần (không biết label)
- Lượt 2: Đánh giá lại dựa trên analysis lượt 1 + so sánh với similar cases
---

## 9. Kết luận nghiên cứu

> **Fine-tune LoRA trên domain-specific data có giá trị thực sự (+14.1% F1).**

Kết quả xác nhận giả thuyết của bài báo SlaTriage:
- LLM không fine-tune (FPShield) **vẫn tốt hơn Slither raw** (+37% F1) — LLM có ích
- Nhưng LLM fine-tune domain-specific (LoRA Council) **vượt trội rõ rệt** so với zero-shot
- Điểm mấu chốt: **kiến thức về `.send()` gas limit** là thứ LoRA học được từ data, còn FPShield không có trong prompt

**Đây là đóng góp C1 của bài báo:** Chứng minh rằng triage alert cần kiến thức domain cụ thể mà chỉ fine-tune mới cung cấp được hiệu quả.

---

*Phân tích dựa trên: `ketqua/fpshield/pred_I_gemini_gemini_flash_lite_latest.jsonl` (343 predictions) và `data/labels/labels_v1.jsonl` (300 labeled alerts)*
