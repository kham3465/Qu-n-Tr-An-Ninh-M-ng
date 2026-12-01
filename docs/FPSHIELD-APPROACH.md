# FPShield — Triage cảnh báo Slither bằng LLM API + Chain-of-Thought

**Trạng thái:** Triển khai xong — `src/slatriage/api_llm.py`, `fpshield_prompts.py`, `fpshield_agent.py`, `scripts/fpshield_triage.py`  
**Config mới:** H (API single-shot) và I (FPShield CoT per-family)

---

## 1. Giới thiệu và động lực

Hướng hiện tại của SlaTriage (Config D/E) dùng bốn LoRA adapter fine-tuned từ Qwen-7B chạy cục bộ trên GPU. Hướng này có một số hạn chế:

| Hạn chế | Mô tả |
|---|---|
| **Phụ thuộc GPU** | Cần ít nhất 10 GB VRAM cho QLoRA 7B; không chạy được trên máy CPU-only |
| **Chi phí fine-tune** | Phải train 4 adapter (R, A, C, J); mất thời gian và tài nguyên Kaggle quota |
| **Model ceiling** | 7B tham số sau fine-tune vẫn kém hơn frontier model (GPT-4o, Claude 3.5 Sonnet) trên bài reasoning phức tạp |
| **Không có CoT** | Quyết định ra ngay, không có bước suy luận giải thích được tại sao keep/drop |

**FPShield-style** giải quyết các vấn đề trên bằng cách gọi thẳng LLM mạnh qua API với prompt kỹ thuật cao, không cần fine-tune, không cần GPU.

---

## 2. So sánh hai hướng tiếp cận

| Tiêu chí | Council LoRA (Config D/E) | FPShield API (Config H/I) |
|---|---|---|
| Phần cứng | GPU 10 GB+ VRAM | Không (gọi API qua internet) |
| Fine-tuning | QLoRA 4-bit, 4 adapters | Không cần |
| Model chất lượng | Qwen-7B fine-tuned | GPT-4o / Claude-3.5-Sonnet |
| Chi phí inference | Điện + GPU time | API token cost (xem §8) |
| Độ trễ | Thấp (local, ~1–3s/alert) | Trung bình (~1–5s/alert tùy API) |
| Khả năng reasoning | Trung bình (7B model) | Cao (frontier model) |
| Chain-of-thought (CoT) | Không | Có (trường `cot` trong output) |
| Khả năng giải thích | Hạn chế | Đầy đủ — model giải thích từng bước |
| Reproducibility | Cao (seed=0, local) | Trung bình (API có thể thay đổi) |
| Chạy offline | Có | Không (cần internet) |
| Dễ thay model mới | Phải train lại | Chỉ cần đổi `--model` |

**Kết luận:** Config I là baseline mạnh không tốn GPU. Dùng để:
- So sánh upper-bound: CoT frontier model vs fine-tuned small model
- Chạy nhanh khi không có GPU
- Sinh nhãn tham khảo cho dữ liệu mới (silver labels)

---

## 3. Kiến trúc module FPShield

### 3.1 Sơ đồ luồng

```
Alert (JSONL)
  │
  ▼
FPShieldAgent.triage_batch(alerts)
  │
  ├─ [per_family mode] ──► triage_one(alert)
  │                           │
  │                           ├─ fpshield_system(family)   ← scope + CoT instruction
  │                           └─ fpshield_user(alert)      ← FP patterns + alert JSON
  │
  └─ [batch mode] ──► fpshield_batch_system() + fpshield_batch_user(chunk)
  │
  ▼
APILLMBackend / AnthropicLLMBackend
  │  (gọi OpenAI / Anthropic API)
  ▼
Raw JSON text
  │
  ▼
_parse_one() / _parse_batch()
  │
  ▼
Prediction: {alert_id, decision, line, reason, cot, family}
  │
  ▼
Output JSONL
```

### 3.2 Các module mới

| File | Mô tả |
|---|---|
| `src/slatriage/api_llm.py` | `APILLMBackend` (OpenAI-compatible), `AnthropicLLMBackend`, `get_api_backend()` factory |
| `src/slatriage/fpshield_prompts.py` | FP_PATTERNS dict, `fpshield_system()`, `fpshield_user()`, `fpshield_batch_*()` |
| `src/slatriage/fpshield_agent.py` | `FPShieldAgent` với `triage_one()` và `triage_batch()` |
| `scripts/fpshield_triage.py` | CLI entry point |

### 3.3 Tích hợp vào hệ thống hiện có

- `schema.py`: `ConfigId` đã được thêm `"H"` và `"I"`
- `council.py`: hàm `config_H_or_I()` mới; `run_config()` xử lý `config in ("H", "I")` qua `api_llm`
- Không thay đổi logic A–G hiện có

---

## 4. Thiết kế prompt FPShield chi tiết

### 4.1 Triết lý

Prompt thông thường (Config B/G) chỉ yêu cầu model quyết định keep/drop. Vấn đề: model frontier thường **keep tất cả** vì không có hướng dẫn rõ về false positive.

FPShield-style thêm hai thành phần:

1. **Danh sách FP patterns cụ thể per-detector** — model không phải tự suy, chỉ cần đối chiếu
2. **Chain-of-thought bắt buộc** — model phải điền vào trường `cot` trước khi đưa ra `decision`

### 4.2 Ví dụ prompt đầy đủ — alert `reentrancy-eth`

**System prompt (fpshield_system("R")):**
```
You are a smart contract security analyst specializing in family R: Reentrancy and unsafe ether/value transfer flows.
Slither static analysis frequently produces FALSE POSITIVES. Your task is to decide whether a Slither alert is a TRUE POSITIVE (keep) or FALSE POSITIVE (drop).

Reason step-by-step inside the 'cot' field before giving your final answer.

Output format — a single JSON object with exactly these fields:
{"alert_id":"...","cot":"<your step-by-step reasoning in 2-4 sentences>","decision":"keep"|"drop","line":<int|null>,"reason":"1-2 sentence summary"}
```

**User prompt (fpshield_user(alert)):**
```
## Known false-positive patterns for detector 'reentrancy-eth':
  - State variable is updated BEFORE the external call (checks-effects-interactions pattern fulfilled)
  - A reentrancy guard (mutex bool or ReentrancyGuard modifier) is set to true before the call
  - Contract uses OpenZeppelin ReentrancyGuard or equivalent
  - It is a test/benchmark contract (file path contains test/, mock, demo, benchmark)
  - The function is view/pure — no state change is possible
  - The called address is a trusted internal contract, not an arbitrary external address

## Alert to adjudicate:
{
  "alert_id": "reentrancy_bonus__reentrancy-eth_0",
  "detector": "reentrancy-eth",
  "family": "R",
  "lines": [25, 26, 27, 28],
  "description": "Wallet.withdraw() sends eth before updating balances...",
  "snippet": "25: function withdraw() public {\n26:   msg.sender.call{value: balance}(\"\");\n27:   balance = 0;\n28: }"
}

## Instructions:
1. Read the alert description and code snippet carefully.
2. Check whether any known FP patterns above apply to this specific code.
3. Reason about whether the code is genuinely exploitable.
4. Output JSON only — no prose outside the JSON object.
```

**Phản hồi mong đợi:**
```json
{
  "alert_id": "reentrancy_bonus__reentrancy-eth_0",
  "cot": "The code calls msg.sender.call{value: balance} on line 26 and only sets balance=0 on line 27. This violates checks-effects-interactions: state is updated AFTER the external call. None of the FP patterns apply — no ReentrancyGuard, no CEI pattern, not a view function. The recipient (msg.sender) can re-enter withdraw() before balance is zeroed.",
  "decision": "keep",
  "line": 25,
  "reason": "External ETH transfer before state update — classic reentrancy vulnerability."
}
```

### 4.3 Batch mode (mode="batch")

Rẻ hơn nhưng kém tập trung hơn: gộp 4 alert vào một API call. Dùng khi số alert lớn và muốn tiết kiệm chi phí.

---

## 5. Các cấu hình mới (Config H, I)

| Config | Mô tả | LLM khuyến nghị | Prompt style | Ghi chú |
|---|---|---|---|---|
| **H** | API single-shot triage | GPT-4o-mini / Claude-3.5-Haiku | Simple (giống B/G) | Baseline API, không CoT |
| **I** | FPShield CoT per-family | GPT-4o / Claude-3.5-Sonnet | FP patterns + CoT | Hướng chính FPShield |

**So với các configs cũ:**

```
A  → Slither raw (keep all)                       — baseline max recall
B  → Single-shot Qwen-7B base (no LoRA)           — baseline LLM
C  → Prompt-only council Qwen-7B (4 roles)        — no fine-tune council
D  → LoRA experts + prompt-only Judge             — partial fine-tune
E  → LoRA experts + LoRA Judge                   — full fine-tune council
G  → Single-shot DeepSeek-14B                    — large model baseline
H  → API single-shot (GPT-4o-mini / Haiku)       — API baseline (no CoT)
I  → API FPShield CoT per-family                 — FPShield main config
```

---

## 6. Hướng dẫn cài đặt và chạy

### 6.1 Cài thêm dependency

```bash
# Nếu dùng OpenAI hoặc OpenAI-compatible endpoint
pip install openai

# Nếu dùng Anthropic trực tiếp
pip install anthropic

# Hoặc cài cả hai
pip install openai anthropic
```

### 6.2 Thiết lập API key

```bash
# OpenAI
export OPENAI_API_KEY="sk-..."

# Anthropic
export ANTHROPIC_API_KEY="sk-ant-..."

# Trên Windows (PowerShell)
$env:OPENAI_API_KEY = "sk-..."
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

### 6.3 Chạy FPShield

**Config I — FPShield CoT với GPT-4o-mini (rẻ, nhanh):**
```bash
python scripts/fpshield_triage.py \
  --data data/labels/labels_v1.jsonl \
  --provider openai \
  --model gpt-4o-mini \
  --mode per_family \
  --score
```

**Config I — FPShield CoT với Claude-3.5-Haiku:**
```bash
python scripts/fpshield_triage.py \
  --data data/labels/labels_v1.jsonl \
  --provider anthropic \
  --model claude-3-5-haiku-20241022 \
  --mode per_family \
  --score
```

**Config H — API single-shot (baseline, nhanh hơn):**
```bash
python scripts/fpshield_triage.py \
  --data data/labels/labels_v1.jsonl \
  --provider openai \
  --model gpt-4o-mini \
  --mode batch \
  --score
```

**Chạy với local vLLM hoặc Ollama (không tốn API cost):**
```bash
# Khởi động vLLM server trước
# vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --port 8000

python scripts/fpshield_triage.py \
  --data data/labels/labels_v1.jsonl \
  --provider openai \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --base-url http://localhost:8000/v1 \
  --api-key dummy \
  --mode per_family \
  --score
```

**Chỉ chạy một family cụ thể:**
```bash
python scripts/fpshield_triage.py \
  --data data/labels/labels_v1.jsonl \
  --provider openai --model gpt-4o-mini \
  --family R --score --verbose
```

### 6.4 Output

Mỗi dòng trong output JSONL có dạng:
```json
{
  "alert_id": "reentrancy_bonus__reentrancy-eth_0",
  "decision": "keep",
  "line": 25,
  "reason": "External ETH transfer before state update — classic reentrancy.",
  "cot": "The code sends ETH on line 25 before zeroing balance on line 27...",
  "family": "R"
}
```

Trường `cot` chứa chuỗi lý luận của model — không có trong các configs A–G.

---

## 7. So sánh với các configs hiện tại

### 7.1 Chạy eval so sánh

Dùng script eval hiện có:
```bash
# Chạy config E (baseline fine-tuned)
python scripts/eval_configs.py --config E --data data/labels/labels_v1.jsonl

# Chạy config I (FPShield API)
python scripts/fpshield_triage.py \
  --data data/labels/labels_v1.jsonl \
  --provider openai --model gpt-4o \
  --mode per_family --score
```

### 7.2 Bảng kết quả mục tiêu (điền sau thí nghiệm)

| Config | Model | P | R | F1 | % Invent | Ghi chú |
|---|---|---|---|---|---|---|
| A | — | — | 1.00 | — | — | Slither raw, recall = 1 |
| B | Qwen-7B base | — | — | — | — | |
| E | Qwen-7B LoRA | — | — | — | — | Hướng chính cũ |
| G | DeepSeek-14B | — | — | — | — | |
| H | GPT-4o-mini | — | — | — | N/A | API baseline |
| I | GPT-4o | — | — | — | N/A | FPShield CoT |
| I | Claude-3.5-Sonnet | — | — | — | N/A | FPShield CoT |

> **Lưu ý:** Configs H/I không có Judge nên không tính % invent (không có bước consolidation).

---

## 8. Ước tính chi phí API (343 alerts từ labels_v1.jsonl)

### Token estimate (per_family mode)

Mỗi alert gọi 1 API call. Ước lượng:
- System prompt: ~200 tokens
- User prompt (alert + FP patterns): ~400–600 tokens  
- Response (CoT + JSON): ~150–250 tokens
- **Trung bình ~800 input + 200 output tokens/alert**

### Chi phí ước lượng cho 343 alerts

| Provider | Model | Input $/1M | Output $/1M | Chi phí ước tính |
|---|---|---|---|---|
| OpenAI | gpt-4o-mini | $0.15 | $0.60 | **~$0.08** |
| OpenAI | gpt-4o | $2.50 | $10.00 | **~$1.30** |
| Anthropic | claude-3-5-haiku | $0.80 | $4.00 | **~$0.55** |
| Anthropic | claude-3-5-sonnet | $3.00 | $15.00 | **~$2.00** |

> Chi phí rất thấp. Toàn bộ dataset curated (343 alerts) tốn dưới $2 kể cả với model mạnh nhất.

### Batch mode (mode="batch")

Giảm số API calls ~4x (mỗi call xử lý 4 alerts), nhưng tăng output tokens. Tiết kiệm không đáng kể với dataset nhỏ.

---

## 9. Hạn chế và hướng mở rộng

### 9.1 Hạn chế hiện tại

| Vấn đề | Mức độ | Cách xử lý |
|---|---|---|
| **Rate limiting** | Thấp với dataset nhỏ | Thêm `time.sleep(0.5)` giữa các calls nếu cần |
| **Non-determinism** | Trung bình | Dùng `temperature=0` nhưng API không đảm bảo 100% giống nhau |
| **Hallucination trong CoT** | Thấp | CoT phải dẫn đến kết luận JSON — đã validate trong `_parse_one()` |
| **Không có Judge step** | — | H/I là per-alert decision, không có invent-check; % invent không tính được |
| **Chỉ hỗ trợ OpenAI-compatible + Anthropic** | — | Có thể thêm Google Gemini SDK |

### 9.2 Hướng mở rộng

**Config J — Few-shot FPShield:**
Thêm 2–3 ví dụ labeled vào user prompt, giúp model hiểu rõ hơn boundary keep/drop:
```python
def fpshield_fewshot_user(alert: Alert, examples: list[dict]) -> str:
    # Thêm examples vào trước alert chính
    ...
```

**Config K — FPShield với multi-round:**
Lần 1: Expert R/A/C qua API  
Lần 2: Judge tổng hợp qua API  
Giữ nguyên kiến trúc hội đồng nhưng thay local LoRA bằng API.

**Dùng làm silver-label generator:**
Chạy Config I trên dữ liệu không có nhãn → dùng prediction làm nhãn tham khảo cho training LoRA.

**Streaming output:**
Thêm `stream=True` cho OpenAI để hiển thị CoT trong real-time khi chạy interactively.

---

## 10. Cấu trúc code

```
src/slatriage/
├── api_llm.py          ← APILLMBackend, AnthropicLLMBackend, get_api_backend()
├── fpshield_prompts.py ← FP_PATTERNS, fpshield_system/user, batch variants
├── fpshield_agent.py   ← FPShieldAgent, _parse_one, _parse_batch
├── schema.py           ← ConfigId đã thêm "H", "I"
└── council.py          ← config_H_or_I(), run_config() đã handle H/I

scripts/
└── fpshield_triage.py  ← CLI entry point
```

### Dùng programmatically trong code Python

```python
from slatriage.api_llm import get_api_backend
from slatriage.fpshield_agent import FPShieldAgent
from slatriage.schema import Alert

llm = get_api_backend("openai", model="gpt-4o-mini")
agent = FPShieldAgent(llm, mode="per_family")

alert = Alert(
    alert_id="my_contract__reentrancy-eth_0",
    detector="reentrancy-eth",
    family="R",
    lines=[25],
    description="...",
    snippet="...",
)
result = agent.triage_one(alert)
# result = {"alert_id": "...", "decision": "keep", "line": 25, "reason": "...", "cot": "..."}
```

### Dùng qua run_config() (tích hợp với pipeline hiện có)

```python
from slatriage.council import run_config
from slatriage.api_llm import get_api_backend

api_llm = get_api_backend("anthropic", model="claude-3-5-haiku-20241022")

report = run_config(
    "I",
    alerts,
    map_path="configs/detectors_map.yaml",
    api_llm=api_llm,
    sol_path="my_contract.sol",
)
# report.predictions chứa list dict với cot field
```
