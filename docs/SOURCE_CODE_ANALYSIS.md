# Phân tích Source Code — SlaTriage

> Tài liệu này được tổng hợp từ toàn bộ mã nguồn trong repo (nhánh `master`, commit `fc4d4ee`).

---

## Mục lục

1. [Tổng quan dự án](#1-tổng-quan-dự-án)
2. [Kiến trúc hệ thống](#2-kiến-trúc-hệ-thống)
3. [Chi tiết từng module (src/slatriage/)](#3-chi-tiết-từng-module)
4. [Scripts](#4-scripts)
5. [Data pipeline](#5-data-pipeline)
6. [Cấu hình (configs/)](#6-cấu-hình)
7. [Testing](#7-testing)
8. [Kết quả (ketqua/)](#8-kết-quả)
9. [Quy trình triển khai](#9-quy-trình-triển-khai)
10. [Danh mục API quan trọng](#10-danh-mục-api-quan-trọng)
11. [Hạn chế đã biết](#11-hạn-chế-đã-biết)

---

## 1. Tổng quan dự án

### 1.1 Tên và phiên bản

- **Tên gói Python:** `slatriage` (phiên bản `0.1.0`)
- **Mô tả ngắn:** Multi-agent LoRA adjudication of Slither alerts
- **Mục tiêu:** Nhận danh sách cảnh báo (alert) từ công cụ phân tích tĩnh **Slither** chạy trên hợp đồng Solidity, rồi dùng "hội đồng" mô hình ngôn ngữ (3 chuyên gia + 1 Judge) để phán quyết từng alert: **keep** (lỗ thật) hay **drop** (cảnh báo giả).

### 1.2 Vấn đề giải quyết

Slither là công cụ phân tích tĩnh cho Solidity. Khi chạy, nó sinh ra nhiều cảnh báo nhưng **nhiều cảnh báo không phải lỗ thật** (false positive). Ngược lại, nếu đưa mã cho LLM tự tìm lỗ thì LLM dễ **bịa (invent)**: bịa ra loại lỗ hoặc số dòng không có thật.

SlaTriage chọn bài toán hẹp hơn: **phân xử (triage) các alert đã có**, không phải tìm lỗ mới.

### 1.3 Tech stack

| Thành phần | Thư viện/Công cụ |
|---|---|
| **Ngôn ngữ** | Python ≥ 3.10 |
| **Model nền** | `Qwen/Qwen2.5-Coder-7B-Instruct` |
| **Model G (baseline)** | `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` |
| **Fine-tuning** | QLoRA (4-bit NF4), peft, trl, bitsandbytes |
| **LLM inference** | HuggingFace Transformers |
| **Phân tích tĩnh** | Slither, solc-select |
| **Dữ liệu** | SmartBugs Curated, SolidiFI-benchmark |
| **Dữ liệu train** | JSONL (SFT format - chat messages) |
| **Build** | setuptools, pyproject.toml |
| **Test** | pytest |
| **Hình vẽ** | matplotlib |

### 1.4 Cấu trúc thư mục

```
slatriage/
├── configs/
│   ├── detectors_map.yaml   # detector → họ R/A/C/O
│   ├── closed_list.yaml     # 10 hạng DASP cho ma trận đóng
│   └── models.yaml          # model nền, tham số LoRA
├── data/
│   ├── raw/                 # (gitignore) SmartBugs Curated, SolidiFI
│   ├── labels/              # labels_v1.jsonl, holdout, stats, demo
│   └── sft/                 # SFT Curated, SolidiFI, combined/
├── src/
│   └── slatriage/           # Thư viện Python chính
│       ├── __init__.py
│       ├── schema.py         # Dataclasses: Alert, ExpertDecision, JudgeOutput...
│       ├── agents.py         # ExpertAgent, JudgeAgent, single_shot_triage
│       ├── families.py       # assign_family detector → R/A/C/O
│       ├── io_utils.py       # Đọc/ghi JSONL, JSON
│       ├── label_match.py    # Khớp alert với nhãn người → keep/drop/unknown
│       ├── coverage.py       # Ma trận đóng (contract × DASP)
│       ├── curated.py        # Parse SmartBugs Curated
│       ├── slither_runner.py # Chạy Slither, chuẩn hóa JSON
│       ├── solidifi.py       # Parse SolidiFI-benchmark
│       ├── train_qlora.py    # QLoRA trainer
│       ├── charts.py         # Vẽ 18 hình báo cáo
│       ├── council.py        # Điều phối hội đồng A-G
│       ├── dataset.py        # Sinh dữ liệu SFT
│       ├── llm.py            # LLM backends: HuggingFace, Mock
│       ├── metrics.py        # Precision/Recall/F1, invent_rate
│       ├── prompts.py        # Prompt templates
│       ├── report.py         # Sinh báo cáo tổng hợp
│       ├── split.py          # Tách hold-out
│       └── config_utils.py   # load_yaml
├── scripts/                 # CLI scripts
├── notebooks/               # Kaggle notebooks
├── tests/                   # pytest suite
├── adapters/                # (gitignore) LoRA adapters sau khi train
├── reports/                 # (gitignore) pred_*.jsonl, hình, báo cáo
├── docs/                    # Kế hoạch, metrics, outline bài báo
├── ketqua/                  # Kết quả dự đoán và chỉ số
├── pyproject.toml
└── requirements-train.txt
```

### 1.5 Khái niệm cốt lõi

| Khái niệm | Nghĩa trong code |
|---|---|
| **Detector** | Tên quy tắc Slither (ví dụ: `reentrancy-eth`, `tx-origin`). Chỉ dùng để xếp họ. |
| **Alert** | Một lần detector bắn: `detector` + file + danh sách dòng + mô tả. Lớp `Alert` ở `schema.py`. |
| **Họ (family)** | `R`, `A`, `C` (thang chính) hoặc `O` (thang phụ). Gán theo `detectors_map.yaml`. LLM không tự chọn họ. |
| **keep** | Nhãn "lỗ thật". Alert khớp đúng một nhãn người trong cửa sổ ±5 dòng. |
| **drop** | Nhãn "cảnh báo giả". Alert không khớp nhãn người nào. |
| **unknown** | Alert không có dòng hoặc khớp nhiều nhãn người. Bị loại khỏi tập học và phép tính F1. |
| **invent** | Finding của Judge không nằm trong danh sách `keep` của chuyên gia. Đếm bằng `invent_count()`. |
| **Ma trận đóng** | Mỗi cặp (hợp đồng × hạng DASP) nhận một ô `KEEP` / `DROP` / `ABSENT` / `UNKNOWN`. |
| **DASP** | 10 hạng lỗ của DASP Top 10 (reentrancy, access_control, arithmetic...). |

---

## 2. Kiến trúc hệ thống

### 2.1 Luồng xử lý tổng quan

```
 hợp đồng .sol
     │  slither_runner.py  (chọn solc theo pragma, chạy Slither --json)
     ▼
 danh sách alert (detector, lines, description, impact, confidence)
     │  families.py  (tra detectors_map.yaml → R / A / C, ngoài bảng thì bỏ)
     ▼
 alert đã gán họ
     │  label_match.py  (so với nhãn người: cùng họ + lệch ≤ 5 dòng)
     ▼
 labels_v1.jsonl  (keep / drop / unknown)  ──► coverage.py → ma trận DASP
     │  dataset.py  (bỏ unknown, sinh mẫu chat cho SFT)
     ▼
 data/sft/sft_{R,A,C,J}.jsonl  (+ SolidiFI → data/sft/combined/)
     │  train_qlora.py  (QLoRA 4-bit trên Qwen2.5-Coder-7B)
     ▼
 adapters/R, A, C, J
     │  council.py + agents.py  (chạy cấu hình A, B, C, D, E, G)
     ▼
 reports/pred_*.jsonl  ──► metrics.py + report.py + charts.py
     ▼
 reports/BAO-CAO-CHI-SO.md, paper_stats.json, figures/fig01…fig18.png
```

### 2.2 Các thành phần chính

#### Hội đồng 4 vai

| Vai | Mô tả | LoRA |
|---|---|---|
| **R** | Chuyên gia Reentrancy / luồng ether không an toàn | LoRA-R |
| **A** | Chuyên gia Access Control / `tx.origin` | LoRA-A |
| **C** | Chuyên gia Unchecked Call / `delegatecall` | LoRA-C |
| **J** (Judge) | Gộp ý kiến chuyên gia, cấm bịa finding mới | LoRA-J |

#### 6 cấu hình so sánh A–E–G

| ID | Hệ thống | Mục đích |
|---|---|---|
| **A** | Chỉ Slither: mọi alert R/A/C đều `keep` | Baseline tool thô |
| **B** | Qwen2.5-Coder-7B, 1 prompt, không LoRA | Mốc một LLM đơn |
| **C** | 4 vai chỉ bằng prompt, không LoRA | Chia vai mà không học |
| **D** | 3 LoRA chuyên gia + Judge chỉ prompt | Học Judge giảm invent |
| **E** | 3 LoRA chuyên gia + LoRA Judge — **hệ đề xuất** | Hệ đầy đủ |
| **G** | DeepSeek-R1-Distill-Qwen-14B, 1 prompt, không LoRA | LLM lớn hơn, không train |
| `E_noR` | Như E nhưng chuyên gia R dùng model nền | Ablation |

### 2.3 Luồng một hợp đồng qua hệ E

1. Mỗi alert được giao cho đúng một chuyên gia theo họ.
2. Chuyên gia trả về JSON `{"alert_id", "decision": "keep"|"drop", "line", "reason"}`.
3. Judge nhận toàn bộ quyết định của chuyên gia + danh sách alert gốc.
4. Judge trả về `{"findings": [...], "invented_count": n}`.
5. Quyết định cuối: alert có `alert_id` trong `findings` với `decision == "keep"` → `keep`, còn lại → `drop`.
6. `invented_count` được tính lại bằng `invent_count()`, không lấy theo lời Judge tự khai.

---

## 3. Chi tiết từng module

### 3.1 `schema.py` — Cấu trúc dữ liệu

**Mục đích:** Định nghĩa tất cả dataclass dùng trong hệ thống.

#### Các type alias

```python
Decision = Literal["keep", "drop"]
Label = Literal["keep", "drop", "unknown"]
Family = Literal["R", "A", "C", "O"]
ConfigId = Literal["A", "B", "C", "D", "E", "G"]
```

#### `Alert`

Đại diện một cảnh báo Slither.

```python
@dataclass
class Alert:
    alert_id: str         # ID duy nhất: parent_stem__detector_index
    detector: str         # Tên detector Slither (ví dụ: reentrancy-eth)
    family: Family | None # Họ R/A/C/O đã gán, None nếu ngoài thang
    lines: list[int]      # Các dòng liên quan trong file .sol
    source: str           # Đường dẫn file .sol (relative)
    description: str      # Mô tả cảnh báo từ Slither
    snippet: str          # Đoạn mã ±3 dòng quanh alert
    impact: str | None    # High/Medium/Low/Informational
    confidence: str | None
```

**Khởi tạo từ dict:** `Alert.from_dict(d)` — xử lý các biến thể key (`alert_id` / `id`, `detector` / `check`, `source` / `file`).

#### `ExpertDecision`

Quyết định của chuyên gia R, A, hoặc C.

```python
@dataclass
class ExpertDecision:
    alert_id: str
    family: Family
    decision: Decision    # "keep" hoặc "drop"
    line: int | None
    reason: str
    detector: str | None
    raw: str | None       # Raw JSON từ LLM
```

#### `JudgeFinding`

Một finding trong output của Judge.

```python
@dataclass
class JudgeFinding:
    alert_id: str
    detector: str | None
    line: int | None
    decision: Decision    # Mặc định "keep"
    reason: str
```

#### `JudgeOutput`

Output đầy đủ của Judge.

```python
@dataclass
class JudgeOutput:
    findings: list[JudgeFinding]
    invented_count: int   # Số finding Judge bịa (do code tính lại)
    raw: str | None
```

#### `ContractReport`

Báo cáo đầy đủ cho một hợp đồng.

```python
@dataclass
class ContractReport:
    sol_path: str
    config: ConfigId
    alerts: list[Alert]
    expert_decisions: list[ExpertDecision]
    judge: JudgeOutput | None
    predictions: list[dict]  # Kết quả cuối (alert_id, decision)
```

---

### 3.2 `agents.py` — Tác tử LLM

**Mục đích:** Triển khai logic gọi LLM cho từng vai (ExpertAgent, JudgeAgent) và cấu hình single-shot.

#### `ExpertAgent`

```python
class ExpertAgent:
    def __init__(self, family: Family, llm: LLMBackend, *, prompt_only: bool = False)
    def decide(self, alert: Alert) -> ExpertDecision
```

**Cách hoạt động của `decide()`:**
- Gọi LLM với `temperature=0`, `max_new_tokens=160`.
- System prompt: `expert_system(family)` hoặc `role_prompt_council_system(family)` nếu `prompt_only=True`.
- Nếu không parse được JSON → trả về `drop` với `reason="parse_fail"`.
- `decision` không hợp lệ cũng → `drop`.

#### `JudgeAgent`

```python
class JudgeAgent:
    def __init__(self, llm: LLMBackend, *, forbid_invent: bool = True, prompt_only: bool = False)
    def merge(self, experts: list[ExpertDecision], alerts: list[Alert]) -> JudgeOutput
```

**Cách hoạt động của `merge()`:**
- Chia alerts thành khối 6 cái mỗi lần gọi (`INFER_JUDGE_CHUNK = 6`), `max_new_tokens=256`.
- Nếu không parse được JSON → fallback lấy nguyên các keep của chuyên gia.
- Chấp nhận cả trường hợp model trả về array thay vì object.

#### `single_shot_triage()`

```python
def single_shot_triage(llm: LLMBackend, alerts: list[Alert]) -> list[dict]
```

Dùng cho cấu hình B và G: một prompt cho cả danh sách, mỗi lần 4 alert (`INFER_ALERT_CHUNK = 4`). Lỗi parse JSON → mọi alert trong khối là `drop`.

---

### 3.3 `families.py` — Gán họ

**Mục đích:** Ánh xạ detector Slither → họ R/A/C/O. LLM **không được tự chọn họ**.

#### `assign_family()`

```python
def assign_family(
    detector: str,
    mapping: dict,
    *,
    allow_other: bool = True
) -> FamilyId | None
```

- Trả về `R`, `A`, `C` nếu detector trong bảng chính.
- Trả về `O` nếu `allow_other=True` và detector trong `other_detectors`.
- Trả về `None` nếu ngoài bảng (không train, không tính F1).

**Lưu ý quan trọng:** Khi dựng nhãn và chạy hội đồng, code dùng `allow_other=False`, nên alert họ O bị bỏ qua.

#### `family_to_dasp()`

```python
def family_to_dasp(family: str | None, closed: dict) -> str | None
```

Chuyển họ → ID hạng DASP (ví dụ: `R` → `reentrancy`).

---

### 3.4 `io_utils.py` — Tiện ích I/O

**Mục đích:** Đọc/ghi file JSONL và JSON.

| Hàm | Mô tả |
|---|---|
| `read_jsonl(path)` | Đọc tất cả dòng JSONL → `list[dict]`. Trả về `[]` nếu file không tồn tại. |
| `iter_jsonl(path)` | Iterator qua từng dòng JSONL (tiết kiệm memory). |
| `write_jsonl(path, rows)` | Ghi rows vào JSONL, tạo thư mục cha nếu cần. Trả về số dòng. |
| `write_json(path, obj)` | Ghi JSON với `indent=2`, `ensure_ascii=False`. |
| `read_json(path)` | Đọc JSON, trả về Python object. |

---

### 3.5 `label_match.py` — Khớp nhãn

**Mục đích:** So sánh alert Slither với nhãn người → `keep` / `drop` / `unknown`.

#### `match_alert()`

```python
def match_alert(
    alert: dict,
    human_findings: Iterable[dict],
    *,
    line_window: int = 5,
    family: str | None = None,
    multi_hit: str = "unknown",
) -> str
```

**Thuật toán:**
1. Alert không có dòng → `unknown`.
2. Lọc nhãn người cùng họ. Ánh xạ: `reentrancy → R`, `access_control → A`, `unchecked_low_level_calls → C`.
3. Giữ nhãn có ít nhất một dòng lệch ≤ 5 dòng so với alert.
4. Đúng 1 nhãn khớp → `keep`.
5. ≥ 2 nhãn khớp → `unknown` (Curated) hoặc `keep` nếu `multi_hit="keep"` (SolidiFI).
6. Không khớp → `drop`.

---

### 3.6 `coverage.py` — Ma trận đóng

**Mục đích:** Tính ma trận coverage (contract × hạng DASP) → `KEEP` / `DROP` / `ABSENT` / `UNKNOWN`.

#### `coverage_cell()`

```python
def coverage_cell(*, has_keep: bool, has_drop: bool, has_unknown: bool, has_alert: bool) -> Cell
```

Ưu tiên theo thứ tự: `KEEP` > `UNKNOWN` (nếu không có drop) > `DROP` > `UNKNOWN` (nếu có alert) > `ABSENT`.

#### `build_matrix()`

```python
def build_matrix(
    alerts: Iterable[dict],
    closed: dict,
    *,
    source_key: str = "source",
    all_sources: Iterable[str] | None = None,
) -> list[dict]
```

- Nhóm alerts theo source, sau đó theo hạng DASP.
- `all_sources`: thêm các contract không có alert (để có ô ABSENT đầy đủ).
- Output: danh sách rows `{"source", "category", "cell", "n_alerts"}`.

#### `matrix_summary()`

Tóm tắt matrix theo category: `{category: {KEEP: n, DROP: n, ABSENT: n, UNKNOWN: n}}`.

---

### 3.7 `curated.py` — Parse SmartBugs Curated

**Mục đích:** Đọc và xử lý dataset SmartBugs Curated (`vulnerabilities.json`).

#### Hằng số quan trọng

```python
DASP_TO_FAMILY = {
    "reentrancy": "R",
    "access_control": "A",
    "unchecked_low_level_calls": "C",
}
```

#### Các hàm chính

| Hàm | Mô tả |
|---|---|
| `load_curated_index(vuln_json)` | Load `vulnerabilities.json` → list entries |
| `index_by_stem(entries)` | Index theo stem tên file |
| `index_by_path(entries)` | Index theo đường dẫn tương đối (ưu tiên hơn để tránh duplicate stem) |
| `lookup_entry(sol_path, dataset_root, by_path, by_stem)` | Tìm entry cho file .sol cụ thể |
| `human_findings_for_entry(entry)` | Trích danh sách nhãn người từ entry |
| `pick_solc_version(entry, sol_path, compiled_map)` | Chọn phiên bản solc theo thứ tự ưu tiên |
| `snap_solc(version)` | Snap về phiên bản ổn định đã biết: 0.4→0.4.25, 0.5→0.5.17, 0.6→0.6.12, 0.7→0.7.6, 0.8→0.8.20 |
| `parse_pragma_from_sol(sol_path)` | Trích pragma solidity từ file .sol |

---

### 3.8 `slither_runner.py` — Chạy Slither

**Mục đích:** Chạy Slither và chuẩn hóa JSON alerts. Xử lý đặc biệt cho Windows (đường dẫn Unicode).

#### `run_slither_json()`

```python
def run_slither_json(
    sol_path: Path,
    out_json: Path,
    timeout: int = 180,
    solc_version: str | None = None,
    solc_fallbacks: list[str] | None = None,
) -> dict
```

**Quy trình:**
1. Sao chép file .sol sang `%TEMP%/slatriage_slither/` với tên ASCII-only (hỗ trợ Windows Unicode).
2. Lần lượt thử từng bản solc (chính + fallbacks).
3. Coi là **thành công** khi JSON có `results` kiểu dict, `success: true`, hoặc có ít nhất 1 detector.
4. Slither trả mã thoát khác 0 vẫn được chấp nhận.

#### `normalize_detectors()`

```python
def normalize_detectors(slither_payload: dict) -> list[dict]
```

Làm phẳng `results.detectors` → list alert với: `alert_id`, `detector`, `impact`, `confidence`, `description`, `lines` (hợp nhất từ tất cả elements), `source`.

#### `make_alert_id()`

```python
def make_alert_id(source: str, detector: str, index: int) -> str
# Ví dụ: "reentrancy_simple_dao__reentrancy-eth_0"
```

Sinh ID duy nhất: `{thư_mục_cha}_{tên_file}__{detector}_{chỉ_số}`.

#### `snippet_around()`

```python
def snippet_around(sol_path: Path, lines: list[int], ctx: int = 3) -> str
```

Trả về đoạn mã ±3 dòng quanh các dòng alert, có đánh số dòng (định dạng `{line}:{code}`).

---

### 3.9 `solidifi.py` — Parse SolidiFI

**Mục đích:** Đọc SolidiFI-benchmark, ánh xạ thư mục → họ, đọc BugLog CSV.

```python
FOLDER_TO_FAMILY = {
    "Re-entrancy": "R",
    "tx.origin": "A",
    "Unchecked-Send": "C",
    "Unhandled-Exceptions": "C",
}
```

**Lưu ý:** Code **không dùng** cột `bug type` trong CSV vì cột này bị lỗi chữ trong thư mục `Re-entrancy`. Thay vào đó dùng tên thư mục để xác định họ.

#### Các hàm chính

| Hàm | Mô tả |
|---|---|
| `iter_solidifi_contracts(root, folders)` | Iterator qua các file `buggy_N.sol` trong 4 thư mục RAC |
| `load_buglog(log_path, family, category)` | Đọc `BugLog_N.csv`, tính dòng lỗi từ cột `loc` và `length` |
| `injection_stats(root)` | Đếm số injection sites theo thư mục |

---

### 3.10 `train_qlora.py` — QLoRA Trainer

**Mục đích:** Train LoRA adapter cho một vai (R/A/C/J) với QLoRA 4-bit.

#### Cấu hình train mặc định

| Tham số | Giá trị |
|---|---|
| Lượng tử hóa | 4-bit NF4, double quant, compute fp16 |
| LoRA r | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Target modules | `q_proj`, `v_proj` |
| Epochs | 2 |
| Learning rate | 2e-4 |
| Batch size | 1 × accumulation 8 |
| Max sequence length | 2048 |
| Optimizer | `paged_adamw_8bit` (fallback: `adamw_torch`) |
| Validation | 10% (tối thiểu 8 mẫu) khi tập ≥ 16 |
| AMP | **Tắt** (T4 không hỗ trợ BF16 GradScaler) |

#### `train_one_role()`

```python
def train_one_role(
    *,
    sft_path: Path,
    out_dir: Path,
    base_model: str,
    lora_cfg: dict,
    max_seq: int = 2048,
    epochs: float = 2.0,
    lr: float = 2e-4,
    seed: int = 0,
    resume: bool = True,
    force: bool = False,
) -> Path
```

- **Resume mặc định:** Nếu adapter đã train xong (`adapter_complete()`) → bỏ qua. Nếu đang dở → tiếp tục từ checkpoint mới nhất.
- Lưu `train_meta.json` gồm: base, sft_path, n, n_train, n_val, loss history, eval_loss history.
- Ép chạy 1 GPU: `CUDA_VISIBLE_DEVICES=0`, `ACCELERATE_MIXED_PRECISION=no`.
- Chuyển BF16 params sang FP32 để tương thích GPU T4.

#### Các hàm phụ

| Hàm | Mô tả |
|---|---|
| `adapter_complete(out_dir)` | Kiểm tra adapter đã lưu xong (có `train_meta.json` + `adapter_model.*`) |
| `latest_checkpoint(out_dir)` | Tìm checkpoint mới nhất trong `out_dir/checkpoints/` |
| `default_sft_dir(root)` | Ưu tiên `data/sft/combined` nếu có đủ 4 file, nếu không dùng `data/sft` |
| `find_sft(sft_dir, role)` | Tìm file SFT cho vai role trong nhiều vị trí có thể |
| `pin_single_gpu()` | Đặt biến môi trường để ép 1 GPU, tắt AMP |

---

### 3.11 `charts.py` — Vẽ hình

**Mục đích:** Sinh 18 hình PNG cho bài báo. Mọi hình thiếu dữ liệu vẫn được vẽ ảnh "Waiting: ..." để bộ hình luôn đủ.

#### Danh sách 18 hình

| Hình | Nội dung | Dữ liệu cần |
|---|---|---|
| fig01_labels_curated | keep/drop/unknown theo họ (Curated) | labels |
| fig02_labels_solidifi | keep/drop/unknown theo họ (SolidiFI) | labels |
| fig03_sft_train | Số mẫu SFT: Curated + SolidiFI | data/sft |
| fig04_keep_detectors | Số keep theo detector | labels_v1 |
| fig05_coverage | Ma trận coverage (heatmap) | labels_v1 |
| fig06_prf_configs | P/R/F1 theo cấu hình | pred_*.jsonl |
| fig07_f1_by_family | F1 theo họ | pred_*.jsonl |
| fig08_invent | Số invented_count ở C/D/E | pred_*.report.json |
| fig09_gain | Gain E so với B | pred_B + pred_E |
| fig10_ablation | Ablation bỏ LoRA-R | pred_E + pred_E_noR |
| fig11_train_loss | Train loss theo bước | adapters/*/train_meta.json |
| fig12_tp_fp_fn | TP/FP/FN theo cấu hình | pred_*.jsonl |
| fig13_keep_rate | Tỷ lệ keep theo họ (Curated vs SolidiFI) | labels |
| fig14_confusion | Ma trận nhầm lẫn | pred_*.jsonl |
| fig15_absent_share | Tỷ lệ ABSENT theo hạng | labels_v1 |
| fig16_holdout | Chia file hold-out | holdout_sources.json |
| fig17_eval_loss | Validation loss | adapters/*/train_meta.json |
| fig18_holdout_f1 | F1 trên hold-out | holdout + pred |

#### `render_all()`

```python
def render_all(out_dir: Path, payload: dict) -> tuple[dict[str, str | None], list[str]]
```

Vẽ tất cả 18 hình từ `payload`. Trả về: `(written_map, pending_list)`. `pending_list` chứa tên hình thiếu dữ liệu.

---

## 4. Scripts

### 4.1 `check_env.py` — Kiểm tra môi trường

```bash
python scripts/check_env.py
```

In phiên bản torch, CUDA, transformers, peft, datasets, slither. Không có tham số.

---

### 4.2 `run_slither_batch.py` — Chạy Slither hàng loạt

```bash
python scripts/run_slither_batch.py \
  --input <thư_mục_sol> \
  --out <thư_mục_output> \
  --limit 20
```

| Tham số | Mô tả |
|---|---|
| `--input` | Thư mục chứa file .sol (tìm đệ quy) |
| `--out` | Thư mục lưu JSON + summary.json |
| `--limit` | Số file tối đa (mặc định 20) |

---

### 4.3 `ingest_sol.py` — Xử lý một file .sol

```bash
python scripts/ingest_sol.py \
  --sol <file.sol> \
  --out-dir <thư_mục_output>
```

Chạy Slither → JSON + `alerts.jsonl` đã gán họ. Thêm trường `in_scope: true/false` cho mỗi alert.

---

### 4.4 `build_labels.py` — Dựng nhãn Curated

```bash
python scripts/build_labels.py \
  --slither-dir data/raw/slither_json \
  --vuln-json data/raw/smartbugs-curated/.../vulnerabilities.json \
  --map configs/detectors_map.yaml \
  --out data/labels/labels_v1.jsonl
```

Từ JSON Slither có sẵn + `vulnerabilities.json` → `labels_v1.jsonl` với nhãn `keep/drop/unknown`.

---

### 4.5 `prepare_solidifi.py` — Dựng nhãn SolidiFI

```bash
# Thử 2 file/loại
python scripts/prepare_solidifi.py --limit-per-type 2

# Chạy đủ + xuất SFT + gộp combined
python scripts/prepare_solidifi.py --export-sft
```

| Tham số | Mô tả |
|---|---|
| `--root` | Thư mục buggy_contracts (mặc định `data/raw/SolidiFI-benchmark/buggy_contracts`) |
| `--limit-per-type` | Giới hạn file mỗi loại (0 = tất cả) |
| `--skip-slither` | Bỏ qua bước chạy Slither |
| `--force-slither` | Chạy lại Slither kể cả khi JSON đã có |
| `--export-sft` | Xuất SFT và gộp vào `combined/` |
| `--no-merge` | Không ghi `data/sft/combined` |

---

### 4.6 `assign_families.py` — Gán họ cho alerts

```bash
python scripts/assign_families.py \
  --alerts alerts.jsonl \
  --out alerts_with_family.jsonl
```

---

### 4.7 `build_coverage.py` — Dựng ma trận coverage

```bash
python scripts/build_coverage.py \
  --alerts data/labels/labels_v1.jsonl \
  --out reports/coverage_matrix.jsonl
```

---

### 4.8 `audit_sft.py` — Kiểm tra SFT

```bash
python scripts/audit_sft.py
# hoặc chỉ định thư mục SFT:
python scripts/audit_sft.py --sft-dir data/sft/combined
```

Kiểm tra: JSON hợp lệ, đúng họ, độ dài ≤ 12000 ký tự (≤ 16000 với Judge). **Thoát mã 1 nếu lỗi.**

Giới hạn kích thước:
- Expert SFT: `MAX_ROW_CHARS = 12000`
- Judge SFT: `MAX_JUDGE_CHARS = 16000`

---

### 4.9 `preflight.py` — Kiểm tra trước khi train

```bash
python scripts/preflight.py --require-cuda
```

Kiểm tra: SFT files, cấu hình LoRA, labels_v1, packages. Ghi `reports/preflight.json`. **Thoát mã 1 nếu thiếu gì đó required.**

---

### 4.10 `train_lora.py` — Train QLoRA

```bash
# Train tất cả vai (cần GPU)
python scripts/train_lora.py --all --do-train

# Train một vai cụ thể
python scripts/train_lora.py --role R --do-train

# Chỉ chuẩn bị SFT không train
python scripts/train_lora.py --all --prepare-only
```

| Tham số | Mô tả |
|---|---|
| `--role R\|A\|C\|J` | Train một vai |
| `--all` | Train R, A, C, J theo thứ tự |
| `--do-train` | Thực sự bắt đầu train (không có thì chỉ chuẩn bị SFT) |
| `--resume` | Bỏ qua vai đã xong, tiếp tục checkpoint dở (mặc định: True) |
| `--force` | Train lại từ đầu kể cả adapter đã có |
| `--base` | Model nền (mặc định: Qwen/Qwen2.5-Coder-7B-Instruct) |
| `--sft-dir` | Thư mục SFT (mặc định: `data/sft/combined` nếu đủ file) |
| `--out-dir` | Thư mục lưu adapters (mặc định: `adapters/`) |
| `--epochs` | Số epoch (mặc định: 2.0) |
| `--lr` | Learning rate (mặc định: 2e-4) |
| `--max-seq` | Max sequence length (mặc định: 2048) |

---

### 4.11 `eval_configs.py` — Chấm điểm cấu hình

```bash
python scripts/eval_configs.py \
  --gold data/labels/labels_v1.jsonl \
  --pred reports/pred_A.jsonl reports/pred_E.jsonl \
  --out reports/summary.json
```

Tính P/R/F1 (tổng + per-family) và gain E vs B. Ghi `summary.json`.

---

### 4.12 `build_report.py` — Sinh báo cáo

```bash
python scripts/build_report.py
```

Sinh `paper_stats.json`, `BAO-CAO-CHI-SO.md`, và 18 hình PNG trong `reports/figures/`.

---

### 4.13 `smoke_test.py` — Test nhanh không GPU

```bash
python scripts/smoke_test.py
```

Chạy cả 6 cấu hình A-G với `MockLLM` trên `demo_labels.jsonl`. Dùng để kiểm tra code không cần GPU.

---

### 4.14 `kaggle_train.py` — Train trên Kaggle

```bash
python scripts/kaggle_train.py
```

Script one-shot cho Kaggle: clone repo, chạy preflight, train 4 adapter, nén vào `slatriage_adapters.zip`.

---

### 4.15 `kaggle_eval.py` — Eval trên Kaggle

```bash
python scripts/kaggle_eval.py --configs E,B
```

Chạy sau `kaggle_train.py`. Tìm `labels_v1.jsonl` và `adapters`, chạy cấu hình (mặc định E,B để vừa quota 3h Kaggle).

---

## 5. Data pipeline

### 5.1 Luồng Curated

```
SmartBugs Curated
    │ git clone → data/raw/smartbugs-curated/
    │
    ├── run_slither_batch.py → data/raw/slither_json/*.slither.json
    │
    ├── build_labels.py:
    │   ├── normalize_detectors()      → alerts thô
    │   ├── assign_family()            → gán họ R/A/C
    │   ├── match_alert(multi_hit="unknown") → keep/drop/unknown
    │   └── → data/labels/labels_v1.jsonl
    │
    ├── dataset.py::export_sft_jsonl() → data/sft/sft_{R,A,C}.jsonl
    └── dataset.py::export_judge_sft() → data/sft/sft_J.jsonl
```

**Số liệu (Curated):**
- 141/143 file compile được
- 343 alert R/A/C (112 hợp đồng)
- R: 36 keep / 123 drop / 8 unknown
- A: 14 keep / 53 drop / 11 unknown
- C: 61 keep / 13 drop / 24 unknown

### 5.2 Luồng SolidiFI

```
SolidiFI-benchmark
    │ git clone → data/raw/SolidiFI-benchmark/
    │
    ├── prepare_solidifi.py:
    │   ├── iter_solidifi_contracts() → 4 thư mục RAC
    │   ├── run_slither_json()        → data/raw/solidifi_slither/
    │   ├── load_buglog()             → nhãn từ BugLog_N.csv
    │   ├── match_alert(multi_hit="keep") → keep/drop (không có unknown)
    │   └── → data/labels/labels_solidifi.jsonl
    │
    ├── export_sft_jsonl() → data/sft/sft_solidifi_{R,A,C}.jsonl
    └── export_judge_sft() → data/sft/sft_solidifi_J.jsonl
```

**Số liệu (SolidiFI):**
- 200/200 file compile được
- 6955 alert R/A/C
- R: 1385 keep / 303 drop / 0 unknown
- A: 1933 keep / 2403 drop / 0 unknown
- C: 923 keep / 8 drop / 0 unknown (**cảnh báo:** C drop quá ít, LoRA-C sẽ bias keep)

### 5.3 Gộp combined

```
data/sft/sft_*.jsonl (Curated)
            +
data/sft/sft_solidifi_*.jsonl (SolidiFI)
            │
            ▼  merge_sft_jsonl() - Curated trước, SolidiFI sau, khử trùng lặp
            │
data/sft/combined/sft_*.jsonl
```

**Số liệu (combined):**

| File | R | A | C | J |
|---|---|---|---|---|
| Curated only | 159 | 67 | 74 | 111 |
| SolidiFI only | 1688 | 4336 | 931 | 522 |
| Combined | 1847 | 4403 | 1005 | 633 |

### 5.4 Format dữ liệu SFT

**Mẫu chuyên gia (R/A/C):**

```json
{
  "messages": [
    {"role": "system", "content": "You are expert R (Reentrancy)..."},
    {"role": "user", "content": "{\"alert_id\": \"...\", \"detector\": \"reentrancy-eth\", ...}"},
    {"role": "assistant", "content": "{\"alert_id\": \"...\", \"decision\": \"keep\", \"line\": 42, \"reason\": \"Labeled keep for family R.\"}"}
  ],
  "alert_id": "...",
  "family": "R",
  "label": "keep",
  "split": "curated"
}
```

**Mẫu Judge:**

```json
{
  "messages": [
    {"role": "system", "content": "You are Judge. Do not invent findings..."},
    {"role": "user", "content": "[{\"alert_id\": \"...\", \"detector\": \"...\", \"label\": \"keep\"}...]"},
    {"role": "assistant", "content": "{\"findings\": [...], \"invented_count\": 0}"}
  ]
}
```

---

## 6. Cấu hình

### 6.1 `configs/detectors_map.yaml`

Ánh xạ detector Slither → họ chuyên gia.

**Họ R** (Reentrancy / luồng ether):
- `reentrancy-eth`, `reentrancy-no-eth`, `reentrancy-benign`, `reentrancy-events`, `reentrancy-unlimited-gas`, `eth-send`

**Họ A** (Access control):
- `tx-origin`, `controlled-array-length`, `suicidal`, `arbitrary-send-eth`, `arbitrary-send`

**Họ C** (Unchecked call / delegatecall):
- `unchecked-lowlevel`, `unchecked-send`, `unchecked-transfer`, `controlled-delegatecall`, `delegatecall-loop`

**Họ O** (phụ, chưa đủ mẫu):
- `timestamp`, `tautology`, `unused-return`

**Cài đặt khớp dòng:**
- `line_window: 5` — cửa sổ ±5 dòng
- `unknown_if_ambiguous: true` — nhiều nhãn khớp → unknown (Curated)

**Lưu ý:** Detector không có trong map (ví dụ: `solc-version`, `naming-convention`) bị loại khỏi thang chính.

---

### 6.2 `configs/closed_list.yaml`

10 hạng DASP cho ma trận đóng.

| ID | Hạng | Họ mặc định | SWC |
|---|---|---|---|
| `reentrancy` | Reentrancy | R | SWC-107 |
| `access_control` | Access Control | A | SWC-115, SWC-105 |
| `unchecked_low_calls` | Unchecked Low Level Calls | C | SWC-104 |
| `arithmetic` | Arithmetic | null | SWC-101 |
| `bad_randomness` | Bad Randomness | null | — |
| `denial_of_service` | Denial of Service | null | — |
| `front_running` | Front Running | null | — |
| `time_manipulation` | Time Manipulation | null | SWC-116 |
| `short_addresses` | Short Addresses | null | — |
| `other` | Other | O | — |

Các hạng có `family_default: null` không có họ R/A/C tương ứng → luôn `ABSENT` trong ma trận.

**Ngưỡng lập họ mới** (ghi tay, code không đọc):
- `min_keep_to_open_family: 25`
- `min_drop_to_open_family: 25`

---

### 6.3 `configs/models.yaml`

```yaml
council_base:
  id: Qwen/Qwen2.5-Coder-7B-Instruct
  quantization: 4bit  # QLoRA NF4

baseline_g:
  id: deepseek-ai/DeepSeek-R1-Distill-Qwen-14B
  train: false

inference:
  temperature: 0.0    # Nhiệt độ 0 cho tất cả cấu hình
  max_new_tokens: 512

hardware_notes:
  min_vram_gb_qlora_7b: 10
  min_vram_gb_infer_14b_4bit: 12
  seed: 0

lora:
  r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  target_modules: [q_proj, v_proj]
```

**Lưu ý:** Code chỉ đọc khối `lora`. Các trường `council_base`, `baseline_g`, `inference`, `hardware_notes` được ghi cứng trong scripts.

---

## 7. Testing

### 7.1 Chạy test

```bash
python -m pytest -q
# hoặc test không cần GPU:
python scripts/smoke_test.py
```

### 7.2 Các file test

#### `tests/test_families.py`
- `test_assign_family_rac`: Kiểm tra gán họ cho R/A/C/O/None
- `test_coverage_absent_when_no_alert`: Kiểm tra logic `coverage_cell()`
- `test_matrix_on_demo`: Kiểm tra ma trận trên `demo_labels.jsonl`
- `test_matrix_includes_empty_contract`: Contract không có alert → tất cả ABSENT

#### `tests/test_labels.py`
- `test_dasp_map`: Kiểm tra `DASP_TO_FAMILY` mapping
- `test_keep_same_family_near_line`: Alert R gần dòng nhãn R → keep
- `test_drop_when_family_differs`: Alert R gần dòng nhãn A → drop
- `test_snap_solc_and_stem`: Kiểm tra `snap_solc()` và `slither_stem()`
- `test_multi_hit_keep_for_solidifi`: `multi_hit="keep"` cho SolidiFI
- `test_make_alert_id_unique`: ID không trùng lặp
- `test_normalize_detectors_tx_origin`: Làm phẳng JSON Slither

#### `tests/test_metrics.py`
- `test_binary_prf_keep`: Tính P/R/F1 cơ bản
- `test_relative_gain`: Tính gain tương đối
- `test_score_aligned_per_family`: Ghép pred với gold, bỏ unknown, tính per-family

#### `tests/test_sft.py`
- `test_compact_and_validate_sft`: Cắt mô tả/snippet, validate row
- `test_bundled_sft_files`: Kiểm tra SFT files trong repo
- `test_merge_sft_keeps_split`: Gộp Curated + SolidiFI giữ trường `split`
- `test_train_cli_prepare_only`: CLI `--prepare-only` không cần CUDA

#### `tests/test_smoke.py`
- `test_hf_backends_share_one_pool`: Nhiều HuggingFaceLLM cùng model → cùng pool
- `test_extract_json`: Bóc JSON từ ```json blocks
- `test_config_a_keeps_all_scoped`: Config A giữ tất cả alert RAC
- `test_single_shot_chunks_many_alerts`: Chia alert > 4 thành chunks
- `test_judge_accepts_list_json`: Judge xử lý khi model trả array
- `test_judge_chunks_many_alerts`: Judge chia > 6 alerts thành chunks
- `test_mock_council_e`: Config E với MockLLM

#### `tests/test_solidifi.py`
- `test_folder_map`: Kiểm tra FOLDER_TO_FAMILY
- `test_buglog_and_keep_if_present`: Đọc BugLog, khớp nhãn → keep
- `test_garbled_csv_type_ignored`: Cột `bug type` garbled được bỏ qua

#### `tests/test_resume.py`
- `test_train_pins_single_gpu`: `_train_device_map()` trả về `{"": 0}`
- `test_strip_bf16_to_fp32`: Chuyển BF16 params sang FP32
- `test_disable_amp_clears_flags`: `_disable_amp()` xóa fp16/bf16 flags
- `test_adapter_complete_and_latest_ckpt`: Kiểm tra adapter hoàn chỉnh, tìm checkpoint mới nhất
- `test_train_cli_resume_skip`: Adapter đã xong → CLI bỏ qua mà không cần CUDA

#### `tests/test_report.py`
- `test_render_dataset_and_eval_figures`: Vẽ đủ 18 hình từ payload mẫu
- `test_write_report_makes_curated_figures`: Sinh báo cáo tạo được các hình cơ bản

### 7.3 Trạng thái test hiện tại

**50 pass, 9 fail** (trên máy không GPU với commit `fc4d4ee`):
- 6 fail trong `tests/test_leakage.py` (file chưa commit) — test các tính năng chưa có trong code.
- 3 fail trong `test_resume.py` và `test_train_ready.py` — do môi trường thiếu torch CUDA.

---

## 8. Kết quả (ketqua/)

### 8.1 `ketqua/chi_so/`

| File | Nội dung |
|---|---|
| `stats.md` | Thống kê nhãn Curated: 343 alert, R/A/C keep/drop/unknown |
| `coverage_matrix.jsonl` | Ma trận coverage (contract × DASP category) |
| `coverage_matrix.summary.json` | Tóm tắt ma trận theo category |
| `holdout_sources.json` | 34 hợp đồng Curated dùng làm hold-out (30%, seed 0) |
| `sft_audit.json` | Kết quả kiểm tra SFT (đã cũ so với combined hiện tại) |

### 8.2 `ketqua/du_doan/`

| File | Nội dung |
|---|---|
| `pred_A.jsonl` | Dự đoán cấu hình A (Slither baseline: mọi alert = keep) |
| `pred_A.report.json` | Báo cáo cấu hình A: judge.invented_count, etc. |
| `pred_E.jsonl` | Dự đoán cấu hình E (hệ đề xuất: 3 LoRA + LoRA Judge) |
| `pred_E.report.json` | Báo cáo cấu hình E |

**Lưu ý:** Chưa có kết quả F1 từ các cấu hình B–G. Adapters chưa được train, nên `pred_E.jsonl` chưa thể là kết quả thật.

---

## 9. Quy trình triển khai

### 9.1 Cài đặt môi trường

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# hoặc: source .venv/bin/activate  # Linux/macOS

pip install -r requirements.txt
pip install slither-analyzer solc-select
```

Cách cài gói kiểu development:
```bash
pip install -e ".[train,dev]"
```

### 9.2 Chạy thử không cần GPU

```bash
python scripts/smoke_test.py
python -m pytest -q
```

### 9.3 Quy trình đầy đủ

**Bước 0: Kiểm tra GPU**
```bash
python scripts/check_env.py
nvidia-smi
```

**Bước 1: Clone dữ liệu thô**
```bash
cd data/raw
git clone https://github.com/smartbugs/smartbugs-curated.git
# Tùy chọn: SolidiFI
# git clone https://github.com/smartbugs/SolidiFI-benchmark.git
cd ../..
```

**Bước 2: Chạy Slither thử 20 file**
```bash
python scripts/run_slither_batch.py \
  --input data/raw/smartbugs-curated/dataset \
  --out data/raw/slither_json \
  --limit 20
```

**Bước 3: Dựng nhãn Curated**
```bash
python scripts/build_labels.py \
  --slither-dir data/raw/slither_json \
  --vuln-json data/raw/smartbugs-curated/vulnerabilities.json \
  --map configs/detectors_map.yaml \
  --out data/labels/labels_v1.jsonl
```

**Bước 4: (Tùy chọn) Tích hợp SolidiFI**
```bash
# Thử 2 file/loại
python scripts/prepare_solidifi.py --limit-per-type 2
# Chạy đủ + tạo combined
python scripts/prepare_solidifi.py --export-sft
```

**Bước 5: Kiểm tra trước train**
```bash
python scripts/audit_sft.py
python scripts/preflight.py --require-cuda
```

**Bước 6: Train 4 adapter (cần GPU ≥ 10GB VRAM)**
```bash
python scripts/train_lora.py --all --do-train
```

**Bước 7: Chạy hội đồng và báo cáo**
```bash
# Chạy cấu hình A (không cần GPU)
python scripts/run_council.py \
  --alerts data/labels/labels_v1.jsonl \
  --config A --backend mock \
  --out reports/pred_A.jsonl

# Chạy cấu hình E (cần adapter đã train)
python scripts/run_council.py \
  --alerts data/labels/labels_v1.jsonl \
  --config E --backend hf \
  --adapter-r adapters/R \
  --adapter-a adapters/A \
  --adapter-c adapters/C \
  --adapter-j adapters/J \
  --out reports/pred_E.jsonl

# Chấm điểm
python scripts/eval_configs.py \
  --gold data/labels/labels_v1.jsonl \
  --pred reports/pred_A.jsonl reports/pred_E.jsonl

# Sinh báo cáo đầy đủ
python scripts/build_report.py
```

### 9.4 Chạy trên Kaggle (GPU T4)

**Train:**
1. Mở `notebooks/kaggle_train.ipynb`
2. Bật GPU T4 và Internet
3. Run All → `slatriage_adapters.zip` trong Output

**Eval:**
1. Mở `notebooks/kaggle_eval.ipynb`
2. Add Data: `labels_v1.jsonl` + thư mục `adapters` hoặc file zip
3. Run All → `reports/` trong Output

Mặc định chỉ chạy `--configs E,B` để vừa quota 3h Kaggle. Muốn đủ: `B,C,D,E,E_noR,G`.

---

## 10. Danh mục API quan trọng

### 10.1 Module `slatriage` (public API)

```python
from slatriage import Alert, ExpertDecision, JudgeOutput, run_config, assign_family

# Chạy một cấu hình
report = run_config(
    "E",
    alerts,          # list[Alert]
    map_path=Path("configs/detectors_map.yaml"),
    base_llm=llm,    # LLMBackend (MockLLM hoặc HuggingFaceLLM)
)
```

### 10.2 Các hàm xử lý dữ liệu

```python
from slatriage.families import assign_family
from slatriage.label_match import match_alert
from slatriage.coverage import build_matrix, coverage_cell
from slatriage.slither_runner import run_slither_json, normalize_detectors, make_alert_id
from slatriage.io_utils import read_jsonl, write_jsonl, write_json
```

### 10.3 Training API

```python
from slatriage.train_qlora import (
    train_one_role,     # Train một vai R/A/C/J
    adapter_complete,   # Kiểm tra adapter đã lưu
    latest_checkpoint,  # Tìm checkpoint mới nhất
    default_sft_dir,    # Chọn thư mục SFT (combined hoặc curated)
    find_sft,           # Tìm file SFT cho vai role
)
```

### 10.4 LLM Backends

```python
from slatriage.llm import MockLLM, HuggingFaceLLM, get_hf_pool, release_hf_pools

# MockLLM: cho test, không cần GPU
llm = MockLLM()

# HuggingFaceLLM: dùng thật với adapter
llm_r = HuggingFaceLLM(
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    adapter_path="adapters/R",
    adapter_name="R"
)
# Hoán đổi adapter thay vì nạp lại model (tiết kiệm VRAM)
llm_a = HuggingFaceLLM("Qwen/Qwen2.5-Coder-7B-Instruct", adapter_path="adapters/A", adapter_name="A")
# llm_r._pool is llm_a._pool  → True (cùng pool, cùng model)
```

### 10.5 Metrics

```python
from slatriage.metrics import binary_prf, score_aligned, relative_gain, invent_rate

# Tính P/R/F1
metrics = binary_prf(y_true, y_pred)
# → {"precision": 0.x, "recall": 0.x, "f1": 0.x, "tp": n, "fp": n, "fn": n, "tn": n}

# So sánh pred với gold (per-family)
result = score_aligned(gold_list, pred_list)
# → {"precision": x, "recall": x, "f1": x, "n_scored": n, "by_family": {"R": {...}, "A": {...}, "C": {...}}}

# Gain tương đối
gain = relative_gain(0.23, 0.20)  # → 0.15 (15%)
```

---

## 11. Hạn chế đã biết

### 11.1 Hold-out chưa thật sự tách

`holdout_sources.json` chỉ được `report.py` dùng để chấm điểm riêng. Các hàm export SFT không loại các file hold-out. Cả F1 tổng lẫn F1 hold-out hiện **không phải** số đo trên dữ liệu chưa thấy.

### 11.2 Lệch định dạng SFT Judge vs runtime

Lúc train, Judge thấy `label` đúng. Lúc chạy, Judge nhận quyết định của chuyên gia (không có nhãn). Mẫu train không phản ánh đúng điều kiện inference.

### 11.3 Khớp nhãn có thể "keep" chéo hạng

21/111 alert keep trong `labels_v1.jsonl` khớp nhãn thuộc hạng không có họ (bad_randomness, time_manipulation...). Kết quả "keep" chưa đúng hẳn định nghĩa "cùng họ".

### 11.4 Mất cân bằng nhãn

- Họ C: 13 drop Curated + 8 drop SolidiFI → LoRA-C sẽ bias keep.
- Họ A Curated: chỉ 14 keep.
- SolidiFI là bug bơm nhân tạo (solc 0.4) → model có thể học thuộc mẫu chữ.

### 11.5 Alert bị bỏ sót không bị phạt

`score_aligned` chỉ chấm alert có trong file pred. Alert bị bỏ sót không được tính là FN.

### 11.6 Chưa có kết quả F1

Repo hiện **chưa có con số F1** nào của các cấu hình B–G. Adapters chưa được train.

---

*Tài liệu sinh tự động từ source code — cập nhật 2026-12-01.*
