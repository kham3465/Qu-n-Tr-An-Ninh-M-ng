# SlaTriage — Hội đồng LLM + LoRA phân xử cảnh báo Slither

> **Một câu:** SlaTriage nhận danh sách cảnh báo (alert) mà công cụ phân tích tĩnh **Slither** bắn ra trên hợp đồng Solidity, rồi dùng một "hội đồng" mô hình ngôn ngữ (3 chuyên gia + 1 Judge) để quyết định với **từng alert**: **keep** (lỗ thật, giữ lại) hay **drop** (cảnh báo giả, bỏ đi).

Tên gói Python: `slatriage` (phiên bản `0.1.0`, xem [pyproject.toml](pyproject.toml)).

README này được viết sau khi đọc toàn bộ mã nguồn trong repo (commit `fc4d4ee` cùng file chưa commit `tests/test_leakage.py`). Mọi con số bên dưới đều đếm trực tiếp từ file dữ liệu trong repo. Chỗ nào code và tài liệu cũ nói khác nhau thì README ghi rõ ở [mục 12](#12-trạng-thái-hiện-tại-và-hạn-chế-đã-biết).

---

## Mục lục

1. [Dự án giải quyết vấn đề gì?](#1-dự-án-giải-quyết-vấn-đề-gì)
2. [Các khái niệm cần biết](#2-các-khái-niệm-cần-biết)
3. [Vì sao chia 3 họ R / A / C](#3-vì-sao-chia-3-họ-r--a--c)
4. [Luồng xử lý tổng quan](#4-luồng-xử-lý-tổng-quan)
5. [Dữ liệu](#5-dữ-liệu)
6. [Chi tiết từng thành phần (module `src/slatriage`)](#6-chi-tiết-từng-thành-phần)
7. [Sáu cấu hình so sánh A–E–G](#7-sáu-cấu-hình-so-sánh-aeg)
8. [Huấn luyện QLoRA](#8-huấn-luyện-qlora)
9. [Chỉ số đánh giá và báo cáo](#9-chỉ-số-đánh-giá-và-báo-cáo)
10. [Cấu trúc thư mục](#10-cấu-trúc-thư-mục)
11. [Cài đặt và cách chạy](#11-cài-đặt-và-cách-chạy)
12. [Trạng thái hiện tại và hạn chế đã biết](#12-trạng-thái-hiện-tại-và-hạn-chế-đã-biết)

---

## 1. Dự án giải quyết vấn đề gì?

Slither là công cụ phân tích tĩnh cho Solidity. Chạy trên một hợp đồng, nó trả về nhiều cảnh báo, nhưng **nhiều cảnh báo trong số đó không phải lỗ thật** (false positive). Kiểm toán viên mất thời gian lọc. Ngược lại, nếu đưa mã cho một LLM tự tìm lỗ thì LLM dễ **bịa** (invent): bịa ra loại lỗ hoặc số dòng không có thật.

SlaTriage chọn một bài toán hẹp hơn: **phân xử (triage / adjudication) các alert đã có**, không phải tìm lỗ mới.

- **Đầu vào:** JSON của Slither (danh sách alert).
- **Đầu ra:** mỗi alert một quyết định `keep` hoặc `drop`.
- **Không làm:** viết detector mới, hay tự săn lỗ từ mã nguồn trống.

Hội đồng gồm 4 vai:

| Vai | Việc |
| --- | --- |
| **R** | Chuyên gia họ Reentrancy / luồng chuyển ether không an toàn |
| **A** | Chuyên gia họ Access control / `tx.origin` |
| **C** | Chuyên gia họ Unchecked call / `delegatecall` nguy hiểm |
| **J** (Judge) | Gộp ý kiến chuyên gia; chỉ được giữ những alert mà chuyên gia đã `keep`, **cấm bịa** finding mới |

Mỗi vai là **một adapter LoRA** riêng, học trên cùng một model nền `Qwen/Qwen2.5-Coder-7B-Instruct`.

---

## 2. Các khái niệm cần biết

| Khái niệm | Nghĩa trong code |
| --- | --- |
| **Detector** | Tên quy tắc Slither, ví dụ `reentrancy-eth`, `tx-origin`. Chỉ dùng để **xếp họ**, không phải thứ được phán keep/drop. |
| **Alert** | Một lần detector bắn: `detector` + file + danh sách dòng + mô tả. Lớp `Alert` ở [schema.py](src/slatriage/schema.py). |
| **Họ (family)** | `R`, `A`, `C` (thang chính) hoặc `O` (thang phụ). Gán theo bảng [configs/detectors_map.yaml](configs/detectors_map.yaml), **LLM không tự chọn họ**. |
| **keep** | Nhãn "lỗ thật". Khi dựng nhãn: alert khớp **đúng một** nhãn người trong cửa sổ ±5 dòng. |
| **drop** | Nhãn "cảnh báo giả". Alert không khớp nhãn người nào. |
| **unknown** | Alert không có dòng, hoặc khớp **nhiều** nhãn người (với Curated). Bị loại khỏi tập học và khỏi phép tính F1. |
| **invent** | Finding của Judge **không** nằm trong danh sách `keep` của chuyên gia. Đếm bằng `invent_count()` ở [pipeline.py](src/slatriage/pipeline.py). |
| **Ma trận đóng / coverage** | Mỗi cặp (hợp đồng × hạng DASP) nhận một ô `KEEP` / `DROP` / `ABSENT` / `UNKNOWN`. `ABSENT` nghĩa là Slither không bắn alert nào cho hạng đó, nên cấm ghi `KEEP`. |
| **DASP** | 10 hạng lỗ của DASP Top 10, liệt kê ở [configs/closed_list.yaml](configs/closed_list.yaml). |

---

## 3. Vì sao chia 3 họ R / A / C

Phần này tóm lại lập luận thiết kế mà nhóm đã ghi trong README cũ và trong [configs](configs/).

Một họ chỉ được lập khi đủ cả 4 điều kiện:

1. Slither **sinh được alert** cho loại lỗ đó.
2. SmartBugs Curated có **nhãn người** cùng loại, gần dòng, và có cả keep lẫn drop.
3. **Câu hỏi "có phải cảnh báo giả không?" khác** với các họ đã có. Nếu cùng một câu hỏi thì gộp vào một họ.
4. Đủ mẫu sau khi loại `unknown`. Ngưỡng ghi trong `closed_list.yaml` là `min_keep_to_open_family: 25` và `min_drop_to_open_family: 25`. Code hiện **không đọc** hai ngưỡng này; chúng chỉ là quy ước ghi tay.

Bảng detector → họ (đúng như [detectors_map.yaml](configs/detectors_map.yaml)):

| Họ | Câu hỏi | Detector Slither |
| --- | --- | --- |
| **R** | Gọi ra ngoài / chuyển ether trước khi cập nhật state: lỗ hay vô hại? | `reentrancy-eth`, `reentrancy-no-eth`, `reentrancy-benign`, `reentrancy-events`, `reentrancy-unlimited-gas`, `eth-send` |
| **A** | Quyền gọi / xác thực / gửi ether có bị kiểm sai không? | `tx-origin`, `controlled-array-length`, `suicidal`, `arbitrary-send-eth`, `arbitrary-send` |
| **C** | Có bỏ qua giá trị trả về, hoặc `delegatecall` tới đích nguy hiểm không? | `unchecked-lowlevel`, `unchecked-send`, `unchecked-transfer`, `controlled-delegatecall`, `delegatecall-loop` |
| **O** (phụ) | Có tín hiệu nhưng chưa đủ để lập họ | `timestamp`, `tautology`, `unused-return` |

Detector không có trong bảng (ví dụ `solc-version`, `naming-convention`) bị loại khỏi thang, không học và không tính F1. Họ `O` chỉ dùng khi gọi `assign_family(..., allow_other=True)` (trong `ingest_sol.py`, `assign_families.py`). Lúc dựng nhãn và chạy hội đồng, code dùng `allow_other=False`, nên alert họ O bị bỏ qua.

**Vì sao Judge không phải "họ thứ 4":** Judge không phán một loại lỗ. Việc của Judge là gộp ý kiến và không cho finding nằm ngoài danh sách keep của chuyên gia.

---

## 4. Luồng xử lý tổng quan

```text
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

Trong hệ đầy đủ (cấu hình **E**), một hợp đồng đi qua như sau:

1. Mỗi alert được giao cho **đúng một** chuyên gia theo họ của nó. Chuyên gia trả về JSON `{"alert_id", "decision": "keep"|"drop", "line", "reason"}`.
2. Judge nhận toàn bộ quyết định của chuyên gia cùng danh sách alert gốc, rồi trả về `{"findings": [...], "invented_count": n}`.
3. Quyết định cuối: alert nào có `alert_id` nằm trong `findings` của Judge (với `decision == "keep"`) thì là `keep`, còn lại là `drop`.
4. `invented_count` **không lấy theo lời Judge tự khai**. Code tự tính lại bằng `invent_count()`: đếm các finding của Judge không khớp `alert_id`, và cũng không khớp cặp (detector, line), với keep của chuyên gia.

---

## 5. Dữ liệu

### 5.1. Nguồn

| Bộ dữ liệu | Vai trò | Cách lấy |
| --- | --- | --- |
| **SmartBugs Curated** | Nhãn người (`vulnerabilities.json`). Đây là tập **F1 chính**. | `git clone https://github.com/smartbugs/smartbugs-curated.git` vào `data/raw/` |
| **SolidiFI-benchmark** | Lỗ **bơm nhân tạo**, chỉ lấy 4 thư mục thuộc R/A/C. Là **tập học phụ**, không vào F1 chính. | Clone vào `data/raw/SolidiFI-benchmark` |
| LLMSmartAuditTool, Web3Bugs | Được nhắc trong [data/raw/README.md](data/raw/README.md) và docs như hướng mở rộng. **Chưa có code nào xử lý** hai bộ này. | — |

`data/raw/` bị `.gitignore`, nên trong repo không có dữ liệu thô và JSON Slither.

### 5.2. Nhãn Curated: `data/labels/labels_v1.jsonl` (có trong git)

Theo [data/labels/stats.md](data/labels/stats.md): Slither chạy được 141/143 file. Hai file `reentrancy_bonus.sol` và `reentrancy_cross_function.sol` lỗi assert của Slither 0.11.

Đếm trực tiếp trên file: **343 alert R/A/C** thuộc **112 hợp đồng**.

| Họ | keep | drop | unknown |
| --- | ---: | ---: | ---: |
| R | 36 | 123 | 8 |
| A | 14 | 53 | 11 |
| C | 61 | 13 | 24 |

Số alert theo detector: `unchecked-lowlevel` 56, `reentrancy-unlimited-gas` 53, `controlled-array-length` 41, `reentrancy-eth` 39, `unchecked-send` 36, `arbitrary-send-eth` 32, `reentrancy-events` 31, `reentrancy-benign` 29, `reentrancy-no-eth` 15, `controlled-delegatecall` 3, `suicidal` 3, `unchecked-transfer` 3, `tx-origin` 2.

Mỗi dòng nhãn có các trường: `alert_id`, `detector`, `impact`, `confidence`, `description`, `lines`, `source` (ví dụ `dataset/reentrancy/simple_dao.sol`), `family`, `label`, `source_slither`, `snippet` (đoạn mã quanh alert, ±3 dòng, có đánh số dòng) và `curated_categories`.

`alert_id` có dạng `<thư-mục-cha>_<tên-file>__<detector>_<chỉ-số>`. Hàm sinh là `make_alert_id()`, và chỉ số là thứ tự của alert trong JSON Slither của file đó.

### 5.3. Nhãn SolidiFI (không có trong git)

`labels_solidifi.jsonl` bị `.gitignore`. Số liệu lấy từ [data/labels/stats_solidifi.md](data/labels/stats_solidifi.md) và [solidifi_gates.json](data/labels/solidifi_gates.json): 200 file, 6955 alert R/A/C, Slither chạy được 100%.

| Họ | keep | drop | unknown |
| --- | ---: | ---: | ---: |
| R | 1385 | 303 | 0 |
| A | 1933 | 2403 | 0 |
| C | 923 | 8 | 0 |

Họ C chỉ có 8 mẫu drop, nên LoRA-C sẽ có xu hướng luôn `keep`.

### 5.4. Tập SFT (có trong git)

Số dòng đếm trực tiếp:

| File | R | A | C | J |
| --- | ---: | ---: | ---: | ---: |
| `data/sft/sft_*.jsonl` (chỉ Curated) | 159 | 67 | 74 | 111 |
| `data/sft/sft_solidifi_*.jsonl` | 1688 | 4336 | 931 | 522 |
| `data/sft/combined/sft_*.jsonl` (gộp, **dùng để train mặc định**) | 1847 | 4403 | 1005 | 633 |

Phân bố trong `combined`:

- R: Curated 36 keep / 123 drop; SolidiFI 1385 keep / 303 drop.
- A: Curated 14 keep / 53 drop; SolidiFI 1933 keep / 2403 drop.
- C: Curated 61 keep / 13 drop; SolidiFI 923 keep / 8 drop.

### 5.5. Các file nhãn khác

- [holdout_sources.json](data/labels/holdout_sources.json): 34 hợp đồng Curated (30%, seed 0), chứa 120 alert. Dùng cho báo cáo "F1 trên hold-out" (xem hạn chế ở mục 12).
- [demo_labels.jsonl](data/labels/demo_labels.jsonl): 4 alert giả để smoke test.
- [schema.example.jsonl](data/labels/schema.example.jsonl): ví dụ định dạng.

---

## 6. Chi tiết từng thành phần

Mọi module nằm trong [src/slatriage/](src/slatriage/).

### 6.1. Chạy Slither: [slither_runner.py](src/slatriage/slither_runner.py)

- `run_slither_json(sol_path, out_json, timeout=180, solc_version, solc_fallbacks)`:
  - Sao chép file `.sol` sang `%TEMP%/slatriage_slither/` với tên chỉ gồm ký tự ASCII, để solc/Slither chạy được trên Windows khi đường dẫn có dấu tiếng Việt.
  - Lần lượt thử từng bản solc (bản chính rồi các bản dự phòng). Mỗi lần thử: `solc-select install`, rồi `solc-select use <ver> --always-install`, rồi `slither <file> --json <tmp> --disable-color --solc-solcs-select <ver>`.
  - Coi là **thành công** khi JSON có `results` kiểu dict, hoặc có `success: true`, hoặc có ít nhất một detector. Slither trả mã thoát khác 0 vẫn được chấp nhận.
  - Ghi file JSON bọc với các khóa `success`, `error`, `results`, `detectors` (alert đã chuẩn hóa), `sol_path`, `solc`.
- `normalize_detectors()`: làm phẳng `results.detectors` của Slither. Mỗi detector thành một alert, với `lines` là hợp các dòng của mọi `elements`.
- `snippet_around()`: lấy đoạn mã ±3 dòng quanh alert.

**Chọn solc cho Curated** (`pick_solc_version()` trong [curated.py](src/slatriage/curated.py)), theo thứ tự ưu tiên:

1. `versions.csv` của SmartBugs.
2. Trường `pragma` trong `vulnerabilities.json`.
3. Dòng `pragma solidity` trong file.
4. Mặc định `0.4.25`.

Bản dự phòng do `snap_solc()` chọn theo nhánh phiên bản: 0.4 → `0.4.25`, 0.5 → `0.5.17`, 0.6 → `0.6.12`, 0.7 → `0.7.6`, 0.8 → `0.8.20`; sau cùng luôn thử thêm `0.4.25`.

### 6.2. Gán họ: [families.py](src/slatriage/families.py)

`assign_family(detector, mapping, allow_other=True)` trả về `R` / `A` / `C` nếu detector nằm trong bảng; `O` nếu detector nằm trong `other_detectors` và `allow_other=True`; ngoài ra trả về `None`. Một alert chỉ thuộc một họ.

### 6.3. Khớp nhãn: [label_match.py](src/slatriage/label_match.py)

`match_alert(alert, human_findings, line_window=5, family, multi_hit="unknown")`:

1. Alert không có dòng nào → `unknown`.
2. Lọc các nhãn người cùng họ với alert. Ánh xạ hạng → họ nằm trong `DASP_TO_FAMILY`: `reentrancy → R`, `access_control → A`, `unchecked_low_level_calls → C`.
3. Trong số đó, giữ các nhãn có ít nhất một dòng lệch không quá 5 dòng so với một dòng của alert.
4. Đúng 1 nhãn khớp → `keep`. Từ 2 nhãn trở lên → `unknown` với Curated, nhưng `keep` với SolidiFI (`multi_hit="keep"`, vì mỗi thư mục SolidiFI chỉ chứa một loại bug). Không khớp nhãn nào → `drop`.

### 6.4. Đọc nhãn SolidiFI: [solidifi.py](src/slatriage/solidifi.py)

Ánh xạ thư mục → họ: `Re-entrancy → R`, `tx.origin → A`, `Unchecked-Send → C`, `Unhandled-Exceptions → C`. Mỗi `buggy_N.sol` đi kèm `BugLog_N.csv`. Dòng bơm lỗi tính từ hai cột `loc` và `length`. Code cố ý **không dùng** cột `bug type` vì cột này bị lỗi chữ trong thư mục Re-entrancy.

### 6.5. Sinh dữ liệu học: [dataset.py](src/slatriage/dataset.py) và [prompts.py](src/slatriage/prompts.py)

- **Mẫu chuyên gia** (`export_sft_jsonl`): mỗi alert keep/drop của một họ thành một hội thoại 3 lượt:
  - `system`: vai chuyên gia của họ đó. Prompt có câu cấm phán loại lỗ của họ khác.
  - `user`: alert ở dạng JSON. Mô tả cắt còn 400 ký tự, snippet còn 500 ký tự.
  - `assistant`: `{"alert_id", "decision": <nhãn>, "line": <dòng đầu>, "reason": "Labeled <nhãn> for family <họ>."}`.
- **Mẫu Judge** (`export_judge_sft`): gom alert theo hợp đồng, mỗi khối tối đa 16 alert.
  - `user`: danh sách `{alert_id, detector, label}`.
  - `assistant`: `findings` gồm đúng các alert có nhãn keep, `invented_count: 0`.
- `merge_sft_jsonl`: nối Curated trước, SolidiFI sau, rồi khử trùng lặp theo (`alert_id`, `family`, `split`, `label`).
- `compact_alert`: cắt mô tả còn 800 ký tự và snippet còn 1200 ký tự để vừa `max_seq=2048`.

### 6.6. Ma trận đóng: [coverage.py](src/slatriage/coverage.py)

Với mỗi hợp đồng và mỗi hạng trong `closed_list.yaml`, ô được chọn theo thứ tự:

1. Có alert `keep` → `KEEP`.
2. Có `unknown` mà không có `drop` → `UNKNOWN`.
3. Có `drop` → `DROP`.
4. Có alert nhưng không thuộc ba trường hợp trên → `UNKNOWN`.
5. Không có alert → `ABSENT`.

Alert được gán vào hạng qua `family_default` của hạng đó: R → `reentrancy`, A → `access_control`, C → `unchecked_low_level_calls`. Các hạng khác (arithmetic, bad_randomness, front_running…) không có họ R/A/C tương ứng, nên luôn là `ABSENT`. Khi có `vulnerabilities.json`, mọi hợp đồng Curated đều được đưa vào ma trận, kể cả hợp đồng không có alert nào.

### 6.7. Tác tử và backend LLM: [agents.py](src/slatriage/agents.py) và [llm.py](src/slatriage/llm.py)

- `ExpertAgent.decide()`: gọi LLM với `temperature=0`, `max_new_tokens=160`. Không đọc được JSON → `drop` (lý do ghi `parse_fail`). `decision` không hợp lệ cũng → `drop`.
- `JudgeAgent.merge()`: chia alert thành khối 6 cái mỗi lần gọi (`max_new_tokens=256`). Không đọc được JSON → **lấy lại nguyên các keep của chuyên gia** (`fallback_no_parse`). Chấp nhận cả trường hợp model trả về một mảng thay vì object.
- `single_shot_triage()` (dùng cho cấu hình B và G): một prompt cho cả danh sách, mỗi lần 4 alert. Lỗi đọc JSON → mọi alert trong khối là `drop`.
- `extract_json_object()`: bóc khối ```` ```json ```` nếu có, rồi tìm object `{…}` hoặc mảng `[…]` đầu tiên.
- `MockLLM`: backend giả, tất định, dùng khi không có GPU. Chuyên gia giả `keep` nếu tên detector chứa `reentrancy` hoặc `tx-origin`, còn lại `drop`. Judge giả giữ đúng các keep của chuyên gia.
- `HFModelPool` / `HuggingFaceLLM`: mỗi `model_id` chỉ nạp **một** bản 4-bit (NF4, double quant, fp16 compute). Khi đổi vai, pool **hoán đổi adapter LoRA** (`load_adapter` / `set_adapter`) thay vì nạp lại 7B bốn lần, để vừa GPU T4 16 GB. Prompt đầu vào bị cắt ở 1536 token, hoặc 1024 token với model 14B/13B.

---

## 7. Sáu cấu hình so sánh A–E–G

Cài đặt trong [council.py](src/slatriage/council.py). Bộ chạy là [scripts/run_council.py](scripts/run_council.py), nhận `--backend mock|hf`.

| ID | Hệ thống | Câu hỏi cần trả lời |
| --- | --- | --- |
| **A** | Chỉ Slither: mọi alert R/A/C đều `keep`, không dùng model | Tool thô tốt đến đâu |
| **B** | Qwen2.5-Coder-7B, một prompt cho mọi alert, không LoRA | Mốc một LLM đơn |
| **C** | 4 vai chỉ bằng prompt, cùng model nền, không LoRA | Chia vai mà không học có ích không |
| **D** | 3 LoRA chuyên gia + Judge **chỉ prompt** (model nền) | Học Judge có giảm invent không (so với E) |
| **E** | 3 LoRA chuyên gia + **LoRA Judge** — hệ đề xuất | Hệ đầy đủ |
| **G** | `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`, một prompt, không LoRA | Học 3 họ có thắng một model lớn hơn mà không học không |
| `E_noR` | Như E nhưng chuyên gia R dùng model nền, không LoRA-R (ablation) | Bỏ LoRA-R thì F1 họ R có giảm không |

Mọi cấu hình đều chạy với nhiệt độ 0. `E_noR` không phải cấu hình riêng trong `council.py`: [after_train.py](scripts/after_train.py) chạy config `E` mà không truyền `--adapter-r`.

---

## 8. Huấn luyện QLoRA

Code ở [train_qlora.py](src/slatriage/train_qlora.py), lệnh chạy là [scripts/train_lora.py](scripts/train_lora.py).

| Tham số | Giá trị (mặc định trong code) |
| --- | --- |
| Model nền | `Qwen/Qwen2.5-Coder-7B-Instruct` (đổi bằng `--base` hoặc biến môi trường `SLATRIAGE_BASE`) |
| Lượng tử hóa | 4-bit NF4, double quant, compute fp16 |
| LoRA | `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=[q_proj, v_proj]` (đọc từ `configs/models.yaml`) |
| Epoch / LR | 2 epoch, `2e-4`, scheduler cosine, warmup 3% |
| Batch | 1 × gradient accumulation 8, gradient checkpointing |
| Độ dài chuỗi | `max_seq=2048` |
| Optimizer | `paged_adamw_8bit`; lỗi thì thử lại với `adamw_torch` |
| Validation | Tách ngẫu nhiên 10% (tối thiểu 8 mẫu) khi tập có từ 16 mẫu trở lên |
| Độ chính xác | **Tắt AMP**; tham số bf16 còn sót được ép sang fp32 (GPU T4 không có GradScaler cho BF16) |
| Dữ liệu | Mặc định là `data/sft/combined` nếu có đủ 4 file; nếu thiếu thì dùng `data/sft` |

- Thứ tự train khi dùng `--all`: R → A → C → J. Mỗi vai lưu vào `adapters/<vai>/`, kèm `train_meta.json` (loss, eval_loss, số mẫu…).
- **Resume** bật mặc định: vai đã train xong thì bỏ qua; vai đang dở thì nối tiếp từ `checkpoints/checkpoint-*` mới nhất. `--force` để train lại từ đầu.
- Code ép chạy trên 1 GPU (`CUDA_VISIBLE_DEVICES=0`) và đặt `ACCELERATE_MIXED_PRECISION=no`.
- Không có `--do-train` thì script chỉ chuẩn bị/kiểm tra SFT và không cần CUDA.

---

## 9. Chỉ số đánh giá và báo cáo

### 9.1. Chỉ số: [metrics.py](src/slatriage/metrics.py)

- `binary_prf()`: Precision / Recall / F1 với lớp dương là `keep`, kèm TP/FP/FN/TN.
- `score_aligned(gold, pred)`: ghép dự đoán với nhãn theo (`source`, `alert_id`); không ghép được thì thử theo `alert_id` (chỉ khi `alert_id` là duy nhất). Bỏ nhãn `unknown`. Tính tổng và tính riêng từng họ R/A/C.
- `relative_gain(p_E, p_B) = (p_E − p_B) / p_B`. Biểu đồ vẽ mốc kiểm 15% (theo [docs/metrics.md](docs/metrics.md)).
- `invent_rate()`: tỷ lệ invent trên số finding.

### 9.2. Báo cáo: [report.py](src/slatriage/report.py) và [charts.py](src/slatriage/charts.py)

[scripts/after_train.py](scripts/after_train.py) và [scripts/build_report.py](scripts/build_report.py) sinh ra:

- `reports/paper_stats.json`: mọi số liệu (nhãn, SFT, coverage, P/R/F1 từng cấu hình, invent, gain E vs B, loss train, hold-out).
- `reports/BAO-CAO-CHI-SO.md`: bảng tóm tắt.
- `reports/figures/fig01…fig18.png` (**18 hình**), cùng `manifest.json`. Hình nào thiếu dữ liệu đầu vào thì code vẫn vẽ một ảnh "Waiting: …" để bộ hình luôn đủ.

| Hình | Nội dung | Cần dữ liệu |
| --- | --- | --- |
| fig01 / fig02 | keep/drop/unknown theo họ (Curated / SolidiFI) | labels |
| fig03 | Số mẫu SFT: Curated + phần SolidiFI | `data/sft` |
| fig04 | Số keep theo detector | labels_v1 |
| fig05 / fig15 | Ma trận coverage / tỷ lệ ABSENT theo hạng | labels_v1 |
| fig06 / fig07 | P/R/F1 theo cấu hình / F1 theo họ | `pred_*.jsonl` |
| fig08 | invent ở C/D/E | `pred_*.report.json` |
| fig09 | Gain E so với B | pred_B + pred_E |
| fig10 | Ablation bỏ LoRA-R | pred_E + pred_E_noR |
| fig11 / fig17 | Train loss / validation loss | `adapters/*/train_meta.json` |
| fig12 / fig14 | TP/FP/FN / ma trận nhầm lẫn | `pred_*.jsonl` |
| fig13 | Tỷ lệ keep theo họ (Curated so với SolidiFI) | labels |
| fig16 / fig18 | Chia file hold-out / F1 trên hold-out | holdout_sources.json + pred |

---

## 10. Cấu trúc thư mục

```text
.
├── configs/
│   ├── detectors_map.yaml   # detector → họ R/A/C (+ O), cửa sổ khớp dòng = 5
│   ├── closed_list.yaml     # 10 hạng DASP cho ma trận đóng
│   └── models.yaml          # model nền, model G, tham số LoRA
├── data/
│   ├── raw/                 # (gitignore) Curated, SolidiFI, JSON Slither
│   ├── labels/              # labels_v1.jsonl, holdout, stats, demo
│   └── sft/                 # SFT Curated, SolidiFI, combined/
├── src/slatriage/           # thư viện chính (mục 6)
├── scripts/                 # các lệnh chạy (bảng dưới)
├── notebooks/               # kaggle_train.ipynb, kaggle_eval.ipynb
├── tests/                   # pytest
├── docs/                    # kế hoạch, metrics, outline bài báo
├── adapters/                # (gitignore) adapter LoRA sau khi train
└── reports/                 # (gitignore) pred, báo cáo, hình
```

| Script | Việc |
| --- | --- |
| [check_env.py](scripts/check_env.py) | In phiên bản torch/CUDA/transformers/peft/datasets/slither |
| [run_slither_batch.py](scripts/run_slither_batch.py) | Chạy Slither cho cả thư mục `.sol` (mặc định `--limit 20`) và ghi `summary.json` |
| [ingest_sol.py](scripts/ingest_sol.py) | Một file `.sol` → JSON Slither + `alerts.jsonl` đã gán họ |
| [prepare_curated.py](scripts/prepare_curated.py) | **Toàn bộ chuỗi Curated:** Slither → `labels_v1.jsonl` → `stats.md` → SFT R/A/C/J |
| [build_labels.py](scripts/build_labels.py) | Dựng nhãn từ JSON Slither có sẵn + `vulnerabilities.json` |
| [prepare_solidifi.py](scripts/prepare_solidifi.py) | SolidiFI → `labels_solidifi.jsonl`, `stats_solidifi.md`, `solidifi_gates.json`; thêm `--export-sft` để sinh SFT và gộp vào `combined/` |
| [merge_sft.py](scripts/merge_sft.py) | Gộp SFT Curated + SolidiFI vào `data/sft/combined` |
| [assign_families.py](scripts/assign_families.py) | Gán họ R/A/C/O cho một file alerts |
| [build_coverage.py](scripts/build_coverage.py) | Dựng ma trận coverage |
| [audit_sft.py](scripts/audit_sft.py) | Kiểm tra SFT (JSON hợp lệ, đúng họ, độ dài ≤ 12000 ký tự, hoặc ≤ 16000 với Judge); thoát mã 1 nếu lỗi |
| [preflight.py](scripts/preflight.py) | Kiểm tra trước khi train trên máy GPU |
| [train_lora.py](scripts/train_lora.py) | Train QLoRA một vai (`--role`) hoặc cả bốn (`--all --do-train`) |
| [run_council.py](scripts/run_council.py) | Chạy một cấu hình A–G, ghi `pred_X.jsonl` và `pred_X.report.json` |
| [eval_configs.py](scripts/eval_configs.py) | Chấm nhiều file pred so với nhãn, ghi `summary.json` |
| [after_train.py](scripts/after_train.py) | Chạy baseline A (+ B…G nếu có `--run-hf`), rồi sinh báo cáo và hình |
| [build_report.py](scripts/build_report.py) | Chỉ sinh báo cáo và hình từ dữ liệu đang có |
| [kaggle_train.py](scripts/kaggle_train.py) / [kaggle_eval.py](scripts/kaggle_eval.py) | Bản chạy một lệnh trên Kaggle (mục 11.4) |
| [smoke_test.py](scripts/smoke_test.py) | Chạy cả 6 cấu hình bằng `MockLLM` trên `demo_labels.jsonl` |

---

## 11. Cài đặt và cách chạy

### 11.1. Môi trường

Yêu cầu Python ≥ 3.10.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install slither-analyzer solc-select   # chỉ cần nếu tự chạy Slither
```

- `requirements.txt` gồm cả torch/transformers/peft/trl/bitsandbytes và scikit-learn.
- `requirements-train.txt` là bản gọn mà notebook Kaggle cài: không có torch, có thêm matplotlib.
- Có thể cài kiểu gói: `pip install -e .[train,dev]`.

### 11.2. Chạy thử không cần GPU

```bash
python scripts/smoke_test.py
python -m pytest -q
```

### 11.3. Toàn bộ quy trình trên máy cục bộ

```bash
# 1. Dữ liệu thô
cd data/raw && git clone https://github.com/smartbugs/smartbugs-curated.git && cd ../..

# 2. Curated: Slither → nhãn → SFT  (--skip-slither nếu đã có JSON)
python scripts/prepare_curated.py

# 3. (tùy chọn) SolidiFI làm tập học phụ
python scripts/prepare_solidifi.py --limit-per-type 2   # chạy thử 2 file/loại
python scripts/prepare_solidifi.py --export-sft         # chạy đủ + gộp vào combined/

# 4. Kiểm tra trước khi train
python scripts/audit_sft.py
python scripts/preflight.py --require-cuda

# 5. Train 4 adapter (cần GPU, ≈ 10 GB VRAM theo models.yaml)
python scripts/train_lora.py --all --do-train

# 6. Chạy hội đồng + báo cáo
python scripts/after_train.py --run-hf                  # mọi cấu hình B, C, D, E, E_noR, G
python scripts/after_train.py --run-hf --configs E,B    # bản tối thiểu
```

Chạy riêng một cấu hình và chấm điểm:

```bash
python scripts/run_council.py --alerts data/labels/labels_v1.jsonl --config A --backend mock --out reports/pred_A.jsonl
python scripts/run_council.py --alerts data/labels/labels_v1.jsonl --config E --backend hf \
  --adapter-r adapters/R --adapter-a adapters/A --adapter-c adapters/C --adapter-j adapters/J \
  --out reports/pred_E.jsonl
python scripts/eval_configs.py --gold data/labels/labels_v1.jsonl --pred reports/pred_A.jsonl reports/pred_E.jsonl
```

### 11.4. Chạy trên Kaggle (GPU T4)

1. **Train:** mở [notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb), bật GPU T4 và Internet, rồi Run All. Notebook `git clone` repo `https://github.com/kham3465/Qu-n-Tr-An-Ninh-M-ng.git`, chạy `preflight.py`, `train_lora.py --all --do-train --resume`, nén kết quả thành `slatriage_adapters.zip` (không kèm checkpoint) và dựng hình.
2. **Eval:** mở [notebooks/kaggle_eval.ipynb](notebooks/kaggle_eval.ipynb), thêm `labels_v1.jsonl` và thư mục `adapters` (hoặc file zip) làm Input, rồi Run All. Mặc định chỉ chạy `--configs E,B` để vừa quota 3 giờ của Kaggle; muốn chạy đủ thì dùng `B,C,D,E,E_noR,G`.

---

## 12. Trạng thái hiện tại và hạn chế đã biết

### 12.1. Những gì đã có / chưa có

- **Đã có:** nhãn Curated (`labels_v1.jsonl`), SFT Curated + SolidiFI + combined, toàn bộ code train, chạy hội đồng, đo và vẽ báo cáo.
- **Chưa có trong repo:** adapter đã train (`adapters/` chỉ có `.gitkeep`), file dự đoán `pred_*.jsonl`, và **chưa có kết quả F1** nào của các cấu hình B–G. Repo hiện chưa có con số nào để kết luận E tốt hơn hay kém B/G.
- Nhánh `master` trong máy đang **chậm 1 commit** so với `origin/master` (`f4e241d improve project ==> Need to re-train`). Commit đó sửa `dataset.py`, `metrics.py`, `council.py`, `prompts.py`, `split.py`… README này mô tả code **trước** commit đó.

### 12.2. Kết quả test (`python -m pytest -q`, chạy trên máy viết README)

50 pass, 9 fail:

- 6 test trong `tests/test_leakage.py` (file chưa commit) fail vì kiểm tra những tính năng **chưa có trong code hiện tại**: tham số `exclude_sources` và `noise` của hàm export, các trường `n_missing`, `parse_fail`, `f1_ci` trong `score_aligned`, và việc tập SFT không được chứa file hold-out.
- 3 test (`test_resume.py` ×2, `test_train_ready.py::test_preflight_accepts_combined_without_cuda`) fail do môi trường của máy này: `module 'torch' has no attribute 'cuda'` / thiếu module torch. Lỗi này **không phải** do logic của dự án.

### 12.3. Hạn chế trong logic (đọc từ code)

1. **Hold-out chưa thật sự tách khỏi tập train.** `holdout_sources.json` (34 file, 120 alert) chỉ được `report.py` dùng để chấm điểm riêng. Các hàm export SFT không loại các file này: SFT chuyên gia được sinh từ toàn bộ `labels_v1.jsonl`, còn `data/sft/sft_J.jsonl` và `combined/sft_J.jsonl` mỗi file có 34 dòng thuộc file hold-out. Ngoài ra F1 chính được chấm trên chính `labels_v1.jsonl`, tức cùng dữ liệu Curated đã đưa vào train. Vì vậy cả F1 tổng lẫn F1 hold-out hiện **không phải** số đo trên dữ liệu chưa thấy.
2. **Mẫu học của Judge lệch định dạng so với lúc chạy.** Lúc train, Judge thấy system prompt `"You are Judge. Do not invent findings…"` và danh sách `{alert_id, detector, label}`, trong đó `label` chính là **nhãn đúng**. Lúc chạy, Judge nhận `judge_system()` cùng `"Expert decisions: …"` (quyết định của chuyên gia, không có nhãn). `tests/test_leakage.py` được viết để bắt đúng lỗi này.
3. **Khớp nhãn có thể "keep" chéo hạng.** Trong `match_alert`, nhãn người thuộc hạng không có họ (bad_randomness, time_manipulation, denial_of_service, front_running, other) không bị lọc theo họ. Vì thế alert R/A/C nằm gần dòng của những nhãn này vẫn thành `keep`. Đếm trên `labels_v1.jsonl`: **21 trên 111** alert keep thuộc trường hợp này. Kết quả là "keep" chưa đúng hẳn định nghĩa "cùng họ".
4. **Định nghĩa invent trong code hẹp hơn tài liệu.** `docs/metrics.md` định nghĩa invent gồm cả "dòng không tồn tại trong file nguồn", nhưng `invent_count()` chỉ so `alert_id` và cặp (detector, line) với keep của chuyên gia, không mở file nguồn để kiểm.
5. **Alert thiếu dự đoán không bị phạt.** `score_aligned` chỉ chấm các alert có trong file pred. Alert bị bỏ sót không được tính là FN.
6. **Lý do trong mẫu SFT chuyên gia là câu mẫu cố định** (`"Labeled keep for family R."`), nên adapter không học cách giải thích.
7. **Mất cân bằng nhãn:** họ C có rất ít drop (13 Curated + 8 SolidiFI), họ A Curated chỉ có 14 keep. SolidiFI là bug bơm nhân tạo (đoạn mã lặp, solc 0.4) nên model có thể học thuộc mẫu chữ. [docs/KE-HOACH-CHECK-SOLIDIFI.md](docs/KE-HOACH-CHECK-SOLIDIFI.md) đã ghi rủi ro này.
8. **Một số trường cấu hình không được code đọc:** `council_base`, `baseline_g`, `inference`, `hardware_notes` trong `models.yaml`; `swc`, `min_keep_to_open_family`, `min_drop_to_open_family` trong `closed_list.yaml`; `unknown_if_ambiguous` trong `detectors_map.yaml`. Tên model và nhiệt độ thực tế được ghi cứng trong các script (cùng giá trị với file yaml). Code chỉ đọc khối `lora` của `models.yaml`.

### 12.4. Chỗ tài liệu cũ lệch với code / dữ liệu

| Tài liệu | Ghi | Thực tế |
| --- | --- | --- |
| `data/labels/stats.md` | SFT J = 108 | `data/sft/sft_J.jsonl` có 111 dòng |
| `docs/KE-HOACH-CHECK-SOLIDIFI.md` | SFT combined J = 308 | `combined/sft_J.jsonl` có 633 dòng |
| README cũ | Hình `fig01…fig12` | Code sinh 18 hình `fig01…fig18` |
| `docs/BUOC-TRIEN-KHAI.md` | `train_lora.py` là skeleton; lệnh dùng `labels.jsonl` | Script đã train QLoRA thật; mặc định đọc `data/sft/combined` |
| `reports/sft_audit.json` | R = 1785, A = 4380… | Số dòng hiện tại là R = 1847, A = 4403 (file audit đã cũ) |

---

## Tài liệu liên quan

- [docs/BUOC-TRIEN-KHAI.md](docs/BUOC-TRIEN-KHAI.md): các bước triển khai và phân công.
- [docs/KE-HOACH-CHECK-SOLIDIFI.md](docs/KE-HOACH-CHECK-SOLIDIFI.md): 4 cổng kiểm tra trước khi gộp SolidiFI vào train.
- [docs/metrics.md](docs/metrics.md): định dạng output và chỉ số.
- [docs/outline-bai-bao-hoi-nghi-vn.md](docs/outline-bai-bao-hoi-nghi-vn.md): dàn ý bài báo.
