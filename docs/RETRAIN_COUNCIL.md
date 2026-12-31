# Train lại hội đồng SlaTriage gốc trên nhãn v2

Quy trình này giữ phương pháp của bài báo: ba chuyên gia QLoRA R, A, C và một Judge QLoRA chống invent. Phần thay đổi nằm ở dữ liệu huấn luyện và việc tách hold-out, mô tả chi tiết trong `docs/DATASET_RETRAIN.md`. Kết quả lần chạy GPU nằm ở `reports/` và `reports/retrain/`.

Quy trình dùng Judge gộp điểm ở `docs/RETRAIN.md` vẫn còn trong repo nhưng tách riêng. Hội đồng ở đây không dùng nó.

## Chạy trên Kaggle hoặc Colab

| Notebook | Dùng khi |
|---|---|
| `notebooks/kaggle_retrain_council.ipynb` | Chạy đủ các bước trên Kaggle |
| `notebooks/kaggle_retrain_eval.ipynb` | Chỉ chấm, dùng adapter của phiên trước |
| `notebooks/kaggle_retrain_mf.ipynb` | Train riêng adapter M |
| `notebooks/colab_retrain_council.ipynb` | Chạy trên Colab, lưu tiến độ vào `MyDrive/slatriage_retrain/` |

Notebook tự lấy code mới nhất của nhánh `retrain`. Nếu nhánh trên GitHub chưa có code này, chạy `python scripts/pack_kaggle.py` ở máy rồi upload `slatriage_kaggle.zip` làm Input (Kaggle) hoặc chép vào `MyDrive/slatriage_retrain/` (Colab). Trên Kaggle nên bật **Persistence: Files only**.

```bash
python scripts/retrain_council.py smoke                     # chạy thử cả luồng bằng mock (CPU)
python scripts/retrain_council.py check     --out runs/c1   # kiểm tra rò rỉ hold-out (CPU)
python scripts/retrain_council.py preflight --out runs/c1   # thêm kiểm tra mẫu train, thư viện, GPU
python scripts/retrain_council.py cv        --out runs/c1   # đánh giá chéo 3 chuyên gia trên train
python scripts/retrain_council.py train     --out runs/c1   # train R, A, C, J trên toàn bộ train
python scripts/retrain_council.py holdout   --out runs/c1   # chấm các cấu hình trên 108 alert hold-out
python scripts/retrain_council.py report    --out runs/c1   # vẽ lại biểu đồ (CPU)
python scripts/retrain_council.py all       --out runs/c1 --configs default   # một lệnh: kiểm tra, train, chấm, nén
```

Bước `cv` không bắt buộc nhưng nên chạy trước để kiểm tra cấu hình mà không đụng tới hold-out. Bước này train 15 adapter. Chạy `cv --only-folds 0` trước để đo thời gian. Mọi bước đều tự chạy tiếp sau khi bị ngắt. Muốn thử cấu hình khác thì dùng thư mục `--out` khác.

## Hai chế độ

| | `--preset clean` (mặc định) | `--preset strict` |
|---|---|---|
| Hội đồng, cấu hình, chỉ số | Như bài báo | Như bài báo |
| Prompt | Giữ khung cũ, làm sạch nội dung | Giữ nguyên từng ký tự |
| SolidiFI | 78 mẫu gán lại theo tiêu chí v2 | 5578 mẫu với nhãn cũ, đã bỏ bản sao của hold-out |
| Hàm mất mát | Trên câu trả lời JSON | Trên toàn văn bản như cũ |
| Epoch / số mẫu mỗi bước | 3 / 4 | 2 / 8 như cũ |
| Tách 10% mẫu để theo dõi loss | Không | Có, như cũ |
| Bộ train | Vòng PyTorch, AdamW | Gọi thẳng `train_qlora.py`: TRL, `paged_adamw_8bit` |

Chế độ `strict` đổi nhãn Curated sang v2 và bỏ 1377 mẫu SolidiFI chứa code gần trùng hold-out. Khi đưa nhãn v1 vào, nó sinh lại đúng các mẫu Curated trong `data/sft/combined/`. Chế độ này vẫn để mô hình thấy tên thư mục và ghi chú `<report>`, vẫn dùng nhãn SolidiFI trái tiêu chí v2, và tốn thời gian train tương đương lần chạy gốc.

## Giữ nguyên so với bài báo

- Ba họ R, A, C và bảng ánh xạ detector.
- Bốn adapter QLoRA trên Qwen2.5-Coder-7B-Instruct: 4-bit NF4, r=16, alpha=32, `q_proj` và `v_proj`, lr 2e-4, tắt AMP. Mô hình nền và tham số LoRA đọc từ `configs/models.yaml`.
- Chuyên gia và Judge trả lời bằng JSON với đúng các trường cũ. Suy luận ở nhiệt độ 0, nạp một mô hình nền và đổi adapter.
- Judge học từ quyết định giả lập của chuyên gia (nhãn thật lật ngẫu nhiên 10%). Đích là các alert chuyên gia đã `keep`, `invented_count=0`.
- SolidiFI chỉ là tập học phụ và không tham gia tính F1.
- Suy luận gọi thẳng `run_config` trong `src/slatriage/council.py`. Có đủ A, B, C, D, E, E_noR, F, FB, H, Hd và G. G (14B) chỉ chạy khi được yêu cầu, vì bảng của bài không dùng nó.
- F và FB dùng 4 ví dụ mỗi họ, lấy từ tập train với nhãn v2.
- 34 file hold-out giữ nguyên. Thiếu dự đoán tính là `drop`. Báo cáo có `parse_fail`, `invented_count` và khoảng tin cậy bootstrap 1000 lần.

## Thay đổi ở chế độ `clean`

**Đầu vào.** Câu mở đầu, mô tả họ và định dạng JSON của prompt cũ được giữ. Nội dung được sửa như sau:

- `alert_id` dài chứa tên thư mục được thay bằng mã ngắn `a1`, `a2`… trong từng file. Trường `source` bị bỏ. Kết quả được ánh xạ lại về `alert_id` gốc.
- Mô tả và đoạn code lấy từ `data/retrain/dataset.jsonl`: không có đường dẫn, không có chú thích, có đủ dòng mà alert nhắc tới.
- Tiêu chí gán nhãn v2 của họ tương ứng được thêm vào prompt hệ thống. B và FB nhận tiêu chí của cả ba họ để so sánh công bằng.
- Giới hạn độ dài là 2560 token. Prompt dài nhất khoảng 2400 token nên không mẫu nào bị cắt.

**Huấn luyện.** Dữ liệu ít hơn bản gốc nhiều lần nên cách train được điều chỉnh:

- Loss chỉ tính trên câu trả lời, và token `keep`/`drop` có trọng số gấp 5. Nếu tính trên toàn văn bản, token quyết định chỉ chiếm khoảng một phần nghìn.
- 3 epoch, 4 mẫu mỗi bước. Số bước cập nhật là R 102, A 57, C 48, J 153.
- Nhãn hiếm được tăng nhẹ trọng số.
- Judge có thêm 120 mẫu ghép ngẫu nhiên 2–6 alert, vì phần lớn file Curated chỉ có một hai alert. Lý do và thứ tự chuyên gia trong mẫu Judge giống lúc suy luận.

Các giá trị này được đặt trước và chưa được tinh chỉnh.

## Tập phụ SolidiFI theo tiêu chí v2

SolidiFI chèn lặp lại vài chục mẫu hàm vào các hợp đồng có sẵn. Nhãn cũ phụ thuộc thư mục chứa file. `src/slatriage/retrain/solidifi_aux.py` xử lý 6955 alert như sau:

| Bước | Số alert |
|---|---|
| Bỏ alert trên code của hợp đồng gốc | 204 |
| Bỏ mẫu không rõ nghĩa (`tx.origin` được kiểm tra nhưng hàm không làm gì) | 339 |
| Bỏ mẫu gần như trùng hàm trong hold-out (độ giống ≥ 0.9) | 1246 |
| Bỏ bớt bản lặp | 5088 |
| Giữ lại | 78 |

Ba mẫu bị loại vì trùng hold-out là `sendToWinner` và `withdrawLeftOver` trong `lotto.sol`, cùng `sendto` giống `sendTo` trong `mycontract.sol`.

| Detector | Nhãn | Số mẫu | Lý do theo tiêu chí v2 |
|---|---|---|---|
| `reentrancy-eth` | keep | 20 | `call.value` trước khi cập nhật trạng thái |
| `reentrancy-unlimited-gas` | drop | 16 | Chỉ dùng `send`/`transfer` |
| `arbitrary-send-eth` | keep | 16 | Ai cũng lấy được ETH hoặc tự chọn người nhận, kể cả khi chỉ có `tx.origin` |
| `arbitrary-send-eth` | drop | 8 | Trả thưởng theo luật chơi, hoặc gửi 0 wei |
| `tx-origin` | keep | 8 | `tx.origin` dùng để phân quyền |
| `unchecked-send`, `unchecked-lowlevel` | keep | 10 | Bỏ qua giá trị trả về |

Mỗi mẫu hàm được lấy tối đa 4 lần cho một detector. 30/78 mẫu có nhãn khác nhãn cũ. Hậu tố `_re_ent13`, `_txorigin5`… bị xóa khỏi tên, và prompt chỉ chứa hàm được chèn cùng khai báo biến của nó. Nhãn này do luật sinh ra, chưa có người kiểm tra. Họ C nhận ít mẫu vì vốn đã lệch về `keep`. Dùng `--solidifi none` để bỏ hẳn tập phụ.

| Adapter | Curated (keep/drop) | SolidiFI (keep/drop) | Tổng |
|---|---|---|---|
| R | 21 / 76 | 20 / 16 | 133 |
| A | 7 / 37 | 24 / 8 | 76 |
| C | 47 / 4 | 10 / 0 | 61 |
| J | 84 mẫu theo file | 120 mẫu ghép | 204 |
| M (tùy chọn) | 75 / 117 | 54 / 24 | 270 |

Các file mẫu nằm trong `data/retrain/sft/`. Lệnh `prepare` sinh lại chúng.

## Chạy tiếp khi bị ngắt

Chỉ cần chạy lại đúng lệnh cũ với cùng `--out`. Lệnh `status` cho biết phần nào đã xong.

- Adapter, fold hoặc cấu hình đã xong được bỏ qua.
- Adapter đang train dở tiếp tục từ checkpoint gần nhất. Mặc định lưu khoảng 6 lần mỗi lượt, chỉnh bằng `--save-steps`. Hai checkpoint gần nhất được giữ lại.
- Khi chấm, từng câu trả lời của mô hình được lưu ngay nên không phải sinh lại.
- Một cấu hình lỗi hoặc thiếu adapter thì các cấu hình còn lại vẫn chạy. Cuối lượt lệnh báo lỗi và liệt kê phần hỏng. Dùng `--fail-fast` để dừng ngay. Lỗi rò rỉ luôn dừng ngay.
- `--no-resume` bỏ checkpoint dở và train lại adapter đó. `--force` làm lại cả phần đã xong, kết quả cũ được chuyển vào `<out>/_archive/`. Không được `--force` train lại adapter đã dùng để chấm hold-out.

### Chuyển sang phiên khác và gộp adapter

- `pack` nén cả lần chạy thành `<out>.zip`. `pack --adapters-only --roles M` chỉ nén adapter.
- `--restore auto` tìm lần chạy cũ trong `/kaggle/input` hoặc `MyDrive/slatriage_retrain`, kể cả trong file zip. Có thể chỉ rõ `--restore a.zip b/`.
- Adapter còn thiếu được lấy từ các lần chạy khác có cùng dữ liệu và cùng tham số train, ví dụ M train riêng. Riêng `--mf-cap` chỉ ảnh hưởng tới M.
- Nếu tìm thấy nhiều lần chạy khác tham số, lệnh dừng và yêu cầu chọn một đường dẫn. Muốn bắt đầu lần chạy mới cùng tham số thì bỏ `--restore`.

## Chặn rò rỉ hold-out

- Lệnh `check` rà toàn bộ mẫu train và ví dụ few-shot, rồi ghi kết quả vào `leak_check.json`. Lệnh này tự chạy trước bước `train`.
- Danh sách 34 file hold-out và toàn bộ file dữ liệu đầu vào được khóa bằng mã băm trong `audit.py`. Sửa chúng sẽ làm lệnh dừng.
- Mỗi mẫu train phải đến từ một alert train hoặc một alert SolidiFI đã được duyệt. Nội dung prompt được dò để tìm đường dẫn, mã alert và cả đoạn code chỉ có trong hold-out.
- Các mẫu SolidiFI gần trùng hàm hold-out bị loại ở cả hai chế độ.
- Dữ liệu train được đối chiếu với `holdout_sources.json` khi nạp và trước mỗi lượt train, kể cả với từng file trong mẫu Judge ghép.
- Ở bước `cv`, fold đang chấm bị loại khỏi dữ liệu train.
- Mỗi adapter lưu danh sách file đã học, mã băm của dữ liệu train và mã băm trọng số. Bước `holdout` từ chối adapter thiếu thông tin này, có file hold-out, được train trên dữ liệu khác hoặc bị tráo trọng số. Câu trả lời lưu tạm và kết quả đã chấm cũng gắn với đúng adapter đó.
- Nhãn bị gỡ khỏi dữ liệu trước khi đưa vào hội đồng.
- Cấu hình của một thư mục `--out` bị cố định từ lần chạy đầu. Kết quả hold-out đã có chỉ được sinh lại khi có `--force`, với cùng adapter và cấu hình.
- `--sft` và `--sft-dir` chỉ nhận tập con hoặc bản sắp xếp lại của các mẫu do `prepare` sinh ra.
- Các script cũ `kaggle_train.py`, `kaggle_eval.py`, `after_train.py`, `colab_*.py`, `train_lora.py --do-train` và `run_council.py --backend hf` bị chặn trên nhánh này. Đặt `SLATRIAGE_LEGACY=1` nếu thật sự cần chạy chúng.

20/108 alert hold-out có thân hàm gần trùng một alert trong file train khác. Báo cáo có thêm cột `without_near_copies` cho 88 alert còn lại. Chi tiết và bộ test `tests/test_council_leakage.py` nằm ở mục 7 và 10 của `docs/DATASET_RETRAIN.md`.

## Tùy chọn

| Cờ | Ý nghĩa |
|---|---|
| `--preset clean\|strict` | Chọn chế độ |
| `--solidifi none` | Không dùng SolidiFI |
| `--drop-near-copies` | Bỏ 49 alert train có code gần trùng hold-out |
| `--roles`, `--role`, `--all` | `cv`: mặc định `R,A,C`. `train`: mặc định `R,A,C,J`. Thêm `M` cho H và Hd |
| `--configs` | Mặc định `A,E,B,C,D,E_noR,F,FB`. Có thêm `H,Hd,G`. Nhóm: `default`, `ext` (F,FB,H,Hd), `all` |
| `--only-folds 0,1` | Chia nhỏ bước `cv` |
| `--epochs`, `--lr`, `--accum`, `--warmup`, `--seed` | Tham số train. `--epochs` nhận số lẻ như `1.5` |
| `--base`, `--r`, `--alpha`, `--dropout`, `--max-len`, `--models-yaml` | Mô hình và LoRA |
| `--targets qv\|all` | `all` gắn LoRA vào mọi lớp tuyến tính |
| `--loss answer\|full`, `--boost`, `--balance`, `--hold-back` | Cách tính loss và tách 10% để theo dõi |
| `--trainer torch\|trl` | `trl` chỉ dùng được với `--loss full --balance 0 --hold-back` |
| `--optim paged_adamw_8bit` | Bộ tối ưu của vòng PyTorch, lỗi thì tự quay về AdamW |
| `--mf-cap N` | Giới hạn số mẫu mỗi họ khi train M, ưu tiên mẫu Curated |
| `--save-steps N` | Lưu checkpoint mỗi N bước |
| `--shots`, `--shot-seed`, `--g-model` | Few-shot và mô hình của G |
| `--with-unknown` | Đưa cả 43 alert `unknown` vào hội đồng như lần chạy gốc. Chúng không được chấm |
| `--sft`, `--sft-dir` | Dùng tập con của mẫu train |
| `--backend mock` | Chạy thử luồng trên CPU, số liệu vô nghĩa |

Các tên cờ cũ `--model`, `--max-seq`, `--out-dir`, `--config` và biến môi trường `SLATRIAGE_BASE`, `SLATRIAGE_ROLES`, `SLATRIAGE_MF_CAP`, `SLATRIAGE_SAVE_STEPS`, `SLATRIAGE_CONFIGS`, `SLATRIAGE_ADAPTERS`, `SLATRIAGE_OUT` đều dùng được.

## Lệnh phụ

```bash
python scripts/retrain_council.py full    --out runs/c1 --configs A,E   # cả 300 alert, gồm dữ liệu đã train
python scripts/retrain_council.py score   --out runs/c1 --exclude-sources blackjack   # kiểm tra độ nhạy
python scripts/retrain_council.py reparse --out runs/c1                 # đọc lại câu trả lời đã lưu, không cần GPU
python scripts/retrain_council.py ingest  --sol hop_dong/ --out runs/moi   # Slither trên CPU
python scripts/retrain_council.py infer   --out runs/c1 --alerts runs/moi/alerts.jsonl --configs E
```

`full` dùng lại câu trả lời đã có của `holdout` và ghi riêng vào `full/`. F1 chính vẫn lấy từ `holdout/`. `ingest` chạy ở máy có Slither, sau đó chỉ cần mang `alerts.jsonl` lên máy GPU.

## Đối chiếu với script cũ

| Script cũ | Lệnh mới |
|---|---|
| `preflight.py`, `check_env.py`, `audit_sft.py` | `preflight`, tự chạy trước `train` |
| `smoke_test.py` | `smoke` |
| `train_lora.py`, `merge_sft.py` | `train`, `prepare` |
| `kaggle_train.py` | `all` |
| `kaggle_eval.py`, `after_train.py`, `colab_*.py` | `holdout --restore auto` |
| `run_council.py` | `holdout`, `full`, `infer` |
| `ingest_sol.py`, `run_slither_batch.py`, `assign_families.py` | `ingest` |
| `score_preds.py`, `eval_configs.py` | `score` |
| `reparse_pred.py` | `reparse` |
| `build_report.py`, `build_coverage.py` | `report` |

`prepare_curated.py`, `prepare_solidifi.py`, `build_labels.py` và `draw_architecture.py` dùng chung cho cả hai quy trình. Việc tự sinh lại danh sách hold-out khi thiếu file và việc nạp adapter không rõ nguồn gốc không được mang sang.

## Kết quả

Lần chạy ngày 2026-12-31 trên Kaggle T4, preset `clean`, nhãn v2. Hold-out gồm 108 alert. Bảng đầy đủ nằm ở `reports/retrain/holdout/report.md`. File dự đoán nhẹ nằm ở `reports/pred_*.jsonl`. Trọng số `.safetensors` và `*.report.json` không đưa lên Git.

| Config | F1 | CI F1 | TP / FP / FN |
|---|---|---|---|
| A | 0.479 | 0.38-0.58 | 34 / 74 / 0 |
| B | 0.641 | 0.52-0.73 | 33 / 36 / 1 |
| C | 0.537 | 0.43-0.64 | 33 / 56 / 1 |
| D | 0.846 | 0.75-0.92 | 33 / 11 / 1 |
| E | 0.970 | 0.92-1.00 | 32 / 0 / 2 |
| E_noR | 0.653 | 0.54-0.76 | 32 / 32 / 2 |
| F | 0.614 | 0.49-0.72 | 31 / 36 / 3 |
| FB | 0.559 | 0.44-0.67 | 31 / 46 / 3 |

`fig17_eval_loss` để trống vì lần chạy này không chạy bước `cv`. Chưa chấm lại 300 alert toàn tập.

```
runs/c1/
  config.json
  leak_check.json            kết quả kiểm tra rò rỉ
  preflight.json             kiểm tra mẫu train và môi trường
  cv/report.md, .json        điểm của chuyên gia trước Judge
  adapters/<role>/           adapter, mẫu train, loss, danh sách file đã học
  holdout/report.md, .json   bảng theo mẫu của bài và F1 theo từng nhóm
  holdout/pred_<config>.jsonl
  holdout/pred_<config>.report.json   quyết định và câu trả lời thô theo từng file
  full/                      kết quả trên 300 alert, nếu có chạy
  infer/<tên>/               kết quả trên hợp đồng mới
  report/BAO-CAO-CHI-SO.md, paper_stats.json, coverage_matrix.jsonl, figures/
```

## Biểu đồ

`report/figures/` chứa đủ 18 biểu đồ của bản gốc, cùng tên file `fig01`–`fig18`, vẽ bằng `src/slatriage/charts.py` trên nhãn v2. Biểu đồ được vẽ lại sau `cv`, `train` và `holdout`. Biểu đồ chưa có số liệu hiện khung chờ.

- `fig11` là loss train theo từng bước, làm trơn trên 5 bước.
- `fig17` ở chế độ `clean` là loss kiểm định trung bình qua các fold của `cv`. Loss này chỉ để theo dõi. Nếu bỏ qua `cv` thì biểu đồ này để trống.
- `fig19_cv_train` là biểu đồ bổ sung cho kết quả `cv`.

- Cột `judge changed` đếm số quyết định Judge đã đổi so với chuyên gia.
- Hai dòng `ref_detector_majority` và `ref_logreg` là mốc đối chứng đứng ngoài hội đồng.
- Bước `cv` chỉ chấm chuyên gia, vì Judge được train để chép lại các `keep` của chuyên gia.
- Mặc định hội đồng chỉ chạy trên các alert có nhãn `keep`/`drop`. Dùng `--with-unknown` để giống lần chạy gốc.
- Vòng PyTorch gặp lỗi hết bộ nhớ GPU sẽ thử lại một lần từ checkpoint với cách tính loss tiết kiệm bộ nhớ hơn.

## Những chỗ cần sửa trong bài

- Mục 3 và 5: mô tả nhãn v2 là nhãn do nhiều mô hình AI gán theo tiêu chí viết sẵn, kèm phân bố mới.
- Mục 4.3: cập nhật số mẫu và cách dùng SolidiFI. Với `clean`, thêm một câu về việc ẩn đường dẫn và đưa tiêu chí vào prompt.
- Mục 6–8 và tóm tắt: thay toàn bộ số liệu bằng kết quả mới.

Mã nguồn: `scripts/retrain_council.py`, `src/slatriage/retrain/{council_run,council_prompts,sft,solidifi_aux,audit,overlap,figures,preflight,bundle,ingest}.py`, `tests/test_retrain_council.py`, `tests/test_retrain_ops.py`, `tests/test_council_leakage.py`. Lần train và chấm hold-out trên GPU T4 đã xong; số liệu lấy từ `reports/retrain/holdout/report.md`.
