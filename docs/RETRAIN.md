# Train lại SlaTriage trên nhãn v2

> Để train lại đúng hội đồng của bài báo (ba chuyên gia LoRA và Judge LoRA), xem `docs/RETRAIN_COUNCIL.md`. Tài liệu này mô tả phương án thử nghiệm thay Judge LoRA bằng bộ gộp điểm.

Nhánh `retrain` chứa quy trình huấn luyện mới, tách hẳn 34 file hold-out khỏi mọi bước train và chọn cấu hình. Nhánh này **chưa có kết quả huấn luyện**. Cách xây dựng bộ nhãn được mô tả trong `data/labels/v2/README.md`.

## Chạy nhanh trên Kaggle

Mở `notebooks/kaggle_retrain.ipynb`, bật GPU T4 và Internet. Notebook tự clone nhánh `retrain`. Dữ liệu đã xử lý sẵn trong `data/retrain/` nên không cần tải SmartBugs.

```bash
python scripts/retrain.py cv      --out runs/run1   # đánh giá chéo 5 fold trên train (GPU)
python scripts/retrain.py select  --out runs/run1   # chọn Judge, in cv_report.md (CPU)
python scripts/retrain.py final   --out runs/run1   # train bản cuối trên 192 alert train (GPU)
python scripts/retrain.py holdout --out runs/run1   # chấm 108 alert hold-out, một lần (GPU)
```

Mỗi lượt train xong được lưu ngay. Chạy lại cùng lệnh sẽ tiếp tục từ chỗ dừng. Nên chạy thử `cv --only-folds 0` để đo thời gian trước. Muốn thử cấu hình khác thì dùng thư mục `--out` khác và chỉ so sánh bằng `cv_report.md`.

## Những gì đã thay đổi

| Phần | Trước | Nay |
|---|---|---|
| Hold-out | `train_lora.py --data` có thể xuất cả hold-out vào dữ liệu train | Bị loại và được kiểm tra trước mỗi lượt train |
| Đầu vào | Có `alert_id`, đường dẫn, chú thích `<report>`, 500 ký tự đầu | Bỏ thông tin nhận dạng, lấy hàm liên quan cùng modifier và các hàm cần thiết |
| Tiêu chí | Một câu mô tả họ | Tiêu chí gán nhãn v2 của họ đó |
| Đầu ra | JSON gồm `alert_id`, dòng, lý do mẫu | Một từ `keep` hoặc `drop` |
| Hàm mất mát | Trên toàn bộ văn bản | Chỉ trên từ trả lời |
| Điểm số | Quyết định cứng, có thể lỗi đọc JSON | Hiệu logit giữa `keep` và `drop` |
| LoRA | `q_proj`, `v_proj` | Mọi lớp tuyến tính trong attention và MLP, r=16 |
| Kiểm định | Tách ngẫu nhiên 10% theo alert | 5 fold theo nhóm file giống nhau |
| Judge | LoRA học chép lại quyết định giả lập của chuyên gia | Gộp điểm chuyên gia với điểm của bộ phân loại đơn giản, học từ dự đoán ngoài fold |
| Mất cân bằng nhãn | Không xử lý | Tăng nhẹ trọng số nhãn hiếm |

Mô hình nền vẫn là Qwen2.5-Coder-7B-Instruct, lượng tử 4-bit NF4, tắt AMP để chạy trên T4. Vòng train viết bằng PyTorch thuần nên không phụ thuộc phiên bản TRL.

## Chặn rò rỉ hold-out

- `data.load` đối chiếu từng dòng với `holdout_sources.json`. Thiếu file này hoặc lệch phân chia thì dừng.
- `assert_trainable` chạy trước mỗi lượt train chuyên gia và trước khi fit các mốc đối chứng. Nó cũng chặn dữ liệu của fold đang dùng để kiểm định.
- Mỗi adapter cuối lưu danh sách file đã train. Bước `holdout` kiểm tra lại danh sách này.
- Khi dự đoán hold-out, nhãn bị gỡ khỏi dữ liệu đưa vào mô hình.
- Sau khi chấm hold-out, Judge của lần chạy đó bị khóa. Chạy lại `holdout` chỉ in kết quả đã lưu.
- `scripts/train_lora.py` cũ cũng đã được thêm bước loại và kiểm tra hold-out.

Khóa hold-out chỉ có tác dụng trong một thư mục `--out`. Nếu tạo thư mục mới sau khi đã xem điểm hold-out thì kết quả không còn độc lập.

## Judge

Judge chỉ quyết định `keep`/`drop` cho alert có sẵn nên không sinh thêm phát hiện. Bước `select` thử bốn cách gộp bằng đánh giá chéo lồng nhau trên tập train:

| Tên | Cách tính |
|---|---|
| `expert` | Dùng thẳng điểm chuyên gia |
| `calibrated` | Hiệu chỉnh điểm chuyên gia theo họ |
| `blend` | Trung bình có trọng số giữa điểm chuyên gia đã hiệu chỉnh và điểm đối chứng |
| `stack` | Hồi quy logistic trên điểm chuyên gia, điểm đối chứng và họ |

Cách có F1 cao nhất được chọn. Nếu chênh dưới 0.01 thì chọn cách có log loss thấp hơn. Ngưỡng cố định ở 0.5 để tránh khớp quá mức trên 192 mẫu. Điểm đánh giá chéo của cách được chọn hơi lạc quan vì chính nó được dùng để chọn.

## Tùy chọn

| Cờ | Mặc định | Ghi chú |
|---|---|---|
| `--roles` | `R,A,C` | `M` dùng một adapter chung cho ba họ. Họ bị bỏ, ví dụ `--roles R,A`, sẽ dùng điểm đối chứng |
| `--epochs` | 3 | |
| `--lr` | 1e-4 | Lịch cosine, khởi động 10% |
| `--accum` | 4 | Số mẫu mỗi bước cập nhật |
| `--r`, `--dropout` | 16, 0.05 | |
| `--balance` | 0.5 | 0 là tắt cân bằng nhãn |
| `--seeds` | `0` | `--seeds 0,1,2` lấy trung bình ba lần train, tốn gấp ba thời gian |
| `--max-len` | 2048 | |
| `--judge` | `auto` | Ép một cách gộp ở bước `select` |
| `--prior` | `logreg` | `detector_majority`, `logreg` hoặc `random_forest` |
| `--only-folds`, `--only-roles` | | Chia nhỏ bước `cv` qua nhiều phiên |
| `--backend mock` | `hf` | Chạy thử luồng trên CPU, số liệu vô nghĩa |

Các giá trị mặc định được đặt trước và chưa được tinh chỉnh. Họ A chỉ có khoảng 35 mẫu mỗi fold nên phương án `--roles M` đáng thử. Nhãn họ C phụ thuộc hoàn toàn vào detector nên `--roles R,A` tiết kiệm khoảng một phần tư thời gian.

## Mốc đối chứng trên tập train

F1 đánh giá chéo 5 fold (`python scripts/retrain.py baselines`, lưu ở `data/retrain/baselines_cv.json`):

| Mốc | Tổng | R | A | C | Detector khó | Trên nhãn v1 |
|---|---|---|---|---|---|---|
| Giữ tất cả | 0.562 | 0.356 | 0.275 | 0.959 | 0.436 | 0.567 |
| Đa số theo detector | 0.902 | 0.792 | 0.600 | 0.990 | 0.745 | 0.844 |
| Hồi quy logistic | 0.908 | 0.766 | 0.727 | 1.000 | 0.720 | 0.863 |
| Random forest | 0.887 | 0.756 | 0.600 | 0.979 | 0.708 | 0.842 |

Hồi quy logistic và random forest dùng tên detector, họ, mức độ của Slither và số lần xuất hiện của 11 mẫu từ khóa trong code. Ở hồi quy logistic, cột detector được nhân 3 để ít bị co hệ số hơn. Lựa chọn này dựa trên chính các fold trên, nên 0.908 cũng hơi lạc quan. Chênh lệch giữa ba mốc cuối chỉ khoảng một đến ba alert.

Chỉ đoán theo tên detector đã vượt 0.86 trong đánh giá chéo. Vì thế giá trị của chuyên gia LLM cần được đánh giá qua mức chênh so với các mốc này, nhất là ở cột detector khó.

## Kết quả đầu ra

```
runs/run1/
  config.json
  cv/                      điểm ngoài fold và loss từng lượt
  judge.json               Judge đã chọn
  cv_report.md, .json      bảng so sánh trên train
  cv_oof.jsonl             điểm từng alert train
  final/<role>_s<seed>/    adapter LoRA
  holdout/report.md, .json bảng so sánh trên hold-out
  holdout/pred_retrain.jsonl
```

File JSON có thêm precision, recall, AUC, F1 khi bỏ các ca `can_xem` và F1 khi bỏ 8 alert hold-out có code trùng với train. Khoảng tin cậy 95% được tính bằng bootstrap theo nhóm file. `pred_retrain.jsonl` đọc được bằng `scripts/score_preds.py --gold data/labels/labels_v2.jsonl`.

## Mã nguồn

| File | Việc |
|---|---|
| `scripts/retrain.py` | Giao diện dòng lệnh |
| `src/slatriage/retrain/context.py` | Làm sạch và trích ngữ cảnh code |
| `src/slatriage/retrain/prompts.py` | Tiêu chí và prompt |
| `src/slatriage/retrain/data.py` | Chia fold, chặn rò rỉ |
| `src/slatriage/retrain/expert.py` | Train và chấm điểm chuyên gia QLoRA |
| `src/slatriage/retrain/baselines.py` | Mốc đối chứng |
| `src/slatriage/retrain/judge.py` | Judge |
| `src/slatriage/retrain/evaluate.py` | Chỉ số |
| `src/slatriage/retrain/pipeline.py` | Điều phối các bước |
| `tests/test_retrain.py` | Kiểm thử |

Vòng train đã được chạy thử trên CPU với một mô hình Qwen2 thu nhỏ và tokenizer thật. Phần lượng tử 4-bit dùng lại hàm nạp mô hình của `train_qlora.py` và chưa được chạy trên GPU trong quy trình mới.