# Kết quả train lại hội đồng trên nhãn v2

Thư mục này giữ phần nhẹ của lần chạy Kaggle ngày 2026-12-31. Hold-out gồm 108 alert trên 34 file, không nằm trong tập train.

- `config.json`, `leak_check.json`, `preflight.json`: cấu hình và kiểm tra rò rỉ.
- `holdout/report.md`, `holdout/report.json`: bảng F1 hold-out.
- `holdout/lock.json`, `holdout/meta_*.json`: khóa cấu hình và siêu dữ liệu từng lần chấm.
- `adapters/<role>/`: `adapter_config.json`, `train_meta.json`, `done.json`. Không có trọng số.

File dự đoán dùng cho báo cáo nằm ở `reports/pred_A.jsonl` đến `reports/pred_FB.jsonl`. Bảng chỉ số nằm ở `reports/BAO-CAO-CHI-SO.md`.

Không có trong Git: `adapter_model.safetensors`, `holdout/pred_*.report.json`, mẫu `sft_*.jsonl`.
