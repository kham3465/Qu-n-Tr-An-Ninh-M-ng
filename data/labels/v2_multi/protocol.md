# Quy tắc chốt nhãn (ghi lúc 08:57 ngày 31/12/2026, trước khi có phiếu nào)

- Nơi chạy: Kaggle Benchmarks, task riêng tư `slatriage-blind-review`, mức suy luận `medium`.
- Vòng 1, rà độc lập: `claude-sonnet-5-5-default`, `gpt-6.2-sol`, `gemini-3.8-flash`. Mỗi mô hình chỉ thấy tiêu chí, cảnh báo và mã nguồn đã bỏ chú thích.
- Phiếu Composer 2.5 được chuyển sang `excluded/` và không được tính, vì chấm khác nhau cho code giống hệt nhau. Không dùng mô hình Grok vì bản nháp v2 do Grok tạo.
- Nếu cả ba mô hình cùng khớp bản nháp v2 thì chốt nhãn đó.
- Vòng 2, phân xử các alert còn lại: `claude-opus-5-5-default` và `gpt-6.3-astra`, mức suy luận `high`. Bên phân xử thấy lập luận ẩn danh của hai phía cùng bằng chứng Curated, công cụ phân tích và sb-heists.
- Nhãn cuối của alert phải phân xử là đa số trong 5 phiếu. Bản nháp v2 và các lượt FPShield cũ không có phiếu.
- Nếu một mô hình lỗi hoặc không trả đủ phiếu, thay bằng mô hình khác cùng hãng. Nếu hết hạn mức chi phí, dừng và giữ nguyên nhãn nháp cho các alert chưa phân xử xong.
- Các alert có cùng detector, cùng thân hàm và cùng nội dung cảnh báo phải có cùng nhãn. Nếu kết quả lệch nhau, dùng đa số phiếu gộp của cả nhóm; hòa thì giữ nhãn nháp và đánh dấu cần xem.
- Không dùng dự đoán của SlaTriage hay điểm F1 để chọn mô hình hoặc sửa nhãn.
