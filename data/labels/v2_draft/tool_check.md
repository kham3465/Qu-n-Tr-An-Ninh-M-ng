# Đối chiếu alert Slither với 8 công cụ khác

Kết quả này là bằng chứng tham khảo. Không nhãn nào trong `labels_v2_draft.jsonl` bị sửa theo kết quả công cụ.

## Nguồn

| Công cụ | Cách phân tích | Họ kiểm tra | Số file có kết quả |
|---|---|---|---|
| Mythril | thực thi ký hiệu | R, A, C | 106 |
| Oyente | thực thi ký hiệu | R | 107 |
| Osiris | thực thi ký hiệu | R | 71 |
| Securify | phân tích luồng phụ thuộc | R, A, C | 98 |
| SmartCheck | so mẫu trên mã nguồn | A, C | 108 |
| Manticore | thực thi ký hiệu | R, A, C | 31 |
| Maian | thực thi ký hiệu | A | 46 |
| Conkas | thực thi ký hiệu | R, C | 112 |

- Bảy công cụ đầu lấy từ kết quả công bố của Durieux và cộng sự (ICSE 2020), https://github.com/smartbugs/smartbugs-results. 41 file nằm trong `results/*/curated`, 67 file nằm trong `results/*/icse20`. Số dòng của 67 file này được căn lại theo mã nguồn gốc trong `smartbugs-wild`.
- Conkas (https://github.com/smartbugs/conkas) được chạy trực tiếp với `max-depth=25`, tìm mọi lỗi, giới hạn 150 giây mỗi file. Một số hợp đồng lớn bị lỗi hoặc quá giờ (Parity, SpankChain, SmartBillions, Panda).
- HoneyBadger bị loại vì chỉ tìm honeypot. Tổng cộng 342/343 alert có ít nhất một công cụ phù hợp.

## Cách ghép

Một công cụ được tính là báo lỗi khi nó có phát hiện cùng loại tại cùng vị trí. Với họ C, `tx-origin` và `controlled-array-length`, vị trí phải lệch tối đa 1 dòng. Với các alert còn lại, vị trí có thể nằm trong thân hàm. Maian chỉ báo ở mức cả file. Securify chỉ tính mức `violations`.

Các cảnh báo chung về lời gọi ngoài (`Message call to external contract`, `SOLIDITY_CALL_WITHOUT_DATA`) và `DAOConstantGas` được ghi riêng ở cột `canh_bao_chung_R`. Bảng ánh xạ đầy đủ nằm trong `scripts/tool_crosscheck.py`.

Trong `tool_check.csv`, dấu `-` nghĩa là công cụ đã chạy và không báo, ô trống nghĩa là không có dữ liệu.

## Kết quả trên 300 alert được chấm

Số alert mà nhãn khớp với kết quả công cụ:

| Cách tính | Nhãn gốc | Nhãn đề xuất | 28 alert đổi nhãn (gốc → đề xuất) |
|---|---|---|---|
| 8 công cụ, ít nhất 1 công cụ báo | 216/300 | 212/300 | 16 → 12 |
| 8 công cụ, ít nhất 2 công cụ báo | 248/300 | 262/300 | 7 → 21 |
| 7 công cụ ICSE 2020, ít nhất 1 công cụ báo | 241/297 | 253/297 | 8 → 20 |
| 7 công cụ ICSE 2020, ít nhất 2 công cụ báo | 250/297 | 264/297 | 7 → 21 |

Tỷ lệ alert được ít nhất 2 trong 8 công cụ báo, theo nhãn đề xuất:

| Họ | keep | drop |
|---|---|---|
| R | 24/30 | 17/129 |
| A | 4/11 | 1/56 |
| C | 61/68 | 0/6 |
| Tổng | 89/109 | 18/191 |

## Hạn chế

- Kết luận phụ thuộc ngưỡng. Conkas không xét lượng gas của lời gọi nên báo reentrancy cả với `send` và `transfer`, và một mình nó gây ra 47 ca lệch với nhãn drop.
- Oyente và Osiris dùng chung nền tảng mã nên hai phiếu của chúng không hoàn toàn độc lập.
- Họ A ít công cụ hỗ trợ. Công cụ thường báo cả khoản trả thưởng theo luật chơi.
- Các công cụ này bỏ sót nhiều lỗi thật, nhất là ở hợp đồng lớn. Việc không công cụ nào báo chưa chứng minh được alert là drop.

## Đối chiếu bổ sung bằng công cụ chạy tại máy

Chi tiết nằm trong `tool_check_local.csv`, dữ liệu thô trong `tool_findings_local.json`, mã ghép trong `scripts/tool_crosscheck_local.py`. Các nguồn này được báo cáo riêng và không cộng vào số phiếu ở trên.

| Nguồn | Phạm vi | Kết quả theo nhãn đề xuất |
|---|---|---|
| sb-heists (commit f6770ce), chạy bằng Hardhat | Lỗi Curated đã ghi | R: 25 alert keep khai thác được, [90] (drop) không khai thác được. A: 8 alert keep khai thác được. C: 17 alert keep khai thác được, 30 alert keep bị xếp là không khai thác được |
| solc 0.4.25 (cảnh báo bỏ qua kết quả lời gọi) | Họ C | Báo 68/68 keep, 0/6 drop, 24/24 unknown |
| Solhint 3.3.8 | `send`, `tx.origin`, R | Báo 20/20 `unchecked-send` keep, 2/2 `tx-origin` keep. Với R báo 0/30 keep và 37/129 drop |
| Semgrep 1.190 + luật Decurity | `call`, `tx.origin`, `selfdestruct` | Báo 2/48 `unchecked-lowlevel` keep, 2/2 `tx-origin` keep, 0/3 `suicidal` keep |

- Cả 195 test của sb-heists trên 91 hợp đồng đều chạy đạt. sb-heists chỉ xét lỗi mà Curated đã ghi, nên không nói gì về phần lớn alert nằm ngoài ghi chú đó.
- sb-heists xếp [90] (`0x627f…`) là không khai thác được vì "access restricted to owner". Đây là ca duy nhất nhãn đề xuất đi ngược ghi chú Curated.
- Với họ C, sb-heists đòi hỏi lỗi gây hậu quả khai thác được. Tiêu chí trong `criteria.md` chỉ đòi hỏi kết quả lời gọi bị bỏ qua, nên 30 alert keep bị xếp là không khai thác được. Đây là khác biệt về định nghĩa.
- Cảnh báo của solc gần như trùng với định nghĩa họ C trong `criteria.md`, vì vậy mức khớp 74/74 chủ yếu cho thấy tiêu chí được áp dụng nhất quán.
- Luật `reentrancy` của Solhint 3.3.8 chỉ theo dõi `send` và `transfer` và bỏ qua `call`, nên không dùng được để đánh giá họ R. Luật `check-send-result` chỉ xét `send`.
- Luật của Semgrep viết cho Solidity mới nên bỏ sót phần lớn cú pháp 0.4.
- Mythril 0.24.8 không cài được trên WSL của máy.
