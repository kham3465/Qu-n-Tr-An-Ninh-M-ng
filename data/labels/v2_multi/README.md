# Nhãn v2 chốt bằng nhiều AI

Bộ nhãn `labels_v2_multi.jsonl` được chốt ngày 31/12/2026 bởi năm mô hình AI qua Kaggle Benchmarks, theo quy tắc ghi trước trong `protocol.md`. **Đây vẫn là nhãn do AI gán, chưa được người xác nhận.** `labels_v1.jsonl` và `../v2_draft/` được giữ nguyên.

## Kết quả

- 300 alert có nhãn: 109 keep, 191 drop (R 30/129, A 11/56, C 68/6). So với `labels_v1` có 28 thay đổi (15 keep → drop, 13 drop → keep).
- Hold-out: 34 keep, 74 drop, giống hệt bản nháp v2.
- 43 alert `unknown` vẫn là `unknown`. Nhãn gợi ý nằm ở `label_proposed` (27 keep, 16 drop).
- So với bản nháp v2 có 3 thay đổi, đều trong `spank_chain_payment.sol` thuộc tập train.

| Alert | Detector | Nháp → chốt | Phiếu | Lý do của bên thắng |
|---|---|---|---|---|
| [135] | reentrancy-no-eth (`joinChannel`) | keep → drop | 3/5 | Muốn gọi lại `joinChannel` thì bên I phải là hợp đồng, mà hợp đồng không ký được để đóng kênh |
| [136] | reentrancy-benign (`byzantineCloseChannel`) | drop → keep | 3/5 | Kênh còn mở trong lúc gọi token và khoản nạp bổ sung chưa bị xóa, nên gọi lại sẽ trả ETH lần nữa |
| [143] | reentrancy-events (`LCOpenTimeout`) | drop → keep (chỉ là gợi ý vì v1 là `unknown`) | 3/5 | Đây là lỗi SpankChain mà Curated đã ghi |

## Vòng 1: ba AI rà độc lập

Mỗi mô hình chỉ thấy tiêu chí, cảnh báo và toàn bộ mã nguồn đã bỏ chú thích. Tên file, nhãn cũ và ghi chú Curated đều bị ẩn.

| Mô hình | Khớp bản nháp v2 | Kappa so với bản nháp |
|---|---|---|
| Claude Sonnet 5.5 | 332/343 | 0.933 |
| GPT 6.2 Sol | 327/343 | 0.904 |
| Gemini 3.8 Flash | 339/343 | 0.976 |

Cả ba cùng khớp bản nháp ở 315/343 alert (275/300 alert có nhãn, 106/108 alert hold-out). Fleiss' kappa giữa ba mô hình là 0.887.

## Vòng 2: phân xử 28 alert

Claude Opus 5.5 và GPT 6.3 Astra đọc lập luận ẩn danh của hai phía cùng bằng chứng Curated, công cụ phân tích và sb-heists. Nhãn cuối là đa số trong 5 phiếu. Hai bên phân xử đồng ý với nhau ở 17/28 alert. 14/28 alert thuộc SpankChain, phần lớn vì GPT 6.2 Sol xét cả hàm thay vì chỉ xét vấn đề mà alert nêu.

[7] và [12] là cùng hàm `confirm` trong hai bản ví Parity. Tính riêng thì [7] được 3/5 phiếu keep và [12] được 4/5 phiếu drop. Theo quy tắc gộp code trùng, cả hai nhận drop với 6/10 phiếu. Quy tắc này có điểm yếu: thân hàm giống nhau nhưng bản 1 cho ai cũng gọi `initWallet`, còn bản 2 chỉ cho gọi khi ví chưa khởi tạo.

## Mức tin cậy

| Mức | Điều kiện | Cả 343 | 300 có nhãn | 108 hold-out |
|---|---|---|---|---|
| `can_xem` | Thắng sát nút 3/5, đổi nhãn so với bản nháp, phải gộp code trùng, hoặc Curated/sb-heists phản đối | 17 | 15 | 1 |
| `cao` | Ba AI đồng thuận, không nguồn nào phản đối và có ít nhất một nguồn ngoài AI ủng hộ | 211 | 183 | 70 |
| `trung_binh` | Các ca còn lại | 115 | 102 | 37 |

Điều kiện `can_xem` cho các ca đã phân xử được bổ sung sau khi có kết quả. Việc này chỉ đổi mức tin cậy, không đổi nhãn nào. Trong 121 alert keep ở mức `cao`, 99 alert có Curated hoặc sb-heists ủng hộ. Với nhiều alert drop, bằng chứng ngoài AI chỉ là không công cụ nào báo lỗi.

## Các alert nhóm nên đọc

- **[126]** `reentrancy_insecure.sol`, ca duy nhất ở hold-out (keep, 3/5). Curated ghi là reentrancy, nhưng hợp đồng mẫu không có hàm nạp tiền nên số dư luôn bằng 0.
- **[134]** `createChannel` của SpankChain (drop, 3/5). GPT 6.3 Astra chỉ ra rằng trong lúc gọi token, kênh có thể bị xóa rồi tạo lại bằng token thật, sau đó lệnh ghi của lần gọi đầu làm sai số dư. Lập luận này đáng kiểm chứng bằng test. [132] và [135] có tranh luận tương tự.
- **[136], [143]** đổi sang keep dù alert chỉ nêu bộ đếm `numChannels` hoặc một event. [141] nằm cùng hàm với [136] nhưng vẫn là drop, còn [147] nằm cùng hàm với [143] và cũng là drop. Nhóm nên thống nhất xem xét theo từng alert hay theo cả hàm.
- **[7], [12]** hàm `confirm` của Parity, xem phần trên.
- **[90]** TokenBank `0x627f…` (drop, 4/5). Curated ghi là reentrancy, nhưng chỉ owner gọi được hàm và sb-heists cũng kết luận không khai thác được.
- **[0]** (keep, 3/5). sb-heists khai thác được; hai AI ở vòng 1 chỉ xét lệnh `push`.
- **[138]–[142], [144]** là các alert phụ về bộ đếm hoặc event trong SpankChain, đều drop 3/5.

## Giới hạn

- Cả năm mô hình dùng chung `../v2_draft/criteria.md`, nên mức đồng thuận cao chưa chứng minh tiêu chí là đúng. Riêng họ C coi mọi lời gọi cấp thấp không kiểm tra kết quả là keep.
- 323/343 nhãn trùng với nhãn phổ biến nhất của detector tương ứng, nên một mô hình chỉ nhìn tên detector cũng đạt điểm cao.
- Các cột `cu_*` là kết quả FPShield cũ, dùng tiêu chí khác và không có phiếu. Nếu dùng bộ nhãn này để chấm chính các mô hình đã tham gia gán nhãn thì điểm sẽ bị thiên lệch.
- Phiếu của Composer 2.5 nằm trong `excluded/` và không được tính.

## Các file và cách chạy lại

- `labels_v2_multi.jsonl`: cùng định dạng với `labels_v1.jsonl`, thêm phiếu của từng mô hình và mức tin cậy.
- `review_multi.csv`: đủ 343 alert kèm lý do của từng AI. Điền `keep` hoặc `drop` vào cột `nhom_chot`.
- `votes/`, `judges/`: phiếu gốc của hai vòng. `prior/`: kết quả FPShield cũ.
- `inputs/`: bộ đề để dán vào giao diện chat khi không chạy qua API.

Tổng chi phí khoảng 2,68 USD trong hạn mức miễn phí 10 USD mỗi ngày của Kaggle. 13 phiếu của Gemini và 32 phiếu của Claude bị thiếu ở lượt đầu do phản hồi rỗng hoặc giới hạn chạy song song, và đã được chạy bù. Các task trên Kaggle đều ở chế độ riêng tư.

```powershell
python scripts/kaggle_review_task.py blind <ten-task> blind.py medium
kaggle b t push <ten-task> -f blind.py --wait
kaggle b t run <ten-task> -m <mo-hinh> --wait
kaggle b t download <ten-task> -o out
python scripts/multi_ai_review.py add <mo-hinh> <duong-dan>/votes.jsonl
python scripts/multi_ai_review.py merge
```

Vòng phân xử dùng chế độ `judge` và chép kết quả vào `judges/`. Có thể chạy trực tiếp bằng API key với `python scripts/multi_ai_review.py run <provider> <model>`; nhánh này chưa được thử với API thật.
