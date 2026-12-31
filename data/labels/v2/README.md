# Bộ nhãn v2 của SlaTriage: quá trình xây dựng và xử lý

Tài liệu này mô tả bộ nhãn `data/labels/labels_v2.jsonl` được chốt ngày 31/12/2026 và cách bộ nhãn đó được chuyển thành dữ liệu huấn luyện trong `data/retrain/`. Phần xử lý dataset cho hội đồng gốc được viết kỹ hơn ở `docs/DATASET_RETRAIN.md`. Cách chạy huấn luyện nằm ở `docs/RETRAIN_COUNCIL.md` (hội đồng gốc) và `docs/RETRAIN.md` (phương án thử nghiệm).

> **Nguồn gốc nhãn.** Nhãn v2 do nhiều mô hình AI gán theo một bộ tiêu chí chung, có đối chiếu với ghi chú của SmartBugs Curated, test khai thác sb-heists và các công cụ phân tích khác. Nhóm chấp nhận nguyên cả bộ nhãn. Từng alert chưa được người kiểm tra riêng (cột `nhom_chot` trong `../v2_multi/review_multi.csv` còn trống). Khi viết báo cáo cần nêu rõ điều này.

## 1. Tóm tắt

| | Giá trị |
|---|---|
| Nguồn | SmartBugs Curated, 143 file Solidity |
| Alert | 343 alert Slither thuộc ba họ R, A, C trên 112 file |
| Alert được dùng | 300 (109 keep, 191 drop). 43 alert `unknown` không được dùng |
| Train | 192 alert (75 keep, 117 drop) |
| Hold-out | 108 alert (34 keep, 74 drop), giữ nguyên danh sách 34 file của v1 |
| Thay đổi so với v1 | 28 nhãn (15 keep → drop, 13 drop → keep) |
| Mã khóa | `214f05f3bdb7da1b` (xem `lock.json`) |

`keep` nghĩa là vấn đề mà alert nêu là có thật. `drop` nghĩa là báo nhầm hoặc nằm ngoài phạm vi của họ đó. Ký hiệu `[n]` là vị trí của alert trong file nhãn, đếm từ 0.

```
SmartBugs Curated → Slither → 343 alert → nhãn v1 (ghép tự động theo số dòng)
  → tiêu chí gán nhãn → 4 lượt rà bằng một AI → bản nháp v2
  → đối chiếu với công cụ phân tích và sb-heists
  → 3 AI khác hãng rà độc lập → 2 AI phân xử 28 ca bất đồng → nhãn v2
  → làm sạch đầu vào, dựng ngữ cảnh code, chia fold → data/retrain/dataset.jsonl
```

## 2. Dữ liệu gốc và nhãn v1

### 2.1 Thu thập alert

Slither được chạy trên 143 file của SmartBugs Curated (`scripts/prepare_curated.py`). 141 file chạy được. Hai file `reentrancy_bonus.sol` và `reentrancy_cross_function.sol` làm Slither 0.11 dừng vì lỗi nội bộ khi xử lý phép gán tuple.

Chỉ giữ alert của các detector có trong `configs/detectors_map.yaml`:

| Họ | Ý nghĩa | Detector xuất hiện trong dữ liệu |
|---|---|---|
| R | Reentrancy | `reentrancy-eth`, `reentrancy-no-eth`, `reentrancy-benign`, `reentrancy-events`, `reentrancy-unlimited-gas` |
| A | Kiểm soát truy cập | `arbitrary-send-eth`, `controlled-array-length`, `suicidal`, `tx-origin` |
| C | Lời gọi cấp thấp không kiểm tra kết quả | `unchecked-lowlevel`, `unchecked-send`, `unchecked-transfer`, `controlled-delegatecall` |

Kết quả là 343 alert trên 112 file. 29 file còn lại không có alert nào thuộc ba họ.

### 2.2 Cách v1 gán nhãn

v1 gán nhãn tự động bằng `src/slatriage/label_match.py`. Một alert được coi là khớp với một ghi chú của Curated nếu có dòng nằm cách ghi chú đó không quá 5 dòng.

- Khớp đúng một ghi chú: `keep`.
- Không khớp ghi chú nào: `drop`.
- Khớp từ hai ghi chú trở lên: `unknown`.

Tập hold-out gồm 34 trong 112 file, chọn ngẫu nhiên theo file với seed 0 và tỷ lệ 30% (`../holdout_sources.json`).

### 2.3 Vì sao phải rà lại

1. **Bỏ sót điều kiện cùng họ.** Thiết kế yêu cầu ghi chú phải cùng họ với alert. Với các loại lỗi ngoài R/A/C như `bad_randomness`, `front_running` hay `time_manipulation`, hàm ghép không xác định được họ và bỏ qua điều kiện này. Vì vậy 18 alert được gán `keep` chỉ vì nằm gần một lỗi khác loại. Ví dụ [39] là cảnh báo reentrancy nhưng hợp đồng chỉ dùng `transfer`, vốn chỉ chuyển 2300 gas. Lỗi này đã được sửa trong `label_match.py`.
2. **Curated chỉ ghi một loại lỗi cho mỗi file.** Lỗi thật thuộc loại khác bị gán `drop`. Ví dụ [294] nằm trong thư mục `unchecked_low_level_calls` và có lỗi reentrancy rõ ràng: gửi ETH bằng `call.value` rồi mới xóa số dư.
3. **Cùng một đoạn code nhận hai nhãn.** Hợp đồng `0x627f…` có mặt ở hai thư mục. Cùng cảnh báo reentrancy đó là `keep` ở [90] và `drop` ở [190].
4. **Ghép theo khoảng cách dòng.** Lỗi `suicidal` [8] bị gán `drop` vì ghi chú của Curated nằm ở hàm `initWallet` (dòng 223), còn alert nằm ở hàm `kill` (dòng 229).

## 3. Tiêu chí gán nhãn v2

Bản đầy đủ bằng tiếng Anh nằm trong `criteria.md`. Mỗi alert chỉ được xét theo đúng vấn đề nó nêu, trong đúng họ của nó. Hai alert có code giống hệt nhau phải có cùng nhãn.

**Họ R (reentrancy, SWC-107).** `keep` khi đủ cả bốn điều kiện:

1. Lời gọi ngoài chuyển đủ gas, chẳng hạn `call.value` hoặc gọi tới hợp đồng, token do người dùng chọn.
2. Bên được gọi có thể do kẻ tấn công kiểm soát.
3. Trạng thái quan trọng được ghi sau lời gọi hoặc đang sai lệch trong lúc gọi, nên gọi lại chính hàm đó hay hàm khác sẽ có lợi.
4. Không có khóa chặn reentrancy hiệu quả.

`drop` khi chỉ dùng `send`/`transfer` ETH, sau lời gọi chỉ có event, bên được gọi là hợp đồng tin cậy do người triển khai chọn, trạng thái bị ghi là vô hại, trạng thái đã cập nhật trước lời gọi, hoặc đã có khóa chặn.

**Họ A (kiểm soát truy cập).**

| Detector | `keep` | `drop` |
|---|---|---|
| `tx-origin` | `tx.origin` được dùng để kiểm tra quyền | Các cách dùng khác |
| `suicidal` | Người không có quyền hủy được hợp đồng, trực tiếp hoặc qua một chỗ thiếu kiểm tra quyền trong cùng hợp đồng | Chỉ người có quyền hủy được |
| `arbitrary-send-eth` | Người không có quyền lấy được ETH của hợp đồng hoặc chuyển ETH tới địa chỉ tùy ý, kể cả khi lớp bảo vệ duy nhất bị hỏng (ví dụ `tx.origin`) | Tiền chỉ về chủ sở hữu hoặc người nhận cố định; trả thưởng theo luật chơi, đấu giá (kể cả khi số ngẫu nhiên yếu); hoàn tiền; 0 wei; nhánh không chạy tới được |
| `controlled-array-length` | Người dùng thường đặt được độ dài mảng động thành giá trị tùy ý, trực tiếp hoặc qua underflow, dẫn tới ghi đè storage | `push` thông thường hoặc tăng có giới hạn |

**Họ C (SWC-104).** Theo định nghĩa của SmartBugs: "`call()`, `callcode()`, `delegatecall()` or `send()` fails and it is not checked".

- `unchecked-send`, `unchecked-lowlevel`: `keep` mỗi khi giá trị trả về bị bỏ qua, không xét người nhận hay mức độ nghiêm trọng. Chỉ `drop` khi giá trị đó thực sự được kiểm tra.
- `unchecked-transfer` (lời gọi ERC20 cấp cao) và `controlled-delegatecall` (giá trị trả về đã được kiểm tra) nằm ngoài định nghĩa nên là `drop`.

Ghi chú của Curated được dùng làm bằng chứng. Nếu Curated ghi cùng loại lỗi tại cùng vị trí thì mặc định là `keep`, trừ khi có bằng chứng rõ ràng ngược lại.

## 4. Bản nháp v2

Bản nháp nằm trong `../v2_draft/`. Mọi lượt ở bước này dùng cùng một mô hình AI (Grok).

1. Lượt 1 đọc code và đề xuất nhãn. Ở lượt này AI đã biết một số lỗi của cấu hình E trên hold-out.
2. Lượt 2 gồm các phiên độc lập, chỉ theo `criteria.md`, không xem nhãn cũ hay dự đoán của mô hình.
3. Lượt 3 chia lại nhóm file và ẩn cả ghi chú Curated lẫn tên thư mục.
4. Lượt 4 yêu cầu tìm lập luận cho nhãn ngược lại trước khi quyết định.
5. Hai phiên phân xử lần theo đường khai thác cụ thể cho các ca khó.

Bốn lượt trùng nhau ở 333/343 alert (Fleiss' kappa 0.966). Một lượt kiểm tra thứ năm xem lại 311 alert kèm nhãn đã chốt và xác nhận 308 alert. 32 alert còn lại thuộc các file chỉ có cảnh báo họ C và được kiểm tra riêng. Vì dùng chung một mô hình, các con số này chỉ cho thấy tính nhất quán.

## 5. Đối chiếu với công cụ bên ngoài

Bước này cung cấp bằng chứng tham khảo và không trực tiếp sửa nhãn nào. Chi tiết ở `../v2_draft/tool_check.md`.

### 5.1 Tám công cụ phân tích

Kết quả của Mythril, Oyente, Osiris, Securify, SmartCheck, Manticore và Maian lấy từ bộ kết quả công bố của Durieux và cộng sự (ICSE 2020). 67 file nằm trong phần `icse20` nên số dòng được căn lại theo mã nguồn gốc của `smartbugs-wild`. Conkas được chạy trực tiếp với `max-depth=25`, tối đa 150 giây mỗi file. HoneyBadger bị loại vì chỉ tìm honeypot.

Một công cụ được tính là báo lỗi khi có phát hiện cùng loại tại cùng vị trí: lệch tối đa 1 dòng với họ C, `tx-origin` và `controlled-array-length`; nằm trong thân hàm với các alert còn lại. Maian chỉ báo ở mức file.

Số alert có nhãn khớp với công cụ, tính lại trên nhãn v2 cuối cùng:

| Coi là lỗi khi | v1 | v2 | 28 alert đổi nhãn (v1 → v2) |
|---|---|---|---|
| Ít nhất 1 công cụ báo | 216/300 | 212/300 | 16 → 12 |
| Ít nhất 2 công cụ báo | 248/300 | 262/300 | 7 → 21 |

| Họ | Alert `keep` có ≥ 2 công cụ báo | Alert `drop` có ≥ 2 công cụ báo |
|---|---|---|
| R | 24/30 | 17/129 |
| A | 4/11 | 1/56 |
| C | 61/68 | 0/6 |

Kết luận phụ thuộc ngưỡng. Conkas không xét lượng gas nên báo reentrancy cả với `send` và `transfer`. Oyente và Osiris dùng chung nền tảng mã. Họ A có ít công cụ hỗ trợ.

### 5.2 Công cụ chạy bổ sung

| Nguồn | Kết quả trên nhãn v2 |
|---|---|
| sb-heists (commit f6770ce, 195 test Hardhat trên 91 hợp đồng) | R: 25 alert `keep` khai thác được, 1 alert `drop` ([90]) không khai thác được. A: 8 alert `keep` khai thác được. C: 17 alert `keep` khai thác được, 30 alert `keep` bị xếp là không khai thác được |
| solc 0.4.25 | Cảnh báo ở 68/68 alert `keep` và 0/6 alert `drop` của họ C |
| Solhint 3.3.8, Semgrep 1.190 | Chỉ để tham khảo. Luật reentrancy của Solhint bỏ qua `call`, luật Semgrep viết cho Solidity mới |

30 ca lệch ở họ C đến từ khác biệt định nghĩa: sb-heists đòi hỏi hậu quả khai thác được, còn tiêu chí v2 chỉ đòi hỏi giá trị trả về bị bỏ qua. Cảnh báo của solc gần trùng định nghĩa họ C nên mức khớp chủ yếu cho thấy tiêu chí được áp dụng nhất quán.

## 6. Chốt nhãn bằng nhiều AI

Quy tắc được ghi lại lúc 08:57 ngày 31/12/2026, trước khi có phiếu nào (`../v2_multi/protocol.md`). Các mô hình chạy qua Kaggle Benchmarks bằng task riêng tư do `scripts/kaggle_review_task.py` tạo. Việc gộp phiếu do `scripts/multi_ai_review.py` thực hiện.

### 6.1 Vòng 1: ba AI rà độc lập

Mỗi yêu cầu chứa tối đa 15 alert của cùng một file, kèm toàn bộ mã nguồn đã bỏ chú thích. Tên file, đường dẫn, nhãn cũ, bản nháp và ghi chú Curated đều bị ẩn. Thứ tự file được xáo trộn. Mức suy luận là `medium`.

| Mô hình | Khớp bản nháp | Kappa so với bản nháp |
|---|---|---|
| Claude Sonnet 5.5 | 332/343 | 0.933 |
| GPT 6.2 Sol | 327/343 | 0.904 |
| Gemini 3.8 Flash | 339/343 | 0.976 |

Cả ba cùng khớp bản nháp ở 315/343 alert (275/300 alert được dùng, 106/108 alert hold-out). Fleiss' kappa giữa ba mô hình là 0.887. Các alert này được chốt với trạng thái `dong_thuan`.

13 phiếu của Gemini và 32 phiếu của Claude bị thiếu ở lượt đầu do phản hồi rỗng hoặc giới hạn chạy song song, và đã được chạy bù bằng cùng mô hình. Không dùng Grok ở bước này vì Grok tạo bản nháp. Phiếu của Composer 2.5 bị loại từ trước vì chấm khác nhau cho code giống hệt nhau.

### 6.2 Vòng 2: phân xử 28 alert

Claude Opus 5.5 và GPT 6.3 Astra (mức suy luận `high`) đọc lập luận ẩn danh, đã xáo trộn của hai phía, cùng bằng chứng từ Curated, các công cụ và sb-heists. Nhãn cuối là đa số trong 5 phiếu. Bản nháp và các lượt chạy FPShield cũ không có phiếu.

Hai bên phân xử đồng ý với nhau ở 17/28 alert. 14/28 alert thuộc `spank_chain_payment.sol`. Ba nhãn đổi so với bản nháp, đều trong file này và đều thắng 3/5: [135] keep → drop, [136] drop → keep, [143] drop → keep (chỉ là gợi ý vì [143] là `unknown`).

### 6.3 Gộp code trùng

Các alert có cùng detector, cùng thân hàm và cùng nội dung cảnh báo phải có cùng nhãn. [7] và [12] là cùng hàm `confirm` trong hai bản ví Parity. Tính riêng, [7] được 3/5 phiếu `keep` và [12] được 4/5 phiếu `drop`. Gộp phiếu cho kết quả `drop` với 6/10. Quy tắc này có hạn chế: thân hàm giống nhau nhưng bản 1 cho bất kỳ ai gọi `initWallet`, còn bản 2 chỉ cho gọi khi ví chưa khởi tạo.

### 6.4 Mức tin cậy

| Mức | Điều kiện | 343 alert | 300 alert dùng | 108 hold-out |
|---|---|---|---|---|
| `can_xem` | Thắng 3/5, đổi nhãn so với bản nháp, phải gộp code trùng, hoặc Curated/sb-heists phản đối | 17 | 15 | 1 |
| `cao` | Ba AI đồng thuận, không nguồn nào phản đối, có ít nhất một nguồn ngoài AI ủng hộ | 211 | 183 | 70 |
| `trung_binh` | Các ca còn lại | 115 | 102 | 37 |

Bằng chứng mạnh là Curated ghi cùng loại lỗi tại vị trí đó hoặc kết luận của sb-heists (kết luận "không khai thác được" không áp dụng cho họ C). Bằng chứng vừa là từ hai công cụ cùng báo, hoặc cảnh báo của solc với họ C. Việc không công cụ nào báo chỉ là bằng chứng yếu cho `drop`.

Điều kiện `can_xem` cho các ca đã phân xử được bổ sung sau khi có kết quả và không làm đổi nhãn nào. Mức tin cậy không được đưa vào mô hình. Nó chỉ dùng để báo cáo thêm F1 khi bỏ các ca `can_xem`.

## 7. Kết quả

### 7.1 Phân bố

Mỗi ô ghi số `keep` / `drop`.

| Họ | Train v1 | Train v2 | Hold-out v1 | Hold-out v2 | Tổng v2 |
|---|---|---|---|---|---|
| R | 25 / 72 | 21 / 76 | 11 / 51 | 9 / 53 | 30 / 129 |
| A | 7 / 37 | 7 / 37 | 7 / 16 | 4 / 19 | 11 / 56 |
| C | 44 / 7 | 47 / 4 | 17 / 6 | 21 / 2 | 68 / 6 |
| Tổng | 76 / 116 | 75 / 117 | 35 / 73 | 34 / 74 | 109 / 191 |

| Detector | Họ | Train | Hold-out |
|---|---|---|---|
| `reentrancy-benign` | R | 1 / 11 | 0 / 17 |
| `reentrancy-eth` | R | 19 / 8 | 9 / 2 |
| `reentrancy-events` | R | 0 / 17 | 0 / 13 |
| `reentrancy-no-eth` | R | 1 / 6 | 0 / 8 |
| `reentrancy-unlimited-gas` | R | 0 / 34 | 0 / 13 |
| `arbitrary-send-eth` | A | 1 / 17 | 2 / 9 |
| `controlled-array-length` | A | 2 / 20 | 1 / 10 |
| `suicidal` | A | 3 / 0 | 0 / 0 |
| `tx-origin` | A | 1 / 0 | 1 / 0 |
| `controlled-delegatecall` | C | 0 / 3 | 0 / 0 |
| `unchecked-lowlevel` | C | 38 / 0 | 10 / 0 |
| `unchecked-send` | C | 9 / 0 | 11 / 0 |
| `unchecked-transfer` | C | 0 / 1 | 0 / 2 |

89 trong 109 alert `keep` trùng vị trí và loại lỗi với ghi chú Curated. Chỉ một alert `drop` đi ngược ghi chú đó là [90]: hàm `WithdrawToHolder` chỉ chủ sở hữu gọi được, và sb-heists cũng kết luận không khai thác được.

### 7.2 Các thay đổi so với v1

Trong 15 alert chuyển sang `drop`, 13 alert thuộc nhóm 18 alert mà v1 gán `keep` theo lỗi khác loại (mục 2.3). Hai alert còn lại là [19] và [90]. Trong 13 alert chuyển sang `keep`, 10 alert nằm ở file mà Curated ghi một loại lỗi khác. Tập train có 15 thay đổi, hold-out có 13.

| Alert | Tập | File | Detector | v1 → v2 | Phiếu | Lý do |
|---|---|---|---|---|---|---|
| [8] | train | `parity_wallet_bug_1.sol` | `suicidal` | drop → keep | 3/3 | initWallet (dòng 223) không kiểm tra quyền nên ai cũng chiếm được owner rồi gọi kill (dòng 229). |
| [9] | train | `parity_wallet_bug_1.sol` | `unchecked-lowlevel` | drop → keep | 3/3 | Fallback của Wallet bỏ qua giá trị trả về của _walletLibrary.delegatecall(msg.data) tại dòng 437. |
| [19] | hold-out | `rubixi.sol` | `controlled-array-length` | keep → drop | 3/3 | Dòng 61 chỉ participants.push(...) khi thêm người chơi, đây là tăng mảng thông thường. |
| [20] | hold-out | `rubixi.sol` | `unchecked-send` | drop → keep | 3/3 | collectAllFees bỏ qua giá trị trả về của creator.send(collectedFees) tại dòng 85. |
| [21] | hold-out | `rubixi.sol` | `unchecked-send` | drop → keep | 3/3 | collectPercentOfFees bỏ qua giá trị trả về của creator.send(feesToCollect) tại dòng 103. |
| [22] | hold-out | `rubixi.sol` | `unchecked-send` | drop → keep | 3/3 | collectFeesInEther bỏ qua giá trị trả về của creator.send(_amt) tại dòng 95. |
| [23] | hold-out | `rubixi.sol` | `unchecked-send` | drop → keep | 3/3 | addPayout bỏ qua giá trị trả về của participants[payoutOrder].etherAddress.send(payoutToSend) tại dòng 74. |
| [39] | train | `etheraffle.sol` | `reentrancy-unlimited-gas` | keep → drop | 3/3 | endRaffle hoàn vé bằng contestants[i].addr.transfer tại dòng 150, chỉ 2300 gas. |
| [46] | train | `lucky_doubler.sol` | `unchecked-send` | drop → keep | 3/3 | init bỏ qua giá trị trả về của msg.sender.send(msg.value) tại dòng 60. |
| [48] | train | `lucky_doubler.sol` | `reentrancy-unlimited-gas` | keep → drop | 3/3 | Các lời gọi ngoài trong join đều dùng .send tại dòng 74 và 102, chỉ 2300 gas. |
| [49] | train | `lucky_doubler.sol` | `reentrancy-unlimited-gas` | keep → drop | 3/3 | Hoàn phần dư trong join dùng msg.sender.send tại dòng 74, chỉ 2300 gas. |
| [57] | train | `auction.sol` | `reentrancy-unlimited-gas` | keep → drop | 3/3 | bid hoàn tiền người dẫn đầu bằng currentFrontrunner.send tại dòng 23, chỉ 2300 gas. |
| [58] | train | `dos_address.sol` | `controlled-array-length` | keep → drop | 3/3 | Dòng 24 chỉ creditorAddresses.push(msg.sender) trong vòng lặp, đây là tăng mảng thông thường. |
| [72] | hold-out | `eth_tx_order_dependence_minimal.sol` | `reentrancy-unlimited-gas` | keep → drop | 3/3 | setReward hoàn thưởng cũ bằng owner.transfer(reward) tại dòng 23, chỉ 2300 gas. |
| [74] | hold-out | `FindThisHash.sol` | `arbitrary-send-eth` | keep → drop | 3/3 | Dòng 18 chuyển 1000 ether cho msg.sender khi giải đúng hash, đây là trả thưởng theo luật chơi. |
| [77] | hold-out | `crypto_roulette.sol` | `controlled-array-length` | keep → drop | 3/3 | Dòng 43 chỉ gamesPlayed.push(game), đây là tăng mảng thông thường. |
| [78] | hold-out | `crypto_roulette.sol` | `reentrancy-unlimited-gas` | keep → drop | 3/3 | play trả thưởng bằng msg.sender.transfer(this.balance) tại dòng 47, chỉ 2300 gas. |
| [90] | train | `0x627fa6…` | `reentrancy-eth` | keep → drop | 4/5 | Chỉ owner gọi được WithdrawToHolder nên người nhận không gọi lại được. initTokenBank chỉ sửa biến owner bị che trong Token, còn onlyOwner dùng Ownable.owner. |
| [91] | train | `0x627fa6…` | `unchecked-lowlevel` | drop → keep | 3/3 | WithdrawToken bỏ qua giá trị trả về của token.call(...) ở dòng 43. |
| [130] | train | `spank_chain_payment.sol` | `reentrancy-eth` | drop → keep | 4/5 | isOpen vẫn true trong lúc gọi token (dòng 803-813); có thể gọi consensusCloseChannel hoặc gọi lại chính hàm này để nhận tiền lần hai. |
| [136] | train | `spank_chain_payment.sol` | `reentrancy-benign` | drop → keep | 3/5 | Token do người tạo kênh chọn (405) có thể re-enter byzantineCloseChannel tại 804-808 khi isOpen còn true (813), còn ethBalances[2]/[3] chưa bị xóa, nên các dòng 772-774 cộng lại và trả ETH lặp lại. |
| [148] | train | `ether_lotto.sol` | `arbitrary-send-eth` | keep → drop | 3/3 | play chuyển FEE_AMOUNT bằng bank.transfer ở dòng 49 tới bank do chủ hợp đồng đặt, không phải gửi tùy ý. |
| [149] | train | `ether_lotto.sol` | `reentrancy-unlimited-gas` | keep → drop | 3/3 | play dùng bank.transfer và msg.sender.transfer ở dòng 49-52, chỉ 2300 gas nên pot=0 ở dòng 55 không bị tái nhập. |
| [150] | hold-out | `governmental_survey.sol` | `arbitrary-send-eth` | keep → drop | 3/3 | resetInvestment gửi owner.send ở dòng 35 tới owner cố định, phần jackpot trả lastInvestor theo luật trò chơi. |
| [153] | hold-out | `governmental_survey.sol` | `reentrancy-unlimited-gas` | keep → drop | 3/3 | resetInvestment dùng send ở dòng 34-35 với 2300 gas nên không tái nhập được trước khi reset jackpot. |
| [289] | train | `0xb620ce…` | `controlled-array-length` | drop → keep | 3/3 | Dòng 114 cho onlyPlayers gán seed.length = _add thành giá trị tùy ý, có thể thu nhỏ mảng rồi ghi ngoài biên. |
| [294] | hold-out | `0xb7c5c5…` | `reentrancy-eth` | drop → keep | 3/3 | Dòng 25 gửi balances[msg.sender] bằng call không giới hạn gas rồi dòng 26 mới xóa số dư, không có khóa tái nhập. |
| [337] | hold-out | `lotto.sol` | `arbitrary-send-eth` | drop → keep | 3/3 | Dòng 27 cho bất kỳ msg.sender nào nhận this.balance sau khi payedOut, không kiểm tra chủ sở hữu. |

### 7.3 Những gì được giữ nguyên hoặc để ngoài

- **43 alert `unknown`** vẫn là `unknown` để v2 chấm trên đúng 300 alert của v1. Nhãn gợi ý nằm ở trường `label_proposed` (27 `keep`, 16 `drop`; cả 24 alert họ C đều được gợi ý `keep`).
- **`controlled-delegatecall`** vẫn thuộc họ C và mang nhãn `drop` theo tiêu chí. Cả 3 alert loại này nằm trong tập train.
- **Cách chia train/hold-out** giữ nguyên như v1.
- **32 cảnh báo tìm thêm** ngoài 343 alert (`../v2_draft/new_alerts.csv`) không được đưa vào. 30 cảnh báo đến từ nguồn khác Slither, nên mô hình sẽ học một kiểu alert mà lúc chấm không gặp. Chỉ thêm mẫu `keep` mà thiếu mẫu `drop` cùng nguồn còn khiến mô hình đoán theo nguồn.
- **SolidiFI** (6955 alert) không nằm trong `dataset.jsonl`. Nhãn ở đây phụ thuộc thư mục chứa file: cùng hàm `executeProposal` của hợp đồng gốc là `keep` trong thư mục `Re-entrancy` và `drop` trong thư mục `tx.origin`. 962 alert `reentrancy-unlimited-gas` mang nhãn `keep`, trái với tiêu chí v2. Phần đáng tin chỉ còn một số ít mẫu lỗi được chèn lặp đi lặp lại. Riêng quy trình train lại hội đồng gốc dùng 78 mẫu như vậy, đã gán lại nhãn theo tiêu chí v2, làm tập học phụ (`data/retrain/solidifi_v2.jsonl`, xem mục 8 của `docs/DATASET_RETRAIN.md`).

## 8. Các trường trong `labels_v2.jsonl`

File giữ nguyên mọi trường của v1 nên các script cũ vẫn đọc được.

| Trường | Ý nghĩa |
|---|---|
| `alert_id`, `detector`, `impact`, `confidence`, `description`, `lines` | Thông tin alert từ Slither |
| `source` | Đường dẫn file trong SmartBugs Curated |
| `family` | R, A hoặc C |
| `label` | Nhãn v2: `keep`, `drop` hoặc `unknown` |
| `snippet`, `source_slither`, `curated_categories` | Giữ lại từ v1. `snippet` chỉ dùng ở chế độ `strict` và để đối chiếu code trong `dataset.jsonl` |
| `label_v1`, `label_v2_draft` | Nhãn gốc và nhãn nháp |
| `label_proposed` | Nhãn sau khi gộp phiếu, có cả cho alert `unknown` |
| `multi_votes`, `multi_judges` | Phiếu vòng 1 và vòng 2 |
| `multi_status` | `dong_thuan`, `phan_xu` hoặc `gop_code_trung` |
| `multi_confidence` | `cao`, `trung_binh` hoặc `can_xem` |
| `evidence_for`, `evidence_against` | Bằng chứng ủng hộ và phản đối |
| `review_reason` | Lý do ngắn |
| `review_status` | Luôn là `ai_multi` |

## 9. Chuyển thành dữ liệu huấn luyện

Lệnh `python scripts/retrain.py build` tạo `data/retrain/dataset.jsonl` gồm 300 dòng. Mã xử lý nằm trong `src/slatriage/retrain/context.py` và `data.py`.

### 9.1 Loại hold-out khỏi train

Mọi alert thuộc 34 file trong `holdout_sources.json` được đánh dấu `split = holdout`. Trong số đó 31 file có alert được chấm. 192 alert train đến từ 77 file. Không có file nào ở hai bên trùng toàn bộ nội dung.

Có 8 alert hold-out (2 `keep`, 6 `drop`) mà thân hàm và nội dung cảnh báo giống hệt một alert trong tập train, dù nằm ở file khác. Chúng được đánh dấu `twin_in_train` và báo cáo có thêm F1 khi bỏ 8 alert này. Tập hold-out chính vẫn giữ đủ 108 alert. Nếu nới tiêu chí thành cùng detector và thân hàm giống từ 90% trở lên thì có 20 alert (11 `keep`, 9 `drop`). Báo cáo của hội đồng gốc có thêm cột `without_near_copies` cho trường hợp này.

### 9.2 Làm sạch đầu vào

Phần này áp dụng cho chế độ mặc định `clean`. Chế độ `strict` giữ nguyên prompt cũ.

| Vấn đề ở prompt cũ | Cách xử lý |
|---|---|
| `alert_id` và `source` chứa tên thư mục, tức loại lỗi Curated đã ghi | Không đưa hai trường này vào prompt |
| Mô tả của Slither chứa đường dẫn file | Thay `(…/reentrancy_x.sol#25)` bằng `(#25)` |
| 137 alert có ghi chú `// <yes> <report> …` trong 500 ký tự đầu của snippet | Xóa toàn bộ chú thích trong mã nguồn, giữ nguyên số dòng |
| Vài tên hợp đồng nói thẳng đáp án, ví dụ `Reentrancy_insecure` | Đổi thành tên trung tính dạng `C1a2b` |

Chương trình dừng nếu đầu vào còn sót đường dẫn, `alert_id` hoặc ghi chú của Curated.

### 9.3 Dựng ngữ cảnh code

Prompt cũ chỉ lấy 500 ký tự đầu của snippet, làm 228/343 alert bị cắt. Trong 297 alert có chỉ rõ dòng lệnh, 165 alert bị thiếu ít nhất một dòng như vậy. Ngữ cảnh mới chứa đủ các dòng này cho cả 297 alert và đánh dấu chúng bằng `>`.

- Với file ngắn (tối đa khoảng 3600 ký tự), đưa cả file. 95/300 alert thuộc trường hợp này.
- Với file dài, lấy hàm chứa alert. Nếu hàm quá dài thì giữ phần đầu hàm và vùng quanh các dòng được nêu.
- Sau đó bổ sung theo thứ tự ưu tiên cho tới khi hết chỗ: modifier của hàm, các hàm khác thay đổi cùng mảng (với `controlled-array-length`), các hàm gán biến chủ sở hữu, hàm gọi tới nếu hàm đang xét là `internal`/`private`, hàm được gọi, các hàm Slither liệt kê cho reentrancy liên hàm, và khai báo biến trạng thái liên quan.
- Họ C chỉ cần đoạn quanh lời gọi nên giới hạn khoảng 1400 ký tự.
- Mô tả alert dài quá 1100 ký tự được cắt bớt ở phần liệt kê cuối.

Theo tokenizer của Qwen2.5-Coder, prompt dài nhất của hội đồng gốc khoảng 2400 token (giới hạn 2560), còn của phương án thử nghiệm khoảng 1900 token (giới hạn 2048). Ví dụ dưới đây với [294] theo dạng của phương án thử nghiệm. Dạng của hội đồng gốc có cùng nội dung và được minh họa ở mục 9 của `docs/DATASET_RETRAIN.md`.

```
Detector: reentrancy-eth
Alert:
Reentrancy in keepMyEther.withdraw() (#23-27):
External calls:
- msg.sender.call.value(balances[msg.sender])() (#25)
State variables written after the call(s):
- balances[msg.sender] = 0 (#26)
...

Source code (lines marked > are referenced by the alert):
 7: pragma solidity ^0.4.23;
 16: contract keepMyEther {
>17:     mapping(address => uint256) public balances;
...
 23:     function withdraw() public {
>25:         msg.sender.call.value(balances[msg.sender])();
>26:         balances[msg.sender] = 0;
 27:     }
 28: }
```

### 9.4 Chia fold để đánh giá chéo

Chỉ tập train được chia fold. Các file có chung ít nhất một alert giống hệt nhau được gộp thành một nhóm, cho ra 54 nhóm từ 77 file. Mỗi nhóm nằm trọn trong một fold. Thuật toán tham lam xếp nhóm sao cho số `keep`/`drop` của từng họ cân bằng nhất có thể.

| Fold | R | A | C |
|---|---|---|---|
| 0 | 3 / 18 | 1 / 6 | 9 / 2 |
| 1 | 10 / 11 | 1 / 11 | 9 / 0 |
| 2 | 2 / 17 | 2 / 7 | 9 / 1 |
| 3 | 2 / 16 | 2 / 6 | 10 / 0 |
| 4 | 4 / 14 | 1 / 7 | 10 / 1 |

Một nhóm 10 hợp đồng kiểu ví (`ETH_FUND`, `Private_Bank`, `WALLET`…) dùng chung đoạn code `Log` chứa 10 trong 21 alert `keep` của họ R, nên fold 1 lệch hơn các fold khác. Tách nhóm này ra sẽ làm điểm đánh giá chéo cao giả tạo.

Năm detector có cả hai nhãn trong tập train được gọi là nhóm khó: `reentrancy-eth`, `reentrancy-no-eth`, `reentrancy-benign`, `arbitrary-send-eth`, `controlled-array-length`. Nhóm này có 86 alert train (24 `keep`) và 58 alert hold-out (12 `keep`).

### 9.5 Các trường trong `dataset.jsonl`

Mô hình ngôn ngữ chỉ thấy `family`, `detector`, `description` và `code`. Hội đồng gốc thấy thêm số dòng đầu tiên của alert. Bộ phân loại đối chứng dùng thêm `impact`, `confidence`, `n_lines` và `scope` (riêng phần hàm chứa alert). Các trường `alert_id`, `source`, `n`, `split`, `group`, `fold`, `fingerprint`, `label_v1`, `label_confidence`, `twin_in_train`, `full_file` và `points` phục vụ quản lý và đánh giá.

## 10. Giới hạn

- Nhãn do AI gán. Mọi mô hình dùng chung một bộ tiêu chí nên đồng thuận cao không chứng minh tiêu chí là đúng.
- Lượt rà đầu tiên được thực hiện sau khi đã thấy một số lỗi của mô hình cũ trên hold-out. Các lượt sau và năm mô hình chốt nhãn không thấy dự đoán của SlaTriage, nhưng tiêu chí được viết trong cùng giai đoạn đó. Nên báo cáo kèm kết quả trên nhãn v1.
- 323/343 nhãn trùng với nhãn phổ biến nhất của detector tương ứng. Riêng họ C, tên detector quyết định hoàn toàn nhãn. Vì vậy cần so với luật đoán theo detector và xem F1 trên nhóm detector khó.
- Dữ liệu nhỏ và lệch. Họ A chỉ có 7 alert `keep` để train và 4 để chấm. Một file `0x663e…` chiếm 49/108 alert hold-out.
- 10 trong 15 alert `can_xem` được dùng nằm trong `spank_chain_payment.sol`. Nhiều bất đồng ở đây đến từ việc xét theo từng alert hay theo cả hàm.
- Không nên dùng bộ nhãn này để chấm chính các mô hình đã tham gia gán nhãn.

## 11. Tái lập và chỉnh sửa

```bash
git clone https://github.com/smartbugs/smartbugs-curated.git data/raw/smartbugs-curated
python scripts/multi_ai_review.py merge   # gộp lại phiếu đã lưu
python scripts/retrain.py build           # dựng lại data/retrain/
```

`lock.json` lưu mã băm của 343 nhãn. Nếu nhãn thay đổi, lệnh `build` dừng lại. Muốn sửa nhãn thì cần sửa có chủ đích trước khi chấm hold-out, chạy `build --relock`, ghi lại lý do trong tài liệu này, cập nhật mã khóa theo mục 12 của `docs/DATASET_RETRAIN.md` và train lại trong một thư mục kết quả mới.

| Vị trí | Nội dung |
|---|---|
| `../labels_v1.jsonl` | Nhãn gốc |
| `../v2_draft/` | Bản nháp, bốn lượt rà, kết quả đối chiếu công cụ, cảnh báo tìm thêm |
| `../v2_multi/` | Quy tắc, phiếu gốc của năm mô hình, bảng tổng hợp `review_multi.csv` |
| `../labels_v2.jsonl`, `criteria.md`, `lock.json` | Bộ nhãn đã chốt |
| `../../retrain/` | Dữ liệu đã xử lý, thống kê fold, kết quả đánh giá chéo của các mốc đối chứng, tập phụ SolidiFI và mẫu SFT cho hội đồng gốc |
