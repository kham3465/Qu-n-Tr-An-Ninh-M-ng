# Xử lý dataset để train lại hội đồng SlaTriage

Tài liệu này đi theo dữ liệu từ mã nguồn Solidity tới từng mẫu mà bộ train nhận được, và giải thích từng lớp chặn rò rỉ hold-out. Quá trình gán nhãn v2 được kể chi tiết ở `data/labels/v2/README.md`. Cách chạy train nằm ở `docs/RETRAIN_COUNCIL.md`.

> Nhãn v2 do nhiều mô hình AI gán theo tiêu chí viết sẵn và được nhóm chấp nhận nguyên bộ. Nhãn của tập phụ SolidiFI do luật sinh ra. Cả hai chưa được người kiểm tra từng alert.

## 1. Toàn cảnh

```
SmartBugs Curated (143 file)
  └─ Slither → 343 alert trên 112 file
       └─ nhãn v2 (labels_v2.jsonl, khóa bằng v2/lock.json)
            ├─ 43 unknown → unknown.jsonl (không train, không chấm)
            └─ 300 keep/drop → làm sạch, dựng ngữ cảnh → dataset.jsonl
                 ├─ train   192 alert / 77 file → 54 nhóm → 5 fold
                 └─ holdout 108 alert / 31 file (chỉ để chấm)

SolidiFI (200 file) → 6955 alert → lọc, gán lại nhãn, lấy mẫu → 78 alert (solidifi_v2.jsonl)

train 192 + SolidiFI 78 → mẫu SFT cho R, A, C, J, M → kiểm tra rò rỉ → bộ train
train 192               → 12 ví dụ few-shot cho F, FB
```

| File trong `data/retrain/` | Nội dung | Lệnh tạo |
|---|---|---|
| `dataset.jsonl` | 300 alert đã xử lý, có `split` và `fold` | `scripts/retrain.py build` |
| `meta.json` | Thống kê và mã băm nhãn | `scripts/retrain.py build` |
| `unknown.jsonl` | 43 alert `unknown` có ngữ cảnh | `scripts/retrain_council.py prepare` |
| `solidifi_v2.jsonl`, `solidifi_v2_stats.json` | 78 alert phụ và số liệu từng bước lọc | `prepare` |
| `overlap.json` | Danh sách code gần trùng giữa train, SolidiFI và hold-out | `prepare` |
| `curated_sources.json` | Danh sách 143 file, chỉ dùng để vẽ biểu đồ độ phủ | `prepare` |
| `sft/sft_{R,A,C,J,M}.jsonl`, `sft/summary.json` | Bản xem trước của mẫu train mặc định | `prepare` |

Các file trên đã nằm trong git nên máy Kaggle không cần `data/raw`. Khi train, chương trình tự sinh lại mẫu từ `dataset.jsonl` và `solidifi_v2.jsonl`. Thư mục `sft/` chỉ để đọc kiểm tra.

## 2. Nguồn và nhãn

Slither chạy trên 143 file SmartBugs Curated, 141 file chạy được. Chỉ giữ alert của các detector thuộc ba họ trong `configs/detectors_map.yaml`: R (reentrancy), A (kiểm soát truy cập), C (lời gọi cấp thấp không kiểm tra kết quả). Kết quả là 343 alert trên 112 file.

Nhãn v1 gán tự động theo khoảng cách dòng. Nhãn v2 được gán lại theo `data/labels/v2/criteria.md` qua bốn lượt rà nháp, ba AI rà độc lập và hai AI phân xử. 28 nhãn thay đổi. `keep` là vấn đề có thật, `drop` là báo nhầm hoặc ngoài phạm vi của họ.

43 alert `unknown` của v1 vẫn là `unknown` để v2 chấm đúng 300 alert cũ. 31 alert nằm ở phía train, 12 ở phía hold-out. Chúng không bao giờ vào dữ liệu train hay F1. Chỉ khi bật `--with-unknown`, chúng mới được đưa vào hội đồng cùng các alert khác trong file để giống lần chạy gốc.

## 3. Chia train và hold-out

Danh sách 34 file hold-out trong `data/labels/holdout_sources.json` được giữ nguyên từ v1 (chọn ngẫu nhiên 30% số file, seed 0). Đơn vị chia là file, nên mọi alert của một file nằm cùng một phía. 31 file hold-out và 77 file train có alert được chấm. 4 file còn lại chỉ có alert `unknown`.

Mỗi ô ghi `keep` / `drop`.

| Họ | Train | Hold-out |
|---|---|---|
| R | 21 / 76 | 9 / 53 |
| A | 7 / 37 | 4 / 19 |
| C | 47 / 4 | 21 / 2 |
| Tổng | 75 / 117 | 34 / 74 |

File danh sách bị thiếu, rỗng hoặc khác 34 file đã khóa đều làm chương trình dừng.

## 4. Làm sạch đầu vào

Mã ở `src/slatriage/retrain/context.py`. Mục tiêu là mô hình chỉ thấy nội dung alert và code, không thấy dấu hiệu tiết lộ đáp án.

| Dấu hiệu | Vì sao phải bỏ | Cách xử lý |
|---|---|---|
| `alert_id`, `source` | Chứa tên thư mục Curated, ví dụ `reentrancy_…` | Không đưa vào prompt. `alert_id` được thay bằng `a1`, `a2`… theo thứ tự trong file |
| Đường dẫn trong mô tả Slither | Cũng chứa tên thư mục và đường dẫn máy | `(…/x.sol#25-30)` thành `(#25-30)` |
| Chú thích trong code | Curated ghi `// <yes> <report> …` ngay tại chỗ lỗi | Xóa mọi chú thích `//` và `/* */`, giữ nguyên chuỗi ký tự và số dòng |
| Tên gợi đáp án | Ví dụ `Reentrancy_insecure` | Định danh chứa `reentran`, `vulnerab`, `insecure` đổi thành `Cxxxx` |
| Nhãn, phiếu bầu, lý do, bằng chứng | Là đáp án | Không trường nào trong số này được chép vào đầu vào |

Sau khi làm sạch, nếu mô tả hoặc code còn chứa `<report>`, `<yes>`, `@vulnerable`, `dataset/`, `Users/`, `.sol#`, `slatriage_slither` hay `alert_id` gốc thì chương trình dừng.

## 5. Dựng ngữ cảnh code

### 5.1 Đọc vị trí từ mô tả Slither

Tham chiếu dòng đầu tiên là phạm vi của alert, thường là cả hàm. Các tham chiếu sau dài dưới 4 dòng là dòng lệnh cụ thể và được đánh dấu `>`. Tham chiếu dài hơn và phần "can be used in cross function" là các hàm liên quan. Mô tả dài quá 1100 ký tự bị cắt ở cuối dòng gần nhất (11/300 alert).

### 5.2 Chọn dòng code

- **Họ R và A, file ngắn.** Nếu cả file sau khi trình bày không quá 3600 ký tự thì lấy cả file. 95/300 alert thuộc loại này (61 train, 34 hold-out).
- **Họ R và A, file dài.** Lấy hàm chứa alert trong khoảng 2/3 ngân sách. Hàm quá dài chỉ giữ phần đầu và vùng mở rộng dần quanh các dòng được đánh dấu. Với alert ở cấp hợp đồng, bắt đầu từ các hàm chứa những dòng đó. Tiếp theo thêm tối đa 10 khai báo biến trạng thái có liên quan, rồi các khối sau theo thứ tự ưu tiên cho tới khi hết chỗ:
  1. modifier của hàm;
  2. với `controlled-array-length`: mọi hàm thay đổi độ dài cùng mảng;
  3. với họ A hoặc hàm có modifier: tối đa 3 hàm gán biến quyền (owner, admin…), ưu tiên hàm không có kiểm tra;
  4. với hàm `internal`/`private`: tối đa 2 hàm gọi tới nó;
  5. các hàm được gọi bên trong;
  6. các hàm Slither liệt kê cho reentrancy liên hàm.
- **Họ C.** Chỉ cần chỗ gọi nên giới hạn khoảng 1400 ký tự và không thêm hàm liên quan.

Dòng trống bị bỏ, thụt lề chung được cắt, chỗ bị lược ghi `...`, mỗi dòng tối đa 240 ký tự. Độ dài trung vị của ngữ cảnh là khoảng 1980 ký tự với R, 1240 với A và 180 với C.

### 5.3 Trường trong `dataset.jsonl`

| Trường | Ý nghĩa | Mô hình thấy? |
|---|---|---|
| `family`, `detector`, `description`, `code` | Nội dung alert đã làm sạch | Có |
| `label` | Nhãn v2 | Chỉ là đáp án khi train |
| `alert_id`, `source`, `n` | Mã gốc, file, vị trí trong file nhãn | Không |
| `split`, `group`, `fold` | Tập, nhóm, fold | Không |
| `fingerprint`, `twin_in_train` | Dấu vân tay nội dung và cờ trùng | Không |
| `scope`, `impact`, `confidence`, `n_lines` | Đặc trưng cho mô hình đối chứng | Không |
| `points`, `full_file`, `label_v1`, `label_confidence` | Phục vụ kiểm tra và báo cáo | Không |

Ngoài bốn trường đầu, hội đồng còn thấy dòng đầu tiên của alert.

## 6. Nhóm và fold cho đánh giá chéo

`fingerprint` là mã băm của detector, thân hàm (bỏ khoảng trắng) và mô tả alert (bỏ số dòng). Các file train có chung một `fingerprint` hoặc trùng toàn bộ nội dung được gộp nhóm. 77 file thành 54 nhóm.

Năm fold được xếp tham lam: nhóm chiếm tỷ trọng lớn trong một cặp (họ, nhãn) được xếp trước, vào fold làm phân bố lệch ít nhất. Mỗi nhóm nằm trọn trong một fold.

| Fold | Nhóm | Alert | R | A | C |
|---|---|---|---|---|---|
| 0 | 12 | 39 | 3 / 18 | 1 / 6 | 9 / 2 |
| 1 | 12 | 42 | 10 / 11 | 1 / 11 | 9 / 0 |
| 2 | 11 | 38 | 2 / 17 | 2 / 7 | 9 / 1 |
| 3 | 8 | 36 | 2 / 16 | 2 / 6 | 10 / 0 |
| 4 | 11 | 37 | 4 / 14 | 1 / 7 | 10 / 1 |

Khi chấm fold `f`, adapter học trên bốn fold còn lại cộng toàn bộ tập phụ SolidiFI. Loss kiểm định trên fold `f` chỉ được ghi lại và không ảnh hưởng tới việc train. Hold-out không có fold.

Năm detector có cả hai nhãn trong train tạo thành nhóm khó `hard_detectors`: `reentrancy-eth`, `reentrancy-no-eth`, `reentrancy-benign`, `arbitrary-send-eth`, `controlled-array-length`. Danh sách này chỉ tính từ train.

## 7. Code gần trùng giữa train và hold-out

Chia theo file không loại được các hợp đồng sao chép lẫn nhau trong SmartBugs Curated. Có hai mức đo.

**Trùng hệt** (`twin_in_train`): cùng `fingerprint`. Có 8 alert hold-out (2 `keep`, 6 `drop`).

**Gần trùng** (`overlap.json`, `src/slatriage/retrain/overlap.py`): cùng detector và thân hàm giống nhau từ 0.9 trở lên. Code được tách thành token, bỏ từ khóa `public` và `payable`, rồi so bằng `difflib.SequenceMatcher`. Phép đo chỉ dùng code, không dùng nhãn. Ngưỡng 0.9 là ngưỡng đã dùng để lọc SolidiFI.

| | R | A | C | Tổng |
|---|---|---|---|---|
| Alert hold-out có bản gần trùng trong train | 5 / 1 | 0 / 8 | 6 / 0 | 11 / 9 |
| Hold-out còn lại | 4 / 52 | 4 / 11 | 15 / 2 | 23 / 65 |
| Alert train có bản gần trùng trong hold-out | 14 / 2 | 0 / 21 | 12 / 0 | 26 / 23 |
| Train còn lại nếu bỏ chúng | 7 / 74 | 7 / 16 | 35 / 4 | 49 / 94 |

20 alert hold-out này nằm trong 12 file và bao gồm cả 8 alert trùng hệt. 17 alert có thân hàm giống 100% theo token. 9 trong số đó lọt qua `fingerprint` vì mô tả khác nhau, chẳng hạn khác tên hợp đồng. Cả 20 đều cùng nhãn với bản bên train. Phần lớn đến từ các hợp đồng ví sao chép nhau (`Collect`, `Log.AddMessage`) và các hợp đồng gửi hàng loạt. 10 file hold-out giống một file train từ 0.9 trở lên trên toàn file.

Cách xử lý:

- **Mặc định** giữ nguyên cách chia đã chốt. Báo cáo hold-out có thêm cột `without_near_copies` là F1 trên 88 alert còn lại. `without_twins_in_train` vẫn có trong `report.json`.
- **`--drop-near-copies`** bỏ 49 alert train nói trên khỏi dữ liệu train, ví dụ few-shot và mô hình đối chứng. Hold-out vẫn đủ 108 alert. Cái giá là họ R chỉ còn 7 alert `keep` thật.

Nên báo cáo cả F1 chính lẫn `without_near_copies`. Nếu muốn dùng `--drop-near-copies` làm kết quả chính thì cần chọn trước khi xem điểm hold-out.

Giữa các fold của train cũng còn 42 alert có bản gần trùng ở fold khác (21 A `drop`, 16 C `keep`, 5 R `keep`), vì fold chỉ gộp theo trùng hệt. Điểm `cv` vì vậy có thể lạc quan hơn thực tế. Điều này không đưa hold-out vào train.

## 8. Tập phụ SolidiFI

### 8.1 Nguồn

SolidiFI chèn lặp lại vài chục mẫu hàm lỗi vào hợp đồng có sẵn. Bốn thư mục `Re-entrancy` (1981 alert), `tx.origin` (1979), `Unhandled-Exceptions` (1678) và `Unchecked-Send` (1317) cho 6955 alert trên 200 file. Nhãn cũ là `keep` khi alert rơi vào chỗ chèn và cùng họ với thư mục, nên cùng một đoạn code có thể mang hai nhãn.

### 8.2 Các bước lọc (`solidifi_aux.py`)

| Bước | Loại | Còn lại |
|---|---|---|
| Ban đầu | | 6955 |
| 1. Bỏ alert trên code của hợp đồng gốc | 204 | 6751 |
| 2. Bỏ mẫu không có luật | 339 | 6412 |
| 3. Bỏ bản gần trùng hàm hold-out | 1246 | 5166 |
| 4. Lấy mẫu có giới hạn | 5088 | 78 |

1. Hàm được chèn nhận ra qua hậu tố `_re_ent13`, `_txorigin5`, `_unchk2`, `_unchk_send7`, `_uncheck4`. Alert không có hậu tố nằm trên code gốc, nơi nhãn không đáng tin.
2. Cả 339 alert bị loại thuộc mẫu `bug` của `tx.origin`: hàm kiểm tra `tx.origin` rồi không làm gì.
3. Thân hàm được so với **mọi** hàm trong 34 file hold-out. Ba mẫu bị loại:

| Mẫu SolidiFI | Hàm hold-out | Độ giống | Số alert |
|---|---|---|---|
| `sendto` (`txorigin`) | `sendTo` trong `mycontract.sol` | 0.915 | 614 |
| `sendToWinner` (`unchk`) | `sendToWinner` trong `lotto.sol` | 1.0 | 354 |
| `withdrawLeftOver` (`unchk`) | `withdrawLeftOver` trong `lotto.sol` | 1.0 | 278 |

4. Với mỗi cặp (detector, mẫu hàm) xáo trộn bằng seed 0 và lấy tối đa 4 alert. Sau đó lấy luân phiên giữa các mẫu cho tới hạn mức của từng cặp (detector, nhãn).

### 8.3 Luật gán nhãn và hạn mức

| Detector | Nhãn | Luật | Ứng viên | Giữ |
|---|---|---|---|---|
| `reentrancy-eth` | keep | Có `.call`, thuộc nhóm `re_ent` và là một trong 5 mẫu đã biết | 389 | 20 |
| `reentrancy-unlimited-gas` | drop | Chỉ có `send`/`transfer`, không có `.call` | 954 | 16 |
| `arbitrary-send-eth` | keep | 7 mẫu cho bất kỳ ai lấy ETH hoặc chọn người nhận, kể cả khi chỉ chặn bằng `tx.origin` | 2283 | 16 |
| `arbitrary-send-eth` | drop | `buyTicket` trả thưởng theo luật chơi, `withdrawBal` gửi 0 wei | 251 | 8 |
| `tx-origin` | keep | `tx.origin` dùng để phân quyền | 690 | 8 |
| `unchecked-send` | keep | Giá trị trả về không được gán hay kiểm tra | 510 | 6 |
| `unchecked-lowlevel` | keep | Như trên | 89 | 4 |

78 mẫu thuộc 16 mẫu hàm và 61 file. 30 mẫu đổi nhãn so với nhãn cũ: 16 `reentrancy-unlimited-gas` từ `keep` sang `drop` và 14 `arbitrary-send-eth` từ `drop` sang `keep`. Họ C nhận ít mẫu vì đã lệch về `keep`. Mẫu được giữ giống hàm hold-out nhiều nhất là 0.787.

### 8.4 Trình bày

Ngữ cảnh chỉ gồm hàm được chèn và các khai báo biến cùng hậu tố trong 6 dòng phía trên. Hậu tố bị xóa, tên `bug` đổi thành `withdraw`, `unhandledsend` đổi thành `payout`. Tên hợp đồng gốc vẫn còn trong mô tả. Tập phụ không tham gia tính F1. `--solidifi none` tắt hẳn tập này.

## 9. Mẫu train cho từng adapter

### 9.1 Chuyên gia R, A, C

Mỗi alert thành một hội thoại ba lượt. Phần `system` và `user` giống hệt lúc suy luận của cấu hình D và E.

```
[system]
You are a specialist adjudicator for static-analysis alerts. Your family is C: ...
Family C: unchecked low-level calls (SWC-104): ...
Decide keep (true positive / real issue) or drop (false positive / out of scope noise).
Reply with ONLY one JSON object: ...

[user]
Adjudicate this Slither alert.
{"alert_id": "a1", "detector": "unchecked-lowlevel", "family": "C", "lines": [10], "description": "Caller.callAddress(address) (#10-13) ignores return value by a.call() (#12)"}
Source code (lines marked > are referenced by the alert):
 10: function callAddress(address a) {
>12:     a.call();
 13: }
Output JSON only.

[assistant]
{"alert_id": "a1", "decision": "keep", "line": 10, "reason": "Labeled keep for family C."}
```

`reason` là câu cố định. Lý do do AI viết khi gán nhãn không được dùng. Các trường `source`, `alert_id`, `split` nằm ngoài `messages` để kiểm tra rò rỉ và bộ train không đọc chúng.

| Adapter | Curated | SolidiFI | Tổng | Số mẫu | Trọng số keep / drop | Độ dài trung vị / tối đa (ký tự) |
|---|---|---|---|---|---|---|
| R | 21 / 76 | 20 / 16 | 41 / 92 | 133 | 1.30 / 0.87 | 3163 / 6021 |
| A | 7 / 37 | 24 / 8 | 31 / 45 | 76 | 1.11 / 0.92 | 2355 / 5171 |
| C | 47 / 4 | 10 / 0 | 57 / 4 | 61 | 0.85 / 3.19 | 1341 / 2600 |
| M | 75 / 117 | 54 / 24 | 129 / 141 | 270 | 1.02 / 0.98 | |

Dữ liệu không bị nhân bản hay cắt bớt để cân bằng. Thay vào đó loss của mỗi mẫu nhân với trọng số `(N / (2·n_lớp))^0.5`, chuẩn hóa để trung bình bằng 1. Loss chỉ tính trên phần `assistant` và token `keep`/`drop` nặng gấp 5. Thứ tự mẫu được xáo lại mỗi epoch.

M là hợp của R, A, C, mỗi mẫu giữ prompt của họ mình. `--mf-cap N` giới hạn số mẫu mỗi họ, giữ mẫu Curated trước.

### 9.2 Judge

Judge không đọc code. Nó nhận quyết định của chuyên gia cùng mã, detector, họ, số dòng của alert và phải trả về đúng các alert chuyên gia đã `keep`.

- **Quyết định giả lập.** Lấy nhãn thật rồi lật với xác suất 10%, cố định theo seed và mã alert. Thực tế 65/670 quyết định bị lật. Đích luôn bám theo quyết định giả lập, nên Judge học cách chép lại và không bịa thêm.
- **84 mẫu theo file.** Alert của mỗi file train được cắt thành từng cụm tối đa 6, bằng cỡ cụm lúc suy luận. 36 cụm chỉ có 1 alert và 25 cụm có 2.
- **120 mẫu ghép.** Mỗi mẫu lấy ngẫu nhiên 2–6 alert từ cả train lẫn SolidiFI. Một phần tư số mẫu bắt đầu đánh số từ `a7`, `a13`… để Judge quen với các cụm sau của file dài.
- Chuyên gia được xếp theo thứ tự R, A, C và có câu `reason` như lúc suy luận. 36/204 mẫu có đáp án rỗng.
- Mỗi mẫu lưu `alert_ids` và `sources` của mọi alert bên trong để kiểm tra rò rỉ.

### 9.3 Ví dụ few-shot cho F và FB

Mỗi họ lấy 4 ví dụ (2 `keep`, 2 `drop`) chỉ từ 192 alert train, xen kẽ hai nhãn. Ưu tiên ví dụ có ngữ cảnh không quá 900 ký tự và khác detector, khác file. Mô tả cắt ở 300 ký tự, code dài được thu gọn quanh dòng đánh dấu. Cùng bộ ví dụ được dùng cho mọi alert. Danh sách được ghi vào `pred_F.report.json`.

### 9.4 Chế độ `strict`

Phần Curated dùng nguyên prompt cũ: `alert_id` và `source` thật, mô tả tối đa 400 ký tự, snippet tối đa 500 ký tự. Phần SolidiFI lấy từ `data/sft/sft_solidifi_*.jsonl` với nhãn cũ, sau khi lọc:

- bỏ 1246 alert gần trùng hold-out;
- bỏ thêm 131 mẫu mà prompt còn nhắc tới một trong ba mẫu hàm bị loại, thường là hàm nằm cạnh trong snippet;
- trong mẫu Judge, gỡ 1246 alert đó khỏi cụm. 30 cụm rỗng bị bỏ.

| Adapter | SolidiFI gốc | SolidiFI sau lọc | Tổng (gồm Curated) |
|---|---|---|---|
| R | 1688 | 1510 | 1607 |
| A | 4336 | 3454 | 3498 |
| C | 931 | 614 | 665 |
| J | 1239 | 1209 | 1293 |

## 10. Các lớp chặn rò rỉ hold-out

| Lớp | Kiểm tra gì | Ở đâu |
|---|---|---|
| Khóa đầu vào | Mã băm của danh sách hold-out, nhãn, `dataset.jsonl`, `unknown.jsonl`, SolidiFI và `overlap.json` được ghi cứng trong code | `audit.SEAL`, `HOLDOUT_ID` |
| Cấu trúc dataset | Đủ và đúng 300 alert; mọi trường khớp `labels_v2`; mô tả phải sinh ra từ đúng alert đó; các dòng code phải khớp snippet gốc; một file hay một `fingerprint` chỉ ở một fold | `audit.check_dataset` |
| Tập phụ | Chỉ nhận mã và đường dẫn SolidiFI; loại mã và mẫu hàm bị cấm; so lại code với hold-out | `audit.check_aux` |
| Trước khi sinh mẫu | Dòng đưa vào phải y hệt dòng train đã kiểm tra; fold đang chấm bị loại | `CouncilRun._own`, `samples` |
| Trên từng mẫu | Mã, file và nhãn phải thuộc tập được phép và khớp nhau; prompt không chứa đường dẫn hay mã hold-out; prompt Judge phải khớp danh sách khai báo | `audit.Guard.check` |
| Theo nội dung | Khoảng 19600 đoạn 12 token chỉ có trong code hold-out. Mẫu chứa từ 4 đoạn trở lên bị chặn dù không mang mã nào | `Guard.learn_content` |
| SFT tự chọn | `--sft` chỉ nhận nguyên văn mẫu do chương trình sinh ra | `_verified` |
| Few-shot | Mỗi ví dụ phải dựng lại được từ một alert train | `check_bank` |
| Suy luận | Nhãn bị gỡ trước khi vào hội đồng | `blind`, `to_alert` |
| Adapter | Lưu mã băm dữ liệu, mã băm trọng số và danh sách file đã học. Trọng số bị tráo sẽ bị từ chối | `_check_adapter` |
| Checkpoint | Chỉ chạy tiếp khi dữ liệu và cấu hình trùng khớp. Trọng số sót lại không rõ nguồn bị xóa | `sft.py`, `_fit` |
| Kết quả | Câu trả lời lưu tạm và kết quả đã chấm gắn với đúng adapter. File dự đoán bị sửa sẽ bị từ chối | `verify_result` |
| Cấu hình | Cố định từ lần chạy đầu; sửa `config.json` sau khi đã chấm bị từ chối | `holdout/lock.json` |
| Script cũ | Bị chặn trên nhánh này | `legacy_gate.py` |

Lớp theo nội dung nhận ra toàn bộ 88 alert hold-out không có bản gần trùng. Những alert có bản gần trùng được xử lý ở mục 7.

### Kiểm thử

`tests/test_council_leakage.py` có 74 ca, chạy bằng `python -m pytest tests/test_council_leakage.py`. Các nhóm chính:

- Rà mọi mẫu của cả hai chế độ và ghi lại đúng những gì bộ train nhận trong `cv` và `train`.
- Lật toàn bộ nhãn hold-out và sửa code hold-out, rồi xác nhận mẫu train, ví dụ few-shot và mô hình đối chứng không đổi một ký tự.
- Lật nhãn lúc suy luận và xác nhận prompt gửi tới mô hình không đổi.
- Cố tình cài hold-out vào dataset, tập phụ, mẫu SFT, mẫu Judge, ví dụ few-shot, adapter, checkpoint và kết quả. Mọi cách cài đều phải bị chặn.
- Dựng lại `dataset.jsonl` từ mã nguồn gốc (chỉ chạy ở máy có `data/raw`).

Trước mỗi lần train, `check` tự chạy và ghi `leak_check.json`.

## 11. Giới hạn còn lại

- Test chứng minh đường ống không đưa hold-out vào train. Test không ngăn được việc một người chạy nhiều thư mục `--out` rồi chọn kết quả hold-out cao nhất. Hãy chọn cấu hình bằng `cv`.
- Tiêu chí v2 được viết sau khi đã thấy một số lỗi của mô hình cũ trên hold-out, và nay nằm trong prompt của chế độ `clean`. Nên báo cáo kèm cột `on_v1_labels`.
- Việc lọc SolidiFI và cờ `--drop-near-copies` có nhìn vào code hold-out, chỉ để loại bớt dữ liệu train.
- SmartBugs Curated là dữ liệu công khai nên mô hình nền có thể đã gặp trong quá trình tiền huấn luyện.
- Chế độ `strict` vẫn để lộ tên thư mục và ghi chú của Curated trong prompt.
- Hold-out nhỏ: 34 `keep`, riêng họ A có 4. Một file chiếm 49/108 alert.

## 12. Dựng lại dữ liệu

```bash
git clone https://github.com/smartbugs/smartbugs-curated.git data/raw/smartbugs-curated
git clone https://github.com/DependableSystemsLab/SolidiFI-benchmark.git data/raw/SolidiFI-benchmark
python scripts/prepare_solidifi.py          # tạo data/labels/labels_solidifi.jsonl
python scripts/retrain.py build
python scripts/retrain_council.py prepare
python scripts/retrain_council.py check --out runs/check
```

Nếu cố ý thay đổi dữ liệu, chạy `prepare --seal`, chép các mã băm mới vào `SEAL` trong `src/slatriage/retrain/audit.py`, chạy lại `prepare` và bộ test, rồi train trong thư mục `--out` mới.
