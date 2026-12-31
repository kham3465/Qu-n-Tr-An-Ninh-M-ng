# Bản nháp nhãn v2 cho SlaTriage

Bộ nhãn này do AI rà trên mã nguồn của 112 file `.sol` và **chưa được người xác nhận**.

## Cách rà

1. Lượt 1: AI đọc code và đề xuất nhãn. Ở lượt này AI đã biết một số lỗi của mô hình E trên hold-out.
2. Lượt 2: các phiên AI khác rà độc lập theo `criteria.md`, không xem nhãn cũ hay dự đoán của mô hình.
3. Lượt 3: các phiên AI mới, chia nhóm file khác đi và ẩn cả ghi chú của Curated lẫn tên thư mục.
4. Lượt 4: các phiên AI mới được yêu cầu tìm lập luận cho nhãn ngược lại trước khi quyết định.
5. Phân xử: hai phiên AI lần theo đường khai thác cụ thể cho các ca khó. Riêng [8] được chốt theo đa số ba lượt độc lập.

Cả bốn lượt trùng nhau ở 333/343 alert (Fleiss' kappa = 0.966). Mọi lượt dùng cùng một mô hình AI và cùng bộ tiêu chí, nên mức đồng thuận này chỉ đo tính nhất quán. Tiêu chí họ C coi mọi lời gọi cấp thấp không kiểm tra kết quả là keep.

## Lượt kiểm tra thứ 5

Sáu phiên AI xem lại 311 alert kèm nhãn đã chốt để tìm sai sót. 32 alert còn lại thuộc các file chỉ có cảnh báo họ C và được kiểm tra thủ công. Có 308/311 alert được xác nhận. Ba alert bị phản đối ([132], [133], [134] trong SpankChain) vẫn giữ drop vì không tìm được chuỗi gọi nào giúp rút nhiều ETH hơn số đã nạp. Do các phiên này thấy trước nhãn đã chốt, lượt này dễ bị neo theo kết quả cũ.

[137] (`consensusCloseChannel` trong SpankChain) giữ drop vì alert chỉ nêu `numChannels--`, dù sau khi đóng kênh vẫn gọi được `LCOpenTimeout`.

## Các ca đã phân xử

| Alert | File | 4 lượt | Chốt | Lý do |
|---|---|---|---|---|
| [0] | `arbitrary_location_write_sim` | keep / drop / drop / drop | **keep** | Alert bao cả hợp đồng; cùng mảng bonusCodes bị tràn độ dài ở dòng 28 nên ai cũng ghi đè được storage ở dòng 33. |
| [7] | `parity_wallet_bug_1.sol` | drop / drop / drop / keep | **drop** | m_pending bị xóa trước lời gọi; muốn gọi lại confirm phải là chủ ví và gom lại đủ m_required xác nhận. |
| [8] | `parity_wallet_bug_1.sol` | drop / keep / keep / keep | **keep** | initWallet (dòng 223) không kiểm tra quyền nên ai cũng chiếm được owner rồi gọi kill (dòng 229). |
| [12] | `parity_wallet_bug_2.sol` | drop / drop / drop / drop | **drop** | m_pending bị xóa trước lời gọi; muốn gọi lại confirm phải là chủ ví và gom lại đủ m_required xác nhận. |
| [90] | `0x627fa62ccbb1c1b04ffaecd72a` | keep / keep / drop / drop | **drop** | Chỉ owner gọi được WithdrawToHolder nên người nhận không gọi lại được. initTokenBank chỉ sửa biến owner bị che trong Token, còn onlyOwner dùng Ownable.owner. |
| [130] | `spank_chain_payment.sol` | drop / drop / keep / keep | **keep** | isOpen vẫn true trong lúc gọi token (dòng 803-813); có thể gọi consensusCloseChannel hoặc gọi lại chính hàm này để nhận tiền lần hai. |
| [132] | `spank_chain_payment.sol` | drop / drop / drop / keep | **drop** | Số dư chỉ được cộng sau khi nhận token; đóng kênh giữa chừng chỉ làm kẹt phần vừa nạp, không rút thêm được. |
| [133] | `spank_chain_payment.sol` | drop / drop / drop / keep | **drop** | Số dư chỉ được cộng sau khi nhận token; đóng kênh giữa chừng chỉ làm kẹt phần vừa nạp, không rút thêm được. |
| [134] | `spank_chain_payment.sol` | drop / drop / keep / drop | **drop** | initialDeposit còn 0 trong lúc gọi token nên LCOpenTimeout không hoàn tiền; sau đó không có đường rút thêm. |
| [135] | `spank_chain_payment.sol` | drop / drop / keep / keep | **keep** | Trong lúc gọi token ở dòng 449 có thể mở rồi đóng kênh để rút tiền; sau đó dòng 453-456 mở lại kênh với initialDeposit cũ và rút được lần nữa. |
| [190] | `0x627fa62ccbb1c1b04ffaecd72a` | keep / drop / drop / drop | **drop** | Chỉ owner gọi được WithdrawToHolder nên người nhận không gọi lại được. initTokenBank chỉ sửa biến owner bị che trong Token, còn onlyOwner dùng Ownable.owner. |

Với [135], ban đầu cả hai phiên phân xử chọn drop, sau đó cùng chuyển sang keep khi kiểm tra chuỗi gọi lồng `joinChannel`. Với [0], hai phiên ban đầu bất đồng; một phiên đổi sang keep sau khi được nhắc rằng alert bao cả hợp đồng.

## Kết quả

300 alert có nhãn: 109 keep, 191 drop. So với `labels_v1` có 28 thay đổi (15 keep → drop, 13 drop → keep). Hold-out: 34 keep, 74 drop.

## Tiêu chí tóm tắt

- **R:** keep khi lời gọi ngoài có đủ gas tới địa chỉ kẻ tấn công kiểm soát được, trạng thái quan trọng bị ghi sau lời gọi và không có khóa chặn.
- **A:** keep khi người ngoài rút được ETH, ghi đè được storage, tự hủy được hợp đồng hoặc quyền được kiểm tra bằng `tx.origin`.
- **C:** keep khi `call`, `callcode`, `delegatecall` hoặc `send` không được kiểm tra kết quả, theo README của SmartBugs Curated. `unchecked-transfer` và `controlled-delegatecall` là drop.

## Các file

- `labels_v2_draft.jsonl`: cùng định dạng với `labels_v1.jsonl`. 43 alert `unknown` vẫn là `unknown`; nhãn gợi ý nằm ở `label_proposed`.
- `review_v2_draft.csv`: đủ 343 alert. Điền `keep` hoặc `drop` vào cột `nhom_chot`.
- `criteria.md`: tiêu chí đầy đủ.

## Các alert cần xem trước

## [0] controlled-array-length — access_control/arbitrary_location_write_simple.sol

Nhãn gốc: **keep** → đề xuất: **keep** (4 lượt: keep / drop / drop / drop)

Lý do: Alert bao cả hợp đồng; cùng mảng bonusCodes bị tràn độ dài ở dòng 28 nên ai cũng ghi đè được storage ở dòng 33.

Lưu ý: Slither chỉ vào lệnh push; ba lượt rà độc lập chọn drop vì lý do này

> Wallet (#9-40) contract sets array length with a user-controlled value: - bonusCodes.push(c) (#22)

```solidity
16: }
18: function () public payable {
19: }
21: function PushBonusCode(uint c) public {
22: bonusCodes.push(c);
23: }
25: function PopBonusCode() public {
26: // <yes> <report> ACCESS_CONTROL
27: require(0 <= bonusCodes.length); // this condition is always true since array lengths are unsigned
28: bonusCodes.length--; // an underflow can be caused here
29: }
31: function UpdateBonusCodeAt(uint idx, uint c) public {
32: require(idx < bonusCodes.length);
33: bonusCodes[idx] = c; // write to any index less than bonusCodes.length
34: }
```

## [2] controlled-delegatecall — access_control/FibonacciBalance.sol

Nhãn gốc: **drop** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: Giá trị trả về của fibonacciLibrary.delegatecall(msg.data) đã được kiểm tra bằng require tại dòng 38.

Lưu ý: Lỗi delegatecall thật nhưng thuộc access control, ngoài định nghĩa họ C

> FibonacciBalance.fallback() (#36-39) uses delegatecall to a input-controlled function id - require(bool)(fibonacciLibrary.delegatecall(msg.data)) (#38)

```solidity
36: function() public {
37: // <yes> <report> ACCESS_CONTROL
38: require(fibonacciLibrary.delegatecall(msg.data));
39: }
40: }
```

## [3] controlled-delegatecall — access_control/FibonacciBalance.sol

Nhãn gốc: **drop** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: Giá trị trả về của fibonacciLibrary.delegatecall(fibSig, withdrawalCounter) đã được kiểm tra bằng require tại dòng 31.

Lưu ý: Lỗi delegatecall thật nhưng thuộc access control, ngoài định nghĩa họ C

> FibonacciBalance.withdraw() (#26-33) uses delegatecall to a input-controlled function id - require(bool)(fibonacciLibrary.delegatecall(fibSig,withdrawalCounter)) (#31)

```solidity
26: function withdraw() {
27: withdrawalCounter += 1;
28: // calculate the fibonacci number for the current withdrawal user
29: // this sets calculatedFibNumber
30: // <yes> <report> ACCESS_CONTROL
31: require(fibonacciLibrary.delegatecall(fibSig, withdrawalCounter));
32: msg.sender.transfer(calculatedFibNumber * 1 ether);
33: }
```

## [5] arbitrary-send-eth — access_control/mycontract.sol

Nhãn gốc: **keep** → đề xuất: **keep** (4 lượt: keep / keep / keep / keep)

Lý do: sendTo chỉ bảo vệ bằng tx.origin == owner tại dòng 20 nên kẻ tấn công vẫn chuyển ETH tới receiver tùy ý ở dòng 21.

Lưu ý: Nguyên nhân gốc là tx.origin, đã có alert riêng

> MyContract.sendTo(address,uint256) (#18-22) sends eth to arbitrary user Dangerous calls: - receiver.transfer(amount) (#21)

```solidity
18: function sendTo(address receiver, uint amount) public {
19: // <yes> <report> ACCESS_CONTROL
20: require(tx.origin == owner);
21: receiver.transfer(amount);
22: }
24: }
```

## [7] reentrancy-eth — access_control/parity_wallet_bug_1.sol

Nhãn gốc: **drop** → đề xuất: **drop** (4 lượt: drop / drop / drop / keep)

Lý do: m_pending bị xóa trước lời gọi; muốn gọi lại confirm phải là chủ ví và gom lại đủ m_required xác nhận.

> Reentrancy in WalletLibrary.confirm(bytes32) (#273-287): External calls: - ! m_txs[_h].to.call.value(m_txs[_h].value)(m_txs[_h].data) (#279) State variables written after the call(s): - delete m_txs[_h] (#284) WalletLibrary.m_txs (#399) can be used in cross function reentrancies: - WalletLibrary.clearPending() (#363-374) - WalletLibrary.confirm(bytes32) (#273-287) - WalletLibrary.execute(address,u

```solidity
273: function confirm(bytes32 _h) onlymanyowners(_h) returns (bool o_success) {
274: if (m_txs[_h].to != 0 || m_txs[_h].value != 0 || m_txs[_h].data.length != 0) {
275: address created;
276: if (m_txs[_h].to == 0) {
277: created = create(m_txs[_h].value, m_txs[_h].data);
278: } else {
279: if (!m_txs[_h].to.call.value(m_txs[_h].value)(m_txs[_h].data))
280: throw;
281: }
```

## [8] suicidal — access_control/parity_wallet_bug_1.sol

Nhãn gốc: **drop** → đề xuất: **keep** (4 lượt: drop / keep / keep / keep)

Lý do: initWallet (dòng 223) không kiểm tra quyền nên ai cũng chiếm được owner rồi gọi kill (dòng 229).

Lưu ý: Curated không đánh dấu kill ở bản này

> WalletLibrary.kill(address) (#229-231) allows anyone to destruct the contract

```solidity
229: function kill(address _to) onlymanyowners(sha3(msg.data)) external {
230: suicide(_to);
231: }
```

## [9] unchecked-lowlevel — access_control/parity_wallet_bug_1.sol

Nhãn gốc: **drop** → đề xuất: **keep** (4 lượt: keep / keep / keep / keep)

Lý do: Fallback của Wallet bỏ qua giá trị trả về của _walletLibrary.delegatecall(msg.data) tại dòng 437.

Lưu ý: Lỗi chính của dòng này là delegatecall không giới hạn

> Wallet.fallback() (#431-438) ignores return value by _walletLibrary.delegatecall(msg.data) (#437)

```solidity
431: function() payable {
432: // just being sent some cash?
433: if (msg.value > 0)
434: Deposit(msg.sender, msg.value);
435: else if (msg.data.length > 0)
436: // <yes> <report> ACCESS_CONTROL
437: _walletLibrary.delegatecall(msg.data); //it should have whitelisted specific methods that the user is allowed to call
438: }
440: // Gets an owner by 0-indexed position (using numOwners as the count)
```

## [12] reentrancy-eth — access_control/parity_wallet_bug_2.sol

Nhãn gốc: **drop** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: m_pending bị xóa trước lời gọi; muốn gọi lại confirm phải là chủ ví và gom lại đủ m_required xác nhận.

> Reentrancy in WalletLibrary.confirm(bytes32) (#279-293): External calls: - ! m_txs[_h].to.call.value(m_txs[_h].value)(m_txs[_h].data) (#285) State variables written after the call(s): - delete m_txs[_h] (#290) WalletLibrary.m_txs (#405) can be used in cross function reentrancies: - WalletLibrary.clearPending() (#369-380) - WalletLibrary.confirm(bytes32) (#279-293) - WalletLibrary.execute(address,u

```solidity
279: function confirm(bytes32 _h) onlymanyowners(_h) returns (bool o_success) {
280: if (m_txs[_h].to != 0 || m_txs[_h].value != 0 || m_txs[_h].data.length != 0) {
281: address created;
282: if (m_txs[_h].to == 0) {
283: created = create(m_txs[_h].value, m_txs[_h].data);
284: } else {
285: if (!m_txs[_h].to.call.value(m_txs[_h].value)(m_txs[_h].data))
286: throw;
287: }
```

## [16] arbitrary-send-eth — access_control/phishable.sol

Nhãn gốc: **keep** → đề xuất: **keep** (4 lượt: keep / keep / keep / keep)

Lý do: withdrawAll chỉ dựa vào tx.origin == owner tại dòng 20 nên kẻ tấn công chuyển toàn bộ số dư tới _recipient tùy ý ở dòng 21.

Lưu ý: Nguyên nhân gốc là tx.origin, đã có alert riêng

> Phishable.withdrawAll(address) (#18-22) sends eth to arbitrary user Dangerous calls: - _recipient.transfer(this.balance) (#21)

```solidity
18: function withdrawAll(address _recipient) public {
19: // <yes> <report> ACCESS_CONTROL
20: require(tx.origin == owner);
21: _recipient.transfer(this.balance);
22: }
23: }
```

## [18] controlled-delegatecall — access_control/proxy.sol

Nhãn gốc: **drop** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: Giá trị trả về của callee.delegatecall(_data) đã được kiểm tra bằng require tại dòng 19.

Lưu ý: Lỗi delegatecall thật nhưng thuộc access control, ngoài định nghĩa họ C

> Proxy.forward(address,bytes) (#17-20) uses delegatecall to a input-controlled function id - require(bool)(callee.delegatecall(_data)) (#19)

```solidity
17: function forward(address callee, bytes _data) public {
18: // <yes> <report> ACCESS_CONTROL
19: require(callee.delegatecall(_data)); //Use delegatecall with caution and make sure to never call into untrusted contracts
20: }
22: }
```

## [19] controlled-array-length — access_control/rubixi.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: Dòng 61 chỉ participants.push(...) khi thêm người chơi, đây là tăng mảng thông thường.

> Rubixi (#10-162) contract sets array length with a user-controlled value: - participants.push(Participant(msg.sender,(msg.value * pyramidMultiplier) / 100)) (#61)

```solidity
55: addPayout(_fee);
56: }
58: //Function called for valid tx to the contract
59: function addPayout(uint _fee) private {
60: //Adds new address to participant array
61: participants.push(Participant(msg.sender, (msg.value * pyramidMultiplier) / 100));
63: //These statements ensure a quicker payout system to later pyramid entrants, so the pyramid has a longer lifespan
64: if (participants.length == 10) pyramidMultiplier = 200;
65: else if (participants.length == 25) pyramidMultiplier = 150;
```

## [20] unchecked-send — access_control/rubixi.sol

Nhãn gốc: **drop** → đề xuất: **keep** (4 lượt: keep / keep / keep / keep)

Lý do: collectAllFees bỏ qua giá trị trả về của creator.send(collectedFees) tại dòng 85.

> Rubixi.collectAllFees() (#82-87) ignores return value by creator.send(collectedFees) (#85)

```solidity
82: function collectAllFees() onlyowner {
83: if (collectedFees == 0) throw;
85: creator.send(collectedFees);
86: collectedFees = 0;
87: }
```

## [21] unchecked-send — access_control/rubixi.sol

Nhãn gốc: **drop** → đề xuất: **keep** (4 lượt: keep / keep / keep / keep)

Lý do: collectPercentOfFees bỏ qua giá trị trả về của creator.send(feesToCollect) tại dòng 103.

> Rubixi.collectPercentOfFees(uint256) (#99-105) ignores return value by creator.send(feesToCollect) (#103)

```solidity
99: function collectPercentOfFees(uint _pcent) onlyowner {
100: if (collectedFees == 0 || _pcent > 100) throw;
102: uint feesToCollect = collectedFees / 100 * _pcent;
103: creator.send(feesToCollect);
104: collectedFees -= feesToCollect;
105: }
```

## [22] unchecked-send — access_control/rubixi.sol

Nhãn gốc: **drop** → đề xuất: **keep** (4 lượt: keep / keep / keep / keep)

Lý do: collectFeesInEther bỏ qua giá trị trả về của creator.send(_amt) tại dòng 95.

> Rubixi.collectFeesInEther(uint256) (#89-97) ignores return value by creator.send(_amt) (#95)

```solidity
89: function collectFeesInEther(uint _amt) onlyowner {
90: _amt *= 1 ether;
91: if (_amt > collectedFees) collectAllFees();
93: if (collectedFees == 0) throw;
95: creator.send(_amt);
96: collectedFees -= _amt;
97: }
```

## [23] unchecked-send — access_control/rubixi.sol

Nhãn gốc: **drop** → đề xuất: **keep** (4 lượt: keep / keep / keep / keep)

Lý do: addPayout bỏ qua giá trị trả về của participants[payoutOrder].etherAddress.send(payoutToSend) tại dòng 74.

> Rubixi.addPayout(uint256) (#59-79) ignores return value by participants[payoutOrder].etherAddress.send(payoutToSend) (#74)

```solidity
59: function addPayout(uint _fee) private {
60: //Adds new address to participant array
61: participants.push(Participant(msg.sender, (msg.value * pyramidMultiplier) / 100));
63: //These statements ensure a quicker payout system to later pyramid entrants, so the pyramid has a longer lifespan
64: if (participants.length == 10) pyramidMultiplier = 200;
65: else if (participants.length == 25) pyramidMultiplier = 150;
67: // collect fees and update contract balance
68: balance += (msg.value * (100 - _fee)) / 100;
69: collectedFees += (msg.value * _fee) / 100;
71: //Pays earlier participiants if balance sufficient
72: while (balance > participants[payoutOrder].payout) {
73: uint payoutToSend = participants[payoutOrder].payout;
74: participants[payoutOrder].etherAddress.send(payoutToSend);
76: balance -= participants[payoutOrder].payout;
77: payoutOrder += 1;
```

## [39] reentrancy-unlimited-gas — bad_randomness/etheraffle.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: endRaffle hoàn vé bằng contestants[i].addr.transfer tại dòng 150, chỉ 2300 gas.

> Reentrancy in Ethraffle_v4b.endRaffle() (#143-161): External calls: - contestants[i].addr.transfer(pricePerTicket) (#150) State variables written after the call(s): - blockNumber = block.number (#158) - gaps.length = 0 (#159) - nextTicket = 0 (#156) - raffleId ++ (#155) Event emitted after the call(s): - RaffleResult(raffleId,totalTickets,address(0),address(0),address(0),0,0) (#154) - TicketRefund

```solidity
143: function endRaffle() public {
144: if (msg.sender == feeAddress) {
145: paused = true;
147: for (uint i = 0; i < totalTickets; i++) {
148: if (raffleId == contestants[i].raffleId) {
149: TicketRefund(raffleId, contestants[i].addr, i);
150: contestants[i].addr.transfer(pricePerTicket);
151: }
152: }
```

## [46] unchecked-send — bad_randomness/lucky_doubler.sol

Nhãn gốc: **drop** → đề xuất: **keep** (4 lượt: keep / keep / keep / keep)

Lý do: init bỏ qua giá trị trả về của msg.sender.send(msg.value) tại dòng 60.

> LuckyDoubler.init() (#57-65) ignores return value by msg.sender.send(msg.value) (#60)

```solidity
57: function init() private{
59: if (msg.value < 1 ether) {
60: msg.sender.send(msg.value);
61: return;
62: }
```

## [48] reentrancy-unlimited-gas — bad_randomness/lucky_doubler.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: Các lời gọi ngoài trong join đều dùng .send tại dòng 74 và 102, chỉ 2300 gas.

> Reentrancy in LuckyDoubler.join() (#67-122): External calls: - msg.sender.send(msg.value - 1000000000000000000) (#74) - theEntry.entryAddress.send(payout) (#102) State variables written after the call(s): - balance -= payout (#106) - theEntry.paid = true (#103) - unpaidEntries[index] = unpaidEntries[unpaidEntries.length - 1] (#109) - unpaidEntries.length -- (#111) - users[theEntry.entryAddress].pa

```solidity
67: function join() private {
69: //Limit deposits to 1ETH
70: uint dValue = 1 ether;
72: if (msg.value > 1 ether) {
74: msg.sender.send(msg.value - 1 ether);
75: dValue = 1 ether;
76: }
```

## [49] reentrancy-unlimited-gas — bad_randomness/lucky_doubler.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: Hoàn phần dư trong join dùng msg.sender.send tại dòng 74, chỉ 2300 gas.

> Reentrancy in LuckyDoubler.join() (#67-122): External calls: - msg.sender.send(msg.value - 1000000000000000000) (#74) State variables written after the call(s): - balance += (dValue * (100 - fee)) / 100 (#92) - entries.push(Entry(msg.sender,dValue,(dValue * (multiplier) / 100),false)) (#87) - unpaidEntries.push(entries.length - 1) (#89) - users[msg.sender].id = msg.sender (#81) - users[msg.sender]

```solidity
67: function join() private {
69: //Limit deposits to 1ETH
70: uint dValue = 1 ether;
72: if (msg.value > 1 ether) {
74: msg.sender.send(msg.value - 1 ether);
75: dValue = 1 ether;
76: }
```

## [57] reentrancy-unlimited-gas — denial_of_service/auction.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: bid hoàn tiền người dẫn đầu bằng currentFrontrunner.send tại dòng 23, chỉ 2300 gas.

> Reentrancy in DosAuction.bid() (#15-28): External calls: - require(bool)(currentFrontrunner.send(currentBid)) (#23) State variables written after the call(s): - currentBid = msg.value (#27) - currentFrontrunner = msg.sender (#26)

```solidity
15: function bid() payable {
16: require(msg.value > currentBid);
18: //If the refund fails, the entire transaction reverts.
19: //Therefore a frontrunner who always fails will win
20: if (currentFrontrunner != 0) {
21: //E.g. if recipients fallback function is just revert()
22: // <yes> <report> DENIAL_OF_SERVICE
23: require(currentFrontrunner.send(currentBid));
24: }
26: currentFrontrunner = msg.sender;
```

## [58] controlled-array-length — denial_of_service/dos_address.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: Dòng 24 chỉ creditorAddresses.push(msg.sender) trong vòng lặp, đây là tăng mảng thông thường.

> DosGas (#9-36) contract sets array length with a user-controlled value: - creditorAddresses.push(msg.sender) (#24)

```solidity
18: win = true;
19: }
20: }
22: function addCreditors() public returns (bool) {
23: for(uint i=0;i<350;i++) {
24: creditorAddresses.push(msg.sender);
25: }
26: return true;
27: }
```

## [72] reentrancy-unlimited-gas — front_running/eth_tx_order_dependence_minimal.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: setReward hoàn thưởng cũ bằng owner.transfer(reward) tại dòng 23, chỉ 2300 gas.

> Reentrancy in EthTxOrderDependenceMinimal.setReward() (#18-25): External calls: - owner.transfer(reward) (#23) State variables written after the call(s): - reward = msg.value (#24)

```solidity
18: function setReward() public payable {
19: require (!claimed);
21: require(msg.sender == owner);
22: // <yes> <report> FRONT_RUNNING
23: owner.transfer(reward);
24: reward = msg.value;
25: }
```

## [74] arbitrary-send-eth — front_running/FindThisHash.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: Dòng 18 chuyển 1000 ether cho msg.sender khi giải đúng hash, đây là trả thưởng theo luật chơi.

> FindThisHash.solve(string) (#14-19) sends eth to arbitrary user Dangerous calls: - msg.sender.transfer(1000000000000000000000) (#18)

```solidity
14: function solve(string solution) public {
15: // If you can find the pre image of the hash, receive 1000 ether
16: // <yes> <report> FRONT_RUNNING
17: require(hash == sha3(solution));
18: msg.sender.transfer(1000 ether);
19: }
20: }
```

## [77] controlled-array-length — other/crypto_roulette.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: Dòng 43 chỉ gamesPlayed.push(game), đây là tăng mảng thông thường.

> CryptoRoulette (#14-61) contract sets array length with a user-controlled value: - gamesPlayed.push(game) (#43)

```solidity
37: function play(uint256 number) payable public {
38: require(msg.value >= betPrice && number <= 10);
39: // <yes> <report> OTHER - uninitialized storage
40: Game game; //Uninitialized storage pointer
41: game.player = msg.sender;
42: game.number = number;
43: gamesPlayed.push(game);
45: if (number == secretNumber) {
46: // win!
47: msg.sender.transfer(this.balance);
```

## [78] reentrancy-unlimited-gas — other/crypto_roulette.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: play trả thưởng bằng msg.sender.transfer(this.balance) tại dòng 47, chỉ 2300 gas.

> Reentrancy in CryptoRoulette.play(uint256) (#37-52): External calls: - msg.sender.transfer(this.balance) (#47) State variables written after the call(s): - lastPlayed = now (#51) - shuffle() (#50) - secretNumber = uint8(sha3()(now,block.blockhash(block.number - 1))) % 20 + 1 (#34)

```solidity
37: function play(uint256 number) payable public {
38: require(msg.value >= betPrice && number <= 10);
39: // <yes> <report> OTHER - uninitialized storage
40: Game game; //Uninitialized storage pointer
41: game.player = msg.sender;
42: game.number = number;
43: gamesPlayed.push(game);
45: if (number == secretNumber) {
46: // win!
47: msg.sender.transfer(this.balance);
48: }
50: shuffle();
```

## [90] reentrancy-eth — reentrancy/0x627fa62ccbb1c1b04ffaecd72a53e37fc0e17839.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: keep / keep / drop / drop)

Lý do: Chỉ owner gọi được WithdrawToHolder nên người nhận không gọi lại được. initTokenBank chỉ sửa biến owner bị che trong Token, còn onlyOwner dùng Ownable.owner.

Lưu ý: Curated đánh dấu đây là reentrancy

> Reentrancy in TokenBank.WithdrawToHolder(address,uint256) (#86-99): External calls: - _addr.call.value(_wei)() (#94) State variables written after the call(s): - Holders[_addr] -= _wei (#96) TokenBank.Holders (#50) can be used in cross function reentrancies: - TokenBank.Deposit() (#66-73) - TokenBank.Holders (#50) - TokenBank.WitdrawTokenToHolder(address,address,uint256) (#75-84) - TokenBank.Withd

```solidity
86: function WithdrawToHolder(address _addr, uint _wei)
87: public
88: onlyOwner
89: payable
90: {
91: if(Holders[_addr]>0)
92: {
93: // <yes> <report> REENTRANCY
94: if(_addr.call.value(_wei)())
95: {
96: Holders[_addr]-=_wei;
97: }
```

## [91] unchecked-lowlevel — reentrancy/0x627fa62ccbb1c1b04ffaecd72a53e37fc0e17839.sol

Nhãn gốc: **drop** → đề xuất: **keep** (4 lượt: keep / keep / keep / keep)

Lý do: WithdrawToken bỏ qua giá trị trả về của token.call(...) ở dòng 43.

> Token.WithdrawToken(address,uint256,address) (#39-44) ignores return value by token.call(bytes4(sha3()(transfer(address,uint256))),to,amount) (#43)

```solidity
39: function WithdrawToken(address token, uint256 amount,address to)
40: public
41: onlyOwner
42: {
43: token.call(bytes4(sha3("transfer(address,uint256)")),to,amount);
44: }
45: }
```

## [130] reentrancy-eth — reentrancy/spank_chain_payment.sol

Nhãn gốc: **drop** → đề xuất: **keep** (4 lượt: drop / drop / keep / keep)

Lý do: isOpen vẫn true trong lúc gọi token (dòng 803-813); có thể gọi consensusCloseChannel hoặc gọi lại chính hàm này để nhận tiền lần hai.

Lưu ý: Cần kẻ tấn công kiểm soát cả hai bên của kênh

> Reentrancy in LedgerChannel.byzantineCloseChannel(bytes32) (#756-817): External calls: - require(bool,string)(channel.token.transfer(channel.partyAddresses[0],tokenbalanceA),byzantineCloseChannel: token transfer failure) (#803-806) - require(bool,string)(channel.token.transfer(channel.partyAddresses[1],tokenbalanceI),byzantineCloseChannel: token transfer failure) (#807-810) External calls sending 

```solidity
756: function byzantineCloseChannel(bytes32 _lcID) public {
757: Channel storage channel = Channels[_lcID];
759: // check settlement flag
760: require(channel.isOpen, "Channel is not open");
761: require(channel.isUpdateLCSettling == true);
762: require(channel.numOpenVC == 0);
763: require(channel.updateLCtimeout < now, "LC timeout over.");
765: // if off chain state update didnt reblance deposits, just return to deposit owner
766: uint256 totalEthDeposit = channel.initialDeposit[0] + channel.ethBalances[2] + channel.ethBalances[3];
767: uint256 totalTokenDeposit = channel.initialDeposit[1] + channel.erc20Balances[2] + channel.erc20Balances[3];
769: uint256 possibleTotalEthBeforeDeposit = channel.ethBalances[0] + channel.ethBalances[1];
770: uint256 possibleTotalTokenBeforeDeposit = channel.erc20Balances[0] + channel.erc20Balances[1];
772: if(possibleTotalEthBeforeDeposit < totalEthDeposit) {
773: channel.ethBalances[0]+=channel.ethBalances[2];
774: channel.ethBalances[1]+=channel.ethBalances[3];
775: } else {
776: require(possibleTotalEthBeforeDeposit == totalEthDeposit);
777: }
779: if(possibleTotalTokenBeforeDeposit < totalTokenDeposit) {
780: channel.erc20Balances[0]+=channel.erc20Balances[2];
781: channel.erc20Balances[1]+=channel.erc20Balances[3];
782: } else {
783: require(possibleTotalTokenBeforeDeposit == totalTokenDeposit);
784: }
786: // reentrancy
787: uint256 ethbalanceA = channel.ethBalances[0];
788: uint256 ethbalanceI = channel.ethBalances[1];
789: uint256 tokenbalanceA = channel.erc20Balances[0];
790: uint256 tokenbalanceI = channel.erc20Balances[1];
792: channel.ethBalances[0] = 0;
793: channel.ethBalances[1] = 0;
794: channel.erc20Balances[0] = 0;
795: channel.erc20Balances[1] = 0;
797: if(ethbalanceA != 0 || ethbalanceI != 0) {
798: channel.partyAddresses[0].transfer(ethbalanceA);
799: channel.partyAddresses[1].transfer(ethbalanceI);
800: }
802: if(tokenbalanceA != 0 || tokenbalanceI != 0) {
803: require(
804: channel.token.transfer(channel.partyAddresses[0], tokenbalanceA),
805: "byzantineCloseChannel: token transfer failure"
806: );
```

## [132] reentrancy-no-eth — reentrancy/spank_chain_payment.sol

Nhãn gốc: **drop** → đề xuất: **drop** (4 lượt: drop / drop / drop / keep)

Lý do: Số dư chỉ được cộng sau khi nhận token; đóng kênh giữa chừng chỉ làm kẹt phần vừa nạp, không rút thêm được.

Lưu ý: Lượt kiểm tra 5 đề xuất keep nhưng không chỉ ra được cách rút thêm tiền

> Reentrancy in LedgerChannel.deposit(bytes32,address,uint256,bool) (#465-492): External calls: - require(bool,string)(Channels[_lcID].token.transferFrom(msg.sender,this,_balance),deposit: token transfer failure) (#473) - require(bool,string)(Channels[_lcID].token.transferFrom(msg.sender,this,_balance),deposit: token transfer failure) (#483) State variables written after the call(s): - Channels[_lcI

```solidity
465: function deposit(bytes32 _lcID, address recipient, uint256 _balance, bool isToken) public payable {
466: require(Channels[_lcID].isOpen == true, "Tried adding funds to a closed channel");
467: require(recipient == Channels[_lcID].partyAddresses[0] || recipient == Channels[_lcID].partyAddresses[1]);
469: //if(Channels[_lcID].token)
471: if (Channels[_lcID].partyAddresses[0] == recipient) {
472: if(isToken) {
473: require(Channels[_lcID].token.transferFrom(msg.sender, this, _balance),"deposit: token transfer failure");
474: Channels[_lcID].erc20Balances[2] += _balance;
475: } else {
476: require(msg.value == _balance, "state balance does not match sent value");
```

## [133] reentrancy-no-eth — reentrancy/spank_chain_payment.sol

Nhãn gốc: **drop** → đề xuất: **drop** (4 lượt: drop / drop / drop / keep)

Lý do: Số dư chỉ được cộng sau khi nhận token; đóng kênh giữa chừng chỉ làm kẹt phần vừa nạp, không rút thêm được.

Lưu ý: Lượt kiểm tra 5 đề xuất keep nhưng không chỉ ra được cách rút thêm tiền

> Reentrancy in LedgerChannel.deposit(bytes32,address,uint256,bool) (#465-492): External calls: - require(bool,string)(Channels[_lcID].token.transferFrom(msg.sender,this,_balance),deposit: token transfer failure) (#473) State variables written after the call(s): - Channels[_lcID].erc20Balances[2] += _balance (#474) LedgerChannel.Channels (#378) can be used in cross function reentrancies: - LedgerCha

```solidity
465: function deposit(bytes32 _lcID, address recipient, uint256 _balance, bool isToken) public payable {
466: require(Channels[_lcID].isOpen == true, "Tried adding funds to a closed channel");
467: require(recipient == Channels[_lcID].partyAddresses[0] || recipient == Channels[_lcID].partyAddresses[1]);
469: //if(Channels[_lcID].token)
471: if (Channels[_lcID].partyAddresses[0] == recipient) {
472: if(isToken) {
473: require(Channels[_lcID].token.transferFrom(msg.sender, this, _balance),"deposit: token transfer failure");
474: Channels[_lcID].erc20Balances[2] += _balance;
475: } else {
476: require(msg.value == _balance, "state balance does not match sent value");
```

## [134] reentrancy-no-eth — reentrancy/spank_chain_payment.sol

Nhãn gốc: **drop** → đề xuất: **drop** (4 lượt: drop / drop / keep / drop)

Lý do: initialDeposit còn 0 trong lúc gọi token nên LCOpenTimeout không hoàn tiền; sau đó không có đường rút thêm.

Lưu ý: Lượt kiểm tra 5 đề xuất keep; kênh bị ghi dở nhưng số ETH rút ra không vượt số đã nạp

> Reentrancy in LedgerChannel.createChannel(bytes32,address,uint256,address,uint256[2]) (#380-418): External calls: - require(bool,string)(Channels[_lcID].token.transferFrom(msg.sender,this,_balances[1]),CreateChannel: token transfer failure) (#406) State variables written after the call(s): - Channels[_lcID].erc20Balances[0] = _balances[1] (#407) LedgerChannel.Channels (#378) can be used in cross f

```solidity
380: function createChannel(
381: bytes32 _lcID,
382: address _partyI,
383: uint256 _confirmTime,
384: address _token,
385: uint256[2] _balances // [eth, token]
386: )
387: public
388: payable
389: {
390: require(Channels[_lcID].partyAddresses[0] == address(0), "Channel has already been created.");
391: require(_partyI != 0x0, "No partyI address provided to LC creation");
392: require(_balances[0] >= 0 && _balances[1] >= 0, "Balances cannot be negative");
393: // Set initial ledger channel state
394: // Alice must execute this and we assume the initial state
395: // to be signed from this requirement
396: // Alternative is to check a sig as in joinChannel
397: Channels[_lcID].partyAddresses[0] = msg.sender;
398: Channels[_lcID].partyAddresses[1] = _partyI;
400: if(_balances[0] != 0) {
401: require(msg.value == _balances[0], "Eth balance does not match sent value");
402: Channels[_lcID].ethBalances[0] = msg.value;
403: }
404: if(_balances[1] != 0) {
405: Channels[_lcID].token = HumanStandardToken(_token);
406: require(Channels[_lcID].token.transferFrom(msg.sender, this, _balances[1]),"CreateChannel: token transfer failure");
407: Channels[_lcID].erc20Balances[0] = _balances[1];
408: }
```

## [135] reentrancy-no-eth — reentrancy/spank_chain_payment.sol

Nhãn gốc: **drop** → đề xuất: **keep** (4 lượt: drop / drop / keep / keep)

Lý do: Trong lúc gọi token ở dòng 449 có thể mở rồi đóng kênh để rút tiền; sau đó dòng 453-456 mở lại kênh với initialDeposit cũ và rút được lần nữa.

Lưu ý: Cần kẻ tấn công kiểm soát cả hai bên của kênh

> Reentrancy in LedgerChannel.joinChannel(bytes32,uint256[2]) (#439-460): External calls: - require(bool,string)(Channels[_lcID].token.transferFrom(msg.sender,this,_balances[1]),joinChannel: token transfer failure) (#449) State variables written after the call(s): - Channels[_lcID].erc20Balances[1] = _balances[1] (#450) LedgerChannel.Channels (#378) can be used in cross function reentrancies: - Ledg

```solidity
439: function joinChannel(bytes32 _lcID, uint256[2] _balances) public payable {
440: // require the channel is not open yet
441: require(Channels[_lcID].isOpen == false);
442: require(msg.sender == Channels[_lcID].partyAddresses[1]);
444: if(_balances[0] != 0) {
445: require(msg.value == _balances[0], "state balance does not match sent value");
446: Channels[_lcID].ethBalances[1] = msg.value;
447: }
448: if(_balances[1] != 0) {
449: require(Channels[_lcID].token.transferFrom(msg.sender, this, _balances[1]),"joinChannel: token transfer failure");
450: Channels[_lcID].erc20Balances[1] = _balances[1];
451: }
```

## [147] reentrancy-unlimited-gas — reentrancy/spank_chain_payment.sol

Nhãn gốc: **unknown** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: LCOpenTimeout gửi ETH bằng partyAddresses[0].transfer ở dòng 426, không đủ gas để tái nhập.

Lưu ý: Cùng hàm với lỗi SpankChain nhưng alert chỉ nêu transfer 2300 gas

> Reentrancy in LedgerChannel.LCOpenTimeout(bytes32) (#420-437): External calls: - Channels[_lcID].partyAddresses[0].transfer(Channels[_lcID].ethBalances[0]) (#426) State variables written after the call(s): - delete Channels[_lcID] (#436) Event emitted after the call(s): - DidLCClose(_lcID,0,Channels[_lcID].ethBalances[0],Channels[_lcID].erc20Balances[0],0,0) (#433)

```solidity
420: function LCOpenTimeout(bytes32 _lcID) public {
421: require(msg.sender == Channels[_lcID].partyAddresses[0] && Channels[_lcID].isOpen == false);
422: require(now > Channels[_lcID].LCopenTimeout);
424: if(Channels[_lcID].initialDeposit[0] != 0) {
425: // <yes> <report> REENTRANCY
426: Channels[_lcID].partyAddresses[0].transfer(Channels[_lcID].ethBalances[0]);
427: }
428: if(Channels[_lcID].initialDeposit[1] != 0) {
429: // <yes> <report> REENTRANCY
```

## [148] arbitrary-send-eth — time_manipulation/ether_lotto.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: play chuyển FEE_AMOUNT bằng bank.transfer ở dòng 49 tới bank do chủ hợp đồng đặt, không phải gửi tùy ý.

> EtherLotto.play() (#33-57) sends eth to arbitrary user Dangerous calls: - bank.transfer(FEE_AMOUNT) (#49)

```solidity
33: function play() payable {
35: // Participants must spend some fixed ether before playing lottery.
36: assert(msg.value == TICKET_AMOUNT);
38: // Increase pot for each participant.
39: pot += msg.value;
41: // Compute some *almost random* value for selecting winner from current transaction.
42: // <yes> <report> TIME_MANIPULATION
43: var random = uint(sha3(block.timestamp)) % 2;
45: // Distribution: 50% of participants will be winners.
46: if (random == 0) {
48: // Send fee to bank account.
49: bank.transfer(FEE_AMOUNT);
51: // Send jackpot to winner.
52: msg.sender.transfer(pot - FEE_AMOUNT);
```

## [149] reentrancy-unlimited-gas — time_manipulation/ether_lotto.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: play dùng bank.transfer và msg.sender.transfer ở dòng 49-52, chỉ 2300 gas nên pot=0 ở dòng 55 không bị tái nhập.

> Reentrancy in EtherLotto.play() (#33-57): External calls: - bank.transfer(FEE_AMOUNT) (#49) - msg.sender.transfer(pot - FEE_AMOUNT) (#52) State variables written after the call(s): - pot = 0 (#55)

```solidity
33: function play() payable {
35: // Participants must spend some fixed ether before playing lottery.
36: assert(msg.value == TICKET_AMOUNT);
38: // Increase pot for each participant.
39: pot += msg.value;
41: // Compute some *almost random* value for selecting winner from current transaction.
42: // <yes> <report> TIME_MANIPULATION
43: var random = uint(sha3(block.timestamp)) % 2;
45: // Distribution: 50% of participants will be winners.
46: if (random == 0) {
48: // Send fee to bank account.
49: bank.transfer(FEE_AMOUNT);
51: // Send jackpot to winner.
52: msg.sender.transfer(pot - FEE_AMOUNT);
```

## [150] arbitrary-send-eth — time_manipulation/governmental_survey.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: resetInvestment gửi owner.send ở dòng 35 tới owner cố định, phần jackpot trả lastInvestor theo luật trò chơi.

> Governmental.resetInvestment() (#30-40) sends eth to arbitrary user Dangerous calls: - owner.send(this.balance - 1000000000000000000) (#35)

```solidity
30: function resetInvestment() {
31: if (block.timestamp < lastInvestmentTimestamp+ONE_MINUTE)
32: throw;
34: lastInvestor.send(jackpot);
35: owner.send(this.balance-1 ether);
37: lastInvestor = 0;
38: jackpot = 1 ether;
```

## [153] reentrancy-unlimited-gas — time_manipulation/governmental_survey.sol

Nhãn gốc: **keep** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: resetInvestment dùng send ở dòng 34-35 với 2300 gas nên không tái nhập được trước khi reset jackpot.

> Reentrancy in Governmental.resetInvestment() (#30-40): External calls: - lastInvestor.send(jackpot) (#34) - owner.send(this.balance - 1000000000000000000) (#35) State variables written after the call(s): - jackpot = 1000000000000000000 (#38) - lastInvestmentTimestamp = 0 (#39) - lastInvestor = 0 (#37)

```solidity
30: function resetInvestment() {
31: if (block.timestamp < lastInvestmentTimestamp+ONE_MINUTE)
32: throw;
34: lastInvestor.send(jackpot);
35: owner.send(this.balance-1 ether);
37: lastInvestor = 0;
```

## [169] unchecked-transfer — unchecked_low_level_calls/0x19cf8481ea15427a98ba3cdd6d9e14690011ab10.sol

Nhãn gốc: **drop** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: Dòng 374 là lời gọi ERC20 transfer mức cao, nằm ngoài định nghĩa unchecked call/send của họ C.

Lưu ý: Gọi transfer của ERC20, ngoài định nghĩa lời gọi cấp thấp

> daoPOLSKAtokens.sendTokenAw(address,address,uint256) (#366-376) ignores return value by t.coinContract.transfer(receiver,amount) (#374)

```solidity
366: function sendTokenAw(address StandardTokenAddress, address receiver, uint amount){
367: if (msg.sender != owner) {
368: throw;
369: }
370: sendTokenAway t = transfers[numTransfers];
371: t.coinContract = StandardToken(StandardTokenAddress);
372: t.amount = amount;
373: t.recipient = receiver;
374: t.coinContract.transfer(receiver, amount);
375: numTransfers++;
376: }
```

## [186] unchecked-transfer — unchecked_low_level_calls/0x52d2e0f9b01101a59b38a3d05c80b7618aeed984.sol

Nhãn gốc: **drop** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: Dòng 19 là lời gọi ERC20 transfer mức cao, ngoài định nghĩa họ C.

Lưu ý: Gọi transfer của ERC20, ngoài định nghĩa lời gọi cấp thấp

> EtherGet.withdrawTokens(address) (#17-20) ignores return value by tc.transfer(owner,tc.balanceOf(this)) (#19)

```solidity
17: function withdrawTokens(address tokenContract) public {
18: Token tc = Token(tokenContract);
19: tc.transfer(owner, tc.balanceOf(this));
20: }
21: function withdrawEther() public {
22: owner.transfer(this.balance);
```

## [190] reentrancy-eth — unchecked_low_level_calls/0x627fa62ccbb1c1b04ffaecd72a53e37fc0e17839.sol

Nhãn gốc: **drop** → đề xuất: **drop** (4 lượt: keep / drop / drop / drop)

Lý do: Chỉ owner gọi được WithdrawToHolder nên người nhận không gọi lại được. initTokenBank chỉ sửa biến owner bị che trong Token, còn onlyOwner dùng Ownable.owner.

Lưu ý: Bản trùng được Curated đánh dấu reentrancy

> Reentrancy in TokenBank.WithdrawToHolder(address,uint256) (#87-99): External calls: - _addr.call.value(_wei)() (#94) State variables written after the call(s): - Holders[_addr] -= _wei (#96) TokenBank.Holders (#51) can be used in cross function reentrancies: - TokenBank.Deposit() (#67-74) - TokenBank.Holders (#51) - TokenBank.WitdrawTokenToHolder(address,address,uint256) (#76-85) - TokenBank.Withd

```solidity
87: function WithdrawToHolder(address _addr, uint _wei)
88: public
89: onlyOwner
90: payable
91: {
92: if(Holders[_addr]>0)
93: {
94: if(_addr.call.value(_wei)())
95: {
96: Holders[_addr]-=_wei;
97: }
```

## [197] unchecked-transfer — unchecked_low_level_calls/0x663e4229142a27f00bafb5d087e1e730648314c3.sol

Nhãn gốc: **drop** → đề xuất: **drop** (4 lượt: drop / drop / drop / drop)

Lý do: Dòng 1961 là lời gọi ERC20 `transfer` cấp cao, nằm ngoài định nghĩa unchecked low-level call.

Lưu ý: Gọi transfer của ERC20, ngoài định nghĩa lời gọi cấp thấp

> SaleClockAuctionERC20.withdrawERC20Balance(address,address) (#1958-1962) ignores return value by ERC20(_erc20Address).transfer(_to,balances[_erc20Address]) (#1961)

```solidity
1958: function withdrawERC20Balance(address _erc20Address, address _to) external returns(bool res)  {
1959: require (balances[_erc20Address] > 0);
1960: require(msg.sender == address(nonFungibleContract));
1961: ERC20(_erc20Address).transfer(_to, balances[_erc20Address]);
1962: }
1964: /// @dev Computes the price and transfers winnings.
```

## [289] controlled-array-length — unchecked_low_level_calls/0xb620cee6b52f96f3c6b253e6eea556aa2d214a99.sol

Nhãn gốc: **drop** → đề xuất: **keep** (4 lượt: keep / keep / keep / keep)

Lý do: Dòng 114 cho onlyPlayers gán seed.length = _add thành giá trị tùy ý, có thể thu nhỏ mảng rồi ghi ngoài biên.

Lưu ý: Hợp đồng có vẻ là trò chơi cố ý cho ghi đè storage

> DrainMe (#14-145) contract sets array length with a user-controlled value: - seed.length = _add (#114)

```solidity
109: function setSeed (uint256 _index, uint256 _value) public payable onlyPlayers {
110: seed[_index] = _value;
111: }
113: function addSeed (uint256 _add) public payable onlyPlayers {
114: seed.length = _add;
115: }
117: function guessSeed (uint256 _seed) public payable onlyPlayers returns(uint256) {
118: return (_seed / (seed[0]*seed[1]));
```

## [294] reentrancy-eth — unchecked_low_level_calls/0xb7c5c5aa4d42967efe906e1b66cb8df9cebf04f7.sol

Nhãn gốc: **drop** → đề xuất: **keep** (4 lượt: keep / keep / keep / keep)

Lý do: Dòng 25 gửi balances[msg.sender] bằng call không giới hạn gas rồi dòng 26 mới xóa số dư, không có khóa tái nhập.

> Reentrancy in keepMyEther.withdraw() (#23-27): External calls: - msg.sender.call.value(balances[msg.sender])() (#25) State variables written after the call(s): - balances[msg.sender] = 0 (#26) keepMyEther.balances (#17) can be used in cross function reentrancies: - keepMyEther.balances (#17) - keepMyEther.fallback() (#19-21) - keepMyEther.withdraw() (#23-27)

```solidity
23: function withdraw() public {
24: // <yes> <report> UNCHECKED_LL_CALLS
25: msg.sender.call.value(balances[msg.sender])();
26: balances[msg.sender] = 0;
27: }
28: }
```

## [337] arbitrary-send-eth — unchecked_low_level_calls/lotto.sol

Nhãn gốc: **drop** → đề xuất: **keep** (4 lượt: keep / keep / keep / keep)

Lý do: Dòng 27 cho bất kỳ msg.sender nào nhận this.balance sau khi payedOut, không kiểm tra chủ sở hữu.

Lưu ý: Hợp đồng ví dụ bị lược bớt code, có thể cố ý cho rút

> Lotto.withdrawLeftOver() (#24-28) sends eth to arbitrary user Dangerous calls: - msg.sender.send(this.balance) (#27)

```solidity
24: function withdrawLeftOver() public {
25: require(payedOut);
26: // <yes> <report> UNCHECKED_LL_CALLS
27: msg.sender.send(this.balance);
28: }
29: }
```
