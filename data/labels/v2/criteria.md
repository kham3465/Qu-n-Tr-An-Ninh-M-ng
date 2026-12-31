# Labeling criteria for Slither alerts (SmartBugs Curated)

Judge each alert ONLY on whether the specific issue it reports, in its own family, is real in the source code.
CURATED annotations are evidence but incomplete: each file is annotated with only one category. An alert may be keep even if CURATED does not mention it, and drop even if it is near a CURATED line of another category. If CURATED marks the same category at that location, default to keep unless there is clear evidence against it.

## R - reentrancy (SWC-107)
keep when ALL hold: (1) external call forwarding enough gas (call.value, or a call to an arbitrary/user-chosen contract or token); (2) the callee can plausibly be controlled by an attacker; (3) security-relevant state is written after the call (or is inconsistent during it) so re-entering the same or another function gives an advantage; (4) no effective reentrancy guard.
drop when: only send/transfer of ETH (2300 gas); only events after the call; callee is a fixed/trusted contract chosen by the deployer; state written after is harmless; state is settled before the call; a guard exists.

## A - access control
- tx-origin: keep if tx.origin is used for authorization.
- suicidal: keep if an unauthorized party can destroy the contract, directly or through a missing access check in the same contract.
- arbitrary-send-eth: keep if an unauthorized caller can obtain the contract's ETH or direct it to an arbitrary address, including when the only protection is broken (e.g. tx.origin). drop if funds go only to the owner/fixed recipient, are a payout according to the intended game/auction rules (even if randomness is weak or front-runnable), are refunds, are 0 wei, or the path is unreachable (e.g. honeypot that drains to owner first).
- controlled-array-length: keep if an unprivileged user can set a dynamic array's length to an arbitrary value (directly or via underflow) enabling out-of-bounds storage writes. drop for ordinary push or bounded growth.

## C - unchecked low-level calls (SWC-104)
SmartBugs definition: "call(), callcode(), delegatecall() or send() fails and it is not checked".
- unchecked-send / unchecked-lowlevel: keep whenever the return value of such a call is ignored, regardless of recipient or severity. drop only if it is actually checked.
- unchecked-transfer (ERC20 high-level call) and controlled-delegatecall (return value checked): outside this definition -> drop.

Identical code must get identical labels.
