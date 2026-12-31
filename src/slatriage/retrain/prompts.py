"""Expert prompts for retraining. The criteria restate data/labels/v2/criteria.md."""

from __future__ import annotations

CRITERIA = {
    "R": (
        "Family R: reentrancy (SWC-107).\n"
        "keep when ALL hold: (1) an external call forwards enough gas (call.value, or a call to an arbitrary or "
        "user-chosen contract or token); (2) the callee can plausibly be controlled by an attacker; (3) "
        "security-relevant state is written after the call, or is inconsistent during it, so re-entering the same "
        "or another function gives an advantage; (4) there is no effective reentrancy guard.\n"
        "drop when: only send/transfer of ETH (2300 gas); only events after the call; the callee is a fixed or "
        "trusted contract chosen by the deployer; the state written after is harmless; state is settled before "
        "the call; a guard exists."
    ),
    "A": (
        "Family A: access control.\n"
        "- tx-origin: keep if tx.origin is used for authorization.\n"
        "- suicidal: keep if an unauthorized party can destroy the contract, directly or through a missing access "
        "check in the same contract.\n"
        "- arbitrary-send-eth: keep if an unauthorized caller can obtain the contract's ETH or direct it to an "
        "arbitrary address, including when the only protection is broken (e.g. tx.origin). drop if funds go only "
        "to the owner or a fixed recipient, are a payout according to the intended game or auction rules (even if "
        "randomness is weak or front-runnable), are refunds, are 0 wei, or the path is unreachable.\n"
        "- controlled-array-length: keep if an unprivileged user can set a dynamic array's length to an arbitrary "
        "value (directly or via underflow) enabling out-of-bounds storage writes. drop for ordinary push or "
        "bounded growth."
    ),
    "C": (
        "Family C: unchecked low-level calls (SWC-104): call(), callcode(), delegatecall() or send() fails and it "
        "is not checked.\n"
        "- unchecked-send / unchecked-lowlevel: keep whenever the return value of such a call is ignored, "
        "regardless of recipient or severity. drop only if it is actually checked.\n"
        "- unchecked-transfer (ERC20 high-level call) and controlled-delegatecall are outside this definition: drop."
    ),
}


def system_prompt(family: str) -> str:
    return (
        "You triage one Slither alert for a Solidity contract. Judge only whether the specific issue reported "
        "by this alert is real, using the criteria below.\n\n"
        f"{CRITERIA[family]}\n\n"
        "Answer with exactly one word: keep or drop."
    )


def user_prompt(row: dict) -> str:
    return (
        f"Detector: {row['detector']}\n"
        f"Alert:\n{row['description']}\n\n"
        f"Source code (lines marked > are referenced by the alert):\n{row['code']}\n\n"
        "Decision (keep or drop):"
    )


def messages(row: dict) -> list[dict[str, str]]:
    return [{"role": "system", "content": system_prompt(row["family"])},
            {"role": "user", "content": user_prompt(row)}]
