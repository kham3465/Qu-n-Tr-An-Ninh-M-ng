"""FPShield-style prompts: explicit FP patterns + chain-of-thought reasoning per detector."""
from __future__ import annotations

import json
from typing import Any

from .schema import Alert, Family

# Common false-positive patterns per Slither detector, derived from SmartBugs analysis.
FP_PATTERNS: dict[str, list[str]] = {
    "reentrancy-eth": [
        "State variable is updated BEFORE the external call (checks-effects-interactions pattern fulfilled)",
        "A reentrancy guard (mutex bool or ReentrancyGuard modifier) is set to true before the call",
        "Contract uses OpenZeppelin ReentrancyGuard or equivalent",
        "It is a test/benchmark contract (file path contains test/, mock, demo, benchmark)",
        "The function is view/pure — no state change is possible",
        "The called address is a trusted internal contract, not an arbitrary external address",
    ],
    "reentrancy-no-eth": [
        "No ETH is transferred; only a storage read occurs after the external call — typically benign",
        "Called contract is a well-known trusted interface/library with no re-entrant callback",
        "Checks-effects-interactions pattern is followed for all state mutations",
        "The post-call state read is used for logging/event only (no security-critical branch)",
    ],
    "reentrancy-benign": [
        "Detector name contains 'benign' — Slither itself classifies the reentrancy risk as low",
        "No ETH and no security-critical state changes occur after the call",
        "The event emission after a call is intentional and does not affect security",
    ],
    "reentrancy-events": [
        "Event emission after external call is cosmetic only; it cannot change contract state",
        "The alert is about event ordering, not about actual value theft or state corruption",
    ],
    "reentrancy-unlimited-gas": [
        "Gas-unlimited call is made to msg.sender but state is updated before the call",
        "The called function has a fixed execution path with bounded gas usage",
    ],
    "eth-send": [
        "Transfer/send to msg.sender follows a withdrawal pattern with state updated first",
        "Amount sent is controlled by an admin-only setter; not user-manipulable",
    ],
    "tx-origin": [
        "tx.origin is used only for logging/event emission, not for authorization",
        "tx.origin is compared against a constant or zero address (not for auth gating)",
        "The contract is an internal utility/library not meant to be called directly by EOA",
        "tx.origin check is redundant and msg.sender is the actual authorisation gate",
    ],
    "controlled-array-length": [
        "Array length is bounded by contract logic before assignment (e.g., require(key < MAX))",
        "Length is controlled by a privileged admin role with onlyOwner/onlyAdmin modifier",
        "It is a test/benchmark contract — no production impact",
    ],
    "suicidal": [
        "selfdestruct is behind an onlyOwner / multisig guard — not attacker-reachable",
        "It is a test/migration contract intended to be destroyed",
    ],
    "arbitrary-send-eth": [
        "Recipient is verified to be msg.sender (standard withdrawal pattern)",
        "Recipient is set by contract owner only via an access-controlled setter",
        "Amount sent is fixed or bounded; not attacker-controlled",
        "Pattern is a standard pull-payment / escrow design",
    ],
    "arbitrary-send": [
        "Recipient address is immutable or set only by privileged role",
        "It is a known pull-payment pattern where beneficiary is pre-registered by owner",
    ],
    "unchecked-lowlevel": [
        "Failure is handled by a revert() or require(success, ...) immediately after the call",
        "It is a gas-stipend .send() / .transfer() where failure reverting is acceptable by design",
        "Return value deliberately ignored for gas optimisation in a trusted internal call",
        "The low-level call is to a precompile or the zero address (always succeeds)",
    ],
    "unchecked-send": [
        "Send is to msg.sender in a withdrawal pattern; failure reverts via require()",
        "Amount is zero or negligible; failure has no meaningful security impact",
    ],
    "unchecked-transfer": [
        "ERC-20 transfer return value checked implicitly via SafeERC20 or OpenZeppelin wrappers",
        "Token contract is known-compliant (always returns true or reverts on failure)",
    ],
    "controlled-delegatecall": [
        "Delegatecall target is a hardcoded constant address — not user-controlled at runtime",
        "The contract is a minimal proxy / EIP-1967 proxy where implementation is set by admin only",
        "Target is set once in the constructor and stored in an immutable variable",
    ],
    "delegatecall-loop": [
        "Delegatecall inside loop is to a trusted, immutable library address",
        "Loop iteration count is bounded and admin-controlled",
    ],
}

FAMILY_SCOPE: dict[str, str] = {
    "R": "Reentrancy and unsafe ether/value transfer flows",
    "A": "Access control and tx.origin authentication issues",
    "C": "Unchecked low-level calls and dangerous delegatecall",
}

_GENERIC_FP = ["No specific FP patterns documented for this detector — apply general security judgment"]


def _fp_patterns_for_detector(detector: str) -> list[str]:
    return FP_PATTERNS.get(detector, _GENERIC_FP)


def _clip(text: Any, n: int = 600) -> str:
    s = str(text or "")
    return s if len(s) <= n else s[:n] + "\n..."


# ---------------------------------------------------------------------------
# Per-alert (per_family mode): one API call per alert, family-scoped system prompt
# ---------------------------------------------------------------------------

def fpshield_system(family: Family) -> str:
    scope = FAMILY_SCOPE.get(family, "Unknown family")
    return (
        f"You are a smart contract security analyst specializing in family {family}: {scope}.\n"
        "Slither static analysis frequently produces FALSE POSITIVES. "
        "Your task is to decide whether a Slither alert is a TRUE POSITIVE (keep) "
        "or FALSE POSITIVE (drop).\n\n"
        "Reason step-by-step inside the 'cot' field before giving your final answer.\n\n"
        "Output format — a single JSON object with exactly these fields:\n"
        '{"alert_id":"...","cot":"<your step-by-step reasoning in 2-4 sentences>",'
        '"decision":"keep"|"drop","line":<int|null>,"reason":"1-2 sentence summary"}'
    )


def fpshield_user(alert: Alert) -> str:
    patterns = _fp_patterns_for_detector(alert.detector)
    patterns_text = "\n".join(f"  - {p}" for p in patterns)
    alert_json = json.dumps(
        {
            "alert_id": alert.alert_id,
            "detector": alert.detector,
            "family": alert.family,
            "lines": alert.lines,
            "description": _clip(alert.description, 500),
            "snippet": _clip(alert.snippet, 700),
        },
        ensure_ascii=False,
        indent=2,
    )
    return (
        f"## Known false-positive patterns for detector '{alert.detector}':\n"
        f"{patterns_text}\n\n"
        "## Alert to adjudicate:\n"
        f"{alert_json}\n\n"
        "## Instructions:\n"
        "1. Read the alert description and code snippet carefully.\n"
        "2. Check whether any known FP patterns above apply to this specific code.\n"
        "3. Reason about whether the code is genuinely exploitable.\n"
        "4. Output JSON only — no prose outside the JSON object."
    )


# ---------------------------------------------------------------------------
# Batch mode: one API call per BATCH_SIZE alerts (cheaper, less focused)
# ---------------------------------------------------------------------------

def fpshield_batch_system() -> str:
    return (
        "You are a smart contract security analyst. "
        "Slither static analysis frequently produces false positives.\n"
        "For EACH alert, reason step-by-step and decide keep (true positive) or drop (false positive).\n"
        "Output a JSON array — one object per alert in the same order:\n"
        '[{"alert_id":"...","cot":"reasoning","decision":"keep"|"drop",'
        '"line":<int|null>,"reason":"1-2 sentences"}]'
    )


def fpshield_batch_user(alerts: list[Alert]) -> str:
    blocks = []
    for a in alerts:
        patterns = _fp_patterns_for_detector(a.detector)
        fp_text = "; ".join(patterns[:3])
        block = json.dumps(
            {
                "alert_id": a.alert_id,
                "detector": a.detector,
                "family": a.family,
                "lines": a.lines,
                "description": _clip(a.description, 300),
                "snippet": _clip(a.snippet, 400),
                "known_fp_patterns": fp_text,
            },
            ensure_ascii=False,
        )
        blocks.append(block)
    return "Alerts:\n" + "\n".join(blocks) + "\nOutput JSON array only."
