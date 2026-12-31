"""On the `retrain` branch the original entry points would train on v1 labels or load leaked adapters."""

import os
import sys


def legacy_gate(script: str, instead: str) -> None:
    if os.environ.get("SLATRIAGE_LEGACY") == "1":
        print(f"WARN {script}: legacy pipeline (labels v1) enabled by SLATRIAGE_LEGACY=1", flush=True)
        return
    sys.exit(f"BLOCKED {script}: this is the old pipeline (labels v1, adapters that may have seen hold-out).\n"
             f"Use: python scripts/retrain_council.py {instead} --out runs/c1   (see docs/RETRAIN_COUNCIL.md)\n"
             "To run the old pipeline anyway, set SLATRIAGE_LEGACY=1.")
