"""Locked-threshold Track 2 / T9 evaluation harness for RiCL-woDAG v2.

Enforces strict read-only protection on ``results/track2-frozen200/`` and locks
all verifier and routing hyperparameters prior to blind Track 2 execution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ricl_experiment.wodag_v2 import HybridVerifierConfig, RoutingConfig

FROZEN_BASELINE_DIR = Path("results/track2-frozen200")
LOCKED_VERIFIER = HybridVerifierConfig(mode="tri_zero_param")
LOCKED_ROUTING = RoutingConfig(
    mode="2to4to8",
    tier1_tau=0.50,
    tier2_tau=0.50,
    tier2_min_votes=3,
    conf_rule="WinSum_over_K",
    lam=0.5,
)


def assert_safe_output_dir(out_dir: Path) -> None:
    """Refuse writes targeting the frozen Track 2 baseline directory."""
    resolved = out_dir.resolve()
    parts = [p.lower() for p in resolved.parts]
    for i in range(len(parts) - 1):
        if parts[i] == "results" and parts[i + 1] == "track2-frozen200":
            raise PermissionError(f"Refusing to write inside frozen read-only directory: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2 / T9 locked harness for RiCL-woDAG v2.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/wodag_v2_track2"), help="Non-frozen output directory")
    parser.add_argument("--dry-run", action="store_true", help="Validate locked config and read-only guard without running inference")
    args = parser.parse_args()

    assert_safe_output_dir(args.out_dir)
    payload = {
        "dry_run": bool(args.dry_run),
        "frozen_dir_protected": str(FROZEN_BASELINE_DIR),
        "locked_verifier": LOCKED_VERIFIER.__dict__,
        "locked_routing": LOCKED_ROUTING.__dict__,
        "out_dir": str(args.out_dir),
    }
    if args.dry_run:
        print("DRY_RUN_OK", json.dumps(payload))
        return

    raise NotImplementedError(
        "Live Track 2 inference requires an explicit user trigger after Track 1/T5 Pilot sign-off and API/GPU endpoint configuration."
    )


if __name__ == "__main__":
    main()
