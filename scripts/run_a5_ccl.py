"""CLI for T5/T6 A5 Same-Checkpoint Controlled Causal Replay & Pilot Dataset Building."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ricl_experiment.ccl_replay import (
    build_pilot_dev_split,
    harvest_checkpoints,
    run_ccl_consensus,
    run_ccl_failure,
)
from ricl_experiment.track1_phase_a import DEFAULT_RUNTIME_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)

    b = sub.add_parser("build-pilot", help="Build strictly disjoint track3-pilot80 preserving BeyondAIME")
    b.add_argument("--output-dir", type=Path, default=Path("data/track3-pilot80"))
    b.add_argument("--omni-quota", type=int, default=50)
    b.add_argument("--olympiad-quota", type=int, default=30)

    h = sub.add_parser("harvest", help="Harvest frozen Consensus & Failure checkpoints")
    h.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    h.add_argument("--dataset-dir", type=Path, default=Path("data/track3-pilot80"))
    h.add_argument("--output-dir", type=Path, required=True)
    h.add_argument("--base-url", type=str, required=True)
    h.add_argument("--model", type=str, required=True)
    h.add_argument("--max-tokens", type=int, default=16384)
    h.add_argument("--reasoning-effort", type=str, default="low")
    h.add_argument("--max-workers", type=int, default=8)
    h.add_argument("--max-wall-seconds", type=float, default=None)

    cc = sub.add_parser("ccl-consensus", help="Run offline CCL-Consensus C0-C3")
    cc.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    cc.add_argument("--dataset-dir", type=Path, default=Path("data/track3-pilot80"))
    cc.add_argument("--checkpoints", type=Path, required=True)
    cc.add_argument("--output-dir", type=Path, required=True)
    cc.add_argument("--base-url", type=str, required=True)
    cc.add_argument("--model", type=str, required=True)
    cc.add_argument("--arms", nargs="+", default=["C0", "C1", "C2", "C3"])
    cc.add_argument("--repeats", type=int, default=1)
    cc.add_argument("--max-tokens", type=int, default=16384)
    cc.add_argument("--cont-token-limit", type=int, default=32768)
    cc.add_argument("--reasoning-effort", type=str, default="low")
    cc.add_argument("--max-workers", type=int, default=8)

    cf = sub.add_parser("ccl-failure", help="Run offline CCL-Failure T0-T5")
    cf.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    cf.add_argument("--dataset-dir", type=Path, default=Path("data/track3-pilot80"))
    cf.add_argument("--checkpoints", type=Path, required=True)
    cf.add_argument("--output-dir", type=Path, required=True)
    cf.add_argument("--base-url", type=str, required=True)
    cf.add_argument("--model", type=str, required=True)
    cf.add_argument("--arms", nargs="+", default=["T1", "T2", "T3", "T5"])
    cf.add_argument("--repeats", type=int, default=1)
    cf.add_argument("--max-tokens", type=int, default=16384)
    cf.add_argument("--cont-token-limit", type=int, default=32768)
    cf.add_argument("--reasoning-effort", type=str, default="low")
    cf.add_argument("--max-workers", type=int, default=8)

    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    if args.stage == "build-pilot":
        print(json.dumps(build_pilot_dev_split(
            repo_root, args.output_dir, omni_quota=args.omni_quota, olympiad_quota=args.olympiad_quota
        ), ensure_ascii=False, indent=2))
        return 0
    if args.stage == "harvest":
        print(json.dumps(harvest_checkpoints(
            args.runtime_dir, args.dataset_dir, args.output_dir,
            base_url=args.base_url, model=args.model, max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort, max_workers=args.max_workers,
            max_wall_seconds=args.max_wall_seconds,
        ), ensure_ascii=False, indent=2))
        return 0
    if args.stage == "ccl-consensus":
        print(json.dumps(run_ccl_consensus(
            args.runtime_dir, args.dataset_dir, args.checkpoints, args.output_dir,
            base_url=args.base_url, model=args.model, arms=args.arms,
            repeats=args.repeats, max_tokens=args.max_tokens,
            cont_token_limit=args.cont_token_limit, reasoning_effort=args.reasoning_effort,
            max_workers=args.max_workers,
        ), ensure_ascii=False, indent=2))
        return 0
    if args.stage == "ccl-failure":
        print(json.dumps(run_ccl_failure(
            args.runtime_dir, args.dataset_dir, args.checkpoints, args.output_dir,
            base_url=args.base_url, model=args.model, arms=args.arms,
            repeats=args.repeats, max_tokens=args.max_tokens,
            cont_token_limit=args.cont_token_limit, reasoning_effort=args.reasoning_effort,
            max_workers=args.max_workers,
        ), ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
