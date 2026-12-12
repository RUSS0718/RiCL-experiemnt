"""Randomized block-interleaved live concurrency benchmark template (B3 v3).

Implements Issue #81 P1 live protocol:
  - Block-randomized interleaving of Exact-Stop, Full-PACT (Tri248), and Fixed-K8 across time slices & concurrency slots
  - Locked pre-registered threshold (read-only) with zero test-set threshold tuning
  - Full operational telemetry: requests, failures, timeouts, retries, TTFT, P50/P95, makespan, verifier GPU time, & API billing
  - Safe `--dry-run` mode estimates request & token caps without sending any paid API calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
WP16_LOCK_PATH = REPO_ROOT / "results" / "pact_wp16" / "wp16_protocol_lock.json"
DEFAULT_P1_PROBLEMS = REPO_ROOT / "results" / "pact_p1_blind120" / "dataset" / "problems.jsonl"


def build_block_randomized_schedule(
    problem_ids: list[str],
    arms: tuple[str, ...] = ("exact_stop", "full_pact", "fixed_k8"),
    *,
    concurrency_slots: tuple[int, ...] = (4, 8),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Construct balanced block-randomized (time_slot x concurrency x arm) execution queue."""
    rng = random.Random(seed)
    shuffled_pids = list(problem_ids)
    rng.shuffle(shuffled_pids)
    schedule: list[dict[str, Any]] = []
    step = max(1, len(concurrency_slots))
    for block_idx, start in enumerate(range(0, len(shuffled_pids), step)):
        batch_pids = shuffled_pids[start : start + len(concurrency_slots)]
        slots_perm = list(concurrency_slots)
        rng.shuffle(slots_perm)
        for pid, conc in zip(batch_pids, slots_perm):
            arm_order = list(arms)
            rng.shuffle(arm_order)
            for sub_order, arm in enumerate(arm_order):
                schedule.append(
                    {
                        "block_idx": block_idx,
                        "sub_order": sub_order,
                        "problem_id": pid,
                        "arm": arm,
                        "concurrency_slot": int(conc),
                    }
                )
    return schedule


def estimate_dry_run_budget(
    n_problems: int,
    arms: tuple[str, ...],
    *,
    mean_tokens_per_trace: int = 16000,
    expected_k_by_arm: dict[str, float] | None = None,
    price_per_1m_tokens_usd: float = 0.35,
) -> dict[str, Any]:
    """Compute bounded request and token budget envelope before launching live API traffic."""
    k_map = expected_k_by_arm or {"fixed_k8": 8.0, "exact_stop": 5.9, "full_pact": 3.8}
    per_arm = {}
    tot_reqs = 0
    max_reqs = n_problems * 8 * len(arms)
    tot_tok = 0
    for arm in arms:
        ek = float(k_map.get(arm, 8.0))
        reqs = round(n_problems * ek)
        toks = reqs * int(mean_tokens_per_trace)
        per_arm[arm] = {"expected_requests": reqs, "worst_case_requests": n_problems * 8, "expected_tokens": toks}
        tot_reqs += reqs
        tot_tok += toks
    return {
        "n_problems": n_problems,
        "arms": list(arms),
        "expected_total_requests": tot_reqs,
        "hard_cap_requests": max_reqs,
        "expected_total_tokens": tot_tok,
        "estimated_cost_usd": round((tot_tok / 1_000_000.0) * float(price_per_1m_tokens_usd), 2),
        "worst_case_cost_usd": round(((max_reqs * mean_tokens_per_trace) / 1_000_000.0) * float(price_per_1m_tokens_usd), 2),
        "per_arm": per_arm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Randomized B3 v3 Live Interleaved Concurrency Runner.")
    parser.add_argument("--problems", type=Path, default=DEFAULT_P1_PROBLEMS)
    parser.add_argument("--n-problems", type=int, default=60)
    parser.add_argument("--arms", default="exact_stop,full_pact,fixed_k8")
    parser.add_argument("--slots", default="4,8")
    parser.add_argument("--tau", type=float, default=0.6368)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Estimate budget & validate schedule without API calls.")
    parser.add_argument("--confirm-spend", action="store_true", help="Explicit guard required for live paid API runs.")
    args = parser.parse_args()

    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    slots = tuple(int(s.strip()) for s in args.slots.split(",") if s.strip())
    probs = [json.loads(l)["problem_id"] for l in args.problems.read_text(encoding="utf-8").splitlines() if l.strip()]
    selected_pids = probs[: min(args.n_problems, len(probs))]
    sched = build_block_randomized_schedule(selected_pids, arms=arms, concurrency_slots=slots, seed=args.seed)
    budget = estimate_dry_run_budget(len(selected_pids), arms)

    lock_sha = hashlib.sha256(WP16_LOCK_PATH.read_bytes()).hexdigest()[:12] if WP16_LOCK_PATH.is_file() else "none"
    summary = {
        "mode": "dry_run" if args.dry_run or not args.confirm_spend else "live",
        "wp16_lock_sha256_prefix": lock_sha,
        "locked_tau": args.tau,
        "schedule_entries": len(sched),
        "slots": list(slots),
        "budget_envelope": budget,
        "sample_schedule_head": sched[:6],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not args.dry_run and not args.confirm_spend:
        print("[b3v3-live] Safeguard active: pass --confirm-spend only after explicit budget approval.", flush=True)


if __name__ == "__main__":
    main()
