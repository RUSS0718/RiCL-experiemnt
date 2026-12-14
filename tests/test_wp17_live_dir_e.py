"""Unit tests for WP-17 Direction E live priority-queue work-stealing scheduler."""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.care_study.datasets import CareProblem
from scripts.run_wp17_live_dir_e import run_live_scheduler_chunk, select_unused_new140_problems


class _MockPrm:
    def __init__(self, prob: float) -> None:
        self.prob = prob

    def score_items(self, items: list[dict]) -> tuple[list[dict], float]:
        return [{"trace_key": it["trace_key"], "ep1_prob": self.prob, "skipped": False} for it in items], 0.005


def _mock_trace(prob: CareProblem, side: str, s_idx: int, slot_id: int) -> tuple[dict, dict]:
    _ = side, slot_id
    time.sleep(0.01)
    return (
        {
            "problem_id": prob.problem_id,
            "sample_idx": s_idx,
            "response_text": "step 1\n\\boxed{42}",
            "extracted_answer": "42",
            "correct": True,
            "total_tokens": 1000,
            "is_length_truncated": False,
            "finish_reason": "stop",
            "ok": True,
            "skip_prm": False,
        },
        {"total_attempts": 1, "failed_attempts": 0, "timeout_count": 0, "drop_retries": 0, "retry_waste_tokens": 0},
    )


def test_select_unused_new140_disjoint() -> None:
    probs = select_unused_new140_problems(36)
    assert len(probs) == 36
    assert len({p.problem_id for p in probs}) == 36


def test_live_scheduler_mock_parity() -> None:
    probs = select_unused_new140_problems(6)
    # K=2 accept: 0.98 * 2 / 3 = 0.6533 >= 0.6368 -> 2 calls per prob = 12 calls
    r_k2 = run_live_scheduler_chunk(
        probs,
        arm_id="mock_k2",
        policy="Full_PACT",
        scheduler="ProblemAsync_SlotSteal",
        conc=4,
        trace_fn=_mock_trace,
        prm_client=_MockPrm(0.98),
    )
    assert r_k2["summary"]["n_problems"] == 6
    assert r_k2["summary"]["n_correct"] == 6
    assert r_k2["summary"]["api_calls"] == 12

    # K=4 accept: 0.85 * 2 / 3 = 0.5667 < 0.6368 -> continues to K=4: 0.85 * 4 / 5 = 0.68 >= 0.6368 -> 24 calls
    r_k4_async = run_live_scheduler_chunk(
        probs,
        arm_id="mock_k4_async",
        policy="Full_PACT",
        scheduler="ProblemAsync_SlotSteal",
        conc=4,
        trace_fn=_mock_trace,
        prm_client=_MockPrm(0.85),
    )
    r_k4_sync = run_live_scheduler_chunk(
        probs,
        arm_id="mock_k4_sync",
        policy="Full_PACT",
        scheduler="TierSync_Block6",
        conc=4,
        trace_fn=_mock_trace,
        prm_client=_MockPrm(0.85),
    )
    assert r_k4_async["summary"]["api_calls"] == 24
    assert r_k4_sync["summary"]["api_calls"] == 24
    assert r_k4_async["summary"]["total_tokens"] == r_k4_sync["summary"]["total_tokens"]
