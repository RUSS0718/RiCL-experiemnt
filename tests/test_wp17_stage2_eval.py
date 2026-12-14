"""Unit tests for Stage 2 / T9 confirmatory evaluator on synthetic K=8 and K=32 cohorts."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_wp17_dir_b import _run_within_stratum_shuffle
from scripts.run_wp17_stage2_eval import (
    _classify_verdict,
    compute_powered_mde_pp,
    evaluate_confirmatory_cohort,
    evaluate_k32_horizon_extension,
)


def _make_synth_paths(n: int, k_max: int) -> dict:
    paths = []
    cal_pos, eval_pos, pids, gids, srcs = [], [], [], [], []
    for i in range(n):
        tr_list = []
        ok = (i % 5) != 0
        for si in range(k_max):
            ans = "42" if ok else str(10 + (si % 3))
            tr_list.append(
                {
                    "problem_id": f"p_{i}",
                    "sample_idx": si,
                    "extracted_answer": ans,
                    "correct": ok,
                    "total_tokens": 1200,
                    "ep1_prob": 0.92 if ok else 0.35,
                    "is_length_truncated": False,
                    "skip_prm": False,
                    "latency_s": 20.0,
                }
            )
        paths.append(tr_list)
        pids.append(f"p_{i}")
        gids.append(f"g_{i}")
        srcs.append("s_a" if i % 2 == 0 else "s_b")
        if i % 2 == 0:
            cal_pos.append(i)
        else:
            eval_pos.append(i)
    return {"paths": paths, "cal_pos": cal_pos, "eval_pos": eval_pos, "pids": pids, "gids": gids, "sources": srcs}


def test_stage2_confirmatory_and_k32_pipeline() -> None:
    b8 = _make_synth_paths(80, 8)
    grid = np.linspace(0.30, 8.0 / 9.0, 12)
    res = evaluate_confirmatory_cohort("synth_test", b8, tau_grid=grid, m_hyp=12)
    assert res["status"] == "OK"
    assert res["n_cal"] == 40 and res["n_eval"] == 40
    assert res["by_budget"]["0.75x"]["0.15"]["full_pact_feasible_c100"] > 0
    assert res["by_budget"]["0.75x"]["0.15"]["random_k_disjoint_n_cal"] == 20

    b32 = _make_synth_paths(10, 32)
    k32 = evaluate_k32_horizon_extension(b32["paths"], b32["paths"])
    assert [r["k"] for r in k32["High_ROI_HardMath"]] == [2, 4, 8, 16, 32]


def test_k32_raw_maj_acc_decoupled_from_gate() -> None:
    # Majority vote answer "42" is 100% correct, yet verifier score 0.50 < tau_ref=0.6368 -> gated C100=0%
    paths = [
        [
            {
                "problem_id": "p_raw",
                "sample_idx": si,
                "extracted_answer": "42",
                "correct": True,
                "total_tokens": 500,
                "ep1_prob": 0.50,
                "is_length_truncated": False,
                "skip_prm": False,
                "latency_s": 5.0,
            }
            for si in range(8)
        ]
    ]
    k32 = evaluate_k32_horizon_extension(paths, [])["High_ROI_HardMath"]
    row_k8 = next(r for r in k32 if r["k"] == 8)
    assert row_k8["raw_maj_acc_pct"] == 100.0
    assert row_k8["raw_has_ans_pct"] == 100.0
    assert row_k8["full_k_acc_pct"] == 0.0
    assert row_k8["full_k_c100"] == 0.0


def test_powered_mde_verdicts_and_shuffle_checkpoint_consistency() -> None:
    assert compute_powered_mde_pp(100) == 11.88
    assert compute_powered_mde_pp(250) == 7.51
    assert compute_powered_mde_pp(650) == 4.66
    assert compute_powered_mde_pp(1568) == 3.0

    # Underpowered positive diff (+3.2 < 7.51) must not claim PACT_SUPERIOR_MDE
    assert _classify_verdict(78.0, 74.8, {"diff_B_minus_A": 3.2, "ci_low": 0.8, "ci_high": 6.0}, effective_mde_pp=7.51) == "PACT_POSITIVE_SMALL"
    assert _classify_verdict(72.0, 39.6, {"diff_B_minus_A": 32.4, "ci_low": 26.8, "ci_high": 38.0}, effective_mde_pp=7.51) == "PACT_SUPERIOR_MDE"
    assert _classify_verdict(0.0, 0.0, {"diff_B_minus_A": 0.0, "ci_low": 0.0, "ci_high": 0.0}, effective_mde_pp=11.88) == "BOTH_INFEASIBLE"

    b8 = _make_synth_paths(80, 8)
    grid = np.linspace(0.30, 8.0 / 9.0, 12)
    e_idx = np.asarray(b8["eval_pos"], dtype=np.int64)
    shuf = _run_within_stratum_shuffle(
        b8["paths"],
        lambda tr: tr["ep1_prob"],
        grid,
        e_idx,
        chosen_idx=4,
        source_tags=b8["sources"],
        checkpoints=(2, 4, 6, 8),
        het_tier1_agree=False,
        n_shuffles=5,
        seed=42,
    )
    assert shuf["checkpoints"] == [2, 4, 6, 8]
    assert shuf["full_pact_c100"] == 80.0
