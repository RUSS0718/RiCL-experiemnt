"""Unit tests for Issue #85 G1.1 orthogonal composition & Layer 4 10k-rep joint power engine."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    apply_k4_reject_mask_lossless_on_s_odd8,
    assert_s_odd8_active_k4_parity,
    assert_vectorized_ltt_parity,
    build_fixed40_grid,
    build_oof_frozen_k4_arm,
    evaluate_odd_layer_certificate_for_s_p0,
    make_gid_cv_folds,
    paired_binary_score_ci_tango,
    precompute_max_allowed_errors,
    run_joint_power_mc_pair,
)
from scripts.wp18_core import paired_binary_score_ci, paired_cost_ratio_bootstrap


def _mk_seq(pid: str, gid: str, ans_list: list[str], corr_list: list[bool], tokens: int = 100) -> list[dict]:
    return [
        {
            "problem_id": pid,
            "question_group_id": gid,
            "side": "A" if i % 2 == 0 else "B",
            "sample_idx": i // 2,
            "trace_key": f"{'A' if i % 2 == 0 else 'B'}|{pid}|{i // 2}",
            "extracted_answer": ans,
            "correct": bool(is_ok),
            "total_tokens": tokens,
            "is_length_truncated": False,
            "skip_prm": False,
            "difficulty_tag": "omni_60_65_d6.5",
            "source": "omni_math",
        }
        for i, (ans, is_ok) in enumerate(zip(ans_list, corr_list, strict=True))
    ]


def test_apply_k4_reject_mask_lossless_on_s_odd8_and_error_guards() -> None:
    p0 = _mk_seq("o0", "go0", ["1"] * 8, [True] * 8)
    w0 = [0.80, 0.80, 0.95, 0.90, 0.90, 0.90, 0.90, 0.90]
    p1 = _mk_seq("o1", "go1", ["5", "7", "5", "5", "5", "5", "5", "5"], [True, False, True, True, True, True, True, True])
    w1 = [0.40, 0.40, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95]
    p2 = _mk_seq("o2", "go2", ["2", "3", "4", "2", "2", "2", "2", "2"], [True, False, False, True, True, True, True, True])
    w2 = [0.45, 0.15, 0.25, 0.25, 0.90, 0.90, 0.90, 0.90]

    taus = [0.45, 0.65]
    s_odd8 = evaluate_odd_layer_certificate_for_s_p0([p0, p1, p2], [w0, w1, w2], taus, horizon=8)
    base_s = s_odd8["base_s"]
    assert_s_odd8_active_k4_parity(base_s, s_odd8)

    active_mask = np.asarray(base_s["exit_k"], dtype=np.int32) > 4
    rej_mask = np.zeros_like(active_mask, dtype=bool)
    # Reject column 2 where S continues past K4
    rej_mask[:, 2] = active_mask[:, 2]
    st4_tok = np.array([400.0, 400.0, 400.0], dtype=np.float64)

    combo = apply_k4_reject_mask_lossless_on_s_odd8(
        base_s, s_odd8, st4_tok, rej_mask, policy_name="S_Odd8_Test"
    )
    assert combo["lossless_integrity"]["output_mismatches"] == 0
    assert combo["lossless_integrity"]["saved_calls_vs_even_sc"] >= 0
    assert np.all(combo["tok"] <= base_s["tok"] + 1e-12)

    bad_mask = np.zeros_like(active_mask, dtype=bool)
    if np.any(~active_mask):
        bad_mask[~active_mask] = True
        with pytest.raises(ValueError, match="exit_k > 4"):
            apply_k4_reject_mask_lossless_on_s_odd8(base_s, s_odd8, st4_tok, bad_mask)


def test_tango_ci_exact_parity_across_15_edge_cases() -> None:
    cases = [
        (50, 0, 0, 50),
        (0, 100, 0, 0),
        (0, 0, 100, 0),
        (120, 1, 0, 30),
        (120, 0, 1, 30),
        (150, 12, 8, 30),
        (200, 18, 4, 28),
        (80, 3, 15, 22),
        (10, 45, 5, 10),
        (10, 5, 45, 10),
        (300, 7, 7, 42),
        (1, 1, 0, 0),
        (0, 2, 1, 0),
        (400, 25, 10, 65),
        (250, 9, 14, 27),
    ]
    for n11, n10, n01, n00 in cases:
        new_res = paired_binary_score_ci_tango(n11, n10, n01, n00, alpha=0.05)
        ref_res = paired_binary_score_ci(n11, n10, n01, n00, alpha=0.05)
        assert abs(new_res["ci_lo"] - ref_res["ci_lo"]) < 1e-9
        assert abs(new_res["ci_hi"] - ref_res["ci_hi"]) < 1e-9
        assert abs(new_res["ci_lo_c100"] - ref_res["ci_lo_c100"]) < 1e-9


def test_vectorized_ltt_exact_parity_m80_and_m320() -> None:
    rng = np.random.default_rng(2026)
    n_t, n_p = 40, 220
    acc = rng.random((n_t, n_p)) < np.linspace(0.95, 0.35, n_t)[:, None]
    err_rate = np.linspace(0.22, 0.04, n_t)[:, None]
    corr = acc & (rng.random((n_t, n_p)) >= err_rate)
    full_k8 = rng.uniform(5000.0, 12000.0, size=n_p)
    tok = full_k8[None, :] * rng.uniform(0.35, 0.85, size=(n_t, n_p))

    for m_hyp in (80, 320):
        assert_vectorized_ltt_parity(
            acc,
            corr,
            tok,
            full_k8,
            alpha=0.15,
            n_hypotheses=m_hyp,
            budget_frac=0.65,
            n_cal=150,
            n_checks=50,
            seed=777 + m_hyp,
        )


def test_run_joint_power_mc_pair_null_and_pareto_positive() -> None:
    n_t, n_p = 10, 240
    rng = np.random.default_rng(101)
    acc = np.broadcast_to((np.arange(n_p) % 10 != 0)[None, :], (n_t, n_p)).copy()
    corr = acc & np.broadcast_to((np.arange(n_p) % 50 != 0)[None, :], (n_t, n_p))
    full_k8 = np.full(n_p, 1000.0, dtype=np.float64)
    tok_base = np.full((n_t, n_p), 600.0, dtype=np.float64)
    tok_cheap = np.full((n_t, n_p), 420.0, dtype=np.float64) + rng.uniform(-10.0, 10.0, size=(n_t, n_p))
    arm_base = {"acc": acc, "corr": corr, "tok": tok_base}
    arm_cheap = {"acc": acc, "corr": corr, "tok": tok_cheap}

    # Note: for n10=n01=0, 95% Tango CI half-width is z^2/(n+z^2) < 2.0 pp iff n >= 189, so use n_eval=200.
    lut = precompute_max_allowed_errors(200, 0.15, 80)
    res_null = run_joint_power_mc_pair(
        arm_base,
        copy.deepcopy(arm_base),
        full_k8,
        lut,
        n_cal=200,
        n_eval=200,
        sim_reps=200,
        sim_chunk=100,
        seed=11,
    )
    assert res_null["p_h_sup_tango_gt0"] <= 0.05
    assert res_null["p_h_pareto_90"] == 0.0

    res_pos = run_joint_power_mc_pair(
        arm_cheap,
        arm_base,
        full_k8,
        lut,
        n_cal=200,
        n_eval=200,
        sim_reps=200,
        sim_chunk=100,
        seed=22,
        validate_boot_fn=paired_cost_ratio_bootstrap,
    )
    assert res_pos["p_joint_feasible"] >= 0.95
    assert res_pos["p_h_pareto_90"] >= 0.90
    assert res_pos["n_boot_boundary_validated"] == 2


def test_build_oof_frozen_k4_arm_strict_fold_isolation() -> None:
    rng = np.random.default_rng(303)
    n_t = len(build_fixed40_grid(8, 1.0))
    n_p = 100
    gids = [f"goof_{i:03d}" for i in range(n_p)]
    x_feat = rng.normal(size=(n_p, 6))
    acc = np.ones((n_t, n_p), dtype=bool)
    # Signal correlating feature 0 with correctness
    corr_row = (x_feat[:, 0] + 0.25 * rng.normal(size=n_p)) > 0.0
    corr = np.broadcast_to(corr_row[None, :], (n_t, n_p)).copy()
    tok = np.full((n_t, n_p), 600.0, dtype=np.float64)
    exit_k = np.full((n_t, n_p), 8, dtype=np.int32)
    ans = [["1"] * n_p for _ in range(n_t)]
    st4_tok = np.full(n_p, 350.0, dtype=np.float64)
    full_k8 = np.full(n_p, 1000.0, dtype=np.float64)

    base_1 = {"acc": acc, "corr": corr, "tok": tok, "exit_k": exit_k, "ans": ans}
    arm_1 = build_oof_frozen_k4_arm(
        x_feat, gids, base_1, st4_tok, full_k8, n_hypotheses=80, n_outer_folds=5, seed=900
    )

    folds = make_gid_cv_folds(gids, np.arange(n_p, dtype=np.int64), n_folds=5, seed=900)
    fold0 = folds[0]
    corr_mut = corr.copy()
    # Flip fold 0 outcomes to opposite values and ensure fold 0's reject mask stays invariant
    corr_mut[:, fold0] = ~corr_mut[:, fold0]
    base_2 = {"acc": acc, "corr": corr_mut, "tok": tok, "exit_k": exit_k, "ans": ans}
    arm_2 = build_oof_frozen_k4_arm(
        x_feat, gids, base_2, st4_tok, full_k8, n_hypotheses=80, n_outer_folds=5, seed=900
    )

    assert np.array_equal(arm_1["k4_reject_mask"][:, fold0], arm_2["k4_reject_mask"][:, fold0])
