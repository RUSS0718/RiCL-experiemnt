"""Unit and integration tests for RiCL-woDAG v2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ricl_experiment.wodag_v2 import (
    STEP_FEATURE_NAMES,
    HybridVerifier,
    HybridVerifierConfig,
    RoutingConfig,
    check_pilot_gate,
    compute_decoupled_confidence,
    extract_step_features,
    fit_balanced_l2_logreg,
    predict_logreg,
    prior_adjust_prob,
    route_hetero_problem,
)


def _make_trace(pid: str, idx: int, ans: str | None, correct: bool, *, trunc: bool = False, skip: bool = False, tok: int = 1000) -> dict:
    return {
        "trace_key": f"fam|{pid}|{idx}",
        "cohort": "fam",
        "problem_id": pid,
        "question_group_id": f"grp:{pid}",
        "sample_idx": idx,
        "extracted_answer": ans,
        "is_length_truncated": trunc,
        "skip_prm": skip,
        "correct": correct,
        "total_tokens": tok,
    }


def test_step_feature_extraction_and_logreg_roundtrip() -> None:
    traces = [
        _make_trace("p1", 0, "42", True),
        _make_trace("p1", 1, "99", False),
        _make_trace("p2", 0, "7", True),
        _make_trace("p2", 1, "8", False),
    ]
    scores = {
        "fam|p1|0": {"prm_last": 0.95, "prm_min": 0.85, "prm_geo": 0.90, "prm_mean": 0.92, "prm_prod": 0.8, "step_scores": [0.9, 0.95], "n_steps": 2, "n_tokens": 500},
        "fam|p1|1": {"prm_last": 0.20, "prm_min": 0.10, "prm_geo": 0.15, "prm_mean": 0.25, "prm_prod": 0.02, "step_scores": [0.5, 0.2], "n_steps": 2, "n_tokens": 900},
        "fam|p2|0": {"prm_last": 0.90, "prm_min": 0.90, "prm_geo": 0.90, "prm_mean": 0.90, "prm_prod": 0.9, "step_scores": [], "n_steps": 1, "n_tokens": 400},
        "fam|p2|1": {"prm_last": 0.15, "prm_min": 0.15, "prm_geo": 0.15, "prm_mean": 0.15, "prm_prod": 0.15, "step_scores": [0.15], "n_steps": 1, "n_tokens": 800},
    }
    feats = extract_step_features(traces, scores)
    assert feats.matrix.shape == (4, len(STEP_FEATURE_NAMES))
    assert np.all(np.isfinite(feats.matrix))
    # Within-problem z-score of positive trace should be > 0 and negative trace < 0
    assert feats.matrix[0, 16] > 0 and feats.matrix[1, 16] < 0

    y = np.array([1, 0, 1, 0])
    mu, sd, w, b = fit_balanced_l2_logreg(feats.matrix, y, c_reg=0.5)
    probs = predict_logreg(feats.matrix, mu, sd, w, b)
    assert probs[0] > probs[1] and probs[2] > probs[3]

    # Prior adjustment moves 0.5 toward pi_train
    assert prior_adjust_prob(0.5, 0.8) == pytest.approx(0.8, abs=1e-6)


def test_decoupled_confidence_detects_clean_wrong_traces() -> None:
    right_clean = [_make_trace("p1", i, "42", True) for i in range(4)]
    wrong_clean = [_make_trace("p2", i, "99", False) for i in range(4)]

    _, care_r = compute_decoupled_confidence(right_clean, [0.95] * 4, rule="CARE")
    _, care_w = compute_decoupled_confidence(wrong_clean, [0.10] * 4, rule="CARE")
    # CARE keeps an upper-margin floor >= 0.5 on unanimous clean pools
    assert care_w >= 0.50

    # Decoupled WinSum_over_K & CARE_x_WinMeanP remove the 0.5 floor and sharpen clean right vs clean wrong separation
    _, wsk_r = compute_decoupled_confidence(right_clean, [0.95] * 4, rule="WinSum_over_K")
    _, wsk_w = compute_decoupled_confidence(wrong_clean, [0.10] * 4, rule="WinSum_over_K")
    _, cwp_r = compute_decoupled_confidence(right_clean, [0.95] * 4, rule="CARE_x_WinMeanP")
    _, cwp_w = compute_decoupled_confidence(wrong_clean, [0.10] * 4, rule="CARE_x_WinMeanP")
    assert wsk_r == pytest.approx(0.95) and wsk_w == pytest.approx(0.10)
    assert cwp_w < care_w and (wsk_r - wsk_w) > (care_r - care_w)


def test_three_tier_routing_escalation_and_early_exit() -> None:
    cfg = RoutingConfig(mode="2to4to8", tier1_tau=0.60, tier2_tau=0.60, tier2_min_votes=3, conf_rule="WinSum_over_K")

    # Case 1: Tier 1 early exit (agreement + high score)
    fam_a = [_make_trace("p1", i, "42", True, tok=100) for i in range(4)]
    fam_b = [_make_trace("p1", i, "42", True, tok=100) for i in range(4)]
    res1 = route_hetero_problem(fam_a, fam_b, lambda t: 0.9, cfg)
    assert res1.exit_tier == 1 and res1.k_used == 2 and res1.total_tokens == 200 and res1.correct

    # Case 2: Tier 1 agrees with low score (<0.60), Tier 2 gets 3/4 votes with high winner mean (>=0.60) -> exits at Tier 2 (K=4)
    fam_a2 = [
        _make_trace("p2", 0, "10", False, tok=100),
        _make_trace("p2", 1, "42", True, tok=100),
        _make_trace("p2", 2, "42", True, tok=100),
        _make_trace("p2", 3, "42", True, tok=100),
    ]
    fam_b2 = [
        _make_trace("p2", 0, "10", False, tok=100),
        _make_trace("p2", 1, "42", True, tok=100),
        _make_trace("p2", 2, "42", True, tok=100),
        _make_trace("p2", 3, "42", True, tok=100),
    ]
    # Note: pair agrees on "10" with score 0.2 < 0.60 -> goes to Tier 2 (2+2: two "10", two "42"), top_cnt=2 < 3 -> escalates to Tier 3 (K=8)
    res_esc = route_hetero_problem(fam_a2, fam_b2, lambda t: 0.9 if t["extracted_answer"] == "42" else 0.2, cfg)
    assert res_esc.exit_tier == 3 and res_esc.k_used == 8 and res_esc.selected_answer == "42" and res_esc.correct

    # Case 3: Tier 1 disagrees (10 vs 42), Tier 2 has 3 votes for "42" with score 0.85 -> exits at Tier 2 (K=4)
    fam_a3 = [
        _make_trace("p3", 0, "10", False, tok=100),
        _make_trace("p3", 1, "42", True, tok=100),
        _make_trace("p3", 2, "99", False, tok=100),
        _make_trace("p3", 3, "99", False, tok=100),
    ]
    fam_b3 = [_make_trace("p3", i, "42", True, tok=100) for i in range(4)]
    res_t2 = route_hetero_problem(fam_a3, fam_b3, lambda t: 0.85 if t["extracted_answer"] == "42" else 0.3, cfg)
    assert res_t2.exit_tier == 2 and res_t2.k_used == 4 and res_t2.selected_answer == "42" and res_t2.correct


def test_hybrid_verifier_and_track2_readonly_guard() -> None:
    hv = HybridVerifier(HybridVerifierConfig(mode="tri_zero_param"))
    assert hv.combine_scores(stage0_last=0.9, stage2a=0.6, stage2b_ep1=0.3) == pytest.approx(0.6)

    from scripts.run_wodag_v2_track2 import assert_safe_output_dir

    with pytest.raises(PermissionError):
        assert_safe_output_dir(Path("results/track2-frozen200"))

    assert_safe_output_dir(Path("results/wodag_v2_track2"))

    gate = check_pilot_gate(
        {
            "methods": {
                "Homo_Q38_K4_SC": {"acc": 0.8384, "aurc": 0.07288, "avg_tok": 77218.4},
                "Hetero_SC_K8": {"acc": 0.8370, "aurc": 0.06055, "avg_tok": 137455.5},
                "RiCL_woDAG_v2": {"acc": 0.8596, "aurc": 0.05475, "avg_tok": 71342.4},
            },
            "comparisons": {
                "vs_Homo_Q38_K4_SC": {"acc": {"p_value": 0.007}},
            },
        }
    )
    assert gate["passed"] is True
