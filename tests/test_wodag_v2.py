"""Unit and integration tests for RiCL-woDAG v2."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.evaluation.trustworthy import TrustworthyItem
from ricl_experiment.wodag_v2 import (
    STEP_FEATURE_NAMES,
    HybridVerifier,
    HybridVerifierConfig,
    RoutingConfig,
    check_pilot_gate,
    compute_decoupled_confidence,
    compute_tie_averaged_aurc,
    evaluate_hetero_mc_replay,
    extract_step_features,
    fit_balanced_l2_logreg,
    paired_cluster_bootstrap_delta,
    predict_logreg,
    prior_adjust_prob,
    route_hetero_problem,
    weighted_tie_averaged_aurc_batch,
)


def _make_trace(
    pid: str,
    idx: int,
    ans: str | None,
    correct: bool,
    *,
    trunc: bool = False,
    skip: bool = False,
    tok: int = 1000,
    cohort: str = "fam",
    canonical_answer: str | None = None,
) -> dict:
    row = {
        "trace_key": f"{cohort}|{pid}|{idx}",
        "cohort": cohort,
        "problem_id": pid,
        "question_group_id": f"grp:{pid}",
        "sample_idx": idx,
        "extracted_answer": ans,
        "is_length_truncated": trunc,
        "skip_prm": skip,
        "correct": correct,
        "total_tokens": tok,
    }
    if canonical_answer is not None:
        row["canonical_answer"] = canonical_answer
    return row


def test_step_feature_extraction_and_logreg_roundtrip() -> None:
    assert len(STEP_FEATURE_NAMES) == 16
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
    assert feats.matrix.shape == (4, 16)
    assert np.all(np.isfinite(feats.matrix))

    # Single-trace invariance: adding/perturbing other traces for the same problem must not change trace 0's features
    solo_feats = extract_step_features([traces[0]], scores)
    assert np.allclose(solo_feats.matrix[0], feats.matrix[0], atol=0.0, rtol=0.0)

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

    # Case 2: Tier 1 agrees with low score (<0.60), Tier 2 gets 2+2 split -> escalates to Tier 3 (K=8)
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


def test_causal_prefix_invariance_router() -> None:
    """Mutating unobserved tail candidates (or injecting stale global canonical_answer) must not change Tier 1/2 decisions."""
    cfg = RoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule="WinSum_over_K")
    score_map: dict[str, float] = {}

    # Tier 1 case: pair agrees on 42 (via equivalent LaTeX), scores >= 0.50
    a_base = [
        _make_trace("pc1", 0, "42", True, tok=120, cohort="A", canonical_answer="FORGED_GLOBAL_X"),
        _make_trace("pc1", 1, "999", False, tok=900, cohort="A", canonical_answer="42"),
        _make_trace("pc1", 2, "888", False, tok=900, cohort="A"),
        _make_trace("pc1", 3, "777", False, tok=900, cohort="A"),
    ]
    b_base = [
        _make_trace("pc1", 0, r"\frac{84}{2}", True, tok=150, cohort="B", canonical_answer="FORGED_GLOBAL_Y"),
        _make_trace("pc1", 1, "111", False, tok=800, cohort="B"),
        _make_trace("pc1", 2, "222", False, tok=800, cohort="B"),
        _make_trace("pc1", 3, None, False, trunc=True, skip=True, tok=32000, cohort="B"),
    ]
    for t in a_base + b_base:
        score_map[t["trace_key"]] = 0.82 if t["sample_idx"] == 0 else 0.15

    res_base = route_hetero_problem(a_base, b_base, lambda t: score_map[t["trace_key"]], cfg)
    assert res_base.exit_tier == 1 and res_base.k_used == 2

    rng = random.Random(123)
    for trial in range(10):
        a_mut = [dict(a_base[0])] + [
            _make_trace("pc1", idx, rng.choice(["-5", "0", r"\frac{1}{3}", None]), False, trunc=(idx == 3), skip=(idx == 3), tok=rng.randint(50, 20000), cohort="A", canonical_answer="FORGED")
            for idx in range(1, 4)
        ]
        b_mut = [dict(b_base[0])] + [
            _make_trace("pc1", idx, rng.choice(["42", "100", None]), trial % 2 == 0, tok=rng.randint(50, 20000), cohort="B", canonical_answer="FORGED")
            for idx in range(1, 4)
        ]
        for t in a_mut + b_mut:
            if t["sample_idx"] > 0:
                score_map[t["trace_key"]] = rng.random()
        res_mut = route_hetero_problem(a_mut, b_mut, lambda t: score_map[t["trace_key"]], cfg)
        assert res_mut == res_base

    # Tier 2 case: Tier 1 disagrees (10 vs 42), Tier 2 gets 3 votes for 42 with mean >= 0.50 -> mutating [2:] must not affect outcome
    a_t2 = [
        _make_trace("pc2", 0, "10", False, tok=200, cohort="A", canonical_answer="FORGED"),
        _make_trace("pc2", 1, "42", True, tok=250, cohort="A"),
        _make_trace("pc2", 2, "10", False, tok=900, cohort="A"),
        _make_trace("pc2", 3, "10", False, tok=900, cohort="A"),
    ]
    b_t2 = [
        _make_trace("pc2", 0, "42", True, tok=180, cohort="B"),
        _make_trace("pc2", 1, r"\frac{84}{2}", True, tok=210, cohort="B"),
        _make_trace("pc2", 2, "0", False, tok=900, cohort="B"),
        _make_trace("pc2", 3, "0", False, tok=900, cohort="B"),
    ]
    s_t2 = {t["trace_key"]: (0.85 if t["sample_idx"] < 2 and t["extracted_answer"] != "10" else 0.25) for t in a_t2 + b_t2}
    res_t2_base = route_hetero_problem(a_t2, b_t2, lambda t: s_t2[t["trace_key"]], cfg)
    assert res_t2_base.exit_tier == 2 and res_t2_base.k_used == 4 and res_t2_base.correct

    a_t2_mut = a_t2[:2] + [
        _make_trace("pc2", 2, "999", False, tok=5000, cohort="A"),
        _make_trace("pc2", 3, "999", False, tok=5000, cohort="A"),
    ]
    b_t2_mut = b_t2[:2] + [
        _make_trace("pc2", 2, None, False, trunc=True, skip=True, tok=32000, cohort="B"),
        _make_trace("pc2", 3, "999", False, tok=5000, cohort="B"),
    ]
    res_t2_mut = route_hetero_problem(a_t2_mut, b_t2_mut, lambda t: s_t2.get(t["trace_key"], 0.99), cfg)
    assert res_t2_mut == res_t2_base


def test_harmonic_weighted_aurc_and_bootstrap_consistency() -> None:
    rng = np.random.default_rng(7)
    n_items = 25
    has_ans = rng.random(n_items) > 0.15
    confs = np.where(has_ans, rng.choice([0.1, 0.5, 0.5, 0.8, 0.95], size=n_items), 0.0)
    errs = rng.integers(0, 2, size=n_items).astype(np.float64)
    errs = np.where(has_ans, errs, 1.0)
    weights = rng.integers(0, 5, size=(12, n_items))

    batch_vals = weighted_tie_averaged_aurc_batch(has_ans, confs, errs, weights)
    for b_idx in range(weights.shape[0]):
        expanded = []
        for i in range(n_items):
            for _ in range(int(weights[b_idx, i])):
                expanded.append(
                    TrustworthyItem(
                        problem_id=f"p{i}",
                        question_group_id=f"g{i}",
                        condition="m",
                        has_answer=bool(has_ans[i]),
                        correct=not bool(errs[i]),
                        confidence=float(confs[i]),
                        total_tokens=100,
                    )
                )
        exact_val = compute_tie_averaged_aurc(expanded)
        assert batch_vals[b_idx] == pytest.approx(exact_val, abs=1e-12)

    # Full-draw consistency between evaluate_hetero_mc_replay summary AURC and paired_cluster_bootstrap_delta
    pids = [f"p{i}" for i in range(12)]
    fam_a = {}
    fam_b = {}
    score_map = {}
    for idx, pid in enumerate(pids):
        is_easy = idx < 8
        fam_a[pid] = [_make_trace(pid, s, "1" if is_easy else str(s), is_easy, tok=300, cohort="A") for s in range(4)]
        fam_b[pid] = [_make_trace(pid, s, "1" if (is_easy or s > 0) else "9", (is_easy or s > 0), tok=200, cohort="B") for s in range(4)]
        for t in fam_a[pid] + fam_b[pid]:
            score_map[t["trace_key"]] = 0.85 if t["correct"] else 0.15

    rep = evaluate_hetero_mc_replay(
        pids,
        fam_a,
        fam_b,
        lambda t: score_map[t["trace_key"]],
        fam_a_label="A",
        fam_b_label="B",
        n_perms=10,
        n_boot=200,
        seed=42,
    )
    comp = rep["comparisons"]["vs_Homo_A_K4_SC"]
    expected_diff = rep["methods"]["RiCL_woDAG_v2"]["aurc"] - rep["methods"]["Homo_A_K4_SC"]["aurc"]
    assert comp["aurc"]["diff_B_minus_A"] == pytest.approx(expected_diff, abs=2e-5)
    assert comp["aurc"]["p_value"] > 0.0
    assert "p_value_display" in comp["aurc"]
    assert comp["acc"]["ci_low"] <= comp["acc"]["diff_B_minus_A"] <= comp["acc"]["ci_high"]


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
