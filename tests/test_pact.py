"""Unit and integration tests for PACT (Prefix-Causal Adaptive Cross-Family Test-Time Scaling)."""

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
from ricl_experiment.pact import (
    STEP_FEATURE_NAMES,
    STEP_FEATURE_NAMES_NO_LENGTH,
    PactRoutingConfig,
    StreamingLogitZAligner,
    TierConditionedPlattCalibrator,
    TriViewHybridVerifier,
    TriViewVerifierConfig,
    analyze_early_stop_mechanism,
    apply_isotonic_calibrator,
    apply_platt_calibrator,
    apply_tier_conditioned_platt,
    compute_cost_at_matched_risk,
    compute_eaurc,
    compute_ece_and_brier,
    compute_false_consensus_early_stop_metrics,
    compute_optimal_aurc,
    compute_risk_at_coverage,
    compute_tie_averaged_aurc,
    compute_tpcs_support,
    evaluate_exploratory_cross_dist_transfer,
    evaluate_faithful_cisc,
    evaluate_llm_jury,
    evaluate_modelswitch,
    evaluate_per_draw_split_conformal_risk_control,
    evaluate_split_conformal_risk_control,
    evaluate_target_local_verifier_choice,
    extract_step_features_no_length,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
    fit_tier_conditioned_platt,
    paired_cluster_bootstrap_selective,
    route_2x2_ablation,
    route_prefix_causal,
)
from ricl_experiment.wodag_v2 import RoutingConfig, route_hetero_problem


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


def test_pact_matches_legacy_default_routing_100pct() -> None:
    """Default PACT route_prefix_causal must match legacy route_hetero_problem bit-for-bit."""
    rng = random.Random(2026)
    pact_cfg = PactRoutingConfig()
    old_cfg = RoutingConfig()

    for pidx in range(25):
        fam_a = []
        fam_b = []
        scores: dict[str, float] = {}
        for i in range(4):
            tr_a = _make_trace(
                f"p{pidx}",
                i,
                rng.choice(["42", "99", r"\frac{84}{2}", None]),
                False,
                trunc=(i == 3 and pidx % 3 == 0),
                skip=(i == 3 and pidx % 3 == 0),
                tok=rng.randint(200, 15000),
                cohort="A",
            )
            tr_a["correct"] = tr_a["extracted_answer"] in ("42", r"\frac{84}{2}")
            fam_a.append(tr_a)
            scores[tr_a["trace_key"]] = rng.random()

            tr_b = _make_trace(
                f"p{pidx}",
                i,
                rng.choice(["42", "7", None]),
                False,
                trunc=(i == 2 and pidx % 4 == 0),
                skip=(i == 2 and pidx % 4 == 0),
                tok=rng.randint(200, 15000),
                cohort="B",
            )
            tr_b["correct"] = tr_b["extracted_answer"] == "42"
            fam_b.append(tr_b)
            scores[tr_b["trace_key"]] = rng.random()

        sfn = lambda t, _s=scores: _s[t["trace_key"]]
        rp = route_prefix_causal(fam_a, fam_b, sfn, pact_cfg)
        ro = route_hetero_problem(fam_a, fam_b, sfn, old_cfg)

        assert rp.selected_answer == ro.selected_answer
        assert rp.has_answer == ro.has_answer
        assert rp.correct == ro.correct
        assert rp.exit_tier == ro.exit_tier
        assert rp.k_used == ro.k_used
        assert rp.total_tokens == ro.total_tokens
        assert rp.confidence == pytest.approx(ro.confidence, abs=1e-12)


def test_pact_causal_prefix_invariance() -> None:
    """Mutating unobserved tail traces must not alter Tier 1/2 decisions or outputs."""
    cfg = PactRoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3)
    scores: dict[str, float] = {}
    a_base = [
        _make_trace("c1", 0, "42", True, tok=120, cohort="A", canonical_answer="POISON"),
        _make_trace("c1", 1, "10", False, tok=900, cohort="A"),
        _make_trace("c1", 2, "10", False, tok=900, cohort="A"),
        _make_trace("c1", 3, "10", False, tok=900, cohort="A"),
    ]
    b_base = [
        _make_trace("c1", 0, r"\frac{84}{2}", True, tok=150, cohort="B", canonical_answer="POISON2"),
        _make_trace("c1", 1, "20", False, tok=900, cohort="B"),
        _make_trace("c1", 2, None, False, trunc=True, skip=True, tok=32000, cohort="B"),
        _make_trace("c1", 3, "30", False, tok=900, cohort="B"),
    ]
    for t in a_base + b_base:
        scores[t["trace_key"]] = 0.85 if t["sample_idx"] == 0 else 0.10

    base_res = route_prefix_causal(a_base, b_base, lambda t: scores[t["trace_key"]], cfg)
    assert base_res.exit_tier == 1 and base_res.k_used == 2

    rng = random.Random(7)
    for _ in range(8):
        a_mut = [dict(a_base[0])] + [
            _make_trace("c1", i, rng.choice(["-1", "42", None]), False, tok=rng.randint(10, 9999), cohort="A")
            for i in range(1, 4)
        ]
        b_mut = [dict(b_base[0])] + [
            _make_trace("c1", i, rng.choice(["-2", "42", None]), False, trunc=(i == 3), skip=(i == 3), tok=rng.randint(10, 9999), cohort="B")
            for i in range(1, 4)
        ]
        for t in a_mut + b_mut:
            if t["sample_idx"] > 0:
                scores[t["trace_key"]] = rng.random()
        mut_res = route_prefix_causal(a_mut, b_mut, lambda t: scores[t["trace_key"]], cfg)
        assert mut_res == base_res


def test_tpcs_orthogonal_truncation_variants() -> None:
    """Orthogonal TPCS variants must cleanly separate filtering, 1/K denominator, and verifier weighting."""
    pool = [
        _make_trace("t1", 0, "42", True, trunc=False),
        _make_trace("t1", 1, "42", True, trunc=False),
        _make_trace("t1", 2, "99", False, trunc=True),   # truncated with noisy fallback answer
        _make_trace("t1", 3, "99", False, trunc=True),   # truncated with noisy fallback answer
    ]
    weights = [0.80, 0.80, 0.90, 0.90]

    r_a0, s_a0 = compute_tpcs_support(pool, weights, variant="no_filter_no_penalty")
    r_a1, s_a1 = compute_tpcs_support(pool, weights, variant="filter_only_kvalid")
    r_a2, s_a2 = compute_tpcs_support(pool, weights, variant="filter_unweighted_k")
    r_a3, s_a3 = compute_tpcs_support(pool, weights, variant="full_tpcs")

    # A0 retains truncated "99" traces (sum 1.80 > 1.60), picking the wrong answer!
    assert r_a0["majority_answer"] == "99" and not r_a0["majority_correct"]
    assert s_a0 == pytest.approx(1.80 / 4.0)

    # A1 filters truncated traces so "42" wins, but divides by K_valid=2 -> inflated support 0.80 (no truncation penalty)
    assert r_a1["majority_answer"] == "42" and r_a1["majority_correct"]
    assert s_a1 == pytest.approx(0.80)

    # A2 filters and divides by K=4, ignoring verifier weights -> 2/4 = 0.50
    assert r_a2["majority_answer"] == "42" and s_a2 == pytest.approx(0.50)

    # A3 (full TPCS) filters, weights by verifier, and penalizes by 1/K=4 -> 1.60/4 = 0.40
    assert r_a3["majority_answer"] == "42" and r_a3["majority_correct"]
    assert s_a3 == pytest.approx(0.40)


def test_selective_metrics_and_monotonic_posthoc_calibration() -> None:
    """Monotonic positive-slope Platt and PAVA Isotonic calibration must preserve AURC/E-AURC/Risk@Cov."""
    rng = np.random.default_rng(123)
    raw_scores = np.linspace(0.1, 0.9, 60)
    # Deliberately miscalibrated probabilities (over/under-confident scale) while preserving ranking correlation
    probs_true = 1.0 / (1.0 + np.exp(-(6.0 * (raw_scores - 0.35))))
    labels = [int(rng.random() < p) for p in probs_true]

    items_raw = [
        TrustworthyItem(f"p{i}", f"g{i}", "pact", True, bool(lbl), float(sc), 1000)
        for i, (sc, lbl) in enumerate(zip(raw_scores, labels))
    ]
    platt = fit_platt_calibrator(raw_scores, labels)
    assert platt.slope > 0.0
    platt_scores = apply_platt_calibrator(raw_scores, platt)
    items_platt = [
        TrustworthyItem(f"p{i}", f"g{i}", "pact_platt", True, bool(lbl), float(sc), 1000)
        for i, (sc, lbl) in enumerate(zip(platt_scores, labels))
    ]

    iso = fit_isotonic_calibrator(raw_scores, labels)
    iso_scores = apply_isotonic_calibrator(raw_scores, iso)
    items_iso = [
        TrustworthyItem(f"p{i}", f"g{i}", "pact_iso", True, bool(lbl), float(sc), 1000)
        for i, (sc, lbl) in enumerate(zip(iso_scores, labels))
    ]

    aurc_raw = compute_tie_averaged_aurc(items_raw)
    aurc_platt = compute_tie_averaged_aurc(items_platt)
    aurc_iso = compute_tie_averaged_aurc(items_iso)
    assert abs(aurc_platt - aurc_raw) < 1e-12
    assert abs(aurc_iso - aurc_raw) < 1e-12

    eaurc_raw = compute_eaurc(items_raw)
    assert abs(eaurc_raw - (aurc_raw - compute_optimal_aurc(items_raw))) < 1e-12

    rc_raw = compute_risk_at_coverage(items_raw, coverages=(0.50, 0.80, 1.00))
    rc_platt = compute_risk_at_coverage(items_platt, coverages=(0.50, 0.80, 1.00))
    assert rc_raw["0.80"] == pytest.approx(rc_platt["0.80"], abs=1e-12)
    assert rc_raw["1.00"] == pytest.approx(1.0 - sum(labels) / len(labels), abs=1e-12)

    ece_raw = compute_ece_and_brier(raw_scores, labels)["ece"]
    ece_platt = compute_ece_and_brier(platt_scores, labels)["ece"]
    assert ece_platt <= ece_raw

    boot = paired_cluster_bootstrap_selective(
        items_raw, items_platt, n_problems=len(items_raw), n_draws=1, coverages=(0.80,), n_boot=50, seed=42
    )
    assert boot["aurc"]["diff_B_minus_A"] == pytest.approx(0.0, abs=1e-12)
    assert boot["eaurc"]["diff_B_minus_A"] == pytest.approx(0.0, abs=1e-12)


def test_triview_verifier_and_no_length_features() -> None:
    """TriViewHybridVerifier aliases and 14-d no-length features work cleanly."""
    assert len(STEP_FEATURE_NAMES) == 16
    assert len(STEP_FEATURE_NAMES_NO_LENGTH) == 14
    traces = [_make_trace("p1", 0, "42", True)]
    scores = {
        "fam|p1|0": {"prm_last": 0.9, "prm_min": 0.8, "prm_geo": 0.85, "prm_mean": 0.87, "prm_prod": 0.72, "step_scores": [0.8, 0.9], "n_steps": 2, "n_tokens": 500}
    }
    f14 = extract_step_features_no_length(traces, scores)
    assert f14.matrix.shape == (1, 14)

    v_tri = TriViewHybridVerifier(TriViewVerifierConfig(mode="tri_view_equal"))
    v_dual = TriViewHybridVerifier(TriViewVerifierConfig(mode="dual_zs_adapt"))
    assert v_tri.combine_scores(p_zs=0.6, p_stat=0.3, p_adapt=0.9) == pytest.approx(0.6)
    assert v_dual.combine_scores(p_zs=0.6, p_stat=0.3, p_adapt=0.9) == pytest.approx(0.75)


def test_wp5_baselines_smoke() -> None:
    """Smoke tests for faithful CISC, LLM-as-a-Jury, Target-Local Verifier Choice, and Split-Conformal."""
    fam_a = [_make_trace("p1", 0, "42", True, cohort="A"), _make_trace("p1", 1, "10", False, cohort="A")]
    fam_b = [_make_trace("p1", 0, "42", True, cohort="B"), _make_trace("p1", 1, "42", True, cohort="B")]
    fam_c = [_make_trace("p1", 0, "99", False, cohort="C"), _make_trace("p1", 1, "99", False, cohort="C")]

    cisc_res = evaluate_faithful_cisc(fam_a + fam_b, [90.0, 20.0, 95.0, 80.0], temp=0.5)
    assert cisc_res["correct"] and cisc_res["selected_answer"] == "42"

    jury_res = evaluate_llm_jury([fam_a, fam_b, fam_c], mode="equal_family")
    assert jury_res["correct"] and jury_res["k_used"] == 6

    vmaps = {
        "v1": {t["trace_key"]: (0.9 if t["correct"] else 0.1) for t in fam_a + fam_b},
        "v2": {t["trace_key"]: (0.1 if t["correct"] else 0.9) for t in fam_a + fam_b},
    }
    tl_oracle = evaluate_target_local_verifier_choice(fam_a + fam_b, vmaps, selector="oracle_per_problem")
    assert tl_oracle["correct"] and tl_oracle["selected_verifier"] == "v1"

    dev = [TrustworthyItem(f"d{i}", f"gd{i}", "m", True, i < 19, 0.9 if i < 18 else 0.2, 100) for i in range(20)]
    test = [TrustworthyItem(f"t{i}", f"gt{i}", "m", True, i < 18, 0.9 if i < 17 else 0.2, 100) for i in range(20)]
    sc_rows = evaluate_split_conformal_risk_control(dev, test, target_risks=(0.10, 0.20), delta=0.10)
    assert len(sc_rows) == 2


def test_wp6_per_draw_ltt_prevents_pseudoreplication() -> None:
    """Per-draw LTT must calibrate strictly on N_cal_groups per draw, never pooling correlated draws."""
    n_probs = 40
    n_draws = 5
    pooled = [
        TrustworthyItem(f"p{i}", f"g{i}", "m", True, i < 38, 0.95 if i < 36 else 0.2, 100)
        for _ in range(n_draws)
        for i in range(n_probs)
    ]
    rows = evaluate_per_draw_split_conformal_risk_control(
        pooled, n_problems=n_probs, n_draws=n_draws, target_risks=(0.10, 0.15), delta=0.10
    )
    assert len(rows) == 2
    assert rows[0]["n_cal_groups"] == 20
    assert rows[0]["n_eval_groups"] == 20
    assert rows[0]["n_draws"] == n_draws

    exp_rows = evaluate_exploratory_cross_dist_transfer(
        pooled, pooled, n_dev=n_probs, n_test=n_probs, n_draws=n_draws, target_risks=(0.10,), delta=0.10
    )
    assert exp_rows[0]["n_cal_groups"] == n_probs


def test_wp7_modelswitch_and_cost_at_matched_risk() -> None:
    """ModelSwitch early-exits on high primary consistency and switches otherwise; cost-at-risk picks min cost."""
    # M1 agrees on wrong answer "10" (false consensus), M2 has right answer "42"
    m1_fc = [_make_trace("p1", 0, "10", False, tok=100, cohort="M1"), _make_trace("p1", 1, "10", False, tok=100, cohort="M1")]
    m2_ok = [_make_trace("p1", i, "42", True, tok=150, cohort="M2") for i in range(4)]

    ms_es = evaluate_modelswitch(m1_fc, m2_ok, consistency_threshold=0.75, k_first=2, k_second=4, order="a_then_b")
    assert ms_es["early_stopped"] and ms_es["false_consensus_early_stop"] and ms_es["k_used"] == 2

    # When M1 disagrees (consistency=0.5 < 0.75), ModelSwitch switches to M2
    m1_split = [_make_trace("p2", 0, "10", False, tok=100, cohort="M1"), _make_trace("p2", 1, "20", False, tok=100, cohort="M1")]
    ms_sw = evaluate_modelswitch(m1_split, m2_ok, consistency_threshold=0.75, k_first=2, k_second=4, order="a_then_b")
    assert (not ms_sw["early_stopped"]) and ms_sw["correct"] and ms_sw["k_used"] == 6

    fc_m = compute_false_consensus_early_stop_metrics(
        [
            TrustworthyItem("p1", "g1", "ms", ms_es["has_answer"], ms_es["correct"], ms_es["confidence"], ms_es["total_tokens"]),
            TrustworthyItem("p2", "g2", "ms", ms_sw["has_answer"], ms_sw["correct"], ms_sw["confidence"], ms_sw["total_tokens"]),
        ],
        [ms_es["early_stopped"], ms_sw["early_stopped"]],
    )
    assert fc_m["early_stop_rate"] == pytest.approx(0.5)
    assert fc_m["fc_esr"] == pytest.approx(0.5)

    cost_tbl = compute_cost_at_matched_risk(
        [
            {"family": "ModelSwitch", "config": "g=1.0", "avg_tok": 50000, "acc": 0.94, "eaurc": 0.012, "risk_at_coverage": {"0.80": 0.015}},
            {"family": "PACT", "config": "t=0.5", "avg_tok": 41000, "acc": 0.95, "eaurc": 0.004, "risk_at_coverage": {"0.80": 0.005}},
        ],
        coverage_key="0.80",
        risk_targets=(0.01, 0.02),
    )
    assert not cost_tbl["0.010"]["ModelSwitch"]["feasible"]
    assert cost_tbl["0.010"]["PACT"]["feasible"] and cost_tbl["0.010"]["PACT"]["min_avg_tok"] == 41000.0


def test_wp8_2x2_ablation_and_tier_conditioned_platt() -> None:
    """2x2 ablation separates gating vs weighted selection; TierConditionedPlatt aligns per-tier probabilities."""
    # Tier 1 agrees on wrong "10" with low verifier score 0.15; remaining traces have right "42" with score 0.90
    fam_a = [_make_trace("p1", 0, "10", False, tok=100, cohort="A")] + [_make_trace("p1", i, "42", True, tok=100, cohort="A") for i in range(1, 4)]
    fam_b = [_make_trace("p1", 0, "10", False, tok=100, cohort="B")] + [_make_trace("p1", i, "42", True, tok=100, cohort="B") for i in range(1, 4)]
    sfn = lambda t: 0.90 if t["correct"] else 0.15

    r_a = route_2x2_ablation(fam_a, fam_b, sfn, use_verifier_gate=False, use_verifier_vote=False)
    r_c = route_2x2_ablation(fam_a, fam_b, sfn, use_verifier_gate=True, use_verifier_vote=False)
    r_d = route_2x2_ablation(fam_a, fam_b, sfn, use_verifier_gate=True, use_verifier_vote=True)
    assert r_a.exit_tier == 1 and not r_a.correct
    assert r_c.exit_tier == 3 and r_c.correct
    assert r_d.exit_tier == 3 and r_d.correct and r_d.confidence > 0.5

    scores = [0.2, 0.4, 0.8, 0.9] * 10
    labels = [0, 0, 1, 1] * 10
    tiers = [1, 3, 1, 3] * 10
    tc = fit_tier_conditioned_platt(scores, labels, tiers, min_samples_per_tier=5)
    assert isinstance(tc, TierConditionedPlattCalibrator)
    preds = apply_tier_conditioned_platt(scores, tiers, tc)
    assert len(preds) == len(scores) and all(0.0 < p < 1.0 for p in preds)


def test_analyze_early_stop_mechanism_three_way_and_token_conservation() -> None:
    """analyze_early_stop_mechanism must cleanly separate selection/recoverable/unrecoverable errors and conserve extra tokens."""
    records = [
        # 1. Selection error: intercepted and flipped (+400 tok -> productive recovery)
        {
            "ungated_early_stopped": True, "ungated_correct": False, "ungated_exit_tier": 2, "ungated_k_used": 4, "ungated_tokens": 400,
            "gated_early_stopped": False, "gated_correct": True, "gated_exit_tier": 3, "gated_k_used": 8, "gated_tokens": 800,
            "prefix_has_valid_correct": True, "full_has_valid_correct": True,
        },
        # 2. Recoverable error: intercepted and flipped (+600 tok -> productive recovery)
        {
            "ungated_early_stopped": True, "ungated_correct": False, "ungated_exit_tier": 1, "ungated_k_used": 2, "ungated_tokens": 200,
            "gated_early_stopped": False, "gated_correct": True, "gated_exit_tier": 3, "gated_k_used": 8, "gated_tokens": 800,
            "prefix_has_valid_correct": False, "full_has_valid_correct": True,
        },
        # 3. Recoverable error: intercepted but still wrong (+600 tok -> failed recoverable)
        {
            "ungated_early_stopped": True, "ungated_correct": False, "ungated_exit_tier": 1, "ungated_k_used": 2, "ungated_tokens": 200,
            "gated_early_stopped": False, "gated_correct": False, "gated_exit_tier": 3, "gated_k_used": 8, "gated_tokens": 800,
            "prefix_has_valid_correct": False, "full_has_valid_correct": True,
        },
        # 4. Unrecoverable error: intercepted, all-8 wrong (+600 tok -> unrecoverable waste)
        {
            "ungated_early_stopped": True, "ungated_correct": False, "ungated_exit_tier": 1, "ungated_k_used": 2, "ungated_tokens": 200,
            "gated_early_stopped": False, "gated_correct": False, "gated_exit_tier": 3, "gated_k_used": 8, "gated_tokens": 800,
            "prefix_has_valid_correct": False, "full_has_valid_correct": False,
        },
        # 5. True consensus spared (+0 tok)
        {
            "ungated_early_stopped": True, "ungated_correct": True, "ungated_exit_tier": 1, "ungated_k_used": 2, "ungated_tokens": 200,
            "gated_early_stopped": True, "gated_correct": True, "gated_exit_tier": 1, "gated_k_used": 2, "gated_tokens": 200,
            "prefix_has_valid_correct": True, "full_has_valid_correct": True,
        },
        # 6. True consensus falsely intercepted and harmed (+600 tok -> tc overhead)
        {
            "ungated_early_stopped": True, "ungated_correct": True, "ungated_exit_tier": 1, "ungated_k_used": 2, "ungated_tokens": 200,
            "gated_early_stopped": False, "gated_correct": False, "gated_exit_tier": 3, "gated_k_used": 8, "gated_tokens": 800,
            "prefix_has_valid_correct": True, "full_has_valid_correct": True,
        },
    ]
    res = analyze_early_stop_mechanism(records)
    assert res["fc_counts"]["total_fc"] == 4
    assert res["fc_counts"]["selection_error"] == 1
    assert res["fc_counts"]["recoverable_error"] == 2
    assert res["fc_counts"]["unrecoverable_error"] == 1
    assert res["fc_counts"]["true_consensus"] == 2
    assert res["interception_and_recovery"]["recoverable_interception_rate"] == pytest.approx(1.0)
    assert res["interception_and_recovery"]["recoverable_flip_given_intercepted"] == pytest.approx(0.5)
    assert res["true_consensus_cost"]["false_interception_rate"] == pytest.approx(0.5)
    assert res["true_consensus_cost"]["harm_count"] == 1

    cons = res["extra_token_conservation"]
    assert cons["total_extra_tok"] == 2800
    share_sum = (
        cons["share_productive_recovery"]
        + cons["share_failed_recoverable_or_sel"]
        + cons["share_unrecoverable_waste"]
        + cons["share_true_consensus_overhead"]
    )
    assert share_sum == pytest.approx(1.0, abs=1e-4)


def test_modelswitch_weighted_voting_and_verifier_gate() -> None:
    """ModelSwitch W_alpha*W_beta breaks ties toward stronger model; verifier_gate_tau blocks low-score false consensus."""
    # Stage 1 (M1): unanimous on wrong "10" (low verifier score 0.15)
    m1 = [_make_trace("p1", 0, "10", False, tok=100, cohort="M1"), _make_trace("p1", 1, "10", False, tok=100, cohort="M1")]
    # Stage 2 (M2): unanimous on right "42" (high verifier score 0.90)
    m2 = [_make_trace("p1", i, "42", True, tok=150, cohort="M2") for i in range(2)]
    sfn = lambda t: 0.90 if t["correct"] else 0.15

    # Without gate -> early stops on wrong "10"
    res_nogate = evaluate_modelswitch(m1, m2, consistency_threshold=1.0, k_first=2, k_second=2)
    assert res_nogate["early_stopped"] and not res_nogate["correct"]

    # With verifier_gate_tau=0.5 -> intercepts M1 false consensus, switches to M2, wins on 42
    res_gated = evaluate_modelswitch(m1, m2, consistency_threshold=1.0, k_first=2, k_second=2, score_fn=sfn, verifier_gate_tau=0.50)
    assert (not res_gated["early_stopped"]) and res_gated["correct"] and res_gated["stage_sizes"] == (2, 2)

    # Weighted ModelSwitch aggregation breaks split tie (2 vs 2) toward higher W_beta * W_alpha
    m1_split = [_make_trace("p2", 0, "10", False, tok=100, cohort="M1"), _make_trace("p2", 1, "20", False, tok=100, cohort="M1")]
    m2_right = [_make_trace("p2", 0, "42", True, tok=150, cohort="M2"), _make_trace("p2", 1, "42", True, tok=150, cohort="M2")]
    res_w = evaluate_modelswitch(
        m1_split, m2_right, consistency_threshold=1.0, k_first=2, k_second=2, aggregation="weighted_ms", external_weights=(0.6, 0.9)
    )
    assert (not res_w["early_stopped"]) and res_w["selected_answer"] == "42" and res_w["correct"]


def test_cost_at_matched_risk_custom_cost_key() -> None:
    """compute_cost_at_matched_risk must support custom E2E cost keys and skip None entries cleanly."""
    rows = [
        {"family": "A", "config": "a1", "avg_tok": 40000, "e2e_cost_usd_per_1k": None, "acc": 0.95, "eaurc": 0.01, "risk_at_coverage": {"0.80": 0.008}},
        {"family": "A", "config": "a2", "avg_tok": 45000, "e2e_cost_usd_per_1k": 24.5, "acc": 0.95, "eaurc": 0.005, "risk_at_coverage": {"0.80": 0.009}},
        {"family": "B", "config": "b1", "avg_tok": 42000, "e2e_cost_usd_per_1k": 21.0, "acc": 0.95, "eaurc": 0.004, "risk_at_coverage": {"0.80": 0.008}},
    ]
    tbl = compute_cost_at_matched_risk(rows, risk_targets=(0.01,), cost_key="e2e_cost_usd_per_1k")
    assert tbl["0.010"]["A"]["feasible"] and tbl["0.010"]["A"]["min_cost"] == pytest.approx(24.5) and tbl["0.010"]["A"]["config"] == "a2"
    assert tbl["0.010"]["B"]["feasible"] and tbl["0.010"]["B"]["min_cost"] == pytest.approx(21.0)


def test_pact_tristate_backwards_compat() -> None:
    """Default PactRoutingConfig with None abort thresholds matches baseline routing and reports accept_t1/accept_t2/full_t3."""
    sfn = lambda t: 0.90 if t["correct"] else 0.20

    # Tier 1 accept
    a1 = [_make_trace("p1", i, "42", True, tok=100, cohort="A") for i in range(4)]
    b1 = [_make_trace("p1", i, "42", True, tok=100, cohort="B") for i in range(4)]
    r1 = route_prefix_causal(a1, b1, sfn, PactRoutingConfig())
    assert r1.exit_tier == 1 and r1.exit_state == "accept_t1" and r1.k_used == 2

    # Tier 2 accept (disagree at t1, 3 votes at t2)
    a2 = [_make_trace("p2", 0, "10", False, tok=100, cohort="A")] + [_make_trace("p2", i, "42", True, tok=100, cohort="A") for i in range(1, 4)]
    b2 = [_make_trace("p2", i, "42", True, tok=100, cohort="B") for i in range(4)]
    r2 = route_prefix_causal(a2, b2, sfn, PactRoutingConfig())
    assert r2.exit_tier == 2 and r2.exit_state == "accept_t2" and r2.k_used == 4 and r2.correct

    # Tier 3 full
    a3 = [_make_trace("p3", i, str(10 + i), False, tok=100, cohort="A") for i in range(4)]
    b3 = [_make_trace("p3", i, "42", True, tok=100, cohort="B") for i in range(4)]
    r3 = route_prefix_causal(a3, b3, sfn, PactRoutingConfig())
    assert r3.exit_tier == 3 and r3.exit_state == "full_t3" and r3.k_used == 8


def test_pact_tristate_stoploss_and_prefix_invariance() -> None:
    """Tri-State stop-loss halts escalation at K=2 or K=4 on low-score hopeless pools and is strictly prefix-causal."""
    scores = {
        "A|p1|0": 0.15, "B|p1|0": 0.20,
        "A|p1|1": 0.85, "B|p1|1": 0.85,
        "A|p1|2": 0.90, "A|p1|3": 0.90, "B|p1|2": 0.90, "B|p1|3": 0.90,
    }
    a1 = [_make_trace("p1", 0, "10", False, tok=100, cohort="A")] + [_make_trace("p1", i, "42", True, tok=100, cohort="A") for i in range(1, 4)]
    b1 = [_make_trace("p1", 0, "20", False, tok=100, cohort="B")] + [_make_trace("p1", i, "42", True, tok=100, cohort="B") for i in range(1, 4)]
    a1_mut = [_make_trace("p1", 0, "10", False, tok=100, cohort="A")] + [_make_trace("p1", i, "99", False, tok=500, cohort="A") for i in range(1, 4)]
    b1_mut = [_make_trace("p1", 0, "20", False, tok=100, cohort="B")] + [_make_trace("p1", i, "88", False, tok=500, cohort="B") for i in range(1, 4)]
    sfn = lambda t: scores[t["trace_key"]]

    cfg_t1 = PactRoutingConfig(tier1_abort_tau=0.25, tier2_abort_tau=0.35)
    r_ab1 = route_prefix_causal(a1, b1, sfn, cfg_t1)
    r_ab1_mut = route_prefix_causal(a1_mut, b1_mut, sfn, cfg_t1)
    assert r_ab1.exit_tier == 1 and r_ab1.exit_state == "stoploss_t1" and r_ab1.has_answer is True and r_ab1.k_used == 2
    assert r_ab1 == r_ab1_mut

    # Tier 1 passes (max=0.45 > 0.25), Tier 2 low scores (max <= 0.35) -> stoploss_t2
    scores_t2 = {
        "A|p2|0": 0.45, "B|p2|0": 0.25, "A|p2|1": 0.30, "B|p2|1": 0.35,
        "A|p2|2": 0.95, "A|p2|3": 0.95, "B|p2|2": 0.95, "B|p2|3": 0.95,
    }
    a2 = [_make_trace("p2", i, str(10 + i), False, tok=100, cohort="A") for i in range(4)]
    b2 = [_make_trace("p2", i, str(20 + i), False, tok=100, cohort="B") for i in range(4)]
    a2_mut = a2[:2] + [_make_trace("p2", i, "77", True, tok=900, cohort="A") for i in range(2, 4)]
    b2_mut = b2[:2] + [_make_trace("p2", i, "77", True, tok=900, cohort="B") for i in range(2, 4)]
    cfg_t2 = PactRoutingConfig(tier2_abort_tau=0.45)
    r_ab2 = route_prefix_causal(a2, b2, lambda t: scores_t2[t["trace_key"]], cfg_t2)
    r_ab2_mut = route_prefix_causal(a2_mut, b2_mut, lambda t: scores_t2[t["trace_key"]], cfg_t2)
    assert r_ab2.exit_tier == 2 and r_ab2.exit_state == "stoploss_t2" and r_ab2.has_answer is True and r_ab2.k_used == 4
    assert r_ab2 == r_ab2_mut


def test_streaming_logitz_causal_invariance_and_downward_guard() -> None:
    """StreamingLogitZAligner must observe only generated traces and respect downward_only guard."""
    base_cfg = PactRoutingConfig(tier1_tau=0.50, tier2_tau=0.50, tier2_abort_tau=0.50)

    def _build_stream(poison_tail: bool) -> tuple[list[tuple[list[dict], list[dict]]], dict[str, float]]:
        stream = []
        scores: dict[str, float] = {}
        for idx in range(25):
            pid = f"s{idx}"
            if idx < 24:
                # Tier 1 accepts (agree at idx=0 with high score 0.85 >= 0.50) -> k_used = 2
                fam_a = [_make_trace(pid, 0, "42", True, cohort="A")] + [
                    _make_trace(pid, j, "99", False, cohort="A") for j in range(1, 4)
                ]
                fam_b = [_make_trace(pid, 0, "42", True, cohort="B")] + [
                    _make_trace(pid, j, "99", False, cohort="B") for j in range(1, 4)
                ]
                for t in fam_a + fam_b:
                    if t["sample_idx"] == 0:
                        scores[t["trace_key"]] = 0.85
                    else:
                        scores[t["trace_key"]] = 0.01 if poison_tail else 0.70
            else:
                # Target test problem on index 24 (disagree at t1, test adapted tier2 threshold)
                fam_a = [_make_trace(pid, j, "42", True, cohort="A") for j in range(4)]
                fam_b = [_make_trace(pid, 0, "10", False, cohort="B")] + [
                    _make_trace(pid, j, "42", True, cohort="B") for j in range(1, 4)
                ]
                for t in fam_a + fam_b:
                    scores[t["trace_key"]] = 0.75
            stream.append((fam_a, fam_b))
        return stream, scores

    s_clean, sc_clean = _build_stream(poison_tail=False)
    s_poison, sc_poison = _build_stream(poison_tail=True)

    al_clean = StreamingLogitZAligner(mu_src=1.5, sd_src=1.0, warmup_traces=20, downward_only=False)
    al_poison = StreamingLogitZAligner(mu_src=1.5, sd_src=1.0, warmup_traces=20, downward_only=False)

    res_clean = []
    res_poison = []
    tot_k_clean = 0
    for (a1, b1), (a2, b2) in zip(s_clean, s_poison):
        r1, cfg1, _ = al_clean.route_problem(a1, b1, lambda t, _s=sc_clean: _s[t["trace_key"]], base_cfg)
        r2, cfg2, _ = al_poison.route_problem(a2, b2, lambda t, _s=sc_poison: _s[t["trace_key"]], base_cfg)
        res_clean.append((r1, cfg1))
        res_poison.append((r2, cfg2))
        tot_k_clean += r1.k_used

    assert res_clean == res_poison
    assert al_clean.n_observed_traces == tot_k_clean
    assert al_clean.n_observed_traces == 24 * 2 + res_clean[-1][0].k_used

    # Check downward_only=True guard:
    # 1) High-score stream (mu_cur > mu_src) -> config remains strictly unchanged
    al_high = StreamingLogitZAligner(mu_src=1.0, sd_src=1.0, warmup_traces=10, downward_only=True)
    high_traces = [_make_trace("hi", i, "42", True) for i in range(12)]
    al_high.observe_used_traces(high_traces, lambda _t: 0.90)  # logit(0.9) ~ 2.197 > 1.0
    assert al_high.adapt_config(base_cfg) == base_cfg

    # 2) Low-score stream (mu_cur < mu_src) -> thresholds adapt downward
    al_low = StreamingLogitZAligner(mu_src=1.5, sd_src=1.0, warmup_traces=10, downward_only=True)
    low_traces = [_make_trace("lo", i, "42", True) for i in range(12)]
    al_low.observe_used_traces(low_traces, lambda _t: 0.30)  # logit(0.3) ~ -0.847 < 1.5
    adapted_low = al_low.adapt_config(base_cfg)
    assert adapted_low.tier1_tau < base_cfg.tier1_tau
    assert adapted_low.tier2_abort_tau is not None and adapted_low.tier2_abort_tau < base_cfg.tier2_abort_tau


def test_monotone_upper_concave_hull_invariants() -> None:
    """Upper concave hull must keep concave vertices, pop dominated convex vertices, and dominate all input points."""
    from scripts.run_pact_p0_frontier import _interpolate_isocost_ref, _matched_cov_tok_diff, _monotone_upper_concave_hull

    # Concave interior point (4, 0.8) lies strictly above chord (2, 0.2)-(8, 0.9) and MUST be retained
    hull_conc = _monotone_upper_concave_hull([("K2", 2.0, 0.2), ("K4", 4.0, 0.8), ("K8", 8.0, 0.9)], include_zero_abstain=False)
    assert [nm for nm, _, _ in hull_conc] == ["K2", "K4", "K8"]
    _, _, _, cov_at_4 = _interpolate_isocost_ref(4.0, hull_conc)
    assert cov_at_4 == pytest.approx(0.8, abs=1e-12)

    # Convex interior point (4, 0.3) lies strictly below chord (2, 0.2)-(8, 0.9) and MUST be popped
    hull_conv = _monotone_upper_concave_hull([("K2", 2.0, 0.2), ("K4", 4.0, 0.3), ("K8", 8.0, 0.9)], include_zero_abstain=False)
    assert [nm for nm, _, _ in hull_conv] == ["K2", "K8"]
    _, _, _, cov_interp_4 = _interpolate_isocost_ref(4.0, hull_conv)
    assert cov_interp_4 == pytest.approx(0.2 + (2.0 / 6.0) * 0.7, abs=1e-12)

    # Free abstention anchor (0, 0) must dominate a zero-coverage K2 when K4 > 0
    hull_zero = _monotone_upper_concave_hull([("K2", 30.0, 0.0), ("K4", 60.0, 0.5), ("K8", 120.0, 0.7)], include_zero_abstain=True)
    assert [nm for nm, _, _ in hull_zero] == ["ABSTAIN_0", "K4", "K8"]
    _, _, _, cov_at_30 = _interpolate_isocost_ref(30.0, hull_zero)
    assert cov_at_30 == pytest.approx(0.25, abs=1e-12)

    # Matched-coverage token saving helper
    mc = _matched_cov_tok_diff(0.6, hull_zero, target_tok=72.0)
    assert mc["reachable"] and not mc["exceeds_max_hull_cov"]
    assert mc["risc_tok_at_cov"] == pytest.approx(90.0, abs=1e-6)
    assert mc["tok_saving_frac"] == pytest.approx(0.2, abs=1e-4)
    mc_hi = _matched_cov_tok_diff(0.75, hull_zero, target_tok=80.0)
    assert not mc_hi["reachable"] and mc_hi["exceeds_max_hull_cov"]

    # Randomized invariant audit (200 trials): every input point lies on/below hull and slopes are non-increasing
    rng = random.Random(202612)
    for _ in range(200):
        pts = [(f"P{i}", rng.uniform(1.0, 100.0), rng.uniform(0.0, 1.0)) for i in range(6)]
        for inc_zero in (False, True):
            h = _monotone_upper_concave_hull(pts, include_zero_abstain=inc_zero)
            # Check strict monotonicity in cost and non-decreasing coverage
            for j in range(len(h) - 1):
                assert h[j + 1][1] > h[j][1] + 1e-12
                assert h[j + 1][2] >= h[j][2] - 1e-12
            # Check concave non-increasing slopes
            slopes = [(h[j + 1][2] - h[j][2]) / (h[j + 1][1] - h[j][1]) for j in range(len(h) - 1)]
            for j in range(len(slopes) - 1):
                assert slopes[j] >= slopes[j + 1] - 1e-10
            # Check upper-envelope domination over every input point
            for _, cx, cy in pts:
                _, _, _, hy = _interpolate_isocost_ref(cx, h)
                assert hy >= cy - 1e-10


def test_data_independent_fixed_grid_and_sequential_prefix_clustering() -> None:
    """LTT grid must be strictly independent of calibration data; sequential clustering must preserve prefix labels."""
    from ricl_experiment.pact import ensure_canonical_answers
    from scripts.run_pact_p0_frontier import _candidate_thresholds, _data_independent_fixed_grid

    g_std = _data_independent_fixed_grid(1.0, 40)
    g_m1 = _data_independent_fixed_grid(8.0 / 9.0, 40)
    assert len(g_std) == 40 and len(g_m1) == 40
    assert g_std[0] > 0.0 and g_std[-1] < 1.0
    assert g_m1[-1] < 8.0 / 9.0

    # Grid depends only on policy score_upper_bound, never on calibration scores
    pt_a = {"mode": "static", "score_upper_bound": 8.0 / 9.0, "conf": np.zeros((1, 5)), "has": np.ones((1, 5), dtype=bool)}
    pt_b = {"mode": "static", "score_upper_bound": 8.0 / 9.0, "conf": np.ones((1, 5)) * 0.77, "has": np.ones((1, 5), dtype=bool)}
    assert np.array_equal(_candidate_thresholds(pt_a, 0, slice(None)), _candidate_thresholds(pt_b, 0, slice(None)))

    # Strict arrival-order prefix nesting [a0, b0, a1, b1, a2, b2, a3, b3] preserves prefix clusters identically
    rng = random.Random(77)
    ans_pool = ["42", r"\frac{84}{2}", "42.0", "17", "17.000", r"\sqrt{4}", "2", "99", None]
    for _ in range(100):
        seq = [_make_trace("q", i, rng.choice(ans_pool), False) for i in range(8)]
        c2 = ensure_canonical_answers(seq[:2])
        c4 = ensure_canonical_answers(seq[:4])
        c6 = ensure_canonical_answers(seq[:6])
        c8 = ensure_canonical_answers(seq[:8])
        assert c4[:2] == c2
        assert c6[:4] == c4
        assert c8[:6] == c6


def test_split_fst_strict_no_peek_and_synthetic_fwer_control() -> None:
    """Split_FST_Fixed40 must not peek at test_pos for ordering and must control finite-sample FWER <= delta."""
    from scripts.run_pact_ab_refinement_suite import _calibrate_protocol, _split_pilot_test_indices

    rng = np.random.default_rng(2026)
    n_trials = 250
    n_cal = 120
    alpha = 0.15
    delta = 0.10
    # Construct synthetic problem where true selective risk at EVERY threshold is strictly > alpha (e.g. 0.22)
    # Under H0 (risk > alpha everywhere), FWER = P(any threshold selected) must be <= delta (up to MC noise).
    false_accept_trials = 0
    gids = [f"g{i}" for i in range(n_cal)]
    cal_pos = np.arange(n_cal, dtype=np.int64)
    pilot_test = _split_pilot_test_indices(gids, cal_pos, pilot_frac=0.25)
    assert len(set(pilot_test[0].tolist()) & set(pilot_test[1].tolist())) == 0

    for _ in range(n_trials):
        scores = rng.uniform(0.1, 0.99, size=(1, n_cal))
        # Constant true error rate 0.24 > alpha=0.15 independent of score -> every tau violates risk <= 0.15
        corr = rng.random(size=(1, n_cal)) >= 0.24
        pt = {
            "mode": "static",
            "score_upper_bound": 1.0,
            "has": np.ones((1, n_cal), dtype=bool),
            "corr": corr,
            "conf": scores,
            "tok": np.ones((1, n_cal)),
            "lat": np.ones((1, n_cal)),
            "prm": np.ones((1, n_cal)),
            "k_end": np.ones((1, n_cal)),
        }
        thr = _calibrate_protocol(pt, 0, cal_pos, (alpha,), protocol="Split_FST_Fixed40", delta=delta, pilot_test_split=pilot_test)
        if thr[alpha] <= 1.0:
            false_accept_trials += 1

    emp_fwer = false_accept_trials / float(n_trials)
    # True FWER <= 0.10; 4-sigma upper bound for Binomial(250, 0.10) is ~0.175
    assert emp_fwer <= 0.16, f"Split_FST_Fixed40 FWER exceeded tolerance under global null: {emp_fwer:.4f}"
