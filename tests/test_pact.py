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
    TriViewHybridVerifier,
    TriViewVerifierConfig,
    apply_isotonic_calibrator,
    apply_platt_calibrator,
    compute_eaurc,
    compute_ece_and_brier,
    compute_optimal_aurc,
    compute_risk_at_coverage,
    compute_tie_averaged_aurc,
    compute_tpcs_support,
    evaluate_faithful_cisc,
    evaluate_llm_jury,
    evaluate_split_conformal_risk_control,
    evaluate_target_local_verifier_choice,
    extract_step_features_no_length,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
    paired_cluster_bootstrap_selective,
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
