"""Regression tests for WP-18 §§18.0–18.2 offline foundations."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact.math_equivalence import (
    compare_math_answers,
    online_prefix_cluster_answers,
)
from scripts.build_wp18_19_master_pool import (
    DeterministicNearDupIndex,
    audit_math_candidate_quality,
)
from scripts.run_wp18_18_1_mainline_offline import (
    _build_bootstrap_weights,
    _precompute_max_allowed_errors,
    _tango_lower_c100,
    _vectorized_select_arm,
)
from scripts.wp16_evaluators import calibrate_and_eval_arm, evaluate_5arm_paths
from scripts.wp17_common import assert_not_frozen200_write
from scripts.wp18_core import (
    cluster_trace_prefix,
    evaluate_sfpg_for_path,
    fixed40_taus,
    paired_binary_score_ci,
    paired_cost_ratio_bootstrap,
)


def test_math_equivalence_stage18_0_boundary_cases() -> None:
    """Verify conjunction sets, recursive tuples, NEEDS_AUDIT prose guard, decimals, and strict vs permissive angles."""
    assert compare_math_answers(r"1 \text{ and } 2", r"\{1, 2\}") is True
    assert compare_math_answers(r"1 \text{ and } 2", "k=1,2") is True
    assert compare_math_answers(r"(1,1) \text{or} (3,3)", "(m,n)=(1,1),(3,3)") is True
    assert compare_math_answers(r"2 (i.e. k \in \{1,2\})", "1, 2") is None

    assert compare_math_answers("90", r"\frac{\pi}{2}", angle_mode="strict") is False
    assert compare_math_answers("90", r"\frac{\pi}{2}", angle_mode="permissive_bare_deg") is True
    assert compare_math_answers(r"90^\circ", r"\frac{\pi}{2}", angle_mode="strict") is True

    assert compare_math_answers("153370371407", "153, 370, 371, 407") is False
    assert compare_math_answers("4,002,001", "4002001") is True
    assert compare_math_answers("0.5", r"\frac{1}{2}") is True
    assert compare_math_answers("0.075", r"\frac{3}{40}") is True


def test_math_equivalence_antiblowup_fast_completion() -> None:
    """Ensure huge-exponent SymPy constant-folding and trig expressions resolve cleanly without hanging."""
    t0 = time.perf_counter()
    assert compare_math_answers("2019^{-1/2019}", "2019^{-1/2019}") is True
    assert compare_math_answers(r"(1+\sqrt{2})^{2024}", r"(1+\sqrt{2})^{2024}") is True
    res = compare_math_answers(r"2\cos(\pi/2^{2014})", r"\frac{2}{81}(10^{2014}-18127)")
    assert res in (False, None)
    assert (time.perf_counter() - t0) < 2.0


def test_online_prefix_clustering_invariance_and_angle_mode() -> None:
    """Online prefix clustering must satisfy Lemma 1 prefix invariance and respect angle_mode."""
    seq = [r"\frac{\pi}{2}", "90", r"90^\circ", "1, 2", r"1 \text{ and } 2"]
    strict_full = online_prefix_cluster_answers(seq, angle_mode="strict")
    for k in range(1, len(seq) + 1):
        assert online_prefix_cluster_answers(seq[:k], angle_mode="strict") == strict_full[:k]
    assert strict_full[0] != strict_full[1]
    assert strict_full[2] == strict_full[0]
    assert strict_full[3] == strict_full[4]

    perm_full = online_prefix_cluster_answers(seq, angle_mode="permissive_bare_deg")
    assert perm_full[1] == perm_full[0]

    traces = [{"extracted_answer": a, "is_length_truncated": False, "finish_reason": "stop"} for a in seq]
    assert cluster_trace_prefix(traces, cluster_mode="v2_online", angle_mode="strict") == strict_full
    assert cluster_trace_prefix(traces, cluster_mode="v2_online", angle_mode="permissive_bare_deg") == perm_full


def _mk_trace(idx: int, ans: str | None, corr: bool, tok: int = 100) -> dict:
    return {
        "trace_key": f"t_{idx}",
        "extracted_answer": ans,
        "correct": corr,
        "total_tokens": tok,
        "is_length_truncated": False,
        "finish_reason": "stop",
        "skip_prm": False,
    }


def test_sfpg_telescoping_and_direction_a_unreachable_boundary() -> None:
    """Verify SFPG identities and (H+m)*tau > H-k => P === G with zero counterexamples."""
    # Prefix k=4 has winner "10" (w=1.8), runner-up "20" (w=0.9), remaining R=4.
    # Set tau=0.45 => cutoff T = 9 * 0.45 = 4.05 > R=4. Suffix introduces brand new answer "30" with 4*0.95=3.8!
    # Unreachable condition holds for new suffix answers because 3.8 < 4.05 -> P and G must match identically.
    seq = [
        _mk_trace(0, "10", False),
        _mk_trace(1, "10", False),
        _mk_trace(2, "20", False),
        _mk_trace(3, "30", False),  # wait use brand new ans "99" in suffix
    ]
    seq[3] = _mk_trace(3, None, False)
    seq.extend([
        _mk_trace(4, "99", True),
        _mk_trace(5, "99", True),
        _mk_trace(6, "99", True),
        _mk_trace(7, "99", True),
    ])
    scores = [0.9, 0.9, 0.9, 0.0, 0.95, 0.95, 0.95, 0.95]
    ev = evaluate_sfpg_for_path(
        seq, scores, k=4, horizon=8, tau=0.45, m=1.0, cluster_mode="v2_online", assert_identities=True
    )
    assert ev["checks"]["sfpg_y_id_ok"] is True
    assert ev["checks"]["pg_unreachable_ok"] is True
    assert ev["y_p"] == ev["y_g"] == 0
    assert ev["acc_p"] == ev["acc_g"] is False


def test_exact_stop_and_cost_fn_across_horizons() -> None:
    """Verify evaluate_5arm_paths v2_online Exact-Stop zero mismatch across K4/K6/K8 and USD/cost monotonicity."""
    paths = [
        [_mk_trace(i, "42" if i < 6 else "99", i < 6, tok=100 + 10 * i) for i in range(8)],
        [_mk_trace(10 + i, r"\pi/2" if i % 2 == 0 else r"90^\circ", True, tok=120) for i in range(8)],
    ]
    def sfn(_t: dict) -> float:
        return 0.95

    def cost_fn(t: dict) -> float:
        return 0.001 * float(t["total_tokens"])
    for cks, hor in (((2, 4), 4), ((2, 4, 6), 6), ((2, 4, 6, 8), 8)):
        taus = np.asarray(fixed40_taus(horizon=hor, m=1.0), dtype=np.float64)
        res = evaluate_5arm_paths(
            paths, sfn, cks, taus, m=1.0, het_tier1_agree=True, assert_exact=True,
            cluster_mode="v2_online", trace_cost_fn=cost_fn,
        )
        au = res["audit"]
        assert au["exact_acc_mismatch"] == 0
        assert au["exact_ans_mismatch"] == 0
        assert au["exact_corr_mismatch"] == 0
        assert np.all(res["exact_cost"] <= res["full_cost"] + 1e-12)


def test_fixed40_k6_vs_k8_grid_and_readonly_guard() -> None:
    """Verify Fixed40(H=6) stays bounded by 6/7 (distinct from H=8) and read-only path guard triggers."""
    t6 = fixed40_taus(horizon=6, m=1.0)
    t8 = fixed40_taus(horizon=8, m=1.0)
    assert len(t6) == 40
    assert len(t8) == 40
    assert max(t6) <= (6.0 / 7.0) + 1e-6
    assert max(t8) <= (8.0 / 9.0) + 1e-6
    assert max(t6) < max(t8) - 0.02

    with pytest.raises((PermissionError, ValueError, RuntimeError)):
        assert_not_frozen200_write(REPO_ROOT / "results" / "track2-frozen200" / "dummy.json")


def test_vectorized_select_arm_matches_calibrate_and_eval_arm_exact() -> None:
    """Verify _vectorized_select_arm matches wp16_evaluators.calibrate_and_eval_arm line 473 (na_cal, -cost, -idx)."""
    n_cal = 240
    n_t = 6
    lut = _precompute_max_allowed_errors(n_cal, alpha=0.10, delta_eff=0.10 / 80.0)
    rng = np.random.default_rng(12345)

    # Case 1: Crafted ties in coverage with differing costs, plus identical coverage & cost preferring smaller idx
    acc = np.zeros((n_t, n_cal), dtype=bool)
    corr = np.zeros((n_t, n_cal), dtype=bool)
    tok = np.ones((n_t, n_cal), dtype=np.float64) * 100.0
    acc[:, :180] = True
    corr[:, :179] = True
    # t=0: na=180, cost=100; t=2 & t=4: same max na=180, lower cost=80 => smaller idx (t=2) MUST win!
    tok[2, :] = 80.0
    tok[4, :] = 80.0
    tok[3, :] = 75.0
    acc[3, :170] = True
    acc[3, 170:] = False  # smaller na=170 despite lower cost

    full_mean = np.full(1, 150.0, dtype=np.float64)  # budget_cap = 0.65 * 150 = 97.5 -> excludes t=0(100), keeps t=2(80), t=3(75), t=4(80)
    ref = calibrate_and_eval_arm(
        acc, corr, tok, acc[:, :20], corr[:, :20], tok[:, :20],
        (0.10,), n_hypotheses=80, delta=0.10, budget_cap=0.65 * 150.0, free_uncertified=True,
    )[0.10]
    cert, idx = _vectorized_select_arm(
        np.sum(acc, axis=1, dtype=np.int32)[None, :],
        np.sum(acc & corr, axis=1, dtype=np.int32)[None, :],
        np.mean(tok, axis=1, dtype=np.float64)[None, :],
        full_mean,
        lut,
        0.65,
    )
    assert bool(cert[0]) is True and ref["certified"] is True
    assert int(idx[0]) == int(ref["chosen_idx"]) == 2

    # Case 2: 20 random draws including infeasible budget caps
    for trial in range(20):
        a_m = rng.random((8, n_cal)) < 0.72
        c_m = a_m & (rng.random((8, n_cal)) < 0.96)
        t_m = rng.integers(50, 200, size=(8, n_cal)).astype(np.float64)
        b_full = 120.0 if trial < 15 else 20.0  # force infeasible in last 5 trials
        ref_t = calibrate_and_eval_arm(
            a_m, c_m, t_m, a_m[:, :20], c_m[:, :20], t_m[:, :20],
            (0.10,), n_hypotheses=80, delta=0.10, budget_cap=0.65 * b_full, free_uncertified=True,
        )[0.10]
        vc, vi = _vectorized_select_arm(
            np.sum(a_m, axis=1, dtype=np.int32)[None, :],
            np.sum(a_m & c_m, axis=1, dtype=np.int32)[None, :],
            np.mean(t_m, axis=1, dtype=np.float64)[None, :],
            np.asarray([b_full], dtype=np.float64),
            lut,
            0.65,
        )
        assert bool(vc[0]) == bool(ref_t["certified"])
        assert int(vi[0]) == int(ref_t["chosen_idx"])


def test_interval_power_helpers_match_core_functions() -> None:
    """Verify cached Tango lower bound & vectorized percentile bootstrap match wp18_core exact references."""
    n_eval = 160
    t_lo = _tango_lower_c100(n_eval, 9, 11)
    ref_t = paired_binary_score_ci(40, 9, 11, n_eval - 60, alpha=0.05)["ci_lo_c100"]
    assert abs(t_lo - ref_t) < 1e-12

    rng = np.random.default_rng(77)
    p_vec = rng.integers(80, 140, size=n_eval).astype(np.float64)
    k_vec = rng.integers(100, 160, size=n_eval).astype(np.float64)
    wt = _build_bootstrap_weights(n_eval, n_boot=2000, seed=20261214)
    boot_ratios = (wt @ p_vec) / (wt @ k_vec)
    vec_hi = float(np.quantile(boot_ratios, 0.975))
    ref_boot = paired_cost_ratio_bootstrap(
        [f"g{i:04d}" for i in range(n_eval)], p_vec, k_vec, n_boot=2000, ci_level=0.95, seed=20261214
    )
    assert abs(vec_hi - float(ref_boot["ci_hi"])) < 1e-10
    ge_cnt = int(np.sum(((10.0 * p_vec - 9.0 * k_vec) @ wt.T) >= 0.0))
    if ge_cnt != (2000 // 40):
        assert (ge_cnt < (2000 // 40)) == (float(ref_boot["ci_hi"]) < 0.90)


def test_deterministic_5gram_dedup_exact_and_order_invariant() -> None:
    """Verify DeterministicNearDupIndex is insertion-order invariant and hits 100% recall at >= 0.97."""
    base = [
        "Find all positive integers n such that n^2 + 3n + 5 is divisible by 121 and summarize the sum of solutions.",
        "Let ABC be an acute triangle with orthocenter H and circumcenter O. Compute the exact value of AH^2 + BC^2.",
        "Short prompt test 18",
    ]
    near_dup = "Find all positive integers n such that n^2 + 3n + 5 is divisible by 121 and summarize the sum of solution."  # 1 char deleted -> ratio > 0.985
    distinct = "Find all prime numbers p such that p^2 + 2p + 7 is divisible by 49 and compute their exact product."

    idx_fwd = DeterministicNearDupIndex(base, threshold=0.97)
    idx_rev = DeterministicNearDupIndex(list(reversed(base)), threshold=0.97)
    assert idx_fwd.overlaps(near_dup) is True
    assert idx_rev.overlaps(near_dup) is True
    assert idx_fwd.overlaps(distinct) is False
    assert idx_rev.overlaps(distinct) is False
    assert idx_fwd.overlaps("Short prompt test 18") is True


def test_target_population_quality_audit_rules() -> None:
    """Verify hard rejects, reviewable flags, and gold scalar tier classification."""
    gold = audit_math_candidate_quality({"problem": "Compute x.", "reference_answer": r"\frac{3\sqrt{2}}{4}"})
    assert gold["qa_tier"] == "TIER1_GOLD_SCALAR"

    vis = audit_math_candidate_quality({"problem": "As shown in the figure below, find AE.", "reference_answer": "12"})
    assert vis["qa_tier"] == "REJECT" and "missing_diagram_or_visual" in vis["reject_flags"]

    prose = audit_math_candidate_quality({"problem": "Classify f.", "reference_answer": r"\text{linear functions and parabolas}"})
    assert prose["qa_tier"] == "REJECT" and "proof_or_open_prose" in prose["reject_flags"]

    quant = audit_math_candidate_quality({"problem": "Find all x.", "reference_answer": r"\forall x > 0"})
    assert quant["qa_tier"] == "REJECT" and "quantifier_or_func_eq" in quant["reject_flags"]

    ang = audit_math_candidate_quality({"problem": "Find angle.", "reference_answer": r"90^\circ"})
    assert ang["qa_tier"] == "TIER2_REVIEWABLE" and "unit_or_angle" in ang["review_flags"]

    multi = audit_math_candidate_quality({"problem": "Find roots.", "reference_answer": "1, 2"})
    assert multi["qa_tier"] == "TIER2_REVIEWABLE" and "multi_solution_or_tuple" in multi["review_flags"]

    sym = audit_math_candidate_quality({"problem": "Find formula.", "reference_answer": "n+1"})
    assert sym["qa_tier"] == "TIER2_REVIEWABLE" and "symbolic_or_no_digit" in sym["review_flags"]
