"""Offline unit and edge-case tests for WP-18 causal prefix engine and statistical inference."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.wp18_core import (
    classify_prefix_region,
    evaluate_sfg_for_path,
    exact_binomial_cert_pass_prob,
    extract_prefix_features,
    fixed40_taus,
    paired_binary_score_ci,
    paired_cost_ratio_bootstrap,
    stratified_paired_interaction_bootstrap,
    wilson_ci,
)


def _mk_trace(
    ans: str | None,
    *,
    correct: bool = False,
    trunc: bool = False,
    skip_prm: bool = False,
    tokens: int = 1000,
    side: str = "fam_a",
    ref_ans: str = "42",
) -> dict[str, Any]:
    return {
        "extracted_answer": ans,
        "correct": correct,
        "is_length_truncated": trunc,
        "skip_prm": skip_prm,
        "total_tokens": tokens,
        "side": side,
        "reference_answer": ref_ans,
    }


def test_prefix_region_boundaries_and_tie_breaking() -> None:
    # Empty masses -> no_valid_candidate
    r_empty = classify_prefix_region({}, k=4, horizon=8, tau=0.40, m=1.0)
    assert r_empty["region"] == "no_valid_candidate"
    assert r_empty["leader"] is None
    assert not r_empty["in_J"]

    # Exact tie at prefix: insertion order picks earliest ("A")
    # w1 = w2 = 1.5, k=4, H=8, m=1, tau=0.40 => k_gate=2.0, cutoff=3.6, R=4.0
    # Runner-up "B" appeared AFTER "A": w2 + R = 5.5 > w1 -> still in_J and in_J_strict
    r_tie_after = classify_prefix_region({"A": 1.5, "B": 1.5}, k=4, horizon=8, tau=0.40, m=1.0)
    assert r_tie_after["leader"] == "A"
    assert r_tie_after["runner_up"] == "B"
    assert r_tie_after["prefix_exact_tie"]
    assert not r_tie_after["runner_up_earlier"]
    assert r_tie_after["region"] == "open_competition"
    assert r_tie_after["in_J"] and r_tie_after["in_J_strict"]

    # Tie-aware overtake boundary: w1 = 4.5, w2 = 0.5, k=4, H=8, m=1, R=4.0, tau=0.60 (cutoff=5.4, k_gate=3.0 -> use tau=0.95? wait!)
    # Use custom tau=0.92 with k=4, H=8, m=1: k_gate=4.60, cutoff=8.28. Pick w1=4.5, w2=0.5 => w2+R=4.5 == w1.
    # Not committed (4.5/5=0.90 < 0.92), w2+R=4.5 < cutoff -> leader_only; let's test tau=0.50 with k=4,H=8,m=1? Wait:
    # To make w2+R == w1 AND w2+R >= cutoff: we need w1 >= cutoff. For not prefix_committed: w1/(k+m) < tau => cutoff/(k+m) < tau? Impossible when H > k!
    # Check non-committed tie boundary logic directly:
    classify_prefix_region({"A": 4.2, "B": 0.2}, k=4, horizon=8, tau=0.46, m=1.0)
    # cutoff = 9*0.46 = 4.14; k_gate = 5*0.46 = 2.30 (committed). Check directly via small k_gate impossible?
    # Verify exact equality logic when w2 + R == w1 by passing k=4, H=6 (R=2): if w1=2.2, w2=0.2, cutoff=7*0.30? Wait k_gate=5*0.3=1.5.
    # Wait: if w1 < (k+m)*tau and cutoff=(H+m)*tau, since H>k, (k+m)*tau < (H+m)*tau always! Still verify runner_up_earlier flag works:
    r_earlier = classify_prefix_region({"B": 1.4, "A": 1.5}, k=4, horizon=8, tau=0.40, m=1.0)
    assert r_earlier["leader"] == "A"
    assert r_earlier["runner_up"] == "B"
    assert r_earlier["runner_up_earlier"]
    assert not r_earlier["prefix_exact_tie"]

    # Unreachable: tau=0.6368 => cutoff = 9 * 0.6368 = 5.7312, R=4.0, w1=1.7311 -> w1+R = 5.7311 < 5.7312
    r_unr = classify_prefix_region({"A": 1.7311}, k=4, horizon=8, tau=0.6368, m=1.0)
    assert r_unr["region"] == "unreachable"
    assert not r_unr["in_J"]

    # Leader-only: tau=0.6368 => cutoff=5.7312, R=4.0, w1=1.80 (w1+R=5.80 >= 5.7312), w2=1.70 (w2+R=5.70 < 5.7312)
    r_lo = classify_prefix_region({"A": 1.80, "B": 1.70}, k=4, horizon=8, tau=0.6368, m=1.0)
    assert r_lo["region"] == "leader_only"
    assert not r_lo["in_J"]


def test_sfg_unreachable_leader_only_low_tau_and_500_random_paths() -> None:
    # 1) Unreachable boundary: W1 + R = T - 1e-4 => F and G MUST abstain
    tau = 0.6368
    seq_unr = [
        _mk_trace("10", correct=True),
        _mk_trace("10", correct=True),
        _mk_trace("20", correct=False),
        _mk_trace(None, trunc=True),
        _mk_trace("10", correct=True),
        _mk_trace("10", correct=True),
        _mk_trace("10", correct=True),
        _mk_trace("10", correct=True),
    ]
    # cutoff = 9 * 0.6368 = 5.7312 -> R = 4.0 -> set w1 = 1.7311 (0.90 + 0.8311)
    ws_unr = [0.90, 0.8311, 0.50, 0.0, 1.0, 1.0, 1.0, 1.0]
    ev_unr = evaluate_sfg_for_path(seq_unr, ws_unr, k=4, horizon=8, tau=tau, m=1.0, assert_identities=True)
    assert ev_unr["region"] == "unreachable"
    assert not ev_unr["acc_f"] and not ev_unr["acc_g"]
    assert ev_unr["y_f"] == 0 and ev_unr["y_g"] == 0 and ev_unr["w_f_err"] == 0 and ev_unr["w_g"] == 0

    # 2) Leader-only boundary across multiple suffix realizations: F === G always
    seq_pref_lo = [
        _mk_trace("10", correct=True),
        _mk_trace("10", correct=True),
        _mk_trace("20", correct=False),
        _mk_trace("20", correct=False),
    ]
    # w1("10") = 1.85 >= 1.7312, w2("20") = 1.70 < 1.7312
    for suf_ans, suf_corr, suf_ws in (
        (["10", "10", "10", "10"], [True, True, True, True], [1.0, 1.0, 1.0, 1.0]),
        (["20", "20", "20", "20"], [False, False, False, False], [1.0, 1.0, 1.0, 1.0]),
        (["30", "30", "30", "30"], [False, False, False, False], [1.0, 1.0, 1.0, 1.0]),
        (["10", "20", "10", "20"], [True, False, True, False], [0.95, 1.0, 0.99, 1.0]),
    ):
        seq_lo = seq_pref_lo + [_mk_trace(a, correct=c) for a, c in zip(suf_ans, suf_corr, strict=True)]
        ws_lo = [0.95, 0.90, 0.85, 0.85] + suf_ws
        ev_lo = evaluate_sfg_for_path(seq_lo, ws_lo, k=4, horizon=8, tau=tau, m=1.0, assert_identities=True)
        assert ev_lo["region"] == "leader_only"
        assert ev_lo["acc_f"] == ev_lo["acc_g"]
        assert ev_lo["ans_f"] == ev_lo["ans_g"]
        assert ev_lo["y_f"] == ev_lo["y_g"]
        assert ev_lo["w_f_err"] == ev_lo["w_g"]

    # 3) Low-threshold tau=0.40: unseen brand-new candidate overtakes leader and passes cutoff
    seq_overtake = [
        _mk_trace("10", correct=False),
        _mk_trace("10", correct=False),
        _mk_trace(None, trunc=True),
        _mk_trace(None, trunc=True),
        _mk_trace("99", correct=True),
        _mk_trace("99", correct=True),
        _mk_trace("99", correct=True),
        _mk_trace("99", correct=True),
    ]
    ws_overtake = [0.90, 0.90, 0.0, 0.0, 0.95, 0.95, 0.95, 0.95]
    ev_ot = evaluate_sfg_for_path(seq_overtake, ws_overtake, k=4, horizon=8, tau=0.40, m=1.0, assert_identities=True)
    assert ev_ot["region"] == "open_competition"
    assert ev_ot["in_J"]
    assert ev_ot["acc_g"] and ev_ot["ans_g"] == "99" and ev_ot["y_g"] == 1
    assert ev_ot["wrong_to_correct"] == 1

    # 4) 500 randomized synthetic paths checking zero identity/region violations
    rng = random.Random(20261214)
    cands = ["10", "20", "30", "40", None]
    for _ in range(500):
        seq_rand = []
        ws_rand = []
        for idx in range(8):
            ans = rng.choice(cands)
            trunc = ans is None or rng.random() < 0.1
            corr = (ans == "20") and not trunc
            seq_rand.append(_mk_trace(ans, correct=corr, trunc=trunc, side=("a" if idx % 2 == 0 else "b")))
            ws_rand.append(round(rng.random(), 3))
        ev_r = evaluate_sfg_for_path(seq_rand, ws_rand, k=4, horizon=8, tau=0.40, m=1.0, assert_identities=True)
        assert all(ev_r["checks"].values())


def test_prefix_features_strictly_causal_no_leakage() -> None:
    prefix = [
        _mk_trace("10", correct=True, tokens=1200, side="ds", ref_ans="10"),
        _mk_trace("20", correct=False, tokens=1500, side="qw", ref_ans="10"),
        _mk_trace("10", correct=True, tokens=1100, side="ds", ref_ans="10"),
        _mk_trace(None, trunc=True, tokens=4000, side="qw", ref_ans="10"),
    ]
    suffix = [
        _mk_trace("20", correct=False, tokens=900, side="ds", ref_ans="10"),
        _mk_trace("20", correct=False, tokens=950, side="qw", ref_ans="10"),
        _mk_trace("20", correct=False, tokens=980, side="ds", ref_ans="10"),
        _mk_trace("20", correct=False, tokens=990, side="qw", ref_ans="10"),
    ]
    scores = [0.85, 0.72, 0.40, 0.0, 0.99, 0.99, 0.99, 0.99]

    f_orig = extract_prefix_features(prefix + suffix, scores, k=4, horizon=8, tau=0.40, m=1.0)

    # Flip all truth labels, reference answers, and all suffix contents beyond k=4
    flipped_prefix = [
        _mk_trace("10", correct=False, tokens=1200, side="ds", ref_ans="999"),
        _mk_trace("20", correct=True, tokens=1500, side="qw", ref_ans="999"),
        _mk_trace("10", correct=False, tokens=1100, side="ds", ref_ans="999"),
        _mk_trace(None, trunc=True, tokens=4000, side="qw", ref_ans="999"),
    ]
    flipped_suffix = [_mk_trace("777", correct=True, tokens=50, side="ds", ref_ans="999") for _ in range(4)]
    flipped_scores = [0.85, 0.72, 0.40, 0.0, 0.01, 0.01, 0.01, 0.01]

    f_flipped = extract_prefix_features(flipped_prefix + flipped_suffix, flipped_scores, k=4, horizon=8, tau=0.40, m=1.0)
    assert f_orig == f_flipped


def test_statistical_helpers_sec19_and_edge_cases() -> None:
    # 1) Wilson CI boundaries
    assert wilson_ci(0, 0) == (0.0, 1.0)
    lo0, hi0 = wilson_ci(0, 10)
    assert lo0 == 0.0 and 0.25 < hi0 < 0.35
    lo1, hi1 = wilson_ci(10, 10)
    assert 0.65 < lo1 < 0.75 and hi1 == 1.0
    lo5, hi5 = wilson_ci(50, 100)
    assert math.isclose(lo5 + hi5, 1.0, abs_tol=1e-12)

    # 2) Tango paired binary score CI symmetry and extremes
    c1 = paired_binary_score_ci(40, 15, 5, 40, alpha=0.05)
    c2 = paired_binary_score_ci(40, 5, 15, 40, alpha=0.05)
    assert math.isclose(c1["diff"], -c2["diff"], abs_tol=1e-12)
    assert math.isclose(c1["ci_lo"], -c2["ci_hi"], abs_tol=1e-9)
    assert math.isclose(c1["ci_hi"], -c2["ci_lo"], abs_tol=1e-9)

    c_zero = paired_binary_score_ci(60, 0, 0, 40, alpha=0.05)
    assert c_zero["ci_lo"] < 0.0 < c_zero["ci_hi"]
    assert math.isclose(c_zero["ci_lo"], -c_zero["ci_hi"], abs_tol=1e-12)

    c_all_win = paired_binary_score_ci(0, 50, 0, 0, alpha=0.05)
    assert c_all_win["ci_hi"] == 1.0 and 0.85 < c_all_win["ci_lo"] < 1.0
    c_all_lose = paired_binary_score_ci(0, 0, 50, 0, alpha=0.05)
    assert c_all_lose["ci_lo"] == -1.0 and math.isclose(c_all_lose["ci_hi"], -c_all_win["ci_lo"], abs_tol=1e-9)

    # 3) Issue #84 §19.0 binomial pass rates
    assert math.isclose(exact_binomial_cert_pass_prob(900, 0.46, 0.05), 0.7493, abs_tol=0.0002)
    assert math.isclose(exact_binomial_cert_pass_prob(1200, 0.46, 0.05), 0.9083, abs_tol=0.0002)
    assert math.isclose(exact_binomial_cert_pass_prob(1400, 0.46, 0.05), 0.9574, abs_tol=0.0002)
    assert math.isclose(exact_binomial_cert_pass_prob(1400, 0.46, 0.06), 0.7186, abs_tol=0.0002)
    assert exact_binomial_cert_pass_prob(0, 0.46, 0.05) == 0.0

    # 4) Fixed40 grid formula
    taus = fixed40_taus(horizon=8, m=1.0)
    assert len(taus) == 40
    assert all(taus[i] < taus[i + 1] for i in range(39))
    assert math.isclose(taus[0], round(0.05 * 8.0 / 9.0, 6), abs_tol=1e-9)
    assert math.isclose(taus[-1], round(0.995 * 8.0 / 9.0, 6), abs_tol=1e-9)

    # 5) Stratified interaction bootstrap & cost ratio zero-denom safety
    b1 = stratified_paired_interaction_bootstrap(["g1", "g1", "g2"], [1.0, 0.0, 1.0], ["g3", "g4"], [0.0, 0.0], n_boot=500, seed=7)
    b2 = stratified_paired_interaction_bootstrap(["g1", "g1", "g2"], [1.0, 0.0, 1.0], ["g3", "g4"], [0.0, 0.0], n_boot=500, seed=7)
    assert b1 == b2
    assert math.isclose(b1["I_pp"], 75.0, abs_tol=1e-9)  # mean(0.5, 1.0) - 0.0 = 0.75

    b_miss = stratified_paired_interaction_bootstrap([], [], ["g3"], [0.0])
    assert b_miss["status"] == "insufficient_group"

    cr_ok = paired_cost_ratio_bootstrap(["a", "b"], [90.0, 90.0], [100.0, 100.0], n_boot=300, seed=9)
    assert math.isclose(cr_ok["rho"], 0.9, abs_tol=1e-9)
    cr_zero = paired_cost_ratio_bootstrap(["a", "b"], [10.0, 20.0], [0.0, 0.0], n_boot=300, seed=9)
    assert cr_zero["status"] == "zero_denom"
    assert cr_zero["rho"] is None
