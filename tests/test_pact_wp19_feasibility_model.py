"""Unit tests for WP19 P3 zero-leakage ex-ante feasibility-shift and B* holdout predictor."""

from __future__ import annotations

import numpy as np
import pytest

from ricl_experiment.pact.feasibility_model import (
    compute_min_answered_for_errors,
    fit_feasibility_predictor,
    make_three_way_group_split,
    predict_arm_feasibility_ex_ante,
    predict_b_star_holdout_probability,
    predict_fixed_cap_three_way_eval,
    predict_lossless_feasibility_shift,
)
from ricl_experiment.pact.phase_diagram import compute_min_feasible_budget_point
from ricl_experiment.pact.power_gate import precompute_max_allowed_errors, vectorized_select_ltt_arm


def _make_synthetic_population(n_pop: int = 800, seed: int = 2026) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # 5 thresholds with smooth coverage/risk/cost trade-off
    n_t = 5
    acc = np.zeros((n_t, n_pop), dtype=bool)
    corr = np.zeros((n_t, n_pop), dtype=bool)
    cost = np.zeros((n_t, n_pop), dtype=np.float64)
    k8 = rng.normal(10000.0, 1200.0, size=n_pop).clip(4000.0, 20000.0)

    latent_hard = rng.random(n_pop)
    # Threshold 0..4: higher index -> lower coverage, lower error rate, slightly higher cost
    cov_cuts = (0.96, 0.90, 0.86, 0.80, 0.70)
    err_probs = (0.20, 0.11, 0.07, 0.04, 0.02)
    cost_mults = (0.58, 0.63, 0.66, 0.70, 0.76)
    for t_i in range(n_t):
        a_row = latent_hard < cov_cuts[t_i]
        e_row = a_row & (rng.random(n_pop) < err_probs[t_i])
        acc[t_i] = a_row
        corr[t_i] = a_row & (~e_row)
        cost[t_i] = (cost_mults[t_i] * k8) + rng.normal(0.0, 350.0, size=n_pop)
        cost[t_i] = np.maximum(100.0, cost[t_i])
    return acc, corr, cost, k8


def test_feasibility_predictor_validation_and_decomposition() -> None:
    acc, corr, cost, k8 = _make_synthetic_population(600, seed=11)
    with pytest.raises(ValueError, match="Shape mismatch"):
        fit_feasibility_predictor(acc, corr[:, :10], cost, k8)
    with pytest.raises(ValueError, match="delta must be"):
        fit_feasibility_predictor(acc, corr, cost, k8, delta=1.5)

    pred = fit_feasibility_predictor(acc[:, :300], corr[:, :300], cost[:, :300], k8[:300])
    assert pred.n_thresholds == 5 and pred.n_ref == 300

    res_low = predict_arm_feasibility_ex_ante(pred, n_cal=150, alpha=0.15, budget_frac=0.58, n_hypotheses=160, n_mc_latent=2500)
    res_mid = predict_arm_feasibility_ex_ante(pred, n_cal=355, alpha=0.15, budget_frac=0.65, n_hypotheses=160, n_mc_latent=2500)
    res_hi = predict_arm_feasibility_ex_ante(pred, n_cal=600, alpha=0.15, budget_frac=0.80, n_hypotheses=160, n_mc_latent=2500)

    for r in (res_low, res_mid, res_hi):
        assert 0.0 <= r["p_joint_feasible"] <= min(r["p_risk_only_feasible"], r["p_budget_only_feasible"]) + 1e-12
    assert res_hi["p_joint_feasible"] >= res_mid["p_joint_feasible"] >= res_low["p_joint_feasible"]

    # Uncapped mode makes budget_only == 1.0 and joint == risk_only
    res_uncap = predict_arm_feasibility_ex_ante(pred, n_cal=300, alpha=0.15, budget_frac=None, n_hypotheses=160, n_mc_latent=1500)
    assert res_uncap["p_budget_only_feasible"] == 1.0
    assert abs(res_uncap["p_joint_feasible"] - res_uncap["p_risk_only_feasible"]) < 1e-12


def test_ex_ante_matches_empirical_mc_and_lossless_shift_invariance() -> None:
    acc, corr, cost, k8 = _make_synthetic_population(4000, seed=29)
    ref_sl = slice(0, 2000)
    ev_sl = slice(2000, 4000)

    pred = fit_feasibility_predictor(acc[:, ref_sl], corr[:, ref_sl], cost[:, ref_sl], k8[ref_sl])
    ex_ante = predict_arm_feasibility_ex_ante(
        pred, n_cal=250, alpha=0.15, n_hypotheses=160, budget_frac=0.65, n_mc_latent=4000, seed=99
    )

    # Empirical bootstrap feasibility on disjoint evaluation pool
    rng = np.random.default_rng(123)
    ev_acc = acc[:, ev_sl]
    ev_y = ev_acc & corr[:, ev_sl]
    ev_c = cost[:, ev_sl]
    ev_k8 = k8[ev_sl]
    lut = precompute_max_allowed_errors(250, 0.15, 160)
    idx = rng.integers(0, 2000, size=(800, 250))
    cm = np.zeros((800, 2000), dtype=np.float64)
    for r_i in range(800):
        cm[r_i] = np.bincount(idx[r_i], minlength=2000)
    emp_feas, _ = vectorized_select_ltt_arm(
        np.rint(cm @ ev_acc.T).astype(np.int32),
        np.rint(cm @ ev_y.T).astype(np.int32),
        (cm @ ev_c.T) / 250.0,
        np.mean(ev_k8[idx], axis=1),
        lut,
        0.65,
    )
    emp_rate = float(np.mean(emp_feas))
    assert abs(ex_ante["p_joint_feasible"] - emp_rate) <= 0.06

    # Lossless cost savings keep risk identical and monotonically raise budget & joint feasibility
    savings = np.full(5, 700.0)
    shift_pos = predict_lossless_feasibility_shift(
        pred, savings, n_cal=250, alpha=0.15, n_hypotheses=160, budget_frac=0.65, n_mc_latent=2500, seed=7
    )
    assert shift_pos["delta_p_risk_only"] == 0.0
    assert shift_pos["delta_p_budget_only"] >= 0.0
    assert shift_pos["delta_p_joint_feasible"] > 0.0

    # Excess overhead (negative delta) preserves risk and reduces feasibility
    shift_neg = predict_lossless_feasibility_shift(
        pred, -np.full(5, 1200.0), n_cal=250, alpha=0.15, n_hypotheses=160, budget_frac=0.65, n_mc_latent=2500, seed=7
    )
    assert shift_neg["delta_p_risk_only"] == 0.0
    assert shift_neg["delta_p_joint_feasible"] <= 0.0


def test_b_star_holdout_probability_prediction() -> None:
    acc, corr, cost, k8 = _make_synthetic_population(4000, seed=42)
    pred = fit_feasibility_predictor(acc[:, :2000], corr[:, :2000], cost[:, :2000], k8[:2000])

    b_pred = predict_b_star_holdout_probability(
        pred, n_cal=250, n_eval=250, alpha=0.15, gamma=80.0, n_hypotheses=160, n_mc_latent=3000, seed=321
    )
    assert 0.0 <= b_pred["p_eval_joint_ok"] <= b_pred["p_cal_b_star_feasible"] <= b_pred["p_cal_risk_only_feasible"] + 1e-12

    # Compare against empirical bootstrap draws on disjoint pool [2000:4000]
    ev_arm = {"acc": acc[:, 2000:], "corr": corr[:, 2000:], "tok": cost[:, 2000:]}
    ev_k8 = k8[2000:]
    rng = np.random.default_rng(555)
    emp_cal_ok = []
    emp_ho_ok = []
    for _ in range(400):
        ci = rng.integers(0, 2000, size=250)
        ei = rng.integers(0, 2000, size=250)
        bs = compute_min_feasible_budget_point(
            ev_arm, ev_k8, ci, ei, alpha=0.15, gamma=80.0, budget_fracs=(None,), n_hypotheses=160
        )["b_star"]
        emp_cal_ok.append(bool(bs["feasible"]))
        emp_ho_ok.append(bool(bs["eval_joint_ok"]))
    assert abs(b_pred["p_cal_b_star_feasible"] - float(np.mean(emp_cal_ok))) <= 0.10
    assert abs(b_pred["p_eval_joint_ok"] - float(np.mean(emp_ho_ok))) <= 0.10

    # Unattainable gamma=99 forces Cal B* infeasibility via c100_below_gamma
    b_infeas = predict_b_star_holdout_probability(
        pred, n_cal=250, n_eval=250, alpha=0.15, gamma=99.0, n_hypotheses=160, n_mc_latent=1000
    )
    assert b_infeas["p_cal_b_star_feasible"] == 0.0
    assert b_infeas["p_eval_joint_ok"] == 0.0
    assert b_infeas["failure_breakdown"]["p_cal_c100_below_gamma"] > 0.90


def test_min_answered_floor_and_three_way_gid_disjoint_split() -> None:
    floors = compute_min_answered_for_errors(alpha=0.15, delta=0.10, n_hypotheses=320, max_errors=3)
    assert floors == {0: 50, 1: 66, 2: 79, 3: 91}

    gids = [f"g_{i // 2}" for i in range(711)]
    r_i, c_i, e_i = make_three_way_group_split(gids, seed=17)
    assert len({gids[k] for k in r_i} & {gids[k] for k in c_i}) == 0
    assert len({gids[k] for k in r_i} & {gids[k] for k in e_i}) == 0
    assert len({gids[k] for k in c_i} & {gids[k] for k in e_i}) == 0
    assert len(r_i) + len(c_i) + len(e_i) == 711

    acc, corr, cost, k8 = _make_synthetic_population(1200, seed=91)
    pred = fit_feasibility_predictor(acc[:, :400], corr[:, :400], cost[:, :400], k8[:400])
    fc = predict_fixed_cap_three_way_eval(pred, n_cal=250, n_eval=250, alpha=0.15, n_hypotheses=320, budget_frac=0.65)
    assert 0.0 <= fc["p_eval_joint_ok"] <= fc["p_cal_feasible"] <= 1.0
