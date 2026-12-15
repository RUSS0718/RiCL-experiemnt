"""Unit tests for WP19 E5 minimum feasible budget phase diagram and G3 joint power gate."""

from __future__ import annotations

import numpy as np

from ricl_experiment.pact.phase_diagram import (
    compute_min_feasible_budget_point,
    compute_pooled_min_feasible_budget,
)
from ricl_experiment.pact.power_gate import (
    precompute_max_allowed_errors,
    run_wp19_joint_power_gate_pair,
)


def test_e5_min_feasible_budget_and_no_zero_backfill() -> None:
    n_prob = 200
    cal_idx = np.arange(100)
    eval_idx = np.arange(100, 200)
    k8 = np.full(n_prob, 10000.0)

    # Candidate 0: high risk (25% error) -> uncertified
    # Candidate 1: 2 errors / 90 acc -> certified risk <= 0.15, C100=88 >= 80, cost=7000
    # Candidate 2: 2 errors / 84 acc -> certified risk <= 0.15, C100=82 >= 80, cost=5800 (lowest feasible!)
    # Candidate 3: 1 error / 78 acc -> C100=78 < 80 -> fails gamma=80 even though cost=5000!
    acc = np.zeros((4, n_prob), dtype=bool)
    corr = np.zeros((4, n_prob), dtype=bool)
    tok = np.zeros((4, n_prob), dtype=np.float64)

    acc[0, :80] = True
    acc[0, 100:180] = True
    corr[0, :60] = True
    corr[0, 100:160] = True
    tok[0, :] = 6000.0

    acc[1, :90] = True
    acc[1, 100:190] = True
    corr[1, :88] = True
    corr[1, 100:188] = True
    tok[1, :] = 7000.0

    acc[2, :84] = True
    acc[2, 100:184] = True
    corr[2, :82] = True
    corr[2, 100:182] = True
    tok[2, :] = 5800.0

    acc[3, :79] = True
    acc[3, 100:179] = True
    corr[3, :78] = True
    corr[3, 100:178] = True
    tok[3, :] = 5000.0

    arm_a = {"acc": acc, "corr": corr, "tok": tok}
    res = compute_min_feasible_budget_point(
        arm_a, k8, cal_idx, eval_idx, alpha=0.15, gamma=80.0, budget_fracs=(0.55, 0.65, None), n_hypotheses=10
    )
    bs = res["b_star"]
    assert bs["feasible"] is True
    assert bs["chosen_idx"] == 2
    assert abs(bs["cal_mean_cost"] - 5800.0) < 1e-6
    assert abs(bs["cal_frac_k8"] - 0.58) < 1e-6
    assert bs["eval_joint_ok"] is True

    # Holdout joint check fails if Eval cost exceeds Cal frac even when Eval alpha/gamma pass
    tok_over_eval = tok.copy()
    tok_over_eval[2, 100:200] = 6500.0
    res_over = compute_min_feasible_budget_point(
        {"acc": acc, "corr": corr, "tok": tok_over_eval},
        k8,
        cal_idx,
        eval_idx,
        alpha=0.15,
        gamma=80.0,
        budget_fracs=(None,),
        n_hypotheses=10,
    )
    assert res_over["b_star"]["feasible"] is True
    assert res_over["b_star"]["eval_meets_alpha"] is True
    assert res_over["b_star"]["eval_meets_gamma"] is True
    assert res_over["b_star"]["eval_joint_ok"] is False

    # Under cap 0.55x -> budget_exceeded_cal; Eval cost NOT backfilled with 0!
    assert res["cap_curve"]["0.55x"]["feasible"] is False
    assert res["cap_curve"]["0.55x"]["reason"] == "budget_exceeded_cal"
    assert res["cap_curve"]["0.55x"]["eval_mean_cost"] is None
    assert res["cap_curve"]["0.65x"]["feasible"] is True

    # Under unattainable gamma=95 -> infeasible with c100_below_gamma_cal
    res_hi = compute_min_feasible_budget_point(
        arm_a, k8, cal_idx, eval_idx, alpha=0.15, gamma=95.0, n_hypotheses=10
    )
    assert res_hi["b_star"]["feasible"] is False
    assert res_hi["b_star"]["reason"] == "c100_below_gamma_cal"
    assert res_hi["b_star"]["cal_mean_cost"] is None
    assert res_hi["b_star"]["eval_joint_ok"] is False

    # Pooled pool selection picks lower-cost arm cleanly
    arm_b = {"acc": acc[[1]], "corr": corr[[1]], "tok": tok[[1]] * 0.90}
    pooled = compute_pooled_min_feasible_budget({"ArmB": arm_b, "ArmA": arm_a}, k8, cal_idx, eval_idx, gamma=80.0, n_hypotheses=10)
    assert pooled["feasible"] is True and pooled["chosen_arm"] == "ArmA"


def test_wp19_joint_power_gate_pair_failure_and_stress_modes() -> None:
    n_p = 300
    k8 = np.full(n_p, 10000.0)
    acc = np.ones((2, n_p), dtype=bool)
    corr = np.ones((2, n_p), dtype=bool)
    corr[:, (np.arange(n_p) % 50 == 0)] = False  # 2% error
    lut = precompute_max_allowed_errors(200, 0.15, 320)

    arm_a = {"acc": acc, "corr": corr, "tok": np.full((2, n_p), 5000.0), "cost": np.full((2, n_p), 0.05)}
    arm_b = {"acc": acc, "corr": corr, "tok": np.full((2, n_p), 6200.0), "cost": np.full((2, n_p), 0.062)}
    arm_b_over = {"acc": acc, "corr": corr, "tok": np.full((2, n_p), 9000.0)}  # exceeds 0.65x!

    # Null comparison A vs A -> zero Pareto power
    null_res = run_wp19_joint_power_gate_pair(
        arm_a, arm_a, k8, lut, n_cal=200, n_eval=200, sim_reps=40, seed=11
    )
    assert null_res["p_joint_feasible"] >= 0.95
    assert null_res["p_wp19_primary_uncond"] == 0.0

    # Positive Pareto comparison with USD cost_key="cost"
    k8_usd = np.full(n_p, 0.10)
    pos_usd = run_wp19_joint_power_gate_pair(
        arm_a, arm_b, k8_usd, lut, n_cal=200, n_eval=200, sim_reps=40, seed=12, cost_key="cost"
    )
    assert pos_usd["g3_primary_power_gate_pass"] is True
    assert pos_usd["p_wp19_primary_uncond"] >= 0.90

    # Complete 100% cost attenuation destroys cost savings -> ratio power drops to 0
    att_res = run_wp19_joint_power_gate_pair(
        arm_a, arm_b, k8, lut, n_cal=200, n_eval=200, sim_reps=40, seed=13, cost_attenuation_frac=1.0
    )
    assert att_res["p_wp19_primary_uncond"] == 0.0

    # Asymmetric B-infeasibility tracking
    asym_res = run_wp19_joint_power_gate_pair(
        arm_a, arm_b_over, k8, lut, n_cal=200, n_eval=200, sim_reps=40, seed=14
    )
    assert asym_res["p_a_feasible"] == 1.0
    assert asym_res["p_b_feasible"] == 0.0
    assert asym_res["p_a_only_feasible_b_infeas"] == 1.0
    assert asym_res["failure_breakdown"]["p_b_cal_infeas"] == 1.0
