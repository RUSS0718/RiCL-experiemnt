"""Offline unit tests for WP20 fixed-resource productivity, non-degeneracy audit, and phase map."""

from __future__ import annotations

from ricl_experiment.pact.fixed_resource import (
    audit_naive_counting_vs_bstar,
    compute_naive_binary_counting_batch,
    compute_pass1_horizon_regime_map,
    evaluate_fixed_resource_productivity,
)
from ricl_experiment.pact.policy_engine import DecisionConfig, PolicySpec
from scripts.run_wp20_offline_suite import _grade_path_outcome


def test_fixed_resource_productivity_all_five_metrics() -> None:
    # Construct 12 identical synthetic problems comparing fast safe parallel vs static vs overshoot full8
    fast_recs = []
    static_recs = []
    overshoot_recs = []
    for i in range(12):
        # Fast p2: 2 rounds [8, 2], 10 calls, 50k tokens, $0.10, batch waits 40s+10s = 50s
        fast_recs.append(
            {
                "problem_id": f"p{i}",
                "accepted": True,
                "correct": i < 11,
                "tokens_all_in": 50_000,
                "usd_actual": 0.10,
                "usd_uniform": 0.10,
                "wall_s": 50.0,
                "batch_sizes": [8, 2],
                "slot_latencies": [10.0] * 7 + [40.0] + [10.0, 10.0],
            }
        )
        # Static safe: 4 rounds [4, 2, 2, 2], 10 calls, same tokens/USD, slow 4-round waits
        static_recs.append(
            {
                "problem_id": f"p{i}",
                "accepted": True,
                "correct": i < 11,
                "tokens_all_in": 50_000,
                "usd_actual": 0.10,
                "usd_uniform": 0.10,
                "wall_s": 120.0,
                "batch_sizes": [4, 2, 2, 2],
                "slot_latencies": [30.0] * 10,
            }
        )
        # Full batch overshoot: 2 rounds [8, 8], 16 calls, 80k tokens, $0.16, 60s wall
        overshoot_recs.append(
            {
                "problem_id": f"p{i}",
                "accepted": True,
                "correct": i < 11,
                "tokens_all_in": 80_000,
                "usd_actual": 0.16,
                "usd_uniform": 0.16,
                "wall_s": 60.0,
                "batch_sizes": [8, 8],
                "slot_latencies": [30.0] * 16,
            }
        )

    res = evaluate_fixed_resource_productivity(
        {"p2": fast_recs, "static": static_recs, "full8": overshoot_recs},
        token_budgets=(500_000.0,),
        usd_budgets=(1.0,),
        window_seconds=600.0,
        worker_counts=(1, 2),
        concurrency_caps=(8,),
        risk_caps=(0.10,),
        mean_latency_caps_s=(80.0,),
        p95_latency_caps_s=(100.0,),
        n_perms=50,
        n_queue_perms=20,
        seed=7,
    )

    # 1 & 2. Fixed Token / USD beats overshoot full8
    assert res["p2"]["fixed_token_budgets"]["500000"]["correct_mean"] > res["full8"]["fixed_token_budgets"]["500000"]["correct_mean"]
    assert res["p2"]["fixed_usd_uniform_budgets"]["1"]["correct_mean"] > res["full8"]["fixed_usd_uniform_budgets"]["1"]["correct_mean"]
    # 3. Fixed time window beats static
    assert res["p2"]["fixed_window_workers"]["1"]["correct_mean"] > res["static"]["fixed_window_workers"]["1"]["correct_mean"]
    assert res["p2"]["fixed_window_workers"]["2"]["correct_mean"] > res["static"]["fixed_window_workers"]["2"]["correct_mean"]
    # 4. Fixed max concurrency beats overshoot full8 (higher slot utilization efficiency)
    assert (
        res["p2"]["fixed_max_concurrency"]["8"]["correct_per_hour_mean"]
        > res["full8"]["fixed_max_concurrency"]["8"]["correct_per_hour_mean"]
    )
    # 5. SLA feasibility: p2 feasible, static infeasible (> 80s)
    assert res["p2"]["sla_coverage"]["feasible_cells"] == 1
    assert res["static"]["sla_coverage"]["feasible_cells"] == 0

    # 6. CRN invariant under arm dictionary order
    res_rev = evaluate_fixed_resource_productivity(
        {"full8": overshoot_recs, "static": static_recs, "p2": fast_recs},
        token_budgets=(500_000.0,),
        usd_budgets=(1.0,),
        window_seconds=600.0,
        worker_counts=(1, 2),
        concurrency_caps=(8,),
        risk_caps=(0.10,),
        mean_latency_caps_s=(80.0,),
        p95_latency_caps_s=(100.0,),
        n_perms=50,
        n_queue_perms=20,
        seed=7,
    )
    assert res_rev["p2"]["fixed_token_budgets"] == res["p2"]["fixed_token_budgets"]
    assert res_rev["full8"]["fixed_max_concurrency"] == res["full8"]["fixed_max_concurrency"]


def test_naive_counting_equivalence_and_non_degeneracy_failures() -> None:
    # Degenerate check: H=32, tau=0.55, binary Exact_Stop -> Exact match
    assert compute_naive_binary_counting_batch(0, 0.0, horizon=32, tau=0.55, max_batch_size=8) == 8
    assert compute_naive_binary_counting_batch(16, 15.0, horizon=32, tau=0.55, max_batch_size=8) == 4
    assert compute_naive_binary_counting_batch(16, 8.0, horizon=32, tau=0.55, max_batch_size=8) == 6

    all_a_path = [
        {"extracted_answer": "42", "family": "DS" if i % 2 == 0 else "GLM", "skip_prm": False, "is_failed_slot": False, "latency_s": 1.0, "total_tokens": 100}
        for i in range(32)
    ]

    # 1) Binary single-endpoint Exact_Stop -> 0% mismatch
    deg = audit_naive_counting_vs_bstar(
        [all_a_path],
        [[1.0] * 32],
        PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True),
        DecisionConfig(tau=0.55),
        checkable_depths=tuple(range(2, 33)),
        max_batch_size=8,
    )
    assert deg["batch_mismatch_count"] == 0
    assert deg["naive_overshoot_problems"] == 0
    assert deg["bstar_overshoot_violations"] == 0
    assert deg["bstar_serial_mismatches"] == 0

    # 2) Multi-checkpoint S(4,8,16,32) -> naive sends 8 at k=0 instead of 4, overshooting k=4 halt!
    mc = audit_naive_counting_vs_bstar(
        [all_a_path],
        [[1.0] * 32],
        PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False),
        DecisionConfig(tau=0.55),
        checkable_depths=tuple(range(2, 33)),
        max_batch_size=8,
    )
    assert mc["batch_mismatch_count"] > 0
    assert mc["naive_overshoot_problems"] == 1
    assert mc["naive_total_extra_calls"] == 4
    assert mc["bstar_overshoot_violations"] == 0
    assert mc["bstar_serial_mismatches"] == 0

    # 3) Continuous PRM fractional weights -> naive formula breaks & overshoots on Exact_Stop
    # H=16, tau=0.35 (thresh=5.95): naive sends 6 (k=6, w1=0) -> 5 (k=11, w1=1.2) -> 2 (k=13 > k_serial=12)!
    frac_path = all_a_path[:16]
    frac_ws = [0.0] * 6 + [0.6, 0.6] + [0.0] * 8
    prm_cont = audit_naive_counting_vs_bstar(
        [frac_path],
        [frac_ws],
        PolicySpec("Exact_Stop", tuple(range(2, 17, 2)), 16, het_tier1_agree=True),
        DecisionConfig(tau=0.35),
        checkable_depths=tuple(range(2, 17)),
        max_batch_size=8,
    )
    assert prm_cont["batch_mismatch_count"] > 0
    assert prm_cont["naive_overshoot_problems"] == 1
    assert prm_cont["bstar_overshoot_violations"] == 0
    assert prm_cont["bstar_serial_mismatches"] == 0


def test_pass1_horizon_regime_map_identifies_saturation_vs_scaling() -> None:
    rows = compute_pass1_horizon_regime_map(p_grid=(0.45, 0.65, 0.90), taus=(0.45, 0.55), wrong_concentrations=(0.35, 1.0))
    by_key = {(r["wrong_concentration"], r["tau"], r["pass_at_1"]): r for r in rows}
    assert by_key[(0.35, 0.45, 0.45)]["regime"] == "high_scaling_roi"
    assert by_key[(0.35, 0.45, 0.45)]["delta_c100_S32_vs_Exact8_pp"] > 20.0
    assert by_key[(0.35, 0.55, 0.45)]["regime"] == "sub_threshold"
    assert by_key[(0.35, 0.55, 0.65)]["regime"] == "high_scaling_roi"
    assert by_key[(0.35, 0.55, 0.65)]["delta_c100_S32_vs_Exact8_pp"] > 10.0
    assert by_key[(0.35, 0.55, 0.90)]["regime"] == "saturated"
    assert by_key[(1.0, 0.45, 0.45)]["regime"] == "adversarial_dominance"


def test_grade_path_outcome_pregraded_traces_with_refs_none() -> None:
    seq = [
        {
            "extracted_answer": "42",
            "correct": True,
            "family": "DS",
            "skip_prm": False,
            "is_failed_slot": False,
            "latency_s": 1.0,
            "total_tokens": 100,
        }
        for _ in range(4)
    ]
    assert _grade_path_outcome(seq, 4, True, "42", ref=None, cluster_mode="v2_online", angle_mode="strict") is True
    assert _grade_path_outcome(seq, 4, False, None, ref=None, cluster_mode="v2_online", angle_mode="strict") is False
