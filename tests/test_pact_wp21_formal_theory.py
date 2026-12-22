"""Tests for WP21 Stage 4.5 formal theory, external baselines, and chance-constrained proofs."""

from __future__ import annotations

import random

from sharppar.parallel import (
    DecisionConfig,
    ExtremalClosureRule,
    PolicySpec,
    build_cisc_non_monotonicity_witness,
    build_prefix_state,
    calibrate_alpha_risk_table,
    compile_extremal_suffix_safe_batch,
    compute_cisc_conservative_safe_batch,
    compute_cisc_exact_safe_batch,
    compute_heterogeneous_order_stat_bounds,
    compute_pona_analytical_bounds,
    evaluate_alpha_risk_spectrum,
    evaluate_asc_dirichlet_prefix,
    evaluate_cisc_prefix,
    evaluate_deepconf_offline_and_bstar,
    simulate_asc_dirichlet_path,
    simulate_cisc_path,
    simulate_dsc_difficulty_budget,
    simulate_rasc_path,
    simulate_speculative_fixed_batch,
    verify_analytical_phase_transition_on_states,
    verify_asc_dirichlet_h_le_6_oracle,
    verify_pathwise_round_dominance,
    verify_pona_lower_bound_vs_dp,
)


def _trace(ans: str | None, *, side: str = "deepseek", wall: float = 10.0, toks: int = 1000) -> dict[str, object]:
    return {
        "extracted_answer": ans,
        "side": side,
        "latency_s": float(wall),
        "total_tokens": int(toks),
        "is_length_truncated": ans is None,
    }


def test_asc_dirichlet_h_le_6_oracle_and_pathwise_dominance() -> None:
    oracle = verify_asc_dirichlet_h_le_6_oracle(max_horizon=6)
    assert oracle["checked_prefixes"] > 50
    assert oracle["bstar_oracle_mismatches"] == 0
    assert oracle["l1b_overshoot_count"] == 0
    assert oracle["static_overshoot_count"] == 0
    assert oracle["all_zero"] is True

    # Generic compiler parity with ASC_Dirichlet
    rule = ExtremalClosureRule(
        name="asc_dir",
        evaluate_state=lambda st, k, d_cps: evaluate_asc_dirichlet_prefix(st, 16, checkable_depths=d_cps, conf_thresh=0.90),
        extremal_accept_suffix=lambda st, k, t: list(st) + [_trace(st[0]["extracted_answer"] if st else "7")] * (t - k),
    )
    pref = [_trace("7"), _trace("7"), _trace("11"), _trace("11")]
    comp = compile_extremal_suffix_safe_batch(rule, pref, k=4, horizon=16, max_batch_size=8)
    assert comp["b_star"] >= 2

    # Pathwise round dominance across diverse synthetic H=16 paths
    rng = random.Random(42)
    runs = []
    for _ in range(15):
        ans_pool = rng.choices(["7", "7", "11", "13"], k=16)
        seq = [_trace(a, wall=10.0 if i % 2 == 0 else 30.0) for i, a in enumerate(ans_pool)]
        runs.append(simulate_asc_dirichlet_path(seq, 16, conf_thresh=0.90, max_batch_size=8))
    dom = verify_pathwise_round_dominance(runs)
    assert dom["bstar_overshoot_count"] == 0
    assert dom["bstar_mismatch_count"] == 0
    assert dom["pathwise_dominant_all"] is True


def test_cisc_non_monotonicity_witness_and_conservative_safe_bound() -> None:
    wit = build_cisc_non_monotonicity_witness()
    assert wit["witness_valid"] is True
    assert wit["endpoint_cmax_halted"] is False
    assert wit["interior_c070_halted"] is True
    assert wit["conservative_safe_b"] <= wit["exact_safe_b"] <= 1

    # Verify conservative <= exact and 0 overshoot on synthetic raw_softmax and minmax_softmax paths
    paths = [
        ([_trace("42")] * 2 + [_trace("99")] * 6, [0.9, 0.85, 0.5, 0.5, 0.4, 0.4, 0.4, 0.4]),
        ([_trace("42")] * 4 + [_trace("99")] * 4, [0.8, 0.8, 0.8, 0.8, 0.5, 0.5, 0.5, 0.5]),
        ([_trace("42")] * 3 + [_trace("99")] * 5, [0.70, 0.70, 0.70, 0.50, 0.50, 0.50, 0.50, 0.50]),
    ]
    for mode in ("raw_softmax", "minmax_softmax"):
        for seq, confs in paths:
            st = evaluate_cisc_prefix(seq[:4], confs[:4], 8, tau_cisc=0.80, temp=0.2, norm_mode=mode, cluster_mode="legacy")
            if not st["halted"]:
                bc = compute_cisc_conservative_safe_batch(st, 8, tau_cisc=0.80, temp=0.2, norm_mode=mode, max_batch_size=8)["b_star"]
                be = compute_cisc_exact_safe_batch(st, 8, tau_cisc=0.80, temp=0.2, norm_mode=mode, max_batch_size=8)["b_star"]
                assert bc <= be
            sim = simulate_cisc_path(seq, confs, 8, tau_cisc=0.80, temp=0.2, norm_mode=mode, max_batch_size=4, cluster_mode="legacy")
            assert sim["conservative"]["extra_calls"] == 0
            assert sim["exact"]["extra_calls"] == 0
            assert sim["conservative"]["decision_key"] == sim["serial"]["decision_key"]
            assert sim["exact"]["decision_key"] == sim["serial"]["decision_key"]


def test_rasc_dsc_deepconf_offline_and_speculative_abort() -> None:
    # RASC exact zero overshoot & zero mismatch
    seq = [_trace("42")] * 3 + [_trace("19")] * 2 + [_trace("42")] * 11
    quals = [0.95] * 3 + [0.40] * 2 + [0.90] * 11
    r_sim = simulate_rasc_path(seq, quals, 16, max_batch_size=8, cluster_mode="legacy")
    assert r_sim["bstar"]["extra_calls"] == 0
    assert r_sim["bstar"]["decision_key"] == r_sim["serial"]["decision_key"]
    assert r_sim["bstar"]["n_rounds"] <= r_sim["protocol_safe_static"]["n_rounds"]

    # DSC static difficulty stratification
    paths_dsc = [
        [_trace("10")] * 16,
        [_trace("10")] * 5 + [_trace("20")] * 11,
    ]
    scores_dsc = [[1.0] * 16, [1.0] * 16]
    dsc = simulate_dsc_difficulty_budget(
        paths_dsc,
        scores_dsc,
        difficulty_scores=[0.1, 0.9],
        easy_k=4,
        hard_k=12,
        refs=["10", "20"],
        cluster_mode="legacy",
    )
    assert dsc["mean_calls"] == 8.0
    assert dsc["accuracy_pct"] == 100.0

    # DeepConf Offline + Online curve + b* composition
    curves_p1 = [[0.95, 0.95, 0.95] for _ in range(16)]
    curves_p2 = [[0.95, 0.95, 0.95] for _ in range(8)] + [[0.90, 0.20, 0.15] for _ in range(8)]
    dc = evaluate_deepconf_offline_and_bstar(
        paths_dsc,
        [[0.95] * 16, [0.95] * 8 + [0.20] * 8],
        horizon=16,
        keep_ratio=0.50,
        tau=0.35,
        checkable_depths=(2, 4, 6, 12, 16),
        max_batch_size=8,
        conf_curves=[curves_p1, curves_p2],
        warmup_n=8,
        eta_keep=0.75,
        refs=["10", "10"],
        cluster_mode="legacy",
    )
    assert dc["online_plus_bstar"]["decision_mismatches"] == 0
    assert dc["online_plus_bstar"]["extra_calls_total"] == 0
    assert dc["online_plus_bstar"]["early_pruned_traces"] > 0

    spec = simulate_speculative_fixed_batch(5, 16, 4, [10.0] * 16)
    assert spec["n_rounds"] == 2
    assert spec["calls_dispatched"] == 8
    assert spec["extra_calls"] == 3
    assert spec["overshoot_violated"] is True


def test_analytical_phase_transition_matches_lattice() -> None:
    d_cps = (2, 4, 6, 12, 18, 24, 32)
    pol_s = PolicySpec("S", d_cps, 32, het_tier1_agree=True, shrink_m=1.0)
    pol_exact = PolicySpec("Exact_Stop", d_cps, 32, het_tier1_agree=False, shrink_m=1.0)

    rng = random.Random(123)
    states = [None]
    for _ in range(40):
        k = rng.choice([1, 2, 3, 4, 6, 8, 12, 18, 23])
        ans = rng.choices(["A", "B", "C", None], weights=[0.45, 0.30, 0.15, 0.10], k=k)
        tr = [_trace(a, side="deepseek" if i % 2 == 0 else "glm") for i, a in enumerate(ans)]
        ws = [1.0 if a is not None else 0.0 for a in ans]
        states.append(build_prefix_state(tr, ws, horizon=32, k=k, cluster_mode="legacy"))

    for pol, tau in ((pol_s, 0.45), (pol_s, 0.25), (pol_exact, 0.35)):
        res = verify_analytical_phase_transition_on_states(
            states,
            horizon=32,
            parent_policy=pol,
            config=DecisionConfig(tau=tau),
            checkable_depths=d_cps,
            max_batch_size=8,
            slot2_distinct_family=True,
        )
        assert res["n_checked"] >= 15
        assert res["exact_pair_match_rate"] == 1.0
        assert res["sep_match_rate"] == 1.0


def test_heterogeneous_free_rider_order_stat_bounds_and_pona_vs_dp() -> None:
    rng = random.Random(7)
    fast = [rng.uniform(70.0, 120.0) for _ in range(200)]
    slow = [rng.uniform(220.0, 380.0) for _ in range(200)]
    het_stats = compute_heterogeneous_order_stat_bounds(fast_samples=fast, slow_samples=slow, max_b=8, n_mc=3000)
    homo_stats = compute_heterogeneous_order_stat_bounds(fast_samples=slow, slow_samples=slow, max_b=8, n_mc=3000)

    assert het_stats["skew_ratio_slow_over_fast"] > 2.5
    het_fr_b4 = next(x for x in het_stats["free_rider_even_batches"] if x["b_even"] == 4)
    homo_fr_b4 = next(x for x in homo_stats["free_rider_even_batches"] if x["b_even"] == 4)
    # Free-rider overhead in 1:3 skewed pool is tiny vs nearly doubling expected max in 1:1 pool
    assert het_fr_b4["free_rider_marginal_overhead_pct"] < 5.0
    assert het_fr_b4["free_rider_marginal_overhead_pct"] < homo_fr_b4["free_rider_marginal_overhead_pct"]

    for row in het_stats["per_b"]:
        assert row["e_max_pooled_mc"] <= row["hartley_david_bound_pooled"] + 1e-6

    pona = compute_pona_analytical_bounds(
        q_hard=0.25, k_early=2, k_late=18, horizon=32, b_cap=8, checkable_depths=(2, 4, 6, 12, 18, 24, 32)
    )
    assert pona["pona_r_no_overshoot"] >= 1.0
    dp_check = verify_pona_lower_bound_vs_dp(q_hard=0.25, k_early=2, k_late=16, horizon=16, b_cap=8)
    assert dp_check["n_improved_points"] >= 1
    assert dp_check["lb_valid_all"] is True


def test_asc_native_beta1_dense_oracle_and_leader_separation() -> None:
    oracle = verify_asc_dirichlet_h_le_6_oracle(max_horizon=6, alpha=1.0, dense_only=True)
    assert oracle["checked_prefixes"] > 50
    assert oracle["bstar_oracle_mismatches"] == 0
    assert oracle["l1b_overshoot_count"] == 0
    assert oracle["static_overshoot_count"] == 0
    assert oracle["all_zero"] is True

    # Competitive H=16 paths under published ASC Beta(1,1), D=1..16, p=0.95
    dense_cps = tuple(range(1, 17))
    competitive_paths = [
        [_trace("A"), _trace("A"), _trace("B"), _trace("B"), _trace("A"), _trace("B")] + [_trace("A")] * 10,
        [_trace("A"), _trace("B"), _trace("A"), _trace("B"), _trace("A"), _trace("B")] + [_trace("A")] * 10,
        [_trace("A"), _trace("A"), _trace("B"), _trace("B"), _trace("B"), _trace("A")] + [_trace("B")] * 10,
    ]
    runs = [
        simulate_asc_dirichlet_path(
            seq,
            16,
            conf_thresh=0.95,
            alpha=1.0,
            checkable_depths=dense_cps,
            max_batch_size=8,
            cluster_mode="v2_online",
        )
        for seq in competitive_paths
    ]
    dom = verify_pathwise_round_dominance(runs)
    assert dom["bstar_overshoot_count"] == 0
    assert dom["bstar_mismatch_count"] == 0
    assert dom["pathwise_dominant_all"] is True
    assert any(r["level1b_leader_only"]["n_rounds"] > r["bstar"]["n_rounds"] for r in runs)


def test_alpha_risk_spectrum_zero_anchor_and_ood_drift() -> None:
    d_cps = (2, 4, 6, 12, 16)
    pol = PolicySpec("S", d_cps, 16, het_tier1_agree=True, shrink_m=1.0)
    cfg = DecisionConfig(tau=0.45)

    # Dev pool: mostly slow stopping (all halt late at k >= 12) so alpha>0 calibration picks large b at k=2..4
    dev_paths = [[_trace("A", side="deepseek"), _trace("A", side="deepseek")] + [_trace("B", side="glm")] * 6 + [_trace("A")] * 8 for _ in range(12)]
    dev_scores = [[1.0] * 16 for _ in range(12)]
    table = calibrate_alpha_risk_table(
        dev_paths, dev_scores, parent_policy=pol, config=cfg, checkable_depths=d_cps, horizon=16, max_batch_size=8, cluster_mode="legacy"
    )

    # OOD eval pool: unexpectedly halts early at k=2 (het agree) or k=4 (same-family start then A, A)
    ood_paths = [
        [_trace("A", side="deepseek"), _trace("A", side="deepseek")] + [_trace("A", side="glm")] * 14
        for _ in range(8)
    ]
    ood_scores = [[1.0] * 16 for _ in range(8)]
    spec = evaluate_alpha_risk_spectrum(
        ood_paths,
        ood_scores,
        dev_table=table,
        parent_policy=pol,
        config=cfg,
        checkable_depths=d_cps,
        horizon=16,
        max_batch_size=8,
        alphas=(0.0, 0.05, 0.10),
        cluster_mode="legacy",
    )
    a0 = next(r for r in spec if r["alpha"] == 0.0)
    a10 = next(r for r in spec if r["alpha"] == 0.1)
    assert a0["overshoot_problems"] == 0
    assert a0["mean_extra_calls"] == 0.0
    assert a0["serial_decision_mismatches"] == 0
    assert a10["overshoot_problems"] > 0
