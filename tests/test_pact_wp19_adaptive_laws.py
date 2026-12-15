"""Unit tests for WP19 P0 fair same-B Pareto DP and P1 adaptive parallelism laws."""

from __future__ import annotations

import numpy as np
import pytest

from ricl_experiment.pact import (
    DecisionConfig,
    PolicySpec,
    build_fixed_schedule_edge_matrices,
    build_prefix_state,
    compute_overshoot_price_to_match,
    compute_prefix_margin_profile,
    compute_protocol_safe_static_schedule,
    decompose_adaptive_vs_static_advantage,
    enumerate_compositions_capped,
    precompute_full_depth_states,
    run_empirical_kernel_high_horizon_scaling,
    select_best_fixed_under_cap,
    simulate_fixed_batch_schedule_path,
    solve_exact_fixed_schedule_pareto_dp,
)
from ricl_experiment.pact.stopping_theory import _make_trace


def _mk(ans: str | None, *, side: str = "A", tokens: int = 100, lat: float = 1.0) -> dict[str, object]:
    return {**_make_trace(ans, side=side), "total_tokens": tokens, "latency_s": lat}


def _bruteforce_pareto_from_compositions(
    exit_k_1d: np.ndarray,
    compositions: list[tuple[int, ...]],
    horizon: int,
    *,
    lat_matrix: np.ndarray | None = None,
    use_wait: bool = False,
) -> list[tuple[float, float]]:
    ek = np.asarray(exit_k_1d, dtype=np.int64)
    n = ek.size
    pts: list[tuple[float, float]] = []
    for sched in compositions:
        assert sum(sched) == horizon
        ends: list[tuple[int, int]] = []
        pos = 0
        for b in sched:
            ends.append((pos, pos + b))
            pos += b
        extra_sum = 0.0
        obj_sum = 0.0
        for i in range(n):
            k_i = int(ek[i])
            for r_idx, (u, v) in enumerate(ends, start=1):
                if u < k_i <= v:
                    extra_sum += float(v - k_i)
                    if use_wait:
                        assert lat_matrix is not None
                        obj_sum += sum(float(np.max(lat_matrix[i, s0:s1])) for s0, s1 in ends[:r_idx])
                    else:
                        obj_sum += float(r_idx)
                    break
        pts.append((extra_sum / n, obj_sum / n))

    ordered = sorted(pts, key=lambda x: (round(x[0], 12), x[1]))
    pareto: list[tuple[float, float]] = []
    best = float("inf")
    for c_v, o_v in ordered:
        if o_v < best - 1e-12:
            if pareto and abs(c_v - pareto[-1][0]) <= 1e-12:
                pareto[-1] = (c_v, o_v)
            else:
                pareto.append((c_v, o_v))
            best = o_v
    return pareto


def test_exact_fixed_pareto_dp_matches_full_enumeration() -> None:
    rng = np.random.default_rng(42)
    for horizon, b_cap, min_b0 in ((6, 4, 1), (6, 4, 2), (8, 2, 2), (8, 4, 1), (8, 4, 2)):
        n = 40
        ek = rng.integers(2, horizon + 1, size=n)
        lat = rng.uniform(1.0, 25.0, size=(n, horizon))
        edges = build_fixed_schedule_edge_matrices(ek, horizon, lat_matrix=lat)
        comps = enumerate_compositions_capped(horizon, b_cap, min_first_batch=min_b0)
        if (horizon, b_cap, min_b0) == (8, 4, 1):
            assert len(comps) == 108
        elif (horizon, b_cap, min_b0) == (6, 4, 1):
            assert len(comps) == 29

        for use_wait, edge_key in ((False, "rounds"), (True, "wait_s")):
            bf = _bruteforce_pareto_from_compositions(ek, comps, horizon, lat_matrix=lat, use_wait=use_wait)
            dp = solve_exact_fixed_schedule_pareto_dp(
                horizon,
                b_cap,
                cost_edge=edges["extra_calls"],
                obj_edge=edges[edge_key],
                min_first_batch=min_b0,
            )
            assert len(dp) == len(bf)
            for p_dp, (c_bf, o_bf) in zip(dp, bf, strict=True):
                assert abs(p_dp["extra_cost"] - c_bf) < 1e-12
                assert abs(p_dp["obj"] - o_bf) < 1e-12
            # Frontier monotonicity checks
            for j in range(len(dp) - 1):
                assert dp[j]["extra_cost"] < dp[j + 1]["extra_cost"] - 1e-12
                assert dp[j]["obj"] > dp[j + 1]["obj"] + 1e-12


def test_overshoot_price_to_match_and_budget_cap_selection() -> None:
    frontier = [
        {"schedule": [2, 2, 1, 1, 1, 1], "extra_cost": 0.0, "obj": 2.40, "n_steps": 6},
        {"schedule": [2, 3, 1, 1, 1], "extra_cost": 0.03, "obj": 2.15, "n_steps": 5},
        {"schedule": [2, 4, 1, 1], "extra_cost": 0.08, "obj": 1.92, "n_steps": 4},
        {"schedule": [4, 4], "extra_cost": 0.45, "obj": 1.65, "n_steps": 2},
    ]
    sel0 = select_best_fixed_under_cap(frontier, max_extra_cost=0.02)
    assert sel0["schedule"] == [2, 2, 1, 1, 1, 1]
    sel5 = select_best_fixed_under_cap(frontier, max_extra_cost=0.05)
    assert sel5["schedule"] == [2, 3, 1, 1, 1]

    p_match = compute_overshoot_price_to_match(frontier, target_obj=1.95)
    assert p_match["matchable"] is True
    assert p_match["eps_match"] == pytest.approx(0.08, abs=1e-12)
    assert p_match["schedule"] == [2, 4, 1, 1]

    p_unmatch = compute_overshoot_price_to_match(frontier, target_obj=1.50)
    assert p_unmatch["matchable"] is False
    assert p_unmatch["eps_match"] is None
    assert p_unmatch["best_fixed_gap_above_target"] == pytest.approx(0.15, abs=1e-12)


def test_protocol_safe_static_schedule_has_zero_overshoot_and_exact_identity() -> None:
    # Construct diverse synthetic paths spanning early accept, early reject, and slow ambiguous tails.
    paths = [
        [_mk("A", side="A" if j % 2 == 0 else "B", tokens=100, lat=2.0 + j) for j in range(8)],
        [_mk(None if j < 6 else "A", side="A" if j % 2 == 0 else "B", tokens=100, lat=1.0) for j in range(8)],
        [_mk("A" if j in (0, 2, 4, 6) else "B", side="A" if j % 2 == 0 else "B", tokens=100, lat=3.0) for j in range(8)],
        [_mk("A" if j in (0, 1, 4, 5, 6, 7) else "B", side="A" if j % 2 == 0 else "B", tokens=100, lat=1.5) for j in range(8)],
    ]
    scores = [
        [1.0] * 8,
        [0.0] * 6 + [1.0, 1.0],
        [0.9, 0.9, 0.9, 0.9, 0.6, 0.6, 0.8, 0.8],
        [1.0, 0.2, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
    ]
    pre = precompute_full_depth_states(paths, scores, 8, cluster_mode="v2_online", angle_mode="strict")
    for pname, p_cps, tau_v in (
        ("K2_then_Exact_Stop", (2, 4, 6, 8), 0.195),
        ("Exact_Stop", (2, 4, 6, 8), 0.209),
        ("S", (2, 4, 6, 8), 0.195),
        ("P", (2, 4, 6, 8), 0.260),
    ):
        pol = PolicySpec(pname, p_cps, 8, het_tier1_agree=True, shrink_m=1.0)
        cfg = DecisionConfig(tau=tau_v)
        d_cps = (2, 3, 4, 5, 6, 7, 8)
        for b_cap in (2, 4):
            stat = compute_protocol_safe_static_schedule(
                8, pol, cfg, checkable_depths=d_cps, max_batch_size=b_cap
            )
            sched = stat["schedule"]
            assert sum(sched) == 8
            assert all(1 <= s <= b_cap for s in sched)
            for seq, ws in zip(paths, scores, strict=True):
                res = simulate_fixed_batch_schedule_path(
                    seq, ws, pol, cfg, batch_schedule=sched, checkable_depths=d_cps
                )
                assert res["extra_calls"] == 0, f"Protocol-safe static overshot on {pname} B={b_cap}: {res}"

            dec = decompose_adaptive_vs_static_advantage(
                paths,
                scores,
                pol,
                cfg,
                checkable_depths=d_cps,
                max_batch_size=b_cap,
                precomputed=pre,
                protocol_safe_static=stat,
            )
            assert dec["static_extra_calls_total"] == 0
            assert dec["max_adapt_identity_err"] < 1e-12
            assert dec["max_stat_identity_err"] < 1e-12
            assert dec["max_decomposition_err"] < 1e-12
            assert dec["protocol_tight_bound_violations"] == 0


def test_prefix_margin_profile_and_collapse_counterexample() -> None:
    # Homogeneous PRM-free collapse at k=2 under P (with het_tier1_agree=False, all exit at k=2):
    # Delta R = 0 identically and Het_{b*} = 0.
    paths = [
        [_mk("A", side="A", tokens=100, lat=1.0) for _ in range(8)],
        [_mk("C" if j == 0 else "D", side="A", tokens=100, lat=1.0) for j in range(8)],
    ]
    scores = [[1.0] * 8, [1.0] * 8]
    pol_p_hom = PolicySpec("P", (2, 4, 6, 8), 8, het_tier1_agree=False, shrink_m=1.0)
    cfg = DecisionConfig(tau=0.25)
    dec = decompose_adaptive_vs_static_advantage(
        paths, scores, pol_p_hom, cfg, checkable_depths=(2, 3, 4, 5, 6, 7, 8), max_batch_size=4
    )
    assert dec["mean_k_used"] <= 8.0
    assert dec["max_adapt_identity_err"] < 1e-12
    assert dec["protocol_tight_bound_violations"] == 0

    # Check margin profile on explicit length-2 non-halted trace under K2_then_Exact_Stop
    seq2 = [_make_trace("A", side="A"), _make_trace("B", side="B")]
    st2 = build_prefix_state(seq2, [1.0, 1.0], horizon=8, k=2, cluster_mode="legacy")
    prof = compute_prefix_margin_profile(
        st2,
        8,
        PolicySpec("K2_then_Exact_Stop", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0),
        DecisionConfig(tau=0.20),
        checkable_depths=(2, 3, 4, 5, 6, 7, 8),
        max_batch_size=4,
    )
    assert not prof["already_stopped"]
    assert prof["u_star"] >= prof["b_star"] >= 1
    assert prof["u_star"] == min(prof["s_acc"], prof["s_rej"])


def test_empirical_kernel_high_horizon_scaling_smoke() -> None:
    paths = [
        [_mk("A" if j % 3 != 0 else "B", side="A" if j % 2 == 0 else "B", tokens=50, lat=1.0 + j) for j in range(8)],
        [_mk("A" if j < 5 else None, side="A" if j % 2 == 0 else "B", tokens=50, lat=2.0) for j in range(8)],
        [_mk("A", side="A" if j % 2 == 0 else "B", tokens=50, lat=1.5) for j in range(8)],
    ]
    scores = [
        [0.8, 0.9, 0.2, 0.85, 0.7, 0.6, 0.9, 0.8],
        [0.9, 0.8, 0.7, 0.9, 0.8, 0.0, 0.0, 0.0],
        [0.4, 0.4, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
    ]
    res = run_empirical_kernel_high_horizon_scaling(
        paths,
        scores,
        horizons=(8, 12),
        batch_caps=(2, 4),
        policy_specs=(("Exact_Stop", 0.209011, True),),
        seed=123,
    )
    assert res["tier"] == "tier2_empirical_kernel_resampled"
    assert len(res["rows"]) == 4
    for row in res["rows"]:
        assert row["max_identity_err"] < 1e-12
        assert row["tight_bound_violations"] == 0
        assert row["r_adapt_mean"] <= row["r_safe_static_mean"] + 1e-12


def test_protocol_safe_static_p_delayed_mass_regression() -> None:
    """Native compute_protocol_safe_static_schedule must keep 0 overshoot on P at tau=0.259829."""
    pol = PolicySpec("P", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0)
    cfg = DecisionConfig(tau=0.259829)
    d_cps = (2, 3, 4, 5, 6, 7, 8)
    stat = compute_protocol_safe_static_schedule(8, pol, cfg, checkable_depths=d_cps, max_batch_size=4)
    assert stat["per_depth_safe_step"][4]["b_stat_safe"] == 1
    assert stat["schedule"] == [2, 1, 1, 1, 1, 1, 1]

    # Delayed-mass path modeled on DevMath-711 #72: holds at k=2,3,4 then stops at k=5.
    seq = [
        _mk("A", side="A"),
        _mk("B", side="B"),
        _mk(None, side="A"),
        _mk("A", side="A"),
        _mk("A", side="B"),
        _mk("A", side="A"),
        _mk("A", side="B"),
        _mk("A", side="A"),
    ]
    ws = [0.85, 0.20, 0.0, 0.90, 0.95, 1.0, 1.0, 1.0]
    res = simulate_fixed_batch_schedule_path(
        seq, ws, pol, cfg, batch_schedule=stat["schedule"], checkable_depths=d_cps
    )
    assert res["extra_calls"] == 0
