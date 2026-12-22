"""Offline unit tests for WP21 P0 formal-theory hardening (P0-1 through P0-4)."""

from __future__ import annotations

import math
import random

from sharppar.parallel.formal_theory_wp21 import predict_l1b_vs_bstar_separation_analytical
from sharppar.parallel.information_lattice import compute_level1b_minimax_leader_only_batch
from sharppar.parallel.policy_engine import DecisionConfig, PolicySpec, build_prefix_state
from sharppar.parallel.sharp_parallel import compute_max_safe_batch_from_state
from sharppar.parallel.stopping_theory import _make_trace
from sharppar.parallel.wp21_p0_theory_hardening import (
    VOTELOCK_MODES,
    build_p0_3_explicit_counterexamples,
    build_symmetry_reduced_prefix_dag,
    compute_level1b_history_reachable_batch,
    compute_level2plus_batch,
    compute_votelock_history_reachable_l1b_batch,
    compute_votelock_strict_no_tie_max_safe_batch,
    compute_votelock_strict_no_tie_static_schedule,
    evaluate_votelock_mode_decision,
    simulate_votelock_mode_path,
    solve_alive_dag_and_tree_tmin,
    verify_votelock_all_modes_oracle,
)


def test_p0_1_history_reachable_l1b_improves_and_is_safe() -> None:
    # 1. Explicit S_sparse(tau=0.35) example where t'=6 in C forces W2>=2 at k=8, W1=5.0
    pol_s = PolicySpec("S", (2, 4, 6, 12, 18, 24, 32), 32, het_tier1_agree=True, shrink_m=1.0)
    cfg_s = DecisionConfig(tau=0.35)
    d32 = tuple(range(2, 33))
    b_old = compute_level1b_minimax_leader_only_batch(
        8, 5.0, 32, pol_s, cfg_s, checkable_depths=d32, max_batch_size=8, slot2_distinct_family=True
    )
    b_new = compute_level1b_history_reachable_batch(
        8, 5.0, 32, pol_s, cfg_s, checkable_depths=d32, max_batch_size=8, slot2_distinct_family=True
    )
    assert b_old["b_safe"] == 1 and b_new["b_safe"] == 2
    assert math.isclose(b_new["w2_lb_used"], 2.0, abs_tol=1e-8) and b_new["history_reachable"] is True

    # 2. Fixed slot2_distinct_family at k=2 when W1 > 1.0 detects unreachable P(tau=0.45) state
    pol_p = PolicySpec("P", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0)
    cfg_p = DecisionConfig(tau=0.45)
    d8 = tuple(range(2, 9))
    b_k2_s2_true = compute_level1b_history_reachable_batch(
        2, 1.5, 8, pol_p, cfg_p, checkable_depths=d8, max_batch_size=8, slot2_distinct_family=True
    )
    b_k2_s2_false = compute_level1b_history_reachable_batch(
        2, 1.5, 8, pol_p, cfg_p, checkable_depths=d8, max_batch_size=8, slot2_distinct_family=False
    )
    assert b_k2_s2_true["history_reachable"] is False
    assert b_k2_s2_false["history_reachable"] is True and b_k2_s2_false["b_safe"] >= 1

    # 3. Exhaustive H=4 ({0, 0.5, 1}) and H=6 ({0, 1}) oracle check: 0 violations
    for h, wgrid, c_cps, d_cps in (
        (4, (0.0, 0.5, 1.0), (2, 4), (2, 3, 4)),
        (6, (0.0, 1.0), (2, 6), (2, 3, 4, 5, 6)),
    ):
        dag = build_symmetry_reduced_prefix_dag(h, weight_grid=wgrid, slot2_distinct_family=True)
        for pname in ("P", "S", "Exact_Stop", "K2_then_Exact_Stop"):
            pol = PolicySpec(pname, c_cps, h, het_tier1_agree=True, shrink_m=1.0)
            cfg = DecisionConfig(tau=0.35)
            for ex in (False, True):
                solved = solve_alive_dag_and_tree_tmin(
                    dag, parent_policy=pol, config=cfg, checkable_depths=d_cps, exact_tie_aware=ex
                )
                kw1_min: dict[tuple[int, float], int] = {}
                for k in range(h):
                    for u in solved["alive"][k]:
                        st = dag.nodes_by_depth[k][u]
                        w1 = 0.0 if st is None else float(st.w1)
                        ora_b = min(h, int(solved["t_min_tree"][(k, u)]) - k)
                        b_closed = int(
                            compute_max_safe_batch_from_state(
                                st,
                                h,
                                pol,
                                cfg,
                                checkable_depths=d_cps,
                                max_batch_size=h,
                                slot2_distinct_family=True,
                                exact_tie_aware=ex,
                                include_witness=False,
                            )["b_star"]
                        )
                        assert b_closed == ora_b
                        if (k, w1) not in kw1_min or ora_b < kw1_min[(k, w1)]:
                            kw1_min[(k, w1)] = ora_b
                for (k, w1), ora_b in kw1_min.items():
                    l1b = compute_level1b_history_reachable_batch(
                        k,
                        w1,
                        h,
                        pol,
                        cfg,
                        checkable_depths=d_cps,
                        max_batch_size=h,
                        slot2_distinct_family=True,
                        exact_tie_aware=ex,
                    )
                    assert l1b["history_reachable"] is True
                    assert int(l1b["b_safe"]) <= ora_b


def test_p0_2_d_supset_c_analytical_discriminator_zero_mismatches() -> None:
    for h, c_cps, d_cps, wgrid in (
        (6, (2, 6), (2, 3, 4, 5, 6), (0.0, 0.5, 1.0)),
        (6, (3, 6), (2, 3, 4, 5, 6), (0.0, 0.5, 1.0)),
    ):
        dag = build_symmetry_reduced_prefix_dag(h, weight_grid=wgrid, slot2_distinct_family=True)
        for pname in ("P", "S", "Exact_Stop", "K2_then_Exact_Stop"):
            pol = PolicySpec(pname, c_cps, h, het_tier1_agree=True, shrink_m=1.0)
            cfg = DecisionConfig(tau=0.35)
            for ex in (False, True):
                solved = solve_alive_dag_and_tree_tmin(
                    dag, parent_policy=pol, config=cfg, checkable_depths=d_cps, exact_tie_aware=ex
                )
                for k in range(h):
                    for u in solved["alive"][k]:
                        st = dag.nodes_by_depth[k][u]
                        ana = predict_l1b_vs_bstar_separation_analytical(
                            st,
                            horizon=h,
                            parent_policy=pol,
                            config=cfg,
                            checkable_depths=d_cps,
                            max_batch_size=h,
                            slot2_distinct_family=True,
                            exact_tie_aware=ex,
                        )
                        act_full = int(
                            compute_max_safe_batch_from_state(
                                st,
                                h,
                                pol,
                                cfg,
                                checkable_depths=d_cps,
                                max_batch_size=h,
                                slot2_distinct_family=True,
                                exact_tie_aware=ex,
                                include_witness=False,
                            )["b_star"]
                        )
                        act_l1b = int(
                            compute_level1b_minimax_leader_only_batch(
                                0 if st is None else int(st.k),
                                0.0 if st is None else float(st.w1),
                                h,
                                pol,
                                cfg,
                                checkable_depths=d_cps,
                                max_batch_size=h,
                                slot2_distinct_family=True,
                                exact_tie_aware=ex,
                            )["b_safe"]
                        )
                        assert int(ana["b_full_pred"]) == act_full
                        assert int(ana["b_l1b_pred"]) == act_l1b

    # Explicit edge cases: k=1 untagged and w2=0 with runner_up_earlier=True
    pol_p = PolicySpec("P", (2, 6), 6, het_tier1_agree=True, shrink_m=1.0)
    st_untag = build_prefix_state([{"extracted_answer": "A", "is_length_truncated": False}], [1.0], horizon=6, k=1, cluster_mode="legacy")
    ana_untag = predict_l1b_vs_bstar_separation_analytical(
        st_untag, horizon=6, parent_policy=pol_p, config=DecisionConfig(tau=0.30), checkable_depths=(2, 3, 4, 5, 6), max_batch_size=6
    )
    act_untag = compute_max_safe_batch_from_state(
        st_untag, 6, pol_p, DecisionConfig(tau=0.30), checkable_depths=(2, 3, 4, 5, 6), max_batch_size=6
    )["b_star"]
    assert int(ana_untag["b_full_pred"]) == int(act_untag)

    pol_ex = PolicySpec("Exact_Stop", (2, 5), 5, het_tier1_agree=False, shrink_m=1.0)
    st_w2_zero_ru = build_prefix_state([_make_trace("B"), _make_trace("A")], [0.0, 1.0], horizon=5, k=2, cluster_mode="legacy")
    ana_ru = predict_l1b_vs_bstar_separation_analytical(
        st_w2_zero_ru, horizon=5, parent_policy=pol_ex, config=DecisionConfig(tau=0.25), checkable_depths=(2, 3, 4, 5), max_batch_size=5, exact_tie_aware=True
    )
    act_ru = compute_max_safe_batch_from_state(
        st_w2_zero_ru, 5, pol_ex, DecisionConfig(tau=0.25), checkable_depths=(2, 3, 4, 5), max_batch_size=5, exact_tie_aware=True
    )["b_star"]
    assert int(ana_ru["b_full_pred"]) == int(act_ru)


def test_p0_3_l2_dichotomy_counterexamples_and_i2plus() -> None:
    # 1. Explicit 4 counterexample families all verified
    cex = build_p0_3_explicit_counterexamples()
    assert cex["n_counterexamples"] == 7
    assert cex["all_verified"] is True

    # 2. Positive Theorem (0 gaps for P/S/Reject_Only when k>=2 and D==C) & I_2^+ (0 gaps under exact_tie_aware)
    dag4 = build_symmetry_reduced_prefix_dag(4, weight_grid=(0.0, 0.5, 1.0), slot2_distinct_family=True)
    for pname in ("P", "S", "Reject_Only"):
        pol = PolicySpec(pname, (2, 4), 4, het_tier1_agree=True, shrink_m=1.0)
        solved = solve_alive_dag_and_tree_tmin(
            dag4, parent_policy=pol, config=DecisionConfig(tau=0.35), checkable_depths=(2, 4), exact_tie_aware=True
        )
        buckets: dict[tuple[int, float, float], set[int]] = {}
        for k in range(2, 4):
            for u in solved["alive"][k]:
                st = dag4.nodes_by_depth[k][u]
                assert st is not None
                buckets.setdefault((k, float(st.w1), float(st.w2)), set()).add(int(solved["t_min_tree"][(k, u)]) - k)
        assert all(len(v) == 1 for v in buckets.values())

    # I_2^+ restores 0-gap sufficiency on Exact_Stop under exact_tie_aware=True on H=6
    dag6 = build_symmetry_reduced_prefix_dag(6, weight_grid=(0.0, 1.0), slot2_distinct_family=False)
    pol_ex = PolicySpec("Exact_Stop", (2, 4, 6), 6, het_tier1_agree=False, shrink_m=1.0)
    solved_ex = solve_alive_dag_and_tree_tmin(
        dag6, parent_policy=pol_ex, config=DecisionConfig(tau=0.25), checkable_depths=(2, 3, 4, 5, 6), exact_tie_aware=True
    )
    i2p_buckets: dict[tuple[int, float, float, bool], set[int]] = {}
    for k in range(2, 6):
        for u in solved_ex["alive"][k]:
            st = dag6.nodes_by_depth[k][u]
            assert st is not None
            b_i2p = int(
                compute_level2plus_batch(
                    k,
                    float(st.w1),
                    float(st.w2),
                    bool(st.runner_up_earlier),
                    6,
                    pol_ex,
                    DecisionConfig(tau=0.25),
                    checkable_depths=(2, 3, 4, 5, 6),
                    max_batch_size=6,
                    slot2_distinct_family=False,
                    exact_tie_aware=True,
                )["b_safe"]
            )
            ora_b = int(solved_ex["t_min_tree"][(k, u)]) - k
            assert b_i2p == ora_b
            i2p_buckets.setdefault((k, float(st.w1), float(st.w2), bool(st.runner_up_earlier)), set()).add(ora_b)
    assert all(len(v) == 1 for v in i2p_buckets.values())


def test_p0_4_votelock_all_modes_oracle_and_paths() -> None:
    ora = verify_votelock_all_modes_oracle()
    assert ora["total_states_checked"] > 1000
    assert ora["total_mismatches"] == 0
    assert ora["total_overshoots"] == 0
    assert ora["total_witness_checks"] > 500
    assert ora["total_witness_failures"] == 0

    # Strict no-tie vs exact_tie_aware separation on H=6 at k=3: [A, A, A] locks at k=3 under exact_tie_aware, continues under strict_no_tie
    d6 = (1, 2, 3, 4, 5, 6)
    st_aaa = build_prefix_state([_make_trace("A")] * 3, [1.0] * 3, horizon=6, k=3, cluster_mode="legacy")
    assert evaluate_votelock_mode_decision(st_aaa, checkable_depths=d6, mode="exact_tie_aware")["action"] == "accept"
    assert evaluate_votelock_mode_decision(st_aaa, checkable_depths=d6, mode="strict_no_tie")["action"] == "continue"

    st_sched = compute_votelock_strict_no_tie_static_schedule(6, checkable_depths=d6, max_batch_size=6)
    assert st_sched["k_min_wc"] == 4

    b_snt = compute_votelock_strict_no_tie_max_safe_batch(None, 6, checkable_depths=d6, max_batch_size=6)
    assert b_snt["b_star"] == 4
    l1b_snt = compute_votelock_history_reachable_l1b_batch(0, 0.0, 6, checkable_depths=d6, max_batch_size=6, mode="strict_no_tie")
    assert l1b_snt["b_safe"] == 4

    rng = random.Random(2026)
    for _ in range(15):
        seq = [_make_trace(rng.choice(["A", "B", "C", None])) for _ in range(8)]
        ws = [0.0 if t["extracted_answer"] is None else rng.choice([0.5, 1.0]) for t in seq]
        for mode in VOTELOCK_MODES:
            sim = simulate_votelock_mode_path(
                seq, ws, 8, checkable_depths=tuple(range(1, 9)), max_batch_size=4, mode=mode, cluster_mode="legacy"
            )
            for arm in ("level0_static", "level1b_hist", "level3_bstar"):
                assert sim[arm]["extra_calls"] == 0
                assert sim[arm]["k_used"] == sim["serial"]["k_used"]
                assert sim[arm]["canonical_answer"] == sim["serial"]["canonical_answer"]
