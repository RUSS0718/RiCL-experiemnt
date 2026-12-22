"""Offline unit tests for WP21 Stage 4.8 theory unification, sufficiency/minimality, and positioning."""

from __future__ import annotations

import json
import math

import pytest

from sharppar.parallel.external_parallel import (
    compute_esc_max_safe_batch,
    compute_reas_max_safe_batch,
    compute_reas_minimax_l1b_batch,
)
from sharppar.parallel.formal_theory_wp21 import (
    predict_l1b_vs_bstar_separation_analytical,
    verify_analytical_phase_transition_on_states,
)
from sharppar.parallel.information_lattice import compute_level1b_minimax_leader_only_batch
from sharppar.parallel.policy_engine import DecisionConfig, PolicySpec, build_prefix_state
from sharppar.parallel.sharp_parallel import (
    compute_max_safe_batch_from_state,
    evaluate_certified_depth_decision,
)
from sharppar.parallel.stopping_theory import _make_trace
from sharppar.parallel.wp21_p0_theory_hardening import (
    VOTELOCK_MODES,
    build_symmetry_reduced_prefix_dag,
    compute_level1b_history_reachable_batch,
    compute_votelock_history_reachable_l1b_batch,
    compute_votelock_strict_no_tie_max_safe_batch,
    solve_alive_dag_and_tree_tmin,
)
from sharppar.parallel.wp21_theory_unification import (
    BayesStopConfig,
    TopLOnlineTracker,
    build_p1c_positioning_matrix,
    build_top_l_recursive_ambush_counterexamples,
    classify_pact_bstar_binding_reason,
    predict_votelock_l1b_vs_bstar_separation_analytical,
    run_p0b_readout_sufficiency_and_minimality_audit,
    run_p1c_bayes_l3_vs_bstar,
    run_p1c_votelock_cross_failure_and_inclusion,
    simulate_bayes_stop_path,
    verify_arbitrary_l_labeled_ambush_separation,
    verify_bayes_stop_h_le_6_oracle,
    verify_recursive_right_congruence_and_cardinalities,
)


def _tr(ans: str | None, *, side: str = "deepseek", wall: float = 10.0, toks: int = 1000, correct: bool = False) -> dict[str, object]:
    return {
        "extracted_answer": ans,
        "side": side,
        "latency_s": float(wall),
        "total_tokens": int(toks),
        "is_length_truncated": ans is None,
        "correct": bool(correct),
    }


def test_p0a_unified_history_reachable_analytical_and_s_sparse_035_spurious_fix() -> None:
    # 1. S_sparse(tau=0.35) history-constrained state at k=8, W1=5.0, W2=2.0:
    # Legacy single-depth L1b gives w2_lb=0 -> b_l1b=1 -> SPURIOUS separation vs b*=2.
    # Unified history-reachable analytical discriminator gives w2_lb=2.0 -> b_l1b=2 -> separated=False!
    pol_s = PolicySpec("S", (2, 4, 6, 12, 18, 24, 32), 32, het_tier1_agree=True, shrink_m=1.0)
    cfg_s = DecisionConfig(tau=0.35)
    d32 = tuple(range(2, 33))
    seq8 = (
        [_tr("A", side="deepseek"), _tr("B", side="glm")]
        + [_tr("A", side="deepseek"), _tr("B", side="glm")]
        + [_tr("A", side="deepseek"), _tr(None, side="glm")]
        + [_tr("A", side="deepseek"), _tr("A", side="glm")]
    )
    ws8 = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    st8 = build_prefix_state(seq8, ws8, horizon=32, k=8, cluster_mode="legacy")
    assert st8.w1 == 5.0 and st8.w2 == 2.0

    ana_new = predict_l1b_vs_bstar_separation_analytical(
        st8, horizon=32, parent_policy=pol_s, config=cfg_s, checkable_depths=d32, max_batch_size=8, history_reachable=True
    )
    ana_old = predict_l1b_vs_bstar_separation_analytical(
        st8, horizon=32, parent_policy=pol_s, config=cfg_s, checkable_depths=d32, max_batch_size=8, history_reachable=False
    )
    act_full = compute_max_safe_batch_from_state(st8, 32, pol_s, cfg_s, checkable_depths=d32, max_batch_size=8)
    act_l1b_new = compute_level1b_history_reachable_batch(8, 5.0, 32, pol_s, cfg_s, checkable_depths=d32, max_batch_size=8)
    act_l1b_old = compute_level1b_minimax_leader_only_batch(8, 5.0, 32, pol_s, cfg_s, checkable_depths=d32, max_batch_size=8)

    assert ana_old["b_l1b_pred"] == act_l1b_old["b_safe"] == 1
    assert ana_old["separated"] is True  # spurious separation from legacy relaxation
    assert ana_new["history_reachable"] is True and ana_new["l1b_reachable"] is True
    assert math.isclose(ana_new["w2_lb"], 2.0, abs_tol=1e-8)
    assert ana_new["b_l1b_pred"] == act_l1b_new["b_safe"] == 2
    assert ana_new["b_full_pred"] == act_full["b_star"] == 2
    assert ana_new["separated"] is False  # spurious separation eliminated

    # 2. k=1 with 1 in D, v0 in (False, True), and slot2_distinct_family reachability
    pol_p1 = PolicySpec("P", (1, 2, 4), 4, het_tier1_agree=True, shrink_m=1.0)
    cfg_p1 = DecisionConfig(tau=0.35)
    st_k1_zero = build_prefix_state([_tr(None)], [0.0], horizon=4, k=1, cluster_mode="legacy")
    ver_new = verify_analytical_phase_transition_on_states(
        [None, st_k1_zero],
        horizon=4,
        parent_policy=pol_p1,
        config=cfg_p1,
        checkable_depths=(1, 2, 3, 4),
        max_batch_size=4,
        slot2_distinct_family=True,
        history_reachable=True,
    )
    ver_old = verify_analytical_phase_transition_on_states(
        [None, st_k1_zero],
        horizon=4,
        parent_policy=pol_p1,
        config=cfg_p1,
        checkable_depths=(1, 2, 3, 4),
        max_batch_size=4,
        slot2_distinct_family=True,
        history_reachable=False,
    )
    assert ver_new["n_mismatches"] == 0 and ver_new["history_reachable"] is True
    assert ver_old["n_mismatches"] == 0 and ver_old["history_reachable"] is False

    # 3. VoteLock analytical discriminator across all 3 tie modes on exhaustive H=6 DAG
    dag6 = build_symmetry_reduced_prefix_dag(6, weight_grid=(0.0, 0.5, 1.0), slot2_distinct_family=False)
    d6 = (1, 2, 3, 4, 5, 6)
    for mode in VOTELOCK_MODES:
        ex_vl = mode == "exact_tie_aware"
        solved = solve_alive_dag_and_tree_tmin(
            dag6, parent_policy=None, config=None, checkable_depths=d6, exact_tie_aware=ex_vl, votelock_mode=mode
        )
        for k in range(6):
            for u in solved["alive"][k]:
                st = dag6.nodes_by_depth[k][u]
                ana = predict_votelock_l1b_vs_bstar_separation_analytical(
                    st, horizon=6, checkable_depths=d6, max_batch_size=6, mode=mode, history_reachable=True
                )
                act_l1b = compute_votelock_history_reachable_l1b_batch(
                    0 if st is None else int(st.k),
                    0.0 if st is None else float(st.w1),
                    6,
                    checkable_depths=d6,
                    max_batch_size=6,
                    mode=mode,
                )
                ora_b = int(solved["t_min_tree"][(k, u)]) - k
                if mode == "strict_no_tie":
                    act_full = compute_votelock_strict_no_tie_max_safe_batch(
                        st, 6, checkable_depths=d6, max_batch_size=6, include_witness=False
                    )["b_star"]
                    assert act_full == ora_b
                assert ana["b_full_pred"] == ora_b
                assert ana["b_l1b_pred"] == act_l1b["b_safe"]
                assert ana["t_min_l1b"] == act_l1b["t_min"]
                assert ana["l1b_reachable"] == act_l1b["history_reachable"]


def test_p0b_three_layers_ambush_votelock_1d_collapse_and_cardinalities() -> None:
    # Layer 2 negative theorem: explicit L+1 cluster ambush for L in {1, 2, 3, 4}
    ambush = build_top_l_recursive_ambush_counterexamples(ls=(1, 2, 3, 4))
    assert ambush["n_ls_verified"] == 4
    assert ambush["all_verified"] is True
    assert ambush["all_trigger_real_overshoot"] is True
    assert ambush["all_trigger_decision_mismatch"] is True

    # Layer 2 positive right-congruence & cardinality ladder
    cong = verify_recursive_right_congruence_and_cardinalities()
    assert cong["q_recursive_exact_rc_collisions"] == 0
    assert cong["i2_rc_collisions"] > 0
    assert cong["i2plus_rc_collisions"] > 0
    assert cong["top2_with_ids_rc_collisions"] > 0
    assert cong["top3_with_ids_rc_collisions"] > 0
    for row in cong["rows"]:
        assert row["card_Q_readout_minimal_global"] <= row["D_size"]
        assert row["card_I_2"] <= row["card_I_2_plus"] <= row["card_Q_recursive_exact"]

    # Layer 1 & 3: Readout sufficiency, VoteLock 1D collapse vs PACT 2D irreducibility
    # Test on H=4 & H=6 DAG directly via focused check + full audit invariant assertions
    dag6 = build_symmetry_reduced_prefix_dag(6, weight_grid=(0.0, 0.5, 1.0), slot2_distinct_family=False)
    # Explicit zero-weight rival boundary in VoteLock(default_eps): [A:0.0, None:0.0] vs [A:0.0, B:0.0]
    st_no_ru = build_prefix_state([_make_trace("A"), _make_trace(None)], [0.0, 0.0], horizon=6, k=2, cluster_mode="legacy")
    st_zero_ru = build_prefix_state([_make_trace("A"), _make_trace("B")], [0.0, 0.0], horizon=6, k=2, cluster_mode="legacy")
    d6 = (1, 2, 3, 4, 5, 6)
    a_no = predict_votelock_l1b_vs_bstar_separation_analytical(
        st_no_ru, horizon=6, checkable_depths=d6, max_batch_size=6, mode="default_eps"
    )
    a_ru = predict_votelock_l1b_vs_bstar_separation_analytical(
        st_zero_ru, horizon=6, checkable_depths=d6, max_batch_size=6, mode="default_eps"
    )
    assert st_no_ru.w1 == st_zero_ru.w1 == 0.0 and st_no_ru.w2 == st_zero_ru.w2 == 0.0
    assert a_no["b_full_pred"] == 2 and a_ru["b_full_pred"] == 3  # has_runner_up separates default_eps under w2==0

    # Verify full P0-B audit (uses cached DAGs; fast on H=4,6,8)
    p0b = run_p0b_readout_sufficiency_and_minimality_audit(dag_cache={(6, (0.0, 0.5, 1.0), False): dag6})
    assert p0b["i2_positive_regime_k_ge_2_collisions"] == 0
    assert p0b["i2plus_exact_tie_k_ge_2_collisions"] == 0
    assert p0b["i2plus_1_all_k_collisions"] == 0
    assert p0b["votelock_strict_no_tie_1d_gap_collisions"] == 0
    assert p0b["votelock_exact_tie_aware_1d_gap_plus_collisions"] == 0
    assert p0b["votelock_default_eps_posw_1d_gap_plus_collisions_without_has_ru"] > 0
    assert p0b["votelock_default_eps_1d_gap_plus_ru_collisions"] == 0
    for pol_name in ("P", "S", "Exact_Stop", "K2_then_Exact_Stop"):
        assert p0b["pact_threshold_1d_gap_plus_ru_collisions_by_policy"][pol_name] > 0
    for abk in ("drop_k", "drop_w1", "I_1_drop_w2", "I_gap_plus_ru"):
        assert p0b["pact_coordinate_ablation_total_collisions"][abk] > 0


def test_p0b_arbitrary_l_labeled_ambush_and_anon_histogram_failure() -> None:
    ls_test = (1, 2, 3, 4, 5, 8, 13, 25, 50)
    for b_cap in (8, 3):
        res = verify_arbitrary_l_labeled_ambush_separation(ls=ls_test, max_batch_size=b_cap)
        assert res["n_ls_verified"] == 9
        assert res["all_verified"] is True
        assert res["all_modes_exact_2_3_split"] is True
        for row in res["rows"]:
            assert row["shared_top_l_match"] is True
            assert row["shared_anon_sorted_histogram_match"] is True
            assert row["labeled_map_distinct"] is True
            assert row["bstar_exact_tie_aware"] == [2, 3]
            assert row["bstar_strict_no_tie"] == [2, 3]
            assert row["bstar_default_eps"] == [2, 3]
    with pytest.raises(ValueError):
        verify_arbitrary_l_labeled_ambush_separation(ls=(1, 2), max_batch_size=2)


def test_reas_gain_beyond_w2_uses_wtot_and_nvalid() -> None:
    # Both prefixes have identical (k=4, W_1=2, W_2=1) yet diverge under ReASC because
    # compute_reas_max_safe_batch reads (k, W_1, W_tot, n_valid), not W_2:
    #   (A, B, A, None) -> W_tot=3, n_valid=3 -> b*=2
    #   (A, B, A, C)    -> W_tot=4, n_valid=4 -> b*=5
    l1b = compute_reas_minimax_l1b_batch(4, 2.0, 32, allow_k1=False, max_batch_size=8)["b_safe"]
    b_empty = compute_reas_max_safe_batch(4, 2.0, 3.0, 3, 32, allow_k1=False, max_batch_size=8)["b_star"]
    b_c = compute_reas_max_safe_batch(4, 2.0, 4.0, 4, 32, allow_k1=False, max_batch_size=8)["b_star"]
    assert l1b == 1
    assert (b_empty, b_c) == (2, 5)


def test_p1c_votelock_cross_failure_bayes_l3_oracle_and_positioning() -> None:
    # 1. BayesStop_L3 H<=6 exhaustive oracle: 0 mismatch / 0 overshoot
    ora = verify_bayes_stop_h_le_6_oracle()
    assert ora["total_states_checked"] > 200
    assert ora["total_mismatches"] == 0
    assert ora["total_overshoots"] == 0

    # 2. Construct synthetic H=32 mini-pool exercising:
    #    - Problem 0: early k=2 cross-family accept (all "7" correct) -> triggers VoteLock overshoot & BayesStop speedup
    #    - Problem 1: all invalid -> triggers early_reject & n_accepted == 0 edge check
    #    - Problem 2: 4-cluster ambush (C1, C2, C3, C4 then 12x C4) -> triggers real L=3 truncation distortion & overshoot
    p0_seq = [_tr("7", side="deepseek" if i % 2 == 0 else "glm", wall=10.0 + (i % 2) * 15.0, correct=True) for i in range(32)]
    p1_seq = [_tr(None, side="deepseek" if i % 2 == 0 else "glm", wall=12.0, correct=False) for i in range(32)]
    p2_ans = ["C1", "C2", "C3", "C4"] + ["C4"] * 12 + ["C1"] * 16
    p2_seq = [_tr(a, side="deepseek" if i % 2 == 0 else "glm", wall=10.0, correct=(a == "C4")) for i, a in enumerate(p2_ans)]

    paths = [p0_seq, p1_seq, p2_seq]
    scores = [[1.0 if t["extracted_answer"] is not None else 0.0 for t in seq] for seq in paths]
    pre = [
        {k: build_prefix_state(seq[:k], ws[:k], horizon=32, k=k, cluster_mode="legacy") for k in range(1, 33)}
        for seq, ws in zip(paths, scores, strict=True)
    ]
    mini_ds = [
        {
            "name": "Synthetic_Binary",
            "paths": paths,
            "scores": scores,
            "refs": None,
            "horizon": 32,
            "cluster_mode": "legacy",
            "lat_fn": lambda tr: float(tr["latency_s"]),
            "precomputed_states": pre,
        }
    ]

    def _grade(seq: list[dict[str, object]], k_used: int, accepted: bool, canon: str | None, ref: str | None, cm: str) -> bool:
        _ = (ref, cm)
        if not accepted or canon is None:
            return False
        return any(bool(t["correct"]) for t in seq[:k_used] if t["extracted_answer"] == canon)

    # Binding reason check at k=0 on S_sparse(0.45): k=2 cross-family binds
    pol_s = PolicySpec("S", (2, 4, 6, 12, 18, 24, 32), 32, het_tier1_agree=True, shrink_m=1.0)
    br0 = classify_pact_bstar_binding_reason(
        None, horizon=32, parent_policy=pol_s, config=DecisionConfig(tau=0.45), checkable_depths=tuple(range(2, 33)), max_batch_size=8
    )
    assert br0["mechanism"] == "k2_cross_family" and br0["b_star"] == 2

    # VoteLock cross-failure & positive inclusion
    vl_res = run_p1c_votelock_cross_failure_and_inclusion(mini_ds, grade_fn=_grade)
    assert vl_res["total_bstar_overshoots"] == 0
    assert vl_res["max_votelock_overshoot_prob_rate"] > 0.5  # VoteLock severely overshoots PACT/external rules
    for row in vl_res["cross_rows"]:
        bind_sum = sum(
            float(row[f"bind_{m}_pct"])
            for m in ("early_reject", "tau_accept", "k2_cross_family", "sparse_C_lookahead", "plurality_lock", "horizon")
        )
        assert abs(bind_sum - 100.0) <= 0.1

    # BayesStop_L3 simulation & L=3 truncation online risk
    cfg_dp = BayesStopConfig("BayesStop_L3_DP_test", l_cap=3, alpha=0.5, alpha_tail=0.5, mode="dp_cost", cost=0.01)
    sim_p0 = simulate_bayes_stop_path(p0_seq, 32, cfg_dp, max_batch_size=8, cluster_mode="legacy")
    assert sim_p0["bstar"]["extra_calls"] == 0
    assert sim_p0["fixed_batch"]["extra_calls"] > 0
    assert sim_p0["bstar"]["n_rounds"] < sim_p0["serial"]["n_rounds"]

    bayes_res = run_p1c_bayes_l3_vs_bstar(mini_ds, grade_fn=_grade)
    assert bayes_res["pooled_140_binary_summary"]["ge_4_clusters_probs"] == 1
    assert bayes_res["pooled_140_binary_summary"]["rank_ge4_to_top2_probs"] == 1
    assert bayes_res["l3_truncation_total_w1_w2_distorted_states"] > 0
    assert bayes_res["l3_truncation_total_decision_mismatch_probs"] > 0

    # Verify TopLOnlineTracker(3) directly discards 4th cluster C4
    tk = TopLOnlineTracker(3)
    for c in ("C1", "C2", "C3", "C4", "C4"):
        tk.update(c, 1.0, valid=True)
    st_hat = tk.to_prefix_state(32)
    assert st_hat is not None and st_hat.w1 == 1.0  # missed both C4 votes!

    # Check n_accepted == 0 -> selective_risk_pct is None & strict allow_nan=False JSON serialization
    all_invalid_ds = [
        {
            "name": "AllInvalid_Binary",
            "paths": [p1_seq],
            "scores": [[0.0] * 32],
            "refs": None,
            "horizon": 32,
            "cluster_mode": "legacy",
            "lat_fn": lambda tr: float(tr["latency_s"]),
            "precomputed_states": [pre[1]],
        }
    ]
    vl_inv = run_p1c_votelock_cross_failure_and_inclusion(all_invalid_ds, grade_fn=_grade)
    for inc in vl_inv["inclusion_rows"]:
        assert inc["cov_pct"] == 0.0 and inc["selective_risk_pct"] is None

    # Positioning matrix has all 8 formal dimensions and serializes with allow_nan=False
    mat = build_p1c_positioning_matrix(
        p0a_summary={"total_states_checked": 100, "total_unified_mismatches": 0},
        p0b_readout={
            "pact_threshold_1d_gap_plus_ru_collisions_by_policy": {"P": 1, "S": 2},
            "votelock_strict_no_tie_1d_gap_collisions": 0,
        },
        p0b_ambush={"n_ls_verified": 4},
        p0b_congruence={"top3_with_ids_rc_collisions": 10},
        p1c_votelock=vl_res,
        p1c_bayes=bayes_res,
    )
    assert len(mat) == 8
    dumped = json.dumps({"mat": mat, "vl": vl_inv}, allow_nan=False)
    assert "NaN" not in dumped


def test_theory_boundary_witnesses_c1_c3_c4() -> None:
    # C1: Exact_Stop (H=7, k=4, T=3, B=3, D={1..7}) -> weaker runner-up yields smaller safe batch.
    d7 = tuple(range(1, 8))
    pol_c1 = PolicySpec("Exact_Stop", d7, 7, het_tier1_agree=False, shrink_m=0.0)
    cfg_c1 = DecisionConfig(tau=3.0 / 7.0)
    st_w2_0 = build_prefix_state(
        [_make_trace("A"), _make_trace("A"), _make_trace(None), _make_trace(None)],
        [1.0, 1.0, 0.0, 0.0],
        horizon=7,
        k=4,
        cluster_mode="legacy",
    )
    st_w2_2 = build_prefix_state(
        [_make_trace("A"), _make_trace("A"), _make_trace("B"), _make_trace("B")],
        [1.0, 1.0, 1.0, 1.0],
        horizon=7,
        k=4,
        cluster_mode="legacy",
    )
    b_w2_0 = compute_max_safe_batch_from_state(
        st_w2_0, 7, pol_c1, cfg_c1, checkable_depths=d7, max_batch_size=3, slot2_distinct_family=False
    )
    b_w2_2 = compute_max_safe_batch_from_state(
        st_w2_2, 7, pol_c1, cfg_c1, checkable_depths=d7, max_batch_size=3, slot2_distinct_family=False
    )
    l1b_c1 = compute_level1b_history_reachable_batch(
        4, 2.0, 7, pol_c1, cfg_c1, checkable_depths=d7, max_batch_size=3, slot2_distinct_family=False
    )
    ana_c1 = predict_l1b_vs_bstar_separation_analytical(
        st_w2_2, horizon=7, parent_policy=pol_c1, config=cfg_c1, checkable_depths=d7, max_batch_size=3, slot2_distinct_family=False
    )
    assert b_w2_0["t_min"] == 5 and b_w2_0["b_star"] == 1
    assert b_w2_2["t_min"] == 6 and b_w2_2["b_star"] == 2
    assert l1b_c1["w2_lb_used"] == 0.0 and l1b_c1["b_safe"] == 1
    assert ana_c1["separated"] is True and ana_c1["b_l1b_pred"] == 1 and ana_c1["b_full_pred"] == 2
    assert ana_c1["regime"] == "competitive_wedge_separation"

    # C3: Exact_Stop (H=7, T=5, m=0, D={1..7}) -> 3 rounds of post-lock waiting with b* == 1 throughout.
    cfg_c3 = DecisionConfig(tau=5.0 / 7.0)
    seq_c3 = [("A", 1.0)] * 4 + [(None, 0.0)] * 2
    for k_val in (4, 5, 6):
        st_k = build_prefix_state(
            [_make_trace(a) for a, _ in seq_c3[:k_val]],
            [w for _, w in seq_c3[:k_val]],
            horizon=7,
            k=k_val,
            cluster_mode="legacy",
        )
        dec_k = evaluate_certified_depth_decision(st_k, pol_c1, cfg_c3, checkable_depths=d7)
        bs_k = compute_max_safe_batch_from_state(
            st_k, 7, pol_c1, cfg_c3, checkable_depths=d7, max_batch_size=7, slot2_distinct_family=False
        )
        assert dec_k["action"] == "continue"
        assert bs_k["b_star"] == 1

    # C4a: Seq-Select (H=32, B=8, tau=0.45, D=(2..32)) -> greedy-reachable L1 < L2 separation at k=22.
    pol_c4 = PolicySpec("S", (2, 4, 6, 12, 18, 24, 32), 32, het_tier1_agree=True, shrink_m=1.0)
    cfg_c4 = DecisionConfig(tau=0.45)
    d_32 = tuple(range(2, 33))
    cases_c4 = (
        (["A", "B"] * 9 + ["A", "C", "A", "C"], 9.0, 1, "matched_safe_step"),
        (["A", "B"] * 11, 11.0, 2, "competitive_wedge_separation"),
    )
    for ans_seq, exp_w2, exp_bstar, exp_regime in cases_c4:
        tr = [_make_trace(a, side=("A" if i % 2 == 0 else "B")) for i, a in enumerate(ans_seq)]
        wt = [1.0] * len(tr)
        k_cur = 0
        while k_cur < 22:
            st_cur = None if k_cur == 0 else build_prefix_state(tr[:k_cur], wt[:k_cur], horizon=32, k=k_cur, cluster_mode="legacy")
            step_b = int(
                compute_max_safe_batch_from_state(
                    st_cur, 32, pol_c4, cfg_c4, checkable_depths=d_32, max_batch_size=8, slot2_distinct_family=True
                )["b_star"]
            )
            k_cur += step_b
            assert k_cur <= 22
            if k_cur in d_32:
                st_chk = build_prefix_state(tr[:k_cur], wt[:k_cur], horizon=32, k=k_cur, cluster_mode="legacy")
                assert evaluate_certified_depth_decision(st_chk, pol_c4, cfg_c4, checkable_depths=d_32)["action"] == "continue"
        assert k_cur == 22
        st22 = build_prefix_state(tr, wt, horizon=32, k=22, cluster_mode="legacy")
        assert st22.w1 == 11.0 and st22.w2 == exp_w2
        bs22 = compute_max_safe_batch_from_state(
            st22, 32, pol_c4, cfg_c4, checkable_depths=d_32, max_batch_size=8, slot2_distinct_family=True
        )
        l1b22 = compute_level1b_history_reachable_batch(
            22, 11.0, 32, pol_c4, cfg_c4, checkable_depths=d_32, max_batch_size=8, slot2_distinct_family=True
        )
        ana22 = predict_l1b_vs_bstar_separation_analytical(
            st22, horizon=32, parent_policy=pol_c4, config=cfg_c4, checkable_depths=d_32, max_batch_size=8, slot2_distinct_family=True
        )
        assert l1b22["b_safe"] == 1
        assert bs22["b_star"] == exp_bstar
        assert ana22["regime"] == exp_regime

    # C4b: ESC-Sliding (w=3, H=8) requires tail run length beyond (k, W1, W2).
    esc_aabb = compute_esc_max_safe_batch(["A", "A", "B", "B"], [True] * 4, 8, window_size=3, max_batch_size=8, mode="sliding")
    esc_abab = compute_esc_max_safe_batch(["A", "B", "A", "B"], [True] * 4, 8, window_size=3, max_batch_size=8, mode="sliding")
    assert esc_aabb["tail_len"] == 2 and esc_aabb["b_star"] == 1
    assert esc_abab["tail_len"] == 1 and esc_abab["b_star"] == 2
