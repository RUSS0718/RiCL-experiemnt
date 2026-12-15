"""Unit tests for WP19 E1 stopping theory (P1, T1, T2, T3, P2) and lossless odd certificates."""

from __future__ import annotations

import random

import numpy as np
import pytest

from ricl_experiment.pact.baselines_p1 import evaluate_policy_grid_p0
from ricl_experiment.pact.policy_engine import (
    DecisionConfig,
    PolicySpec,
    build_prefix_state,
    replay_path_offline,
)
from ricl_experiment.pact.stopping_theory import (
    assert_prefix_masses_realizable,
    certify_prefix_stopping,
    compute_lossless_saving_bounds,
    evaluate_lossless_certificate_schedule_p0,
    evaluate_lossless_odd_certificate_general_p0,
    exhaustive_suffix_oracle,
    find_diverging_suffix_pair,
    verify_p1_t1_t2_t3_p2_suite,
)


def _tr(ans: str | None, *, side: str = "A", trunc: bool = False, tokens: int = 100, correct: bool | None = None) -> dict:
    row = {
        "extracted_answer": ans,
        "is_length_truncated": bool(trunc or ans is None),
        "skip_prm": bool(trunc or ans is None),
        "side": side,
        "total_tokens": tokens,
    }
    if correct is not None:
        row["correct"] = bool(correct)
    return row


def test_e1_boundary_tie_breaking_earlier_vs_later_and_unseen() -> None:
    pol = PolicySpec("Exact_Stop", (2, 4), 4, shrink_m=1.0)
    cfg = DecisionConfig(tau=0.20, prune_eps=0.0, gap_eps=0.0)

    # Case 1: A appears BEFORE B. At k=3 (r=1), w(A)=1.0, w(B)=0.0 -> B+1 = 1.0 <= 1.0, A wins exact tie -> LOCKED!
    st_earlier_leader = build_prefix_state(
        [_tr("A"), _tr("B"), _tr(None)], [1.0, 0.0, 0.0], horizon=4, k=3, cluster_mode="legacy"
    )
    c1 = certify_prefix_stopping(st_earlier_leader, pol, cfg, exact_tie_aware=True)
    assert c1["action"] == "accept" and c1["canonical_answer"] == "A"
    oracle1 = exhaustive_suffix_oracle([_tr("A"), _tr("B"), _tr(None)], [1.0, 0.0, 0.0], pol, cfg)
    assert oracle1["matched"] and oracle1["reachable_outcomes"] == [(True, "A")]

    # Case 2: B appears BEFORE A. At k=3 (r=1), w(B)=0.0, w(A)=1.0 -> B+1 = 1.0 == w(A), B wins tie -> CONTINUE!
    st_earlier_rival = build_prefix_state(
        [_tr("B"), _tr("A"), _tr(None)], [0.0, 1.0, 0.0], horizon=4, k=3, cluster_mode="legacy"
    )
    c2 = certify_prefix_stopping(st_earlier_rival, pol, cfg, exact_tie_aware=True)
    assert c2["action"] == "continue"
    oracle2 = exhaustive_suffix_oracle([_tr("B"), _tr("A"), _tr(None)], [0.0, 1.0, 0.0], pol, cfg)
    assert oracle2["matched"] and len(oracle2["reachable_outcomes"]) > 1
    pair = find_diverging_suffix_pair([_tr("B"), _tr("A"), _tr(None)], [0.0, 1.0, 0.0], pol, cfg)
    assert pair is not None
    o1 = replay_path_offline([_tr("B"), _tr("A"), _tr(None)] + pair[0], [0.0, 1.0, 0.0] + pair[1], pol, cfg, cluster_mode="legacy")
    o2 = replay_path_offline([_tr("B"), _tr("A"), _tr(None)] + pair[2], [0.0, 1.0, 0.0] + pair[3], pol, cfg, cluster_mode="legacy")
    assert (o1.accepted, o1.canonical_answer) != (o2.accepted, o2.canonical_answer)

    # Case 3: Unseen answer check at k=2, H=4 (r=2): w(A)=1.9 < r=2.0 -> CONTINUE (unseen beats A)!
    st_unseen = build_prefix_state([_tr("A"), _tr("A")], [1.0, 0.9], horizon=4, k=2, cluster_mode="legacy")
    c3 = certify_prefix_stopping(st_unseen, pol, cfg, exact_tie_aware=True)
    assert c3["action"] == "continue"
    pair3 = find_diverging_suffix_pair([_tr("A"), _tr("A")], [1.0, 0.9], pol, cfg)
    assert pair3 is not None
    u1 = replay_path_offline([_tr("A"), _tr("A")] + pair3[0], [1.0, 0.9] + pair3[1], pol, cfg, cluster_mode="legacy")
    u2 = replay_path_offline([_tr("A"), _tr("A")] + pair3[2], [1.0, 0.9] + pair3[3], pol, cfg, cluster_mode="legacy")
    assert (u1.accepted, u1.canonical_answer) != (u2.accepted, u2.canonical_answer)


def test_e1_sequential_p_and_s_exact_iff_and_scope_guards() -> None:
    # For P at k=3, H=8 (k+1=4, m=1): 1-step lock w(A)=2.0, unseen max=1.0 -> suffices even though r=5 > w1!
    pol_p = PolicySpec("P", (2, 4, 6, 8), 8, het_tier1_agree=False, shrink_m=1.0)
    cfg_p = DecisionConfig(tau=0.40, prune_eps=0.0, gap_eps=0.0)
    tr_p = [_tr("A"), _tr("A"), _tr(None)]
    ws_p = [1.0, 1.0, 0.0]
    st_p = build_prefix_state(tr_p, ws_p, horizon=8, k=3, cluster_mode="legacy")
    cp = certify_prefix_stopping(st_p, pol_p, cfg_p, exact_tie_aware=True)
    assert cp["action"] == "accept" and cp["is_exact_iff"]

    # Conservative production guard leaves w1 - w2 == 1.0 as continue while exact accepts later/unseen tie
    tr_tie = [_tr("A"), _tr("A"), _tr("B")]
    ws_tie = [1.0, 1.0, 1.0]
    st_tie = build_prefix_state(tr_tie, ws_tie, horizon=8, k=3, cluster_mode="legacy")
    assert certify_prefix_stopping(st_tie, pol_p, DecisionConfig(tau=0.30, prune_eps=0.0, gap_eps=0.0), exact_tie_aware=True)["action"] == "accept"
    assert certify_prefix_stopping(st_tie, pol_p, DecisionConfig(tau=0.30), exact_tie_aware=False)["action"] == "continue"

    # For S at k=3, H=8 (reachable prefix where k=2 did NOT early-stop: tau=0.45 -> 2.0/4.0 = 0.50 stops; use w=(0.6, 0.0, 1.0) so k=2 continues!)
    pol_s = PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=False, shrink_m=1.0)
    cfg_s = DecisionConfig(tau=0.35, prune_eps=0.0, gap_eps=0.0)
    tr_s = [_tr("A"), _tr(None), _tr("A")]
    ws_s = [0.6, 0.0, 1.0]
    st_s = build_prefix_state(tr_s, ws_s, horizon=8, k=3, cluster_mode="legacy")
    # At k=3: w(A)=1.6, gap=1.6 <= 2.0, s_ub = (1.6+5)/9 = 0.733 >= 0.35 -> CONTINUE, witness flips to unseen!
    assert certify_prefix_stopping(st_s, pol_s, cfg_s, exact_tie_aware=True)["action"] == "continue"
    pair_s = find_diverging_suffix_pair(tr_s, ws_s, pol_s, cfg_s)
    assert pair_s is not None
    o1 = replay_path_offline(tr_s + pair_s[0], ws_s + pair_s[1], pol_s, cfg_s, cluster_mode="legacy")
    o2 = replay_path_offline(tr_s + pair_s[2], ws_s + pair_s[3], pol_s, cfg_s, cluster_mode="legacy")
    assert (o1.accepted, o1.canonical_answer) != (o2.accepted, o2.canonical_answer)

    # Generalized scope: k=1 on K2_then_Exact_Stop and k=2 on S work cleanly without raising Scope errors
    cert_k1_het = certify_prefix_stopping(
        build_prefix_state([_tr("A")], [1.0], horizon=6, k=1, cluster_mode="legacy"),
        PolicySpec("K2_then_Exact_Stop", (2, 4, 6), 6, het_tier1_agree=True),
        cfg_p,
        exact_tie_aware=True,
    )
    assert cert_k1_het["action"] == "continue" and cert_k1_het["next_checkpoint"] == 2
    cert_k1_nohet = certify_prefix_stopping(
        build_prefix_state([_tr("A")], [1.0], horizon=6, k=1, cluster_mode="legacy"),
        PolicySpec("K2_then_Exact_Stop", (2, 4, 6), 6, het_tier1_agree=False),
        DecisionConfig(tau=0.30, prune_eps=0.0, gap_eps=0.0),
        exact_tie_aware=True,
    )
    assert cert_k1_nohet["action"] == "accept" and cert_k1_nohet["accept_branch"] == "early"
    cert_s_k2 = certify_prefix_stopping(
        build_prefix_state([_tr("A"), _tr("A")], [1.0, 1.0], horizon=6, k=2, cluster_mode="legacy"),
        PolicySpec("S", (2, 4, 6), 6, het_tier1_agree=False),
        cfg_s,
        exact_tie_aware=True,
    )
    assert cert_s_k2["next_checkpoint"] == 4 and cert_s_k2["spacing_to_next"] == 2 and cert_s_k2["action"] == "continue"

    # Regression for T2 k=1 het_tier1_agree=True with low tau (later checkpoint would accept all-None)
    tr_k1p = [_tr("B", side="A")]
    ws_k1p = [0.75]
    pol_k1p = PolicySpec("P", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0)
    cfg_k1p = DecisionConfig(tau=0.123, prune_eps=0.0, gap_eps=0.0)
    pair_k1p = find_diverging_suffix_pair(tr_k1p, ws_k1p, pol_k1p, cfg_k1p)
    assert pair_k1p is not None
    ok1 = replay_path_offline(tr_k1p + pair_k1p[0], ws_k1p + pair_k1p[1], pol_k1p, cfg_k1p, cluster_mode="legacy")
    ok2 = replay_path_offline(tr_k1p + pair_k1p[2], ws_k1p + pair_k1p[3], pol_k1p, cfg_k1p, cluster_mode="legacy")
    assert (ok1.accepted, ok1.canonical_answer) != (ok2.accepted, ok2.canonical_answer)

    # Invalid k >= horizon still raises ValueError
    with pytest.raises(ValueError, match="requires k < horizon"):
        certify_prefix_stopping(
            build_prefix_state([_tr("A")] * 6, [1.0] * 6, horizon=6, k=6, cluster_mode="legacy"),
            PolicySpec("S", (2, 4, 6), 6),
            cfg_s,
        )


def test_p0_1_realizability_and_witness() -> None:
    assert_prefix_masses_realizable(4, {"A": 2.6, "B": 1.0})
    with pytest.raises(ValueError, match="exceeding k=4"):
        assert_prefix_masses_realizable(4, {"A": 2.6, "B": 1.4})
    with pytest.raises(ValueError, match="Total prefix mass"):
        assert_prefix_masses_realizable(2, {"A": 1.2, "B": 1.2})
    with pytest.raises(ValueError, match="must be in"):
        assert_prefix_masses_realizable(3, {"A": -0.1})

    rep = verify_p1_t1_t2_t3_p2_suite(n_random_trials=20, seed=77, include_extended_audits=False)
    p1 = rep["P1_one_step_stability"]
    assert p1["mismatches"] == 0
    w_nref = p1["p1_holds_while_s_does_not_refire_next_step"]
    w_gap = p1["p1_s_support_ok_gap_fails_witness"]
    assert w_nref["prefix_masses"] == {"A": 2.6, "B": 1.0}
    assert w_nref["masses_after_k5"] == {"A": 2.6, "B": 2.0}
    assert w_nref["support_k5_ge_tau"] is True
    assert w_nref["s_denom_k5_plus1_ge_tau"] is False
    assert w_nref["s_gap_still_gt_1"] is False
    assert w_gap["support_still_ge_tau"] is True
    assert w_gap["s_gap_at_k5_gt_1"] is False


def test_p0_2_sparse_2_4_8_counterexample_and_arbitrary_schedules() -> None:
    # User's 2 -> 4 -> 8 counterexample at k=5:
    # At k=4, w_A=2.65, w_B=1.0 -> 2.65/6 = 0.4417 < 0.45 so S continues past k=4!
    # At k=5, w_A=3.65, w_B=1.0 (gap=2.65 > 2.0, 3.65/8 = 0.456 >= 0.45):
    # old buggy S certificate wrongly accepted at k=5, whereas c_next=8 (d=3) and 3 steps of B give w_B=4.0 > 3.65!
    pol_248 = PolicySpec("S", (2, 4, 8), 8, het_tier1_agree=True, shrink_m=1.0)
    cfg_248 = DecisionConfig(tau=0.45, prune_eps=0.0, gap_eps=0.0)
    tr_248 = [_tr("A"), _tr("B"), _tr("A"), _tr("A"), _tr("A")]
    ws_248 = [1.0, 1.0, 1.0, 0.65, 1.0]
    st_248 = build_prefix_state(tr_248, ws_248, horizon=8, k=5, cluster_mode="legacy")
    cert_248 = certify_prefix_stopping(st_248, pol_248, cfg_248, exact_tie_aware=True)
    assert cert_248["next_checkpoint"] == 8 and cert_248["spacing_to_next"] == 3
    assert cert_248["action"] == "continue"
    oracle_248 = exhaustive_suffix_oracle(tr_248, ws_248, pol_248, cfg_248, weight_grid=(0.0, 1.0), extra_unseen=("__U1__",))
    assert oracle_248["matched"] is True and oracle_248["oracle_constant"] is False

    # At k=6 on (2, 4, 8): w_A=4.0, w_B=2.0 (A earlier, r=2): B+2=4.0 <= 4.0 so A is terminal-locked!
    tr_lock = [_tr("A"), _tr("B"), _tr("A"), _tr("B"), _tr("A"), _tr("A")]
    ws_lock = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    st_lock = build_prefix_state(tr_lock, ws_lock, horizon=8, k=6, cluster_mode="legacy")
    cert_lock = certify_prefix_stopping(st_lock, pol_248, DecisionConfig(tau=0.40, prune_eps=0.0, gap_eps=0.0), exact_tie_aware=True)
    assert cert_lock["action"] == "accept" and cert_lock["accept_branch"] == "terminal"

    # Sparse schedules across all policies match exhaustive_suffix_oracle with 0 mismatches
    sparse_cases = [
        ("S", (2, 6, 8), 8, [("A", 1.0), ("B", 0.0), ("A", 1.0), ("A", 1.0), ("A", 1.0)], 0.35),
        ("P", (2, 6, 8), 8, [("A", 1.0), ("B", 0.0), ("A", 1.0), ("B", 0.5), ("A", 0.5)], 0.35),
        ("Exact_Stop", (1, 4, 6), 6, [("A", 0.0), ("B", 0.0), ("A", 1.0)], 0.30),
        ("K2_then_Exact_Stop", (2, 4, 6), 6, [("A", 0.9), ("B", 0.1), ("A", 0.8), ("A", 0.8)], 0.35),
        ("S", (3, 6), 6, [("A", 1.0), ("B", 0.5), ("A", 0.5), ("A", 0.5)], 0.25),
    ]
    for pname, cps, h, seq, tau in sparse_cases:
        tr = [_tr(c) for c, _ in seq]
        ws = [float(w) for _, w in seq]
        pol = PolicySpec(pname, cps, h, het_tier1_agree=False, shrink_m=1.0)
        cfg = DecisionConfig(tau=tau, prune_eps=0.0, gap_eps=0.0)
        rep = exhaustive_suffix_oracle(tr, ws, pol, cfg, weight_grid=(0.0, 1.0), extra_unseen=("__U1__",))
        assert rep["matched"] is True, f"Sparse oracle mismatch on {pname} {cps}: {rep}"


def test_e1_executable_theorem_suite_p1_t1_t2_t3_p2() -> None:
    rep = verify_p1_t1_t2_t3_p2_suite(n_random_trials=600, seed=77, include_extended_audits=True)
    assert rep["P1_one_step_stability"]["mismatches"] == 0
    assert rep["T1_T2_decision_equivalence_and_earliest_stop"]["exhaustive_oracle_mismatches"] == 0
    assert rep["T1_T2_decision_equivalence_and_earliest_stop"]["soundness_or_t2_mismatches"] == 0
    assert rep["T1_T2_decision_equivalence_and_earliest_stop"]["exhaustive_h_le_6_suite"]["oracle_mismatches"] == 0
    assert rep["T1_T2_decision_equivalence_and_earliest_stop"]["exhaustive_h_le_6_suite"]["t2_mismatches"] == 0
    assert rep["T1_T2_decision_equivalence_and_earliest_stop"]["large_horizon_and_conservative_audit"]["exact_mismatches"] == 0
    assert rep["T1_T2_decision_equivalence_and_earliest_stop"]["large_horizon_and_conservative_audit"]["conservative_false_early_stops"] == 0
    assert rep["T3_feasible_region_inclusion"]["verified"] is True
    assert rep["T4_lossless_saving_bounds"]["verified"] is True
    assert rep["P2_strict_expansion_and_counterexamples"]["p2b_rethresholding_reverse_harm_counterexample_verified"] is True


def test_t2_user_near_tie_h5_counterexample_all_policies() -> None:
    """Permanent regression for user's H=5 near-tie witness (0.4999999999 vs 0.5000000001)."""
    tr = [_tr("B"), _tr("A"), _tr("A"), _tr("C")]
    ws = [0.4999999999, 1.0, 0.5, 0.5000000001]
    cfg = DecisionConfig(tau=0.20, prune_eps=0.0, gap_eps=0.0)
    for pname in ("Full", "Exact_Stop", "K2_then_Exact_Stop", "P", "S"):
        pol = PolicySpec(pname, (5,), 5, het_tier1_agree=False, shrink_m=1.0)
        st = build_prefix_state(tr, ws, horizon=5, k=4, cluster_mode="legacy")
        cert = certify_prefix_stopping(st, pol, cfg, exact_tie_aware=True)
        assert cert["action"] == "continue", f"{pname} should continue at k=4"
        pair = find_diverging_suffix_pair(tr, ws, pol, cfg)
        assert pair is not None
        assert pair[2][0]["extracted_answer"] == "C", f"{pname} witness chose {pair[2][0]}"
        o1 = replay_path_offline(tr + pair[0], ws + pair[1], pol, cfg, cluster_mode="legacy")
        o2 = replay_path_offline(tr + pair[2], ws + pair[3], pol, cfg, cluster_mode="legacy")
        assert (o1.accepted, o1.canonical_answer) == (True, "A")
        assert (o2.accepted, o2.canonical_answer) == (True, "C")


def test_e1_general_lossless_odd_certificates_and_t4_bounds_all_schedules() -> None:
    rng = random.Random(101)
    paths = []
    scores = []
    refs = []
    pids = []
    for i in range(36):
        seq = []
        ws = []
        gold = "42"
        for s_idx in range(8):
            side = "A" if s_idx % 2 == 0 else "B"
            ans = gold if rng.random() < 0.65 else str(rng.choice((7, 13, 42)))
            trunc = rng.random() < 0.1
            if trunc:
                ans = None
            w = 0.0 if ans is None else round(rng.uniform(0.1, 0.99), 3)
            seq.append(_tr(ans, side=side, trunc=trunc, tokens=200 + 20 * s_idx, correct=(ans == gold)))
            ws.append(w)
        paths.append(seq)
        scores.append(ws)
        refs.append(gold)
        pids.append(f"prob_{i}")

    taus = [0.25, 0.40, 0.55, 0.70]
    for pname, cps, extras, h in (
        ("P", (2, 4, 6, 8), (3, 5, 7), 8),
        ("S", (2, 4, 6, 8), (3, 5, 7), 8),
        ("Exact_Stop", (2, 4, 6), (3, 5), 6),
        ("K2_then_Exact_Stop", (2, 4, 6, 8), (3, 5, 7), 8),
        ("S", (2, 4, 8), (3, 5, 6, 7), 8),
        ("P", (2, 6, 8), (3, 4, 5, 7), 8),
        ("K2_then_Exact_Stop", (2, 4, 5), (3,), 5),
        ("Exact_Stop", (1, 4, 6), (2, 3, 5), 6),
        ("Full", (6,), (3, 4, 5), 6),
    ):
        sub_paths = [p[:h] for p in paths]
        sub_ws = [w[:h] for w in scores]
        base = evaluate_policy_grid_p0(
            sub_paths, sub_ws, cps, h, taus, pname, pids=pids, refs=refs
        )
        sched = evaluate_lossless_certificate_schedule_p0(
            sub_paths,
            sub_ws,
            taus,
            parent_policy_name=pname,
            horizon=h,
            parent_checkpoints=cps,
            extra_checkpoints=extras,
            pids=pids,
            refs=refs,
            base_parent_arm=base,
        )
        assert sched["integrity"]["output_mismatches"] == 0
        assert np.all(sched["tok"] <= base["tok"] + 1e-12)
        assert sched["integrity"]["problem_union_saved_count"] >= 0

        for t_i, tau_val in enumerate(taus):
            b = compute_lossless_saving_bounds(
                base["exit_k"][t_i],
                cps,
                h,
                tau_val,
                1.0,
                policy_name=pname,
                extra_checkpoints=extras,
                realized_exit_k=sched["exit_k"][t_i],
            )
            assert b["cross_interval_violations"] == 0
            assert b["bound_violations"] == 0
            assert b["realized_saved_calls"] <= b["theoretical_upper_bound"] + 1e-12

    # Backwards-compatible odd-overlay wrapper
    base_s = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus, "S", pids=pids, refs=refs)
    odd_s = evaluate_lossless_odd_certificate_general_p0(
        paths, scores, taus, parent_policy_name="S", horizon=8, even_checkpoints=(2, 4, 6, 8),
        odd_checkpoints=(3, 5, 7), pids=pids, refs=refs, base_parent_arm=base_s,
    )
    assert odd_s["integrity"]["output_mismatches"] == 0
