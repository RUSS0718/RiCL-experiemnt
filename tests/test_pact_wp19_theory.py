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
    certify_prefix_stopping,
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

    # Scope errors for out-of-domain checkpoints
    with pytest.raises(ValueError, match="requires k >= 2"):
        certify_prefix_stopping(
            build_prefix_state([_tr("A")], [1.0], horizon=6, k=1, cluster_mode="legacy"),
            PolicySpec("K2_then_Exact_Stop", (2, 4, 6), 6),
            cfg_p,
        )
    with pytest.raises(ValueError, match="odd k >= 3"):
        certify_prefix_stopping(
            build_prefix_state([_tr("A"), _tr("A")], [1.0, 1.0], horizon=6, k=2, cluster_mode="legacy"),
            PolicySpec("S", (2, 4, 6), 6),
            cfg_s,
        )


def test_e1_executable_theorem_suite_p1_t1_t2_t3_p2() -> None:
    rep = verify_p1_t1_t2_t3_p2_suite(n_random_trials=600, seed=77)
    assert rep["P1_one_step_stability"]["mismatches"] == 0
    assert rep["T1_T2_decision_equivalence_and_earliest_stop"]["exhaustive_oracle_mismatches"] == 0
    assert rep["T1_T2_decision_equivalence_and_earliest_stop"]["soundness_or_t2_mismatches"] == 0
    assert rep["T3_feasible_region_inclusion"]["verified"] is True
    assert rep["P2_strict_expansion_and_counterexamples"]["p2b_rethresholding_reverse_harm_counterexample_verified"] is True


def test_e1_general_lossless_odd_certificates_zero_mismatch_all_parents() -> None:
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
    for pname, cps, odds, h in (
        ("P", (2, 4, 6, 8), (3, 5, 7), 8),
        ("S", (2, 4, 6, 8), (3, 5, 7), 8),
        ("Exact_Stop", (2, 4, 6), (3, 5), 6),
        ("K2_then_Exact_Stop", (2, 4, 6, 8), (3, 5, 7), 8),
    ):
        sub_paths = [p[:h] for p in paths]
        sub_ws = [w[:h] for w in scores]
        base = evaluate_policy_grid_p0(
            sub_paths, sub_ws, cps, h, taus, pname, pids=pids, refs=refs
        )
        odd = evaluate_lossless_odd_certificate_general_p0(
            sub_paths,
            sub_ws,
            taus,
            parent_policy_name=pname,
            horizon=h,
            even_checkpoints=cps,
            odd_checkpoints=odds,
            pids=pids,
            refs=refs,
            base_parent_arm=base,
        )
        assert odd["integrity"]["output_mismatches"] == 0
        assert np.all(odd["tok"] <= base["tok"] + 1e-12)
        assert odd["integrity"]["problem_union_saved_count"] >= 0
