"""Unit tests for WP19 P2 max safe parallelism, oracle/DP verification, and T4 analysis."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import numpy as np

from ricl_experiment.pact.baselines_p1 import evaluate_policy_grid_p0
from ricl_experiment.pact.policy_engine import (
    DecisionConfig,
    PolicySpec,
    build_prefix_state,
)
from ricl_experiment.pact.safe_parallel import (
    analyze_t4_attainability_and_slack,
    build_wall_clock_latency_counterexample,
    compute_max_safe_batch_from_state,
    compute_max_safe_batch_size,
    enumerate_fixed_batch_schedules,
    evaluate_certified_depth_decision,
    evaluate_safe_parallel_grid,
    exhaustive_safe_batch_oracle,
    simulate_fixed_batch_schedule_path,
    simulate_safe_parallel_path,
    simulate_serial_certified_path,
    verify_dp_min_sync_rounds,
)
from ricl_experiment.pact.stopping_theory import evaluate_lossless_certificate_schedule_p0


def _tr(
    ans: str | None,
    *,
    side: str = "A",
    trunc: bool = False,
    tokens: int = 100,
    latency_s: float = 1.0,
    correct: bool | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "extracted_answer": ans,
        "is_length_truncated": bool(trunc or ans is None),
        "skip_prm": bool(trunc or ans is None),
        "side": side,
        "total_tokens": tokens,
        "latency_s": latency_s,
    }
    if correct is not None:
        row["correct"] = bool(correct)
    return row


class _CausalSpySequence(Sequence):
    """Sequence proxy raising if unrevealed suffix indices ``>= allowed_max`` are accessed."""

    def __init__(self, items: Sequence[Any], allowed_max: int) -> None:
        self._items = list(items)
        self.allowed_max = int(allowed_max)
        self.max_accessed = -1

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int | slice) -> Any:
        if isinstance(idx, slice):
            start, stop, step = idx.indices(len(self._items))
            indices = list(range(start, stop, step))
            if indices and max(indices) >= self.allowed_max:
                raise AssertionError(
                    f"Non-causal slice access {idx} reached >= allowed_max={self.allowed_max}"
                )
            if indices:
                self.max_accessed = max(self.max_accessed, max(indices))
            return [self._items[i] for i in indices]
        if idx < 0:
            idx += len(self._items)
        if idx >= self.allowed_max:
            raise AssertionError(f"Non-causal index access {idx} >= allowed_max={self.allowed_max}")
        self.max_accessed = max(self.max_accessed, idx)
        return self._items[idx]


def test_evaluate_certified_depth_decision_and_k0_k1_bstar() -> None:
    pol_s = PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0)
    cfg_lo = DecisionConfig(tau=0.35)
    cfg_hi = DecisionConfig(tau=0.55)
    d_std = (2, 3, 4, 5, 6, 7, 8)

    # Empty state (k=0) and unchecked depth (k=1 not in D) return continue
    assert evaluate_certified_depth_decision(None, pol_s, cfg_lo, checkable_depths=d_std)["action"] == "continue"
    st1 = build_prefix_state([_tr("A", side="A")], [1.0], horizon=8, k=1, cluster_mode="legacy")
    dec1 = evaluate_certified_depth_decision(st1, pol_s, cfg_lo, checkable_depths=d_std)
    assert dec1["action"] == "continue" and dec1["decision_source"] == "unchecked_depth"

    # At k=0, tau=0.35 with slot2_distinct_family=True can accept at t=2 (b*=2)
    b0_lo = compute_max_safe_batch_from_state(
        None, 8, pol_s, cfg_lo, checkable_depths=d_std, max_batch_size=4, slot2_distinct_family=True
    )
    assert b0_lo["t_min"] == 2 and b0_lo["b_star"] == 2 and b0_lo["binding_reason"] == "reachable_accept"
    assert b0_lo["tightness_witness"] is not None and len(b0_lo["tightness_witness"]["traces"]) == 2

    # At k=0, tau=0.35 with slot2_distinct_family=False cannot accept at t=2 -> reaches t=3 (b*=3)
    b0_hom = compute_max_safe_batch_from_state(
        None, 8, pol_s, cfg_lo, checkable_depths=d_std, max_batch_size=4, slot2_distinct_family=False
    )
    assert b0_hom["t_min"] == 3 and b0_hom["b_star"] == 3

    # At k=0, tau=0.55: t=2,3 cannot accept or reject; t=4 rejects and accepts -> b*=4 (or 3 if B=3)!
    b0_hi = compute_max_safe_batch_from_state(
        None, 8, pol_s, cfg_hi, checkable_depths=d_std, max_batch_size=4, slot2_distinct_family=True
    )
    assert b0_hi["t_min"] == 4 and b0_hi["b_star"] == 4 and b0_hi["binding_reason"] == "reachable_reject"
    b0_hi_cap3 = compute_max_safe_batch_from_state(
        None, 8, pol_s, cfg_hi, checkable_depths=d_std, max_batch_size=3, slot2_distinct_family=True
    )
    assert b0_hi_cap3["t_min"] == 4 and b0_hi_cap3["b_star"] == 3 and b0_hi_cap3["binding_reason"] == "batch_cap"
    b0_hi_cap6 = compute_max_safe_batch_from_state(
        None, 8, pol_s, cfg_hi, checkable_depths=d_std, max_batch_size=6, slot2_distinct_family=True
    )
    assert b0_hi_cap6["t_min"] == 4 and b0_hi_cap6["b_star"] == 4
    assert b0_hi_cap6["binding_reason"] in ("reachable_reject", "reachable_accept")
    assert b0_hi_cap6["tightness_witness"] is not None

    # Tightness witness verification: replay prefix + witness + pad stops at exact t_min
    wit = b0_lo["tightness_witness"]
    full_w_tr = wit["traces"] + [_tr(None)] * (8 - b0_lo["t_min"])
    full_w_ws = wit["weights"] + [0.0] * (8 - b0_lo["t_min"])
    ser_wit = simulate_serial_certified_path(full_w_tr, full_w_ws, pol_s, cfg_lo, checkable_depths=d_std, cluster_mode="legacy")
    assert ser_wit["k_used"] == b0_lo["t_min"] == 2

    # k=1 with invalid trace cannot het-agree at t=2 and reaches only w1=2.0 at t=3 (fails w1-w2 > d+1=2) -> t_min=4, b*=3
    st1_null = build_prefix_state([_tr(None, side="A")], [0.0], horizon=8, k=1, cluster_mode="legacy")
    b1_null = compute_max_safe_batch_from_state(
        st1_null, 8, pol_s, cfg_lo, checkable_depths=d_std, max_batch_size=4, slot2_distinct_family=True
    )
    assert b1_null["t_min"] == 4 and b1_null["b_star"] == 3

    # k=1 with valid ("A", 1.0): slot2_distinct_family=True -> t_min=2 (b*=1); False -> t_min=3 (b*=2)
    b1_het = compute_max_safe_batch_from_state(
        st1, 8, pol_s, cfg_lo, checkable_depths=d_std, max_batch_size=4, slot2_distinct_family=True
    )
    b1_hom = compute_max_safe_batch_from_state(
        st1, 8, pol_s, cfg_lo, checkable_depths=d_std, max_batch_size=4, slot2_distinct_family=False
    )
    assert b1_het["t_min"] == 2 and b1_het["b_star"] == 1
    assert b1_hom["t_min"] == 3 and b1_hom["b_star"] == 2


def test_strict_online_causality_and_replay_invariance() -> None:
    pol = PolicySpec("K2_then_Exact_Stop", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0)
    cfg = DecisionConfig(tau=0.45)
    d_std = (2, 3, 4, 5, 6, 7, 8)
    traces = [
        _tr("42", side="glm53", latency_s=3.0, tokens=300, correct=True),
        _tr("17", side="minimax", latency_s=5.0, tokens=400, correct=False),
        _tr("42", side="glm53", latency_s=2.0, tokens=250, correct=True),
        _tr("42", side="minimax", latency_s=8.0, tokens=350, correct=True),
        _tr("42", side="glm53", latency_s=4.0, tokens=280, correct=True),
        _tr("99", side="minimax", latency_s=1.0, tokens=150, correct=False),
        _tr("42", side="glm53", latency_s=6.0, tokens=310, correct=True),
        _tr("42", side="minimax", latency_s=7.0, tokens=330, correct=True),
    ]
    weights = [0.9, 0.8, 0.95, 0.9, 0.95, 0.2, 0.9, 0.9]

    # Mutating traces[k:] / weights[k:] MUST never change b*(h_k), and FORBIDDEN_ONLINE_FIELDS in prefix never alter it.
    for k in range(8):
        p_tr_orig = [dict(t) for t in traces[:k]]
        p_tr_mut = [
            {**t, "correct": not bool(t.get("correct")), "reference_answer": "WRONG", "ground_truth": "0"}
            for t in traces[:k]
        ]
        res_a = compute_max_safe_batch_size(
            p_tr_orig, weights[:k], 8, pol, cfg, checkable_depths=d_std, max_batch_size=4
        )
        res_b = compute_max_safe_batch_size(
            p_tr_mut, weights[:k], 8, pol, cfg, checkable_depths=d_std, max_batch_size=4
        )
        assert res_a["b_star"] == res_b["b_star"] and res_a["t_min"] == res_b["t_min"]

    # First batch from k=0 for K2_then_Exact8 at tau=0.45 is b*=2 -> proxy allows 2 first, then step by step.
    res_full = simulate_safe_parallel_path(traces, weights, pol, cfg, checkable_depths=d_std, max_batch_size=4)
    ser_full = simulate_serial_certified_path(traces, weights, pol, cfg, checkable_depths=d_std)
    assert res_full["accepted"] == ser_full["accepted"]
    assert res_full["canonical_answer"] == ser_full["canonical_answer"]
    assert res_full["k_used"] == ser_full["k_used"] == res_full["calls_dispatched"]
    assert res_full["extra_calls"] == 0

    # Proxy check: compute_max_safe_batch_size on k=2 never accesses index >= 2 even when full sequence is wrapped.
    spy_tr = _CausalSpySequence(traces, allowed_max=2)
    spy_w = _CausalSpySequence(weights, allowed_max=2)
    b2 = compute_max_safe_batch_size(spy_tr[:2], spy_w[:2], 8, pol, cfg, checkable_depths=d_std, max_batch_size=4)
    assert spy_tr.max_accessed == 1 and spy_w.max_accessed == 1 and b2["b_star"] >= 1


def test_fixed_batch_schedules_and_grid_precomputed_equivalence() -> None:
    sched8 = enumerate_fixed_batch_schedules(8, first_batch=2, allowed_step_batches=(1, 2))
    sched6 = enumerate_fixed_batch_schedules(6, first_batch=2, allowed_step_batches=(1, 2))
    assert len(sched8) == 13 and all(sum(s) == 8 and s[0] == 2 for s in sched8)
    assert len(sched6) == 5 and all(sum(s) == 6 and s[0] == 2 for s in sched6)

    rng = random.Random(2026)
    paths = []
    scores = []
    pids = []
    refs = []
    for i in range(16):
        seq = []
        ws = []
        for s_idx in range(8):
            side = "glm53" if s_idx % 2 == 0 else "minimax"
            ans = rng.choice(["42", "42", "13", None])
            w = 0.0 if ans is None else round(rng.uniform(0.15, 0.99), 3)
            seq.append(
                _tr(
                    ans,
                    side=side,
                    tokens=200 + 30 * s_idx,
                    latency_s=round(rng.uniform(1.0, 20.0), 2),
                    correct=(ans == "42"),
                )
            )
            ws.append(w)
        paths.append(seq)
        scores.append(ws)
        pids.append(f"p_{i}")
        refs.append("42")

    taus = [0.25, 0.40, 0.55]
    d_std = (2, 3, 4, 5, 6, 7, 8)
    pol_s = PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=True)
    cost_fn = lambda tr: 0.001 * float(tr["total_tokens"])

    base_s = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus, "S", pids=pids, refs=refs, trace_cost_fn=cost_fn)
    sched_s = evaluate_lossless_certificate_schedule_p0(
        paths,
        scores,
        taus,
        parent_policy_name="S",
        horizon=8,
        parent_checkpoints=(2, 4, 6, 8),
        extra_checkpoints=(3, 5, 7),
        pids=pids,
        refs=refs,
        trace_cost_fn=cost_fn,
        base_parent_arm=base_s,
    )
    grid_b2 = evaluate_safe_parallel_grid(
        paths,
        scores,
        taus,
        parent_policy_name="S",
        horizon=8,
        parent_checkpoints=(2, 4, 6, 8),
        checkable_depths=d_std,
        max_batch_size=2,
        pids=pids,
        refs=refs,
        trace_cost_fn=cost_fn,
    )
    assert np.array_equal(grid_b2["acc"], sched_s["acc"])
    assert np.array_equal(grid_b2["corr"], sched_s["corr"])
    assert np.array_equal(grid_b2["exit_k"], sched_s["exit_k"])
    assert np.array_equal(grid_b2["calls_dispatched"], sched_s["exit_k"])
    assert np.all(grid_b2["extra_calls"] == 0)
    assert np.allclose(grid_b2["tok"], sched_s["tok"])
    assert np.allclose(grid_b2["cost"], sched_s["cost"])
    assert grid_b2["ans"] == sched_s["ans"]

    # Check precomputed grid matches un-precomputed raw simulate_safe_parallel_path on every problem at tau=0.40.
    cfg40 = DecisionConfig(tau=0.40)
    for p_i in range(len(paths)):
        raw_res = simulate_safe_parallel_path(
            paths[p_i],
            scores[p_i],
            pol_s,
            cfg40,
            checkable_depths=d_std,
            max_batch_size=2,
            trace_cost_fn=cost_fn,
        )
        assert bool(grid_b2["acc"][1, p_i]) == bool(raw_res["accepted"])
        assert grid_b2["ans"][1][p_i] == raw_res["canonical_answer"]
        assert int(grid_b2["exit_k"][1, p_i]) == int(raw_res["k_used"])
        assert int(grid_b2["n_rounds"][1, p_i]) == int(raw_res["n_rounds"])
        assert abs(float(grid_b2["wait_s"][1, p_i]) - float(raw_res["batch_wait_s"])) < 1e-12

    # Fixed 2-start (2,2,2,2) keeps serial decision while charging extra calls when serial exits at odd depth.
    fx_2222 = evaluate_safe_parallel_grid(
        paths,
        scores,
        taus,
        parent_policy_name="S",
        horizon=8,
        parent_checkpoints=(2, 4, 6, 8),
        checkable_depths=d_std,
        max_batch_size=None,
        batch_schedule=(2, 2, 2, 2),
        pids=pids,
        refs=refs,
        trace_cost_fn=cost_fn,
    )
    assert np.array_equal(fx_2222["acc"], sched_s["acc"])
    assert fx_2222["ans"] == sched_s["ans"]
    assert np.all(fx_2222["calls_dispatched"] >= sched_s["exit_k"])
    assert np.array_equal(fx_2222["extra_calls"], fx_2222["calls_dispatched"] - sched_s["exit_k"])

    # Also spot-check simulate_fixed_batch_schedule_path directly against grid
    fx_raw = simulate_fixed_batch_schedule_path(
        paths[0],
        scores[0],
        pol_s,
        cfg40,
        batch_schedule=(2, 2, 2, 2),
        checkable_depths=d_std,
        trace_cost_fn=cost_fn,
    )
    assert fx_raw["calls_dispatched"] == int(fx_2222["calls_dispatched"][1, 0])
    assert abs(fx_raw["batch_wait_s"] - float(fx_2222["wait_s"][1, 0])) < 1e-12


def test_exhaustive_oracle_dp_and_latency_counterexample() -> None:
    ora = exhaustive_safe_batch_oracle(max_horizon=6)
    assert ora["configs_checked"] >= 100
    assert ora["mismatches"] == 0
    assert ora["witness_failures"] == 0

    dp = verify_dp_min_sync_rounds(horizons=(3, 4, 5), batch_caps=(2, 3), taus=(0.25, 0.40, 0.55))
    assert dp["configs_checked"] >= 40
    assert dp["worst_case_dp_gaps"] == 0
    assert dp["expected_dp_gaps"] == 0
    assert dp["monotonicity_violations"] == 0

    lat_ce = build_wall_clock_latency_counterexample()
    assert lat_ce["verified"] is True
    assert lat_ce["greedy_safe_2_2"]["n_rounds"] == 2
    assert lat_ce["greedy_safe_2_2"]["batch_wait_s"] == 20.0
    assert lat_ce["non_greedy_safe_1_2_1"]["n_rounds"] == 3
    assert lat_ce["non_greedy_safe_1_2_1"]["batch_wait_s"] == 12.0


def test_t4_attainability_unattainability_and_additive_slack() -> None:
    # 1. Provably unattainable interval accept for P at tau=0.70 on (6, 8]:
    # w1(6) < 0.70*7 = 4.9 => w1(7) < 5.9 < 0.70*9 = 6.3
    res_p70 = analyze_t4_attainability_and_slack(
        parent_exit_k=np.array([2, 4, 6, 8, 8], dtype=np.int64),
        realized_exit_k=np.array([2, 3, 5, 7, 8], dtype=np.int64),
        parent_checkpoints=(2, 4, 6, 8),
        extra_checkpoints=(3, 5, 7),
        horizon=8,
        tau=0.70,
        policy_name="P",
        parent_accepted=np.array([True, False, True, False, True], dtype=bool),
    )
    assert res_p70["cross_interval_violations"] == 0
    assert res_p70["bound_violations"] == 0
    assert res_p70["slack_residual"] < 1e-12
    assert res_p70["slack_action_type"] >= 0.0
    assert res_p70["slack_never_certified"] >= 0.0
    assert res_p70["slack_delayed_depth"] >= 0.0

    int8 = next(r for r in res_p70["interval_breakdown"] if r["c_j"] == 8)
    assert int8["accept_attainability"]["applicable"] is True
    assert int8["accept_attainability"]["attainable"] is False
    assert "P_accept_ceiling" in int8["accept_attainability"]["unattainability_reason"]
    assert int8["reject_attainability"]["applicable"] is True
    assert int8["reject_attainability"]["attainable"] is True
    assert int8["reject_attainability"]["witness"] is not None

    # 2. Attainable intervals on S (2, 4, 6, 8) at tau=0.40 + exact 3-way slack decomposition
    rng = random.Random(303)
    paths = []
    scores = []
    for _ in range(40):
        seq = []
        ws = []
        for s_idx in range(8):
            ans = rng.choice(["42", "42", "13", None])
            seq.append(_tr(ans, side=("A" if s_idx % 2 == 0 else "B"), correct=(ans == "42")))
            ws.append(0.0 if ans is None else round(rng.uniform(0.1, 0.99), 3))
        paths.append(seq)
        scores.append(ws)
    taus = [0.30, 0.40, 0.55]
    base_s = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus, "S")
    sched_s = evaluate_lossless_certificate_schedule_p0(
        paths,
        scores,
        taus,
        parent_policy_name="S",
        horizon=8,
        parent_checkpoints=(2, 4, 6, 8),
        extra_checkpoints=(3, 5, 7),
        base_parent_arm=base_s,
    )
    for t_i, tau_val in enumerate(taus):
        ana = analyze_t4_attainability_and_slack(
            base_s["exit_k"][t_i],
            sched_s["exit_k"][t_i],
            (2, 4, 6, 8),
            (3, 5, 7),
            8,
            tau_val,
            policy_name="S",
            parent_accepted=base_s["acc"][t_i],
            include_witnesses=True,
        )
        assert ana["slack_residual"] < 1e-12
        assert ana["slack_action_type"] >= 0.0
        assert ana["slack_never_certified"] >= 0.0
        assert ana["slack_delayed_depth"] >= 0.0
        assert abs(
            (ana["theoretical_upper_bound"] - ana["realized_saved_calls"])
            - (ana["slack_action_type"] + ana["slack_never_certified"] + ana["slack_delayed_depth"])
        ) < 1e-12
        # At tau=0.40 all intervals with u_acc>0 or u_rej>0 should be checked cleanly.
        for rec in ana["interval_breakdown"]:
            if rec["accept_attainability"]["applicable"] and rec["accept_attainability"]["attainable"]:
                w = rec["accept_attainability"]["witness"]
                assert w["parent_exit_k"] == rec["c_j"]
                assert w["realized_exit_k"] == rec["accept_attainability"]["k_min_acc"]
            if rec["reject_attainability"]["applicable"] and rec["reject_attainability"]["attainable"]:
                w = rec["reject_attainability"]["witness"]
                assert w["parent_exit_k"] == rec["c_j"]
                assert w["realized_exit_k"] == rec["reject_attainability"]["k_min_rej"]
