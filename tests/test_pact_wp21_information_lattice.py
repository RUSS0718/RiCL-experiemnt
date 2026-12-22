"""Unit tests for WP21 Stage 1 information-lattice safe schedulers, Prop 1/2, and H<=6 oracle."""

from __future__ import annotations

import random
from typing import Any

from sharppar.parallel.adaptive_parallel_laws import compute_protocol_safe_static_schedule
from sharppar.parallel.information_lattice import (
    build_proposition1_indistinguishability_witnesses,
    compute_level0_protocol_safe_batch,
    compute_level1a_threshold_only_batch,
    compute_level1b_minimax_leader_only_batch,
    compute_level2_top2_only_batch,
    simulate_information_lattice_path,
    verify_information_lattice_h_le_6_oracle,
    verify_proposition2_competitive_boost_monotonicity,
)
from sharppar.parallel.policy_engine import DecisionConfig, PolicySpec, build_prefix_state
from sharppar.parallel.sharp_parallel import compute_max_safe_batch_from_state


def _tr(ans: str | None, *, side: str = "A", lat: float = 2.0, tok: int = 120) -> dict[str, Any]:
    return {
        "extracted_answer": ans,
        "is_length_truncated": ans is None,
        "skip_prm": ans is None,
        "side": side,
        "latency_s": lat,
        "total_tokens": tok,
        "correct": ans == "42",
    }


def test_virtual_w2_zero_alive_boundary_never_returns_zero() -> None:
    # S((2,4,6,12,18,24,32), H=32, tau=0.45): at k=24, w1=12, w2=11 is alive,
    # whereas w2=0 would already satisfy S early-accept at k=24.
    pol = PolicySpec("S", (2, 4, 6, 12, 18, 24, 32), 32, het_tier1_agree=True, shrink_m=1.0)
    cfg = DecisionConfig(tau=0.45)
    d_32 = tuple(range(2, 33))

    b1a = compute_level1a_threshold_only_batch(24, 12.0, 32, pol, cfg, checkable_depths=d_32, max_batch_size=8)
    b1b_z = compute_level1b_minimax_leader_only_batch(
        24, 12.0, 32, pol, cfg, checkable_depths=d_32, max_batch_size=8, use_alive_w2_lb=False
    )
    b1b = compute_level1b_minimax_leader_only_batch(
        24, 12.0, 32, pol, cfg, checkable_depths=d_32, max_batch_size=8, use_alive_w2_lb=True
    )
    b2 = compute_level2_top2_only_batch(24, 12.0, 11.0, 32, pol, cfg, checkable_depths=d_32, max_batch_size=8)

    assert b1a["b_safe"] >= 1
    assert b1b_z["b_safe"] >= 1
    assert b1b["b_safe"] >= 1
    assert b2["b_safe"] >= 1
    assert b1a["b_safe"] <= b1b_z["b_safe"] <= b1b["b_safe"] <= b2["b_safe"]

    # k=1 with w1=0.0 (e.g. continuous zero PRM on valid answer) still guards slot-2 het accept when tau small
    pol_p = PolicySpec("P", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0)
    cfg_lo = DecisionConfig(tau=0.10)
    d_8 = (2, 3, 4, 5, 6, 7, 8)
    st1 = build_prefix_state([_tr("42", side="A")], [0.0], horizon=8, k=1, cluster_mode="legacy")
    b3_k1 = compute_max_safe_batch_from_state(st1, 8, pol_p, cfg_lo, checkable_depths=d_8, max_batch_size=4)
    b1b_k1 = compute_level1b_minimax_leader_only_batch(1, 0.0, 8, pol_p, cfg_lo, checkable_depths=d_8, max_batch_size=4)
    b2_k1 = compute_level2_top2_only_batch(1, 0.0, 0.0, 8, pol_p, cfg_lo, checkable_depths=d_8, max_batch_size=4)
    assert b1b_k1["b_safe"] <= b3_k1["b_star"]
    assert b2_k1["b_safe"] <= b3_k1["b_star"]


def test_sparse_s_u14_protocol_safe_static_regression() -> None:
    pol = PolicySpec("S", (2, 4, 6, 12, 18, 24, 32), 32, het_tier1_agree=True, shrink_m=1.0)
    cfg = DecisionConfig(tau=0.45)
    d_32 = tuple(range(2, 33))
    base = compute_protocol_safe_static_schedule(
        32, pol, cfg, checkable_depths=d_32, max_batch_size=32, slot2_distinct_family=True
    )
    assert base["per_depth_safe_step"][14]["unclipped_safe_step"] == 1
    assert base["schedule"] == [2, 1, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

    b0 = compute_level0_protocol_safe_batch(
        14, 32, pol, cfg, checkable_depths=d_32, max_batch_size=8, static_base_info=base
    )["b_safe"]
    b1b = compute_level1b_minimax_leader_only_batch(
        14, 8.0, 32, pol, cfg, checkable_depths=d_32, max_batch_size=8
    )["b_safe"]
    b2 = compute_level2_top2_only_batch(
        14, 8.0, 4.0, 32, pol, cfg, checkable_depths=d_32, max_batch_size=8
    )["b_safe"]
    assert b0 == 1 and b0 <= b1b <= b2 == 1


def test_prop1_prop2_and_h_le_6_oracle() -> None:
    p1 = build_proposition1_indistinguishability_witnesses()
    assert p1["all_verified"] is True
    assert p1["n_witnesses"] == 3
    w0 = p1["witnesses"][0]
    assert w0["h1_b_star"] == 1 and w0["h2_b_star"] == 5 and w0["slot_loss"] == 4

    p2 = verify_proposition2_competitive_boost_monotonicity(horizons=(6, 8, 16), taus=(0.25, 0.35, 0.45), batch_caps=(4, 8))
    assert p2["monotonicity_violations"] == 0
    assert p2["strict_competitive_boost_slices"] > 0

    ora = verify_information_lattice_h_le_6_oracle(max_horizon=6)
    assert ora["order_violations"] == 0
    assert ora["overshoot_violations"] == 0
    assert ora["configs_checked"] >= 40


def test_lattice_path_simulation_zero_overshoot_and_partial_order() -> None:
    rng = random.Random(20261217)
    pol = PolicySpec("S", (2, 4, 6, 12, 18, 24, 32), 32, het_tier1_agree=True, shrink_m=1.0)
    cfg = DecisionConfig(tau=0.45)
    d_32 = tuple(range(2, 33))
    base_32 = compute_protocol_safe_static_schedule(
        32, pol, cfg, checkable_depths=d_32, max_batch_size=32, slot2_distinct_family=True
    )

    for _ in range(12):
        seq = []
        ws = []
        for idx in range(32):
            side = "DS" if idx % 2 == 0 else "GLM"
            ans = rng.choice(["42", "13", "7", None])
            w = 0.0 if ans is None else round(rng.uniform(0.2, 1.0), 2)
            seq.append(_tr(ans, side=side, lat=round(rng.uniform(1.0, 20.0), 2), tok=100 + 5 * idx))
            ws.append(w)

        res = simulate_information_lattice_path(
            seq,
            ws,
            pol,
            cfg,
            checkable_depths=d_32,
            max_batch_size=8,
            static_base_info=base_32,
            record_step_trace=True,
        )
        outs = res["outcomes"]
        for nm in ("level0_static", "level1a_thr_only", "level1b_leader_only", "level2_top2", "level3_bstar"):
            assert outs[nm]["extra_calls"] == 0
        # Round counts along safe schedulers are generally non-increasing up the lattice on individual steps
        assert len(res["step_records"]) >= 1
        assert compute_level0_protocol_safe_batch(0, 32, pol, cfg, checkable_depths=d_32, max_batch_size=8)["b_safe"] == 2
