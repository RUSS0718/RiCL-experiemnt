"""Offline unit tests for WP21 Stage 4.7 (P1) empirical rigor & queueing tradeoff suite."""

from __future__ import annotations

import json
import random
from typing import Any

import numpy as np

from sharppar.parallel.policy_engine import PolicySpec
from sharppar.parallel.wp21_p1_rigor_analysis import (
    _find_throughput_crossover,
    classify_pool_regime,
    extract_scheduler_campaign_records,
    reaggregate_zero_padding_regimes,
    run_controlled_synthetic_competition_sweep,
    run_fixed_concurrency_tradeoff_suite,
    run_matched_empirical_competition_intervention,
    simulate_fixed_concurrency_campaign,
)


def _mock_trace(
    ans: str | None,
    *,
    side: str = "DS",
    lat: float = 5.0,
    tok: int = 100,
    usd: float = 0.01,
) -> dict[str, Any]:
    return {
        "extracted_answer": ans,
        "is_length_truncated": ans is None,
        "skip_prm": ans is None,
        "is_failed_slot": ans is None,
        "side": side,
        "latency_s": lat,
        "total_tokens": tok,
        "correct": ans == "42",
        "telemetry": {"service_s": lat, "usd_all_in": usd, "retry_waste_total_tokens": 0},
    }


def test_p1_1_zero_padding_audit_and_non_overlapping_regimes() -> None:
    assert classify_pool_regime("stage1_main", "K32_Combined_60_PRM_H32", 32) == "H32_Complete_Gold"
    assert classify_pool_regime("stage1_main", "main100_hard_Binary_H32", 32) == "H32_PartialPool"
    assert classify_pool_regime("stage1_main", "main100_hard_Binary_H16", 16) == "H16_Complete"
    assert classify_pool_regime("stage4_lattice", "Binary", 32) == "H32_Complete_Gold"
    assert classify_pool_regime("stage4_lattice", "Binary", 8) == "H8_Complete"

    s1_rows = [
        {
            "pool": "K32_Combined_60_Binary_H32",
            "horizon": 32,
            "policy": "S",
            "checkpoints": "2,4,6,12,18,24,32",
            "B": 8,
            "tau": 0.45,
            "n_problems": 60,
            "padded_slot_accessed_problems": 0,
            "delta_r_l0_minus_l3": 2.0,
            "delta_r_l1b_minus_l3": 0.2,
            "l3_gt_l1b_prob_rate": 0.1,
            "delta_w_l0_minus_l3_s": 300.0,
            "safe_overshoot_violations": 0,
        },
        {
            "pool": "main100_hard_Binary_H32",
            "horizon": 32,
            "policy": "S",
            "checkpoints": "2,4,6,12,18,24,32",
            "B": 8,
            "tau": 0.45,
            "n_problems": 100,
            "padded_slot_accessed_problems": 3,
            "delta_r_l0_minus_l3": 5.0,
            "delta_r_l1b_minus_l3": 0.5,
            "l3_gt_l1b_prob_rate": 0.2,
            "delta_w_l0_minus_l3_s": 600.0,
            "safe_overshoot_violations": 0,
        },
        {
            "pool": "main100_hard_Binary_H16",
            "horizon": 16,
            "policy": "S",
            "checkpoints": "2,4,6,8,10,12,14,16",
            "B": 8,
            "tau": 0.45,
            "n_problems": 100,
            "padded_slot_accessed_problems": 0,
            "delta_r_l0_minus_l3": 1.2,
            "delta_r_l1b_minus_l3": 0.1,
            "l3_gt_l1b_prob_rate": 0.05,
            "delta_w_l0_minus_l3_s": 120.0,
            "safe_overshoot_violations": 0,
        },
        {
            "pool": "Pilot300_H8",
            "horizon": 8,
            "policy": "S",
            "checkpoints": "2,4,6,8",
            "B": 4,
            "tau": 0.35,
            "n_problems": 300,
            "padded_slot_accessed_problems": 0,
            "delta_r_l0_minus_l3": 0.8,
            "delta_r_l1b_minus_l3": 0.05,
            "l3_gt_l1b_prob_rate": 0.04,
            "delta_w_l0_minus_l3_s": 50.0,
            "safe_overshoot_violations": 0,
        },
    ]
    s1_f40 = [dict(s1_rows[0])]
    s2_rows = [
        {
            "pool": "K32_Combined_60_Binary_H32",
            "horizon": 32,
            "algorithm": "Exact_VoteLock",
            "padded_slot_accessed_problems": 0,
            "delta_r_stat_minus_bstar": 2.5,
            "delta_r_l1b_minus_bstar": 0.8,
            "delta_w_stat_minus_bstar_s": 400.0,
            "safe_overshoot_violations": 0,
        },
        {
            "pool": "main100_hard_Binary_H32",
            "horizon": 32,
            "algorithm": "Exact_VoteLock",
            "padded_slot_accessed_problems": 4,
            "delta_r_stat_minus_bstar": 4.0,
            "delta_r_l1b_minus_bstar": 1.0,
            "delta_w_stat_minus_bstar_s": 500.0,
            "safe_overshoot_violations": 0,
        },
    ]
    s3_cells = [
        {
            "dataset": "Pilot300_H8",
            "policy": "S_t0.35",
            "horizon": 8,
            "B": 4,
            "padded_slot_accessed_problems": 0,
            "taxes": {
                "calls__rounds": {
                    "hindsight_eps_match_pct": 1.2,
                    "dev_oof_eps_match_pct_on_grid": 2.1,
                    "hindsight_zero_extra_beats_gap": 0.38,
                },
                "calls__wait_s": {
                    "hindsight_eps_match_pct": 3.3,
                    "dev_oof_eps_match_pct_on_grid": 4.2,
                    "hindsight_zero_extra_beats_gap": 35.0,
                },
            },
        }
    ]
    s3_frows = [
        {"dataset": "Pilot300_H8", "policy": "S_t0.35", "horizon": 8, "B": 4},
    ]
    s4_lat = [
        {
            "weight_view": "Binary",
            "policy_label": "S_sparse_t0.45",
            "horizon": 32,
            "B": 8,
            "tau": 0.45,
            "n_problems": 80,
            "padded_slot_accessed_problems": 0,
            "safe_overshoot_violations": 0,
            "delta_r_l0_l3": 2.125,
            "delta_r_l1b_l3": 0.0,
            "delta_w_l0_l3_s": 469.75,
        },
        {
            "weight_view": "Binary",
            "policy_label": "Exact_Stop_H8_t0.35",
            "horizon": 8,
            "B": 8,
            "tau": 0.35,
            "n_problems": 80,
            "padded_slot_accessed_problems": 0,
            "safe_overshoot_violations": 0,
            "delta_r_l0_l3": 0.325,
            "delta_r_l1b_l3": 0.075,
            "delta_w_l0_l3_s": 22.61,
        },
    ]
    s4_ext = [
        {
            "weight_view": "Binary",
            "algorithm": "Exact_VoteLock",
            "horizon": 32,
            "B": 8,
            "padded_slot_accessed_problems": 0,
            "safe_overshoot_violations": 0,
            "delta_r_stat_bstar": 1.975,
            "delta_r_l1b_bstar": 0.4125,
            "delta_w_stat_bstar_s": 308.2,
        }
    ]

    res = reaggregate_zero_padding_regimes(
        stage1_main_rows=s1_rows,
        stage1_fixed40_rows=s1_f40,
        stage2_external_rows=s2_rows,
        stage3_frontier_rows=s3_frows,
        stage3_summary_cells=s3_cells,
        stage4_lattice_rows=s4_lat,
        stage4_external_rows=s4_ext,
    )
    assert res["audit"]["stage1_main_grid"]["padded_rows"] == 1
    assert res["audit"]["stage2_external_replay"]["padded_rows"] == 1
    assert res["audit"]["stage4_p2a_lattice"]["padded_rows"] == 0
    assert res["all_headline_separations_invariant"] is True
    assert res["total_safe_overshoot_violations_complete_pools"] == 0
    json.dumps(res, allow_nan=False)


def test_p1_2a_controlled_synthetic_competition_sweep() -> None:
    res = run_controlled_synthetic_competition_sweep(horizon=32, max_batch_size=8, depths=(16, 20))
    summ = res["summary"]
    assert summ["l1b_definition"] == "history_reachable_stage4_6_4_8"
    assert summ["monotonicity_violations"] == 0
    assert summ["tightness_failures"] == 0
    assert summ["lattice_order_violations"] == 0
    assert summ["history_unreachable_realizable_violations"] == 0
    assert summ["n_strict_boost_slices"] > 0
    assert summ["max_delta_b_by_policy"]["Exact_Stop_t0.35"] >= 4
    assert summ["max_delta_b_by_policy"]["VoteLock_exact_tie"] >= 4
    # Verify specific causal slice Exact_Stop(0.35, k=20, W1=10) jumps 2 -> 7
    ex_rows = [
        r
        for r in res["rows"]
        if r["policy_label"] == "Exact_Stop_t0.35" and r["k"] == 20 and r["W1"] == 10 and r["realizable_nonhalting"]
    ]
    assert ex_rows[0]["W2"] == 0 and ex_rows[0]["b_star"] == 2
    assert ex_rows[-1]["W2"] == 10 and ex_rows[-1]["b_star"] == 7 and ex_rows[-1]["delta_b_vs_l1b"] == 5
    json.dumps(res, allow_nan=False)


def test_p1_2b_matched_empirical_competition_intervention() -> None:
    # Build synthetic H=32 streams yielding matched (k, W1) strata with Low vs High competition
    paths: list[list[dict[str, Any]]] = []
    scores: list[list[float]] = []
    gids: list[str] = []
    rng = random.Random(2026)
    for i in range(24):
        seq = []
        ws = []
        # Alternate low competition (dispersed wrong answers) vs high competition (concentrated rival)
        rival = "7" if i % 2 == 0 else None
        for idx in range(32):
            side = "DS" if idx % 2 == 0 else "GLM"
            if idx < 10:
                ans = "42" if idx % 2 == 0 else (rival if rival else str(100 + idx))
            else:
                ans = rng.choice(["42", "7", "13"])
            seq.append(_mock_trace(ans, side=side, lat=10.0 + idx * 0.5, tok=100))
            ws.append(1.0)
        paths.append(seq)
        scores.append(ws)
        gids.append(f"g{i}")

    res = run_matched_empirical_competition_intervention(
        [
            {
                "dataset_label": "Mock_H32",
                "weight_view": "Binary",
                "paths": paths,
                "scores": scores,
                "gids": gids,
                "lat_fn": lambda tr: float(tr["latency_s"]),
            }
        ],
        n_boot=200,
        seed=42,
    )
    assert res["summary"]["l1b_definition"] == "history_reachable_stage4_6_4_8"
    assert res["summary"]["lattice_order_violations"] == 0
    assert res["summary"]["history_unreachable_alive_violations"] == 0
    assert res["summary"]["n_rows"] == 5
    ex_row = next(r for r in res["rows"] if r["policy_label"] == "Exact_Stop_t0.35")
    assert ex_row["n_matched_strata"] >= 1
    assert ex_row["delta_bstar_hi_minus_lo"] >= 0.0
    json.dumps(res, allow_nan=False)


def test_p1_3_queue_simulator_exact_conservation_and_empty_risk() -> None:
    # 1. Exact C_max=1 serial conservation & no double counting
    pol = PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0)
    # Build 4 problems where all traces are invalid -> n_accepted == 0 -> selective_risk_pct MUST be None
    empty_paths = [[_mock_trace(None, lat=4.0, tok=50, usd=0.005) for _ in range(8)] for _ in range(4)]
    empty_ws = [[0.0] * 8 for _ in range(4)]
    res_empty = run_fixed_concurrency_tradeoff_suite(
        [
            {
                "scenario_label": "Empty_Acc_Mock",
                "paths": empty_paths,
                "scores": empty_ws,
                "refs": ["42"] * 4,
                "policy": pol,
                "tau": 0.45,
                "max_batch_size": 8,
                "lat_fn": lambda tr: float(tr["telemetry"]["service_s"]),
                "tok_fn": lambda tr: float(tr["total_tokens"]),
                "usd_fn": lambda tr: float(tr["telemetry"]["usd_all_in"]),
            }
        ],
        concurrency_levels=(1, 8),
        extended_probe_levels=(),
        n_perms=4,
    )
    for r in res_empty["rows"]:
        assert r["selective_risk_pct"] is None
    c1_bstar = next(
        r for r in res_empty["rows"] if r["C_max"] == 1 and r["scheduler_key"] == "bstar_b8"
    )
    c1_full = next(
        r for r in res_empty["rows"] if r["C_max"] == 1 and r["scheduler_key"] == "full_batch_es_b8"
    )
    # For all-invalid k_serial=4 (reject at k=4 since 0+(8-4)=4 < 0.45*9=4.05), b* runs 4*4=16 slots @4s = 64s; full_batch runs 4*8=32 slots @4s = 128s
    assert abs(c1_bstar["total_campaign_wall_s"] - 64.0) < 1e-6
    assert abs(c1_full["total_campaign_wall_s"] - 128.0) < 1e-6
    assert c1_bstar["overshoot_token_waste_pct"] == 0.0
    assert c1_full["overshoot_token_waste_pct"] == 50.0

    # 2. Mixed valid paths checking crossover helper & no NaN JSON
    mixed_paths = []
    mixed_ws = []
    for i in range(6):
        if i % 2 == 0:
            seq = [_mock_trace("42", side="DS" if j % 2 == 0 else "GLM", lat=10.0, tok=200, usd=0.02) for j in range(8)]
        else:
            seq = [
                _mock_trace("42" if j in (0, 2, 4, 5, 6, 7) else "7", side="DS" if j % 2 == 0 else "GLM", lat=10.0, tok=200, usd=0.02)
                for j in range(8)
            ]
        mixed_paths.append(seq)
        mixed_ws.append([1.0] * 8)

    ext = extract_scheduler_campaign_records(
        paths=mixed_paths,
        scores=mixed_ws,
        refs=["42"] * 6,
        policy=pol,
        tau=0.45,
        max_batch_size=8,
        lat_fn=lambda tr: float(tr["latency_s"]),
        tok_fn=lambda tr: float(tr["total_tokens"]),
        usd_fn=lambda tr: float(tr["telemetry"]["usd_all_in"]),
    )
    soj, camp = simulate_fixed_concurrency_campaign(ext["records_by_sched"]["bstar_b8"], np.arange(6), 1)
    assert len(soj) == 6 and camp > 0.0

    xo = _find_throughput_crossover([1, 2, 4, 8], [10.0, 20.0, 35.0, 40.0], [6.0, 12.0, 24.0, 48.0])
    assert xo["max_c_bstar_strictly_dominates"] == 4
    assert xo["first_c_full_batch_meets_or_exceeds"] == 8
    assert xo["interpolated_crossover_c_star"] == 6.32
    json.dumps(res_empty, allow_nan=False)
