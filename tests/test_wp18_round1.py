"""Offline unit tests for WP-18 Round 1 verifier parsing, frozen cost billing, and 7-arm / 3-way evaluation."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_wp18_round1_dataset import FROZEN_COST_RATES_USD
from scripts.run_wp18_round1_collect import clip_draft_excerpt, parse_verifier_v_response
from scripts.run_wp18_round1_eval import compute_call_cost_usd, evaluate_arms_on_items


def test_parse_verifier_v_response_conservative_defaults() -> None:
    p1 = parse_verifier_v_response("Checked steps.\nCONFIDENCE=0.92 VERDICT=CONFIRM")
    assert p1["verdict"] == "CONFIRM" and math.isclose(p1["confidence"], 0.92) and p1["parse_ok"]

    p2 = parse_verifier_v_response("Found counterexample x=0.\nCONFIDENCE=85 VERDICT=REJECT")
    assert p2["verdict"] == "REJECT" and math.isclose(p2["confidence"], 0.85) and p2["parse_ok"]

    # Ambiguous or malformed replies MUST conservatively default to REJECT
    for bad in ("", "Looks good probably!", "CONFIRM without format", "VERDICT=MAYBE"):
        pb = parse_verifier_v_response(bad)
        assert pb["verdict"] == "REJECT"
        assert not pb["parse_ok"]

    # Clipping preserves both head and tail
    long_txt = "H" * 3000 + "M" * 5000 + "T" * 5000
    clipped = clip_draft_excerpt(long_txt, max_chars=6000)
    assert clipped.startswith("H" * 100) and clipped.endswith("T" * 100) and len(clipped) < 6200


def test_compute_call_cost_usd_includes_retries_and_gpu_seconds() -> None:
    rec = {
        "prompt_tokens": 1000,
        "output_tokens": 4000,
        "telemetry": {
            "retry_waste_prompt_tokens": 500,
            "retry_waste_output_tokens": 1000,
        },
    }
    res = compute_call_cost_usd(rec, "GLM-5.3-Flash", FROZEN_COST_RATES_USD, prm_lat_ms=500.0)
    # in=1500 @ 0.12/M = 0.00018; out=5000 @ 0.42/M = 0.00210; gpu=0.5s @ 0.80/3600
    expected_gen = (1500 * 0.12 + 5000 * 0.42) / 1_000_000.0
    expected_prm = 0.5 * (0.80 / 3600.0)
    assert math.isclose(res["gen_usd"], expected_gen, rel_tol=1e-9)
    assert math.isclose(res["prm_usd"], expected_prm, rel_tol=1e-9)
    assert math.isclose(res["total_usd"], expected_gen + expected_prm, rel_tol=1e-9)


def test_7arm_and_3way_direct_comparisons_and_random_permutation_invariants() -> None:
    items: list[dict[str, Any]] = []
    for i in range(20):
        # First 4 items already committed at K4; next 8 in H (G right, V wrong); last 8 in L (both right)
        committed = i < 4
        is_h = 4 <= i < 12
        items.append(
            {
                "problem_id": f"p{i}",
                "question_group_id": f"g{i}",
                "difficulty_band": "<4.5" if i % 2 == 0 else "4.5-5.5",
                "prefix_committed": committed,
                "has_v": not committed,
                "y_s": 1 if committed else 0,
                "w_s": 0,
                "y_f": 1 if committed else 0,
                "w_f_err": 0,
                "y_g": 1,
                "w_g": 0,
                "y_k8_exact": 1,
                "w_k8_exact": 0,
                "y_k6_exact": 1,
                "w_k6_exact": 0,
                "y_v": 0 if is_h else 1,
                "w_v": 1 if is_h else 0,
                "y_blind_direct": 1 if i % 2 == 0 else 0,
                "w_blind_direct": 0 if i % 2 == 0 else 1,
                "y_blind_agree": 0 if is_h else 1,
                "w_blind_agree": 0,
                "c_k4": 0.01,
                "c_k8": 0.02,
                "c_v_inc": 0.001,
                "c_blind_inc": 0.001,
                "c_k8_exact": 0.018,
                "c_k6_exact": 0.015,
                "tok_k4": 10000.0,
                "tok_k8": 20000.0,
                "tok_v_inc": 1000.0,
                "tok_blind_inc": 1000.0,
                "tok_k8_exact": 18000.0,
                "tok_k6_exact": 15000.0,
            }
        )

    h_mask = np.asarray([4 <= i < 12 for i in range(20)], dtype=bool)
    ev = evaluate_arms_on_items(items, is_h_mask=h_mask, full_k8_cost_mean=0.02, n_perm=100, seed=42)
    dc = ev["direct_comparisons"]
    assert dc["Always_Re_solve"]["c100"] == 100.0
    assert dc["Always_Verify"]["c100"] == 60.0  # 4 committed + 8 L correct = 12/20
    assert dc["Always_Verify"]["w100"] == 40.0  # 8 H wrong = 8/20
    assert dc["Adaptive_Verify_Re_solve"]["c100"] == 100.0  # Perfect routing: H->G, L->V
    assert dc["Adaptive_Verify_Re_solve"]["w100"] == 0.0
    # Cost of Adaptive < Always Re-solve, > Always Verify
    assert dc["Always_Verify"]["mean_cost_usd"] < dc["Adaptive_Verify_Re_solve"]["mean_cost_usd"] < dc["Always_Re_solve"]["mean_cost_usd"]
    # Stratified Random_Allocation preserves exact action counts (8 G + 8 V) so mean cost equals Adaptive while C100 drops
    ra = ev["arms"]["Random_Allocation"]
    assert math.isclose(ra["mean_cost_usd"], dc["Adaptive_Verify_Re_solve"]["mean_cost_usd"], rel_tol=1e-6)
    assert ra["c100"] < dc["Adaptive_Verify_Re_solve"]["c100"]
