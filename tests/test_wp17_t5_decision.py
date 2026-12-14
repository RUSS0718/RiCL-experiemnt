"""Unit tests for WP-17 Round 2 T5 decision gate calculations."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_wp17_t5_decision import compute_sample_size_recommendation


def test_t5_sample_size_calculation() -> None:
    sc = compute_sample_size_recommendation()
    assert sc["recommended_min_n_cal"]["math_strict_r3_a10"] is not None
    assert sc["recommended_min_n_cal"]["math_strict_r3_a10"] <= 250
    assert sc["recommended_min_n_cal"]["math_mod_r5_a15"] <= 200
    assert sc["batch5_expanded_power_n_cal_500"]["p_pass_a10_r5_n500"] >= 0.88
    assert sc["mde_80pct_by_n_eval_pp"]["650"] == 4.66
    assert sc["mde_80pct_by_n_eval_pp"]["700"] < 5.0
    assert sc["recommended_min_n_eval_for_3pp_mde"] >= 150
