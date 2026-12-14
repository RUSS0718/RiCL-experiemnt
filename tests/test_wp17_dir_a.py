"""Offline unit tests for WP-17 Direction A stopping mechanism suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_wp17_dir_a import (
    DIR_A_OUT,
    run_boundary_and_counterexample_suite,
    verify_segment_identity_and_k6_value,
)
from scripts.wp17_common import load_all_diagnostic_cohorts


def test_dir_a_segment_identity_and_counterexamples() -> None:
    cohorts = load_all_diagnostic_cohorts()
    seg = verify_segment_identity_and_k6_value(cohorts)
    assert seg["total_segment_identity_checks"] > 5000
    assert seg["max_abs_token_error"] < 1e-6

    bnd = run_boundary_and_counterexample_suite(cohorts)
    assert bnd["low_threshold_T_le_H_over_2"]["exact_stop_mismatches"] == 0
    assert bnd["low_threshold_T_le_H_over_2"]["w_ge_t_unlocked_events"] > 0
    assert bnd["exact_tie_guard_passed"] is True
    assert bnd["non_lemma1_recluster_counterexample"] is True
    assert bnd["non_stable_score_update_counterexample"] is True


def test_dir_a_outputs_exist_if_generated() -> None:
    rep = DIR_A_OUT / "dir_a_report.json"
    if rep.is_file():
        data = json.loads(rep.read_text(encoding="utf-8"))
        assert (DIR_A_OUT / "figA_stopping_mechanism.png").is_file()
        assert data["a1_segment_identity_and_k6"]["max_abs_token_error"] < 1e-6
