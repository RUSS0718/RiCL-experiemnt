"""Unit tests for WP20 Phase 3 master synthesis script."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_wp20_phase3_synthesis import synthesize_phase3


def test_synthesize_phase3_aggregates_offline_and_frontier_summaries(tmp_path: Path) -> None:
    out_dir = tmp_path / "wp20"
    f_dir = out_dir / "frontier_live"
    prm_dir = out_dir / "prm_frontier"
    f_dir.mkdir(parents=True)

    dummy_fr_arm = {
        "n_problems": 20,
        "correct_count": 14,
        "wrong_count": 1,
        "abstain_count": 5,
        "efficiency_rates": {"correct_per_1m_tokens": 25.0, "correct_per_10usd_uniform": 80.0},
        "fixed_token_budgets": {"5e+06": {"correct_mean": 120.0}},
        "fixed_usd_uniform_budgets": {"20": {"correct_mean": 155.0}},
        "fixed_window_workers": {"1": {"correct_mean": 12.0}, "4": {"correct_mean": 48.0}},
        "fixed_max_concurrency": {"16": {"correct_per_hour_mean": 100.0}},
        "sla_coverage": {"risk_pct": 6.67, "cov_pct": 75.0, "c100_pct": 70.0, "mean_wall_s": 250.0, "p95_wall_s": 700.0, "feasible_cells": 8, "total_cells": 32},
    }
    (out_dir / "wp20_fixed_resource_summary.json").write_text(
        json.dumps({"datasets": {"main100_hard_live_3arms": {"p2_safe_b8": dummy_fr_arm}}}),
        encoding="utf-8",
    )
    (out_dir / "wp20_non_degeneracy_ablation.json").write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "dataset": "main100_hard_binary",
                        "regime": "binary_multi_ckpt_P",
                        "policy": "P",
                        "checkpoints": [4, 8, 16, 32],
                        "horizon": 32,
                        "tau": 0.55,
                        "n_problems": 100,
                        "total_batches": 188,
                        "batch_mismatch_count": 158,
                        "batch_mismatch_rate": 0.8404,
                        "bstar_overshoot_violations": 0,
                        "bstar_serial_mismatches": 0,
                        "naive_overshoot_problems": 89,
                        "naive_overshoot_problem_rate": 0.89,
                        "naive_mean_extra_calls": 4.14,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "wp20_pass1_horizon_regime.json").write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "wrong_concentration": 0.35,
                        "tau": 0.55,
                        "pass_at_1": 0.65,
                        "regime": "high_scaling_roi",
                        "Exact_H8": {"c100_pct": 70.64, "risk_pct": 0.16},
                        "Exact_H32": {"c100_pct": 80.43, "risk_pct": 0.03},
                        "P_4_8_16_32": {"c100_pct": 86.0, "risk_pct": 0.05},
                        "S_4_8_16_32": {"c100_pct": 86.78, "risk_pct": 0.03},
                        "delta_c100_P32_vs_Exact8_pp": 15.36,
                        "delta_c100_S32_vs_Exact8_pp": 16.14,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (f_dir / "gate_b_60_summary.json").write_text(
        json.dumps(
            {
                "flagship_locked": {"policy_name": "P", "checkpoints": [4, 8, 16, 32], "horizon": 32, "tau": 0.55},
                "empirical_pass_at_1_full_batch": 0.58,
                "arm_summaries": {"p2_safe_b8_multickpt": {"c100_pct": 70.0}},
                "fixed_resource_productivity": {"p2_safe_b8_multickpt": dummy_fr_arm},
                "live_naive_audit": {
                    "n_problems": 60,
                    "total_batches": 150,
                    "batch_mismatch_count": 120,
                    "batch_mismatch_rate": 0.80,
                    "bstar_overshoot_violations": 0,
                    "bstar_serial_mismatches": 0,
                    "naive_overshoot_problems": 50,
                },
            }
        ),
        encoding="utf-8",
    )

    res = synthesize_phase3(out_dir=out_dir, frontier_dir=f_dir, prm_dir=prm_dir)
    assert res["global_invariants"]["bstar_overshoot_violations_total"] == 0
    assert res["global_invariants"]["bstar_serial_mismatches_total"] == 0
    assert res["global_invariants"]["fixed_resource_table_rows"] == 2
    assert (out_dir / "wp20_phase3_fixed_resource_master.tsv").is_file()
    assert (out_dir / "wp20_phase3_non_degeneracy_master.tsv").is_file()
    assert (out_dir / "wp20_phase3_pass1_horizon_master.tsv").is_file()
    assert (out_dir / "wp20_phase3_master_summary.json").is_file()
