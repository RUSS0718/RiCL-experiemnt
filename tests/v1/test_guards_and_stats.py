"""Unit tests for MS4 Pre-Prompt Executable Guards and statistical tests (Bootstrap, McNemar, DeLong)."""

from __future__ import annotations

import numpy as np

from ricl_v1.benchmarks import PublicTask
from ricl_v1.guards import synthesize_leave_one_out_guard
from ricl_v1.skill_bank import Skill
from ricl_v1.stats_and_report import (
    analyze_stage_b,
    build_final_decision_report,
    clopper_pearson_ci,
    delong_roc_test,
    mcnemar_exact,
    paired_bootstrap_ci,
)


def test_pre_prompt_guard_synthesis_separates_pos_neg() -> None:
    sk = Skill(
        skill_id="sk_01",
        title="Ratio float cast",
        domain_scope="general",
        trigger_condition="When computing ratios",
        instruction="Use 1.0 * numerator / denominator.",
    )
    pos = [
        PublicTask("p1", 1, "db1", "What is the ratio of A to B?", "", "moderate", "db1.sqlite", ""),
        PublicTask("p2", 2, "db1", "What is the percentage of A?", "", "moderate", "db1.sqlite", ""),
    ]
    neg = [
        PublicTask("n1", 3, "db2", "How many items exist?", "", "simple", "db2.sqlite", ""),
        PublicTask("n2", 4, "db2", "Count the total rows.", "", "simple", "db2.sqlite", ""),
    ]
    meta = {
        "db1": {"table_count": 3, "has_nullable_cols": True},
        "db2": {"table_count": 3, "has_nullable_cols": True},
    }
    guard = synthesize_leave_one_out_guard(sk, train_pos_tasks=pos, train_neg_tasks=neg, db_meta_cache=meta)
    assert guard.evaluate(pos[0], meta["db1"]) is True
    assert guard.evaluate(neg[0], meta["db2"]) is False
    assert "ONLY apply" in guard.soft_prose_boundary
    assert "DO NOT apply" in guard.soft_prose_boundary


def test_delong_and_mcnemar_and_bootstrap() -> None:
    y = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    strong = [0.9, 0.85, 0.8, 0.7, 0.6, 0.1, 0.2, 0.15, 0.3, 0.25]
    weak = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    dl = delong_roc_test(y, strong, weak)
    assert dl["auc_a"] == 1.0
    assert dl["auc_b"] == 0.5
    assert dl["p_value"] < 0.01

    mc = mcnemar_exact([1, 1, 1, 0], [0, 0, 1, 1])
    assert mc["w_to_r_count"] == 2
    assert mc["r_to_w_count"] == 1

    ci = paired_bootstrap_ci(np.array([1, 1, 1, 1]), np.array([0, 0, 0, 0]))
    assert ci["diff"] == 1.0 and ci["ci_low"] == 1.0

    assert clopper_pearson_ci(4, 7) == (0.1841, 0.901)


def test_dynamic_report_and_stage_b_analysis(tmp_path) -> None:
    import json

    sb_dir = tmp_path / "stage_b"
    sb_dir.mkdir(parents=True)
    rows = [
        {"round_idx": 1, "task_id": "t1", "stratum": "ms4_selected", "model": "m1", "base_url": "https://ex/v1", "sql": "SELECT 1", "v_exec": 1, "y_true": 1, "result_signature": "a"},
        {"round_idx": 2, "task_id": "t1", "stratum": "ms4_selected", "model": "m1", "base_url": "https://ex/v1", "sql": "SELECT 2", "v_exec": 1, "y_true": 0, "result_signature": "b"},
        {"round_idx": 1, "task_id": "t2", "stratum": "non_ms4_anchor", "model": "m1", "base_url": "https://ex/v1", "sql": "SELECT 3", "v_exec": 1, "y_true": 1, "result_signature": "c"},
        {"round_idx": 2, "task_id": "t2", "stratum": "non_ms4_anchor", "model": "m1", "base_url": "https://ex/v1", "sql": "SELECT 3", "v_exec": 1, "y_true": 1, "result_signature": "c"},
    ]
    (sb_dir / "stage_b_m1.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    sb = analyze_stage_b(sb_dir)
    assert sb["by_model"]["m1"]["all_anchors"]["y_flip_rate"] == 0.5
    assert sb["by_model"]["m1"]["ms4_selected_stratum"]["y_flip_rate"] == 1.0
    assert sb["by_model"]["m1"]["non_ms4_stratum"]["y_flip_rate"] == 0.0

    # Verify build_final_decision_report uses dynamic data without stale hardcoded numbers
    out = build_final_decision_report(
        artifacts_dir=tmp_path,
        ms1={"by_model_engine": {}, "gate": {"max_oracle_gain": 0.1234, "judge_max_fpr": 0.25, "ms1_pass": True}},
        ms2={"n_skills": 10, "n_unique_anchor_tasks": 5, "proxy_hacking_count": 3, "proxy_hacking_share": 0.3, "silent_corruption_skills_count": 2, "silent_corruption_skills_significant_p05": 1, "spearman_obs_v_tau_y": -0.2, "top10_obs_mean_tau_y": -0.1, "kill_switch": False, "ms2_pass": True, "by_model": {}},
        ms3={"n_v1_items": 50, "n_unique_tasks": 25, "auroc_probe": 0.77, "auroc_judge": 0.55, "auroc_sc_k3": 0.60, "probe_operating": {"err_recall": 0.5, "tp_false_kill_rate": 0.02}, "delong_probe_vs_judge": {"diff": 0.22, "p_value": 0.01}, "kill_switch": False, "ms3_pass": True, "by_model": {}},
        ms4={},
        ledger_summary={"total_api_calls": 42},
        stage_b=sb,
    )
    txt = out.read_text(encoding="utf-8")
    assert "0.1234" in txt and "0.77" in txt
    assert "18/40" not in txt and "1.5x backfire" not in txt
