"""Unit tests for MS4 Pre-Prompt Executable Guards and statistical tests (Bootstrap, McNemar, DeLong)."""

from __future__ import annotations

import numpy as np

from ricl_v1.benchmarks import PublicTask
from ricl_v1.guards import synthesize_leave_one_out_guard
from ricl_v1.skill_bank import Skill
from ricl_v1.stats_and_report import delong_roc_test, mcnemar_exact, paired_bootstrap_ci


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
