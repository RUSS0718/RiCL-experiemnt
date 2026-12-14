"""Offline unit and reconciliation tests for WP-17 Round 0 foundation."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest

from scripts.run_wp17_round0 import (
    ROUND0_DIR,
    reconcile_contrast_1,
    reconcile_contrast_2,
    reconcile_contrast_3,
)
from scripts.wp17_common import (
    FROZEN200_DIR,
    assert_not_frozen200_write,
    build_prm_bundle,
    configure_wp17_providers,
    load_all_diagnostic_cohorts,
    write_jsonl,
)


def test_frozen200_readonly_guardrail() -> None:
    with pytest.raises(PermissionError):
        assert_not_frozen200_write(FROZEN200_DIR / "dataset" / "problems.jsonl")


def test_wp17_provider_pool_uses_only_sophnet_and_aigcpro() -> None:
    from ricl_experiment.care_study.client_pool import CARE_MODELS

    configure_wp17_providers()
    assert CARE_MODELS["qwen3.8-flash"]["host"] == "api.sophnet.com"
    assert CARE_MODELS["DeepSeek-V4.1-Flash-1017"]["host"] == "api.sophnet.com"
    assert len(CARE_MODELS["qwen3.8-flash"]["key_order"]) >= 1
    assert CARE_MODELS["deepseek-v4.1-flash"]["host"] == "eo.aigcpro.org"
    assert CARE_MODELS["deepseek-v4.1-flash"]["key_order"] == ("API_KEY_GUO",)


def test_build_prm_bundle_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        p_path = tdir / "problems.jsonl"
        k_path = tdir / "answer_key.jsonl"
        ds_pool = tdir / "ds_traces.jsonl"
        qw_pool = tdir / "qw_traces.jsonl"

        write_jsonl(p_path, [{"problem_id": "p1", "question_group_id": "g1", "source": "test", "problem": "Compute 2+2."}])
        write_jsonl(k_path, [{"problem_id": "p1", "question_group_id": "g1", "reference_answer": "4"}])
        write_jsonl(
            ds_pool,
            [
                {
                    "problem_id": "p1",
                    "sample_idx": 0,
                    "response_text": "Step 1: Add 2 and 2.\n\nTherefore \\boxed{4}.",
                    "extracted_answer": "4",
                    "correct": True,
                    "finish_reason": "stop",
                    "total_tokens": 20,
                }
            ],
        )
        write_jsonl(
            qw_pool,
            [
                {
                    "problem_id": "p1",
                    "sample_idx": 0,
                    "response_text": "",
                    "finish_reason": "length",
                    "is_length_truncated": True,
                    "total_tokens": 100,
                }
            ],
        )
        info = build_prm_bundle(
            problems_path=p_path,
            answer_key_path=k_path,
            cohort_pools=[("deepseek", ds_pool), ("qwen3_8", qw_pool)],
            out_dir=tdir / "out",
            prefix="smoke",
            max_k=4,
        )
        assert info["n_meta"] == 2
        assert info["n_to_score"] == 1
        assert info["n_probs"] == 1


def test_round0_three_contrasts_exact_reconciliation() -> None:
    cohorts = load_all_diagnostic_cohorts()
    c1_sum, c1_rows = reconcile_contrast_1(cohorts)
    assert len(c1_rows) == 1109
    assert c1_sum["gpqa_vs_fresh2025"]["GPQA-Diamond"]["exact_minus_votelock_pp"] == pytest.approx(32.60, abs=0.02)
    assert c1_sum["gpqa_vs_fresh2025"]["GPQA-Diamond"]["terminal_acc"] == 22
    assert c1_sum["gpqa_vs_fresh2025"]["fresh2025"]["exact_minus_votelock_pp"] == pytest.approx(-13.57, abs=0.02)
    assert c1_sum["gpqa_vs_fresh2025"]["fresh2025"]["terminal_acc"] == 52

    c2_sum, c2_rows = reconcile_contrast_2(cohorts)
    assert len(c2_rows) == 456
    assert c2_sum["delta_c100_vs_budget_exact"] == pytest.approx(18.64, abs=0.02)
    assert c2_sum["delta_c100_vs_isocost_hull"] == pytest.approx(-2.55, abs=0.02)

    c3_sum, c3_rows = reconcile_contrast_3()
    assert len(c3_rows) == 180
    assert c3_sum["full_pact_billed_saving_vs_k8_pct"] == pytest.approx(51.30, abs=0.02)
    assert c3_sum["concurrency_4"]["throughput_delta_pct"] == pytest.approx(60.03, abs=0.1)
    assert c3_sum["concurrency_8"]["throughput_delta_pct"] == pytest.approx(-13.36, abs=0.1)

    audit_json = ROUND0_DIR / "wp16_three_contrasts_audit.json"
    if audit_json.is_file():
        loaded = json.loads(audit_json.read_text(encoding="utf-8"))
        assert loaded["contrast_1_exact_vs_votelock"]["total_problems_audited"] == 1109
