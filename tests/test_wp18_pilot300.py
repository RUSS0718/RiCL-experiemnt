"""Unit and invariant tests for WP-18 Phase 2 Pilot-300 pipeline."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_wp18_pilot300_dataset import (
    PILOT300_DIR,
    PILOT_SOURCE_QUOTAS,
    largest_remainder_allocate,
)
from scripts.run_wp18_pilot300_collect import (
    compute_trace_api_usd,
    extract_prior_retry_telemetry,
    write_jsonl_atomic,
)
from scripts.run_wp18_pilot300_eval import (
    allocate_proportional_with_replacement,
    evaluate_pilot_screening_gates,
)
from scripts.wp17_common import load_jsonl
from scripts.wp18_core import fixed40_taus


def _matches_frozen_sha256(path: Path, expected_sha: str) -> bool:
    """Match SHA-256 across Windows (CRLF) and Linux git checkouts (LF)."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected_sha:
        return True
    crlf = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(crlf).hexdigest() == expected_sha


def test_largest_remainder_allocate_exact_totals() -> None:
    counts = {"omni_short": 1582, "olympiadbench": 385, "math500": 329}
    alloc = largest_remainder_allocate(counts, 300)
    assert alloc == PILOT_SOURCE_QUOTAS
    assert sum(alloc.values()) == 300

    sub = largest_remainder_allocate({"4.0-5.0": 508, "5.0-5.5": 475, "5.5-6.5": 24, "6.5-7.5": 5, "<4.0": 558, ">=7.5": 12}, 207)
    assert sum(sub.values()) == 207
    assert all(v >= 1 for v in sub.values())

    strat_1400 = allocate_proportional_with_replacement(PILOT_SOURCE_QUOTAS, 1400)
    assert strat_1400 == {"math500": 201, "olympiadbench": 233, "omni_short": 966}
    assert sum(strat_1400.values()) == 1400


def test_retry_waste_carry_forward_and_atomic_write(tmp_path: Path) -> None:
    first_incomplete = {
        "trace_key": "glm53|p1|0",
        "model": "GLM-5.3-Flash",
        "ok": False,
        "prompt_tokens": 120,
        "output_tokens": 450,
        "total_tokens": 570,
        "telemetry": {
            "total_attempts": 2,
            "failed_attempts": 1,
            "drop_retries": 1,
            "retry_waste_prompt_tokens": 100,
            "retry_waste_output_tokens": 50,
            "retry_waste_total_tokens": 150,
        },
    }
    prior = extract_prior_retry_telemetry(first_incomplete)
    assert prior["waste_in"] == 220
    assert prior["waste_out"] == 500
    assert prior["waste_tot"] == 720
    assert prior["total_attempts"] == 2
    assert prior["failed_attempts"] == 1

    resumed_complete = {
        "trace_key": "glm53|p1|0",
        "model": "GLM-5.3-Flash",
        "ok": True,
        "prompt_tokens": 125,
        "output_tokens": 1000,
        "total_tokens": 1125,
        "telemetry": {
            "total_attempts": prior["total_attempts"] + 1,
            "failed_attempts": prior["failed_attempts"],
            "drop_retries": prior["drop_retries"] + 1,
            "retry_waste_prompt_tokens": prior["waste_in"],
            "retry_waste_output_tokens": prior["waste_out"],
            "retry_waste_total_tokens": prior["waste_tot"],
        },
    }
    cost_table = {"models_per_1m_tokens": {"GLM-5.3-Flash": {"input": 0.12, "output": 0.42}}}
    expected_usd = ((125 + 220) * 0.12 + (1000 + 500) * 0.42) / 1_000_000.0
    assert abs(compute_trace_api_usd(resumed_complete, cost_table) - expected_usd) < 1e-12

    out_p = tmp_path / "atomic_test.jsonl"
    write_jsonl_atomic(out_p, [resumed_complete])
    assert out_p.is_file()
    assert not out_p.with_name("atomic_test.jsonl.tmp").exists()
    assert len(load_jsonl(out_p)) == 1


def test_screening_gates_boundary_behavior() -> None:
    base = {
        "pact_acc_n": 240,
        "k6_acc_n": 245,
        "pact_risk_pct": 6.25,
        "k6_risk_pct": 6.12,
        "pact_mean_usd": 0.011,
        "k6_mean_usd": 0.014,
        "full_k8_mean_usd": 0.023,
        "delta_c100_pp": -1.5,
        "rho_usd": 0.85,
    }
    assert evaluate_pilot_screening_gates(**base)["all_passed"] is True

    # Strict delta > -2.0 (at -2.0 it fails)
    f_delta = {**base, "delta_c100_pp": -2.0}
    res_d = evaluate_pilot_screening_gates(**f_delta)
    assert res_d["all_passed"] is False
    assert res_d["gates"]["paired_delta_c100_gt_minus2pp"] is False

    # rho > 0.90 fails
    f_rho = {**base, "rho_usd": 0.901}
    assert evaluate_pilot_screening_gates(**f_rho)["gates"]["actual_usd_cost_ratio_le_090"] is False

    # risk > 10.0 fails
    f_risk = {**base, "pact_risk_pct": 10.1}
    assert evaluate_pilot_screening_gates(**f_risk)["gates"]["eval_observed_risk_le_10pct"] is False

    # budget > 0.65 * k8 fails
    f_bud = {**base, "k6_mean_usd": 0.0155}
    assert evaluate_pilot_screening_gates(**f_bud)["gates"]["mean_actual_usd_le_065_k8"] is False


def test_pilot300_lock_and_disjointness_on_disk() -> None:
    lock_p = PILOT300_DIR / "wp18_pilot300_protocol_lock.json"
    if not lock_p.is_file():
        pytest.skip("Pilot-300 lock not yet built")

    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    dataset_dir = PILOT300_DIR / "dataset"
    probs_p = dataset_dir / "pilot300_problems.jsonl"
    keys_p = dataset_dir / "pilot300_answer_key.jsonl"
    res_p = dataset_dir / "pilot300_reserve_1996.jsonl"
    audit_p = dataset_dir / "wp18_pilot300_dedup_audit.json"

    assert _matches_frozen_sha256(probs_p, lock["dataset"]["problems_sha256"])
    assert _matches_frozen_sha256(keys_p, lock["dataset"]["answer_key_sha256"])
    assert _matches_frozen_sha256(res_p, lock["dataset"]["reserve_sha256"])

    probs = load_jsonl(probs_p)
    reserve = load_jsonl(res_p)
    audit = json.loads(audit_p.read_text(encoding="utf-8"))

    assert len(probs) == 300 and len(reserve) == 1996
    assert audit["pilot_blocklist_fp_gid_overlap"] == 0
    assert audit["pilot_blocklist_near_dup_097_overlap"] == 0
    assert audit["pilot_internal_near_dup_097_overlap"] == 0
    assert audit["pilot_vs_reserve_fp_overlap"] == 0
    assert audit["pilot_vs_reserve_gid_overlap"] == 0
    assert audit["pilot_non_tier1_count"] == 0

    assert lock["scope_declaration"]["wp19_locked"] is False
    assert lock["scope_declaration"]["verifier_v_enabled"] is False
    assert lock["budget_and_ltt"]["Full_PACT_H8"]["tau"] == fixed40_taus(8)[18]
    assert lock["budget_and_ltt"]["Fixed_K6_ExactStop_H6"]["tau"] == fixed40_taus(6)[16]


def test_pilot300_eval_invariants_if_completed() -> None:
    rep_p = PILOT300_DIR / "wp18_pilot300_report.json"
    if not rep_p.is_file():
        pytest.skip("Pilot-300 live evaluation report not yet produced")

    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["meta"]["n_problems"] == 300
    assert rep["meta"]["n_traces"] == 2400
    assert rep["exact_stop_audit"]["zero_mismatch_verified"] is True
    assert rep["exact_stop_audit"]["H8_exact_stop_audit"]["exact_acc_mismatch"] == 0
    assert rep["exact_stop_audit"]["H6_exact_stop_audit"]["exact_acc_mismatch"] == 0
