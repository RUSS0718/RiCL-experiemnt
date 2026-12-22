"""Offline unit & mock tests for WP20 frontier dataset, 4x4 Latin square, and Gate A criteria."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import scripts.run_wp20_frontier_live as frontier_mod
from scripts.run_wp20_frontier_live import (
    ARMS,
    build_balanced_latin_schedule_4x4,
    build_frontier_dataset,
    configure_wp20_live_clients,
    evaluate_gate_a_criteria,
    run_frontier_schedule_stage,
)
from sharppar.care_study.datasets import CareProblem
from sharppar.parallel.sharp_parallel import simulate_serial_certified_path


def _write_test_flagship(path: Path) -> Path:
    payload = {
        "selected": {
            "policy_name": "P",
            "checkpoints": [4, 8, 16, 32],
            "horizon": 32,
            "het_tier1_agree": False,
            "shrink_m": 1.0,
            "tau": 0.55,
            "protocol_safe_static_schedule": [3, 1, 3, 1, 5] + [1] * 19,
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_frontier_dataset_build_zero_overlap_and_stratification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not (
        frontier_mod.BEYOND_AIME_PARQUET.is_file()
        and frontier_mod.AIME24_PARQUET.is_file()
        and frontier_mod.AIME25_PARQUET.is_file()
    ):
        src_dir = tmp_path / "sources"
        src_dir.mkdir(parents=True, exist_ok=True)
        by_src: dict[str, list[dict[str, str]]] = {
            "beyondaime": [],
            "aime2024": [],
            "aime2025": [],
        }
        for split in ("gate_a_20", "gate_b_60", "reserve_80"):
            p_path = frontier_mod.DATASET_DIR / f"{split}_problems.jsonl"
            k_path = frontier_mod.DATASET_DIR / f"{split}_answer_key.jsonl"
            kmap = {
                str(json.loads(ln)["problem_id"]): str(json.loads(ln)["reference_answer"])
                for ln in k_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            }
            for ln in p_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                src = str(row["source"])
                raw_id = str(row["question_group_id"]).split(":", 1)[-1]
                by_src[src].append(
                    {
                        "id": raw_id,
                        "problem": str(row["problem"]),
                        "answer": kmap[str(row["problem_id"])],
                    }
                )
        for src_name, attr_name in (
            ("beyondaime", "BEYOND_AIME_PARQUET"),
            ("aime2024", "AIME24_PARQUET"),
            ("aime2025", "AIME25_PARQUET"),
        ):
            out_pq = src_dir / f"{src_name}.parquet"
            pq.write_table(pa.Table.from_pylist(by_src[src_name]), out_pq)
            monkeypatch.setattr(frontier_mod, attr_name, out_pq)

    flagship = _write_test_flagship(tmp_path / "flagship.json")
    ds_dir = tmp_path / "dataset"
    lock = build_frontier_dataset(dataset_dir=ds_dir, flagship_path=flagship, overwrite=True, seed=20260420)
    assert lock["overlap_vs_historical_evaluated"] == 0
    assert lock["splits"]["gate_a_20"]["n_problems"] == 20
    assert lock["splits"]["gate_b_60"]["n_problems"] == 60
    assert lock["splits"]["reserve_80"]["n_problems"] == 80
    assert lock["splits"]["gate_a_20"]["quotas"] == {"beyondaime": 14, "aime2024": 3, "aime2025": 3}

    seen_fps: set[str] = set()
    for split in ("gate_a_20", "gate_b_60", "reserve_80"):
        p_rows = [json.loads(line) for line in (ds_dir / f"{split}_problems.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        for row in p_rows:
            fp = str(row["fingerprint"])
            assert fp not in seen_fps
            seen_fps.add(fp)
    assert len(seen_fps) == 160


def test_balanced_latin_schedule_4x4_and_no_same_pid_overlap() -> None:
    pids = [f"prob_{i:02d}" for i in range(12)]
    sched = build_balanced_latin_schedule_4x4(pids, ARMS, seed=99)
    assert len(sched) == 48

    # Every block has 4 waves, each wave hits all 4 arms once, each pid hits all 4 arms once
    for blk in range(3):
        blk_items = [it for it in sched if it["block_idx"] == blk]
        for w in range(4):
            w_arms = sorted(it["arm"] for it in blk_items if it["wave"] == w)
            assert w_arms == sorted(ARMS)
        for pid in pids[blk * 4 : blk * 4 + 4]:
            p_arms = sorted(it["arm"] for it in blk_items if it["problem_id"] == pid)
            assert p_arms == sorted(ARMS)

    # Simulate continuous sliding dispatch with max_workers=4 asserting active same-pid concurrency == 1
    active_counts: dict[str, int] = {}
    remaining = sorted(sched, key=lambda it: (int(it["block_idx"]), int(it["wave"]), int(it["row_in_block"])))
    max_same_pid = 0
    active_pids: set[str] = set()
    in_flight: list[dict[str, object]] = []
    while remaining or in_flight:
        while remaining and len(in_flight) < 4:
            nxt_i = next((i for i, it in enumerate(remaining) if str(it["problem_id"]) not in active_pids), None)
            if nxt_i is None:
                break
            it = remaining.pop(nxt_i)
            pid = str(it["problem_id"])
            active_pids.add(pid)
            active_counts[pid] = active_counts.get(pid, 0) + 1
            max_same_pid = max(max_same_pid, active_counts[pid])
            in_flight.append(it)
        done = in_flight.pop(0)
        d_pid = str(done["problem_id"])
        active_counts[d_pid] -= 1
        active_pids.discard(d_pid)
    assert max_same_pid == 1


def test_dry_run_mock_four_arms_non_degeneracy_and_gate_a(tmp_path: Path) -> None:
    flagship = _write_test_flagship(tmp_path / "flagship.json")
    problems = [
        CareProblem(
            problem_id=f"mock_{i:02d}",
            question_group_id=f"mock:g{i}",
            source="beyondaime",
            difficulty_tag="beyondaime",
            split="gate_a_mock",
            problem=f"Solve problem {i}",
            reference_answer="42",
        )
        for i in range(8)
    ]
    clients, probe = configure_wp20_live_clients(dry_run=True)
    summary = run_frontier_schedule_stage(
        split_name="gate_a_mock",
        problems=problems,
        clients=clients,
        probe_info=probe,
        out_dir=tmp_path / "out",
        flagship_path=flagship,
        problem_workers=4,
        max_api_concurrency=16,
        overwrite=True,
    )
    p2 = summary["arm_summaries"]["p2_safe_b8_multickpt"]
    ps = summary["arm_summaries"]["protocol_safe_static_multickpt"]
    full = summary["arm_summaries"]["full_batch_8x4_multickpt"]
    k8 = summary["arm_summaries"]["fixed_k8_selective"]

    assert p2["zero_overshoot_violations"] == 0
    assert p2["serial_decision_mismatches"] == 0
    assert ps["zero_overshoot_violations"] == 0
    assert k8["zero_overshoot_violations"] == 0
    assert full["n_problems"] == 8
    assert summary["live_naive_audit"]["batch_mismatch_rate"] > 0.0
    assert summary["live_naive_audit"]["naive_overshoot_problems"] > 0
    assert p2["c100_pct"] > k8["c100_pct"]
    assert summary["gate_a_evaluation"]["gate_a_pass"] is True
    # Also sanity-check simulate_serial_certified_path is imported cleanly
    assert callable(simulate_serial_certified_path)


def test_evaluate_gate_a_criteria_detects_failures() -> None:
    base_arms = {
        "p2_safe_b8_multickpt": {"c100_pct": 75.0, "risk_pct": 2.0, "zero_overshoot_violations": 0, "serial_decision_mismatches": 0, "batch_wait_sum_mean_s": 100.0},
        "protocol_safe_static_multickpt": {"batch_wait_sum_mean_s": 140.0},
        "full_batch_8x4_multickpt": {},
        "fixed_k8_selective": {"c100_pct": 60.0, "risk_pct": 3.0},
    }
    base_fr = {
        "p2_safe_b8_multickpt": {"efficiency_rates": {"correct_per_1m_tokens": 20.0}},
        "full_batch_8x4_multickpt": {"efficiency_rates": {"correct_per_1m_tokens": 12.0}},
    }
    ok = evaluate_gate_a_criteria(
        arm_summaries=base_arms,
        fixed_resource=base_fr,
        empirical_pass1=0.55,
        live_naive_audit={"batch_mismatch_rate": 0.75},
    )
    assert ok["gate_a_pass"] is True

    sat_arms = {**base_arms, "fixed_k8_selective": {"c100_pct": 92.0, "risk_pct": 1.0}}
    sat = evaluate_gate_a_criteria(
        arm_summaries=sat_arms,
        fixed_resource=base_fr,
        empirical_pass1=0.88,
        live_naive_audit={"batch_mismatch_rate": 0.75},
    )
    assert sat["criterion_1_non_saturation"]["pass"] is False
    assert sat["gate_a_pass"] is False

    ov_arms = {**base_arms, "p2_safe_b8_multickpt": {**base_arms["p2_safe_b8_multickpt"], "zero_overshoot_violations": 1}}
    ov = evaluate_gate_a_criteria(
        arm_summaries=ov_arms,
        fixed_resource=base_fr,
        empirical_pass1=0.55,
        live_naive_audit={"batch_mismatch_rate": 0.75},
    )
    assert ov["criterion_3_non_degeneracy_and_efficiency"]["pass"] is False
    assert ov["gate_a_pass"] is False
