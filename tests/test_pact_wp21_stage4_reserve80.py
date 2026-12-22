"""Offline unit & mock tests for WP21 Stage 4 Reserve 80 3-arm Latin-square & P2-A/P2-B pipeline."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

from scripts.run_wp20_frontier_live import configure_wp20_live_clients
from scripts.run_wp21_stage4_reserve80 import (
    ARMS_3,
    HORIZON,
    _arm_summary_metrics,
    build_balanced_latin_schedule_3arm,
    build_stage4_prm_bundle,
    get_flagship_static_schedule,
    run_stage4_live_stage,
    synthesize_stage4_p2,
)
from sharppar.care_study.datasets import CareProblem


def _make_mock_problems(n: int) -> list[CareProblem]:
    sources = ("beyondaime", "aime2024", "aime2025")
    return [
        CareProblem(
            problem_id=f"mock_{i:02d}",
            question_group_id=f"{sources[i % 3]}:g{i}",
            source=sources[i % 3],
            difficulty_tag=sources[i % 3],
            split="mock_stage4",
            problem=f"Solve mock problem {i}",
            reference_answer="42",
        )
        for i in range(n)
    ]


def test_balanced_latin_schedule_3arm_80_and_4() -> None:
    sched_80 = build_balanced_latin_schedule_3arm([f"p_{i:02d}" for i in range(80)], ARMS_3, seed=20261217)
    assert len(sched_80) == 240
    # 26 full 3x3 blocks + 1 tail 2x3 block
    blocks = {int(it["block_idx"]) for it in sched_80}
    assert len(blocks) == 27
    for blk in range(26):
        blk_items = [it for it in sched_80 if int(it["block_idx"]) == blk]
        assert len(blk_items) == 9
        for w in range(3):
            assert sorted(it["arm"] for it in blk_items if int(it["wave"]) == w) == sorted(ARMS_3)
    tail_items = [it for it in sched_80 if int(it["block_idx"]) == 26]
    assert len(tail_items) == 6
    for arm in ARMS_3:
        assert sum(1 for it in tail_items if it["arm"] == arm) == 2

    # Assert max same-problem concurrency == 1 under continuous sliding dispatch
    sched_8 = build_balanced_latin_schedule_3arm([f"p_{i:02d}" for i in range(8)], ARMS_3, seed=99)
    remaining = sorted(sched_8, key=lambda it: (int(it["block_idx"]), int(it["wave"]), int(it["row_in_block"])))
    active_pids: set[str] = set()
    in_flight: list[dict[str, Any]] = []
    max_same = 0
    while remaining or in_flight:
        while remaining and len(in_flight) < 4:
            nxt_i = next((i for i, it in enumerate(remaining) if str(it["problem_id"]) not in active_pids), None)
            if nxt_i is None:
                break
            it = remaining.pop(nxt_i)
            active_pids.add(str(it["problem_id"]))
            max_same = max(max_same, len([x for x in in_flight if x["problem_id"] == it["problem_id"]]) + 1)
            in_flight.append(it)
        done = in_flight.pop(0)
        active_pids.discard(str(done["problem_id"]))
    assert max_same == 1
    assert sum(get_flagship_static_schedule()) == HORIZON


def test_stage4_mock_three_arm_and_unpadded_anchor(tmp_path: Path) -> None:
    empty_arm = _arm_summary_metrics(
        [
            {
                "k_serial": 32,
                "calls_dispatched": 32,
                "extra_calls": 0,
                "n_rounds": 4,
                "problem_wall_s": 1.0,
                "batch_wait_sum_s": 1.0,
                "accepted": False,
                "correct": False,
                "tokens_all_in": 100,
                "usd_all_in": 0.01,
                "usd_uniform_all_in": 0.01,
            }
        ]
    )
    assert empty_arm["selective_risk_pct"] is None

    probs = _make_mock_problems(8)
    clients, probe = configure_wp20_live_clients(dry_run=True)
    summary = run_stage4_live_stage(
        split_name="mock_s4",
        problems=probs,
        clients=clients,
        probe_info=probe,
        out_dir=tmp_path / "out",
        problem_workers=4,
        max_api_concurrency=16,
        overwrite=True,
        require_anchor_traces=8 * HORIZON,
    )
    arms = summary["arm_summaries"]
    assert summary["anchor_traces_collected"] == 256
    assert arms["p2_safe_b8"]["zero_overshoot_violations"] == 0
    assert arms["p2_safe_b8"]["serial_decision_mismatches"] == 0
    assert arms["protocol_safe_static_b8"]["zero_overshoot_violations"] == 0
    assert arms["protocol_safe_static_b8"]["serial_decision_mismatches"] == 0
    assert arms["full_32_complete_anchor_all32"]["mean_calls_dispatched"] == 32.0
    assert summary["live_non_degeneracy_audit"]["p2_online_naive_mismatch_rate"] > 0.0
    # Exogenous anchor k > 2 uses non-trivial mock scenarios 1,2,3 (6 of 8 problems)
    assert summary["paired_comparisons"]["nontrivial_exogenous_anchor_k_gt_2"]["n_problems"] == 6
    assert summary["paired_comparisons"]["nontrivial_coupled_anchor_replay_k_gt_2"]["padded_slot_accessed_total"] == 0


def test_stage4_resume_idempotency_and_prm_bundle_roundtrip(tmp_path: Path) -> None:
    probs = _make_mock_problems(6)
    out_dir = tmp_path / "s4"
    clients, probe = configure_wp20_live_clients(dry_run=True)
    run_stage4_live_stage(
        split_name="mock_resume",
        problems=probs,
        clients=clients,
        probe_info=probe,
        out_dir=out_dir,
        problem_workers=3,
        max_api_concurrency=12,
        overwrite=True,
    )
    runs_p = out_dir / "mock_resume_runs.jsonl"
    orig_lines = [line for line in runs_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(orig_lines) == 18
    # Drop last 2 run lines to simulate crash before final checkpoint, then resume
    runs_p.write_text("\n".join(orig_lines[:-2]) + "\n", encoding="utf-8")
    resumed = run_stage4_live_stage(
        split_name="mock_resume",
        problems=probs,
        clients=clients,
        probe_info=probe,
        out_dir=out_dir,
        problem_workers=3,
        max_api_concurrency=12,
        resume=True,
        require_anchor_traces=6 * HORIZON,
    )
    assert resumed["n_paired_problems"] == 6
    assert resumed["anchor_traces_collected"] == 192

    meta = build_stage4_prm_bundle(split_tag="mock_resume", problems=probs, out_dir=out_dir)
    assert meta["n_anchor_traces"] == 192
    assert meta["n_to_score"] > 0

    prm_dir = out_dir / "prm"
    gz_p = prm_dir / "mock_resume_prm_inputs.json.gz"
    with gzip.open(gz_p, "rt", encoding="utf-8") as fh:
        bundle = json.load(fh)

    s0_lines = [json.dumps({"trace_key": tk, "prm_last": 0.91, "ep1_prob": 0.91}) for tk, _pid, _st in bundle["i"]]
    s2_lines = [json.dumps({"trace_key": tk, "prm_last": 0.93, "ep1_prob": 0.93}) for tk, _pid, _st in bundle["i"]]
    (prm_dir / "mock_resume_stage0_scores.jsonl").write_text("\n".join(s0_lines) + "\n", encoding="utf-8")
    (prm_dir / "mock_resume_stage2b_scores.jsonl").write_text("\n".join(s2_lines) + "\n", encoding="utf-8")
    (prm_dir / "mock_resume_timing_summary.json").write_text(
        json.dumps({"gpu": "MockL4", "stage0_p_zs": {"n": len(s0_lines), "mean_ms": 100.0}, "stage2b_p_adapt": {"n": len(s2_lines), "mean_ms": 110.0}}),
        encoding="utf-8",
    )

    master = synthesize_stage4_p2(
        split_tag="mock_resume",
        problems=probs,
        out_dir=out_dir,
        include_external_gate_ab_dev=False,
        require_prm_scores=True,
    )
    assert master["blind_integrity"]["padded_slot_accessed_problems_total"] == 0
    assert master["blind_integrity"]["safe_overshoot_violations_total"] == 0
    assert master["blind_integrity"]["serial_decision_mismatches_total"] == 0
    assert len(master["p2a_lattice_rows"]) > 0
    assert len(master["p2a_external_rows"]) > 0
    assert len(master["p2a_pareto_cells"]) > 0
