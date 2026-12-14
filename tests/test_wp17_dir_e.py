"""Offline unit tests for WP-17 Direction E queue replay and async scheduler suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_pact_wp16_modern_budget_and_queue import LIVE_B3V3_DIR, _load_live_k8_paths
from scripts.run_wp17_dir_e import DIR_E_OUT, simulate_workload


def test_lossless_scheduler_invariance() -> None:
    paths, _ = _load_live_k8_paths(LIVE_B3V3_DIR)
    assert len(paths) == 36
    sub = paths[:12]
    r_sync = simulate_workload(sub, policy="Full_PACT", scheduler="TierSync_Block6", conc=8)
    r_async = simulate_workload(sub, policy="Full_PACT", scheduler="ProblemAsync_SlotSteal", conc=8)
    assert r_sync["total_tokens"] == r_async["total_tokens"]
    assert r_sync["n_accepted"] == r_async["n_accepted"]
    assert r_sync["n_correct"] == r_async["n_correct"]
    assert r_async["slot_utilization_pct"] >= r_sync["slot_utilization_pct"]


def test_dir_e_outputs_if_generated() -> None:
    rep = DIR_E_OUT / "dir_e_report.json"
    if rep.is_file():
        data = json.loads(rep.read_text(encoding="utf-8"))
        assert (DIR_E_OUT / "figE_throughput_crossover.png").is_file()
        for inv in data["sweeps"]["lossless_invariants"]:
            assert inv["token_identical"] and inv["correct_identical"] and inv["accepted_identical"]
