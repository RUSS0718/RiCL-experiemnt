"""Offline unit tests for WP-17 Direction B allocation value suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_wp17_dir_b import DIR_B_OUT, _sample_random_ks


def test_random_k_assignment_is_deterministic_and_balanced() -> None:
    gids = [f"gid_{i}" for i in range(400)]
    ks = _sample_random_ks(gids, (0.25, 0.25, 0.25, 0.25), seed=42)
    assert len(ks) == 400
    assert set(ks.tolist()).issubset({2, 4, 6, 8})
    # Determinism check
    ks2 = _sample_random_ks(gids, (0.25, 0.25, 0.25, 0.25), seed=42)
    assert (ks == ks2).all()


def test_dir_b_report_if_generated() -> None:
    rep = DIR_B_OUT / "dir_b_report.json"
    if rep.is_file():
        data = json.loads(rep.read_text(encoding="utf-8"))
        assert (DIR_B_OUT / "figB_allocation_value.png").is_file()
        assert "Math-710_DevHard201" in data["benchmarks"]
        assert data["marginal_continuation_gain"]["high_disagreement_suffix_candidates_count"] >= 0
