"""Hygiene, SHA-256, and >=0.97 cross-dataset deduplication tests for T7 track3-hard310."""

from __future__ import annotations

from pathlib import Path

from ricl_experiment.datasets.hard310 import build_hard310_split, is_near_duplicate
from ricl_experiment.datasets.manifest import normalize_problem, problem_fingerprint
from ricl_experiment.track1 import load_problem_split

EXP_ROOT = Path(__file__).resolve().parents[1]


def test_hard310_freeze_disjoint_and_near_dedup(tmp_path: Path) -> None:
    assert is_near_duplicate("Find the sum of all integers x such that x^2=4.", "Find the sum of all integers x such that x^2=4.")
    assert not is_near_duplicate("Find the smallest prime p.", "Compute the integral of cos(x) over [0, pi].")

    out_dir = tmp_path / "hard310"
    manifest = build_hard310_split(EXP_ROOT, out_dir, omni_quota=150, dedup_threshold=0.97)
    assert manifest["n_problems"] == 310
    assert manifest["source_counts"] == {
        "beyondaime": 100,
        "aime_2024": 30,
        "aime_2025": 30,
        "omni_math": 150,
    }

    selected = load_problem_split(out_dir)
    assert len(selected) == 310
    sel_fps = [problem_fingerprint(normalize_problem(p.problem)) for p in selected]
    sel_norms = [normalize_problem(p.problem) for p in selected]
    assert len(set(sel_fps)) == 310

    # Zero internal near-duplicates at 0.97 threshold
    for i in range(len(sel_norms)):
        for j in range(i + 1, len(sel_norms)):
            assert not is_near_duplicate(sel_norms[i], sel_norms[j], 0.97)

    # Zero exact or 0.97 near-duplicate overlap with any historical/dev/pilot split
    for rel in (
        "results/track2-frozen200/dataset",
        "data/track1-dev30",
        "data/track1-dev30-v2",
        "data/track3-pilot80",
    ):
        hist_probs = load_problem_split(EXP_ROOT / rel)
        hist_norms = [normalize_problem(p.problem) for p in hist_probs]
        hist_fps = {problem_fingerprint(n) for n in hist_norms}
        assert set(sel_fps).isdisjoint(hist_fps), f"Exact overlap with {rel}"
        for sn in sel_norms:
            for hn in hist_norms:
                assert not is_near_duplicate(sn, hn, 0.97), f"Near-dup overlap with {rel}"
