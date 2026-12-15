"""Offline unit tests for PACT certification helpers and hardened support.py invariants."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ricl_experiment import pact
from ricl_experiment.pact import (
    build_fixed40_grid,
    compute_monotone_upper_concave_hull,
    compute_tpcs_support,
    group_disjoint_split,
    summarize_selective_risk,
)
from ricl_experiment.pact.support import _aggregate_weighted_clusters


def test_public_exports_in_pact_package() -> None:
    expected = (
        "build_fixed40_grid",
        "compute_monotone_upper_concave_hull",
        "summarize_selective_risk",
        "group_disjoint_split",
    )
    for name in expected:
        assert hasattr(pact, name)
        assert name in pact.__all__


def test_build_fixed40_grid_exact_formula_and_validation() -> None:
    grid = build_fixed40_grid(horizon=8, shrinkage_m=1.0, n_points=40)
    expected = [round((0.05 + 0.945 * j / 39.0) * (8.0 / 9.0), 6) for j in range(40)]
    assert grid == expected
    assert grid == sorted(grid)

    grid_h4 = build_fixed40_grid(horizon=np.int64(4), shrinkage_m=np.float64(0.5), n_points=20)
    expected_h4 = [round((0.05 + 0.945 * j / 19.0) * (4.0 / 4.5), 6) for j in range(20)]
    assert grid_h4 == expected_h4

    # Recurring ablation failure #1: n_points < 2 MUST raise ValueError
    for bad_args in ((0, 1.0, 40), (-2, 1.0, 40), (8, -0.1, 40), (8, 1.0, 1), (8, float("nan"), 40)):
        with pytest.raises(ValueError):
            build_fixed40_grid(*bad_args)

    # Recurring ablation failure #3: reject bool, string, complex as numeric args
    for bad_type_args in ((True, 1.0, 40), (8, False, 40), (8, "1.0", 40), (8, 1.0 + 0j, 40), (8, 1.0, True)):
        with pytest.raises(TypeError):
            build_fixed40_grid(*bad_type_args)  # type: ignore[arg-type]


def test_compute_monotone_upper_concave_hull_geometry_and_near_equal_cost() -> None:
    pts = [
        ("A", 1.0, 0.40),
        ("COL", 2.0, 0.60),
        ("BELOW", 1.5, 0.45),
        ("B", 3.0, 0.80),
        ("C", 6.0, 0.90),
    ]
    hull = compute_monotone_upper_concave_hull(pts, include_zero_abstain=True)
    assert [p[0] for p in hull] == ["ABSTAIN_0", "A", "B", "C"]

    # Free-disposal monotone drop + equal-cost dominance
    pts_mono = [("P1", 1.0, 0.70), ("P2", 2.0, 0.50), ("P3", 2.0, 0.70), ("P4", 4.0, 0.90)]
    assert [p[0] for p in compute_monotone_upper_concave_hull(pts_mono)] == ["ABSTAIN_0", "P1", "P4"]

    # Recurring ablation failure #2: near-zero cost high-coverage point after ABSTAIN_0 MUST NOT be dropped
    pts_near_zero = [("NEAR0", 5e-10, 0.80), ("HI", 2.0, 0.95)]
    hull_nz = compute_monotone_upper_concave_hull(pts_near_zero, include_zero_abstain=True)
    assert [p[0] for p in hull_nz] == ["NEAR0", "HI"]

    # Non-finite coordinates and malformed entries rejected
    with pytest.raises(ValueError):
        compute_monotone_upper_concave_hull([("X", float("nan"), 0.5)])
    with pytest.raises(ValueError):
        compute_monotone_upper_concave_hull([("X", 1.0, float("inf"))])
    with pytest.raises(TypeError):
        compute_monotone_upper_concave_hull(["abc"])  # type: ignore[list-item]


def test_summarize_selective_risk_empty_and_normal() -> None:
    empty_acc = summarize_selective_risk([False, False, False], [True, False, True])
    assert empty_acc["selective_risk"] is None
    assert empty_acc["n_total"] == 3
    assert empty_acc["n_accepted"] == 0
    assert empty_acc["n_errors"] == 0
    assert empty_acc["coverage"] == 0.0
    assert empty_acc["c100"] == 0.0

    empty_all = summarize_selective_risk([], [])
    assert empty_all["selective_risk"] is None
    assert empty_all["n_total"] == 0

    normal = summarize_selective_risk([True, True, True, False], [True, True, False, True])
    assert normal["n_total"] == 4
    assert normal["n_accepted"] == 3
    assert normal["n_errors"] == 1
    assert math.isclose(normal["coverage"], 0.75)
    assert math.isclose(normal["c100"], 50.0)
    assert math.isclose(normal["selective_risk"], 1.0 / 3.0)

    with pytest.raises(ValueError):
        summarize_selective_risk([True], [True, False])
    with pytest.raises(TypeError):
        summarize_selective_risk([1], [True])  # type: ignore[list-item]


def test_group_disjoint_split_zero_leakage_and_validation() -> None:
    recs = [
        {"problem_id": f"p{i}", "question_group_id": f" g{i // 3} " if i % 2 == 0 else f"g{i // 3}"}
        for i in range(30)
    ]
    cal1, ev1 = group_disjoint_split(recs, cal_frac=0.5, seed=42)
    cal2, ev2 = group_disjoint_split(recs, cal_frac=0.5, seed=42)
    assert cal1 == cal2 and ev1 == ev2

    cal_g = {r["question_group_id"].strip() for r in cal1}
    ev_g = {r["question_group_id"].strip() for r in ev1}
    assert not (cal_g & ev_g)
    assert sorted(r["problem_id"] for r in cal1 + ev1) == sorted(r["problem_id"] for r in recs)

    # Recurring ablation failure #4: reject single-group, empty, missing question_group_id, bad cal_frac
    with pytest.raises(ValueError):
        group_disjoint_split([{"question_group_id": "only_one"}, {"question_group_id": "only_one"}])
    with pytest.raises(ValueError):
        group_disjoint_split([])
    with pytest.raises(ValueError):
        group_disjoint_split([{"problem_id": "p1"}, {"problem_id": "p2"}])
    with pytest.raises(ValueError):
        group_disjoint_split(recs, cal_frac=1.0)


def test_support_hardening_nan_skip_prm_and_types() -> None:
    traces = [
        {"extracted_answer": "42", "correct": True, "is_length_truncated": False, "skip_prm": False},
        {"extracted_answer": "42", "correct": True, "is_length_truncated": False, "skip_prm": True},
    ]
    res, sup = compute_tpcs_support(traces, [0.8, 0.9], variant="full_tpcs")
    assert math.isclose(sup, 0.4)
    assert res["k_retained"] == 1
    assert res["denom"] == 2

    # Non-finite and out-of-range weights MUST raise ValueError (never silently clamp NaN -> 1.0)
    for bad_w in ([float("nan"), 0.8], [0.8, float("inf")], [float("-inf"), 0.8], [-0.1, 0.5], [1.1, 0.5]):
        with pytest.raises(ValueError):
            compute_tpcs_support(traces, bad_w, variant="full_tpcs")

    # Non-real / bool / string / complex weights MUST raise TypeError
    for bad_t in ([True, 0.5], ["0.5", 0.5], [0.5 + 0j, 0.5]):
        with pytest.raises(TypeError):
            compute_tpcs_support(traces, bad_t, variant="full_tpcs")  # type: ignore[arg-type]

    # Empty traces still validate weights length and denom >= 1 in helper
    with pytest.raises(ValueError):
        compute_tpcs_support([], [0.5])
    with pytest.raises(ValueError):
        _aggregate_weighted_clusters([], [], [], denom=0)
