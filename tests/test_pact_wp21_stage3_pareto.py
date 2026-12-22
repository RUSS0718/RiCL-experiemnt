"""Offline unit tests for WP21 Stage 3 two-layer Pareto DP, Dev-Frozen OOF, and MC power gate."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_wp21_stage3_pareto_and_gate import (
    _run_stage4_power_simulation,
    compute_two_layer_pareto_cell,
    eval_schedule_vectors,
    make_gid_k_folds,
)


def test_gid_folds_disjoint_and_schedule_vectors() -> None:
    gids = [f"g_{i // 2}" for i in range(30)]
    folds = make_gid_k_folds(gids, n_folds=5, seed=123)
    assert sum(len(f) for f in folds) == 30
    seen_gids = [{gids[i] for i in f} for f in folds]
    for a in range(5):
        for b in range(a + 1, 5):
            assert seen_gids[a].isdisjoint(seen_gids[b])

    ek = np.array([2, 5, 8], dtype=np.int64)
    lat = np.full((3, 8), 2.0, dtype=np.float64)
    lat[1, 3] = 5.0
    cum_tok = np.broadcast_to(np.arange(0, 900, 100, dtype=np.float64)[None, :], (3, 9)).copy()
    cum_usd = cum_tok * 0.001
    v = eval_schedule_vectors(ek, lat, cum_tok, cum_usd, 8, [2, 2, 4])
    assert list(v["calls"].astype(int)) == [2, 8, 8]
    assert list(v["extra_calls"].astype(int)) == [0, 3, 0]
    assert list(v["rounds"].astype(int)) == [1, 3, 3]
    assert abs(float(v["wait_s"][1]) - 9.0) < 1e-12
    assert abs(float(v["extra_usd"][1]) - 0.3) < 1e-12


def test_two_layer_pareto_cell_and_power_simulation() -> None:
    rng = np.random.default_rng(2026)
    n = 40
    gids = [f"grp_{i // 2}" for i in range(n)]
    ek = rng.choice([2, 3, 4, 6, 8], size=n, p=[0.25, 0.15, 0.25, 0.2, 0.15])
    lat = rng.uniform(1.0, 10.0, size=(n, 8))
    cum_tok = np.zeros((n, 9), dtype=np.float64)
    cum_tok[:, 1:] = np.cumsum(rng.uniform(100.0, 400.0, size=(n, 8)), axis=1)
    cum_usd = cum_tok * 1e-5

    r_l3 = np.ceil(ek / 4.0)
    w_l3 = np.asarray([float(np.max(lat[i, : int(ek[i])])) for i in range(n)], dtype=np.float64)
    r_l0 = np.ceil(ek / 2.0) + 0.5
    w_l0 = w_l3 + 3.0
    r_l1b = r_l0 - 0.25
    w_l1b = w_l3 + 1.5

    cell, frows = compute_two_layer_pareto_cell(
        dataset_label="Synth_H8",
        policy_label="S_test",
        horizon=8,
        b_cap=4,
        gids=gids,
        exit_k=ek,
        lat_mat=lat,
        cum_tok=cum_tok,
        cum_usd=cum_usd,
        adaptive_rounds=r_l3,
        adaptive_wait_s=w_l3,
        l0_rounds=r_l0,
        l0_wait_s=w_l0,
        l1b_rounds=r_l1b,
        l1b_wait_s=w_l1b,
    )
    assert cell["enum_check_max_err"] is not None and cell["enum_check_max_err"] < 1e-10
    assert "usd__wait_s" in cell["taxes"]
    assert len(frows) == 36  # 3 cost axes x 2 obj axes x 6 eps caps

    pwr = _run_stage4_power_simulation(
        samples_by_policy={
            "synth_arm": {
                "r_l0": r_l0,
                "r_l1b": r_l1b,
                "r_l3": r_l3,
                "w_l0": w_l0,
                "w_l1b": w_l1b,
                "w_l3": w_l3,
                "k_ser": ek,
                "b1_stat": np.asarray(2),
                "slot_lat_sd": np.asarray(2.5),
            }
        },
        n_target=80,
        n_mc=200,
        seed=99,
    )
    assert len(pwr) == 1
    assert pwr[0]["rounds_l0_vs_l3_power"] > 0.90
