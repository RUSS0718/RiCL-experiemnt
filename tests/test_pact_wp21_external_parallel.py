"""Unit tests for WP21 Stage 2 external safe parallelism (VoteLock, F2R, ESC, ReASC, boundaries)."""

from __future__ import annotations

import random
from typing import Any

from sharppar.parallel.external_parallel import (
    audit_compiler_non_monotonicity_boundaries,
    simulate_esc_path,
    simulate_f2r_path,
    simulate_reas_path,
    simulate_votelock_path,
    verify_f2r_esc_h_le_6_oracle,
    verify_reas_h_le_6_oracle,
    verify_votelock_h_le_6_oracle,
)


def _tr(ans: str | None, *, side: str = "A", lat: float = 2.0, tok: int = 120) -> dict[str, Any]:
    return {
        "extracted_answer": ans,
        "is_length_truncated": ans is None,
        "skip_prm": ans is None,
        "side": side,
        "latency_s": lat,
        "total_tokens": tok,
        "correct": ans == "42",
    }


def test_external_h_le_6_oracles_and_boundaries() -> None:
    vl = verify_votelock_h_le_6_oracle(max_horizon=6)
    assert vl["oracle_mismatches"] == 0
    assert vl["tightness_witness_failures"] == 0
    assert vl["l1b_overshoots"] == 0

    f2r_esc = verify_f2r_esc_h_le_6_oracle(max_horizon=6)
    assert f2r_esc["oracle_mismatches"] == 0

    reas = verify_reas_h_le_6_oracle(max_horizon=6)
    assert reas["oracle_mismatches"] == 0
    assert reas["l1b_overshoots"] == 0

    bnd = audit_compiler_non_monotonicity_boundaries()
    assert bnd["boundary_1_cluster_mean"]["single_leader_extremal_b_overshoots"] == 4
    assert bnd["boundary_1_cluster_mean"]["multi_candidate_exact_b"] == 3
    assert bnd["boundary_1_cluster_mean"]["h5_oracle_mismatches"] == 0
    assert bnd["boundary_2_variance_guarded"]["extremal_overshoots"] is True
    assert bnd["boundary_2_variance_guarded"]["conservative_relaxation_zero_overshoot"] is True


def test_external_path_simulators_zero_overshoot() -> None:
    rng = random.Random(20261217)
    for _ in range(10):
        seq = []
        ws = []
        for idx in range(16):
            ans = rng.choice(["42", "13", "7", None])
            w = 0.0 if ans is None else round(rng.uniform(0.3, 1.0), 2)
            seq.append(_tr(ans, side="DS" if idx % 2 == 0 else "GLM", lat=round(rng.uniform(1.0, 15.0), 2)))
            ws.append(w)

        vl_res = simulate_votelock_path(seq, ws, 16, checkable_depths=tuple(range(1, 17)), max_batch_size=8)
        for nm in ("level0_static", "level1b_leader_only", "level3_bstar"):
            assert vl_res[nm]["extra_calls"] == 0

        f2r_res = simulate_f2r_path(seq, 16, m_repeat=3, max_batch_size=4)
        assert f2r_res["protocol_safe_static"]["extra_calls"] == 0
        assert f2r_res["bstar"]["extra_calls"] == 0

        for esc_mode in ("sliding", "block"):
            esc_res = simulate_esc_path(seq, 16, window_size=2, max_batch_size=4, mode=esc_mode)
            assert esc_res["protocol_safe_static"]["extra_calls"] == 0
            assert esc_res["bstar"]["extra_calls"] == 0

        for allow_k1 in (True, False):
            reas_res = simulate_reas_path(seq, ws, 16, allow_k1=allow_k1, max_batch_size=4)
            for nm in ("protocol_safe_static", "level1b_leader_only", "bstar"):
                assert reas_res[nm]["extra_calls"] == 0
