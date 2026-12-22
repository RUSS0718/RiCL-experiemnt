"""WP21 Stage 4.7 (P1): Zero-Padding Re-Aggregation, Controlled Competition Intervention & Fixed Concurrency Tradeoffs."""

from __future__ import annotations

import collections
import heapq
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import t as student_t

from .adaptive_parallel_laws import compute_protocol_safe_static_schedule
from .baselines_p1 import _prefix_canons
from .certification import _require_strict_int
from .external_parallel import (
    compute_votelock_max_safe_batch,
    compute_votelock_protocol_safe_static_schedule,
    evaluate_votelock_decision,
    simulate_votelock_path,
)
from .information_lattice import (
    _build_virtual_two_cluster_state,
    _execute_scheduler_path,
    compute_level0_protocol_safe_batch,
)
from .math_equivalence import compare_math_answers
from .policy_engine import DecisionConfig, PolicySpec, PrefixState, sanitize_prefix_traces
from .sharp_parallel import (
    _synthesize_extremal_accept_state,
    _synthesize_extremal_reject_state,
    compute_max_safe_batch_from_state,
    evaluate_certified_depth_decision,
    precompute_full_depth_states,
    simulate_serial_certified_path,
)
from .wp21_p0_theory_hardening import (
    compute_level1b_history_reachable_batch,
    compute_votelock_history_reachable_l1b_batch,
)

L1B_DEFINITION_TAG = "history_reachable_stage4_6_4_8"

CONCURRENCY_LEVELS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 48, 64)
COMPETITION_DEPTHS: tuple[int, ...] = (6, 8, 12, 16, 20, 24)


def _rf(val: float | None, ndigits: int = 4) -> float | None:
    """Round finite real value to ``ndigits``, returning ``None`` for non-finite inputs."""
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def _mean_or_none(vals: Sequence[float], ndigits: int = 4) -> float | None:
    """Return rounded arithmetic mean or ``None`` when ``vals`` is empty."""
    if not vals:
        return None
    return _rf(sum(float(x) for x in vals) / float(len(vals)), ndigits)


def _max_or_none(vals: Sequence[float], ndigits: int = 4) -> float | None:
    """Return rounded maximum or ``None`` when ``vals`` is empty."""
    if not vals:
        return None
    return _rf(max(float(x) for x in vals), ndigits)


def _t_ci95(vals: Sequence[float] | np.ndarray, *, ndigits: int = 4) -> tuple[float | None, float | None, float | None]:
    """Compute sample mean and two-sided 95% Student-t CI ``(mean, lo, hi)``."""
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return None, None, None
    mu = float(np.mean(arr))
    if n == 1:
        r = _rf(mu, ndigits)
        return r, r, r
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        r = _rf(mu, ndigits)
        return r, r, r
    half = float(student_t.ppf(0.975, df=n - 1)) * sd / math.sqrt(float(n))
    return _rf(mu, ndigits), _rf(mu - half, ndigits), _rf(mu + half, ndigits)


def _to_float(row: Mapping[str, Any], key: str) -> float | None:
    raw = row.get(key)
    if raw is None or raw == "":
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


def _to_int(row: Mapping[str, Any], key: str) -> int:
    raw = row.get(key)
    if raw is None or raw == "":
        return 0
    return int(float(raw))


# ---------------------------------------------------------------------------
# P1-1: Zero-Padding Filtered Re-Aggregation
# ---------------------------------------------------------------------------


def classify_pool_regime(stage: str, pool_name: str, horizon: int) -> str:
    """Classify a table row into non-overlapping complete-pool vs partial-pool regimes."""
    h = int(horizon)
    if stage in ("stage4_lattice", "stage4_external"):
        return "H32_Complete_Gold" if h == 32 else "H8_Complete"
    if h == 8:
        return "H8_Complete"
    if h == 16:
        return "H16_Complete"
    if h == 32:
        if pool_name.startswith("K32_Combined_60"):
            return "H32_Complete_Gold"
        return "H32_PartialPool"
    return f"H{h}_Other"


def _stage3_cell_key(row: Mapping[str, Any]) -> tuple[str, str, int, int]:
    return (
        str(row["dataset"]),
        str(row["policy"]),
        int(float(row["horizon"])),
        int(float(row["B"])),
    )


def audit_zero_padding_tables(
    *,
    stage1_main_rows: Sequence[Mapping[str, Any]],
    stage1_fixed40_rows: Sequence[Mapping[str, Any]],
    stage2_external_rows: Sequence[Mapping[str, Any]],
    stage3_frontier_rows: Sequence[Mapping[str, Any]],
    stage3_summary_cells: Sequence[Mapping[str, Any]],
    stage4_lattice_rows: Sequence[Mapping[str, Any]],
    stage4_external_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit exact ``padded_slot_accessed_problems > 0`` counts & pool breakdowns across Stages 1-4."""

    def _audit_list(rows: Sequence[Mapping[str, Any]], pool_col: str) -> dict[str, Any]:
        pad_rows = [r for r in rows if _to_int(r, "padded_slot_accessed_problems") > 0]
        by_pool: dict[str, int] = collections.Counter(str(r[pool_col]) for r in pad_rows)
        return {
            "total_rows": len(rows),
            "padded_rows": len(pad_rows),
            "pad_free_rows": len(rows) - len(pad_rows),
            "padded_by_pool": dict(sorted(by_pool.items())),
        }

    s3_pad_keys = {
        _stage3_cell_key(c): int(c.get("padded_slot_accessed_problems", 0))
        for c in stage3_summary_cells
        if int(c.get("padded_slot_accessed_problems", 0)) > 0
    }
    s3_pad_cells = [
        {
            "dataset": str(c["dataset"]),
            "policy": str(c["policy"]),
            "horizon": int(c["horizon"]),
            "B": int(c["B"]),
            "padded_slot_accessed_problems": int(c["padded_slot_accessed_problems"]),
        }
        for c in stage3_summary_cells
        if int(c.get("padded_slot_accessed_problems", 0)) > 0
    ]
    s3_pad_frontier_rows = [r for r in stage3_frontier_rows if _stage3_cell_key(r) in s3_pad_keys]

    return {
        "stage1_main_grid": _audit_list(stage1_main_rows, "pool"),
        "stage1_fixed40_summary": _audit_list(stage1_fixed40_rows, "pool"),
        "stage2_external_replay": _audit_list(stage2_external_rows, "pool"),
        "stage3_pareto": {
            "total_cells": len(stage3_summary_cells),
            "padded_cells": len(s3_pad_cells),
            "pad_free_cells": len(stage3_summary_cells) - len(s3_pad_cells),
            "padded_cell_details": s3_pad_cells,
            "total_frontier_rows": len(stage3_frontier_rows),
            "padded_frontier_rows": len(s3_pad_frontier_rows),
            "pad_free_frontier_rows": len(stage3_frontier_rows) - len(s3_pad_frontier_rows),
        },
        "stage4_p2a_lattice": _audit_list(stage4_lattice_rows, "weight_view"),
        "stage4_p2a_external": _audit_list(stage4_external_rows, "weight_view"),
    }


def _reagg_metric_row(
    *,
    row_group: str,
    stage: str,
    regime: str,
    subset_label: str,
    weight_view: str,
    n_unique_problems: int,
    raw_rows: Sequence[Mapping[str, Any]],
    padfree_rows: Sequence[Mapping[str, Any]],
    complete_rows: Sequence[Mapping[str, Any]],
    metric_name: str,
    raw_key: str,
    complete_key: str | None = None,
    invariant_fn: Callable[[float | None, float | None, float | None], bool] | None = None,
    ndigits: int = 4,
) -> dict[str, Any]:
    ck = complete_key if complete_key is not None else raw_key
    raw_vals = [v for r in raw_rows if (v := _to_float(r, raw_key)) is not None]
    pf_vals = [v for r in padfree_rows if (v := _to_float(r, raw_key)) is not None]
    comp_vals = [v for r in complete_rows if (v := _to_float(r, ck)) is not None]

    raw_mu = _mean_or_none(raw_vals, ndigits)
    pf_mu = _mean_or_none(pf_vals, ndigits)
    comp_mu = _mean_or_none(comp_vals, ndigits)
    d_pf = _rf(pf_mu - raw_mu, ndigits) if (pf_mu is not None and raw_mu is not None) else None
    d_comp = _rf(comp_mu - raw_mu, ndigits) if (comp_mu is not None and raw_mu is not None) else None

    pad_gt0 = sum(1 for r in raw_rows if _to_int(r, "padded_slot_accessed_problems") > 0)
    safe_ov = sum(_to_int(r, "safe_overshoot_violations") for r in complete_rows)
    inv = True if invariant_fn is None else bool(invariant_fn(raw_mu, pf_mu, comp_mu))
    return {
        "row_group": row_group,
        "stage": stage,
        "regime": regime,
        "subset_label": subset_label,
        "weight_view": weight_view,
        "n_unique_problems": int(n_unique_problems),
        "raw_n_cells": len(raw_rows),
        "raw_pad_gt0_cells": pad_gt0,
        "padfree_n_cells": len(padfree_rows),
        "complete_n_cells": len(complete_rows),
        "metric_name": metric_name,
        "raw_value": raw_mu,
        "padfree_row_value": pf_mu,
        "complete_pool_value": comp_mu,
        "delta_padfree_minus_raw": d_pf,
        "delta_complete_minus_raw": d_comp,
        "raw_max_value": _max_or_none(raw_vals, ndigits),
        "complete_max_value": _max_or_none(comp_vals, ndigits),
        "safe_overshoot_violations": safe_ov,
        "conclusion_invariant": inv,
    }


def _infer_stage1_weight_view(pool_name: str) -> str:
    if "Binary" in pool_name or "PRMfree" in pool_name:
        return "Binary_or_PRMfree"
    if "Stage0PRM" in pool_name:
        return "Stage0_PRM"
    if "AltLlamaPRM" in pool_name:
        return "AltLlama_PRM"
    return "PRM_or_Verif"


def _invariant_positive_preserved(
    raw_mu: float | None, pf_mu: float | None, comp_mu: float | None
) -> bool:
    """Return True iff non-negative separation stays strictly positive whenever raw > 0."""
    if raw_mu is None:
        return True
    if raw_mu > 0.0:
        return (pf_mu is None or pf_mu > 0.0) and (comp_mu is None or comp_mu > 0.0)
    return (pf_mu is None or pf_mu >= 0.0) and (comp_mu is None or comp_mu >= 0.0)


def reaggregate_zero_padding_regimes(
    *,
    stage1_main_rows: Sequence[Mapping[str, Any]],
    stage1_fixed40_rows: Sequence[Mapping[str, Any]],
    stage2_external_rows: Sequence[Mapping[str, Any]],
    stage3_frontier_rows: Sequence[Mapping[str, Any]],
    stage3_summary_cells: Sequence[Mapping[str, Any]],
    stage4_lattice_rows: Sequence[Mapping[str, Any]],
    stage4_external_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit padding and re-aggregate strictly on non-overlapping ``padded_slot == 0`` regimes."""
    audit = audit_zero_padding_tables(
        stage1_main_rows=stage1_main_rows,
        stage1_fixed40_rows=stage1_fixed40_rows,
        stage2_external_rows=stage2_external_rows,
        stage3_frontier_rows=stage3_frontier_rows,
        stage3_summary_cells=stage3_summary_cells,
        stage4_lattice_rows=stage4_lattice_rows,
        stage4_external_rows=stage4_external_rows,
    )

    out_rows: list[dict[str, Any]] = []
    gt0 = _invariant_positive_preserved

    # 1. Stage-level Raw vs Pad-Free vs Complete-Pool Comparisons
    s1_pf = [r for r in stage1_main_rows if _to_int(r, "padded_slot_accessed_problems") == 0]
    s1_comp = [
        r for r in s1_pf if classify_pool_regime("stage1_main", str(r["pool"]), _to_int(r, "horizon")) != "H32_PartialPool"
    ]
    for metric_lbl, key in (
        ("mean_delta_r_l0_minus_l3", "delta_r_l0_minus_l3"),
        ("mean_delta_r_l1b_minus_l3", "delta_r_l1b_minus_l3"),
        ("mean_l3_gt_l1b_prob_rate", "l3_gt_l1b_prob_rate"),
        ("mean_delta_w_l0_minus_l3_s", "delta_w_l0_minus_l3_s"),
    ):
        out_rows.append(
            _reagg_metric_row(
                row_group="Stage_Audit",
                stage="Stage1_Main",
                regime="All_Horizons",
                subset_label="Stage1_Main_Grid_All",
                weight_view="All",
                n_unique_problems=2649,
                raw_rows=stage1_main_rows,
                padfree_rows=s1_pf,
                complete_rows=s1_comp,
                metric_name=metric_lbl,
                raw_key=key,
                invariant_fn=gt0,
            )
        )

    s1_h32_raw = [r for r in stage1_main_rows if _to_int(r, "horizon") == 32]
    s1_h32_pf = [r for r in s1_h32_raw if _to_int(r, "padded_slot_accessed_problems") == 0]
    s1_h32_comp = [r for r in s1_h32_pf if str(r["pool"]).startswith("K32_Combined_60")]
    for metric_lbl, key in (
        ("mean_delta_r_l0_minus_l3", "delta_r_l0_minus_l3"),
        ("mean_delta_r_l1b_minus_l3", "delta_r_l1b_minus_l3"),
        ("mean_l3_gt_l1b_prob_rate", "l3_gt_l1b_prob_rate"),
        ("mean_delta_w_l0_minus_l3_s", "delta_w_l0_minus_l3_s"),
    ):
        out_rows.append(
            _reagg_metric_row(
                row_group="Stage_Audit",
                stage="Stage1_Main",
                regime="H32_Only",
                subset_label="Stage1_H32_Raw_vs_K32Complete",
                weight_view="All",
                n_unique_problems=60,
                raw_rows=s1_h32_raw,
                padfree_rows=s1_h32_pf,
                complete_rows=s1_h32_comp,
                metric_name=metric_lbl,
                raw_key=key,
                invariant_fn=gt0,
            )
        )

    # Stage 1 Fixed40 (already 0 padded rows)
    for metric_lbl, key in (
        ("mean_delta_r_l0_minus_l3", "delta_r_l0_minus_l3"),
        ("mean_delta_r_l1b_minus_l3", "delta_r_l1b_minus_l3"),
        ("mean_l3_gt_l1b_prob_rate", "l3_gt_l1b_prob_rate"),
    ):
        out_rows.append(
            _reagg_metric_row(
                row_group="Stage_Audit",
                stage="Stage1_Fixed40",
                regime="All_Complete",
                subset_label="Stage1_Fixed40_All",
                weight_view="All",
                n_unique_problems=1171,
                raw_rows=stage1_fixed40_rows,
                padfree_rows=stage1_fixed40_rows,
                complete_rows=stage1_fixed40_rows,
                metric_name=metric_lbl,
                raw_key=key,
                invariant_fn=gt0,
            )
        )

    # Stage 2 External (All + per algorithm)
    s2_pf = [r for r in stage2_external_rows if _to_int(r, "padded_slot_accessed_problems") == 0]
    s2_comp = [
        r for r in s2_pf if classify_pool_regime("stage2_external", str(r["pool"]), _to_int(r, "horizon")) != "H32_PartialPool"
    ]
    for algo_lbl in ("ALL", "Exact_VoteLock", "ReASC_LTT", "ReASC_native_k1", "F2R", "ESC_sliding", "ESC_block"):
        r_sub = stage2_external_rows if algo_lbl == "ALL" else [r for r in stage2_external_rows if str(r["algorithm"]) == algo_lbl]
        p_sub = s2_pf if algo_lbl == "ALL" else [r for r in s2_pf if str(r["algorithm"]) == algo_lbl]
        c_sub = s2_comp if algo_lbl == "ALL" else [r for r in s2_comp if str(r["algorithm"]) == algo_lbl]
        for m_lbl, m_key in (
            ("mean_delta_r_stat_minus_bstar", "delta_r_stat_minus_bstar"),
            ("mean_delta_w_stat_minus_bstar_s", "delta_w_stat_minus_bstar_s"),
        ):
            out_rows.append(
                _reagg_metric_row(
                    row_group="Stage_Audit",
                    stage="Stage2_External",
                    regime="All_Horizons",
                    subset_label=f"Stage2_{algo_lbl}",
                    weight_view="All",
                    n_unique_problems=1569,
                    raw_rows=r_sub,
                    padfree_rows=p_sub,
                    complete_rows=c_sub,
                    metric_name=m_lbl,
                    raw_key=m_key,
                    invariant_fn=gt0 if algo_lbl != "ESC_block" else None,
                )
            )
        if algo_lbl in ("ALL", "Exact_VoteLock", "ReASC_LTT", "ReASC_native_k1"):
            out_rows.append(
                _reagg_metric_row(
                    row_group="Stage_Audit",
                    stage="Stage2_External",
                    regime="All_Horizons",
                    subset_label=f"Stage2_{algo_lbl}",
                    weight_view="All",
                    n_unique_problems=1569,
                    raw_rows=r_sub,
                    padfree_rows=p_sub,
                    complete_rows=c_sub,
                    metric_name="mean_delta_r_l1b_minus_bstar",
                    raw_key="delta_r_l1b_minus_bstar",
                    invariant_fn=gt0,
                )
            )

    # Stage 3 Pareto Cells (join with summary cells)
    s3_flat_raw: list[dict[str, Any]] = []
    for cell in stage3_summary_cells:
        cr = cell["taxes"]["calls__rounds"]
        cw = cell["taxes"]["calls__wait_s"]
        s3_flat_raw.append(
            {
                "dataset": str(cell["dataset"]),
                "policy": str(cell["policy"]),
                "horizon": int(cell["horizon"]),
                "B": int(cell["B"]),
                "padded_slot_accessed_problems": int(cell["padded_slot_accessed_problems"]),
                "safe_overshoot_violations": 0,
                "calls_rounds_hindsight_eps_pct": cr["hindsight_eps_match_pct"],
                "calls_rounds_dev_oof_eps_pct": cr["dev_oof_eps_match_pct_on_grid"],
                "calls_rounds_zero_extra_gap": cr["hindsight_zero_extra_beats_gap"],
                "calls_wait_hindsight_eps_pct": cw["hindsight_eps_match_pct"],
                "calls_wait_dev_oof_eps_pct": cw["dev_oof_eps_match_pct_on_grid"],
                "calls_wait_zero_extra_gap_s": cw["hindsight_zero_extra_beats_gap"],
            }
        )
    s3_flat_pf = [r for r in s3_flat_raw if r["padded_slot_accessed_problems"] == 0]
    s3_flat_comp = [
        r for r in s3_flat_pf if classify_pool_regime("stage3_pareto", r["dataset"], r["horizon"]) != "H32_PartialPool"
    ]
    for m_lbl, m_key in (
        ("calls_rounds_hindsight_eps_pct", "calls_rounds_hindsight_eps_pct"),
        ("calls_rounds_dev_oof_eps_pct", "calls_rounds_dev_oof_eps_pct"),
        ("calls_rounds_zero_extra_gap", "calls_rounds_zero_extra_gap"),
        ("calls_wait_hindsight_eps_pct", "calls_wait_hindsight_eps_pct"),
        ("calls_wait_dev_oof_eps_pct", "calls_wait_dev_oof_eps_pct"),
        ("calls_wait_zero_extra_gap_s", "calls_wait_zero_extra_gap_s"),
    ):
        out_rows.append(
            _reagg_metric_row(
                row_group="Stage_Audit",
                stage="Stage3_Pareto",
                regime="All_Horizons",
                subset_label="Stage3_Pareto_Cells",
                weight_view="All",
                n_unique_problems=460,
                raw_rows=s3_flat_raw,
                padfree_rows=s3_flat_pf,
                complete_rows=s3_flat_comp,
                metric_name=m_lbl,
                raw_key=m_key,
                invariant_fn=gt0,
            )
        )

    # 2. Non-Overlapping Regime 1: Gold-Standard Complete H=32 (Reserve_80 + K32_Combined_60, n=140)
    s4_h32_lat = [r for r in stage4_lattice_rows if _to_int(r, "horizon") == 32]
    s4_h8_lat = [r for r in stage4_lattice_rows if _to_int(r, "horizon") == 8]
    for wv in ("Binary", "Stage0_PRM", "Stage2b_PRM"):
        sub_l = [r for r in s4_h32_lat if str(r["weight_view"]) == wv]
        for m_lbl, m_key in (
            ("mean_delta_r_l0_minus_l3", "delta_r_l0_l3"),
            ("mean_delta_r_l1b_minus_l3", "delta_r_l1b_l3"),
            ("mean_delta_w_l0_minus_l3_s", "delta_w_l0_l3_s"),
        ):
            out_rows.append(
                _reagg_metric_row(
                    row_group="Regime1_H32_Gold",
                    stage="Stage4_P2A_Lattice",
                    regime="H32_Complete_Gold",
                    subset_label=f"Reserve_80_{wv}_H32",
                    weight_view=wv,
                    n_unique_problems=80,
                    raw_rows=sub_l,
                    padfree_rows=sub_l,
                    complete_rows=sub_l,
                    metric_name=m_lbl,
                    raw_key=m_key,
                    invariant_fn=gt0,
                )
            )
        sub_e = [r for r in stage4_external_rows if str(r["weight_view"]) == wv]
        for m_lbl, m_key in (
            ("mean_delta_r_stat_minus_bstar", "delta_r_stat_bstar"),
            ("mean_delta_r_l1b_minus_bstar", "delta_r_l1b_bstar"),
            ("mean_delta_w_stat_minus_bstar_s", "delta_w_stat_bstar_s"),
        ):
            out_rows.append(
                _reagg_metric_row(
                    row_group="Regime1_H32_Gold",
                    stage="Stage4_P2A_External",
                    regime="H32_Complete_Gold",
                    subset_label=f"Reserve_80_{wv}_H32",
                    weight_view=wv,
                    n_unique_problems=80,
                    raw_rows=sub_e,
                    padfree_rows=sub_e,
                    complete_rows=sub_e,
                    metric_name=m_lbl,
                    raw_key=m_key,
                    invariant_fn=gt0 if m_key != "delta_r_l1b_bstar" else None,
                )
            )

    for wv, p_nm in (("Binary", "K32_Combined_60_Binary_H32"), ("Stage0_PRM", "K32_Combined_60_PRM_H32")):
        sub_k_lat = [r for r in s1_h32_comp if str(r["pool"]) == p_nm]
        for m_lbl, m_key in (
            ("mean_delta_r_l0_minus_l3", "delta_r_l0_minus_l3"),
            ("mean_delta_r_l1b_minus_l3", "delta_r_l1b_minus_l3"),
            ("mean_l3_gt_l1b_prob_rate", "l3_gt_l1b_prob_rate"),
            ("mean_delta_w_l0_minus_l3_s", "delta_w_l0_minus_l3_s"),
        ):
            out_rows.append(
                _reagg_metric_row(
                    row_group="Regime1_H32_Gold",
                    stage="Stage1_Main",
                    regime="H32_Complete_Gold",
                    subset_label=p_nm,
                    weight_view=wv,
                    n_unique_problems=60,
                    raw_rows=sub_k_lat,
                    padfree_rows=sub_k_lat,
                    complete_rows=sub_k_lat,
                    metric_name=m_lbl,
                    raw_key=m_key,
                    invariant_fn=gt0,
                )
            )
        sub_k_ext = [r for r in s2_comp if str(r["pool"]) == p_nm]
        for m_lbl, m_key in (
            ("mean_delta_r_stat_minus_bstar", "delta_r_stat_minus_bstar"),
            ("mean_delta_r_l1b_minus_bstar", "delta_r_l1b_minus_bstar"),
            ("mean_delta_w_stat_minus_bstar_s", "delta_w_stat_minus_bstar_s"),
        ):
            out_rows.append(
                _reagg_metric_row(
                    row_group="Regime1_H32_Gold",
                    stage="Stage2_External",
                    regime="H32_Complete_Gold",
                    subset_label=p_nm,
                    weight_view=wv,
                    n_unique_problems=60,
                    raw_rows=sub_k_ext,
                    padfree_rows=sub_k_ext,
                    complete_rows=sub_k_ext,
                    metric_name=m_lbl,
                    raw_key=m_key,
                    invariant_fn=gt0 if m_key != "delta_r_l1b_bstar" else None,
                )
            )

    # Pooled n=140 Gold H=32 (Reserve_80 + K32_Combined_60) across matched Lattice policies (B=8) & External
    res80_b8_match = {
        "S_sparse_t0.45": ("S", "2,4,6,12,18,24,32", 0.45),
        "S_sparse_t0.35": ("S", "2,4,6,12,18,24,32", 0.35),
        "Exact_Stop_t0.35": ("Exact_Stop", ",".join(str(x) for x in range(2, 33, 2)), 0.35),
        "Exact_Stop_t0.45": ("Exact_Stop", ",".join(str(x) for x in range(2, 33, 2)), 0.45),
        "Exact_Stop_t0.55": ("Exact_Stop", ",".join(str(x) for x in range(2, 33, 2)), 0.55),
        "P_sparse_t0.45": ("P", "4,8,16,32", 0.45),
        "P_sparse_t0.55": ("P", "4,8,16,32", 0.55),
        "K2_then_Exact_t0.35": ("K2_then_Exact_Stop", ",".join(str(x) for x in range(2, 33, 2)), 0.35),
    }
    for wv_res, wv_k32, wv_lbl in (
        ("Binary", "K32_Combined_60_Binary_H32", "Binary"),
        ("Stage0_PRM", "K32_Combined_60_PRM_H32", "Stage0_PRM"),
        ("Stage2b_PRM", "K32_Combined_60_PRM_H32", "Stage2b_vs_QwenPRM"),
    ):
        r80_map = {str(r["policy_label"]): r for r in s4_h32_lat if str(r["weight_view"]) == wv_res}
        k32_map = {
            (str(r["policy"]), str(r["checkpoints"]), round(float(r["tau"]), 4)): r
            for r in s1_h32_comp
            if str(r["pool"]) == wv_k32 and _to_int(r, "B") == 8
        }
        dr03_pooled: list[dict[str, Any]] = []
        for plbl, (pname, cps, tv) in res80_b8_match.items():
            rr = r80_map.get(plbl)
            rk = k32_map.get((pname, cps, round(tv, 4)))
            if rr is None or rk is None:
                continue
            w_dr03 = (80.0 * float(rr["delta_r_l0_l3"]) + 60.0 * float(rk["delta_r_l0_minus_l3"])) / 140.0
            w_dr1b3 = (80.0 * float(rr["delta_r_l1b_l3"]) + 60.0 * float(rk["delta_r_l1b_minus_l3"])) / 140.0
            w_dw03 = (80.0 * float(rr["delta_w_l0_l3_s"]) + 60.0 * float(rk["delta_w_l0_minus_l3_s"])) / 140.0
            dr03_pooled.append(
                {
                    "padded_slot_accessed_problems": 0,
                    "safe_overshoot_violations": 0,
                    "delta_r_l0_minus_l3": w_dr03,
                    "delta_r_l1b_minus_l3": w_dr1b3,
                    "delta_w_l0_minus_l3_s": w_dw03,
                }
            )
        for m_lbl, m_key in (
            ("mean_delta_r_l0_minus_l3", "delta_r_l0_minus_l3"),
            ("mean_delta_r_l1b_minus_l3", "delta_r_l1b_minus_l3"),
            ("mean_delta_w_l0_minus_l3_s", "delta_w_l0_minus_l3_s"),
        ):
            out_rows.append(
                _reagg_metric_row(
                    row_group="Regime1_H32_Gold_Pooled140",
                    stage="Stage1+Stage4_Lattice_B8",
                    regime="H32_Complete_Gold",
                    subset_label="Reserve80_plus_K32_60_Pooled140",
                    weight_view=wv_lbl,
                    n_unique_problems=140,
                    raw_rows=dr03_pooled,
                    padfree_rows=dr03_pooled,
                    complete_rows=dr03_pooled,
                    metric_name=m_lbl,
                    raw_key=m_key,
                    invariant_fn=gt0,
                )
            )

    # 3. Regime 2: Complete H=16 (main100_hard_H16 + K32_Combined_60_H16, n=160)
    s1_h16 = [r for r in s1_comp if _to_int(r, "horizon") == 16]
    s2_h16 = [r for r in s2_comp if _to_int(r, "horizon") == 16]
    s3_h16 = [r for r in s3_flat_comp if int(r["horizon"]) == 16]
    for pool_lbl, n_p in (
        ("ALL_H16", 160),
        ("main100_hard_Binary_H16", 100),
        ("main100_hard_Stage0PRM_H16", 100),
        ("K32_Combined_60_Binary_H16", 60),
        ("K32_Combined_60_PRM_H16", 60),
    ):
        sub1 = s1_h16 if pool_lbl == "ALL_H16" else [r for r in s1_h16 if str(r["pool"]) == pool_lbl]
        for m_lbl, m_key in (
            ("mean_delta_r_l0_minus_l3", "delta_r_l0_minus_l3"),
            ("mean_delta_r_l1b_minus_l3", "delta_r_l1b_minus_l3"),
            ("mean_delta_w_l0_minus_l3_s", "delta_w_l0_minus_l3_s"),
        ):
            out_rows.append(
                _reagg_metric_row(
                    row_group="Regime2_H16_Complete",
                    stage="Stage1_Main",
                    regime="H16_Complete",
                    subset_label=pool_lbl,
                    weight_view="All" if pool_lbl == "ALL_H16" else _infer_stage1_weight_view(pool_lbl),
                    n_unique_problems=n_p,
                    raw_rows=sub1,
                    padfree_rows=sub1,
                    complete_rows=sub1,
                    metric_name=m_lbl,
                    raw_key=m_key,
                    invariant_fn=gt0,
                )
            )
    for m_lbl, m_key in (
        ("mean_delta_r_stat_minus_bstar", "delta_r_stat_minus_bstar"),
        ("mean_delta_r_l1b_minus_bstar", "delta_r_l1b_minus_bstar"),
        ("mean_delta_w_stat_minus_bstar_s", "delta_w_stat_minus_bstar_s"),
    ):
        out_rows.append(
            _reagg_metric_row(
                row_group="Regime2_H16_Complete",
                stage="Stage2_External",
                regime="H16_Complete",
                subset_label="ALL_H16",
                weight_view="All",
                n_unique_problems=160,
                raw_rows=s2_h16,
                padfree_rows=s2_h16,
                complete_rows=s2_h16,
                metric_name=m_lbl,
                raw_key=m_key,
                invariant_fn=gt0,
            )
        )
    out_rows.append(
        _reagg_metric_row(
            row_group="Regime2_H16_Complete",
            stage="Stage3_Pareto",
            regime="H16_Complete",
            subset_label="main100_hard_Binary_H16_Complete",
            weight_view="Binary",
            n_unique_problems=100,
            raw_rows=s3_h16,
            padfree_rows=s3_h16,
            complete_rows=s3_h16,
            metric_name="calls_rounds_hindsight_eps_pct",
            raw_key="calls_rounds_hindsight_eps_pct",
            invariant_fn=gt0,
        )
    )

    # 4. Regime 3: Complete H=8 (All H=8 pools across Stage 1, 2, 3, 4)
    s1_h8 = [r for r in s1_comp if _to_int(r, "horizon") == 8]
    s2_h8 = [r for r in s2_comp if _to_int(r, "horizon") == 8]
    s3_h8 = [r for r in s3_flat_comp if int(r["horizon"]) == 8]
    for m_lbl, m_key in (
        ("mean_delta_r_l0_minus_l3", "delta_r_l0_minus_l3"),
        ("mean_delta_r_l1b_minus_l3", "delta_r_l1b_minus_l3"),
        ("mean_delta_w_l0_minus_l3_s", "delta_w_l0_minus_l3_s"),
    ):
        out_rows.append(
            _reagg_metric_row(
                row_group="Regime3_H8_Complete",
                stage="Stage1_Main",
                regime="H8_Complete",
                subset_label="ALL_H8_Pools",
                weight_view="All",
                n_unique_problems=2589,
                raw_rows=s1_h8,
                padfree_rows=s1_h8,
                complete_rows=s1_h8,
                metric_name=m_lbl,
                raw_key=m_key,
                invariant_fn=gt0,
            )
        )
    for pool_nm in sorted({str(r["pool"]) for r in s1_h8}):
        sub_p = [r for r in s1_h8 if str(r["pool"]) == pool_nm]
        n_p = _to_int(sub_p[0], "n_problems")
        out_rows.append(
            _reagg_metric_row(
                row_group="Regime3_H8_Complete",
                stage="Stage1_Main",
                regime="H8_Complete",
                subset_label=pool_nm,
                weight_view=_infer_stage1_weight_view(pool_nm),
                n_unique_problems=n_p,
                raw_rows=sub_p,
                padfree_rows=sub_p,
                complete_rows=sub_p,
                metric_name="mean_delta_r_l0_minus_l3",
                raw_key="delta_r_l0_minus_l3",
                invariant_fn=gt0,
            )
        )
    for m_lbl, m_key in (
        ("mean_delta_r_stat_minus_bstar", "delta_r_stat_minus_bstar"),
        ("mean_delta_r_l1b_minus_bstar", "delta_r_l1b_minus_bstar"),
    ):
        out_rows.append(
            _reagg_metric_row(
                row_group="Regime3_H8_Complete",
                stage="Stage2_External",
                regime="H8_Complete",
                subset_label="ALL_H8_External",
                weight_view="All",
                n_unique_problems=1569,
                raw_rows=s2_h8,
                padfree_rows=s2_h8,
                complete_rows=s2_h8,
                metric_name=m_lbl,
                raw_key=m_key,
                invariant_fn=gt0,
            )
        )
    out_rows.append(
        _reagg_metric_row(
            row_group="Regime3_H8_Complete",
            stage="Stage3_Pareto",
            regime="H8_Complete",
            subset_label="Pilot300_H8",
            weight_view="Stage2b_PRM",
            n_unique_problems=300,
            raw_rows=s3_h8,
            padfree_rows=s3_h8,
            complete_rows=s3_h8,
            metric_name="calls_rounds_hindsight_eps_pct",
            raw_key="calls_rounds_hindsight_eps_pct",
            invariant_fn=gt0,
        )
    )
    out_rows.append(
        _reagg_metric_row(
            row_group="Regime3_H8_Complete",
            stage="Stage4_P2A_Lattice",
            regime="H8_Complete",
            subset_label="Reserve_80_H8",
            weight_view="All_3Views",
            n_unique_problems=80,
            raw_rows=s4_h8_lat,
            padfree_rows=s4_h8_lat,
            complete_rows=s4_h8_lat,
            metric_name="mean_delta_r_l0_minus_l3",
            raw_key="delta_r_l0_l3",
            invariant_fn=gt0,
        )
    )

    all_invariant = all(bool(r["conclusion_invariant"]) for r in out_rows if r["metric_name"] != "mean_delta_r_stat_minus_bstar" or r["subset_label"] != "Stage2_ESC_block")
    return {
        "audit": audit,
        "reaggregate_rows": out_rows,
        "all_headline_separations_invariant": all_invariant,
        "total_safe_overshoot_violations_complete_pools": sum(int(r["safe_overshoot_violations"]) for r in out_rows),
    }


# ---------------------------------------------------------------------------
# P1-2: Controlled Same-Threshold, Varying-Competition Intervention
# ---------------------------------------------------------------------------


def build_p1_2_policy_specs() -> list[dict[str, Any]]:
    """Return canonical policy configurations used across P1-2 Part A and Part B."""
    d_32 = tuple(range(2, 33))
    d_vl = tuple(range(1, 33))
    return [
        {
            "policy_label": "S_sparse_t0.45",
            "policy": "S",
            "tau": 0.45,
            "kind": "lattice",
            "spec": PolicySpec("S", (2, 4, 6, 12, 18, 24, 32), 32, het_tier1_agree=True, shrink_m=1.0),
            "checkable_depths": d_32,
        },
        {
            "policy_label": "S_sparse_t0.35",
            "policy": "S",
            "tau": 0.35,
            "kind": "lattice",
            "spec": PolicySpec("S", (2, 4, 6, 12, 18, 24, 32), 32, het_tier1_agree=True, shrink_m=1.0),
            "checkable_depths": d_32,
        },
        {
            "policy_label": "Exact_Stop_t0.35",
            "policy": "Exact_Stop",
            "tau": 0.35,
            "kind": "lattice",
            "spec": PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True, shrink_m=1.0),
            "checkable_depths": d_32,
        },
        {
            "policy_label": "Exact_Stop_t0.45",
            "policy": "Exact_Stop",
            "tau": 0.45,
            "kind": "lattice",
            "spec": PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True, shrink_m=1.0),
            "checkable_depths": d_32,
        },
        {
            "policy_label": "VoteLock_exact_tie",
            "policy": "Exact_VoteLock",
            "tau": 0.0,
            "kind": "votelock",
            "spec": None,
            "checkable_depths": d_vl,
        },
    ]


def is_prefix_count_realizable_nonhalting(
    *,
    k: int,
    w1: int,
    w2: int,
    horizon: int,
    kind: str,
    pol: PolicySpec | None,
    cfg: DecisionConfig | None,
    d_cps: tuple[int, ...],
    exact_tie_aware: bool = False,
) -> bool:
    """Return True iff integer prefix counts ``(w1, w2, k - w1 - w2 singletons)`` can reach ``k`` alive."""
    rem_s_tot = k - w1 - w2
    if w1 < 0 or w2 < 0 or w2 > w1 or rem_s_tot < 0:
        return False
    d_set = set(d_cps)
    het_flag = bool(pol.het_tier1_agree) if pol is not None else False
    # For k==2 with het=True, slot 2 can use same family when needed so k2_het_agree=False.
    visited: set[tuple[int, int, int]] = set()

    def _alive_at(t: int, c1: int, c2: int) -> bool:
        if t == 0 or t not in d_set:
            return True
        ns = t - c1 - c2
        masses = sorted(
            [m for m in (float(c1), float(c2), 1.0 if ns > 0 else 0.0) if m > 0.0],
            reverse=True,
        )
        mw1 = masses[0] if masses else 0.0
        mw2 = masses[1] if len(masses) > 1 else 0.0
        st = _build_virtual_two_cluster_state(
            k=t,
            horizon=horizon,
            w1=mw1,
            w2=mw2,
            slot2_distinct_family=bool(het_flag and (t != 2 or mw1 > 1.0)),
        )
        assert st is not None
        if kind == "lattice":
            assert pol is not None and cfg is not None
            return evaluate_certified_depth_decision(
                st, pol, cfg, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
            )["action"] == "continue"
        return evaluate_votelock_decision(
            st, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
        )["action"] == "continue"

    stack: list[tuple[int, int, int]] = [(0, 0, 0)]
    while stack:
        t, c1, c2 = stack.pop()
        if t == k:
            return True
        if (t, c1, c2) in visited:
            continue
        visited.add((t, c1, c2))
        nt = t + 1
        ns_cur = t - c1 - c2
        if c1 < w1 and _alive_at(nt, c1 + 1, c2):
            stack.append((nt, c1 + 1, c2))
        if c2 < w2 and _alive_at(nt, c1, c2 + 1):
            stack.append((nt, c1, c2 + 1))
        if ns_cur < rem_s_tot and _alive_at(nt, c1, c2):
            stack.append((nt, c1, c2))
    return False


def verify_virtual_state_tightness(
    st: PrefixState,
    *,
    horizon: int,
    max_batch_size: int,
    kind: str,
    pol: PolicySpec | None,
    cfg: DecisionConfig | None,
    d_cps: tuple[int, ...],
    exact_tie_aware: bool = False,
) -> bool:
    """Verify exact tightness of ``b*`` against extremal suffix state transitions."""
    k = int(st.k)
    if kind == "lattice":
        assert pol is not None and cfg is not None
        s2_het = bool(pol.het_tier1_agree)
        res_b = compute_max_safe_batch_from_state(
            st, horizon, pol, cfg, checkable_depths=d_cps, max_batch_size=max_batch_size,
            slot2_distinct_family=s2_het, exact_tie_aware=exact_tie_aware, include_witness=True,
        )
        res_u = compute_max_safe_batch_from_state(
            st, horizon, pol, cfg, checkable_depths=d_cps, max_batch_size=horizon,
            slot2_distinct_family=s2_het, exact_tie_aware=exact_tie_aware, include_witness=True,
        )
    else:
        s2_het = False
        res_b = compute_votelock_max_safe_batch(
            st, horizon, checkable_depths=d_cps, max_batch_size=max_batch_size,
            exact_tie_aware=exact_tie_aware, include_witness=True,
        )
        res_u = compute_votelock_max_safe_batch(
            st, horizon, checkable_depths=d_cps, max_batch_size=horizon,
            exact_tie_aware=exact_tie_aware, include_witness=True,
        )

    b_star = int(res_b["b_star"])
    unclip = int(res_u["unclipped_safe_batch"])
    t_min = int(res_u["t_min"])
    if b_star != min(max_batch_size, unclip) or t_min != k + unclip:
        return False

    # Verify both reject and accept extremal paths stay non-halting strictly before t_min
    d_set = set(d_cps)
    for t_mid in range(k + 1, t_min):
        if t_mid not in d_set:
            continue
        st_rej = _synthesize_extremal_reject_state(st, horizon=horizon, target_t=t_mid)
        st_acc, _, _ = _synthesize_extremal_accept_state(st, horizon=horizon, target_t=t_mid, slot2_distinct_family=s2_het)
        if kind == "lattice":
            assert pol is not None and cfg is not None
            if evaluate_certified_depth_decision(st_rej, pol, cfg, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware)["action"] != "continue":
                return False
            if evaluate_certified_depth_decision(st_acc, pol, cfg, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware)["action"] != "continue":
                return False
        else:
            if evaluate_votelock_decision(st_acc, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware)["action"] != "continue":
                return False

    # Verify t_min itself halts under extremal state (or equals horizon)
    if t_min < horizon:
        st_rej_t = _synthesize_extremal_reject_state(st, horizon=horizon, target_t=t_min)
        st_acc_t, _, _ = _synthesize_extremal_accept_state(st, horizon=horizon, target_t=t_min, slot2_distinct_family=s2_het)
        if kind == "lattice":
            assert pol is not None and cfg is not None
            r_halt = evaluate_certified_depth_decision(st_rej_t, pol, cfg, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware)["action"] != "continue"
            a_halt = evaluate_certified_depth_decision(st_acc_t, pol, cfg, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware)["action"] != "continue"
            return bool(r_halt or a_halt)
        return evaluate_votelock_decision(st_acc_t, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware)["action"] != "continue"
    return True


def run_controlled_synthetic_competition_sweep(
    *,
    horizon: int = 32,
    max_batch_size: int = 8,
    depths: Sequence[int] = COMPETITION_DEPTHS,
) -> dict[str, Any]:
    """Run Part A exact synthetic causal intervention fixing ``(policy, tau, k, W1)`` while sweeping ``W2``."""
    h = _require_strict_int(horizon, "horizon", min_value=2)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    p_specs = build_p1_2_policy_specs()
    rows: list[dict[str, Any]] = []
    slice_summaries: list[dict[str, Any]] = []

    monotonicity_violations = 0
    tightness_failures = 0
    l0_l1b_bstar_violations = 0
    history_unreachable_realizable_violations = 0

    for pdef in p_specs:
        plbl = str(pdef["policy_label"])
        kind = str(pdef["kind"])
        pol: PolicySpec | None = pdef["spec"]
        tau = float(pdef["tau"])
        cfg = DecisionConfig(tau=tau) if kind == "lattice" else None
        d_cps: tuple[int, ...] = pdef["checkable_depths"]
        exact_tie = kind == "votelock"
        s2_het = bool(pol.het_tier1_agree) if pol is not None else False

        if kind == "lattice":
            assert pol is not None and cfg is not None
            base = compute_protocol_safe_static_schedule(
                h, pol, cfg, checkable_depths=d_cps, max_batch_size=h, slot2_distinct_family=s2_het
            )
        else:
            base = compute_votelock_protocol_safe_static_schedule(
                h, checkable_depths=d_cps, max_batch_size=b_cap, exact_tie_aware=True
            )

        for k in depths:
            b0 = (
                int(compute_level0_protocol_safe_batch(
                    k, h, pol, cfg, checkable_depths=d_cps, max_batch_size=b_cap,
                    slot2_distinct_family=s2_het, static_base_info=base,
                )["b_safe"])
                if kind == "lattice"
                else int(base["per_depth_step"][k])
            )

            # Collect all (k, W1) slices showing realizable competitive boost; fallback to representative slice if 0 boost at depth k.
            depth_boost_slices: list[tuple[int, int, list[dict[str, Any]]]] = []
            fallback_slice: tuple[int, int, list[dict[str, Any]]] | None = None

            for w1 in range(1, k + 1):
                w2_max = min(w1, k - w1)
                if kind == "lattice":
                    assert pol is not None and cfg is not None
                    l1b_info = compute_level1b_history_reachable_batch(
                        k,
                        float(w1),
                        h,
                        pol,
                        cfg,
                        checkable_depths=d_cps,
                        max_batch_size=b_cap,
                        slot2_distinct_family=s2_het,
                        exact_tie_aware=exact_tie,
                    )
                else:
                    l1b_info = compute_votelock_history_reachable_l1b_batch(
                        k,
                        float(w1),
                        h,
                        checkable_depths=d_cps,
                        max_batch_size=b_cap,
                        mode="exact_tie_aware",
                    )
                l1b_reachable = bool(l1b_info.get("history_reachable", False))
                b1b: int | None = int(l1b_info["b_safe"]) if l1b_reachable else None
                t_min_l1b: int | None = int(l1b_info["t_min"]) if l1b_reachable else None

                cand_rows: list[dict[str, Any]] = []
                realizable_bs: list[int] = []
                for w2 in range(w2_max + 1):
                    st = _build_virtual_two_cluster_state(
                        k=k, horizon=h, w1=float(w1), w2=float(w2), slot2_distinct_family=s2_het
                    )
                    assert st is not None
                    is_alive = (
                        evaluate_certified_depth_decision(st, pol, cfg, checkable_depths=d_cps)["action"] == "continue"
                        if kind == "lattice"
                        else evaluate_votelock_decision(st, checkable_depths=d_cps, exact_tie_aware=True)["action"] == "continue"
                    )
                    is_real = is_alive and is_prefix_count_realizable_nonhalting(
                        k=k, w1=w1, w2=w2, horizon=h, kind=kind, pol=pol, cfg=cfg, d_cps=d_cps, exact_tie_aware=exact_tie
                    )
                    if is_real and not l1b_reachable:
                        history_unreachable_realizable_violations += 1
                    if not is_alive:
                        cand_rows.append(
                            {
                                "policy_label": plbl,
                                "policy": str(pdef["policy"]),
                                "tau": tau,
                                "exact_tie_aware": exact_tie,
                                "horizon": h,
                                "B": b_cap,
                                "k": k,
                                "W1": w1,
                                "W2": w2,
                                "w2_over_w1": round(w2 / float(w1), 4),
                                "is_alive_at_k": False,
                                "realizable_nonhalting": False,
                                "l1b_history_reachable": l1b_reachable,
                                "b_l0": b0,
                                "b_l1b": b1b,
                                "b_star": None,
                                "delta_b_vs_l1b": None,
                                "delta_b_vs_l0": None,
                                "t_min_l1b": t_min_l1b,
                                "t_min_bstar": None,
                                "binding_depth_shift": None,
                                "binding_reason": "already_stopped",
                                "tightness_verified": True,
                            }
                        )
                        continue

                    res = (
                        compute_max_safe_batch_from_state(
                            st, h, pol, cfg, checkable_depths=d_cps, max_batch_size=b_cap,
                            slot2_distinct_family=s2_het, include_witness=False,
                        )
                        if kind == "lattice"
                        else compute_votelock_max_safe_batch(
                            st, h, checkable_depths=d_cps, max_batch_size=b_cap, exact_tie_aware=True, include_witness=False
                        )
                    )
                    b_star = int(res["b_star"])
                    t_min = int(res["t_min"])
                    tight_ok = verify_virtual_state_tightness(
                        st, horizon=h, max_batch_size=b_cap, kind=kind, pol=pol, cfg=cfg, d_cps=d_cps, exact_tie_aware=exact_tie
                    )
                    if not tight_ok:
                        tightness_failures += 1
                    # Lattice order b0 <= b_l1b_hist <= b_star holds on all history-reachable non-halting prefixes.
                    if is_real:
                        if b1b is None or not (b0 <= b1b <= b_star):
                            l0_l1b_bstar_violations += 1
                        realizable_bs.append(b_star)
                    cand_rows.append(
                        {
                            "policy_label": plbl,
                            "policy": str(pdef["policy"]),
                            "tau": tau,
                            "exact_tie_aware": exact_tie,
                            "horizon": h,
                            "B": b_cap,
                            "k": k,
                            "W1": w1,
                            "W2": w2,
                            "w2_over_w1": round(w2 / float(w1), 4),
                            "is_alive_at_k": True,
                            "realizable_nonhalting": bool(is_real),
                            "l1b_history_reachable": l1b_reachable,
                            "b_l0": b0,
                            "b_l1b": b1b,
                            "b_star": b_star,
                            "delta_b_vs_l1b": (b_star - b1b) if b1b is not None else None,
                            "delta_b_vs_l0": b_star - b0,
                            "t_min_l1b": t_min_l1b,
                            "t_min_bstar": t_min,
                            "binding_depth_shift": (t_min - t_min_l1b) if t_min_l1b is not None else None,
                            "binding_reason": str(res["binding_reason"]),
                            "tightness_verified": bool(tight_ok),
                        }
                    )

                # Check monotonicity over all alive points in W2 order
                alive_seq = [int(r["b_star"]) for r in cand_rows if r["is_alive_at_k"]]
                for idx in range(len(alive_seq) - 1):
                    if alive_seq[idx + 1] < alive_seq[idx]:
                        monotonicity_violations += 1

                if len(realizable_bs) >= 2 and b1b is not None:
                    max_boost = max(realizable_bs) - b1b
                    if max_boost > 0:
                        depth_boost_slices.append((max_boost, w1, cand_rows))
                    elif fallback_slice is None or w1 == max(1, k // 2):
                        fallback_slice = (0, w1, cand_rows)

            chosen = depth_boost_slices if depth_boost_slices else ([fallback_slice] if fallback_slice is not None else [])
            for max_boost, w1_val, sl_rows in chosen:
                rows.extend(sl_rows)
                real_rows = [r for r in sl_rows if r["realizable_nonhalting"]]
                slice_summaries.append(
                    {
                        "policy_label": plbl,
                        "k": k,
                        "W1": w1_val,
                        "b_l0": b0,
                        "b_l1b": real_rows[0]["b_l1b"],
                        "min_realizable_w2": real_rows[0]["W2"],
                        "max_realizable_w2": real_rows[-1]["W2"],
                        "min_realizable_bstar": real_rows[0]["b_star"],
                        "max_realizable_bstar": real_rows[-1]["b_star"],
                        "max_delta_b_vs_l1b": max_boost,
                        "max_binding_depth_shift": max(int(r["binding_depth_shift"]) for r in real_rows),
                    }
                )

    if (
        monotonicity_violations != 0
        or tightness_failures != 0
        or l0_l1b_bstar_violations != 0
        or history_unreachable_realizable_violations != 0
    ):
        raise AssertionError(
            f"P1-2 Part A invariant breach: mono={monotonicity_violations}, "
            f"tight={tightness_failures}, order={l0_l1b_bstar_violations}, "
            f"unreach_real={history_unreachable_realizable_violations}"
        )

    return {
        "rows": rows,
        "slice_summaries": slice_summaries,
        "summary": {
            "l1b_definition": L1B_DEFINITION_TAG,
            "n_swept_rows": len(rows),
            "n_slices": len(slice_summaries),
            "n_strict_boost_slices": sum(1 for s in slice_summaries if s["max_delta_b_vs_l1b"] > 0),
            "max_delta_b_by_policy": {
                plbl: max(
                    (int(s["max_delta_b_vs_l1b"]) for s in slice_summaries if s["policy_label"] == plbl),
                    default=0,
                )
                for plbl in [str(p["policy_label"]) for p in p_specs]
            },
            "monotonicity_violations": monotonicity_violations,
            "tightness_failures": tightness_failures,
            "lattice_order_violations": l0_l1b_bstar_violations,
            "history_unreachable_realizable_violations": history_unreachable_realizable_violations,
        },
    }


def _aggregate_matched_stratum_metric(
    strata: Mapping[tuple[int, float], Mapping[str, Sequence[Mapping[str, Any]]]],
    matched_keys: Sequence[tuple[int, float]],
    weights_s: np.ndarray,
    w_norm: np.ndarray,
    mkey: str,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    """Compute weighted stratified low/high means, difference, and 95% stratified bootstrap CI."""
    lo_means = np.asarray(
        [np.mean([float(x[mkey]) for x in strata[sk]["low"]]) for sk in matched_keys], dtype=np.float64
    )
    hi_means = np.asarray(
        [np.mean([float(x[mkey]) for x in strata[sk]["high"]]) for sk in matched_keys], dtype=np.float64
    )
    mu_lo = float(np.sum(w_norm * lo_means))
    mu_hi = float(np.sum(w_norm * hi_means))
    pairs = [
        (
            np.asarray([float(x[mkey]) for x in strata[sk]["low"]], dtype=np.float64),
            np.asarray([float(x[mkey]) for x in strata[sk]["high"]], dtype=np.float64),
        )
        for sk in matched_keys
    ]
    ci_lo, ci_hi = _stratified_matched_bootstrap_ci(pairs, weights_s, n_boot=n_boot, seed=seed)
    return {
        "low": round(mu_lo, 4),
        "high": round(mu_hi, 4),
        "diff": round(mu_hi - mu_lo, 4),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
    }


def _stratified_matched_bootstrap_ci(
    strata_list: Sequence[tuple[np.ndarray, np.ndarray]],
    weights: np.ndarray,
    *,
    n_boot: int = 10_000,
    seed: int = 20261218,
) -> tuple[float, float]:
    """Compute stratified paired bootstrap 95% CI resampling independently within each matched stratum."""
    if not strata_list:
        return 0.0, 0.0
    w_norm = weights / np.sum(weights)
    rng = np.random.default_rng(seed)
    chunk = 2500
    boots: list[np.ndarray] = []
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        acc = np.zeros(m, dtype=np.float64)
        for s_idx, (lo_arr, hi_arr) in enumerate(strata_list):
            w_s = float(w_norm[s_idx])
            n_lo = int(lo_arr.size)
            n_hi = int(hi_arr.size)
            idx_lo = rng.integers(0, n_lo, size=(m, n_lo)) if n_lo > 1 else np.zeros((m, 1), dtype=np.int64)
            idx_hi = rng.integers(0, n_hi, size=(m, n_hi)) if n_hi > 1 else np.zeros((m, 1), dtype=np.int64)
            acc += w_s * (np.mean(hi_arr[idx_hi], axis=1) - np.mean(lo_arr[idx_lo], axis=1))
        boots.append(acc)
        done += m
    all_b = np.concatenate(boots)
    lo_q, hi_q = np.percentile(all_b, [2.5, 97.5])
    return round(float(lo_q), 4), round(float(hi_q), 4)


def run_matched_empirical_competition_intervention(
    datasets: Sequence[Mapping[str, Any]],
    *,
    horizon: int = 32,
    max_batch_size: int = 8,
    n_boot: int = 10_000,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Run Part B matched-stratum empirical competition test on complete ``H=32`` trace pools.

    Each entry in ``datasets`` must contain ``dataset_label``, ``weight_view``, ``paths``, ``scores``,
    ``gids``, and ``lat_fn``.
    """
    h = _require_strict_int(horizon, "horizon", min_value=2)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    p_specs = build_p1_2_policy_specs()

    static_cache: dict[str, Any] = {}
    safe_l0_by_policy: dict[str, dict[int, int]] = {}
    for pdef in p_specs:
        plbl = str(pdef["policy_label"])
        d_cps_p: tuple[int, ...] = pdef["checkable_depths"]
        if pdef["kind"] == "lattice":
            pol: PolicySpec = pdef["spec"]
            cfg = DecisionConfig(tau=float(pdef["tau"]))
            s2_flag = bool(pol.het_tier1_agree)
            base_p = compute_protocol_safe_static_schedule(
                h, pol, cfg, checkable_depths=d_cps_p, max_batch_size=h,
                slot2_distinct_family=s2_flag,
            )
            static_cache[plbl] = base_p
            # Tighten off-grid intermediate depths against history-reachable L1b minimax over W1
            # so Level-0 depends strictly on depth k while guaranteeing zero overshoot at every k.
            l0_map: dict[int, int] = {}
            for kk in range(d_cps_p[0], h):
                b0_raw = min(b_cap, max(1, int(base_p["per_depth_safe_step"][kk]["unclipped_safe_step"])))
                if b0_raw > 1:
                    w1_probes = {float(m) / 10.0 for m in range(10 * kk + 1)}
                    # Include exact threshold-boundary shifts from earlier checkpoints c <= kk
                    for c_prev in pol.checkpoints:
                        if c_prev <= kk:
                            w_c = float(cfg.tau) * (float(c_prev) + 1.0 + float(pol.shrink_m))
                            w_shift = min(float(kk), max(0.0, w_c - 1e-4 + float(kk - c_prev)))
                            w1_probes.add(w_shift)
                    for w1_p in w1_probes:
                        r_p = compute_level1b_history_reachable_batch(
                            kk,
                            w1_p,
                            h,
                            pol,
                            cfg,
                            checkable_depths=d_cps_p,
                            max_batch_size=b_cap,
                            slot2_distinct_family=s2_flag,
                            exact_tie_aware=False,
                        )
                        if r_p.get("history_reachable", False):
                            b0_raw = min(b0_raw, int(r_p["b_safe"]))
                            if b0_raw <= 1:
                                break
                l0_map[kk] = b0_raw
            safe_l0_by_policy[plbl] = l0_map
        else:
            base_v = compute_votelock_protocol_safe_static_schedule(
                h, checkable_depths=d_cps_p, max_batch_size=b_cap, exact_tie_aware=True
            )
            static_cache[plbl] = base_v
            safe_l0_by_policy[plbl] = {kk: int(base_v["per_depth_step"][kk]) for kk in range(d_cps_p[0], h)}

    rows: list[dict[str, Any]] = []
    lattice_order_violations = 0
    history_unreachable_alive_violations = 0
    for ds in datasets:
        ds_lbl = str(ds["dataset_label"])
        w_view = str(ds["weight_view"])
        paths = [seq[:h] for seq in ds["paths"]]
        scores = [ws[:h] for ws in ds["scores"]]
        gids = [str(g) for g in ds["gids"]]
        lat_fn: Callable[[Mapping[str, Any]], float] = ds["lat_fn"]
        n_prob = len(paths)
        lat_mat = [[max(0.0, float(lat_fn(tr))) for tr in seq] for seq in paths]
        pre = precompute_full_depth_states(paths, scores, h, cluster_mode="v2_online", angle_mode="strict")
        st_maps = pre["states_by_prob"]

        for pdef in p_specs:
            plbl = str(pdef["policy_label"])
            kind = str(pdef["kind"])
            pol_s: PolicySpec | None = pdef["spec"]
            tau = float(pdef["tau"])
            cfg_s = DecisionConfig(tau=tau) if kind == "lattice" else None
            d_cps: tuple[int, ...] = pdef["checkable_depths"]
            base = static_cache[plbl]
            l1b_cache: dict[tuple[int, float], dict[str, Any]] = {}

            strata: dict[tuple[int, float], dict[str, list[dict[str, float]]]] = collections.defaultdict(
                lambda: {"low": [], "high": []}
            )
            for i in range(n_prob):
                if kind == "lattice":
                    assert pol_s is not None and cfg_s is not None
                    k_ser = int(
                        simulate_serial_certified_path(
                            paths[i], scores[i], pol_s, cfg_s, checkable_depths=d_cps,
                            cluster_mode="v2_online", angle_mode="strict",
                            trace_latency_fn=lat_fn, precomputed_states=st_maps[i],
                        )["k_used"]
                    )
                else:
                    k_ser = int(
                        simulate_votelock_path(
                            paths[i], scores[i], h, checkable_depths=d_cps, max_batch_size=b_cap,
                            cluster_mode="v2_online", exact_tie_aware=True,
                            trace_latency_fn=lat_fn, precomputed_states=st_maps[i], static_info=base,
                        )["serial"]["k_used"]
                    )
                if k_ser <= d_cps[0]:
                    continue

                k_start = d_cps[0]
                b_arr = {"l0": [0] * k_ser, "l1b": [0] * k_ser, "bstar": [0] * k_ser}
                rem_r = {"l0": [0] * (k_ser + 1), "l1b": [0] * (k_ser + 1), "bstar": [0] * (k_ser + 1)}
                rem_w = {"l0": [0.0] * (k_ser + 1), "l1b": [0.0] * (k_ser + 1), "bstar": [0.0] * (k_ser + 1)}

                for k in range(k_ser - 1, k_start - 1, -1):
                    st = st_maps[i][k]
                    w1_val = float(st.w1)
                    l1b_key = (k, round(w1_val, 10))
                    if kind == "lattice":
                        assert pol_s is not None and cfg_s is not None
                        b0 = int(safe_l0_by_policy[plbl][k])
                        if l1b_key not in l1b_cache:
                            l1b_cache[l1b_key] = compute_level1b_history_reachable_batch(
                                k,
                                w1_val,
                                h,
                                pol_s,
                                cfg_s,
                                checkable_depths=d_cps,
                                max_batch_size=b_cap,
                                slot2_distinct_family=bool(pol_s.het_tier1_agree),
                                exact_tie_aware=False,
                            )
                        l1b_res = l1b_cache[l1b_key]
                        if not bool(l1b_res.get("history_reachable", False)):
                            history_unreachable_alive_violations += 1
                            b1b = b0
                        else:
                            b1b = int(l1b_res["b_safe"])
                        b3 = int(
                            compute_max_safe_batch_from_state(
                                st, h, pol_s, cfg_s, checkable_depths=d_cps, max_batch_size=b_cap,
                                slot2_distinct_family=bool(pol_s.het_tier1_agree), include_witness=False,
                            )["b_star"]
                        )
                    else:
                        b0 = int(safe_l0_by_policy[plbl][k])
                        if l1b_key not in l1b_cache:
                            l1b_cache[l1b_key] = compute_votelock_history_reachable_l1b_batch(
                                k,
                                w1_val,
                                h,
                                checkable_depths=d_cps,
                                max_batch_size=b_cap,
                                mode="exact_tie_aware",
                            )
                        l1b_res = l1b_cache[l1b_key]
                        if not bool(l1b_res.get("history_reachable", False)):
                            history_unreachable_alive_violations += 1
                            b1b = b0
                        else:
                            b1b = int(l1b_res["b_safe"])
                        b3 = int(
                            compute_votelock_max_safe_batch(
                                st, h, checkable_depths=d_cps, max_batch_size=b_cap,
                                exact_tie_aware=True, include_witness=False,
                            )["b_star"]
                        )
                    if not (b0 <= b1b <= b3):
                        lattice_order_violations += 1
                    b_arr["l0"][k] = b0
                    b_arr["l1b"][k] = b1b
                    b_arr["bstar"][k] = b3
                    for nm, bv in (("l0", b0), ("l1b", b1b), ("bstar", b3)):
                        kn = min(k_ser, k + bv)
                        rem_r[nm][k] = 1 + rem_r[nm][kn]
                        rem_w[nm][k] = max(lat_mat[i][k:kn]) + rem_w[nm][kn]

                for k in d_cps:
                    if k >= k_ser:
                        break
                    st = st_maps[i][k]
                    if st.w1 <= 1e-12:
                        continue
                    ratio = float(st.w2) / float(st.w1)
                    grp = "low" if ratio < 0.35 else ("high" if ratio >= 0.50 else None)
                    if grp is None:
                        continue
                    strata[(int(k), round(float(st.w1), 1))][grp].append(
                        {
                            "prob_idx": float(i),
                            "gid": gids[i],  # type: ignore[dict-item]
                            "bstar": float(b_arr["bstar"][k]),
                            "b1b": float(b_arr["l1b"][k]),
                            "b0": float(b_arr["l0"][k]),
                            "db": float(b_arr["bstar"][k] - b_arr["l1b"][k]),
                            "rem_r_bstar": float(rem_r["bstar"][k]),
                            "rem_r_l1b": float(rem_r["l1b"][k]),
                            "rem_r_l0": float(rem_r["l0"][k]),
                            "rem_r_gap_l1b_bstar": float(rem_r["l1b"][k] - rem_r["bstar"][k]),
                            "rem_r_gap_l0_bstar": float(rem_r["l0"][k] - rem_r["bstar"][k]),
                            "rem_w_bstar": float(rem_w["bstar"][k]),
                            "rem_w_l1b": float(rem_w["l1b"][k]),
                            "rem_w_l0": float(rem_w["l0"][k]),
                            "rem_w_gap_l1b_bstar": float(rem_w["l1b"][k] - rem_w["bstar"][k]),
                            "rem_w_gap_l0_bstar": float(rem_w["l0"][k] - rem_w["bstar"][k]),
                        }
                    )

            matched_keys = sorted(sk for sk, v in strata.items() if v["low"] and v["high"])
            n_lo_tot = sum(len(strata[sk]["low"]) for sk in matched_keys)
            n_hi_tot = sum(len(strata[sk]["high"]) for sk in matched_keys)
            if not matched_keys:
                rows.append(
                    {
                        "dataset": ds_lbl,
                        "weight_view": w_view,
                        "policy_label": plbl,
                        "policy": str(pdef["policy"]),
                        "tau": tau,
                        "n_problems": n_prob,
                        "n_matched_strata": 0,
                        "n_low_prefixes": 0,
                        "n_high_prefixes": 0,
                    }
                )
                continue

            weights_s = np.asarray(
                [float(len(strata[sk]["low"]) + len(strata[sk]["high"])) for sk in matched_keys],
                dtype=np.float64,
            )
            w_norm = weights_s / np.sum(weights_s)

            m_bstar = _aggregate_matched_stratum_metric(
                strata, matched_keys, weights_s, w_norm, "bstar", n_boot=n_boot, seed=seed + 1
            )
            m_db = _aggregate_matched_stratum_metric(
                strata, matched_keys, weights_s, w_norm, "db", n_boot=n_boot, seed=seed + 2
            )
            m_rr_b = _aggregate_matched_stratum_metric(
                strata, matched_keys, weights_s, w_norm, "rem_r_bstar", n_boot=n_boot, seed=seed + 3
            )
            m_rr_1b = _aggregate_matched_stratum_metric(
                strata, matched_keys, weights_s, w_norm, "rem_r_l1b", n_boot=n_boot, seed=seed + 4
            )
            m_rr_0 = _aggregate_matched_stratum_metric(
                strata, matched_keys, weights_s, w_norm, "rem_r_l0", n_boot=n_boot, seed=seed + 5
            )
            m_rr_g1b = _aggregate_matched_stratum_metric(
                strata, matched_keys, weights_s, w_norm, "rem_r_gap_l1b_bstar", n_boot=n_boot, seed=seed + 6
            )
            m_rr_g0 = _aggregate_matched_stratum_metric(
                strata, matched_keys, weights_s, w_norm, "rem_r_gap_l0_bstar", n_boot=n_boot, seed=seed + 7
            )
            m_rw_b = _aggregate_matched_stratum_metric(
                strata, matched_keys, weights_s, w_norm, "rem_w_bstar", n_boot=n_boot, seed=seed + 8
            )
            m_rw_1b = _aggregate_matched_stratum_metric(
                strata, matched_keys, weights_s, w_norm, "rem_w_l1b", n_boot=n_boot, seed=seed + 9
            )
            m_rw_0 = _aggregate_matched_stratum_metric(
                strata, matched_keys, weights_s, w_norm, "rem_w_l0", n_boot=n_boot, seed=seed + 10
            )
            m_rw_g1b = _aggregate_matched_stratum_metric(
                strata, matched_keys, weights_s, w_norm, "rem_w_gap_l1b_bstar", n_boot=n_boot, seed=seed + 11
            )

            rows.append(
                {
                    "dataset": ds_lbl,
                    "weight_view": w_view,
                    "policy_label": plbl,
                    "policy": str(pdef["policy"]),
                    "tau": tau,
                    "n_problems": n_prob,
                    "n_matched_strata": len(matched_keys),
                    "n_low_prefixes": n_lo_tot,
                    "n_high_prefixes": n_hi_tot,
                    "low_mean_bstar": m_bstar["low"],
                    "high_mean_bstar": m_bstar["high"],
                    "delta_bstar_hi_minus_lo": m_bstar["diff"],
                    "ci95_delta_bstar_lo": m_bstar["ci_lo"],
                    "ci95_delta_bstar_hi": m_bstar["ci_hi"],
                    "low_mean_db_vs_l1b": m_db["low"],
                    "high_mean_db_vs_l1b": m_db["high"],
                    "delta_db_hi_minus_lo": m_db["diff"],
                    "ci95_delta_db_lo": m_db["ci_lo"],
                    "ci95_delta_db_hi": m_db["ci_hi"],
                    "low_rem_rounds_bstar": m_rr_b["low"],
                    "high_rem_rounds_bstar": m_rr_b["high"],
                    "delta_rem_rounds_bstar_hi_minus_lo": m_rr_b["diff"],
                    "ci95_rem_rounds_bstar_lo": m_rr_b["ci_lo"],
                    "ci95_rem_rounds_bstar_hi": m_rr_b["ci_hi"],
                    "low_rem_rounds_l1b": m_rr_1b["low"],
                    "high_rem_rounds_l1b": m_rr_1b["high"],
                    "low_rem_rounds_l0": m_rr_0["low"],
                    "high_rem_rounds_l0": m_rr_0["high"],
                    "low_rem_rounds_gap_l1b_bstar": m_rr_g1b["low"],
                    "high_rem_rounds_gap_l1b_bstar": m_rr_g1b["high"],
                    "delta_rem_rounds_gap_l1b_bstar_hi_minus_lo": m_rr_g1b["diff"],
                    "ci95_gap_l1b_bstar_lo": m_rr_g1b["ci_lo"],
                    "ci95_gap_l1b_bstar_hi": m_rr_g1b["ci_hi"],
                    "low_rem_rounds_gap_l0_bstar": m_rr_g0["low"],
                    "high_rem_rounds_gap_l0_bstar": m_rr_g0["high"],
                    "low_rem_wait_bstar_s": round(m_rw_b["low"], 2),
                    "high_rem_wait_bstar_s": round(m_rw_b["high"], 2),
                    "delta_rem_wait_bstar_hi_minus_lo_s": round(m_rw_b["diff"], 2),
                    "ci95_rem_wait_bstar_lo_s": round(m_rw_b["ci_lo"], 2),
                    "ci95_rem_wait_bstar_hi_s": round(m_rw_b["ci_hi"], 2),
                    "low_rem_wait_l1b_s": round(m_rw_1b["low"], 2),
                    "high_rem_wait_l1b_s": round(m_rw_1b["high"], 2),
                    "low_rem_wait_l0_s": round(m_rw_0["low"], 2),
                    "high_rem_wait_l0_s": round(m_rw_0["high"], 2),
                    "low_rem_wait_gap_l1b_bstar_s": round(m_rw_g1b["low"], 2),
                    "high_rem_wait_gap_l1b_bstar_s": round(m_rw_g1b["high"], 2),
                    "delta_rem_wait_gap_l1b_bstar_hi_minus_lo_s": round(m_rw_g1b["diff"], 2),
                    "ci95_wait_gap_l1b_bstar_lo_s": round(m_rw_g1b["ci_lo"], 2),
                    "ci95_wait_gap_l1b_bstar_hi_s": round(m_rw_g1b["ci_hi"], 2),
                }
            )

    if history_unreachable_alive_violations != 0 or lattice_order_violations != 0:
        raise AssertionError(
            f"P1-2 Part B invariant breach: unreach_alive={history_unreachable_alive_violations}, "
            f"order={lattice_order_violations}"
        )

    return {
        "rows": rows,
        "summary": {
            "l1b_definition": L1B_DEFINITION_TAG,
            "n_rows": len(rows),
            "positive_delta_bstar_rows": sum(1 for r in rows if (r.get("delta_bstar_hi_minus_lo") or 0.0) > 0.0),
            "positive_l1b_gap_rows": sum(
                1 for r in rows if (r.get("delta_rem_rounds_gap_l1b_bstar_hi_minus_lo") or 0.0) > 0.0
            ),
            "lattice_order_violations": lattice_order_violations,
            "history_unreachable_alive_violations": history_unreachable_alive_violations,
        },
    }


# ---------------------------------------------------------------------------
# P1-3: Fixed Global Concurrency Latency vs Throughput Tradeoff
# ---------------------------------------------------------------------------


def _grade_path_submission(
    seq: Sequence[Mapping[str, Any]],
    k_used: int,
    accepted: bool,
    canon: str | None,
    *,
    ref: str | None,
    cluster_mode: str,
    angle_mode: str = "strict",
) -> bool:
    """Grade certified decision against reference answer or per-trace ``correct`` flags."""
    if not accepted or canon is None:
        return False
    san = sanitize_prefix_traces(seq, k_used)
    canons = _prefix_canons(san, cluster_mode=cluster_mode, angle_mode=angle_mode)
    if ref is not None and str(ref).strip():
        w_ext = next((t.get("extracted_answer") for t, c in zip(san, canons, strict=True) if c == canon), canon)
        return bool(compare_math_answers(w_ext, ref, angle_mode=angle_mode) is True)
    matching = [bool(t.get("correct", False)) for t, c in zip(seq[:k_used], canons, strict=True) if c == canon]
    return bool(matching) and all(matching)


def extract_scheduler_campaign_records(
    *,
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores: Sequence[Sequence[float]],
    refs: Sequence[str | None] | None,
    policy: PolicySpec,
    tau: float,
    max_batch_size: int,
    lat_fn: Callable[[Mapping[str, Any]], float],
    tok_fn: Callable[[Mapping[str, Any]], float],
    usd_fn: Callable[[Mapping[str, Any]], float],
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
) -> dict[str, Any]:
    """Build exact per-problem execution traces for all 5 schedulers on identical underlying trace streams."""
    h = int(policy.horizon)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = tuple(range(2, h + 1))
    cfg = DecisionConfig(tau=float(tau))
    s2_het = bool(policy.het_tier1_agree)

    pre = precompute_full_depth_states(
        [s[:h] for s in paths], [w[:h] for w in scores], h, cluster_mode=cluster_mode, angle_mode=angle_mode
    )
    st_maps = pre["states_by_prob"]
    base = compute_protocol_safe_static_schedule(
        h, policy, cfg, checkable_depths=d_cps, max_batch_size=h, slot2_distinct_family=s2_het
    )

    def _b_serial(_k: int, _st: PrefixState | None) -> int:
        return 1

    def _b_l0(k: int, _st: PrefixState | None) -> int:
        return min(b_cap, max(1, int(base["per_depth_safe_step"][k]["unclipped_safe_step"])))

    def _b_bstar(_k: int, st: PrefixState | None) -> int:
        return int(
            compute_max_safe_batch_from_state(
                st, h, policy, cfg, checkable_depths=d_cps, max_batch_size=b_cap,
                slot2_distinct_family=s2_het, include_witness=False,
            )["b_star"]
        )

    def _b_full_es(k: int, _st: PrefixState | None) -> int:
        return min(b_cap, h - k)

    sched_defs: tuple[tuple[str, Callable[[int, PrefixState | None], int], bool], ...] = (
        ("serial_b1", _b_serial, False),
        ("l0_static_b8", _b_l0, False),
        ("bstar_b8", _b_bstar, False),
        ("full_batch_es_b8", _b_full_es, True),
    )

    records_by_sched: dict[str, list[dict[str, Any]]] = {nm: [] for nm, _, _ in sched_defs}
    records_by_sched["full_anchor_b8"] = []
    safe_overshoot_violations = 0
    serial_decision_mismatches = 0

    for i in range(len(paths)):
        seq = paths[i][:h]
        ws = scores[i][:h]
        ser = simulate_serial_certified_path(
            seq, ws, policy, cfg, checkable_depths=d_cps, cluster_mode=cluster_mode,
            angle_mode=angle_mode, trace_latency_fn=lat_fn, precomputed_states=st_maps[i],
        )
        k_ser = int(ser["k_used"])
        ser_acc = bool(ser["accepted"])
        ref_i = refs[i] if refs is not None else None
        is_ok = _grade_path_submission(
            seq, k_ser, ser_acc, ser["canonical_answer"], ref=ref_i, cluster_mode=cluster_mode, angle_mode=angle_mode
        )
        ser_tok = sum(max(0.0, float(tok_fn(seq[j]))) for j in range(k_ser))

        for nm, bfn, allow_ov in sched_defs:
            res = _execute_scheduler_path(
                seq, ws, policy, cfg, d_cps=d_cps, max_batch_size=b_cap, batch_fn=bfn,
                exact_tie_aware=False, cluster_mode=cluster_mode, angle_mode=angle_mode,
                trace_cost_fn=None, trace_latency_fn=lat_fn, precomputed_states=st_maps[i],
                allow_overshoot=allow_ov, serial_k=k_ser,
            )
            if not allow_ov and int(res["extra_calls"]) != 0:
                safe_overshoot_violations += 1
            if bool(res["accepted"]) != ser_acc or res["canonical_answer"] != ser["canonical_answer"]:
                serial_decision_mismatches += 1
            bs = [int(x) for x in res["batch_sizes"]]
            rounds_lat: list[list[float]] = []
            pos = 0
            for b in bs:
                rounds_lat.append([max(0.001, float(lat_fn(seq[pos + s]))) for s in range(b)])
                pos += b
            disp_tok = sum(max(0.0, float(tok_fn(seq[j]))) for j in range(pos))
            disp_usd = sum(max(0.0, float(usd_fn(seq[j]))) for j in range(pos))
            records_by_sched[nm].append(
                {
                    "accepted": ser_acc,
                    "correct": bool(is_ok),
                    "rounds_lat": rounds_lat,
                    "n_rounds": len(bs),
                    "calls": pos,
                    "k_serial": k_ser,
                    "extra_calls": int(res["extra_calls"]),
                    "tokens": float(disp_tok),
                    "serial_tokens": float(ser_tok),
                    "usd": float(disp_usd),
                }
            )

        # Full-H Anchor (dispatches all H slots in waves of B)
        bs_anc = [b_cap] * (h // b_cap) + ([h % b_cap] if h % b_cap else [])
        rounds_anc: list[list[float]] = []
        pos = 0
        for b in bs_anc:
            rounds_anc.append([max(0.001, float(lat_fn(seq[pos + s]))) for s in range(b)])
            pos += b
        records_by_sched["full_anchor_b8"].append(
            {
                "accepted": ser_acc,
                "correct": bool(is_ok),
                "rounds_lat": rounds_anc,
                "n_rounds": len(bs_anc),
                "calls": h,
                "k_serial": k_ser,
                "extra_calls": h - k_ser,
                "tokens": float(sum(max(0.0, float(tok_fn(seq[j]))) for j in range(h))),
                "serial_tokens": float(ser_tok),
                "usd": float(sum(max(0.0, float(usd_fn(seq[j]))) for j in range(h))),
            }
        )

    if safe_overshoot_violations != 0 or serial_decision_mismatches != 0:
        raise AssertionError(
            f"Safe scheduler invariant violated: overshoot={safe_overshoot_violations}, "
            f"mismatch={serial_decision_mismatches}"
        )
    return {
        "records_by_sched": records_by_sched,
        "safe_overshoot_violations": safe_overshoot_violations,
        "serial_decision_mismatches": serial_decision_mismatches,
    }


def simulate_fixed_concurrency_campaign(
    prob_records: Sequence[Mapping[str, Any]],
    perm_idx: Sequence[int] | np.ndarray,
    c_max: int,
) -> tuple[np.ndarray, float]:
    """Simulate a finite-queue campaign under global concurrency ``c_max`` and per-problem round barriers.

    Returns ``(sojourn_wall_times, total_campaign_wall_s)`` where each problem's sojourn time is
    measured from its first slot dispatch until all slots of its final round complete.
    """
    n = len(prob_records)
    if n == 0:
        return np.zeros(0, dtype=np.float64), 0.0
    cap = _require_strict_int(c_max, "c_max", min_value=1)
    avail = cap
    now = 0.0
    next_q = 0
    open_probs: dict[int, dict[str, Any]] = {}
    in_flight: list[tuple[float, int, int]] = []
    sojourns = np.zeros(n, dtype=np.float64)
    slot_seq = 0

    def _dispatch_ready() -> None:
        nonlocal avail, next_q, slot_seq
        while avail > 0:
            # Prefer higher-progress already-open problems, breaking ties by queue arrival order.
            best_cand: tuple[int, int, int, dict[str, Any]] | None = None
            for pid_pos, st in open_probs.items():
                r_lats = st["rounds"][st["round_idx"]]
                if st["slot_cursor"] < len(r_lats):
                    key = (-int(st["round_idx"]), int(st["order_pos"]), pid_pos, st)
                    if best_cand is None or key[:3] < best_cand[:3]:
                        best_cand = key
            if best_cand is not None:
                _, _, pid_pos, st = best_cand
                r_lats = st["rounds"][st["round_idx"]]
                while st["slot_cursor"] < len(r_lats) and avail > 0:
                    dur = max(0.001, float(r_lats[st["slot_cursor"]]))
                    if st["first_dispatch_t"] is None:
                        st["first_dispatch_t"] = now
                    st["slot_cursor"] += 1
                    avail -= 1
                    slot_seq += 1
                    heapq.heappush(in_flight, (now + dur, slot_seq, pid_pos))
            elif next_q < n:
                p_idx = int(perm_idx[next_q])
                rounds = prob_records[p_idx]["rounds_lat"]
                open_probs[p_idx] = {
                    "order_pos": next_q,
                    "first_dispatch_t": None,
                    "round_idx": 0,
                    "slot_cursor": 0,
                    "pending_in_round": len(rounds[0]),
                    "rounds": rounds,
                }
                next_q += 1
            else:
                break

    _dispatch_ready()
    while in_flight:
        now = float(in_flight[0][0])
        while in_flight and float(in_flight[0][0]) <= now + 1e-12:
            _, _, pid_pos = heapq.heappop(in_flight)
            avail += 1
            st = open_probs[pid_pos]
            st["pending_in_round"] -= 1
            if st["pending_in_round"] == 0:
                st["round_idx"] += 1
                if st["round_idx"] >= len(st["rounds"]):
                    sojourns[pid_pos] = now - float(st["first_dispatch_t"])
                    del open_probs[pid_pos]
                else:
                    st["slot_cursor"] = 0
                    st["pending_in_round"] = len(st["rounds"][st["round_idx"]])
        _dispatch_ready()

    return sojourns, float(now)


def _find_throughput_crossover(
    c_grid: Sequence[int],
    cph_bstar: Sequence[float],
    cph_full: Sequence[float],
) -> dict[str, Any]:
    """Identify discrete & interpolated crossover ``C_max*`` where ``Full-Batch`` overtakes ``b*``."""
    last_bstar_dom: int | None = None
    first_full_dom: int | None = None
    interp_c: float | None = None
    for idx, c_val in enumerate(c_grid):
        diff = float(cph_bstar[idx]) - float(cph_full[idx])
        if diff > 0.0:
            last_bstar_dom = int(c_val)
        elif first_full_dom is None:
            first_full_dom = int(c_val)
            if idx > 0:
                c0, c1 = float(c_grid[idx - 1]), float(c_val)
                d0 = float(cph_bstar[idx - 1]) - float(cph_full[idx - 1])
                d1 = diff
                if d0 > 0.0 and (d0 - d1) > 1e-12:
                    interp_c = round(c0 + (c1 - c0) * (d0 / (d0 - d1)), 2)
            break
    return {
        "max_c_bstar_strictly_dominates": last_bstar_dom,
        "first_c_full_batch_meets_or_exceeds": first_full_dom,
        "interpolated_crossover_c_star": interp_c,
    }


def run_fixed_concurrency_tradeoff_suite(
    scenarios: Sequence[Mapping[str, Any]],
    *,
    concurrency_levels: Sequence[int] = CONCURRENCY_LEVELS,
    extended_probe_levels: Sequence[int] = (72, 80, 96, 128),
    n_perms: int = 20,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Run P1-3 fixed-concurrency latency vs throughput simulations across scenarios and ``C_max``."""
    rng = np.random.default_rng(seed)
    c_grid = [int(c) for c in concurrency_levels]
    ext_grid = sorted({*c_grid, *(int(c) for c in extended_probe_levels)})

    tsv_rows: list[dict[str, Any]] = []
    scenario_summaries: list[dict[str, Any]] = []

    sched_order: tuple[tuple[str, str], ...] = (
        ("serial_b1", "Serial (B=1)"),
        ("l0_static_b8", "Protocol-Safe Static (L0, B=8)"),
        ("bstar_b8", "Maximal Safe Parallel (b*, B=8)"),
        ("full_batch_es_b8", "Full-Batch Early-Stop (B=8)"),
        ("full_anchor_b8", "Full-H Anchor (B=8, all H)"),
    )

    for sc in scenarios:
        sc_lbl = str(sc["scenario_label"])
        pol: PolicySpec = sc["policy"]
        tau = float(sc["tau"])
        b_cap = int(sc["max_batch_size"])
        paths = sc["paths"]
        n_prob = len(paths)
        perms = [rng.permutation(n_prob) for _ in range(n_perms)]

        ext = extract_scheduler_campaign_records(
            paths=paths,
            scores=sc["scores"],
            refs=sc.get("refs"),
            policy=pol,
            tau=tau,
            max_batch_size=b_cap,
            lat_fn=sc["lat_fn"],
            tok_fn=sc["tok_fn"],
            usd_fn=sc["usd_fn"],
        )
        recs_map = ext["records_by_sched"]

        # Precompute scheduler-invariant cost/accuracy metrics
        inv_stats: dict[str, dict[str, Any]] = {}
        for s_key, s_disp in sched_order:
            recs = recs_map[s_key]
            n_acc = sum(1 for r in recs if bool(r["accepted"]))
            n_cor = sum(1 for r in recs if bool(r["correct"]))
            risk_pct = _rf(100.0 * (n_acc - n_cor) / n_acc, 3) if n_acc > 0 else None
            tot_tok = sum(float(r["tokens"]) for r in recs)
            ser_tok = sum(float(r["serial_tokens"]) for r in recs)
            tot_usd = sum(float(r["usd"]) for r in recs)
            tot_calls = sum(int(r["calls"]) for r in recs)
            tot_extra = sum(int(r["extra_calls"]) for r in recs)
            waste_pct = 100.0 * max(0.0, tot_tok - ser_tok) / max(1e-9, tot_tok)
            over_ser_pct = 100.0 * max(0.0, tot_tok - ser_tok) / max(1e-9, ser_tok)
            inv_stats[s_key] = {
                "display_name": "Full-32 Anchor (B=8, all 32)" if (s_key == "full_anchor_b8" and pol.horizon == 32) else (
                    f"Full-{pol.horizon} Anchor (B=8, all {pol.horizon})" if s_key == "full_anchor_b8" else s_disp
                ),
                "n_accepted": n_acc,
                "n_correct": n_cor,
                "cov_pct": round(100.0 * n_acc / n_prob, 3),
                "c100_pct": round(100.0 * n_cor / n_prob, 3),
                "selective_risk_pct": risk_pct,
                "mean_rounds": round(float(np.mean([r["n_rounds"] for r in recs])), 4),
                "mean_calls": round(float(tot_calls) / n_prob, 4),
                "mean_extra_calls": round(float(tot_extra) / n_prob, 4),
                "total_tokens": round(tot_tok, 1),
                "total_usd": round(tot_usd, 4),
                "correct_per_1m_tokens": round(float(n_cor) / max(1e-9, tot_tok / 1_000_000.0), 3),
                "correct_per_10usd": round(float(n_cor) / max(1e-9, tot_usd / 10.0), 3),
                "overshoot_token_waste_pct": round(waste_pct, 3),
                "extra_tokens_over_serial_pct": round(over_ser_pct, 3),
            }

        cph_series: dict[str, list[float]] = {s_key: [] for s_key, _ in sched_order}
        wall_series: dict[str, list[float]] = {s_key: [] for s_key, _ in sched_order}

        for c_max in c_grid:
            per_sched_cph_vec: dict[str, np.ndarray] = {}
            per_sched_wall_vec: dict[str, np.ndarray] = {}
            for s_key, _ in sched_order:
                recs = recs_map[s_key]
                n_cor = int(inv_stats[s_key]["n_correct"])
                p_means = np.zeros(n_perms, dtype=np.float64)
                p_p50s = np.zeros(n_perms, dtype=np.float64)
                p_p90s = np.zeros(n_perms, dtype=np.float64)
                p_p95s = np.zeros(n_perms, dtype=np.float64)
                camps = np.zeros(n_perms, dtype=np.float64)
                cphs = np.zeros(n_perms, dtype=np.float64)

                for p_i, pm in enumerate(perms):
                    soj, camp_s = simulate_fixed_concurrency_campaign(recs, pm, c_max)
                    p_means[p_i] = float(np.mean(soj))
                    p_p50s[p_i] = float(np.percentile(soj, 50))
                    p_p90s[p_i] = float(np.percentile(soj, 90))
                    p_p95s[p_i] = float(np.percentile(soj, 95))
                    camps[p_i] = float(camp_s)
                    cphs[p_i] = 3600.0 * float(n_cor) / max(1e-9, float(camp_s))

                per_sched_cph_vec[s_key] = cphs
                per_sched_wall_vec[s_key] = p_means
                w_mu, w_lo, w_hi = _t_ci95(p_means, ndigits=2)
                c_mu, c_lo, c_hi = _t_ci95(camps, ndigits=2)
                r_mu, r_lo, r_hi = _t_ci95(cphs, ndigits=3)
                cph_series[s_key].append(float(r_mu or 0.0))
                wall_series[s_key].append(float(w_mu or 0.0))

                ist = inv_stats[s_key]
                tsv_rows.append(
                    {
                        "scenario": sc_lbl,
                        "horizon": int(pol.horizon),
                        "n_problems": n_prob,
                        "policy": str(pol.name),
                        "tau": tau,
                        "B": b_cap,
                        "C_max": c_max,
                        "n_perms": n_perms,
                        "scheduler_key": s_key,
                        "scheduler": ist["display_name"],
                        "cov_pct": ist["cov_pct"],
                        "c100_pct": ist["c100_pct"],
                        "selective_risk_pct": ist["selective_risk_pct"],
                        "mean_rounds": ist["mean_rounds"],
                        "mean_calls": ist["mean_calls"],
                        "mean_extra_calls": ist["mean_extra_calls"],
                        "problem_wall_mean_s": w_mu,
                        "ci95_problem_wall_mean_lo_s": w_lo,
                        "ci95_problem_wall_mean_hi_s": w_hi,
                        "problem_wall_p50_s": round(float(np.mean(p_p50s)), 2),
                        "problem_wall_p90_s": round(float(np.mean(p_p90s)), 2),
                        "problem_wall_p95_s": round(float(np.mean(p_p95s)), 2),
                        "total_campaign_wall_s": c_mu,
                        "ci95_campaign_wall_lo_s": c_lo,
                        "ci95_campaign_wall_hi_s": c_hi,
                        "correct_per_hour": r_mu,
                        "ci95_correct_per_hour_lo": r_lo,
                        "ci95_correct_per_hour_hi": r_hi,
                        "correct_per_1m_tokens": ist["correct_per_1m_tokens"],
                        "correct_per_10usd": ist["correct_per_10usd"],
                        "overshoot_token_waste_pct": ist["overshoot_token_waste_pct"],
                        "extra_tokens_over_serial_pct": ist["extra_tokens_over_serial_pct"],
                    }
                )

            # Attach paired delta (bstar - full_batch_es) for summary inspection
            _ = per_sched_cph_vec["bstar_b8"] - per_sched_cph_vec["full_batch_es_b8"]

        xo_cph = _find_throughput_crossover(c_grid, cph_series["bstar_b8"], cph_series["full_batch_es_b8"])
        # Extended probe if not crossed by max(c_grid)
        ext_xo: dict[str, Any] = dict(xo_cph)
        if xo_cph["first_c_full_batch_meets_or_exceeds"] is None:
            ext_b: list[float] = []
            ext_f: list[float] = []
            n_cb = int(inv_stats["bstar_b8"]["n_correct"])
            n_cf = int(inv_stats["full_batch_es_b8"]["n_correct"])
            for c_val in ext_grid:
                cb_arr = [3600.0 * n_cb / simulate_fixed_concurrency_campaign(recs_map["bstar_b8"], pm, c_val)[1] for pm in perms]
                cf_arr = [3600.0 * n_cf / simulate_fixed_concurrency_campaign(recs_map["full_batch_es_b8"], pm, c_val)[1] for pm in perms]
                ext_b.append(float(np.mean(cb_arr)))
                ext_f.append(float(np.mean(cf_arr)))
            ext_xo = _find_throughput_crossover(ext_grid, ext_b, ext_f)

        # Single-problem sojourn latency crossover (first C_max where Full-Batch beats b* on problem_wall_mean_s)
        sojourn_xo = next(
            (c_grid[i] for i in range(len(c_grid)) if wall_series["full_batch_es_b8"][i] < wall_series["bstar_b8"][i]),
            None,
        )

        # Fleet regime strictly dominated count
        fleet_cs = [
            c_grid[i]
            for i in range(len(c_grid))
            if (
                cph_series["bstar_b8"][i] > cph_series["full_batch_es_b8"][i]
                and inv_stats["bstar_b8"]["correct_per_1m_tokens"] > inv_stats["full_batch_es_b8"]["correct_per_1m_tokens"]
                and inv_stats["bstar_b8"]["correct_per_10usd"] > inv_stats["full_batch_es_b8"]["correct_per_10usd"]
            )
        ]

        scenario_summaries.append(
            {
                "scenario": sc_lbl,
                "n_problems": n_prob,
                "horizon": int(pol.horizon),
                "policy": str(pol.name),
                "tau": tau,
                "B": b_cap,
                "throughput_crossover_grid": xo_cph,
                "throughput_crossover_extended": ext_xo,
                "first_c_full_batch_faster_sojourn": sojourn_xo,
                "c_max_strict_bstar_dominance_throughput_and_cost": fleet_cs,
                "bstar_vs_l0_c64_speedup_pct": round(
                    100.0 * (cph_series["bstar_b8"][-1] - cph_series["l0_static_b8"][-1]) / max(1e-9, cph_series["l0_static_b8"][-1]),
                    2,
                ),
                "bstar_overshoot_token_waste_pct": inv_stats["bstar_b8"]["overshoot_token_waste_pct"],
                "full_batch_overshoot_token_waste_pct": inv_stats["full_batch_es_b8"]["overshoot_token_waste_pct"],
                "full_anchor_overshoot_token_waste_pct": inv_stats["full_anchor_b8"]["overshoot_token_waste_pct"],
            }
        )

    return {
        "rows": tsv_rows,
        "scenario_summaries": scenario_summaries,
    }
