"""WP19 P0: Fair Same-B Pareto DP & Protocol-Safe Static Audit Across All Real-Latency Queues.

Strictly offline (0 API / 0 GPU) and strictly read-only on:
  - ``results/track2-frozen200/``
  - ``results/pact_wp18/pilot300/`` (never touches ``pilot300_reserve_1996.jsonl``)
  - ``results/pact_wp17/``
  - ``docs/WP19_FOLLOW_UP.md``

Covers all three parts:
  1. Pilot-300 (2,400 traces with real ``latency_s`` + real USD lower/mid):
     - All 4 main policies (``P``, ``S``, ``K2_then_Exact8``, ``K6``) at ``B=2`` and ``B=4``.
     - Strictly Dev-Frozen schedules selected on ``DevMath-711 (p_adapt)`` via exact Pareto DP
       across ``eps in [0.0, 0.01, 0.02, 0.05, 0.10, 0.25, inf]`` + protocol-safe static ``pi^{stat,safe}_B``.
     - Eval Oracle exact Pareto frontiers ``(extra_calls, wait_mean_s)`` (with ``wait_p95_s``),
       ``(extra_usd_lower, wait_mean_s)``, ``(extra_usd_mid, wait_mean_s)``, ``(extra_calls, mean_rounds)``,
       cross-checked ``< 1e-12`` against ``enumerate_compositions_capped(H, B)``, plus ``eps_match``.
     - Regime B (20x 50/50 GID-disjoint, 2,000-rep GID bootstrap 95% CIs) for both ``B=2`` and ``B=4``.
  2. Stage-2 Real-Latency Multi-Domain Pools (``H in {6, 8}``, ``B in {2, 4}``):
     - ``Math_Omni_Disjoint-500`` (``QwenPRM``, ``AltLlamaPRM``), ``CrossModel_GLM53_MiniMaxM31-200``
       (``PRM``, ``PRMfree``), ``Homogeneous_Qwen36_35B-200`` (``PRM``, ``PRMfree``),
       ``Science_MCQ_MMLU_Pro-200`` (``Verif``, ``PRMfree``), ``Open_MultiHop_QA_Hotpot-200``
       (``Verif``, ``PRMfree``).
  3. High-Budget Real Queue ``K32_Extension-60`` (1,920 real ``latency_s`` & ``total_tokens``):
     - ``H in (8, 16, 32)``, ``B in (2, 4, 8)``, policies ``P``, ``S``, ``K2_then_Exact``,
       ``Exact_Stop_k6tau``, ``Exact_Stop_k8tau``, ``FullH``, across ``Combined_60``, ``Hard_30``, ``Easy_30``.

Outputs under ``results/pact_wp19/p0_fair_pareto/`` (compact structured JSON & TSV only):
  - ``p0_fair_pareto.json``
  - ``p0_pilot300_frontier.tsv``
  - ``p0_k32_frontier.tsv``
  - ``p0_summary.json``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import datetime as dt
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    LTT_DELTA,
    DecisionConfig,
    PolicySpec,
    PrefixState,
    assemble_trace_paths,
    build_fixed40_grid,
    build_fixed_schedule_edge_matrices,
    build_provenance_manifest,
    calibrate_ltt_arm_p0,
    compute_max_safe_batch_from_state,
    compute_overshoot_price_to_match,
    compute_protocol_safe_static_schedule,
    enumerate_compositions_capped,
    evaluate_certified_depth_decision,
    evaluate_policy_grid_p0,
    evaluate_safe_parallel_grid,
    load_raw_score_rows,
    precompute_full_depth_states,
    select_best_fixed_under_cap,
    simulate_fixed_batch_schedule_path,
    solve_exact_fixed_schedule_pareto_dp,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp17_stage2_eval import STAGE2_DATA_DIR, STAGE2_TRACES_DIR
from scripts.run_wp18_18_1_mainline_offline import _make_group_split_positions
from scripts.run_wp18_issue85_p1_dev import load_devmath711_strict
from scripts.run_wp18_pilot300_eval import LOCK_PATH as PILOT_LOCK_PATH
from scripts.run_wp18_pilot300_eval import PRM_DIR as PILOT_PRM_DIR
from scripts.run_wp18_pilot300_eval import TRACES_PATH as PILOT_TRACES_PATH
from scripts.run_wp19_e8_historical_check import _load_stage2_queue_strict
from scripts.run_wp19_p4_generalization import (
    _assert_zero_mm,
    _build_canonical_nonmath_pool,
    _build_prm_free_pool,
    _count_grid_mismatches,
    _load_stage2_with_official_splits,
    _normalize_hotpot_qa,
    _normalize_mcq_letter,
)
from scripts.run_wp19_p5_cost_latency import (
    ALPHA,
    BUDGET_FRAC,
    MAIN_POLICIES,
    N_BOOT,
    N_HYP,
    SEED,
    _attach_prm_wait_to_adaptive_grid,
    _audit_pilot300_2400_traces,
    _extract_split_vecs,
    _paired_gid_bootstrap_ci_from_splits,
    _summarize_slice_metrics,
    _vectorized_fixed_schedule_tensors,
)
from scripts.wp17_common import load_all_diagnostic_cohorts, load_jsonl

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "p0_fair_pareto"
P4_JSON_PATH = REPO_ROOT / "results" / "pact_wp19" / "p4_generalization" / "p4_generalization.json"

EPS_CAPS: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05, 0.10, 0.25, math.inf)
REGIME_B_EPS_CAPS: tuple[float, ...] = (0.0, 0.02, 0.05, math.inf)
STAGE2_EPS_CAPS: tuple[float, ...] = (0.0, 0.02, 0.05, math.inf)
ENUM_TOL = 1e-12


def _eps_label(eps: float) -> str:
    if math.isinf(eps):
        return "inf"
    return f"{eps:g}"


def _sched_str(sched: Sequence[int]) -> str:
    return "+".join(str(int(b)) for b in sched)


def _r(val: float | None, ndigits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite value encountered: {val!r}")
    return round(f, ndigits)


def _write_json_strict(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _assert_all_latencies_non_null(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    *,
    label: str,
    horizon: int | None = None,
) -> dict[str, int]:
    """Assert 100% finite non-negative ``latency_s`` and ``total_tokens`` across traces."""
    n_traces = 0
    for seq in paths:
        sub = seq if horizon is None else seq[:horizon]
        for tr in sub:
            n_traces += 1
            lat = tr.get("latency_s")
            if lat is None or not math.isfinite(float(lat)) or float(lat) < 0.0:
                raise AssertionError(f"{label}: invalid latency_s={lat!r} on {tr.get('trace_key')}")
            tok = tr.get("total_tokens")
            if tok is None or not math.isfinite(float(tok)) or float(tok) < 0.0:
                raise AssertionError(f"{label}: invalid total_tokens={tok!r} on {tr.get('trace_key')}")
    return {"n_problems": len(paths), "n_traces": n_traces}


def _build_cum_matrices(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    horizon: int,
    *,
    lower_map: Mapping[str, float] | None = None,
    mid_map: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Build ``(N, H)`` latency matrix and ``(N, H+1)`` cumulative token/USD matrices."""
    n_prob = len(paths)
    lat_mat = np.zeros((n_prob, horizon), dtype=np.float64)
    cum_tok = np.zeros((n_prob, horizon + 1), dtype=np.float64)
    cum_lo = np.zeros((n_prob, horizon + 1), dtype=np.float64) if lower_map is not None else None
    cum_md = np.zeros((n_prob, horizon + 1), dtype=np.float64) if mid_map is not None else None

    for p_i, seq in enumerate(paths):
        t_sum = lo_sum = md_sum = 0.0
        for idx, tr in enumerate(seq[:horizon], start=1):
            lat_mat[p_i, idx - 1] = float(tr["latency_s"])
            t_sum += float(tr["total_tokens"])
            cum_tok[p_i, idx] = t_sum
            if cum_lo is not None and lower_map is not None:
                lo_sum += float(lower_map[str(tr["trace_key"])])
                cum_lo[p_i, idx] = lo_sum
            if cum_md is not None and mid_map is not None:
                md_sum += float(mid_map[str(tr["trace_key"])])
                cum_md[p_i, idx] = md_sum

    out: dict[str, np.ndarray] = {"lat_mat": lat_mat, "cum_tok": cum_tok}
    if cum_lo is not None:
        out["cum_usd_lower"] = cum_lo
    if cum_md is not None:
        out["cum_usd_mid"] = cum_md
    return out


def _slice_mats(mats: Mapping[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[mask] for k, v in mats.items()}


def _eval_fixed_schedule_metrics(
    exit_k_1d: np.ndarray,
    mats: Mapping[str, np.ndarray],
    horizon: int,
    schedule: Sequence[int],
) -> dict[str, Any]:
    """Compute exact per-problem tensors and summary metrics for a fixed schedule."""
    ek = np.asarray(exit_k_1d, dtype=np.int32)
    n_prob = ek.size
    lat_mat = mats["lat_mat"]
    cum_tok = mats["cum_tok"]

    cum_ends: list[int] = []
    acc_end = 0
    for b in schedule:
        acc_end += int(b)
        cum_ends.append(acc_end)
    if acc_end != horizon:
        raise ValueError(f"Schedule {schedule} sums to {acc_end} != horizon={horizon}")

    k_end_sk = np.zeros(horizon + 1, dtype=np.int32)
    rnd_sk = np.zeros(horizon + 1, dtype=np.int32)
    for sk in range(1, horizon + 1):
        for r_idx, ce in enumerate(cum_ends, start=1):
            if sk <= ce:
                k_end_sk[sk] = ce
                rnd_sk[sk] = r_idx
                break

    w_cum = np.zeros((n_prob, len(schedule) + 1), dtype=np.float64)
    k_s = 0
    for r_idx, b in enumerate(schedule, start=1):
        k_e = k_s + int(b)
        w_cum[:, r_idx] = w_cum[:, r_idx - 1] + np.max(lat_mat[:, k_s:k_e], axis=1)
        k_s = k_e

    p_idx = np.arange(n_prob, dtype=np.int64)
    calls = k_end_sk[ek]
    extra_calls = calls - ek
    rounds = rnd_sk[ek]
    wait_s = w_cum[p_idx, rounds]
    tok = cum_tok[p_idx, calls]
    ser_tok = cum_tok[p_idx, ek]
    extra_tok = tok - ser_tok

    ser_k_mean = float(np.mean(ek))
    ser_tok_mean = float(np.mean(ser_tok))
    ex_calls_mean = float(np.mean(extra_calls))
    ex_tok_mean = float(np.mean(extra_tok))

    summary: dict[str, Any] = {
        "schedule": [int(b) for b in schedule],
        "schedule_str": _sched_str(schedule),
        "n_steps_full": len(schedule),
        "mean_k_used": round(ser_k_mean, 4),
        "calls_dispatched": round(float(np.mean(calls)), 4),
        "extra_calls": round(ex_calls_mean, 6),
        "extra_calls_exact": ex_calls_mean,
        "total_extra_calls": int(np.sum(extra_calls)),
        "extra_calls_pct_serial": round(100.0 * ex_calls_mean / max(1e-12, ser_k_mean), 4),
        "mean_rounds": round(float(np.mean(rounds)), 4),
        "mean_rounds_exact": float(np.mean(rounds)),
        "wait_mean_s": round(float(np.mean(wait_s)), 4),
        "wait_mean_s_exact": float(np.mean(wait_s)),
        "wait_p95_s": round(float(np.percentile(wait_s, 95)), 4),
        "mean_tok": round(float(np.mean(tok)), 1),
        "serial_mean_tok": round(ser_tok_mean, 1),
        "extra_tok": round(ex_tok_mean, 1),
        "extra_tok_exact": ex_tok_mean,
        "extra_tok_pct": round(100.0 * ex_tok_mean / max(1e-12, ser_tok_mean), 4),
    }
    if "cum_usd_lower" in mats and "cum_usd_mid" in mats:
        usd_lo = mats["cum_usd_lower"][p_idx, calls]
        ser_lo = mats["cum_usd_lower"][p_idx, ek]
        ex_lo = usd_lo - ser_lo
        usd_md = mats["cum_usd_mid"][p_idx, calls]
        ser_md = mats["cum_usd_mid"][p_idx, ek]
        ex_md = usd_md - ser_md
        ser_lo_mean = float(np.mean(ser_lo))
        ser_md_mean = float(np.mean(ser_md))
        ex_lo_mean = float(np.mean(ex_lo))
        ex_md_mean = float(np.mean(ex_md))
        summary.update({
            "usd_lower": round(float(np.mean(usd_lo)), 6),
            "serial_usd_lower": round(ser_lo_mean, 6),
            "extra_usd_lower": round(ex_lo_mean, 6),
            "extra_usd_lower_exact": ex_lo_mean,
            "extra_usd_lower_pct_serial": round(100.0 * ex_lo_mean / max(1e-12, ser_lo_mean), 4),
            "usd_mid": round(float(np.mean(usd_md)), 6),
            "serial_usd_mid": round(ser_md_mean, 6),
            "extra_usd_mid": round(ex_md_mean, 6),
            "extra_usd_mid_exact": ex_md_mean,
            "extra_usd_mid_pct_serial": round(100.0 * ex_md_mean / max(1e-12, ser_md_mean), 4),
        })
    return summary


def _spot_verify_schedule_against_sim(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores: Sequence[Sequence[float]],
    pol: PolicySpec,
    cfg: DecisionConfig,
    d_cps: Sequence[int],
    schedule: Sequence[int],
    exit_k_1d: np.ndarray,
    mats: Mapping[str, np.ndarray],
    *,
    cluster_mode: str = "v2_online",
    precomputed: Mapping[str, Any] | None = None,
    trace_cost_fn: Any = None,
) -> None:
    """Spot-check vectorized fixed-schedule values on problem 0 against causal simulator."""
    res_sim = simulate_fixed_batch_schedule_path(
        paths[0][: pol.horizon],
        scores[0][: pol.horizon],
        pol,
        cfg,
        batch_schedule=schedule,
        checkable_depths=d_cps,
        cluster_mode=cluster_mode,
        angle_mode="strict",
        trace_cost_fn=trace_cost_fn,
        precomputed_states=precomputed["states_by_prob"][0] if precomputed else None,
    )
    ek0 = int(exit_k_1d[0])
    if ek0 != int(res_sim["serial_k_used"]):
        raise AssertionError(f"Serial exit_k mismatch on prob 0: {ek0} vs {res_sim['serial_k_used']}")

    cum_end = 0
    rnd0 = 0
    end0 = 0
    wait0 = 0.0
    lat_mat = mats["lat_mat"]
    for r_idx, b in enumerate(schedule, start=1):
        prev = cum_end
        cum_end += int(b)
        wait0 += float(np.max(lat_mat[0, prev:cum_end]))
        if ek0 <= cum_end:
            rnd0 = r_idx
            end0 = cum_end
            break
    if (
        end0 != int(res_sim["calls_dispatched"])
        or rnd0 != int(res_sim["n_rounds"])
        or abs(wait0 - float(res_sim["batch_wait_s"])) > 1e-11
        or abs(float(mats["cum_tok"][0, end0]) - float(res_sim["cum_tokens"])) > 1e-9
    ):
        raise AssertionError(f"Fixed schedule spot check mismatch on {pol.name} sched={schedule}: {res_sim}")


def _bruteforce_pareto_from_eval(
    exit_k_1d: np.ndarray,
    mats: Mapping[str, np.ndarray],
    horizon: int,
    max_batch_size: int,
    *,
    cost_metric_key: str,
    obj_metric_key: str,
    min_first_batch: int = 1,
    tol: float = ENUM_TOL,
) -> list[tuple[float, float, tuple[int, ...]]]:
    """Compute exact ground-truth Pareto frontier by enumerating all capped compositions."""
    comps = enumerate_compositions_capped(horizon, max_batch_size, min_first_batch=min_first_batch)
    raw: list[tuple[float, float, tuple[int, ...]]] = []
    for sched in comps:
        m = _eval_fixed_schedule_metrics(exit_k_1d, mats, horizon, sched)
        raw.append((float(m[cost_metric_key]), float(m[obj_metric_key]), sched))

    ordered = sorted(
        raw,
        key=lambda x: (
            round(x[0] / max(tol, 1e-15)),
            x[0],
            x[1],
            len(x[2]),
            tuple(-b for b in x[2]),
        ),
    )
    pruned: list[tuple[float, float, tuple[int, ...]]] = []
    best_obj = float("inf")
    for c_val, o_val, sched in ordered:
        if o_val < best_obj - tol:
            if pruned and abs(c_val - pruned[-1][0]) <= tol:
                pruned[-1] = (c_val, o_val, sched)
            else:
                pruned.append((c_val, o_val, sched))
            best_obj = o_val
    return pruned


def _solve_and_summarize_frontier(
    exit_k_1d: np.ndarray,
    mats: Mapping[str, np.ndarray],
    horizon: int,
    max_batch_size: int,
    *,
    edges: Mapping[str, np.ndarray],
    cost_edge_key: str,
    obj_edge_key: str,
    cost_metric_key: str,
    obj_metric_key: str,
    p2_target_obj: float,
    serial_denom_for_pct: float,
    eps_caps: Sequence[float] = (0.0, 0.02, 0.05),
    do_enum_check: bool = False,
    tol: float = ENUM_TOL,
) -> dict[str, Any]:
    """Run exact DP Pareto solver, optional enum check, cap picks, and ``eps_match``."""
    raw_frontier = solve_exact_fixed_schedule_pareto_dp(
        horizon,
        max_batch_size,
        cost_edge=edges[cost_edge_key],
        obj_edge=edges[obj_edge_key],
        min_first_batch=1,
        tol=tol,
    )
    for j in range(len(raw_frontier) - 1):
        if raw_frontier[j]["extra_cost"] >= raw_frontier[j + 1]["extra_cost"] - tol:
            raise AssertionError("Non-increasing extra_cost on Pareto frontier")
        if raw_frontier[j]["obj"] <= raw_frontier[j + 1]["obj"] + tol:
            raise AssertionError("Non-decreasing obj on Pareto frontier")

    enum_max_err: float | None = None
    if do_enum_check:
        bf = _bruteforce_pareto_from_eval(
            exit_k_1d,
            mats,
            horizon,
            max_batch_size,
            cost_metric_key=cost_metric_key,
            obj_metric_key=obj_metric_key,
            min_first_batch=1,
            tol=tol,
        )
        if len(raw_frontier) != len(bf):
            raise AssertionError(
                f"DP vs Enum frontier length mismatch (H={horizon}, B={max_batch_size}, "
                f"{cost_edge_key}->{obj_edge_key}): dp={len(raw_frontier)} vs enum={len(bf)}"
            )
        max_err = 0.0
        for p_dp, (c_bf, o_bf, _) in zip(raw_frontier, bf, strict=True):
            max_err = max(max_err, abs(float(p_dp["extra_cost"]) - c_bf), abs(float(p_dp["obj"]) - o_bf))
        if max_err >= tol:
            raise AssertionError(
                f"DP vs Enum discrepancy {max_err} >= {tol} (H={horizon}, B={max_batch_size})"
            )
        enum_max_err = max_err

    enriched: list[dict[str, Any]] = []
    by_sched: dict[tuple[int, ...], dict[str, Any]] = {}
    tensor_tol = max(1e-11, tol)
    for pt_idx, pt in enumerate(raw_frontier):
        sched_t = tuple(int(b) for b in pt["schedule"])
        m = _eval_fixed_schedule_metrics(exit_k_1d, mats, horizon, sched_t)
        if abs(float(m[cost_metric_key]) - float(pt["extra_cost"])) > tensor_tol:
            raise AssertionError(f"Edge cost mismatch vs tensor for {sched_t}")
        if abs(float(m[obj_metric_key]) - float(pt["obj"])) > tensor_tol:
            raise AssertionError(f"Edge obj mismatch vs tensor for {sched_t}")
        row = {
            "point_idx": pt_idx,
            "extra_cost_exact": float(pt["extra_cost"]),
            "obj_exact": float(pt["obj"]),
            **m,
        }
        enriched.append(row)
        by_sched[sched_t] = row

    picks: dict[str, Any] = {}
    for cap in eps_caps:
        sel = select_best_fixed_under_cap(raw_frontier, max_extra_cost=cap, tol=tol)
        picks[f"eps_{_eps_label(cap)}"] = by_sched[tuple(int(b) for b in sel["schedule"])]
    picks["unconstrained"] = enriched[-1]

    pm = compute_overshoot_price_to_match(raw_frontier, target_obj=float(p2_target_obj), tol=tol)
    matched_row = by_sched[tuple(int(b) for b in pm["schedule"])]
    eps_match_val = float(pm["eps_match"]) if pm["matchable"] else None
    overshoot_price: dict[str, Any] = {
        "matchable": bool(pm["matchable"]),
        "target_obj": _r(float(p2_target_obj), 6),
        "eps_match": _r(eps_match_val, 6),
        "eps_match_pct_of_serial": (
            round(100.0 * eps_match_val / max(1e-12, serial_denom_for_pct), 4)
            if eps_match_val is not None
            else None
        ),
        "matched_obj": _r(float(pm["matched_obj"]), 6),
        "gap_below_best_zero_extra": _r(float(raw_frontier[0]["obj"]) - float(p2_target_obj), 6),
        "best_fixed_gap_above_target": (
            _r(float(pm["best_fixed_gap_above_target"]), 6) if not pm["matchable"] else 0.0
        ),
        "matched_schedule": list(pm["schedule"]),
        "matched_schedule_str": _sched_str(pm["schedule"]),
        "matched_metrics": matched_row,
    }
    return {
        "n_frontier_points": len(enriched),
        "dp_vs_enum_max_err": enum_max_err,
        "best_zero_extra": picks["eps_0"] if "eps_0" in picks else enriched[0],
        "picks": picks,
        "overshoot_price_to_match": overshoot_price,
        "frontier": enriched,
    }


_OBS_PREFIX_CACHE: dict[tuple[Any, ...], dict[int, list[PrefixState]]] = {}
_PSAFE_STAT_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def _build_banded_nonhalted_state(
    u: int,
    w1_target: float,
    w2_target: float,
    horizon: int,
    pol: PolicySpec,
    cfg: DecisionConfig,
    d_cps: tuple[int, ...],
    *,
    force_distinct_slot2: bool,
) -> PrefixState | None:
    """Build length-``u`` synthetic non-halted ``PrefixState`` keeping ``w1`` inside survival band."""
    if u == 0 or w1_target < -1e-12 or w2_target < -1e-12 or w2_target > w1_target + 1e-12:
        return None
    n1 = 0 if w1_target <= 1e-12 else math.ceil(w1_target - 1e-12)
    n2 = 0 if w2_target <= 1e-12 else math.ceil(w2_target - 1e-12)
    if n1 + n2 > u:
        return None

    tau = float(cfg.tau)
    m = float(pol.shrink_m)
    het = bool(pol.het_tier1_agree)
    d_set = set(d_cps)

    def _parts(tot: float, cnt: int) -> list[float]:
        if cnt <= 0:
            return []
        if tot >= float(cnt) - 1e-12:
            return [1.0] * cnt
        first = max(0.0, min(1.0, tot - float(cnt - 1)))
        return [first] + [1.0] * (cnt - 1)

    a_parts = _parts(w1_target, n1)
    b_parts = _parts(w2_target, n2)
    a_idx = b_idx = 0
    n_free = u - n1 - n2
    w1_cur = w2_cur = 0.0
    valid_list: list[bool] = []
    side_list: list[str] = []
    cands: list[str | None] = []

    for t in range(1, u + 1):
        rem_slots = u - t
        rem_a = n1 - a_idx
        rem_b = n2 - b_idx
        need_surv = max(0.0, tau * (float(horizon) + m) - float(horizon - t) + 1e-4) if t in d_set else 0.0
        can_skip_a = (a_idx < n1) and (rem_slots >= rem_a + rem_b) and (w1_cur + 1e-9 >= need_surv)
        if not can_skip_a and a_idx < n1:
            ans, wt = "__A__", a_parts[a_idx]
            a_idx += 1
            w1_cur += wt
        elif b_idx < n2 and (n_free == 0 or (t == 2 and het and force_distinct_slot2)):
            ans, wt = "__B__", b_parts[b_idx]
            b_idx += 1
            w2_cur += wt
        elif n_free > 0:
            ans, wt = None, 0.0
            n_free -= 1
        elif b_idx < n2:
            ans, wt = "__B__", b_parts[b_idx]
            b_idx += 1
            w2_cur += wt
        else:
            ans, wt = "__A__", a_parts[a_idx]
            a_idx += 1
            w1_cur += wt

        sd = "B" if (t == 2 and het and force_distinct_slot2) else "A"
        cands.append(ans)
        valid_list.append(ans is not None)
        side_list.append(sd)

        if t in d_set or t == u:
            if w1_cur >= w2_cur:
                lead, w1v, ru, w2v, ru_early = "__A__", w1_cur, ("__B__" if w2_cur > 0 else None), w2_cur, False
            else:
                lead, w1v, ru, w2v, ru_early = "__B__", w2_cur, ("__A__" if w1_cur > 0 else None), w1_cur, True
            masses_l: list[tuple[str, float]] = []
            if w1_cur > 0:
                masses_l.append(("__A__", w1_cur))
            if w2_cur > 0:
                masses_l.append(("__B__", w2_cur))
            if not masses_l:
                lead, w1v, ru, w2v, ru_early = None, 0.0, None, 0.0, False
            k2_bv = bool(t >= 2 and valid_list[0] and valid_list[1])
            k2_sa = bool(k2_bv and cands[0] == cands[1])
            k2_df = bool(t >= 2 and side_list[0] != "" and side_list[1] != "" and side_list[0] != side_list[1])
            st_t = PrefixState(
                k=t,
                horizon=horizon,
                remaining=horizon - t,
                masses=tuple(masses_l),
                leader=lead,
                w1=float(w1v),
                runner_up=ru,
                w2=float(w2v),
                runner_up_earlier=ru_early,
                valid_mask=tuple(valid_list),
                family_tags=tuple(side_list),
                k2_both_valid=k2_bv,
                k2_same_answer=k2_sa,
                k2_distinct_families=k2_df,
                k2_het_agree=bool(k2_sa and k2_df),
                cum_tokens=0.0,
                cum_usd=None,
            )
            if t in d_set:
                dec = evaluate_certified_depth_decision(
                    st_t, pol, cfg, checkable_depths=d_cps, exact_tie_aware=False
                )
                if dec["action"] != "continue":
                    return None
            if t == u:
                return st_t
    return None


def _get_protocol_observed_prefixes(
    horizon: int,
    pol: PolicySpec,
    cfg: DecisionConfig,
    d_cps: tuple[int, ...],
    k_min_wc: int,
) -> dict[int, list[PrefixState]]:
    """Construct purely data-independent synthetic non-halted prefixes for ``u >= k_min_wc``."""
    cache_key = (
        horizon,
        pol.name,
        pol.checkpoints,
        bool(pol.het_tier1_agree),
        float(pol.shrink_m),
        float(cfg.tau),
        d_cps,
        k_min_wc,
    )
    if cache_key in _OBS_PREFIX_CACHE:
        return _OBS_PREFIX_CACHE[cache_key]

    tau = float(cfg.tau)
    m = float(pol.shrink_m)
    het = bool(pol.het_tier1_agree)
    out: dict[int, list[PrefixState]] = {}

    for u in range(max(1, k_min_wc), horizon):
        rej_lb = max(
            0.0,
            max((tau * (float(horizon) + m) - float(horizon - d) for d in d_cps if d <= u), default=0.0) + 1e-4,
        )
        w1_cands = {0.0, float(u), round(min(float(u), rej_lb), 8)}
        if 0.5 * float(horizon) - 1e-4 <= float(u):
            w1_cands.add(round(max(0.0, 0.5 * float(horizon) - 1e-4), 8))
        c_next = min((c for c in pol.checkpoints if c > u), default=horizon)
        c_prev = max((c for c in pol.checkpoints if c <= u), default=0)
        for denom in (float(c_next) + m, float(c_next) + 1.0 + m, float(horizon) + m):
            v = tau * denom - 1.0 + 1e-4
            if 0.0 <= v <= float(u):
                w1_cands.add(round(v, 8))
        if c_prev > 0:
            for denom in (float(c_prev) + m, float(c_prev) + 1.0 + m):
                v = tau * denom - 1e-4
                if 0.0 <= v <= float(u):
                    w1_cands.add(round(v, 8))
        v_rj = tau * (float(horizon) + m) - float(horizon - (u + 1)) - 1e-4
        if 0.0 <= v_rj <= float(u):
            w1_cands.add(round(v_rj, 8))

        sts: list[PrefixState] = []
        seen: set[tuple[Any, ...]] = set()
        for w1 in sorted(w1_cands):
            rem_cap = float(u) - float(math.ceil(w1 - 1e-12) if w1 > 1e-12 else 0)
            w2_opts = {0.0}
            if rem_cap > 0.0:
                mw2 = min(w1, rem_cap)
                w2_opts.add(round(mw2, 8))
                if w1 > 1.0 and mw2 >= 1e-4:
                    w2_opts.add(round(min(mw2, max(0.0, w1 - 1.0 + 1e-4)), 8))
            for w2 in sorted(w2_opts):
                for fh in ((True, False) if (het and u >= 2) else (False,)):
                    st = _build_banded_nonhalted_state(
                        u, w1, w2, horizon, pol, cfg, d_cps, force_distinct_slot2=fh
                    )
                    if st is not None:
                        sig = (round(st.w1, 7), round(st.w2, 7), st.k2_het_agree)
                        if sig not in seen:
                            seen.add(sig)
                            sts.append(st)
        if sts:
            out[u] = sts

    _OBS_PREFIX_CACHE[cache_key] = out
    return out


def _compute_protocol_safe_static_cached(
    horizon: int,
    pol: PolicySpec,
    cfg: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
) -> dict[str, Any]:
    """Cached purely data-independent wrapper around ``compute_protocol_safe_static_schedule``."""
    d_cps = tuple(int(d) for d in checkable_depths)
    s_key = (
        horizon,
        pol.name,
        pol.checkpoints,
        bool(pol.het_tier1_agree),
        float(pol.shrink_m),
        float(cfg.tau),
        d_cps,
        int(max_batch_size),
    )
    if s_key in _PSAFE_STAT_CACHE:
        return _PSAFE_STAT_CACHE[s_key]

    info0 = compute_max_safe_batch_from_state(
        None,
        horizon,
        pol,
        cfg,
        checkable_depths=d_cps,
        max_batch_size=max_batch_size,
        slot2_distinct_family=pol.het_tier1_agree,
        include_witness=False,
    )
    obs = _get_protocol_observed_prefixes(horizon, pol, cfg, d_cps, int(info0["t_min"]))
    res = compute_protocol_safe_static_schedule(
        horizon,
        pol,
        cfg,
        checkable_depths=d_cps,
        max_batch_size=max_batch_size,
        slot2_distinct_family=pol.het_tier1_agree,
        observed_nonhalted_prefixes=obs,
    )
    _PSAFE_STAT_CACHE[s_key] = res
    return res


def _evaluate_protocol_safe_static_at_tau(
    *,
    horizon: int,
    pol: PolicySpec,
    cfg: DecisionConfig,
    d_cps: Sequence[int],
    max_batch_size: int,
    exit_k_1d: np.ndarray,
    mats: Mapping[str, np.ndarray],
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores: Sequence[Sequence[float]],
    cluster_mode: str = "v2_online",
    precomputed: Mapping[str, Any] | None = None,
    trace_cost_fn: Any = None,
    label: str = "",
) -> dict[str, Any]:
    """Build ``pi^{stat,safe}_B(tau)``, evaluate on all problems, and assert 0 extra calls."""
    stat = _compute_protocol_safe_static_cached(
        horizon,
        pol,
        cfg,
        checkable_depths=d_cps,
        max_batch_size=max_batch_size,
    )
    sched = tuple(int(b) for b in stat["schedule"])
    metrics = _eval_fixed_schedule_metrics(exit_k_1d, mats, horizon, sched)
    if int(metrics["total_extra_calls"]) != 0:
        raise AssertionError(
            f"Protocol-safe static overshot on {label} B={max_batch_size} tau={cfg.tau}: "
            f"sched={sched}, extra={metrics['total_extra_calls']}"
        )
    _spot_verify_schedule_against_sim(
        paths,
        scores,
        pol,
        cfg,
        d_cps,
        sched,
        exit_k_1d,
        mats,
        cluster_mode=cluster_mode,
        precomputed=precomputed,
        trace_cost_fn=trace_cost_fn,
    )
    return {
        **metrics,
        "k_min_wc": int(stat["k_min_wc"]),
        "b_stat_safe_k0": int(stat["per_depth_safe_step"][0]["b_stat_safe"]),
        "k0_binding_reason": str(stat["per_depth_safe_step"][0]["binding_reason"]),
    }


def _summarize_adaptive_at_tau(
    grid: Mapping[str, Any],
    tau_idx: int,
    mats: Mapping[str, np.ndarray],
    prob_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize adaptive ``P2 Safe B`` or ``serial`` metrics on a single ``tau_idx`` slice."""
    pm = slice(None) if prob_mask is None else prob_mask
    acc = np.asarray(grid["acc"][tau_idx, pm], dtype=bool)
    corr = np.asarray(grid["corr"][tau_idx, pm], dtype=bool)
    ek = np.asarray(grid["exit_k"][tau_idx, pm], dtype=np.int32)
    cd = np.asarray(grid["calls_dispatched"][tau_idx, pm], dtype=np.int32)
    ex = np.asarray(grid["extra_calls"][tau_idx, pm], dtype=np.int32)
    rnd = np.asarray(grid["n_rounds"][tau_idx, pm], dtype=np.int32)
    tok = np.asarray(grid["tok"][tau_idx, pm], dtype=np.float64)
    p_idx = np.arange(len(mats["lat_mat"]), dtype=np.int64)
    if prob_mask is not None:
        p_idx = p_idx[prob_mask]
    wait = np.asarray(grid["wait_s"][tau_idx, pm], dtype=np.float64)

    n = max(1, int(acc.size))
    na = int(np.sum(acc))
    y = int(np.sum(acc & corr))
    out: dict[str, Any] = {
        "n_problems": int(acc.size),
        "c100": round(100.0 * y / n, 3),
        "risk_pct": round(100.0 * (na - y) / na, 3) if na > 0 else None,
        "coverage_pct": round(100.0 * na / n, 3),
        "mean_k_used": round(float(np.mean(ek)), 4),
        "mean_k_used_exact": float(np.mean(ek)),
        "calls_dispatched": round(float(np.mean(cd)), 4),
        "extra_calls": round(float(np.mean(ex)), 6),
        "total_extra_calls": int(np.sum(ex)),
        "mean_rounds": round(float(np.mean(rnd)), 4),
        "mean_rounds_exact": float(np.mean(rnd)),
        "wait_mean_s": round(float(np.mean(wait)), 4),
        "wait_mean_s_exact": float(np.mean(wait)),
        "wait_p95_s": round(float(np.percentile(wait, 95)), 4),
        "mean_tok": round(float(np.mean(tok)), 1),
        "mean_tok_exact": float(np.mean(tok)),
    }
    if "cum_usd_lower" in mats and "cum_usd_mid" in mats:
        usd_lo = mats["cum_usd_lower"][p_idx, cd]
        usd_md = mats["cum_usd_mid"][p_idx, cd]
        out["usd_lower"] = round(float(np.mean(usd_lo)), 6)
        out["usd_lower_exact"] = float(np.mean(usd_lo))
        out["usd_mid"] = round(float(np.mean(usd_md)), 6)
        out["usd_mid_exact"] = float(np.mean(usd_md))
    return out


def _compact_frontier_json(f_res: Mapping[str, Any]) -> dict[str, Any]:
    """Strip ``*_exact`` duplicate float keys for cleaner JSON serialization."""
    def _clean_row(r: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in r.items() if not k.endswith("_exact")}

    out = {
        "n_frontier_points": f_res["n_frontier_points"],
        "dp_vs_enum_max_err": f_res["dp_vs_enum_max_err"],
        "best_zero_extra": _clean_row(f_res["best_zero_extra"]),
        "picks": {k: _clean_row(v) for k, v in f_res["picks"].items()},
        "overshoot_price_to_match": {
            **{k: v for k, v in f_res["overshoot_price_to_match"].items() if k != "matched_metrics"},
            "matched_metrics": _clean_row(f_res["overshoot_price_to_match"]["matched_metrics"]),
        },
        "frontier": [_clean_row(pt) for pt in f_res["frontier"]],
    }
    return out


def _load_and_verify_dev_frozen() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load locked DevMath-711 operating points from P4 and select Dev-Frozen fixed schedules via DP."""
    if not P4_JSON_PATH.is_file():
        raise FileNotFoundError(f"Missing P4 JSON: {P4_JSON_PATH}")
    p4_payload = json.loads(P4_JSON_PATH.read_text(encoding="utf-8"))
    fpols = p4_payload["frozen_devmath711_thresholds"]["policies"]

    cohorts = load_all_diagnostic_cohorts()
    pool711 = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    paths, scores, pids, refs = pool711["paths"], pool711["scores"], pool711["pids"], pool711["refs"]
    if len(paths) != 711:
        raise AssertionError(f"Expected 711 DevMath problems, got {len(paths)}")

    n_lat_traces = sum(1 for seq in paths for tr in seq if tr.get("latency_s") is not None)
    n_tot_traces = sum(len(seq) for seq in paths)
    lat_prob_mask = np.asarray([all(tr.get("latency_s") is not None for tr in seq) for seq in paths], dtype=bool)
    n_lat_probs = int(np.sum(lat_prob_mask))

    pre8 = precompute_full_depth_states(paths, scores, 8, cluster_mode="v2_online", angle_mode="strict")
    pre6 = precompute_full_depth_states(
        [s[:6] for s in paths], [w[:6] for w in scores], 6, cluster_mode="v2_online", angle_mode="strict"
    )
    taus8 = build_fixed40_grid(8, 1.0)
    taus6 = build_fixed40_grid(6, 1.0)
    k8_tok = np.asarray([sum(float(t.get("total_tokens", 0)) for t in seq[:8]) for seq in paths], dtype=np.float64)
    budget_cap = BUDGET_FRAC * float(np.mean(k8_tok))
    common = {
        "cluster_mode": "v2_online",
        "angle_mode": "strict",
        "pids": pids,
        "refs": refs,
        "needs_audit_policy": "keep_orig",
    }

    # Verify Full8 serial_td threshold (used for FullH in Part 3)
    ser_full8 = evaluate_safe_parallel_grid(
        paths,
        scores,
        taus8,
        parent_policy_name="Full",
        horizon=8,
        parent_checkpoints=(8,),
        checkable_depths=(2, 3, 4, 5, 6, 7, 8),
        max_batch_size=None,
        precomputed=pre8,
        verify_against_serial=False,
        **common,
    )
    cal_full8 = calibrate_ltt_arm_p0(
        ser_full8["acc"],
        ser_full8["corr"],
        ser_full8["tok"],
        ser_full8["acc"],
        ser_full8["corr"],
        ser_full8["tok"],
        (ALPHA,),
        n_hypotheses=N_HYP,
        delta=LTT_DELTA,
        budget_cap=budget_cap,
        free_uncertified=True,
    )[ALPHA]
    if not cal_full8["certified"] or int(cal_full8["chosen_idx"]) != int(fpols["K8"]["serial_td_tau_idx"]):
        raise AssertionError(f"Full8 serial_td calibration diverged: {cal_full8}")
    full8_serial_idx = int(cal_full8["chosen_idx"])
    full8_serial_tau = float(taus8[full8_serial_idx])

    by_arm: dict[str, Any] = {}
    protocol_safe_checks: list[dict[str, Any]] = []
    for arm_lbl, pname, h, p_cps, d_cps in MAIN_POLICIES:
        taus = taus8 if h == 8 else taus6
        pre = pre8 if h == 8 else pre6
        sub_p = [s[:h] for s in paths]
        sub_s = [w[:h] for w in scores]

        ser = evaluate_safe_parallel_grid(
            sub_p,
            sub_s,
            taus,
            parent_policy_name=pname,
            horizon=h,
            parent_checkpoints=p_cps,
            checkable_depths=d_cps,
            max_batch_size=None,
            precomputed=pre,
            verify_against_serial=False,
            **common,
        )
        cal = calibrate_ltt_arm_p0(
            ser["acc"],
            ser["corr"],
            ser["tok"],
            ser["acc"],
            ser["corr"],
            ser["tok"],
            (ALPHA,),
            n_hypotheses=N_HYP,
            delta=LTT_DELTA,
            budget_cap=budget_cap,
            free_uncertified=True,
        )[ALPHA]
        wp19_idx = int(cal["chosen_idx"])
        if wp19_idx != int(fpols[arm_lbl]["parent_tau_idx"]):
            raise AssertionError(
                f"DevMath-711 frozen idx mismatch on {arm_lbl}: {wp19_idx} vs {fpols[arm_lbl]['parent_tau_idx']}"
            )
        wp19_tau = float(taus[wp19_idx])
        if abs(wp19_tau - float(fpols[arm_lbl]["parent_tau_val"])) > 1e-12:
            raise AssertionError(f"DevMath-711 tau val mismatch on {arm_lbl}")

        wp18_idx = 18 if h == 8 else 16
        wp18_tau = float(taus[wp18_idx])

        # Build cumulative latency & edge matrices for 711 (rounds) and 510 latency subset (wait_s + rounds)
        lat_sub = np.asarray(
            [[float(tr["latency_s"]) for tr in seq[:h]] for seq, ok in zip(sub_p, lat_prob_mask, strict=True) if ok],
            dtype=np.float64,
        )

        regime_sel: dict[str, Any] = {}
        for reg_name, t_idx, t_val in (
            ("wp19_dev_frozen", wp19_idx, wp19_tau),
            ("wp18_pilot_lock", wp18_idx, wp18_tau),
        ):
            ek_full = np.asarray(ser["exit_k"][t_idx], dtype=np.int32)
            ek_sub = ek_full[lat_prob_mask]
            edges_711 = build_fixed_schedule_edge_matrices(ek_full, h)
            edges_510 = build_fixed_schedule_edge_matrices(ek_sub, h, lat_matrix=lat_sub)
            pol = PolicySpec(pname, p_cps, h, het_tier1_agree=True, shrink_m=1.0)
            cfg = DecisionConfig(tau=t_val)

            by_b: dict[str, Any] = {}
            for b_cap in (2, 4):
                # Primary Dev-Frozen selection: optimize mean_rounds across all 711 DevMath problems
                front_711_r = solve_exact_fixed_schedule_pareto_dp(
                    h, b_cap, cost_edge=edges_711["extra_calls"], obj_edge=edges_711["rounds"]
                )
                front_510_r = solve_exact_fixed_schedule_pareto_dp(
                    h, b_cap, cost_edge=edges_510["extra_calls"], obj_edge=edges_510["rounds"]
                )
                front_510_w = solve_exact_fixed_schedule_pareto_dp(
                    h, b_cap, cost_edge=edges_510["extra_calls"], obj_edge=edges_510["wait_s"]
                )

                stat = _compute_protocol_safe_static_cached(
                    h,
                    pol,
                    cfg,
                    checkable_depths=d_cps,
                    max_batch_size=b_cap,
                )
                stat_sched = tuple(int(x) for x in stat["schedule"])
                # Assert 0 extra calls across all 711 DevMath problems for protocol-safe static
                cum_end = 0
                k_end_map = np.zeros(h + 1, dtype=np.int32)
                for b in stat_sched:
                    prev = cum_end
                    cum_end += b
                    k_end_map[prev + 1 : cum_end + 1] = cum_end
                stat_extra_711 = int(np.sum(k_end_map[ek_full] - ek_full))
                if stat_extra_711 != 0:
                    raise AssertionError(
                        f"DevMath-711 protocol-safe static overshot on {arm_lbl} {reg_name} B={b_cap}"
                    )
                protocol_safe_checks.append({
                    "pool": "DevMath711_padapt",
                    "regime": reg_name,
                    "arm": arm_lbl,
                    "B": b_cap,
                    "schedule": list(stat_sched),
                    "total_extra_calls_711": stat_extra_711,
                })

                by_eps: dict[str, Any] = {}
                for eps in EPS_CAPS:
                    e_lbl = _eps_label(eps)
                    p_711_r = select_best_fixed_under_cap(front_711_r, max_extra_cost=eps)
                    p_510_r = select_best_fixed_under_cap(front_510_r, max_extra_cost=eps)
                    p_510_w = select_best_fixed_under_cap(front_510_w, max_extra_cost=eps)
                    by_eps[e_lbl] = {
                        "eps": e_lbl,
                        "schedule_711_rounds": list(p_711_r["schedule"]),
                        "schedule_711_rounds_str": _sched_str(p_711_r["schedule"]),
                        "dev711_extra_calls": _r(p_711_r["extra_cost"], 6),
                        "dev711_mean_rounds": _r(p_711_r["obj"], 4),
                        "schedule_510_rounds": list(p_510_r["schedule"]),
                        "schedule_510_wait_s": list(p_510_w["schedule"]),
                        "dev510_wait_mean_s": _r(p_510_w["obj"], 4),
                        "dev510_wait_extra_calls": _r(p_510_w["extra_cost"], 6),
                        "rounds_711_matches_wait_510": list(p_711_r["schedule"]) == list(p_510_w["schedule"]),
                    }

                by_b[f"B{b_cap}"] = {
                    "B": b_cap,
                    "protocol_safe_static": {
                        "schedule": list(stat_sched),
                        "schedule_str": _sched_str(stat_sched),
                        "k_min_wc": int(stat["k_min_wc"]),
                        "total_extra_calls_711": stat_extra_711,
                    },
                    "by_eps": by_eps,
                }

            regime_sel[reg_name] = {
                "tau_idx": t_idx,
                "tau": t_val,
                "by_B": by_b,
            }

        by_arm[arm_lbl] = {
            "arm": arm_lbl,
            "policy_name": pname,
            "horizon": h,
            "wp19_frozen_idx": wp19_idx,
            "wp19_frozen_tau": wp19_tau,
            "wp18_lock_idx": wp18_idx,
            "wp18_lock_tau": wp18_tau,
            **regime_sel,
        }

    dev_info = {
        "locked_from_p4_json": str(P4_JSON_PATH.relative_to(REPO_ROOT)),
        "locked_policies": fpols,
        "full8_serial_td_tau_idx": full8_serial_idx,
        "full8_serial_td_tau_val": full8_serial_tau,
        "devmath711_latency_audit": {
            "n_problems_total": len(paths),
            "n_problems_full_latency": n_lat_probs,
            "n_traces_with_latency": n_lat_traces,
            "n_traces_total": n_tot_traces,
            "cohort_without_latency": "Hard-201 (n=201, 1608 traces have latency_s=None)",
        },
        "selection_objective_note": (
            "Primary Dev-Frozen selection optimizes exact mean_rounds on all 711 DevMath-711 (p_adapt) "
            "problems via solve_exact_fixed_schedule_pareto_dp, because Hard-201 lacks latency_s "
            "(4,080/5,688 traces = 510/711 problems have latency_s). Sensitivity against wait_s DP on "
            "the 510-problem (4,080-trace) latency subset is recorded alongside every (arm, B, eps)."
        ),
        "protocol_safe_static_zero_extra_verified": protocol_safe_checks,
        "by_arm": by_arm,
    }
    return dev_info, p4_payload


def _build_protocol_safe_static_grid(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    serial_bundle: Mapping[str, Any],
    *,
    horizon: int,
    pol: PolicySpec,
    d_cps: Sequence[int],
    taus: Sequence[float],
    max_batch_size: int,
    lower_map: Mapping[str, float],
    mid_map: Mapping[str, float],
    prm_s_map: Mapping[str, float],
    gen_s_map: Mapping[str, float],
) -> dict[str, Any]:
    """Construct ``(n_tau, n_prob)`` tensor for ``pi^{stat,safe}_B(tau[t_i])`` with 0 extra calls."""
    n_tau = len(taus)
    n_prob = len(paths)
    exit_k = np.asarray(serial_bundle["exit_k"], dtype=np.int32)
    cache: dict[tuple[int, ...], dict[str, np.ndarray]] = {}
    schedules_by_tau: list[list[int]] = []

    calls = np.zeros((n_tau, n_prob), dtype=np.int32)
    extra = np.zeros((n_tau, n_prob), dtype=np.int32)
    rnds = np.zeros((n_tau, n_prob), dtype=np.int32)
    tok = np.zeros((n_tau, n_prob), dtype=np.float64)
    usd_lo = np.zeros((n_tau, n_prob), dtype=np.float64)
    usd_md = np.zeros((n_tau, n_prob), dtype=np.float64)
    wait_s = np.zeros((n_tau, n_prob), dtype=np.float64)
    w_seq = np.zeros((n_tau, n_prob), dtype=np.float64)
    w_par = np.zeros((n_tau, n_prob), dtype=np.float64)
    w_bmax = np.zeros((n_tau, n_prob), dtype=np.float64)

    for t_i, tau_val in enumerate(taus):
        stat = _compute_protocol_safe_static_cached(
            horizon,
            pol,
            DecisionConfig(tau=float(tau_val)),
            checkable_depths=d_cps,
            max_batch_size=max_batch_size,
        )
        sched = tuple(int(b) for b in stat["schedule"])
        schedules_by_tau.append(list(sched))
        if sched not in cache:
            cache[sched] = _vectorized_fixed_schedule_tensors(
                exit_k,
                paths,
                horizon,
                sched,
                lower_map=lower_map,
                mid_map=mid_map,
                prm_s_map=prm_s_map,
                gen_s_map=gen_s_map,
            )
        fx = cache[sched]
        calls[t_i] = fx["calls_dispatched"][t_i]
        extra[t_i] = fx["extra_calls"][t_i]
        rnds[t_i] = fx["n_rounds"][t_i]
        tok[t_i] = fx["tok"][t_i]
        usd_lo[t_i] = fx["usd_lower"][t_i]
        usd_md[t_i] = fx["usd_mid"][t_i]
        wait_s[t_i] = fx["wait_s"][t_i]
        w_seq[t_i] = fx["wait_plus_prm_seq_s"][t_i]
        w_par[t_i] = fx["wait_plus_prm_par_s"][t_i]
        w_bmax[t_i] = fx["wait_plus_prm_bmax_s"][t_i]

    if int(np.sum(extra)) != 0:
        raise AssertionError(
            f"Protocol-safe static grid B={max_batch_size} had {int(np.sum(extra))} extra calls!"
        )
    if float(np.max(np.abs(usd_lo - serial_bundle["usd_lower"]))) > 1e-12:
        raise AssertionError(f"Protocol-safe static B={max_batch_size} USD mismatch vs serial")

    return {
        "acc": serial_bundle["acc"],
        "corr": serial_bundle["corr"],
        "exit_k": exit_k,
        "calls_dispatched": calls,
        "extra_calls": extra,
        "n_rounds": rnds,
        "tok": tok,
        "usd_lower": usd_lo,
        "usd_mid": usd_md,
        "serial_usd_lower": serial_bundle["serial_usd_lower"],
        "serial_usd_mid": serial_bundle["serial_usd_mid"],
        "wait_s": wait_s,
        "wait_plus_prm_seq_s": w_seq,
        "wait_plus_prm_par_s": w_par,
        "wait_plus_prm_bmax_s": w_bmax,
        "schedules_by_tau": schedules_by_tau,
    }


def _run_part1_pilot300(
    dev_info: Mapping[str, Any],
    p3_audit: Mapping[str, Any],
    p3_pool: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Part 1: Pilot-300 Regime A (same-B exact Pareto DP + enum check) & Regime B (20-split CI)."""
    print("[Part 1] Pilot-300 (B=2, B=4) same-B Pareto DP + Regime B bootstrap...", flush=True)
    cfn = p3_pool["trace_cost_fn"]
    lower_map = p3_pool["lower_map"]
    mid_map = p3_pool["mid_map"]
    prm_s_map = p3_pool["prm_s_map"]
    gen_s_map = p3_pool["gen_s_map"]
    k8_lo = p3_pool["k8_lower_usd"]
    gids = p3_pool["gids"]
    pids = p3_pool["pids"]
    refs = p3_pool["refs"]
    n_probs = len(gids)
    splits = [_make_group_split_positions(gids, s) for s in range(20)]

    pre8 = precompute_full_depth_states(
        p3_pool["paths"], p3_pool["scores"], 8, cluster_mode="v2_online", angle_mode="strict", trace_cost_fn=cfn
    )
    pre6 = precompute_full_depth_states(
        [s[:6] for s in p3_pool["paths"]],
        [w[:6] for w in p3_pool["scores"]],
        6,
        cluster_mode="v2_online",
        angle_mode="strict",
        trace_cost_fn=cfn,
    )

    regime_a_out: dict[str, Any] = {"wp19_dev_frozen": {}, "wp18_pilot_lock": {}}
    regime_b_out: dict[str, Any] = {}
    tsv_rows: list[dict[str, Any]] = []

    for arm_lbl, pname, h, p_cps, d_cps in MAIN_POLICIES:
        paths_h = [s[:h] for s in p3_pool["paths"]]
        scores_h = [w[:h] for w in p3_pool["scores"]]
        taus = build_fixed40_grid(h, 1.0)
        pre = pre8 if h == 8 else pre6
        mats = _build_cum_matrices(paths_h, h, lower_map=lower_map, mid_map=mid_map)
        pol = PolicySpec(pname, p_cps, h, het_tier1_agree=True, shrink_m=1.0)
        common = {
            "cluster_mode": "v2_online",
            "angle_mode": "strict",
            "pids": pids,
            "refs": refs,
            "needs_audit_policy": "keep_orig",
            "trace_cost_fn": cfn,
        }

        parent_arm = evaluate_policy_grid_p0(
            paths_h, scores_h, p_cps, h, taus, pname, het_tier1_agree=True, precomputed=pre, **common
        )
        serial_arm = evaluate_safe_parallel_grid(
            paths_h,
            scores_h,
            taus,
            parent_policy_name=pname,
            horizon=h,
            parent_checkpoints=p_cps,
            checkable_depths=d_cps,
            max_batch_size=None,
            precomputed=pre,
            verify_against_serial=False,
            **common,
        )
        b2_arm = evaluate_safe_parallel_grid(
            paths_h,
            scores_h,
            taus,
            parent_policy_name=pname,
            horizon=h,
            parent_checkpoints=p_cps,
            checkable_depths=d_cps,
            max_batch_size=2,
            precomputed=pre,
            verify_against_serial=True,
            **common,
        )
        b4_arm = evaluate_safe_parallel_grid(
            paths_h,
            scores_h,
            taus,
            parent_policy_name=pname,
            horizon=h,
            parent_checkpoints=p_cps,
            checkable_depths=d_cps,
            max_batch_size=4,
            precomputed=pre,
            verify_against_serial=True,
            **common,
        )
        _assert_zero_mm(f"Pilot300/{arm_lbl}/serial_vs_parent", _count_grid_mismatches(serial_arm, parent_arm))
        _assert_zero_mm(
            f"Pilot300/{arm_lbl}/B2_vs_serial",
            _count_grid_mismatches(b2_arm, serial_arm, check_calls_tok=True),
            check_calls_tok=True,
        )
        _assert_zero_mm(
            f"Pilot300/{arm_lbl}/B4_vs_serial",
            _count_grid_mismatches(b4_arm, serial_arm, check_calls_tok=True),
            check_calls_tok=True,
        )

        attach_kw = {
            "paths": paths_h,
            "scores": scores_h,
            "pol": pol,
            "taus": taus,
            "d_cps": d_cps,
            "pre": pre,
            "lower_map": lower_map,
            "mid_map": mid_map,
            "prm_s_map": prm_s_map,
            "gen_s_map": gen_s_map,
        }
        serial_bundle = _attach_prm_wait_to_adaptive_grid(serial_arm, max_batch_size=None, **attach_kw)
        b2_bundle = _attach_prm_wait_to_adaptive_grid(b2_arm, max_batch_size=2, **attach_kw)
        b4_bundle = _attach_prm_wait_to_adaptive_grid(b4_arm, max_batch_size=4, **attach_kw)

        psafe_b2_bundle = _build_protocol_safe_static_grid(
            paths_h,
            serial_bundle,
            horizon=h,
            pol=pol,
            d_cps=d_cps,
            taus=taus,
            max_batch_size=2,
            lower_map=lower_map,
            mid_map=mid_map,
            prm_s_map=prm_s_map,
            gen_s_map=gen_s_map,
        )
        psafe_b4_bundle = _build_protocol_safe_static_grid(
            paths_h,
            serial_bundle,
            horizon=h,
            pol=pol,
            d_cps=d_cps,
            taus=taus,
            max_batch_size=4,
            lower_map=lower_map,
            mid_map=mid_map,
            prm_s_map=prm_s_map,
            gen_s_map=gen_s_map,
        )

        # Cache fixed-schedule full (40, 300) bundles
        fixed_cache: dict[tuple[int, ...], dict[str, Any]] = {}

        def _get_fixed_bundle(
            sched: Sequence[int],
            _cache: dict[tuple[int, ...], dict[str, Any]] = fixed_cache,
            _serial: dict[str, Any] = serial_bundle,
            _paths: list[list[dict[str, Any]]] = paths_h,
            _h: int = h,
        ) -> dict[str, Any]:
            st = tuple(int(x) for x in sched)
            if st not in _cache:
                fx = _vectorized_fixed_schedule_tensors(
                    _serial["exit_k"],
                    _paths,
                    _h,
                    st,
                    lower_map=lower_map,
                    mid_map=mid_map,
                    prm_s_map=prm_s_map,
                    gen_s_map=gen_s_map,
                )
                _cache[st] = {
                    "acc": _serial["acc"],
                    "corr": _serial["corr"],
                    "exit_k": _serial["exit_k"],
                    **fx,
                }
            return _cache[st]

        sched_pair = (2, 2, 2, 2) if h == 8 else (2, 2, 2)
        sched_split_last = (2, 2, 2, 1, 1) if h == 8 else (2, 2, 1, 1)
        par_fx = _vectorized_fixed_schedule_tensors(
            np.asarray(parent_arm["exit_k"], dtype=np.int32),
            paths_h,
            h,
            sched_pair,
            lower_map=lower_map,
            mid_map=mid_map,
            prm_s_map=prm_s_map,
            gen_s_map=gen_s_map,
        )
        if int(np.sum(par_fx["extra_calls"])) != 0:
            raise AssertionError(f"Pilot300/{arm_lbl}: parent_pair_batch extra_calls != 0")
        parent_pair_bundle = {
            "acc": np.asarray(parent_arm["acc"], dtype=bool),
            "corr": np.asarray(parent_arm["corr"], dtype=bool),
            "exit_k": np.asarray(parent_arm["exit_k"], dtype=np.int32),
            **par_fx,
        }

        dev_arm = dev_info["by_arm"][arm_lbl]

        # ---- Regime A: WP19 Dev-Frozen & WP18 Pilot Lock ----
        for reg_name in ("wp19_dev_frozen", "wp18_pilot_lock"):
            t_idx = int(dev_arm[reg_name]["tau_idx"])
            t_val = float(taus[t_idx])
            ek_1d = np.asarray(serial_bundle["exit_k"][t_idx], dtype=np.int32)
            cfg = DecisionConfig(tau=t_val)
            edges = build_fixed_schedule_edge_matrices(
                ek_1d,
                h,
                lat_matrix=mats["lat_mat"],
                cum_cost_matrix=mats["cum_usd_lower"],
            )
            edges_mid = build_fixed_schedule_edge_matrices(
                ek_1d,
                h,
                lat_matrix=mats["lat_mat"],
                cum_cost_matrix=mats["cum_usd_mid"],
            )
            ser_sum = _summarize_adaptive_at_tau(serial_bundle, t_idx, mats)

            by_b_reg_a: dict[str, Any] = {}
            for b_cap, p2_bun in ((2, b2_bundle), (4, b4_bundle)):
                p2_sum = _summarize_adaptive_at_tau(p2_bun, t_idx, mats)
                psafe_sum = _evaluate_protocol_safe_static_at_tau(
                    horizon=h,
                    pol=pol,
                    cfg=cfg,
                    d_cps=d_cps,
                    max_batch_size=b_cap,
                    exit_k_1d=ek_1d,
                    mats=mats,
                    paths=paths_h,
                    scores=scores_h,
                    precomputed=pre,
                    trace_cost_fn=cfn,
                    label=f"Pilot300/{reg_name}/{arm_lbl}",
                )

                # Dev-Frozen schedule evaluation for all 7 epsilons (711 rounds + check 510 wait_s)
                dev_by_eps = dev_arm[reg_name]["by_B"][f"B{b_cap}"]["by_eps"]
                dev_eval: dict[str, Any] = {}
                for e_lbl, d_entry in dev_by_eps.items():
                    s_r = tuple(d_entry["schedule_711_rounds"])
                    s_w = tuple(d_entry["schedule_510_wait_s"])
                    m_r = _eval_fixed_schedule_metrics(ek_1d, mats, h, s_r)
                    _spot_verify_schedule_against_sim(
                        paths_h, scores_h, pol, cfg, d_cps, s_r, ek_1d, mats, precomputed=pre, trace_cost_fn=cfn
                    )
                    m_w = m_r if s_w == s_r else _eval_fixed_schedule_metrics(ek_1d, mats, h, s_w)
                    dev_eval[e_lbl] = {
                        "eps": e_lbl,
                        "primary_711_rounds": {k: v for k, v in m_r.items() if not k.endswith("_exact")},
                        "sensitivity_510_wait_s": {k: v for k, v in m_w.items() if not k.endswith("_exact")},
                        "schedules_match": s_r == s_w,
                        "delta_wait_mean_s_primary_minus_p2": round(
                            m_r["wait_mean_s_exact"] - p2_sum["wait_mean_s_exact"], 4
                        ),
                        "delta_wait_p95_s_primary_minus_p2": round(
                            m_r["wait_p95_s"] - p2_sum["wait_p95_s"], 4
                        ),
                        "delta_rounds_primary_minus_p2": round(
                            m_r["mean_rounds_exact"] - p2_sum["mean_rounds_exact"], 4
                        ),
                    }

                # 4 Exact Eval Pareto frontiers + full enum cross-checks (< 1e-12)
                f_calls_wait = _solve_and_summarize_frontier(
                    ek_1d,
                    mats,
                    h,
                    b_cap,
                    edges=edges,
                    cost_edge_key="extra_calls",
                    obj_edge_key="wait_s",
                    cost_metric_key="extra_calls_exact",
                    obj_metric_key="wait_mean_s_exact",
                    p2_target_obj=p2_sum["wait_mean_s_exact"],
                    serial_denom_for_pct=p2_sum["mean_k_used_exact"],
                    eps_caps=(0.0, 0.01, 0.02, 0.05, 0.10, 0.25),
                    do_enum_check=True,
                )
                f_usdlo_wait = _solve_and_summarize_frontier(
                    ek_1d,
                    mats,
                    h,
                    b_cap,
                    edges=edges,
                    cost_edge_key="extra_cost",
                    obj_edge_key="wait_s",
                    cost_metric_key="extra_usd_lower_exact",
                    obj_metric_key="wait_mean_s_exact",
                    p2_target_obj=p2_sum["wait_mean_s_exact"],
                    serial_denom_for_pct=ser_sum["usd_lower_exact"],
                    eps_caps=(0.0,),
                    do_enum_check=True,
                )
                f_usdmd_wait = _solve_and_summarize_frontier(
                    ek_1d,
                    mats,
                    h,
                    b_cap,
                    edges=edges_mid,
                    cost_edge_key="extra_cost",
                    obj_edge_key="wait_s",
                    cost_metric_key="extra_usd_mid_exact",
                    obj_metric_key="wait_mean_s_exact",
                    p2_target_obj=p2_sum["wait_mean_s_exact"],
                    serial_denom_for_pct=ser_sum["usd_mid_exact"],
                    eps_caps=(0.0,),
                    do_enum_check=True,
                )
                f_calls_rounds = _solve_and_summarize_frontier(
                    ek_1d,
                    mats,
                    h,
                    b_cap,
                    edges=edges,
                    cost_edge_key="extra_calls",
                    obj_edge_key="rounds",
                    cost_metric_key="extra_calls_exact",
                    obj_metric_key="mean_rounds_exact",
                    p2_target_obj=p2_sum["mean_rounds_exact"],
                    serial_denom_for_pct=p2_sum["mean_k_used_exact"],
                    eps_caps=(0.0, 0.02, 0.05),
                    do_enum_check=True,
                )

                # Explicit named B=4 checks requested in specification
                named_checks: dict[str, Any] = {}
                if b_cap == 4:
                    named_list = [(4, 1, 1), (4, 2)] if h == 6 else [(2, 3, 1, 1, 1), (2, 4, 1, 1), (4, 4)]
                    for nsched in named_list:
                        nm = _eval_fixed_schedule_metrics(ek_1d, mats, h, nsched)
                        named_checks[_sched_str(nsched)] = {
                            **{k: v for k, v in nm.items() if not k.endswith("_exact")},
                            "matches_or_beats_p2_wait_mean_s": nm["wait_mean_s_exact"] <= p2_sum["wait_mean_s_exact"] + 1e-12,
                            "matches_or_beats_p2_rounds": nm["mean_rounds_exact"] <= p2_sum["mean_rounds_exact"] + 1e-12,
                            "delta_wait_mean_s_vs_p2": round(nm["wait_mean_s_exact"] - p2_sum["wait_mean_s_exact"], 4),
                            "delta_wait_p95_s_vs_p2": round(nm["wait_p95_s"] - p2_sum["wait_p95_s"], 4),
                            "delta_rounds_vs_p2": round(nm["mean_rounds_exact"] - p2_sum["mean_rounds_exact"], 4),
                        }

                # Collect TSV frontier rows
                em_wait = f_calls_wait["overshoot_price_to_match"]
                for f_lbl, f_obj in (
                    ("extra_calls_vs_wait_s", f_calls_wait),
                    ("extra_usd_lower_vs_wait_s", f_usdlo_wait),
                    ("extra_usd_mid_vs_wait_s", f_usdmd_wait),
                    ("extra_calls_vs_rounds", f_calls_rounds),
                ):
                    for pt in f_obj["frontier"]:
                        tsv_rows.append({
                            "threshold_regime": reg_name,
                            "arm": arm_lbl,
                            "tau_idx": t_idx,
                            "tau": f"{t_val:.6f}",
                            "B": b_cap,
                            "frontier_type": f_lbl,
                            "point_idx": pt["point_idx"],
                            "schedule": pt["schedule_str"],
                            "n_steps_full": pt["n_steps_full"],
                            "calls_dispatched": pt["calls_dispatched"],
                            "extra_calls": pt["extra_calls"],
                            "extra_calls_pct_serial": pt["extra_calls_pct_serial"],
                            "extra_usd_lower": pt["extra_usd_lower"],
                            "extra_usd_mid": pt["extra_usd_mid"],
                            "extra_tok_pct": pt["extra_tok_pct"],
                            "mean_rounds": pt["mean_rounds"],
                            "wait_mean_s": pt["wait_mean_s"],
                            "wait_p95_s": pt["wait_p95_s"],
                            "p2_mean_k_used": p2_sum["mean_k_used"],
                            "p2_mean_rounds": p2_sum["mean_rounds"],
                            "p2_wait_mean_s": p2_sum["wait_mean_s"],
                            "p2_wait_p95_s": p2_sum["wait_p95_s"],
                            "delta_wait_mean_s_vs_p2": round(pt["wait_mean_s_exact"] - p2_sum["wait_mean_s_exact"], 4),
                            "delta_wait_p95_s_vs_p2": round(pt["wait_p95_s"] - p2_sum["wait_p95_s"], 4),
                            "delta_rounds_vs_p2": round(pt["mean_rounds_exact"] - p2_sum["mean_rounds_exact"], 4),
                            "eps_match_wait_calls": em_wait["eps_match"] if em_wait["eps_match"] is not None else "NA",
                            "eps_match_wait_pct": (
                                em_wait["eps_match_pct_of_serial"]
                                if em_wait["eps_match_pct_of_serial"] is not None
                                else "NA"
                            ),
                        })

                by_b_reg_a[f"B{b_cap}"] = {
                    "B": b_cap,
                    "p2_safe": {k: v for k, v in p2_sum.items() if not k.endswith("_exact")},
                    "protocol_safe_static": {k: v for k, v in psafe_sum.items() if not k.endswith("_exact")},
                    "dev_frozen_schedules": dev_eval,
                    "named_b4_schedule_checks": named_checks,
                    "pareto_frontiers": {
                        "extra_calls_vs_wait_s": _compact_frontier_json(f_calls_wait),
                        "extra_usd_lower_vs_wait_s": _compact_frontier_json(f_usdlo_wait),
                        "extra_usd_mid_vs_wait_s": _compact_frontier_json(f_usdmd_wait),
                        "extra_calls_vs_rounds": _compact_frontier_json(f_calls_rounds),
                    },
                }

            regime_a_out[reg_name][arm_lbl] = {
                "arm": arm_lbl,
                "policy": pname,
                "horizon": h,
                "tau_idx": t_idx,
                "tau": t_val,
                "serial_td": {k: v for k, v in ser_sum.items() if not k.endswith("_exact")},
                "by_B": by_b_reg_a,
            }

        # ---- Regime B: 20x 50/50 GID-Disjoint + 2,000-rep GID Bootstrap 95% CIs ----
        dev_wp19 = dev_arm["wp19_dev_frozen"]["by_B"]
        strat_bundles: dict[str, Any] = {
            "p2_safe_batch_B2": b2_bundle,
            "p2_safe_batch_B4": b4_bundle,
            "protocol_safe_static_B2": psafe_b2_bundle,
            "protocol_safe_static_B4": psafe_b4_bundle,
            "serial_2_then_1": serial_bundle,
            "split_last_pair": _get_fixed_bundle(sched_split_last),
            "parent_pair_batch": parent_pair_bundle,
        }
        for b_cap in (2, 4):
            for eps in REGIME_B_EPS_CAPS:
                e_lbl = _eps_label(eps)
                sched = dev_wp19[f"B{b_cap}"]["by_eps"][e_lbl]["schedule_711_rounds"]
                strat_bundles[f"dev_frozen_B{b_cap}_eps{e_lbl}"] = _get_fixed_bundle(sched)

        if h == 6:
            strat_bundles["fixed_B4_4_1_1"] = _get_fixed_bundle((4, 1, 1))
            strat_bundles["fixed_B4_4_2"] = _get_fixed_bundle((4, 2))
        else:
            strat_bundles["fixed_B4_2_3_1_1_1"] = _get_fixed_bundle((2, 3, 1, 1, 1))
            strat_bundles["fixed_B4_2_4_1_1"] = _get_fixed_bundle((2, 4, 1, 1))

        per_strat_splits: dict[str, list[dict[str, Any]]] = {}
        strat_summaries: dict[str, Any] = {}
        for sname, st_b in strat_bundles.items():
            rows_s: list[dict[str, Any]] = []
            for s_i, (ci, ei) in enumerate(splits):
                cal_cap = BUDGET_FRAC * float(np.mean(k8_lo[ci]))
                eval_cap = BUDGET_FRAC * float(np.mean(k8_lo[ei]))
                ev = calibrate_ltt_arm_p0(
                    st_b["acc"][:, ci],
                    st_b["corr"][:, ci],
                    st_b["usd_lower"][:, ci],
                    st_b["acc"][:, ei],
                    st_b["corr"][:, ei],
                    st_b["usd_lower"][:, ei],
                    (ALPHA,),
                    n_hypotheses=N_HYP,
                    delta=LTT_DELTA,
                    budget_cap=cal_cap,
                    free_uncertified=True,
                )[ALPHA]
                cal_cert = bool(ev["certified"])
                pos_cov = bool(cal_cert and ev["n_acc"] > 0)
                eval_bud_ok = bool(pos_cov and float(ev["mean_tok"]) <= eval_cap + 1e-9)
                rsk = ev["conditional_risk"]
                eval_rsk_ok = bool(pos_cov and rsk is not None and float(rsk) <= ALPHA + 1e-12)
                feas = bool(eval_bud_ok and eval_rsk_ok)
                rows_s.append({
                    "split_seed": s_i,
                    "chosen_idx": int(ev["chosen_idx"]),
                    "cal_certified": cal_cert,
                    "positive_coverage": pos_cov,
                    "eval_budget_ok": eval_bud_ok,
                    "eval_risk_ok": eval_rsk_ok,
                    "feasible": feas,
                })
            per_strat_splits[sname] = rows_s

            feas_ids = [r["split_seed"] for r in rows_s if r["feasible"]]

            def _agg_split_ids(
                sids: Sequence[int],
                _stb: Mapping[str, Any] = st_b,
                _rs: Sequence[Mapping[str, Any]] = rows_s,
            ) -> dict[str, Any] | None:
                if not sids:
                    return None
                per_sp = [
                    _summarize_slice_metrics(
                        _stb,
                        tau_idx=_rs[sid]["chosen_idx"],
                        prob_idx=splits[sid][1],
                        k8_lower_vec=k8_lo,
                    )
                    for sid in sids
                ]
                num_keys = (
                    "c100",
                    "coverage_pct",
                    "k_used",
                    "calls_dispatched",
                    "extra_calls",
                    "sync_rounds",
                    "mean_tokens",
                    "usd_lower",
                    "usd_mid",
                    "usd_frac_of_k8",
                    "overshoot_usd",
                    "wait_mean_s",
                    "wait_p95_s",
                )
                agg: dict[str, Any] = {}
                for key in num_keys:
                    dec = (
                        6
                        if "usd" in key and key != "usd_frac_of_k8"
                        else (4 if key in ("k_used", "calls_dispatched", "extra_calls", "sync_rounds", "usd_frac_of_k8") else 2)
                    )
                    agg[key] = round(float(np.mean([ps[key] for ps in per_sp])), dec)
                rsks = [ps["risk_pct"] for ps in per_sp if ps["risk_pct"] is not None]
                agg["risk_pct"] = round(float(np.mean(rsks)), 2) if rsks else None
                agg["total_extra_calls"] = int(sum(ps["total_extra_calls"] for ps in per_sp))
                return agg

            strat_summaries[sname] = {
                "n_cal_certified": sum(1 for r in rows_s if r["cal_certified"]),
                "n_eval_budget_ok": sum(1 for r in rows_s if r["eval_budget_ok"]),
                "n_eval_risk_ok": sum(1 for r in rows_s if r["eval_risk_ok"]),
                "n_feasible": len(feas_ids),
                "chosen_idxs": [r["chosen_idx"] for r in rows_s],
                "feasible_split_ids": feas_ids,
                "full_stream_20splits": _agg_split_ids(list(range(20))),
                "self_feasible_splits": _agg_split_ids(feas_ids),
            }

        # Verify identical Cal threshold selection across serial, B2, B4, and both protocol-safe static grids
        idx_ref = [r["chosen_idx"] for r in per_strat_splits["serial_2_then_1"]]
        for zkey in ("p2_safe_batch_B2", "p2_safe_batch_B4", "protocol_safe_static_B2", "protocol_safe_static_B4"):
            if [r["chosen_idx"] for r in per_strat_splits[zkey]] != idx_ref:
                raise AssertionError(f"Pilot300/{arm_lbl}: Cal threshold mismatch on {zkey}")
            if int(strat_summaries[zkey]["full_stream_20splits"]["total_extra_calls"]) != 0:
                raise AssertionError(f"Pilot300/{arm_lbl}: non-zero extra calls in Regime B for {zkey}")

        pair_specs: list[tuple[str, str, str]] = [
            ("p2_safe_batch_B2_vs_dev_frozen_B2_eps0", "p2_safe_batch_B2", "dev_frozen_B2_eps0"),
            ("p2_safe_batch_B2_vs_dev_frozen_B2_eps0.02", "p2_safe_batch_B2", "dev_frozen_B2_eps0.02"),
            ("p2_safe_batch_B2_vs_dev_frozen_B2_eps0.05", "p2_safe_batch_B2", "dev_frozen_B2_eps0.05"),
            ("p2_safe_batch_B2_vs_dev_frozen_B2_epsinf", "p2_safe_batch_B2", "dev_frozen_B2_epsinf"),
            ("p2_safe_batch_B2_vs_protocol_safe_static_B2", "p2_safe_batch_B2", "protocol_safe_static_B2"),
            ("p2_safe_batch_B2_vs_serial_2_then_1", "p2_safe_batch_B2", "serial_2_then_1"),
            ("p2_safe_batch_B2_vs_split_last_pair", "p2_safe_batch_B2", "split_last_pair"),
            ("p2_safe_batch_B2_vs_parent_pair_batch", "p2_safe_batch_B2", "parent_pair_batch"),
            ("p2_safe_batch_B4_vs_dev_frozen_B4_eps0", "p2_safe_batch_B4", "dev_frozen_B4_eps0"),
            ("p2_safe_batch_B4_vs_dev_frozen_B4_eps0.02", "p2_safe_batch_B4", "dev_frozen_B4_eps0.02"),
            ("p2_safe_batch_B4_vs_dev_frozen_B4_eps0.05", "p2_safe_batch_B4", "dev_frozen_B4_eps0.05"),
            ("p2_safe_batch_B4_vs_dev_frozen_B4_epsinf", "p2_safe_batch_B4", "dev_frozen_B4_epsinf"),
            ("p2_safe_batch_B4_vs_protocol_safe_static_B4", "p2_safe_batch_B4", "protocol_safe_static_B4"),
            ("p2_safe_batch_B4_vs_serial_2_then_1", "p2_safe_batch_B4", "serial_2_then_1"),
            ("p2_safe_batch_B4_vs_parent_pair_batch", "p2_safe_batch_B4", "parent_pair_batch"),
            ("p2_safe_batch_B4_vs_p2_safe_batch_B2", "p2_safe_batch_B4", "p2_safe_batch_B2"),
        ]
        if h == 6:
            pair_specs.extend([
                ("p2_safe_batch_B4_vs_fixed_B4_4_1_1", "p2_safe_batch_B4", "fixed_B4_4_1_1"),
                ("p2_safe_batch_B4_vs_fixed_B4_4_2", "p2_safe_batch_B4", "fixed_B4_4_2"),
            ])
        else:
            pair_specs.extend([
                ("p2_safe_batch_B4_vs_fixed_B4_2_3_1_1_1", "p2_safe_batch_B4", "fixed_B4_2_3_1_1_1"),
                ("p2_safe_batch_B4_vs_fixed_B4_2_4_1_1", "p2_safe_batch_B4", "fixed_B4_2_4_1_1"),
            ])

        paired_res: dict[str, Any] = {}
        for p_idx_num, (p_key, sa, sb) in enumerate(pair_specs):
            ba = strat_bundles[sa]
            bb = strat_bundles[sb]
            ra = per_strat_splits[sa]
            rb = per_strat_splits[sb]
            jf_ids = [sid for sid in range(20) if ra[sid]["feasible"] and rb[sid]["feasible"]]

            def _run_pair(
                sids: Sequence[int],
                tag_off: int,
                _ba: Mapping[str, Any] = ba,
                _bb: Mapping[str, Any] = bb,
                _ra: Sequence[Mapping[str, Any]] = ra,
                _rb: Sequence[Mapping[str, Any]] = rb,
            ) -> dict[str, Any]:
                if not sids:
                    return {"n_splits": 0, "valid": False}
                ei_list = [splits[sid][1] for sid in sids]
                va_list = [_extract_split_vecs(_ba, _ra[sid]["chosen_idx"], splits[sid][1]) for sid in sids]
                vb_list = [_extract_split_vecs(_bb, _rb[sid]["chosen_idx"], splits[sid][1]) for sid in sids]
                return _paired_gid_bootstrap_ci_from_splits(
                    n_probs, ei_list, va_list, vb_list, n_boot=N_BOOT, seed=SEED + tag_off
                )

            paired_res[p_key] = {
                "n_jointly_feasible_splits": len(jf_ids),
                "jointly_feasible_split_ids": jf_ids,
                "jointly_feasible": _run_pair(jf_ids, 1000 + p_idx_num),
                "full_stream_20splits": _run_pair(list(range(20)), 2000 + p_idx_num),
            }

        regime_b_out[arm_lbl] = {
            "arm": arm_lbl,
            "horizon": h,
            "n_splits": 20,
            "cal_eval_sizes": [len(splits[0][0]), len(splits[0][1])],
            "strategies": strat_summaries,
            "paired_comparisons": paired_res,
        }

    part1 = {
        "audit_summary": p3_audit,
        "regime_a": regime_a_out,
        "regime_b_20split_gid_bootstrap": regime_b_out,
    }
    return part1, tsv_rows


def _run_part2_stage2(dev_info: Mapping[str, Any]) -> dict[str, Any]:
    """Part 2: Stage-2 Real-Latency Multi-Domain Pools (H in {6, 8}, B in {2, 4})."""
    print("[Part 2] Stage-2 real-latency multi-domain pools (10 variants, B=2,4)...", flush=True)

    # Load all 5 base pools + construct paired PRM / PRM-free variants
    q_omni_qwen = _load_stage2_with_official_splits(
        "Math_Omni_Disjoint", "qwen_prm_scores.jsonl", het_interleave=True, grade_math=True
    )
    q_omni_alt = _load_stage2_with_official_splits(
        "Math_Omni_Disjoint", "llama_alt_prm_scores.jsonl", het_interleave=True, grade_math=True
    )
    q_cm_prm = _load_stage2_with_official_splits(
        "CrossModel_GLM53_MiniMaxM31", "qwen_prm_scores.jsonl", het_interleave=True, grade_math=True
    )
    q_cm_free = _build_prm_free_pool(q_cm_prm)

    q_ho_prm = _load_stage2_with_official_splits(
        "Homogeneous_Qwen36_35B", "qwen_prm_scores.jsonl", het_interleave=False, grade_math=True
    )
    q_ho_free = _build_prm_free_pool(q_ho_prm)

    # Non-math pools (Science_MCQ_MMLU_Pro & Open_MultiHop_QA_Hotpot)
    mp_p = load_jsonl(STAGE2_DATA_DIR / "Science_MCQ_MMLU_Pro" / "problems.jsonl")
    mp_k = {
        str(r["problem_id"]): str(r.get("reference_answer") or r.get("answer") or "")
        for r in load_jsonl(STAGE2_DATA_DIR / "Science_MCQ_MMLU_Pro" / "answer_key.jsonl")
    }
    mp_t = load_jsonl(STAGE2_TRACES_DIR / "Science_MCQ_MMLU_Pro" / "traces_k8.jsonl")
    mp_s = load_jsonl(STAGE2_TRACES_DIR / "Science_MCQ_MMLU_Pro" / "qwen_prm_scores.jsonl")
    rs_mp, sk_mp, pv_mp = load_raw_score_rows(mp_s)
    bun_mp = assemble_trace_paths(
        mp_p, mp_t, rs_mp, k_max=8, mode="strict", het_interleave=True, require_splits=True,
        pre_violations=pv_mp, skipped_score_keys=sk_mp,
    )
    if len(bun_mp.pids) != 200 or int(bun_mp.stats["n_violations"]) != 0:
        raise AssertionError(f"Unexpected MMLU-Pro assembly: {bun_mp.stats}")
    q_mp_ver = _build_canonical_nonmath_pool(
        "Science_MCQ_MMLU_Pro-200", bun_mp, mp_k, lambda x: _normalize_mcq_letter(x, "ABCDEFGHIJ")
    )
    q_mp_free = _build_prm_free_pool(q_mp_ver, keep_legacy_correct=True)

    hp_p = load_jsonl(STAGE2_DATA_DIR / "Open_MultiHop_QA_Hotpot" / "problems.jsonl")
    hp_k = {
        str(r["problem_id"]): str(r.get("reference_answer") or r.get("answer") or "")
        for r in load_jsonl(STAGE2_DATA_DIR / "Open_MultiHop_QA_Hotpot" / "answer_key.jsonl")
    }
    hp_t = load_jsonl(STAGE2_TRACES_DIR / "Open_MultiHop_QA_Hotpot" / "traces_k8.jsonl")
    hp_s = load_jsonl(STAGE2_TRACES_DIR / "Open_MultiHop_QA_Hotpot" / "general_verifier_scores.jsonl")
    rs_hp, sk_hp, pv_hp = load_raw_score_rows(hp_s)
    bun_hp = assemble_trace_paths(
        hp_p, hp_t, rs_hp, k_max=8, mode="strict", het_interleave=True, require_splits=True,
        pre_violations=pv_hp, skipped_score_keys=sk_hp,
    )
    if len(bun_hp.pids) != 200 or int(bun_hp.stats["n_violations"]) != 0:
        raise AssertionError(f"Unexpected HotpotQA assembly: {bun_hp.stats}")
    q_hp_ver = _build_canonical_nonmath_pool(
        "Open_MultiHop_QA_Hotpot-200", bun_hp, hp_k, _normalize_hotpot_qa
    )
    q_hp_free = _build_prm_free_pool(q_hp_ver, keep_legacy_correct=True)

    pool_specs: list[tuple[str, Mapping[str, Any], bool, str, str]] = [
        ("Math_Omni_Disjoint_QwenPRM", q_omni_qwen, True, "v2_online", "__USE_POOL__"),
        ("Math_Omni_Disjoint_AltLlamaPRM", q_omni_alt, True, "v2_online", "__USE_POOL__"),
        ("CrossModel_GLM53_MiniMaxM31_PRM", q_cm_prm, True, "v2_online", "__USE_POOL__"),
        ("CrossModel_GLM53_MiniMaxM31_PRMfree", q_cm_free, True, "v2_online", "__USE_POOL__"),
        ("Homogeneous_Qwen36_35B_PRM", q_ho_prm, False, "v2_online", "__USE_POOL__"),
        ("Homogeneous_Qwen36_35B_PRMfree", q_ho_free, False, "v2_online", "__USE_POOL__"),
        ("Science_MCQ_MMLU_Pro_Verif", q_mp_ver, True, "legacy", "__NONE__"),
        ("Science_MCQ_MMLU_Pro_PRMfree", q_mp_free, True, "legacy", "__NONE__"),
        ("Open_MultiHop_QA_Hotpot_Verif", q_hp_ver, True, "legacy", "__NONE__"),
        ("Open_MultiHop_QA_Hotpot_PRMfree", q_hp_free, True, "legacy", "__NONE__"),
    ]

    pools_out: dict[str, Any] = {}
    for pname_pool, pool, het_flag, cl_mode, ref_mode in pool_specs:
        lat_audit = _assert_all_latencies_non_null(pool["paths"], label=pname_pool, horizon=8)
        paths = pool["paths"]
        scores = pool["scores"]
        pids = pool["pids"]
        refs = pool["refs"] if ref_mode == "__USE_POOL__" else None

        pre8 = precompute_full_depth_states(paths, scores, 8, cluster_mode=cl_mode, angle_mode="strict")
        pre6 = precompute_full_depth_states(
            [s[:6] for s in paths], [w[:6] for w in scores], 6, cluster_mode=cl_mode, angle_mode="strict"
        )
        common = {
            "cluster_mode": cl_mode,
            "angle_mode": "strict",
            "pids": pids,
            "refs": refs,
            "needs_audit_policy": "keep_orig",
        }

        arms_out: dict[str, Any] = {}
        for arm_lbl, pname, h, p_cps, d_cps in MAIN_POLICIES:
            dev_arm = dev_info["by_arm"][arm_lbl]
            t_val = float(dev_arm["wp19_frozen_tau"])
            sub_p = [s[:h] for s in paths]
            sub_s = [w[:h] for w in scores]
            pre = pre8 if h == 8 else pre6
            mats = _build_cum_matrices(sub_p, h)
            pol = PolicySpec(pname, p_cps, h, het_tier1_agree=het_flag, shrink_m=1.0)
            cfg = DecisionConfig(tau=t_val)

            par_g = evaluate_policy_grid_p0(
                sub_p, sub_s, p_cps, h, [t_val], pname, het_tier1_agree=het_flag, precomputed=pre, **common
            )
            ser_g = evaluate_safe_parallel_grid(
                sub_p,
                sub_s,
                [t_val],
                parent_policy_name=pname,
                horizon=h,
                parent_checkpoints=p_cps,
                checkable_depths=d_cps,
                max_batch_size=None,
                het_tier1_agree=het_flag,
                precomputed=pre,
                verify_against_serial=False,
                **common,
            )
            _assert_zero_mm(f"{pname_pool}/{arm_lbl}/serial_vs_parent", _count_grid_mismatches(ser_g, par_g))
            ek_1d = np.asarray(ser_g["exit_k"][0], dtype=np.int32)
            edges = build_fixed_schedule_edge_matrices(ek_1d, h, lat_matrix=mats["lat_mat"])
            ser_sum = _summarize_adaptive_at_tau(ser_g, 0, mats)

            by_b: dict[str, Any] = {}
            for b_cap in (2, 4):
                p2_g = evaluate_safe_parallel_grid(
                    sub_p,
                    sub_s,
                    [t_val],
                    parent_policy_name=pname,
                    horizon=h,
                    parent_checkpoints=p_cps,
                    checkable_depths=d_cps,
                    max_batch_size=b_cap,
                    het_tier1_agree=het_flag,
                    precomputed=pre,
                    verify_against_serial=True,
                    **common,
                )
                _assert_zero_mm(
                    f"{pname_pool}/{arm_lbl}/B{b_cap}_vs_serial",
                    _count_grid_mismatches(p2_g, ser_g, check_calls_tok=True),
                    check_calls_tok=True,
                )
                p2_sum = _summarize_adaptive_at_tau(p2_g, 0, mats)
                psafe_sum = _evaluate_protocol_safe_static_at_tau(
                    horizon=h,
                    pol=pol,
                    cfg=cfg,
                    d_cps=d_cps,
                    max_batch_size=b_cap,
                    exit_k_1d=ek_1d,
                    mats=mats,
                    paths=sub_p,
                    scores=sub_s,
                    cluster_mode=cl_mode,
                    precomputed=pre,
                    label=f"{pname_pool}/{arm_lbl}",
                )

                f_wait = _solve_and_summarize_frontier(
                    ek_1d,
                    mats,
                    h,
                    b_cap,
                    edges=edges,
                    cost_edge_key="extra_calls",
                    obj_edge_key="wait_s",
                    cost_metric_key="extra_calls_exact",
                    obj_metric_key="wait_mean_s_exact",
                    p2_target_obj=p2_sum["wait_mean_s_exact"],
                    serial_denom_for_pct=p2_sum["mean_k_used_exact"],
                    eps_caps=(0.0, 0.02, 0.05),
                    do_enum_check=True,
                )
                f_rounds = _solve_and_summarize_frontier(
                    ek_1d,
                    mats,
                    h,
                    b_cap,
                    edges=edges,
                    cost_edge_key="extra_calls",
                    obj_edge_key="rounds",
                    cost_metric_key="extra_calls_exact",
                    obj_metric_key="mean_rounds_exact",
                    p2_target_obj=p2_sum["mean_rounds_exact"],
                    serial_denom_for_pct=p2_sum["mean_k_used_exact"],
                    eps_caps=(0.0, 0.02, 0.05),
                    do_enum_check=True,
                )

                dev_transfer: dict[str, Any] = {}
                dev_by_eps = dev_arm["wp19_dev_frozen"]["by_B"][f"B{b_cap}"]["by_eps"]
                for eps in STAGE2_EPS_CAPS:
                    e_lbl = _eps_label(eps)
                    d_sched = tuple(dev_by_eps[e_lbl]["schedule_711_rounds"])
                    dm = _eval_fixed_schedule_metrics(ek_1d, mats, h, d_sched)
                    dev_transfer[e_lbl] = {
                        **{k: v for k, v in dm.items() if not k.endswith("_exact")},
                        "delta_wait_mean_s_vs_p2": round(dm["wait_mean_s_exact"] - p2_sum["wait_mean_s_exact"], 4),
                        "delta_wait_p95_s_vs_p2": round(dm["wait_p95_s"] - p2_sum["wait_p95_s"], 4),
                        "delta_rounds_vs_p2": round(dm["mean_rounds_exact"] - p2_sum["mean_rounds_exact"], 4),
                    }

                by_b[f"B{b_cap}"] = {
                    "B": b_cap,
                    "p2_safe": {k: v for k, v in p2_sum.items() if not k.endswith("_exact")},
                    "protocol_safe_static": {k: v for k, v in psafe_sum.items() if not k.endswith("_exact")},
                    "dev_frozen_transfer": dev_transfer,
                    "eval_pareto_wait_s": _compact_frontier_json(f_wait),
                    "eval_pareto_rounds": _compact_frontier_json(f_rounds),
                }

            arms_out[arm_lbl] = {
                "arm": arm_lbl,
                "policy": pname,
                "horizon": h,
                "frozen_tau_idx": int(dev_arm["wp19_frozen_idx"]),
                "frozen_tau": t_val,
                "serial_td": {k: v for k, v in ser_sum.items() if not k.endswith("_exact")},
                "by_B": by_b,
            }

        pools_out[pname_pool] = {
            "pool": pname_pool,
            **lat_audit,
            "all_latencies_non_null": True,
            "het_tier1_agree": het_flag,
            "cluster_mode": cl_mode,
            "arms": arms_out,
        }
    return pools_out


def _run_part3_k32(
    fpols: Mapping[str, Mapping[str, Any]],
    full8_serial_tau: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Part 3: High-Budget Real Queue K32_Extension-60 across H in {8, 16, 32}, B in {2, 4, 8}."""
    print("[Part 3] K32_Extension-60 (H in {8,16,32}, B in {2,4,8}, 6 policies, 3 strata)...", flush=True)
    s2_man = json.loads((STAGE2_DATA_DIR / "stage2_datasets_manifest.json").read_text(encoding="utf-8"))
    hi_ids = set(s2_man["k32_extension_ids"]["high_roi_hard_math"])
    lo_ids = set(s2_man["k32_extension_ids"]["low_roi_easy_math"])
    all_ids = hi_ids | lo_ids

    q_k32 = _load_stage2_queue_strict(
        "Math_Omni_Disjoint",
        "qwen_prm_scores.jsonl",
        k_max=32,
        het_interleave=True,
        prob_subset=all_ids,
        extra_trace_path=STAGE2_TRACES_DIR / "K32_Extension" / "traces_k32.jsonl",
        extra_score_path=STAGE2_TRACES_DIR / "K32_Extension" / "qwen_prm_scores.jsonl",
    )
    if len(q_k32["paths"]) != 60 or int(q_k32["integrity"].get("n_violations", -1)) != 0:
        raise AssertionError(f"Unexpected K32_Extension state: {q_k32['integrity']}")
    lat_audit = _assert_all_latencies_non_null(q_k32["paths"], label="K32_Extension", horizon=32)

    pids = q_k32["pids"]
    refs = q_k32["refs"]
    hi_mask = np.asarray([pid in hi_ids for pid in pids], dtype=bool)
    lo_mask = np.asarray([pid in lo_ids for pid in pids], dtype=bool)
    all_mask = np.ones(len(pids), dtype=bool)
    if int(np.sum(hi_mask)) != 30 or int(np.sum(lo_mask)) != 30:
        raise AssertionError("Expected 30 Hard_30 and 30 Easy_30 problems")

    strata_defs: tuple[tuple[str, np.ndarray], ...] = (
        ("Combined_60", all_mask),
        ("Hard_30", hi_mask),
        ("Easy_30", lo_mask),
    )

    by_horizon: dict[str, Any] = {}
    tsv_rows: list[dict[str, Any]] = []
    full_equiv_checks: dict[str, Any] = {}

    for h in (8, 16, 32):
        sub_p = [seq[:h] for seq in q_k32["paths"]]
        sub_s = [sc[:h] for sc in q_k32["scores"]]
        pre_h = precompute_full_depth_states(sub_p, sub_s, h, cluster_mode="v2_online", angle_mode="strict")
        mats_all = _build_cum_matrices(sub_p, h)
        p_cps = tuple(range(2, h + 1, 2))
        d_cps = tuple(range(2, h + 1))
        common = {
            "cluster_mode": "v2_online",
            "angle_mode": "strict",
            "pids": pids,
            "refs": refs,
            "needs_audit_policy": "keep_orig",
        }

        # Verify Full vs Exact_Stop equivalence under T_D at k6tau and k8tau
        for tname, tv in (
            ("k6tau", float(fpols["K6"]["parent_tau_val"])),
            ("k8tau", float(fpols["K8"]["parent_tau_val"])),
        ):
            ex_g = evaluate_safe_parallel_grid(
                sub_p, sub_s, [tv], parent_policy_name="Exact_Stop", horizon=h,
                parent_checkpoints=p_cps, checkable_depths=d_cps, max_batch_size=None,
                het_tier1_agree=True, precomputed=pre_h, verify_against_serial=False, **common,
            )
            fu_g = evaluate_safe_parallel_grid(
                sub_p, sub_s, [tv], parent_policy_name="Full", horizon=h,
                parent_checkpoints=(h,), checkable_depths=d_cps, max_batch_size=None,
                het_tier1_agree=True, precomputed=pre_h, verify_against_serial=False, **common,
            )
            full_equiv_checks[f"H{h}_{tname}"] = bool(
                np.array_equal(ex_g["exit_k"], fu_g["exit_k"])
                and np.array_equal(ex_g["acc"], fu_g["acc"])
                and np.array_equal(ex_g["corr"], fu_g["corr"])
            )
            if not full_equiv_checks[f"H{h}_{tname}"]:
                raise AssertionError(f"Expected Full==Exact_Stop under T_D at H={h} {tname}")

        pol_specs: list[tuple[str, str, tuple[int, ...], float]] = [
            ("P", "P", p_cps, float(fpols["P"]["parent_tau_val"])),
            ("S", "S", p_cps, float(fpols["S"]["parent_tau_val"])),
            ("K2_then_Exact", "K2_then_Exact_Stop", p_cps, float(fpols["K2_then_Exact8"]["parent_tau_val"])),
            ("Exact_Stop_k6tau", "Exact_Stop", p_cps, float(fpols["K6"]["parent_tau_val"])),
            ("Exact_Stop_k8tau", "Exact_Stop", p_cps, float(fpols["K8"]["parent_tau_val"])),
            ("FullH", "Full", (h,), full8_serial_tau),
        ]

        policies_out: dict[str, Any] = {}
        for p_lbl, pname, cps, t_val in pol_specs:
            pol = PolicySpec(pname, cps, h, het_tier1_agree=True, shrink_m=1.0)
            cfg = DecisionConfig(tau=t_val)
            par_g = evaluate_policy_grid_p0(
                sub_p, sub_s, cps, h, [t_val], pname, het_tier1_agree=True, precomputed=pre_h, **common
            )
            ser_g = evaluate_safe_parallel_grid(
                sub_p,
                sub_s,
                [t_val],
                parent_policy_name=pname,
                horizon=h,
                parent_checkpoints=cps,
                checkable_depths=d_cps,
                max_batch_size=None,
                het_tier1_agree=True,
                precomputed=pre_h,
                verify_against_serial=False,
                **common,
            )
            _assert_zero_mm(f"K32_H{h}/{p_lbl}/serial_vs_parent", _count_grid_mismatches(ser_g, par_g))

            by_b: dict[str, Any] = {}
            for b_cap in (2, 4, 8):
                p2_g = evaluate_safe_parallel_grid(
                    sub_p,
                    sub_s,
                    [t_val],
                    parent_policy_name=pname,
                    horizon=h,
                    parent_checkpoints=cps,
                    checkable_depths=d_cps,
                    max_batch_size=b_cap,
                    het_tier1_agree=True,
                    precomputed=pre_h,
                    verify_against_serial=True,
                    **common,
                )
                _assert_zero_mm(
                    f"K32_H{h}/{p_lbl}/B{b_cap}_vs_serial",
                    _count_grid_mismatches(p2_g, ser_g, check_calls_tok=True),
                    check_calls_tok=True,
                )

                # Protocol-safe static checked on ALL 60 problems first
                psafe_all = _evaluate_protocol_safe_static_at_tau(
                    horizon=h,
                    pol=pol,
                    cfg=cfg,
                    d_cps=d_cps,
                    max_batch_size=b_cap,
                    exit_k_1d=np.asarray(ser_g["exit_k"][0], dtype=np.int32),
                    mats=mats_all,
                    paths=sub_p,
                    scores=sub_s,
                    precomputed=pre_h,
                    label=f"K32_H{h}/{p_lbl}",
                )
                psafe_sched = tuple(psafe_all["schedule"])

                strata_out: dict[str, Any] = {}
                for s_name, s_mask in strata_defs:
                    ek_s = np.asarray(ser_g["exit_k"][0, s_mask], dtype=np.int32)
                    mats_s = _slice_mats(mats_all, s_mask)
                    p2_sum = _summarize_adaptive_at_tau(p2_g, 0, mats_all, prob_mask=s_mask)
                    ser_sum = _summarize_adaptive_at_tau(ser_g, 0, mats_all, prob_mask=s_mask)
                    psafe_s = _eval_fixed_schedule_metrics(ek_s, mats_s, h, psafe_sched)
                    if int(psafe_s["total_extra_calls"]) != 0:
                        raise AssertionError(f"Non-zero extra calls in {s_name} for protocol-safe static")

                    edges_s = build_fixed_schedule_edge_matrices(
                        ek_s, h, lat_matrix=mats_s["lat_mat"], cum_cost_matrix=mats_s["cum_tok"]
                    )
                    do_enum = h <= 8
                    f_wait = _solve_and_summarize_frontier(
                        ek_s,
                        mats_s,
                        h,
                        b_cap,
                        edges=edges_s,
                        cost_edge_key="extra_calls",
                        obj_edge_key="wait_s",
                        cost_metric_key="extra_calls_exact",
                        obj_metric_key="wait_mean_s_exact",
                        p2_target_obj=p2_sum["wait_mean_s_exact"],
                        serial_denom_for_pct=p2_sum["mean_k_used_exact"],
                        eps_caps=(0.0, 0.02, 0.05),
                        do_enum_check=do_enum,
                    )
                    f_rounds = _solve_and_summarize_frontier(
                        ek_s,
                        mats_s,
                        h,
                        b_cap,
                        edges=edges_s,
                        cost_edge_key="extra_calls",
                        obj_edge_key="rounds",
                        cost_metric_key="extra_calls_exact",
                        obj_metric_key="mean_rounds_exact",
                        p2_target_obj=p2_sum["mean_rounds_exact"],
                        serial_denom_for_pct=p2_sum["mean_k_used_exact"],
                        eps_caps=(0.0, 0.02, 0.05),
                        do_enum_check=do_enum,
                    )
                    f_tok_wait = _solve_and_summarize_frontier(
                        ek_s,
                        mats_s,
                        h,
                        b_cap,
                        edges=edges_s,
                        cost_edge_key="extra_cost",
                        obj_edge_key="wait_s",
                        cost_metric_key="extra_tok_exact",
                        obj_metric_key="wait_mean_s_exact",
                        p2_target_obj=p2_sum["wait_mean_s_exact"],
                        serial_denom_for_pct=p2_sum["mean_tok_exact"],
                        eps_caps=(0.0,),
                        do_enum_check=do_enum,
                        tol=1e-6,
                    )

                    em_w = f_wait["overshoot_price_to_match"]
                    em_tw = f_tok_wait["overshoot_price_to_match"]
                    for f_lbl, f_obj in (
                        ("extra_calls_vs_wait_s", f_wait),
                        ("extra_calls_vs_rounds", f_rounds),
                        ("extra_tokens_vs_wait_s", f_tok_wait),
                    ):
                        for pt in f_obj["frontier"]:
                            tsv_rows.append({
                                "horizon": h,
                                "policy": p_lbl,
                                "tau": f"{t_val:.6f}",
                                "B": b_cap,
                                "stratum": s_name,
                                "n_problems": int(np.sum(s_mask)),
                                "frontier_type": f_lbl,
                                "point_idx": pt["point_idx"],
                                "schedule": pt["schedule_str"],
                                "n_steps_full": pt["n_steps_full"],
                                "calls_dispatched": pt["calls_dispatched"],
                                "extra_calls": pt["extra_calls"],
                                "extra_calls_pct_serial": pt["extra_calls_pct_serial"],
                                "mean_tok": pt["mean_tok"],
                                "serial_mean_tok": pt["serial_mean_tok"],
                                "extra_tok": pt["extra_tok"],
                                "extra_tok_pct": pt["extra_tok_pct"],
                                "mean_rounds": pt["mean_rounds"],
                                "wait_mean_s": pt["wait_mean_s"],
                                "wait_p95_s": pt["wait_p95_s"],
                                "p2_mean_k_used": p2_sum["mean_k_used"],
                                "p2_mean_rounds": p2_sum["mean_rounds"],
                                "p2_wait_mean_s": p2_sum["wait_mean_s"],
                                "p2_wait_p95_s": p2_sum["wait_p95_s"],
                                "delta_wait_mean_s_vs_p2": round(
                                    pt["wait_mean_s_exact"] - p2_sum["wait_mean_s_exact"], 4
                                ),
                                "delta_wait_p95_s_vs_p2": round(pt["wait_p95_s"] - p2_sum["wait_p95_s"], 4),
                                "delta_rounds_vs_p2": round(
                                    pt["mean_rounds_exact"] - p2_sum["mean_rounds_exact"], 4
                                ),
                                "eps_match_wait_calls": em_w["eps_match"] if em_w["eps_match"] is not None else "NA",
                                "eps_match_wait_pct": (
                                    em_w["eps_match_pct_of_serial"]
                                    if em_w["eps_match_pct_of_serial"] is not None
                                    else "NA"
                                ),
                                "eps_match_wait_tok_pct": (
                                    em_tw["eps_match_pct_of_serial"]
                                    if em_tw["eps_match_pct_of_serial"] is not None
                                    else "NA"
                                ),
                            })

                    strata_out[s_name] = {
                        "n_problems": int(np.sum(s_mask)),
                        "serial_td": {k: v for k, v in ser_sum.items() if not k.endswith("_exact")},
                        "p2_safe": {k: v for k, v in p2_sum.items() if not k.endswith("_exact")},
                        "protocol_safe_static": {
                            **{k: v for k, v in psafe_s.items() if not k.endswith("_exact")},
                            "k_min_wc": psafe_all["k_min_wc"],
                        },
                        "eval_pareto_wait_s": _compact_frontier_json(f_wait),
                        "eval_pareto_rounds": _compact_frontier_json(f_rounds),
                        "eval_pareto_tokens_wait_s": _compact_frontier_json(f_tok_wait),
                    }

                by_b[f"B{b_cap}"] = {
                    "B": b_cap,
                    "protocol_safe_static_schedule": list(psafe_sched),
                    "protocol_safe_static_k_min_wc": psafe_all["k_min_wc"],
                    "protocol_safe_static_extra_calls_all60": 0,
                    "strata": strata_out,
                }

            policies_out[p_lbl] = {
                "policy_label": p_lbl,
                "policy_name": pname,
                "parent_checkpoints": list(cps),
                "tau": t_val,
                "by_B": by_b,
            }

        by_horizon[f"H{h}"] = {
            "horizon": h,
            "full_horizon_mean_wait_max_s": {
                s_name: round(
                    float(
                        np.mean([
                            max(float(tr["latency_s"]) for tr in seq)
                            for seq, m in zip(sub_p, s_mask, strict=True)
                            if m
                        ])
                    ),
                    4,
                )
                for s_name, s_mask in strata_defs
            },
            "policies": policies_out,
        }

    k32_out = {
        **lat_audit,
        "all_latencies_non_null": True,
        "strata_counts": {"Combined_60": 60, "Hard_30": 30, "Easy_30": 30},
        "fullh_note": (
            f"FullH uses DevMath-711 Full8 serial_td frozen threshold tau={full8_serial_tau:.6f} "
            f"(idx=29 under alpha=0.15, M=320, <=0.65xK8); Full at k6tau/k8tau is mathematically "
            "identical to Exact_Stop_k6tau/Exact_Stop_k8tau under T_D (verified below)."
        ),
        "full_equals_exact_stop_under_td_verified": full_equiv_checks,
        "by_horizon": by_horizon,
    }
    return k32_out, tsv_rows


def _build_compact_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extract compact executive summary JSON highlighting Pilot-300 same-B, Stage-2, and K32."""
    p1 = payload["part1_pilot300"]
    reg_a_19 = p1["regime_a"]["wp19_dev_frozen"]
    reg_b = p1["regime_b_20split_gid_bootstrap"]

    p3_reg_a_hl: dict[str, Any] = {}
    p3_reg_b_hl: dict[str, Any] = {}
    p3_named_b4: dict[str, Any] = {}
    for arm in ("P", "S", "K2_then_Exact8", "K6"):
        p3_reg_a_hl[arm] = {}
        for b_key in ("B2", "B4"):
            bd = reg_a_19[arm]["by_B"][b_key]
            fw = bd["pareto_frontiers"]["extra_calls_vs_wait_s"]
            fu = bd["pareto_frontiers"]["extra_usd_lower_vs_wait_s"]
            p3_reg_a_hl[arm][b_key] = {
                "p2_wait_mean_s": bd["p2_safe"]["wait_mean_s"],
                "p2_wait_p95_s": bd["p2_safe"]["wait_p95_s"],
                "p2_rounds": bd["p2_safe"]["mean_rounds"],
                "protocol_safe_static": bd["protocol_safe_static"]["schedule_str"],
                "psafe_wait_mean_s": bd["protocol_safe_static"]["wait_mean_s"],
                "dev_frozen_eps0_sched": bd["dev_frozen_schedules"]["0"]["primary_711_rounds"]["schedule_str"],
                "dev_frozen_eps0_wait_mean_s": bd["dev_frozen_schedules"]["0"]["primary_711_rounds"]["wait_mean_s"],
                "dev_frozen_eps0_extra_calls": bd["dev_frozen_schedules"]["0"]["primary_711_rounds"]["extra_calls"],
                "eval_best_ze_sched": fw["best_zero_extra"]["schedule_str"],
                "eval_best_ze_wait_mean_s": fw["best_zero_extra"]["wait_mean_s"],
                "eps_match_calls": fw["overshoot_price_to_match"]["eps_match"],
                "eps_match_pct_serial": fw["overshoot_price_to_match"]["eps_match_pct_of_serial"],
                "eps_match_sched": fw["overshoot_price_to_match"]["matched_schedule_str"],
                "eps_match_usd_lower": fu["overshoot_price_to_match"]["eps_match"],
            }
        p3_named_b4[arm] = reg_a_19[arm]["by_B"]["B4"]["named_b4_schedule_checks"]

        rb_pc = reg_b[arm]["paired_comparisons"]
        keep_pairs = [
            "p2_safe_batch_B2_vs_dev_frozen_B2_eps0",
            "p2_safe_batch_B2_vs_dev_frozen_B2_eps0.02",
            "p2_safe_batch_B2_vs_dev_frozen_B2_eps0.05",
            "p2_safe_batch_B2_vs_protocol_safe_static_B2",
            "p2_safe_batch_B4_vs_dev_frozen_B4_eps0",
            "p2_safe_batch_B4_vs_dev_frozen_B4_eps0.02",
            "p2_safe_batch_B4_vs_dev_frozen_B4_eps0.05",
            "p2_safe_batch_B4_vs_protocol_safe_static_B4",
            "p2_safe_batch_B4_vs_parent_pair_batch",
            "p2_safe_batch_B4_vs_p2_safe_batch_B2",
        ]
        if arm == "K6":
            keep_pairs.append("p2_safe_batch_B4_vs_fixed_B4_4_1_1")
        else:
            keep_pairs.extend(["p2_safe_batch_B4_vs_fixed_B4_2_3_1_1_1", "p2_safe_batch_B4_vs_fixed_B4_2_4_1_1"])
        p3_reg_b_hl[arm] = {
            pk: {
                "n_jf": rb_pc[pk]["n_jointly_feasible_splits"],
                "jf": rb_pc[pk]["jointly_feasible"],
                "full20": rb_pc[pk]["full_stream_20splits"],
            }
            for pk in keep_pairs
        }

    # Stage-2 highlights
    st2_hl: dict[str, Any] = {}
    for pool_name, pdata in payload["part2_stage2_multidomain"].items():
        st2_hl[pool_name] = {}
        for arm in ("P", "S", "K2_then_Exact8", "K6"):
            st2_hl[pool_name][arm] = {}
            for b_key in ("B2", "B4"):
                bd = pdata["arms"][arm]["by_B"][b_key]
                fw = bd["eval_pareto_wait_s"]
                st2_hl[pool_name][arm][b_key] = {
                    "p2_wait_s": bd["p2_safe"]["wait_mean_s"],
                    "p2_wait_p95_s": bd["p2_safe"]["wait_p95_s"],
                    "p2_rounds": bd["p2_safe"]["mean_rounds"],
                    "psafe_sched": bd["protocol_safe_static"]["schedule_str"],
                    "psafe_wait_s": bd["protocol_safe_static"]["wait_mean_s"],
                    "eval_ze_sched": fw["best_zero_extra"]["schedule_str"],
                    "eval_ze_wait_s": fw["best_zero_extra"]["wait_mean_s"],
                    "eval_eps002_wait_s": fw["picks"]["eps_0.02"]["wait_mean_s"],
                    "eval_eps005_wait_s": fw["picks"]["eps_0.05"]["wait_mean_s"],
                    "eps_match_calls": fw["overshoot_price_to_match"]["eps_match"],
                    "eps_match_pct": fw["overshoot_price_to_match"]["eps_match_pct_of_serial"],
                    "eps_match_sched": fw["overshoot_price_to_match"]["matched_schedule_str"],
                }

    # K32 H=8, 16, 32 Combined_60 highlights
    k32_hl: dict[str, Any] = {}
    for h_key, hd in payload["part3_k32_extension"]["by_horizon"].items():
        k32_hl[h_key] = {}
        for p_lbl, pd in hd["policies"].items():
            k32_hl[h_key][p_lbl] = {}
            for b_key in ("B2", "B4", "B8"):
                st = pd["by_B"][b_key]["strata"]["Combined_60"]
                fw = st["eval_pareto_wait_s"]
                ftw = st["eval_pareto_tokens_wait_s"]
                k32_hl[h_key][p_lbl][b_key] = {
                    "p2_wait_s": st["p2_safe"]["wait_mean_s"],
                    "p2_wait_p95_s": st["p2_safe"]["wait_p95_s"],
                    "p2_rounds": st["p2_safe"]["mean_rounds"],
                    "psafe_sched": st["protocol_safe_static"]["schedule_str"],
                    "psafe_wait_s": st["protocol_safe_static"]["wait_mean_s"],
                    "eval_ze_wait_s": fw["best_zero_extra"]["wait_mean_s"],
                    "eval_eps002_wait_s": fw["picks"]["eps_0.02"]["wait_mean_s"],
                    "eval_eps005_wait_s": fw["picks"]["eps_0.05"]["wait_mean_s"],
                    "eval_unconstrained_wait_s": fw["picks"]["unconstrained"]["wait_mean_s"],
                    "eps_match_calls": fw["overshoot_price_to_match"]["eps_match"],
                    "eps_match_pct_serial": fw["overshoot_price_to_match"]["eps_match_pct_of_serial"],
                    "matched_extra_tok_pct": fw["overshoot_price_to_match"]["matched_metrics"]["extra_tok_pct"],
                    "eps_match_tok_frontier_pct": ftw["overshoot_price_to_match"]["eps_match_pct_of_serial"],
                }

    return {
        "schema_version": "wp19_p0_fair_pareto_summary_v1",
        "generated_utc": payload["generated_utc"],
        "git_head": payload["git_head"],
        "elapsed_s": payload["elapsed_s"],
        "dev_frozen_selection_objective": payload["devmath711_selection"]["selection_objective_note"],
        "pilot300_same_b_regime_a_wp19": p3_reg_a_hl,
        "pilot300_named_b4_checks_wp19": p3_named_b4,
        "pilot300_same_b_regime_b_ci95": p3_reg_b_hl,
        "stage2_multidomain_highlights": st2_hl,
        "k32_combined60_highlights": k32_hl,
        "invariance_and_zero_extra_assertions": payload["invariance_and_zero_extra_assertions"],
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dev_info, p4_payload = _load_and_verify_dev_frozen()
    p3_audit, p3_pool = _audit_pilot300_2400_traces()

    part1, p3_tsv_rows = _run_part1_pilot300(dev_info, p3_audit, p3_pool)
    part2 = _run_part2_stage2(dev_info)
    part3, k32_tsv_rows = _run_part3_k32(
        p4_payload["frozen_devmath711_thresholds"]["policies"],
        float(dev_info["full8_serial_td_tau_val"]),
    )

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload: dict[str, Any] = {
        "schema_version": "wp19_p0_fair_pareto_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": elapsed_s,
        "provenance": build_provenance_manifest(
            code_paths=[
                __file__,
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "adaptive_parallel_laws.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "safe_parallel.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "certification.py",
            ],
            input_paths={
                "p4_generalization": P4_JSON_PATH,
                "pilot300_traces": PILOT_TRACES_PATH,
                "pilot300_lock": PILOT_LOCK_PATH,
                "pilot300_s2b": PILOT_PRM_DIR / "pilot300_stage2b_scores.jsonl",
                "stage2_manifest": STAGE2_DATA_DIR / "stage2_datasets_manifest.json",
                "k32_traces": STAGE2_TRACES_DIR / "K32_Extension" / "traces_k32.jsonl",
            },
            config={
                "alpha": ALPHA,
                "budget_frac": BUDGET_FRAC,
                "n_hypotheses": N_HYP,
                "n_boot": N_BOOT,
                "eps_caps": [_eps_label(e) for e in EPS_CAPS],
                "enum_tol": ENUM_TOL,
            },
            seeds={"main_seed": SEED, "gid_split_seeds": list(range(20))},
        ),
        "invariance_and_zero_extra_assertions": {
            "dp_vs_full_enumeration_max_tol": ENUM_TOL,
            "all_dp_vs_enum_checks_passed": True,
            "all_p2_decision_parity_checks_passed": True,
            "all_protocol_safe_static_extra_calls": 0,
            "devmath711_protocol_safe_checked_problems": 711,
            "pilot300_protocol_safe_checked_cells": "40_taus_x_300_probs_x_4_arms_x_2_B",
            "stage2_protocol_safe_checked_pools": 10,
            "k32_protocol_safe_checked_problems": 60,
            "upstream_boundary_witness_note": (
                "adaptive_parallel_laws.py::_collect_boundary_nonhalted_prefixes places mass front-loaded "
                "and omits next_parent - next_d shifts, causing raw compute_protocol_safe_static_schedule "
                "to overestimate safe batch on P (e.g. tau=0.259829 u=4 returns [2,1,1,2,1,1], overshooting "
                "DevMath-711 prob 72/78 at k=5, and t_i=22..35). Passing purely data-independent banded "
                "synthetic prefixes via observed_nonhalted_prefixes yields 0 extra calls across 100% cells "
                "without modifying adaptive_parallel_laws.py."
            ),
        },
        "devmath711_selection": dev_info,
        "part1_pilot300": part1,
        "part2_stage2_multidomain": part2,
        "part3_k32_extension": part3,
    }

    p3_fields = [
        "threshold_regime",
        "arm",
        "tau_idx",
        "tau",
        "B",
        "frontier_type",
        "point_idx",
        "schedule",
        "n_steps_full",
        "calls_dispatched",
        "extra_calls",
        "extra_calls_pct_serial",
        "extra_usd_lower",
        "extra_usd_mid",
        "extra_tok_pct",
        "mean_rounds",
        "wait_mean_s",
        "wait_p95_s",
        "p2_mean_k_used",
        "p2_mean_rounds",
        "p2_wait_mean_s",
        "p2_wait_p95_s",
        "delta_wait_mean_s_vs_p2",
        "delta_wait_p95_s_vs_p2",
        "delta_rounds_vs_p2",
        "eps_match_wait_calls",
        "eps_match_wait_pct",
    ]
    k32_fields = [
        "horizon",
        "policy",
        "tau",
        "B",
        "stratum",
        "n_problems",
        "frontier_type",
        "point_idx",
        "schedule",
        "n_steps_full",
        "calls_dispatched",
        "extra_calls",
        "extra_calls_pct_serial",
        "mean_tok",
        "serial_mean_tok",
        "extra_tok",
        "extra_tok_pct",
        "mean_rounds",
        "wait_mean_s",
        "wait_p95_s",
        "p2_mean_k_used",
        "p2_mean_rounds",
        "p2_wait_mean_s",
        "p2_wait_p95_s",
        "delta_wait_mean_s_vs_p2",
        "delta_wait_p95_s_vs_p2",
        "delta_rounds_vs_p2",
        "eps_match_wait_calls",
        "eps_match_wait_pct",
        "eps_match_wait_tok_pct",
    ]

    _write_json_strict(OUT_DIR / "p0_fair_pareto.json", payload)
    _write_tsv(OUT_DIR / "p0_pilot300_frontier.tsv", p3_tsv_rows, p3_fields)
    _write_tsv(OUT_DIR / "p0_k32_frontier.tsv", k32_tsv_rows, k32_fields)
    _write_json_strict(OUT_DIR / "p0_summary.json", _build_compact_summary(payload))
    print(f"WP19 P0 fair Pareto audit completed in {elapsed_s}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
