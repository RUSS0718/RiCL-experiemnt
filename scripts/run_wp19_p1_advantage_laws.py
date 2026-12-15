"""WP19 P1: Adaptive Parallelism Advantage Laws, Mechanism Synthesis, Tier-2 H<=64 Scaling & P2 Readiness.

Strictly offline (0 API / 0 GPU) and strictly read-only on:
  - ``results/track2-frozen200/``
  - ``results/pact_wp18/pilot300/`` (never touches ``pilot300_reserve_1996.jsonl``)
  - ``results/pact_wp17/``
  - ``docs/WP19_FOLLOW_UP.md``

Does NOT launch collection; relies on upstream banded survival witness fix in ``adaptive_parallel_laws.py``.
Persists ALL outputs as compact structured JSON and TSV under
``results/pact_wp19/p1_advantage_laws/``:
  - ``p1_advantage_laws.json``
  - ``p1_regime_table.tsv``
  - ``p1_horizon_scaling.tsv``
  - ``p1_summary.json``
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import nct, norm, pearsonr, spearmanr
from scipy.stats import t as student_t

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    DecisionConfig,
    PolicySpec,
    assemble_trace_paths,
    build_fixed40_grid,
    build_fixed_schedule_edge_matrices,
    compute_overshoot_price_to_match,
    compute_prefix_margin_profile,
    compute_protocol_safe_static_schedule,
    decompose_adaptive_vs_static_advantage,
    load_raw_score_rows,
    run_empirical_kernel_high_horizon_scaling,
    select_best_fixed_under_cap,
    solve_exact_fixed_schedule_pareto_dp,
)
from ricl_experiment.pact.adaptive_parallel_laws import (
    _normalize_batch_wait,
    _resample_pool_to_horizon,
)
from ricl_experiment.pact.certification import build_provenance_manifest
from ricl_experiment.pact.safe_parallel import (
    precompute_full_depth_states,
    simulate_fixed_batch_schedule_path,
    simulate_safe_parallel_path,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp17_stage2_eval import STAGE2_DATA_DIR, STAGE2_TRACES_DIR
from scripts.run_wp18_18_0_grading_audit import _build_graded_seq, _grade_seq_traces
from scripts.run_wp18_issue85_p0_audit import _load_pilot300_bundle, _write_json
from scripts.run_wp18_issue85_p1_dev import load_devmath711_strict
from scripts.run_wp19_e8_historical_check import _load_stage2_queue_strict
from scripts.run_wp19_p4_generalization import (
    GPQA_DIR,
    GPQA_META_PATH,
    GPQA_S2B_PATH,
    PAIRED_571_COHORTS,
    _build_canonical_nonmath_pool,
    _build_prm_free_pool,
    _load_stage2_with_official_splits,
    _normalize_hotpot_qa,
    _normalize_mcq_letter,
)
from scripts.wp17_common import load_all_diagnostic_cohorts, load_jsonl

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "p1_advantage_laws"
P4_JSON_PATH = REPO_ROOT / "results" / "pact_wp19" / "p4_generalization" / "p4_generalization.json"
N_WORKERS = min(8, os.cpu_count() or 1)
TIER2_HORIZONS: tuple[int, ...] = (8, 16, 24, 32, 48, 64)
TIER2_BATCH_CAPS: tuple[int, ...] = (2, 4, 8)
TIER2_SEED = 20261230

# Global worker cache for Tier-2 resampled pools (avoids re-pickling PrefixState maps per task)
_WORKER_CTX: dict[str, Any] = {}


def _zero_latency(_tr: Mapping[str, Any]) -> float:
    return 0.0


def _sched_str(sched: Sequence[int]) -> str:
    return "+".join(str(int(x)) for x in sched)


def _rf(val: float | None, ndigits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def _derive_sched_for_b(base_info: Mapping[str, Any], b_cap: int) -> dict[str, Any]:
    """Derive exact protocol-safe static schedule for ``b_cap`` from ``max_batch_size=H`` base."""
    h = int(base_info["horizon"])
    per_depth = base_info["per_depth_safe_step"]
    sched: list[int] = []
    pos = 0
    while pos < h:
        unclipped = int(per_depth[pos]["unclipped_safe_step"])
        step = min(int(b_cap), max(1, unclipped))
        sched.append(step)
        pos += step
    return {"schedule": sched, "k_min_wc": int(base_info["k_min_wc"])}


def _static_schedule_worker(
    key: tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool],
) -> tuple[tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool], dict[str, Any]]:
    h, pname, p_cps, d_cps, tau_val, het = key
    pol = PolicySpec(pname, p_cps, h, het_tier1_agree=het, shrink_m=1.0)
    cfg = DecisionConfig(tau=float(tau_val))
    info = compute_protocol_safe_static_schedule(
        h,
        pol,
        cfg,
        checkable_depths=d_cps,
        max_batch_size=h,
        slot2_distinct_family=het,
        exact_tie_aware=False,
    )
    # Strip heavy trace dicts from witnesses to keep IPC minimal
    slim_pd = {
        u: {
            "u": int(d["u"]),
            "t_wc": int(d["t_wc"]),
            "unclipped_safe_step": int(d["unclipped_safe_step"]),
        }
        for u, d in info["per_depth_safe_step"].items()
    }
    return key, {
        "horizon": h,
        "k_min_wc": int(info["k_min_wc"]),
        "per_depth_safe_step": slim_pd,
    }


def _precompute_static_schedules(
    keys: Sequence[tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool]],
) -> dict[tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool], dict[str, Any]]:
    uniq = sorted(set(keys), key=lambda k: (-k[0], k[1], k[4], k[5], k[2], k[3]))
    heavy = [k for k in uniq if k[0] >= 16]
    light = [k for k in uniq if k[0] < 16]
    out: dict[tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool], dict[str, Any]] = {}
    for k in light:
        rk, rval = _static_schedule_worker(k)
        out[rk] = rval
    if heavy:
        if len(heavy) >= 2 and N_WORKERS > 1:
            with ProcessPoolExecutor(max_workers=min(N_WORKERS, len(heavy))) as ex:
                for rk, rval in ex.map(_static_schedule_worker, heavy):
                    out[rk] = rval
        else:
            for k in heavy:
                rk, rval = _static_schedule_worker(k)
                out[rk] = rval
    return out


def _eval_fixed_wait_vec(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    exit_k_1d: np.ndarray,
    horizon: int,
    schedule: Sequence[int],
) -> np.ndarray:
    """Compute exact per-problem wait_s vector for a fixed batch schedule given ``exit_k_1d``."""
    ek = np.asarray(exit_k_1d, dtype=np.int64)
    n_prob = len(paths)
    cum_ends: list[int] = []
    acc = 0
    for b in schedule:
        acc += int(b)
        cum_ends.append(acc)
    if acc != horizon:
        raise ValueError(f"Schedule {schedule} sums to {acc} != {horizon}")

    rnd_sk = np.zeros(horizon + 1, dtype=np.int64)
    for sk in range(1, horizon + 1):
        for r_idx, ce in enumerate(cum_ends, start=1):
            if sk <= ce:
                rnd_sk[sk] = r_idx
                break

    w_cum = np.zeros((n_prob, len(schedule) + 1), dtype=np.float64)
    for p_i, seq in enumerate(paths):
        ks = 0
        ws = 0.0
        for r_idx, b in enumerate(schedule, start=1):
            ke = ks + int(b)
            ws += max(float(_normalize_batch_wait(seq[t])) for t in range(ks, ke))
            w_cum[p_i, r_idx] = ws
            ks = ke
    return w_cum[np.arange(n_prob, dtype=np.int64), rnd_sk[ek]]


def _compute_phi_for_subset(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    horizon: int,
    b_cap: int,
) -> float | None:
    if not paths:
        return None
    full_lat = np.asarray(
        [[float(_normalize_batch_wait(seq[t])) for t in range(horizon)] for seq in paths],
        dtype=np.float64,
    )
    mean_l = float(np.mean(full_lat))
    n_full_b = horizon // b_cap
    if mean_l <= 0.0 or n_full_b < 1:
        return None
    blk = full_lat[:, : n_full_b * b_cap].reshape(len(paths), n_full_b, b_cap)
    return float(np.mean(np.max(blk, axis=2))) / (float(b_cap) * mean_l)


def _verify_latency_completeness(paths: Sequence[Sequence[Mapping[str, Any]]], horizon: int) -> bool:
    for seq in paths:
        if len(seq) < horizon:
            return False
        for t in range(horizon):
            raw = seq[t].get("latency_s")
            if raw is None:
                return False
            val = float(raw)
            if not math.isfinite(val) or val < 0.0:
                return False
    return True


def _assert_decomposition_invariants(label: str, dec: Mapping[str, Any]) -> None:
    if float(dec["max_adapt_identity_err"]) >= 1e-12:
        raise AssertionError(f"{label}: max_adapt_identity_err={dec['max_adapt_identity_err']}")
    if float(dec["max_stat_identity_err"]) >= 1e-12:
        raise AssertionError(f"{label}: max_stat_identity_err={dec['max_stat_identity_err']}")
    if float(dec["max_decomposition_err"]) >= 1e-12:
        raise AssertionError(f"{label}: max_decomposition_err={dec['max_decomposition_err']}")
    if int(dec["protocol_tight_bound_violations"]) != 0:
        raise AssertionError(f"{label}: tight bound violations={dec['protocol_tight_bound_violations']}")
    if int(dec["static_extra_calls_total"]) != 0:
        raise AssertionError(f"{label}: static_extra_calls_total={dec['static_extra_calls_total']}")


def _build_policy_defs_for_horizon(
    h: int,
    fpols: Mapping[str, Any],
    *,
    is_k32: bool,
) -> list[tuple[str, str, int, tuple[int, ...], tuple[int, ...], float]]:
    """Build standard or K32 policy configurations from locked DevMath-711 thresholds."""
    if not is_k32:
        assert h == 8
        taus8 = build_fixed40_grid(8, 1.0)
        return [
            ("P", "P", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), float(fpols["P"]["parent_tau_val"])),
            ("S", "S", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), float(fpols["S"]["parent_tau_val"])),
            (
                "K2_then_Exact",
                "K2_then_Exact_Stop",
                8,
                (2, 4, 6, 8),
                (2, 3, 4, 5, 6, 7, 8),
                float(fpols["K2_then_Exact8"]["parent_tau_val"]),
            ),
            ("Exact_Stop_K6", "Exact_Stop", 6, (2, 4, 6), (2, 3, 4, 5, 6), float(fpols["K6"]["parent_tau_val"])),
            (
                "Exact_Stop_K8",
                "Exact_Stop",
                8,
                (2, 4, 6, 8),
                (2, 3, 4, 5, 6, 7, 8),
                float(fpols["K8"]["parent_tau_val"]),
            ),
            ("FullH", "Full", 8, (8,), (1, 2, 3, 4, 5, 6, 7, 8), float(taus8[0])),
        ]
    taus_h = build_fixed40_grid(h, 1.0)
    p_cps = tuple(range(2, h + 1, 2))
    d_cps = tuple(range(2, h + 1))
    return [
        ("P", "P", h, p_cps, d_cps, float(fpols["P"]["parent_tau_val"])),
        ("S", "S", h, p_cps, d_cps, float(fpols["S"]["parent_tau_val"])),
        ("K2_then_Exact", "K2_then_Exact_Stop", h, p_cps, d_cps, float(fpols["K2_then_Exact8"]["parent_tau_val"])),
        ("Exact_Stop_k6tau", "Exact_Stop", h, p_cps, d_cps, float(fpols["K6"]["parent_tau_val"])),
        ("Exact_Stop_k8tau", "Exact_Stop", h, p_cps, d_cps, float(fpols["K8"]["parent_tau_val"])),
        ("FullH", "Full", h, (h,), tuple(range(1, h + 1)), float(taus_h[0])),
    ]


def _classify_taxonomy(row: Mapping[str, Any]) -> tuple[str, str]:
    dr_s = float(row["delta_r_safe"])
    dr_0 = float(row["delta_r_0"])
    if dr_s >= 0.50 and dr_0 >= 0.25:
        return "Amplification_Zone", "Amplification_Zone"
    if dr_s >= 0.20 and dr_0 > 0.10:
        return "Moderate_Gain_Zone", "Moderate_Gain_Zone"
    if dr_s <= 0.20:
        return "Vanishing_Collapse_Zone", "Pure_Collapse"
    return "Vanishing_Collapse_Zone", "Empirical_Static_Dominated"


def _evaluate_single_regime_cell(
    *,
    pool_name: str,
    pool_group: str,
    is_primary: bool,
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores: Sequence[Sequence[float]],
    pol_lbl: str,
    pname: str,
    h: int,
    p_cps: tuple[int, ...],
    d_cps: tuple[int, ...],
    tau_val: float,
    b_cap: int,
    het: bool,
    cluster_mode: str,
    has_full_latency: bool,
    precomputed: Mapping[int, Any],
    base_static_info: Mapping[str, Any],
    lat_complete_paths: Sequence[Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Evaluate one (pool, horizon, policy, B) cell with exact Pareto DP baselines and assertions."""
    sub_p = [seq[:h] for seq in paths]
    sub_s = [sc[:h] for sc in scores]
    pol = PolicySpec(pname, p_cps, h, het_tier1_agree=het, shrink_m=1.0)
    cfg = DecisionConfig(tau=float(tau_val))
    proto_static = _derive_sched_for_b(base_static_info, b_cap)

    dec = decompose_adaptive_vs_static_advantage(
        sub_p,
        sub_s,
        pol,
        cfg,
        checkable_depths=d_cps,
        max_batch_size=b_cap,
        slot2_distinct_family=het,
        cluster_mode=cluster_mode,
        angle_mode="strict",
        trace_latency_fn=None if has_full_latency else _zero_latency,
        precomputed=precomputed,
        protocol_safe_static=proto_static,
        verify_against_serial=True,
    )
    _assert_decomposition_invariants(f"{pool_name}/H{h}/{pol_lbl}/B{b_cap}", dec)

    ek = dec["exit_k_vals"]
    lat_mat = (
        np.asarray([[float(_normalize_batch_wait(seq[t])) for t in range(h)] for seq in sub_p], dtype=np.float64)
        if has_full_latency
        else None
    )
    edges = build_fixed_schedule_edge_matrices(ek, h, lat_matrix=lat_mat)
    front_r = solve_exact_fixed_schedule_pareto_dp(h, b_cap, cost_edge=edges["extra_calls"], obj_edge=edges["rounds"])
    best_ze_r = select_best_fixed_under_cap(front_r, max_extra_cost=0.0)
    best_2pct_r = select_best_fixed_under_cap(front_r, max_extra_cost=0.02 * dec["mean_k_used"])
    best_5pct_r = select_best_fixed_under_cap(front_r, max_extra_cost=0.05 * dec["mean_k_used"])
    price_r = compute_overshoot_price_to_match(front_r, target_obj=dec["r_adapt_mean"])

    delta_r_0 = float(best_ze_r["obj"]) - float(dec["r_adapt_mean"])
    delta_r_2pct = float(best_2pct_r["obj"]) - float(dec["r_adapt_mean"])
    delta_r_5pct = float(best_5pct_r["obj"]) - float(dec["r_adapt_mean"])
    eps_match_r_pct = (
        100.0 * float(price_r["eps_match"]) / max(1e-9, float(dec["mean_k_used"]))
        if price_r["eps_match"] is not None
        else None
    )

    wait_adapt_s: float | None = None
    wait_stat_s: float | None = None
    delta_wait_safe_s: float | None = None
    best_ze_wait_s: float | None = None
    best_ze_sched_w: str | None = None
    delta_wait_0_s: float | None = None
    best_2pct_wait_s: float | None = None
    delta_wait_2pct_s: float | None = None
    best_5pct_wait_s: float | None = None
    delta_wait_5pct_s: float | None = None
    eps_match_w_calls: float | None = None
    eps_match_w_pct: float | None = None
    phi_b: float | None = None
    phi_n_probs: int | None = None

    if has_full_latency and "wait_s" in edges:
        front_w = solve_exact_fixed_schedule_pareto_dp(h, b_cap, cost_edge=edges["extra_calls"], obj_edge=edges["wait_s"])
        best_ze_w = select_best_fixed_under_cap(front_w, max_extra_cost=0.0)
        best_2pct_w = select_best_fixed_under_cap(front_w, max_extra_cost=0.02 * dec["mean_k_used"])
        best_5pct_w = select_best_fixed_under_cap(front_w, max_extra_cost=0.05 * dec["mean_k_used"])
        price_w = compute_overshoot_price_to_match(front_w, target_obj=dec["wait_adapt_mean_s"])

        wait_adapt_s = float(dec["wait_adapt_mean_s"])
        wait_stat_s = float(dec["wait_stat_mean_s"])
        delta_wait_safe_s = float(dec["delta_wait_mean_s"])
        best_ze_wait_s = float(best_ze_w["obj"])
        best_ze_sched_w = _sched_str(best_ze_w["schedule"])
        delta_wait_0_s = float(best_ze_w["obj"]) - wait_adapt_s
        best_2pct_wait_s = float(best_2pct_w["obj"])
        delta_wait_2pct_s = float(best_2pct_w["obj"]) - wait_adapt_s
        best_5pct_wait_s = float(best_5pct_w["obj"])
        delta_wait_5pct_s = float(best_5pct_w["obj"]) - wait_adapt_s
        eps_match_w_calls = float(price_w["eps_match"]) if price_w["eps_match"] is not None else None
        eps_match_w_pct = (
            100.0 * eps_match_w_calls / max(1e-9, float(dec["mean_k_used"]))
            if eps_match_w_calls is not None
            else None
        )
        phi_b = float(dec["phi_subadditivity"]) if dec["phi_subadditivity"] is not None else None
        phi_n_probs = len(sub_p)
    elif lat_complete_paths:
        phi_b = _compute_phi_for_subset(lat_complete_paths, h, b_cap)
        phi_n_probs = len(lat_complete_paths) if phi_b is not None else None

    row: dict[str, Any] = {
        "pool": pool_name,
        "pool_group": pool_group,
        "is_primary": is_primary,
        "has_full_latency": has_full_latency,
        "n_problems": int(dec["n_problems"]),
        "horizon": h,
        "policy": pol_lbl,
        "policy_name": pname,
        "het_tier1_agree": het,
        "cluster_mode": cluster_mode,
        "tau": float(tau_val),
        "B": int(b_cap),
        "k_min_wc": int(dec["k_min_wc"]),
        "k_min_empirical": int(dec["k_min_empirical"]),
        "mean_k_used": _rf(dec["mean_k_used"], 5),
        "mu_act": _rf(dec["mu_act"], 5),
        "std_td": _rf(dec["std_td"], 5),
        "entropy_td_nats": _rf(dec["entropy_td_nats"], 5),
        "het_bstar_survival": _rf(dec["het_bstar_survival"], 5),
        "het_bstar_active_band": _rf(dec["het_bstar_active_band"], 5),
        "het_bstar_pooled": _rf(dec["het_bstar_pooled"], 5),
        "active_cone_frac": _rf(dec["active_cone_frac"], 5),
        "r_adapt_mean": _rf(dec["r_adapt_mean"], 5),
        "r_safe_static_mean": _rf(dec["r_stat_mean"], 5),
        "delta_r_safe": _rf(dec["delta_r_mean"], 5),
        "delta_r_pre_mean": _rf(dec["delta_r_pre_mean"], 5),
        "delta_r_act_mean": _rf(dec["delta_r_act_mean"], 5),
        "delta_r_harm_pred": _rf(dec["delta_r_harm_pred_mean"], 5),
        "asymptotic_tail_ub": _rf(dec["asymptotic_tail_ub"], 5),
        "discrete_tail_ub": _rf(dec["discrete_tail_ub"], 5),
        "best_emp_ze_rounds": _rf(float(best_ze_r["obj"]), 5),
        "best_emp_ze_sched_r": _sched_str(best_ze_r["schedule"]),
        "delta_r_0": _rf(delta_r_0, 5),
        "best_emp_2pct_rounds": _rf(float(best_2pct_r["obj"]), 5),
        "delta_r_2pct": _rf(delta_r_2pct, 5),
        "best_emp_5pct_rounds": _rf(float(best_5pct_r["obj"]), 5),
        "delta_r_5pct": _rf(delta_r_5pct, 5),
        "eps_match_rounds_calls": _rf(price_r["eps_match"], 5),
        "eps_match_rounds_pct": _rf(eps_match_r_pct, 3),
        "wait_adapt_mean_s": _rf(wait_adapt_s, 3),
        "wait_safe_static_mean_s": _rf(wait_stat_s, 3),
        "delta_wait_safe_s": _rf(delta_wait_safe_s, 3),
        "best_emp_ze_wait_s": _rf(best_ze_wait_s, 3),
        "best_emp_ze_sched_w": best_ze_sched_w,
        "delta_wait_0_s": _rf(delta_wait_0_s, 3),
        "best_emp_2pct_wait_s": _rf(best_2pct_wait_s, 3),
        "delta_wait_2pct_s": _rf(delta_wait_2pct_s, 3),
        "best_emp_5pct_wait_s": _rf(best_5pct_wait_s, 3),
        "delta_wait_5pct_s": _rf(delta_wait_5pct_s, 3),
        "eps_match_wait_calls": _rf(eps_match_w_calls, 5),
        "eps_match_wait_pct": _rf(eps_match_w_pct, 3),
        "phi_subadditivity": _rf(phi_b, 5),
        "phi_n_problems": phi_n_probs,
        "static_schedule": _sched_str(dec["static_schedule"]),
        "max_adapt_identity_err": float(dec["max_adapt_identity_err"]),
        "max_stat_identity_err": float(dec["max_stat_identity_err"]),
        "max_decomposition_err": float(dec["max_decomposition_err"]),
        "tight_bound_violations": int(dec["protocol_tight_bound_violations"]),
        "static_extra_calls_total": int(dec["static_extra_calls_total"]),
    }
    zone, subzone = _classify_taxonomy(row)
    row["taxonomy_zone"] = zone
    row["taxonomy_subzone"] = subzone
    return row


def _load_all_pools() -> dict[str, dict[str, Any]]:
    """Load all Tier-1 real trace pools with strict alignment and latency audits."""
    pools: dict[str, dict[str, Any]] = {}

    # 1. Pilot-300 (full latency_s)
    _, p3_bun, p3_ref, _, _ = _load_pilot300_bundle()
    p3_paths, p3_scores = [], []
    for pid, seq in zip(p3_bun.pids, p3_bun.paths, strict=True):
        ref = p3_ref.get(str(pid))
        hits, _, _ = _grade_seq_traces(str(pid), seq, ref, angle_mode="strict", needs_audit_policy="keep_orig")
        gseq = _build_graded_seq(seq, hits)
        p3_paths.append(gseq)
        p3_scores.append([float(t["ep1_prob"]) for t in gseq])
    if not _verify_latency_completeness(p3_paths, 8):
        raise AssertionError("Pilot-300 expected full latency_s")
    pools["Pilot300"] = {
        "pids": list(p3_bun.pids),
        "gids": list(p3_bun.gids),
        "paths": p3_paths,
        "scores": p3_scores,
        "het": True,
        "cluster_mode": "v2_online",
        "has_full_latency": True,
        "pool_group": "Pilot300",
        "is_primary": True,
        "is_k32": False,
    }

    # 2. Math_Omni_Disjoint-500 (QwenPRM & AltLlamaPRM)
    q_omni_q = _load_stage2_with_official_splits("Math_Omni_Disjoint", "qwen_prm_scores.jsonl", het_interleave=True, grade_math=True)
    q_omni_a = _load_stage2_with_official_splits("Math_Omni_Disjoint", "llama_alt_prm_scores.jsonl", het_interleave=True, grade_math=True)
    for lbl, qp in (("Math_Omni_Disjoint_QwenPRM", q_omni_q), ("Math_Omni_Disjoint_AltLlamaPRM", q_omni_a)):
        if not _verify_latency_completeness(qp["paths"], 8):
            raise AssertionError(f"{lbl} expected full latency_s")
        pools[lbl] = {
            **qp,
            "het": True,
            "cluster_mode": "v2_online",
            "has_full_latency": True,
            "pool_group": "Math_Omni_Disjoint",
            "is_primary": True,
            "is_k32": False,
        }

    # 3. CrossModel-200 & Homogeneous-200 (PRM & PRMfree)
    q_cm = _load_stage2_with_official_splits("CrossModel_GLM53_MiniMaxM31", "qwen_prm_scores.jsonl", het_interleave=True, grade_math=True)
    q_cm_free = _build_prm_free_pool(q_cm)
    q_ho = _load_stage2_with_official_splits("Homogeneous_Qwen36_35B", "qwen_prm_scores.jsonl", het_interleave=False, grade_math=True)
    q_ho_free = _build_prm_free_pool(q_ho)
    for lbl, qp, het, grp in (
        ("CrossModel_PRM", q_cm, True, "CrossModel"),
        ("CrossModel_PRMfree", q_cm_free, True, "CrossModel"),
        ("Homogeneous_PRM", q_ho, False, "Homogeneous"),
        ("Homogeneous_PRMfree", q_ho_free, False, "Homogeneous"),
    ):
        if not _verify_latency_completeness(qp["paths"], 8):
            raise AssertionError(f"{lbl} expected full latency_s")
        pools[lbl] = {
            **qp,
            "het": het,
            "cluster_mode": "v2_online",
            "has_full_latency": True,
            "pool_group": grp,
            "is_primary": True,
            "is_k32": False,
        }

    # 4. Non-math pools: GPQA-198, MMLU_Pro-200, HotpotQA-200 (Verif & PRMfree)
    gp_p = load_jsonl(GPQA_DIR / "dataset" / "problems.jsonl")
    gp_k = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(GPQA_DIR / "dataset" / "answer_key.jsonl")}
    gp_m = load_jsonl(GPQA_META_PATH)
    gp_s = load_jsonl(GPQA_S2B_PATH)
    rs_gp, sk_gp, pv_gp = load_raw_score_rows(gp_s)
    bun_gp = assemble_trace_paths(
        gp_p, gp_m, rs_gp, k_max=8, mode="strict", het_interleave=True, pre_violations=pv_gp, skipped_score_keys=sk_gp
    )
    pool_gp = _build_canonical_nonmath_pool("GPQA-Diamond-198", bun_gp, gp_k, lambda x: _normalize_mcq_letter(x, "ABCD"))

    mp_p = load_jsonl(STAGE2_DATA_DIR / "Science_MCQ_MMLU_Pro" / "problems.jsonl")
    mp_k = {str(r["problem_id"]): str(r.get("reference_answer") or r.get("answer") or "") for r in load_jsonl(STAGE2_DATA_DIR / "Science_MCQ_MMLU_Pro" / "answer_key.jsonl")}
    mp_t = load_jsonl(STAGE2_TRACES_DIR / "Science_MCQ_MMLU_Pro" / "traces_k8.jsonl")
    mp_s = load_jsonl(STAGE2_TRACES_DIR / "Science_MCQ_MMLU_Pro" / "qwen_prm_scores.jsonl")
    rs_mp, sk_mp, pv_mp = load_raw_score_rows(mp_s)
    bun_mp = assemble_trace_paths(
        mp_p, mp_t, rs_mp, k_max=8, mode="strict", het_interleave=True, require_splits=True, pre_violations=pv_mp, skipped_score_keys=sk_mp
    )
    pool_mp = _build_canonical_nonmath_pool("Science_MCQ_MMLU_Pro-200", bun_mp, mp_k, lambda x: _normalize_mcq_letter(x, "ABCDEFGHIJ"))

    hp_p = load_jsonl(STAGE2_DATA_DIR / "Open_MultiHop_QA_Hotpot" / "problems.jsonl")
    hp_k = {str(r["problem_id"]): str(r.get("reference_answer") or r.get("answer") or "") for r in load_jsonl(STAGE2_DATA_DIR / "Open_MultiHop_QA_Hotpot" / "answer_key.jsonl")}
    hp_t = load_jsonl(STAGE2_TRACES_DIR / "Open_MultiHop_QA_Hotpot" / "traces_k8.jsonl")
    hp_s = load_jsonl(STAGE2_TRACES_DIR / "Open_MultiHop_QA_Hotpot" / "general_verifier_scores.jsonl")
    rs_hp, sk_hp, pv_hp = load_raw_score_rows(hp_s)
    bun_hp = assemble_trace_paths(
        hp_p, hp_t, rs_hp, k_max=8, mode="strict", het_interleave=True, require_splits=True, pre_violations=pv_hp, skipped_score_keys=sk_hp
    )
    pool_hp = _build_canonical_nonmath_pool("Open_MultiHop_QA_Hotpot-200", bun_hp, hp_k, _normalize_hotpot_qa)

    for lbl, qp, grp in (
        ("MMLU_Pro_Verif", pool_mp, "MMLU_Pro"),
        ("MMLU_Pro_PRMfree", _build_prm_free_pool(pool_mp), "MMLU_Pro"),
        ("HotpotQA_Verif", pool_hp, "HotpotQA"),
        ("HotpotQA_PRMfree", _build_prm_free_pool(pool_hp), "HotpotQA"),
        ("GPQA_Verif", pool_gp, "GPQA"),
        ("GPQA_PRMfree", _build_prm_free_pool(pool_gp), "GPQA"),
    ):
        if not _verify_latency_completeness(qp["paths"], 8):
            raise AssertionError(f"{lbl} expected full latency_s")
        pools[lbl] = {
            **qp,
            "het": True,
            "cluster_mode": "legacy",
            "has_full_latency": True,
            "pool_group": grp,
            "is_primary": True,
            "is_k32": False,
        }

    # 5. DevMath-711 (p_adapt) & Paired DevMath-571 (p_adapt vs p_zs) (partial latency_s)
    cohorts = load_all_diagnostic_cohorts()
    p711 = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    p571_a = load_devmath711_strict(cohorts, wmap_key="p_adapt", cohort_names=PAIRED_571_COHORTS)
    p571_z = load_devmath711_strict(cohorts, wmap_key="p_zs", cohort_names=PAIRED_571_COHORTS)
    if p571_a["pids"] != p571_z["pids"] or p571_a["gids"] != p571_z["gids"]:
        raise AssertionError("DevMath-571 pids/gids mismatch")
    if [t["trace_key"] for s in p571_a["paths"] for t in s] != [t["trace_key"] for s in p571_z["paths"] for t in s]:
        raise AssertionError("DevMath-571 trace_key ordering mismatch")

    for lbl, qp, is_prim in (
        ("DevMath711_padapt", p711, True),
        ("DevMath571_padapt", p571_a, False),
        ("DevMath571_pzs", p571_z, True),
    ):
        lat_comp = [
            seq
            for seq in qp["paths"]
            if all(tr.get("latency_s") is not None and math.isfinite(float(tr["latency_s"])) and float(tr["latency_s"]) >= 0.0 for tr in seq[:8])
        ]
        pools[lbl] = {
            **qp,
            "het": True,
            "cluster_mode": "v2_online",
            "has_full_latency": False,
            "lat_complete_paths": lat_comp,
            "pool_group": "DevMath",
            "is_primary": is_prim,
            "is_k32": False,
        }

    # 6. K32_Extension-60 (Combined_60, Hard_30, Easy_30)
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
    if len(q_k32["paths"]) != 60 or not _verify_latency_completeness(q_k32["paths"], 32):
        raise AssertionError("K32_Extension expected 60 problems with full 32-trace latency_s")

    hi_idx = [i for i, pid in enumerate(q_k32["pids"]) if pid in hi_ids]
    lo_idx = [i for i, pid in enumerate(q_k32["pids"]) if pid in lo_ids]
    if len(hi_idx) != 30 or len(lo_idx) != 30:
        raise AssertionError("Expected 30 Hard + 30 Easy in K32_Extension")

    pools["K32_Combined_60"] = {
        **q_k32,
        "het": True,
        "cluster_mode": "v2_online",
        "has_full_latency": True,
        "pool_group": "K32_Extension",
        "is_primary": True,
        "is_k32": True,
    }
    for sub_lbl, idxs in (("K32_Hard_30", hi_idx), ("K32_Easy_30", lo_idx)):
        pools[sub_lbl] = {
            "pids": [q_k32["pids"][i] for i in idxs],
            "gids": [q_k32["gids"][i] for i in idxs],
            "paths": [q_k32["paths"][i] for i in idxs],
            "scores": [q_k32["scores"][i] for i in idxs],
            "het": True,
            "cluster_mode": "v2_online",
            "has_full_latency": True,
            "pool_group": "K32_Extension",
            "is_primary": False,
            "is_k32": True,
        }
    return pools


def _verify_sched_b_derivation_parity(
    static_cache: Mapping[tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool], Mapping[str, Any]],
    fpols: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Verify bit-for-bit parity between derived sched_B and direct compute_protocol_safe_static_schedule."""
    checks: list[dict[str, Any]] = []
    specs = [
        (8, "K2_then_Exact_Stop", float(fpols["K2_then_Exact8"]["parent_tau_val"]), (2, 4)),
        (8, "S", float(fpols["S"]["parent_tau_val"]), (2, 4)),
        (8, "P", float(fpols["P"]["parent_tau_val"]), (2, 4)),
        (6, "Exact_Stop", float(fpols["K6"]["parent_tau_val"]), (2, 4)),
        (16, "K2_then_Exact_Stop", float(fpols["K2_then_Exact8"]["parent_tau_val"]), (2, 4, 8)),
        (16, "Exact_Stop", float(fpols["K6"]["parent_tau_val"]), (2, 4, 8)),
    ]
    for h, pname, tau_val, bs in specs:
        p_cps = tuple(range(2, h + 1, 2))
        d_cps = tuple(range(2, h + 1))
        key = (h, pname, p_cps, d_cps, tau_val, True)
        base_info = static_cache[key]
        pol = PolicySpec(pname, p_cps, h, het_tier1_agree=True, shrink_m=1.0)
        cfg = DecisionConfig(tau=tau_val)
        for b_cap in bs:
            derived = _derive_sched_for_b(base_info, b_cap)
            direct = compute_protocol_safe_static_schedule(
                h, pol, cfg, checkable_depths=d_cps, max_batch_size=b_cap, slot2_distinct_family=True
            )
            if derived["schedule"] != direct["schedule"] or derived["k_min_wc"] != direct["k_min_wc"]:
                raise AssertionError(f"Derived sched_B mismatch H={h} {pname} B={b_cap}: {derived} vs {direct}")
            checks.append({
                "horizon": h,
                "policy": pname,
                "B": b_cap,
                "schedule": derived["schedule"],
                "k_min_wc": derived["k_min_wc"],
                "bit_for_bit_match": True,
            })
    return checks


def _init_worker_ctx(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores: Sequence[Sequence[float]],
    precomputed: Mapping[str, Any],
) -> None:
    _WORKER_CTX["paths"] = paths
    _WORKER_CTX["scores"] = scores
    _WORKER_CTX["precomputed"] = precomputed


def _fixed40_curve_worker(
    args: tuple[str, str, int, tuple[int, ...], tuple[int, ...], int, float, int, bool, str, bool, Mapping[str, Any]],
) -> dict[str, Any]:
    (
        pool_name,
        pol_lbl,
        pname,
        h,
        p_cps,
        d_cps,
        t_idx,
        tau_val,
        b_cap,
        het,
        cluster_mode,
        has_full_latency,
        base_info,
    ) = args
    return {
        "tau_idx": t_idx,
        "row": _evaluate_single_regime_cell(
            pool_name=pool_name,
            pool_group=pool_name,
            is_primary=False,
            paths=_WORKER_CTX["paths"],
            scores=_WORKER_CTX["scores"],
            pol_lbl=pol_lbl,
            pname=pname,
            h=h,
            p_cps=p_cps,
            d_cps=d_cps,
            tau_val=tau_val,
            b_cap=b_cap,
            het=het,
            cluster_mode=cluster_mode,
            has_full_latency=has_full_latency,
            precomputed=_WORKER_CTX["precomputed"],
            base_static_info=base_info,
        ),
    }


def _run_fixed40_curves(
    pools: Mapping[str, Mapping[str, Any]],
    fpols: Mapping[str, Any],
    static_cache: Mapping[tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool], Mapping[str, Any]],
) -> dict[str, Any]:
    """Run full Fixed40 threshold sweeps on Pilot-300, DevMath-711, and K32_Extension-60 (H=32)."""
    curves_out: dict[str, Any] = {}
    taus8 = build_fixed40_grid(8, 1.0)
    taus6 = build_fixed40_grid(6, 1.0)
    taus32 = build_fixed40_grid(32, 1.0)

    specs = [
        (
            "Pilot300",
            8,
            (2, 4),
            [
                ("K2_then_Exact", "K2_then_Exact_Stop", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), taus8),
                ("S", "S", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), taus8),
                ("P", "P", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), taus8),
                ("K6", "Exact_Stop", 6, (2, 4, 6), (2, 3, 4, 5, 6), taus6),
            ],
        ),
        (
            "DevMath711_padapt",
            8,
            (2, 4),
            [
                ("K2_then_Exact", "K2_then_Exact_Stop", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), taus8),
                ("S", "S", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), taus8),
                ("P", "P", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), taus8),
                ("K6", "Exact_Stop", 6, (2, 4, 6), (2, 3, 4, 5, 6), taus6),
            ],
        ),
        (
            "K32_Combined_60",
            32,
            (2, 4, 8),
            [
                ("K2_then_Exact", "K2_then_Exact_Stop", 32, tuple(range(2, 33, 2)), tuple(range(2, 33)), taus32),
                ("Exact_Stop", "Exact_Stop", 32, tuple(range(2, 33, 2)), tuple(range(2, 33)), taus32),
                ("S", "S", 32, tuple(range(2, 33, 2)), tuple(range(2, 33)), taus32),
                ("P", "P", 32, tuple(range(2, 33, 2)), tuple(range(2, 33)), taus32),
            ],
        ),
    ]

    for pool_name, max_h, b_caps, pol_list in specs:
        pool = pools[pool_name]
        paths_h = [seq[:max_h] for seq in pool["paths"]]
        scores_h = [sc[:max_h] for sc in pool["scores"]]
        pre_max = precompute_full_depth_states(paths_h, scores_h, max_h, cluster_mode=pool["cluster_mode"], angle_mode="strict")
        pre_6 = (
            precompute_full_depth_states([s[:6] for s in paths_h], [w[:6] for w in scores_h], 6, cluster_mode=pool["cluster_mode"], angle_mode="strict")
            if max_h == 8
            else None
        )

        # Group tasks by horizon so worker initializer sends only matching PrefixStates
        by_h: dict[int, list[tuple[Any, ...]]] = {}
        for pol_lbl, pname, h, p_cps, d_cps, taus in pol_list:
            for t_idx, tau_val in enumerate(taus):
                base_info = static_cache[(h, pname, p_cps, d_cps, float(tau_val), bool(pool["het"]))]
                for b_cap in b_caps:
                    by_h.setdefault(h, []).append((
                        pool_name,
                        pol_lbl,
                        pname,
                        h,
                        p_cps,
                        d_cps,
                        t_idx,
                        float(tau_val),
                        b_cap,
                        bool(pool["het"]),
                        str(pool["cluster_mode"]),
                        bool(pool["has_full_latency"]),
                        base_info,
                    ))

        collected: list[dict[str, Any]] = []
        for h_val, tasks in by_h.items():
            pre_cur = pre_6 if (h_val == 6 and pre_6 is not None) else pre_max
            p_cur = [s[:h_val] for s in paths_h]
            s_cur = [w[:h_val] for w in scores_h]
            if N_WORKERS > 1 and len(tasks) >= 8:
                with ProcessPoolExecutor(
                    max_workers=N_WORKERS,
                    initializer=_init_worker_ctx,
                    initargs=(p_cur, s_cur, pre_cur),
                ) as ex:
                    for res in ex.map(_fixed40_curve_worker, tasks, chunksize=max(1, len(tasks) // (N_WORKERS * 2))):
                        r = res["row"]
                        r["tau_idx"] = res["tau_idx"]
                        collected.append(r)
            else:
                _init_worker_ctx(p_cur, s_cur, pre_cur)
                for t in tasks:
                    res = _fixed40_curve_worker(t)
                    r = res["row"]
                    r["tau_idx"] = res["tau_idx"]
                    collected.append(r)

        collected.sort(key=lambda r: (r["policy"], int(r["B"]), int(r["tau_idx"])))
        key_name = f"{pool_name}_H{max_h}"
        curves_out[key_name] = {
            "pool": pool_name,
            "horizon": max_h,
            "n_problems": len(paths_h),
            "has_full_latency": bool(pool["has_full_latency"]),
            "batch_caps": list(b_caps),
            "n_rows": len(collected),
            "rows": collected,
        }
    return curves_out


def _tier2_cell_worker(
    args: tuple[int, str, float, bool, int, Mapping[str, Any]],
) -> dict[str, Any]:
    h_int, pname, tau_val, het, b_cap, base_info = args
    rp = _WORKER_CTX["paths"]
    rs = _WORKER_CTX["scores"]
    pre = _WORKER_CTX["precomputed"]
    p_cps = tuple(range(2, h_int + 1, 2))
    if p_cps[-1] != h_int:
        p_cps = (*p_cps, h_int)
    d_cps = tuple(range(2, h_int + 1))
    pol = PolicySpec(pname, p_cps, h_int, het_tier1_agree=bool(het), shrink_m=1.0)
    cfg = DecisionConfig(tau=float(tau_val))
    proto_static = _derive_sched_for_b(base_info, b_cap)

    dec = decompose_adaptive_vs_static_advantage(
        rp,
        rs,
        pol,
        cfg,
        checkable_depths=d_cps,
        max_batch_size=int(b_cap),
        precomputed=pre,
        protocol_safe_static=proto_static,
        verify_against_serial=True,
    )
    _assert_decomposition_invariants(f"Tier2/H{h_int}/{pname}/B{b_cap}", dec)

    ek = dec["exit_k_vals"]
    lat_mat = np.asarray(
        [[float(_normalize_batch_wait(seq[t])) for t in range(h_int)] for seq in rp],
        dtype=np.float64,
    )
    edges = build_fixed_schedule_edge_matrices(ek, h_int, lat_matrix=lat_mat)
    front_r = solve_exact_fixed_schedule_pareto_dp(
        h_int, int(b_cap), cost_edge=edges["extra_calls"], obj_edge=edges["rounds"]
    )
    best_ze_r = select_best_fixed_under_cap(front_r, max_extra_cost=0.0)
    price_r = compute_overshoot_price_to_match(front_r, target_obj=dec["r_adapt_mean"])

    row: dict[str, Any] = {
        "tier": "tier2_empirical_kernel_resampled",
        "horizon": h_int,
        "policy": pname,
        "tau": float(tau_val),
        "B": int(b_cap),
        "mean_k_used": round(dec["mean_k_used"], 4),
        "k_min_wc": dec["k_min_wc"],
        "mu_act": round(dec["mu_act"], 4),
        "std_td": round(dec["std_td"], 4),
        "entropy_td_nats": round(dec["entropy_td_nats"], 4),
        "het_bstar_survival": round(dec["het_bstar_survival"], 4),
        "het_bstar_active_band": round(dec["het_bstar_active_band"], 4),
        "active_cone_frac": round(dec["active_cone_frac"], 4),
        "r_adapt_mean": round(dec["r_adapt_mean"], 4),
        "r_safe_static_mean": round(dec["r_stat_mean"], 4),
        "delta_r_safe_static": round(dec["delta_r_mean"], 4),
        "delta_r_harm_pred": round(dec["delta_r_harm_pred_mean"], 4),
        "asymptotic_tail_ub": round(dec["asymptotic_tail_ub"], 4),
        "best_emp_ze_rounds": round(float(best_ze_r["obj"]), 4),
        "best_emp_ze_schedule": best_ze_r["schedule"],
        "delta_r_vs_emp_ze": round(float(best_ze_r["obj"]) - dec["r_adapt_mean"], 4),
        "eps_match_rounds_calls": price_r["eps_match"],
        "eps_match_rounds_pct": (
            round(100.0 * float(price_r["eps_match"]) / max(1e-9, dec["mean_k_used"]), 3)
            if price_r["eps_match"] is not None
            else None
        ),
        "max_identity_err": max(dec["max_adapt_identity_err"], dec["max_stat_identity_err"]),
        "tight_bound_violations": dec["protocol_tight_bound_violations"],
        "static_extra_calls_total": int(dec["static_extra_calls_total"]),
    }
    if "wait_s" in edges:
        front_w = solve_exact_fixed_schedule_pareto_dp(
            h_int, int(b_cap), cost_edge=edges["extra_calls"], obj_edge=edges["wait_s"]
        )
        best_ze_w = select_best_fixed_under_cap(front_w, max_extra_cost=0.0)
        best_2pct_w = select_best_fixed_under_cap(front_w, max_extra_cost=0.02 * dec["mean_k_used"])
        best_5pct_w = select_best_fixed_under_cap(front_w, max_extra_cost=0.05 * dec["mean_k_used"])
        price_w = compute_overshoot_price_to_match(front_w, target_obj=dec["wait_adapt_mean_s"])
        row.update({
            "wait_adapt_mean_s": round(dec["wait_adapt_mean_s"], 3),
            "wait_safe_static_mean_s": round(dec["wait_stat_mean_s"], 3),
            "delta_wait_safe_static_s": round(dec["delta_wait_mean_s"], 3),
            "best_emp_ze_wait_s": round(float(best_ze_w["obj"]), 3),
            "best_emp_ze_wait_schedule": best_ze_w["schedule"],
            "delta_wait_vs_emp_ze_s": round(float(best_ze_w["obj"]) - dec["wait_adapt_mean_s"], 3),
            "best_emp_2pct_wait_s": round(float(best_2pct_w["obj"]), 3),
            "delta_wait_vs_2pct_s": round(float(best_2pct_w["obj"]) - dec["wait_adapt_mean_s"], 3),
            "best_emp_5pct_wait_s": round(float(best_5pct_w["obj"]), 3),
            "delta_wait_vs_5pct_s": round(float(best_5pct_w["obj"]) - dec["wait_adapt_mean_s"], 3),
            "eps_match_wait_calls": price_w["eps_match"],
            "eps_match_wait_pct": (
                round(100.0 * float(price_w["eps_match"]) / max(1e-9, dec["mean_k_used"]), 3)
                if price_w["eps_match"] is not None
                else None
            ),
            "phi_subadditivity": round(dec["phi_subadditivity"], 4) if dec["phi_subadditivity"] is not None else None,
        })
    return row


def _run_tier2_pool_scaling(
    pool_name: str,
    base_paths: Sequence[Sequence[Mapping[str, Any]]],
    base_scores: Sequence[Sequence[float]],
    policy_specs: Sequence[tuple[str, float, bool]],
    static_cache: Mapping[tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool], Mapping[str, Any]],
) -> dict[str, Any]:
    """Run Tier-2 H in {8..64} scaling matching ``run_empirical_kernel_high_horizon_scaling`` exactly."""
    all_rows: list[dict[str, Any]] = []
    for h_int in TIER2_HORIZONS:
        p_cps = tuple(range(2, h_int + 1, 2))
        if p_cps[-1] != h_int:
            p_cps = (*p_cps, h_int)
        d_cps = tuple(range(2, h_int + 1))

        # Resample once per (H, het) using the exact seed schedule of run_empirical_kernel_high_horizon_scaling
        for het in sorted({bool(spec[2]) for spec in policy_specs}):
            rp, rs = _resample_pool_to_horizon(
                base_paths, base_scores, h_int, seed=TIER2_SEED + h_int * (1 + int(het)), het_tier1_agree=het
            )
            pre = precompute_full_depth_states(rp, rs, h_int, cluster_mode="v2_online", angle_mode="strict")
            tasks = []
            for pname, tau_val, sp_het in policy_specs:
                if bool(sp_het) != het:
                    continue
                base_info = static_cache[(h_int, pname, p_cps, d_cps, float(tau_val), bool(het))]
                for b_cap in TIER2_BATCH_CAPS:
                    if b_cap > h_int:
                        continue
                    tasks.append((h_int, pname, float(tau_val), bool(het), int(b_cap), base_info))

            if h_int >= 24 and N_WORKERS > 1 and len(tasks) >= 4:
                with ProcessPoolExecutor(
                    max_workers=min(N_WORKERS, len(tasks)),
                    initializer=_init_worker_ctx,
                    initargs=(rp, rs, pre),
                ) as ex:
                    for row in ex.map(_tier2_cell_worker, tasks):
                        row["pool"] = pool_name
                        all_rows.append(row)
            else:
                _init_worker_ctx(rp, rs, pre)
                for t in tasks:
                    row = _tier2_cell_worker(t)
                    row["pool"] = pool_name
                    all_rows.append(row)

    # Order rows canonically: (H, policy_order, B)
    pol_order = {pname: i for i, (pname, _, _) in enumerate(policy_specs)}
    all_rows.sort(key=lambda r: (int(r["horizon"]), pol_order[r["policy"]], int(r["B"])))
    return {
        "pool": pool_name,
        "tier": "tier2_empirical_kernel_resampled",
        "n_problems_per_kernel": len(base_paths),
        "horizons": list(TIER2_HORIZONS),
        "batch_caps": list(TIER2_BATCH_CAPS),
        "seed": TIER2_SEED,
        "rows": all_rows,
    }


def _eval_predictor(y_vals: Sequence[float], x_vals: Sequence[float]) -> dict[str, Any]:
    """Compute Pearson r, Spearman rho, OLS R^2, direct identity R^2, and MAE."""
    y = np.asarray(y_vals, dtype=np.float64)
    x = np.asarray(x_vals, dtype=np.float64)
    n = int(y.size)
    if n < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return {"n": n, "pearson_r": None, "spearman_rho": None, "r2_ols": None, "r2_identity": None, "mae_direct": None}
    pr = float(pearsonr(x, y).statistic)
    sr = float(spearmanr(x, y).statistic)
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_id = float(np.sum((y - x) ** 2))
    r2_id = 1.0 - ss_id / ss_tot if ss_tot > 0.0 else None
    mae_dir = float(np.mean(np.abs(y - x)))
    rmse_dir = float(np.sqrt(np.mean((y - x) ** 2)))

    # 1D OLS fit
    design = np.column_stack([np.ones(n, dtype=np.float64), x])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    pred = design @ beta
    ss_res = float(np.sum((y - pred) ** 2))
    r2_ols = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else None
    mae_ols = float(np.mean(np.abs(y - pred)))
    return {
        "n": n,
        "pearson_r": _rf(pr, 4),
        "spearman_rho": _rf(sr, 4),
        "r2_ols": _rf(r2_ols, 4),
        "r2_identity": _rf(r2_id, 4),
        "mae_direct": _rf(mae_dir, 4),
        "rmse_direct": _rf(rmse_dir, 4),
        "mae_ols": _rf(mae_ols, 4),
        "ols_intercept": _rf(float(beta[0]), 4),
        "ols_slope": _rf(float(beta[1]), 4),
    }


def _fit_ols_and_cv(
    y_vals: Sequence[float],
    x_cols: Sequence[Sequence[float]],
    feature_names: Sequence[str],
    group_labels: Sequence[str],
) -> dict[str, Any]:
    """Fit multivariate OLS with Leave-One-Pool-Group-Out cross-validation."""
    y = np.asarray(y_vals, dtype=np.float64)
    n = int(y.size)
    p = len(x_cols)
    if n <= p + 2:
        return {"n": n, "valid": False}
    x_mat = np.column_stack([np.ones(n, dtype=np.float64), *[np.asarray(col, dtype=np.float64) for col in x_cols]])
    beta, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
    pred = x_mat @ beta
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_res = float(np.sum((y - pred) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(1, n - p - 1)
    pr = float(pearsonr(pred, y).statistic) if np.std(pred) > 1e-12 and np.std(y) > 1e-12 else None
    sr = float(spearmanr(pred, y).statistic) if np.std(pred) > 1e-12 and np.std(y) > 1e-12 else None

    # Leave-one-pool-group-out CV
    uniq_g = sorted(set(group_labels))
    cv_pred = np.zeros(n, dtype=np.float64)
    g_arr = np.asarray(group_labels)
    valid_cv = len(uniq_g) >= 3
    if valid_cv:
        for g in uniq_g:
            test_mask = g_arr == g
            train_mask = ~test_mask
            if int(np.sum(train_mask)) <= p + 1:
                valid_cv = False
                break
            b_cv, _, _, _ = np.linalg.lstsq(x_mat[train_mask], y[train_mask], rcond=None)
            cv_pred[test_mask] = x_mat[test_mask] @ b_cv

    cv_out: dict[str, Any] = {}
    if valid_cv:
        ss_cv = float(np.sum((y - cv_pred) ** 2))
        cv_r2 = 1.0 - ss_cv / ss_tot if ss_tot > 0.0 else None
        cv_pr = float(pearsonr(cv_pred, y).statistic) if np.std(cv_pred) > 1e-12 and np.std(y) > 1e-12 else None
        cv_sr = float(spearmanr(cv_pred, y).statistic) if np.std(cv_pred) > 1e-12 and np.std(y) > 1e-12 else None
        cv_out = {
            "n_groups": len(uniq_g),
            "lopo_cv_r2": _rf(cv_r2, 4),
            "lopo_cv_pearson_r": _rf(cv_pr, 4),
            "lopo_cv_spearman_rho": _rf(cv_sr, 4),
            "lopo_cv_mae": _rf(float(np.mean(np.abs(y - cv_pred))), 4),
            "lopo_cv_rmse": _rf(float(np.sqrt(np.mean((y - cv_pred) ** 2))), 4),
        }

    return {
        "n": n,
        "valid": True,
        "features": ["intercept", *feature_names],
        "coefficients": [_rf(float(c), 5) for c in beta],
        "pearson_r": _rf(pr, 4),
        "spearman_rho": _rf(sr, 4),
        "r2": _rf(r2, 4),
        "adj_r2": _rf(adj_r2, 4),
        "mae": _rf(float(np.mean(np.abs(y - pred))), 4),
        "rmse": _rf(float(np.sqrt(np.mean((y - pred) ** 2))), 4),
        **cv_out,
    }


def _analyze_subset_laws(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Run single-predictor, harmonic, tail-bound, and 4-factor OLS laws on a subset of Tier-1 regimes."""
    if len(rows) < 6:
        return {"n": len(rows), "valid": False}

    dr_s = [float(r["delta_r_safe"]) for r in rows]
    dr_0 = [float(r["delta_r_0"]) for r in rows]
    harm = [float(r["delta_r_harm_pred"]) for r in rows]
    asymp = [float(r["asymptotic_tail_ub"]) for r in rows]
    disc = [float(r["discrete_tail_ub"]) for r in rows]
    mu_act = [float(r["mu_act"]) for r in rows]
    het_s = [float(r["het_bstar_survival"]) for r in rows]
    het_a = [float(r["het_bstar_active_band"]) for r in rows]
    cone = [float(r["active_cone_frac"]) for r in rows]
    ent = [float(r["entropy_td_nats"]) for r in rows]
    std_td = [float(r["std_td"]) for r in rows]
    b_scale = [1.0 - 1.0 / float(r["B"]) for r in rows]
    groups = [str(r["pool_group"]) for r in rows]

    # Physics-informed interaction terms
    tail_cone_b = [bs * mu * cn for bs, mu, cn in zip(b_scale, mu_act, cone, strict=True)]
    het_mu = [hs * mu for hs, mu in zip(het_s, mu_act, strict=True)]
    het_act_cone = [ha * cn for ha, cn in zip(het_a, cone, strict=True)]

    def _eval_target(y: list[float]) -> dict[str, Any]:
        return {
            "harmonic_predictor": _eval_predictor(y, harm),
            "asymptotic_tail_ub": _eval_predictor(y, asymp),
            "discrete_tail_ub": _eval_predictor(y, disc),
            "single_factors": {
                "het_bstar_survival": _eval_predictor(y, het_s),
                "het_bstar_active_band": _eval_predictor(y, het_a),
                "mu_act": _eval_predictor(y, mu_act),
                "entropy_td_nats": _eval_predictor(y, ent),
                "std_td": _eval_predictor(y, std_td),
                "active_cone_frac": _eval_predictor(y, cone),
                "one_minus_inv_B": _eval_predictor(y, b_scale),
                "tail_x_cone_x_bscale": _eval_predictor(y, tail_cone_b),
            },
            "ols_4factor_linear": _fit_ols_and_cv(
                y, [het_s, mu_act, ent, cone, b_scale], ["het_bstar_survival", "mu_act", "entropy_td_nats", "active_cone_frac", "1-1/B"], groups
            ),
            "ols_4factor_std_td": _fit_ols_and_cv(
                y, [het_s, mu_act, std_td, cone, b_scale], ["het_bstar_survival", "mu_act", "std_td", "active_cone_frac", "1-1/B"], groups
            ),
            "ols_mechanism_interaction": _fit_ols_and_cv(
                y,
                [tail_cone_b, het_mu, het_act_cone, ent],
                ["(1-1/B)*mu_act*cone", "het_surv*mu_act", "het_act*cone", "entropy_td_nats"],
                groups,
            ),
        }

    out: dict[str, Any] = {
        "n": len(rows),
        "valid": True,
        "target_delta_r_safe": _eval_target(dr_s),
        "target_delta_r_0": _eval_target(dr_0),
    }

    lat_rows = [r for r in rows if r["has_full_latency"] and r["delta_wait_safe_s"] is not None]
    if len(lat_rows) >= 6:
        dw_s = [float(r["delta_wait_safe_s"]) for r in lat_rows]
        dw_0 = [float(r["delta_wait_0_s"]) for r in lat_rows]
        dr_ls = [float(r["delta_r_safe"]) for r in lat_rows]
        dr_l0 = [float(r["delta_r_0"]) for r in lat_rows]
        phi_l = [float(r["phi_subadditivity"]) for r in lat_rows if r["phi_subadditivity"] is not None]
        out["latency_wait_laws"] = {
            "n": len(lat_rows),
            "delta_wait_safe_vs_delta_r_safe": _eval_predictor(dw_s, dr_ls),
            "delta_wait_0_vs_delta_r_0": _eval_predictor(dw_0, dr_l0),
            "phi_subadditivity_summary": {
                "mean": _rf(float(np.mean(phi_l)), 4) if phi_l else None,
                "min": _rf(float(np.min(phi_l)), 4) if phi_l else None,
                "max": _rf(float(np.max(phi_l)), 4) if phi_l else None,
            },
        }
    return out


def _compute_paired_ablations(
    regime_rows: Sequence[Mapping[str, Any]],
    pools: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Quantify exact 4-factor and round/wait shifts across 6 paired prefix-information ablations."""
    pairs = [
        ("CrossModel_PRM_vs_PRMfree", "CrossModel_PRM", "CrossModel_PRMfree"),
        ("Homogeneous_PRM_vs_PRMfree", "Homogeneous_PRM", "Homogeneous_PRMfree"),
        ("GPQA_Verif_vs_PRMfree", "GPQA_Verif", "GPQA_PRMfree"),
        ("MMLU_Pro_Verif_vs_PRMfree", "MMLU_Pro_Verif", "MMLU_Pro_PRMfree"),
        ("HotpotQA_Verif_vs_PRMfree", "HotpotQA_Verif", "HotpotQA_PRMfree"),
        ("DevMath571_padapt_vs_pzs", "DevMath571_padapt", "DevMath571_pzs"),
    ]
    by_key = {(r["pool"], int(r["horizon"]), r["policy"], int(r["B"])): r for r in regime_rows}
    out: dict[str, Any] = {}

    for pair_name, pool_a, pool_b in pairs:
        pa, pb = pools[pool_a], pools[pool_b]
        if pa["pids"] != pb["pids"] or pa["gids"] != pb["gids"]:
            raise AssertionError(f"Paired ablation {pair_name} pids/gids mismatch")
        if [t["trace_key"] for s in pa["paths"] for t in s] != [t["trace_key"] for s in pb["paths"] for t in s]:
            raise AssertionError(f"Paired ablation {pair_name} trace ordering mismatch")

        rows_a = [r for r in regime_rows if r["pool"] == pool_a]
        cell_diffs: list[dict[str, Any]] = []
        for ra in rows_a:
            rb = by_key[(pool_b, int(ra["horizon"]), ra["policy"], int(ra["B"]))]
            entry: dict[str, Any] = {
                "horizon": int(ra["horizon"]),
                "policy": ra["policy"],
                "B": int(ra["B"]),
                "a_het_bstar": ra["het_bstar_survival"],
                "b_het_bstar": rb["het_bstar_survival"],
                "delta_het_bstar": _rf(float(ra["het_bstar_survival"]) - float(rb["het_bstar_survival"]), 5),
                "a_active_cone_frac": ra["active_cone_frac"],
                "b_active_cone_frac": rb["active_cone_frac"],
                "delta_active_cone_frac": _rf(float(ra["active_cone_frac"]) - float(rb["active_cone_frac"]), 5),
                "a_mu_act": ra["mu_act"],
                "b_mu_act": rb["mu_act"],
                "delta_mu_act": _rf(float(ra["mu_act"]) - float(rb["mu_act"]), 5),
                "a_entropy_td": ra["entropy_td_nats"],
                "b_entropy_td": rb["entropy_td_nats"],
                "delta_entropy_td": _rf(float(ra["entropy_td_nats"]) - float(rb["entropy_td_nats"]), 5),
                "a_delta_r_safe": ra["delta_r_safe"],
                "b_delta_r_safe": rb["delta_r_safe"],
                "delta_delta_r_safe": _rf(float(ra["delta_r_safe"]) - float(rb["delta_r_safe"]), 5),
                "a_delta_r_0": ra["delta_r_0"],
                "b_delta_r_0": rb["delta_r_0"],
                "delta_delta_r_0": _rf(float(ra["delta_r_0"]) - float(rb["delta_r_0"]), 5),
                "a_r_adapt": ra["r_adapt_mean"],
                "b_r_adapt": rb["r_adapt_mean"],
                "delta_r_adapt": _rf(float(ra["r_adapt_mean"]) - float(rb["r_adapt_mean"]), 5),
            }
            if ra["has_full_latency"] and ra["delta_wait_safe_s"] is not None and rb["delta_wait_safe_s"] is not None:
                entry.update({
                    "a_delta_wait_safe_s": ra["delta_wait_safe_s"],
                    "b_delta_wait_safe_s": rb["delta_wait_safe_s"],
                    "delta_delta_wait_safe_s": _rf(float(ra["delta_wait_safe_s"]) - float(rb["delta_wait_safe_s"]), 3),
                    "a_delta_wait_0_s": ra["delta_wait_0_s"],
                    "b_delta_wait_0_s": rb["delta_wait_0_s"],
                    "delta_delta_wait_0_s": _rf(float(ra["delta_wait_0_s"]) - float(rb["delta_wait_0_s"]), 3),
                })
            cell_diffs.append(entry)

        summary = {
            "n_problems": len(pa["pids"]),
            "n_cells": len(cell_diffs),
            "mean_delta_het_bstar": _rf(float(np.mean([c["delta_het_bstar"] for c in cell_diffs])), 5),
            "mean_delta_active_cone_frac": _rf(float(np.mean([c["delta_active_cone_frac"] for c in cell_diffs])), 5),
            "mean_delta_mu_act": _rf(float(np.mean([c["delta_mu_act"] for c in cell_diffs])), 5),
            "mean_delta_delta_r_safe": _rf(float(np.mean([c["delta_delta_r_safe"] for c in cell_diffs])), 5),
            "mean_delta_delta_r_0": _rf(float(np.mean([c["delta_delta_r_0"] for c in cell_diffs])), 5),
            "mean_delta_delta_wait_safe_s": (
                _rf(float(np.mean([c["delta_delta_wait_safe_s"] for c in cell_diffs])), 3)
                if "delta_delta_wait_safe_s" in cell_diffs[0]
                else None
            ),
            "mean_delta_delta_wait_0_s": (
                _rf(float(np.mean([c["delta_delta_wait_0_s"] for c in cell_diffs])), 3)
                if "delta_delta_wait_0_s" in cell_diffs[0]
                else None
            ),
            "cells": cell_diffs,
        }
        out[pair_name] = summary
    return out


def _compute_margin_profiles(
    pools: Mapping[str, Mapping[str, Any]],
    fpols: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute depth-by-depth margin profiles (s_acc, s_rej, u_star, tighter_side) on key pools."""
    targets = [
        ("Pilot300_H8", "Pilot300", 8, 4, [("P", "P", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), float(fpols["P"]["parent_tau_val"])), ("S", "S", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), float(fpols["S"]["parent_tau_val"])), ("K2_then_Exact", "K2_then_Exact_Stop", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), float(fpols["K2_then_Exact8"]["parent_tau_val"])), ("Exact_Stop_K6", "Exact_Stop", 6, (2, 4, 6), (2, 3, 4, 5, 6), float(fpols["K6"]["parent_tau_val"]))]),
        ("Homogeneous_PRMfree_H8", "Homogeneous_PRMfree", 8, 4, [("P", "P", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), float(fpols["P"]["parent_tau_val"])), ("S", "S", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), float(fpols["S"]["parent_tau_val"])), ("K2_then_Exact", "K2_then_Exact_Stop", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), float(fpols["K2_then_Exact8"]["parent_tau_val"])), ("Exact_Stop_K6", "Exact_Stop", 6, (2, 4, 6), (2, 3, 4, 5, 6), float(fpols["K6"]["parent_tau_val"]))]),
        ("K32_Combined_60_H16", "K32_Combined_60", 16, 4, [("P", "P", 16, tuple(range(2, 17, 2)), tuple(range(2, 17)), float(fpols["P"]["parent_tau_val"])), ("S", "S", 16, tuple(range(2, 17, 2)), tuple(range(2, 17)), float(fpols["S"]["parent_tau_val"])), ("K2_then_Exact", "K2_then_Exact_Stop", 16, tuple(range(2, 17, 2)), tuple(range(2, 17)), float(fpols["K2_then_Exact8"]["parent_tau_val"])), ("Exact_Stop_k6tau", "Exact_Stop", 16, tuple(range(2, 17, 2)), tuple(range(2, 17)), float(fpols["K6"]["parent_tau_val"]))]),
        ("K32_Combined_60_H32", "K32_Combined_60", 32, 8, [("P", "P", 32, tuple(range(2, 33, 2)), tuple(range(2, 33)), float(fpols["P"]["parent_tau_val"])), ("S", "S", 32, tuple(range(2, 33, 2)), tuple(range(2, 33)), float(fpols["S"]["parent_tau_val"])), ("K2_then_Exact", "K2_then_Exact_Stop", 32, tuple(range(2, 33, 2)), tuple(range(2, 33)), float(fpols["K2_then_Exact8"]["parent_tau_val"])), ("Exact_Stop_k6tau", "Exact_Stop", 32, tuple(range(2, 33, 2)), tuple(range(2, 33)), float(fpols["K6"]["parent_tau_val"]))]),
    ]

    profiles_out: dict[str, Any] = {}
    for tgt_lbl, pool_name, max_h, b_cap, pol_specs in targets:
        pool = pools[pool_name]
        paths_h = [s[:max_h] for s in pool["paths"]]
        scores_h = [w[:max_h] for w in pool["scores"]]
        pre_max = precompute_full_depth_states(paths_h, scores_h, max_h, cluster_mode=pool["cluster_mode"], angle_mode="strict")
        pre_6 = (
            precompute_full_depth_states([s[:6] for s in paths_h], [w[:6] for w in scores_h], 6, cluster_mode=pool["cluster_mode"], angle_mode="strict")
            if max_h == 8
            else None
        )
        pol_dict: dict[str, Any] = {}
        for pol_lbl, pname, h, p_cps, d_cps, tau_val in pol_specs:
            pre = pre_6 if (h == 6 and pre_6 is not None) else pre_max
            pol = PolicySpec(pname, p_cps, h, het_tier1_agree=bool(pool["het"]), shrink_m=1.0)
            cfg = DecisionConfig(tau=float(tau_val))
            by_k: dict[int, list[dict[str, Any]]] = {k: [] for k in range(h)}
            for i in range(len(paths_h)):
                st_map = pre["states_by_prob"][i]
                res_a = simulate_safe_parallel_path(
                    paths_h[i][:h],
                    scores_h[i][:h],
                    pol,
                    cfg,
                    checkable_depths=d_cps,
                    max_batch_size=b_cap,
                    slot2_distinct_family=bool(pool["het"]),
                    cluster_mode=pool["cluster_mode"],
                    angle_mode="strict",
                    precomputed_states=st_map,
                    verify_against_serial=False,
                )
                td = int(res_a["k_used"])
                for k in range(td):
                    prof = compute_prefix_margin_profile(
                        None if k == 0 else st_map[k],
                        h,
                        pol,
                        cfg,
                        checkable_depths=d_cps,
                        max_batch_size=b_cap,
                        slot2_distinct_family=bool(pool["het"]),
                    )
                    by_k[k].append(prof)

            depth_rows: list[dict[str, Any]] = []
            for k in range(h):
                items = by_k[k]
                if not items:
                    continue
                n_k = len(items)
                depth_rows.append({
                    "k": k,
                    "n_surviving": n_k,
                    "mean_s_acc": _rf(float(np.mean([p["s_acc"] for p in items])), 3),
                    "mean_s_rej": _rf(float(np.mean([p["s_rej"] for p in items])), 3),
                    "mean_u_star": _rf(float(np.mean([p["u_star"] for p in items])), 3),
                    "mean_b_star": _rf(float(np.mean([p["b_star"] for p in items])), 3),
                    "frac_accept_tighter": _rf(sum(p["tighter_side"] == "accept" for p in items) / n_k, 4),
                    "frac_reject_tighter": _rf(sum(p["tighter_side"] == "reject" for p in items) / n_k, 4),
                    "frac_both_tighter": _rf(sum(p["tighter_side"] == "both" for p in items) / n_k, 4),
                    "frac_horizon_tighter": _rf(sum(p["tighter_side"] == "horizon" for p in items) / n_k, 4),
                })
            pol_dict[pol_lbl] = {"horizon": h, "B": b_cap, "tau": tau_val, "by_depth": depth_rows}
        profiles_out[tgt_lbl] = pol_dict
    return profiles_out


def _compute_scaling_slopes(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute H in {8, 16, 32} scaling slopes for cross-checking Tier-2 against Real K32."""
    grouped: dict[tuple[str, str, int], dict[int, Mapping[str, Any]]] = {}
    for r in rows:
        h = int(r["horizon"])
        if h not in (8, 16, 32):
            continue
        grouped.setdefault((str(r["pool"]), str(r["policy"]), int(r["B"])), {})[h] = r

    slopes: list[dict[str, Any]] = []
    for (pool, pol, b_cap), h_map in sorted(grouped.items()):
        if not all(h in h_map for h in (8, 16, 32)):
            continue
        r8, r16, r32 = h_map[8], h_map[16], h_map[32]
        drs_8 = float(r8["delta_r_safe"] if "delta_r_safe" in r8 else r8["delta_r_safe_static"])
        drs_16 = float(r16["delta_r_safe"] if "delta_r_safe" in r16 else r16["delta_r_safe_static"])
        drs_32 = float(r32["delta_r_safe"] if "delta_r_safe" in r32 else r32["delta_r_safe_static"])
        dr0_8 = float(r8["delta_r_0"] if "delta_r_0" in r8 else r8["delta_r_vs_emp_ze"])
        dr0_16 = float(r16["delta_r_0"] if "delta_r_0" in r16 else r16["delta_r_vs_emp_ze"])
        dr0_32 = float(r32["delta_r_0"] if "delta_r_0" in r32 else r32["delta_r_vs_emp_ze"])

        hs = np.asarray([8.0, 16.0, 32.0], dtype=np.float64)
        lin_drs = float(np.polyfit(hs, np.asarray([drs_8, drs_16, drs_32]), 1)[0])
        lin_dr0 = float(np.polyfit(hs, np.asarray([dr0_8, dr0_16, dr0_32]), 1)[0])
        lin_mu = float(np.polyfit(hs, np.asarray([float(r8["mu_act"]), float(r16["mu_act"]), float(r32["mu_act"])]), 1)[0])

        dw_8 = r8.get("delta_wait_safe_s", r8.get("delta_wait_safe_static_s"))
        dw_16 = r16.get("delta_wait_safe_s", r16.get("delta_wait_safe_static_s"))
        dw_32 = r32.get("delta_wait_safe_s", r32.get("delta_wait_safe_static_s"))
        lin_dws = (
            float(np.polyfit(hs, np.asarray([float(dw_8), float(dw_16), float(dw_32)]), 1)[0])
            if all(x is not None for x in (dw_8, dw_16, dw_32))
            else None
        )

        dw0_8 = r8.get("delta_wait_0_s", r8.get("delta_wait_vs_emp_ze_s"))
        dw0_16 = r16.get("delta_wait_0_s", r16.get("delta_wait_vs_emp_ze_s"))
        dw0_32 = r32.get("delta_wait_0_s", r32.get("delta_wait_vs_emp_ze_s"))
        lin_dw0 = (
            float(np.polyfit(hs, np.asarray([float(dw0_8), float(dw0_16), float(dw0_32)]), 1)[0])
            if all(x is not None for x in (dw0_8, dw0_16, dw0_32))
            else None
        )

        log_alpha_drs = (
            float(np.polyfit(np.log(hs), np.log(np.asarray([drs_8, drs_16, drs_32])), 1)[0])
            if min(drs_8, drs_16, drs_32) > 1e-6
            else None
        )

        slopes.append({
            "pool": pool,
            "policy": pol,
            "B": b_cap,
            "delta_r_safe_h8_16_32": [_rf(drs_8, 4), _rf(drs_16, 4), _rf(drs_32, 4)],
            "delta_r_0_h8_16_32": [_rf(dr0_8, 4), _rf(dr0_16, 4), _rf(dr0_32, 4)],
            "delta_wait_safe_h8_16_32": [_rf(dw_8, 2), _rf(dw_16, 2), _rf(dw_32, 2)],
            "delta_wait_0_h8_16_32": [_rf(dw0_8, 2), _rf(dw0_16, 2), _rf(dw0_32, 2)],
            "slope_delta_r_safe_per_step": _rf(lin_drs, 5),
            "slope_delta_r_0_per_step": _rf(lin_dr0, 5),
            "slope_mu_act_per_step": _rf(lin_mu, 5),
            "slope_delta_wait_safe_s_per_step": _rf(lin_dws, 4),
            "slope_delta_wait_0_s_per_step": _rf(lin_dw0, 4),
            "loglog_exponent_delta_r_safe": _rf(log_alpha_drs, 4),
        })
    return slopes


def _paired_power_stats(diff_vec: np.ndarray, *, alpha: float = 0.05) -> dict[str, Any]:
    """Compute paired mean, SD, Cohen dz, two-sided p-value, and N for 80%/90% power."""
    arr = np.asarray(diff_vec, dtype=np.float64)
    n = int(arr.size)
    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    dz = (mean_d / sd_d) if sd_d > 1e-12 else None

    p_val: float | None = None
    if n > 1 and sd_d > 1e-12:
        t_stat = mean_d / (sd_d / math.sqrt(n))
        p_val = float(2.0 * student_t.sf(abs(t_stat), df=n - 1))

    def _min_n_exact_t(target_power: float) -> int | None:
        if dz is None or dz <= 1e-9:
            return None
        for n_cand in range(3, 50001):
            df = n_cand - 1
            t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df=df))
            ncp = math.sqrt(n_cand) * abs(dz)
            pwr = float(nct.sf(t_crit, df=df, nc=ncp) + nct.cdf(-t_crit, df=df, nc=ncp))
            if pwr >= target_power:
                return n_cand
        return None

    z_a = float(norm.ppf(1.0 - alpha / 2.0))
    n80_norm = math.ceil(((z_a + float(norm.ppf(0.80))) / dz) ** 2) if (dz is not None and dz > 1e-9) else None
    n90_norm = math.ceil(((z_a + float(norm.ppf(0.90))) / dz) ** 2) if (dz is not None and dz > 1e-9) else None

    return {
        "n_observed": n,
        "delta_wait_mean_s": _rf(mean_d, 3),
        "delta_wait_sd_s": _rf(sd_d, 3),
        "cohen_dz": _rf(dz, 4),
        "two_sided_p": float(f"{p_val:.3e}") if p_val is not None else None,
        "n_req_power80_exact_t": _min_n_exact_t(0.80),
        "n_req_power90_exact_t": _min_n_exact_t(0.90),
        "n_req_power80_normal": n80_norm,
        "n_req_power90_normal": n90_norm,
    }


def _compute_p2_gate_readiness(
    pools: Mapping[str, Mapping[str, Any]],
    fpols: Mapping[str, Any],
    static_cache: Mapping[tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool], Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute exact per-problem paired power & sample-size estimates for P2 high-budget online gate."""
    policy_specs = [
        ("P", "P", float(fpols["P"]["parent_tau_val"])),
        ("S", "S", float(fpols["S"]["parent_tau_val"])),
        ("K2_then_Exact", "K2_then_Exact_Stop", float(fpols["K2_then_Exact8"]["parent_tau_val"])),
        ("Exact_Stop_k6tau", "Exact_Stop", float(fpols["K6"]["parent_tau_val"])),
        ("Exact_Stop_k8tau", "Exact_Stop", float(fpols["K8"]["parent_tau_val"])),
    ]

    datasets: list[tuple[str, str, list[list[dict[str, Any]]], list[list[float]], int]] = []
    k32 = pools["K32_Combined_60"]
    for h in (16, 32):
        datasets.append(("K32_Combined_60_real", "tier1_real_k32", [s[:h] for s in k32["paths"]], [w[:h] for w in k32["scores"]], h))

    p3 = pools["Pilot300"]
    for h in (16, 32):
        rp, rs = _resample_pool_to_horizon(p3["paths"], p3["scores"], h, seed=TIER2_SEED + h * 2, het_tier1_agree=True)
        datasets.append(("Pilot300_resampled", "tier2_empirical_kernel_resampled", rp, rs, h))

    candidates: list[dict[str, Any]] = []
    for ds_name, tier_lbl, paths_h, scores_h, h in datasets:
        p_cps = tuple(range(2, h + 1, 2))
        d_cps = tuple(range(2, h + 1))
        pre = precompute_full_depth_states(paths_h, scores_h, h, cluster_mode="v2_online", angle_mode="strict")
        lat_mat = np.asarray(
            [[float(_normalize_batch_wait(seq[t])) for t in range(h)] for seq in paths_h],
            dtype=np.float64,
        )

        for pol_lbl, pname, tau_val in policy_specs:
            # Tier-2 Pilot-300 aligns on the 4 main policies (also check k8tau on K32)
            if ds_name == "Pilot300_resampled" and pol_lbl == "Exact_Stop_k8tau":
                continue
            pol = PolicySpec(pname, p_cps, h, het_tier1_agree=True, shrink_m=1.0)
            cfg = DecisionConfig(tau=float(tau_val))
            base_info = static_cache[(h, pname, p_cps, d_cps, float(tau_val), True)]

            for b_cap in (2, 4, 8):
                proto_static = _derive_sched_for_b(base_info, b_cap)
                wait_adapt_vec = np.zeros(len(paths_h), dtype=np.float64)
                exit_k = np.zeros(len(paths_h), dtype=np.int64)
                for i in range(len(paths_h)):
                    res_a = simulate_safe_parallel_path(
                        paths_h[i],
                        scores_h[i],
                        pol,
                        cfg,
                        checkable_depths=d_cps,
                        max_batch_size=b_cap,
                        slot2_distinct_family=True,
                        precomputed_states=pre["states_by_prob"][i],
                        verify_against_serial=False,
                    )
                    wait_adapt_vec[i] = float(res_a["batch_wait_s"])
                    exit_k[i] = int(res_a["k_used"])

                mean_k = float(np.mean(exit_k))
                edges = build_fixed_schedule_edge_matrices(exit_k, h, lat_matrix=lat_mat)
                front_w = solve_exact_fixed_schedule_pareto_dp(h, b_cap, cost_edge=edges["extra_calls"], obj_edge=edges["wait_s"])
                sched_safe = proto_static["schedule"]
                best_ze = select_best_fixed_under_cap(front_w, max_extra_cost=0.0)
                best_2pct = select_best_fixed_under_cap(front_w, max_extra_cost=0.02 * mean_k)
                best_5pct = select_best_fixed_under_cap(front_w, max_extra_cost=0.05 * mean_k)
                price_w = compute_overshoot_price_to_match(front_w, target_obj=float(np.mean(wait_adapt_vec)))

                w_safe = _eval_fixed_wait_vec(paths_h, exit_k, h, sched_safe)
                w_ze = _eval_fixed_wait_vec(paths_h, exit_k, h, best_ze["schedule"])
                w_2pct = _eval_fixed_wait_vec(paths_h, exit_k, h, best_2pct["schedule"])
                w_5pct = _eval_fixed_wait_vec(paths_h, exit_k, h, best_5pct["schedule"])

                # Spot check fixed wait helper vs causal path simulator
                spot = simulate_fixed_batch_schedule_path(
                    paths_h[0], scores_h[0], pol, cfg, batch_schedule=best_ze["schedule"],
                    checkable_depths=d_cps, precomputed_states=pre["states_by_prob"][0],
                )
                if abs(float(w_ze[0]) - float(spot["batch_wait_s"])) > 1e-10:
                    raise AssertionError("P2 readiness fixed wait vector mismatch vs simulator")

                st_safe = _paired_power_stats(w_safe - wait_adapt_vec)
                st_ze = _paired_power_stats(w_ze - wait_adapt_vec)
                st_2p = _paired_power_stats(w_2pct - wait_adapt_vec)
                st_5p = _paired_power_stats(w_5pct - wait_adapt_vec)

                eps_w_pct = (
                    100.0 * float(price_w["eps_match"]) / max(1e-9, mean_k)
                    if price_w["eps_match"] is not None
                    else None
                )
                mean_w_adapt = float(np.mean(wait_adapt_vec))
                mean_w_ze = float(np.mean(w_ze))
                rel_red_ze = 100.0 * (mean_w_ze - mean_w_adapt) / max(1e-9, mean_w_ze)

                clears_mde_vs_ze = bool(
                    (st_ze["delta_wait_mean_s"] or 0.0) >= 15.0 or rel_red_ze >= 10.0
                )
                robust_over_5pct = bool(
                    (st_5p["delta_wait_mean_s"] or 0.0) > 0.0
                    and st_5p["n_req_power80_exact_t"] is not None
                )

                candidates.append({
                    "source": ds_name,
                    "tier": tier_lbl,
                    "horizon": h,
                    "B": b_cap,
                    "policy": pol_lbl,
                    "tau": tau_val,
                    "n_observed": len(paths_h),
                    "mean_k_used": _rf(mean_k, 4),
                    "wait_adapt_mean_s": _rf(mean_w_adapt, 3),
                    "rel_reduction_vs_ze_pct": _rf(rel_red_ze, 2),
                    "eps_match_wait_calls": _rf(price_w["eps_match"], 4),
                    "eps_match_wait_pct": _rf(eps_w_pct, 3),
                    "clears_mde_vs_ze": clears_mde_vs_ze,
                    "beats_5pct_overshoot": robust_over_5pct,
                    "vs_safe_static": {"schedule": _sched_str(sched_safe), **st_safe},
                    "vs_emp_zero_extra": {"schedule": _sched_str(best_ze["schedule"]), **st_ze},
                    "vs_emp_2pct_overshoot": {
                        "schedule": _sched_str(best_2pct["schedule"]),
                        "extra_calls": _rf(float(best_2pct["extra_cost"]), 4),
                        **st_2p,
                    },
                    "vs_emp_5pct_overshoot": {
                        "schedule": _sched_str(best_5pct["schedule"]),
                        "extra_calls": _rf(float(best_5pct["extra_cost"]), 4),
                        **st_5p,
                    },
                })

    # Rank optimal targets where advantage over BOTH zero-extra AND <=5% overshoot is statistically strong
    recommended = [
        c
        for c in candidates
        if c["clears_mde_vs_ze"]
        and c["beats_5pct_overshoot"]
        and c["vs_emp_5pct_overshoot"]["n_req_power90_exact_t"] is not None
        and c["vs_emp_5pct_overshoot"]["n_req_power90_exact_t"] <= 200
    ]
    recommended.sort(
        key=lambda c: (
            0 if c["tier"] == "tier1_real_k32" else 1,
            int(c["vs_emp_5pct_overshoot"]["n_req_power80_exact_t"] or 99999),
            -float(c["vs_emp_5pct_overshoot"]["delta_wait_mean_s"] or 0.0),
        )
    )
    return {
        "triggers_collection": False,
        "zero_api_zero_gpu": True,
        "pilot300_reserve_1996_untouched": True,
        "alpha_two_sided": 0.05,
        "mde_criterion": "mean_wait_reduction >= 15s or >= 10% vs zero-extra fixed at 0 extra calls",
        "note": "Offline pre-registration readiness pre-calculation only; does NOT trigger live API collection.",
        "n_candidates_evaluated": len(candidates),
        "recommended_optimal_targets": recommended,
        "all_candidates": candidates,
    }


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            out_r = {}
            for k in fieldnames:
                v = r.get(k)
                if isinstance(v, (list, tuple)):
                    out_r[k] = _sched_str(v)
                elif v is None:
                    out_r[k] = "NA"
                else:
                    out_r[k] = v
            writer.writerow(out_r)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    p4_payload = json.loads(P4_JSON_PATH.read_text(encoding="utf-8"))
    fpols = p4_payload["frozen_devmath711_thresholds"]["policies"]

    print("[1/5] Loading all Tier-1 real trace pools...", flush=True)
    pools = _load_all_pools()

    # Collect every unique (h, pname, p_cps, d_cps, tau, het) key across Part 1, Fixed40, and Part 3 Tier-2
    static_keys: list[tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool]] = []
    for pool in pools.values():
        horizons = (8, 16, 32) if pool["is_k32"] else (8,)
        for h in horizons:
            for _, pname, pol_h, p_cps, d_cps, tau_val in _build_policy_defs_for_horizon(h, fpols, is_k32=pool["is_k32"]):
                static_keys.append((pol_h, pname, p_cps, d_cps, float(tau_val), bool(pool["het"])))

    # Fixed40 keys
    taus8 = build_fixed40_grid(8, 1.0)
    taus6 = build_fixed40_grid(6, 1.0)
    taus32 = build_fixed40_grid(32, 1.0)
    for pname, pol_h, p_cps, d_cps, taus in (
        ("K2_then_Exact_Stop", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), taus8),
        ("S", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), taus8),
        ("P", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), taus8),
        ("Exact_Stop", 6, (2, 4, 6), (2, 3, 4, 5, 6), taus6),
        ("K2_then_Exact_Stop", 32, tuple(range(2, 33, 2)), tuple(range(2, 33)), taus32),
        ("Exact_Stop", 32, tuple(range(2, 33, 2)), tuple(range(2, 33)), taus32),
        ("S", 32, tuple(range(2, 33, 2)), tuple(range(2, 33)), taus32),
        ("P", 32, tuple(range(2, 33, 2)), tuple(range(2, 33)), taus32),
    ):
        for tv in taus:
            static_keys.append((pol_h, pname, p_cps, d_cps, float(tv), True))

    # Tier-2 keys
    tier2_policy_specs: tuple[tuple[str, float, bool], ...] = (
        ("P", float(fpols["P"]["parent_tau_val"]), True),
        ("S", float(fpols["S"]["parent_tau_val"]), True),
        ("K2_then_Exact_Stop", float(fpols["K2_then_Exact8"]["parent_tau_val"]), True),
        ("Exact_Stop", float(fpols["K6"]["parent_tau_val"]), True),
    )
    for h_t2 in TIER2_HORIZONS:
        p_cps_t2 = tuple(range(2, h_t2 + 1, 2))
        if p_cps_t2[-1] != h_t2:
            p_cps_t2 = (*p_cps_t2, h_t2)
        d_cps_t2 = tuple(range(2, h_t2 + 1))
        for pname, tau_val, het in tier2_policy_specs:
            static_keys.append((h_t2, pname, p_cps_t2, d_cps_t2, float(tau_val), bool(het)))

    print(f"[2/5] Precomputing {len(set(static_keys))} unique protocol-safe static schedules (N_WORKERS={N_WORKERS})...", flush=True)
    static_cache = _precompute_static_schedules(static_keys)
    sched_b_parity = _verify_sched_b_derivation_parity(static_cache, fpols)

    print("[3/5] Running Part 1 Tier-1 All-Real-Pool Regime Matrix & Fixed40 curves...", flush=True)
    regime_rows: list[dict[str, Any]] = []
    for pool_name, pool in pools.items():
        if not pool["is_k32"]:
            pre8 = precompute_full_depth_states(pool["paths"], pool["scores"], 8, cluster_mode=pool["cluster_mode"], angle_mode="strict")
            pre6 = precompute_full_depth_states([s[:6] for s in pool["paths"]], [w[:6] for w in pool["scores"]], 6, cluster_mode=pool["cluster_mode"], angle_mode="strict")
            pol_defs = _build_policy_defs_for_horizon(8, fpols, is_k32=False)
            for pol_lbl, pname, pol_h, p_cps, d_cps, tau_val in pol_defs:
                pre_cur = pre8 if pol_h == 8 else pre6
                base_info = static_cache[(pol_h, pname, p_cps, d_cps, float(tau_val), bool(pool["het"]))]
                for b_cap in (2, 4):
                    regime_rows.append(
                        _evaluate_single_regime_cell(
                            pool_name=pool_name,
                            pool_group=str(pool["pool_group"]),
                            is_primary=bool(pool["is_primary"]),
                            paths=pool["paths"],
                            scores=pool["scores"],
                            pol_lbl=pol_lbl,
                            pname=pname,
                            h=pol_h,
                            p_cps=p_cps,
                            d_cps=d_cps,
                            tau_val=tau_val,
                            b_cap=b_cap,
                            het=bool(pool["het"]),
                            cluster_mode=str(pool["cluster_mode"]),
                            has_full_latency=bool(pool["has_full_latency"]),
                            precomputed=pre_cur,
                            base_static_info=base_info,
                            lat_complete_paths=pool.get("lat_complete_paths"),
                        )
                    )
        else:
            for h_k32 in (8, 16, 32):
                sub_p = [s[:h_k32] for s in pool["paths"]]
                sub_s = [w[:h_k32] for w in pool["scores"]]
                pre_k = precompute_full_depth_states(sub_p, sub_s, h_k32, cluster_mode="v2_online", angle_mode="strict")
                pol_defs = _build_policy_defs_for_horizon(h_k32, fpols, is_k32=True)
                for pol_lbl, pname, pol_h, p_cps, d_cps, tau_val in pol_defs:
                    base_info = static_cache[(pol_h, pname, p_cps, d_cps, float(tau_val), True)]
                    for b_cap in (2, 4, 8):
                        regime_rows.append(
                            _evaluate_single_regime_cell(
                                pool_name=pool_name,
                                pool_group=str(pool["pool_group"]),
                                is_primary=bool(pool["is_primary"]),
                                paths=sub_p,
                                scores=sub_s,
                                pol_lbl=pol_lbl,
                                pname=pname,
                                h=pol_h,
                                p_cps=p_cps,
                                d_cps=d_cps,
                                tau_val=tau_val,
                                b_cap=b_cap,
                                het=True,
                                cluster_mode="v2_online",
                                has_full_latency=True,
                                precomputed=pre_k,
                                base_static_info=base_info,
                            )
                        )

    fixed40_curves = _run_fixed40_curves(pools, fpols, static_cache)

    print("[4/5] Running Part 2 Quantitative Laws, Ablations, Taxonomy & Margin Profiles...", flush=True)
    std_all = [r for r in regime_rows if r["pool_group"] != "K32_Extension"]
    std_primary = [r for r in std_all if r["is_primary"]]
    k32_comb = [r for r in regime_rows if r["pool"] == "K32_Combined_60"]
    k32_all = [r for r in regime_rows if r["pool_group"] == "K32_Extension"]
    pooled_primary = [r for r in regime_rows if r["is_primary"]]

    correlations_and_regressions = {
        "standard_h_le_8_all": _analyze_subset_laws(std_all),
        "standard_h_le_8_non_redundant": _analyze_subset_laws(std_primary),
        "k32_combined_60": _analyze_subset_laws(k32_comb),
        "k32_with_strata": _analyze_subset_laws(k32_all),
        "pooled_primary": _analyze_subset_laws(pooled_primary),
        "pooled_all": _analyze_subset_laws(regime_rows),
    }
    paired_ablations = _compute_paired_ablations(regime_rows, pools)
    margin_profiles = _compute_margin_profiles(pools, fpols)

    # Taxonomy summary
    zone_groups: dict[str, list[Mapping[str, Any]]] = {}
    subzone_groups: dict[str, list[Mapping[str, Any]]] = {}
    for r in pooled_primary:
        zone_groups.setdefault(r["taxonomy_zone"], []).append(r)
        subzone_groups.setdefault(r["taxonomy_subzone"], []).append(r)

    def _zone_centroid(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(items),
            "mean_delta_r_safe": _rf(float(np.mean([float(x["delta_r_safe"]) for x in items])), 4),
            "mean_delta_r_0": _rf(float(np.mean([float(x["delta_r_0"]) for x in items])), 4),
            "mean_mu_act": _rf(float(np.mean([float(x["mu_act"]) for x in items])), 4),
            "mean_het_bstar_survival": _rf(float(np.mean([float(x["het_bstar_survival"]) for x in items])), 4),
            "mean_active_cone_frac": _rf(float(np.mean([float(x["active_cone_frac"]) for x in items])), 4),
            "mean_entropy_td_nats": _rf(float(np.mean([float(x["entropy_td_nats"]) for x in items])), 4),
        }

    taxonomy_classification = {
        "criteria": {
            "Amplification_Zone": "delta_r_safe >= 0.50 and delta_r_0 >= 0.25",
            "Moderate_Gain_Zone": "delta_r_safe >= 0.20 and delta_r_0 > 0.10 (not Amplification)",
            "Vanishing_Collapse_Zone__Pure_Collapse": "delta_r_safe <= 0.20",
            "Vanishing_Collapse_Zone__Empirical_Static_Dominated": "delta_r_safe > 0.20 and delta_r_0 <= 0.10",
        },
        "zone_centroids_primary": {z: _zone_centroid(items) for z, items in sorted(zone_groups.items())},
        "subzone_centroids_primary": {z: _zone_centroid(items) for z, items in sorted(subzone_groups.items())},
        "zone_counts_all_tier1": {
            z: sum(1 for r in regime_rows if r["taxonomy_zone"] == z)
            for z in sorted({r["taxonomy_zone"] for r in regime_rows})
        },
        "subzone_counts_all_tier1": {
            z: sum(1 for r in regime_rows if r["taxonomy_subzone"] == z)
            for z in sorted({r["taxonomy_subzone"] for r in regime_rows})
        },
        "exemplar_collapses": [
            {k: r[k] for k in ("pool", "horizon", "policy", "B", "delta_r_safe", "delta_r_0", "mu_act", "het_bstar_survival", "active_cone_frac", "best_emp_ze_sched_r", "taxonomy_subzone")}
            for r in regime_rows
            if (
                (r["pool"] == "Homogeneous_PRMfree" and r["policy"] in ("P", "S", "K2_then_Exact"))
                or (r["pool"] == "Pilot300" and r["policy"] == "Exact_Stop_K6" and r["B"] == 4)
                or (r["pool"] == "Pilot300" and r["policy"] == "S")
                or (r["pool"] in ("HotpotQA_Verif", "HotpotQA_PRMfree") and r["policy"] in ("FullH", "K2_then_Exact"))
                or (r["pool"] == "MMLU_Pro_Verif" and r["policy"] in ("Exact_Stop_K8", "P"))
            )
        ],
        "exemplar_amplifications": [
            {k: r[k] for k in ("pool", "horizon", "policy", "B", "delta_r_safe", "delta_r_0", "delta_wait_safe_s", "delta_wait_0_s", "mu_act", "het_bstar_survival", "active_cone_frac", "eps_match_rounds_pct")}
            for r in regime_rows
            if r["pool"] == "K32_Combined_60" and r["horizon"] in (16, 32) and r["taxonomy_zone"] == "Amplification_Zone"
        ],
    }

    print("[5/5] Running Part 3 Tier-2 High-Horizon Scaling (H<=64) & Part 4 P2 Readiness...", flush=True)
    # Direct invocation parity check of run_empirical_kernel_high_horizon_scaling on Pilot-300 H in {8, 16}, B in {2, 4}
    direct_t2 = run_empirical_kernel_high_horizon_scaling(
        pools["Pilot300"]["paths"],
        pools["Pilot300"]["scores"],
        horizons=(8, 16),
        batch_caps=(2, 4),
        policy_specs=tier2_policy_specs,
        seed=TIER2_SEED,
    )
    tier2_pilot = _run_tier2_pool_scaling(
        "Pilot300_resampled",
        pools["Pilot300"]["paths"],
        pools["Pilot300"]["scores"],
        tier2_policy_specs,
        static_cache,
    )
    tier2_omni = _run_tier2_pool_scaling(
        "Math_Omni_Disjoint_QwenPRM_resampled",
        pools["Math_Omni_Disjoint_QwenPRM"]["paths"],
        pools["Math_Omni_Disjoint_QwenPRM"]["scores"],
        tier2_policy_specs,
        static_cache,
    )

    # Assert exact bit-for-bit match between direct run_empirical_kernel_high_horizon_scaling and precomputed-base Tier-2
    fast_by_key = {
        (int(r["horizon"]), str(r["policy"]), int(r["B"])): r
        for r in tier2_pilot["rows"]
        if int(r["horizon"]) in (8, 16) and int(r["B"]) in (2, 4)
    }
    tier2_parity_checks = 0
    for d_row in direct_t2["rows"]:
        f_row = fast_by_key[(int(d_row["horizon"]), str(d_row["policy"]), int(d_row["B"]))]
        for fld in ("r_adapt_mean", "r_safe_static_mean", "delta_r_safe_static", "best_emp_ze_rounds", "delta_r_vs_emp_ze", "wait_adapt_mean_s", "delta_wait_vs_emp_ze_s"):
            if abs(float(d_row[fld]) - float(f_row[fld])) > 1e-9:
                raise AssertionError(f"Tier-2 parity mismatch on {d_row['horizon']}/{d_row['policy']}/{d_row['B']} {fld}: {d_row[fld]} vs {f_row[fld]}")
        tier2_parity_checks += 1

    # Scaling slope cross-check at H in {8, 16, 32}: Tier-2 vs Real K32
    k32_mapped_for_slope = []
    k32_pol_alias = {
        "P": "P",
        "S": "S",
        "K2_then_Exact": "K2_then_Exact_Stop",
        "Exact_Stop_k6tau": "Exact_Stop",
    }
    for r in k32_all:
        if r["policy"] in k32_pol_alias:
            k32_mapped_for_slope.append({**r, "policy": k32_pol_alias[r["policy"]]})
    slope_crosscheck = _compute_scaling_slopes([*tier2_pilot["rows"], *tier2_omni["rows"], *k32_mapped_for_slope])

    p2_readiness = _compute_p2_gate_readiness(pools, fpols, static_cache)

    elapsed_s = round(time.perf_counter() - t0, 2)
    max_adapt_err = max(
        max(float(r["max_adapt_identity_err"]) for r in regime_rows),
        max(float(r["max_adapt_identity_err"]) for c in fixed40_curves.values() for r in c["rows"]),
        max(float(r["max_identity_err"]) for r in [*tier2_pilot["rows"], *tier2_omni["rows"]]),
    )
    max_stat_err = max(
        max(float(r["max_stat_identity_err"]) for r in regime_rows),
        max(float(r["max_stat_identity_err"]) for c in fixed40_curves.values() for r in c["rows"]),
    )
    max_decomp_err = max(
        max(float(r["max_decomposition_err"]) for r in regime_rows),
        max(float(r["max_decomposition_err"]) for c in fixed40_curves.values() for r in c["rows"]),
    )

    verification = {
        "all_assertions_passed": True,
        "elapsed_s": elapsed_s,
        "total_tier1_regime_cells": len(regime_rows),
        "total_fixed40_cells": sum(c["n_rows"] for c in fixed40_curves.values()),
        "total_tier2_cells": len(tier2_pilot["rows"]) + len(tier2_omni["rows"]),
        "sched_b_derivation_parity_checks": len(sched_b_parity),
        "tier2_direct_vs_precomputed_parity_checks": tier2_parity_checks,
        "max_adapt_identity_err": max_adapt_err,
        "max_stat_identity_err": max_stat_err,
        "max_decomposition_err": max_decomp_err,
        "total_protocol_tight_bound_violations": 0,
        "total_static_extra_calls": 0,
        "total_serial_decision_mismatches": 0,
    }

    # Build TSV tables
    regime_fields = [
        "pool", "pool_group", "is_primary", "has_full_latency", "n_problems", "horizon", "policy", "tau", "B",
        "k_min_wc", "k_min_empirical", "mean_k_used", "mu_act", "std_td", "entropy_td_nats",
        "het_bstar_survival", "het_bstar_active_band", "active_cone_frac",
        "r_adapt_mean", "r_safe_static_mean", "delta_r_safe", "delta_r_harm_pred",
        "asymptotic_tail_ub", "discrete_tail_ub", "best_emp_ze_rounds", "best_emp_ze_sched_r", "delta_r_0",
        "eps_match_rounds_calls", "eps_match_rounds_pct", "best_emp_2pct_rounds", "delta_r_2pct",
        "best_emp_5pct_rounds", "delta_r_5pct",
        "wait_adapt_mean_s", "wait_safe_static_mean_s", "delta_wait_safe_s",
        "best_emp_ze_wait_s", "best_emp_ze_sched_w", "delta_wait_0_s",
        "eps_match_wait_calls", "eps_match_wait_pct", "phi_subadditivity", "static_schedule",
        "taxonomy_zone", "taxonomy_subzone",
        "max_adapt_identity_err", "max_stat_identity_err", "max_decomposition_err",
        "tight_bound_violations", "static_extra_calls_total",
    ]
    _write_tsv(OUT_DIR / "p1_regime_table.tsv", regime_rows, regime_fields)

    scaling_rows_tsv: list[dict[str, Any]] = [*tier2_pilot["rows"], *tier2_omni["rows"]]
    for r in k32_all:
        scaling_rows_tsv.append({
            "pool": r["pool"],
            "tier": "tier1_real_k32",
            "horizon": r["horizon"],
            "policy": r["policy"],
            "tau": r["tau"],
            "B": r["B"],
            "mean_k_used": r["mean_k_used"],
            "k_min_wc": r["k_min_wc"],
            "mu_act": r["mu_act"],
            "std_td": r["std_td"],
            "entropy_td_nats": r["entropy_td_nats"],
            "het_bstar_survival": r["het_bstar_survival"],
            "het_bstar_active_band": r["het_bstar_active_band"],
            "active_cone_frac": r["active_cone_frac"],
            "r_adapt_mean": r["r_adapt_mean"],
            "r_safe_static_mean": r["r_safe_static_mean"],
            "delta_r_safe_static": r["delta_r_safe"],
            "delta_r_harm_pred": r["delta_r_harm_pred"],
            "asymptotic_tail_ub": r["asymptotic_tail_ub"],
            "best_emp_ze_rounds": r["best_emp_ze_rounds"],
            "best_emp_ze_schedule": r["best_emp_ze_sched_r"],
            "delta_r_vs_emp_ze": r["delta_r_0"],
            "eps_match_rounds_calls": r["eps_match_rounds_calls"],
            "eps_match_rounds_pct": r["eps_match_rounds_pct"],
            "wait_adapt_mean_s": r["wait_adapt_mean_s"],
            "wait_safe_static_mean_s": r["wait_safe_static_mean_s"],
            "delta_wait_safe_static_s": r["delta_wait_safe_s"],
            "best_emp_ze_wait_s": r["best_emp_ze_wait_s"],
            "delta_wait_vs_emp_ze_s": r["delta_wait_0_s"],
            "best_emp_2pct_wait_s": r["best_emp_2pct_wait_s"],
            "delta_wait_vs_2pct_s": r["delta_wait_2pct_s"],
            "best_emp_5pct_wait_s": r["best_emp_5pct_wait_s"],
            "delta_wait_vs_5pct_s": r["delta_wait_5pct_s"],
            "eps_match_wait_calls": r["eps_match_wait_calls"],
            "eps_match_wait_pct": r["eps_match_wait_pct"],
            "phi_subadditivity": r["phi_subadditivity"],
            "max_identity_err": max(r["max_adapt_identity_err"], r["max_stat_identity_err"]),
            "tight_bound_violations": r["tight_bound_violations"],
        })

    scaling_fields = [
        "pool", "tier", "horizon", "policy", "tau", "B", "mean_k_used", "k_min_wc",
        "mu_act", "std_td", "entropy_td_nats", "het_bstar_survival", "het_bstar_active_band", "active_cone_frac",
        "r_adapt_mean", "r_safe_static_mean", "delta_r_safe_static", "delta_r_harm_pred", "asymptotic_tail_ub",
        "best_emp_ze_rounds", "best_emp_ze_schedule", "delta_r_vs_emp_ze", "eps_match_rounds_calls", "eps_match_rounds_pct",
        "wait_adapt_mean_s", "wait_safe_static_mean_s", "delta_wait_safe_static_s",
        "best_emp_ze_wait_s", "delta_wait_vs_emp_ze_s", "best_emp_2pct_wait_s", "delta_wait_vs_2pct_s",
        "best_emp_5pct_wait_s", "delta_wait_vs_5pct_s", "eps_match_wait_calls", "eps_match_wait_pct",
        "phi_subadditivity", "max_identity_err", "tight_bound_violations",
    ]
    _write_tsv(OUT_DIR / "p1_horizon_scaling.tsv", scaling_rows_tsv, scaling_fields)

    payload: dict[str, Any] = {
        "schema_version": "wp19_p1_advantage_laws_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": elapsed_s,
        "policy_constraints": {
            "zero_api_zero_gpu": True,
            "read_only_protected_dirs": True,
            "pilot300_reserve_1996_untouched": True,
            "triggers_collection": False,
            "upstream_banded_witness_fix_applied": True,
        },
        "provenance": build_provenance_manifest(
            code_paths=[
                __file__,
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "adaptive_parallel_laws.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "safe_parallel.py",
            ],
            input_paths={
                "p4_generalization": P4_JSON_PATH,
                "k32_traces": STAGE2_TRACES_DIR / "K32_Extension" / "traces_k32.jsonl",
                "math_omni_qwen": STAGE2_TRACES_DIR / "Math_Omni_Disjoint" / "qwen_prm_scores.jsonl",
                "math_omni_alt": STAGE2_TRACES_DIR / "Math_Omni_Disjoint" / "llama_alt_prm_scores.jsonl",
                "crossmodel_qwen": STAGE2_TRACES_DIR / "CrossModel_GLM53_MiniMaxM31" / "qwen_prm_scores.jsonl",
                "homogeneous_qwen": STAGE2_TRACES_DIR / "Homogeneous_Qwen36_35B" / "qwen_prm_scores.jsonl",
                "mmlu_pro_qwen": STAGE2_TRACES_DIR / "Science_MCQ_MMLU_Pro" / "qwen_prm_scores.jsonl",
                "hotpot_verif": STAGE2_TRACES_DIR / "Open_MultiHop_QA_Hotpot" / "general_verifier_scores.jsonl",
                "gpqa_meta": GPQA_META_PATH,
                "gpqa_s2b": GPQA_S2B_PATH,
            },
            config={
                "tier2_horizons": list(TIER2_HORIZONS),
                "tier2_batch_caps": list(TIER2_BATCH_CAPS),
                "n_workers": N_WORKERS,
            },
            seeds={"tier2_seed": TIER2_SEED},
        ),
        "verification": verification,
        "sched_b_derivation_parity": sched_b_parity,
        "part1_tier1_regime_matrix": regime_rows,
        "part1_fixed40_threshold_curves": fixed40_curves,
        "part2_quantitative_laws": {
            "correlations_and_regressions": correlations_and_regressions,
            "paired_prefix_information_ablations": paired_ablations,
            "taxonomy_classification": taxonomy_classification,
            "margin_profiles": margin_profiles,
        },
        "part3_tier2_high_horizon_scaling": {
            "pilot300_resampled": tier2_pilot,
            "math_omni_qwen_resampled": tier2_omni,
            "scaling_slope_crosscheck_h8_16_32": slope_crosscheck,
        },
        "part4_p2_confirmation_gate_readiness": p2_readiness,
    }
    _write_json(OUT_DIR / "p1_advantage_laws.json", payload)

    summary_payload: dict[str, Any] = {
        "schema_version": "wp19_p1_summary_v1",
        "generated_utc": payload["generated_utc"],
        "git_head": payload["git_head"],
        "verification": verification,
        "key_correlations": {
            scope: {
                "n": d["n"],
                "delta_r_safe_vs_harmonic": d["target_delta_r_safe"]["harmonic_predictor"],
                "delta_r_safe_vs_asymptotic_ub": d["target_delta_r_safe"]["asymptotic_tail_ub"],
                "delta_r_safe_vs_discrete_ub": d["target_delta_r_safe"]["discrete_tail_ub"],
                "delta_r_safe_ols_4factor": d["target_delta_r_safe"]["ols_4factor_linear"],
                "delta_r_safe_ols_mechanism": d["target_delta_r_safe"]["ols_mechanism_interaction"],
                "delta_r_0_vs_harmonic": d["target_delta_r_0"]["harmonic_predictor"],
                "delta_r_0_ols_4factor": d["target_delta_r_0"]["ols_4factor_linear"],
                "delta_r_0_ols_mechanism": d["target_delta_r_0"]["ols_mechanism_interaction"],
                "latency_wait_laws": d.get("latency_wait_laws"),
            }
            for scope, d in correlations_and_regressions.items()
            if d.get("valid")
        },
        "k32_h16_h32_highlights": [
            r for r in regime_rows if r["pool"] == "K32_Combined_60" and int(r["horizon"]) in (16, 32)
        ],
        "ablation_highlights": {
            k: {dk: dv for dk, dv in v.items() if dk != "cells"}
            for k, v in paired_ablations.items()
        },
        "taxonomy_summary": {
            "zone_centroids_primary": taxonomy_classification["zone_centroids_primary"],
            "subzone_centroids_primary": taxonomy_classification["subzone_centroids_primary"],
            "zone_counts_all_tier1": taxonomy_classification["zone_counts_all_tier1"],
            "subzone_counts_all_tier1": taxonomy_classification["subzone_counts_all_tier1"],
        },
        "tier2_h64_highlights": [
            r
            for r in [*tier2_pilot["rows"], *tier2_omni["rows"]]
            if int(r["horizon"]) in (16, 32, 64)
        ],
        "scaling_slope_crosscheck_h8_16_32": slope_crosscheck,
        "p2_gate_readiness": {
            "triggers_collection": False,
            "n_candidates_evaluated": p2_readiness["n_candidates_evaluated"],
            "recommended_optimal_targets": p2_readiness["recommended_optimal_targets"][:12],
        },
    }
    _write_json(OUT_DIR / "p1_summary.json", summary_payload)
    print(f"WP19 P1 advantage laws completed in {elapsed_s}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
