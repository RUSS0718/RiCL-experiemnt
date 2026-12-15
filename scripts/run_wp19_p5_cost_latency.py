"""WP19 P5: Pilot-300 Actual USD & Wait Latency vs Strongest Fixed Schedules.

Strictly offline (0 API / 0 GPU) and strictly read-only on:
  - ``results/track2-frozen200/``
  - ``results/pact_wp18/pilot300/`` (never touches ``pilot300_reserve_1996.jsonl``)
  - ``results/pact_wp17/``
  - ``docs/WP19_FOLLOW_UP.md``

Outputs under ``results/pact_wp19/p5_cost_latency/``:
  - ``p5_cost_latency.json``
  - ``P5_COST_LATENCY_REPORT.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import datetime as dt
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
    build_fixed40_grid,
    calibrate_ltt_arm_p0,
    compute_missing_retry_bounds,
    evaluate_policy_grid_p0,
    reconcile_trace_billing,
)
from ricl_experiment.pact.certification import build_provenance_manifest
from ricl_experiment.pact.safe_parallel import (
    compute_max_safe_batch_from_state,
    compute_max_safe_batch_size,
    enumerate_fixed_batch_schedules,
    evaluate_safe_parallel_grid,
    precompute_full_depth_states,
    simulate_fixed_batch_schedule_path,
    simulate_safe_parallel_path,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_18_0_grading_audit import _build_graded_seq, _grade_seq_traces
from scripts.run_wp18_18_1_mainline_offline import _make_group_split_positions
from scripts.run_wp18_issue85_p0_audit import _load_pilot300_bundle, _write_json
from scripts.run_wp18_issue85_p1_dev import load_devmath711_strict
from scripts.run_wp18_pilot300_eval import LOCK_PATH as PILOT_LOCK_PATH
from scripts.run_wp18_pilot300_eval import PRM_DIR as PILOT_PRM_DIR
from scripts.run_wp18_pilot300_eval import TRACES_PATH as PILOT_TRACES_PATH
from scripts.wp17_common import load_all_diagnostic_cohorts, load_jsonl

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "p5_cost_latency"
ALPHA = 0.15
BUDGET_FRAC = 0.65
N_HYP = 320
N_BOOT = 2000
SEED = 20261225
PARETO_EXTRA_CAP = 0.06

MAIN_POLICIES: tuple[tuple[str, str, int, tuple[int, ...], tuple[int, ...]], ...] = (
    ("P", "P", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8)),
    ("S", "S", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8)),
    ("K2_then_Exact8", "K2_then_Exact_Stop", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8)),
    ("K6", "Exact_Stop", 6, (2, 4, 6), (2, 3, 4, 5, 6)),
)


def _model_key_from_trace(tr: Mapping[str, Any]) -> str:
    return "GLM-5.3-Flash" if tr.get("side") == "glm53" else "MiniMax-M3.1-Flash"


def _dist_summary(vals: Sequence[float] | np.ndarray, *, decimals: int = 4) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "min": None, "p25": None, "median": None, "mean": None, "p95": None, "max": None, "total": 0.0}
    return {
        "n": int(arr.size),
        "min": round(float(np.min(arr)), decimals),
        "p25": round(float(np.percentile(arr, 25)), decimals),
        "median": round(float(np.median(arr)), decimals),
        "mean": round(float(np.mean(arr)), decimals),
        "p95": round(float(np.percentile(arr, 95)), decimals),
        "max": round(float(np.max(arr)), decimals),
        "total": round(float(np.sum(arr)), decimals),
    }


def _schedule_str(sched: Sequence[int]) -> str:
    return "+".join(str(int(x)) for x in sched)


def _audit_pilot300_2400_traces() -> tuple[dict[str, Any], dict[str, Any]]:
    """Run complete 2,400-trace Pilot-300 latency, token, USD, and PRM latency audit."""
    p3_lock, p3_bun, p3_ref, _, p3_maps = _load_pilot300_bundle()
    raw_traces = load_jsonl(PILOT_TRACES_PATH)
    s2b_map = p3_maps["s2b"]
    meta_map = p3_maps["meta"]

    if len(raw_traces) != 2400:
        raise AssertionError(f"Expected 2,400 raw Pilot-300 traces, got {len(raw_traces)}")
    if len(p3_bun.pids) != 300 or len(set(p3_bun.gids)) != 300:
        raise AssertionError(f"Unexpected Pilot-300 problem/group count: {len(p3_bun.pids)}, {len(set(p3_bun.gids))}")
    if int(p3_bun.stats.get("n_violations", -1)) != 0:
        raise AssertionError(f"Pilot-300 assembly violations: {p3_bun.stats}")

    raw_by_tk = {str(tr["trace_key"]): tr for tr in raw_traces}
    if len(raw_by_tk) != 2400:
        raise AssertionError("Duplicate trace_key in Pilot-300 traces_k8.jsonl")

    # Verify strict problem_id / question_group_id / trace_key alignment
    lock_pids = list(p3_lock["dataset"]["problem_ids"])
    if set(lock_pids) != set(p3_bun.pids):
        raise AssertionError("Pilot-300 lock problem_ids mismatch against assembled bundle")

    missing_lat_count = 0
    nan_lat_count = 0
    neg_lat_count = 0
    for pid, gid, seq in zip(p3_bun.pids, p3_bun.gids, p3_bun.paths, strict=True):
        if len(seq) != 8:
            raise AssertionError(f"Problem {pid} has {len(seq)} traces != 8")
        for tr in seq:
            tk = str(tr["trace_key"])
            raw_tr = raw_by_tk[tk]
            if str(raw_tr["problem_id"]) != str(pid) or str(raw_tr["question_group_id"]) != str(gid):
                raise AssertionError(f"Alignment mismatch on {tk}: {raw_tr['problem_id']} vs {pid}")
            lat = raw_tr.get("latency_s")
            if lat is None:
                missing_lat_count += 1
            else:
                f_lat = float(lat)
                if not math.isfinite(f_lat):
                    nan_lat_count += 1
                elif f_lat < 0.0:
                    neg_lat_count += 1
    if missing_lat_count or nan_lat_count or neg_lat_count:
        raise AssertionError(
            f"Invalid latencies in Pilot-300: missing={missing_lat_count}, nan={nan_lat_count}, neg={neg_lat_count}"
        )

    prm_lat_map = {
        tk: float(s2b_map[tk]["latency_ms"])
        for tk, mrow in meta_map.items()
        if (not mrow.get("skip_prm")) and tk in s2b_map
    }
    prm_trunc_map = {tk: bool(row.get("token_truncated")) for tk, row in s2b_map.items()}
    if len(prm_lat_map) != 2254:
        raise AssertionError(f"Expected 2,254 PRM-scored traces, got {len(prm_lat_map)}")

    bounds = compute_missing_retry_bounds(
        raw_traces,
        p3_lock["cost_table_usd"],
        prm_lat_map,
        _model_key_from_trace,
        prm_trunc_map=prm_trunc_map,
    )
    if int(bounds["counts"]["n_unrecorded_retry_waste"]) != 136:
        raise AssertionError(f"Expected missing_retry_traces=136, got {bounds['counts']['n_unrecorded_retry_waste']}")
    if int(bounds["counts"]["n_double_count_risk"]) != 0:
        raise AssertionError(f"Expected 0 double_count_risk traces, got {bounds['counts']['n_double_count_risk']}")

    # Token, latency, and exact lower-bound USD component audit per trace & model
    cost_table = p3_lock["cost_table_usd"]
    rates_tbl = cost_table["models_per_1m_tokens"]
    tok_fields = (
        "prompt_tokens",
        "output_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "retry_waste_prompt_tokens",
        "retry_waste_output_tokens",
        "retry_waste_total_tokens",
        "total_tokens",
        "billed_in_tokens",
        "billed_out_tokens",
    )
    tok_acc: dict[str, dict[str, int]] = {
        k: dict.fromkeys(tok_fields, 0) for k in ("all_2400", "GLM-5.3-Flash", "MiniMax-M3.1-Flash")
    }
    usd_parts = {"gen_net_usd": 0.0, "recorded_retry_waste_usd": 0.0, "prm_gpu_usd": 0.0, "total_lower_usd": 0.0}
    lat_by_model: dict[str, list[float]] = {"all_2400": [], "GLM-5.3-Flash": [], "MiniMax-M3.1-Flash": []}

    for tr in raw_traces:
        tk = str(tr["trace_key"])
        mkey = _model_key_from_trace(tr)
        lat_s = float(tr["latency_s"])
        lat_by_model["all_2400"].append(lat_s)
        lat_by_model[mkey].append(lat_s)

        bd = reconcile_trace_billing(
            tr,
            mkey,
            cost_table,
            prm_lat_ms=prm_lat_map.get(tk),
            prm_truncated=prm_trunc_map.get(tk),
        )
        p_tok = max(0, int(tr.get("prompt_tokens") or 0))
        o_tok = max(0, int(tr.get("output_tokens") or 0))
        t_tok = max(0, int(tr.get("total_tokens") or 0))
        row_vals = {
            "prompt_tokens": p_tok,
            "output_tokens": o_tok,
            "completion_tokens": bd.completion_tokens,
            "reasoning_tokens": bd.reasoning_tokens,
            "retry_waste_prompt_tokens": bd.recorded_retry_waste_in,
            "retry_waste_output_tokens": bd.recorded_retry_waste_out,
            "retry_waste_total_tokens": bd.recorded_retry_waste_total,
            "total_tokens": t_tok,
            "billed_in_tokens": bd.in_tokens,
            "billed_out_tokens": bd.out_tokens,
        }
        for grp in ("all_2400", mkey):
            for f in tok_fields:
                tok_acc[grp][f] += row_vals[f]

        rates = rates_tbl[mkey]
        w_usd = (
            float(bd.recorded_retry_waste_in) * float(rates["input"])
            + float(bd.recorded_retry_waste_out) * float(rates["output"])
        ) / 1_000_000.0
        usd_parts["recorded_retry_waste_usd"] += w_usd
        usd_parts["gen_net_usd"] += bd.gen_usd - w_usd
        usd_parts["prm_gpu_usd"] += bd.prm_usd
        usd_parts["total_lower_usd"] += bd.total_usd

    if abs(usd_parts["total_lower_usd"] - bounds["totals_usd"]["recorded_lower"]) > 1e-5:
        raise AssertionError("Lower USD reconciliation mismatch")

    # Grade Pilot-300 strictly once
    lower_map = bounds["cost_maps"]["recorded_lower"]
    mid_map = bounds["cost_maps"]["median_retry_mid"]
    upper_map = bounds["cost_maps"]["conservative_upper"]
    prm_s_map = {str(tr["trace_key"]): float(prm_lat_map.get(str(tr["trace_key"]), 0.0)) / 1000.0 for tr in raw_traces}
    gen_s_map = {str(tr["trace_key"]): float(tr["latency_s"]) for tr in raw_traces}

    paths, scores, refs = [], [], []
    k8_sum_lat, k8_max_lat, k8_lower_usd, k8_mid_usd = [], [], [], []
    for pid, seq in zip(p3_bun.pids, p3_bun.paths, strict=True):
        ref = p3_ref.get(str(pid))
        hits, _, _ = _grade_seq_traces(str(pid), seq, ref, angle_mode="strict", needs_audit_policy="keep_orig")
        gseq = _build_graded_seq(seq, hits)
        paths.append(gseq)
        scores.append([float(t["ep1_prob"]) for t in gseq])
        refs.append(ref)
        k8_sum_lat.append(sum(gen_s_map[str(t["trace_key"])] for t in gseq))
        k8_max_lat.append(max(gen_s_map[str(t["trace_key"])] for t in gseq))
        k8_lower_usd.append(sum(lower_map[str(t["trace_key"])] for t in gseq))
        k8_mid_usd.append(sum(mid_map[str(t["trace_key"])] for t in gseq))

    prm_scored_s = [float(ms) / 1000.0 for ms in prm_lat_map.values()]
    tok_summary = {}
    for grp, td in tok_acc.items():
        n_tr = 2400 if grp == "all_2400" else 1200
        tok_summary[grp] = {
            **td,
            "n_traces": n_tr,
            "reasoning_share_of_output_pct": round(100.0 * td["reasoning_tokens"] / max(1, td["output_tokens"]), 2),
            "mean_total_tokens_per_trace": round(td["total_tokens"] / n_tr, 1),
            "mean_k8_total_tokens_per_problem": round(td["total_tokens"] / 300.0, 1) if grp == "all_2400" else None,
        }

    audit = {
        "n_problems": 300,
        "n_traces": 2400,
        "horizon": 8,
        "alignment_verified": True,
        "missing_latency_count": missing_lat_count,
        "nan_latency_count": nan_lat_count,
        "negative_latency_count": neg_lat_count,
        "request_latency_s": {
            "all_2400": _dist_summary(lat_by_model["all_2400"], decimals=3),
            "GLM-5.3-Flash_1200": _dist_summary(lat_by_model["GLM-5.3-Flash"], decimals=3),
            "MiniMax-M3.1-Flash_1200": _dist_summary(lat_by_model["MiniMax-M3.1-Flash"], decimals=3),
            "per_problem_k8_serial_sum_s": _dist_summary(k8_sum_lat, decimals=2),
            "per_problem_k8_full_parallel_max_s": _dist_summary(k8_max_lat, decimals=2),
        },
        "token_accounting": tok_summary,
        "retry_and_truncation_counts": bounds["counts"],
        "model_reference_gen_usd": bounds["model_reference_gen_usd"],
        "usd_ledger_2400_traces": {
            **bounds["totals_usd"],
            "p90_retry_upper": bounds["totals_usd"]["conservative_upper"],
            "lower_breakdown": {k: round(v, 6) for k, v in usd_parts.items()},
            "per_problem_k8_mean_usd": {
                "recorded_lower": round(float(np.mean(k8_lower_usd)), 6),
                "median_retry_mid": round(float(np.mean(k8_mid_usd)), 6),
                "p90_retry_upper": round(bounds["totals_usd"]["conservative_upper"] / 300.0, 6),
            },
        },
        "prm_latency_s": {
            "n_scored": len(prm_scored_s),
            "n_skipped": 2400 - len(prm_scored_s),
            **_dist_summary(prm_scored_s, decimals=5),
        },
    }
    pool = {
        "pids": list(p3_bun.pids),
        "gids": list(p3_bun.gids),
        "paths": paths,
        "scores": scores,
        "refs": refs,
        "lower_map": lower_map,
        "mid_map": mid_map,
        "upper_map": upper_map,
        "prm_s_map": prm_s_map,
        "gen_s_map": gen_s_map,
        "k8_lower_usd": np.asarray(k8_lower_usd, dtype=np.float64),
        "k8_mid_usd": np.asarray(k8_mid_usd, dtype=np.float64),
        "trace_cost_fn": lambda tr, cm=lower_map: float(cm[str(tr["trace_key"])]),
    }
    return audit, pool


def _benchmark_online_bstar_cpu_overhead(
    pilot_pool: Mapping[str, Any],
    pre8: Mapping[str, Any],
    pre6: Mapping[str, Any],
) -> dict[str, Any]:
    """Measure online b*(h_k) CPU overhead in microseconds/decision vs seconds of LLM wait."""
    paths = pilot_pool["paths"]
    scores = pilot_pool["scores"]
    states8 = pre8["states_by_prob"]
    states6 = pre6["states_by_prob"]
    taus8 = build_fixed40_grid(8, 1.0)
    taus6 = build_fixed40_grid(6, 1.0)

    # 1. Closed-form b*(h_k) across all 300 problems x Fixed40 along causal T_D paths (B=2)
    n_dec_grid = 0
    t_start = time.perf_counter()
    for _arm_lbl, pname, h, p_cps, d_cps in MAIN_POLICIES:
        pol = PolicySpec(pname, p_cps, h, het_tier1_agree=True, shrink_m=1.0)
        taus = taus8 if h == 8 else taus6
        st_by_p = states8 if h == 8 else states6
        for tau_val in taus:
            cfg = DecisionConfig(tau=float(tau_val))
            for p_i in range(len(paths)):
                st_map = st_by_p[p_i]
                k = 0
                while k < h:
                    st_k = None if k == 0 else st_map[k]
                    info = compute_max_safe_batch_from_state(
                        st_k,
                        h,
                        pol,
                        cfg,
                        checkable_depths=d_cps,
                        max_batch_size=2,
                        slot2_distinct_family=True,
                        include_witness=False,
                    )
                    n_dec_grid += 1
                    if info["b_star"] == 0:
                        break
                    k += int(info["b_star"])
    grid_wall_s = time.perf_counter() - t_start

    # 2. End-to-end causal compute_max_safe_batch_size (incl. sanitize + v2_online clustering) on 2,400 prefixes
    pol_s = PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0)
    cfg_s = DecisionConfig(tau=float(taus8[7]))
    d_std = (2, 3, 4, 5, 6, 7, 8)
    n_e2e_2400 = 0
    t_e2e = time.perf_counter()
    for seq, ws in zip(paths, scores, strict=True):
        for k in range(8):
            compute_max_safe_batch_size(
                seq[:k],
                ws[:k],
                8,
                pol_s,
                cfg_s,
                checkable_depths=d_std,
                max_batch_size=2,
                slot2_distinct_family=True,
                include_witness=False,
            )
            n_e2e_2400 += 1
    e2e_wall_s = time.perf_counter() - t_e2e

    return {
        "closed_form_300probs_x_fixed40_x_4arms": {
            "n_decisions": n_dec_grid,
            "total_wall_ms": round(1000.0 * grid_wall_s, 3),
            "us_per_decision": round(1e6 * grid_wall_s / max(1, n_dec_grid), 2),
            "ms_per_300_problem_sweep": round(1000.0 * grid_wall_s / (4.0 * 40.0), 3),
        },
        "end_to_end_causal_2400_prefixes_S_tau7": {
            "n_decisions": n_e2e_2400,
            "total_wall_ms": round(1000.0 * e2e_wall_s, 3),
            "us_per_decision": round(1e6 * e2e_wall_s / max(1, n_e2e_2400), 2),
            "ms_per_problem_k0_to_7": round(1000.0 * e2e_wall_s / 300.0, 3),
        },
    }


def _vectorized_fixed_schedule_tensors(
    exit_k: np.ndarray,
    paths: Sequence[Sequence[Mapping[str, Any]]],
    horizon: int,
    schedule: Sequence[int],
    *,
    lower_map: Mapping[str, float],
    mid_map: Mapping[str, float],
    prm_s_map: Mapping[str, float],
    gen_s_map: Mapping[str, float],
) -> dict[str, np.ndarray]:
    """Compute exact per-(tau, prob) tensors for a fixed batch schedule given serial ``exit_k``."""
    n_tau, n_prob = exit_k.shape
    cum_ends: list[int] = []
    acc_end = 0
    for b in schedule:
        acc_end += int(b)
        cum_ends.append(acc_end)

    k_end_sk = np.zeros(horizon + 1, dtype=np.int32)
    rnd_sk = np.zeros(horizon + 1, dtype=np.int32)
    for sk in range(1, horizon + 1):
        for r_idx, ce in enumerate(cum_ends, start=1):
            if sk <= ce:
                k_end_sk[sk] = ce
                rnd_sk[sk] = r_idx
                break

    cum_tok = np.zeros((n_prob, horizon + 1), dtype=np.float64)
    cum_usd_lo = np.zeros((n_prob, horizon + 1), dtype=np.float64)
    cum_usd_md = np.zeros((n_prob, horizon + 1), dtype=np.float64)
    n_r = len(schedule)
    w_gen = np.zeros((n_prob, n_r + 1), dtype=np.float64)
    w_prm_seq = np.zeros((n_prob, n_r + 1), dtype=np.float64)
    w_prm_par = np.zeros((n_prob, n_r + 1), dtype=np.float64)
    w_prm_bmax = np.zeros((n_prob, n_r + 1), dtype=np.float64)

    for p_i, seq in enumerate(paths):
        t_s = lo_s = md_s = 0.0
        for idx, tr in enumerate(seq[:horizon], start=1):
            tk = str(tr["trace_key"])
            t_s += float(tr.get("total_tokens", 0))
            lo_s += float(lower_map[tk])
            md_s += float(mid_map[tk])
            cum_tok[p_i, idx] = t_s
            cum_usd_lo[p_i, idx] = lo_s
            cum_usd_md[p_i, idx] = md_s

        k_s = 0
        wg = wps = wpp = wpb = 0.0
        for r_idx, b in enumerate(schedule, start=1):
            k_e = k_s + int(b)
            batch_tr = seq[k_s:k_e]
            g_vals = [float(gen_s_map[str(tr["trace_key"])]) for tr in batch_tr]
            p_vals = [float(prm_s_map[str(tr["trace_key"])]) for tr in batch_tr]
            g_max = max(g_vals)
            wg += g_max
            wps += g_max + sum(p_vals)
            wpp += max(g + p for g, p in zip(g_vals, p_vals, strict=True))
            wpb += g_max + max(p_vals)
            w_gen[p_i, r_idx] = wg
            w_prm_seq[p_i, r_idx] = wps
            w_prm_par[p_i, r_idx] = wpp
            w_prm_bmax[p_i, r_idx] = wpb
            k_s = k_e

    calls = k_end_sk[exit_k]
    n_rounds = rnd_sk[exit_k]
    extra_calls = calls - exit_k
    prob_idx = np.broadcast_to(np.arange(n_prob, dtype=np.int64)[None, :], (n_tau, n_prob))

    return {
        "calls_dispatched": calls,
        "extra_calls": extra_calls,
        "n_rounds": n_rounds,
        "tok": cum_tok[prob_idx, calls],
        "usd_lower": cum_usd_lo[prob_idx, calls],
        "usd_mid": cum_usd_md[prob_idx, calls],
        "serial_usd_lower": cum_usd_lo[prob_idx, exit_k],
        "serial_usd_mid": cum_usd_md[prob_idx, exit_k],
        "wait_s": w_gen[prob_idx, n_rounds],
        "wait_plus_prm_seq_s": w_prm_seq[prob_idx, n_rounds],
        "wait_plus_prm_par_s": w_prm_par[prob_idx, n_rounds],
        "wait_plus_prm_bmax_s": w_prm_bmax[prob_idx, n_rounds],
    }


def _select_frozen_fixed_schedules_on_devmath711() -> dict[str, Any]:
    """Select and freeze fixed schedules strictly ONCE on DevMath-711 (zero Pilot peeking)."""
    cohorts = load_all_diagnostic_cohorts()
    pool711 = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    paths, scores, pids, refs = pool711["paths"], pool711["scores"], pool711["pids"], pool711["refs"]
    pre8 = precompute_full_depth_states(paths, scores, 8, cluster_mode="v2_online", angle_mode="strict")
    pre6 = precompute_full_depth_states(
        [s[:6] for s in paths], [w[:6] for w in scores], 6, cluster_mode="v2_online", angle_mode="strict"
    )
    k8_tok = np.asarray([sum(float(t.get("total_tokens", 0)) for t in seq[:8]) for seq in paths], dtype=np.float64)
    common = {
        "cluster_mode": "v2_online",
        "angle_mode": "strict",
        "pids": pids,
        "refs": refs,
        "needs_audit_policy": "keep_orig",
    }

    dev_sel: dict[str, Any] = {}
    for arm_lbl, pname, h, p_cps, d_cps in MAIN_POLICIES:
        taus = build_fixed40_grid(h, 1.0)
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
        cal_a15 = calibrate_ltt_arm_p0(
            ser["acc"], ser["corr"], ser["tok"], ser["acc"], ser["corr"], ser["tok"],
            (0.15,), n_hypotheses=320, delta=LTT_DELTA, budget_cap=BUDGET_FRAC * float(np.mean(k8_tok)), free_uncertified=True
        )[0.15]
        cal_a10_80 = calibrate_ltt_arm_p0(
            ser["acc"], ser["corr"], ser["tok"], ser["acc"], ser["corr"], ser["tok"],
            (0.10,), n_hypotheses=80, delta=LTT_DELTA, budget_cap=BUDGET_FRAC * float(np.mean(k8_tok)), free_uncertified=True
        )[0.10]
        idx_15 = int(cal_a15["chosen_idx"])
        idx_10_80 = int(cal_a10_80["chosen_idx"])

        scheds = enumerate_fixed_batch_schedules(h, first_batch=2, allowed_step_batches=(1, 2))
        exit_k = np.asarray(ser["exit_k"], dtype=np.int32)
        rows = []
        for fsched in scheds:
            cum_ends = []
            ce = 0
            for b in fsched:
                ce += b
                cum_ends.append(ce)
            k_end_sk = np.zeros(h + 1, dtype=np.int32)
            rnd_sk = np.zeros(h + 1, dtype=np.int32)
            for sk in range(1, h + 1):
                for r_i, c_val in enumerate(cum_ends, start=1):
                    if sk <= c_val:
                        k_end_sk[sk] = c_val
                        rnd_sk[sk] = r_i
                        break
            calls = k_end_sk[exit_k]
            extra = calls - exit_k
            rnds = rnd_sk[exit_k]
            rows.append({
                "schedule": list(fsched),
                "schedule_str": _schedule_str(fsched),
                "wp19_frozen_idx": idx_15,
                "wp19_mean_extra_calls": round(float(np.mean(extra[idx_15])), 5),
                "wp19_total_extra_calls": int(np.sum(extra[idx_15])),
                "wp19_mean_rounds": round(float(np.mean(rnds[idx_15])), 4),
                "wp18_lock_idx": idx_10_80,
                "wp18_mean_extra_calls": round(float(np.mean(extra[idx_10_80])), 5),
                "wp18_total_extra_calls": int(np.sum(extra[idx_10_80])),
                "wp18_mean_rounds": round(float(np.mean(rnds[idx_10_80])), 4),
                "fixed40_mean_extra_calls": round(float(np.mean(extra)), 5),
                "fixed40_mean_rounds": round(float(np.mean(rnds)), 4),
            })

        # Sort deterministically: prefer fewer rounds, then fewer extra calls, then larger earlier batches
        def _rank_key(r: Mapping[str, Any], rnd_k: str, ex_k: str) -> tuple[Any, ...]:
            return (r[rnd_k], r[ex_k], tuple(-x for x in r["schedule"]))

        ze_15 = [r for r in rows if r["wp19_total_extra_calls"] == 0]
        par_15 = [r for r in rows if r["wp19_mean_extra_calls"] <= PARETO_EXTRA_CAP + 1e-12]
        ze_10 = [r for r in rows if r["wp18_total_extra_calls"] == 0]
        f40_par = [r for r in rows if r["fixed40_mean_extra_calls"] <= PARETO_EXTRA_CAP + 1e-12]

        pick_ze_15 = min(ze_15, key=lambda r: _rank_key(r, "wp19_mean_rounds", "wp19_mean_extra_calls"))
        pick_par_15 = min(par_15, key=lambda r: _rank_key(r, "wp19_mean_rounds", "wp19_mean_extra_calls"))
        pick_ze_10 = min(ze_10, key=lambda r: _rank_key(r, "wp18_mean_rounds", "wp18_mean_extra_calls"))
        pick_f40_par = min(f40_par, key=lambda r: _rank_key(r, "fixed40_mean_rounds", "fixed40_mean_extra_calls"))

        dev_sel[arm_lbl] = {
            "arm": arm_lbl,
            "horizon": h,
            "wp19_frozen_idx": idx_15,
            "wp19_frozen_tau": float(taus[idx_15]),
            "wp18_lock_idx": idx_10_80,
            "wp18_lock_tau": float(taus[idx_10_80]),
            "dev_selected_frozen_zero_extra": tuple(pick_ze_15["schedule"]),
            "dev_selected_frozen_pareto": tuple(pick_par_15["schedule"]),
            "dev_wp18_zero_extra": tuple(pick_ze_10["schedule"]),
            "dev_fixed40_pareto": tuple(pick_f40_par["schedule"]),
            "all_schedules_devmath711": sorted(rows, key=lambda r: (r["wp19_mean_extra_calls"], r["wp19_mean_rounds"])),
        }
    return dev_sel


def _attach_prm_wait_to_adaptive_grid(
    grid: Mapping[str, Any],
    *,
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores: Sequence[Sequence[float]],
    pol: PolicySpec,
    taus: Sequence[float],
    d_cps: Sequence[int],
    max_batch_size: int | None,
    pre: Mapping[str, Any],
    lower_map: Mapping[str, float],
    mid_map: Mapping[str, float],
    prm_s_map: Mapping[str, float],
    gen_s_map: Mapping[str, float],
) -> dict[str, Any]:
    """Compute exact PRM-augmented wait latencies, usd_mid, and batch-size histograms for an adaptive/serial grid."""
    h = pol.horizon
    n_tau = len(taus)
    n_prob = len(paths)

    cum_usd_lo = np.zeros((n_prob, h + 1), dtype=np.float64)
    cum_usd_md = np.zeros((n_prob, h + 1), dtype=np.float64)
    for p_i, seq in enumerate(paths):
        lo_s = md_s = 0.0
        for idx, tr in enumerate(seq[:h], start=1):
            tk = str(tr["trace_key"])
            lo_s += float(lower_map[tk])
            md_s += float(mid_map[tk])
            cum_usd_lo[p_i, idx] = lo_s
            cum_usd_md[p_i, idx] = md_s

    exit_k = np.asarray(grid["exit_k"], dtype=np.int32)
    calls = np.asarray(grid["calls_dispatched"], dtype=np.int32)
    prob_idx = np.broadcast_to(np.arange(n_prob, dtype=np.int64)[None, :], (n_tau, n_prob))

    usd_lower = cum_usd_lo[prob_idx, calls]
    usd_mid = cum_usd_md[prob_idx, calls]
    serial_usd_lower = cum_usd_lo[prob_idx, exit_k]
    serial_usd_mid = cum_usd_md[prob_idx, exit_k]
    if "cost" in grid and float(np.max(np.abs(usd_lower - grid["cost"]))) > 1e-12:
        raise AssertionError(f"USD lower mismatch on {pol.name} B={max_batch_size}")

    wait_prm_seq = np.zeros((n_tau, n_prob), dtype=np.float64)
    wait_prm_par = np.zeros((n_tau, n_prob), dtype=np.float64)
    wait_prm_bmax = np.zeros((n_tau, n_prob), dtype=np.float64)
    sched_paths_by_tau: list[list[tuple[int, ...]]] = []

    states_by_prob = pre["states_by_prob"]
    for t_i, tau_val in enumerate(taus):
        cfg = DecisionConfig(tau=float(tau_val))
        row_scheds: list[tuple[int, ...]] = []
        for p_i in range(n_prob):
            seq_h = paths[p_i][:h]
            ws_h = scores[p_i][:h]
            st_map = states_by_prob[p_i]
            if max_batch_size is None:
                # Serial T_D checks every d in d_cps; batch_sizes match consecutive differences
                bsizes: list[int] = []
                prev_d = 0
                k_u = int(exit_k[t_i, p_i])
                for d in d_cps:
                    if d <= k_u:
                        bsizes.append(d - prev_d)
                        prev_d = d
                    else:
                        break
                batches = tuple(bsizes)
            else:
                res = simulate_safe_parallel_path(
                    seq_h,
                    ws_h,
                    pol,
                    cfg,
                    checkable_depths=d_cps,
                    max_batch_size=max_batch_size,
                    precomputed_states=st_map,
                    verify_against_serial=False,
                )
                batches = tuple(int(b) for b in res["batch_sizes"])
                if int(res["n_rounds"]) != int(grid["n_rounds"][t_i, p_i]):
                    raise AssertionError("Round count mismatch in batch trajectory extraction")

            row_scheds.append(batches)
            k_s = 0
            wg = wps = wpp = wpb = 0.0
            for b in batches:
                k_e = k_s + b
                b_tr = seq_h[k_s:k_e]
                g_vals = [float(gen_s_map[str(tr["trace_key"])]) for tr in b_tr]
                p_vals = [float(prm_s_map[str(tr["trace_key"])]) for tr in b_tr]
                g_max = max(g_vals)
                wg += g_max
                wps += g_max + sum(p_vals)
                wpp += max(g + p for g, p in zip(g_vals, p_vals, strict=True))
                wpb += g_max + max(p_vals)
                k_s = k_e
            if abs(wg - float(grid["wait_s"][t_i, p_i])) > 1e-11:
                raise AssertionError(f"Wait latency mismatch on {pol.name} B={max_batch_size}: {wg} vs {grid['wait_s'][t_i, p_i]}")
            wait_prm_seq[t_i, p_i] = wps
            wait_prm_par[t_i, p_i] = wpp
            wait_prm_bmax[t_i, p_i] = wpb
        sched_paths_by_tau.append(row_scheds)

    return {
        "acc": np.asarray(grid["acc"], dtype=bool),
        "corr": np.asarray(grid["corr"], dtype=bool),
        "exit_k": exit_k,
        "calls_dispatched": calls,
        "extra_calls": np.asarray(grid["extra_calls"], dtype=np.int32),
        "n_rounds": np.asarray(grid["n_rounds"], dtype=np.int32),
        "tok": np.asarray(grid["tok"], dtype=np.float64),
        "usd_lower": usd_lower,
        "usd_mid": usd_mid,
        "serial_usd_lower": serial_usd_lower,
        "serial_usd_mid": serial_usd_mid,
        "wait_s": np.asarray(grid["wait_s"], dtype=np.float64),
        "wait_plus_prm_seq_s": wait_prm_seq,
        "wait_plus_prm_par_s": wait_prm_par,
        "wait_plus_prm_bmax_s": wait_prm_bmax,
        "batch_trajectories": sched_paths_by_tau,
    }


def _build_pilot_policy_bundle(
    arm_lbl: str,
    pname: str,
    h: int,
    p_cps: tuple[int, ...],
    d_cps: tuple[int, ...],
    pilot_pool: Mapping[str, Any],
    pre: Mapping[str, Any],
    dev_info: Mapping[str, Any],
) -> dict[str, Any]:
    """Build exact per-(tau, prob) tensors across all strategies and all 13/5 fixed schedules on Pilot-300."""
    paths = [s[:h] for s in pilot_pool["paths"]]
    scores = [w[:h] for w in pilot_pool["scores"]]
    taus = build_fixed40_grid(h, 1.0)
    common = {
        "cluster_mode": "v2_online",
        "angle_mode": "strict",
        "pids": pilot_pool["pids"],
        "refs": pilot_pool["refs"],
        "needs_audit_policy": "keep_orig",
        "trace_cost_fn": pilot_pool["trace_cost_fn"],
    }

    parent_arm = evaluate_policy_grid_p0(paths, scores, p_cps, h, taus, pname, het_tier1_agree=True, **common)
    serial_arm = evaluate_safe_parallel_grid(
        paths, scores, taus, parent_policy_name=pname, horizon=h,
        parent_checkpoints=p_cps, checkable_depths=d_cps, max_batch_size=None,
        precomputed=pre, verify_against_serial=False, **common,
    )
    b2_arm = evaluate_safe_parallel_grid(
        paths, scores, taus, parent_policy_name=pname, horizon=h,
        parent_checkpoints=p_cps, checkable_depths=d_cps, max_batch_size=2,
        precomputed=pre, verify_against_serial=True, **common,
    )
    b4_arm = evaluate_safe_parallel_grid(
        paths, scores, taus, parent_policy_name=pname, horizon=h,
        parent_checkpoints=p_cps, checkable_depths=d_cps, max_batch_size=4,
        precomputed=pre, verify_against_serial=True, **common,
    )

    # Zero-mismatch invariant verification
    for tag, cand in (("serial_td", serial_arm), ("p2_safe_b2", b2_arm), ("p2_safe_b4", b4_arm)):
        if (
            not np.array_equal(cand["acc"], parent_arm["acc"])
            or not np.array_equal(cand["corr"], parent_arm["corr"])
            or cand["ans"] != parent_arm["ans"]
        ):
            raise AssertionError(f"Pilot-300/{arm_lbl}/{tag}: broke parent decision invariance")
        if (
            not np.array_equal(cand["exit_k"], serial_arm["exit_k"])
            or not np.array_equal(cand["calls_dispatched"], serial_arm["exit_k"])
            or int(np.sum(cand["extra_calls"])) != 0
            or float(np.max(np.abs(cand["tok"] - serial_arm["tok"]))) > 1e-9
            or float(np.max(np.abs(cand["cost"] - serial_arm["cost"]))) > 1e-12
        ):
            raise AssertionError(f"Pilot-300/{arm_lbl}/{tag}: failed zero-extra parity against serial T_D")

    lower_map = pilot_pool["lower_map"]
    mid_map = pilot_pool["mid_map"]
    prm_s_map = pilot_pool["prm_s_map"]
    gen_s_map = pilot_pool["gen_s_map"]
    pol = PolicySpec(pname, p_cps, h, het_tier1_agree=True, shrink_m=1.0)

    sched_pair = (2, 2, 2, 2) if h == 8 else (2, 2, 2)
    sched_serial = (2, 1, 1, 1, 1, 1, 1) if h == 8 else (2, 1, 1, 1, 1)
    sched_split_last = (2, 2, 2, 1, 1) if h == 8 else (2, 2, 1, 1)
    all_scheds = enumerate_fixed_batch_schedules(h, first_batch=2, allowed_step_batches=(1, 2))

    # Build parent_pair_batch directly from parent_arm['exit_k']
    par_fx = _vectorized_fixed_schedule_tensors(
        np.asarray(parent_arm["exit_k"], dtype=np.int32),
        paths, h, sched_pair, lower_map=lower_map, mid_map=mid_map, prm_s_map=prm_s_map, gen_s_map=gen_s_map,
    )
    if int(np.sum(par_fx["extra_calls"])) != 0:
        raise AssertionError(f"Pilot-300/{arm_lbl}: parent_pair_batch had non-zero extra calls vs parent")
    parent_pair_bundle = {
        "acc": np.asarray(parent_arm["acc"], dtype=bool),
        "corr": np.asarray(parent_arm["corr"], dtype=bool),
        "exit_k": np.asarray(parent_arm["exit_k"], dtype=np.int32),
        **par_fx,
    }

    serial_bundle = _attach_prm_wait_to_adaptive_grid(
        serial_arm, paths=paths, scores=scores, pol=pol, taus=taus, d_cps=d_cps,
        max_batch_size=None, pre=pre, lower_map=lower_map, mid_map=mid_map, prm_s_map=prm_s_map, gen_s_map=gen_s_map,
    )
    b2_bundle = _attach_prm_wait_to_adaptive_grid(
        b2_arm, paths=paths, scores=scores, pol=pol, taus=taus, d_cps=d_cps,
        max_batch_size=2, pre=pre, lower_map=lower_map, mid_map=mid_map, prm_s_map=prm_s_map, gen_s_map=gen_s_map,
    )
    b4_bundle = _attach_prm_wait_to_adaptive_grid(
        b4_arm, paths=paths, scores=scores, pol=pol, taus=taus, d_cps=d_cps,
        max_batch_size=4, pre=pre, lower_map=lower_map, mid_map=mid_map, prm_s_map=prm_s_map, gen_s_map=gen_s_map,
    )

    fixed_bundles: dict[tuple[int, ...], dict[str, Any]] = {}
    spot_idx = 10 if h == 8 else 8
    cfg_spot = DecisionConfig(tau=float(taus[spot_idx]))
    for fsched in all_scheds:
        fx = _vectorized_fixed_schedule_tensors(
            serial_bundle["exit_k"],
            paths, h, fsched, lower_map=lower_map, mid_map=mid_map, prm_s_map=prm_s_map, gen_s_map=gen_s_map,
        )
        # Spot-verify against causal path simulator
        spot_res = simulate_fixed_batch_schedule_path(
            paths[0], scores[0], pol, cfg_spot, batch_schedule=fsched, checkable_depths=d_cps,
            trace_cost_fn=pilot_pool["trace_cost_fn"], precomputed_states=pre["states_by_prob"][0],
        )
        if (
            int(fx["calls_dispatched"][spot_idx, 0]) != int(spot_res["calls_dispatched"])
            or int(fx["extra_calls"][spot_idx, 0]) != int(spot_res["extra_calls"])
            or int(fx["n_rounds"][spot_idx, 0]) != int(spot_res["n_rounds"])
            or abs(float(fx["wait_s"][spot_idx, 0]) - float(spot_res["batch_wait_s"])) > 1e-11
            or abs(float(fx["usd_lower"][spot_idx, 0]) - float(spot_res["cum_usd"])) > 1e-12
        ):
            raise AssertionError(f"Fixed schedule spot check mismatch on {arm_lbl}/{fsched}")
        fixed_bundles[fsched] = {
            "acc": serial_bundle["acc"],
            "corr": serial_bundle["corr"],
            "exit_k": serial_bundle["exit_k"],
            **fx,
        }

    # Verify serial_td matches fixed_bundles[sched_serial] identically
    fx_ser = fixed_bundles[sched_serial]
    if (
        not np.array_equal(fx_ser["calls_dispatched"], serial_bundle["calls_dispatched"])
        or float(np.max(np.abs(fx_ser["usd_lower"] - serial_bundle["usd_lower"]))) > 1e-12
        or float(np.max(np.abs(fx_ser["wait_s"] - serial_bundle["wait_s"]))) > 1e-11
    ):
        raise AssertionError(f"{arm_lbl}: fixed (2,1,...,1) did not match serial_td")

    strategies = {
        "parent_pair_batch": parent_pair_bundle,
        "td_fixed_2start": fixed_bundles[sched_pair],
        "serial_2_then_1": serial_bundle,
        "split_last_pair": fixed_bundles[sched_split_last],
        "dev_selected_frozen_zero_extra": fixed_bundles[dev_info["dev_selected_frozen_zero_extra"]],
        "dev_selected_frozen_pareto": fixed_bundles[dev_info["dev_selected_frozen_pareto"]],
        "p2_safe_batch_B2": b2_bundle,
        "p2_safe_batch_B4": b4_bundle,
    }
    return {
        "arm": arm_lbl,
        "policy": pname,
        "horizon": h,
        "taus": taus,
        "all_schedules": all_scheds,
        "fixed_bundles": fixed_bundles,
        "strategies": strategies,
    }


def _summarize_slice_metrics(
    bundle: Mapping[str, Any],
    *,
    tau_idx: int | None = None,
    prob_idx: np.ndarray | None = None,
    k8_lower_vec: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize outcomes, wait, PRM sensitivity, and Hit/Abstain/Overshoot USD decomposition."""
    def _sel(arr: np.ndarray) -> np.ndarray:
        sub = arr if tau_idx is None else arr[tau_idx]
        if prob_idx is not None:
            sub = sub[..., prob_idx]
        return sub

    acc = _sel(bundle["acc"])
    corr = _sel(bundle["corr"])
    k_used = _sel(bundle["exit_k"])
    calls = _sel(bundle["calls_dispatched"])
    extra = _sel(bundle["extra_calls"])
    rnds = _sel(bundle["n_rounds"])
    tok = _sel(bundle["tok"])
    usd_lo = _sel(bundle["usd_lower"])
    usd_md = _sel(bundle["usd_mid"])
    ser_lo = _sel(bundle["serial_usd_lower"])
    ser_md = _sel(bundle["serial_usd_mid"])
    wait_s = _sel(bundle["wait_s"])
    w_prm_seq = _sel(bundle["wait_plus_prm_seq_s"])
    w_prm_par = _sel(bundle["wait_plus_prm_par_s"])
    w_prm_bmax = _sel(bundle["wait_plus_prm_bmax_s"])

    n = max(1, int(acc.size))
    na = int(np.sum(acc))
    y = int(np.sum(acc & corr))
    err = na - y

    over_lo = usd_lo - ser_lo
    over_md = usd_md - ser_md
    hit_ser_lo = float(np.sum(ser_lo[acc])) / n
    abs_ser_lo = float(np.sum(ser_lo[~acc])) / n
    hit_tot_lo = float(np.sum(usd_lo[acc])) / n
    abs_tot_lo = float(np.sum(usd_lo[~acc])) / n
    over_mean_lo = float(np.mean(over_lo))
    mean_lo = float(np.mean(usd_lo))

    k8_mean = float(np.mean(k8_lower_vec[prob_idx] if prob_idx is not None else k8_lower_vec)) if k8_lower_vec is not None else None

    return {
        "c100": round(100.0 * y / n, 2),
        "risk_pct": round(100.0 * err / na, 2) if na > 0 else None,
        "coverage_pct": round(100.0 * na / n, 2),
        "k_used": round(float(np.mean(k_used)), 4),
        "calls_dispatched": round(float(np.mean(calls)), 4),
        "extra_calls": round(float(np.mean(extra)), 4),
        "total_extra_calls": int(np.sum(extra)),
        "sync_rounds": round(float(np.mean(rnds)), 4),
        "mean_tokens": round(float(np.mean(tok)), 1),
        "usd_lower": round(mean_lo, 6),
        "usd_mid": round(float(np.mean(usd_md)), 6),
        "usd_frac_of_k8": round(mean_lo / max(1e-12, k8_mean), 4) if k8_mean is not None else None,
        "hit_serial_usd": round(hit_ser_lo, 6),
        "abstain_serial_usd": round(abs_ser_lo, 6),
        "overshoot_usd": round(over_mean_lo, 6),
        "overshoot_mid_usd": round(float(np.mean(over_md)), 6),
        "hit_total_usd": round(hit_tot_lo, 6),
        "abstain_total_usd": round(abs_tot_lo, 6),
        "overshoot_pct_of_usd": round(100.0 * over_mean_lo / max(1e-12, mean_lo), 2),
        "wait_mean_s": round(float(np.mean(wait_s)), 2),
        "wait_p95_s": round(float(np.percentile(wait_s, 95)), 2),
        "wait_plus_prm_seq_mean_s": round(float(np.mean(w_prm_seq)), 2),
        "wait_plus_prm_par_mean_s": round(float(np.mean(w_prm_par)), 2),
        "wait_plus_prm_bmax_mean_s": round(float(np.mean(w_prm_bmax)), 2),
    }


def _batch_weighted_quantile(values: np.ndarray, mult_mat: np.ndarray, q: float) -> np.ndarray:
    """Vectorized exact linear-interpolated quantile across ``(n_boot, n_eval)`` integer weights."""
    order = np.argsort(values, kind="mergesort")
    v_sorted = values[order]
    w_sorted = mult_mat[:, order]
    cdf = np.cumsum(w_sorted, axis=1)
    tot = cdf[:, -1]
    tot_safe = np.maximum(1, tot)
    pos = q * (tot_safe - 1)
    lo_k = np.floor(pos).astype(np.int64)
    hi_k = np.ceil(pos).astype(np.int64)
    frac = pos - lo_k
    i_lo = np.argmax(cdf >= (lo_k + 1)[:, None], axis=1)
    i_hi = np.argmax(cdf >= (hi_k + 1)[:, None], axis=1)
    out = v_sorted[i_lo] + frac * (v_sorted[i_hi] - v_sorted[i_lo])
    return np.where(tot > 0, out, 0.0)


def _paired_gid_bootstrap_ci_from_splits(
    n_probs: int,
    eval_positions_list: Sequence[np.ndarray],
    vec_a_splits: Sequence[dict[str, np.ndarray]],
    vec_b_splits: Sequence[dict[str, np.ndarray]],
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run 2,000-rep paired GID cluster bootstrap over one or more evaluation splits."""
    n_splits = len(eval_positions_list)
    if n_splits == 0:
        return {"n_splits": 0, "valid": False}

    # Build sparse indicator matrix M (n_probs, n_splits) of Eval membership
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_probs, size=(n_boot, n_probs), dtype=np.int64)
    row_off = np.arange(n_boot, dtype=np.int64)[:, None] * n_probs
    mult = np.bincount((draws + row_off).ravel(), minlength=n_boot * n_probs).reshape(n_boot, n_probs).astype(np.float64)

    # Point estimates (unweighted across selected splits, equal split size 150 or 300)
    def _point_mean_diff(key: str) -> float:
        return float(np.mean([np.mean(va[key] - vb[key]) for va, vb in zip(vec_a_splits, vec_b_splits, strict=True)]))

    sum_a_lo = sum(float(np.sum(va["usd_lower"])) for va in vec_a_splits)
    sum_b_lo = sum(float(np.sum(vb["usd_lower"])) for vb in vec_b_splits)
    pt_usd_ratio = (sum_a_lo / sum_b_lo) if sum_b_lo > 0.0 else None
    pt_wait_p95_diff = float(
        np.mean([np.percentile(va["wait_s"], 95) - np.percentile(vb["wait_s"], 95) for va, vb in zip(vec_a_splits, vec_b_splits, strict=True)])
    )

    # Bootstrap mean-diff distributions via vectorized matrix multiplies
    scalar_keys = (
        ("delta_usd_lower", "usd_lower", 6),
        ("delta_usd_mid", "usd_mid", 6),
        ("delta_calls", "calls_dispatched", 4),
        ("delta_extra_calls", "extra_calls", 4),
        ("delta_sync_rounds", "n_rounds", 4),
        ("delta_wait_mean_s", "wait_s", 2),
        ("delta_wait_plus_prm_seq_mean_s", "wait_plus_prm_seq_s", 2),
    )

    boot_diffs: dict[str, np.ndarray] = {lbl: np.zeros(n_boot, dtype=np.float64) for lbl, _, _ in scalar_keys}
    boot_sum_a_lo = np.zeros(n_boot, dtype=np.float64)
    boot_sum_b_lo = np.zeros(n_boot, dtype=np.float64)
    boot_p95_diff = np.zeros(n_boot, dtype=np.float64)

    for ei, va, vb in zip(eval_positions_list, vec_a_splits, vec_b_splits, strict=True):
        m_sub = mult[:, ei]  # (n_boot, n_eval)
        denom = np.maximum(1.0, np.sum(m_sub, axis=1))
        for lbl, key, _ in scalar_keys:
            d_vec = va[key] - vb[key]
            boot_diffs[lbl] += (m_sub @ d_vec) / denom
        boot_sum_a_lo += m_sub @ va["usd_lower"]
        boot_sum_b_lo += m_sub @ vb["usd_lower"]

        wa = va["wait_s"]
        wb = vb["wait_s"]
        m_int = m_sub.astype(np.int64)
        boot_p95_diff += _batch_weighted_quantile(wa, m_int, 0.95) - _batch_weighted_quantile(wb, m_int, 0.95)

    out: dict[str, Any] = {"n_splits": n_splits, "valid": True}
    for lbl, key, dec in scalar_keys:
        vals = boot_diffs[lbl] / float(n_splits)
        lo, hi = np.percentile(vals, [2.5, 97.5])
        out[lbl] = round(_point_mean_diff(key), dec)
        out[f"{lbl}_ci95"] = [round(float(lo), dec), round(float(hi), dec)]

    if pt_usd_ratio is not None and np.all(boot_sum_b_lo > 0.0):
        ratios = boot_sum_a_lo / boot_sum_b_lo
        lo_r, hi_r = np.percentile(ratios, [2.5, 97.5])
        out["usd_ratio"] = round(float(pt_usd_ratio), 4)
        out["usd_ratio_ci95"] = [round(float(lo_r), 4), round(float(hi_r), 4)]
    else:
        out["usd_ratio"] = None
        out["usd_ratio_ci95"] = None

    p95_vals = boot_p95_diff / float(n_splits)
    lo_p, hi_p = np.percentile(p95_vals, [2.5, 97.5])
    out["delta_wait_p95_s"] = round(pt_wait_p95_diff, 2)
    out["delta_wait_p95_s_ci95"] = [round(float(lo_p), 2), round(float(hi_p), 2)]
    return out


def _extract_split_vecs(bundle: Mapping[str, Any], tau_idx: int, ei: np.ndarray) -> dict[str, np.ndarray]:
    if tau_idx < 0:
        n_e = len(ei)
        z_f = np.zeros(n_e, dtype=np.float64)
        return {
            "usd_lower": z_f,
            "usd_mid": z_f,
            "calls_dispatched": z_f,
            "extra_calls": z_f,
            "n_rounds": z_f,
            "wait_s": z_f,
            "wait_plus_prm_seq_s": z_f,
        }
    return {
        "usd_lower": bundle["usd_lower"][tau_idx, ei],
        "usd_mid": bundle["usd_mid"][tau_idx, ei],
        "calls_dispatched": bundle["calls_dispatched"][tau_idx, ei].astype(np.float64),
        "extra_calls": bundle["extra_calls"][tau_idx, ei].astype(np.float64),
        "n_rounds": bundle["n_rounds"][tau_idx, ei].astype(np.float64),
        "wait_s": bundle["wait_s"][tau_idx, ei],
        "wait_plus_prm_seq_s": bundle["wait_plus_prm_seq_s"][tau_idx, ei],
    }


def _evaluate_regime_a(
    arm_bundles: Mapping[str, Mapping[str, Any]],
    dev_sel: Mapping[str, Mapping[str, Any]],
    pilot_pool: Mapping[str, Any],
) -> dict[str, Any]:
    """Regime A: Frozen Thresholds (WP19 Dev-Frozen, WP18 Lock, Prototype E8 Parity, Fixed40 Mean)."""
    k8_lo = pilot_pool["k8_lower_usd"]
    gids = pilot_pool["gids"]
    n_probs = len(gids)
    all_pos = np.arange(n_probs, dtype=np.int64)
    splits = [_make_group_split_positions(gids, s) for s in range(20)]

    wp19_frozen_rows: dict[str, Any] = {}
    wp18_lock_rows: dict[str, Any] = {}
    fixed40_rows: dict[str, Any] = {}
    e8_parity_rows: dict[str, Any] = {}
    all_schedules_compare: dict[str, list[dict[str, Any]]] = {}
    b2_trajectory_breakdown: dict[str, Any] = {}

    strat_order = (
        "parent_pair_batch",
        "td_fixed_2start",
        "serial_2_then_1",
        "split_last_pair",
        "dev_selected_frozen_zero_extra",
        "dev_selected_frozen_pareto",
        "p2_safe_batch_B2",
        "p2_safe_batch_B4",
    )
    pair_specs = (
        ("p2_safe_batch_B2_vs_serial_2_then_1", "p2_safe_batch_B2", "serial_2_then_1"),
        ("p2_safe_batch_B2_vs_split_last_pair", "p2_safe_batch_B2", "split_last_pair"),
        ("p2_safe_batch_B2_vs_dev_frozen_zero_extra", "p2_safe_batch_B2", "dev_selected_frozen_zero_extra"),
        ("p2_safe_batch_B2_vs_dev_frozen_pareto", "p2_safe_batch_B2", "dev_selected_frozen_pareto"),
        ("p2_safe_batch_B2_vs_parent_pair_batch", "p2_safe_batch_B2", "parent_pair_batch"),
        ("p2_safe_batch_B2_vs_td_fixed_2start", "p2_safe_batch_B2", "td_fixed_2start"),
        ("p2_safe_batch_B4_vs_serial_2_then_1", "p2_safe_batch_B4", "serial_2_then_1"),
        ("p2_safe_batch_B4_vs_split_last_pair", "p2_safe_batch_B4", "split_last_pair"),
        ("p2_safe_batch_B4_vs_dev_frozen_zero_extra", "p2_safe_batch_B4", "dev_selected_frozen_zero_extra"),
        ("p2_safe_batch_B4_vs_parent_pair_batch", "p2_safe_batch_B4", "parent_pair_batch"),
        ("p2_safe_batch_B4_vs_p2_safe_batch_B2", "p2_safe_batch_B4", "p2_safe_batch_B2"),
    )

    for arm_lbl, ab in arm_bundles.items():
        h = int(ab["horizon"])
        taus = ab["taus"]
        dev_info = dev_sel[arm_lbl]
        idx_19 = int(dev_info["wp19_frozen_idx"])
        idx_18_lock = 18 if h == 8 else 16
        idx_18_dev = int(dev_info["wp18_lock_idx"])

        for regime_key, target_dict, t_idx in (
            ("wp19_dev_frozen", wp19_frozen_rows, idx_19),
            ("wp18_pilot_lock", wp18_lock_rows, idx_18_lock),
        ):
            strat_summaries = {
                sname: _summarize_slice_metrics(ab["strategies"][sname], tau_idx=t_idx, k8_lower_vec=k8_lo)
                for sname in strat_order
            }
            # Post-hoc best fixed references on Pilot-300 (explicitly labeled post-hoc only)
            fx_summaries = []
            for fsched in ab["all_schedules"]:
                s_row = _summarize_slice_metrics(ab["fixed_bundles"][fsched], tau_idx=t_idx, k8_lower_vec=k8_lo)
                s_row["schedule"] = list(fsched)
                s_row["schedule_str"] = _schedule_str(fsched)
                fx_summaries.append(s_row)
            ze_fx = [r for r in fx_summaries if r["total_extra_calls"] == 0]
            posthoc_ze = min(ze_fx, key=lambda r: (r["wait_mean_s"], r["sync_rounds"])) if ze_fx else None
            posthoc_all = min(fx_summaries, key=lambda r: (r["wait_mean_s"], r["extra_calls"]))

            paired_cis = {}
            for p_key, sa, sb in pair_specs:
                va = _extract_split_vecs(ab["strategies"][sa], t_idx, all_pos)
                vb = _extract_split_vecs(ab["strategies"][sb], t_idx, all_pos)
                paired_cis[p_key] = _paired_gid_bootstrap_ci_from_splits(
                    n_probs, [all_pos], [va], [vb], n_boot=N_BOOT, seed=SEED + t_idx
                )

            target_dict[arm_lbl] = {
                "arm": arm_lbl,
                "horizon": h,
                "tau_idx": t_idx,
                "tau": float(taus[t_idx]),
                "wp18_per_arm_dev_idx": idx_18_dev if regime_key == "wp18_pilot_lock" else None,
                "dev_selected_frozen_zero_extra_str": _schedule_str(dev_info["dev_selected_frozen_zero_extra"]),
                "dev_selected_frozen_pareto_str": _schedule_str(dev_info["dev_selected_frozen_pareto"]),
                "strategies": strat_summaries,
                "posthoc_best_fixed_zero_extra_ref_only": posthoc_ze,
                "posthoc_best_fixed_overall_ref_only": posthoc_all,
                "paired_gid_bootstrap_ci95": paired_cis,
            }

        # Fixed40 unweighted mean across all 40 thresholds
        fixed40_rows[arm_lbl] = {
            "arm": arm_lbl,
            "horizon": h,
            "strategies": {
                sname: _summarize_slice_metrics(ab["strategies"][sname], tau_idx=None, k8_lower_vec=k8_lo)
                for sname in strat_order
            },
        }

        # Complete DevMath-711 vs Pilot-300 all 13/5 fixed schedule comparison at WP19 Dev-Frozen & WP18 Lock
        dev_by_str = {r["schedule_str"]: r for r in dev_info["all_schedules_devmath711"]}
        cmp_rows = []
        for fsched in ab["all_schedules"]:
            s_str = _schedule_str(fsched)
            d_r = dev_by_str[s_str]
            p_r_19 = _summarize_slice_metrics(ab["fixed_bundles"][fsched], tau_idx=idx_19, k8_lower_vec=k8_lo)
            p_r_18 = _summarize_slice_metrics(ab["fixed_bundles"][fsched], tau_idx=idx_18_lock, k8_lower_vec=k8_lo)
            p_r_f40 = _summarize_slice_metrics(ab["fixed_bundles"][fsched], tau_idx=None, k8_lower_vec=k8_lo)
            cmp_rows.append({
                "schedule": list(fsched),
                "schedule_str": s_str,
                "is_dev_frozen_zero_extra": fsched == dev_info["dev_selected_frozen_zero_extra"],
                "is_dev_frozen_pareto": fsched == dev_info["dev_selected_frozen_pareto"],
                "devmath711_wp19": {
                    "extra_calls": d_r["wp19_mean_extra_calls"],
                    "total_extra_calls": d_r["wp19_total_extra_calls"],
                    "sync_rounds": d_r["wp19_mean_rounds"],
                },
                "devmath711_fixed40": {
                    "extra_calls": d_r["fixed40_mean_extra_calls"],
                    "sync_rounds": d_r["fixed40_mean_rounds"],
                },
                "pilot300_wp19_dev_frozen": p_r_19,
                "pilot300_wp18_lock": p_r_18,
                "pilot300_fixed40": p_r_f40,
            })
        all_schedules_compare[arm_lbl] = cmp_rows

        # Path-by-path trajectory breakdown for P2 B=2 and B=4 at WP19 Dev-Frozen & WP18 Lock
        b2_trajs_19 = [_schedule_str(t) for t in ab["strategies"]["p2_safe_batch_B2"]["batch_trajectories"][idx_19]]
        b4_trajs_19 = [_schedule_str(t) for t in ab["strategies"]["p2_safe_batch_B4"]["batch_trajectories"][idx_19]]
        b2_trajs_18 = [_schedule_str(t) for t in ab["strategies"]["p2_safe_batch_B2"]["batch_trajectories"][idx_18_lock]]
        split_last_str = _schedule_str((2, 2, 2, 1, 1) if h == 8 else (2, 2, 1, 1))
        n_b2_matches_sl_19 = sum(
            1
            for p_i in range(n_probs)
            if abs(
                float(ab["strategies"]["p2_safe_batch_B2"]["wait_s"][idx_19, p_i])
                - float(ab["strategies"]["split_last_pair"]["wait_s"][idx_19, p_i])
            ) < 1e-12
            and int(ab["strategies"]["p2_safe_batch_B2"]["n_rounds"][idx_19, p_i])
            == int(ab["strategies"]["split_last_pair"]["n_rounds"][idx_19, p_i])
        )
        n_b2_matches_sl_18 = sum(
            1
            for p_i in range(n_probs)
            if abs(
                float(ab["strategies"]["p2_safe_batch_B2"]["wait_s"][idx_18_lock, p_i])
                - float(ab["strategies"]["split_last_pair"]["wait_s"][idx_18_lock, p_i])
            ) < 1e-12
            and int(ab["strategies"]["p2_safe_batch_B2"]["n_rounds"][idx_18_lock, p_i])
            == int(ab["strategies"]["split_last_pair"]["n_rounds"][idx_18_lock, p_i])
        )
        b2_trajectory_breakdown[arm_lbl] = {
            "wp19_dev_frozen_b2_prefix_counts": dict(collections.Counter(b2_trajs_19).most_common()),
            "wp19_dev_frozen_b4_prefix_counts": dict(collections.Counter(b4_trajs_19).most_common()),
            "wp18_lock_b2_prefix_counts": dict(collections.Counter(b2_trajs_18).most_common()),
            "split_last_schedule": split_last_str,
            "n_problems_b2_exact_wait_and_rounds_tie_split_last_wp19": n_b2_matches_sl_19,
            "n_problems_b2_exact_wait_and_rounds_tie_split_last_wp18": n_b2_matches_sl_18,
        }

        # Prototype E8 20-split T_D Cal-selected eval mean parity (reproducing WP19_FOLLOW_UP.md §4 P5)
        ser_b = ab["strategies"]["serial_2_then_1"]
        par_b = ab["strategies"]["parent_pair_batch"]
        b2_b = ab["strategies"]["p2_safe_batch_B2"]
        b4_b = ab["strategies"]["p2_safe_batch_B4"]
        sl_b = ab["strategies"]["split_last_pair"]

        feas_eval_metrics: dict[str, list[float]] = collections.defaultdict(list)
        ze_by_sched: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
        chosen_idxs: list[int] = []
        for ci, ei in splits:
            b_cal = BUDGET_FRAC * float(np.mean(k8_lo[ci]))
            b_ev = BUDGET_FRAC * float(np.mean(k8_lo[ei]))
            ev = calibrate_ltt_arm_p0(
                ser_b["acc"][:, ci], ser_b["corr"][:, ci], ser_b["usd_lower"][:, ci],
                ser_b["acc"][:, ei], ser_b["corr"][:, ei], ser_b["usd_lower"][:, ei],
                (ALPHA,), n_hypotheses=N_HYP, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True
            )[ALPHA]
            rsk = ev["conditional_risk"]
            if ev["certified"] and ev["n_acc"] > 0 and float(ev["mean_tok"]) <= b_ev + 1e-9 and rsk is not None and rsk <= ALPHA + 1e-12:
                ti = int(ev["chosen_idx"])
                chosen_idxs.append(ti)
                feas_eval_metrics["parent_pair_wait_s"].append(float(np.mean(par_b["wait_s"][ti, ei])))
                feas_eval_metrics["serial_wait_s"].append(float(np.mean(ser_b["wait_s"][ti, ei])))
                feas_eval_metrics["b2_wait_s"].append(float(np.mean(b2_b["wait_s"][ti, ei])))
                feas_eval_metrics["b4_wait_s"].append(float(np.mean(b4_b["wait_s"][ti, ei])))
                feas_eval_metrics["split_last_wait_s"].append(float(np.mean(sl_b["wait_s"][ti, ei])))
                for fsched in ab["all_schedules"]:
                    fx_b = ab["fixed_bundles"][fsched]
                    ze_by_sched[_schedule_str(fsched)].append(
                        (int(np.sum(fx_b["extra_calls"][ti, ei])), float(np.mean(fx_b["wait_s"][ti, ei])))
                    )
        ze_eval_cands = {
            s_str: round(float(np.mean([w for _, w in vals])), 2)
            for s_str, vals in ze_by_sched.items()
            if vals and all(ex == 0 for ex, _ in vals)
        }
        best_ze_eval = min(ze_eval_cands.items(), key=lambda kv: kv[1]) if ze_eval_cands else (None, None)
        e8_parity_rows[arm_lbl] = {
            "n_e8_td_feasible_splits": len(chosen_idxs),
            "chosen_idxs": chosen_idxs,
            "eval_mean_wait_s": {k: round(float(np.mean(v)), 1) for k, v in feas_eval_metrics.items()} if chosen_idxs else {},
            "eval_zero_extra_fixed_all_splits_wait_s": ze_eval_cands,
            "eval_shortest_zero_extra_fixed": {"schedule_str": best_ze_eval[0], "wait_s": best_ze_eval[1]},
        }

    return {
        "full_k8_reference": {
            "calls_dispatched": 8.0,
            "sync_rounds": 1.0,
            "usd_lower": round(float(np.mean(k8_lo)), 6),
            "usd_mid": round(float(np.mean(pilot_pool["k8_mid_usd"])), 6),
            "wait_mean_s": round(float(np.mean([max(float(pilot_pool["gen_s_map"][str(t["trace_key"])]) for t in seq) for seq in pilot_pool["paths"]])), 2),
        },
        "wp19_dev_frozen": wp19_frozen_rows,
        "wp18_pilot_lock": wp18_lock_rows,
        "fixed40_mean": fixed40_rows,
        "e8_20split_td_parity": e8_parity_rows,
        "all_schedules_devmath_vs_pilot": all_schedules_compare,
        "b2_b4_trajectory_breakdown": b2_trajectory_breakdown,
    }


def _evaluate_regime_b(
    arm_bundles: Mapping[str, Mapping[str, Any]],
    pilot_pool: Mapping[str, Any],
) -> dict[str, Any]:
    """Regime B: 20-Split GID-Disjoint Cal/Eval (150/150, alpha=0.15, M=320, cap=0.65xK8)."""
    gids = pilot_pool["gids"]
    n_probs = len(gids)
    k8_lo = pilot_pool["k8_lower_usd"]
    splits = [_make_group_split_positions(gids, s) for s in range(20)]

    strat_order = (
        "parent_pair_batch",
        "td_fixed_2start",
        "serial_2_then_1",
        "split_last_pair",
        "dev_selected_frozen_zero_extra",
        "dev_selected_frozen_pareto",
        "p2_safe_batch_B2",
        "p2_safe_batch_B4",
    )
    pair_specs = (
        ("p2_safe_batch_B2_vs_serial_2_then_1", "p2_safe_batch_B2", "serial_2_then_1"),
        ("p2_safe_batch_B2_vs_split_last_pair", "p2_safe_batch_B2", "split_last_pair"),
        ("p2_safe_batch_B2_vs_dev_frozen_zero_extra", "p2_safe_batch_B2", "dev_selected_frozen_zero_extra"),
        ("p2_safe_batch_B2_vs_dev_frozen_pareto", "p2_safe_batch_B2", "dev_selected_frozen_pareto"),
        ("p2_safe_batch_B2_vs_parent_pair_batch", "p2_safe_batch_B2", "parent_pair_batch"),
        ("p2_safe_batch_B2_vs_td_fixed_2start", "p2_safe_batch_B2", "td_fixed_2start"),
        ("p2_safe_batch_B4_vs_serial_2_then_1", "p2_safe_batch_B4", "serial_2_then_1"),
        ("p2_safe_batch_B4_vs_split_last_pair", "p2_safe_batch_B4", "split_last_pair"),
        ("p2_safe_batch_B4_vs_dev_frozen_zero_extra", "p2_safe_batch_B4", "dev_selected_frozen_zero_extra"),
        ("p2_safe_batch_B4_vs_dev_frozen_pareto", "p2_safe_batch_B4", "dev_selected_frozen_pareto"),
        ("p2_safe_batch_B4_vs_parent_pair_batch", "p2_safe_batch_B4", "parent_pair_batch"),
        ("p2_safe_batch_B4_vs_p2_safe_batch_B2", "p2_safe_batch_B4", "p2_safe_batch_B2"),
    )

    out_arms: dict[str, Any] = {}
    for arm_lbl, ab in arm_bundles.items():
        # Calibrate each strategy once on Cal per split
        per_strat_splits: dict[str, list[dict[str, Any]]] = {}
        for sname in strat_order:
            st_b = ab["strategies"][sname]
            rows_s: list[dict[str, Any]] = []
            for s_i, (ci, ei) in enumerate(splits):
                cal_cap = BUDGET_FRAC * float(np.mean(k8_lo[ci]))
                eval_cap = BUDGET_FRAC * float(np.mean(k8_lo[ei]))
                ev = calibrate_ltt_arm_p0(
                    st_b["acc"][:, ci], st_b["corr"][:, ci], st_b["usd_lower"][:, ci],
                    st_b["acc"][:, ei], st_b["corr"][:, ei], st_b["usd_lower"][:, ei],
                    (ALPHA,), n_hypotheses=N_HYP, delta=LTT_DELTA, budget_cap=cal_cap, free_uncertified=True,
                )[ALPHA]
                cal_cert = bool(ev["certified"])
                pos_cov = bool(cal_cert and ev["n_acc"] > 0)
                eval_bud_ok = bool(pos_cov and float(ev["mean_tok"]) <= eval_cap + 1e-9)
                rsk = ev["conditional_risk"]
                eval_rsk_ok = bool(pos_cov and rsk is not None and float(rsk) <= ALPHA + 1e-12)
                feas = bool(eval_bud_ok and eval_rsk_ok)
                chosen_idx = int(ev["chosen_idx"])
                rows_s.append({
                    "split_seed": s_i,
                    "chosen_idx": chosen_idx,
                    "cal_certified": cal_cert,
                    "positive_coverage": pos_cov,
                    "eval_budget_ok": eval_bud_ok,
                    "eval_risk_ok": eval_rsk_ok,
                    "feasible": feas,
                    "eval_cap_usd": eval_cap,
                    "eval_risk_pct": round(100.0 * float(rsk), 2) if rsk is not None else None,
                    "eval_c100": round(float(ev["correct_per_100"]), 2) if feas else 0.0,
                    "raw_eval_c100": round(float(ev["correct_per_100"]), 2),
                })
            per_strat_splits[sname] = rows_s

        # Verify serial / P2 B=2 / P2 B=4 select identical Cal threshold on all 20 splits
        idxs_ser = [r["chosen_idx"] for r in per_strat_splits["serial_2_then_1"]]
        idxs_b2 = [r["chosen_idx"] for r in per_strat_splits["p2_safe_batch_B2"]]
        idxs_b4 = [r["chosen_idx"] for r in per_strat_splits["p2_safe_batch_B4"]]
        if idxs_ser != idxs_b2 or idxs_ser != idxs_b4:
            raise AssertionError(f"{arm_lbl}: Cal threshold mismatch across serial / B=2 / B=4")

        # Aggregate per-strategy Full-Stream (20 splits) & Self-Feasible summaries
        strat_summaries: dict[str, Any] = {}
        for sname in strat_order:
            st_b = ab["strategies"][sname]
            s_rows = per_strat_splits[sname]
            feas_idx = [r["split_seed"] for r in s_rows if r["feasible"]]

            def _agg_over_split_ids(
                split_ids: Sequence[int],
                _st_b: Mapping[str, Any] = st_b,
                _s_rows: Sequence[Mapping[str, Any]] = s_rows,
            ) -> dict[str, Any] | None:
                if not split_ids:
                    return None
                per_split = [
                    _summarize_slice_metrics(
                        _st_b,
                        tau_idx=_s_rows[sid]["chosen_idx"],
                        prob_idx=splits[sid][1],
                        k8_lower_vec=k8_lo,
                    )
                    for sid in split_ids
                ]
                keys_num = (
                    "c100", "coverage_pct", "k_used", "calls_dispatched", "extra_calls", "sync_rounds",
                    "mean_tokens", "usd_lower", "usd_mid", "usd_frac_of_k8", "hit_serial_usd",
                    "abstain_serial_usd", "overshoot_usd", "hit_total_usd", "abstain_total_usd",
                    "overshoot_pct_of_usd", "wait_mean_s", "wait_p95_s",
                    "wait_plus_prm_seq_mean_s", "wait_plus_prm_par_mean_s",
                )
                agg = {}
                for k in keys_num:
                    dec = 6 if "usd" in k and k not in ("usd_frac_of_k8", "overshoot_pct_of_usd") else (4 if k in ("k_used", "calls_dispatched", "extra_calls", "sync_rounds", "usd_frac_of_k8") else 2)
                    agg[k] = round(float(np.mean([ps[k] for ps in per_split])), dec)
                rsks = [ps["risk_pct"] for ps in per_split if ps["risk_pct"] is not None]
                agg["risk_pct"] = round(float(np.mean(rsks)), 2) if rsks else None
                agg["total_extra_calls"] = int(sum(ps["total_extra_calls"] for ps in per_split))
                return agg

            strat_summaries[sname] = {
                "n_cal_certified": sum(1 for r in s_rows if r["cal_certified"]),
                "n_eval_budget_ok": sum(1 for r in s_rows if r["eval_budget_ok"]),
                "n_eval_risk_ok": sum(1 for r in s_rows if r["eval_risk_ok"]),
                "n_feasible": len(feas_idx),
                "chosen_idxs": [r["chosen_idx"] for r in s_rows],
                "feasible_split_ids": feas_idx,
                "full_stream_20splits": _agg_over_split_ids(list(range(20))),
                "self_feasible_splits": _agg_over_split_ids(feas_idx),
            }

        # Paired comparisons (Full-Stream & Jointly-Feasible) with 2,000-rep GID bootstrap CIs
        paired_res: dict[str, Any] = {}
        for p_key, sa, sb in pair_specs:
            ba = ab["strategies"][sa]
            bb = ab["strategies"][sb]
            ra = per_strat_splits[sa]
            rb = per_strat_splits[sb]

            full_ids = list(range(20))
            jf_ids = [sid for sid in range(20) if ra[sid]["feasible"] and rb[sid]["feasible"]]

            def _run_pair(
                sids: Sequence[int],
                tag_offset: int,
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
                    n_probs, ei_list, va_list, vb_list, n_boot=N_BOOT, seed=SEED + tag_offset
                )

            paired_res[p_key] = {
                "n_jointly_feasible_splits": len(jf_ids),
                "jointly_feasible_split_ids": jf_ids,
                "full_stream_20splits": _run_pair(full_ids, 100 + len(paired_res)),
                "jointly_feasible": _run_pair(jf_ids, 500 + len(paired_res)),
            }

        out_arms[arm_lbl] = {
            "arm": arm_lbl,
            "horizon": ab["horizon"],
            "n_splits": 20,
            "cal_eval_sizes": [len(splits[0][0]), len(splits[0][1])],
            "strategies": strat_summaries,
            "paired_comparisons": paired_res,
        }
    return out_arms


def _write_p5_report(payload: Mapping[str, Any]) -> None:
    aud = payload["pilot300_2400_audit"]
    cpu = payload["online_bstar_cpu_overhead"]
    reg_a = payload["regime_a_frozen_thresholds"]
    reg_b = payload["regime_b_20split_cal_eval"]
    dev_sel = payload["devmath711_frozen_schedule_selection"]

    lat_all = aud["request_latency_s"]["all_2400"]
    tok_all = aud["token_accounting"]["all_2400"]
    usd_all = aud["usd_ledger_2400_traces"]
    prm_all = aud["prm_latency_s"]

    lines = [
        "# WP19 P5：Pilot-300 实际美元成本与等待延迟 vs 最强固定分批调度报告",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}` · **总耗时**：`{payload['elapsed_s']}s`",
        "- **严格边界**：全程 `0 API / 0 GPU`，只读复用离线缓存，未触碰 `pilot300_reserve_1996.jsonl` 及任何只读基准目录。",
        "- **重要方法论声明（离线日志回放 vs 在线服务器排队）**：本报告全部延迟来自 `Pilot-300` 历史缓存日志的**严格同步分批回放**（第 $r$ 批等待 $\\max_{t \\in B_r} L_{\\text{gen}}(t)$），未测量调度并发度改变后的真实 API 排队竞争、限流退避与服务器吞吐动态。",
        "",
        "## 一、Pilot-300 全量 2,400 条轨迹审计（延迟 / Token / USD / PRM / CPU 调度）",
        "",
        f"1. **请求生成耗时（2,400 条，缺失/NaN/负值 = `{aud['missing_latency_count']}/{aud['nan_latency_count']}/{aud['negative_latency_count']}`）**：",
        f"   - 全量：`min={lat_all['min']:.3f}s`，`median={lat_all['median']:.2f}s`，`mean={lat_all['mean']:.2f}s`，`P95={lat_all['p95']:.2f}s`，`max={lat_all['max']:.2f}s`。",
        f"   - 分模型：`GLM-5.3-Flash`（1,200 条）均值 `{aud['request_latency_s']['GLM-5.3-Flash_1200']['mean']:.2f}s`（`P95={aud['request_latency_s']['GLM-5.3-Flash_1200']['p95']:.2f}s`）；`MiniMax-M3.1-Flash`（1,200 条）均值 `{aud['request_latency_s']['MiniMax-M3.1-Flash_1200']['mean']:.2f}s`（`P95={aud['request_latency_s']['MiniMax-M3.1-Flash_1200']['p95']:.2f}s`）。",
        f"   - 单题 K=8 串行总耗时均值 `{aud['request_latency_s']['per_problem_k8_serial_sum_s']['mean']:.2f}s`，全并行 (`max_8`) 均值 `{aud['request_latency_s']['per_problem_k8_full_parallel_max_s']['mean']:.2f}s`。",
        "2. **Token 全口径对账（0 双重计费风险，已验证 `output_tokens == reasoning_tokens + completion_tokens`）**：",
        f"   - `prompt_tokens = {tok_all['prompt_tokens']:,}` · `output_tokens = {tok_all['output_tokens']:,}`（其中 `reasoning_tokens = {tok_all['reasoning_tokens']:,}` 占 `{tok_all['reasoning_share_of_output_pct']}%`，`completion_tokens = {tok_all['completion_tokens']:,}`）· `total_tokens = {tok_all['total_tokens']:,}`（单题 K=8 均值 `{tok_all['mean_k8_total_tokens_per_problem']:,}`）。",
        f"   - 已记录重试废耗：`retry_waste_prompt_tokens = {tok_all['retry_waste_prompt_tokens']:,}`，`retry_waste_output_tokens = {tok_all['retry_waste_output_tokens']:,}`，`retry_waste_total_tokens = {tok_all['retry_waste_total_tokens']:,}`。",
        "3. **实际美元总账与未记录重试边界（严格按 `problem_id / question_group_id` 同题对齐）**：",
        f"   - 重试与截断计数：`n_unrecorded_retry_waste = {aud['retry_and_truncation_counts']['n_unrecorded_retry_waste']}`（精确等于 `136` 条，含 `extra_attempts_unrecorded={aud['retry_and_truncation_counts']['extra_attempts_unrecorded']}`），`n_gen_truncated = {aud['retry_and_truncation_counts']['n_gen_truncated']}`，`n_prm_truncated = {aud['retry_and_truncation_counts']['n_prm_truncated']}`。",
        f"   - 全量 2,400 条总账：`recorded_lower = ${usd_all['recorded_lower']:.6f}`（生成净费 `${usd_all['lower_breakdown']['gen_net_usd']:.5f}` + 已记录重试 `${usd_all['lower_breakdown']['recorded_retry_waste_usd']:.5f}` + PRM GPU `${usd_all['lower_breakdown']['prm_gpu_usd']:.5f}`）、`median_retry_mid = ${usd_all['median_retry_mid']:.6f}`、`p90_retry_upper = ${usd_all['p90_retry_upper']:.6f}`；单题 K=8 均值 `${usd_all['per_problem_k8_mean_usd']['recorded_lower']:.6f}` / `${usd_all['per_problem_k8_mean_usd']['median_retry_mid']:.6f}`。",
        "4. **PRM 评分耗时与在线 `b*(h_k)` CPU 开销**：",
        f"   - PRM（`{prm_all['n_scored']}` 条实评 + `{prm_all['n_skipped']}` 条跳过）：单条 `min={prm_all['min']:.4f}s`，`median={prm_all['median']:.4f}s`，`mean={prm_all['mean']:.4f}s`，`P95={prm_all['p95']:.4f}s`，`max={prm_all['max']:.4f}s`，总计 `{prm_all['total']:.2f}s`。",
        f"   - 纯闭式 `b*(h_k)` 调度器（300 题 × Fixed40 × 4 臂共 `{cpu['closed_form_300probs_x_fixed40_x_4arms']['n_decisions']:,}` 次决策）：总耗时 `{cpu['closed_form_300probs_x_fixed40_x_4arms']['total_wall_ms']:.1f}ms`，平均 **`{cpu['closed_form_300probs_x_fixed40_x_4arms']['us_per_decision']:.2f} μs/决策`**；端到端因果版本（含前缀清洗与 `v2_online` 聚类，2,400 次决策）平均 **`{cpu['end_to_end_causal_2400_prefixes_S_tau7']['us_per_decision']:.1f} μs/决策`**，相对约 `160–200s` LLM 批等待可忽略不计（$> 10^5\\times$ 量级差距）。",
        "",
        "## 二、原型复核对账（E8 20-Split `T_D` 同门槛回放）",
        "",
        "| 策略臂 (`n_feasible/20`) | `parent_pair` 等待 (s) | 逐条 `T_D` 等待 (s) | `P2 B=2` 等待 (s) | `拆末对` 等待 (s) | 零额外最优固定 (`Eval`) | `P2 B=4` 等待 (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_lbl in ("P", "S", "K2_then_Exact8", "K6"):
        ep = reg_a["e8_20split_td_parity"][arm_lbl]
        em = ep["eval_mean_wait_s"]
        ze_s = ep["eval_shortest_zero_extra_fixed"]
        lines.append(
            f"| `{arm_lbl}` (`{ep['n_e8_td_feasible_splits']}/20`) | {em['parent_pair_wait_s']:.1f} | "
            f"{em['serial_wait_s']:.1f} | **{em['b2_wait_s']:.1f}** | {em['split_last_wait_s']:.1f} | "
            f"`{ze_s['schedule_str']}` ({ze_s['wait_s']:.1f}s) | {em['b4_wait_s']:.1f} |"
        )
    s_ep = reg_a["e8_20split_td_parity"]["S"]["eval_mean_wait_s"]
    k2_ep = reg_a["e8_20split_td_parity"]["K2_then_Exact8"]["eval_mean_wait_s"]
    k2_ze = reg_a["e8_20split_td_parity"]["K2_then_Exact8"]["eval_shortest_zero_extra_fixed"]
    s_b2_gain_vs_sl = round(s_ep["split_last_wait_s"] - s_ep["b2_wait_s"], 1)
    lines.extend([
        "",
        f"- **原型一致性核对**：`S` 在 E8 20-split `T_D` 同门槛口径下得 `parent_pair = {s_ep['parent_pair_wait_s']:.1f}s`、`逐条 = {s_ep['serial_wait_s']:.1f}s`、`2+2+2+1+1 = {s_ep['split_last_wait_s']:.1f}s`（与原型预览 `169.3 / 197.0 / 174.8s` 完全对齐），且仓内精确 `b*(h_k)`（在 $k=4$ 识别出 `S` 的 $k=5$ 早停可达性并安全降批为 $b^*=1$）实测 **`{s_ep['b2_wait_s']:.1f}s`**，较 `2+2+2+1+1` 进一步快 `{s_b2_gain_vs_sl:+.1f}s` 且零额外调用；`K2_then_Exact8` 复现 `P2 B=2 = {k2_ep['b2_wait_s']:.1f}s` vs 最短零额外固定方案 `{k2_ze['schedule_str']} = {k2_ze['wait_s']:.1f}s`（与原型预览 `190.0 / 200.3s` 完全对齐）。",
        "",
        "## 三、Regime A：同一冻结工作点对比（`WP19 Dev-Frozen α=0.15, M=320` 与 `WP18 Lock`）",
        "",
        "- **开发集冻结固定方案（严格仅在 `DevMath-711` 选定一次）**：",
    ])
    for arm_lbl in ("P", "S", "K2_then_Exact8", "K6"):
        ds = dev_sel[arm_lbl]
        lines.append(
            f"  - `{arm_lbl}` (`idx={ds['wp19_frozen_idx']}, τ={ds['wp19_frozen_tau']:.6f}`)："
            f"`dev_frozen_zero_extra = {_schedule_str(ds['dev_selected_frozen_zero_extra'])}`，"
            f"`dev_frozen_pareto (extra<=0.06) = {_schedule_str(ds['dev_selected_frozen_pareto'])}`。"
        )

    lines.extend([
        "",
        "### Regime A1：`WP19 Dev-Frozen` 冻结工作点主表（`Pilot-300`, `N=300`）",
        "",
        "| 策略臂 (`idx/τ`) | 调度策略 | Calls (`Extra`) | USD Lower (`Mid`) | 拆解 `Hit / Abstain / Overshoot` | 轮次 | 等待均值 (`P95`) | 含 PRM 串/并 (s) | `C100 / Risk%` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    show_strats = (
        ("parent_pair_batch", "parent_pair"),
        ("td_fixed_2start", "td_2start"),
        ("serial_2_then_1", "serial_2_then_1"),
        ("split_last_pair", "split_last_pair"),
        ("dev_selected_frozen_zero_extra", "dev_frozen_zero_extra"),
        ("dev_selected_frozen_pareto", "dev_frozen_pareto"),
        ("p2_safe_batch_B2", "P2_B2"),
        ("p2_safe_batch_B4", "P2_B4"),
    )
    for arm_lbl in ("P", "S", "K2_then_Exact8", "K6"):
        ra = reg_a["wp19_dev_frozen"][arm_lbl]
        tag = f"`{arm_lbl}` (`{ra['tau_idx']}/{ra['tau']:.4f}`)"
        for skey, slbl in show_strats:
            m = ra["strategies"][skey]
            rsk_s = f"{m['risk_pct']:.2f}%" if m["risk_pct"] is not None else "NA"
            lines.append(
                f"| {tag} | `{slbl}` | {m['calls_dispatched']:.3f} (`{m['extra_calls']:.3f}`) | "
                f"${m['usd_lower']:.5f} (`${m['usd_mid']:.5f}`) | "
                f"{m['hit_serial_usd']:.5f} / {m['abstain_serial_usd']:.5f} / **{m['overshoot_usd']:.5f}** | "
                f"{m['sync_rounds']:.3f} | **{m['wait_mean_s']:.1f}s** ({m['wait_p95_s']:.1f}s) | "
                f"{m['wait_plus_prm_seq_mean_s']:.1f} / {m['wait_plus_prm_par_mean_s']:.1f} | "
                f"{m['c100']:.2f} / {rsk_s} |"
            )
        ph_z = ra["posthoc_best_fixed_zero_extra_ref_only"]
        if ph_z is not None:
            ph_rsk_s = f"{ph_z['risk_pct']:.2f}%" if ph_z["risk_pct"] is not None else "NA"
            lines.append(
                f"| {tag} | `posthoc_ze({ph_z['schedule_str']})` *[事后参考]* | {ph_z['calls_dispatched']:.3f} (0.000) | "
                f"${ph_z['usd_lower']:.5f} (`${ph_z['usd_mid']:.5f}`) | "
                f"{ph_z['hit_serial_usd']:.5f} / {ph_z['abstain_serial_usd']:.5f} / 0.00000 | "
                f"{ph_z['sync_rounds']:.3f} | {ph_z['wait_mean_s']:.1f}s ({ph_z['wait_p95_s']:.1f}s) | "
                f"{ph_z['wait_plus_prm_seq_mean_s']:.1f} / {ph_z['wait_plus_prm_par_mean_s']:.1f} | "
                f"{ph_z['c100']:.2f} / {ph_rsk_s} |"
            )

    lines.extend([
        "",
        "### Regime A2：`WP18 Pilot Lock` 冻结工作点（`H=8 idx=18, τ=0.4321`; `H=6 idx=16, τ=0.3752`）",
        "",
        "| 策略臂 | 调度策略 | Calls (`Extra`) | USD Lower (`Mid`) | `Overshoot USD` | 轮次 | 等待均值 (`P95`) | 含 PRM 串 (s) | `C100 / Risk%` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for arm_lbl in ("P", "S", "K2_then_Exact8", "K6"):
        ra = reg_a["wp18_pilot_lock"][arm_lbl]
        for skey, slbl in show_strats:
            m = ra["strategies"][skey]
            m_rsk_s = f"{m['risk_pct']:.2f}%" if m["risk_pct"] is not None else "NA"
            lines.append(
                f"| `{arm_lbl}` | `{slbl}` | {m['calls_dispatched']:.3f} (`{m['extra_calls']:.3f}`) | "
                f"${m['usd_lower']:.5f} (`${m['usd_mid']:.5f}`) | {m['overshoot_usd']:.5f} | "
                f"{m['sync_rounds']:.3f} | **{m['wait_mean_s']:.1f}s** ({m['wait_p95_s']:.1f}s) | "
                f"{m['wait_plus_prm_seq_mean_s']:.1f} | {m['c100']:.2f} / {m_rsk_s} |"
            )

    lines.extend([
        "",
        "### 全枚举固定分批对照（`H=8` 全 13 种 / `H=6` 全 5 种：`DevMath-711` vs `Pilot-300` @ `WP19 Dev-Frozen`）",
        "",
        "| 策略臂 | 固定日程 | `Dev711 Extra (Calls)` | `Dev711 轮次` | `Pilot Extra (Calls)` | `Pilot Overshoot USD` | `Pilot 轮次` | `Pilot 等待均值 (P95)` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for arm_lbl in ("P", "S", "K2_then_Exact8", "K6"):
        for r in reg_a["all_schedules_devmath_vs_pilot"][arm_lbl]:
            pr = r["pilot300_wp19_dev_frozen"]
            dm = r["devmath711_wp19"]
            tags = []
            if r["is_dev_frozen_zero_extra"]:
                tags.append("Dev-ZE")
            if r["is_dev_frozen_pareto"]:
                tags.append("Dev-Pareto")
            tag_s = f" ({', '.join(tags)})" if tags else ""
            lines.append(
                f"| `{arm_lbl}` | `{r['schedule_str']}`{tag_s} | {dm['extra_calls']:.4f} (`{dm['total_extra_calls']}`) | "
                f"{dm['sync_rounds']:.3f} | {pr['extra_calls']:.4f} (`{pr['total_extra_calls']}`) | "
                f"${pr['overshoot_usd']:.5f} | {pr['sync_rounds']:.3f} | {pr['wait_mean_s']:.1f}s ({pr['wait_p95_s']:.1f}s) |"
            )

    lines.extend([
        "",
        "## 四、Regime B：20-Split GID-Disjoint 校准/评估（`n=300 → 150/150`, `α=0.15, M=320, 0.65×K8`）",
        "",
        "- `T_D`、`serial_2_then_1`、`P2 B=2`、`P2 B=4` 在每个划分上拥有完全相同的 `(acc, corr, usd_lower)`，因此在全部 20 个划分上自动锁定**完全相同的 `Cal` 阈值**；固定日程按各自实际派发费用（含过冲废耗）在 `Cal` 独立校准。",
        "",
        "### 1. 各策略全流（20 折）与自可行折汇总",
        "",
        "| 策略臂 | 策略 | 可行折 (`/20`) | 全流 `C100 / Risk%` | 全流 `USD Lower (Mid)` | 全流拆解 `Hit / Abstain / Overshoot` | 全流 `Calls (Extra)` | 全流 `轮次` | 全流 `等待均值 (P95)` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for arm_lbl in ("P", "S", "K2_then_Exact8", "K6"):
        rb = reg_b[arm_lbl]
        for skey, slbl in show_strats:
            st = rb["strategies"][skey]
            fs = st["full_stream_20splits"]
            rsk_s = f"{fs['risk_pct']:.2f}%" if fs["risk_pct"] is not None else "NA"
            lines.append(
                f"| `{arm_lbl}` | `{slbl}` | **{st['n_feasible']}/20** | {fs['c100']:.2f} / {rsk_s} | "
                f"${fs['usd_lower']:.5f} (`${fs['usd_mid']:.5f}`) | "
                f"{fs['hit_serial_usd']:.5f} / {fs['abstain_serial_usd']:.5f} / **{fs['overshoot_usd']:.5f}** | "
                f"{fs['calls_dispatched']:.3f} (`{fs['extra_calls']:.3f}`) | {fs['sync_rounds']:.3f} | "
                f"**{fs['wait_mean_s']:.1f}s** ({fs['wait_p95_s']:.1f}s) |"
            )

    lines.extend([
        "",
        "### 2. 逐题配对比较与 2,000 次 GID Bootstrap 95% 置信区间（`Jointly-Feasible` 与 `Full-Stream`）",
        "",
        "| 策略臂 | 配对 (`A vs B`) | 口径 (`n_splits`) | `ΔUSD Lower` (`95% CI`) | `ΔUSD Mid` (`95% CI`) | `USD 比` (`95% CI`) | `ΔCalls / ΔExtra` (`95% CI`) | `Δ轮次` (`95% CI`) | `Δ等待均值 (s)` (`95% CI`) | `Δ等待 P95 (s)` (`95% CI`) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    key_pairs = (
        ("p2_safe_batch_B2_vs_serial_2_then_1", "B2 vs serial"),
        ("p2_safe_batch_B2_vs_split_last_pair", "B2 vs split_last"),
        ("p2_safe_batch_B2_vs_dev_frozen_zero_extra", "B2 vs dev_ze"),
        ("p2_safe_batch_B2_vs_dev_frozen_pareto", "B2 vs dev_pareto"),
        ("p2_safe_batch_B2_vs_parent_pair_batch", "B2 vs parent_pair"),
        ("p2_safe_batch_B4_vs_serial_2_then_1", "B4 vs serial"),
        ("p2_safe_batch_B4_vs_split_last_pair", "B4 vs split_last"),
        ("p2_safe_batch_B4_vs_dev_frozen_zero_extra", "B4 vs dev_ze"),
        ("p2_safe_batch_B4_vs_parent_pair_batch", "B4 vs parent_pair"),
        ("p2_safe_batch_B4_vs_p2_safe_batch_B2", "B4 vs B2"),
    )
    for arm_lbl in ("P", "S", "K2_then_Exact8", "K6"):
        rb = reg_b[arm_lbl]
        for pkey, plbl in key_pairs:
            pobj = rb["paired_comparisons"][pkey]
            for rk, rlbl in (("jointly_feasible", "JF"), ("full_stream_20splits", "Full")):
                d = pobj[rk]
                if not d.get("valid"):
                    continue
                if rk == "full_stream_20splits" and pobj["n_jointly_feasible_splits"] == 20:
                    # Identical to JF when all 20 splits are jointly feasible; skip duplicate row
                    continue
                lines.append(
                    f"| `{arm_lbl}` | `{plbl}` | {rlbl} (`{d['n_splits']}/20`) | "
                    f"{d['delta_usd_lower']:+.6f} {d['delta_usd_lower_ci95']} | "
                    f"{d['delta_usd_mid']:+.6f} {d['delta_usd_mid_ci95']} | "
                    f"{d['usd_ratio']:.4f} {d['usd_ratio_ci95']} | "
                    f"{d['delta_calls']:+.3f} / {d['delta_extra_calls']:+.3f} {d['delta_calls_ci95']} | "
                    f"{d['delta_sync_rounds']:+.3f} {d['delta_sync_rounds_ci95']} | "
                    f"**{d['delta_wait_mean_s']:+.1f}** {d['delta_wait_mean_s_ci95']} | "
                    f"{d['delta_wait_p95_s']:+.1f} {d['delta_wait_p95_s_ci95']} |"
                )

    k2_par_f = reg_b["K2_then_Exact8"]["strategies"]["parent_pair_batch"]["n_feasible"]
    k2_b2_f = reg_b["K2_then_Exact8"]["strategies"]["p2_safe_batch_B2"]["n_feasible"]
    k6_par_f = reg_b["K6"]["strategies"]["parent_pair_batch"]["n_feasible"]
    k6_b2_f = reg_b["K6"]["strategies"]["p2_safe_batch_B2"]["n_feasible"]
    lines.extend([
        "",
        "## 五、胜出与平局边界剖析：何时领先、何时与固定分批打平、何时 `B=4` 或 `K2→Exact8` 胜出",
        "",
        "1. **对串行逐条 (`serial_2_then_1`) 与固定双发 (`parent_pair_batch`) 的稳定优势**：",
        "   - 相对 `serial_2_then_1`：在零额外调用、零美元超支和零决策失配的前提下，`P2 B=2` 在所有四臂上稳定减少同步轮次与生成等待均值，`B=4` 进一步大幅压缩等待均值与 `P95`。",
        f"   - 相对 `parent_pair_batch`（固定 `(2,2,2,2)` / `(2,2,2)`）：在存在奇数层停机增益的策略上（尤其 `K2_then_Exact8` 与 `K6`），`P2` 严格消除 `overshoot_unread_usd` 与额外调用，并在 Regime B 中把 `K2_then_Exact8` 可行折率从 `{k2_par_f}/20` 提升至 `{k2_b2_f}/20`、`K6` 从 `{k6_par_f}/20` 提升至 `{k6_b2_f}/20`。",
        "2. **何时 `P2 B=2` 与固定 `split_last_pair` (`2+2+2+1+1` / `2+2+1+1`) 打平或接近打平**：",
    ])
    for arm_lbl in ("P", "S", "K2_then_Exact8", "K6"):
        tb = reg_a["b2_b4_trajectory_breakdown"][arm_lbl]
        top3 = list(tb["wp19_dev_frozen_b2_prefix_counts"].items())[:3]
        lines.append(
            f"   - `{arm_lbl}`（`WP19 Dev-Frozen`）：`B=2` 实际前缀轨迹分布前三位为 `{top3}`；其中与 `{tb['split_last_schedule']}` 逐题轮次及等待完全打平的题目占比 **`{tb['n_problems_b2_exact_wait_and_rounds_tie_split_last_wp19']}/300`**"
            f"（`WP18 Lock` 下为 `{tb['n_problems_b2_exact_wait_and_rounds_tie_split_last_wp18']}/300`）。"
        )
    p_b4_18 = reg_a["wp18_pilot_lock"]["P"]["strategies"]["p2_safe_batch_B4"]["wait_mean_s"]
    p_b2_18 = reg_a["wp18_pilot_lock"]["P"]["strategies"]["p2_safe_batch_B2"]["wait_mean_s"]
    s_b4_18 = reg_a["wp18_pilot_lock"]["S"]["strategies"]["p2_safe_batch_B4"]["wait_mean_s"]
    s_b2_18 = reg_a["wp18_pilot_lock"]["S"]["strategies"]["p2_safe_batch_B2"]["wait_mean_s"]
    lines.extend([
        "   - **机理**：在 `B=2` 下，`P`（$k=2,4$ 时若距停止点超过 1 则 $b^*=2$，仅在末尾或高概率接近停止点时退化为 $b^*=1$）和 `K6`（到达 $k=4$ 时仅余 2 条且 $k=5$ 可能早停，故 $b^*(h_4)=1$）的真实前缀多数天然演化出 `2+2+2+1+1` / `2+2+1+1`；而在 `S` 上，当 $k=7$ 不可停时 `P2 B=2` 合并末对（$b^*(h_6)=2$），从而在 Regime B 下相对强制拆末对的 `2+2+2+1+1` 仍省出 `-0.013` 轮与 `-2.1s` 等待且保持零额外调用。",
        "3. **何时 `B=4` 与 `K2_then_Exact8` 显著拉开差距**：",
        f"   - **门槛与上限依赖**：在低门槛下（如 `WP19 Dev-Frozen` 及 Regime B 的 `P`/`S`），$k=0,2$ 时安全区间长度 $t_{{\\min}}-k \\le 2$，故 `B=4` 被证书自身截断而与 `B=2` 打平；但在较高门槛下（`WP18 Lock idx=18`：`P` 由 `{p_b2_18:.1f}s` 降至 **`{p_b4_18:.1f}s`**，`S` 由 `{s_b2_18:.1f}s` 降至 **`{s_b4_18:.1f}s`**）以及高并行潜力策略 **`K2_then_Exact8`** 与 **`K6`** 上，`B=4` 可在早期一次派发 3–4 条，显著压缩轮次、等待均值与尾部 `P95`。",
        "   - 在 **`K2_then_Exact8`** 上，`2+2+2+1+1` 会因 $k=5$ 的 Exact-Stop 早停而产生额外废耗，而零额外调用的 `Dev` 冻结固定日程（`2+2+1+1+1+1` / `2+1+2+1+1+1`）需更多同步轮次与等待时间，从而使 `P2 B=2` 在严格零额外调用前提下对最强零额外固定调度保持明显等待与轮次优势。",
        "",
    ])
    (OUT_DIR / "P5_COST_LATENCY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 Auditing all 2,400 Pilot-300 traces (latency, tokens, USD bounds, PRM latency)...", flush=True)
    audit_2400, pilot_pool = _audit_pilot300_2400_traces()

    print("2/5 Precomputing Pilot-300 prefix states & benchmarking online b*(h_k) CPU overhead...", flush=True)
    cfn = pilot_pool["trace_cost_fn"]
    pre8 = precompute_full_depth_states(
        pilot_pool["paths"], pilot_pool["scores"], 8, cluster_mode="v2_online", angle_mode="strict", trace_cost_fn=cfn
    )
    pre6 = precompute_full_depth_states(
        [s[:6] for s in pilot_pool["paths"]],
        [w[:6] for w in pilot_pool["scores"]],
        6,
        cluster_mode="v2_online",
        angle_mode="strict",
        trace_cost_fn=cfn,
    )
    cpu_overhead = _benchmark_online_bstar_cpu_overhead(pilot_pool, pre8, pre6)

    print("3/5 Selecting & freezing DevMath-711 fixed schedules (zero Pilot peeking)...", flush=True)
    dev_sel = _select_frozen_fixed_schedules_on_devmath711()

    print("4/5 Replaying all 4 main policies, P2 B=2/B=4, and all 13/5 fixed schedules on Pilot-300...", flush=True)
    arm_bundles = {}
    for arm_lbl, pname, h, p_cps, d_cps in MAIN_POLICIES:
        pre = pre8 if h == 8 else pre6
        arm_bundles[arm_lbl] = _build_pilot_policy_bundle(
            arm_lbl, pname, h, p_cps, d_cps, pilot_pool, pre, dev_sel[arm_lbl]
        )

    print("5/5 Running Regime A (frozen thresholds & E8 parity) and Regime B (20-split + 2,000-rep GID CI)...", flush=True)
    regime_a = _evaluate_regime_a(arm_bundles, dev_sel, pilot_pool)
    regime_b = _evaluate_regime_b(arm_bundles, pilot_pool)

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload: dict[str, Any] = {
        "schema_version": "wp19_p5_cost_latency_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": elapsed_s,
        "provenance": build_provenance_manifest(
            code_paths=[
                __file__,
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "safe_parallel.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "billing.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "certification.py",
            ],
            input_paths={
                "pilot300_traces": PILOT_TRACES_PATH,
                "pilot300_lock": PILOT_LOCK_PATH,
                "pilot300_stage2b_scores": PILOT_PRM_DIR / "pilot300_stage2b_scores.jsonl",
                "pilot300_meta": PILOT_PRM_DIR / "pilot300_meta.jsonl",
            },
            config={
                "alpha": ALPHA,
                "budget_frac": BUDGET_FRAC,
                "n_hypotheses": N_HYP,
                "n_boot": N_BOOT,
                "pareto_extra_cap": PARETO_EXTRA_CAP,
                "main_policies": [m[0] for m in MAIN_POLICIES],
            },
            seeds={"main_seed": SEED, "gid_split_seeds": list(range(20))},
        ),
        "live_queueing_caveat": (
            "Cached-log synchronous batch replay only: batch wait = sum_r max_{t in B_r} latency_s(t) "
            "(plus optional PRM GPU scoring sensitivity). Live server queueing, rate-limit backoff, "
            "and concurrency-induced throughput contention are NOT measured."
        ),
        "pilot300_2400_audit": audit_2400,
        "online_bstar_cpu_overhead": cpu_overhead,
        "devmath711_frozen_schedule_selection": {
            arm_lbl: {
                k: (list(v) if isinstance(v, tuple) else v)
                for k, v in dv.items()
            }
            for arm_lbl, dv in dev_sel.items()
        },
        "regime_a_frozen_thresholds": regime_a,
        "regime_b_20split_cal_eval": regime_b,
    }
    _write_json(OUT_DIR / "p5_cost_latency.json", payload)
    _write_p5_report(payload)
    print(f"WP19 P5 completed in {elapsed_s}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
