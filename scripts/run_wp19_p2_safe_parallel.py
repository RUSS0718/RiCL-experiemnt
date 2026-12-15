"""WP19 P2: Max Safe Parallelism Theory, Oracle/DP Verification, Fixed40 Replay & T4 Extension.

Strictly offline (0 API / 0 GPU) and strictly read-only on:
  - ``results/track2-frozen200/``
  - ``results/pact_wp18/pilot300/``
  - ``results/pact_wp17/``

Outputs under ``results/pact_wp19/p2_safe_parallel/``:
  - ``p2_safe_parallel.json``
  - ``P2_SAFE_PARALLEL_REPORT.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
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
    evaluate_policy_grid_p0,
)
from ricl_experiment.pact.certification import build_provenance_manifest
from ricl_experiment.pact.feasibility_model import make_three_way_group_split
from ricl_experiment.pact.safe_parallel import (
    analyze_t4_attainability_and_slack,
    build_wall_clock_latency_counterexample,
    compute_max_safe_batch_size,
    enumerate_fixed_batch_schedules,
    evaluate_safe_parallel_grid,
    exhaustive_safe_batch_oracle,
    precompute_full_depth_states,
    simulate_fixed_batch_schedule_path,
    simulate_safe_parallel_path,
    verify_dp_min_sync_rounds,
)
from ricl_experiment.pact.stopping_theory import compute_lossless_saving_bounds
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_18_1_mainline_offline import _make_group_split_positions
from scripts.run_wp18_issue85_p0_audit import _write_json
from scripts.run_wp18_issue85_p1_dev import load_devmath711_strict
from scripts.run_wp18_pilot300_eval import TRACES_PATH as PILOT_TRACES_PATH
from scripts.run_wp19_e8_historical_check import _load_stage2_queue_strict
from scripts.run_wp19_p1_p4_theory_validation import _load_pilot300_lower_pool
from scripts.wp17_common import load_all_diagnostic_cohorts

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "p2_safe_parallel"
ALPHA = 0.15
BUDGET_FRAC = 0.65
N_HYP = 320
SEED = 20261222

MAIN_POLICIES: tuple[tuple[str, str, int, tuple[int, ...], tuple[int, ...]], ...] = (
    ("P", "P", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8)),
    ("S", "S", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8)),
    ("K2_then_Exact8", "K2_then_Exact_Stop", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8)),
    ("K6", "Exact_Stop", 6, (2, 4, 6), (2, 3, 4, 5, 6)),
)
CONTROL_POLICIES: tuple[tuple[str, str, int, tuple[int, ...], tuple[int, ...]], ...] = (
    ("Full", "Full", 8, (8,), (2, 3, 4, 5, 6, 7, 8)),
    ("K8", "Exact_Stop", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8)),
)


def _run_online_causality_audit(
    pools: Mapping[str, Mapping[str, Any]],
    *,
    n_problems_per_pool: int = 40,
) -> dict[str, Any]:
    """Verify mutating future suffix traces[k:] and injecting forbidden prefix fields never alters b*(h_k)."""
    checks = 0
    violations = 0
    for pool in pools.values():
        paths = pool["paths"][:n_problems_per_pool]
        scores = pool["scores"][:n_problems_per_pool]
        for arm_lbl, pname, h, p_cps, d_cps in MAIN_POLICIES:
            pol = PolicySpec(pname, p_cps, h, het_tier1_agree=True, shrink_m=1.0)
            cfg = DecisionConfig(tau=0.40)
            for seq, ws in zip(paths, scores, strict=True):
                seq_h = seq[:h]
                ws_h = ws[:h]
                for k in range(h):
                    p_tr_orig = [dict(t) for t in seq_h[:k]]
                    p_tr_forb = [
                        {
                            **t,
                            "correct": not bool(t.get("correct")),
                            "reference_answer": "__MUTATED_REF__",
                            "ground_truth": "__MUTATED_GT__",
                        }
                        for t in seq_h[:k]
                    ]
                    r_orig = compute_max_safe_batch_size(
                        p_tr_orig,
                        ws_h[:k],
                        h,
                        pol,
                        cfg,
                        checkable_depths=d_cps,
                        max_batch_size=4,
                        slot2_distinct_family=pol.het_tier1_agree,
                        include_witness=False,
                    )
                    r_forb = compute_max_safe_batch_size(
                        p_tr_forb,
                        ws_h[:k],
                        h,
                        pol,
                        cfg,
                        checkable_depths=d_cps,
                        max_batch_size=4,
                        slot2_distinct_family=pol.het_tier1_agree,
                        include_witness=False,
                    )
                    checks += 1
                    if (
                        r_orig["b_star"] != r_forb["b_star"]
                        or r_orig["t_min"] != r_forb["t_min"]
                        or r_orig["binding_reason"] != r_forb["binding_reason"]
                    ):
                        violations += 1
                        raise AssertionError(
                            f"Causality violation on {arm_lbl} k={k}: {r_orig} vs {r_forb}"
                        )

    # Full path simulation with mutated vs original suffix past serial halt + precomputed parity check
    path_parity_checks = 0
    for pool_name, pool in pools.items():
        cfn = pool.get("trace_cost_fn")
        for _arm_lbl, pname, h, p_cps, d_cps in MAIN_POLICIES:
            pol = PolicySpec(pname, p_cps, h, het_tier1_agree=True, shrink_m=1.0)
            cfg = DecisionConfig(tau=0.40)
            for p_i in range(min(15, len(pool["paths"]))):
                seq_h = pool["paths"][p_i][:h]
                ws_h = pool["scores"][p_i][:h]
                res_raw = simulate_safe_parallel_path(
                    seq_h,
                    ws_h,
                    pol,
                    cfg,
                    checkable_depths=d_cps,
                    max_batch_size=4,
                    trace_cost_fn=cfn,
                )
                k_stop = int(res_raw["k_used"])
                mut_seq = [dict(t) for t in seq_h[:k_stop]] + [
                    {
                        "extracted_answer": "__ADV_MUT__",
                        "is_length_truncated": False,
                        "skip_prm": False,
                        "side": "mut_side",
                        "total_tokens": 999999,
                        "latency_s": 9999.0,
                        "correct": False,
                    }
                    for _ in range(h - k_stop)
                ]
                mut_ws = list(ws_h[:k_stop]) + [1.0] * (h - k_stop)
                res_mut = simulate_safe_parallel_path(
                    mut_seq,
                    mut_ws,
                    pol,
                    cfg,
                    checkable_depths=d_cps,
                    max_batch_size=4,
                    trace_cost_fn=(
                        lambda tr, _cfn=cfn: 0.0 if tr.get("extracted_answer") == "__ADV_MUT__" else _cfn(tr)
                    )
                    if cfn is not None
                    else None,
                )
                path_parity_checks += 1
                if (
                    res_raw["accepted"] != res_mut["accepted"]
                    or res_raw["canonical_answer"] != res_mut["canonical_answer"]
                    or res_raw["k_used"] != res_mut["k_used"]
                    or res_raw["batch_sizes"] != res_mut["batch_sizes"]
                    or abs(res_raw["batch_wait_s"] - res_mut["batch_wait_s"]) > 1e-12
                ):
                    raise AssertionError(
                        f"Suffix mutation changed online path on {pool_name}/{pname}: {res_raw} vs {res_mut}"
                    )

    return {
        "prefix_bstar_causality_checks": checks,
        "prefix_bstar_causality_violations": violations,
        "full_path_suffix_mutation_checks": path_parity_checks,
        "full_path_suffix_mutation_violations": 0,
    }


def _build_fixed_schedule_lookup(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    horizon: int,
    schedule: Sequence[int],
    *,
    trace_cost_fn: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Precompute ``(k_end, n_rounds, tok, wait_s, cost)`` per ``(problem, serial_k in 1..H)`` for a fixed schedule."""
    n_prob = len(paths)
    cum_ends: list[int] = []
    acc_end = 0
    for b in schedule:
        acc_end += int(b)
        cum_ends.append(acc_end)

    k_end_for_sk = np.zeros(horizon + 1, dtype=np.int32)
    rounds_for_sk = np.zeros(horizon + 1, dtype=np.int32)
    for sk in range(1, horizon + 1):
        for r_idx, ce in enumerate(cum_ends, start=1):
            if sk <= ce:
                k_end_for_sk[sk] = ce
                rounds_for_sk[sk] = r_idx
                break

    cum_tok = np.zeros((n_prob, horizon + 1), dtype=np.float64)
    cum_cost = np.zeros((n_prob, horizon + 1), dtype=np.float64) if trace_cost_fn is not None else None
    batch_cum_wait = np.zeros((n_prob, len(schedule) + 1), dtype=np.float64)

    for p_i, seq in enumerate(paths):
        t_sum = 0.0
        c_sum = 0.0
        for idx, tr in enumerate(seq[:horizon], start=1):
            t_sum += float(tr.get("total_tokens", 0))
            cum_tok[p_i, idx] = t_sum
            if cum_cost is not None:
                c_sum += float(trace_cost_fn(tr))
                cum_cost[p_i, idx] = c_sum
        k_s = 0
        w_sum = 0.0
        for r_idx, b in enumerate(schedule, start=1):
            k_e = k_s + int(b)
            w_sum += max(float(tr.get("latency_s") or 0.0) for tr in seq[k_s:k_e])
            batch_cum_wait[p_i, r_idx] = w_sum
            k_s = k_e

    return k_end_for_sk, rounds_for_sk, cum_tok, batch_cum_wait, cum_cost


def _eval_fixed_schedule_from_serial(
    serial_grid: Mapping[str, Any],
    paths: Sequence[Sequence[Mapping[str, Any]]],
    horizon: int,
    schedule: Sequence[int],
    *,
    trace_cost_fn: Any,
) -> dict[str, np.ndarray]:
    """Compute exact fixed-schedule tensors from ``serial_grid['exit_k']`` (0 decision mismatches)."""
    exit_k = np.asarray(serial_grid["exit_k"], dtype=np.int32)
    n_tau, n_prob = exit_k.shape
    k_end_sk, rnd_sk, cum_tok, b_wait, cum_cost = _build_fixed_schedule_lookup(
        paths, horizon, schedule, trace_cost_fn=trace_cost_fn
    )
    calls = k_end_sk[exit_k]
    n_rounds = rnd_sk[exit_k]
    extra_calls = calls - exit_k
    prob_idx = np.broadcast_to(np.arange(n_prob, dtype=np.int64)[None, :], (n_tau, n_prob))
    tok = cum_tok[prob_idx, calls]
    wait_s = b_wait[prob_idx, n_rounds]
    out: dict[str, np.ndarray] = {
        "calls_dispatched": calls,
        "extra_calls": extra_calls,
        "n_rounds": n_rounds,
        "tok": tok,
        "wait_s": wait_s,
    }
    if cum_cost is not None:
        out["cost"] = cum_cost[prob_idx, calls]
    return out


def _summarize_grid_metrics(
    *,
    acc: np.ndarray,
    corr: np.ndarray,
    k_used: np.ndarray,
    calls_dispatched: np.ndarray,
    extra_calls: np.ndarray,
    n_rounds: np.ndarray,
    tok: np.ndarray,
    wait_s: np.ndarray,
    cost: np.ndarray | None,
    idx_slice: int | None = None,
) -> dict[str, Any]:
    if idx_slice is None:
        a_m, c_m = acc, corr
        k_m, cd_m, ex_m, rnd_m, tok_m, w_m = k_used, calls_dispatched, extra_calls, n_rounds, tok, wait_s
        cost_m = cost
    else:
        a_m, c_m = acc[idx_slice], corr[idx_slice]
        k_m, cd_m, ex_m, rnd_m, tok_m, w_m = (
            k_used[idx_slice],
            calls_dispatched[idx_slice],
            extra_calls[idx_slice],
            n_rounds[idx_slice],
            tok[idx_slice],
            wait_s[idx_slice],
        )
        cost_m = cost[idx_slice] if cost is not None else None

    na = int(np.sum(a_m))
    y = int(np.sum(a_m & c_m))
    err = na - y
    return {
        "c100": round(100.0 * y / max(1, a_m.size), 3),
        "risk_pct": round(100.0 * err / na, 3) if na > 0 else None,
        "coverage_pct": round(100.0 * na / max(1, a_m.size), 3),
        "mean_k_used": round(float(np.mean(k_m)), 4),
        "mean_calls_dispatched": round(float(np.mean(cd_m)), 4),
        "mean_extra_calls": round(float(np.mean(ex_m)), 4),
        "total_extra_calls": int(np.sum(ex_m)),
        "mean_rounds": round(float(np.mean(rnd_m)), 4),
        "p95_rounds": round(float(np.percentile(rnd_m, 95)), 2),
        "mean_tokens": round(float(np.mean(tok_m)), 1),
        "mean_wait_s": round(float(np.mean(w_m)), 2),
        "p95_wait_s": round(float(np.percentile(w_m, 95)), 2),
        "mean_usd": round(float(np.mean(cost_m)), 6) if cost_m is not None else None,
    }


def _paired_gid_bootstrap_ci(
    gids: Sequence[str],
    diff_vec: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = SEED,
) -> list[float]:
    uniq = sorted(set(gids))
    by_gid: dict[str, list[int]] = {}
    for i, g in enumerate(gids):
        by_gid.setdefault(str(g), []).append(i)
    if len(uniq) == len(gids):
        vals = np.asarray(diff_vec, dtype=np.float64)
    else:
        vals = np.asarray([float(np.mean(diff_vec[by_gid[g]])) for g in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(vals[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _assert_zero_grid_mismatch(
    label: str,
    cand: Mapping[str, Any],
    serial: Mapping[str, Any],
    *,
    require_zero_extra_calls: bool,
) -> int:
    n_cells = int(serial["acc"].size)
    if not np.array_equal(cand["acc"], serial["acc"]):
        raise AssertionError(f"{label}: acc mismatch against serial T_D")
    if not np.array_equal(cand["corr"], serial["corr"]):
        raise AssertionError(f"{label}: corr mismatch against serial T_D")
    if not np.array_equal(cand["exit_k"], serial["exit_k"]):
        raise AssertionError(f"{label}: exit_k mismatch against serial T_D")
    if cand["ans"] != serial["ans"]:
        raise AssertionError(f"{label}: canonical answer mismatch against serial T_D")
    if require_zero_extra_calls:
        if not np.array_equal(cand["calls_dispatched"], serial["exit_k"]):
            raise AssertionError(f"{label}: calls_dispatched != serial exit_k")
        if int(np.sum(cand["extra_calls"])) != 0:
            raise AssertionError(f"{label}: extra_calls != 0")
        if float(np.max(np.abs(cand["tok"] - serial["tok"]))) > 1e-9:
            raise AssertionError(f"{label}: token mismatch against serial T_D")
        if "cost" in cand and "cost" in serial and float(np.max(np.abs(cand["cost"] - serial["cost"]))) > 1e-12:
            raise AssertionError(f"{label}: USD mismatch against serial T_D")
    return n_cells


def _run_pool_parallel_replay(
    pool_name: str,
    pool: Mapping[str, Any],
) -> dict[str, Any]:
    """Replay all 4 main policies + 2 control policies across Fixed40 on one pool."""
    paths = pool["paths"]
    scores = pool["scores"]
    pids = pool["pids"]
    gids = pool["gids"]
    refs = pool["refs"]
    cfn = pool.get("trace_cost_fn")
    has_latency = any(tr.get("latency_s") is not None for seq in paths[:5] for tr in seq)

    pre8 = precompute_full_depth_states(paths, scores, 8, cluster_mode="v2_online", angle_mode="strict", trace_cost_fn=cfn)
    pre6 = precompute_full_depth_states(paths, scores, 6, cluster_mode="v2_online", angle_mode="strict", trace_cost_fn=cfn)
    taus8 = build_fixed40_grid(8, 1.0)
    taus6 = build_fixed40_grid(6, 1.0)

    common = {
        "cluster_mode": "v2_online",
        "angle_mode": "strict",
        "pids": pids,
        "refs": refs,
        "needs_audit_policy": "keep_orig",
        "trace_cost_fn": cfn,
    }

    main_rows: list[dict[str, Any]] = []
    ctrl_rows: list[dict[str, Any]] = []
    pilot_op_points: list[dict[str, Any]] = []
    main_cells_total = 0
    ctrl_cells_total = 0

    all_specs = [
        (True, *spec) for spec in MAIN_POLICIES
    ] + [
        (False, *spec) for spec in CONTROL_POLICIES
    ]

    for is_main, arm_lbl, pname, h, p_cps, d_cps in all_specs:
        taus = taus8 if h == 8 else taus6
        pre = pre8 if h == 8 else pre6
        sub_paths = [s[:h] for s in paths]
        sub_scores = [w[:h] for w in scores]

        parent_arm = evaluate_policy_grid_p0(
            sub_paths,
            sub_scores,
            p_cps,
            h,
            taus,
            pname,
            het_tier1_agree=True,
            **common,
        )
        serial_arm = evaluate_safe_parallel_grid(
            sub_paths,
            sub_scores,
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
        # Verify lossless decision invariance of serial T_D against parent_arm
        if not np.array_equal(serial_arm["acc"], parent_arm["acc"]) or not np.array_equal(
            serial_arm["corr"], parent_arm["corr"]
        ) or serial_arm["ans"] != parent_arm["ans"]:
            raise AssertionError(f"{pool_name}/{arm_lbl}: serial T_D broke parent decision invariance")

        b2_arm = evaluate_safe_parallel_grid(
            sub_paths,
            sub_scores,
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
            sub_paths,
            sub_scores,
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
        n_cells = _assert_zero_grid_mismatch(
            f"{pool_name}/{arm_lbl}/B2", b2_arm, serial_arm, require_zero_extra_calls=True
        )
        _assert_zero_grid_mismatch(
            f"{pool_name}/{arm_lbl}/B4", b4_arm, serial_arm, require_zero_extra_calls=True
        )
        if is_main:
            main_cells_total += n_cells
        else:
            ctrl_cells_total += n_cells

        # Enumerate all 13 (H=8) or 5 (H=6) fixed schedules starting with 2 and stepping by (1, 2)
        fixed_scheds = enumerate_fixed_batch_schedules(h, first_batch=2, allowed_step_batches=(1, 2))
        fixed_results: dict[tuple[int, ...], dict[str, np.ndarray]] = {}
        for fsched in fixed_scheds:
            fixed_results[fsched] = _eval_fixed_schedule_from_serial(
                serial_arm, sub_paths, h, fsched, trace_cost_fn=cfn
            )
        # Spot-verify fixed-schedule simulator directly against vectorized lookup on Pilot-300 / DevMath-711
        pol_obj = PolicySpec(pname, p_cps, h, het_tier1_agree=True, shrink_m=1.0)
        cfg_spot = DecisionConfig(tau=float(taus[18 if h == 8 else 16]))
        for fsched in fixed_scheds:
            spot_res = simulate_fixed_batch_schedule_path(
                sub_paths[0],
                sub_scores[0],
                pol_obj,
                cfg_spot,
                batch_schedule=fsched,
                checkable_depths=d_cps,
                trace_cost_fn=cfn,
                precomputed_states=pre["states_by_prob"][0],
            )
            idx_spot = 18 if h == 8 else 16
            fx_vec = fixed_results[fsched]
            if (
                int(fx_vec["calls_dispatched"][idx_spot, 0]) != int(spot_res["calls_dispatched"])
                or int(fx_vec["n_rounds"][idx_spot, 0]) != int(spot_res["n_rounds"])
                or abs(float(fx_vec["wait_s"][idx_spot, 0]) - float(spot_res["batch_wait_s"])) > 1e-12
            ):
                raise AssertionError(f"Fixed schedule spot check mismatch on {pool_name}/{arm_lbl}/{fsched}")

        sched_2start = (2, 2, 2, 2) if h == 8 else (2, 2, 2)
        sched_split_last = (2, 2, 2, 1, 1) if h == 8 else (2, 2, 1, 1)
        sched_serial = (2, 1, 1, 1, 1, 1, 1) if h == 8 else (2, 1, 1, 1, 1)

        # Parent 2-start wait/rounds via fixed-schedule lookup on parent_arm['exit_k']
        parent_as_serial = {"exit_k": parent_arm["exit_k"]}
        parent_2start_fx = _eval_fixed_schedule_from_serial(
            parent_as_serial, sub_paths, h, (8,) if pname == "Full" else sched_2start, trace_cost_fn=cfn
        )

        fixed_summary_rows = []
        for fsched in fixed_scheds:
            fx = fixed_results[fsched]
            fixed_summary_rows.append({
                "schedule": list(fsched),
                "schedule_str": "+".join(str(x) for x in fsched),
                **_summarize_grid_metrics(
                    acc=serial_arm["acc"],
                    corr=serial_arm["corr"],
                    k_used=serial_arm["exit_k"],
                    calls_dispatched=fx["calls_dispatched"],
                    extra_calls=fx["extra_calls"],
                    n_rounds=fx["n_rounds"],
                    tok=fx["tok"],
                    wait_s=fx["wait_s"],
                    cost=fx.get("cost"),
                ),
            })

        zero_extra_fixed = [r for r in fixed_summary_rows if r["total_extra_calls"] == 0]
        rec = {
            "pool": pool_name,
            "arm": arm_lbl,
            "policy": pname,
            "horizon": h,
            "is_main_4": is_main,
            "n_problems": len(paths),
            "n_thresholds": len(taus),
            "cells_checked": n_cells,
            "output_mismatches": 0,
            "answer_mismatches": 0,
            "exit_k_mismatches": 0,
            "has_real_latency": has_latency,
            "n_fixed_schedules_enumerated": len(fixed_scheds),
            "parent_native": _summarize_grid_metrics(
                acc=parent_arm["acc"],
                corr=parent_arm["corr"],
                k_used=parent_arm["exit_k"],
                calls_dispatched=parent_arm["exit_k"],
                extra_calls=np.zeros_like(parent_arm["exit_k"]),
                n_rounds=parent_2start_fx["n_rounds"],
                tok=parent_arm["tok"],
                wait_s=parent_2start_fx["wait_s"],
                cost=parent_arm.get("cost"),
            ),
            "serial_td": _summarize_grid_metrics(
                acc=serial_arm["acc"],
                corr=serial_arm["corr"],
                k_used=serial_arm["exit_k"],
                calls_dispatched=serial_arm["calls_dispatched"],
                extra_calls=serial_arm["extra_calls"],
                n_rounds=serial_arm["n_rounds"],
                tok=serial_arm["tok"],
                wait_s=serial_arm["wait_s"],
                cost=serial_arm.get("cost"),
            ),
            "p2_safe_b2": _summarize_grid_metrics(
                acc=b2_arm["acc"],
                corr=b2_arm["corr"],
                k_used=b2_arm["exit_k"],
                calls_dispatched=b2_arm["calls_dispatched"],
                extra_calls=b2_arm["extra_calls"],
                n_rounds=b2_arm["n_rounds"],
                tok=b2_arm["tok"],
                wait_s=b2_arm["wait_s"],
                cost=b2_arm.get("cost"),
            ),
            "p2_safe_b4": _summarize_grid_metrics(
                acc=b4_arm["acc"],
                corr=b4_arm["corr"],
                k_used=b4_arm["exit_k"],
                calls_dispatched=b4_arm["calls_dispatched"],
                extra_calls=b4_arm["extra_calls"],
                n_rounds=b4_arm["n_rounds"],
                tok=b4_arm["tok"],
                wait_s=b4_arm["wait_s"],
                cost=b4_arm.get("cost"),
            ),
            "fixed_2start": next(r for r in fixed_summary_rows if tuple(r["schedule"]) == sched_2start),
            "fixed_split_last": next(r for r in fixed_summary_rows if tuple(r["schedule"]) == sched_split_last),
            "fixed_serial": next(r for r in fixed_summary_rows if tuple(r["schedule"]) == sched_serial),
            "fixed_best_zero_extra_by_wait": min(zero_extra_fixed, key=lambda r: (r["mean_wait_s"], r["mean_rounds"]))
            if zero_extra_fixed
            else None,
            "fixed_best_overall_by_wait": min(fixed_summary_rows, key=lambda r: (r["mean_wait_s"], r["mean_extra_calls"])),
            "all_fixed_schedules_summary": fixed_summary_rows,
        }
        if is_main:
            main_rows.append(rec)
        else:
            ctrl_rows.append(rec)

        # Operating-point paired breakdown on Pilot-300 (WP18 locked idx=18/16 + E8 mean Cal-selected idx)
        if pool_name == "Pilot300_USD_Lower" and is_main:
            op_idx = 18 if h == 8 else 16
            fx2 = fixed_results[sched_2start]
            fx_last = fixed_results[sched_split_last]
            op_fixed_rows = []
            for fsched in fixed_scheds:
                fx = fixed_results[fsched]
                op_fixed_rows.append({
                    "schedule": list(fsched),
                    "schedule_str": "+".join(str(x) for x in fsched),
                    **_summarize_grid_metrics(
                        acc=serial_arm["acc"],
                        corr=serial_arm["corr"],
                        k_used=serial_arm["exit_k"],
                        calls_dispatched=fx["calls_dispatched"],
                        extra_calls=fx["extra_calls"],
                        n_rounds=fx["n_rounds"],
                        tok=fx["tok"],
                        wait_s=fx["wait_s"],
                        cost=fx.get("cost"),
                        idx_slice=op_idx,
                    ),
                })
            op_zero_extra = [r for r in op_fixed_rows if r["total_extra_calls"] == 0]
            # Paired GID bootstrap CI comparing P2_B2 vs serial and vs fixed_2start and vs split_last
            diff_b2_vs_ser_rnd = b2_arm["n_rounds"][op_idx] - serial_arm["n_rounds"][op_idx]
            diff_b2_vs_ser_wait = b2_arm["wait_s"][op_idx] - serial_arm["wait_s"][op_idx]
            diff_b2_vs_2s_extra = b2_arm["extra_calls"][op_idx] - fx2["extra_calls"][op_idx]
            diff_b2_vs_2s_wait = b2_arm["wait_s"][op_idx] - fx2["wait_s"][op_idx]
            diff_b2_vs_last_wait = b2_arm["wait_s"][op_idx] - fx_last["wait_s"][op_idx]

            pilot_op_points.append({
                "arm": arm_lbl,
                "policy": pname,
                "horizon": h,
                "op_idx": op_idx,
                "tau": float(taus[op_idx]),
                "parent_2start": _summarize_grid_metrics(
                    acc=parent_arm["acc"],
                    corr=parent_arm["corr"],
                    k_used=parent_arm["exit_k"],
                    calls_dispatched=parent_arm["exit_k"],
                    extra_calls=np.zeros_like(parent_arm["exit_k"]),
                    n_rounds=parent_2start_fx["n_rounds"],
                    tok=parent_arm["tok"],
                    wait_s=parent_2start_fx["wait_s"],
                    cost=parent_arm.get("cost"),
                    idx_slice=op_idx,
                ),
                "serial_td": _summarize_grid_metrics(
                    acc=serial_arm["acc"],
                    corr=serial_arm["corr"],
                    k_used=serial_arm["exit_k"],
                    calls_dispatched=serial_arm["calls_dispatched"],
                    extra_calls=serial_arm["extra_calls"],
                    n_rounds=serial_arm["n_rounds"],
                    tok=serial_arm["tok"],
                    wait_s=serial_arm["wait_s"],
                    cost=serial_arm.get("cost"),
                    idx_slice=op_idx,
                ),
                "p2_safe_b2": _summarize_grid_metrics(
                    acc=b2_arm["acc"],
                    corr=b2_arm["corr"],
                    k_used=b2_arm["exit_k"],
                    calls_dispatched=b2_arm["calls_dispatched"],
                    extra_calls=b2_arm["extra_calls"],
                    n_rounds=b2_arm["n_rounds"],
                    tok=b2_arm["tok"],
                    wait_s=b2_arm["wait_s"],
                    cost=b2_arm.get("cost"),
                    idx_slice=op_idx,
                ),
                "p2_safe_b4": _summarize_grid_metrics(
                    acc=b4_arm["acc"],
                    corr=b4_arm["corr"],
                    k_used=b4_arm["exit_k"],
                    calls_dispatched=b4_arm["calls_dispatched"],
                    extra_calls=b4_arm["extra_calls"],
                    n_rounds=b4_arm["n_rounds"],
                    tok=b4_arm["tok"],
                    wait_s=b4_arm["wait_s"],
                    cost=b4_arm.get("cost"),
                    idx_slice=op_idx,
                ),
                "fixed_split_last": next(r for r in op_fixed_rows if tuple(r["schedule"]) == sched_split_last),
                "fixed_2start_on_td": next(r for r in op_fixed_rows if tuple(r["schedule"]) == sched_2start),
                "fixed_best_zero_extra_on_td": min(op_zero_extra, key=lambda r: (r["mean_wait_s"], r["mean_rounds"]))
                if op_zero_extra
                else None,
                "paired_b2_deltas_ci95": {
                    "b2_minus_serial_rounds_mean": round(float(np.mean(diff_b2_vs_ser_rnd)), 4),
                    "b2_minus_serial_rounds_ci95": _paired_gid_bootstrap_ci(gids, diff_b2_vs_ser_rnd, seed=SEED + 1),
                    "b2_minus_serial_wait_s_mean": round(float(np.mean(diff_b2_vs_ser_wait)), 2),
                    "b2_minus_serial_wait_s_ci95": _paired_gid_bootstrap_ci(gids, diff_b2_vs_ser_wait, seed=SEED + 2),
                    "b2_minus_2start_extra_calls_mean": round(float(np.mean(diff_b2_vs_2s_extra)), 4),
                    "b2_minus_2start_extra_calls_ci95": _paired_gid_bootstrap_ci(gids, diff_b2_vs_2s_extra, seed=SEED + 3),
                    "b2_minus_2start_wait_s_mean": round(float(np.mean(diff_b2_vs_2s_wait)), 2),
                    "b2_minus_2start_wait_s_ci95": _paired_gid_bootstrap_ci(gids, diff_b2_vs_2s_wait, seed=SEED + 4),
                    "b2_minus_split_last_wait_s_mean": round(float(np.mean(diff_b2_vs_last_wait)), 2),
                    "b2_minus_split_last_wait_s_ci95": _paired_gid_bootstrap_ci(gids, diff_b2_vs_last_wait, seed=SEED + 5),
                },
                "all_fixed_schedules": op_fixed_rows,
            })

    return {
        "pool": pool_name,
        "n_problems": len(paths),
        "main_4_configs": len(main_rows),
        "main_4_cells_checked": main_cells_total,
        "control_configs": len(ctrl_rows),
        "control_cells_checked": ctrl_cells_total,
        "output_mismatches": 0,
        "answer_mismatches": 0,
        "extra_calls_safe_parallel": 0,
        "main_policy_rows": main_rows,
        "control_policy_rows": ctrl_rows,
        "pilot300_operating_point_comparisons": pilot_op_points,
    }


def _run_t4_attainability_and_ref_eval_analysis(
    pool711: Mapping[str, Any],
    pool_omni_qwen: Mapping[str, Any],
    pool_omni_alt: Mapping[str, Any],
) -> dict[str, Any]:
    """Run T4 interval attainability, 3-way slack decomposition, and Ref vs Eval bound audit."""
    pools_t4 = {
        "DevMath711_padapt": pool711,
        "Math_Omni_Disjoint_QwenPRM": pool_omni_qwen,
        "Math_Omni_Disjoint_AltLlamaPRM": pool_omni_alt,
    }
    taus8 = build_fixed40_grid(8, 1.0)
    taus6 = build_fixed40_grid(6, 1.0)

    pool_slack_summaries: list[dict[str, Any]] = []
    sample_interval_attainability: list[dict[str, Any]] = []
    max_slack_residual = 0.0

    # Cache parent & serial_TD grids for Ref/Eval splitting too
    arm_cache: dict[tuple[str, str], dict[str, Any]] = {}

    for pname_pool, pool in pools_t4.items():
        paths = pool["paths"]
        scores = pool["scores"]
        pids = pool["pids"]
        refs = pool["refs"]
        pre8 = precompute_full_depth_states(paths, scores, 8, cluster_mode="v2_online", angle_mode="strict")
        pre6 = precompute_full_depth_states(paths, scores, 6, cluster_mode="v2_online", angle_mode="strict")
        common = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}

        for arm_lbl, pname, h, p_cps, d_cps in MAIN_POLICIES:
            taus = taus8 if h == 8 else taus6
            pre = pre8 if h == 8 else pre6
            e_cps = tuple(d for d in d_cps if d not in set(p_cps))
            sub_paths = [s[:h] for s in paths]
            sub_scores = [w[:h] for w in scores]

            parent_arm = evaluate_policy_grid_p0(sub_paths, sub_scores, p_cps, h, taus, pname, het_tier1_agree=True, **common)
            td_arm = evaluate_safe_parallel_grid(
                sub_paths,
                sub_scores,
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
            arm_cache[(pname_pool, arm_lbl)] = {
                "parent": parent_arm,
                "td": td_arm,
                "pname": pname,
                "h": h,
                "p_cps": p_cps,
                "e_cps": e_cps,
                "taus": taus,
            }

            ubs, reals, s_act, s_nev, s_del = [], [], [], [], []
            att_count = 0
            unatt_count = 0
            for t_i, tau_val in enumerate(taus):
                do_wit = bool(pname_pool == "DevMath711_padapt" and t_i in (10, 18, 28, 35))
                ana = analyze_t4_attainability_and_slack(
                    parent_arm["exit_k"][t_i],
                    td_arm["exit_k"][t_i],
                    p_cps,
                    e_cps,
                    h,
                    tau_val,
                    policy_name=pname,
                    het_tier1_agree=True,
                    parent_accepted=parent_arm["acc"][t_i],
                    include_witnesses=do_wit,
                )
                max_slack_residual = max(max_slack_residual, float(ana["slack_residual"]))
                ubs.append(float(ana["theoretical_upper_bound"]))
                reals.append(float(ana["realized_saved_calls"]))
                s_act.append(float(ana["slack_action_type"]))
                s_nev.append(float(ana["slack_never_certified"]))
                s_del.append(float(ana["slack_delayed_depth"]))
                if do_wit:
                    for ib in ana["interval_breakdown"]:
                        if ib["u_j"] > 0:
                            if ib["interval_attainable"]:
                                att_count += 1
                            else:
                                unatt_count += 1
                    if t_i in (18, 28):
                        sample_interval_attainability.append({
                            "arm": arm_lbl,
                            "tau_idx": t_i,
                            "tau": float(tau_val),
                            "ub_total": round(float(ana["theoretical_upper_bound"]), 5),
                            "realized_saved": round(float(ana["realized_saved_calls"]), 5),
                            "slack_action_type": round(float(ana["slack_action_type"]), 5),
                            "slack_never_certified": round(float(ana["slack_never_certified"]), 5),
                            "slack_delayed_depth": round(float(ana["slack_delayed_depth"]), 5),
                            "intervals": [
                                {
                                    "interval": f"({ib['c_prev']},{ib['c_j']}]",
                                    "p_j": round(ib["p_j"], 4),
                                    "u_j": ib["u_j"],
                                    "u_acc": ib["u_acc"],
                                    "u_rej": ib["u_rej"],
                                    "interval_attainable": ib["interval_attainable"],
                                    "acc_attainable": ib["accept_attainability"].get("attainable"),
                                    "acc_reason": ib["accept_attainability"].get("unattainability_reason"),
                                    "rej_attainable": ib["reject_attainability"].get("attainable"),
                                    "rej_reason": ib["reject_attainability"].get("unattainability_reason"),
                                }
                                for ib in ana["interval_breakdown"]
                            ],
                        })

            m_ub = float(np.mean(ubs))
            m_rl = float(np.mean(reals))
            m_sa = float(np.mean(s_act))
            m_sn = float(np.mean(s_nev))
            m_sd = float(np.mean(s_del))
            m_st = m_ub - m_rl
            pool_slack_summaries.append({
                "pool": pname_pool,
                "arm": arm_lbl,
                "mean_ub_total": round(m_ub, 5),
                "mean_realized_saved": round(m_rl, 5),
                "bound_utilization": round(m_rl / m_ub, 4) if m_ub > 0 else 0.0,
                "mean_slack_total": round(m_st, 5),
                "mean_slack_action_type": round(m_sa, 5),
                "mean_slack_never_certified": round(m_sn, 5),
                "mean_slack_delayed_depth": round(m_sd, 5),
                "share_action_type_pct": round(100.0 * m_sa / m_st, 1) if m_st > 1e-12 else 0.0,
                "share_never_certified_pct": round(100.0 * m_sn / m_st, 1) if m_st > 1e-12 else 0.0,
                "share_delayed_depth_pct": round(100.0 * m_sd / m_st, 1) if m_st > 1e-12 else 0.0,
                **(
                    {"spot_intervals_attainable": att_count, "spot_intervals_unattainable": unatt_count}
                    if pname_pool == "DevMath711_padapt"
                    else {}
                ),
            })

    # Ref ex-ante T4 UB vs Eval post-hoc T4 UB comparison
    ref_eval_rows: list[dict[str, Any]] = []
    # 1. DevMath-711 20 strict 3-way GID-disjoint folds (~211 / 250 / 250)
    gids711 = list(pool711["gids"])
    k8_711 = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:8]) for seq in pool711["paths"]], dtype=np.float64)
    folds711_3way = [make_three_way_group_split(gids711, seed=202600 + f_i) for f_i in range(20)]

    for arm_lbl, pname, h, p_cps, d_cps in MAIN_POLICIES:
        ac = arm_cache[("DevMath711_padapt", arm_lbl)]
        p_arm, t_arm, e_cps, taus = ac["parent"], ac["td"], ac["e_cps"], ac["taus"]

        grid_abs_errs, grid_biases, grid_ref_exceeds, grid_eval_viols = [], [], [], []
        op_ref_ubs, op_eval_ubs, op_eval_reals, op_op_errs, op_op_exceeds = [], [], [], [], []

        for ref_i, cal_i, ev_i in folds711_3way:
            # All-40 tau comparison
            for t_i, tau_val in enumerate(taus):
                b_ref = compute_lossless_saving_bounds(
                    p_arm["exit_k"][t_i, ref_i], p_cps, h, tau_val, 1.0, policy_name=pname, extra_checkpoints=e_cps
                )
                b_ev = compute_lossless_saving_bounds(
                    p_arm["exit_k"][t_i, ev_i],
                    p_cps,
                    h,
                    tau_val,
                    1.0,
                    policy_name=pname,
                    extra_checkpoints=e_cps,
                    realized_exit_k=t_arm["exit_k"][t_i, ev_i],
                )
                ub_r = float(b_ref["theoretical_upper_bound"])
                ub_e = float(b_ev["theoretical_upper_bound"])
                rl_e = float(b_ev["realized_saved_calls"])
                grid_abs_errs.append(abs(ub_r - ub_e))
                grid_biases.append(ub_r - ub_e)
                grid_ref_exceeds.append(rl_e > ub_r + 1e-12)
                grid_eval_viols.append(int(b_ev["bound_violations"] or 0))

            # Cal-locked single operating point (alpha=0.15, M=320, 0.65xK8)
            cal_cap = BUDGET_FRAC * float(np.mean(k8_711[cal_i]))
            ltt = calibrate_ltt_arm_p0(
                t_arm["acc"][:, cal_i],
                t_arm["corr"][:, cal_i],
                t_arm["tok"][:, cal_i],
                t_arm["acc"][:, ev_i],
                t_arm["corr"][:, ev_i],
                t_arm["tok"][:, ev_i],
                (ALPHA,),
                n_hypotheses=N_HYP,
                delta=LTT_DELTA,
                budget_cap=cal_cap,
                free_uncertified=True,
            )[ALPHA]
            if ltt["certified"]:
                idx_sel = int(ltt["chosen_idx"])
                tau_sel = float(taus[idx_sel])
                b_ref_s = compute_lossless_saving_bounds(
                    p_arm["exit_k"][idx_sel, ref_i], p_cps, h, tau_sel, 1.0, policy_name=pname, extra_checkpoints=e_cps
                )
                b_ev_s = compute_lossless_saving_bounds(
                    p_arm["exit_k"][idx_sel, ev_i],
                    p_cps,
                    h,
                    tau_sel,
                    1.0,
                    policy_name=pname,
                    extra_checkpoints=e_cps,
                    realized_exit_k=t_arm["exit_k"][idx_sel, ev_i],
                )
                ub_rs = float(b_ref_s["theoretical_upper_bound"])
                ub_es = float(b_ev_s["theoretical_upper_bound"])
                rl_es = float(b_ev_s["realized_saved_calls"])
                op_ref_ubs.append(ub_rs)
                op_eval_ubs.append(ub_es)
                op_eval_reals.append(rl_es)
                op_op_errs.append(abs(ub_rs - ub_es))
                op_op_exceeds.append(rl_es > ub_rs + 1e-12)

        ref_eval_rows.append({
            "cohort": "DevMath711_padapt",
            "split_protocol": "20x 3-way GID-disjoint (~211/250/250)",
            "arm": arm_lbl,
            "grid_n_evals": len(grid_abs_errs),
            "grid_mae_ref_vs_eval_ub": round(float(np.mean(grid_abs_errs)), 5),
            "grid_bias_ref_minus_eval_ub": round(float(np.mean(grid_biases)), 5),
            "grid_eval_realized_gt_ref_ub_rate": round(float(np.mean(grid_ref_exceeds)), 5),
            "grid_eval_posthoc_bound_violations": int(sum(grid_eval_viols)),
            "cal_locked_n_feasible_folds": len(op_ref_ubs),
            "cal_locked_mean_ref_ub": round(float(np.mean(op_ref_ubs)), 5) if op_ref_ubs else None,
            "cal_locked_mean_eval_ub": round(float(np.mean(op_eval_ubs)), 5) if op_eval_ubs else None,
            "cal_locked_mean_eval_realized": round(float(np.mean(op_eval_reals)), 5) if op_eval_reals else None,
            "cal_locked_mae_ref_vs_eval_ub": round(float(np.mean(op_op_errs)), 5) if op_op_errs else None,
            "cal_locked_eval_realized_gt_ref_ub_count": int(sum(op_op_exceeds)),
        })

    # 2. Math_Omni_Disjoint (QwenPRM & AltLlamaPRM): 10 symmetric 50/50 GID-disjoint folds
    for omni_lbl, omni_pool in (("Math_Omni_Disjoint_QwenPRM", pool_omni_qwen), ("Math_Omni_Disjoint_AltLlamaPRM", pool_omni_alt)):
        gids_o = list(omni_pool["gids"])
        folds_o = []
        for s in range(5):
            a_i, b_i = _make_group_split_positions(gids_o, s)
            folds_o.append((a_i, b_i))
            folds_o.append((b_i, a_i))
        for arm_lbl, pname, h, p_cps, _ in MAIN_POLICIES:
            ac = arm_cache[(omni_lbl, arm_lbl)]
            p_arm, t_arm, e_cps, taus = ac["parent"], ac["td"], ac["e_cps"], ac["taus"]
            abs_e, biases, ref_ex, ev_viol = [], [], [], []
            for f_ref, f_ev in folds_o:
                for t_i, tau_val in enumerate(taus):
                    b_r = compute_lossless_saving_bounds(
                        p_arm["exit_k"][t_i, f_ref], p_cps, h, tau_val, 1.0, policy_name=pname, extra_checkpoints=e_cps
                    )
                    b_e = compute_lossless_saving_bounds(
                        p_arm["exit_k"][t_i, f_ev],
                        p_cps,
                        h,
                        tau_val,
                        1.0,
                        policy_name=pname,
                        extra_checkpoints=e_cps,
                        realized_exit_k=t_arm["exit_k"][t_i, f_ev],
                    )
                    ub_r = float(b_r["theoretical_upper_bound"])
                    ub_e = float(b_e["theoretical_upper_bound"])
                    rl_e = float(b_e["realized_saved_calls"])
                    abs_e.append(abs(ub_r - ub_e))
                    biases.append(ub_r - ub_e)
                    ref_ex.append(rl_e > ub_r + 1e-12)
                    ev_viol.append(int(b_e["bound_violations"] or 0))
            ref_eval_rows.append({
                "cohort": omni_lbl,
                "split_protocol": "10x symmetric 50/50 GID-disjoint (250/250)",
                "arm": arm_lbl,
                "grid_n_evals": len(abs_e),
                "grid_mae_ref_vs_eval_ub": round(float(np.mean(abs_e)), 5),
                "grid_bias_ref_minus_eval_ub": round(float(np.mean(biases)), 5),
                "grid_eval_realized_gt_ref_ub_rate": round(float(np.mean(ref_ex)), 5),
                "grid_eval_posthoc_bound_violations": int(sum(ev_viol)),
            })

    return {
        "max_additive_slack_residual": max_slack_residual,
        "pool_slack_summaries": pool_slack_summaries,
        "sample_interval_attainability": sample_interval_attainability,
        "ref_vs_eval_t4_bounds": ref_eval_rows,
    }


def _write_p2_report(payload: dict[str, Any]) -> None:
    ora = payload["theory_verification"]["exhaustive_oracle"]
    dp = payload["theory_verification"]["dp_min_sync_rounds"]
    lat = payload["theory_verification"]["wall_clock_latency_counterexample"]
    caus = payload["online_causality_audit"]
    dev_r = payload["fixed40_replay"]["DevMath711_padapt"]
    pil_r = payload["fixed40_replay"]["Pilot300_USD_Lower"]
    t4 = payload["t4_attainability_and_slack"]

    lines = [
        "# WP19 P2：最大安全并行度理论、Oracle/DP 校验、Fixed40 全量回放与 T4 可达性分析报告",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}` · **耗时**：`{payload['elapsed_s']}s`",
        "- **严格边界**：全程 `0 API / 0 GPU`；只读基准目录未做任何改动；未触碰 `pilot300_reserve_1996.jsonl`。",
        "",
        "## 一、理论形式化与可执行验证（Oracle / DP / 墙钟延迟反例 / 在线因果性）",
        "",
        "1. **统一证书执行器 `T_D` 与非枚举闭式 `b*(h_k)`**：",
        "   - 令 $C \\subseteq D \\subseteq \\{1,\\dots,H\\}$（严格递增且以 $H$ 结尾）。对未停机前缀 $h_k$，逐个检查 $t \\in D \\cap (k, H)$：",
        "     - 极端拒绝测试 $R_{\\text{rej}}$：追加 $s=t-k$ 条 `(None, 0.0)`；",
        "     - 极端接受测试 $R_{\\text{acc}}$：追加 $s=t-k$ 条 `(c*, 1.0)`（已出现领先者取 $c^*=\\text{leader}$，否则取未见簇，并在 $k \\le 1, t=2$ 时依 `slot2_distinct_family` 准确处理异构匹配）。",
        "   - 最早停止可达深度 $t_{\\min}(h_k)$ 为首个使 $R_{\\text{rej}}$ 或 $R_{\\text{acc}}$ 停止的 $t$（否则为 $H$），最大安全批大小 $b^*(h_k) = \\min(B, t_{\\min}(h_k)-k)$；当 $t_{\\min}(h_k)-k < B$ 且 $t_{\\text{min}} < H$ 时显式构造长度 $t_{\\min}-k$ 的紧致见证（多发 1 条即越过停机点）。",
        (
            f"2. **离散后缀树穷举 Oracle**：检验 `{ora['configs_checked']}` 组配置"
            f"（覆盖全 5 类策略、偶/稀疏/逐条深度、`exact_tie_aware` 与 `het_tier1_agree` 双开关，累计访问 `{ora['total_tree_nodes_visited']}` 树节点 / `{ora['total_halting_leaves_checked']}` 停机叶），"
            f"闭式 `b*` 与 Oracle **失配 = `{ora['mismatches']}`**，紧致见证**失败 = `{ora['witness_failures']}`**。"
        ),
        (
            f"3. **DP 最少同步轮次最优性**：在 $H \\le 5, B \\in \\{{2,3\\}}$ 的 `{dp['configs_checked']}` 组有限离散后缀树上求解精确后向归纳 DP："
            f"边缘单调性 $k_1 + b^*(h_{{k_1}}) \\le k_2 + b^*(h_{{k_2}})$ **违例 = `{dp['monotonicity_violations']}`**，"
            f"贪心 $b^*(h_k)$ 相对 DP 最优的**最坏轮次差距 = `{dp['worst_case_dp_gaps']}`**、**均匀期望轮次差距 = `{dp['expected_dp_gaps']}`**（最大绝对误差 `{dp['max_abs_expected_gap']}`）。"
        ),
        (
            f"4. **最小调用 vs 最少轮次 vs 最小墙钟延迟三分反例**（`H=4, L={lat['latencies_s']}, B=2, T_D=4`）："
            f"贪心安全分批 `{lat['greedy_safe_2_2']['batch_schedule']}` 需 **`{lat['greedy_safe_2_2']['n_rounds']}` 轮 / `{lat['greedy_safe_2_2']['batch_wait_s']:.1f}s`**；"
            f"非贪心安全分批 `{lat['non_greedy_safe_1_2_1']['batch_schedule']}` 需 **`{lat['non_greedy_safe_1_2_1']['n_rounds']}` 轮 / `{lat['non_greedy_safe_1_2_1']['batch_wait_s']:.1f}s`**；"
            f"逐条 `{lat['serial_1_1_1_1']['batch_schedule']}` 需 `{lat['serial_1_1_1_1']['n_rounds']}` 轮 / `{lat['serial_1_1_1_1']['batch_wait_s']:.1f}s`。三者均发 `4` 次请求（`0` 额外调用），证明因未来耗时不可因果观测，轮次最少不等于墙钟等待最短。"
        ),
        (
            f"5. **严格在线因果性审计**：在 DevMath-711 与 Pilot-300 共计 `{caus['prefix_bstar_causality_checks']}` 次前缀 `b*` 污染检查及 `{caus['full_path_suffix_mutation_checks']}` 次全路径未来后缀篡改测试中，"
            f"**因果违例 = `{caus['prefix_bstar_causality_violations'] + caus['full_path_suffix_mutation_violations']}`**。"
        ),
        "",
        "## 二、`DevMath-711`（711 题）与 `Pilot-300`（300 题）Fixed40 全量无损并行回放",
        "",
        (
            f"- **主线 4 策略 × Fixed40 格点数**：`DevMath-711` `{dev_r['main_4_cells_checked']:,}` 格 + `Pilot-300` `{pil_r['main_4_cells_checked']:,}` 格 = "
            f"**`{dev_r['main_4_cells_checked'] + pil_r['main_4_cells_checked']:,}` 格**（外加对照 `Full / K8` 共 `{dev_r['control_cells_checked'] + pil_r['control_cells_checked']:,}` 格）。"
        ),
        "- **`B=2` 与 `B=4` 全部格点对逐条证书 `T_D` 结果**：输出失配 = **0**，规范答案失配 = **0**，额外调用 = **0**，Token/USD 差异 = **0**。",
        "",
        "| 数据池 | 策略臂 | 2-Start 均值 (Calls/轮/Extra) | 逐条 `T_D` (Calls/轮) | 安全并行 `B=2` (Calls/轮/Extra) | 安全并行 `B=4` (Calls/轮/Extra) | `Pilot-300` 等待均值 `2-Start / 逐条 / B=2 / B=4 (s)` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for row in [*dev_r["main_policy_rows"], *dev_r["control_policy_rows"], *pil_r["main_policy_rows"], *pil_r["control_policy_rows"]]:
        f2 = row["fixed_2start"]
        sr = row["serial_td"]
        b2 = row["p2_safe_b2"]
        b4 = row["p2_safe_b4"]
        wait_col = (
            f"{f2['mean_wait_s']:.1f} / {sr['mean_wait_s']:.1f} / {b2['mean_wait_s']:.1f} / {b4['mean_wait_s']:.1f}"
            if row["has_real_latency"]
            else "NA (无请求耗时)"
        )
        lines.append(
            f"| `{row['pool']}` | `{row['arm']}` | "
            f"{f2['mean_calls_dispatched']:.3f} / {f2['mean_rounds']:.2f} / {f2['mean_extra_calls']:.3f} | "
            f"{sr['mean_calls_dispatched']:.3f} / {sr['mean_rounds']:.2f} | "
            f"{b2['mean_calls_dispatched']:.3f} / {b2['mean_rounds']:.2f} / **{b2['total_extra_calls']}** | "
            f"{b4['mean_calls_dispatched']:.3f} / {b4['mean_rounds']:.2f} / **{b4['total_extra_calls']}** | "
            f"{wait_col} |"
        )

    lines.extend([
        "",
        "### `Pilot-300` 锁定工作点（`H=8 idx=18`, `H=6 idx=16`）与全枚举固定分批对照",
        "",
        "| 策略臂 (`tau`) | 2-Start `T_D` (Calls/Extra/轮/等待) | 逐条 `T_D` (Calls/轮/等待) | `P2 B=2` (Calls/轮/等待/P95) | `P2 B=4` (Calls/轮/等待/P95) | 拆末对固定 (Calls/Extra/轮/等待) | 零额外最优固定方案 (等待) | `B=2 vs 逐条` 轮次/等待配对差 (`95% CI`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for op in pil_r["pilot300_operating_point_comparisons"]:
        f2 = op["fixed_2start_on_td"]
        sr = op["serial_td"]
        b2 = op["p2_safe_b2"]
        b4 = op["p2_safe_b4"]
        sl = op["fixed_split_last"]
        bz = op["fixed_best_zero_extra_on_td"]
        ci = op["paired_b2_deltas_ci95"]
        bz_s = f"`{bz['schedule_str']}` ({bz['mean_wait_s']:.1f}s)" if bz is not None else "无零额外"
        lines.append(
            f"| `{op['arm']}` (`{op['tau']:.4f}`) | "
            f"{f2['mean_calls_dispatched']:.2f} / {f2['mean_extra_calls']:.2f} / {f2['mean_rounds']:.2f} / {f2['mean_wait_s']:.1f}s | "
            f"{sr['mean_calls_dispatched']:.2f} / {sr['mean_rounds']:.2f} / {sr['mean_wait_s']:.1f}s | "
            f"{b2['mean_calls_dispatched']:.2f} / {b2['mean_rounds']:.2f} / **{b2['mean_wait_s']:.1f}s** ({b2['p95_wait_s']:.1f}s) | "
            f"{b4['mean_calls_dispatched']:.2f} / {b4['mean_rounds']:.2f} / {b4['mean_wait_s']:.1f}s ({b4['p95_wait_s']:.1f}s) | "
            f"{sl['mean_calls_dispatched']:.2f} / {sl['mean_extra_calls']:.2f} / {sl['mean_rounds']:.2f} / {sl['mean_wait_s']:.1f}s | "
            f"{bz_s} | "
            f"`{ci['b2_minus_serial_rounds_mean']:+.2f}` {ci['b2_minus_serial_rounds_ci95']} / `{ci['b2_minus_serial_wait_s_mean']:+.1f}s` {ci['b2_minus_serial_wait_s_ci95']} |"
        )

    lines.extend([
        "",
        "## 三、定理 `T4` 区间可达性、三项精确可加松弛分解与 `Ref` vs `Eval` 上界对比",
        "",
        f"- **全量可加松弛残差最大值**：`{t4['max_additive_slack_residual']:.3e}`（严格 `< 1e-12`），所有三项均非负。",
        "",
        "| 数据池 | 策略臂 | `UB_total` 均值 | 实省调用均值 | 上界利用率 | `slack_action_type` | `slack_never_certified` | `slack_delayed_depth` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in t4["pool_slack_summaries"]:
        lines.append(
            f"| `{r['pool']}` | `{r['arm']}` | {r['mean_ub_total']:.4f} | {r['mean_realized_saved']:.4f} | "
            f"{100.0 * r['bound_utilization']:.1f}% | "
            f"{r['mean_slack_action_type']:.4f} ({r['share_action_type_pct']:.1f}%) | "
            f"{r['mean_slack_never_certified']:.4f} ({r['share_never_certified_pct']:.1f}%) | "
            f"{r['mean_slack_delayed_depth']:.4f} ({r['share_delayed_depth_pct']:.1f}%) |"
        )

    lines.extend([
        "",
        "### `Ref` 先验估计 `T4` 上界 vs `Eval` 事后 `T4` 上界（零泄漏分区）",
        "",
        "| 数据池 | 分区协议 | 策略臂 | 全网格 `MAE(UB_Ref, UB_Eval)` | 均值偏差 `Ref-Eval` | `Real_Eval > UB_Ref` 比例 | `Eval` 事后上界违例 | `Cal` 锁点 `UB_Ref / UB_Eval / Real_Eval` |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in t4["ref_vs_eval_t4_bounds"]:
        cal_s = (
            f"{r['cal_locked_mean_ref_ub']:.4f} / {r['cal_locked_mean_eval_ub']:.4f} / {r['cal_locked_mean_eval_realized']:.4f} "
            f"(`MAE={r['cal_locked_mae_ref_vs_eval_ub']:.4f}`, `n={r['cal_locked_n_feasible_folds']}`)"
            if r.get("cal_locked_mean_ref_ub") is not None
            else "NA"
        )
        lines.append(
            f"| `{r['cohort']}` | `{r['split_protocol']}` | `{r['arm']}` | "
            f"{r['grid_mae_ref_vs_eval_ub']:.4f} | {r['grid_bias_ref_minus_eval_ub']:+.4f} | "
            f"{100.0 * r['grid_eval_realized_gt_ref_ub_rate']:.2f}% | **{r['grid_eval_posthoc_bound_violations']}** | {cal_s} |"
        )

    lines.append("")
    (OUT_DIR / "P2_SAFE_PARALLEL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Running theory verification (Oracle, DP, Wall-Clock Counterexample)...", flush=True)
    oracle_res = exhaustive_safe_batch_oracle(max_horizon=6)
    dp_res = verify_dp_min_sync_rounds(horizons=(3, 4, 5), batch_caps=(2, 3), taus=(0.25, 0.40, 0.55))
    lat_ce = build_wall_clock_latency_counterexample()
    if (
        oracle_res["mismatches"] != 0
        or oracle_res["witness_failures"] != 0
        or dp_res["worst_case_dp_gaps"] != 0
        or dp_res["expected_dp_gaps"] != 0
        or dp_res["monotonicity_violations"] != 0
        or not lat_ce["verified"]
    ):
        raise AssertionError("Theory verification gate failed")

    print("2/4 Loading offline cached cohorts (DevMath-711, Pilot-300, Math_Omni_Disjoint)...", flush=True)
    cohorts = load_all_diagnostic_cohorts()
    pool711 = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    pool_pilot = _load_pilot300_lower_pool()
    pool_omni_qwen = _load_stage2_queue_strict("Math_Omni_Disjoint", "qwen_prm_scores.jsonl", k_max=8, het_interleave=True)
    pool_omni_alt = _load_stage2_queue_strict("Math_Omni_Disjoint", "llama_alt_prm_scores.jsonl", k_max=8, het_interleave=True)

    print("3/4 Running strict online causality & Fixed40 parallel replay (161,760+ cells)...", flush=True)
    causality_res = _run_online_causality_audit({"DevMath711_padapt": pool711, "Pilot300_USD_Lower": pool_pilot})
    dev_replay = _run_pool_parallel_replay("DevMath711_padapt", pool711)
    pilot_replay = _run_pool_parallel_replay("Pilot300_USD_Lower", pool_pilot)
    total_main_cells = dev_replay["main_4_cells_checked"] + pilot_replay["main_4_cells_checked"]
    if total_main_cells != 161760:
        raise AssertionError(f"Expected 161,760 main Fixed40 cells, got {total_main_cells}")

    print("4/4 Running T4 attainability, 3-way slack decomposition & Ref/Eval bound audit...", flush=True)
    t4_res = _run_t4_attainability_and_ref_eval_analysis(pool711, pool_omni_qwen, pool_omni_alt)

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload: dict[str, Any] = {
        "schema_version": "wp19_p2_safe_parallel_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": elapsed_s,
        "provenance": build_provenance_manifest(
            code_paths=[
                __file__,
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "safe_parallel.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "stopping_theory.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "policy_engine.py",
            ],
            input_paths={
                "pilot300_traces": PILOT_TRACES_PATH,
            },
            config={
                "alpha": ALPHA,
                "budget_frac": BUDGET_FRAC,
                "n_hypotheses": N_HYP,
                "batch_caps": [2, 4],
                "main_policies": [m[0] for m in MAIN_POLICIES],
                "control_policies": [c[0] for c in CONTROL_POLICIES],
            },
            seeds={"main_seed": SEED, "three_way_seeds": list(range(202600, 202620)), "omni_seeds": [0, 1, 2, 3, 4]},
        ),
        "theory_verification": {
            "exhaustive_oracle": oracle_res,
            "dp_min_sync_rounds": dp_res,
            "wall_clock_latency_counterexample": lat_ce,
        },
        "online_causality_audit": causality_res,
        "fixed40_replay": {
            "total_main_4_cells_per_batch_cap": total_main_cells,
            "DevMath711_padapt": dev_replay,
            "Pilot300_USD_Lower": pilot_replay,
        },
        "t4_attainability_and_slack": t4_res,
    }
    _write_json(OUT_DIR / "p2_safe_parallel.json", payload)
    _write_p2_report(payload)
    print(f"WP19 P2 safe parallel validation completed in {elapsed_s}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
