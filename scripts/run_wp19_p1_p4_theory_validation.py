"""WP19 P1-P4: Cross-Policy / Cross-Scorer Arbitrary-Schedule Stopping, T4 Bounds & Ex-Ante Feasibility Validation.

Strictly offline (0 API / 0 GPU) and strictly read-only on:
  - ``results/track2-frozen200/``
  - ``results/pact_wp18/pilot300/``
  - ``results/pact_wp17/``

Outputs under ``results/pact_wp19/p1_p4_theory_validation/``:
  - ``p1_p4_validation.json``
  - ``WP19_P1_P4_THEORY_VALIDATION_REPORT.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    LTT_DELTA,
    assemble_trace_paths,
    build_fixed40_grid,
    compute_missing_retry_bounds,
    evaluate_policy_grid_p0,
    load_raw_score_rows,
    precompute_prefix_grid_states,
)
from ricl_experiment.pact.certification import build_provenance_manifest
from ricl_experiment.pact.feasibility_model import (
    fit_feasibility_predictor,
    predict_arm_feasibility_ex_ante,
    predict_b_star_holdout_probability,
    predict_lossless_feasibility_shift,
)
from ricl_experiment.pact.phase_diagram import compute_min_feasible_budget_point
from ricl_experiment.pact.power_gate import precompute_max_allowed_errors, vectorized_select_ltt_arm
from ricl_experiment.pact.stopping_theory import (
    compute_lossless_saving_bounds,
    evaluate_lossless_certificate_schedule_p0,
    evaluate_lossless_odd_certificate_general_p0,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_18_0_grading_audit import (
    _build_graded_seq,
    _grade_seq_traces,
    _load_full_ref_map,
)
from scripts.run_wp18_18_1_mainline_offline import _make_group_split_positions
from scripts.run_wp18_issue85_p0_audit import (
    _build_devmath_prob_and_trace_rows,
    _load_pilot300_bundle,
    _write_json,
)
from scripts.run_wp18_issue85_p1_dev import load_devmath711_strict
from scripts.run_wp18_pilot300_eval import TRACES_PATH as PILOT_TRACES_PATH
from scripts.run_wp19_e8_historical_check import _load_stage2_queue_strict
from scripts.wp17_common import load_all_diagnostic_cohorts, load_jsonl

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "p1_p4_theory_validation"
E3_NPZ_PATH = REPO_ROOT / "results" / "pact_wp19" / "e3_learn_nofeatures" / "e3_oof_frozen_arms.npz"
E5_JSON_PATH = REPO_ROOT / "results" / "pact_wp19" / "e5_phase_diagram" / "e5_phase_diagram.json"
PAIRED_571_COHORTS: tuple[str, ...] = (
    "Hard-201",
    "fresh2025",
    "BlindDeepMath-100",
    "Blind2026-90",
    "P1_Blind120",
)


def _load_pilot300_lower_pool() -> dict[str, Any]:
    p3_lock, p3_bun, p3_ref, _, p3_maps = _load_pilot300_bundle()
    raw_p3_traces = load_jsonl(PILOT_TRACES_PATH)
    s2b_map = p3_maps["s2b"]
    meta_map = p3_maps["meta"]
    prm_lat_map = {
        tk: float(s2b_map[tk]["latency_ms"])
        for tk, mrow in meta_map.items()
        if (not mrow.get("skip_prm")) and tk in s2b_map
    }
    prm_trunc_map = {tk: bool(row.get("token_truncated")) for tk, row in s2b_map.items()}
    bounds = compute_missing_retry_bounds(
        raw_p3_traces,
        p3_lock["cost_table_usd"],
        prm_lat_map,
        lambda tr: "GLM-5.3-Flash" if tr.get("side") == "glm53" else "MiniMax-M3.1-Flash",
        prm_trunc_map=prm_trunc_map,
    )
    cmap = bounds["cost_maps"]["recorded_lower"]
    paths, scores, refs = [], [], []
    for pid, seq in zip(p3_bun.pids, p3_bun.paths, strict=True):
        ref = p3_ref.get(str(pid))
        hits, _, _ = _grade_seq_traces(str(pid), seq, ref, angle_mode="strict", needs_audit_policy="keep_orig")
        gseq = _build_graded_seq(seq, hits)
        paths.append(gseq)
        scores.append([float(t["ep1_prob"]) for t in gseq])
        refs.append(ref)
    return {
        "pids": list(p3_bun.pids),
        "gids": list(p3_bun.gids),
        "paths": paths,
        "scores": scores,
        "refs": refs,
        "trace_cost_fn": lambda tr, cm=cmap: float(cm[str(tr["trace_key"])]),
        "cost_key": "cost",
    }


def _load_ds_glm_frozen200(cohorts: Mapping[str, Any]) -> dict[str, Any]:
    ds = cohorts["DS_GLM_frozen200"]
    p_rows, t_rows = _build_devmath_prob_and_trace_rows("DS_GLM_frozen200", ds)
    raw_rows = [{"trace_key": str(k), "ep1_prob": v} for k, v in ds["wmaps"]["p_adapt"].items()]
    raw_s_map, skip_k, pre_v = load_raw_score_rows(raw_rows)
    bun = assemble_trace_paths(
        p_rows,
        t_rows,
        raw_s_map,
        k_max=8,
        mode="strict",
        het_interleave=True,
        allow_extra_score_keys=True,
        pre_violations=pre_v,
        skipped_score_keys=skip_k,
    )
    ref_map = _load_full_ref_map("frozen200")
    paths, scores, refs = [], [], []
    for pid, seq in zip(bun.pids, bun.paths, strict=True):
        ref = seq[0].get("reference_answer") or ref_map.get(str(pid))
        hits, _, _ = _grade_seq_traces(str(pid), seq, ref, angle_mode="strict", needs_audit_policy="keep_orig")
        gseq = _build_graded_seq(seq, hits)
        paths.append(gseq)
        scores.append([float(t["ep1_prob"]) for t in gseq])
        refs.append(ref)
    return {
        "pids": list(bun.pids),
        "gids": list(bun.gids),
        "paths": paths,
        "scores": scores,
        "refs": refs,
        "trace_cost_fn": None,
        "cost_key": "tok",
    }


def _full_k8_cost_vec(paths: Sequence[Sequence[Mapping[str, Any]]], trace_cost_fn: Callable[[Mapping[str, Any]], float] | None) -> np.ndarray:
    if trace_cost_fn is not None:
        return np.asarray([sum(float(trace_cost_fn(t)) for t in seq[:8]) for seq in paths], dtype=np.float64)
    return np.asarray([sum(float(t.get("total_tokens", 0)) for t in seq[:8]) for seq in paths], dtype=np.float64)


def _empirical_bootstrap_feas(
    arm: Mapping[str, Any],
    k8_vec: np.ndarray,
    pool_idx: np.ndarray,
    *,
    n_cal: int,
    alpha: float,
    budget_frac: float | None,
    n_hypotheses: int,
    cost_key: str = "tok",
    n_reps: int = 500,
    seed: int = 20261215,
) -> float:
    """Measure empirical LTT feasibility rate across ``n_reps`` draws of size ``n_cal`` from ``pool_idx``."""
    acc = np.asarray(arm["acc"], dtype=bool)[:, pool_idx]
    y = acc & np.asarray(arm["corr"], dtype=bool)[:, pool_idx]
    cost = np.asarray(arm[cost_key], dtype=np.float64)[:, pool_idx]
    k8 = np.asarray(k8_vec[pool_idx], dtype=np.float64)
    n_pool = len(pool_idx)
    lut = precompute_max_allowed_errors(n_cal, alpha, n_hypotheses, delta=LTT_DELTA)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_pool, size=(n_reps, n_cal), dtype=np.int64)
    row_off = np.arange(n_reps, dtype=np.int64)[:, None] * n_pool
    cm = np.bincount((draws + row_off).ravel(), minlength=n_reps * n_pool).reshape(n_reps, n_pool).astype(np.float64)

    feas, _ = vectorized_select_ltt_arm(
        np.rint(cm @ acc.T).astype(np.int32),
        np.rint(cm @ y.T).astype(np.int32),
        (cm @ cost.T) / float(n_cal),
        np.mean(k8[draws], axis=1),
        lut,
        budget_frac,
    )
    return float(np.mean(feas))


def _summarize_pred_errors(rows: Sequence[Mapping[str, Any]], *, pred_key: str = "pred_pct", obs_key: str = "obs_pct") -> dict[str, Any]:
    if not rows:
        return {"n_points": 0, "mae_pp": None, "rmse_pp": None, "pearson_r": None, "spearman_rho": None}
    preds = np.asarray([float(r[pred_key]) for r in rows], dtype=np.float64)
    obs = np.asarray([float(r[obs_key]) for r in rows], dtype=np.float64)
    diff = preds - obs
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    pr = float(pearsonr(preds, obs).statistic) if np.std(preds) > 1e-12 and np.std(obs) > 1e-12 else None
    sr = float(spearmanr(preds, obs).statistic) if np.std(preds) > 1e-12 and np.std(obs) > 1e-12 else None
    return {
        "n_points": len(rows),
        "mae_pp": round(mae, 2),
        "rmse_pp": round(rmse, 2),
        "pearson_r": round(pr, 4) if pr is not None and np.isfinite(pr) else None,
        "spearman_rho": round(sr, 4) if sr is not None and np.isfinite(sr) else None,
    }


def _build_standard_arms(
    pool: Mapping[str, Any],
    *,
    scores_override: Sequence[Sequence[float]] | None = None,
) -> dict[str, dict[str, Any]]:
    paths = pool["paths"]
    scores = scores_override if scores_override is not None else pool["scores"]
    pids = pool["pids"]
    refs = pool["refs"]
    cfn = pool.get("trace_cost_fn")
    taus8 = build_fixed40_grid(8, 1.0)
    taus6 = build_fixed40_grid(6, 1.0)
    ckw = {
        "cluster_mode": "v2_online",
        "angle_mode": "strict",
        "pids": pids,
        "refs": refs,
        "needs_audit_policy": "keep_orig",
        "trace_cost_fn": cfn,
    }
    pre8 = precompute_prefix_grid_states(paths, scores, (2, 4, 6, 8), 8, cluster_mode="v2_online", angle_mode="strict", trace_cost_fn=cfn)
    pre6 = precompute_prefix_grid_states(paths, scores, (2, 4, 6), 6, cluster_mode="v2_online", angle_mode="strict", trace_cost_fn=cfn)

    arm_p = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus8, "P", precomputed=pre8, **ckw)
    arm_s = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus8, "S", precomputed=pre8, **ckw)
    arm_k2 = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus8, "K2_then_Exact_Stop", precomputed=pre8, **ckw)
    arm_k6 = evaluate_policy_grid_p0(paths, scores, (2, 4, 6), 6, taus6, "Exact_Stop", precomputed=pre6, **ckw)
    return {
        "P": arm_p,
        "Odd8": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus8, parent_policy_name="P", horizon=8, even_checkpoints=(2, 4, 6, 8),
            odd_checkpoints=(3, 5, 7), base_parent_arm=arm_p, arm_label="Odd8", **ckw
        ),
        "Stable": arm_s,
        "S_Odd8": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus8, parent_policy_name="S", horizon=8, even_checkpoints=(2, 4, 6, 8),
            odd_checkpoints=(3, 5, 7), base_parent_arm=arm_s, arm_label="S_Odd8", **ckw
        ),
        "K2_then_Exact8": arm_k2,
        "K2_then_Exact8_Odd": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus8, parent_policy_name="K2_then_Exact_Stop", horizon=8, even_checkpoints=(2, 4, 6, 8),
            odd_checkpoints=(3, 5, 7), base_parent_arm=arm_k2, arm_label="K2_then_Exact8_Odd", **ckw
        ),
        "K6": arm_k6,
        "K6_Odd": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus6, parent_policy_name="Exact_Stop", horizon=6, even_checkpoints=(2, 4, 6),
            odd_checkpoints=(3, 5), base_parent_arm=arm_k6, arm_label="K6_Odd", **ckw
        ),
    }


def _run_p1_and_p2_validation(cohort_pools: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run P1 generalized sparse-schedule validation & P2 (T4) saving bound audit."""
    sched_specs: list[tuple[str, int, tuple[int, ...], tuple[int, ...], tuple[str, ...]]] = [
        ("Sched_248", 8, (2, 4, 8), (3, 5, 6, 7), ("S", "P", "Exact_Stop", "K2_then_Exact_Stop")),
        ("Sched_268", 8, (2, 6, 8), (3, 4, 5, 7), ("S", "P", "Exact_Stop", "K2_then_Exact_Stop")),
        ("Sched_245", 5, (2, 4, 5), (3,), ("S", "P", "Exact_Stop", "K2_then_Exact_Stop")),
        ("Sched_2468", 8, (2, 4, 6, 8), (3, 5, 7), ("S", "P", "Exact_Stop", "K2_then_Exact_Stop")),
        ("Sched_24_H4", 4, (2, 4), (3,), ("Exact_Stop",)),
        ("Sched_246_H6", 6, (2, 4, 6), (3, 5), ("Exact_Stop", "K2_then_Exact_Stop")),
        ("Sched_Full8", 8, (8,), (3, 5, 7), ("Full",)),
    ]

    p1_main_rows: list[dict[str, Any]] = []
    p1_all_rows: list[dict[str, Any]] = []
    p2_rows: list[dict[str, Any]] = []
    tau_ub_all: list[float] = []
    tau_real_all: list[float] = []

    main_schedules = frozenset(("Sched_248", "Sched_268", "Sched_245", "Sched_2468"))
    total_cross_v = 0
    total_bound_v = 0

    for cname, pool in cohort_pools.items():
        paths = pool["paths"]
        scores = pool["scores"]
        pids = pool["pids"]
        refs = pool["refs"]
        cfn = pool.get("trace_cost_fn")
        ckey = pool.get("cost_key", "tok")
        ckw = {
            "cluster_mode": "v2_online",
            "angle_mode": "strict",
            "pids": pids,
            "refs": refs,
            "needs_audit_policy": "keep_orig",
            "trace_cost_fn": cfn,
        }

        for s_lbl, h, p_cps, e_cps, pnames in sched_specs:
            taus = build_fixed40_grid(h, 1.0)
            sub_paths = [seq[:h] for seq in paths]
            sub_scores = [sc[:h] for sc in scores]
            pre_p = precompute_prefix_grid_states(
                sub_paths, sub_scores, p_cps, h, cluster_mode="v2_online", angle_mode="strict", trace_cost_fn=cfn
            )
            for pname in pnames:
                base = evaluate_policy_grid_p0(
                    sub_paths, sub_scores, p_cps, h, taus, pname, het_tier1_agree=True, precomputed=pre_p, **ckw
                )
                sched = evaluate_lossless_certificate_schedule_p0(
                    sub_paths,
                    sub_scores,
                    taus,
                    parent_policy_name=pname,
                    horizon=h,
                    parent_checkpoints=p_cps,
                    extra_checkpoints=e_cps,
                    het_tier1_agree=True,
                    base_parent_arm=base,
                    arm_label=f"{pname}_{s_lbl}",
                    **ckw,
                )
                integ = sched["integrity"]
                if ckey == "cost" and "cost" in base and "cost" in sched:
                    saved_unit = float(np.mean(base["cost"] - sched["cost"]))
                else:
                    saved_unit = float(integ["mean_saved_tok_per_pair"])

                is_main_sched = s_lbl in main_schedules
                row_rec = {
                    "cohort": cname,
                    "schedule": s_lbl,
                    "schedule_group": "main_4_schedules" if is_main_sched else "extra_control_schedules",
                    "is_main_schedule": is_main_sched,
                    "policy": pname,
                    "horizon": h,
                    "parent_checkpoints": list(p_cps),
                    "extra_checkpoints": list(e_cps),
                    "arm_threshold_pairs": int(integ["arm_threshold_pairs"]),
                    "output_mismatches": int(integ["output_mismatches"]),
                    "certified_exits": int(integ["certified_exits"]),
                    "mean_saved_calls_per_pair": float(integ["mean_saved_calls_per_pair"]),
                    "mean_saved_cost_per_pair": round(saved_unit, 6 if ckey == "cost" else 2),
                    "cost_unit": ckey,
                    "problem_union_saved_frac": float(integ["problem_union_saved_frac"]),
                }
                p1_all_rows.append(row_rec)
                if is_main_sched:
                    p1_main_rows.append(row_rec)

                # T4 Bound audit across every threshold
                ubs = []
                reals = []
                cross_v = 0
                bound_v = 0
                for t_i, tau_val in enumerate(taus):
                    b = compute_lossless_saving_bounds(
                        base["exit_k"][t_i],
                        p_cps,
                        h,
                        tau_val,
                        1.0,
                        policy_name=pname,
                        extra_checkpoints=e_cps,
                        het_tier1_agree=True,
                        realized_exit_k=sched["exit_k"][t_i],
                    )
                    cross_v += int(b["cross_interval_violations"] or 0)
                    bound_v += int(b["bound_violations"] or 0)
                    ubs.append(float(b["theoretical_upper_bound"]))
                    reals.append(float(b["realized_saved_calls"] or 0.0))
                if cross_v > 0 or bound_v > 0:
                    raise AssertionError(
                        f"T4 bound violation on {cname}/{s_lbl}/{pname}: cross={cross_v}, bound={bound_v}"
                    )
                total_cross_v += cross_v
                total_bound_v += bound_v

                mean_ub = float(np.mean(ubs))
                mean_rl = float(np.mean(reals))
                util = float(mean_rl / mean_ub) if mean_ub > 0.0 else 0.0
                tau_ub_all.extend(ubs)
                tau_real_all.extend(reals)

                p2_rows.append(
                    {
                        "cohort": cname,
                        "schedule": s_lbl,
                        "policy": pname,
                        "horizon": h,
                        "mean_theoretical_upper_bound": round(mean_ub, 5),
                        "mean_realized_saved_calls": round(mean_rl, 5),
                        "bound_utilization": round(util, 4),
                        "cross_interval_violations": cross_v,
                        "bound_violations": bound_v,
                    }
                )

    tau_rho = float(spearmanr(tau_ub_all, tau_real_all).statistic)
    tau_r = float(pearsonr(tau_ub_all, tau_real_all).statistic)
    summary_rho = float(
        spearmanr(
            [r["mean_theoretical_upper_bound"] for r in p2_rows],
            [r["mean_realized_saved_calls"] for r in p2_rows],
        ).statistic
    )

    main_total_configs = len(p1_main_rows)
    main_total_cells = sum(int(r["arm_threshold_pairs"]) for r in p1_main_rows)
    main_total_mismatches = sum(int(r["output_mismatches"]) for r in p1_main_rows)
    extra_rows = [r for r in p1_all_rows if not r["is_main_schedule"]]
    extra_total_configs = len(extra_rows)
    extra_total_cells = sum(int(r["arm_threshold_pairs"]) for r in extra_rows)
    all_total_configs = len(p1_all_rows)
    all_total_cells = sum(int(r["arm_threshold_pairs"]) for r in p1_all_rows)
    all_total_mismatches = sum(int(r["output_mismatches"]) for r in p1_all_rows)

    if main_total_configs + extra_total_configs != all_total_configs:
        raise AssertionError("P1 config count reconciliation mismatch")
    if main_total_cells + extra_total_cells != all_total_cells:
        raise AssertionError("P1 cell count reconciliation mismatch")
    if main_total_configs != 80 or main_total_cells != 1652480:
        raise AssertionError(
            f"Unexpected P1 main schedule totals: configs={main_total_configs}, cells={main_total_cells}"
        )
    if all_total_configs != 100 or all_total_cells != 2065600:
        raise AssertionError(
            f"Unexpected P1 all-config totals: configs={all_total_configs}, cells={all_total_cells}"
        )

    p1_out = {
        "main_total_configs": main_total_configs,
        "main_total_cells_checked": main_total_cells,
        "main_total_output_mismatches": main_total_mismatches,
        "extra_control_configs": extra_total_configs,
        "extra_control_cells_checked": extra_total_cells,
        "total_configs": all_total_configs,
        "total_cells_checked": all_total_cells,
        "total_output_mismatches": all_total_mismatches,
        "paired_observation_notes": {
            "devmath571_pzs": "Strict paired subset of DevMath711_padapt sharing identical traces.",
            "math_omni_scorers": "QwenPRM and AltLlamaPRM are paired scorer swaps on the same 500 Math_Omni_Disjoint problems.",
        },
        "rows": p1_main_rows,
        "all_config_rows": p1_all_rows,
    }
    p2_out = {
        "total_configs": len(p2_rows),
        "total_tau_grid_evaluations": len(tau_ub_all),
        "total_cross_interval_violations": total_cross_v,
        "total_bound_violations": total_bound_v,
        "tau_level_spearman_rho": round(tau_rho, 4),
        "tau_level_pearson_r": round(tau_r, 4),
        "config_mean_spearman_rho": round(summary_rho, 4),
        "mean_bound_utilization": round(float(np.mean([r["bound_utilization"] for r in p2_rows if r["mean_theoretical_upper_bound"] > 0])), 4),
        "rows": p2_rows,
    }
    return p1_out, p2_out


def _run_p3_p4_out_of_sample_validation(
    cohorts: Mapping[str, Any],
    pool711: Mapping[str, Any],
    pool571_pzs: Mapping[str, Any],
    pool_omni_qwen: Mapping[str, Any],
    pool_omni_alt: Mapping[str, Any],
    pool_pilot: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate strictly out-of-sample ex-ante feasibility, lossless shift, and B* holdout predictions.

    Uses 5 group-disjoint 50/50 splits (seeds 0..4) evaluated symmetrically in both directions
    (``ref -> test`` and ``test -> ref``, 10 disjoint out-of-sample folds per condition), reporting
    both fold-averaged OOS calibration and individual fold-level OOS error.
    """
    oos_seeds = (0, 1, 2, 3, 4)

    def _sym_folds(gids: Sequence[str]) -> list[tuple[np.ndarray, np.ndarray]]:
        folds: list[tuple[np.ndarray, np.ndarray]] = []
        for s in oos_seeds:
            a_idx, b_idx = _make_group_split_positions(gids, s)
            folds.append((a_idx, b_idx))
            folds.append((b_idx, a_idx))
        return folds

    folds711 = _sym_folds(pool711["gids"])
    arms711 = _build_standard_arms(pool711)
    k8_711 = _full_k8_cost_vec(pool711["paths"], None)
    eval_arms_sweep = ("S_Odd8", "Stable", "P", "Odd8", "K2_then_Exact8_Odd", "K6_Odd")

    preds711_folds: list[dict[str, Any]] = [
        {
            nm: fit_feasibility_predictor(a["acc"][:, f_ref], a["corr"][:, f_ref], a["tok"][:, f_ref], k8_711[f_ref])
            for nm, a in arms711.items()
        }
        for f_ref, _ in folds711
    ]

    fold_level_rows: list[dict[str, Any]] = []

    def _eval_fold_sweep(
        block_name: str,
        regime_label: str,
        arm_name: str,
        arm_obj: Mapping[str, Any],
        k8_vec: np.ndarray,
        folds: Sequence[tuple[np.ndarray, np.ndarray]],
        preds_by_fold: Sequence[Mapping[str, Any]],
        *,
        n_cal: int | None,
        budget_frac: float,
        cost_key: str = "tok",
        seed_base: int,
    ) -> dict[str, Any]:
        p_vals: list[float] = []
        o_vals: list[float] = []
        r_vals: list[float] = []
        b_vals: list[float] = []
        for f_i, ((_, f_test), pred_map) in enumerate(zip(folds, preds_by_fold, strict=True)):
            nc = int(n_cal) if n_cal is not None else len(f_test)
            ex = predict_arm_feasibility_ex_ante(
                pred_map[arm_name], n_cal=nc, alpha=0.15, n_hypotheses=320, budget_frac=budget_frac,
                n_mc_latent=2500, seed=seed_base + f_i,
            )
            obs = _empirical_bootstrap_feas(
                arm_obj, k8_vec, f_test, n_cal=nc, alpha=0.15, budget_frac=budget_frac,
                n_hypotheses=320, cost_key=cost_key, n_reps=350, seed=seed_base + 50 + f_i,
            )
            p_pct = 100.0 * ex["p_joint_feasible"]
            o_pct = 100.0 * obs
            p_vals.append(p_pct)
            o_vals.append(o_pct)
            r_vals.append(100.0 * ex["p_risk_only_feasible"])
            b_vals.append(100.0 * ex["p_budget_only_feasible"])
            fold_level_rows.append(
                {
                    "block": block_name,
                    "regime": regime_label,
                    "arm": arm_name,
                    "fold": f_i,
                    "pred_pct": round(p_pct, 2),
                    "obs_pct": round(o_pct, 2),
                }
            )
        return {
            "block": block_name,
            "regime": regime_label,
            "arm": arm_name,
            "n_cal": int(n_cal) if n_cal is not None else int(np.mean([len(ft) for _, ft in folds])),
            "budget_frac": budget_frac,
            "pred_pct": round(float(np.mean(p_vals)), 2),
            "obs_pct": round(float(np.mean(o_vals)), 2),
            "p_risk_only_pct": round(float(np.mean(r_vals)), 2),
            "p_budget_only_pct": round(float(np.mean(b_vals)), 2),
        }

    # Block A: N_cal = 150..600 sweep
    ncal_rows: list[dict[str, Any]] = []
    for s_idx, n_cal in enumerate((150, 250, 355, 500, 600)):
        for a_idx, nm in enumerate(eval_arms_sweep):
            ncal_rows.append(
                _eval_fold_sweep(
                    "ncal_sweep", f"N_cal={n_cal}", nm, arms711[nm], k8_711, folds711, preds711_folds,
                    n_cal=n_cal, budget_frac=0.65, seed_base=200000 + 1000 * s_idx + 100 * a_idx,
                )
            )

    # Block B: budget_frac = 0.45..0.90 sweep
    budget_rows: list[dict[str, Any]] = []
    for b_idx, bfrac in enumerate((0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)):
        for a_idx, nm in enumerate(eval_arms_sweep):
            budget_rows.append(
                _eval_fold_sweep(
                    "budget_sweep", f"cap={bfrac:.2f}x", nm, arms711[nm], k8_711, folds711, preds711_folds,
                    n_cal=355, budget_frac=bfrac, seed_base=400000 + 1000 * b_idx + 100 * a_idx,
                )
            )

    # Block C: DevMath-571 p_zs & Synthetic Compression/Noise + Lossless Shift
    pool571_padapt = load_devmath711_strict(cohorts, wmap_key="p_adapt", cohort_names=PAIRED_571_COHORTS)
    folds571 = _sym_folds(pool571_pzs["gids"])
    k8_571 = _full_k8_cost_vec(pool571_pzs["paths"], None)

    pzs_rows: list[dict[str, Any]] = []
    shift_rows: list[dict[str, Any]] = []

    def _eval_571_regime(rlabel: str, arms_r: Mapping[str, Mapping[str, Any]], check_arms: tuple[str, ...], seed_base: int) -> None:
        preds_r_folds = [
            {
                nm: fit_feasibility_predictor(arms_r[nm]["acc"][:, f_ref], arms_r[nm]["corr"][:, f_ref], arms_r[nm]["tok"][:, f_ref], k8_571[f_ref])
                for nm in check_arms
            }
            for f_ref, _ in folds571
        ]
        obs_folds_by_arm: dict[str, list[float]] = {nm: [] for nm in check_arms}
        for i_a, nm in enumerate(check_arms):
            row_m = _eval_fold_sweep(
                "pzs_and_perturbations", rlabel, nm, arms_r[nm], k8_571, folds571, preds_r_folds,
                n_cal=None, budget_frac=0.65, seed_base=seed_base + 100 * i_a,
            )
            pzs_rows.append(row_m)
            # Extract per-fold observed from fold_level_rows[-len(folds571):]
            obs_folds_by_arm[nm] = [r["obs_pct"] for r in fold_level_rows[-len(folds571):]]

        if "Stable" in check_arms and "S_Odd8" in check_arms:
            sh_pred_d, sh_obs_d, sh_pb, sh_po = [], [], [], []
            for f_i, ((f_ref, f_test), pred_map) in enumerate(zip(folds571, preds_r_folds, strict=True)):
                nc = len(f_test)
                delta_c = np.mean(arms_r["Stable"]["tok"][:, f_ref] - arms_r["S_Odd8"]["tok"][:, f_ref], axis=1)
                sh = predict_lossless_feasibility_shift(
                    pred_map["Stable"], delta_c, n_cal=nc, alpha=0.15, n_hypotheses=320, budget_frac=0.65,
                    n_mc_latent=2500, seed=seed_base + 500 + f_i,
                )
                sh_pred_d.append(100.0 * sh["delta_p_joint_feasible"])
                sh_pb.append(100.0 * sh["base"]["p_joint_feasible"])
                sh_po.append(100.0 * sh["shifted"]["p_joint_feasible"])
                sh_obs_d.append(obs_folds_by_arm["S_Odd8"][f_i] - obs_folds_by_arm["Stable"][f_i])
            shift_rows.append(
                {
                    "regime": rlabel,
                    "pair": "Stable->S_Odd8",
                    "pred_delta_pp": round(float(np.mean(sh_pred_d)), 2),
                    "obs_delta_pp": round(float(np.mean(sh_obs_d)), 2),
                    "pred_base_pct": round(float(np.mean(sh_pb)), 2),
                    "pred_opt_pct": round(float(np.mean(sh_po)), 2),
                    "obs_base_pct": round(float(np.mean(obs_folds_by_arm["Stable"])), 2),
                    "obs_opt_pct": round(float(np.mean(obs_folds_by_arm["S_Odd8"])), 2),
                }
            )

    arms_pzs_571 = _build_standard_arms(pool571_pzs)
    _eval_571_regime("p_zs_571", arms_pzs_571, ("Stable", "S_Odd8", "P", "Odd8", "K2_then_Exact8_Odd", "K6_Odd"), 600000)

    for l_idx, lam in enumerate((0.0, 0.2, 0.4, 0.6, 0.8)):
        sc_shr = [[round((1.0 - lam) * w + lam * 0.5, 6) for w in ws] for ws in pool571_padapt["scores"]]
        arms_sh = _build_standard_arms(pool571_padapt, scores_override=sc_shr)
        _eval_571_regime(f"shrink_{lam:.1f}", arms_sh, ("Stable", "S_Odd8", "K2_then_Exact8_Odd"), 610000 + 2000 * l_idx)

    noise_rng = np.random.default_rng(20261215)
    for g_idx, sig in enumerate((0.05, 0.10, 0.20, 0.30)):
        sc_n = [[float(np.clip(w + noise_rng.normal(0.0, sig), 0.0, 1.0)) for w in ws] for ws in pool571_padapt["scores"]]
        arms_gn = _build_standard_arms(pool571_padapt, scores_override=sc_n)
        _eval_571_regime(f"gauss_{sig:.2f}", arms_gn, ("Stable", "S_Odd8", "K2_then_Exact8_Odd"), 630000 + 2000 * g_idx)

    # Block D: Cross-Scorer / Cross-Cohort
    pool_ds = _load_ds_glm_frozen200(cohorts)
    cross_rows: list[dict[str, Any]] = []
    cross_cohorts = [
        ("Math_Omni_Disjoint_QwenPRM", pool_omni_qwen, "tok"),
        ("Math_Omni_Disjoint_AltLlamaPRM", pool_omni_alt, "tok"),
        ("DS_GLM_frozen200", pool_ds, "tok"),
        ("Pilot300_USD_Lower", pool_pilot, "cost"),
    ]
    for c_idx, (c_lbl, c_pool, ckey) in enumerate(cross_cohorts):
        folds_c = _sym_folds(c_pool["gids"])
        k8_c = _full_k8_cost_vec(c_pool["paths"], c_pool.get("trace_cost_fn"))
        arms_c = _build_standard_arms(c_pool)
        preds_c_folds = [
            {
                nm: fit_feasibility_predictor(a["acc"][:, f_ref], a["corr"][:, f_ref], np.asarray(a[ckey], dtype=np.float64)[:, f_ref], k8_c[f_ref])
                for nm, a in arms_c.items()
            }
            for f_ref, _ in folds_c
        ]
        obs_c_folds: dict[str, list[float]] = {}
        for a_idx, nm in enumerate(arms_c):
            row_c = _eval_fold_sweep(
                "cross_cohort_scorer", c_lbl, nm, arms_c[nm], k8_c, folds_c, preds_c_folds,
                n_cal=None, budget_frac=0.65, cost_key=ckey, seed_base=700000 + 5000 * c_idx + 100 * a_idx,
            )
            row_c["cost_unit"] = ckey
            cross_rows.append(row_c)
            obs_c_folds[nm] = [r["obs_pct"] for r in fold_level_rows[-len(folds_c):]]

        for p_nm, o_nm in (("Stable", "S_Odd8"), ("P", "Odd8"), ("K6", "K6_Odd"), ("K2_then_Exact8", "K2_then_Exact8_Odd")):
            sh_pd, sh_od, sh_pb, sh_po = [], [], [], []
            for f_i, ((f_ref, f_test), pred_map) in enumerate(zip(folds_c, preds_c_folds, strict=True)):
                nc = len(f_test)
                dc = np.mean(np.asarray(arms_c[p_nm][ckey], dtype=np.float64)[:, f_ref] - np.asarray(arms_c[o_nm][ckey], dtype=np.float64)[:, f_ref], axis=1)
                sh = predict_lossless_feasibility_shift(
                    pred_map[p_nm], dc, n_cal=nc, alpha=0.15, n_hypotheses=320, budget_frac=0.65,
                    n_mc_latent=2500, seed=780000 + 1000 * c_idx + 20 * len(shift_rows) + f_i,
                )
                sh_pd.append(100.0 * sh["delta_p_joint_feasible"])
                sh_pb.append(100.0 * sh["base"]["p_joint_feasible"])
                sh_po.append(100.0 * sh["shifted"]["p_joint_feasible"])
                sh_od.append(obs_c_folds[o_nm][f_i] - obs_c_folds[p_nm][f_i])
            shift_rows.append(
                {
                    "regime": c_lbl,
                    "pair": f"{p_nm}->{o_nm}",
                    "pred_delta_pp": round(float(np.mean(sh_pd)), 2),
                    "obs_delta_pp": round(float(np.mean(sh_od)), 2),
                    "pred_base_pct": round(float(np.mean(sh_pb)), 2),
                    "pred_opt_pct": round(float(np.mean(sh_po)), 2),
                    "obs_base_pct": round(float(np.mean(obs_c_folds[p_nm])), 2),
                    "obs_opt_pct": round(float(np.mean(obs_c_folds[o_nm])), 2),
                }
            )

    # Block E: E5 B* Holdout Joint Pass Rates across symmetric OOS folds (DevMath-711, alpha=0.15, gamma=80.0, M=320)
    e5_data = json.loads(E5_JSON_PATH.read_text(encoding="utf-8")) if E5_JSON_PATH.is_file() else None
    e5_grid = e5_data["phase_grid"]["m320"]["a0.15_g80.0"] if e5_data else {}
    npz = np.load(E3_NPZ_PATH)
    arms_bstar = dict(arms711)
    for k_pref in ("S_Odd8_Q_lin", "S_Odd8_Joint_lin", "K2_Exact8_Odd_Joint_lin"):
        nm = f"{k_pref}_OOF"
        arms_bstar[nm] = {
            "acc": npz[f"{k_pref}__acc"],
            "corr": npz[f"{k_pref}__corr"],
            "tok": npz[f"{k_pref}__tok"],
        }

    bstar_rows: list[dict[str, Any]] = []
    rng_b = np.random.default_rng(80261215)
    n_ho_reps = 150
    fold_draws = [
        (
            [rng_b.choice(f_test, size=len(f_ref), replace=True) for _ in range(n_ho_reps)],
            [rng_b.choice(f_test, size=len(f_test), replace=True) for _ in range(n_ho_reps)],
        )
        for f_ref, f_test in folds711
    ]

    for idx_b, (nm, arm_b) in enumerate(arms_bstar.items()):
        p_cal_l, p_ag_l, p_ho_l = [], [], []
        o_cal_l, o_ag_l, o_ho_l = [], [], []
        for f_i, ((f_ref, f_test), (c_draws, e_draws)) in enumerate(zip(folds711, fold_draws, strict=True)):
            pred_b = fit_feasibility_predictor(arm_b["acc"][:, f_ref], arm_b["corr"][:, f_ref], arm_b["tok"][:, f_ref], k8_711[f_ref])
            bp = predict_b_star_holdout_probability(
                pred_b, n_cal=len(f_ref), n_eval=len(f_test), alpha=0.15, gamma=80.0,
                n_hypotheses=320, n_mc_latent=2500, seed=810000 + 20 * idx_b + f_i,
            )
            p_cal_l.append(100.0 * bp["p_cal_b_star_feasible"])
            p_ho_l.append(100.0 * bp["p_eval_joint_ok"])
            if bp["p_eval_meets_alpha_given_cal_feasible"] is not None and bp["p_eval_meets_gamma_given_cal_feasible"] is not None:
                p_ag_l.append(100.0 * bp["p_cal_b_star_feasible"] * min(bp["p_eval_meets_alpha_given_cal_feasible"], bp["p_eval_meets_gamma_given_cal_feasible"]))
            else:
                p_ag_l.append(0.0)

            cal_ok_ho, ag_ok_ho, joint_ok_ho = [], [], []
            for ci_d, ei_d in zip(c_draws, e_draws, strict=True):
                bs = compute_min_feasible_budget_point(
                    arm_b, k8_711, ci_d, ei_d, alpha=0.15, gamma=80.0, budget_fracs=(None,), n_hypotheses=320
                )["b_star"]
                cal_ok_ho.append(bool(bs["feasible"]))
                ag_ok_ho.append(bool(bs["feasible"] and bs["eval_meets_alpha"] and bs["eval_meets_gamma"]))
                joint_ok_ho.append(bool(bs["eval_joint_ok"]))
            o_cal_l.append(100.0 * float(np.mean(cal_ok_ho)))
            o_ag_l.append(100.0 * float(np.mean(ag_ok_ho)))
            o_ho_l.append(100.0 * float(np.mean(joint_ok_ho)))

        e5_ref_rec = e5_grid.get(nm, {})
        bstar_rows.append(
            {
                "arm": nm,
                "pred_cal_feas_pct": round(float(np.mean(p_cal_l)), 2),
                "disjoint_obs_cal_feas_pct": round(float(np.mean(o_cal_l)), 2),
                "e5_20split_cal_feas_pct": round(100.0 * float(e5_ref_rec["b_star_feas_rate"]), 2) if "b_star_feas_rate" in e5_ref_rec else None,
                "pred_eval_joint_ok_pct": round(float(np.mean(p_ho_l)), 2),
                "disjoint_obs_eval_joint_ok_pct": round(float(np.mean(o_ho_l)), 2),
                "disjoint_obs_eval_alpha_gamma_pct": round(float(np.mean(o_ag_l)), 2),
                "e5_20split_eval_alpha_gamma_pct": round(100.0 * float(e5_ref_rec["b_star_eval_alpha_gamma_rate"]), 2) if "b_star_eval_alpha_gamma_rate" in e5_ref_rec else None,
                "e5_20split_eval_joint_ok_pct": round(100.0 * float(e5_ref_rec["b_star_holdout_joint_rate"]), 2) if "b_star_holdout_joint_rate" in e5_ref_rec else None,
                "e5_n_holdout_joint_ok": e5_ref_rec.get("n_b_star_holdout_joint_ok"),
                "e5_n_eval_alpha_gamma_ok": e5_ref_rec.get("n_b_star_eval_alpha_gamma_ok"),
            }
        )

    all_pfeas_rows = [*ncal_rows, *budget_rows, *pzs_rows, *cross_rows]
    return {
        "out_of_sample_protocol": (
            "5 group-disjoint 50/50 splits (seeds 0..4) evaluated symmetrically in both directions "
            "(10 disjoint ref->test OOS folds per condition; zero shared question_group_id)."
        ),
        "overall_pfeas_metrics": _summarize_pred_errors(all_pfeas_rows),
        "fold_level_pfeas_metrics": _summarize_pred_errors(fold_level_rows),
        "by_block_metrics": {
            "ncal_sweep": _summarize_pred_errors(ncal_rows),
            "budget_sweep": _summarize_pred_errors(budget_rows),
            "pzs_and_perturbations": _summarize_pred_errors(pzs_rows),
            "cross_cohort_scorer": _summarize_pred_errors(cross_rows),
            "lossless_shift_delta": _summarize_pred_errors(shift_rows, pred_key="pred_delta_pp", obs_key="obs_delta_pp"),
            "b_star_cal_disjoint": _summarize_pred_errors(bstar_rows, pred_key="pred_cal_feas_pct", obs_key="disjoint_obs_cal_feas_pct"),
            "b_star_eval_joint_disjoint": _summarize_pred_errors(bstar_rows, pred_key="pred_eval_joint_ok_pct", obs_key="disjoint_obs_eval_joint_ok_pct"),
            "b_star_eval_joint_vs_e5_20splits": _summarize_pred_errors(
                [r for r in bstar_rows if r["e5_20split_eval_joint_ok_pct"] is not None],
                pred_key="pred_eval_joint_ok_pct",
                obs_key="e5_20split_eval_joint_ok_pct",
            ),
        },
        "ncal_sweep_rows": ncal_rows,
        "budget_sweep_rows": budget_rows,
        "pzs_and_perturbation_rows": pzs_rows,
        "cross_cohort_scorer_rows": cross_rows,
        "lossless_shift_rows": shift_rows,
        "b_star_same_pool_simulation_note": (
            "Legacy Block E draws Cal and Eval with replacement from the same f_test pool per fold; "
            "retained as same-empirical-distribution simulation while strict 3-way GID-disjoint "
            "evaluation lives in results/pact_wp19/batch1_reconcile/."
        ),
        "b_star_holdout_rows": bstar_rows,
    }


def _write_p1_p4_md(payload: dict[str, Any]) -> None:
    p1 = payload["p1_arbitrary_schedule_invariance"]
    p2 = payload["p2_t4_saving_bounds"]
    p34 = payload["p3_p4_out_of_sample_feasibility"]
    ov = p34["overall_pfeas_metrics"]
    fl = p34.get("fold_level_pfeas_metrics", {})
    blk = p34["by_block_metrics"]

    lines = [
        "# WP19 P1–P4 跨策略、跨评分器任意检查点理论与可行性预测验证报告",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}`",
        "",
        "## 一、P1：任意检查点间距的无损停止验证（0 失配）",
        "",
        f"- 覆盖 5 份队列/评分器（含 `DevMath-711 p_adapt` 及其配对 571 子集 `p_zs`，`Math_Omni` 配对换 `QwenPRM / AltLlamaPRM`，`Pilot-300 Actual USD`）：4 组主日程共 **`{p1['main_total_configs']}`** 个配置（**`{p1['main_total_cells_checked']}`** 格），计入额外 `{p1['extra_control_configs']}` 个对照日程（`{p1['extra_control_cells_checked']}` 格）后合计 **`{p1['total_configs']}`** 个配置（**`{p1['total_cells_checked']}`** 个 `(policy, tau, problem)` 格点）；明细求和核对无误，输出/答案/正误失配 = **`{p1['total_output_mismatches']}`**。",
        "",
        "## 二、P2（定理 T4）：区间局部性与省流解析上界（0 违例）",
        "",
        f"- 检验总数：**`{p2['total_configs']}`** 组配置 × 40 门槛 = **`{p2['total_tau_grid_evaluations']}`** 个门槛点；跨区间违例 = **`{p2['total_cross_interval_violations']}`**，上界违例 = **`{p2['total_bound_violations']}`**。",
        f"- 门槛级理论可省上界 vs 实省调用 Spearman $\\rho$ = **`{p2['tau_level_spearman_rho']:.4f}`**（Pearson $r$ = **`{p2['tau_level_pearson_r']:.4f}`**），配置均值 Spearman $\\rho$ = **`{p2['config_mean_spearman_rho']:.4f}`**，平均上界利用率 = **`{100.0 * p2['mean_bound_utilization']:.1f}%`**。",
        "",
        "## 三、P3 + P4：严格样本外先验可行性、无损跃迁与 `B*` 留出预测误差（如实报告）",
        "",
        f"- **严格零泄漏协议**：{p34['out_of_sample_protocol']}",
        f"- **10 折样本外均值 `P_feas` 汇总（`n={ov['n_points']}` 条件）**：`MAE = {ov['mae_pp']:.2f} pp` · `RMSE = {ov['rmse_pp']:.2f} pp` · `Pearson r = {ov['pearson_r']}` · `Spearman rho = {ov['spearman_rho']}`。",
        f"- **单折逐次样本外 `P_feas` 汇总（`n={fl.get('n_points')}` 次独立 `ref->test` 切分，含有限半集抽样波动）**：`MAE = {fl.get('mae_pp')} pp` · `RMSE = {fl.get('rmse_pp')} pp` · `Pearson r = {fl.get('pearson_r')}` · `Spearman rho = {fl.get('spearman_rho')}`。",
        "",
        "| 评估子块 | 点数 `n` | `MAE (pp)` | `RMSE (pp)` | `Pearson r` | `Spearman rho` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for bname, bstat in blk.items():
        lines.append(
            f"| `{bname}` | {bstat['n_points']} | {bstat['mae_pp']} | {bstat['rmse_pp']} | {bstat['pearson_r']} | {bstat['spearman_rho']} |"
        )

    lines.extend([
        "",
        "### E5 `B*` (`alpha=15%, gamma=80, M=320`) 同池经验分布模拟（历史 Block E；严格三分区留出见 `results/pact_wp19/batch1_reconcile/`）",
        "",
        "- **注记**：下表 Block E 在每个 `f_test` 内部有放回同时抽取 `Cal` 与 `Eval`（1,500 组均有 GID 交集），仅保留作同经验分布模拟对照；严格零交集 `Ref/Cal/Eval` 三分区真实留出预测已单列于 [`batch1_reconcile/`](../batch1_reconcile/BATCH1_RECONCILE_REPORT.md)。",
        "",
        "| 策略臂 | 先验预测 `Cal B*` | 同池模拟 `Cal B*` | 先验预测 `Eval 联合达标` | 同池模拟 `Eval 联合达标` | E5 20-split `Eval (α&γ / 联合)` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in p34["b_star_holdout_rows"]:
        e5_s = (
            f"{r['e5_n_eval_alpha_gamma_ok']}/20 ({r['e5_20split_eval_alpha_gamma_pct']:.0f}%) / "
            f"{r['e5_n_holdout_joint_ok']}/20 ({r['e5_20split_eval_joint_ok_pct']:.0f}%)"
            if r["e5_20split_eval_joint_ok_pct"] is not None
            else "NA"
        )
        lines.append(
            f"| `{r['arm']}` | {r['pred_cal_feas_pct']:.1f}% | {r['disjoint_obs_cal_feas_pct']:.1f}% | "
            f"{r['pred_eval_joint_ok_pct']:.1f}% | {r['disjoint_obs_eval_joint_ok_pct']:.1f}% | {e5_s} |"
        )

    (OUT_DIR / "WP19_P1_P4_THEORY_VALIDATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()
    pool711 = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    pool571_pzs = load_devmath711_strict(cohorts, wmap_key="p_zs", cohort_names=PAIRED_571_COHORTS)
    pool_omni_qwen = _load_stage2_queue_strict("Math_Omni_Disjoint", "qwen_prm_scores.jsonl", k_max=8, het_interleave=True)
    pool_omni_alt = _load_stage2_queue_strict("Math_Omni_Disjoint", "llama_alt_prm_scores.jsonl", k_max=8, het_interleave=True)
    pool_pilot = _load_pilot300_lower_pool()

    cohort_pools = {
        "DevMath711_padapt": pool711,
        "DevMath571_pzs": pool571_pzs,
        "Math_Omni_Disjoint_QwenPRM": pool_omni_qwen,
        "Math_Omni_Disjoint_AltLlamaPRM": pool_omni_alt,
        "Pilot300_USD_Lower": pool_pilot,
    }

    print("Running P1 + P2 validation...", flush=True)
    p1_out, p2_out = _run_p1_and_p2_validation(cohort_pools)
    print(
        f"P1 mismatches={p1_out['total_output_mismatches']}/{p1_out['total_cells_checked']} | "
        f"P2 violations=({p2_out['total_cross_interval_violations']}, {p2_out['total_bound_violations']}), "
        f"rho={p2_out['tau_level_spearman_rho']}",
        flush=True,
    )

    print("Running P3 + P4 strictly out-of-sample validation...", flush=True)
    p34_out = _run_p3_p4_out_of_sample_validation(
        cohorts, pool711, pool571_pzs, pool_omni_qwen, pool_omni_alt, pool_pilot
    )
    ov = p34_out["overall_pfeas_metrics"]
    print(
        f"P3+P4 OOS n={ov['n_points']}: MAE={ov['mae_pp']} pp, RMSE={ov['rmse_pp']} pp, "
        f"r={ov['pearson_r']}, rho={ov['spearman_rho']}",
        flush=True,
    )

    payload = {
        "schema_version": "wp19_p1_p4_theory_validation_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": build_provenance_manifest(
            code_paths=[
                __file__,
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "stopping_theory.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "feasibility_model.py",
            ],
            input_paths={
                "e3_oof": E3_NPZ_PATH,
                "e5_json": E5_JSON_PATH,
                "pilot300_traces": PILOT_TRACES_PATH,
            },
            config={"oos_seeds": [0, 1, 2, 3, 4], "main_schedules": ["Sched_248", "Sched_268", "Sched_245", "Sched_2468"]},
            seeds={"block_e_seed": 80261215, "noise_seed": 20261215},
        ),
        "p1_arbitrary_schedule_invariance": p1_out,
        "p2_t4_saving_bounds": p2_out,
        "p3_p4_out_of_sample_feasibility": p34_out,
    }
    _write_json(OUT_DIR / "p1_p4_validation.json", payload)
    _write_p1_p4_md(payload)
    print(f"P1-P4 validation completed in {payload['elapsed_s']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
