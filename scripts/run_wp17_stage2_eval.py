"""WP-17 Round 3 / T9 Confirmatory Evaluation & K=16,32 Horizon Scaling.

Refuses execution unless ``wp17_t5_protocol_lock.json`` exists. Performs zero hyperparameter
tuning on ``eval`` splits: uses locked ``cal`` split ONLY for Clopper-Pearson LTT selection
and ``RandomK_Mixture`` locking, then evaluates A/B/C/D/E pre-registered confirmatory claims
plus Alternative PRM, Homogeneous, Cross-Model, Open QA, Science MCQ, and K=16,32 curves.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import compute_tpcs_support
from scripts.run_pact_p0_frontier import LTT_DELTA
from scripts.run_pact_stage0_redteam import _clopper_pearson_upper_cached
from scripts.run_wp17_dir_b import (
    _assemble_mixture_tensors,
    _evaluate_per_k_exact_tensors,
    _optimize_mixture_on_pilot,
    _run_within_stratum_shuffle,
    _sample_random_ks,
)
from scripts.run_wp17_dir_e import simulate_workload
from scripts.wp16_evaluators import (
    _clip01,
    calibrate_and_eval_arm,
    evaluate_5arm_paths,
)
from scripts.wp16_experiments import _paired_diff_summary
from scripts.wp17_common import WP17_OUT_ROOT, load_jsonl

LOCK_PATH = WP17_OUT_ROOT / "wp17_t5_protocol_lock.json"
STAGE2_DATA_DIR = WP17_OUT_ROOT / "stage2_datasets"
STAGE2_TRACES_DIR = WP17_OUT_ROOT / "stage2_traces"
STAGE2_OUT_DIR = WP17_OUT_ROOT / "stage2_confirmatory"


def _cohort_to_paths_and_splits(
    prob_rows: list[dict[str, Any]],
    key_rows: list[dict[str, Any]],
    trace_rows: list[dict[str, Any]],
    score_map: dict[str, float],
    *,
    k_max: int = 8,
    het_interleave: bool = True,
) -> dict[str, Any]:
    """Assemble trace matrices sorted by problem and split deterministically into cal/eval."""
    by_pid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for tr in trace_rows:
        pid = str(tr["problem_id"])
        row = dict(tr)
        tk = str(tr.get("trace_key") or f"{tr.get('side', 'm')}|{pid}|{int(tr['sample_idx'])}")
        row["ep1_prob"] = 0.0 if row.get("is_length_truncated") or row.get("skip_prm") else _clip01(score_map.get(tk, 0.5))
        by_pid[pid].append(row)

    paths: list[list[dict[str, Any]]] = []
    pids: list[str] = []
    gids: list[str] = []
    cal_pos: list[int] = []
    eval_pos: list[int] = []
    sources: list[str] = []

    _ = key_rows
    for pr in prob_rows:
        pid = str(pr["problem_id"])
        raw_trs = by_pid.get(pid, [])
        if het_interleave:
            # Interleave family A & family B pairs if present
            fams = sorted({str(t.get("side") or t.get("model") or "a") for t in raw_trs})
            if len(fams) >= 2:
                fa = sorted([t for t in raw_trs if str(t.get("side") or t.get("model")) == fams[0]], key=lambda x: int(x["sample_idx"]))
                fb = sorted([t for t in raw_trs if str(t.get("side") or t.get("model")) == fams[1]], key=lambda x: int(x["sample_idx"]))
                seq = [x for pair in zip(fa, fb, strict=False) for x in pair][:k_max]
            else:
                seq = sorted(raw_trs, key=lambda x: (int(x["sample_idx"]), str(x.get("model", ""))))[:k_max]
        else:
            seq = sorted(raw_trs, key=lambda x: (int(x["sample_idx"]), str(x.get("model", ""))))[:k_max]

        if len(seq) < k_max:
            continue
        idx = len(paths)
        paths.append(seq)
        pids.append(pid)
        gids.append(str(pr.get("question_group_id") or pid))
        sources.append(str(pr.get("source") or "s2"))
        if pr.get("stage2_split") == "cal":
            cal_pos.append(idx)
        else:
            eval_pos.append(idx)

    return {
        "paths": paths,
        "pids": pids,
        "gids": gids,
        "cal_pos": cal_pos,
        "eval_pos": eval_pos,
        "sources": sources,
    }


def compute_powered_mde_pp(n_eval: int, *, p_disc: float = 0.18) -> float:
    """Return two-sided 80%-power detectable C100 difference (pp) at given eval sample size."""
    return round(math.sqrt((2.8**2 * p_disc) / max(1, int(n_eval))) * 100.0, 2)


def _arm_status_reason(
    acc_cal: np.ndarray,
    corr_cal: np.ndarray,
    ev: dict[str, Any],
    within_budget: bool,
    *,
    alpha: float,
    n_hypotheses: int,
    delta: float,
) -> str:
    """Distinguish risk-uncertified, cal-budget-infeasible, eval-budget-overrun, and zero-accept states."""
    if ev["certified"]:
        if not within_budget:
            return "EVAL_BUDGET_OVERRUN"
        if int(ev["n_acc"]) == 0:
            return "CERTIFIED_ZERO_ACCEPT"
        return "FEASIBLE"
    apt = round(max(1e-9, float(delta) / max(1, int(n_hypotheses))), 12)
    na = np.sum(acc_cal, axis=1)
    ne = np.sum(acc_cal & (~corr_cal), axis=1)
    has_uncon_cert = any(
        int(n_a) > 0 and _clopper_pearson_upper_cached(int(n_e), int(n_a), apt) <= float(alpha)
        for n_a, n_e in zip(na, ne, strict=True)
    )
    return "CAL_BUDGET_INFEASIBLE" if has_uncon_cert else "UNCERTIFIED_RISK"


def _classify_verdict(
    pact_c100: float,
    rk_c100: float,
    delta_summary: dict[str, Any],
    *,
    effective_mde_pp: float,
    equiv_band_pp: float = 2.0,
) -> str:
    """Classify paired comparison consistently across single cohorts and pooled meta-tests."""
    if pact_c100 > 0 and rk_c100 > 0:
        lo = float(delta_summary["ci_low"])
        hi = float(delta_summary["ci_high"])
        diff = float(delta_summary["diff_B_minus_A"])
        if lo > 0.0 and diff >= effective_mde_pp:
            return "PACT_SUPERIOR_MDE"
        if lo > 0.0:
            return "PACT_POSITIVE_SMALL"
        if lo >= -equiv_band_pp and hi <= equiv_band_pp:
            return "EQUIVALENT_IN_BAND"
        if hi < 0.0:
            return "RANDOM_SUPERIOR"
        return "INCONCLUSIVE"
    if pact_c100 > 0 and rk_c100 == 0:
        return "ONLY_PACT_FEASIBLE"
    if pact_c100 == 0 and rk_c100 > 0:
        return "ONLY_RANDOM_FEASIBLE"
    return "BOTH_INFEASIBLE"


def _compute_raw_majority_stats(
    paths: list[list[dict[str, Any]]],
    k_sub: int,
    score_fn: Any,
) -> tuple[float, float]:
    """Compute un-gated weighted majority accuracy (%) and answer coverage (%) without tau filtering."""
    if not paths:
        return 0.0, 0.0
    n_corr = 0
    n_has = 0
    for seq in paths:
        sub = seq[:k_sub]
        ws = [0.0 if t.get("skip_prm") else _clip01(score_fn(t)) for t in sub]
        res, _ = compute_tpcs_support(sub, ws, variant="full_tpcs")
        if res["majority_answer"] is not None:
            n_has += 1
            if res["majority_correct"]:
                n_corr += 1
    n = len(paths)
    return round(100.0 * n_corr / n, 2), round(100.0 * n_has / n, 2)


def evaluate_confirmatory_cohort(
    label: str,
    ds_bundle: dict[str, Any],
    *,
    tau_grid: np.ndarray,
    m_hyp: int = 12,
    alphas: tuple[float, ...] = (0.10, 0.15),
    budget_fracs: tuple[float, ...] = (0.55, 0.65, 0.75, 0.85),
    het_tier1_agree: bool = True,
    k_max: int = 8,
    mde_pp: float = 3.0,
) -> dict[str, Any]:
    """Run pre-registered confirmatory evaluation on one Stage 2 cohort."""
    paths = ds_bundle["paths"]
    cal_pos = ds_bundle["cal_pos"]
    eval_pos = ds_bundle["eval_pos"]
    gids = ds_bundle["gids"]
    sources = ds_bundle["sources"]
    if not paths or not cal_pos or not eval_pos:
        return {"cohort": label, "status": "INSUFFICIENT_DATA", "n_complete": len(paths)}

    checkpoints = (2, 4, 6, 8) if k_max == 8 else tuple(k for k in (2, 4, 8, 16, 32) if k <= k_max)
    sfn = lambda tr: _clip01(tr.get("ep1_prob", 0.5))
    res5 = evaluate_5arm_paths(
        paths,
        sfn,
        checkpoints,
        tau_grid,
        m=1.0,
        het_tier1_agree=het_tier1_agree,
        assert_exact=True,
    )

    c_idx = np.asarray(cal_pos, dtype=np.int64)
    e_idx = np.asarray(eval_pos, dtype=np.int64)
    eval_gids = [gids[i] for i in eval_pos]

    # 1. Stopping contrast at tau=0.6368 (or nearest grid point)
    t_idx = int(np.argmin(np.abs(tau_grid - 0.6368)))
    full_sum_e = max(1.0, float(np.sum(res5["full_tok"][t_idx, e_idx])))
    cv_sum = float(np.sum(res5["vote_tok"][t_idx, e_idx]))
    cs_sum = float(np.sum(res5["exact_tok"][t_idx, e_idx]))
    stop_signed_diff_pp = round(100.0 * (cv_sum - cs_sum) / full_sum_e, 2)

    # 2. Random-K Mixture baseline precomputed across K in {2, 4, 6, 8}
    k_tensors = _evaluate_per_k_exact_tensors(paths, sfn, tau_grid, het_tier1_agree=het_tier1_agree)
    cal_gids = [gids[i] for i in cal_pos]
    powered_mde_pp = compute_powered_mde_pp(len(eval_pos))
    effective_mde_pp = max(float(mde_pp), powered_mde_pp)

    cal_full_tok = float(np.mean(res5["full_tok"][0, c_idx]))
    eval_full_tok = float(np.mean(res5["full_tok"][0, e_idx]))

    by_budget: dict[str, dict[str, Any]] = {}
    for bf in [*budget_fracs, None]:
        bkey = f"{bf:.2f}x" if bf is not None else "unconstrained"
        by_budget[bkey] = {}
        b_cal = None if bf is None else bf * cal_full_tok
        b_eval = None if bf is None else bf * eval_full_tok

        for al in alphas:
            pact_ev = calibrate_and_eval_arm(
                res5["pact_acc"][:, c_idx],
                res5["pact_corr"][:, c_idx],
                res5["pact_tok"][:, c_idx],
                res5["pact_acc"][:, e_idx],
                res5["pact_corr"][:, e_idx],
                res5["pact_tok"][:, e_idx],
                [al],
                n_hypotheses=m_hyp,
                delta=LTT_DELTA,
                budget_cap=b_cal,
                free_uncertified=True,
            )[al]
            exact_ev = calibrate_and_eval_arm(
                res5["exact_acc"][:, c_idx],
                res5["exact_corr"][:, c_idx],
                res5["exact_tok"][:, c_idx],
                res5["exact_acc"][:, e_idx],
                res5["exact_corr"][:, e_idx],
                res5["exact_tok"][:, e_idx],
                [al],
                n_hypotheses=m_hyp,
                delta=LTT_DELTA,
                budget_cap=b_cal,
                free_uncertified=True,
            )[al]

            # Strictly disjoint cal split: pilot_idx -> fit Random-K mixture weights, rk_cal_idx -> LTT cert
            n_pilot = max(10, len(c_idx) // 2)
            pilot_idx = c_idx[:n_pilot]
            rk_cal_idx = c_idx[n_pilot:]
            assert len(set(pilot_idx.tolist()) & set(rk_cal_idx.tolist())) == 0
            opt_w, _ = _optimize_mixture_on_pilot(
                k_tensors,
                gids,
                pilot_idx,
                alpha=al,
                budget_cap=b_cal,
                seed=202612,
            )
            rk_cal_gids = [gids[i] for i in rk_cal_idx]
            ks_cal = _sample_random_ks(rk_cal_gids, opt_w, 202612)
            ks_eval = _sample_random_ks(eval_gids, opt_w, 202612)
            rk_c_acc, rk_c_corr, rk_c_tok = _assemble_mixture_tensors(
                {k: {f: v[:, rk_cal_idx] for f, v in td.items()} for k, td in k_tensors.items()},
                ks_cal,
            )
            rk_e_acc, rk_e_corr, rk_e_tok = _assemble_mixture_tensors(
                {k: {f: v[:, e_idx] for f, v in td.items()} for k, td in k_tensors.items()},
                ks_eval,
            )
            rk_ev = calibrate_and_eval_arm(
                rk_c_acc,
                rk_c_corr,
                rk_c_tok,
                rk_e_acc,
                rk_e_corr,
                rk_e_tok,
                [al],
                n_hypotheses=m_hyp,
                delta=LTT_DELTA,
                budget_cap=b_cal,
                free_uncertified=True,
            )[al]

            # Equal-N_cal static baseline (fixed uniform weights, zero data-dependent tuning -> full c_idx valid)
            unif_w = (0.25, 0.25, 0.25, 0.25)
            ku_cal = _sample_random_ks(cal_gids, unif_w, 202613)
            ku_eval = _sample_random_ks(eval_gids, unif_w, 202613)
            ru_c_acc, ru_c_corr, ru_c_tok = _assemble_mixture_tensors(
                {k: {f: v[:, c_idx] for f, v in td.items()} for k, td in k_tensors.items()},
                ku_cal,
            )
            ru_e_acc, ru_e_corr, ru_e_tok = _assemble_mixture_tensors(
                {k: {f: v[:, e_idx] for f, v in td.items()} for k, td in k_tensors.items()},
                ku_eval,
            )
            rk_unif_ev = calibrate_and_eval_arm(
                ru_c_acc,
                ru_c_corr,
                ru_c_tok,
                ru_e_acc,
                ru_e_corr,
                ru_e_tok,
                [al],
                n_hypotheses=m_hyp,
                delta=LTT_DELTA,
                budget_cap=b_cal,
                free_uncertified=True,
            )[al]

            pact_within = True if b_eval is None else bool(pact_ev["mean_tok"] <= b_eval + 1e-6)
            exact_within = True if b_eval is None else bool(exact_ev["mean_tok"] <= b_eval + 1e-6)
            rk_within = True if b_eval is None else bool(rk_ev["mean_tok"] <= b_eval + 1e-6)
            rk_unif_within = True if b_eval is None else bool(rk_unif_ev["mean_tok"] <= b_eval + 1e-6)

            delta_vs_rk = _paired_diff_summary(
                eval_gids,
                rk_ev["ev_acc"] & rk_ev["ev_corr"],
                pact_ev["ev_acc"] & pact_ev["ev_corr"],
                n_boot=1000,
                seed=42,
                scale=100.0,
            )
            shuf = (
                _run_within_stratum_shuffle(
                    paths,
                    sfn,
                    tau_grid,
                    e_idx,
                    int(pact_ev["chosen_idx"]),
                    sources,
                    checkpoints=checkpoints,
                    het_tier1_agree=het_tier1_agree,
                    n_shuffles=20,
                    seed=42,
                )
                if pact_ev["certified"] and pact_ev["chosen_idx"] >= 0
                else None
            )

            pact_c100 = round(pact_ev["correct_per_100"], 2) if (pact_ev["certified"] and pact_within) else 0.0
            exact_c100 = round(exact_ev["correct_per_100"], 2) if (exact_ev["certified"] and exact_within) else 0.0
            rk_c100 = round(rk_ev["correct_per_100"], 2) if (rk_ev["certified"] and rk_within) else 0.0
            rk_unif_c100 = round(rk_unif_ev["correct_per_100"], 2) if (rk_unif_ev["certified"] and rk_unif_within) else 0.0

            verdict = _classify_verdict(
                pact_c100,
                rk_c100,
                delta_vs_rk,
                effective_mde_pp=effective_mde_pp,
            )
            pact_status = _arm_status_reason(
                res5["pact_acc"][:, c_idx],
                res5["pact_corr"][:, c_idx],
                pact_ev,
                pact_within,
                alpha=al,
                n_hypotheses=m_hyp,
                delta=LTT_DELTA,
            )
            exact_status = _arm_status_reason(
                res5["exact_acc"][:, c_idx],
                res5["exact_corr"][:, c_idx],
                exact_ev,
                exact_within,
                alpha=al,
                n_hypotheses=m_hyp,
                delta=LTT_DELTA,
            )
            rk_status = _arm_status_reason(
                rk_c_acc,
                rk_c_corr,
                rk_ev,
                rk_within,
                alpha=al,
                n_hypotheses=m_hyp,
                delta=LTT_DELTA,
            )

            by_budget[bkey][f"{al:.2f}"] = {
                "full_pact_feasible_c100": pact_c100,
                "full_pact_status": pact_status,
                "full_pact_chosen_tau": round(float(tau_grid[int(pact_ev["chosen_idx"])]), 4) if pact_ev["chosen_idx"] >= 0 else None,
                "full_pact_cal_ucb_pct": round(pact_ev["cal_ucb"] * 100.0, 2) if pact_ev["cal_ucb"] is not None else None,
                "full_pact_coverage_pct": round(pact_ev["coverage"] * 100.0, 2),
                "full_pact_n_err": int(pact_ev["n_err"]),
                "full_pact_n_acc": int(pact_ev["n_acc"]),
                "full_pact_risk_pct": round(pact_ev["conditional_risk"] * 100.0, 2) if pact_ev["conditional_risk"] is not None else None,
                "full_pact_tok": round(pact_ev["mean_tok"], 1),
                "exact_stop_feasible_c100": exact_c100,
                "exact_stop_status": exact_status,
                "exact_stop_tok": round(exact_ev["mean_tok"], 1),
                "random_k_feasible_c100": rk_c100,
                "random_k_status": rk_status,
                "random_k_disjoint_n_cal": len(rk_cal_idx),
                "random_k_uniform_full_cal_c100": rk_unif_c100,
                "cal_budget_cap_tok": round(b_cal, 1) if b_cal is not None else None,
                "eval_budget_cap_tok": round(b_eval, 1) if b_eval is not None else None,
                "practical_mde_pp": round(float(mde_pp), 2),
                "powered_mde_80pct_pp": powered_mde_pp,
                "meets_practical_mde": bool(delta_vs_rk["ci_low"] > 0.0 and delta_vs_rk["diff_B_minus_A"] >= float(mde_pp)) if (pact_c100 > 0 and rk_c100 > 0) else None,
                "meets_powered_mde": bool(delta_vs_rk["ci_low"] > 0.0 and delta_vs_rk["diff_B_minus_A"] >= effective_mde_pp) if (pact_c100 > 0 and rk_c100 > 0) else None,
                "pact_minus_random_ci": delta_vs_rk,
                "within_stratum_shuffle_delta": shuf["matching_value_delta_c100"] if shuf else None,
                "verdict": verdict,
                "_eval_pair": {
                    "gids": eval_gids,
                    "pact_c": [bool(x) for x in (pact_ev["ev_acc"] & pact_ev["ev_corr"])] if (pact_ev["certified"] and pact_within) else [False] * len(eval_pos),
                    "rk_c": [bool(x) for x in (rk_ev["ev_acc"] & rk_ev["ev_corr"])] if (rk_ev["certified"] and rk_within) else [False] * len(eval_pos),
                    "rk_unif_c": [bool(x) for x in (rk_unif_ev["ev_acc"] & rk_unif_ev["ev_corr"])] if (rk_unif_ev["certified"] and rk_unif_within) else [False] * len(eval_pos),
                },
            }

    raw_eval_acc, raw_eval_has = _compute_raw_majority_stats([paths[i] for i in eval_pos], k_max, sfn)
    return {
        "cohort": label,
        "status": "OK",
        "checkpoints": list(checkpoints),
        "het_tier1_agree": het_tier1_agree,
        "n_cal": len(cal_pos),
        "n_eval": len(eval_pos),
        "powered_mde_80pct_pp": powered_mde_pp,
        "full_k_eval_acc_pct": raw_eval_acc,
        "full_k_eval_has_ans_pct": raw_eval_has,
        "stopping_signed_diff_tau6368_pp": stop_signed_diff_pp,
        "by_budget": by_budget,
    }


def evaluate_k32_horizon_extension(
    high_roi_paths: list[list[dict[str, Any]]],
    low_roi_paths: list[list[dict[str, Any]]],
    *,
    tau_ref: float = 0.6368,
) -> dict[str, Any]:
    """Compare asymptotic scaling across K in {2, 4, 8, 16, 32} on High-ROI vs Low-ROI subsets."""
    out: dict[str, Any] = {}
    sfn = lambda tr: _clip01(tr.get("ep1_prob", 0.5))
    for name, paths in (("High_ROI_HardMath", high_roi_paths), ("Low_ROI_EasyMath", low_roi_paths)):
        rows: list[dict[str, Any]] = []
        for k_sub in (2, 4, 8, 16, 32):
            sub = [p[:k_sub] for p in paths if len(p) >= k_sub]
            if not sub:
                continue
            cks = tuple(k for k in (2, 4, 8, 16, 32) if k <= k_sub)
            g = np.asarray([tau_ref], dtype=np.float64)
            r5 = evaluate_5arm_paths(sub, sfn, cks, g, m=1.0, het_tier1_agree=True, assert_exact=True)
            raw_acc, raw_has = _compute_raw_majority_stats(sub, k_sub, sfn)
            rows.append(
                {
                    "k": k_sub,
                    "checkpoints": list(cks),
                    "n": len(sub),
                    "raw_maj_acc_pct": raw_acc,
                    "raw_has_ans_pct": raw_has,
                    "full_k_acc_pct": round(100.0 * float(np.mean(r5["full_acc"][0])), 2),
                    "full_k_c100": round(100.0 * float(np.mean(r5["full_acc"][0] & r5["full_corr"][0])), 2),
                    "full_pact_c100": round(100.0 * float(np.mean(r5["pact_acc"][0] & r5["pact_corr"][0])), 2),
                    "full_tok": round(float(np.mean(r5["full_tok"][0])), 1),
                    "exact_tok": round(float(np.mean(r5["exact_tok"][0])), 1),
                    "pact_tok": round(float(np.mean(r5["pact_tok"][0])), 1),
                    "vote_minus_exact_pct": round(
                        100.0 * float(np.sum(r5["vote_tok"][0] - r5["exact_tok"][0])) / max(1.0, float(np.sum(r5["full_tok"][0]))),
                        2,
                    ),
                }
            )
        out[name] = rows
    return out


def _load_score_map(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for sr in load_jsonl(path):
        out[str(sr["trace_key"])] = 0.0 if sr.get("skipped") else _clip01(sr.get("ep1_prob", 0.5))
    return out


def make_figure_stage2(conf: dict[str, Any], k32: dict[str, Any]) -> list[str]:
    """Generate publication figure summarizing Stage 2 confirmatory cohorts & K=32 extension."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=220)

    # Panel 1: 0.65x (or 0.75x) Full-PACT vs Random-K across ALL 5 Stage 2 cohorts + Alt-PRM
    ax1 = axes[0]
    names = [k for k, v in conf.items() if v.get("status") == "OK"]
    if names:
        x = np.arange(len(names))
        w = 0.34
        vp = [conf[n]["by_budget"]["0.75x"]["0.15"]["full_pact_feasible_c100"] for n in names]
        vr = [conf[n]["by_budget"]["0.75x"]["0.15"]["random_k_feasible_c100"] for n in names]
        ax1.bar(x - w / 2, vp, width=w, color="#0072B2", label="Full-PACT (Locked)")
        ax1.bar(x + w / 2, vr, width=w, color="#D55E00", label="Random-K Mixture")
        ax1.set_xticks(x)
        ax1.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=7.2)
    ax1.set_title("T9-1. Cross-Domain / Cross-Model C100 (0.75x, α=0.15)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Eval Feasible C100", fontsize=9.5)
    ax1.legend(fontsize=7.5)
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: K=2..32 Asymptotic Scaling (High-ROI vs Low-ROI C100)
    ax2 = axes[1]
    for label, col, fmt in (("High_ROI_HardMath", "#D55E00", "o-"), ("Low_ROI_EasyMath", "#0072B2", "s--")):
        rows = k32.get(label, [])
        if rows:
            ax2.plot([r["k"] for r in rows], [r["full_pact_c100"] for r in rows], fmt, color=col, lw=2.0, markersize=6, label=label)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([2, 4, 8, 16, 32])
    ax2.set_xticklabels(["2", "4", "8", "16", "32"])
    ax2.set_title("T9-2. K=2→32 Horizon Extension (C100)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Horizon K", fontsize=9.5)
    ax2.set_ylabel("Full-PACT C100 (τ=0.6368)", fontsize=9.5)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)

    # Panel 3: Signed Stopping Contrast (C_V - C_S)/C_full vs K=2..32
    ax3 = axes[2]
    for label, col, fmt in (("High_ROI_HardMath", "#D55E00", "o-"), ("Low_ROI_EasyMath", "#0072B2", "s--")):
        rows = k32.get(label, [])
        if rows:
            ax3.plot([r["k"] for r in rows], [r["vote_minus_exact_pct"] for r in rows], fmt, color=col, lw=2.0, markersize=6, label=label)
    ax3.axhline(0.0, color="#333333", ls="--", lw=1.0)
    ax3.set_xscale("log", base=2)
    ax3.set_xticks([2, 4, 8, 16, 32])
    ax3.set_xticklabels(["2", "4", "8", "16", "32"])
    ax3.set_title("T9-3. Stopping Mechanism Diff (C_V - C_S)/C_H vs K", fontsize=10, fontweight="bold")
    ax3.set_xlabel("Horizon K", fontsize=9.5)
    ax3.set_ylabel("Signed Diff (pp)", fontsize=9.5)
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.25)

    fig.tight_layout()
    out_paths = []
    for ext in ("png", "pdf"):
        p = STAGE2_OUT_DIR / f"fig_stage2_confirmatory.{ext}"
        fig.savefig(p, bbox_inches="tight")
        out_paths.append(str(p))
    plt.close(fig)
    return out_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2 / T9 locked confirmatory evaluation.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not LOCK_PATH.is_file():
        raise PermissionError(f"T9 evaluation CANNOT run until T5 protocol lock exists: {LOCK_PATH}")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if args.dry_run:
        print("[wp17-stage2-eval] DRY RUN OK: T5 lock verified.", flush=True)
        return

    t0 = time.perf_counter()
    STAGE2_OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((STAGE2_DATA_DIR / "stage2_datasets_manifest.json").read_text(encoding="utf-8"))
    t9_cfg = lock["t9_confirmatory_protocol"]
    m_hyp = int(t9_cfg["m_hypotheses"])
    tau_grid = np.linspace(0.30, 8.0 / 9.0, m_hyp)

    confirmatory_results: dict[str, Any] = {}
    queue_replay: dict[str, Any] = {}
    bundles_cache: dict[str, dict[str, Any]] = {}

    dataset_specs = [
        ("Math_Omni_Disjoint_QwenPRM", "Math_Omni_Disjoint", "qwen_prm_scores.jsonl", True),
        ("Math_Omni_Disjoint_AltLlamaPRM", "Math_Omni_Disjoint", "llama_alt_prm_scores.jsonl", True),
        ("Homogeneous_Qwen36_35B", "Homogeneous_Qwen36_35B", "qwen_prm_scores.jsonl", False),
        ("CrossModel_GLM53_MiniMaxM31", "CrossModel_GLM53_MiniMaxM31", "qwen_prm_scores.jsonl", True),
        ("Open_MultiHop_QA_Hotpot", "Open_MultiHop_QA_Hotpot", "general_verifier_scores.jsonl", True),
        ("Science_MCQ_MMLU_Pro", "Science_MCQ_MMLU_Pro", "qwen_prm_scores.jsonl", True),
    ]

    for label, ds_name, score_fname, het_flag in dataset_specs:
        d_info = manifest["datasets"].get(ds_name)
        if not d_info:
            continue
        p_rows = load_jsonl(Path(d_info["problems_path"]))
        k_rows = load_jsonl(Path(d_info["answer_key_path"]))
        tr_rows = load_jsonl(STAGE2_TRACES_DIR / ds_name / "traces_k8.jsonl")
        sc_path = STAGE2_TRACES_DIR / ds_name / score_fname
        if not tr_rows or not sc_path.is_file():
            confirmatory_results[label] = {"cohort": label, "status": "MISSING_TRACES_OR_SCORES"}
            continue
        sc_map = _load_score_map(sc_path)
        b = _cohort_to_paths_and_splits(p_rows, k_rows, tr_rows, sc_map, k_max=8, het_interleave=het_flag)
        bundles_cache[label] = b
        confirmatory_results[label] = evaluate_confirmatory_cohort(
            label,
            b,
            tau_grid=tau_grid,
            m_hyp=m_hyp,
            het_tier1_agree=het_flag,
            k_max=8,
            mde_pp=float(t9_cfg["mde_c100_pp"]),
        )
        if len(b["paths"]) >= 16:
            bk8 = simulate_workload(b["paths"], policy="Fixed_K8", scheduler="ProblemAsync_SlotSteal", conc=8)
            r_sync = simulate_workload(b["paths"], policy="Full_PACT", scheduler="TierSync_Block6", conc=8)
            r_async = simulate_workload(b["paths"], policy="Full_PACT", scheduler="ProblemAsync_SlotSteal", conc=8)
            queue_replay[label] = {
                "checkpoints": "2->4->8",
                "tau_ref": 0.6368,
                "block6_speedup_c8_pct": round(100.0 * (r_sync["prob_per_hr"] - bk8["prob_per_hr"]) / max(1e-9, bk8["prob_per_hr"]), 2),
                "async_speedup_c8_pct": round(100.0 * (r_async["prob_per_hr"] - bk8["prob_per_hr"]) / max(1e-9, bk8["prob_per_hr"]), 2),
                "async_util_c8_pct": r_async["slot_utilization_pct"],
            }

    # K=16, 32 Horizon Extension
    k32_ids = manifest["k32_extension_ids"]
    hi_paths: list[list[dict[str, Any]]] = []
    lo_paths: list[list[dict[str, Any]]] = []
    k32_tr_path = STAGE2_TRACES_DIR / "K32_Extension" / "traces_k32.jsonl"
    k32_sc_path = STAGE2_TRACES_DIR / "K32_Extension" / "qwen_prm_scores.jsonl"
    if k32_tr_path.is_file() and k32_sc_path.is_file():
        m_info = manifest["datasets"]["Math_Omni_Disjoint"]
        m_probs = {r["problem_id"]: r for r in load_jsonl(Path(m_info["problems_path"]))}
        m_keys = load_jsonl(Path(m_info["answer_key_path"]))
        k8_trs = load_jsonl(STAGE2_TRACES_DIR / "Math_Omni_Disjoint" / "traces_k8.jsonl")
        k32_trs = load_jsonl(k32_tr_path)
        sc_m = {**_load_score_map(STAGE2_TRACES_DIR / "Math_Omni_Disjoint" / "qwen_prm_scores.jsonl"), **_load_score_map(k32_sc_path)}
        hi_set = set(k32_ids["high_roi_hard_math"])
        lo_set = set(k32_ids["low_roi_easy_math"])
        hi_probs = [m_probs[pid] for pid in k32_ids["high_roi_hard_math"] if pid in m_probs]
        lo_probs = [m_probs[pid] for pid in k32_ids["low_roi_easy_math"] if pid in m_probs]
        comb_trs = [r for r in [*k8_trs, *k32_trs] if r["problem_id"] in (hi_set | lo_set)]
        hi_paths = _cohort_to_paths_and_splits(hi_probs, m_keys, comb_trs, sc_m, k_max=32, het_interleave=True)["paths"]
        lo_paths = _cohort_to_paths_and_splits(lo_probs, m_keys, comb_trs, sc_m, k_max=32, het_interleave=True)["paths"]

    k32_res = evaluate_k32_horizon_extension(hi_paths, lo_paths)
    fig_paths = make_figure_stage2(confirmatory_results, k32_res)

    # Pooled 5-cohort Stage-2 meta-test over strictly out-of-sample eval splits (disjoint cohorts)
    pooled_meta: dict[str, Any] = {}
    distinct_labels = [
        "Math_Omni_Disjoint_QwenPRM",
        "Homogeneous_Qwen36_35B",
        "CrossModel_GLM53_MiniMaxM31",
        "Open_MultiHop_QA_Hotpot",
        "Science_MCQ_MMLU_Pro",
    ]
    ready_labels = [lb for lb in distinct_labels if confirmatory_results.get(lb, {}).get("status") == "OK"]
    if ready_labels:
        for bkey in (*[f"{bf:.2f}x" for bf in (0.55, 0.65, 0.75, 0.85)], "unconstrained"):
            pooled_meta[bkey] = {}
            for al_key in ("0.10", "0.15"):
                p_gids: list[str] = []
                p_vec: list[bool] = []
                rk_vec: list[bool] = []
                rku_vec: list[bool] = []
                for lb in ready_labels:
                    ep = confirmatory_results[lb]["by_budget"][bkey][al_key].get("_eval_pair", {})
                    p_gids.extend(ep.get("gids", []))
                    p_vec.extend(ep.get("pact_c", []))
                    rk_vec.extend(ep.get("rk_c", []))
                    rku_vec.extend(ep.get("rk_unif_c", []))
                if p_vec:
                    arr_p = np.asarray(p_vec, dtype=bool)
                    arr_rk = np.asarray(rk_vec, dtype=bool)
                    arr_rku = np.asarray(rku_vec, dtype=bool)
                    pm_rk = _paired_diff_summary(p_gids, arr_rk, arr_p, n_boot=1000, seed=42, scale=100.0)
                    pm_rku = _paired_diff_summary(p_gids, arr_rku, arr_p, n_boot=1000, seed=42, scale=100.0)
                    pool_mde = compute_powered_mde_pp(len(p_vec))
                    pact_c100_m = round(100.0 * float(np.mean(arr_p)), 2)
                    rk_c100_m = round(100.0 * float(np.mean(arr_rk)), 2)
                    pooled_meta[bkey][al_key] = {
                        "n_eval_pooled": len(p_vec),
                        "cohorts_included": ready_labels,
                        "powered_mde_80pct_pp": pool_mde,
                        "pact_c100": pact_c100_m,
                        "rk_disjoint_c100": rk_c100_m,
                        "rk_uniform_c100": round(100.0 * float(np.mean(arr_rku)), 2),
                        "pact_minus_rk_disjoint": pm_rk,
                        "pact_minus_rk_uniform": pm_rku,
                        "verdict": _classify_verdict(
                            pact_c100_m,
                            rk_c100_m,
                            pm_rk,
                            effective_mde_pp=max(float(t9_cfg["mde_c100_pp"]), pool_mde),
                        ),
                    }

    # Strip internal _eval_pair vectors before writing compact JSON report
    for res in confirmatory_results.values():
        if isinstance(res, dict) and "by_budget" in res:
            for bdict in res["by_budget"].values():
                for cdict in bdict.values():
                    if isinstance(cdict, dict):
                        cdict.pop("_eval_pair", None)

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "protocol_lock_utc": lock["locked_utc"],
        "tau_grid": [round(float(x), 6) for x in tau_grid],
        "checkpoints_k8": [2, 4, 6, 8],
        "checkpoints_k32_dyadic": [2, 4, 8, 16, 32],
        "mde_audit": {
            "practical_target_pp": float(t9_cfg["mde_c100_pp"]),
            "batch5_n250_80pct_pp": compute_powered_mde_pp(250),
            "secondary_n100_80pct_pp": compute_powered_mde_pp(100),
            "pooled_n650_80pct_pp": compute_powered_mde_pp(650),
        },
        "confirmatory_results": confirmatory_results,
        "pooled_5cohort_meta_eval": pooled_meta,
        "queue_replay_c8": queue_replay,
        "k32_horizon_extension": k32_res,
        "figure_paths": fig_paths,
    }
    (STAGE2_OUT_DIR / "stage2_confirmatory_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    mde_b5 = compute_powered_mde_pp(250)
    mde_sec = compute_powered_mde_pp(100)
    mde_pool = compute_powered_mde_pp(650)
    md = [
        "# WP-17 Round 3 / T9 冻结验证总报告",
        "",
        f"- **严格遵循 T5 锁定协议**：`{lock['locked_utc']}`（`M={m_hyp}`, 检查点 `2→4→6→8`, `δ={t9_cfg['delta']}`, 实用效应界 `{t9_cfg['mde_c100_pp']:.2f}pp`；80% 功效 MDE：`Batch5(N=250)={mde_b5:.2f}pp` / `副队列(N=100)={mde_sec:.2f}pp` / `合并(N=650)={mde_pool:.2f}pp`）",
        "",
        "## 1. 跨领域、跨模型、同质与跨架构验证器确认性对比 (`0.75x`, `α=0.15`, 检查点 `2→4→6→8`)",
        "",
        "| 队列 & 验证器 | `N_cal (RK独立) / N_eval` | `0.75x` Full-PACT / RK(独立) / RK(均权全Cal) | Δ(vs RK独立) [95% CI] | 选中τ / UCB / 风险(错/接) / 状态 | 分层打乱 Δ | 判定 | `C_V−C_S` 停机差 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, res in confirmatory_results.items():
        if res.get("status") != "OK":
            md.append(f"| `{label}` | - | `{res.get('status')}` | - | - | - | - | - |")
            continue
        cell = res["by_budget"]["0.75x"]["0.15"]
        ci = cell["pact_minus_random_ci"]
        risk_str = "NA" if cell["full_pact_risk_pct"] is None else f"{cell['full_pact_risk_pct']:.2f}%"
        ucb_str = "NA" if cell["full_pact_cal_ucb_pct"] is None else f"{cell['full_pact_cal_ucb_pct']:.1f}%"
        tau_str = "-" if cell["full_pact_chosen_tau"] is None else f"{cell['full_pact_chosen_tau']:.4f}"
        err_acc = f"{cell['full_pact_n_err']}/{cell['full_pact_n_acc']}"
        md.append(
            f"| `{label}` | `{res['n_cal']} ({cell['random_k_disjoint_n_cal']}) / {res['n_eval']}` | **{cell['full_pact_feasible_c100']:.2f}** / {cell['random_k_feasible_c100']:.2f} / {cell['random_k_uniform_full_cal_c100']:.2f} | "
            f"{ci['diff_B_minus_A']:+.2f} [{ci['ci_low']:+.1f},{ci['ci_high']:+.1f}] | `{tau_str}` / {ucb_str} / {risk_str} ({err_acc}) / `{cell['full_pact_status']}` | {cell['within_stratum_shuffle_delta']} | `{cell['verdict']}` | "
            f"{res['stopping_signed_diff_tau6368_pp']:+.2f}pp |"
        )
    if pooled_meta.get("0.75x", {}).get("0.15"):
        pm = pooled_meta["0.75x"]["0.15"]
        pci = pm["pact_minus_rk_disjoint"]
        md.append(
            f"| **`Pooled_5Cohorts_Meta`** | `total eval={pm['n_eval_pooled']}` | **{pm['pact_c100']:.2f}** / {pm['rk_disjoint_c100']:.2f} / {pm['rk_uniform_c100']:.2f} | "
            f"**{pci['diff_B_minus_A']:+.2f} [{pci['ci_low']:+.1f},{pci['ci_high']:+.1f}]** | `80% MDE={pm['powered_mde_80pct_pp']:.2f}pp` | - | `{pm['verdict']}` | - |"
        )

    md.extend(
        [
            "",
            "## 2. `K=2 → 4 → 8 → 16 → 32` 长时程外推曲线（二进检查点 `2^t`；无门控 Raw Acc vs 有门控 Full-K C100 解耦）",
            "",
            "| 组别 | `K` (检查点) | Raw Maj Acc (%) | Raw HasAns (%) | Full-K Gate Acc (%) | Full-K C100 | Full-PACT C100 | Exact-Stop Tok / Full Tok | `(C_V - C_S)/C_H` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for kname, rows in k32_res.items():
        for r in rows:
            ck_str = "→".join(str(c) for c in r["checkpoints"])
            md.append(
                f"| `{kname}` | `{r['k']}` (`{ck_str}`) | {r['raw_maj_acc_pct']:.2f} | {r['raw_has_ans_pct']:.2f} | {r['full_k_acc_pct']:.2f} | {r['full_k_c100']:.2f} | **{r['full_pact_c100']:.2f}** | "
                f"{r['exact_tok']:.0f} / {r['full_tok']:.0f} | {r['vote_minus_exact_pct']:+.2f}pp |"
            )

    md.extend(
        [
            "",
            "## 3. `C=8` 队列重放验证（`τ=0.6368`, 检查点 `2→4→8`）",
            "",
            "| 队列 | `TierSync_Block6` 加速 | `ProblemAsync_SlotSteal` 加速 | 异步槽位利用率 |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for qlabel, qr in queue_replay.items():
        md.append(
            f"| `{qlabel}` | {qr['block6_speedup_c8_pct']:+.2f}% | **{qr['async_speedup_c8_pct']:+.2f}%** | {qr['async_util_c8_pct']:.2f}% |"
        )

    (STAGE2_OUT_DIR / "STAGE2_CONFIRMATORY_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[wp17-stage2-eval] COMPLETE in {payload['elapsed_s']}s -> {STAGE2_OUT_DIR}", flush=True)


if __name__ == "__main__":
    _ = hashlib.sha256
    main()
