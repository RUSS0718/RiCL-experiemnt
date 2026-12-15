"""Layer 3 G1 Suite: External B1-B4 Baselines, S_Odd8, Paired Frontier, A/B Lock & 4 Figures.

Strictly offline (0 API / 0 GPU) and strictly read-only on frozen baselines.
Outputs under ``results/pact_wp18/issue85_p1_dev/``:
  - ``baseline_registry.json``
  - ``paired_frontier.json``
  - ``selection_log.json``
  - ``figures/fig1_risk_cost_frontier.{pdf,png}``
  - ``figures/fig2_m1_four_cell_intervention.{pdf,png}``
  - ``figures/fig3_prefix_reachability_and_m2_m3.{pdf,png}``
  - ``figures/fig4_loso_and_pzs_robustness.{pdf,png}``
  - ``LAYER3_G1_REPORT.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")

import argparse
import datetime as dt
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    audit_case_logprobs_availability,
    calibrate_conformal_thinking_split,
    compute_monotone_upper_concave_hull,
    evaluate_conformal_thinking_p0,
    evaluate_f2r_native_p0,
    evaluate_next_sample_batch_alloc_p0,
    evaluate_next_sample_stream_p0,
    evaluate_odd_layer_certificate_for_s_p0,
    evaluate_odd_layer_certificate_p0,
    evaluate_random_k_independent_weights,
    evaluate_reas_native_k1_p0,
    precompute_prefix_grid_states,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_18_1_mainline_offline import (
    _assemble_k_tensors,
    _make_group_split_positions,
    _sample_random_ks_by_gid,
    _uniform_mixture_for_budget,
)
from scripts.run_wp18_issue85_b2_b3 import _eval_split_full_and_cond
from scripts.run_wp18_issue85_p0_audit import _write_json
from scripts.run_wp18_issue85_p1_dev import (
    DEVMATH_COHORTS,
    OUT_DIR,
    build_p0_arm_suite,
    load_devmath711_strict,
)
from scripts.wp17_common import load_all_diagnostic_cohorts

ALPHA = 0.15
CAP_FRAC = 0.65

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "savefig.dpi": 300,
    }
)


def _eval_ltt_arm_across_splits(
    arm: Mapping[str, Any],
    base_s_arm: Mapping[str, Any],
    split_pairs: list[tuple[str, np.ndarray, np.ndarray]],
    full_k8_tok: np.ndarray,
    *,
    n_hypotheses: int,
    budget_frac: float = CAP_FRAC,
) -> dict[str, Any]:
    rows = [
        _eval_split_full_and_cond(
            arm,
            base_s_arm,
            ci,
            ei,
            full_k8_tok,
            alpha=ALPHA,
            budget_frac=budget_frac,
            n_hypotheses=n_hypotheses,
        )
        for _tag, ci, ei in split_pairs
    ]
    feas = [r for r in rows if r["feasible"]]
    risks = [float(r["cond_risk_pct"]) for r in feas if r["cond_risk_pct"] is not None]
    fails: dict[str, int] = {}
    for r in rows:
        if not r["feasible"]:
            st = str(r["status"])
            fails[st] = fails.get(st, 0) + 1
    return {
        "n_splits_or_folds": len(rows),
        "n_feasible": len(feas),
        "failures": fails,
        "full_service_mean_c100": round(float(np.mean([r["full_service_c100"] for r in rows])), 4),
        "full_service_mean_tok": round(float(np.mean([r["full_service_tok"] for r in rows])), 1),
        "cond_feasible_mean_c100": round(float(np.mean([r["cond_c100"] for r in feas])), 4) if feas else None,
        "cond_feasible_mean_risk_pct": round(float(np.mean(risks)), 4) if risks else None,
        "cond_feasible_mean_tok": round(float(np.mean([r["mean_tok"] for r in feas])), 1) if feas else None,
        "per_split": [
            {
                "feasible": r["feasible"],
                "status": r["status"],
                "chosen_idx": r["chosen_idx"],
                "full_service_c100": round(r["full_service_c100"], 4),
                "c100": round(r["cond_c100"], 4),
                "mean_tok": round(r["mean_tok"], 1),
                "risk_pct": r["cond_risk_pct"],
                "ev_y_list": r["ev_y_list"],
                "ev_tok_list": r["ev_tok_list"],
            }
            for r in rows
        ],
    }


def _eval_unfiltered_arm(
    vec_arm: Mapping[str, Any],
    split_pairs: list[tuple[str, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    acc = np.asarray(vec_arm["acc"], dtype=bool)
    corr = np.asarray(vec_arm["corr"], dtype=bool)
    tok = np.asarray(vec_arm["tok"], dtype=np.float64)
    c100s, covs, risks, toks = [], [], [], []
    for _tag, _ci, ei in split_pairs:
        ea = acc[ei]
        ec = corr[ei]
        et = tok[ei]
        na = int(np.sum(ea))
        ny = int(np.sum(ea & ec))
        c100s.append(100.0 * ny / max(1, len(ei)))
        covs.append(100.0 * na / max(1, len(ei)))
        risks.append(100.0 * (na - ny) / na if na > 0 else 0.0)
        toks.append(float(np.mean(et)))
    return {
        "n_splits_or_folds": len(split_pairs),
        "n_feasible": len(split_pairs),
        "full_service_mean_c100": round(float(np.mean(c100s)), 4),
        "full_service_mean_tok": round(float(np.mean(toks)), 1),
        "cond_feasible_mean_c100": round(float(np.mean(c100s)), 4),
        "cond_feasible_mean_risk_pct": round(float(np.mean(risks)), 4),
        "cond_feasible_mean_cov_pct": round(float(np.mean(covs)), 4),
        "cond_feasible_mean_tok": round(float(np.mean(toks)), 1),
    }


def _paired_comparison(
    ref_summary: Mapping[str, Any],
    other_summary: Mapping[str, Any],
) -> dict[str, Any]:
    ref_sp = ref_summary["per_split"]
    oth_sp = other_summary["per_split"]
    full_diffs: list[float] = []
    joint_dc: list[float] = []
    joint_tok_ratio: list[float] = []
    q_rates: list[float] = []
    ref_wins_full = 0
    ref_wins_joint = 0

    for rs, os_ in zip(ref_sp, oth_sp, strict=True):
        dc_full = float(rs["full_service_c100"]) - float(os_["full_service_c100"])
        full_diffs.append(dc_full)
        if dc_full > 1e-9:
            ref_wins_full += 1
        if rs["feasible"] and os_["feasible"]:
            dc_j = float(rs["c100"]) - float(os_["c100"])
            joint_dc.append(dc_j)
            if dc_j > 1e-9:
                ref_wins_joint += 1
            joint_tok_ratio.append(float(rs["mean_tok"]) / max(1.0, float(os_["mean_tok"])))
            ya = np.asarray(rs["ev_y_list"], dtype=bool)
            yb = np.asarray(os_["ev_y_list"], dtype=bool)
            if len(ya) == len(yb) and len(ya) > 0:
                q_rates.append(float(np.mean(ya != yb)))

    return {
        "n_splits": len(ref_sp),
        "jointly_feasible": len(joint_dc),
        "full_service_delta_c100_pp": round(float(np.mean(full_diffs)), 4),
        "full_service_ref_wins": ref_wins_full,
        "joint_delta_c100_pp": round(float(np.mean(joint_dc)), 4) if joint_dc else None,
        "joint_ref_wins": ref_wins_joint,
        "joint_tok_ratio_ref_over_other": round(float(np.mean(joint_tok_ratio)), 5) if joint_tok_ratio else None,
        "mean_discordant_q": round(float(np.mean(q_rates)), 4) if q_rates else None,
    }


def _strip_vectors(arm_dict: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(arm_dict)
    if "per_split" in out:
        out["per_split"] = [
            {k: v for k, v in sp.items() if k not in ("ev_y_list", "ev_acc_list", "ev_tok_list")}
            for sp in out["per_split"]
        ]
    return out


def _precompute_external_pool_arms(
    pool: dict[str, Any],
    suite: dict[str, Any],
) -> dict[str, Any]:
    paths = pool["paths"]
    scores = pool["scores"]
    pids = pool["pids"]
    refs = pool["refs"]
    gids = pool["gids"]
    taus_h8 = suite["taus_h8"]
    base_s = suite["arms"]["Stable"]

    s_odd8 = evaluate_odd_layer_certificate_for_s_p0(
        paths, scores, taus_h8, horizon=8, pids=pids, refs=refs, needs_audit_policy="keep_orig", base_s_arm=base_s
    )
    if s_odd8["integrity"]["output_mismatches"] != 0:
        raise AssertionError(f"S_Odd8 produced non-zero output mismatches: {s_odd8['integrity']}")

    odd8_p = evaluate_odd_layer_certificate_p0(
        paths, scores, taus_h8, horizon=8, pids=pids, refs=refs, needs_audit_policy="keep_orig"
    )
    if odd8_p["integrity"]["output_mismatches"] != 0:
        raise AssertionError(f"Odd8 produced non-zero output mismatches: {odd8_p['integrity']}")

    pre_h8 = precompute_prefix_grid_states(paths, scores, (2, 4, 6, 8), 8, cluster_mode="v2_online", angle_mode="strict")
    common_kw = {"pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}
    f2r2_nat = evaluate_f2r_native_p0(paths, gids, scores, m_repeat=2, horizon=8, batch_size=2, **common_kw)
    f2r3_nat = evaluate_f2r_native_p0(paths, gids, scores, m_repeat=3, horizon=8, batch_size=2, **common_kw)
    reas_k1 = evaluate_reas_native_k1_p0(paths, scores, taus_h8, horizon=8, **common_kw)
    ct_grid = evaluate_conformal_thinking_p0(paths, scores, (2, 4, 6, 8), taus_h8, horizon=8, **common_kw)
    ns_stream = evaluate_next_sample_stream_p0(paths, scores, (2, 4, 6, 8), horizon=8, precomputed=pre_h8, **common_kw)
    return {
        "s_odd8": s_odd8,
        "odd8_p": odd8_p,
        "pre_h8": pre_h8,
        "f2r2_nat": f2r2_nat,
        "f2r3_nat": f2r3_nat,
        "reas_k1": reas_k1,
        "ct_grid": ct_grid,
        "ns_stream": ns_stream,
    }


def _collect_all_arms_for_pool(
    pool: dict[str, Any],
    suite: dict[str, Any],
    ext_pre: Mapping[str, Any],
    split_pairs: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    b2_block: Mapping[str, Any] | None = None,
    is_loso: bool = False,
    n_hyp_grid: int = 80,
) -> dict[str, Any]:
    paths = pool["paths"]
    scores = pool["scores"]
    pids = pool["pids"]
    refs = pool["refs"]
    gids = pool["gids"]
    taus_h8 = suite["taus_h8"]
    full_k8_tok = suite["full_k8_tok_vec"]
    base_s = suite["arms"]["Stable"]

    s_odd8 = ext_pre["s_odd8"]
    odd8_p = ext_pre["odd8_p"]
    pre_h8 = ext_pre["pre_h8"]
    f2r2_nat = ext_pre["f2r2_nat"]
    f2r3_nat = ext_pre["f2r3_nat"]
    reas_k1 = ext_pre["reas_k1"]
    ct_grid = ext_pre["ct_grid"]
    ns_stream = ext_pre["ns_stream"]
    common_kw = {"pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}

    arms_eval: dict[str, Any] = {}
    for nm in (
        "Stable",
        "P",
        "K2_then_Exact8",
        "K6",
        "ReASC_LTT",
        "K2_then_Exact6",
        "K4",
        "K8",
        "ASC_LTT",
        "ESC_LTT",
        "F2R2_LTT",
        "F2R3_LTT",
    ):
        arms_eval[nm] = _eval_ltt_arm_across_splits(
            suite["arms"][nm], base_s, split_pairs, full_k8_tok, n_hypotheses=n_hyp_grid
        )

    arms_eval["S_Odd8"] = _eval_ltt_arm_across_splits(
        s_odd8, base_s, split_pairs, full_k8_tok, n_hypotheses=n_hyp_grid
    )
    arms_eval["Odd8"] = _eval_ltt_arm_across_splits(
        odd8_p, base_s, split_pairs, full_k8_tok, n_hypotheses=n_hyp_grid
    )
    arms_eval["ReASC_native_k1_LTT"] = _eval_ltt_arm_across_splits(
        reas_k1["ltt"], base_s, split_pairs, full_k8_tok, n_hypotheses=n_hyp_grid
    )
    arms_eval["NextSample_StreamMarginal_LTT"] = _eval_ltt_arm_across_splits(
        ns_stream, base_s, split_pairs, full_k8_tok, n_hypotheses=n_hyp_grid
    )
    arms_eval["CT_SelectiveRisk_LTT"] = _eval_ltt_arm_across_splits(
        ct_grid, base_s, split_pairs, full_k8_tok, n_hypotheses=n_hyp_grid
    )
    # Single-arm native M=40 audit references + matched-M dual-threshold alias check
    arms_eval["NextSample_StreamMarginal_nativeM40"] = _eval_ltt_arm_across_splits(
        ns_stream, base_s, split_pairs, full_k8_tok, n_hypotheses=int(ns_stream["n_hypotheses"])
    )
    arms_eval["CT_SelectiveRisk_nativeM40"] = _eval_ltt_arm_across_splits(
        ct_grid, base_s, split_pairs, full_k8_tok, n_hypotheses=int(ct_grid["n_hypotheses"])
    )
    arms_eval["DualThr_LTT_matchedM"] = _eval_ltt_arm_across_splits(
        ct_grid, base_s, split_pairs, full_k8_tok, n_hypotheses=n_hyp_grid
    )

    # Quarantined CT_MarginalError_LTT (risk denominator = N_total)
    marg_rows = []
    for _tag, ci, ei in split_pairs:
        b_cal = CAP_FRAC * float(np.mean(full_k8_tok[ci]))
        b_eval = CAP_FRAC * float(np.mean(full_k8_tok[ei]))
        ct_sp = calibrate_conformal_thinking_split(ct_grid, ci, ei, alpha=ALPHA, budget_cap=b_cal)
        mr = ct_sp["CT_MarginalError_LTT"]
        within = True if not mr["certified"] else bool(mr["mean_tok"] <= b_eval + 1e-6)
        feas = bool(mr["certified"] and within)
        marg_rows.append(
            {
                "feasible": feas,
                "status": "FEASIBLE" if feas else ("EVAL_OVER_BUDGET" if mr["certified"] else "UNCERTIFIED_RISK"),
                "chosen_idx": mr["chosen_idx"],
                "full_service_c100": float(mr["correct_per_100"]) if feas else 0.0,
                "c100": float(mr["correct_per_100"]),
                "mean_tok": float(mr["mean_tok"]),
                "risk_pct": (100.0 * mr["conditional_risk"]) if mr["conditional_risk"] is not None else None,
                "marginal_error_pct": 100.0 * float(mr["marginal_error_rate"]),
                "ev_y_list": [],
                "ev_tok_list": [],
            }
        )
    marg_feas = [r for r in marg_rows if r["feasible"]]
    marg_risks = [float(r["risk_pct"]) for r in marg_feas if r["risk_pct"] is not None]
    arms_eval["CT_MarginalError_LTT"] = {
        "n_splits_or_folds": len(marg_rows),
        "n_feasible": len(marg_feas),
        "full_service_mean_c100": round(float(np.mean([r["full_service_c100"] for r in marg_rows])), 4),
        "full_service_mean_tok": round(float(np.mean([r["mean_tok"] if r["feasible"] else 0.0 for r in marg_rows])), 1),
        "cond_feasible_mean_c100": round(float(np.mean([r["c100"] for r in marg_feas])), 4) if marg_feas else None,
        "cond_feasible_mean_risk_pct": round(float(np.mean(marg_risks)), 4) if marg_risks else None,
        "cond_feasible_mean_marginal_error_pct": round(float(np.mean([r["marginal_error_pct"] for r in marg_feas])), 4) if marg_feas else None,
        "cond_feasible_mean_tok": round(float(np.mean([r["mean_tok"] for r in marg_feas])), 1) if marg_feas else None,
    }

    # Random_K_preset vs Random_K_indep_weights (0.65x)
    k_tensors_h8 = suite["k_tensors_h8"]
    preset_w = _uniform_mixture_for_budget(CAP_FRAC)
    rk_preset_rows = []
    rk_indep_rows = []
    for sp_i, (_tag, ci, ei) in enumerate(split_pairs):
        ks = _sample_random_ks_by_gid(gids, preset_w, seed=5000 + sp_i)
        r_acc, r_corr, r_tok = _assemble_k_tensors(k_tensors_h8, ks)
        rk_preset_rows.append(
            _eval_split_full_and_cond(
                {"acc": r_acc, "corr": r_corr, "tok": r_tok},
                base_s,
                ci,
                ei,
                full_k8_tok,
                n_hypotheses=n_hyp_grid,
            )
        )
        ri = evaluate_random_k_independent_weights(
            k_tensors_h8,
            gids,
            ci,
            ei,
            full_k8_tok,
            alpha=ALPHA,
            budget_frac=CAP_FRAC,
            n_hypotheses=n_hyp_grid,
            seed=7000 + sp_i,
        )
        rk_indep_rows.append(
            {
                "feasible": bool(ri["feasible"]),
                "status": "FEASIBLE" if ri["feasible"] else ("EVAL_OVER_BUDGET" if ri["certified"] else "UNCERTIFIED_RISK"),
                "chosen_idx": ri["chosen_idx"],
                "full_service_c100": float(ri["correct_per_100"]) if ri["feasible"] else 0.0,
                "full_service_tok": float(ri["mean_tok"]) if ri["feasible"] else 0.0,
                "cond_c100": float(ri["correct_per_100"]),
                "cond_risk_pct": (100.0 * float(ri["conditional_risk"])) if ri["conditional_risk"] is not None else None,
                "mean_tok": float(ri["mean_tok"]),
                "ev_y_list": (np.asarray(ri["ev_acc"], dtype=bool) & np.asarray(ri["ev_corr"], dtype=bool)).astype(int).tolist() if ri["feasible"] else np.zeros(len(ei), dtype=int).tolist(),
                "ev_tok_list": [round(float(x), 1) for x in ri["ev_tok"].tolist()] if ri["feasible"] else [0.0] * len(ei),
            }
        )

    for rk_name, rk_rows in (("Random_K_preset", rk_preset_rows), ("Random_K_indep_weights", rk_indep_rows)):
        rf = [r for r in rk_rows if r["feasible"]]
        rr = [float(r["cond_risk_pct"]) for r in rf if r["cond_risk_pct"] is not None]
        arms_eval[rk_name] = {
            "n_splits_or_folds": len(rk_rows),
            "n_feasible": len(rf),
            "full_service_mean_c100": round(float(np.mean([r["full_service_c100"] for r in rk_rows])), 4),
            "full_service_mean_tok": round(float(np.mean([r["full_service_tok"] for r in rk_rows])), 1),
            "cond_feasible_mean_c100": round(float(np.mean([r["cond_c100"] for r in rf])), 4) if rf else None,
            "cond_feasible_mean_risk_pct": round(float(np.mean(rr)), 4) if rr else None,
            "cond_feasible_mean_tok": round(float(np.mean([r["mean_tok"] for r in rf])), 1) if rf else None,
            "per_split": [
                {
                    "feasible": r["feasible"],
                    "status": r["status"],
                    "chosen_idx": r["chosen_idx"],
                    "full_service_c100": round(r["full_service_c100"], 4),
                    "c100": round(r["cond_c100"], 4),
                    "mean_tok": round(r["mean_tok"], 1),
                    "risk_pct": r["cond_risk_pct"],
                    "ev_y_list": r["ev_y_list"],
                    "ev_tok_list": r["ev_tok_list"],
                }
                for r in rk_rows
            ],
        }

    # Batch-quarantined NextSample_BatchAlloc (not evaluated in LOSO if redundant, runs cleanly in splits_20)
    if not is_loso:
        nsb_rows = []
        for _tag, ci, ei in split_pairs:
            br = evaluate_next_sample_batch_alloc_p0(
                paths,
                scores,
                taus_h8,
                ci,
                ei,
                full_k8_tok,
                budget_frac=CAP_FRAC,
                alpha=ALPHA,
                horizon=8,
                precomputed=pre_h8,
                **common_kw,
            )
            nsb_rows.append(br)
        nb_f = [r for r in nsb_rows if r["feasible"]]
        arms_eval["NextSample_BatchAlloc"] = {
            "n_splits_or_folds": len(nsb_rows),
            "n_feasible": len(nb_f),
            "full_service_mean_c100": round(float(np.mean([r["correct_per_100"] if r["feasible"] else 0.0 for r in nsb_rows])), 4),
            "full_service_mean_tok": round(float(np.mean([r["mean_tok"] if r["feasible"] else 0.0 for r in nsb_rows])), 1),
            "cond_feasible_mean_c100": round(float(np.mean([r["correct_per_100"] for r in nb_f])), 4) if nb_f else None,
            "cond_feasible_mean_risk_pct": round(float(np.mean([100.0 * r["conditional_risk"] for r in nb_f if r["conditional_risk"] is not None])), 4) if nb_f else None,
            "cond_feasible_mean_tok": round(float(np.mean([r["mean_tok"] for r in nb_f])), 1) if nb_f else None,
        }

    # Unfiltered native baselines (no LTT certification)
    arms_eval["F2R2_native"] = _eval_unfiltered_arm(f2r2_nat, split_pairs)
    arms_eval["F2R3_native"] = _eval_unfiltered_arm(f2r3_nat, split_pairs)
    arms_eval["ReASC_native_k1"] = {
        **_eval_unfiltered_arm(reas_k1["unfiltered"], split_pairs),
        "k1_exit_count_total": int(reas_k1["unfiltered"]["k1_exit_count"]),
    }

    # Merge B2 supervised & S+C results if provided
    if b2_block is not None:
        for nm in (
            "S+C",
            "B2_DifficultyOnly",
            "B2_PredContinueCorrect",
            "B2_DirectNetUtility",
            "S_TruncOnly_K4",
            "S_EqualCalls_Shuffle_mean30",
            "S_EqualCost_Shuffle_mean30",
        ):
            if nm in b2_block:
                arms_eval[nm] = dict(b2_block[nm])

    # S_Odd8 lossless diagnostics relative to P & Stable (strictly jointly feasible splits)
    s_odd_int = s_odd8["integrity"]
    s_odd_at_s_toks = [
        float(np.mean(s_odd8["tok"][sp["chosen_idx"], ei]))
        for sp, (_tag, _ci, ei) in zip(arms_eval["Stable"]["per_split"], split_pairs, strict=True)
        if sp["feasible"] and sp["chosen_idx"] >= 0
    ]
    joint_so_p = [
        (float(np.mean(s_odd8["tok"][sp_s["chosen_idx"], ei])), float(sp_p["mean_tok"]))
        for sp_s, sp_p, (_tag, _ci, ei) in zip(
            arms_eval["Stable"]["per_split"], arms_eval["P"]["per_split"], split_pairs, strict=True
        )
        if sp_s["feasible"] and sp_s["chosen_idx"] >= 0 and sp_p["feasible"]
    ]
    s_odd_over_p_ratio = (
        round(float(np.mean([so / max(1.0, pt) for so, pt in joint_so_p])), 5)
        if joint_so_p
        else None
    )

    return {
        "arms": arms_eval,
        "s_odd8_integrity": s_odd_int,
        "s_odd8_mean_tok_at_S_working_point": round(float(np.mean(s_odd_at_s_toks)), 1) if s_odd_at_s_toks else None,
        "s_odd8_over_P_token_ratio": s_odd_over_p_ratio,
        "odd8_p_integrity": odd8_p["integrity"],
        "f2r2_native_meta": f2r2_nat["meta"],
        "f2r3_native_meta": f2r3_nat["meta"],
        "reas_native_k1_exit_count": int(reas_k1["unfiltered"]["k1_exit_count"]),
    }


def _build_baseline_registry(case_audit: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = [
        ("Stable", "ours_main", "adapted_unified", "WP-18 P0 unified 1-step stable policy (S)", "n_accepted", False, 80, "Primary candidate A when H2 does not replace S"),
        ("S_Odd8", "ours_lossless", "exact_lossless", "PACT odd-checkpoint lossless certificate for S (k=3,5,7)", "n_accepted", False, 80, "Decision/answer/correctness identical to Stable; reduces runtime tokens"),
        ("S+C", "ours_b2_sc", "cross_fitted", "Causal K4 cost-aware early-reject on S (5-fold GID CV inside cal)", "n_accepted", False, 80, "Evaluated by H2 LOSO gate"),
        ("P", "ours_legacy", "adapted_unified", "WP-16 baseline sequential policy P", "n_accepted", True, 80, "Historical baseline"),
        ("Odd8", "ours_lossless", "exact_lossless", "Lossless odd-checkpoint certificate for P", "n_accepted", True, 80, "Identical output to P"),
        ("K2_then_Exact8", "simple_exact", "adapted_unified", "K=2 heterogeneous accept then Exact-Stop up to H=8", "n_accepted", True, 80, "Permanent main comparator"),
        ("K6", "simple_exact", "adapted_unified", "Fixed horizon H=6 Exact-Stop", "n_accepted", True, 80, "Permanent main comparator"),
        ("K2_then_Exact6", "simple_exact", "adapted_unified", "K=2 heterogeneous accept then Exact-Stop up to H=6", "n_accepted", True, 80, "Compact-horizon comparator"),
        ("K4", "simple_exact", "adapted_unified", "Fixed horizon H=4 Exact-Stop", "n_accepted", True, 80, "Fixed small-budget comparator"),
        ("K8", "simple_exact", "adapted_unified", "Fixed horizon H=8 Exact-Stop", "n_accepted", True, 80, "High-cost exact baseline"),
        ("ASC_LTT", "external_adapted", "adapted_ltt", "Aggarwal et al. 2023 Dirichlet stopping + Fixed40 LTT", "n_accepted", True, 80, "Often 0 feasible at 0.65x cap"),
        ("ESC_LTT", "external_adapted", "adapted_ltt", "Li et al. 2024 window agreement stopping + Fixed40 LTT", "n_accepted", True, 80, "Equal-protocol LTT adaptation"),
        ("ReASC_LTT", "external_adapted", "adapted_ltt", "Kim et al. ACL 2026 Findings (unified K=2..8 start) + Fixed40 LTT", "n_accepted", True, 80, "Permanent main comparator"),
        ("ReASC_native_k1_LTT", "external_native_ltt", "native_k1_ltt", "Native two-stage ReASC (allows k=1 exit) + Fixed40 LTT", "n_accepted", True, 80, "Includes trace-1 PRM/scoring tokens"),
        ("ReASC_native_k1", "external_native_unfiltered", "native_k1", "Unfiltered native two-stage ReASC (no LTT risk certification)", "unfiltered_no_ltt", False, 0, "Not LTT-certified; excluded from B selection"),
        ("DualThr_LTT_matchedM", "external_adapted", "adapted_ltt", "Project dual-threshold heuristic alias identical to matched-M CT_SelectiveRisk_LTT", "n_accepted", False, 80, "Audit alias of matched-M CT_SelectiveRisk_LTT"),
        ("CT_SelectiveRisk_LTT", "external_conformal", "adapted_selective", "ConformalThinking (ICML 2026) dual-threshold under conditional selective risk (matched M)", "n_accepted", True, 80, "Calibrated at matched M (80/320) on identical 40-grid tensor"),
        ("CT_SelectiveRisk_nativeM40", "external_audit_ref", "native_m40_ref", "ConformalThinking single-arm native M=40 Bonferroni reference", "n_accepted", False, 40, "Audit-only single-arm M=40 reference"),
        ("CT_MarginalError_LTT", "external_quarantined", "marginal_risk_only", "ConformalThinking under marginal error P(Accept & Wrong)<=alpha", "N_total", False, 40, "Quarantined: marginal denominator incomparable to selective risk"),
        ("F2R2_LTT", "external_adapted", "adapted_ltt", "F2R (arXiv:2612.08857) m=2 stopping + Fixed40 PRM/LTT overlay", "n_accepted", True, 80, "Stream batch_size=2 billing"),
        ("F2R3_LTT", "external_adapted", "adapted_ltt", "F2R (arXiv:2612.08857) m=3 stopping + Fixed40 PRM/LTT overlay", "n_accepted", True, 80, "Stream batch_size=2 billing"),
        ("F2R2_native", "external_native_unfiltered", "native", "Native unfiltered F2R m=2 (no PRM threshold filter)", "unfiltered_no_ltt", False, 0, "No LTT risk certification"),
        ("F2R3_native", "external_native_unfiltered", "native", "Native unfiltered F2R m=3 (no PRM threshold filter)", "unfiltered_no_ltt", False, 0, "No LTT risk certification"),
        ("NextSample_StreamMarginal_LTT", "external_adapted", "adapted_streaming", "NextSample (arXiv:2612.10487) streaming marginal-gain stopping (matched M)", "n_accepted", True, 80, "Causal single-problem stream rule calibrated at matched M (80/320)"),
        ("NextSample_StreamMarginal_nativeM40", "external_audit_ref", "native_m40_ref", "NextSample streaming single-arm native M=40 Bonferroni reference", "n_accepted", False, 40, "Audit-only single-arm M=40 reference"),
        ("NextSample_BatchAlloc", "external_quarantined", "native_batch_budget", "NextSample native batch shared-budget greedy pair allocator", "n_accepted", False, 40, "Quarantined: couples batch problems under shared budget"),
        ("Random_K_preset", "simple_random", "preset_weights", "Random-K mixture with preset budget weights", "n_accepted", True, 80, "Preset weight control"),
        ("Random_K_indep_weights", "simple_random", "disjoint_weight_sel", "Random-K mixture with 40%/60% GID-disjoint weight selection & LTT cert", "n_accepted", True, 80, "Zero GID leakage random control"),
        ("B2_DifficultyOnly", "b2_supervised", "cross_fitted", "B2 pre-inference difficulty-tag metadata K4 early-reject controller", "n_accepted", True, 80, "Same 5-fold GID CV & LTT protocol"),
        ("B2_PredContinueCorrect", "b2_supervised", "cross_fitted", "B2 K4 P(Y_cont=1|h4) predictor K4 early-reject controller", "n_accepted", True, 80, "Same 5-fold GID CV & LTT protocol"),
        ("B2_DirectNetUtility", "b2_supervised", "cross_fitted", "B2 K4 direct Huber utility regression early-reject controller", "n_accepted", True, 80, "Same 5-fold GID CV & LTT protocol"),
        ("S_TruncOnly_K4", "b2_control", "heuristic", "Simple truncation-only rule (reject active K4 if n_trunc >= 1)", "n_accepted", False, 80, "Control for S+C"),
        ("CASE", "external_unrunnable", "unrunnable_cached", "CASE (EMNLP 2026 Findings 1983) requiring token logprobs", "n_accepted", False, 0, f"has_logprobs={case_audit['has_logprobs']}; requires open-weight API/logprobs"),
    ]
    return [
        {
            "arm_id": r[0],
            "category": r[1],
            "native_or_adapted": r[2],
            "paper_ref": r[3],
            "risk_denominator": r[4],
            "eligible_for_B_selection": r[5],
            "natural_n_hypotheses": r[6],
            "notes": r[7],
        }
        for r in rows
    ]


def _save_fig_dual(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def _render_figures(
    fig_dir: Path,
    p_m80: Mapping[str, Any],
    p_m320: Mapping[str, Any],
    loso_m80: Mapping[str, Any],
    pzs_m80: Mapping[str, Any],
    m1_res: Mapping[str, Any],
    m2_res: Mapping[str, Any],
    m3_res: Mapping[str, Any],
    m4_res: Mapping[str, Any],
) -> list[str]:
    saved: list[str] = []

    # Figure 1: Full-service risk-cost frontier & M=80 vs M=320 comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    plot_arms = [
        ("Stable", "Ours: S", "#0072B2", "o", 70),
        ("S_Odd8", "Ours: S_Odd8 (lossless)", "#009E73", "D", 70),
        ("S+C", "Ours: S+C (K4 reject)", "#56B4E9", "s", 60),
        ("P", "Baseline P", "#4D4D4D", "^", 55),
        ("K2_then_Exact8", "K2 -> Exact-Stop K8", "#D55E00", "P", 65),
        ("ReASC_LTT", "ReASC_LTT", "#CC79A7", "X", 65),
        ("K6", "Fixed-K6 Exact-Stop", "#E69F00", "v", 60),
        ("F2R3_LTT", "F2R3_LTT", "#8C564B", "<", 55),
        ("B2_DifficultyOnly", "B2_DifficultyOnly", "#7F7F7F", "*", 85),
        ("CT_SelectiveRisk_LTT", "CT_SelectiveRisk_LTT", "#BCBD22", ">", 55),
        ("NextSample_StreamMarginal_LTT", "NextSample_Stream_LTT", "#17BECF", "h", 55),
    ]
    hull_pts = []
    for key, label, col, mkr, sz in plot_arms:
        if key not in p_m80["arms"]:
            continue
        row = p_m80["arms"][key]
        if row["n_feasible"] == 0:
            continue
        tok_k = float(row["full_service_mean_tok"]) / 1000.0
        c100 = float(row["full_service_mean_c100"])
        hull_pts.append((key, tok_k, c100))
        ax1.scatter(tok_k, c100, c=col, marker=mkr, s=sz, label=label, zorder=4, edgecolors="white", linewidths=0.6)
        offsets = {
            "S_Odd8": (-2.5, 0.50),
            "Stable": (0.8, 0.45),
            "S+C": (0.6, -0.55),
            "B2_DifficultyOnly": (-2.0, 0.65),
            "K2_then_Exact8": (0.7, 0.35),
            "NextSample_StreamMarginal_LTT": (-12.5, -0.85),
            "P": (0.7, -0.45),
            "ReASC_LTT": (-4.5, 0.55),
            "K6": (-2.5, 0.50),
            "F2R3_LTT": (-4.2, -0.65),
            "CT_SelectiveRisk_LTT": (0.7, -0.15),
        }
        dx, dy = offsets.get(key, (0.7, 0.25))
        short_lbl = "NextSample_Stream" if key == "NextSample_StreamMarginal_LTT" else key
        ax1.annotate(short_lbl, (tok_k, c100), xytext=(tok_k + dx, c100 + dy), fontsize=7.2, color="#222222")

    hull = compute_monotone_upper_concave_hull(hull_pts, include_zero_abstain=True)
    hull_nz = [pt for pt in hull if pt[0] != "ABSTAIN_0"]
    if hull_nz:
        ax1.plot([pt[1] for pt in hull_nz], [pt[2] for pt in hull_nz], linestyle="--", color="#222222", linewidth=1.1, label="Upper concave hull", zorder=3)
    ax1.set_xlabel("Mean Full-Service Tokens (x1,000)")
    ax1.set_ylabel("Full-Service Accuracy C100 (%)")
    ax1.set_title("a  DevMath-711 Frontier (15% Risk, 0.65x Cap, M=80)", loc="left", fontweight="bold")
    ax1.set_xlim(46.0, 78.5)
    ax1.set_ylim(74.5, 83.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="both", linestyle=":", alpha=0.45)

    comp_keys = ["Stable", "S+C", "B2_DifficultyOnly", "K2_then_Exact8", "K6", "P", "ReASC_LTT", "F2R3_LTT"]
    y_pos = np.arange(len(comp_keys))
    vals_80 = [float(p_m80["arms"][k]["full_service_mean_c100"]) for k in comp_keys]
    vals_320 = [float(p_m320["arms"][k]["full_service_mean_c100"]) for k in comp_keys]
    h_bar = 0.36
    ax2.barh(y_pos - h_bar / 2, vals_80, height=h_bar, color="#0072B2", alpha=0.88, label="M=80 (benchmark)")
    ax2.barh(y_pos + h_bar / 2, vals_320, height=h_bar, color="#D55E00", alpha=0.88, label="M=320 (conservative)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(comp_keys, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(70.0, 84.5)
    ax2.set_xlabel("Full-Service C100 (%)")
    ax2.set_title("b  Bonferroni Caliber Sensitivity (M=80 vs M=320)", loc="left", fontweight="bold", pad=18)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=7.8)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    fig.tight_layout()
    _save_fig_dual(fig, fig_dir / "fig1_risk_cost_frontier")
    saved.append("fig1_risk_cost_frontier")

    # Figure 2: M1 2x2 policy x threshold intervention decomposition
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    m1_80_means = m1_res["a0.15_cap0.65_m80"]["splits_20_summary"]["arm_means"]
    cells = ["P_tP", "S_tP", "P_tS", "S_tS"]
    cell_labels = ["P(tP)", "S(tP)", "P(tS)", "S(tS)"]
    c100_v = [float(m1_80_means[c]["c100"]) for c in cells]
    w100_v = [float(m1_80_means[c]["w100"]) for c in cells]
    x_c = np.arange(len(cells))
    w_b = 0.36
    b_c = ax1.bar(x_c - w_b / 2, c100_v, width=w_b, color="#0072B2", label="Correct C100 (%)")
    ax1.set_ylabel("Correct C100 (%)", color="#0072B2")
    ax1.set_ylim(75.0, 84.5)
    ax1b = ax1.twinx()
    b_w = ax1b.bar(x_c + w_b / 2, w100_v, width=w_b, color="#D55E00", alpha=0.85, label="Wrong W100 (%)")
    ax1b.set_ylabel("Wrong Submissions W100 (%)", color="#D55E00")
    ax1b.set_ylim(0.0, 11.8)
    ax1.set_xticks(x_c)
    ax1.set_xticklabels(cell_labels)
    ax1.set_title("a  2x2 Policy x Calibration Cells (M=80)", loc="left", fontweight="bold", pad=16)
    ax1.legend([b_c, b_w], ["Correct C100 (%)", "Wrong W100 (%)"], frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=7.8)
    ax1.spines["top"].set_visible(False)
    ax1b.spines["top"].set_visible(False)

    regimes = [
        ("20-Split M=80", m1_res["a0.15_cap0.65_m80"]["splits_20_summary"]["decompositions"]),
        ("20-Split M=320", m1_res["a0.15_cap0.65_m320"]["splits_20_summary"]["decompositions"]),
        ("6-Fold LOSO M=80", m1_res["a0.15_cap0.65_m80"]["loso_summary"]["decompositions"]),
    ]
    xr = np.arange(len(regimes))
    rule_c = [float(r[1]["c100"]["order1_fixed_threshold_rule_diff_S_tP_minus_P_tP"]) for r in regimes]
    rel_c = [float(r[1]["c100"]["order1_calibration_threshold_release_S_tS_minus_S_tP"]) for r in regimes]
    tot_c = [float(r[1]["c100"]["total_S_tS_minus_P_tP"]) for r in regimes]
    rule_w = [float(r[1]["w100"]["order1_fixed_threshold_rule_diff_S_tP_minus_P_tP"]) for r in regimes]
    ax2.axhline(0.0, color="#333333", linewidth=0.8)
    bw = 0.2
    ax2.bar(xr - 1.5 * bw, rule_w, width=bw, color="#009E73", label="Fixed-tP Error dW100")
    ax2.bar(xr - 0.5 * bw, rule_c, width=bw, color="#CC79A7", label="Rule Diff dC100 (S-P at tP)")
    ax2.bar(xr + 0.5 * bw, rel_c, width=bw, color="#56B4E9", label="Threshold Release dC100 (tS-tP)")
    ax2.bar(xr + 1.5 * bw, tot_c, width=bw, color="#0072B2", label="Net Total dC100")
    unc80 = m4_res["uncertainty_cells"]["a0.15_cap0.65_m80"]["eval_gid_bootstrap_2000_split0"]["delta_c100_S_tS_minus_P_tP_mean_ci95"]
    ax2.text(0.98, 0.94, f"Split-0 Boot CI95: [{unc80[1]:+.2f}, {unc80[2]:+.2f}]", transform=ax2.transAxes, ha="right", va="top", fontsize=7.6, color="#333333")
    ax2.set_xticks(xr)
    ax2.set_xticklabels([r[0] for r in regimes])
    ax2.set_ylim(-1.15, 2.75)
    ax2.set_ylabel("Paired Percentage Points (pp)")
    ax2.set_title("b  Intervention Decomposition & Net Gain", loc="left", fontweight="bold", pad=16)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=7.4, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    fig.tight_layout()
    _save_fig_dual(fig, fig_dir / "fig2_m1_four_cell_intervention")
    saved.append("fig2_m1_four_cell_intervention")

    # Figure 3: Prefix reachability, M2 K4 counterfactuals & M3 telescoping steps
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    m2_dm = m2_res["DevMath_711"]["by_region_feasible_submit_now"]
    bars = [
        ("Committed\nSubmitNow", m2_dm["prefix_committed"]["submit_now"]),
        ("Committed\nCont_S", m2_dm["prefix_committed"]["cont_S"]),
        ("OpenComp\nSubmitNow", m2_dm["open_competition"]["submit_now"]),
        ("OpenComp\nCont_S", m2_dm["open_competition"]["cont_S"]),
    ]
    xb = np.arange(len(bars))
    y_vals = [float(b[1]["c100"]) for b in bars]
    w_vals = [float(b[1]["w100"]) for b in bars]
    r_vals = [100.0 - float(b[1]["coverage_pct"]) for b in bars]
    ax1.bar(xb, y_vals, color="#009E73", label="Correct (Y)")
    ax1.bar(xb, w_vals, bottom=y_vals, color="#D55E00", label="Wrong (W)")
    ax1.bar(xb, r_vals, bottom=np.array(y_vals) + np.array(w_vals), color="#BBBBBB", label="Abstain (R)")
    ax1.set_xticks(xb)
    ax1.set_xticklabels([b[0] for b in bars], fontsize=8.0)
    ax1.set_ylabel("Outcome Composition (%)")
    ax1.set_ylim(0.0, 118.0)
    ax1.set_title("a  M2 K4 Counterfactuals by Prefix Region (n=711)", loc="left", fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper center", ncol=3, fontsize=7.8)

    m3_dm = m3_res["DevMath_711"]["tau_040_summary"]
    steps = ["ActFreeze-ActStop", "ActPrefix-ActFreeze", "ActGlobal-ActPrefix", "Total (Global-Stop)"]
    skeys = ["ActFreeze_minus_ActStop", "ActPrefix_minus_ActFreeze", "ActGlobal_minus_ActPrefix", "ActGlobal_minus_ActStop"]
    xs = np.arange(len(steps))
    j_dy = [float(m3_dm["J"]["deltas_Y"][k]["net_pp"]) for k in skeys]
    j_lo = [j_dy[i] - float(m3_dm["J"]["deltas_Y"][k]["ci95_pp"][0]) for i, k in enumerate(skeys)]
    j_hi = [float(m3_dm["J"]["deltas_Y"][k]["ci95_pp"][1]) - j_dy[i] for i, k in enumerate(skeys)]
    all_dy = [float(m3_dm["all"]["deltas_Y"][k]["net_pp"]) for k in skeys]
    ax2.axhline(0.0, color="#333333", linewidth=0.8)
    ax2.bar(xs - 0.18, j_dy, yerr=[j_lo, j_hi], width=0.35, color="#0072B2", capsize=3, label="Disagreement J (n=157)")
    ax2.bar(xs + 0.18, all_dy, width=0.35, color="#56B4E9", label="All DevMath-711 (n=711)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["Freeze-Stop", "Prefix-Freeze", "Global-Prefix", "Global-Stop"], fontsize=8.0)
    ax2.set_ylim(-4.5, 25.0)
    ax2.set_ylabel("Correct Rate Gain dY (pp, 95% Tango CI)")
    ax2.set_title("b  M3 Telescoping Decomposition (tau=0.40)", loc="left", fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.6)
    fig.tight_layout()
    _save_fig_dual(fig, fig_dir / "fig3_prefix_reachability_and_m2_m3")
    saved.append("fig3_prefix_reachability_and_m2_m3")

    # Figure 4: 6-fold LOSO holdouts & p_adapt vs p_zs robustness
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    loso_arms = ["Stable", "S+C", "B2_DifficultyOnly", "P", "K2_then_Exact8", "K6", "ReASC_LTT", "F2R3_LTT"]
    mat = np.full((len(loso_arms), len(DEVMATH_COHORTS)), np.nan)
    for r_i, anm in enumerate(loso_arms):
        per_sp = loso_m80["arms"][anm]["per_split"]
        for c_i, sp in enumerate(per_sp):
            mat[r_i, c_i] = float(sp["full_service_c100"])
    im = ax1.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=95.0, aspect="auto")
    for r_i in range(len(loso_arms)):
        for c_i in range(len(DEVMATH_COHORTS)):
            v = mat[r_i, c_i]
            txt = "FAIL" if v == 0.0 else f"{v:.1f}"
            txt_col = "#B2182B" if v == 0.0 else ("white" if v > 55.0 else "#111111")
            txt_wt = "bold" if v == 0.0 else "normal"
            ax1.text(c_i, r_i, txt, ha="center", va="center", fontsize=7.3, fontweight=txt_wt, color=txt_col)
    ax1.set_xticks(np.arange(len(DEVMATH_COHORTS)))
    ax1.set_xticklabels([c.replace("BlindDeepMath-100", "DeepMath").replace("Blind2026-90", "Blind26").replace("P1_Blind120", "P1_120").replace("B1_New140", "B1_140") for c in DEVMATH_COHORTS], rotation=20, ha="right", fontsize=7.5)
    ax1.set_yticks(np.arange(len(loso_arms)))
    ax1.set_yticklabels(loso_arms, fontsize=8.0)
    ax1.set_title("a  6-Fold LOSO Full-Service C100 (M=80, FAIL=0)", loc="left", fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03, label="C100 (%)")

    pzs_arms = ["Stable", "S_Odd8", "S+C", "P", "K2_then_Exact8", "K6", "ReASC_LTT"]
    xp = np.arange(len(pzs_arms))
    pad_vals = [float(p_m80["arms"][k]["full_service_mean_c100"]) for k in pzs_arms]
    pzs_vals = [float(pzs_m80["arms"][k]["full_service_mean_c100"]) for k in pzs_arms]
    ax2.bar(xp - 0.18, pad_vals, width=0.35, color="#0072B2", label="p_adapt (DevMath-711)")
    ax2.bar(xp + 0.18, pzs_vals, width=0.35, color="#E69F00", label="p_zs (5/6 cohorts, n=571)")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(pzs_arms, rotation=22, ha="right", fontsize=7.8)
    ax2.set_ylim(0.0, 104.0)
    ax2.set_ylabel("Full-Service C100 (%)")
    ax2.set_title("b  PRM Score Robustness: p_adapt vs Zero-Shot p_zs", loc="left", fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", ncol=2, fontsize=7.6)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    fig.tight_layout()
    _save_fig_dual(fig, fig_dir / "fig4_loso_and_pzs_robustness")
    saved.append("fig4_loso_and_pzs_robustness")

    return saved


def _write_g1_report_md(
    out_dir: Path,
    sel_log: Mapping[str, Any],
    p_m80: Mapping[str, Any],
    p_m320: Mapping[str, Any],
    loso_m80: Mapping[str, Any],
    pzs_m80: Mapping[str, Any],
    b2_b3: Mapping[str, Any],
    case_audit: Mapping[str, Any],
    fig_names: Sequence[str],
) -> None:
    lock_a = sel_log["locked_A_arm"]
    b80 = sel_log["b_selection_m80"]
    b320 = sel_log["b_selection_m320"]
    h2g = b2_b3["h2_replacement_gate"]
    b32 = b2_b3["b3_audit"]["b3_2_true_counterfactual_submit_vs_continue"]
    lines = [
        "# Layer 3 (`P1.3–P1.4`, `B1–B4`, `G1`) 离线全景验证与基线锁定报告",
        "",
        f"- **Git HEAD**：`{_git_head()}` · **UTC**：`{dt.datetime.now(dt.UTC).isoformat()}`",
        "- **主工作点口径**：`alpha = 0.15` · `budget_cap = 0.65× Full-K8` · 20 轮 GID 拆分 + 6-Fold LOSO + 5 队列 `p_zs`",
        "",
        "## 一、H2 替代门禁、`S_Odd8` 无损收益与 `A` / `B` 公平锁定",
        "",
        f"- **H2 替代判决**：`h2_loso_pass_m80={h2g['h2_loso_pass_m80']}` · `h2_loso_pass_m320={h2g['h2_loso_pass_m320']}` · `beats_trunc_and_shuffles={h2g['beats_trunc_and_shuffles_20splits']}` -> **锁定 `A = {lock_a}`**（保留 `S+C` 作为 `p_zs` 弱信号下的减费/保可行备选，不替代主臂 `Stable`）。",
        f"- **`S_Odd8` 无损奇数层证书**：`DevMath-711` 输出失配 = `{p_m80['s_odd8_integrity']['output_mismatches']}`、`saved_calls = {p_m80['s_odd8_integrity']['saved_calls']}`（`odd_accept={p_m80['s_odd8_integrity']['odd_accept_exits']}` / `odd_reject={p_m80['s_odd8_integrity']['odd_reject_exits']}`）；在 `M=80` `S` 工作点实测 `S_Odd8 / P` token 比 = **`{p_m80['s_odd8_over_P_token_ratio']}`**（`M=320` = **`{p_m320['s_odd8_over_P_token_ratio']}`**）。",
        f"- **无偏主键 `B` 锁定**：`M=80` 全流最高者 **`{b80['selected_B']}`**（全流 `C100={b80['selected_B_full_c100']}`；非学习流式最高者 `{b80['selected_non_learned_B']}` `C100={b80['selected_non_learned_full_c100']}`）；`M=320` 全流最高者 **`{b320['selected_B']}`**（全流 `C100={b320['selected_B_full_c100']}`；非学习流式最高者 `{b320['selected_non_learned_B']}` `C100={b320['selected_non_learned_full_c100']}`）。",
        f"- **`A` vs `B` 差值与 Layer 4 功效预警**：`M=80` 时 `A - B = {b80['A_vs_B']['full_service_delta_c100_pp']:+.4f} pp`（联合分歧率 `q={b80['A_vs_B']['mean_discordant_q']}`）；`M=320` 时 `A - B = {b320['A_vs_B']['full_service_delta_c100_pp']:+.4f} pp`（`q={b320['A_vs_B']['mean_discordant_q']}`），且在无学习基线中 `A` 相对 `ReASC_LTT` / `K2_then_Exact8` 的优势同样不足 `1.0 pp`（详细功效判定留待 Layer 4 `10,000` 次模拟）。",
        "",
        "## 二、全流服务主表（`DevMath-711`, `15% / 0.65×`, 未认证记 `0`）",
        "",
        "| 策略臂 | `M=80` 可行 (/20) | `M=80` 全流 `C100` | `M=80` 均值 Tok | `M=80` Risk% | `M=320` 可行 (/20) | `M=320` 全流 `C100` | `M=320` 均值 Tok | LOSO (/6) `C100` (`M=80`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    main_order = [
        "Stable",
        "S_Odd8",
        "S+C",
        "B2_DifficultyOnly",
        "B2_PredContinueCorrect",
        "B2_DirectNetUtility",
        "P",
        "Odd8",
        "K2_then_Exact8",
        "K6",
        "ReASC_LTT",
        "ReASC_native_k1_LTT",
        "CT_SelectiveRisk_LTT",
        "DualThr_LTT_matchedM",
        "NextSample_StreamMarginal_LTT",
        "F2R3_LTT",
        "F2R2_LTT",
        "K2_then_Exact6",
        "K4",
        "K8",
        "ESC_LTT",
        "ASC_LTT",
        "Random_K_preset",
        "Random_K_indep_weights",
    ]
    for nm in main_order:
        r80 = p_m80["arms"][nm]
        r320 = p_m320["arms"][nm]
        rlos = loso_m80["arms"][nm]
        lines.append(
            f"| `{nm}` | {r80['n_feasible']}/20 | `{r80['full_service_mean_c100']:.2f}` | `{r80['full_service_mean_tok']:.0f}` | `{r80['cond_feasible_mean_risk_pct']}` | {r320['n_feasible']}/20 | `{r320['full_service_mean_c100']:.2f}` | `{r320['full_service_mean_tok']:.0f}` | {rlos['n_feasible']}/6 (`{rlos['full_service_mean_c100']:.2f}`) |"
        )

    lines.extend([
        "",
        "## 三、协议隔离对比（`CASE` / 非过滤原生臂 / `CT_MarginalError_LTT` / `NextSample_BatchAlloc`）",
        "",
        f"- **`CASE` 离线审计**：`has_logprobs = {case_audit['has_logprobs']}`（缺失 `{case_audit['missing_fields']}`）；当前缓存不可运行，开放权重复现方案见 [`baseline_registry.json`](baseline_registry.json)。",
        f"- **原生未认证基线（无 LTT）**：`F2R2_native` `C100={p_m80['arms']['F2R2_native']['full_service_mean_c100']:.2f}` / Risk=`{p_m80['arms']['F2R2_native']['cond_feasible_mean_risk_pct']:.2f}%` / Tok=`{p_m80['arms']['F2R2_native']['full_service_mean_tok']:.0f}`；`F2R3_native` `C100={p_m80['arms']['F2R3_native']['full_service_mean_c100']:.2f}` / Risk=`{p_m80['arms']['F2R3_native']['cond_feasible_mean_risk_pct']:.2f}%` / Tok=`{p_m80['arms']['F2R3_native']['full_service_mean_tok']:.0f}`；`ReASC_native_k1` `C100={p_m80['arms']['ReASC_native_k1']['full_service_mean_c100']:.2f}` / `k1_exits={p_m80['arms']['ReASC_native_k1']['k1_exit_count_total']}` / Risk=`{p_m80['arms']['ReASC_native_k1']['cond_feasible_mean_risk_pct']:.2f}%` / Tok=`{p_m80['arms']['ReASC_native_k1']['full_service_mean_tok']:.0f}`。",
        f"- **隔离分母 `CT_MarginalError_LTT`**：`M=40` 边际误答界下 `{p_m80['arms']['CT_MarginalError_LTT']['n_feasible']}/20` 可行、全流 `C100={p_m80['arms']['CT_MarginalError_LTT']['full_service_mean_c100']:.2f}`、条件风险=`{p_m80['arms']['CT_MarginalError_LTT']['cond_feasible_mean_risk_pct']}%`、边际误答率=`{p_m80['arms']['CT_MarginalError_LTT']['cond_feasible_mean_marginal_error_pct']}%`（严禁与选择性风险表混比）。",
        f"- **隔离批预算 `NextSample_BatchAlloc`**：`{p_m80['arms']['NextSample_BatchAlloc']['n_feasible']}/20` 可行、全流 `C100={p_m80['arms']['NextSample_BatchAlloc']['full_service_mean_c100']:.2f}`、Risk=`{p_m80['arms']['NextSample_BatchAlloc']['cond_feasible_mean_risk_pct']}%`、Tok=`{p_m80['arms']['NextSample_BatchAlloc']['full_service_mean_tok']:.0f}`。",
        f"- **单臂原生 `M=40` 审计参考**（主表中的 `NextSample_StreamMarginal_LTT` 与 `CT_SelectiveRisk_LTT` 均已按严格匹配 `M=80/320` 校准）：`NextSample_StreamMarginal_nativeM40` 全流 `C100={p_m80['arms']['NextSample_StreamMarginal_nativeM40']['full_service_mean_c100']:.2f}`（`{p_m80['arms']['NextSample_StreamMarginal_nativeM40']['n_feasible']}/20`, Tok=`{p_m80['arms']['NextSample_StreamMarginal_nativeM40']['full_service_mean_tok']:.0f}`）；`CT_SelectiveRisk_nativeM40` 全流 `C100={p_m80['arms']['CT_SelectiveRisk_nativeM40']['full_service_mean_c100']:.2f}`（`{p_m80['arms']['CT_SelectiveRisk_nativeM40']['n_feasible']}/20`, Tok=`{p_m80['arms']['CT_SelectiveRisk_nativeM40']['full_service_mean_tok']:.0f}`）。",
        "",
        "## 四、`B2`、`B3` 反事实审计与 `p_zs` 脆弱性总结",
        "",
        f"- **`B2` 监督对照要点**：在 `p_adapt` 下 `S+C`（`80.98`, 51k tok）降低约 17.5% token 但出现 `{b2_b3['b2_m80']['splits_20']['S+C']['false_reject_correct_total']}` 例误拒正确答案，`B2_DifficultyOnly`（`81.70`, 52k tok）略高于 `S+C` 与 `B2_DirectNetUtility`（`81.08`）。而在 **`p_zs`（5/6 队列 `571` 题，缺 `B1_New140`）** 下，`S+C` 全流 `C100={pzs_m80['arms']['S+C']['full_service_mean_c100']:.2f}`（`19/20` 可行）大幅高于 `Stable`（`{pzs_m80['arms']['Stable']['full_service_mean_c100']:.2f}`, `{pzs_m80['arms']['Stable']['n_feasible']}/20`）。",
        f"- **`B3` 审计结论**：(1) `Continue vs Reject` 与监督继续结果严格代数等价（0 失配）；(2) 真反事实 `SubmitNow vs ContinueThen_S`（`n={b32['n_valid_submit_k4']}`）中 `DirectNetUtility - SeparateActionModels = {b32['direct_minus_separate_net_utility_mean']:+.5f}`（95% CI `{b32['split0_boot2000_ci95']}`，胜场 `{b32['direct_minus_separate_20split_win_count']}/20`）-> **`{b32['verdict']}`**。",
        "",
        "## 五、产出图表",
        "",
        *[f"- [`{nm}.pdf`](figures/{nm}.pdf) / [`{nm}.png`](figures/{nm}.png)" for nm in fig_names],
    ])
    (out_dir / "LAYER3_G1_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Layer 3 G1 baseline registry, frontier, selection lock & figures.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()
    case_audit = audit_case_logprobs_availability(cohorts)

    dev_pool = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    suite = build_p0_arm_suite(dev_pool, include_shadow_1e10=False)

    b2_b3 = json.loads((args.out_dir / "b2_b3_supervised_and_counterfactual.json").read_text(encoding="utf-8"))
    m1_res = json.loads((args.out_dir / "m1_four_cell_decomposition.json").read_text(encoding="utf-8"))
    m2_res = json.loads((args.out_dir / "m2_k4_counterfactuals.json").read_text(encoding="utf-8"))
    m3_res = json.loads((args.out_dir / "m3_sfpg_and_j_boundaries.json").read_text(encoding="utf-8"))
    m4_res = json.loads((args.out_dir / "m4_uncertainty_and_h1_diagnosis.json").read_text(encoding="utf-8"))

    splits_20 = [(f"split_{seed}", *_make_group_split_positions(dev_pool["gids"], seed)) for seed in range(20)]
    loso_6 = [
        (
            holdout,
            np.asarray([i for i, s in enumerate(dev_pool["srcs"]) if s != holdout], dtype=np.int64),
            np.asarray([i for i, s in enumerate(dev_pool["srcs"]) if s == holdout], dtype=np.int64),
        )
        for holdout in DEVMATH_COHORTS
    ]

    dev_ext = _precompute_external_pool_arms(dev_pool, suite)
    p_m80 = _collect_all_arms_for_pool(dev_pool, suite, dev_ext, splits_20, b2_block=b2_b3["b2_m80"]["splits_20"], is_loso=False, n_hyp_grid=80)
    print("[layer3-g1] p_adapt M=80 splits complete", flush=True)
    p_m320 = _collect_all_arms_for_pool(dev_pool, suite, dev_ext, splits_20, b2_block=b2_b3["b2_m320"]["splits_20"], is_loso=False, n_hyp_grid=320)
    print("[layer3-g1] p_adapt M=320 splits complete", flush=True)
    loso_m80 = _collect_all_arms_for_pool(dev_pool, suite, dev_ext, loso_6, b2_block=b2_b3["b2_m80"]["loso_6"], is_loso=True, n_hyp_grid=80)
    loso_m320 = _collect_all_arms_for_pool(dev_pool, suite, dev_ext, loso_6, b2_block=b2_b3["b2_m320"]["loso_6"], is_loso=True, n_hyp_grid=320)
    print("[layer3-g1] p_adapt LOSO complete", flush=True)

    # 5-cohort p_zs full evaluation across M=80 & M=320
    pzs_pool = load_devmath711_strict(cohorts, wmap_key="p_zs")
    pzs_suite = build_p0_arm_suite(pzs_pool, include_shadow_1e10=False)
    pzs_ext = _precompute_external_pool_arms(pzs_pool, pzs_suite)
    pzs_splits_20 = [(f"split_{seed}", *_make_group_split_positions(pzs_pool["gids"], seed)) for seed in range(20)]
    pzs_m80 = _collect_all_arms_for_pool(
        pzs_pool, pzs_suite, pzs_ext, pzs_splits_20, b2_block=b2_b3["p_zs_sc_check"]["a0.15_cap0.65_m80"], is_loso=True, n_hyp_grid=80
    )
    pzs_m320 = _collect_all_arms_for_pool(
        pzs_pool, pzs_suite, pzs_ext, pzs_splits_20, b2_block=b2_b3["p_zs_sc_check"]["a0.15_cap0.65_m320"], is_loso=True, n_hyp_grid=320
    )
    print("[layer3-g1] p_zs M=80 & M=320 complete", flush=True)

    registry = _build_baseline_registry(case_audit)
    eligible_b = [r["arm_id"] for r in registry if r["eligible_for_B_selection"]]
    non_learned_b = [
        r["arm_id"]
        for r in registry
        if r["eligible_for_B_selection"] and not r["arm_id"].startswith("B2_")
    ]

    locked_a = str(b2_b3["h2_replacement_gate"]["locked_A_arm"])

    def _select_b(block: Mapping[str, Any]) -> dict[str, Any]:
        ranking = sorted(
            eligible_b,
            key=lambda nm: (
                -float(block["arms"][nm]["full_service_mean_c100"]),
                float(block["arms"][nm]["full_service_mean_tok"]),
                nm,
            ),
        )
        sel_b = ranking[0]
        nl_rank = [nm for nm in ranking if nm in non_learned_b]
        sel_nl = nl_rank[0]
        return {
            "selected_B": sel_b,
            "selected_B_full_c100": block["arms"][sel_b]["full_service_mean_c100"],
            "selected_B_mean_tok": block["arms"][sel_b]["full_service_mean_tok"],
            "selected_non_learned_B": sel_nl,
            "selected_non_learned_full_c100": block["arms"][sel_nl]["full_service_mean_c100"],
            "top_6_ranking": [
                {
                    "arm": nm,
                    "full_service_c100": block["arms"][nm]["full_service_mean_c100"],
                    "mean_tok": block["arms"][nm]["full_service_mean_tok"],
                    "n_feasible": block["arms"][nm]["n_feasible"],
                }
                for nm in ranking[:6]
            ],
            "A_vs_B": _paired_comparison(block["arms"][locked_a], block["arms"][sel_b]),
            "A_vs_non_learned_B": _paired_comparison(block["arms"][locked_a], block["arms"][sel_nl]),
            "A_vs_K2_then_Exact8": _paired_comparison(block["arms"][locked_a], block["arms"]["K2_then_Exact8"]),
            "A_vs_ReASC_LTT": _paired_comparison(block["arms"][locked_a], block["arms"]["ReASC_LTT"]),
            "A_vs_K6": _paired_comparison(block["arms"][locked_a], block["arms"]["K6"]),
        }

    b_sel_80 = _select_b(p_m80)
    b_sel_320 = _select_b(p_m320)

    # Monotone upper concave frontier points on DevMath-711 M=80 & M=320
    def _build_frontier_section(block: Mapping[str, Any]) -> dict[str, Any]:
        excluded = {
            "CT_MarginalError_LTT",
            "NextSample_BatchAlloc",
            "F2R2_native",
            "F2R3_native",
            "ReASC_native_k1",
            "NextSample_StreamMarginal_nativeM40",
            "CT_SelectiveRisk_nativeM40",
            "DualThr_LTT_matchedM",
        }
        stream_pts = [
            (nm, float(row["full_service_mean_tok"]), float(row["full_service_mean_c100"]))
            for nm, row in block["arms"].items()
            if row["n_feasible"] > 0 and nm not in excluded
        ]
        hull = compute_monotone_upper_concave_hull(stream_pts, include_zero_abstain=True)
        return {
            "arms": {nm: _strip_vectors(row) for nm, row in block["arms"].items()},
            "upper_concave_hull": [{"arm": p[0], "mean_tok": p[1], "full_service_c100": p[2]} for p in hull],
        }

    _write_json(
        args.out_dir / "baseline_registry.json",
        {"git_head": _git_head(), "generated_utc": dt.datetime.now(dt.UTC).isoformat(), "case_logprobs_audit": case_audit, "arms": registry},
    )
    _write_json(
        args.out_dir / "paired_frontier.json",
        {
            "git_head": _git_head(),
            "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
            "devmath711_m80": _build_frontier_section(p_m80),
            "devmath711_m320": _build_frontier_section(p_m320),
            "loso_m80": _build_frontier_section(loso_m80),
            "loso_m320": _build_frontier_section(loso_m320),
            "p_zs_5cohorts_m80": {
                "n_problems": len(pzs_pool["pids"]),
                "missing_cohorts": pzs_pool["missing_wmap_cohorts"],
                **_build_frontier_section(pzs_m80),
            },
            "p_zs_5cohorts_m320": {
                "n_problems": len(pzs_pool["pids"]),
                "missing_cohorts": pzs_pool["missing_wmap_cohorts"],
                **_build_frontier_section(pzs_m320),
            },
        },
    )
    sel_log = {
        "git_head": _git_head(),
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "h2_replacement_gate": b2_b3["h2_replacement_gate"],
        "locked_A_arm": locked_a,
        "lossless_runtime_certificate_for_S": {
            "arm_id": "S_Odd8",
            "m80_integrity": p_m80["s_odd8_integrity"],
            "m80_s_odd8_mean_tok": p_m80["s_odd8_mean_tok_at_S_working_point"],
            "m80_s_odd8_over_P_token_ratio": p_m80["s_odd8_over_P_token_ratio"],
            "m320_s_odd8_mean_tok": p_m320["s_odd8_mean_tok_at_S_working_point"],
            "m320_s_odd8_over_P_token_ratio": p_m320["s_odd8_over_P_token_ratio"],
        },
        "b_selection_m80": b_sel_80,
        "b_selection_m320": b_sel_320,
        "layer4_power_precheck_note": (
            f"Under M=80, A ({locked_a}) vs B ({b_sel_80['selected_B']}) gap is "
            f"{b_sel_80['A_vs_B']['full_service_delta_c100_pp']:+.4f} pp (q={b_sel_80['A_vs_B']['mean_discordant_q']}); "
            f"even vs non-learned B ({b_sel_80['selected_non_learned_B']}) gap is "
            f"{b_sel_80['A_vs_non_learned_B']['full_service_delta_c100_pp']:+.4f} pp. "
            "Must gate on Layer 4 10,000-rep joint power (>=90% feasible & >=80% joint power) before any live collection."
        ),
    }
    _write_json(args.out_dir / "selection_log.json", sel_log)

    fig_names = _render_figures(
        args.out_dir / "figures",
        p_m80,
        p_m320,
        loso_m80,
        pzs_m80,
        m1_res,
        m2_res,
        m3_res,
        m4_res,
    )
    _write_g1_report_md(args.out_dir, sel_log, p_m80, p_m320, loso_m80, pzs_m80, b2_b3, case_audit, fig_names)
    print(
        f"[layer3-g1] COMPLETE in {time.perf_counter() - t0:.2f}s -> {args.out_dir} | "
        f"A={locked_a} | B_m80={b_sel_80['selected_B']} | B_m320={b_sel_320['selected_B']} | figs={len(fig_names)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
