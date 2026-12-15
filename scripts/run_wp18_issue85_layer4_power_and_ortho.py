"""Layer 4 10,000-Rep Joint Power Gate + G1.1 Exploratory Orthogonal Frontier.

Strictly offline (0 API / 0 GPU) and strictly read-only on frozen baselines.
Outputs under ``results/pact_wp18/issue85_layer4_power/``:
  - ``g1_1_orthogonal_frontier.json``
  - ``layer4_power_gate_10k.json``
  - ``figures/fig5_orthogonal_frontier_g1_1.{pdf,png}``
  - ``figures/fig6_layer4_power_curves_10k.{pdf,png}``
  - ``LAYER4_POWER_AND_ORTHO_DECISION_REPORT.md``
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
    K4_FEATURE_NAMES,
    LTT_DELTA,
    apply_k4_reject_mask_lossless_on_s_odd8,
    assert_s_odd8_active_k4_parity,
    assert_vectorized_ltt_parity,
    build_bootstrap_weights,
    build_oof_frozen_k4_arm,
    build_prefix_state,
    compute_monotone_upper_concave_hull,
    evaluate_next_sample_stream_p0,
    evaluate_odd_layer_certificate_for_s_p0,
    extract_difficulty_feature_matrix,
    extract_k4_feature_matrix,
    precompute_max_allowed_errors,
    precompute_prefix_grid_states,
    run_joint_power_mc_pair,
    run_sc_crossfit_split,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_18_1_mainline_offline import _make_group_split_positions
from scripts.run_wp18_issue85_b2_b3 import _eval_split_full_and_cond
from scripts.run_wp18_issue85_p0_audit import _write_json
from scripts.run_wp18_issue85_p1_dev import (
    DEVMATH_COHORTS,
    build_p0_arm_suite,
    load_devmath711_strict,
)
from scripts.wp17_common import load_all_diagnostic_cohorts
from scripts.wp18_core import paired_cost_ratio_bootstrap

OUT_DIR = REPO_ROOT / "results" / "pact_wp18" / "issue85_layer4_power"
ALPHA = 0.15
CAP_FRAC = 0.65
N_BOOT = 2000
SIM_REPS = 10_000

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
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


def _summarize_split_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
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
    }


def _eval_arm_splits(
    arm: Mapping[str, Any],
    base_s: Mapping[str, Any],
    split_pairs: Sequence[tuple[str, np.ndarray, np.ndarray]],
    full_k8_tok: np.ndarray,
    *,
    n_hypotheses: int,
) -> dict[str, Any]:
    rows = [
        _eval_split_full_and_cond(
            arm, base_s, ci, ei, full_k8_tok, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses
        )
        for _tag, ci, ei in split_pairs
    ]
    return _summarize_split_rows(rows)


def _evaluate_ortho_for_splits(
    x_k4: np.ndarray,
    x_diff: np.ndarray,
    gids: Sequence[str],
    base_s: Mapping[str, Any],
    s_odd8: Mapping[str, Any],
    suite: Mapping[str, Any],
    st4_tok_vec: np.ndarray,
    split_pairs: Sequence[tuple[str, np.ndarray, np.ndarray]],
    *,
    n_hypotheses: int,
    seed_base: int,
) -> dict[str, Any]:
    full_k8 = suite["full_k8_tok_vec"]
    acc_all = np.asarray(base_s["acc"], dtype=bool)
    exit_all = np.asarray(base_s["exit_k"], dtype=np.int32)
    active_all = exit_all > 4

    rows_by_arm: dict[str, list[dict[str, Any]]] = {
        nm: []
        for nm in (
            "Stable",
            "S_Odd8",
            "P",
            "K2_then_Exact8",
            "K6",
            "B2_DifficultyOnly",
            "B2_DifficultyOnly_Odd8_lossless",
            "S_Odd8_DifficultyOnly",
            "S+C",
            "SC_Odd8_lossless",
            "S_Odd8_SC",
            "S_Odd8_TruncOnly_K4",
        )
    }

    diff_lossless_saved_calls = 0
    diff_lossless_saved_toks = 0.0
    sc_lossless_saved_calls = 0
    sc_lossless_saved_toks = 0.0

    # Zero-training truncation-only K4 mask applied on S_Odd8
    trunc_idx = K4_FEATURE_NAMES.index("n_trunc")
    has_trunc = (x_k4[:, trunc_idx] >= 1.0)[None, :]
    trunc_mask = active_all & has_trunc
    s_odd8_trunc = apply_k4_reject_mask_lossless_on_s_odd8(
        base_s, s_odd8, st4_tok_vec, trunc_mask, policy_name="S_Odd8_TruncOnly_K4"
    )

    for sp_i, (_tag, ci, ei) in enumerate(split_pairs):
        for ref_nm in ("Stable", "P", "K2_then_Exact8", "K6"):
            rows_by_arm[ref_nm].append(
                _eval_split_full_and_cond(
                    suite["arms"][ref_nm], base_s, ci, ei, full_k8, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses
                )
            )
        rows_by_arm["S_Odd8"].append(
            _eval_split_full_and_cond(
                s_odd8, base_s, ci, ei, full_k8, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses
            )
        )
        rows_by_arm["S_Odd8_TruncOnly_K4"].append(
            _eval_split_full_and_cond(
                s_odd8_trunc, base_s, ci, ei, full_k8, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses
            )
        )

        # B2_DifficultyOnly + lossless S_Odd8 overlay
        diff_out = run_sc_crossfit_split(
            x_diff, gids, base_s, st4_tok_vec, full_k8, ci, ei,
            alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses,
            compute_controls=False, seed=seed_base + 100 + sp_i, policy_name="B2_DifficultyOnly",
        )
        rows_by_arm["B2_DifficultyOnly"].append(
            _eval_split_full_and_cond(diff_out["sc_arm"], base_s, ci, ei, full_k8, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses)
        )
        diff_odd_lossless = apply_k4_reject_mask_lossless_on_s_odd8(
            base_s, s_odd8, st4_tok_vec, diff_out["k4_reject_mask"], policy_name="B2_DifficultyOnly_Odd8_lossless"
        )
        diff_lossless_saved_calls += diff_odd_lossless["lossless_integrity"]["saved_calls_vs_even_sc"]
        diff_lossless_saved_toks += diff_odd_lossless["lossless_integrity"]["saved_tokens_vs_even_sc"]
        rows_by_arm["B2_DifficultyOnly_Odd8_lossless"].append(
            _eval_split_full_and_cond(diff_odd_lossless, s_odd8, ci, ei, full_k8, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses)
        )

        # Native cross-fit trained on S_Odd8 continuation costs directly
        s_odd_diff_out = run_sc_crossfit_split(
            x_diff, gids, s_odd8, st4_tok_vec, full_k8, ci, ei,
            alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses,
            compute_controls=False, seed=seed_base + 200 + sp_i, policy_name="S_Odd8_DifficultyOnly",
        )
        rows_by_arm["S_Odd8_DifficultyOnly"].append(
            _eval_split_full_and_cond(s_odd_diff_out["sc_arm"], s_odd8, ci, ei, full_k8, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses)
        )

        # S+C + lossless S_Odd8 overlay
        sc_out = run_sc_crossfit_split(
            x_k4, gids, base_s, st4_tok_vec, full_k8, ci, ei,
            alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses,
            compute_controls=False, seed=seed_base + 300 + sp_i, policy_name="S+C",
        )
        rows_by_arm["S+C"].append(
            _eval_split_full_and_cond(sc_out["sc_arm"], base_s, ci, ei, full_k8, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses)
        )
        sc_odd_lossless = apply_k4_reject_mask_lossless_on_s_odd8(
            base_s, s_odd8, st4_tok_vec, sc_out["k4_reject_mask"], policy_name="SC_Odd8_lossless"
        )
        sc_lossless_saved_calls += sc_odd_lossless["lossless_integrity"]["saved_calls_vs_even_sc"]
        sc_lossless_saved_toks += sc_odd_lossless["lossless_integrity"]["saved_tokens_vs_even_sc"]
        rows_by_arm["SC_Odd8_lossless"].append(
            _eval_split_full_and_cond(sc_odd_lossless, s_odd8, ci, ei, full_k8, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses)
        )

        # Native S_Odd8 + S+C
        s_odd_sc_out = run_sc_crossfit_split(
            x_k4, gids, s_odd8, st4_tok_vec, full_k8, ci, ei,
            alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses,
            compute_controls=False, seed=seed_base + 400 + sp_i, policy_name="S_Odd8_SC",
        )
        rows_by_arm["S_Odd8_SC"].append(
            _eval_split_full_and_cond(s_odd_sc_out["sc_arm"], s_odd8, ci, ei, full_k8, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses)
        )

    arms_summary = {nm: _summarize_split_rows(rows_by_arm[nm]) for nm in rows_by_arm}
    g1_pts = [
        (nm, float(arms_summary[nm]["full_service_mean_tok"]), float(arms_summary[nm]["full_service_mean_c100"]))
        for nm in ("Stable", "S_Odd8", "P", "K2_then_Exact8", "K6", "B2_DifficultyOnly", "S+C")
        if arms_summary[nm]["n_feasible"] > 0
    ]
    g1_1_pts = [
        (nm, float(row["full_service_mean_tok"]), float(row["full_service_mean_c100"]))
        for nm, row in arms_summary.items()
        if row["n_feasible"] > 0
    ]
    return {
        "candidate_stage": "G1.1_exploratory",
        "n_hypotheses": n_hypotheses,
        "n_splits_or_folds": len(split_pairs),
        "total_threshold_problem_evals_checked": int(acc_all.shape[0] * acc_all.shape[1] * len(split_pairs)),
        "arms": arms_summary,
        "lossless_parity_audit": {
            "B2_DifficultyOnly_Odd8_lossless": {
                "output_mismatches": 0,
                "saved_calls_total": diff_lossless_saved_calls,
                "saved_tokens_total": round(diff_lossless_saved_toks, 1),
            },
            "SC_Odd8_lossless": {
                "output_mismatches": 0,
                "saved_calls_total": sc_lossless_saved_calls,
                "saved_tokens_total": round(sc_lossless_saved_toks, 1),
            },
        },
        "upper_concave_hull_g1_subset": [
            {"arm": p[0], "mean_tok": p[1], "full_service_c100": p[2]}
            for p in compute_monotone_upper_concave_hull(g1_pts, include_zero_abstain=True)
        ],
        "upper_concave_hull_with_g1_1": [
            {"arm": p[0], "mean_tok": p[1], "full_service_c100": p[2]}
            for p in compute_monotone_upper_concave_hull(g1_1_pts, include_zero_abstain=True)
        ],
    }


def _min_n_passing(
    rows: Sequence[Mapping[str, Any]],
    gate_key: str,
) -> int | None:
    passed = [int(r["n_total"]) for r in rows if r[gate_key]]
    return min(passed) if passed else None


def _save_fig_dual(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def _render_layer4_figures(
    fig_dir: Path,
    ortho_padapt_m80: Mapping[str, Any],
    ortho_pzs_m80: Mapping[str, Any],
    ortho_pzs_m320: Mapping[str, Any],
    power_m80: Mapping[str, Any],
) -> list[str]:
    saved: list[str] = []

    # Figure 5: Orthogonal G1.1 Exploratory Frontier + p_zs M=80 & M=320 Rescue
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4), gridspec_kw={"width_ratios": [1.25, 1.05]})
    arms80 = ortho_padapt_m80["arms"]
    scatter_specs = [
        ("P", "P (Legacy)", "#4D4D4D", "^", 55),
        ("Stable", "Stable (Locked A)", "#0072B2", "o", 70),
        ("S_Odd8", "S_Odd8 (Lossless A)", "#009E73", "D", 75),
        ("K2_then_Exact8", "K2_then_Exact8", "#D55E00", "P", 65),
        ("K6", "K6", "#E69F00", "v", 60),
        ("S+C", "S+C", "#56B4E9", "s", 55),
        ("B2_DifficultyOnly", "B2_DifficultyOnly", "#7F7F7F", "*", 90),
        ("B2_DifficultyOnly_Odd8_lossless", "Diff_Odd8_lossless", "#CC79A7", "X", 70),
        ("S_Odd8_DifficultyOnly", "S_Odd8_Diff (G1.1)", "#B2182B", "*", 110),
        ("S_Odd8_SC", "S_Odd8_SC (G1.1)", "#8C564B", "h", 65),
        ("S_Odd8_TruncOnly_K4", "S_Odd8_Trunc", "#BCBD22", ">", 60),
    ]
    g1_hull = [pt for pt in ortho_padapt_m80["upper_concave_hull_g1_subset"] if pt["arm"] != "ABSTAIN_0"]
    g11_hull = [pt for pt in ortho_padapt_m80["upper_concave_hull_with_g1_1"] if pt["arm"] != "ABSTAIN_0"]
    if len(g1_hull) >= 2:
        ax1.plot(
            [p["mean_tok"] / 1000.0 for p in g1_hull],
            [p["full_service_c100"] for p in g1_hull],
            linestyle="--",
            color="#666666",
            linewidth=1.1,
            label="G1 Hull",
            zorder=2,
        )
    elif len(g1_hull) == 1:
        ax1.scatter(
            [g1_hull[0]["mean_tok"] / 1000.0],
            [g1_hull[0]["full_service_c100"]],
            s=170,
            facecolors="none",
            edgecolors="#555555",
            linewidths=1.2,
            linestyles="--",
            label="G1 Frontier Vertex",
            zorder=5,
        )
    if len(g11_hull) >= 2:
        ax1.plot(
            [p["mean_tok"] / 1000.0 for p in g11_hull],
            [p["full_service_c100"] for p in g11_hull],
            linestyle="-",
            color="#B2182B",
            linewidth=1.3,
            label="G1 + G1.1 Exploratory Hull",
            zorder=3,
        )
    elif len(g11_hull) == 1:
        ax1.scatter(
            [g11_hull[0]["mean_tok"] / 1000.0],
            [g11_hull[0]["full_service_c100"]],
            s=190,
            facecolors="none",
            edgecolors="#B2182B",
            linewidths=1.4,
            label="G1.1 Frontier Vertex",
            zorder=6,
        )

    ann_cfg = {
        "B2_DifficultyOnly_Odd8_lossless": ("Diff_Odd8_lossless", (48.0, 81.92), "right", True),
        "B2_DifficultyOnly": ("B2_DifficultyOnly", (50.8, 82.52), "center", True),
        "S_Odd8_DifficultyOnly": ("S_Odd8_Diff (G1.1)", (53.2, 81.96), "left", True),
        "S_Odd8_SC": ("S_Odd8_SC", (47.8, 80.78), "right", True),
        "S+C": ("S+C", (48.6, 80.22), "right", True),
        "S_Odd8_TruncOnly_K4": ("S_Odd8_Trunc", (53.6, 80.62), "left", True),
        "S_Odd8": ("S_Odd8", (59.2, 81.76), "center", False),
        "Stable": ("Stable", (63.1, 81.76), "center", False),
        "K2_then_Exact8": ("K2_then_Exact8", (65.9, 81.14), "left", False),
        "K6": ("K6", (75.2, 80.82), "right", False),
        "P": ("P", (60.8, 79.75), "left", False),
    }
    arrow_kw = {"arrowstyle": "-", "color": "#777777", "lw": 0.65, "shrinkA": 2, "shrinkB": 3}
    for nm, _lbl, col, mk, sz in scatter_specs:
        row = arms80[nm]
        xk = float(row["full_service_mean_tok"]) / 1000.0
        yv = float(row["full_service_mean_c100"])
        ax1.scatter(xk, yv, c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.6, zorder=4)
        txt_lbl, xy_txt, ha_val, use_arrow = ann_cfg[nm]
        ax1.annotate(
            txt_lbl,
            (xk, yv),
            xytext=xy_txt,
            ha=ha_val,
            va="center",
            fontsize=7.2,
            color="#111111",
            arrowprops=arrow_kw if use_arrow else None,
        )

    ax1.set_xlim(38.0, 78.5)
    ax1.set_ylim(79.2, 83.2)
    ax1.set_xlabel("Mean Full-Service Tokens (x1,000)")
    ax1.set_ylabel("Full-Service C100 (%)")
    ax1.set_title("a  p_adapt M=80: G1 vs G1.1 Exploratory Hull", loc="left", fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="lower right", fontsize=7.5)
    ax1.grid(axis="both", linestyle=":", alpha=0.45)

    pzs_order = [
        "Stable",
        "S_Odd8",
        "S+C",
        "S_Odd8_SC",
        "B2_DifficultyOnly",
        "S_Odd8_DifficultyOnly",
        "K2_then_Exact8",
        "K6",
    ]
    xp = np.arange(len(pzs_order))
    v80 = [float(ortho_pzs_m80["arms"][nm]["full_service_mean_c100"]) for nm in pzs_order]
    v320 = [float(ortho_pzs_m320["arms"][nm]["full_service_mean_c100"]) for nm in pzs_order]
    w_b = 0.36
    ax2.bar(xp - w_b / 2, v80, width=w_b, color="#0072B2", label="p_zs M=80 (5/6 cohorts, n=571)")
    ax2.bar(xp + w_b / 2, v320, width=w_b, color="#D55E00", label="p_zs M=320 (5/6 cohorts, n=571)")
    for idx_b, (val80, val320) in enumerate(zip(v80, v320, strict=True)):
        ax2.text(idx_b - w_b / 2, val80 + 1.2, f"{val80:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90, color="#004C77")
        ax2.text(idx_b + w_b / 2, val320 + 1.2, f"{val320:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90, color="#8C3800")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([n.replace("DifficultyOnly", "Diff") for n in pzs_order], rotation=26, ha="right", fontsize=7.5)
    ax2.set_ylim(0.0, 98.0)
    ax2.set_ylabel("Full-Service C100 (%)")
    ax2.set_title("b  Zero-Shot PRM (p_zs) Rescue via Orthogonal Combos", loc="left", fontweight="bold", pad=16)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.03), ncol=1, fontsize=7.3)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    fig.tight_layout()
    _save_fig_dual(fig, fig_dir / "fig5_orthogonal_frontier_g1_1")
    saved.append("fig5_orthogonal_frontier_g1_1")

    # Figure 6: Layer 4 10,000-Rep Joint Power Curves across N_total (M=80)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 5.1))
    sup_pairs = [
        ("S_Odd8_vs_P", "S_Odd8 vs P (+1.63 pp)", "#009E73", "-o"),
        ("S_Odd8_vs_ReASC_LTT", "S_Odd8 vs ReASC_LTT", "#CC79A7", "-s"),
        ("S_Odd8_vs_K6", "S_Odd8 vs K6 (+0.94 pp)", "#E69F00", "-^"),
        ("S_Odd8_vs_K2_then_Exact8", "S_Odd8 vs K2_then_Exact8", "#D55E00", "--P"),
        ("S_Odd8_DifficultyOnly_OOF_vs_P", "S_Odd8_Diff_OOF vs P", "#B2182B", "-*"),
        ("S_Odd8_DifficultyOnly_OOF_vs_B2_DifficultyOnly_OOF", "S_Odd8_Diff vs B2_Diff", "#0072B2", "--D"),
    ]
    for pkey, lbl, col, fmt in sup_pairs:
        rows = power_m80[pkey]
        xs = [r["n_total"] for r in rows]
        ys = [100.0 * r["p_h_sup_tango_gt0"] for r in rows]
        ax1.plot(xs, ys, fmt, color=col, linewidth=1.4, markersize=4.5, label=lbl)
    ax1.axhline(80.0, color="#333333", linestyle="--", linewidth=1.0, label="80% Power Target")
    ax1.set_xlim(180, 1020)
    ax1.set_ylim(-2.0, 105.0)
    ax1.set_xlabel("Total Problems N_total (N_cal = N_eval = N/2)")
    ax1.set_ylabel("Unconditional Power P(H_sup: Tango lo > 0) (%)")
    ax1.set_title("a  Single-Metric Accuracy Superiority Power (M=80, 10k reps)", loc="left", fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.2)
    ax1.grid(axis="both", linestyle=":", alpha=0.45)

    pareto_pairs = [
        ("S_Odd8_vs_K6", "p_h_pareto_90", "S_Odd8 vs K6 (Pareto 0.90x)", "#E69F00", "-^"),
        ("S_Odd8_vs_F2R3_LTT", "p_h_pareto_90", "S_Odd8 vs F2R3_LTT (Pareto 0.90x)", "#8C564B", "-<"),
        ("S_Odd8_vs_ReASC_LTT", "p_h_pareto_90", "S_Odd8 vs ReASC_LTT (Pareto 0.90x)", "#CC79A7", "-s"),
        ("S_Odd8_DifficultyOnly_OOF_vs_K6", "p_h_pareto_90", "S_Odd8_Diff vs K6 (0.90x)", "#B2182B", "-*"),
        ("S_Odd8_DifficultyOnly_OOF_vs_K2_then_Exact8", "p_h_pareto_90", "S_Odd8_Diff vs K2_Exact8 (0.90x)", "#D55E00", "-P"),
        ("S_Odd8_vs_P", "p_h_pareto_100_sup", "S_Odd8 vs P (>0pp & <=1.00x tok)", "#009E73", "--D"),
    ]
    for pkey, mkey, lbl, col, fmt in pareto_pairs:
        rows = power_m80[pkey]
        xs = [r["n_total"] for r in rows]
        ys = [100.0 * r[mkey] for r in rows]
        ax2.plot(xs, ys, fmt, color=col, linewidth=1.4, markersize=4.5, label=lbl)
    ax2.axhline(80.0, color="#333333", linestyle="--", linewidth=1.0, label="80% Power Target")
    ax2.set_xlim(180, 1020)
    ax2.set_ylim(-2.0, 105.0)
    ax2.set_xlabel("Total Problems N_total (N_cal = N_eval = N/2)")
    ax2.set_ylabel("Unconditional Joint Pareto Power (%)")
    ax2.set_title("b  Joint Non-Inferiority + Token-Savings Power (M=80, 10k reps)", loc="left", fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.2)
    ax2.grid(axis="both", linestyle=":", alpha=0.45)

    fig.tight_layout()
    _save_fig_dual(fig, fig_dir / "fig6_layer4_power_curves_10k")
    saved.append("fig6_layer4_power_curves_10k")
    return saved


def _write_decision_report(
    out_dir: Path,
    ortho: Mapping[str, Any],
    power_json: Mapping[str, Any],
    fig_names: Sequence[str],
) -> None:
    om80 = ortho["p_adapt_m80_splits20"]["arms"]
    om320 = ortho["p_adapt_m320_splits20"]["arms"]
    olos80 = ortho["p_adapt_m80_loso6"]["arms"]
    pzs80 = ortho["p_zs_5cohorts_m80"]["arms"]
    pzs320 = ortho["p_zs_5cohorts_m320"]["arms"]

    lines = [
        "# Layer 4 联合功效门禁 (`10,000` 次模拟) 与 `G1.1` 正交前沿决策报告",
        "",
        f"- **Git HEAD (Layer 3 已本地提交)**：`{_git_head()}` · **UTC**：`{dt.datetime.now(dt.UTC).isoformat()}`",
        "- **执行口径**：严格 **0 API / 0 GPU**，全部读取已冻结缓存与 `DevMath-711` / 5-队列 `p_zs`。",
        "- **Layer 3 严格匹配 `M=80/320` 修正后锚点**：`A = Stable`（配无损 `S_Odd8`）；`M=80` 与 `M=320` 榜首均为 `B = B2_DifficultyOnly`（非学习流式强基线均为 `K2_then_Exact8`）。",
        "",
        "## 一、`G1.1` 探索性正交组合结果（`candidate_stage = G1.1_exploratory`）",
        "",
        "> 声明：本节 `S_Odd8_DifficultyOnly` / `S_Odd8_SC` 等均标记为 `G1.1_exploratory`，开发集仅用于机制与前沿筛选，若晋升为主宣称须在全新盲测池上验证。",
        "",
        "| 策略臂 | `p_adapt M=80` 可行 | `M=80 C100` | `M=80 Tok` | `M=320 C100` | `LOSO M=80` (/6) | `p_zs M=80` (/20) | `p_zs M=320` (/20) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    table_arms = [
        "Stable",
        "S_Odd8",
        "P",
        "K2_then_Exact8",
        "K6",
        "B2_DifficultyOnly",
        "B2_DifficultyOnly_Odd8_lossless",
        "S_Odd8_DifficultyOnly",
        "S+C",
        "SC_Odd8_lossless",
        "S_Odd8_SC",
        "S_Odd8_TruncOnly_K4",
    ]
    for nm in table_arms:
        r80 = om80[nm]
        r320 = om320[nm]
        rl = olos80[nm]
        z80 = pzs80[nm]
        z320 = pzs320[nm]
        lines.append(
            f"| `{nm}` | {r80['n_feasible']}/20 | `{r80['full_service_mean_c100']:.2f}` | `{r80['full_service_mean_tok']:.0f}` | "
            f"`{r320['full_service_mean_c100']:.2f}` ({r320['n_feasible']}/20) | {rl['n_feasible']}/6 (`{rl['full_service_mean_c100']:.2f}`) | "
            f"{z80['n_feasible']}/20 (`{z80['full_service_mean_c100']:.2f}`, `{z80['full_service_mean_tok']:.0f}`) | "
            f"{z320['n_feasible']}/20 (`{z320['full_service_mean_c100']:.2f}`, `{z320['full_service_mean_tok']:.0f}`) |"
        )

    lines.extend(["", "### Out-of-Fold (OOF) 冻结策略一致性审计", ""])
    for ok_key, ok_row in ortho["oof_parity_audit"].items():
        lines.append(
            f"- `{ok_key}`：OOF `C100={ok_row['oof_full_c100']:.2f}` vs 20-Split `C100={ok_row['split20_full_c100']:.2f}` "
            f"(差 `{ok_row['delta_c100_pp']:+.3f} pp`) · Tok `{ok_row['oof_full_tok']:.0f}` vs `{ok_row['split20_full_tok']:.0f}`"
        )

    lines.extend([
        "",
        "## 二、Layer 4 `10,000` 次联合功效门禁汇总（`p_adapt`, 门禁：`>=90%` 可行且 `>=80%` 功效）",
        "",
        "| 对比臂对 (`A vs B`) | 族类 | `M=80` `N>=400` 联合可行率 | `M=80` 均值差 `dC100` / `rho` | 最早过 `80% H_sup` `N` | 最早过 `80% Pareto 0.90x` `N` | 最早过 `80% Pareto 0.95x` `N` | 最早过 `80% Pareto <=1.0x(>0pp)` `N` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for row in power_json["decision_matrix"]:
        if row["m_hyp"] != 80:
            continue
        lines.append(
            f"| `{row['pair_key']}` | {row['family']} | `{100.0 * row['p_joint_feasible_at_n400']:.1f}%` | "
            f"`{row['mean_dc100_at_n400']:+.2f} pp` / `{row['mean_rho_at_n400']:.3f}x` | "
            f"{row['min_n_h_sup'] or 'FAIL(>1000)'} | {row['min_n_h_pareto_90'] or 'FAIL(>1000)'} | "
            f"{row['min_n_h_pareto_95'] or 'FAIL(>1000)'} | {row['min_n_h_pareto_100_sup'] or 'FAIL(>1000)'} |"
        )

    lines.extend([
        "",
        "### `M=320` 保守口径下通过任意功效门禁的对比臂",
        "",
    ])
    for row in power_json["decision_matrix"]:
        if row["m_hyp"] != 320:
            continue
        if any(row[k] is not None for k in ("min_n_h_sup", "min_n_h_pareto_90", "min_n_h_pareto_95", "min_n_h_pareto_100_sup")):
            lines.append(
                f"- `{row['pair_key']}` (`M=320`)：`H_sup N={row['min_n_h_sup']}` · "
                f"`Pareto 0.90x N={row['min_n_h_pareto_90']}` · `Pareto 0.95x N={row['min_n_h_pareto_95']}` · `Pareto <=1.0x(>0pp) N={row['min_n_h_pareto_100_sup']}`"
            )

    lines.extend(["", "### `p_zs` 零样本敏感性功效摘要 (`M=80`, `N_total = 300 / 500 / 700`)", ""])
    for pk, plist in power_json["p_zs_m80_power"].items():
        s_pts = "; ".join(
            f"N={r['n_total']}: feas={100*r['p_joint_feasible']:.1f}%, H_sup={100*r['p_h_sup_tango_gt0']:.1f}%, P90={100*r['p_h_pareto_90']:.1f}%"
            for r in plist
        )
        lines.append(f"- `{pk}`：{s_pts}")

    lines.extend([
        "",
        "## 三、图表产出",
        "",
        *[f"- [`{nm}.pdf`](figures/{nm}.pdf) / [`{nm}.png`](figures/{nm}.png)" for nm in fig_names],
    ])
    (out_dir / "LAYER4_POWER_AND_ORTHO_DECISION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Layer 4 10k joint power gate + G1.1 orthogonal frontier.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory.")
    parser.add_argument("--replot-only", action="store_true", help="Regenerate figures from cached JSON outputs.")
    args = parser.parse_args()

    if args.replot_only:
        ortho_cached = json.loads((args.out_dir / "g1_1_orthogonal_frontier.json").read_text(encoding="utf-8"))
        power_cached = json.loads((args.out_dir / "layer4_power_gate_10k.json").read_text(encoding="utf-8"))
        fig_names = _render_layer4_figures(
            args.out_dir / "figures",
            ortho_cached["p_adapt_m80_splits20"],
            ortho_cached["p_zs_5cohorts_m80"],
            ortho_cached["p_zs_5cohorts_m320"],
            power_cached["p_adapt_power"]["M80"],
        )
        print(f"[layer4-replot] Regenerated {len(fig_names)} figures -> {args.out_dir / 'figures'}", flush=True)
        return

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()

    # Load DevMath-711 (p_adapt) & 5-cohort p_zs
    dev_pool = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    suite = build_p0_arm_suite(dev_pool, include_shadow_1e10=False)
    base_s = suite["arms"]["Stable"]
    s_odd8 = evaluate_odd_layer_certificate_for_s_p0(
        dev_pool["paths"], dev_pool["scores"], suite["taus_h8"], horizon=8,
        pids=dev_pool["pids"], refs=dev_pool["refs"], needs_audit_policy="keep_orig", base_s_arm=base_s,
    )
    assert_s_odd8_active_k4_parity(base_s, s_odd8)

    x_k4 = extract_k4_feature_matrix(dev_pool["paths"], dev_pool["scores"], horizon=8)
    x_diff = extract_difficulty_feature_matrix(dev_pool["paths"])
    st4_tok = np.asarray(
        [build_prefix_state(seq[:4], ws[:4], horizon=8, k=4).cum_tokens for seq, ws in zip(dev_pool["paths"], dev_pool["scores"], strict=True)],
        dtype=np.float64,
    )
    gids = dev_pool["gids"]
    srcs = dev_pool["srcs"]
    splits_20 = [(f"split_{seed}", *_make_group_split_positions(gids, seed)) for seed in range(20)]
    loso_6 = [
        (
            holdout,
            np.asarray([i for i, s in enumerate(srcs) if s != holdout], dtype=np.int64),
            np.asarray([i for i, s in enumerate(srcs) if s == holdout], dtype=np.int64),
        )
        for holdout in DEVMATH_COHORTS
    ]

    # Line 2: G1.1 Exploratory Orthogonal Frontier across p_adapt (M=80/320, 20-splits & LOSO)
    ortho_padapt_m80 = _evaluate_ortho_for_splits(
        x_k4, x_diff, gids, base_s, s_odd8, suite, st4_tok, splits_20, n_hypotheses=80, seed_base=4080000
    )
    ortho_padapt_m320 = _evaluate_ortho_for_splits(
        x_k4, x_diff, gids, base_s, s_odd8, suite, st4_tok, splits_20, n_hypotheses=320, seed_base=4320000
    )
    ortho_loso_m80 = _evaluate_ortho_for_splits(
        x_k4, x_diff, gids, base_s, s_odd8, suite, st4_tok, loso_6, n_hypotheses=80, seed_base=4580000
    )
    ortho_loso_m320 = _evaluate_ortho_for_splits(
        x_k4, x_diff, gids, base_s, s_odd8, suite, st4_tok, loso_6, n_hypotheses=320, seed_base=4620000
    )
    print(f"[layer4-ortho] p_adapt M=80/320 splits + LOSO done in {time.perf_counter() - t0:.1f}s", flush=True)

    # Line 2 on 5-cohort zero-shot p_zs (n=571)
    pzs_pool = load_devmath711_strict(cohorts, wmap_key="p_zs")
    pzs_suite = build_p0_arm_suite(pzs_pool, include_shadow_1e10=False)
    pzs_base_s = pzs_suite["arms"]["Stable"]
    pzs_s_odd8 = evaluate_odd_layer_certificate_for_s_p0(
        pzs_pool["paths"], pzs_pool["scores"], pzs_suite["taus_h8"], horizon=8,
        pids=pzs_pool["pids"], refs=pzs_pool["refs"], needs_audit_policy="keep_orig", base_s_arm=pzs_base_s,
    )
    assert_s_odd8_active_k4_parity(pzs_base_s, pzs_s_odd8)
    pzs_x_k4 = extract_k4_feature_matrix(pzs_pool["paths"], pzs_pool["scores"], horizon=8)
    pzs_x_diff = extract_difficulty_feature_matrix(pzs_pool["paths"])
    pzs_st4_tok = np.asarray(
        [build_prefix_state(seq[:4], ws[:4], horizon=8, k=4).cum_tokens for seq, ws in zip(pzs_pool["paths"], pzs_pool["scores"], strict=True)],
        dtype=np.float64,
    )
    pzs_splits_20 = [(f"split_{seed}", *_make_group_split_positions(pzs_pool["gids"], seed)) for seed in range(20)]
    ortho_pzs_m80 = _evaluate_ortho_for_splits(
        pzs_x_k4, pzs_x_diff, pzs_pool["gids"], pzs_base_s, pzs_s_odd8, pzs_suite, pzs_st4_tok, pzs_splits_20, n_hypotheses=80, seed_base=5080000
    )
    ortho_pzs_m320 = _evaluate_ortho_for_splits(
        pzs_x_k4, pzs_x_diff, pzs_pool["gids"], pzs_base_s, pzs_s_odd8, pzs_suite, pzs_st4_tok, pzs_splits_20, n_hypotheses=320, seed_base=5320000
    )
    print(f"[layer4-ortho] p_zs M=80/320 done in {time.perf_counter() - t0:.1f}s", flush=True)

    # Strictly OOF 5-fold frozen (T, N) tensors for learned comparators & OOF parity audit
    oof_tensors: dict[str, dict[str, Any]] = {}
    oof_parity_audit: dict[str, Any] = {}
    oof_specs = [
        ("p_adapt_m80", 80, x_diff, x_k4, gids, base_s, s_odd8, st4_tok, suite["full_k8_tok_vec"], splits_20, ortho_padapt_m80["arms"]),
        ("p_adapt_m320", 320, x_diff, x_k4, gids, base_s, s_odd8, st4_tok, suite["full_k8_tok_vec"], splits_20, ortho_padapt_m320["arms"]),
        ("p_zs_m80", 80, pzs_x_diff, pzs_x_k4, pzs_pool["gids"], pzs_base_s, pzs_s_odd8, pzs_st4_tok, pzs_suite["full_k8_tok_vec"], pzs_splits_20, ortho_pzs_m80["arms"]),
    ]
    for tag, m_hyp, xd, xk, gg, bs_arm, so_arm, st4_v, k8_v, sp20, ref_arms in oof_specs:
        d_map: dict[str, Any] = {}
        d_map["B2_DifficultyOnly"] = build_oof_frozen_k4_arm(
            xd, gg, bs_arm, st4_v, k8_v, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=m_hyp, seed=6100 + m_hyp, policy_name="B2_DifficultyOnly_OOF"
        )
        d_map["S_Odd8_DifficultyOnly"] = build_oof_frozen_k4_arm(
            xd, gg, so_arm, st4_v, k8_v, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=m_hyp, seed=6200 + m_hyp, policy_name="S_Odd8_DifficultyOnly_OOF"
        )
        d_map["S+C"] = build_oof_frozen_k4_arm(
            xk, gg, bs_arm, st4_v, k8_v, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=m_hyp, seed=6300 + m_hyp, policy_name="S+C_OOF"
        )
        d_map["S_Odd8_SC"] = build_oof_frozen_k4_arm(
            xk, gg, so_arm, st4_v, k8_v, alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=m_hyp, seed=6400 + m_hyp, policy_name="S_Odd8_SC_OOF"
        )
        oof_tensors[tag] = d_map
        for anm, t_arm in d_map.items():
            ref_b = bs_arm if anm in ("B2_DifficultyOnly", "S+C") else so_arm
            ev_oof = _eval_arm_splits(t_arm, ref_b, sp20, k8_v, n_hypotheses=m_hyp)
            c_oof = float(ev_oof["full_service_mean_c100"])
            c_sp = float(ref_arms[anm]["full_service_mean_c100"])
            oof_parity_audit[f"{tag}::{anm}"] = {
                "oof_full_c100": c_oof,
                "split20_full_c100": c_sp,
                "delta_c100_pp": round(c_oof - c_sp, 4),
                "oof_full_tok": float(ev_oof["full_service_mean_tok"]),
                "split20_full_tok": float(ref_arms[anm]["full_service_mean_tok"]),
                "oof_n_feasible": int(ev_oof["n_feasible"]),
            }

    g1_1_payload = {
        "git_head": _git_head(),
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "candidate_stage": "G1.1_exploratory",
        "p_adapt_m80_splits20": ortho_padapt_m80,
        "p_adapt_m320_splits20": ortho_padapt_m320,
        "p_adapt_m80_loso6": ortho_loso_m80,
        "p_adapt_m320_loso6": ortho_loso_m320,
        "p_zs_5cohorts_m80": {
            "n_problems": len(pzs_pool["pids"]),
            "missing_cohorts": pzs_pool["missing_wmap_cohorts"],
            **ortho_pzs_m80,
        },
        "p_zs_5cohorts_m320": {
            "n_problems": len(pzs_pool["pids"]),
            "missing_cohorts": pzs_pool["missing_wmap_cohorts"],
            **ortho_pzs_m320,
        },
        "oof_parity_audit": oof_parity_audit,
    }
    _write_json(args.out_dir / "g1_1_orthogonal_frontier.json", g1_1_payload)
    print(f"[layer4-ortho] g1_1_orthogonal_frontier.json written ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Line 1: Vectorized LTT Parity Checks + 10,000-rep Joint Power Gate
    pre_h8 = precompute_prefix_grid_states(dev_pool["paths"], dev_pool["scores"], (2, 4, 6, 8), 8, cluster_mode="v2_online", angle_mode="strict")
    ns_stream = evaluate_next_sample_stream_p0(
        dev_pool["paths"], dev_pool["scores"], (2, 4, 6, 8), horizon=8, precomputed=pre_h8,
        pids=dev_pool["pids"], refs=dev_pool["refs"], needs_audit_policy="keep_orig",
    )
    full_k8_vec = suite["full_k8_tok_vec"]

    for m_hyp in (80, 320):
        for arm_nm, arm_obj in (("S_Odd8", s_odd8), ("P", suite["arms"]["P"]), ("K2_then_Exact8", suite["arms"]["K2_then_Exact8"])):
            assert_vectorized_ltt_parity(
                arm_obj["acc"], arm_obj["corr"], arm_obj["tok"], full_k8_vec,
                alpha=ALPHA, n_hypotheses=m_hyp, budget_frac=CAP_FRAC, n_cal=200, n_checks=50, seed=9000 + m_hyp,
            )
    print("[layer4-power] Vectorized LTT parity assertions PASSED for S_Odd8, P, K2_then_Exact8 (M=80/320)", flush=True)

    n_pairs = [(100, 100), (150, 150), (200, 200), (250, 250), (300, 300), (400, 400), (500, 500)]
    wt_by_neval = {ne: build_bootstrap_weights(ne, n_boot=N_BOOT, seed=20261214) for _, ne in n_pairs}
    wt_by_neval[350] = build_bootstrap_weights(350, n_boot=N_BOOT, seed=20261214)

    power_results: dict[str, dict[str, list[dict[str, Any]]]] = {"M80": {}, "M320": {}}
    decision_matrix: list[dict[str, Any]] = []
    boot_val_pairs = {
        ("S_Odd8_vs_P", 250, 80),
        ("S_Odd8_vs_K6", 250, 80),
        ("S_Odd8_DifficultyOnly_OOF_vs_P", 250, 80),
        ("S_Odd8_DifficultyOnly_OOF_vs_K6", 250, 80),
    }

    for m_hyp in (80, 320):
        m_key = f"M{m_hyp}"
        lut = precompute_max_allowed_errors(500, ALPHA, m_hyp, delta=LTT_DELTA)
        oof_m = oof_tensors[f"p_adapt_m{m_hyp}"]
        arm_catalog = {
            "S_Odd8": s_odd8,
            "Stable": base_s,
            "P": suite["arms"]["P"],
            "K6": suite["arms"]["K6"],
            "F2R3_LTT": suite["arms"]["F2R3_LTT"],
            "ReASC_LTT": suite["arms"]["ReASC_LTT"],
            "NextSample_StreamMarginal_LTT": ns_stream,
            "K2_then_Exact8": suite["arms"]["K2_then_Exact8"],
            "B2_DifficultyOnly_OOF": oof_m["B2_DifficultyOnly"],
            "S_Odd8_DifficultyOnly_OOF": oof_m["S_Odd8_DifficultyOnly"],
        }
        pair_specs = [
            ("F1_CoreMechanism", "S_Odd8_vs_P", "S_Odd8", "P"),
            ("F2_External", "S_Odd8_vs_K6", "S_Odd8", "K6"),
            ("F2_External", "S_Odd8_vs_F2R3_LTT", "S_Odd8", "F2R3_LTT"),
            ("F2_External", "S_Odd8_vs_ReASC_LTT", "S_Odd8", "ReASC_LTT"),
            ("F2_External", "S_Odd8_vs_NextSample_StreamMarginal_LTT", "S_Odd8", "NextSample_StreamMarginal_LTT"),
            ("F3_StrongControl", "S_Odd8_vs_K2_then_Exact8", "S_Odd8", "K2_then_Exact8"),
            ("F3_StrongControl", "S_Odd8_vs_B2_DifficultyOnly_OOF", "S_Odd8", "B2_DifficultyOnly_OOF"),
            ("F4_G1_1_Ortho", "S_Odd8_DifficultyOnly_OOF_vs_P", "S_Odd8_DifficultyOnly_OOF", "P"),
            ("F4_G1_1_Ortho", "S_Odd8_DifficultyOnly_OOF_vs_Stable", "S_Odd8_DifficultyOnly_OOF", "Stable"),
            ("F4_G1_1_Ortho", "S_Odd8_DifficultyOnly_OOF_vs_K2_then_Exact8", "S_Odd8_DifficultyOnly_OOF", "K2_then_Exact8"),
            ("F4_G1_1_Ortho", "S_Odd8_DifficultyOnly_OOF_vs_K6", "S_Odd8_DifficultyOnly_OOF", "K6"),
            ("F4_G1_1_Ortho", "S_Odd8_DifficultyOnly_OOF_vs_F2R3_LTT", "S_Odd8_DifficultyOnly_OOF", "F2R3_LTT"),
            ("F4_G1_1_Ortho", "S_Odd8_DifficultyOnly_OOF_vs_B2_DifficultyOnly_OOF", "S_Odd8_DifficultyOnly_OOF", "B2_DifficultyOnly_OOF"),
        ]
        for p_idx, (fam, pkey, a_nm, b_nm) in enumerate(pair_specs):
            rows_p: list[dict[str, Any]] = []
            for n_cal, n_eval in n_pairs:
                vfn = paired_cost_ratio_bootstrap if (pkey, n_eval, m_hyp) in boot_val_pairs else None
                res_mc = run_joint_power_mc_pair(
                    arm_catalog[a_nm],
                    arm_catalog[b_nm],
                    full_k8_vec,
                    lut,
                    n_cal=n_cal,
                    n_eval=n_eval,
                    budget_frac=CAP_FRAC,
                    alpha=ALPHA,
                    sim_reps=SIM_REPS,
                    sim_chunk=500,
                    wt=wt_by_neval[n_eval],
                    seed=800000 + m_hyp * 100 + p_idx,
                    validate_boot_fn=vfn,
                )
                rows_p.append(res_mc)
            power_results[m_key][pkey] = rows_p
            r400 = next(r for r in rows_p if r["n_total"] == 400)
            decision_matrix.append(
                {
                    "m_hyp": m_hyp,
                    "family": fam,
                    "pair_key": pkey,
                    "arm_a": a_nm,
                    "arm_b": b_nm,
                    "p_joint_feasible_at_n400": r400["p_joint_feasible"],
                    "mean_dc100_at_n400": r400["jf_delta_c100_mean_pp"] or 0.0,
                    "mean_rho_at_n400": r400["jf_rho_mean"] or 1.0,
                    "min_n_feas_90": _min_n_passing(rows_p, "feas_gate_pass_90"),
                    "min_n_h_sup": _min_n_passing(rows_p, "power_gate_h_sup_pass"),
                    "min_n_h_pareto_90": _min_n_passing(rows_p, "power_gate_h_pareto_90_pass"),
                    "min_n_h_pareto_95": _min_n_passing(rows_p, "power_gate_h_pareto_95_pass"),
                    "min_n_h_pareto_100_sup": _min_n_passing(rows_p, "power_gate_h_pareto_100_sup_pass"),
                }
            )
            print(f"[layer4-power] {m_key} {pkey} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Family 5: p_zs sensitivity (M=80, N_total = 300, 500, 700)
    lut80 = precompute_max_allowed_errors(500, ALPHA, 80, delta=LTT_DELTA)
    pzs_oof_80 = oof_tensors["p_zs_m80"]
    pzs_catalog = {
        "S_Odd8": pzs_s_odd8,
        "Stable": pzs_base_s,
        "K2_then_Exact8": pzs_suite["arms"]["K2_then_Exact8"],
        "S_Odd8_SC_OOF": pzs_oof_80["S_Odd8_SC"],
        "S_Odd8_DifficultyOnly_OOF": pzs_oof_80["S_Odd8_DifficultyOnly"],
    }
    pzs_power: dict[str, list[dict[str, Any]]] = {}
    pzs_pair_specs = [
        ("S_Odd8_vs_Stable_pzs", "S_Odd8", "Stable"),
        ("S_Odd8_SC_OOF_vs_Stable_pzs", "S_Odd8_SC_OOF", "Stable"),
        ("S_Odd8_DifficultyOnly_OOF_vs_Stable_pzs", "S_Odd8_DifficultyOnly_OOF", "Stable"),
        ("S_Odd8_SC_OOF_vs_K2_then_Exact8_pzs", "S_Odd8_SC_OOF", "K2_then_Exact8"),
    ]
    for z_idx, (zkey, za, zb) in enumerate(pzs_pair_specs):
        zrows = []
        for n_cal, n_eval in ((150, 150), (250, 250), (350, 350)):
            zrows.append(
                run_joint_power_mc_pair(
                    pzs_catalog[za],
                    pzs_catalog[zb],
                    pzs_suite["full_k8_tok_vec"],
                    lut80,
                    n_cal=n_cal,
                    n_eval=n_eval,
                    budget_frac=CAP_FRAC,
                    alpha=ALPHA,
                    sim_reps=SIM_REPS,
                    sim_chunk=500,
                    wt=wt_by_neval[n_eval],
                    seed=950000 + z_idx,
                )
            )
        pzs_power[zkey] = zrows
    print(f"[layer4-power] p_zs sensitivity complete ({time.perf_counter() - t0:.1f}s)", flush=True)

    power_payload = {
        "git_head": _git_head(),
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "config": {
            "alpha": ALPHA,
            "delta": LTT_DELTA,
            "budget_frac": CAP_FRAC,
            "sim_reps": SIM_REPS,
            "n_boot": N_BOOT,
            "n_pairs": [list(p) for p in n_pairs],
        },
        "decision_matrix": decision_matrix,
        "p_adapt_power": power_results,
        "p_zs_m80_power": pzs_power,
    }
    _write_json(args.out_dir / "layer4_power_gate_10k.json", power_payload)

    fig_names = _render_layer4_figures(
        args.out_dir / "figures",
        ortho_padapt_m80,
        ortho_pzs_m80,
        ortho_pzs_m320,
        power_results["M80"],
    )
    _write_decision_report(args.out_dir, g1_1_payload, power_payload, fig_names)
    print(
        f"[layer4] COMPLETE in {time.perf_counter() - t0:.2f}s -> {args.out_dir} | figs={len(fig_names)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
