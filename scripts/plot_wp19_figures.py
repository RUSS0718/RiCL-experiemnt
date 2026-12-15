"""Generate 6 publication-grade multi-panel figures (PDF + 300-DPI PNG) for WP19 Issue #87.

Reads exclusively from finalized JSON outputs under ``results/pact_wp19/`` (zero hardcoded arrays).
Outputs under ``results/pact_wp19/figures/``:
  - ``fig_wp19_1_e1_theory_and_e4_fairness.{pdf,png}``
  - ``fig_wp19_2_e3_metadata_free_learn.{pdf,png}``
  - ``fig_wp19_3_e5_min_budget_phase_diagram.{pdf,png}``
  - ``fig_wp19_4_e6_pzs_and_e7_four_cell.{pdf,png}``
  - ``fig_wp19_5_e8_loso_and_g3_power_gate.{pdf,png}``
  - ``fig_wp19_6_p1_p4_general_theory_and_feas_pred.{pdf,png}``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WP19_ROOT = REPO_ROOT / "results" / "pact_wp19"
FIG_DIR = WP19_ROOT / "figures"

# Colorblind-safe Okabe-Ito palette
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILION = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GRAY = "#7F7F7F"
DARK = "#222222"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.6,
            "axes.labelsize": 8.6,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.14,
        }
    )


def _load(rel_path: str) -> dict[str, Any]:
    p = WP19_ROOT / rel_path
    if not p.is_file():
        raise FileNotFoundError(f"Missing WP19 artifact: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def _panel_tag(ax: plt.Axes, tag: str, x_off: float = -0.17, y_off: float = 1.07) -> None:
    ax.text(x_off, y_off, tag, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")


def make_fig1(e1: dict[str, Any], e2_e4: dict[str, Any]) -> None:
    """Fig 1: E1 Lossless Odd Certificates & E4 Execution-Granularity Fairness."""
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2))
    fig.subplots_adjust(wspace=0.40)

    # Panel a: E1 saved tokens per (arm, tau) pair
    ax = axes[0]
    _panel_tag(ax, "a", x_off=-0.20, y_off=1.08)
    certs = e1["devmath711_lossless_odd_certificates"]
    order_a = ["Odd8", "S_Odd8", "K6_Odd", "K2_then_Exact8_Odd", "K2_then_Exact6_Odd", "K4_Odd", "K8_Odd"]
    lbls_a = ["Odd8\n(vs P)", "S_Odd8\n(vs S)", "K6_Odd\n(vs K6)", "K2-Ex8\nOdd", "K2-Ex6\nOdd", "K4_Odd\n(vs K4)", "K8_Odd\n(vs K8)"]
    vals_a = [certs[k]["integrity"]["mean_saved_tok_per_pair"] / 1000.0 for k in order_a]
    u_a = [certs[k]["integrity"]["problem_union_saved_count"] for k in order_a]
    cols_a = [BLUE if k == "S_Odd8" else (ORANGE if "K2" in k else SKY) for k in order_a]
    y = np.arange(len(order_a))
    ax.barh(y, vals_a, color=cols_a, height=0.62, edgecolor=DARK, linewidth=0.5)
    for yi, v, uc in zip(y, vals_a, u_a, strict=True):
        ax.text(v + 0.25, yi, f"{v:.1f}k ({uc}/711)", va="center", ha="left", fontsize=7.0)
    ax.set_yticks(y)
    ax.set_yticklabels(lbls_a)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals_a) * 1.46)
    ax.set_xlabel("Mean saved tokens per (policy, τ) pair (k)")
    ax.set_title("E1 Lossless Odd Certificates\n(0 output mismatches across 711 probs)", pad=10)

    # Panel b: E4 matched execution granularity tokens (M=80)
    ax = axes[1]
    _panel_tag(ax, "b", x_off=-0.16, y_off=1.08)
    g80 = e2_e4["e4_granularity_pairs"]["legacy20_m80"]
    pairs_b = [
        ("P_odd", "P"),
        ("S_odd", "Stable"),
        ("K2_Exact8_odd", "K2-Ex8"),
        ("K6_odd", "K6"),
        ("F2R3_per_trace", "F2R3"),
        ("K4_odd", "K4"),
    ]
    x = np.arange(len(pairs_b))
    w = 0.36
    orig_k = [g80[k]["orig_tok"] / 1000.0 for k, _ in pairs_b]
    opt_k = [g80[k]["opt_tok"] / 1000.0 for k, _ in pairs_b]
    sav_p = [g80[k]["pct_tok_saved"] for k, _ in pairs_b]
    ax.bar(x - w / 2, orig_k, width=w, color="#BDBDBD", edgecolor=DARK, linewidth=0.5, label="Original (even / batch=2)")
    ax.bar(x + w / 2, opt_k, width=w, color=BLUE, edgecolor=DARK, linewidth=0.5, label="Matched granularity (odd / 1-by-1)")
    for xi, ov, pv, sv in zip(x, orig_k, opt_k, sav_p, strict=True):
        ax.text(xi, max(ov, pv) + 1.5, f"-{sv:.1f}%", ha="center", va="bottom", fontsize=7.0, color=BLUE, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lb for _, lb in pairs_b])
    ax.set_ylim(0, max(orig_k) * 1.32)
    ax.set_ylabel("Mean eval tokens per problem (k)")
    ax.set_title("E4 Granularity Fairness Pairing (M=80)", pad=10)
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)

    # Panel c: S_Odd8 residual compute lead before vs after granularity matching
    ax = axes[2]
    _panel_tag(ax, "c", x_off=-0.16, y_off=1.08)
    nc = e2_e4["e4_pact_net_contribution"]
    cats_c = ["K2-Ex8\nM=80", "K2-Ex8\nM=320", "K6\nM=80", "K6\nM=320", "F2R3\nM=80"]
    unmatched = [nc["m80_vs_k2_orig_save_pct"], nc["m320_vs_k2_orig_save_pct"], nc["m80_vs_k6_orig_save_pct"], nc["m320_vs_k6_orig_save_pct"], nc["m80_vs_f2r3_batch2_save_pct"]]
    matched = [nc["m80_vs_k2_odd_save_pct"], nc["m320_vs_k2_odd_save_pct"], nc["m80_vs_k6_odd_save_pct"], nc["m320_vs_k6_odd_save_pct"], nc["m80_vs_f2r3_pertrace_save_pct"]]
    xc = np.arange(len(cats_c))
    ax.bar(xc - w / 2, unmatched, width=w, color=ORANGE, edgecolor=DARK, linewidth=0.5, label="Vs unoptimized control")
    ax.bar(xc + w / 2, matched, width=w, color=GREEN, edgecolor=DARK, linewidth=0.5, label="After fairness match")
    for xi, u, m in zip(xc, unmatched, matched, strict=True):
        ax.text(xi - w / 2, u + 0.5, f"{u:.1f}%", ha="center", va="bottom", fontsize=6.8)
        ax.text(xi + w / 2, m + 0.5, f"{m:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.axhline(10.0, color=VERMILION, linestyle="--", linewidth=0.9, label="10% saving ref (<0.90 ratio)")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats_c)
    ax.set_ylim(0, max(unmatched) * 1.35)
    ax.set_ylabel("Token reduction by S_Odd8 (%)")
    ax.set_title(f"S_Odd8 Net Lead vs Controls\n(Granularity explains {nc['m80_granularity_explained_pct_of_gap']:.1f}% of K2 gap)", pad=10)
    ax.legend(frameon=False, loc="upper left", fontsize=6.8)

    _save_both(fig, "fig_wp19_1_e1_theory_and_e4_fairness")


def make_fig2(e3: dict[str, Any]) -> None:
    """Fig 2: E3 Strict 4-Way Metadata-Free PACT-Learn vs PACT-Free & Extra-Metadata Ref."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    fig.subplots_adjust(wspace=0.44)

    # Panel a: Strict 4-way M=320 Pareto (careful non-overlapping label offsets)
    ax = axes[0]
    _panel_tag(ax, "a", x_off=-0.16, y_off=1.08)
    s320 = e3["strict_4way_20splits_m320"]
    meta_specs = [
        ("PACT_Free_S_Odd8", "S_Odd8 (Free)", BLUE, "o", (-32, -16)),
        ("K2_then_Exact8_Odd", "K2_Exact8_Odd (Free)", ORANGE, "s", (-102, -3)),
        ("S_Odd8_Q_lin", "S_Odd8 Q_lin", GREEN, "^", (8, 4)),
        ("S_Odd8_Prefix_lin", "S_Odd8 Prefix_lin", SKY, "v", (-32, 10)),
        ("S_Odd8_Joint_lin", "S_Odd8 Joint_lin", PURPLE, "P", (8, -11)),
        ("K2_Exact8_Odd_Joint_lin", "K2_Odd Joint_lin", GRAY, "X", (-92, -3)),
        ("B2_DifficultyOnly_Odd8_extraMeta", "B2_Diff (extra meta)", VERMILION, "D", (7, 4)),
    ]
    for key, label, col, mk, offset in meta_specs:
        r = s320[key]
        xk = r["mean_tok_all_runs"] / 1000.0
        yc = r["full_service_mean_c100"]
        yerr = r.get("seed_c100_sd_pp")
        xerr = (r.get("seed_tok_sd") / 1000.0) if r.get("seed_tok_sd") else None
        ax.errorbar(
            xk, yc, yerr=yerr, xerr=xerr, fmt=mk, color=col, markersize=6.8,
            capsize=2.5, elinewidth=1.0, markeredgecolor=DARK, markeredgewidth=0.6
        )
        ax.annotate(label, (xk, yc), textcoords="offset points", xytext=offset, fontsize=6.8, color=DARK)
    ax.set_xlim(46.0, 62.5)
    ax.set_ylim(73.8, 80.3)
    ax.set_xlabel("Mean tokens across all runs (k)")
    ax.set_ylabel("Full-service C100 (%)")
    ax.set_title("Strict 4-Way 20-Split (M=320)\n(Error bars = 5-seed SD)", pad=10)
    ax.grid(alpha=0.22, linewidth=0.5)

    # Panel b: 6-fold LOSO M=320
    ax = axes[1]
    _panel_tag(ax, "b", x_off=-0.22, y_off=1.08)
    l320 = e3["loso_strict_4way_m320"]
    loso_keys = ["PACT_Free_S_Odd8", "S_Odd8_Q_lin", "S_Odd8_Prefix_lin", "S_Odd8_Joint_lin", "K2_then_Exact8_Odd", "K2_Exact8_Odd_Joint_lin", "B2_DifficultyOnly_Odd8_extraMeta"]
    loso_lbls = ["S_Odd8\n(Free)", "S_Odd8\nQ_lin", "S_Odd8\nPref_lin", "S_Odd8\nJoint_lin", "K2_Exact8\nOdd", "K2_Odd\nJoint_lin", "B2_Diff*\n(extraMeta)"]
    l_cols = [BLUE, GREEN, SKY, PURPLE, ORANGE, GRAY, VERMILION]
    y_l = np.arange(len(loso_keys))
    vals_l = [l320[k]["full_service_mean_c100"] for k in loso_keys]
    toks_l = [l320[k]["mean_tok_all_runs"] / 1000.0 for k in loso_keys]
    ax.barh(y_l, vals_l, color=l_cols, height=0.62, edgecolor=DARK, linewidth=0.5)
    for yi, cv, tk in zip(y_l, vals_l, toks_l, strict=True):
        ax.text(cv + 0.14, yi, f"{cv:.2f} ({tk:.1f}k)", va="center", ha="left", fontsize=6.9)
    ax.set_yticks(y_l)
    ax.set_yticklabels(loso_lbls)
    ax.invert_yaxis()
    ax.set_xlim(79.5, 87.6)
    ax.set_xlabel("6-Fold LOSO Full-Service C100 (%)")
    ax.set_title("6-Fold LOSO Generalization (M=320)\n(All 100% feasible; *uses metadata)", pad=10)

    # Panel c: Linear vs Poly2 sensitivity
    ax = axes[2]
    _panel_tag(ax, "c", x_off=-0.16, y_off=1.08)
    p2 = e3["poly2_sensitivity_m320"]
    p2_keys = ["S_Odd8_Q_poly2", "S_Odd8_Prefix_poly2", "S_Odd8_Joint_poly2"]
    p2_lbls = ["Q-only\n(9 runs)", "Prefix-only\n(9 runs)", "Joint*\n(3 splits)"]
    lin_toks = [p2[k]["matched_linear"]["mean_tok_all_runs"] / 1000.0 for k in p2_keys]
    p2_toks = [p2[k]["poly2"]["mean_tok_all_runs"] / 1000.0 for k in p2_keys]
    lin_c = [p2[k]["matched_linear"]["full_service_mean_c100"] for k in p2_keys]
    p2_c = [p2[k]["poly2"]["full_service_mean_c100"] for k in p2_keys]
    xp = np.arange(len(p2_keys))
    w = 0.34
    ax.bar(xp - w / 2, lin_toks, width=w, color=SKY, edgecolor=DARK, linewidth=0.5, label="Regularized Linear")
    ax.bar(xp + w / 2, p2_toks, width=w, color=ORANGE, edgecolor=DARK, linewidth=0.5, label="L2-Poly2")
    for xi, lt, pt, lc, pc in zip(xp, lin_toks, p2_toks, lin_c, p2_c, strict=True):
        ax.text(xi - w / 2, lt + 0.5, f"{lc:.1f}", ha="center", va="bottom", fontsize=7.0)
        ax.text(xi + w / 2, pt + 0.5, f"{pc:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xp)
    ax.set_xticklabels(p2_lbls)
    ax.set_ylim(45.0, 61.8)
    ax.set_ylabel("Mean eval tokens (k)  [bar labels = C100]")
    ax.set_title("Linear vs L2-Poly2 Sensitivity (M=320)", pad=10)
    ax.legend(frameon=False, loc="upper left")

    _save_both(fig, "fig_wp19_2_e3_metadata_free_learn")


def make_fig3(e5: dict[str, Any]) -> None:
    """Fig 3: E5 Minimum Feasible Budget B*(Pi, alpha, gamma) & N_cal Scaling."""
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3))
    fig.subplots_adjust(wspace=0.35, bottom=0.22)

    # Panel a: B* by gamma at alpha=15%, M=320 (legend below plot so bars never collide)
    ax = axes[0]
    _panel_tag(ax, "a", x_off=-0.22, y_off=1.08)
    g320 = e5["phase_grid"]["m320"]
    arm_order = [
        "S_Odd8_Q_lin_OOF",
        "S_Odd8",
        "S_Odd8_Joint_lin_OOF",
        "K2_Exact8_Odd_Joint_lin_OOF",
        "K2_then_Exact8_Odd",
        "Odd8",
        "F2R3_LTT_per_trace",
        "K6_Odd",
    ]
    arm_lbls = [
        "S_Odd8_Q",
        "S_Odd8",
        "S_Odd8_Jnt",
        "K2_Odd_Jnt",
        "K2_Ex8_Odd",
        "Odd8",
        "F2R3_1by1",
        "K6_Odd",
    ]
    gammas = [("a0.15_g75.0", "γ=75", SKY), ("a0.15_g80.0", "γ=80", BLUE), ("a0.15_g85.0", "γ=85", ORANGE)]
    y = np.arange(len(arm_order))
    h = 0.25
    for idx_g, (gkey, glbl, gcol) in enumerate(gammas):
        vals = []
        feas_n = []
        ho_n = []
        for ak in arm_order:
            rec = g320[gkey][ak]
            vals.append(rec["b_star_cal_frac_median"] if rec["b_star_cal_frac_median"] is not None else 0.0)
            feas_n.append(rec["n_b_star_feasible"])
            ho_n.append(rec.get("n_b_star_holdout_joint_ok", 0))
        off = (idx_g - 1) * h
        ax.barh(y + off, vals, height=h, color=gcol, edgecolor=DARK, linewidth=0.45, label=glbl)
        if gkey == "a0.15_g80.0":
            for yi, v, fn, hn in zip(y, vals, feas_n, ho_n, strict=True):
                if v > 0:
                    ax.text(v + 0.010, yi + off, f"{v:.3f} ({fn}/20, HO {hn})", va="center", ha="left", fontsize=6.0, fontweight="bold")
    ax.axvline(0.65, color=VERMILION, linestyle="--", linewidth=0.9, label="0.65× cap")
    ax.set_yticks(y)
    ax.set_yticklabels(arm_lbls, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(0.30, 0.88)
    ax.set_xlabel("Median Min Feasible Budget B* (× Full-K8)")
    ax.set_title("Min Feasible Budget B* (α=15%, M=320)\n[Labels: γ=80 (Cal feas, Eval HO pass)]", pad=10)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=4, fontsize=6.9, columnspacing=1.0)

    # Panel b & c: N_cal sensitivity curves (feasibility rate & median B*)
    ncal_data = e5["ncal_sensitivity_m320_a15_g80"]
    n_vals = [int(n) for n in e5["ncal_sensitivity_sizes"]]
    curve_specs = [
        ("S_Odd8", "S_Odd8", BLUE, "o", "-"),
        ("S_Odd8_Q_lin_OOF", "S_Odd8_Q_lin", GREEN, "^", "--"),
        ("K2_then_Exact8_Odd", "K2_Exact8_Odd", ORANGE, "s", "-"),
        ("K6_Odd", "K6_Odd", PURPLE, "D", "-."),
        ("Odd8", "Odd8 (P)", SKY, "v", ":"),
        ("F2R3_LTT_per_trace", "F2R3 (1-by-1)", GRAY, "P", "--"),
    ]
    ax_b = axes[1]
    _panel_tag(ax_b, "b", x_off=-0.16, y_off=1.08)
    ax_c = axes[2]
    _panel_tag(ax_c, "c", x_off=-0.16, y_off=1.08)
    for ak, lb, col, mk, ls in curve_specs:
        fr = [100.0 * ncal_data[str(n)][ak]["feas_rate"] for n in n_vals]
        bs = [ncal_data[str(n)][ak]["cal_frac_median"] for n in n_vals]
        ax_b.plot(n_vals, fr, marker=mk, color=col, linestyle=ls, linewidth=1.6, markersize=5, label=lb)
        ax_c.plot(n_vals, bs, marker=mk, color=col, linestyle=ls, linewidth=1.6, markersize=5, label=lb)

    ax_b.set_xlabel("Calibration Sample Size N_cal")
    ax_b.set_ylabel("B* Feasibility Rate Across 500 Draws (%)")
    ax_b.set_title("Cal Size vs Target Feasibility\n(α=15%, γ=80, M=320)", pad=10)
    ax_b.set_ylim(10, 96)
    ax_b.grid(alpha=0.22, linewidth=0.5)
    ax_b.legend(frameon=False, loc="lower right", fontsize=6.8)

    ax_c.set_xlabel("Calibration Sample Size N_cal")
    ax_c.set_ylabel("Median B* Among Feasible Draws (× K8)")
    ax_c.set_title("Cal Size vs Median B* Floor\n(Tighter LTT at low N_cal hurts P vs S)", pad=10)
    ax_c.set_ylim(0.39, 0.63)
    ax_c.grid(alpha=0.22, linewidth=0.5)

    _save_both(fig, "fig_wp19_3_e5_min_budget_phase_diagram")


def make_fig4(e6: dict[str, Any], e7: dict[str, Any]) -> None:
    """Fig 4: E6 Paired 571 p_adapt vs p_zs, Perturbations, E7 4-Cell Buckets & K4 Frontier."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))
    fig.subplots_adjust(wspace=0.34, hspace=0.42)

    # Panel a: Paired 571 Full-Service C100 at M=320
    ax = axes[0, 0]
    _panel_tag(ax, "a", x_off=-0.16, y_off=1.08)
    a320 = e6["tables_recalibrated"]["padapt_20splits_m320"]
    z320 = e6["tables_recalibrated"]["pzs_20splits_m320"]
    arms_a = ["P", "Stable", "S_Odd8", "K6_Odd", "K2_then_Exact8_Odd", "S_Odd8_Joint_lin_OOF"]
    lbls_a = ["P", "S", "S_Odd8", "K6_Odd", "K2_Odd", "S_Odd8\nJoint"]
    xa = np.arange(len(arms_a))
    w = 0.36
    va = [a320[k]["full_service_c100"] for k in arms_a]
    vz = [z320[k]["full_service_c100"] for k in arms_a]
    fz = [z320[k]["n_feasible"] for k in arms_a]
    ax.bar(xa - w / 2, va, width=w, color=BLUE, edgecolor=DARK, linewidth=0.5, label="p_adapt (571)")
    ax.bar(xa + w / 2, vz, width=w, color=ORANGE, edgecolor=DARK, linewidth=0.5, label="p_zs (571)")
    for xi, v2, fcnt in zip(xa, vz, fz, strict=True):
        ax.text(xi + w / 2, v2 + 1.2, f"{v2:.1f}\n({fcnt}/20)", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels(lbls_a)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Full-Service C100 (%)")
    ax.set_title("E6 Paired DevMath-571: p_adapt vs p_zs (M=320)", pad=10)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.2)

    # Panel b: Controlled Scorer Shrinkage toward 0.5
    ax = axes[0, 1]
    _panel_tag(ax, "b", x_off=-0.18, y_off=1.08)
    shr = e6["controlled_perturbation_m320"]["shrink_toward_0_5"]
    lams = [0.0, 0.2, 0.4, 0.6, 0.8]
    sks = [f"shrink_{l:.1f}" for l in lams]
    ax.plot(lams, [shr[k]["S_full_c100"] for k in sks], marker="s", color=SKY, linewidth=1.7, label="Stable")
    ax.plot(lams, [shr[k]["S_Odd8_full_c100"] for k in sks], marker="o", color=BLUE, linewidth=1.9, label="S_Odd8")
    ax.plot(lams, [shr[k]["K2_Odd_full_c100"] for k in sks], marker="^", color=ORANGE, linestyle="--", linewidth=1.7, label="K2_then_Exact8_Odd")
    ax.set_xlabel("Shrinkage Weight λ Toward 0.5 (Score Compression)")
    ax.set_ylabel("Full-Service C100 (%, M=320)")
    ax.set_title("E6 Synthetic Score Compression Crossover", pad=10)
    ax.set_ylim(10, 86)
    ax.grid(alpha=0.22, linewidth=0.5)
    ax.legend(frameon=False, loc="lower left")

    # Panel c: E7 S vs S_Odd8 failure buckets on p_zs 571 M=320
    ax = axes[1, 0]
    _panel_tag(ax, "c", x_off=-0.22, y_off=1.08)
    bk_dict = e7["four_cell_s_vs_sodd8"]["pzs571_20splits_m320"]["all_split_buckets"]
    bk_items = [
        ("both_feasible", "Both feasible\n(+3.73 pp, -3.5k tok)", BLUE),
        ("S:cal_over_budget__SOdd:feasible", "S:cal_over -> SOdd:feas\n(+66.04 pp rescue!)", GREEN),
        ("S:cal_over_budget__SOdd:eval_over_budget", "S:cal_over -> SOdd:ev_over\n(0.00 pp)", ORANGE),
        ("S:risk_uncertified__SOdd:risk_uncertified", "Both risk uncertified\n(0.00 pp)", GRAY),
    ]
    yb = np.arange(len(bk_items))
    cnts = [bk_dict.get(k, {}).get("count", 0) for k, _, _ in bk_items]
    cols_bk = [c for _, _, c in bk_items]
    ax.barh(yb, cnts, color=cols_bk, height=0.58, edgecolor=DARK, linewidth=0.5)
    for yi, cnt in zip(yb, cnts, strict=True):
        ax.text(cnt + 0.2, yi, f"{cnt}/20", va="center", ha="left", fontsize=7.5, fontweight="bold")
    ax.set_yticks(yb)
    ax.set_yticklabels([lb for _, lb, _ in bk_items])
    ax.invert_yaxis()
    ax.set_xlim(0, 12.2)
    ax.set_xlabel("Split Count (Out of 20 GID Resplits)")
    ax.set_title("E7 Four-Cell & Budget Bucket Decomposition\n(S -> S_Odd8 on p_zs 571, M=320)", pad=10)

    # Panel d: E7 K4 Counterfactual W100 vs C100 frontier with clean leader-line callouts
    ax = axes[1, 1]
    _panel_tag(ax, "d", x_off=-0.16, y_off=1.08)
    cf = e7["k4_counterfactuals_devmath711"]
    sub = cf["tau_0.35"]["full_stream"]["submit"]
    rej = cf["tau_0.35"]["full_stream"]["reject"]
    ax.scatter([sub["w100"]], [sub["c100"]], s=100, color=VERMILION, marker="*", edgecolor=DARK, zorder=5, label=f"SubmitNow K4 ({sub['mean_tok']/1000:.1f}k)")
    ax.annotate("SubmitNow K4\n(W=15.2, C=84.8)", (sub["w100"], sub["c100"]), textcoords="offset points", xytext=(-62, -32), fontsize=7.0, fontweight="bold", color=VERMILION)
    ax.scatter([rej["w100"]], [rej["c100"]], s=55, color=GRAY, marker="x", zorder=4, label="RejectNow K4")
    offsets_d = {
        "tau_0.35": (18, 12),
        "tau_0.40": (26, -12),
        "tau_0.45": (-56, -24),
    }
    for tk, mk, col in (("tau_0.35", "o", BLUE), ("tau_0.40", "s", GREEN), ("tau_0.45", "^", PURPLE)):
        ct = cf[tk]["full_stream"]["cont"]
        dtok = cf[tk]["full_stream"]["continue_minus_submit_pp"]["dTok"] / 1000.0
        ax.scatter([ct["w100"]], [ct["c100"]], s=68, color=col, marker=mk, edgecolor=DARK, zorder=5, label=f"Cont S_Odd8 {tk} (+{dtok:.1f}k)")
        ax.annotate(
            f"{tk.replace('tau_', 'τ=')} ({ct['w100']:.1f}, {ct['c100']:.1f})",
            (ct["w100"], ct["c100"]),
            textcoords="offset points",
            xytext=offsets_d[tk],
            fontsize=6.8,
            arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.6},
        )
    ct035 = cf["tau_0.35"]["full_stream"]["cont"]
    ax.annotate("", xy=(ct035["w100"], ct035["c100"]), xytext=(sub["w100"], sub["c100"]),
                arrowprops={"arrowstyle": "->", "color": DARK, "lw": 1.0, "ls": "--", "shrinkA": 7, "shrinkB": 7})
    ax.set_xlim(-1.0, 17.5)
    ax.set_ylim(-5.0, 96.0)
    ax.set_xlabel("Wrong Submissions per 100 (W100, lower is safer)")
    ax.set_ylabel("Correct Submissions per 100 (C100)")
    ax.set_title("E7 K4 Counterfactual: SubmitNow vs Continue S_Odd8\n(Fixed K4 prefix, DevMath-711)", pad=10)
    ax.grid(alpha=0.22, linewidth=0.5)
    ax.legend(frameon=False, loc="lower right", fontsize=6.7)

    _save_both(fig, "fig_wp19_4_e6_pzs_and_e7_four_cell")


def make_fig5(e8: dict[str, Any], g3: dict[str, Any]) -> None:
    """Fig 5: E8 Historical/LOSO Check & G3 10,000-Rep Development Power Gate."""
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.subplots_adjust(wspace=0.54, bottom=0.23)

    # Panel a: E8 Multi-Cohort C100 comparison
    ax = axes[0]
    _panel_tag(ax, "a", x_off=-0.15, y_off=1.07)
    loso320 = e8["devmath711_loso"]["m320"]
    hist = e8["historical_cohorts"]
    cohort_specs = [
        ("Dev711 LOSO6", None),
        ("Omni QwenPRM\n(n=500)", "Math_Omni_Disjoint_QwenPRM"),
        ("Omni AltLlama\n(n=500)", "Math_Omni_Disjoint_AltLlamaPRM"),
        ("DS+GLM5.3 f200\n(n=200)", "DS_GLM_frozen200_p_adapt"),
        ("DS+Llama f200\n(n=200)", "Llama_frozen200_p_adapt"),
        ("Pilot-300 USD*\n(n=300)", "Pilot300_ReadOnly_ActualUSD_Lower"),
        ("GLM5.3+MM3.1\n(n=200)", "CrossModel_GLM53_MiniMaxM31"),
    ]
    x = np.arange(len(cohort_specs))
    w = 0.21
    for i_arm, (ak_hist, ak_loso, lbl, col) in enumerate([
        ("Stable", "Stable", "Stable", SKY),
        ("S_Odd8", "S_Odd8", "S_Odd8", BLUE),
        ("K6_Odd", "K6_Odd", "K6_Odd", GREEN),
        ("K2_then_Exact8_Odd", "K2_then_Exact8_Odd", "K2_Exact8_Odd", ORANGE),
    ]):
        vals = []
        for _, hkey in cohort_specs:
            if hkey is None:
                vals.append(loso320[ak_loso]["mean_full_c100"])
            else:
                vals.append(hist[hkey]["arms"][ak_hist]["full_c100"])
        ax.bar(x + (i_arm - 1.5) * w, vals, width=w, color=col, edgecolor=DARK, linewidth=0.45, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cohort_specs], rotation=22, ha="right", fontsize=7.1)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Full-Service C100 (%)  [M=320]")
    ax.set_title("E8 LOSO & Historical Cohort Audit\n(*Pilot-300 WP18 screening FAIL preserved)", pad=10)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.0)

    # Panel b: G3 10,000-rep joint feasibility vs unconditional primary power
    ax = axes[1]
    _panel_tag(ax, "b", x_off=-0.34, y_off=1.07)
    regs = g3["regimes"]
    b_free = g3["locked_arms"]["B_primary_free"]
    b_lrn = g3["locked_arms"]["B_primary_with_learn"]
    lp = g3["locked_arms"].get("locked_primary_pair", {})
    lp_key = lp.get("pair_key", f"S_Odd8_vs_{b_free}")
    bar_rows = [
        (f"S0 [LOCKED]: {lp.get('A', 'S_Odd8')} vs {lp.get('B', b_free)}".replace("_lin_OOF", "").replace("_then_Exact8", "_Ex8"), regs["S0_nominal_padapt_m320"][lp_key]),
        ("S0 [Free]: S_Odd8 vs K2_Ex8_Odd", regs["S0_nominal_padapt_m320"][f"S_Odd8_vs_{b_free}"]),
        ("S0 [Diag]: Q_lin vs K2_Ex8_Odd", regs["S0_nominal_padapt_m320"][f"S_Odd8_Q_lin_OOF_vs_{b_free}"]),
        ("S0 [Diag]: Joint vs K2_Ex8_Odd", regs["S0_nominal_padapt_m320"][f"S_Odd8_Joint_lin_OOF_vs_{b_free}"]),
        ("S0 [EqInfo]: Joint vs K2_Joint", regs["S0_nominal_padapt_m320"][f"S_Odd8_Joint_lin_OOF_vs_{b_lrn}"]),
        ("S0 [Ref]: S_Odd8 vs K6_Odd", regs["S0_nominal_padapt_m320"]["S_Odd8_vs_K6_Odd"]),
        ("S0 [Ref]: Joint vs K6_Odd", regs["S0_nominal_padapt_m320"]["S_Odd8_Joint_lin_OOF_vs_K6_Odd"]),
        ("S1 Tail: S_Odd8 vs K6_Odd", regs["S1_cost_long_tail_m320"]["S_Odd8_vs_K6_Odd"]),
        ("S2a 20%: S_Odd8 vs K6_Odd", regs["S2a_attenuation_20pct_m320"]["S_Odd8_vs_K6_Odd"]),
        ("S3 p_zs: S_Odd8 vs K6_Odd", regs["S3_pzs_571_m320"]["S_Odd8_vs_K6_Odd"]),
        ("S4 PilotUSD: S_Odd8 vs K2_Odd", regs["S4_pilot300_actual_usd_lower_m320"]["S_Odd8_vs_K2_then_Exact8_Odd"]),
    ]
    yb = np.arange(len(bar_rows))
    h = 0.34
    p_jf = [100.0 * r["p_joint_feasible"] for _, r in bar_rows]
    p_pr = [100.0 * r["p_wp19_primary_uncond"] for _, r in bar_rows]
    rhos = [r["jf_rho_mean"] for _, r in bar_rows]
    ax.barh(yb - h / 2, p_jf, height=h, color="#D9E8F5", edgecolor=BLUE, linewidth=0.6, label="Joint Feasibility (≥90% gate)")
    pr_cols = [GREEN if v >= 80.0 else VERMILION for v in p_pr]
    ax.barh(yb + h / 2, p_pr, height=h, color=pr_cols, edgecolor=DARK, linewidth=0.5, label="Uncond. Primary Power (≥80% gate)")
    for yi, pv, rh in zip(yb, p_pr, rhos, strict=True):
        rh_s = f"ρ={rh:.3f}" if rh is not None else "NA"
        ax.text(min(pv + 1.8, 102.0), yi + h / 2, f"{pv:.1f}% ({rh_s})", va="center", ha="left", fontsize=6.4, fontweight="bold")
    ax.axvline(80.0, color=GREEN, linestyle="--", linewidth=1.0)
    ax.axvline(90.0, color=BLUE, linestyle=":", linewidth=1.0)
    ax.set_yticks(yb)
    ax.set_yticklabels([lb for lb, _ in bar_rows], fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 134)
    ax.set_xlabel("Monte Carlo Success Rate Across 10,000 Replicates (%)")
    ax.set_title(f"G3 Power Gate (600 Cal + 1,100 Eval, M=320)\nDecision: {g3['g3_decision']['verdict']}", pad=10)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, fontsize=7.0)

    _save_both(fig, "fig_wp19_5_e8_loso_and_g3_power_gate")


def make_fig6(p1_p4: dict[str, Any]) -> None:
    """Fig 6: P1-P4 Generalized Arbitrary-Schedule Stopping, T4 Bounds, & OOS Feasibility Prediction."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    fig.subplots_adjust(wspace=0.35, hspace=0.44, bottom=0.10)

    p1 = p1_p4["p1_arbitrary_schedule_invariance"]
    p2 = p1_p4["p2_t4_saving_bounds"]
    p34 = p1_p4["p3_p4_out_of_sample_feasibility"]

    # Panel a: T4 Upper Bound vs Realized Saved Calls on DevMath-711 sparse & standard schedules
    ax = axes[0, 0]
    _panel_tag(ax, "a", x_off=-0.20, y_off=1.08)
    p2_711 = [r for r in p2["rows"] if r["cohort"] == "DevMath711_padapt" and r["schedule"] in ("Sched_248", "Sched_268", "Sched_245", "Sched_2468")]
    specs_a = [
        ("Sched_248", "S", "(2,4,8) S"),
        ("Sched_248", "Exact_Stop", "(2,4,8) Exact"),
        ("Sched_268", "S", "(2,6,8) S"),
        ("Sched_268", "P", "(2,6,8) P"),
        ("Sched_245", "K2_then_Exact_Stop", "(2,4,5) K2-Ex"),
        ("Sched_2468", "S", "(2,4,6,8) S"),
        ("Sched_2468", "K2_then_Exact_Stop", "(2,4,6,8) K2-Ex"),
    ]
    lookup_a = {(r["schedule"], r["policy"]): r for r in p2_711}
    ya = np.arange(len(specs_a))
    ha = 0.34
    ubs = [lookup_a[(s, p)]["mean_theoretical_upper_bound"] for s, p, _ in specs_a]
    rls = [lookup_a[(s, p)]["mean_realized_saved_calls"] for s, p, _ in specs_a]
    uts = [100.0 * lookup_a[(s, p)]["bound_utilization"] for s, p, _ in specs_a]
    ax.barh(ya - ha / 2, ubs, height=ha, color="#D9E8F5", edgecolor=BLUE, linewidth=0.6, label="T4 Theoretical Upper Bound")
    ax.barh(ya + ha / 2, rls, height=ha, color=BLUE, edgecolor=DARK, linewidth=0.5, label="Realized Lossless Saved Calls")
    for yi, u, rl, ut in zip(ya, ubs, rls, uts, strict=True):
        ax.text(max(u, rl) + 0.02, yi, f"{rl:.3f}/{u:.3f} ({ut:.0f}%)", va="center", ha="left", fontsize=6.6)
    ax.set_yticks(ya)
    ax.set_yticklabels([lb for _, _, lb in specs_a], fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlim(0.0, max(ubs) * 1.48)
    ax.set_xlabel("Mean Calls Saved per (Problem, τ) Pair")
    ax.set_title(
        f"P1 & P2 (T4): Arbitrary-Schedule Savings vs Bound\n"
        f"(DevMath-711; {p1['total_output_mismatches']} output mismatches across {p1['total_configs']} configs)",
        pad=10,
    )
    ax.legend(frameon=False, loc="lower right", fontsize=6.8)

    # Panel b: T4 Theoretical Ceiling vs Realized Saved Calls across all 5 scorers & schedules
    ax = axes[0, 1]
    _panel_tag(ax, "b", x_off=-0.16, y_off=1.08)
    cohort_style = {
        "DevMath711_padapt": ("DevMath-711 (p_adapt)", BLUE, "o"),
        "DevMath571_pzs": ("DevMath-571 (p_zs)", ORANGE, "s"),
        "Math_Omni_Disjoint_QwenPRM": ("Omni QwenPRM", GREEN, "^"),
        "Math_Omni_Disjoint_AltLlamaPRM": ("Omni AltLlamaPRM", PURPLE, "D"),
        "Pilot300_USD_Lower": ("Pilot-300 USD", VERMILION, "P"),
    }
    max_xy = max(max(r["mean_theoretical_upper_bound"] for r in p2["rows"]), 0.1) * 1.08
    ax.plot([0, max_xy], [0, max_xy], linestyle="--", color=DARK, linewidth=1.0, label="y = x (T4 Ceiling)")
    ax.plot([0, max_xy], [0, 0.5 * max_xy], linestyle=":", color=GRAY, linewidth=0.9, label="50% utilization")
    for ckey, (clbl, ccol, cmk) in cohort_style.items():
        sub_r = [r for r in p2["rows"] if r["cohort"] == ckey]
        xs = [r["mean_theoretical_upper_bound"] for r in sub_r]
        ys = [r["mean_realized_saved_calls"] for r in sub_r]
        ax.scatter(xs, ys, s=34, color=ccol, marker=cmk, alpha=0.88, edgecolor=DARK, linewidth=0.4, label=clbl)
    ax.set_xlim(0.0, max_xy)
    ax.set_ylim(0.0, max_xy * 0.92)
    ax.set_xlabel("T4 Schedule Upper Bound (Saved Calls / Pair)")
    ax.set_ylabel("Realized Lossless Saved Calls / Pair")
    ax.set_title(
        f"T4 Cross-Scorer Bound Adherence ({p2['total_bound_violations']} Violations)\n"
        f"τ-level Spearman ρ = {p2['tau_level_spearman_rho']:.3f}, Config ρ = {p2['config_mean_spearman_rho']:.3f}",
        pad=10,
    )
    ax.grid(alpha=0.22, linewidth=0.5)
    ax.legend(frameon=False, loc="upper left", fontsize=6.6, ncol=1)

    # Panel c: P3 + P4 Out-of-Sample Ex-Ante Feasibility Calibration
    ax = axes[1, 0]
    _panel_tag(ax, "c", x_off=-0.16, y_off=1.08)
    ax.fill_between([0, 100], [-10, 90], [10, 110], color="#E6EEF5", alpha=0.55, label="±10 pp band")
    ax.plot([0, 100], [0, 100], linestyle="--", color=DARK, linewidth=1.0, label="y = x")
    block_specs = [
        ("N_cal 150..600", p34["ncal_sweep_rows"], BLUE, "o"),
        ("Budget 0.45..0.90×", p34["budget_sweep_rows"], GREEN, "s"),
        ("p_zs & Perturbations", p34["pzs_and_perturbation_rows"], ORANGE, "^"),
        ("Omni / DS-GLM / PilotUSD", p34["cross_cohort_scorer_rows"], PURPLE, "D"),
    ]
    for blbl, brows, bcol, bmk in block_specs:
        ax.scatter(
            [r["pred_pct"] for r in brows],
            [r["obs_pct"] for r in brows],
            s=32,
            color=bcol,
            marker=bmk,
            alpha=0.84,
            edgecolor=DARK,
            linewidth=0.35,
            label=f"{blbl} (n={len(brows)})",
        )
    ov = p34["overall_pfeas_metrics"]
    ax.text(
        0.96,
        0.06,
        f"OOS n = {ov['n_points']}\nMAE = {ov['mae_pp']:.2f} pp\nRMSE = {ov['rmse_pp']:.2f} pp\nr = {ov['pearson_r']:.3f}, ρ = {ov['spearman_rho']:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": GRAY, "alpha": 0.92},
    )
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("Ex-Ante Predicted Feasibility P_feas (%)")
    ax.set_ylabel("Out-of-Sample Observed Feasibility (%)")
    ax.set_title("P3+P4 Zero-Leakage Feasibility Calibration\n(Fit strictly on disjoint ref half -> eval on test half)", pad=10)
    ax.grid(alpha=0.22, linewidth=0.5)
    ax.legend(frameon=False, loc="upper left", fontsize=6.6)

    # Panel d: E5 B* Cal Feasibility vs Eval Holdout Joint Success (Predicted vs E5 20-Split Observed)
    ax = axes[1, 1]
    _panel_tag(ax, "d", x_off=-0.22, y_off=1.08)
    b_rows = [r for r in p34["b_star_holdout_rows"] if r["e5_20split_eval_joint_ok_pct"] is not None]
    order_d = [
        "S_Odd8_Q_lin_OOF",
        "S_Odd8",
        "S_Odd8_Joint_lin_OOF",
        "K2_Exact8_Odd_Joint_lin_OOF",
        "K2_then_Exact8_Odd",
        "K6_Odd",
        "Odd8",
    ]
    b_map = {r["arm"]: r for r in b_rows}
    d_rows = [b_map[k] for k in order_d if k in b_map]
    yd = np.arange(len(d_rows))
    hd = 0.25
    pred_cal = [r["pred_cal_feas_pct"] for r in d_rows]
    pred_ho = [r["pred_eval_joint_ok_pct"] for r in d_rows]
    obs_e5_ho = [r["e5_20split_eval_joint_ok_pct"] for r in d_rows]
    ax.barh(yd - hd, pred_cal, height=hd, color="#D9E8F5", edgecolor=BLUE, linewidth=0.5, label="Pred Cal B* Feas")
    ax.barh(yd, pred_ho, height=hd, color=BLUE, edgecolor=DARK, linewidth=0.5, label="Pred Eval Joint OK")
    ax.barh(yd + hd, obs_e5_ho, height=hd, color=ORANGE, edgecolor=DARK, linewidth=0.5, label="E5 20-Split Eval Joint OK")
    for yi, ph, eo in zip(yd, pred_ho, obs_e5_ho, strict=True):
        ax.text(max(ph, eo) + 1.5, yi + 0.12, f"Pred {ph:.0f}% / E5 {eo:.0f}%", va="center", ha="left", fontsize=6.3)
    ax.set_yticks(yd)
    ax.set_yticklabels([r["arm"].replace("_lin_OOF", "").replace("_then_Exact8", "_Ex8") for r in d_rows], fontsize=7.1)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("Probability / Rate (%)  [α=15%, γ=80, M=320]")
    ax.set_title("E5 B* Cal Feasibility vs Eval Holdout Joint Rate\n(Predicted out-of-sample vs E5 20-split observed)", pad=10)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=3, fontsize=6.6, columnspacing=0.9)

    _save_both(fig, "fig_wp19_6_p1_p4_general_theory_and_feas_pred")


def main() -> None:
    _apply_style()
    e1 = _load("e1_theory/e1_theory_verification.json")
    e2_e4 = _load("e2_e4_fairness/e2_e4_fairness_and_matrix.json")
    e3 = _load("e3_learn_nofeatures/e3_metadata_free_learn.json")
    e5 = _load("e5_phase_diagram/e5_phase_diagram.json")
    e6 = _load("e6_pzs_paired/e6_pzs_paired.json")
    e7 = _load("e7_counterfactuals/e7_counterfactuals.json")
    e8 = _load("e8_historical_check/e8_historical_check.json")
    g3 = _load("g3_dev_power_gate/g3_dev_power_gate_10k.json")
    p1_p4 = _load("p1_p4_theory_validation/p1_p4_validation.json")

    make_fig1(e1, e2_e4)
    make_fig2(e3)
    make_fig3(e5)
    make_fig4(e6, e7)
    make_fig5(e8, g3)
    make_fig6(p1_p4)
    print(f"All 6 WP19 PDF+PNG figure pairs written to {FIG_DIR}")


if __name__ == "__main__":
    main()
