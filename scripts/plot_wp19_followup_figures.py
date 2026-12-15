"""Generate WP19 Follow-Up multi-panel figures (Fig 7 & Fig 8, PDF + 300-DPI PNG).

Reads exclusively from finalized JSON outputs under ``results/pact_wp19/``.
Outputs under ``results/pact_wp19/figures/``:
  - ``fig_wp19_7_p2_safe_parallel_and_p5_latency.{pdf,png}``
  - ``fig_wp19_8_p3_extrapolation_and_p4_generalization.{pdf,png}``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WP19_ROOT = REPO_ROOT / "results" / "pact_wp19"
FIG_DIR = WP19_ROOT / "figures"

# Colorblind-safe Okabe-Ito palette matching plot_wp19_figures.py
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
            "font.size": 8.4,
            "axes.labelsize": 8.4,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.16,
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


def make_fig7(p2: dict[str, Any], p5: dict[str, Any]) -> None:
    """Fig 7: Pilot-300 Latency vs USD Pareto Frontier, Paired Bootstrap CIs & T4 Slack."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4))
    fig.subplots_adjust(wspace=0.42)

    # Panel a: Pilot-300 K2_then_Exact8 Latency vs USD Lower (13 Fixed vs P2 B=2/B=4)
    ax = axes[0]
    _panel_tag(ax, "a", x_off=-0.18, y_off=1.07)
    sched_rows = p5["regime_a_frozen_thresholds"]["all_schedules_devmath_vs_pilot"]["K2_then_Exact8"]
    strat_k2 = p5["regime_a_frozen_thresholds"]["wp19_dev_frozen"]["K2_then_Exact8"]["strategies"]

    fixed_x = [1000.0 * r["pilot300_wp19_dev_frozen"]["usd_lower"] for r in sched_rows]
    fixed_y = [r["pilot300_wp19_dev_frozen"]["wait_mean_s"] for r in sched_rows]
    fixed_ex = [r["pilot300_wp19_dev_frozen"]["extra_calls"] for r in sched_rows]
    ax.scatter(
        [x for x, ex in zip(fixed_x, fixed_ex, strict=True) if ex > 0],
        [y for y, ex in zip(fixed_y, fixed_ex, strict=True) if ex > 0],
        s=36,
        facecolor="none",
        edgecolor=GRAY,
        linewidth=1.1,
        label="Fixed w/ extra calls",
        zorder=3,
    )
    ax.scatter(
        [x for x, ex in zip(fixed_x, fixed_ex, strict=True) if ex == 0],
        [y for y, ex in zip(fixed_y, fixed_ex, strict=True) if ex == 0],
        s=44,
        facecolor="#D9E8F5",
        edgecolor=BLUE,
        linewidth=1.0,
        label="Fixed 0-extra",
        zorder=4,
    )

    for nm, mk, col, lbl in (
        ("serial_2_then_1", "s", VERMILION, "Serial (2+1...)"),
        ("dev_selected_frozen_zero_extra", "D", ORANGE, "Dev-ZE (2+2+1...)"),
        ("parent_pair_batch", "^", PURPLE, "Parent Pair (2x4)"),
        ("p2_safe_batch_B2", "*", BLUE, "P2 Safe B=2"),
        ("p2_safe_batch_B4", "*", GREEN, "P2 Safe B=4"),
    ):
        rec = strat_k2[nm]
        sz = 135 if mk == "*" else 56
        ax.scatter(1000.0 * rec["usd_lower"], rec["wait_mean_s"], marker=mk, s=sz, color=col, edgecolor=DARK, linewidth=0.6, label=lbl, zorder=6)

    b4 = strat_k2["p2_safe_batch_B4"]
    b2 = strat_k2["p2_safe_batch_B2"]
    dz = strat_k2["dev_selected_frozen_zero_extra"]
    pp = strat_k2["parent_pair_batch"]
    ax.annotate(f"B=4 ({b4['wait_mean_s']:.1f}s)", xy=(1000.0 * b4["usd_lower"], b4["wait_mean_s"]), xytext=(1000.0 * b4["usd_lower"] + 0.12, b4["wait_mean_s"] + 2.5), fontsize=7.0, fontweight="bold", color=GREEN)
    ax.annotate(f"B=2 ({b2['wait_mean_s']:.1f}s)", xy=(1000.0 * b2["usd_lower"], b2["wait_mean_s"]), xytext=(1000.0 * b2["usd_lower"] + 0.13, b2["wait_mean_s"] - 6.2), fontsize=7.0, fontweight="bold", color=BLUE)
    ax.annotate(f"Dev-ZE\n({dz['wait_mean_s']:.1f}s)", xy=(1000.0 * dz["usd_lower"], dz["wait_mean_s"]), xytext=(1000.0 * dz["usd_lower"] + 0.14, dz["wait_mean_s"] + 1.5), fontsize=6.7, color="#9A6000")
    ax.annotate(f"2x4\n(+{pp['calls_dispatched'] - b4['calls_dispatched']:.3f} vs T_D)", xy=(1000.0 * pp["usd_lower"], pp["wait_mean_s"]), xytext=(1000.0 * pp["usd_lower"] - 0.34, pp["wait_mean_s"] - 10.5), fontsize=6.6, color=PURPLE)

    ax.set_xlabel("Actual Cost per Problem (mUSD, Lower)")
    ax.set_ylabel("Mean Batch Wait Latency (s)")
    ax.set_title("Pilot-300 Pareto: K2->Exact8 (Dev-Frozen)", pad=10)
    ax.set_xlim(9.62, 10.80)
    ax.set_ylim(156, 232)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=1, fontsize=6.4)

    # Panel b: Regime B (Jointly-Feasible) Paired Delta Wait (s) vs Fixed & Serial
    ax = axes[1]
    _panel_tag(ax, "b", x_off=-0.26, y_off=1.07)
    regb = p5["regime_b_20split_cal_eval"]
    rows_b = [
        ("K6 :: B4 vs Dev-ZE", regb["K6"]["paired_comparisons"]["p2_safe_batch_B4_vs_dev_frozen_zero_extra"]["jointly_feasible"], GREEN),
        ("K6 :: B4 vs ParentPair", regb["K6"]["paired_comparisons"]["p2_safe_batch_B4_vs_parent_pair_batch"]["jointly_feasible"], GREEN),
        ("K6 :: B2 vs Serial", regb["K6"]["paired_comparisons"]["p2_safe_batch_B2_vs_serial_2_then_1"]["jointly_feasible"], BLUE),
        ("K2 :: B4 vs Dev-ZE", regb["K2_then_Exact8"]["paired_comparisons"]["p2_safe_batch_B4_vs_dev_frozen_zero_extra"]["jointly_feasible"], GREEN),
        ("K2 :: B4 vs ParentPair", regb["K2_then_Exact8"]["paired_comparisons"]["p2_safe_batch_B4_vs_parent_pair_batch"]["jointly_feasible"], GREEN),
        ("K2 :: B2 vs Dev-ZE", regb["K2_then_Exact8"]["paired_comparisons"]["p2_safe_batch_B2_vs_dev_frozen_zero_extra"]["jointly_feasible"], BLUE),
        ("K2 :: B2 vs Serial", regb["K2_then_Exact8"]["paired_comparisons"]["p2_safe_batch_B2_vs_serial_2_then_1"]["jointly_feasible"], BLUE),
        ("S :: B2 vs Dev-ZE", regb["S"]["paired_comparisons"]["p2_safe_batch_B2_vs_dev_frozen_zero_extra"]["jointly_feasible"], ORANGE),
        ("S :: B2 vs Serial", regb["S"]["paired_comparisons"]["p2_safe_batch_B2_vs_serial_2_then_1"]["jointly_feasible"], ORANGE),
        ("P :: B2 vs Dev-ZE", regb["P"]["paired_comparisons"]["p2_safe_batch_B2_vs_dev_frozen_zero_extra"]["jointly_feasible"], SKY),
    ]
    rows_b = list(reversed(rows_b))
    y_pos = np.arange(len(rows_b))
    ax.axvline(0.0, color=DARK, linestyle="--", linewidth=0.9)
    for idx, (lbl, rec, col) in enumerate(rows_b):
        mu = float(rec["delta_wait_mean_s"])
        lo, hi = [float(x) for x in rec["delta_wait_mean_s_ci95"]]
        ax.errorbar(mu, idx, xerr=[[mu - lo], [hi - mu]], fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3, markersize=5)
        if mu > -7.0:
            ax.text(lo - 1.6, idx, f"{mu:+.1f}s", ha="right", va="center", fontsize=6.4, color=DARK)
        else:
            ax.text(mu, idx + 0.25, f"{mu:+.1f}s", ha="center", va="bottom", fontsize=6.4, color=DARK)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows_b], fontsize=6.8)
    ax.set_xlim(-64, 10)
    ax.set_ylim(-0.7, len(rows_b) - 0.1)
    ax.set_xlabel("Paired Δ Mean Wait Latency (s, <0 Faster)")
    ax.set_title("Regime B Joint-Feasible 95% GID-Boot CI", pad=10)
    ax.grid(True, axis="x", linestyle=":", alpha=0.35)

    # Panel c: T4 Exact Additive Slack Decomposition (DevMath-711 & Math_Omni_QwenPRM)
    ax = axes[2]
    _panel_tag(ax, "c", x_off=-0.18, y_off=1.07)
    sl_rows = [
        r
        for r in p2["t4_attainability_and_slack"]["pool_slack_summaries"]
        if r["pool"] in ("DevMath711_padapt", "Math_Omni_Disjoint_QwenPRM")
    ]
    labels_c = [f"{'Dev' if 'DevMath' in r['pool'] else 'Omni'}\n{r['arm'].replace('K2_then_Exact8', 'K2->Ex')}" for r in sl_rows]
    x_c = np.arange(len(sl_rows))
    real_v = np.array([float(r["mean_realized_saved"]) for r in sl_rows])
    act_v = np.array([float(r["mean_slack_action_type"]) for r in sl_rows])
    nev_v = np.array([float(r["mean_slack_never_certified"]) for r in sl_rows])
    del_v = np.array([float(r["mean_slack_delayed_depth"]) for r in sl_rows])

    ax.bar(x_c, real_v, width=0.66, color=GREEN, label="Realized Saved")
    ax.bar(x_c, act_v, width=0.66, bottom=real_v, color=ORANGE, label="Action-Branch Gap")
    ax.bar(x_c, nev_v, width=0.66, bottom=real_v + act_v, color="#CBD5E1", edgecolor=GRAY, linewidth=0.4, label="Never Certified")
    if np.any(del_v > 1e-6):
        ax.bar(x_c, del_v, width=0.66, bottom=real_v + act_v + nev_v, color=VERMILION, label="Delayed Depth")

    tot_v = real_v + act_v + nev_v + del_v
    for xi, tv, rv in zip(x_c, tot_v, real_v, strict=True):
        ax.text(xi, tv + 0.015, f"{100.0 * rv / max(1e-9, tv):.0f}%", ha="center", va="bottom", fontsize=6.4, color=DARK)

    ax.set_xticks(x_c)
    ax.set_xticklabels(labels_c, fontsize=6.2, rotation=26, ha="right")
    ax.set_ylabel("Calls / Pair (UB Total Breakdown)")
    ax.set_title("Theorem T4 Additive Slack Decomposition", pad=10)
    ax.set_ylim(0, max(tot_v) * 1.38)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=6.2)

    _save_both(fig, "fig_wp19_7_p2_safe_parallel_and_p5_latency")


def make_fig8(p3: dict[str, Any], p4: dict[str, Any]) -> None:
    """Fig 8: P3 Whole-Source Holdout Failures & P4 Stratified K32 / Non-Math Boundaries."""
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6))
    fig.subplots_adjust(wspace=0.40, bottom=0.21)

    # Panel a: P3 6-Source Whole-Source Holdout Per-Source Brier (0.65xK8 & B*)
    ax = axes[0]
    _panel_tag(ax, "a", x_off=-0.18, y_off=1.07)
    s_cap = p3["devmath711_6source_holdout"]["scores"]["fixed_cap_0.65x"]["prob_binary"]["models"]
    s_bst = p3["devmath711_6source_holdout"]["scores"]["b_star_gamma80"]["prob_binary"]["models"]
    srcs = list(s_cap["clt_predictor"]["per_source_brier"].keys())
    x_s = np.arange(len(srcs))
    w = 0.26
    clt_b = [s_cap["clt_predictor"]["per_source_brier"][s] for s in srcs]
    boot_b = [s_cap["ref_empirical_bootstrap"]["per_source_brier"][s] for s in srcs]
    plug_b = [s_cap["fixed_mean_plugin"]["per_source_brier"][s] for s in srcs]

    ax.bar(x_s - w, clt_b, width=w, color=BLUE, label=f"CLT (eq={s_cap['clt_predictor']['equal_weight_brier']:.3f})")
    ax.bar(x_s, boot_b, width=w, color=ORANGE, label=f"Boot (eq={s_cap['ref_empirical_bootstrap']['equal_weight_brier']:.3f})")
    ax.bar(x_s + w, plug_b, width=w, color=GRAY, label=f"Plugin (eq={s_cap['fixed_mean_plugin']['equal_weight_brier']:.3f})")
    ax.axhline(s_bst["clt_predictor"]["equal_weight_brier"], color=VERMILION, linestyle="--", linewidth=1.0, label=f"B* CLT eq={s_bst['clt_predictor']['equal_weight_brier']:.3f}")

    short_s = ["Hard201", "fresh25*", "BlindDM", "B2026*", "P1_120", "B1_140"]
    ax.set_xticks(x_s)
    ax.set_xticklabels(short_s, fontsize=6.9, rotation=20, ha="right")
    ax.set_ylabel("Brier Score (Lower Better)")
    ax.set_title("P3 6-Source Holdout Shift (Gate: FAIL 0/6)", pad=10)
    ax.set_ylim(0, 1.36)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=6.1)

    # Panel b: P4 Step 4 K32_Extension (H=8, 16, 32) Combined Sync Rounds & Extra Calls
    ax = axes[1]
    _panel_tag(ax, "b", x_off=-0.18, y_off=1.07)
    st4 = p4["step4_k32_extension_stratified"]["by_horizon"]
    hs = ("H8", "H16", "H32")
    x_h = np.arange(len(hs))
    w_h = 0.16
    mode_specs = [
        ("parent", "Parent (2-Step)", GRAY),
        ("serial_cert", "Serial T_D", VERMILION),
        ("safe_batch_B2", "P2 Safe B=2", BLUE),
        ("safe_batch_B4", "P2 Safe B=4", GREEN),
        ("fixed_b4_on_td", "Fixed B=4 (+extra)", ORANGE),
    ]
    for m_i, (mkey, mlbl, col) in enumerate(mode_specs):
        vals = [
            st4[hk]["arms"]["K2_then_Exact"]["strata"]["combined_60"]["modes"][mkey]["fixed40_grid_mean"]["mean_rounds"]
            for hk in hs
        ]
        exs = [
            st4[hk]["arms"]["K2_then_Exact"]["strata"]["combined_60"]["modes"][mkey]["fixed40_grid_mean"]["mean_extra_calls"]
            for hk in hs
        ]
        offs = x_h + (m_i - 2) * w_h
        bars = ax.bar(offs, vals, width=w_h, color=col, label=mlbl)
        if mkey in ("safe_batch_B4", "fixed_b4_on_td"):
            for bar, ex in zip(bars, exs, strict=True):
                tag = f"+{ex:.2f}" if ex > 0 else "0"
                ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.22, tag, ha="center", va="bottom", fontsize=5.8, color=DARK)

    ax.set_xticks(x_h)
    ax.set_xticklabels(["H=8", "H=16", "H=32"], fontsize=7.6)
    ax.set_ylabel("Mean Sync Rounds (K2->Exact, Combined-60)")
    ax.set_title("P4 Step 4 K32 Horizon Scaling (0 Extra on P2)", pad=10)
    ax.set_ylim(0, 14.2)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.3)

    # Panel c: P4 Generalization Feasibility & Boundary Map (Table B 20-Split n_feasible/20)
    ax = axes[2]
    _panel_tag(ax, "c", x_off=-0.20, y_off=1.07)
    s3 = p4["step3_crossmodel_and_homogeneous"]
    s5 = p4["step5_nonmath_extension"]["tasks"]
    domains = [
        ("CrossModel (PRM)", s3["CrossModel_PRM"]["table_b"]["arms"]),
        ("CrossModel (Free)", s3["CrossModel_PRMfree"]["table_b"]["arms"]),
        ("Homog (PRM)", s3["Homogeneous_PRM"]["table_b"]["arms"]),
        ("Homog (Free)", s3["Homogeneous_PRMfree"]["table_b"]["arms"]),
        ("GPQA (Verif)", s5["GPQA_Diamond_198"]["with_verifier"]["table_b"]["arms"]),
        ("GPQA (Free)", s5["GPQA_Diamond_198"]["prm_free"]["table_b"]["arms"]),
        ("MMLU (Verif)", s5["Science_MCQ_MMLU_Pro_200"]["with_verifier"]["table_b"]["arms"]),
        ("MMLU (Free)", s5["Science_MCQ_MMLU_Pro_200"]["prm_free"]["table_b"]["arms"]),
        ("Hotpot (Verif)", s5["Open_MultiHop_QA_Hotpot_200"]["with_verifier"]["table_b"]["arms"]),
    ]
    mat = np.zeros((4, len(domains)), dtype=np.float64)
    arm_keys = ("P", "S", "K2_then_Exact8", "K6")
    for c_i, (_, a_map) in enumerate(domains):
        for r_i, ak in enumerate(arm_keys):
            rec = a_map[ak]["td_serial_b2_b4"]
            mat[r_i, c_i] = float(rec["n_feasible"])

    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=20, aspect="auto")
    for r_i in range(4):
        for c_i in range(len(domains)):
            val = int(mat[r_i, c_i])
            txt_col = "white" if val >= 12 else DARK
            ax.text(c_i, r_i, f"{val}/20", ha="center", va="center", fontsize=6.2, fontweight="bold", color=txt_col)

    ax.set_xticks(np.arange(len(domains)))
    ax.set_xticklabels([d[0] for d in domains], fontsize=6.3, rotation=36, ha="right")
    ax.set_yticks(np.arange(4))
    ax.set_yticklabels(["P", "S", "K2->Ex8", "K6"], fontsize=7.2)
    ax.set_title("P4 Table B Feasibility Map (0-20/20 Honest)", pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Feasible / 20 Splits", fontsize=7.0)

    _save_both(fig, "fig_wp19_8_p3_extrapolation_and_p4_generalization")


def main() -> None:
    _apply_style()
    p2 = _load("p2_safe_parallel/p2_safe_parallel.json")
    p3 = _load("p3_extrapolation/p3_extrapolation.json")
    p4 = _load("p4_generalization/p4_generalization.json")
    p5 = _load("p5_cost_latency/p5_cost_latency.json")

    make_fig7(p2, p5)
    make_fig8(p3, p4)
    print(f"Generated WP19 follow-up figures (fig_wp19_7, fig_wp19_8) in {FIG_DIR}")


if __name__ == "__main__":
    main()
