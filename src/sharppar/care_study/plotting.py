"""Publication-ready matplotlib figures (PDF + PNG) for CARE and CARE-Scale."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def plot_fig1_care_calibration(cal_rows: list[dict[str, Any]], fig_dir: Path) -> None:
    """Plot bar chart of Naive vs +CARE AURC across methods and model cohorts."""
    if not cal_rows:
        return
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    labels = [r["label"] for r in cal_rows]
    naive = [r["naive_aurc"] for r in cal_rows]
    care = [r["care_aurc"] for r in cal_rows]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(max(7.5, 1.3 * len(labels)), 4.4))
    b1 = ax.bar(x - w / 2, naive, w, label="Uncalibrated Baseline", color="#7A869A")
    b2 = ax.bar(x + w / 2, care, w, label="+ CARE (lambda=0.5)", color="#0066CC")

    for i, r in enumerate(cal_rows):
        delta = r.get("rel_pct", 0.0)
        y_top = max(naive[i], care[i])
        ax.text(x[i], y_top + 0.008, f"{delta:+.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("AURC (lower is better)")
    ax.set_title("Plug-and-Play Censored Calibration (+CARE) Across Baselines & Models")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_care_calibration.png", dpi=300)
    fig.savefig(fig_dir / "fig1_care_calibration.pdf")
    plt.close(fig)


def plot_fig2_pareto_frontier(scale_panels: dict[str, dict[str, Any]], fig_dir: Path) -> None:
    """Plot Accuracy vs Mean Tokens Pareto comparison across dynamic TTS policies."""
    if not scale_panels:
        return
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    n_p = len(scale_panels)
    fig, axes = plt.subplots(1, n_p, figsize=(5.2 * n_p, 4.3), squeeze=False)

    markers = {
        "Fixed-SC-4": ("s", "#9AA5B1"),
        "Fixed-SC-8": ("s", "#616E7C"),
        "Fixed-SC-16": ("s", "#3E4C59"),
        "Naive-EarlyStop": ("^", "#D64545"),
        "Entropy-Dynamic": ("D", "#E67E22"),
        "CISC-Adaptive": ("v", "#8E44AD"),
        "CARE-Scale-Fixed": ("o", "#0066CC"),
        "CARE-Scale-Escalation": ("*", "#00875A"),
    }

    for idx, (title, pol_map) in enumerate(scale_panels.items()):
        ax = axes[0, idx]
        fixed_pts = []
        for pname, pd in pol_map.items():
            mk, col = markers.get(pname, ("o", "#333333"))
            ms = 11 if "CARE-Scale" in pname else 7
            x_tok = pd["mean_tokens"] / 1000.0
            y_acc = 100.0 * pd["accuracy"]
            ax.plot(x_tok, y_acc, marker=mk, markersize=ms, color=col, linestyle="None", label=pname if idx == 0 else None)
            if pname.startswith("Fixed-SC"):
                fixed_pts.append((x_tok, y_acc))
            if "CARE-Scale" in pname or pname in ("Naive-EarlyStop", "Entropy-Dynamic"):
                ax.annotate(pname.replace("CARE-Scale-", "CARE-"), (x_tok, y_acc), textcoords="offset points", xytext=(4, 4), fontsize=7.5)
        if len(fixed_pts) >= 2:
            fixed_pts.sort()
            ax.plot([p[0] for p in fixed_pts], [p[1] for p in fixed_pts], "--", color="#616E7C", alpha=0.6)
        ax.set_title(title)
        ax.set_xlabel("Mean Total Tokens per Problem (k)")
        ax.set_ylabel("Accuracy (%)" if idx == 0 else "")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_care_scale_pareto.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_care_scale_pareto.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_quintile_budget_flow(flow_data: dict[str, Any], fig_dir: Path, *, title: str = "") -> None:
    """Visualize Q1..Q5 budget share allocated by Entropy-Dynamic vs CARE-Scale."""
    qs = flow_data.get("quintiles") or []
    if not qs:
        return
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    q_labels = [f"{q['quintile']}\n(risk={q['mean_init_risk']:.2f})" for q in qs]
    x = np.arange(len(q_labels))
    w = 0.26

    ent_s = [q["policies"]["Entropy-Dynamic"]["budget_share_pct"] for q in qs]
    cf_s = [q["policies"]["CARE-Scale-Fixed"]["budget_share_pct"] for q in qs]
    ce_s = [q["policies"]["CARE-Scale-Escalation"]["budget_share_pct"] for q in qs]

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.bar(x - w, ent_s, w, label="Entropy-Dynamic (Trapped in Q5)", color="#E67E22")
    ax.bar(x, cf_s, w, label="CARE-Scale (Fixed-Cap Escape)", color="#0066CC")
    ax.bar(x + w, ce_s, w, label="CARE-Scale (16k->32k Escalation)", color="#00875A")

    ax.set_xticks(x)
    ax.set_xticklabels(q_labels)
    ax.set_ylabel("Share of Total Token Budget (%)")
    ax.set_title(title or "Compute Allocation Across Risk Quintiles (Q1 Lowest -> Q5 Full-Truncated)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_quintile_budget_flow.png", dpi=300)
    fig.savefig(fig_dir / "fig3_quintile_budget_flow.pdf")
    plt.close(fig)
