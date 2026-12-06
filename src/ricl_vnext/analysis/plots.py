"""Dynamic matplotlib visualizations generated strictly from raw experiment logs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_direction_a(metrics: dict[str, Any], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arms_summary = metrics.get("arms", {})
    if not arms_summary:
        return []
    arms = list(arms_summary.keys())
    same_wrong = [float(arms_summary[a].get("same_wrong_rate") or 0.0) * 100.0 for a in arms]
    acc = [float(arms_summary[a].get("agg_accuracy") or 0.0) * 100.0 for a in arms]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
    axes[0].bar(arms, same_wrong, color=["#64748b", "#94a3b8", "#dc2626", "#2563eb"][: len(arms)])
    axes[0].set_title("Direction A: Same-Wrong Rate (%)")
    axes[0].set_ylabel("Rate (%)")
    axes[0].set_ylim(0, max(same_wrong + [10]) * 1.25)

    axes[1].bar(arms, acc, color=["#64748b", "#94a3b8", "#f97316", "#16a34a"][: len(arms)])
    axes[1].set_title("Direction A: Aggregated Accuracy (%)")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)

    fig.tight_layout()
    p = out_dir / f"{metrics.get('study_id', 'MSA')}_sharing_overview.png"
    fig.savefig(p)
    plt.close(fig)
    return [str(p)]


def plot_direction_b(metrics: dict[str, Any], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arms_summary = metrics.get("arms", {})
    if not arms_summary:
        return []
    arms = list(arms_summary.keys())
    rates = [float(arms_summary[a].get("recovery_success_rate") or 0.0) * 100.0 for a in arms]
    tokens = [float(arms_summary[a].get("mean_tokens") or 0.0) for a in arms]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
    axes[0].bar(arms, rates, color="#2563eb")
    axes[0].set_title("Direction B: Recovery Success Rate (%)")
    axes[0].set_ylabel("Success (%)")
    axes[0].set_ylim(0, 100)

    for a, t, r in zip(arms, tokens, rates):
        axes[1].scatter([t], [r], s=80, label=a)
        axes[1].annotate(a, (t, r), textcoords="offset points", xytext=(5, 5))
    axes[1].set_title("Success vs. Mean Recovery Tokens")
    axes[1].set_xlabel("Mean Total Tokens")
    axes[1].set_ylabel("Success (%)")

    fig.tight_layout()
    p = out_dir / f"{metrics.get('study_id', 'MSB')}_recovery_pareto.png"
    fig.savefig(p)
    plt.close(fig)
    return [str(p)]


def plot_direction_c(metrics: dict[str, Any], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arms_summary = metrics.get("arms", {})
    if not arms_summary:
        return []
    arms = list(arms_summary.keys())
    rates = [float(arms_summary[a].get("success_rate") or 0.0) * 100.0 for a in arms]
    tokens = [float(arms_summary[a].get("mean_tokens") or 0.0) for a in arms]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
    axes[0].bar(arms, rates, color="#0d9488")
    axes[0].set_title("Direction C: Post-Intervention Success (%)")
    axes[0].set_ylabel("Success (%)")
    axes[0].set_ylim(0, 100)

    for a, t, r in zip(arms, tokens, rates):
        axes[1].scatter([t], [r], s=80)
        axes[1].annotate(a, (t, r), textcoords="offset points", xytext=(5, 5))
    axes[1].set_title("Success vs. Total Tokens")
    axes[1].set_xlabel("Mean Total Tokens")
    axes[1].set_ylabel("Success (%)")

    fig.tight_layout()
    p = out_dir / f"{metrics.get('study_id', 'MSC')}_active_explore.png"
    fig.savefig(p)
    plt.close(fig)
    return [str(p)]


def plot_direction_d(metrics: dict[str, Any], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    curves = metrics.get("learning_curves", {})
    arms_summary = metrics.get("arms", {})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
    if curves:
        for name, pts in curves.items():
            axes[0].plot(range(1, len(pts) + 1), [x * 100.0 for x in pts], label=name)
        axes[0].set_title("Direction D: Cumulative Prequential Success (%)")
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel("Cumulative Success (%)")
        axes[0].legend(fontsize=8)
    elif arms_summary:
        arms = list(arms_summary.keys())
        rates = [float(arms_summary[a].get("y_true_rate") or 0.0) * 100.0 for a in arms]
        axes[0].bar(arms, rates, color="#7c3aed")
        axes[0].set_title("Direction D: Action Success Rates (%)")
        axes[0].set_ylabel("Success (%)")

    regimes = metrics.get("regime_summary", {})
    if regimes:
        names = list(regimes.keys())
        vals = [float(regimes[k].get("adaptive_vs_static_pp") or 0.0) for k in names]
        axes[1].bar(names, vals, color="#2563eb")
        axes[1].axhline(0.0, color="#334155", linewidth=0.8)
        axes[1].set_title("Adaptive vs Static Gain (pp) by Feedback Rate")
        axes[1].set_ylabel("Gain (pp)")
    elif arms_summary:
        arms = list(arms_summary.keys())
        utils = [float(arms_summary[a].get("mean_utility") or 0.0) for a in arms]
        axes[1].bar(arms, utils, color="#db2777")
        axes[1].set_title("Mean Net Utility by Action")

    fig.tight_layout()
    p = out_dir / f"{metrics.get('study_id', 'MSD')}_meta_control.png"
    fig.savefig(p)
    plt.close(fig)
    return [str(p)]
