"""Offline statistical inference: task-level paired bootstrap, McNemar, Holm correction."""

from __future__ import annotations

import math
import random
from typing import Any

from scipy.stats import binomtest


def _mean_or_nan(vals: list[float]) -> float:
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


def paired_bootstrap_ci(
    a_vals: list[float],
    b_vals: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired mean difference (a - b) and deterministic bootstrap 95% CI."""
    if len(a_vals) != len(b_vals):
        raise ValueError("Paired arrays must have equal length")
    pairs = [
        (float(a), float(b))
        for a, b in zip(a_vals, b_vals)
        if not (math.isnan(float(a)) or math.isnan(float(b)))
    ]
    n = len(pairs)
    if n == 0:
        return {
            "n": 0,
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    mean_a = sum(p[0] for p in pairs) / n
    mean_b = sum(p[1] for p in pairs) / n
    diffs = [p[0] - p[1] for p in pairs]
    obs_diff = sum(diffs) / n

    if n == 1:
        return {
            "n": n,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "diff": obs_diff,
            "ci_low": obs_diff,
            "ci_high": obs_diff,
        }

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_boot)))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)
    return {
        "n": n,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "diff": round(obs_diff, 6),
        "ci_low": round(boot_means[lo_idx], 6),
        "ci_high": round(boot_means[hi_idx], 6),
    }


def exact_mcnemar_binary(a_vals: list[int], b_vals: list[int]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes (one row per independent task).

    Returns W->R (b=0, a=1) and R->W (b=1, a=0) event counts and exact binomial p-value.
    """
    if len(a_vals) != len(b_vals):
        raise ValueError("Paired binary arrays must have equal length")
    w_to_r = 0  # b=0 -> a=1
    r_to_w = 0  # b=1 -> a=0
    both_1 = 0
    both_0 = 0
    for a, b in zip(a_vals, b_vals):
        if a not in (0, 1) or b not in (0, 1):
            continue
        if a == 1 and b == 0:
            w_to_r += 1
        elif a == 0 and b == 1:
            r_to_w += 1
        elif a == 1 and b == 1:
            both_1 += 1
        else:
            both_0 += 1
    discordant = w_to_r + r_to_w
    if discordant == 0:
        p_val = 1.0 if (both_1 + both_0) > 0 else float("nan")
    else:
        res = binomtest(min(w_to_r, r_to_w), n=discordant, p=0.5, alternative="two-sided")
        p_val = float(res.pvalue)
    return {
        "n": w_to_r + r_to_w + both_1 + both_0,
        "w_to_r": w_to_r,
        "r_to_w": r_to_w,
        "both_right": both_1,
        "both_wrong": both_0,
        "discordant": discordant,
        "p_value": p_val if math.isnan(p_val) else round(p_val, 6),
    }


def cluster_bootstrap_ci(
    cluster_rows: dict[str, list[tuple[float, float]]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Cluster/family-level block bootstrap over paired outcomes."""
    clusters = [
        (cid, items)
        for cid, items in cluster_rows.items()
        if items
    ]
    k = len(clusters)
    if k == 0:
        return {"n_clusters": 0, "diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    all_diffs = [a - b for _, items in clusters for a, b in items]
    obs_diff = _mean_or_nan(all_diffs)
    rng = random.Random(seed)
    boot: list[float] = []
    for _ in range(n_boot):
        sampled: list[float] = []
        for _ in range(k):
            _cid, items = clusters[rng.randrange(k)]
            sampled.extend(a - b for a, b in items)
        boot.append(_mean_or_nan(sampled))
    boot.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_boot)))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)
    return {
        "n_clusters": k,
        "n_items": len(all_diffs),
        "diff": round(obs_diff, 6),
        "ci_low": round(boot[lo_idx], 6),
        "ci_high": round(boot[hi_idx], 6),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values preserving NaN entries."""
    indexed = [(i, p) for i, p in enumerate(p_values) if not math.isnan(p)]
    indexed.sort(key=lambda x: x[1])
    m = len(indexed)
    out = [float("nan")] * len(p_values)
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        out[orig_idx] = round(running_max, 6)
    return out
