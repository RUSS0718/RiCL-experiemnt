"""Selective risk metrics (AURC, E-AURC, Risk@Coverage), ECE/Brier, and paired cluster bootstrap for PACT."""

from __future__ import annotations

import collections
from typing import Any

import numpy as np

from ricl_experiment.evaluation.trustworthy import TrustworthyItem
from ricl_experiment.wodag_v2.evaluation import (
    _summarize_bootstrap_diff,
    check_pilot_gate,
    compute_tie_averaged_aurc,
    evaluate_hetero_mc_replay,
    format_finite_p_value,
    paired_cluster_bootstrap_delta,
    pre_canonicalize_records,
    regime_of,
    weighted_tie_averaged_aurc_batch,
)

DEFAULT_SELECTIVE_COVERAGES: tuple[float, ...] = (0.50, 0.70, 0.80, 0.90, 0.95, 1.00)


def _sorted_tie_averaged_errors(items: list[TrustworthyItem]) -> np.ndarray:
    """Return length-N error array ordered by ``(has_answer, confidence)`` descending with exact tie averaging."""
    n = len(items)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    tie_groups: dict[tuple[bool, float], list[float]] = collections.defaultdict(list)
    for it in items:
        err = 0.0 if (it.has_answer and it.correct) else 1.0
        tie_groups[(bool(it.has_answer), float(it.confidence))].append(err)
    sorted_errors = np.empty(n, dtype=np.float64)
    pos = 0
    for key in sorted(tie_groups.keys(), reverse=True):
        grp = tie_groups[key]
        m = len(grp)
        sorted_errors[pos : pos + m] = sum(grp) / m
        pos += m
    return sorted_errors


def compute_optimal_aurc(items: list[TrustworthyItem]) -> float:
    """Compute exact finite-sample oracle AURC (all correct items ranked before all errors)."""
    n = len(items)
    if n == 0:
        return 0.0
    n_corr = sum(1 for it in items if it.has_answer and it.correct)
    if n_corr >= n:
        return 0.0
    ks = np.arange(n_corr + 1, n + 1, dtype=np.float64)
    return float(np.sum((ks - n_corr) / ks) / n)


def compute_eaurc(items: list[TrustworthyItem]) -> float:
    """Compute Excess AURC (``AURC - AURC_opt``) isolating risk-ranking quality from base accuracy."""
    if not items:
        return 0.0
    return max(0.0, float(compute_tie_averaged_aurc(items) - compute_optimal_aurc(items)))


def compute_risk_at_coverage(
    items: list[TrustworthyItem],
    coverages: tuple[float, ...] = DEFAULT_SELECTIVE_COVERAGES,
) -> dict[str, float]:
    """Compute tie-averaged selective risk at matched coverage fractions (monotonic-transform invariant)."""
    n = len(items)
    if n == 0:
        return {f"{c:.2f}": 0.0 for c in coverages}
    sorted_errors = _sorted_tie_averaged_errors(items)
    cum_err = np.cumsum(sorted_errors)
    out: dict[str, float] = {}
    for c in coverages:
        k = max(1, min(n, int(round(float(c) * n))))
        out[f"{c:.2f}"] = float(cum_err[k - 1] / k)
    return out


def compute_ece_and_brier(
    probs: list[float] | np.ndarray,
    corrects: list[int] | np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute 10-bin Expected Calibration Error (ECE) and Brier score."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(corrects, dtype=np.float64)
    n = len(p)
    if n == 0:
        return {"ece": 0.0, "brier": 0.0}
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        mask = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return {"ece": round(float(ece), 5), "brier": round(float(brier), 5)}


def _weighted_risk_at_cov_batch(
    has_ans: np.ndarray,
    confs: np.ndarray,
    errs: np.ndarray,
    item_weights: np.ndarray,
    target_cov: float,
) -> np.ndarray:
    """Vectorized exact tie-averaged selective risk at ``target_cov`` for integer bootstrap weights."""
    n_boot, n_items = item_weights.shape
    if n_items == 0:
        return np.zeros(n_boot, dtype=np.float64)
    order = np.asarray(
        sorted(range(n_items), key=lambda idx: (bool(has_ans[idx]), float(confs[idx])), reverse=True),
        dtype=np.int64,
    )
    h_ord = np.asarray(has_ans[order], dtype=bool)
    c_ord = np.asarray(confs[order], dtype=np.float64)
    e_ord = np.asarray(errs[order], dtype=np.float64)
    w_ord = np.asarray(item_weights[:, order], dtype=np.int64)
    ew_ord = w_ord.astype(np.float64) * e_ord

    if n_items == 1:
        W = w_ord
        E = ew_ord
    else:
        is_new = np.empty(n_items, dtype=bool)
        is_new[0] = True
        is_new[1:] = (h_ord[1:] != h_ord[:-1]) | (c_ord[1:] != c_ord[:-1])
        block_starts = np.flatnonzero(is_new)
        if len(block_starts) == n_items:
            W = w_ord
            E = ew_ord
        else:
            W = np.add.reduceat(w_ord, block_starts, axis=1)
            E = np.add.reduceat(ew_ord, block_starts, axis=1)

    cum_W = np.cumsum(W, axis=1)
    cum_E = np.cumsum(E, axis=1)
    total_W = cum_W[:, -1]
    k_target = np.maximum(1, np.rint(float(target_cov) * total_W).astype(np.int64))

    # Locate the tie-block covering rank k_target per bootstrap replicate (vectorized across n_boot)
    idx = np.argmax(cum_W >= k_target[:, None], axis=1)
    rows = np.arange(n_boot)
    prev_w = np.where(idx > 0, cum_W[rows, np.maximum(0, idx - 1)], 0)
    prev_e = np.where(idx > 0, cum_E[rows, np.maximum(0, idx - 1)], 0.0)
    blk_w = W[rows, idx]
    blk_e = E[rows, idx]
    frac_in_blk = np.where(blk_w > 0, (k_target - prev_w) / np.maximum(1, blk_w), 0.0)
    err_at_k = prev_e + frac_in_blk * blk_e
    return err_at_k / np.maximum(1, k_target)


def paired_cluster_bootstrap_selective(
    items_a: list[TrustworthyItem],
    items_b: list[TrustworthyItem],
    *,
    n_problems: int,
    n_draws: int,
    coverages: tuple[float, ...] = (0.80, 0.90),
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired cluster bootstrap (B - A) for Acc, AURC, E-AURC, Risk@Coverage, and Tokens."""
    base = paired_cluster_bootstrap_delta(
        items_a,
        items_b,
        n_problems=n_problems,
        n_draws=n_draws,
        n_boot=n_boot,
        seed=seed,
    )
    gids_unique = sorted({it.question_group_id for it in items_a[:n_problems]})
    gid_to_col = {g: idx for idx, g in enumerate(gids_unique)}
    n_groups = len(gids_unique)
    prob_cols = np.asarray([gid_to_col[it.question_group_id] for it in items_a[:n_problems]], dtype=np.int64)

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_groups, size=(n_boot, n_groups))
    w_counts = np.zeros((n_boot, n_groups), dtype=np.int64)
    for bi in range(n_boot):
        w_counts[bi] = np.bincount(idx_mat[bi], minlength=n_groups)
    item_weights = w_counts[:, prob_cols]

    a_corr = np.asarray([1.0 if (x.has_answer and x.correct) else 0.0 for x in items_a], dtype=np.float64)
    b_corr = np.asarray([1.0 if (x.has_answer and x.correct) else 0.0 for x in items_b], dtype=np.float64)
    a_err = 1.0 - a_corr
    b_err = 1.0 - b_corr
    a_has = np.asarray([x.has_answer for x in items_a], dtype=bool)
    b_has = np.asarray([x.has_answer for x in items_b], dtype=bool)
    a_conf = np.asarray([float(x.confidence) for x in items_a], dtype=np.float64)
    b_conf = np.asarray([float(x.confidence) for x in items_b], dtype=np.float64)

    eaurc_boots = np.zeros(n_boot, dtype=np.float64)
    obs_eaurc_diffs = np.empty(n_draws, dtype=np.float64)
    rc_boots: dict[float, np.ndarray] = {c: np.zeros(n_boot, dtype=np.float64) for c in coverages}
    obs_rc_diffs: dict[float, np.ndarray] = {c: np.empty(n_draws, dtype=np.float64) for c in coverages}

    total_W = np.sum(item_weights, axis=1)
    max_total = int(np.max(total_W))
    inv_k = np.zeros(max_total + 1, dtype=np.float64)
    inv_k[1:] = 1.0 / np.arange(1, max_total + 1, dtype=np.float64)
    H_tab = np.cumsum(inv_k)

    def _opt_aurc_batch(corr_slice: np.ndarray) -> np.ndarray:
        n_c = np.rint(item_weights.astype(np.float64) @ corr_slice).astype(np.int64)
        # sum_{k=n_c+1..N} (1 - n_c/k) = (N - n_c) - n_c * (H[N] - H[n_c])
        n_e = total_W - n_c
        return (n_e.astype(np.float64) - n_c.astype(np.float64) * (H_tab[total_W] - H_tab[n_c])) / np.maximum(1, total_W)

    for d_i in range(n_draws):
        s = d_i * n_problems
        e = s + n_problems
        obs_eaurc_diffs[d_i] = compute_eaurc(items_b[s:e]) - compute_eaurc(items_a[s:e])
        aurc_b = weighted_tie_averaged_aurc_batch(b_has[s:e], b_conf[s:e], b_err[s:e], item_weights)
        aurc_a = weighted_tie_averaged_aurc_batch(a_has[s:e], a_conf[s:e], a_err[s:e], item_weights)
        opt_b = _opt_aurc_batch(b_corr[s:e])
        opt_a = _opt_aurc_batch(a_corr[s:e])
        eaurc_boots += (aurc_b - opt_b) - (aurc_a - opt_a)

        rc_b_obs = compute_risk_at_coverage(items_b[s:e], coverages=coverages)
        rc_a_obs = compute_risk_at_coverage(items_a[s:e], coverages=coverages)
        for c in coverages:
            ck = f"{c:.2f}"
            obs_rc_diffs[c][d_i] = rc_b_obs[ck] - rc_a_obs[ck]
            rb = _weighted_risk_at_cov_batch(b_has[s:e], b_conf[s:e], b_err[s:e], item_weights, c)
            ra = _weighted_risk_at_cov_batch(a_has[s:e], a_conf[s:e], a_err[s:e], item_weights, c)
            rc_boots[c] += rb - ra

    eaurc_boots /= float(n_draws)
    base["eaurc"] = _summarize_bootstrap_diff(float(np.mean(obs_eaurc_diffs)), eaurc_boots, n_boot)
    for c in coverages:
        rc_boots[c] /= float(n_draws)
        key = f"risk_at_{int(round(c * 100))}"
        base[key] = _summarize_bootstrap_diff(float(np.mean(obs_rc_diffs[c])), rc_boots[c], n_boot)
    return base


def compute_false_consensus_early_stop_metrics(
    items: list[TrustworthyItem],
    early_stopped_flags: list[bool],
) -> dict[str, float]:
    """Quantify early-stop rate, error rate among early stops, and overall False-Consensus Early-Stop Rate (FC-ESR)."""
    n = len(items)
    if n == 0 or len(early_stopped_flags) != n:
        return {"early_stop_rate": 0.0, "early_stop_error_rate": 0.0, "fc_esr": 0.0}
    n_es = sum(1 for f in early_stopped_flags if f)
    n_fc = sum(
        1
        for it, f in zip(items, early_stopped_flags)
        if f and not (it.has_answer and it.correct)
    )
    return {
        "early_stop_rate": round(n_es / n, 4),
        "early_stop_error_rate": round((n_fc / n_es) if n_es > 0 else 0.0, 4),
        "fc_esr": round(n_fc / n, 5),
    }


def compute_cost_at_matched_risk(
    strategy_rows: list[dict[str, Any]],
    *,
    coverage_key: str = "0.80",
    risk_targets: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.065, 0.08),
    min_acc: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Find minimum expected token cost per strategy family achieving Risk@Coverage <= alpha (and optional Acc floor)."""
    families = sorted({str(r["family"]) for r in strategy_rows})
    table: dict[str, dict[str, Any]] = {}
    for alpha in risk_targets:
        a_key = f"{alpha:.3f}"
        table[a_key] = {}
        for fam in families:
            cands = [
                r
                for r in strategy_rows
                if str(r["family"]) == fam
                and float(r["risk_at_coverage"][coverage_key]) <= alpha + 1e-12
                and (min_acc is None or float(r["acc"]) >= min_acc - 1e-12)
            ]
            if not cands:
                table[a_key][fam] = {"feasible": False, "min_avg_tok": None, "config": None}
            else:
                best = min(cands, key=lambda r: (float(r["avg_tok"]), float(r["risk_at_coverage"][coverage_key])))
                table[a_key][fam] = {
                    "feasible": True,
                    "min_avg_tok": round(float(best["avg_tok"]), 1),
                    "acc": round(float(best["acc"]), 4),
                    "risk": round(float(best["risk_at_coverage"][coverage_key]), 5),
                    "eaurc": round(float(best["eaurc"]), 5),
                    "config": str(best["config"]),
                }
    return table
