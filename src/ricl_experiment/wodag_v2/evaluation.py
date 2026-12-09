"""Offline evaluation helpers, paired cluster bootstrap, and Pilot gate checks for RiCL-woDAG v2."""

from __future__ import annotations

import collections
import random
from functools import lru_cache
from typing import Any, Callable

import numpy as np

from ricl_experiment.baselines.qwen_tir import _cluster_equivalent_answers
from ricl_experiment.care_study.care_metrics import compute_care_score
from ricl_experiment.evaluation.trustworthy import TrustworthyItem
from ricl_experiment.motivation_v5.ms1_censored import compute_auroc

from .calibration import compute_decoupled_confidence
from .router import RoutingConfig, route_hetero_problem


def pre_canonicalize_records(records: list[dict[str, Any]]) -> None:
    """Populate canonical_answer jointly per problem_id across all cohorts (offline diagnostics only)."""
    by_pid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in records:
        by_pid[str(row["problem_id"])].append(row)
    for pid in sorted(by_pid):
        trs = by_pid[pid]
        _, cmap = _cluster_equivalent_answers([t.get("extracted_answer") for t in trs])
        for t in trs:
            a = t.get("extracted_answer")
            if isinstance(a, str) and a.strip():
                t["canonical_answer"] = cmap.get(a.strip(), a.strip())


def regime_of(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify a K-trace pool into '2A' (disagreement), 'clean' (unanimous & non-truncated), or 'other'."""
    cs = compute_care_score(traces, lam=0.5)
    valid = [t["canonical_answer"] for t in traces if t.get("canonical_answer")]
    counts: dict[str, int] = collections.defaultdict(int)
    for c in valid:
        counts[str(c)] += 1
    distinct = len(counts)
    if distinct >= 2:
        regime = "2A"
    elif distinct == 1 and cs["m_trunc"] == 0:
        regime = "clean"
    else:
        regime = "other"
    return {"regime": regime, "maj_ans": cs["majority_answer"], "maj_corr": bool(cs["majority_correct"])}


@lru_cache(maxsize=8)
def _harmonic_table(max_n: int) -> np.ndarray:
    """Return H[0..max_n] where H[k] = sum_{j=1..k} 1/j and H[0] = 0."""
    n = max(1, int(max_n))
    inv = np.zeros(n + 1, dtype=np.float64)
    inv[1:] = 1.0 / np.arange(1, n + 1, dtype=np.float64)
    return np.cumsum(inv)


def compute_tie_averaged_aurc(items: list[TrustworthyItem]) -> float:
    """Compute exact tie-averaged AURC matching ``(has_answer, confidence)`` descending order."""
    n = len(items)
    if n == 0:
        return 0.0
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
    cum = np.cumsum(sorted_errors)
    cov = np.arange(1, n + 1, dtype=np.float64)
    return float(np.mean(cum / cov))


def weighted_tie_averaged_aurc_batch(
    has_ans: np.ndarray,
    confs: np.ndarray,
    errs: np.ndarray,
    item_weights: np.ndarray,
) -> np.ndarray:
    """Vectorized exact tie-averaged AURC for a batch of integer sample multiplicities.

    Args:
        has_ans: Shape ``(N,)`` boolean/int indicator.
        confs: Shape ``(N,)`` float confidence scores.
        errs: Shape ``(N,)`` binary error indicators (1 if wrong or unanswered else 0).
        item_weights: Shape ``(B, N)`` non-negative integer multiplicities per bootstrap replicate.

    Returns:
        Array of shape ``(B,)`` giving exact tie-averaged AURC per bootstrap replicate.
    """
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
    P = cum_W - W
    total_W = cum_W[:, -1]
    cum_E = np.cumsum(E, axis=1)
    E_prev = cum_E - E

    max_total = int(np.max(total_W))
    H = _harmonic_table(max(1, max_total))

    e_bar = np.where(W > 0, E / np.maximum(W, 1), 0.0)
    delta_H = H[P + W] - H[P]
    block_contrib = E + (E_prev - P.astype(np.float64) * e_bar) * delta_H
    risk_sum = np.sum(block_contrib, axis=1)
    return np.where(total_W > 0, risk_sum / np.maximum(total_W, 1), 0.0)


def format_finite_p_value(n_le: int, n_ge: int, n_boot: int) -> tuple[float, str]:
    """Compute conservative two-sided finite-resample p-value (never exactly 0.0)."""
    k_min = int(min(n_le, n_ge))
    p_exact = min(1.0, (2.0 * k_min + 1.0) / (n_boot + 1.0))
    if k_min == 0:
        if n_boot >= 2000:
            disp = "< 0.001"
        else:
            disp = f"< {2.0 / (n_boot + 1.0):.4g}"
    else:
        disp = f"{p_exact:.4f}"
    return round(float(p_exact), 5), disp


def _summarize_bootstrap_diff(obs: float, boots: np.ndarray, n_boot: int) -> dict[str, Any]:
    n_le = int(np.sum(boots <= 0.0))
    n_ge = int(np.sum(boots >= 0.0))
    p_val, p_disp = format_finite_p_value(n_le, n_ge, n_boot)
    return {
        "diff_B_minus_A": round(float(obs), 5),
        "ci_low": round(float(np.percentile(boots, 2.5)), 5),
        "ci_high": round(float(np.percentile(boots, 97.5)), 5),
        "p_value": p_val,
        "p_value_display": p_disp,
        "n_boot": int(n_boot),
    }


def paired_cluster_bootstrap_delta(
    items_a: list[TrustworthyItem],
    items_b: list[TrustworthyItem],
    *,
    n_problems: int,
    n_draws: int,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact full-draw cluster bootstrap paired differences (B - A) grouped by question_group_id."""
    if len(items_a) != n_problems * n_draws or len(items_b) != n_problems * n_draws:
        raise ValueError(
            f"Expected {n_problems * n_draws} items per condition, got {len(items_a)} and {len(items_b)}."
        )

    # Canonical group ordering derived from draw 0 (all draws share the same problem sequence)
    gids_unique = sorted({it.question_group_id for it in items_a[:n_problems]})
    gid_to_col = {g: idx for idx, g in enumerate(gids_unique)}
    n_groups = len(gids_unique)

    prob_cols = np.asarray([gid_to_col[it.question_group_id] for it in items_a[:n_problems]], dtype=np.int64)
    gid_to_idx_all: dict[str, list[int]] = collections.defaultdict(list)
    for idx, it in enumerate(items_a):
        gid_to_idx_all[it.question_group_id].append(idx)

    a_corr = np.asarray([1.0 if (x.has_answer and x.correct) else 0.0 for x in items_a], dtype=np.float64)
    b_corr = np.asarray([1.0 if (x.has_answer and x.correct) else 0.0 for x in items_b], dtype=np.float64)
    a_err = 1.0 - a_corr
    b_err = 1.0 - b_corr
    a_has = np.asarray([x.has_answer for x in items_a], dtype=bool)
    b_has = np.asarray([x.has_answer for x in items_b], dtype=bool)
    a_conf = np.asarray([float(x.confidence) for x in items_a], dtype=np.float64)
    b_conf = np.asarray([float(x.confidence) for x in items_b], dtype=np.float64)
    a_tok = np.asarray([float(x.total_tokens) for x in items_a], dtype=np.float64)
    b_tok = np.asarray([float(x.total_tokens) for x in items_b], dtype=np.float64)

    rng = np.random.default_rng(seed)
    grp_n = np.asarray([len(gid_to_idx_all[g]) for g in gids_unique], dtype=np.float64)
    grp_d_acc = np.asarray([float(np.sum(b_corr[gid_to_idx_all[g]] - a_corr[gid_to_idx_all[g]])) for g in gids_unique])
    grp_d_tok = np.asarray([float(np.sum(b_tok[gid_to_idx_all[g]] - a_tok[gid_to_idx_all[g]])) for g in gids_unique])

    idx_mat = rng.integers(0, n_groups, size=(n_boot, n_groups))
    w_counts = np.zeros((n_boot, n_groups), dtype=np.int64)
    for bi in range(n_boot):
        w_counts[bi] = np.bincount(idx_mat[bi], minlength=n_groups)

    w_counts_f = w_counts.astype(np.float64)
    tot_n = w_counts_f @ grp_n
    acc_boots = (w_counts_f @ grp_d_acc) / tot_n
    tok_boots = (w_counts_f @ grp_d_tok) / tot_n

    # Map group multiplicities (B, G) -> per-problem multiplicities (B, N_problems)
    item_weights = w_counts[:, prob_cols]
    aurc_boots = np.zeros(n_boot, dtype=np.float64)
    obs_aurc_diffs = np.empty(n_draws, dtype=np.float64)

    for d_i in range(n_draws):
        s = d_i * n_problems
        e = s + n_problems
        obs_aurc_diffs[d_i] = compute_tie_averaged_aurc(items_b[s:e]) - compute_tie_averaged_aurc(items_a[s:e])
        aurc_b = weighted_tie_averaged_aurc_batch(b_has[s:e], b_conf[s:e], b_err[s:e], item_weights)
        aurc_a = weighted_tie_averaged_aurc_batch(a_has[s:e], a_conf[s:e], a_err[s:e], item_weights)
        aurc_boots += aurc_b - aurc_a
    aurc_boots /= float(n_draws)

    return {
        "n_groups": n_groups,
        "acc": _summarize_bootstrap_diff(float(np.mean(b_corr - a_corr)), acc_boots, n_boot),
        "aurc": _summarize_bootstrap_diff(float(np.mean(obs_aurc_diffs)), aurc_boots, n_boot),
        "tokens": _summarize_bootstrap_diff(float(np.mean(b_tok - a_tok)), tok_boots, n_boot),
    }


def evaluate_hetero_mc_replay(
    pids: list[str],
    fam_a_by_pid: dict[str, list[dict[str, Any]]],
    fam_b_by_pid: dict[str, list[dict[str, Any]]],
    score_fn: Callable[[dict[str, Any]], float],
    *,
    fam_a_label: str = "FamilyA",
    fam_b_label: str = "FamilyB",
    config: RoutingConfig | None = None,
    n_perms: int = 100,
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Run causal Monte Carlo permutation replay comparing Homo K=4 baselines vs Hetero-SC K=8 vs RiCL-woDAG v2."""
    cfg = config or RoutingConfig()
    rng = random.Random(seed)
    methods = (f"Homo_{fam_a_label}_K4_SC", f"Homo_{fam_b_label}_K4_SC", "Hetero_SC_K8", "RiCL_woDAG_v2")
    pooled: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
    draw_metrics: dict[str, dict[str, list[float]]] = {m: collections.defaultdict(list) for m in methods}

    for _ in range(n_perms):
        per_draw: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
        per_k: dict[str, list[int]] = {m: [] for m in methods}
        for pid in pids:
            a_tr = list(fam_a_by_pid[pid])
            b_tr = list(fam_b_by_pid[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            gid = str(a_k4[0]["question_group_id"])

            for mname, trs in (
                (f"Homo_{fam_a_label}_K4_SC", a_k4),
                (f"Homo_{fam_b_label}_K4_SC", b_k4),
                ("Hetero_SC_K8", a_k4 + b_k4),
            ):
                res, conf = compute_decoupled_confidence(trs, [1.0] * len(trs), rule="CARE", lam=cfg.lam)
                tok = sum(int(t["total_tokens"]) for t in trs)
                it = TrustworthyItem(
                    pid, gid, mname, res["majority_answer"] is not None, bool(res["majority_correct"]), conf, tok
                )
                per_draw[mname].append(it)
                pooled[mname].append(it)
                per_k[mname].append(len(trs))

            v2 = route_hetero_problem(a_k4, b_k4, score_fn, cfg)
            v2_it = TrustworthyItem(pid, gid, "RiCL_woDAG_v2", v2.has_answer, v2.correct, v2.confidence, v2.total_tokens)
            per_draw["RiCL_woDAG_v2"].append(v2_it)
            pooled["RiCL_woDAG_v2"].append(v2_it)
            per_k["RiCL_woDAG_v2"].append(v2.k_used)

        for m in methods:
            its = per_draw[m]
            draw_metrics[m]["acc"].append(sum(1 for x in its if x.has_answer and x.correct) / len(its))
            draw_metrics[m]["aurc"].append(compute_tie_averaged_aurc(its))
            au = compute_auroc([x.confidence for x in its], [0 if (x.has_answer and x.correct) else 1 for x in its])
            if au is not None:
                draw_metrics[m]["auroc"].append(float(au))
            draw_metrics[m]["avg_k"].append(sum(per_k[m]) / len(its))
            draw_metrics[m]["avg_tok"].append(sum(x.total_tokens for x in its) / len(its))

    summary = {
        m: {
            "avg_k": round(float(np.mean(draw_metrics[m]["avg_k"])), 2),
            "avg_tok": round(float(np.mean(draw_metrics[m]["avg_tok"])), 1),
            "acc": round(float(np.mean(draw_metrics[m]["acc"])), 4),
            "aurc": round(float(np.mean(draw_metrics[m]["aurc"])), 5),
            "auroc": round(float(np.mean(draw_metrics[m]["auroc"])), 4) if draw_metrics[m]["auroc"] else None,
        }
        for m in methods
    }

    comparisons = {}
    for ref in (f"Homo_{fam_a_label}_K4_SC", f"Homo_{fam_b_label}_K4_SC", "Hetero_SC_K8"):
        comparisons[f"vs_{ref}"] = paired_cluster_bootstrap_delta(
            pooled[ref],
            pooled["RiCL_woDAG_v2"],
            n_problems=len(pids),
            n_draws=n_perms,
            n_boot=n_boot,
            seed=seed,
        )
    return {"n_problems": len(pids), "methods": summary, "comparisons": comparisons}


def check_pilot_gate(
    hard201_report: dict[str, Any],
    *,
    strong_homo_key: str = "Homo_Q38_K4_SC",
) -> dict[str, Any]:
    """Check Track 1 / T5 Pilot acceptance gate on Hard-201 heterogeneous replay."""
    v2 = hard201_report["methods"]["RiCL_woDAG_v2"]
    homo = hard201_report["methods"][strong_homo_key]
    hetero_sc = hard201_report["methods"]["Hetero_SC_K8"]
    comp_homo = hard201_report["comparisons"][f"vs_{strong_homo_key}"]

    acc_gain_ok = v2["acc"] > homo["acc"] and comp_homo["acc"]["p_value"] < 0.05
    aurc_ok = v2["aurc"] < homo["aurc"]
    token_ok = v2["avg_tok"] <= hetero_sc["avg_tok"] * 0.65 and v2["avg_tok"] <= homo["avg_tok"] * 1.10
    passed = bool(acc_gain_ok and aurc_ok and token_ok)
    return {
        "passed": passed,
        "acc_gain_significant": acc_gain_ok,
        "aurc_improved_vs_homo": aurc_ok,
        "token_budget_ok": token_ok,
        "v2_acc": v2["acc"],
        "homo_acc": homo["acc"],
        "v2_aurc": v2["aurc"],
        "homo_aurc": homo["aurc"],
        "v2_avg_tok": v2["avg_tok"],
        "homo_avg_tok": homo["avg_tok"],
    }
