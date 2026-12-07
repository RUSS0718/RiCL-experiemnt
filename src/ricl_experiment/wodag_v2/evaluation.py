"""Offline evaluation helpers, paired cluster bootstrap, and Pilot gate checks for RiCL-woDAG v2."""

from __future__ import annotations

import collections
import random
from typing import Any, Callable

import numpy as np

from ricl_experiment.baselines.qwen_tir import _cluster_equivalent_answers
from ricl_experiment.care_study.care_metrics import compute_care_score
from ricl_experiment.evaluation.trustworthy import TrustworthyItem, compute_risk_coverage_curve
from ricl_experiment.motivation_v5.ms1_censored import compute_auroc

from .calibration import compute_decoupled_confidence
from .router import RoutingConfig, route_hetero_problem


def pre_canonicalize_records(records: list[dict[str, Any]]) -> None:
    """Populate canonical_answer jointly per problem_id across all cohorts."""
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


def _fast_aurc(confs: np.ndarray, errs: np.ndarray) -> float:
    order = np.argsort(-confs, kind="mergesort")
    e_sorted = errs[order]
    c_sorted = confs[order]
    n = len(e_sorted)
    cum = np.cumsum(e_sorted)
    cov = np.arange(1, n + 1, dtype=np.float64)
    if np.any(c_sorted[:-1] == c_sorted[1:]):
        risk = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and c_sorted[j] == c_sorted[i]:
                j += 1
            if j - i > 1:
                prev_err = cum[i - 1] if i > 0 else 0.0
                mean_tie = float(np.sum(e_sorted[i:j])) / (j - i)
                for k_pos in range(i, j):
                    risk[k_pos] = (prev_err + (k_pos - i + 1) * mean_tie) / (k_pos + 1)
            else:
                risk[i] = cum[i] / (i + 1)
            i = j
    else:
        risk = cum / cov
    return float(np.mean(risk))


def paired_cluster_bootstrap_delta(
    items_a: list[TrustworthyItem],
    items_b: list[TrustworthyItem],
    *,
    n_problems: int,
    n_draws: int,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster bootstrap paired differences (B - A) grouped by question_group_id."""
    gids_unique = sorted({it.question_group_id for it in items_a})
    gid_to_idx: dict[str, list[int]] = collections.defaultdict(list)
    for idx, it in enumerate(items_a):
        gid_to_idx[it.question_group_id].append(idx)

    a_corr = np.asarray([1.0 if x.correct else 0.0 for x in items_a])
    b_corr = np.asarray([1.0 if x.correct else 0.0 for x in items_b])
    a_err = 1.0 - a_corr
    b_err = 1.0 - b_corr
    a_conf = np.asarray([float(x.confidence) for x in items_a])
    b_conf = np.asarray([float(x.confidence) for x in items_b])
    a_tok = np.asarray([float(x.total_tokens) for x in items_a])
    b_tok = np.asarray([float(x.total_tokens) for x in items_b])

    rng = np.random.default_rng(seed)
    n_groups = len(gids_unique)
    grp_n = np.asarray([len(gid_to_idx[g]) for g in gids_unique], dtype=np.float64)
    grp_d_acc = np.asarray([float(np.sum(b_corr[gid_to_idx[g]] - a_corr[gid_to_idx[g]])) for g in gids_unique])
    grp_d_tok = np.asarray([float(np.sum(b_tok[gid_to_idx[g]] - a_tok[gid_to_idx[g]])) for g in gids_unique])

    idx_mat = rng.integers(0, n_groups, size=(n_boot, n_groups))
    w_counts = np.zeros((n_boot, n_groups), dtype=np.float64)
    for bi in range(n_boot):
        w_counts[bi] = np.bincount(idx_mat[bi], minlength=n_groups)
    tot_n = w_counts @ grp_n
    acc_boots = (w_counts @ grp_d_acc) / tot_n
    tok_boots = (w_counts @ grp_d_tok) / tot_n

    step = max(1, n_draws // 20)
    sub_idxs = [i for d_i in range(0, n_draws, step) for i in range(d_i * n_problems, (d_i + 1) * n_problems)]
    sub_gid_to_loc: dict[str, list[int]] = collections.defaultdict(list)
    for loc_i, orig_i in enumerate(sub_idxs):
        sub_gid_to_loc[items_a[orig_i].question_group_id].append(loc_i)
    sub_a_err, sub_b_err = a_err[sub_idxs], b_err[sub_idxs]
    sub_a_conf, sub_b_conf = a_conf[sub_idxs], b_conf[sub_idxs]

    n_aurc_boot = min(500, n_boot)
    aurc_boots = np.empty(n_aurc_boot, dtype=np.float64)
    for bi in range(n_aurc_boot):
        loc = [li for gi in idx_mat[bi] for li in sub_gid_to_loc[gids_unique[gi]]]
        aurc_boots[bi] = _fast_aurc(sub_b_conf[loc], sub_b_err[loc]) - _fast_aurc(sub_a_conf[loc], sub_a_err[loc])

    def _summarize(obs: float, arr: np.ndarray) -> dict[str, float]:
        p = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
        return {
            "diff_B_minus_A": round(obs, 5),
            "ci_low": round(float(np.percentile(arr, 2.5)), 5),
            "ci_high": round(float(np.percentile(arr, 97.5)), 5),
            "p_value": round(min(1.0, max(0.0, p)), 4),
        }

    return {
        "n_groups": n_groups,
        "acc": _summarize(float(np.mean(b_corr - a_corr)), acc_boots),
        "aurc": _summarize(_fast_aurc(b_conf, b_err) - _fast_aurc(a_conf, a_err), aurc_boots),
        "tokens": _summarize(float(np.mean(b_tok - a_tok)), tok_boots),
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
    """Run Monte Carlo permutation replay comparing Homo K=4 baselines vs Hetero-SC K=8 vs RiCL-woDAG v2."""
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
                it = TrustworthyItem(pid, gid, mname, res["majority_answer"] is not None, res["majority_correct"], conf, tok)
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
            rc = compute_risk_coverage_curve(its, coverage_grid=(0.80,))
            draw_metrics[m]["acc"].append(sum(1 for x in its if x.correct) / len(its))
            draw_metrics[m]["aurc"].append(rc["aurc"])
            draw_metrics[m]["auroc"].append(compute_auroc([x.confidence for x in its], [0 if x.correct else 1 for x in its]))
            draw_metrics[m]["avg_k"].append(sum(per_k[m]) / len(its))
            draw_metrics[m]["avg_tok"].append(sum(x.total_tokens for x in its) / len(its))

    summary = {
        m: {
            "avg_k": round(float(np.mean(draw_metrics[m]["avg_k"])), 2),
            "avg_tok": round(float(np.mean(draw_metrics[m]["avg_tok"])), 1),
            "acc": round(float(np.mean(draw_metrics[m]["acc"])), 4),
            "aurc": round(float(np.mean(draw_metrics[m]["aurc"])), 5),
            "auroc": round(float(np.mean(draw_metrics[m]["auroc"])), 4),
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
