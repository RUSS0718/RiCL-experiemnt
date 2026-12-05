"""MS1: Censored Consensus (Zero-API offline audit, budget simulation, LRT, and risk comparison)."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from ricl_experiment.baselines.risc import compute_agreement_features
from ricl_experiment.evaluation.trustworthy import TrustworthyItem, compute_risk_coverage_curve

from .data_audit import CohortProblem, RouteRecord, load_all_cohorts
from .grading import cluster_valid_answers, is_answer_correct

ESTIMATORS = ("A", "C", "D", "E", "F", "G")
BUDGET_SIM_CAPS = (8192, 12288, 16384, 24576, 32768)


def _trunc_bucket(frac: float) -> str:
    if frac <= 0.0:
        return "0%"
    if frac <= 0.25:
        return "(0,25%]"
    if frac <= 0.50:
        return "(25,50%]"
    if frac < 1.0:
        return "(50,100%)"
    return "100%"


def _consensus_bucket(rho: float, k_valid: int) -> str:
    if k_valid == 0:
        return "no_answer"
    if rho >= 0.9999:
        return "100%"
    if rho >= 0.60:
        return "[60%,100%)"
    return "<60%"


def compute_problem_features(prob: CohortProblem, routes: list[RouteRecord] | None = None) -> dict[str, Any]:
    """Compute consensus, censoring, RISC proxy features, and analytical risk estimators."""
    rs = routes if routes is not None else prob.routes
    k_sampled = len(rs)
    answers = [r.extracted_answer for r in rs]
    clust = cluster_valid_answers(answers)
    k_valid = int(clust["k_valid"])
    c1 = int(clust["c1"])
    c2 = int(clust["c2"])
    maj_ans = clust["majority_answer"]
    has_answer = maj_ans is not None
    maj_correct = is_answer_correct(prob.problem_id, maj_ans, prob.reference_answer) if maj_ans else False

    n_censored = sum(1 for r in rs if r.censored)
    n_trunc_len = sum(1 for r in rs if r.truncated_length)
    n_no_ans = sum(1 for r in rs if r.no_answer)

    # Exact RISC agreement features from baselines/risc.py
    traces_for_risc = [{"answer": r.extracted_answer, "truncated": r.truncated_length} for r in rs]
    risc_feats = compute_agreement_features(traces_for_risc)

    rho_valid = (c1 / k_valid) if k_valid > 0 else 0.0
    trunc_ratio = (n_censored / k_sampled) if k_sampled > 0 else 1.0
    trunc_len_ratio = (n_trunc_len / k_sampled) if k_sampled > 0 else 1.0
    all_support = (c1 / k_sampled) if k_sampled > 0 else 0.0
    robust_margin = max(0.0, min(1.0, 0.5 + 0.5 * ((c1 - c2 - n_censored) / max(1, k_sampled))))
    k_valid_ratio = (k_valid / k_sampled) if k_sampled > 0 else 0.0

    return {
        "cohort": prob.cohort,
        "model_family": prob.model_family,
        "dataset": prob.dataset,
        "problem_id": prob.problem_id,
        "question_group_id": prob.question_group_id,
        "difficulty_tag": prob.difficulty_tag,
        "difficulty_num": prob.difficulty_num,
        "k_sampled": k_sampled,
        "k_valid": k_valid,
        "c1": c1,
        "c2": c2,
        "n_censored": n_censored,
        "n_trunc_len": n_trunc_len,
        "n_no_ans": n_no_ans,
        "has_answer": has_answer,
        "maj_correct": maj_correct,
        "error": 0 if (has_answer and maj_correct) else 1,
        "trunc_ratio": trunc_ratio,
        "trunc_len_ratio": trunc_len_ratio,
        "rho_valid": rho_valid,
        "k_valid_ratio": k_valid_ratio,
        "all_support": all_support,
        "robust_margin": robust_margin,
        "risc_margin": float(risc_feats["margin"]),
        "risc_entropy": float(risc_feats["entropy"]),
        "risc_num_unique": float(risc_feats["num_unique"]),
        "trunc_bucket": _trunc_bucket(trunc_ratio),
        "consensus_bucket": _consensus_bucket(rho_valid, k_valid),
        "total_tokens": sum(r.total_tokens for r in rs),
    }


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit L2-regularized logistic regression via L-BFGS-B; return (w, mean, std)."""
    if len(y) == 0 or len(np.unique(y)) < 2:
        p = float(np.mean(y)) if len(y) else 0.5
        p = max(1e-4, min(1.0 - 1e-4, p))
        w = np.zeros(X.shape[1] + 1)
        w[0] = math.log(p / (1.0 - p))
        return w, np.zeros(X.shape[1]), np.ones(X.shape[1])

    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Xn = (X - mu) / sd
    Xd = np.column_stack([np.ones(len(y)), Xn])

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(Xd @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = -np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        reg = 0.5 * l2 * float(np.sum(w[1:] ** 2)) / len(y)
        grad = (Xd.T @ (p - y)) / len(y)
        grad[1:] += (l2 / len(y)) * w[1:]
        return float(nll + reg), grad

    res = minimize(loss_and_grad, np.zeros(Xd.shape[1]), jac=True, method="L-BFGS-B")
    return res.x, mu, sd


def _predict_logistic(X: np.ndarray, w: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xn = (X - mu) / sd
    Xd = np.column_stack([np.ones(len(X)), Xn])
    z = np.clip(Xd @ w, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def assign_oof_risc_scores(rows: list[dict[str, Any]], *, n_folds: int = 5) -> None:
    """Attach strictly out-of-fold P(correct) scores for Arm C (RISC) and Arm G (RISC+Trunc)."""
    if not rows:
        return
    groups = sorted({r["question_group_id"] for r in rows})
    fold_map: dict[str, int] = {}
    for g in groups:
        h = int(hashlib.sha256(g.encode("utf-8")).hexdigest(), 16)
        fold_map[g] = h % n_folds

    X_c = np.array(
        [[r["rho_valid"], r["risc_margin"], r["risc_entropy"], r["risc_num_unique"]] for r in rows],
        dtype=float,
    )
    X_g = np.array(
        [
            [
                r["rho_valid"],
                r["risc_margin"],
                r["risc_entropy"],
                r["risc_num_unique"],
                r["trunc_ratio"],
                r["k_valid_ratio"],
                r["all_support"],
            ]
            for r in rows
        ],
        dtype=float,
    )
    y = np.array([1.0 if r["maj_correct"] else 0.0 for r in rows], dtype=float)
    folds = np.array([fold_map[r["question_group_id"]] for r in rows], dtype=int)

    pred_c = np.zeros(len(rows), dtype=float)
    pred_g = np.zeros(len(rows), dtype=float)

    for f in range(n_folds):
        test_mask = folds == f
        train_mask = ~test_mask
        if not np.any(test_mask):
            continue
        if np.sum(train_mask) < 10:
            pred_c[test_mask] = [r["rho_valid"] for r, m in zip(rows, test_mask, strict=True) if m]
            pred_g[test_mask] = [r["all_support"] for r, m in zip(rows, test_mask, strict=True) if m]
            continue
        wc, muc, sdc = _fit_logistic_l2(X_c[train_mask], y[train_mask])
        wg, mug, sdg = _fit_logistic_l2(X_g[train_mask], y[train_mask])
        pred_c[test_mask] = _predict_logistic(X_c[test_mask], wc, muc, sdc)
        pred_g[test_mask] = _predict_logistic(X_g[test_mask], wg, mug, sdg)

    for r, pc, pg in zip(rows, pred_c, pred_g, strict=True):
        r["conf_C"] = float(pc)
        r["conf_G"] = float(pg)


def _confidence_for_arm(row: dict[str, Any], arm: str) -> float:
    if arm == "A":
        return float(row["rho_valid"])
    if arm == "D":
        return float(1.0 - row["trunc_ratio"])
    if arm == "E":
        return float(row["all_support"])
    if arm == "F":
        return float(row["robust_margin"])
    if arm == "C":
        return float(row.get("conf_C", row["rho_valid"]))
    if arm == "G":
        return float(row.get("conf_G", row["all_support"]))
    raise ValueError(f"Unknown estimator arm: {arm}")


def compute_auroc(scores_correct_prob: list[float], is_error: list[int]) -> float | None:
    """Exact tie-aware AUROC for predicting error (risk = 1 - conf)."""
    pos = [1.0 - s for s, e in zip(scores_correct_prob, is_error, strict=True) if e == 1]
    neg = [1.0 - s for s, e in zip(scores_correct_prob, is_error, strict=True) if e == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for rp in pos:
        for rn in neg:
            if rp > rn:
                wins += 1.0
            elif rp == rn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def evaluate_estimator(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    """Evaluate AURC, E-AURC, AUROC, Risk@80%, and answer availability for one arm."""
    items = [
        TrustworthyItem(
            problem_id=r["problem_id"],
            question_group_id=r["question_group_id"],
            condition=arm,
            has_answer=bool(r["has_answer"]),
            correct=bool(r["maj_correct"]),
            confidence=round(_confidence_for_arm(r, arm), 6),
            total_tokens=int(r["total_tokens"]),
        )
        for r in rows
    ]
    curve = compute_risk_coverage_curve(items, coverage_grid=(0.50, 0.70, 0.80, 0.90, 1.00))
    auroc = compute_auroc(
        [_confidence_for_arm(r, arm) for r in rows],
        [int(r["error"]) for r in rows],
    )
    n_ans = sum(1 for r in rows if r["has_answer"])
    n_corr = sum(1 for r in rows if r["has_answer"] and r["maj_correct"])
    return {
        "arm": arm,
        "n_total": len(rows),
        "answer_availability": round(n_ans / len(rows), 4) if rows else 0.0,
        "accuracy": round(n_corr / len(rows), 4) if rows else 0.0,
        "aurc": float(curve["aurc"]),
        "oracle_aurc": float(curve["oracle_aurc"]),
        "e_aurc": float(curve["e_aurc"]),
        "auroc": round(auroc, 4) if auroc is not None else None,
        "risk_at_80": curve["grid"].get("0.80", {}).get("selective_risk"),
    }


def paired_aurc_bootstrap(
    rows: list[dict[str, Any]],
    arm_new: str,
    arm_base: str,
    *,
    n_resamples: int = 2000,
    seed: int = 20261204,
) -> dict[str, float]:
    """Paired bootstrap CI for AURC(new) - AURC(base) and relative reduction %."""
    n = len(rows)
    if n == 0:
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "rel_reduction_pct": 0.0}
    obs_new = evaluate_estimator(rows, arm_new)["aurc"]
    obs_base = evaluate_estimator(rows, arm_base)["aurc"]
    obs_diff = obs_new - obs_base
    rel_pct = (obs_base - obs_new) / obs_base * 100.0 if obs_base > 0 else 0.0

    rng = random.Random(seed)
    diffs: list[float] = []
    # Fast discrete AURC helper over resampled indices
    errs_all = [0.0 if (r["has_answer"] and r["maj_correct"]) else 1.0 for r in rows]
    has_all = [bool(r["has_answer"]) for r in rows]
    c_new = [_confidence_for_arm(r, arm_new) for r in rows]
    c_base = [_confidence_for_arm(r, arm_base) for r in rows]

    def _fast_aurc(idxs: list[int], confs: list[float]) -> float:
        groups: dict[tuple[bool, float], list[float]] = defaultdict(list)
        for i in idxs:
            groups[(has_all[i], confs[i])].append(errs_all[i])
        cum = 0.0
        pos = 0
        risks_sum = 0.0
        for key in sorted(groups.keys(), reverse=True):
            grp = groups[key]
            m_err = sum(grp) / len(grp)
            for _ in grp:
                pos += 1
                cum += m_err
                risks_sum += cum / pos
        return risks_sum / len(idxs)

    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        diffs.append(_fast_aurc(idxs, c_new) - _fast_aurc(idxs, c_base))
    diffs.sort()
    return {
        "diff": round(obs_diff, 6),
        "ci_low": round(diffs[int(0.025 * n_resamples)], 6),
        "ci_high": round(diffs[int(0.975 * n_resamples)], 6),
        "rel_reduction_pct": round(rel_pct, 2),
    }


def logistic_lrt_incremental(
    rows: list[dict[str, Any]],
    *,
    include_cohort_dummies: bool = True,
) -> dict[str, Any]:
    """Test whether trunc_ratio adds significant error prediction controlling for consensus & difficulty."""
    # Evaluate on answered problems (where consensus confidence is active and non-trivial)
    sub = [r for r in rows if r["has_answer"]]
    if len(sub) < 20:
        return {"n": len(sub), "beta_trunc": 0.0, "lrt_stat": 0.0, "p_value": 1.0}

    y = np.array([float(r["error"]) for r in sub], dtype=float)
    diffs = [r["difficulty_num"] for r in sub if r["difficulty_num"] is not None]
    mean_diff = sum(diffs) / len(diffs) if diffs else 7.0

    # Base design matrix: [1, rho_valid, I(rho==1.0), difficulty_z, cohort_dummies...]
    cohorts = sorted({r["cohort"] for r in sub})
    cols_base: list[list[float]] = []
    for r in sub:
        rho = float(r["rho_valid"])
        d_val = float(r["difficulty_num"]) if r["difficulty_num"] is not None else mean_diff
        feat = [rho, 1.0 if rho >= 0.9999 else 0.0, d_val - mean_diff]
        if include_cohort_dummies and len(cohorts) > 1:
            for c_name in cohorts[1:]:
                feat.append(1.0 if r["cohort"] == c_name else 0.0)
        cols_base.append(feat)

    X_base = np.array(cols_base, dtype=float)
    t_col = np.array([[float(r["trunc_ratio"])] for r in sub], dtype=float)
    X_full = np.hstack([X_base, t_col])

    def _fit_mle(X: np.ndarray) -> tuple[float, np.ndarray]:
        Xd = np.column_stack([np.ones(len(y)), X])

        def nll_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            z = np.clip(Xd @ w, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            nll = -np.sum(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
            # Tiny ridge 1e-4 for numerical stability on collinear dummies
            nll += 0.5 * 1e-4 * float(np.sum(w[1:] ** 2))
            grad = Xd.T @ (p - y)
            grad[1:] += 1e-4 * w[1:]
            return float(nll), grad

        res = minimize(nll_and_grad, np.zeros(Xd.shape[1]), jac=True, method="BFGS")
        return float(-res.fun), res.x

    ll_0, _ = _fit_mle(X_base)
    ll_1, w_1 = _fit_mle(X_full)
    lrt = max(0.0, 2.0 * (ll_1 - ll_0))
    p_val = float(chi2.sf(lrt, df=1))
    beta_trunc = float(w_1[-1])
    beta_rho = float(w_1[1])
    return {
        "n": len(sub),
        "error_rate": round(float(np.mean(y)), 4),
        "beta_rho": round(beta_rho, 4),
        "beta_trunc": round(beta_trunc, 4),
        "lrt_stat": round(lrt, 4),
        "p_value": p_val,
    }


def simulate_budget_truncation(probs: list[CohortProblem], budget_cap: int) -> list[dict[str, Any]]:
    """Simulate censoring every route exceeding `budget_cap` tokens and recompute features."""
    sim_rows: list[dict[str, Any]] = []
    for prob in probs:
        censored_routes: list[RouteRecord] = []
        for r in prob.routes:
            if r.total_tokens > budget_cap:
                censored_routes.append(
                    RouteRecord(
                        route_id=r.route_id,
                        extracted_answer=None,
                        correct=False,
                        truncated_length=True,
                        no_answer=True,
                        censored=True,
                        total_tokens=min(r.total_tokens, budget_cap),
                        stop_reason="simulated_budget_cap",
                        call1_finish_reason="length",
                    )
                )
            else:
                censored_routes.append(r)
        sim_rows.append(compute_problem_features(prob, censored_routes))
    assign_oof_risc_scores(sim_rows)
    return sim_rows


def holm_bonferroni(p_values: list[tuple[str, float]]) -> dict[str, float]:
    """Adjust p-values using Holm-Bonferroni step-down procedure."""
    m = len(p_values)
    ordered = sorted(p_values, key=lambda x: x[1])
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(ordered):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[name] = running_max
    return adj


def run_ms1_offline(out_dir: Path) -> dict[str, Any]:
    """Execute complete MS1 offline analysis across all audited multi-sample cohorts."""
    ms1_dir = out_dir / "ms1"
    ms1_dir.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_cohorts()

    cohort_reports: dict[str, Any] = {}
    all_rows_pooled: list[dict[str, Any]] = []
    lrt_pvals: list[tuple[str, float]] = []

    for cname, probs in cohorts.items():
        rows = [compute_problem_features(p) for p in probs]
        assign_oof_risc_scores(rows)
        all_rows_pooled.extend(rows)

        # Cross-stratification table: trunc_bucket x consensus_bucket
        cross_tab: dict[str, dict[str, dict[str, Any]]] = {}
        for tb in ("0%", "(0,25%]", "(25,50%]", "(50,100%)", "100%"):
            cross_tab[tb] = {}
            for cb in ("100%", "[60%,100%)", "<60%", "no_answer"):
                cell = [r for r in rows if r["trunc_bucket"] == tb and r["consensus_bucket"] == cb]
                if cell:
                    err_n = sum(r["error"] for r in cell)
                    cross_tab[tb][cb] = {
                        "n": len(cell),
                        "errors": err_n,
                        "error_rate": round(err_n / len(cell), 4),
                    }

        # Marginal by trunc_bucket
        trunc_marginal: dict[str, dict[str, Any]] = {}
        for tb in ("0%", "(0,25%]", "(25,50%]", "(50,100%)", "100%"):
            cell = [r for r in rows if r["trunc_bucket"] == tb]
            if cell:
                err_n = sum(r["error"] for r in rows if r["trunc_bucket"] == tb)
                trunc_marginal[tb] = {
                    "n": len(cell),
                    "errors": err_n,
                    "error_rate": round(err_n / len(cell), 4),
                }

        est_metrics = {arm: evaluate_estimator(rows, arm) for arm in ESTIMATORS}
        best_base = "A" if est_metrics["A"]["aurc"] <= est_metrics["C"]["aurc"] else "C"
        boot_e_vs_a = paired_aurc_bootstrap(rows, "E", "A")
        boot_f_vs_a = paired_aurc_bootstrap(rows, "F", "A")
        boot_g_vs_c = paired_aurc_bootstrap(rows, "G", "C")
        boot_e_vs_best = paired_aurc_bootstrap(rows, "E", best_base)
        boot_g_vs_best = paired_aurc_bootstrap(rows, "G", best_base)

        lrt = logistic_lrt_incremental(rows, include_cohort_dummies=False)
        lrt_pvals.append((cname, lrt["p_value"]))

        # Budget simulation if cohort has real token usage
        has_tokens = sum(1 for r in rows if r["total_tokens"] > 0) >= 0.8 * len(rows)
        budget_sim: dict[str, Any] = {}
        if has_tokens:
            for cap in BUDGET_SIM_CAPS:
                srows = simulate_budget_truncation(probs, cap)
                budget_sim[str(cap)] = {
                    "trunc_route_rate": round(
                        sum(r["n_censored"] for r in srows) / max(1, sum(r["k_sampled"] for r in srows)), 4
                    ),
                    "estimators": {arm: evaluate_estimator(srows, arm) for arm in ("A", "C", "E", "F", "G")},
                }

        cohort_reports[cname] = {
            "model_family": probs[0].model_family,
            "dataset": probs[0].dataset,
            "n_problems": len(rows),
            "trunc_marginal": trunc_marginal,
            "cross_tab": cross_tab,
            "estimators": est_metrics,
            "best_fair_baseline": best_base,
            "bootstrap": {
                "E_vs_A": boot_e_vs_a,
                "F_vs_A": boot_f_vs_a,
                "G_vs_C": boot_g_vs_c,
                "E_vs_best": boot_e_vs_best,
                "G_vs_best": boot_g_vs_best,
            },
            "lrt_incremental": lrt,
            "budget_simulation": budget_sim,
        }

    holm_adj = holm_bonferroni(lrt_pvals)
    for cname, adj_p in holm_adj.items():
        cohort_reports[cname]["lrt_incremental"]["p_value_holm"] = round(adj_p, 6)

    pooled_lrt = logistic_lrt_incremental(all_rows_pooled, include_cohort_dummies=True)
    pooled_est = {arm: evaluate_estimator(all_rows_pooled, arm) for arm in ESTIMATORS}
    pooled_best = "A" if pooled_est["A"]["aurc"] <= pooled_est["C"]["aurc"] else "C"
    pooled_boot = {
        "E_vs_A": paired_aurc_bootstrap(all_rows_pooled, "E", "A"),
        "F_vs_A": paired_aurc_bootstrap(all_rows_pooled, "F", "A"),
        "G_vs_C": paired_aurc_bootstrap(all_rows_pooled, "G", "C"),
        "E_vs_best": paired_aurc_bootstrap(all_rows_pooled, "E", pooled_best),
        "G_vs_best": paired_aurc_bootstrap(all_rows_pooled, "G", pooled_best),
    }

    # Evaluate pre-registered MS1 Acceptance Criteria
    inc_sig = pooled_lrt["p_value"] < 0.05 and pooled_lrt["beta_trunc"] > 0.0
    families_improved: set[str] = set()
    cohorts_ge10pct: list[str] = []
    for cname, rep in cohort_reports.items():
        best_rel = max(
            rep["bootstrap"]["E_vs_best"]["rel_reduction_pct"],
            rep["bootstrap"]["G_vs_best"]["rel_reduction_pct"],
        )
        if best_rel > 0.0:
            families_improved.add(rep["model_family"])
        if best_rel >= 10.0:
            cohorts_ge10pct.append(cname)

    pooled_rel_best = max(
        pooled_boot["E_vs_best"]["rel_reduction_pct"],
        pooled_boot["G_vs_best"]["rel_reduction_pct"],
    )
    if inc_sig and len(families_improved) >= 2 and (pooled_rel_best >= 10.0 or len(cohorts_ge10pct) >= 2):
        verdict = "GO"
    elif inc_sig and len(families_improved) >= 2 and pooled_rel_best > 0.0:
        verdict = "NO-GO (Statistically significant incremental signal, but <10% practical AURC reduction)"
    elif not inc_sig and pooled_rel_best <= 0.0:
        verdict = "NO-GO (No incremental predictive value and no AURC gain)"
    else:
        verdict = "INCONCLUSIVE / NO-GO (Below >=10% practical AURC reduction gate)"

    summary = {
        "verdict": verdict,
        "criteria_check": {
            "incremental_lrt_pooled_sig": inc_sig,
            "pooled_lrt": pooled_lrt,
            "pooled_best_rel_aurc_reduction_pct": pooled_rel_best,
            "cohorts_ge_10pct_reduction": cohorts_ge10pct,
            "families_with_positive_gain": sorted(families_improved),
            "extra_llm_calls": 0,
        },
        "pooled_estimators": pooled_est,
        "pooled_bootstrap": pooled_boot,
        "cohorts": cohort_reports,
    }
    (ms1_dir / "ms1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Render MS1_REPORT.md
    lines = [
        "# MS1 Offline Report: Censored Consensus (预算截断诱导的共识失真)",
        "",
        f"## Verdict: **{verdict}**",
        "",
        "### Acceptance Checklist",
        f"- [x/ ] Incremental value (pooled LRT `beta_trunc={pooled_lrt['beta_trunc']:+.4f}`, "
        f"`LRT={pooled_lrt['lrt_stat']:.2f}`, `p={pooled_lrt['p_value']:.2e}`): **`{inc_sig}`**",
        f"- [x/ ] >=10% relative AURC reduction over strongest fair baseline (`{pooled_best}`): "
        f"Pooled max reduction = **`{pooled_rel_best:+.2f}%`**, cohorts >=10% = `{cohorts_ge10pct}`",
        f"- [x/ ] Consistent improvement across >=2 model families: `{sorted(families_improved)}`",
        "- [x] Extra LLM calls: **`0`**",
        "- Note on Arm B (`CISC`): verbalized confidence was absent in all offline archived cohorts (`N/A`); Arm C (`RISC`) uses exact OOF 5-fold group-CV logistic regression on `{majority_ratio, margin, entropy, num_unique}`.",
        "",
        "## Pooled Summary Across All Cohorts (`N={}`)".format(len(all_rows_pooled)),
        "",
        "| Arm | Description | AURC (↓) | E-AURC (↓) | AUROC (↑) | Risk@80% (↓) | Ans Avail |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    arm_desc = {
        "A": "SC Agreement (`c1/k_valid`)",
        "C": "RISC Agreement Proxy (OOF)",
        "D": "Truncation Ratio Only (`1 - trunc`)",
        "E": "All-Attempts Support (`c1/k_sampled`)",
        "F": "Worst-Case Robust Margin",
        "G": "RISC + Truncation Features (OOF)",
    }
    for arm in ESTIMATORS:
        m = pooled_est[arm]
        r80 = f"{m['risk_at_80']:.4f}" if m["risk_at_80"] is not None else "N/A"
        auc = f"{m['auroc']:.4f}" if m["auroc"] is not None else "N/A"
        lines.append(
            f"| `{arm}` | {arm_desc[arm]} | {m['aurc']:.4f} | {m['e_aurc']:.4f} | {auc} | {r80} | {100*m['answer_availability']:.1f}% |"
        )
    lines.append("")
    for pair_lbl, bkey in (("E vs A", "E_vs_A"), ("F vs A", "F_vs_A"), ("G vs C", "G_vs_C"), ("G vs Best", "G_vs_best")):
        b = pooled_boot[bkey]
        lines.append(
            f"- Pooled `{pair_lbl}`: ΔAURC=`{b['diff']:+.6f}` (95% CI `[{b['ci_low']:+.6f}, {b['ci_high']:+.6f}]`), "
            f"rel reduction = **`{b['rel_reduction_pct']:+.2f}%`**"
        )
    lines.append("")

    lines.append("## Per-Cohort Risk Estimator Comparison & Incremental LRT")
    lines.append("")
    lines.append("| Cohort (Model · N) | AURC A | AURC C | AURC D | AURC E | AURC F | AURC G | Best Δ% (G or E) | LRT β_trunc | Holm p |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cname, rep in cohort_reports.items():
        e = rep["estimators"]
        best_rel = max(
            rep["bootstrap"]["E_vs_best"]["rel_reduction_pct"],
            rep["bootstrap"]["G_vs_best"]["rel_reduction_pct"],
        )
        lrt = rep["lrt_incremental"]
        lines.append(
            f"| `{cname}` ({rep['model_family']} · {rep['n_problems']}) | "
            f"{e['A']['aurc']:.4f} | {e['C']['aurc']:.4f} | {e['D']['aurc']:.4f} | "
            f"{e['E']['aurc']:.4f} | {e['F']['aurc']:.4f} | {e['G']['aurc']:.4f} | "
            f"**{best_rel:+.2f}%** | {lrt['beta_trunc']:+.3f} | {lrt['p_value_holm']:.4g} |"
        )
    lines.append("")

    lines.append("## Cross-Stratification (Truncation × Consensus Error Rate)")
    lines.append("")
    for cname, rep in cohort_reports.items():
        lines.append(f"### `{cname}` ({rep['model_family']})")
        lines.append("| Truncation \\ Consensus | `100%` | `[60%,100%)` | `<60%` | `no_answer` | Marginal |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for tb in ("0%", "(0,25%]", "(25,50%]", "(50,100%)", "100%"):
            if tb not in rep["trunc_marginal"]:
                continue
            cells = []
            for cb in ("100%", "[60%,100%)", "<60%", "no_answer"):
                c = rep["cross_tab"][tb].get(cb)
                cells.append(f"{c['errors']}/{c['n']} ({100*c['error_rate']:.0f}%)" if c else "—")
            mg = rep["trunc_marginal"][tb]
            cells.append(f"**{mg['errors']}/{mg['n']} ({100*mg['error_rate']:.0f}%)**")
            lines.append(f"| `{tb}` | " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("## Simulated Budget Truncation (`8k / 12k / 16k / 24k / 32k`)")
    lines.append("")
    for cname, rep in cohort_reports.items():
        bs = rep.get("budget_simulation") or {}
        if not bs:
            continue
        lines.append(f"### `{cname}`")
        lines.append("| Budget Cap | Censored Routes | Acc | Ans Avail | AURC A | AURC C | AURC E | AURC F | AURC G |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for cap_s, data in bs.items():
            es = data["estimators"]
            lines.append(
                f"| `{cap_s}` | {100*data['trunc_route_rate']:.1f}% | {100*es['A']['accuracy']:.1f}% | "
                f"{100*es['A']['answer_availability']:.1f}% | {es['A']['aurc']:.4f} | {es['C']['aurc']:.4f} | "
                f"{es['E']['aurc']:.4f} | {es['F']['aurc']:.4f} | {es['G']['aurc']:.4f} |"
            )
        lines.append("")

    (ms1_dir / "MS1_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
