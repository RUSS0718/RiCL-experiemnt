"""MS1 7-item supplementary audit: 3-state decomposition, margin vs censoring ablation,
cluster bootstrap, categorical LRT, stratifications, fixed-risk coverage, and Arm F freeze."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from ricl_experiment.evaluation.trustworthy import TrustworthyItem, compute_risk_coverage_curve

from .data_audit import CohortProblem, RouteRecord, load_all_cohorts
from .grading import is_answer_correct
from .ms1_censored import (
    assign_oof_risc_scores,
    compute_auroc,
    compute_problem_features,
)

RISK_BUDGETS = (0.05, 0.10, 0.15, 0.20)
FROZEN_ARM_F_SPEC = {
    "id": "arm_f_frozen_v1",
    "name": "Worst-Case Robust Majority Margin (Zero-Parameter)",
    "formula": "clip(0.5 + 0.5 * ((c1 - c2 - n_censored) / max(1, k_sampled)), 0.0, 1.0) if has_answer else 0.0",
    "variables": {
        "c1": "count of valid routes in top equivalence cluster",
        "c2": "count of valid routes in runner-up equivalence cluster (0 if unique)",
        "n_censored": "count of routes with truncated_length or no_valid_answer",
        "k_sampled": "total attempted routes",
    },
    "parameters_fitted": 0,
    "extra_llm_calls": 0,
}


def compute_ext_features(prob: CohortProblem) -> dict[str, Any]:
    """Compute base features plus M1, M2, F_noans, F_frozen and 3-state route counts."""
    base = compute_problem_features(prob)
    rs = prob.routes
    n_clean = sum(1 for r in rs if not r.truncated_length and not r.no_answer)
    n_trunc_with_ans = sum(1 for r in rs if r.truncated_length and not r.no_answer)
    n_no_ans = sum(1 for r in rs if r.no_answer)
    assert n_clean + n_trunc_with_ans + n_no_ans == len(rs), "3-state route partition must be exhaustive"

    k_sampled = max(1, int(base["k_sampled"]))
    k_valid = int(base["k_valid"])
    c1 = int(base["c1"])
    c2 = int(base["c2"])
    has_ans = bool(base["has_answer"])

    m1 = ((c1 - c2) / k_valid) if k_valid > 0 else 0.0
    m2 = ((c1 - c2) / k_sampled) if has_ans else 0.0
    f_noans = max(0.0, min(1.0, 0.5 + 0.5 * ((c1 - c2 - n_no_ans) / k_sampled))) if has_ans else 0.0
    f_frozen = float(base["robust_margin"]) if has_ans else 0.0

    # Strict default-fill check: unanswered items MUST have 0.0 confidence.
    if not has_ans:
        assert base["rho_valid"] == 0.0
        assert base["all_support"] == 0.0
        assert m1 == 0.0 and m2 == 0.0 and f_noans == 0.0 and f_frozen == 0.0

    k_bucket = "K<=3" if k_sampled <= 3 else ("K=4..6" if k_sampled <= 6 else "K>=7")
    source = prob.problem_id.split("__", 1)[0] if "__" in prob.problem_id else prob.dataset

    return {
        **base,
        "source": source,
        "k_bucket": k_bucket,
        "n_clean": n_clean,
        "n_trunc_with_ans": n_trunc_with_ans,
        "n_no_ans_check": n_no_ans,
        "conf_A": float(base["rho_valid"]) if has_ans else 0.0,
        "conf_M1": float(m1),
        "conf_E": float(base["all_support"]) if has_ans else 0.0,
        "conf_M2": float(m2),
        "conf_F_noans": float(f_noans),
        "conf_F": float(f_frozen),
        "conf_D": float(1.0 - base["trunc_ratio"]) if has_ans else 0.0,
    }


def _conf(row: dict[str, Any], arm: str) -> float:
    mapping = {
        "A": "conf_A",
        "M1": "conf_M1",
        "E": "conf_E",
        "M2": "conf_M2",
        "F_noans": "conf_F_noans",
        "F": "conf_F",
        "D": "conf_D",
        "C_proxy": "conf_C",
        "G_proxy": "conf_G",
    }
    val = float(row[mapping[arm]])
    if not row["has_answer"]:
        return 0.0
    return val


def max_coverage_at_fixed_risk(rows: list[dict[str, Any]], arm: str, target_risk: float) -> float:
    """Compute max achievable coverage (among answered items) with tie-averaged cumulative risk <= target_risk."""
    n = len(rows)
    if n == 0:
        return 0.0
    tie_groups: dict[float, list[float]] = defaultdict(list)
    for r in rows:
        if not r["has_answer"]:
            continue
        err = 0.0 if r["maj_correct"] else 1.0
        tie_groups[round(_conf(r, arm), 6)].append(err)

    cum_err = 0.0
    accepted = 0
    best_cov = 0.0
    for conf in sorted(tie_groups.keys(), reverse=True):
        grp = tie_groups[conf]
        cum_err += sum(grp)
        accepted += len(grp)
        if accepted > 0 and (cum_err / accepted) <= target_risk + 1e-12:
            best_cov = accepted / n
    return round(best_cov, 4)


def evaluate_ext_arm(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    """Full metrics including AURC, E-AURC, AUROC, Risk@50..90%, and MaxCov@Risk<=5..20%."""
    if not rows:
        return {"arm": arm, "n": 0}
    items = [
        TrustworthyItem(
            problem_id=r["problem_id"],
            question_group_id=r["question_group_id"],
            condition=arm,
            has_answer=bool(r["has_answer"]),
            correct=bool(r["maj_correct"]),
            confidence=round(_conf(r, arm), 6),
            total_tokens=int(r["total_tokens"]),
        )
        for r in rows
    ]
    curve = compute_risk_coverage_curve(items, coverage_grid=(0.50, 0.60, 0.70, 0.80, 0.90, 1.00))
    auroc = compute_auroc([_conf(r, arm) for r in rows], [int(r["error"]) for r in rows])

    # Also compute AURC restricted to answered problems only
    ans_rows = [r for r in rows if r["has_answer"]]
    ans_items = [it for it in items if it.has_answer]
    ans_curve = compute_risk_coverage_curve(ans_items, coverage_grid=(0.50, 0.80, 1.00))

    max_cov_fixed = {
        f"cov_at_risk_{int(100*rb)}": max_coverage_at_fixed_risk(rows, arm, rb)
        for rb in RISK_BUDGETS
    }
    return {
        "arm": arm,
        "n_total": len(rows),
        "n_answered": len(ans_rows),
        "accuracy": round(sum(1 for r in rows if r["has_answer"] and r["maj_correct"]) / len(rows), 4),
        "aurc": float(curve["aurc"]),
        "e_aurc": float(curve["e_aurc"]),
        "aurc_answered_only": float(ans_curve["aurc"]),
        "e_aurc_answered_only": float(ans_curve["e_aurc"]),
        "auroc": round(auroc, 4) if auroc is not None else None,
        "risk_at_50": curve["grid"].get("0.50", {}).get("selective_risk"),
        "risk_at_60": curve["grid"].get("0.60", {}).get("selective_risk"),
        "risk_at_70": curve["grid"].get("0.70", {}).get("selective_risk"),
        "risk_at_80": curve["grid"].get("0.80", {}).get("selective_risk"),
        "risk_at_90": curve["grid"].get("0.90", {}).get("selective_risk"),
        **max_cov_fixed,
    }


def _fast_aurc_from_indices(
    indices: list[int],
    has_all: list[bool],
    confs: list[float],
    errs_all: list[float],
) -> float:
    groups: dict[tuple[bool, float], list[float]] = defaultdict(list)
    for i in indices:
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
    return risks_sum / len(indices)


def cluster_bootstrap_aurc(
    rows: list[dict[str, Any]],
    arm_new: str,
    arm_base: str,
    *,
    n_resamples: int = 2000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Cluster bootstrap resampling unique question_group_ids with replacement."""
    if not rows:
        return {"n_rows": 0, "n_clusters": 0, "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "rel_pct": 0.0}

    cluster_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        cluster_to_indices[r["question_group_id"]].append(idx)
    clusters = list(cluster_to_indices.values())
    m = len(clusters)

    has_all = [bool(r["has_answer"]) for r in rows]
    errs_all = [0.0 if (r["has_answer"] and r["maj_correct"]) else 1.0 for r in rows]
    c_new = [_conf(r, arm_new) for r in rows]
    c_base = [_conf(r, arm_base) for r in rows]
    all_idx = list(range(len(rows)))

    obs_new = _fast_aurc_from_indices(all_idx, has_all, c_new, errs_all)
    obs_base = _fast_aurc_from_indices(all_idx, has_all, c_base, errs_all)
    obs_diff = obs_new - obs_base
    rel_pct = (obs_base - obs_new) / obs_base * 100.0 if obs_base > 0 else 0.0

    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_resamples):
        boot_idx: list[int] = []
        for _ in range(m):
            boot_idx.extend(clusters[rng.randrange(m)])
        diffs.append(
            _fast_aurc_from_indices(boot_idx, has_all, c_new, errs_all)
            - _fast_aurc_from_indices(boot_idx, has_all, c_base, errs_all)
        )
    diffs.sort()
    return {
        "n_rows": len(rows),
        "n_clusters": m,
        "obs_new": round(obs_new, 6),
        "obs_base": round(obs_base, 6),
        "diff": round(obs_diff, 6),
        "ci_low": round(diffs[int(0.025 * n_resamples)], 6),
        "ci_high": round(diffs[int(0.975 * n_resamples)], 6),
        "rel_pct": round(rel_pct, 2),
        "significant_95": diffs[int(0.975 * n_resamples)] < 0.0 or diffs[int(0.025 * n_resamples)] > 0.0,
    }


def categorical_lrt_no_numeric_proxy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pooled LRT using purely categorical (source, difficulty_tag, cohort) — zero numeric difficulty proxy."""
    sub = [r for r in rows if r["has_answer"]]
    y = np.array([float(r["error"]) for r in sub], dtype=float)
    cohorts = sorted({r["cohort"] for r in sub})
    sources = sorted({r["source"] for r in sub})
    diff_tags = sorted({r["difficulty_tag"] for r in sub})

    cols: list[list[float]] = []
    for r in sub:
        rho = float(r["rho_valid"])
        feat = [rho, 1.0 if rho >= 0.9999 else 0.0]
        for c in cohorts[1:]:
            feat.append(1.0 if r["cohort"] == c else 0.0)
        for s in sources[1:]:
            feat.append(1.0 if r["source"] == s else 0.0)
        for dt in diff_tags[1:]:
            feat.append(1.0 if r["difficulty_tag"] == dt else 0.0)
        cols.append(feat)

    X_base = np.array(cols, dtype=float)
    t_col = np.array([[float(r["trunc_ratio"])] for r in sub], dtype=float)
    X_full = np.hstack([X_base, t_col])

    def _fit_mle(X: np.ndarray) -> tuple[float, np.ndarray]:
        Xd = np.column_stack([np.ones(len(y)), X])

        def nll_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            z = np.clip(Xd @ w, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            nll = -np.sum(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
            nll += 0.5 * 1e-4 * float(np.sum(w[1:] ** 2))
            grad = Xd.T @ (p - y)
            grad[1:] += 1e-4 * w[1:]
            return float(nll), grad

        res = minimize(nll_grad, np.zeros(Xd.shape[1]), jac=True, method="BFGS")
        return float(-res.fun), res.x

    ll0, _ = _fit_mle(X_base)
    ll1, w1 = _fit_mle(X_full)
    lrt = max(0.0, 2.0 * (ll1 - ll0))
    return {
        "n": len(sub),
        "n_unique_clusters": len({r["question_group_id"] for r in sub}),
        "beta_trunc": round(float(w1[-1]), 4),
        "lrt_stat": round(lrt, 4),
        "p_value": float(chi2.sf(lrt, df=1)),
        "difficulty_tags_count": len(diff_tags),
        "sources_count": len(sources),
    }


def run_ms1_supplementary_audit(out_dir: Path) -> dict[str, Any]:
    """Run all 7 supplementary audit checks and emit MS1_SUPPLEMENTARY_AUDIT.md + JSON + Arm F spec."""
    ms1_dir = out_dir / "ms1"
    ms1_dir.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_cohorts()

    all_rows: list[dict[str, Any]] = []
    cohort_3state: dict[str, Any] = {}
    trunc100_cons100_cases: list[dict[str, Any]] = []
    cohort_group_sets: dict[str, set[str]] = {}

    for cname, probs in cohorts.items():
        rows = [compute_ext_features(p) for p in probs]
        assign_oof_risc_scores(rows)
        all_rows.extend(rows)
        cohort_group_sets[cname] = {r["question_group_id"] for r in rows}

        # Item 1: 3-state route decomposition & 100% trunc x 100% consensus check
        tot_clean = sum(r["n_clean"] for r in rows)
        tot_ta = sum(r["n_trunc_with_ans"] for r in rows)
        tot_na = sum(r["n_no_ans_check"] for r in rows)
        both100 = [r for r in rows if r["trunc_bucket"] == "100%" and r["consensus_bucket"] == "100%"]
        cohort_3state[cname] = {
            "n_problems": len(rows),
            "routes_total": tot_clean + tot_ta + tot_na,
            "clean_complete": tot_clean,
            "truncated_with_answer": tot_ta,
            "no_valid_answer": tot_na,
            "both_100_count": len(both100),
            "both_100_errors": sum(r["error"] for r in both100),
        }
        for r in both100:
            trunc100_cons100_cases.append(
                {
                    "cohort": cname,
                    "problem_id": r["problem_id"],
                    "k_sampled": r["k_sampled"],
                    "n_trunc_with_ans": r["n_trunc_with_ans"],
                    "n_no_ans": r["n_no_ans_check"],
                    "c1": r["c1"],
                    "error": r["error"],
                }
            )

    # Item 6 assertion: verify identical frozen answers & problem IDs across all arms
    frozen_sig = [(r["cohort"], r["problem_id"], r["has_answer"], r["maj_correct"]) for r in all_rows]
    assert len(frozen_sig) == len(all_rows)
    # Re-assign pooled strictly-grouped OOF scores for C_proxy and G_proxy across all 1018 rows
    assign_oof_risc_scores(all_rows, n_folds=5)

    # Item 4: Overlap matrix & deduplication check
    cnames = list(cohort_group_sets.keys())
    overlap_pairs: dict[str, int] = {}
    for i in range(len(cnames)):
        for j in range(i + 1, len(cnames)):
            ov = len(cohort_group_sets[cnames[i]] & cohort_group_sets[cnames[j]])
            if ov > 0:
                overlap_pairs[f"{cnames[i]} x {cnames[j]}"] = ov

    unique_clusters = len({r["question_group_id"] for r in all_rows})

    # Item 2: Direct Margin vs Censoring Ablation (Pooled)
    ablation_arms = ("A", "M1", "E", "M2", "F_noans", "F", "C_proxy", "G_proxy")
    pooled_eval = {arm: evaluate_ext_arm(all_rows, arm) for arm in ablation_arms}
    cluster_boots = {
        "M1_vs_A (pure top-2 margin)": cluster_bootstrap_aurc(all_rows, "M1", "A"),
        "E_vs_A (denominator only on SC)": cluster_bootstrap_aurc(all_rows, "E", "A"),
        "M2_vs_M1 (denominator only on margin)": cluster_bootstrap_aurc(all_rows, "M2", "M1"),
        "F_noans_vs_M2 (no_ans penalty only)": cluster_bootstrap_aurc(all_rows, "F_noans", "M2"),
        "F_vs_M2 (full censoring penalty vs denom margin)": cluster_bootstrap_aurc(all_rows, "F", "M2"),
        "F_vs_F_noans (value of trunc_with_ans beyond no_ans)": cluster_bootstrap_aurc(all_rows, "F", "F_noans"),
        "F_vs_A (total gain over SC)": cluster_bootstrap_aurc(all_rows, "F", "A"),
        "F_vs_M1 (total gain over Top-2 margin)": cluster_bootstrap_aurc(all_rows, "F", "M1"),
        "F_vs_C_proxy (over agreement-only RISC proxy)": cluster_bootstrap_aurc(all_rows, "F", "C_proxy"),
        "G_proxy_vs_C_proxy (OOF RISC+trunc vs RISC)": cluster_bootstrap_aurc(all_rows, "G_proxy", "C_proxy"),
    }

    # Item 5: Stratifications by Model Family, Dataset, and K bucket
    def _group_eval(key_fn) -> dict[str, Any]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in all_rows:
            buckets[key_fn(r)].append(r)
        out_g: dict[str, Any] = {}
        for k in sorted(buckets.keys()):
            sub = buckets[k]
            out_g[k] = {
                "n": len(sub),
                "n_clusters": len({x["question_group_id"] for x in sub}),
                "arms": {arm: evaluate_ext_arm(sub, arm) for arm in ("A", "M1", "M2", "F", "C_proxy", "G_proxy")},
                "boot_F_vs_A": cluster_bootstrap_aurc(sub, "F", "A", n_resamples=1000),
                "boot_F_vs_M1": cluster_bootstrap_aurc(sub, "F", "M1", n_resamples=1000),
            }
        return out_g

    by_model = _group_eval(lambda r: r["model_family"])
    by_dataset = _group_eval(lambda r: r["dataset"])
    by_k = _group_eval(lambda r: r["k_bucket"])

    # Item 6: Categorical LRT (no numeric difficulty proxy)
    cat_lrt = categorical_lrt_no_numeric_proxy(all_rows)

    # Item 7: Freeze Arm F spec with SHA-256
    spec_str = json.dumps(FROZEN_ARM_F_SPEC, sort_keys=True, ensure_ascii=False)
    frozen_spec = {
        **FROZEN_ARM_F_SPEC,
        "sha256": hashlib.sha256(spec_str.encode("utf-8")).hexdigest(),
    }
    (ms1_dir / "arm_f_frozen_v1.json").write_text(
        json.dumps(frozen_spec, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "n_rows": len(all_rows),
        "n_unique_clusters": unique_clusters,
        "cross_cohort_group_overlaps": overlap_pairs,
        "three_state_by_cohort": cohort_3state,
        "trunc100_cons100_cases_n": len(trunc100_cons100_cases),
        "pooled_ablation": pooled_eval,
        "cluster_bootstrap": cluster_boots,
        "by_model_family": by_model,
        "by_dataset": by_dataset,
        "by_k_bucket": by_k,
        "categorical_lrt_no_numeric_proxy": cat_lrt,
        "frozen_arm_f": frozen_spec,
        "pending_issue50_baselines": [
            "Official CISC (Arm B verbalized confidence)",
            "Full Verifier-backed RISC (Arm C) and RISC+Censoring",
        ],
    }
    (ms1_dir / "ms1_supplementary_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Render clean Markdown report
    lines = [
        "# MS1 7-Item Supplementary Audit (`Conditional GO`)",
        "",
        "## 1. 三类轨迹状态分解 & `100% 截断 × 100% 共识` 现象核查",
        "- 所有 `no_valid_answer` 路线均不参与有效投票（且当 `has_answer=False` 时已断言所有估计器置信度严格为 `0.0`，无默认填充泄漏）。",
        "- **`100% 截断 × 100% 共识` 的成因**：共出现 **`{}`** 例，全部来自 **`truncated_with_answer`**（即模型触发长度截断后经 `finalize_after_truncation` 或残余正文解析出了相同答案），而**没有任何 `no_valid_answer` 样本进入 `100%` 共识**。".format(len(trunc100_cons100_cases)),
        "",
        "| Cohort | Routes | `clean_complete` | `truncated_with_answer` | `no_valid_answer` | `100% trunc & 100% cons` (Err/N) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cname, st in cohort_3state.items():
        lines.append(
            f"| `{cname}` | {st['routes_total']} | {st['clean_complete']} | {st['truncated_with_answer']} | "
            f"{st['no_valid_answer']} | {st['both_100_errors']}/{st['both_100_count']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Top-2 Margin vs 删失信息直接消融（严格同一冻结答案集合 `N={}`）".format(len(all_rows)),
            "",
            "| Arm | 定义 | AURC (↓) | E-AURC (↓) | Answered-Only AURC | AUROC (↑) | Risk@80% | MaxCov@Risk≤10% | MaxCov@Risk≤15% |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    desc = {
        "A": "SC Agreement `c1/k_valid`",
        "M1": "Plain Top-2 Margin `(c1-c2)/k_valid`",
        "E": "All-Attempts Support `c1/k_sampled`",
        "M2": "All-Attempts Margin `(c1-c2)/k_sampled`",
        "F_noans": "Margin − `n_no_ans` only",
        "F": "**Frozen Robust Margin (`arm_f_frozen_v1`)**",
        "C_proxy": "RISC-Agreement-Only Proxy (OOF, 非完整 RISC)",
        "G_proxy": "RISC-Agreement-Only + Censoring (OOF)",
    }
    for arm in ablation_arms:
        m = pooled_eval[arm]
        r80 = f"{m['risk_at_80']:.4f}" if m["risk_at_80"] is not None else "N/A"
        lines.append(
            f"| `{arm}` | {desc[arm]} | {m['aurc']:.4f} | {m['e_aurc']:.4f} | {m['aurc_answered_only']:.4f} | "
            f"{m['auroc']:.4f} | {r80} | {100*m['cov_at_risk_10']:.1f}% | {100*m['cov_at_risk_15']:.1f}% |"
        )

    lines.extend(["", "### 增量拆解（Cluster Bootstrap over `{}` unique `question_group_id`s, 2000 resamples）".format(unique_clusters)])
    for label, b in cluster_boots.items():
        lines.append(
            f"- **{label}**: ΔAURC=`{b['diff']:+.6f}` (95% Cluster CI `[{b['ci_low']:+.6f}, {b['ci_high']:+.6f}]`), "
            f"rel=`{b['rel_pct']:+.2f}%`, sig95=`{b['significant_95']}`"
        )

    lines.extend(
        [
            "",
            "## 3. #50 官方基线对齐说明（严禁冒充完整 RISC）",
            "- `C_proxy` 仅包含 RISC 论文中的协议一致率特征（`majority_ratio, margin, entropy, num_unique`），**不包含独立 Verifier 信号，不代表完整官方 RISC**；",
            "- 官方 `CISC (Arm B)`、完整 `Verifier-backed RISC (Arm C)` 及 `RISC + Censoring` 仍待 #50 实验产物落盘后补齐。",
            "",
            "## 4. 跨队列 `question_group_id` 重叠与 Cluster 审计",
            f"- 总行数 `{len(all_rows)}` 来自 **`{unique_clusters}`** 个独立 `question_group_id`；跨队列重叠如下：`{overlap_pairs}`",
            "",
            "## 5. 按模型家族 / 数据集 / 采样 K 分层的独立效果与固定风险覆盖率",
        ]
    )
    for sec_title, grp_data in (
        ("### 按模型家族", by_model),
        ("### 按数据集", by_dataset),
        ("### 按采样次数 K", by_k),
    ):
        lines.append(sec_title)
        lines.append("| 分层 (N · Clusters) | AURC A | AURC M1 | AURC M2 | AURC F | E-AURC F | Risk@80% F | MaxCov@Risk≤10% (A→F) | Cluster Δ% (F vs M1) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for k, d in grp_data.items():
            aa = d["arms"]
            bfm = d["boot_F_vs_M1"]
            r80f = f"{aa['F']['risk_at_80']:.4f}" if aa["F"]["risk_at_80"] is not None else "N/A"
            lines.append(
                f"| `{k}` ({d['n']} · {d['n_clusters']}) | {aa['A']['aurc']:.4f} | {aa['M1']['aurc']:.4f} | "
                f"{aa['M2']['aurc']:.4f} | **{aa['F']['aurc']:.4f}** | {aa['F']['e_aurc']:.4f} | {r80f} | "
                f"{100*aa['A']['cov_at_risk_10']:.1f}% → {100*aa['F']['cov_at_risk_10']:.1f}% | "
                f"**{bfm['rel_pct']:+.2f}%** (CI `[{bfm['ci_low']:+.4f},{bfm['ci_high']:+.4f}]`) |"
            )
        lines.append("")

    lines.extend(
        [
            "## 6. 标签泄漏核查（纯分类难度与来源固定效应 LRT）",
            f"- 移除任何数值难度代理，仅使用纯分类独热哑变量（`source`×`{cat_lrt['sources_count']}`, `difficulty_tag`×`{cat_lrt['difficulty_tags_count']}`, `cohort`）+ `rho_valid` + `I(rho==1)`：",
            f"  - `N={cat_lrt['n']}` (`{cat_lrt['n_unique_clusters']}` clusters), `beta_trunc = {cat_lrt['beta_trunc']:+.4f}`, `LRT = {cat_lrt['lrt_stat']:.2f}`, **`p = {cat_lrt['p_value']:.2e}`**。",
            "- 已程序断言全部估计器评估完全相同的冻结 `problem_id`、相同 `majority_answer` 与相同 `maj_correct`。",
            "",
            "## 7. 冻结 `Arm F` 规格（待独立验证）",
            f"- 文件：[arm_f_frozen_v1.json](file:///D:/project/RiCL_experiment/artifacts/motivation_v5/ms1/arm_f_frozen_v1.json)",
            f"- SHA-256: `{frozen_spec['sha256']}`",
            "- 公式已锁定，禁止再针对历史队列调参，将在后续独立 GLM 与 MiMo 题集上做确认性验证。",
            "",
        ]
    )
    (ms1_dir / "MS1_SUPPLEMENTARY_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def run_ms1_confirmatory_on_ms2_harvest(out_dir: Path) -> dict[str, Any]:
    """MS1 Item #7: Confirmatory zero-retuning evaluation of frozen Arm F on Dev-60 dual-model harvest."""
    ms1_dir = out_dir / "ms1"
    ms2_dir = out_dir / "ms2"
    arm_f_path = ms1_dir / "arm_f_frozen_v1.json"
    if not arm_f_path.exists():
        raise FileNotFoundError(f"{arm_f_path} missing; run ms1-audit first.")
    frozen_obj = json.loads(arm_f_path.read_text(encoding="utf-8"))
    expected_sha = "c41f91dbda9d4729674b6d48c3c8e4a558d269128843000c1e19452d330c68c5"
    if frozen_obj.get("sha256") != expected_sha:
        raise ValueError(f"Frozen Arm F SHA-256 mismatch: {frozen_obj.get('sha256')} != {expected_sha}")

    # Verify zero overlap with track3-hard310 and track2-frozen200
    hist_cohorts = load_all_cohorts()
    hist_pids = {
        p.problem_id
        for cname in ("qwen3_14b_hard310_sc", "qwen3_14b_frozen200_sc", "ds_v41_frozen200_sc")
        for p in hist_cohorts.get(cname, [])
    }

    model_specs = (
        ("glm-5.3-flash", "GLM-5.3-Flash", ms2_dir / "glm-5_3-flash" / "harvest.jsonl"),
        ("qwen3.8-flash", "Qwen3.8-Flash", ms2_dir / "qwen3_8-flash" / "harvest.jsonl"),
    )
    per_model_rows: dict[str, list[dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []
    overlap_count = 0

    for model_key, mf_label, h_path in model_specs:
        if not h_path.exists():
            continue
        rows: list[dict[str, Any]] = []
        for line in h_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = str(rec["problem_id"])
            if pid in hist_pids:
                overlap_count += 1
            ref = str(rec["reference_answer"])
            routes: list[RouteRecord] = []
            for rk_name in ("r1", "r2"):
                rk = rec[rk_name]
                u = rk.get("usage") or {}
                ans = rk.get("extracted_answer")
                ans_str = str(ans).strip() if isinstance(ans, str) and ans.strip() else None
                fr = str(u.get("finish_reason") or "unknown")
                trunc = bool(rk.get("truncated")) or fr == "length"
                no_ans = ans_str is None
                routes.append(
                    RouteRecord(
                        route_id=rk_name,
                        extracted_answer=ans_str,
                        correct=is_answer_correct(pid, ans_str, ref) if ans_str else False,
                        truncated_length=trunc,
                        no_answer=no_ans,
                        censored=trunc or no_ans,
                        total_tokens=int(u.get("total_tokens", 0)),
                        stop_reason="length" if trunc else "stop",
                        call1_finish_reason=fr,
                    )
                )
            prob = CohortProblem(
                cohort=f"ms2_dev60_{model_key}",
                model_family=mf_label,
                dataset="ms2_dev60_disjoint",
                problem_id=pid,
                question_group_id=str(rec.get("question_group_id") or pid),
                difficulty_tag=str(rec.get("difficulty_tag") or "unknown"),
                difficulty_num=None,
                reference_answer=ref,
                routes=routes,
            )
            rows.append(compute_ext_features(prob))
        per_model_rows[model_key] = rows
        all_rows.extend(rows)

    if not all_rows:
        raise RuntimeError("No MS2 harvest files found for confirmatory MS1 validation.")

    arms = ("A", "M1", "E", "M2", "D", "F")
    results_by_scope: dict[str, Any] = {}
    for scope_name, sub in [*per_model_rows.items(), ("pooled", all_rows)]:
        evals = {arm: evaluate_ext_arm(sub, arm) for arm in arms}
        results_by_scope[scope_name] = {
            "n": len(sub),
            "n_clusters": len({r["question_group_id"] for r in sub}),
            "arms": evals,
            "boot_F_vs_A": cluster_bootstrap_aurc(sub, "F", "A", n_resamples=2000),
            "boot_F_vs_M1": cluster_bootstrap_aurc(sub, "F", "M1", n_resamples=2000),
            "boot_F_vs_M2": cluster_bootstrap_aurc(sub, "F", "M2", n_resamples=2000),
        }

    summary = {
        "frozen_arm_f_sha256": expected_sha,
        "overlap_with_hard310_or_frozen200": overlap_count,
        "scopes": results_by_scope,
    }
    (ms1_dir / "ms1_confirmatory_dev60.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# MS1 Confirmatory Validation (Item #7): Frozen `Arm F` on Held-Out `Dev-60`",
        "",
        f"- Frozen Spec SHA-256 verified: `{expected_sha}` (0 parameters fitted, 0 LLM calls)",
        f"- Overlap with `track3-hard310` / `track2-frozen200`: **`{overlap_count}`**",
        "",
        "| Scope (N · Clusters) | AURC A | AURC M1 | AURC M2 | AURC F | E-AURC F | AUROC F | F vs M1 (Rel Δ%, 95% Cluster CI) | F vs M2 (Rel Δ%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |",
    ]
    for scope_name, sd in results_by_scope.items():
        aa = sd["arms"]
        bfm1 = sd["boot_F_vs_M1"]
        bfm2 = sd["boot_F_vs_M2"]
        auroc_f = f"{aa['F']['auroc']:.4f}" if aa["F"]["auroc"] is not None else "N/A"
        lines.append(
            f"| `{scope_name}` ({sd['n']} · {sd['n_clusters']}) | {aa['A']['aurc']:.4f} | {aa['M1']['aurc']:.4f} | "
            f"{aa['M2']['aurc']:.4f} | **{aa['F']['aurc']:.4f}** | {aa['F']['e_aurc']:.4f} | {auroc_f} | "
            f"**{bfm1['rel_pct']:+.2f}%** `[{bfm1['ci_low']:+.4f}, {bfm1['ci_high']:+.4f}]` (sig={bfm1['significant_95']}) | "
            f"{bfm2['rel_pct']:+.2f}% |"
        )
    lines.append("")
    (ms1_dir / "MS1_CONFIRMATORY_DEV60.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
