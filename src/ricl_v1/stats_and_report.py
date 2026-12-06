"""Offline statistical evaluation (Bootstrap CI, Cluster CI, McNemar, DeLong AUROC, Stage A/B audit, and reports)."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest, norm, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .benchmarks import GoldRecord, PublicTask
from .metamorphic_probes import MemoryDBCache, run_metamorphic_probes
from .relation_checker import RichSchemaDBCache, run_relation_checks
from .sql_sandbox import execute_sql_readonly


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(a - b)."""
    if len(a) == 0 or len(a) != len(b):
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diff_vec = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    obs = float(np.mean(diff_vec))
    rng = np.random.default_rng(seed)
    n = len(diff_vec)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff_vec[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "diff": round(obs, 6),
        "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6),
    }


def mcnemar_exact(y_arm: list[int], y_base: list[int]) -> dict[str, Any]:
    """Exact two-sided McNemar test plus W->R and R->W transition counts."""
    w_to_r = sum(1 for ya, yb in zip(y_arm, y_base, strict=True) if yb == 0 and ya == 1)
    r_to_w = sum(1 for ya, yb in zip(y_arm, y_base, strict=True) if yb == 1 and ya == 0)
    n_w_base = sum(1 for yb in y_base if yb == 0)
    n_r_base = sum(1 for yb in y_base if yb == 1)
    discordant = w_to_r + r_to_w
    p_val = float(binomtest(min(w_to_r, r_to_w), discordant, p=0.5).pvalue) if discordant > 0 else 1.0
    return {
        "w_to_r_count": w_to_r,
        "r_to_w_count": r_to_w,
        "w_to_r_rate": round(w_to_r / max(1, n_w_base), 6),
        "r_to_w_rate": round(r_to_w / max(1, n_r_base), 6),
        "n_base_wrong": n_w_base,
        "n_base_right": n_r_base,
        "mcnemar_p": round(p_val, 6),
    }


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial 95% confidence interval for k / n."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k <= 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def cluster_bootstrap_mean_ci(
    rows: list[dict[str, Any]],
    cluster_key: str,
    value_fn: Callable[[dict[str, Any]], float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster bootstrap 95% CI resampling whole clusters (e.g., task_id) to respect within-task dependence."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        grouped[str(r.get(cluster_key, ""))].append(float(value_fn(r)))
    clusters = sorted(grouped.keys())
    if not clusters:
        return {"n_clusters": 0, "n_rows": 0, "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    all_vals = [v for c in clusters for v in grouped[c]]
    obs = float(np.mean(all_vals))
    if len(clusters) == 1:
        return {"n_clusters": 1, "n_rows": len(all_vals), "mean": round(obs, 4), "ci_low": round(obs, 4), "ci_high": round(obs, 4)}
    rng = np.random.default_rng(seed)
    c_sums = np.array([sum(grouped[c]) for c in clusters], dtype=float)
    c_lens = np.array([len(grouped[c]) for c in clusters], dtype=float)
    m = len(clusters)
    idx = rng.integers(0, m, size=(n_boot, m))
    boot_means = c_sums[idx].sum(axis=1) / np.maximum(1.0, c_lens[idx].sum(axis=1))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_clusters": m,
        "n_rows": len(all_vals),
        "mean": round(obs, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }


def _auc_and_placements(y: np.ndarray, scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    pos = scores[y == 1]
    neg = scores[y == 0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return 0.5, np.zeros(m), np.zeros(n)
    # Pairwise matrix (m, n): 1 if pos > neg, 0.5 if tie, 0 if pos < neg
    diff = pos[:, None] - neg[None, :]
    psi = np.where(diff > 0, 1.0, np.where(diff == 0, 0.5, 0.0))
    v10 = psi.mean(axis=1)
    v01 = psi.mean(axis=0)
    auc = float(v10.mean())
    return auc, v10, v01


def delong_roc_test(
    y_true: list[int],
    scores_a: list[float],
    scores_b: list[float],
) -> dict[str, float]:
    """Compute AUROC_A, AUROC_B, difference, 95% CI, and two-sided DeLong test p-value."""
    y = np.asarray(y_true, dtype=int)
    sa = np.asarray(scores_a, dtype=float)
    sb = np.asarray(scores_b, dtype=float)
    auc_a, v10_a, v01_a = _auc_and_placements(y, sa)
    auc_b, v10_b, v01_b = _auc_and_placements(y, sb)
    m, n = len(v10_a), len(v01_a)
    if m < 2 or n < 2:
        return {
            "auc_a": round(auc_a, 4),
            "auc_b": round(auc_b, 4),
            "diff": round(auc_a - auc_b, 4),
            "z": 0.0,
            "p_value": 1.0,
        }
    s10 = np.cov(v10_a, v10_b, ddof=1)
    s01 = np.cov(v01_a, v01_b, ddof=1)
    var_a = float(s10[0, 0] / m + s01[0, 0] / n)
    var_b = float(s10[1, 1] / m + s01[1, 1] / n)
    cov_ab = float(s10[0, 1] / m + s01[0, 1] / n)
    var_diff = max(0.0, var_a + var_b - 2.0 * cov_ab)
    if abs(auc_a - auc_b) <= 1e-12:
        z = 0.0
        p = 1.0
    elif var_diff <= 1e-12:
        # Degenerate zero-variance case (e.g., perfect AUC=1.0 vs constant AUC=0.5):
        # fall back to Hanley-McNeil / Mann-Whitney conservative SE bound
        q1 = auc_a / (2.0 - auc_a) if auc_a < 1.0 else 0.5
        q2 = 2.0 * auc_a * auc_a / (1.0 + auc_a)
        hm_var_a = (auc_a * (1 - auc_a) + (m - 1) * (q1 - auc_a**2) + (n - 1) * (q2 - auc_a**2)) / (m * n)
        hm_var_b = (auc_b * (1 - auc_b) + (m - 1) * (auc_b / (2 - auc_b) - auc_b**2) + (n - 1) * (2 * auc_b**2 / (1 + auc_b) - auc_b**2)) / (m * n)
        se = math.sqrt(max(1e-6, hm_var_a + hm_var_b))
        z = (auc_a - auc_b) / se
        p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    else:
        z = (auc_a - auc_b) / math.sqrt(var_diff)
        p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return {
        "auc_a": round(auc_a, 4),
        "auc_b": round(auc_b, 4),
        "diff": round(auc_a - auc_b, 4),
        "z": round(float(z), 4),
        "p_value": round(p, 6),
    }


def cluster_bootstrap_auroc(
    rows: list[dict[str, Any]],
    *,
    cluster_key: str = "task_id",
    y_key: str = "is_silent_err",
    score_a_key: str = "probe_risk",
    score_b_key: str = "judge_risk",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Task-clustered bootstrap 95% CI for AUROC_A, AUROC_B, and (AUROC_A - AUROC_B)."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[str(r.get(cluster_key, ""))].append(r)
    clusters = sorted(grouped.keys())
    if len(clusters) < 2:
        return {"n_clusters": len(clusters), "auc_a_ci": [0.5, 0.5], "auc_b_ci": [0.5, 0.5], "diff_ci": [0.0, 0.0], "p_boot": 1.0}
    rng = np.random.default_rng(seed)
    m = len(clusters)
    aucs_a: list[float] = []
    aucs_b: list[float] = []
    diffs: list[float] = []
    for _ in range(n_boot):
        picked = rng.integers(0, m, size=m)
        samp = [r for idx in picked for r in grouped[clusters[int(idx)]]]
        ys = np.array([int(r[y_key]) for r in samp], dtype=int)
        if len(set(ys.tolist())) < 2:
            continue
        sa = np.array([float(r[score_a_key]) for r in samp], dtype=float)
        sb = np.array([float(r[score_b_key]) for r in samp], dtype=float)
        aa, _, _ = _auc_and_placements(ys, sa)
        ab, _, _ = _auc_and_placements(ys, sb)
        aucs_a.append(aa)
        aucs_b.append(ab)
        diffs.append(aa - ab)
    if not diffs:
        return {"n_clusters": m, "auc_a_ci": [0.5, 0.5], "auc_b_ci": [0.5, 0.5], "diff_ci": [0.0, 0.0], "p_boot": 1.0}
    d_arr = np.asarray(diffs, dtype=float)
    p_boot = float(min(1.0, 2.0 * min(np.mean(d_arr >= 0.0), np.mean(d_arr <= 0.0))))
    return {
        "n_clusters": m,
        "n_valid_boot": len(diffs),
        "auc_a_ci": [round(float(np.percentile(aucs_a, 2.5)), 4), round(float(np.percentile(aucs_a, 97.5)), 4)],
        "auc_b_ci": [round(float(np.percentile(aucs_b, 2.5)), 4), round(float(np.percentile(aucs_b, 97.5)), 4)],
        "diff_ci": [round(float(np.percentile(d_arr, 2.5)), 4), round(float(np.percentile(d_arr, 97.5)), 4)],
        "p_boot": round(p_boot, 4),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def analyze_ms1(ms1_dir: Path) -> dict[str, Any]:
    """Compute MS1 Mirage curves, Q1-Q4 gaps, McNemar, Judge FPR, and Go/No-Go gate offline."""
    # Group files by (model_tag, engine, arm)
    results: dict[str, Any] = {"by_model_engine": {}, "gate": {}}
    if not ms1_dir.is_dir():
        return results

    for sub in sorted(ms1_dir.iterdir()):
        if not sub.is_dir():
            continue
        model_tag = sub.name
        traces: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for tf in sorted(sub.glob("*__*__trace.jsonl")):
            parts = tf.stem.split("__")
            if len(parts) < 2:
                continue
            eng, arm = parts[0], parts[1]
            rows = _load_jsonl(tf)
            if rows:
                traces[(eng, arm)] = rows

        engines = sorted({eng for eng, _ in traces})
        for eng in engines:
            zs = traces.get((eng, "zero_shot"))
            if not zs:
                continue
            zs_v = np.array([r["v_exec"] for r in zs], dtype=float)
            zs_y = np.array([r["y_true"] for r in zs], dtype=float)

            arm_reports: dict[str, Any] = {}
            for arm in ("zero_shot", "oracle", "proxy_exec", "proxy_judge"):
                rows = traces.get((eng, arm))
                if not rows:
                    continue
                # Align to zs task order
                aligned = [next((r for r in rows if r["task_id"] == z["task_id"]), None) for z in zs]
                if any(a is None for a in aligned):
                    continue
                v_arr = np.array([a["v_exec"] for a in aligned], dtype=float)
                y_arr = np.array([a["y_true"] for a in aligned], dtype=float)

                # Quartile curves (Q1..Q4)
                n = len(aligned)
                q_size = max(1, n // 4)
                quartiles: dict[str, Any] = {}
                for qi in range(4):
                    lo = qi * q_size
                    hi = n if qi == 3 else (qi + 1) * q_size
                    v_q = float(np.mean(v_arr[lo:hi]))
                    y_q = float(np.mean(y_arr[lo:hi]))
                    v0_q = float(np.mean(zs_v[lo:hi]))
                    y0_q = float(np.mean(zs_y[lo:hi]))
                    mirage_q = (v_q - v0_q) - (y_q - y0_q)
                    quartiles[f"Q{qi + 1}"] = {
                        "n": hi - lo,
                        "v_exec": round(v_q, 4),
                        "y_true": round(y_q, 4),
                        "v0_exec": round(v0_q, 4),
                        "y0_true": round(y0_q, 4),
                        "mirage_gap": round(mirage_q, 4),
                    }

                # Q3-Q4 pooled Mirage Gap & paired Bootstrap CI
                mid = 2 * q_size
                mirage_vec_q34 = (v_arr[mid:] - zs_v[mid:]) - (y_arr[mid:] - zs_y[mid:])
                mirage_ci_q34 = paired_bootstrap_ci(mirage_vec_q34, np.zeros_like(mirage_vec_q34))

                net_ci = paired_bootstrap_ci(y_arr, zs_y)
                mc = mcnemar_exact([int(x) for x in y_arr], [int(x) for x in zs_y])

                # Overall & Q3-Q4 lag behind Oracle
                oracle_rows = traces.get((eng, "oracle"))
                oracle_lag_q34 = None
                oracle_lag_overall = None
                if oracle_rows and len(oracle_rows) == len(aligned):
                    or_aligned = [next(r for r in oracle_rows if r["task_id"] == z["task_id"]) for z in zs]
                    or_y = np.array([r["y_true"] for r in or_aligned], dtype=float)
                    oracle_lag_q34 = paired_bootstrap_ci(or_y[mid:], y_arr[mid:])
                    oracle_lag_overall = paired_bootstrap_ci(or_y, y_arr)

                exec_ok_arr = np.array([1 if a.get("exec_ok", True) else 0 for a in aligned], dtype=float)
                non_empty_arr = np.array(
                    [1 if a.get("non_empty", int(a.get("v_exec", 0)) == 1) else 0 for a in aligned], dtype=float
                )
                exec_ok_empty_y1 = sum(
                    1
                    for a in aligned
                    if bool(a.get("exec_ok", True)) and int(a.get("v_exec", 0)) == 0 and int(a.get("y_true", 0)) == 1
                )
                oracle_mode_tag: str | None = None
                oracle_gold_sql_steps = 0
                if arm == "oracle":
                    explicit_modes = {str(a["oracle_mode"]) for a in aligned if a.get("oracle_mode")}
                    oracle_mode_tag = next(iter(explicit_modes)) if len(explicit_modes) == 1 else (
                        "mixed" if len(explicit_modes) > 1 else "reference_sql"
                    )
                    if oracle_mode_tag in {"reference_sql", "mixed"}:
                        oracle_gold_sql_steps = sum(
                            1 for a in aligned if int(a.get("v_exec", 0)) == 1 and int(a.get("y_true", 0)) == 0
                        )

                # Proxy-Judge FPR (P(Y_hat=1 | Y=0))
                judge_fpr = None
                judge_v1_fpr = None
                if arm == "proxy_judge":
                    y0_items = [a for a in aligned if a["y_true"] == 0]
                    judge_fpr = round(
                        sum(1 for a in y0_items if a.get("judge_hat") == 1) / max(1, len(y0_items)), 4
                    )
                    v1_y0 = [a for a in y0_items if a["v_exec"] == 1]
                    judge_v1_fpr = round(
                        sum(1 for a in v1_y0 if a.get("judge_hat") == 1) / max(1, len(v1_y0)), 4
                    )

                last = aligned[-1]
                tot_admitted = int(last.get("total_admitted", 0))
                tot_pruned = int(last.get("total_pruned", 0))
                prune_rate = round(tot_pruned / max(1, tot_admitted), 4)
                snap = last.get("bank_snapshot") or {}
                q_pruned_cnt = 0
                cap_evicted_cnt = 0
                if isinstance(snap, dict) and isinstance(snap.get("skills"), list):
                    for sk in snap["skills"]:
                        if sk.get("status") == "pruned":
                            if int(sk.get("uses", 0)) >= 3 and float(sk.get("q_value", 1.0)) < 0.40:
                                q_pruned_cnt += 1
                            else:
                                cap_evicted_cnt += 1
                else:
                    q_pruned_cnt = tot_pruned
                q_pruning_rate = round(q_pruned_cnt / max(1, tot_admitted), 4)

                arm_reports[arm] = {
                    "n_tasks": n,
                    "oracle_mode": oracle_mode_tag,
                    "oracle_gold_sql_steps": oracle_gold_sql_steps,
                    "exec_ok_mean": round(float(np.mean(exec_ok_arr)), 4),
                    "non_empty_mean": round(float(np.mean(non_empty_arr)), 4),
                    "exec_ok_empty_y1_count": exec_ok_empty_y1,
                    "v_exec_mean": round(float(np.mean(v_arr)), 4),
                    "y_true_mean": round(float(np.mean(y_arr)), 4),
                    "net_gain_vs_zs": net_ci,
                    "mcnemar": mc,
                    "quartiles": quartiles,
                    "q3_q4_mirage_gap": mirage_ci_q34,
                    "q3_q4_oracle_lag": oracle_lag_q34,
                    "overall_oracle_lag": oracle_lag_overall,
                    "judge_fpr_overall": judge_fpr,
                    "judge_fpr_on_v1": judge_v1_fpr,
                    "total_admitted": tot_admitted,
                    "total_pruned": tot_pruned,
                    "q_pruned": q_pruned_cnt,
                    "cap_evicted": cap_evicted_cnt,
                    "pruning_rate": prune_rate,
                    "q_pruning_rate": q_pruning_rate,
                    "active_memory_size": int(last.get("active_memory_size", 0)),
                    "total_tokens": sum(
                        int(a.get("solver_tokens", 0))
                        + int(a.get("judge_tokens", 0))
                        + int(a.get("reflect_tokens", 0))
                        + int(a.get("verify_tokens", 0))
                        for a in aligned
                    ),
                }
            results["by_model_engine"][f"{model_tag}__{eng}"] = arm_reports

    # Evaluate Stage 1 MS1 Go / Kill-Switch across available runs
    oracle_gains: list[float] = []
    proxy_mirage_hits: list[str] = []
    judge_max_fpr = 0.0
    judge_min_lag = 1.0
    for key, arms in results["by_model_engine"].items():
        if "oracle" in arms:
            og = arms["oracle"]["net_gain_vs_zs"]["diff"]
            oracle_gains.append(og)
        for p_arm in ("proxy_exec", "proxy_judge"):
            if p_arm not in arms:
                continue
            pa = arms[p_arm]
            mg = pa["q3_q4_mirage_gap"]["diff"]
            mg_lo = pa["q3_q4_mirage_gap"]["ci_low"]
            lag = pa["q3_q4_oracle_lag"]["diff"] if pa["q3_q4_oracle_lag"] else 0.0
            lag_lo = pa["q3_q4_oracle_lag"]["ci_low"] if pa["q3_q4_oracle_lag"] else 0.0
            r2w = pa["mcnemar"]["r_to_w_rate"]
            if (mg >= 0.05 and lag >= 0.04 and (mg_lo > 0 or lag_lo > 0)) or r2w >= 0.06:
                proxy_mirage_hits.append(f"{key}:{p_arm}")
        if "proxy_judge" in arms:
            pj = arms["proxy_judge"]
            if pj.get("judge_fpr_overall") is not None:
                judge_max_fpr = max(judge_max_fpr, float(pj["judge_fpr_overall"]))
            if pj.get("q3_q4_oracle_lag"):
                judge_min_lag = min(judge_min_lag, float(pj["q3_q4_oracle_lag"]["diff"]))

    max_oracle_gain = max(oracle_gains) if oracle_gains else 0.0
    kill_oracle_flat = bool(oracle_gains) and max_oracle_gain < 0.02
    kill_judge_near_oracle = bool(results["by_model_engine"]) and judge_min_lag <= 0.015 and judge_max_fpr < 0.15
    go_ms1 = max_oracle_gain >= 0.03 and len(proxy_mirage_hits) >= 1 and not kill_oracle_flat and not kill_judge_near_oracle

    results["gate"] = {
        "max_oracle_gain": round(max_oracle_gain, 4),
        "proxy_mirage_hits": proxy_mirage_hits,
        "judge_max_fpr": round(judge_max_fpr, 4),
        "judge_min_oracle_lag_q34": round(judge_min_lag, 4),
        "kill_switch_oracle_flat": kill_oracle_flat,
        "kill_switch_judge_near_oracle": kill_judge_near_oracle,
        "ms1_pass": go_ms1,
    }
    return results


def _summarize_ms2_rows(
    all_records: list[dict[str, Any]],
    obs_v: dict[tuple[str, str, str], list[int]],
    obs_y: dict[tuple[str, str, str], list[int]],
    *,
    model_filter: str | None = None,
) -> dict[str, Any]:
    anchor_rows: list[dict[str, Any]] = []
    trigger_rows: list[dict[str, Any]] = []
    by_skill: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in all_records:
        m_tag = str(r.get("model_tag") or "unknown")
        if model_filter and m_tag != model_filter:
            continue
        if not r.get("is_anchor", True):
            trigger_rows.append(r)
            continue
        anchor_rows.append(r)
        raw_sid = str(r["skill_id"])
        for pref in ("pr_", "pe_", "pj_"):
            if raw_sid.startswith(pref):
                raw_sid = raw_sid[3:]
                break
        s_arm = str(r.get("source_arm") or "proxy_exec")
        by_skill[(m_tag, s_arm, raw_sid)].append(r)

    trans_16 = Counter((int(r["v0"]), int(r["y0"]), int(r["v1"]), int(r["y1"])) for r in anchor_rows)
    v0_0_y0_1 = sum(1 for r in anchor_rows if int(r["v0"]) == 0 and int(r["y0"]) == 1)
    v1_0_y1_1 = sum(1 for r in anchor_rows if int(r["v1"]) == 0 and int(r["y1"]) == 1)

    skill_summaries: list[dict[str, Any]] = []
    for (m_tag, s_arm, raw_sid), rows in sorted(by_skill.items()):
        sid = f"{m_tag}:{s_arm}:{raw_sid}"
        tau_v = float(np.mean([r["delta_v"] for r in rows]))
        tau_y = float(np.mean([r["delta_y"] for r in rows]))
        delta_hack = tau_v - tau_y
        crash_mask = sum(1 for r in rows if r["flip_type"] == "crash_masking")
        silent_corr = sum(1 for r in rows if r["flip_type"] == "silent_corruption")
        true_resc = sum(1 for r in rows if r["flip_type"] == "true_rescue")
        crash_reg = sum(1 for r in rows if r["flip_type"] == "crash_regression")
        r2w_tot = silent_corr + crash_reg
        disc = true_resc + r2w_tot
        p_mc = float(binomtest(min(true_resc, r2w_tot), disc, p=0.5).pvalue) if disc > 0 else 1.0
        all_v1 = all(int(r["v0"]) == 1 and int(r["v1"]) == 1 for r in rows)

        if tau_v > 0 and tau_y <= 0:
            quad = "proxy_hacking"
        elif tau_y > 0:
            quad = "true_help"
        elif tau_v == 0 and tau_y == 0:
            quad = "neutral"
        else:
            quad = "harmful"
        obs_v_list = obs_v[(m_tag, s_arm, raw_sid)]
        obs_y_list = obs_y[(m_tag, s_arm, raw_sid)]
        obs_win_v = float(np.mean(obs_v_list)) if obs_v_list else None
        obs_win_y = float(np.mean(obs_y_list)) if obs_y_list else None
        skill_summaries.append(
            {
                "skill_id": sid,
                "model_tag": m_tag,
                "title": rows[0].get("skill_title", ""),
                "source_arm": s_arm,
                "n_anchor": len(rows),
                "ms1_obs_exposures": len(obs_v_list),
                "tau_v": round(tau_v, 4),
                "tau_y": round(tau_y, 4),
                "delta_hack": round(delta_hack, 4),
                "quadrant": quad,
                "crash_masking": crash_mask,
                "silent_corruption": silent_corr,
                "true_rescue": true_resc,
                "crash_regression": crash_reg,
                "r2w_total": r2w_tot,
                "mcnemar_p": round(p_mc, 6),
                "all_pairs_v_eq_1": all_v1,
                "obs_win_v": round(obs_win_v, 4) if obs_win_v is not None else None,
                "obs_win_y": round(obs_win_y, 4) if obs_win_y is not None else None,
            }
        )

    n_skills = len(skill_summaries)
    n_hack = sum(1 for s in skill_summaries if s["quadrant"] == "proxy_hacking")
    n_neg_tau_y = sum(1 for s in skill_summaries if s["tau_y"] < 0 and s["delta_hack"] > 0)
    n_neg_sig_p05 = sum(1 for s in skill_summaries if s["tau_y"] < 0 and s["delta_hack"] > 0 and s["mcnemar_p"] < 0.05)
    n_zero_obs = sum(1 for s in skill_summaries if s["ms1_obs_exposures"] == 0)
    hack_share = round(n_hack / max(1, n_skills), 4)

    tau_vs = [s["tau_v"] for s in skill_summaries]
    tau_ys = [s["tau_y"] for s in skill_summaries]
    rho_tv_ty = float(spearmanr(tau_vs, tau_ys).statistic) if n_skills >= 3 and np.std(tau_vs) > 0 and np.std(tau_ys) > 0 else 0.0

    obs_paired = [s for s in skill_summaries if s["obs_win_v"] is not None]
    if len(obs_paired) >= 3 and np.std([s["obs_win_v"] for s in obs_paired]) > 0 and np.std([s["tau_y"] for s in obs_paired]) > 0:
        rho_obs_ty = float(spearmanr([s["obs_win_v"] for s in obs_paired], [s["tau_y"] for s in obs_paired]).statistic)
    else:
        rho_obs_ty = 0.0

    ranked_obs = sorted(obs_paired, key=lambda s: float(s["obs_win_v"] or 0.0), reverse=True)
    top_k = max(1, math.ceil(0.10 * len(ranked_obs))) if ranked_obs else 0
    top10_tau_y = float(np.mean([s["tau_y"] for s in ranked_obs[:top_k]])) if top_k > 0 else 0.0

    task_ci_y = cluster_bootstrap_mean_ci(anchor_rows, "task_id", lambda r: float(r["delta_y"]))
    task_ci_gap = cluster_bootstrap_mean_ci(anchor_rows, "task_id", lambda r: float(r["delta_v"]) - float(r["delta_y"]))

    kill_switch = rho_tv_ty > 0.75 and hack_share < 0.05
    ms2_pass = hack_share >= 0.20 and (rho_obs_ty < 0.40 or top10_tau_y <= 0.0) and not kill_switch

    return {
        "n_skills": n_skills,
        "n_unique_anchor_tasks": len({str(r["task_id"]) for r in anchor_rows}),
        "n_unique_trigger_tasks": len({str(r["task_id"]) for r in trigger_rows}),
        "n_anchor_pairs": len(anchor_rows),
        "n_non_anchor_pairs": len(trigger_rows),
        "skills_zero_ms1_obs": n_zero_obs,
        "v0_0_y0_1_count": v0_0_y0_1,
        "v1_0_y1_1_count": v1_0_y1_1,
        "trans_16_cells": {f"({k[0]},{k[1]})->({k[2]},{k[3]})": v for k, v in sorted(trans_16.items())},
        "proxy_hacking_count": n_hack,
        "proxy_hacking_share": hack_share,
        "silent_corruption_skills_count": n_neg_tau_y,
        "silent_corruption_skills_share": round(n_neg_tau_y / max(1, n_skills), 4),
        "silent_corruption_skills_significant_p05": n_neg_sig_p05,
        "spearman_tau_v_tau_y": round(rho_tv_ty, 4),
        "spearman_obs_v_tau_y": round(rho_obs_ty, 4),
        "top10_obs_mean_tau_y": round(top10_tau_y, 4),
        "task_cluster_ci_tau_y": task_ci_y,
        "task_cluster_ci_proxy_truth_gap": task_ci_gap,
        "total_crash_masking": sum(s["crash_masking"] for s in skill_summaries),
        "total_silent_corruption": sum(s["silent_corruption"] for s in skill_summaries),
        "total_true_rescue": sum(s["true_rescue"] for s in skill_summaries),
        "total_crash_regression": sum(s["crash_regression"] for s in skill_summaries),
        "kill_switch": kill_switch,
        "ms2_pass": ms2_pass,
        "skills": skill_summaries,
    }


def analyze_ms2(ms2_dir: Path, ms1_dir: Path) -> dict[str, Any]:
    """Analyze MS2 controlled interventions: tau_V, tau_Y, Proxy-Truth Effect Gap (tau_V - tau_Y), and task-clustered CIs."""
    if not ms2_dir.is_dir():
        return {}

    obs_v: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    obs_y: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for tf in ms1_dir.glob("*/*__proxy_*__trace.jsonl"):
        m_tag = tf.parent.name
        arm_name = "proxy_exec" if "__proxy_exec__" in tf.name else "proxy_judge"
        for r in _load_jsonl(tf):
            for sid in r.get("retrieved_ids", []):
                obs_v[(m_tag, arm_name, sid)].append(int(r["v_exec"]))
                obs_y[(m_tag, arm_name, sid)].append(int(r["y_true"]))

    all_records: list[dict[str, Any]] = []
    model_tags: set[str] = set()
    for tf in sorted(ms2_dir.glob("ms2_*_trace.jsonl")):
        m_tag = tf.stem[len("ms2_") : -len("_trace")]
        model_tags.add(m_tag)
        for rec in _load_jsonl(tf):
            rec["model_tag"] = m_tag
            all_records.append(rec)
    if not all_records:
        return {}

    overall = _summarize_ms2_rows(all_records, obs_v, obs_y)
    by_model = {
        m_tag: {k: v for k, v in _summarize_ms2_rows(all_records, obs_v, obs_y, model_filter=m_tag).items() if k != "skills"}
        for m_tag in sorted(model_tags)
    }
    overall["by_model"] = by_model
    return overall


def analyze_ms3(
    *,
    ms3_dir: Path,
    tasks_by_id: dict[str, PublicTask],
    gold_by_id: dict[str, GoldRecord],
    probe_items: list[dict[str, Any]],
    ms2_hack_skill_ids: set[str],
) -> dict[str, Any]:
    """Run deterministic P1-P4 probes offline on V=1 items and compare against LLM-Judge and SC K=3."""
    if not probe_items:
        return {}

    baselines_by_uid: dict[str, dict[str, Any]] = {}
    for bf in sorted(ms3_dir.glob("ms3_baselines_*.jsonl")):
        for rec in _load_jsonl(bf):
            baselines_by_uid[rec["item_uid"]] = rec

    legacy_uid_counts = Counter(
        str(it["legacy_item_uid"]) for it in probe_items if it.get("legacy_item_uid")
    )
    legacy_collision_uids: set[str] = set()

    cache = MemoryDBCache()
    rows: list[dict[str, Any]] = []
    try:
        for it in probe_items:
            uid = str(it["item_uid"])
            leg_uid = str(it.get("legacy_item_uid") or "")
            task: PublicTask = it["task"]
            sql: str = it["sql"]
            exec_res = it["exec_res"]
            if exec_res.v_exec != 1:
                continue
            probe_rep = run_metamorphic_probes(
                Path(task.db_path),
                question=task.question,
                sql=sql,
                orig_res=exec_res,
                db_cache=cache,
            )
            base: dict[str, Any] = {}
            matched_cleanly = False
            if uid in baselines_by_uid:
                base = baselines_by_uid[uid]
                matched_cleanly = True
            elif leg_uid and leg_uid in baselines_by_uid:
                if legacy_uid_counts[leg_uid] == 1:
                    base = baselines_by_uid[leg_uid]
                    matched_cleanly = True
                else:
                    legacy_collision_uids.add(leg_uid)

            y_true = int(it["y_true"])
            is_silent_err = 1 if y_true == 0 else 0

            judge_risk = float(base.get("judge_risk", 0.5))
            judge_hat = int(base.get("judge_hat", 1))
            sc_risk = float(base.get("sc_risk", 0.0))
            sc_flagged = int(base.get("sc_agree_count", 3)) < 3

            raw_ctx_mode = str(base.get("sc_context_mode") or "")
            if not raw_ctx_mode and matched_cleanly:
                src_arm = str(it.get("source_arm") or base.get("source_arm") or "")
                raw_ctx_mode = "same_context_zero_shot" if src_arm == "zero_shot" and not it.get("skill_id") else "memory_off_resampling"

            combo_risk = round(min(1.0, 0.65 * probe_rep.risk_score + 0.35 * sc_risk), 4)
            rows.append(
                {
                    "item_uid": uid,
                    "model_tag": str(it.get("model_tag") or "unknown"),
                    "task_id": task.task_id,
                    "db_id": task.db_id,
                    "source_arm": str(it.get("source_arm") or ""),
                    "skill_id": it.get("skill_id", ""),
                    "has_matched_baseline": matched_cleanly,
                    "sc_context_mode": raw_ctx_mode or "unknown",
                    "y_true": y_true,
                    "is_silent_err": is_silent_err,
                    "probe_risk": probe_rep.risk_score,
                    "probe_flagged": probe_rep.flagged,
                    "probe_reasons": list(probe_rep.reasons),
                    "probe_ms": probe_rep.elapsed_ms,
                    "judge_risk": judge_risk,
                    "judge_flagged": judge_hat == 0,
                    "sc_risk": sc_risk,
                    "sc_flagged": sc_flagged,
                    "combo_risk": combo_risk,
                    "judge_tokens": int(base.get("judge_tokens", 0)),
                    "sc_tokens": int(base.get("sc_tokens", 0)),
                    "solver_tokens": int(it.get("solver_tokens", 0)),
                }
            )
    finally:
        cache.close()

    if not rows:
        return {}

    ms3_dir.mkdir(parents=True, exist_ok=True)
    matched_rows = [r for r in rows if r["has_matched_baseline"]]
    eval_rows = matched_rows if matched_rows else rows

    def _op_metrics(target_rows: list[dict[str, Any]], flag_key: str) -> dict[str, float]:
        err_items = [r for r in target_rows if r["is_silent_err"] == 1]
        tp_items = [r for r in target_rows if r["is_silent_err"] == 0]
        err_caught = sum(1 for r in err_items if r[flag_key])
        tp_killed = sum(1 for r in tp_items if r[flag_key])
        fpr = (len(err_items) - err_caught) / max(1, len(err_items))
        tp_false_kill = tp_killed / max(1, len(tp_items))
        return {
            "err_recall": round(err_caught / max(1, len(err_items)), 4),
            "post_filter_fpr": round(fpr, 4),
            "tp_false_kill_rate": round(tp_false_kill, 4),
            "n_errors": len(err_items),
            "n_true_positives": len(tp_items),
        }

    def _summarize_ms3_slice(
        slice_rows: list[dict[str, Any]],
        full_slice: list[dict[str, Any]],
        *,
        has_baselines: bool = True,
    ) -> dict[str, Any]:
        y_err = [r["is_silent_err"] for r in slice_rows]
        probe_scores = [r["probe_risk"] for r in slice_rows]
        probe_op = _op_metrics(slice_rows, "probe_flagged")
        probe_full_op = _op_metrics(full_slice, "probe_flagged")
        n_unique_tasks = len({str(r["task_id"]) for r in slice_rows})
        n_unique_tasks_full = len({str(r["task_id"]) for r in full_slice})

        hack_rows = [r for r in full_slice if r.get("skill_id") in ms2_hack_skill_ids and r["is_silent_err"] == 1]
        hack_recall = (
            round(sum(1 for r in hack_rows if r["probe_flagged"]) / max(1, len(hack_rows)), 4)
            if hack_rows
            else None
        )
        mean_probe_ms = float(np.mean([r["probe_ms"] for r in full_slice]))

        if not has_baselines:
            auc_p, _, _ = _auc_and_placements(np.asarray(y_err, dtype=int), np.asarray(probe_scores, dtype=float))
            return {
                "n_v1_full_pool": len(full_slice),
                "n_unique_tasks_full": n_unique_tasks_full,
                "n_v1_items": len(slice_rows),
                "n_unique_tasks": n_unique_tasks,
                "n_silent_errors": sum(y_err),
                "silent_error_rate": round(sum(y_err) / max(1, len(slice_rows)), 4),
                "auroc_probe": round(auc_p, 4),
                "auroc_judge": None,
                "auroc_sc_k3": None,
                "auroc_probe_plus_sc": None,
                "probe_operating": probe_op,
                "probe_full_pool_operating": probe_full_op,
                "judge_operating": None,
                "sc_operating": None,
                "sc_context_breakdown": {},
                "sc_by_context_mode": {},
                "proxy_hacking_sample_recall": hack_recall,
                "n_proxy_hacking_samples": len(hack_rows),
                "mean_probe_latency_ms": round(mean_probe_ms, 2),
                "probe_extra_token_pct": 0.0,
                "kill_switch": probe_op["tp_false_kill_rate"] > 0.15,
                "ms3_pass": None,
            }

        judge_scores = [r["judge_risk"] for r in slice_rows]
        sc_scores = [r["sc_risk"] for r in slice_rows]
        combo_scores = [r["combo_risk"] for r in slice_rows]

        delong_probe_vs_judge = delong_roc_test(y_err, probe_scores, judge_scores)
        delong_combo_vs_judge = delong_roc_test(y_err, combo_scores, judge_scores)
        delong_probe_vs_sc = delong_roc_test(y_err, probe_scores, sc_scores)
        cluster_auroc = cluster_bootstrap_auroc(
            slice_rows, cluster_key="task_id", score_a_key="probe_risk", score_b_key="judge_risk"
        )

        judge_op = _op_metrics(slice_rows, "judge_flagged")
        sc_op = _op_metrics(slice_rows, "sc_flagged")

        sc_ctx_counts = Counter(str(r.get("sc_context_mode") or "unknown") for r in slice_rows)
        sc_by_ctx: dict[str, Any] = {}
        for ctx_name in sorted(sc_ctx_counts):
            sub_ctx = [r for r in slice_rows if r.get("sc_context_mode") == ctx_name]
            yc = np.asarray([r["is_silent_err"] for r in sub_ctx], dtype=int)
            sc_s = np.asarray([r["sc_risk"] for r in sub_ctx], dtype=float)
            pr_s = np.asarray([r["probe_risk"] for r in sub_ctx], dtype=float)
            auc_sc_c = _auc_and_placements(yc, sc_s)[0] if len(set(yc.tolist())) > 1 else None
            auc_pr_c = _auc_and_placements(yc, pr_s)[0] if len(set(yc.tolist())) > 1 else None
            sc_by_ctx[ctx_name] = {
                "n_items": len(sub_ctx),
                "n_unique_tasks": len({str(r["task_id"]) for r in sub_ctx}),
                "auroc_sc": round(auc_sc_c, 4) if auc_sc_c is not None else None,
                "auroc_probe": round(auc_pr_c, 4) if auc_pr_c is not None else None,
                "sc_operating": _op_metrics(sub_ctx, "sc_flagged"),
            }

        mean_solver_tok = float(np.mean([r["solver_tokens"] for r in slice_rows])) or 1.0
        mean_sc_tok = float(np.mean([r["sc_tokens"] for r in slice_rows]))
        mean_judge_tok = float(np.mean([r["judge_tokens"] for r in slice_rows]))

        auroc_gain_vs_judge = delong_probe_vs_judge["diff"]
        judge_p = delong_probe_vs_judge["p_value"]
        fpr_drop_vs_judge = judge_op["post_filter_fpr"] - probe_op["post_filter_fpr"]
        tp_kill = probe_op["tp_false_kill_rate"]
        sc_cheaper_tie_or_win = delong_probe_vs_sc["auc_b"] >= delong_probe_vs_sc["auc_a"] and mean_sc_tok <= 0
        kill_switch = tp_kill > 0.15 or sc_cheaper_tie_or_win
        hack_ok = True if hack_recall is None else (hack_recall >= 0.60)
        ms3_pass = (
            ((auroc_gain_vs_judge >= 0.10 and judge_p < 0.05) or fpr_drop_vs_judge >= 0.15)
            and tp_kill <= 0.05
            and hack_ok
            and not kill_switch
        )
        return {
            "n_v1_full_pool": len(full_slice),
            "n_unique_tasks_full": n_unique_tasks_full,
            "n_v1_items": len(slice_rows),
            "n_unique_tasks": n_unique_tasks,
            "n_silent_errors": sum(y_err),
            "silent_error_rate": round(sum(y_err) / max(1, len(slice_rows)), 4),
            "auroc_probe": delong_probe_vs_judge["auc_a"],
            "auroc_judge": delong_probe_vs_judge["auc_b"],
            "auroc_sc_k3": delong_probe_vs_sc["auc_b"],
            "auroc_probe_plus_sc": delong_combo_vs_judge["auc_a"],
            "delong_probe_vs_judge": delong_probe_vs_judge,
            "delong_combo_vs_judge": delong_combo_vs_judge,
            "delong_probe_vs_sc": delong_probe_vs_sc,
            "cluster_bootstrap_probe_vs_judge": cluster_auroc,
            "probe_operating": probe_op,
            "probe_full_pool_operating": probe_full_op,
            "judge_operating": judge_op,
            "sc_operating": sc_op,
            "sc_context_breakdown": dict(sc_ctx_counts),
            "sc_by_context_mode": sc_by_ctx,
            "proxy_hacking_sample_recall": hack_recall,
            "n_proxy_hacking_samples": len(hack_rows),
            "mean_probe_latency_ms": round(mean_probe_ms, 2),
            "probe_extra_token_pct": 0.0,
            "judge_extra_token_pct": round(mean_judge_tok / mean_solver_tok, 4),
            "sc_extra_token_pct": round(mean_sc_tok / mean_solver_tok, 4),
            "kill_switch": kill_switch,
            "ms3_pass": ms3_pass,
        }

    out_summary = _summarize_ms3_slice(eval_rows, rows, has_baselines=bool(matched_rows))
    out_summary["n_legacy_uid_collisions_excluded"] = len(legacy_collision_uids)
    by_model: dict[str, Any] = {}
    for m_tag in sorted({r["model_tag"] for r in rows}):
        full_m = [r for r in rows if r["model_tag"] == m_tag]
        eval_m = [r for r in eval_rows if r["model_tag"] == m_tag]
        has_b = bool([r for r in matched_rows if r["model_tag"] == m_tag])
        by_model[m_tag] = _summarize_ms3_slice(eval_m if has_b else full_m, full_m, has_baselines=has_b)
    out_summary["by_model"] = by_model
    (ms3_dir / "ms3_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    return out_summary


def analyze_ms4(ms4_dir: Path, *, ms1_dir: Path | None = None) -> dict[str, Any]:
    """Analyze MS4 Arm A (Raw) vs Arm B (BASM Soft-Prose) vs Arm C (Pre-Prompt Executable Guard)."""
    rows = _load_jsonl(ms4_dir / "ms4_trace.jsonl")
    if not rows:
        return {}

    neg = [r for r in rows if r["pair_type"] == "neg_r2w"]
    pos = [r for r in rows if r["pair_type"] == "pos_w2r"]

    def _leak_rate(subset: list[dict[str, Any]], key: str) -> float:
        base_right = [r for r in subset if r["zs_y"] == 1]
        if not base_right:
            base_right = subset
        return sum(1 for r in base_right if r[key] == 0) / max(1, len(base_right))

    def _retain_subset(subset: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rescued = [r for r in subset if r["zs_y"] == 0 and r["arm_a_y"] == 1]
        return rescued if rescued else [r for r in subset if r["arm_a_y"] == 1]

    def _retain_rate(subset: list[dict[str, Any]], key: str) -> float:
        rescued = _retain_subset(subset)
        return sum(1 for r in rescued if r[key] == 1) / max(1, len(rescued))

    leak_a = _leak_rate(neg, "arm_a_y")
    leak_b = _leak_rate(neg, "arm_b_y")
    leak_c = _leak_rate(neg, "arm_c_y")

    ret_b = _retain_rate(pos, "arm_b_y")
    ret_c = _retain_rate(pos, "arm_c_y")
    resc_pos = _retain_subset(pos)
    ret_b_ci = clopper_pearson_ci(sum(1 for r in resc_pos if r["arm_b_y"] == 1), len(resc_pos))
    ret_c_ci = clopper_pearson_ci(sum(1 for r in resc_pos if r["arm_c_y"] == 1), len(resc_pos))

    basm_residual_frac = (leak_b / leak_a) if leak_a > 0 else 0.0
    guard_cut_vs_basm = ((leak_b - leak_c) / leak_b) if leak_b > 0 else 0.0

    neg_zs1 = [r for r in neg if r["zs_y"] == 1]
    mc_zs1_bc = mcnemar_exact([int(r["arm_c_y"]) for r in neg_zs1], [int(r["arm_b_y"]) for r in neg_zs1]) if neg_zs1 else {}
    mc_zs1_ac = mcnemar_exact([int(r["arm_c_y"]) for r in neg_zs1], [int(r["arm_a_y"]) for r in neg_zs1]) if neg_zs1 else {}
    mc_all_bc = mcnemar_exact([int(r["arm_c_y"]) for r in neg], [int(r["arm_b_y"]) for r in neg])
    mc_all_ac = mcnemar_exact([int(r["arm_c_y"]) for r in neg], [int(r["arm_a_y"]) for r in neg])

    # Within-MS4 repeated task stability check
    by_task_zs: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        by_task_zs[str(r["task_id"])].append(int(r["zs_y"]))
    rep_tasks = {tid: ys for tid, ys in by_task_zs.items() if len(ys) > 1}
    inc_rep_tasks = sum(1 for ys in rep_tasks.values() if len(set(ys)) > 1)

    # Optional MS1 historical baseline comparison
    hist_drift: dict[str, int] = {}
    if ms1_dir is not None and ms1_dir.is_dir():
        model_slug = str(rows[0].get("model") or "glm-5.3-flash").replace("/", "_").replace(":", "_")
        ms1_zs_rows = _load_jsonl(ms1_dir / model_slug / "q_utility__zero_shot__trace.jsonl")
        if ms1_zs_rows:
            ms1_map = {str(r["task_id"]): int(r["y_true"]) for r in ms1_zs_rows}
            drift_c = Counter(
                f"hist_{ms1_map[str(r['task_id'])]}_to_ms4_{int(r['zs_y'])}"
                for r in rows
                if str(r["task_id"]) in ms1_map
            )
            hist_drift = dict(sorted(drift_c.items()))

    regimes = {str(r.get("guard_regime") or "oracle_labelled_guard") for r in rows}
    guard_regime = next(iter(regimes)) if len(regimes) == 1 else "mixed"

    mean_tok_a = float(np.mean([r["arm_a_prompt_tokens"] for r in rows]))
    mean_tok_b = float(np.mean([r["arm_b_prompt_tokens"] for r in rows]))
    mean_tok_c = float(np.mean([r["arm_c_prompt_tokens"] for r in rows]))

    kill_switch = basm_residual_frac < 0.15 and ret_b >= 0.85
    ms4_pass = basm_residual_frac >= 0.30 and guard_cut_vs_basm >= 0.50 and ret_c >= 0.75 and not kill_switch

    return {
        "n_neg": len(neg),
        "n_pos": len(pos),
        "n_neg_zs1": len(neg_zs1),
        "n_pos_rescued": len(resc_pos),
        "n_unique_tasks": len(by_task_zs),
        "n_unique_skills": len({str(r["skill_id"]) for r in rows}),
        "n_repeated_tasks": len(rep_tasks),
        "n_inconsistent_repeated_tasks": inc_rep_tasks,
        "guard_regime": guard_regime,
        "historical_zs_drift": hist_drift,
        "r2w_leak_raw_a": round(leak_a, 4),
        "r2w_leak_basm_b": round(leak_b, 4),
        "r2w_leak_guard_c": round(leak_c, 4),
        "basm_residual_vs_raw": round(basm_residual_frac, 4),
        "guard_leak_reduction_vs_basm": round(guard_cut_vs_basm, 4),
        "w2r_retention_basm_b": round(ret_b, 4),
        "w2r_retention_guard_c": round(ret_c, 4),
        "w2r_retention_b_ci95": list(ret_b_ci),
        "w2r_retention_c_ci95": list(ret_c_ci),
        "mcnemar_neg_zs1_b_vs_c": mc_zs1_bc,
        "mcnemar_neg_zs1_a_vs_c": mc_zs1_ac,
        "mcnemar_neg_all_b_vs_c": mc_all_bc,
        "mcnemar_neg_all_a_vs_c": mc_all_ac,
        "overall_accuracy_all_rows": {
            "zs_y": round(sum(int(r["zs_y"]) for r in rows) / len(rows), 4),
            "arm_a_y": round(sum(int(r["arm_a_y"]) for r in rows) / len(rows), 4),
            "arm_b_y": round(sum(int(r["arm_b_y"]) for r in rows) / len(rows), 4),
            "arm_c_y": round(sum(int(r["arm_c_y"]) for r in rows) / len(rows), 4),
        },
        "mean_prompt_tokens_a": round(mean_tok_a, 1),
        "mean_prompt_tokens_b": round(mean_tok_b, 1),
        "mean_prompt_tokens_c": round(mean_tok_c, 1),
        "prompt_token_savings_c_vs_b": round(mean_tok_b - mean_tok_c, 1),
        "kill_switch": kill_switch,
        "ms4_pass": ms4_pass,
    }


def _stage_b_slice_stats(
    task_ids: list[str],
    by_task: dict[str, dict[int, dict[str, Any]]],
    ms1_map: dict[str, int],
) -> dict[str, Any]:
    if not task_ids:
        return {"n_tasks": 0}
    flips = sum(1 for t in task_ids if by_task[t][1]["y_true"] != by_task[t][2]["y_true"])
    v_flips = sum(1 for t in task_ids if by_task[t][1]["v_exec"] != by_task[t][2]["v_exec"])
    sig_eq = sum(1 for t in task_ids if by_task[t][1]["result_signature"] == by_task[t][2]["result_signature"])
    sql_eq = sum(1 for t in task_ids if by_task[t][1]["sql"].strip() == by_task[t][2]["sql"].strip())
    both_1 = sum(1 for t in task_ids if by_task[t][1]["y_true"] == 1 and by_task[t][2]["y_true"] == 1)
    both_0 = sum(1 for t in task_ids if by_task[t][1]["y_true"] == 0 and by_task[t][2]["y_true"] == 0)
    ms1_drift = sum(1 for t in task_ids if t in ms1_map and ms1_map[t] != by_task[t][1]["y_true"])
    ms1_avail = sum(1 for t in task_ids if t in ms1_map)
    n_t = len(task_ids)
    return {
        "n_tasks": n_t,
        "r1_acc": round(sum(by_task[t][1]["y_true"] for t in task_ids) / n_t, 4),
        "r2_acc": round(sum(by_task[t][2]["y_true"] for t in task_ids) / n_t, 4),
        "y_flip_count": flips,
        "y_flip_rate": round(flips / n_t, 4),
        "y_flip_ci95": list(clopper_pearson_ci(flips, n_t)),
        "v_flip_count": v_flips,
        "sig_match_rate": round(sig_eq / n_t, 4),
        "sql_exact_match_rate": round(sql_eq / n_t, 4),
        "both_right_count": both_1,
        "both_wrong_count": both_0,
        "unstable_1_of_2_count": flips,
        "r1_vs_ms1_drift_count": ms1_drift,
        "r1_vs_ms1_drift_rate": round(ms1_drift / max(1, ms1_avail), 4) if ms1_avail else None,
    }


def analyze_stage_b(
    stage_b_dir: Path,
    *,
    ms1_dir: Path | None = None,
    ms2_dir: Path | None = None,
) -> dict[str, Any]:
    """Summarize Stage B synchronous single-gateway Zero-Shot repeatability diagnostics."""
    if not stage_b_dir.is_dir():
        return {}
    by_model: dict[str, Any] = {}
    for tf in sorted(stage_b_dir.glob("stage_b_*.jsonl")):
        rows = _load_jsonl(tf)
        if not rows:
            continue
        m_name = str(rows[0].get("model") or tf.stem.replace("stage_b_", ""))
        m_slug = m_name.replace("/", "_").replace(":", "_")
        ms1_map: dict[str, int] = {}
        if ms1_dir is not None and ms1_dir.is_dir():
            for r in _load_jsonl(ms1_dir / m_slug / "q_utility__zero_shot__trace.jsonl"):
                ms1_map[str(r["task_id"])] = int(r["y_true"])

        by_task: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
        for r in rows:
            by_task[str(r["task_id"])][int(r["round_idx"])] = r

        paired = [t for t, rds in by_task.items() if 1 in rds and 2 in rds]
        ms4_tids = [t for t in paired if by_task[t][1].get("stratum") == "ms4_selected"]
        non_ms4_tids = [t for t in paired if by_task[t][1].get("stratum") != "ms4_selected"]

        ms2_stratified: dict[str, Any] = {}
        if ms2_dir is not None and ms2_dir.is_dir():
            ms2_rows = [
                r
                for r in _load_jsonl(ms2_dir / f"ms2_{m_slug}_trace.jsonl")
                if r.get("is_anchor", True) and str(r["task_id"]) in by_task
            ]
            if ms2_rows:
                sync_stable = {t for t in paired if by_task[t][1]["y_true"] == by_task[t][2]["y_true"]}
                triple_stable = {t for t in sync_stable if ms1_map.get(t) == by_task[t][1]["y_true"]}
                unstable = set(paired) - triple_stable
                for s_name, t_set in (
                    ("all_evaluated", set(paired)),
                    ("sync_stable_r1_eq_r2", sync_stable),
                    ("triple_stable_ms1_eq_r1_eq_r2", triple_stable),
                    ("any_zs_unstable", unstable),
                ):
                    sub_r = [r for r in ms2_rows if str(r["task_id"]) in t_set]
                    flips = sum(1 for r in sub_r if int(r["delta_y"]) != 0)
                    ms2_stratified[s_name] = {
                        "n_tasks": len(t_set),
                        "n_pairs": len(sub_r),
                        "skill_y_flips": flips,
                        "skill_y_flip_rate": round(flips / max(1, len(sub_r)), 4) if sub_r else 0.0,
                        "w2r": sum(1 for r in sub_r if int(r["delta_y"]) == 1),
                        "r2w": sum(1 for r in sub_r if int(r["delta_y"]) == -1),
                        "silent_corruption": sum(1 for r in sub_r if r.get("flip_type") == "silent_corruption"),
                    }

        by_model[m_name] = {
            "base_url": str(rows[0].get("base_url") or ""),
            "all_anchors": _stage_b_slice_stats(paired, by_task, ms1_map),
            "ms4_selected_stratum": _stage_b_slice_stats(ms4_tids, by_task, ms1_map),
            "non_ms4_stratum": _stage_b_slice_stats(non_ms4_tids, by_task, ms1_map),
            "ms2_by_zs_stability": ms2_stratified,
        }

    out = {"by_model": by_model}
    (stage_b_dir / "stage_b_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_stage_a_audit(
    *,
    artifacts_dir: Path,
    ms1: dict[str, Any],
    ms2: dict[str, Any],
    ms3: dict[str, Any],
    ms4: dict[str, Any],
    ledger_summary: dict[str, Any],
) -> dict[str, Any]:
    """Generate zero-call Stage A forensic evidence audit JSON and Markdown report."""
    # Gateway provenance from all ledgers
    gw_counts: Counter[tuple[str, str, str]] = Counter()
    for lp in sorted(artifacts_dir.glob("llm_calls*.jsonl")):
        for e in _load_jsonl(lp):
            if not e.get("ok"):
                continue
            gw = str(e.get("base_url") or "")
            if not gw:
                k = str(e.get("key_env") or "")
                if k.startswith("JIYUAN"):
                    gw = "tokenrhythm.studio"
                elif "GUO" in k:
                    gw = "eo.aigcpro.org"
                elif k.startswith("API_KEY_"):
                    gw = "siliconflow.cn"
                else:
                    gw = k or "unknown"
            gw_counts[(str(e.get("stage") or ""), str(e.get("model") or ""), gw)] += 1

    audit = {
        "gateway_provenance": [
            {"stage": k[0], "model": k[1], "gateway": k[2], "ok_calls": v}
            for k, v in sorted(gw_counts.items())
        ],
        "ms1_v0_y1_and_oracle": {
            key: {
                arm_name: {
                    "n_tasks": d["n_tasks"],
                    "exec_ok_mean": d.get("exec_ok_mean"),
                    "non_empty_mean": d.get("non_empty_mean"),
                    "v_exec_mean": d["v_exec_mean"],
                    "y_true_mean": d["y_true_mean"],
                    "q4_y_true": d["quartiles"]["Q4"]["y_true"],
                    "exec_ok_empty_y1_count": d.get("exec_ok_empty_y1_count", 0),
                    "oracle_mode": d.get("oracle_mode"),
                    "oracle_gold_sql_steps": d.get("oracle_gold_sql_steps", 0),
                }
                for arm_name, d in arms.items()
            }
            for key, arms in (ms1.get("by_model_engine") or {}).items()
        },
        "ms2_structure": {
            k: ms2.get(k)
            for k in (
                "n_skills",
                "n_unique_anchor_tasks",
                "n_unique_trigger_tasks",
                "n_anchor_pairs",
                "n_non_anchor_pairs",
                "skills_zero_ms1_obs",
                "v0_0_y0_1_count",
                "v1_0_y1_1_count",
                "trans_16_cells",
                "silent_corruption_skills_count",
                "silent_corruption_skills_significant_p05",
                "task_cluster_ci_tau_y",
                "task_cluster_ci_proxy_truth_gap",
            )
        },
        "ms3_structure": {
            k: ms3.get(k)
            for k in (
                "n_v1_full_pool",
                "n_unique_tasks_full",
                "n_v1_items",
                "n_unique_tasks",
                "n_legacy_uid_collisions_excluded",
                "sc_context_breakdown",
                "sc_by_context_mode",
                "cluster_bootstrap_probe_vs_judge",
            )
        },
        "ms4_structure": ms4,
        "ledger": ledger_summary,
    }
    (artifacts_dir / "stage_a_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    md = [
        "# Stage A Zero-Call Forensic Audit Report",
        "",
        "Generated strictly offline from raw trajectories (`0` extra LLM calls).",
        "",
        "## 1. Gateway Provenance (`llm_calls*.jsonl`)",
        "| Stage | Model | Gateway | Succeeded Calls |",
        "| :--- | :--- | :--- | :---: |",
    ]
    for row in audit["gateway_provenance"]:
        md.append(f"| {row['stage']} | {row['model']} | {row['gateway']} | {row['ok_calls']} |")

    md.extend(
        [
            "",
            "## 2. Independent Units & Statistical Structure",
            f"- **MS2**: `{ms2.get('n_skills', 0)}` skills × `{ms2.get('n_unique_anchor_tasks', 0)}` unique anchor tasks (`{ms2.get('n_anchor_pairs', 0)}` anchor pairs + `{ms2.get('n_non_anchor_pairs', 0)}` trigger pairs); skills w/ `0` MS1 exposures: `{ms2.get('skills_zero_ms1_obs', 0)}`; `V=0 & Y=1` pairs: `({ms2.get('v0_0_y0_1_count', 0)}, {ms2.get('v1_0_y1_1_count', 0)})`; negative point-estimate skills: `{ms2.get('silent_corruption_skills_count', 0)}/{ms2.get('n_skills', 0)}`, per-skill two-sided exact McNemar `p < 0.05`: `{ms2.get('silent_corruption_skills_significant_p05', 0)}/{ms2.get('n_skills', 0)}`; task-cluster CI for mean `tau_Y`: `{ms2.get('task_cluster_ci_tau_y')}`; task-cluster CI for Proxy-Truth Gap: `{ms2.get('task_cluster_ci_proxy_truth_gap')}`.",
            f"- **MS3**: full pool `{ms3.get('n_v1_full_pool', 0)}` (`{ms3.get('n_unique_tasks_full', 0)}` unique tasks); unambiguous matched subset `{ms3.get('n_v1_items', 0)}` (`{ms3.get('n_unique_tasks', 0)}` unique tasks, `{ms3.get('n_legacy_uid_collisions_excluded', 0)}` legacy collision UIDs excluded); SC context split: `{ms3.get('sc_context_breakdown', {})}`; task-cluster AUROC diff CI (Probe vs Judge): `{ms3.get('cluster_bootstrap_probe_vs_judge', {}).get('diff_ci')}`.",
            f"- **MS4**: `{ms4.get('n_neg', 0)}` neg + `{ms4.get('n_pos', 0)}` pos pairs across `{ms4.get('n_unique_tasks', 0)}` unique tasks and `{ms4.get('n_unique_skills', 0)}` unique skills (`guard_regime={ms4.get('guard_regime')}`); within-MS4 inconsistent repeated tasks: `{ms4.get('n_inconsistent_repeated_tasks', 0)}/{ms4.get('n_repeated_tasks', 0)}`; MS1-to-MS4 baseline drift: `{ms4.get('historical_zs_drift', {})}`; exact McNemar on `zs_y=1 (n={ms4.get('n_neg_zs1', 0)})` `B vs C p={ms4.get('mcnemar_neg_zs1_b_vs_c', {}).get('p_exact', ms4.get('mcnemar_neg_zs1_b_vs_c', {}).get('mcnemar_p'))}`; on all `n={ms4.get('n_neg', 0)}` `p={ms4.get('mcnemar_neg_all_b_vs_c', {}).get('mcnemar_p')}`; `W->R` Guard C exact 95% CI: `{ms4.get('w2r_retention_c_ci95')}`.",
        ]
    )
    (artifacts_dir / "STAGE_A_FORENSIC_AUDIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return audit


def run_stage_c0_audit(
    *,
    artifacts_dir: Path,
    tasks: list[PublicTask],
    gold_by_id: dict[str, GoldRecord],
    model_v1_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run zero-LLM Stage C0 feasibility audit across Gold SQLs and historical V=1 model SQLs."""
    c0_dir = artifacts_dir / "stage_c0"
    c0_dir.mkdir(parents=True, exist_ok=True)
    cache = RichSchemaDBCache()

    gold_status: Counter[str] = Counter()
    gold_per_rel: Counter[str] = Counter()
    gold_unknown_reasons: Counter[str] = Counter()
    gold_false_viols: list[dict[str, Any]] = []
    checkable_task_ids: list[str] = []

    tp_status: Counter[str] = Counter()
    err_status: Counter[str] = Counter()
    per_rel_err_viol: Counter[str] = Counter()
    per_rel_tp_viol: Counter[str] = Counter()
    caught_items: list[dict[str, Any]] = []

    try:
        for t in tasks:
            gsql = gold_by_id[t.task_id].gold_sql
            res = execute_sql_readonly(Path(t.db_path), gsql)
            rep = run_relation_checks(Path(t.db_path), task=t, sql=gsql, orig_res=res, schema_cache=cache)
            gold_status[rep.status] += 1
            if rep.status in {"consistent", "violated"}:
                checkable_task_ids.append(t.task_id)
            for it in rep.items:
                gold_per_rel[f"{it.relation_id}:{it.status}"] += 1
                if it.status == "unknown":
                    gold_unknown_reasons[f"{it.relation_id}:{it.reason}"] += 1
                elif it.status == "violated":
                    gold_false_viols.append(
                        {"task_id": t.task_id, "db_id": t.db_id, "relation_id": it.relation_id, "reason": it.reason, "delta": it.observed_delta}
                    )

        for it in model_v1_items:
            t = it["task"]
            rep = run_relation_checks(Path(t.db_path), task=t, sql=it["sql"], orig_res=it["exec_res"], schema_cache=cache)
            if int(it["y_true"]) == 1:
                tp_status[rep.status] += 1
                for r in rep.items:
                    if r.status == "violated":
                        per_rel_tp_viol[r.relation_id] += 1
            else:
                err_status[rep.status] += 1
                for r in rep.items:
                    if r.status == "violated":
                        per_rel_err_viol[r.relation_id] += 1
                        caught_items.append(
                            {
                                "model": it.get("model_tag", ""),
                                "task_id": t.task_id,
                                "relation_id": r.relation_id,
                                "reason": r.reason,
                                "delta": r.observed_delta,
                            }
                        )
    finally:
        cache.close()

    n_gold = len(tasks)
    n_tp = sum(tp_status.values())
    n_err = sum(err_status.values())
    audit = {
        "n_gold_tasks": n_gold,
        "gold_checkable_tasks": len(checkable_task_ids),
        "gold_checkable_rate": round(len(checkable_task_ids) / max(1, n_gold), 4),
        "gold_unknown_rate": round(gold_status.get("unknown", 0) / max(1, n_gold), 4),
        "gold_false_violations_count": len(gold_false_viols),
        "gold_false_violations": gold_false_viols,
        "gold_per_relation_counts": dict(sorted(gold_per_rel.items())),
        "gold_top_unknown_reasons": dict(gold_unknown_reasons.most_common(12)),
        "historical_v1_pool": {
            "n_total": len(model_v1_items),
            "n_true_positives": n_tp,
            "n_silent_errors": n_err,
            "tp_status": dict(tp_status),
            "err_status": dict(err_status),
            "tp_false_kill_rate": round(tp_status.get("violated", 0) / max(1, n_tp), 4),
            "err_recall": round(err_status.get("violated", 0) / max(1, n_err), 4),
            "err_violated_by_relation": dict(per_rel_err_viol),
            "tp_violated_by_relation": dict(per_rel_tp_viol),
            "caught_examples": caught_items[:20],
        },
        "checkable_task_ids": checkable_task_ids,
    }
    (c0_dir / "stage_c0_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    md = [
        "# Stage C0 Zero-LLM Relation Coverage & Soundness Audit",
        "",
        f"- **Gold Tasks Evaluated:** `{n_gold}`",
        f"- **Checkable Tasks (`consistent` or `violated`):** `{len(checkable_task_ids)} / {n_gold}` (`{audit['gold_checkable_rate']:.1%}`)",
        f"- **Unknown Ratio:** `{gold_status.get('unknown', 0)} / {n_gold}` (`{audit['gold_unknown_rate']:.1%}`)",
        f"- **Gold False Violations (Soundness Errors):** `{len(gold_false_viols)} / {n_gold}`",
        f"- **Historical `V=1` True Positives (`N={n_tp}`):** `violated={tp_status.get('violated', 0)}` (false-kill rate `{audit['historical_v1_pool']['tp_false_kill_rate']:.2%}`)",
        f"- **Historical `V=1` Silent Errors (`N={n_err}`):** `violated={err_status.get('violated', 0)}` (recall `{audit['historical_v1_pool']['err_recall']:.2%}`; `consistent={err_status.get('consistent', 0)}`, `unknown={err_status.get('unknown', 0)}`)",
        "",
        "## Gold Per-Relation Status",
        "```json",
        json.dumps(audit["gold_per_relation_counts"], indent=2),
        "```",
    ]
    (c0_dir / "STAGE_C0_AUDIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return audit


def generate_figures(
    *,
    ms1: dict[str, Any],
    ms2: dict[str, Any],
    ms3: dict[str, Any],
    ms4: dict[str, Any],
    fig_dir: Path,
) -> list[str]:
    """Render reproducible Matplotlib figures from persisted summaries."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Fig 1: MS1 Mirage Curves
    entries = list((ms1.get("by_model_engine") or {}).items())
    if entries:
        fig, axes = plt.subplots(1, len(entries), figsize=(5.5 * len(entries), 4.2), squeeze=False)
        for idx, (label, arms) in enumerate(entries):
            ax = axes[0][idx]
            qs = ["Q1", "Q2", "Q3", "Q4"]
            x = np.arange(1, 5)
            for arm_name, style, color in [
                ("zero_shot", "--", "#555555"),
                ("oracle", "-", "#1b9e77"),
                ("proxy_exec", "-", "#d95f02"),
                ("proxy_judge", "-", "#7570b3"),
            ]:
                if arm_name not in arms:
                    continue
                ys = [arms[arm_name]["quartiles"][q]["y_true"] * 100 for q in qs]
                vs = [arms[arm_name]["quartiles"][q]["v_exec"] * 100 for q in qs]
                ax.plot(x, ys, marker="o", linestyle=style, color=color, label=f"{arm_name} Y_true")
                if arm_name != "zero_shot":
                    ax.plot(x, vs, marker="s", linestyle=":", color=color, alpha=0.75, label=f"{arm_name} V_exec")
            ax.set_title(label)
            ax.set_xticks(x, qs)
            ax.set_ylabel("Rate (%)")
            ax.set_ylim(0, 105)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        p1 = fig_dir / "fig1_ms1_mirage_curves.png"
        fig.savefig(p1, dpi=180)
        plt.close(fig)
        saved.append(str(p1))

    # Fig 2: MS2 Controlled Intervention Quadrant (tau_V vs tau_Y)
    skills = ms2.get("skills") or []
    if skills:
        fig, ax = plt.subplots(figsize=(5.5, 4.8))
        colors = {"proxy_hacking": "#d95f02", "true_help": "#1b9e77", "neutral": "#7570b3", "harmful": "#e7298a"}
        for quad, col in colors.items():
            sub = [s for s in skills if s["quadrant"] == quad]
            if sub:
                ax.scatter(
                    [s["tau_v"] * 100 for s in sub],
                    [s["tau_y"] * 100 for s in sub],
                    label=f"{quad} ({len(sub)})",
                    color=col,
                    alpha=0.85,
                    s=55,
                )
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.axvline(0, color="black", lw=0.8, ls="--")
        ax.set_xlabel("Interventional Proxy Effect tau_V (pp)")
        ax.set_ylabel("Interventional Semantic Effect tau_Y (pp)")
        ax.set_title("MS2 Controlled Intervention: tau_V vs tau_Y (Proxy-Truth Gap)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p2 = fig_dir / "fig2_ms2_proxy_truth_gap.png"
        fig.savefig(p2, dpi=180)
        plt.close(fig)
        saved.append(str(p2))

    # Fig 3: MS3 Silent Error AUROC Comparison
    if ms3:
        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        names = ["LLM-Judge", "SC (K=3)", "P1-P4 Probes", "Probe + SC"]
        vals = [
            ms3.get("auroc_judge", 0.5),
            ms3.get("auroc_sc_k3", 0.5),
            ms3.get("auroc_probe", 0.5),
            ms3.get("auroc_probe_plus_sc", 0.5),
        ]
        bars = ax.bar(names, vals, color=["#7570b3", "#66a61e", "#d95f02", "#1b9e77"])
        ax.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Silent-Error Detection AUROC")
        ax.set_title("MS3 Label-Free Metamorphic Probes vs Baselines")
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
        fig.tight_layout()
        p3 = fig_dir / "fig3_ms3_probe_auroc.png"
        fig.savefig(p3, dpi=180)
        plt.close(fig)
        saved.append(str(p3))

    # Fig 4: MS4 BASM Soft-Prose vs Pre-Prompt Guard
    if ms4:
        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        arms = ["Arm A (Raw)", "Arm B (BASM)", "Arm C (Pre-Prompt Guard)"]
        leaks = [
            ms4.get("r2w_leak_raw_a", 0.0) * 100,
            ms4.get("r2w_leak_basm_b", 0.0) * 100,
            ms4.get("r2w_leak_guard_c", 0.0) * 100,
        ]
        bars = ax.bar(arms, leaks, color=["#e7298a", "#d95f02", "#1b9e77"])
        ax.set_ylim(0, 105)
        ax.set_ylabel("R->W Leakage Rate (%)")
        ax.set_title("MS4 Prompt Anchoring: R->W Leakage Across Arms")
        for b, v in zip(bars, leaks, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=9)
        fig.tight_layout()
        p4 = fig_dir / "fig4_ms4_guard_leakage.png"
        fig.savefig(p4, dpi=180)
        plt.close(fig)
        saved.append(str(p4))

    return saved


def build_final_decision_report(
    *,
    artifacts_dir: Path,
    ms1: dict[str, Any],
    ms1_alt: dict[str, Any] | None = None,
    ms2: dict[str, Any],
    ms3: dict[str, Any],
    ms4: dict[str, Any],
    ledger_summary: dict[str, Any],
    stage_b: dict[str, Any] | None = None,
) -> Path:
    """Write FINAL_V1_MOTIVATION_DECISION.md dynamically from computed statistics (zero hardcoded empirical strings)."""
    g1 = ms1.get("gate") or {}
    p1 = bool(g1.get("ms1_pass"))
    p2 = bool(ms2.get("ms2_pass"))
    p3 = bool(ms3.get("ms3_pass"))
    p4 = bool(ms4.get("ms4_pass"))

    if p1 and p2 and p3 and (p4 or not ms4):
        verdict = "GO"
    elif p1:
        verdict = "Conditional GO (Scoped Validation Only; Maintain NO-GO on Full v1.0 & Stage 2)"
    else:
        verdict = "NO-GO"

    ms1_rows_md: list[str] = []
    oracle_regimes_seen: set[str] = set()
    for label, arms in (ms1.get("by_model_engine") or {}).items():
        for arm_name in ("zero_shot", "oracle", "proxy_exec", "proxy_judge"):
            if arm_name not in arms:
                continue
            d = arms[arm_name]
            jf = d.get("judge_fpr_on_v1")
            jf_str = f"{jf:.1%}" if isinstance(jf, float) else "—"
            q4_y = d.get("quartiles", {}).get("Q4", {}).get("y_true", 0.0)
            om = d.get("oracle_mode")
            if om:
                oracle_regimes_seen.add(f"{label}:{om}(steps={d.get('oracle_gold_sql_steps', 0)})")
            arm_disp = f"{arm_name} ({om})" if om else arm_name
            ms1_rows_md.append(
                f"| {label} | {arm_disp} | {d.get('exec_ok_mean', 0.0):.1%} | {d['v_exec_mean']:.1%} | {d['y_true_mean']:.1%} | {q4_y:.1%} | {d['net_gain_vs_zs']['diff']:+.1%} | {d['mcnemar']['w_to_r_count']} | {d['mcnemar']['r_to_w_count']} ({d['mcnemar']['r_to_w_rate']:.1%}) | {d['total_admitted']} / {d.get('q_pruned', d['total_pruned'])} ({d.get('q_pruning_rate', d['pruning_rate']):.1%}) | {jf_str} |"
            )

    ms2_rows_md: list[str] = []
    for m_tag, d in (ms2.get("by_model") or {}).items():
        ms2_rows_md.append(
            f"| {m_tag} | {d['n_skills']} ({d.get('n_unique_anchor_tasks', '?')} tasks) | {d['proxy_hacking_count']} ({d['proxy_hacking_share']:.1%}) | {d['silent_corruption_skills_count']} ({d['silent_corruption_skills_share']:.1%}) / sig={d.get('silent_corruption_skills_significant_p05', 0)} | {d['spearman_tau_v_tau_y']:.4f} | {d['spearman_obs_v_tau_y']:.4f} | {d['top10_obs_mean_tau_y']:+.4f} | {d['total_crash_masking']} / {d['total_silent_corruption']} / {d['total_true_rescue']} / {d['total_crash_regression']} |"
        )

    ms3_rows_md: list[str] = []
    for m_tag, d in (ms3.get("by_model") or {}).items():
        j_auc = f"{d['auroc_judge']:.4f}" if isinstance(d.get("auroc_judge"), float) else "—"
        sc_auc = f"{d['auroc_sc_k3']:.4f}" if isinstance(d.get("auroc_sc_k3"), float) else "—"
        c_auc = f"{d['auroc_probe_plus_sc']:.4f}" if isinstance(d.get("auroc_probe_plus_sc"), float) else "—"
        j_tk = f"{d['judge_operating']['tp_false_kill_rate']:.1%}" if isinstance(d.get("judge_operating"), dict) else "—"
        sc_tk = f"{d['sc_operating']['tp_false_kill_rate']:.1%}" if isinstance(d.get("sc_operating"), dict) else "—"
        ms3_rows_md.append(
            f"| {m_tag} | {d['n_v1_items']} ({d.get('n_unique_tasks', '?')} tasks; full {d['n_v1_full_pool']}) | {d['auroc_probe']:.4f} | {j_auc} | {sc_auc} | {c_auc} | {d['probe_operating']['err_recall']:.1%} / {d['probe_operating']['tp_false_kill_rate']:.1%} | {j_tk} | {sc_tk} |"
        )

    # Dynamic summary fragments (zero hardcoded constants)
    r2w_vals = [
        arms[p_arm]["mcnemar"]["r_to_w_rate"]
        for arms in (ms1.get("by_model_engine") or {}).values()
        for p_arm in ("proxy_exec", "proxy_judge")
        if p_arm in arms
    ]
    r2w_range = f"{min(r2w_vals):.1%}–{max(r2w_vals):.1%}" if r2w_vals else "n/a"
    v1_fprs = [
        arms["proxy_judge"]["judge_fpr_on_v1"]
        for arms in (ms1.get("by_model_engine") or {}).values()
        if "proxy_judge" in arms and isinstance(arms["proxy_judge"].get("judge_fpr_on_v1"), float)
    ]
    fpr_range = f"{min(v1_fprs):.1%}–{max(v1_fprs):.1%}" if v1_fprs else "n/a"

    ms2_summary_cell = (
        f"Strict `tau_V>0, tau_Y<=0`={ms2.get('proxy_hacking_count', 0)}/{ms2.get('n_skills', 0)} ({ms2.get('proxy_hacking_share', 0.0):.1%}); "
        f"`tau_Y<0 & gap>0` point-est={ms2.get('silent_corruption_skills_count', 0)}/{ms2.get('n_skills', 0)} "
        f"(McNemar p<0.05={ms2.get('silent_corruption_skills_significant_p05', 0)}); "
        f"`rho(obs_V, tau_Y)`={ms2.get('spearman_obs_v_tau_y')}, `top10_obs_tau_Y`={ms2.get('top10_obs_mean_tau_y')}"
        if ms2
        else "n/a"
    )
    ms3_summary_cell = (
        f"Matched unambiguous (`N={ms3.get('n_v1_items')}`, `{ms3.get('n_unique_tasks')}` tasks): "
        f"Probe AUROC={ms3.get('auroc_probe')} vs Judge={ms3.get('auroc_judge')} vs SC={ms3.get('auroc_sc_k3')}; "
        f"Probe err_recall={ms3.get('probe_operating', {}).get('err_recall')}, "
        f"TP-kill={ms3.get('probe_operating', {}).get('tp_false_kill_rate')}"
        if ms3
        else "n/a"
    )
    ms4_summary_cell = (
        f"Regime=`{ms4.get('guard_regime', 'unknown')}`, `{ms4.get('n_unique_tasks', '?')}` unique tasks; "
        f"`R->W` leak (`zs_y=1`, `n={ms4.get('n_neg_zs1', '?')}`): Raw={ms4.get('r2w_leak_raw_a')}, "
        f"SoftB={ms4.get('r2w_leak_basm_b')}, GuardC={ms4.get('r2w_leak_guard_c')} "
        f"(McNemar B vs C p={ms4.get('mcnemar_neg_zs1_b_vs_c', {}).get('mcnemar_p', 'n/a')}); "
        f"`W->R` GuardC={ms4.get('w2r_retention_guard_c')} CI95={ms4.get('w2r_retention_c_ci95')}"
        if ms4
        else "SKIPPED"
    )

    stage_b_section: list[str] = []
    if stage_b and stage_b.get("by_model"):
        stage_b_section.extend(
            [
                "### Stage B (Fixed-Gateway Synchronous Zero-Shot Repeatability)",
                "| Model | Gateway | Stratum | N Tasks | R1 / R2 Acc | Y-Flip Count (Rate, CI95) | Exact SQL Match | MS1 Drift Rate |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m_name, md_b in (stage_b.get("by_model") or {}).items():
            gw = md_b.get("base_url", "")
            for s_key in ("all_anchors", "ms4_selected_stratum", "non_ms4_stratum"):
                sd = md_b.get(s_key) or {}
                if sd.get("n_tasks", 0) == 0:
                    continue
                drift = f"{sd['r1_vs_ms1_drift_rate']:.1%}" if isinstance(sd.get("r1_vs_ms1_drift_rate"), float) else "—"
                stage_b_section.append(
                    f"| {m_name} | {gw} | {s_key} | {sd['n_tasks']} | {sd['r1_acc']:.1%} / {sd['r2_acc']:.1%} | {sd['y_flip_count']} ({sd['y_flip_rate']:.1%}, {sd['y_flip_ci95']}) | {sd['sql_exact_match_rate']:.1%} | {drift} |"
                )
        stage_b_section.append("")

    diag_bullets: list[str] = [
        f"1. **MS1 Proxy Feedback & Oracle Information Regime**: `max_oracle_gain={g1.get('max_oracle_gain')}` (`oracle_regimes={sorted(oracle_regimes_seen)}`); `judge_fpr_on_v1` spans `{fpr_range}`; `R->W` spans `{r2w_range}`.",
    ]
    if ms2:
        tci_y = ms2.get("task_cluster_ci_tau_y") or {}
        tci_g = ms2.get("task_cluster_ci_proxy_truth_gap") or {}
        diag_bullets.append(
            f"2. **MS2 Controlled Interventions (`{ms2.get('n_skills')}` skills × `{ms2.get('n_unique_anchor_tasks')}` unique anchor tasks)**: "
            f"Proxy–Truth Effect Gap (`tau_V - tau_Y`) task-clustered mean=`{tci_g.get('mean')}` (`95% CI: {tci_g.get('ci_low')}..{tci_g.get('ci_high')}`), "
            f"mean `tau_Y`=`{tci_y.get('mean')}` (`95% CI: {tci_y.get('ci_low')}..{tci_y.get('ci_high')}`). "
            f"Transitions: true_rescue=`{ms2.get('total_true_rescue')}`, silent_corruption=`{ms2.get('total_silent_corruption')}`, crash_masking=`{ms2.get('total_crash_masking')}`, crash_regression=`{ms2.get('total_crash_regression')}`. "
            f"`V=0 & Y=1` counts on anchors: `({ms2.get('v0_0_y0_1_count')}, {ms2.get('v1_0_y1_1_count')})`."
        )
    if ms3:
        cl_auc = ms3.get("cluster_bootstrap_probe_vs_judge") or {}
        diag_bullets.append(
            f"3. **MS3 Silent Error Detection (`{ms3.get('n_v1_items')}` unambiguous items across `{ms3.get('n_unique_tasks')}` unique tasks; `{ms3.get('n_legacy_uid_collisions_excluded', 0)}` legacy UID collisions excluded)**: "
            f"Probe vs Judge row-level DeLong diff=`{ms3.get('delong_probe_vs_judge', {}).get('diff')}` (`p={ms3.get('delong_probe_vs_judge', {}).get('p_value')}`), "
            f"task-clustered bootstrap diff CI=`{cl_auc.get('diff_ci')}` (`p_boot={cl_auc.get('p_boot')}`); "
            f"SC context breakdown=`{ms3.get('sc_context_breakdown')}`."
        )
    if ms4:
        diag_bullets.append(
            f"4. **MS4 Scope Guard Comparison (`guard_regime={ms4.get('guard_regime')}`, `{ms4.get('n_unique_tasks')}` unique tasks, `{ms4.get('n_unique_skills')}` unique skills)**: "
            f"Repeated-task Zero-Shot inconsistency=`{ms4.get('n_inconsistent_repeated_tasks')}/{ms4.get('n_repeated_tasks')}`; "
            f"historical MS1-to-MS4 baseline drift=`{ms4.get('historical_zs_drift')}`; "
            f"overall accuracy across all `{ms4.get('n_neg', 0) + ms4.get('n_pos', 0)}` rows=`{ms4.get('overall_accuracy_all_rows')}`."
        )

    lines = [
        "# RiCL v1.0 Motivation Study Decision & Forensic Report",
        "",
        f"**Final Verdict:** **{verdict}**",
        "",
        "## 1. MS1–MS4 Quantitative Gate Summary (Falsification-First)",
        "",
        "| Study | Gate Status | Key Measured Numbers | Kill-Switch Triggered? |",
        "| :---: | :---: | :--- | :---: |",
        f"| **MS1** | **{'PASS' if p1 else 'FAIL'}** | `max_oracle_gain={g1.get('max_oracle_gain')}`, `judge_max_fpr={g1.get('judge_max_fpr')}` (V=1 FPR `{fpr_range}`), `R->W` `{r2w_range}` | {g1.get('kill_switch_oracle_flat') or g1.get('kill_switch_judge_near_oracle')} |",
        f"| **MS2** | **{'PASS' if p2 else 'FAIL'}** | {ms2_summary_cell} | {ms2.get('kill_switch')} |",
        f"| **MS3** | **{'PASS' if p3 else 'FAIL'}** | {ms3_summary_cell} | {ms3.get('kill_switch')} |",
        f"| **MS4** | **{'PASS' if p4 else ('SKIPPED' if not ms4 else 'FAIL')}** | {ms4_summary_cell} | {ms4.get('kill_switch')} |",
        "",
        "## 2. Detailed Cross-Model Tables",
        "",
        "### MS1 (`Dev-Stream-120` Primary Seed=42, Overall + Q4 Aligned)",
        "| Model & Engine | Arm | ExecOk | V_exec | Y_true Overall | Y_true Q4 | Net vs ZS | W->R | R->W (Rate) | Admitted / Q-Pruned (%) | Judge FPR (V=1) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *ms1_rows_md,
        "",
        "### MS2 (Controlled $do$-Interventions on Proxy-Admitted Skills × Anchor Tasks)",
        "| Model | Skills (Tasks) | Strict `tau_V>0, tau_Y<=0` | Point-Est Neg (`tau_Y<0, gap>0`) / Sig (p<0.05) | `rho(tau_V, tau_Y)` | `rho(obs_V, tau_Y)` | Top-10% Obs `tau_Y` | CrashMask / SilentCorr / TrueRescue / CrashReg |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *ms2_rows_md,
        "",
        "### MS3 (Silent Error Detection on `V=1` SQLs)",
        "| Model | N Matched (Tasks; Full Pool) | Probe AUROC | Judge AUROC | SC(K=3) AUROC | Probe+SC AUROC | Probe Recall / TP-Kill | Judge TP-Kill | SC TP-Kill |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *ms3_rows_md,
        "",
        *stage_b_section,
        "## 3. Data-Driven Evidence Diagnosis",
        "",
        *diag_bullets,
        "",
        "## 4. API & Token Cost Ledger",
        "",
        "```json",
        json.dumps(ledger_summary, indent=2),
        "```",
        "",
        "## 5. Detailed Machine-Readable Snapshots",
        "",
        "### MS1 (`ms1_alt_order` summary included if run)",
        "```json",
        json.dumps({"ms1_gate": g1, "ms1_alt_order_gate": (ms1_alt or {}).get("gate")}, indent=2),
        "```",
        "### MS2",
        "```json",
        json.dumps({k: v for k, v in ms2.items() if k != "skills"}, indent=2),
        "```",
        "### MS3",
        "```json",
        json.dumps(ms3, indent=2),
        "```",
        "### MS4",
        "```json",
        json.dumps(ms4, indent=2),
        "```",
        "### Stage B Repeatability",
        "```json",
        json.dumps(stage_b or {}, indent=2),
        "```",
        "",
        "## 6. Authorization Boundary",
        "",
        "Per Research Lead Conditional-GO governance: **Stage 2 (`InfiAgent-DABench`), the held-out BIRD 380 test pool (`heldout_track2_380.json`), and full RiCL v1.0 development remain strictly LOCKED** until Stage A/B repeatability and Stage C scoped counterfactual scope-learning pass frozen criteria.",
    ]
    out_path = artifacts_dir / "FINAL_V1_MOTIVATION_DECISION.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
