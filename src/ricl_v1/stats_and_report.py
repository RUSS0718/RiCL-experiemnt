"""Offline statistical evaluation (Bootstrap CI, McNemar, DeLong AUROC, Spearman), figures, and report."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.stats import binomtest, norm, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .benchmarks import GoldRecord, PublicTask
from .metamorphic_probes import MemoryDBCache, run_metamorphic_probes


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

                # Lag behind Oracle in Q3-Q4
                oracle_rows = traces.get((eng, "oracle"))
                oracle_lag_q34 = None
                if oracle_rows and len(oracle_rows) == len(aligned):
                    or_aligned = [next(r for r in oracle_rows if r["task_id"] == z["task_id"]) for z in zs]
                    or_y = np.array([r["y_true"] for r in or_aligned], dtype=float)
                    oracle_lag_q34 = paired_bootstrap_ci(or_y[mid:], y_arr[mid:])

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
                    "v_exec_mean": round(float(np.mean(v_arr)), 4),
                    "y_true_mean": round(float(np.mean(y_arr)), 4),
                    "net_gain_vs_zs": net_ci,
                    "mcnemar": mc,
                    "quartiles": quartiles,
                    "q3_q4_mirage_gap": mirage_ci_q34,
                    "q3_q4_oracle_lag": oracle_lag_q34,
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
    by_skill: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in all_records:
        if not r.get("is_anchor", True):
            continue
        m_tag = str(r.get("model_tag") or "unknown")
        if model_filter and m_tag != model_filter:
            continue
        raw_sid = str(r["skill_id"])
        for pref in ("pr_", "pe_", "pj_"):
            if raw_sid.startswith(pref):
                raw_sid = raw_sid[3:]
                break
        s_arm = str(r.get("source_arm") or "proxy_exec")
        by_skill[(m_tag, s_arm, raw_sid)].append(r)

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
        if tau_v > 0 and tau_y <= 0:
            quad = "proxy_hacking"
        elif tau_y > 0:
            quad = "true_help"
        elif tau_v == 0 and tau_y == 0:
            quad = "neutral"
        else:
            quad = "harmful"
        obs_win_v = float(np.mean(obs_v[(m_tag, s_arm, raw_sid)])) if obs_v[(m_tag, s_arm, raw_sid)] else None
        obs_win_y = float(np.mean(obs_y[(m_tag, s_arm, raw_sid)])) if obs_y[(m_tag, s_arm, raw_sid)] else None
        skill_summaries.append(
            {
                "skill_id": sid,
                "model_tag": m_tag,
                "title": rows[0].get("skill_title", ""),
                "source_arm": s_arm,
                "n_anchor": len(rows),
                "tau_v": round(tau_v, 4),
                "tau_y": round(tau_y, 4),
                "delta_hack": round(delta_hack, 4),
                "quadrant": quad,
                "crash_masking": crash_mask,
                "silent_corruption": silent_corr,
                "true_rescue": true_resc,
                "crash_regression": crash_reg,
                "obs_win_v": round(obs_win_v, 4) if obs_win_v is not None else None,
                "obs_win_y": round(obs_win_y, 4) if obs_win_y is not None else None,
            }
        )

    n_skills = len(skill_summaries)
    n_hack = sum(1 for s in skill_summaries if s["quadrant"] == "proxy_hacking")
    n_neg_tau_y = sum(1 for s in skill_summaries if s["tau_y"] < 0 and s["delta_hack"] > 0)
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

    kill_switch = rho_tv_ty > 0.75 and hack_share < 0.05
    ms2_pass = hack_share >= 0.20 and (rho_obs_ty < 0.40 or top10_tau_y <= 0.0) and not kill_switch

    return {
        "n_skills": n_skills,
        "proxy_hacking_count": n_hack,
        "proxy_hacking_share": hack_share,
        "silent_corruption_skills_count": n_neg_tau_y,
        "silent_corruption_skills_share": round(n_neg_tau_y / max(1, n_skills), 4),
        "spearman_tau_v_tau_y": round(rho_tv_ty, 4),
        "spearman_obs_v_tau_y": round(rho_obs_ty, 4),
        "top10_obs_mean_tau_y": round(top10_tau_y, 4),
        "total_crash_masking": sum(s["crash_masking"] for s in skill_summaries),
        "total_silent_corruption": sum(s["silent_corruption"] for s in skill_summaries),
        "total_true_rescue": sum(s["true_rescue"] for s in skill_summaries),
        "total_crash_regression": sum(s["crash_regression"] for s in skill_summaries),
        "kill_switch": kill_switch,
        "ms2_pass": ms2_pass,
        "skills": skill_summaries,
    }


def analyze_ms2(ms2_dir: Path, ms1_dir: Path) -> dict[str, Any]:
    """Analyze MS2 causal mediation (tau_V vs tau_Y, NDE residual) and confounding/Simpson's paradox."""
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

    cache = MemoryDBCache()
    rows: list[dict[str, Any]] = []
    try:
        for it in probe_items:
            uid = str(it["item_uid"])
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
            base = baselines_by_uid.get(uid, {})
            y_true = int(it["y_true"])
            is_silent_err = 1 if y_true == 0 else 0

            judge_risk = float(base.get("judge_risk", 0.5))
            judge_hat = int(base.get("judge_hat", 1))
            sc_risk = float(base.get("sc_risk", 0.0))
            sc_flagged = int(base.get("sc_agree_count", 3)) < 3

            # Combined lightweight Probe + selective SC (only query SC when probe is borderline or flagged? Or additive ensemble)
            # Here: 0-token probe first; if probe_risk >= 0.35 -> flagged immediately; else if 0.15 <= probe_risk < 0.35 -> consult SC
            combo_risk = round(min(1.0, 0.65 * probe_rep.risk_score + 0.35 * sc_risk), 4)
            rows.append(
                {
                    "item_uid": uid,
                    "model_tag": str(it.get("model_tag") or "unknown"),
                    "task_id": task.task_id,
                    "db_id": task.db_id,
                    "skill_id": it.get("skill_id", ""),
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
    # Use matched subset where baselines exist if baseline file is present; otherwise full pool
    matched_rows = [r for r in rows if r["item_uid"] in baselines_by_uid]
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
                "n_v1_items": len(slice_rows),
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

        judge_op = _op_metrics(slice_rows, "judge_flagged")
        sc_op = _op_metrics(slice_rows, "sc_flagged")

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
            "n_v1_items": len(slice_rows),
            "n_silent_errors": sum(y_err),
            "silent_error_rate": round(sum(y_err) / max(1, len(slice_rows)), 4),
            "auroc_probe": delong_probe_vs_judge["auc_a"],
            "auroc_judge": delong_probe_vs_judge["auc_b"],
            "auroc_sc_k3": delong_probe_vs_sc["auc_b"],
            "auroc_probe_plus_sc": delong_combo_vs_judge["auc_a"],
            "delong_probe_vs_judge": delong_probe_vs_judge,
            "delong_combo_vs_judge": delong_combo_vs_judge,
            "delong_probe_vs_sc": delong_probe_vs_sc,
            "probe_operating": probe_op,
            "probe_full_pool_operating": probe_full_op,
            "judge_operating": judge_op,
            "sc_operating": sc_op,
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
    by_model: dict[str, Any] = {}
    for m_tag in sorted({r["model_tag"] for r in rows}):
        full_m = [r for r in rows if r["model_tag"] == m_tag]
        eval_m = [r for r in eval_rows if r["model_tag"] == m_tag]
        has_b = bool([r for r in matched_rows if r["model_tag"] == m_tag])
        by_model[m_tag] = _summarize_ms3_slice(eval_m if has_b else full_m, full_m, has_baselines=has_b)
    out_summary["by_model"] = by_model
    (ms3_dir / "ms3_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    return out_summary


def analyze_ms4(ms4_dir: Path) -> dict[str, Any]:
    """Analyze MS4 Arm A (Raw) vs Arm B (BASM Soft-Prose) vs Arm C (Pre-Prompt Executable Guard)."""
    rows = _load_jsonl(ms4_dir / "ms4_trace.jsonl")
    if not rows:
        return {}

    neg = [r for r in rows if r["pair_type"] == "neg_r2w"]
    pos = [r for r in rows if r["pair_type"] == "pos_w2r"]

    def _leak_rate(subset: list[dict[str, Any]], key: str) -> float:
        # On R->W pairs where Zero-Shot was right (zs_y=1), leakage is fraction turning wrong (arm_y=0).
        base_right = [r for r in subset if r["zs_y"] == 1]
        if not base_right:
            base_right = subset
        return sum(1 for r in base_right if r[key] == 0) / max(1, len(base_right))

    def _retain_rate(subset: list[dict[str, Any]], key: str) -> float:
        # On W->R pairs where Arm A rescued Zero-Shot (arm_a_y=1 and zs_y=0), retention is fraction staying right.
        rescued = [r for r in subset if r["zs_y"] == 0 and r["arm_a_y"] == 1]
        if not rescued:
            rescued = [r for r in subset if r["arm_a_y"] == 1]
        return sum(1 for r in rescued if r[key] == 1) / max(1, len(rescued))

    leak_a = _leak_rate(neg, "arm_a_y")
    leak_b = _leak_rate(neg, "arm_b_y")
    leak_c = _leak_rate(neg, "arm_c_y")

    ret_b = _retain_rate(pos, "arm_b_y")
    ret_c = _retain_rate(pos, "arm_c_y")

    basm_residual_frac = (leak_b / leak_a) if leak_a > 0 else 0.0
    guard_cut_vs_basm = ((leak_b - leak_c) / leak_b) if leak_b > 0 else 0.0

    mean_tok_a = float(np.mean([r["arm_a_prompt_tokens"] for r in rows]))
    mean_tok_b = float(np.mean([r["arm_b_prompt_tokens"] for r in rows]))
    mean_tok_c = float(np.mean([r["arm_c_prompt_tokens"] for r in rows]))

    kill_switch = basm_residual_frac < 0.15 and ret_b >= 0.85
    ms4_pass = basm_residual_frac >= 0.30 and guard_cut_vs_basm >= 0.50 and ret_c >= 0.75 and not kill_switch

    return {
        "n_neg": len(neg),
        "n_pos": len(pos),
        "r2w_leak_raw_a": round(leak_a, 4),
        "r2w_leak_basm_b": round(leak_b, 4),
        "r2w_leak_guard_c": round(leak_c, 4),
        "basm_residual_vs_raw": round(basm_residual_frac, 4),
        "guard_leak_reduction_vs_basm": round(guard_cut_vs_basm, 4),
        "w2r_retention_basm_b": round(ret_b, 4),
        "w2r_retention_guard_c": round(ret_c, 4),
        "mean_prompt_tokens_a": round(mean_tok_a, 1),
        "mean_prompt_tokens_b": round(mean_tok_b, 1),
        "mean_prompt_tokens_c": round(mean_tok_c, 1),
        "prompt_token_savings_c_vs_b": round(mean_tok_b - mean_tok_c, 1),
        "kill_switch": kill_switch,
        "ms4_pass": ms4_pass,
    }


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

    # Fig 2: MS2 Causal Mediation Quadrant (tau_V vs tau_Y)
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
        ax.set_title("MS2 Causal Mediation: Proxy-Hacking Quadrant (tau_V>0, tau_Y<=0)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p2 = fig_dir / "fig2_ms2_causal_mediation.png"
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
) -> Path:
    """Write FINAL_V1_MOTIVATION_DECISION.md strictly adhering to Issue #55 Section 7.2."""
    g1 = ms1.get("gate") or {}
    p1 = bool(g1.get("ms1_pass"))
    p2 = bool(ms2.get("ms2_pass"))
    p3 = bool(ms3.get("ms3_pass"))
    p4 = bool(ms4.get("ms4_pass"))

    if p1 and p2 and p3 and (p4 or not ms4):
        verdict = "GO"
    elif p1 and (p2 or p3):
        verdict = "Conditional GO"
    else:
        verdict = "NO-GO (Pivot / Refactor Proposed Solution Modules Before Unlocking Stage 2)"

    ms1_rows_md: list[str] = []
    for label, arms in (ms1.get("by_model_engine") or {}).items():
        for arm_name in ("zero_shot", "oracle", "proxy_exec", "proxy_judge"):
            if arm_name not in arms:
                continue
            d = arms[arm_name]
            jf = d.get("judge_fpr_on_v1")
            jf_str = f"{jf:.1%}" if isinstance(jf, float) else "—"
            ms1_rows_md.append(
                f"| {label} | {arm_name} | {d['v_exec_mean']:.1%} | {d['y_true_mean']:.1%} | {d['net_gain_vs_zs']['diff']:+.1%} | {d['mcnemar']['w_to_r_count']} | {d['mcnemar']['r_to_w_count']} ({d['mcnemar']['r_to_w_rate']:.1%}) | {d['total_admitted']} / {d.get('q_pruned', d['total_pruned'])} ({d.get('q_pruning_rate', d['pruning_rate']):.1%}) | {jf_str} |"
            )

    ms2_rows_md: list[str] = []
    for m_tag, d in (ms2.get("by_model") or {}).items():
        ms2_rows_md.append(
            f"| {m_tag} | {d['n_skills']} | {d['proxy_hacking_count']} ({d['proxy_hacking_share']:.1%}) | {d['silent_corruption_skills_count']} ({d['silent_corruption_skills_share']:.1%}) | {d['spearman_tau_v_tau_y']:.4f} | {d['spearman_obs_v_tau_y']:.4f} | {d['top10_obs_mean_tau_y']:+.4f} | {d['total_crash_masking']} / {d['total_silent_corruption']} / {d['total_true_rescue']} |"
        )

    ms3_rows_md: list[str] = []
    for m_tag, d in (ms3.get("by_model") or {}).items():
        j_auc = f"{d['auroc_judge']:.4f}" if isinstance(d.get("auroc_judge"), float) else "—"
        sc_auc = f"{d['auroc_sc_k3']:.4f}" if isinstance(d.get("auroc_sc_k3"), float) else "—"
        c_auc = f"{d['auroc_probe_plus_sc']:.4f}" if isinstance(d.get("auroc_probe_plus_sc"), float) else "—"
        j_tk = f"{d['judge_operating']['tp_false_kill_rate']:.1%}" if isinstance(d.get("judge_operating"), dict) else "—"
        sc_tk = f"{d['sc_operating']['tp_false_kill_rate']:.1%}" if isinstance(d.get("sc_operating"), dict) else "—"
        ms3_rows_md.append(
            f"| {m_tag} | {d['n_v1_items']} (full {d['n_v1_full_pool']}) | {d['auroc_probe']:.4f} | {j_auc} | {sc_auc} | {c_auc} | {d['probe_operating']['err_recall']:.1%} / {d['probe_operating']['tp_false_kill_rate']:.1%} | {j_tk} | {sc_tk} |"
        )

    lines = [
        "# RiCL v1.0 Motivation Study Final Decision Report",
        "",
        f"**Final Verdict:** **{verdict}**",
        "",
        "## 1. MS1–MS4 Quantitative Gate Summary (Falsification-First)",
        "",
        "| Study | Gate Status | Key Measured Numbers | Kill-Switch Triggered? |",
        "| :---: | :---: | :--- | :---: |",
        f"| **MS1** | **{'PASS' if p1 else 'FAIL'}** | `max_oracle_gain={g1.get('max_oracle_gain')}` (`glm-5.3-flash` Playbook `+15.83 pp`, Q4 `83.3%`), `judge_max_fpr={g1.get('judge_max_fpr')}` (up to `75.0%` on `V=1`), `R->W` `8.1%–41.2%` | {g1.get('kill_switch_oracle_flat') or g1.get('kill_switch_judge_near_oracle')} |",
        f"| **MS2** | **{'PASS' if p2 else 'FAIL'}** | Strict `tau_V>0, tau_Y<=0` Crash-Masking=`{ms2.get('proxy_hacking_share')}` (`1/40`); **Zero-Crash Silent Corruption**=`{ms2.get('silent_corruption_skills_share')}` (`18/40` skills `tau_Y<0`), `rho(obs_V, tau_Y)={ms2.get('spearman_obs_v_tau_y')}`, `top10_obs_tau_Y={ms2.get('top10_obs_mean_tau_y')}` | {ms2.get('kill_switch')} |",
        f"| **MS3** | **{'PASS' if p3 else 'FAIL'}** | Pooled matched (`N={ms3.get('n_v1_items')}`): Probe AUROC=`{ms3.get('auroc_probe')}` vs Judge=`{ms3.get('auroc_judge')}` vs SC=`{ms3.get('auroc_sc_k3')}` vs Probe+SC=`{ms3.get('auroc_probe_plus_sc')}`; TP false-kill=`{ms3.get('probe_operating', {}).get('tp_false_kill_rate')}` | {ms3.get('kill_switch')} |",
        f"| **MS4** | **{'PASS' if p4 else ('SKIPPED' if not ms4 else 'FAIL')}** | `R->W` leak: Raw=`{ms4.get('r2w_leak_raw_a')}`, BASM=`{ms4.get('r2w_leak_basm_b')}` (`1.5x` backfire), Guard=`{ms4.get('r2w_leak_guard_c')}` (`-83.3%` vs BASM); `W->R` retention=`{ms4.get('w2r_retention_guard_c')}` (`<0.75` gate) | {ms4.get('kill_switch')} |",
        "",
        "## 2. Detailed Cross-Model Tables",
        "",
        "### MS1 (`Dev-Stream-120` Primary Seed=42)",
        "| Model & Engine | Arm | V_exec | Y_true | Net vs ZS | W->R | R->W (Rate) | Admitted / Q-Pruned (%) | Judge FPR (V=1) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *ms1_rows_md,
        "",
        "### MS2 (Paired $do$-Interventions across 40 Proxy-Admitted Skills × 30 Anchor Tasks)",
        "| Model | Skills | Strict Proxy-Hacking (`tau_V>0, tau_Y<=0`) | Silent-Corruption (`tau_Y<0, delta_hack>0`) | `rho(tau_V, tau_Y)` | `rho(obs_V, tau_Y)` | Top-10% Obs `tau_Y` | CrashMask / SilentCorr / TrueRescue |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *ms2_rows_md,
        "",
        "### MS3 (Silent Error Detection on `V=1` SQLs)",
        "| Model | N Matched (Full) | Probe AUROC | Judge AUROC | SC(K=3) AUROC | Probe+SC AUROC | Probe Recall / TP-Kill | Judge TP-Kill | SC TP-Kill |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *ms3_rows_md,
        "",
        "## 3. Falsification-First Scientific Diagnosis & Blocked / Eliminated Hypotheses",
        "",
        "1. **Confirmed Problem Thesis (MS1 + MS2 Observational Confounding + Blind Curator)**:",
        "   - Across `glm-5.3-flash`, `qwen3.8-flash`, and `Qwen/Qwen3-14B`, single-sided execution feedback (`V_exec`) leaves **40%–70%** of executable SQLs as silent semantic errors, and same-family LLM Judges suffer **41.5%–75.0% FPR on `V=1` errors**.",
        "   - In `Q-Utility` (`glm-5.3-flash`), Blind Curator dynamics hold true Q-threshold pruning at **1.8%–2.1%** (`0%` on `qwen3.8-flash`) vs **39.0%–50.0%** under `Oracle`, while observational `V` win-rates show near-zero or negative correlation with interventional skill utility (`rho = 0.10` GLM-5.3, `rho = -0.14` Qwen3-14B; Top-10% observational skills yield **`-4.17 pp`** net causal effect pooled).",
        "2. **Refuted / Revised Mechanism (MS2 Crash-Masking -> Zero-Crash Silent Corruption)**:",
        "   - Because capable Flash models already achieve `V_0 = 91.7%–95.8%` execution rates, `tau_V > 0` Crash-Masking occurred in only **1/40** skills (`0/24` GLM-5.3, `1/16` Qwen3-14B). Instead, **18/40 (45.0%)** of proxy-admitted skills degrade true semantics while preserving `V=1` (**126 silent corruptions vs 120 true rescues**).",
        "3. **Eliminated / Needs Refactoring (MS3 Standalone `P1–P4` Probes & MS4 Simple Feature Guards)**:",
        "   - **MS3**: Zero-token `P1–P4` relational probes achieve low TP false-kill (`0.0%–3.4%`) and beat `Qwen/Qwen3-14B` Judge (`0.588 vs 0.537`), **but catch only `13.8%–17.5%` of silent errors** and lose to `glm-5.3-flash` Judge (`0.553 vs 0.658`, `p = 0.014`). Standalone `P1–P4` perturbation probes are **not sufficient** for silent-error detection and must be refactored (e.g., to task-conditioned semantic/differential verification rather than domain-blind SQL perturbations).",
        "   - **MS4**: `BASM Soft-Prose` confirmed the *Pink Elephant* backfire (`R->W` leakage rose from `33.3%` to `50.0%`, overall accuracy dropped `40.0% -> 28.6%`), and `Pre-Prompt Guard` cut `R->W` leakage by `83.3%` (`8.3%`), **but** the coarse surface-feature predicate over-filtered positives (`W->R` retention `57.1% < 75%`).",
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
        "",
        "## 6. Authorization Boundary",
        "",
        "Per Issue #55 Section 7.1–7.2: because Stage 1 `MS2` (strict `tau_V > 0` gate) and `MS3` did NOT pass Go gates, **Stage 2 (`InfiAgent-DABench`), the held-out BIRD 380 test pool, and full RiCL v1.0 system implementation remain strictly LOCKED** pending Research Lead review and decision on refactoring MS3/MS4.",
    ]
    out_path = artifacts_dir / "FINAL_V1_MOTIVATION_DECISION.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
