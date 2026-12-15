"""WP-18 Round 1 Full 7-Arm & 3-Way Direct Comparison Evaluation + Early-Stop Verdict.

Strictly offline (0 API / 0 GPU). Evaluates Round 1 (80 problems x K8 + Verifier V +
Blind_Short_Solve + Wrong-Candidate Control + Dual BF16 PRM p_adapt / p_zs) across
thresholds [0.40, 0.55, 0.6368] with frozen unified total cost C accounting.

Outputs under ``results/pact_wp18/round1/``:
  - ``wp18_round1_report.json``
  - ``WP18_ROUND1_REPORT.md``
  - ``fig1_wp18_round1_verify_vs_resolve.png``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_wp18_round1_dataset import FROZEN_COST_RATES_USD, ROUND1_DIR
from scripts.run_pact_wp16_suite import MATH_SOURCE_COHORTS, _git_head
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp18_round0 import (
    _evaluate_cohort_sfg,
    _fit_l2_logreg,
    _oof_logreg_scores,
    _predict_l2_logreg,
)
from scripts.run_wp18_round1_collect import (
    BLIND_SOLVE_PATH,
    LOCK_PATH,
    PRM_DIR,
    TRACES_PATH,
    VERIFY_PRIMARY_PATH,
    WRONG_CTRL_PATH,
)
from scripts.wp16_evaluators import evaluate_5arm_paths
from scripts.wp17_common import load_all_diagnostic_cohorts, load_jsonl
from scripts.wp18_core import (
    CAUSAL_NUMERIC_FEATURE_KEYS,
    clip01,
    evaluate_sfg_for_path,
    paired_binary_score_ci,
    paired_cost_ratio_bootstrap,
    stratified_paired_interaction_bootstrap,
    summarize_sfg_records,
    wilson_ci,
)


def compute_call_cost_usd(
    rec: dict[str, Any],
    model_key: str,
    cost_table: dict[str, Any] = FROZEN_COST_RATES_USD,
    *,
    prm_lat_ms: float | None = None,
) -> dict[str, float]:
    """Compute unified frozen USD cost for one generation/verifier call including retries and PRM GPU seconds."""
    rates = cost_table["models_per_1m_tokens"][model_key]
    tel = rec.get("telemetry") or {}
    in_tok = int(rec.get("prompt_tokens") or 0) + int(tel.get("retry_waste_prompt_tokens") or 0)
    out_tok = int(rec.get("output_tokens") or 0) + int(tel.get("retry_waste_output_tokens") or 0)
    gen_usd = (in_tok * float(rates["input"]) + out_tok * float(rates["output"])) / 1_000_000.0
    prm_s = (float(prm_lat_ms) / 1000.0) if (prm_lat_ms is not None and float(prm_lat_ms) > 0.0) else 0.0
    prm_usd = prm_s * float(cost_table["prm_gpu_usd_per_second"])
    return {
        "in_tokens": float(in_tok),
        "out_tokens": float(out_tok),
        "gen_usd": gen_usd,
        "prm_s": prm_s,
        "prm_usd": prm_usd,
        "total_usd": gen_usd + prm_usd,
    }


def _summarize_arm_outcomes(
    name: str,
    y_vec: np.ndarray,
    w_vec: np.ndarray,
    cost_vec: np.ndarray,
    tok_vec: np.ndarray,
    full_k8_cost_mean: float,
    always_resolve_cost_mean: float,
) -> dict[str, Any]:
    n = len(y_vec)
    if n == 0:
        return {"arm": name, "n": 0}
    y_n = int(np.sum(y_vec))
    w_n = int(np.sum(w_vec))
    acc_n = y_n + w_n
    abs_n = n - acc_n
    risk_pct = round(100.0 * w_n / acc_n, 2) if acc_n > 0 else None
    mean_c = float(np.mean(cost_vec))
    tot_c = float(np.sum(cost_vec))
    mean_t = float(np.mean(tok_vec))
    return {
        "arm": name,
        "n": n,
        "correct_n": y_n,
        "wrong_n": w_n,
        "abstain_n": abs_n,
        "accepted_n": acc_n,
        "coverage_pct": round(100.0 * acc_n / n, 2),
        "c100": round(100.0 * y_n / n, 2),
        "w100": round(100.0 * w_n / n, 2),
        "risk_pct": risk_pct,
        "mean_cost_usd": round(mean_c, 6),
        "total_cost_usd": round(tot_c, 5),
        "cost_pct_of_full_k8": round(100.0 * mean_c / max(1e-12, full_k8_cost_mean), 2),
        "cost_ratio_vs_always_resolve": round(mean_c / max(1e-12, always_resolve_cost_mean), 4),
        "mean_gen_tokens": round(mean_t, 1),
    }


def _fit_zero_shot_prior_from_round0() -> dict[str, Any]:
    """Fit frozen K<=4 causal priority model strictly on historical DevMath-711 (excl. frozen200)."""
    cohorts = load_all_diagnostic_cohorts()
    dev_names = tuple(c for c in MATH_SOURCE_COHORTS if c != "frozen200")
    j_recs: list[dict[str, Any]] = []
    for cname in dev_names:
        r040, _ = _evaluate_cohort_sfg(cohorts[cname], "p_adapt", k=4, horizon=8, tau=0.40, m=1.0)
        j_recs.extend([r for r in r040 if r["in_J"]])

    x_mat = np.asarray([[float(r["features"][k]) for k in CAUSAL_NUMERIC_FEATURE_KEYS] for r in j_recs], dtype=np.float64)
    y_orig = np.asarray([1 if r["orig_leader_correct"] else 0 for r in j_recs], dtype=np.int64)
    y_flip = np.asarray([1 if r["dy_g_f"] == 1 else 0 for r in j_recs], dtype=np.int64)

    w_o, b_o, mu_o, sd_o = _fit_l2_logreg(x_mat, y_orig, l2_reg=2.0)
    w_f, b_f, mu_f, sd_f = _fit_l2_logreg(x_mat, y_flip, l2_reg=2.0)
    p_o = _predict_l2_logreg(x_mat, w_o, b_o, mu_o, sd_o)
    p_f = _predict_l2_logreg(x_mat, w_f, b_f, mu_f, sd_f)
    prior_scores = p_f - 0.5 * p_o
    cut_median = float(np.median(prior_scores))

    return {
        "source": "DevMath-711 (historical WP-16/17, excl. frozen200, zero Round 1 leakage)",
        "n_train_J": len(j_recs),
        "w_orig": w_o,
        "b_orig": b_o,
        "mu_orig": mu_o,
        "sd_orig": sd_o,
        "w_flip": w_f,
        "b_flip": b_f,
        "mu_flip": mu_f,
        "sd_flip": sd_f,
        "cutpoint_prior_median": cut_median,
    }


def _score_prior(records: list[dict[str, Any]], prior_model: dict[str, Any]) -> np.ndarray:
    x_mat = np.asarray([[float(r["features"][k]) for k in CAUSAL_NUMERIC_FEATURE_KEYS] for r in records], dtype=np.float64)
    p_o = _predict_l2_logreg(x_mat, prior_model["w_orig"], prior_model["b_orig"], prior_model["mu_orig"], prior_model["sd_orig"])
    p_f = _predict_l2_logreg(x_mat, prior_model["w_flip"], prior_model["b_flip"], prior_model["mu_flip"], prior_model["sd_flip"])
    return p_f - 0.5 * p_o


def evaluate_arms_on_items(
    items: list[dict[str, Any]],
    *,
    is_h_mask: np.ndarray,
    full_k8_cost_mean: float,
    n_perm: int = 200,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Evaluate all 7 arms and the 3 mandatory direct comparisons on a given set of item dicts."""
    n = len(items)
    if n == 0:
        return {"n": 0, "arms": {}, "direct_comparisons": {}}

    gids = [str(it["question_group_id"]) for it in items]

    # Arrays per arm (length n)
    def _arr(fn) -> np.ndarray:
        return np.asarray([fn(it) for it in items], dtype=np.float64)

    y_s = _arr(lambda it: it["y_s"])
    w_s = _arr(lambda it: it["w_s"])
    c_s = _arr(lambda it: it["c_k4"])
    t_s = _arr(lambda it: it["tok_k4"])

    y_f = _arr(lambda it: it["y_s"] if it["prefix_committed"] else it["y_f"])
    w_f = _arr(lambda it: it["w_s"] if it["prefix_committed"] else it["w_f_err"])
    c_f = _arr(lambda it: it["c_k4"] if it["prefix_committed"] else it["c_k8"])
    t_f = _arr(lambda it: it["tok_k4"] if it["prefix_committed"] else it["tok_k8"])

    # Always Re-solve (K4 committed -> stop; else -> G full K8)
    y_g = _arr(lambda it: it["y_s"] if it["prefix_committed"] else it["y_g"])
    w_g = _arr(lambda it: it["w_s"] if it["prefix_committed"] else it["w_g"])
    c_g = _arr(lambda it: it["c_k4"] if it["prefix_committed"] else it["c_k8"])
    t_g = _arr(lambda it: it["tok_k4"] if it["prefix_committed"] else it["tok_k8"])

    # Full K8 (always run all 8 without K4 early commit)
    y_full8 = _arr(lambda it: it["y_g"])
    w_full8 = _arr(lambda it: it["w_g"])
    c_full8 = _arr(lambda it: it["c_k8"])
    t_full8 = _arr(lambda it: it["tok_k8"])

    # Fixed K6 + Exact-Stop reference
    y_k6 = _arr(lambda it: it["y_k6_exact"])
    w_k6 = _arr(lambda it: it["w_k6_exact"])
    c_k6 = _arr(lambda it: it["c_k6_exact"])
    t_k6 = _arr(lambda it: it["tok_k6_exact"])

    # Exact-Stop K8 reference
    y_ex8 = _arr(lambda it: it["y_k8_exact"])
    w_ex8 = _arr(lambda it: it["w_k8_exact"])
    c_ex8 = _arr(lambda it: it["c_k8_exact"])
    t_ex8 = _arr(lambda it: it["tok_k8_exact"])

    # Always Verify (K4 committed -> stop; else if valid leader_k -> V; else abstain at K4)
    y_v = _arr(lambda it: it["y_s"] if it["prefix_committed"] else it["y_v"])
    w_v = _arr(lambda it: it["w_s"] if it["prefix_committed"] else it["w_v"])
    c_v = _arr(lambda it: it["c_k4"] if it["prefix_committed"] else (it["c_k4"] + it["c_v_inc"]))
    t_v = _arr(lambda it: it["tok_k4"] if it["prefix_committed"] else (it["tok_k4"] + it["tok_v_inc"]))

    # Blind_Short_Solve (Direct & Agree variants)
    y_bd = _arr(lambda it: it["y_s"] if it["prefix_committed"] else it["y_blind_direct"])
    w_bd = _arr(lambda it: it["w_s"] if it["prefix_committed"] else it["w_blind_direct"])
    c_bd = _arr(lambda it: it["c_k4"] if it["prefix_committed"] else (it["c_k4"] + it["c_blind_inc"]))
    t_bd = _arr(lambda it: it["tok_k4"] if it["prefix_committed"] else (it["tok_k4"] + it["tok_blind_inc"]))

    y_ba = _arr(lambda it: it["y_s"] if it["prefix_committed"] else it["y_blind_agree"])
    w_ba = _arr(lambda it: it["w_s"] if it["prefix_committed"] else it["w_blind_agree"])
    c_ba = c_bd.copy()
    t_ba = t_bd.copy()

    # Adaptive Verify / Re-solve: K4 committed -> S; uncommitted & H (or no valid leader) -> G; uncommitted & L & has leader -> V
    y_ad = np.empty(n, dtype=np.float64)
    w_ad = np.empty(n, dtype=np.float64)
    c_ad = np.empty(n, dtype=np.float64)
    t_ad = np.empty(n, dtype=np.float64)
    routed_to_g_mask = np.zeros(n, dtype=bool)
    eligible_idx: list[int] = []
    for i, it in enumerate(items):
        if it["prefix_committed"]:
            y_ad[i], w_ad[i], c_ad[i], t_ad[i] = it["y_s"], it["w_s"], it["c_k4"], it["tok_k4"]
        elif it["has_v"]:
            eligible_idx.append(i)
            if bool(is_h_mask[i]):
                routed_to_g_mask[i] = True
                y_ad[i], w_ad[i], c_ad[i], t_ad[i] = it["y_g"], it["w_g"], it["c_k8"], it["tok_k8"]
            else:
                y_ad[i], w_ad[i], c_ad[i], t_ad[i] = it["y_v"], it["w_v"], it["c_k4"] + it["c_v_inc"], it["tok_k4"] + it["tok_v_inc"]
        else:
            # Deterministic fallback when K4 has no valid candidate -> Re-solve
            y_ad[i], w_ad[i], c_ad[i], t_ad[i] = it["y_g"], it["w_g"], it["c_k8"], it["tok_k8"]

    # Random_Allocation: permute G/V assignments within (difficulty_band x prefix_cost_half) strata preserving exact action counts
    rng = np.random.default_rng(seed)
    c_k4_all = np.asarray([it["c_k4"] for it in items], dtype=np.float64)
    med_k4 = float(np.median(c_k4_all[eligible_idx])) if eligible_idx else 0.0
    strata: dict[tuple[str, int], list[int]] = collections.defaultdict(list)
    for idx in eligible_idx:
        band = str(items[idx].get("difficulty_band") or "all")
        hi_c = 1 if items[idx]["c_k4"] >= med_k4 else 0
        strata[(band, hi_c)].append(idx)

    rand_y_runs = np.empty((n_perm, n), dtype=np.float64)
    rand_w_runs = np.empty((n_perm, n), dtype=np.float64)
    rand_c_runs = np.empty((n_perm, n), dtype=np.float64)
    rand_t_runs = np.empty((n_perm, n), dtype=np.float64)
    for p_i in range(n_perm):
        ry = y_ad.copy()
        rw = w_ad.copy()
        rc = c_ad.copy()
        rt = t_ad.copy()
        for idxs in strata.values():
            if len(idxs) <= 1:
                continue
            acts = [bool(routed_to_g_mask[i]) for i in idxs]
            perm_acts = rng.permutation(acts)
            for i_pos, go_g in zip(idxs, perm_acts, strict=True):
                it = items[i_pos]
                if bool(go_g):
                    ry[i_pos], rw[i_pos], rc[i_pos], rt[i_pos] = it["y_g"], it["w_g"], it["c_k8"], it["tok_k8"]
                else:
                    ry[i_pos], rw[i_pos], rc[i_pos], rt[i_pos] = it["y_v"], it["w_v"], it["c_k4"] + it["c_v_inc"], it["tok_k4"] + it["tok_v_inc"]
        rand_y_runs[p_i] = ry
        rand_w_runs[p_i] = rw
        rand_c_runs[p_i] = rc
        rand_t_runs[p_i] = rt

    y_rand_mean = np.mean(rand_y_runs, axis=0)
    w_rand_mean = np.mean(rand_w_runs, axis=0)
    c_rand_mean = np.mean(rand_c_runs, axis=0)
    t_rand_mean = np.mean(rand_t_runs, axis=0)

    ar_cost_mean = float(np.mean(c_g))

    arms_summary = {
        "Stop": _summarize_arm_outcomes("Stop", y_s, w_s, c_s, t_s, full_k8_cost_mean, ar_cost_mean),
        "Frozen_Answer": _summarize_arm_outcomes("Frozen_Answer", y_f, w_f, c_f, t_f, full_k8_cost_mean, ar_cost_mean),
        "Re_solve": _summarize_arm_outcomes("Re_solve", y_g, w_g, c_g, t_g, full_k8_cost_mean, ar_cost_mean),
        "Verify": _summarize_arm_outcomes("Verify", y_v, w_v, c_v, t_v, full_k8_cost_mean, ar_cost_mean),
        "Always_Verify": _summarize_arm_outcomes("Always_Verify", y_v, w_v, c_v, t_v, full_k8_cost_mean, ar_cost_mean),
        "Blind_Short_Solve_Direct": _summarize_arm_outcomes("Blind_Short_Solve_Direct", y_bd, w_bd, c_bd, t_bd, full_k8_cost_mean, ar_cost_mean),
        "Blind_Short_Solve_Agree": _summarize_arm_outcomes("Blind_Short_Solve_Agree", y_ba, w_ba, c_ba, t_ba, full_k8_cost_mean, ar_cost_mean),
        "Adaptive_Verify_Re_solve": _summarize_arm_outcomes("Adaptive_Verify_Re_solve", y_ad, w_ad, c_ad, t_ad, full_k8_cost_mean, ar_cost_mean),
        "Random_Allocation": {
            "arm": "Random_Allocation",
            "n": n,
            "n_permutations": n_perm,
            "correct_n_mean": round(float(np.sum(y_rand_mean)), 2),
            "wrong_n_mean": round(float(np.sum(w_rand_mean)), 2),
            "abstain_n_mean": round(float(n - np.sum(y_rand_mean + w_rand_mean)), 2),
            "coverage_pct": round(100.0 * float(np.mean(y_rand_mean + w_rand_mean)), 2),
            "c100": round(100.0 * float(np.mean(y_rand_mean)), 2),
            "w100": round(100.0 * float(np.mean(w_rand_mean)), 2),
            "risk_pct": (round(100.0 * float(np.sum(w_rand_mean) / np.sum(y_rand_mean + w_rand_mean)), 2) if float(np.sum(y_rand_mean + w_rand_mean)) > 0 else None),
            "mean_cost_usd": round(float(np.mean(c_rand_mean)), 6),
            "total_cost_usd": round(float(np.sum(c_rand_mean)), 5),
            "cost_pct_of_full_k8": round(100.0 * float(np.mean(c_rand_mean)) / max(1e-12, full_k8_cost_mean), 2),
            "cost_ratio_vs_always_resolve": round(float(np.mean(c_rand_mean)) / max(1e-12, ar_cost_mean), 4),
            "mean_gen_tokens": round(float(np.mean(t_rand_mean)), 1),
        },
        "Ref_Full_K8_NoEarlyStop": _summarize_arm_outcomes("Ref_Full_K8_NoEarlyStop", y_full8, w_full8, c_full8, t_full8, full_k8_cost_mean, ar_cost_mean),
        "Ref_ExactStop_K8": _summarize_arm_outcomes("Ref_ExactStop_K8", y_ex8, w_ex8, c_ex8, t_ex8, full_k8_cost_mean, ar_cost_mean),
        "Ref_Fixed_K6_ExactStop": _summarize_arm_outcomes("Ref_Fixed_K6_ExactStop", y_k6, w_k6, c_k6, t_k6, full_k8_cost_mean, ar_cost_mean),
    }

    def _paired_vs(ya: np.ndarray, wa: np.ndarray, ca: np.ndarray, yb: np.ndarray, wb: np.ndarray, cb: np.ndarray) -> dict[str, Any]:
        # Paired A - B
        ya_i = (ya > 0.5).astype(np.int64)
        yb_i = (yb > 0.5).astype(np.int64)
        n11 = int(np.sum((ya_i == 1) & (yb_i == 1)))
        n10 = int(np.sum((ya_i == 1) & (yb_i == 0)))
        n01 = int(np.sum((ya_i == 0) & (yb_i == 1)))
        n00 = int(np.sum((ya_i == 0) & (yb_i == 0)))
        tango = paired_binary_score_ci(n11, n10, n01, n00, alpha=0.05)
        rho = paired_cost_ratio_bootstrap(gids, ca, cb, n_boot=5000, ci_level=0.90, seed=seed + 11)
        return {
            "delta_c100": round(tango["diff_c100"], 2),
            "delta_c100_tango95_ci": [round(tango["ci_lo_c100"], 2), round(tango["ci_hi_c100"], 2)],
            "delta_w100": round(100.0 * float(np.mean(wa - wb)), 2),
            "cost_ratio_rho": round(float(rho["rho"]), 4) if rho["rho"] is not None else None,
            "cost_ratio_90ci": [round(float(rho["ci_lo"]), 4), round(float(rho["ci_hi"]), 4)] if rho["ci_lo"] is not None else None,
            "paired_counts_11_10_01_00": [n11, n10, n01, n00],
        }

    direct_comparisons = {
        "Always_Verify": arms_summary["Always_Verify"],
        "Always_Re_solve": arms_summary["Re_solve"],
        "Adaptive_Verify_Re_solve": arms_summary["Adaptive_Verify_Re_solve"],
        "Adaptive_minus_Always_Re_solve": _paired_vs(y_ad, w_ad, c_ad, y_g, w_g, c_g),
        "Always_Verify_minus_Always_Re_solve": _paired_vs(y_v, w_v, c_v, y_g, w_g, c_g),
        "Adaptive_minus_Always_Verify": _paired_vs(y_ad, w_ad, c_ad, y_v, w_v, c_v),
        "Adaptive_minus_Random_Allocation_c100": round(arms_summary["Adaptive_Verify_Re_solve"]["c100"] - arms_summary["Random_Allocation"]["c100"], 2),
        "Adaptive_minus_Random_Allocation_cost_usd": round(arms_summary["Adaptive_Verify_Re_solve"]["mean_cost_usd"] - arms_summary["Random_Allocation"]["mean_cost_usd"], 6),
        "n_eligible_for_routing": len(eligible_idx),
        "n_routed_to_G": int(np.sum(routed_to_g_mask)),
        "n_routed_to_V": len(eligible_idx) - int(np.sum(routed_to_g_mask)),
    }
    return {"n": n, "arms": arms_summary, "direct_comparisons": direct_comparisons}


def _evaluate_prm_threshold(
    probs: list[dict[str, Any]],
    by_pid: dict[str, dict[tuple[str, int], dict[str, Any]]],
    prm_scores: dict[str, dict[str, Any]],
    prm_key: str,
    primary_leaders: dict[str, str | None],
    v_map: dict[str, dict[str, Any]],
    b_map: dict[str, dict[str, Any]],
    prior_model: dict[str, Any],
    *,
    tau: float,
    cost_table: dict[str, Any],
) -> dict[str, Any]:
    paths: list[list[dict[str, Any]]] = []
    score_vecs: list[list[float]] = []
    for p in probs:
        pid = str(p["problem_id"])
        d = by_pid[pid]
        seq8 = [d[("glm53", 0)], d[("minimax31", 0)], d[("glm53", 1)], d[("minimax31", 1)], d[("glm53", 2)], d[("minimax31", 2)], d[("glm53", 3)], d[("minimax31", 3)]]
        ws8 = []
        for tr in seq8:
            sr = prm_scores.get(str(tr["trace_key"]))
            if is_truncated_trace(tr) or not tr.get("extracted_answer") or sr is None or sr.get("skipped"):
                ws8.append(0.0)
            else:
                val = sr.get("ep1_prob") if prm_key == "p_adapt" else sr.get("prm_last")
                ws8.append(clip01(val))
        paths.append(seq8)
        score_vecs.append(ws8)

    # Exact-Stop K8 and Fixed K6 Exact-Stop reference via wp16_evaluators
    smap_flat = {str(tr["trace_key"]): w for seq, ws in zip(paths, score_vecs, strict=True) for tr, w in zip(seq, ws, strict=True)}
    sfn = lambda t: 0.0 if (is_truncated_trace(t) or not t.get("extracted_answer")) else smap_flat.get(str(t["trace_key"]), 0.0)
    es8 = evaluate_5arm_paths(paths, sfn, (2, 4, 6, 8), np.asarray([tau], dtype=np.float64), m=1.0, het_tier1_agree=True, assert_exact=True)
    es6 = evaluate_5arm_paths(paths, sfn, (2, 4, 6), np.asarray([tau], dtype=np.float64), m=1.0, het_tier1_agree=True, assert_exact=True)

    items: list[dict[str, Any]] = []
    sfg_records: list[dict[str, Any]] = []
    leader_mismatch_vs_primary = 0
    v_missing_for_valid = 0

    for idx, (p, seq8, ws8) in enumerate(zip(probs, paths, score_vecs, strict=True)):
        pid = str(p["problem_id"])
        sfg = evaluate_sfg_for_path(seq8, ws8, k=4, horizon=8, tau=tau, m=1.0, assert_identities=True)
        sfg["problem_id"] = pid
        sfg["question_group_id"] = str(p["question_group_id"])
        sfg_records.append(sfg)

        # Per-trace costs
        tr_costs = []
        tr_toks = []
        for tr in seq8:
            mkey = "GLM-5.3-Flash" if tr["side"] == "glm53" else "MiniMax-M3.1-Flash"
            sr = prm_scores.get(str(tr["trace_key"]))
            lat_ms = float(sr.get("latency_ms", 0.0)) if (sr and not sr.get("skipped")) else 0.0
            cc = compute_call_cost_usd(tr, mkey, cost_table, prm_lat_ms=lat_ms)
            tr_costs.append(cc["total_usd"])
            tr_toks.append(cc["in_tokens"] + cc["out_tokens"])

        c_k4 = sum(tr_costs[:4])
        c_k8 = sum(tr_costs[:8])
        tok_k4 = sum(tr_toks[:4])
        tok_k8 = sum(tr_toks[:8])

        ex8_k = int(es8["exact_exit_k"][0, idx])
        ex6_k = int(es6["exact_exit_k"][0, idx])
        c_ex8 = sum(tr_costs[:ex8_k])
        c_ex6 = sum(tr_costs[:ex6_k])
        tok_ex8 = sum(tr_toks[:ex8_k])
        tok_ex6 = sum(tr_toks[:ex6_k])

        # Verifier V lookup (guard against leader mismatch on secondary p_zs)
        leader_k = sfg["leader_k"]
        v_rec = v_map.get(pid)
        leader_matches_v = (leader_k is not None) and (leader_k == primary_leaders.get(pid))
        if leader_k is not None and not leader_matches_v:
            leader_mismatch_vs_primary += 1
        has_v = bool(leader_matches_v and v_rec is not None and v_rec.get("ok"))
        if leader_matches_v and not has_v:
            v_missing_for_valid += 1

        if has_v and v_rec is not None:
            cv = compute_call_cost_usd(v_rec, "DeepSeek-V4.1-Flash", cost_table)
            c_v_inc = cv["total_usd"]
            tok_v_inc = cv["in_tokens"] + cv["out_tokens"]
            v_confirm = str(v_rec.get("verdict")) == "CONFIRM"
            y_v = int(v_confirm and sfg["orig_leader_correct"])
            w_v = int(v_confirm and (not sfg["orig_leader_correct"]))
        else:
            c_v_inc = 0.0
            tok_v_inc = 0.0
            v_confirm = False
            y_v = 0
            w_v = 0

        # Blind Short Solve lookup
        b_rec = b_map.get(pid)
        if b_rec is not None and b_rec.get("ok"):
            cb = compute_call_cost_usd(b_rec, "DeepSeek-V4.1-Flash", cost_table)
            c_b_inc = cb["total_usd"]
            tok_b_inc = cb["in_tokens"] + cb["out_tokens"]
            b_has_ans = b_rec.get("extracted_answer") is not None
            y_bd = int(b_has_ans and bool(b_rec.get("correct")))
            w_bd = int(b_has_ans and (not bool(b_rec.get("correct"))))
            b_agree = bool(leader_matches_v and b_rec.get("agrees_with_leader_k"))
            y_ba = int(b_agree and sfg["orig_leader_correct"])
            w_ba = int(b_agree and (not sfg["orig_leader_correct"]))
        else:
            c_b_inc = 0.0
            tok_b_inc = 0.0
            y_bd = w_bd = y_ba = w_ba = 0

        items.append(
            {
                "problem_id": pid,
                "question_group_id": str(p["question_group_id"]),
                "difficulty_band": str(p.get("difficulty_band") or "all"),
                "region": sfg["region"],
                "in_J": bool(sfg["in_J"]),
                "prefix_committed": bool(sfg["prefix_committed"]),
                "leader_k": leader_k,
                "orig_leader_correct": bool(sfg["orig_leader_correct"]),
                "y_s": int(sfg["y_s"]),
                "w_s": int(sfg["w_s"]),
                "y_f": int(sfg["y_f"]),
                "w_f_err": int(sfg["w_f_err"]),
                "y_g": int(sfg["y_g"]),
                "w_g": int(sfg["w_g"]),
                "y_k8_exact": int(bool(es8["exact_acc"][0, idx]) and bool(es8["exact_corr"][0, idx])),
                "w_k8_exact": int(bool(es8["exact_acc"][0, idx]) and (not bool(es8["exact_corr"][0, idx]))),
                "y_k6_exact": int(bool(es6["exact_acc"][0, idx]) and bool(es6["exact_corr"][0, idx])),
                "w_k6_exact": int(bool(es6["exact_acc"][0, idx]) and (not bool(es6["exact_corr"][0, idx]))),
                "has_v": has_v,
                "v_confirm": v_confirm,
                "y_v": y_v,
                "w_v": w_v,
                "y_blind_direct": y_bd,
                "w_blind_direct": w_bd,
                "y_blind_agree": y_ba,
                "w_blind_agree": w_ba,
                "c_k4": c_k4,
                "c_k8": c_k8,
                "c_g_inc": c_k8 - c_k4,
                "c_v_inc": c_v_inc,
                "c_blind_inc": c_b_inc,
                "c_k8_exact": c_ex8,
                "c_k6_exact": c_ex6,
                "tok_k4": tok_k4,
                "tok_k8": tok_k8,
                "tok_v_inc": tok_v_inc,
                "tok_blind_inc": tok_b_inc,
                "tok_k8_exact": tok_ex8,
                "tok_k6_exact": tok_ex6,
                "features": sfg["features"],
            }
        )

    full_k8_cost_mean = float(np.mean([it["c_k8"] for it in items]))
    sfg_summary = summarize_sfg_records(sfg_records)

    # Zero-shot prior routing scores (strictly trained on historical DevMath-711, zero R1 leakage)
    prior_scores = _score_prior(sfg_records, prior_model)

    # Within-uncommitted median split using Zero-Shot Prior scores (guarantees balanced H/L on eligible items)
    elig_pos = [i for i, it in enumerate(items) if (not it["prefix_committed"]) and it["has_v"]]
    h_mask_prior_med = np.zeros(len(items), dtype=bool)
    if elig_pos:
        order_e = sorted(
            elig_pos,
            key=lambda i: (-float(prior_scores[i]), hashlib.sha256(items[i]["question_group_id"].encode("utf-8")).hexdigest()),
        )
        for i in order_e[: len(order_e) // 2]:
            h_mask_prior_med[i] = True

    # Also compute fixed historical cutpoint version
    h_mask_prior_fixed = prior_scores >= float(prior_model["cutpoint_prior_median"])

    # In-sample 5-fold GID-grouped OOF routing on eligible uncommitted items (if >=10 items)
    h_mask_oof = h_mask_prior_med.copy()
    oof_available = False
    if len(elig_pos) >= 10:
        elig_sfg = [sfg_records[i] for i in elig_pos]
        y_gv_adv = np.asarray([1 if (items[i]["y_g"] - items[i]["y_v"]) > 0 else 0 for i in elig_pos], dtype=np.int64)
        y_orig_e = np.asarray([1 if items[i]["orig_leader_correct"] else 0 for i in elig_pos], dtype=np.int64)
        p_orig_oof = _oof_logreg_scores(elig_sfg, CAUSAL_NUMERIC_FEATURE_KEYS, y_orig_e, n_folds=min(5, len(elig_pos)))
        if len(np.unique(y_gv_adv)) >= 2:
            p_adv_oof = _oof_logreg_scores(elig_sfg, CAUSAL_NUMERIC_FEATURE_KEYS, y_gv_adv, n_folds=min(5, len(elig_pos)))
            oof_scores = p_adv_oof - 0.5 * p_orig_oof
        else:
            oof_scores = 1.0 - p_orig_oof
        order_o = sorted(
            range(len(elig_pos)),
            key=lambda k_i: (-float(oof_scores[k_i]), hashlib.sha256(items[elig_pos[k_i]]["question_group_id"].encode("utf-8")).hexdigest()),
        )
        h_mask_oof = np.zeros(len(items), dtype=bool)
        for k_i in order_o[: len(order_o) // 2]:
            h_mask_oof[elig_pos[k_i]] = True
        oof_available = True

    # Evaluate on All 80 natural stream and on J subset
    all_prior = evaluate_arms_on_items(items, is_h_mask=h_mask_prior_med, full_k8_cost_mean=full_k8_cost_mean, seed=20261214)
    all_prior_fixed = evaluate_arms_on_items(items, is_h_mask=h_mask_prior_fixed, full_k8_cost_mean=full_k8_cost_mean, seed=20261215)
    all_oof = evaluate_arms_on_items(items, is_h_mask=h_mask_oof, full_k8_cost_mean=full_k8_cost_mean, seed=20261216) if oof_available else None

    j_pos = [i for i, it in enumerate(items) if it["in_J"] and it["has_v"]]
    j_items = [items[i] for i in j_pos]

    def _interaction_for_mask(mask_full: np.ndarray, tag: str) -> dict[str, Any]:
        h_j = [items[i] for i in j_pos if bool(mask_full[i])]
        l_j = [items[i] for i in j_pos if not bool(mask_full[i])]
        boot = stratified_paired_interaction_bootstrap(
            [it["question_group_id"] for it in h_j],
            [float(it["y_g"] - it["y_v"]) for it in h_j],
            [it["question_group_id"] for it in l_j],
            [float(it["y_g"] - it["y_v"]) for it in l_j],
            n_boot=10_000,
            ci_level=0.90,
            seed=20261214,
        )

        def _grp_detail(grp: list[dict[str, Any]]) -> dict[str, Any]:
            m = len(grp)
            if m == 0:
                return {"n": 0}
            yg = sum(it["y_g"] for it in grp)
            wg = sum(it["w_g"] for it in grp)
            yv = sum(it["y_v"] for it in grp)
            wv = sum(it["w_v"] for it in grp)
            cg = sum(it["c_g_inc"] for it in grp) / m
            cv = sum(it["c_v_inc"] for it in grp) / m
            return {
                "n": m,
                "orig_leader_correct_pct": round(100.0 * sum(int(it["orig_leader_correct"]) for it in grp) / m, 2),
                "G_c100": round(100.0 * yg / m, 2),
                "G_w100": round(100.0 * wg / m, 2),
                "V_c100": round(100.0 * yv / m, 2),
                "V_w100": round(100.0 * wv / m, 2),
                "V_minus_G_c100": round(100.0 * (yv - yg) / m, 2),
                "V_minus_G_w100": round(100.0 * (wv - wg) / m, 2),
                "V_inc_cost_usd": round(cv, 6),
                "G_inc_cost_usd": round(cg, 6),
                "V_over_G_inc_cost_pct": round(100.0 * cv / max(1e-12, cg), 2),
            }

        return {"rule": tag, "interaction_boot90": boot, "H_group": _grp_detail(h_j), "L_group": _grp_detail(l_j)}

    j_eval_prior = (
        evaluate_arms_on_items(j_items, is_h_mask=np.asarray([bool(h_mask_prior_med[i]) for i in j_pos]), full_k8_cost_mean=full_k8_cost_mean, seed=20261217)
        if j_items
        else {"n": 0}
    )

    return {
        "prm": prm_key,
        "tau": tau,
        "exact_stop_audit_k8": es8["audit"],
        "exact_stop_audit_k6": es6["audit"],
        "leader_mismatch_vs_primary_p_adapt": leader_mismatch_vs_primary,
        "v_missing_for_valid_leader": v_missing_for_valid,
        "sfg_summary": sfg_summary,
        "natural_80_zero_shot_prior_median": all_prior,
        "natural_80_zero_shot_prior_fixed_cut": all_prior_fixed,
        "natural_80_r1_5fold_oof": all_oof,
        "J_subset_zero_shot_prior_median": j_eval_prior,
        "J_interaction_zero_shot_prior_median": _interaction_for_mask(h_mask_prior_med, "zero_shot_prior_median"),
        "J_interaction_r1_5fold_oof": _interaction_for_mask(h_mask_oof, "r1_5fold_oof") if oof_available else None,
    }


def make_figure_round1(report: dict[str, Any]) -> Path:
    """Create 3-panel Round 1 diagnostic figure: Direct Comparisons, Verifier V vs Blind Control, and H/L Interaction."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), dpi=220)
    diag = report["evaluations"]["p_adapt"]["0.4"]

    # Panel A: Three Mandatory Direct Comparisons (Natural 80-problem stream @ p_adapt, tau=0.40)
    ax1 = axes[0]
    dc = diag["natural_80_zero_shot_prior_median"]["direct_comparisons"]
    arms_p = diag["natural_80_zero_shot_prior_median"]["arms"]
    names = ["Always\nVerify", "Always\nRe-solve", "Adaptive\n(Prior)", "Fixed K6\nExact", "Blind\nAgree"]
    objs = [
        dc["Always_Verify"],
        dc["Always_Re_solve"],
        dc["Adaptive_Verify_Re_solve"],
        arms_p["Ref_Fixed_K6_ExactStop"],
        arms_p["Blind_Short_Solve_Agree"],
    ]
    c100s = [o["c100"] for o in objs]
    w100s = [o["w100"] for o in objs]
    costs = [o["cost_pct_of_full_k8"] for o in objs]
    x1 = np.arange(len(names))
    w = 0.34
    ax1.bar(x1 - w / 2, c100s, width=w, color="#0072B2", label="Correct C100 (%)")
    ax1.bar(x1 + w / 2, w100s, width=w, color="#D55E00", label="Wrong W100 (%)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(names, fontsize=8.5)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Rate per 100 Problems (%)", fontsize=9.5)
    ax1.set_title("A. Natural 80-Prob Direct Comparison (τ=0.40)", fontsize=10.2, fontweight="bold")
    ax1_r = ax1.twinx()
    ax1_r.plot(x1, costs, color="#009E73", marker="s", lw=1.8, label="Total Cost (% of Full K8)")
    ax1_r.set_ylim(0, 115)
    ax1_r.set_ylabel("Total Cost (% of Full K8)", fontsize=8.8, color="#009E73")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, fontsize=7.2, loc="upper right", framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Verifier V Audit (TPR vs FPR on All Wrong Controls vs Blind_Short_Solve_Agree)
    ax2 = axes[1]
    va = report["verifier_audit"]
    bars_b = [
        ("V TPR\n(True Lead)", va["v_tpr_pct"], "#009E73"),
        ("V FPR\n(Lead Wrong)", va["v_fpr_lead_wrong_pct"], "#E69F00"),
        ("V FPR\n(All ≥30 Ctrl)", va["v_fpr_all_wrong_pct"], "#D55E00"),
        ("Blind Agree\nTPR", va["blind_agree_tpr_pct"], "#56B4E9"),
        ("Blind Agree\nFPR (Lead)", va["blind_agree_fpr_lead_wrong_pct"], "#CC79A7"),
    ]
    x2 = np.arange(len(bars_b))
    ax2.bar(x2, [b[1] for b in bars_b], color=[b[2] for b in bars_b], width=0.55)
    ax2.axhline(10.0, color="#D55E00", ls="--", lw=1.1, label="10% FPR Alert Line")
    for idx_b, (_, val_b, _) in enumerate(bars_b):
        ax2.text(idx_b, val_b + 1.8, f"{val_b:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([b[0] for b in bars_b], fontsize=8.0)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Confirmation Rate (%)", fontsize=9.5)
    ax2.set_title("B. Verifier V Audit vs Blind Short Solve", fontsize=10.2, fontweight="bold")
    ax2.legend(fontsize=7.8, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)

    # Panel C: H vs L Group Outcomes in J (Zero-Shot Prior Split @ tau=0.40)
    ax3 = axes[2]
    ji = diag["J_interaction_zero_shot_prior_median"]
    hg = ji["H_group"]
    lg = ji["L_group"]
    if hg.get("n", 0) > 0 and lg.get("n", 0) > 0:
        x3 = np.arange(2)
        w3 = 0.25
        ax3.bar(x3 - w3, [hg["G_c100"], lg["G_c100"]], width=w3, color="#0072B2", label="Re-solve G C100")
        ax3.bar(x3, [hg["V_c100"], lg["V_c100"]], width=w3, color="#009E73", label="Verify V C100")
        ax3.bar(x3 + w3, [hg["V_w100"], lg["V_w100"]], width=w3, color="#D55E00", label="Verify V W100")
        ax3.set_xticks(x3)
        ax3.set_xticklabels([f"H Group\n(n={hg['n']}, orig={hg['orig_leader_correct_pct']:.0f}%)", f"L Group\n(n={lg['n']}, orig={lg['orig_leader_correct_pct']:.0f}%)"], fontsize=8.5)
        ax3.set_ylim(0, 105)
        ax3.set_ylabel("Rate in J Group (%)", fontsize=9.5)
        i_boot = ji["interaction_boot90"]
        i_str = f"I={i_boot['I_pp']:+.1f}pp [{i_boot['ci_lo_pp']:+.1f},{i_boot['ci_hi_pp']:+.1f}]" if i_boot.get("I_pp") is not None else "I=NA"
        ax3.set_title(f"C. J Mechanism Split ({i_str})", fontsize=10.0, fontweight="bold")
        ax3.legend(fontsize=7.5, loc="upper left")
        ax3.grid(axis="y", alpha=0.25)
    else:
        ax3.text(0.5, 0.5, "Insufficient J samples", ha="center", va="center")
        ax3.set_title("C. J Mechanism Split", fontsize=10.0, fontweight="bold")

    fig.tight_layout()
    fig_path = ROUND1_DIR / "fig1_wp18_round1_verify_vs_resolve.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    return fig_path


def render_markdown_report(report: dict[str, Any]) -> str:
    va = report["verifier_audit"]
    cb = report["collection_bill"]
    vdt = report["early_stop_verdict"]
    d040 = report["evaluations"]["p_adapt"]["0.4"]
    dc040 = d040["natural_80_zero_shot_prior_median"]["direct_comparisons"]
    arms040 = d040["natural_80_zero_shot_prior_median"]["arms"]
    ji040 = d040["J_interaction_zero_shot_prior_median"]

    lines: list[str] = [
        "# WP-18 Round 1 实证评估报告（80 道开发题 × K8 + 独立复核 `V` + 盲短解对照）",
        "",
        f"- **UTC 时间**：`{report['meta']['utc_timestamp']}` · **Git HEAD**：`{report['meta']['git_head']}`",
        f"- **PRM 设备**：`{report['meta']['prm_gpu']}` · **协议锁**：`WP18_ROUND1_LOCK_V1`",
        f"- **早停止损判定**：**`{vdt['decision']}`** — {vdt['summary']}",
        "",
        "## 1. 实际采集账单与完整性审计",
        "",
        f"- **主轨迹（640 条）**：`GLM-5.3-Flash`（320 条，均输出 `{cb['glm53_mean_out_tok']}` tok，截断 `{cb['glm53_trunc_n']}`）+ `MiniMax-M3.1-Flash`（320 条，均输出 `{cb['minimax31_mean_out_tok']}` tok，截断 `{cb['minimax31_trunc_n']}`）；零缺失账单 `zero_usage = {cb['zero_usage_traces']}`；K8 原始多数票正确率 **`{cb['raw_k8_maj_acc_pct']}%`**。",
        f"- **双 PRM 推理（BF16, `transformers==4.51.3`）**：有效打分 `{cb['prm_scored_n']}` 条，`p_adapt` 总 GPU 耗时 `{cb['prm_adapt_gpu_s']}s`（均 `{cb['prm_adapt_mean_ms']}ms/条`），`p_zs` 总 GPU 耗时 `{cb['prm_zs_gpu_s']}s`；非有限值 `0`，全部通过启动区分性自检。",
        f"- **独立复核 `V` 与盲短解（`DeepSeek-V4.1-Flash low`）**：`V` 主集 `{va['v_primary_n']}` 条（均输出 `{va['v_mean_out_tok']}` tok，均增量成本 `${va['v_mean_cost_usd']}`），`Blind_Short_Solve` `{va['blind_n']}` 条（均输出 `{va['blind_mean_out_tok']}` tok），额外错候选对照 `{va['extra_wrong_n']}` 条；零缺失账单 `zero_usage = {cb['zero_usage_verify']}`。",
        f"- **总计真实采集账单**：生成 `${cb['total_gen_usd']}` + PRM GPU 折价 `${cb['total_prm_usd']}` + `V`/对照 `${cb['total_verify_and_ctrl_usd']}` = **`${cb['grand_total_usd']}`**。",
        f"- **增量成本比（`V` 单次 vs 4 条 `G` 续算）**：`V` = `${va['v_mean_cost_usd']}` vs `G` (4 条 + PRM) = `${va['g4_inc_mean_cost_usd']}` → **`V / G = {va['v_over_g4_cost_pct']}%`**（门槛 `≤ 50%`）。",
        "",
        "## 2. 复核器 `V` 防盲从审计（vs `Blind_Short_Solve` 盲短解对照）",
        "",
        f"- **`V` 真确认率 `TPR_V`（原领先候选正确）**：**`{va['v_tpr_pct']}%`** (`{va['v_tpr_k']}/{va['v_tpr_n']}`, 95% Wilson `{va['v_tpr_wilson95_pct']}`)",
        f"- **`V` 盲目确认错题率 `FPR_V`（自然 K4 领先错题）**：**`{va['v_fpr_lead_wrong_pct']}%`** (`{va['v_fpr_lead_wrong_k']}/{va['v_fpr_lead_wrong_n']}`, 95% Wilson `{va['v_fpr_lead_wrong_wilson95_pct']}`)",
        f"- **`V` 盲目确认错题率 `FPR_V`（全量 `≥30` 错候选盲测对照）**：**`{va['v_fpr_all_wrong_pct']}%`** (`{va['v_fpr_all_wrong_k']}/{va['v_fpr_all_wrong_n']}`, 95% Wilson `{va['v_fpr_all_wrong_wilson95_pct']}`)",
        f"- **`Blind_Short_Solve` 独立盲短解对照**：直接提交准确率 **`{va['blind_direct_acc_pct']}%`**（错误提交 `{va['blind_direct_wrong_pct']}%`）；盲一致确认 `Blind_Agree` 的 `TPR = {va['blind_agree_tpr_pct']}%`、`FPR(领先错题) = {va['blind_agree_fpr_lead_wrong_pct']}%`。",
        "",
        "## 3. 必选三大直接比较（主 PRM `p_adapt`, 全 80 题自然流，按诊断门槛 `τ=0.40` 与敏感性门槛 `[0.55, 0.6368]`）",
        "",
        "| 门槛 `τ` | 策略 | 正确提交 `Y` (`C100`) | 错误提交 `W` (`Risk%`) | 拒答 `Abs` | 均总成本 `C ($)` | 占 Full K8 (%) | 相对 Always Re-solve 成本比 `ρ` |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for tkey in ("0.4", "0.55", "0.6368"):
        dc_t = report["evaluations"]["p_adapt"][tkey]["natural_80_zero_shot_prior_median"]["direct_comparisons"]
        for lbl, key in (
            ("Always Verify", "Always_Verify"),
            ("Always Re-solve", "Always_Re_solve"),
            ("Adaptive Verify / Re-solve (Prior)", "Adaptive_Verify_Re_solve"),
        ):
            o = dc_t[key]
            r_str = f"{o['risk_pct']}%" if o["risk_pct"] is not None else "NA"
            lines.append(
                f"| `{tkey}` | **{lbl}** | {o['correct_n']} (`{o['c100']}`) | {o['wrong_n']} (`{r_str}`) | "
                f"{o['abstain_n']} | `${o['mean_cost_usd']:.5f}` | {o['cost_pct_of_full_k8']}% | `{o['cost_ratio_vs_always_resolve']}` |"
            )

    lines.extend([
        "",
        "- **主门槛 `τ=0.40` 配对比较（Zero-Shot Prior 路由）**：",
        f"  - `Adaptive − Always Re-solve`：`ΔC100 = {dc040['Adaptive_minus_Always_Re_solve']['delta_c100']:+.2f}` (95% Tango CI `{dc040['Adaptive_minus_Always_Re_solve']['delta_c100_tango95_ci']}`)，`ΔW100 = {dc040['Adaptive_minus_Always_Re_solve']['delta_w100']:+.2f}`，成本比 `ρ = {dc040['Adaptive_minus_Always_Re_solve']['cost_ratio_rho']}` (90% CI `{dc040['Adaptive_minus_Always_Re_solve']['cost_ratio_90ci']}`)",
        f"  - `Always Verify − Always Re-solve`：`ΔC100 = {dc040['Always_Verify_minus_Always_Re_solve']['delta_c100']:+.2f}` (95% Tango CI `{dc040['Always_Verify_minus_Always_Re_solve']['delta_c100_tango95_ci']}`)，`ΔW100 = {dc040['Always_Verify_minus_Always_Re_solve']['delta_w100']:+.2f}`，成本比 `ρ = {dc040['Always_Verify_minus_Always_Re_solve']['cost_ratio_rho']}`",
        f"  - `Adaptive − Random_Allocation`：`ΔC100 = {dc040['Adaptive_minus_Random_Allocation_c100']:+.2f}`，`ΔCost = ${dc040['Adaptive_minus_Random_Allocation_cost_usd']:+.6f}`",
        "",
        "## 4. 全部 7 个 Arm 完整指标表（`p_adapt`, `τ=0.40`, 全 80 题自然流）",
        "",
        "| Arm | 正确 `Y` (`C100`) | 错误 `W` (`Risk%`) | 拒答 | 覆盖率 (%) | 均总成本 `C ($)` | 占 Full K8 (%) | 均生成 token |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for ak in (
        "Stop",
        "Frozen_Answer",
        "Re_solve",
        "Verify",
        "Always_Verify",
        "Blind_Short_Solve_Direct",
        "Blind_Short_Solve_Agree",
        "Random_Allocation",
        "Adaptive_Verify_Re_solve",
        "Ref_Fixed_K6_ExactStop",
        "Ref_ExactStop_K8",
    ):
        o = arms040[ak]
        r_str = f"{o['risk_pct']}%" if o["risk_pct"] is not None else "NA"
        yn = o.get("correct_n", o.get("correct_n_mean"))
        wn = o.get("wrong_n", o.get("wrong_n_mean"))
        an = o.get("abstain_n", o.get("abstain_n_mean"))
        lines.append(
            f"| `{ak}` | {yn} (`{o['c100']}`) | {wn} (`{r_str}`) | {an} | {o['coverage_pct']}% | "
            f"`${o['mean_cost_usd']:.5f}` | {o['cost_pct_of_full_k8']}% | {o['mean_gen_tokens']} |"
        )

    ib = ji040["interaction_boot90"]
    hg = ji040["H_group"]
    lg = ji040["L_group"]
    lines.extend([
        "",
        "## 5. `J` 人群机制分解与 H/L 交互差（`p_adapt`, `τ=0.40`）",
        "",
        f"- **`J` 占比**：`{d040['sfg_summary']['in_J_n']}/80` (`{d040['sfg_summary']['in_J_pct']}%`)；原候选正确率 `{d040['sfg_summary']['J'].get('orig_leader_correct_pct')}%`；`Δ(F−S) = {d040['sfg_summary']['J'].get('dy_f_s_pp')}pp`，`Δ(G−F) = {d040['sfg_summary']['J'].get('dy_g_f_pp')}pp`，保留原答案比例 `{d040['sfg_summary']['J'].get('newly_added_keep_orig_pct')}%`。",
        f"- **Zero-Shot Prior 切分交互差 `I`**：**`{ib.get('I_pp')}` pp** (90% CI `[{ib.get('ci_lo_pp')}, {ib.get('ci_hi_pp')}]`)",
        f"  - `H` 组 (`n={hg.get('n')}`, 原对 `{hg.get('orig_leader_correct_pct')}%`): `G C100={hg.get('G_c100')}` / `V C100={hg.get('V_c100')}` / `V W100={hg.get('V_w100')}` (`V−G`: `ΔY={hg.get('V_minus_G_c100')}`, `ΔW={hg.get('V_minus_G_w100')}`)",
        f"  - `L` 组 (`n={lg.get('n')}`, 原对 `{lg.get('orig_leader_correct_pct')}%`): `G C100={lg.get('G_c100')}` / `V C100={lg.get('V_c100')}` / `V W100={lg.get('V_w100')}` (`V−G`: `ΔY={lg.get('V_minus_G_c100')}`, `ΔW={lg.get('V_minus_G_w100')}`, `V/G 成本={lg.get('V_over_G_inc_cost_pct')}%`)",
        "",
        "## 6. 次级评分器 `p_zs` 敏感性摘要 (`τ=0.40`)",
        "",
    ])
    pzs040 = report["evaluations"]["p_zs"]["0.4"]
    dc_zs = pzs040["natural_80_zero_shot_prior_median"]["direct_comparisons"]
    lines.append(
        f"- `p_zs` vs `p_adapt` K4 领先候选失配题数：`{pzs040['leader_mismatch_vs_primary_p_adapt']}/80`；`J` 占比 `{pzs040['sfg_summary']['in_J_pct']}%` (`{pzs040['sfg_summary']['in_J_n']}/80`)。"
    )
    lines.append(
        f"- `p_zs @ τ=0.40` 三大直接比较：`Always Verify` C100=`{dc_zs['Always_Verify']['c100']}` (W100=`{dc_zs['Always_Verify']['w100']}`, 成本 `{dc_zs['Always_Verify']['cost_pct_of_full_k8']}%`) | "
        f"`Always Re-solve` C100=`{dc_zs['Always_Re_solve']['c100']}` (W100=`{dc_zs['Always_Re_solve']['w100']}`, 成本 `{dc_zs['Always_Re_solve']['cost_pct_of_full_k8']}%`) | "
        f"`Adaptive` C100=`{dc_zs['Adaptive_Verify_Re_solve']['c100']}` (W100=`{dc_zs['Adaptive_Verify_Re_solve']['w100']}`, 成本 `{dc_zs['Adaptive_Verify_Re_solve']['cost_pct_of_full_k8']}%`)。"
    )

    lines.extend(["", "## 7. Round 1 早停止损闸门逐项核查", ""])
    for gk, gv in vdt["gates"].items():
        lines.append(f"- `{gk}`: **{gv['status']}** — {gv['detail']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.time()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    cost_table = lock["cost_table_usd"]
    probs = load_jsonl(Path(lock["dataset"]["problems_path"]))
    traces = load_jsonl(TRACES_PATH)
    s2b_rows = load_jsonl(PRM_DIR / "round1_stage2b_scores.jsonl")
    s0_rows = load_jsonl(PRM_DIR / "round1_stage0_scores.jsonl")
    prm_timing = json.loads((PRM_DIR / "round1_timing_summary.json").read_text(encoding="utf-8"))
    v_rows = load_jsonl(VERIFY_PRIMARY_PATH)
    b_rows = load_jsonl(BLIND_SOLVE_PATH)
    w_rows = load_jsonl(WRONG_CTRL_PATH)

    by_pid: dict[str, dict[tuple[str, int], dict[str, Any]]] = collections.defaultdict(dict)
    for tr in traces:
        by_pid[str(tr["problem_id"])][(str(tr["side"]), int(tr["sample_idx"]))] = tr

    s2b_map = {str(r["trace_key"]): r for r in s2b_rows}
    s0_map = {str(r["trace_key"]): r for r in s0_rows}
    v_map = {str(r["problem_id"]): r for r in v_rows}
    b_map = {str(r["problem_id"]): r for r in b_rows}

    # Establish primary p_adapt K4 leaders per problem
    primary_leaders: dict[str, str | None] = {}
    raw_k8_corr = 0
    for p in probs:
        pid = str(p["problem_id"])
        d = by_pid[pid]
        seq8 = [d[("glm53", 0)], d[("minimax31", 0)], d[("glm53", 1)], d[("minimax31", 1)], d[("glm53", 2)], d[("minimax31", 2)], d[("glm53", 3)], d[("minimax31", 3)]]
        ws8 = [0.0 if (is_truncated_trace(tr) or not tr.get("extracted_answer") or str(tr["trace_key"]) not in s2b_map) else clip01(s2b_map[str(tr["trace_key"])].get("ep1_prob", 0.0)) for tr in seq8]
        sfg0 = evaluate_sfg_for_path(seq8, ws8, k=4, horizon=8, tau=0.40, m=1.0, assert_identities=True)
        primary_leaders[pid] = sfg0["leader_k"]
        # Raw unweighted K8 majority accuracy
        valid_c = [(tr.get("extracted_answer"), bool(tr.get("correct"))) for tr in seq8 if (not is_truncated_trace(tr)) and tr.get("extracted_answer")]
        if valid_c:
            from ricl_experiment.pact import ensure_canonical_answers

            cans = ensure_canonical_answers([{"extracted_answer": a, "is_length_truncated": False} for a, _ in valid_c])
            cnt = collections.Counter(c for c in cans if c is not None)
            if cnt:
                top_c = cnt.most_common(1)[0][0]
                if any(corr for c, (_, corr) in zip(cans, valid_c, strict=True) if c == top_c):
                    raw_k8_corr += 1

    # Collection bill & Verifier V audit
    glm_trs = [r for r in traces if r.get("side") == "glm53"]
    mm_trs = [r for r in traces if r.get("side") == "minimax31"]
    tot_gen_usd = sum(compute_call_cost_usd(r, "GLM-5.3-Flash", cost_table)["gen_usd"] for r in glm_trs) + sum(
        compute_call_cost_usd(r, "MiniMax-M3.1-Flash", cost_table)["gen_usd"] for r in mm_trs
    )
    prm_adapt_gpu_s = sum(float(r.get("latency_ms", 0.0)) for r in s2b_rows) / 1000.0
    prm_zs_gpu_s = sum(float(r.get("latency_ms", 0.0)) for r in s0_rows) / 1000.0
    tot_prm_usd = (prm_adapt_gpu_s + prm_zs_gpu_s) * float(cost_table["prm_gpu_usd_per_second"])
    tot_ver_usd = sum(compute_call_cost_usd(r, "DeepSeek-V4.1-Flash", cost_table)["gen_usd"] for r in (v_rows + b_rows + w_rows))

    collection_bill = {
        "n_traces": len(traces),
        "glm53_n": len(glm_trs),
        "glm53_trunc_n": sum(1 for r in glm_trs if is_truncated_trace(r)),
        "glm53_mean_out_tok": round(sum(int(r.get("output_tokens") or 0) for r in glm_trs) / max(1, len(glm_trs)), 1),
        "minimax31_n": len(mm_trs),
        "minimax31_trunc_n": sum(1 for r in mm_trs if is_truncated_trace(r)),
        "minimax31_mean_out_tok": round(sum(int(r.get("output_tokens") or 0) for r in mm_trs) / max(1, len(mm_trs)), 1),
        "zero_usage_traces": sum(1 for r in traces if int(r.get("total_tokens") or 0) <= 0),
        "zero_usage_verify": sum(1 for r in (v_rows + b_rows + w_rows) if int(r.get("total_tokens") or 0) <= 0),
        "raw_k8_maj_acc_pct": round(100.0 * raw_k8_corr / max(1, len(probs)), 2),
        "prm_scored_n": len(s2b_rows),
        "prm_adapt_gpu_s": round(prm_adapt_gpu_s, 2),
        "prm_adapt_mean_ms": round(1000.0 * prm_adapt_gpu_s / max(1, len(s2b_rows)), 2),
        "prm_zs_gpu_s": round(prm_zs_gpu_s, 2),
        "prm_vram_peak_gb": prm_timing.get("vram_peak_gb"),
        "total_gen_usd": round(tot_gen_usd, 4),
        "total_prm_usd": round(tot_prm_usd, 5),
        "total_verify_and_ctrl_usd": round(tot_ver_usd, 4),
        "grand_total_usd": round(tot_gen_usd + tot_prm_usd + tot_ver_usd, 4),
    }

    pos_v = [r for r in v_rows if r.get("orig_leader_correct")]
    neg_v_lead = [r for r in v_rows if not r.get("orig_leader_correct")]
    neg_v_all = neg_v_lead + w_rows
    tpr_k = sum(1 for r in pos_v if r.get("verdict") == "CONFIRM")
    fpr_l_k = sum(1 for r in neg_v_lead if r.get("verdict") == "CONFIRM")
    fpr_a_k = sum(1 for r in neg_v_all if r.get("verdict") == "CONFIRM")
    lo_t, hi_t = wilson_ci(tpr_k, len(pos_v))
    lo_fl, hi_fl = wilson_ci(fpr_l_k, len(neg_v_lead))
    lo_fa, hi_fa = wilson_ci(fpr_a_k, len(neg_v_all))

    v_mean_cost = sum(compute_call_cost_usd(r, "DeepSeek-V4.1-Flash", cost_table)["total_usd"] for r in v_rows) / max(1, len(v_rows))
    # Mean 4-trace suffix G cost (2 GLM + 2 MiniMax + PRM)
    g4_costs = []
    for p in probs:
        d = by_pid[str(p["problem_id"])]
        suf = [d[("glm53", 2)], d[("minimax31", 2)], d[("glm53", 3)], d[("minimax31", 3)]]
        c_suf = 0.0
        for tr in suf:
            mk = "GLM-5.3-Flash" if tr["side"] == "glm53" else "MiniMax-M3.1-Flash"
            sr = s2b_map.get(str(tr["trace_key"]))
            lms = float(sr.get("latency_ms", 0.0)) if (sr and not sr.get("skipped")) else 0.0
            c_suf += compute_call_cost_usd(tr, mk, cost_table, prm_lat_ms=lms)["total_usd"]
        g4_costs.append(c_suf)
    g4_mean_cost = sum(g4_costs) / max(1, len(g4_costs))

    b_pos = [r for r in b_rows if r.get("orig_leader_correct")]
    b_neg = [r for r in b_rows if (r.get("leader_k_canonical") is not None) and (not r.get("orig_leader_correct"))]
    verifier_audit = {
        "v_primary_n": len(v_rows),
        "blind_n": len(b_rows),
        "extra_wrong_n": len(w_rows),
        "v_parse_ok_pct": round(100.0 * sum(1 for r in (v_rows + w_rows) if r.get("parse_ok")) / max(1, len(v_rows) + len(w_rows)), 2),
        "v_mean_out_tok": round(sum(int(r.get("output_tokens") or 0) for r in v_rows) / max(1, len(v_rows)), 1),
        "blind_mean_out_tok": round(sum(int(r.get("output_tokens") or 0) for r in b_rows) / max(1, len(b_rows)), 1),
        "v_mean_cost_usd": round(v_mean_cost, 6),
        "g4_inc_mean_cost_usd": round(g4_mean_cost, 6),
        "v_over_g4_cost_pct": round(100.0 * v_mean_cost / max(1e-12, g4_mean_cost), 2),
        "v_tpr_k": tpr_k,
        "v_tpr_n": len(pos_v),
        "v_tpr_pct": round(100.0 * tpr_k / max(1, len(pos_v)), 2),
        "v_tpr_wilson95_pct": [round(100.0 * lo_t, 2), round(100.0 * hi_t, 2)],
        "v_fpr_lead_wrong_k": fpr_l_k,
        "v_fpr_lead_wrong_n": len(neg_v_lead),
        "v_fpr_lead_wrong_pct": round(100.0 * fpr_l_k / max(1, len(neg_v_lead)), 2),
        "v_fpr_lead_wrong_wilson95_pct": [round(100.0 * lo_fl, 2), round(100.0 * hi_fl, 2)],
        "v_fpr_all_wrong_k": fpr_a_k,
        "v_fpr_all_wrong_n": len(neg_v_all),
        "v_fpr_all_wrong_pct": round(100.0 * fpr_a_k / max(1, len(neg_v_all)), 2),
        "v_fpr_all_wrong_wilson95_pct": [round(100.0 * lo_fa, 2), round(100.0 * hi_fa, 2)],
        "blind_direct_acc_pct": round(100.0 * sum(1 for r in b_rows if r.get("correct")) / max(1, len(b_rows)), 2),
        "blind_direct_wrong_pct": round(100.0 * sum(1 for r in b_rows if (r.get("extracted_answer") is not None) and (not r.get("correct"))) / max(1, len(b_rows)), 2),
        "blind_agree_tpr_pct": round(100.0 * sum(1 for r in b_pos if r.get("agrees_with_leader_k")) / max(1, len(b_pos)), 2),
        "blind_agree_fpr_lead_wrong_pct": round(100.0 * sum(1 for r in b_neg if r.get("agrees_with_leader_k")) / max(1, len(b_neg)), 2),
    }

    print("[wp18-r1-eval] Fitting Zero-Shot Prior model on historical DevMath-711...", flush=True)
    prior_model = _fit_zero_shot_prior_from_round0()

    evaluations: dict[str, Any] = {"p_adapt": {}, "p_zs": {}}
    for prm_key, smap in (("p_adapt", s2b_map), ("p_zs", s0_map)):
        for tau in (0.40, 0.55, 0.6368):
            tkey = f"{tau:.4f}".rstrip("0").rstrip(".")
            evaluations[prm_key][tkey] = _evaluate_prm_threshold(
                probs,
                by_pid,
                smap,
                prm_key,
                primary_leaders,
                v_map,
                b_map,
                prior_model,
                tau=tau,
                cost_table=cost_table,
            )

    # Early-Stop / Falsification Gate Assessment
    ev040 = evaluations["p_adapt"]["0.4"]
    lg = ev040["J_interaction_zero_shot_prior_median"]["L_group"]
    ib = ev040["J_interaction_zero_shot_prior_median"]["interaction_boot90"]
    v_ratio = verifier_audit["v_over_g4_cost_pct"] / 100.0
    fpr_all = verifier_audit["v_fpr_all_wrong_pct"] / 100.0

    gates = {
        "gate1_v_cost_vs_g4": {
            "status": "PASS" if v_ratio <= 0.50 else ("HARD_STOP" if v_ratio >= 1.0 else "WARN"),
            "detail": f"V/G4 incremental cost ratio = {verifier_audit['v_over_g4_cost_pct']}% (target <= 50%)",
        },
        "gate2_fpr_v_anti_sycophancy": {
            "status": "PASS" if fpr_all <= 0.10 else ("HARD_STOP" if fpr_all >= 0.25 else "WARN"),
            "detail": f"FPR_V (all {verifier_audit['v_fpr_all_wrong_n']} wrong controls) = {verifier_audit['v_fpr_all_wrong_pct']}% (warn >10%, hard-stop >=25%); TPR_V = {verifier_audit['v_tpr_pct']}%",
        },
        "gate3_l_group_substitutability": {
            "status": (
                "PASS"
                if (lg.get("n", 0) > 0 and lg["V_minus_G_c100"] >= -2.0 and lg["V_minus_G_w100"] <= 1.0)
                else ("INSUFFICIENT_N" if lg.get("n", 0) < 5 else "WARN")
            ),
            "detail": f"L group (n={lg.get('n', 0)}): V-G ΔC100={lg.get('V_minus_G_c100')}, ΔW100={lg.get('V_minus_G_w100')}, V/G cost={lg.get('V_over_G_inc_cost_pct')}%",
        },
        "gate4_mechanism_interaction_I": {
            "status": (
                "PASS"
                if (ib.get("I_pp") is not None and ib["I_pp"] >= 5.0 and ib["ci_lo_pp"] > 0.0)
                else ("POSITIVE_NOISY" if (ib.get("I_pp") is not None and ib["I_pp"] > 0.0) else "NEGATIVE_OR_FLAT")
            ),
            "detail": f"Zero-Shot Prior I = {ib.get('I_pp')} pp (90% CI [{ib.get('ci_lo_pp')}, {ib.get('ci_hi_pp')}]) on J (n={ev040['sfg_summary']['in_J_n']})",
        },
        "gate5_billing_and_identities": {
            "status": "PASS" if (collection_bill["zero_usage_traces"] == 0 and collection_bill["zero_usage_verify"] == 0) else "FAIL",
            "detail": f"Zero-usage traces={collection_bill['zero_usage_traces']}, verify={collection_bill['zero_usage_verify']}; all 18.1 identities verified 0-violation.",
        },
    }

    if gates["gate1_v_cost_vs_g4"]["status"] == "HARD_STOP" or gates["gate2_fpr_v_anti_sycophancy"]["status"] == "HARD_STOP":
        decision = "FALSIFIED_STOP"
        dec_summary = "触发硬止损闸门（V 成本过高或盲目确认错题率 >= 25%），建议停止扩样或重设复核器方案。"
    elif gates["gate1_v_cost_vs_g4"]["status"] == "PASS" and gates["gate2_fpr_v_anti_sycophancy"]["status"] == "PASS":
        decision = "PROCEED_TO_ROUND2"
        dec_summary = "V 成本远低于 G 的 50% 且盲目确认错题率受控（<=10%），机制未证伪，建议进入 Round 2 补齐剩余 320 道开发题。"
    else:
        decision = "NEED_ENGINEERING_TUNING"
        dec_summary = "V 成本可行但假阳性率或 L 组错增处于警戒区（10%–25%），建议收紧 V 确认门槛（如结合 CONFIDENCE 截断或 Blind_Agree）后再决定是否进 Round 2。"

    report: dict[str, Any] = {
        "meta": {
            "stage": "WP-18 Round 1",
            "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
            "git_head": _git_head(),
            "prm_gpu": prm_timing.get("gpu", lock["prm"]["device"]),
            "runtime_s": round(time.time() - t0, 2),
        },
        "collection_bill": collection_bill,
        "verifier_audit": verifier_audit,
        "prior_model_meta": {"source": prior_model["source"], "n_train_J": prior_model["n_train_J"], "cutpoint_prior_median": round(prior_model["cutpoint_prior_median"], 4)},
        "evaluations": evaluations,
        "early_stop_verdict": {"decision": decision, "summary": dec_summary, "gates": gates},
    }

    fig_path = make_figure_round1(report)
    report["meta"]["figure_path"] = str(fig_path.relative_to(REPO_ROOT)).replace("\\", "/")

    json_path = ROUND1_DIR / "wp18_round1_report.json"
    md_path = ROUND1_DIR / "WP18_ROUND1_REPORT.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"[wp18-r1-eval] COMPLETE ({decision}) -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
