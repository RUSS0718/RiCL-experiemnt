"""WP-18 §18.1 Offline Mainline Audit & WP-19 T5 Preliminary Simulation (60% Mainline Track).

Strictly offline (0 API / 0 GPU) and strictly read-only on historical baselines.
Reuses 18.0 unified ``v2_online`` clustering + symbolic v2 grading (with full Hard-201 refs).

Covers:
  - 18.1-A: Exact-Stop (2->4->6->8 and 2->4->6) invariance, token & USD net saving vs VoteLock/Full-K8,
            RTX 4080S verifier breakeven analysis, and 5 structural counterexamples.
  - 18.1-B: Primary comparison Full-PACT (2->4->6->8) [Fixed40(H=8)] vs Fixed_K6_ExactStop (2->4->6)
            [Fixed40(H=6)] under joint M=80, alpha=delta=0.10, 0.65x K8 budget cap (+ alpha=0.15 &
            0.55x..unconstrained sensitivity, plus M=40 sensitivity), along with all 7 baselines,
            within-stratum shuffle ablation (v2_online consistent), iso-cost upper concave hull,
            and 20 GID splits across disjoint cohorts (DevMath-711 excl. frozen200, GPQA-Diamond,
            and Pooled-Math-911 listed strictly separately).
  - 18.1-C: Strict separation of Table C1 (jointly-feasible pairs only) vs Table C2 (overall
            availability with mutually exclusive failure labels), exact binomial scaling M=1/40/80,
            and vectorized 10,000-rep T5 preliminary simulation across (N_cal, N_eval).

Outputs under ``results/pact_wp18/stage18_1_offline/``:
  - ``stage18_1_mainline_offline_report.json``
  - ``STAGE18_1_MAINLINE_OFFLINE_REPORT.md``
  - ``fig_18_1_mainline_frontier.png``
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
import math
import sys
import time
from functools import cache
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact.math_equivalence import online_prefix_cluster_answers
from scripts.build_wp18_round1_dataset import FROZEN_COST_RATES_USD
from scripts.run_pact_p0_frontier import _interpolate_isocost_ref, _monotone_upper_concave_hull
from scripts.run_pact_stage0_redteam import _split_group_ids_50_50
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp18_18_2_sfpg_offline import _load_round1_dev_pools, _prepare_graded_math_pool
from scripts.run_wp18_round1_collect import PRM_DIR as R1_PRM_DIR
from scripts.run_wp18_round1_eval import compute_call_cost_usd
from scripts.wp16_evaluators import (
    calibrate_and_eval_arm,
    eval_modern_baselines_paths,
    evaluate_5arm_paths,
    make_static_ltt_tensors,
    prefix_decisions_safe,
)
from scripts.wp16_experiments import _clipped_sfn, _extract_paths_and_gids
from scripts.wp17_common import load_all_diagnostic_cohorts, load_jsonl, sha256_file
from scripts.wp18_core import (
    WP18_OUT_ROOT,
    clip01,
    exact_binomial_cert_pass_prob,
    fixed40_taus,
    paired_binary_score_ci,
    paired_cost_ratio_bootstrap,
)

OUT_DIR = WP18_OUT_ROOT / "stage18_1_offline"
LTT_DELTA = 0.10
RTX4080S_PRM_MS = 187.5
ALPHAS = (0.10, 0.15)
BUDGET_FRACS: tuple[float | None, ...] = (0.55, 0.65, 0.75, 0.85, None)
N_GID_SPLITS = 20
SHUFFLE_REPS = 30
SIM_REPS = 10_000
SIM_CHUNK = 500
BOOT_REPS = 20_000
JOINT_SIM_CONFIGS: tuple[tuple[int, int], ...] = (
    (355, 356),
    (400, 800),
    (700, 1200),
    (1000, 1400),
    (1400, 1600),
)

CANDIDATE_MIXTURE_WEIGHTS: tuple[tuple[float, float, float, float], ...] = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
    (0.5, 0.5, 0.0, 0.0),
    (0.5, 0.0, 0.5, 0.0),
    (0.4, 0.0, 0.0, 0.6),
    (0.0, 0.7, 0.3, 0.0),
    (0.0, 0.5, 0.5, 0.0),
    (0.0, 0.7, 0.0, 0.3),
    (0.0, 0.5, 0.0, 0.5),
    (0.0, 0.3, 0.0, 0.7),
    (0.0, 0.0, 0.5, 0.5),
    (0.25, 0.25, 0.25, 0.25),
    (0.2, 0.4, 0.2, 0.2),
    (0.3, 0.4, 0.2, 0.1),
    (0.1, 0.5, 0.2, 0.2),
    (0.1, 0.2, 0.4, 0.3),
    (0.1, 0.2, 0.2, 0.5),
)


def _budget_key(bfrac: float | None) -> str:
    return "unconstrained" if bfrac is None else f"{bfrac:.2f}x"


def _make_group_split_positions(gids: list[str], seed: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Return (cal_pos, eval_pos) with zero question_group_id leakage across halves."""
    if seed is None:
        cal_gids, eval_gids = _split_group_ids_50_50(gids)
    else:
        ordered = sorted(
            set(gids),
            key=lambda g: hashlib.sha256(f"{seed}::{g}".encode()).hexdigest(),
        )
        mid = max(1, min(len(ordered) - 1, len(ordered) // 2))
        cal_gids, eval_gids = ordered[:mid], ordered[mid:]
    cal_set = set(cal_gids)
    eval_set = set(eval_gids)
    cal_pos = np.asarray([i for i, g in enumerate(gids) if g in cal_set], dtype=np.int64)
    eval_pos = np.asarray([i for i, g in enumerate(gids) if g in eval_set], dtype=np.int64)
    return cal_pos, eval_pos


def _score_fn_from_graded_paths(paths: list[list[dict[str, Any]]], scores: list[list[float]]):
    smap = {
        str(t["trace_key"]): float(w)
        for seq, ws in zip(paths, scores, strict=True)
        for t, w in zip(seq, ws, strict=True)
    }
    return lambda tr: 0.0 if (tr.get("skip_prm") or is_truncated_trace(tr)) else clip01(smap.get(str(tr["trace_key"]), 0.0))


def _section_18_1_a(
    cohorts: dict[str, dict[str, Any]],
    pools: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Run 18.1-A: Exact-Stop vs VoteLock vs Full, K=6 marginal value, RTX4080S / USD net saving, 5 counterexamples."""
    by_cohort: dict[str, Any] = {}
    for cname, pdata in pools.items():
        paths = pdata["paths"]
        sfn = pdata["sfn"]
        cost_fn = pdata.get("trace_cost_fn")
        taus_sub = np.asarray([0.40, 0.6368], dtype=np.float64)

        r248 = evaluate_5arm_paths(
            paths, sfn, (2, 4, 8), taus_sub, m=1.0, het_tier1_agree=True,
            assert_exact=True, cluster_mode="v2_online", trace_cost_fn=cost_fn,
        )
        r2468 = evaluate_5arm_paths(
            paths, sfn, (2, 4, 6, 8), taus_sub, m=1.0, het_tier1_agree=True,
            assert_exact=True, cluster_mode="v2_online", trace_cost_fn=cost_fn,
        )
        r6_246 = evaluate_5arm_paths(
            paths, sfn, (2, 4, 6), taus_sub, m=1.0, het_tier1_agree=True,
            assert_exact=True, cluster_mode="v2_online", trace_cost_fn=cost_fn,
        )

        # Zero-mismatch assertions across H=8 (2,4,6,8), (2,4,8), and H=6 (2,4,6)
        for lbl, res in (("248", r248), ("2468", r2468), ("246_k6", r6_246)):
            au = res["audit"]
            tot_mis = int(au["exact_acc_mismatch"]) + int(au["exact_ans_mismatch"]) + int(au["exact_corr_mismatch"])
            if tot_mis != 0:
                raise AssertionError(f"18.1-A Exact-Stop mismatch on {cname} ({lbl}): {au}")

        tau_rows: dict[str, Any] = {}
        mean_tok_tr = float(np.mean([int(t.get("total_tokens", 0)) for seq in paths for t in seq[:8]]))
        for ti, tv in enumerate((0.40, 0.6368)):
            tot_f8 = max(1.0, float(np.sum(r2468["full_tok"][ti])))
            tot_f6 = max(1.0, float(np.sum(r6_246["full_tok"][ti])))
            tok_sav_248 = 100.0 * (1.0 - float(np.sum(r248["exact_tok"][ti])) / tot_f8)
            tok_sav_2468 = 100.0 * (1.0 - float(np.sum(r2468["exact_tok"][ti])) / tot_f8)
            tok_sav_k6 = 100.0 * (1.0 - float(np.sum(r6_246["exact_tok"][ti])) / tot_f6)
            vote_sav_2468 = 100.0 * (1.0 - float(np.sum(r2468["vote_tok"][ti])) / tot_f8)
            rec_pp = 100.0 * float(np.sum(r2468["recovered_tok"][ti])) / tot_f8
            del_pp = 100.0 * float(np.sum(r2468["delayed_tok"][ti])) / tot_f8
            net_vs_vote_pp = tok_sav_2468 - vote_sav_2468
            if abs(net_vs_vote_pp - (rec_pp - del_pp)) > 0.05:
                raise AssertionError(f"Recovered - Delayed identity drift on {cname} tau={tv}")

            avg_k_ex8 = float(np.mean(r2468["exact_exit_k"][ti]))
            avg_k_ex6 = float(np.mean(r6_246["exact_exit_k"][ti]))

            # Verifier breakeven & RTX 4080S / ratio sensitivity (matching wp16_experiments eq)
            tok_ratio_ex8 = float(np.sum(r2468["exact_tok"][ti])) / tot_f8
            breakeven_cv_cg = (1.0 - tok_ratio_ex8) * 8.0 / max(1e-6, avg_k_ex8)
            net_by_ratio = {
                str(ratio): round(100.0 * (1.0 - (tok_ratio_ex8 + ratio * (avg_k_ex8 / 8.0))), 2)
                for ratio in (0.002, 0.02, 0.10, 0.25)
            }

            row: dict[str, Any] = {
                "tau": tv,
                "k6_marginal_gain_pp": round(tok_sav_2468 - tok_sav_248, 2),
                "exact_k8_tok_saving_pct": round(tok_sav_2468, 2),
                "vote_k8_tok_saving_pct": round(vote_sav_2468, 2),
                "net_tok_diff_exact_minus_vote_pp": round(net_vs_vote_pp, 2),
                "recovered_tok_pct": round(rec_pp, 2),
                "delayed_tok_pct": round(del_pp, 2),
                "exact_k8_avg_calls": round(avg_k_ex8, 3),
                "exact_k8_call_saving_pct": round(100.0 * (1.0 - avg_k_ex8 / 8.0), 2),
                "exact_k6_tok_saving_pct": round(tok_sav_k6, 2),
                "exact_k6_avg_calls": round(avg_k_ex6, 3),
                "exact_k6_tok_vs_full_k8_pct": round(100.0 * (float(np.sum(r6_246["exact_tok"][ti])) / tot_f8), 2),
                "exact_k8_c100": round(100.0 * float(np.mean(r2468["exact_acc"][ti] & r2468["exact_corr"][ti])), 2),
                "exact_k6_c100": round(100.0 * float(np.mean(r6_246["exact_acc"][ti] & r6_246["exact_corr"][ti])), 2),
                "breakeven_cv_over_cg_negative_net_saving": round(breakeven_cv_cg, 4),
                "net_saving_vs_unverified_k8_by_cv_cg_pct": net_by_ratio,
            }

            if cost_fn is not None:
                c_f8 = max(1e-12, float(np.sum(r2468["full_cost"][ti])))
                c_ex8 = float(np.sum(r2468["exact_cost"][ti]))
                c_v8 = float(np.sum(r2468["vote_cost"][ti]))
                c_ex6 = float(np.sum(r6_246["exact_cost"][ti]))
                row["usd_billing"] = {
                    "full_k8_total_usd": round(c_f8, 5),
                    "exact_k8_total_usd": round(c_ex8, 5),
                    "vote_k8_total_usd": round(c_v8, 5),
                    "exact_k6_total_usd": round(c_ex6, 5),
                    "exact_k8_usd_saving_pct": round(100.0 * (1.0 - c_ex8 / c_f8), 2),
                    "vote_k8_usd_saving_pct": round(100.0 * (1.0 - c_v8 / c_f8), 2),
                    "exact_k6_usd_vs_full_k8_pct": round(100.0 * (c_ex6 / c_f8), 2),
                }
            else:
                has_lat = all("latency_s" in t for seq in paths[: min(5, len(paths))] for t in seq[:8])
                if has_lat:
                    mean_lat = float(np.mean([float(t.get("latency_s", 0.0)) for seq in paths for t in seq[:8]]))
                    prm_s = RTX4080S_PRM_MS / 1000.0
                    wall_sav = 100.0 * (1.0 - (avg_k_ex8 * (mean_lat + prm_s)) / max(1e-9, 8.0 * (mean_lat + prm_s)))
                    row["rtx4080s_wall_saving_pct"] = round(wall_sav, 2)
            tau_rows[f"tau_{tv}"] = row

        by_cohort[cname] = {
            "n": len(paths),
            "mean_tok_per_trace": round(mean_tok_tr, 1),
            "exact_stop_mismatches": 0,
            "thresholds": tau_rows,
        }

    # 5 Structural Counterexamples under 18.0 v2_online
    dev_p = pools["DevMath-711"]
    low_tau = 0.30
    cutoff_low = 9.0 * low_tau
    res_low = evaluate_5arm_paths(
        dev_p["paths"], dev_p["sfn"], (2, 4, 6, 8), np.asarray([low_tau]), m=1.0,
        het_tier1_agree=True, assert_exact=True, cluster_mode="v2_online",
    )
    assert res_low["audit"]["exact_acc_mismatch"] + res_low["audit"]["exact_ans_mismatch"] == 0
    naive_early_mis = 0
    w_ge_t_unlocked = 0
    for idx, seq in enumerate(dev_p["paths"]):
        seq8 = seq[:8]
        ws = [0.0 if (t.get("skip_prm") or is_truncated_trace(t)) else clip01(dev_p["sfn"](t)) for t in seq8]
        raws = [None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"]) for t in seq8]
        cans8 = online_prefix_cluster_answers(raws)
        term_masses: dict[str, float] = {}
        for tr, ca, wv in zip(seq8, cans8, ws, strict=True):
            if (not is_truncated_trace(tr)) and (ca is not None) and (not tr.get("skip_prm")):
                term_masses[ca] = term_masses.get(ca, 0.0) + wv
        term_win = max(term_masses, key=lambda c: term_masses[c]) if term_masses else None
        for k in (2, 4, 6):
            masses: dict[str, float] = {}
            for tr, ca, wv in zip(seq8[:k], cans8[:k], ws[:k], strict=True):
                if (not is_truncated_trace(tr)) and (ca is not None) and (not tr.get("skip_prm")):
                    masses[ca] = masses.get(ca, 0.0) + wv
            if not masses:
                continue
            win = max(masses, key=lambda c: masses[c])
            locked, act = prefix_decisions_safe(masses, 8 - k, cutoff_low)
            if masses[win] >= cutoff_low and (not locked):
                w_ge_t_unlocked += 1
                assert act == "continue"
                if win != term_win:
                    naive_early_mis += 1
                    break

    # Counterexamples 2..5
    tie_locked, tie_act = prefix_decisions_safe({"A": 2.0, "B": 2.0}, remaining=2, cutoff=1.8)
    assert (not tie_locked) and (tie_act == "continue")

    _rcl_locked, rcl_act = prefix_decisions_safe({"A1": 1.0, "A2": 1.0}, remaining=4, cutoff=5.5)
    assert rcl_act == "reject" and (1.0 + 1.0 + 4 * 0.9 >= 5.5)

    _upd_locked, upd_act = prefix_decisions_safe({"A": 5.8}, remaining=2, cutoff=5.5)
    assert upd_act == "answer" and (5.8 * 0.5 < 5.5)

    ce_seq = [{"extracted_answer": "42", "correct": True, "total_tokens": 100, "is_length_truncated": False, "skip_prm": False, "id": i, "trace_key": f"ce_{i}"} for i in range(8)]
    ce_w = [0.94, 0.94, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ce_res = evaluate_5arm_paths([ce_seq], lambda t: ce_w[t["id"]], (2, 4, 8), np.asarray([0.75]), m=0.5, het_tier1_agree=True, assert_exact=True, cluster_mode="v2_online")
    c_f = float(ce_res["full_tok"][0, 0])
    c_a = float(ce_res["ans_tok"][0, 0])
    c_p = float(ce_res["rej_tok"][0, 0])
    c_exact = float(ce_res["exact_tok"][0, 0])
    assert c_a < c_f and c_p < c_f and c_exact == c_p

    counterexamples = {
        "1_low_threshold_T_le_H_over_2": {
            "cohort": "DevMath-711",
            "tau": low_tau,
            "cutoff_T": round(cutoff_low, 4),
            "exact_stop_mismatches": 0,
            "w_ge_t_unlocked_events": w_ge_t_unlocked,
            "naive_unlocked_early_answer_mismatches": naive_early_mis,
        },
        "2_exact_tie_stays_unlocked": {"locked": tie_locked, "action": tie_act},
        "3_non_lemma1_recluster_break": {"prefix_action": rcl_act, "merged_terminal_mass": 5.6, "cutoff": 5.5},
        "4_score_update_renorm_break": {"prefix_action": upd_act, "renormed_terminal_mass": 2.9, "cutoff": 5.5},
        "5_overlap_ans_rej_vs_exact_tok": {"full_tok": c_f, "ans_only_tok": c_a, "rej_only_tok": c_p, "exact_tok": c_exact},
    }
    return {"cohorts": by_cohort, "counterexamples": counterexamples}


def _arm_status_eval(
    acc_m: np.ndarray,
    corr_m: np.ndarray,
    tok_m: np.ndarray,
    cal_pos: np.ndarray,
    eval_pos: np.ndarray,
    alpha: float,
    *,
    n_hypotheses: int,
    b_cal: float | None,
    b_eval: float | None,
) -> dict[str, Any]:
    ev = calibrate_and_eval_arm(
        acc_m[:, cal_pos], corr_m[:, cal_pos], tok_m[:, cal_pos],
        acc_m[:, eval_pos], corr_m[:, eval_pos], tok_m[:, eval_pos],
        (alpha,), n_hypotheses=n_hypotheses, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True,
    )[alpha]
    certified = bool(ev["certified"])
    within_eval = True if b_eval is None else bool(ev["mean_tok"] <= b_eval + 1e-6)
    ev_acc = np.asarray(ev["ev_acc"], dtype=bool)
    ev_corr = np.asarray(ev["ev_corr"], dtype=bool)
    n_acc = int(np.sum(ev_acc))
    n_corr = int(np.sum(ev_acc & ev_corr))
    n_eval = len(eval_pos)

    if certified:
        if within_eval:
            status = "FEASIBLE" if n_acc > 0 else "ZERO_SUBMIT"
        else:
            status = "EVAL_OVER_BUDGET"
    else:
        if b_cal is None:
            status = "UNCERTIFIED_RISK"
        else:
            ev_unc = calibrate_and_eval_arm(
                acc_m[:, cal_pos], corr_m[:, cal_pos], tok_m[:, cal_pos],
                acc_m[:, eval_pos], corr_m[:, eval_pos], tok_m[:, eval_pos],
                (alpha,), n_hypotheses=n_hypotheses, delta=LTT_DELTA, budget_cap=None, free_uncertified=True,
            )[alpha]
            status = "CAL_BUDGET_INFEASIBLE" if ev_unc["certified"] else "UNCERTIFIED_RISK"

    return {
        "status": status,
        "feasible": bool(certified and within_eval),
        "certified": certified,
        "within_eval": within_eval,
        "chosen_idx": int(ev["chosen_idx"]),
        "c100": round(100.0 * n_corr / max(1, n_eval), 2),
        "coverage_pct": round(100.0 * n_acc / max(1, n_eval), 2),
        "risk_pct": round(100.0 * (n_acc - n_corr) / n_acc, 2) if n_acc > 0 else None,
        "mean_tok": round(float(ev["mean_tok"]), 1),
        "n_acc": n_acc,
        "ev_y": (ev_acc & ev_corr).copy(),
        "ev_tok": np.asarray(tok_m[ev["chosen_idx"], eval_pos], dtype=np.float64) if ev["chosen_idx"] >= 0 else np.zeros(n_eval, dtype=np.float64),
    }


def _sample_random_ks_by_gid(gids: list[str], probs_by_k: tuple[float, float, float, float], seed: int) -> np.ndarray:
    ks_choices = (2, 4, 6, 8)
    rng = np.random.default_rng(seed)
    gid_k = {g: int(rng.choice(ks_choices, p=probs_by_k)) for g in sorted(set(gids))}
    return np.asarray([gid_k[g] for g in gids], dtype=np.int32)


def _assemble_k_tensors(k_tensors: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]], ks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_n, n_p = k_tensors[8][0].shape
    acc = np.zeros((t_n, n_p), dtype=bool)
    corr = np.zeros((t_n, n_p), dtype=bool)
    tok = np.zeros((t_n, n_p), dtype=np.float64)
    for k_val, (am, cm, tm) in k_tensors.items():
        mask = ks == k_val
        if np.any(mask):
            acc[:, mask] = am[:, mask]
            corr[:, mask] = cm[:, mask]
            tok[:, mask] = tm[:, mask]
    return acc, corr, tok


def _uniform_mixture_for_budget(bfrac: float | None) -> tuple[float, float, float, float]:
    if bfrac is None:
        return (0.0, 0.0, 0.0, 1.0)
    if abs(bfrac - 0.55) < 1e-6:
        return (0.0, 0.80, 0.20, 0.0)
    if abs(bfrac - 0.65) < 1e-6:
        return (0.0, 0.70, 0.0, 0.30)
    if abs(bfrac - 0.75) < 1e-6:
        return (0.0, 0.50, 0.0, 0.50)
    return (0.0, 0.30, 0.0, 0.70)


def _select_pilot_mixture(
    k_tensors: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    gids: list[str],
    pilot_pos: np.ndarray,
    alpha: float,
    b_cal: float | None,
    seed: int,
) -> tuple[float, float, float, float]:
    best_sc = (-1, -1, -1.0)
    best_w = CANDIDATE_MIXTURE_WEIGHTS[0]
    g_pilot = [gids[int(i)] for i in pilot_pos]
    for idx_w, w in enumerate(CANDIDATE_MIXTURE_WEIGHTS):
        ks_full = _sample_random_ks_by_gid(g_pilot, w, seed + 17 * idx_w)
        # map gid -> k across whole array
        gid_map = {g: int(k) for g, k in zip(g_pilot, ks_full, strict=True)}
        ks_all = np.asarray([gid_map.get(g, 8) for g in gids], dtype=np.int32)
        am, cm, tm = _assemble_k_tensors(k_tensors, ks_all)
        ev = calibrate_and_eval_arm(
            am[:, pilot_pos], cm[:, pilot_pos], tm[:, pilot_pos],
            am[:, pilot_pos], cm[:, pilot_pos], tm[:, pilot_pos],
            (alpha,), n_hypotheses=40, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True,
        )[alpha]
        within = True if b_cal is None else bool(ev["mean_tok"] <= b_cal + 1e-6)
        sc = (1 if ev["certified"] else 0, 1 if within else 0, float(ev["correct_per_100"]))
        if sc > best_sc:
            best_sc = sc
            best_w = w
    return best_w


def _precompute_pool_tensors(
    paths: list[list[dict[str, Any]]],
    sfn,
    cluster_mode: str,
) -> dict[str, Any]:
    taus_h8 = np.asarray(fixed40_taus(horizon=8, m=1.0), dtype=np.float64)
    taus_h6 = np.asarray(fixed40_taus(horizon=6, m=1.0), dtype=np.float64)
    taus_h4 = np.asarray(fixed40_taus(horizon=4, m=1.0), dtype=np.float64)
    taus_h2 = np.asarray(fixed40_taus(horizon=2, m=1.0), dtype=np.float64)

    res_h8 = evaluate_5arm_paths(paths, sfn, (2, 4, 6, 8), taus_h8, m=1.0, het_tier1_agree=True, assert_exact=True, cluster_mode=cluster_mode)
    res_h6 = evaluate_5arm_paths(paths, sfn, (2, 4, 6), taus_h6, m=1.0, het_tier1_agree=True, assert_exact=True, cluster_mode=cluster_mode)
    res_h4 = evaluate_5arm_paths(paths, sfn, (2, 4), taus_h4, m=1.0, het_tier1_agree=True, assert_exact=True, cluster_mode=cluster_mode)
    res_h2 = evaluate_5arm_paths(paths, sfn, (2,), taus_h2, m=1.0, het_tier1_agree=True, assert_exact=True, cluster_mode=cluster_mode)

    k_tensors_h8: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k_hor in (2, 4, 6, 8):
        if k_hor == 8:
            k_tensors_h8[8] = (res_h8["exact_acc"], res_h8["exact_corr"], res_h8["exact_tok"])
        else:
            rk = evaluate_5arm_paths(
                paths, sfn, tuple(range(2, k_hor + 1, 2)), taus_h8, m=1.0,
                het_tier1_agree=True, assert_exact=True, cluster_mode=cluster_mode,
            )
            k_tensors_h8[k_hor] = (rk["exact_acc"], rk["exact_corr"], rk["exact_tok"])

    mod = eval_modern_baselines_paths(paths, sfn, (2, 4, 6, 8), m=1.0, cluster_mode=cluster_mode)
    re_acc, re_corr, re_tok = make_static_ltt_tensors(
        mod["reas"]["has"], mod["reas"]["corr"], mod["reas"]["conf"], mod["reas"]["tok"], taus_h8
    )
    dt = mod["dual_thr"]

    return {
        "cluster_mode": cluster_mode,
        "taus_h8": taus_h8,
        "taus_h6": taus_h6,
        "taus_h4": taus_h4,
        "taus_h2": taus_h2,
        "Full_PACT": (res_h8["pact_acc"], res_h8["pact_corr"], res_h8["pact_tok"]),
        "Full_PACT_exit_k": res_h8["pact_exit_k"],
        "Fixed_K8_ExactStop": (res_h8["exact_acc"], res_h8["exact_corr"], res_h8["exact_tok"]),
        "Full_K8": (res_h8["full_acc"], res_h8["full_corr"], res_h8["full_tok"]),
        "Fixed_K6_ExactStop": (res_h6["exact_acc"], res_h6["exact_corr"], res_h6["exact_tok"]),
        "Fixed_K4_ExactStop": (res_h4["exact_acc"], res_h4["exact_corr"], res_h4["exact_tok"]),
        "Fixed_K2_ExactStop": (res_h2["exact_acc"], res_h2["exact_corr"], res_h2["exact_tok"]),
        "k_tensors_h8": k_tensors_h8,
        "ReASC_LTT": (re_acc, re_corr, re_tok),
        "DualThr_LTT": (dt["acc"], dt["corr"], dt["tok"], len(dt["pairs"])),
        "full_k8_tok_vec": res_h8["full_tok"][0],
    }


def _eval_split_cell(
    tens: dict[str, Any],
    gids: list[str],
    srcs: list[str],
    cal_pos: np.ndarray,
    eval_pos: np.ndarray,
    alpha: float,
    bfrac: float | None,
    split_seed: int,
    *,
    run_shuffle: bool = False,
) -> dict[str, Any]:
    full_k8_vec = tens["full_k8_tok_vec"]
    b_cal = None if bfrac is None else float(bfrac) * float(np.mean(full_k8_vec[cal_pos]))
    b_eval = None if bfrac is None else float(bfrac) * float(np.mean(full_k8_vec[eval_pos]))

    # Joint primary pair (M=80)
    pact_m80 = _arm_status_eval(*tens["Full_PACT"], cal_pos, eval_pos, alpha, n_hypotheses=80, b_cal=b_cal, b_eval=b_eval)
    k6_m80 = _arm_status_eval(*tens["Fixed_K6_ExactStop"], cal_pos, eval_pos, alpha, n_hypotheses=80, b_cal=b_cal, b_eval=b_eval)

    # Single-family M=40 benchmark suite (including Full_PACT and all 7 baselines)
    arms_m40: dict[str, dict[str, Any]] = {}
    for aname in ("Full_PACT", "Fixed_K6_ExactStop", "Fixed_K4_ExactStop", "Fixed_K8_ExactStop", "Full_K8", "ReASC_LTT"):
        arms_m40[aname] = _arm_status_eval(*tens[aname], cal_pos, eval_pos, alpha, n_hypotheses=40, b_cal=b_cal, b_eval=b_eval)
    dt_acc, dt_corr, dt_tok, dt_nh = tens["DualThr_LTT"]
    arms_m40["DualThr_LTT"] = _arm_status_eval(dt_acc, dt_corr, dt_tok, cal_pos, eval_pos, alpha, n_hypotheses=dt_nh, b_cal=b_cal, b_eval=b_eval)

    # Random-K Uniform (Full N_cal)
    w_unif = _uniform_mixture_for_budget(bfrac)
    ks_unif = _sample_random_ks_by_gid(gids, w_unif, 1000 + split_seed)
    ru_acc, ru_corr, ru_tok = _assemble_k_tensors(tens["k_tensors_h8"], ks_unif)
    arms_m40["RandomK_Uniform_FullNcal"] = _arm_status_eval(ru_acc, ru_corr, ru_tok, cal_pos, eval_pos, alpha, n_hypotheses=40, b_cal=b_cal, b_eval=b_eval)

    # Random-K Pilot-Disjoint (split cal_pos 50/50 by GID into pilot + cal2)
    cal_gids_arr = [gids[int(i)] for i in cal_pos]
    p_rel, c2_rel = _make_group_split_positions(cal_gids_arr, 500 + split_seed)
    pilot_pos = cal_pos[p_rel]
    cal2_pos = cal_pos[c2_rel]
    w_pil = _select_pilot_mixture(tens["k_tensors_h8"], gids, pilot_pos, alpha, b_cal, 2000 + split_seed)
    ks_pil = _sample_random_ks_by_gid(gids, w_pil, 3000 + split_seed)
    rp_acc, rp_corr, rp_tok = _assemble_k_tensors(tens["k_tensors_h8"], ks_pil)
    arms_m40["RandomK_PilotDisjoint"] = _arm_status_eval(rp_acc, rp_corr, rp_tok, cal2_pos, eval_pos, alpha, n_hypotheses=40, b_cal=b_cal, b_eval=b_eval)

    # Iso-cost Upper Concave Hull on eval_pos (built from certified K2/K4/K6/K8 Exact-Stop)
    hull_pts = [("ABSTAIN_0", 0.0, 0.0)]
    for hk, kname in ((2, "Fixed_K2_ExactStop"), (4, "Fixed_K4_ExactStop"), (6, "Fixed_K6_ExactStop"), (8, "Fixed_K8_ExactStop")):
        eh = _arm_status_eval(*tens[kname], cal_pos, eval_pos, alpha, n_hypotheses=40, b_cal=None, b_eval=None)
        if eh["certified"]:
            hull_pts.append((f"Exact_K{hk}", float(eh["mean_tok"]), float(eh["c100"] / 100.0)))
    hull = _monotone_upper_concave_hull(hull_pts)
    pact_c100_m40 = arms_m40["Full_PACT"]["c100"] if arms_m40["Full_PACT"]["feasible"] else None
    if arms_m40["Full_PACT"]["feasible"]:
        hull_l, hull_r, _hu_tok, hu_c = _interpolate_isocost_ref(float(arms_m40["Full_PACT"]["mean_tok"]), hull)
        hull_c100 = round(100.0 * float(hu_c), 2)
        hull_delta = round(float(pact_c100_m40 - hull_c100), 2) if pact_c100_m40 is not None else None
        hull_label = f"{hull_l}–{hull_r}"
    else:
        hull_c100, hull_delta, hull_label = None, None, "PACT_INFEASIBLE"

    # Optional v2_online-consistent Within-Stratum Shuffle Ablation (under M=80 chosen_idx)
    shuf_info = None
    if run_shuffle and pact_m80["feasible"] and pact_m80["chosen_idx"] >= 0:
        t_idx = pact_m80["chosen_idx"]
        orig_ks = np.asarray(tens["Full_PACT_exit_k"][t_idx, eval_pos], dtype=np.int32)
        strata: dict[str, list[int]] = collections.defaultdict(list)
        for pos_i, ev_i in enumerate(eval_pos):
            strata[str(srcs[int(ev_i)])].append(pos_i)
        k_t = tens["k_tensors_h8"]
        shuf_c100s = []
        rng = np.random.default_rng(7700 + split_seed)
        for _ in range(SHUFFLE_REPS):
            s_ks = orig_ks.copy()
            for idxs in strata.values():
                if len(idxs) > 1:
                    perm = rng.permutation(len(idxs))
                    arr = s_ks[idxs]
                    s_ks[idxs] = arr[perm]
            correct_sum = 0
            for pos_i, ev_i in enumerate(eval_pos):
                kv = int(s_ks[pos_i])
                am, cm, _tm = k_t[kv]
                if bool(am[t_idx, int(ev_i)] and cm[t_idx, int(ev_i)]):
                    correct_sum += 1
            shuf_c100s.append(100.0 * correct_sum / max(1, len(eval_pos)))
        shuf_mean = round(float(np.mean(shuf_c100s)), 2)
        shuf_info = {
            "pact_m80_c100": pact_m80["c100"],
            "shuffled_mean_c100": shuf_mean,
            "matching_value_delta_c100": round(pact_m80["c100"] - shuf_mean, 2),
        }

    # Joint paired metrics (only valid when BOTH feasible; stored cleanly either way)
    joint_feas = bool(pact_m80["feasible"] and k6_m80["feasible"])
    eval_gids = [gids[int(i)] for i in eval_pos]
    yp = pact_m80["ev_y"].astype(np.int64)
    yk = k6_m80["ev_y"].astype(np.int64)
    n11 = int(np.sum((yp == 1) & (yk == 1)))
    n10 = int(np.sum((yp == 1) & (yk == 0)))
    n01 = int(np.sum((yp == 0) & (yk == 1)))
    n00 = int(np.sum((yp == 0) & (yk == 0)))
    tango = paired_binary_score_ci(n11, n10, n01, n00, alpha=0.05)
    rho = paired_cost_ratio_bootstrap(eval_gids, pact_m80["ev_tok"], k6_m80["ev_tok"], n_boot=10_000 if split_seed < 0 else 1000, ci_level=0.95, seed=9000 + split_seed)

    return {
        "b_cal": round(b_cal, 1) if b_cal is not None else None,
        "b_eval": round(b_eval, 1) if b_eval is not None else None,
        "primary_M80": {
            "Full_PACT": {k: v for k, v in pact_m80.items() if k not in ("ev_y", "ev_tok")},
            "Fixed_K6_ExactStop": {k: v for k, v in k6_m80.items() if k not in ("ev_y", "ev_tok")},
            "joint_feasible": joint_feas,
            "paired_delta_c100_pp": round(pact_m80["c100"] - k6_m80["c100"], 2),
            "tango95_ci_pp": [round(tango["ci_lo_c100"], 2), round(tango["ci_hi_c100"], 2)],
            "paired_counts_11_10_01_00": [n11, n10, n01, n00],
            "cost_ratio_rho": round(float(rho["rho"]), 4) if rho["rho"] is not None else None,
            "cost_ratio_ci95": [round(float(rho["ci_lo"]), 4), round(float(rho["ci_hi"]), 4)] if rho["ci_lo"] is not None else None,
        },
        "arms_M40": {
            k: {ak: av for ak, av in v.items() if ak not in ("ev_y", "ev_tok")}
            for k, v in arms_m40.items()
        },
        "isocost_hull_M40": {
            "pact_c100": pact_c100_m40,
            "hull_ref_c100": hull_c100,
            "pact_minus_hull_pp": hull_delta,
            "hull_segment": hull_label,
        },
        "within_stratum_shuffle": shuf_info,
    }


def _aggregate_20splits(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Produce Table C1 (jointly-feasible pairs only) and Table C2 (overall availability & failure reasons)."""
    n_sp = len(cells)

    # C1: Full-PACT vs Fixed_K6_ExactStop (M=80) jointly feasible
    jf_cells = [c["primary_M80"] for c in cells if c["primary_M80"]["joint_feasible"]]
    if jf_cells:
        deltas = [r["paired_delta_c100_pp"] for r in jf_cells]
        rhos = [r["cost_ratio_rho"] for r in jf_cells if r["cost_ratio_rho"] is not None]
        pact_c100s = [r["Full_PACT"]["c100"] for r in jf_cells]
        k6_c100s = [r["Fixed_K6_ExactStop"]["c100"] for r in jf_cells]
        c1 = {
            "n_joint_feasible": len(jf_cells),
            "n_splits": n_sp,
            "joint_feasible_pct": round(100.0 * len(jf_cells) / n_sp, 1),
            "pact_c100_mean": round(float(np.mean(pact_c100s)), 2),
            "k6_c100_mean": round(float(np.mean(k6_c100s)), 2),
            "delta_c100_mean_pp": round(float(np.mean(deltas)), 2),
            "delta_c100_median_pp": round(float(np.median(deltas)), 2),
            "delta_c100_iqr_pp": [round(float(np.percentile(deltas, 25)), 2), round(float(np.percentile(deltas, 75)), 2)],
            "cost_ratio_rho_mean": round(float(np.mean(rhos)), 4) if rhos else None,
        }
    else:
        c1 = {"n_joint_feasible": 0, "n_splits": n_sp, "joint_feasible_pct": 0.0}

    # C2: Availability & failure classification across all 20 splits
    c2_m80: dict[str, Any] = {}
    for arm_name in ("Full_PACT", "Fixed_K6_ExactStop"):
        st_counts = collections.Counter(c["primary_M80"][arm_name]["status"] for c in cells)
        feas_rows = [c["primary_M80"][arm_name] for c in cells if c["primary_M80"][arm_name]["feasible"]]
        c2_m80[arm_name] = {
            "feasible_n": st_counts.get("FEASIBLE", 0),
            "zero_submit_n": st_counts.get("ZERO_SUBMIT", 0),
            "eval_over_budget_n": st_counts.get("EVAL_OVER_BUDGET", 0),
            "cal_budget_infeasible_n": st_counts.get("CAL_BUDGET_INFEASIBLE", 0),
            "uncertified_risk_n": st_counts.get("UNCERTIFIED_RISK", 0),
            "feasible_c100_mean": round(float(np.mean([r["c100"] for r in feas_rows])), 2) if feas_rows else None,
            "overall_c100_mean_zero_unfeas": round(float(np.mean([r["c100"] if r["feasible"] else 0.0 for r in (c["primary_M80"][arm_name] for c in cells)])), 2),
            "eval_risk_pct_mean_over_submitted": (
                round(float(np.mean([r["risk_pct"] for r in feas_rows if r["risk_pct"] is not None])), 2)
                if any(r["risk_pct"] is not None for r in feas_rows)
                else None
            ),
        }

    # M=40 arms availability + C100 among feasible
    c2_m40: dict[str, Any] = {}
    arm_keys = list(cells[0]["arms_M40"].keys()) if cells else []
    for arm_name in arm_keys:
        st_counts = collections.Counter(c["arms_M40"][arm_name]["status"] for c in cells)
        feas_rows = [c["arms_M40"][arm_name] for c in cells if c["arms_M40"][arm_name]["feasible"]]
        c2_m40[arm_name] = {
            "feasible_n": st_counts.get("FEASIBLE", 0),
            "zero_submit_n": st_counts.get("ZERO_SUBMIT", 0),
            "eval_over_budget_n": st_counts.get("EVAL_OVER_BUDGET", 0),
            "cal_budget_infeasible_n": st_counts.get("CAL_BUDGET_INFEASIBLE", 0),
            "uncertified_risk_n": st_counts.get("UNCERTIFIED_RISK", 0),
            "feasible_c100_mean": round(float(np.mean([r["c100"] for r in feas_rows])), 2) if feas_rows else None,
            "overall_c100_mean_zero_unfeas": round(float(np.mean([r["c100"] if r["feasible"] else 0.0 for r in (c["arms_M40"][arm_name] for c in cells)])), 2),
            "feasible_tok_mean": round(float(np.mean([r["mean_tok"] for r in feas_rows])), 1) if feas_rows else None,
        }

    hull_deltas = [c["isocost_hull_M40"]["pact_minus_hull_pp"] for c in cells if c["isocost_hull_M40"]["pact_minus_hull_pp"] is not None]
    shuf_vals = [c["within_stratum_shuffle"]["matching_value_delta_c100"] for c in cells if c.get("within_stratum_shuffle") is not None]

    return {
        "table_C1_jointly_feasible_M80": c1,
        "table_C2_availability_M80": c2_m80,
        "table_C2_availability_M40": c2_m40,
        "isocost_hull_M40_summary": {
            "n_pact_feasible": len(hull_deltas),
            "mean_delta_vs_hull_pp": round(float(np.mean(hull_deltas)), 2) if hull_deltas else None,
            "median_delta_vs_hull_pp": round(float(np.median(hull_deltas)), 2) if hull_deltas else None,
        },
        "within_stratum_shuffle_summary": {
            "n_pact_feasible": len(shuf_vals),
            "mean_matching_delta_c100_pp": round(float(np.mean(shuf_vals)), 2) if shuf_vals else None,
        }
        if shuf_vals
        else None,
    }


def _precompute_max_allowed_errors(max_n: int, alpha: float, delta_eff: float) -> np.ndarray:
    """Exact Clopper-Pearson max e for each n_acc <= max_n such that beta.ppf(1 - delta_eff, e + 1, n - e) <= alpha."""
    max_err = np.full(max_n + 1, -1, dtype=np.int32)
    e_cur = 0
    for n in range(1, max_n + 1):
        while e_cur + 1 <= n:
            e_try = e_cur + 1
            ub = 1.0 if e_try >= n else float(beta_dist.ppf(1.0 - delta_eff, e_try + 1, n - e_try))
            if ub <= alpha + 1e-12:
                e_cur = e_try
            else:
                break
        # check e_cur=0 feasibility at small n
        ub0 = 1.0 if e_cur >= n else float(beta_dist.ppf(1.0 - delta_eff, e_cur + 1, n - e_cur))
        if ub0 <= alpha + 1e-12:
            max_err[n] = e_cur
        else:
            max_err[n] = -1
    return max_err


def _vectorized_select_arm(
    cal_acc_sum: np.ndarray,
    cal_corr_sum: np.ndarray,
    cal_tok_mean: np.ndarray,
    cal_k8_mean: np.ndarray,
    max_err_lut: np.ndarray,
    budget_frac: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select best threshold per MC rep matching wp16_evaluators.py line 473: max na_cal, min cal_cost, min idx."""
    err_sum = cal_acc_sum - cal_corr_sum
    allowed = max_err_lut[cal_acc_sum]
    cert_mask = (cal_acc_sum > 0) & (err_sum <= allowed)
    if budget_frac is not None:
        cert_mask = cert_mask & (cal_tok_mean <= (budget_frac * cal_k8_mean[:, None] + 1e-9))

    feasible_rep = np.any(cert_mask, axis=1)
    max_acc = np.where(cert_mask, cal_acc_sum, -1).max(axis=1)
    eligible = cert_mask & (cal_acc_sum == max_acc[:, None])
    # np.argmin breaks exact cost ties in favor of the smallest threshold index (-i).
    chosen_idx = np.where(eligible, cal_tok_mean, np.inf).argmin(axis=1)
    chosen_idx = np.where(feasible_rep, chosen_idx, -1)
    return feasible_rep, chosen_idx


@cache
def _tango_lower_c100(n_eval: int, n10: int, n01: int) -> float:
    """Cached paired Tango 95% CI lower bound (percentage points) for (n_eval, n10, n01)."""
    n00 = int(n_eval) - int(n10) - int(n01)
    return float(paired_binary_score_ci(0, int(n10), int(n01), max(0, n00), alpha=0.05)["ci_lo_c100"])


def _build_bootstrap_weights(n_eval: int, *, n_boot: int = BOOT_REPS, seed: int = 20261214) -> np.ndarray:
    """Build (n_boot, n_eval) multinomial bootstrap count matrix using fixed seed (CRN per n_eval)."""
    sub = np.random.default_rng(seed)
    wt = np.empty((n_boot, n_eval), dtype=np.float64)
    row_offsets = np.arange(500, dtype=np.int64)[:, None] * n_eval
    for start in range(0, n_boot, 500):
        bs = min(500, n_boot - start)
        idx = sub.integers(0, n_eval, size=(bs, n_eval), dtype=np.int64)
        counts = np.bincount((idx + row_offsets[:bs]).ravel(), minlength=bs * n_eval)
        wt[start : start + bs] = counts.reshape(bs, n_eval)
    return wt


def _run_formal_ci_mc_config(
    pact_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    k6_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    full_k8_vec: np.ndarray,
    max_err_lut: np.ndarray,
    *,
    n_cal: int,
    n_eval: int,
    budget_frac: float,
    alpha: float,
    outer_rng: np.random.Generator,
    wt: np.ndarray,
    pool_indices: np.ndarray | None = None,
    validate_boundary: bool = False,
) -> dict[str, Any]:
    """Run SIM_REPS outer draws with paired Tango 95% CI + BOOT_REPS paired percentile bootstrap."""
    pa, py, pt = pact_arrays  # (40, N_pop)
    ka, ky, kt = k6_arrays
    n_pop = full_k8_vec.shape[0]
    pa_t, py_t, pt_t = pa.T.astype(np.float64), py.T.astype(np.float64), pt.T.astype(np.float64)
    ka_t, ky_t, kt_t = ka.T.astype(np.float64), ky.T.astype(np.float64), kt.T.astype(np.float64)

    n_boot = wt.shape[0]
    boot_thresh = n_boot // 40  # 2.5% upper tail for 95% two-sided CI => 500 of 20000
    dummy_gids = [str(i).zfill(5) for i in range(n_eval)]

    p_feas_n = 0
    k_feas_n = 0
    j_feas_n = 0
    point_screen_n = 0
    pass_tango_n = 0
    pass_both_ci_n = 0
    pass_both_risk10_n = 0
    sig_gt0_n = 0
    tie_interp_n = 0
    validated_rows = 0

    p_eval_risk_ok: list[bool] = []
    k_eval_risk_ok: list[bool] = []
    jf_deltas_pp: list[float] = []
    jf_rhos: list[float] = []

    for start in range(0, SIM_REPS, SIM_CHUNK):
        bs = min(SIM_CHUNK, SIM_REPS - start)
        if pool_indices is None:
            idx_cal = outer_rng.integers(0, n_pop, size=(bs, n_cal), dtype=np.int32)
            idx_ev = outer_rng.integers(0, n_pop, size=(bs, n_eval), dtype=np.int32)
        else:
            idx_cal = pool_indices[outer_rng.integers(0, len(pool_indices), size=(bs, n_cal), dtype=np.int32)]
            idx_ev = pool_indices[outer_rng.integers(0, len(pool_indices), size=(bs, n_eval), dtype=np.int32)]

        # Frequency matrix (bs, n_pop) avoids allocating (bs, n_cal, 40) tensors
        row_off = np.arange(bs, dtype=np.int64)[:, None] * n_pop
        cm = np.bincount((idx_cal.astype(np.int64) + row_off).ravel(), minlength=bs * n_pop).reshape(bs, n_pop).astype(np.float64)
        cal_k8_mean = np.mean(full_k8_vec[idx_cal], axis=1)
        ev_k8_mean = np.mean(full_k8_vec[idx_ev], axis=1)

        p_c_acc = np.rint(cm @ pa_t).astype(np.int32)
        p_c_y = np.rint(cm @ py_t).astype(np.int32)
        p_c_tok = (cm @ pt_t) / float(n_cal)
        p_cert, p_idx = _vectorized_select_arm(p_c_acc, p_c_y, p_c_tok, cal_k8_mean, max_err_lut, budget_frac)

        k_c_acc = np.rint(cm @ ka_t).astype(np.int32)
        k_c_y = np.rint(cm @ ky_t).astype(np.int32)
        k_c_tok = (cm @ kt_t) / float(n_cal)
        k_cert, k_idx = _vectorized_select_arm(k_c_acc, k_c_y, k_c_tok, cal_k8_mean, max_err_lut, budget_frac)

        p_sel = np.maximum(0, p_idx)[:, None]
        k_sel = np.maximum(0, k_idx)[:, None]

        p_ev_acc_vec = pa[p_sel, idx_ev]
        p_ev_y_vec = py[p_sel, idx_ev]
        p_ev_tok_vec = pt[p_sel, idx_ev].astype(np.float64)
        p_ev_acc_sum = np.sum(p_ev_acc_vec, axis=1)
        p_ev_y_sum = np.sum(p_ev_y_vec, axis=1)
        p_ev_tok_mean = np.mean(p_ev_tok_vec, axis=1)
        p_feas = p_cert & (p_ev_acc_sum > 0) & (p_ev_tok_mean <= (budget_frac * ev_k8_mean + 1e-9))
        p_risk_ok = (p_ev_acc_sum - p_ev_y_sum) <= (alpha * p_ev_acc_sum + 1e-12)

        k_ev_acc_vec = ka[k_sel, idx_ev]
        k_ev_y_vec = ky[k_sel, idx_ev]
        k_ev_tok_vec = kt[k_sel, idx_ev].astype(np.float64)
        k_ev_acc_sum = np.sum(k_ev_acc_vec, axis=1)
        k_ev_y_sum = np.sum(k_ev_y_vec, axis=1)
        k_ev_tok_mean = np.mean(k_ev_tok_vec, axis=1)
        k_feas = k_cert & (k_ev_acc_sum > 0) & (k_ev_tok_mean <= (budget_frac * ev_k8_mean + 1e-9))
        k_risk_ok = (k_ev_acc_sum - k_ev_y_sum) <= (alpha * k_ev_acc_sum + 1e-12)

        both = p_feas & k_feas
        p_feas_n += int(np.sum(p_feas))
        k_feas_n += int(np.sum(k_feas))
        j_feas_n += int(np.sum(both))
        for r_i in range(bs):
            if p_feas[r_i]:
                p_eval_risk_ok.append(bool(p_risk_ok[r_i]))
            if k_feas[r_i]:
                k_eval_risk_ok.append(bool(k_risk_ok[r_i]))

        n10_vec = np.sum(p_ev_y_vec & (~k_ev_y_vec), axis=1, dtype=np.int32)
        n01_vec = np.sum((~p_ev_y_vec) & k_ev_y_vec, axis=1, dtype=np.int32)
        dc100_vec = 100.0 * (n10_vec - n01_vec) / float(n_eval)
        rho_vec = np.sum(p_ev_tok_vec, axis=1) / np.maximum(1e-9, np.sum(k_ev_tok_vec, axis=1))
        point_screen_n += int(np.sum(both & (dc100_vec >= -2.0) & (np.sum(p_ev_tok_vec, axis=1) <= 0.9 * np.sum(k_ev_tok_vec, axis=1))))

        for r_i in np.flatnonzero(both):
            jf_deltas_pp.append(float(dc100_vec[r_i]))
            jf_rhos.append(float(rho_vec[r_i]))
            disc = int(n10_vec[r_i] + n01_vec[r_i])
            if disc > 0 and (float(n10_vec[r_i] - n01_vec[r_i]) / math.sqrt(float(disc))) > 1.96:
                sig_gt0_n += 1

        tango_lo = np.array(
            [
                _tango_lower_c100(n_eval, int(n10_vec[i]), int(n01_vec[i])) if both[i] else -999.0
                for i in range(bs)
            ],
            dtype=np.float64,
        )
        need = both & (tango_lo > -2.0)
        pass_tango_n += int(np.sum(need))

        need_idx = np.flatnonzero(need)
        if len(need_idx) > 0:
            p_sub = p_ev_tok_vec[need_idx]
            k_sub = k_ev_tok_vec[need_idx]
            diff_mat = (10.0 * p_sub - 9.0 * k_sub) @ wt.T
            ge_count = np.sum(diff_mat >= 0.0, axis=1)
            ci_ok = ge_count < boot_thresh
            tied_pos = np.flatnonzero(ge_count == boot_thresh)
            tie_interp_n += len(tied_pos)
            for q in tied_pos:
                boot_ratios = (wt @ p_sub[q]) / (wt @ k_sub[q])
                ci_ok[q] = bool(np.quantile(boot_ratios, 0.975) < 0.90)

            pass_both_ci_n += int(np.sum(ci_ok))
            both_risk = p_risk_ok[need_idx] & k_risk_ok[need_idx]
            pass_both_risk10_n += int(np.sum(ci_ok & both_risk))

            if validate_boundary and start in (0, 4500, 9500):
                q_chk = int(np.argmin(np.abs(ge_count - boot_thresh)))
                ref_b = paired_cost_ratio_bootstrap(dummy_gids, p_sub[q_chk], k_sub[q_chk], n_boot=n_boot, ci_level=0.95, seed=20261214)
                emp_q975 = float(np.quantile((wt @ p_sub[q_chk]) / (wt @ k_sub[q_chk]), 0.975))
                if abs(float(ref_b["ci_hi"]) - emp_q975) >= 1e-9 or bool(ci_ok[q_chk]) != bool(float(ref_b["ci_hi"]) < 0.90):
                    raise AssertionError(f"Bootstrap boundary validation mismatch at start={start}: {ref_b} vs {emp_q975}")
                validated_rows += 1

    return {
        "n_cal": n_cal,
        "n_eval": n_eval,
        "reps": SIM_REPS,
        "n_boot": n_boot,
        "feasible_count": j_feas_n,
        "point_screen_count": point_screen_n,
        "pass_tango_delta_count": pass_tango_n,
        "pass_both_ci_count": pass_both_ci_n,
        "pass_both_extra_risk10_count": pass_both_risk10_n,
        "tie_interpolations": tie_interp_n,
        "validated_boundary_rows": validated_rows,
        "p_pact_feasible": round(p_feas_n / float(SIM_REPS), 4),
        "p_k6_feasible": round(k_feas_n / float(SIM_REPS), 4),
        "p_joint_feasible": round(j_feas_n / float(SIM_REPS), 4),
        "p_tango_noninf_gt_m2": round(pass_tango_n / float(SIM_REPS), 4),
        "p_joint_ci_pass": round(pass_both_ci_n / float(SIM_REPS), 4),
        "p_joint_ci_pass_extra_eval_risk_le_10": round(pass_both_risk10_n / float(SIM_REPS), 4),
        "p_pact_eval_risk_le_alpha_given_sub": round(float(np.mean(p_eval_risk_ok)), 4) if p_eval_risk_ok else None,
        "p_k6_eval_risk_le_alpha_given_sub": round(float(np.mean(k_eval_risk_ok)), 4) if k_eval_risk_ok else None,
        "jf_delta_c100_mean_pp": round(float(np.mean(jf_deltas_pp)), 2) if jf_deltas_pp else None,
        "jf_delta_c100_sd_pp": round(float(np.std(jf_deltas_pp)), 2) if jf_deltas_pp else None,
        "jf_delta_c100_p10_p90_pp": (
            [round(float(np.percentile(jf_deltas_pp, 10)), 2), round(float(np.percentile(jf_deltas_pp, 90)), 2)]
            if jf_deltas_pp
            else None
        ),
        "jf_rho_mean": round(float(np.mean(jf_rhos)), 4) if jf_rhos else None,
        "power_uncond_point_noninf_m2pp_and_rho_le_090": round(point_screen_n / float(SIM_REPS), 4),
        "power_uncond_mcnemar_gt_1_96": round(sig_gt0_n / float(SIM_REPS), 4),
    }


def _section_18_1_c_simulation(
    dev_tens: dict[str, Any],
    dev_gids: list[str],
    dev_srcs: list[str],
    alpha: float = 0.10,
    m_hyp: int = 80,
    budget_frac: float = 0.65,
) -> dict[str, Any]:
    """Exact binomial curves, 10k-rep formal CI simulation across (N_cal, N_eval), and leave-one-source-out sensitivity."""
    pact_acc, pact_corr, pact_tok = dev_tens["Full_PACT"]
    k6_acc, k6_corr, k6_tok = dev_tens["Fixed_K6_ExactStop"]
    full_k8_vec = dev_tens["full_k8_tok_vec"]

    # Empirical operating points on full DevMath-711 (best C100 <= 0.65*K8 and risk <= 5%)
    b_cap_full = budget_frac * float(np.mean(full_k8_vec))
    pact_mask = (np.mean(pact_acc, axis=1) > 0) & ((1.0 - np.sum(pact_acc & pact_corr, axis=1) / np.maximum(1, np.sum(pact_acc, axis=1))) <= 0.05) & (np.mean(pact_tok, axis=1) <= b_cap_full)
    p_op = int(np.argmax(np.where(pact_mask, np.mean(pact_acc & pact_corr, axis=1), -1.0)))
    pact_m = {
        "q": float(np.mean(pact_acc, axis=1)[p_op]),
        "r": float((1.0 - np.sum(pact_acc & pact_corr, axis=1) / np.maximum(1, np.sum(pact_acc, axis=1)))[p_op]),
    }
    k6_mask = (np.mean(k6_acc, axis=1) > 0) & ((1.0 - np.sum(k6_acc & k6_corr, axis=1) / np.maximum(1, np.sum(k6_acc, axis=1))) <= 0.05) & (np.mean(k6_tok, axis=1) <= b_cap_full)
    k_op = int(np.argmax(np.where(k6_mask, np.mean(k6_acc & k6_corr, axis=1), -1.0)))
    k6_m = {
        "q": float(np.mean(k6_acc, axis=1)[k_op]),
        "r": float((1.0 - np.sum(k6_acc & k6_corr, axis=1) / np.maximum(1, np.sum(k6_acc, axis=1)))[k_op]),
    }

    # Exact binomial curves for N_cal in 100..1400
    n_grid = (100, 200, 300, 400, 500, 600, 800, 1000, 1200, 1400)
    binomial_curves: dict[str, list[dict[str, float]]] = {}
    for lbl, qv, rv, mh in (
        ("DevMath_FullPACT_emp_M80", pact_m["q"], pact_m["r"], 80),
        ("DevMath_FullPACT_emp_M40", pact_m["q"], pact_m["r"], 40),
        ("DevMath_FullPACT_emp_M1", pact_m["q"], pact_m["r"], 1),
        ("DevMath_K6Exact_emp_M80", k6_m["q"], k6_m["r"], 80),
        ("DevMath_K6Exact_emp_M1", k6_m["q"], k6_m["r"], 1),
        ("Ref_q075_r003_M80", 0.75, 0.03, 80),
        ("Ref_q075_r005_M80", 0.75, 0.05, 80),
        ("Ref_q075_r005_M40", 0.75, 0.05, 40),
        ("Ref_q075_r005_M1", 0.75, 0.05, 1),
    ):
        binomial_curves[lbl] = [
            {"n_cal": n_c, "pass_prob": round(exact_binomial_cert_pass_prob(n_c, qv, rv, alpha=alpha, delta=LTT_DELTA, m_hyp=mh), 4)}
            for n_c in n_grid
        ]

    # Precompute Clopper-Pearson lookup and assert exact parity (certified AND chosen_idx) against calibrate_and_eval_arm
    max_n_cal = max(nc for nc, _ in JOINT_SIM_CONFIGS)
    max_err_lut = _precompute_max_allowed_errors(max_n_cal, alpha, LTT_DELTA / float(m_hyp))
    for s_chk in (None, 0, 1, 2, 3, 4):
        c_pos, e_pos = _make_group_split_positions(dev_gids, s_chk)
        bc = budget_frac * float(np.mean(full_k8_vec[c_pos]))
        for name, (am, cm, tm) in (("Full_PACT", dev_tens["Full_PACT"]), ("Fixed_K6", dev_tens["Fixed_K6_ExactStop"])):
            ref_ev = calibrate_and_eval_arm(
                am[:, c_pos], cm[:, c_pos], tm[:, c_pos], am[:, e_pos], cm[:, e_pos], tm[:, e_pos],
                (alpha,), n_hypotheses=m_hyp, delta=LTT_DELTA, budget_cap=bc, free_uncertified=True,
            )[alpha]
            v_cert, v_idx = _vectorized_select_arm(
                np.sum(am[:, c_pos], axis=1, dtype=np.int32)[None, :],
                np.sum(am[:, c_pos] & cm[:, c_pos], axis=1, dtype=np.int32)[None, :],
                np.mean(tm[:, c_pos], axis=1, dtype=np.float64)[None, :],
                np.asarray([float(np.mean(full_k8_vec[c_pos]))], dtype=np.float64),
                max_err_lut,
                budget_frac,
            )
            if bool(v_cert[0]) != bool(ref_ev["certified"]) or int(v_idx[0]) != int(ref_ev["chosen_idx"]):
                raise AssertionError(
                    f"LUT calibration mismatch on {name} split={s_chk}: ({v_cert[0]}, {v_idx[0]}) vs ({ref_ev['certified']}, {ref_ev['chosen_idx']})"
                )

    pact_arrays = (pact_acc, pact_acc & pact_corr, pact_tok)
    k6_arrays = (k6_acc, k6_acc & k6_corr, k6_tok)

    # Outer MC across 5 sample-size configs using seed=20261214 (retaining wt_1600 for LOO source sensitivity)
    outer_rng = np.random.default_rng(20261214)
    sim_rows: list[dict[str, Any]] = []
    wt_1600: np.ndarray | None = None
    for n_cal, n_eval in JOINT_SIM_CONFIGS:
        wt_cur = _build_bootstrap_weights(n_eval, n_boot=BOOT_REPS, seed=20261214)
        row = _run_formal_ci_mc_config(
            pact_arrays, k6_arrays, full_k8_vec, max_err_lut,
            n_cal=n_cal, n_eval=n_eval, budget_frac=budget_frac, alpha=alpha,
            outer_rng=outer_rng, wt=wt_cur, pool_indices=None, validate_boundary=(n_cal == 1400 and n_eval == 1600),
        )
        sim_rows.append(row)
        print(
            f"[stage18.1-sim] ({n_cal},{n_eval}) feas={row['feasible_count']} pt={row['point_screen_count']} "
            f"tango={row['pass_tango_delta_count']} bothCI={row['pass_both_ci_count']} risk10={row['pass_both_extra_risk10_count']}",
            flush=True,
        )
        if n_eval == 1600:
            wt_1600 = wt_cur
        else:
            del wt_cur

    assert wt_1600 is not None

    # Leave-One-Source-Out source sensitivity at (1400, 1600) using outer_seed=20261215 + shared wt_1600
    src_arr = np.asarray(dev_srcs)
    src_sensitivity: list[dict[str, Any]] = []
    for rem_src in ("none", "B1_New140", "Blind2026-90", "BlindDeepMath-100", "Hard-201", "P1_Blind120", "fresh2025"):
        pool_idx = None if rem_src == "none" else np.flatnonzero(src_arr != rem_src).astype(np.int32)
        rng_loo = np.random.default_rng(20261215)
        res_loo = _run_formal_ci_mc_config(
            pact_arrays, k6_arrays, full_k8_vec, max_err_lut,
            n_cal=1400, n_eval=1600, budget_frac=budget_frac, alpha=alpha,
            outer_rng=rng_loo, wt=wt_1600, pool_indices=pool_idx, validate_boundary=True,
        )
        src_sensitivity.append({
            "removed_source": rem_src,
            "donor_pool_n": len(src_arr) if pool_idx is None else len(pool_idx),
            "feasible_count": res_loo["feasible_count"],
            "point_screen_count": res_loo["point_screen_count"],
            "pass_tango_delta_count": res_loo["pass_tango_delta_count"],
            "pass_both_ci_count": res_loo["pass_both_ci_count"],
            "pass_both_extra_risk10_count": res_loo["pass_both_extra_risk10_count"],
            "p_joint_feasible": res_loo["p_joint_feasible"],
            "p_joint_ci_pass": res_loo["p_joint_ci_pass"],
        })
        print(
            f"[stage18.1-loo] removed={rem_src} feas={res_loo['feasible_count']} "
            f"tango={res_loo['pass_tango_delta_count']} bothCI={res_loo['pass_both_ci_count']}",
            flush=True,
        )
    del wt_1600

    return {
        "empirical_devmath711_ops_065x": {"Full_PACT": pact_m, "Fixed_K6_ExactStop": k6_m},
        "exact_binomial_scaling": binomial_curves,
        "mc_10k_simulation": sim_rows,
        "leave_one_source_out_1400_1600": src_sensitivity,
    }


def _make_figure(
    dev_canon_by_budget: dict[str, dict[str, Any]],
    dev_20splits_065_a10: dict[str, Any],
    sim_out: dict[str, Any],
) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=220)

    # Panel 1: Budget-C100 frontier on DevMath-711 canonical (alpha=0.10, M=40 baselines vs M=80 primary)
    ax1 = axes[0]
    bkeys = ("0.55x", "0.65x", "0.75x", "0.85x", "unconstrained")
    for arm, lbl, style, col in (
        ("Full_PACT", "Full-PACT (M=40)", "o-", "#0072B2"),
        ("Fixed_K6_ExactStop", "Fixed K6+Exact (M=40)", "s--", "#D55E00"),
        ("RandomK_Uniform_FullNcal", "RandomK Unif (FullNcal)", "^:", "#009E73"),
        ("ReASC_LTT", "ReASC_LTT (M=40)", "d:", "#CC79A7"),
    ):
        xs, ys = [], []
        for bk in bkeys:
            r = dev_canon_by_budget[bk]["0.10"]["arms_M40"][arm]
            if r["feasible"]:
                xs.append(r["mean_tok"] / 1000.0)
                ys.append(r["c100"])
        if xs:
            ax1.plot(xs, ys, style, color=col, lw=2.0, ms=5.5, label=lbl)
    # Add M=80 canonical point at 0.65x if feasible
    p80 = dev_canon_by_budget["0.65x"]["0.10"]["primary_M80"]["Full_PACT"]
    if p80["feasible"]:
        ax1.scatter([p80["mean_tok"] / 1000.0], [p80["c100"]], s=95, marker="*", color="#000000", zorder=6, label="Full-PACT @0.65x (M=80)")
    ax1.set_xlabel("Mean Tokens / Problem (k)")
    ax1.set_ylabel("Eval C100 (%)")
    ax1.set_title("18.1-1. DevMath-711 Budget Frontier (α=0.10)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=7.3, loc="lower right")
    ax1.grid(alpha=0.25)

    # Panel 2: 20-split Availability Breakdown vs Conditional C100 @ 0.65x, alpha=0.10
    ax2 = axes[1]
    arms_show = ["Full_PACT", "Fixed_K6_ExactStop", "RandomK_Uniform_FullNcal", "RandomK_PilotDisjoint", "ReASC_LTT", "DualThr_LTT"]
    short_lbl = ["Full-PACT\n(M=80)", "Fixed K6\n(M=80)", "RandK Unif\n(Full)", "RandK Pilot\n(Disjoint)", "ReASC\n(M=40)", "DualThr\n(M=40)"]
    avail_rates, feas_c100s = [], []
    for i, ak in enumerate(arms_show):
        src_d = dev_20splits_065_a10["table_C2_availability_M80"][ak] if i < 2 else dev_20splits_065_a10["table_C2_availability_M40"][ak]
        avail_rates.append(100.0 * src_d["feasible_n"] / 20.0)
        feas_c100s.append(src_d["feasible_c100_mean"] or 0.0)
    xk = np.arange(len(arms_show))
    w = 0.36
    ax2.bar(xk - w / 2, avail_rates, width=w, color="#56B4E9", label="Feasible Rate (% of 20 splits)")
    ax2.bar(xk + w / 2, feas_c100s, width=w, color="#0072B2", label="Cond. C100 (given Feasible)")
    ax2.set_xticks(xk)
    ax2.set_xticklabels(short_lbl, fontsize=7.5)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 112)
    ax2.set_title("18.1-2. 20-Split Feasibility vs Cond. C100 (0.65x, α=0.10)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.5)
    ax2.grid(axis="y", alpha=0.25)

    # Panel 3: 10k-Rep T5 Simulation Power & Joint Feasibility vs (N_cal, N_eval)
    ax3 = axes[2]
    srows = sim_out["mc_10k_simulation"]
    sx = np.arange(len(srows))
    ax3.plot(sx, [100.0 * r["p_joint_feasible"] for r in srows], "o-", color="#0072B2", lw=2.0, label="Joint Feasible (Cal+Eval+0.65x)")
    ax3.plot(sx, [100.0 * r["p_tango_noninf_gt_m2"] for r in srows], "^:", color="#56B4E9", lw=2.0, label="Tango 95% CI Lower > -2pp")
    ax3.plot(sx, [100.0 * r["p_joint_ci_pass"] for r in srows], "s-", color="#009E73", lw=2.2, label="Formal CI Joint Pass (Tango & ρ_95<0.9)")
    ax3.plot(sx, [100.0 * r["power_uncond_point_noninf_m2pp_and_rho_le_090"] for r in srows], "d--", color="#E69F00", lw=1.6, label="Point Screen (Δ≥-2 & ρ≤0.9)")
    ax3.axhline(80.0, color="#666666", ls=":", lw=1.0)
    ax3.set_xticks(sx)
    ax3.set_xticklabels([f"{r['n_cal']}\n/{r['n_eval']}" for r in srows], fontsize=8)
    ax3.set_xlabel("(N_cal / N_eval) Sample Plan")
    ax3.set_ylabel("Probability / Power (%)")
    ax3.set_ylim(0, 105)
    ax3.set_title("18.1-3. 10k-Rep T5 Formal CI Power (M=80, 20k Boot)", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=6.8)
    ax3.grid(alpha=0.25)

    fig.tight_layout()
    fig_p = OUT_DIR / "fig_18_1_mainline_frontier.png"
    fig.savefig(fig_p, bbox_inches="tight")
    plt.close(fig)
    return str(fig_p)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()

    # Load strictly disjoint cohorts (+ Pooled-Math-911 kept strictly separate as historical ref)
    dev_names = ("Hard-201", "fresh2025", "BlindDeepMath-100", "Blind2026-90", "P1_Blind120", "B1_New140")
    _dev_pids, dev_gids, dev_paths, dev_scores, dev_srcs = _prepare_graded_math_pool(cohorts, dev_names, angle_mode="strict")
    dev_sfn = _score_fn_from_graded_paths(dev_paths, dev_scores)

    pool_names = (*dev_names, "frozen200")
    _pool_pids, pool_gids, pool_paths, pool_scores, pool_srcs = _prepare_graded_math_pool(cohorts, pool_names, angle_mode="strict")
    pool_sfn = _score_fn_from_graded_paths(pool_paths, pool_scores)

    _fresh_pids, _fresh_gids, fresh_paths, fresh_scores, _fresh_srcs = _prepare_graded_math_pool(cohorts, ("fresh2025",), angle_mode="strict")
    fresh_sfn = _score_fn_from_graded_paths(fresh_paths, fresh_scores)

    _r1_pids, _r1_gids, r1_paths, r1_scores, _r1_srcs = _load_round1_dev_pools("Clean_73")
    r1_sfn = _score_fn_from_graded_paths(r1_paths, r1_scores)
    r1_prm_raw = {str(r["trace_key"]): r for r in load_jsonl(R1_PRM_DIR / "round1_stage2b_scores.jsonl")}

    def _r1_cost_fn(tr: dict[str, Any]) -> float:
        mkey = "GLM-5.3-Flash" if tr.get("side") == "glm53" else "MiniMax-M3.1-Flash"
        sr = r1_prm_raw.get(str(tr["trace_key"]))
        lat_ms = float(sr.get("latency_ms", 0.0)) if (sr and not sr.get("skipped")) else 0.0
        return float(compute_call_cost_usd(tr, mkey, FROZEN_COST_RATES_USD, prm_lat_ms=lat_ms)["total_usd"])

    gpqa_ds = cohorts["GPQA-Diamond"]
    gpqa_raw, gpqa_gids, _ = _extract_paths_and_gids(gpqa_ds, mode="het", max_per_fam=4)
    gpqa_paths = [seq[:8] for seq in gpqa_raw]
    gpqa_sfn = _clipped_sfn(gpqa_ds["wmaps"]["p_adapt"])
    gpqa_srcs = ["GPQA-Diamond"] * len(gpqa_paths)

    # 1. Section 18.1-A
    pools_18a = {
        "DevMath-711": {"paths": dev_paths, "sfn": dev_sfn, "trace_cost_fn": None},
        "Round1_Clean73": {"paths": r1_paths, "sfn": r1_sfn, "trace_cost_fn": _r1_cost_fn},
        "GPQA-Diamond": {"paths": gpqa_paths, "sfn": gpqa_sfn, "trace_cost_fn": None},
        "fresh2025": {"paths": fresh_paths, "sfn": fresh_sfn, "trace_cost_fn": None},
        "Pooled-Math-911": {"paths": pool_paths, "sfn": pool_sfn, "trace_cost_fn": None},
    }
    res_18a = _section_18_1_a(cohorts, pools_18a)

    # 2. Precompute tensors for 18.1-B & 18.1-C
    dev_tens_v2 = _precompute_pool_tensors(dev_paths, dev_sfn, "v2_online")
    dev_tens_leg = _precompute_pool_tensors(dev_paths, dev_sfn, "legacy")
    gpqa_tens_v2 = _precompute_pool_tensors(gpqa_paths, gpqa_sfn, "v2_online")
    pool_tens_v2 = _precompute_pool_tensors(pool_paths, pool_sfn, "v2_online")

    # Canonical + 20 splits on DevMath-711 (full grid)
    dev_canon: dict[str, dict[str, Any]] = {}
    dev_20splits_agg: dict[str, dict[str, Any]] = {}
    cal_can, ev_can = _make_group_split_positions(dev_gids, None)
    splits_20 = [_make_group_split_positions(dev_gids, s_i) for s_i in range(N_GID_SPLITS)]

    for bf in BUDGET_FRACS:
        bk = _budget_key(bf)
        dev_canon[bk] = {}
        dev_20splits_agg[bk] = {}
        for al in ALPHAS:
            ak = f"{al:.2f}"
            dev_canon[bk][ak] = _eval_split_cell(dev_tens_v2, dev_gids, dev_srcs, cal_can, ev_can, al, bf, -1, run_shuffle=(bk == "0.65x" and ak == "0.10"))
            sp_cells = [
                _eval_split_cell(dev_tens_v2, dev_gids, dev_srcs, cp, ep, al, bf, s_i, run_shuffle=(bk == "0.65x" and ak == "0.10"))
                for s_i, (cp, ep) in enumerate(splits_20)
            ]
            dev_20splits_agg[bk][ak] = _aggregate_20splits(sp_cells)

    # Legacy sensitivity on DevMath-711 @ 0.65x, alpha=0.10
    dev_leg_canon_065_a10 = _eval_split_cell(dev_tens_leg, dev_gids, dev_srcs, cal_can, ev_can, 0.10, 0.65, -1, run_shuffle=False)
    dev_leg_20splits_065_a10 = _aggregate_20splits([
        _eval_split_cell(dev_tens_leg, dev_gids, dev_srcs, cp, ep, 0.10, 0.65, s_i, run_shuffle=False)
        for s_i, (cp, ep) in enumerate(splits_20)
    ])

    # GPQA-Diamond & Pooled-Math-911 (canonical + 20 splits at 0.65x, alpha in {0.10, 0.15} + unconstrained alpha=0.10)
    def _run_secondary_pool(tens: dict[str, Any], gids_p: list[str], srcs_p: list[str]) -> dict[str, Any]:
        cc, ee = _make_group_split_positions(gids_p, None)
        s20 = [_make_group_split_positions(gids_p, s_i) for s_i in range(N_GID_SPLITS)]
        out: dict[str, Any] = {}
        for bf, al in ((0.65, 0.10), (0.65, 0.15), (None, 0.10)):
            key = f"{_budget_key(bf)}_a{al:.2f}"
            can_c = _eval_split_cell(tens, gids_p, srcs_p, cc, ee, al, bf, -1, run_shuffle=False)
            agg_20 = _aggregate_20splits([
                _eval_split_cell(tens, gids_p, srcs_p, cp, ep, al, bf, s_i, run_shuffle=False)
                for s_i, (cp, ep) in enumerate(s20)
            ])
            out[key] = {"canonical": can_c, "splits_20": agg_20}
        return out

    gpqa_res = _run_secondary_pool(gpqa_tens_v2, gpqa_gids, gpqa_srcs)
    pool_res = _run_secondary_pool(pool_tens_v2, pool_gids, pool_srcs)

    # 3. Section 18.1-C Exact binomial scaling & 10,000-rep formal CI T5 simulation
    sim_out = _section_18_1_c_simulation(dev_tens_v2, dev_gids, dev_srcs, alpha=0.10, m_hyp=80, budget_frac=0.65)

    fig_path = _make_figure(dev_canon, dev_20splits_agg["0.65x"]["0.10"], sim_out)

    hashes = {
        "math_equivalence.py": sha256_file(REPO_ROOT / "src" / "ricl_experiment" / "pact" / "math_equivalence.py"),
        "wp18_core.py": sha256_file(REPO_ROOT / "scripts" / "wp18_core.py"),
        "wp16_evaluators.py": sha256_file(REPO_ROOT / "scripts" / "wp16_evaluators.py"),
        "run_wp18_18_1_mainline_offline.py": sha256_file(Path(__file__).resolve()),
    }

    payload = {
        "meta": {
            "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
            "git_head": _git_head(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "hashes_sha256": hashes,
            "overlap_guard": "DevMath-711 (N=711, excl. frozen200), Round1_Clean73 (N=73), and GPQA-Diamond (N=198) are disjoint; Pooled-Math-911 overlaps DevMath-711.",
            "protocol_lock_note": "Full-PACT uses fixed40_taus(H=8); Fixed_K6_ExactStop uses fixed40_taus(H=6, upper=6/7); primary joint M=80, alpha=0.10, delta=0.10, budget<=0.65*K8.",
        },
        "section_18_1_a_exact_stop": res_18a,
        "section_18_1_b_devmath711": {
            "n": len(dev_paths),
            "canonical_by_budget": dev_canon,
            "splits20_by_budget": dev_20splits_agg,
            "legacy_sensitivity_065x_a10": {
                "canonical": dev_leg_canon_065_a10,
                "splits20": dev_leg_20splits_065_a10,
            },
        },
        "section_18_1_b_gpqa_diamond": gpqa_res,
        "section_18_1_b_pooled_math911_historical_overlaps_dev": pool_res,
        "section_18_1_c_simulation": sim_out,
        "figure_path": fig_path,
    }
    (OUT_DIR / "stage18_1_mainline_offline_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Render Markdown Report
    md: list[str] = [
        "# WP-18 §18.1 离线主线复核与 WP-19 T5 前瞻功效预演报告（60% 主线）",
        "",
        f"- **UTC 时间**：`{payload['meta']['utc_timestamp']}` · **Git HEAD**：`{payload['meta']['git_head']}` · **耗时**：`{payload['meta']['elapsed_s']}s`",
        f"- **核心哈希（SHA-256）**：`math_equivalence.py` = `{hashes['math_equivalence.py'][:12]}`｜`wp18_core.py` = `{hashes['wp18_core.py'][:12]}`｜`wp16_evaluators.py` = `{hashes['wp16_evaluators.py'][:12]}`｜`run_wp18_18_1_mainline_offline.py` = `{hashes['run_wp18_18_1_mainline_offline.py'][:12]}`",
        "- **主图**：[`fig_18_1_mainline_frontier.png`](fig_18_1_mainline_frontier.png) · **完整数据 JSON**：[`stage18_1_mainline_offline_report.json`](stage18_1_mainline_offline_report.json)",
        "- **严格防混叠与门限锁定**：`DevMath-711`（`N=711`, 严格不含 `frozen200`）、`Round1_Clean73`（`N=73`）与 `GPQA-Diamond`（`N=198`）互不重叠；`Full-PACT` 使用 `fixed40_taus(H=8)`，`Fixed_K6_ExactStop` 严格使用 `fixed40_taus(H=6)`（上限 `6/7`），主对照联合 `M=80, α=δ=0.10, ≤0.65×K8`。",
        "",
        "## 1. §18.1-A Exact-Stop 因果等价、`VoteLock` 净省算力、K=6 边际价值与结构反例",
        "",
        "| 队列 (`N`, 口径 `v2_online`) | `Exact(2468)` 失配 | `τ=0.40` Ex8 省Tok / 省Call | `VoteLock` 省Tok | 净差 (`Rec - Del`) | `K=6` 检查点增益 | `Exact K6` 占比 `K8` | `τ=0.6368` Ex8 省Tok / 负净省阈值 `c_v/c_g` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cname in ("DevMath-711", "Round1_Clean73", "GPQA-Diamond", "fresh2025", "Pooled-Math-911"):
        cd = res_18a["cohorts"][cname]
        t40 = cd["thresholds"]["tau_0.4"]
        t63 = cd["thresholds"]["tau_0.6368"]
        md.append(
            f"| {cname} (`{cd['n']}`) | **`{cd['exact_stop_mismatches']}`** | "
            f"`{t40['exact_k8_tok_saving_pct']}%` / `{t40['exact_k8_call_saving_pct']}%` (`{t40['exact_k8_avg_calls']}c`) | "
            f"`{t40['vote_k8_tok_saving_pct']}%` | `{t40['net_tok_diff_exact_minus_vote_pp']:+.2f}pp` (`{t40['recovered_tok_pct']}-{t40['delayed_tok_pct']}`) | "
            f"`{t40['k6_marginal_gain_pp']:+.2f}pp` | `{t40['exact_k6_tok_vs_full_k8_pct']}%` | "
            f"`{t63['exact_k8_tok_saving_pct']}%` / `c_v/c_g > {t63['breakeven_cv_over_cg_negative_net_saving']}` |"
        )
    r1_u40 = res_18a["cohorts"]["Round1_Clean73"]["thresholds"]["tau_0.4"]["usd_billing"]
    r1_u63 = res_18a["cohorts"]["Round1_Clean73"]["thresholds"]["tau_0.6368"]["usd_billing"]
    ce = res_18a["counterexamples"]
    md.extend([
        "",
        f"- **`Round1_Clean73` 真实 USD 账单核对**：`τ=0.40` 下 `Full_K8=${r1_u40['full_k8_total_usd']:.4f}` → `Exact_K8=${r1_u40['exact_k8_total_usd']:.4f}` (省 `{r1_u40['exact_k8_usd_saving_pct']}%`)、`VoteLock=${r1_u40['vote_k8_total_usd']:.4f}` (省 `{r1_u40['vote_k8_usd_saving_pct']}%`)、`Exact_K6=${r1_u40['exact_k6_total_usd']:.4f}` (`{r1_u40['exact_k6_usd_vs_full_k8_pct']}% of K8`)；`τ=0.6368` 下 `Exact_K8` 省 **`{r1_u63['exact_k8_usd_saving_pct']}%`** USD。",
        f"- **5 类结构反例程序化断言全部通过**：(1) 低阈值 `τ=0.30 (T=2.70 ≤ H/2=4)`：`Exact-Stop` 失配 `{ce['1_low_threshold_T_le_H_over_2']['exact_stop_mismatches']}` vs 朴素 `W≥T` 过早抢答误判 `{ce['1_low_threshold_T_le_H_over_2']['naive_unlocked_early_answer_mismatches']}` 次 (unlocked 事件 `{ce['1_low_threshold_T_le_H_over_2']['w_ge_t_unlocked_events']}` 次)；(2) 平局保持未锁；(3) 非 Lemma 1 重聚类早拒反转；(4) 分数重归一化早答反转；(5) `C_A` / `C_P` 重叠反例 (`Full={ce['5_overlap_ans_rej_vs_exact_tok']['full_tok']}`, `AnsOnly={ce['5_overlap_ans_rej_vs_exact_tok']['ans_only_tok']}`, `RejOnly={ce['5_overlap_ans_rej_vs_exact_tok']['rej_only_tok']}`, `Exact={ce['5_overlap_ans_rej_vs_exact_tok']['exact_tok']}`)。",
        "",
        "## 2. §18.1-B 主对照 `Full-PACT` vs `Fixed K6 + Exact-Stop` 与 7 基线（同预算 & 等费凸包）",
        "",
        "### 2.1 `DevMath-711 (N=711)` 主矩阵（`20` 个按 `question_group_id` 分层 50/50 划分汇总）",
        "",
        "| 预算上限 & `α` | 联合可行对 `n/20` (表C1) | Joint `Full-PACT` C100 | Joint `K6+Exact` C100 | 配对差 `ΔC100` Mean / Med `[IQR]` (pp) | 成本比 `ρ` | 单族 `M=40` `Full-PACT` vs 凸包参考 `ΔC100` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for bk in ("0.55x", "0.65x", "0.75x", "0.85x", "unconstrained"):
        for ak in ("0.10", "0.15"):
            ag = dev_20splits_agg[bk][ak]
            c1 = ag["table_C1_jointly_feasible_M80"]
            hu = ag["isocost_hull_M40_summary"]
            if c1["n_joint_feasible"] > 0:
                jf_s = f"`{c1['n_joint_feasible']}/20` ({c1['joint_feasible_pct']}%)"
                d_s = f"**`{c1['delta_c100_mean_pp']:+.2f}`** / `{c1['delta_c100_median_pp']:+.2f}` `[{c1['delta_c100_iqr_pp'][0]:+.1f}, {c1['delta_c100_iqr_pp'][1]:+.1f}]`"
                p_s = f"{c1['pact_c100_mean']}"
                k6_s = f"{c1['k6_c100_mean']}"
                rho_s = f"`{c1['cost_ratio_rho_mean']}`"
            else:
                jf_s, p_s, k6_s, d_s, rho_s = "`0/20` (0%)", "—", "—", "—", "—"
            hu_s = f"`{hu['mean_delta_vs_hull_pp']:+.2f}pp` (`{hu['n_pact_feasible']}/20`)" if hu["mean_delta_vs_hull_pp"] is not None else "`0/20`"
            md.append(f"| `{bk}` · `α={ak}` | {jf_s} | {p_s} | {k6_s} | {d_s} | {rho_s} | {hu_s} |")

    # Canonical & 20-split baseline table at 0.65x (alpha=0.10 & alpha=0.15)
    c065_a10 = dev_canon["0.65x"]["0.10"]
    l065_a10 = dev_leg_canon_065_a10
    md.extend([
        "",
        "### 2.2 `DevMath-711 @ 0.65×K8` 全部基线对比 + `v2_online` vs `legacy` + 层内洗牌消融",
        "",
        f"- **Canonical 50/50 划分 (`α=0.10, M=80` 主对照)**：`Full-PACT` `{c065_a10['primary_M80']['Full_PACT']['status']}` (`C100={c065_a10['primary_M80']['Full_PACT']['c100']}`, `Tok={c065_a10['primary_M80']['Full_PACT']['mean_tok']}`) vs `Fixed_K6_ExactStop` `{c065_a10['primary_M80']['Fixed_K6_ExactStop']['status']}` (`C100={c065_a10['primary_M80']['Fixed_K6_ExactStop']['c100']}`, `Tok={c065_a10['primary_M80']['Fixed_K6_ExactStop']['mean_tok']}`)；配对差 `ΔC100={c065_a10['primary_M80']['paired_delta_c100_pp']:+.2f}pp` (95% Tango CI `[{c065_a10['primary_M80']['tango95_ci_pp'][0]:+.2f}, {c065_a10['primary_M80']['tango95_ci_pp'][1]:+.2f}]`)，`ρ={c065_a10['primary_M80']['cost_ratio_rho']}` (10k Boot 95% CI `{c065_a10['primary_M80']['cost_ratio_ci95']}`)。`legacy` 敏度同分位：`Full-PACT` `{l065_a10['primary_M80']['Full_PACT']['c100']}` vs `Fixed_K6` `{l065_a10['primary_M80']['Fixed_K6_ExactStop']['c100']}`。",
        "",
        "| 基线方法 (`DevMath-711 @ 0.65x`, `v2_online`) | `α=0.10` Canonical 状态 (`C100` / `Tok`) | `α=0.10` 20-Split 可行率 (`n/20`) / 条件 `C100` | `α=0.10` 含不可行归零均值 | `α=0.15` 20-Split 可行率 (`n/20`) / 条件 `C100` |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ])
    for ak_grp, ak_arm_dict, ak15_dict in (
        ("Full_PACT (M=80 主对)", dev_20splits_agg["0.65x"]["0.10"]["table_C2_availability_M80"], dev_20splits_agg["0.65x"]["0.15"]["table_C2_availability_M80"]),
        ("Fixed_K6_ExactStop (M=80 主对)", dev_20splits_agg["0.65x"]["0.10"]["table_C2_availability_M80"], dev_20splits_agg["0.65x"]["0.15"]["table_C2_availability_M80"]),
    ):
        raw_k = "Full_PACT" if ak_grp.startswith("Full_PACT") else "Fixed_K6_ExactStop"
        can_r = c065_a10["primary_M80"][raw_k]
        s10 = ak_arm_dict[raw_k]
        s15 = ak15_dict[raw_k]
        md.append(
            f"| **{ak_grp}** | `{can_r['status']}` (`{can_r['c100']}` / `{can_r['mean_tok']}`) | "
            f"`{s10['feasible_n']}/20` / `{s10['feasible_c100_mean']}` | `{s10['overall_c100_mean_zero_unfeas']}` | "
            f"`{s15['feasible_n']}/20` / `{s15['feasible_c100_mean']}` |"
        )
    c2_m40_10 = dev_20splits_agg["0.65x"]["0.10"]["table_C2_availability_M40"]
    c2_m40_15 = dev_20splits_agg["0.65x"]["0.15"]["table_C2_availability_M40"]
    for aname in ("Full_PACT", "Fixed_K6_ExactStop", "Fixed_K4_ExactStop", "Fixed_K8_ExactStop", "Full_K8", "RandomK_Uniform_FullNcal", "RandomK_PilotDisjoint", "ReASC_LTT", "DualThr_LTT"):
        can_r = c065_a10["arms_M40"][aname]
        s10 = c2_m40_10[aname]
        s15 = c2_m40_15[aname]
        md.append(
            f"| `{aname}` (`M=40`族) | `{can_r['status']}` (`{can_r['c100']}` / `{can_r['mean_tok']}`) | "
            f"`{s10['feasible_n']}/20` / `{s10['feasible_c100_mean']}` | `{s10['overall_c100_mean_zero_unfeas']}` | "
            f"`{s15['feasible_n']}/20` / `{s15['feasible_c100_mean']}` |"
        )

    sh_sum = dev_20splits_agg["0.65x"]["0.10"]["within_stratum_shuffle_summary"]
    sh_can = c065_a10["within_stratum_shuffle"]
    md.extend([
        "",
        f"- **`v2_online` 层内随机 K 洗牌消融 (`0.65x, α=0.10, M=80`)**：Canonical 匹配增益 = **`{sh_can['matching_value_delta_c100'] if sh_can else None}pp`** (`Full-PACT={sh_can['pact_m80_c100'] if sh_can else None}` vs `Shuffled={sh_can['shuffled_mean_c100'] if sh_can else None}`)；20-split 均值匹配增益 = **`{sh_sum['mean_matching_delta_c100_pp'] if sh_sum else None}pp`** (`{sh_sum['n_pact_feasible'] if sh_sum else 0}/20` 可行划分)。",
        "",
        "## 3. §18.1-C 严格双表拆分（可比条件 vs 全局可用率）与 10,000 次 T5 前瞻功效预演",
        "",
        "### 3.1 表 C2：全队列 × 预算 20-Split 全局可用率与失败原因精准归因（`M=80` 主比较）",
        "",
        "| 队列 · 预算 · `α` | 方法 (`M=80`) | `FEASIBLE` | `ZERO_SUBMIT` (`risk=NA`) | `EVAL_OVER_BUDGET` | `CAL_BUDGET_INFEASIBLE` | `UNCERTIFIED_RISK` | 条件 `C100` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pname, ag_d in (
        ("DevMath-711 `0.65x` `α=0.10`", dev_20splits_agg["0.65x"]["0.10"]["table_C2_availability_M80"]),
        ("DevMath-711 `0.65x` `α=0.15`", dev_20splits_agg["0.65x"]["0.15"]["table_C2_availability_M80"]),
        ("DevMath-711 `unconstrained` `α=0.10`", dev_20splits_agg["unconstrained"]["0.10"]["table_C2_availability_M80"]),
        ("GPQA-Diamond `0.65x` `α=0.10`", gpqa_res["0.65x_a0.10"]["splits_20"]["table_C2_availability_M80"]),
        ("GPQA-Diamond `unconstrained` `α=0.10`", gpqa_res["unconstrained_a0.10"]["splits_20"]["table_C2_availability_M80"]),
        ("Pooled-Math-911 (含 DevMath 重叠) `0.65x` `α=0.10`", pool_res["0.65x_a0.10"]["splits_20"]["table_C2_availability_M80"]),
    ):
        for arm_n in ("Full_PACT", "Fixed_K6_ExactStop"):
            r = ag_d[arm_n]
            md.append(
                f"| {pname} | `{arm_n}` | `{r['feasible_n']}/20` | `{r['zero_submit_n']}` | `{r['eval_over_budget_n']}` | "
                f"`{r['cal_budget_infeasible_n']}` | `{r['uncertified_risk_n']}` | `{r['feasible_c100_mean']}` |"
            )

    md.extend([
        "",
        "### 3.1b 表 C1：各队列 `Full-PACT` vs `Fixed_K6_ExactStop` (`M=80`) 仅联合可行划分头对头配对结果",
        "",
        "| 队列 · 预算 · `α` | 联合可行 `n/20` | `Full-PACT` C100 | `K6+Exact` C100 | `ΔC100` Mean / Med `[IQR]` (pp) | 成本比 `ρ` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pname, ag_all in (
        ("DevMath-711 `0.65x` `α=0.10`", dev_20splits_agg["0.65x"]["0.10"]),
        ("DevMath-711 `0.65x` `α=0.15`", dev_20splits_agg["0.65x"]["0.15"]),
        ("DevMath-711 `unconstrained` `α=0.10`", dev_20splits_agg["unconstrained"]["0.10"]),
        ("GPQA-Diamond `0.65x` `α=0.10`", gpqa_res["0.65x_a0.10"]["splits_20"]),
        ("GPQA-Diamond `0.65x` `α=0.15`", gpqa_res["0.65x_a0.15"]["splits_20"]),
        ("GPQA-Diamond `unconstrained` `α=0.10`", gpqa_res["unconstrained_a0.10"]["splits_20"]),
        ("Pooled-Math-911 (含 DevMath 重叠) `0.65x` `α=0.10`", pool_res["0.65x_a0.10"]["splits_20"]),
    ):
        c1 = ag_all["table_C1_jointly_feasible_M80"]
        if c1["n_joint_feasible"] > 0:
            d_s = f"`{c1['delta_c100_mean_pp']:+.2f}` / `{c1['delta_c100_median_pp']:+.2f}` `[{c1['delta_c100_iqr_pp'][0]:+.1f}, {c1['delta_c100_iqr_pp'][1]:+.1f}]`"
            md.append(f"| {pname} | `{c1['n_joint_feasible']}/20` | `{c1['pact_c100_mean']}` | `{c1['k6_c100_mean']}` | {d_s} | `{c1['cost_ratio_rho_mean']}` |")
        else:
            md.append(f"| {pname} | `0/20` | — | — | — | — |")

    md.extend([
        "",
        "### 3.2 精确二项认证通过率 (`M=1` / `M=40` / `M=80`) 与 10,000 次向量化 T5 预演 (`DevMath-711`, `0.65x, α=δ=0.10, M=80`)",
        "",
        f"- **DevMath-711 经验稳态工作点 (`≤0.65×K8, r≤5%`)**：`Full-PACT` `(q={sim_out['empirical_devmath711_ops_065x']['Full_PACT']['q']:.3f}, r={sim_out['empirical_devmath711_ops_065x']['Full_PACT']['r']:.4f})`；`Fixed_K6_ExactStop` `(q={sim_out['empirical_devmath711_ops_065x']['Fixed_K6_ExactStop']['q']:.3f}, r={sim_out['empirical_devmath711_ops_065x']['Fixed_K6_ExactStop']['r']:.4f})`。",
        "",
        "| 场景 (`α=δ=0.10`) | `N_cal=200` | `N_cal=400` | `N_cal=700/600` (`600`) | `N_cal=1000` | `N_cal=1400` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for lbl in ("DevMath_FullPACT_emp_M1", "DevMath_FullPACT_emp_M40", "DevMath_FullPACT_emp_M80", "DevMath_K6Exact_emp_M80", "Ref_q075_r003_M80", "Ref_q075_r005_M80"):
        bmap = {r["n_cal"]: r["pass_prob"] for r in sim_out["exact_binomial_scaling"][lbl]}
        md.append(f"| `{lbl}` | `{100*bmap[200]:.1f}%` | `{100*bmap[400]:.1f}%` | `{100*bmap[600]:.1f}%` | `{100*bmap[1000]:.1f}%` | `{100*bmap[1400]:.1f}%` |")
    md.extend([
        "",
        "| `(N_cal, N_eval)` | `P(PACT 可行)` | `P(K6 可行)` | `P(联合可行)` | **正式区间非劣 `Tango CI下界>-2`** | **正式联合区间通过 (`Tango & Boot95上界<0.90`)** | 额外要求Eval风险≤10% | 点估计筛选参考 (`Δ≥-2 & ρ≤0.9`) | `ΔC100` Mean±SD `[P10, P90]` | 平均成本比 `ρ` |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sr in sim_out["mc_10k_simulation"]:
        p1090 = sr["jf_delta_c100_p10_p90_pp"]
        d_txt = f"`{sr['jf_delta_c100_mean_pp']:+.2f}±{sr['jf_delta_c100_sd_pp']:.2f}` `[{p1090[0]:+.1f}, {p1090[1]:+.1f}]`" if p1090 else "—"
        md.append(
            f"| `({sr['n_cal']}, {sr['n_eval']})` | `{100*sr['p_pact_feasible']:.2f}%` | `{100*sr['p_k6_feasible']:.2f}%` | `{100*sr['p_joint_feasible']:.2f}%` | "
            f"`{100*sr['p_tango_noninf_gt_m2']:.2f}%` | **`{100*sr['p_joint_ci_pass']:.2f}%`** | "
            f"`{100*sr['p_joint_ci_pass_extra_eval_risk_le_10']:.2f}%` | `{100*sr['power_uncond_point_noninf_m2pp_and_rho_le_090']:.2f}%` | "
            f"{d_txt} | `{sr['jf_rho_mean']}` |"
        )

    md.extend([
        "",
        "### 3.3 题源敏感性分析（`N_cal=1400, N_eval=1600`, `outer_seed=20261215`, `20,000` Boot, 留一题源剔除）",
        "",
        "> 说明：本表每次仅从校准/评测共同抽样池移除一个子来源并保持样本总规模不变，用于评估混合比例迁移风险，不代表在被移除子源上的域外测试，不得据此倒选正式题源。",
        "",
        "| 剔除来源 | 供样题池 `N` | 双方可行 (`n/10000`) | 点估计参考 (`n`) | Tango 区间非劣 (`n`) | **正式联合区间通过 (`%`)** | 额外Eval风险≤10% (`%`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for ls in sim_out["leave_one_source_out_1400_1600"]:
        md.append(
            f"| `{ls['removed_source']}` | {ls['donor_pool_n']} | `{ls['feasible_count']}` ({100*ls['p_joint_feasible']:.2f}%) | "
            f"`{ls['point_screen_count']}` | `{ls['pass_tango_delta_count']}` | **`{ls['pass_both_ci_count']}`** (`{100*ls['p_joint_ci_pass']:.2f}%`) | "
            f"`{ls['pass_both_extra_risk10_count']}` ({ls['pass_both_extra_risk10_count']/100:.2f}%) |"
        )

    md.extend([
        "",
        "## 4. 一键离线复现命令",
        "",
        "```powershell",
        r"Set-Location D:\project\RiCL-woDAG-v2",
        r".\.venv\Scripts\python.exe -B scripts\run_wp18_18_1_mainline_offline.py",
        "```",
    ])

    (OUT_DIR / "STAGE18_1_MAINLINE_OFFLINE_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[stage18.1] COMPLETE in {payload['meta']['elapsed_s']}s -> {OUT_DIR / 'STAGE18_1_MAINLINE_OFFLINE_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
