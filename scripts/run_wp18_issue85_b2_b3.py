"""Layer 3 B2 Supervised Controls, S+C (H2 Replacement Gate), & B3 True Counterfactual Audit.

Strictly offline (0 API / 0 GPU) and strictly read-only on frozen baselines.
Outputs under ``results/pact_wp18/issue85_p1_dev/b2_b3_supervised_and_counterfactual.json``.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import datetime as dt
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    LTT_DELTA,
    DecisionConfig,
    PolicySpec,
    build_prefix_state,
    calibrate_ltt_arm_p0,
    evaluate_s_plus_c_from_k4_reject_mask,
    extract_difficulty_feature_matrix,
    extract_k4_feature_matrix,
    fit_l2_huber,
    fit_sc_plugin_model,
    grade_canonical_submission,
    make_gid_cv_folds,
    predict_linear,
    replay_path_offline,
    run_direct_net_utility_crossfit_split,
    run_pred_correct_crossfit_split,
    run_sc_crossfit_split,
    score_sc_net_utility,
)
from ricl_experiment.pact.math_equivalence import online_prefix_cluster_answers
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp18_18_1_mainline_offline import _make_group_split_positions
from scripts.run_wp18_issue85_p0_audit import _write_json
from scripts.run_wp18_issue85_p1_dev import (
    DEVMATH_COHORTS,
    OUT_DIR,
    build_p0_arm_suite,
    load_devmath711_strict,
)
from scripts.wp17_common import load_all_diagnostic_cohorts

ALPHA = 0.15
CAP_FRAC = 0.65


def _eval_split_full_and_cond(
    arm: Mapping[str, Any],
    base_s_arm: Mapping[str, Any],
    cal_pos: np.ndarray,
    eval_pos: np.ndarray,
    full_k8_tok_vec: np.ndarray,
    *,
    alpha: float = ALPHA,
    budget_frac: float = CAP_FRAC,
    n_hypotheses: int = 80,
) -> dict[str, Any]:
    acc = np.asarray(arm["acc"], dtype=bool)
    corr = np.asarray(arm["corr"], dtype=bool)
    tok = np.asarray(arm["tok"], dtype=np.float64)
    b_cal = float(budget_frac) * float(np.mean(full_k8_tok_vec[cal_pos]))
    b_eval = float(budget_frac) * float(np.mean(full_k8_tok_vec[eval_pos]))

    ev = calibrate_ltt_arm_p0(
        acc[:, cal_pos],
        corr[:, cal_pos],
        tok[:, cal_pos],
        acc[:, eval_pos],
        corr[:, eval_pos],
        tok[:, eval_pos],
        (alpha,),
        n_hypotheses=n_hypotheses,
        delta=LTT_DELTA,
        budget_cap=b_cal,
        free_uncertified=True,
        risk_mode="selective",
    )[float(alpha)]

    certified = bool(ev["certified"])
    within_eval = True if not certified else bool(float(ev["mean_tok"]) <= b_eval + 1e-6)
    feasible = bool(certified and within_eval)
    n_acc = int(ev["n_acc"])
    if feasible:
        status = "FEASIBLE" if n_acc > 0 else "ZERO_SUBMIT"
    elif certified:
        status = "EVAL_OVER_BUDGET"
    else:
        ev_unc = calibrate_ltt_arm_p0(
            acc[:, cal_pos],
            corr[:, cal_pos],
            tok[:, cal_pos],
            acc[:, eval_pos],
            corr[:, eval_pos],
            tok[:, eval_pos],
            (alpha,),
            n_hypotheses=n_hypotheses,
            delta=LTT_DELTA,
            budget_cap=None,
            free_uncertified=True,
            risk_mode="selective",
        )[float(alpha)]
        status = "CAL_BUDGET_INFEASIBLE" if ev_unc["certified"] else "UNCERTIFIED_RISK"

    idx = int(ev["chosen_idx"])
    false_rej = 0
    saved_wrong = 0
    k4_act = 0
    k4_rej = 0
    if certified and idx >= 0:
        s_acc_e = np.asarray(base_s_arm["acc"][idx, eval_pos], dtype=bool)
        s_corr_e = np.asarray(base_s_arm["corr"][idx, eval_pos], dtype=bool)
        s_exit_e = np.asarray(base_s_arm["exit_k"][idx, eval_pos], dtype=np.int32)
        ev_acc_e = np.asarray(ev["ev_acc"], dtype=bool)
        k4_act = int(np.sum(s_exit_e > 4))
        rej_e = (s_exit_e > 4) & (~ev_acc_e) & s_acc_e
        # Exact K4 early rejections comparing exit_k or acceptance changes where S continued past 4
        if "exit_k" in arm:
            arm_exit_e = np.asarray(arm["exit_k"][idx, eval_pos], dtype=np.int32)
            rej_mask_e = (s_exit_e > 4) & (arm_exit_e == 4) & (~ev_acc_e)
            false_rej = int(np.sum(rej_mask_e & s_acc_e & s_corr_e))
            saved_wrong = int(np.sum(rej_mask_e & s_acc_e & (~s_corr_e)))
            k4_rej = int(np.sum(rej_mask_e))
        else:
            false_rej = int(np.sum(rej_e & s_corr_e))
            saved_wrong = int(np.sum(rej_e & (~s_corr_e)))

    ev_y_vec = (np.asarray(ev["ev_acc"], dtype=bool) & np.asarray(ev["ev_corr"], dtype=bool)) if feasible else np.zeros(len(eval_pos), dtype=bool)
    ev_tok_vec = np.asarray(ev["ev_tok"], dtype=np.float64) if feasible else np.zeros(len(eval_pos), dtype=np.float64)
    ev_acc_vec = np.asarray(ev["ev_acc"], dtype=bool) if feasible else np.zeros(len(eval_pos), dtype=bool)

    return {
        "status": status,
        "certified": certified,
        "within_eval": within_eval,
        "feasible": feasible,
        "chosen_idx": idx,
        "full_service_c100": float(ev["correct_per_100"]) if feasible else 0.0,
        "full_service_cov_pct": float(100.0 * ev["coverage"]) if feasible else 0.0,
        "full_service_tok": float(ev["mean_tok"]) if feasible else 0.0,
        "cond_c100": float(ev["correct_per_100"]),
        "cond_risk_pct": (100.0 * float(ev["conditional_risk"])) if ev["conditional_risk"] is not None else None,
        "mean_tok": float(ev["mean_tok"]),
        "false_reject_correct": false_rej,
        "saved_wrong": saved_wrong,
        "k4_active": k4_act,
        "k4_rejected": k4_rej,
        "ev_y_list": ev_y_vec.astype(int).tolist(),
        "ev_acc_list": ev_acc_vec.astype(int).tolist(),
        "ev_tok_list": [round(float(x), 1) for x in ev_tok_vec.tolist()],
    }


def _aggregate_b2_records(
    rows: Sequence[Mapping[str, Any]],
    s_rows: Sequence[Mapping[str, Any]],
    *,
    train_ms_list: Sequence[float] = (),
    infer_ms_list: Sequence[float] = (),
    n_candidates: int = 0,
    keep_vectors: bool = True,
) -> dict[str, Any]:
    n = len(rows)
    feas = [r for r in rows if r["feasible"]]
    s_feas_tok = [sr["mean_tok"] for r, sr in zip(rows, s_rows, strict=True) if r["feasible"] and sr["feasible"]]
    r_feas_tok = [r["mean_tok"] for r, sr in zip(rows, s_rows, strict=True) if r["feasible"] and sr["feasible"]]
    tok_ratio_vs_s = (
        round(float(np.mean([rt / max(1.0, st) for rt, st in zip(r_feas_tok, s_feas_tok, strict=True)])), 5)
        if r_feas_tok
        else None
    )
    risks = [float(r["cond_risk_pct"]) for r in feas if r["cond_risk_pct"] is not None]
    fail_counts: dict[str, int] = {}
    for r in rows:
        if not r["feasible"]:
            st = str(r["status"])
            fail_counts[st] = fail_counts.get(st, 0) + 1

    out: dict[str, Any] = {
        "n_splits_or_folds": n,
        "n_feasible": len(feas),
        "failures": fail_counts,
        "full_service_mean_c100": round(float(np.mean([r["full_service_c100"] for r in rows])), 4),
        "full_service_mean_tok": round(float(np.mean([r["full_service_tok"] for r in rows])), 1),
        "cond_feasible_mean_c100": round(float(np.mean([r["cond_c100"] for r in feas])), 4) if feas else None,
        "cond_feasible_mean_risk_pct": round(float(np.mean(risks)), 4) if risks else None,
        "cond_feasible_mean_tok": round(float(np.mean([r["mean_tok"] for r in feas])), 1) if feas else None,
        "tok_ratio_vs_S": tok_ratio_vs_s,
        "false_reject_correct_total": int(sum(int(r["false_reject_correct"]) for r in rows)),
        "saved_wrong_total": int(sum(int(r["saved_wrong"]) for r in rows)),
        "k4_active_total": int(sum(int(r["k4_active"]) for r in rows)),
        "k4_rejected_total": int(sum(int(r["k4_rejected"]) for r in rows)),
        "train_time_ms_mean": round(float(np.mean(train_ms_list)), 2) if train_ms_list else 0.0,
        "infer_time_ms_mean": round(float(np.mean(infer_ms_list)), 2) if infer_ms_list else 0.0,
        "n_candidate_configs": int(n_candidates),
    }
    if keep_vectors:
        out["per_split"] = [
            {
                "feasible": r["feasible"],
                "status": r["status"],
                "chosen_idx": r["chosen_idx"],
                "c100": round(r["cond_c100"], 4),
                "full_service_c100": round(r["full_service_c100"], 4),
                "mean_tok": round(r["mean_tok"], 1),
                "risk_pct": r["cond_risk_pct"],
                "ev_y_list": r["ev_y_list"],
                "ev_acc_list": r["ev_acc_list"],
                "ev_tok_list": r["ev_tok_list"],
            }
            for r in rows
        ]
    return out


def _run_b2_block_for_m(
    pool: dict[str, Any],
    suite: dict[str, Any],
    x_k4: np.ndarray,
    x_diff: np.ndarray,
    st4_tok_vec: np.ndarray,
    *,
    n_hypotheses: int,
    run_poly2: bool = False,
) -> dict[str, Any]:
    gids = pool["gids"]
    srcs = pool["srcs"]
    base_s = suite["arms"]["Stable"]
    full_k8_tok = suite["full_k8_tok_vec"]

    arm_names = [
        "S",
        "S+C",
        "B2_DifficultyOnly",
        "B2_PredContinueCorrect",
        "B2_DirectNetUtility",
        "S_TruncOnly_K4",
        "S_EqualCalls_Shuffle_mean30",
        "S_EqualCost_Shuffle_mean30",
    ]

    def _run_over_splits(
        split_pairs: list[tuple[str, np.ndarray, np.ndarray]],
        *,
        include_poly2: bool,
    ) -> dict[str, Any]:
        local_arms = [*arm_names, "B2_DirectNetUtility_Poly2"] if include_poly2 else list(arm_names)
        rows_by_arm: dict[str, list[dict[str, Any]]] = {nm: [] for nm in local_arms}
        train_ms: dict[str, list[float]] = {nm: [] for nm in local_arms}
        infer_ms: dict[str, list[float]] = {nm: [] for nm in local_arms}
        cand_counts: dict[str, int] = dict.fromkeys(local_arms, 1)

        for sp_idx, (_sp_tag, ci, ei) in enumerate(split_pairs):
            row_s = _eval_split_full_and_cond(base_s, base_s, ci, ei, full_k8_tok, n_hypotheses=n_hypotheses)
            rows_by_arm["S"].append(row_s)

            # S+C (= B2_SeparateActionModels) + TruncOnly + 30-rep shuffles
            sc_out = run_sc_crossfit_split(
                x_k4, gids, base_s, st4_tok_vec, full_k8_tok, ci, ei,
                alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses,
                compute_controls=True, shuffle_reps=30, seed=20261200 + sp_idx, policy_name="S+C",
            )
            rows_by_arm["S+C"].append(_eval_split_full_and_cond(sc_out["sc_arm"], base_s, ci, ei, full_k8_tok, n_hypotheses=n_hypotheses))
            train_ms["S+C"].append(sc_out["train_time_ms"])
            infer_ms["S+C"].append(sc_out["infer_time_ms"])
            cand_counts["S+C"] = sc_out["n_candidate_configs"]

            rows_by_arm["S_TruncOnly_K4"].append(_eval_split_full_and_cond(sc_out["trunc_arm"], base_s, ci, ei, full_k8_tok, n_hypotheses=n_hypotheses))

            # EqualCalls & EqualCost shuffle mean across 30 draws
            for shuf_key, masks_key in (("S_EqualCalls_Shuffle_mean30", "shuf_call_masks"), ("S_EqualCost_Shuffle_mean30", "shuf_cost_masks")):
                masks = sc_out[masks_key]
                rep_rows = []
                for r_i in range(masks.shape[0]):
                    sh_arm = evaluate_s_plus_c_from_k4_reject_mask(base_s, st4_tok_vec, masks[r_i], policy_name=shuf_key)
                    rep_rows.append(_eval_split_full_and_cond(sh_arm, base_s, ci, ei, full_k8_tok, n_hypotheses=n_hypotheses))
                feas_r = [rr for rr in rep_rows if rr["feasible"]]
                agg_row = {
                    "status": "FEASIBLE" if len(feas_r) >= 15 else "MIXED_SHUFFLE_FAIL",
                    "certified": len(feas_r) > 0,
                    "within_eval": len(feas_r) > 0,
                    "feasible": len(feas_r) == len(rep_rows),
                    "chosen_idx": -1,
                    "full_service_c100": float(np.mean([rr["full_service_c100"] for rr in rep_rows])),
                    "full_service_cov_pct": float(np.mean([rr["full_service_cov_pct"] for rr in rep_rows])),
                    "full_service_tok": float(np.mean([rr["full_service_tok"] for rr in rep_rows])),
                    "cond_c100": float(np.mean([rr["cond_c100"] for rr in feas_r])) if feas_r else 0.0,
                    "cond_risk_pct": float(np.mean([rr["cond_risk_pct"] for rr in feas_r if rr["cond_risk_pct"] is not None])) if feas_r else None,
                    "mean_tok": float(np.mean([rr["mean_tok"] for rr in feas_r])) if feas_r else 0.0,
                    "false_reject_correct": round(float(np.mean([rr["false_reject_correct"] for rr in rep_rows]))),
                    "saved_wrong": round(float(np.mean([rr["saved_wrong"] for rr in rep_rows]))),
                    "k4_active": row_s["k4_active"],
                    "k4_rejected": round(float(np.mean([rr["k4_rejected"] for rr in rep_rows]))),
                    "ev_y_list": [],
                    "ev_acc_list": [],
                    "ev_tok_list": [],
                }
                rows_by_arm[shuf_key].append(agg_row)

            # DifficultyOnly
            diff_out = run_sc_crossfit_split(
                x_diff, gids, base_s, st4_tok_vec, full_k8_tok, ci, ei,
                alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses,
                compute_controls=False, seed=20261300 + sp_idx, policy_name="B2_DifficultyOnly",
            )
            rows_by_arm["B2_DifficultyOnly"].append(_eval_split_full_and_cond(diff_out["sc_arm"], base_s, ci, ei, full_k8_tok, n_hypotheses=n_hypotheses))
            train_ms["B2_DifficultyOnly"].append(diff_out["train_time_ms"])
            infer_ms["B2_DifficultyOnly"].append(diff_out["infer_time_ms"])
            cand_counts["B2_DifficultyOnly"] = diff_out["n_candidate_configs"]

            # PredContinueCorrect
            pred_out = run_pred_correct_crossfit_split(
                x_k4, gids, base_s, st4_tok_vec, full_k8_tok, ci, ei,
                alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses,
                seed=20261400 + sp_idx,
            )
            rows_by_arm["B2_PredContinueCorrect"].append(_eval_split_full_and_cond(pred_out["sc_arm"], base_s, ci, ei, full_k8_tok, n_hypotheses=n_hypotheses))
            train_ms["B2_PredContinueCorrect"].append(pred_out["train_time_ms"])
            infer_ms["B2_PredContinueCorrect"].append(pred_out["infer_time_ms"])
            cand_counts["B2_PredContinueCorrect"] = pred_out["n_candidate_configs"]

            # DirectNetUtility (linear)
            dir_out = run_direct_net_utility_crossfit_split(
                x_k4, gids, base_s, st4_tok_vec, full_k8_tok, ci, ei,
                alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses,
                l2_grid=(1.0, 5.0), lam_grid=(0.5, 1.0, 2.0), mu_grid=(0.0, 0.05, 0.15),
                basis="linear", seed=20261500 + sp_idx, policy_name="B2_DirectNetUtility",
            )
            rows_by_arm["B2_DirectNetUtility"].append(_eval_split_full_and_cond(dir_out["sc_arm"], base_s, ci, ei, full_k8_tok, n_hypotheses=n_hypotheses))
            train_ms["B2_DirectNetUtility"].append(dir_out["train_time_ms"])
            infer_ms["B2_DirectNetUtility"].append(dir_out["infer_time_ms"])
            cand_counts["B2_DirectNetUtility"] = dir_out["n_candidate_configs"]

            if include_poly2:
                poly_out = run_direct_net_utility_crossfit_split(
                    x_k4, gids, base_s, st4_tok_vec, full_k8_tok, ci, ei,
                    alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=n_hypotheses,
                    l2_grid=(5.0,), lam_grid=(1.0,), mu_grid=(0.0, 0.05, 0.15),
                    basis="poly2", seed=20261600 + sp_idx, policy_name="B2_DirectNetUtility_Poly2",
                )
                rows_by_arm["B2_DirectNetUtility_Poly2"].append(_eval_split_full_and_cond(poly_out["sc_arm"], base_s, ci, ei, full_k8_tok, n_hypotheses=n_hypotheses))
                train_ms["B2_DirectNetUtility_Poly2"].append(poly_out["train_time_ms"])
                infer_ms["B2_DirectNetUtility_Poly2"].append(poly_out["infer_time_ms"])
                cand_counts["B2_DirectNetUtility_Poly2"] = poly_out["n_candidate_configs"]

        s_rows = rows_by_arm["S"]
        return {
            nm: _aggregate_b2_records(
                rows_by_arm[nm],
                s_rows,
                train_ms_list=train_ms[nm],
                infer_ms_list=infer_ms[nm],
                n_candidates=cand_counts[nm],
                keep_vectors=(nm in {"S", "S+C", "B2_DifficultyOnly", "B2_PredContinueCorrect", "B2_DirectNetUtility"}),
            )
            for nm in local_arms
        }

    splits_20 = [(f"split_{seed}", *_make_group_split_positions(gids, seed)) for seed in range(20)]
    loso_6 = [
        (
            holdout,
            np.asarray([i for i, s in enumerate(srcs) if s != holdout], dtype=np.int64),
            np.asarray([i for i, s in enumerate(srcs) if s == holdout], dtype=np.int64),
        )
        for holdout in DEVMATH_COHORTS
    ]
    res_splits = _run_over_splits(splits_20, include_poly2=run_poly2)
    print(f"[layer3-b2-b3] M={n_hypotheses} splits_20 complete", flush=True)
    res_loso = _run_over_splits(loso_6, include_poly2=False)
    print(f"[layer3-b2-b3] M={n_hypotheses} loso_6 complete", flush=True)
    return {
        "n_hypotheses": n_hypotheses,
        "splits_20": res_splits,
        "loso_6": res_loso,
    }


def _run_pzs_sc_check(cohorts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    pzs_pool = load_devmath711_strict(cohorts, wmap_key="p_zs")
    pzs_suite = build_p0_arm_suite(pzs_pool, include_shadow_1e10=False)
    x_k4_pzs = extract_k4_feature_matrix(pzs_pool["paths"], pzs_pool["scores"], horizon=8)
    st4_tok_pzs = np.asarray(
        [build_prefix_state(seq[:4], ws[:4], horizon=8, k=4).cum_tokens for seq, ws in zip(pzs_pool["paths"], pzs_pool["scores"], strict=True)],
        dtype=np.float64,
    )
    gids = pzs_pool["gids"]
    base_s = pzs_suite["arms"]["Stable"]
    full_k8 = pzs_suite["full_k8_tok_vec"]

    out: dict[str, Any] = {
        "n_problems": len(pzs_pool["pids"]),
        "missing_cohorts": pzs_pool["missing_wmap_cohorts"],
    }
    for m_hyp in (80, 320):
        s_rows = []
        sc_rows = []
        tr_rows = []
        for seed in range(20):
            ci, ei = _make_group_split_positions(gids, seed)
            s_rows.append(_eval_split_full_and_cond(base_s, base_s, ci, ei, full_k8, n_hypotheses=m_hyp))
            sc_out = run_sc_crossfit_split(
                x_k4_pzs, gids, base_s, st4_tok_pzs, full_k8, ci, ei,
                alpha=ALPHA, budget_frac=CAP_FRAC, n_hypotheses=m_hyp,
                compute_controls=True, shuffle_reps=1, seed=302600 + seed, policy_name="S+C",
            )
            sc_rows.append(_eval_split_full_and_cond(sc_out["sc_arm"], base_s, ci, ei, full_k8, n_hypotheses=m_hyp))
            tr_rows.append(_eval_split_full_and_cond(sc_out["trunc_arm"], base_s, ci, ei, full_k8, n_hypotheses=m_hyp))
        out[f"a0.15_cap0.65_m{m_hyp}"] = {
            "S": _aggregate_b2_records(s_rows, s_rows, keep_vectors=False),
            "S+C": _aggregate_b2_records(sc_rows, s_rows, keep_vectors=False),
            "S_TruncOnly_K4": _aggregate_b2_records(tr_rows, s_rows, keep_vectors=False),
        }
    return out


def _run_b3_audit(
    pool: dict[str, Any],
    x_k4: np.ndarray,
    full_k8_tok: np.ndarray,
    *,
    tau: float = 0.40,
    lam: float = 1.0,
    mu: float = 0.05,
) -> dict[str, Any]:
    pol_cont_s = PolicySpec("S", (6, 8), 8, het_tier1_agree=True, shrink_m=1.0)
    cfg = DecisionConfig(tau=float(tau))

    n_prob = len(pool["pids"])
    sub_y = np.zeros(n_prob, dtype=int)
    sub_w = np.zeros(n_prob, dtype=int)
    sub_a = np.zeros(n_prob, dtype=int)
    sub_tok = np.zeros(n_prob, dtype=np.float64)

    cont_y = np.zeros(n_prob, dtype=int)
    cont_w = np.zeros(n_prob, dtype=int)
    cont_a = np.zeros(n_prob, dtype=int)
    cont_tok = np.zeros(n_prob, dtype=np.float64)
    valid_submit = np.zeros(n_prob, dtype=bool)

    for p_i, (pid, seq, ws, ref) in enumerate(
        zip(pool["pids"], pool["paths"], pool["scores"], pool["refs"], strict=True)
    ):
        seq_h = seq[:8]
        ws_h = ws[:8]
        st4 = build_prefix_state(seq_h[:4], ws_h[:4], horizon=8, k=4, cluster_mode="v2_online", angle_mode="strict")
        raw4 = [
            None if (is_truncated_trace(t) or t.get("skip_prm") or not t.get("extracted_answer")) else str(t["extracted_answer"])
            for t in seq_h[:4]
        ]
        can4 = online_prefix_cluster_answers(raw4, angle_mode="strict")
        can8 = online_prefix_cluster_answers(
            [
                None if (is_truncated_trace(t) or t.get("skip_prm") or not t.get("extracted_answer")) else str(t["extracted_answer"])
                for t in seq_h
            ],
            angle_mode="strict",
        )

        valid_submit[p_i] = st4.leader is not None
        sy = (
            grade_canonical_submission(pid, st4.leader, ref, seq_h[:4], can4, cluster_mode="v2_online", angle_mode="strict", needs_audit_policy="keep_orig")
            if st4.leader is not None
            else False
        )
        sub_a[p_i] = int(st4.leader is not None)
        sub_y[p_i] = int(sy)
        sub_w[p_i] = int((st4.leader is not None) and (not sy))
        sub_tok[p_i] = float(st4.cum_tokens)

        out_s = replay_path_offline(seq_h, ws_h, pol_cont_s, cfg, cluster_mode="v2_online", angle_mode="strict")
        cy = (
            grade_canonical_submission(
                pid, out_s.canonical_answer, ref, seq_h[: out_s.k_used], can8[: out_s.k_used],
                cluster_mode="v2_online", angle_mode="strict", needs_audit_policy="keep_orig",
            )
            if out_s.accepted and out_s.canonical_answer is not None
            else False
        )
        cont_a[p_i] = int(out_s.accepted)
        cont_y[p_i] = int(cy)
        cont_w[p_i] = int(out_s.accepted and (not cy))
        cont_tok[p_i] = float(out_s.cum_tokens)

    # B3.1 Equivalence Check: Continue vs RejectNow (0, 0, 0)
    dy_rej = cont_y - 0
    dw_rej = cont_w - 0
    da_rej = cont_a - 0
    equiv_mismatches = int(
        np.sum(dy_rej != cont_y) + np.sum(dw_rej != cont_w) + np.sum(da_rej != cont_a)
    )

    # B3.2 True Counterfactual: ContinueThen_S vs SubmitNow (restricted to valid_submit)
    dy_cf = (cont_y - sub_y).astype(np.float64)
    dw_cf = (cont_w - sub_w).astype(np.float64)
    da_cf = (cont_a - sub_a).astype(np.float64)
    dtok_cf = (cont_tok - sub_tok).astype(np.float64)

    gids = pool["gids"]
    split_deltas_dir_minus_sep: list[float] = []
    dir_eval_utils: list[float] = []
    sep_eval_utils: list[float] = []
    dir_metrics_all: list[dict[str, float]] = []
    sep_metrics_all: list[dict[str, float]] = []
    split0_pair_diffs: np.ndarray | None = None

    flips_dir = {"W_to_Y": 0, "Y_to_W": 0, "Y_to_R": 0, "W_to_R": 0, "n_cont": 0, "n_eval": 0}
    flips_sep = {"W_to_Y": 0, "Y_to_W": 0, "Y_to_R": 0, "W_to_R": 0, "n_cont": 0, "n_eval": 0}

    for sp_seed in range(20):
        ci_raw, ei_raw = _make_group_split_positions(gids, sp_seed)
        ci = ci_raw[valid_submit[ci_raw]]
        ei = ei_raw[valid_submit[ei_raw]]
        cal_full_k8 = float(np.mean(full_k8_tok[ci]))
        u_vec_cal = dy_cf - float(lam) * (dw_cf - ALPHA * da_cf) - float(mu) * (dtok_cf / max(1.0, cal_full_k8))

        # Inner 5-fold GID CV to pick l2_reg in (1.0, 5.0)
        folds = make_gid_cv_folds(gids, ci, n_folds=5, seed=9100 + sp_seed)
        best_l2_dir, best_u_dir = 1.0, -1e9
        best_l2_sep, best_u_sep = 1.0, -1e9
        for l2 in (1.0, 5.0):
            u_d_oof: list[float] = []
            u_s_oof: list[float] = []
            for vf in folds:
                vf_set = set(vf.tolist())
                tf = np.asarray([p for p in ci.tolist() if p not in vf_set], dtype=np.int64)
                tf_k8 = float(np.mean(full_k8_tok[tf]))
                u_tf = dy_cf[tf] - float(lam) * (dw_cf[tf] - ALPHA * da_cf[tf]) - float(mu) * (dtok_cf[tf] / max(1.0, tf_k8))
                m_dir = fit_l2_huber(x_k4[tf], u_tf, l2_reg=l2, delta=1.35)
                act_d = predict_linear(m_dir, x_k4[vf]) > 0.0
                m_sep = fit_sc_plugin_model(x_k4[tf], dy_cf[tf], dw_cf[tf], da_cf[tf], dtok_cf[tf], tf_k8, l2_reg=l2)
                act_s = score_sc_net_utility(m_sep, x_k4[vf], alpha=ALPHA, lam=lam, mu=mu) > 0.0
                u_vf = dy_cf[vf] - float(lam) * (dw_cf[vf] - ALPHA * da_cf[vf]) - float(mu) * (dtok_cf[vf] / max(1.0, tf_k8))
                u_d_oof.extend(np.where(act_d, u_vf, 0.0).tolist())
                u_s_oof.extend(np.where(act_s, u_vf, 0.0).tolist())
            if float(np.mean(u_d_oof)) > best_u_dir:
                best_u_dir = float(np.mean(u_d_oof))
                best_l2_dir = l2
            if float(np.mean(u_s_oof)) > best_u_sep:
                best_u_sep = float(np.mean(u_s_oof))
                best_l2_sep = l2

        mod_dir = fit_l2_huber(x_k4[ci], u_vec_cal[ci], l2_reg=best_l2_dir, delta=1.35)
        mod_sep = fit_sc_plugin_model(x_k4[ci], dy_cf[ci], dw_cf[ci], da_cf[ci], dtok_cf[ci], cal_full_k8, l2_reg=best_l2_sep)

        cont_d = predict_linear(mod_dir, x_k4[ei]) > 0.0
        cont_s = score_sc_net_utility(mod_sep, x_k4[ei], alpha=ALPHA, lam=lam, mu=mu) > 0.0
        u_eval_truth = dy_cf[ei] - float(lam) * (dw_cf[ei] - ALPHA * da_cf[ei]) - float(mu) * (dtok_cf[ei] / max(1.0, cal_full_k8))
        real_u_d = np.where(cont_d, u_eval_truth, 0.0)
        real_u_s = np.where(cont_s, u_eval_truth, 0.0)
        if sp_seed == 0:
            split0_pair_diffs = real_u_d - real_u_s

        dir_eval_utils.append(float(np.mean(real_u_d)))
        sep_eval_utils.append(float(np.mean(real_u_s)))
        split_deltas_dir_minus_sep.append(float(np.mean(real_u_d - real_u_s)))

        for mask_act, metrics_list, flp in (
            (cont_d, dir_metrics_all, flips_dir),
            (cont_s, sep_metrics_all, flips_sep),
        ):
            fin_y = np.where(mask_act, cont_y[ei], sub_y[ei])
            fin_w = np.where(mask_act, cont_w[ei], sub_w[ei])
            fin_a = np.where(mask_act, cont_a[ei], sub_a[ei])
            fin_tok = np.where(mask_act, cont_tok[ei], sub_tok[ei])
            metrics_list.append(
                {
                    "y_pct": 100.0 * float(np.mean(fin_y)),
                    "w_pct": 100.0 * float(np.mean(fin_w)),
                    "cov_pct": 100.0 * float(np.mean(fin_a)),
                    "mean_tok": float(np.mean(fin_tok)),
                }
            )
            flp["n_cont"] += int(np.sum(mask_act))
            flp["n_eval"] += len(ei)
            flp["W_to_Y"] += int(np.sum(mask_act & (sub_w[ei] == 1) & (cont_y[ei] == 1)))
            flp["Y_to_W"] += int(np.sum(mask_act & (sub_y[ei] == 1) & (cont_w[ei] == 1)))
            flp["Y_to_R"] += int(np.sum(mask_act & (sub_y[ei] == 1) & (cont_a[ei] == 0)))
            flp["W_to_R"] += int(np.sum(mask_act & (sub_w[ei] == 1) & (cont_a[ei] == 0)))

    assert split0_pair_diffs is not None
    rng = np.random.default_rng(20261215)
    idx_boot = rng.integers(0, len(split0_pair_diffs), size=(2000, len(split0_pair_diffs)))
    boot_means = split0_pair_diffs[idx_boot].mean(axis=1)
    ci95_lo = float(np.percentile(boot_means, 2.5))
    ci95_hi = float(np.percentile(boot_means, 97.5))
    beats_verdict = bool(float(np.mean(split_deltas_dir_minus_sep)) > 0.0 and ci95_lo > 0.0)

    return {
        "b3_1_equivalence_continue_vs_reject": {
            "n_problems": n_prob,
            "mismatches_dy_dw_da_vs_cont": equiv_mismatches,
            "audit_passed": equiv_mismatches == 0,
            "note": "Continue vs Immediate Reject identically equals predicting continuation (Y, W, A); no causal identification gain over supervised continuation prediction.",
        },
        "b3_2_true_counterfactual_submit_vs_continue": {
            "n_valid_submit_k4": int(np.sum(valid_submit)),
            "tau": float(tau),
            "lam": float(lam),
            "mu": float(mu),
            "submit_now_always_mean": {
                "y_pct": round(100.0 * float(np.mean(sub_y[valid_submit])), 3),
                "w_pct": round(100.0 * float(np.mean(sub_w[valid_submit])), 3),
                "mean_tok": round(float(np.mean(sub_tok[valid_submit])), 1),
            },
            "continue_then_S_always_mean": {
                "y_pct": round(100.0 * float(np.mean(cont_y[valid_submit])), 3),
                "w_pct": round(100.0 * float(np.mean(cont_w[valid_submit])), 3),
                "cov_pct": round(100.0 * float(np.mean(cont_a[valid_submit])), 3),
                "mean_tok": round(float(np.mean(cont_tok[valid_submit])), 1),
            },
            "DirectNetUtility": {
                "mean_net_utility": round(float(np.mean(dir_eval_utils)), 5),
                "y_pct": round(float(np.mean([m["y_pct"] for m in dir_metrics_all])), 3),
                "w_pct": round(float(np.mean([m["w_pct"] for m in dir_metrics_all])), 3),
                "cov_pct": round(float(np.mean([m["cov_pct"] for m in dir_metrics_all])), 3),
                "mean_tok": round(float(np.mean([m["mean_tok"] for m in dir_metrics_all])), 1),
                "pooled_20split_flips": flips_dir,
            },
            "SeparateActionModels": {
                "mean_net_utility": round(float(np.mean(sep_eval_utils)), 5),
                "y_pct": round(float(np.mean([m["y_pct"] for m in sep_metrics_all])), 3),
                "w_pct": round(float(np.mean([m["w_pct"] for m in sep_metrics_all])), 3),
                "cov_pct": round(float(np.mean([m["cov_pct"] for m in sep_metrics_all])), 3),
                "mean_tok": round(float(np.mean([m["mean_tok"] for m in sep_metrics_all])), 1),
                "pooled_20split_flips": flips_sep,
            },
            "direct_minus_separate_net_utility_mean": round(float(np.mean(split_deltas_dir_minus_sep)), 5),
            "direct_minus_separate_20split_win_count": sum(1 for d in split_deltas_dir_minus_sep if d > 0.0),
            "split0_boot2000_ci95": [round(ci95_lo, 5), round(ci95_hi, 5)],
            "direct_beats_separate_with_ci_gt_0": beats_verdict,
            "verdict": "KEEP_DIRECT_EFFECT_CLAIM" if beats_verdict else "RETRACT_DIRECT_EFFECT_ALGO_CLAIM_KEEP_MECHANISM",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Layer 3 B2 supervised & B3 counterfactual audit.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()
    pool = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    suite = build_p0_arm_suite(pool, include_shadow_1e10=False)

    x_k4 = extract_k4_feature_matrix(pool["paths"], pool["scores"], horizon=8)
    x_diff = extract_difficulty_feature_matrix(pool["paths"])
    st4_tok_vec = np.asarray(
        [build_prefix_state(seq[:4], ws[:4], horizon=8, k=4).cum_tokens for seq, ws in zip(pool["paths"], pool["scores"], strict=True)],
        dtype=np.float64,
    )

    m80 = _run_b2_block_for_m(pool, suite, x_k4, x_diff, st4_tok_vec, n_hypotheses=80, run_poly2=True)
    m320 = _run_b2_block_for_m(pool, suite, x_k4, x_diff, st4_tok_vec, n_hypotheses=320, run_poly2=False)

    # Evaluate H2 replacement rule on LOSO 6-fold (M=80 and M=320)
    loso_s80 = m80["loso_6"]["S"]
    loso_sc80 = m80["loso_6"]["S+C"]
    loso_s320 = m320["loso_6"]["S"]
    loso_sc320 = m320["loso_6"]["S+C"]
    sp_sc80 = m80["splits_20"]["S+C"]
    sp_tr80 = m80["splits_20"]["S_TruncOnly_K4"]
    sp_shc80 = m80["splits_20"]["S_EqualCalls_Shuffle_mean30"]
    sp_shk80 = m80["splits_20"]["S_EqualCost_Shuffle_mean30"]

    h2_loso_pass_m80 = bool(
        loso_sc80["n_feasible"] >= loso_s80["n_feasible"]
        and loso_sc80["full_service_mean_c100"] >= loso_s80["full_service_mean_c100"] - 1e-6
        and loso_sc80["full_service_mean_tok"] < loso_s80["full_service_mean_tok"]
    )
    h2_loso_pass_m320 = bool(
        loso_sc320["n_feasible"] >= loso_s320["n_feasible"]
        and loso_sc320["full_service_mean_c100"] >= loso_s320["full_service_mean_c100"] - 1e-6
        and loso_sc320["full_service_mean_tok"] < loso_s320["full_service_mean_tok"]
    )
    beats_controls_20 = bool(
        sp_sc80["full_service_mean_c100"] > sp_tr80["full_service_mean_c100"] - 1e-6
        and sp_sc80["full_service_mean_c100"] > sp_shc80["full_service_mean_c100"] - 1e-6
        and sp_sc80["full_service_mean_c100"] > sp_shk80["full_service_mean_c100"] - 1e-6
    )
    h2_replaces_s = bool(h2_loso_pass_m80 and h2_loso_pass_m320 and beats_controls_20)

    pzs_sc = _run_pzs_sc_check(cohorts)
    print("[layer3-b2-b3] p_zs check complete", flush=True)
    b3_res = _run_b3_audit(pool, x_k4, suite["full_k8_tok_vec"])
    print("[layer3-b2-b3] B3 audit complete", flush=True)

    payload = {
        "git_head": _git_head(),
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "protocol": {"alpha": ALPHA, "cap_frac": CAP_FRAC, "n_problems": len(pool["pids"])},
        "b2_m80": m80,
        "b2_m320": m320,
        "p_zs_sc_check": pzs_sc,
        "h2_replacement_gate": {
            "h2_loso_pass_m80": h2_loso_pass_m80,
            "h2_loso_pass_m320": h2_loso_pass_m320,
            "beats_trunc_and_shuffles_20splits": beats_controls_20,
            "h2_replaces_s": h2_replaces_s,
            "locked_A_arm": "S+C" if h2_replaces_s else "Stable",
        },
        "b3_audit": b3_res,
    }
    out_path = args.out_dir / "b2_b3_supervised_and_counterfactual.json"
    _write_json(out_path, payload)
    print(
        f"[layer3-b2-b3] COMPLETE in {time.perf_counter() - t0:.2f}s -> {out_path} | "
        f"H2_replace={h2_replaces_s} -> A={'S+C' if h2_replaces_s else 'Stable'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
