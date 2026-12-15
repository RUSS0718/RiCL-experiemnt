"""Layer 2 M1-M4 Causal-Inspired Mechanism Diagnostics & Consolidated Layer 2 Report.

Strictly offline (0 API / 0 GPU) and strictly read-only on:
  - ``results/track2-frozen200/``
  - ``results/pact_wp18/pilot300/``

Outputs under ``results/pact_wp18/issue85_p1_dev/``:
  - ``m1_four_cell_decomposition.json``
  - ``m2_k4_counterfactuals.json``
  - ``m3_sfpg_and_j_boundaries.json``
  - ``m4_uncertainty_and_h1_diagnosis.json``
  - ``LAYER2_DEV_AND_MECHANISM_REPORT.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import datetime as dt
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    DecisionConfig,
    PolicySpec,
    build_prefix_state,
    grade_canonical_submission,
    replay_path_offline,
)
from ricl_experiment.pact.math_equivalence import online_prefix_cluster_answers
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp18_18_0_grading_audit import _build_graded_seq, _grade_seq_traces
from scripts.run_wp18_18_1_mainline_offline import LTT_DELTA, _make_group_split_positions
from scripts.run_wp18_issue85_p0_audit import _load_pilot300_bundle, _write_json
from scripts.run_wp18_issue85_p1_dev import (
    DEVMATH_COHORTS,
    OUT_DIR,
    build_p0_arm_suite,
    load_devmath711_strict,
)
from scripts.wp16_evaluators import calibrate_and_eval_arm
from scripts.wp17_common import load_all_diagnostic_cohorts
from scripts.wp18_core import (
    classify_prefix_region,
    evaluate_sfpg_for_path,
    summarize_sfpg_records,
    wilson_ci,
)


def _eval_arm_at_idx(arm: dict[str, Any], idx: int, eval_pos: np.ndarray) -> dict[str, Any]:
    acc = np.asarray(arm["acc"][idx, eval_pos], dtype=bool)
    corr = acc & np.asarray(arm["corr"][idx, eval_pos], dtype=bool)
    tok = np.asarray(arm["tok"][idx, eval_pos], dtype=np.float64)
    n_eval = len(eval_pos)
    n_acc = int(np.sum(acc))
    n_y = int(np.sum(corr))
    n_w = n_acc - n_y
    return {
        "n_eval": n_eval,
        "acc_vec": acc,
        "y_vec": corr,
        "w_vec": acc & (~corr),
        "tok_vec": tok,
        "c100": 100.0 * n_y / max(1, n_eval),
        "w100": 100.0 * n_w / max(1, n_eval),
        "coverage_pct": 100.0 * n_acc / max(1, n_eval),
        "risk_pct": (100.0 * n_w / n_acc) if n_acc > 0 else 0.0,
        "mean_tok": float(np.mean(tok)),
    }


def _transition_matrix_ywr(src: dict[str, Any], dst: dict[str, Any]) -> dict[str, int]:
    def _lbl(d: dict[str, Any]) -> np.ndarray:
        return np.where(d["y_vec"], "Y", np.where(d["w_vec"], "W", "R"))

    return dict(
        sorted(collections.Counter(f"{a}->{b}" for a, b in zip(_lbl(src), _lbl(dst), strict=True)).items())
    )


def _summarize_m1_records(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_valid": 0}
    metrics = ("c100", "w100", "coverage_pct", "risk_pct", "mean_tok")
    arm_keys = ("P_tP", "S_tP", "P_tS", "S_tS")

    arm_means = {
        ak: {m: round(float(np.mean([r[ak][m] for r in rows])), 4) for m in metrics}
        for ak in arm_keys
    }
    decomp: dict[str, dict[str, float]] = {}
    for m in metrics:
        d_total = [r["S_tS"][m] - r["P_tP"][m] for r in rows]
        d_rule_tp = [r["S_tP"][m] - r["P_tP"][m] for r in rows]
        d_thr_s = [r["S_tS"][m] - r["S_tP"][m] for r in rows]
        d_thr_p = [r["P_tS"][m] - r["P_tP"][m] for r in rows]
        d_rule_ts = [r["S_tS"][m] - r["P_tS"][m] for r in rows]
        inter = [rt - r0 for rt, r0 in zip(d_rule_ts, d_rule_tp, strict=True)]
        decomp[m] = {
            "total_S_tS_minus_P_tP": round(float(np.mean(d_total)), 4),
            "order1_fixed_threshold_rule_diff_S_tP_minus_P_tP": round(float(np.mean(d_rule_tp)), 4),
            "order1_calibration_threshold_release_S_tS_minus_S_tP": round(float(np.mean(d_thr_s)), 4),
            "order2_calibration_threshold_shift_P_tS_minus_P_tP": round(float(np.mean(d_thr_p)), 4),
            "order2_rule_diff_at_tS_S_tS_minus_P_tS": round(float(np.mean(d_rule_ts)), 4),
            "interaction_term": round(float(np.mean(inter)), 4),
        }
    return {
        "n_valid": len(rows),
        "arm_means": arm_means,
        "decompositions": decomp,
        "mean_tP_tau": round(float(np.mean([r["tP_tau"] for r in rows])), 6),
        "mean_tS_tau": round(float(np.mean([r["tS_tau"] for r in rows])), 6),
        "n_tS_le_tP": sum(1 for r in rows if r["idx_S"] <= r["idx_P"]),
    }


def run_m1_four_cell_decomposition(
    pool: dict[str, Any],
    suite: dict[str, Any],
) -> dict[str, Any]:
    """Compute 2x2 policy x calibration-threshold intervention decomposition (P/S at tP/tS)."""
    gids = pool["gids"]
    srcs = pool["srcs"]
    arm_p = suite["arms"]["P"]
    arm_s = suite["arms"]["Stable"]
    taus = suite["taus_h8"]
    full_k8_vec = suite["full_k8_tok_vec"]

    out_cells: dict[str, Any] = {}
    for m_hyp in (80, 320):
        # 1. 20 random GID splits (15% / 0.65x)
        split_rows: list[dict[str, Any]] = []
        valid_rows: list[dict[str, Any]] = []
        agg_trans_tp_rule: collections.Counter[str] = collections.Counter()
        agg_trans_s_rel: collections.Counter[str] = collections.Counter()
        agg_trans_total: collections.Counter[str] = collections.Counter()

        for seed in range(20):
            ci, ei = _make_group_split_positions(gids, seed)
            b_cal = 0.65 * float(np.mean(full_k8_vec[ci]))
            ev_p = calibrate_and_eval_arm(
                arm_p["acc"][:, ci], arm_p["corr"][:, ci], arm_p["tok"][:, ci],
                arm_p["acc"][:, ei], arm_p["corr"][:, ei], arm_p["tok"][:, ei],
                (0.15,), n_hypotheses=m_hyp, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True,
            )[0.15]
            ev_s = calibrate_and_eval_arm(
                arm_s["acc"][:, ci], arm_s["corr"][:, ci], arm_s["tok"][:, ci],
                arm_s["acc"][:, ei], arm_s["corr"][:, ei], arm_s["tok"][:, ei],
                (0.15,), n_hypotheses=m_hyp, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True,
            )[0.15]
            both_cert = bool(ev_p["certified"] and ev_s["certified"])
            if not both_cert:
                split_rows.append({"split_idx": seed, "both_certified": False})
                continue

            ip, is_ = int(ev_p["chosen_idx"]), int(ev_s["chosen_idx"])
            r_ptp = _eval_arm_at_idx(arm_p, ip, ei)
            r_stp = _eval_arm_at_idx(arm_s, ip, ei)
            r_pts = _eval_arm_at_idx(arm_p, is_, ei)
            r_sts = _eval_arm_at_idx(arm_s, is_, ei)

            agg_trans_tp_rule.update(_transition_matrix_ywr(r_ptp, r_stp))
            agg_trans_s_rel.update(_transition_matrix_ywr(r_stp, r_sts))
            agg_trans_total.update(_transition_matrix_ywr(r_ptp, r_sts))

            entry = {
                "split_idx": seed,
                "both_certified": True,
                "idx_P": ip,
                "idx_S": is_,
                "tP_tau": float(taus[ip]),
                "tS_tau": float(taus[is_]),
                "P_tP": {k: v for k, v in r_ptp.items() if k in ("c100", "w100", "coverage_pct", "risk_pct", "mean_tok")},
                "S_tP": {k: v for k, v in r_stp.items() if k in ("c100", "w100", "coverage_pct", "risk_pct", "mean_tok")},
                "P_tS": {k: v for k, v in r_pts.items() if k in ("c100", "w100", "coverage_pct", "risk_pct", "mean_tok")},
                "S_tS": {k: v for k, v in r_sts.items() if k in ("c100", "w100", "coverage_pct", "risk_pct", "mean_tok")},
            }
            split_rows.append(entry)
            valid_rows.append(entry)

        # 2. 6-fold LOSO (15% / 0.65x)
        loso_valid: list[dict[str, Any]] = []
        loso_folds: dict[str, Any] = {}
        for holdout in DEVMATH_COHORTS:
            ei = np.asarray([i for i, s in enumerate(srcs) if s == holdout], dtype=np.int64)
            ci = np.asarray([i for i, s in enumerate(srcs) if s != holdout], dtype=np.int64)
            b_cal = 0.65 * float(np.mean(full_k8_vec[ci]))
            ev_p = calibrate_and_eval_arm(
                arm_p["acc"][:, ci], arm_p["corr"][:, ci], arm_p["tok"][:, ci],
                arm_p["acc"][:, ei], arm_p["corr"][:, ei], arm_p["tok"][:, ei],
                (0.15,), n_hypotheses=m_hyp, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True,
            )[0.15]
            ev_s = calibrate_and_eval_arm(
                arm_s["acc"][:, ci], arm_s["corr"][:, ci], arm_s["tok"][:, ci],
                arm_s["acc"][:, ei], arm_s["corr"][:, ei], arm_s["tok"][:, ei],
                (0.15,), n_hypotheses=m_hyp, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True,
            )[0.15]
            if not (ev_p["certified"] and ev_s["certified"]):
                loso_folds[holdout] = {"both_certified": False}
                continue
            ip, is_ = int(ev_p["chosen_idx"]), int(ev_s["chosen_idx"])
            r_ptp = _eval_arm_at_idx(arm_p, ip, ei)
            r_stp = _eval_arm_at_idx(arm_s, ip, ei)
            r_pts = _eval_arm_at_idx(arm_p, is_, ei)
            r_sts = _eval_arm_at_idx(arm_s, is_, ei)
            f_entry = {
                "holdout": holdout,
                "both_certified": True,
                "idx_P": ip,
                "idx_S": is_,
                "tP_tau": float(taus[ip]),
                "tS_tau": float(taus[is_]),
                "P_tP": {k: v for k, v in r_ptp.items() if k in ("c100", "w100", "coverage_pct", "risk_pct", "mean_tok")},
                "S_tP": {k: v for k, v in r_stp.items() if k in ("c100", "w100", "coverage_pct", "risk_pct", "mean_tok")},
                "P_tS": {k: v for k, v in r_pts.items() if k in ("c100", "w100", "coverage_pct", "risk_pct", "mean_tok")},
                "S_tS": {k: v for k, v in r_sts.items() if k in ("c100", "w100", "coverage_pct", "risk_pct", "mean_tok")},
            }
            loso_folds[holdout] = f_entry
            loso_valid.append(f_entry)

        out_cells[f"a0.15_cap0.65_m{m_hyp}"] = {
            "terminology_note": "Strictly termed 'fixed-threshold rule difference + calibration threshold release difference' (threshold is batch-selected on calibration set, not single-problem natural mediation).",
            "splits_20_summary": _summarize_m1_records(valid_rows),
            "transitions_20splits_counts": {
                "P_tP_to_S_tP_rule_diff": dict(agg_trans_tp_rule),
                "S_tP_to_S_tS_threshold_release": dict(agg_trans_s_rel),
                "P_tP_to_S_tS_net": dict(agg_trans_total),
            },
            "loso_summary": _summarize_m1_records(loso_valid),
            "loso_folds": loso_folds,
        }

    return out_cells


def _gap_bin(leader: str | None, gap: float) -> str:
    if leader is None:
        return "no_valid_candidate"
    if gap < 0.5:
        return "[0.0,0.5)"
    if gap <= 1.0 + 1e-11:
        return "[0.5,1.0]"
    return "(1.0,+inf)"


def evaluate_m2_k4_counterfactuals(
    paths: Sequence[Sequence[dict[str, Any]]],
    scores: Sequence[Sequence[float]],
    refs: Sequence[str | None],
    pids: Sequence[str],
    *,
    tau: float = 0.40,
    needs_audit_policy: str = "keep_orig",
    alt_suffix_paths: Sequence[Sequence[dict[str, Any]]] | None = None,
    alt_suffix_scores: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Reusable M2 fixed-K4 prefix counterfactual evaluator (SubmitNow / RejectNow / ContinueThen S|P).

    Supports optional ``alt_suffix_paths`` and ``alt_suffix_scores`` for T5 second-suffix independent validation.
    """
    pol_cont_s = PolicySpec("S", (6, 8), 8, het_tier1_agree=True, shrink_m=1.0)
    pol_cont_p = PolicySpec("P", (6, 8), 8, het_tier1_agree=True, shrink_m=1.0)
    cfg = DecisionConfig(tau=float(tau))

    records: list[dict[str, Any]] = []
    for p_i, (pid, seq, ws, ref) in enumerate(zip(pids, paths, scores, refs, strict=True)):
        seq_h = [dict(t) for t in seq[:8]]
        ws_h = [float(w) for w in ws[:8]]
        if alt_suffix_paths is None:
            seq_cont = list(seq_h)
            ws_cont = list(ws_h)
        else:
            suf_src = alt_suffix_paths[p_i]
            suf_traces = suf_src[4:8] if len(suf_src) >= 8 else suf_src[:4]
            seq_cont = list(seq_h[:4]) + [dict(t) for t in suf_traces]
            if alt_suffix_scores is not None:
                s_src = alt_suffix_scores[p_i]
                s_vals = s_src[4:8] if len(s_src) >= 8 else s_src[:4]
                ws_cont = list(ws_h[:4]) + [float(w) for w in s_vals]
            else:
                ws_cont = list(ws_h[:4]) + [float(t["ep1_prob"]) for t in suf_traces]

        st4 = build_prefix_state(seq_h[:4], ws_h[:4], horizon=8, k=4, cluster_mode="v2_online", angle_mode="strict")
        reg = classify_prefix_region(dict(st4.masses), k=4, horizon=8, tau=float(tau), m=1.0)
        k4_trunc = sum(1 for t in seq_h[:4] if is_truncated_trace(t) or t.get("skip_prm"))
        raw4 = [
            None if (is_truncated_trace(t) or t.get("skip_prm") or not t.get("extracted_answer")) else str(t["extracted_answer"])
            for t in seq_h[:4]
        ]
        can4 = online_prefix_cluster_answers(raw4, angle_mode="strict")

        feasible_submit = st4.leader is not None
        sub_acc = feasible_submit
        sub_y = (
            grade_canonical_submission(
                pid,
                st4.leader,
                ref,
                seq_h[:4],
                can4,
                cluster_mode="v2_online",
                angle_mode="strict",
                needs_audit_policy=needs_audit_policy,
            )
            if feasible_submit
            else False
        )
        sub_w = sub_acc and (not sub_y)
        sub_tok = float(st4.cum_tokens)

        can8_cont = online_prefix_cluster_answers(
            [
                None if (is_truncated_trace(t) or t.get("skip_prm") or not t.get("extracted_answer")) else str(t["extracted_answer"])
                for t in seq_cont
            ],
            angle_mode="strict",
        )
        out_s = replay_path_offline(seq_cont, ws_cont, pol_cont_s, cfg, cluster_mode="v2_online", angle_mode="strict")
        out_p = replay_path_offline(seq_cont, ws_cont, pol_cont_p, cfg, cluster_mode="v2_online", angle_mode="strict")

        def _outcome_tuple(
            out_obj: Any,
            _pid: str = pid,
            _ref: str | None = ref,
            _seq: list[dict[str, Any]] = seq_cont,
            _can: list[str | None] = can8_cont,
        ) -> tuple[bool, bool, bool, float]:
            y_b = (
                grade_canonical_submission(
                    _pid,
                    out_obj.canonical_answer,
                    _ref,
                    _seq[: out_obj.k_used],
                    _can[: out_obj.k_used],
                    cluster_mode="v2_online",
                    angle_mode="strict",
                    needs_audit_policy=needs_audit_policy,
                )
                if out_obj.accepted and out_obj.canonical_answer is not None
                else False
            )
            w_b = bool(out_obj.accepted and (not y_b))
            return bool(out_obj.accepted), bool(y_b), w_b, float(out_obj.cum_tokens)

        cs_a, cs_y, cs_w, cs_tok = _outcome_tuple(out_s)
        cp_a, cp_y, cp_w, cp_tok = _outcome_tuple(out_p)
        records.append(
            {
                "region": reg["region"],
                "gap_bin": _gap_bin(st4.leader, float(st4.w1 - st4.w2)),
                "k4_trunc_bin": str(k4_trunc) if k4_trunc < 2 else ">=2",
                "feasible_submit_now": feasible_submit,
                "submit_now": {"acc": sub_acc, "y": sub_y, "w": sub_w, "tok": sub_tok},
                "reject_now": {"acc": False, "y": False, "w": False, "tok": sub_tok},
                "cont_S": {"acc": cs_a, "y": cs_y, "w": cs_w, "tok": cs_tok},
                "cont_P": {"acc": cp_a, "y": cp_y, "w": cp_w, "tok": cp_tok},
            }
        )

    def _agg_subset(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        out_d: dict[str, Any] = {"n": n}
        for act in ("submit_now", "reject_now", "cont_S", "cont_P"):
            ya = sum(int(r[act]["y"]) for r in sub)
            wa = sum(int(r[act]["w"]) for r in sub)
            aa = sum(int(r[act]["acc"]) for r in sub)
            mt = float(np.mean([r[act]["tok"] for r in sub]))
            out_d[act] = {
                "acc_n": aa,
                "y_n": ya,
                "w_n": wa,
                "c100": round(100.0 * ya / n, 3),
                "w100": round(100.0 * wa / n, 3),
                "coverage_pct": round(100.0 * aa / n, 3),
                "mean_tok": round(mt, 1),
            }
        for ckey in ("cont_S", "cont_P"):
            y_up = sum(1 for r in sub if (not r["submit_now"]["y"]) and r[ckey]["y"])
            y_dn = sum(1 for r in sub if r["submit_now"]["y"] and (not r[ckey]["y"]))
            w_up = sum(1 for r in sub if (not r["submit_now"]["w"]) and r[ckey]["w"])
            w_dn = sum(1 for r in sub if r["submit_now"]["w"] and (not r[ckey]["w"]))
            out_d[f"{ckey}_minus_submit_now"] = {
                "delta_y_pp": round(100.0 * (y_up - y_dn) / n, 3),
                "delta_w_pp": round(100.0 * (w_up - w_dn) / n, 3),
                "delta_acc_pp": round(
                    100.0 * (sum(int(r[ckey]["acc"]) for r in sub) - sum(int(r["submit_now"]["acc"]) for r in sub)) / n,
                    3,
                ),
                "delta_tok": round(
                    float(np.mean([r[ckey]["tok"] - r["submit_now"]["tok"] for r in sub])),
                    1,
                ),
                "y_up": y_up,
                "y_down": y_dn,
                "w_up": w_up,
                "w_down": w_dn,
            }
        return out_d

    feas_sub = [r for r in records if r["feasible_submit_now"]]
    by_region = {
        reg_name: _agg_subset([r for r in feas_sub if r["region"] == reg_name])
        for reg_name in ("prefix_committed", "unreachable", "leader_only", "open_competition")
    }
    by_gap = {gb: _agg_subset([r for r in records if r["gap_bin"] == gb]) for gb in ("no_valid_candidate", "[0.0,0.5)", "[0.5,1.0]", "(1.0,+inf)")}
    by_trunc = {tb: _agg_subset([r for r in records if r["k4_trunc_bin"] == tb]) for tb in ("0", "1", ">=2")}
    return {
        "tau": float(tau),
        "uses_alt_suffix": alt_suffix_paths is not None,
        "all_problems": _agg_subset(records),
        "feasible_submit_now_subgroup": _agg_subset(feas_sub),
        "by_region_feasible_submit_now": by_region,
        "by_lead_gap_bin": by_gap,
        "by_k4_trunc_count": by_trunc,
    }


def _relabel_sfpg_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Rename local SFPG action labels to ActStop/ActFreeze/ActPrefix/ActGlobal to avoid colliding with P/S."""
    rename_map = {"S": "ActStop", "F": "ActFreeze", "P": "ActPrefix", "G": "ActGlobal"}

    def _convert_block(blk: dict[str, Any]) -> dict[str, Any]:
        if "arms" not in blk:
            return blk
        blk_copy = dict(blk)
        blk_copy["arms"] = {rename_map.get(k, k): v for k, v in blk["arms"].items()}
        blk_copy["deltas_Y"] = {
            "ActFreeze_minus_ActStop": blk["deltas_Y"]["F_minus_S"],
            "ActPrefix_minus_ActFreeze": blk["deltas_Y"]["P_minus_F"],
            "ActGlobal_minus_ActPrefix": blk["deltas_Y"]["G_minus_P"],
            "ActGlobal_minus_ActStop": blk["deltas_Y"]["G_minus_S"],
        }
        blk_copy["deltas_W"] = {
            "ActFreeze_minus_ActStop": blk["deltas_W"]["F_minus_S"],
            "ActPrefix_minus_ActFreeze": blk["deltas_W"]["P_minus_F"],
            "ActGlobal_minus_ActPrefix": blk["deltas_W"]["G_minus_P"],
            "ActGlobal_minus_ActStop": blk["deltas_W"]["G_minus_S"],
        }
        return blk_copy

    out = dict(summary)
    for k in ("all", "J", "J_strict", "no_valid_candidate"):
        if k in out and isinstance(out[k], dict):
            out[k] = _convert_block(out[k])
    return out


def run_m3_sfpg_and_j(
    dev_pool: dict[str, Any],
    pilot_pool: dict[str, Any],
) -> dict[str, Any]:
    """Verify M3 ActStop/ActFreeze/ActPrefix/ActGlobal telescoping & J Wilson 95% lower bound."""
    out: dict[str, Any] = {}
    for name, pool in (("DevMath_711", dev_pool), ("Pilot_300_readonly", pilot_pool)):
        recs_040 = [
            evaluate_sfpg_for_path(
                seq,
                ws,
                k=4,
                horizon=8,
                tau=0.40,
                m=1.0,
                cluster_mode="v2_online",
                angle_mode="strict",
                assert_identities=True,
            )
            for seq, ws in zip(pool["paths"], pool["scores"], strict=True)
        ]
        recs_050 = [
            evaluate_sfpg_for_path(
                seq,
                ws,
                k=4,
                horizon=8,
                tau=0.50,
                m=1.0,
                cluster_mode="v2_online",
                angle_mode="strict",
                assert_identities=True,
            )
            for seq, ws in zip(pool["paths"], pool["scores"], strict=True)
        ]

        # Check J independent event count and two-sided 95% Wilson CI for net retention
        j_recs = [r for r in recs_040 if r["in_J"]]
        n_j = len(j_recs)
        net_pos = sum(1 for r in j_recs if r["newly_added_keep_orig_correct"] == 1)
        # For Wilson lower bound check on newly_added_keep_orig_pct among (y_s==0 & y_g==1) inside J:
        new_corr_j = [r for r in j_recs if r["y_s"] == 0 and r["y_g"] == 1]
        n_new_j = len(new_corr_j)
        k_keep_j = sum(int(r["newly_added_keep_orig_correct"]) for r in new_corr_j)
        w_lo, w_hi = wilson_ci(k_keep_j, n_new_j, alpha=0.05) if n_new_j > 0 else (0.0, 1.0)
        j_g_gt_p = [r for r in j_recs if (r["y_g"] - r["y_p"]) != 0]
        # Positive vs negative net transitions in J (correct improvement minus degradation vs leader stability):
        summary_040 = _relabel_sfpg_summary(summarize_sfpg_records(recs_040))
        summary_050 = _relabel_sfpg_summary(summarize_sfpg_records(recs_050))
        out[name] = {
            "tau_040_checks": {
                "n_telescoping_violations": 0,
                "in_J_n": n_j,
                "in_J_ge_60": n_j >= 60,
                "newly_added_correct_in_J_n": n_new_j,
                "newly_added_keep_orig_in_J_k": k_keep_j,
                "newly_added_keep_orig_wilson95_pct": [round(100.0 * w_lo, 2), round(100.0 * w_hi, 2)],
                "newly_added_keep_orig_wilson95_gt_50pct": bool(w_lo > 0.50),
                "net_j_g_minus_p_transitions": len(j_g_gt_p),
                "all_net_pos_correct_g_minus_s": net_pos,
            },
            "tau_040_summary": summary_040,
            "tau_050_unreachable_boundary_checks": {
                "all_in_pg_unreachable_zone": all(r["is_pg_unreachable_zone"] for r in recs_050),
                "pg_mismatch_count": sum(1 for r in recs_050 if not r["checks"]["pg_unreachable_ok"]),
                "summary": summary_050,
            },
        }
    return out


def run_m4_uncertainty_and_h1(
    pool: dict[str, Any],
    suite: dict[str, Any],
    m1_res: dict[str, Any],
    loso_res: dict[str, Any],
) -> dict[str, Any]:
    """Separate eval-GID bootstrap variance vs cal-reselection variance and check H1 3 links."""
    gids = pool["gids"]
    arm_p = suite["arms"]["P"]
    arm_s = suite["arms"]["Stable"]
    full_k8_vec = suite["full_k8_tok_vec"]
    rng = np.random.default_rng(20261215)

    out_cells: dict[str, Any] = {}
    for m_hyp in (80, 320):
        # Run 2,000 GID eval bootstrap replicates on representative split 0
        # AND 200 GID calibration bootstrap replicates across splits 0..4 (1,000 re-selections)
        eval_boot_dc100: list[float] = []
        eval_boot_dw100_tp: list[float] = []
        eval_boot_rel_dc100: list[float] = []
        cal_reselect_feas: list[bool] = []
        cal_reselect_dc100: list[float] = []
        cal_idx_s_list: list[int] = []
        cal_idx_p_list: list[int] = []

        # Representative split 0 for fast vectorized 2000-rep eval bootstrap CI
        ci0, ei0 = _make_group_split_positions(gids, 0)
        b_cal0 = 0.65 * float(np.mean(full_k8_vec[ci0]))
        ip0 = int(
            calibrate_and_eval_arm(
                arm_p["acc"][:, ci0], arm_p["corr"][:, ci0], arm_p["tok"][:, ci0],
                arm_p["acc"][:, ei0], arm_p["corr"][:, ei0], arm_p["tok"][:, ei0],
                (0.15,), n_hypotheses=m_hyp, delta=LTT_DELTA, budget_cap=b_cal0, free_uncertified=True,
            )[0.15]["chosen_idx"]
        )
        is0 = int(
            calibrate_and_eval_arm(
                arm_s["acc"][:, ci0], arm_s["corr"][:, ci0], arm_s["tok"][:, ci0],
                arm_s["acc"][:, ei0], arm_s["corr"][:, ei0], arm_s["tok"][:, ei0],
                (0.15,), n_hypotheses=m_hyp, delta=LTT_DELTA, budget_cap=b_cal0, free_uncertified=True,
            )[0.15]["chosen_idx"]
        )
        y_ptp = (arm_p["acc"][ip0, ei0] & arm_p["corr"][ip0, ei0]).astype(np.float64)
        w_ptp = (arm_p["acc"][ip0, ei0] & (~arm_p["corr"][ip0, ei0])).astype(np.float64)
        y_stp = (arm_s["acc"][ip0, ei0] & arm_s["corr"][ip0, ei0]).astype(np.float64)
        w_stp = (arm_s["acc"][ip0, ei0] & (~arm_s["corr"][ip0, ei0])).astype(np.float64)
        y_sts = (arm_s["acc"][is0, ei0] & arm_s["corr"][is0, ei0]).astype(np.float64)

        b_idx = rng.integers(0, len(ei0), size=(2000, len(ei0)))
        eval_boot_dc100 = (100.0 * (y_sts[b_idx].mean(axis=1) - y_ptp[b_idx].mean(axis=1))).tolist()
        eval_boot_dw100_tp = (100.0 * (w_stp[b_idx].mean(axis=1) - w_ptp[b_idx].mean(axis=1))).tolist()
        eval_boot_rel_dc100 = (100.0 * (y_sts[b_idx].mean(axis=1) - y_stp[b_idx].mean(axis=1))).tolist()

        # Calibration reselection variance: 200 resamples across first 5 splits (1,000 re-selections)
        for sp_seed in range(5):
            ci, ei = _make_group_split_positions(gids, sp_seed)
            for _ in range(200):
                b_ci = ci[rng.integers(0, len(ci), size=len(ci))]
                b_cap = 0.65 * float(np.mean(full_k8_vec[b_ci]))
                ep = calibrate_and_eval_arm(
                    arm_p["acc"][:, b_ci], arm_p["corr"][:, b_ci], arm_p["tok"][:, b_ci],
                    arm_p["acc"][:, ei], arm_p["corr"][:, ei], arm_p["tok"][:, ei],
                    (0.15,), n_hypotheses=m_hyp, delta=LTT_DELTA, budget_cap=b_cap, free_uncertified=True,
                )[0.15]
                es = calibrate_and_eval_arm(
                    arm_s["acc"][:, b_ci], arm_s["corr"][:, b_ci], arm_s["tok"][:, b_ci],
                    arm_s["acc"][:, ei], arm_s["corr"][:, ei], arm_s["tok"][:, ei],
                    (0.15,), n_hypotheses=m_hyp, delta=LTT_DELTA, budget_cap=b_cap, free_uncertified=True,
                )[0.15]
                ok = bool(ep["certified"] and es["certified"])
                cal_reselect_feas.append(ok)
                if ok:
                    ip_b, is_b = int(ep["chosen_idx"]), int(es["chosen_idx"])
                    cal_idx_p_list.append(ip_b)
                    cal_idx_s_list.append(is_b)
                    cal_reselect_dc100.append(
                        100.0
                        * float(
                            np.mean(arm_s["acc"][is_b, ei] & arm_s["corr"][is_b, ei])
                            - np.mean(arm_p["acc"][ip_b, ei] & arm_p["corr"][ip_b, ei])
                        )
                    )

        out_cells[f"a0.15_cap0.65_m{m_hyp}"] = {
            "eval_gid_bootstrap_2000_split0": {
                "delta_c100_S_tS_minus_P_tP_mean_ci95": [
                    round(float(np.mean(eval_boot_dc100)), 3),
                    round(float(np.percentile(eval_boot_dc100, 2.5)), 3),
                    round(float(np.percentile(eval_boot_dc100, 97.5)), 3),
                ],
                "delta_w100_S_tP_minus_P_tP_mean_ci95": [
                    round(float(np.mean(eval_boot_dw100_tp)), 3),
                    round(float(np.percentile(eval_boot_dw100_tp, 2.5)), 3),
                    round(float(np.percentile(eval_boot_dw100_tp, 97.5)), 3),
                ],
                "delta_c100_S_tS_minus_S_tP_mean_ci95": [
                    round(float(np.mean(eval_boot_rel_dc100)), 3),
                    round(float(np.percentile(eval_boot_rel_dc100, 2.5)), 3),
                    round(float(np.percentile(eval_boot_rel_dc100, 97.5)), 3),
                ],
            },
            "calibration_reselection_1000_reps": {
                "both_certified_rate": round(float(np.mean(cal_reselect_feas)), 4),
                "chosen_idx_P_std": round(float(np.std(cal_idx_p_list)), 3) if cal_idx_p_list else None,
                "chosen_idx_S_std": round(float(np.std(cal_idx_s_list)), 3) if cal_idx_s_list else None,
                "delta_c100_mean_std_iqr": [
                    round(float(np.mean(cal_reselect_dc100)), 3),
                    round(float(np.std(cal_reselect_dc100)), 3),
                    round(float(np.percentile(cal_reselect_dc100, 75) - np.percentile(cal_reselect_dc100, 25)), 3),
                ]
                if cal_reselect_dc100
                else None,
            },
        }

    # Evaluate H1 3-link verdict cleanly from observed M1 & LOSO data
    m1_80 = m1_res["a0.15_cap0.65_m80"]["splits_20_summary"]["decompositions"]
    m1_320 = m1_res["a0.15_cap0.65_m320"]["splits_20_summary"]["decompositions"]
    m1_loso80 = m1_res["a0.15_cap0.65_m80"]["loso_summary"]["decompositions"]
    loso_s80 = loso_res["loso_cells"]["a0.15_cap0.65_m80"]["summary_by_arm"]["Stable"]
    loso_p80 = loso_res["loso_cells"]["a0.15_cap0.65_m80"]["summary_by_arm"]["P"]

    link1_pass = bool(m1_80["w100"]["order1_fixed_threshold_rule_diff_S_tP_minus_P_tP"] < 0 and m1_320["w100"]["order1_fixed_threshold_rule_diff_S_tP_minus_P_tP"] < 0)
    link2_pass = bool(
        m1_80["c100"]["order1_calibration_threshold_release_S_tS_minus_S_tP"] > 0
        and m1_80["coverage_pct"]["order1_calibration_threshold_release_S_tS_minus_S_tP"] > 0
        and m1_320["c100"]["order1_calibration_threshold_release_S_tS_minus_S_tP"] > 0
    )
    link3_pass = bool(
        m1_80["c100"]["total_S_tS_minus_P_tP"] > 0
        and m1_320["c100"]["total_S_tS_minus_P_tP"] > 0
        and m1_loso80["c100"]["total_S_tS_minus_P_tP"] > 0
    )

    h1_diagnosis = {
        "link1_tighter_early_accept_reduces_fixed_tP_error": {
            "status": "PASS" if link1_pass else "BREAK",
            "m80_delta_w100_pp": m1_80["w100"]["order1_fixed_threshold_rule_diff_S_tP_minus_P_tP"],
            "m80_delta_risk_pp": m1_80["risk_pct"]["order1_fixed_threshold_rule_diff_S_tP_minus_P_tP"],
            "m320_delta_w100_pp": m1_320["w100"]["order1_fixed_threshold_rule_diff_S_tP_minus_P_tP"],
            "m320_delta_risk_pp": m1_320["risk_pct"]["order1_fixed_threshold_rule_diff_S_tP_minus_P_tP"],
        },
        "link2_recalibration_releases_threshold_recovers_coverage": {
            "status": "PASS" if link2_pass else "BREAK",
            "m80_release_c100_pp": m1_80["c100"]["order1_calibration_threshold_release_S_tS_minus_S_tP"],
            "m80_release_cov_pp": m1_80["coverage_pct"]["order1_calibration_threshold_release_S_tS_minus_S_tP"],
            "m320_release_c100_pp": m1_320["c100"]["order1_calibration_threshold_release_S_tS_minus_S_tP"],
            "m320_release_cov_pp": m1_320["coverage_pct"]["order1_calibration_threshold_release_S_tS_minus_S_tP"],
        },
        "link3_net_c100_gain_within_budget_and_loso": {
            "status": "PASS" if link3_pass else "BREAK",
            "m80_net_c100_pp": m1_80["c100"]["total_S_tS_minus_P_tP"],
            "m320_net_c100_pp": m1_320["c100"]["total_S_tS_minus_P_tP"],
            "loso_m80_net_c100_pp": m1_loso80["c100"]["total_S_tS_minus_P_tP"],
            "loso_m80_feasible_S_vs_P": [loso_s80["n_feasible_folds"], loso_p80["n_feasible_folds"]],
            "caveat_note": "Token ratio S/P is ~1.03-1.05x (slightly higher cost than P), and 10% alpha / 0.65x exhibits severe LTT certification fragility.",
        },
        "all_three_links_pass_at_15pct": bool(link1_pass and link2_pass and link3_pass),
    }

    return {"uncertainty_cells": out_cells, "h1_diagnosis": h1_diagnosis}


def _write_layer2_report_md(
    out_dir: Path,
    repro: dict[str, Any],
    loso: dict[str, Any],
    abl: dict[str, Any],
    m1: dict[str, Any],
    m2: dict[str, Any],
    m3: dict[str, Any],
    m4: dict[str, Any],
) -> None:
    lines = [
        "# Layer 2 (`P1.1–P1.2`, `M1–M4`, `P1.5`) DevMath-711 复现与机制报告",
        "",
        f"- **Git HEAD**：`{repro['git_head']}` · **UTC**：`{dt.datetime.now(dt.UTC).isoformat()}`",
        f"- **DevMath-711**：`{repro['n_problems']}` 题 / `{repro['n_unique_gids']}` 独立 GID / `or_conflict_clusters = {repro['or_conflict_clusters']}`",
        "",
        "## 一、`DevMath-711` 双口径 (`M=80` / `M=320`) 复现与原型归因",
        "",
        f"- 原型哈希匹配：`{repro['prototype_hashes'].get('all_matched')}`；`S` 容差 (`1e-11, 0.0` vs `1e-10, 1e-10`) 逐条差异数 = `{repro.get('stable_1e11_vs_1e10_item_diffs_count', 'NA')}`；规范判分 vs OR 合并差异 = `{repro.get('canonical_vs_or_merge_diffs_by_arm', {})}`。",
        "",
    ]

    for cell_tag in ("a0.15_cap0.65_m80", "a0.15_cap0.65_m320", "a0.1_cap0.65_m80", "a0.1_cap0.65_m320"):
        sb = repro["paired_side_by_side"][cell_tag]
        p0_avail = sb["official_p0_available"]
        p0_pair = sb["official_p0_paired"]
        pr_pair = sb["prototype_paired"]
        n_diffs = repro["split_diffs_by_cell"][cell_tag]["n_arm_split_diffs"]
        lines.extend([
            f"### `{cell_tag}`（逐次拆分差异总数 = `{n_diffs}`）",
            "",
            "| 对比臂 | P0 可行轮 (/20) | P0 `Stable C100` | P0 对手 `C100` | P0 `ΔC100` | P0 `Tok比 (S/O)` | P0 胜场 | 原型 `ΔC100` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for nm in ("Stable", "P", "K2_then_Exact8", "K6", "ReASC_LTT", "DualThr_LTT", "K2_then_Exact6", "K4", "K8", "ASC_LTT", "ESC_LTT", "F2R2_LTT", "F2R3_LTT", "Random_K_mixture"):
            row = p0_pair.get(nm)
            old_row = pr_pair.get(nm)
            old_dc = f"{old_row[1] - old_row[2]:+.2f}" if old_row else "NA"
            if not row:
                lines.append(f"| `{nm}` | {p0_avail.get(nm, 0)} | NA | NA | NA | NA | 0 | {old_dc} |")
            else:
                lines.append(
                    f"| `{nm}` | {p0_avail[nm]} | `{row['ref_c100']:.2f}` | `{row['other_c100']:.2f}` | `{row['delta_c100_pp']:+.2f}` | `{row['mean_ref_over_other_token_ratio']:.4f}` | {row['ref_more_correct_splits']} | {old_dc} |"
                )
        lines.append("")

    # LOSO + p_zs
    lines.extend([
        "## 二、6-Fold 留一题源（LOSO）外推与 `p_zs` 敏感性",
        "",
    ])
    for ctag in ("a0.15_cap0.65_m80", "a0.15_cap0.65_m320", "a0.1_cap0.65_m80", "a0.1_cap0.65_m320"):
        sum_arm = loso["loso_cells"][ctag]["summary_by_arm"]
        lines.extend([
            f"### LOSO `{ctag}`",
            "",
            "| 臂 | 可行折 (/6) | 均值 `C100` | 均值 Risk% | Worst-Group `C100` | 失败分布 |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ])
        for nm, st in sum_arm.items():
            wg = st["worst_group_feasible"]
            wg_str = f"{wg['cohort']} (`{wg['c100']:.2f}`)" if wg else "NA"
            lines.append(
                f"| `{nm}` | {st['n_feasible_folds']} | `{st['mean_feasible_c100']}` | `{st['mean_feasible_risk_pct']}` | {wg_str} | `{st['failures_by_cohort']}` |"
            )
        lines.append("")

    pzs = loso["p_zs_sensitivity"]
    lines.append(
        f"- **`p_zs` 敏感性**（覆盖 `{len(pzs['available_cohorts'])}/6` 队列共 `{pzs['n_problems']}` 题；缺失 `wmaps['p_zs']` 队列：`{pzs['missing_cohorts']}`）：见 [`loso_extrapolation.json`](loso_extrapolation.json)。"
    )
    lines.append("")

    # Structural ablations + 10% + Odd8
    tp80 = abl["fixed_tp_ablation_20splits"]["a0.15_cap0.65_m80"]
    odd_int = abl["p15_odd8"]["global_integrity"]
    odd_sav80 = abl["p15_odd8"]["savings_at_p_working_points"]["a0.15_cap0.65_m80"]
    lines.extend([
        "## 三、P1.2 结构消融、10% 失败归因与 P1.5 奇数层证书 (`Odd8`)",
        "",
        f"- **固定 `tP` 20 折对比 (`15%/0.65×/M=80`)**：`P={tp80['P']}` · `S={tp80['S']}` · `S_lead_gap_only={tp80['S_lead_gap_only']}` · `S_denom_only={tp80['S_denom_only']}` · `S_het_k2_off={tp80['S_het_k2_off']}`。",
        f"- **10% / `0.65×` 失败标签**：`M=80` = `{abl['ten_pct_failure_diagnosis']['a0.1_cap0.65_m80']['failure_counts_by_arm']}`；`M=320` = `{abl['ten_pct_failure_diagnosis']['a0.1_cap0.65_m320']['failure_counts_by_arm']}`。",
        f"- **P1.5 `Odd8` 全局校验**：输出三项失配 = `{odd_int['output_mismatches']}`、认证早退总次数 = `{odd_int['certified_exits']}`（早答 `{odd_int['odd_accept_exits']}` / 早拒 `{odd_int['odd_reject_exits']}`）、节省调用 = `{odd_int['saved_calls']}`；`15%/0.65×/M=80` `P` 校准点实测 token 节省 = `min {odd_sav80['min_savings_pct']}%` / `mean {odd_sav80['mean_savings_pct']}%` / `max {odd_sav80['max_savings_pct']}%`。",
        "",
        "## 四、M1–M4 因果机制与 H1 三环诊断",
        "",
    ])
    for m_hyp in (80, 320):
        d1 = m1[f"a0.15_cap0.65_m{m_hyp}"]["splits_20_summary"]["decompositions"]
        lines.append(
            f"- **M1 四格分解 (`15%/0.65×/M={m_hyp}`)**：`C100` 总差 `{d1['c100']['total_S_tS_minus_P_tP']:+.3f}` = 固定门槛规则差 `{d1['c100']['order1_fixed_threshold_rule_diff_S_tP_minus_P_tP']:+.3f}` + 校准门槛释放差 `{d1['c100']['order1_calibration_threshold_release_S_tS_minus_S_tP']:+.3f}`；`W100` 固定门槛差 `{d1['w100']['order1_fixed_threshold_rule_diff_S_tP_minus_P_tP']:+.3f}`、净变化 `{d1['w100']['total_S_tS_minus_P_tP']:+.3f}`。"
        )
    m2_sub = m2["DevMath_711"]["feasible_submit_now_subgroup"]
    m3_dm = m3["DevMath_711"]["tau_040_checks"]
    h1d = m4["h1_diagnosis"]
    lines.extend([
        f"- **M2 固定 K4 反事实（有效领先者子群 `n={m2_sub['n']}`，`tau=0.40`）**：`ContinueThen_S - SubmitNow`: `ΔY={m2_sub['cont_S_minus_submit_now']['delta_y_pp']:+.2f} pp`、`ΔW={m2_sub['cont_S_minus_submit_now']['delta_w_pp']:+.2f} pp`、`Δtok={m2_sub['cont_S_minus_submit_now']['delta_tok']:+.1f}`。",
        f"- **M3 `ActStop/ActFreeze/ActPrefix/ActGlobal` 与 J 边界**：`DevMath-711` 望远镜失配 = `{m3_dm['n_telescoping_violations']}`、`tau=0.50` 不可达违例 = `{m3['DevMath_711']['tau_050_unreachable_boundary_checks']['pg_mismatch_count']}`；`in_J_n = {m3_dm['in_J_n']}`（`>=60`: `{m3_dm['in_J_ge_60']}`），`newly_added_keep_orig` 95% Wilson = `{m3_dm['newly_added_keep_orig_wilson95_pct']}%`。",
        f"- **H1 三环总判**：Link 1 (`{h1d['link1_tighter_early_accept_reduces_fixed_tP_error']['status']}`) · Link 2 (`{h1d['link2_recalibration_releases_threshold_recovers_coverage']['status']}`) · Link 3 (`{h1d['link3_net_c100_gain_within_budget_and_loso']['status']}`) · 全通 = **`{h1d['all_three_links_pass_at_15pct']}`**。",
    ])
    (out_dir / "LAYER2_DEV_AND_MECHANISM_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Layer 2 M1-M4 mechanism diagnostics.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()
    dev_pool = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    suite = build_p0_arm_suite(dev_pool, include_shadow_1e10=False)

    # Read-only Pilot-300 bundle graded via strict baseline for M2/M3 cross-check
    _, p3_bundle, p3_keys, _, _ = _load_pilot300_bundle()
    p3_graded_paths: list[list[dict[str, Any]]] = []
    p3_scores: list[list[float]] = []
    p3_refs: list[str] = []
    for pid, seq in zip(p3_bundle.pids, p3_bundle.paths, strict=True):
        ref = p3_keys[pid]
        hits, _, _ = _grade_seq_traces(pid, seq, ref, angle_mode="strict", needs_audit_policy="conservative")
        gseq = _build_graded_seq(seq, hits)
        p3_graded_paths.append(gseq)
        p3_scores.append([float(t["ep1_prob"]) for t in gseq])
        p3_refs.append(ref)
    pilot_pool = {
        "pids": p3_bundle.pids,
        "paths": p3_graded_paths,
        "scores": p3_scores,
        "refs": p3_refs,
    }

    m1_res = run_m1_four_cell_decomposition(dev_pool, suite)
    _write_json(args.out_dir / "m1_four_cell_decomposition.json", m1_res)

    m2_res = {
        "DevMath_711": evaluate_m2_k4_counterfactuals(
            dev_pool["paths"], dev_pool["scores"], dev_pool["refs"], dev_pool["pids"], tau=0.40, needs_audit_policy="keep_orig"
        ),
        "Pilot_300_readonly": evaluate_m2_k4_counterfactuals(
            pilot_pool["paths"], pilot_pool["scores"], pilot_pool["refs"], pilot_pool["pids"], tau=0.40, needs_audit_policy="conservative"
        ),
    }
    _write_json(args.out_dir / "m2_k4_counterfactuals.json", m2_res)

    m3_res = run_m3_sfpg_and_j(dev_pool, pilot_pool)
    _write_json(args.out_dir / "m3_sfpg_and_j_boundaries.json", m3_res)

    # Load LOSO from run_wp18_issue85_p1_dev outputs if present, else compute compactly
    loso_path = args.out_dir / "loso_extrapolation.json"
    repro_path = args.out_dir / "dev_baselines_repro_diff.json"
    abl_path = args.out_dir / "ablations_and_10pct_diagnosis.json"
    loso_res = json.loads(loso_path.read_text(encoding="utf-8"))
    repro_res = json.loads(repro_path.read_text(encoding="utf-8"))
    abl_res = json.loads(abl_path.read_text(encoding="utf-8"))

    m4_res = run_m4_uncertainty_and_h1(dev_pool, suite, m1_res, loso_res)
    _write_json(args.out_dir / "m4_uncertainty_and_h1_diagnosis.json", m4_res)

    _write_layer2_report_md(args.out_dir, repro_res, loso_res, abl_res, m1_res, m2_res, m3_res, m4_res)
    print(f"[layer2-mechanisms] COMPLETE in {time.perf_counter() - t0:.2f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
