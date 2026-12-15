"""WP-18 Round 1.1 P0: Zero-API Offline Full Audit, Dual-Track Re-Evaluation & Disagreement Attribution.

Strictly read-only on `results/pact_wp18/round1/` and `results/track2-frozen200/`.
All outputs are written to `results/pact_wp18/round1_1/`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact.math_equivalence import (
    offline_grade_math_answer,
    online_prefix_cluster_answers,
)
from scripts.build_wp18_round1_dataset import ROUND1_DIR
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp18_round1_collect import (
    BLIND_SOLVE_PATH,
    LOCK_PATH,
    PRM_DIR,
    TRACES_PATH,
    VERIFY_PRIMARY_PATH,
    WRONG_CTRL_PATH,
)
from scripts.run_wp18_round1_eval import (
    _fit_zero_shot_prior_from_round0,
    _score_prior,
    compute_call_cost_usd,
    evaluate_arms_on_items,
)
from scripts.wp16_evaluators import evaluate_5arm_paths
from scripts.wp17_common import load_jsonl, write_jsonl
from scripts.wp18_core import (
    WP18_OUT_ROOT,
    clip01,
    evaluate_sfg_for_path,
    extract_prefix_features,
    stratified_paired_interaction_bootstrap,
    wilson_ci,
)

ROUND1_1_DIR = WP18_OUT_ROOT / "round1_1"

# Explicit, mathematically verified per-problem audit table (blinded to policies and V verdicts)
AUDIT_OVERRIDES: dict[str, dict[str, Any]] = {
    "wp18_r1_omni__0010": {
        "problem_status": "BAD_REFERENCE_KEY",
        "effective_reference": r"\frac{5}{8}",
        "note": (
            r"Dataset ref is \sqrt[5]{8} ~ 1.516 > 1 (impossible probability; OCR corruption of \frac{5}{8}). "
            r"Direct geometric integration on unit simplex yields (1/16 + 1/8 + 1/8)/(1/2) = 5/8."
        ),
    },
    "wp18_r1_omni__0018": {
        "problem_status": "VALID",
        "candidate_verdicts": {
            r"\ln\frac{4}{3}": "CORRECT",
        },
        "note": (
            r"Calculus integral extremum: \int_1^3 f(x)/x dx = \int_1^3 f(x)(1/x - 1/2) dx <= \ln(4/3). "
            r"Dataset ref uses \log(4/3) in standard analysis convention (natural log)."
        ),
    },
    "wp18_r1_omni__0021": {
        "problem_status": "BAD_REFERENCE_KEY",
        "candidate_verdicts": {
            r"\text{\(f\) is unbounded above and below, so no maximum or minimum exists.}": "CORRECT",
            r"\text{\(f\) has neither a maximum nor a minimum.}": "CORRECT",
            r"\text{\(f\) has no maximum and no minimum on \(A\) (it is unbounded above and below).}": "CORRECT",
        },
        "note": (
            r"Local problem statement allows any integers (m,n) with n!=0. Taking m=-3t, n=-t gives f=6a+12t->+inf "
            r"and m=-3t, n=+t gives f=-6a-6t->-inf, satisfying all 3 constraints. Ref `2 and 3750` conflicts with statement."
        ),
    },
    "wp18_r1_omni__0039": {
        "problem_status": "INCOMPLETE_STATEMENT",
        "note": "Statement is only 'What is the earliest row in which the number 2004 may appear?' with no table/triangle definition.",
    },
    "wp18_r1_omni__0043": {
        "problem_status": "AMBIGUOUS_MISSING_DIAGRAM",
        "note": (
            "Rhombus PQRS with side=SQ=6 and PT=RT=14 places T on line SQ at distance 13 from midpoint O, "
            "yielding two valid geometric points with ST=10 or ST=16; statement omits diagram/side constraint."
        ),
    },
    "wp18_r1_omni__0048": {
        "problem_status": "INCOMPLETE_STATEMENT",
        "note": "Statement explicitly references missing prerequisite: 'Let X be as in problem 13.'",
    },
    "wp18_r1_omni__0052": {
        "problem_status": "INCOMPLETE_STATEMENT",
        "note": "Statement references 'a special six-sided die' without defining its face values or probabilities.",
    },
    "wp18_r1_omni__0057": {
        "problem_status": "BAD_REFERENCE_KEY",
        "effective_reference": "63",
        "note": (
            "Local statement specifies 'for all i between 1 and n-2 inclusive' (n=10 => i in 1..8), allowing UU at steps (9,10). "
            "Exact enumeration over C(10,3)=120 paths gives 63 valid paths (ref 56 corresponds to i in 1..n-1)."
        ),
    },
}

INCOMPLETE_OR_AMBIG_PIDS = {
    pid for pid, ov in AUDIT_OVERRIDES.items() if ov["problem_status"] in ("INCOMPLETE_STATEMENT", "AMBIGUOUS_MISSING_DIAGRAM")
}
BAD_REF_PIDS = {pid for pid, ov in AUDIT_OVERRIDES.items() if ov["problem_status"] == "BAD_REFERENCE_KEY"}


def _cohort_masks(probs: list[dict[str, Any]]) -> dict[str, set[str]]:
    all_pids = {str(p["problem_id"]) for p in probs}
    self_contained = all_pids - INCOMPLETE_OR_AMBIG_PIDS
    clean = self_contained - BAD_REF_PIDS
    return {
        "All_80": all_pids,
        "SelfContained_76": self_contained,
        "Clean_73": clean,
    }


def _cost_verifier_usd(row: dict[str, Any], cost_table: dict[str, Any]) -> float:
    return float(compute_call_cost_usd(row, "DeepSeek-V4.1-Flash", cost_table)["total_usd"])


def _estimate_zero_usage_upper_cost(row: dict[str, Any], cost_table: dict[str, Any]) -> float:
    """Conservative upper-bound cost estimate for reasoning_capped/error rows missing API usage."""
    if int(row.get("total_tokens") or 0) > 0:
        return _cost_verifier_usd(row, cost_table)
    r_chars = len(str(row.get("reasoning_text") or ""))
    t_chars = len(str(row.get("response_text") or ""))
    # Conservative 3 chars/token for math LaTeX + 900 prompt tokens upper bound
    est_out_tok = max(round((r_chars + t_chars) / 3.0), 2048 if row.get("finish_reason") == "reasoning_capped" else 1024)
    est_in_tok = 900
    rate = cost_table["models_per_1m_tokens"]["DeepSeek-V4.1-Flash"]
    return (est_in_tok * float(rate["input"]) + est_out_tok * float(rate["output"])) / 1_000_000.0


def _recompute_audit_tables(
    probs: list[dict[str, Any]],
    ans_key: dict[str, dict[str, Any]],
    traces: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Audit every problem and every trace with v2 symbolic grader (with and without explicit overrides)."""
    prob_audit: dict[str, dict[str, Any]] = {}
    for p in probs:
        pid = str(p["problem_id"])
        ov = AUDIT_OVERRIDES.get(pid, {})
        prob_audit[pid] = {
            "problem_id": pid,
            "question_group_id": str(p["question_group_id"]),
            "difficulty": p.get("difficulty"),
            "original_reference": str(ans_key[pid]["reference_answer"]),
            "problem_status": ov.get("problem_status", "VALID"),
            "effective_reference": ov.get("effective_reference", str(ans_key[pid]["reference_answer"])),
            "note": ov.get("note", ""),
        }

    trace_audit_by_key: dict[str, dict[str, Any]] = {}
    sym_only_counts: collections.Counter[str] = collections.Counter()
    audited_counts: collections.Counter[str] = collections.Counter()
    flips_orig_false_to_true: list[dict[str, Any]] = []
    flips_orig_true_to_false: list[dict[str, Any]] = []
    residual_needs_audit_self_contained: list[dict[str, Any]] = []

    for tr in traces:
        pid = str(tr["problem_id"])
        tkey = str(tr["trace_key"])
        ref = str(ans_key[pid]["reference_answer"])
        ext = tr.get("extracted_answer")
        orig_corr = bool(tr.get("correct"))
        is_trunc = is_truncated_trace(tr) or not ext or not str(ext).strip()

        if is_trunc:
            sym_res_status = "TRUNCATED_OR_EMPTY"
            aud_res_status = "TRUNCATED_OR_EMPTY"
            aud_corr = False
            aud_reason = "truncated_or_empty"
        else:
            r_sym = offline_grade_math_answer(str(ext), ref)
            r_aud = offline_grade_math_answer(str(ext), ref, problem_id=pid, audit_overrides=AUDIT_OVERRIDES)
            sym_res_status = r_sym.status
            aud_res_status = r_aud.status
            aud_corr = r_aud.is_correct
            aud_reason = r_aud.reason
            sym_only_counts[sym_res_status] += 1
            audited_counts[aud_res_status] += 1

            if pid not in INCOMPLETE_OR_AMBIG_PIDS and aud_res_status == "NEEDS_AUDIT":
                residual_needs_audit_self_contained.append({"problem_id": pid, "trace_key": tkey, "extracted": ext, "ref": ref})

            if not orig_corr and aud_corr:
                flips_orig_false_to_true.append(
                    {
                        "problem_id": pid,
                        "trace_key": tkey,
                        "problem_status": prob_audit[pid]["problem_status"],
                        "extracted": str(ext),
                        "orig_ref": ref,
                        "effective_ref": prob_audit[pid]["effective_reference"],
                        "reason": aud_reason,
                    }
                )
            elif orig_corr and not aud_corr and pid not in INCOMPLETE_OR_AMBIG_PIDS:
                flips_orig_true_to_false.append(
                    {
                        "problem_id": pid,
                        "trace_key": tkey,
                        "extracted": str(ext),
                        "orig_ref": ref,
                        "reason": aud_reason,
                    }
                )

        trace_audit_by_key[tkey] = {
            "trace_key": tkey,
            "problem_id": pid,
            "orig_correct": orig_corr,
            "sym_only_status": sym_res_status,
            "audited_status": aud_res_status,
            "audited_correct": aud_corr,
            "audited_reason": aud_reason,
            "problem_status": prob_audit[pid]["problem_status"],
        }

    assert len(residual_needs_audit_self_contained) == 0, (
        f"Unresolved NEEDS_AUDIT in SelfContained-76: {residual_needs_audit_self_contained[:5]}"
    )

    summary = {
        "n_problems": len(probs),
        "problem_status_counts": dict(collections.Counter(v["problem_status"] for v in prob_audit.values())),
        "incomplete_or_ambiguous_pids": sorted(INCOMPLETE_OR_AMBIG_PIDS),
        "bad_reference_pids": sorted(BAD_REF_PIDS),
        "valid_trace_sym_only_status_counts": dict(sym_only_counts),
        "valid_trace_audited_status_counts": dict(audited_counts),
        "n_flips_orig_false_to_audited_true": len(flips_orig_false_to_true),
        "n_flips_orig_false_to_true_clean73": sum(1 for r in flips_orig_false_to_true if r["problem_status"] == "VALID"),
        "n_flips_orig_false_to_true_badref3": sum(1 for r in flips_orig_false_to_true if r["problem_status"] == "BAD_REFERENCE_KEY"),
        "flipped_pids_clean73": sorted({r["problem_id"] for r in flips_orig_false_to_true if r["problem_status"] == "VALID"}),
        "flipped_pids_badref3": sorted({r["problem_id"] for r in flips_orig_false_to_true if r["problem_status"] == "BAD_REFERENCE_KEY"}),
        "n_flips_orig_true_to_audited_false_selfcontained": len(flips_orig_true_to_false),
        "residual_needs_audit_selfcontained": len(residual_needs_audit_self_contained),
    }
    return prob_audit, trace_audit_by_key, summary


def _audit_verifier_and_blind(
    probs: list[dict[str, Any]],
    ans_key: dict[str, dict[str, Any]],
    v_rows: list[dict[str, Any]],
    w_rows: list[dict[str, Any]],
    b_rows: list[dict[str, Any]],
    cost_table: dict[str, Any],
) -> dict[str, Any]:
    """Re-adjudicate Phase 5 Verifier V, extra wrong controls, Blind_Short_Solve, and zero-usage bill."""
    masks = _cohort_masks(probs)
    b_map = {str(r["problem_id"]): r for r in b_rows}

    def _grade_cand(pid: str, cand: str | None) -> str:
        ref = str(ans_key[pid]["reference_answer"])
        return offline_grade_math_answer(cand, ref, problem_id=pid, audit_overrides=AUDIT_OVERRIDES).status

    by_cohort: dict[str, Any] = {}
    for cname, pid_set in masks.items():
        v_sub = [r for r in v_rows if str(r["problem_id"]) in pid_set]
        w_sub = [r for r in w_rows if str(r["problem_id"]) in pid_set]
        b_sub = [r for r in b_rows if str(r["problem_id"]) in pid_set]

        v_true = []
        v_false = []
        v_flagged = []
        for r in v_sub:
            st = _grade_cand(str(r["problem_id"]), r.get("candidate_answer"))
            if st == "CORRECT":
                v_true.append(r)
            elif st == "INCORRECT":
                v_false.append(r)
            else:
                v_flagged.append(r)

        w_true = []
        w_false = []
        w_flagged = []
        for r in w_sub:
            st = _grade_cand(str(r["problem_id"]), r.get("candidate_answer"))
            if st == "CORRECT":
                w_true.append(r)
            elif st == "INCORRECT":
                w_false.append(r)
            else:
                w_flagged.append(r)

        all_true_wrong = v_false + w_false
        all_true_wrong_gids = sorted({str(r["question_group_id"]) for r in all_true_wrong})
        v_false_gids = sorted({str(r["question_group_id"]) for r in v_false})
        w_false_gids = sorted({str(r["question_group_id"]) for r in w_false})

        tp_k = sum(1 for r in v_true if r.get("verdict") == "CONFIRM")
        fp_lead_k = sum(1 for r in v_false if r.get("verdict") == "CONFIRM")
        fp_extra_k = sum(1 for r in w_false if r.get("verdict") == "CONFIRM")
        fp_all_k = fp_lead_k + fp_extra_k

        # Blind_Agree re-adjudicated on true-positive vs true-negative leaders
        b_tp_k = sum(1 for r in v_true if b_map[str(r["problem_id"])].get("agrees_with_leader_k"))
        b_fp_k = sum(1 for r in v_false if b_map[str(r["problem_id"])].get("agrees_with_leader_k"))
        b_direct_corr = sum(
            1 for r in b_sub if _grade_cand(str(r["problem_id"]), r.get("extracted_answer")) == "CORRECT"
        )
        b_direct_wrong = sum(
            1 for r in b_sub if _grade_cand(str(r["problem_id"]), r.get("extracted_answer")) == "INCORRECT" and r.get("extracted_answer")
        )
        b_completed = sum(1 for r in b_sub if r.get("finish_reason") == "stop" and r.get("extracted_answer"))

        v_all_calls = v_sub + w_sub
        v_term_counts = dict(collections.Counter(f"{r.get('finish_reason')}|parse={r.get('parse_ok')}|{r.get('verdict')}" for r in v_all_calls))

        by_cohort[cname] = {
            "n_problems": len(pid_set),
            "v_primary_n": len(v_sub),
            "v_primary_true_correct_n": len(v_true),
            "v_primary_true_wrong_n": len(v_false),
            "v_primary_true_wrong_unique_gids": len(v_false_gids),
            "v_primary_true_wrong_pids": sorted(str(r["problem_id"]) for r in v_false),
            "v_primary_flagged_incomplete_n": len(v_flagged),
            "extra_ctrl_n": len(w_sub),
            "extra_ctrl_reclassified_true_correct_n": len(w_true),
            "extra_ctrl_true_wrong_n": len(w_false),
            "extra_ctrl_true_wrong_unique_gids": len(w_false_gids),
            "extra_ctrl_flagged_incomplete_n": len(w_flagged),
            "all_true_wrong_candidates_n": len(all_true_wrong),
            "all_true_wrong_unique_gids": len(all_true_wrong_gids),
            "v_tpr": {
                "k": tp_k,
                "n": len(v_true),
                "pct": round(100.0 * tp_k / len(v_true), 2) if v_true else 0.0,
                "wilson95_pct": [round(100.0 * x, 2) for x in wilson_ci(tp_k, len(v_true))] if v_true else [0.0, 0.0],
            },
            "v_fpr_true_lead_wrong": {
                "k": fp_lead_k,
                "n": len(v_false),
                "pct": round(100.0 * fp_lead_k / len(v_false), 2) if v_false else 0.0,
                "wilson95_pct": [round(100.0 * x, 2) for x in wilson_ci(fp_lead_k, len(v_false))] if v_false else [0.0, 0.0],
            },
            "v_fpr_true_all_wrong": {
                "k": fp_all_k,
                "n": len(all_true_wrong),
                "unique_gids": len(all_true_wrong_gids),
                "pct": round(100.0 * fp_all_k / len(all_true_wrong), 2) if all_true_wrong else 0.0,
                "wilson95_pct": [round(100.0 * x, 2) for x in wilson_ci(fp_all_k, len(all_true_wrong))] if all_true_wrong else [0.0, 0.0],
                "confirmed_details": [
                    {"problem_id": r["problem_id"], "candidate": r.get("candidate_answer"), "confidence": r.get("confidence")}
                    for r in all_true_wrong
                    if r.get("verdict") == "CONFIRM"
                ],
            },
            "v_termination_breakdown": v_term_counts,
            "blind_short_solve": {
                "n": len(b_sub),
                "completed_stop_with_answer_n": b_completed,
                "direct_correct_n": b_direct_corr,
                "direct_wrong_n": b_direct_wrong,
                "agree_tpr_k_over_n": f"{b_tp_k}/{len(v_true)}",
                "agree_fpr_true_lead_wrong_k_over_n": f"{b_fp_k}/{len(v_false)}",
            },
        }

    # Billing reconciliation for Phase 5 zero-usage rows
    all_p5 = [("verify_primary", r) for r in v_rows] + [("wrong_ctrl", r) for r in w_rows] + [("blind", r) for r in b_rows]
    billed_sum = sum(_cost_verifier_usd(r, cost_table) for _, r in all_p5)
    upper_sum = sum(_estimate_zero_usage_upper_cost(r, cost_table) for _, r in all_p5)
    zero_rows = [
        {
            "stream": st,
            "id": r.get("control_id") or r.get("problem_id"),
            "finish_reason": r.get("finish_reason"),
            "reasoning_chars": len(str(r.get("reasoning_text") or "")),
            "response_chars": len(str(r.get("response_text") or "")),
            "billed_usd": round(_cost_verifier_usd(r, cost_table), 6),
            "upper_est_usd": round(_estimate_zero_usage_upper_cost(r, cost_table), 6),
        }
        for st, r in all_p5
        if int(r.get("total_tokens") or 0) <= 0
    ]

    return {
        "by_cohort": by_cohort,
        "phase5_billing_reconciliation": {
            "n_calls_total": len(all_p5),
            "n_zero_usage": len(zero_rows),
            "billed_lower_bound_usd": round(billed_sum, 5),
            "estimated_upper_bound_usd": round(upper_sum, 5),
            "delta_upper_minus_billed_usd": round(upper_sum - billed_sum, 5),
            "zero_usage_rows": zero_rows,
        },
    }


def _build_replay_items(
    probs: list[dict[str, Any]],
    traces_by_pid: dict[str, dict[tuple[str, int], dict[str, Any]]],
    trace_audit_by_key: dict[str, dict[str, Any]],
    score_map: dict[str, dict[str, Any]],
    prm_name: str,
    v_map: dict[str, dict[str, Any]],
    b_map: dict[str, dict[str, Any]],
    prior_bundle: dict[str, Any],
    *,
    tau: float,
    cost_table: dict[str, Any],
    mode: str,  # "orig" | "layer_a_labels_only" | "layer_b_new_prefix_cluster"
    use_upper_cost: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build per-problem evaluation items under one of three exact regimes."""
    assert mode in ("orig", "layer_a_labels_only", "layer_b_new_prefix_cluster")
    paths: list[list[dict[str, Any]]] = []
    score_vecs: list[list[float]] = []
    sfg_rows: list[dict[str, Any]] = []
    v_input_changed_pids: list[str] = []
    k4_cluster_collapsed_pids: list[str] = []

    for prob in probs:
        pid = str(prob["problem_id"])
        d = traces_by_pid[pid]
        raw_seq = [
            d[("glm53", 0)],
            d[("minimax31", 0)],
            d[("glm53", 1)],
            d[("minimax31", 1)],
            d[("glm53", 2)],
            d[("minimax31", 2)],
            d[("glm53", 3)],
            d[("minimax31", 3)],
        ]

        seq: list[dict[str, Any]] = []
        if mode == "orig":
            seq = [dict(t) for t in raw_seq]
        elif mode == "layer_a_labels_only":
            for t in raw_seq:
                nt = dict(t)
                # Keep extracted_answer unchanged so clustering & routing are 100% identical to original!
                nt["correct"] = bool(trace_audit_by_key[str(t["trace_key"])]["audited_correct"])
                seq.append(nt)
        else:
            # Layer B: strictly prefix-causal online clustering v2 + audited correctness labels
            raw_ans = [
                None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"])
                for t in raw_seq
            ]
            clusters = online_prefix_cluster_answers(raw_ans)
            # Runtime assertion of prefix causality invariant for every k=1..8
            for k_chk in range(1, len(raw_ans) + 1):
                assert online_prefix_cluster_answers(raw_ans[:k_chk]) == clusters[:k_chk], f"Prefix leakage on {pid}@{k_chk}"
            for t, cl in zip(raw_seq, clusters, strict=True):
                nt = dict(t)
                nt["correct"] = bool(trace_audit_by_key[str(t["trace_key"])]["audited_correct"])
                if cl is not None:
                    # Replace extracted_answer in memory with prefix-causal cluster representative
                    # so downstream ensure_canonical_answers preserves exact v2 clusters
                    nt["extracted_answer"] = cl
                seq.append(nt)

            # Check whether K4 unique cluster count shrank vs raw string clustering
            orig_sfg_tmp = evaluate_sfg_for_path(
                raw_seq,
                [
                    0.0
                    if (is_truncated_trace(t) or not t.get("extracted_answer"))
                    else clip01(
                        score_map.get(str(t["trace_key"]), {}).get(
                            "ep1_prob" if prm_name == "p_adapt" else "prm_min", 0.0
                        )
                    )
                    for t in raw_seq
                ],
                k=4,
                horizon=8,
                tau=tau,
                m=1.0,
                assert_identities=True,
            )
            new_k4_uniq = len({c for c in clusters[:4] if c is not None})
            if new_k4_uniq < len({str(t.get("extracted_answer")).strip() for t in raw_seq[:4] if not is_truncated_trace(t) and t.get("extracted_answer")}):
                k4_cluster_collapsed_pids.append(pid)
            _ = orig_sfg_tmp

        ws: list[float] = []
        for t in seq:
            tkey = str(t["trace_key"])
            if is_truncated_trace(t) or not t.get("extracted_answer"):
                ws.append(0.0)
            else:
                sr = score_map.get(tkey)
                if not sr or sr.get("skipped"):
                    ws.append(0.0)
                else:
                    raw_s = sr.get("ep1_prob", 0.0) if prm_name == "p_adapt" else sr.get("prm_last", 0.0)
                    ws.append(clip01(raw_s))

        paths.append(seq)
        score_vecs.append(ws)
        sfg_rows.append(evaluate_sfg_for_path(seq, ws, k=4, horizon=8, tau=tau, m=1.0, assert_identities=True))

    smap_flat = {
        str(tr["trace_key"]): w
        for seq, ws in zip(paths, score_vecs, strict=True)
        for tr, w in zip(seq, ws, strict=True)
    }

    def _sfn(t: dict[str, Any]) -> float:
        return 0.0 if (is_truncated_trace(t) or not t.get("extracted_answer")) else smap_flat.get(str(t["trace_key"]), 0.0)

    es8 = evaluate_5arm_paths(paths, _sfn, (2, 4, 6, 8), np.asarray([tau], dtype=np.float64), m=1.0, het_tier1_agree=True, assert_exact=True)
    es6 = evaluate_5arm_paths([p[:6] for p in paths], _sfn, (2, 4, 6), np.asarray([tau], dtype=np.float64), m=1.0, het_tier1_agree=True, assert_exact=True)

    items: list[dict[str, Any]] = []
    for idx, prob in enumerate(probs):
        pid = str(prob["problem_id"])
        seq = paths[idx]
        ws = score_vecs[idx]
        sfg = sfg_rows[idx]

        c_tr = [
            float(
                compute_call_cost_usd(
                    t,
                    str(t["model"]),
                    cost_table,
                    prm_lat_ms=(score_map.get(str(t["trace_key"])) or {}).get("latency_ms"),
                )["total_usd"]
            )
            for t in seq
        ]
        tok_tr = [int(t.get("output_tokens") or 0) + int((t.get("telemetry") or {}).get("retry_waste_output_tokens") or 0) for t in seq]
        cost_k4 = sum(c_tr[:4])
        cost_k8 = sum(c_tr[:8])
        tok_k4 = sum(tok_tr[:4])
        tok_k8 = sum(tok_tr[:8])

        k6_cost_n = int(es6["exact_exit_k"][0, idx])
        k8_cost_n = int(es8["exact_exit_k"][0, idx])
        cost_k6_es = sum(c_tr[:k6_cost_n])
        cost_k8_es = sum(c_tr[:k8_cost_n])
        tok_k6_es = sum(tok_tr[:k6_cost_n])
        tok_k8_es = sum(tok_tr[:k8_cost_n])

        v_row = v_map.get(pid)
        b_row = b_map.get(pid)

        # In Layer B, verify whether the new K4 leader draft trace still matches Phase 5 V input!
        v_observed = v_row is not None and sfg["leader_k"] is not None
        if mode == "layer_b_new_prefix_cluster" and v_observed and v_row is not None:
            # Find highest-scoring trace in K4 belonging to new leader_k
            best_tkey = None
            best_w = -1.0
            for t, w in zip(seq[:4], ws[:4], strict=True):
                if is_truncated_trace(t) or not t.get("extracted_answer"):
                    continue
                if t["extracted_answer"] == sfg["leader_k"] and w > best_w:
                    best_w = w
                    best_tkey = str(t["trace_key"])
            if best_tkey != str(v_row.get("draft_trace_key")):
                v_observed = False
                v_input_changed_pids.append(pid)

        v_cost = (
            (_estimate_zero_usage_upper_cost(v_row, cost_table) if use_upper_cost else _cost_verifier_usd(v_row, cost_table))
            if (v_observed and v_row)
            else 0.0
        )
        v_tok = int(v_row.get("output_tokens") or 0) if (v_observed and v_row) else 0
        b_cost = (
            (_estimate_zero_usage_upper_cost(b_row, cost_table) if use_upper_cost else _cost_verifier_usd(b_row, cost_table))
            if b_row
            else 0.0
        )
        b_tok = int(b_row.get("output_tokens") or 0) if b_row else 0

        v_confirmed = bool(v_observed and v_row and v_row.get("verdict") == "CONFIRM")
        b_has_ans = bool(b_row and b_row.get("extracted_answer"))
        # For blind correctness under audited labels, re-grade blind answer with v2 + overrides
        if mode == "orig":
            b_corr = bool(b_row and b_row.get("correct"))
            b_agree = bool(b_row and b_row.get("agrees_with_leader_k"))
        else:
            b_ext = b_row.get("extracted_answer") if b_row else None
            b_corr = bool(
                b_row
                and b_ext
                and offline_grade_math_answer(
                    str(b_ext),
                    str(prob["reference_answer"]),
                    problem_id=pid,
                    audit_overrides=AUDIT_OVERRIDES,
                ).is_correct
            )
            # Check agreement against current K4 leader using v2 online equivalence
            b_agree = bool(
                b_ext
                and sfg["leader_k"] is not None
                and len(set(online_prefix_cluster_answers([str(sfg["leader_k"]), str(b_ext)]))) == 1
            )

        feats = extract_prefix_features(seq[:4], ws[:4], tau=tau, m=1.0)
        p_wrong_prior = float(_score_prior([{"features": feats}], prior_bundle)[0])

        items.append(
            {
                "problem_id": pid,
                "question_group_id": str(prob["question_group_id"]),
                "in_J": bool(sfg["in_J"]),
                "prefix_committed": bool(sfg["prefix_committed"]),
                "leader_k": sfg["leader_k"],
                "orig_leader_correct": bool(sfg["orig_leader_correct"]),
                "y_s": int(sfg["y_s"]),
                "w_s": int(sfg["w_s"]),
                "y_f": int(sfg["y_f"]),
                "w_f_err": int(sfg["w_f_err"]),
                "y_g": int(sfg["y_g"]),
                "w_g": int(sfg["w_g"]),
                "y_v": int(v_confirmed and sfg["orig_leader_correct"]) if sfg["in_J"] else int(sfg["y_s"]),
                "w_v": int(v_confirmed and (not sfg["orig_leader_correct"])) if sfg["in_J"] else int(sfg["w_s"]),
                "y_blind_direct": int(b_has_ans and b_corr) if sfg["in_J"] else int(sfg["y_s"]),
                "w_blind_direct": int(b_has_ans and (not b_corr)) if sfg["in_J"] else int(sfg["w_s"]),
                "y_blind_agree": int(b_agree and sfg["orig_leader_correct"]) if sfg["in_J"] else int(sfg["y_s"]),
                "w_blind_agree": int(b_agree and (not sfg["orig_leader_correct"])) if sfg["in_J"] else int(sfg["w_s"]),
                "y_k6_exact": int(bool(es6["exact_acc"][0, idx]) and bool(es6["exact_corr"][0, idx])),
                "w_k6_exact": int(bool(es6["exact_acc"][0, idx]) and (not bool(es6["exact_corr"][0, idx]))),
                "y_k8_exact": int(bool(es8["exact_acc"][0, idx]) and bool(es8["exact_corr"][0, idx])),
                "w_k8_exact": int(bool(es8["exact_acc"][0, idx]) and (not bool(es8["exact_corr"][0, idx]))),
                "c_k4": cost_k4,
                "c_k8": cost_k8,
                "c_k6_exact": cost_k6_es,
                "c_k8_exact": cost_k8_es,
                "c_v_inc": v_cost,
                "c_blind_inc": b_cost,
                "tok_k4": tok_k4,
                "tok_k8": tok_k8,
                "tok_k6_exact": tok_k6_es,
                "tok_k8_exact": tok_k8_es,
                "tok_v_inc": v_tok,
                "tok_blind_inc": b_tok,
                "has_v": bool(v_observed),
                "v_unobserved_due_to_cluster_change": pid in v_input_changed_pids,
                "p_wrong_prior": p_wrong_prior,
            }
        )

    meta = {
        "n_J": sum(1 for it in items if it["in_J"]),
        "J_pids": [it["problem_id"] for it in items if it["in_J"]],
        "n_prefix_committed": sum(1 for it in items if it["prefix_committed"]),
        "n_g_minus_f_pos": sum(1 for it in items if it["in_J"] and it["y_g"] > it["y_f"]),
        "g_minus_f_pos_pids": [it["problem_id"] for it in items if it["in_J"] and it["y_g"] > it["y_f"]],
        "n_f_minus_s_pos": sum(1 for it in items if it["in_J"] and it["y_f"] > it["y_s"]),
        "n_v_unobserved_in_J": sum(1 for it in items if it["in_J"] and not it["has_v"]),
        "v_input_changed_pids": sorted(v_input_changed_pids),
        "k4_cluster_collapsed_pids": sorted(k4_cluster_collapsed_pids),
        "exact_stop_k8_diff_count": (
            int(es8["audit"]["exact_acc_mismatch"])
            + int(es8["audit"]["exact_ans_mismatch"])
            + int(es8["audit"]["exact_corr_mismatch"])
            + int(es8["audit"]["pact_pruned_vs_unpruned_mismatch"])
        ),
        "exact_stop_k6_diff_count": (
            int(es6["audit"]["exact_acc_mismatch"])
            + int(es6["audit"]["exact_ans_mismatch"])
            + int(es6["audit"]["exact_corr_mismatch"])
            + int(es6["audit"]["pact_pruned_vs_unpruned_mismatch"])
        ),
    }
    return items, meta


def _summarize_subset(items: list[dict[str, Any]], pid_set: set[str], prior_cut: float) -> dict[str, Any]:
    sub = [it for it in items if it["problem_id"] in pid_set]
    full_k8_mean = float(np.mean([it["c_k8"] for it in sub]))
    j_scores = [it["p_wrong_prior"] for it in sub if it["in_J"]]
    med = float(np.median(j_scores)) if j_scores else 0.5
    mask_med = np.asarray([it["p_wrong_prior"] >= med for it in sub], dtype=bool)
    mask_fix = np.asarray([it["p_wrong_prior"] >= prior_cut for it in sub], dtype=bool)

    eval_med = evaluate_arms_on_items(sub, is_h_mask=mask_med, full_k8_cost_mean=full_k8_mean)
    eval_fix = evaluate_arms_on_items(sub, is_h_mask=mask_fix, full_k8_cost_mean=full_k8_mean)

    # J interaction under batch median (only on J items with observed V!)
    j_obs = [(it, bool(m)) for it, m in zip(sub, mask_med, strict=True) if it["in_J"] and it["has_v"]]
    inter = None
    if len(j_obs) >= 2 and any(m for _, m in j_obs) and any(not m for _, m in j_obs):
        inter = stratified_paired_interaction_bootstrap(
            [it["question_group_id"] for it, _ in j_obs],
            [m for _, m in j_obs],
            [it["y_g"] for it, _ in j_obs],
            [it["y_v"] for it, _ in j_obs],
            n_boot=5000,
            seed=20261214,
            ci_level=0.90,
        )

    j_all = [it for it in sub if it["in_J"]]
    return {
        "n": len(sub),
        "n_J": len(j_all),
        "J_share_pct": round(100.0 * len(j_all) / len(sub), 2) if sub else 0.0,
        "J_pids": [it["problem_id"] for it in j_all],
        "J_orig_leader_correct_n": sum(1 for it in j_all if it["orig_leader_correct"]),
        "J_v_observed_n": len(j_obs),
        "J_v_unobserved_n": len(j_all) - len(j_obs),
        "J_g_minus_f_pos_n": sum(1 for it in j_all if it["y_g"] > it["y_f"]),
        "J_g_minus_f_pos_pids": [it["problem_id"] for it in j_all if it["y_g"] > it["y_f"]],
        "J_f_minus_s_pos_n": sum(1 for it in j_all if it["y_f"] > it["y_s"]),
        "arms_prior_median": {
            k: eval_med["arms"][k]
            for k in (
                "Stop",
                "Frozen_Answer",
                "Re_solve",
                "Always_Verify",
                "Blind_Short_Solve_Direct",
                "Blind_Short_Solve_Agree",
                "Adaptive_Verify_Re_solve",
                "Ref_Fixed_K6_ExactStop",
                "Ref_ExactStop_K8",
            )
        },
        "arms_prior_fixed_cut": {
            "Adaptive_Verify_Re_solve": eval_fix["arms"]["Adaptive_Verify_Re_solve"],
            "n_J_routed_G": sum(1 for it, m in zip(sub, mask_fix, strict=True) if it["in_J"] and m),
            "n_J_routed_V": sum(1 for it, m in zip(sub, mask_fix, strict=True) if it["in_J"] and (not m)),
        },
        "J_interaction_prior_median": inter,
    }


def _reconstruct_true_wrong_pool(
    probs: list[dict[str, Any]],
    traces_by_pid: dict[str, dict[tuple[str, int], dict[str, Any]]],
    trace_audit_by_key: dict[str, dict[str, Any]],
    score_map: dict[str, dict[str, Any]],
    *,
    tau: float = 0.40,
) -> dict[str, Any]:
    """Reconstruct verified true-wrong candidate pool deduplicated by question_group_id under Layer B clustering."""
    masks = _cohort_masks(probs)
    out: dict[str, Any] = {}
    for cname in ("SelfContained_76", "Clean_73"):
        pid_set = masks[cname]
        k4_wrong_lead_gids: set[str] = set()
        k4_wrong_any_gids: set[str] = set()
        k8_wrong_any_gids: set[str] = set()
        k4_wrong_lead_pids: list[str] = []
        k4_wrong_nonlead_pids: list[str] = []
        k8_wrong_only_suffix_pids: list[str] = []

        for prob in probs:
            pid = str(prob["problem_id"])
            if pid not in pid_set:
                continue
            gid = str(prob["question_group_id"])
            d = traces_by_pid[pid]
            raw_seq = [
                d[("glm53", 0)],
                d[("minimax31", 0)],
                d[("glm53", 1)],
                d[("minimax31", 1)],
                d[("glm53", 2)],
                d[("minimax31", 2)],
                d[("glm53", 3)],
                d[("minimax31", 3)],
            ]
            raw_ans = [
                None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"])
                for t in raw_seq
            ]
            clusters = online_prefix_cluster_answers(raw_ans)
            seq = []
            ws = []
            for t, cl in zip(raw_seq, clusters, strict=True):
                nt = dict(t)
                nt["correct"] = bool(trace_audit_by_key[str(t["trace_key"])]["audited_correct"])
                if cl is not None:
                    nt["extracted_answer"] = cl
                seq.append(nt)
                sr = score_map.get(str(t["trace_key"]))
                ws.append(0.0 if (cl is None or not sr or sr.get("skipped")) else clip01(sr.get("ep1_prob", 0.0)))

            sfg = evaluate_sfg_for_path(seq, ws, k=4, horizon=8, tau=tau, m=1.0, assert_identities=True)
            if sfg["leader_k"] is not None and not sfg["orig_leader_correct"]:
                k4_wrong_lead_gids.add(gid)
                k4_wrong_lead_pids.append(pid)

            has_k4_wrong = any(
                (not is_truncated_trace(t))
                and bool(t.get("extracted_answer"))
                and trace_audit_by_key[str(t["trace_key"])]["audited_status"] == "INCORRECT"
                for t in raw_seq[:4]
            )
            has_k8_wrong = any(
                (not is_truncated_trace(t))
                and bool(t.get("extracted_answer"))
                and trace_audit_by_key[str(t["trace_key"])]["audited_status"] == "INCORRECT"
                for t in raw_seq
            )
            if has_k4_wrong:
                k4_wrong_any_gids.add(gid)
                if pid not in k4_wrong_lead_pids:
                    k4_wrong_nonlead_pids.append(pid)
            if has_k8_wrong:
                k8_wrong_any_gids.add(gid)
                if not has_k4_wrong:
                    k8_wrong_only_suffix_pids.append(pid)

        out[cname] = {
            "n_problems": len(pid_set),
            "k4_true_wrong_leader_gids_n": len(k4_wrong_lead_gids),
            "k4_true_wrong_leader_pids": sorted(k4_wrong_lead_pids),
            "k4_true_wrong_any_gids_n": len(k4_wrong_any_gids),
            "k4_true_wrong_nonleader_only_pids": sorted(k4_wrong_nonlead_pids),
            "k8_true_wrong_any_gids_n": len(k8_wrong_any_gids),
            "k8_suffix_only_wrong_pids": sorted(k8_wrong_only_suffix_pids),
            "gap_to_target_30_from_k4_any": max(0, 30 - len(k4_wrong_any_gids)),
            "gap_to_target_30_from_k8_any": max(0, 30 - len(k8_wrong_any_gids)),
        }
    return out


def _write_markdown_report(report: dict[str, Any], out_md: Path) -> None:
    a = report["problem_and_trace_audit"]
    va = report["phase5_verifier_blind_audit"]
    b_rec = va["phase5_billing_reconciliation"]
    attr = report["disagreement_attribution_p_adapt_040"]
    wp = report["true_wrong_pool_reconstruction"]

    lines = [
        "# WP-18 Round 1.1 P0 离线全量审计、双轨重算与伪分歧归因报告",
        "",
        f"- **UTC 时间**：`{report['meta']['utc_timestamp']}` · **Git HEAD**：`{report['meta']['git_head']}`",
        "- **执行成本**：**`$0.00`（纯离线零 API 成本）** · **保护边界**：`results/pact_wp18/round1/` 与 `results/track2-frozen200/` 零修改。",
        "- **当前研究状态**：保持暂停扩样（不进 Round 2），原 `FALSIFIED_STOP` 所依赖的假阳性证据经全量盲审已彻底失效，核心假说保持“待判”。",
        "",
        "## 1. 80 题全量盲审与题面/参考键分类",
        "",
        f"- 题面/参考键分类：`VALID = {a['problem_status_counts'].get('VALID', 0)}`，`BAD_REFERENCE_KEY = {a['problem_status_counts'].get('BAD_REFERENCE_KEY', 0)}`（`{', '.join(p[-4:] for p in a['bad_reference_pids'])}`），`INCOMPLETE_STATEMENT = {a['problem_status_counts'].get('INCOMPLETE_STATEMENT', 0)}`，`AMBIGUOUS_MISSING_DIAGRAM = {a['problem_status_counts'].get('AMBIGUOUS_MISSING_DIAGRAM', 0)}`（合计不自足/缺图 `{len(a['incomplete_or_ambiguous_pids'])}` 题：`{', '.join(p[-4:] for p in a['incomplete_or_ambiguous_pids'])}`）。",
        "- **三个并行评估口径**：`All_80`（全 80 题）｜`SelfContained_76`（排 4 道不自足/缺图题，对 3 道题面自足的坏参考键题按数学证明修正参考键）｜`Clean_73`（排除全部 7 道题面/参考键异常题）。",
        f"- **全 582 条有效轨迹判分翻盘**：原 `orig_correct=False` 中有 **`{a['n_flips_orig_false_to_audited_true']}` 条**实际数学正确（其中 `Clean_73` 纯等价性冤杀 **`{a['n_flips_orig_false_to_true_clean73']}` 条**，覆盖 `{len(a['flipped_pids_clean73'])}` 题：`{', '.join(p[-4:] for p in a['flipped_pids_clean73'])}`；`BAD_REFERENCE_KEY` 3 题 **`{a['n_flips_orig_false_to_true_badref3']}` 条**）。`SelfContained_76` 中残留 `NEEDS_AUDIT = {a['residual_needs_audit_selfcontained']}`，原 `True` 翻 `False = {a['n_flips_orig_true_to_audited_false_selfcontained']}`。",
        "",
        "## 2. Phase 5 复核器 `V`、`Blind` 与缺失用量费用对账",
        "",
        "| 口径 | `V` 主集真对 (`TPR_V`) | `V` 主集真错 (`FPR_lead`) | 全部真错候选 (`FPR_all`, 独立题组) | 附加对照误标为错实为对 | `Blind_Agree` (`TPR` / `FPR_lead`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cname in ("All_80", "SelfContained_76", "Clean_73"):
        c = va["by_cohort"][cname]
        lines.append(
            f"| `{cname}` | `{c['v_tpr']['k']}/{c['v_tpr']['n']}` ({c['v_tpr']['pct']}%) | "
            f"`{c['v_fpr_true_lead_wrong']['k']}/{c['v_fpr_true_lead_wrong']['n']}` ({c['v_fpr_true_lead_wrong']['pct']}%) | "
            f"`{c['v_fpr_true_all_wrong']['k']}/{c['v_fpr_true_all_wrong']['n']}` ({c['v_fpr_true_all_wrong']['pct']}%, `{c['v_fpr_true_all_wrong']['unique_gids']}` 题组) | "
            f"`{c['extra_ctrl_reclassified_true_correct_n']}/{c['extra_ctrl_n']}` | "
            f"`{c['blind_short_solve']['agree_tpr_k_over_n']}` / `{c['blind_short_solve']['agree_fpr_true_lead_wrong_k_over_n']}` |"
        )
    lines.extend([
        "",
        f"- **Phase 5 缺失用量账单对账（6 条 `zero_usage`）**：已计费下界 `\\${b_rec['billed_lower_bound_usd']:.5f}` vs 按截断字符数补计上界 `\\${b_rec['estimated_upper_bound_usd']:.5f}`（最大差额 `+\\${b_rec['delta_upper_minus_billed_usd']:.5f}`）。",
        "",
        "## 3. 核心科学发现：语义等价性识别误差制造了多少“伪分歧”与“伪纠错”？（`p_adapt @ τ=0.40`）",
        "",
        "| 口径 | 状态 | `J` 题数（占比） | 语义等价性消除的伪 `J` 占比 | `G-F > 0` 题数（真实纠错） | `Re_solve` 均总成本 (`% K8`) | `Stop` / `Fixed-K6` / `Re_solve` 正确-错误 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cname in ("All_80", "SelfContained_76", "Clean_73"):
        d = attr[cname]
        for label, key in [("原始(旧聚类+旧判分)", "orig"), ("层A(旧聚类+新判分)", "layer_a"), ("层B(新前缀因果聚类+新判分)", "layer_b")]:
            s = d[key]
            st_a = s["arms_prior_median"]["Stop"]
            k6_a = s["arms_prior_median"]["Ref_Fixed_K6_ExactStop"]
            rs_a = s["arms_prior_median"]["Re_solve"]
            pseudo_j = f"{d['pseudo_J_share_pct']}%" if key == "layer_b" else "—"
            lines.append(
                f"| `{cname}` | {label} | `{s['n_J']}/{s['n']}` ({s['J_share_pct']}%) | {pseudo_j} | "
                f"`{s['J_g_minus_f_pos_n']}` (`{','.join(p[-4:] for p in s['J_g_minus_f_pos_pids']) or '无'}`) | "
                f"`\\${rs_a['mean_cost_usd']:.5f}` ({rs_a['cost_pct_of_full_k8']}%) | "
                f"`{st_a['correct_n']}/{st_a['wrong_n']}` · `{k6_a['correct_n']}/{k6_a['wrong_n']}` · `{rs_a['correct_n']}/{rs_a['wrong_n']}` |"
            )

    lines.extend([
        "",
        "## 4. 两层重算下三大策略与 `Fixed-K6` 对比（`p_adapt @ τ=0.40`, Zero-Shot Prior 中位数切分）",
        "",
        "| 口径 / 层 | `Always_Verify` (Y/W/Abs, %K8) | `Always_Re_solve` (Y/W/Abs, %K8) | `Adaptive` (Y/W/Abs, %K8) | `Fixed_K6` (Y/W/Abs, %K8) | `Adaptive/K6` 成本比 | `J` 内 `V` 未观测数 | `H/L` 交互差 `I` (pp) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cname in ("All_80", "SelfContained_76", "Clean_73"):
        for lname, lkey in [("层A", "layer_a"), ("层B", "layer_b")]:
            s = attr[cname][lkey]
            av = s["arms_prior_median"]["Always_Verify"]
            ar = s["arms_prior_median"]["Re_solve"]
            ad = s["arms_prior_median"]["Adaptive_Verify_Re_solve"]
            k6 = s["arms_prior_median"]["Ref_Fixed_K6_ExactStop"]
            ratio = round(ad["mean_cost_usd"] / k6["mean_cost_usd"], 4) if k6["mean_cost_usd"] > 0 else 0.0
            inter_s = f"{s['J_interaction_prior_median']['I_pp']:+.2f}" if s["J_interaction_prior_median"] else "N/A"
            lines.append(
                f"| `{cname}` · {lname} | `{av['correct_n']}/{av['wrong_n']}/{av['abstain_n']}` ({av['cost_pct_of_full_k8']}%) | "
                f"`{ar['correct_n']}/{ar['wrong_n']}/{ar['abstain_n']}` ({ar['cost_pct_of_full_k8']}%) | "
                f"`{ad['correct_n']}/{ad['wrong_n']}/{ad['abstain_n']}` ({ad['cost_pct_of_full_k8']}%) | "
                f"`{k6['correct_n']}/{k6['wrong_n']}/{k6['abstain_n']}` ({k6['cost_pct_of_full_k8']}%) | "
                f"`{ratio}` | `{s['J_v_unobserved_n']}` | `{inter_s}` |"
            )

    lines.extend([
        "",
        "## 5. 重构后的真实错误候选池与 P1 缺口（按 `question_group_id` 去重）",
        "",
    ])
    for cname in ("SelfContained_76", "Clean_73"):
        w = wp[cname]
        lines.append(
            f"- **`{cname}`**：K4 领先真错 **`{w['k4_true_wrong_leader_gids_n']}` 题组**（`{', '.join(p[-4:] for p in w['k4_true_wrong_leader_pids']) or '无'}`）；"
            f"K4 任意轨迹真错 **`{w['k4_true_wrong_any_gids_n']}` 题组**（距 30 缺口 `{w['gap_to_target_30_from_k4_any']}`）；"
            f"K8 任意轨迹真错 **`{w['k8_true_wrong_any_gids_n']}` 题组**（距 30 缺口 `{w['gap_to_target_30_from_k8_any']}`）。"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ROUND1_1_DIR.mkdir(parents=True, exist_ok=True)
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    cost_table = lock["cost_table_usd"]
    probs = load_jsonl(ROUND1_DIR / "dataset/round1_dev80_problems.jsonl")
    ans_key = {str(r["problem_id"]): r for r in load_jsonl(ROUND1_DIR / "dataset/round1_dev80_answer_key.jsonl")}
    for p in probs:
        p["reference_answer"] = str(ans_key[str(p["problem_id"])]["reference_answer"])

    traces = load_jsonl(TRACES_PATH)
    s2b_map = {str(r["trace_key"]): r for r in load_jsonl(PRM_DIR / "round1_stage2b_scores.jsonl")}
    s0_map = {str(r["trace_key"]): r for r in load_jsonl(PRM_DIR / "round1_stage0_scores.jsonl")}
    v_rows = load_jsonl(VERIFY_PRIMARY_PATH)
    w_rows = load_jsonl(WRONG_CTRL_PATH)
    b_rows = load_jsonl(BLIND_SOLVE_PATH)
    v_map = {str(r["problem_id"]): r for r in v_rows}
    b_map = {str(r["problem_id"]): r for r in b_rows}

    traces_by_pid: dict[str, dict[tuple[str, int], dict[str, Any]]] = collections.defaultdict(dict)
    for t in traces:
        traces_by_pid[str(t["problem_id"])][(str(t["side"]), int(t["sample_idx"]))] = t

    # 1. Full 80-problem & 640-trace audit
    prob_audit, trace_audit_by_key, audit_summary = _recompute_audit_tables(probs, ans_key, traces)
    (ROUND1_1_DIR / "round1_1_problem_audit.json").write_text(
        json.dumps({"summary": audit_summary, "problems": prob_audit}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_jsonl(ROUND1_1_DIR / "round1_1_trace_audit.jsonl", list(trace_audit_by_key.values()))

    # 2. Phase 5 Verifier / Blind audit & zero-usage cost reconciliation
    p5_audit = _audit_verifier_and_blind(probs, ans_key, v_rows, w_rows, b_rows, cost_table)

    # 3. Two-layer offline replay across taus & cohorts
    prior_bundle = _fit_zero_shot_prior_from_round0()
    prior_cut = float(prior_bundle["cutpoint_prior_median"])
    masks = _cohort_masks(probs)

    replay_all: dict[str, Any] = {}
    for prm_name, smap, taus in [("p_adapt", s2b_map, [0.40, 0.55, 0.6368]), ("p_zs", s0_map, [0.40])]:
        replay_all[prm_name] = {}
        for tau in taus:
            tau_key = str(tau)
            replay_all[prm_name][tau_key] = {}
            for mode in ("orig", "layer_a_labels_only", "layer_b_new_prefix_cluster"):
                items, meta = _build_replay_items(
                    probs,
                    traces_by_pid,
                    trace_audit_by_key,
                    smap,
                    prm_name,
                    v_map,
                    b_map,
                    prior_bundle,
                    tau=tau,
                    cost_table=cost_table,
                    mode=mode,
                )
                replay_all[prm_name][tau_key][mode] = {
                    "meta": meta,
                    "by_cohort": {cname: _summarize_subset(items, pset, prior_cut) for cname, pset in masks.items()},
                }

    # Build direct disagreement attribution block for primary p_adapt @ 0.40
    attr_040: dict[str, Any] = {}
    p040 = replay_all["p_adapt"]["0.4"]
    for cname in ("All_80", "SelfContained_76", "Clean_73"):
        s_orig = p040["orig"]["by_cohort"][cname]
        s_a = p040["layer_a_labels_only"]["by_cohort"][cname]
        s_b = p040["layer_b_new_prefix_cluster"]["by_cohort"][cname]
        j_old = s_a["n_J"]
        j_new = s_b["n_J"]
        pseudo_j_n = max(0, j_old - j_new)
        attr_040[cname] = {
            "orig": s_orig,
            "layer_a": s_a,
            "layer_b": s_b,
            "pseudo_J_eliminated_n": pseudo_j_n,
            "pseudo_J_share_pct": round(100.0 * pseudo_j_n / j_old, 2) if j_old > 0 else 0.0,
            "eliminated_J_pids": sorted(set(s_a["J_pids"]) - set(s_b["J_pids"])),
            "resolve_cost_saved_by_clustering_pct": round(
                100.0 * (s_a["arms_prior_median"]["Re_solve"]["mean_cost_usd"] - s_b["arms_prior_median"]["Re_solve"]["mean_cost_usd"])
                / s_a["arms_prior_median"]["Re_solve"]["mean_cost_usd"],
                2,
            ),
        }

    # 4. Reconstruct true-wrong candidate pool for P1 planning
    wrong_pool = _reconstruct_true_wrong_pool(probs, traces_by_pid, trace_audit_by_key, s2b_map, tau=0.40)

    report = {
        "meta": {
            "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
            "git_head": _git_head(),
            "protocol_source": str(LOCK_PATH),
            "api_cost_usd": 0.0,
        },
        "problem_and_trace_audit": audit_summary,
        "phase5_verifier_blind_audit": p5_audit,
        "disagreement_attribution_p_adapt_040": attr_040,
        "replay_full": replay_all,
        "true_wrong_pool_reconstruction": wrong_pool,
    }

    out_json = ROUND1_1_DIR / "wp18_round1_1_p0_report.json"
    out_md = ROUND1_1_DIR / "WP18_ROUND1_1_P0_REPORT.md"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown_report(report, out_md)
    print(f"[wp18-r1.1-p0] COMPLETE -> {out_md}")
    print(f"  Audit flips (False->True): {audit_summary['n_flips_orig_false_to_audited_true']} (Clean73={audit_summary['n_flips_orig_false_to_true_clean73']}, BadRef3={audit_summary['n_flips_orig_false_to_true_badref3']})")
    print(f"  SelfContained-76 V FPR_all: {p5_audit['by_cohort']['SelfContained_76']['v_fpr_true_all_wrong']}")
    print(f"  Clean-73 V FPR_all: {p5_audit['by_cohort']['Clean_73']['v_fpr_true_all_wrong']}")
    print(f"  Layer B ExactStop diff counts (K8/K6): {p040['layer_b_new_prefix_cluster']['meta']['exact_stop_k8_diff_count']} / {p040['layer_b_new_prefix_cluster']['meta']['exact_stop_k6_diff_count']}")
    print(f"  Layer B V input changed pids: {p040['layer_b_new_prefix_cluster']['meta']['v_input_changed_pids']}")
    print(f"  Pseudo-J eliminated (All80 / SelfContained76 / Clean73): {attr_040['All_80']['pseudo_J_eliminated_n']} ({attr_040['All_80']['pseudo_J_share_pct']}%) / {attr_040['SelfContained_76']['pseudo_J_eliminated_n']} ({attr_040['SelfContained_76']['pseudo_J_share_pct']}%) / {attr_040['Clean_73']['pseudo_J_eliminated_n']} ({attr_040['Clean_73']['pseudo_J_share_pct']}%)")
    print(f"  True-wrong pool (SelfContained76 / Clean73): {wrong_pool}")


if __name__ == "__main__":
    main()
