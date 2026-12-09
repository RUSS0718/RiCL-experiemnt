"""Faithful implementations of closely related 2025-2026 baselines for PACT (WP-5)."""

from __future__ import annotations

import collections
from typing import Any

import numpy as np

from ricl_experiment.baselines.cisc import majority_with_conf
from ricl_experiment.evaluation.trustworthy import (
    TrustworthyItem,
    calibrate_ltt_threshold,
    compute_selective_metrics,
)

from .support import compute_tpcs_support, ensure_canonical_answers


def evaluate_faithful_cisc(
    traces: list[dict[str, Any]],
    verbal_confs: list[float | None],
    *,
    temp: float = 0.5,
    norm_type: str = "SOFTMAX",
    only_tie_break: bool = False,
) -> dict[str, Any]:
    """Run faithful CISC (ACL 2025 Findings) aggregation on any homogeneous or heterogeneous trace pool.

    Uses ``majority_with_conf`` (``SOFTMAX(T)`` or ``LINEAR``) on non-truncated traces with extracted answers,
    falling back to unweighted valid SC if all verbalized confidences failed to parse.
    """
    valid_pairs = [
        (t, vc)
        for t, vc in zip(traces, verbal_confs)
        if (not t.get("is_length_truncated")) and isinstance(t.get("extracted_answer"), str) and t["extracted_answer"].strip()
    ]
    if not valid_pairs:
        return {
            "selected_answer": None,
            "has_answer": False,
            "correct": False,
            "confidence": 0.0,
            "total_tokens": sum(int(t["total_tokens"]) for t in traces),
        }

    v_traces = [p[0] for p in valid_pairs]
    v_confs = [p[1] for p in valid_pairs]
    canons = ensure_canonical_answers(v_traces)
    raw_answers = [c if c is not None else t.get("extracted_answer") for c, t in zip(canons, v_traces)]

    winner, cisc_conf = majority_with_conf(
        raw_answers,
        v_confs,
        norm_type=norm_type,
        temp=temp,
        only_tie_break=only_tie_break,
    )
    if winner is None:
        res_sc, conf_sc = compute_tpcs_support(traces, None, variant="filter_unweighted_k")
        return {
            "selected_answer": res_sc["majority_answer"],
            "has_answer": res_sc["majority_answer"] is not None,
            "correct": bool(res_sc["majority_correct"]),
            "confidence": float(conf_sc),
            "total_tokens": sum(int(t["total_tokens"]) for t in traces),
        }

    corr = any(bool(t.get("correct")) for t, ans in zip(v_traces, raw_answers) if ans == winner)
    return {
        "selected_answer": winner,
        "has_answer": True,
        "correct": bool(corr),
        "confidence": float(cisc_conf),
        "total_tokens": sum(int(t["total_tokens"]) for t in traces),
    }


def evaluate_llm_jury(
    family_trace_lists: list[list[dict[str, Any]]],
    *,
    mode: str = "equal_family",
) -> dict[str, Any]:
    """Run verifier-free multi-family LLM-as-a-Jury aggregation over 2 or 3 model families.

    Modes:
      - ``equal_trace``: every valid trace across all families gets weight 1.0, support normalized by K_total.
      - ``equal_family``: each model family contributes equal total voting mass (1 / n_families split across
        its valid traces), preventing fast/verbose families from dominating.
      - ``unanimous_or_majority``: equal_family voting with agreement bonus reflected via family consensus fraction.
    """
    if not family_trace_lists:
        raise ValueError("family_trace_lists must be non-empty.")

    all_traces: list[dict[str, Any]] = []
    weights: list[float] = []
    n_fams = len(family_trace_lists)

    if mode == "equal_trace":
        for fam_tr in family_trace_lists:
            all_traces.extend(fam_tr)
            weights.extend([1.0] * len(fam_tr))
        res, conf = compute_tpcs_support(all_traces, weights, variant="filter_unweighted_k")
        return {
            "selected_answer": res["majority_answer"],
            "has_answer": res["majority_answer"] is not None,
            "correct": bool(res["majority_correct"]),
            "confidence": float(conf),
            "total_tokens": sum(int(t["total_tokens"]) for t in all_traces),
            "k_used": len(all_traces),
        }

    if mode in ("equal_family", "unanimous_or_majority"):
        for fam_tr in family_trace_lists:
            valid_cnt = sum(
                1
                for t in fam_tr
                if (not t.get("is_length_truncated")) and isinstance(t.get("extracted_answer"), str) and t["extracted_answer"].strip()
            )
            w_fam = (1.0 / valid_cnt) if valid_cnt > 0 else 0.0
            for t in fam_tr:
                all_traces.append(t)
                weights.append(0.0 if t.get("is_length_truncated") else w_fam)
        canons = ensure_canonical_answers(all_traces)
        cluster_w: dict[str, float] = collections.defaultdict(float)
        cluster_corr: dict[str, bool] = {}
        for t, can, w in zip(all_traces, canons, weights):
            if t.get("is_length_truncated") or can is None or w <= 0.0:
                continue
            cluster_w[can] += w
            cluster_corr[can] = cluster_corr.get(can, False) or bool(t.get("correct"))
        if not cluster_w:
            return {
                "selected_answer": None,
                "has_answer": False,
                "correct": False,
                "confidence": 0.0,
                "total_tokens": sum(int(t["total_tokens"]) for t in all_traces),
                "k_used": len(all_traces),
            }
        winner, w1 = sorted(cluster_w.items(), key=lambda kv: kv[1], reverse=True)[0]
        conf = float(w1) / n_fams
        return {
            "selected_answer": winner,
            "has_answer": True,
            "correct": bool(cluster_corr.get(winner, False)),
            "confidence": float(conf),
            "total_tokens": sum(int(t["total_tokens"]) for t in all_traces),
            "k_used": len(all_traces),
        }

    raise ValueError(f"Unsupported LLM Jury mode: {mode!r}")


def evaluate_target_local_verifier_choice(
    traces: list[dict[str, Any]],
    verifier_score_maps: dict[str, dict[str, float]],
    *,
    selector: str = "best_single_dev",
    fixed_verifier: str | None = None,
) -> dict[str, Any]:
    """Evaluate fixed-budget verifier selection (Target-Local Verifier Choice baseline without budget allocation).

    Selectors:
      - ``best_single_dev`` / ``fixed``: aggregate fixed pool with ``fixed_verifier``.
      - ``oracle_per_problem``: optimistic upper bound choosing whichever verifier in ``verifier_score_maps``
        yields a correct answer (or highest TPCS on tie) on the fixed pool.
    """
    if not verifier_score_maps:
        raise ValueError("verifier_score_maps must be non-empty.")

    if selector in ("best_single_dev", "fixed"):
        vname = fixed_verifier or next(iter(verifier_score_maps))
        smap = verifier_score_maps[vname]
        ws = [0.0 if t.get("skip_prm") else float(smap.get(str(t["trace_key"]), 0.0)) for t in traces]
        res, conf = compute_tpcs_support(traces, ws, variant="full_tpcs")
        return {
            "selected_verifier": vname,
            "selected_answer": res["majority_answer"],
            "has_answer": res["majority_answer"] is not None,
            "correct": bool(res["majority_correct"]),
            "confidence": float(conf),
            "total_tokens": sum(int(t["total_tokens"]) for t in traces),
        }

    if selector == "oracle_per_problem":
        best_res: dict[str, Any] | None = None
        for vname, smap in verifier_score_maps.items():
            ws = [0.0 if t.get("skip_prm") else float(smap.get(str(t["trace_key"]), 0.0)) for t in traces]
            res, conf = compute_tpcs_support(traces, ws, variant="full_tpcs")
            cand = {
                "selected_verifier": vname,
                "selected_answer": res["majority_answer"],
                "has_answer": res["majority_answer"] is not None,
                "correct": bool(res["majority_correct"]),
                "confidence": float(conf),
                "total_tokens": sum(int(t["total_tokens"]) for t in traces),
            }
            if best_res is None:
                best_res = cand
            elif (cand["has_answer"] and cand["correct"]) and not (best_res["has_answer"] and best_res["correct"]):
                best_res = cand
            elif (cand["has_answer"] and cand["correct"]) == (best_res["has_answer"] and best_res["correct"]) and cand["confidence"] > best_res["confidence"]:
                best_res = cand
        assert best_res is not None
        return best_res

    raise ValueError(f"Unsupported Target-Local selector: {selector!r}")


def evaluate_split_conformal_risk_control(
    dev_items: list[TrustworthyItem],
    test_items: list[TrustworthyItem],
    *,
    target_risks: tuple[float, ...] = (0.02, 0.05, 0.10),
    delta: float = 0.10,
    max_grid_points: int = 40,
) -> list[dict[str, Any]]:
    """Evaluate finite-sample risk control (Agreement Is Not Truth baseline) transferring dev thresholds to test."""
    rows: list[dict[str, Any]] = []
    for alpha in target_risks:
        cal = calibrate_ltt_threshold(
            dev_items,
            alpha,
            delta=delta,
            max_grid_points=max_grid_points,
        )
        thr = float(cal["threshold"])
        ev = compute_selective_metrics(test_items, threshold=thr)
        rows.append(
            {
                "target_risk": float(alpha),
                "delta": float(delta),
                "threshold": thr,
                "cal_coverage": float(cal["cal_coverage"]),
                "cal_ucb": float(cal["cal_ucb"]),
                "test_coverage": float(ev["coverage"]),
                "test_selective_risk": float(ev["selective_risk"]),
                "test_selective_accuracy": float(ev["selective_accuracy"]),
                "test_silent_error_rate": float(ev["silent_error_rate"]),
                "test_accepted": int(ev["accepted"]),
                "test_total": int(ev["total"]),
                "risk_controlled": bool(ev["selective_risk"] <= alpha),
            }
        )
    return rows
