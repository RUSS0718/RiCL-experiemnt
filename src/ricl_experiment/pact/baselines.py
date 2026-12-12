"""Faithful implementations of closely related 2025-2026 baselines for PACT (WP-5)."""

from __future__ import annotations

import collections
import math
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


def evaluate_per_draw_split_conformal_risk_control(
    items: list[TrustworthyItem],
    *,
    n_problems: int,
    n_draws: int,
    target_risks: tuple[float, ...] = (0.05, 0.08, 0.10, 0.15),
    delta: float = 0.10,
    cal_frac: float = 0.5,
    max_grid_points: int = 40,
) -> list[dict[str, Any]]:
    """Run leak-free per-draw independent question-group LTT risk control (fixes WP-6 pseudoreplication)."""
    import hashlib

    if len(items) != n_problems * n_draws:
        raise ValueError(f"Expected {n_problems * n_draws} items, got {len(items)}")

    rows: list[dict[str, Any]] = []
    for alpha in target_risks:
        covs: list[float] = []
        risks: list[float] = []
        ctrl_flags: list[bool] = []
        thrs: list[float] = []
        n_cal_groups_list: list[int] = []
        n_eval_groups_list: list[int] = []

        for d_i in range(n_draws):
            draw = items[d_i * n_problems : (d_i + 1) * n_problems]
            groups: dict[str, list[TrustworthyItem]] = collections.defaultdict(list)
            for it in draw:
                groups[it.question_group_id].append(it)
            ordered_g = sorted(groups.keys(), key=lambda g: hashlib.sha256(g.encode("utf-8")).hexdigest())
            n_cal = max(1, min(len(ordered_g) - 1, int(round(len(ordered_g) * cal_frac))))
            cal_its = [it for g in ordered_g[:n_cal] for it in groups[g]]
            eval_its = [it for g in ordered_g[n_cal:] for it in groups[g]]

            cal = calibrate_ltt_threshold(cal_its, alpha, delta=delta, max_grid_points=max_grid_points)
            thr = float(cal["threshold"])
            ev = compute_selective_metrics(eval_its, threshold=thr)
            covs.append(float(ev["coverage"]))
            risks.append(float(ev["selective_risk"]))
            ctrl_flags.append(float(ev["selective_risk"]) <= alpha)
            thrs.append(thr)
            n_cal_groups_list.append(n_cal)
            n_eval_groups_list.append(len(ordered_g) - n_cal)

        rows.append(
            {
                "target_risk": float(alpha),
                "delta": float(delta),
                "n_draws": int(n_draws),
                "n_cal_groups": int(n_cal_groups_list[0]),
                "n_eval_groups": int(n_eval_groups_list[0]),
                "mean_threshold": round(float(np.mean(thrs)), 4),
                "mean_coverage": round(float(np.mean(covs)), 4),
                "p10_coverage": round(float(np.percentile(covs, 10)), 4),
                "mean_test_risk": round(float(np.mean(risks)), 5),
                "p90_test_risk": round(float(np.percentile(risks, 90)), 5),
                "empirical_control_rate": round(float(np.mean(ctrl_flags)), 4),
            }
        )
    return rows


def evaluate_exploratory_cross_dist_transfer(
    dev_items: list[TrustworthyItem],
    test_items: list[TrustworthyItem],
    *,
    n_dev: int,
    n_test: int,
    n_draws: int,
    target_risks: tuple[float, ...] = (0.05, 0.08, 0.10),
    delta: float = 0.10,
    max_grid_points: int = 40,
) -> list[dict[str, Any]]:
    """Per-draw exploratory threshold transfer from dev distribution to test distribution (no formal ID guarantee)."""
    if len(dev_items) != n_dev * n_draws or len(test_items) != n_test * n_draws:
        raise ValueError("Item length mismatch for per-draw exploratory transfer.")

    rows: list[dict[str, Any]] = []
    for alpha in target_risks:
        covs: list[float] = []
        risks: list[float] = []
        ctrl_flags: list[bool] = []
        thrs: list[float] = []
        n_dev_groups = len({it.question_group_id for it in dev_items[:n_dev]})

        for d_i in range(n_draws):
            d_sl = dev_items[d_i * n_dev : (d_i + 1) * n_dev]
            t_sl = test_items[d_i * n_test : (d_i + 1) * n_test]
            cal = calibrate_ltt_threshold(d_sl, alpha, delta=delta, max_grid_points=max_grid_points)
            thr = float(cal["threshold"])
            ev = compute_selective_metrics(t_sl, threshold=thr)
            covs.append(float(ev["coverage"]))
            risks.append(float(ev["selective_risk"]))
            ctrl_flags.append(float(ev["selective_risk"]) <= alpha)
            thrs.append(thr)

        rows.append(
            {
                "target_risk": float(alpha),
                "delta": float(delta),
                "n_draws": int(n_draws),
                "n_cal_groups": int(n_dev_groups),
                "mean_threshold": round(float(np.mean(thrs)), 4),
                "mean_coverage": round(float(np.mean(covs)), 4),
                "mean_test_risk": round(float(np.mean(risks)), 5),
                "empirical_transfer_below_alpha_rate": round(float(np.mean(ctrl_flags)), 4),
            }
        )
    return rows


def _aggregate_weighted_modelswitch(
    stage_pools: list[tuple[list[dict[str, Any]], float]],
) -> tuple[dict[str, Any], float]:
    """Compute ModelSwitch (arXiv:2504.00762) internal entropy weight W_alpha * external weight W_beta."""
    flat_traces = [t for pool, _ in stage_pools for t in pool]
    all_canons = ensure_canonical_answers(flat_traces)
    cluster_w: dict[str, float] = collections.defaultdict(float)
    cluster_corr: dict[str, bool] = {}

    offset = 0
    total_mass = 0.0
    for pool, w_beta in stage_pools:
        n_m = len(pool)
        can_m = all_canons[offset : offset + n_m]
        offset += n_m
        valid_indices = [
            i for i, (t, c) in enumerate(zip(pool, can_m)) if (not t.get("is_length_truncated")) and (c is not None)
        ]
        if not valid_indices:
            continue
        counts = collections.Counter(can_m[i] for i in valid_indices)
        n_val = len(valid_indices)
        entropy = 0.0
        for cnt in counts.values():
            p = cnt / n_val
            if p > 0.0:
                entropy -= p * math.log(p)
        denom_ent = math.log(max(2, n_val))
        norm_ent = min(1.0, max(0.0, entropy / denom_ent)) if denom_ent > 0 else 0.0
        w_alpha = max(1e-3, 1.0 - norm_ent)
        w_trace = w_alpha * max(1e-6, float(w_beta))
        total_mass += w_trace * n_m
        for i in valid_indices:
            c = str(can_m[i])
            cluster_w[c] += w_trace
            cluster_corr[c] = cluster_corr.get(c, False) or bool(pool[i].get("correct"))

    if not cluster_w:
        return {"majority_answer": None, "majority_correct": False}, 0.0

    ordered = sorted(cluster_w.items(), key=lambda kv: (-kv[1], kv[0]))
    maj_ans, w1 = ordered[0]
    maj_corr = bool(cluster_corr.get(maj_ans, False))
    conf = float(w1) / max(1e-12, total_mass)
    return {"majority_answer": maj_ans, "majority_correct": maj_corr}, min(1.0, max(0.0, conf))


def evaluate_modelswitch(
    fam_a_traces: list[dict[str, Any]],
    fam_b_traces: list[dict[str, Any]],
    *,
    consistency_threshold: float = 0.75,
    k_first: int = 2,
    k_second: int = 4,
    order: str = "a_then_b",
    score_fn: Any = None,
    support_variant: str | None = None,
    aggregation: str = "unweighted",
    external_weights: tuple[float, float] = (1.0, 1.0),
    verifier_gate_tau: float | None = None,
) -> dict[str, Any]:
    """Faithful prefix-causal ModelSwitch (AAAI 2026, arXiv:2504.00762) multi-LLM consistency switching baseline.

    Supports unweighted vote fallback, faithful W_alpha * W_beta weighted voting (``aggregation='weighted_ms'``),
    and optional verifier gating (``verifier_gate_tau``) / verifier aggregation (``score_fn``).
    """
    if aggregation not in ("unweighted", "weighted_ms"):
        raise ValueError(f"Unsupported ModelSwitch aggregation: {aggregation!r}")
    if verifier_gate_tau is not None and score_fn is None:
        raise ValueError("score_fn is required when verifier_gate_tau is set.")

    if order == "a_then_b":
        first_pool, second_pool = list(fam_a_traces), list(fam_b_traces)
    elif order == "b_then_a":
        first_pool, second_pool = list(fam_b_traces), list(fam_a_traces)
    else:
        raise ValueError(f"Unsupported ModelSwitch order: {order!r}")

    prefix1 = first_pool[: max(1, int(k_first))]
    canons1 = ensure_canonical_answers(prefix1)
    valid1 = [c for t, c in zip(prefix1, canons1) if (not t.get("is_length_truncated")) and (c is not None)]
    if valid1:
        top_ans, top_cnt = collections.Counter(valid1).most_common(1)[0]
        consistency = top_cnt / len(prefix1)
    else:
        top_ans = None
        consistency = 0.0

    cons_ok = bool(valid1 and (consistency >= consistency_threshold))
    if verifier_gate_tau is not None and cons_ok:
        top_scores = [
            0.0 if t.get("skip_prm") else float(score_fn(t))
            for t, c in zip(prefix1, canons1)
            if (not t.get("is_length_truncated")) and (c == top_ans)
        ]
        if len(prefix1) <= 2:
            ver_ok = bool(top_scores) and min(top_scores) >= float(verifier_gate_tau)
        else:
            ver_ok = bool(top_scores) and (sum(top_scores) / len(top_scores)) >= float(verifier_gate_tau)
        early_stopped = bool(cons_ok and ver_ok)
    else:
        early_stopped = cons_ok

    prefix2 = [] if early_stopped else second_pool[: max(1, int(k_second))]
    used_traces = prefix1 + prefix2

    if score_fn is not None:
        ws = [0.0 if t.get("skip_prm") else float(score_fn(t)) for t in used_traces]
        var = support_variant or "full_tpcs"
        res, conf = compute_tpcs_support(used_traces, ws, variant=var)
    elif aggregation == "weighted_ms":
        stage_pools = [(prefix1, float(external_weights[0]))]
        if prefix2:
            stage_pools.append((prefix2, float(external_weights[1])))
        res, conf = _aggregate_weighted_modelswitch(stage_pools)
    else:
        ws = [1.0] * len(used_traces)
        var = support_variant or "filter_unweighted_k"
        res, conf = compute_tpcs_support(used_traces, ws, variant=var)

    has_ans = res["majority_answer"] is not None
    corr = bool(res["majority_correct"])
    return {
        "selected_answer": res["majority_answer"],
        "has_answer": has_ans,
        "correct": corr,
        "confidence": float(conf),
        "k_used": len(used_traces),
        "stage_sizes": (len(prefix1), len(prefix2)),
        "total_tokens": sum(int(t["total_tokens"]) for t in used_traces),
        "early_stopped": early_stopped,
        "false_consensus_early_stop": bool(early_stopped and not (has_ans and corr)),
    }
