"""Truncation-Penalized Consensus Support (TPCS) and prefix-causal answer clustering for PACT."""

from __future__ import annotations

import collections
from typing import Any

from ricl_experiment.baselines.qwen_tir import _cluster_equivalent_answers
from ricl_experiment.care_study.care_metrics import compute_care_score
from ricl_experiment.care_study.pool_builder import normalize_care_answer
from ricl_experiment.wodag_v2.calibration import _cluster_prefix_cached, ensure_canonical_answers

VALID_SUPPORT_VARIANTS: tuple[str, ...] = (
    "full_tpcs",
    "filter_only_kvalid",
    "filter_unweighted_k",
    "no_filter_no_penalty",
    "legacy_care",
)


def _cluster_all_answers_no_trunc_filter(traces: list[dict[str, Any]]) -> list[str | None]:
    """Cluster extracted answers over the observed prefix without filtering truncated traces."""
    raw_vals: list[str | None] = []
    for t in traces:
        norm = normalize_care_answer(t.get("extracted_answer"))
        raw_vals.append(norm.strip() if isinstance(norm, str) and norm.strip() else None)
    return list(_cluster_prefix_cached(tuple(raw_vals)))


def _aggregate_weighted_clusters(
    traces: list[dict[str, Any]],
    canon_list: list[str | None],
    weights: list[float],
    *,
    denom: int,
) -> dict[str, Any]:
    """Aggregate retained cluster weights and compute normalized winning support."""
    cluster_w: dict[str, float] = collections.defaultdict(float)
    cluster_correct: dict[str, bool] = {}
    retained_indices: list[int] = []

    for idx, (tr, can, w) in enumerate(zip(traces, canon_list, weights)):
        if can is None:
            continue
        retained_indices.append(idx)
        clipped_w = max(0.0, min(1.0, float(w)))
        cluster_w[can] += clipped_w
        cluster_correct[can] = cluster_correct.get(can, False) or bool(tr.get("correct"))

    k_total = len(traces)
    m_trunc = sum(1 for t in traces if t.get("is_length_truncated"))
    if not retained_indices:
        return {
            "majority_answer": None,
            "majority_correct": False,
            "support": 0.0,
            "winner_weight_sum": 0.0,
            "k_retained": 0,
            "k_total": k_total,
            "m_trunc": m_trunc,
            "denom": max(1, denom),
        }

    ordered = sorted(cluster_w.items(), key=lambda kv: kv[1], reverse=True)
    maj_ans, w1 = ordered[0]
    maj_corr = cluster_correct.get(maj_ans, False)
    eff_denom = max(1, int(denom))
    return {
        "majority_answer": maj_ans,
        "majority_correct": bool(maj_corr),
        "support": float(w1) / eff_denom,
        "winner_weight_sum": float(w1),
        "k_retained": len(retained_indices),
        "k_total": k_total,
        "m_trunc": m_trunc,
        "denom": eff_denom,
    }


def compute_tpcs_support(
    traces: list[dict[str, Any]],
    weights: list[float] | None = None,
    *,
    variant: str = "full_tpcs",
    legacy_lam: float = 0.5,
) -> tuple[dict[str, Any], float]:
    """Compute answer selection and Truncation-Penalized Consensus Support (TPCS) on an observed prefix.

    Variants (for orthogonal truncation mechanism ablations):
      - ``full_tpcs`` (default): filter truncated & empty traces, verifier-weighted, divide by ``K=len(traces)``.
      - ``filter_only_kvalid``: filter truncated & empty traces, verifier-weighted, divide by ``K_valid`` (no 1/K penalty).
      - ``filter_unweighted_k``: filter truncated & empty traces, unit weights, divide by ``K=len(traces)`` (no verifier weights).
      - ``no_filter_no_penalty``: retain truncated traces that carry an answer, divide by ``K_ans`` (no filter, no 1/K penalty).
      - ``legacy_care``: reference-only historical ``compute_care_score(..., lam=legacy_lam)`` margin score.
    """
    if variant not in VALID_SUPPORT_VARIANTS:
        raise ValueError(f"Unknown TPCS support variant: {variant!r}")

    k_total = len(traces)
    if k_total == 0:
        empty_res = {
            "majority_answer": None,
            "majority_correct": False,
            "support": 0.0,
            "winner_weight_sum": 0.0,
            "k_retained": 0,
            "k_total": 0,
            "m_trunc": 0,
            "denom": 1,
        }
        return empty_res, 0.0

    raw_weights = [1.0] * k_total if weights is None else [float(w) for w in weights]
    if len(raw_weights) != k_total:
        raise ValueError(f"Expected {k_total} weights, got {len(raw_weights)}")

    if variant == "legacy_care":
        canon_list = ensure_canonical_answers(traces)
        local_traces: list[dict[str, Any]] = []
        for t, can in zip(traces, canon_list):
            lt = dict(t)
            lt.pop("canonical_answer", None)
            if t.get("is_length_truncated") or can is None:
                lt["extracted_answer"] = None
            else:
                lt["canonical_answer"] = can
            local_traces.append(lt)
        res = compute_care_score(local_traces, weights=raw_weights, lam=legacy_lam)
        conf = float(res["care_conf"]) if res["majority_answer"] is not None else 0.0
        res["support"] = conf
        return res, conf

    if variant == "no_filter_no_penalty":
        canon_list = _cluster_all_answers_no_trunc_filter(traces)
        k_ans = sum(1 for c in canon_list if c is not None)
        res = _aggregate_weighted_clusters(traces, canon_list, raw_weights, denom=max(1, k_ans))
        return res, float(res["support"])

    canon_list = ensure_canonical_answers(traces)
    eff_canons = [
        None if (t.get("is_length_truncated") or can is None) else can
        for t, can in zip(traces, canon_list)
    ]
    k_valid = sum(1 for c in eff_canons if c is not None)

    if variant == "filter_only_kvalid":
        res = _aggregate_weighted_clusters(traces, eff_canons, raw_weights, denom=max(1, k_valid))
        return res, float(res["support"])

    if variant == "filter_unweighted_k":
        unit_weights = [1.0] * k_total
        res = _aggregate_weighted_clusters(traces, eff_canons, unit_weights, denom=k_total)
        return res, float(res["support"])

    # full_tpcs (default)
    res = _aggregate_weighted_clusters(traces, eff_canons, raw_weights, denom=k_total)
    return res, float(res["support"])
