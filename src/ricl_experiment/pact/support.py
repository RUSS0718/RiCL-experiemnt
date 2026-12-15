"""Truncation-Penalized Consensus Support (TPCS) and prefix-causal answer clustering for PACT."""

from __future__ import annotations

import collections
import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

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


def _validate_unit_weight(value: Any, index: int) -> float:
    """Validate a finite verifier weight in ``[0.0, 1.0]`` (never silently clamping NaN -> 1.0)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"weights[{index}] must be a real number, got {type(value).__name__}")
    w = float(value)
    if not math.isfinite(w):
        raise ValueError(f"weights[{index}] must be finite, got {value!r}")
    if w < 0.0 or w > 1.0:
        raise ValueError(f"weights[{index}] must be in [0.0, 1.0], got {w}")
    return w


def _validate_weights(weights: Sequence[float] | None, expected_len: int) -> list[float]:
    if weights is None:
        return [1.0] * expected_len
    if isinstance(weights, (str, bytes, Mapping)) or not isinstance(weights, Sequence):
        raise TypeError("weights must be a sequence of floats in [0.0, 1.0]")
    if len(weights) != expected_len:
        raise ValueError(f"Expected {expected_len} weights, got {len(weights)}")
    return [_validate_unit_weight(w, idx) for idx, w in enumerate(weights)]


def _validate_traces(traces: Sequence[Mapping[str, Any]]) -> None:
    if isinstance(traces, (str, bytes, Mapping)) or not isinstance(traces, Sequence):
        raise TypeError("traces must be a sequence of mapping objects")
    for idx, tr in enumerate(traces):
        if not isinstance(tr, Mapping):
            raise TypeError(f"traces[{idx}] must be a mapping, got {type(tr).__name__}")


def _is_skipped_or_truncated(trace: Mapping[str, Any]) -> bool:
    return bool(trace.get("is_length_truncated") or trace.get("skip_prm"))


def _cluster_all_answers_no_trunc_filter(traces: Sequence[Mapping[str, Any]]) -> list[str | None]:
    """Cluster extracted answers over the observed prefix without filtering truncated traces."""
    raw_vals: list[str | None] = []
    for t in traces:
        norm = normalize_care_answer(t.get("extracted_answer"))
        raw_vals.append(norm.strip() if isinstance(norm, str) and norm.strip() else None)
    return list(_cluster_prefix_cached(tuple(raw_vals)))


def _aggregate_weighted_clusters(
    traces: Sequence[Mapping[str, Any]],
    canon_list: Sequence[str | None],
    weights: Sequence[float],
    *,
    denom: int,
) -> dict[str, Any]:
    """Aggregate retained cluster weights and compute normalized winning support."""
    _validate_traces(traces)
    if isinstance(denom, (bool, np.bool_)) or not isinstance(denom, numbers.Integral):
        raise TypeError(f"denom must be an integer, got {type(denom).__name__}")
    eff_denom = int(denom)
    if eff_denom < 1:
        raise ValueError(f"denom must be >= 1, got {eff_denom}")

    k_total = len(traces)
    if len(canon_list) != k_total:
        raise ValueError(f"Expected {k_total} canonical answers, got {len(canon_list)}")
    clean_weights = _validate_weights(weights, k_total)

    cluster_w: dict[str, float] = collections.defaultdict(float)
    cluster_correct: dict[str, bool] = {}
    retained_indices: list[int] = []

    for idx, (tr, can, w) in enumerate(zip(traces, canon_list, clean_weights, strict=True)):
        if can is None or (isinstance(can, str) and not can.strip()):
            continue
        retained_indices.append(idx)
        cluster_w[can] += w
        cluster_correct[can] = cluster_correct.get(can, False) or bool(tr.get("correct"))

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
            "denom": eff_denom,
        }

    ordered = sorted(cluster_w.items(), key=lambda kv: kv[1], reverse=True)
    maj_ans, w1 = ordered[0]
    maj_corr = cluster_correct.get(maj_ans, False)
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
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float] | None = None,
    *,
    variant: str = "full_tpcs",
    legacy_lam: float = 0.5,
) -> tuple[dict[str, Any], float]:
    """Compute answer selection and Truncation-Penalized Consensus Support (TPCS) on an observed prefix.

    Variants (for orthogonal truncation mechanism ablations):
      - ``full_tpcs`` (default): filter truncated, skipped-PRM & empty traces, verifier-weighted,
        divide by ``K=len(traces)``.
      - ``filter_only_kvalid``: filter truncated, skipped-PRM & empty traces, verifier-weighted,
        divide by ``K_valid`` (no 1/K penalty).
      - ``filter_unweighted_k``: filter truncated, skipped-PRM & empty traces, unit weights,
        divide by ``K=len(traces)`` (no verifier weights).
      - ``no_filter_no_penalty``: retain truncated traces that carry an answer, divide by ``K_ans``
        (no filter, no 1/K penalty).
      - ``legacy_care``: reference-only historical ``compute_care_score(..., lam=legacy_lam)`` margin score.
    """
    if variant not in VALID_SUPPORT_VARIANTS:
        raise ValueError(f"Unknown TPCS support variant: {variant!r}")
    if isinstance(legacy_lam, (bool, np.bool_)) or not isinstance(legacy_lam, numbers.Real):
        raise TypeError(f"legacy_lam must be a real number, got {type(legacy_lam).__name__}")
    lam_val = float(legacy_lam)
    if not math.isfinite(lam_val):
        raise ValueError(f"legacy_lam must be finite, got {legacy_lam!r}")

    _validate_traces(traces)
    k_total = len(traces)
    raw_weights = _validate_weights(weights, k_total)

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

    trace_list = list(traces)

    if variant == "legacy_care":
        canon_list = ensure_canonical_answers(trace_list)
        local_traces: list[dict[str, Any]] = []
        for t, can in zip(trace_list, canon_list, strict=True):
            lt = dict(t)
            lt.pop("canonical_answer", None)
            if _is_skipped_or_truncated(t) or can is None:
                lt["extracted_answer"] = None
            else:
                lt["canonical_answer"] = can
            local_traces.append(lt)
        res = compute_care_score(local_traces, weights=raw_weights, lam=lam_val)
        conf = float(res["care_conf"]) if res["majority_answer"] is not None else 0.0
        res["support"] = conf
        return res, conf

    if variant == "no_filter_no_penalty":
        canon_list = _cluster_all_answers_no_trunc_filter(trace_list)
        k_ans = sum(1 for c in canon_list if c is not None)
        res = _aggregate_weighted_clusters(trace_list, canon_list, raw_weights, denom=max(1, k_ans))
        return res, float(res["support"])

    canon_list = ensure_canonical_answers(trace_list)
    eff_canons = [
        None if (_is_skipped_or_truncated(t) or can is None) else can
        for t, can in zip(trace_list, canon_list, strict=True)
    ]
    k_valid = sum(1 for c in eff_canons if c is not None)

    if variant == "filter_only_kvalid":
        res = _aggregate_weighted_clusters(trace_list, eff_canons, raw_weights, denom=max(1, k_valid))
        return res, float(res["support"])

    if variant == "filter_unweighted_k":
        unit_weights = [1.0] * k_total
        res = _aggregate_weighted_clusters(trace_list, eff_canons, unit_weights, denom=k_total)
        return res, float(res["support"])

    # full_tpcs (default)
    res = _aggregate_weighted_clusters(trace_list, eff_canons, raw_weights, denom=k_total)
    return res, float(res["support"])
