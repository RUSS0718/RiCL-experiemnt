"""CARE integration and decoupled selective-prediction confidence rules for RiCL-woDAG v2."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from ricl_experiment.baselines.qwen_tir import _cluster_equivalent_answers
from ricl_experiment.care_study.care_metrics import compute_care_score
from ricl_experiment.care_study.pool_builder import normalize_care_answer


@lru_cache(maxsize=65536)
def _cluster_prefix_cached(norm_tuple: tuple[str | None, ...]) -> tuple[str | None, ...]:
    """Deterministically cluster an observed answer prefix without cross-trace lookahead."""
    _, cmap = _cluster_equivalent_answers(list(norm_tuple))
    out: list[str | None] = []
    for ans in norm_tuple:
        if isinstance(ans, str) and ans.strip():
            out.append(cmap.get(ans.strip(), ans.strip()))
        else:
            out.append(None)
    return tuple(out)


def ensure_canonical_answers(traces: list[dict[str, Any]]) -> list[str | None]:
    """Cluster answers strictly over the currently observed ``traces`` prefix.

    Any pre-populated ``canonical_answer`` on input trace dicts is intentionally ignored
    so adaptive tiers never leak equivalence clusters from unobserved future traces.
    """
    raw_vals: list[str | None] = []
    for t in traces:
        if t.get("is_length_truncated"):
            raw_vals.append(None)
        else:
            norm = normalize_care_answer(t.get("extracted_answer"))
            raw_vals.append(norm.strip() if isinstance(norm, str) and norm.strip() else None)
    return list(_cluster_prefix_cached(tuple(raw_vals)))


def compute_decoupled_confidence(
    traces: list[dict[str, Any]],
    weights: list[float],
    *,
    rule: str = "WinSum_over_K",
    lam: float = 0.5,
) -> tuple[dict[str, Any], float]:
    """Compute CARE selection and decoupled selective confidence on the observed prefix.

    Rules:
      - ``CARE``: standard ``compute_care_score`` margin-adjusted consensus confidence.
      - ``CARE_x_WinMeanP``: ``care_conf * mean(w_i for i in winner)`` (restores unanimous-wrong awareness).
      - ``WinSum_over_K``: ``sum(w_i for i in winner) / len(traces)`` (penalizes truncation, disagreement, and CW).
    """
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

    res = compute_care_score(local_traces, weights=weights, lam=lam)
    maj_ans = res["majority_answer"]
    if maj_ans is None:
        return res, 0.0

    win_weights = [
        float(w)
        for t, w, can in zip(traces, weights, canon_list)
        if (not t.get("is_length_truncated")) and (can == maj_ans)
    ]

    if rule == "CARE":
        return res, float(res["care_conf"])
    if rule == "CARE_x_WinMeanP":
        mean_wp = sum(win_weights) / max(1, len(win_weights))
        return res, float(res["care_conf"]) * mean_wp
    if rule == "WinSum_over_K":
        return res, sum(win_weights) / max(1, len(traces))
    raise ValueError(f"Unknown decoupled confidence rule: {rule}")
