"""CARE integration and decoupled selective-prediction confidence rules for RiCL-woDAG v2."""

from __future__ import annotations

from typing import Any

from ricl_experiment.baselines.qwen_tir import _cluster_equivalent_answers
from ricl_experiment.care_study.care_metrics import compute_care_score
from ricl_experiment.care_study.pool_builder import normalize_care_answer


def ensure_canonical_answers(traces: list[dict[str, Any]]) -> list[str | None]:
    """Return canonical answer per trace, clustering valid extracted answers if missing."""
    has_all = all(("canonical_answer" in t or t.get("is_length_truncated") or not t.get("extracted_answer")) for t in traces)
    if has_all and any("canonical_answer" in t for t in traces):
        return [t.get("canonical_answer") if (not t.get("is_length_truncated")) else None for t in traces]

    raw_vals: list[str | None] = []
    for t in traces:
        if t.get("is_length_truncated"):
            raw_vals.append(None)
        else:
            raw_vals.append(normalize_care_answer(t.get("extracted_answer")))
    _, cmap = _cluster_equivalent_answers(raw_vals)
    out: list[str | None] = []
    for ans in raw_vals:
        if isinstance(ans, str) and ans.strip():
            out.append(cmap.get(ans.strip(), ans.strip()))
        else:
            out.append(None)
    return out


def compute_decoupled_confidence(
    traces: list[dict[str, Any]],
    weights: list[float],
    *,
    rule: str = "WinSum_over_K",
    lam: float = 0.5,
) -> tuple[dict[str, Any], float]:
    """Compute CARE selection and decoupled selective confidence.

    Rules:
      - ``CARE``: standard ``compute_care_score`` margin-adjusted consensus confidence.
      - ``CARE_x_WinMeanP``: ``care_conf * mean(w_i for i in winner)`` (restores unanimous-wrong awareness).
      - ``WinSum_over_K``: ``sum(w_i for i in winner) / len(traces)`` (penalizes truncation, disagreement, and CW).
    """
    res = compute_care_score(traces, weights=weights, lam=lam)
    maj_ans = res["majority_answer"]
    if maj_ans is None:
        return res, 0.0

    canon_list = ensure_canonical_answers(traces)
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
