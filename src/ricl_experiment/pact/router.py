"""Prefix-Causal Tiered Router (K=2 -> 4 -> 8) for PACT."""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Any, Callable

from .support import compute_tpcs_support, ensure_canonical_answers


@dataclass(frozen=True)
class PactRoutingConfig:
    """Locked configuration for PACT Prefix-Causal Tiered Routing."""

    mode: str = "2to4to8"  # 2to4to8 | 2to8 | always_k8
    tier1_tau: float = 0.50
    tier2_tau: float = 0.50
    tier2_min_votes: int = 3
    support_variant: str = "full_tpcs"


@dataclass(frozen=True)
class PactResult:
    """Single-problem prefix-causal routing outcome and selective risk score."""

    problem_id: str
    question_group_id: str
    selected_answer: str | None
    has_answer: bool
    correct: bool
    confidence: float
    exit_tier: int
    k_used: int
    total_tokens: int


def _is_valid_trace(trace: dict[str, Any], canon: str | None, *, allow_truncated: bool = False) -> bool:
    if allow_truncated:
        return canon is not None
    return (not trace.get("is_length_truncated")) and (canon is not None) and (not trace.get("skip_prm"))


def route_prefix_causal(
    family_a_traces: list[dict[str, Any]],
    family_b_traces: list[dict[str, Any]],
    score_fn: Callable[[dict[str, Any]], float],
    config: PactRoutingConfig | None = None,
) -> PactResult:
    """Route a problem across two heterogeneous model families using strict prefix causality (K=2 -> 4 -> 8).

    Tier 1 (K=2: 1 A + 1 B): early-exit if both valid, canonical answers agree, and min verifier score >= tier1_tau.
    Tier 2 (K=4: 2 A + 2 B): early-exit if top canonical answer has >= tier2_min_votes and mean winner score >= tier2_tau.
    Tier 3 (K=8: up to 4 A + 4 B): full heterogeneous pool aggregated with TPCS support.
    """
    cfg = config or PactRoutingConfig()
    a_pool = list(family_a_traces[:4])
    b_pool = list(family_b_traces[:4])
    if not a_pool or not b_pool:
        raise ValueError("Both heterogeneous model families must provide at least 1 trace.")

    if cfg.mode == "always_k8":
        selected_traces = a_pool + b_pool
        exit_tier = 3
    else:
        pair = [a_pool[0], b_pool[0]]
        c0, c1 = ensure_canonical_answers(pair)
        both_ok = _is_valid_trace(pair[0], c0) and _is_valid_trace(pair[1], c1)
        agree_t1 = both_ok and (c0 == c1)
        min_score_t1 = min(score_fn(pair[0]), score_fn(pair[1])) if both_ok else 0.0

        if agree_t1 and min_score_t1 >= cfg.tier1_tau:
            selected_traces = pair
            exit_tier = 1
        elif cfg.mode == "2to8":
            selected_traces = a_pool + b_pool
            exit_tier = 3
        elif cfg.mode == "2to4to8":
            k4_pool = a_pool[:2] + b_pool[:2]
            k4_canons = ensure_canonical_answers(k4_pool)
            valid_canons = [can for t, can in zip(k4_pool, k4_canons) if _is_valid_trace(t, can)]
            counts = collections.Counter(valid_canons)
            top_ans, top_cnt = counts.most_common(1)[0] if counts else (None, 0)
            if top_ans is not None and top_cnt >= cfg.tier2_min_votes:
                win_scores = [
                    score_fn(t)
                    for t, can in zip(k4_pool, k4_canons)
                    if _is_valid_trace(t, can) and can == top_ans
                ]
                mean_win = sum(win_scores) / max(1, len(win_scores))
            else:
                mean_win = 0.0

            if top_cnt >= cfg.tier2_min_votes and mean_win >= cfg.tier2_tau:
                selected_traces = k4_pool
                exit_tier = 2
            else:
                selected_traces = a_pool + b_pool
                exit_tier = 3
        else:
            raise ValueError(f"Unsupported routing mode: {cfg.mode}")

    weights = [0.0 if t.get("skip_prm") else float(score_fn(t)) for t in selected_traces]
    tpcs_res, conf = compute_tpcs_support(
        selected_traces,
        weights,
        variant=cfg.support_variant,
    )
    tot_tok = sum(int(t["total_tokens"]) for t in selected_traces)
    ref = selected_traces[0]
    return PactResult(
        problem_id=str(ref["problem_id"]),
        question_group_id=str(ref["question_group_id"]),
        selected_answer=tpcs_res["majority_answer"],
        has_answer=tpcs_res["majority_answer"] is not None,
        correct=bool(tpcs_res["majority_correct"]),
        confidence=float(conf),
        exit_tier=exit_tier,
        k_used=len(selected_traces),
        total_tokens=tot_tok,
    )
