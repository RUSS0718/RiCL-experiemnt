"""Verifier-gated 3-tier heterogeneous adaptive routing (RiCL-woDAG v2)."""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Any, Callable

from .calibration import compute_decoupled_confidence, ensure_canonical_answers


@dataclass(frozen=True)
class RoutingConfig:
    """Locked configuration for RiCL-woDAG v2 adaptive heterogeneous routing."""

    mode: str = "2to4to8"  # 2to4to8 | 2to8 | always_k8
    tier1_tau: float = 0.50
    tier2_tau: float = 0.50
    tier2_min_votes: int = 3
    conf_rule: str = "WinSum_over_K"  # WinSum_over_K | CARE_x_WinMeanP | CARE
    lam: float = 0.5


@dataclass(frozen=True)
class WoDAGv2Result:
    """Single-problem routing outcome and calibrated selective prediction."""

    problem_id: str
    question_group_id: str
    selected_answer: str | None
    has_answer: bool
    correct: bool
    confidence: float
    exit_tier: int
    k_used: int
    total_tokens: int


def _is_valid_trace(trace: dict[str, Any], canon: str | None) -> bool:
    return (not trace.get("is_length_truncated")) and (canon is not None) and (not trace.get("skip_prm"))


def route_hetero_problem(
    family_a_traces: list[dict[str, Any]],
    family_b_traces: list[dict[str, Any]],
    score_fn: Callable[[dict[str, Any]], float],
    config: RoutingConfig | None = None,
) -> WoDAGv2Result:
    """Route a problem across up to two heterogeneous model families (K=2 -> 4 -> 8).

    Tier 1 (K=2: 1 A + 1 B): early-exit if both valid, canonical answers agree, and min score >= tier1_tau.
    Tier 2 (K=4: 2 A + 2 B): early-exit if top canonical answer has >= tier2_min_votes and mean winner score >= tier2_tau.
    Tier 3 (K=8: up to 4 A + 4 B): full heterogeneous pool weighted by verifier + CARE.
    """
    cfg = config or RoutingConfig()
    a_pool = list(family_a_traces[:4])
    b_pool = list(family_b_traces[:4])
    if not a_pool or not b_pool:
        raise ValueError("Both heterogeneous model families must provide at least 1 trace.")

    full_pool = a_pool + b_pool
    canon_all = ensure_canonical_answers(full_pool)
    canon_by_idx = {id(t): can for t, can in zip(full_pool, canon_all)}

    if cfg.mode == "always_k8":
        selected_traces = full_pool
        exit_tier = 3
    else:
        pair = [a_pool[0], b_pool[0]]
        c0, c1 = canon_by_idx[id(pair[0])], canon_by_idx[id(pair[1])]
        both_ok = _is_valid_trace(pair[0], c0) and _is_valid_trace(pair[1], c1)
        agree_t1 = both_ok and (c0 == c1)
        min_score_t1 = min(score_fn(pair[0]), score_fn(pair[1])) if both_ok else 0.0

        if agree_t1 and min_score_t1 >= cfg.tier1_tau:
            selected_traces = pair
            exit_tier = 1
        elif cfg.mode == "2to8":
            selected_traces = full_pool
            exit_tier = 3
        elif cfg.mode == "2to4to8":
            k4_pool = a_pool[:2] + b_pool[:2]
            valid_canons = [canon_by_idx[id(t)] for t in k4_pool if _is_valid_trace(t, canon_by_idx[id(t)])]
            counts = collections.Counter(valid_canons)
            top_ans, top_cnt = counts.most_common(1)[0] if counts else (None, 0)
            if top_ans is not None and top_cnt >= cfg.tier2_min_votes:
                win_scores = [
                    score_fn(t)
                    for t in k4_pool
                    if _is_valid_trace(t, canon_by_idx[id(t)]) and canon_by_idx[id(t)] == top_ans
                ]
                mean_win = sum(win_scores) / max(1, len(win_scores))
            else:
                mean_win = 0.0

            if top_cnt >= cfg.tier2_min_votes and mean_win >= cfg.tier2_tau:
                selected_traces = k4_pool
                exit_tier = 2
            else:
                selected_traces = full_pool
                exit_tier = 3
        else:
            raise ValueError(f"Unsupported routing mode: {cfg.mode}")

    weights = [0.0 if t.get("skip_prm") else float(score_fn(t)) for t in selected_traces]
    care_res, conf = compute_decoupled_confidence(
        selected_traces,
        weights,
        rule=cfg.conf_rule,
        lam=cfg.lam,
    )
    tot_tok = sum(int(t["total_tokens"]) for t in selected_traces)
    ref = selected_traces[0]
    return WoDAGv2Result(
        problem_id=str(ref["problem_id"]),
        question_group_id=str(ref["question_group_id"]),
        selected_answer=care_res["majority_answer"],
        has_answer=care_res["majority_answer"] is not None,
        correct=bool(care_res["majority_correct"]),
        confidence=float(conf),
        exit_tier=exit_tier,
        k_used=len(selected_traces),
        total_tokens=tot_tok,
    )
