"""Prefix-Causal Tiered Router (K=2 -> 4 -> 8) for PACT."""

from __future__ import annotations

import collections
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .support import compute_tpcs_support, ensure_canonical_answers


@dataclass(frozen=True)
class PactRoutingConfig:
    """Locked configuration for PACT Prefix-Causal Tiered Routing.

    `tier1_abort_tau` and `tier2_abort_tau` configure optional Stop-Loss early
    termination: halting further escalation (`exit_state` `"stoploss_t1"` /
    `"stoploss_t2"`) and returning the best TPCS answer from the currently
    generated prefix (`has_answer=True` whenever valid answers exist), which is
    distinct from selective abstention (`has_answer=False`).
    """

    mode: str = "2to4to8"  # 2to4to8 | 2to8 | always_k8
    tier1_tau: float = 0.50
    tier2_tau: float = 0.50
    tier2_min_votes: int = 3
    support_variant: str = "full_tpcs"
    tier1_abort_tau: float | None = None
    tier2_abort_tau: float | None = None
    tier2_accept_tpcs_tau: float | None = None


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
    exit_state: str = "full_t3"


def _is_valid_trace(trace: dict[str, Any], canon: str | None, *, allow_truncated: bool = False) -> bool:
    if allow_truncated:
        return canon is not None
    return (not trace.get("is_length_truncated")) and (canon is not None) and (not trace.get("skip_prm"))


def _select_tiered_traces(
    a_pool: list[dict[str, Any]],
    b_pool: list[dict[str, Any]],
    score_fn: Callable[[dict[str, Any]], float],
    cfg: PactRoutingConfig,
    *,
    use_verifier_gate: bool = True,
) -> tuple[list[dict[str, Any]], int, str]:
    """Select prefix-causal trace subset, exit tier, and tri-state decision under optional verifier gating."""
    if cfg.mode == "always_k8":
        return a_pool + b_pool, 3, "full_t3"

    pair = [a_pool[0], b_pool[0]]
    c0, c1 = ensure_canonical_answers(pair)
    both_ok = _is_valid_trace(pair[0], c0) and _is_valid_trace(pair[1], c1)
    agree_t1 = both_ok and (c0 == c1)
    gate_t1 = True if not use_verifier_gate else (both_ok and min(score_fn(pair[0]), score_fn(pair[1])) >= cfg.tier1_tau)

    if agree_t1 and gate_t1:
        return pair, 1, "accept_t1"
    if use_verifier_gate and cfg.tier1_abort_tau is not None:
        valid_scores_t1 = [float(score_fn(t)) for t, c in zip(pair, (c0, c1)) if _is_valid_trace(t, c)]
        max_v1 = max(valid_scores_t1) if valid_scores_t1 else 0.0
        if max_v1 <= cfg.tier1_abort_tau:
            return pair, 1, "stoploss_t1"
    if cfg.mode == "2to8":
        return a_pool + b_pool, 3, "full_t3"
    if cfg.mode == "2to4to8":
        k4_pool = a_pool[:2] + b_pool[:2]
        k4_canons = ensure_canonical_answers(k4_pool)
        valid_canons = [can for t, can in zip(k4_pool, k4_canons) if _is_valid_trace(t, can)]
        counts = collections.Counter(valid_canons)
        top_ans, top_cnt = counts.most_common(1)[0] if counts else (None, 0)
        if not use_verifier_gate:
            gate_t2 = top_ans is not None and top_cnt >= cfg.tier2_min_votes
        elif top_ans is not None and top_cnt >= cfg.tier2_min_votes:
            win_scores = [
                score_fn(t)
                for t, can in zip(k4_pool, k4_canons)
                if _is_valid_trace(t, can) and can == top_ans
            ]
            gate_t2 = (sum(win_scores) / max(1, len(win_scores))) >= cfg.tier2_tau
        else:
            gate_t2 = False

        if top_cnt >= cfg.tier2_min_votes and gate_t2:
            return k4_pool, 2, "accept_t2"
        if use_verifier_gate and cfg.tier2_accept_tpcs_tau is not None and top_cnt >= 2:
            ws_k4 = [0.0 if t.get("skip_prm") else float(score_fn(t)) for t in k4_pool]
            _, tpcs_k4 = compute_tpcs_support(k4_pool, ws_k4, variant=cfg.support_variant)
            if tpcs_k4 >= cfg.tier2_accept_tpcs_tau:
                return k4_pool, 2, "accept_t2"
        if use_verifier_gate and cfg.tier2_abort_tau is not None:
            valid_scores_t2 = [float(score_fn(t)) for t, can in zip(k4_pool, k4_canons) if _is_valid_trace(t, can)]
            max_v2 = max(valid_scores_t2) if valid_scores_t2 else 0.0
            if max_v2 <= cfg.tier2_abort_tau:
                return k4_pool, 2, "stoploss_t2"
        return a_pool + b_pool, 3, "full_t3"

    raise ValueError(f"Unsupported routing mode: {cfg.mode}")


def _finalize_routing_result(
    selected_traces: list[dict[str, Any]],
    exit_tier: int,
    score_fn: Callable[[dict[str, Any]], float],
    *,
    use_verifier_vote: bool,
    support_variant: str,
    exit_state: str = "full_t3",
) -> PactResult:
    """Aggregate selected traces into a PactResult."""
    if use_verifier_vote:
        weights = [0.0 if t.get("skip_prm") else float(score_fn(t)) for t in selected_traces]
        var = support_variant
    else:
        weights = [1.0] * len(selected_traces)
        var = "filter_only_kvalid" if support_variant == "filter_only_kvalid" else "filter_unweighted_k"

    tpcs_res, conf = compute_tpcs_support(selected_traces, weights, variant=var)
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
        exit_state=exit_state,
    )


def route_prefix_causal(
    family_a_traces: list[dict[str, Any]],
    family_b_traces: list[dict[str, Any]],
    score_fn: Callable[[dict[str, Any]], float],
    config: PactRoutingConfig | None = None,
) -> PactResult:
    """Route a problem across two heterogeneous model families using strict prefix causality (K=2 -> 4 -> 8).

    Tier 1 (K=2: 1 A + 1 B): early-exit if both valid, canonical answers agree, and min verifier score >= tier1_tau
        (or stop-loss early exit `"stoploss_t1"` if tier1_abort_tau is set and max verifier score <= tier1_abort_tau,
        returning the best TPCS answer from the current prefix without escalating).
    Tier 2 (K=4: 2 A + 2 B): early-exit if top canonical answer has >= tier2_min_votes and mean winner score >= tier2_tau
        (or soft TPCS accept if tier2_accept_tpcs_tau is set; or stop-loss `"stoploss_t2"` if max score <= tier2_abort_tau).
    Tier 3 (K=8: up to 4 A + 4 B): full heterogeneous pool aggregated with TPCS support.
    """
    cfg = config or PactRoutingConfig()
    a_pool = list(family_a_traces[:4])
    b_pool = list(family_b_traces[:4])
    if not a_pool or not b_pool:
        raise ValueError("Both heterogeneous model families must provide at least 1 trace.")

    selected_traces, exit_tier, exit_state = _select_tiered_traces(a_pool, b_pool, score_fn, cfg, use_verifier_gate=True)
    return _finalize_routing_result(
        selected_traces, exit_tier, score_fn, use_verifier_vote=True, support_variant=cfg.support_variant, exit_state=exit_state
    )


def route_2x2_ablation(
    family_a_traces: list[dict[str, Any]],
    family_b_traces: list[dict[str, Any]],
    score_fn: Callable[[dict[str, Any]], float],
    *,
    use_verifier_gate: bool,
    use_verifier_vote: bool,
    tier1_tau: float = 0.50,
    tier2_tau: float = 0.50,
    tier2_min_votes: int = 3,
    support_variant: str = "full_tpcs",
) -> PactResult:
    """Controlled 2x2 factorial ablation isolating verifier answer-selection vs verifier early-stop gating."""
    cfg = PactRoutingConfig(
        mode="2to4to8",
        tier1_tau=tier1_tau,
        tier2_tau=tier2_tau,
        tier2_min_votes=tier2_min_votes,
        support_variant=support_variant,
    )
    a_pool = list(family_a_traces[:4])
    b_pool = list(family_b_traces[:4])
    if not a_pool or not b_pool:
        raise ValueError("Both heterogeneous model families must provide at least 1 trace.")

    selected_traces, exit_tier, exit_state = _select_tiered_traces(
        a_pool, b_pool, score_fn, cfg, use_verifier_gate=use_verifier_gate
    )
    return _finalize_routing_result(
        selected_traces,
        exit_tier,
        score_fn,
        use_verifier_vote=use_verifier_vote,
        support_variant=support_variant,
        exit_state=exit_state,
    )


def _logit(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    zc = max(-40.0, min(40.0, float(z)))
    return 1.0 / (1.0 + math.exp(-zc))


class StreamingLogitZAligner:
    """Strictly causal online Logit-Z threshold aligner observing only generated traces.

    Thresholds for problem `t` are adapted solely from valid non-truncated traces
    actually generated in prior problems `0..t-1`, ensuring zero unobserved-trace leakage.
    """

    def __init__(
        self,
        mu_src: float,
        sd_src: float,
        *,
        warmup_traces: int = 40,
        downward_only: bool = False,
    ) -> None:
        self.mu_src = float(mu_src)
        self.sd_src = float(sd_src)
        self.warmup_traces = int(warmup_traces)
        self.downward_only = bool(downward_only)
        self._buf: list[float] = []

    @property
    def n_observed_traces(self) -> int:
        return len(self._buf)

    def map_threshold(self, tau: float) -> float:
        if len(self._buf) < self.warmup_traces:
            return float(tau)
        logits = [_logit(x) for x in self._buf]
        n = len(logits)
        mu_cur = sum(logits) / n
        if self.downward_only and mu_cur >= self.mu_src:
            return float(tau)
        var_cur = sum((x - mu_cur) ** 2 for x in logits) / n
        sd_cur = math.sqrt(max(0.0, var_cur))
        z = mu_cur + (sd_cur / max(1e-6, self.sd_src)) * (_logit(tau) - self.mu_src)
        return max(1e-4, min(1.0 - 1e-4, _sigmoid(z)))

    def adapt_config(self, cfg: PactRoutingConfig) -> PactRoutingConfig:
        return PactRoutingConfig(
            mode=cfg.mode,
            tier1_tau=self.map_threshold(cfg.tier1_tau),
            tier2_tau=self.map_threshold(cfg.tier2_tau),
            tier2_min_votes=cfg.tier2_min_votes,
            support_variant=cfg.support_variant,
            tier1_abort_tau=self.map_threshold(cfg.tier1_abort_tau) if cfg.tier1_abort_tau is not None else None,
            tier2_abort_tau=self.map_threshold(cfg.tier2_abort_tau) if cfg.tier2_abort_tau is not None else None,
            tier2_accept_tpcs_tau=cfg.tier2_accept_tpcs_tau,
        )

    def observe_used_traces(
        self,
        used_traces: list[dict[str, Any]],
        score_fn: Callable[[dict[str, Any]], float],
    ) -> int:
        added = 0
        for t in used_traces:
            if not t.get("skip_prm") and not t.get("is_length_truncated"):
                self._buf.append(float(score_fn(t)))
                added += 1
        return added

    def route_problem(
        self,
        family_a_traces: list[dict[str, Any]],
        family_b_traces: list[dict[str, Any]],
        score_fn: Callable[[dict[str, Any]], float],
        base_cfg: PactRoutingConfig,
    ) -> tuple[PactResult, PactRoutingConfig, list[dict[str, Any]]]:
        dyn_cfg = self.adapt_config(base_cfg)
        res = route_prefix_causal(family_a_traces, family_b_traces, score_fn, dyn_cfg)
        a_pool = list(family_a_traces[:4])
        b_pool = list(family_b_traces[:4])
        if res.exit_tier == 1:
            used = a_pool[:1] + b_pool[:1]
        elif res.exit_tier == 2:
            used = a_pool[:2] + b_pool[:2]
        else:
            used = a_pool + b_pool
        self.observe_used_traces(used, score_fn)
        return res, dyn_cfg, used
