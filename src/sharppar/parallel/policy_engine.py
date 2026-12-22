"""Unified prefix-causal policy decision engine for PACT (P0.2 & P0.4).

Unifies offline replay and online stream execution behind a single pure function
``decide(prefix, policy, config) -> StepDecision``.

Numerical tolerances (``PRUNE_EPS = 1e-11``, ``STABLE_GAP_EPS = 1e-11``, ``DENOM_EPS = 0.0``)
are frozen in one place; note that earlier exploratory prototypes used ``1e-10`` in
``stable.py``—we retain ``1e-11`` uniformly across all policies without backward tweaking.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .certification import _require_finite_real, _require_strict_int
from .math_equivalence import online_prefix_cluster_answers
from .support import (
    _validate_weights,
    aggregate_prefix_clusters_causal,
    ensure_canonical_answers,
)

PRUNE_EPS: float = 1e-11
STABLE_GAP_EPS: float = 1e-11
DENOM_EPS: float = 0.0

FORBIDDEN_ONLINE_FIELDS: frozenset[str] = frozenset(
    {
        "correct",
        "reference_answer",
        "ground_truth",
        "_grade_status_strict",
        "is_correct",
    }
)

VALID_POLICY_NAMES: tuple[str, ...] = (
    "P",
    "S",
    "S_lead_gap_only",
    "S_denom_only",
    "P_no_early_reject",
    "Reject_Only",
    "Exact_Stop",
    "K2_then_Exact_Stop",
    "Full",
)

_TRUNC_FINISH_REASONS: frozenset[str] = frozenset({"length", "reasoning_capped"})


def _is_truncated_row(trace: Mapping[str, Any]) -> bool:
    fr = str(trace.get("finish_reason") or "").strip().lower()
    return bool(trace.get("is_length_truncated") or fr in _TRUNC_FINISH_REASONS)


def sanitize_prefix_traces(traces: Sequence[Mapping[str, Any]], k: int) -> tuple[dict[str, Any], ...]:
    """Slice ``traces[:k]`` and strip all truth/reference/future fields."""
    k_int = _require_strict_int(k, "k", min_value=1)
    if len(traces) < k_int:
        raise ValueError(f"Expected at least {k_int} prefix traces, got {len(traces)}")
    sanitized: list[dict[str, Any]] = []
    for tr in traces[:k_int]:
        if not isinstance(tr, Mapping):
            raise TypeError(f"Trace must be a mapping, got {type(tr).__name__}")
        sanitized.append({key: val for key, val in tr.items() if key not in FORBIDDEN_ONLINE_FIELDS})
    return tuple(sanitized)


@dataclass(frozen=True)
class PrefixState:
    """Strictly causal observed prefix state up to depth ``k`` (no labels, no suffix)."""

    k: int
    horizon: int
    remaining: int
    masses: tuple[tuple[str, float], ...]
    leader: str | None
    w1: float
    runner_up: str | None
    w2: float
    runner_up_earlier: bool
    valid_mask: tuple[bool, ...]
    family_tags: tuple[str, ...]
    k2_both_valid: bool
    k2_same_answer: bool
    k2_distinct_families: bool
    k2_het_agree: bool
    cum_tokens: float
    cum_usd: float | None = None


@dataclass(frozen=True)
class PolicySpec:
    """Immutable specification of a PACT sequential policy."""

    name: str
    checkpoints: tuple[int, ...]
    horizon: int
    het_tier1_agree: bool = True
    shrink_m: float = 1.0

    def __post_init__(self) -> None:
        if self.name not in VALID_POLICY_NAMES:
            raise ValueError(f"Unknown policy name {self.name!r}; expected one of {VALID_POLICY_NAMES}")
        h = _require_strict_int(self.horizon, "horizon", min_value=1)
        m = _require_finite_real(self.shrink_m, "shrink_m")
        if m < 0.0:
            raise ValueError(f"shrink_m must be >= 0.0, got {m}")
        if not self.checkpoints:
            raise ValueError("checkpoints must be non-empty")
        cps = tuple(_require_strict_int(c, "checkpoint", min_value=1) for c in self.checkpoints)
        if any(cps[i] >= cps[i + 1] for i in range(len(cps) - 1)):
            raise ValueError(f"checkpoints must be strictly ascending, got {cps}")
        if cps[-1] != h:
            raise ValueError(f"Last checkpoint {cps[-1]} must equal horizon {h}")
        object.__setattr__(self, "horizon", h)
        object.__setattr__(self, "shrink_m", m)
        object.__setattr__(self, "checkpoints", cps)


@dataclass(frozen=True)
class DecisionConfig:
    """Threshold and numerical tolerance configuration for ``decide()``."""

    tau: float
    prune_eps: float = PRUNE_EPS
    gap_eps: float = STABLE_GAP_EPS
    denom_eps: float = DENOM_EPS

    def __post_init__(self) -> None:
        tau_val = _require_finite_real(self.tau, "tau")
        if tau_val < 0.0:
            raise ValueError(f"tau must be >= 0.0, got {tau_val}")
        pe = _require_finite_real(self.prune_eps, "prune_eps")
        ge = _require_finite_real(self.gap_eps, "gap_eps")
        de = _require_finite_real(self.denom_eps, "denom_eps")
        if pe < 0.0 or ge < 0.0 or de < 0.0:
            raise ValueError("Tolerances prune_eps, gap_eps, denom_eps must be >= 0.0")
        object.__setattr__(self, "tau", tau_val)
        object.__setattr__(self, "prune_eps", pe)
        object.__setattr__(self, "gap_eps", ge)
        object.__setattr__(self, "denom_eps", de)


@dataclass(frozen=True)
class StepDecision:
    """Single-checkpoint decision produced by ``decide(prefix, policy, config)``."""

    action: str  # "accept" | "reject" | "continue"
    canonical_answer: str | None
    exit_reason: str  # "early_accept" | "early_reject" | "terminal_accept" | "terminal_abstain" | "continue"
    k_used: int
    score: float
    cum_tokens: float
    cum_usd: float | None = None


@dataclass(frozen=True)
class TrajectoryOutcome:
    """Complete single-problem execution outcome along a sequence of checkpoints."""

    policy_name: str
    tau: float
    accepted: bool
    canonical_answer: str | None
    exit_reason: str
    k_used: int
    score: float
    cum_tokens: float
    cum_usd: float | None
    decisions: tuple[StepDecision, ...]


def _extract_family_tag(trace: Mapping[str, Any]) -> str:
    """Return actual non-empty family identifier (side/cohort/model) or '' if absent."""
    for key in ("side", "cohort", "model"):
        val = trace.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _cluster_prefix_causal(
    sanitized_traces: Sequence[Mapping[str, Any]],
    *,
    cluster_mode: str,
    angle_mode: str,
) -> list[str | None]:
    if cluster_mode == "v2_online":
        raws: list[str | None] = []
        for tr in sanitized_traces:
            ext = tr.get("extracted_answer")
            if _is_truncated_row(tr) or ext is None or not str(ext).strip():
                raws.append(None)
            else:
                raws.append(str(ext))
        return online_prefix_cluster_answers(raws, angle_mode=angle_mode)
    if cluster_mode == "legacy":
        return ensure_canonical_answers(list(sanitized_traces))
    raise ValueError(f"Unknown cluster_mode {cluster_mode!r}; expected 'v2_online' or 'legacy'")


def build_prefix_state(
    prefix_traces: Sequence[Mapping[str, Any]],
    prefix_weights: Sequence[float],
    *,
    horizon: int,
    k: int | None = None,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
) -> PrefixState:
    """Construct a causal ``PrefixState`` strictly from ``prefix_traces[:k]`` and ``prefix_weights[:k]``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    eff_k = len(prefix_traces) if k is None else _require_strict_int(k, "k", min_value=1)
    if eff_k > h:
        raise ValueError(f"Prefix depth k={eff_k} exceeds horizon={h}")
    if len(prefix_weights) < eff_k:
        raise ValueError(f"Expected at least {eff_k} weights, got {len(prefix_weights)}")

    sanitized = sanitize_prefix_traces(prefix_traces, eff_k)
    raw_ws = _validate_weights(list(prefix_weights[:eff_k]), eff_k)
    eff_ws = [
        0.0 if (tr.get("skip_prm") or _is_truncated_row(tr)) else w
        for tr, w in zip(sanitized, raw_ws, strict=True)
    ]

    canons = _cluster_prefix_causal(sanitized, cluster_mode=cluster_mode, angle_mode=angle_mode)
    agg = aggregate_prefix_clusters_causal(sanitized, canons, eff_ws, denom=eff_k)
    valid_mask: tuple[bool, ...] = agg["valid_mask"]
    fam_tags = tuple(_extract_family_tag(tr) for tr in sanitized)
    k2_both_valid = bool(eff_k >= 2 and valid_mask[0] and valid_mask[1])
    k2_same_answer = bool(k2_both_valid and canons[0] == canons[1])
    k2_distinct_families = bool(
        eff_k >= 2 and fam_tags[0] != "" and fam_tags[1] != "" and fam_tags[0] != fam_tags[1]
    )
    k2_het_agree = bool(k2_both_valid and k2_same_answer and k2_distinct_families)

    cum_tokens = 0.0
    for tr in sanitized:
        tok_raw = tr.get("total_tokens", 0)
        if tok_raw is None:
            continue
        if isinstance(tok_raw, (bool, np.bool_)) or not isinstance(tok_raw, numbers.Real):
            raise TypeError(f"total_tokens must be numeric, got {type(tok_raw).__name__}")
        tok_val = float(tok_raw)
        if not math.isfinite(tok_val) or tok_val < 0.0:
            raise ValueError(f"total_tokens must be finite and >= 0, got {tok_raw!r}")
        cum_tokens += tok_val

    cum_usd: float | None = None
    if trace_cost_fn is not None:
        total_usd = 0.0
        for tr in sanitized:
            c_val = _require_finite_real(trace_cost_fn(tr), "trace_cost_fn(tr)")
            if c_val < 0.0:
                raise ValueError(f"Trace USD cost must be >= 0.0, got {c_val}")
            total_usd += c_val
        cum_usd = total_usd

    masses_items = tuple((str(cand), float(mass)) for cand, mass in agg["masses"].items())
    return PrefixState(
        k=eff_k,
        horizon=h,
        remaining=h - eff_k,
        masses=masses_items,
        leader=agg["leader"],
        w1=float(agg["w1"]),
        runner_up=agg["runner_up"],
        w2=float(agg["w2"]),
        runner_up_earlier=bool(agg["runner_up_earlier"]),
        valid_mask=valid_mask,
        family_tags=fam_tags,
        k2_both_valid=k2_both_valid,
        k2_same_answer=k2_same_answer,
        k2_distinct_families=k2_distinct_families,
        k2_het_agree=k2_het_agree,
        cum_tokens=cum_tokens,
        cum_usd=cum_usd,
    )


def _is_winner_locked(prefix: PrefixState, *, prune_eps: float) -> bool:
    """Return True iff the current prefix leader is guaranteed to win at horizon H.

    Preserves exact first-appearance tie-breaking under worst-case bounded suffix
    weights in ``[0, 1]`` for existing or unseen candidates, with float guard ``prune_eps``.
    """
    if prefix.leader is None or not prefix.masses:
        return False
    rem = float(prefix.remaining)
    if rem <= 0.0:
        return True
    # Brand-new unseen candidate starts at 0 and appears strictly after leader.
    if prefix.w1 < rem:
        return False

    leader_idx = next(idx for idx, (cand, _) in enumerate(prefix.masses) if cand == prefix.leader)
    for idx, (cand, w_op) in enumerate(prefix.masses):
        if cand == prefix.leader:
            continue
        op_max = float(w_op) + rem
        if idx < leader_idx:
            # Earlier candidate wins ties; reject lock unless strictly below w1 - prune_eps.
            if op_max >= prefix.w1 - prune_eps:
                return False
        else:
            # Later candidate loses exact ties, but guard float accumulation within prune_eps.
            if op_max > prefix.w1 - prune_eps:
                return False
    return True


def decide(prefix: PrefixState, policy: PolicySpec, config: DecisionConfig) -> StepDecision:
    """Pure unified sequential decision function shared by offline replay and online execution."""
    if prefix.horizon != policy.horizon:
        raise ValueError(f"PrefixState horizon={prefix.horizon} != PolicySpec horizon={policy.horizon}")

    h_denom = float(policy.horizon) + float(policy.shrink_m)
    k_denom = float(prefix.k) + float(policy.shrink_m)
    s_terminal = float(prefix.w1) / h_denom
    s_k = float(prefix.w1) / k_denom
    s_k_plus1 = float(prefix.w1) / (k_denom + 1.0)
    s_ub = (float(prefix.w1) + float(prefix.remaining)) / h_denom
    tau = float(config.tau)

    # Terminal checkpoint decision (uniform across all policies).
    if prefix.k == policy.horizon:
        if prefix.leader is not None and s_terminal >= tau:
            return StepDecision(
                action="accept",
                canonical_answer=prefix.leader,
                exit_reason="terminal_accept",
                k_used=prefix.k,
                score=s_terminal,
                cum_tokens=prefix.cum_tokens,
                cum_usd=prefix.cum_usd,
            )
        return StepDecision(
            action="reject",
            canonical_answer=None,
            exit_reason="terminal_abstain",
            k_used=prefix.k,
            score=s_terminal,
            cum_tokens=prefix.cum_tokens,
            cum_usd=prefix.cum_usd,
        )

    has_leader = prefix.leader is not None
    k2_ok = prefix.k2_het_agree if (prefix.k == 2 and policy.het_tier1_agree) else has_leader
    can_prune = s_ub < (tau - float(config.prune_eps))
    lead_gap_ok = (prefix.w1 - prefix.w2) > (1.0 + float(config.gap_eps))
    denom_s_ok = s_k_plus1 >= (tau + float(config.denom_eps))

    name = policy.name
    if name == "Full":
        return StepDecision("continue", None, "continue", prefix.k, s_terminal, prefix.cum_tokens, prefix.cum_usd)

    if name == "Reject_Only":
        if can_prune:
            return StepDecision("reject", None, "early_reject", prefix.k, s_ub, prefix.cum_tokens, prefix.cum_usd)
        return StepDecision("continue", None, "continue", prefix.k, s_terminal, prefix.cum_tokens, prefix.cum_usd)

    if name == "P":
        if k2_ok and s_k >= tau:
            return StepDecision("accept", prefix.leader, "early_accept", prefix.k, s_k, prefix.cum_tokens, prefix.cum_usd)
        if can_prune:
            return StepDecision("reject", None, "early_reject", prefix.k, s_ub, prefix.cum_tokens, prefix.cum_usd)
        return StepDecision("continue", None, "continue", prefix.k, s_k, prefix.cum_tokens, prefix.cum_usd)

    if name == "P_no_early_reject":
        if k2_ok and s_k >= tau:
            return StepDecision("accept", prefix.leader, "early_accept", prefix.k, s_k, prefix.cum_tokens, prefix.cum_usd)
        return StepDecision("continue", None, "continue", prefix.k, s_k, prefix.cum_tokens, prefix.cum_usd)

    if name == "S":
        if k2_ok and lead_gap_ok and denom_s_ok:
            return StepDecision("accept", prefix.leader, "early_accept", prefix.k, s_k_plus1, prefix.cum_tokens, prefix.cum_usd)
        if can_prune:
            return StepDecision("reject", None, "early_reject", prefix.k, s_ub, prefix.cum_tokens, prefix.cum_usd)
        return StepDecision("continue", None, "continue", prefix.k, s_k_plus1, prefix.cum_tokens, prefix.cum_usd)

    if name == "S_lead_gap_only":
        if k2_ok and lead_gap_ok and s_k >= tau:
            return StepDecision("accept", prefix.leader, "early_accept", prefix.k, s_k, prefix.cum_tokens, prefix.cum_usd)
        if can_prune:
            return StepDecision("reject", None, "early_reject", prefix.k, s_ub, prefix.cum_tokens, prefix.cum_usd)
        return StepDecision("continue", None, "continue", prefix.k, s_k, prefix.cum_tokens, prefix.cum_usd)

    if name == "S_denom_only":
        if k2_ok and denom_s_ok:
            return StepDecision("accept", prefix.leader, "early_accept", prefix.k, s_k_plus1, prefix.cum_tokens, prefix.cum_usd)
        if can_prune:
            return StepDecision("reject", None, "early_reject", prefix.k, s_ub, prefix.cum_tokens, prefix.cum_usd)
        return StepDecision("continue", None, "continue", prefix.k, s_k_plus1, prefix.cum_tokens, prefix.cum_usd)

    if name == "K2_then_Exact_Stop" and prefix.k == 2 and k2_ok and s_k >= tau:
        return StepDecision("accept", prefix.leader, "early_accept", prefix.k, s_k, prefix.cum_tokens, prefix.cum_usd)

    # Exact_Stop (and K2_then_Exact_Stop fallback when K2 early accept did not fire).
    if can_prune:
        return StepDecision("reject", None, "early_reject", prefix.k, s_ub, prefix.cum_tokens, prefix.cum_usd)
    if _is_winner_locked(prefix, prune_eps=float(config.prune_eps)) and s_terminal >= tau:
        return StepDecision("accept", prefix.leader, "early_accept", prefix.k, s_terminal, prefix.cum_tokens, prefix.cum_usd)
    return StepDecision("continue", None, "continue", prefix.k, s_terminal, prefix.cum_tokens, prefix.cum_usd)


def replay_path_offline(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    policy: PolicySpec,
    config: DecisionConfig,
    *,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
) -> TrajectoryOutcome:
    """Replay a complete path offline by evaluating ``decide()`` causally at each checkpoint."""
    if len(traces) < policy.horizon or len(weights) < policy.horizon:
        raise ValueError(f"Path shorter than horizon={policy.horizon}")

    decisions: list[StepDecision] = []
    for k in policy.checkpoints:
        prefix = build_prefix_state(
            traces[:k],
            weights[:k],
            horizon=policy.horizon,
            k=k,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            trace_cost_fn=trace_cost_fn,
        )
        step_dec = decide(prefix, policy, config)
        decisions.append(step_dec)
        if step_dec.action != "continue":
            return TrajectoryOutcome(
                policy_name=policy.name,
                tau=config.tau,
                accepted=(step_dec.action == "accept"),
                canonical_answer=step_dec.canonical_answer,
                exit_reason=step_dec.exit_reason,
                k_used=step_dec.k_used,
                score=step_dec.score,
                cum_tokens=step_dec.cum_tokens,
                cum_usd=step_dec.cum_usd,
                decisions=tuple(decisions),
            )
    raise AssertionError(f"Policy {policy.name} did not terminate at horizon={policy.horizon}")


def simulate_stream_online(
    trace_stream: Iterable[Mapping[str, Any]],
    weight_fn: Callable[[Mapping[str, Any]], float],
    policy: PolicySpec,
    config: DecisionConfig,
    *,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
) -> TrajectoryOutcome:
    """Execute online streaming decisions without inspecting unrevealed suffix items."""
    iterator = iter(trace_stream)
    observed_traces: list[dict[str, Any]] = []
    observed_weights: list[float] = []
    decisions: list[StepDecision] = []

    for k in policy.checkpoints:
        while len(observed_traces) < k:
            try:
                raw_tr = next(iterator)
            except StopIteration as exc:
                raise ValueError(f"Stream ended at {len(observed_traces)} traces before checkpoint k={k}") from exc
            clean_tr = {key: val for key, val in raw_tr.items() if key not in FORBIDDEN_ONLINE_FIELDS}
            w = 0.0 if (clean_tr.get("skip_prm") or _is_truncated_row(clean_tr)) else float(weight_fn(clean_tr))
            observed_traces.append(clean_tr)
            observed_weights.append(w)

        prefix = build_prefix_state(
            observed_traces,
            observed_weights,
            horizon=policy.horizon,
            k=k,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            trace_cost_fn=trace_cost_fn,
        )
        step_dec = decide(prefix, policy, config)
        decisions.append(step_dec)
        if step_dec.action != "continue":
            return TrajectoryOutcome(
                policy_name=policy.name,
                tau=config.tau,
                accepted=(step_dec.action == "accept"),
                canonical_answer=step_dec.canonical_answer,
                exit_reason=step_dec.exit_reason,
                k_used=step_dec.k_used,
                score=step_dec.score,
                cum_tokens=step_dec.cum_tokens,
                cum_usd=step_dec.cum_usd,
                decisions=tuple(decisions),
            )
    raise AssertionError(f"Policy {policy.name} did not terminate at horizon={policy.horizon}")
