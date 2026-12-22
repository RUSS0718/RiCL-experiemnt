"""Max safe parallelism theory, exact non-enumerative b*(h_k), causal replay, oracle/DP verification, and T4 analysis (WP19 P2).

Implements:
  - Formal unified certified executor ``T_D`` (``evaluate_certified_depth_decision``).
  - Exact closed-form non-enumerative ``b*(h_k)`` and tightness witnesses
    (``compute_max_safe_batch_from_state``, ``compute_max_safe_batch_size``).
  - Strictly causal online safe-parallel path/grid simulators and fixed batch schedule
    replays (``simulate_serial_certified_path``, ``simulate_safe_parallel_path``,
    ``simulate_fixed_batch_schedule_path``, ``enumerate_fixed_batch_schedules``).
  - Exhaustive discrete suffix oracle, exact backward-induction DP verification for minimum
    sync rounds, and wall-clock latency separation counterexample.
  - Theorem ``T4`` interval attainability witnesses/unattainability proofs and exact
    three-way nonnegative additive slack decomposition (``analyze_t4_attainability_and_slack``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .baselines_p1 import _prefix_canons, _SubmissionGrader
from .certification import _require_finite_real, _require_strict_int
from .policy_engine import (
    PRUNE_EPS,
    STABLE_GAP_EPS,
    DecisionConfig,
    PolicySpec,
    PrefixState,
    build_prefix_state,
    decide,
    replay_path_offline,
    sanitize_prefix_traces,
)
from .stopping_theory import (
    _make_trace,
    _validate_checkpoints,
    certify_prefix_stopping,
    compute_lossless_saving_bounds,
)


def _validate_checkable_depths(
    checkable_depths: Sequence[int],
    parent_checkpoints: Sequence[int],
    horizon: int,
) -> tuple[int, ...]:
    """Validate strictly ascending ``checkable_depths`` in ``1..horizon`` ending at ``horizon`` containing ``C``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    p_cps = _validate_checkpoints(parent_checkpoints, h)
    d_cps = _validate_checkpoints(checkable_depths, h)
    if not set(p_cps).issubset(set(d_cps)):
        raise ValueError(
            f"parent_checkpoints {p_cps} must be a subset of checkable_depths {d_cps}"
        )
    return d_cps


def _effective_config(config: DecisionConfig, *, exact_tie_aware: bool) -> DecisionConfig:
    if exact_tie_aware and (config.prune_eps != 0.0 or config.gap_eps != 0.0 or config.denom_eps != 0.0):
        return DecisionConfig(tau=float(config.tau), prune_eps=0.0, gap_eps=0.0, denom_eps=0.0)
    return config


def _default_trace_latency_s(trace: Mapping[str, Any]) -> float:
    raw = trace.get("latency_s")
    if raw is None:
        return 0.0
    val = _require_finite_real(raw, "trace['latency_s']")
    if val < 0.0:
        raise ValueError(f"trace['latency_s'] must be >= 0.0, got {val}")
    return val


def evaluate_certified_depth_decision(
    state: PrefixState | None,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    exact_tie_aware: bool = False,
) -> dict[str, Any]:
    """Evaluate unified certified executor ``T_D`` at depth ``state.k``.

    Rules:
      - If ``state is None`` or ``state.k == 0``: returns ``action='continue'``.
      - If ``state.k == H`` or ``state.k in C``: calls ``decide(state, parent_policy, eff_cfg)``.
      - Else if ``state.k in D``: calls ``certify_prefix_stopping(...)``.
      - Else: returns ``action='continue'``.
    """
    h = _require_strict_int(parent_policy.horizon, "parent_policy.horizon", min_value=1)
    p_cps = _validate_checkpoints(parent_policy.checkpoints, h)
    d_cps = _validate_checkable_depths(checkable_depths, p_cps, h)

    if state is None or state.k == 0:
        return {
            "action": "continue",
            "canonical_answer": None,
            "can_accept": False,
            "can_reject": False,
            "exit_reason": "continue",
            "decision_source": "k0_empty",
            "k": 0,
            "horizon": h,
            "score": 0.0,
            "cum_tokens": 0.0,
            "cum_usd": None,
            "accept_branch": None,
        }

    if state.horizon != h:
        raise ValueError(f"PrefixState horizon={state.horizon} != policy horizon={h}")
    k = _require_strict_int(state.k, "state.k", min_value=1)
    if k > h:
        raise ValueError(f"state.k={k} exceeds horizon={h}")

    eff_cfg = _effective_config(config, exact_tie_aware=exact_tie_aware)
    if k == h or k in p_cps:
        step = decide(state, parent_policy, eff_cfg)
        return {
            "action": step.action,
            "canonical_answer": step.canonical_answer,
            "can_accept": step.action == "accept",
            "can_reject": step.action == "reject",
            "exit_reason": step.exit_reason,
            "decision_source": "terminal" if k == h else "parent_checkpoint",
            "k": k,
            "horizon": h,
            "score": float(step.score),
            "cum_tokens": float(step.cum_tokens),
            "cum_usd": step.cum_usd,
            "accept_branch": ("terminal" if (k == h and step.action == "accept") else None),
        }

    if k in d_cps:
        cert = certify_prefix_stopping(state, parent_policy, eff_cfg, exact_tie_aware=exact_tie_aware)
        can_acc = bool(cert["can_accept"])
        can_rej = bool(cert["can_reject"])
        score = float(state.w1) / (float(h) + float(parent_policy.shrink_m))
        if can_rej:
            score = (float(state.w1) + float(h - k)) / (float(h) + float(parent_policy.shrink_m))
        return {
            "action": str(cert["action"]),
            "canonical_answer": cert["canonical_answer"],
            "can_accept": can_acc,
            "can_reject": can_rej,
            "exit_reason": "early_accept" if can_acc else ("early_reject" if can_rej else "continue"),
            "decision_source": "prefix_certificate",
            "k": k,
            "horizon": h,
            "score": float(score),
            "cum_tokens": float(state.cum_tokens),
            "cum_usd": state.cum_usd,
            "accept_branch": cert.get("accept_branch"),
        }

    return {
        "action": "continue",
        "canonical_answer": None,
        "can_accept": False,
        "can_reject": False,
        "exit_reason": "continue",
        "decision_source": "unchecked_depth",
        "k": k,
        "horizon": h,
        "score": float(state.w1) / (float(h) + float(parent_policy.shrink_m)),
        "cum_tokens": float(state.cum_tokens),
        "cum_usd": state.cum_usd,
        "accept_branch": None,
    }


def _synthesize_extremal_reject_state(prefix: PrefixState | None, *, horizon: int, target_t: int) -> PrefixState:
    """Virtual state at depth ``target_t`` from appending ``[(None, 0.0)] * (target_t - k)``."""
    k = 0 if prefix is None else int(prefix.k)
    s = target_t - k
    if s < 1:
        raise ValueError(f"target_t={target_t} must exceed k={k}")
    if prefix is None:
        return PrefixState(
            k=target_t,
            horizon=horizon,
            remaining=horizon - target_t,
            masses=(),
            leader=None,
            w1=0.0,
            runner_up=None,
            w2=0.0,
            runner_up_earlier=False,
            valid_mask=(False,) * s,
            family_tags=("A",) * s,
            k2_both_valid=False,
            k2_same_answer=False,
            k2_distinct_families=False,
            k2_het_agree=False,
            cum_tokens=0.0,
            cum_usd=None,
        )

    valid_mask = prefix.valid_mask + (False,) * s
    family_tags = prefix.family_tags + ("A",) * s
    if k >= 2:
        k2_bv = prefix.k2_both_valid
        k2_sa = prefix.k2_same_answer
        k2_df = prefix.k2_distinct_families
        k2_ha = prefix.k2_het_agree
    else:
        # At k == 1, appended slot 2 is invalid (None, 0.0).
        k2_bv = False
        k2_sa = False
        k2_df = bool(len(family_tags) >= 2 and family_tags[0] != "" and family_tags[1] != "" and family_tags[0] != family_tags[1])
        k2_ha = False

    return PrefixState(
        k=target_t,
        horizon=horizon,
        remaining=horizon - target_t,
        masses=prefix.masses,
        leader=prefix.leader,
        w1=float(prefix.w1),
        runner_up=prefix.runner_up,
        w2=float(prefix.w2),
        runner_up_earlier=prefix.runner_up_earlier,
        valid_mask=valid_mask,
        family_tags=family_tags,
        k2_both_valid=k2_bv,
        k2_same_answer=k2_sa,
        k2_distinct_families=k2_df,
        k2_het_agree=k2_ha,
        cum_tokens=float(prefix.cum_tokens),
        cum_usd=prefix.cum_usd,
    )


def _fresh_unseen_label(prefix: PrefixState | None, base: str = "__UNSEEN_OPT__") -> str:
    if prefix is None or not prefix.masses:
        return base
    seen = {c for c, _ in prefix.masses}
    cand = base
    while cand in seen:
        cand += "_X"
    return cand


def _synthesize_extremal_accept_state(
    prefix: PrefixState | None,
    *,
    horizon: int,
    target_t: int,
    slot2_distinct_family: bool,
) -> tuple[PrefixState, str, tuple[str, ...]]:
    """Virtual state at depth ``target_t`` from appending ``[(c*, 1.0)] * (target_t - k)``."""
    k = 0 if prefix is None else int(prefix.k)
    s = target_t - k
    if s < 1:
        raise ValueError(f"target_t={target_t} must exceed k={k}")

    if prefix is not None and prefix.leader is not None:
        c_star = prefix.leader
        new_masses = tuple(
            (cand, float(mass) + float(s)) if cand == c_star else (cand, float(mass))
            for cand, mass in prefix.masses
        )
        new_w1 = float(prefix.w1) + float(s)
        runner_up = prefix.runner_up
        w2 = float(prefix.w2)
        runner_up_earlier = prefix.runner_up_earlier
    else:
        c_star = _fresh_unseen_label(prefix)
        new_masses = ((c_star, float(s)),)
        new_w1 = float(s)
        runner_up = None
        w2 = 0.0
        runner_up_earlier = False

    if k == 0:
        if target_t == 1:
            appended_sides = ("A",)
            valid_mask = (True,)
            family_tags = ("A",)
            k2_bv = False
            k2_sa = False
            k2_df = False
            k2_ha = False
        else:
            f0 = "A"
            f1 = "B" if slot2_distinct_family else "A"
            appended_sides = (f0, f1) + ("A",) * (s - 2)
            valid_mask = (True,) * target_t
            family_tags = appended_sides
            k2_bv = True
            k2_sa = True
            k2_df = bool(slot2_distinct_family)
            k2_ha = bool(slot2_distinct_family)
    elif k == 1:
        assert prefix is not None
        f0 = prefix.family_tags[0] if prefix.family_tags else "A"
        can_distinct = bool(slot2_distinct_family and (not prefix.family_tags or f0 != ""))
        f1 = ("B" if f0 != "B" else "A") if can_distinct else (f0 if f0 else "A")
        tail_side = f0 if f0 else "A"
        appended_sides = (f1,) + (tail_side,) * (s - 1)
        valid_mask = prefix.valid_mask + (True,) * s
        family_tags = prefix.family_tags + appended_sides
        k2_bv = bool(prefix.valid_mask[0])
        k2_sa = k2_bv
        k2_df = can_distinct
        k2_ha = bool(k2_bv and k2_df)
    else:
        assert prefix is not None
        tail_side = prefix.family_tags[0] if (prefix.family_tags and prefix.family_tags[0]) else "A"
        appended_sides = (tail_side,) * s
        valid_mask = prefix.valid_mask + (True,) * s
        family_tags = prefix.family_tags + appended_sides
        k2_bv = prefix.k2_both_valid
        k2_sa = prefix.k2_same_answer
        k2_df = prefix.k2_distinct_families
        k2_ha = prefix.k2_het_agree

    state_acc = PrefixState(
        k=target_t,
        horizon=horizon,
        remaining=horizon - target_t,
        masses=new_masses,
        leader=c_star,
        w1=new_w1,
        runner_up=runner_up,
        w2=w2,
        runner_up_earlier=runner_up_earlier,
        valid_mask=valid_mask,
        family_tags=family_tags,
        k2_both_valid=k2_bv,
        k2_same_answer=k2_sa,
        k2_distinct_families=k2_df,
        k2_het_agree=k2_ha,
        cum_tokens=0.0 if prefix is None else float(prefix.cum_tokens),
        cum_usd=None if prefix is None else prefix.cum_usd,
    )
    return state_acc, c_star, appended_sides


def _build_tightness_witness(
    *,
    side_kind: str,
    stop_depth: int,
    stop_action: str,
    c_star: str,
    appended_sides: tuple[str, ...],
    s: int,
    raw_accept_answer: str | None = None,
) -> dict[str, Any]:
    if side_kind == "reject":
        items = [(None, 0.0, "A") for _ in range(s)]
        traces = [_make_trace(None, side="A") for _ in range(s)]
        weights = [0.0] * s
    else:
        ans_raw = raw_accept_answer if raw_accept_answer is not None else c_star
        items = [(ans_raw, 1.0, sd) for sd in appended_sides]
        traces = [_make_trace(ans_raw, side=sd) for sd in appended_sides]
        weights = [1.0] * s
    return {
        "side": side_kind,
        "stop_depth": int(stop_depth),
        "stop_action": stop_action,
        "overshoot_if_b_plus_1": 1,
        "items": items,
        "traces": traces,
        "weights": weights,
    }


def compute_max_safe_batch_from_state(
    prefix: PrefixState | None,
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    slot2_distinct_family: bool = True,
    exact_tie_aware: bool = False,
    include_witness: bool = True,
    raw_accept_answer: str | None = None,
) -> dict[str, Any]:
    """Compute exact non-enumerative ``b*(h_k)`` and tightness witness from a causal ``PrefixState``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    if parent_policy.horizon != h:
        raise ValueError(f"parent_policy.horizon={parent_policy.horizon} != horizon={h}")
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)

    k = 0 if prefix is None else _require_strict_int(prefix.k, "prefix.k", min_value=1)
    if prefix is not None and prefix.horizon != h:
        raise ValueError(f"prefix.horizon={prefix.horizon} != horizon={h}")
    if k >= h:
        raise ValueError(f"Prefix depth k={k} must be < horizon={h}")

    if prefix is not None and k in d_cps:
        cur_dec = evaluate_certified_depth_decision(
            prefix, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
        )
        if cur_dec["action"] != "continue":
            return {
                "k": k,
                "horizon": h,
                "t_min": k,
                "b_star": 0,
                "max_batch_size": b_cap,
                "unclipped_safe_batch": 0,
                "binding_reason": "already_stopped",
                "r_rej_stop_depth": k if cur_dec["action"] == "reject" else None,
                "r_acc_stop_depth": k if cur_dec["action"] == "accept" else None,
                "tightness_witness": None,
            }

    t_min = h
    r_rej_depth: int | None = None
    r_acc_depth: int | None = None
    first_reason = "horizon"
    witness_spec: tuple[str, str, str, tuple[str, ...], int] | None = None

    for t in d_cps:
        if t <= k:
            continue
        if t == h:
            t_min = h
            first_reason = "horizon"
            break

        s = t - k
        st_rej = _synthesize_extremal_reject_state(prefix, horizon=h, target_t=t)
        dec_rej = evaluate_certified_depth_decision(
            st_rej, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
        )
        rej_stops = dec_rej["action"] != "continue"

        st_acc, c_star, app_sides = _synthesize_extremal_accept_state(
            prefix, horizon=h, target_t=t, slot2_distinct_family=bool(slot2_distinct_family)
        )
        dec_acc = evaluate_certified_depth_decision(
            st_acc, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
        )
        acc_stops = dec_acc["action"] != "continue"

        if rej_stops or acc_stops:
            t_min = int(t)
            if rej_stops:
                r_rej_depth = int(t)
            if acc_stops:
                r_acc_depth = int(t)

            if rej_stops and dec_rej["action"] == "reject":
                first_reason = "reachable_reject"
                witness_spec = ("reject", "reject", c_star, app_sides, s)
            elif acc_stops:
                first_reason = "reachable_accept" if dec_acc["action"] == "accept" else "reachable_reject"
                side_lbl = "accept" if dec_acc["action"] == "accept" else "reject"
                witness_spec = (side_lbl, str(dec_acc["action"]), c_star, app_sides, s)
            else:
                # Subtle case: k < d_first and [(None, 0.0)] * s triggers accept at t (e.g. P at t=2).
                first_reason = "reachable_accept"
                witness_spec = ("reject_null_accepts", str(dec_rej["action"]), c_star, ("A",) * s, s)
            break

    unclipped = int(t_min - k)
    b_star = min(b_cap, unclipped)
    binding_reason = "batch_cap" if b_cap < unclipped else first_reason

    witness: dict[str, Any] | None = None
    if include_witness and unclipped < b_cap and t_min < h and witness_spec is not None:
        side_kind, stop_act, c_star, app_sides, s_len = witness_spec
        witness = _build_tightness_witness(
            side_kind="reject" if side_kind == "reject" else ("accept" if side_kind == "accept" else "reject"),
            stop_depth=t_min,
            stop_action=stop_act,
            c_star=c_star,
            appended_sides=app_sides,
            s=s_len,
            raw_accept_answer=raw_accept_answer if side_kind == "accept" else None,
        )

    return {
        "k": k,
        "horizon": h,
        "t_min": int(t_min),
        "b_star": int(b_star),
        "max_batch_size": b_cap,
        "unclipped_safe_batch": unclipped,
        "binding_reason": binding_reason,
        "r_rej_stop_depth": r_rej_depth,
        "r_acc_stop_depth": r_acc_depth,
        "tightness_witness": witness,
    }


def compute_max_safe_batch_size(
    prefix_traces: Sequence[Mapping[str, Any]],
    prefix_weights: Sequence[float],
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    slot2_distinct_family: bool = True,
    exact_tie_aware: bool = False,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    include_witness: bool = True,
) -> dict[str, Any]:
    """Causal wrapper computing ``b*(h_k)`` directly from ``prefix_traces`` and ``prefix_weights``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    k = len(prefix_traces)
    if k >= h:
        raise ValueError(f"Prefix depth k={k} must be < horizon={h}")
    if len(prefix_weights) < k:
        raise ValueError(f"Expected at least {k} prefix_weights, got {len(prefix_weights)}")

    raw_accept_answer: str | None = None
    if k == 0:
        state = None
    else:
        sanitized = sanitize_prefix_traces(prefix_traces, k)
        state = build_prefix_state(
            sanitized,
            prefix_weights[:k],
            horizon=h,
            k=k,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            trace_cost_fn=trace_cost_fn,
        )
        if state.leader is not None:
            canons = _prefix_canons(sanitized, cluster_mode=cluster_mode, angle_mode=angle_mode)
            for tr, can, is_v in zip(sanitized, canons, state.valid_mask, strict=True):
                if is_v and can == state.leader:
                    raw_ext = tr.get("extracted_answer")
                    if raw_ext is not None and str(raw_ext).strip():
                        raw_accept_answer = str(raw_ext)
                        break

    return compute_max_safe_batch_from_state(
        state,
        h,
        parent_policy,
        config,
        checkable_depths=checkable_depths,
        max_batch_size=max_batch_size,
        slot2_distinct_family=slot2_distinct_family,
        exact_tie_aware=exact_tie_aware,
        include_witness=include_witness,
        raw_accept_answer=raw_accept_answer,
    )


def _get_prefix_state_at_k(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    k: int,
    horizon: int,
    *,
    cluster_mode: str,
    angle_mode: str,
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None,
    precomputed_states: Mapping[int, PrefixState] | None,
) -> PrefixState:
    if precomputed_states is not None:
        return precomputed_states[k]
    sanitized = sanitize_prefix_traces(traces, k)
    return build_prefix_state(
        sanitized,
        weights[:k],
        horizon=horizon,
        k=k,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
        trace_cost_fn=trace_cost_fn,
    )


def simulate_serial_certified_path(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    exact_tie_aware: bool = False,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    trace_latency_fn: Callable[[Mapping[str, Any]], float] | None = None,
    precomputed_states: Mapping[int, PrefixState] | None = None,
) -> dict[str, Any]:
    """Execute unified certified executor ``T_D`` sequentially over ``checkable_depths``."""
    h = int(parent_policy.horizon)
    if len(traces) < h or len(weights) < h:
        raise ValueError(f"Path length ({len(traces)}, {len(weights)}) < horizon={h}")
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    lat_fn = trace_latency_fn if trace_latency_fn is not None else _default_trace_latency_s

    prev_k = 0
    batch_sizes: list[int] = []
    batch_wait_s = 0.0
    for d in d_cps:
        batch_traces = traces[prev_k:d]
        batch_sizes.append(d - prev_k)
        batch_wait_s += max(float(lat_fn(tr)) for tr in batch_traces)
        st = _get_prefix_state_at_k(
            traces,
            weights,
            d,
            h,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            trace_cost_fn=trace_cost_fn,
            precomputed_states=precomputed_states,
        )
        dec = evaluate_certified_depth_decision(
            st,
            parent_policy,
            config,
            checkable_depths=d_cps,
            exact_tie_aware=exact_tie_aware,
        )
        if dec["action"] != "continue":
            return {
                "accepted": dec["action"] == "accept",
                "canonical_answer": dec["canonical_answer"],
                "exit_reason": dec["exit_reason"],
                "decision_source": dec["decision_source"],
                "k_used": int(d),
                "calls_dispatched": int(d),
                "extra_calls": 0,
                "n_rounds": len(batch_sizes),
                "batch_sizes": tuple(batch_sizes),
                "cum_tokens": float(st.cum_tokens),
                "cum_usd": st.cum_usd,
                "batch_wait_s": float(batch_wait_s),
                "score": float(dec["score"]),
            }
        prev_k = d
    raise AssertionError(f"Executor T_D did not terminate at horizon={h}")


def simulate_safe_parallel_path(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    exact_tie_aware: bool = False,
    slot2_distinct_family: bool | None = None,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    trace_latency_fn: Callable[[Mapping[str, Any]], float] | None = None,
    precomputed_states: Mapping[int, PrefixState] | None = None,
    verify_against_serial: bool = True,
) -> dict[str, Any]:
    """Execute strictly causal adaptive batching ``b*(h_k)`` along a single problem path."""
    h = int(parent_policy.horizon)
    if len(traces) < h or len(weights) < h:
        raise ValueError(f"Path length ({len(traces)}, {len(weights)}) < horizon={h}")
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    d_set = set(d_cps)
    lat_fn = trace_latency_fn if trace_latency_fn is not None else _default_trace_latency_s
    s2_distinct = bool(parent_policy.het_tier1_agree) if slot2_distinct_family is None else bool(slot2_distinct_family)

    k = 0
    prefix_state: PrefixState | None = None
    observed_traces: list[dict[str, Any]] = []
    observed_weights: list[float] = []
    batch_sizes: list[int] = []
    batch_wait_s = 0.0
    binding_reasons: list[str] = []

    while k < h:
        if precomputed_states is None and k > 0:
            prefix_state = build_prefix_state(
                observed_traces,
                observed_weights,
                horizon=h,
                k=k,
                cluster_mode=cluster_mode,
                angle_mode=angle_mode,
                trace_cost_fn=trace_cost_fn,
            )
        elif k > 0 and precomputed_states is not None:
            prefix_state = precomputed_states[k]

        info = compute_max_safe_batch_from_state(
            prefix_state,
            h,
            parent_policy,
            config,
            checkable_depths=d_cps,
            max_batch_size=b_cap,
            slot2_distinct_family=s2_distinct,
            exact_tie_aware=exact_tie_aware,
            include_witness=False,
        )
        b = int(info["b_star"])
        if b < 1 or k + b > h:
            raise AssertionError(f"Invalid safe batch size b={b} at k={k}, H={h}: {info}")
        k_next = k + b
        # Causal reveal of traces[k:k_next] only (never inspects traces[k_next:]).
        revealed_batch = sanitize_prefix_traces(traces[k:k_next], b)
        observed_traces.extend(revealed_batch)
        observed_weights.extend(float(w) for w in weights[k:k_next])
        batch_sizes.append(b)
        binding_reasons.append(str(info["binding_reason"]))
        batch_wait_s += max(float(lat_fn(tr)) for tr in revealed_batch)

        if verify_against_serial:
            for d_mid in d_cps:
                if k < d_mid < k_next:
                    st_mid = _get_prefix_state_at_k(
                        traces,
                        weights,
                        d_mid,
                        h,
                        cluster_mode=cluster_mode,
                        angle_mode=angle_mode,
                        trace_cost_fn=trace_cost_fn,
                        precomputed_states=precomputed_states,
                    )
                    dec_mid = evaluate_certified_depth_decision(
                        st_mid, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
                    )
                    if dec_mid["action"] != "continue":
                        raise AssertionError(
                            f"Safe-parallel overshot T_D halt at d={d_mid} inside batch ({k}, {k_next}]"
                        )

        k = k_next
        if k in d_set:
            st_next = _get_prefix_state_at_k(
                traces,
                weights,
                k,
                h,
                cluster_mode=cluster_mode,
                angle_mode=angle_mode,
                trace_cost_fn=trace_cost_fn,
                precomputed_states=precomputed_states,
            )
            dec = evaluate_certified_depth_decision(
                st_next, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
            )
            if dec["action"] != "continue":
                out = {
                    "accepted": dec["action"] == "accept",
                    "canonical_answer": dec["canonical_answer"],
                    "exit_reason": dec["exit_reason"],
                    "decision_source": dec["decision_source"],
                    "k_used": int(k),
                    "calls_dispatched": int(k),
                    "extra_calls": 0,
                    "n_rounds": len(batch_sizes),
                    "batch_sizes": tuple(batch_sizes),
                    "binding_reasons": tuple(binding_reasons),
                    "cum_tokens": float(st_next.cum_tokens),
                    "cum_usd": st_next.cum_usd,
                    "batch_wait_s": float(batch_wait_s),
                    "score": float(dec["score"]),
                }
                if verify_against_serial:
                    ser = simulate_serial_certified_path(
                        traces,
                        weights,
                        parent_policy,
                        config,
                        checkable_depths=d_cps,
                        exact_tie_aware=exact_tie_aware,
                        cluster_mode=cluster_mode,
                        angle_mode=angle_mode,
                        trace_cost_fn=trace_cost_fn,
                        trace_latency_fn=trace_latency_fn,
                        precomputed_states=precomputed_states,
                    )
                    if (
                        out["accepted"] != ser["accepted"]
                        or out["canonical_answer"] != ser["canonical_answer"]
                        or out["k_used"] != ser["k_used"]
                        or out["calls_dispatched"] != ser["k_used"]
                        or abs(out["cum_tokens"] - ser["cum_tokens"]) > 1e-9
                    ):
                        raise AssertionError(
                            f"Safe-parallel mismatch against serial T_D: parallel={out}, serial={ser}"
                        )
                    if (
                        out["cum_usd"] is not None
                        and ser["cum_usd"] is not None
                        and abs(float(out["cum_usd"]) - float(ser["cum_usd"])) > 1e-12
                    ):
                        raise AssertionError("Safe-parallel USD mismatch against serial T_D")
                return out

    raise AssertionError(f"Safe-parallel simulator failed to halt at horizon={h}")


def simulate_fixed_batch_schedule_path(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    batch_schedule: Sequence[int],
    checkable_depths: Sequence[int],
    exact_tie_aware: bool = False,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    trace_latency_fn: Callable[[Mapping[str, Any]], float] | None = None,
    precomputed_states: Mapping[int, PrefixState] | None = None,
) -> dict[str, Any]:
    """Replay a fixed ``batch_schedule`` preserving serial ``T_D`` output while charging all dispatched calls."""
    h = int(parent_policy.horizon)
    if len(traces) < h or len(weights) < h:
        raise ValueError(f"Path length ({len(traces)}, {len(weights)}) < horizon={h}")
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    sched = tuple(_require_strict_int(b, "batch_schedule element", min_value=1) for b in batch_schedule)
    if sum(sched) != h:
        raise ValueError(f"batch_schedule {sched} must sum to horizon={h}")
    lat_fn = trace_latency_fn if trace_latency_fn is not None else _default_trace_latency_s

    k_start = 0
    batch_wait_s = 0.0
    sent_batches: list[int] = []

    for n_rounds, b in enumerate(sched, start=1):
        k_end = k_start + b
        sent_batches.append(b)
        batch_wait_s += max(float(lat_fn(tr)) for tr in traces[k_start:k_end])

        # Find serial halt inside (k_start, k_end] without letting in-flight traces alter T_D.
        for d in d_cps:
            if k_start < d <= k_end:
                st_d = _get_prefix_state_at_k(
                    traces,
                    weights,
                    d,
                    h,
                    cluster_mode=cluster_mode,
                    angle_mode=angle_mode,
                    trace_cost_fn=trace_cost_fn,
                    precomputed_states=precomputed_states,
                )
                dec = evaluate_certified_depth_decision(
                    st_d, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
                )
                if dec["action"] != "continue":
                    st_end = _get_prefix_state_at_k(
                        traces,
                        weights,
                        k_end,
                        h,
                        cluster_mode=cluster_mode,
                        angle_mode=angle_mode,
                        trace_cost_fn=trace_cost_fn,
                        precomputed_states=precomputed_states,
                    )
                    return {
                        "accepted": dec["action"] == "accept",
                        "canonical_answer": dec["canonical_answer"],
                        "exit_reason": dec["exit_reason"],
                        "decision_source": dec["decision_source"],
                        "serial_k_used": int(d),
                        "k_used": int(d),
                        "calls_dispatched": int(k_end),
                        "extra_calls": int(k_end - d),
                        "n_rounds": n_rounds,
                        "batch_sizes": tuple(sent_batches),
                        "serial_tokens": float(st_d.cum_tokens),
                        "cum_tokens": float(st_end.cum_tokens),
                        "extra_tokens": float(st_end.cum_tokens - st_d.cum_tokens),
                        "serial_usd": st_d.cum_usd,
                        "cum_usd": st_end.cum_usd,
                        "extra_usd": (
                            float(st_end.cum_usd - st_d.cum_usd)
                            if (st_end.cum_usd is not None and st_d.cum_usd is not None)
                            else None
                        ),
                        "batch_wait_s": float(batch_wait_s),
                        "score": float(dec["score"]),
                    }
        k_start = k_end

    raise AssertionError(f"Fixed schedule {sched} did not halt under T_D at horizon={h}")


def enumerate_fixed_batch_schedules(
    horizon: int,
    *,
    first_batch: int = 2,
    allowed_step_batches: Sequence[int] = (1, 2),
) -> list[tuple[int, ...]]:
    """Enumerate all fixed batch schedules starting with ``first_batch`` and stepping by ``allowed_step_batches``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    b0 = _require_strict_int(first_batch, "first_batch", min_value=1)
    steps = tuple(sorted({_require_strict_int(x, "allowed_step", min_value=1) for x in allowed_step_batches}))
    if b0 > h:
        return []
    if b0 == h:
        return [(b0,)]

    out: list[tuple[int, ...]] = []

    def _dfs(rem: int, cur: list[int]) -> None:
        if rem == 0:
            out.append(tuple(cur))
            return
        for st in steps:
            if st <= rem:
                cur.append(st)
                _dfs(rem - st, cur)
                cur.pop()

    _dfs(h - b0, [b0])
    return out


def precompute_full_depth_states(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    horizon: int,
    *,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Precompute strictly causal ``PrefixState`` maps for every depth ``1..horizon`` once per pool."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    states_by_prob: list[dict[int, PrefixState]] = []
    canons_by_prob: list[list[str | None]] = []
    for seq, ws in zip(paths, scores_list, strict=True):
        seq_h = seq[:h]
        ws_h = ws[:h]
        st_map = {
            k: build_prefix_state(
                seq_h[:k],
                ws_h[:k],
                horizon=h,
                k=k,
                cluster_mode=cluster_mode,
                angle_mode=angle_mode,
                trace_cost_fn=trace_cost_fn,
            )
            for k in range(1, h + 1)
        }
        states_by_prob.append(st_map)
        canons_by_prob.append(_prefix_canons(seq_h, cluster_mode=cluster_mode, angle_mode=angle_mode))
    return {
        "horizon": h,
        "cluster_mode": cluster_mode,
        "angle_mode": angle_mode,
        "has_cost": trace_cost_fn is not None,
        "states_by_prob": states_by_prob,
        "canons_by_prob": canons_by_prob,
    }


def evaluate_safe_parallel_grid(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    taus: Sequence[float],
    *,
    parent_policy_name: str,
    horizon: int,
    parent_checkpoints: Sequence[int],
    checkable_depths: Sequence[int],
    max_batch_size: int | None,
    batch_schedule: Sequence[int] | None = None,
    het_tier1_agree: bool = True,
    shrink_m: float = 1.0,
    gap_eps: float = STABLE_GAP_EPS,
    denom_eps: float = 0.0,
    prune_eps: float = PRUNE_EPS,
    exact_tie_aware: bool = False,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    pids: Sequence[str] | None = None,
    refs: Sequence[str | None] | None = None,
    needs_audit_policy: str = "keep_orig",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    trace_latency_fn: Callable[[Mapping[str, Any]], float] | None = None,
    precomputed: Mapping[str, Any] | None = None,
    verify_against_serial: bool = True,
) -> dict[str, Any]:
    """Evaluate serial ``T_D``, adaptive ``b*(h_k)`` parallel, or a fixed batch schedule across ``taus``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    p_cps = _validate_checkpoints(parent_checkpoints, h)
    d_cps = _validate_checkable_depths(checkable_depths, p_cps, h)
    pol = PolicySpec(parent_policy_name, p_cps, h, het_tier1_agree=het_tier1_agree, shrink_m=shrink_m)

    if precomputed is None:
        pre = precompute_full_depth_states(
            paths,
            scores_list,
            h,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            trace_cost_fn=trace_cost_fn,
        )
    else:
        pre = dict(precomputed)

    states_by_prob: list[dict[int, PrefixState]] = pre["states_by_prob"]
    canons_by_prob: list[list[str | None]] = pre["canons_by_prob"]
    grader = _SubmissionGrader(
        paths,
        canons_by_prob,
        pids=pids,
        refs=refs,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
        needs_audit_policy=needs_audit_policy,
    )

    n_tau = len(taus)
    n_prob = len(paths)
    acc = np.zeros((n_tau, n_prob), dtype=bool)
    corr = np.zeros((n_tau, n_prob), dtype=bool)
    tok = np.zeros((n_tau, n_prob), dtype=np.float64)
    exit_k = np.zeros((n_tau, n_prob), dtype=np.int32)
    calls_dispatched = np.zeros((n_tau, n_prob), dtype=np.int32)
    extra_calls = np.zeros((n_tau, n_prob), dtype=np.int32)
    n_rounds = np.zeros((n_tau, n_prob), dtype=np.int32)
    wait_s = np.zeros((n_tau, n_prob), dtype=np.float64)
    ans: list[list[str | None]] = [[None] * n_prob for _ in range(n_tau)]
    has_cost = bool(pre["has_cost"])
    cost = np.zeros((n_tau, n_prob), dtype=np.float64) if has_cost else None

    for t_i, tau_val in enumerate(taus):
        cfg = DecisionConfig(
            tau=float(tau_val),
            prune_eps=0.0 if exact_tie_aware else float(prune_eps),
            gap_eps=0.0 if exact_tie_aware else float(gap_eps),
            denom_eps=0.0 if exact_tie_aware else float(denom_eps),
        )
        for p_i in range(n_prob):
            seq_h = paths[p_i][:h]
            ws_h = scores_list[p_i][:h]
            st_map = states_by_prob[p_i]
            if batch_schedule is not None:
                res = simulate_fixed_batch_schedule_path(
                    seq_h,
                    ws_h,
                    pol,
                    cfg,
                    batch_schedule=batch_schedule,
                    checkable_depths=d_cps,
                    exact_tie_aware=exact_tie_aware,
                    cluster_mode=cluster_mode,
                    angle_mode=angle_mode,
                    trace_cost_fn=trace_cost_fn,
                    trace_latency_fn=trace_latency_fn,
                    precomputed_states=st_map,
                )
            elif max_batch_size is None:
                res = simulate_serial_certified_path(
                    seq_h,
                    ws_h,
                    pol,
                    cfg,
                    checkable_depths=d_cps,
                    exact_tie_aware=exact_tie_aware,
                    cluster_mode=cluster_mode,
                    angle_mode=angle_mode,
                    trace_cost_fn=trace_cost_fn,
                    trace_latency_fn=trace_latency_fn,
                    precomputed_states=st_map,
                )
            else:
                res = simulate_safe_parallel_path(
                    seq_h,
                    ws_h,
                    pol,
                    cfg,
                    checkable_depths=d_cps,
                    max_batch_size=max_batch_size,
                    exact_tie_aware=exact_tie_aware,
                    slot2_distinct_family=pol.het_tier1_agree,
                    cluster_mode=cluster_mode,
                    angle_mode=angle_mode,
                    trace_cost_fn=trace_cost_fn,
                    trace_latency_fn=trace_latency_fn,
                    precomputed_states=st_map,
                    verify_against_serial=verify_against_serial,
                )

            accepted = bool(res["accepted"])
            c_ans = res["canonical_answer"]
            k_used = int(res["k_used"])
            acc[t_i, p_i] = accepted
            corr[t_i, p_i] = grader.is_correct(p_i, c_ans, k_used) if accepted else False
            tok[t_i, p_i] = float(res["cum_tokens"])
            exit_k[t_i, p_i] = k_used
            calls_dispatched[t_i, p_i] = int(res["calls_dispatched"])
            extra_calls[t_i, p_i] = int(res["extra_calls"])
            n_rounds[t_i, p_i] = int(res["n_rounds"])
            wait_s[t_i, p_i] = float(res["batch_wait_s"])
            ans[t_i][p_i] = c_ans
            if cost is not None and res["cum_usd"] is not None:
                cost[t_i, p_i] = float(res["cum_usd"])

    return {
        "policy": parent_policy_name,
        "horizon": h,
        "parent_checkpoints": list(p_cps),
        "checkable_depths": list(d_cps),
        "max_batch_size": max_batch_size,
        "batch_schedule": list(batch_schedule) if batch_schedule is not None else None,
        "acc": acc,
        "corr": corr,
        "tok": tok,
        "exit_k": exit_k,
        "calls_dispatched": calls_dispatched,
        "extra_calls": extra_calls,
        "n_rounds": n_rounds,
        "wait_s": wait_s,
        "ans": ans,
        **({"cost": cost} if cost is not None else {}),
    }


def _build_discrete_alphabet(
    seen_cands: Sequence[str],
    *,
    weight_grid: Sequence[float],
    extra_unseen: Sequence[str],
) -> list[tuple[str | None, float]]:
    cands = list(seen_cands) + [u for u in extra_unseen if u not in seen_cands]
    alphabet: list[tuple[str | None, float]] = [(None, 0.0)]
    for cand in cands:
        for w in weight_grid:
            alphabet.append((cand, float(w)))
    return alphabet


def exhaustive_safe_batch_for_prefix(
    prefix_traces: Sequence[Mapping[str, Any]],
    prefix_weights: Sequence[float],
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    exact_tie_aware: bool = False,
    slot2_distinct_family: bool = True,
    weight_grid: tuple[float, ...] = (0.0, 0.5, 1.0),
    extra_unseen: tuple[str, ...] = ("__U1__", "__U2__"),
) -> dict[str, Any]:
    """Exhaustively enumerate legal suffix trees from ``prefix_traces`` to compute oracle ``b*(h_k)``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    k = len(prefix_traces)
    if k >= h:
        raise ValueError(f"k={k} must be < horizon={h}")
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    d_set = set(d_cps)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)

    p_tr = list(prefix_traces)
    p_w = list(prefix_weights)
    if k == 0:
        seen_cands: list[str] = []
    else:
        st_k = build_prefix_state(p_tr, p_w, horizon=h, k=k, cluster_mode="legacy")
        seen_cands = [c for c, _ in st_k.masses]
        if k in d_set:
            dec_k = evaluate_certified_depth_decision(
                st_k, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
            )
            if dec_k["action"] != "continue":
                raise ValueError(f"Prefix already halted at k={k} under T_D")

    alphabet = _build_discrete_alphabet(seen_cands, weight_grid=weight_grid, extra_unseen=extra_unseen)
    earliest_stop = h
    n_nodes_visited = 0
    n_leaves = 0

    f0_tag = ""
    if k >= 1:
        val_tag = p_tr[0].get("side") or p_tr[0].get("cohort") or p_tr[0].get("model")
        f0_tag = str(val_tag).strip() if isinstance(val_tag, str) else ""

    def _side_options_for_depth(next_depth: int) -> tuple[str, ...]:
        # Only slot 1 and slot 2 family tags affect k2_distinct_families.
        if next_depth == 1:
            return ("A",)
        if next_depth == 2:
            if k == 0:
                return ("A", "B") if slot2_distinct_family else ("A",)
            if k == 1:
                if slot2_distinct_family and f0_tag != "":
                    return ("A", "B")
                return (f0_tag if f0_tag else "A",)
        return ("A",)

    def _dfs(cur_depth: int, cur_tr: list[dict[str, Any]], cur_w: list[float]) -> None:
        nonlocal earliest_stop, n_nodes_visited, n_leaves
        if cur_depth >= earliest_stop:
            return
        next_depth = cur_depth + 1
        side_opts = _side_options_for_depth(next_depth)
        for ans, w in alphabet:
            for sd in side_opts:
                n_nodes_visited += 1
                tr_item = _make_trace(ans, side=sd)
                cur_tr.append(tr_item)
                cur_w.append(0.0 if ans is None else float(w))
                stopped = False
                if next_depth in d_set:
                    st_next = build_prefix_state(cur_tr, cur_w, horizon=h, k=next_depth, cluster_mode="legacy")
                    dec = evaluate_certified_depth_decision(
                        st_next, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
                    )
                    if dec["action"] != "continue" or next_depth == h:
                        earliest_stop = min(earliest_stop, next_depth)
                        n_leaves += 1
                        stopped = True
                if not stopped and next_depth < earliest_stop:
                    _dfs(next_depth, cur_tr, cur_w)
                cur_tr.pop()
                cur_w.pop()

    _dfs(k, list(p_tr), list(p_w))
    oracle_b = min(b_cap, earliest_stop - k)
    closed = compute_max_safe_batch_size(
        p_tr,
        p_w,
        h,
        parent_policy,
        config,
        checkable_depths=d_cps,
        max_batch_size=b_cap,
        slot2_distinct_family=slot2_distinct_family,
        exact_tie_aware=exact_tie_aware,
        cluster_mode="legacy",
        include_witness=True,
    )

    witness_ok: bool | None = None
    if closed["tightness_witness"] is not None:
        wit = closed["tightness_witness"]
        w_tr = wit["traces"]
        w_w = wit["weights"]
        pad_len = h - closed["t_min"]
        full_tr = p_tr + w_tr + [_make_trace(None, side="A") for _ in range(pad_len)]
        full_w = p_w + w_w + [0.0] * pad_len
        ser = simulate_serial_certified_path(
            full_tr,
            full_w,
            parent_policy,
            config,
            checkable_depths=d_cps,
            exact_tie_aware=exact_tie_aware,
            cluster_mode="legacy",
        )
        witness_ok = bool(ser["k_used"] == closed["t_min"] and len(w_tr) == closed["t_min"] - k)

    matched = bool(
        int(closed["t_min"]) == int(earliest_stop)
        and int(closed["b_star"]) == int(oracle_b)
        and (witness_ok is None or witness_ok)
    )
    return {
        "oracle_t_min": int(earliest_stop),
        "oracle_b_star": int(oracle_b),
        "closed_t_min": int(closed["t_min"]),
        "closed_b_star": int(closed["b_star"]),
        "binding_reason": closed["binding_reason"],
        "witness_verified": witness_ok,
        "matched": matched,
        "n_nodes_visited": n_nodes_visited,
        "n_leaves_checked": n_leaves,
    }


def exhaustive_safe_batch_oracle(
    *,
    max_horizon: int = 6,
) -> dict[str, Any]:
    """Run exhaustive discrete suffix-tree oracle across all 5 policies, sparse/even depths, and tie modes."""
    cases: list[tuple[str, int, tuple[int, ...], tuple[int, ...], list[tuple[str | None, float, str]], float, int]] = [
        # k=0 empty prefixes across policies & schedules
        ("H4_k0_Full", 4, (4,), (2, 3, 4), [], 0.35, 4),
        ("H4_k0_Exact", 4, (2, 4), (2, 3, 4), [], 0.40, 4),
        ("H4_k0_K2Exact", 4, (2, 4), (2, 3, 4), [], 0.40, 4),
        ("H4_k0_P", 4, (2, 4), (2, 3, 4), [], 0.40, 4),
        ("H4_k0_S", 4, (2, 4), (2, 3, 4), [], 0.55, 4),
        ("H4_k0_PerTrace", 4, (2, 4), (1, 2, 3, 4), [], 0.50, 4),
        ("H4_k0_PerTrace_Full", 4, (4,), (1, 2, 3, 4), [], 0.45, 4),
        # k=1 prefixes (valid, zero-weight, invalid, near-boundary)
        ("H4_k1_valid_A", 4, (2, 4), (2, 3, 4), [("A", 1.0, "A")], 0.40, 3),
        ("H4_k1_zero_valid", 4, (2, 4), (2, 3, 4), [("A", 0.0, "A")], 0.30, 3),
        ("H4_k1_null", 4, (2, 4), (2, 3, 4), [(None, 0.0, "A")], 0.35, 3),
        ("H4_k1_notD", 4, (2, 4), (2, 3, 4), [("A", 1.0, "A")], 0.30, 3),
        # k=2 and k=3 prefixes with ties, near-ties, sparse schedules
        ("H5_k2_sparse25", 5, (2, 5), (2, 3, 4, 5), [("A", 1.0, "A"), ("B", 1.0, "B")], 0.40, 3),
        ("H5_k3_neartie", 5, (5,), (2, 3, 4, 5), [("B", 0.4999999999, "A"), ("A", 1.0, "B"), ("C", 0.5000000001, "A")], 0.25, 2),
        ("H5_k2_hm1", 5, (2, 4, 5), (2, 3, 4, 5), [("A", 0.5, "A"), ("B", 0.5, "B")], 0.35, 3),
        ("H6_k2_even", 6, (2, 4, 6), (2, 3, 4, 5, 6), [("A", 0.5, "A"), ("B", 0.5, "B")], 0.40, 4),
        ("H6_k3_sparse146", 6, (1, 4, 6), (1, 2, 3, 4, 5, 6), [("A", 0.0, "A"), ("B", 0.5, "B"), ("A", 1.0, "A")], 0.35, 3),
        ("H6_k3_sparse36", 6, (3, 6), (3, 4, 5, 6), [("A", 1.0, "A"), ("B", 0.4, "B"), ("A", 0.6, "A")], 0.35, 3),
        ("H2_k0_H2", 2, (2,), (1, 2), [], 0.35, 2),
        ("H3_k1_sparse3", 3, (3,), (1, 2, 3), [("A", 0.5, "A")], 0.35, 2),
    ]

    configs_checked = 0
    mismatches = 0
    witness_failures = 0
    total_nodes = 0
    total_leaves = 0
    skipped_halted = 0
    failure_details: list[dict[str, Any]] = []

    for label, h, cps, d_cps, seq, tau, b_cap in cases:
        if h > max_horizon:
            continue
        p_tr = [_make_trace(c, side=sd) for c, _, sd in seq]
        p_w = [float(w) for _, w, _ in seq]
        pnames = ("Full",) if len(cps) == 1 else ("Exact_Stop", "K2_then_Exact_Stop", "P", "S")
        wgrid = (0.0, 0.5, 1.0) if (h - len(seq)) <= 4 else (0.0, 1.0)
        e_unseen = ("__U1__",) if (h - len(seq)) >= 5 else ("__U1__", "__U2__")

        for pname in pnames:
            for het in (False, True):
                for s2_dist in ((False, True) if len(seq) < 2 and het else (True,)):
                    for exact_flag in (False, True):
                        pol = PolicySpec(pname, cps, h, het_tier1_agree=het, shrink_m=1.0)
                        cfg = DecisionConfig(
                            tau=float(tau),
                            prune_eps=0.0 if exact_flag else PRUNE_EPS,
                            gap_eps=0.0 if exact_flag else STABLE_GAP_EPS,
                            denom_eps=0.0,
                        )
                        # Skip prefixes already halted by k under T_D.
                        already_halted = False
                        for d_prev in d_cps:
                            if d_prev > len(seq):
                                break
                            st_p = build_prefix_state(p_tr[:d_prev], p_w[:d_prev], horizon=h, k=d_prev, cluster_mode="legacy")
                            if evaluate_certified_depth_decision(
                                st_p, pol, cfg, checkable_depths=d_cps, exact_tie_aware=exact_flag
                            )["action"] != "continue":
                                already_halted = True
                                break
                        if already_halted:
                            skipped_halted += 1
                            continue

                        ora = exhaustive_safe_batch_for_prefix(
                            p_tr,
                            p_w,
                            h,
                            pol,
                            cfg,
                            checkable_depths=d_cps,
                            max_batch_size=b_cap,
                            exact_tie_aware=exact_flag,
                            slot2_distinct_family=s2_dist,
                            weight_grid=wgrid,
                            extra_unseen=e_unseen,
                        )
                        configs_checked += 1
                        total_nodes += int(ora["n_nodes_visited"])
                        total_leaves += int(ora["n_leaves_checked"])
                        if not ora["matched"]:
                            mismatches += 1
                            failure_details.append({"label": label, "policy": pname, "het": het, "s2_dist": s2_dist, "exact": exact_flag, **ora})
                        if ora["witness_verified"] is False:
                            witness_failures += 1

    if mismatches > 0 or witness_failures > 0:
        raise AssertionError(
            f"Exhaustive safe-batch oracle failed: mismatches={mismatches}, witness_failures={witness_failures}, first={failure_details[:2]}"
        )
    return {
        "configs_checked": configs_checked,
        "skipped_already_halted": skipped_halted,
        "total_tree_nodes_visited": total_nodes,
        "total_halting_leaves_checked": total_leaves,
        "mismatches": mismatches,
        "witness_failures": witness_failures,
    }


def _solve_single_dp_tree(
    *,
    h: int,
    cps: tuple[int, ...],
    d_cps: tuple[int, ...],
    pname: str,
    het: bool,
    tau: float,
    b_cap: int,
    exact_flag: bool,
    alpha: tuple[tuple[str | None, float], ...],
) -> tuple[int, int, int, float, int, dict[str, Any] | None]:
    """Build finite suffix tree and solve exact worst-case & expected sync-round DP."""
    pol = PolicySpec(pname, cps, h, het_tier1_agree=het, shrink_m=1.0)
    cfg = DecisionConfig(
        tau=float(tau),
        prune_eps=0.0 if exact_flag else PRUNE_EPS,
        gap_eps=0.0 if exact_flag else STABLE_GAP_EPS,
        denom_eps=0.0,
    )
    d_set = set(d_cps)
    node_key_type = tuple[tuple[str | None, float, str], ...]
    halted: dict[node_key_type, bool] = {}
    children: dict[node_key_type, list[node_key_type]] = {}
    b_star_map: dict[node_key_type, int] = {}
    oracle_t_min_map: dict[node_key_type, int] = {}

    def _build_node(key: node_key_type) -> int:
        if key in oracle_t_min_map:
            return oracle_t_min_map[key]
        k = len(key)
        if k > 0 and k in d_set:
            trs = [_make_trace(a, side=sd) for a, _, sd in key]
            ws = [w for _, w, _ in key]
            st = build_prefix_state(trs, ws, horizon=h, k=k, cluster_mode="legacy")
            dec = evaluate_certified_depth_decision(
                st, pol, cfg, checkable_depths=d_cps, exact_tie_aware=exact_flag
            )
            if dec["action"] != "continue" or k == h:
                halted[key] = True
                oracle_t_min_map[key] = k
                return k
        else:
            st = (
                None
                if k == 0
                else build_prefix_state(
                    [_make_trace(a, side=sd) for a, _, sd in key],
                    [w for _, w, _ in key],
                    horizon=h,
                    k=k,
                    cluster_mode="legacy",
                )
            )

        halted[key] = False
        next_k = k + 1
        side_opts = ("A", "B") if (next_k == 2 and het) else ("A",)
        ch_list: list[node_key_type] = []
        t_min_ora = h
        for ans, w in alpha:
            for sd in side_opts:
                ckey = (*key, (ans, 0.0 if ans is None else w, sd))
                ch_list.append(ckey)
                t_ch = _build_node(ckey)
                t_min_ora = min(t_min_ora, t_ch)
        children[key] = ch_list
        oracle_t_min_map[key] = t_min_ora

        info = compute_max_safe_batch_from_state(
            st,
            h,
            pol,
            cfg,
            checkable_depths=d_cps,
            max_batch_size=b_cap,
            slot2_distinct_family=het,
            exact_tie_aware=exact_flag,
            include_witness=False,
        )
        if int(info["b_star"]) != min(b_cap, t_min_ora - k):
            raise AssertionError(
                f"Tree DP oracle mismatch for {pname} H={h} tau={tau} key={key}: "
                f"closed={info['b_star']} != tree_ora={min(b_cap, t_min_ora - k)}"
            )
        b_star_map[key] = int(info["b_star"])
        return t_min_ora

    root: node_key_type = ()
    _build_node(root)

    mono_violations = 0
    for pkey, chs in children.items():
        k1 = len(pkey)
        r1 = k1 + b_star_map[pkey]
        for ckey in chs:
            if not halted[ckey]:
                k2 = len(ckey)
                r2 = k2 + b_star_map[ckey]
                if r1 > r2:
                    mono_violations += 1

    desc_memo: dict[tuple[node_key_type, int], list[node_key_type]] = {}

    def _descendants_after_b(key: node_key_type, steps: int) -> list[node_key_type]:
        mk = (key, steps)
        if mk in desc_memo:
            return desc_memo[mk]
        if steps == 0 or halted[key]:
            desc_memo[mk] = [key]
            return desc_memo[mk]
        res_list: list[node_key_type] = []
        for ch in children[key]:
            res_list.extend(_descendants_after_b(ch, steps - 1))
        desc_memo[mk] = res_list
        return res_list

    dp_worst: dict[node_key_type, int] = {}
    dp_exp: dict[node_key_type, float] = {}
    gr_worst: dict[node_key_type, int] = {}
    gr_exp: dict[node_key_type, float] = {}

    def _solve_dp(key: node_key_type) -> tuple[int, float, int, float]:
        if key in dp_worst:
            return dp_worst[key], dp_exp[key], gr_worst[key], gr_exp[key]
        if halted[key]:
            dp_worst[key] = 0
            dp_exp[key] = 0.0
            gr_worst[key] = 0
            gr_exp[key] = 0.0
            return 0, 0.0, 0, 0.0

        bmax = b_star_map[key]
        best_w = 10**9
        best_e = math.inf
        for b_act in range(1, bmax + 1):
            targets = _descendants_after_b(key, b_act)
            w_vals = []
            e_vals = []
            for tg in targets:
                tw, te, _, _ = _solve_dp(tg)
                w_vals.append(tw)
                e_vals.append(te)
            cand_w = 1 + max(w_vals)
            cand_e = 1.0 + float(sum(e_vals) / len(e_vals))
            best_w = min(best_w, cand_w)
            best_e = min(best_e, cand_e)

        g_targets = _descendants_after_b(key, bmax)
        gw_vals = []
        ge_vals = []
        for tg in g_targets:
            _, _, gw, ge = _solve_dp(tg)
            gw_vals.append(gw)
            ge_vals.append(ge)
        gr_w = 1 + max(gw_vals)
        gr_e = 1.0 + float(sum(ge_vals) / len(ge_vals))

        dp_worst[key] = best_w
        dp_exp[key] = best_e
        gr_worst[key] = gr_w
        gr_exp[key] = gr_e
        return best_w, best_e, gr_w, gr_e

    dw, de, gw, ge = _solve_dp(root)
    w_gap = gw - dw
    e_gap = ge - de
    cex = (
        {
            "horizon": h,
            "policy": pname,
            "checkpoints": list(cps),
            "tau": tau,
            "max_batch_size": b_cap,
            "exact_tie_aware": exact_flag,
            "greedy_worst_rounds": gw,
            "dp_worst_rounds": dw,
            "greedy_expected_rounds": ge,
            "dp_expected_rounds": de,
        }
        if (w_gap > 0 or e_gap > 1e-11)
        else None
    )
    return (1 if w_gap > 0 else 0), (1 if e_gap > 1e-11 else 0), mono_violations, abs(e_gap), cex


def verify_dp_min_sync_rounds(
    *,
    horizons: Sequence[int] = (3, 4, 5),
    batch_caps: Sequence[int] = (2, 3),
    taus: Sequence[float] = (0.25, 0.40, 0.55),
) -> dict[str, Any]:
    """Solve exact backward-induction DP on finite suffix trees (H<=5) for worst-case & expected sync rounds."""
    tree_specs: list[tuple[int, tuple[int, ...], tuple[int, ...], str, bool, float, int, bool]] = []
    for h in horizons:
        if h == 3:
            scheds = [((3,), (1, 2, 3), "Full")]
        elif h == 4:
            scheds = [
                ((4,), (2, 3, 4), "Full"),
                ((2, 4), (2, 3, 4), "Exact_Stop"),
                ((2, 4), (2, 3, 4), "K2_then_Exact_Stop"),
                ((2, 4), (2, 3, 4), "P"),
                ((2, 4), (2, 3, 4), "S"),
            ]
        elif h == 5:
            scheds = [
                ((5,), (2, 3, 4, 5), "Full"),
                ((2, 4, 5), (2, 3, 4, 5), "Exact_Stop"),
                ((2, 4, 5), (2, 3, 4, 5), "K2_then_Exact_Stop"),
                ((2, 4, 5), (2, 3, 4, 5), "P"),
                ((2, 4, 5), (2, 3, 4, 5), "S"),
                ((2, 5), (2, 3, 4, 5), "S"),
            ]
        else:
            continue
        for cps, d_cps, pname in scheds:
            for b_cap in batch_caps:
                for tau in taus:
                    for exact_flag in (False, True):
                        het = pname in ("P", "S", "K2_then_Exact_Stop")
                        tree_specs.append((h, cps, d_cps, pname, het, tau, b_cap, exact_flag))

    configs_checked = 0
    worst_case_dp_gaps = 0
    expected_dp_gaps = 0
    monotonicity_violations = 0
    max_abs_expected_gap = 0.0
    dp_counterexamples: list[dict[str, Any]] = []

    alphabet_base: tuple[tuple[str | None, float], ...] = (
        (None, 0.0),
        ("A", 1.0),
        ("B", 1.0),
        ("C", 1.0),
    )
    alphabet_frac: tuple[tuple[str | None, float], ...] = (
        (None, 0.0),
        ("A", 0.5),
        ("A", 1.0),
        ("B", 1.0),
        ("C", 1.0),
    )

    for h, cps, d_cps, pname, het, tau, b_cap, exact_flag in tree_specs:
        wg, eg, mv, abs_eg, cex = _solve_single_dp_tree(
            h=h,
            cps=cps,
            d_cps=d_cps,
            pname=pname,
            het=het,
            tau=tau,
            b_cap=b_cap,
            exact_flag=exact_flag,
            alpha=alphabet_frac if h <= 4 else alphabet_base,
        )
        configs_checked += 1
        worst_case_dp_gaps += wg
        expected_dp_gaps += eg
        monotonicity_violations += mv
        max_abs_expected_gap = max(max_abs_expected_gap, abs_eg)
        if cex is not None:
            dp_counterexamples.append(cex)

    return {
        "configs_checked": configs_checked,
        "worst_case_dp_gaps": worst_case_dp_gaps,
        "expected_dp_gaps": expected_dp_gaps,
        "max_abs_expected_gap": round(max_abs_expected_gap, 12),
        "monotonicity_violations": monotonicity_violations,
        "dp_counterexamples": dp_counterexamples,
    }


def build_wall_clock_latency_counterexample() -> dict[str, Any]:
    """Construct concrete H=4 counterexample separating min calls, min sync rounds, and min wall-clock latency."""
    latencies = (1.0, 10.0, 10.0, 1.0)
    pol = PolicySpec("Full", (4,), 4, het_tier1_agree=False, shrink_m=1.0)
    cfg = DecisionConfig(tau=0.50)
    traces = [
        {**_make_trace("A", side="A"), "latency_s": latencies[0]},
        {**_make_trace("B", side="A"), "latency_s": latencies[1]},
        {**_make_trace("A", side="A"), "latency_s": latencies[2]},
        {**_make_trace("B", side="A"), "latency_s": latencies[3]},
    ]
    weights = [1.0, 1.0, 1.0, 1.0]

    greedy = simulate_safe_parallel_path(
        traces,
        weights,
        pol,
        cfg,
        checkable_depths=(4,),
        max_batch_size=2,
        cluster_mode="legacy",
        verify_against_serial=True,
    )
    non_greedy_safe = simulate_fixed_batch_schedule_path(
        traces,
        weights,
        pol,
        cfg,
        batch_schedule=(1, 2, 1),
        checkable_depths=(4,),
        cluster_mode="legacy",
    )
    serial = simulate_fixed_batch_schedule_path(
        traces,
        weights,
        pol,
        cfg,
        batch_schedule=(1, 1, 1, 1),
        checkable_depths=(4,),
        cluster_mode="legacy",
    )

    verified = bool(
        greedy["calls_dispatched"] == 4
        and greedy["extra_calls"] == 0
        and greedy["n_rounds"] == 2
        and abs(greedy["batch_wait_s"] - 20.0) < 1e-12
        and non_greedy_safe["calls_dispatched"] == 4
        and non_greedy_safe["extra_calls"] == 0
        and non_greedy_safe["n_rounds"] == 3
        and abs(non_greedy_safe["batch_wait_s"] - 12.0) < 1e-12
        and serial["calls_dispatched"] == 4
        and serial["n_rounds"] == 4
        and abs(serial["batch_wait_s"] - 22.0) < 1e-12
    )
    if not verified:
        raise AssertionError(
            f"Wall-clock latency counterexample failed: greedy={greedy}, non_greedy={non_greedy_safe}, serial={serial}"
        )

    return {
        "verified": verified,
        "horizon": 4,
        "max_batch_size": 2,
        "latencies_s": list(latencies),
        "T_D": 4,
        "greedy_safe_2_2": {
            "batch_schedule": list(greedy["batch_sizes"]),
            "calls_dispatched": greedy["calls_dispatched"],
            "extra_calls": greedy["extra_calls"],
            "n_rounds": greedy["n_rounds"],
            "batch_wait_s": greedy["batch_wait_s"],
        },
        "non_greedy_safe_1_2_1": {
            "batch_schedule": list(non_greedy_safe["batch_sizes"]),
            "calls_dispatched": non_greedy_safe["calls_dispatched"],
            "extra_calls": non_greedy_safe["extra_calls"],
            "n_rounds": non_greedy_safe["n_rounds"],
            "batch_wait_s": non_greedy_safe["batch_wait_s"],
        },
        "serial_1_1_1_1": {
            "batch_schedule": list(serial["batch_sizes"]),
            "calls_dispatched": serial["calls_dispatched"],
            "extra_calls": serial["extra_calls"],
            "n_rounds": serial["n_rounds"],
            "batch_wait_s": serial["batch_wait_s"],
        },
        "separation_summary": (
            "All three schedules dispatch exactly 4 calls (0 extra calls); greedy (2,2) minimizes sync "
            "rounds (2 vs 3 vs 4) at 20.0s wait, while non-greedy safe (1,2,1) achieves strictly lower "
            "wall-clock latency (12.0s vs 20.0s) using 3 rounds because future request latencies are "
            "non-causal at batch issuance time."
        ),
    }


def _realize_multi_cluster_prefix(
    length: int,
    masses: Mapping[str, float],
    *,
    het_sides: bool = False,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Construct concrete ``length`` traces realizing exact cluster masses."""
    tr: list[dict[str, Any]] = []
    ws: list[float] = []
    idx = 0
    for cand, mass_raw in masses.items():
        mass = float(mass_raw)
        if mass <= 1e-12:
            continue
        n_slots = math.ceil(mass - 1e-12)
        for _ in range(n_slots - 1):
            sd = ("A" if idx % 2 == 0 else "B") if het_sides else "A"
            tr.append(_make_trace(cand, side=sd))
            ws.append(1.0)
            idx += 1
        rem_w = max(0.0, min(1.0, round(mass - float(n_slots - 1), 12)))
        sd = ("A" if idx % 2 == 0 else "B") if het_sides else "A"
        tr.append(_make_trace(cand, side=sd))
        ws.append(rem_w)
        idx += 1
    while len(tr) < length:
        sd = ("A" if idx % 2 == 0 else "B") if het_sides else "A"
        tr.append(_make_trace(None, side=sd))
        ws.append(0.0)
        idx += 1
    if len(tr) != length:
        raise ValueError(f"Masses {dict(masses)} exceed length={length}")
    return tr, ws


def _verify_t4_witness_candidate(
    seq: Sequence[Mapping[str, Any]],
    ws: Sequence[float],
    *,
    parent_pol: PolicySpec,
    cfg: DecisionConfig,
    all_depths: tuple[int, ...],
    exact_tie_aware: bool,
    target_parent_k: int,
    target_realized_k: int,
    target_accept: bool,
) -> dict[str, Any] | None:
    if len(seq) != parent_pol.horizon or len(ws) != parent_pol.horizon:
        return None
    try:
        out_p = replay_path_offline(seq, ws, parent_pol, cfg, cluster_mode="legacy")
        out_d = simulate_serial_certified_path(
            seq,
            ws,
            parent_pol,
            cfg,
            checkable_depths=all_depths,
            exact_tie_aware=exact_tie_aware,
            cluster_mode="legacy",
        )
    except (AssertionError, TypeError, ValueError):
        return None
    if (
        int(out_p.k_used) == int(target_parent_k)
        and bool(out_p.accepted) == bool(target_accept)
        and int(out_d["k_used"]) == int(target_realized_k)
        and bool(out_d["accepted"]) == bool(target_accept)
    ):
        return {
            "parent_exit_k": int(out_p.k_used),
            "realized_exit_k": int(out_d["k_used"]),
            "accepted": bool(target_accept),
            "canonical_answer": out_p.canonical_answer,
            "items": [
                (tr.get("extracted_answer"), float(w), str(tr.get("side", "A")))
                for tr, w in zip(seq, ws, strict=True)
            ],
        }
    return None


def _max_safe_a_mass_for_prefix(
    parent_pol: PolicySpec,
    cfg: DecisionConfig,
    *,
    c_prev: int,
    het_sides: bool,
) -> float:
    """Largest ``w_A in [0, c_prev]`` such that pure ``A`` + ``None`` does not accept at any ``c <= c_prev``."""
    if c_prev == 0:
        return 0.0
    h = parent_pol.horizon
    lo, hi = 0.0, float(c_prev)

    def _accepts_early(wa: float) -> bool:
        try:
            tr, ws = _realize_multi_cluster_prefix(h, {"A": wa}, het_sides=het_sides)
        except ValueError:
            return True
        for c in parent_pol.checkpoints:
            if c > c_prev:
                break
            st = build_prefix_state(tr[:c], ws[:c], horizon=h, k=c, cluster_mode="legacy")
            if decide(st, parent_pol, cfg).action == "accept":
                return True
        return False

    if not _accepts_early(hi):
        return hi
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _accepts_early(mid):
            hi = mid
        else:
            lo = mid
    return max(0.0, lo - 1e-9)


def _find_max_slot_add(
    tr_seq: Sequence[dict[str, Any]],
    ws_seq: Sequence[float],
    *,
    slot: int,
    sd: str,
    cps_le: Sequence[int],
    parent_pol: PolicySpec,
    cfg: DecisionConfig,
) -> float:
    """Binary search maximum safe weight in ``[0, 1]`` for ``A`` at ``slot`` without accepting at ``<= c_prev``."""
    h = parent_pol.horizon

    def _slot_add_ok(cand_add: float) -> bool:
        test_tr = [*tr_seq, _make_trace("A", side=sd), *([_make_trace(None, side="A")] * (h - slot))]
        test_w = [*ws_seq, cand_add, *([0.0] * (h - slot))]
        for c in cps_le:
            if c < slot:
                continue
            st_c = build_prefix_state(test_tr[:c], test_w[:c], horizon=h, k=c, cluster_mode="legacy")
            if decide(st_c, parent_pol, cfg).action == "accept":
                return False
        return True

    if _slot_add_ok(1.0):
        return 1.0
    if not _slot_add_ok(1e-7):
        return 0.0
    lo_s, hi_s = 0.0, 1.0
    for _ in range(36):
        mid_s = 0.5 * (lo_s + hi_s)
        if _slot_add_ok(mid_s):
            lo_s = mid_s
        else:
            hi_s = mid_s
    return max(0.0, lo_s - 1e-8)


def _search_interval_branch_witness(
    *,
    parent_pol: PolicySpec,
    cfg: DecisionConfig,
    all_depths: tuple[int, ...],
    exact_tie_aware: bool,
    c_prev: int,
    c_j: int,
    k_target: int,
    branch: str,
) -> dict[str, Any]:
    """Construct verified attainability witness for ``(c_prev, c_j]`` branch or prove unattainability."""
    h = parent_pol.horizon
    m = float(parent_pol.shrink_m)
    tau = float(cfg.tau)
    pe = float(cfg.prune_eps)

    if branch == "reject":
        w_need_prev = max(0.0, (tau - pe) * (float(h) + m) - float(h - c_prev))
        candidate_prefixes: list[tuple[dict[str, float], bool]] = []
        if c_prev == 0:
            candidate_prefixes.append(({}, False))
        else:
            # 1. Minimal required mass split equally or on single/multi clusters (prevents early accept)
            for het_s in (False, True):
                w_target = min(float(c_prev), w_need_prev + 1e-6 if w_need_prev > 0.0 else 0.0)
                candidate_prefixes.append(({"A": w_target}, het_s))
                if w_target <= float(c_prev) / 2.0 + 1e-9:
                    candidate_prefixes.append(({"A": w_target, "B": w_target}, het_s))
                n_cands = min(4, max(1, c_prev))
                for n_split in range(1, n_cands + 1):
                    names = ("A", "B", "C", "D")[:n_split]
                    per_mass = min(float(c_prev) / n_split, w_target)
                    candidate_prefixes.append(({nm: per_mass for nm in names}, het_s))
            # Sequential step-wise builder targeting the next checkpoint c_next_cp >= slot
            for het_s in (False, True):
                tr_seq: list[dict[str, Any]] = []
                ws_seq: list[float] = []
                cur_w = 0.0
                cps_le = [c for c in parent_pol.checkpoints if c <= c_prev]
                for slot in range(1, c_prev + 1):
                    next_cp = min(c for c in cps_le if c >= slot)
                    need_next = max(0.0, (tau - pe) * (float(h) + m) - float(h - next_cp))
                    rem_slots_to_cp = next_cp - slot + 1
                    add_w = min(1.0, max(0.0, (need_next + 1e-6 - cur_w) / float(rem_slots_to_cp)))
                    if slot in cps_le:
                        need_slot = max(0.0, (tau - pe) * (float(h) + m) - float(h - slot))
                        if cur_w + add_w < need_slot + 1e-7:
                            add_w = min(1.0, max(0.0, need_slot + 1e-6 - cur_w))
                    sd = ("A" if (slot - 1) % 2 == 0 else "B") if het_s else "A"
                    if add_w > 0.0:
                        tr_seq.append(_make_trace("A", side=sd))
                        ws_seq.append(round(add_w, 9))
                        cur_w += add_w
                    else:
                        tr_seq.append(_make_trace(None, side=sd))
                        ws_seq.append(0.0)
                for _ in range(h - c_prev):
                    tr_seq.append(_make_trace(None, side="A"))
                    ws_seq.append(0.0)
                wit = _verify_t4_witness_candidate(
                    tr_seq,
                    ws_seq,
                    parent_pol=parent_pol,
                    cfg=cfg,
                    all_depths=all_depths,
                    exact_tie_aware=exact_tie_aware,
                    target_parent_k=c_j,
                    target_realized_k=k_target,
                    target_accept=False,
                )
                if wit is not None:
                    return {"attainable": True, "witness": wit, "unattainability_reason": None}

        for masses, het_s in candidate_prefixes:
            try:
                tr_pre, ws_pre = _realize_multi_cluster_prefix(c_prev, masses, het_sides=het_s)
            except ValueError:
                continue
            tr_full = tr_pre + [_make_trace(None, side="A") for _ in range(h - c_prev)]
            ws_full = ws_pre + [0.0] * (h - c_prev)
            wit = _verify_t4_witness_candidate(
                tr_full,
                ws_full,
                parent_pol=parent_pol,
                cfg=cfg,
                all_depths=all_depths,
                exact_tie_aware=exact_tie_aware,
                target_parent_k=c_j,
                target_realized_k=k_target,
                target_accept=False,
            )
            if wit is not None:
                return {"attainable": True, "witness": wit, "unattainability_reason": None}

        reason = (
            "tau_exceeds_max_possible_support_for_reject_survival"
            if w_need_prev > float(c_prev) + 1e-12
            else "no_prefix_survives_to_k_rej_without_parent_exit"
        )
        return {"attainable": False, "witness": None, "unattainability_reason": reason}

    # Accept branch witness search: push A as strongly as possible while staying continuing through c_prev
    if c_prev == 0:
        tr_full = [_make_trace("A", side=("A" if i % 2 == 0 else "B")) for i in range(h)]
        ws_full = [1.0] * h
        wit = _verify_t4_witness_candidate(
            tr_full,
            ws_full,
            parent_pol=parent_pol,
            cfg=cfg,
            all_depths=all_depths,
            exact_tie_aware=exact_tie_aware,
            target_parent_k=c_j,
            target_realized_k=k_target,
            target_accept=True,
        )
        if wit is not None:
            return {"attainable": True, "witness": wit, "unattainability_reason": None}

    candidate_seqs: list[tuple[list[dict[str, Any]], list[float]]] = []
    for het_s in (False, True):
        # 1. Pure A capped at exact max safe w_A below accept through c_prev
        max_wa = _max_safe_a_mass_for_prefix(parent_pol, cfg, c_prev=c_prev, het_sides=het_s)
        for wa_try in (max_wa, max(0.0, max_wa - 1e-4)):
            try:
                tr_pre, ws_pre = _realize_multi_cluster_prefix(c_prev, {"A": wa_try}, het_sides=het_s)
                suf_len = h - c_prev
                candidate_seqs.append((
                    tr_pre + [_make_trace("A", side=("A" if i % 2 == 0 else "B") if het_s else "A") for i in range(suf_len)],
                    ws_pre + [1.0] * suf_len,
                ))
            except ValueError:
                pass

        # 2. Step-by-step slot builder capping cumulative A mass at every c <= c_prev via binary search
        cps_le = [c for c in parent_pol.checkpoints if c <= c_prev]
        for pad_with_b in (False, True):
            tr_seq = []
            ws_seq = []
            for slot in range(1, c_prev + 1):
                sd = ("A" if (slot - 1) % 2 == 0 else "B") if het_s else "A"
                best_add = _find_max_slot_add(
                    tr_seq,
                    ws_seq,
                    slot=slot,
                    sd=sd,
                    cps_le=cps_le,
                    parent_pol=parent_pol,
                    cfg=cfg,
                )
                if best_add > 0.0:
                    tr_seq.append(_make_trace("A", side=sd))
                    ws_seq.append(best_add)
                elif pad_with_b:
                    tr_seq.append(_make_trace("B", side=sd))
                    ws_seq.append(1.0)
                else:
                    tr_seq.append(_make_trace(None, side=sd))
                    ws_seq.append(0.0)
            suf_len = h - c_prev
            candidate_seqs.append((
                tr_seq + [_make_trace("A", side=("A" if i % 2 == 0 else "B") if het_s else "A") for i in range(suf_len)],
                ws_seq + [1.0] * suf_len,
            ))

        # 3. Blocker rival B strategies (split B+A so Exact_Stop/K2/S stay unlocked through c_prev)
        for wb_frac in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            wb = min(float(c_prev), round(wb_frac * float(c_prev), 6))
            wa = max(0.0, float(c_prev) - wb)
            for b_first in (False, True):
                masses = {"B": wb, "A": wa} if b_first else {"A": wa, "B": wb}
                try:
                    tr_pre, ws_pre = _realize_multi_cluster_prefix(c_prev, masses, het_sides=het_s)
                    suf_len = h - c_prev
                    candidate_seqs.append((
                        tr_pre + [_make_trace("A", side=("A" if i % 2 == 0 else "B") if het_s else "A") for i in range(suf_len)],
                        ws_pre + [1.0] * suf_len,
                    ))
                except ValueError:
                    pass
        # 4. Exact-unlock minimal B blocker for Exact_Stop / K2: B=0.1, A=min(c_prev - 1, H - c_prev - 0.01)
        if c_prev >= 1:
            for wb_small in (0.01, 0.1, 0.5, 1.0, 1.5, 2.0):
                if wb_small > float(c_prev):
                    continue
                n_b = math.ceil(wb_small - 1e-12)
                wa_rem = float(c_prev - n_b)
                if wa_rem >= 0.0:
                    for b_first in (True, False):
                        masses = {"B": wb_small, "A": wa_rem} if b_first else {"A": wa_rem, "B": wb_small}
                        try:
                            tr_pre, ws_pre = _realize_multi_cluster_prefix(c_prev, masses, het_sides=het_s)
                            suf_len = h - c_prev
                            candidate_seqs.append((
                                tr_pre + [_make_trace("A", side=("A" if i % 2 == 0 else "B") if het_s else "A") for i in range(suf_len)],
                                ws_pre + [1.0] * suf_len,
                            ))
                        except ValueError:
                            pass

    for tr_cand, ws_cand in candidate_seqs:
        wit = _verify_t4_witness_candidate(
            tr_cand,
            ws_cand,
            parent_pol=parent_pol,
            cfg=cfg,
            all_depths=all_depths,
            exact_tie_aware=exact_tie_aware,
            target_parent_k=c_j,
            target_realized_k=k_target,
            target_accept=True,
        )
        if wit is not None:
            return {"attainable": True, "witness": wit, "unattainability_reason": None}

    # Analytic unattainability proof check
    reason = "optimistic_k_min_accept_unattainable_under_parent_non_exit_constraints"
    if parent_pol.name == "P" and c_prev >= 2 and (c_prev > 2 or not parent_pol.het_tier1_agree):
        w1_ceil_prev = tau * (float(c_prev) + m)
        req_w1_k = tau * (float(h if c_j == h else c_j) + m)
        if w1_ceil_prev + float(k_target - c_prev) <= req_w1_k + 1e-12:
            reason = (
                f"P_accept_ceiling_at_c{c_prev}_({w1_ceil_prev:.4f})+step({k_target - c_prev})"
                f"<=req_w1_at_k{k_target}_({req_w1_k:.4f})"
            )
    elif parent_pol.name == "S" and c_prev >= 2 and (c_prev > 2 or not parent_pol.het_tier1_agree):
        w1_ceil_prev = max(tau * (float(c_prev) + 1.0 + m), 0.5 * (float(c_prev) + 1.0))
        req_denom = float(h) + m if c_j == h else float(c_j) + 1.0 + m
        req_w1_k = tau * req_denom
        if w1_ceil_prev + float(k_target - c_prev) <= req_w1_k + 1e-12:
            reason = (
                f"S_accept_ceiling_at_c{c_prev}_({w1_ceil_prev:.4f})+step({k_target - c_prev})"
                f"<=req_w1_at_k{k_target}_({req_w1_k:.4f})"
            )
    return {"attainable": False, "witness": None, "unattainability_reason": reason}


def analyze_t4_attainability_and_slack(
    parent_exit_k: Sequence[int] | np.ndarray,
    realized_exit_k: Sequence[int] | np.ndarray,
    parent_checkpoints: Sequence[int],
    extra_checkpoints: Sequence[int],
    horizon: int,
    tau: float,
    *,
    policy_name: str,
    shrink_m: float = 1.0,
    het_tier1_agree: bool = True,
    exact_tie_aware: bool = False,
    prune_eps: float = PRUNE_EPS,
    gap_eps: float = STABLE_GAP_EPS,
    denom_eps: float = 0.0,
    parent_accepted: Sequence[bool] | np.ndarray | None = None,
    include_witnesses: bool = True,
) -> dict[str, Any]:
    """Analyze Theorem ``T4`` interval attainability and exact 3-way nonnegative additive slack."""
    base = compute_lossless_saving_bounds(
        parent_exit_k,
        parent_checkpoints,
        horizon,
        tau,
        shrink_m,
        policy_name=policy_name,
        extra_checkpoints=extra_checkpoints,
        het_tier1_agree=het_tier1_agree,
        exact_tie_aware=exact_tie_aware,
        prune_eps=prune_eps,
        gap_eps=gap_eps,
        denom_eps=denom_eps,
        realized_exit_k=realized_exit_k,
    )
    if base["cross_interval_violations"] != 0 or base["bound_violations"] != 0:
        raise AssertionError(
            f"T4 invariant violated before slack decomposition: cross={base['cross_interval_violations']}, "
            f"bound={base['bound_violations']}"
        )

    h = int(horizon)
    cps = tuple(int(c) for c in base["parent_checkpoints"])
    extras = tuple(int(e) for e in base["extra_checkpoints"])
    all_depths = tuple(sorted(set(cps) | set(extras)))
    parent_pol = PolicySpec(policy_name, cps, h, het_tier1_agree=het_tier1_agree, shrink_m=float(shrink_m))
    cfg = DecisionConfig(
        tau=float(tau),
        prune_eps=0.0 if exact_tie_aware else float(prune_eps),
        gap_eps=0.0 if exact_tie_aware else float(gap_eps),
        denom_eps=0.0 if exact_tie_aware else float(denom_eps),
    )

    p_exit = np.asarray(parent_exit_k, dtype=np.int64)
    r_exit = np.asarray(realized_exit_k, dtype=np.int64)
    n_prob = int(p_exit.shape[0])
    if parent_accepted is not None:
        p_acc_arr = np.asarray(parent_accepted, dtype=bool)
        if p_acc_arr.shape != p_exit.shape:
            raise ValueError(f"parent_accepted shape {p_acc_arr.shape} != parent_exit_k shape {p_exit.shape}")
    else:
        p_acc_arr = None

    u_cap_by_cp: dict[int, int] = {int(k): int(v) for k, v in base["interval_saving_caps"].items()}
    u_acc_by_cp: dict[int, int] = {int(k): int(v) for k, v in base["interval_acc_caps"].items()}
    u_rej_by_cp: dict[int, int] = {int(k): int(v) for k, v in base["interval_rej_caps"].items()}

    slack_action_vec = np.zeros(n_prob, dtype=np.float64)
    slack_never_vec = np.zeros(n_prob, dtype=np.float64)
    slack_delayed_vec = np.zeros(n_prob, dtype=np.float64)
    saved_vec = (p_exit - r_exit).astype(np.float64)
    ub_vec = np.asarray([u_cap_by_cp[int(kp)] for kp in p_exit.tolist()], dtype=np.float64)

    for i in range(n_prob):
        kp = int(p_exit[i])
        kr = int(r_exit[i])
        u_j = u_cap_by_cp[kp]
        u_acc = u_acc_by_cp[kp]
        u_rej = u_rej_by_cp[kp]

        if p_acc_arr is not None:
            u_br = u_acc if bool(p_acc_arr[i]) else u_rej
        else:
            u_br = u_j if (u_acc == u_rej or kr == kp) else max(u_acc, u_rej)

        if kr < kp and u_br == 0:
            # Conservative safeguard if caller passed without parent_accepted and u_acc != u_rej
            u_br = u_j

        k_min_br = kp - u_br
        s_act = float(u_j - u_br)
        if u_br == 0 or kr == kp:
            s_nev = float(u_br)
            s_del = 0.0
        else:
            s_nev = 0.0
            s_del = float(kr - k_min_br)

        if s_act < -1e-12 or s_nev < -1e-12 or s_del < -1e-12:
            raise AssertionError(
                f"Negative slack component at i={i}: kp={kp}, kr={kr}, u_j={u_j}, u_br={u_br}, "
                f"slack=({s_act}, {s_nev}, {s_del})"
            )
        slack_action_vec[i] = max(0.0, s_act)
        slack_never_vec[i] = max(0.0, s_nev)
        slack_delayed_vec[i] = max(0.0, s_del)

    ub_total = float(base["theoretical_upper_bound"])
    realized_saved = float(base["realized_saved_calls"])
    slack_total = ub_total - realized_saved
    m_act = float(np.mean(slack_action_vec))
    m_nev = float(np.mean(slack_never_vec))
    m_del = float(np.mean(slack_delayed_vec))
    residual = abs(slack_total - (m_act + m_nev + m_del))
    if residual >= 1e-12:
        raise AssertionError(f"T4 additive slack residual={residual} >= 1e-12")

    interval_breakdown: list[dict[str, Any]] = []
    for j, c_j in enumerate(cps):
        c_prev = 0 if j == 0 else cps[j - 1]
        mask_j = p_exit == c_j
        n_j = int(np.sum(mask_j))
        u_j = u_cap_by_cp[c_j]
        u_acc = u_acc_by_cp[c_j]
        u_rej = u_rej_by_cp[c_j]

        acc_att: dict[str, Any] = {"applicable": u_acc > 0, "u_acc": u_acc, "k_min_acc": (c_j - u_acc) if u_acc > 0 else None}
        rej_att: dict[str, Any] = {"applicable": u_rej > 0, "u_rej": u_rej, "k_min_rej": (c_j - u_rej) if u_rej > 0 else None}
        if include_witnesses and u_acc > 0:
            acc_res = _search_interval_branch_witness(
                parent_pol=parent_pol,
                cfg=cfg,
                all_depths=all_depths,
                exact_tie_aware=exact_tie_aware,
                c_prev=c_prev,
                c_j=c_j,
                k_target=c_j - u_acc,
                branch="accept",
            )
            acc_att.update(acc_res)
        if include_witnesses and u_rej > 0:
            rej_res = _search_interval_branch_witness(
                parent_pol=parent_pol,
                cfg=cfg,
                all_depths=all_depths,
                exact_tie_aware=exact_tie_aware,
                c_prev=c_prev,
                c_j=c_j,
                k_target=c_j - u_rej,
                branch="reject",
            )
            rej_att.update(rej_res)

        if u_j == 0:
            int_att: bool | None = True
        elif include_witnesses:
            att_at_uj = False
            if u_acc == u_j and acc_att.get("attainable"):
                att_at_uj = True
            if u_rej == u_j and rej_att.get("attainable"):
                att_at_uj = True
            int_att = att_at_uj
        else:
            int_att = None

        interval_breakdown.append({
            "c_prev": c_prev,
            "c_j": c_j,
            "p_j": float(base["interval_exit_probs"][c_j]),
            "n_problems": n_j,
            "u_j": u_j,
            "u_acc": u_acc,
            "u_rej": u_rej,
            "interval_attainable": int_att,
            "accept_attainability": acc_att,
            "reject_attainability": rej_att,
            "mean_realized_saved": float(np.mean(saved_vec[mask_j])) if n_j > 0 else 0.0,
            "mean_slack_action_type": float(np.mean(slack_action_vec[mask_j])) if n_j > 0 else 0.0,
            "mean_slack_never_certified": float(np.mean(slack_never_vec[mask_j])) if n_j > 0 else 0.0,
            "mean_slack_delayed_depth": float(np.mean(slack_delayed_vec[mask_j])) if n_j > 0 else 0.0,
        })

    return {
        **base,
        "has_branch_labels": p_acc_arr is not None,
        "slack_total": float(slack_total),
        "slack_action_type": float(m_act),
        "slack_never_certified": float(m_nev),
        "slack_delayed_depth": float(m_del),
        "slack_residual": float(residual),
        "per_problem_ub": ub_vec,
        "per_problem_saved": saved_vec,
        "interval_breakdown": interval_breakdown,
    }


simulate_sharp_parallel_path = simulate_safe_parallel_path


__all__ = [
    "analyze_t4_attainability_and_slack",
    "build_wall_clock_latency_counterexample",
    "compute_max_safe_batch_from_state",
    "compute_max_safe_batch_size",
    "enumerate_fixed_batch_schedules",
    "evaluate_certified_depth_decision",
    "evaluate_safe_parallel_grid",
    "exhaustive_safe_batch_for_prefix",
    "exhaustive_safe_batch_oracle",
    "precompute_full_depth_states",
    "simulate_fixed_batch_schedule_path",
    "simulate_safe_parallel_path",
    "simulate_serial_certified_path",
    "simulate_sharp_parallel_path",
    "verify_dp_min_sync_rounds",
]
