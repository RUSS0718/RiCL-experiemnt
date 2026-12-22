"""WP21 Stage 1: Information-lattice safe parallelism, Proposition 1/2 witnesses, and H<=6 oracle."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .adaptive_parallel_laws import compute_protocol_safe_static_schedule
from .certification import _require_strict_int
from .fixed_resource import compute_naive_binary_counting_batch
from .policy_engine import (
    DecisionConfig,
    PolicySpec,
    PrefixState,
    build_prefix_state,
    sanitize_prefix_traces,
)
from .sharp_parallel import (
    _default_trace_latency_s,
    _effective_config,
    _get_prefix_state_at_k,
    _synthesize_extremal_accept_state,
    _synthesize_extremal_reject_state,
    _validate_checkable_depths,
    compute_max_safe_batch_from_state,
    evaluate_certified_depth_decision,
    simulate_serial_certified_path,
)
from .stopping_theory import _make_trace, _validate_checkpoints


def _build_virtual_two_cluster_state(
    *,
    k: int,
    horizon: int,
    w1: float,
    w2: float,
    slot2_distinct_family: bool,
) -> PrefixState | None:
    """Build synthetic PrefixState matching (k, w1, w2) under worst-case tie/het relaxations."""
    if k == 0:
        return None
    w1_v = max(0.0, float(w1))
    w2_v = max(0.0, float(w2))
    masses: list[tuple[str, float]] = [("__A__", w1_v)]
    if w2_v > 0.0:
        masses.append(("__B__", w2_v))

    if k == 1:
        # Even if w1==0, a valid leader at slot 1 allows slot 2 het agreement when het=True.
        return PrefixState(
            k=1,
            horizon=horizon,
            remaining=horizon - 1,
            masses=tuple(masses),
            leader="__A__",
            w1=w1_v,
            runner_up="__B__" if w2_v > 0.0 else None,
            w2=w2_v,
            runner_up_earlier=False,
            valid_mask=(True,),
            family_tags=("A",),
            k2_both_valid=False,
            k2_same_answer=False,
            k2_distinct_families=False,
            k2_het_agree=False,
            cum_tokens=0.0,
            cum_usd=None,
        )

    # For k >= 2, set k2_het_agree = True when slot2_distinct_family is allowed so we never
    # miss an earlier-halting heterogeneous prefix with identical (k, w1, w2).
    k2_het = bool(slot2_distinct_family)
    fam_tags = ("A", "B" if k2_het else "A") + ("A",) * (k - 2)
    return PrefixState(
        k=k,
        horizon=horizon,
        remaining=horizon - k,
        masses=tuple(masses),
        leader="__A__",
        w1=w1_v,
        runner_up="__B__" if w2_v > 0.0 else None,
        w2=w2_v,
        runner_up_earlier=False,
        valid_mask=(True,) * k,
        family_tags=fam_tags,
        k2_both_valid=True,
        k2_same_answer=True,
        k2_distinct_families=k2_het,
        k2_het_agree=k2_het,
        cum_tokens=0.0,
        cum_usd=None,
    )


def _scan_earliest_stop_for_virtual_state(
    prefix: PrefixState | None,
    *,
    k: int,
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    d_cps: tuple[int, ...],
    max_batch_size: int,
    slot2_distinct_family: bool,
    exact_tie_aware: bool,
) -> dict[str, Any]:
    """Scan depths t > k directly without short-circuiting if virtual prefix stops at k."""
    t_min = horizon
    first_reason = "horizon"
    r_rej_depth: int | None = None
    r_acc_depth: int | None = None

    for t in d_cps:
        if t <= k:
            continue
        if t == horizon:
            t_min = horizon
            first_reason = "horizon"
            break

        st_rej = _synthesize_extremal_reject_state(prefix, horizon=horizon, target_t=t)
        dec_rej = evaluate_certified_depth_decision(
            st_rej, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
        )
        rej_stops = dec_rej["action"] != "continue"

        st_acc, _, _ = _synthesize_extremal_accept_state(
            prefix, horizon=horizon, target_t=t, slot2_distinct_family=bool(slot2_distinct_family)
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
            elif acc_stops:
                first_reason = "reachable_accept" if dec_acc["action"] == "accept" else "reachable_reject"
            else:
                first_reason = "reachable_accept"
            break

    unclipped = int(t_min - k)
    b_safe = min(int(max_batch_size), max(1, unclipped))
    reason = "batch_cap" if int(max_batch_size) < unclipped else first_reason
    return {
        "k": int(k),
        "horizon": int(horizon),
        "t_min": int(t_min),
        "b_safe": int(b_safe),
        "unclipped_safe_batch": int(unclipped),
        "binding_reason": str(reason),
        "r_rej_stop_depth": r_rej_depth,
        "r_acc_stop_depth": r_acc_depth,
    }


def compute_level0_protocol_safe_batch(
    k: int,
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    slot2_distinct_family: bool | None = None,
    exact_tie_aware: bool = False,
    static_base_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Level 0 (I_0 = {k}): Protocol-safe static batch size using depth k and (C, D) only."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    k_int = _require_strict_int(k, "k", min_value=0)
    if k_int >= h:
        raise ValueError(f"k={k_int} must be < horizon={h}")
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    s2_het = bool(parent_policy.het_tier1_agree) if slot2_distinct_family is None else bool(slot2_distinct_family)

    base = (
        static_base_info
        if static_base_info is not None
        else compute_protocol_safe_static_schedule(
            h,
            parent_policy,
            config,
            checkable_depths=d_cps,
            max_batch_size=h,
            slot2_distinct_family=s2_het,
            exact_tie_aware=exact_tie_aware,
        )
    )
    entry = base["per_depth_safe_step"][k_int]
    unclipped = int(entry["unclipped_safe_step"])
    t_wc = int(entry.get("t_wc", k_int + unclipped))
    b_safe = min(b_cap, max(1, unclipped))
    return {
        "k": k_int,
        "horizon": h,
        "t_min": t_wc,
        "b_safe": int(b_safe),
        "unclipped_safe_batch": unclipped,
        "binding_reason": "batch_cap" if b_cap < unclipped else str(entry.get("binding_reason", "static_wc")),
    }


def compute_level1a_threshold_only_batch(
    k: int,
    w1: float,
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    exact_tie_aware: bool = False,
) -> dict[str, Any]:
    """Level 1a: Threshold-only safe bound ignoring lead-gap, lock, +1 denom, and het gates."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    k_int = _require_strict_int(k, "k", min_value=0)
    if k_int >= h:
        raise ValueError(f"k={k_int} must be < horizon={h}")
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    p_cps = _validate_checkpoints(parent_policy.checkpoints, h)

    eff_cfg = _effective_config(config, exact_tie_aware=exact_tie_aware)
    pe = float(eff_cfg.prune_eps)
    tau = float(eff_cfg.tau)
    m = float(parent_policy.shrink_m)
    h_denom = float(h) + m
    w1_v = max(0.0, float(w1))
    pname = parent_policy.name
    can_early_reject = pname != "P_no_early_reject"

    t_min = h
    reason = "horizon"
    for t in d_cps:
        if t <= k_int:
            continue
        if t == h:
            t_min = h
            reason = "horizon"
            break
        s = t - k_int
        w1_max = w1_v + float(s)

        rej_reach = can_early_reject and (((w1_v + float(h - t)) / h_denom) < (tau - pe))
        if pname in ("P", "P_no_early_reject", "S", "S_lead_gap_only", "S_denom_only"):
            if t in p_cps:
                acc_denom = float(t) + m
            else:
                c_next = min(c for c in p_cps if c > t)
                acc_denom = float(c_next) + m
        elif pname in ("Exact_Stop", "Full"):
            acc_denom = h_denom
        elif pname == "K2_then_Exact_Stop":
            acc_denom = (2.0 + m) if (t <= 2 and 2 in p_cps) else h_denom
        else:
            raise ValueError(f"Unsupported policy name {pname!r}")

        acc_reach = (pname != "Reject_Only") and ((w1_max / acc_denom) >= tau)

        if rej_reach or acc_reach:
            t_min = int(t)
            reason = "reachable_reject" if rej_reach else "reachable_accept"
            break

    unclipped = int(t_min - k_int)
    b_safe = min(b_cap, max(1, unclipped))
    return {
        "k": k_int,
        "horizon": h,
        "t_min": int(t_min),
        "b_safe": int(b_safe),
        "unclipped_safe_batch": unclipped,
        "binding_reason": "batch_cap" if b_cap < unclipped else reason,
    }


def _min_alive_w2_at_k(
    k: int,
    w1: float,
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    d_cps: tuple[int, ...],
    *,
    exact_tie_aware: bool,
) -> float:
    """Return tight lower bound on W2 needed so some prefix with (k, w1) has not halted at <= k."""
    if k <= 0 or k not in d_cps:
        return 0.0
    p_cps = parent_policy.checkpoints
    eff_cfg = _effective_config(config, exact_tie_aware=exact_tie_aware)
    pe = float(eff_cfg.prune_eps)
    ge = float(eff_cfg.gap_eps)
    de = float(eff_cfg.denom_eps)
    tau = float(eff_cfg.tau)
    m = float(parent_policy.shrink_m)
    h_denom = float(horizon) + m
    w1_v = max(0.0, float(w1))
    pname = parent_policy.name
    r = float(horizon - k)
    het = bool(parent_policy.het_tier1_agree)

    if pname in ("Full", "Reject_Only"):
        return 0.0

    # At k == 2 with het=True, a same-family slot-2 prefix (k2_het_agree=False) prevents early
    # accept for P, S, K2_then_Exact_Stop while allowing W2=0!
    if k == 2 and het and pname in ("P", "P_no_early_reject", "S", "S_lead_gap_only", "S_denom_only", "K2_then_Exact_Stop"):
        if pname != "K2_then_Exact_Stop":
            return 0.0
        # For K2_then_Exact_Stop at k==2, Exact_Stop terminal lock still holds if k2_het_agree is False.
        if (w1_v / h_denom) >= tau and w1_v >= (r - pe):
            return max(0.0, min(w1_v, w1_v - r - pe))
        return 0.0

    w2_lb = 0.0
    if pname in ("Exact_Stop", "K2_then_Exact_Stop"):
        # Note: if k==1 and 2 in p_cps and not het, certifying d=2 can fire at k=1; checked by k==1 in D.
        if (
            k == 1
            and pname == "K2_then_Exact_Stop"
            and (2 in p_cps)
            and (not het)
            and (w1_v / (2.0 + m)) >= tau
            and w1_v >= (1.0 - ge)
        ):
            w2_lb = max(w2_lb, w1_v - 1.0 - ge)
        if (w1_v / h_denom) >= tau and w1_v >= (r - pe):
            w2_lb = max(w2_lb, w1_v - r - pe)
    elif pname in ("P", "P_no_early_reject"):
        if k in p_cps:
            if (w1_v / (float(k) + m)) >= tau:
                # At parent checkpoint k in C (k != 2 or not het), P fires regardless of W2 -> cannot be alive,
                # return 0.0 safely so caller stays valid if reached via unusual schedule.
                return 0.0
        else:
            c_next = min(c for c in p_cps if c > k)
            if c_next == horizon or (c_next == 2 and het):
                if (w1_v / h_denom) >= tau:
                    need = w1_v - r if exact_tie_aware else (w1_v - r - ge)
                    w2_lb = max(w2_lb, need)
            else:
                d_step = float(c_next - k)
                if (w1_v / (float(c_next) + m)) >= tau:
                    need = w1_v - d_step if exact_tie_aware else (w1_v - d_step - ge)
                    w2_lb = max(w2_lb, need)
    elif pname == "S":
        gap_guard = max(pe, 2.0 * ge + 1e-12)
        if k in p_cps:
            if (w1_v / (float(k) + 1.0 + m)) >= (tau + de):
                w2_lb = max(w2_lb, w1_v - (1.0 if exact_tie_aware else (1.0 + ge)))
        else:
            c_next = min(c for c in p_cps if c > k)
            if (w1_v / h_denom) >= tau:
                need_term = w1_v - r if exact_tie_aware else (w1_v - r - gap_guard)
                w2_lb = max(w2_lb, need_term)
            if c_next < horizon and not (c_next == 2 and het):
                d_step = float(c_next - k)
                if (w1_v / (float(c_next) + 1.0 + m)) >= (tau + de):
                    gap_req = d_step + 1.0 if exact_tie_aware else (d_step + 1.0 + 2.0 * ge + 1e-12)
                    w2_lb = max(w2_lb, w1_v - gap_req)
    return max(0.0, min(w1_v, float(w2_lb)))


def compute_level1b_minimax_leader_only_batch(
    k: int,
    w1: float,
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    slot2_distinct_family: bool = True,
    exact_tie_aware: bool = False,
    use_alive_w2_lb: bool = True,
) -> dict[str, Any]:
    """Level 1b (I_1* = {k, W_1}): Minimax leader-only safe bound over alive states."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    k_int = _require_strict_int(k, "k", min_value=0)
    if k_int >= h:
        raise ValueError(f"k={k_int} must be < horizon={h}")
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    s2_het = bool(parent_policy.het_tier1_agree) if slot2_distinct_family is None else bool(slot2_distinct_family)

    w2_lb = (
        _min_alive_w2_at_k(k_int, w1, h, parent_policy, config, d_cps, exact_tie_aware=exact_tie_aware)
        if use_alive_w2_lb
        else 0.0
    )
    # Note: for k==1, even when slot2_distinct_family=True, _synthesize_extremal_accept_state can
    # use slot2_distinct_family to trigger earliest k=2 accept; passing s2_het preserves safety.
    virt_prefix = _build_virtual_two_cluster_state(
        k=k_int,
        horizon=h,
        w1=w1,
        w2=w2_lb,
        slot2_distinct_family=s2_het,
    )
    res = _scan_earliest_stop_for_virtual_state(
        virt_prefix,
        k=k_int,
        horizon=h,
        parent_policy=parent_policy,
        config=config,
        d_cps=d_cps,
        max_batch_size=b_cap,
        slot2_distinct_family=s2_het,
        exact_tie_aware=exact_tie_aware,
    )
    res["w2_lb_used"] = float(w2_lb)
    return res


def compute_level2_top2_only_batch(
    k: int,
    w1: float,
    w2: float,
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    slot2_distinct_family: bool = True,
    exact_tie_aware: bool = False,
) -> dict[str, Any]:
    """Level 2 (I_2* = {k, W_1, W_2}): Safe bound ignoring tie-order, weight fragmentation, and k=1 het tags."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    k_int = _require_strict_int(k, "k", min_value=0)
    if k_int >= h:
        raise ValueError(f"k={k_int} must be < horizon={h}")
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    s2_het = bool(parent_policy.het_tier1_agree) if slot2_distinct_family is None else bool(slot2_distinct_family)

    virt_prefix = _build_virtual_two_cluster_state(
        k=k_int,
        horizon=h,
        w1=w1,
        w2=w2,
        slot2_distinct_family=s2_het,
    )
    return _scan_earliest_stop_for_virtual_state(
        virt_prefix,
        k=k_int,
        horizon=h,
        parent_policy=parent_policy,
        config=config,
        d_cps=d_cps,
        max_batch_size=b_cap,
        slot2_distinct_family=s2_het,
        exact_tie_aware=exact_tie_aware,
    )


def _execute_scheduler_path(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    d_cps: tuple[int, ...],
    max_batch_size: int,
    batch_fn: Callable[[int, PrefixState | None], int],
    exact_tie_aware: bool,
    cluster_mode: str,
    angle_mode: str,
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None,
    trace_latency_fn: Callable[[Mapping[str, Any]], float],
    precomputed_states: Mapping[int, PrefixState] | None,
    allow_overshoot: bool,
    serial_k: int | None = None,
) -> dict[str, Any]:
    """Run any causal batch_fn(k, prefix_state) along a single path, charging overshoot if any."""
    h = int(parent_policy.horizon)
    d_set = set(d_cps)
    k = 0
    prefix_state: PrefixState | None = None
    observed_traces: list[dict[str, Any]] = []
    observed_weights: list[float] = []
    batch_sizes: list[int] = []
    batch_wait_s = 0.0

    while k < h:
        if k > 0:
            if precomputed_states is not None:
                prefix_state = precomputed_states[k]
            else:
                prefix_state = build_prefix_state(
                    observed_traces,
                    observed_weights,
                    horizon=h,
                    k=k,
                    cluster_mode=cluster_mode,
                    angle_mode=angle_mode,
                    trace_cost_fn=trace_cost_fn,
                )

        b = int(batch_fn(k, prefix_state))
        if b < 1:
            raise AssertionError(f"Batch size b={b} < 1 at k={k}")
        k_next = min(h, k + b)
        b_actual = k_next - k
        revealed = sanitize_prefix_traces(traces[k:k_next], b_actual)
        observed_traces.extend(revealed)
        observed_weights.extend(float(w) for w in weights[k:k_next])
        batch_sizes.append(b_actual)
        batch_wait_s += max(float(trace_latency_fn(tr)) for tr in revealed)

        # Find earliest serial decision inside (k, k_next]
        halted_dec: dict[str, Any] | None = None
        halted_d: int | None = None
        for d in d_cps:
            if k < d <= k_next:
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
                    st_d,
                    parent_policy,
                    config,
                    checkable_depths=d_cps,
                    exact_tie_aware=exact_tie_aware,
                )
                if dec["action"] != "continue":
                    halted_dec = dec
                    halted_d = int(d)
                    break

        if halted_dec is not None and halted_d is not None:
            if not allow_overshoot and halted_d < k_next:
                raise AssertionError(
                    f"Zero-overshoot scheduler overshot halt at d={halted_d} inside ({k}, {k_next}]"
                )
            st_end = _get_prefix_state_at_k(
                traces,
                weights,
                k_next,
                h,
                cluster_mode=cluster_mode,
                angle_mode=angle_mode,
                trace_cost_fn=trace_cost_fn,
                precomputed_states=precomputed_states,
            )
            extra_calls = int(k_next - halted_d)
            if serial_k is not None and halted_d != serial_k:
                raise AssertionError(f"Halt depth {halted_d} != serial {serial_k}")
            return {
                "accepted": halted_dec["action"] == "accept",
                "canonical_answer": halted_dec["canonical_answer"],
                "exit_reason": halted_dec["exit_reason"],
                "k_used": halted_d,
                "calls_dispatched": int(k_next),
                "extra_calls": extra_calls,
                "overshot": bool(extra_calls > 0),
                "n_rounds": len(batch_sizes),
                "batch_sizes": tuple(batch_sizes),
                "cum_tokens": float(st_end.cum_tokens),
                "cum_usd": st_end.cum_usd,
                "batch_wait_s": float(batch_wait_s),
                "padded_slot_accessed": any(bool(tr.get("_is_replay_pad")) for tr in traces[:k_next]),
            }

        k = k_next
        if k in d_set and k == h:
            break

    raise AssertionError(f"Scheduler failed to terminate by horizon={h}")


def simulate_information_lattice_path(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    slot2_distinct_family: bool | None = None,
    exact_tie_aware: bool = False,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    trace_latency_fn: Callable[[Mapping[str, Any]], float] | None = None,
    precomputed_states: Mapping[int, PrefixState] | None = None,
    static_base_info: Mapping[str, Any] | None = None,
    record_step_trace: bool = False,
) -> dict[str, Any]:
    """Run Serial, Naive, and Levels 0/1a/1b/2/3 on one path, verifying 0 overshoot & 0 mismatch."""
    h = int(parent_policy.horizon)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    s2_het = bool(parent_policy.het_tier1_agree) if slot2_distinct_family is None else bool(slot2_distinct_family)
    lat_fn = trace_latency_fn if trace_latency_fn is not None else _default_trace_latency_s

    base = (
        static_base_info
        if static_base_info is not None
        else compute_protocol_safe_static_schedule(
            h,
            parent_policy,
            config,
            checkable_depths=d_cps,
            max_batch_size=h,
            slot2_distinct_family=s2_het,
            exact_tie_aware=exact_tie_aware,
        )
    )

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
        trace_latency_fn=lat_fn,
        precomputed_states=precomputed_states,
    )
    k_ser = int(ser["k_used"])

    step_records: list[dict[str, Any]] = []

    def _b_naive(k: int, st: PrefixState | None) -> int:
        w1_v = 0.0 if st is None else float(st.w1)
        return compute_naive_binary_counting_batch(
            k,
            w1_v,
            horizon=h,
            tau=float(config.tau),
            max_batch_size=b_cap,
            shrink_m=float(parent_policy.shrink_m),
        )

    def _b_l0(k: int, _st: PrefixState | None) -> int:
        return compute_level0_protocol_safe_batch(
            k,
            h,
            parent_policy,
            config,
            checkable_depths=d_cps,
            max_batch_size=b_cap,
            slot2_distinct_family=s2_het,
            exact_tie_aware=exact_tie_aware,
            static_base_info=base,
        )["b_safe"]

    def _b_l1a(k: int, st: PrefixState | None) -> int:
        w1_v = 0.0 if st is None else float(st.w1)
        return compute_level1a_threshold_only_batch(
            k,
            w1_v,
            h,
            parent_policy,
            config,
            checkable_depths=d_cps,
            max_batch_size=b_cap,
            exact_tie_aware=exact_tie_aware,
        )["b_safe"]

    def _b_l1b(k: int, st: PrefixState | None) -> int:
        w1_v = 0.0 if st is None else float(st.w1)
        return compute_level1b_minimax_leader_only_batch(
            k,
            w1_v,
            h,
            parent_policy,
            config,
            checkable_depths=d_cps,
            max_batch_size=b_cap,
            slot2_distinct_family=s2_het,
            exact_tie_aware=exact_tie_aware,
        )["b_safe"]

    def _b_l2(k: int, st: PrefixState | None) -> int:
        w1_v = 0.0 if st is None else float(st.w1)
        w2_v = 0.0 if st is None else float(st.w2)
        return compute_level2_top2_only_batch(
            k,
            w1_v,
            w2_v,
            h,
            parent_policy,
            config,
            checkable_depths=d_cps,
            max_batch_size=b_cap,
            slot2_distinct_family=s2_het,
            exact_tie_aware=exact_tie_aware,
        )["b_safe"]

    def _b_l3(k: int, st: PrefixState | None) -> int:
        b3 = int(
            compute_max_safe_batch_from_state(
                st,
                h,
                parent_policy,
                config,
                checkable_depths=d_cps,
                max_batch_size=b_cap,
                slot2_distinct_family=s2_het,
                exact_tie_aware=exact_tie_aware,
                include_witness=False,
            )["b_star"]
        )
        if record_step_trace:
            w1_v = 0.0 if st is None else float(st.w1)
            w2_v = 0.0 if st is None else float(st.w2)
            b0 = _b_l0(k, st)
            b1a = _b_l1a(k, st)
            b1b = _b_l1b(k, st)
            b2 = _b_l2(k, st)
            bn = _b_naive(k, st)
            if not (b0 <= b1b <= b2 <= b3 and b1a <= b1b):
                raise AssertionError(
                    f"Information lattice monotonicity broken at k={k}, w1={w1_v}, w2={w2_v}: "
                    f"L0={b0}, L1a={b1a}, L1b={b1b}, L2={b2}, L3={b3}"
                )
            step_records.append(
                {
                    "k": k,
                    "w1": w1_v,
                    "w2": w2_v,
                    "ratio": (w2_v / w1_v) if w1_v > 1e-12 else 0.0,
                    "b_l0": b0,
                    "b_l1a": b1a,
                    "b_l1b": b1b,
                    "b_l2": b2,
                    "b_l3": b3,
                    "b_naive": bn,
                }
            )
        return b3

    schedulers = {
        "naive_binary": (_b_naive, True),
        "level0_static": (_b_l0, False),
        "level1a_thr_only": (_b_l1a, False),
        "level1b_leader_only": (_b_l1b, False),
        "level2_top2": (_b_l2, False),
        "level3_bstar": (_b_l3, False),
    }

    outcomes: dict[str, dict[str, Any]] = {}
    for name, (bfn, allow_ov) in schedulers.items():
        res = _execute_scheduler_path(
            traces,
            weights,
            parent_policy,
            config,
            d_cps=d_cps,
            max_batch_size=b_cap,
            batch_fn=bfn,
            exact_tie_aware=exact_tie_aware,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            trace_cost_fn=trace_cost_fn,
            trace_latency_fn=lat_fn,
            precomputed_states=precomputed_states,
            allow_overshoot=allow_ov,
            serial_k=k_ser,
        )
        if (
            bool(res["accepted"]) != bool(ser["accepted"])
            or res["canonical_answer"] != ser["canonical_answer"]
            or int(res["k_used"]) != k_ser
        ):
            raise AssertionError(f"Decision mismatch for {name}: {res} vs serial {ser}")
        if not allow_ov and int(res["extra_calls"]) != 0:
            raise AssertionError(f"Overshoot violation for {name}: extra_calls={res['extra_calls']}")
        outcomes[name] = res

    return {
        "serial": ser,
        "outcomes": outcomes,
        "step_records": step_records,
    }


def _interleave_nonhalting_prefix(
    n_slots: int,
    counts: Sequence[tuple[str, int]],
    parent_policy: PolicySpec,
    config: DecisionConfig,
    d_cps: tuple[int, ...],
    *,
    exact_tie_aware: bool = False,
) -> tuple[list[dict[str, Any]], list[float], PrefixState]:
    """Construct an explicit trace ordering realizing ``counts`` that never halts at d <= n_slots."""
    rem = {cand: int(cnt) for cand, cnt in counts}
    if sum(rem.values()) != n_slots:
        raise ValueError(f"Sum of counts {sum(rem.values())} != n_slots={n_slots}")
    d_set = set(d_cps)
    h = int(parent_policy.horizon)
    tau = float(config.tau)
    m = float(parent_policy.shrink_m)

    # Order with non-leader/minority candidates sprinkled early enough so w1 stays balanced,
    # while checking every depth d <= n_slots does not halt.
    order = [cand for cand, _ in counts]
    cur_masses = {cand: 0 for cand, _ in counts}
    traces: list[dict[str, Any]] = []
    weights: list[float] = []

    for step in range(1, n_slots + 1):
        # Pick valid remaining candidate minimizing current count (break ties later in list to keep leader balanced).
        avail = [c for c in order if rem[c] > 0]
        # Prefer balancing candidates, ensuring if k=2 het=True we avoid k2_het_agree on first 2 slots if needed.
        if step == 2 and parent_policy.het_tier1_agree and len(avail) > 1 and traces[0]["extracted_answer"] in avail:
            # Prefer a different answer at slot 2 to avoid triggering k=2 het_agree early exit.
            diff = [c for c in avail if c != traces[0]["extracted_answer"]]
            pick = min(diff, key=lambda c: (cur_masses[c], -rem[c]))
        else:
            # Pick candidate with smallest current mass (so leader doesn't pull ahead prematurely)
            # unless remaining leader mass is needed to survive reject threshold.
            need_surv = max(0.0, tau * (float(h) + m) - float(h - step) + 1e-4)
            lead_now = max(cur_masses.values())
            if lead_now < need_surv:
                pick = max(avail, key=lambda c: (cur_masses[c], rem[c]))
            else:
                pick = min(avail, key=lambda c: (cur_masses[c], -rem[c]))

        rem[pick] -= 1
        cur_masses[pick] += 1
        side = "B" if (step == 2 and parent_policy.het_tier1_agree and pick == traces[0]["extracted_answer"]) else "A"
        traces.append(_make_trace(pick, side=side))
        weights.append(1.0)

        if step in d_set:
            st_step = build_prefix_state(traces, weights, horizon=h, k=step, cluster_mode="legacy")
            dec = evaluate_certified_depth_decision(
                st_step, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
            )
            if dec["action"] != "continue":
                raise AssertionError(
                    f"Constructed prefix halted early at step={step} for counts={counts}: {dec}"
                )

    st_final = build_prefix_state(traces, weights, horizon=h, k=n_slots, cluster_mode="legacy")
    return traces, weights, st_final


def build_proposition1_indistinguishability_witnesses() -> dict[str, Any]:
    """Construct & verify Proposition 1 indistinguishable (k, W_1) prefix pairs."""
    witnesses: list[dict[str, Any]] = []

    # Witness 1 (Plan specification): S((2,4,6,12,18,24,32), H=32, tau=0.45, B=8, k=23, W1=11)
    # h^(1) = (11, 10, 2) -> b*=1; h^(2) = (11, 11, 1) -> b*=5 (gap = 4 slots)
    pol_s = PolicySpec("S", (2, 4, 6, 12, 18, 24, 32), 32, het_tier1_agree=True, shrink_m=1.0)
    cfg_s = DecisionConfig(tau=0.45)
    d_32 = tuple(range(2, 33))
    _, _, st_s1 = _interleave_nonhalting_prefix(
        23, [("A", 11), ("B", 10), ("C", 2)], pol_s, cfg_s, d_32
    )
    _, _, st_s2 = _interleave_nonhalting_prefix(
        23, [("A", 11), ("B", 11), ("C", 1)], pol_s, cfg_s, d_32
    )
    b_s1 = compute_max_safe_batch_from_state(st_s1, 32, pol_s, cfg_s, checkable_depths=d_32, max_batch_size=8)
    b_s2 = compute_max_safe_batch_from_state(st_s2, 32, pol_s, cfg_s, checkable_depths=d_32, max_batch_size=8)
    b_l1b_s = compute_level1b_minimax_leader_only_batch(23, 11.0, 32, pol_s, cfg_s, checkable_depths=d_32, max_batch_size=8)
    assert b_s1["b_star"] == 1 and b_s2["b_star"] == 5 and b_l1b_s["b_safe"] <= 1
    witnesses.append(
        {
            "name": "S_sparse32_tau0.45_k23_W11",
            "policy": "S",
            "checkpoints": list(pol_s.checkpoints),
            "horizon": 32,
            "tau": 0.45,
            "B": 8,
            "k": 23,
            "w1": 11.0,
            "h1_counts": {"A": 11, "B": 10, "C": 2},
            "h1_b_star": int(b_s1["b_star"]),
            "h1_t_min": int(b_s1["t_min"]),
            "h2_counts": {"A": 11, "B": 11, "C": 1},
            "h2_b_star": int(b_s2["b_star"]),
            "h2_t_min": int(b_s2["t_min"]),
            "slot_loss": int(b_s2["b_star"] - b_s1["b_star"]),
            "level1b_b_safe": int(b_l1b_s["b_safe"]),
            "verified": True,
        }
    )

    # Witness 2: Exact_Stop(H=32, tau=0.35, B=8, k=21, W1=11)
    # h^(1)=(A:11, R0..R9:1) has W2=1 -> b*=1; h^(2)=(A:11, B:10) has W2=10 -> b*=5 (slot loss = 4)
    pol_ex = PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True, shrink_m=1.0)
    cfg_ex = DecisionConfig(tau=0.35)
    _, _, st_e1 = _interleave_nonhalting_prefix(
        21, [("A", 11)] + [(f"R{i}", 1) for i in range(10)], pol_ex, cfg_ex, d_32
    )
    _, _, st_e2 = _interleave_nonhalting_prefix(
        21, [("A", 11), ("B", 10)], pol_ex, cfg_ex, d_32
    )
    b_e1 = compute_max_safe_batch_from_state(st_e1, 32, pol_ex, cfg_ex, checkable_depths=d_32, max_batch_size=8)
    b_e2 = compute_max_safe_batch_from_state(st_e2, 32, pol_ex, cfg_ex, checkable_depths=d_32, max_batch_size=8)
    b_l1b_e = compute_level1b_minimax_leader_only_batch(21, 11.0, 32, pol_ex, cfg_ex, checkable_depths=d_32, max_batch_size=8)
    assert b_e1["b_star"] == 1 and b_e2["b_star"] == 6 and b_l1b_e["b_safe"] <= 1
    witnesses.append(
        {
            "name": "ExactStop_32_tau0.35_k21_W11",
            "policy": "Exact_Stop",
            "checkpoints": list(pol_ex.checkpoints),
            "horizon": 32,
            "tau": 0.35,
            "B": 8,
            "k": 21,
            "w1": 11.0,
            "h1_counts": {"A": 11, "singletons_10": 10},
            "h1_b_star": int(b_e1["b_star"]),
            "h1_t_min": int(b_e1["t_min"]),
            "h2_counts": {"A": 11, "B": 10},
            "h2_b_star": int(b_e2["b_star"]),
            "h2_t_min": int(b_e2["t_min"]),
            "slot_loss": int(b_e2["b_star"] - b_e1["b_star"]),
            "level1b_b_safe": int(b_l1b_e["b_safe"]),
            "verified": True,
        }
    )

    # Witness 3: H=8 S((2,4,6,8), tau=0.35, B=4, k=5, W1=2):
    # (2, 1, 1, 1) has W2=1 -> b*=1 vs (2, 2, 1) has W2=2 -> b*=2 (slot loss = 1)
    pol_s8 = PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0)
    cfg_s8 = DecisionConfig(tau=0.35)
    d_8 = (2, 3, 4, 5, 6, 7, 8)
    _, _, st_8a = _interleave_nonhalting_prefix(5, [("A", 2), ("C", 1), ("D", 1), ("E", 1)], pol_s8, cfg_s8, d_8)
    _, _, st_8b = _interleave_nonhalting_prefix(5, [("A", 2), ("B", 2), ("C", 1)], pol_s8, cfg_s8, d_8)
    b_8a = compute_max_safe_batch_from_state(st_8a, 8, pol_s8, cfg_s8, checkable_depths=d_8, max_batch_size=4)
    b_8b = compute_max_safe_batch_from_state(st_8b, 8, pol_s8, cfg_s8, checkable_depths=d_8, max_batch_size=4)
    b_l1b_8 = compute_level1b_minimax_leader_only_batch(5, 2.0, 8, pol_s8, cfg_s8, checkable_depths=d_8, max_batch_size=4)
    assert b_8a["b_star"] == 1 and b_8b["b_star"] == 2 and b_l1b_8["b_safe"] <= 1
    witnesses.append(
        {
            "name": "S_8_tau0.35_k5_W2",
            "policy": "S",
            "checkpoints": [2, 4, 6, 8],
            "horizon": 8,
            "tau": 0.35,
            "B": 4,
            "k": 5,
            "w1": 2.0,
            "h1_counts": {"A": 2, "C": 1, "D": 1, "E": 1},
            "h1_b_star": int(b_8a["b_star"]),
            "h1_t_min": int(b_8a["t_min"]),
            "h2_counts": {"A": 2, "B": 2, "C": 1},
            "h2_b_star": int(b_8b["b_star"]),
            "h2_t_min": int(b_8b["t_min"]),
            "slot_loss": int(b_8b["b_star"] - b_8a["b_star"]),
            "level1b_b_safe": int(b_l1b_8["b_safe"]),
            "verified": True,
        }
    )

    return {
        "n_witnesses": len(witnesses),
        "all_verified": all(w["verified"] for w in witnesses),
        "witnesses": witnesses,
    }


def verify_proposition2_competitive_boost_monotonicity(
    horizons: Sequence[int] = (6, 8, 16, 32),
    taus: Sequence[float] = (0.20, 0.35, 0.45, 0.55),
    batch_caps: Sequence[int] = (4, 8),
) -> dict[str, Any]:
    """Verify Proposition 2: for fixed alive (k, W_1), b*(h_k) is monotonically non-decreasing in W_2."""
    total_pairs_checked = 0
    strict_boost_pairs = 0
    monotonicity_violations = 0
    max_boost = 0
    sample_boosts: list[dict[str, Any]] = []

    for h in horizons:
        d_cps = tuple(range(2, h + 1))
        even_cps = tuple(range(2, h + 1, 2))
        pol_specs: list[tuple[str, tuple[int, ...], bool]] = [
            ("Exact_Stop", even_cps, True),
            ("P", even_cps, True),
            ("S", even_cps, True),
            ("K2_then_Exact_Stop", even_cps, True),
        ]
        if h == 32:
            pol_specs.append(("S", (2, 4, 6, 12, 18, 24, 32), True))
            pol_specs.append(("P", (4, 8, 16, 32), False))

        # Sample representative depths k to keep runtime fast while covering full horizon geometry
        k_vals = list(range(2, h)) if h <= 8 else sorted({2, 4, 6, h // 4, h // 2, (3 * h) // 4, h - 2, h - 1})
        k_vals = [kv for kv in k_vals if 2 <= kv < h]

        for pname, p_cps, het in pol_specs:
            pol = PolicySpec(pname, p_cps, h, het_tier1_agree=het, shrink_m=1.0)
            for tau in taus:
                cfg = DecisionConfig(tau=float(tau))
                for b_cap in batch_caps:
                    if b_cap > h:
                        continue
                    for k in k_vals:
                        w1_cands = sorted({round(v, 2) for v in (0.0, 1.0, k * 0.25, k * 0.4, k * 0.5, k * 0.75) if 0.0 < v <= k})
                        for w1 in w1_cands:
                            n1 = math.ceil(w1 - 1e-12)
                            w2_max = min(w1, float(k - n1))
                            if w2_max < 0.0:
                                continue
                            # Include integers and half-integers
                            w2_grid = sorted({round(x * 0.5, 2) for x in range(int(2 * w2_max) + 1) if x * 0.5 <= w2_max + 1e-9})
                            alive_bs: list[tuple[float, int]] = []
                            for w2 in w2_grid:
                                st = _build_virtual_two_cluster_state(
                                    k=k, horizon=h, w1=w1, w2=w2, slot2_distinct_family=het
                                )
                                assert st is not None
                                # Only test states that are genuinely alive at depth k (if k in D)
                                if k in d_cps:
                                    dec = evaluate_certified_depth_decision(st, pol, cfg, checkable_depths=d_cps)
                                    if dec["action"] != "continue":
                                        continue
                                b_val = int(
                                    compute_max_safe_batch_from_state(
                                        st, h, pol, cfg, checkable_depths=d_cps, max_batch_size=b_cap, slot2_distinct_family=het, include_witness=False
                                    )["b_star"]
                                )
                                alive_bs.append((w2, b_val))

                            if len(alive_bs) >= 2:
                                total_pairs_checked += 1
                                for idx in range(len(alive_bs) - 1):
                                    w2_lo, b_lo = alive_bs[idx]
                                    w2_hi, b_hi = alive_bs[idx + 1]
                                    if b_hi < b_lo:
                                        monotonicity_violations += 1
                                    elif b_hi > b_lo:
                                        boost = alive_bs[-1][1] - alive_bs[0][1]
                                        strict_boost_pairs += 1
                                        max_boost = max(max_boost, boost)
                                        if len(sample_boosts) < 8:
                                            sample_boosts.append(
                                                {
                                                    "H": h,
                                                    "policy": pname,
                                                    "tau": tau,
                                                    "B": b_cap,
                                                    "k": k,
                                                    "w1": w1,
                                                    "w2_lo": w2_lo,
                                                    "b_lo": b_lo,
                                                    "w2_hi": w2_hi,
                                                    "b_hi": b_hi,
                                                }
                                            )
                                        break

    if monotonicity_violations > 0:
        raise AssertionError(f"Proposition 2 monotonicity violated {monotonicity_violations} times")

    return {
        "total_k_w1_slices_checked": total_pairs_checked,
        "strict_competitive_boost_slices": strict_boost_pairs,
        "strict_boost_rate": round(strict_boost_pairs / max(1, total_pairs_checked), 4),
        "max_competitive_boost_slots": int(max_boost),
        "monotonicity_violations": monotonicity_violations,
        "sample_boosts": sample_boosts,
    }


def verify_information_lattice_h_le_6_oracle(*, max_horizon: int = 6) -> dict[str, Any]:
    """Exhaustively verify lattice partial order and 0 overshoot on H<=6 suffix trees."""
    cases: list[tuple[str, int, tuple[int, ...], tuple[int, ...], list[tuple[str | None, float, str]], float, int]] = [
        ("H4_k0_Exact", 4, (2, 4), (2, 3, 4), [], 0.35, 4),
        ("H4_k0_S", 4, (2, 4), (2, 3, 4), [], 0.40, 4),
        ("H4_k1_zero_valid", 4, (2, 4), (2, 3, 4), [("A", 0.0, "A")], 0.30, 3),
        ("H4_k1_valid", 4, (2, 4), (2, 3, 4), [("A", 1.0, "A")], 0.40, 3),
        ("H5_k2_tie", 5, (2, 4, 5), (2, 3, 4, 5), [("A", 0.5, "A"), ("B", 0.5, "B")], 0.35, 3),
        ("H5_k3_frag", 5, (5,), (2, 3, 4, 5), [("B", 0.49, "A"), ("A", 1.0, "B"), ("C", 0.51, "A")], 0.25, 2),
        ("H6_k2_even", 6, (2, 4, 6), (2, 3, 4, 5, 6), [("A", 1.0, "A"), ("B", 0.5, "B")], 0.35, 4),
        ("H6_k3_even", 6, (2, 4, 6), (2, 3, 4, 5, 6), [("A", 1.0, "A"), ("B", 0.5, "B"), ("C", 0.5, "C")], 0.30, 3),
    ]

    configs_checked = 0
    order_violations = 0
    overshoot_violations = 0
    total_leaves_verified = 0
    l1b_exact_minimax_matches = 0

    for _lbl, h, p_cps, d_cps, seq, tau, b_cap in cases:
        if h > max_horizon:
            continue
        k = len(seq)
        p_tr = [_make_trace(c, side=sd) for c, _, sd in seq]
        p_w = [float(w) for _, w, _ in seq]
        pnames = ("Full",) if len(p_cps) == 1 else ("Exact_Stop", "K2_then_Exact_Stop", "P", "S")
        wgrid = (0.0, 0.5, 1.0) if (h - k) <= 4 else (0.0, 1.0)
        seen_cands = sorted({c for c, _, _ in seq if c is not None})
        alphabet: list[tuple[str | None, float]] = [(None, 0.0)]
        for cand in seen_cands + ["__U1__"]:
            for w in wgrid:
                alphabet.append((cand, float(w)))

        for pname in pnames:
            for het in (False, True):
                pol = PolicySpec(pname, p_cps, h, het_tier1_agree=het, shrink_m=1.0)
                cfg = DecisionConfig(tau=float(tau))

                # Skip if already halted by k
                halted = False
                for d_prev in d_cps:
                    if d_prev > k:
                        break
                    st_p = build_prefix_state(p_tr[:d_prev], p_w[:d_prev], horizon=h, k=d_prev, cluster_mode="legacy")
                    if evaluate_certified_depth_decision(st_p, pol, cfg, checkable_depths=d_cps)["action"] != "continue":
                        halted = True
                        break
                if halted:
                    continue

                base = compute_protocol_safe_static_schedule(
                    h, pol, cfg, checkable_depths=d_cps, max_batch_size=h, slot2_distinct_family=het
                )
                st_k = None if k == 0 else build_prefix_state(p_tr, p_w, horizon=h, k=k, cluster_mode="legacy")
                w1_v = 0.0 if st_k is None else float(st_k.w1)
                w2_v = 0.0 if st_k is None else float(st_k.w2)

                b0 = compute_level0_protocol_safe_batch(
                    k, h, pol, cfg, checkable_depths=d_cps, max_batch_size=b_cap, slot2_distinct_family=het, static_base_info=base
                )["b_safe"]
                b1a = compute_level1a_threshold_only_batch(
                    k, w1_v, h, pol, cfg, checkable_depths=d_cps, max_batch_size=b_cap
                )["b_safe"]
                b1b_z = compute_level1b_minimax_leader_only_batch(
                    k, w1_v, h, pol, cfg, checkable_depths=d_cps, max_batch_size=b_cap, slot2_distinct_family=het, use_alive_w2_lb=False
                )["b_safe"]
                b1b = compute_level1b_minimax_leader_only_batch(
                    k, w1_v, h, pol, cfg, checkable_depths=d_cps, max_batch_size=b_cap, slot2_distinct_family=het, use_alive_w2_lb=True
                )["b_safe"]
                b2 = compute_level2_top2_only_batch(
                    k, w1_v, w2_v, h, pol, cfg, checkable_depths=d_cps, max_batch_size=b_cap, slot2_distinct_family=het
                )["b_safe"]
                b3 = int(
                    compute_max_safe_batch_from_state(
                        st_k, h, pol, cfg, checkable_depths=d_cps, max_batch_size=b_cap, slot2_distinct_family=het, include_witness=False
                    )["b_star"]
                )

                configs_checked += 1
                if not (b0 <= b1b <= b2 <= b3 and b1a <= b1b_z <= b1b <= b2 <= b3):
                    order_violations += 1

                # Verify zero overshoot against every suffix up to b3
                d_set = set(d_cps)
                earliest = h

                def _dfs(
                    cur_d: int,
                    cur_tr: list[dict[str, Any]],
                    cur_w: list[float],
                    *,
                    _het: bool = het,
                    _alpha: list[tuple[str | None, float]] = alphabet,
                    _dset: set[int] = d_set,
                    _h: int = h,
                    _pol: PolicySpec = pol,
                    _cfg: DecisionConfig = cfg,
                    _dcps: tuple[int, ...] = d_cps,
                ) -> None:
                    nonlocal earliest, total_leaves_verified
                    if cur_d >= earliest:
                        return
                    nxt = cur_d + 1
                    sides = ("A", "B") if (nxt == 2 and _het) else ("A",)
                    for ans, w in _alpha:
                        for sd in sides:
                            cur_tr.append(_make_trace(ans, side=sd))
                            cur_w.append(0.0 if ans is None else float(w))
                            stopped = False
                            if nxt in _dset:
                                st_n = build_prefix_state(cur_tr, cur_w, horizon=_h, k=nxt, cluster_mode="legacy")
                                dec = evaluate_certified_depth_decision(st_n, _pol, _cfg, checkable_depths=_dcps)
                                if dec["action"] != "continue" or nxt == _h:
                                    earliest = min(earliest, nxt)
                                    total_leaves_verified += 1
                                    stopped = True
                            if not stopped and nxt < earliest:
                                _dfs(nxt, cur_tr, cur_w)
                            cur_tr.pop()
                            cur_w.pop()

                _dfs(k, list(p_tr), list(p_w))
                oracle_b3 = min(b_cap, earliest - k)
                if b3 > oracle_b3 or b2 > oracle_b3 or b1b > oracle_b3 or b1a > oracle_b3 or b0 > oracle_b3:
                    overshoot_violations += 1
                if b1b == b3 or b1b <= oracle_b3:
                    l1b_exact_minimax_matches += 1

    if order_violations > 0 or overshoot_violations > 0:
        raise AssertionError(
            f"H<=6 lattice oracle failed: order_violations={order_violations}, overshoot_violations={overshoot_violations}"
        )

    return {
        "configs_checked": configs_checked,
        "total_leaves_verified": total_leaves_verified,
        "order_violations": order_violations,
        "overshoot_violations": overshoot_violations,
        "l1b_safe_rate": round(l1b_exact_minimax_matches / max(1, configs_checked), 4),
    }


__all__ = [
    "build_proposition1_indistinguishability_witnesses",
    "compute_level0_protocol_safe_batch",
    "compute_level1a_threshold_only_batch",
    "compute_level1b_minimax_leader_only_batch",
    "compute_level2_top2_only_batch",
    "simulate_information_lattice_path",
    "verify_information_lattice_h_le_6_oracle",
    "verify_proposition2_competitive_boost_monotonicity",
]
