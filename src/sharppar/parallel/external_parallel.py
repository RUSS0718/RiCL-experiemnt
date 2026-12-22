"""WP21 Stage 2: Lossless safe parallelism for external adaptive inference algorithms & non-monotone boundaries.

Covers:
  1. Exact VoteLock (Li & Li, 2026) -- finite-budget winner locking without abstention gate.
  2. F2R (repeated frequency) and ESC (Block-ESC & Sliding-ESC window agreement).
  3. ReASC (Kim et al., ACL 2026 Findings) -- monotone two-stage k=1 / LTT variants plus
     explicit non-monotonicity boundaries (multi-candidate ClusterMean & variance-guarded rules).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .baselines_p1 import _is_truncated_trace, _prefix_canons
from .certification import _require_strict_int
from .policy_engine import (
    PRUNE_EPS,
    PrefixState,
    _is_winner_locked,
    build_prefix_state,
    sanitize_prefix_traces,
)
from .sharp_parallel import (
    _build_tightness_witness,
    _default_trace_latency_s,
    _fresh_unseen_label,
    _synthesize_extremal_accept_state,
)
from .stopping_theory import _is_winner_locked_exact_with_step, _make_trace


def _normalize_depths(depths: Sequence[int], horizon: int) -> tuple[int, ...]:
    h = _require_strict_int(horizon, "horizon", min_value=1)
    d_cps = tuple(_require_strict_int(d, "checkable_depth", min_value=1) for d in depths)
    if not d_cps or d_cps[-1] != h or any(d > h for d in d_cps) or any(d_cps[i] >= d_cps[i + 1] for i in range(len(d_cps) - 1)):
        raise ValueError(f"Invalid checkable_depths {d_cps} for horizon={h}")
    return d_cps


# ---------------------------------------------------------------------------
# 1. Exact VoteLock (Li & Li, 2026)
# ---------------------------------------------------------------------------

def evaluate_votelock_decision(
    state: PrefixState | None,
    *,
    checkable_depths: Sequence[int],
    prune_eps: float = PRUNE_EPS,
    exact_tie_aware: bool = False,
) -> dict[str, Any]:
    """Evaluate finite-horizon Exact VoteLock stopping rule at depth ``state.k``."""
    if state is None or state.k == 0:
        return {"action": "continue", "canonical_answer": None, "k": 0, "exit_reason": "continue"}
    k = int(state.k)
    h = int(state.horizon)
    d_cps = _normalize_depths(checkable_depths, h)
    if k not in d_cps:
        return {"action": "continue", "canonical_answer": None, "k": k, "exit_reason": "continue"}
    if k == h:
        return {
            "action": "accept" if state.leader is not None else "reject",
            "canonical_answer": state.leader,
            "k": k,
            "exit_reason": "terminal_accept" if state.leader is not None else "terminal_abstain",
        }
    eff_pe = 0.0 if exact_tie_aware else float(prune_eps)
    locked = (
        _is_winner_locked_exact_with_step(state, float(h - k), prune_eps=0.0)
        if exact_tie_aware
        else _is_winner_locked(state, prune_eps=eff_pe)
    )
    if locked and state.leader is not None:
        return {
            "action": "accept",
            "canonical_answer": state.leader,
            "k": k,
            "exit_reason": "early_lock",
        }
    return {"action": "continue", "canonical_answer": None, "k": k, "exit_reason": "continue"}


def compute_votelock_max_safe_batch(
    state: PrefixState | None,
    horizon: int,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    prune_eps: float = PRUNE_EPS,
    exact_tie_aware: bool = False,
    include_witness: bool = True,
) -> dict[str, Any]:
    """Closed-form ``b*_VoteLock(h_k)`` preserving zero overshoot."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _normalize_depths(checkable_depths, h)
    k = 0 if state is None else _require_strict_int(state.k, "state.k", min_value=1)
    if k >= h:
        raise ValueError(f"k={k} must be < horizon={h}")

    if state is not None and k in d_cps:
        cur = evaluate_votelock_decision(
            state, checkable_depths=d_cps, prune_eps=prune_eps, exact_tie_aware=exact_tie_aware
        )
        if cur["action"] != "continue":
            return {
                "k": k,
                "horizon": h,
                "t_min": k,
                "b_star": 0,
                "unclipped_safe_batch": 0,
                "binding_reason": "already_stopped",
                "tightness_witness": None,
            }

    t_min = h
    c_star = _fresh_unseen_label(state)
    app_sides: tuple[str, ...] = ()
    for t in d_cps:
        if t <= k:
            continue
        if t == h:
            t_min = h
            break
        st_acc, c_star, app_sides = _synthesize_extremal_accept_state(
            state, horizon=h, target_t=t, slot2_distinct_family=False
        )
        dec = evaluate_votelock_decision(
            st_acc, checkable_depths=d_cps, prune_eps=prune_eps, exact_tie_aware=exact_tie_aware
        )
        if dec["action"] != "continue":
            t_min = int(t)
            break

    unclipped = int(t_min - k)
    b_star = min(b_cap, max(1, unclipped))
    wit = None
    if include_witness and unclipped < b_cap and t_min < h:
        wit = _build_tightness_witness(
            side_kind="accept",
            stop_depth=t_min,
            stop_action="accept",
            c_star=c_star,
            appended_sides=app_sides,
            s=unclipped,
        )
    return {
        "k": k,
        "horizon": h,
        "t_min": t_min,
        "b_star": b_star,
        "unclipped_safe_batch": unclipped,
        "binding_reason": "batch_cap" if b_cap < unclipped else ("reachable_lock" if t_min < h else "horizon"),
        "tightness_witness": wit,
    }


def compute_votelock_minimax_l1b_batch(
    k: int,
    w1: float,
    horizon: int,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    prune_eps: float = PRUNE_EPS,
    exact_tie_aware: bool = False,
) -> dict[str, Any]:
    """Leader-only minimax bound ``I_1* = {k, W_1}`` for Exact VoteLock."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    k_int = _require_strict_int(k, "k", min_value=0)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _normalize_depths(checkable_depths, h)
    eff_pe = 0.0 if exact_tie_aware else float(prune_eps)
    w1_v = max(0.0, float(w1))

    # If k in D and w1 >= H - k - pe, a W2=0 state would already be locked at k;
    # survival implies a strong rival exists, so at most next depth t_next can lock.
    w2_lb = 0.0
    if k_int > 0 and k_int in d_cps and w1_v >= float(h - k_int) - eff_pe:
        w2_lb = max(0.0, min(w1_v, w1_v - float(h - k_int) - eff_pe))

    t_min = h
    for t in d_cps:
        if t <= k_int:
            continue
        if t == h:
            t_min = h
            break
        s = t - k_int
        w1_new = w1_v + float(s)
        rem_t = float(h - t)
        if w2_lb > 0.0:
            if w1_new >= rem_t and (w2_lb + rem_t) <= (w1_new - eff_pe):
                t_min = int(t)
                break
        else:
            if w1_new >= rem_t:
                t_min = int(t)
                break

    unclipped = int(t_min - k_int)
    b_safe = min(b_cap, max(1, unclipped))
    return {
        "k": k_int,
        "horizon": h,
        "t_min": t_min,
        "b_safe": b_safe,
        "unclipped_safe_batch": unclipped,
        "w2_lb_used": float(w2_lb),
    }


def compute_votelock_protocol_safe_static_schedule(
    horizon: int,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    exact_tie_aware: bool = False,
) -> dict[str, Any]:
    """Worst-case zero-overshoot static schedule for Exact VoteLock."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _normalize_depths(checkable_depths, h)

    # From k=0, earliest lock is smallest t in D with t >= H - t (i.e. t >= ceil(H/2)).
    k_min_wc = next((t for t in d_cps if t >= (h - t)), h)
    sched: list[int] = []
    pos = 0
    per_depth: dict[int, int] = {}
    while pos < h:
        if pos < k_min_wc:
            unclipped = k_min_wc - pos
        else:
            t_next = next(t for t in d_cps if t > pos)
            unclipped = t_next - pos
        step = min(b_cap, max(1, unclipped))
        per_depth[pos] = step
        sched.append(step)
        pos += step
    # Fill remaining depths for O(1) lookup by level-0 static scheduler
    for u in range(h):
        if u not in per_depth:
            if u < k_min_wc:
                per_depth[u] = min(b_cap, max(1, k_min_wc - u))
            else:
                t_next = next(t for t in d_cps if t > u)
                per_depth[u] = min(b_cap, max(1, t_next - u))
    _ = exact_tie_aware
    return {
        "horizon": h,
        "k_min_wc": int(k_min_wc),
        "schedule": sched,
        "per_depth_step": per_depth,
    }


def simulate_votelock_path(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    horizon: int,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    prune_eps: float = PRUNE_EPS,
    exact_tie_aware: bool = False,
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    trace_latency_fn: Callable[[Mapping[str, Any]], float] | None = None,
    precomputed_states: Mapping[int, PrefixState] | None = None,
    static_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Serial, Fixed Batch B, L0 Static, L1b Leader-Only, and L3 b* for Exact VoteLock."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _normalize_depths(checkable_depths, h)
    lat_fn = trace_latency_fn if trace_latency_fn is not None else _default_trace_latency_s
    st_info = (
        static_info
        if static_info is not None
        else compute_votelock_protocol_safe_static_schedule(
            h, checkable_depths=d_cps, max_batch_size=b_cap, exact_tie_aware=exact_tie_aware
        )
    )

    def _get_st(k_val: int, obs_tr: list[dict[str, Any]], obs_w: list[float]) -> PrefixState:
        if precomputed_states is not None:
            return precomputed_states[k_val]
        return build_prefix_state(
            obs_tr[:k_val],
            obs_w[:k_val],
            horizon=h,
            k=k_val,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            trace_cost_fn=trace_cost_fn,
        )

    def _run_one(batch_fn: Callable[[int, PrefixState | None], int], *, allow_overshoot: bool) -> dict[str, Any]:
        k = 0
        obs_tr: list[dict[str, Any]] = []
        obs_w: list[float] = []
        batches: list[int] = []
        wait_s = 0.0
        st_cur: PrefixState | None = None

        while k < h:
            if k > 0:
                st_cur = _get_st(k, obs_tr, obs_w)
            b = int(batch_fn(k, st_cur))
            k_next = min(h, k + max(1, b))
            rev = sanitize_prefix_traces(traces[k:k_next], k_next - k)
            obs_tr.extend(rev)
            obs_w.extend(float(x) for x in weights[k:k_next])
            batches.append(k_next - k)
            wait_s += max(float(lat_fn(tr)) for tr in rev)

            for d in d_cps:
                if k < d <= k_next:
                    st_d = _get_st(d, obs_tr, obs_w)
                    dec = evaluate_votelock_decision(
                        st_d, checkable_depths=d_cps, prune_eps=prune_eps, exact_tie_aware=exact_tie_aware
                    )
                    if dec["action"] != "continue":
                        if not allow_overshoot and d < k_next:
                            raise AssertionError(f"VoteLock zero-overshoot violated at d={d} < k_next={k_next}")
                        st_end = _get_st(k_next, obs_tr, obs_w)
                        return {
                            "accepted": dec["action"] == "accept",
                            "canonical_answer": dec["canonical_answer"],
                            "k_used": int(d),
                            "calls_dispatched": int(k_next),
                            "extra_calls": int(k_next - d),
                            "n_rounds": len(batches),
                            "batch_sizes": tuple(batches),
                            "batch_wait_s": float(wait_s),
                            "cum_tokens": float(st_end.cum_tokens),
                            "cum_usd": st_end.cum_usd,
                            "padded_slot_accessed": any(bool(t.get("_is_replay_pad")) for t in traces[:k_next]),
                        }
            k = k_next
        raise AssertionError("VoteLock failed to terminate")

    ser = _run_one(lambda k, _st: next(d for d in d_cps if d > k) - k, allow_overshoot=False)
    fixed_b = _run_one(lambda k, _st: min(b_cap, h - k), allow_overshoot=True)
    l0 = _run_one(lambda k, _st: st_info["per_depth_step"][k], allow_overshoot=False)
    l1b = _run_one(
        lambda k, st: compute_votelock_minimax_l1b_batch(
            k,
            0.0 if st is None else float(st.w1),
            h,
            checkable_depths=d_cps,
            max_batch_size=b_cap,
            prune_eps=prune_eps,
            exact_tie_aware=exact_tie_aware,
        )["b_safe"],
        allow_overshoot=False,
    )
    l3 = _run_one(
        lambda k, st: compute_votelock_max_safe_batch(
            st,
            h,
            checkable_depths=d_cps,
            max_batch_size=b_cap,
            prune_eps=prune_eps,
            exact_tie_aware=exact_tie_aware,
            include_witness=False,
        )["b_star"],
        allow_overshoot=False,
    )

    for nm, out in (("fixed_batch", fixed_b), ("level0_static", l0), ("level1b_leader_only", l1b), ("level3_bstar", l3)):
        if (
            bool(out["accepted"]) != bool(ser["accepted"])
            or out["canonical_answer"] != ser["canonical_answer"]
            or int(out["k_used"]) != int(ser["k_used"])
        ):
            raise AssertionError(f"VoteLock mismatch on {nm}: {out} vs serial {ser}")
    return {
        "serial": ser,
        "fixed_batch": fixed_b,
        "level0_static": l0,
        "level1b_leader_only": l1b,
        "level3_bstar": l3,
    }


def verify_votelock_h_le_6_oracle(*, max_horizon: int = 6) -> dict[str, Any]:
    """Exhaustive H<=6 discrete suffix-tree oracle verification for Exact VoteLock."""
    cases: list[tuple[str, int, tuple[int, ...], list[tuple[str | None, float]], int]] = [
        ("VL_H3_k0", 3, (1, 2, 3), [], 3),
        ("VL_H4_k0", 4, (1, 2, 3, 4), [], 4),
        ("VL_H4_k1_A", 4, (1, 2, 3, 4), [("A", 1.0)], 3),
        ("VL_H4_k2_tie", 4, (2, 3, 4), [("A", 0.5), ("B", 0.5)], 2),
        ("VL_H5_k2_split", 5, (1, 2, 3, 4, 5), [("A", 1.0), ("B", 1.0)], 3),
        ("VL_H6_k2_tie", 6, (2, 3, 4, 5, 6), [("A", 0.5), ("B", 0.5)], 4),
        ("VL_H6_k3_three", 6, (1, 2, 3, 4, 5, 6), [("A", 1.0), ("B", 0.5), ("C", 0.5)], 3),
    ]
    checked = 0
    mismatches = 0
    witness_failures = 0
    l1b_overshoots = 0
    leaves = 0

    for _lbl, h, d_cps, seq, b_cap in cases:
        if h > max_horizon:
            continue
        k = len(seq)
        p_tr = [_make_trace(c, side="A") for c, _ in seq]
        p_w = [float(w) for _, w in seq]
        wgrid = (0.0, 0.5, 1.0) if (h - k) <= 4 else (0.0, 1.0)
        seen = sorted({c for c, _ in seq if c is not None})
        alphabet = [(None, 0.0)] + [(c, float(w)) for c in seen + ["__U1__"] for w in wgrid]

        for exact_flag in (False, True):
            st_k = None if k == 0 else build_prefix_state(p_tr, p_w, horizon=h, k=k, cluster_mode="legacy")
            if (
                st_k is not None
                and k in d_cps
                and evaluate_votelock_decision(st_k, checkable_depths=d_cps, exact_tie_aware=exact_flag)["action"] != "continue"
            ):
                continue

            d_set = set(d_cps)
            earliest = h

            def _dfs(
                cur_d: int,
                cur_tr: list[dict[str, Any]],
                cur_w: list[float],
                *,
                _alpha: list[tuple[str | None, float]] = alphabet,
                _dset: set[int] = d_set,
                _h: int = h,
                _dcps: tuple[int, ...] = d_cps,
                _ex: bool = exact_flag,
            ) -> None:
                nonlocal earliest, leaves
                if cur_d >= earliest:
                    return
                nxt = cur_d + 1
                for ans, w in _alpha:
                    cur_tr.append(_make_trace(ans, side="A"))
                    cur_w.append(0.0 if ans is None else float(w))
                    stopped = False
                    if nxt in _dset:
                        st_n = build_prefix_state(cur_tr, cur_w, horizon=_h, k=nxt, cluster_mode="legacy")
                        dec = evaluate_votelock_decision(st_n, checkable_depths=_dcps, exact_tie_aware=_ex)
                        if dec["action"] != "continue" or nxt == _h:
                            earliest = min(earliest, nxt)
                            leaves += 1
                            stopped = True
                    if not stopped and nxt < earliest:
                        _dfs(nxt, cur_tr, cur_w)
                    cur_tr.pop()
                    cur_w.pop()

            _dfs(k, list(p_tr), list(p_w))
            ora_b = min(b_cap, earliest - k)
            closed = compute_votelock_max_safe_batch(
                st_k, h, checkable_depths=d_cps, max_batch_size=b_cap, exact_tie_aware=exact_flag, include_witness=True
            )
            l1b = compute_votelock_minimax_l1b_batch(
                k, 0.0 if st_k is None else float(st_k.w1), h, checkable_depths=d_cps, max_batch_size=b_cap, exact_tie_aware=exact_flag
            )
            checked += 1
            if int(closed["t_min"]) != earliest or int(closed["b_star"]) != ora_b:
                mismatches += 1
            if l1b["b_safe"] > ora_b:
                l1b_overshoots += 1
            wit = closed["tightness_witness"]
            if wit is not None:
                pad_n = h - closed["t_min"]
                full_tr = p_tr + wit["traces"] + [_make_trace(None) for _ in range(pad_n)]
                full_w = p_w + wit["weights"] + [0.0] * pad_n
                res = simulate_votelock_path(
                    full_tr, full_w, h, checkable_depths=d_cps, max_batch_size=1, cluster_mode="legacy", exact_tie_aware=exact_flag
                )["serial"]
                if int(res["k_used"]) != int(closed["t_min"]):
                    witness_failures += 1

    if mismatches or witness_failures or l1b_overshoots:
        raise AssertionError(
            f"VoteLock H<=6 oracle failed: mismatches={mismatches}, wit={witness_failures}, l1b_ov={l1b_overshoots}"
        )
    return {
        "configs_checked": checked,
        "total_leaves_verified": leaves,
        "oracle_mismatches": mismatches,
        "tightness_witness_failures": witness_failures,
        "l1b_overshoots": l1b_overshoots,
    }


# ---------------------------------------------------------------------------
# 2. F2R & ESC (Block-ESC / Sliding-ESC)
# ---------------------------------------------------------------------------

def compute_f2r_max_safe_batch(
    canons_prefix: Sequence[str | None],
    valid_flags_prefix: Sequence[bool],
    horizon: int,
    *,
    m_repeat: int,
    max_batch_size: int,
) -> dict[str, Any]:
    """Closed-form ``b*_F2R(h_k) = min(B, H - k, m_repeat - f_max(h_k))``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    m_rep = _require_strict_int(m_repeat, "m_repeat", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    k = len(canons_prefix)
    if k >= h:
        raise ValueError(f"k={k} must be < horizon={h}")

    cnts: Counter[str] = Counter()
    for c, v in zip(canons_prefix, valid_flags_prefix, strict=True):
        if v and c is not None:
            cnts[str(c)] += 1
    f_max = max(cnts.values(), default=0)
    if f_max >= m_rep:
        return {"k": k, "t_min": k, "b_star": 0, "unclipped": 0, "f_max": f_max}

    need = m_rep - f_max
    t_min = min(h, k + need)
    unclipped = t_min - k
    b_star = min(b_cap, max(1, unclipped))
    top_ans = cnts.most_common(1)[0][0] if cnts else "__U_F2R__"
    wit_traces = [_make_trace(top_ans) for _ in range(unclipped)] if (unclipped < b_cap and t_min < h) else None
    return {
        "k": k,
        "t_min": t_min,
        "b_star": b_star,
        "unclipped": unclipped,
        "f_max": f_max,
        "tightness_witness_traces": wit_traces,
    }


def compute_esc_max_safe_batch(
    canons_prefix: Sequence[str | None],
    valid_flags_prefix: Sequence[bool],
    horizon: int,
    *,
    window_size: int,
    max_batch_size: int,
    mode: str = "sliding",
) -> dict[str, Any]:
    """Closed-form ``b*(h_k)`` for Sliding-ESC and Block-ESC."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    w = _require_strict_int(window_size, "window_size", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    k = len(canons_prefix)
    if k >= h:
        raise ValueError(f"k={k} must be < horizon={h}")

    if mode == "block":
        # Current incomplete block spans [block_start, block_end) where block_start = (k // w) * w.
        # It can trigger at block_end = block_start + w ONLY if all seen entries inside [block_start, k)
        # are already valid and mutually identical! Otherwise that block is dead; check next full block.
        blk_start = (k // w) * w
        blk_end = blk_start + w
        blk_c = canons_prefix[blk_start:k]
        blk_v = valid_flags_prefix[blk_start:k]
        cur_blk_viable = all(blk_v) and len(set(blk_c)) <= 1
        t_min = blk_end if (cur_blk_viable and blk_end < h) else min(h, blk_end + w)
        if not cur_blk_viable and blk_end + w >= h:
            t_min = h
        unclipped = t_min - k
        return {"k": k, "t_min": t_min, "b_star": min(b_cap, max(1, unclipped)), "unclipped": unclipped}

    if mode == "sliding":
        # Tail run length of identical valid canonical answers inside current trailing block < w
        tail_len = 0
        tail_ans: str | None = None
        for c, v in zip(reversed(canons_prefix), reversed(valid_flags_prefix), strict=True):
            if not v or c is None:
                break
            if tail_ans is None:
                tail_ans = str(c)
                tail_len = 1
            elif str(c) == tail_ans:
                tail_len += 1
            else:
                break
            if tail_len >= w:
                break
        if tail_len >= w:
            return {"k": k, "t_min": k, "b_star": 0, "unclipped": 0, "tail_len": tail_len}
        need = w - tail_len
        t_min = min(h, k + need)
        unclipped = t_min - k
        return {"k": k, "t_min": t_min, "b_star": min(b_cap, max(1, unclipped)), "unclipped": unclipped, "tail_len": tail_len}

    raise ValueError(f"Unknown ESC mode {mode!r}")


def simulate_f2r_path(
    traces: Sequence[Mapping[str, Any]],
    horizon: int,
    *,
    m_repeat: int = 2,
    max_batch_size: int = 8,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    trace_latency_fn: Callable[[Mapping[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Simulate Serial, Fixed Batch B, Protocol-Safe Static, and b* for F2R."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    m_rep = _require_strict_int(m_repeat, "m_repeat", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    lat_fn = trace_latency_fn if trace_latency_fn is not None else _default_trace_latency_s
    seq_h = list(traces[:h])
    canons_all = _prefix_canons(seq_h, cluster_mode=cluster_mode, angle_mode=angle_mode)

    def _check_halt_at(k_val: int) -> tuple[bool, str | None]:
        c_sub = _prefix_canons(seq_h[:k_val], cluster_mode=cluster_mode, angle_mode=angle_mode)
        cnts: Counter[str] = Counter()
        for tr, c in zip(seq_h[:k_val], c_sub, strict=True):
            valid = c is not None and (not _is_truncated_trace(tr)) and (not tr.get("skip_prm"))
            if valid and c is not None:
                cnts[c] += 1
                if cnts[c] >= m_rep:
                    return True, c
        if k_val == h:
            if not cnts:
                return True, None
            top_n = max(cnts.values())
            for c in c_sub:
                if c is not None and cnts[c] == top_n:
                    return True, c
        return False, None

    def _run_f2r(batch_fn: Callable[[int, Sequence[str | None], Sequence[bool]], int], *, allow_ov: bool) -> dict[str, Any]:
        k = 0
        batches: list[int] = []
        wait_s = 0.0
        while k < h:
            c_pref = _prefix_canons(seq_h[:k], cluster_mode=cluster_mode, angle_mode=angle_mode) if k > 0 else []
            v_pref = [
                (c is not None and (not _is_truncated_trace(t)) and (not t.get("skip_prm")))
                for t, c in zip(seq_h[:k], c_pref, strict=True)
            ]
            b = int(batch_fn(k, c_pref, v_pref))
            k_next = min(h, k + max(1, b))
            batches.append(k_next - k)
            wait_s += max(float(lat_fn(tr)) for tr in seq_h[k:k_next])
            for d in range(k + 1, k_next + 1):
                halted, ans = _check_halt_at(d)
                if halted:
                    if not allow_ov and d < k_next:
                        raise AssertionError(f"F2R overshot d={d} < k_next={k_next}")
                    tok = float(sum(int(t.get("total_tokens", 0)) for t in seq_h[:k_next]))
                    usd = float(sum(float(trace_cost_fn(t)) for t in seq_h[:k_next])) if trace_cost_fn else None
                    return {
                        "accepted": ans is not None,
                        "canonical_answer": ans,
                        "k_used": d,
                        "calls_dispatched": k_next,
                        "extra_calls": k_next - d,
                        "n_rounds": len(batches),
                        "batch_sizes": tuple(batches),
                        "batch_wait_s": float(wait_s),
                        "cum_tokens": tok,
                        "cum_usd": usd,
                        "padded_slot_accessed": any(bool(t.get("_is_replay_pad")) for t in seq_h[:k_next]),
                    }
            k = k_next
        raise AssertionError("F2R did not terminate")

    ser = _run_f2r(lambda k, c, v: 1, allow_ov=False)
    fix_b = _run_f2r(lambda k, c, v: min(b_cap, h - k), allow_ov=True)
    # Protocol-safe static: min(B, H-k, max(1, m_rep - k))
    stat = _run_f2r(lambda k, c, v: min(b_cap, h - k, max(1, m_rep - k)), allow_ov=False)
    bstar = _run_f2r(
        lambda k, c, v: compute_f2r_max_safe_batch(c, v, h, m_repeat=m_rep, max_batch_size=b_cap)["b_star"],
        allow_ov=False,
    )
    _ = canons_all
    for nm, out in (("fixed_batch", fix_b), ("protocol_safe_static", stat), ("bstar", bstar)):
        if out["k_used"] != ser["k_used"] or out["canonical_answer"] != ser["canonical_answer"]:
            raise AssertionError(f"F2R mismatch on {nm}: {out} vs {ser}")
    return {"serial": ser, "fixed_batch": fix_b, "protocol_safe_static": stat, "bstar": bstar}


def simulate_esc_path(
    traces: Sequence[Mapping[str, Any]],
    horizon: int,
    *,
    window_size: int = 2,
    max_batch_size: int = 8,
    mode: str = "sliding",
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    trace_latency_fn: Callable[[Mapping[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Simulate Serial, Fixed Batch B, Protocol-Safe Static, and b* for Sliding-ESC or Block-ESC."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    w = _require_strict_int(window_size, "window_size", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    lat_fn = trace_latency_fn if trace_latency_fn is not None else _default_trace_latency_s
    seq_h = list(traces[:h])

    def _check_halt_at(k_val: int) -> tuple[bool, str | None]:
        c_sub = _prefix_canons(seq_h[:k_val], cluster_mode=cluster_mode, angle_mode=angle_mode)
        v_sub = [
            (c is not None and (not _is_truncated_trace(t)) and (not t.get("skip_prm")))
            for t, c in zip(seq_h[:k_val], c_sub, strict=True)
        ]
        if mode == "block":
            if k_val % w == 0:
                blk_c = c_sub[k_val - w : k_val]
                blk_v = v_sub[k_val - w : k_val]
                if all(blk_v) and len(set(blk_c)) == 1:
                    return True, blk_c[0]
        elif mode == "sliding":
            if k_val >= w:
                win_c = c_sub[k_val - w : k_val]
                win_v = v_sub[k_val - w : k_val]
                if all(win_v) and len(set(win_c)) == 1:
                    return True, win_c[0]
        else:
            raise ValueError(f"Unknown ESC mode {mode!r}")

        if k_val == h:
            cnts = Counter(c for c, v in zip(c_sub, v_sub, strict=True) if v and c is not None)
            if not cnts:
                return True, None
            top_n = max(cnts.values())
            for c, v in zip(c_sub, v_sub, strict=True):
                if v and c is not None and cnts[c] == top_n:
                    return True, c
        return False, None

    def _run_esc(batch_fn: Callable[[int, Sequence[str | None], Sequence[bool]], int], *, allow_ov: bool) -> dict[str, Any]:
        k = 0
        batches: list[int] = []
        wait_s = 0.0
        while k < h:
            c_pref = _prefix_canons(seq_h[:k], cluster_mode=cluster_mode, angle_mode=angle_mode) if k > 0 else []
            v_pref = [
                (c is not None and (not _is_truncated_trace(t)) and (not t.get("skip_prm")))
                for t, c in zip(seq_h[:k], c_pref, strict=True)
            ]
            b = int(batch_fn(k, c_pref, v_pref))
            k_next = min(h, k + max(1, b))
            batches.append(k_next - k)
            wait_s += max(float(lat_fn(tr)) for tr in seq_h[k:k_next])
            for d in range(k + 1, k_next + 1):
                halted, ans = _check_halt_at(d)
                if halted:
                    if not allow_ov and d < k_next:
                        raise AssertionError(f"ESC({mode}) overshot d={d} < k_next={k_next}")
                    tok = float(sum(int(t.get("total_tokens", 0)) for t in seq_h[:k_next]))
                    usd = float(sum(float(trace_cost_fn(t)) for t in seq_h[:k_next])) if trace_cost_fn else None
                    return {
                        "accepted": ans is not None,
                        "canonical_answer": ans,
                        "k_used": d,
                        "calls_dispatched": k_next,
                        "extra_calls": k_next - d,
                        "n_rounds": len(batches),
                        "batch_sizes": tuple(batches),
                        "batch_wait_s": float(wait_s),
                        "cum_tokens": tok,
                        "cum_usd": usd,
                        "padded_slot_accessed": any(bool(t.get("_is_replay_pad")) for t in seq_h[:k_next]),
                    }
            k = k_next
        raise AssertionError("ESC did not terminate")

    ser = _run_esc(lambda k, c, v: w if (mode == "block" and k + w <= h) else 1, allow_ov=False)
    fix_b = _run_esc(lambda k, c, v: min(b_cap, h - k), allow_ov=True)
    stat_fn = (
        (lambda k, c, v: min(b_cap, h - k, w - (k % w)))
        if mode == "block"
        else (lambda k, c, v: min(b_cap, h - k, max(1, w - k)))
    )
    stat = _run_esc(stat_fn, allow_ov=False)
    bstar = _run_esc(
        lambda k, c, v: compute_esc_max_safe_batch(c, v, h, window_size=w, max_batch_size=b_cap, mode=mode)["b_star"],
        allow_ov=False,
    )
    for nm, out in (("fixed_batch", fix_b), ("protocol_safe_static", stat), ("bstar", bstar)):
        if out["k_used"] != ser["k_used"] or out["canonical_answer"] != ser["canonical_answer"]:
            raise AssertionError(f"ESC({mode}) mismatch on {nm}: {out} vs {ser}")
    return {"serial": ser, "fixed_batch": fix_b, "protocol_safe_static": stat, "bstar": bstar}


def verify_f2r_esc_h_le_6_oracle(*, max_horizon: int = 6) -> dict[str, Any]:
    """Exhaustive H<=6 suffix-tree oracle verification for F2R, Sliding-ESC, and Block-ESC."""
    checked = 0
    mismatches = 0
    leaves = 0
    alphabet_cands = (None, "A", "B")

    prefixes: list[tuple[int, list[str | None]]] = [
        (4, []),
        (4, ["A"]),
        (5, ["A", "B"]),
        (6, ["A", "B", "B"]),
    ]
    for h, pref in prefixes:
        if h > max_horizon:
            continue
        k = len(pref)
        p_tr = [_make_trace(c) for c in pref]

        # F2R m=2, 3
        for m_rep in (2, 3):
            if m_rep > h:
                continue
            v_pref = [c is not None for c in pref]
            cnts = Counter(c for c in pref if c is not None)
            if max(cnts.values(), default=0) >= m_rep:
                continue
            for b_cap in (2, 4):
                closed = compute_f2r_max_safe_batch(pref, v_pref, h, m_repeat=m_rep, max_batch_size=b_cap)
                earliest = h

                def _dfs_f2r(
                    cur_d: int,
                    cur_c: list[str | None],
                    cnt_map: Counter[str],
                    *,
                    _m: int = m_rep,
                    _h: int = h,
                ) -> None:
                    nonlocal earliest, leaves
                    if cur_d >= earliest:
                        return
                    nxt = cur_d + 1
                    for ans in alphabet_cands:
                        cur_c.append(ans)
                        if ans is not None:
                            cnt_map[ans] += 1
                        if (ans is not None and cnt_map[ans] >= _m) or nxt == _h:
                            earliest = min(earliest, nxt)
                            leaves += 1
                        elif nxt < earliest:
                            _dfs_f2r(nxt, cur_c, cnt_map)
                        if ans is not None:
                            cnt_map[ans] -= 1
                        cur_c.pop()

                _dfs_f2r(k, list(pref), Counter(cnts))
                ora_b = min(b_cap, earliest - k)
                checked += 1
                if int(closed["t_min"]) != earliest or int(closed["b_star"]) != ora_b:
                    mismatches += 1
                wit = closed.get("tightness_witness_traces")
                if wit is not None:
                    full_tr = p_tr + wit + [_make_trace(None) for _ in range(h - closed["t_min"])]
                    if simulate_f2r_path(full_tr, h, m_repeat=m_rep, max_batch_size=1, cluster_mode="legacy")["serial"]["k_used"] != closed["t_min"]:
                        mismatches += 1

        # Sliding-ESC & Block-ESC w=2, 3
        for w in (2, 3):
            if w > h:
                continue
            v_pref = [c is not None for c in pref]
            for mode in ("sliding", "block"):
                already = False
                for d in range(1, k + 1):
                    if mode == "block" and d % w == 0 or mode == "sliding" and d >= w:
                        seg = pref[d - w : d]
                        if all(x is not None for x in seg) and len(set(seg)) == 1:
                            already = True
                if already:
                    continue
                for b_cap in (2, 4):
                    closed = compute_esc_max_safe_batch(pref, v_pref, h, window_size=w, max_batch_size=b_cap, mode=mode)
                    earliest = h

                    def _dfs_esc(
                        cur_d: int,
                        cur_c: list[str | None],
                        *,
                        _h: int = h,
                        _m: str = mode,
                        _w: int = w,
                    ) -> None:
                        nonlocal earliest, leaves
                        if cur_d >= earliest:
                            return
                        nxt = cur_d + 1
                        for ans in alphabet_cands:
                            cur_c.append(ans)
                            hit = False
                            if nxt == _h:
                                hit = True
                            elif (_m == "block" and nxt % _w == 0) or (_m == "sliding" and nxt >= _w):
                                seg = cur_c[nxt - _w : nxt]
                                hit = all(x is not None for x in seg) and len(set(seg)) == 1
                            if hit:
                                earliest = min(earliest, nxt)
                                leaves += 1
                            elif nxt < earliest:
                                _dfs_esc(nxt, cur_c)
                            cur_c.pop()

                    _dfs_esc(k, list(pref))
                    ora_b = min(b_cap, earliest - k)
                    checked += 1
                    if int(closed["t_min"]) != earliest or int(closed["b_star"]) != ora_b:
                        mismatches += 1

    if mismatches > 0:
        raise AssertionError(f"F2R/ESC H<=6 oracle failed: mismatches={mismatches}")
    return {"configs_checked": checked, "total_leaves_verified": leaves, "oracle_mismatches": mismatches}


# ---------------------------------------------------------------------------
# 3. ReASC (monotone k1 / LTT) + Non-monotonicity boundary audit
# ---------------------------------------------------------------------------

def _reas_metrics_from_stats(
    k: int,
    w1: float,
    w_tot: float,
    n_valid: int,
    leader: str | None,
    *,
    allow_k1: bool,
    k1_thresh: float,
    reas_thresh: float,
    shr_thresh: float,
    shrink_m: float,
) -> tuple[bool, str]:
    if leader is None or n_valid <= 0:
        return False, "continue"
    if k == 1:
        if allow_k1 and w1 >= float(k1_thresh):
            return True, "k1_high_conf"
        return False, "continue"
    conc = float(w1) / max(1.0, float(w_tot) + 0.5)
    mean_win = float(w1) / max(1, int(n_valid))
    s_shr = float(w1) / (float(k) + float(shrink_m))
    if min(conc, mean_win) >= float(reas_thresh) and s_shr >= float(shr_thresh):
        return True, "stage2_reas"
    return False, "continue"


def evaluate_reas_prefix(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    horizon: int,
    *,
    allow_k1: bool = True,
    checkable_depths: Sequence[int] | None = None,
    k1_thresh: float = 0.90,
    reas_thresh: float = 0.72,
    shr_thresh: float = 0.40,
    shrink_m: float = 1.0,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
) -> dict[str, Any]:
    """Evaluate causal ReASC stopping rule at depth ``k = len(traces)``."""
    k = len(traces)
    if k == 0:
        return {"halted": False, "leader": None, "w1": 0.0, "w_tot": 0.0, "n_valid": 0}
    san = sanitize_prefix_traces(traces, k)
    canons = _prefix_canons(san, cluster_mode=cluster_mode, angle_mode=angle_mode)
    masses: dict[str, float] = {}
    w_tot = 0.0
    n_valid = 0
    for tr, c, w in zip(san, canons, weights[:k], strict=True):
        valid = c is not None and (not _is_truncated_trace(tr)) and (not tr.get("skip_prm"))
        if valid and c is not None:
            wv = float(w)
            masses[c] = masses.get(c, 0.0) + wv
            w_tot += wv
            n_valid += 1
    if not masses:
        leader, w1 = None, 0.0
    else:
        leader = max(masses, key=lambda ans: masses[ans])
        w1 = float(masses[leader])

    if k == horizon:
        return {"halted": True, "leader": leader, "w1": w1, "w_tot": w_tot, "n_valid": n_valid, "reason": "horizon"}

    if checkable_depths is not None and k not in checkable_depths:
        return {"halted": False, "leader": leader, "w1": w1, "w_tot": w_tot, "n_valid": n_valid, "reason": "unchecked"}

    halted, reason = _reas_metrics_from_stats(
        k,
        w1,
        w_tot,
        n_valid,
        leader,
        allow_k1=allow_k1,
        k1_thresh=k1_thresh,
        reas_thresh=reas_thresh,
        shr_thresh=shr_thresh,
        shrink_m=shrink_m,
    )
    return {"halted": halted, "leader": leader, "w1": w1, "w_tot": w_tot, "n_valid": n_valid, "reason": reason}


def compute_reas_max_safe_batch(
    k: int,
    w1: float,
    w_tot: float,
    n_valid: int,
    horizon: int,
    *,
    allow_k1: bool = True,
    checkable_depths: Sequence[int] | None = None,
    max_batch_size: int = 8,
    k1_thresh: float = 0.90,
    reas_thresh: float = 0.72,
    shr_thresh: float = 0.40,
    shrink_m: float = 1.0,
) -> dict[str, Any]:
    """Exact closed-form ``b*_ReASC(h_k)`` under monotone ReASC winning-mass rules."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    k_int = _require_strict_int(k, "k", min_value=0)
    if k_int >= h:
        raise ValueError(f"k={k_int} must be < horizon={h}")
    d_cps = (
        _normalize_depths(checkable_depths, h)
        if checkable_depths is not None
        else (tuple(range(1, h + 1)) if allow_k1 else tuple(range(2, h + 1)))
    )

    t_min = h
    for t in d_cps:
        if t <= k_int:
            continue
        if t == h:
            t_min = h
            break
        s = t - k_int
        halted, _ = _reas_metrics_from_stats(
            t,
            float(w1) + float(s),
            float(w_tot) + float(s),
            int(n_valid) + int(s),
            "__A__",
            allow_k1=allow_k1,
            k1_thresh=k1_thresh,
            reas_thresh=reas_thresh,
            shr_thresh=shr_thresh,
            shrink_m=shrink_m,
        )
        if halted:
            t_min = int(t)
            break

    unclipped = t_min - k_int
    return {"k": k_int, "t_min": t_min, "b_star": min(b_cap, max(1, unclipped)), "unclipped": unclipped}


def compute_reas_minimax_l1b_batch(
    k: int,
    w1: float,
    horizon: int,
    *,
    allow_k1: bool = True,
    checkable_depths: Sequence[int] | None = None,
    max_batch_size: int = 8,
    k1_thresh: float = 0.90,
    reas_thresh: float = 0.72,
    shr_thresh: float = 0.40,
    shrink_m: float = 1.0,
) -> dict[str, Any]:
    """Leader-only minimax safe bound ``I_1* = {k, W_1}`` for ReASC (alive worst-case over W_tot, n_valid)."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    k_int = _require_strict_int(k, "k", min_value=0)
    d_cps = (
        _normalize_depths(checkable_depths, h)
        if checkable_depths is not None
        else (tuple(range(1, h + 1)) if allow_k1 else tuple(range(2, h + 1)))
    )
    w1_v = max(0.0, float(w1))
    n1_min = 0 if w1_v <= 1e-12 else math.ceil(w1_v - 1e-12)

    # Check if minimal optimistic (W_tot=w1, n_valid=n1_min) would already halt at k; if so,
    # survival forces n_valid >= n1_min + 1 or W_tot >= ... -> step at most to next depth t_next.
    if k_int > 0 and k_int in d_cps:
        already_opt, _ = _reas_metrics_from_stats(
            k_int,
            w1_v,
            w1_v,
            max(1, n1_min),
            "__A__" if n1_min > 0 else None,
            allow_k1=allow_k1,
            k1_thresh=k1_thresh,
            reas_thresh=reas_thresh,
            shr_thresh=shr_thresh,
            shrink_m=shrink_m,
        )
        if already_opt:
            t_next = next(t for t in d_cps if t > k_int)
            unclipped = t_next - k_int
            return {"k": k_int, "t_min": t_next, "b_safe": min(b_cap, max(1, unclipped))}

    t_min = h
    for t in d_cps:
        if t <= k_int:
            continue
        if t == h:
            t_min = h
            break
        s = t - k_int
        halted, _ = _reas_metrics_from_stats(
            t,
            w1_v + float(s),
            w1_v + float(s),
            n1_min + int(s),
            "__A__",
            allow_k1=allow_k1,
            k1_thresh=k1_thresh,
            reas_thresh=reas_thresh,
            shr_thresh=shr_thresh,
            shrink_m=shrink_m,
        )
        if halted:
            t_min = int(t)
            break
    unclipped = t_min - k_int
    return {"k": k_int, "t_min": t_min, "b_safe": min(b_cap, max(1, unclipped))}


def simulate_reas_path(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    horizon: int,
    *,
    allow_k1: bool = True,
    checkable_depths: Sequence[int] | None = None,
    max_batch_size: int = 8,
    k1_thresh: float = 0.90,
    reas_thresh: float = 0.72,
    shr_thresh: float = 0.40,
    shrink_m: float = 1.0,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    trace_latency_fn: Callable[[Mapping[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Simulate Serial, Fixed Batch B, L0 Static, L1b Leader-Only, and b* for ReASC."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = (
        _normalize_depths(checkable_depths, h)
        if checkable_depths is not None
        else (tuple(range(1, h + 1)) if allow_k1 else tuple(range(2, h + 1)))
    )
    lat_fn = trace_latency_fn if trace_latency_fn is not None else _default_trace_latency_s
    seq_h = list(traces[:h])
    ws_h = [float(x) for x in weights[:h]]

    def _run(batch_fn: Callable[[int, dict[str, Any]], int], *, allow_ov: bool) -> dict[str, Any]:
        k = 0
        batches: list[int] = []
        wait_s = 0.0
        ev_cur: dict[str, Any] = {"halted": False, "leader": None, "w1": 0.0, "w_tot": 0.0, "n_valid": 0}
        while k < h:
            b = int(batch_fn(k, ev_cur))
            k_next = min(h, k + max(1, b))
            batches.append(k_next - k)
            wait_s += max(float(lat_fn(tr)) for tr in seq_h[k:k_next])
            for d in d_cps:
                if k < d <= k_next:
                    ev = evaluate_reas_prefix(
                        seq_h[:d],
                        ws_h[:d],
                        h,
                        allow_k1=allow_k1,
                        checkable_depths=d_cps,
                        k1_thresh=k1_thresh,
                        reas_thresh=reas_thresh,
                        shr_thresh=shr_thresh,
                        shrink_m=shrink_m,
                        cluster_mode=cluster_mode,
                        angle_mode=angle_mode,
                    )
                    if ev["halted"]:
                        if not allow_ov and d < k_next:
                            raise AssertionError(f"ReASC overshot d={d} < k_next={k_next}")
                        tok = float(sum(int(t.get("total_tokens", 0)) for t in seq_h[:k_next]))
                        usd = float(sum(float(trace_cost_fn(t)) for t in seq_h[:k_next])) if trace_cost_fn else None
                        return {
                            "accepted": ev["leader"] is not None,
                            "canonical_answer": ev["leader"],
                            "k_used": d,
                            "calls_dispatched": k_next,
                            "extra_calls": k_next - d,
                            "n_rounds": len(batches),
                            "batch_sizes": tuple(batches),
                            "batch_wait_s": float(wait_s),
                            "cum_tokens": tok,
                            "cum_usd": usd,
                            "padded_slot_accessed": any(bool(t.get("_is_replay_pad")) for t in seq_h[:k_next]),
                        }
            k = k_next
            ev_cur = evaluate_reas_prefix(
                seq_h[:k],
                ws_h[:k],
                h,
                allow_k1=allow_k1,
                checkable_depths=d_cps,
                k1_thresh=k1_thresh,
                reas_thresh=reas_thresh,
                shr_thresh=shr_thresh,
                shrink_m=shrink_m,
                cluster_mode=cluster_mode,
                angle_mode=angle_mode,
            )
        raise AssertionError("ReASC did not terminate")

    # Static safe schedule at k=0: b*(0) then step=1 afterwards (or next d in d_cps)
    b0_stat = compute_reas_max_safe_batch(
        0, 0.0, 0.0, 0, h, allow_k1=allow_k1, checkable_depths=d_cps, max_batch_size=h,
        k1_thresh=k1_thresh, reas_thresh=reas_thresh, shr_thresh=shr_thresh, shrink_m=shrink_m,
    )["t_min"]

    ser = _run(lambda k, _ev: next(d for d in d_cps if d > k) - k, allow_ov=False)
    fix_b = _run(lambda k, _ev: min(b_cap, h - k), allow_ov=True)
    stat = _run(
        lambda k, _ev: min(b_cap, (b0_stat - k) if k < b0_stat else (next(d for d in d_cps if d > k) - k)),
        allow_ov=False,
    )
    l1b = _run(
        lambda k, ev: compute_reas_minimax_l1b_batch(
            k, ev["w1"], h, allow_k1=allow_k1, checkable_depths=d_cps, max_batch_size=b_cap,
            k1_thresh=k1_thresh, reas_thresh=reas_thresh, shr_thresh=shr_thresh, shrink_m=shrink_m,
        )["b_safe"],
        allow_ov=False,
    )
    bstar = _run(
        lambda k, ev: compute_reas_max_safe_batch(
            k, ev["w1"], ev["w_tot"], ev["n_valid"], h,
            allow_k1=allow_k1, checkable_depths=d_cps, max_batch_size=b_cap,
            k1_thresh=k1_thresh, reas_thresh=reas_thresh, shr_thresh=shr_thresh, shrink_m=shrink_m,
        )["b_star"],
        allow_ov=False,
    )
    for nm, out in (("fixed_batch", fix_b), ("protocol_safe_static", stat), ("level1b_leader_only", l1b), ("bstar", bstar)):
        if out["k_used"] != ser["k_used"] or out["canonical_answer"] != ser["canonical_answer"]:
            raise AssertionError(f"ReASC mismatch on {nm}: {out} vs {ser}")
    return {"serial": ser, "fixed_batch": fix_b, "protocol_safe_static": stat, "level1b_leader_only": l1b, "bstar": bstar}


def verify_reas_h_le_6_oracle(*, max_horizon: int = 6) -> dict[str, Any]:
    """Exhaustive H<=6 discrete suffix-tree oracle for monotone ReASC (allow_k1=True/False)."""
    cases: list[tuple[str, int, list[tuple[str | None, float]], int]] = [
        ("R_H4_k0", 4, [], 4),
        ("R_H4_k1_lo", 4, [("A", 0.5)], 3),
        ("R_H5_k2_split", 5, [("A", 0.8), ("B", 0.8)], 3),
        ("R_H6_k3_mix", 6, [("A", 0.8), ("B", 0.8), ("A", 0.4)], 3),
    ]
    checked = 0
    mismatches = 0
    l1b_ov = 0
    leaves = 0

    for _lbl, h, seq, b_cap in cases:
        if h > max_horizon:
            continue
        k = len(seq)
        p_tr = [_make_trace(c) for c, _ in seq]
        p_w = [float(w) for _, w in seq]
        wgrid = (0.0, 0.4, 0.85, 1.0) if (h - k) <= 3 else (0.0, 0.5, 1.0)
        seen = sorted({c for c, _ in seq if c is not None})
        alphabet = [(None, 0.0)] + [(c, float(w)) for c in seen + ["__U1__"] for w in wgrid]

        for allow_k1 in (True, False):
            d_cps = tuple(range(1, h + 1)) if allow_k1 else tuple(range(2, h + 1))
            # Ensure prefix is alive
            alive = True
            for d in d_cps:
                if d <= k and evaluate_reas_prefix(
                    p_tr[:d], p_w[:d], h, allow_k1=allow_k1, checkable_depths=d_cps, cluster_mode="legacy"
                )["halted"]:
                    alive = False
                    break
            if not alive:
                continue

            ev_k = evaluate_reas_prefix(p_tr, p_w, h, allow_k1=allow_k1, checkable_depths=d_cps, cluster_mode="legacy")
            earliest = h

            def _dfs(
                cur_d: int,
                cur_tr: list[dict[str, Any]],
                cur_w: list[float],
                *,
                _alpha: list[tuple[str | None, float]] = alphabet,
                _dcps: tuple[int, ...] = d_cps,
                _h: int = h,
                _ak1: bool = allow_k1,
            ) -> None:
                nonlocal earliest, leaves
                if cur_d >= earliest:
                    return
                nxt = cur_d + 1
                for ans, w in _alpha:
                    cur_tr.append(_make_trace(ans))
                    cur_w.append(0.0 if ans is None else float(w))
                    stopped = False
                    if nxt in _dcps:
                        ev = evaluate_reas_prefix(
                            cur_tr, cur_w, _h, allow_k1=_ak1, checkable_depths=_dcps, cluster_mode="legacy"
                        )
                        if ev["halted"] or nxt == _h:
                            earliest = min(earliest, nxt)
                            leaves += 1
                            stopped = True
                    if not stopped and nxt < earliest:
                        _dfs(nxt, cur_tr, cur_w)
                    cur_tr.pop()
                    cur_w.pop()

            _dfs(k, list(p_tr), list(p_w))
            ora_b = min(b_cap, earliest - k)
            closed = compute_reas_max_safe_batch(
                k, ev_k["w1"], ev_k["w_tot"], ev_k["n_valid"], h, allow_k1=allow_k1, checkable_depths=d_cps, max_batch_size=b_cap
            )
            l1b = compute_reas_minimax_l1b_batch(
                k, ev_k["w1"], h, allow_k1=allow_k1, checkable_depths=d_cps, max_batch_size=b_cap
            )
            checked += 1
            if int(closed["t_min"]) != earliest or int(closed["b_star"]) != ora_b:
                mismatches += 1
            if int(l1b["b_safe"]) > ora_b:
                l1b_ov += 1

    if mismatches or l1b_ov:
        raise AssertionError(f"ReASC H<=6 oracle failed: mismatches={mismatches}, l1b_ov={l1b_ov}")
    return {
        "configs_checked": checked,
        "total_leaves_verified": leaves,
        "oracle_mismatches": mismatches,
        "l1b_overshoots": l1b_ov,
    }


# ---------------------------------------------------------------------------
# Non-monotonicity boundaries: ClusterMean (multi-candidate) & Variance-Guarded
# ---------------------------------------------------------------------------

def evaluate_reas_cluster_mean_prefix(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    horizon: int,
    *,
    reas_thresh: float = 0.72,
    shr_thresh: float = 0.40,
    shrink_m: float = 1.0,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
) -> dict[str, Any]:
    """ReASC variant where confidence uses winning-cluster average weight W(c)/count(c)."""
    k = len(traces)
    if k == 0:
        return {"halted": False, "leader": None, "masses": {}, "counts": {}, "w_tot": 0.0}
    san = sanitize_prefix_traces(traces, k)
    canons = _prefix_canons(san, cluster_mode=cluster_mode, angle_mode=angle_mode)
    masses: dict[str, float] = {}
    counts: dict[str, int] = {}
    w_tot = 0.0
    for tr, c, w in zip(san, canons, weights[:k], strict=True):
        valid = c is not None and (not _is_truncated_trace(tr)) and (not tr.get("skip_prm"))
        if valid and c is not None:
            wv = float(w)
            masses[c] = masses.get(c, 0.0) + wv
            counts[c] = counts.get(c, 0) + 1
            w_tot += wv
    if not masses:
        return {"halted": k == horizon, "leader": None, "masses": masses, "counts": counts, "w_tot": w_tot}
    leader = max(masses, key=lambda ans: masses[ans])
    w1 = float(masses[leader])
    c1 = int(counts[leader])
    conc = w1 / max(1.0, w_tot + 0.5)
    cmean = w1 / max(1, c1)
    s_shr = w1 / (float(k) + float(shrink_m))
    halted = (k == horizon) or (k >= 2 and min(conc, cmean) >= float(reas_thresh) and s_shr >= float(shr_thresh))
    return {"halted": halted, "leader": leader, "masses": masses, "counts": counts, "w_tot": w_tot}


def compute_reas_cluster_mean_safe_batch(
    masses: Mapping[str, float],
    counts: Mapping[str, int],
    w_tot: float,
    k: int,
    horizon: int,
    *,
    max_batch_size: int = 8,
    reas_thresh: float = 0.72,
    shr_thresh: float = 0.40,
    shrink_m: float = 1.0,
) -> dict[str, Any]:
    """Exact O(k * (H-k)) multi-candidate extremal safe batch for ReASC-ClusterMean."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    cands: list[tuple[float, int]] = [(float(masses[c]), int(counts[c])) for c in masses]
    cands.append((0.0, 0))  # unseen candidate

    t_min = h
    for t in range(max(2, k + 1), h):
        s = t - k
        triggers = False
        for w_c, n_c in cands:
            w_new = w_c + float(s)
            n_new = n_c + int(s)
            w_tot_new = float(w_tot) + float(s)
            # Check if candidate beats all existing candidates at t
            max_other = max((float(masses[c]) for c in masses if abs(float(masses[c]) - w_c) > 1e-12 or int(counts[c]) != n_c), default=0.0)
            if len(masses) > 0 and w_c == 0.0 and n_c == 0:
                max_other = max(float(v) for v in masses.values())
            if w_new >= max_other:
                conc = w_new / max(1.0, w_tot_new + 0.5)
                cmean = w_new / max(1, n_new)
                s_shr = w_new / (float(t) + float(shrink_m))
                if min(conc, cmean) >= float(reas_thresh) and s_shr >= float(shr_thresh):
                    triggers = True
                    break
        if triggers:
            t_min = int(t)
            break

    unclipped = t_min - k
    return {"k": k, "t_min": t_min, "b_star": min(b_cap, max(1, unclipped))}


def audit_compiler_non_monotonicity_boundaries() -> dict[str, Any]:
    """Construct explicit counterexamples & safe lower bounds at both non-monotonicity boundaries."""
    # Boundary 1: ReASC-ClusterMean where runner-up B has higher mean than leader A
    # At k=4, H=8: A has [0.35, 0.35, 0.35] (W_A=1.05, cnt=3, mean=0.35); B has [1.00] (W_B=1.00, cnt=1, mean=1.00)
    h1 = 8
    tr1 = [_make_trace("A"), _make_trace("A"), _make_trace("A"), _make_trace("B")]
    w1 = [0.35, 0.35, 0.35, 1.00]
    ev1 = evaluate_reas_cluster_mean_prefix(tr1, w1, h1, cluster_mode="legacy")
    assert not ev1["halted"] and ev1["leader"] == "A"
    # Naive single-leader extremal (only testing leader A + s*1.0) misses runner-up B overtaking at k=7!
    b_single_leader = compute_reas_max_safe_batch(
        4, 1.05, 2.05, 4, h1, allow_k1=False, checkable_depths=tuple(range(2, h1 + 1)), max_batch_size=4
    )["b_star"]
    b_multi_exact = compute_reas_cluster_mean_safe_batch(
        ev1["masses"], ev1["counts"], ev1["w_tot"], 4, h1, max_batch_size=4
    )["b_star"]
    # Appending 3 x ("B", 1.0) halts at k=7, whereas single-leader A needs s=4 (k=8)!
    ev_b3 = evaluate_reas_cluster_mean_prefix(
        tr1 + [_make_trace("B")] * 3, w1 + [1.0, 1.0, 1.0], h1, cluster_mode="legacy"
    )
    assert ev_b3["halted"] is True
    assert b_single_leader == 4 and b_multi_exact == 3

    # Verify multi-candidate exact rule has 0 mismatches on H<=5 oracle
    cm_oracle_checked = 0
    cm_oracle_mismatches = 0
    for seq in [[], [("A", 0.45)], [("A", 0.45), ("A", 0.45), ("B", 0.85)]]:
        h_o = 5
        p_t = [_make_trace(c) for c, _ in seq]
        p_w = [float(w) for _, w in seq]
        ev_p = evaluate_reas_cluster_mean_prefix(p_t, p_w, h_o, cluster_mode="legacy")
        if ev_p["halted"]:
            continue
        earliest = h_o

        def _dfs_cm(cd: int, ct: list[dict[str, Any]], cw: list[float], *, _ho: int = h_o) -> None:
            nonlocal earliest
            if cd >= earliest:
                return
            nxt = cd + 1
            for ans in ("A", "B", "__U__"):
                for wt in (0.45, 0.85, 1.0):
                    ct.append(_make_trace(ans))
                    cw.append(wt)
                    ev = evaluate_reas_cluster_mean_prefix(ct, cw, _ho, cluster_mode="legacy")
                    if ev["halted"] or nxt == _ho:
                        earliest = min(earliest, nxt)
                    elif nxt < earliest:
                        _dfs_cm(nxt, ct, cw)
                    ct.pop()
                    cw.pop()

        _dfs_cm(len(seq), list(p_t), list(p_w))
        b_ex = compute_reas_cluster_mean_safe_batch(
            ev_p["masses"], ev_p["counts"], ev_p["w_tot"], len(seq), h_o, max_batch_size=5
        )
        cm_oracle_checked += 1
        if int(b_ex["t_min"]) != earliest:
            cm_oracle_mismatches += 1
    assert cm_oracle_mismatches == 0

    # Boundary 2: True non-extremal Variance-Guarded rule (requires Var(w_i in leader) <= 0.02 and W1/(k+1) >= 0.35)
    # At k=2, H=6: A has [0.50, 0.50] (W_A=1.0, Var=0.0).
    # Extremal weight 1.0 raises variance at k=3 to ((0.5-0.667)^2*2 + (1-0.667)^2)/3 = 0.0556 > 0.02 -> stays alive!
    # Interior weight 0.50 keeps variance 0.0 <= 0.02 and W_A/(3+1)=1.5/4=0.375 >= 0.35 -> halts at k=3!
    def _var_guarded_halts(ws_a: list[float], k_tot: int) -> bool:
        if k_tot == 6:
            return True
        if len(ws_a) < 2 or k_tot < 2:
            return False
        mu = sum(ws_a) / len(ws_a)
        var = sum((x - mu) ** 2 for x in ws_a) / len(ws_a)
        return (sum(ws_a) / (k_tot + 1.0)) >= 0.35 and var <= 0.02

    ws_k2 = [0.50, 0.50]
    assert not _var_guarded_halts(ws_k2, 2)
    # Extremal endpoint 1.0 fails to detect k=3 halt (would wait until k=5 where 3x1.0 lowers or... wait check 1.0 vs 0.5)
    extremal_t_min = next((t for t in range(3, 7) if _var_guarded_halts(ws_k2 + [1.0] * (t - 2), t)), 6)
    interior_halt_k3 = _var_guarded_halts(ws_k2 + [0.50], 3)
    # Provably zero-overshoot conservative lower bound drops the variance gate and uses monotone support only:
    # (1.0 + s) / (k + s + 1) >= 0.35 -> s=1 (k=3) -> b_lower = 1 <= true b*(h_2)=1!
    safe_lb_t = next((t for t in range(3, 7) if (sum(ws_k2) + (t - 2)) / (t + 1.0) >= 0.35), 6)
    assert interior_halt_k3 is True
    assert extremal_t_min > 3
    assert safe_lb_t == 3

    return {
        "boundary_1_cluster_mean": {
            "counterexample_prefix": {"A_weights": [0.35, 0.35, 0.35], "B_weights": [1.0], "horizon": h1},
            "single_leader_extremal_b_overshoots": int(b_single_leader),
            "multi_candidate_exact_b": int(b_multi_exact),
            "h5_oracle_configs_checked": cm_oracle_checked,
            "h5_oracle_mismatches": cm_oracle_mismatches,
        },
        "boundary_2_variance_guarded": {
            "counterexample_prefix_A_weights": [0.50, 0.50],
            "horizon": 6,
            "extremal_01_endpoint_t_min": int(extremal_t_min),
            "interior_0.5_halts_at_k": 3,
            "extremal_overshoots": bool(extremal_t_min > 3),
            "conservative_monotone_relaxation_t_min": int(safe_lb_t),
            "conservative_relaxation_zero_overshoot": bool(safe_lb_t <= 3),
        },
    }


__all__ = [
    "audit_compiler_non_monotonicity_boundaries",
    "compute_esc_max_safe_batch",
    "compute_f2r_max_safe_batch",
    "compute_reas_cluster_mean_safe_batch",
    "compute_reas_max_safe_batch",
    "compute_reas_minimax_l1b_batch",
    "compute_votelock_max_safe_batch",
    "compute_votelock_minimax_l1b_batch",
    "compute_votelock_protocol_safe_static_schedule",
    "evaluate_reas_cluster_mean_prefix",
    "evaluate_reas_prefix",
    "evaluate_votelock_decision",
    "simulate_esc_path",
    "simulate_f2r_path",
    "simulate_reas_path",
    "simulate_votelock_path",
    "verify_f2r_esc_h_le_6_oracle",
    "verify_reas_h_le_6_oracle",
    "verify_votelock_h_le_6_oracle",
]
