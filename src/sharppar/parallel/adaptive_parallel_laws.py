"""Fair same-B Pareto DP solvers and adaptive parallelism advantage laws (WP19 P0/P1).

Implements:
  - P0 exact same-B fixed-schedule Pareto DP solvers across arbitrary horizons H <= 64,
    with full composition enumeration cross-checks for small H and exact overshoot
    cost-to-match computation (``eps_match``).
  - Protocol-safe zero-overshoot static schedule construction ``pi^{stat,safe}_B``
    with per-depth worst-case tightness witnesses.
  - P1 prefix accept/reject margin profiling, exact slot-level reciprocal batch-size
    identities, tight protocol-safe round upper bounds, four-factor mechanism
    decompositions, and clearly tagged Tier-2 empirical-kernel H <= 64 scaling.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .certification import _require_finite_real, _require_strict_int
from .policy_engine import (
    DecisionConfig,
    PolicySpec,
    PrefixState,
)
from .sharp_parallel import (
    _synthesize_extremal_accept_state,
    _synthesize_extremal_reject_state,
    _validate_checkable_depths,
    compute_max_safe_batch_from_state,
    evaluate_certified_depth_decision,
    precompute_full_depth_states,
    simulate_fixed_batch_schedule_path,
    simulate_safe_parallel_path,
)
from .stopping_theory import _make_trace


def _normalize_batch_wait(trace: Mapping[str, Any]) -> float:
    raw = trace.get("latency_s")
    if raw is None:
        return 0.0
    val = _require_finite_real(raw, "trace['latency_s']")
    if val < 0.0:
        raise ValueError(f"trace['latency_s'] must be >= 0.0, got {val}")
    return val


def enumerate_compositions_capped(
    horizon: int,
    max_batch_size: int,
    *,
    min_first_batch: int = 1,
) -> list[tuple[int, ...]]:
    """Enumerate all integer batch schedules summing to ``horizon`` with batch sizes in ``1..max_batch_size``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    b0_min = _require_strict_int(min_first_batch, "min_first_batch", min_value=1)
    if b0_min > min(h, b_cap):
        return []

    out: list[tuple[int, ...]] = []
    cur: list[int] = []

    def _dfs(pos: int) -> None:
        if pos == h:
            out.append(tuple(cur))
            return
        step_min = b0_min if pos == 0 else 1
        step_max = min(b_cap, h - pos)
        for step in range(step_min, step_max + 1):
            cur.append(step)
            _dfs(pos + step)
            cur.pop()

    _dfs(0)
    return out


def build_fixed_schedule_edge_matrices(
    exit_k_1d: np.ndarray | Sequence[int],
    horizon: int,
    *,
    lat_matrix: np.ndarray | None = None,
    cum_cost_matrix: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Precompute ``(H+1, H+1)`` upper-triangular per-problem mean edge matrices for fixed batch DP.

    For edge ``(u -> v)`` with ``0 <= u < v <= horizon``:
      - ``extra_calls[u, v]``: mean ``sum_{i: u < K_i <= v} (v - K_i) / N``
      - ``rounds[u, v]``: mean ``sum_{i: K_i > u} 1 / N``
      - ``wait_s[u, v]``: mean ``sum_{i: K_i > u} max_{u < t <= v} L_{i, t} / N`` (if ``lat_matrix``)
      - ``extra_cost[u, v]``: mean ``sum_{i: u < K_i <= v} (C_i(v) - C_i(K_i)) / N`` (if ``cum_cost_matrix``)
    """
    h = _require_strict_int(horizon, "horizon", min_value=1)
    ek = np.asarray(exit_k_1d, dtype=np.int64)
    if ek.ndim != 1 or ek.size == 0:
        raise ValueError("exit_k_1d must be a non-empty 1D array")
    if int(np.min(ek)) < 1 or int(np.max(ek)) > h:
        raise ValueError(f"exit_k_1d values must lie in 1..{h}, got [{np.min(ek)}, {np.max(ek)}]")
    n = int(ek.size)

    if lat_matrix is not None:
        lat = np.asarray(lat_matrix, dtype=np.float64)
        if lat.shape != (n, h):
            raise ValueError(f"lat_matrix shape {lat.shape} != expected ({n}, {h})")
    else:
        lat = None

    if cum_cost_matrix is not None:
        cc = np.asarray(cum_cost_matrix, dtype=np.float64)
        if cc.shape == (n, h):
            cc_full = np.zeros((n, h + 1), dtype=np.float64)
            cc_full[:, 1:] = cc
        elif cc.shape == (n, h + 1):
            cc_full = cc
        else:
            raise ValueError(f"cum_cost_matrix shape {cc.shape} != ({n}, {h}) or ({n}, {h + 1})")
        serial_cost = cc_full[np.arange(n), ek]
    else:
        cc_full = None
        serial_cost = None

    extra_calls = np.zeros((h + 1, h + 1), dtype=np.float64)
    rounds = np.zeros((h + 1, h + 1), dtype=np.float64)
    out: dict[str, np.ndarray] = {"extra_calls": extra_calls, "rounds": rounds}
    if lat is not None:
        wait_s = np.zeros((h + 1, h + 1), dtype=np.float64)
        out["wait_s"] = wait_s
    if cc_full is not None:
        extra_cost = np.zeros((h + 1, h + 1), dtype=np.float64)
        out["extra_cost"] = extra_cost

    for u in range(h):
        active = ek > u
        surv_prob = float(np.mean(active))
        if not np.any(active):
            continue
        cur_max_lat = np.zeros(n, dtype=np.float64) if lat is not None else None
        for v in range(u + 1, h + 1):
            rounds[u, v] = surv_prob
            in_edge = active & (ek <= v)
            if np.any(in_edge):
                extra_calls[u, v] = float(np.sum(v - ek[in_edge])) / float(n)
                if cc_full is not None and serial_cost is not None:
                    out["extra_cost"][u, v] = float(np.sum(cc_full[in_edge, v] - serial_cost[in_edge])) / float(n)
            if cur_max_lat is not None and lat is not None:
                cur_max_lat = np.maximum(cur_max_lat, lat[:, v - 1])
                out["wait_s"][u, v] = float(np.sum(cur_max_lat[active])) / float(n)
    return out


def _prune_pareto_labels(
    labels: list[tuple[float, float, tuple[int, ...]]],
    *,
    tol: float,
) -> list[tuple[float, float, tuple[int, ...]]]:
    """Sort and keep exact non-dominated ``(cost, obj, schedule)`` labels."""
    if not labels:
        return []
    # Prefer strictly lower cost; break cost/obj ties by preferring larger early batches / fewer rounds.
    ordered = sorted(
        labels,
        key=lambda x: (
            round(float(x[0]) / max(tol, 1e-15)),
            float(x[0]),
            float(x[1]),
            len(x[2]),
            tuple(-b for b in x[2]),
        ),
    )
    pruned: list[tuple[float, float, tuple[int, ...]]] = []
    best_obj = float("inf")
    for c_val, o_val, sched in ordered:
        if o_val < best_obj - tol:
            if pruned and abs(c_val - pruned[-1][0]) <= tol:
                pruned[-1] = (c_val, o_val, sched)
            else:
                pruned.append((c_val, o_val, sched))
            best_obj = o_val
    return pruned


def solve_exact_fixed_schedule_pareto_dp(
    horizon: int,
    max_batch_size: int,
    *,
    cost_edge: np.ndarray,
    obj_edge: np.ndarray,
    min_first_batch: int = 1,
    tol: float = 1e-12,
) -> list[dict[str, Any]]:
    """Compute exact non-dominated ``(extra_cost, obj)`` Pareto frontier on the ``0 -> H`` DAG."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    b0_min = _require_strict_int(min_first_batch, "min_first_batch", min_value=1)
    c_mat = np.asarray(cost_edge, dtype=np.float64)
    o_mat = np.asarray(obj_edge, dtype=np.float64)
    if c_mat.shape != (h + 1, h + 1) or o_mat.shape != (h + 1, h + 1):
        raise ValueError(f"Edge matrices must have shape ({h + 1}, {h + 1})")

    dp: list[list[tuple[float, float, tuple[int, ...]]]] = [[] for _ in range(h + 1)]
    dp[0] = [(0.0, 0.0, ())]

    for u in range(h):
        if not dp[u]:
            continue
        step_min = b0_min if u == 0 else 1
        step_max = min(b_cap, h - u)
        for step in range(step_min, step_max + 1):
            v = u + step
            dc = float(c_mat[u, v])
            do = float(o_mat[u, v])
            for c_u, o_u, s_u in dp[u]:
                dp[v].append((c_u + dc, o_u + do, s_u + (step,)))
        if u + 1 <= h and dp[u + 1]:
            dp[u + 1] = _prune_pareto_labels(dp[u + 1], tol=tol)

    final_labels = _prune_pareto_labels(dp[h], tol=tol)
    return [
        {
            "schedule": list(sched),
            "extra_cost": float(c_val),
            "obj": float(o_val),
            "n_steps": len(sched),
        }
        for c_val, o_val, sched in final_labels
    ]


def select_best_fixed_under_cap(
    frontier: Sequence[Mapping[str, Any]],
    *,
    max_extra_cost: float,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Select minimum-objective point on ``frontier`` satisfying ``extra_cost <= max_extra_cost + tol``."""
    if not frontier:
        raise ValueError("Pareto frontier must be non-empty")
    cap = float(max_extra_cost)
    elig = [dict(pt) for pt in frontier if float(pt["extra_cost"]) <= cap + tol]
    if not elig:
        raise ValueError(f"No frontier point satisfies extra_cost <= {cap}")
    return min(elig, key=lambda pt: (float(pt["obj"]), float(pt["extra_cost"]), len(pt["schedule"])))


def compute_overshoot_price_to_match(
    frontier: Sequence[Mapping[str, Any]],
    *,
    target_obj: float,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Return minimal extra cost ``eps_match`` needed for a fixed schedule on ``frontier`` to reach ``target_obj``."""
    if not frontier:
        raise ValueError("Pareto frontier must be non-empty")
    target = float(target_obj)
    ordered = sorted(frontier, key=lambda pt: (float(pt["extra_cost"]), float(pt["obj"])))
    for pt in ordered:
        if float(pt["obj"]) <= target + tol:
            return {
                "matchable": True,
                "eps_match": float(pt["extra_cost"]),
                "matched_obj": float(pt["obj"]),
                "target_obj": target,
                "gap_below_best_zero_extra": float(ordered[0]["obj"]) - target,
                "schedule": list(pt["schedule"]),
            }
    best_unconstrained = ordered[-1]
    return {
        "matchable": False,
        "eps_match": None,
        "matched_obj": float(best_unconstrained["obj"]),
        "target_obj": target,
        "best_fixed_gap_above_target": float(best_unconstrained["obj"]) - target,
        "best_unconstrained_cost": float(best_unconstrained["extra_cost"]),
        "schedule": list(best_unconstrained["schedule"]),
    }


def _make_traces_from_leader_and_rival(
    u: int,
    w1: float,
    w2: float,
    *,
    slot2_distinct_family: bool,
    force_distinct_slot2: bool = True,
    leader_side: str = "A",
    rival_side: str = "B",
    all_valid_zero_tail: bool = False,
) -> tuple[list[dict[str, Any]], list[float]] | None:
    """Build a strictly realizable length-``u`` prefix with exact masses ``w1`` (leader) and ``w2`` (rival)."""
    if u == 0:
        return [], []
    if w1 < -1e-12 or w2 < -1e-12 or w2 > w1 + 1e-12:
        return None
    n1 = 0 if w1 <= 1e-12 else math.ceil(w1 - 1e-12)
    n2 = 0 if w2 <= 1e-12 else math.ceil(w2 - 1e-12)
    if n1 + n2 > u:
        return None

    def _split_weights(total: float, n_slots: int) -> list[float]:
        if n_slots <= 0:
            return []
        if total >= float(n_slots) - 1e-12:
            return [1.0] * n_slots
        out = [1.0] * (n_slots - 1) + [max(0.0, float(total) - float(n_slots - 1))]
        return [min(1.0, max(0.0, val)) for val in out]

    w1_parts = _split_weights(float(w1), n1)
    w2_parts = _split_weights(float(w2), n2)

    items: list[tuple[str | None, float]] = [("__A__", val) for val in w1_parts]
    items.extend(("__B__", val) for val in w2_parts)
    while len(items) < u:
        if all_valid_zero_tail:
            items.append((f"__Z{len(items)}__", 0.0))
        else:
            items.append((None, 0.0))

    traces: list[dict[str, Any]] = []
    weights: list[float] = []
    for idx, (cand, wt) in enumerate(items):
        if idx == 0:
            side = leader_side
        elif idx == 1:
            if slot2_distinct_family and force_distinct_slot2:
                side = rival_side
            else:
                side = leader_side
        else:
            side = leader_side
        traces.append(_make_trace(cand, side=side))
        weights.append(float(wt))
    return traces, weights


def _build_synthetic_prefix_state_seq(
    u: int,
    w1: float,
    w2: float,
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    d_cps: tuple[int, ...],
    *,
    slot2_distinct_family: bool,
    force_distinct_slot2: bool,
    all_valid_zero_tail: bool,
    exact_tie_aware: bool,
    banded: bool = True,
) -> PrefixState | None:
    """Incrementally verify non-halting across ``d <= u`` and build exact realizable ``PrefixState`` in O(u)."""
    if u == 0 or w1 < -1e-12 or w2 < -1e-12 or w2 > w1 + 1e-12:
        return None
    n1 = 0 if w1 <= 1e-12 else math.ceil(w1 - 1e-12)
    n2 = 0 if w2 <= 1e-12 else math.ceil(w2 - 1e-12)
    if n1 + n2 > u:
        return None

    if banded:
        def _split_banded(tot: float, cnt: int) -> list[float]:
            if cnt <= 0:
                return []
            if tot >= float(cnt) - 1e-12:
                return [1.0] * cnt
            first = max(0.0, min(1.0, float(tot) - float(cnt - 1)))
            return [first] + [1.0] * (cnt - 1)

        a_parts = _split_banded(float(w1), n1)
        b_parts = _split_banded(float(w2), n2)
        tau = float(config.tau)
        m = float(parent_policy.shrink_m)
        d_set = {d for d in d_cps if d <= u}

        a_idx = b_idx = 0
        n_free = u - n1 - n2
        w1_cur = w2_cur = 0.0
        cands_b: list[str | None] = []
        valid_list_b: list[bool] = []
        side_list_b: list[str] = []

        for t in range(1, u + 1):
            rem_slots = u - t
            rem_a = n1 - a_idx
            rem_b = n2 - b_idx
            need_surv = max(0.0, tau * (float(horizon) + m) - float(horizon - t) + 1e-4) if t in d_set else 0.0
            can_skip_a = (a_idx < n1) and (rem_slots >= rem_a + rem_b) and (w1_cur + 1e-9 >= need_surv)
            if not can_skip_a and a_idx < n1:
                ans, wt = "__A__", a_parts[a_idx]
                a_idx += 1
                w1_cur += wt
            elif b_idx < n2 and (n_free == 0 or (t == 2 and slot2_distinct_family and force_distinct_slot2)):
                ans, wt = "__B__", b_parts[b_idx]
                b_idx += 1
                w2_cur += wt
            elif n_free > 0:
                ans = f"__Z{t}__" if all_valid_zero_tail else None
                wt = 0.0
                n_free -= 1
            elif b_idx < n2:
                ans, wt = "__B__", b_parts[b_idx]
                b_idx += 1
                w2_cur += wt
            else:
                ans, wt = "__A__", a_parts[a_idx]
                a_idx += 1
                w1_cur += wt

            sd = "B" if (t == 2 and slot2_distinct_family and force_distinct_slot2) else "A"
            cands_b.append(ans)
            valid_list_b.append(ans is not None)
            side_list_b.append(sd)

            if t in d_set or t == u:
                masses_l: list[tuple[str, float]] = []
                if w1_cur > 0.0:
                    masses_l.append(("__A__", float(w1_cur)))
                if w2_cur > 0.0:
                    masses_l.append(("__B__", float(w2_cur)))
                if w1_cur >= w2_cur and masses_l:
                    lead, w1v, ru, w2v, ru_early = (
                        "__A__", float(w1_cur), ("__B__" if w2_cur > 0.0 else None), float(w2_cur), False
                    )
                elif masses_l:
                    lead, w1v, ru, w2v, ru_early = (
                        "__B__", float(w2_cur), ("__A__" if w1_cur > 0.0 else None), float(w1_cur), True
                    )
                else:
                    lead, w1v, ru, w2v, ru_early = None, 0.0, None, 0.0, False

                k2_bv = bool(t >= 2 and valid_list_b[0] and valid_list_b[1])
                k2_sa = bool(k2_bv and cands_b[0] == cands_b[1])
                k2_df = bool(t >= 2 and side_list_b[0] != "" and side_list_b[1] != "" and side_list_b[0] != side_list_b[1])
                st_t = PrefixState(
                    k=t,
                    horizon=horizon,
                    remaining=horizon - t,
                    masses=tuple(masses_l),
                    leader=lead,
                    w1=w1v,
                    runner_up=ru,
                    w2=w2v,
                    runner_up_earlier=ru_early,
                    valid_mask=tuple(valid_list_b),
                    family_tags=tuple(side_list_b),
                    k2_both_valid=k2_bv,
                    k2_same_answer=k2_sa,
                    k2_distinct_families=k2_df,
                    k2_het_agree=bool(k2_sa and k2_df),
                    cum_tokens=0.0,
                    cum_usd=None,
                )
                if t in d_set:
                    dec = evaluate_certified_depth_decision(
                        st_t, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
                    )
                    if dec["action"] != "continue":
                        return None
                if t == u:
                    return st_t
        return None

    built = _make_traces_from_leader_and_rival(
        u,
        w1,
        w2,
        slot2_distinct_family=slot2_distinct_family,
        force_distinct_slot2=force_distinct_slot2,
        all_valid_zero_tail=all_valid_zero_tail,
    )
    if built is None:
        return None
    traces, weights = built

    d_set = {d for d in d_cps if d <= u}
    mass_map: dict[str, float] = {}
    valid_list: list[bool] = []
    side_list: list[str] = []

    for idx in range(u):
        tr = traces[idx]
        wt = float(weights[idx])
        cand = tr.get("extracted_answer")
        sd = str(tr.get("side") or "A")
        side_list.append(sd)
        if cand is not None:
            valid_list.append(True)
            mass_map[cand] = mass_map.get(cand, 0.0) + wt
        else:
            valid_list.append(False)

        d = idx + 1
        if d in d_set or d == u:
            masses = tuple(mass_map.items())
            if masses:
                ranked = sorted(
                    enumerate(masses),
                    key=lambda kv: (-float(kv[1][1]), kv[0]),
                )
                lead_idx, (leader, w1_cur) = ranked[0]
                if len(ranked) > 1:
                    ru_idx, (runner_up, w2_cur) = ranked[1]
                    ru_earlier = bool(ru_idx < lead_idx)
                else:
                    runner_up = None
                    w2_cur = 0.0
                    ru_earlier = False
            else:
                leader = None
                w1_cur = 0.0
                runner_up = None
                w2_cur = 0.0
                ru_earlier = False

            k2_bv = bool(d >= 2 and valid_list[0] and valid_list[1])
            c0 = traces[0].get("extracted_answer")
            c1 = traces[1].get("extracted_answer") if d >= 2 else None
            k2_sa = bool(k2_bv and c0 == c1)
            k2_df = bool(d >= 2 and side_list[0] != "" and side_list[1] != "" and side_list[0] != side_list[1])
            k2_ha = bool(k2_sa and k2_df)

            st_d = PrefixState(
                k=d,
                horizon=horizon,
                remaining=horizon - d,
                masses=masses,
                leader=leader,
                w1=float(w1_cur),
                runner_up=runner_up,
                w2=float(w2_cur),
                runner_up_earlier=ru_earlier,
                valid_mask=tuple(valid_list),
                family_tags=tuple(side_list),
                k2_both_valid=k2_bv,
                k2_same_answer=k2_sa,
                k2_distinct_families=k2_df,
                k2_het_agree=k2_ha,
                cum_tokens=0.0,
                cum_usd=None,
            )
            if d in d_set:
                dec = evaluate_certified_depth_decision(
                    st_d,
                    parent_policy,
                    config,
                    checkable_depths=d_cps,
                    exact_tie_aware=exact_tie_aware,
                )
                if dec["action"] != "continue":
                    return None
            if d == u:
                return st_d
    return None


def _collect_boundary_nonhalted_prefixes(
    u: int,
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    d_cps: tuple[int, ...],
    *,
    slot2_distinct_family: bool,
    exact_tie_aware: bool,
) -> list[tuple[PrefixState | None, str]]:
    """Generate compact exact boundary prefixes at depth ``u`` that do NOT halt <= ``u``."""
    if u == 0:
        return [(None, "empty_k0")]

    m = float(parent_policy.shrink_m)
    tau = float(config.tau)
    next_d = min(d for d in d_cps if d > u)
    next_parent = min((c for c in parent_policy.checkpoints if c > u), default=horizon)
    prev_ds = [d for d in d_cps if d <= u]
    last_prev_d = prev_ds[-1] if prev_ds else 0
    c_prev = max((c for c in parent_policy.checkpoints if c <= u), default=0)

    rej_lb = max(
        0.0,
        max((tau * (float(horizon) + m) - float(horizon - d) for d in prev_ds), default=0.0) + 1e-4,
    )
    cutoffs: list[float] = [0.0, float(u), min(float(u), rej_lb)]
    if 0.5 * float(horizon) - 1e-4 <= float(u):
        cutoffs.append(max(0.0, 0.5 * float(horizon) - 1e-4))

    local_denoms = sorted({float(horizon) + m, float(next_parent) + m, float(next_parent) + 1.0 + m, 2.0 + m})
    for denom in local_denoms:
        raw = tau * denom
        for off in (-1e-4, 1e-4):
            cand_w = raw + off
            if 0.0 <= cand_w <= float(u):
                cutoffs.append(float(cand_w))
        for step_s in (next_d - u, next_parent - u, 1):
            val_acc = raw - float(step_s) + 1e-4
            if 0.0 <= val_acc <= float(u):
                cutoffs.append(val_acc)
        for d_ref in sorted({u, last_prev_d, next_d}):
            rem_w = raw - float(horizon - d_ref)
            for eps in (-1e-4, 1e-4):
                val = rem_w + eps
                if 0.0 <= val <= float(u):
                    cutoffs.append(float(val))
    if c_prev > 0:
        for denom in (float(c_prev) + m, float(c_prev) + 1.0 + m):
            val_cp = tau * denom - 1e-4
            if 0.0 <= val_cp <= float(u):
                cutoffs.append(val_cp)
    for step_rem in (horizon - next_d, max(0, next_parent - next_d), 0):
        for eps in (-1e-4, 1e-4, 1.0 + 1e-4):
            val = float(step_rem) + eps
            if 0.0 <= val <= float(u):
                cutoffs.append(val)
    uniq_w1 = sorted({round(val, 8) for val in cutoffs if 0.0 <= val <= float(u)})

    candidates: list[tuple[PrefixState | None, str]] = []
    seen_sigs: set[tuple[Any, ...]] = set()
    for w1 in uniq_w1:
        n1_cnt = 0 if w1 <= 1e-12 else math.ceil(w1 - 1e-12)
        rem_cap = float(u) - float(n1_cnt)
        w2_opts: set[float] = {0.0}
        if rem_cap > 0.0:
            max_w2 = min(w1, rem_cap)
            w2_opts.add(round(max_w2, 8))
            for d_rem in (horizon - next_d, max(0, next_parent - next_d), 1):
                val = w1 - float(d_rem) + 1e-4
                if 0.0 <= val <= max_w2:
                    w2_opts.add(round(val, 8))
        for w2 in sorted(w2_opts):
            n2_cnt = 0 if w2 <= 1e-12 else math.ceil(w2 - 1e-12)
            has_free = (n1_cnt + n2_cnt) < u
            het_opts = (True, False) if (slot2_distinct_family and u >= 2) else (False,)
            banded_opts = (True, False) if has_free else (True,)
            valid_opts = (False, True) if (u <= 2 and has_free) else (False,)
            for force_het in het_opts:
                for banded in banded_opts:
                    for valid_tail in valid_opts:
                        st_u = _build_synthetic_prefix_state_seq(
                            u,
                            w1,
                            w2,
                            horizon,
                            parent_policy,
                            config,
                            d_cps,
                            slot2_distinct_family=slot2_distinct_family,
                            force_distinct_slot2=force_het,
                            all_valid_zero_tail=valid_tail,
                            exact_tie_aware=exact_tie_aware,
                            banded=banded,
                        )
                        if st_u is None:
                            continue
                        sig = (round(st_u.w1, 7), round(st_u.w2, 7), st_u.valid_mask[: min(2, u)], st_u.k2_het_agree)
                        if sig not in seen_sigs:
                            seen_sigs.add(sig)
                            candidates.append((st_u, f"boundary(w1={w1:.4g},w2={w2:.4g})"))
    return candidates


def compute_protocol_safe_static_schedule(
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    slot2_distinct_family: bool | None = None,
    exact_tie_aware: bool = False,
    observed_nonhalted_prefixes: Mapping[int, Sequence[PrefixState]] | None = None,
) -> dict[str, Any]:
    """Construct worst-case zero-overshoot static schedule ``pi^{stat,safe}_B`` with step witnesses."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    if parent_policy.horizon != h:
        raise ValueError(f"parent_policy.horizon={parent_policy.horizon} != horizon={h}")
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    s2_het = bool(parent_policy.het_tier1_agree) if slot2_distinct_family is None else bool(slot2_distinct_family)

    # First evaluate u=0 once: no trajectory can stop strictly before k_min_wc = t_min(empty).
    info0 = compute_max_safe_batch_from_state(
        None,
        h,
        parent_policy,
        config,
        checkable_depths=d_cps,
        max_batch_size=b_cap,
        slot2_distinct_family=s2_het,
        exact_tie_aware=exact_tie_aware,
        include_witness=True,
    )
    k_min_wc = int(info0["t_min"])

    per_depth: dict[int, dict[str, Any]] = {
        0: {
            "u": 0,
            "t_wc": k_min_wc,
            "unclipped_safe_step": k_min_wc,
            "b_stat_safe": min(b_cap, max(1, k_min_wc)),
            "witness_source": "empty_k0",
            "binding_reason": str(info0["binding_reason"]),
            "witness": info0["tightness_witness"],
        }
    }

    for u in range(1, h):
        next_d = min(d for d in d_cps if d > u)
        # Pre-active region O(1) skip: before k_min_wc, worst-case stop depth is k_min_wc
        if u < k_min_wc and not (observed_nonhalted_prefixes and u in observed_nonhalted_prefixes):
            unclipped = int(k_min_wc - u)
            per_depth[u] = {
                "u": u,
                "t_wc": k_min_wc,
                "unclipped_safe_step": unclipped,
                "b_stat_safe": min(b_cap, max(1, unclipped)),
                "witness_source": "pre_kmin_bound",
                "binding_reason": str(info0["binding_reason"]),
                "witness": None,
            }
            continue

        cand_list = _collect_boundary_nonhalted_prefixes(
            u,
            h,
            parent_policy,
            config,
            d_cps,
            slot2_distinct_family=s2_het,
            exact_tie_aware=exact_tie_aware,
        )
        if observed_nonhalted_prefixes and u in observed_nonhalted_prefixes:
            for idx, st_obs in enumerate(observed_nonhalted_prefixes[u]):
                cand_list.append((st_obs, f"observed_{idx}"))

        worst_t = h
        worst_info: dict[str, Any] | None = None
        worst_label = "horizon"
        for st_cand, lbl in cand_list:
            info = compute_max_safe_batch_from_state(
                st_cand,
                h,
                parent_policy,
                config,
                checkable_depths=d_cps,
                max_batch_size=b_cap,
                slot2_distinct_family=s2_het,
                exact_tie_aware=exact_tie_aware,
                include_witness=False,
            )
            if int(info["b_star"]) == 0:
                continue
            t_cur = int(info["t_min"])
            if t_cur < worst_t or (t_cur == worst_t and worst_info is None):
                worst_t = t_cur
                worst_info = info
                worst_label = lbl
                if worst_t == next_d:
                    # Earliest mathematically achievable depth > u reached; attach witness and stop early.
                    worst_info = compute_max_safe_batch_from_state(
                        st_cand,
                        h,
                        parent_policy,
                        config,
                        checkable_depths=d_cps,
                        max_batch_size=b_cap,
                        slot2_distinct_family=s2_het,
                        exact_tie_aware=exact_tie_aware,
                        include_witness=True,
                    )
                    break

        if worst_info is not None and worst_info.get("tightness_witness") is None and worst_t < h:
            # Attach witness only once for the selected worst candidate
            for st_cand, lbl in cand_list:
                if lbl == worst_label:
                    worst_info = compute_max_safe_batch_from_state(
                        st_cand,
                        h,
                        parent_policy,
                        config,
                        checkable_depths=d_cps,
                        max_batch_size=b_cap,
                        slot2_distinct_family=s2_het,
                        exact_tie_aware=exact_tie_aware,
                        include_witness=True,
                    )
                    break

        unclipped = int(worst_t - u)
        b_safe = min(b_cap, max(1, unclipped))
        per_depth[u] = {
            "u": u,
            "t_wc": int(worst_t),
            "unclipped_safe_step": unclipped,
            "b_stat_safe": int(b_safe),
            "witness_source": worst_label,
            "binding_reason": worst_info["binding_reason"] if worst_info else "horizon",
            "witness": worst_info["tightness_witness"] if worst_info else None,
        }

    schedule: list[int] = []
    pos = 0
    while pos < h:
        step = int(per_depth[pos]["b_stat_safe"])
        if step < 1 or pos + step > h:
            raise AssertionError(f"Invalid safe static step {step} at u={pos}, H={h}")
        schedule.append(step)
        pos += step

    return {
        "horizon": h,
        "max_batch_size": b_cap,
        "schedule": schedule,
        "k_min_wc": k_min_wc,
        "per_depth_safe_step": per_depth,
    }


def compute_prefix_margin_profile(
    prefix: PrefixState | None,
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    slot2_distinct_family: bool = True,
    exact_tie_aware: bool = False,
) -> dict[str, Any]:
    """Compute exact two-sided distances to accept/reject boundaries and tight safe batch ``b*(h_k)``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    k = 0 if prefix is None else int(prefix.k)
    info = compute_max_safe_batch_from_state(
        prefix,
        h,
        parent_policy,
        config,
        checkable_depths=checkable_depths,
        max_batch_size=max_batch_size,
        slot2_distinct_family=slot2_distinct_family,
        exact_tie_aware=exact_tie_aware,
        include_witness=False,
    )
    if int(info["b_star"]) == 0:
        return {
            "k": k,
            "already_stopped": True,
            "s_acc": 0,
            "s_rej": 0,
            "u_star": 0,
            "b_star": 0,
            "tighter_side": "already_stopped",
            "binding_reason": info["binding_reason"],
        }

    # Note: compute_max_safe_batch_from_state stops at first reachable t; probe full d_cps > k
    # separately only when needed for individual side distances.
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    r_acc: int | None = info["r_acc_stop_depth"]
    r_rej: int | None = info["r_rej_stop_depth"]
    if r_acc is None or r_rej is None:
        for t in d_cps:
            if t <= k or t == h:
                continue
            if r_rej is None:
                st_r = _synthesize_extremal_reject_state(prefix, horizon=h, target_t=t)
                dec_r = evaluate_certified_depth_decision(
                    st_r, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
                )
                if dec_r["action"] != "continue":
                    r_rej = int(t)
            if r_acc is None:
                st_a, _, _ = _synthesize_extremal_accept_state(
                    prefix, horizon=h, target_t=t, slot2_distinct_family=slot2_distinct_family
                )
                dec_a = evaluate_certified_depth_decision(
                    st_a, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
                )
                if dec_a["action"] != "continue":
                    r_acc = int(t)
            if r_acc is not None and r_rej is not None:
                break

    s_acc = (h - k) if r_acc is None else (int(r_acc) - k)
    s_rej = (h - k) if r_rej is None else (int(r_rej) - k)
    u_star = int(info["unclipped_safe_batch"])
    if s_acc < s_rej:
        side = "accept"
    elif s_rej < s_acc:
        side = "reject"
    elif r_acc is None and r_rej is None:
        side = "horizon"
    else:
        side = "both"

    return {
        "k": k,
        "already_stopped": False,
        "s_acc": int(s_acc),
        "s_rej": int(s_rej),
        "u_star": u_star,
        "b_star": int(info["b_star"]),
        "tighter_side": side,
        "binding_reason": str(info["binding_reason"]),
    }


def _shannon_entropy_nats(counts: Sequence[int] | np.ndarray) -> float:
    arr = np.asarray(counts, dtype=np.float64)
    tot = float(np.sum(arr))
    if tot <= 0.0:
        return 0.0
    probs = arr[arr > 0.0] / tot
    return float(-np.sum(probs * np.log(probs)))


def _schedule_batch_sizes_per_slot(schedule: Sequence[int], horizon: int) -> np.ndarray:
    """Return length-``horizon+1`` array mapping slot ``t in 1..horizon`` to its static batch size."""
    arr = np.zeros(horizon + 1, dtype=np.float64)
    pos = 0
    for b in schedule:
        b_i = int(b)
        arr[pos + 1 : pos + b_i + 1] = float(b_i)
        pos += b_i
    if pos != horizon:
        raise ValueError(f"Schedule {schedule} sums to {pos} != horizon={horizon}")
    return arr


def decompose_adaptive_vs_static_advantage(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    static_schedule: Sequence[int] | None = None,
    slot2_distinct_family: bool | None = None,
    exact_tie_aware: bool = False,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    trace_latency_fn: Callable[[Mapping[str, Any]], float] | None = None,
    precomputed: Mapping[str, Any] | None = None,
    protocol_safe_static: Mapping[str, Any] | None = None,
    verify_against_serial: bool = True,
) -> dict[str, Any]:
    """Quantify exact slot-level reciprocal identities, tight bounds, and 4-factor drivers vs static schedules."""
    h = _require_strict_int(parent_policy.horizon, "horizon", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    s2_het = bool(parent_policy.het_tier1_agree) if slot2_distinct_family is None else bool(slot2_distinct_family)
    n_prob = len(paths)
    if n_prob == 0:
        raise ValueError("paths must be non-empty")

    pre = (
        precomputed
        if precomputed is not None
        else precompute_full_depth_states(
            paths, scores_list, h, cluster_mode=cluster_mode, angle_mode=angle_mode, trace_cost_fn=trace_cost_fn
        )
    )
    states_by_prob: list[dict[int, PrefixState]] = pre["states_by_prob"]

    if protocol_safe_static is None:
        safe_static_info = compute_protocol_safe_static_schedule(
            h,
            parent_policy,
            config,
            checkable_depths=d_cps,
            max_batch_size=b_cap,
            slot2_distinct_family=s2_het,
            exact_tie_aware=exact_tie_aware,
        )
    else:
        safe_static_info = dict(protocol_safe_static)

    sched = tuple(int(x) for x in (safe_static_info["schedule"] if static_schedule is None else static_schedule))
    if sum(sched) != h or any(b < 1 or b > b_cap for b in sched):
        raise ValueError(f"Invalid static_schedule {sched} for horizon={h}, B={b_cap}")
    stat_slot_b = _schedule_batch_sizes_per_slot(sched, h)
    k_min_wc = int(safe_static_info["k_min_wc"])

    exit_k = np.zeros(n_prob, dtype=np.int32)
    r_adapt = np.zeros(n_prob, dtype=np.float64)
    r_stat = np.zeros(n_prob, dtype=np.float64)
    stat_calls = np.zeros(n_prob, dtype=np.int32)
    stat_extra = np.zeros(n_prob, dtype=np.int32)
    wait_adapt = np.zeros(n_prob, dtype=np.float64)
    wait_stat = np.zeros(n_prob, dtype=np.float64)
    delta_r_pre = np.zeros(n_prob, dtype=np.float64)
    delta_r_act = np.zeros(n_prob, dtype=np.float64)
    delta_r_overshoot = np.zeros(n_prob, dtype=np.float64)
    harm_pred_i = np.zeros(n_prob, dtype=np.float64)

    max_adapt_id_err = 0.0
    max_stat_id_err = 0.0
    max_decomp_err = 0.0
    protocol_tight_violations = 0

    bstar_at_depth: dict[int, list[int]] = {k: [] for k in range(h)}
    k_min_emp = h
    r1_bound = min(b_cap, k_min_wc)

    for i in range(n_prob):
        seq_h = paths[i][:h]
        ws_h = scores_list[i][:h]
        st_map = states_by_prob[i]
        res_a = simulate_safe_parallel_path(
            seq_h,
            ws_h,
            parent_policy,
            config,
            checkable_depths=d_cps,
            max_batch_size=b_cap,
            exact_tie_aware=exact_tie_aware,
            slot2_distinct_family=s2_het,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            trace_cost_fn=trace_cost_fn,
            trace_latency_fn=trace_latency_fn,
            precomputed_states=st_map,
            verify_against_serial=verify_against_serial,
        )
        res_s = simulate_fixed_batch_schedule_path(
            seq_h,
            ws_h,
            parent_policy,
            config,
            batch_schedule=sched,
            checkable_depths=d_cps,
            exact_tie_aware=exact_tie_aware,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            trace_cost_fn=trace_cost_fn,
            trace_latency_fn=trace_latency_fn,
            precomputed_states=st_map,
        )
        td = int(res_a["k_used"])
        k_min_emp = min(k_min_emp, td)
        exit_k[i] = td
        r_adapt[i] = float(res_a["n_rounds"])
        r_stat[i] = float(res_s["n_rounds"])
        stat_calls[i] = int(res_s["calls_dispatched"])
        stat_extra[i] = int(res_s["extra_calls"])
        wait_adapt[i] = float(res_a["batch_wait_s"])
        wait_stat[i] = float(res_s["batch_wait_s"])

        # Slot-level adaptive executed batch size
        adapt_slot_b = _schedule_batch_sizes_per_slot(
            list(res_a["batch_sizes"]) + ([1] * (h - td)), h
        )
        sum_a = float(np.sum(1.0 / adapt_slot_b[1 : td + 1]))
        max_adapt_id_err = max(max_adapt_id_err, abs(r_adapt[i] - sum_a))

        end_s = int(res_s["calls_dispatched"])
        sum_s_total = float(np.sum(1.0 / stat_slot_b[1 : end_s + 1]))
        max_stat_id_err = max(max_stat_id_err, abs(r_stat[i] - sum_s_total))

        slot_diff = (1.0 / stat_slot_b[1 : td + 1]) - (1.0 / adapt_slot_b[1 : td + 1])
        split_k = min(td, k_min_wc)
        delta_r_pre[i] = float(np.sum(slot_diff[:split_k]))
        delta_r_act[i] = float(np.sum(slot_diff[split_k:]))
        delta_r_overshoot[i] = float(np.sum(1.0 / stat_slot_b[td + 1 : end_s + 1])) if end_s > td else 0.0
        obs_diff = r_stat[i] - r_adapt[i]
        rec_diff = delta_r_pre[i] + delta_r_act[i] + delta_r_overshoot[i]
        max_decomp_err = max(max_decomp_err, abs(obs_diff - rec_diff))

        # Tight universal bound when static_schedule is zero-overshoot
        if stat_extra[i] == 0:
            adapt_lb = 1.0 + float(math.ceil(max(0, td - r1_bound) / float(b_cap)))
            if r_stat[i] - r_adapt[i] > (r_stat[i] - adapt_lb) + 1e-12:
                protocol_tight_violations += 1

        # Evaluate b*(h_k) at every active survival depth k in 0..td-1
        h_sum = 0.0
        for k in range(td):
            st_k = None if k == 0 else st_map[k]
            info_k = compute_max_safe_batch_from_state(
                st_k,
                h,
                parent_policy,
                config,
                checkable_depths=d_cps,
                max_batch_size=b_cap,
                slot2_distinct_family=s2_het,
                exact_tie_aware=exact_tie_aware,
                include_witness=False,
            )
            bk = int(info_k["b_star"])
            if bk < 1:
                raise AssertionError(f"Expected active b_star >= 1 at k={k} < td={td}")
            bstar_at_depth[k].append(bk)
            h_sum += (1.0 / float(stat_slot_b[k + 1])) - (1.0 / float(bk))
        harm_pred_i[i] = h_sum

    # Depth-stratified survival heterogeneity and active-cone fraction
    total_surv = 0
    weighted_std_sum = 0.0
    act_surv = 0
    act_weighted_std_sum = 0.0
    act_cone_hits = 0
    all_b_vals: list[int] = []
    for k in range(h):
        vals = bstar_at_depth[k]
        if not vals:
            continue
        nk = len(vals)
        std_k = float(np.std(np.asarray(vals, dtype=np.float64)))
        total_surv += nk
        weighted_std_sum += float(nk) * std_k
        all_b_vals.extend(vals)
        if k >= k_min_wc:
            act_surv += nk
            act_weighted_std_sum += float(nk) * std_k
            act_cone_hits += sum(1 for v in vals if v > 1)

    het_bstar_surv = weighted_std_sum / max(1, total_surv)
    het_bstar_act = act_weighted_std_sum / max(1, act_surv)
    active_cone_frac = float(act_cone_hits) / max(1, act_surv)

    tail_len = np.maximum(0.0, exit_k.astype(np.float64) - float(k_min_wc))
    mu_act = float(np.mean(tail_len))
    asymptotic_ub = (1.0 - 1.0 / float(b_cap)) * mu_act
    discrete_act_ub = float(np.mean(tail_len - np.ceil(tail_len / float(b_cap))))

    _, counts_td = np.unique(exit_k, return_counts=True)
    entropy_td = _shannon_entropy_nats(counts_td)
    std_td = float(np.std(exit_k.astype(np.float64)))

    # Subadditivity ratio phi(B) on actual per-problem latencies if present
    phi_b: float | None = None
    if trace_latency_fn is not None or any(seq[0].get("latency_s") is not None for seq in paths):
        lat_fn = trace_latency_fn if trace_latency_fn is not None else _normalize_batch_wait
        full_lat = np.asarray(
            [[float(lat_fn(seq[t])) for t in range(h)] for seq in paths], dtype=np.float64
        )
        mean_l = float(np.mean(full_lat))
        n_full_b = h // b_cap
        if mean_l > 0.0 and n_full_b >= 1:
            blk = full_lat[:, : n_full_b * b_cap].reshape(n_prob, n_full_b, b_cap)
            mean_block_max = float(np.mean(np.max(blk, axis=2)))
            phi_b = mean_block_max / (float(b_cap) * mean_l)

    return {
        "horizon": h,
        "max_batch_size": b_cap,
        "n_problems": n_prob,
        "static_schedule": list(sched),
        "static_extra_calls_mean": float(np.mean(stat_extra)),
        "static_extra_calls_total": int(np.sum(stat_extra)),
        "k_min_wc": k_min_wc,
        "k_min_empirical": int(k_min_emp),
        "r_adapt_mean": float(np.mean(r_adapt)),
        "r_stat_mean": float(np.mean(r_stat)),
        "delta_r_mean": float(np.mean(r_stat - r_adapt)),
        "delta_r_pre_mean": float(np.mean(delta_r_pre)),
        "delta_r_act_mean": float(np.mean(delta_r_act)),
        "delta_r_overshoot_mean": float(np.mean(delta_r_overshoot)),
        "delta_r_harm_pred_mean": float(np.mean(harm_pred_i)),
        "wait_adapt_mean_s": float(np.mean(wait_adapt)),
        "wait_stat_mean_s": float(np.mean(wait_stat)),
        "delta_wait_mean_s": float(np.mean(wait_stat - wait_adapt)),
        "mean_k_used": float(np.mean(exit_k)),
        "mu_act": mu_act,
        "std_td": std_td,
        "entropy_td_nats": entropy_td,
        "het_bstar_survival": float(het_bstar_surv),
        "het_bstar_active_band": float(het_bstar_act),
        "het_bstar_pooled": float(np.std(np.asarray(all_b_vals, dtype=np.float64))) if all_b_vals else 0.0,
        "active_cone_frac": active_cone_frac,
        "asymptotic_tail_ub": asymptotic_ub,
        "discrete_tail_ub": discrete_act_ub,
        "phi_subadditivity": phi_b,
        "max_adapt_identity_err": max_adapt_id_err,
        "max_stat_identity_err": max_stat_id_err,
        "max_decomposition_err": max_decomp_err,
        "protocol_tight_bound_violations": protocol_tight_violations,
        "exit_k_vals": exit_k,
        "r_adapt_vals": r_adapt,
        "r_stat_vals": r_stat,
    }


def _resample_pool_to_horizon(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    target_horizon: int,
    *,
    seed: int,
    het_tier1_agree: bool,
) -> tuple[list[list[dict[str, Any]]], list[list[float]]]:
    """Resample each problem's empirical trace kernel independently with replacement up to ``target_horizon``."""
    h_tgt = _require_strict_int(target_horizon, "target_horizon", min_value=1)
    rng = np.random.default_rng(seed)
    out_paths: list[list[dict[str, Any]]] = []
    out_scores: list[list[float]] = []

    for seq, ws in zip(paths, scores_list, strict=True):
        pool_len = len(seq)
        if pool_len == 0:
            raise ValueError("Empty trace kernel for problem")
        if not het_tier1_agree:
            idx = rng.integers(0, pool_len, size=h_tgt)
        else:
            sides = [str(t.get("side", "")) for t in seq]
            uniq_sides = sorted({s for s in sides if s})
            if len(uniq_sides) >= 2:
                grp0 = [j for j, s in enumerate(sides) if s == uniq_sides[0]]
                grp1 = [j for j, s in enumerate(sides) if s == uniq_sides[1]]
                if grp0 and grp1:
                    picks: list[int] = []
                    for pos in range(h_tgt):
                        g = grp0 if (pos % 2 == 0) else grp1
                        picks.append(int(g[int(rng.integers(0, len(g)))]))
                    idx = np.asarray(picks, dtype=np.int64)
                else:
                    idx = rng.integers(0, pool_len, size=h_tgt)
            else:
                idx = rng.integers(0, pool_len, size=h_tgt)
        new_seq = [dict(seq[int(j)]) for j in idx]
        new_ws = [float(ws[int(j)]) for j in idx]
        out_paths.append(new_seq)
        out_scores.append(new_ws)
    return out_paths, out_scores


def run_empirical_kernel_high_horizon_scaling(
    base_paths: Sequence[Sequence[Mapping[str, Any]]],
    base_scores: Sequence[Sequence[float]],
    *,
    horizons: Sequence[int] = (8, 16, 24, 32, 48, 64),
    batch_caps: Sequence[int] = (2, 4, 8),
    policy_specs: Sequence[tuple[str, float, bool]] = (
        ("P", 0.259829, True),
        ("S", 0.195214, True),
        ("K2_then_Exact_Stop", 0.195214, True),
        ("Exact_Stop", 0.209011, True),
    ),
    seed: int = 20261230,
    trace_latency_fn: Callable[[Mapping[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Run clearly tagged Tier-2 empirical-kernel resampled horizon scaling for ``H`` up to 64."""
    rows: list[dict[str, Any]] = []
    for h in horizons:
        h_int = _require_strict_int(h, "horizon", min_value=2)
        p_cps = tuple(range(2, h_int + 1, 2))
        if p_cps[-1] != h_int:
            p_cps = (*p_cps, h_int)
        d_cps = tuple(range(2, h_int + 1))

        # Resample once per (H, het) so all policies sharing het run on identical paths
        kernel_cache: dict[bool, tuple[list[list[dict[str, Any]]], list[list[float]], dict[str, Any]]] = {}
        for het in sorted({bool(spec[2]) for spec in policy_specs}):
            rp, rs = _resample_pool_to_horizon(
                base_paths, base_scores, h_int, seed=seed + h_int * (1 + int(het)), het_tier1_agree=het
            )
            pre = precompute_full_depth_states(rp, rs, h_int, cluster_mode="v2_online", angle_mode="strict")
            kernel_cache[het] = (rp, rs, pre)

        for pname, tau_val, het in policy_specs:
            rp, rs, pre = kernel_cache[bool(het)]
            pol = PolicySpec(pname, p_cps, h_int, het_tier1_agree=bool(het), shrink_m=1.0)
            cfg = DecisionConfig(tau=float(tau_val))
            for b_cap in batch_caps:
                if b_cap > h_int:
                    continue
                dec = decompose_adaptive_vs_static_advantage(
                    rp,
                    rs,
                    pol,
                    cfg,
                    checkable_depths=d_cps,
                    max_batch_size=int(b_cap),
                    precomputed=pre,
                    trace_latency_fn=trace_latency_fn,
                    verify_against_serial=True,
                )
                # Also compute exact same-B zero-extra and 5%-call fixed schedule DP on empirical exits
                ek = dec["exit_k_vals"]
                lat_mat = (
                    np.asarray(
                        [[float(_normalize_batch_wait(seq[t])) for t in range(h_int)] for seq in rp],
                        dtype=np.float64,
                    )
                    if trace_latency_fn is None and any(seq[0].get("latency_s") is not None for seq in rp)
                    else None
                )
                edges = build_fixed_schedule_edge_matrices(ek, h_int, lat_matrix=lat_mat)
                front_r = solve_exact_fixed_schedule_pareto_dp(
                    h_int, int(b_cap), cost_edge=edges["extra_calls"], obj_edge=edges["rounds"]
                )
                best_ze_r = select_best_fixed_under_cap(front_r, max_extra_cost=0.0)
                price_r = compute_overshoot_price_to_match(front_r, target_obj=dec["r_adapt_mean"])

                row: dict[str, Any] = {
                    "tier": "tier2_empirical_kernel_resampled",
                    "horizon": h_int,
                    "policy": pname,
                    "tau": float(tau_val),
                    "B": int(b_cap),
                    "mean_k_used": round(dec["mean_k_used"], 4),
                    "k_min_wc": dec["k_min_wc"],
                    "mu_act": round(dec["mu_act"], 4),
                    "std_td": round(dec["std_td"], 4),
                    "entropy_td_nats": round(dec["entropy_td_nats"], 4),
                    "het_bstar_survival": round(dec["het_bstar_survival"], 4),
                    "het_bstar_active_band": round(dec["het_bstar_active_band"], 4),
                    "active_cone_frac": round(dec["active_cone_frac"], 4),
                    "r_adapt_mean": round(dec["r_adapt_mean"], 4),
                    "r_safe_static_mean": round(dec["r_stat_mean"], 4),
                    "delta_r_safe_static": round(dec["delta_r_mean"], 4),
                    "delta_r_harm_pred": round(dec["delta_r_harm_pred_mean"], 4),
                    "asymptotic_tail_ub": round(dec["asymptotic_tail_ub"], 4),
                    "best_emp_ze_rounds": round(float(best_ze_r["obj"]), 4),
                    "best_emp_ze_schedule": best_ze_r["schedule"],
                    "delta_r_vs_emp_ze": round(float(best_ze_r["obj"]) - dec["r_adapt_mean"], 4),
                    "eps_match_rounds_calls": price_r["eps_match"],
                    "eps_match_rounds_pct": (
                        round(100.0 * float(price_r["eps_match"]) / max(1e-9, dec["mean_k_used"]), 3)
                        if price_r["eps_match"] is not None
                        else None
                    ),
                    "max_identity_err": max(dec["max_adapt_identity_err"], dec["max_stat_identity_err"]),
                    "tight_bound_violations": dec["protocol_tight_bound_violations"],
                }
                if "wait_s" in edges:
                    front_w = solve_exact_fixed_schedule_pareto_dp(
                        h_int, int(b_cap), cost_edge=edges["extra_calls"], obj_edge=edges["wait_s"]
                    )
                    best_ze_w = select_best_fixed_under_cap(front_w, max_extra_cost=0.0)
                    price_w = compute_overshoot_price_to_match(front_w, target_obj=dec["wait_adapt_mean_s"])
                    row.update(
                        {
                            "wait_adapt_mean_s": round(dec["wait_adapt_mean_s"], 3),
                            "wait_safe_static_mean_s": round(dec["wait_stat_mean_s"], 3),
                            "delta_wait_safe_static_s": round(dec["delta_wait_mean_s"], 3),
                            "best_emp_ze_wait_s": round(float(best_ze_w["obj"]), 3),
                            "delta_wait_vs_emp_ze_s": round(float(best_ze_w["obj"]) - dec["wait_adapt_mean_s"], 3),
                            "eps_match_wait_calls": price_w["eps_match"],
                            "eps_match_wait_pct": (
                                round(100.0 * float(price_w["eps_match"]) / max(1e-9, dec["mean_k_used"]), 3)
                                if price_w["eps_match"] is not None
                                else None
                            ),
                            "phi_subadditivity": (
                                round(dec["phi_subadditivity"], 4) if dec["phi_subadditivity"] is not None else None
                            ),
                        }
                    )
                rows.append(row)

    return {
        "tier": "tier2_empirical_kernel_resampled",
        "n_problems_per_kernel": len(base_paths),
        "horizons": [int(h) for h in horizons],
        "batch_caps": [int(b) for b in batch_caps],
        "seed": int(seed),
        "rows": rows,
    }


__all__ = [
    "build_fixed_schedule_edge_matrices",
    "compute_overshoot_price_to_match",
    "compute_prefix_margin_profile",
    "compute_protocol_safe_static_schedule",
    "decompose_adaptive_vs_static_advantage",
    "enumerate_compositions_capped",
    "run_empirical_kernel_high_horizon_scaling",
    "select_best_fixed_under_cap",
    "solve_exact_fixed_schedule_pareto_dp",
]
