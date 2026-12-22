"""WP21 P0 Formal-Theory Hardening: History-Reachable L1b, D>=C Completeness, L2 Dichotomy, and VoteLock Tie Modes."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .certification import _require_strict_int
from .external_parallel import (
    _normalize_depths,
    compute_esc_max_safe_batch,
    compute_reas_cluster_mean_safe_batch,
    compute_votelock_max_safe_batch,
    compute_votelock_minimax_l1b_batch,
    compute_votelock_protocol_safe_static_schedule,
    evaluate_reas_cluster_mean_prefix,
    evaluate_votelock_decision,
)
from .formal_theory_wp21 import (
    compute_asc_dirichlet_max_safe_batch,
    compute_cisc_exact_safe_batch,
    evaluate_asc_dirichlet_prefix,
    evaluate_cisc_prefix,
    predict_l1b_vs_bstar_separation_analytical,
)
from .information_lattice import (
    _build_virtual_two_cluster_state,
    _scan_earliest_stop_for_virtual_state,
    compute_level1b_minimax_leader_only_batch,
    compute_level2_top2_only_batch,
)
from .policy_engine import (
    PRUNE_EPS,
    DecisionConfig,
    PolicySpec,
    PrefixState,
    build_prefix_state,
    sanitize_prefix_traces,
)
from .sharp_parallel import (
    _build_tightness_witness,
    _default_trace_latency_s,
    _effective_config,
    _fresh_unseen_label,
    _synthesize_extremal_accept_state,
    _validate_checkable_depths,
    compute_max_safe_batch_from_state,
    evaluate_certified_depth_decision,
)
from .stopping_theory import _make_trace

VOTELOCK_MODES: tuple[str, ...] = ("exact_tie_aware", "default_eps", "strict_no_tie")


@dataclass(frozen=True)
class PrefixDAG:
    """Symmetry-reduced reachable prefix state DAG for exhaustive oracle and DP verification."""

    horizon: int
    weight_grid: tuple[float, ...]
    slot2_distinct_family: bool
    nodes_by_depth: dict[int, tuple[PrefixState | None, ...]]
    edges: dict[tuple[int, int], tuple[int, ...]]
    edge_actions: dict[tuple[int, int], tuple[tuple[str | None, float], ...]]


def _make_prefix_state_fast(
    *,
    k: int,
    horizon: int,
    masses_tuple: tuple[tuple[str, float], ...],
    valid0: bool,
    fam0: str,
    k2_bv: bool,
    k2_sa: bool,
    k2_df: bool,
    k2_ha: bool,
) -> PrefixState:
    if not masses_tuple:
        leader = None
        w1 = 0.0
        runner_up = None
        w2 = 0.0
        ru_earlier = False
    else:
        leader_idx = max(range(len(masses_tuple)), key=lambda i: masses_tuple[i][1])
        leader, w1 = masses_tuple[leader_idx]
        others = [i for i in range(len(masses_tuple)) if i != leader_idx]
        if others:
            ru_idx = max(others, key=lambda i: masses_tuple[i][1])
            runner_up, w2 = masses_tuple[ru_idx]
            ru_earlier = ru_idx < leader_idx
        else:
            runner_up, w2, ru_earlier = None, 0.0, False
    vm = (valid0,) if k == 1 else (True,) * k
    ft = (fam0,) if k == 1 else (fam0, "B" if k2_df else fam0) + ("A",) * max(0, k - 2)
    return PrefixState(
        k=k,
        horizon=horizon,
        remaining=horizon - k,
        masses=masses_tuple,
        leader=leader,
        w1=float(w1),
        runner_up=runner_up,
        w2=float(w2),
        runner_up_earlier=bool(ru_earlier),
        valid_mask=vm,
        family_tags=ft,
        k2_both_valid=bool(k2_bv),
        k2_same_answer=bool(k2_sa),
        k2_distinct_families=bool(k2_df),
        k2_het_agree=bool(k2_ha),
        cum_tokens=0.0,
        cum_usd=None,
    )


def build_symmetry_reduced_prefix_dag(
    horizon: int,
    *,
    weight_grid: Sequence[float] = (0.0, 1.0),
    slot2_distinct_family: bool = True,
) -> PrefixDAG:
    """Build canonical symmetry-reduced prefix transition DAG up to depth ``horizon``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    wgrid = tuple(float(w) for w in weight_grid)
    nodes_by_depth: dict[int, list[PrefixState | None]] = {0: [None]}
    keys_by_depth: dict[int, list[tuple[Any, ...]]] = {0: [(0,)]}
    edges: dict[tuple[int, int], tuple[int, ...]] = {}
    edge_actions: dict[tuple[int, int], tuple[tuple[str | None, float], ...]] = {}

    for k in range(h):
        nxt = k + 1
        nxt_map: dict[tuple[Any, ...], int] = {}
        nxt_nodes: list[PrefixState | None] = []
        nxt_keys: list[tuple[Any, ...]] = []

        for idx, st in enumerate(nodes_by_depth[k]):
            m_vals = () if st is None else tuple(m for _, m in st.masses)
            n_c = len(m_vals)
            children: list[int] = []
            acts: list[tuple[str | None, float]] = []
            seen_children: set[int] = set()

            def _add_child(
                ck: tuple[Any, ...],
                st_child: PrefixState,
                act_pair: tuple[str | None, float],
                _nm: dict[tuple[Any, ...], int] = nxt_map,
                _nn: list[PrefixState | None] = nxt_nodes,
                _nk: list[tuple[Any, ...]] = nxt_keys,
                _sc: set[int] = seen_children,
                _ch: list[int] = children,
                _ac: list[tuple[str | None, float]] = acts,
            ) -> None:
                if ck not in _nm:
                    _nm[ck] = len(_nn)
                    _nn.append(st_child)
                    _nk.append(ck)
                cid = _nm[ck]
                if cid not in _sc:
                    _sc.add(cid)
                    _ch.append(cid)
                    _ac.append(act_pair)

            # Action 1: truncated/invalid trace (None, 0.0)
            if k == 0:
                _add_child(
                    (1, (), False, False),
                    _make_prefix_state_fast(
                        k=1,
                        horizon=h,
                        masses_tuple=(),
                        valid0=False,
                        fam0="A",
                        k2_bv=False,
                        k2_sa=False,
                        k2_df=False,
                        k2_ha=False,
                    ),
                    (None, 0.0),
                )
            else:
                assert st is not None
                k2_ha_n = st.k2_het_agree if k >= 2 else False
                k2_bv_n = st.k2_both_valid if k >= 2 else False
                k2_sa_n = st.k2_same_answer if k >= 2 else False
                k2_df_n = st.k2_distinct_families if k >= 2 else bool(slot2_distinct_family)
                v0 = True if k >= 2 else st.valid_mask[0]
                ck = (nxt, m_vals, v0 if nxt == 1 else None, k2_ha_n if nxt == 2 else None)
                mt = tuple((f"C{i}", v) for i, v in enumerate(m_vals))
                _add_child(
                    ck,
                    _make_prefix_state_fast(
                        k=nxt,
                        horizon=h,
                        masses_tuple=mt,
                        valid0=v0,
                        fam0="A",
                        k2_bv=k2_bv_n,
                        k2_sa=k2_sa_n,
                        k2_df=k2_df_n,
                        k2_ha=k2_ha_n,
                    ),
                    (None, 0.0),
                )

            # Action 2: valid trace for existing candidate or 1 fresh unseen candidate
            for slot_c in range(n_c + 1):
                for w in wgrid:
                    new_mv = (
                        m_vals[:slot_c] + (m_vals[slot_c] + w,) + m_vals[slot_c + 1 :]
                        if slot_c < n_c
                        else m_vals + (w,)
                    )
                    if nxt == 1:
                        v0 = True
                        k2_bv_n = k2_sa_n = k2_df_n = k2_ha_n = False
                    elif nxt == 2:
                        assert st is not None
                        v0 = True
                        k2_bv_n = bool(st.valid_mask[0])
                        k2_sa_n = bool(k2_bv_n and slot_c == 0)
                        k2_df_n = bool(slot2_distinct_family)
                        k2_ha_n = bool(k2_sa_n and k2_df_n)
                    else:
                        assert st is not None
                        v0 = True
                        k2_bv_n = st.k2_both_valid
                        k2_sa_n = st.k2_same_answer
                        k2_df_n = st.k2_distinct_families
                        k2_ha_n = st.k2_het_agree
                    ck = (nxt, new_mv, v0 if nxt == 1 else None, k2_ha_n if nxt == 2 else None)
                    mt = tuple((f"C{i}", v) for i, v in enumerate(new_mv))
                    _add_child(
                        ck,
                        _make_prefix_state_fast(
                            k=nxt,
                            horizon=h,
                            masses_tuple=mt,
                            valid0=v0,
                            fam0="A",
                            k2_bv=k2_bv_n,
                            k2_sa=k2_sa_n,
                            k2_df=k2_df_n,
                            k2_ha=k2_ha_n,
                        ),
                        (f"C{slot_c}", float(w)),
                    )
            edges[(k, idx)] = tuple(children)
            edge_actions[(k, idx)] = tuple(acts)

        nodes_by_depth[nxt] = nxt_nodes
        keys_by_depth[nxt] = nxt_keys

    return PrefixDAG(
        horizon=h,
        weight_grid=wgrid,
        slot2_distinct_family=bool(slot2_distinct_family),
        nodes_by_depth={d: tuple(lst) for d, lst in nodes_by_depth.items()},
        edges=edges,
        edge_actions=edge_actions,
    )


def _eval_dag_node_action(
    st: PrefixState | None,
    *,
    parent_policy: PolicySpec | None,
    config: DecisionConfig | None,
    checkable_depths: tuple[int, ...],
    exact_tie_aware: bool,
    votelock_mode: str | None,
) -> str:
    if votelock_mode is not None:
        return str(
            evaluate_votelock_mode_decision(
                st, checkable_depths=checkable_depths, mode=votelock_mode
            )["action"]
        )
    assert parent_policy is not None and config is not None
    return str(
        evaluate_certified_depth_decision(
            st,
            parent_policy,
            config,
            checkable_depths=checkable_depths,
            exact_tie_aware=exact_tie_aware,
        )["action"]
    )


def solve_alive_dag_and_tree_tmin(
    dag: PrefixDAG,
    *,
    parent_policy: PolicySpec | None,
    config: DecisionConfig | None,
    checkable_depths: Sequence[int],
    exact_tie_aware: bool = False,
    votelock_mode: str | None = None,
) -> dict[str, Any]:
    """Filter ``dag`` to history-reachable non-halting states and compute exact suffix-tree ``t_min``."""
    h = dag.horizon
    d_cps = (
        _normalize_depths(checkable_depths, h)
        if votelock_mode is not None
        else _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)  # type: ignore[union-attr]
    )
    d_set = set(d_cps)
    alive: dict[int, set[int]] = {0: {0}}
    halted_at: dict[tuple[int, int], bool] = {(0, 0): False}
    parent_step: dict[tuple[int, int], tuple[int, str | None, float]] = {}

    for k in range(h):
        nxt = k + 1
        alive_nxt: set[int] = set()
        for u in alive[k]:
            for v, (ans_v, w_v) in zip(dag.edges[(k, u)], dag.edge_actions[(k, u)], strict=True):
                if (nxt, v) not in halted_at:
                    if nxt == h:
                        halted_at[(nxt, v)] = True
                    elif nxt in d_set:
                        act = _eval_dag_node_action(
                            dag.nodes_by_depth[nxt][v],
                            parent_policy=parent_policy,
                            config=config,
                            checkable_depths=d_cps,
                            exact_tie_aware=exact_tie_aware,
                            votelock_mode=votelock_mode,
                        )
                        halted_at[(nxt, v)] = act != "continue"
                    else:
                        halted_at[(nxt, v)] = False
                if nxt < h and not halted_at[(nxt, v)]:
                    alive_nxt.add(v)
                    if (nxt, v) not in parent_step:
                        parent_step[(nxt, v)] = (u, ans_v, w_v)
        if nxt < h:
            alive[nxt] = alive_nxt

    # Backward DP for exact exhaustive suffix-tree t_min(k, u)
    t_min_tree: dict[tuple[int, int], int] = {}
    for k in range(h - 1, -1, -1):
        nxt = k + 1
        for u in alive[k]:
            best = h
            for v in dag.edges[(k, u)]:
                cand_t = nxt if halted_at[(nxt, v)] else t_min_tree[(nxt, v)]
                best = min(best, cand_t)
            t_min_tree[(k, u)] = best

    return {
        "d_cps": d_cps,
        "alive": alive,
        "t_min_tree": t_min_tree,
        "parent_step": parent_step,
        "n_alive_states": sum(len(v) for v in alive.values()),
    }


# ---------------------------------------------------------------------------
# P0-1: History-Reachable Minimax L1b
# ---------------------------------------------------------------------------


def _w_need_for_pact_at_depth(
    t: int,
    w_a: float,
    horizon: int,
    parent_policy: PolicySpec,
    eff_cfg: DecisionConfig,
    *,
    slot2_distinct_family: bool,
    exact_tie_aware: bool,
) -> tuple[float, bool]:
    """Return ``(w2_need, impossible_as_leader)`` to avoid accept halt at checkpoint ``t``."""
    p_cps = parent_policy.checkpoints
    c_set = set(p_cps)
    pe = 0.0 if exact_tie_aware else float(eff_cfg.prune_eps)
    ge = 0.0 if exact_tie_aware else float(eff_cfg.gap_eps)
    de = 0.0 if exact_tie_aware else float(eff_cfg.denom_eps)
    tau = float(eff_cfg.tau)
    m = float(parent_policy.shrink_m)
    h_denom = float(horizon) + m
    r_t = float(horizon - t)
    het = bool(parent_policy.het_tier1_agree)
    pname = parent_policy.name

    need_t = 0.0
    impossible_as_leader = False
    k2_forced = bool(t == 2 and slot2_distinct_family and w_a > 1.0 + 1e-12)

    if t in c_set:
        k2_gate_broken = t != 2 or (not het) or k2_forced
        if pname in ("Exact_Stop", "K2_then_Exact_Stop"):
            if pname == "K2_then_Exact_Stop" and t == 2 and (w_a / (2.0 + m)) >= tau and ((not het) or k2_forced):
                impossible_as_leader = True
            if (w_a / h_denom) >= tau and w_a >= r_t:
                need_t = max(need_t, w_a - r_t - pe)
        elif pname in ("P", "P_no_early_reject"):
            if (w_a / (float(t) + m)) >= tau and k2_gate_broken:
                impossible_as_leader = True
        elif pname == "S":
            if (w_a / (float(t) + 1.0 + m)) >= (tau + de) and k2_gate_broken:
                need_t = max(need_t, w_a - (1.0 if exact_tie_aware else (1.0 + ge)))
        elif pname == "S_lead_gap_only":
            if (w_a / (float(t) + m)) >= tau and k2_gate_broken:
                need_t = max(need_t, w_a - (1.0 if exact_tie_aware else (1.0 + ge)))
        elif pname == "S_denom_only" and (w_a / (float(t) + 1.0 + m)) >= (tau + de) and k2_gate_broken:
            impossible_as_leader = True
    else:
        c_next = min(c for c in p_cps if c > t)
        d_t = float(c_next - t)
        if pname in ("Full", "Exact_Stop", "K2_then_Exact_Stop"):
            if (w_a / h_denom) >= tau and w_a >= r_t:
                need_t = max(need_t, w_a - r_t - pe)
            if pname == "K2_then_Exact_Stop" and t < 2 and c_next == 2 < horizon and (not het) and (w_a / (2.0 + m)) >= tau:
                if exact_tie_aware:
                    if w_a >= 1.0:
                        need_t = max(need_t, w_a - 1.0)
                else:
                    need_t = max(need_t, w_a - 1.0 - ge)
        elif pname == "P":
            if c_next == horizon or (c_next == 2 and het):
                if (w_a / h_denom) >= tau:
                    if exact_tie_aware:
                        if w_a >= r_t:
                            need_t = max(need_t, w_a - r_t)
                    else:
                        need_t = max(need_t, w_a - r_t - ge)
            elif (w_a / (float(c_next) + m)) >= tau:
                if exact_tie_aware:
                    if w_a >= d_t:
                        need_t = max(need_t, w_a - d_t)
                else:
                    need_t = max(need_t, w_a - d_t - ge)
        elif pname == "S":
            gap_guard = max(pe, 2.0 * ge + 1e-12)
            if (w_a / h_denom) >= tau:
                if exact_tie_aware:
                    if w_a >= r_t:
                        need_t = max(need_t, w_a - r_t)
                else:
                    need_t = max(need_t, w_a - r_t - gap_guard)
            if c_next < horizon and not (c_next == 2 and het) and (w_a / (float(c_next) + 1.0 + m)) >= (tau + de):
                gap_req = d_t + 1.0 if exact_tie_aware else (d_t + 1.0 + 2.0 * ge + 1e-12)
                need_t = max(need_t, w_a - gap_req)
    return max(0.0, need_t), impossible_as_leader


def compute_min_alive_w2_history_reachable(
    k: int,
    w1: float,
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    checkable_depths: Sequence[int],
    *,
    slot2_distinct_family: bool = True,
    exact_tie_aware: bool = False,
) -> tuple[float, bool]:
    """Compute tight lower bound on ``W_2`` and reachability across ALL ``t' in D, t' <= k``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    k_int = _require_strict_int(k, "k", min_value=0)
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    if k_int == 0:
        return 0.0, True

    eff_cfg = _effective_config(config, exact_tie_aware=exact_tie_aware)
    pe = 0.0 if exact_tie_aware else float(eff_cfg.prune_eps)
    tau = float(eff_cfg.tau)
    m = float(parent_policy.shrink_m)
    h_denom = float(h) + m
    w1_v = max(0.0, float(w1))
    pname = parent_policy.name

    n_a = math.ceil(w1_v - 1e-12) if w1_v > 1e-12 else 0
    if n_a > k_int:
        return 0.0, False
    w2_max_k = min(w1_v, float(k_int - n_a))

    w2_lb = 0.0
    for t in d_cps:
        if t > k_int:
            break
        u = k_int - t
        w_a = max(0.0, w1_v - float(u))
        n_at = math.ceil(w_a - 1e-12) if w_a > 1e-12 else 0
        r_t = float(h - t)

        # Reject survival at t
        if pname != "P_no_early_reject":
            w1_max_t = w1_v if t == k_int else min(float(t), max(w1_v, float(t - n_at)))
            if ((w1_max_t + r_t) / h_denom) < (tau - pe):
                return 0.0, False
            w_rej_min = (tau - pe) * h_denom - r_t
            if t < k_int and w_rej_min > w_a + 1e-12:
                # Some candidate reached >= w_rej_min at t; if rival cannot reach it, A itself must have.
                n_rej = math.ceil(w_rej_min - 1e-12)
                if (w_rej_min > w2_max_k + 1e-12) or (n_at + n_rej > t):
                    w_a = min(w1_v, max(w_a, w_rej_min))
                    n_at = math.ceil(w_a - 1e-12) if w_a > 1e-12 else 0

        if pname == "Reject_Only":
            continue

        need_t, impossible_as_leader = _w_need_for_pact_at_depth(
            t,
            w_a,
            h,
            parent_policy,
            eff_cfg,
            slot2_distinct_family=slot2_distinct_family,
            exact_tie_aware=exact_tie_aware,
        )
        if impossible_as_leader:
            return 0.0, False
        if need_t > 0.0:
            n_rt = math.ceil(need_t - 1e-12)
            if need_t > w_a + 1e-12 or (n_at + n_rt > t):
                if 2 * n_at > t or w_a > w2_max_k + 1e-12:
                    return 0.0, False
                need_t = w_a
            w2_lb = max(w2_lb, need_t)

    if w2_lb > w2_max_k + 1e-12:
        return 0.0, False
    return max(0.0, min(w1_v, float(w2_lb))), True


def compute_level1b_history_reachable_batch(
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
) -> dict[str, Any]:
    """Multi-depth history-reachable Level-1b minimax safe bound enforcing survival for all ``t'<=k``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    k_int = _require_strict_int(k, "k", min_value=0)
    if k_int >= h:
        raise ValueError(f"k={k_int} must be < horizon={h}")
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    s2_het = bool(parent_policy.het_tier1_agree) if slot2_distinct_family is None else bool(slot2_distinct_family)

    if k_int == 1:
        w1_v = max(0.0, float(w1))
        if w1_v > 1.0 + 1e-12:
            return {
                "k": 1,
                "horizon": h,
                "t_min": 1,
                "b_safe": 0,
                "unclipped_safe_batch": 0,
                "binding_reason": "history_unreachable",
                "w2_lb_used": 0.0,
                "history_reachable": False,
            }
        v0_cands = (True,) if w1_v > 1e-12 else (False, True)
        surviving: list[dict[str, Any]] = []
        for v0 in v0_cands:
            st1 = _make_prefix_state_fast(
                k=1,
                horizon=h,
                masses_tuple=(("__A__", w1_v),) if v0 else (),
                valid0=v0,
                fam0="A",
                k2_bv=False,
                k2_sa=False,
                k2_df=False,
                k2_ha=False,
            )
            if 1 in d_cps:
                dec1 = evaluate_certified_depth_decision(
                    st1, parent_policy, config, checkable_depths=d_cps, exact_tie_aware=exact_tie_aware
                )
                if dec1["action"] != "continue":
                    continue
            scan = _scan_earliest_stop_for_virtual_state(
                st1,
                k=1,
                horizon=h,
                parent_policy=parent_policy,
                config=config,
                d_cps=d_cps,
                max_batch_size=b_cap,
                slot2_distinct_family=s2_het,
                exact_tie_aware=exact_tie_aware,
            )
            surviving.append(scan)
        if not surviving:
            return {
                "k": 1,
                "horizon": h,
                "t_min": 1,
                "b_safe": 0,
                "unclipped_safe_batch": 0,
                "binding_reason": "history_unreachable",
                "w2_lb_used": 0.0,
                "history_reachable": False,
            }
        best = min(surviving, key=lambda r: (int(r["t_min"]), int(r["b_safe"])))
        best["w2_lb_used"] = 0.0
        best["history_reachable"] = True
        return best

    w2_lb, reachable = compute_min_alive_w2_history_reachable(
        k_int,
        w1,
        h,
        parent_policy,
        config,
        d_cps,
        slot2_distinct_family=s2_het,
        exact_tie_aware=exact_tie_aware,
    )
    if not reachable:
        return {
            "k": k_int,
            "horizon": h,
            "t_min": k_int,
            "b_safe": 0,
            "unclipped_safe_batch": 0,
            "binding_reason": "history_unreachable",
            "w2_lb_used": float(w2_lb),
            "history_reachable": False,
        }

    virt = _build_virtual_two_cluster_state(
        k=k_int,
        horizon=h,
        w1=w1,
        w2=w2_lb,
        slot2_distinct_family=s2_het,
    )
    res = _scan_earliest_stop_for_virtual_state(
        virt,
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
    res["history_reachable"] = True
    return res


def compute_votelock_history_reachable_l1b_batch(
    k: int,
    w1: float,
    horizon: int,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    mode: str = "exact_tie_aware",
    prune_eps: float = PRUNE_EPS,
) -> dict[str, Any]:
    """History-reachable Level-1b minimax bound for ``VoteLock`` across all 3 tie modes."""
    if mode not in VOTELOCK_MODES:
        raise ValueError(f"Unknown VoteLock mode {mode!r}; expected one of {VOTELOCK_MODES}")
    h = _require_strict_int(horizon, "horizon", min_value=1)
    k_int = _require_strict_int(k, "k", min_value=0)
    if k_int >= h:
        raise ValueError(f"k={k_int} must be < horizon={h}")
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _normalize_depths(checkable_depths, h)
    eff_pe = 0.0 if mode != "default_eps" else float(prune_eps)
    strict_no_tie = mode == "strict_no_tie"
    w1_v = max(0.0, float(w1))

    n_a = math.ceil(w1_v - 1e-12) if (k_int > 0 and w1_v > 1e-12) else 0
    if n_a > k_int:
        return {
            "k": k_int,
            "horizon": h,
            "t_min": k_int,
            "b_safe": 0,
            "unclipped_safe_batch": 0,
            "w2_lb_used": 0.0,
            "history_reachable": False,
        }
    w2_max_k = min(w1_v, float(k_int - n_a))

    w2_lb = 0.0
    if k_int >= 1:
        for t in d_cps:
            if t > k_int:
                break
            w_a = max(0.0, w1_v - float(k_int - t))
            n_at = math.ceil(w_a - 1e-12) if w_a > 1e-12 else 0
            r_t = float(h - t)
            locks_no_rival = (w_a > r_t) if strict_no_tie else (w_a >= r_t)
            if locks_no_rival:
                need_t = max(0.0, w_a - r_t - eff_pe)
                n_rt = math.ceil(need_t - 1e-12) if need_t > 1e-12 else 0
                if need_t > w_a + 1e-12 or (n_at + n_rt > t):
                    if 2 * n_at > t or w_a > w2_max_k + 1e-12:
                        return {
                            "k": k_int,
                            "horizon": h,
                            "t_min": k_int,
                            "b_safe": 0,
                            "unclipped_safe_batch": 0,
                            "w2_lb_used": 0.0,
                            "history_reachable": False,
                        }
                    need_t = w_a
                w2_lb = max(w2_lb, need_t)

    if w2_lb > w2_max_k + 1e-12:
        return {
            "k": k_int,
            "horizon": h,
            "t_min": k_int,
            "b_safe": 0,
            "unclipped_safe_batch": 0,
            "w2_lb_used": float(w2_lb),
            "history_reachable": False,
        }

    t_min = h
    for t in d_cps:
        if t <= k_int:
            continue
        if t == h:
            t_min = h
            break
        w1_new = w1_v + float(t - k_int)
        rem_t = float(h - t)
        if strict_no_tie:
            if w1_new > rem_t and (w2_lb <= 0.0 or (w2_lb + rem_t) < w1_new):
                t_min = int(t)
                break
        else:
            if w2_lb > 0.0:
                if w1_new >= rem_t and (w2_lb + rem_t) <= (w1_new - eff_pe):
                    t_min = int(t)
                    break
            elif w1_new >= rem_t:
                t_min = int(t)
                break

    unclipped = int(t_min - k_int)
    return {
        "k": k_int,
        "horizon": h,
        "t_min": t_min,
        "b_safe": min(b_cap, max(1, unclipped)),
        "unclipped_safe_batch": unclipped,
        "w2_lb_used": float(w2_lb),
        "history_reachable": True,
    }


def run_p0_1_l1b_history_oracle_audit(
    *,
    dag_cache: dict[tuple[int, tuple[float, ...], bool], PrefixDAG] | None = None,
) -> dict[str, Any]:
    """Compare old single-depth L1b, new history-reachable L1b, and exhaustive DP oracle on H=4,6,8."""
    cache = dag_cache if dag_cache is not None else {}
    specs: list[tuple[int, tuple[float, ...], list[tuple[tuple[int, ...], tuple[int, ...]]]]] = [
        (4, (0.0, 1.0), [((2, 4), (2, 4)), ((2, 4), (2, 3, 4)), ((4,), (2, 3, 4))]),
        (4, (0.0, 0.5, 1.0), [((2, 4), (2, 4)), ((2, 4), (2, 3, 4)), ((4,), (2, 3, 4))]),
        (6, (0.0, 1.0), [((2, 4, 6), (2, 4, 6)), ((2, 6), (2, 3, 4, 5, 6)), ((3, 6), (2, 3, 4, 5, 6))]),
        (
            6,
            (0.0, 0.5, 1.0),
            [((2, 4, 6), (2, 4, 6)), ((2, 4, 6), (2, 3, 4, 5, 6)), ((2, 6), (2, 3, 4, 5, 6)), ((3, 6), (2, 3, 4, 5, 6))],
        ),
        (
            8,
            (0.0, 1.0),
            [((2, 4, 6, 8), (2, 4, 6, 8)), ((2, 4, 8), (2, 3, 4, 5, 6, 7, 8)), ((4, 8), (2, 3, 4, 5, 6, 7, 8))],
        ),
    ]

    rows: list[dict[str, Any]] = []
    new_safety_violations = 0
    old_safety_violations = 0
    tree_oracle_mismatches = 0
    total_kw1_pairs = 0
    new_lt_oracle = 0
    old_ne_new = 0

    for h, wgrid, topos in specs:
        for s2 in (False, True):
            key = (h, wgrid, s2)
            if key not in cache:
                cache[key] = build_symmetry_reduced_prefix_dag(h, weight_grid=wgrid, slot2_distinct_family=s2)
            dag = cache[key]
            for c_cps, d_cps in topos:
                alg_configs: list[tuple[str, PolicySpec | None, DecisionConfig | None, str | None]] = []
                for pname in ("P", "S", "Exact_Stop", "K2_then_Exact_Stop"):
                    for tau in (0.25, 0.35, 0.45):
                        alg_configs.append(
                            (pname, PolicySpec(pname, c_cps, h, het_tier1_agree=s2, shrink_m=1.0), DecisionConfig(tau=tau), None)
                        )
                if not s2 and c_cps in ((2, 4), (2, 4, 6), (2, 4, 6, 8)):
                    alg_configs.append(("VoteLock", None, None, "default_eps"))
                    alg_configs.append(("VoteLock", None, None, "exact_tie_aware"))

                for pname, pol, cfg, vl_mode in alg_configs:
                    ex_list = (vl_mode == "exact_tie_aware",) if vl_mode is not None else (False, True)
                    for ex in ex_list:
                        solved = solve_alive_dag_and_tree_tmin(
                            dag,
                            parent_policy=pol,
                            config=cfg,
                            checkable_depths=d_cps,
                            exact_tie_aware=ex,
                            votelock_mode=vl_mode,
                        )
                        kw1_oracle: dict[tuple[int, float], int] = {}
                        cell_tree_mism = 0
                        for k in range(h):
                            for u in solved["alive"][k]:
                                st = dag.nodes_by_depth[k][u]
                                w1 = 0.0 if st is None else float(st.w1)
                                ora_b_tree = min(h, int(solved["t_min_tree"][(k, u)]) - k)
                                if pol is None:
                                    b_closed = int(
                                        compute_votelock_max_safe_batch(
                                            st, h, checkable_depths=d_cps, max_batch_size=h, exact_tie_aware=ex, include_witness=False
                                        )["b_star"]
                                    )
                                else:
                                    b_closed = int(
                                        compute_max_safe_batch_from_state(
                                            st,
                                            h,
                                            pol,
                                            cfg,  # type: ignore[arg-type]
                                            checkable_depths=d_cps,
                                            max_batch_size=h,
                                            slot2_distinct_family=s2,
                                            exact_tie_aware=ex,
                                            include_witness=False,
                                        )["b_star"]
                                    )
                                if b_closed != ora_b_tree:
                                    cell_tree_mism += 1
                                    tree_oracle_mismatches += 1
                                kw_key = (k, w1)
                                if kw_key not in kw1_oracle or ora_b_tree < kw1_oracle[kw_key]:
                                    kw1_oracle[kw_key] = ora_b_tree

                        cell_new_ov = 0
                        cell_old_ov = 0
                        cell_new_lt = 0
                        cell_old_ne_new = 0
                        for (k, w1), ora_b in kw1_oracle.items():
                            total_kw1_pairs += 1
                            if pol is None:
                                assert vl_mode is not None
                                b_old = int(
                                    compute_votelock_minimax_l1b_batch(
                                        k, w1, h, checkable_depths=d_cps, max_batch_size=h, exact_tie_aware=ex
                                    )["b_safe"]
                                )
                                b_new = int(
                                    compute_votelock_history_reachable_l1b_batch(
                                        k, w1, h, checkable_depths=d_cps, max_batch_size=h, mode=vl_mode
                                    )["b_safe"]
                                )
                            else:
                                assert cfg is not None
                                b_old = int(
                                    compute_level1b_minimax_leader_only_batch(
                                        k,
                                        w1,
                                        h,
                                        pol,
                                        cfg,
                                        checkable_depths=d_cps,
                                        max_batch_size=h,
                                        slot2_distinct_family=s2,
                                        exact_tie_aware=ex,
                                    )["b_safe"]
                                )
                                b_new = int(
                                    compute_level1b_history_reachable_batch(
                                        k,
                                        w1,
                                        h,
                                        pol,
                                        cfg,
                                        checkable_depths=d_cps,
                                        max_batch_size=h,
                                        slot2_distinct_family=s2,
                                        exact_tie_aware=ex,
                                    )["b_safe"]
                                )
                            if b_new > ora_b:
                                cell_new_ov += 1
                                new_safety_violations += 1
                            if b_old > ora_b:
                                cell_old_ov += 1
                                old_safety_violations += 1
                            if b_new < ora_b:
                                cell_new_lt += 1
                                new_lt_oracle += 1
                            if b_old != b_new:
                                cell_old_ne_new += 1
                                old_ne_new += 1

                        rows.append(
                            {
                                "horizon": h,
                                "weight_grid": ",".join(str(x) for x in wgrid),
                                "C": ",".join(str(x) for x in c_cps),
                                "D": ",".join(str(x) for x in d_cps),
                                "policy": pname,
                                "tau": None if cfg is None else float(cfg.tau),
                                "slot2_distinct_family": s2,
                                "exact_tie_aware": ex,
                                "n_alive_states": solved["n_alive_states"],
                                "n_kw1_pairs": len(kw1_oracle),
                                "tree_oracle_mismatches": cell_tree_mism,
                                "old_l1b_safety_violations": cell_old_ov,
                                "new_l1b_safety_violations": cell_new_ov,
                                "new_l1b_strictly_below_oracle": cell_new_lt,
                                "old_vs_new_diff_pairs": cell_old_ne_new,
                            }
                        )

    if new_safety_violations > 0 or tree_oracle_mismatches > 0:
        raise AssertionError(
            f"P0-1 oracle verification failed: new_ov={new_safety_violations}, tree_mism={tree_oracle_mismatches}"
        )

    return {
        "n_cells": len(rows),
        "total_kw1_pairs": total_kw1_pairs,
        "tree_oracle_mismatches": tree_oracle_mismatches,
        "old_l1b_safety_violations": old_safety_violations,
        "new_l1b_safety_violations": new_safety_violations,
        "new_l1b_strictly_below_oracle": new_lt_oracle,
        "old_vs_new_diff_pairs": old_ne_new,
        "rows": rows,
    }


def evaluate_p0_1_empirical_delta(
    datasets: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare old L1b vs history-reachable L1b vs L3 across empirical complete pools."""
    d32 = tuple(range(2, 33))
    c_flag = (2, 4, 6, 12, 18, 24, 32)
    c_even = tuple(range(2, 33, 2))
    pol_specs: list[tuple[str, PolicySpec, float]] = [
        ("S_sparse", PolicySpec("S", c_flag, 32, het_tier1_agree=True, shrink_m=1.0), 0.45),
        ("S_sparse", PolicySpec("S", c_flag, 32, het_tier1_agree=True, shrink_m=1.0), 0.35),
        ("P_sparse", PolicySpec("P", (4, 8, 16, 32), 32, het_tier1_agree=True, shrink_m=1.0), 0.45),
        ("Exact_Stop", PolicySpec("Exact_Stop", c_even, 32, het_tier1_agree=True, shrink_m=1.0), 0.35),
        ("K2_then_Exact_Stop", PolicySpec("K2_then_Exact_Stop", c_even, 32, het_tier1_agree=True, shrink_m=1.0), 0.35),
    ]

    rows: list[dict[str, Any]] = []
    total_new_overshoot = 0
    total_old_overshoot = 0
    total_old_vs_new_states = 0
    total_states = 0

    for ds in datasets:
        dname = str(ds["name"])
        paths = ds["paths"]
        scores = ds["scores"]
        cm = str(ds.get("cluster_mode", "v2_online"))
        pre_states: list[dict[int, PrefixState]] = (
            ds["precomputed_states"]
            if ds.get("precomputed_states") is not None
            else [
                {k: build_prefix_state(seq[:k], ws[:k], horizon=32, k=k, cluster_mode=cm) for k in range(1, 32)}
                for seq, ws in zip(paths, scores, strict=True)
            ]
        )
        for pname, pol, tau in pol_specs:
            cfg = DecisionConfig(tau=tau)
            n_states = 0
            old_ov = 0
            new_ov = 0
            old_ne_new = 0
            new_ne_l3 = 0
            sum_old_b = 0
            sum_new_b = 0
            sum_l3_b = 0
            round_old = 0
            round_new = 0
            round_l3 = 0

            for st_by_k in pre_states:
                # State-level comparison along serial survival path
                k_ser = 32
                for k in range(1, 32):
                    st = st_by_k[k]
                    if k in d32 and evaluate_certified_depth_decision(st, pol, cfg, checkable_depths=d32)["action"] != "continue":
                        k_ser = k
                        break
                    n_states += 1
                    b3 = int(
                        compute_max_safe_batch_from_state(
                            st, 32, pol, cfg, checkable_depths=d32, max_batch_size=8, slot2_distinct_family=True, include_witness=False
                        )["b_star"]
                    )
                    b_old = int(
                        compute_level1b_minimax_leader_only_batch(
                            k, float(st.w1), 32, pol, cfg, checkable_depths=d32, max_batch_size=8, slot2_distinct_family=True
                        )["b_safe"]
                    )
                    b_new = int(
                        compute_level1b_history_reachable_batch(
                            k, float(st.w1), 32, pol, cfg, checkable_depths=d32, max_batch_size=8, slot2_distinct_family=True
                        )["b_safe"]
                    )
                    sum_old_b += b_old
                    sum_new_b += b_new
                    sum_l3_b += b3
                    if b_old > b3:
                        old_ov += 1
                    if b_new > b3:
                        new_ov += 1
                    if b_old != b_new:
                        old_ne_new += 1
                    if b_new != b3:
                        new_ne_l3 += 1

                # Path-level rounds comparison
                for sched_mode in ("old", "new", "l3"):
                    pos = 0
                    rds = 0
                    while pos < k_ser:
                        st_pos = None if pos == 0 else st_by_k[pos]
                        w1_pos = 0.0 if st_pos is None else float(st_pos.w1)
                        if sched_mode == "old":
                            step = int(
                                compute_level1b_minimax_leader_only_batch(
                                    pos, w1_pos, 32, pol, cfg, checkable_depths=d32, max_batch_size=8, slot2_distinct_family=True
                                )["b_safe"]
                            )
                        elif sched_mode == "new":
                            step = int(
                                compute_level1b_history_reachable_batch(
                                    pos, w1_pos, 32, pol, cfg, checkable_depths=d32, max_batch_size=8, slot2_distinct_family=True
                                )["b_safe"]
                            )
                        else:
                            step = int(
                                compute_max_safe_batch_from_state(
                                    st_pos, 32, pol, cfg, checkable_depths=d32, max_batch_size=8, slot2_distinct_family=True, include_witness=False
                                )["b_star"]
                            )
                        if step < 1:
                            raise AssertionError(f"Non-positive step {step} in {dname}/{pname}/{sched_mode}")
                        pos = min(32, pos + step)
                        rds += 1
                    if pos > k_ser:
                        raise AssertionError(f"Path overshoot in {dname}/{pname}/{sched_mode}: pos={pos} > k_ser={k_ser}")
                    if sched_mode == "old":
                        round_old += rds
                    elif sched_mode == "new":
                        round_new += rds
                    else:
                        round_l3 += rds

            total_states += n_states
            total_old_overshoot += old_ov
            total_new_overshoot += new_ov
            total_old_vs_new_states += old_ne_new
            n_p = max(1, len(paths))
            rows.append(
                {
                    "dataset": dname,
                    "policy": pname,
                    "tau": tau,
                    "n_alive_states": n_states,
                    "old_l1b_overshoots": old_ov,
                    "new_l1b_overshoots": new_ov,
                    "old_vs_new_diff_states": old_ne_new,
                    "new_vs_l3_diff_states": new_ne_l3,
                    "mean_b_old_l1b": round(sum_old_b / max(1, n_states), 4),
                    "mean_b_new_l1b": round(sum_new_b / max(1, n_states), 4),
                    "mean_b_l3": round(sum_l3_b / max(1, n_states), 4),
                    "mean_rounds_old_l1b": round(round_old / n_p, 4),
                    "mean_rounds_new_l1b": round(round_new / n_p, 4),
                    "mean_rounds_l3": round(round_l3 / n_p, 4),
                }
            )

    if total_new_overshoot > 0:
        raise AssertionError(f"Empirical new L1b overshoots: {total_new_overshoot}")
    return {
        "total_states": total_states,
        "total_old_overshoots": total_old_overshoot,
        "total_new_overshoots": total_new_overshoot,
        "total_old_vs_new_diff_states": total_old_vs_new_states,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# P0-2: Complete D >= C Analytical Discriminator Verification
# ---------------------------------------------------------------------------


def run_p0_2_d_supset_c_verification(
    datasets: Sequence[Mapping[str, Any]],
    *,
    dag_cache: dict[tuple[int, tuple[float, ...], bool], PrefixDAG] | None = None,
) -> dict[str, Any]:
    """Verify 100.0% match of ``predict_l1b_vs_bstar_separation_analytical`` on strict D>C and empirical states."""
    cache = dag_cache if dag_cache is not None else {}
    exhaustive_specs: list[tuple[int, tuple[int, ...], tuple[int, ...], tuple[float, ...]]] = [
        (6, (2, 6), (2, 3, 4, 5, 6), (0.0, 0.5, 1.0)),
        (6, (3, 6), (2, 3, 4, 5, 6), (0.0, 0.5, 1.0)),
        (8, (2, 4, 8), (2, 3, 4, 5, 6, 7, 8), (0.0, 1.0)),
        (8, (4, 8), (2, 3, 4, 5, 6, 7, 8), (0.0, 1.0)),
    ]
    rows: list[dict[str, Any]] = []
    tot_exh_states = 0
    tot_exh_mism = 0

    for h, c_cps, d_cps, wgrid in exhaustive_specs:
        key = (h, wgrid, True)
        if key not in cache:
            cache[key] = build_symmetry_reduced_prefix_dag(h, weight_grid=wgrid, slot2_distinct_family=True)
        dag = cache[key]
        for pname in ("P", "S", "Exact_Stop", "K2_then_Exact_Stop"):
            pol = PolicySpec(pname, c_cps, h, het_tier1_agree=True, shrink_m=1.0)
            for ex in (False, True):
                n_checked = 0
                n_mism = 0
                for tau in (0.25, 0.35, 0.45):
                    cfg = DecisionConfig(tau=tau)
                    solved = solve_alive_dag_and_tree_tmin(
                        dag,
                        parent_policy=pol,
                        config=cfg,
                        checkable_depths=d_cps,
                        exact_tie_aware=ex,
                    )
                    for k in range(h):
                        for u in solved["alive"][k]:
                            st = dag.nodes_by_depth[k][u]
                            ana = predict_l1b_vs_bstar_separation_analytical(
                                st,
                                horizon=h,
                                parent_policy=pol,
                                config=cfg,
                                checkable_depths=d_cps,
                                max_batch_size=h,
                                slot2_distinct_family=True,
                                exact_tie_aware=ex,
                            )
                            act_full = int(
                                compute_max_safe_batch_from_state(
                                    st,
                                    h,
                                    pol,
                                    cfg,
                                    checkable_depths=d_cps,
                                    max_batch_size=h,
                                    slot2_distinct_family=True,
                                    exact_tie_aware=ex,
                                    include_witness=False,
                                )["b_star"]
                            )
                            act_l1b = int(
                                compute_level1b_minimax_leader_only_batch(
                                    0 if st is None else int(st.k),
                                    0.0 if st is None else float(st.w1),
                                    h,
                                    pol,
                                    cfg,
                                    checkable_depths=d_cps,
                                    max_batch_size=h,
                                    slot2_distinct_family=True,
                                    exact_tie_aware=ex,
                                )["b_safe"]
                            )
                            n_checked += 1
                            if int(ana["b_full_pred"]) != act_full or int(ana["b_l1b_pred"]) != act_l1b:
                                n_mism += 1
                tot_exh_states += n_checked
                tot_exh_mism += n_mism
                rows.append(
                    {
                        "source": f"exhaustive_H{h}",
                        "C": ",".join(str(x) for x in c_cps),
                        "D": ",".join(str(x) for x in d_cps),
                        "policy": pname,
                        "exact_tie_aware": ex,
                        "n_checked": n_checked,
                        "n_mismatches": n_mism,
                        "match_rate": round((n_checked - n_mism) / max(1, n_checked), 6),
                    }
                )

    # Part (b): Empirical Reserve_80 + K32_Combined_60 under C=(2,4,6,12,18,24,32), D=(2..32)
    c_flag = (2, 4, 6, 12, 18, 24, 32)
    d32 = tuple(range(2, 33))
    tot_emp_states = 0
    tot_emp_mism = 0

    for ds in datasets:
        dname = str(ds["name"])
        paths = ds["paths"]
        scores = ds["scores"]
        cm = str(ds.get("cluster_mode", "v2_online"))
        if ds.get("precomputed_states") is not None:
            pre_states: list[list[PrefixState | None]] = [
                [None] + [st_map[k] for k in range(1, 32)]
                for st_map in ds["precomputed_states"]
            ]
        else:
            pre_states = []
            for seq, ws in zip(paths, scores, strict=True):
                st_seq: list[PrefixState | None] = [None]
                for k in range(1, 32):
                    st_seq.append(build_prefix_state(seq[:k], ws[:k], horizon=32, k=k, cluster_mode=cm))
                pre_states.append(st_seq)

        for pname in ("P", "S", "Exact_Stop", "K2_then_Exact_Stop"):
            pol = PolicySpec(pname, c_flag, 32, het_tier1_agree=True, shrink_m=1.0)
            for ex in (False, True):
                n_checked = 0
                n_mism = 0
                for tau in (0.35, 0.45):
                    cfg = DecisionConfig(tau=tau)
                    for st_seq in pre_states:
                        for st in st_seq:
                            if (
                                st is not None
                                and st.k in d32
                                and evaluate_certified_depth_decision(
                                    st, pol, cfg, checkable_depths=d32, exact_tie_aware=ex
                                )["action"]
                                != "continue"
                            ):
                                break
                            ana = predict_l1b_vs_bstar_separation_analytical(
                                st,
                                horizon=32,
                                parent_policy=pol,
                                config=cfg,
                                checkable_depths=d32,
                                max_batch_size=8,
                                slot2_distinct_family=True,
                                exact_tie_aware=ex,
                            )
                            act_full = int(
                                compute_max_safe_batch_from_state(
                                    st,
                                    32,
                                    pol,
                                    cfg,
                                    checkable_depths=d32,
                                    max_batch_size=8,
                                    slot2_distinct_family=True,
                                    exact_tie_aware=ex,
                                    include_witness=False,
                                )["b_star"]
                            )
                            act_l1b = int(
                                compute_level1b_minimax_leader_only_batch(
                                    0 if st is None else int(st.k),
                                    0.0 if st is None else float(st.w1),
                                    32,
                                    pol,
                                    cfg,
                                    checkable_depths=d32,
                                    max_batch_size=8,
                                    slot2_distinct_family=True,
                                    exact_tie_aware=ex,
                                )["b_safe"]
                            )
                            n_checked += 1
                            if int(ana["b_full_pred"]) != act_full or int(ana["b_l1b_pred"]) != act_l1b:
                                n_mism += 1
                tot_emp_states += n_checked
                tot_emp_mism += n_mism
                rows.append(
                    {
                        "source": dname,
                        "C": ",".join(str(x) for x in c_flag),
                        "D": "2..32",
                        "policy": pname,
                        "exact_tie_aware": ex,
                        "n_checked": n_checked,
                        "n_mismatches": n_mism,
                        "match_rate": round((n_checked - n_mism) / max(1, n_checked), 6),
                    }
                )

    if tot_exh_mism > 0 or tot_emp_mism > 0:
        raise AssertionError(f"P0-2 verification mismatches: exh={tot_exh_mism}, emp={tot_emp_mism}")

    return {
        "exhaustive_states_checked": tot_exh_states,
        "exhaustive_mismatches": tot_exh_mism,
        "empirical_states_checked": tot_emp_states,
        "empirical_mismatches": tot_emp_mism,
        "total_states_checked": tot_exh_states + tot_emp_states,
        "total_mismatches": tot_exh_mism + tot_emp_mism,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# P0-3: L2 Sufficiency Dichotomy, L2+ (I_2^+), & 4 Counterexample Boundaries
# ---------------------------------------------------------------------------


def _build_virtual_i2plus_state(
    *,
    k: int,
    horizon: int,
    w1: float,
    w2: float,
    runner_up_earlier: bool,
    slot2_distinct_family: bool,
) -> PrefixState | None:
    if k == 0:
        return None
    w1_v = max(0.0, float(w1))
    w2_v = max(0.0, float(w2))
    if runner_up_earlier:
        masses: tuple[tuple[str, float], ...] = (("__B__", w2_v), ("__A__", w1_v))
        runner_up: str | None = "__B__"
    elif w2_v > 0.0:
        masses = (("__A__", w1_v), ("__B__", w2_v))
        runner_up = "__B__"
    else:
        masses = (("__A__", w1_v),)
        runner_up = None

    if k == 1:
        return PrefixState(
            k=1,
            horizon=horizon,
            remaining=horizon - 1,
            masses=masses,
            leader="__A__",
            w1=w1_v,
            runner_up=runner_up,
            w2=w2_v,
            runner_up_earlier=bool(runner_up_earlier),
            valid_mask=(True,),
            family_tags=("A",),
            k2_both_valid=False,
            k2_same_answer=False,
            k2_distinct_families=False,
            k2_het_agree=False,
            cum_tokens=0.0,
            cum_usd=None,
        )

    k2_het = bool(slot2_distinct_family)
    fam_tags = ("A", "B" if k2_het else "A") + ("A",) * (k - 2)
    return PrefixState(
        k=k,
        horizon=horizon,
        remaining=horizon - k,
        masses=masses,
        leader="__A__",
        w1=w1_v,
        runner_up=runner_up,
        w2=w2_v,
        runner_up_earlier=bool(runner_up_earlier),
        valid_mask=(True,) * k,
        family_tags=fam_tags,
        k2_both_valid=True,
        k2_same_answer=True,
        k2_distinct_families=k2_het,
        k2_het_agree=k2_het,
        cum_tokens=0.0,
        cum_usd=None,
    )


def compute_level2plus_batch(
    k: int,
    w1: float,
    w2: float,
    runner_up_earlier: bool,
    horizon: int,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    slot2_distinct_family: bool = True,
    exact_tie_aware: bool = False,
) -> dict[str, Any]:
    """Level 2+ (``I_2^+ = (k, W_1, W_2, runner_up_earlier)``) safe batch solver for PACT policies."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    k_int = _require_strict_int(k, "k", min_value=0)
    if k_int >= h:
        raise ValueError(f"k={k_int} must be < horizon={h}")
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _validate_checkable_depths(checkable_depths, parent_policy.checkpoints, h)
    s2_het = bool(parent_policy.het_tier1_agree) if slot2_distinct_family is None else bool(slot2_distinct_family)
    virt = _build_virtual_i2plus_state(
        k=k_int,
        horizon=h,
        w1=w1,
        w2=w2,
        runner_up_earlier=bool(runner_up_earlier),
        slot2_distinct_family=s2_het,
    )
    return _scan_earliest_stop_for_virtual_state(
        virt,
        k=k_int,
        horizon=h,
        parent_policy=parent_policy,
        config=config,
        d_cps=d_cps,
        max_batch_size=b_cap,
        slot2_distinct_family=s2_het,
        exact_tie_aware=exact_tie_aware,
    )


def compute_votelock_l2_or_l2plus_batch(
    k: int,
    w1: float,
    w2: float,
    runner_up_earlier: bool,
    horizon: int,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    mode: str = "exact_tie_aware",
    use_tie_bit: bool = True,
) -> dict[str, Any]:
    """Level-2 or Level-2+ safe batch solver for ``VoteLock`` across all 3 tie modes."""
    if mode not in VOTELOCK_MODES:
        raise ValueError(f"Unknown VoteLock mode {mode!r}")
    h = _require_strict_int(horizon, "horizon", min_value=1)
    k_int = _require_strict_int(k, "k", min_value=0)
    if k_int >= h:
        raise ValueError(f"k={k_int} must be < horizon={h}")
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _normalize_depths(checkable_depths, h)
    virt = _build_virtual_i2plus_state(
        k=k_int,
        horizon=h,
        w1=w1,
        w2=w2,
        runner_up_earlier=bool(runner_up_earlier) if use_tie_bit else False,
        slot2_distinct_family=False,
    )
    t_min = h
    for t in d_cps:
        if t <= k_int:
            continue
        if t == h:
            t_min = h
            break
        st_acc, _, _ = _synthesize_extremal_accept_state(
            virt, horizon=h, target_t=t, slot2_distinct_family=False
        )
        dec = evaluate_votelock_mode_decision(st_acc, checkable_depths=d_cps, mode=mode)
        if dec["action"] != "continue":
            t_min = int(t)
            break
    unclipped = int(t_min - k_int)
    return {
        "k": k_int,
        "horizon": h,
        "t_min": t_min,
        "b_star": min(b_cap, max(1, unclipped)),
        "unclipped_safe_batch": unclipped,
    }


def verify_l2_sufficiency_dichotomy_oracle(
    *,
    dag_cache: dict[tuple[int, tuple[float, ...], bool], PrefixDAG] | None = None,
) -> dict[str, Any]:
    """Verify P0-3 Positive Theorem (0 gap for P/S/Reject_Only) and I_2^+ sufficiency on H<=6,8."""
    cache = dag_cache if dag_cache is not None else {}
    specs: list[tuple[int, tuple[float, ...], list[tuple[tuple[int, ...], tuple[int, ...]]]]] = [
        (4, (0.0, 1.0), [((2, 4), (2, 4)), ((2, 4), (2, 3, 4))]),
        (4, (0.0, 0.5, 1.0), [((2, 4), (2, 4)), ((2, 4), (2, 3, 4))]),
        (6, (0.0, 1.0), [((2, 4, 6), (2, 4, 6)), ((2, 4, 6), (2, 3, 4, 5, 6)), ((2, 6), (2, 3, 4, 5, 6))]),
        (6, (0.0, 0.5, 1.0), [((2, 4, 6), (2, 4, 6)), ((2, 4, 6), (2, 3, 4, 5, 6)), ((2, 6), (2, 3, 4, 5, 6))]),
        (8, (0.0, 1.0), [((2, 4, 6, 8), (2, 4, 6, 8)), ((2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8)), ((2, 8), (2, 3, 4, 5, 6, 7, 8))]),
    ]

    pos_theorem_k2_gaps = 0
    pos_theorem_k2_checked = 0
    i2plus_exact_tie_k2_gaps = 0
    i2plus_exact_tie_k2_checked = 0
    rows: list[dict[str, Any]] = []
    seen_vl: set[tuple[int, tuple[float, ...], tuple[int, ...]]] = set()

    for h, wgrid, topos in specs:
        for s2 in (False, True):
            key = (h, wgrid, s2)
            if key not in cache:
                cache[key] = build_symmetry_reduced_prefix_dag(h, weight_grid=wgrid, slot2_distinct_family=s2)
            dag = cache[key]

            for c_cps, d_cps in topos:
                tasks: list[tuple[str, PolicySpec | None, DecisionConfig | None, str | None]] = []
                for pname in ("P", "S", "Reject_Only", "Exact_Stop", "K2_then_Exact_Stop"):
                    if pname == "Reject_Only" and d_cps != c_cps:
                        continue
                    for tau in (0.25, 0.35, 0.45):
                        tasks.append(
                            (pname, PolicySpec(pname, c_cps, h, het_tier1_agree=s2, shrink_m=1.0), DecisionConfig(tau=tau), None)
                        )
                vl_key = (h, wgrid, d_cps)
                if not s2 and (c_cps == d_cps or d_cps == tuple(range(2, h + 1))) and vl_key not in seen_vl:
                    seen_vl.add(vl_key)
                    tasks.append(("VoteLock", None, None, "exact_tie_aware"))
                    tasks.append(("VoteLock", None, None, "strict_no_tie"))

                for pname, pol, cfg, vl_mode in tasks:
                    ex_vals = (vl_mode == "exact_tie_aware",) if vl_mode is not None else (False, True)
                    for ex in ex_vals:
                        solved = solve_alive_dag_and_tree_tmin(
                            dag,
                            parent_policy=pol,
                            config=cfg,
                            checkable_depths=d_cps,
                            exact_tie_aware=ex,
                            votelock_mode=vl_mode,
                        )
                        i2_all: dict[tuple[int, float, float], set[int]] = {}
                        i2_k2: dict[tuple[int, float, float], set[int]] = {}
                        i2p_k2: dict[tuple[int, float, float, bool], set[int]] = {}

                        for k in range(1, h):
                            for u in solved["alive"][k]:
                                st = dag.nodes_by_depth[k][u]
                                assert st is not None
                                b_val = min(h, int(solved["t_min_tree"][(k, u)]) - k)
                                k2_key = (k, float(st.w1), float(st.w2))
                                i2_all.setdefault(k2_key, set()).add(b_val)
                                if k >= 2:
                                    i2_k2.setdefault(k2_key, set()).add(b_val)
                                    i2p_k2.setdefault((*k2_key, bool(st.runner_up_earlier)), set()).add(b_val)

                        g_i2_all = sum(1 for bs in i2_all.values() if len(bs) > 1)
                        g_i2_k2 = sum(1 for bs in i2_k2.values() if len(bs) > 1)
                        g_i2p_k2 = sum(1 for bs in i2p_k2.values() if len(bs) > 1)

                        is_pos_regime = (pname in ("P", "S", "Reject_Only")) and ((c_cps == d_cps) or (not ex))
                        if is_pos_regime:
                            pos_theorem_k2_checked += 1
                            pos_theorem_k2_gaps += g_i2_k2

                        if ex or vl_mode == "strict_no_tie":
                            i2plus_exact_tie_k2_checked += 1
                            i2plus_exact_tie_k2_gaps += g_i2p_k2

                        rows.append(
                            {
                                "horizon": h,
                                "weight_grid": ",".join(str(x) for x in wgrid),
                                "C": ",".join(str(x) for x in c_cps),
                                "D": ",".join(str(x) for x in d_cps),
                                "policy": pname if vl_mode is None else f"VoteLock_{vl_mode}",
                                "tau": None if cfg is None else float(cfg.tau),
                                "slot2_distinct_family": s2,
                                "exact_tie_aware": ex,
                                "n_alive_k_ge_1": sum(len(solved["alive"][k]) for k in range(1, h)),
                                "i2_all_k_collision_buckets": g_i2_all,
                                "i2_k_ge_2_collision_buckets": g_i2_k2,
                                "i2plus_k_ge_2_collision_buckets": g_i2p_k2,
                                "in_l2_positive_theorem_regime": is_pos_regime,
                            }
                        )

    if pos_theorem_k2_gaps > 0:
        raise AssertionError(f"Positive Theorem L2 sufficiency failed: {pos_theorem_k2_gaps} gaps")
    if i2plus_exact_tie_k2_gaps > 0:
        raise AssertionError(f"I_2^+ sufficiency under exact tie-aware failed: {i2plus_exact_tie_k2_gaps} gaps")

    return {
        "n_cells": len(rows),
        "positive_theorem_cells_checked": pos_theorem_k2_checked,
        "positive_theorem_k_ge_2_gaps": pos_theorem_k2_gaps,
        "i2plus_exact_tie_cells_checked": i2plus_exact_tie_k2_checked,
        "i2plus_exact_tie_k_ge_2_gaps": i2plus_exact_tie_k2_gaps,
        "rows": rows,
    }


def build_p0_3_explicit_counterexamples() -> dict[str, Any]:
    """Construct and verify 4 explicit minimal counterexample families sharing ``(k, W_1, W_2)``."""
    counterexamples: list[dict[str, Any]] = []

    # 1a. runner_up_earlier in VoteLock: [A, B, A] vs [B, A, A] at k=3, H=6
    d6 = (2, 3, 4, 5, 6)
    tr_aba = [_make_trace("A"), _make_trace("B"), _make_trace("A")]
    tr_baa = [_make_trace("B"), _make_trace("A"), _make_trace("A")]
    st_aba = build_prefix_state(tr_aba, [1.0, 1.0, 1.0], horizon=6, k=3, cluster_mode="legacy")
    st_baa = build_prefix_state(tr_baa, [1.0, 1.0, 1.0], horizon=6, k=3, cluster_mode="legacy")
    assert st_aba.w1 == st_baa.w1 == 2.0 and st_aba.w2 == st_baa.w2 == 1.0
    assert st_aba.runner_up_earlier is False and st_baa.runner_up_earlier is True
    assert evaluate_votelock_decision(st_aba, checkable_depths=d6, exact_tie_aware=True)["action"] == "continue"
    assert evaluate_votelock_decision(st_baa, checkable_depths=d6, exact_tie_aware=True)["action"] == "continue"
    b_vl_aba = int(compute_votelock_max_safe_batch(st_aba, 6, checkable_depths=d6, max_batch_size=6, exact_tie_aware=True)["b_star"])
    b_vl_baa = int(compute_votelock_max_safe_batch(st_baa, 6, checkable_depths=d6, max_batch_size=6, exact_tie_aware=True)["b_star"])
    assert b_vl_aba == 1 and b_vl_baa == 2
    counterexamples.append(
        {
            "id": "1a_runner_up_earlier_VoteLock",
            "policy": "VoteLock(exact_tie_aware=True, H=6)",
            "shared_summary": {"k": 3, "w1": 2.0, "w2": 1.0},
            "h_a": "[A, B, A] (runner_up_earlier=False)",
            "h_b": "[B, A, A] (runner_up_earlier=True)",
            "b_star_a": b_vl_aba,
            "b_star_b": b_vl_baa,
            "gap": abs(b_vl_baa - b_vl_aba),
            "verified": True,
        }
    )

    # 1b. runner_up_earlier in Exact_Stop: [A, B, A] vs [B, A, A] at k=3, H=6, tau=0.35
    pol_ex = PolicySpec("Exact_Stop", (2, 4, 6), 6, het_tier1_agree=True, shrink_m=1.0)
    cfg_ex = DecisionConfig(tau=0.35)
    assert evaluate_certified_depth_decision(st_aba, pol_ex, cfg_ex, checkable_depths=d6, exact_tie_aware=True)["action"] == "continue"
    assert evaluate_certified_depth_decision(st_baa, pol_ex, cfg_ex, checkable_depths=d6, exact_tie_aware=True)["action"] == "continue"
    b_ex_aba = int(compute_max_safe_batch_from_state(st_aba, 6, pol_ex, cfg_ex, checkable_depths=d6, max_batch_size=6, exact_tie_aware=True)["b_star"])
    b_ex_baa = int(compute_max_safe_batch_from_state(st_baa, 6, pol_ex, cfg_ex, checkable_depths=d6, max_batch_size=6, exact_tie_aware=True)["b_star"])
    assert b_ex_aba == 1 and b_ex_baa == 2
    counterexamples.append(
        {
            "id": "1b_runner_up_earlier_ExactStop",
            "policy": "Exact_Stop(tau=0.35, exact_tie_aware=True, H=6)",
            "shared_summary": {"k": 3, "w1": 2.0, "w2": 1.0},
            "h_a": "[A, B, A] (runner_up_earlier=False)",
            "h_b": "[B, A, A] (runner_up_earlier=True)",
            "b_star_a": b_ex_aba,
            "b_star_b": b_ex_baa,
            "gap": abs(b_ex_baa - b_ex_aba),
            "verified": True,
        }
    )

    # 2. k=1 heterogeneous slot-1 family tag when slot-2 varies (family_tags[0] = "" vs "A")
    pol_p = PolicySpec("P", (2, 4, 6), 6, het_tier1_agree=True, shrink_m=1.0)
    cfg_p = DecisionConfig(tau=0.30)
    st_k1_tag_a = build_prefix_state([_make_trace("X", side="A")], [1.0], horizon=6, k=1, cluster_mode="legacy")
    st_k1_untagged = build_prefix_state([{"extracted_answer": "X", "is_length_truncated": False}], [1.0], horizon=6, k=1, cluster_mode="legacy")
    assert st_k1_tag_a.w1 == st_k1_untagged.w1 == 1.0 and st_k1_tag_a.w2 == st_k1_untagged.w2 == 0.0
    b_k1_het = int(compute_max_safe_batch_from_state(st_k1_tag_a, 6, pol_p, cfg_p, checkable_depths=d6, max_batch_size=6, slot2_distinct_family=True)["b_star"])
    b_k1_no = int(compute_max_safe_batch_from_state(st_k1_untagged, 6, pol_p, cfg_p, checkable_depths=d6, max_batch_size=6, slot2_distinct_family=True)["b_star"])
    assert b_k1_het == 1 and b_k1_no == 2
    counterexamples.append(
        {
            "id": "2_k1_slot1_family_tag",
            "policy": "P(C=(2,4,6), tau=0.30, het=True, H=6)",
            "shared_summary": {"k": 1, "w1": 1.0, "w2": 0.0},
            "h_a": "[('X', 1.0, side='A')] with distinct slot-2 family",
            "h_b": "[('X', 1.0, side='')] untagged slot-1",
            "b_star_a": b_k1_het,
            "b_star_b": b_k1_no,
            "gap": abs(b_k1_no - b_k1_het),
            "verified": True,
        }
    )

    # 3a. Total-mass / normalization-dependent: CISC (raw_softmax)
    cisc_tr_a = [_make_trace("A"), _make_trace("B"), _make_trace(None), _make_trace(None)]
    cisc_tr_b = [_make_trace("A"), _make_trace("B"), _make_trace("C"), _make_trace("D")]
    cisc_sc_a = [0.7, 0.5, 0.0, 0.0]
    cisc_sc_b = [0.7, 0.5, 0.5, 0.5]
    ev_ca = evaluate_cisc_prefix(cisc_tr_a, cisc_sc_a, 8, tau_cisc=0.85, temp=0.2, norm_mode="raw_softmax", cluster_mode="legacy")
    ev_cb = evaluate_cisc_prefix(cisc_tr_b, cisc_sc_b, 8, tau_cisc=0.85, temp=0.2, norm_mode="raw_softmax", cluster_mode="legacy")
    assert not ev_ca["halted"] and not ev_cb["halted"]
    b_ca = int(compute_cisc_exact_safe_batch(ev_ca, 8, tau_cisc=0.85, temp=0.2, norm_mode="raw_softmax", max_batch_size=8)["b_star"])
    b_cb = int(compute_cisc_exact_safe_batch(ev_cb, 8, tau_cisc=0.85, temp=0.2, norm_mode="raw_softmax", max_batch_size=8)["b_star"])
    assert b_ca == 1 and b_cb == 2
    counterexamples.append(
        {
            "id": "3a_total_mass_CISC_raw_softmax",
            "policy": "CISC(raw_softmax, tau=0.85, T=0.2, H=8)",
            "shared_summary": {"k": 4, "w1": 0.7, "w2": 0.5},
            "h_a": "[A:0.7, B:0.5, None:0, None:0]",
            "h_b": "[A:0.7, B:0.5, C:0.5, D:0.5]",
            "b_star_a": b_ca,
            "b_star_b": b_cb,
            "gap": abs(b_cb - b_ca),
            "verified": True,
        }
    )

    # 3b. Total-mass / normalization-dependent: ReASC-ClusterMean
    rc_tr_a = [_make_trace("A"), _make_trace("A"), _make_trace("A"), _make_trace("B"), _make_trace(None)]
    rc_w_a = [0.35, 0.35, 0.35, 1.0, 0.0]
    rc_tr_b = [_make_trace("A"), _make_trace("A"), _make_trace("A"), _make_trace("B"), _make_trace("C")]
    rc_w_b = [0.35, 0.35, 0.35, 1.0, 0.5]
    ev_ra = evaluate_reas_cluster_mean_prefix(rc_tr_a, rc_w_a, 10, cluster_mode="legacy")
    ev_rb = evaluate_reas_cluster_mean_prefix(rc_tr_b, rc_w_b, 10, cluster_mode="legacy")
    assert not ev_ra["halted"] and not ev_rb["halted"]
    b_ra = int(compute_reas_cluster_mean_safe_batch(ev_ra["masses"], ev_ra["counts"], ev_ra["w_tot"], 5, 10, max_batch_size=10)["b_star"])
    b_rb = int(compute_reas_cluster_mean_safe_batch(ev_rb["masses"], ev_rb["counts"], ev_rb["w_tot"], 5, 10, max_batch_size=10)["b_star"])
    assert b_ra == 3 and b_rb == 5
    counterexamples.append(
        {
            "id": "3b_total_mass_ReASC_ClusterMean",
            "policy": "ReASC-ClusterMean(H=10)",
            "shared_summary": {"k": 5, "w1": 1.05, "w2": 1.0},
            "h_a": "[A:0.35x3, B:1.0, None:0] (w_tot=2.05)",
            "h_b": "[A:0.35x3, B:1.0, C:0.5] (w_tot=2.55)",
            "b_star_a": b_ra,
            "b_star_b": b_rb,
            "gap": abs(b_rb - b_ra),
            "verified": True,
        }
    )

    # 3c. Count-vs-mass normalization-dependent: ASC-Dirichlet under continuous weights
    asc_tr_a = [_make_trace("A"), _make_trace("A"), _make_trace("B"), _make_trace(None)]
    asc_tr_b = [_make_trace("A"), _make_trace("B"), _make_trace(None), _make_trace(None)]
    st_asc_a = build_prefix_state(asc_tr_a, [0.5, 0.5, 0.5, 0.0], horizon=8, k=4, cluster_mode="legacy")
    st_asc_b = build_prefix_state(asc_tr_b, [1.0, 0.5, 0.0, 0.0], horizon=8, k=4, cluster_mode="legacy")
    assert st_asc_a.w1 == st_asc_b.w1 == 1.0 and st_asc_a.w2 == st_asc_b.w2 == 0.5
    ev_aa = evaluate_asc_dirichlet_prefix(asc_tr_a, 8, conf_thresh=0.90, cluster_mode="legacy")
    ev_ab = evaluate_asc_dirichlet_prefix(asc_tr_b, 8, conf_thresh=0.90, cluster_mode="legacy")
    assert not ev_aa["halted"] and not ev_ab["halted"]
    b_aa = int(compute_asc_dirichlet_max_safe_batch(4, ev_aa["n1"], ev_aa["n2"], 8, conf_thresh=0.90, max_batch_size=8)["b_star"])
    b_ab = int(compute_asc_dirichlet_max_safe_batch(4, ev_ab["n1"], ev_ab["n2"], 8, conf_thresh=0.90, max_batch_size=8)["b_star"])
    assert b_aa != b_ab
    counterexamples.append(
        {
            "id": "3c_unweighted_counts_ASC_Dirichlet",
            "policy": "ASC-Dirichlet(conf=0.90, H=8)",
            "shared_summary": {"k": 4, "w1": 1.0, "w2": 0.5},
            "h_a": "[A:0.5, A:0.5, B:0.5, None:0] (n1=2, n2=1)",
            "h_b": "[A:1.0, B:0.5, None:0, None:0] (n1=1, n2=1)",
            "b_star_a": b_aa,
            "b_star_b": b_ab,
            "gap": abs(b_ab - b_aa),
            "verified": True,
        }
    )

    # 4. Sequence-order / streak-dependent: ESC_sliding (even sharing runner_up_earlier=True!)
    esc_a = ["B", "A", "A", "C"]
    esc_b = ["B", "C", "A", "A"]
    st_ea = build_prefix_state([_make_trace(c) for c in esc_a], [1.0] * 4, horizon=8, k=4, cluster_mode="legacy")
    st_eb = build_prefix_state([_make_trace(c) for c in esc_b], [1.0] * 4, horizon=8, k=4, cluster_mode="legacy")
    assert st_ea.w1 == st_eb.w1 == 2.0 and st_ea.w2 == st_eb.w2 == 1.0
    assert st_ea.runner_up_earlier is True and st_eb.runner_up_earlier is True
    b_ea = int(compute_esc_max_safe_batch(esc_a, [True] * 4, 8, window_size=3, max_batch_size=8, mode="sliding")["b_star"])
    b_eb = int(compute_esc_max_safe_batch(esc_b, [True] * 4, 8, window_size=3, max_batch_size=8, mode="sliding")["b_star"])
    assert b_ea == 2 and b_eb == 1
    counterexamples.append(
        {
            "id": "4_streak_order_ESC_sliding",
            "policy": "ESC_sliding(w=3, H=8)",
            "shared_summary": {"k": 4, "w1": 2.0, "w2": 1.0, "runner_up_earlier": True},
            "h_a": "[B, A, A, C] (tail_len=1)",
            "h_b": "[B, C, A, A] (tail_len=2)",
            "b_star_a": b_ea,
            "b_star_b": b_eb,
            "gap": abs(b_ea - b_eb),
            "verified": True,
        }
    )

    return {
        "n_counterexamples": len(counterexamples),
        "all_verified": all(c["verified"] for c in counterexamples),
        "counterexamples": counterexamples,
    }


def evaluate_p0_3_empirical_l2_l2plus_l3(
    datasets: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Measure empirical L2 vs L2+ vs L3 batch and round gap rates on Reserve_80 and K32_Combined_60."""
    d32 = tuple(range(2, 33))
    d32_vl = tuple(range(1, 33))
    c_flag = (2, 4, 6, 12, 18, 24, 32)
    c_even = tuple(range(2, 33, 2))
    specs: list[tuple[str, PolicySpec | None, float | None, bool, str | None]] = [
        ("S_sparse", PolicySpec("S", c_flag, 32, het_tier1_agree=True, shrink_m=1.0), 0.45, False, None),
        ("P_sparse", PolicySpec("P", (4, 8, 16, 32), 32, het_tier1_agree=True, shrink_m=1.0), 0.45, False, None),
        ("Exact_Stop", PolicySpec("Exact_Stop", c_even, 32, het_tier1_agree=True, shrink_m=1.0), 0.35, False, None),
        ("Exact_Stop", PolicySpec("Exact_Stop", c_even, 32, het_tier1_agree=True, shrink_m=1.0), 0.35, True, None),
        ("K2_then_Exact_Stop", PolicySpec("K2_then_Exact_Stop", c_even, 32, het_tier1_agree=True, shrink_m=1.0), 0.35, True, None),
        ("VoteLock", None, None, False, "default_eps"),
        ("VoteLock", None, None, True, "exact_tie_aware"),
    ]

    rows: list[dict[str, Any]] = []
    for ds in datasets:
        dname = str(ds["name"])
        paths = ds["paths"]
        scores = ds["scores"]
        cm = str(ds.get("cluster_mode", "v2_online"))
        pre_all = (
            ds["precomputed_states"]
            if ds.get("precomputed_states") is not None
            else [
                {k: build_prefix_state(seq[:k], ws[:k], horizon=32, k=k, cluster_mode=cm) for k in range(1, 32)}
                for seq, ws in zip(paths, scores, strict=True)
            ]
        )

        for pname, pol, tau, ex, vl_mode in specs:
            cfg = None if tau is None else DecisionConfig(tau=tau)
            d_active = d32_vl if vl_mode is not None else d32
            n_states = 0
            l2_ne_l3 = 0
            l2p_ne_l3 = 0
            l2_ov = 0
            l2p_ov = 0
            r_l2 = 0
            r_l2p = 0
            r_l3 = 0
            r_l2_ne_l3 = 0
            r_l2p_ne_l3 = 0

            for st_map in pre_all:
                k_ser = 32
                for k in range(1, 32):
                    st = st_map[k]
                    act = _eval_dag_node_action(
                        st, parent_policy=pol, config=cfg, checkable_depths=d_active, exact_tie_aware=ex, votelock_mode=vl_mode
                    )
                    if k in d_active and act != "continue":
                        k_ser = k
                        break
                    n_states += 1
                    w1_v = float(st.w1)
                    w2_v = float(st.w2)
                    rue = bool(st.runner_up_earlier)
                    if vl_mode is not None:
                        b3 = int(compute_votelock_max_safe_batch(st, 32, checkable_depths=d_active, max_batch_size=8, exact_tie_aware=ex, include_witness=False)["b_star"])
                        b2 = int(compute_votelock_l2_or_l2plus_batch(k, w1_v, w2_v, False, 32, checkable_depths=d_active, max_batch_size=8, mode=vl_mode, use_tie_bit=False)["b_star"])
                        b2p = int(compute_votelock_l2_or_l2plus_batch(k, w1_v, w2_v, rue, 32, checkable_depths=d_active, max_batch_size=8, mode=vl_mode, use_tie_bit=True)["b_star"])
                    else:
                        assert pol is not None and cfg is not None
                        b3 = int(compute_max_safe_batch_from_state(st, 32, pol, cfg, checkable_depths=d_active, max_batch_size=8, slot2_distinct_family=True, exact_tie_aware=ex, include_witness=False)["b_star"])
                        b2 = int(compute_level2_top2_only_batch(k, w1_v, w2_v, 32, pol, cfg, checkable_depths=d_active, max_batch_size=8, slot2_distinct_family=True, exact_tie_aware=ex)["b_safe"])
                        b2p = int(compute_level2plus_batch(k, w1_v, w2_v, rue, 32, pol, cfg, checkable_depths=d_active, max_batch_size=8, slot2_distinct_family=True, exact_tie_aware=ex)["b_safe"])
                    if b2 != b3:
                        l2_ne_l3 += 1
                    if b2p != b3:
                        l2p_ne_l3 += 1
                    if b2 > b3:
                        l2_ov += 1
                    if b2p > b3:
                        l2p_ov += 1

                # Path-level rounds
                rds_by_m: dict[str, int] = {}
                for m_tag in ("l2", "l2p", "l3"):
                    pos = 0
                    rds = 0
                    while pos < k_ser:
                        stp = None if pos == 0 else st_map[pos]
                        w1p = 0.0 if stp is None else float(stp.w1)
                        w2p = 0.0 if stp is None else float(stp.w2)
                        ruep = False if stp is None else bool(stp.runner_up_earlier)
                        if vl_mode is not None:
                            if m_tag == "l3":
                                step = int(compute_votelock_max_safe_batch(stp, 32, checkable_depths=d_active, max_batch_size=8, exact_tie_aware=ex, include_witness=False)["b_star"])
                            elif m_tag == "l2":
                                step = int(compute_votelock_l2_or_l2plus_batch(pos, w1p, w2p, False, 32, checkable_depths=d_active, max_batch_size=8, mode=vl_mode, use_tie_bit=False)["b_star"])
                            else:
                                step = int(compute_votelock_l2_or_l2plus_batch(pos, w1p, w2p, ruep, 32, checkable_depths=d_active, max_batch_size=8, mode=vl_mode, use_tie_bit=True)["b_star"])
                        else:
                            assert pol is not None and cfg is not None
                            if m_tag == "l3":
                                step = int(compute_max_safe_batch_from_state(stp, 32, pol, cfg, checkable_depths=d_active, max_batch_size=8, slot2_distinct_family=True, exact_tie_aware=ex, include_witness=False)["b_star"])
                            elif m_tag == "l2":
                                step = int(compute_level2_top2_only_batch(pos, w1p, w2p, 32, pol, cfg, checkable_depths=d_active, max_batch_size=8, slot2_distinct_family=True, exact_tie_aware=ex)["b_safe"])
                            else:
                                step = int(compute_level2plus_batch(pos, w1p, w2p, ruep, 32, pol, cfg, checkable_depths=d_active, max_batch_size=8, slot2_distinct_family=True, exact_tie_aware=ex)["b_safe"])
                        if step < 1:
                            raise AssertionError(f"Non-positive step {step} in {dname}/{pname}/{m_tag}")
                        pos = min(32, pos + step)
                        rds += 1
                    rds_by_m[m_tag] = rds
                r_l2 += rds_by_m["l2"]
                r_l2p += rds_by_m["l2p"]
                r_l3 += rds_by_m["l3"]
                if rds_by_m["l2"] != rds_by_m["l3"]:
                    r_l2_ne_l3 += 1
                if rds_by_m["l2p"] != rds_by_m["l3"]:
                    r_l2p_ne_l3 += 1

            n_p = max(1, len(paths))
            rows.append(
                {
                    "dataset": dname,
                    "policy": pname,
                    "tau": tau,
                    "exact_tie_aware": ex,
                    "n_alive_states": n_states,
                    "l2_vs_l3_state_gap_count": l2_ne_l3,
                    "l2_vs_l3_state_gap_rate": round(l2_ne_l3 / max(1, n_states), 6),
                    "l2plus_vs_l3_state_gap_count": l2p_ne_l3,
                    "l2plus_vs_l3_state_gap_rate": round(l2p_ne_l3 / max(1, n_states), 6),
                    "l2_overshoots": l2_ov,
                    "l2plus_overshoots": l2p_ov,
                    "l2_vs_l3_round_gap_probs": r_l2_ne_l3,
                    "l2plus_vs_l3_round_gap_probs": r_l2p_ne_l3,
                    "mean_rounds_l2": round(r_l2 / n_p, 4),
                    "mean_rounds_l2plus": round(r_l2p / n_p, 4),
                    "mean_rounds_l3": round(r_l3 / n_p, 4),
                }
            )

    return {
        "n_cells": len(rows),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# P0-4: Strict Tie-Semantic VoteLock Full Verification
# ---------------------------------------------------------------------------


def evaluate_votelock_strict_no_tie_decision(
    state: PrefixState | None,
    *,
    checkable_depths: Sequence[int],
) -> dict[str, Any]:
    """Evaluate VoteLock under ``strict_no_tie`` (strict ``>`` majority where ties never early-lock)."""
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
    if state.leader is None or not state.masses:
        return {"action": "continue", "canonical_answer": None, "k": k, "exit_reason": "continue"}
    rem = float(h - k)
    locked = float(state.w1) > rem and all(
        (float(w_op) + rem) < float(state.w1)
        for cand, w_op in state.masses
        if cand != state.leader
    )
    if locked:
        return {
            "action": "accept",
            "canonical_answer": state.leader,
            "k": k,
            "exit_reason": "early_lock_strict_no_tie",
        }
    return {"action": "continue", "canonical_answer": None, "k": k, "exit_reason": "continue"}


def compute_votelock_strict_no_tie_max_safe_batch(
    state: PrefixState | None,
    horizon: int,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    include_witness: bool = True,
) -> dict[str, Any]:
    """Closed-form ``b*_VoteLock(h_k)`` under ``strict_no_tie`` semantics."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _normalize_depths(checkable_depths, h)
    k = 0 if state is None else _require_strict_int(state.k, "state.k", min_value=1)
    if k >= h:
        raise ValueError(f"k={k} must be < horizon={h}")

    if state is not None and k in d_cps:
        cur = evaluate_votelock_strict_no_tie_decision(state, checkable_depths=d_cps)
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
        dec = evaluate_votelock_strict_no_tie_decision(st_acc, checkable_depths=d_cps)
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


def compute_votelock_strict_no_tie_static_schedule(
    horizon: int,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
) -> dict[str, Any]:
    """Worst-case zero-overshoot static schedule for ``VoteLock`` under ``strict_no_tie``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _normalize_depths(checkable_depths, h)

    # Strict > majority requires t > H - t (e.g., H/2 + 1 for even H)
    k_min_wc = next((t for t in d_cps if t > (h - t)), h)
    sched: list[int] = []
    pos = 0
    per_depth: dict[int, int] = {}
    while pos < h:
        unclipped = (k_min_wc - pos) if pos < k_min_wc else (next(t for t in d_cps if t > pos) - pos)
        step = min(b_cap, max(1, unclipped))
        per_depth[pos] = step
        sched.append(step)
        pos += step
    for u in range(h):
        if u not in per_depth:
            unclipped = (k_min_wc - u) if u < k_min_wc else (next(t for t in d_cps if t > u) - u)
            per_depth[u] = min(b_cap, max(1, unclipped))
    return {
        "horizon": h,
        "k_min_wc": int(k_min_wc),
        "schedule": sched,
        "per_depth_step": per_depth,
    }


def evaluate_votelock_mode_decision(
    state: PrefixState | None,
    *,
    checkable_depths: Sequence[int],
    mode: str,
    prune_eps: float = PRUNE_EPS,
) -> dict[str, Any]:
    """Unified VoteLock decision dispatcher across ``exact_tie_aware``, ``default_eps``, ``strict_no_tie``."""
    if mode == "strict_no_tie":
        return evaluate_votelock_strict_no_tie_decision(state, checkable_depths=checkable_depths)
    if mode == "exact_tie_aware":
        return evaluate_votelock_decision(state, checkable_depths=checkable_depths, prune_eps=0.0, exact_tie_aware=True)
    if mode == "default_eps":
        return evaluate_votelock_decision(
            state, checkable_depths=checkable_depths, prune_eps=prune_eps, exact_tie_aware=False
        )
    raise ValueError(f"Unknown VoteLock mode {mode!r}")


def simulate_votelock_mode_path(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    horizon: int,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    mode: str = "exact_tie_aware",
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    prune_eps: float = PRUNE_EPS,
    trace_latency_fn: Callable[[Mapping[str, Any]], float] | None = None,
    precomputed_states: Mapping[int, PrefixState] | None = None,
    static_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate Serial, Fixed_B, L0_Static, L1b_Single, L1b_Hist, and L3_bstar under a VoteLock tie mode."""
    if mode not in VOTELOCK_MODES:
        raise ValueError(f"Unknown VoteLock mode {mode!r}")
    h = _require_strict_int(horizon, "horizon", min_value=1)
    b_cap = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
    d_cps = _normalize_depths(checkable_depths, h)
    lat_fn = trace_latency_fn if trace_latency_fn is not None else _default_trace_latency_s
    ex = mode == "exact_tie_aware"

    if static_info is not None:
        st_info = static_info
    elif mode == "strict_no_tie":
        st_info = compute_votelock_strict_no_tie_static_schedule(h, checkable_depths=d_cps, max_batch_size=b_cap)
    else:
        st_info = compute_votelock_protocol_safe_static_schedule(
            h, checkable_depths=d_cps, max_batch_size=b_cap, exact_tie_aware=ex
        )

    def _get_st(k_val: int, obs_tr: list[dict[str, Any]], obs_w: list[float]) -> PrefixState:
        if precomputed_states is not None:
            return precomputed_states[k_val]
        return build_prefix_state(
            obs_tr[:k_val], obs_w[:k_val], horizon=h, k=k_val, cluster_mode=cluster_mode, angle_mode=angle_mode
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
            if precomputed_states is None:
                rev = sanitize_prefix_traces(traces[k:k_next], k_next - k)
                obs_tr.extend(rev)
                obs_w.extend(float(x) for x in weights[k:k_next])
            batches.append(k_next - k)
            wait_s += max(float(lat_fn(tr)) for tr in traces[k:k_next])

            for d in d_cps:
                if k < d <= k_next:
                    st_d = _get_st(d, obs_tr, obs_w)
                    dec = evaluate_votelock_mode_decision(
                        st_d, checkable_depths=d_cps, mode=mode, prune_eps=prune_eps
                    )
                    if dec["action"] != "continue":
                        if not allow_overshoot and d < k_next:
                            raise AssertionError(f"VoteLock({mode}) overshot at d={d} < k_next={k_next}")
                        st_end = _get_st(k_next, obs_tr, obs_w)
                        return {
                            "accepted": dec["action"] == "accept",
                            "canonical_answer": dec["canonical_answer"],
                            "exit_reason": dec["exit_reason"],
                            "k_used": int(d),
                            "calls_dispatched": int(k_next),
                            "extra_calls": int(k_next - d),
                            "n_rounds": len(batches),
                            "batch_wait_s": float(wait_s),
                            "cum_tokens": float(st_end.cum_tokens),
                            "padded_slot_accessed": any(bool(t.get("_is_replay_pad")) for t in traces[:k_next]),
                        }
            k = k_next
        raise AssertionError("VoteLock failed to terminate")

    ser = _run_one(lambda k, _st: next(d for d in d_cps if d > k) - k, allow_overshoot=False)
    if mode == "strict_no_tie" and int(ser["k_used"]) < h and ser["accepted"]:
        st_full = _get_st(h, list(sanitize_prefix_traces(traces[:h], h)), [float(x) for x in weights[:h]])
        if float(st_full.w1) <= float(st_full.w2) or st_full.leader != ser["canonical_answer"]:
            raise AssertionError(f"strict_no_tie early lock failed strict terminal winner invariance: {ser}")

    fixed_b = _run_one(lambda k, _st: min(b_cap, h - k), allow_overshoot=True)
    l0 = _run_one(lambda k, _st: st_info["per_depth_step"][k], allow_overshoot=False)
    l1b_hist = _run_one(
        lambda k, st: compute_votelock_history_reachable_l1b_batch(
            k, 0.0 if st is None else float(st.w1), h, checkable_depths=d_cps, max_batch_size=b_cap, mode=mode, prune_eps=prune_eps
        )["b_safe"],
        allow_overshoot=False,
    )
    if mode == "strict_no_tie":
        l3 = _run_one(
            lambda k, st: compute_votelock_strict_no_tie_max_safe_batch(
                st, h, checkable_depths=d_cps, max_batch_size=b_cap, include_witness=False
            )["b_star"],
            allow_overshoot=False,
        )
    else:
        l3 = _run_one(
            lambda k, st: compute_votelock_max_safe_batch(
                st, h, checkable_depths=d_cps, max_batch_size=b_cap, prune_eps=prune_eps, exact_tie_aware=ex, include_witness=False
            )["b_star"],
            allow_overshoot=False,
        )

    for nm, out in (("fixed_batch", fixed_b), ("level0_static", l0), ("level1b_hist", l1b_hist), ("level3_bstar", l3)):
        if (
            bool(out["accepted"]) != bool(ser["accepted"])
            or out["canonical_answer"] != ser["canonical_answer"]
            or int(out["k_used"]) != int(ser["k_used"])
        ):
            raise AssertionError(f"VoteLock({mode}) mismatch on {nm}: {out} vs serial {ser}")
    return {
        "serial": ser,
        "fixed_batch": fixed_b,
        "level0_static": l0,
        "level1b_hist": l1b_hist,
        "level3_bstar": l3,
    }


def verify_votelock_all_modes_oracle(
    *,
    dag_cache: dict[tuple[int, tuple[float, ...], bool], PrefixDAG] | None = None,
) -> dict[str, Any]:
    """Exhaustive H in {4, 5, 6} suffix-tree oracle across all 3 VoteLock tie modes and diverse D."""
    cache = dag_cache if dag_cache is not None else {}
    specs: list[tuple[int, tuple[float, ...], list[tuple[int, ...]]]] = [
        (4, (0.0, 1.0), [(1, 2, 3, 4), (2, 3, 4), (2, 4)]),
        (4, (0.0, 0.5, 1.0), [(1, 2, 3, 4), (2, 3, 4), (2, 4)]),
        (5, (0.0, 1.0), [(1, 2, 3, 4, 5), (2, 3, 4, 5), (2, 5), (3, 5)]),
        (5, (0.0, 0.5, 1.0), [(1, 2, 3, 4, 5), (2, 3, 4, 5), (2, 5), (3, 5)]),
        (6, (0.0, 1.0), [(1, 2, 3, 4, 5, 6), (2, 3, 4, 5, 6), (2, 4, 6), (3, 6)]),
        (6, (0.0, 0.5, 1.0), [(1, 2, 3, 4, 5, 6), (2, 3, 4, 5, 6), (2, 4, 6), (3, 6)]),
    ]

    rows: list[dict[str, Any]] = []
    total_states_checked = 0
    total_mismatches = 0
    total_overshoots = 0
    total_witness_checks = 0
    total_witness_failures = 0

    for h, wgrid, d_list in specs:
        key = (h, wgrid, False)
        if key not in cache:
            cache[key] = build_symmetry_reduced_prefix_dag(h, weight_grid=wgrid, slot2_distinct_family=False)
        dag = cache[key]
        for d_cps in d_list:
            for mode in VOTELOCK_MODES:
                ex = mode == "exact_tie_aware"
                solved = solve_alive_dag_and_tree_tmin(
                    dag, parent_policy=None, config=None, checkable_depths=d_cps, exact_tie_aware=ex, votelock_mode=mode
                )
                stat = (
                    compute_votelock_strict_no_tie_static_schedule(h, checkable_depths=d_cps, max_batch_size=h)
                    if mode == "strict_no_tie"
                    else compute_votelock_protocol_safe_static_schedule(h, checkable_depths=d_cps, max_batch_size=h, exact_tie_aware=ex)
                )
                cell_states = 0
                cell_mism = 0
                cell_ov = 0
                cell_wit = 0
                cell_wit_fail = 0
                kw1_ora: dict[tuple[int, float], int] = {}

                for k in range(h):
                    for u in solved["alive"][k]:
                        st = dag.nodes_by_depth[k][u]
                        ora_b = min(h, int(solved["t_min_tree"][(k, u)]) - k)
                        res = (
                            compute_votelock_strict_no_tie_max_safe_batch(st, h, checkable_depths=d_cps, max_batch_size=h, include_witness=True)
                            if mode == "strict_no_tie"
                            else compute_votelock_max_safe_batch(st, h, checkable_depths=d_cps, max_batch_size=h, exact_tie_aware=ex, include_witness=True)
                        )
                        cell_states += 1
                        if int(res["b_star"]) != ora_b or int(res["t_min"]) != int(solved["t_min_tree"][(k, u)]):
                            cell_mism += 1
                        if int(res["b_star"]) > ora_b or int(stat["per_depth_step"][k]) > ora_b:
                            cell_ov += 1

                        w1 = 0.0 if st is None else float(st.w1)
                        if (k, w1) not in kw1_ora or ora_b < kw1_ora[(k, w1)]:
                            kw1_ora[(k, w1)] = ora_b

                        wit = res["tightness_witness"]
                        if wit is not None:
                            cell_wit += 1
                            st_tr: list[dict[str, Any]] = []
                            st_w: list[float] = []
                            cur_k, cur_u = k, u
                            rev_steps: list[tuple[str | None, float]] = []
                            while cur_k > 0:
                                pu, p_ans, p_w = solved["parent_step"][(cur_k, cur_u)]
                                rev_steps.append((p_ans, p_w))
                                cur_k -= 1
                                cur_u = pu
                            for p_ans, p_w in reversed(rev_steps):
                                st_tr.append(_make_trace(p_ans, side="A"))
                                st_w.append(float(p_w))
                            pad_n = h - int(res["t_min"])
                            full_tr = st_tr + list(wit["traces"]) + [_make_trace(None) for _ in range(pad_n)]
                            full_w = st_w + list(wit["weights"]) + [0.0] * pad_n
                            sim = simulate_votelock_mode_path(
                                full_tr, full_w, h, checkable_depths=d_cps, max_batch_size=1, mode=mode, cluster_mode="legacy"
                            )["serial"]
                            if int(sim["k_used"]) != int(res["t_min"]):
                                cell_wit_fail += 1

                for (k, w1), ora_b in kw1_ora.items():
                    l1b_h = int(compute_votelock_history_reachable_l1b_batch(k, w1, h, checkable_depths=d_cps, max_batch_size=h, mode=mode)["b_safe"])
                    if l1b_h > ora_b:
                        cell_ov += 1
                    if mode != "strict_no_tie":
                        l1b_s = int(compute_votelock_minimax_l1b_batch(k, w1, h, checkable_depths=d_cps, max_batch_size=h, exact_tie_aware=ex)["b_safe"])
                        if l1b_s > ora_b:
                            cell_ov += 1

                total_states_checked += cell_states
                total_mismatches += cell_mism
                total_overshoots += cell_ov
                total_witness_checks += cell_wit
                total_witness_failures += cell_wit_fail
                rows.append(
                    {
                        "horizon": h,
                        "weight_grid": ",".join(str(x) for x in wgrid),
                        "D": ",".join(str(x) for x in d_cps),
                        "mode": mode,
                        "n_states_checked": cell_states,
                        "mismatches": cell_mism,
                        "overshoots": cell_ov,
                        "witness_checks": cell_wit,
                        "witness_failures": cell_wit_fail,
                    }
                )

    if total_mismatches > 0 or total_overshoots > 0 or total_witness_failures > 0:
        raise AssertionError(
            f"VoteLock all-modes oracle failed: mism={total_mismatches}, ov={total_overshoots}, wit_fail={total_witness_failures}"
        )
    return {
        "n_cells": len(rows),
        "total_states_checked": total_states_checked,
        "total_mismatches": total_mismatches,
        "total_overshoots": total_overshoots,
        "total_witness_checks": total_witness_checks,
        "total_witness_failures": total_witness_failures,
        "rows": rows,
    }


def evaluate_p0_4_empirical_votelock_replay(
    pools: Sequence[Mapping[str, Any]],
    *,
    grade_fn: Callable[[Sequence[Mapping[str, Any]], int, bool, str | None, str | None, str], bool],
) -> dict[str, Any]:
    """Run strict-tie VoteLock replay across all zero-padding complete pools and ``B in {2, 4, 8}``."""
    rows: list[dict[str, Any]] = []
    total_overshoots = 0
    total_mismatches = 0
    total_padded = 0

    for pool in pools:
        pname = str(pool["name"])
        paths = pool["paths"]
        scores = pool["scores"]
        refs = pool.get("refs")
        cm = str(pool["cluster_mode"])
        lfn = pool["lat_fn"]
        h = int(pool["horizon"])
        d_vl = tuple(range(1, h + 1))
        n = len(paths)

        # Precompute PrefixStates once per pool across all (B, mode) cells
        pre_states: list[dict[int, PrefixState]] = (
            pool["precomputed_states"]
            if pool.get("precomputed_states") is not None
            else [
                {k: build_prefix_state(seq[:k], ws[:k], horizon=h, k=k, cluster_mode=cm) for k in range(1, h + 1)}
                for seq, ws in zip(paths, scores, strict=True)
            ]
        )

        for b_cap in (2, 4, 8):
            for mode in VOTELOCK_MODES:
                ex = mode == "exact_tie_aware"
                st_info = (
                    compute_votelock_strict_no_tie_static_schedule(h, checkable_depths=d_vl, max_batch_size=b_cap)
                    if mode == "strict_no_tie"
                    else compute_votelock_protocol_safe_static_schedule(
                        h, checkable_depths=d_vl, max_batch_size=b_cap, exact_tie_aware=ex
                    )
                )
                runs: list[dict[str, Any]] = []
                acc_flags: list[bool] = []
                corr_flags: list[bool] = []
                for i in range(n):
                    res = simulate_votelock_mode_path(
                        paths[i],
                        scores[i],
                        h,
                        checkable_depths=d_vl,
                        max_batch_size=b_cap,
                        mode=mode,
                        cluster_mode=cm,
                        trace_latency_fn=lfn,
                        precomputed_states=pre_states[i],
                        static_info=st_info,
                    )
                    runs.append(res)
                    ser = res["serial"]
                    acc = bool(ser["accepted"])
                    acc_flags.append(acc)
                    ref_i = None if refs is None else refs[i]
                    corr_flags.append(grade_fn(paths[i], int(ser["k_used"]), acc, ser["canonical_answer"], ref_i, cm))

                n_acc = sum(1 for a in acc_flags if a)
                n_cor = sum(1 for a, c in zip(acc_flags, corr_flags, strict=True) if a and c)
                risk_pct = round(100.0 * (n_acc - n_cor) / n_acc, 3) if n_acc > 0 else None

                ov = sum(
                    int(r[k]["extra_calls"] > 0)
                    for r in runs
                    for k in ("level0_static", "level1b_hist", "level3_bstar")
                )
                mism = sum(
                    int(
                        bool(r[k]["accepted"]) != bool(r["serial"]["accepted"])
                        or r[k]["canonical_answer"] != r["serial"]["canonical_answer"]
                        or int(r[k]["k_used"]) != int(r["serial"]["k_used"])
                    )
                    for r in runs
                    for k in ("fixed_batch", "level0_static", "level1b_hist", "level3_bstar")
                )
                pad_cnt = sum(1 for r in runs if r["level3_bstar"]["padded_slot_accessed"])
                total_overshoots += ov
                total_mismatches += mism
                total_padded += pad_cnt

                r_ser = sum(float(r["serial"]["n_rounds"]) for r in runs) / n
                r_fix = sum(float(r["fixed_batch"]["n_rounds"]) for r in runs) / n
                r_l0 = sum(float(r["level0_static"]["n_rounds"]) for r in runs) / n
                r_l1b = sum(float(r["level1b_hist"]["n_rounds"]) for r in runs) / n
                r_l3 = sum(float(r["level3_bstar"]["n_rounds"]) for r in runs) / n
                w_l0 = sum(float(r["level0_static"]["batch_wait_s"]) for r in runs) / n
                w_l3 = sum(float(r["level3_bstar"]["batch_wait_s"]) for r in runs) / n
                fix_ov_rate = sum(1 for r in runs if int(r["fixed_batch"]["extra_calls"]) > 0) / n

                rows.append(
                    {
                        "pool": pname,
                        "n_problems": n,
                        "horizon": h,
                        "B": b_cap,
                        "mode": mode,
                        "cov_pct": round(100.0 * n_acc / n, 3),
                        "c100_pct": round(100.0 * n_cor / n, 3),
                        "selective_risk_pct": risk_pct,
                        "mean_k_used": round(sum(float(r["serial"]["k_used"]) for r in runs) / n, 4),
                        "padded_slot_accessed_problems": pad_cnt,
                        "rounds_serial": round(r_ser, 4),
                        "rounds_fixed_B": round(r_fix, 4),
                        "fixed_B_overshoot_prob_rate": round(fix_ov_rate, 4),
                        "rounds_l0_static": round(r_l0, 4),
                        "rounds_l1b_hist": round(r_l1b, 4),
                        "rounds_l3_bstar": round(r_l3, 4),
                        "delta_r_l0_minus_l3": round(r_l0 - r_l3, 4),
                        "delta_r_l1b_minus_l3": round(r_l1b - r_l3, 4),
                        "wait_l0_static_s": round(w_l0, 2),
                        "wait_l3_bstar_s": round(w_l3, 2),
                        "safe_overshoots": ov,
                        "decision_mismatches": mism,
                    }
                )

    if total_overshoots > 0 or total_mismatches > 0 or total_padded > 0:
        raise AssertionError(
            f"Empirical VoteLock replay failed: ov={total_overshoots}, mism={total_mismatches}, pad={total_padded}"
        )
    return {
        "n_cells": len(rows),
        "total_overshoots": total_overshoots,
        "total_mismatches": total_mismatches,
        "total_padded_slots": total_padded,
        "rows": rows,
    }


__all__ = [
    "VOTELOCK_MODES",
    "PrefixDAG",
    "build_p0_3_explicit_counterexamples",
    "build_symmetry_reduced_prefix_dag",
    "compute_level1b_history_reachable_batch",
    "compute_level2plus_batch",
    "compute_min_alive_w2_history_reachable",
    "compute_votelock_history_reachable_l1b_batch",
    "compute_votelock_l2_or_l2plus_batch",
    "compute_votelock_strict_no_tie_max_safe_batch",
    "compute_votelock_strict_no_tie_static_schedule",
    "evaluate_p0_1_empirical_delta",
    "evaluate_p0_3_empirical_l2_l2plus_l3",
    "evaluate_p0_4_empirical_votelock_replay",
    "evaluate_votelock_mode_decision",
    "evaluate_votelock_strict_no_tie_decision",
    "run_p0_1_l1b_history_oracle_audit",
    "run_p0_2_d_supset_c_verification",
    "simulate_votelock_mode_path",
    "solve_alive_dag_and_tree_tmin",
    "verify_l2_sufficiency_dichotomy_oracle",
    "verify_votelock_all_modes_oracle",
]
