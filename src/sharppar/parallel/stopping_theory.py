"""Exact stopping theory, constructive diverging-suffix witnesses, and verification (WP19 E1 / G1).

Provides executable mathematical certificates and formal verification suites for:
  - P1: One-step stability of leader identity and shrunk support (on realizable prefixes).
  - T1: Necessary and sufficient (or explicitly marked conservative) constant-output
        prefix stopping certificates for fixed-horizon terminal policies (``Full``,
        ``Exact_Stop``, ``K2_then_Exact_Stop``) and sequential checkpoint policies
        (``P``, ``S``) on arbitrary strictly increasing checkpoint schedules ending at ``H``.
  - T2: Earliest safe stopping via O(H) constructive diverging-suffix witnesses.
  - T3: Feasible-region inclusion and budget dominance under lossless savings.
  - T4: Locality and closed-form upper bounds on lossless stopping savings.
  - P2: Strict budget/C100 expansion conditions and counterexamples.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .baselines_p1 import _SubmissionGrader, precompute_prefix_grid_states
from .certification import (
    LTT_DELTA,
    _require_finite_real,
    _require_strict_int,
    calibrate_ltt_arm_p0,
    clopper_pearson_upper,
)
from .policy_engine import (
    PRUNE_EPS,
    STABLE_GAP_EPS,
    DecisionConfig,
    PolicySpec,
    PrefixState,
    _is_winner_locked,
    build_prefix_state,
    decide,
    replay_path_offline,
)

FIXED_HORIZON_PARENTS: frozenset[str] = frozenset({"Full", "Exact_Stop", "K2_then_Exact_Stop"})
SEQUENTIAL_PARENTS: frozenset[str] = frozenset({"P", "S"})
SEQUENTIAL_EVEN_PARENTS: frozenset[str] = SEQUENTIAL_PARENTS
ALL_CERTIFIABLE_PARENTS: frozenset[str] = FIXED_HORIZON_PARENTS | SEQUENTIAL_PARENTS


def assert_prefix_masses_realizable(k: int, masses: Mapping[str, float]) -> None:
    """Assert that cluster ``masses`` can be realized by ``k`` traces with weights in ``[0, 1]``."""
    k_int = _require_strict_int(k, "k", min_value=1)
    if not isinstance(masses, Mapping):
        raise TypeError(f"masses must be a mapping, got {type(masses).__name__}")
    total_mass = 0.0
    min_slots = 0
    for cand, w_raw in masses.items():
        w = _require_finite_real(w_raw, f"masses[{cand!r}]")
        if w < 0.0 or w > float(k_int):
            raise ValueError(f"Mass for {cand!r} must be in [0.0, {float(k_int)}], got {w}")
        total_mass += w
        if w > 1e-12:
            min_slots += math.ceil(w - 1e-12)
    if total_mass > float(k_int) + 1e-9:
        raise ValueError(f"Total prefix mass {total_mass} exceeds k={k_int}")
    if min_slots > k_int:
        raise ValueError(
            f"Prefix masses {dict(masses)} require at least sum(ceil(w))={min_slots} traces, exceeding k={k_int}"
        )


def _validate_checkpoints(checkpoints: Sequence[int], horizon: int) -> tuple[int, ...]:
    """Validate strictly ascending integer checkpoints in ``1..horizon`` ending at ``horizon``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    if not checkpoints:
        raise ValueError("checkpoints must be non-empty")
    cps = tuple(_require_strict_int(c, "checkpoint", min_value=1) for c in checkpoints)
    if any(c > h for c in cps):
        raise ValueError(f"checkpoints must lie in 1..{h}, got {cps}")
    if any(cps[i] >= cps[i + 1] for i in range(len(cps) - 1)):
        raise ValueError(f"checkpoints must be strictly ascending, got {cps}")
    if cps[-1] != h:
        raise ValueError(f"Last checkpoint {cps[-1]} must equal horizon {h}")
    return cps


def _validate_extra_checkpoints(extra_checkpoints: Sequence[int], horizon: int) -> tuple[int, ...]:
    """Validate strictly ascending intermediate checkpoints in ``1..horizon-1``."""
    h = _require_strict_int(horizon, "horizon", min_value=1)
    extras = tuple(_require_strict_int(c, "extra_checkpoint", min_value=1) for c in extra_checkpoints)
    if any(c >= h for c in extras):
        raise ValueError(f"extra_checkpoints must be < horizon ({h}), got {extras}")
    if any(extras[i] >= extras[i + 1] for i in range(len(extras) - 1)):
        raise ValueError(f"extra_checkpoints must be strictly ascending, got {extras}")
    return extras


def _is_winner_locked_exact_with_step(prefix: PrefixState, step_budget: float, *, prune_eps: float) -> bool:
    """Return True iff prefix leader remains winner when rivals can gain at most ``step_budget``."""
    if prefix.leader is None or not prefix.masses:
        return False
    budget = float(step_budget)
    if budget <= 0.0:
        return True
    if prefix.w1 < budget - prune_eps:
        return False
    leader_idx = next(idx for idx, (cand, _) in enumerate(prefix.masses) if cand == prefix.leader)
    for idx, (cand, w_op) in enumerate(prefix.masses):
        if cand == prefix.leader:
            continue
        op_max = float(w_op) + budget
        if idx < leader_idx:
            if op_max >= prefix.w1 - prune_eps:
                return False
        else:
            if op_max > prefix.w1 - prune_eps:
                return False
    return True


def _pick_threatening_rival(
    prefix: PrefixState,
    step_budget: float,
    *,
    require_strict_gap_gt_one: bool = False,
) -> str:
    """Select the prefix rival (or unseen tag) that actually breaks stopping/lock within ``step_budget``.

    Uses exact remaining ``step_budget`` and exact first-appearance tie priority (earlier wins tie,
    later loses exact tie) rather than a fixed epsilon approximation.
    """
    seen = {cand for cand, _ in prefix.masses}
    unseen_name = "__UNSEEN_1__"
    while unseen_name in seen:
        unseen_name += "_X"

    if prefix.leader is None or not prefix.masses:
        return unseen_name

    budget = float(step_budget)
    leader_idx = next(idx for idx, (cand, _) in enumerate(prefix.masses) if cand == prefix.leader)
    scored_rivals: list[tuple[bool, float, int, str]] = []

    for idx, (cand, w_op) in enumerate(prefix.masses):
        if cand == prefix.leader:
            continue
        reachable = float(w_op) + budget
        is_earlier = idx < leader_idx
        if require_strict_gap_gt_one:
            threatens = reachable >= float(prefix.w1) - 1.0
        else:
            threatens = (reachable >= float(prefix.w1)) if is_earlier else (reachable > float(prefix.w1))
        # Prefer actual threatening rivals; among them maximize reachable mass, then earlier index.
        scored_rivals.append((threatens, reachable, 1 if is_earlier else 0, cand))

    unseen_reachable = budget
    unseen_threatens = (
        (unseen_reachable >= float(prefix.w1) - 1.0)
        if require_strict_gap_gt_one
        else (unseen_reachable > float(prefix.w1))
    )
    scored_rivals.append((unseen_threatens, unseen_reachable, 0, unseen_name))

    _, _, _, best_cand = max(scored_rivals, key=lambda item: (item[0], item[1], item[2]))
    return best_cand


def certify_prefix_stopping(
    prefix: PrefixState,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    exact_tie_aware: bool = False,
) -> dict[str, Any]:
    """Certify whether stopping at ``prefix.k < H`` preserves parent's decision over all suffixes.

    Supports arbitrary strictly ascending ``parent_policy.checkpoints`` in ``1..H`` ending at ``H``
    for ``Full``, ``Exact_Stop``, ``K2_then_Exact_Stop``, ``P``, and ``S``, assuming ``parent_policy``
    has not halted at any checkpoint ``c <= prefix.k``.
    """
    h = _require_strict_int(parent_policy.horizon, "horizon", min_value=1)
    cps = _validate_checkpoints(parent_policy.checkpoints, h)
    k = _require_strict_int(prefix.k, "prefix.k", min_value=1)
    m = float(parent_policy.shrink_m)
    tau = float(config.tau)
    if prefix.horizon != h:
        raise ValueError(f"PrefixState horizon={prefix.horizon} != policy horizon={h}")
    if k >= h:
        raise ValueError(f"Prefix stopping requires k < horizon ({h}), got k={k}")

    c_next = min(c for c in cps if c > k)
    d = int(c_next - k)
    r = int(h - k)

    pe = 0.0 if exact_tie_aware else float(config.prune_eps)
    ge = 0.0 if exact_tie_aware else float(config.gap_eps)
    de = 0.0 if exact_tie_aware else float(config.denom_eps)
    h_denom = float(h) + m
    can_rej = bool(((float(prefix.w1) + float(r)) / h_denom) < (tau - pe))

    pname = parent_policy.name
    locked_r = (
        _is_winner_locked_exact_with_step(prefix, float(r), prune_eps=0.0)
        if exact_tie_aware
        else _is_winner_locked(prefix, prune_eps=pe)
    )
    phi_term_std = bool(prefix.leader is not None and locked_r and (float(prefix.w1) / h_denom) >= tau)

    accept_branch: str | None = None
    if pname in ("Full", "Exact_Stop"):
        can_acc = phi_term_std
        if can_acc:
            accept_branch = "terminal"
        kind = "exact_iff" if exact_tie_aware else "float_guarded_exact_iff"
        is_exact = exact_tie_aware
    elif pname == "K2_then_Exact_Stop":
        phi_term = phi_term_std
        phi_k2 = False
        has_k2_early = bool(k < 2 and c_next == 2 < h and (not parent_policy.het_tier1_agree))
        if has_k2_early:
            locked_k2 = (
                _is_winner_locked_exact_with_step(prefix, 1.0, prune_eps=0.0)
                if exact_tie_aware
                else bool(prefix.leader is not None and (float(prefix.w1) - float(prefix.w2)) > (1.0 + ge))
            )
            phi_k2 = bool(prefix.leader is not None and locked_k2 and (float(prefix.w1) / (2.0 + m)) >= tau)
        can_acc = bool(phi_term or phi_k2)
        if phi_k2 and phi_term:
            accept_branch = "both"
        elif phi_k2:
            accept_branch = "early"
        elif phi_term:
            accept_branch = "terminal"
        kind = (
            "exact_iff"
            if exact_tie_aware
            else ("conservative_sufficient" if has_k2_early else "float_guarded_exact_iff")
        )
        is_exact = exact_tie_aware
    elif pname == "P":
        if c_next == h or (c_next == 2 and parent_policy.het_tier1_agree):
            locked_p_term = (
                _is_winner_locked_exact_with_step(prefix, float(r), prune_eps=0.0)
                if exact_tie_aware
                else bool(prefix.leader is not None and (float(prefix.w1) - float(prefix.w2)) > (float(r) + ge))
            )
            can_acc = bool(prefix.leader is not None and locked_p_term and (float(prefix.w1) / h_denom) >= tau)
            if can_acc:
                accept_branch = "terminal"
        else:
            locked_d = (
                _is_winner_locked_exact_with_step(prefix, float(d), prune_eps=0.0)
                if exact_tie_aware
                else bool(prefix.leader is not None and (float(prefix.w1) - float(prefix.w2)) > (float(d) + ge))
            )
            can_acc = bool(prefix.leader is not None and locked_d and (float(prefix.w1) / (float(c_next) + m)) >= tau)
            if can_acc:
                accept_branch = "early"
        kind = "exact_iff" if exact_tie_aware else "conservative_sufficient"
        is_exact = exact_tie_aware
    elif pname == "S":
        gap_guard = max(pe, 2.0 * ge + 1e-12)
        locked_s_term = (
            _is_winner_locked_exact_with_step(prefix, float(r), prune_eps=0.0)
            if exact_tie_aware
            else bool(prefix.leader is not None and (float(prefix.w1) - float(prefix.w2)) > (float(r) + gap_guard))
        )
        phi_term = bool(prefix.leader is not None and locked_s_term and (float(prefix.w1) / h_denom) >= tau)
        if c_next == h:
            can_acc = phi_term
            if can_acc:
                accept_branch = "terminal"
        else:
            gap_req = float(d) + 1.0 if exact_tie_aware else (float(d) + 1.0 + 2.0 * ge + 1e-12)
            phi_early = bool(
                prefix.leader is not None
                and not (c_next == 2 and parent_policy.het_tier1_agree)
                and (float(prefix.w1) - float(prefix.w2)) > gap_req
                and (float(prefix.w1) / (float(c_next) + 1.0 + m)) >= (tau + de)
            )
            can_acc = bool(phi_early or phi_term)
            if phi_early and phi_term:
                accept_branch = "both"
            elif phi_early:
                accept_branch = "early"
            elif phi_term:
                accept_branch = "terminal"
        kind = "exact_iff" if exact_tie_aware else "conservative_sufficient"
        is_exact = exact_tie_aware
    else:
        raise ValueError(f"Unsupported parent policy for stopping certificate: {pname!r}")

    if can_acc and can_rej:
        raise AssertionError(
            f"Stopping certificate contradiction for {pname} at k={k}, tau={tau}: both accept and reject fired"
        )
    if can_acc:
        action = "accept"
        ans = prefix.leader
    elif can_rej:
        action = "reject"
        ans = None
    else:
        action = "continue"
        ans = None
    return {
        "policy": pname,
        "k": k,
        "horizon": h,
        "next_checkpoint": int(c_next),
        "spacing_to_next": d,
        "remaining_to_horizon": r,
        "accept_branch": accept_branch,
        "can_accept": can_acc,
        "can_reject": can_rej,
        "action": action,
        "canonical_answer": ans,
        "certificate_kind": kind,
        "is_exact_iff": is_exact,
    }


def _make_trace(ans: str | None, *, side: str = "A") -> dict[str, Any]:
    return {
        "extracted_answer": ans,
        "is_length_truncated": ans is None,
        "skip_prm": ans is None,
        "side": side,
        "total_tokens": 100,
    }


def _outcome_pair(outcome: Any) -> tuple[bool, str | None]:
    return (bool(outcome.accepted), outcome.canonical_answer)


def _extract_prefix_side(trace: Mapping[str, Any]) -> str:
    val = trace.get("side") or trace.get("cohort") or trace.get("model")
    if isinstance(val, str) and val.strip():
        return val.strip()
    return "A"


def find_diverging_suffix_pair(
    prefix_traces: Sequence[Mapping[str, Any]],
    prefix_weights: Sequence[float],
    parent_policy: PolicySpec,
    config: DecisionConfig,
) -> tuple[list[dict[str, Any]], list[float], list[dict[str, Any]], list[float]] | None:
    """Construct two legal suffixes producing distinct outputs whenever exact stopping returns CONTINUE (T2)."""
    h = _require_strict_int(parent_policy.horizon, "horizon", min_value=1)
    cps = _validate_checkpoints(parent_policy.checkpoints, h)
    k = len(prefix_traces)
    m = float(parent_policy.shrink_m)
    tau = float(config.tau)
    cfg_exact = DecisionConfig(tau=tau, prune_eps=0.0, gap_eps=0.0, denom_eps=0.0)
    prefix = build_prefix_state(
        prefix_traces, prefix_weights, horizon=h, k=k, cluster_mode="legacy"
    )
    cert = certify_prefix_stopping(prefix, parent_policy, cfg_exact, exact_tie_aware=True)
    if cert["action"] != "continue":
        return None

    c_next = min(c for c in cps if c > k)
    d = c_next - k
    rem = h - k
    p_tr = list(prefix_traces)
    p_w = list(prefix_weights)
    same_side = _extract_prefix_side(p_tr[0]) if k >= 1 else "A"
    other_side = "B" if same_side != "B" else "A"

    win_cand = prefix.leader if prefix.leader is not None else "__UNSEEN_WIN__"
    suf1_tr: list[dict[str, Any]] = []
    for step_offset in range(rem):
        s_tag = other_side if (k == 1 and step_offset == 0 and c_next == 2 and parent_policy.het_tier1_agree) else same_side
        suf1_tr.append(_make_trace(win_cand, side=s_tag))
    suf1_w = [1.0] * rem

    if prefix.leader is None:
        if tau <= 0.0:
            suf2_tr = [_make_trace("__UNSEEN_ALT__", side=same_side) for _ in range(rem)]
            suf2_w = [1.0] * rem
        else:
            suf2_tr = [_make_trace(None, side=same_side) for _ in range(rem)]
            suf2_w = [0.0] * rem
        return suf1_tr, suf1_w, suf2_tr, suf2_w

    out1 = _outcome_pair(
        replay_path_offline(p_tr + suf1_tr, p_w + suf1_w, parent_policy, cfg_exact, cluster_mode="legacy")
    )

    pname = parent_policy.name
    if pname == "K2_then_Exact_Stop":
        if k < 2 and c_next == 2 < h and (not parent_policy.het_tier1_agree):
            step_budget_early = 1.0
        else:
            step_budget_early = float(rem)
    elif pname == "P" or pname == "S":
        if c_next == h or (c_next == 2 and parent_policy.het_tier1_agree):
            step_budget_early = float(rem)
        else:
            step_budget_early = float(d)
    else:
        step_budget_early = float(rem)

    need_strict_gap = bool(pname == "S" and c_next < h and not (c_next == 2 and parent_policy.het_tier1_agree))
    early_rival = _pick_threatening_rival(
        prefix, step_budget_early, require_strict_gap_gt_one=need_strict_gap
    )
    term_rival = _pick_threatening_rival(prefix, float(rem), require_strict_gap_gt_one=False)

    seen = {c for c, _ in prefix.masses}
    unseen_alt = "__UNSEEN_ALT__"
    while unseen_alt in seen or unseen_alt == win_cand:
        unseen_alt += "_R"

    # Candidate second suffixes ordered from analytic exact witnesses to O(H) fallback.
    candidates: list[tuple[list[dict[str, Any]], list[float]]] = []
    # 1. All-invalid zero-weight suffix (covers threshold rejections / non-accept).
    candidates.append(([_make_trace(None, side=same_side) for _ in range(rem)], [0.0] * rem))

    rival_pool: list[str] = []
    for rv in (early_rival, term_rival, unseen_alt, *[c for c, _ in prefix.masses if c != prefix.leader]):
        if rv not in rival_pool:
            rival_pool.append(rv)

    for rv in rival_pool:
        candidates.append(([_make_trace(rv, side=same_side) for _ in range(rem)], [1.0] * rem))
        if d < rem:
            part_tr = [_make_trace(rv, side=same_side) for _ in range(d)] + [
                _make_trace(None, side=same_side) for _ in range(rem - d)
            ]
            part_w = [1.0] * d + [0.0] * (rem - d)
            candidates.append((part_tr, part_w))

    # Avoid unused m warning while documenting score_check consistency
    _ = m
    for suf2_tr, suf2_w in candidates:
        out2 = _outcome_pair(
            replay_path_offline(p_tr + suf2_tr, p_w + suf2_w, parent_policy, cfg_exact, cluster_mode="legacy")
        )
        if out2 != out1:
            return suf1_tr, suf1_w, suf2_tr, suf2_w

    raise AssertionError(
        f"Failed to construct diverging suffix pair for {pname} at k={k}, cps={cps}, tau={tau}, prefix={prefix.masses}"
    )


def exhaustive_suffix_oracle(
    prefix_traces: Sequence[Mapping[str, Any]],
    prefix_weights: Sequence[float],
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    weight_grid: tuple[float, ...] = (0.0, 0.5, 1.0),
    extra_unseen: tuple[str, ...] = ("__U1__", "__U2__"),
) -> dict[str, Any]:
    """Enumerate all legal suffixes over discrete action alphabet and compare to T1/T2 certificate."""
    h = int(parent_policy.horizon)
    k = len(prefix_traces)
    rem = h - k
    prefix = build_prefix_state(
        prefix_traces, prefix_weights, horizon=h, k=k, cluster_mode="legacy"
    )
    seen = [c for c, _ in prefix.masses]
    cands = seen + [u for u in extra_unseen if u not in seen]

    alphabet: list[tuple[str | None, float]] = [(None, 0.0)]
    for cand in cands:
        for w in weight_grid:
            alphabet.append((cand, float(w)))

    outcomes: set[tuple[bool, str | None]] = set()
    p_tr = list(prefix_traces)
    p_w = list(prefix_weights)
    for combo in itertools.product(alphabet, repeat=rem):
        suf_tr = [_make_trace(c) for c, _ in combo]
        suf_w = [w for _, w in combo]
        out = replay_path_offline(
            p_tr + suf_tr,
            p_w + suf_w,
            parent_policy,
            config,
            cluster_mode="legacy",
        )
        outcomes.add(_outcome_pair(out))

    cert = certify_prefix_stopping(prefix, parent_policy, config, exact_tie_aware=True)
    oracle_constant = len(outcomes) == 1
    cert_constant = cert["action"] != "continue"
    matched = oracle_constant == cert_constant and (
        (not cert_constant) or next(iter(outcomes)) == (cert["action"] == "accept", cert["canonical_answer"])
    )
    return {
        "n_suffixes_enumerated": len(alphabet) ** rem,
        "reachable_outcomes": sorted((bool(a), ans or "") for a, ans in outcomes),
        "oracle_constant": oracle_constant,
        "certificate_action": cert["action"],
        "matched": matched,
    }


def has_parent_halted_by_k(
    prefix_traces: Sequence[Mapping[str, Any]],
    prefix_weights: Sequence[float],
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    cluster_mode: str = "legacy",
) -> bool:
    """Return True iff ``parent_policy`` already terminated at some checkpoint ``c <= len(prefix_traces)``."""
    from .policy_engine import decide

    k = len(prefix_traces)
    for cp in parent_policy.checkpoints:
        if cp > k:
            break
        st_cp = build_prefix_state(
            prefix_traces[:cp], prefix_weights[:cp], horizon=parent_policy.horizon, k=cp, cluster_mode=cluster_mode
        )
        if decide(st_cp, parent_policy, config).action != "continue":
            return True
    return False


def evaluate_lossless_certificate_schedule_p0(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    taus: Sequence[float],
    *,
    parent_policy_name: str,
    horizon: int = 8,
    parent_checkpoints: tuple[int, ...] = (2, 4, 6, 8),
    extra_checkpoints: tuple[int, ...] = (3, 5, 7),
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
    base_parent_arm: Mapping[str, Any] | None = None,
    arm_label: str | None = None,
) -> dict[str, Any]:
    """Unified lossless stopping overlay on arbitrary ``parent_checkpoints`` and ``extra_checkpoints``.

    Supports ``Full``, ``P``, ``S``, ``Exact_Stop``, and ``K2_then_Exact_Stop``.
    Enforces ``0`` ``(accepted, canonical_answer, correct)`` mismatches against ``base_parent_arm``
    across all ``(tau, problem)`` cells and non-increasing tokens/cost, and computes per-problem
    union savings.
    """
    from .baselines_p1 import evaluate_policy_grid_p0

    if parent_policy_name not in ALL_CERTIFIABLE_PARENTS:
        raise ValueError(f"Unsupported parent_policy_name={parent_policy_name!r}")

    p_cps = _validate_checkpoints(parent_checkpoints, horizon)
    e_cps = _validate_extra_checkpoints(extra_checkpoints, horizon)
    parent_pol = PolicySpec(
        parent_policy_name,
        p_cps,
        horizon,
        het_tier1_agree=het_tier1_agree,
        shrink_m=shrink_m,
    )
    base_arm = (
        dict(base_parent_arm)
        if base_parent_arm is not None
        else evaluate_policy_grid_p0(
            paths,
            scores_list,
            p_cps,
            horizon,
            taus,
            parent_policy_name,
            het_tier1_agree=het_tier1_agree,
            shrink_m=shrink_m,
            gap_eps=gap_eps,
            denom_eps=denom_eps,
            prune_eps=prune_eps,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            pids=pids,
            refs=refs,
            needs_audit_policy=needs_audit_policy,
            trace_cost_fn=trace_cost_fn,
        )
    )
    extra_pre = precompute_prefix_grid_states(
        paths,
        scores_list,
        e_cps,
        horizon,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
        trace_cost_fn=trace_cost_fn,
    )
    extra_states: list[dict[int, PrefixState]] = extra_pre["states_by_prob"]
    canons_by_prob: list[list[str | None]] = extra_pre["canons_by_prob"]
    grader = _SubmissionGrader(
        paths,
        canons_by_prob,
        pids=pids,
        refs=refs,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
        needs_audit_policy=needs_audit_policy,
    )

    b_acc = np.asarray(base_arm["acc"], dtype=bool)
    b_corr = np.asarray(base_arm["corr"], dtype=bool)
    b_tok = np.asarray(base_arm["tok"], dtype=np.float64)
    b_exit = np.asarray(base_arm["exit_k"], dtype=np.int32)
    b_ans = base_arm["ans"]

    n_tau, n_prob = b_acc.shape
    opt_acc = b_acc.copy()
    opt_corr = b_corr.copy()
    opt_tok = b_tok.copy()
    opt_exit = b_exit.copy()
    opt_ans: list[list[str | None]] = [list(row) for row in b_ans]
    opt_cost = np.asarray(base_arm["cost"], dtype=np.float64).copy() if "cost" in base_arm else None

    opt_accept_mask = np.zeros((n_tau, n_prob), dtype=bool)
    opt_reject_mask = np.zeros((n_tau, n_prob), dtype=bool)
    n_mismatches = 0

    for t_i, tau_val in enumerate(taus):
        cfg = DecisionConfig(
            tau=float(tau_val),
            prune_eps=float(prune_eps),
            gap_eps=float(gap_eps),
            denom_eps=float(denom_eps),
        )
        for p_i in range(n_prob):
            orig_k = int(b_exit[t_i, p_i])
            st_map = extra_states[p_i]
            for k_extra in e_cps:
                if orig_k <= k_extra:
                    break
                st = st_map[k_extra]
                cert = certify_prefix_stopping(st, parent_pol, cfg, exact_tie_aware=exact_tie_aware)
                if cert["action"] == "continue":
                    continue

                new_acc = bool(cert["can_accept"])
                new_ans = cert["canonical_answer"] if new_acc else None
                new_corr = grader.is_correct(p_i, new_ans, k_extra) if new_acc else False
                if (new_acc, new_ans, new_corr) != (bool(b_acc[t_i, p_i]), b_ans[t_i][p_i], bool(b_corr[t_i, p_i])):
                    n_mismatches += 1
                    raise AssertionError(
                        f"Lossless certificate invariance violation ({parent_policy_name}) at "
                        f"k={k_extra}, tau={tau_val}, p_i={p_i}: "
                        f"extra={(new_acc, new_ans, new_corr)} != parent={(bool(b_acc[t_i, p_i]), b_ans[t_i][p_i], bool(b_corr[t_i, p_i]))}"
                    )
                if float(st.cum_tokens) > float(b_tok[t_i, p_i]) + 1e-12:
                    raise AssertionError(
                        f"Lossless certificate increased tokens ({parent_policy_name}) at k={k_extra}, p_i={p_i}"
                    )

                opt_exit[t_i, p_i] = int(k_extra)
                opt_tok[t_i, p_i] = float(st.cum_tokens)
                opt_acc[t_i, p_i] = new_acc
                opt_corr[t_i, p_i] = new_corr
                opt_ans[t_i][p_i] = new_ans
                if opt_cost is not None:
                    opt_cost[t_i, p_i] = float(st.cum_usd)
                if new_acc:
                    opt_accept_mask[t_i, p_i] = True
                else:
                    opt_reject_mask[t_i, p_i] = True
                break

    fired_mask = opt_accept_mask | opt_reject_mask
    problem_union_saved = np.any(opt_exit < b_exit, axis=0)
    problem_union_saved_calls = np.max(b_exit - opt_exit, axis=0)
    return {
        "policy": arm_label or f"{parent_policy_name}_Sched{horizon}",
        "parent_policy": parent_policy_name,
        "parent_checkpoints": list(p_cps),
        "extra_checkpoints": list(e_cps),
        "acc": opt_acc,
        "corr": opt_corr,
        "tok": opt_tok,
        "exit_k": opt_exit,
        "ans": opt_ans,
        **({"cost": opt_cost} if opt_cost is not None else {}),
        "odd_accept_mask": opt_accept_mask,
        "odd_reject_mask": opt_reject_mask,
        "extra_accept_mask": opt_accept_mask,
        "extra_reject_mask": opt_reject_mask,
        "integrity": {
            "arm_threshold_pairs": int(b_acc.size),
            "certified_exits": int(np.sum(fired_mask)),
            "odd_accept_exits": int(np.sum(opt_accept_mask)),
            "odd_reject_exits": int(np.sum(opt_reject_mask)),
            "extra_accept_exits": int(np.sum(opt_accept_mask)),
            "extra_reject_exits": int(np.sum(opt_reject_mask)),
            "saved_calls": int(np.sum(b_exit - opt_exit)),
            "mean_saved_calls_per_pair": round(float(np.mean(b_exit - opt_exit)), 5),
            "mean_saved_tok_per_pair": round(float(np.mean(b_tok - opt_tok)), 2),
            "n_problems": int(n_prob),
            "problem_union_saved_count": int(np.sum(problem_union_saved)),
            "problem_union_saved_frac": round(float(np.mean(problem_union_saved)), 5),
            "mean_max_saved_calls_per_problem": round(float(np.mean(problem_union_saved_calls)), 4),
            "output_mismatches": int(n_mismatches),
        },
    }


def evaluate_lossless_odd_certificate_general_p0(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    taus: Sequence[float],
    *,
    parent_policy_name: str,
    horizon: int = 8,
    even_checkpoints: tuple[int, ...] = (2, 4, 6, 8),
    odd_checkpoints: tuple[int, ...] = (3, 5, 7),
    het_tier1_agree: bool = True,
    shrink_m: float = 1.0,
    gap_eps: float = STABLE_GAP_EPS,
    prune_eps: float = PRUNE_EPS,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    pids: Sequence[str] | None = None,
    refs: Sequence[str | None] | None = None,
    needs_audit_policy: str = "keep_orig",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    base_parent_arm: Mapping[str, Any] | None = None,
    arm_label: str | None = None,
) -> dict[str, Any]:
    """Lossless odd-checkpoint serialized overlay (delegates to ``evaluate_lossless_certificate_schedule_p0``)."""
    return evaluate_lossless_certificate_schedule_p0(
        paths,
        scores_list,
        taus,
        parent_policy_name=parent_policy_name,
        horizon=horizon,
        parent_checkpoints=even_checkpoints,
        extra_checkpoints=odd_checkpoints,
        het_tier1_agree=het_tier1_agree,
        shrink_m=shrink_m,
        gap_eps=gap_eps,
        prune_eps=prune_eps,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
        pids=pids,
        refs=refs,
        needs_audit_policy=needs_audit_policy,
        trace_cost_fn=trace_cost_fn,
        base_parent_arm=base_parent_arm,
        arm_label=arm_label or f"{parent_policy_name}_Odd{horizon}",
    )


def _min_reject_depth(horizon: int, shrink_m: float, tau: float, *, prune_eps: float = 0.0) -> int | None:
    """Exact minimum depth ``k in 1..horizon-1`` where ``(horizon - k)/(horizon + shrink_m) < tau - prune_eps``."""
    h = int(horizon)
    thresh = float(tau) - float(prune_eps)
    if thresh <= 0.0:
        return None
    h_denom = float(h) + float(shrink_m)
    k_cand = max(1, math.floor(float(h) - thresh * h_denom) + 1)
    while k_cand > 1 and (float(h - (k_cand - 1)) / h_denom) < thresh:
        k_cand -= 1
    while k_cand <= h and (float(h - k_cand) / h_denom) >= thresh:
        k_cand += 1
    return k_cand if k_cand < h else None


def _optimistic_depth_can_accept(
    k: int,
    parent_pol: PolicySpec,
    config: DecisionConfig,
    *,
    exact_tie_aware: bool,
) -> tuple[bool, bool]:
    """Return ``(can_accept_at_k, via_phi_term_only)`` for maximally-optimistic prefix ``[('A', 1.0)] * k``."""
    tr = [_make_trace("A") for _ in range(k)]
    ws = [1.0] * k
    st = build_prefix_state(tr, ws, horizon=parent_pol.horizon, k=k, cluster_mode="legacy")
    cert = certify_prefix_stopping(st, parent_pol, config, exact_tie_aware=exact_tie_aware)
    can_acc = bool(cert["can_accept"])
    via_term = bool(cert["accept_branch"] in ("terminal", "both"))
    return can_acc, via_term


def compute_lossless_saving_bounds(
    parent_exit_k: Sequence[int] | np.ndarray,
    parent_checkpoints: Sequence[int],
    horizon: int,
    tau: float,
    shrink_m: float = 1.0,
    *,
    policy_name: str,
    extra_checkpoints: Sequence[int] | None = None,
    het_tier1_agree: bool = True,
    exact_tie_aware: bool = False,
    prune_eps: float = PRUNE_EPS,
    gap_eps: float = STABLE_GAP_EPS,
    denom_eps: float = 0.0,
    realized_exit_k: Sequence[int] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Theorem T4 locality, closed-form bounds, and schedule-level upper bounds on lossless savings."""
    if policy_name not in ALL_CERTIFIABLE_PARENTS:
        raise ValueError(f"Unsupported policy_name={policy_name!r}")
    h = _require_strict_int(horizon, "horizon", min_value=1)
    m = _require_finite_real(shrink_m, "shrink_m")
    if m < 0.0:
        raise ValueError(f"shrink_m must be >= 0.0, got {m}")
    tau_val = _require_finite_real(tau, "tau")
    if tau_val < 0.0:
        raise ValueError(f"tau must be >= 0.0, got {tau_val}")

    cps = _validate_checkpoints(parent_checkpoints, h)
    if extra_checkpoints is None:
        cp_set = set(cps)
        extras = tuple(k for k in range(1, h) if k not in cp_set)
    else:
        extras = _validate_extra_checkpoints(extra_checkpoints, h)

    p_exit = np.asarray(parent_exit_k, dtype=np.int64)
    if p_exit.ndim != 1 or p_exit.size == 0:
        raise ValueError(f"parent_exit_k must be a non-empty 1D sequence, got shape {p_exit.shape}")
    cp_set = set(cps)
    invalid_exits = sorted({int(x) for x in p_exit.tolist()} - cp_set)
    if invalid_exits:
        raise ValueError(f"parent_exit_k contains exits not in parent_checkpoints {cps}: {invalid_exits}")

    parent_pol = PolicySpec(policy_name, cps, h, het_tier1_agree=het_tier1_agree, shrink_m=m)
    pe = 0.0 if exact_tie_aware else float(prune_eps)
    ge = 0.0 if exact_tie_aware else float(gap_eps)
    de = 0.0 if exact_tie_aware else float(denom_eps)
    cfg = DecisionConfig(tau=tau_val, prune_eps=pe, gap_eps=ge, denom_eps=de)

    h_denom = float(h) + m
    k_tau_ceil = math.ceil(tau_val * h_denom)
    while k_tau_ceil > 0 and ((float(k_tau_ceil) - 1.0) / h_denom) >= tau_val:
        k_tau_ceil -= 1
    while (float(k_tau_ceil) / h_denom) < tau_val:
        k_tau_ceil += 1
    k_min_acc_exact_full = max(math.ceil(float(h) / 2.0), k_tau_ceil)
    k_min_rej = _min_reject_depth(h, m, tau_val, prune_eps=pe)

    acc_info_by_k = {
        k: _optimistic_depth_can_accept(k, parent_pol, cfg, exact_tie_aware=exact_tie_aware)
        for k in extras
    }
    rej_ok_by_k = {k: (k_min_rej is not None and k >= k_min_rej) for k in extras}
    attainable_acc_ks = [k for k in extras if acc_info_by_k[k][0]]
    k_min_acc_policy = min(attainable_acc_ks) if attainable_acc_ks else None

    parent_has_accept_prune_at_cps = policy_name in ("Exact_Stop", "K2_then_Exact_Stop", "P") or (
        policy_name == "S" and (h - 1) not in cp_set
    )

    interval_exit_probs: dict[int, float] = {}
    interval_saving_caps: dict[int, int] = {}
    interval_acc_caps: dict[int, int] = {}
    interval_rej_caps: dict[int, int] = {}

    for j, c_j in enumerate(cps):
        c_prev = 0 if j == 0 else cps[j - 1]
        prob_j = float(np.mean(p_exit == c_j))
        interval_exit_probs[int(c_j)] = prob_j

        if policy_name == "Full":
            cand_acc = [k for k in extras if k < c_j and acc_info_by_k[k][0]]
            cand_rej = [k for k in extras if k < c_j and rej_ok_by_k[k]]
        elif policy_name == "S" and c_j == h and (h - 1) in cp_set:
            cand_acc = [
                k for k in extras
                if k < c_j and ((c_prev < k < c_j and acc_info_by_k[k][0]) or acc_info_by_k[k][1])
            ]
            cand_rej = [k for k in extras if c_prev < k < c_j and rej_ok_by_k[k]]
        else:
            cand_acc = [k for k in extras if c_prev < k < c_j and acc_info_by_k[k][0]]
            cand_rej = [k for k in extras if c_prev < k < c_j and rej_ok_by_k[k]]

        u_acc = max((c_j - k for k in cand_acc), default=0)
        u_rej = max((c_j - k for k in cand_rej), default=0)
        interval_acc_caps[int(c_j)] = int(u_acc)
        interval_rej_caps[int(c_j)] = int(u_rej)
        interval_saving_caps[int(c_j)] = int(max(u_acc, u_rej))

    upper_bound = sum(interval_exit_probs[int(c_j)] * interval_saving_caps[int(c_j)] for c_j in cps)

    cross_interval_violations: int | None = None
    bound_violations: int | None = None
    realized_saved_calls: float | None = None
    realized_total_saved_calls: int | None = None
    bound_utilization: float | None = None

    if realized_exit_k is not None:
        r_exit = np.asarray(realized_exit_k, dtype=np.int64)
        if r_exit.shape != p_exit.shape:
            raise ValueError(f"realized_exit_k shape {r_exit.shape} != parent_exit_k shape {p_exit.shape}")
        prev_by_cp = {cps[j]: (0 if j == 0 else cps[j - 1]) for j in range(len(cps))}
        cross_v = 0
        bound_v = 0
        for kp, kr in zip(p_exit.tolist(), r_exit.tolist(), strict=True):
            c_prev = prev_by_cp[int(kp)]
            if parent_has_accept_prune_at_cps and (kr <= c_prev or kr > kp):
                cross_v += 1
            saved_i = int(kp - kr)
            if saved_i < 0 or saved_i > interval_saving_caps[int(kp)]:
                bound_v += 1
        cross_interval_violations = int(cross_v)
        bound_violations = int(bound_v)
        realized_saved_calls = float(np.mean(p_exit - r_exit))
        realized_total_saved_calls = int(np.sum(p_exit - r_exit))
        bound_utilization = float(realized_saved_calls / upper_bound) if upper_bound > 0.0 else 0.0

    return {
        "policy": policy_name,
        "horizon": h,
        "tau": tau_val,
        "shrink_m": m,
        "parent_checkpoints": list(cps),
        "extra_checkpoints": list(extras),
        "interval_locality_holds_strictly": parent_has_accept_prune_at_cps,
        "k_min_acc_exact_full": int(k_min_acc_exact_full),
        "k_min_acc_policy": int(k_min_acc_policy) if k_min_acc_policy is not None else None,
        "k_min_rej": int(k_min_rej) if k_min_rej is not None else None,
        "interval_exit_probs": interval_exit_probs,
        "interval_saving_caps": interval_saving_caps,
        "interval_acc_caps": interval_acc_caps,
        "interval_rej_caps": interval_rej_caps,
        "theoretical_upper_bound": float(upper_bound),
        "realized_saved_calls": realized_saved_calls,
        "realized_total_saved_calls": realized_total_saved_calls,
        "bound_utilization": bound_utilization,
        "cross_interval_violations": cross_interval_violations,
        "bound_violations": bound_violations,
    }


def _realize_two_cand_prefix(k: int, w1: float, w2: float) -> tuple[list[dict[str, Any]], list[float]]:
    """Construct concrete length-``k`` trace sequence realizing ``{'A': w1, 'B': w2}``."""
    assert_prefix_masses_realizable(k, {"A": w1, "B": w2})
    tr: list[dict[str, Any]] = []
    ws: list[float] = []
    for cand, mass in (("A", float(w1)), ("B", float(w2))):
        if mass <= 1e-12:
            continue
        n_slots = math.ceil(mass - 1e-12)
        for _ in range(n_slots - 1):
            tr.append(_make_trace(cand))
            ws.append(1.0)
        rem_w = max(0.0, min(1.0, round(mass - float(n_slots - 1), 12)))
        tr.append(_make_trace(cand))
        ws.append(rem_w)
    while len(tr) < k:
        tr.append(_make_trace(None))
        ws.append(0.0)
    return tr, ws


def verify_p1_t1_t2_t3_p2_suite(
    *,
    n_random_trials: int = 2000,
    seed: int = 20261215,
    include_extended_audits: bool = True,
) -> dict[str, Any]:
    """Run executable theorem verification and minimal counterexamples for P1, T1, T2, T3, T4, and P2."""
    # ------------------------------------------------------------------
    # P1: 1-step winner + support invariance on realizable prefixes & 2-step reversal witness
    # ------------------------------------------------------------------
    p1_checked = 0
    p1_mismatches = 0
    p1_unrealizable_skipped = 0
    for w1 in (1.5, 2.0, 2.8, 3.2):
        for w2 in (0.0, 0.4, 0.9):
            if w1 - w2 <= 1.0 + 1e-12:
                continue
            for k, m, tau in ((2, 1.0, 0.40), (4, 1.0, 0.40), (4, 1.0, 0.50)):
                if math.ceil(w1 - 1e-12) + math.ceil(w2 - 1e-12) > k:
                    p1_unrealizable_skipped += 1
                    continue
                if w1 / float(k + 1 + m) < tau:
                    continue
                assert_prefix_masses_realizable(k, {"A": float(w1), "B": float(w2)})
                base_tr, base_ws = _realize_two_cand_prefix(k, float(w1), float(w2))
                for next_c, next_w in (("A", 1.0), ("B", 1.0), ("__U__", 1.0), (None, 0.0)):
                    w_a = w1 + (next_w if next_c == "A" else 0.0)
                    w_b = w2 + (next_w if next_c == "B" else 0.0)
                    w_u = next_w if next_c == "__U__" else 0.0
                    st_next = build_prefix_state(
                        [*base_tr, _make_trace(next_c)],
                        [*base_ws, float(next_w)],
                        horizon=max(8, k + 1),
                        k=k + 1,
                        cluster_mode="legacy",
                    )
                    p1_checked += 1
                    ok_analytic = (w_a > max(w_b, w_u)) and ((w_a / float(k + 1 + m)) >= tau - 1e-12)
                    ok_state = (st_next.leader == "A") and ((float(st_next.w1) / float(k + 1 + m)) >= tau - 1e-12)
                    if not (ok_analytic and ok_state):
                        p1_mismatches += 1
    if p1_mismatches > 0:
        raise AssertionError(f"P1 invariance failed on {p1_mismatches} grid cases")

    # Realizable P1 witness: [("A", 0.9), ("B", 1.0), ("A", 0.9), ("A", 0.8)]
    # k=4: w_A=2.6, w_B=1.0, gap=1.6 > 1.0; after appending ("B", 1.0) at k=5: w_A=2.6, w_B=2.0, gap=0.6 <= 1.0
    p1_seq_k4 = [("A", 0.9), ("B", 1.0), ("A", 0.9), ("A", 0.8)]
    assert_prefix_masses_realizable(4, {"A": 2.6, "B": 1.0})
    tr_k4 = [_make_trace(c) for c, _ in p1_seq_k4]
    ws_k4 = [float(w) for _, w in p1_seq_k4]
    st_k4 = build_prefix_state(tr_k4, ws_k4, horizon=8, k=4, cluster_mode="legacy")
    st_k5 = build_prefix_state([*tr_k4, _make_trace("B")], [*ws_k4, 1.0], horizon=8, k=5, cluster_mode="legacy")
    pol_s_p1 = PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=False, shrink_m=1.0)
    dec_k5_040 = decide(st_k5, pol_s_p1, DecisionConfig(tau=0.40))
    dec_k5_035 = decide(st_k5, pol_s_p1, DecisionConfig(tau=0.35))
    if not (
        st_k4.leader == "A"
        and abs(st_k4.w1 - 2.6) < 1e-9
        and abs(st_k4.w2 - 1.0) < 1e-9
        and st_k5.leader == "A"
        and abs(st_k5.w1 - 2.6) < 1e-9
        and abs(st_k5.w2 - 2.0) < 1e-9
        and dec_k5_040.action == "continue"
        and dec_k5_035.action == "continue"
    ):
        raise AssertionError("Realizable P1 witness verification failed on PrefixState/decide")

    p1_s_non_refire = {
        "k": 4,
        "horizon": 8,
        "m": 1.0,
        "tau": 0.40,
        "prefix": list(p1_seq_k4),
        "prefix_masses": {"A": 2.6, "B": 1.0},
        "gap_at_k4": round(st_k4.w1 - st_k4.w2, 6),
        "support_k4_plus1": st_k4.w1 / 6.0,
        "trace_k5": ("B", 1.0),
        "masses_after_k5": {"A": round(st_k5.w1, 6), "B": round(st_k5.w2, 6)},
        "gap_at_k5": round(st_k5.w1 - st_k5.w2, 6),
        "support_k5": st_k5.w1 / 6.0,
        "support_k5_plus1": st_k5.w1 / 7.0,
        "winner_preserved": st_k5.leader == "A",
        "support_k5_ge_tau": (st_k5.w1 / 6.0) >= 0.40,
        "s_denom_k5_plus1_ge_tau": (st_k5.w1 / 7.0) >= 0.40,
        "s_gap_still_gt_1": (st_k5.w1 - st_k5.w2) > 1.0,
        "s_decision_at_k5": dec_k5_040.action,
    }
    p1_s_k5_fail_gap_only = {
        "k": 4,
        "horizon": 8,
        "m": 1.0,
        "tau": 0.35,
        "prefix": list(p1_seq_k4),
        "prefix_masses": {"A": 2.6, "B": 1.0},
        "gap_at_k4": round(st_k4.w1 - st_k4.w2, 6),
        "support_k4_plus1": st_k4.w1 / 6.0,
        "trace_k5": ("B", 1.0),
        "masses_after_k5": {"A": round(st_k5.w1, 6), "B": round(st_k5.w2, 6)},
        "gap_at_k5": round(st_k5.w1 - st_k5.w2, 6),
        "support_k5": st_k5.w1 / 6.0,
        "support_k5_plus1": st_k5.w1 / 7.0,
        "winner_preserved": st_k5.leader == "A",
        "support_k5_ge_tau": (st_k5.w1 / 6.0) >= 0.35,
        "support_still_ge_tau": (st_k5.w1 / 7.0) >= 0.35,
        "s_gap_at_k5_gt_1": (st_k5.w1 - st_k5.w2) > 1.0,
        "s_decision_at_k5": dec_k5_035.action,
    }
    assert_prefix_masses_realizable(2, {"A": 1.8})
    p1_two_step_flip = {
        "k": 2,
        "m": 1.0,
        "tau": 0.45,
        "prefix": [("A", 0.9), ("A", 0.9)],
        "w1_k2": 1.8,
        "p1_holds_at_k2": True,
        "adversary_two_steps": [("B", 1.0), ("B", 1.0)],
        "final_masses": {"A": 1.8, "B": 2.0},
        "winner_flipped_to": "B",
    }

    # ------------------------------------------------------------------
    # T1 & T2: Exhaustive enumeration + sparse-schedule & random regression
    # ------------------------------------------------------------------
    exhaustive_configs = [
        ("Full_H2_k1_cont", [("A", 0.5)], PolicySpec("Full", (2,), 2), 0.30, (0.0, 0.5, 1.0), ("__U1__",)),
        ("Full_H2_k1_acc", [("A", 1.0)], PolicySpec("Full", (2,), 2), 0.30, (0.0, 0.5, 1.0), ("__U1__",)),
        ("Full_H2_k1_rej", [(None, 0.0)], PolicySpec("Full", (2,), 2), 0.40, (0.0, 0.5, 1.0), ("__U1__",)),
        ("Exact_H4_k2_cont_tie", [("B", 0.0), ("A", 1.0)], PolicySpec("Exact_Stop", (2, 4), 4), 0.25, (0.0, 0.5, 1.0), ("__U1__",)),
        ("Exact_H4_k3_rej", [("A", 1.0), ("B", 0.0), (None, 0.0)], PolicySpec("Exact_Stop", (2, 4), 4), 0.45, (0.0, 0.5, 1.0), ("__U1__",)),
        ("K2Exact_H4_k1_hetFalse_acc", [("A", 1.0)], PolicySpec("K2_then_Exact_Stop", (2, 4), 4, het_tier1_agree=False), 0.30, (0.0, 1.0), ("__U1__",)),
        ("K2Exact_H4_k1_hetTrue_cont", [("A", 1.0)], PolicySpec("K2_then_Exact_Stop", (2, 4), 4, het_tier1_agree=True), 0.30, (0.0, 1.0), ("__U1__",)),
        ("K2Exact_H4_k2_cont", [("A", 0.4), ("B", 0.8)], PolicySpec("K2_then_Exact_Stop", (2, 4), 4), 0.35, (0.0, 0.5, 1.0), ("__U1__",)),
        ("P_H4_k3_acc_1step", [("A", 0.4), ("B", 0.0), ("A", 1.0)], PolicySpec("P", (2, 4), 4, het_tier1_agree=False), 0.25, (0.0, 0.5, 1.0), ("__U1__",)),
        ("P_H4_k3_cont_tie", [("B", 0.0), ("A", 0.5), ("B", 0.0)], PolicySpec("P", (2, 4), 4, het_tier1_agree=False), 0.25, (0.0, 0.5, 1.0), ("__U1__",)),
        ("P_H4_k3_cont_flip", [("B", 0.2), ("A", 0.9), ("B", 0.0)], PolicySpec("P", (2, 4), 4, het_tier1_agree=False), 0.35, (0.0, 0.5, 1.0), ("__U1__",)),
        ("P_H4_k3_rej", [("A", 0.5), ("B", 0.2), (None, 0.0)], PolicySpec("P", (2, 4), 4, het_tier1_agree=False), 0.40, (0.0, 0.5, 1.0), ("__U1__",)),
        ("S_H6_k3_acc_nonterm", [("A", 1.0), ("A", 1.0), ("A", 0.2)], PolicySpec("S", (2, 4, 6), 6, het_tier1_agree=True), 0.35, (0.0, 1.0), ("__U1__",)),
        ("S_H6_k3_cont_gap2", [("A", 1.0), ("B", 0.0), ("A", 1.0)], PolicySpec("S", (2, 4, 6), 6, het_tier1_agree=False), 0.35, (0.0, 1.0), ("__U1__",)),
        ("S_H6_k5_acc_term", [("A", 0.9), ("B", 0.9), ("A", 1.0), ("B", 0.0), ("A", 0.2)], PolicySpec("S", (2, 4, 6), 6, het_tier1_agree=False), 0.30, (0.0, 0.5, 1.0), ("__U1__",)),
        ("S_H6_k5_cont_earlier", [("B", 0.5), ("A", 1.0), (None, 0.0), ("B", 0.5), ("A", 1.0)], PolicySpec("S", (2, 4, 6), 6, het_tier1_agree=False), 0.25, (0.0, 0.5, 1.0), ("__U1__",)),
        # Sparse schedules: (2, 4, 8), (2, 6, 8), (2, 4, 5), (1, 4, 6), (3, 6)
        ("S_Sparse_248_k5_cont_counterexample", [("A", 1.0), ("B", 1.0), ("A", 1.0), ("A", 0.65), ("A", 1.0)], PolicySpec("S", (2, 4, 8), 8, het_tier1_agree=True), 0.45, (0.0, 1.0), ("__U1__",)),
        ("S_Sparse_248_k6_acc_term", [("A", 1.0), ("B", 1.0), ("A", 1.0), ("B", 1.0), ("A", 1.0), ("A", 1.0)], PolicySpec("S", (2, 4, 8), 8, het_tier1_agree=True), 0.40, (0.0, 1.0), ("__U1__",)),
        ("S_Sparse_248_k5_rej", [("A", 1.0), ("B", 1.0), ("A", 1.0), ("B", 1.0), (None, 0.0)], PolicySpec("S", (2, 4, 8), 8, het_tier1_agree=True), 0.60, (0.0, 1.0), ("__U1__",)),
        ("P_Sparse_268_k5_acc", [("A", 1.0), ("B", 0.0), ("A", 1.0), ("B", 0.5), ("A", 0.5)], PolicySpec("P", (2, 6, 8), 8, het_tier1_agree=True), 0.35, (0.0, 1.0), ("__U1__",)),
        ("S_Sparse_245_k3_phi_term_only", [("A", 1.0), ("B", 0.0), ("A", 1.0)], PolicySpec("S", (2, 4, 5), 5, het_tier1_agree=True), 0.30, (0.0, 0.5, 1.0), ("__U1__",)),
        ("S_Sparse_245_k3_cont_earlier", [("B", 0.0), ("A", 1.0), ("A", 1.0)], PolicySpec("S", (2, 4, 5), 5, het_tier1_agree=True), 0.30, (0.0, 0.5, 1.0), ("__U1__",)),
        ("P_Sparse_146_k3_acc", [("A", 0.0), ("A", 1.0), ("A", 1.0)], PolicySpec("P", (1, 4, 6), 6, het_tier1_agree=False), 0.35, (0.0, 1.0), ("__U1__",)),
        ("S_Sparse_36_k4_cont", [("A", 1.0), ("B", 0.5), ("A", 0.5), ("A", 0.5)], PolicySpec("S", (3, 6), 6, het_tier1_agree=False), 0.25, (0.0, 0.5, 1.0), ("__U1__",)),
    ]
    n_exhaustive_cases = 0
    n_exhaustive_suffixes = 0
    n_exhaustive_mismatches = 0
    for lbl, items_seq, pol, tau, wg, eu in exhaustive_configs:
        tr = [_make_trace(c) for c, _ in items_seq]
        ws = [float(w) for _, w in items_seq]
        cfg = DecisionConfig(tau=float(tau), prune_eps=0.0, gap_eps=0.0)
        if has_parent_halted_by_k(tr, ws, pol, cfg, cluster_mode="legacy"):
            raise AssertionError(f"Exhaustive config {lbl} must be non-halted prior to prefix")
        rep = exhaustive_suffix_oracle(tr, ws, pol, cfg, weight_grid=wg, extra_unseen=eu)
        n_exhaustive_cases += 1
        n_exhaustive_suffixes += int(rep["n_suffixes_enumerated"])
        if not rep["matched"]:
            n_exhaustive_mismatches += 1

    # Adversarial + random H=2/4/5/6/8 (even + sparse schedules) regression
    rng = random.Random(seed)
    n_boundary_checked = 0
    n_t2_witness_checked = 0
    n_soundness_mismatches = 0
    n_unreachable_skipped = 0

    def _check_prefix_both_modes(tr: list[dict[str, Any]], ws: list[float], pol: PolicySpec, tau: float) -> None:
        nonlocal n_boundary_checked, n_t2_witness_checked, n_soundness_mismatches, n_unreachable_skipped
        k = len(tr)
        cfg_exact = DecisionConfig(tau=float(tau), prune_eps=0.0, gap_eps=0.0)
        if has_parent_halted_by_k(tr, ws, pol, cfg_exact, cluster_mode="legacy"):
            n_unreachable_skipped += 1
            return
        st = build_prefix_state(tr, ws, horizon=pol.horizon, k=k, cluster_mode="legacy")
        cert = certify_prefix_stopping(st, pol, cfg_exact, exact_tie_aware=True)
        n_boundary_checked += 1
        if cert["action"] != "continue":
            expected = (cert["action"] == "accept", cert["canonical_answer"])
            for test_cand, w_opt in (("A", 1.0), ("B", 1.0), ("__UNSEEN_X__", 1.0), (None, 0.0)):
                rem = pol.horizon - k
                for side_tag in ("A", "B") if k <= 2 else ("A",):
                    suf_tr = [_make_trace(test_cand, side=side_tag) for _ in range(rem)]
                    suf_w = [float(w_opt) if test_cand is not None else 0.0 for _ in range(rem)]
                    out = replay_path_offline(tr + suf_tr, ws + suf_w, pol, cfg_exact, cluster_mode="legacy")
                    if _outcome_pair(out) != expected:
                        n_soundness_mismatches += 1
        else:
            pair = find_diverging_suffix_pair(tr, ws, pol, cfg_exact)
            n_t2_witness_checked += 1
            if pair is None:
                n_soundness_mismatches += 1
            else:
                s1_t, s1_w, s2_t, s2_w = pair
                o1 = _outcome_pair(replay_path_offline(tr + s1_t, ws + s1_w, pol, cfg_exact, cluster_mode="legacy"))
                o2 = _outcome_pair(replay_path_offline(tr + s2_t, ws + s2_w, pol, cfg_exact, cluster_mode="legacy"))
                if o1 == o2:
                    n_soundness_mismatches += 1

    boundary_prefixes = [
        # User near-tie H=5 counterexample across Full / Exact_Stop / K2_then_Exact_Stop / P / S
        ([("B", 0.4999999999), ("A", 1.0), ("A", 0.5), ("C", 0.5000000001)], PolicySpec("Full", (5,), 5, het_tier1_agree=False), 4, 0.20),
        ([("B", 0.4999999999), ("A", 1.0), ("A", 0.5), ("C", 0.5000000001)], PolicySpec("Exact_Stop", (5,), 5, het_tier1_agree=False), 4, 0.20),
        ([("B", 0.4999999999), ("A", 1.0), ("A", 0.5), ("C", 0.5000000001)], PolicySpec("K2_then_Exact_Stop", (5,), 5, het_tier1_agree=False), 4, 0.20),
        ([("B", 0.4999999999), ("A", 1.0), ("A", 0.5), ("C", 0.5000000001)], PolicySpec("P", (5,), 5, het_tier1_agree=False), 4, 0.20),
        ([("B", 0.4999999999), ("A", 1.0), ("A", 0.5), ("C", 0.5000000001)], PolicySpec("S", (5,), 5, het_tier1_agree=False), 4, 0.20),
        # Earlier tie exact boundary vs later tie exact boundary
        ([("B", 1.0), ("A", 1.0), ("A", 1.0), ("A", 0.0)], PolicySpec("P", (2, 4), 4, het_tier1_agree=False), 3, 0.25),
        ([("A", 1.0), ("B", 1.0), ("A", 1.0), ("B", 0.0)], PolicySpec("P", (2, 4), 4, het_tier1_agree=False), 3, 0.40),
        ([("A", 1.0), ("B", 0.0), ("A", 1.0), ("A", 1.0), ("A", 0.0)], PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=False), 5, 0.375),
        ([("A", 1.0), ("B", 1.0), ("A", 1.0), ("A", 1.0), ("B", 0.0)], PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=False), 5, 0.25),
        ([("A", 0.0), ("B", 0.0)], PolicySpec("Full", (2, 4), 4), 2, 0.0),
        ([(None, 0.0), (None, 0.0), ("A", 1.0)], PolicySpec("S", (2, 4, 6), 6, het_tier1_agree=False), 3, 0.20),
        # Sparse 2->4->8 counterexample at k=5 and phi_term-only 2->4->5 edge case
        ([("A", 1.0), ("B", 1.0), ("A", 1.0), ("A", 0.65), ("A", 1.0)], PolicySpec("S", (2, 4, 8), 8, het_tier1_agree=True), 5, 0.45),
        ([("A", 1.0), ("B", 0.0), ("A", 1.0)], PolicySpec("S", (2, 4, 5), 5, het_tier1_agree=True), 3, 0.30),
        ([("B", 0.0), ("A", 1.0), ("A", 1.0)], PolicySpec("S", (2, 4, 5), 5, het_tier1_agree=True), 3, 0.30),
        ([("A", 1.0)], PolicySpec("K2_then_Exact_Stop", (2, 4, 8), 8, het_tier1_agree=False), 1, 0.30),
        ([("A", 1.0)], PolicySpec("K2_then_Exact_Stop", (2, 4, 8), 8, het_tier1_agree=True), 1, 0.30),
        ([("B", 0.75)], PolicySpec("P", (2, 4, 6, 8), 8, het_tier1_agree=True), 1, 0.123),
    ]
    for raw_seq, pol, k, tau in boundary_prefixes:
        tr = [_make_trace(c) for c, _ in raw_seq[:k]]
        ws = [float(w) for _, w in raw_seq[:k]]
        _check_prefix_both_modes(tr, ws, pol, tau)

    schedule_pool: tuple[tuple[int, tuple[int, ...]], ...] = (
        (2, (2,)),
        (4, (2, 4)),
        (5, (2, 4, 5)),
        (6, (2, 4, 6)),
        (6, (1, 4, 6)),
        (6, (3, 6)),
        (8, (2, 4, 6, 8)),
        (8, (2, 4, 8)),
        (8, (2, 6, 8)),
    )
    for _ in range(n_random_trials):
        h, cps = rng.choice(schedule_pool)
        pname = "Full" if h == 2 else rng.choice(("Full", "Exact_Stop", "K2_then_Exact_Stop", "P", "S"))
        k = rng.randint(1, h - 1)
        het_flag = rng.choice((False, True))
        pol = PolicySpec(pname, cps, h, het_tier1_agree=het_flag, shrink_m=1.0)
        tr = []
        ws = []
        for _step in range(k):
            kind = rng.random()
            side_tag = rng.choice(("A", "B"))
            if kind < 0.15:
                tr.append(_make_trace(None, side=side_tag))
                ws.append(0.0)
            elif kind < 0.25:
                tr.append(_make_trace(rng.choice(("A", "B", "C")), side=side_tag))
                ws.append(0.0)
            else:
                tr.append(_make_trace(rng.choice(("A", "B", "C", "D")), side=side_tag))
                ws.append(round(rng.choice((0.0, 0.25, 0.5, 0.75, 1.0)), 4))
        tau = round(rng.uniform(0.0, 0.85), 4)
        _check_prefix_both_modes(tr, ws, pol, tau)

    # ------------------------------------------------------------------
    # T3: Feasible region inclusion & cost-overhead condition
    # ------------------------------------------------------------------
    acc_p = np.array([[True, True, True, True] * 25, [True, True, False, False] * 25], dtype=bool)
    corr_p = np.array([[True, False, True, True] * 25, [True, True, False, False] * 25], dtype=bool)
    tok_p = np.array([[8000.0] * 100, [6000.0] * 100], dtype=np.float64)
    tok_opt = np.array([[6200.0] * 100, [5200.0] * 100], dtype=np.float64)
    tok_overhead = tok_opt + 3000.0  # overhead exceeding lossless savings -> breaks inclusion
    lut = np.array([clopper_pearson_upper(0, max(1, n), LTT_DELTA / 2.0) <= 0.25 for n in range(101)], dtype=bool)
    _ = lut
    cal_idx = np.arange(50)
    ev_idx = np.arange(50, 100)
    res_p = calibrate_ltt_arm_p0(acc_p[:, cal_idx], corr_p[:, cal_idx], tok_p[:, cal_idx], acc_p[:, ev_idx], corr_p[:, ev_idx], tok_p[:, ev_idx], (0.30,), n_hypotheses=2, delta=0.10, budget_cap=6500.0)
    res_opt = calibrate_ltt_arm_p0(acc_p[:, cal_idx], corr_p[:, cal_idx], tok_opt[:, cal_idx], acc_p[:, ev_idx], corr_p[:, ev_idx], tok_opt[:, ev_idx], (0.30,), n_hypotheses=2, delta=0.10, budget_cap=6500.0)
    res_over = calibrate_ltt_arm_p0(acc_p[:, cal_idx], corr_p[:, cal_idx], tok_overhead[:, cal_idx], acc_p[:, ev_idx], corr_p[:, ev_idx], tok_overhead[:, ev_idx], (0.30,), n_hypotheses=2, delta=0.10, budget_cap=6500.0)
    t3_verified = bool(
        res_p[0.30]["certified"]
        and res_opt[0.30]["certified"]
        and float(res_opt[0.30]["correct_per_100"]) >= float(res_p[0.30]["correct_per_100"])
        and float(res_opt[0.30]["mean_tok"]) <= float(res_p[0.30]["mean_tok"])
        and (not res_over[0.30]["certified"])
    )
    if not t3_verified:
        raise AssertionError("T3 feasible inclusion verification failed")

    # ------------------------------------------------------------------
    # T4: Locality & saving upper bounds (synthetic verification on sparse (2, 4, 8))
    # ------------------------------------------------------------------
    t4_bounds = compute_lossless_saving_bounds(
        np.array([2, 4, 8, 8], dtype=np.int64),
        (2, 4, 8),
        8,
        0.40,
        1.0,
        policy_name="S",
        extra_checkpoints=(3, 5, 6, 7),
        realized_exit_k=np.array([2, 3, 5, 8], dtype=np.int64),
    )
    t4_verified = bool(
        t4_bounds["k_min_acc_exact_full"] == 4
        and t4_bounds["k_min_rej"] == 5
        and t4_bounds["cross_interval_violations"] == 0
        and t4_bounds["bound_violations"] == 0
        and t4_bounds["interval_saving_caps"][8] == 3
    )
    if not t4_verified:
        raise AssertionError(f"T4 saving bounds self-check failed: {t4_bounds}")

    # ------------------------------------------------------------------
    # P2: Distinct expansion notions & counterexamples
    # ------------------------------------------------------------------
    p2a = {
        "parent_eval_c100": float(res_p[0.30]["correct_per_100"]),
        "parent_eval_tok": float(res_p[0.30]["mean_tok"]),
        "opt_eval_c100": 100.0 * float(np.mean(acc_p[1, ev_idx] & corr_p[1, ev_idx])),
        "opt_eval_tok": 5200.0,
    }
    acc_b = np.array([[True] * 80 + [False] * 20] * 2, dtype=bool)
    acc_b[1, 80:92] = True
    acc_full = np.hstack([acc_b, np.array([[True] * 86 + [False] * 14, [True] * 90 + [False] * 10], dtype=bool)])
    corr_cal = np.array([[True] * 72 + [False] * 28, [True] * 82 + [False] * 18], dtype=bool)
    corr_ev = np.array([[True] * 76 + [False] * 24, [True] * 70 + [False] * 30], dtype=bool)
    corr_full = np.hstack([corr_cal, corr_ev])
    tok_b_parent = np.vstack([np.full(200, 6400.0), np.concatenate([np.full(100, 7200.0), np.full(100, 7100.0)])])
    tok_b_opt = np.vstack([np.full(200, 6400.0), np.concatenate([np.full(100, 5900.0), np.full(100, 7100.0)])])
    ci_b = np.arange(100)
    ei_b = np.arange(100, 200)
    p2b_parent = calibrate_ltt_arm_p0(acc_full[:, ci_b], corr_full[:, ci_b], tok_b_parent[:, ci_b], acc_full[:, ei_b], corr_full[:, ei_b], tok_b_parent[:, ei_b], (0.25,), n_hypotheses=2, delta=0.10, budget_cap=6500.0)[0.25]
    p2b_opt = calibrate_ltt_arm_p0(acc_full[:, ci_b], corr_full[:, ci_b], tok_b_opt[:, ci_b], acc_full[:, ei_b], corr_full[:, ei_b], tok_b_opt[:, ei_b], (0.25,), n_hypotheses=2, delta=0.10, budget_cap=6500.0)[0.25]
    p2b_counterexample_verified = bool(
        p2b_parent["certified"]
        and p2b_opt["certified"]
        and p2b_opt["correct_per_100"] < p2b_parent["correct_per_100"]
        and p2b_opt["mean_tok"] > p2b_parent["mean_tok"]
    )
    if not p2b_counterexample_verified:
        raise AssertionError(f"P2-B reverse shift counterexample failed: parent={p2b_parent}, opt={p2b_opt}")

    h_le_6_audit = run_exhaustive_h_le_6_t1_t2_suite() if include_extended_audits else None
    h_large_audit = run_large_horizon_and_conservative_audit(seed=seed + 19) if include_extended_audits else None

    return {
        "P1_one_step_stability": {
            "grid_checks": p1_checked,
            "unrealizable_grid_skipped": p1_unrealizable_skipped,
            "mismatches": p1_mismatches,
            "p1_holds_while_s_does_not_refire_next_step": p1_s_non_refire,
            "p1_s_support_ok_gap_fails_witness": p1_s_k5_fail_gap_only,
            "minimal_two_step_flip_counterexample": p1_two_step_flip,
        },
        "T1_T2_decision_equivalence_and_earliest_stop": {
            "exhaustive_discrete_cases": n_exhaustive_cases,
            "exhaustive_total_suffixes": n_exhaustive_suffixes,
            "exhaustive_oracle_mismatches": n_exhaustive_mismatches,
            "random_and_boundary_cases": n_boundary_checked,
            "unreachable_parent_halted_skipped": n_unreachable_skipped,
            "t2_diverging_suffix_witnesses_verified": n_t2_witness_checked,
            "soundness_or_t2_mismatches": n_soundness_mismatches,
            **({"exhaustive_h_le_6_suite": h_le_6_audit} if h_le_6_audit is not None else {}),
            **({"large_horizon_and_conservative_audit": h_large_audit} if h_large_audit is not None else {}),
        },
        "T3_feasible_region_inclusion": {
            "verified": t3_verified,
            "parent_certified": bool(res_p[0.30]["certified"]),
            "opt_certified": bool(res_opt[0.30]["certified"]),
            "opt_breaks_under_excess_verification_overhead": not bool(res_over[0.30]["certified"]),
        },
        "T4_lossless_saving_bounds": {
            "verified": t4_verified,
            "sample_bounds_248": t4_bounds,
        },
        "P2_strict_expansion_and_counterexamples": {
            "p2a_cost_saving_zero_c100_gain_witness": p2a,
            "p2b_rethresholding_reverse_harm_counterexample_verified": p2b_counterexample_verified,
            "p2b_parent": {"chosen_idx": p2b_parent["chosen_idx"], "eval_c100": p2b_parent["correct_per_100"], "eval_tok": p2b_parent["mean_tok"]},
            "p2b_opt": {"chosen_idx": p2b_opt["chosen_idx"], "eval_c100": p2b_opt["correct_per_100"], "eval_tok": p2b_opt["mean_tok"]},
        },
    }


def run_exhaustive_h_le_6_t1_t2_suite() -> dict[str, Any]:
    """Exhaustively check H <= 6 prefixes vs discrete suffix oracle and verify constructive T2 pairs.

    Covers unseen clusters, zero weights, homogeneous/heterogeneous modes, first-appearance ties,
    adjacent floats, ``H - 1`` checkpoints, and sparse spacings across all 5 certifiable policies.
    """
    case_specs: list[tuple[str, int, tuple[int, ...], Sequence[tuple[str | None, float]], float, bool, tuple[float, ...]]] = [
        # Near-tie adjacent floats & tie priority on H=5 (user counterexample family)
        ("H5_neartie_full", 5, (5,), [("B", 0.4999999999), ("A", 1.0), ("A", 0.5), ("C", 0.5000000001)], 0.20, False, (0.0, 1.0)),
        ("H5_neartie_exact", 5, (2, 4, 5), [("B", 0.4999999999), ("A", 1.0), ("A", 0.5), ("C", 0.5000000001)], 0.20, False, (0.0, 1.0)),
        ("H5_neartie_earlier_accept", 5, (5,), [("A", 1.0), ("A", 0.5), ("B", 0.4999999999), ("C", 0.5)], 0.20, False, (0.0, 1.0)),
        # H-1 checkpoint (2, 4, 5) boundary where d+1 == r
        ("H5_hm1_k3_term_only", 5, (2, 4, 5), [("A", 1.0), ("B", 0.0), ("A", 1.0)], 0.30, True, (0.0, 0.5, 1.0)),
        ("H5_hm1_k3_earlier_tie", 5, (2, 4, 5), [("B", 0.0), ("A", 1.0), ("A", 1.0)], 0.30, True, (0.0, 0.5, 1.0)),
        # Unseen threat and zero weights across k=1..5
        ("H4_unseen_k2", 4, (2, 4), [("A", 1.0), ("A", 0.9)], 0.35, False, (0.0, 0.5, 1.0)),
        ("H4_all_none_k2", 4, (2, 4), [(None, 0.0), (None, 0.0)], 0.35, True, (0.0, 1.0)),
        ("H4_zero_weight_earlier", 4, (2, 4), [("B", 0.0), ("A", 1.0), ("A", 0.0)], 0.20, False, (0.0, 0.5, 1.0)),
        ("H4_zero_weight_later", 4, (2, 4), [("A", 1.0), ("B", 0.0), ("A", 0.0)], 0.20, False, (0.0, 0.5, 1.0)),
        # Sparse spacings (3,), (5,), (2,5), (1,4,6), (3,6)
        ("H3_sparse_k1", 3, (3,), [("A", 1.0)], 0.25, False, (0.0, 0.5, 1.0)),
        ("H5_sparse25_k3", 5, (2, 5), [("A", 1.0), ("B", 0.5), ("A", 1.0)], 0.35, True, (0.0, 1.0)),
        ("H6_sparse146_k3", 6, (1, 4, 6), [("B", 0.0), ("A", 1.0), ("A", 0.5)], 0.30, False, (0.0, 1.0)),
        ("H6_sparse36_k4", 6, (3, 6), [("A", 1.0), ("B", 0.4), ("A", 0.6), ("C", 0.6)], 0.30, True, (0.0, 1.0)),
        ("H6_dense_k5", 6, (2, 4, 6), [("B", 0.5), ("A", 1.0), (None, 0.0), ("B", 0.5), ("A", 1.0)], 0.25, False, (0.0, 0.5, 1.0)),
        ("H6_rej_k4", 6, (2, 4, 6), [("A", 0.4), ("B", 0.3), ("C", 0.2), (None, 0.0)], 0.45, False, (0.0, 1.0)),
    ]
    checked = 0
    oracle_mismatches = 0
    t2_checked = 0
    t2_mismatches = 0
    total_suffixes = 0
    skipped_halted = 0

    for label, h, cps, seq, tau, allow_het_toggle, wgrid in case_specs:
        tr_base = [_make_trace(c, side=("A" if idx % 2 == 0 else "B")) for idx, (c, _) in enumerate(seq)]
        ws = [float(w) for _, w in seq]
        cfg = DecisionConfig(tau=float(tau), prune_eps=0.0, gap_eps=0.0, denom_eps=0.0)
        pnames = ("Full",) if h == 2 else ("Full", "Exact_Stop", "K2_then_Exact_Stop", "P", "S")
        het_opts = (False, True) if allow_het_toggle else (False,)
        for pname in pnames:
            use_cps = (h,) if pname == "Full" else cps
            for het in het_opts:
                pol = PolicySpec(pname, use_cps, h, het_tier1_agree=het, shrink_m=1.0)
                if has_parent_halted_by_k(tr_base, ws, pol, cfg, cluster_mode="legacy"):
                    skipped_halted += 1
                    continue
                ora = exhaustive_suffix_oracle(
                    tr_base, ws, pol, cfg, weight_grid=wgrid, extra_unseen=("__U1__",)
                )
                checked += 1
                total_suffixes += int(ora["n_suffixes_enumerated"])
                if not ora["matched"]:
                    oracle_mismatches += 1
                    raise AssertionError(f"H<=6 exhaustive oracle mismatch on {label}/{pname}/het={het}: {ora}")
                if ora["certificate_action"] == "continue":
                    pair = find_diverging_suffix_pair(tr_base, ws, pol, cfg)
                    t2_checked += 1
                    if pair is None:
                        t2_mismatches += 1
                    else:
                        o1 = _outcome_pair(replay_path_offline(tr_base + pair[0], ws + pair[1], pol, cfg, cluster_mode="legacy"))
                        o2 = _outcome_pair(replay_path_offline(tr_base + pair[2], ws + pair[3], pol, cfg, cluster_mode="legacy"))
                        if o1 == o2:
                            t2_mismatches += 1
                            raise AssertionError(f"T2 pair did not diverge on {label}/{pname}/het={het}")

    if oracle_mismatches > 0 or t2_mismatches > 0:
        raise AssertionError(
            f"Exhaustive H<=6 suite failed: oracle_mismatches={oracle_mismatches}, t2_mismatches={t2_mismatches}"
        )
    return {
        "configs_checked": checked,
        "unreachable_skipped": skipped_halted,
        "total_suffixes_enumerated": total_suffixes,
        "oracle_mismatches": oracle_mismatches,
        "t2_pairs_verified": t2_checked,
        "t2_mismatches": t2_mismatches,
    }


def run_large_horizon_and_conservative_audit(
    *, n_trials_per_horizon: int = 60, seed: int = 20261219
) -> dict[str, Any]:
    """Verify exact soundness/T2 at H in (8, 16, 32) and audit production conservative guard behavior."""
    rng = random.Random(seed)
    sched_pool: dict[int, tuple[tuple[int, ...], ...]] = {
        8: ((8,), (2, 4, 6, 8), (2, 4, 8), (2, 6, 8)),
        16: ((16,), (2, 4, 8, 12, 16), (2, 8, 16), (4, 12, 16)),
        32: ((32,), (2, 8, 16, 24, 32), (4, 16, 32)),
    }
    directed_h8 = [
        ("S", (8,), 8, False, [("B", 0.4999999999), ("A", 1.0), ("A", 1.0), ("C", 0.5000000001), ("A", 1.0)], 0.25),
        ("S", (2, 4, 8), 8, True, [("A", 1.0), ("B", 1.0), ("A", 1.0), ("A", 0.65), ("A", 1.0)], 0.45),
        ("P", (2, 6, 8), 8, False, [("A", 1.0), ("A", 1.0), ("B", 1.0), ("B", 1.0), (None, 0.0)], 0.25),
        ("K2_then_Exact_Stop", (2, 4, 8), 8, True, [("A", 1.0), ("A", 1.0), ("A", 1.0), ("B", 0.9)], 0.40),
    ]
    n_exact_checked = 0
    n_exact_t2 = 0
    n_exact_mismatches = 0
    n_cons_checked = 0
    n_cons_false_early_stops = 0
    n_cons_missed_stops = 0
    extra_calls_paid = 0

    def _audit_one(tr: list[dict[str, Any]], ws: list[float], pol: PolicySpec, tau: float) -> None:
        nonlocal n_exact_checked, n_exact_t2, n_exact_mismatches
        nonlocal n_cons_checked, n_cons_false_early_stops, n_cons_missed_stops, extra_calls_paid
        k = len(tr)
        cfg_ex = DecisionConfig(tau=float(tau), prune_eps=0.0, gap_eps=0.0, denom_eps=0.0)
        cfg_co = DecisionConfig(tau=float(tau), prune_eps=PRUNE_EPS, gap_eps=STABLE_GAP_EPS, denom_eps=0.0)
        if has_parent_halted_by_k(tr, ws, pol, cfg_ex, cluster_mode="legacy"):
            return
        st = build_prefix_state(tr, ws, horizon=pol.horizon, k=k, cluster_mode="legacy")
        cex = certify_prefix_stopping(st, pol, cfg_ex, exact_tie_aware=True)
        n_exact_checked += 1
        if cex["action"] != "continue":
            expected = (cex["action"] == "accept", cex["canonical_answer"])
            rem = pol.horizon - k
            for cand, wv in (("A", 1.0), ("B", 1.0), ("__U__", 1.0), (None, 0.0)):
                out = replay_path_offline(
                    tr + [_make_trace(cand) for _ in range(rem)],
                    ws + [wv if cand is not None else 0.0] * rem,
                    pol,
                    cfg_ex,
                    cluster_mode="legacy",
                )
                if _outcome_pair(out) != expected:
                    n_exact_mismatches += 1
        else:
            pair = find_diverging_suffix_pair(tr, ws, pol, cfg_ex)
            n_exact_t2 += 1
            if pair is None:
                n_exact_mismatches += 1
            else:
                o1 = _outcome_pair(replay_path_offline(tr + pair[0], ws + pair[1], pol, cfg_ex, cluster_mode="legacy"))
                o2 = _outcome_pair(replay_path_offline(tr + pair[2], ws + pair[3], pol, cfg_ex, cluster_mode="legacy"))
                if o1 == o2:
                    n_exact_mismatches += 1

        if not has_parent_halted_by_k(tr, ws, pol, cfg_co, cluster_mode="legacy"):
            cco = certify_prefix_stopping(st, pol, cfg_co, exact_tie_aware=False)
            n_cons_checked += 1
            if cco["action"] != "continue":
                exp_co = (cco["action"] == "accept", cco["canonical_answer"])
                rem = pol.horizon - k
                for cand, wv in (("A", 1.0), ("B", 1.0), ("__U__", 1.0), (None, 0.0)):
                    out_co = replay_path_offline(
                        tr + [_make_trace(cand) for _ in range(rem)],
                        ws + [wv if cand is not None else 0.0] * rem,
                        pol,
                        cfg_co,
                        cluster_mode="legacy",
                    )
                    if _outcome_pair(out_co) != exp_co:
                        n_cons_false_early_stops += 1
            elif cex["action"] != "continue":
                n_cons_missed_stops += 1
                c_next = min(c for c in pol.checkpoints if c > k)
                extra_calls_paid += int(c_next - k)

    for pname, cps, h, het, seq, tau in directed_h8:
        tr = [_make_trace(c, side=("A" if idx % 2 == 0 else "B")) for idx, (c, _) in enumerate(seq)]
        ws = [float(w) for _, w in seq]
        _audit_one(tr, ws, PolicySpec(pname, cps, h, het_tier1_agree=het), tau)

    for h in (8, 16, 32):
        for _ in range(n_trials_per_horizon):
            cps = rng.choice(sched_pool[h])
            pname = "Full" if len(cps) == 1 else rng.choice(("Exact_Stop", "K2_then_Exact_Stop", "P", "S"))
            k = rng.randint(max(1, h // 3), h - 1)
            het = rng.choice((False, True))
            pol = PolicySpec(pname, cps, h, het_tier1_agree=het)
            tr = []
            ws = []
            for idx in range(k):
                side = "A" if idx % 2 == 0 else "B"
                if rng.random() < 0.15:
                    tr.append(_make_trace(None, side=side))
                    ws.append(0.0)
                else:
                    tr.append(_make_trace(rng.choice(("A", "B", "C", "D")), side=side))
                    ws.append(rng.choice((0.0, 0.25, 0.5, 0.75, 1.0)))
            tau = round(rng.uniform(0.10, 0.80), 4)
            _audit_one(tr, ws, pol, tau)

    if n_exact_mismatches > 0 or n_cons_false_early_stops > 0:
        raise AssertionError(
            f"Large horizon / conservative audit failed: exact_mismatches={n_exact_mismatches}, "
            f"false_early_stops={n_cons_false_early_stops}"
        )
    return {
        "horizons_audited": [8, 16, 32],
        "exact_cases_checked": n_exact_checked,
        "exact_t2_witnesses_checked": n_exact_t2,
        "exact_mismatches": n_exact_mismatches,
        "conservative_cases_checked": n_cons_checked,
        "conservative_false_early_stops": n_cons_false_early_stops,
        "conservative_missed_stops": n_cons_missed_stops,
        "conservative_missed_stop_rate": round(n_cons_missed_stops / max(1, n_cons_checked), 5),
        "conservative_extra_calls_paid": extra_calls_paid,
    }
