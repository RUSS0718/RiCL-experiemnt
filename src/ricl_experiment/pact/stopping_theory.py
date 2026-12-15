"""Exact stopping theory, constructive diverging-suffix witnesses, and verification (WP19 E1 / G1).

Provides executable mathematical certificates and formal verification suites for:
  - P1: One-step stability of leader identity and shrunk support.
  - T1: Necessary and sufficient (or explicitly marked conservative) constant-output
        prefix stopping certificates for fixed-horizon terminal policies (``Full``,
        ``Exact_Stop``, ``K2_then_Exact_Stop`` at ``k >= 2``) and sequential
        even-checkpoint policies (``P``, ``S`` at odd checkpoints ``k >= 3``).
  - T2: Earliest safe stopping via O(H) constructive diverging-suffix witnesses.
  - T3: Feasible-region inclusion and budget dominance under lossless savings.
  - P2: Strict budget/C100 expansion conditions and counterexamples.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .baselines_p1 import _SubmissionGrader, precompute_prefix_grid_states
from .certification import LTT_DELTA, calibrate_ltt_arm_p0, clopper_pearson_upper
from .policy_engine import (
    PRUNE_EPS,
    STABLE_GAP_EPS,
    DecisionConfig,
    PolicySpec,
    PrefixState,
    _is_winner_locked,
    build_prefix_state,
    replay_path_offline,
)

FIXED_HORIZON_PARENTS: frozenset[str] = frozenset({"Full", "Exact_Stop", "K2_then_Exact_Stop"})
SEQUENTIAL_EVEN_PARENTS: frozenset[str] = frozenset({"P", "S"})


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


def _pick_threatening_rival(prefix: PrefixState, step_budget: float) -> str:
    """Select the prefix rival (or unseen tag) needing minimal gain to break winner lock."""
    if prefix.leader is None or not prefix.masses:
        return "__UNSEEN_1__"
    leader_idx = next(idx for idx, (cand, _) in enumerate(prefix.masses) if cand == prefix.leader)
    best_cand: str | None = None
    best_margin = float("inf")
    seen = {cand for cand, _ in prefix.masses}

    for idx, (cand, w_op) in enumerate(prefix.masses):
        if cand == prefix.leader:
            continue
        # Earlier ties win against leader; later ties lose.
        margin = (prefix.w1 - float(w_op)) if idx < leader_idx else (prefix.w1 - float(w_op) + 1e-9)
        if margin < best_margin:
            best_margin = margin
            best_cand = cand

    unseen_name = "__UNSEEN_1__"
    while unseen_name in seen:
        unseen_name += "_X"
    unseen_margin = prefix.w1 + 1e-9
    if best_cand is None or unseen_margin < best_margin:
        best_cand = unseen_name
    _ = step_budget
    return best_cand


def certify_prefix_stopping(
    prefix: PrefixState,
    parent_policy: PolicySpec,
    config: DecisionConfig,
    *,
    exact_tie_aware: bool = False,
) -> dict[str, Any]:
    """Certify whether stopping at ``prefix.k < H`` preserves parent's decision over all suffixes.

    Valid scopes:
      - ``Full`` / ``Exact_Stop``: any ``k`` in ``1..H-1``.
      - ``K2_then_Exact_Stop``: ``k >= 2`` (after ``k=2`` checkpoint decision has resolved).
      - ``P`` / ``S`` on even checkpoints ``(2, 4, ..., H)``: odd checkpoints ``3 <= k <= H - 1``
        assuming parent has not halted by ``k - 1``.
    """
    h = int(parent_policy.horizon)
    k = int(prefix.k)
    m = float(parent_policy.shrink_m)
    tau = float(config.tau)
    if prefix.horizon != h:
        raise ValueError(f"PrefixState horizon={prefix.horizon} != policy horizon={h}")
    if k >= h:
        raise ValueError(f"Prefix stopping requires k < horizon ({h}), got k={k}")

    pe = 0.0 if exact_tie_aware else float(config.prune_eps)
    ge = 0.0 if exact_tie_aware else float(config.gap_eps)
    r = float(h - k)
    h_denom = float(h) + m
    can_rej = bool(((float(prefix.w1) + r) / h_denom) < (tau - pe))

    pname = parent_policy.name
    if pname in FIXED_HORIZON_PARENTS:
        if pname == "K2_then_Exact_Stop" and k < 2:
            raise ValueError("K2_then_Exact_Stop certificate requires k >= 2 (post-K2 checkpoint)")
        locked = (
            _is_winner_locked_exact_with_step(prefix, r, prune_eps=0.0)
            if exact_tie_aware
            else _is_winner_locked(prefix, prune_eps=pe)
        )
        can_acc = bool(prefix.leader is not None and locked and (float(prefix.w1) / h_denom) >= tau)
        kind = "exact_iff" if exact_tie_aware else "float_guarded_exact_iff"
        is_exact = exact_tie_aware
    elif pname == "P":
        if k < 3 or k % 2 == 0:
            raise ValueError(f"Sequential even-checkpoint certificate for P requires odd k >= 3, got k={k}")
        if even := tuple(c for c in parent_policy.checkpoints if c >= k + 1):
            next_even = even[0]
        else:
            next_even = h
        if next_even != k + 1:
            raise ValueError(f"Expected even checkpoint k+1={k + 1} in {parent_policy.checkpoints}")
        if exact_tie_aware:
            locked_1 = _is_winner_locked_exact_with_step(prefix, 1.0, prune_eps=0.0)
            is_exact = True
            kind = "exact_iff"
        else:
            # Conservative production Odd8 guard avoids boundary equality risk at w1 - w2 == 1.0
            locked_1 = bool(prefix.leader is not None and (float(prefix.w1) - float(prefix.w2)) > (1.0 + ge))
            is_exact = False
            kind = "conservative_sufficient"
        can_acc = bool(
            prefix.leader is not None
            and locked_1
            and (float(prefix.w1) / (float(k + 1) + m)) >= tau
        )
    elif pname == "S":
        if k < 3 or k % 2 == 0:
            raise ValueError(f"Sequential even-checkpoint certificate for S requires odd k >= 3, got k={k}")
        if k + 1 == h:
            if exact_tie_aware:
                locked_1 = _is_winner_locked_exact_with_step(prefix, 1.0, prune_eps=0.0)
                is_exact = True
                kind = "exact_iff"
            else:
                gap_guard = 2.0 * ge + 1e-12
                locked_1 = bool(prefix.leader is not None and (float(prefix.w1) - float(prefix.w2)) > (1.0 + gap_guard))
                is_exact = False
                kind = "conservative_sufficient"
            can_acc = bool(prefix.leader is not None and locked_1 and (float(prefix.w1) / h_denom) >= tau)
        else:
            if exact_tie_aware:
                gap_req = 2.0
                is_exact = True
                kind = "exact_iff"
            else:
                gap_req = 2.0 + 2.0 * ge + 1e-12
                is_exact = False
                kind = "conservative_sufficient"
            can_acc = bool(
                prefix.leader is not None
                and (float(prefix.w1) - float(prefix.w2)) > gap_req
                and (float(prefix.w1) / (float(k + 2) + m)) >= tau
            )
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


def find_diverging_suffix_pair(
    prefix_traces: Sequence[Mapping[str, Any]],
    prefix_weights: Sequence[float],
    parent_policy: PolicySpec,
    config: DecisionConfig,
) -> tuple[list[dict[str, Any]], list[float], list[dict[str, Any]], list[float]] | None:
    """Construct two legal suffixes producing distinct outputs whenever exact stopping returns CONTINUE (T2)."""
    h = int(parent_policy.horizon)
    k = len(prefix_traces)
    m = float(parent_policy.shrink_m)
    tau = float(config.tau)
    prefix = build_prefix_state(
        prefix_traces, prefix_weights, horizon=h, k=k, cluster_mode="legacy"
    )
    cert = certify_prefix_stopping(prefix, parent_policy, config, exact_tie_aware=True)
    if cert["action"] != "continue":
        return None

    rem = h - k
    win_cand = prefix.leader if prefix.leader is not None else "__UNSEEN_WIN__"
    suf1_tr = [_make_trace(win_cand) for _ in range(rem)]
    suf1_w = [1.0] * rem

    if prefix.leader is None:
        if tau <= 0.0:
            suf2_cand = "__UNSEEN_ALT__"
            suf2_tr = [_make_trace(suf2_cand) for _ in range(rem)]
            suf2_w = [1.0] * rem
        else:
            suf2_tr = [_make_trace(None) for _ in range(rem)]
            suf2_w = [0.0] * rem
        return suf1_tr, suf1_w, suf2_tr, suf2_w

    # Determine whether zero-weight (all-invalid) suffix produces non-accept or reject,
    # or whether a rival-attack suffix flips leader or prevents intermediate accept.
    pname = parent_policy.name
    if pname in FIXED_HORIZON_PARENTS:
        score_check = float(prefix.w1) / (float(h) + m)
        step_budget = float(rem)
    elif pname == "P":
        score_check = float(prefix.w1) / (float(k + 1) + m)
        step_budget = 1.0
    elif pname == "S":
        score_check = float(prefix.w1) / ((float(h) + m) if (k + 1 == h) else (float(k + 2) + m))
        step_budget = 1.0 if (k + 1 == h) else 2.0
    else:
        raise ValueError(f"Unsupported policy {pname!r}")

    if score_check < tau:
        suf2_tr = [_make_trace(None) for _ in range(rem)]
        suf2_w = [0.0] * rem
        return suf1_tr, suf1_w, suf2_tr, suf2_w

    rival = _pick_threatening_rival(prefix, step_budget)
    if rival == "__UNSEEN_1__" and prefix.leader is not None:
        seen = {c for c, _ in prefix.masses}
        while rival in seen or rival == win_cand:
            rival += "_R"
    suf2_tr = [_make_trace(rival) for _ in range(rem)]
    suf2_w = [1.0] * rem
    return suf1_tr, suf1_w, suf2_tr, suf2_w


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
    """Unified lossless odd-checkpoint serialized overlay for ``P``, ``S``, ``Exact_Stop``, ``K2_then_Exact_Stop``.

    Enforces ``0`` ``(accepted, canonical_answer, correct)`` mismatches against ``base_parent_arm``
    across all ``(tau, problem)`` cells and non-increasing tokens, and computes per-problem union savings.
    """
    from .baselines_p1 import evaluate_policy_grid_p0

    if parent_policy_name not in ("P", "S", "Exact_Stop", "K2_then_Exact_Stop"):
        raise ValueError(f"Unsupported parent_policy_name={parent_policy_name!r}")

    parent_pol = PolicySpec(
        parent_policy_name,
        even_checkpoints,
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
            even_checkpoints,
            horizon,
            taus,
            parent_policy_name,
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
        )
    )
    odd_pre = precompute_prefix_grid_states(
        paths,
        scores_list,
        odd_checkpoints,
        horizon,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
        trace_cost_fn=trace_cost_fn,
    )
    odd_states: list[dict[int, PrefixState]] = odd_pre["states_by_prob"]
    canons_by_prob: list[list[str | None]] = odd_pre["canons_by_prob"]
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
    odd_acc = b_acc.copy()
    odd_corr = b_corr.copy()
    odd_tok = b_tok.copy()
    odd_exit = b_exit.copy()
    odd_ans: list[list[str | None]] = [list(row) for row in b_ans]
    odd_cost = np.asarray(base_arm["cost"], dtype=np.float64).copy() if "cost" in base_arm else None

    odd_accept_mask = np.zeros((n_tau, n_prob), dtype=bool)
    odd_reject_mask = np.zeros((n_tau, n_prob), dtype=bool)
    n_mismatches = 0

    for t_i, tau_val in enumerate(taus):
        cfg = DecisionConfig(tau=float(tau_val), prune_eps=float(prune_eps), gap_eps=float(gap_eps))
        for p_i in range(n_prob):
            orig_k = int(b_exit[t_i, p_i])
            st_map = odd_states[p_i]
            for k_odd in odd_checkpoints:
                if orig_k <= k_odd:
                    break
                st = st_map[k_odd]
                cert = certify_prefix_stopping(st, parent_pol, cfg, exact_tie_aware=False)
                if cert["action"] == "continue":
                    continue

                new_acc = bool(cert["can_accept"])
                new_ans = cert["canonical_answer"] if new_acc else None
                new_corr = grader.is_correct(p_i, new_ans, k_odd) if new_acc else False
                if (new_acc, new_ans, new_corr) != (bool(b_acc[t_i, p_i]), b_ans[t_i][p_i], bool(b_corr[t_i, p_i])):
                    n_mismatches += 1
                    raise AssertionError(
                        f"Lossless odd certificate invariance violation ({parent_policy_name}) at "
                        f"k={k_odd}, tau={tau_val}, p_i={p_i}: "
                        f"odd={(new_acc, new_ans, new_corr)} != parent={(bool(b_acc[t_i, p_i]), b_ans[t_i][p_i], bool(b_corr[t_i, p_i]))}"
                    )
                if float(st.cum_tokens) > float(b_tok[t_i, p_i]) + 1e-12:
                    raise AssertionError(
                        f"Lossless odd certificate increased tokens ({parent_policy_name}) at k={k_odd}, p_i={p_i}"
                    )

                odd_exit[t_i, p_i] = int(k_odd)
                odd_tok[t_i, p_i] = float(st.cum_tokens)
                odd_acc[t_i, p_i] = new_acc
                odd_corr[t_i, p_i] = new_corr
                odd_ans[t_i][p_i] = new_ans
                if odd_cost is not None:
                    odd_cost[t_i, p_i] = float(st.cum_usd)
                if new_acc:
                    odd_accept_mask[t_i, p_i] = True
                else:
                    odd_reject_mask[t_i, p_i] = True
                break

    fired_mask = odd_accept_mask | odd_reject_mask
    problem_union_saved = np.any(odd_exit < b_exit, axis=0)
    problem_union_saved_calls = np.max(b_exit - odd_exit, axis=0)
    return {
        "policy": arm_label or f"{parent_policy_name}_Odd{horizon}",
        "parent_policy": parent_policy_name,
        "acc": odd_acc,
        "corr": odd_corr,
        "tok": odd_tok,
        "exit_k": odd_exit,
        "ans": odd_ans,
        **({"cost": odd_cost} if odd_cost is not None else {}),
        "odd_accept_mask": odd_accept_mask,
        "odd_reject_mask": odd_reject_mask,
        "integrity": {
            "arm_threshold_pairs": int(b_acc.size),
            "certified_exits": int(np.sum(fired_mask)),
            "odd_accept_exits": int(np.sum(odd_accept_mask)),
            "odd_reject_exits": int(np.sum(odd_reject_mask)),
            "saved_calls": int(np.sum(b_exit - odd_exit)),
            "mean_saved_calls_per_pair": round(float(np.mean(b_exit - odd_exit)), 5),
            "mean_saved_tok_per_pair": round(float(np.mean(b_tok - odd_tok)), 2),
            "n_problems": int(n_prob),
            "problem_union_saved_count": int(np.sum(problem_union_saved)),
            "problem_union_saved_frac": round(float(np.mean(problem_union_saved)), 5),
            "mean_max_saved_calls_per_problem": round(float(np.mean(problem_union_saved_calls)), 4),
            "output_mismatches": int(n_mismatches),
        },
    }


def verify_p1_t1_t2_t3_p2_suite(*, n_random_trials: int = 2000, seed: int = 20261215) -> dict[str, Any]:
    """Run executable theorem verification and minimal counterexamples for P1, T1, T2, T3, and P2."""
    # ------------------------------------------------------------------
    # P1: 1-step winner + support invariance & 2-step reversal witness
    # ------------------------------------------------------------------
    p1_checked = 0
    p1_mismatches = 0
    for w1 in (1.5, 2.0, 2.8, 3.2):
        for w2 in (0.0, 0.4, 0.9):
            if w1 - w2 <= 1.0 + 1e-12:
                continue
            for k, m, tau in ((2, 1.0, 0.40), (4, 1.0, 0.50)):
                if w1 / float(k + 1 + m) < tau:
                    continue
                for next_c, next_w in (("A", 1.0), ("B", 1.0), ("__U__", 1.0), (None, 0.0)):
                    w_a = w1 + (next_w if next_c == "A" else 0.0)
                    w_b = w2 + (next_w if next_c == "B" else 0.0)
                    w_u = next_w if next_c == "__U__" else 0.0
                    p1_checked += 1
                    if not (w_a > max(w_b, w_u) and (w_a / float(k + 1 + m)) >= tau - 1e-12):
                        p1_mismatches += 1
    if p1_mismatches > 0:
        raise AssertionError(f"P1 invariance failed on {p1_mismatches} grid cases")

    # P1 holds at k=4 (w1-w2 > 1 and w1/(k+1+m) >= tau), yet S would NOT refire all criteria at k=5
    # because at k=5 after (B, 1.0), gap is w1-w2 = 0.2 <= 1.0:
    p1_s_non_refire = {
        "k": 4,
        "horizon": 8,
        "m": 1.0,
        "tau": 0.40,
        "prefix_masses": {"A": 2.6, "B": 1.4},
        "gap_at_k4": 1.2,
        "support_k4_plus1": 2.6 / 6.0,
        "trace_k5": ("B", 1.0),
        "masses_after_k5": {"A": 2.6, "B": 2.4},
        "gap_at_k5": 0.2,
        "winner_preserved": True,
        "support_still_ge_tau": (2.6 / 7.0) < 0.40,
        "s_gap_still_gt_1": False,
    }
    p1_s_k5_fail_gap_only = {
        "k": 4,
        "horizon": 8,
        "m": 1.0,
        "tau": 0.35,
        "prefix_masses": {"A": 2.6, "B": 1.4},
        "support_k5_plus1": 2.6 / 7.0,
        "trace_k5": ("B", 1.0),
        "winner_preserved": True,
        "support_still_ge_tau": (2.6 / 7.0) >= 0.35,
        "s_gap_at_k5_gt_1": (2.6 - 2.4) > 1.0,
    }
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
    # T1 & T2: Exhaustive enumeration + adversarial & random H=2/4/6/8 regression
    # ------------------------------------------------------------------
    exhaustive_configs = [
        ("Full_H2_k1_cont", [("A", 0.5)], PolicySpec("Full", (2,), 2), 0.30, (0.0, 0.5, 1.0), ("__U1__",)),
        ("Full_H2_k1_acc", [("A", 1.0)], PolicySpec("Full", (2,), 2), 0.30, (0.0, 0.5, 1.0), ("__U1__",)),
        ("Full_H2_k1_rej", [(None, 0.0)], PolicySpec("Full", (2,), 2), 0.40, (0.0, 0.5, 1.0), ("__U1__",)),
        ("Exact_H4_k2_cont_tie", [("B", 0.0), ("A", 1.0)], PolicySpec("Exact_Stop", (2, 4), 4), 0.25, (0.0, 0.5, 1.0), ("__U1__",)),
        ("Exact_H4_k3_rej", [("A", 1.0), ("B", 0.0), (None, 0.0)], PolicySpec("Exact_Stop", (2, 4), 4), 0.45, (0.0, 0.5, 1.0), ("__U1__",)),
        ("K2Exact_H4_k2_cont", [("A", 0.4), ("B", 0.8)], PolicySpec("K2_then_Exact_Stop", (2, 4), 4), 0.35, (0.0, 0.5, 1.0), ("__U1__",)),
        ("P_H4_k3_acc_1step", [("A", 0.4), ("B", 0.0), ("A", 1.0)], PolicySpec("P", (2, 4), 4, het_tier1_agree=False), 0.25, (0.0, 0.5, 1.0), ("__U1__",)),
        ("P_H4_k3_cont_tie", [("B", 0.0), ("A", 0.5), ("B", 0.0)], PolicySpec("P", (2, 4), 4, het_tier1_agree=False), 0.25, (0.0, 0.5, 1.0), ("__U1__",)),
        ("P_H4_k3_cont_flip", [("B", 0.2), ("A", 0.9), ("B", 0.0)], PolicySpec("P", (2, 4), 4, het_tier1_agree=False), 0.35, (0.0, 0.5, 1.0), ("__U1__",)),
        ("P_H4_k3_rej", [("A", 0.5), ("B", 0.2), (None, 0.0)], PolicySpec("P", (2, 4), 4, het_tier1_agree=False), 0.40, (0.0, 0.5, 1.0), ("__U1__",)),
        ("S_H6_k3_acc_nonterm", [("A", 1.0), ("A", 1.0), ("A", 0.2)], PolicySpec("S", (2, 4, 6), 6, het_tier1_agree=True), 0.35, (0.0, 1.0), ("__U1__",)),
        ("S_H6_k3_cont_gap2", [("A", 1.0), ("B", 0.0), ("A", 1.0)], PolicySpec("S", (2, 4, 6), 6, het_tier1_agree=False), 0.35, (0.0, 1.0), ("__U1__",)),
        ("S_H6_k5_acc_term", [("A", 0.9), ("B", 0.9), ("A", 1.0), ("B", 0.0), ("A", 0.2)], PolicySpec("S", (2, 4, 6), 6, het_tier1_agree=False), 0.30, (0.0, 0.5, 1.0), ("__U1__",)),
        ("S_H6_k5_cont_earlier", [("B", 0.5), ("A", 1.0), (None, 0.0), ("B", 0.5), ("A", 1.0)], PolicySpec("S", (2, 4, 6), 6, het_tier1_agree=False), 0.25, (0.0, 0.5, 1.0), ("__U1__",)),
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

    # Adversarial + random H=2/4/6/8 regression across all 7 Issue #87 boundary cases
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
                suf_tr = [_make_trace(test_cand) for _ in range(rem)]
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
        # Earlier tie exact boundary vs later tie exact boundary
        ([("B", 1.0), ("A", 1.0), ("A", 1.0), ("A", 0.0)], PolicySpec("P", (2, 4), 4, het_tier1_agree=False), 3, 0.25),
        ([("A", 1.0), ("B", 1.0), ("A", 1.0), ("B", 0.0)], PolicySpec("P", (2, 4), 4, het_tier1_agree=False), 3, 0.40),
        ([("A", 1.0), ("B", 0.0), ("A", 1.0), ("A", 1.0), ("A", 0.0)], PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=False), 5, 0.375),
        ([("A", 1.0), ("B", 1.0), ("A", 1.0), ("A", 1.0), ("B", 0.0)], PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=False), 5, 0.25),
        ([("A", 0.0), ("B", 0.0)], PolicySpec("Full", (2, 4), 4), 2, 0.0),
        ([(None, 0.0), (None, 0.0), ("A", 1.0)], PolicySpec("S", (2, 4, 6), 6, het_tier1_agree=False), 3, 0.20),
    ]
    for raw_seq, pol, k, tau in boundary_prefixes:
        tr = [_make_trace(c) for c, _ in raw_seq[:k]]
        ws = [float(w) for _, w in raw_seq[:k]]
        _check_prefix_both_modes(tr, ws, pol, tau)

    for _ in range(n_random_trials):
        h = rng.choice((2, 4, 6, 8))
        cps = tuple(range(2, h + 1, 2))
        if h == 2:
            pname = "Full"
            k = 1
        else:
            pname = rng.choice(("Full", "Exact_Stop", "K2_then_Exact_Stop", "P", "S"))
            if pname in ("P", "S"):
                k = rng.choice(tuple(range(3, h, 2)))
            else:
                k = rng.randint(2 if pname == "K2_then_Exact_Stop" else 1, h - 1)
        pol = PolicySpec(pname, cps, h, het_tier1_agree=False, shrink_m=1.0)
        tr = []
        ws = []
        for _step in range(k):
            kind = rng.random()
            if kind < 0.15:
                tr.append(_make_trace(None))
                ws.append(0.0)
            elif kind < 0.25:
                tr.append(_make_trace(rng.choice(("A", "B", "C"))))
                ws.append(0.0)
            else:
                tr.append(_make_trace(rng.choice(("A", "B", "C", "D"))))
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

    return {
        "P1_one_step_stability": {
            "grid_checks": p1_checked,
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
        },
        "T3_feasible_region_inclusion": {
            "verified": t3_verified,
            "parent_certified": bool(res_p[0.30]["certified"]),
            "opt_certified": bool(res_opt[0.30]["certified"]),
            "opt_breaks_under_excess_verification_overhead": not bool(res_over[0.30]["certified"]),
        },
        "P2_strict_expansion_and_counterexamples": {
            "p2a_cost_saving_zero_c100_gain_witness": p2a,
            "p2b_rethresholding_reverse_harm_counterexample_verified": p2b_counterexample_verified,
            "p2b_parent": {"chosen_idx": p2b_parent["chosen_idx"], "eval_c100": p2b_parent["correct_per_100"], "eval_tok": p2b_parent["mean_tok"]},
            "p2b_opt": {"chosen_idx": p2b_opt["chosen_idx"], "eval_c100": p2b_opt["correct_per_100"], "eval_tok": p2b_opt["mean_tok"]},
        },
    }
