"""Causal P1 policy baselines, P1.5 odd-layer certificate, and 1-step stability checks.

All functions in this module enforce P0 invariants:
  - No silent ``0.5`` score backfill or raw ``clip01`` outside validated trace weights.
  - Strictly causal prefix clustering without reading trace ``correct`` / truth labels.
  - Direct canonical-answer grading via ``offline_grade_math_answer`` (no OR-merge).
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from .math_equivalence import offline_grade_math_answer, online_prefix_cluster_answers
from .policy_engine import (
    PRUNE_EPS,
    STABLE_GAP_EPS,
    DecisionConfig,
    PolicySpec,
    PrefixState,
    build_prefix_state,
    decide,
)


def _is_truncated_trace(trace: Mapping[str, Any]) -> bool:
    if trace.get("is_length_truncated") or trace.get("is_failed_slot"):
        return True
    finish = str(trace.get("finish_reason") or "").strip().lower()
    return finish in {"length", "reasoning_capped"}


def _prefix_canons(
    seq: Sequence[Mapping[str, Any]],
    *,
    cluster_mode: str,
    angle_mode: str,
) -> list[str | None]:
    if cluster_mode == "v2_online":
        raws = [
            None
            if (_is_truncated_trace(t) or t.get("skip_prm") or not t.get("extracted_answer"))
            else str(t["extracted_answer"])
            for t in seq
        ]
        return online_prefix_cluster_answers(raws, angle_mode=angle_mode)
    if cluster_mode == "legacy":
        return [
            None
            if (t.get("is_length_truncated") or t.get("is_failed_slot") or not t.get("extracted_answer"))
            else str(t["extracted_answer"])
            for t in seq
        ]
    raise ValueError(f"Unsupported cluster_mode={cluster_mode!r}")


def _cluster_masses_causal(
    seq: Sequence[Mapping[str, Any]],
    canons: Sequence[str | None],
    scores: Sequence[float],
    *,
    cluster_mode: str,
) -> tuple[dict[str, float], str | None, float]:
    """Accumulate ordered cluster weights without reading trace truth labels."""
    masses: dict[str, float] = {}
    for tr, c, w in zip(seq, canons, scores, strict=True):
        if cluster_mode == "v2_online":
            valid = c is not None and (not _is_truncated_trace(tr)) and (not tr.get("skip_prm"))
        else:
            valid = c is not None and (not tr.get("is_length_truncated")) and (not tr.get("skip_prm"))
        if not valid:
            continue
        masses[c] = masses.get(c, 0.0) + float(w)
    if not masses:
        return masses, None, 0.0
    leader = max(masses, key=lambda ans: masses[ans])
    return masses, leader, float(masses[leader])


def grade_canonical_submission(
    pid: str,
    canon_ans: str | None,
    ref: str | None,
    seq_prefix: Sequence[Mapping[str, Any]],
    canons_prefix: Sequence[str | None],
    *,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    needs_audit_policy: str = "keep_orig",
    audit_overrides: Mapping[str, Any] | None = None,
) -> bool:
    """Independently grade a submitted canonical answer without OR-merging mixed clusters."""
    if canon_ans is None:
        return False
    if ref is not None and str(ref).strip():
        gs = offline_grade_math_answer(
            canon_ans,
            str(ref),
            problem_id=pid,
            audit_overrides=audit_overrides,
            angle_mode=angle_mode,
        )
        if gs.status == "CORRECT":
            return True
        if gs.status != "NEEDS_AUDIT" or needs_audit_policy != "keep_orig":
            return False

    matching = [
        bool(t.get("correct"))
        for t, c in zip(seq_prefix, canons_prefix, strict=True)
        if c == canon_ans
    ]
    if not matching:
        return False
    return any(matching) if cluster_mode == "legacy" else all(matching)


class _SubmissionGrader:
    """Memoize canonical grading across threshold sweeps for identical `(problem_idx, answer)`."""

    def __init__(
        self,
        paths: Sequence[Sequence[Mapping[str, Any]]],
        canons_by_prob: Sequence[Sequence[str | None]],
        *,
        pids: Sequence[str] | None,
        refs: Sequence[str | None] | None,
        cluster_mode: str,
        angle_mode: str,
        needs_audit_policy: str,
        audit_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self._paths = paths
        self._canons = canons_by_prob
        self._pids = pids
        self._refs = refs
        self._cluster_mode = cluster_mode
        self._angle_mode = angle_mode
        self._needs_audit_policy = needs_audit_policy
        self._audit_overrides = audit_overrides
        self._ref_cache: dict[tuple[int, str], bool] = {}

    def is_correct(self, p_i: int, canon_ans: str | None, k_used: int) -> bool:
        if canon_ans is None:
            return False
        ref_val = self._refs[p_i] if self._refs is not None else None
        pid_val = self._pids[p_i] if self._pids is not None else f"p_{p_i}"
        if ref_val is not None and str(ref_val).strip():
            key = (p_i, canon_ans)
            cached = self._ref_cache.get(key)
            if cached is not None:
                return cached
            gs = offline_grade_math_answer(
                canon_ans,
                str(ref_val),
                problem_id=pid_val,
                audit_overrides=self._audit_overrides,
                angle_mode=self._angle_mode,
            )
            if gs.status == "CORRECT":
                self._ref_cache[key] = True
                return True
            if gs.status != "NEEDS_AUDIT" or self._needs_audit_policy != "keep_orig":
                self._ref_cache[key] = False
                return False
        return grade_canonical_submission(
            pid_val,
            canon_ans,
            None,
            self._paths[p_i][:k_used],
            self._canons[p_i][:k_used],
            cluster_mode=self._cluster_mode,
            angle_mode=self._angle_mode,
            needs_audit_policy=self._needs_audit_policy,
            audit_overrides=self._audit_overrides,
        )


def precompute_prefix_grid_states(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    checkpoints: tuple[int, ...],
    horizon: int,
    *,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Precompute causal ``PrefixState`` maps and prefix canonical answers once per pool."""
    states_by_prob: list[dict[int, PrefixState]] = []
    canons_by_prob: list[list[str | None]] = []
    for seq, ws in zip(paths, scores_list, strict=True):
        seq_h = seq[:horizon]
        ws_h = ws[:horizon]
        st_map = {
            k: build_prefix_state(
                seq_h[:k],
                ws_h[:k],
                horizon=horizon,
                k=k,
                cluster_mode=cluster_mode,
                angle_mode=angle_mode,
                trace_cost_fn=trace_cost_fn,
            )
            for k in checkpoints
        }
        states_by_prob.append(st_map)
        canons_by_prob.append(_prefix_canons(seq_h, cluster_mode=cluster_mode, angle_mode=angle_mode))
    return {
        "paths": paths,
        "checkpoints": checkpoints,
        "horizon": horizon,
        "cluster_mode": cluster_mode,
        "angle_mode": angle_mode,
        "has_cost": trace_cost_fn is not None,
        "states_by_prob": states_by_prob,
        "canons_by_prob": canons_by_prob,
    }


def evaluate_policy_grid_p0(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    checkpoints: tuple[int, ...],
    horizon: int,
    taus: Sequence[float],
    policy_name: str,
    *,
    het_tier1_agree: bool = True,
    shrink_m: float = 1.0,
    gap_eps: float = STABLE_GAP_EPS,
    denom_eps: float = 0.0,
    prune_eps: float = PRUNE_EPS,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    pids: Sequence[str] | None = None,
    refs: Sequence[str | None] | None = None,
    needs_audit_policy: str = "keep_orig",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    precomputed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a unified ``policy_engine.decide`` policy over ``taus`` with canonical grading."""
    if precomputed is None:
        pre = precompute_prefix_grid_states(
            paths,
            scores_list,
            checkpoints,
            horizon,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            trace_cost_fn=trace_cost_fn,
        )
    else:
        pre = dict(precomputed)

    states_by_prob: list[dict[int, PrefixState]] = pre["states_by_prob"]
    canons_by_prob: list[list[str | None]] = pre["canons_by_prob"]
    n_prob = len(paths)
    n_tau = len(taus)
    pol = PolicySpec(
        policy_name,
        checkpoints,
        horizon,
        het_tier1_agree=het_tier1_agree,
        shrink_m=shrink_m,
    )
    grader = _SubmissionGrader(
        paths,
        canons_by_prob,
        pids=pids,
        refs=refs,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
        needs_audit_policy=needs_audit_policy,
    )

    acc = np.zeros((n_tau, n_prob), dtype=bool)
    corr = np.zeros((n_tau, n_prob), dtype=bool)
    tok = np.zeros((n_tau, n_prob), dtype=np.float64)
    exit_k = np.zeros((n_tau, n_prob), dtype=np.int32)
    ans: list[list[str | None]] = [[None] * n_prob for _ in range(n_tau)]
    has_cost = bool(pre["has_cost"])
    cost = np.zeros((n_tau, n_prob), dtype=np.float64) if has_cost else None

    for t_i, tau_val in enumerate(taus):
        cfg = DecisionConfig(
            tau=float(tau_val),
            prune_eps=float(prune_eps),
            gap_eps=float(gap_eps),
            denom_eps=float(denom_eps),
        )
        for p_i in range(n_prob):
            st_map = states_by_prob[p_i]
            for k in checkpoints:
                dec = decide(st_map[k], pol, cfg)
                if dec.action != "continue":
                    accepted = dec.action == "accept"
                    acc[t_i, p_i] = accepted
                    tok[t_i, p_i] = float(dec.cum_tokens)
                    exit_k[t_i, p_i] = int(dec.k_used)
                    ans[t_i][p_i] = dec.canonical_answer
                    corr[t_i, p_i] = grader.is_correct(p_i, dec.canonical_answer, dec.k_used) if accepted else False
                    if cost is not None:
                        cost[t_i, p_i] = float(dec.cum_usd)
                    break

    return {
        "policy": policy_name,
        "acc": acc,
        "corr": corr,
        "tok": tok,
        "exit_k": exit_k,
        "ans": ans,
        **({"cost": cost} if cost is not None else {}),
    }


def evaluate_odd_layer_certificate_p0(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    taus: Sequence[float],
    *,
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
) -> dict[str, Any]:
    """P1.5 lossless serialized odd-checkpoint early exit certificate for ``P``.

    At odd checkpoint ``k`` preceding even checkpoint ``k+1 <= horizon`` (when ``P`` has not yet
    decided by ``k-1``):
      - Certifies early accept iff ``w1 > w2 + 1.0 + gap_eps`` (covering seen rivals and unseen
        candidates) AND ``w1 / (k + 1 + m) >= tau`` (forces ``k+1`` accept regardless of trace ``k+1``).
      - Certifies early reject iff ``(w1 + H - k) / (H + m) < tau - prune_eps``.
    Asserts 0 ``(accepted, canonical_answer, correct)`` mismatches against even-checkpoint ``P``.
    """
    base_p = evaluate_policy_grid_p0(
        paths,
        scores_list,
        even_checkpoints,
        horizon,
        taus,
        "P",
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

    p_acc = base_p["acc"]
    p_corr = base_p["corr"]
    p_tok = base_p["tok"]
    p_exit = base_p["exit_k"]
    p_ans = base_p["ans"]

    n_tau, n_prob = p_acc.shape
    odd_acc = p_acc.copy()
    odd_corr = p_corr.copy()
    odd_tok = p_tok.copy()
    odd_exit = p_exit.copy()
    odd_ans: list[list[str | None]] = [list(row) for row in p_ans]
    odd_cost = base_p["cost"].copy() if "cost" in base_p else None

    odd_accept_mask = np.zeros((n_tau, n_prob), dtype=bool)
    odd_reject_mask = np.zeros((n_tau, n_prob), dtype=bool)
    h_denom = float(horizon) + float(shrink_m)

    for t_i, tau_val in enumerate(taus):
        tau = float(tau_val)
        for p_i in range(n_prob):
            orig_k = int(p_exit[t_i, p_i])
            st_map = odd_states[p_i]
            for k_odd in odd_checkpoints:
                if orig_k <= k_odd:
                    break
                st = st_map[k_odd]
                next_denom = float(k_odd + 1) + float(shrink_m)
                can_acc = bool(
                    st.leader is not None
                    and (st.w1 - st.w2) > (1.0 + float(gap_eps))
                    and (st.w1 / next_denom) >= tau
                )
                can_rej = bool(((st.w1 + float(horizon - k_odd)) / h_denom) < (tau - float(prune_eps)))
                if can_acc and can_rej:
                    raise AssertionError(
                        f"Odd-layer certificate contradiction at k={k_odd}, tau={tau}, p_i={p_i}"
                    )
                if not (can_acc or can_rej):
                    continue

                new_acc = can_acc
                new_ans = st.leader if can_acc else None
                new_corr = grader.is_correct(p_i, new_ans, k_odd) if new_acc else False
                if (new_acc, new_ans, new_corr) != (
                    bool(p_acc[t_i, p_i]),
                    p_ans[t_i][p_i],
                    bool(p_corr[t_i, p_i]),
                ):
                    raise AssertionError(
                        f"Odd-layer invariance violation at k={k_odd}, tau={tau}, p_i={p_i}: "
                        f"odd={(new_acc, new_ans, new_corr)} != even={(bool(p_acc[t_i, p_i]), p_ans[t_i][p_i], bool(p_corr[t_i, p_i]))}"
                    )
                if float(st.cum_tokens) > float(p_tok[t_i, p_i]) + 1e-12:
                    raise AssertionError(f"Odd-layer increased tokens at k={k_odd}, p_i={p_i}")

                odd_exit[t_i, p_i] = int(k_odd)
                odd_tok[t_i, p_i] = float(st.cum_tokens)
                odd_acc[t_i, p_i] = new_acc
                odd_corr[t_i, p_i] = new_corr
                odd_ans[t_i][p_i] = new_ans
                if odd_cost is not None:
                    odd_cost[t_i, p_i] = float(st.cum_usd)
                if can_acc:
                    odd_accept_mask[t_i, p_i] = True
                else:
                    odd_reject_mask[t_i, p_i] = True
                break

    fired_mask = odd_accept_mask | odd_reject_mask
    return {
        "policy": "Odd8",
        "acc": odd_acc,
        "corr": odd_corr,
        "tok": odd_tok,
        "exit_k": odd_exit,
        "ans": odd_ans,
        **({"cost": odd_cost} if odd_cost is not None else {}),
        "base_p": base_p,
        "odd_accept_mask": odd_accept_mask,
        "odd_reject_mask": odd_reject_mask,
        "integrity": {
            "arm_threshold_pairs": int(p_acc.size),
            "certified_exits": int(np.sum(fired_mask)),
            "odd_accept_exits": int(np.sum(odd_accept_mask)),
            "odd_reject_exits": int(np.sum(odd_reject_mask)),
            "saved_calls": int(np.sum(p_exit - odd_exit)),
            "output_mismatches": 0,
        },
    }


def evaluate_f2r_p0(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    gids: Sequence[str],
    scores_list: Sequence[Sequence[float]],
    taus: Sequence[float],
    *,
    m_repeat: int = 2,
    horizon: int = 8,
    batch_size: int = 2,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    pids: Sequence[str] | None = None,
    refs: Sequence[str | None] | None = None,
    needs_audit_policy: str = "keep_orig",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Evaluate causal ``F2R`` (first-to-repeat) stopping with LTT score overlay under P0 grading.

    Stops at the first valid trace index ``k <= horizon`` where some cluster count reaches
    ``m_repeat``, otherwise uses seeded plurality tie-break at ``horizon``. Charges
    ``k + (k % batch_size)`` when ``batch_size > 1`` without letting unread in-flight traces
    alter the stopping decision.
    """
    if m_repeat < 1:
        raise ValueError(f"m_repeat must be >= 1, got {m_repeat}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    n_prob = len(paths)
    has = np.zeros(n_prob, dtype=bool)
    base_corr = np.zeros(n_prob, dtype=bool)
    conf_score = np.zeros(n_prob, dtype=np.float64)
    billed_tok = np.zeros(n_prob, dtype=np.float64)
    billed_k = np.zeros(n_prob, dtype=np.int32)
    decision_k = np.zeros(n_prob, dtype=np.int32)
    chosen_answers: list[str | None] = [None] * n_prob
    billed_cost = np.zeros(n_prob, dtype=np.float64) if trace_cost_fn is not None else None

    no_repeat = 0
    odd_hits = 0
    mixed_winning_labels = 0

    for p_i, (seq, gid, ws) in enumerate(zip(paths, gids, scores_list, strict=True)):
        seq_h = seq[:horizon]
        ws_h = ws[:horizon]
        canons_h = _prefix_canons(seq_h, cluster_mode=cluster_mode, angle_mode=angle_mode)

        freq: Counter[str] = Counter()
        cluster_w: dict[str, float] = {}
        cluster_labels: dict[str, list[bool]] = {}
        chosen: str | None = None
        stop_k = horizon

        for k, (tr, c, w) in enumerate(zip(seq_h, canons_h, ws_h, strict=True), start=1):
            valid = c is not None and (not _is_truncated_trace(tr)) and (not tr.get("skip_prm"))
            if not valid or c is None:
                continue
            freq[c] += 1
            cluster_w[c] = cluster_w.get(c, 0.0) + float(w)
            cluster_labels.setdefault(c, []).append(bool(tr.get("correct")))
            if freq[c] == m_repeat:
                chosen = c
                stop_k = k
                break

        if chosen is None:
            no_repeat += 1
            stop_k = horizon
            if freq:
                top_n = max(freq.values())
                ties = [c for c, cnt in freq.items() if cnt == top_n]
                seed = hashlib.sha256(f"f2r-20261215-{gid}".encode()).hexdigest()
                chosen = random.Random(seed).choice(ties)
        elif stop_k % 2 == 1:
            odd_hits += 1

        if _prefix_canons(seq_h[:stop_k], cluster_mode=cluster_mode, angle_mode=angle_mode) != canons_h[:stop_k]:
            raise AssertionError(f"Prefix clustering violated causality at stop_k={stop_k} for p_i={p_i}")

        rem = stop_k % batch_size
        charged_k = stop_k if rem == 0 else min(horizon, stop_k + (batch_size - rem))
        if chosen is not None and len(set(cluster_labels.get(chosen, []))) > 1:
            mixed_winning_labels += 1

        pid_val = pids[p_i] if pids is not None else str(seq_h[0].get("problem_id") or f"p_{p_i}")
        ref_val = refs[p_i] if refs is not None else None
        is_ok = (
            grade_canonical_submission(
                pid_val,
                chosen,
                ref_val,
                seq_h[:stop_k],
                canons_h[:stop_k],
                cluster_mode=cluster_mode,
                angle_mode=angle_mode,
                needs_audit_policy=needs_audit_policy,
            )
            if chosen is not None
            else False
        )
        has[p_i] = chosen is not None
        base_corr[p_i] = is_ok
        conf_score[p_i] = (cluster_w.get(chosen, 0.0) / float(stop_k + 1)) if chosen is not None else 0.0
        decision_k[p_i] = int(stop_k)
        billed_k[p_i] = int(charged_k)
        billed_tok[p_i] = float(sum(int(t.get("total_tokens", 0)) for t in seq_h[:charged_k]))
        chosen_answers[p_i] = chosen
        if billed_cost is not None and trace_cost_fn is not None:
            billed_cost[p_i] = float(sum(float(trace_cost_fn(t)) for t in seq_h[:charged_k]))

    tau_col = np.asarray(taus, dtype=np.float64)[:, None]
    acc = has[None, :] & (conf_score[None, :] >= tau_col)
    corr = acc & base_corr[None, :]
    tok = np.broadcast_to(billed_tok[None, :], acc.shape).copy()
    exit_k = np.broadcast_to(billed_k[None, :], acc.shape).copy()
    ans: list[list[str | None]] = [
        [chosen_answers[p_i] if acc[t_i, p_i] else None for p_i in range(n_prob)]
        for t_i in range(len(taus))
    ]
    out: dict[str, Any] = {
        "policy": f"F2R{m_repeat}_LTT",
        "acc": acc,
        "corr": corr,
        "tok": tok,
        "exit_k": exit_k,
        "ans": ans,
        "decision_k": decision_k,
        "meta": {
            "m_repeat": m_repeat,
            "batch_size": batch_size,
            "unfiltered_y": int(np.sum(base_corr)),
            "unfiltered_accepted": int(np.sum(has)),
            "mean_K_billed": float(np.mean(billed_k)),
            "mean_K_decision": float(np.mean(decision_k)),
            "cap_without_repeat": int(no_repeat),
            "odd_hit_count": int(odd_hits),
            "mixed_winning_labels": int(mixed_winning_labels),
        },
    }
    if billed_cost is not None:
        out["cost"] = np.broadcast_to(billed_cost[None, :], acc.shape).copy()
    return out


@lru_cache(maxsize=8192)
def _asc_dirichlet_pmax(sorted_counts: tuple[int, ...], n_mc: int = 4000, seed: int = 42) -> float:
    if not sorted_counts:
        return 0.0
    if len(sorted_counts) == 1:
        alpha = np.asarray([sorted_counts[0] + 1.0, 1.0], dtype=np.float64)
        draws = np.random.default_rng(seed).dirichlet(alpha, size=n_mc)
        return float(np.mean(draws[:, 0] > draws[:, 1]))
    alpha = np.asarray([c + 1.0 for c in sorted_counts], dtype=np.float64)
    draws = np.random.default_rng(seed).dirichlet(alpha, size=n_mc)
    return float(np.mean(draws[:, 0] > np.max(draws[:, 1:], axis=1)))


def evaluate_modern_baselines_p0(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    checkpoints: tuple[int, ...],
    taus: Sequence[float],
    *,
    horizon: int = 8,
    shrink_m: float = 1.0,
    esc_window: int = 2,
    asc_p_stop: float = 0.95,
    reas_thresh: float = 0.72,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    pids: Sequence[str] | None = None,
    refs: Sequence[str | None] | None = None,
    needs_audit_policy: str = "keep_orig",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute P0-compliant canonical-graded ``ASC_LTT``, ``ESC_LTT``, ``ReASC_LTT``, and ``DualThr_LTT``."""
    n_prob = len(paths)
    n_tau = len(taus)
    u_max = float(horizon) / (float(horizon) + float(shrink_m))
    hi_vals = np.round(np.linspace(0.20 * u_max, 0.98 * u_max, 8), 6)
    lo_vals = np.round(np.linspace(0.0, 0.45 * u_max, 5), 6)
    dual_pairs = [(float(hi), float(min(float(lo), float(hi) - 1e-4))) for hi in hi_vals for lo in lo_vals]
    n_dual = len(dual_pairs)

    static_specs = ("ESC_LTT", "ASC_LTT", "ReASC_LTT")
    static_raw: dict[str, dict[str, Any]] = {
        nm: {
            "has": np.zeros(n_prob, dtype=bool),
            "corr": np.zeros(n_prob, dtype=bool),
            "conf": np.zeros(n_prob, dtype=np.float64),
            "tok": np.zeros(n_prob, dtype=np.float64),
            "k_end": np.full(n_prob, horizon, dtype=np.int32),
            "ans": [None] * n_prob,
            **({"cost": np.zeros(n_prob, dtype=np.float64)} if trace_cost_fn is not None else {}),
        }
        for nm in static_specs
    }

    dual_acc = np.zeros((n_dual, n_prob), dtype=bool)
    dual_corr = np.zeros((n_dual, n_prob), dtype=bool)
    dual_tok = np.zeros((n_dual, n_prob), dtype=np.float64)
    dual_exit = np.zeros((n_dual, n_prob), dtype=np.int32)
    dual_ans: list[list[str | None]] = [[None] * n_prob for _ in range(n_dual)]
    dual_cost = np.zeros((n_dual, n_prob), dtype=np.float64) if trace_cost_fn is not None else None

    for p_i, (seq, ws) in enumerate(zip(paths, scores_list, strict=True)):
        seq_h = seq[:horizon]
        ws_h = ws[:horizon]
        canons_h = _prefix_canons(seq_h, cluster_mode=cluster_mode, angle_mode=angle_mode)
        cum_toks = np.cumsum([int(t.get("total_tokens", 0)) for t in seq_h], dtype=np.float64)
        cum_costs = (
            np.cumsum([float(trace_cost_fn(t)) for t in seq_h], dtype=np.float64)
            if trace_cost_fn is not None
            else None
        )
        pid_val = pids[p_i] if pids is not None else str(seq_h[0].get("problem_id") or f"p_{p_i}")
        ref_val = refs[p_i] if refs is not None else None

        cp_info: dict[int, tuple[str | None, float, float, float, float]] = {}
        cp_correct: dict[int, bool] = {}
        for k in checkpoints:
            masses, leader, w1 = _cluster_masses_causal(
                seq_h[:k], canons_h[:k], ws_h[:k], cluster_mode=cluster_mode
            )
            _ = masses
            s_shrunk = float(w1) / (float(k) + float(shrink_m))
            c_val = float(cum_costs[k - 1]) if cum_costs is not None else float(cum_toks[k - 1])
            cp_info[k] = (leader, float(w1), s_shrunk, float(cum_toks[k - 1]), c_val)
            cp_correct[k] = (
                grade_canonical_submission(
                    pid_val,
                    leader,
                    ref_val,
                    seq_h[:k],
                    canons_h[:k],
                    cluster_mode=cluster_mode,
                    angle_mode=angle_mode,
                    needs_audit_policy=needs_audit_policy,
                )
                if leader is not None
                else False
            )

        # 1) ESC_LTT
        esc_k = horizon
        for k in range(esc_window, horizon + 1, max(1, esc_window)):
            win_seq = seq_h[k - esc_window : k]
            win_c = _prefix_canons(win_seq, cluster_mode=cluster_mode, angle_mode=angle_mode)
            valid_c = [
                c
                for t, c in zip(win_seq, win_c, strict=True)
                if (not (_is_truncated_trace(t) if cluster_mode == "v2_online" else bool(t.get("is_length_truncated"))))
                and (c is not None)
            ]
            if len(valid_c) == esc_window and len(set(valid_c)) == 1:
                esc_k = k
                break
        if esc_k not in cp_info:
            _, leader_e, w1_e = _cluster_masses_causal(
                seq_h[:esc_k], canons_h[:esc_k], ws_h[:esc_k], cluster_mode=cluster_mode
            )
            s_e = float(w1_e) / (float(esc_k) + float(shrink_m))
            tok_e = float(cum_toks[esc_k - 1])
            c_e = float(cum_costs[esc_k - 1]) if cum_costs is not None else tok_e
            corr_e = (
                grade_canonical_submission(
                    pid_val,
                    leader_e,
                    ref_val,
                    seq_h[:esc_k],
                    canons_h[:esc_k],
                    cluster_mode=cluster_mode,
                    angle_mode=angle_mode,
                    needs_audit_policy=needs_audit_policy,
                )
                if leader_e is not None
                else False
            )
        else:
            leader_e, _, s_e, tok_e, c_e = cp_info[esc_k]
            corr_e = cp_correct[esc_k]
        static_raw["ESC_LTT"]["has"][p_i] = leader_e is not None
        static_raw["ESC_LTT"]["corr"][p_i] = corr_e
        static_raw["ESC_LTT"]["conf"][p_i] = s_e
        static_raw["ESC_LTT"]["tok"][p_i] = tok_e
        static_raw["ESC_LTT"]["k_end"][p_i] = esc_k
        static_raw["ESC_LTT"]["ans"][p_i] = leader_e
        if "cost" in static_raw["ESC_LTT"]:
            static_raw["ESC_LTT"]["cost"][p_i] = c_e

        # 2) ASC_LTT
        asc_k = horizon
        for k in checkpoints:
            valid_c = [
                str(c)
                for t, c in zip(seq_h[:k], canons_h[:k], strict=True)
                if (not (_is_truncated_trace(t) if cluster_mode == "v2_online" else bool(t.get("is_length_truncated"))))
                and (c is not None)
            ]
            if valid_c:
                cnts = Counter(valid_c)
                if _asc_dirichlet_pmax(tuple(sorted(cnts.values(), reverse=True))) >= asc_p_stop:
                    asc_k = k
                    break
        leader_a, _, s_a, tok_a, c_a = cp_info[asc_k]
        static_raw["ASC_LTT"]["has"][p_i] = leader_a is not None
        static_raw["ASC_LTT"]["corr"][p_i] = cp_correct[asc_k]
        static_raw["ASC_LTT"]["conf"][p_i] = s_a
        static_raw["ASC_LTT"]["tok"][p_i] = tok_a
        static_raw["ASC_LTT"]["k_end"][p_i] = asc_k
        static_raw["ASC_LTT"]["ans"][p_i] = leader_a
        if "cost" in static_raw["ASC_LTT"]:
            static_raw["ASC_LTT"]["cost"][p_i] = c_a

        # 3) ReASC_LTT
        reas_k = horizon
        for k in checkpoints:
            leader_k, _, s_shr, _, _ = cp_info[k]
            w_by_c: dict[str, float] = {}
            w_tot = 0.0
            for t, c, w in zip(seq_h[:k], canons_h[:k], ws_h[:k], strict=True):
                trunc = _is_truncated_trace(t) if cluster_mode == "v2_online" else bool(t.get("is_length_truncated"))
                if (not trunc) and (c is not None) and (not t.get("skip_prm")):
                    w_by_c[c] = w_by_c.get(c, 0.0) + float(w)
                    w_tot += float(w)
            lead_w = max(w_by_c.values(), default=0.0)
            conc = lead_w / max(1.0, w_tot + 0.5)
            mean_win = lead_w / max(1, sum(1 for c in canons_h[:k] if c is not None))
            if leader_k is not None and min(conc, mean_win) >= reas_thresh and s_shr >= 0.40:
                reas_k = k
                break
        leader_r, _, s_r, tok_r, c_r = cp_info[reas_k]
        static_raw["ReASC_LTT"]["has"][p_i] = leader_r is not None
        static_raw["ReASC_LTT"]["corr"][p_i] = cp_correct[reas_k]
        static_raw["ReASC_LTT"]["conf"][p_i] = s_r
        static_raw["ReASC_LTT"]["tok"][p_i] = tok_r
        static_raw["ReASC_LTT"]["k_end"][p_i] = reas_k
        static_raw["ReASC_LTT"]["ans"][p_i] = leader_r
        if "cost" in static_raw["ReASC_LTT"]:
            static_raw["ReASC_LTT"]["cost"][p_i] = c_r

        # 4) DualThr_LTT
        for d_idx, (t_hi, t_lo) in enumerate(dual_pairs):
            decided = False
            for t_idx, k in enumerate(checkpoints):
                leader_d, _, s_d, tok_d, c_d = cp_info[k]
                is_last = t_idx == len(checkpoints) - 1
                if leader_d is not None and s_d >= t_hi:
                    dual_acc[d_idx, p_i] = True
                    dual_corr[d_idx, p_i] = cp_correct[k]
                    dual_tok[d_idx, p_i] = tok_d
                    dual_exit[d_idx, p_i] = k
                    dual_ans[d_idx][p_i] = leader_d
                    if dual_cost is not None:
                        dual_cost[d_idx, p_i] = c_d
                    decided = True
                    break
                if (not is_last) and (s_d < t_lo):
                    dual_acc[d_idx, p_i] = False
                    dual_corr[d_idx, p_i] = False
                    dual_tok[d_idx, p_i] = tok_d
                    dual_exit[d_idx, p_i] = k
                    if dual_cost is not None:
                        dual_cost[d_idx, p_i] = c_d
                    decided = True
                    break
            if not decided:
                last_k = checkpoints[-1]
                _, _, _, tok_last, c_last = cp_info[last_k]
                dual_acc[d_idx, p_i] = False
                dual_corr[d_idx, p_i] = False
                dual_tok[d_idx, p_i] = tok_last
                dual_exit[d_idx, p_i] = last_k
                if dual_cost is not None:
                    dual_cost[d_idx, p_i] = c_last

    tau_col = np.asarray(taus, dtype=np.float64)[:, None]
    out: dict[str, dict[str, Any]] = {}
    for nm in static_specs:
        raw = static_raw[nm]
        acc = raw["has"][None, :] & (raw["conf"][None, :] >= tau_col)
        corr = acc & raw["corr"][None, :]
        tok = np.broadcast_to(raw["tok"][None, :], acc.shape).copy()
        exit_k = np.broadcast_to(raw["k_end"][None, :], acc.shape).copy()
        ans = [
            [raw["ans"][p_i] if acc[t_i, p_i] else None for p_i in range(n_prob)]
            for t_i in range(n_tau)
        ]
        out[nm] = {
            "policy": nm,
            "acc": acc,
            "corr": corr,
            "tok": tok,
            "exit_k": exit_k,
            "ans": ans,
            **(
                {"cost": np.broadcast_to(raw["cost"][None, :], acc.shape).copy()}
                if "cost" in raw
                else {}
            ),
        }

    out["DualThr_LTT"] = {
        "policy": "DualThr_LTT",
        "acc": dual_acc,
        "corr": dual_corr,
        "tok": dual_tok,
        "exit_k": dual_exit,
        "ans": dual_ans,
        "pairs": np.asarray(dual_pairs, dtype=np.float64),
        "n_hypotheses": n_dual,
        **({"cost": dual_cost} if dual_cost is not None else {}),
    }
    return out


def verify_one_step_stability_prefix(
    prefix: PrefixState,
    tau: float,
    *,
    het_tier1_agree: bool = True,
    shrink_m: float = 1.0,
    gap_eps: float = STABLE_GAP_EPS,
    denom_eps: float = 0.0,
    prune_eps: float = PRUNE_EPS,
) -> dict[str, Any]:
    """Verify exact 1-step stability of ``S`` on a ``PrefixState`` over worst-case additions."""
    pol = PolicySpec("S", (prefix.k, prefix.horizon), prefix.horizon, het_tier1_agree=het_tier1_agree, shrink_m=shrink_m)
    cfg = DecisionConfig(tau=float(tau), prune_eps=prune_eps, gap_eps=gap_eps, denom_eps=denom_eps)
    dec = decide(prefix, pol, cfg)
    if dec.action != "accept" or prefix.k >= prefix.horizon:
        return {"checked": False, "early_accepted": False, "stable": True, "violations": []}

    leader = prefix.leader
    assert leader is not None
    cands: list[str] = [leader]
    if prefix.runner_up is not None and prefix.runner_up != leader:
        cands.append(prefix.runner_up)
    cands.append("__UNSEEN_ADVERSARY__")

    violations: list[dict[str, Any]] = []
    next_denom = float(prefix.k + 1) + float(shrink_m)
    for add_cand in cands:
        for add_w in (0.0, 0.5, 1.0):
            new_masses = dict(prefix.masses)
            new_masses[add_cand] = new_masses.get(add_cand, 0.0) + add_w
            new_leader = max(new_masses, key=lambda ans: new_masses[ans])
            new_w1 = float(new_masses[new_leader])
            new_score = new_w1 / next_denom
            if new_leader != leader or new_score < float(tau):
                violations.append(
                    {
                        "add_cand": add_cand,
                        "add_w": add_w,
                        "new_leader": new_leader,
                        "new_score": new_score,
                        "tau": float(tau),
                    }
                )
    return {
        "checked": True,
        "early_accepted": True,
        "stable": len(violations) == 0,
        "violations": violations,
    }


def build_two_step_flip_counterexample() -> dict[str, Any]:
    """Construct an explicit minimal H=4 counterexample proving S's guarantee is strictly 1-step."""
    traces = [
        {"problem_id": "two_step_ce", "question_group_id": "g_two_step", "side": "A", "sample_idx": 0, "trace_key": "A|ce|0", "extracted_answer": "42", "correct": True, "total_tokens": 100, "is_length_truncated": False, "skip_prm": False},
        {"problem_id": "two_step_ce", "question_group_id": "g_two_step", "side": "B", "sample_idx": 0, "trace_key": "B|ce|0", "extracted_answer": "42", "correct": True, "total_tokens": 100, "is_length_truncated": False, "skip_prm": False},
        {"problem_id": "two_step_ce", "question_group_id": "g_two_step", "side": "A", "sample_idx": 1, "trace_key": "A|ce|1", "extracted_answer": "99", "correct": False, "total_tokens": 100, "is_length_truncated": False, "skip_prm": False},
        {"problem_id": "two_step_ce", "question_group_id": "g_two_step", "side": "B", "sample_idx": 1, "trace_key": "B|ce|1", "extracted_answer": "99", "correct": False, "total_tokens": 100, "is_length_truncated": False, "skip_prm": False},
    ]
    weights = [0.95, 0.95, 1.0, 1.0]
    tau = 0.40
    st_k2 = build_prefix_state(traces[:2], weights[:2], horizon=4)
    st_k3 = build_prefix_state(traces[:3], weights[:3], horizon=4)
    st_k4 = build_prefix_state(traces[:4], weights[:4], horizon=4)
    dec_s_k2 = decide(st_k2, PolicySpec("S", (2, 4), 4), DecisionConfig(tau=tau))
    dec_full_k4 = decide(st_k4, PolicySpec("Full", (2, 4), 4), DecisionConfig(tau=tau))
    return {
        "traces": traces,
        "weights": weights,
        "tau": tau,
        "s_k2_decision": dec_s_k2,
        "k3_leader_after_1_step": st_k3.leader,
        "k4_leader_after_2_steps": st_k4.leader,
        "full_k4_decision": dec_full_k4,
    }
