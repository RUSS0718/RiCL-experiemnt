"""External strong baseline implementations and protocol audits for Issue #85 (Layer 3 / B1 & P1.4).

Separates native paper specifications from PACT/LTT adaptations cleanly and enforces
identical prefix-causal clustering and direct canonical grading across every baseline.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .baselines_p1 import (
    _cluster_masses_causal,
    _is_truncated_trace,
    _prefix_canons,
    _SubmissionGrader,
    evaluate_f2r_p0,
    evaluate_modern_baselines_p0,
    precompute_prefix_grid_states,
)
from .certification import LTT_DELTA, calibrate_ltt_arm_p0
from .policy_engine import PRUNE_EPS, PrefixState, _is_winner_locked

CANDIDATE_MIXTURE_WEIGHTS_H8: tuple[tuple[float, float, float, float], ...] = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
    (0.5, 0.5, 0.0, 0.0),
    (0.5, 0.0, 0.5, 0.0),
    (0.4, 0.0, 0.0, 0.6),
    (0.0, 0.7, 0.3, 0.0),
    (0.0, 0.5, 0.5, 0.0),
    (0.0, 0.7, 0.0, 0.3),
    (0.0, 0.5, 0.0, 0.5),
    (0.0, 0.3, 0.0, 0.7),
    (0.0, 0.0, 0.5, 0.5),
    (0.25, 0.25, 0.25, 0.25),
    (0.2, 0.4, 0.2, 0.2),
    (0.3, 0.4, 0.2, 0.1),
    (0.1, 0.5, 0.2, 0.2),
    (0.1, 0.2, 0.4, 0.3),
    (0.1, 0.2, 0.2, 0.5),
)


def evaluate_f2r_native_p0(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    gids: Sequence[str],
    scores_list: Sequence[Sequence[float]],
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
    """Native ``F2R`` (arXiv:2612.08857) without LTT PRM filtering."""
    res = evaluate_f2r_p0(
        paths,
        gids,
        scores_list,
        (0.0,),
        m_repeat=m_repeat,
        horizon=horizon,
        batch_size=batch_size,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
        pids=pids,
        refs=refs,
        needs_audit_policy=needs_audit_policy,
        trace_cost_fn=trace_cost_fn,
    )
    out: dict[str, Any] = {
        "policy": f"F2R{m_repeat}_native",
        "acc": res["acc"][0].copy(),
        "corr": res["corr"][0].copy(),
        "tok": res["tok"][0].copy(),
        "exit_k": res["exit_k"][0].copy(),
        "decision_k": res["decision_k"].copy(),
        "ans": list(res["ans"][0]),
        "meta": dict(res["meta"]),
    }
    if "cost" in res:
        out["cost"] = res["cost"][0].copy()
    return out


def evaluate_reas_native_k1_p0(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    taus: Sequence[float],
    *,
    horizon: int = 8,
    k1_thresh: float = 0.90,
    reas_thresh: float = 0.72,
    shrink_m: float = 1.0,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    pids: Sequence[str] | None = None,
    refs: Sequence[str | None] | None = None,
    needs_audit_policy: str = "keep_orig",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Native two-stage ``ReASC`` (ACL 2026 Findings 1085) allowing ``k=1`` high-confidence exit.

    Includes all trace-1 confidence/PRM extraction tokens cleanly and returns both the
    unfiltered ``ReASC_native_k1`` vectors and the Fixed40-overlay ``ReASC_native_k1_LTT``
    tensors for direct comparison against unified ``k=2..H`` ``ReASC_LTT``.
    """
    n_prob = len(paths)
    n_tau = len(taus)
    has = np.zeros(n_prob, dtype=bool)
    base_corr = np.zeros(n_prob, dtype=bool)
    conf_vec = np.zeros(n_prob, dtype=np.float64)
    tok_vec = np.zeros(n_prob, dtype=np.float64)
    exit_vec = np.full(n_prob, horizon, dtype=np.int32)
    ans_vec: list[str | None] = [None] * n_prob
    cost_vec = np.zeros(n_prob, dtype=np.float64) if trace_cost_fn is not None else None
    canons_by_prob = [
        _prefix_canons(seq[:horizon], cluster_mode=cluster_mode, angle_mode=angle_mode)
        for seq in paths
    ]
    grader = _SubmissionGrader(
        paths,
        canons_by_prob,
        pids=pids,
        refs=refs,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
        needs_audit_policy=needs_audit_policy,
    )
    k1_exits = 0

    for p_i, (seq, ws, canons_h) in enumerate(zip(paths, scores_list, canons_by_prob, strict=True)):
        seq_h = seq[:horizon]
        ws_h = ws[:horizon]
        cum_toks = np.cumsum([int(t.get("total_tokens", 0)) for t in seq_h], dtype=np.float64)
        cum_costs = (
            np.cumsum([float(trace_cost_fn(t)) for t in seq_h], dtype=np.float64)
            if trace_cost_fn is not None
            else None
        )

        stop_k = horizon
        chosen_leader: str | None = None
        chosen_conf = 0.0

        # Stage 1 (k = 1 single-trace high-confidence exit)
        tr0 = seq_h[0]
        c0 = canons_h[0]
        w0 = float(ws_h[0])
        valid0 = c0 is not None and (not _is_truncated_trace(tr0)) and (not tr0.get("skip_prm"))
        if valid0 and w0 >= float(k1_thresh):
            stop_k = 1
            chosen_leader = c0
            chosen_conf = w0 / (1.0 + float(shrink_m))
            k1_exits += 1
        else:
            # Stage 2 (k = 2..horizon verifier-weighted concentration stopping)
            for k in range(2, horizon + 1):
                masses, leader_k, w1_k = _cluster_masses_causal(
                    seq_h[:k], canons_h[:k], ws_h[:k], cluster_mode=cluster_mode
                )
                w_tot = float(sum(masses.values()))
                conc = float(w1_k) / max(1.0, w_tot + 0.5)
                n_nonempty = sum(
                    1
                    for t, c in zip(seq_h[:k], canons_h[:k], strict=True)
                    if c is not None and (not _is_truncated_trace(t)) and (not t.get("skip_prm"))
                )
                mean_win = float(w1_k) / max(1, n_nonempty)
                s_shr = float(w1_k) / (float(k) + float(shrink_m))
                if leader_k is not None and min(conc, mean_win) >= float(reas_thresh) and s_shr >= 0.40:
                    stop_k = k
                    chosen_leader = leader_k
                    chosen_conf = s_shr
                    break
            else:
                stop_k = horizon
                _, leader_h, w1_h = _cluster_masses_causal(
                    seq_h, canons_h, ws_h, cluster_mode=cluster_mode
                )
                chosen_leader = leader_h
                chosen_conf = float(w1_h) / (float(horizon) + float(shrink_m))

        if _prefix_canons(seq_h[:stop_k], cluster_mode=cluster_mode, angle_mode=angle_mode) != canons_h[:stop_k]:
            raise AssertionError(f"ReASC_native_k1 causality check failed at stop_k={stop_k}")

        is_ok = grader.is_correct(p_i, chosen_leader, stop_k) if chosen_leader is not None else False
        has[p_i] = chosen_leader is not None
        base_corr[p_i] = is_ok
        conf_vec[p_i] = chosen_conf
        tok_vec[p_i] = float(cum_toks[stop_k - 1])
        exit_vec[p_i] = int(stop_k)
        ans_vec[p_i] = chosen_leader
        if cost_vec is not None and cum_costs is not None:
            cost_vec[p_i] = float(cum_costs[stop_k - 1])

    tau_col = np.asarray(taus, dtype=np.float64)[:, None]
    acc = has[None, :] & (conf_vec[None, :] >= tau_col)
    corr = acc & base_corr[None, :]
    tok = np.broadcast_to(tok_vec[None, :], acc.shape).copy()
    exit_k = np.broadcast_to(exit_vec[None, :], acc.shape).copy()
    ans = [
        [ans_vec[p_i] if acc[t_i, p_i] else None for p_i in range(n_prob)]
        for t_i in range(n_tau)
    ]
    ltt_dict: dict[str, Any] = {
        "policy": "ReASC_native_k1_LTT",
        "acc": acc,
        "corr": corr,
        "tok": tok,
        "exit_k": exit_k,
        "ans": ans,
        "k1_exit_count": k1_exits,
    }
    unfiltered_dict: dict[str, Any] = {
        "policy": "ReASC_native_k1",
        "acc": has,
        "corr": base_corr,
        "tok": tok_vec,
        "exit_k": exit_vec,
        "ans": ans_vec,
        "k1_exit_count": k1_exits,
    }
    if cost_vec is not None:
        ltt_dict["cost"] = np.broadcast_to(cost_vec[None, :], acc.shape).copy()
        unfiltered_dict["cost"] = cost_vec
    return {"unfiltered": unfiltered_dict, "ltt": ltt_dict}


def audit_case_logprobs_availability(
    cohorts: Mapping[str, Mapping[str, Any]],
    *,
    devmath_cohorts: Sequence[str] = (
        "Hard-201",
        "fresh2025",
        "BlindDeepMath-100",
        "Blind2026-90",
        "P1_Blind120",
        "B1_New140",
    ),
) -> dict[str, Any]:
    """Audit cached cohorts for token ``logprobs`` required by CASE (EMNLP 2026 Findings 1983)."""
    lp_keys = ("logprobs", "token_logprobs", "top_logprobs", "choice_logprobs")
    per_cohort: dict[str, Any] = {}
    any_has_lp = False
    for cname, ds in cohorts.items():
        pids = ds.get("pids", [])
        fam_a = ds.get("fam_a", {})
        fam_b = ds.get("fam_b", {})
        has_lp = False
        for pid in pids:
            for tr in [*fam_a.get(pid, []), *fam_b.get(pid, [])]:
                if any(tr.get(k) is not None for k in lp_keys):
                    has_lp = True
                    break
            if has_lp:
                break
        any_has_lp = any_has_lp or has_lp
        per_cohort[str(cname)] = {
            "n_problems": len(pids),
            "in_devmath711": str(cname) in devmath_cohorts,
            "has_logprobs": has_lp,
        }
    return {
        "method": "CASE",
        "citation": "EMNLP 2026 Findings 1983",
        "n_cohorts_audited": len(per_cohort),
        "has_logprobs": any_has_lp,
        "missing_fields": ["logprobs", "token_logprobs", "top_logprobs"],
        "per_cohort_has_logprobs": per_cohort,
        "comparable_scope": (
            "comparable_on_cached_traces" if any_has_lp else "unrunnable_on_cached_reasoning_traces"
        ),
        "open_weight_repro_plan": (
            "Probe provider API logprobs field first; for external CASE reproduction without disturbing "
            "reserved confirmation pools, pair an open-weight model exposing token logprobs via vLLM/OpenAI client."
        ),
    }


def evaluate_conformal_thinking_p0(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    checkpoints: tuple[int, ...],
    taus: Sequence[float],
    *,
    horizon: int = 8,
    shrink_m: float = 1.0,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    pids: Sequence[str] | None = None,
    refs: Sequence[str | None] | None = None,
    needs_audit_policy: str = "keep_orig",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Build dual-threshold stopping tensors for ConformalThinking (ICML 2026 / PMLR v306) comparison."""
    mod = evaluate_modern_baselines_p0(
        paths,
        scores_list,
        checkpoints,
        taus,
        horizon=horizon,
        shrink_m=shrink_m,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
        pids=pids,
        refs=refs,
        needs_audit_policy=needs_audit_policy,
        trace_cost_fn=trace_cost_fn,
    )
    dual = dict(mod["DualThr_LTT"])
    dual["policy"] = "DualThr_CT_Grid"
    return dual


def calibrate_conformal_thinking_split(
    ct_tensor: Mapping[str, Any],
    cal_pos: np.ndarray,
    eval_pos: np.ndarray,
    *,
    alpha: float = 0.15,
    budget_cap: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Calibrate ConformalThinking separately under selective risk and marginal miscoverage error."""
    n_hyp = int(ct_tensor.get("n_hypotheses", ct_tensor["acc"].shape[0]))
    acc = ct_tensor["acc"]
    corr = ct_tensor["corr"]
    tok = ct_tensor["tok"]

    sel_res = calibrate_ltt_arm_p0(
        acc[:, cal_pos],
        corr[:, cal_pos],
        tok[:, cal_pos],
        acc[:, eval_pos],
        corr[:, eval_pos],
        tok[:, eval_pos],
        (alpha,),
        n_hypotheses=n_hyp,
        delta=LTT_DELTA,
        budget_cap=budget_cap,
        free_uncertified=True,
        risk_mode="selective",
    )[float(alpha)]

    marg_res = calibrate_ltt_arm_p0(
        acc[:, cal_pos],
        corr[:, cal_pos],
        tok[:, cal_pos],
        acc[:, eval_pos],
        corr[:, eval_pos],
        tok[:, eval_pos],
        (alpha,),
        n_hypotheses=n_hyp,
        delta=LTT_DELTA,
        budget_cap=budget_cap,
        free_uncertified=True,
        risk_mode="marginal",
    )[float(alpha)]

    return {
        "CT_SelectiveRisk_LTT": sel_res,
        "CT_MarginalError_LTT": marg_res,
    }


def _causal_marginal_uncertainty(st: PrefixState) -> float:
    """Strictly causal continuation uncertainty score in ``[0.01, 1.25]`` on ``PrefixState``."""
    if _is_winner_locked(st, prune_eps=PRUNE_EPS):
        return 0.01
    if st.leader is None:
        return 1.25
    gap_norm = max(0.0, (float(st.w1) - float(st.w2)) / max(1.0, float(st.k)))
    uncert = max(0.02, 1.0 - min(1.0, gap_norm))
    if st.k == 2 and not st.k2_het_agree:
        uncert += 0.25
    return float(uncert)


def evaluate_next_sample_stream_p0(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    checkpoints: tuple[int, ...],
    *,
    horizon: int = 8,
    shrink_m: float = 1.0,
    prune_eps: float = PRUNE_EPS,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    pids: Sequence[str] | None = None,
    refs: Sequence[str | None] | None = None,
    needs_audit_policy: str = "keep_orig",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    precomputed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Streaming single-problem causal marginal-value adaptation of NextSample (arXiv:2612.10487).

    Evaluates a fixed 40-hypothesis ``(tau, gamma)`` grid (8 support thresholds x 5
    marginal-uncertainty cutoffs), strictly bounded to ``checkpoints[:k]`` per step.
    """
    pre = (
        dict(precomputed)
        if precomputed is not None
        else precompute_prefix_grid_states(
            paths,
            scores_list,
            checkpoints,
            horizon,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            trace_cost_fn=trace_cost_fn,
        )
    )
    states_by_prob: list[dict[int, PrefixState]] = pre["states_by_prob"]
    canons_by_prob: list[list[str | None]] = pre["canons_by_prob"]
    n_prob = len(paths)

    u_max = float(horizon) / (float(horizon) + float(shrink_m))
    tau_vals = [round((0.10 + 0.85 * j / 7.0) * u_max, 6) for j in range(8)]
    gamma_vals = [0.05, 0.25, 0.45, 0.65, 0.85]
    pairs = [(float(tv), float(gv)) for tv in tau_vals for gv in gamma_vals]
    n_grid = len(pairs)

    grader = _SubmissionGrader(
        paths,
        canons_by_prob,
        pids=pids,
        refs=refs,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
        needs_audit_policy=needs_audit_policy,
    )

    acc = np.zeros((n_grid, n_prob), dtype=bool)
    corr = np.zeros((n_grid, n_prob), dtype=bool)
    tok = np.zeros((n_grid, n_prob), dtype=np.float64)
    exit_k = np.zeros((n_grid, n_prob), dtype=np.int32)
    ans: list[list[str | None]] = [[None] * n_prob for _ in range(n_grid)]
    has_cost = bool(pre["has_cost"])
    cost = np.zeros((n_grid, n_prob), dtype=np.float64) if has_cost else None

    h_denom = float(horizon) + float(shrink_m)
    for g_i, (tau, gamma) in enumerate(pairs):
        for p_i in range(n_prob):
            st_map = states_by_prob[p_i]
            for k in checkpoints:
                st = st_map[k]
                k_denom = float(k) + float(shrink_m)
                if k == horizon:
                    accepted = st.leader is not None and (float(st.w1) / h_denom) >= tau
                    acc[g_i, p_i] = accepted
                    tok[g_i, p_i] = float(st.cum_tokens)
                    exit_k[g_i, p_i] = int(k)
                    ans[g_i][p_i] = st.leader if accepted else None
                    corr[g_i, p_i] = grader.is_correct(p_i, st.leader, k) if accepted else False
                    if cost is not None:
                        cost[g_i, p_i] = float(st.cum_usd)
                    break

                k2_ok = st.k2_het_agree if k == 2 else (st.leader is not None)
                s_k = float(st.w1) / k_denom
                s_ub = (float(st.w1) + float(st.remaining)) / h_denom
                gap_norm = max(0.0, (float(st.w1) - float(st.w2)) / max(1.0, float(k)))
                est_gain = max(0.0, 1.0 - min(1.0, gap_norm))
                if k2_ok and s_k >= tau and est_gain <= gamma:
                    acc[g_i, p_i] = True
                    tok[g_i, p_i] = float(st.cum_tokens)
                    exit_k[g_i, p_i] = int(k)
                    ans[g_i][p_i] = st.leader
                    corr[g_i, p_i] = grader.is_correct(p_i, st.leader, k)
                    if cost is not None:
                        cost[g_i, p_i] = float(st.cum_usd)
                    break
                if s_ub < (tau - float(prune_eps)):
                    acc[g_i, p_i] = False
                    tok[g_i, p_i] = float(st.cum_tokens)
                    exit_k[g_i, p_i] = int(k)
                    if cost is not None:
                        cost[g_i, p_i] = float(st.cum_usd)
                    break

    return {
        "policy": "NextSample_StreamMarginal_LTT",
        "acc": acc,
        "corr": corr,
        "tok": tok,
        "exit_k": exit_k,
        "ans": ans,
        "pairs": np.asarray(pairs, dtype=np.float64),
        "n_hypotheses": n_grid,
        **({"cost": cost} if cost is not None else {}),
    }


def _allocate_next_sample_batch_depths(
    states_by_prob: Sequence[Mapping[int, PrefixState]],
    batch_pos: np.ndarray,
    full_k8_tok_vec: np.ndarray,
    *,
    budget_frac: float,
    horizon: int = 8,
    step_k: int = 2,
    enforce_causal_stop: bool = True,
) -> dict[int, int]:
    """Greedily allocate pairs ``k -> k + step_k`` within a batch under shared token budget."""
    batch_list = [int(p) for p in batch_pos.tolist()]
    k_alloc: dict[int, int] = dict.fromkeys(batch_list, step_k)
    budget_cap = float(budget_frac) * float(np.sum(full_k8_tok_vec[batch_pos]))
    spent = float(sum(states_by_prob[p][step_k].cum_tokens for p in batch_list))
    exhausted: set[int] = set()

    while True:
        best_p: int | None = None
        best_val = (-1.0, -1)
        for p in batch_list:
            k_cur = k_alloc[p]
            if p in exhausted or k_cur >= horizon:
                continue
            st = states_by_prob[p][k_cur]
            est_pair_tok = max(1.0, (float(st.cum_tokens) / float(k_cur)) * float(step_k))
            if enforce_causal_stop and (spent + est_pair_tok > budget_cap + 1e-9):
                exhausted.add(p)
                continue
            val = _causal_marginal_uncertainty(st) / est_pair_tok
            cand_key = (val, -p)
            if cand_key > best_val:
                best_val = cand_key
                best_p = p
        if best_p is None:
            break
        k_old = k_alloc[best_p]
        k_new = k_old + step_k
        actual_pair = float(states_by_prob[best_p][k_new].cum_tokens) - float(
            states_by_prob[best_p][k_old].cum_tokens
        )
        spent += max(0.0, actual_pair)
        k_alloc[best_p] = k_new

    return k_alloc


def evaluate_next_sample_batch_alloc_p0(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    taus: Sequence[float],
    cal_pos: np.ndarray,
    eval_pos: np.ndarray,
    full_k8_tok_vec: np.ndarray,
    *,
    budget_frac: float = 0.65,
    alpha: float = 0.15,
    horizon: int = 8,
    shrink_m: float = 1.0,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    pids: Sequence[str] | None = None,
    refs: Sequence[str | None] | None = None,
    needs_audit_policy: str = "keep_orig",
    precomputed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Batch shared-budget allocation version of NextSample (arXiv:2612.10487).

    Runs independent batch allocation on ``cal_pos`` to LTT-select ``tau*`` under selective
    risk ``<= alpha``, then runs batch allocation independently on ``eval_pos`` at locked
    ``tau*``. Quarantined from single-problem streaming tables.
    """
    checkpoints = (2, 4, 6, 8)
    pre = (
        dict(precomputed)
        if precomputed is not None
        else precompute_prefix_grid_states(
            paths,
            scores_list,
            checkpoints,
            horizon,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
        )
    )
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

    def _batch_tensors(batch_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k_alloc = _allocate_next_sample_batch_depths(
            states_by_prob,
            batch_pos,
            full_k8_tok_vec,
            budget_frac=budget_frac,
            horizon=horizon,
        )
        n_b = len(batch_pos)
        n_tau = len(taus)
        acc = np.zeros((n_tau, n_b), dtype=bool)
        corr = np.zeros((n_tau, n_b), dtype=bool)
        tok = np.zeros((n_tau, n_b), dtype=np.float64)
        exit_k = np.zeros((n_tau, n_b), dtype=np.int32)
        for j, p_i in enumerate(batch_pos.tolist()):
            k_f = k_alloc[p_i]
            st = states_by_prob[p_i][k_f]
            score = float(st.w1) / (float(k_f) + float(shrink_m))
            is_ok = grader.is_correct(p_i, st.leader, k_f) if st.leader is not None else False
            tok[:, j] = float(st.cum_tokens)
            exit_k[:, j] = int(k_f)
            if st.leader is not None:
                pass_mask = score >= np.asarray(taus, dtype=np.float64)
                acc[:, j] = pass_mask
                if is_ok:
                    corr[:, j] = pass_mask
        return acc, corr, tok, exit_k

    c_acc, c_corr, c_tok, _ = _batch_tensors(cal_pos)
    e_acc, e_corr, e_tok, e_exit = _batch_tensors(eval_pos)
    b_cal = float(budget_frac) * float(np.mean(full_k8_tok_vec[cal_pos]))
    b_eval = float(budget_frac) * float(np.mean(full_k8_tok_vec[eval_pos]))

    cal_res = calibrate_ltt_arm_p0(
        c_acc,
        c_corr,
        c_tok,
        e_acc,
        e_corr,
        e_tok,
        (alpha,),
        n_hypotheses=len(taus),
        delta=LTT_DELTA,
        budget_cap=b_cal,
        free_uncertified=True,
        risk_mode="selective",
    )[float(alpha)]

    within_eval = True if not cal_res["certified"] else bool(cal_res["mean_tok"] <= b_eval + 1e-6)
    return {
        **cal_res,
        "policy": "NextSample_BatchAlloc",
        "within_eval": within_eval,
        "feasible": bool(cal_res["certified"] and within_eval),
        "mean_eval_k": float(np.mean(e_exit)) if len(e_exit) > 0 else 0.0,
        "eval_budget_cap": b_eval,
    }


def evaluate_random_k_independent_weights(
    k_tensors_h8: Mapping[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    gids: Sequence[str],
    cal_pos: np.ndarray,
    eval_pos: np.ndarray,
    full_k8_tok_vec: np.ndarray,
    *,
    alpha: float = 0.15,
    budget_frac: float = 0.65,
    n_hypotheses: int = 80,
    seed: int = 0,
    weight_sel_frac: float = 0.40,
    candidate_weights: Sequence[tuple[float, float, float, float]] = CANDIDATE_MIXTURE_WEIGHTS_H8,
) -> dict[str, Any]:
    """Random-K mixture where weight-selection problems are strictly GID-disjoint from LTT certification."""
    cal_list = [int(p) for p in cal_pos.tolist()]
    cal_gid_order = sorted(
        {str(gids[p]) for p in cal_list},
        key=lambda g: hashlib.sha256(f"{seed}::rk_indep::{g}".encode()).hexdigest(),
    )
    n_sel = max(1, min(len(cal_gid_order) - 1, round(len(cal_gid_order) * float(weight_sel_frac))))
    sel_gid_set = set(cal_gid_order[:n_sel])
    cert_gid_set = set(cal_gid_order[n_sel:])
    if not sel_gid_set.isdisjoint(cert_gid_set):
        raise AssertionError("Weight-selection GIDs leaked into certification GIDs")

    cal_sel_pos = np.asarray([p for p in cal_list if str(gids[p]) in sel_gid_set], dtype=np.int64)
    cal_cert_pos = np.asarray([p for p in cal_list if str(gids[p]) in cert_gid_set], dtype=np.int64)
    if np.intersect1d(cal_sel_pos, cal_cert_pos).size != 0:
        raise AssertionError("Position overlap between cal_sel_pos and cal_cert_pos")

    t_n, n_p = k_tensors_h8[8][0].shape
    ks_choices = (2, 4, 6, 8)
    b_sel = float(budget_frac) * float(np.mean(full_k8_tok_vec[cal_sel_pos]))
    b_cert = float(budget_frac) * float(np.mean(full_k8_tok_vec[cal_cert_pos]))
    b_eval = float(budget_frac) * float(np.mean(full_k8_tok_vec[eval_pos]))

    def _assemble(weights: tuple[float, float, float, float], w_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(10_000 * int(seed) + w_idx)
        gid_k = {g: int(rng.choice(ks_choices, p=weights)) for g in sorted({str(x) for x in gids})}
        ks = np.asarray([gid_k[str(g)] for g in gids], dtype=np.int32)
        acc = np.zeros((t_n, n_p), dtype=bool)
        corr = np.zeros((t_n, n_p), dtype=bool)
        tok = np.zeros((t_n, n_p), dtype=np.float64)
        for kv, (am, cm, tm) in k_tensors_h8.items():
            msk = ks == kv
            if np.any(msk):
                acc[:, msk] = am[:, msk]
                corr[:, msk] = cm[:, msk]
                tok[:, msk] = tm[:, msk]
        return acc, corr, tok

    # Select best mixture weight strictly on cal_sel_pos
    best_obj: tuple[int, float, float] = (-1, -1.0, -1e18)
    best_w_idx = 0
    best_tensors: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    for w_idx, w_tuple in enumerate(candidate_weights):
        acc, corr, tok = _assemble(w_tuple, w_idx)
        res_sel = calibrate_ltt_arm_p0(
            acc[:, cal_sel_pos],
            corr[:, cal_sel_pos],
            tok[:, cal_sel_pos],
            acc[:, cal_sel_pos],
            corr[:, cal_sel_pos],
            tok[:, cal_sel_pos],
            (alpha,),
            n_hypotheses=n_hypotheses,
            delta=LTT_DELTA,
            budget_cap=b_sel,
            free_uncertified=True,
            risk_mode="selective",
        )[float(alpha)]
        obj = (
            1 if res_sel["certified"] else 0,
            float(res_sel["correct_per_100"]),
            -float(res_sel["mean_tok"]),
        )
        if obj > best_obj:
            best_obj = obj
            best_w_idx = w_idx
            best_tensors = (acc, corr, tok)

    assert best_tensors is not None
    acc_b, corr_b, tok_b = best_tensors
    # Independently certify on cal_cert_pos and evaluate on eval_pos
    final_res = calibrate_ltt_arm_p0(
        acc_b[:, cal_cert_pos],
        corr_b[:, cal_cert_pos],
        tok_b[:, cal_cert_pos],
        acc_b[:, eval_pos],
        corr_b[:, eval_pos],
        tok_b[:, eval_pos],
        (alpha,),
        n_hypotheses=n_hypotheses,
        delta=LTT_DELTA,
        budget_cap=b_cert,
        free_uncertified=True,
        risk_mode="selective",
    )[float(alpha)]
    within_eval = True if not final_res["certified"] else bool(final_res["mean_tok"] <= b_eval + 1e-6)
    return {
        **final_res,
        "policy": "Random_K_indep_weights",
        "within_eval": within_eval,
        "feasible": bool(final_res["certified"] and within_eval),
        "selected_mixture_weights": list(candidate_weights[best_w_idx]),
        "n_cal_weight_sel": len(cal_sel_pos),
        "n_cal_cert": len(cal_cert_pos),
        "n_eval": len(eval_pos),
    }
