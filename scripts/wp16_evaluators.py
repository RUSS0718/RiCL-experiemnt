"""Core pathwise evaluators for WP-16 (Exact-Stop, symmetric 5-arm replay, modern baselines, and certification).

All functions operate deterministically on causal interleaved trace prefixes without lookahead.
"""

from __future__ import annotations

import collections
import math
from collections.abc import Callable
from typing import Any

import numpy as np

from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers
from ricl_experiment.pact.math_equivalence import online_prefix_cluster_answers
from ricl_experiment.pact.support import _aggregate_weighted_clusters
from scripts.run_pact_p0_frontier import LTT_DELTA, MAX_GRID_POINTS
from scripts.run_pact_stage0_redteam import _clopper_pearson_upper_cached
from scripts.run_pact_upgrade_suite import _asc_dirichlet_pmax

PRUNE_EPS = 1e-11


def _is_trace_truncated(t: dict[str, Any]) -> bool:
    fr = str(t.get("finish_reason") or "").strip().lower()
    return bool(t.get("is_length_truncated") or fr in ("length", "reasoning_capped"))


def _cluster_prefix(traces: list[dict[str, Any]], *, cluster_mode: str = "legacy") -> list[str | None]:
    if cluster_mode == "legacy":
        return ensure_canonical_answers(traces)
    if cluster_mode == "v2_online":
        raws: list[str | None] = []
        for t in traces:
            ext = t.get("extracted_answer")
            raws.append(None if (_is_trace_truncated(t) or ext is None or not str(ext).strip()) else str(ext))
        return online_prefix_cluster_answers(raws)
    raise ValueError(f"Unknown cluster_mode: {cluster_mode!r}")


def _tpcs_from_canons(
    traces: list[dict[str, Any]],
    canons: list[str | None],
    weights: list[float],
) -> tuple[dict[str, Any], float]:
    eff_canons = [
        None if (_is_trace_truncated(t) or t.get("skip_prm") or can is None) else can
        for t, can in zip(traces, canons, strict=True)
    ]
    res = _aggregate_weighted_clusters(traces, eff_canons, weights, denom=len(traces))
    return res, float(res["support"])


def _clip01(v: Any) -> float:
    if v is None:
        return 0.0
    fv = float(v)
    return 0.0 if not math.isfinite(fv) else max(0.0, min(1.0, fv))


def interleave_pair_traces(fam_a_traces: list[dict[str, Any]], fam_b_traces: list[dict[str, Any]], max_per_fam: int = 4) -> list[dict[str, Any]]:
    """Interleave heterogeneous traces in canonical arrival order [A0, B0, A1, B1, ...]."""
    return [t for pair in zip(fam_a_traces[:max_per_fam], fam_b_traces[:max_per_fam], strict=True) for t in pair]


def prefix_decisions_safe(
    masses: dict[str, float],
    remaining: int,
    cutoff: float,
    *,
    eps: float = PRUNE_EPS,
) -> tuple[bool, str]:
    """Conservative float-safe exact stopping rule preserving terminal weighted-vote + threshold decisions.

    Args:
        masses: Ordered dict (insertion = first appearance tie-break) mapping cluster -> weight sum.
        remaining: Unobserved votes left up to horizon H.
        cutoff: Terminal weight threshold T = (H + m) * tau > 0.
        eps: Numerical guard preventing float rounding from flipping boundary inequalities.
    """
    if remaining < 1 or cutoff <= 0.0:
        raise ValueError("Expect remaining >= 1 and cutoff > 0")
    if not masses:
        if float(remaining) < cutoff - eps:
            return False, "reject"
        return False, "continue"

    winner = max(masses, key=lambda k: masses[k])
    best = float(masses[winner])
    # A brand-new cluster can receive every remaining vote, losing exact ties to existing clusters.
    locked = best >= float(remaining)
    earlier = True
    for key, w in masses.items():
        if key == winner:
            earlier = False
            continue
        op_max = float(w) + float(remaining)
        if earlier:
            if op_max >= best - eps:
                locked = False
                break
        elif op_max > best:
            locked = False
            break

    if best + float(remaining) < cutoff - eps:
        return locked, "reject"
    if locked and (best >= cutoff + eps or abs(best - cutoff) == 0.0):
        return locked, "answer"
    return locked, "continue"


def _winner_from_masses(masses: dict[str, float]) -> str | None:
    if not masses:
        return None
    # max() preserves the earliest cluster on exact ties, matching compute_tpcs_support
    return max(masses.items(), key=lambda kv: kv[1])[0]


def evaluate_5arm_paths(
    paths: list[list[dict[str, Any]]],
    score_fn: Callable[[dict[str, Any]], float],
    checkpoints: tuple[int, ...],
    taus: np.ndarray,
    *,
    m: float = 1.0,
    het_tier1_agree: bool = True,
    assert_exact: bool = True,
    cluster_mode: str = "legacy",
    trace_cost_fn: Callable[[dict[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Evaluate Full, Reject-Only, Exact-Stop, Vote-Lock-Only, Adaptive-Answer-Only, and Full-PACT on identical paths."""
    n_prob = len(paths)
    n_thr = len(taus)
    horizon = int(checkpoints[-1])
    shape = (n_thr, n_prob)

    # Precompute prefix stats for each path once across all checkpoints
    prefix_has = np.zeros((len(checkpoints), n_prob), dtype=bool)
    prefix_corr = np.zeros((len(checkpoints), n_prob), dtype=bool)
    prefix_tpcs = np.zeros((len(checkpoints), n_prob), dtype=np.float64)
    prefix_w1 = np.zeros((len(checkpoints), n_prob), dtype=np.float64)
    prefix_sumv = np.zeros((len(checkpoints), n_prob), dtype=np.float64)
    prefix_tok = np.zeros((len(checkpoints), n_prob), dtype=np.float64)
    prefix_cost = np.zeros((len(checkpoints), n_prob), dtype=np.float64) if trace_cost_fn is not None else None
    prefix_can_adapt = np.zeros((len(checkpoints), n_prob), dtype=bool)
    prefix_ans: list[list[str | None]] = [[None] * n_prob for _ in checkpoints]
    # Exact-stop per-(tau, path) needs masses, best, remaining -> compute efficiently over unique threshold indices
    path_masses: list[list[dict[str, float]]] = [[] for _ in range(n_prob)]

    for p_i, tr_list in enumerate(paths):
        if len(tr_list) < horizon:
            raise ValueError(f"Path {p_i} shorter than horizon {horizon}")
        seq = tr_list[:horizon]
        if cluster_mode == "v2_online":
            ws = [0.0 if (t.get("skip_prm") or _is_trace_truncated(t)) else _clip01(score_fn(t)) for t in seq]
        else:
            ws = [0.0 if t.get("skip_prm") else _clip01(score_fn(t)) for t in seq]
        prev_can: list[str | None] = []
        cum_toks = np.cumsum([int(t.get("total_tokens", 0)) for t in seq], dtype=np.float64)
        cum_costs = (
            np.cumsum([float(trace_cost_fn(t)) for t in seq], dtype=np.float64)
            if trace_cost_fn is not None
            else None
        )
        for t_idx, k in enumerate(checkpoints):
            sub_tr = seq[:k]
            sub_ws = ws[:k]
            canons = _cluster_prefix(sub_tr, cluster_mode=cluster_mode)
            if t_idx > 0 and canons[: len(prev_can)] != prev_can and assert_exact:
                raise AssertionError(f"Lemma 1 violated at path={p_i}, k={k}")
            prev_can = canons
            if cluster_mode == "v2_online":
                res, tpcs = _tpcs_from_canons(sub_tr, canons, sub_ws)
            else:
                res, tpcs = compute_tpcs_support(sub_tr, sub_ws, variant="full_tpcs")
            masses: dict[str, float] = {}
            sum_v = 0.0
            for tr, can, w in zip(sub_tr, canons, sub_ws, strict=True):
                tr_trunc = _is_trace_truncated(tr) if cluster_mode == "v2_online" else bool(tr.get("is_length_truncated"))
                if (not tr_trunc) and (can is not None) and (not tr.get("skip_prm")):
                    masses[can] = masses.get(can, 0.0) + w
                    sum_v += w
            has_ans = res["majority_answer"] is not None
            prefix_has[t_idx, p_i] = has_ans
            prefix_corr[t_idx, p_i] = bool(has_ans and res["majority_correct"])
            prefix_tpcs[t_idx, p_i] = float(tpcs)
            prefix_w1[t_idx, p_i] = float(res["winner_weight_sum"])
            prefix_sumv[t_idx, p_i] = float(sum_v)
            prefix_tok[t_idx, p_i] = float(cum_toks[k - 1])
            if prefix_cost is not None and cum_costs is not None:
                prefix_cost[t_idx, p_i] = float(cum_costs[k - 1])
            prefix_ans[t_idx][p_i] = res["majority_answer"]
            path_masses[p_i].append(masses)

            if t_idx == 0 and k == 2 and het_tier1_agree:
                t0_trunc = _is_trace_truncated(sub_tr[0]) if cluster_mode == "v2_online" else bool(sub_tr[0].get("is_length_truncated"))
                t1_trunc = _is_trace_truncated(sub_tr[1]) if cluster_mode == "v2_online" else bool(sub_tr[1].get("is_length_truncated"))
                ok0 = (not t0_trunc) and (canons[0] is not None) and (not sub_tr[0].get("skip_prm"))
                ok1 = (not t1_trunc) and (canons[1] is not None) and (not sub_tr[1].get("skip_prm"))
                prefix_can_adapt[t_idx, p_i] = bool(ok0 and ok1 and canons[0] == canons[1] and has_ans)
            else:
                prefix_can_adapt[t_idx, p_i] = has_ans

    # Vectorized evaluation of Full, Reject-Only, Answer-Only, Full-PACT across (T, N)
    taus_arr = np.asarray(taus, dtype=np.float64)
    full_tok = np.broadcast_to(prefix_tok[-1][None, :], shape).copy()
    full_cost = np.broadcast_to(prefix_cost[-1][None, :], shape).copy() if prefix_cost is not None else None
    shrunk = np.stack([prefix_w1[i] / (float(k) + float(m)) for i, k in enumerate(checkpoints)], axis=0)
    ubs = np.stack([(prefix_w1[i] + float(horizon - k)) / (float(horizon) + float(m)) for i, k in enumerate(checkpoints)], axis=0)

    term_idx = len(checkpoints) - 1
    full_acc = prefix_has[term_idx][None, :] & (shrunk[term_idx][None, :] >= taus_arr[:, None])
    full_corr = full_acc & prefix_corr[term_idx][None, :]

    # Reject-Only (pruned terminal)
    rej_tok = full_tok.copy()
    rej_cost = full_cost.copy() if full_cost is not None else None
    rej_decided = np.zeros(shape, dtype=bool)
    for t_idx in range(term_idx):
        stop_rej = (~rej_decided) & (ubs[t_idx][None, :] < taus_arr[:, None] - PRUNE_EPS)
        rej_tok = np.where(stop_rej, prefix_tok[t_idx][None, :], rej_tok)
        if rej_cost is not None and prefix_cost is not None:
            rej_cost = np.where(stop_rej, prefix_cost[t_idx][None, :], rej_cost)
        rej_decided |= stop_rej

    # Answer-Only & Full-PACT
    ans_acc = np.zeros(shape, dtype=bool)
    ans_corr = np.zeros(shape, dtype=bool)
    ans_tok = full_tok.copy()
    ans_cost = full_cost.copy() if full_cost is not None else None
    ans_decided = np.zeros(shape, dtype=bool)

    pact_acc = np.zeros(shape, dtype=bool)
    pact_corr = np.zeros(shape, dtype=bool)
    pact_tok = full_tok.copy()
    pact_cost = full_cost.copy() if full_cost is not None else None
    pact_decided = np.zeros(shape, dtype=bool)
    pact_exit_k = np.full(shape, horizon, dtype=np.int32)
    pact_early_rej = np.zeros(shape, dtype=bool)

    for t_idx, k in enumerate(checkpoints):
        t_pass = prefix_can_adapt[t_idx][None, :] & (shrunk[t_idx][None, :] >= taus_arr[:, None])
        t_corr = prefix_corr[t_idx][None, :]

        # Answer-only (unpruned sequential)
        take_a = (~ans_decided) & t_pass
        ans_acc |= take_a
        ans_corr |= take_a & t_corr
        ans_tok = np.where(take_a, prefix_tok[t_idx][None, :], ans_tok)
        if ans_cost is not None and prefix_cost is not None:
            ans_cost = np.where(take_a, prefix_cost[t_idx][None, :], ans_cost)
        ans_decided |= take_a

        # Full-PACT (answer OR algebraic prune)
        take_p = (~pact_decided) & t_pass
        pact_acc |= take_p
        pact_corr |= take_p & t_corr
        pact_tok = np.where(take_p, prefix_tok[t_idx][None, :], pact_tok)
        if pact_cost is not None and prefix_cost is not None:
            pact_cost = np.where(take_p, prefix_cost[t_idx][None, :], pact_cost)
        pact_exit_k = np.where(take_p, k, pact_exit_k)
        pact_decided |= take_p

        if t_idx < term_idx:
            prune_p = (~pact_decided) & (ubs[t_idx][None, :] < taus_arr[:, None] - PRUNE_EPS)
            pact_tok = np.where(prune_p, prefix_tok[t_idx][None, :], pact_tok)
            if pact_cost is not None and prefix_cost is not None:
                pact_cost = np.where(prune_p, prefix_cost[t_idx][None, :], pact_cost)
            pact_exit_k = np.where(prune_p, k, pact_exit_k)
            pact_early_rej |= prune_p
            pact_decided |= prune_p

    # Exact-Stop & Vote-Lock-Only path-by-path verification
    exact_tok = full_tok.copy()
    exact_cost = full_cost.copy() if full_cost is not None else None
    exact_acc = np.zeros(shape, dtype=bool)
    exact_corr = np.zeros(shape, dtype=bool)
    exact_exit_k = np.full(shape, horizon, dtype=np.int32)
    exact_action = np.zeros(shape, dtype=np.int8)  # 0=terminal, 1=exact_answer, -1=exact_reject

    # Vote-Lock-Only is threshold-independent: compute once per path
    vote_tok_1d = prefix_tok[-1].copy()
    vote_cost_1d = prefix_cost[-1].copy() if prefix_cost is not None else None
    vote_ans_1d: list[str | None] = [prefix_ans[-1][i] for i in range(n_prob)]
    for p_i in range(n_prob):
        for t_idx, k in enumerate(checkpoints[:-1]):
            locked, _ = prefix_decisions_safe(path_masses[p_i][t_idx], horizon - k, 1.0)
            if locked:
                vote_tok_1d[p_i] = prefix_tok[t_idx, p_i]
                if vote_cost_1d is not None and prefix_cost is not None:
                    vote_cost_1d[p_i] = prefix_cost[t_idx, p_i]
                v_ans = _winner_from_masses(path_masses[p_i][t_idx])
                if assert_exact and v_ans != vote_ans_1d[p_i]:
                    raise AssertionError(f"Vote-lock mismatch at path={p_i}, k={k}: {v_ans} vs {vote_ans_1d[p_i]}")
                break

    acc_mismatch = 0
    ans_mismatch = 0
    corr_mismatch = 0
    pact_unpruned_mismatch = 0

    for t_r, tau in enumerate(taus_arr.tolist()):
        if not np.array_equal(pact_acc[t_r], ans_acc[t_r]) or not np.array_equal(pact_corr[t_r], ans_corr[t_r]):
            pact_unpruned_mismatch += int(np.sum((pact_acc[t_r] != ans_acc[t_r]) | (pact_corr[t_r] != ans_corr[t_r])))
        cutoff = (float(horizon) + float(m)) * float(tau)
        if cutoff > float(horizon) + 1e-12:
            # Impossible to ever pass terminal threshold -> immediate zero-cost / checkpoint-0? Here check prefix[0] if non-abstain sentinel,
            #Wait: for tau <= H/(H+m), cutoff <= H. For sentinel tau > H/(H+m), full_acc is all False and reject fires at checkpoints[0]
            pass
        for p_i in range(n_prob):
            term_a = bool(full_acc[t_r, p_i])
            term_c = bool(full_corr[t_r, p_i])
            term_ans = prefix_ans[-1][p_i] if term_a else None
            ex_decided = False
            ex_a = False
            ex_ans: str | None = None
            ex_k = horizon
            act_code = 0
            for t_idx, k in enumerate(checkpoints[:-1]):
                locked, action = prefix_decisions_safe(path_masses[p_i][t_idx], horizon - k, cutoff)
                if action != "continue":
                    ex_k = k
                    ex_decided = True
                    if action == "reject":
                        ex_a = False
                        ex_ans = None
                        act_code = -1
                    else:
                        ex_a = True
                        ex_ans = _winner_from_masses(path_masses[p_i][t_idx])
                        act_code = 1
                    break
            if not ex_decided:
                ex_a = term_a
                ex_ans = term_ans
            ex_idx = checkpoints.index(ex_k)
            ex_c = bool(prefix_corr[ex_idx, p_i]) if ex_a else False
            if ex_a != term_a:
                acc_mismatch += 1
            if ex_ans != term_ans:
                ans_mismatch += 1
            if ex_c != term_c:
                corr_mismatch += 1
            exact_acc[t_r, p_i] = ex_a
            exact_corr[t_r, p_i] = ex_c
            exact_tok[t_r, p_i] = prefix_tok[ex_idx, p_i]
            if exact_cost is not None and prefix_cost is not None:
                exact_cost[t_r, p_i] = prefix_cost[ex_idx, p_i]
            exact_exit_k[t_r, p_i] = ex_k
            exact_action[t_r, p_i] = act_code

    if assert_exact and (acc_mismatch or ans_mismatch or corr_mismatch or pact_unpruned_mismatch):
        raise AssertionError(
            f"Exact-Stop invariance failure: acc={acc_mismatch}, ans={ans_mismatch}, "
            f"corr={corr_mismatch}, pact_unpruned={pact_unpruned_mismatch}"
        )

    vote_tok = np.broadcast_to(vote_tok_1d[None, :], shape).copy()
    # Signed cost decomposition per (tau, path): Vote-Lock - Exact-Stop = recovered - delayed
    recovered = np.maximum(0.0, vote_tok - exact_tok)
    delayed = np.maximum(0.0, exact_tok - vote_tok)

    out_dict: dict[str, Any] = {
        "n_prob": n_prob,
        "n_thr": n_thr,
        "horizon": horizon,
        "checkpoints": checkpoints,
        "full_acc": full_acc,
        "full_corr": full_corr,
        "full_tok": full_tok,
        "rej_tok": rej_tok,
        "exact_acc": exact_acc,
        "exact_corr": exact_corr,
        "exact_tok": exact_tok,
        "exact_exit_k": exact_exit_k,
        "exact_action": exact_action,
        "vote_tok": vote_tok,
        "recovered_tok": recovered,
        "delayed_tok": delayed,
        "ans_acc": ans_acc,
        "ans_corr": ans_corr,
        "ans_tok": ans_tok,
        "pact_acc": pact_acc,
        "pact_corr": pact_corr,
        "pact_tok": pact_tok,
        "pact_exit_k": pact_exit_k,
        "pact_early_rej": pact_early_rej,
        "prefix_tok_by_tier": prefix_tok,
        "audit": {
            "total_path_threshold_pairs": n_prob * n_thr,
            "exact_acc_mismatch": acc_mismatch,
            "exact_ans_mismatch": ans_mismatch,
            "exact_corr_mismatch": corr_mismatch,
            "pact_pruned_vs_unpruned_mismatch": pact_unpruned_mismatch,
        },
    }
    if prefix_cost is not None and vote_cost_1d is not None:
        vote_cost = np.broadcast_to(vote_cost_1d[None, :], shape).copy()
        out_dict.update(
            {
                "full_cost": full_cost,
                "rej_cost": rej_cost,
                "exact_cost": exact_cost,
                "vote_cost": vote_cost,
                "recovered_cost": np.maximum(0.0, vote_cost - exact_cost),
                "delayed_cost": np.maximum(0.0, exact_cost - vote_cost),
                "ans_cost": ans_cost,
                "pact_cost": pact_cost,
                "prefix_cost_by_tier": prefix_cost,
            }
        )
    return out_dict


def calibrate_and_eval_arm(
    acc_cal: np.ndarray,
    corr_cal: np.ndarray,
    tok_cal: np.ndarray,
    acc_eval: np.ndarray,
    corr_eval: np.ndarray,
    tok_eval: np.ndarray,
    alphas: tuple[float, ...],
    *,
    n_hypotheses: int = MAX_GRID_POINTS,
    delta: float = LTT_DELTA,
    budget_cap: float | None = None,
    free_uncertified: bool = True,
) -> dict[float, dict[str, Any]]:
    """Run LTT Bonferroni calibration on (T, N_cal) and evaluate strictly out-of-sample on (T, N_eval).

    When uncertified (no grid threshold passes CP UCB <= alpha within budget_cap):
      - ``free_uncertified=True`` returns all-False acceptance & zero generation tokens.
      - ``n_acc == 0`` on eval sets conditional_risk to ``None`` (reported as NA).
    """
    apt = round(max(1e-9, float(delta) / max(1, int(n_hypotheses))), 12)
    na_cal = np.sum(acc_cal, axis=1)
    ne_cal = np.sum(acc_cal & (~corr_cal), axis=1)
    cal_cost = np.mean(tok_cal, axis=1)
    ucb_cal = np.asarray(
        [_clopper_pearson_upper_cached(int(ne), int(na), apt) if na > 0 else 1.0 for ne, na in zip(ne_cal, na_cal)],
        dtype=np.float64,
    )

    n_eval = acc_eval.shape[1]
    out: dict[float, dict[str, Any]] = {}
    for alpha in alphas:
        mask = (na_cal > 0) & (ucb_cal <= float(alpha))
        if budget_cap is not None:
            mask &= cal_cost <= float(budget_cap)
        valid = np.flatnonzero(mask)
        if len(valid) == 0:
            ev_acc = np.zeros(n_eval, dtype=bool)
            ev_corr = np.zeros(n_eval, dtype=bool)
            ev_tok = np.zeros(n_eval, dtype=np.float64) if free_uncertified else tok_eval[-1].copy()
            out[alpha] = {
                "certified": False,
                "chosen_idx": -1,
                "cal_ucb": None,
                "cal_n_acc": 0,
                "ev_acc": ev_acc,
                "ev_corr": ev_corr,
                "ev_tok": ev_tok,
                "n_acc": 0,
                "n_err": 0,
                "coverage": 0.0,
                "correct_per_100": 0.0,
                "conditional_risk": None,
                "mean_tok": float(np.mean(ev_tok)),
            }
        else:
            best = max(valid.tolist(), key=lambda i: (int(na_cal[i]), -float(cal_cost[i]), -i))
            ev_acc = acc_eval[best]
            ev_corr = corr_eval[best]
            ev_tok = tok_eval[best]
            n_acc = int(np.sum(ev_acc))
            n_err = int(np.sum(ev_acc & (~ev_corr)))
            out[alpha] = {
                "certified": True,
                "chosen_idx": int(best),
                "cal_ucb": float(ucb_cal[best]),
                "cal_n_acc": int(na_cal[best]),
                "ev_acc": ev_acc,
                "ev_corr": ev_corr,
                "ev_tok": ev_tok,
                "n_acc": n_acc,
                "n_err": n_err,
                "coverage": float(n_acc / n_eval),
                "correct_per_100": float(100.0 * np.mean(ev_acc & ev_corr)),
                "conditional_risk": (float(n_err / n_acc) if n_acc > 0 else None),
                "mean_tok": float(np.mean(ev_tok)),
            }
    return out


# ---------------------------------------------------------------------------
# Modern Baselines (ESC, ASC, ReASC-style, Dual-Threshold Conformal)
# ---------------------------------------------------------------------------


def eval_modern_baselines_paths(
    paths: list[list[dict[str, Any]]],
    score_fn: Callable[[dict[str, Any]], float],
    checkpoints: tuple[int, ...],
    *,
    m: float = 1.0,
    esc_window: int = 2,
    asc_p_stop: float = 0.95,
    reas_thresh: float = 0.72,
    cluster_mode: str = "legacy",
    trace_cost_fn: Callable[[dict[str, Any]], float] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute native stopping trajectories and shrunk TPCS confidences for ESC, ASC, ReASC-style, and Dual-Threshold.

    Returns per-method dicts with 1D arrays `(N,)` (`has`, `corr`, `conf`, `tok`, `k_end`),
    plus ``dual_thr`` grid tensors `(T_dual, N)` for joint (tau_hi, tau_lo) LTT calibration.
    """
    n_prob = len(paths)
    horizon = int(checkpoints[-1])
    methods = ("esc", "asc", "reas")
    out: dict[str, dict[str, np.ndarray]] = {
        nm: {
            "has": np.zeros(n_prob, dtype=bool),
            "corr": np.zeros(n_prob, dtype=bool),
            "conf": np.zeros(n_prob, dtype=np.float64),
            "tok": np.zeros(n_prob, dtype=np.float64),
            "k_end": np.full(n_prob, horizon, dtype=np.int32),
            **({"cost": np.zeros(n_prob, dtype=np.float64)} if trace_cost_fn is not None else {}),
        }
        for nm in methods
    }

    # Prebuild causal Dual-Threshold grid (tau_hi in 8 pts x tau_lo in 5 pts = 40 joint hypotheses)
    u_max = float(horizon) / (float(horizon) + float(m))
    hi_vals = np.round(np.linspace(0.20 * u_max, 0.98 * u_max, 8), 6)
    lo_vals = np.round(np.linspace(0.0, 0.45 * u_max, 5), 6)
    dual_pairs = [(float(hi), float(min(float(lo), float(hi) - 1e-4))) for hi in hi_vals for lo in lo_vals]
    n_dual = len(dual_pairs)
    dual_acc = np.zeros((n_dual, n_prob), dtype=bool)
    dual_corr = np.zeros((n_dual, n_prob), dtype=bool)
    dual_tok = np.zeros((n_dual, n_prob), dtype=np.float64)
    dual_cost = np.zeros((n_dual, n_prob), dtype=np.float64) if trace_cost_fn is not None else None

    for p_i, tr_list in enumerate(paths):
        seq = tr_list[:horizon]
        if cluster_mode == "v2_online":
            ws = [0.0 if (t.get("skip_prm") or _is_trace_truncated(t)) else _clip01(score_fn(t)) for t in seq]
        else:
            ws = [0.0 if t.get("skip_prm") else _clip01(score_fn(t)) for t in seq]
        cum_toks = np.cumsum([int(t.get("total_tokens", 0)) for t in seq], dtype=np.float64)
        cum_costs = (
            np.cumsum([float(trace_cost_fn(t)) for t in seq], dtype=np.float64)
            if trace_cost_fn is not None
            else None
        )

        # Prefix cache along checkpoints
        cp_info: list[tuple[int, bool, bool, float, float, float]] = []
        cp_canons: dict[int, list[str | None]] = {}
        for k in checkpoints:
            sub = seq[:k]
            sub_w = ws[:k]
            cans = _cluster_prefix(sub, cluster_mode=cluster_mode)
            cp_canons[k] = cans
            if cluster_mode == "v2_online":
                res, tpcs = _tpcs_from_canons(sub, cans, sub_w)
            else:
                res, tpcs = compute_tpcs_support(sub, sub_w, variant="full_tpcs")
            has = res["majority_answer"] is not None
            corr = bool(has and res["majority_correct"])
            s_shrunk = float(tpcs) * (float(k) / (float(k) + float(m)))
            c_val = float(cum_costs[k - 1]) if cum_costs is not None else float(cum_toks[k - 1])
            cp_info.append((k, has, corr, s_shrunk, float(cum_toks[k - 1]), c_val))

        # 1) ESC (Li et al. 2024): consecutive esc_window agreement -> stop with TPCS at stop K
        esc_k = horizon
        for k in range(esc_window, horizon + 1, max(1, esc_window)):
            win = seq[k - esc_window : k]
            wc = _cluster_prefix(win, cluster_mode=cluster_mode)
            valid_c = [
                c
                for t, c in zip(win, wc, strict=True)
                if (not (_is_trace_truncated(t) if cluster_mode == "v2_online" else bool(t.get("is_length_truncated"))))
                and (c is not None)
            ]
            if len(valid_c) == esc_window and len(set(valid_c)) == 1:
                esc_k = k
                break
        if cluster_mode == "v2_online":
            esc_cans = cp_canons.get(esc_k) or _cluster_prefix(seq[:esc_k], cluster_mode=cluster_mode)
            res_e, tpcs_e = _tpcs_from_canons(seq[:esc_k], esc_cans, ws[:esc_k])
        else:
            res_e, tpcs_e = compute_tpcs_support(seq[:esc_k], ws[:esc_k], variant="full_tpcs")
        out["esc"]["has"][p_i] = res_e["majority_answer"] is not None
        out["esc"]["corr"][p_i] = bool(res_e["majority_answer"] is not None and res_e["majority_correct"])
        out["esc"]["conf"][p_i] = float(tpcs_e) * (float(esc_k) / (float(esc_k) + float(m)))
        out["esc"]["tok"][p_i] = float(cum_toks[esc_k - 1])
        out["esc"]["k_end"][p_i] = esc_k
        if cum_costs is not None:
            out["esc"]["cost"][p_i] = float(cum_costs[esc_k - 1])

        # 2) ASC (Aggarwal et al. 2023): Dirichlet stopping probability >= asc_p_stop at checkpoints
        asc_k = horizon
        for k in checkpoints:
            sub = seq[:k]
            cans = cp_canons[k]
            valid_c = [
                str(c)
                for t, c in zip(sub, cans, strict=True)
                if (not (_is_trace_truncated(t) if cluster_mode == "v2_online" else bool(t.get("is_length_truncated"))))
                and (c is not None)
            ]
            if valid_c:
                cnts = collections.Counter(valid_c)
                if _asc_dirichlet_pmax(tuple(sorted(cnts.values(), reverse=True))) >= asc_p_stop:
                    asc_k = k
                    break
        if cluster_mode == "v2_online":
            res_a, tpcs_a = _tpcs_from_canons(seq[:asc_k], cp_canons[asc_k], ws[:asc_k])
        else:
            res_a, tpcs_a = compute_tpcs_support(seq[:asc_k], ws[:asc_k], variant="full_tpcs")
        out["asc"]["has"][p_i] = res_a["majority_answer"] is not None
        out["asc"]["corr"][p_i] = bool(res_a["majority_answer"] is not None and res_a["majority_correct"])
        out["asc"]["conf"][p_i] = float(tpcs_a) * (float(asc_k) / (float(asc_k) + float(m)))
        out["asc"]["tok"][p_i] = float(cum_toks[asc_k - 1])
        out["asc"]["k_end"][p_i] = asc_k
        if cum_costs is not None:
            out["asc"]["cost"][p_i] = float(cum_costs[asc_k - 1])

        # 3) ReASC-style (Kim et al., Findings ACL 2026): verifier-weighted confidence concentration stopping
        reas_k = horizon
        for k, has, corr, s_shr, tok, _ in cp_info:
            sub = seq[:k]
            sub_w = ws[:k]
            cans = cp_canons[k]
            w_by_c: dict[str, float] = {}
            w_tot = 0.0
            for t, c, w in zip(sub, cans, sub_w, strict=True):
                tr_trunc = _is_trace_truncated(t) if cluster_mode == "v2_online" else bool(t.get("is_length_truncated"))
                if (not tr_trunc) and (c is not None) and (not t.get("skip_prm")):
                    w_by_c[c] = w_by_c.get(c, 0.0) + w
                    w_tot += w
            # Lead verifier mass normalized by total valid+pseudo-count (weighted Dirichlet proxy)
            lead_w = max(w_by_c.values(), default=0.0)
            conc = lead_w / max(1.0, w_tot + 0.5)
            mean_win = lead_w / max(1, sum(1 for c in cans if c is not None))
            if has and min(conc, mean_win) >= reas_thresh and s_shr >= 0.40:
                reas_k = k
                break
        if cluster_mode == "v2_online":
            res_r, tpcs_r = _tpcs_from_canons(seq[:reas_k], cp_canons[reas_k], ws[:reas_k])
        else:
            res_r, tpcs_r = compute_tpcs_support(seq[:reas_k], ws[:reas_k], variant="full_tpcs")
        out["reas"]["has"][p_i] = res_r["majority_answer"] is not None
        out["reas"]["corr"][p_i] = bool(res_r["majority_answer"] is not None and res_r["majority_correct"])
        out["reas"]["conf"][p_i] = float(tpcs_r) * (float(reas_k) / (float(reas_k) + float(m)))
        out["reas"]["tok"][p_i] = float(cum_toks[reas_k - 1])
        out["reas"]["k_end"][p_i] = reas_k
        if cum_costs is not None:
            out["reas"]["cost"][p_i] = float(cum_costs[reas_k - 1])

        # 4) Dual-Threshold heuristic stopping (early accept >= tau_hi, early exit <= tau_lo)
        for d_idx, (t_hi, t_lo) in enumerate(dual_pairs):
            decided = False
            for t_idx, (k, has, corr, s_shr, tok, c_val) in enumerate(cp_info):
                is_last = t_idx == len(cp_info) - 1
                if has and s_shr >= t_hi:
                    dual_acc[d_idx, p_i] = True
                    dual_corr[d_idx, p_i] = corr
                    dual_tok[d_idx, p_i] = tok
                    if dual_cost is not None:
                        dual_cost[d_idx, p_i] = c_val
                    decided = True
                    break
                if (not is_last) and (s_shr < t_lo):
                    dual_acc[d_idx, p_i] = False
                    dual_corr[d_idx, p_i] = False
                    dual_tok[d_idx, p_i] = tok
                    if dual_cost is not None:
                        dual_cost[d_idx, p_i] = c_val
                    decided = True
                    break
            if not decided:
                _, has, corr, s_shr, tok, c_val = cp_info[-1]
                dual_acc[d_idx, p_i] = False
                dual_corr[d_idx, p_i] = False
                dual_tok[d_idx, p_i] = tok
                if dual_cost is not None:
                    dual_cost[d_idx, p_i] = c_val

    out["dual_thr"] = {
        "acc": dual_acc,
        "corr": dual_corr,
        "tok": dual_tok,
        "pairs": np.asarray(dual_pairs, dtype=np.float64),
        **({"cost": dual_cost} if dual_cost is not None else {}),
    }
    return out


def make_static_ltt_tensors(
    has: np.ndarray,
    corr: np.ndarray,
    conf: np.ndarray,
    tok: np.ndarray,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand 1D `(N,)` static/early-stop arrays against a `(T,)` threshold grid -> `(T, N)`."""
    t_col = np.asarray(grid, dtype=np.float64)[:, None]
    acc = has[None, :] & (conf[None, :] >= t_col)
    corr_m = acc & corr[None, :]
    tok_m = np.broadcast_to(tok[None, :], acc.shape).copy()
    return acc, corr_m, tok_m
