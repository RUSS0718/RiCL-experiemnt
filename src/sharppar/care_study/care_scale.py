"""CARE-Scale dual-gate dynamic test-time compute allocation & Dev-60 calibration."""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from .care_metrics import _precanonicalize_pools, compute_care_score, simulate_trace_at_cap


def _run_problem_fixed_sc(pool: list[dict[str, Any]], k: int) -> tuple[bool, int]:
    sub = pool[:k]
    cs = compute_care_score(sub, lam=0.5)
    tok = sum(int(t.get("total_tokens", 0)) for t in sub)
    return bool(cs["majority_answer"] is not None and cs["majority_correct"]), tok


def _select_naive_early_stop_prefix(
    pool: list[dict[str, Any]],
    *,
    tau_naive: float = 0.85,
    k_min: int = 2,
    k_max: int = 16,
) -> list[dict[str, Any]]:
    """Return stopped trace prefix under Naive Early-Stop policy."""
    used: list[dict[str, Any]] = []
    for idx, tr in enumerate(pool[:k_max], start=1):
        used.append(tr)
        if idx >= k_min:
            cs = compute_care_score(used, lam=0.5)
            if cs["k_valid"] >= 1 and cs["naive_score"] >= tau_naive:
                break
    return used


def _run_problem_naive_early_stop(
    pool: list[dict[str, Any]],
    *,
    tau_naive: float = 0.85,
    k_min: int = 2,
    k_max: int = 16,
) -> tuple[bool, int]:
    used = _select_naive_early_stop_prefix(pool, tau_naive=tau_naive, k_min=k_min, k_max=k_max)
    cs = compute_care_score(used, lam=0.5)
    tok = sum(int(t.get("total_tokens", 0)) for t in used)
    return bool(cs["majority_answer"] is not None and cs["majority_correct"]), tok


def _run_problem_entropy_dynamic(
    pool: list[dict[str, Any]],
    *,
    k_0: int = 2,
    k_mid: int = 8,
    k_max: int = 16,
    tau_ent: float = 0.5,
) -> tuple[bool, int]:
    """Uncertainty-driven baseline: allocates max compute to all-truncated or high-entropy problems."""
    init = pool[:k_0]
    cs0 = compute_care_score(init, lam=0.5)
    if cs0["k_valid"] == 0 or cs0["entropy_valid"] >= tau_ent:
        target_k = k_max
    elif cs0["lower_margin"] >= 0.99:
        target_k = k_0
    else:
        target_k = k_mid
    used = pool[:target_k]
    cs = compute_care_score(used, lam=0.5)
    tok = sum(int(t.get("total_tokens", 0)) for t in used)
    return bool(cs["majority_answer"] is not None and cs["majority_correct"]), tok


def _run_problem_cisc_adaptive(
    pool: list[dict[str, Any]],
    cisc_map: dict[tuple[str, int], float | None],
    *,
    tau_cisc: float = 0.85,
    k_min: int = 2,
    k_max: int = 16,
) -> tuple[bool, int]:
    used: list[dict[str, Any]] = []
    for idx, tr in enumerate(pool[:k_max], start=1):
        used.append(tr)
        if idx >= k_min:
            ws = []
            for u in used:
                vc = cisc_map.get((u["problem_id"], int(u["sample_idx"])))
                ws.append(float(vc) / 100.0 if isinstance(vc, (int, float)) else 0.5)
            cs = compute_care_score(used, weights=ws, lam=0.5)
            if cs["k_valid"] >= 1 and cs["naive_score"] >= tau_cisc:
                break
    ws = [
        float(cisc_map.get((u["problem_id"], int(u["sample_idx"]))) or 50.0) / 100.0
        for u in used
    ]
    cs = compute_care_score(used, weights=ws, lam=0.5)
    tok = sum(int(t.get("total_tokens", 0)) for t in used)
    return bool(cs["majority_answer"] is not None and cs["majority_correct"]), tok


def _select_care_scale_fixed_prefix(
    pool: list[dict[str, Any]],
    *,
    tau_stop: float = 0.5,
    k_0: int = 2,
    k_max: int = 16,
) -> list[dict[str, Any]]:
    """Return stopped trace prefix under CARE-Scale Gate 1 + Gate 2 policy."""
    used: list[dict[str, Any]] = []
    for idx, tr in enumerate(pool[:k_max], start=1):
        used.append(tr)
        cs = compute_care_score(used, lam=0.5)
        if idx >= k_0:
            if cs["k_valid"] >= 1 and cs["lower_margin"] >= tau_stop:
                break
            if idx == k_0 and cs["m_trunc"] == k_0:
                break
    return used


def _run_problem_care_scale_fixed(
    pool: list[dict[str, Any]],
    *,
    tau_stop: float = 0.5,
    k_0: int = 2,
    k_max: int = 16,
) -> tuple[bool, int]:
    """CARE-Scale (Fixed-Cap): Gate 1 lower-bound safe stop + Gate 2 quagmire escape (stop widening)."""
    used = _select_care_scale_fixed_prefix(pool, tau_stop=tau_stop, k_0=k_0, k_max=k_max)
    cs = compute_care_score(used, lam=0.5)
    tok = sum(int(t.get("total_tokens", 0)) for t in used)
    return bool(cs["majority_answer"] is not None and cs["majority_correct"]), tok


def _run_problem_care_scale_escalation(
    pool: list[dict[str, Any]],
    *,
    tau_stop: float = 0.5,
    k_0: int = 2,
    k_max: int = 16,
    base_cap: int = 16384,
    escalate_k: int = 4,
) -> tuple[bool, int]:
    """CARE-Scale (Vertical Escalation 16k -> 32k): widen at 16k unless Gate 2 triggers 32k escalation."""
    used: list[dict[str, Any]] = []
    escalated = False
    for idx, tr in enumerate(pool[:k_max], start=1):
        if idx <= k_0 or not escalated:
            sim = simulate_trace_at_cap(tr, base_cap)
            used.append(sim)
            cs = compute_care_score(used, lam=0.5)
            if idx >= k_0 and cs["k_valid"] >= 1 and cs["lower_margin"] >= tau_stop:
                break
            if idx == k_0 and cs["m_trunc"] == k_0:
                escalated = True
                # Escalate vertically using native 32k traces on remaining slots up to escalate_k
                used = [tr_full for tr_full in pool[k_0 : min(len(pool), k_0 + escalate_k)]] + used
                break
        else:
            used.append(simulate_trace_at_cap(tr, base_cap))
    cs = compute_care_score(used, lam=0.5)
    tok = sum(int(t.get("total_tokens", 0)) for t in used)
    return bool(cs["majority_answer"] is not None and cs["majority_correct"]), tok


def calibrate_care_scale_on_dev60(
    dev_pools: dict[str, list[dict[str, Any]]],
    *,
    tau_grid: tuple[float, ...] = (0.35, 0.50, 0.65, 0.75),
    k0_grid: tuple[int, ...] = (2, 4),
    k_max: int = 16,
) -> dict[str, Any]:
    """Select (tau_stop, k_0) strictly on Dev-60 balancing accuracy and token efficiency."""
    pids = sorted(dev_pools.keys())
    best_score = -1e9
    best_cfg = {"tau_stop": 0.50, "k_0": 2}
    grid_rows: list[dict[str, Any]] = []

    for tau in tau_grid:
        for k0 in k0_grid:
            accs, toks = [], []
            for pid in pids:
                ok, tok = _run_problem_care_scale_fixed(dev_pools[pid], tau_stop=tau, k_0=k0, k_max=k_max)
                accs.append(1.0 if ok else 0.0)
                toks.append(tok)
            acc = float(np.mean(accs))
            mean_tok = float(np.mean(toks))
            # Accuracy per 100k tokens tie-broken by accuracy
            obj = acc - 0.05 * (mean_tok / (k_max * 10000.0))
            grid_rows.append({"tau_stop": tau, "k_0": k0, "acc": round(acc, 4), "mean_tokens": round(mean_tok, 1)})
            if obj > best_score:
                best_score = obj
                best_cfg = {"tau_stop": tau, "k_0": k0}
    return {"best": best_cfg, "grid": grid_rows}


def evaluate_care_scale_mc(
    test_pools: dict[str, list[dict[str, Any]]],
    *,
    cisc_map: dict[tuple[str, int], float | None] | None = None,
    tau_stop: float = 0.50,
    k_0: int = 2,
    k_max: int = 16,
    n_perms: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Fixed-SC, Naive Early-Stop, Entropy-Dynamic, CISC-Adaptive, and CARE-Scale across permutations."""
    rng = random.Random(seed)
    pre_pools = _precanonicalize_pools(test_pools)
    pids = sorted(pre_pools.keys())
    c_map = cisc_map or {}

    policies: dict[str, Any] = {
        "Fixed-SC-4": lambda p: _run_problem_fixed_sc(p, min(4, len(p))),
        "Fixed-SC-8": lambda p: _run_problem_fixed_sc(p, min(8, len(p))),
        "Fixed-SC-16": lambda p: _run_problem_fixed_sc(p, min(k_max, len(p))),
        "Naive-EarlyStop": lambda p: _run_problem_naive_early_stop(p, tau_naive=0.85, k_min=k_0, k_max=k_max),
        "Entropy-Dynamic": lambda p: _run_problem_entropy_dynamic(p, k_0=k_0, k_mid=max(k_0 + 2, k_max // 2), k_max=k_max),
        "CISC-Adaptive": lambda p: _run_problem_cisc_adaptive(p, c_map, tau_cisc=0.85, k_min=k_0, k_max=k_max),
        "CARE-Scale-Fixed": lambda p: _run_problem_care_scale_fixed(p, tau_stop=tau_stop, k_0=k_0, k_max=k_max),
        "CARE-Scale-Escalation": lambda p: _run_problem_care_scale_escalation(p, tau_stop=tau_stop, k_0=k_0, k_max=k_max),
    }

    acc_hist: dict[str, list[float]] = {k: [] for k in policies}
    tok_hist: dict[str, list[float]] = {k: [] for k in policies}

    for _ in range(n_perms):
        perm_pools = {pid: rng.sample(pre_pools[pid], len(pre_pools[pid])) for pid in pids}
        for name, fn in policies.items():
            ok_sum = 0
            tok_sum = 0
            for pid in pids:
                ok, tok = fn(perm_pools[pid])
                ok_sum += 1 if ok else 0
                tok_sum += tok
            acc_hist[name].append(ok_sum / max(1, len(pids)))
            tok_hist[name].append(tok_sum / max(1, len(pids)))

    summary: dict[str, Any] = {}
    for name in policies:
        summary[name] = {
            "accuracy": round(float(np.mean(acc_hist[name])), 4),
            "mean_tokens": round(float(np.mean(tok_hist[name])), 1),
        }
    return summary


def compute_quintile_budget_flow(
    pools: dict[str, list[dict[str, Any]]],
    *,
    tau_stop: float = 0.50,
    k_0: int = 2,
    k_max: int = 16,
) -> dict[str, Any]:
    """Slice problems into Q1..Q5 by initial k_0 risk (1 - care_conf) and track budget allocation shares."""
    pids = sorted(pools.keys())
    if not pids:
        return {"quintiles": []}

    scored: list[tuple[tuple[float, int, int, str], str]] = []
    for pid in pids:
        init = pools[pid][:k_0]
        cs0 = compute_care_score(init, lam=0.5)
        risk0 = 1.0 - float(cs0["care_conf"])
        tok0 = sum(int(t.get("total_tokens", 0)) for t in init)
        scored.append(((round(risk0, 6), int(cs0["m_trunc"]), tok0, pid), pid))
    scored.sort(key=lambda x: x[0])
    chunks = np.array_split(np.arange(len(scored)), 5)

    policies: dict[str, Any] = {
        "Entropy-Dynamic": lambda p: _run_problem_entropy_dynamic(p, k_0=k_0, k_mid=max(k_0 + 2, k_max // 2), k_max=k_max),
        "Naive-EarlyStop": lambda p: _run_problem_naive_early_stop(p, tau_naive=0.85, k_min=k_0, k_max=k_max),
        "CARE-Scale-Fixed": lambda p: _run_problem_care_scale_fixed(p, tau_stop=tau_stop, k_0=k_0, k_max=k_max),
        "CARE-Scale-Escalation": lambda p: _run_problem_care_scale_escalation(p, tau_stop=tau_stop, k_0=k_0, k_max=k_max),
    }

    q_rows: list[dict[str, Any]] = []
    tot_tokens_by_pol: dict[str, int] = {name: 0 for name in policies}
    per_q_data: list[dict[str, Any]] = []

    for q_idx, idxs in enumerate(chunks, start=1):
        if len(idxs) == 0:
            continue
        q_pids = [scored[int(i)][1] for i in idxs]
        mean_risk = float(np.mean([scored[int(i)][0][0] for i in idxs]))
        trunc_frac0 = float(np.mean([scored[int(i)][0][1] / max(1, k_0) for i in idxs]))
        pol_stats: dict[str, dict[str, Any]] = {}
        for name, fn in policies.items():
            ok_cnt = 0
            tok_sum = 0
            for pid in q_pids:
                ok, tok = fn(pools[pid])
                ok_cnt += 1 if ok else 0
                tok_sum += tok
            tot_tokens_by_pol[name] += tok_sum
            pol_stats[name] = {
                "acc": round(ok_cnt / len(q_pids), 4),
                "tokens": tok_sum,
                "mean_tokens": round(tok_sum / len(q_pids), 1),
            }
        per_q_data.append({
            "quintile": f"Q{q_idx}",
            "n": len(q_pids),
            "mean_init_risk": round(mean_risk, 4),
            "init_trunc_rate": round(trunc_frac0, 4),
            "policies": pol_stats,
        })

    for qd in per_q_data:
        for name, ps in qd["policies"].items():
            denom = tot_tokens_by_pol[name]
            ps["budget_share_pct"] = round(100.0 * ps["tokens"] / denom, 2) if denom > 0 else 0.0
        q_rows.append(qd)

    return {"quintiles": q_rows, "total_tokens_by_policy": tot_tokens_by_pol}
