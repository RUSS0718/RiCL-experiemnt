"""WP20: Fixed-resource productivity evaluation, non-degeneracy audit, and Pass@1 x H phase analysis.

Provides deterministic offline evaluators for:
  1. Five fixed-resource / fixed-latency metrics on paired per-problem traces:
       - Fixed total token budget (expected correct submissions via permutations)
       - Fixed USD budget (actual billed & uniform rate)
       - Fixed 1-hour wall-clock window under W workers (discrete-event queue)
       - Fixed global max API concurrency C_max (discrete-event shared semaphore)
       - Fixed risk cap + latency caps (maximum serviceable coverage)
  2. Formal comparison between general b*(h_k) and the degenerate single-horizon
     binary counting rule under continuous PRM weights, multi-checkpoint policies,
     and one-step stability constraints.
  3. Exact binomial DP analytical Pass@1 x H regime maps contrasting fixed K=8,
     Exact_Stop(H), and adaptive-horizon multi-checkpoint policies P/S.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .policy_engine import (
    DecisionConfig,
    PolicySpec,
    build_prefix_state,
    sanitize_prefix_traces,
)
from .sharp_parallel import (
    evaluate_certified_depth_decision,
    simulate_safe_parallel_path,
    simulate_serial_certified_path,
)
from .stopping_theory import _validate_checkpoints


def _as_prob_arrays(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        raise ValueError("Arm records must be non-empty")
    accepted = np.asarray([bool(r["accepted"]) for r in records], dtype=bool)
    correct = np.asarray([bool(r["accepted"]) and bool(r["correct"]) for r in records], dtype=bool)
    wrong = np.asarray([bool(r["accepted"]) and (not bool(r["correct"])) for r in records], dtype=bool)
    tokens = np.asarray([float(r.get("tokens_all_in") or 0.0) for r in records], dtype=np.float64)
    usd_actual = np.asarray(
        [float(r.get("usd_actual") if r.get("usd_actual") is not None else (r.get("usd_all_in") or 0.0)) for r in records],
        dtype=np.float64,
    )
    usd_uniform = np.asarray(
        [
            float(
                r.get("usd_uniform")
                if r.get("usd_uniform") is not None
                else (r.get("usd_actual") if r.get("usd_actual") is not None else (r.get("usd_all_in") or 0.0))
            )
            for r in records
        ],
        dtype=np.float64,
    )
    wall_s = np.asarray([float(r.get("wall_s") if r.get("wall_s") is not None else (r.get("problem_wall_s") or 0.0)) for r in records], dtype=np.float64)

    batch_sizes_list: list[list[int]] = []
    batch_slot_lats_list: list[list[list[float]]] = []
    for r in records:
        bs = [int(x) for x in (r.get("batch_sizes") or [int(r.get("calls_dispatched") or 1)])]
        lats = [float(x) for x in (r.get("slot_latencies") or [])]
        if len(lats) != sum(bs):
            # Fallback to uniform split of problem wall time across rounds if individual slot latencies missing
            waits = [float(x) for x in (r.get("batch_waits") or [])]
            lats = []
            for r_idx, b in enumerate(bs):
                w = waits[r_idx] if r_idx < len(waits) else float(r.get("wall_s") or r.get("problem_wall_s") or 0.0) / max(1, len(bs))
                lats.extend([w] * b)
        grouped: list[list[float]] = []
        pos = 0
        for b in bs:
            grouped.append(lats[pos : pos + b])
            pos += b
        batch_sizes_list.append(bs)
        batch_slot_lats_list.append(grouped)

    return {
        "n": n,
        "accepted": accepted,
        "correct": correct,
        "wrong": wrong,
        "tokens": tokens,
        "usd_actual": usd_actual,
        "usd_uniform": usd_uniform,
        "wall_s": wall_s,
        "batch_sizes": batch_sizes_list,
        "slot_lats_by_round": batch_slot_lats_list,
    }


def _cyclic_budget_stats(
    costs: np.ndarray,
    correct: np.ndarray,
    wrong: np.ndarray,
    budgets: Sequence[float],
    *,
    n_perms: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, float]]:
    """Estimate expected correct & wrong completions under cyclic random problem streams."""
    n = int(costs.size)
    max_b = float(max(budgets)) if budgets else 0.0
    min_pos = float(np.min(costs[costs > 0.0])) if np.any(costs > 0.0) else 1.0
    max_cycles = max(1, math.ceil(max_b / max(min_pos * n, 1e-9)) + 2)

    cor_acc = {float(b): np.zeros(n_perms, dtype=np.float64) for b in budgets}
    wrg_acc = {float(b): np.zeros(n_perms, dtype=np.float64) for b in budgets}
    tot_acc = {float(b): np.zeros(n_perms, dtype=np.float64) for b in budgets}

    sorted_b = sorted(float(b) for b in budgets)
    for p_i in range(n_perms):
        idx_seq = np.concatenate([rng.permutation(n) for _ in range(max_cycles)])
        c_seq = np.cumsum(costs[idx_seq])
        cor_seq = np.cumsum(correct[idx_seq].astype(np.int64))
        wrg_seq = np.cumsum(wrong[idx_seq].astype(np.int64))
        for b in sorted_b:
            cnt = int(np.searchsorted(c_seq, b, side="right"))
            tot_acc[b][p_i] = float(cnt)
            if cnt > 0:
                cor_acc[b][p_i] = float(cor_seq[cnt - 1])
                wrg_acc[b][p_i] = float(wrg_seq[cnt - 1])

    out: dict[str, dict[str, float]] = {}
    for b in sorted_b:
        key = f"{b:g}"
        out[key] = {
            "budget": b,
            "correct_mean": round(float(np.mean(cor_acc[b])), 3),
            "correct_sd": round(float(np.std(cor_acc[b], ddof=1)) if n_perms > 1 else 0.0, 3),
            "wrong_mean": round(float(np.mean(wrg_acc[b])), 3),
            "completed_mean": round(float(np.mean(tot_acc[b])), 3),
        }
    return out


def _simulate_worker_window(
    wall_s: np.ndarray,
    correct: np.ndarray,
    wrong: np.ndarray,
    *,
    window_s: float,
    worker_counts: Sequence[int],
    n_perms: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, float]]:
    """Simulate cyclic multi-worker first-come problem completion within a fixed service window."""
    n = int(wall_s.size)
    mean_w = max(float(np.mean(wall_s)), 1e-3)
    sim_win = 100.0 * mean_w if float(window_s) / mean_w > 200.0 else float(window_s)
    scale = float(window_s) / sim_win
    max_workers = max(int(w) for w in worker_counts)
    est_cycles = max(2, math.ceil((max_workers * sim_win / mean_w) / n) + 3)

    out: dict[str, dict[str, float]] = {}
    for w_cnt in worker_counts:
        cors = np.zeros(n_perms, dtype=np.float64)
        wrgs = np.zeros(n_perms, dtype=np.float64)
        tots = np.zeros(n_perms, dtype=np.float64)
        for p_i in range(n_perms):
            perm = np.concatenate([rng.permutation(n) for _ in range(est_cycles)])
            heap = [0.0] * int(w_cnt)
            heapq.heapify(heap)
            cor_c = wrg_c = tot_c = 0
            pos = 0
            while True:
                t_start = heap[0]
                if t_start >= sim_win:
                    break
                if pos >= perm.size:
                    perm = np.concatenate([perm, rng.permutation(n)])
                idx = int(perm[pos])
                pos += 1
                t_end = t_start + float(wall_s[idx])
                heapq.heapreplace(heap, t_end)
                if t_end <= sim_win + 1e-9:
                    tot_c += 1
                    if correct[idx]:
                        cor_c += 1
                    elif wrong[idx]:
                        wrg_c += 1
            cors[p_i] = float(cor_c) * scale
            wrgs[p_i] = float(wrg_c) * scale
            tots[p_i] = float(tot_c) * scale
        out[str(int(w_cnt))] = {
            "workers": int(w_cnt),
            "window_s": float(window_s),
            "correct_mean": round(float(np.mean(cors)), 3),
            "correct_sd": round(float(np.std(cors, ddof=1)) if n_perms > 1 else 0.0, 3),
            "wrong_mean": round(float(np.mean(wrgs)), 3),
            "completed_mean": round(float(np.mean(tots)), 3),
        }
    return out


def _simulate_one_concurrency_perm(
    n: int,
    correct: np.ndarray,
    wrong: np.ndarray,
    slot_lats_by_round: list[list[list[float]]],
    *,
    cap: int,
    sim_horizon: float,
    rng: np.random.Generator,
) -> tuple[int, int, int, float, list[float]]:
    stream_idx = 0
    stream = rng.permutation(n)
    seq_id = 0
    open_probs: dict[int, dict[str, Any]] = {}
    in_flight_slots: list[tuple[float, int, int]] = []
    avail = cap
    now = 0.0
    busy_slot_sec = 0.0
    done_cor = done_wrg = done_tot = 0
    sojourns: list[float] = []

    def _next_prob() -> tuple[int, dict[str, Any]]:
        nonlocal stream_idx, stream, seq_id
        if stream_idx >= stream.size:
            stream = rng.permutation(n)
            stream_idx = 0
        raw_idx = int(stream[stream_idx])
        stream_idx += 1
        sid = seq_id
        seq_id += 1
        rounds = slot_lats_by_round[raw_idx]
        return sid, {
            "raw_idx": raw_idx,
            "start_t": now,
            "round_idx": 0,
            "slot_cursor": 0,
            "pending_in_round": len(rounds[0]),
            "rounds": rounds,
        }

    while len(open_probs) < cap:
        sid, state = _next_prob()
        open_probs[sid] = state

    def _dispatch_ready() -> None:
        nonlocal avail, busy_slot_sec
        if avail <= 0:
            return
        candidates = sorted(
            open_probs.items(),
            key=lambda kv: (-kv[1]["round_idx"], kv[0]),
        )
        for sid, st in candidates:
            if avail <= 0:
                break
            r_lats = st["rounds"][st["round_idx"]]
            while st["slot_cursor"] < len(r_lats) and avail > 0:
                dur = max(0.001, float(r_lats[st["slot_cursor"]]))
                st["slot_cursor"] += 1
                avail -= 1
                fin_t = now + dur
                busy_slot_sec += max(0.0, min(fin_t, sim_horizon) - now)
                heapq.heappush(in_flight_slots, (fin_t, sid, st["round_idx"]))

    _dispatch_ready()
    while in_flight_slots and in_flight_slots[0][0] <= sim_horizon + 1e-9:
        fin_t, _, _ = in_flight_slots[0]
        now = fin_t
        while in_flight_slots and in_flight_slots[0][0] <= now + 1e-12:
            _, sid, _ = heapq.heappop(in_flight_slots)
            avail += 1
            st = open_probs[sid]
            st["pending_in_round"] -= 1
            if st["pending_in_round"] == 0:
                st["round_idx"] += 1
                if st["round_idx"] >= len(st["rounds"]):
                    raw_idx = st["raw_idx"]
                    done_tot += 1
                    if correct[raw_idx]:
                        done_cor += 1
                    elif wrong[raw_idx]:
                        done_wrg += 1
                    sojourns.append(now - float(st["start_t"]))
                    del open_probs[sid]
                    new_sid, new_st = _next_prob()
                    open_probs[new_sid] = new_st
                else:
                    nxt = st["rounds"][st["round_idx"]]
                    st["slot_cursor"] = 0
                    st["pending_in_round"] = len(nxt)
        _dispatch_ready()

    return done_cor, done_wrg, done_tot, busy_slot_sec, sojourns


def _simulate_shared_concurrency_window(
    arrays: Mapping[str, Any],
    *,
    window_s: float,
    concurrency_caps: Sequence[int],
    n_perms: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, float]]:
    """Simulate discrete-event round-based dispatch sharing a global C_max API permit semaphore.

    Backlog keeps up to ``max_open = C_max`` problems open simultaneously; active rounds dispatch
    ready slots into the shared permit pool FIFO (preferring higher-progress problems to minimize
    head-of-line stalling). Each slot holds 1 permit for its realized ``slot_wall_s``.
    """
    n = int(arrays["n"])
    correct = arrays["correct"]
    wrong = arrays["wrong"]
    slot_lats_by_round: list[list[list[float]]] = arrays["slot_lats_by_round"]
    total_slot_time_mean = max(
        1e-3,
        float(sum(sum(sum(r) for r in rounds) for rounds in slot_lats_by_round)) / n,
    )

    out: dict[str, dict[str, float]] = {}
    for c_max in concurrency_caps:
        cap = int(c_max)
        if float(window_s) * cap / total_slot_time_mean > 400.0:
            sim_horizon = max(1e-3, 100.0 * total_slot_time_mean / max(1, cap))
        else:
            sim_horizon = max(float(window_s), 2.0 * total_slot_time_mean / max(1, cap) * 10.0)
        cor_rates = np.zeros(n_perms, dtype=np.float64)
        wrg_rates = np.zeros(n_perms, dtype=np.float64)
        tot_rates = np.zeros(n_perms, dtype=np.float64)
        sojourns: list[float] = []
        busy_fracs = np.zeros(n_perms, dtype=np.float64)

        for p_i in range(n_perms):
            done_cor, done_wrg, done_tot, busy_slot_sec, p_soj = _simulate_one_concurrency_perm(
                n,
                correct,
                wrong,
                slot_lats_by_round,
                cap=cap,
                sim_horizon=sim_horizon,
                rng=rng,
            )
            sojourns.extend(p_soj)
            scale = float(window_s) / sim_horizon
            cor_rates[p_i] = float(done_cor) * scale
            wrg_rates[p_i] = float(done_wrg) * scale
            tot_rates[p_i] = float(done_tot) * scale
            busy_fracs[p_i] = min(1.0, busy_slot_sec / max(1e-9, cap * sim_horizon))

        out[str(cap)] = {
            "max_concurrency": cap,
            "window_s": float(window_s),
            "sim_horizon_s": round(sim_horizon, 1),
            "correct_per_hour_mean": round(float(np.mean(cor_rates)), 3),
            "wrong_per_hour_mean": round(float(np.mean(wrg_rates)), 3),
            "completed_per_hour_mean": round(float(np.mean(tot_rates)), 3),
            "sojourn_mean_s": round(float(np.mean(sojourns)) if sojourns else 0.0, 2),
            "slot_utilization_pct": round(float(np.mean(busy_fracs)) * 100.0, 2),
        }
    return out


def _evaluate_sla_coverage(
    arrays: Mapping[str, Any],
    *,
    risk_caps: Sequence[float],
    mean_latency_caps_s: Sequence[float],
    p95_latency_caps_s: Sequence[float],
) -> dict[str, Any]:
    """Check serviceability under joint selective risk and mean/P95 latency SLAs."""
    n = int(arrays["n"])
    ans = int(np.sum(arrays["accepted"]))
    cor = int(np.sum(arrays["correct"]))
    wrg = int(np.sum(arrays["wrong"]))
    cov_pct = 100.0 * ans / n
    c100_pct = 100.0 * cor / n
    risk = float(wrg / ans) if ans > 0 else 0.0
    mean_wall = float(np.mean(arrays["wall_s"]))
    p95_wall = float(np.percentile(arrays["wall_s"], 95))

    grid: list[dict[str, Any]] = []
    for r_cap in risk_caps:
        for l_mean in mean_latency_caps_s:
            for l_p95 in p95_latency_caps_s:
                ok = bool(risk <= float(r_cap) + 1e-12 and mean_wall <= float(l_mean) and p95_wall <= float(l_p95))
                grid.append(
                    {
                        "risk_cap": float(r_cap),
                        "mean_wall_cap_s": float(l_mean),
                        "p95_wall_cap_s": float(l_p95),
                        "feasible": ok,
                        "serviceable_cov_pct": round(cov_pct if ok else 0.0, 2),
                        "serviceable_c100_pct": round(c100_pct if ok else 0.0, 2),
                    }
                )
    return {
        "cov_pct": round(cov_pct, 2),
        "c100_pct": round(c100_pct, 2),
        "risk_pct": round(risk * 100.0, 2),
        "mean_wall_s": round(mean_wall, 2),
        "p95_wall_s": round(p95_wall, 2),
        "feasible_cells": sum(1 for cell in grid if cell["feasible"]),
        "total_cells": len(grid),
        "sla_grid": grid,
    }


def evaluate_fixed_resource_productivity(
    arm_records: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    token_budgets: Sequence[float] = (2_000_000.0, 5_000_000.0, 10_000_000.0),
    usd_budgets: Sequence[float] = (10.0, 20.0, 30.0),
    window_seconds: float = 3600.0,
    worker_counts: Sequence[int] = (1, 4, 8),
    concurrency_caps: Sequence[int] = (8, 16, 32),
    risk_caps: Sequence[float] = (0.025, 0.05),
    mean_latency_caps_s: Sequence[float] = (300.0, 500.0, 700.0, 900.0),
    p95_latency_caps_s: Sequence[float] = (1500.0, 2500.0, 3500.0, 5000.0),
    n_perms: int = 1000,
    n_queue_perms: int = 200,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute all 5 fixed-resource / fixed-latency metrics across strategy arms."""
    if not arm_records:
        raise ValueError("arm_records must be non-empty")

    results: dict[str, Any] = {}
    for arm_name, recs in arm_records.items():
        arrays = _as_prob_arrays(recs)
        # Common Random Numbers across arms so paired comparisons are invariant to arm dict order.
        rng_tok = np.random.default_rng(seed + 101)
        rng_usd = np.random.default_rng(seed + 202)
        rng_uusd = np.random.default_rng(seed + 303)
        rng_win = np.random.default_rng(seed + 404)
        rng_conc = np.random.default_rng(seed + 505)

        tot_cor = int(np.sum(arrays["correct"]))
        tot_wrg = int(np.sum(arrays["wrong"]))
        tot_ans = int(np.sum(arrays["accepted"]))
        tot_tok = float(np.sum(arrays["tokens"]))
        tot_usd_act = float(np.sum(arrays["usd_actual"]))
        tot_usd_uni = float(np.sum(arrays["usd_uniform"]))
        tot_wall = float(np.sum(arrays["wall_s"]))

        results[arm_name] = {
            "n_problems": arrays["n"],
            "correct_count": tot_cor,
            "wrong_count": tot_wrg,
            "abstain_count": arrays["n"] - tot_ans,
            "efficiency_rates": {
                "correct_per_1m_tokens": round(tot_cor / max(1e-9, tot_tok / 1e6), 3),
                "correct_per_10usd_actual": round(tot_cor / max(1e-9, tot_usd_act / 10.0), 3),
                "correct_per_10usd_uniform": round(tot_cor / max(1e-9, tot_usd_uni / 10.0), 3),
                "correct_per_hour_w1": round(tot_cor / max(1e-9, tot_wall / 3600.0), 3),
            },
            "fixed_token_budgets": _cyclic_budget_stats(
                arrays["tokens"], arrays["correct"], arrays["wrong"], token_budgets, n_perms=n_perms, rng=rng_tok
            ),
            "fixed_usd_actual_budgets": _cyclic_budget_stats(
                arrays["usd_actual"], arrays["correct"], arrays["wrong"], usd_budgets, n_perms=n_perms, rng=rng_usd
            ),
            "fixed_usd_uniform_budgets": _cyclic_budget_stats(
                arrays["usd_uniform"], arrays["correct"], arrays["wrong"], usd_budgets, n_perms=n_perms, rng=rng_uusd
            ),
            "fixed_window_workers": _simulate_worker_window(
                arrays["wall_s"],
                arrays["correct"],
                arrays["wrong"],
                window_s=window_seconds,
                worker_counts=worker_counts,
                n_perms=n_queue_perms,
                rng=rng_win,
            ),
            "fixed_max_concurrency": _simulate_shared_concurrency_window(
                arrays,
                window_s=window_seconds,
                concurrency_caps=concurrency_caps,
                n_perms=n_queue_perms,
                rng=rng_conc,
            ),
            "sla_coverage": _evaluate_sla_coverage(
                arrays,
                risk_caps=risk_caps,
                mean_latency_caps_s=mean_latency_caps_s,
                p95_latency_caps_s=p95_latency_caps_s,
            ),
        }
    return results


def compute_naive_binary_counting_batch(
    k: int,
    w1: float,
    *,
    horizon: int,
    tau: float,
    max_batch_size: int,
    shrink_m: float = 1.0,
) -> int:
    """Return degenerate binary single-horizon batch rule ``min(B, H-k, ceil(T-w1), ceil(R-k+w1))``.

    This coincides identically with ``b*(h_k)`` ONLY for single-endpoint ``Exact_Stop`` / ``Full``
    under binary ``{0, 1}`` weights without intermediate checkpoints or stability guards.
    """
    if k < 0 or k > horizon:
        raise ValueError(f"k={k} outside 0..{horizon}")
    if k == horizon:
        return 0
    acc_thresh = math.ceil(float(tau) * (float(horizon) + float(shrink_m)) - 1e-12)
    rej_thresh = (int(horizon) + 1) - acc_thresh
    upper_accept = math.ceil(float(acc_thresh) - float(w1))
    upper_reject = math.ceil(float(rej_thresh) - float(k) + float(w1))
    return max(1, min(int(max_batch_size), int(horizon) - int(k), upper_accept, upper_reject))


def audit_naive_counting_vs_bstar(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    weights: Sequence[Sequence[float]],
    policy_spec: PolicySpec,
    decision_cfg: DecisionConfig,
    *,
    checkable_depths: Sequence[int],
    max_batch_size: int,
    slot2_distinct_family: bool | None = None,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
) -> dict[str, Any]:
    """Compare true general ``b*(h_k)`` vs the degenerate binary counting rule along real paths."""
    h = int(policy_spec.horizon)
    d_cps = _validate_checkpoints(checkable_depths, h)
    d_set = set(d_cps)
    s2_distinct = bool(policy_spec.het_tier1_agree) if slot2_distinct_family is None else bool(slot2_distinct_family)

    total_batches = 0
    batch_mismatch_count = 0
    bstar_overshoot_violations = 0
    bstar_serial_mismatches = 0
    naive_overshoot_problems = 0
    naive_total_extra_calls = 0
    naive_total_overshoot_depths = 0
    bstar_ks: list[int] = []
    bstar_rounds: list[int] = []
    naive_calls_list: list[int] = []
    naive_rounds_list: list[int] = []

    for seq_raw, ws_raw in zip(paths, weights, strict=True):
        seq = list(seq_raw[:h])
        ws = [float(x) for x in ws_raw[:h]]

        # 1. Exact serial reference
        ser_res = simulate_serial_certified_path(
            seq,
            ws,
            policy_spec,
            decision_cfg,
            checkable_depths=d_cps,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
        )
        k_ser = int(ser_res["k_used"])

        # 2. Exact general b*(h_k) replay
        p2_res = simulate_safe_parallel_path(
            seq,
            ws,
            policy_spec,
            decision_cfg,
            checkable_depths=d_cps,
            max_batch_size=max_batch_size,
            slot2_distinct_family=s2_distinct,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            verify_against_serial=False,
        )
        if int(p2_res["extra_calls"]) > 0:
            bstar_overshoot_violations += 1
        if (
            int(p2_res["k_used"]) != k_ser
            or bool(p2_res["accepted"]) != bool(ser_res["accepted"])
            or p2_res["canonical_answer"] != ser_res["canonical_answer"]
        ):
            bstar_serial_mismatches += 1
        bstar_ks.append(int(p2_res["k_used"]))
        bstar_rounds.append(int(p2_res["n_rounds"]))

        # Depth-by-depth batch discrepancy along the causal b*(h_k) prefix trajectory
        k_cur = 0
        for b_real in p2_res["batch_sizes"]:
            total_batches += 1
            if k_cur == 0:
                w1 = 0.0
            else:
                st = build_prefix_state(
                    sanitize_prefix_traces(seq, k_cur),
                    ws[:k_cur],
                    horizon=h,
                    k=k_cur,
                    cluster_mode=cluster_mode,
                    angle_mode=angle_mode,
                )
                w1 = float(st.w1)
            b_naive = compute_naive_binary_counting_batch(
                k_cur,
                w1,
                horizon=h,
                tau=decision_cfg.tau,
                max_batch_size=max_batch_size,
                shrink_m=policy_spec.shrink_m,
            )
            if int(b_real) != int(b_naive):
                batch_mismatch_count += 1
            k_cur += int(b_real)

        # 3. Full closed-loop rollout using the naive counting batch rule
        k_nv = 0
        nv_rounds = 0
        nv_halted_k: int | None = None
        while k_nv < h:
            w1_nv = (
                0.0
                if k_nv == 0
                else float(
                    build_prefix_state(
                        sanitize_prefix_traces(seq, k_nv),
                        ws[:k_nv],
                        horizon=h,
                        k=k_nv,
                        cluster_mode=cluster_mode,
                        angle_mode=angle_mode,
                    ).w1
                )
            )
            b_step = compute_naive_binary_counting_batch(
                k_nv,
                w1_nv,
                horizon=h,
                tau=decision_cfg.tau,
                max_batch_size=max_batch_size,
                shrink_m=policy_spec.shrink_m,
            )
            b_step = min(b_step, h - k_nv)
            k_prev = k_nv
            k_nv += b_step
            nv_rounds += 1
            for chk in range(k_prev + 1, k_nv + 1):
                if chk not in d_set:
                    continue
                st_chk = build_prefix_state(
                    sanitize_prefix_traces(seq, chk),
                    ws[:chk],
                    horizon=h,
                    k=chk,
                    cluster_mode=cluster_mode,
                    angle_mode=angle_mode,
                )
                dec = evaluate_certified_depth_decision(st_chk, policy_spec, decision_cfg, checkable_depths=d_cps)
                if dec["action"] != "continue":
                    nv_halted_k = chk
                    break
            if nv_halted_k is not None:
                break

        naive_calls_list.append(k_nv)
        naive_rounds_list.append(nv_rounds)
        extra = k_nv - k_ser
        if extra > 0:
            naive_overshoot_problems += 1
            naive_total_extra_calls += extra
            naive_total_overshoot_depths += 1

    n_probs = len(paths)
    return {
        "n_problems": n_probs,
        "policy": policy_spec.name,
        "checkpoints": list(policy_spec.checkpoints),
        "horizon": h,
        "tau": float(decision_cfg.tau),
        "total_batches": total_batches,
        "batch_mismatch_count": batch_mismatch_count,
        "batch_mismatch_rate": round(batch_mismatch_count / max(1, total_batches), 4),
        "bstar_overshoot_violations": bstar_overshoot_violations,
        "bstar_serial_mismatches": bstar_serial_mismatches,
        "bstar_mean_k": round(float(np.mean(bstar_ks)), 4),
        "bstar_mean_rounds": round(float(np.mean(bstar_rounds)), 4),
        "naive_overshoot_problems": naive_overshoot_problems,
        "naive_overshoot_problem_rate": round(naive_overshoot_problems / max(1, n_probs), 4),
        "naive_total_extra_calls": naive_total_extra_calls,
        "naive_mean_extra_calls": round(naive_total_extra_calls / max(1, n_probs), 4),
        "naive_mean_calls_dispatched": round(float(np.mean(naive_calls_list)), 4),
        "naive_mean_rounds": round(float(np.mean(naive_rounds_list)), 4),
    }


def _analytic_multiclass_metrics(
    p: float,
    horizon: int,
    tau: float,
    *,
    policy_name: str,
    checkpoints: Sequence[int],
    wrong_concentration: float = 1.0,
    shrink_m: float = 1.0,
) -> dict[str, float]:
    """Exact 3-state multinomial DP (correct, top distractor, dispersed singletons) over ``k = 1..H``."""
    h = int(horizon)
    alpha = float(wrong_concentration)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"wrong_concentration must be in [0, 1], got {wrong_concentration}")
    cps = {int(c) for c in checkpoints}
    cps.add(h)

    p_cor = float(p)
    p_dom = alpha * (1.0 - p_cor)
    p_disp = (1.0 - alpha) * (1.0 - p_cor)

    dp = np.zeros((h + 1, h + 1), dtype=np.float64)
    dp[0, 0] = 1.0
    acc_cor = 0.0
    acc_wrg = 0.0
    abstain = 0.0
    exp_k = 0.0

    for k in range(1, h + 1):
        nxt = np.zeros((h + 1, h + 1), dtype=np.float64)
        nxt[1 : k + 1, :k] += dp[:k, :k] * p_cor
        nxt[:k, 1 : k + 1] += dp[:k, :k] * p_dom
        if p_disp != 0.0:
            nxt[:k, :k] += dp[:k, :k] * p_disp

        still = np.zeros((h + 1, h + 1), dtype=np.float64)
        for c in range(k + 1):
            for d in range(k + 1 - c):
                pr = float(nxt[c, d])
                if pr == 0.0:
                    continue
                s = k - c - d
                counts = sorted([x for x in (c, d) if x > 0] + [1] * min(s, 2), reverse=True)
                w1 = counts[0]
                w2 = counts[1] if len(counts) > 1 else 0
                tie = w1 == w2
                leader_is_cor = (c > d) and (c > (1 if s > 0 else 0))
                s1 = float(w1) / (float(k) + float(shrink_m)) if policy_name in ("P", "S") and k < h else float(w1) / (float(h) + float(shrink_m))
                if k == h:
                    s_end = float(w1) / (float(h) + float(shrink_m))
                    if (not tie) and (s_end >= float(tau) - 1e-12):
                        if leader_is_cor:
                            acc_cor += pr
                        else:
                            acc_wrg += pr
                    else:
                        abstain += pr
                    exp_k += k * pr
                    continue

                if k in cps:
                    if policy_name == "Exact_Stop":
                        thresh = float(tau) * (float(h) + float(shrink_m))
                        if (not tie) and float(w1) >= thresh - 1e-12:
                            if leader_is_cor:
                                acc_cor += pr
                            else:
                                acc_wrg += pr
                            exp_k += k * pr
                            continue
                        if float(w1) + float(h - k) < thresh - 1e-12:
                            abstain += pr
                            exp_k += k * pr
                            continue
                    elif policy_name == "P":
                        if (not tie) and (s1 >= float(tau) - 1e-12):
                            if leader_is_cor:
                                acc_cor += pr
                            else:
                                acc_wrg += pr
                            exp_k += k * pr
                            continue
                    elif policy_name == "S":
                        # Stable across one extra wrong vote (to runner-up) -> w1 - w2 >= 2 and w1/(k+1+m) >= tau
                        s_next = float(w1) / (float(k + 1) + float(shrink_m))
                        if (not tie) and (s1 >= float(tau) - 1e-12) and (w1 - w2 >= 2) and (s_next >= float(tau) - 1e-12):
                            if leader_is_cor:
                                acc_cor += pr
                            else:
                                acc_wrg += pr
                            exp_k += k * pr
                            continue
                    # Rejection prune for S/P: if best possible terminal weight < tau*(H+m)
                    if float(w1 + (h - k)) < float(tau) * (float(h) + float(shrink_m)) - 1e-12:
                        abstain += pr
                        exp_k += k * pr
                        continue

                still[c, d] = pr
        dp = still

    cov = acc_cor + acc_wrg
    risk = (acc_wrg / cov) if cov > 0.0 else 0.0
    return {
        "c100_pct": round(acc_cor * 100.0, 2),
        "cov_pct": round(cov * 100.0, 2),
        "risk_pct": round(risk * 100.0, 2),
        "abstain_pct": round(abstain * 100.0, 2),
        "expected_k": round(exp_k, 3),
    }


def compute_pass1_horizon_regime_map(
    p_grid: Sequence[float] = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90),
    taus: Sequence[float] = (0.35, 0.55),
    *,
    wrong_concentrations: Sequence[float] = (0.35, 1.0),
    shrink_m: float = 1.0,
) -> list[dict[str, Any]]:
    """Compute exact multiclass DP phase map contrasting H=8, H=32 Exact, and P/S(4,8,16,32)."""
    rows: list[dict[str, Any]] = []
    for alpha in wrong_concentrations:
        for tau in taus:
            for p in p_grid:
                m_ex8 = _analytic_multiclass_metrics(
                    p, 8, tau, policy_name="Exact_Stop", checkpoints=(2, 4, 6, 8), wrong_concentration=alpha, shrink_m=shrink_m
                )
                m_ex32 = _analytic_multiclass_metrics(
                    p,
                    32,
                    tau,
                    policy_name="Exact_Stop",
                    checkpoints=tuple(range(2, 33, 2)),
                    wrong_concentration=alpha,
                    shrink_m=shrink_m,
                )
                m_p32 = _analytic_multiclass_metrics(
                    p, 32, tau, policy_name="P", checkpoints=(4, 8, 16, 32), wrong_concentration=alpha, shrink_m=shrink_m
                )
                m_s32 = _analytic_multiclass_metrics(
                    p, 32, tau, policy_name="S", checkpoints=(4, 8, 16, 32), wrong_concentration=alpha, shrink_m=shrink_m
                )
                c100_gain_p = round(m_p32["c100_pct"] - m_ex8["c100_pct"], 2)
                c100_gain_s = round(m_s32["c100_pct"] - m_ex8["c100_pct"], 2)
                if float(p) <= float(alpha) * (1.0 - float(p)) + 1e-12:
                    regime = "adversarial_dominance"
                elif float(p) < float(tau) - 1e-12 and c100_gain_s < 0.0:
                    regime = "sub_threshold"
                elif m_ex8["c100_pct"] >= 90.0 or c100_gain_s < 2.0:
                    regime = "saturated"
                elif c100_gain_s >= 5.0:
                    regime = "high_scaling_roi"
                else:
                    regime = "moderate_scaling_roi"
                rows.append(
                    {
                        "wrong_concentration": float(alpha),
                        "tau": float(tau),
                        "pass_at_1": float(p),
                        "regime": regime,
                        "Exact_H8": m_ex8,
                        "Exact_H32": m_ex32,
                        "P_4_8_16_32": m_p32,
                        "S_4_8_16_32": m_s32,
                        "delta_c100_P32_vs_Exact8_pp": c100_gain_p,
                        "delta_c100_S32_vs_Exact8_pp": c100_gain_s,
                        "delta_k_P32_vs_Exact32": round(m_p32["expected_k"] - m_ex32["expected_k"], 3),
                    }
                )
    return rows


__all__ = [
    "audit_naive_counting_vs_bstar",
    "compute_naive_binary_counting_batch",
    "compute_pass1_horizon_regime_map",
    "evaluate_fixed_resource_productivity",
]
