"""WP-17 Direction E (Offline Foundation): Queue Replay, Async Slot-Stealing Simulator & Crossover Curves.

Implements E1 & E2 offline discrete-event queueing analysis from Issue #83:
  E1) Replays ``B3 v3`` per-block empirical live traces (``6``-problem blocks vs ``36``-problem pool)
      and validates against actual observed ``B3 v3`` live wall times at ``C=4`` and ``C=8``.
  E2) Compares 4 queue schedulers across ``C in {2, 4, 8, 16}`` and batch sizes ``N in {6, 12, 24, 36, 72}``:
        - ``TierSync_Block6`` (6-problem block barrier matching B3 v3)
        - ``TierSync_GlobalBarrier`` (active wave barrier synchronized across tiers)
        - ``PerProb_Tiered_2C`` (pooled FIFO with ``p_workers=2*C``)
        - ``ProblemAsync_SlotSteal`` (deep pool + continuation-priority slot-stealing)
      Verifies lossless policy invariance (identical ``accepted``, ``correct``, ``tokens``) while
      measuring wall time, slot utilization, ``prob/hr``, ``vc/hr``, speedup vs ``Fixed_K8``, and ``P95`` sojourn.
  E3) Sweeps PRM per-tier latency ``prm_step_s in {0.05, 0.25, 1.0, 2.5}`` and builds Figure E.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import heapq
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers
from scripts.run_pact_wp16_modern_budget_and_queue import LIVE_B3V3_DIR, _load_live_k8_paths
from scripts.wp16_evaluators import prefix_decisions_safe
from scripts.wp17_common import WP17_OUT_ROOT, load_jsonl

DIR_E_OUT = WP17_OUT_ROOT / "dir_e"
PRUNE_EPS = 1e-12


def _tile_paths(base_paths: list[list[dict[str, Any]]], target_n: int) -> list[list[dict[str, Any]]]:
    """Deterministically tile empirical live paths to reach batch size ``target_n``."""
    out: list[list[dict[str, Any]]] = []
    n_base = len(base_paths)
    for i in range(target_n):
        out.append(base_paths[i % n_base])
    return out


def _evaluate_policy_decision(
    pname: str,
    trs: list[dict[str, Any]],
    *,
    is_last: bool,
    horizon: int,
    tau: float,
    shrink_m: float,
    cutoff: float,
) -> tuple[bool, bool, bool]:
    """Apply exact policy stopping rule at checkpoint ``k_sz = len(trs)`` -> ``(stop, acc, corr)``."""
    k_sz = len(trs)
    ws = [0.0 if t.get("skip_prm") else float(t.get("ep1_prob", 0.0)) for t in trs]
    res, _ = compute_tpcs_support(trs, ws, variant="full_tpcs")
    has = res["majority_answer"] is not None
    corr = bool(has and res["majority_correct"])
    s_shr = float(res["winner_weight_sum"]) / (float(k_sz) + float(shrink_m))

    if pname == "Fixed_K8":
        acc = bool(has and s_shr >= tau)
        return True, acc, bool(acc and corr)

    if pname == "Exact_Stop":
        if not is_last:
            cans = ensure_canonical_answers(trs)
            masses: dict[str, float] = {}
            for tr_i, c_i, w_i in zip(trs, cans, ws, strict=True):
                if (not tr_i.get("is_length_truncated")) and (c_i is not None) and (not tr_i.get("skip_prm")):
                    masses[c_i] = masses.get(c_i, 0.0) + w_i
            _, act = prefix_decisions_safe(masses, horizon - k_sz, cutoff)
            if act == "reject":
                return True, False, False
            if act == "answer":
                return True, True, corr
            return False, False, False
        acc = bool(has and s_shr >= tau)
        return True, acc, bool(acc and corr)

    # Full_PACT
    cans = ensure_canonical_answers(trs)
    can_acc = has
    if k_sz == 2:
        ok0 = (not trs[0].get("is_length_truncated")) and (cans[0] is not None) and (not trs[0].get("skip_prm"))
        ok1 = (not trs[1].get("is_length_truncated")) and (cans[1] is not None) and (not trs[1].get("skip_prm"))
        can_acc = bool(can_acc and ok0 and ok1 and cans[0] == cans[1])
    ub = (float(res["winner_weight_sum"]) + float(horizon - k_sz)) / (float(horizon) + float(shrink_m))
    if can_acc and s_shr >= tau:
        return True, True, corr
    if (not is_last and ub < tau - PRUNE_EPS) or is_last:
        return True, False, False
    return False, False, False


def simulate_chunk(
    paths: list[list[dict[str, Any]]],
    *,
    policy: str,
    scheduler: str,
    conc: int,
    tau: float = 0.6368,
    shrink_m: float = 1.0,
    prm_step_s: float = 0.25,
) -> dict[str, Any]:
    """Run discrete-event queue simulation on one batch under a given scheduler."""
    checkpoints = (8,) if policy == "Fixed_K8" else (2, 4, 8)
    tiers_split: list[tuple[int, int]] = []
    prev_k = 0
    for k in checkpoints:
        tiers_split.append((prev_k, k))
        prev_k = k

    horizon = 8
    cutoff = (float(horizon) + float(shrink_m)) * float(tau)
    n_probs = len(paths)

    if scheduler == "TierSync_GlobalBarrier":
        p_workers = max(1, conc)
    elif scheduler == "PerProb_Tiered_2C":
        p_workers = max(conc, 2 * conc)
    elif scheduler == "TierSync_Block6":
        p_workers = 7 if conc <= 4 else 12
    elif scheduler == "ProblemAsync_SlotSteal":
        p_workers = n_probs
    else:
        raise ValueError(f"Unknown scheduler: {scheduler}")

    waiting = collections.deque(
        [
            {
                "p_idx": i,
                "path": p,
                "tier_idx": 0,
                "active": [],
                "pending": 0,
                "t_start": None,
                "t_end": 0.0,
                "acc": False,
                "corr": False,
                "k_used": 8,
                "tok_used": 0,
            }
            for i, p in enumerate(paths)
        ]
    )
    free_slots = conc
    # Dual queues for Async Slot-Steal vs single FIFO otherwise
    cont_heap: list[tuple[float, int, int, dict[str, Any], dict[str, Any]]] = []
    ready_fifo: collections.deque[tuple[dict[str, Any], dict[str, Any]]] = collections.deque()
    ev_heap: list[tuple[float, int, str, Any]] = []
    seq = 0
    now = 0.0
    done: list[dict[str, Any]] = []
    active_probs = 0
    tot_calls = 0
    tot_svc = 0.0

    # State for global synchronized wave barrier
    wave_active: list[dict[str, Any]] = []
    wave_waiting_prm = 0
    global_tier_idx = 0

    def _push_tier_jobs(st: dict[str, Any], cur_t: float) -> None:
        nonlocal seq
        if st["t_start"] is None:
            st["t_start"] = cur_t
        lo, hi = tiers_split[st["tier_idx"]]
        chunk = st["path"][lo:hi]
        st["pending"] = len(chunk)
        for tr in chunk:
            if scheduler == "ProblemAsync_SlotSteal" and st["tier_idx"] > 0:
                seq += 1
                heapq.heappush(cont_heap, (-int(st["tier_idx"]), float(st["t_start"]), seq, st, tr))
            else:
                ready_fifo.append((st, tr))

    def _pop_next_job() -> tuple[dict[str, Any], dict[str, Any]] | None:
        if scheduler == "ProblemAsync_SlotSteal" and cont_heap:
            _, _, _, st_c, tr_c = heapq.heappop(cont_heap)
            return st_c, tr_c
        if ready_fifo:
            return ready_fifo.popleft()
        return None

    while len(done) < n_probs:
        if scheduler == "TierSync_GlobalBarrier":
            if not wave_active and waiting:
                global_tier_idx = 0
                while waiting and len(wave_active) < p_workers:
                    st = waiting.popleft()
                    wave_active.append(st)
                    _push_tier_jobs(st, now)
                wave_waiting_prm = len(wave_active)
        elif scheduler == "ProblemAsync_SlotSteal":
            # Lazy WIP admission: keep queue topped up just for 2*conc active problems,
            # EXCEPT allow waiting problems to steal any slot that would otherwise go idle!
            target_wip = max(conc, 2 * conc)
            while waiting and active_probs < target_wip:
                st = waiting.popleft()
                active_probs += 1
                _push_tier_jobs(st, now)
        else:
            while waiting and active_probs < p_workers:
                st = waiting.popleft()
                active_probs += 1
                _push_tier_jobs(st, now)

        while free_slots > 0:
            nxt = _pop_next_job()
            if nxt is None and scheduler == "ProblemAsync_SlotSteal" and waiting and active_probs < n_probs:
                # Idle-slot work-stealing: admit one waiting problem rather than leaving API slot idle
                st_w = waiting.popleft()
                active_probs += 1
                _push_tier_jobs(st_w, now)
                nxt = _pop_next_job()
            if nxt is None:
                break
            st, tr = nxt
            free_slots -= 1
            lat = max(0.05, float(tr.get("latency_s") or 1.0))
            tot_calls += 1
            tot_svc += lat
            seq += 1
            heapq.heappush(ev_heap, (now + lat, seq, "JOB_DONE", (st, tr)))

        if not ev_heap:
            break
        ev_t, _, ev_type, payload = heapq.heappop(ev_heap)
        now = ev_t
        if ev_type == "JOB_DONE":
            st, tr = payload
            free_slots += 1
            st["active"].append(tr)
            st["pending"] -= 1
            if st["pending"] == 0:
                seq += 1
                heapq.heappush(ev_heap, (now + prm_step_s, seq, "PRM_DONE", st))
        else:
            st = payload
            trs = st["active"]
            k_sz = len(trs)
            is_last = st["tier_idx"] == len(tiers_split) - 1
            stop_now, acc, corr = _evaluate_policy_decision(
                policy, trs, is_last=is_last, horizon=horizon, tau=tau, shrink_m=shrink_m, cutoff=cutoff
            )
            if stop_now:
                st["k_used"] = k_sz
                st["acc"] = acc
                st["corr"] = corr
                st["tok_used"] = int(sum(int(t.get("total_tokens", 0)) for t in trs))
                st["t_end"] = now
                done.append(st)
                if scheduler == "TierSync_GlobalBarrier":
                    wave_active.remove(st)
                    wave_waiting_prm -= 1
                else:
                    active_probs -= 1
            else:
                st["tier_idx"] += 1
                if scheduler == "TierSync_GlobalBarrier":
                    wave_waiting_prm -= 1
                else:
                    _push_tier_jobs(st, now)

            if scheduler == "TierSync_GlobalBarrier" and wave_waiting_prm == 0 and wave_active:
                global_tier_idx += 1
                for rem_st in wave_active:
                    _push_tier_jobs(rem_st, now)
                wave_waiting_prm = len(wave_active)

    soj = sorted(float(s["t_end"] - (s["t_start"] or 0.0)) for s in done)
    n_acc = sum(1 for s in done if s["acc"])
    n_corr = sum(1 for s in done if s["corr"])
    tot_tok = sum(int(s["tok_used"]) for s in done)
    return {
        "n_problems": n_probs,
        "makespan_s": now,
        "tot_svc_s": tot_svc,
        "calls": tot_calls,
        "total_tokens": tot_tok,
        "n_accepted": n_acc,
        "n_correct": n_corr,
        "sojourns": soj,
    }


def simulate_workload(
    paths: list[list[dict[str, Any]]],
    *,
    policy: str,
    scheduler: str,
    conc: int,
    tau: float = 0.6368,
    shrink_m: float = 1.0,
    prm_step_s: float = 0.25,
) -> dict[str, Any]:
    """Run ``simulate_chunk`` sequentially across 6-problem blocks if ``TierSync_Block6``, else pooled."""
    if scheduler == "TierSync_Block6":
        chunks = [paths[i : i + 6] for i in range(0, len(paths), 6)]
    else:
        chunks = [paths]

    tot_wall = 0.0
    tot_svc = 0.0
    tot_calls = 0
    tot_tok = 0
    tot_acc = 0
    tot_corr = 0
    all_soj: list[float] = []
    for ch in chunks:
        r = simulate_chunk(ch, policy=policy, scheduler=scheduler, conc=conc, tau=tau, shrink_m=shrink_m, prm_step_s=prm_step_s)
        tot_wall += r["makespan_s"]
        tot_svc += r["tot_svc_s"]
        tot_calls += r["calls"]
        tot_tok += r["total_tokens"]
        tot_acc += r["n_accepted"]
        tot_corr += r["n_correct"]
        all_soj.extend(r["sojourns"])

    all_soj.sort()
    n = len(paths)
    util = tot_svc / max(1e-9, conc * tot_wall)
    prob_hr = 3600.0 * n / max(1e-9, tot_wall)
    vc_hr = 3600.0 * tot_corr / max(1e-9, tot_wall)
    p50 = float(np.median(all_soj)) if all_soj else 0.0
    p95 = float(np.quantile(all_soj, 0.95)) if all_soj else 0.0
    return {
        "policy": policy,
        "scheduler": scheduler,
        "concurrency": conc,
        "n_problems": n,
        "prm_step_s": prm_step_s,
        "makespan_s": round(tot_wall, 2),
        "prob_per_hr": round(prob_hr, 2),
        "vc_per_hr": round(vc_hr, 2),
        "slot_utilization_pct": round(100.0 * util, 2),
        "api_calls": tot_calls,
        "total_tokens": tot_tok,
        "n_accepted": tot_acc,
        "n_correct": tot_corr,
        "c100": round(100.0 * tot_corr / max(1, n), 2),
        "sojourn_mean_s": round(float(np.mean(all_soj)), 1) if all_soj else 0.0,
        "sojourn_p50_s": round(p50, 1),
        "sojourn_p95_s": round(p95, 1),
    }


def replay_b3v3_exact_blocks() -> dict[str, Any]:
    """Replay the actual 6 B3 v3 live blocks (6 problems each) and compare against live report."""
    sched = json.loads((LIVE_B3V3_DIR / "b3v3_schedule.json").read_text(encoding="utf-8"))
    live_rep = json.loads((LIVE_B3V3_DIR / "pact_b3_v3_5arm_report.json").read_text(encoding="utf-8"))
    paths, pids = _load_live_k8_paths(LIVE_B3V3_DIR)
    by_pid = dict(zip(pids, paths, strict=True))

    replay_by_c: dict[int, dict[str, Any]] = {}
    for conc in (4, 8):
        blks = [b for b in sched if int(b["concurrency"]) == conc]
        sub_paths = [by_pid[pid] for blk in blks for pid in blk["problem_ids"]]
        r_fixed = simulate_workload(sub_paths, policy="Fixed_K8", scheduler="TierSync_Block6", conc=conc, prm_step_s=0.15)
        r_pact = simulate_workload(sub_paths, policy="Full_PACT", scheduler="TierSync_Block6", conc=conc, prm_step_s=0.15)
        r_exact = simulate_workload(sub_paths, policy="Exact_Stop", scheduler="TierSync_Block6", conc=conc, prm_step_s=0.15)
        r_async = simulate_workload(sub_paths, policy="Full_PACT", scheduler="ProblemAsync_SlotSteal", conc=conc, prm_step_s=0.15)

        obs_blocks = live_rep["by_concurrency"][str(conc)]
        obs_k8_tp = float(obs_blocks["fixed_k8"]["throughput_prob_per_h"])
        obs_pact_tp = float(obs_blocks["full_pact"]["throughput_prob_per_h"])
        obs_gain = 100.0 * (obs_pact_tp - obs_k8_tp) / max(1e-9, obs_k8_tp)

        replay_by_c[conc] = {
            "n_problems": len(sub_paths),
            "observed_b3v3_fixed_k8_prob_hr": round(obs_k8_tp, 2),
            "observed_b3v3_full_pact_prob_hr": round(obs_pact_tp, 2),
            "observed_b3v3_speedup_pct": round(obs_gain, 2),
            "replay_fixed_k8_block6": r_fixed,
            "replay_full_pact_block6": r_pact,
            "replay_exact_stop_block6": r_exact,
            "replay_full_pact_async_18": r_async,
            "replay_block6_speedup_pct": round(100.0 * (r_pact["prob_per_hr"] - r_fixed["prob_per_hr"]) / max(1e-9, r_fixed["prob_per_hr"]), 2),
            "replay_async18_speedup_pct": round(100.0 * (r_async["prob_per_hr"] - r_fixed["prob_per_hr"]) / max(1e-9, r_fixed["prob_per_hr"]), 2),
        }

    return {"b3v3_replay": replay_by_c}


def run_scheduler_and_batch_sweeps(paths36: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Sweep concurrencies C={2,4,8,16}, batch sizes N={6,12,24,36,72}, and PRM latencies."""
    concurrencies = (2, 4, 8, 16)
    schedulers = ("TierSync_Block6", "TierSync_GlobalBarrier", "PerProb_Tiered_2C", "ProblemAsync_SlotSteal")
    policies = ("Fixed_K8", "Exact_Stop", "Full_PACT")

    # 1. Concurrency sweep on N=36 batch
    conc_grid: list[dict[str, Any]] = []
    invariant_checks: list[dict[str, Any]] = []
    for conc in concurrencies:
        base_k8 = simulate_workload(paths36, policy="Fixed_K8", scheduler="ProblemAsync_SlotSteal", conc=conc)
        for pol in policies:
            tok_set, corr_set, acc_set = set(), set(), set()
            for sch in schedulers:
                if pol == "Fixed_K8" and sch in ("TierSync_GlobalBarrier", "PerProb_Tiered_2C"):
                    continue
                res = simulate_workload(paths36, policy=pol, scheduler=sch, conc=conc)
                res["speedup_vs_k8_pct"] = round(100.0 * (res["prob_per_hr"] - base_k8["prob_per_hr"]) / max(1e-9, base_k8["prob_per_hr"]), 2)
                conc_grid.append(res)
                tok_set.add(res["total_tokens"])
                corr_set.add(res["n_correct"])
                acc_set.add(res["n_accepted"])
            invariant_checks.append(
                {
                    "concurrency": conc,
                    "policy": pol,
                    "token_identical": len(tok_set) == 1,
                    "correct_identical": len(corr_set) == 1,
                    "accepted_identical": len(acc_set) == 1,
                }
            )

    # 2. Batch size sweep at C=8 across schedulers
    batch_sweep: list[dict[str, Any]] = []
    for bs in (6, 12, 24, 36, 72):
        sub = _tile_paths(paths36, bs)
        base_k8 = simulate_workload(sub, policy="Fixed_K8", scheduler="ProblemAsync_SlotSteal", conc=8)
        for sch in schedulers:
            r = simulate_workload(sub, policy="Full_PACT", scheduler=sch, conc=8)
            r["speedup_vs_k8_pct"] = round(100.0 * (r["prob_per_hr"] - base_k8["prob_per_hr"]) / max(1e-9, base_k8["prob_per_hr"]), 2)
            batch_sweep.append(r)

    # 3. PRM latency sweep at C=8, N=36
    prm_sweep: list[dict[str, Any]] = []
    for prm_s in (0.05, 0.25, 1.0, 2.5):
        base_k8 = simulate_workload(paths36, policy="Fixed_K8", scheduler="ProblemAsync_SlotSteal", conc=8, prm_step_s=prm_s)
        for sch in ("TierSync_Block6", "TierSync_GlobalBarrier", "ProblemAsync_SlotSteal"):
            r = simulate_workload(paths36, policy="Full_PACT", scheduler=sch, conc=8, prm_step_s=prm_s)
            r["speedup_vs_k8_pct"] = round(100.0 * (r["prob_per_hr"] - base_k8["prob_per_hr"]) / max(1e-9, base_k8["prob_per_hr"]), 2)
            prm_sweep.append(r)

    # Crossover C*: highest C with positive speedup vs Fixed_K8 for each scheduler on N=36
    crossover_summary: dict[str, str] = {}
    for sch in schedulers:
        pos_c = [
            r["concurrency"]
            for r in conc_grid
            if r["policy"] == "Full_PACT" and r["scheduler"] == sch and r["speedup_vs_k8_pct"] > 0.0
        ]
        crossover_summary[sch] = f"Positive up to C={max(pos_c)}" if pos_c else "Never positive"

    return {
        "concurrency_grid_n36": conc_grid,
        "batch_size_sweep_c8": batch_sweep,
        "prm_latency_sweep_c8_n36": prm_sweep,
        "lossless_invariants": invariant_checks,
        "crossover_summary": crossover_summary,
    }


def make_figure_e(
    replay: dict[str, Any],
    sweeps: dict[str, Any],
    live_rows: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Generate Main Figure E: Throughput Crossover Curves, Block Scaling & Tail Sojourn."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=220)

    # Panel 1: Throughput Speedup vs Fixed-K8 across Concurrency C (N=36) + Live Points
    ax1 = axes[0]
    cg = sweeps["concurrency_grid_n36"]
    cs = [2, 4, 8, 16]
    styles = [
        ("TierSync_Block6", "#D55E00", "s--", "Tier-Sync (Block-6, B3 v3)"),
        ("TierSync_GlobalBarrier", "#999999", "v:", "Tier-Sync (Global Wave Barrier)"),
        ("PerProb_Tiered_2C", "#E69F00", "d-.", "Per-Prob Tiered (2C FIFO)"),
        ("ProblemAsync_SlotSteal", "#0072B2", "o-", "Problem-Async Slot-Steal (Ours)"),
    ]
    for sch, col, fmt, disp in styles:
        ys = [
            next(r["speedup_vs_k8_pct"] for r in cg if r["policy"] == "Full_PACT" and r["scheduler"] == sch and r["concurrency"] == c)
            for c in cs
        ]
        ax1.plot(cs, ys, fmt, color=col, lw=2.0, markersize=6, label=disp)
    # Overlay B3 v3 actual observed speedup at C=4, 8
    obs_pts_y = [
        replay["b3v3_replay"][4]["observed_b3v3_speedup_pct"],
        replay["b3v3_replay"][8]["observed_b3v3_speedup_pct"],
    ]
    ax1.scatter([4, 8], obs_pts_y, color="#000000", s=55, zorder=6, marker="*", label="B3 v3 Live Observed (Block-6)")
    if live_rows:
        async_live = [r for r in live_rows if r.get("scheduler") == "ProblemAsync_SlotSteal"]
        blk6_live = [r for r in live_rows if r.get("scheduler") == "TierSync_Block6"]
        if blk6_live:
            ax1.scatter(
                [r["concurrency"] for r in blk6_live],
                [r["speedup_vs_k8_pct"] for r in blk6_live],
                color="#D55E00",
                edgecolor="#000000",
                s=85,
                zorder=7,
                marker="X",
                label="WP-17 Live Block-6 Crossover",
            )
        if async_live:
            ax1.scatter(
                [r["concurrency"] for r in async_live],
                [r["speedup_vs_k8_pct"] for r in async_live],
                color="#009E73",
                edgecolor="#000000",
                s=90,
                zorder=8,
                marker="P",
                label="WP-17 Live Async Slot-Steal",
            )
    ax1.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(cs)
    ax1.set_xticklabels([f"C={c}" for c in cs])
    ax1.set_title("E1. Throughput Gain vs Fixed-K8 Across C", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("API Concurrency Limit C", fontsize=9.5)
    ax1.set_ylabel("Throughput Speedup vs Fixed-K8 (%)", fontsize=9.5)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.3, loc="lower left")

    # Panel 2: Slot Utilization at C=8 vs Batch Size N
    ax2 = axes[1]
    bs_rows = sweeps["batch_size_sweep_c8"]
    ns = [6, 12, 24, 36, 72]
    for sch, col, fmt, disp in styles:
        ys = [next(r["slot_utilization_pct"] for r in bs_rows if r["scheduler"] == sch and r["n_problems"] == n) for n in ns]
        ax2.plot(ns, ys, fmt, color=col, lw=2.0, markersize=6, label=disp)
    ax2.set_xticks(ns)
    ax2.set_ylim(25, 102)
    ax2.set_title("E2. Slot Utilization vs Batch Size (C=8)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Batch Size N (Problems)", fontsize=9.5)
    ax2.set_ylabel("API Slot Utilization (%)", fontsize=9.5)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.3, loc="upper left")

    # Panel 3: P95 Problem Sojourn Latency at C=8 (N=36) Across Schedulers & PRM Latency
    ax3 = axes[2]
    p_rows = sweeps["prm_latency_sweep_c8_n36"]
    prm_vals = [0.05, 0.25, 1.0, 2.5]
    for sch, col, fmt, disp in (
        ("TierSync_Block6", "#D55E00", "s--", "Tier-Sync Block-6"),
        ("TierSync_GlobalBarrier", "#999999", "v:", "Global Wave Barrier"),
        ("ProblemAsync_SlotSteal", "#0072B2", "o-", "Problem-Async Slot-Steal"),
    ):
        ys = [next(r["sojourn_p95_s"] for r in p_rows if r["scheduler"] == sch and abs(r["prm_step_s"] - pv) < 1e-6) for pv in prm_vals]
        ax3.plot(prm_vals, ys, fmt, color=col, lw=2.0, markersize=6, label=disp)
    ax3.set_title("E3. P95 Sojourn vs PRM Latency (C=8, N=36)", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("Per-Tier PRM Verification Latency (s)", fontsize=9.5)
    ax3.set_ylabel("P95 Problem Sojourn Latency (s ↓)", fontsize=9.5)
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    out_paths = []
    for ext in ("png", "pdf"):
        p = DIR_E_OUT / f"figE_throughput_crossover.{ext}"
        fig.savefig(p, bbox_inches="tight")
        out_paths.append(str(p))
    plt.close(fig)
    return out_paths


def main() -> None:
    t0 = time.perf_counter()
    DIR_E_OUT.mkdir(parents=True, exist_ok=True)
    paths36, _ = _load_live_k8_paths(LIVE_B3V3_DIR)
    if len(paths36) != 36:
        raise RuntimeError(f"Expected 36 B3 v3 empirical paths, got {len(paths36)}")

    replay = replay_b3v3_exact_blocks()
    sweeps = run_scheduler_and_batch_sweeps(paths36)
    live_path = DIR_E_OUT / "dir_e_live_crossover.json"
    live_rows = json.loads(live_path.read_text(encoding="utf-8")).get("crossover_summary_rows", []) if live_path.is_file() else []
    fig_paths = make_figure_e(replay, sweeps, live_rows=live_rows or None)

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "replay_validation": replay,
        "sweeps": sweeps,
        "live_crossover_merged": bool(live_rows),
        "figure_e_paths": fig_paths,
    }
    (DIR_E_OUT / "dir_e_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md: list[str] = [
        "# WP-17 Direction E · 在线吞吐逆转拆解与异步调度验证报告",
        "",
        f"- **耗时**：`{payload['elapsed_s']}s` · **无损一致性校验**：`{all(all(r[k] for k in ('token_identical', 'correct_identical', 'accepted_identical')) for r in sweeps['lossless_invariants'])}`",
        "",
        "## 1. `B3 v3` 现场 6-题分块 vs 异步调度回放对照",
        "",
        "| 并发度 `C` | B3 v3 实测吞吐 `Full-PACT / Fixed-K8` (加速) | Block-6 仿真回放加速 | Async-18 合并加速 |",
        "| :---: | :---: | :---: | :---: |",
    ]
    for c in (4, 8):
        rc = replay["b3v3_replay"][c]
        md.append(
            f"| `C={c}` | {rc['observed_b3v3_full_pact_prob_hr']:.2f} / {rc['observed_b3v3_fixed_k8_prob_hr']:.2f} prob/h (**{rc['observed_b3v3_speedup_pct']:+.2f}%**) | "
            f"**{rc['replay_block6_speedup_pct']:+.2f}%** | **{rc['replay_async18_speedup_pct']:+.2f}%** |"
        )

    md.extend(
        [
            "",
            "## 2. 跨并发与调度器网格（`N=36` 整批，`Full-PACT` vs `Fixed-K8`）",
            "",
            "| 调度器 | `C=2` 加速 / 利用率 | `C=4` 加速 / 利用率 | `C=8` 加速 / 利用率 | `C=16` 加速 / 利用率 | 交叉结论 |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    cg = sweeps["concurrency_grid_n36"]
    for sch in ("TierSync_Block6", "TierSync_GlobalBarrier", "PerProb_Tiered_2C", "ProblemAsync_SlotSteal"):
        cells = []
        for c in (2, 4, 8, 16):
            row = next(r for r in cg if r["policy"] == "Full_PACT" and r["scheduler"] == sch and r["concurrency"] == c)
            cells.append(f"**{row['speedup_vs_k8_pct']:+.1f}%** ({row['slot_utilization_pct']:.1f}%)")
        md.append(f"| `{sch}` | " + " | ".join(cells) + f" | {sweeps['crossover_summary'][sch]} |")

    md.extend(
        [
            "",
            "## 3. 批大小对槽位利用率与吞吐的影响（`C=8`）",
            "",
            "| 批大小 `N` | `TierSync_Block6` 加速 (利用率) | `PerProb_Tiered_2C` 加速 (利用率) | `ProblemAsync_SlotSteal` 加速 (利用率) |",
            "| :---: | :---: | :---: | :---: |",
        ]
    )
    bs_rows = sweeps["batch_size_sweep_c8"]
    for bs in (6, 12, 24, 36, 72):
        cs_cells = []
        for sch in ("TierSync_Block6", "PerProb_Tiered_2C", "ProblemAsync_SlotSteal"):
            row = next(r for r in bs_rows if r["scheduler"] == sch and r["n_problems"] == bs)
            cs_cells.append(f"**{row['speedup_vs_k8_pct']:+.1f}%** ({row['slot_utilization_pct']:.1f}%)")
        md.append(f"| `N={bs}` | " + " | ".join(cs_cells) + " |")

    (DIR_E_OUT / "DIR_E_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[wp17-dir-e] COMPLETE in {payload['elapsed_s']}s -> {DIR_E_OUT}", flush=True)


if __name__ == "__main__":
    _ = load_jsonl
    main()
