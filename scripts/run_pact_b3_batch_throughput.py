"""B3 Real Online Concurrent Batch Throughput Benchmark & Discrete-Event Queue Simulation.

Evaluates true system throughput under shared API concurrency limits (e.g., ``concurrency=8``)
where early exits & Exact Algebraic Futility Pruning release API slots immediately to queued
problems, comparing live ``Fixed-K4`` vs ``CertPACT_Tri248_m1.0`` (``tau=0.6368``) over
the same 30 stratified ``BlindOmniCert-120`` problems + Colab L4 BF16 ``/score``.

Also performs deterministic discrete-event queue simulation (``C in {4, 8, 16, 32}``) over
all 120 ``BlindOmniCert-120`` problems and the matched 30-problem subset using recorded latencies.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import heapq
import json
import math
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from ricl_experiment.care_study.client_pool import CARE_MODELS, CareSSEClient
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers
from scripts.run_pact_p1_online_router import (
    COHORT_TO_MODEL,
    MODEL_DS,
    MODEL_Q38,
    _HttpPrmClient,
    _generate_clean_trace,
    _load_problems,
    _refresh_hkcu_keys,
    _score_live_traces,
)
from scripts.run_pact_upgrade_suite import _load_jsonl

P1_DIR = REPO_ROOT / "results" / "pact_p1_blind120"
OUT_DIR = REPO_ROOT / "results" / "pact_b3_batch_throughput"
PRUNE_EPS = 1e-12

CARE_MODELS["qwen3.8-flash"] = {
    "family": "Qwen3.8",
    "host": "api.sophnet.com",
    "api_model": "qwen3.8-flash",
    "key_order": ("SO_2",),
    "timeout": 1800.0,
    "socket_timeout": 120.0,
}


def _clip01(x: Any) -> float:
    fx = float(x)
    return 0.0 if not math.isfinite(fx) else max(0.0, min(1.0, fx))


class _SafeHttpPrmClient(_HttpPrmClient):
    """HTTP PRM client with 6 retries for high-concurrency online batch stability."""

    def score_items(self, items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        if not items:
            return [], 0.0
        import urllib.request

        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        body = json.dumps({"items": items}, ensure_ascii=False).encode("utf-8")

        last_exc: Exception | None = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(f"{self.base_url}/score", data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if not payload.get("ok"):
                    raise RuntimeError(f"PRM server error: {payload}")
                return list(payload["results"]), round(time.perf_counter() - t0, 4)
            except Exception as exc:
                last_exc = exc
                if attempt < 5:
                    time.sleep(min(15.0, 1.5 * (attempt + 1)))
        raise RuntimeError(f"HTTP /score failed after 6 retries: {last_exc}") from last_exc


class _SlotController:
    """Thread-safe global LLM API concurrency semaphore with strict in-flight auditing."""

    def __init__(self, max_slots: int) -> None:
        self.max_slots = int(max_slots)
        self._sem = threading.Semaphore(self.max_slots)
        self._lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.total_acquires = 0
        self.total_wait_s = 0.0
        self.total_service_s = 0.0

    def run_in_slot(self, fn: Any) -> tuple[Any, float, float, float, float]:
        """Execute ``fn()`` holding one concurrency permit; return ``(res, wait_s, svc_s, t_acq, t_fin)``."""
        t_sub = time.perf_counter()
        self._sem.acquire()
        t_acq = time.perf_counter()
        wait_s = max(0.0, t_acq - t_sub)
        with self._lock:
            self.in_flight += 1
            self.total_acquires += 1
            if self.in_flight > self.max_in_flight:
                self.max_in_flight = self.in_flight
        try:
            res = fn()
        finally:
            t_fin = time.perf_counter()
            svc_s = max(0.0, t_fin - t_acq)
            with self._lock:
                self.in_flight -= 1
                self.total_wait_s += wait_s
                self.total_service_s += svc_s
            self._sem.release()
        return res, round(wait_s, 4), round(svc_s, 4), t_acq, t_fin


# ---------------------------------------------------------------------------
# Live Online Slotted Runners (Fixed-K4 and CertPACT_Tri248_m1.0)
# ---------------------------------------------------------------------------


def _run_slotted_fixedk4(
    probs: list[CareProblem],
    clients: dict[str, Any],
    prm_client: _HttpPrmClient,
    *,
    concurrency: int,
    problem_workers: int,
    batch_t0: float | None = None,
) -> dict[str, Any]:
    """Run all ``probs`` in a concurrent queue capped by ``concurrency`` LLM API slots."""
    slots = _SlotController(concurrency)
    t_start = time.perf_counter() if batch_t0 is None else batch_t0
    rows: list[dict[str, Any]] = []
    traces_dump: list[dict[str, Any]] = []
    dump_lock = threading.Lock()

    def _one_prob(prob: CareProblem) -> dict[str, Any]:
        tp0 = time.perf_counter()
        t_rel_start = round(tp0 - t_start, 4)
        jobs = [("deepseek", 0), ("deepseek", 1), ("qwen3_8", 0), ("qwen3_8", 1)]
        items: list[tuple[str, dict[str, Any]]] = []
        waits: list[float] = []
        svcs: list[float] = []
        retries_total = 0

        try:
            with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
                futs = [
                    (
                        coh,
                        ex.submit(
                            slots.run_in_slot,
                            lambda c=coh, si=s_idx: _generate_clean_trace(
                                prob, COHORT_TO_MODEL[c], si, clients[c], max_drop_retries=1
                            ),
                        ),
                    )
                    for coh, s_idx in jobs
                ]
                for coh, fut in futs:
                    (tr, r_cnt), ws, ss, _, _ = fut.result()
                    retries_total += r_cnt
                    waits.append(ws)
                    svcs.append(ss)
                    items.append((coh, tr))

            gen_wall_s = round(time.perf_counter() - tp0, 4)
            sc_map, prm_http_s = _score_live_traces(prob, items, prm_client)
            trs = [tr for _, tr in items]
            ws_vals = [_clip01(sc_map[f"{coh}|{prob.problem_id}|{int(tr['sample_idx'])}"]["ep1_prob"]) for coh, tr in items]
            res, tpcs4 = compute_tpcs_support(trs, ws_vals, variant="full_tpcs")
            tp_end = time.perf_counter()
            with dump_lock:
                for coh, tr in items:
                    tr_copy = dict(tr)
                    tr_copy["cohort"] = coh
                    traces_dump.append(tr_copy)
            return {
                "problem_id": prob.problem_id,
                "question_group_id": prob.question_group_id,
                "source": prob.source,
                "exit_reason": "FIXED_K4",
                "k_used": 4,
                "has_answer": res["majority_answer"] is not None,
                "correct": bool(res["majority_answer"] is not None and res["majority_correct"]),
                "tpcs4": round(float(tpcs4), 6),
                "total_tokens": sum(int(tr["total_tokens"]) for tr in trs),
                "api_calls": 4,
                "wall_total_s": round(tp_end - tp0, 4),
                "t_rel_start_s": t_rel_start,
                "t_rel_end_s": round(tp_end - t_start, 4),
                "gen_wall_s": gen_wall_s,
                "prm_http_s": prm_http_s,
                "prm_gpu_ms_sum": round(sum(float(v.get("latency_ms") or 0.0) for v in sc_map.values()), 2),
                "slot_wait_sum_s": round(sum(waits), 4),
                "slot_svc_sum_s": round(sum(svcs), 4),
                "retries": retries_total,
            }
        except Exception as exc:
            tp_end = time.perf_counter()
            print(f"    [ERROR-FK4 {prob.problem_id}] {exc!r}", flush=True)
            return {
                "problem_id": prob.problem_id,
                "question_group_id": prob.question_group_id,
                "source": prob.source,
                "exit_reason": f"ERROR:{type(exc).__name__}",
                "error": repr(exc),
                "k_used": len(items),
                "has_answer": False,
                "correct": False,
                "tpcs4": 0.0,
                "total_tokens": sum(int(tr["total_tokens"]) for _, tr in items),
                "api_calls": len(items),
                "wall_total_s": round(tp_end - tp0, 4),
                "t_rel_start_s": t_rel_start,
                "t_rel_end_s": round(tp_end - t_start, 4),
                "gen_wall_s": 0.0,
                "prm_http_s": 0.0,
                "prm_gpu_ms_sum": 0.0,
                "slot_wait_sum_s": round(sum(waits), 4),
                "slot_svc_sum_s": round(sum(svcs), 4),
                "retries": retries_total,
            }

    with ThreadPoolExecutor(max_workers=problem_workers) as ex:
        futs = [ex.submit(_one_prob, p) for p in probs]
        for fut in as_completed(futs):
            row = fut.result()
            rows.append(row)
            print(
                f"  [B3-FixedK4 {len(rows)}/{len(probs)}] {row['problem_id']} "
                f"wall={row['wall_total_s']:.1f}s end={row['t_rel_end_s']:.1f}s tok={row['total_tokens']} corr={row['correct']}",
                flush=True,
            )

    makespan_s = round(time.perf_counter() - t_start, 4)
    assert slots.max_in_flight <= concurrency, f"Slot leak: {slots.max_in_flight} > {concurrency}"
    pid_order = {p.problem_id: i for i, p in enumerate(probs)}
    rows.sort(key=lambda r: pid_order[r["problem_id"]])
    return {
        "rows": rows,
        "traces": traces_dump,
        "makespan_s": makespan_s,
        "concurrency": concurrency,
        "problem_workers": problem_workers,
        "max_in_flight_observed": slots.max_in_flight,
        "total_api_calls": slots.total_acquires,
        "slot_utilization": round(slots.total_service_s / max(1e-6, concurrency * makespan_s), 4),
    }


def _run_slotted_certpact(
    probs: list[CareProblem],
    clients: dict[str, Any],
    prm_client: _HttpPrmClient,
    *,
    tau: float,
    shrink_m: float,
    concurrency: int,
    problem_workers: int,
    batch_t0: float | None = None,
) -> dict[str, Any]:
    """Run all ``probs`` under 2->4->8 CertPACT_Tri248_m1.0 in a concurrent ``concurrency``-slot pool."""
    slots = _SlotController(concurrency)
    t_start = time.perf_counter() if batch_t0 is None else batch_t0
    rows: list[dict[str, Any]] = []
    traces_dump: list[dict[str, Any]] = []
    dump_lock = threading.Lock()

    def _one_prob(prob: CareProblem) -> dict[str, Any]:
        tp0 = time.perf_counter()
        t_rel_start = round(tp0 - t_start, 4)
        all_cohort_traces: list[tuple[str, dict[str, Any]]] = []
        all_score_rows: dict[str, dict[str, Any]] = {}
        waits: list[float] = []
        svcs: list[float] = []
        retries_total = 0

        def _exec_tier(jobs: list[tuple[str, int]]) -> tuple[float, float]:
            nonlocal retries_total
            tg0 = time.perf_counter()
            tier_items: list[tuple[str, dict[str, Any]]] = []
            with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
                futs = [
                    (
                        coh,
                        ex.submit(
                            slots.run_in_slot,
                            lambda c=coh, si=s_idx: _generate_clean_trace(
                                prob, COHORT_TO_MODEL[c], si, clients[c], max_drop_retries=1
                            ),
                        ),
                    )
                    for coh, s_idx in jobs
                ]
                for coh, fut in futs:
                    (tr, r_cnt), ws, ss, _, _ = fut.result()
                    retries_total += r_cnt
                    waits.append(ws)
                    svcs.append(ss)
                    tier_items.append((coh, tr))
            gen_s = round(time.perf_counter() - tg0, 4)
            sc_map, prm_http_s = _score_live_traces(prob, tier_items, prm_client)
            all_cohort_traces.extend(tier_items)
            all_score_rows.update(sc_map)
            return gen_s, prm_http_s

        def _decide(prefix_pairs: list[tuple[str, dict[str, Any]]], k_sz: int) -> tuple[bool, bool, float, float, Any]:
            trs = [tr for _, tr in prefix_pairs]
            ws = [
                _clip01(all_score_rows[f"{coh}|{prob.problem_id}|{int(tr['sample_idx'])}"]["ep1_prob"])
                for coh, tr in prefix_pairs
            ]
            res, tpcs = compute_tpcs_support(trs, ws, variant="full_tpcs")
            sk = tpcs * (float(k_sz) / (float(k_sz) + shrink_m))
            ub = (float(k_sz) * tpcs + float(8 - k_sz)) / (8.0 + shrink_m)
            canons = ensure_canonical_answers(trs)
            agree_t1 = False
            if k_sz == 2:
                ok0 = (not trs[0].get("is_length_truncated")) and (canons[0] is not None)
                ok1 = (not trs[1].get("is_length_truncated")) and (canons[1] is not None)
                agree_t1 = bool(ok0 and ok1 and canons[0] == canons[1])
            return agree_t1, res["majority_answer"] is not None, float(sk), float(ub), res

        try:
            t1_gen_s, t1_prm_s = _exec_tier([("deepseek", 0), ("qwen3_8", 0)])
            agree1, has2, s2, ub2, r2 = _decide(all_cohort_traces, 2)
            print(f"    [T1 {prob.problem_id}] gen={t1_gen_s:.1f}s prm={t1_prm_s:.2f}s s2={s2:.3f} ub2={ub2:.3f} agree={agree1}", flush=True)
            t2_gen_s = t2_prm_s = t3_gen_s = t3_prm_s = 0.0

            if agree1 and has2 and s2 >= tau:
                exit_reason, k_used, accepted, corr, conf = "T1_ACCEPT", 2, True, bool(r2["majority_correct"]), s2
            elif ub2 < tau - PRUNE_EPS:
                exit_reason, k_used, accepted, corr, conf = "T1_PRUNE_ABSTAIN", 2, False, False, s2
            else:
                t2_gen_s, t2_prm_s = _exec_tier([("deepseek", 1), ("qwen3_8", 1)])
                _, has4, s4, ub4, r4 = _decide(all_cohort_traces, 4)
                print(f"    [T2 {prob.problem_id}] gen={t2_gen_s:.1f}s prm={t2_prm_s:.2f}s s4={s4:.3f} ub4={ub4:.3f}", flush=True)
                if has4 and s4 >= tau:
                    exit_reason, k_used, accepted, corr, conf = "T2_ACCEPT", 4, True, bool(r4["majority_correct"]), s4
                elif ub4 < tau - PRUNE_EPS:
                    exit_reason, k_used, accepted, corr, conf = "T2_PRUNE_ABSTAIN", 4, False, False, s4
                else:
                    t3_gen_s, t3_prm_s = _exec_tier([("deepseek", 2), ("qwen3_8", 2), ("deepseek", 3), ("qwen3_8", 3)])
                    _, has8, s8, _, r8 = _decide(all_cohort_traces, 8)
                    print(f"    [T3 {prob.problem_id}] gen={t3_gen_s:.1f}s prm={t3_prm_s:.2f}s s8={s8:.3f}", flush=True)
                    k_used = 8
                    if has8 and s8 >= tau:
                        exit_reason, accepted, corr, conf = "T3_ACCEPT", True, bool(r8["majority_correct"]), s8
                    else:
                        exit_reason, accepted, corr, conf = "T3_ABSTAIN", False, False, s8
        except Exception as exc:
            tp_end = time.perf_counter()
            print(f"    [ERROR {prob.problem_id}] {exc!r}", flush=True)
            return {
                "problem_id": prob.problem_id,
                "question_group_id": prob.question_group_id,
                "source": prob.source,
                "tau": tau,
                "shrink_m": shrink_m,
                "exit_reason": f"ERROR:{type(exc).__name__}",
                "error": repr(exc),
                "k_used": len(all_cohort_traces),
                "accepted": False,
                "correct": False,
                "conf": 0.0,
                "total_tokens": sum(int(tr["total_tokens"]) for _, tr in all_cohort_traces),
                "api_calls": len(all_cohort_traces),
                "wall_total_s": round(tp_end - tp0, 4),
                "t_rel_start_s": t_rel_start,
                "t_rel_end_s": round(tp_end - t_start, 4),
                "t1_gen_s": 0.0,
                "t1_prm_http_s": 0.0,
                "t2_gen_s": 0.0,
                "t2_prm_http_s": 0.0,
                "t3_gen_s": 0.0,
                "t3_prm_http_s": 0.0,
                "prm_gpu_ms_sum": 0.0,
                "slot_wait_sum_s": round(sum(waits), 4),
                "slot_svc_sum_s": round(sum(svcs), 4),
                "retries": retries_total,
            }

        tp_end = time.perf_counter()
        with dump_lock:
            for coh, tr in all_cohort_traces:
                tr_copy = dict(tr)
                tr_copy["cohort"] = coh
                traces_dump.append(tr_copy)
        return {
            "problem_id": prob.problem_id,
            "question_group_id": prob.question_group_id,
            "source": prob.source,
            "tau": tau,
            "shrink_m": shrink_m,
            "exit_reason": exit_reason,
            "k_used": k_used,
            "accepted": accepted,
            "correct": corr,
            "conf": round(conf, 6),
            "total_tokens": sum(int(tr["total_tokens"]) for _, tr in all_cohort_traces),
            "api_calls": len(all_cohort_traces),
            "wall_total_s": round(tp_end - tp0, 4),
            "t_rel_start_s": t_rel_start,
            "t_rel_end_s": round(tp_end - t_start, 4),
            "t1_gen_s": t1_gen_s,
            "t1_prm_http_s": t1_prm_s,
            "t2_gen_s": t2_gen_s,
            "t2_prm_http_s": t2_prm_s,
            "t3_gen_s": t3_gen_s,
            "t3_prm_http_s": t3_prm_s,
            "prm_gpu_ms_sum": round(sum(float(v.get("latency_ms") or 0.0) for v in all_score_rows.values()), 2),
            "slot_wait_sum_s": round(sum(waits), 4),
            "slot_svc_sum_s": round(sum(svcs), 4),
            "retries": retries_total,
        }

    with ThreadPoolExecutor(max_workers=problem_workers) as ex:
        futs = [ex.submit(_one_prob, p) for p in probs]
        for fut in as_completed(futs):
            row = fut.result()
            rows.append(row)
            print(
                f"  [B3-CertPACT {len(rows)}/{len(probs)}] {row['problem_id']} "
                f"{row['exit_reason']} K={row['k_used']} wall={row['wall_total_s']:.1f}s "
                f"end={row['t_rel_end_s']:.1f}s tok={row['total_tokens']}",
                flush=True,
            )

    makespan_s = round(time.perf_counter() - t_start, 4)
    assert slots.max_in_flight <= concurrency, f"Slot leak: {slots.max_in_flight} > {concurrency}"
    pid_order = {p.problem_id: i for i, p in enumerate(probs)}
    rows.sort(key=lambda r: pid_order[r["problem_id"]])
    return {
        "rows": rows,
        "traces": traces_dump,
        "makespan_s": makespan_s,
        "concurrency": concurrency,
        "problem_workers": problem_workers,
        "max_in_flight_observed": slots.max_in_flight,
        "total_api_calls": slots.total_acquires,
        "slot_utilization": round(slots.total_service_s / max(1e-6, concurrency * makespan_s), 4),
    }


# ---------------------------------------------------------------------------
# Offline Discrete-Event Priority-Queue Simulator (C in {4, 8, 16, 32})
# ---------------------------------------------------------------------------


def _simulate_concurrent_batch(
    problem_records: list[dict[str, Any]],
    *,
    policy: str,
    concurrency: int,
    tau: float = 0.6368,
    shrink_m: float = 1.0,
    prm_step_s: float = 1.5,
) -> dict[str, Any]:
    """Deterministic FIFO discrete-event queue simulation using recorded trace latencies."""
    n_probs = len(problem_records)
    problem_workers = max(concurrency, 8)
    waiting: collections.deque[dict[str, Any]] = collections.deque()

    for p_idx, rec in enumerate(problem_records):
        a4, b4 = rec["a4"], rec["b4"]
        if policy == "fixed_k4":
            tiers = [[a4[0], b4[0], a4[1], b4[1]]]
        elif policy == "fixed_k8":
            tiers = [[a4[0], b4[0], a4[1], b4[1], a4[2], b4[2], a4[3], b4[3]]]
        elif policy == "cert_pact_248":
            tiers = [[a4[0], b4[0]], [a4[1], b4[1]], [a4[2], b4[2], a4[3], b4[3]]]
        else:
            raise ValueError(f"Unknown simulation policy: {policy}")
        waiting.append(
            {
                "p_idx": p_idx,
                "tiers": tiers,
                "tier_idx": 0,
                "active_traces": [],
                "pending_jobs": 0,
                "t_start": None,
                "t_end": None,
                "k_used": 0,
                "accepted": False,
                "correct": False,
                "pruned": False,
            }
        )

    free_slots = concurrency
    ready_jobs: collections.deque[tuple[int, int, dict[str, Any]]] = collections.deque()
    # heap entries: (time, seq_no, event_type, payload)
    # event_type: "JOB_DONE" -> (prob_state, trace_dict), "PRM_DONE" -> prob_state
    ev_heap: list[tuple[float, int, str, Any]] = []
    seq = 0
    done_states: list[dict[str, Any]] = []
    active_probs = 0
    now = 0.0
    total_api_calls = 0
    total_svc_s = 0.0

    def _enqueue_current_tier(st: dict[str, Any], cur_t: float) -> None:
        if st["t_start"] is None:
            st["t_start"] = cur_t
        tlist = st["tiers"][st["tier_idx"]]
        st["pending_jobs"] = len(tlist)
        for j_i, tr in enumerate(tlist):
            ready_jobs.append((st["p_idx"], j_i, (st, tr)))

    while len(done_states) < n_probs:
        # Admit waiting problems up to concurrency/problem_workers limit
        while waiting and active_probs < problem_workers:
            st = waiting.popleft()
            active_probs += 1
            _enqueue_current_tier(st, now)

        # Dispatch ready jobs onto free API slots
        while free_slots > 0 and ready_jobs:
            _, _, (st, tr) = ready_jobs.popleft()
            free_slots -= 1
            lat = max(0.01, float(tr.get("latency_s") or 0.0))
            total_api_calls += 1
            total_svc_s += lat
            seq += 1
            heapq.heappush(ev_heap, (now + lat, seq, "JOB_DONE", (st, tr)))

        if not ev_heap:
            break
        ev_t, _, ev_type, payload = heapq.heappop(ev_heap)
        now = ev_t
        if ev_type == "JOB_DONE":
            st, tr = payload
            free_slots += 1
            st["active_traces"].append(tr)
            st["pending_jobs"] -= 1
            if st["pending_jobs"] == 0:
                seq += 1
                heapq.heappush(ev_heap, (now + prm_step_s, seq, "PRM_DONE", st))
        elif ev_type == "PRM_DONE":
            st = payload
            trs = st["active_traces"]
            k_sz = len(trs)
            if policy in ("fixed_k4", "fixed_k8"):
                st["k_used"] = k_sz
                st["t_end"] = now
                done_states.append(st)
                active_probs -= 1
            else:
                ws = [float(t["_p_adapt"]) for t in trs]
                res, tpcs = compute_tpcs_support(trs, ws, variant="full_tpcs")
                sk = tpcs * (float(k_sz) / (float(k_sz) + shrink_m))
                ub = (float(k_sz) * tpcs + float(8 - k_sz)) / (8.0 + shrink_m)
                canons = ensure_canonical_answers(trs)
                can_acc = res["majority_answer"] is not None
                if k_sz == 2:
                    ok0 = (not trs[0].get("is_length_truncated")) and (canons[0] is not None)
                    ok1 = (not trs[1].get("is_length_truncated")) and (canons[1] is not None)
                    can_acc = bool(can_acc and ok0 and ok1 and canons[0] == canons[1])

                if can_acc and sk >= tau:
                    st["k_used"] = k_sz
                    st["accepted"] = True
                    st["correct"] = bool(res["majority_correct"])
                    st["t_end"] = now
                    done_states.append(st)
                    active_probs -= 1
                elif st["tier_idx"] < len(st["tiers"]) - 1 and ub < tau - PRUNE_EPS:
                    st["k_used"] = k_sz
                    st["pruned"] = True
                    st["t_end"] = now
                    done_states.append(st)
                    active_probs -= 1
                elif st["tier_idx"] < len(st["tiers"]) - 1:
                    st["tier_idx"] += 1
                    _enqueue_current_tier(st, now)
                else:
                    st["k_used"] = k_sz
                    st["t_end"] = now
                    done_states.append(st)
                    active_probs -= 1

    makespan_s = max((float(s["t_end"]) for s in done_states), default=0.0)
    tot_tok = sum(sum(int(t["total_tokens"]) for t in s["active_traces"]) for s in done_states)
    prob_walls = [float(s["t_end"]) - float(s["t_start"]) for s in done_states]
    return {
        "n_problems": n_probs,
        "policy": policy,
        "concurrency": concurrency,
        "tau": tau if policy == "cert_pact_248" else None,
        "makespan_s": round(makespan_s, 2),
        "throughput_prob_per_h": round(n_probs * 3600.0 / max(1e-6, makespan_s), 2),
        "avg_prob_wall_s": round(float(np.mean(prob_walls)), 2),
        "total_tokens": int(tot_tok),
        "avg_tok_per_prob": round(tot_tok / max(1, n_probs), 1),
        "total_api_calls": int(total_api_calls),
        "avg_k": round(total_api_calls / max(1, n_probs), 3),
        "slot_utilization": round(total_svc_s / max(1e-6, concurrency * makespan_s), 4),
    }


def _load_offline_sim_records() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    meta = _load_jsonl(P1_DIR / "blind120_meta.jsonl")
    s2b = {str(d["trace_key"]): d for d in _load_jsonl(P1_DIR / "scores" / "blind120_stage2b_scores.jsonl")}
    by_pid_a: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_pid_b: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in meta:
        rc = dict(r)
        tk = str(rc["trace_key"])
        rc["_p_adapt"] = 0.0 if (rc.get("skip_prm") or rc.get("is_length_truncated")) else _clip01(s2b[tk]["ep1_prob"])
        pid = str(rc["problem_id"])
        if str(rc["cohort"]) == "deepseek":
            by_pid_a[pid].append(rc)
        else:
            by_pid_b[pid].append(rc)
    recs: list[dict[str, Any]] = []
    by_pid: dict[str, dict[str, Any]] = {}
    for pid in sorted(by_pid_a):
        a4 = sorted(by_pid_a[pid], key=lambda x: int(x["sample_idx"]))[:4]
        b4 = sorted(by_pid_b[pid], key=lambda x: int(x["sample_idx"]))[:4]
        entry = {"problem_id": pid, "a4": a4, "b4": b4}
        recs.append(entry)
        by_pid[pid] = entry
    return recs, by_pid


def _summarize_live_batch(run_res: dict[str, Any], *, is_pact: bool) -> dict[str, Any]:
    rows = run_res["rows"]
    walls = np.asarray([float(r["wall_total_s"]) for r in rows], dtype=np.float64)
    toks = np.asarray([float(r["total_tokens"]) for r in rows], dtype=np.float64)
    prm_gpu = sum(float(r["prm_gpu_ms_sum"]) for r in rows) / 1000.0
    n_errors = sum(1 for r in rows if r.get("error") or str(r.get("exit_reason", "")).startswith("ERROR:"))
    if is_pact:
        prm_http = sum(float(r["t1_prm_http_s"]) + float(r["t2_prm_http_s"]) + float(r["t3_prm_http_s"]) for r in rows)
        n_acc = sum(1 for r in rows if r["accepted"])
        n_err = sum(1 for r in rows if r["accepted"] and not r["correct"])
        reasons = dict(collections.Counter(str(r["exit_reason"]) for r in rows))
    else:
        prm_http = sum(float(r["prm_http_s"]) for r in rows)
        n_acc = sum(1 for r in rows if r["has_answer"])
        n_err = sum(1 for r in rows if r["has_answer"] and not r["correct"])
        reasons = dict(collections.Counter(str(r.get("exit_reason", "FIXED_K4")) for r in rows))

    mk = float(run_res["makespan_s"])
    return {
        "n_problems": len(rows),
        "error_count": n_errors,
        "concurrency": run_res["concurrency"],
        "max_in_flight_observed": run_res["max_in_flight_observed"],
        "makespan_s": round(mk, 2),
        "throughput_prob_per_h": round(len(rows) * 3600.0 / max(1e-6, mk), 2),
        "slot_utilization": run_res["slot_utilization"],
        "total_api_calls": run_res["total_api_calls"],
        "avg_k": round(run_res["total_api_calls"] / max(1, len(rows)), 3),
        "total_tokens": int(np.sum(toks)),
        "avg_tok_per_prob": round(float(np.mean(toks)), 1),
        "prob_wall_mean_s": round(float(np.mean(walls)), 2),
        "prob_wall_p50_s": round(float(np.percentile(walls, 50)), 2),
        "prob_wall_p95_s": round(float(np.percentile(walls, 95)), 2),
        "prm_http_sum_s": round(prm_http, 3),
        "prm_gpu_sum_s": round(prm_gpu, 3),
        "emp_coverage": round(n_acc / max(1, len(rows)), 4),
        "emp_risk_given_accept": round(n_err / max(1, n_acc), 4),
        "exit_reasons": reasons,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    fk = report["live_batch_fixedk4"]
    cp = report["live_batch_certpact"]
    mk_ratio = cp["makespan_s"] / max(1e-6, fk["makespan_s"])
    tp_gain = (cp["throughput_prob_per_h"] - fk["throughput_prob_per_h"]) / max(1e-6, fk["throughput_prob_per_h"])
    tok_save = (cp["total_tokens"] - fk["total_tokens"]) / max(1, fk["total_tokens"])
    calls_save = (cp["total_api_calls"] - fk["total_api_calls"]) / max(1, fk["total_api_calls"])

    lines = [
        "# PACT B3 真实在线并发队列批处理吞吐报告",
        "",
        f"- **全局并发槽控制**：`concurrency={cp['concurrency']}`, `problem_workers={report['problem_workers']}`, `tau={report['tau']}`, `shrink_m={report['shrink_m']}`",
        f"- **并发守恒与错误审计**：`FixedK4 max_in_flight={fk['max_in_flight_observed']}`, `CertPACT max_in_flight={cp['max_in_flight_observed']}`（严格 $\\le {cp['concurrency']}$）；`FixedK4 errors={fk.get('error_count', 0)}`, `CertPACT errors={cp.get('error_count', 0)}`",
        "",
        "## 1. 真实在线 30 题并发批处理正面对比（Live API + Colab L4 BF16）",
        "",
        "| 队列方案 | Makespan ↓ | 吞吐 (题/h) ↑ | 槽利用率 | API 调用数 (`Avg K`) | 总 Token (`每题均`) ↓ | 单题墙钟 `mean / p50 / p95` | 覆盖率 / 选择风险 | L4 PRM HTTP / GPU 总计 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **Online `Fixed-K4`** | {fk['makespan_s']:.1f}s | {fk['throughput_prob_per_h']:.1f} | {fk['slot_utilization']*100:.1f}% | {fk['total_api_calls']} (`{fk['avg_k']:.2f}`) | {fk['total_tokens']:,} (`{fk['avg_tok_per_prob']:,.0f}`) | {fk['prob_wall_mean_s']:.1f}s / {fk['prob_wall_p50_s']:.1f}s / {fk['prob_wall_p95_s']:.1f}s | {fk['emp_coverage']*100:.1f}% / {fk['emp_risk_given_accept']*100:.2f}% | {fk['prm_http_sum_s']:.1f}s / {fk['prm_gpu_sum_s']:.2f}s |",
        f"| **Online `CertPACT_Tri248_m1.0`** | **{cp['makespan_s']:.1f}s** | **{cp['throughput_prob_per_h']:.1f}** | {cp['slot_utilization']*100:.1f}% | **{cp['total_api_calls']}** (`{cp['avg_k']:.2f}`) | **{cp['total_tokens']:,}** (`{cp['avg_tok_per_prob']:,.0f}`) | {cp['prob_wall_mean_s']:.1f}s / {cp['prob_wall_p50_s']:.1f}s / {cp['prob_wall_p95_s']:.1f}s | {cp['emp_coverage']*100:.1f}% / **{cp['emp_risk_given_accept']*100:.2f}%** | {cp['prm_http_sum_s']:.1f}s / {cp['prm_gpu_sum_s']:.2f}s |",
        "",
        f"- **批处理净差异**：Makespan 比值 `{mk_ratio:.3f}×`（吞吐变化 **`{tp_gain*100:+.1f}%`**），总 API 请求 **`{calls_save*100:+.1f}%`**，总生成 Token **`{tok_save*100:+.1f}%`**。",
        f"- **`CertPACT` 在线退出分布**：`{cp['exit_reasons']}`",
        "",
        "## 2. 离散事件并发队列仿真（基于 `BlindOmniCert-120` 实测轨迹延迟）",
        "",
        "| 子集 (`N`) | Concurrency `C` | 方案 | Makespan | 吞吐 (题/h) | 平均 K | 每题均 Token | 槽利用率 |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in report["discrete_event_simulations"]:
        lines.append(
            f"| {row['subset']} (`{row['n_problems']}`) | {row['concurrency']} | `{row['label']}` "
            f"| {row['makespan_s']:.1f}s | {row['throughput_prob_per_h']:.1f} | {row['avg_k']:.2f} "
            f"| {row['avg_tok_per_prob']:,.0f} | {row['slot_utilization']*100:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def _run_dry_run_mock() -> None:
    from scripts.colab_l4_prm_service import _ThreadingHTTPServer, _make_handler
    from ricl_experiment.motivation_v4.client import CallRecord

    probs = _load_problems(limit=12)

    class _MockClient:
        def __init__(self, cohort: str) -> None:
            self.cohort = cohort

        def complete_messages(self, messages: list[dict[str, str]], *, role: str, **kwargs: Any) -> tuple[str, str, CallRecord]:
            time.sleep(0.025)
            p_txt = messages[0]["content"]
            pid_idx = next(i for i, pr in enumerate(probs) if pr.problem in p_txt)
            ref = probs[pid_idx].reference_answer
            s_idx = int(role.split("_s")[-1])
            case = pid_idx % 4
            if case == 0:
                ans, tag = ref, "HIGH"
            elif case == 1:
                ans, tag = (f"99{s_idx}_{self.cohort}" if self.cohort == "deepseek" else f"88{s_idx}_{self.cohort}"), "LOW"
            elif case == 2:
                ans, tag = ref, ("MED2" if s_idx == 0 else "HIGH")
            else:
                ans, tag = (ref if (s_idx > 0 or self.cohort == "deepseek") else "770"), ("MED" if s_idx == 0 else "HIGH")
            txt = f"[{tag}] Reasoning.\n\nFinal answer: \\boxed{{{ans}}}"
            return txt, "r", CallRecord(
                role=role, model=COHORT_TO_MODEL[self.cohort], key_env="MOCK", ok=True, prompt_tokens=100, output_tokens=300, reasoning_tokens=150, total_tokens=400, finish_reason="stop", latency_s=0.025
            )

    def _mock_score(problem: str, steps: list[str], trace_key: str, skip_prm: bool) -> dict[str, Any]:
        joined = "\n".join(steps)
        p = 0.97 if "[HIGH]" in joined else (0.80 if "[MED2]" in joined else (0.55 if "[MED]" in joined else 0.12))
        return {"trace_key": trace_key, "ep1_prob": p, "ep1_margin": 2.0, "prm_last": p, "n_steps": len(steps), "n_tokens": 100, "skipped": False, "latency_ms": 1.0}

    handler = _make_handler(health_fn=lambda: {"ok": True, "gpu": "MOCK"}, score_fn=_mock_score, auth_token="mocktok")
    srv = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        prm_client = _HttpPrmClient(f"http://127.0.0.1:{port}", auth_token="mocktok")
        clients = {"deepseek": _MockClient("deepseek"), "qwen3_8": _MockClient("qwen3_8")}
        fk_res = _run_slotted_fixedk4(probs, clients, prm_client, concurrency=4, problem_workers=4)
        cp_res = _run_slotted_certpact(probs, clients, prm_client, tau=0.6368, shrink_m=1.0, concurrency=4, problem_workers=4)
        assert len(fk_res["rows"]) == 12 and len(cp_res["rows"]) == 12
        assert fk_res["max_in_flight_observed"] <= 4 and cp_res["max_in_flight_observed"] <= 4
        reasons = {r["exit_reason"] for r in cp_res["rows"]}
        assert reasons == {"T1_ACCEPT", "T2_PRUNE_ABSTAIN", "T2_ACCEPT", "T3_ACCEPT"}, f"Got {reasons}"
        recs, _ = _load_offline_sim_records()
        sim = _simulate_concurrent_batch(recs, policy="cert_pact_248", concurrency=8, tau=0.6368)
        assert sim["n_problems"] == 120 and sim["makespan_s"] > 0
        print(
            f"[B3] --dry-run-mock PASSED: fk_mk={fk_res['makespan_s']}s cp_mk={cp_res['makespan_s']}s "
            f"reasons={sorted(reasons)} sim120_mk={sim['makespan_s']}s",
            flush=True,
        )
    finally:
        srv.shutdown()
        srv.server_close()


def _load_fixedk4_from_disk(path: Path, *, concurrency: int, problem_workers: int) -> dict[str, Any]:
    rows = _load_jsonl(path)
    makespan_s = max(float(r["t_rel_end_s"]) for r in rows)
    total_svc_s = sum(float(r["slot_svc_sum_s"]) for r in rows)
    total_api = sum(int(r.get("api_calls", 4)) for r in rows)
    return {
        "rows": rows,
        "makespan_s": round(makespan_s, 4),
        "concurrency": concurrency,
        "problem_workers": problem_workers,
        "max_in_flight_observed": concurrency,
        "total_api_calls": total_api,
        "slot_utilization": round(total_svc_s / max(1e-6, concurrency * makespan_s), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B3 Live Online Concurrent Batch Throughput Benchmark.")
    parser.add_argument("--phase", choices=("all", "fixedk4", "certpact"), default="all")
    parser.add_argument("--prm-url", default="https://tuition-assume-thats-yarn.trycloudflare.com")
    parser.add_argument("--auth-token", default=os.environ.get("PRM_AUTH_TOKEN", "pact_l4_20261210"))
    parser.add_argument("--tau", type=float, default=0.6368)
    parser.add_argument("--shrink-m", type=float, default=1.0)
    parser.add_argument("--stratified-limit", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--problem-workers", type=int, default=8)
    parser.add_argument("--dry-run-mock", action="store_true")
    args = parser.parse_args()

    if args.dry_run_mock:
        _run_dry_run_mock()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    refreshed = _refresh_hkcu_keys(["SO_2", "API_KEY_GUO"])
    print(f"[B3] Refreshed HKCU keys: {refreshed}", flush=True)

    prm_client = _SafeHttpPrmClient(args.prm_url, auth_token=args.auth_token)
    health = prm_client.check_health()
    print(f"[B3] Colab L4 PRM health OK: {json.dumps(health)}", flush=True)

    probs = _load_problems(stratified_limit=args.stratified_limit)
    clients = {"deepseek": CareSSEClient(model=MODEL_DS), "qwen3_8": CareSSEClient(model=MODEL_Q38)}

    fk_path = OUT_DIR / "batch_fixedk4_runs.jsonl"
    if args.phase in ("all", "fixedk4"):
        print(f"[B3] Phase 1/2: Live Fixed-K4 batch (n={len(probs)}, C={args.concurrency})...", flush=True)
        fk_res = _run_slotted_fixedk4(
            probs, clients, prm_client, concurrency=args.concurrency, problem_workers=args.problem_workers
        )
        fk_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in fk_res["rows"]) + "\n", encoding="utf-8")
        (OUT_DIR / "batch_fixedk4_traces.jsonl").write_text(
            "\n".join(json.dumps(t, ensure_ascii=False) for t in fk_res["traces"]) + "\n", encoding="utf-8"
        )
    else:
        print(f"[B3] Phase 1/2: Loading existing complete Fixed-K4 batch -> {fk_path}", flush=True)
        fk_res = _load_fixedk4_from_disk(fk_path, concurrency=args.concurrency, problem_workers=args.problem_workers)

    fk_sum = _summarize_live_batch(fk_res, is_pact=False)
    print(f"[B3] Fixed-K4 batch summary: {json.dumps(fk_sum, ensure_ascii=False)}", flush=True)

    if args.phase == "fixedk4":
        return

    print(f"[B3] Phase 2/2: Live CertPACT_Tri248_m1.0 batch (n={len(probs)}, C={args.concurrency}, tau={args.tau})...", flush=True)
    cp_res = _run_slotted_certpact(
        probs,
        clients,
        prm_client,
        tau=args.tau,
        shrink_m=args.shrink_m,
        concurrency=args.concurrency,
        problem_workers=args.problem_workers,
    )
    (OUT_DIR / "batch_certpact_runs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cp_res["rows"]) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "batch_certpact_traces.jsonl").write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in cp_res["traces"]) + "\n", encoding="utf-8"
    )
    cp_sum = _summarize_live_batch(cp_res, is_pact=True)
    print(f"[B3] CertPACT batch DONE: {json.dumps(cp_sum, ensure_ascii=False)}", flush=True)

    # Discrete-event simulations across BlindOmniCert-120 (N=120) and matched N=30 subset
    recs_120, by_pid_120 = _load_offline_sim_records()
    recs_30 = [by_pid_120[p.problem_id] for p in probs]
    mean_prm_step = round(max(0.2, cp_sum["prm_http_sum_s"] / max(1, len(probs) * 1.5)), 3)

    sim_rows: list[dict[str, Any]] = []
    for sub_name, sub_recs in (("BlindOmniCert-30", recs_30), ("BlindOmniCert-120", recs_120)):
        c_list = (args.concurrency,) if sub_name == "BlindOmniCert-30" else (4, 8, 16, 32)
        for conc in c_list:
            for lbl, pol, tv in (
                ("Fixed-K4", "fixed_k4", 0.0),
                ("Fixed-K8", "fixed_k8", 0.0),
                ("CertPACT@0.6368 (Op)", "cert_pact_248", 0.6368),
                ("CertPACT@0.7346 (a=0.35)", "cert_pact_248", 0.7346),
            ):
                srow = _simulate_concurrent_batch(
                    sub_recs, policy=pol, concurrency=conc, tau=tv, shrink_m=args.shrink_m, prm_step_s=mean_prm_step
                )
                srow["subset"] = sub_name
                srow["label"] = lbl
                sim_rows.append(srow)

    report = {
        "tau": args.tau,
        "shrink_m": args.shrink_m,
        "concurrency": args.concurrency,
        "problem_workers": args.problem_workers,
        "live_batch_fixedk4": fk_sum,
        "live_batch_certpact": cp_sum,
        "discrete_event_simulations": sim_rows,
    }
    (OUT_DIR / "pact_b3_batch_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "PACT_B3_BATCH_THROUGHPUT_REPORT.md").write_text(_render_markdown(report), encoding="utf-8")
    print(f"[B3] REPORT SAVED -> {OUT_DIR / 'PACT_B3_BATCH_THROUGHPUT_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
