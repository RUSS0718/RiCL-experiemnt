"""Randomized Double-Latin-Square Live Concurrent Benchmark (B3 v3).

Implements Issue #81 P1 randomized online concurrency protocol over fresh
``B1_New140`` problems completely disjoint from B3 v2:
  - Alternating concurrency blocks C in {4, 8} across balanced 3x3 Latin squares
    (Exact-Stop 2->4->6->8 vs Full-PACT Tri248 vs Fixed-K8)
  - Locked threshold (tau=0.6368, shrink_m=1.0) with zero test-set tuning
  - Full operational telemetry: requests, failures, timeouts, drop retries,
    retry waste tokens, billed total tokens, per-provider breakdown, P50/P95/makespan,
    and verifier GPU/HTTP overhead
  - Atomic per-(block, arm) persistence & crash-safe ``--resume``
  - Built-in ``--dry-run-mock`` (local loopback mock) & ``--smoke-live`` verification.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import hashlib
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

import ricl_experiment.care_study.client_pool as _client_pool_mod
from ricl_experiment.care_study.client_pool import CARE_MODELS
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.motivation_v4.client import CallRecord
from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers
from ricl_experiment.runtime.providers.chat_completions import (
    ProviderHTTPError,
    ProviderOutcomeUnknownError,
    ProviderProtocolError,
    ProviderTimeoutError,
)
from scripts.run_pact_b3_batch_throughput import _clip01, _SafeHttpPrmClient, _SlotController
from scripts.run_pact_b3_v2_batch_throughput import _BoundedCareSSEClient
from scripts.run_pact_p1_online_router import (
    COHORT_TO_MODEL,
    MODEL_DS,
    MODEL_Q38,
    _build_trace_dict,
    _HttpPrmClient,
    _is_valid_trace_record,
    _refresh_hkcu_keys,
    _score_live_traces,
)
from scripts.run_pact_upgrade_suite import _load_jsonl
from scripts.wp16_evaluators import evaluate_5arm_paths, prefix_decisions_safe

WP16_LOCK_PATH = REPO_ROOT / "results" / "pact_wp16" / "wp16_protocol_lock.json"
DEFAULT_P1_PROBLEMS = REPO_ROOT / "results" / "pact_p1_blind120" / "dataset" / "problems.jsonl"
DEFAULT_NEW140_PROBLEMS = REPO_ROOT / "results" / "pact_b1_blind260" / "dataset" / "new140_problems.jsonl"
DEFAULT_NEW140_KEY = REPO_ROOT / "results" / "pact_b1_blind260" / "dataset" / "new140_answer_key.jsonl"
OUT_DIR = REPO_ROOT / "results" / "pact_b3_v3_randomized_live"
PRUNE_EPS = 1e-11


def _configure_live_providers() -> list[str]:
    """Configure Dual/Quad-key Sophnet Qwen3.8 + DeepSeek-v4.1 endpoints and refresh HKCU keys."""
    refreshed = _refresh_hkcu_keys(["SO_2", "SO_3", "SO_4", "SO_1", "API_KEY_GUO"])
    CARE_MODELS["qwen3.8-flash"] = {
        "family": "Qwen3.8",
        "host": "api.sophnet.com",
        "api_model": "qwen3.8-flash",
        "key_order": ("SO_2", "SO_3", "SO_4", "SO_1"),
        "timeout": 1200.0,
        "socket_timeout": 120.0,
    }
    CARE_MODELS["deepseek-v4.1-flash-1017"]["timeout"] = 1200.0
    CARE_MODELS["deepseek-v4.1-flash-1017"]["socket_timeout"] = 120.0
    return refreshed


class _TelemetrySSEClient(_BoundedCareSSEClient):
    """SSE client capturing inner HTTP/timeout/transport attempt events alongside CallRecord."""

    def complete_messages_tracked(
        self,
        messages: list[dict[str, str]],
        *,
        role: str,
        max_output_tokens: int = 32768,
        reasoning_effort: str = "high",
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_reasoning_chars: int | None = None,
    ) -> tuple[str, str, CallRecord, dict[str, int]]:
        last_err = ""
        rate_limit_hits = 0
        attempts = 0
        max_attempts = 6
        failed_attempts = 0
        timeout_count = 0
        cap = max_reasoning_chars if max_reasoning_chars is not None else getattr(self, "max_reasoning_chars", None)
        sse_kwargs: dict[str, Any] = {"max_reasoning_chars": int(cap)} if cap is not None and int(cap) > 0 else {}

        while attempts < max_attempts:
            attempts += 1
            key_env, api_key = self._acquire_key()
            t0 = time.monotonic()
            try:
                reply, reasoning_text = _client_pool_mod._post_tokenrhythm_messages_sse(
                    host=self.host,
                    model_name=self.api_model,
                    api_key=api_key,
                    messages=messages,
                    max_output_tokens=max_output_tokens,
                    reasoning_effort=reasoning_effort,
                    temperature=temperature,
                    top_p=top_p,
                    timeout=self.timeout,
                    socket_timeout_cap=self.socket_timeout_cap,
                    **sse_kwargs,
                )
                dt = round(time.monotonic() - t0, 3)
                p_tok = reply.input_tokens if isinstance(reply.input_tokens, int) else 0
                o_tok = reply.output_tokens if isinstance(reply.output_tokens, int) else 0
                r_tok = reply.reasoning_tokens if isinstance(reply.reasoning_tokens, int) else 0
                anomaly = (
                    reply.input_tokens == "unknown"
                    or reply.output_tokens == "unknown"
                    or (r_tok > 0 and o_tok < r_tok)
                )
                rec = CallRecord(
                    role=role,
                    model=self.model,
                    key_env=key_env,
                    ok=True,
                    prompt_tokens=p_tok,
                    output_tokens=o_tok,
                    reasoning_tokens=r_tok,
                    total_tokens=p_tok + o_tok,
                    finish_reason=str(reply.finish_reason),
                    latency_s=dt,
                    token_accounting_anomaly=anomaly,
                )
                return reply.text, reasoning_text, rec, {
                    "attempts": attempts,
                    "failed_attempts": failed_attempts,
                    "timeout_count": timeout_count,
                }
            except ProviderHTTPError as exc:
                dt = round(time.monotonic() - t0, 3)
                failed_attempts += 1
                last_err = f"http_{exc.status_code}"
                if exc.status_code in (401, 402, 403):
                    self._mark_exhausted(key_env)
                    rate_limit_hits = 0
                    continue
                if exc.status_code in (429, 462):
                    rate_limit_hits += 1
                    with self._lock:
                        if len(self._key_pool) > 1:
                            self._active_idx = (self._active_idx + 1) % len(self._key_pool)
                    time.sleep(min(25.0, 2.5 * (2 ** min(rate_limit_hits - 1, 3))))
                    continue
                if exc.status_code >= 500:
                    time.sleep(min(25.0, 3.0 * attempts))
                    continue
                return "", "", CallRecord(
                    role=role,
                    model=self.model,
                    key_env=key_env,
                    ok=False,
                    prompt_tokens=0,
                    output_tokens=0,
                    reasoning_tokens=0,
                    total_tokens=0,
                    finish_reason="error",
                    latency_s=dt,
                    error=last_err,
                ), {
                    "attempts": attempts,
                    "failed_attempts": failed_attempts,
                    "timeout_count": timeout_count,
                }
            except ProviderTimeoutError as exc:
                dt = round(time.monotonic() - t0, 3)
                failed_attempts += 1
                timeout_count += 1
                return "", "", CallRecord(
                    role=role,
                    model=self.model,
                    key_env=key_env,
                    ok=False,
                    prompt_tokens=0,
                    output_tokens=0,
                    reasoning_tokens=0,
                    total_tokens=0,
                    finish_reason="error",
                    latency_s=dt,
                    error=f"ProviderTimeoutError:{exc}",
                ), {
                    "attempts": attempts,
                    "failed_attempts": failed_attempts,
                    "timeout_count": timeout_count,
                }
            except (ProviderOutcomeUnknownError, ProviderProtocolError) as exc:
                failed_attempts += 1
                last_err = f"{type(exc).__name__}:{exc}"
                time.sleep(min(20.0, 2.5 * attempts))
                continue

        return "", "", CallRecord(
            role=role,
            model=self.model,
            key_env="exhausted_or_failed",
            ok=False,
            prompt_tokens=0,
            output_tokens=0,
            reasoning_tokens=0,
            total_tokens=0,
            finish_reason="error",
            latency_s=0.0,
            error=last_err or "max_attempts_exceeded",
        ), {
            "attempts": attempts,
            "failed_attempts": failed_attempts,
            "timeout_count": timeout_count,
        }


def _generate_tracked_trace(
    prob: CareProblem,
    model: str,
    s_idx: int,
    client: Any,
    *,
    max_tokens: int = 32768,
    max_drop_retries: int = 1,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Call tracked SSE (or mock) client with drop-retry recovery and full waste telemetry."""
    from ricl_experiment.baselines.cisc import build_math_cot_prompt

    prompt = build_math_cot_prompt(prob.problem)
    drop_retries = 0
    failed_attempts = 0
    timeout_count = 0
    total_attempts = 0
    waste_tokens = 0
    last_tr: dict[str, Any] | None = None

    for attempt in range(max_drop_retries + 1):
        if attempt > 0:
            drop_retries += 1
        if hasattr(client, "complete_messages_tracked"):
            text, r_text, rec, meta = client.complete_messages_tracked(
                [{"role": "user", "content": prompt}],
                role=f"b3v3_s{s_idx}",
                max_output_tokens=max_tokens,
                reasoning_effort="high",
                temperature=0.7,
                top_p=0.95,
            )
            failed_attempts += int(meta.get("failed_attempts", 0))
            timeout_count += int(meta.get("timeout_count", 0))
            total_attempts += int(meta.get("attempts", 1))
        else:
            text, r_text, rec = client.complete_messages(
                [{"role": "user", "content": prompt}],
                role=f"b3v3_s{s_idx}",
                max_output_tokens=max_tokens,
                reasoning_effort="high",
                temperature=0.7,
                top_p=0.95,
            )
            total_attempts += 1
            if not rec.ok:
                failed_attempts += 1
                if str(rec.error or "").startswith("ProviderTimeoutError"):
                    timeout_count += 1
        tr = _build_trace_dict(prob, model, s_idx, text, r_text, rec)
        last_tr = tr
        if _is_valid_trace_record(tr):
            return tr, {
                "total_attempts": total_attempts,
                "failed_attempts": failed_attempts,
                "timeout_count": timeout_count,
                "drop_retries": drop_retries,
                "retry_waste_tokens": waste_tokens,
            }
        waste_tokens += int(tr.get("total_tokens", 0))
        print(
            f"  [retry:{prob.problem_id}|{model}|s={s_idx}] attempt={attempt+1}/{max_drop_retries+1} "
            f"ok={rec.ok} fr={rec.finish_reason} err={rec.error} waste_tok={waste_tokens}",
            flush=True,
        )

    fallback = last_tr or _build_trace_dict(
        prob, model, s_idx, "", "", CallRecord(role=f"b3v3_s{s_idx}", model=model, key_env="none", ok=False, error="unknown_drop")
    )
    return fallback, {
        "total_attempts": total_attempts,
        "failed_attempts": failed_attempts,
        "timeout_count": timeout_count,
        "drop_retries": drop_retries,
        "retry_waste_tokens": max(0, waste_tokens - int(fallback.get("total_tokens", 0))),
    }


def _load_b3v3_problems(
    problems_path: Path = DEFAULT_NEW140_PROBLEMS,
    key_path: Path = DEFAULT_NEW140_KEY,
    *,
    n_problems: int = 36,
    block_size: int = 6,
    seed: int = 42,
) -> list[CareProblem]:
    """Load band-stratified blocks from fresh ``B1_New140`` (100% disjoint from B3 v2)."""
    p_rows = _load_jsonl(problems_path)
    k_rows = _load_jsonl(key_path)
    kmap = {str(r["problem_id"]): str(r["reference_answer"]) for r in k_rows}
    by_src: dict[str, list[CareProblem]] = collections.defaultdict(list)
    for r in p_rows:
        pid = str(r["problem_id"])
        src = str(r["source"])
        by_src[src].append(
            CareProblem(
                problem_id=pid,
                question_group_id=str(r["question_group_id"]),
                source=src,
                difficulty_tag=str(r.get("difficulty_tag") or src),
                split="b3_v3_new140",
                problem=str(r["problem"]),
                reference_answer=kmap[pid],
            )
        )
    rng = random.Random(seed)
    bands = sorted(by_src.keys())
    for b in bands:
        rng.shuffle(by_src[b])

    n_blocks = max(1, (n_problems + block_size - 1) // block_size)
    out: list[CareProblem] = []
    cursors = {b: 0 for b in bands}
    for b_idx in range(n_blocks):
        take_n = min(block_size, n_problems - len(out))
        block_items: list[CareProblem] = []
        idx = 0
        while len(block_items) < take_n:
            band = bands[(b_idx + idx) % len(bands)]
            pos = cursors[band]
            if pos < len(by_src[band]):
                block_items.append(by_src[band][pos])
                cursors[band] = pos + 1
            idx += 1
            if idx > 100 and all(cursors[k] >= len(by_src[k]) for k in bands):
                break
        random.Random(seed + 100 + b_idx).shuffle(block_items)
        out.extend(block_items)
    return out[:n_problems]


def build_block_randomized_schedule(
    problem_ids: list[str],
    arms: tuple[str, ...] = ("exact_stop", "full_pact", "fixed_k8"),
    *,
    concurrency_slots: tuple[int, ...] = (4, 8),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Construct legacy per-problem block-randomized schedule (kept for backward compatibility)."""
    rng = random.Random(seed)
    shuffled_pids = list(problem_ids)
    rng.shuffle(shuffled_pids)
    schedule: list[dict[str, Any]] = []
    step = max(1, len(concurrency_slots))
    for block_idx, start in enumerate(range(0, len(shuffled_pids), step)):
        batch_pids = shuffled_pids[start : start + len(concurrency_slots)]
        slots_perm = list(concurrency_slots)
        rng.shuffle(slots_perm)
        for pid, conc in zip(batch_pids, slots_perm):
            arm_order = list(arms)
            rng.shuffle(arm_order)
            for sub_order, arm in enumerate(arm_order):
                schedule.append(
                    {
                        "block_idx": block_idx,
                        "sub_order": sub_order,
                        "problem_id": pid,
                        "arm": arm,
                        "concurrency_slot": int(conc),
                    }
                )
    return schedule


def _random_latin_square_3(arms: tuple[str, str, str], rng: random.Random) -> list[list[str]]:
    base = [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
    row_perm = [0, 1, 2]
    col_perm = [0, 1, 2]
    sym_perm = list(arms)
    rng.shuffle(row_perm)
    rng.shuffle(col_perm)
    rng.shuffle(sym_perm)
    return [[sym_perm[base[r][c]] for c in col_perm] for r in row_perm]


def build_latin_square_block_schedule(
    problem_ids: list[str],
    arms: tuple[str, ...] = ("exact_stop", "full_pact", "fixed_k8"),
    *,
    block_size: int = 6,
    concurrency_slots: tuple[int, ...] = (4, 8),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build balanced Double-Latin-Square block schedule alternating concurrency slots across time."""
    if len(arms) != 3:
        raise ValueError(f"Expected 3 arms for balanced Latin square, got {arms}")
    rng = random.Random(seed)
    n_blocks = max(1, (len(problem_ids) + block_size - 1) // block_size)
    squares: dict[int, list[list[str]]] = {}
    slot_counts: dict[int, int] = {int(c): 0 for c in concurrency_slots}
    arms3 = (arms[0], arms[1], arms[2])
    for c in concurrency_slots:
        squares[int(c)] = _random_latin_square_3(arms3, rng)

    blocks: list[dict[str, Any]] = []
    for b_idx in range(n_blocks):
        chunk = problem_ids[b_idx * block_size : (b_idx + 1) * block_size]
        if not chunk:
            break
        conc = int(concurrency_slots[b_idx % len(concurrency_slots)])
        ls_idx = slot_counts[conc] % 3
        slot_counts[conc] += 1
        arm_order = list(squares[conc][ls_idx])
        blocks.append(
            {
                "block_idx": b_idx,
                "concurrency": conc,
                "problem_workers": max(conc, min(2 * conc, conc + len(chunk) // 2)) if conc <= 4 else max(conc, conc + 4),
                "arm_order": arm_order,
                "problem_ids": list(chunk),
            }
        )
    return blocks


def estimate_dry_run_budget(
    n_problems: int,
    arms: tuple[str, ...],
    *,
    mean_tokens_per_trace: int = 13610,
    expected_k_by_arm: dict[str, float] | None = None,
    price_per_1m_tokens_usd: float = 0.35,
) -> dict[str, Any]:
    """Compute bounded request and token envelope for live scheduling."""
    k_map = expected_k_by_arm or {"fixed_k8": 8.0, "exact_stop": 6.1, "full_pact": 3.8}
    per_arm = {}
    tot_reqs = 0
    max_reqs = n_problems * 8 * len(arms)
    tot_tok = 0
    for arm in arms:
        ek = float(k_map.get(arm, 8.0))
        reqs = round(n_problems * ek)
        toks = reqs * int(mean_tokens_per_trace)
        per_arm[arm] = {"expected_requests": reqs, "worst_case_requests": n_problems * 8, "expected_tokens": toks}
        tot_reqs += reqs
        tot_tok += toks
    return {
        "n_problems": n_problems,
        "arms": list(arms),
        "expected_total_requests": tot_reqs,
        "hard_cap_requests": max_reqs,
        "expected_total_tokens": tot_tok,
        "estimated_cost_usd": round((tot_tok / 1_000_000.0) * float(price_per_1m_tokens_usd), 2),
        "worst_case_cost_usd": round(((max_reqs * mean_tokens_per_trace) / 1_000_000.0) * float(price_per_1m_tokens_usd), 2),
        "per_arm": per_arm,
    }


def _collect_masses(trs: list[dict[str, Any]], ws: list[float]) -> dict[str, float]:
    canons = ensure_canonical_answers(trs)
    masses: dict[str, float] = {}
    for tr, can, w in zip(trs, canons, ws, strict=True):
        if (not tr.get("is_length_truncated")) and (can is not None) and (not tr.get("skip_prm")):
            masses[can] = masses.get(can, 0.0) + w
    return masses


def _provider_stats_from_pairs(pairs: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    ds_tok = sum(int(tr.get("total_tokens", 0)) for coh, tr in pairs if coh == "deepseek")
    q_tok = sum(int(tr.get("total_tokens", 0)) for coh, tr in pairs if coh != "deepseek")
    ds_calls = sum(1 for coh, _ in pairs if coh == "deepseek")
    q_calls = sum(1 for coh, _ in pairs if coh != "deepseek")
    return {
        "deepseek_calls": ds_calls,
        "deepseek_tokens": ds_tok,
        "qwen38_calls": q_calls,
        "qwen38_tokens": q_tok,
    }


def _run_arm_on_block(
    arm: str,
    probs: list[CareProblem],
    clients: dict[str, Any],
    prm_client: _HttpPrmClient,
    *,
    block_idx: int,
    tau: float,
    shrink_m: float,
    concurrency: int,
    problem_workers: int,
) -> dict[str, Any]:
    """Execute one randomized arm (``exact_stop``, ``full_pact``, or ``fixed_k8``) on one block."""
    slots = _SlotController(concurrency)
    t_start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    traces_dump: list[dict[str, Any]] = []
    dump_lock = threading.Lock()
    horizon = 8
    cutoff = (float(horizon) + float(shrink_m)) * float(tau)

    def _exec_jobs(prob: CareProblem, jobs: list[tuple[str, int]]) -> tuple[list[tuple[str, dict[str, Any]]], list[float], list[float], float, float, dict[str, int], dict[str, dict[str, dict[str, Any]]]]:
        tg0 = time.perf_counter()
        tier_pairs: list[tuple[str, dict[str, Any]]] = []
        waits: list[float] = []
        svcs: list[float] = []
        tel = {"total_attempts": 0, "failed_attempts": 0, "timeout_count": 0, "drop_retries": 0, "retry_waste_tokens": 0}
        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            futs = [
                (
                    coh,
                    ex.submit(
                        slots.run_in_slot,
                        lambda c=coh, si=s_idx: _generate_tracked_trace(
                            prob, COHORT_TO_MODEL[c], si, clients[c], max_drop_retries=1
                        ),
                    ),
                )
                for coh, s_idx in jobs
            ]
            for coh, fut in futs:
                (tr, tinfo), ws, ss, _, _ = fut.result()
                for k_i in tel:
                    tel[k_i] += int(tinfo.get(k_i, 0))
                waits.append(ws)
                svcs.append(ss)
                tier_pairs.append((coh, tr))
        gen_s = round(time.perf_counter() - tg0, 4)
        sc_map, prm_http_s = _score_live_traces(prob, tier_pairs, prm_client)
        return tier_pairs, waits, svcs, gen_s, prm_http_s, tel, sc_map

    def _one_prob(prob: CareProblem) -> dict[str, Any]:
        tp0 = time.perf_counter()
        t_rel_start = round(tp0 - t_start, 4)
        all_pairs: list[tuple[str, dict[str, Any]]] = []
        all_scores: dict[str, dict[str, Any]] = {}
        waits: list[float] = []
        svcs: list[float] = []
        agg_tel = {"total_attempts": 0, "failed_attempts": 0, "timeout_count": 0, "drop_retries": 0, "retry_waste_tokens": 0}
        tier_prm_http = 0.0
        t1_wall_s = 0.0
        raw_correct = False
        exit_reason = ""
        accepted = False
        correct = False
        k_used = 0
        final_conf = 0.0
        final_answer: str | None = None

        def _append_tier(jobs: list[tuple[str, int]]) -> float:
            nonlocal tier_prm_http
            tpairs, ws, ss, _, p_http, tel, sc_map = _exec_jobs(prob, jobs)
            all_pairs.extend(tpairs)
            all_scores.update(sc_map)
            waits.extend(ws)
            svcs.extend(ss)
            tier_prm_http += p_http
            for k_i in agg_tel:
                agg_tel[k_i] += tel[k_i]
            return round(time.perf_counter() - tp0, 4)

        def _prefix_eval() -> tuple[list[dict[str, Any]], list[float], dict[str, Any], float]:
            trs = [tr for _, tr in all_pairs]
            ws = [
                _clip01(all_scores[f"{coh}|{prob.problem_id}|{int(tr['sample_idx'])}"]["ep1_prob"])
                for coh, tr in all_pairs
            ]
            res, tpcs = compute_tpcs_support(trs, ws, variant="full_tpcs")
            return trs, ws, res, float(tpcs)

        try:
            if arm == "fixed_k8":
                jobs = [(coh, si) for si in range(4) for coh in ("deepseek", "qwen3_8")]
                _ = _append_tier(jobs)
                t1_wall_s = round(time.perf_counter() - tp0, 4)
                trs, _, res, _ = _prefix_eval()
                k_used = len(trs)
                s8 = float(res["winner_weight_sum"]) / (float(horizon) + float(shrink_m))
                has8 = res["majority_answer"] is not None
                raw_correct = bool(has8 and res["majority_correct"])
                accepted = bool(has8 and s8 >= tau)
                correct = bool(accepted and res["majority_correct"])
                final_conf = s8
                final_answer = res["majority_answer"] if accepted else None
                exit_reason = "FIXED_K8_ACCEPT" if accepted else "FIXED_K8_ABSTAIN"

            elif arm == "full_pact":
                t1_wall_s = _append_tier([("deepseek", 0), ("qwen3_8", 0)])
                trs, _, res2, _ = _prefix_eval()
                can2 = ensure_canonical_answers(trs)
                ok0 = (not trs[0].get("is_length_truncated")) and (can2[0] is not None) and (not trs[0].get("skip_prm"))
                ok1 = (not trs[1].get("is_length_truncated")) and (can2[1] is not None) and (not trs[1].get("skip_prm"))
                s2 = float(res2["winner_weight_sum"]) / (2.0 + shrink_m)
                ub2 = (float(res2["winner_weight_sum"]) + 6.0) / (8.0 + shrink_m)
                if ok0 and ok1 and can2[0] == can2[1] and res2["majority_answer"] is not None and s2 >= tau:
                    exit_reason, k_used, accepted, correct, final_conf = "T1_ACCEPT", 2, True, bool(res2["majority_correct"]), s2
                    final_answer = res2["majority_answer"]
                elif ub2 < tau - PRUNE_EPS:
                    exit_reason, k_used, accepted, correct, final_conf = "T1_PRUNE_ABSTAIN", 2, False, False, s2
                else:
                    _append_tier([("deepseek", 1), ("qwen3_8", 1)])
                    trs, _, res4, _ = _prefix_eval()
                    s4 = float(res4["winner_weight_sum"]) / (4.0 + shrink_m)
                    ub4 = (float(res4["winner_weight_sum"]) + 4.0) / (8.0 + shrink_m)
                    if res4["majority_answer"] is not None and s4 >= tau:
                        exit_reason, k_used, accepted, correct, final_conf = "T2_ACCEPT", 4, True, bool(res4["majority_correct"]), s4
                        final_answer = res4["majority_answer"]
                    elif ub4 < tau - PRUNE_EPS:
                        exit_reason, k_used, accepted, correct, final_conf = "T2_PRUNE_ABSTAIN", 4, False, False, s4
                    else:
                        _append_tier([("deepseek", 2), ("qwen3_8", 2), ("deepseek", 3), ("qwen3_8", 3)])
                        trs, _, res8, _ = _prefix_eval()
                        s8 = float(res8["winner_weight_sum"]) / (8.0 + shrink_m)
                        k_used = 8
                        final_conf = s8
                        if res8["majority_answer"] is not None and s8 >= tau:
                            exit_reason, accepted, correct = "T3_ACCEPT", True, bool(res8["majority_correct"])
                            final_answer = res8["majority_answer"]
                        else:
                            exit_reason, accepted, correct = "T3_ABSTAIN", False, False

            elif arm == "exact_stop":
                decided = False
                for t_idx, k_cp in enumerate((2, 4, 6, 8)):
                    si = t_idx
                    el = _append_tier([("deepseek", si), ("qwen3_8", si)])
                    if t_idx == 0:
                        t1_wall_s = el
                    trs, ws, res_c, _ = _prefix_eval()
                    if k_cp < 8:
                        masses = _collect_masses(trs, ws)
                        _, act = prefix_decisions_safe(masses, horizon - k_cp, cutoff)
                        if act == "reject":
                            exit_reason = f"EXACT_T{t_idx + 1}_REJECT"
                            k_used, accepted, correct = k_cp, False, False
                            final_conf = float(res_c["winner_weight_sum"]) / (float(horizon) + float(shrink_m))
                            decided = True
                            break
                        if act == "answer":
                            exit_reason = f"EXACT_T{t_idx + 1}_ANSWER"
                            k_used, accepted = k_cp, True
                            correct = bool(res_c["majority_answer"] is not None and res_c["majority_correct"])
                            final_answer = res_c["majority_answer"]
                            final_conf = float(res_c["winner_weight_sum"]) / (float(horizon) + float(shrink_m))
                            decided = True
                            break
                    else:
                        s8 = float(res_c["winner_weight_sum"]) / (float(horizon) + float(shrink_m))
                        k_used = 8
                        final_conf = s8
                        if res_c["majority_answer"] is not None and s8 >= tau:
                            exit_reason, accepted, correct = "EXACT_T4_ACCEPT", True, bool(res_c["majority_correct"])
                            final_answer = res_c["majority_answer"]
                        else:
                            exit_reason, accepted, correct = "EXACT_T4_ABSTAIN", False, False
                        decided = True
                assert decided
            else:
                raise ValueError(f"Unknown arm: {arm}")
        except Exception as exc:  # noqa: BLE001
            tp_end = time.perf_counter()
            print(f"    [ERROR b={block_idx} {arm} {prob.problem_id}] {exc!r}", flush=True)
            final_tok = sum(int(tr.get("total_tokens", 0)) for _, tr in all_pairs)
            return {
                "block_idx": block_idx,
                "concurrency": concurrency,
                "arm": arm,
                "problem_id": prob.problem_id,
                "question_group_id": prob.question_group_id,
                "source": prob.source,
                "tau": tau,
                "shrink_m": shrink_m,
                "exit_reason": f"ERROR:{type(exc).__name__}",
                "error": repr(exc),
                "k_used": len(all_pairs),
                "accepted": False,
                "correct": False,
                "raw_correct": False,
                "final_answer": None,
                "conf": 0.0,
                "total_tokens": final_tok,
                "retry_waste_tokens": agg_tel["retry_waste_tokens"],
                "billed_total_tokens": final_tok + agg_tel["retry_waste_tokens"],
                "api_calls": len(all_pairs),
                "total_attempts": agg_tel["total_attempts"],
                "failed_attempts": agg_tel["failed_attempts"],
                "timeout_count": agg_tel["timeout_count"],
                "drop_retries": agg_tel["drop_retries"],
                "wall_total_s": round(tp_end - tp0, 4),
                "t1_wall_s": t1_wall_s,
                "t_rel_start_s": t_rel_start,
                "t_rel_end_s": round(tp_end - t_start, 4),
                "prm_http_s": round(tier_prm_http, 4),
                "prm_gpu_ms_sum": round(sum(float(v.get("latency_ms") or 0.0) for v in all_scores.values()), 2),
                "slot_wait_sum_s": round(sum(waits), 4),
                "slot_svc_sum_s": round(sum(svcs), 4),
                **_provider_stats_from_pairs(all_pairs),
            }

        tp_end = time.perf_counter()
        final_tok = sum(int(tr.get("total_tokens", 0)) for _, tr in all_pairs)
        with dump_lock:
            for coh, tr in all_pairs:
                tr_copy = dict(tr)
                tr_copy["cohort"] = coh
                tr_copy["arm"] = arm
                tr_copy["block_idx"] = block_idx
                sk = f"{coh}|{prob.problem_id}|{int(tr['sample_idx'])}"
                tr_copy["ep1_prob"] = float(all_scores.get(sk, {}).get("ep1_prob", 0.0))
                tr_copy["skip_prm"] = bool(all_scores.get(sk, {}).get("skipped", False))
                traces_dump.append(tr_copy)

        return {
            "block_idx": block_idx,
            "concurrency": concurrency,
            "arm": arm,
            "problem_id": prob.problem_id,
            "question_group_id": prob.question_group_id,
            "source": prob.source,
            "tau": tau,
            "shrink_m": shrink_m,
            "exit_reason": exit_reason,
            "k_used": k_used,
            "accepted": accepted,
            "correct": correct,
            "raw_correct": raw_correct if arm == "fixed_k8" else correct,
            "final_answer": final_answer,
            "conf": round(float(final_conf), 6),
            "total_tokens": final_tok,
            "retry_waste_tokens": agg_tel["retry_waste_tokens"],
            "billed_total_tokens": final_tok + agg_tel["retry_waste_tokens"],
            "api_calls": len(all_pairs),
            "total_attempts": agg_tel["total_attempts"],
            "failed_attempts": agg_tel["failed_attempts"],
            "timeout_count": agg_tel["timeout_count"],
            "drop_retries": agg_tel["drop_retries"],
            "wall_total_s": round(tp_end - tp0, 4),
            "t1_wall_s": t1_wall_s,
            "t_rel_start_s": t_rel_start,
            "t_rel_end_s": round(tp_end - t_start, 4),
            "prm_http_s": round(tier_prm_http, 4),
            "prm_gpu_ms_sum": round(sum(float(v.get("latency_ms") or 0.0) for v in all_scores.values()), 2),
            "slot_wait_sum_s": round(sum(waits), 4),
            "slot_svc_sum_s": round(sum(svcs), 4),
            **_provider_stats_from_pairs(all_pairs),
        }

    with ThreadPoolExecutor(max_workers=problem_workers) as ex:
        futs = [ex.submit(_one_prob, p) for p in probs]
        for fut in as_completed(futs):
            row = fut.result()
            rows.append(row)
            print(
                f"  [B3v3 b={block_idx} C={concurrency} {arm} {len(rows)}/{len(probs)}] {row['problem_id']} "
                f"{row['exit_reason']} k={row['k_used']} tok={row['billed_total_tokens']} wall={row['wall_total_s']:.1f}s "
                f"fail={row['failed_attempts']} timeout={row['timeout_count']}",
                flush=True,
            )

    makespan_s = round(time.perf_counter() - t_start, 4)
    assert slots.max_in_flight <= concurrency, f"Slot leak: {slots.max_in_flight} > {concurrency}"
    pid_order = {p.problem_id: i for i, p in enumerate(probs)}
    rows.sort(key=lambda r: pid_order[r["problem_id"]])
    return {
        "block_idx": block_idx,
        "concurrency": concurrency,
        "problem_workers": problem_workers,
        "arm": arm,
        "rows": rows,
        "traces": traces_dump,
        "makespan_s": makespan_s,
        "max_in_flight_observed": slots.max_in_flight,
        "total_api_calls": slots.total_acquires,
        "slot_utilization": round(slots.total_service_s / max(1e-6, concurrency * makespan_s), 4),
    }


def _aggregate_arm_rows(arm: str, rows: list[dict[str, Any]], metas: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    n = len(rows)
    n_acc = sum(1 for r in rows if r["accepted"])
    n_corr = sum(1 for r in rows if r["accepted"] and r["correct"])
    n_err = n_acc - n_corr
    tot_tok = sum(int(r["total_tokens"]) for r in rows)
    waste_tok = sum(int(r.get("retry_waste_tokens", 0)) for r in rows)
    billed_tok = sum(int(r.get("billed_total_tokens", r["total_tokens"])) for r in rows)
    walls = np.asarray([float(r["wall_total_s"]) for r in rows], dtype=np.float64)
    t1_walls = np.asarray([float(r.get("t1_wall_s", 0.0)) for r in rows], dtype=np.float64)
    mk_sum = sum(float(m.get("makespan_s", 0.0)) for m in metas) if metas else float(np.sum(walls))
    svc_sum = sum(float(r.get("slot_svc_sum_s", 0.0)) for r in rows)
    cap_svc = sum(float(m.get("concurrency", 4)) * float(m.get("makespan_s", 0.0)) for m in metas) if metas else 1.0
    n_errors = sum(1 for r in rows if r.get("error") or str(r.get("exit_reason", "")).startswith("ERROR:"))
    return {
        "arm": arm,
        "n_problems": n,
        "n_accepted": n_acc,
        "n_correct": n_corr,
        "n_errors_on_accept": n_err,
        "correct_per_100": round(100.0 * n_corr / max(1, n), 2),
        "emp_coverage_pct": round(100.0 * n_acc / max(1, n), 2),
        "emp_risk_pct": round(100.0 * n_err / n_acc, 2) if n_acc > 0 else None,
        "total_tokens": int(tot_tok),
        "retry_waste_tokens": int(waste_tok),
        "billed_total_tokens": int(billed_tok),
        "mean_tokens": round(tot_tok / max(1, n), 1),
        "mean_billed_tokens": round(billed_tok / max(1, n), 1),
        "api_calls": sum(int(r["api_calls"]) for r in rows),
        "avg_k": round(sum(int(r["k_used"]) for r in rows) / max(1, n), 3),
        "total_attempts": sum(int(r.get("total_attempts", r["api_calls"])) for r in rows),
        "failed_attempts": sum(int(r.get("failed_attempts", 0)) for r in rows),
        "timeout_count": sum(int(r.get("timeout_count", 0)) for r in rows),
        "drop_retries": sum(int(r.get("drop_retries", 0)) for r in rows),
        "task_error_count": n_errors,
        "makespan_sum_s": round(mk_sum, 2),
        "throughput_prob_per_h": round(n * 3600.0 / max(1e-6, mk_sum), 2),
        "slot_utilization": round(svc_sum / max(1e-6, cap_svc), 4),
        "max_in_flight_observed": max((int(m.get("max_in_flight_observed", 0)) for m in metas), default=0),
        "prob_wall_mean_s": round(float(np.mean(walls)), 2),
        "prob_wall_p50_s": round(float(np.percentile(walls, 50)), 2),
        "prob_wall_p95_s": round(float(np.percentile(walls, 95)), 2),
        "t1_wall_mean_s": round(float(np.mean(t1_walls)), 2),
        "prm_http_sum_s": round(sum(float(r.get("prm_http_s", 0.0)) for r in rows), 3),
        "prm_gpu_sum_s": round(sum(float(r.get("prm_gpu_ms_sum", 0.0)) for r in rows) / 1000.0, 3),
        "deepseek_calls": sum(int(r.get("deepseek_calls", 0)) for r in rows),
        "deepseek_tokens": sum(int(r.get("deepseek_tokens", 0)) for r in rows),
        "qwen38_calls": sum(int(r.get("qwen38_calls", 0)) for r in rows),
        "qwen38_tokens": sum(int(r.get("qwen38_tokens", 0)) for r in rows),
        "exit_reasons": dict(collections.Counter(str(r["exit_reason"]) for r in rows)),
    }


def _summarize_and_save_report(
    out_dir: Path,
    *,
    blocks: list[dict[str, Any]],
    tau: float,
    shrink_m: float,
    health: dict[str, Any],
) -> dict[str, Any]:
    all_arm_rows: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    all_arm_metas: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_conc_rows: dict[int, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    by_conc_metas: dict[int, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    block_records: list[dict[str, Any]] = []

    for blk in blocks:
        b_idx = int(blk["block_idx"])
        conc = int(blk["concurrency"])
        blk_summary: dict[str, Any] = {
            "block_idx": b_idx,
            "concurrency": conc,
            "arm_order": blk["arm_order"],
            "arms": {},
        }
        for arm in blk["arm_order"]:
            r_path = out_dir / f"block_{b_idx}_c{conc}_{arm}_runs.jsonl"
            m_path = out_dir / f"block_{b_idx}_c{conc}_{arm}_meta.json"
            if not (r_path.is_file() and m_path.is_file()):
                continue
            rows = _load_jsonl(r_path)
            meta = json.loads(m_path.read_text(encoding="utf-8"))
            all_arm_rows[arm].extend(rows)
            all_arm_metas[arm].append(meta)
            by_conc_rows[conc][arm].extend(rows)
            by_conc_metas[conc][arm].append(meta)
            blk_summary["arms"][arm] = _aggregate_arm_rows(arm, rows, [meta])
        block_records.append(blk_summary)

    overall = {arm: _aggregate_arm_rows(arm, all_arm_rows[arm], all_arm_metas[arm]) for arm in ("exact_stop", "full_pact", "fixed_k8") if all_arm_rows[arm]}
    by_conc = {
        str(c): {arm: _aggregate_arm_rows(arm, by_conc_rows[c][arm], by_conc_metas[c][arm]) for arm in ("exact_stop", "full_pact", "fixed_k8") if by_conc_rows[c][arm]}
        for c in sorted(by_conc_rows)
    }

    fk8 = overall.get("fixed_k8", {})
    if fk8:
        base_tok = max(1, int(fk8["billed_total_tokens"]))
        base_calls = max(1, int(fk8["api_calls"]))
        base_mk = max(1e-6, float(fk8["makespan_sum_s"]))
        for arm, stats in overall.items():
            stats["billed_token_saving_vs_k8_pct"] = round(100.0 * (1.0 - float(stats["billed_total_tokens"]) / base_tok), 2)
            stats["api_call_saving_vs_k8_pct"] = round(100.0 * (1.0 - float(stats["api_calls"]) / base_calls), 2)
            stats["makespan_saving_vs_k8_pct"] = round(100.0 * (1.0 - float(stats["makespan_sum_s"]) / base_mk), 2)
            if fk8.get("throughput_prob_per_h"):
                stats["throughput_gain_vs_k8_pct"] = round(100.0 * (float(stats["throughput_prob_per_h"]) / float(fk8["throughput_prob_per_h"]) - 1.0), 2)

    lock_sha = hashlib.sha256(WP16_LOCK_PATH.read_bytes()).hexdigest()[:12] if WP16_LOCK_PATH.is_file() else "none"
    report = {
        "experiment": "PACT_B3_v3_DoubleLatinSquare_Live_Concurrency",
        "wp16_lock_sha256_prefix": lock_sha,
        "tau": tau,
        "shrink_m": shrink_m,
        "prm_health": health,
        "n_blocks_scheduled": len(blocks),
        "n_blocks_completed": sum(1 for b in block_records if len(b["arms"]) == 3),
        "overall_arms": overall,
        "by_concurrency": by_conc,
        "blocks": block_records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pact_b3_v3_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# PACT B3 v3 双拉丁方全随机实时在线并发基准报告",
        "",
        f"- **预锁定参数**：`wp16_lock={lock_sha}`, `tau={tau}`, `shrink_m={shrink_m}`, 数据集=`B1_New140` 独立抽样（与 B3 v2 零重叠）",
        f"- **实验设计**：`{report['n_blocks_completed']}/{report['n_blocks_scheduled']}` 个分层块（每块按难度等分），跨 `C∈{{4,8}}` 并发槽配对双 `3×3` 拉丁方阵随机执行",
        f"- **远程 PRM 服务**：`{health.get('gpu', 'unknown')}` (`lora_sha256={str(health.get('lora_sha256', ''))[:12]}...`)",
        "",
        "## 1. 总计三臂并发对比（含失败/重试浪费计费与实际吞吐）",
        "",
        "| 策略臂 | 题数 | `Makespan` 合计 ↓ | 吞吐 (题/h) ↑ | 槽利用 | 成功请求 (`Avg K`) | 计费总 Token (`含重试废料`) ↓ | 净节省 vs `K8` | 单题墙钟 `mean / p50 / p95` | 覆盖 / 选择风险 / C100 | 失败 / 超时 / PRM GPU |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_key, label in (("exact_stop", "**`Exact-Stop (2→4→6→8)`**"), ("full_pact", "**`Full-PACT (2→4→8)`**"), ("fixed_k8", "**`Fixed-K8 (Selective)`**")):
        st = overall.get(arm_key)
        if not st:
            continue
        rk = "NA" if st["emp_risk_pct"] is None else f"{st['emp_risk_pct']:.2f}%"
        sv = f"{st.get('billed_token_saving_vs_k8_pct', 0.0):+.2f}%"
        md.append(
            f"| {label} | {st['n_problems']} | {st['makespan_sum_s']:.1f}s | {st['throughput_prob_per_h']:.2f} | {st['slot_utilization']*100:.1f}% "
            f"| {st['api_calls']} (`{st['avg_k']:.2f}`) | {st['billed_total_tokens']:,} (`waste={st['retry_waste_tokens']:,}`) | **{sv}** "
            f"| {st['prob_wall_mean_s']:.1f}s / {st['prob_wall_p50_s']:.1f}s / {st['prob_wall_p95_s']:.1f}s "
            f"| {st['emp_coverage_pct']:.1f}% / {rk} / {st['correct_per_100']:.2f} "
            f"| {st['failed_attempts']} / {st['timeout_count']} / {st['prm_gpu_sum_s']:.2f}s |"
        )

    md.extend(["", "## 2. 分并发槽位（`C=4` vs `C=8`）表现", "", "| 并发 `C` | 策略臂 | Makespan ↓ | 吞吐 ↑ | 计费 Token (`Avg K`) | P50 / P95 | 覆盖 / C100 |", "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |"])
    for c_str, arms_blk in by_conc.items():
        for arm_key in ("exact_stop", "full_pact", "fixed_k8"):
            st = arms_blk.get(arm_key)
            if not st:
                continue
            md.append(
                f"| `{c_str}` | `{arm_key}` | {st['makespan_sum_s']:.1f}s | {st['throughput_prob_per_h']:.2f} | {st['billed_total_tokens']:,} (`{st['avg_k']:.2f}`) "
                f"| {st['prob_wall_p50_s']:.1f}s / {st['prob_wall_p95_s']:.1f}s | {st['emp_coverage_pct']:.1f}% / {st['correct_per_100']:.2f} |"
            )

    md.extend(["", "## 3. 退出分布与提供商分账", ""])
    for arm_key, st in overall.items():
        md.append(
            f"- **`{arm_key}`**：退出分布=`{st['exit_reasons']}`；"
            f"DeepSeek `{st['deepseek_calls']}` 次 (`{st['deepseek_tokens']:,}` tok)，Qwen3.8 `{st['qwen38_calls']}` 次 (`{st['qwen38_tokens']:,}` tok)；"
            f"`task_errors={st['task_error_count']}`, `drop_retries={st['drop_retries']}`"
        )
    (out_dir / "PACT_B3_V3_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def _run_dry_run_mock(tmp_dir: Path | None = None) -> dict[str, Any]:
    """Run local end-to-end 12-problem (2 blocks x 6 problems, C=2/4) verification with mock SSE & /score."""
    import tempfile

    from scripts.colab_l4_prm_service import _make_handler, _ThreadingHTTPServer

    probs = _load_b3v3_problems(n_problems=12, block_size=6, seed=42)
    pid_to_idx = {p.problem_id: i for i, p in enumerate(probs)}
    blocks = build_latin_square_block_schedule(
        [p.problem_id for p in probs], ("exact_stop", "full_pact", "fixed_k8"), block_size=6, concurrency_slots=(2, 4), seed=42
    )
    prob_map = {p.problem_id: p for p in probs}

    class _MockRetryClient:
        def __init__(self, cohort: str) -> None:
            self.cohort = cohort
            self._seen: dict[str, int] = {}
            self._lock = threading.Lock()

        def complete_messages(self, messages: list[dict[str, str]], *, role: str, **kwargs: Any) -> tuple[str, str, CallRecord]:
            time.sleep(0.01)
            txt_p = messages[0]["content"]
            pid_idx = next(i for i, pr in enumerate(probs) if pr.problem in txt_p)
            ref = probs[pid_idx].reference_answer
            s_idx = int(role.split("_s")[-1])
            call_k = f"{self.cohort}|{pid_idx}|{s_idx}|{role}"
            # Inject 1 deterministic retry waste drop on problem 0 sample 0 (Exact-Stop mock verification)
            if pid_idx == 0 and s_idx == 0 and self.cohort == "deepseek":
                with self._lock:
                    cnt = self._seen.get(call_k, 0)
                    self._seen[call_k] = cnt + 1
                if cnt == 0:
                    return "", "", CallRecord(
                        role=role, model=COHORT_TO_MODEL[self.cohort], key_env="MOCK", ok=False,
                        prompt_tokens=50, output_tokens=70, reasoning_tokens=20, total_tokens=120,
                        finish_reason="unknown", latency_s=0.01, error="mock_drop",
                    )

            case = pid_idx % 4
            if case == 0:
                ans, tag = ref, "HIGH"
            elif case == 1:
                ans, tag = f"wrong_{self.cohort}_{s_idx}", "LOW"
            elif case == 2:
                ans, tag = (ref if s_idx < 3 else "999"), ("HIGH" if s_idx < 3 else "LOW")
            else:
                ans, tag = (ref if s_idx >= 1 else "888"), ("MED" if s_idx < 2 else "HIGH")
            return f"[{tag}] Reasoning.\n\nFinal answer: \\boxed{{{ans}}}", "r", CallRecord(
                role=role, model=COHORT_TO_MODEL[self.cohort], key_env="MOCK", ok=True,
                prompt_tokens=100, output_tokens=300, reasoning_tokens=150, total_tokens=400,
                finish_reason="stop", latency_s=0.01,
            )

    def _mock_score(problem: str, steps: list[str], trace_key: str, skip_prm: bool) -> dict[str, Any]:
        joined = "\n".join(steps)
        p = 0.96 if "[HIGH]" in joined else (0.72 if "[MED]" in joined else 0.12)
        return {"trace_key": trace_key, "ep1_prob": p, "ep1_margin": 2.0, "prm_last": p, "n_steps": len(steps), "n_tokens": 100, "skipped": False, "latency_ms": 0.5}

    handler = _make_handler(health_fn=lambda: {"ok": True, "gpu": "MOCK_L4"}, score_fn=_mock_score, auth_token="mocktok")
    srv = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    ctx_dir = tempfile.TemporaryDirectory() if tmp_dir is None else None
    run_out = tmp_dir if tmp_dir is not None else Path(ctx_dir.name)  # type: ignore[union-attr]
    try:
        prm_client = _SafeHttpPrmClient(f"http://127.0.0.1:{port}", auth_token="mocktok")
        clients = {"deepseek": _MockRetryClient("deepseek"), "qwen3_8": _MockRetryClient("qwen3_8")}
        for blk in blocks:
            b_idx, conc, b_probs = int(blk["block_idx"]), int(blk["concurrency"]), [prob_map[pid] for pid in blk["problem_ids"]]
            for arm in blk["arm_order"]:
                res = _run_arm_on_block(
                    arm, b_probs, clients, prm_client,
                    block_idx=b_idx, tau=0.6368, shrink_m=1.0, concurrency=conc, problem_workers=conc * 2,
                )
                assert res["max_in_flight_observed"] <= conc
                (run_out / f"block_{b_idx}_c{conc}_{arm}_runs.jsonl").write_text("\n".join(json.dumps(r) for r in res["rows"]) + "\n", encoding="utf-8")
                (run_out / f"block_{b_idx}_c{conc}_{arm}_traces.jsonl").write_text("\n".join(json.dumps(t) for t in res["traces"]) + "\n", encoding="utf-8")
                (run_out / f"block_{b_idx}_c{conc}_{arm}_meta.json").write_text(json.dumps({"concurrency": conc, "makespan_s": res["makespan_s"], "max_in_flight_observed": res["max_in_flight_observed"]}), encoding="utf-8")

        rep = _summarize_and_save_report(run_out, blocks=blocks, tau=0.6368, shrink_m=1.0, health={"gpu": "MOCK_L4", "lora_sha256": "mockdeadbeef"})
        ov = rep["overall_arms"]
        assert ov["exact_stop"]["n_problems"] == 12 and ov["full_pact"]["n_problems"] == 12 and ov["fixed_k8"]["n_problems"] == 12
        first_arm = blocks[0]["arm_order"][0]
        assert ov[first_arm]["retry_waste_tokens"] == 120 and ov[first_arm]["drop_retries"] == 1
        assert ov[first_arm]["billed_total_tokens"] == ov[first_arm]["total_tokens"] + 120

        # Parity check between Exact-Stop and Fixed-K8 on identical deterministic mock paths
        ex_rows = {r["problem_id"]: r for b in range(2) for r in _load_jsonl(run_out / f"block_{b}_c{2 if b==0 else 4}_exact_stop_runs.jsonl")}
        k8_rows = {r["problem_id"]: r for b in range(2) for r in _load_jsonl(run_out / f"block_{b}_c{2 if b==0 else 4}_fixed_k8_runs.jsonl")}
        for pid in pid_to_idx:
            assert bool(ex_rows[pid]["accepted"]) == bool(k8_rows[pid]["accepted"])
            assert bool(ex_rows[pid]["correct"]) == bool(k8_rows[pid]["correct"])
            assert ex_rows[pid]["final_answer"] == k8_rows[pid]["final_answer"]

        # Verify evaluate_5arm_paths exact consistency against K=8 mock traces
        k8_traces = [t for b in range(2) for t in _load_jsonl(run_out / f"block_{b}_c{2 if b==0 else 4}_fixed_k8_traces.jsonl")]
        by_pid_tr: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for tr in k8_traces:
            by_pid_tr[tr["problem_id"]].append(tr)
        ordered_paths = []
        for p in probs:
            ds_t = sorted([x for x in by_pid_tr[p.problem_id] if x["cohort"] == "deepseek"], key=lambda x: x["sample_idx"])
            qw_t = sorted([x for x in by_pid_tr[p.problem_id] if x["cohort"] == "qwen3_8"], key=lambda x: x["sample_idx"])
            ordered_paths.append([x for pair in zip(ds_t, qw_t, strict=True) for x in pair])
        ev5 = evaluate_5arm_paths(ordered_paths, lambda t: float(t["ep1_prob"]), (2, 4, 6, 8), np.asarray([0.6368]), m=1.0, assert_exact=True)
        for i, p in enumerate(probs):
            assert bool(ev5["exact_acc"][0, i]) == bool(ex_rows[p.problem_id]["accepted"])
            assert bool(ev5["exact_corr"][0, i]) == bool(ex_rows[p.problem_id]["correct"])

        print(
            f"[B3v3] --dry-run-mock PASSED (12 problems, exact parity 0/12 mismatches, "
            f"exact_k={ov['exact_stop']['avg_k']}, pact_k={ov['full_pact']['avg_k']}, k8_k={ov['fixed_k8']['avg_k']}, "
            f"waste_tok={ov['exact_stop']['retry_waste_tokens']})",
            flush=True,
        )
        return rep
    finally:
        srv.shutdown()
        srv.server_close()
        if ctx_dir is not None:
            ctx_dir.cleanup()


def _run_smoke_live(prm_url: str, auth_token: str) -> None:
    """Send 1 DeepSeek + 1 Qwen3.8 + 1 remote PRM /score call on problems[0] to confirm end-to-end live readiness."""
    refreshed = _configure_live_providers()
    probs = _load_b3v3_problems(n_problems=6, block_size=6, seed=42)
    prob = probs[0]
    prm_client = _SafeHttpPrmClient(prm_url, auth_token=auth_token)
    health = prm_client.check_health()
    print(f"[B3v3-smoke] keys={refreshed} prm_health={json.dumps(health)}", flush=True)
    clients = {"deepseek": _TelemetrySSEClient(model=MODEL_DS), "qwen3_8": _TelemetrySSEClient(model=MODEL_Q38)}
    res = _run_arm_on_block(
        "full_pact", [prob], clients, prm_client,
        block_idx=99, tau=0.6368, shrink_m=1.0, concurrency=2, problem_workers=1,
    )
    row = res["rows"][0]
    assert not row.get("error"), f"Smoke live failed with error: {row}"
    print(f"[B3v3-smoke] PASSED: {json.dumps(row, ensure_ascii=False)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Randomized Double-Latin-Square B3 v3 Live Concurrency Runner.")
    parser.add_argument("--problems", type=Path, default=DEFAULT_NEW140_PROBLEMS)
    parser.add_argument("--answer-key", type=Path, default=DEFAULT_NEW140_KEY)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n-problems", type=int, default=36)
    parser.add_argument("--block-size", type=int, default=6)
    parser.add_argument("--arms", default="exact_stop,full_pact,fixed_k8")
    parser.add_argument("--slots", default="4,8")
    parser.add_argument("--tau", type=float, default=0.6368)
    parser.add_argument("--shrink-m", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prm-url", default="")
    parser.add_argument("--auth-token", default=os.environ.get("PRM_AUTH_TOKEN", ""))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true", help="Print schedule & token envelope without running calls.")
    parser.add_argument("--dry-run-mock", action="store_true", help="Run local loopback mock test.")
    parser.add_argument("--smoke-live", action="store_true", help="Run 1 live problem end-to-end verification.")
    args = parser.parse_args()

    if args.dry_run_mock:
        _run_dry_run_mock()
        return

    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    slots = tuple(int(s.strip()) for s in args.slots.split(",") if s.strip())
    probs = _load_b3v3_problems(args.problems, args.answer_key, n_problems=args.n_problems, block_size=args.block_size, seed=args.seed)
    blocks = build_latin_square_block_schedule(
        [p.problem_id for p in probs], arms=arms, block_size=args.block_size, concurrency_slots=slots, seed=args.seed
    )

    if args.dry_run:
        lock_sha = hashlib.sha256(WP16_LOCK_PATH.read_bytes()).hexdigest()[:12] if WP16_LOCK_PATH.is_file() else "none"
        print(
            json.dumps(
                {
                    "mode": "schedule_preview",
                    "wp16_lock_sha256_prefix": lock_sha,
                    "locked_tau": args.tau,
                    "n_problems": len(probs),
                    "n_blocks": len(blocks),
                    "slots": list(slots),
                    "budget_envelope": estimate_dry_run_budget(len(probs), arms),
                    "blocks_preview": blocks,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    if not args.prm_url:
        raise ValueError("Live execution requires --prm-url pointing to the active Colab L4 /score server.")

    if args.smoke_live:
        _run_smoke_live(args.prm_url, args.auth_token)
        return

    refreshed = _configure_live_providers()
    print(f"[B3v3-live] Configured live clients; refreshed HKCU keys={refreshed}", flush=True)
    prm_client = _SafeHttpPrmClient(args.prm_url, auth_token=args.auth_token)
    health = prm_client.check_health()
    print(f"[B3v3-live] Remote PRM health OK: {json.dumps(health)}", flush=True)
    clients = {"deepseek": _TelemetrySSEClient(model=MODEL_DS), "qwen3_8": _TelemetrySSEClient(model=MODEL_Q38)}

    prob_map = {p.problem_id: p for p in probs}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "b3v3_schedule.json").write_text(json.dumps(blocks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for blk in blocks:
        b_idx = int(blk["block_idx"])
        conc = int(blk["concurrency"])
        pw = int(blk["problem_workers"])
        b_probs = [prob_map[pid] for pid in blk["problem_ids"]]
        for arm in blk["arm_order"]:
            r_path = args.out_dir / f"block_{b_idx}_c{conc}_{arm}_runs.jsonl"
            t_path = args.out_dir / f"block_{b_idx}_c{conc}_{arm}_traces.jsonl"
            m_path = args.out_dir / f"block_{b_idx}_c{conc}_{arm}_meta.json"
            if args.resume and r_path.is_file() and m_path.is_file():
                print(f"[B3v3-live] Resume skip block={b_idx} C={conc} arm={arm} (already persisted).", flush=True)
                continue
            print(f"[B3v3-live] Starting block={b_idx} C={conc} pw={pw} arm={arm} (n={len(b_probs)})...", flush=True)
            res = _run_arm_on_block(
                arm, b_probs, clients, prm_client,
                block_idx=b_idx, tau=args.tau, shrink_m=args.shrink_m, concurrency=conc, problem_workers=pw,
            )
            r_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in res["rows"]) + "\n", encoding="utf-8")
            t_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in res["traces"]) + "\n", encoding="utf-8")
            m_path.write_text(
                json.dumps(
                    {
                        "block_idx": b_idx,
                        "concurrency": conc,
                        "problem_workers": pw,
                        "arm": arm,
                        "makespan_s": res["makespan_s"],
                        "max_in_flight_observed": res["max_in_flight_observed"],
                        "total_api_calls": res["total_api_calls"],
                        "slot_utilization": res["slot_utilization"],
                        "prm_health": health,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            _summarize_and_save_report(args.out_dir, blocks=blocks, tau=args.tau, shrink_m=args.shrink_m, health=health)

    rep = _summarize_and_save_report(args.out_dir, blocks=blocks, tau=args.tau, shrink_m=args.shrink_m, health=health)
    print(f"[B3v3-live] COMPLETE ({rep['n_blocks_completed']}/{rep['n_blocks_scheduled']} blocks) -> {args.out_dir / 'PACT_B3_V3_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
