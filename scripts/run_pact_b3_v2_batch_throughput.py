"""B3 v2 Live Online Concurrent Batch Throughput Benchmark (Shuffled Admission, 2*C Over-Admission, Fixed-K4 vs CertPACT vs Fixed-K8).

Outputs strictly to ``results/pact_b3_v2_batch_throughput/`` (preserves original ``results/pact_b3_batch_throughput/`` intact).
Key improvements over B3 v1:
  1) Shuffled problem admission (seed=42) instead of difficulty-sorted ordering so heavy 70_75 problems do not clump at batch tail.
  2) Problem-level over-admission (default problem_workers=16 for concurrency=8) while strictly enforcing max_in_flight <= concurrency.
  3) Both Fixed-K4 and Fixed-K8 live comparators alongside CertPACT_Tri248_m1.0, plus uniform 1200s SSE call timeout cap & bounded 0-inner-retry timeout handling.
  4) Sophnet qwen3.8-flash dual-key round-robin (SO_2, SO_3) + DeepSeek API_KEY_GUO.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

import ricl_experiment.care_study.client_pool as _client_pool_mod
from ricl_experiment.care_study.client_pool import CARE_MODELS, CareSSEClient
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.motivation_v4.client import CallRecord
from ricl_experiment.pact import compute_tpcs_support
from ricl_experiment.runtime.providers.chat_completions import (
    ProviderHTTPError,
    ProviderOutcomeUnknownError,
    ProviderProtocolError,
    ProviderTimeoutError,
)
from scripts.run_pact_b3_batch_throughput import (
    _SafeHttpPrmClient,
    _SlotController,
    _clip01,
    _run_slotted_certpact,
    _summarize_live_batch,
)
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

OUT_DIR = REPO_ROOT / "results" / "pact_b3_v2_batch_throughput"

# Enforce uniform 1200s call timeout & dual-key round-robin on Sophnet AFTER importing run_pact_b3_batch_throughput
CARE_MODELS["qwen3.8-flash"] = {
    "family": "Qwen3.8",
    "host": "api.sophnet.com",
    "api_model": "qwen3.8-flash",
    "key_order": ("SO_2", "SO_3"),
    "timeout": 1200.0,
    "socket_timeout": 120.0,
}
CARE_MODELS["deepseek-v4.1-flash-1017"]["timeout"] = 1200.0
CARE_MODELS["deepseek-v4.1-flash-1017"]["socket_timeout"] = 120.0


class _BoundedCareSSEClient(CareSSEClient):
    """CareSSEClient variant with 0 inner retries on ProviderTimeoutError and max_attempts=6 for transport/HTTP errors."""

    def complete_messages(
        self,
        messages: list[dict[str, str]],
        *,
        role: str,
        max_output_tokens: int = 32768,
        reasoning_effort: str = "high",
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> tuple[str, str, CallRecord]:
        last_err = ""
        rate_limit_hits = 0
        attempts = 0
        max_attempts = 6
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
                return reply.text, reasoning_text, rec
            except ProviderHTTPError as exc:
                dt = round(time.monotonic() - t0, 3)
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
                )
            except ProviderTimeoutError as exc:
                dt = round(time.monotonic() - t0, 3)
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
                )
            except (ProviderOutcomeUnknownError, ProviderProtocolError) as exc:
                dt = round(time.monotonic() - t0, 3)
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
        )


def _run_slotted_fixed_k(
    probs: list[CareProblem],
    clients: dict[str, Any],
    prm_client: _HttpPrmClient,
    *,
    k_fixed: int,
    concurrency: int,
    problem_workers: int,
    batch_t0: float | None = None,
) -> dict[str, Any]:
    """Run all ``probs`` with fixed heterogeneous ``K`` (4 or 8) in a ``concurrency``-slot pool."""
    assert k_fixed in (4, 8), f"Unsupported fixed k={k_fixed}"
    half_k = k_fixed // 2
    slots = _SlotController(concurrency)
    t_start = time.perf_counter() if batch_t0 is None else batch_t0
    rows: list[dict[str, Any]] = []
    traces_dump: list[dict[str, Any]] = []
    dump_lock = threading.Lock()
    jobs = [(coh, s_idx) for s_idx in range(half_k) for coh in ("deepseek", "qwen3_8")]

    def _one_prob(prob: CareProblem) -> dict[str, Any]:
        tp0 = time.perf_counter()
        t_rel_start = round(tp0 - t_start, 4)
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
            res, tpcs_k = compute_tpcs_support(trs, ws_vals, variant="full_tpcs")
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
                "exit_reason": f"FIXED_K{k_fixed}",
                "k_used": k_fixed,
                "has_answer": res["majority_answer"] is not None,
                "correct": bool(res["majority_answer"] is not None and res["majority_correct"]),
                f"tpcs{k_fixed}": round(float(tpcs_k), 6),
                "total_tokens": sum(int(tr["total_tokens"]) for tr in trs),
                "api_calls": k_fixed,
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
            print(f"    [ERROR-FK{k_fixed} {prob.problem_id}] {exc!r}", flush=True)
            return {
                "problem_id": prob.problem_id,
                "question_group_id": prob.question_group_id,
                "source": prob.source,
                "exit_reason": f"ERROR:{type(exc).__name__}",
                "error": repr(exc),
                "k_used": len(items),
                "has_answer": False,
                "correct": False,
                f"tpcs{k_fixed}": 0.0,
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
                f"  [B3v2-FixedK{k_fixed} {len(rows)}/{len(probs)}] {row['problem_id']} "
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


def _summarize_arm(run_res: dict[str, Any], *, is_pact: bool) -> dict[str, Any]:
    s = _summarize_live_batch(run_res, is_pact=is_pact)
    rows = run_res["rows"]
    max_start = max((float(r["t_rel_start_s"]) for r in rows), default=0.0)
    s["tail_drain_s"] = round(max(0.0, float(run_res["makespan_s"]) - max_start), 2)
    return s


def _save_arm_meta(meta_path: Path, run_res: dict[str, Any], health: dict[str, Any]) -> None:
    """Persist per-arm run metadata and PRM health sidecar for crash-safe phase-by-phase summarization."""
    payload = {
        "makespan_s": run_res["makespan_s"],
        "concurrency": run_res["concurrency"],
        "problem_workers": run_res["problem_workers"],
        "max_in_flight_observed": run_res["max_in_flight_observed"],
        "total_api_calls": run_res["total_api_calls"],
        "slot_utilization": run_res["slot_utilization"],
        "prm_health": health,
    }
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_arm_from_disk(
    path: Path, *, concurrency: int, problem_workers: int, is_pact: bool, meta_path: Path | None = None
) -> dict[str, Any]:
    rows = _load_jsonl(path)
    if meta_path is not None and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "rows": rows,
            "makespan_s": float(meta["makespan_s"]),
            "concurrency": int(meta["concurrency"]),
            "problem_workers": int(meta["problem_workers"]),
            "max_in_flight_observed": int(meta["max_in_flight_observed"]),
            "total_api_calls": int(meta["total_api_calls"]),
            "slot_utilization": float(meta["slot_utilization"]),
            "prm_health": meta.get("prm_health", {}),
        }
    makespan_s = max(float(r["t_rel_end_s"]) for r in rows)
    total_svc_s = sum(float(r["slot_svc_sum_s"]) for r in rows)
    total_api = sum(int(r.get("api_calls", 0)) for r in rows)
    return {
        "rows": rows,
        "makespan_s": round(makespan_s, 4),
        "concurrency": concurrency,
        "problem_workers": problem_workers,
        "max_in_flight_observed": concurrency,
        "total_api_calls": total_api,
        "slot_utilization": round(total_svc_s / max(1e-6, concurrency * makespan_s), 4),
    }


def _render_markdown(rep: dict[str, Any]) -> str:
    fk4 = rep.get("Fixed_K4")
    cp = rep.get("CertPACT_Tri248_m1.0")
    fk8 = rep.get("Fixed_K8")
    lines = [
        "# PACT B3 v2 真实在线并发队列批处理报告（乱序 + 2×C 过量入队 + 三臂对照）",
        "",
        f"- **调度参数**：`concurrency={rep['concurrency']}`, `problem_workers={rep['problem_workers']}`, `shuffle_seed={rep['shuffle_seed']}`, `tau={rep['tau']}`, `shrink_m={rep['shrink_m']}`, `api_timeout_s=1200`",
        f"- **问题规模**：`n={rep['n_problems']}` 题分层（`omni_50_55` ×10, `omni_60_65` ×10, `omni_70_75` ×10 乱序混排）",
        f"- **Colab PRM 服务**：`{rep.get('prm_health', {}).get('gpu', 'unknown')}` (`dtype={rep.get('prm_health', {}).get('dtype', 'unknown')}`, `lora_sha256={str(rep.get('prm_health', {}).get('lora_sha256', ''))[:12]}...`)",
        "",
        "| 队列方案 | Makespan ↓ | 尾排空 | 吞吐 (题/h) ↑ | 槽利用率 | API 调用 (`Avg K`) | 总 Token (`均/题`) ↓ | 单题墙钟 `mean / p50 / p95` | 覆盖 / 实测风险 | PRM HTTP / GPU | 错误数 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, blk in (("Online `Fixed-K4`", fk4), ("Online `CertPACT_Tri248_m1.0`", cp), ("Online `Fixed-K8`", fk8)):
        if not blk:
            continue
        lines.append(
            f"| **{label}** | {blk['makespan_s']:.1f}s | {blk['tail_drain_s']:.1f}s | {blk['throughput_prob_per_h']:.2f} | {blk['slot_utilization']*100:.1f}% "
            f"| {blk['total_api_calls']} (`{blk['avg_k']:.2f}`) | {blk['total_tokens']:,} (`{blk['avg_tok_per_prob']:,.0f}`) "
            f"| {blk['prob_wall_mean_s']:.1f}s / {blk['prob_wall_p50_s']:.1f}s / {blk['prob_wall_p95_s']:.1f}s "
            f"| {blk['emp_coverage']*100:.1f}% / {blk['emp_risk_given_accept']*100:.2f}% "
            f"| {blk['prm_http_sum_s']:.1f}s / {blk['prm_gpu_sum_s']:.2f}s | {blk['error_count']} |"
        )
    lines.append("")
    if fk4 and cp:
        lines.append(
            f"- **vs `Fixed-K4`**：Makespan `{cp['makespan_s']/max(1e-6, fk4['makespan_s']):.3f}×`，"
            f"选择风险 `{cp['emp_risk_given_accept']*100:.2f}% vs {fk4['emp_risk_given_accept']*100:.2f}%`（`{(cp['emp_risk_given_accept']-fk4['emp_risk_given_accept'])*100:+.2f}pp`），"
            f"单题中位延迟 `{cp['prob_wall_p50_s']:.1f}s vs {fk4['prob_wall_p50_s']:.1f}s`。"
        )
    if fk8 and cp:
        mk_sp = (fk8["makespan_s"] - cp["makespan_s"]) / max(1e-6, fk8["makespan_s"])
        tk_sv = (fk8["total_tokens"] - cp["total_tokens"]) / max(1, fk8["total_tokens"])
        lines.append(
            f"- **vs `Fixed-K8`**：Makespan 加速 **`{fk8['makespan_s']/max(1e-6, cp['makespan_s']):.2f}×`**（缩短 **`{mk_sp*100:.1f}%`**），"
            f"吞吐提升 **`{(cp['throughput_prob_per_h']/max(1e-6, fk8['throughput_prob_per_h'])-1)*100:+.1f}%`**，"
            f"总 Token 节省 **`{tk_sv*100:.1f}%`**，API 调用减少 **`{(fk8['total_api_calls']-cp['total_api_calls'])/max(1, fk8['total_api_calls'])*100:.1f}%`**，"
            f"选择风险 `{cp['emp_risk_given_accept']*100:.2f}% vs {fk8['emp_risk_given_accept']*100:.2f}%`。"
        )
    if cp:
        lines.append(f"- **`CertPACT` 退出分布**：`{cp['exit_reasons']}`")
    lines.append("")
    return "\n".join(lines)


def _run_dry_run_mock() -> None:
    from ricl_experiment.motivation_v4.client import CallRecord
    from scripts.colab_l4_prm_service import _ThreadingHTTPServer, _make_handler

    probs = _load_problems(stratified_limit=12)
    random.Random(42).shuffle(probs)

    class _MockClient:
        def __init__(self, cohort: str) -> None:
            self.cohort = cohort

        def complete_messages(self, messages: list[dict[str, str]], *, role: str, **kwargs: Any) -> tuple[str, str, CallRecord]:
            time.sleep(0.02)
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
            return f"[{tag}] Reasoning.\n\nFinal answer: \\boxed{{{ans}}}", "r", CallRecord(
                role=role, model=COHORT_TO_MODEL[self.cohort], key_env="MOCK", ok=True, prompt_tokens=100, output_tokens=300, reasoning_tokens=150, total_tokens=400, finish_reason="stop", latency_s=0.02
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
        prm_client = _SafeHttpPrmClient(f"http://127.0.0.1:{port}", auth_token="mocktok")
        clients = {"deepseek": _MockClient("deepseek"), "qwen3_8": _MockClient("qwen3_8")}
        fk4 = _run_slotted_fixed_k(probs, clients, prm_client, k_fixed=4, concurrency=4, problem_workers=8)
        cp = _run_slotted_certpact(probs, clients, prm_client, tau=0.6368, shrink_m=1.0, concurrency=4, problem_workers=8)
        fk8 = _run_slotted_fixed_k(probs, clients, prm_client, k_fixed=8, concurrency=4, problem_workers=8)
        assert len(fk4["rows"]) == 12 and len(cp["rows"]) == 12 and len(fk8["rows"]) == 12
        assert max(fk4["max_in_flight_observed"], cp["max_in_flight_observed"], fk8["max_in_flight_observed"]) <= 4
        reasons = {r["exit_reason"] for r in cp["rows"]}
        assert reasons == {"T1_ACCEPT", "T2_PRUNE_ABSTAIN", "T2_ACCEPT", "T3_ACCEPT"}, f"Unexpected reasons: {reasons}"
        s_fk4, s_cp, s_fk8 = _summarize_arm(fk4, is_pact=False), _summarize_arm(cp, is_pact=True), _summarize_arm(fk8, is_pact=False)
        assert s_fk4["error_count"] == 0 and s_cp["error_count"] == 0 and s_fk8["error_count"] == 0

        # Regression test: ProviderTimeoutError triggers 0 inner retries in _BoundedCareSSEClient
        orig_sse = _client_pool_mod._post_tokenrhythm_messages_sse
        calls = {"n": 0}
        os.environ["_B3V2_MOCK_KEY"] = "mock-key"

        def _timeout_sse(**kwargs: Any) -> Any:
            calls["n"] += 1
            raise ProviderTimeoutError("simulated timeout")

        try:
            _client_pool_mod._post_tokenrhythm_messages_sse = _timeout_sse
            bounded = _BoundedCareSSEClient(
                model=MODEL_Q38, key_names=("_B3V2_MOCK_KEY",), timeout=1.0, socket_timeout_cap=1.0
            )
            txt, rtxt, rec = bounded.complete_messages([{"role": "user", "content": "x"}], role="mock_timeout")
            assert txt == "" and rtxt == "", f"Unexpected text/rtxt: {txt!r}, {rtxt!r}"
            assert calls["n"] == 1, f"Expected exactly 1 attempt on timeout, got {calls['n']}"
            assert (not rec.ok) and rec.finish_reason == "error" and str(rec.error).startswith("ProviderTimeoutError:")
        finally:
            _client_pool_mod._post_tokenrhythm_messages_sse = orig_sse
            os.environ.pop("_B3V2_MOCK_KEY", None)

        print(
            f"[B3v2] --dry-run-mock PASSED: fk4_mk={fk4['makespan_s']}s cp_mk={cp['makespan_s']}s "
            f"fk8_mk={fk8['makespan_s']}s reasons={sorted(reasons)} bounded_timeout_calls={calls['n']}",
            flush=True,
        )
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B3 v2 Shuffled Over-Admitted Live Batch Throughput Benchmark.")
    parser.add_argument("--phase", choices=("all", "fixedk4", "certpact", "fixedk8", "summarize"), default="all")
    parser.add_argument("--prm-url", default="https://tuition-assume-thats-yarn.trycloudflare.com")
    parser.add_argument("--auth-token", default=os.environ.get("PRM_AUTH_TOKEN", "pact_b3v2_20261211"))
    parser.add_argument("--tau", type=float, default=0.6368)
    parser.add_argument("--shrink-m", type=float, default=1.0)
    parser.add_argument("--stratified-limit", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--problem-workers", type=int, default=16)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--dry-run-mock", action="store_true")
    args = parser.parse_args()

    if args.dry_run_mock:
        _run_dry_run_mock()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    refreshed = _refresh_hkcu_keys(["SO_2", "SO_3", "API_KEY_GUO"])
    print(f"[B3v2] Refreshed HKCU keys: {refreshed}", flush=True)

    probs = _load_problems(stratified_limit=args.stratified_limit)
    random.Random(args.shuffle_seed).shuffle(probs)
    print(f"[B3v2] Loaded & shuffled {len(probs)} problems (seed={args.shuffle_seed}): first5={[p.problem_id for p in probs[:5]]}", flush=True)

    health: dict[str, Any] = {}
    if args.phase != "summarize":
        prm_client = _SafeHttpPrmClient(args.prm_url, auth_token=args.auth_token)
        health = prm_client.check_health()
        print(f"[B3v2] Colab PRM health OK: {json.dumps(health)}", flush=True)
        clients = {"deepseek": _BoundedCareSSEClient(model=MODEL_DS), "qwen3_8": _BoundedCareSSEClient(model=MODEL_Q38)}

    fk4_path = OUT_DIR / "b3v2_fixedk4_runs.jsonl"
    cp_path = OUT_DIR / "b3v2_certpact_runs.jsonl"
    fk8_path = OUT_DIR / "b3v2_fixedk8_runs.jsonl"
    fk4_meta_path = OUT_DIR / "b3v2_fixedk4_meta.json"
    cp_meta_path = OUT_DIR / "b3v2_certpact_meta.json"
    fk8_meta_path = OUT_DIR / "b3v2_fixedk8_meta.json"

    if args.phase in ("all", "fixedk4"):
        print(f"[B3v2] Arm 1/3: Live Fixed-K4 (n={len(probs)}, C={args.concurrency}, W={args.problem_workers})...", flush=True)
        fk4_res = _run_slotted_fixed_k(probs, clients, prm_client, k_fixed=4, concurrency=args.concurrency, problem_workers=args.problem_workers)
        fk4_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in fk4_res["rows"]) + "\n", encoding="utf-8")
        (OUT_DIR / "b3v2_fixedk4_traces.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in fk4_res["traces"]) + "\n", encoding="utf-8")
        _save_arm_meta(fk4_meta_path, fk4_res, health)
    elif fk4_path.exists():
        fk4_res = _load_arm_from_disk(
            fk4_path, concurrency=args.concurrency, problem_workers=args.problem_workers, is_pact=False, meta_path=fk4_meta_path
        )
    else:
        fk4_res = None

    if args.phase in ("all", "certpact"):
        print(f"[B3v2] Arm 2/3: Live CertPACT_Tri248_m1.0 (n={len(probs)}, C={args.concurrency}, W={args.problem_workers}, tau={args.tau})...", flush=True)
        cp_res = _run_slotted_certpact(probs, clients, prm_client, tau=args.tau, shrink_m=args.shrink_m, concurrency=args.concurrency, problem_workers=args.problem_workers)
        cp_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cp_res["rows"]) + "\n", encoding="utf-8")
        (OUT_DIR / "b3v2_certpact_traces.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in cp_res["traces"]) + "\n", encoding="utf-8")
        _save_arm_meta(cp_meta_path, cp_res, health)
    elif cp_path.exists():
        cp_res = _load_arm_from_disk(
            cp_path, concurrency=args.concurrency, problem_workers=args.problem_workers, is_pact=True, meta_path=cp_meta_path
        )
    else:
        cp_res = None

    if args.phase in ("all", "fixedk8"):
        print(f"[B3v2] Arm 3/3: Live Fixed-K8 (n={len(probs)}, C={args.concurrency}, W={args.problem_workers})...", flush=True)
        fk8_res = _run_slotted_fixed_k(probs, clients, prm_client, k_fixed=8, concurrency=args.concurrency, problem_workers=args.problem_workers)
        fk8_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in fk8_res["rows"]) + "\n", encoding="utf-8")
        (OUT_DIR / "b3v2_fixedk8_traces.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in fk8_res["traces"]) + "\n", encoding="utf-8")
        _save_arm_meta(fk8_meta_path, fk8_res, health)
    elif fk8_path.exists():
        fk8_res = _load_arm_from_disk(
            fk8_path, concurrency=args.concurrency, problem_workers=args.problem_workers, is_pact=False, meta_path=fk8_meta_path
        )
    else:
        fk8_res = None

    if not health:
        for res_blk in (cp_res, fk4_res, fk8_res):
            if isinstance(res_blk, dict) and isinstance(res_blk.get("prm_health"), dict) and res_blk["prm_health"]:
                health = res_blk["prm_health"]
                break

    rep = {
        "n_problems": len(probs),
        "concurrency": args.concurrency,
        "problem_workers": args.problem_workers,
        "shuffle_seed": args.shuffle_seed,
        "tau": args.tau,
        "shrink_m": args.shrink_m,
        "prm_health": health,
        "Fixed_K4": None if fk4_res is None else _summarize_arm(fk4_res, is_pact=False),
        "CertPACT_Tri248_m1.0": None if cp_res is None else _summarize_arm(cp_res, is_pact=True),
        "Fixed_K8": None if fk8_res is None else _summarize_arm(fk8_res, is_pact=False),
    }
    if args.phase in ("all", "summarize"):
        (OUT_DIR / "pact_b3_v2_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (OUT_DIR / "PACT_B3_V2_REPORT.md").write_text(_render_markdown(rep), encoding="utf-8")
        print(f"[B3v2] REPORT SAVED -> {OUT_DIR / 'PACT_B3_V2_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
