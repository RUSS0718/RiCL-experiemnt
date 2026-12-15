"""WP-18 Phase 2 Step 3: Live K8 Trace Collection & PRM Bundle Export for Pilot-300.

Stages:
  --stage preflight : 10 stratified problems (7 omni_short + 2 olympiadbench + 1 math500) x K2 = 20 traces
  --stage traces    : Full 300 problems x K8 = 2,400 traces (4 GLM-5.3-Flash + 4 MiniMax-M3.1-Flash)
  --stage bundle    : Export gzipped PRM bundle (pilot300_prm_inputs.json.gz) + pilot300_meta.jsonl

NO DeepSeek / Verifier V calls, NO threshold tuning, and strictly atomic checkpointing with
exact retry-waste token carry-forward across interrupted runs.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import datetime as dt
import gzip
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

from ricl_experiment.baselines.cisc import build_math_cot_prompt
from ricl_experiment.care_study.client_pool import CARE_MODELS
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.motivation_v4.client import CallRecord
from scripts.build_wp18_pilot300_dataset import PILOT300_DIR
from scripts.colab_l4_prm_service import clean_steps
from scripts.run_pact_b3_v3_randomized_live import _TelemetrySSEClient
from scripts.run_pact_p1_online_router import _build_trace_dict
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.wp17_common import (
    configure_wp17_providers,
    load_jsonl,
    probe_active_sophnet_keys,
    probe_active_tokenrhythm_keys,
    sha256_file,
    write_jsonl,
)

LOCK_PATH = PILOT300_DIR / "wp18_pilot300_protocol_lock.json"
TRACES_PATH = PILOT300_DIR / "traces_k8.jsonl"
STATUS_PATH = PILOT300_DIR / "collect_status.json"
PILOT_PREFLIGHT_PATH = PILOT300_DIR / "pilot_preflight.json"
PRM_DIR = PILOT300_DIR / "prm"


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write JSONL atomically via a temporary sibling file and os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _load_lock_and_problems() -> tuple[dict[str, Any], list[CareProblem], list[dict[str, Any]]]:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing Pilot-300 protocol lock: {LOCK_PATH}")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    probs_path = Path(lock["dataset"]["problems_path"])
    keys_path = Path(lock["dataset"]["answer_key_path"])
    assert sha256_file(probs_path) == lock["dataset"]["problems_sha256"], "Pilot-300 problems SHA-256 mismatch!"
    assert sha256_file(keys_path) == lock["dataset"]["answer_key_sha256"], "Pilot-300 answer_key SHA-256 mismatch!"

    raw_probs = load_jsonl(probs_path)
    kmap = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(keys_path)}
    probs: list[CareProblem] = []
    for r in raw_probs:
        pid = str(r["problem_id"])
        probs.append(
            CareProblem(
                problem_id=pid,
                question_group_id=str(r["question_group_id"]),
                source=str(r.get("source_pool") or r["source"]),
                difficulty_tag=str(r.get("difficulty_tag") or r.get("stratum") or "pilot300"),
                split=str(r.get("split") or "wp18_pilot300"),
                problem=str(r["problem"]),
                reference_answer=kmap[pid],
            )
        )
    return lock, probs, raw_probs


def _setup_clients() -> dict[str, _TelemetrySSEClient]:
    so_probe = probe_active_sophnet_keys()
    tr_probe = probe_active_tokenrhythm_keys(("JIYUAN_1", "JIYUAN_2"))
    print(f"[wp18-p300] Sophnet active keys: count={len(so_probe['active'])}", flush=True)
    print(f"[wp18-p300] TokenRhythm active keys: count={len(tr_probe['active'])}", flush=True)

    so_keys = tuple(so_probe["active"]) if so_probe["active"] else None
    tr_keys = tuple(tr_probe["active"]) if tr_probe["active"] else None
    if not so_keys and not tr_keys:
        raise RuntimeError("No active Sophnet or TokenRhythm API keys available.")

    configure_wp17_providers(
        timeout_s=720.0,
        socket_timeout_s=240.0,
        so_keys_override=so_keys,
        tr_keys_override=tr_keys,
    )
    if tr_keys:
        CARE_MODELS["minimax-m3.1-tokenrhythm"] = {
            "family": "MiniMax-M3.1-TokenRhythm",
            "host": "tokenrhythm.studio",
            "api_model": "minimax-m3.1-flash",
            "key_order": tr_keys,
            "timeout": 720.0,
            "socket_timeout": 240.0,
        }

    clients: dict[str, _TelemetrySSEClient] = {}
    if so_keys:
        clients["glm_soph"] = _TelemetrySSEClient(model="glm-5.3-flash")
        clients["mm_soph"] = _TelemetrySSEClient(model="MiniMax-M3.1-Flash")
    if tr_keys:
        clients["glm_tr"] = _TelemetrySSEClient(model="glm-5.3-tokenrhythm")
        clients["mm_tr"] = _TelemetrySSEClient(model="minimax-m3.1-tokenrhythm")
    return clients


def _is_billed_trace_complete(tr: dict[str, Any]) -> bool:
    """Require ok=True and positive token billing; length-truncated billed traces are complete."""
    if not tr.get("ok"):
        return False
    tot = int(tr.get("total_tokens") or 0)
    out = int(tr.get("output_tokens") or 0)
    if tot <= 0 or out <= 0:
        return False
    if is_truncated_trace(tr):
        return True
    return bool(str(tr.get("response_text") or "").strip())


def extract_prior_retry_telemetry(existing_row: dict[str, Any] | None) -> dict[str, int]:
    """Extract cumulative billed tokens & attempt counts from an incomplete trace for resume carry-forward."""
    if not existing_row:
        return {
            "waste_in": 0,
            "waste_out": 0,
            "waste_tot": 0,
            "total_attempts": 0,
            "failed_attempts": 0,
            "drop_retries": 0,
        }
    tel = existing_row.get("telemetry") or {}
    return {
        "waste_in": max(0, int(existing_row.get("prompt_tokens") or 0) + int(tel.get("retry_waste_prompt_tokens") or 0)),
        "waste_out": max(0, int(existing_row.get("output_tokens") or 0) + int(tel.get("retry_waste_output_tokens") or 0)),
        "waste_tot": max(0, int(existing_row.get("total_tokens") or 0) + int(tel.get("retry_waste_total_tokens") or 0)),
        "total_attempts": max(0, int(tel.get("total_attempts") or 1)),
        "failed_attempts": max(0, int(tel.get("failed_attempts") or (0 if existing_row.get("ok") else 1))),
        "drop_retries": max(0, int(tel.get("drop_retries") or 0)),
    }


def compute_trace_api_usd(rec: dict[str, Any], cost_table: dict[str, Any]) -> float:
    """Compute API generation USD (including carried-forward retry-waste tokens)."""
    model_key = str(rec.get("model") or "")
    if not model_key:
        model_key = "GLM-5.3-Flash" if rec.get("side") == "glm53" else "MiniMax-M3.1-Flash"
    rates = cost_table["models_per_1m_tokens"][model_key]
    tel = rec.get("telemetry") or {}
    in_tok = int(rec.get("prompt_tokens") or 0) + int(tel.get("retry_waste_prompt_tokens") or 0)
    out_tok = int(rec.get("output_tokens") or 0) + int(tel.get("retry_waste_output_tokens") or 0)
    return (in_tok * float(rates["input"]) + out_tok * float(rates["output"])) / 1_000_000.0


def _generate_one_main_trace(
    prob: CareProblem,
    side: str,
    sample_idx: int,
    clients: dict[str, _TelemetrySSEClient],
    *,
    max_tokens: int,
    max_reasoning_chars: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str,
    prior: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Generate one main math trace with Sophnet primary and TokenRhythm fallback + retry-waste carry-forward."""
    route_order = [ck for ck in (("glm_soph", "glm_tr") if side == "glm53" else ("mm_soph", "mm_tr")) if ck in clients]
    canonical_model = "GLM-5.3-Flash" if side == "glm53" else "MiniMax-M3.1-Flash"
    prompt = build_math_cot_prompt(prob.problem)

    p_tel = prior or {}
    waste_in = int(p_tel.get("waste_in", 0))
    waste_out = int(p_tel.get("waste_out", 0))
    waste_tot = int(p_tel.get("waste_tot", 0))
    total_attempts = int(p_tel.get("total_attempts", 0))
    failed_attempts = int(p_tel.get("failed_attempts", 0))
    drop_retries = int(p_tel.get("drop_retries", 0)) + (1 if p_tel.get("total_attempts", 0) > 0 else 0)

    plan = [route_order[0], route_order[0], route_order[-1]] if len(route_order) > 1 else [route_order[0]] * 3
    prev_incomplete: dict[str, Any] | None = None

    for attempt_idx, ck in enumerate(plan):
        if prev_incomplete is not None:
            waste_in += int(prev_incomplete.get("prompt_tokens") or 0)
            waste_out += int(prev_incomplete.get("output_tokens") or 0)
            waste_tot += int(prev_incomplete.get("total_tokens") or 0)
            drop_retries += 1

        cli = clients[ck]
        try:
            text, r_text, rec, meta = cli.complete_messages_tracked(
                [{"role": "user", "content": prompt}],
                role=f"wp18_p300_{side}_s{sample_idx}",
                max_output_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                temperature=temperature,
                top_p=top_p,
                max_reasoning_chars=max_reasoning_chars,
            )
        except Exception as exc:  # noqa: BLE001
            rec = CallRecord(
                role=f"wp18_p300_{side}_s{sample_idx}",
                model=canonical_model,
                key_env="worker_exception",
                ok=False,
                prompt_tokens=0,
                output_tokens=0,
                reasoning_tokens=0,
                total_tokens=0,
                finish_reason="worker_exception",
                latency_s=0.0,
                error=f"{type(exc).__name__}:{exc}",
            )
            text, r_text, meta = "", "", {"attempts": 1, "failed_attempts": 1}

        total_attempts += int(meta.get("attempts", 1))
        failed_attempts += int(meta.get("failed_attempts", 0))
        tr = _build_trace_dict(prob, canonical_model, sample_idx, text, r_text, rec)
        tr["side"] = side
        tr["task_type"] = "math"
        tr["trace_key"] = f"{side}|{prob.problem_id}|{sample_idx}"
        tr["provider_host"] = cli.host
        tr["response_model"] = rec.model
        # Strip raw key env identifier detail beyond masked suffix or replace with host+key-index style if needed
        tr["telemetry"] = {
            "total_attempts": total_attempts,
            "failed_attempts": failed_attempts,
            "drop_retries": drop_retries,
            "retry_waste_prompt_tokens": waste_in,
            "retry_waste_output_tokens": waste_out,
            "retry_waste_total_tokens": waste_tot,
        }
        if _is_billed_trace_complete(tr):
            return tr
        prev_incomplete = tr

    assert prev_incomplete is not None
    return prev_incomplete


def _write_collect_status(
    tr_map: dict[str, dict[str, Any]],
    total_jobs: int,
    t0: float,
    stage_label: str,
    cost_table: dict[str, Any],
) -> dict[str, Any]:
    rows = list(tr_map.values())
    done = len(rows)
    ok_billed_total = sum(1 for r in rows if _is_billed_trace_complete(r))
    elapsed = max(0.1, time.perf_counter() - t0)
    rate = ok_billed_total / elapsed
    eta = (total_jobs - ok_billed_total) / rate if rate > 1e-6 else None

    host_counts = dict(collections.Counter(str(r.get("provider_host") or "unknown") for r in rows))
    est_api_usd = round(sum(compute_trace_api_usd(r, cost_table) for r in rows), 5)

    def _side_stat(sd: str) -> dict[str, Any]:
        sub = [r for r in rows if r.get("side") == sd]
        ok_n = sum(1 for r in sub if _is_billed_trace_complete(r))
        trunc_n = sum(1 for r in sub if is_truncated_trace(r))
        zu_n = sum(1 for r in sub if int(r.get("total_tokens") or 0) <= 0)
        corr_n = sum(1 for r in sub if r.get("correct"))
        toks = [int(r.get("output_tokens") or 0) for r in sub if _is_billed_trace_complete(r)]
        lats = [float(r.get("latency_s") or 0.0) for r in sub if _is_billed_trace_complete(r)]
        errs = collections.Counter(str(r.get("error") or r.get("finish_reason")) for r in sub if not _is_billed_trace_complete(r))
        return {
            "count": len(sub),
            "ok_billed": ok_n,
            "trunc": trunc_n,
            "zero_usage": zu_n,
            "raw_correct": corr_n,
            "mean_out_tok": round(sum(toks) / max(1, len(toks)), 1) if toks else 0.0,
            "mean_lat_s": round(sum(lats) / max(1, len(lats)), 1) if lats else 0.0,
            "host_counts": dict(collections.Counter(str(r.get("provider_host") or "unknown") for r in sub)),
            "incomplete_reasons": dict(errs.most_common(5)),
        }

    st = {
        "stage": stage_label,
        "utc_updated": dt.datetime.now(dt.UTC).isoformat(),
        "completed": done,
        "ok_billed": ok_billed_total,
        "total": total_jobs,
        "pct": round(100.0 * ok_billed_total / max(1, total_jobs), 2),
        "elapsed_s": round(elapsed, 1),
        "eta_s": round(eta, 1) if eta is not None else None,
        "est_api_usd": est_api_usd,
        "projected_full_2400_api_usd": round(est_api_usd * (total_jobs / max(1, ok_billed_total)), 3) if ok_billed_total > 0 else None,
        "host_counts": host_counts,
        "glm53": _side_stat("glm53"),
        "minimax31": _side_stat("minimax31"),
    }
    _write_json_atomic(STATUS_PATH, st)
    return st


def select_stratified_preflight_problems(probs: list[CareProblem]) -> list[CareProblem]:
    """Select 10 stratified problems (7 omni_short + 2 olympiadbench + 1 math500)."""
    target = {"omni_short": 7, "olympiadbench": 2, "math500": 1}
    chosen: list[CareProblem] = []
    counts: dict[str, int] = collections.Counter()
    for p in probs:
        src = str(p.source)
        if src in target and counts[src] < target[src]:
            chosen.append(p)
            counts[src] += 1
        if len(chosen) == 10:
            break
    assert dict(counts) == target and len(chosen) == 10, f"Preflight strata mismatch: {dict(counts)}"
    return chosen


def run_stage_preflight(workers: int = 16) -> dict[str, Any]:
    lock, probs, _raw = _load_lock_and_problems()
    samp = lock["generators"]["sampling"]
    cost_table = lock["cost_table_usd"]
    clients = _setup_clients()

    existing = load_jsonl(TRACES_PATH) if TRACES_PATH.is_file() else []
    tr_map: dict[str, dict[str, Any]] = {str(r["trace_key"]): r for r in existing}

    preflight_probs = select_stratified_preflight_problems(probs)
    pilot_jobs = [(p, sd, 0) for p in preflight_probs for sd in ("glm53", "minimax31")]
    t0 = time.perf_counter()
    lock_io = threading.Lock()
    pilot_rows: list[dict[str, Any]] = []

    pending = [j for j in pilot_jobs if not _is_billed_trace_complete(tr_map.get(f"{j[1]}|{j[0].problem_id}|{j[2]}", {}))]
    print(f"[wp18-p300-preflight] Pending {len(pending)}/{len(pilot_jobs)} (10 stratified probs x K2)...", flush=True)
    if pending:
        with ThreadPoolExecutor(max_workers=min(workers, len(pending))) as ex:
            futs = [
                ex.submit(
                    _generate_one_main_trace,
                    p,
                    sd,
                    si,
                    clients,
                    max_tokens=int(samp["max_output_tokens"]),
                    max_reasoning_chars=int(samp["max_reasoning_chars"]),
                    temperature=float(samp["temperature"]),
                    top_p=float(samp["top_p"]),
                    reasoning_effort=str(samp["reasoning_effort"]),
                    prior=extract_prior_retry_telemetry(tr_map.get(f"{sd}|{p.problem_id}|{si}")),
                )
                for p, sd, si in pending
            ]
            for fut in as_completed(futs):
                tr = fut.result()
                with lock_io:
                    tr_map[str(tr["trace_key"])] = tr
        write_jsonl_atomic(TRACES_PATH, [tr_map[k] for k in sorted(tr_map)])

    pilot_rows = [tr_map[f"{sd}|{p.problem_id}|{si}"] for p, sd, si in pilot_jobs]
    st = _write_collect_status(tr_map, len(probs) * 8, t0, "preflight_done", cost_table)

    ok_n = sum(1 for r in pilot_rows if _is_billed_trace_complete(r))
    trunc_n = sum(1 for r in pilot_rows if is_truncated_trace(r))
    zero_u = sum(1 for r in pilot_rows if int(r.get("total_tokens") or 0) <= 0)
    ok_rate = ok_n / max(1, len(pilot_rows))
    trunc_rate = trunc_n / max(1, len(pilot_rows))
    preflight_usd = round(sum(compute_trace_api_usd(r, cost_table) for r in pilot_rows), 5)
    proj_2400_usd = round(preflight_usd * (2400.0 / max(1, len(pilot_rows))), 3)

    reasons: list[str] = []
    if ok_rate < 0.85:
        reasons.append(f"low_ok_rate:{ok_rate:.3f}<0.85")
    if trunc_rate > 0.25:
        reasons.append(f"high_trunc_rate:{trunc_rate:.3f}>0.25")
    if zero_u > 0:
        reasons.append(f"zero_usage_count:{zero_u}>0")
    if proj_2400_usd > 15.0:
        reasons.append(f"projected_usd_gt_15:{proj_2400_usd}>15.0")

    gate = {
        "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "n_traces": len(pilot_rows),
        "ok_billed_n": ok_n,
        "ok_rate": round(ok_rate, 4),
        "trunc_n": trunc_n,
        "trunc_rate": round(trunc_rate, 4),
        "zero_usage_count": zero_u,
        "mean_out_tokens": round(sum(int(r.get("output_tokens") or 0) for r in pilot_rows if _is_billed_trace_complete(r)) / max(1, ok_n), 1),
        "preflight_api_usd": preflight_usd,
        "projected_full_2400_api_usd": proj_2400_usd,
        "host_counts": st["host_counts"],
    }
    _write_json_atomic(PILOT_PREFLIGHT_PATH, gate)
    print(f"[wp18-p300-preflight] Result: {json.dumps(gate)}", flush=True)
    if not gate["passed"]:
        raise RuntimeError(f"Pilot-300 Preflight FAILED: {gate}")
    return gate


def run_stage_traces(workers: int = 24) -> dict[str, Any]:
    lock, probs, _raw = _load_lock_and_problems()
    samp = lock["generators"]["sampling"]
    cost_table = lock["cost_table_usd"]

    if not PILOT_PREFLIGHT_PATH.is_file():
        run_stage_preflight(workers=min(workers, 16))
    else:
        gate = json.loads(PILOT_PREFLIGHT_PATH.read_text(encoding="utf-8"))
        if not gate.get("passed"):
            raise RuntimeError(f"Cannot proceed with failed preflight: {gate}")

    clients = _setup_clients()
    existing = load_jsonl(TRACES_PATH) if TRACES_PATH.is_file() else []
    tr_map: dict[str, dict[str, Any]] = {str(r["trace_key"]): r for r in existing}
    done_keys = {k for k, v in tr_map.items() if _is_billed_trace_complete(v)}

    all_jobs: list[tuple[CareProblem, str, int]] = []
    for prob in probs:
        for si in range(4):
            all_jobs.append((prob, "glm53", si))
            all_jobs.append((prob, "minimax31", si))

    pending = [j for j in all_jobs if f"{j[1]}|{j[0].problem_id}|{j[2]}" not in done_keys]
    rng = random.Random(20261215)
    rng.shuffle(pending)

    t0 = time.perf_counter()
    lock_io = threading.Lock()
    print(f"[wp18-p300-traces] Pending={len(pending)}/{len(all_jobs)} (done={len(done_keys)}, workers={workers})", flush=True)
    st = _write_collect_status(tr_map, len(all_jobs), t0, "running", cost_table)

    if pending:
        done_batch = 0
        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [
                    ex.submit(
                        _generate_one_main_trace,
                        p,
                        sd,
                        si,
                        clients,
                        max_tokens=int(samp["max_output_tokens"]),
                        max_reasoning_chars=int(samp["max_reasoning_chars"]),
                        temperature=float(samp["temperature"]),
                        top_p=float(samp["top_p"]),
                        reasoning_effort=str(samp["reasoning_effort"]),
                        prior=extract_prior_retry_telemetry(tr_map.get(f"{sd}|{p.problem_id}|{si}")),
                    )
                    for p, sd, si in pending
                ]
                for fut in as_completed(futs):
                    tr = fut.result()
                    with lock_io:
                        tr_map[str(tr["trace_key"])] = tr
                        done_batch += 1
                        if done_batch % 20 == 0 or done_batch == len(pending):
                            write_jsonl_atomic(TRACES_PATH, [tr_map[k] for k in sorted(tr_map)])
                            st = _write_collect_status(tr_map, len(all_jobs), t0, "running", cost_table)
                            print(
                                f"  [wp18-p300-traces] billed={st['ok_billed']}/{len(all_jobs)} "
                                f"({st['pct']}%, usd=${st['est_api_usd']:.3f}, {st['elapsed_s']:.1f}s)",
                                flush=True,
                            )
        finally:
            write_jsonl_atomic(TRACES_PATH, [tr_map[k] for k in sorted(tr_map)])

    final_label = "complete" if sum(1 for v in tr_map.values() if _is_billed_trace_complete(v)) == len(all_jobs) else "partial"
    st = _write_collect_status(tr_map, len(all_jobs), t0, final_label, cost_table)
    print(f"[wp18-p300-traces] {final_label.upper()}: billed={st['ok_billed']}/{len(all_jobs)}, usd=${st['est_api_usd']:.4f}", flush=True)
    return st


def run_stage_bundle() -> dict[str, Any]:
    _lock, probs, _raw = _load_lock_and_problems()
    PRM_DIR.mkdir(parents=True, exist_ok=True)
    traces = load_jsonl(TRACES_PATH)
    assert len(traces) == len(probs) * 8, f"Expected {len(probs) * 8} traces, got {len(traces)}"
    pmap = {p.problem_id: p.problem for p in probs}
    kmap = {p.problem_id: p.reference_answer for p in probs}

    items: list[list[Any]] = []
    meta_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tr in sorted(traces, key=lambda x: str(x["trace_key"])):
        tk = str(tr["trace_key"])
        if tk in seen:
            continue
        seen.add(tk)
        pid = str(tr["problem_id"])
        is_trunc = is_truncated_trace(tr)
        resp_txt = str(tr.get("response_text") or "")
        ans = tr.get("extracted_answer")
        steps = clean_steps(resp_txt) if (tr.get("ok") and not is_trunc and ans and resp_txt.strip()) else []
        skip_prm = not bool(steps)
        m_row = dict(tr)
        m_row["skip_prm"] = skip_prm
        m_row["is_length_truncated"] = is_trunc
        m_row["reference_answer"] = kmap.get(pid, "")
        meta_rows.append(m_row)
        if not skip_prm:
            items.append([tk, pid, steps])

    meta_path = PRM_DIR / "pilot300_meta.jsonl"
    gz_path = PRM_DIR / "pilot300_prm_inputs.json.gz"
    write_jsonl(meta_path, meta_rows)
    used_pids = {it[1] for it in items}
    bundle = {"p": {pid: pmap[pid] for pid in sorted(used_pids)}, "i": items}
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        json.dump(bundle, fh, ensure_ascii=False)
    summary = {
        "n_valid_for_prm": len(items),
        "n_total_traces": len(meta_rows),
        "n_skipped_prm": len(meta_rows) - len(items),
        "gz_bytes": gz_path.stat().st_size,
    }
    print(f"[wp18-p300-bundle] Exported {summary}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="WP-18 Phase 2 Pilot-300 live K8 collection pipeline.")
    parser.add_argument("--stage", choices=("preflight", "traces", "bundle"), required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    if args.stage == "preflight":
        run_stage_preflight(workers=min(args.workers, 16))
    elif args.stage == "traces":
        run_stage_traces(workers=args.workers)
    else:
        run_stage_bundle()


if __name__ == "__main__":
    main()
