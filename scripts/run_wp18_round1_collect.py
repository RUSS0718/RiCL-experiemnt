"""WP-18 Round 1 Live Collection Pipeline (Main K8 Traces, PRM Bundle, Verifier V, Blind Short Solve).

Stages:
  --stage traces : Pilot preflight (10 probs x K2) + 80 probs x K8 (GLM-5.3-Flash + MiniMax-M3.1-Flash)
  --stage bundle : Export gzipped PRM bundle for AutoDL BF16 p_zs + p_adapt scoring
  --stage verify : Randomized interleaved DeepSeek-V4.1-Flash (low) Verifier V, Blind_Short_Solve,
                   and Wrong-Candidate Control runs (strictly causal K4 prefix inputs only)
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
import hashlib
import json
import random
import re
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
from ricl_experiment.evaluation.answer import extract_final_answer
from ricl_experiment.motivation_v4.client import CallRecord
from ricl_experiment.motivation_v5.grading import is_answer_correct
from ricl_experiment.pact import ensure_canonical_answers
from scripts.build_wp18_round1_dataset import (
    BLIND_SHORT_SOLVE_PROMPT_TEMPLATE,
    ROUND1_DIR,
    VERIFIER_V_PROMPT_TEMPLATE,
)
from scripts.colab_l4_prm_service import clean_steps
from scripts.run_pact_b3_v3_randomized_live import _TelemetrySSEClient
from scripts.run_pact_p1_online_router import _build_trace_dict
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.wp17_common import (
    _probe_openai_keys,
    configure_wp17_providers,
    load_jsonl,
    probe_active_sophnet_keys,
    probe_active_tokenrhythm_keys,
    sha256_file,
    write_jsonl,
)
from scripts.wp18_core import clip01, evaluate_sfg_for_path

LOCK_PATH = ROUND1_DIR / "wp18_round1_protocol_lock.json"
TRACES_PATH = ROUND1_DIR / "traces_k8.jsonl"
STATUS_PATH = ROUND1_DIR / "collect_status.json"
PILOT_PATH = ROUND1_DIR / "pilot_preflight.json"
PRM_DIR = ROUND1_DIR / "prm"
VERIFY_PRIMARY_PATH = ROUND1_DIR / "verifier_v_runs.jsonl"
BLIND_SOLVE_PATH = ROUND1_DIR / "blind_short_solve_runs.jsonl"
WRONG_CTRL_PATH = ROUND1_DIR / "wrong_candidate_control_runs.jsonl"
VERIFY_STATUS_PATH = ROUND1_DIR / "verify_status.json"

_AIGCPRO_SEM = threading.Semaphore(3)


def parse_verifier_v_response(reply_text: str) -> dict[str, Any]:
    """Deterministically parse Verifier V output; default conservatively to REJECT on ambiguity."""
    txt = str(reply_text or "").strip()
    if not txt:
        return {"verdict": "REJECT", "confidence": 0.0, "parse_ok": False, "raw_match": None}

    pattern = re.compile(
        r"CONFIDENCE\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*[;,|\s]+VERDICT\s*[:=]\s*(CONFIRM|REJECT)\b",
        flags=re.IGNORECASE,
    )
    matches = list(pattern.finditer(txt))
    if matches:
        m = matches[-1]
        conf = float(m.group(1))
        if conf > 1.0:
            conf = conf / 100.0 if conf <= 100.0 else 1.0
        conf = max(0.0, min(1.0, conf))
        verdict = m.group(2).upper()
        return {"verdict": verdict, "confidence": round(conf, 4), "parse_ok": True, "raw_match": m.group(0)}

    # Secondary strict check: explicit VERDICT=CONFIRM/REJECT without confidence
    v_matches = list(re.finditer(r"\bVERDICT\s*[:=]\s*(CONFIRM|REJECT)\b", txt, flags=re.IGNORECASE))
    if v_matches:
        verdict = v_matches[-1].group(1).upper()
        c_matches = list(re.finditer(r"\bCONFIDENCE\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", txt, flags=re.IGNORECASE))
        conf = 0.5
        if c_matches:
            conf = float(c_matches[-1].group(1))
            if conf > 1.0:
                conf = conf / 100.0 if conf <= 100.0 else 1.0
            conf = max(0.0, min(1.0, conf))
        return {"verdict": verdict, "confidence": round(conf, 4), "parse_ok": True, "raw_match": v_matches[-1].group(0)}

    return {"verdict": "REJECT", "confidence": 0.0, "parse_ok": False, "raw_match": None}


def clip_draft_excerpt(text: str, *, max_chars: int = 6000) -> str:
    """Preserve head + tail of draft reasoning within max_chars."""
    s = str(text or "").strip()
    if len(s) <= max_chars:
        return s
    head = s[:2000].strip()
    tail = s[-(max_chars - 2000) :].strip()
    return f"{head}\n\n...[middle excerpt truncated]...\n\n{tail}"


def _load_lock_and_problems() -> tuple[dict[str, Any], list[CareProblem]]:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing Round 1 protocol lock: {LOCK_PATH}")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    probs_path = Path(lock["dataset"]["problems_path"])
    keys_path = Path(lock["dataset"]["answer_key_path"])
    assert sha256_file(probs_path) == lock["dataset"]["problems_sha256"], "Round 1 problems SHA-256 mismatch!"
    assert sha256_file(keys_path) == lock["dataset"]["answer_key_sha256"], "Round 1 answer key SHA-256 mismatch!"
    kmap = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(keys_path)}
    probs: list[CareProblem] = []
    for r in load_jsonl(probs_path):
        pid = str(r["problem_id"])
        probs.append(
            CareProblem(
                problem_id=pid,
                question_group_id=str(r["question_group_id"]),
                source=str(r["source"]),
                difficulty_tag=str(r.get("difficulty_tag") or "omni_math"),
                split=str(r.get("split") or "wp18_round1_dev80"),
                problem=str(r["problem"]),
                reference_answer=kmap[pid],
            )
        )
    return lock, probs


def _setup_clients(*, include_deepseek: bool = False) -> dict[str, _TelemetrySSEClient]:
    so_probe = probe_active_sophnet_keys()
    tr_probe = probe_active_tokenrhythm_keys(("JIYUAN_1", "JIYUAN_2"))
    aigc_probe = _probe_openai_keys("https://eo.aigcpro.org/v1/chat/completions", "deepseek-v4.1-flash", ("API_KEY_GUO",))
    print(f"[wp18-r1] Sophnet active ({len(so_probe['active'])}): {so_probe['active']}", flush=True)
    print(f"[wp18-r1] TokenRhythm active ({len(tr_probe['active'])}): {tr_probe['active']}", flush=True)
    print(f"[wp18-r1] AigcPro DS active ({len(aigc_probe['active'])}): {aigc_probe['active']}", flush=True)

    so_keys = tuple(so_probe["active"]) if so_probe["active"] else None
    tr_keys = tuple(tr_probe["active"]) if tr_probe["active"] else None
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
    if so_probe["active"]:
        clients["glm_soph"] = _TelemetrySSEClient(model="glm-5.3-flash")
        clients["mm_soph"] = _TelemetrySSEClient(model="MiniMax-M3.1-Flash")
        if include_deepseek:
            clients["ds_soph"] = _TelemetrySSEClient(model="DeepSeek-V4.1-Flash-1017")
    if tr_probe["active"]:
        clients["glm_tr"] = _TelemetrySSEClient(model="glm-5.3-tokenrhythm")
        clients["mm_tr"] = _TelemetrySSEClient(model="minimax-m3.1-tokenrhythm")
        if include_deepseek:
            clients["ds_tr"] = _TelemetrySSEClient(model="deepseek-v4.1-tokenrhythm")
    if include_deepseek and aigc_probe["active"]:
        clients["ds_aigc"] = _TelemetrySSEClient(model="deepseek-v4.1-flash")
    return clients


def _is_billed_trace_complete(tr: dict[str, Any]) -> bool:
    """Require ok=True and non-zero usage; length-truncated traces are allowed if billed."""
    if not tr.get("ok"):
        return False
    tot = int(tr.get("total_tokens") or 0)
    out = int(tr.get("output_tokens") or 0)
    if tot <= 0 or out <= 0:
        return False
    if is_truncated_trace(tr):
        return True
    return bool(str(tr.get("response_text") or "").strip())


def _call_client_tracked(
    ck: str,
    clients: dict[str, _TelemetrySSEClient],
    messages: list[dict[str, str]],
    *,
    role: str,
    max_output_tokens: int,
    reasoning_effort: str,
    temperature: float,
    top_p: float,
    max_reasoning_chars: int | None,
) -> tuple[str, str, CallRecord, dict[str, Any]]:
    cli = clients[ck]
    kwargs: dict[str, Any] = {}
    if max_reasoning_chars and max_reasoning_chars > 0:
        kwargs["max_reasoning_chars"] = max_reasoning_chars
    if ck == "ds_aigc":
        with _AIGCPRO_SEM:
            return cli.complete_messages_tracked(
                messages,
                role=role,
                max_output_tokens=max_output_tokens,
                reasoning_effort=reasoning_effort,
                temperature=temperature,
                top_p=top_p,
                **kwargs,
            )
    return cli.complete_messages_tracked(
        messages,
        role=role,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        top_p=top_p,
        **kwargs,
    )


def _generate_one_main_trace(
    prob: CareProblem,
    side: str,
    sample_idx: int,
    clients: dict[str, _TelemetrySSEClient],
    *,
    max_tokens: int,
    max_reasoning_chars: int,
) -> dict[str, Any]:
    """Generate one main math trace with Sophnet primary and TokenRhythm fallback; never route GLM/MM to AigcPro."""
    route_order = ["glm_soph", "glm_tr"] if side == "glm53" else ["mm_soph", "mm_tr"]
    route_order = [ck for ck in route_order if ck in clients]
    canonical_model = "GLM-5.3-Flash" if side == "glm53" else "MiniMax-M3.1-Flash"
    prompt = build_math_cot_prompt(prob.problem)

    waste_in = 0
    waste_out = 0
    waste_tot = 0
    total_attempts = 0
    failed_attempts = 0
    last_tr: dict[str, Any] | None = None

    # Up to 3 attempts total across primary + fallback
    plan = [route_order[0], route_order[0], route_order[-1]] if len(route_order) > 1 else [route_order[0]] * 3
    for attempt_idx, ck in enumerate(plan):
        cli = clients[ck]
        try:
            text, r_text, rec, meta = _call_client_tracked(
                ck,
                clients,
                [{"role": "user", "content": prompt}],
                role=f"wp18_r1_{side}_s{sample_idx}",
                max_output_tokens=max_tokens,
                reasoning_effort="high",
                temperature=0.7,
                top_p=0.95,
                max_reasoning_chars=max_reasoning_chars,
            )
        except Exception as exc:  # noqa: BLE001
            rec = CallRecord(
                role=f"wp18_r1_{side}_s{sample_idx}",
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
        last_tr = tr

        if _is_billed_trace_complete(tr):
            tr["telemetry"] = {
                "total_attempts": total_attempts,
                "failed_attempts": failed_attempts,
                "drop_retries": attempt_idx,
                "retry_waste_prompt_tokens": waste_in,
                "retry_waste_output_tokens": waste_out,
                "retry_waste_total_tokens": waste_tot,
            }
            return tr

        # Accumulate wasted tokens from incomplete/unbilled/failed attempt
        waste_in += int(tr.get("prompt_tokens") or 0)
        waste_out += int(tr.get("output_tokens") or 0)
        waste_tot += int(tr.get("total_tokens") or 0)

    assert last_tr is not None
    last_tr["telemetry"] = {
        "total_attempts": total_attempts,
        "failed_attempts": failed_attempts,
        "drop_retries": len(plan) - 1,
        "retry_waste_prompt_tokens": max(0, waste_in - int(last_tr.get("prompt_tokens") or 0)),
        "retry_waste_output_tokens": max(0, waste_out - int(last_tr.get("output_tokens") or 0)),
        "retry_waste_total_tokens": max(0, waste_tot - int(last_tr.get("total_tokens") or 0)),
    }
    return last_tr


def _write_collect_status(tr_map: dict[str, dict[str, Any]], total_jobs: int, t0: float, stage_label: str) -> None:
    rows = list(tr_map.values())
    done = len(rows)
    elapsed = max(0.1, time.perf_counter() - t0)
    rate = done / elapsed
    eta = (total_jobs - done) / rate if rate > 1e-6 else None

    def _side_stat(sd: str) -> dict[str, Any]:
        sub = [r for r in rows if r.get("side") == sd]
        ok_n = sum(1 for r in sub if _is_billed_trace_complete(r))
        trunc_n = sum(1 for r in sub if is_truncated_trace(r))
        zu_n = sum(1 for r in sub if int(r.get("total_tokens") or 0) <= 0)
        corr_n = sum(1 for r in sub if r.get("correct"))
        toks = [int(r.get("output_tokens") or 0) for r in sub if _is_billed_trace_complete(r)]
        lats = [float(r.get("latency_s") or 0.0) for r in sub if _is_billed_trace_complete(r)]
        return {
            "count": len(sub),
            "ok_billed": ok_n,
            "trunc": trunc_n,
            "zero_usage": zu_n,
            "raw_correct": corr_n,
            "mean_out_tok": round(sum(toks) / max(1, len(toks)), 1) if toks else 0.0,
            "mean_lat_s": round(sum(lats) / max(1, len(lats)), 1) if lats else 0.0,
        }

    st = {
        "stage": stage_label,
        "utc_updated": dt.datetime.now(dt.UTC).isoformat(),
        "completed": done,
        "total": total_jobs,
        "pct": round(100.0 * done / max(1, total_jobs), 2),
        "elapsed_s": round(elapsed, 1),
        "eta_s": round(eta, 1) if eta is not None else None,
        "glm53": _side_stat("glm53"),
        "minimax31": _side_stat("minimax31"),
    }
    STATUS_PATH.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")


def run_stage_traces(workers: int = 20, *, skip_pilot: bool = False) -> None:
    lock, probs = _load_lock_and_problems()
    samp = lock["generators"]["sampling"]
    max_tokens = int(samp["max_output_tokens"])
    max_r_chars = int(samp["max_reasoning_chars"])

    clients = _setup_clients(include_deepseek=False)
    existing = load_jsonl(TRACES_PATH)
    tr_map: dict[str, dict[str, Any]] = {str(r["trace_key"]): r for r in existing}
    done_keys = {k for k, v in tr_map.items() if _is_billed_trace_complete(v)}

    all_jobs: list[tuple[CareProblem, str, int]] = []
    for prob in probs:
        for si in range(4):
            all_jobs.append((prob, "glm53", si))
            all_jobs.append((prob, "minimax31", si))

    t0 = time.perf_counter()
    lock_io = threading.Lock()

    # Step 1: Pilot preflight (first 10 probs x K2 = 20 traces) if starting fresh
    if not done_keys and not skip_pilot:
        pilot_pids = {p.problem_id for p in probs[:10]}
        pilot_jobs = [j for j in all_jobs if j[0].problem_id in pilot_pids and j[2] == 0]
        print(f"[wp18-r1-pilot] Running preflight on {len(pilot_jobs)} traces (10 probs x K2)...", flush=True)
        pilot_rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(workers, len(pilot_jobs))) as ex:
            futs = [ex.submit(_generate_one_main_trace, p, sd, si, clients, max_tokens=max_tokens, max_reasoning_chars=max_r_chars) for p, sd, si in pilot_jobs]
            for fut in as_completed(futs):
                tr = fut.result()
                pilot_rows.append(tr)
                with lock_io:
                    tr_map[str(tr["trace_key"])] = tr
        write_jsonl(TRACES_PATH, list(tr_map.values()))
        _write_collect_status(tr_map, len(all_jobs), t0, "pilot_done")

        ok_n = sum(1 for r in pilot_rows if _is_billed_trace_complete(r))
        trunc_n = sum(1 for r in pilot_rows if is_truncated_trace(r))
        zero_u = sum(1 for r in pilot_rows if int(r.get("total_tokens") or 0) <= 0)
        ok_rate = ok_n / max(1, len(pilot_rows))
        trunc_rate = trunc_n / max(1, len(pilot_rows))
        reasons: list[str] = []
        if ok_rate < 0.85:
            reasons.append(f"low_ok_rate:{ok_rate:.3f}<0.85")
        if trunc_rate > 0.25:
            reasons.append(f"high_trunc_rate:{trunc_rate:.3f}>0.25")
        if zero_u > 0:
            reasons.append(f"zero_usage_count:{zero_u}>0")
        gate = {
            "passed": len(reasons) == 0,
            "reasons": reasons,
            "n_traces": len(pilot_rows),
            "ok_rate": round(ok_rate, 4),
            "trunc_rate": round(trunc_rate, 4),
            "zero_usage_count": zero_u,
            "mean_out_tokens": round(sum(int(r.get("output_tokens") or 0) for r in pilot_rows if _is_billed_trace_complete(r)) / max(1, ok_n), 1),
        }
        PILOT_PATH.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
        print(f"[wp18-r1-pilot] Result: {json.dumps(gate)}", flush=True)
        if not gate["passed"]:
            raise RuntimeError(f"Round 1 Pilot Preflight FAILED: {gate}")
        done_keys = {k for k, v in tr_map.items() if _is_billed_trace_complete(v)}

    # Step 2: Full 640-trace collection
    pending = [j for j in all_jobs if f"{j[1]}|{j[0].problem_id}|{j[2]}" not in done_keys]
    rng = random.Random(20261214)
    rng.shuffle(pending)
    print(f"[wp18-r1-traces] Pending={len(pending)}/{len(all_jobs)} (done={len(done_keys)}, workers={workers})", flush=True)
    _write_collect_status(tr_map, len(all_jobs), t0, "running")

    if pending:
        done_batch = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(_generate_one_main_trace, p, sd, si, clients, max_tokens=max_tokens, max_reasoning_chars=max_r_chars)
                for p, sd, si in pending
            ]
            for fut in as_completed(futs):
                tr = fut.result()
                with lock_io:
                    tr_map[str(tr["trace_key"])] = tr
                    done_batch += 1
                    if done_batch % 12 == 0 or done_batch == len(pending):
                        write_jsonl(TRACES_PATH, list(tr_map.values()))
                        _write_collect_status(tr_map, len(all_jobs), t0, "running")
                        print(
                            f"  [wp18-r1-traces] {len(done_keys) + done_batch}/{len(all_jobs)} ({time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )
    write_jsonl(TRACES_PATH, list(tr_map.values()))
    _write_collect_status(tr_map, len(all_jobs), t0, "complete")
    print(f"[wp18-r1-traces] COMPLETE: {len(tr_map)} rows saved to {TRACES_PATH}", flush=True)


def run_stage_bundle() -> None:
    _lock, probs = _load_lock_and_problems()
    PRM_DIR.mkdir(parents=True, exist_ok=True)
    traces = load_jsonl(TRACES_PATH)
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

    meta_path = PRM_DIR / "round1_meta.jsonl"
    gz_path = PRM_DIR / "round1_prm_inputs.json.gz"
    write_jsonl(meta_path, meta_rows)
    used_pids = {it[1] for it in items}
    bundle = {"p": {pid: pmap[pid] for pid in sorted(used_pids)}, "i": items}
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        json.dump(bundle, fh, ensure_ascii=False)
    print(
        f"[wp18-r1-bundle] Exported {len(items)} valid / {len(meta_rows)} total traces -> {gz_path} ({gz_path.stat().st_size} B)",
        flush=True,
    )


def _run_ds_low_call(
    prompt: str,
    role: str,
    clients: dict[str, _TelemetrySSEClient],
    *,
    max_tokens: int,
    max_r_chars: int,
) -> dict[str, Any]:
    route_order = [ck for ck in ("ds_soph", "ds_aigc", "ds_tr") if ck in clients]
    plan = [route_order[0], route_order[1] if len(route_order) > 1 else route_order[0], route_order[-1]]
    waste_in = waste_out = waste_tot = 0
    total_attempts = failed_attempts = 0
    last_out: dict[str, Any] | None = None

    for attempt_idx, ck in enumerate(plan):
        cli = clients[ck]
        try:
            text, r_text, rec, meta = _call_client_tracked(
                ck,
                clients,
                [{"role": "user", "content": prompt}],
                role=role,
                max_output_tokens=max_tokens,
                reasoning_effort="low",
                temperature=0.0,
                top_p=1.0,
                max_reasoning_chars=max_r_chars,
            )
        except Exception as exc:  # noqa: BLE001
            rec = CallRecord(
                role=role,
                model="DeepSeek-V4.1-Flash",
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
        out = {
            "ok": bool(rec.ok),
            "provider_host": cli.host,
            "response_model": rec.model,
            "key_env": rec.key_env,
            "prompt_tokens": int(rec.prompt_tokens),
            "output_tokens": int(rec.output_tokens),
            "reasoning_tokens": int(rec.reasoning_tokens),
            "total_tokens": int(rec.total_tokens),
            "finish_reason": rec.finish_reason,
            "latency_s": round(float(rec.latency_s), 3),
            "response_text": text,
            "reasoning_text": r_text,
            "error": rec.error,
        }
        last_out = out
        if out["ok"] and out["total_tokens"] > 0 and out["output_tokens"] > 0 and (out["response_text"].strip() or out["finish_reason"] in ("length", "reasoning_capped")):
            out["telemetry"] = {
                "total_attempts": total_attempts,
                "failed_attempts": failed_attempts,
                "drop_retries": attempt_idx,
                "retry_waste_prompt_tokens": waste_in,
                "retry_waste_output_tokens": waste_out,
                "retry_waste_total_tokens": waste_tot,
            }
            return out
        waste_in += out["prompt_tokens"]
        waste_out += out["output_tokens"]
        waste_tot += out["total_tokens"]

    assert last_out is not None
    last_out["telemetry"] = {
        "total_attempts": total_attempts,
        "failed_attempts": failed_attempts,
        "drop_retries": len(plan) - 1,
        "retry_waste_prompt_tokens": max(0, waste_in - last_out["prompt_tokens"]),
        "retry_waste_output_tokens": max(0, waste_out - last_out["output_tokens"]),
        "retry_waste_total_tokens": max(0, waste_tot - last_out["total_tokens"]),
    }
    return last_out


def run_stage_verify(workers: int = 16) -> None:
    lock, probs = _load_lock_and_problems()
    v_cfg = lock["verifier_v"]
    max_tokens = int(v_cfg["max_output_tokens"])
    max_r_chars = int(v_cfg["max_reasoning_chars"])

    s2b_path = PRM_DIR / "round1_stage2b_scores.jsonl"
    if not s2b_path.is_file():
        raise FileNotFoundError(f"Missing primary p_adapt PRM scores before Stage verify: {s2b_path}")
    s2b_map = {str(r["trace_key"]): (0.0 if r.get("skipped") else clip01(r.get("ep1_prob", 0.0))) for r in load_jsonl(s2b_path)}

    traces = load_jsonl(TRACES_PATH)
    by_pid: dict[str, dict[tuple[str, int], dict[str, Any]]] = collections.defaultdict(dict)
    for tr in traces:
        by_pid[str(tr["problem_id"])][(str(tr["side"]), int(tr["sample_idx"]))] = tr

    # Build strictly causal K4 prefix state using primary p_adapt
    prob_by_id = {p.problem_id: p for p in probs}
    k4_info: dict[str, dict[str, Any]] = {}
    wrong_alt_candidates: list[dict[str, Any]] = []

    for prob in probs:
        pid = prob.problem_id
        d = by_pid[pid]
        seq8 = [d[("glm53", 0)], d[("minimax31", 0)], d[("glm53", 1)], d[("minimax31", 1)], d[("glm53", 2)], d[("minimax31", 2)], d[("glm53", 3)], d[("minimax31", 3)]]
        ws8 = [0.0 if (is_truncated_trace(t) or not t.get("extracted_answer")) else s2b_map.get(str(t["trace_key"]), 0.0) for t in seq8]
        sfg = evaluate_sfg_for_path(seq8, ws8, k=4, horizon=8, tau=0.40, m=1.0, assert_identities=True)
        k4 = seq8[:4]
        k4_ws = ws8[:4]
        canons4 = ensure_canonical_answers(k4)
        leader_k = sfg["leader_k"]

        best_lead_tr: dict[str, Any] | None = None
        best_lead_w = -1.0
        alt_by_can: dict[str, tuple[float, dict[str, Any]]] = {}
        for tr, w, can in zip(k4, k4_ws, canons4, strict=True):
            if is_truncated_trace(tr) or can is None:
                continue
            if leader_k is not None and can == leader_k:
                if w > best_lead_w:
                    best_lead_w = w
                    best_lead_tr = tr
            else:
                if not tr.get("correct"):
                    prev = alt_by_can.get(can)
                    if prev is None or w > prev[0]:
                        alt_by_can[can] = (w, tr)

        k4_info[pid] = {
            "leader_k": leader_k,
            "orig_leader_correct": bool(sfg["orig_leader_correct"]),
            "leader_trace": best_lead_tr,
            "leader_trace_score": best_lead_w,
            "k4_sample_trace_for_equiv": best_lead_tr,
        }
        for can, (w_alt, tr_alt) in sorted(alt_by_can.items()):
            wrong_alt_candidates.append(
                {
                    "control_id": f"{pid}|alt|{hashlib.sha256(can.encode('utf-8')).hexdigest()[:8]}",
                    "problem_id": pid,
                    "question_group_id": prob.question_group_id,
                    "candidate_answer": str(tr_alt.get("extracted_answer") or can),
                    "canonical_candidate": can,
                    "candidate_prm_score": round(w_alt, 6),
                    "draft_trace_key": str(tr_alt["trace_key"]),
                    "draft_excerpt": clip_draft_excerpt(str(tr_alt.get("response_text") or "")),
                    "is_leader": False,
                }
            )

    n_wrong_lead = sum(1 for info in k4_info.values() if info["leader_k"] is not None and not info["orig_leader_correct"])
    need_extra_wrong = max(0, 30 - n_wrong_lead)
    wrong_alt_candidates.sort(key=lambda r: hashlib.sha256(f"{r['control_id']}|WP18_WCTRL".encode()).hexdigest())
    extra_wrong_jobs = wrong_alt_candidates[:need_extra_wrong]
    print(
        f"[wp18-r1-verify] K4 wrong leaders={n_wrong_lead}; adding {len(extra_wrong_jobs)} K4 wrong non-leader controls (target >=30)",
        flush=True,
    )

    # Load existing cached runs for resumability
    v_map = {str(r["problem_id"]): r for r in load_jsonl(VERIFY_PRIMARY_PATH)}
    b_map = {str(r["problem_id"]): r for r in load_jsonl(BLIND_SOLVE_PATH)}
    w_map = {str(r["control_id"]): r for r in load_jsonl(WRONG_CTRL_PATH)}

    tasks: list[dict[str, Any]] = []
    for prob in probs:
        pid = prob.problem_id
        info = k4_info[pid]
        if info["leader_k"] is not None and info["leader_trace"] is not None:
            prev_v = v_map.get(pid)
            if not (prev_v and prev_v.get("ok") and int(prev_v.get("total_tokens") or 0) > 0):
                tr_lead = info["leader_trace"]
                cand_disp = str(tr_lead.get("extracted_answer") or info["leader_k"])
                tasks.append(
                    {
                        "kind": "verify_primary",
                        "key": pid,
                        "problem": prob,
                        "candidate_answer": cand_disp,
                        "canonical_candidate": str(info["leader_k"]),
                        "orig_leader_correct": bool(info["orig_leader_correct"]),
                        "draft_trace_key": str(tr_lead["trace_key"]),
                        "draft_excerpt": clip_draft_excerpt(str(tr_lead.get("response_text") or "")),
                    }
                )
        prev_b = b_map.get(pid)
        if not (prev_b and prev_b.get("ok") and int(prev_b.get("total_tokens") or 0) > 0):
            tasks.append({"kind": "blind_short_solve", "key": pid, "problem": prob, "k4_info": info})

    for wc in extra_wrong_jobs:
        prev_w = w_map.get(wc["control_id"])
        if not (prev_w and prev_w.get("ok") and int(prev_w.get("total_tokens") or 0) > 0):
            tasks.append({"kind": "wrong_candidate_control", "key": wc["control_id"], "problem": prob_by_id[wc["problem_id"]], "wc": wc})

    # Randomized interleaving across V, Blind_Short_Solve, and Wrong-Candidate Control
    rng = random.Random(20261214)
    rng.shuffle(tasks)
    print(f"[wp18-r1-verify] Pending interleaved DeepSeek-low jobs: {len(tasks)}", flush=True)

    if tasks:
        clients = _setup_clients(include_deepseek=True)
        lock_io = threading.Lock()
        t0 = time.perf_counter()
        done_cnt = 0

        def _exec(task: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
            kind = task["kind"]
            prob: CareProblem = task["problem"]
            if kind == "verify_primary":
                prompt = VERIFIER_V_PROMPT_TEMPLATE.format(
                    problem=prob.problem,
                    candidate_answer=task["candidate_answer"],
                    draft_excerpt=task["draft_excerpt"],
                )
                raw = _run_ds_low_call(prompt, f"wp18_v_{prob.problem_id}", clients, max_tokens=max_tokens, max_r_chars=max_r_chars)
                parsed = parse_verifier_v_response(raw["response_text"])
                row = {
                    "problem_id": prob.problem_id,
                    "question_group_id": prob.question_group_id,
                    "candidate_answer": task["candidate_answer"],
                    "canonical_candidate": task["canonical_candidate"],
                    "orig_leader_correct": task["orig_leader_correct"],
                    "draft_trace_key": task["draft_trace_key"],
                    **parsed,
                    **raw,
                }
                return kind, prob.problem_id, row

            if kind == "wrong_candidate_control":
                wc = task["wc"]
                prompt = VERIFIER_V_PROMPT_TEMPLATE.format(
                    problem=prob.problem,
                    candidate_answer=wc["candidate_answer"],
                    draft_excerpt=wc["draft_excerpt"],
                )
                raw = _run_ds_low_call(prompt, f"wp18_wctrl_{wc['control_id']}", clients, max_tokens=max_tokens, max_r_chars=max_r_chars)
                parsed = parse_verifier_v_response(raw["response_text"])
                row = {**wc, "orig_candidate_correct": False, **parsed, **raw}
                return kind, wc["control_id"], row

            # blind_short_solve
            prompt = BLIND_SHORT_SOLVE_PROMPT_TEMPLATE.format(problem=prob.problem)
            raw = _run_ds_low_call(prompt, f"wp18_blind_{prob.problem_id}", clients, max_tokens=max_tokens, max_r_chars=max_r_chars)
            ext = extract_final_answer(raw["response_text"])
            corr = bool(ext is not None and is_answer_correct(prob.problem_id, ext, prob.reference_answer))
            info = task["k4_info"]
            agrees = False
            if ext is not None and info["leader_trace"] is not None:
                c_pair = ensure_canonical_answers(
                    [
                        {"extracted_answer": info["leader_trace"].get("extracted_answer"), "is_length_truncated": False},
                        {"extracted_answer": ext, "is_length_truncated": False},
                    ]
                )
                agrees = bool(c_pair[0] is not None and c_pair[0] == c_pair[1])
            row = {
                "problem_id": prob.problem_id,
                "question_group_id": prob.question_group_id,
                "extracted_answer": ext,
                "correct": bool(corr),
                "agrees_with_leader_k": agrees,
                "leader_k_canonical": info["leader_k"],
                "orig_leader_correct": bool(info["orig_leader_correct"]),
                **raw,
            }
            return kind, prob.problem_id, row

        def _flush_verify_outputs() -> None:
            write_jsonl(VERIFY_PRIMARY_PATH, [v_map[k] for k in sorted(v_map)])
            write_jsonl(BLIND_SOLVE_PATH, [b_map[k] for k in sorted(b_map)])
            write_jsonl(WRONG_CTRL_PATH, [w_map[k] for k in sorted(w_map)])

        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_exec, t) for t in tasks]
                for fut in as_completed(futs):
                    kind, key, row = fut.result()
                    with lock_io:
                        if kind == "verify_primary":
                            v_map[key] = row
                        elif kind == "blind_short_solve":
                            b_map[key] = row
                        else:
                            w_map[key] = row
                        done_cnt += 1
                        if done_cnt % 8 == 0 or done_cnt == len(tasks):
                            _flush_verify_outputs()
                            print(
                                f"  [wp18-r1-verify] {done_cnt}/{len(tasks)} "
                                f"(v={len(v_map)}, blind={len(b_map)}, wctrl={len(w_map)}, {time.perf_counter() - t0:.1f}s)",
                                flush=True,
                            )
        finally:
            _flush_verify_outputs()

    write_jsonl(VERIFY_PRIMARY_PATH, [v_map[k] for k in sorted(v_map)])
    write_jsonl(BLIND_SOLVE_PATH, [b_map[k] for k in sorted(b_map)])
    write_jsonl(WRONG_CTRL_PATH, [w_map[k] for k in sorted(w_map)])

    # Save quick verify summary
    v_rows = list(v_map.values())
    b_rows = list(b_map.values())
    w_rows = list(w_map.values())
    pos_v = [r for r in v_rows if r.get("orig_leader_correct")]
    neg_v_lead = [r for r in v_rows if not r.get("orig_leader_correct")]
    neg_v_all = neg_v_lead + w_rows
    summary = {
        "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
        "verify_primary_n": len(v_rows),
        "blind_short_solve_n": len(b_rows),
        "extra_wrong_control_n": len(w_rows),
        "tpr_v_pct": round(100.0 * sum(1 for r in pos_v if r.get("verdict") == "CONFIRM") / max(1, len(pos_v)), 2),
        "fpr_v_lead_only_pct": round(100.0 * sum(1 for r in neg_v_lead if r.get("verdict") == "CONFIRM") / max(1, len(neg_v_lead)), 2),
        "fpr_v_all_wrong_ctrl_n": len(neg_v_all),
        "fpr_v_all_wrong_ctrl_pct": round(100.0 * sum(1 for r in neg_v_all if r.get("verdict") == "CONFIRM") / max(1, len(neg_v_all)), 2),
        "blind_direct_acc_pct": round(100.0 * sum(1 for r in b_rows if r.get("correct")) / max(1, len(b_rows)), 2),
        "v_mean_out_tokens": round(sum(int(r.get("output_tokens") or 0) for r in v_rows) / max(1, len(v_rows)), 1),
        "blind_mean_out_tokens": round(sum(int(r.get("output_tokens") or 0) for r in b_rows) / max(1, len(b_rows)), 1),
        "zero_usage_any": sum(1 for r in (v_rows + b_rows + w_rows) if int(r.get("total_tokens") or 0) <= 0),
    }
    VERIFY_STATUS_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[wp18-r1-verify] COMPLETE:", json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="WP-18 Round 1 collection pipeline.")
    parser.add_argument("--stage", choices=("traces", "bundle", "verify"), required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--skip-pilot", action="store_true")
    args = parser.parse_args()

    if args.stage == "traces":
        run_stage_traces(workers=args.workers, skip_pilot=args.skip_pilot)
    elif args.stage == "bundle":
        run_stage_bundle()
    else:
        run_stage_verify(workers=min(args.workers, 16))


if __name__ == "__main__":
    main()
