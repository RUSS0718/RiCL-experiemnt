"""WP-17 Round 3 / T9 Collection, Live A100 Qwen-PRM Scoring & Open-QA General Verifier.

Refuses execution unless ``wp17_t5_protocol_lock.json`` and ``stage2_datasets_manifest.json`` exist.
Strictly uses ONLY ``AigcPro`` (``API_KEY_GUO``) and ``Sophnet`` (``SO_1..SO_8``) via
``wp17_common.configure_wp17_providers(timeout_s=720.0, socket_timeout_s=240.0)``.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gzip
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
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.motivation_v4.client import CallRecord
from scripts.build_wp17_stage2_datasets import grade_task_answer
from scripts.colab_l4_prm_service import clean_steps
from scripts.run_pact_b3_batch_throughput import _SafeHttpPrmClient
from scripts.run_pact_b3_v3_randomized_live import _TelemetrySSEClient
from scripts.run_pact_p1_online_router import _build_trace_dict, _is_valid_trace_record
from scripts.run_wp17_live_b3d3_resample import resolve_prm_endpoint
from scripts.wp17_common import (
    WP17_OUT_ROOT,
    configure_wp17_providers,
    load_jsonl,
    probe_active_sophnet_keys,
    probe_active_tokenrhythm_keys,
    write_jsonl,
)

LOCK_PATH = WP17_OUT_ROOT / "wp17_t5_protocol_lock.json"
STAGE2_DATA_DIR = WP17_OUT_ROOT / "stage2_datasets"
STAGE2_TRACES_DIR = WP17_OUT_ROOT / "stage2_traces"

COHORT_SAMPLERS: dict[str, dict[str, Any]] = {
    "Math_Omni_Disjoint": {"task_type": "math", "mode": "het_ds_glm53", "k_max": 8},
    "Homogeneous_Qwen36_35B": {"task_type": "math", "mode": "homo_qwen36", "k_max": 8},
    "CrossModel_GLM53_MiniMaxM31": {"task_type": "math", "mode": "het_glm_mm", "k_max": 8},
    "Open_MultiHop_QA_Hotpot": {"task_type": "open_qa", "mode": "het_ds_qwen36", "k_max": 8},
    "Science_MCQ_MMLU_Pro": {"task_type": "science_mcq", "mode": "het_ds_qwen36", "k_max": 8},
}


def build_prompt_for_task(task_type: str, problem_text: str) -> str:
    """Build generation prompt matching task family."""
    if task_type in ("open_qa", "science_mcq"):
        return problem_text
    return build_math_cot_prompt(problem_text)


def is_truncated_trace(tr: dict[str, Any]) -> bool:
    """Return True if a trace ended due to server length limit or SSE reasoning cap."""
    fr = str(tr.get("finish_reason") or "").strip().lower()
    return bool(tr.get("is_length_truncated") or fr in ("length", "reasoning_capped"))


def resolve_max_reasoning_chars(max_tokens: int, override: int | None = None) -> int | None:
    """Resolve client-side SSE reasoning character ceiling (<=0 disables)."""
    if override is not None and override >= 0:
        return int(override) if override > 0 else None
    return max(24_000, int(max_tokens) * 4)


def evaluate_pilot_preflight(
    cohort_name: str,
    task_type: str,
    pilot_problems: list[CareProblem],
    pilot_traces: list[dict[str, Any]],
    *,
    max_tokens: int,
    max_trunc_rate: float = 0.25,
    max_avg_token_ratio: float = 1.10,
    min_ok_rate: float = 0.80,
    judge_scores: dict[str, float] | None = None,
    min_judge_separation: float = 0.03,
) -> dict[str, Any]:
    """Validate prompt intactness, truncation, token compliance, and judge spread on a small pilot."""
    reasons: list[str] = []
    q_intact = 1.0
    if task_type == "open_qa" and pilot_problems:
        n_intact = sum(
            1
            for p in pilot_problems
            if build_qa_verifier_excerpt(p.problem).startswith("Question:")
        )
        q_intact = n_intact / len(pilot_problems)
        if q_intact < 1.0:
            reasons.append(f"qa_question_clipped:{n_intact}/{len(pilot_problems)}")

    n_tr = len(pilot_traces)
    if n_tr == 0:
        return {
            "cohort": cohort_name,
            "passed": False,
            "reasons": [*reasons, "empty_pilot_traces"],
            "n_problems": len(pilot_problems),
            "n_traces": 0,
            "question_intact_rate": q_intact,
        }

    ok_trs = [tr for tr in pilot_traces if tr.get("ok")]
    ok_rate = len(ok_trs) / n_tr
    if ok_rate < min_ok_rate:
        reasons.append(f"low_ok_rate:{ok_rate:.3f}<{min_ok_rate:.2f}")

    n_trunc = sum(1 for tr in pilot_traces if is_truncated_trace(tr))
    trunc_rate = n_trunc / n_tr
    if trunc_rate > max_trunc_rate:
        reasons.append(f"high_trunc_rate:{trunc_rate:.3f}>{max_trunc_rate:.2f}")

    tok_vals = [int(tr.get("total_tokens") or 0) for tr in ok_trs if int(tr.get("total_tokens") or 0) > 0]
    mean_tok = (sum(tok_vals) / len(tok_vals)) if tok_vals else 0.0
    over_budget_rate = (
        sum(1 for t in tok_vals if t > int(max_tokens * 1.15)) / len(tok_vals)
        if tok_vals and max_tokens > 0
        else 0.0
    )
    if max_tokens > 0 and mean_tok > max_tokens * max_avg_token_ratio:
        reasons.append(f"mean_tokens_over_budget:{mean_tok:.0f}>{max_tokens * max_avg_token_ratio:.0f}")
    if over_budget_rate > max_trunc_rate:
        reasons.append(f"provider_max_tokens_ignored:{over_budget_rate:.3f}>{max_trunc_rate:.2f}")

    judge_sep: float | None = None
    if judge_scores:
        pos_s = [
            float(judge_scores[str(tr["trace_key"])])
            for tr in ok_trs
            if tr.get("correct") and str(tr.get("trace_key")) in judge_scores
        ]
        neg_s = [
            float(judge_scores[str(tr["trace_key"])])
            for tr in ok_trs
            if (not tr.get("correct")) and str(tr.get("trace_key")) in judge_scores
        ]
        if len(pos_s) >= 3 and len(neg_s) >= 3:
            judge_sep = (sum(pos_s) / len(pos_s)) - (sum(neg_s) / len(neg_s))
            if judge_sep < min_judge_separation:
                reasons.append(f"flat_judge_separation:{judge_sep:.4f}<{min_judge_separation:.2f}")

    return {
        "cohort": cohort_name,
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "n_problems": len(pilot_problems),
        "n_traces": n_tr,
        "ok_rate": round(ok_rate, 4),
        "trunc_rate": round(trunc_rate, 4),
        "over_budget_rate": round(over_budget_rate, 4),
        "mean_total_tokens": round(mean_tok, 1),
        "question_intact_rate": round(q_intact, 4),
        "judge_separation": None if judge_sep is None else round(judge_sep, 4),
    }


def parse_general_verifier_score(reply_text: str) -> float:
    """Parse general-domain verifier confidence score in [0.0, 1.0] from judge response."""
    if not reply_text:
        return 0.5
    m_num = re.search(r"(?:SCORE|CONFIDENCE)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", reply_text, flags=re.IGNORECASE)
    if m_num:
        val = float(m_num.group(1))
        if val > 1.0:
            val = val / 10.0 if val <= 10.0 else val / 100.0
        return max(0.02, min(0.98, val))
    m_verdict = re.search(r"\b(VALID|CORRECT|SUPPORTED|YES)\b", reply_text, flags=re.IGNORECASE)
    if m_verdict:
        return 0.85
    m_no = re.search(r"\b(INVALID|INCORRECT|UNSUPPORTED|NO|WRONG)\b", reply_text, flags=re.IGNORECASE)
    if m_no:
        return 0.20
    return 0.50


def _generate_task_trace(
    prob: CareProblem,
    task_type: str,
    model_name: str,
    side: str,
    sample_idx: int,
    client: _TelemetrySSEClient,
    *,
    max_tokens: int = 24576,
    max_drop_retries: int = 2,
    max_reasoning_chars: int | None = None,
) -> dict[str, Any]:
    """Generate one trace with task-appropriate prompt & deterministic grading."""
    prompt = build_prompt_for_task(task_type, prob.problem)
    tinfo = {"total_attempts": 0, "failed_attempts": 0, "timeout_count": 0, "drop_retries": 0, "retry_waste_tokens": 0}
    last_tr: dict[str, Any] | None = None
    waste_tok = 0

    content_attempts = 0
    connect_retries = 0
    for attempt in range(max_drop_retries + 3):
        if attempt > 0:
            tinfo["drop_retries"] += 1
        exhausted = False
        try:
            track_kwargs: dict[str, Any] = {}
            if max_reasoning_chars is not None and max_reasoning_chars > 0:
                track_kwargs["max_reasoning_chars"] = max_reasoning_chars
            text, r_text, rec, meta = client.complete_messages_tracked(
                [{"role": "user", "content": prompt}],
                role=f"s2_{task_type}_s{sample_idx}",
                max_output_tokens=max_tokens,
                reasoning_effort="high",
                temperature=0.7,
                top_p=0.95,
                **track_kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            exhausted = type(exc).__name__ == "AllKeysExhaustedError"
            if not exhausted:
                print(f"  [s2-EXC] {prob.problem_id}|{side}|{sample_idx} ({model_name}): {type(exc).__name__}: {exc}", flush=True)
            rec = CallRecord(
                role=f"s2_{task_type}_s{sample_idx}",
                model=model_name,
                key_env="worker_exception",
                ok=False,
                prompt_tokens=0,
                output_tokens=0,
                reasoning_tokens=0,
                total_tokens=0,
                finish_reason="all_keys_exhausted" if exhausted else "worker_exception",
                latency_s=0.0,
                error=f"{type(exc).__name__}:{exc}",
            )
            text, r_text, meta = "", "", {"attempts": 1, "failed_attempts": 1, "timeout_count": 0}
        tinfo["total_attempts"] += int(meta.get("attempts", 1))
        tinfo["failed_attempts"] += int(meta.get("failed_attempts", 0))
        tinfo["timeout_count"] += int(meta.get("timeout_count", 0))
        tr = _build_trace_dict(prob, model_name, sample_idx, text, r_text, rec)
        tr["side"] = side
        tr["task_type"] = task_type
        tr["trace_key"] = f"{side}|{prob.problem_id}|{sample_idx}"

        if rec.ok and (not tr.get("is_length_truncated")) and task_type in ("open_qa", "science_mcq"):
            canon, corr = grade_task_answer(task_type, tr.get("extracted_answer"), prob.reference_answer, text)
            tr["extracted_answer"] = canon
            tr["correct"] = corr
            tr["is_parse_or_exec_empty"] = canon is None
        last_tr = tr
        if _is_valid_trace_record(tr):
            tinfo["retry_waste_tokens"] = waste_tok
            tr["telemetry"] = tinfo
            return tr
        if exhausted:
            break
        fast_conn_timeout = (not rec.ok) and ("ProviderTimeoutError" in str(rec.error)) and float(rec.latency_s) < 35.0
        waste_tok += int(tr.get("total_tokens", 0))
        if fast_conn_timeout:
            connect_retries += 1
            if connect_retries > 2:
                break
        else:
            content_attempts += 1
            if content_attempts > max_drop_retries:
                break

    assert last_tr is not None
    tinfo["retry_waste_tokens"] = max(0, waste_tok - int(last_tr.get("total_tokens", 0)))
    last_tr["telemetry"] = tinfo
    return last_tr


def _make_jobs_for_cohort(
    probs: list[CareProblem],
    mode: str,
    *,
    start_s_idx: int,
    end_s_idx: int,
) -> list[tuple[CareProblem, str, str, int]]:
    """Build deterministic generation jobs ``(prob, side, client_key, sample_idx)``."""
    jobs: list[tuple[CareProblem, str, str, int]] = []
    for prob in probs:
        if mode in ("het_ds_qwen", "het_ds_qwen36"):
            # Half DeepSeek (AigcPro 10% + Sophnet 90%), half Qwen (Qwen3.6-35B-A3B or Qwen3.8-Flash)
            q_side = "qwen36" if mode == "het_ds_qwen36" else "qwen3_8"
            per_side = (end_s_idx - start_s_idx) // 2
            offset = start_s_idx // 2
            for si in range(offset, offset + per_side):
                ck = "ds_aigc" if (si + sum(ord(c) for c in prob.problem_id)) % 10 == 0 else "ds_soph"
                jobs.append((prob, "deepseek", ck, si))
                jobs.append((prob, q_side, q_side, si))
        elif mode == "het_ds_glm53":
            # Half DeepSeek-V4.1 + Half glm-5.3-flash (20% of each routed via AigcPro w/ Sophnet fallback)
            per_side = (end_s_idx - start_s_idx) // 2
            offset = start_s_idx // 2
            pid_sum = sum(ord(c) for c in prob.problem_id)
            for si in range(offset, offset + per_side):
                use_aigc = (si + pid_sum) % 5 == 0
                jobs.append((prob, "deepseek", "ds_aigc" if use_aigc else "ds_soph", si))
                jobs.append((prob, "glm53", "glm_aigc" if use_aigc else "glm53", si))
        elif mode in ("homo_qwen35", "homo_qwen36"):
            q_key = "qwen36" if mode == "homo_qwen36" else "qwen35"
            for si in range(start_s_idx, end_s_idx):
                jobs.append((prob, q_key, q_key, si))
        elif mode == "het_glm_mm":
            per_side = (end_s_idx - start_s_idx) // 2
            offset = start_s_idx // 2
            for si in range(offset, offset + per_side):
                jobs.append((prob, "glm53", "glm53", si))
                jobs.append((prob, "minimax31", "minimax31", si))
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return jobs


def _load_cohort_problems(ds_info: dict[str, Any], ds_name: str, task_type: str) -> list[CareProblem]:
    kmap = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(Path(ds_info["answer_key_path"]))}
    out: list[CareProblem] = []
    for r in load_jsonl(Path(ds_info["problems_path"])):
        pid = str(r["problem_id"])
        out.append(
            CareProblem(
                problem_id=pid,
                question_group_id=str(r["question_group_id"]),
                source=str(r["source"]),
                difficulty_tag=str(r.get("difficulty_tag") or task_type),
                split=ds_name,
                problem=str(r["problem"]),
                reference_answer=kmap[pid],
            )
        )
    return out


def score_qwen_prm_for_cohort(ds_name: str, probs: list[CareProblem], prm_client: _SafeHttpPrmClient) -> None:
    """Incrementally score valid traces on live A100 Qwen2.5-Math-PRM-7B + lora_full310_ep1."""
    c_dir = STAGE2_TRACES_DIR / ds_name
    tr_path = c_dir / ("traces_k32.jsonl" if ds_name == "K32_Extension" else "traces_k8.jsonl")
    sc_path = c_dir / "qwen_prm_scores.jsonl"
    if not tr_path.is_file():
        return
    pmap = {p.problem_id: p.problem for p in probs}
    traces = load_jsonl(tr_path)
    existing = load_jsonl(sc_path)
    score_map = {str(r["trace_key"]): r for r in existing}

    pending: list[dict[str, Any]] = []
    for tr in traces:
        tk = str(tr["trace_key"])
        is_trunc = is_truncated_trace(tr)
        ans = tr.get("extracted_answer")
        txt = str(tr.get("response_text") or "")
        should_skip = bool(is_trunc or not ans or not txt.strip())
        prev_sc = score_map.get(tk)
        if prev_sc is not None and (not prev_sc.get("skipped") or should_skip):
            continue
        if should_skip:
            score_map[tk] = {"trace_key": tk, "ep1_prob": 0.0, "skipped": True}
        else:
            p_txt = pmap.get(str(tr["problem_id"]), "")
            pending.append({"trace_key": tk, "problem": p_txt, "response_text": txt, "skip_prm": False})

    print(f"[wp17-s2-prm:{ds_name}] Pending Qwen-PRM items: {len(pending)} (cached={len(score_map)})", flush=True)
    for off in range(0, len(pending), 12):
        batch = pending[off : off + 12]
        res_list, _ = prm_client.score_items(batch)
        for sr in res_list:
            score_map[str(sr["trace_key"])] = sr
        if (off // 12) % 10 == 0 or off + 12 >= len(pending):
            write_jsonl(sc_path, list(score_map.values()))
            print(f"  [{ds_name} PRM] {min(off + 12, len(pending))}/{len(pending)}", flush=True)
    write_jsonl(sc_path, list(score_map.values()))


def build_qa_verifier_excerpt(prompt_text: str, *, max_passages_chars: int = 16000) -> str:
    """Format HotpotQA prompt so the full Question stays first & intact before Passages."""
    raw = str(prompt_text or "").strip()
    if "\n\nQuestion:" in raw:
        body, q_tail = raw.rsplit("\n\nQuestion:", 1)
        q_str = f"Question:{q_tail}".strip()
        p_clip = body[:max_passages_chars].strip()
        if len(body) > max_passages_chars:
            p_clip += "\n...[passages truncated]..."
        return f"{q_str}\n\n{p_clip}"
    if len(raw) <= max_passages_chars:
        return raw
    head = raw[: max_passages_chars // 2].strip()
    tail = raw[-(max_passages_chars - max_passages_chars // 2) :].strip()
    return f"{head}\n...[middle truncated]...\n{tail}"


def score_general_qa_verifier(
    probs: list[CareProblem],
    client: _TelemetrySSEClient,
    workers: int = 20,
    *,
    force_rescore: bool = False,
) -> None:
    """Run non-math general LLM verifier judge over HotpotQA CoTs without seeing gold answers."""
    c_dir = STAGE2_TRACES_DIR / "Open_MultiHop_QA_Hotpot"
    tr_path = c_dir / "traces_k8.jsonl"
    sc_path = c_dir / "general_verifier_scores.jsonl"
    traces = load_jsonl(tr_path)
    if force_rescore and sc_path.is_file():
        bak_path = c_dir / "general_verifier_scores.pre_fix1.bak.jsonl"
        if not bak_path.is_file():
            sc_path.replace(bak_path)
        else:
            sc_path.unlink()
    existing = load_jsonl(sc_path)
    sc_map = {str(r["trace_key"]): r for r in existing}
    pmap = {p.problem_id: p.problem for p in probs}

    todo = []
    for tr in traces:
        tk = str(tr["trace_key"])
        prev = sc_map.get(tk)
        if prev is not None and (prev.get("skipped") or prev.get("ok", True)):
            continue
        is_trunc = bool(is_truncated_trace(tr) or not tr.get("extracted_answer"))
        if is_trunc:
            sc_map[tk] = {"trace_key": tk, "ep1_prob": 0.0, "skipped": True, "ok": True}
        else:
            todo.append(tr)

    print(f"[wp17-s2-qa-ver] Pending general verifier calls: {len(todo)} (cached={len(sc_map)})", flush=True)
    lock = threading.Lock()

    def _judge(tr: dict[str, Any]) -> dict[str, Any]:
        tk = str(tr["trace_key"])
        task_excerpt = build_qa_verifier_excerpt(pmap[str(tr["problem_id"])])
        resp_clip = str(tr.get("response_text") or "")[-4000:]
        jprompt = (
            "Audit whether the candidate reasoning & answer directly answer the Question and are strictly supported by the passages.\n"
            "Reply in ONE line strictly formatted as: SCORE=<0.0 to 1.0> VERDICT=<VALID or INVALID>\n\n"
            f"TASK:\n{task_excerpt}\n\nCANDIDATE REASONING & ANSWER ({tr.get('extracted_answer')}):\n{resp_clip}"
        )
        try:
            txt, _, rec, _ = client.complete_messages_tracked(
                [{"role": "user", "content": jprompt}],
                role="qa_gen_ver",
                max_output_tokens=256,
                reasoning_effort="low",
                temperature=0.0,
                top_p=1.0,
            )
            ok = bool(rec.ok)
            lat = rec.latency_s
        except Exception as exc:  # noqa: BLE001
            print(f"  [qa-ver-EXC] {tk}: {type(exc).__name__}: {exc}", flush=True)
            txt, ok, lat = "", False, 0.0
        p_val = parse_general_verifier_score(txt) if ok else 0.50
        return {"trace_key": tk, "ep1_prob": round(p_val, 4), "skipped": False, "ok": ok, "latency_s": lat}

    if todo:
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for sr in ex.map(_judge, todo):
                with lock:
                    sc_map[str(sr["trace_key"])] = sr
                    done += 1
                    if done % 50 == 0 or done == len(todo):
                        write_jsonl(sc_path, list(sc_map.values()))
    write_jsonl(sc_path, list(sc_map.values()))


def export_alt_prm_bundle(probs: list[CareProblem]) -> Path:
    """Export clean gz input bundle of Math_Omni_Disjoint valid traces for A100 Llama3.1-8B-PRM scoring."""
    c_dir = STAGE2_TRACES_DIR / "Math_Omni_Disjoint"
    traces = load_jsonl(c_dir / "traces_k8.jsonl")
    pmap = {p.problem_id: p.problem for p in probs}
    items = []
    seen = set()
    for tr in traces:
        tk = str(tr["trace_key"])
        if tk in seen:
            continue
        seen.add(tk)
        is_trunc = bool(tr.get("is_length_truncated") or tr.get("finish_reason") == "length")
        txt = str(tr.get("response_text") or "")
        steps = clean_steps(txt) if (txt.strip() and not is_trunc and tr.get("extracted_answer")) else []
        if steps:
            items.append([tk, str(tr["problem_id"]), steps])
    out_gz = c_dir / "math_omni_alt_prm_inputs.json.gz"
    bundle = {"p": pmap, "i": items}
    with gzip.open(out_gz, "wt", encoding="utf-8") as fh:
        json.dump(bundle, fh, ensure_ascii=False)
    print(f"[wp17-s2-alt] Exported {len(items)} traces to {out_gz} ({out_gz.stat().st_size} B)", flush=True)
    return out_gz


_AIGCPRO_SEM = threading.Semaphore(3)


def _apply_parallel_tr_glm_split(
    jobs: list[tuple[CareProblem, str, str, int]],
    *,
    tr_glm_pct: int,
) -> list[tuple[CareProblem, str, str, int]]:
    """Deterministically route ``tr_glm_pct``% of Sophnet ``glm53`` jobs to TokenRhythm ``glm_tr``."""
    if tr_glm_pct <= 0:
        return jobs
    out: list[tuple[CareProblem, str, str, int]] = []
    for prob, side, ck, si in jobs:
        if ck == "glm53" and ((si * 37 + sum(ord(c) for c in prob.problem_id)) % 100) < tr_glm_pct:
            out.append((prob, side, "glm_tr", si))
        else:
            out.append((prob, side, ck, si))
    return out


def _run_trace_with_fallback(
    prob: CareProblem,
    task_type: str,
    side: str,
    client_key: str,
    sample_idx: int,
    clients: dict[str, _TelemetrySSEClient],
    model_names: dict[str, str],
    *,
    max_tokens: int,
    max_drop_retries: int = 1,
    max_reasoning_chars: int | None = None,
) -> dict[str, Any]:
    """Generate one trace with AigcPro throttle, Sophnet primary/fallback, and post-SO split routing."""
    fb_base = "ds_soph" if side == "deepseek" else ("glm53" if side == "glm53" else client_key)
    tr_fb = "ds_tr" if side == "deepseek" else ("glm_tr" if side == "glm53" else None)
    aigc_fb = "ds_aigc" if side == "deepseek" else ("glm_aigc" if side == "glm53" else None)
    soph_available = fb_base in clients
    tried: set[str] = set()

    def _call(ck: str, retries: int) -> dict[str, Any]:
        tried.add(ck)
        if ck in ("ds_aigc", "glm_aigc"):
            with _AIGCPRO_SEM:
                return _generate_task_trace(
                    prob, task_type, model_names[ck], side, sample_idx, clients[ck],
                    max_tokens=max_tokens, max_drop_retries=(0 if soph_available else retries),
                    max_reasoning_chars=max_reasoning_chars,
                )
        return _generate_task_trace(
            prob, task_type, model_names[ck], side, sample_idx, clients[ck],
            max_tokens=max_tokens, max_drop_retries=retries,
            max_reasoning_chars=max_reasoning_chars,
        )

    tr: dict[str, Any] | None = None
    if soph_available or client_key in ("ds_tr", "glm_tr"):
        if client_key in clients:
            tr = _call(client_key, max_drop_retries)
            if tr.get("ok"):
                return tr
        if client_key in ("ds_aigc", "glm_aigc", "ds_tr", "glm_tr") and soph_available and fb_base not in tried:
            tr = _call(fb_base, max_drop_retries)
            if tr.get("ok"):
                return tr

    exhausted = tr is not None and str(tr.get("finish_reason") or "") == "all_keys_exhausted"
    if (not soph_available) or exhausted:
        # Post-SO split routing: DeepSeek -> API_KEY_GUO first (fallback JIYUAN); glm-5.3 -> JIYUAN first (fallback GUO).
        post_order = (aigc_fb, tr_fb) if side == "deepseek" else (tr_fb, aigc_fb)
        for nxt in post_order:
            if not nxt or nxt not in clients or nxt in tried:
                continue
            tr = _call(nxt, max_drop_retries)
            if tr.get("ok"):
                return tr

    assert tr is not None
    return tr


def _execute_jobs_incremental(
    label: str,
    jobs: list[tuple[CareProblem, str, str, int]],
    *,
    task_type: str,
    tr_path: Path,
    tr_map: dict[str, dict[str, Any]],
    clients: dict[str, _TelemetrySSEClient],
    model_names: dict[str, str],
    workers: int,
    max_tokens: int,
    max_reasoning_chars: int | None,
) -> list[dict[str, Any]]:
    """Run trace jobs concurrently and flush ``tr_map`` to ``tr_path`` incrementally."""
    if not jobs:
        return []
    lock = threading.Lock()
    t0 = time.perf_counter()
    done_rows: list[dict[str, Any]] = []
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(
                _run_trace_with_fallback,
                p,
                task_type,
                sd,
                ck,
                si,
                clients,
                model_names,
                max_tokens=max_tokens,
                max_drop_retries=1,
                max_reasoning_chars=max_reasoning_chars,
            )
            for p, sd, ck, si in jobs
        ]
        for fut in as_completed(futs):
            tr = fut.result()
            done_rows.append(tr)
            with lock:
                tr_map[str(tr["trace_key"])] = tr
                completed += 1
                if completed % 24 == 0 or completed == len(jobs):
                    write_jsonl(tr_path, list(tr_map.values()))
                    print(f"  [{label}] {completed}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    write_jsonl(tr_path, list(tr_map.values()))
    return done_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="WP-17 Stage 2 / T9 live collection and scoring.")
    parser.add_argument("--cohort", default="all", help="Cohort name, 'k32', or 'all'")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--skip-prm", action="store_true")
    parser.add_argument("--export-alt-bundle", action="store_true")
    parser.add_argument("--rescore-hotpot-verifier", action="store_true")
    parser.add_argument("--use-krag-bu", action="store_true", help="Route primary models via krag.cn BU key")
    parser.add_argument("--use-reserve-so", action="store_true", help="Include reserve SO_11 key in active pool immediately")
    parser.add_argument("--aigcpro-concurrency", type=int, default=3, help="Max concurrent API_KEY_GUO slots")
    parser.add_argument("--socket-timeout", type=float, default=240.0, help="Per-read SSE socket timeout in seconds")
    parser.add_argument("--max-reasoning-chars", type=int, default=-1, help="SSE client-side reasoning char cap (<0 auto, 0 disables)")
    parser.add_argument("--pilot-n", type=int, default=20, help="Fresh-cohort preflight problem count (0 disables)")
    parser.add_argument("--skip-pilot-gate", action="store_true", help="Bypass fresh-cohort pilot preflight gate")
    parser.add_argument("--tr-glm-pct", type=int, default=0, help="Pct of Sophnet glm53 jobs split to TokenRhythm JIYUAN in parallel")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    global _AIGCPRO_SEM
    _AIGCPRO_SEM = threading.Semaphore(max(1, int(args.aigcpro_concurrency)))

    if not LOCK_PATH.is_file() or not (STAGE2_DATA_DIR / "stage2_datasets_manifest.json").is_file():
        raise PermissionError("T5 lock and Stage 2 datasets must exist before Stage 2 collection.")
    manifest = json.loads((STAGE2_DATA_DIR / "stage2_datasets_manifest.json").read_text(encoding="utf-8"))

    if args.dry_run:
        print(f"[wp17-s2-collect] DRY RUN OK: datasets={list(manifest['datasets'].keys())}", flush=True)
        return

    use_bu = bool(args.use_krag_bu)
    so_override: tuple[str, ...] | None = None
    soph_active = use_bu
    tr_probe = probe_active_tokenrhythm_keys()
    print(f"[wp17-s2-collect] TokenRhythm JIYUAN probe: {tr_probe['details']}", flush=True)
    if not use_bu:
        probe = probe_active_sophnet_keys()
        print(f"[wp17-s2-collect] Sophnet probe: {probe['details']}", flush=True)
        soph_active = bool(probe["active"])
        if not soph_active and not tr_probe["active"]:
            raise RuntimeError(f"No active HTTP 200 Sophnet or TokenRhythm JIYUAN keys found: {probe['details']} / {tr_probe['details']}")
        if not soph_active:
            print(
                f"[wp17-s2-collect] ALERT: All Sophnet SO_1..SO_11 exhausted — DeepSeek via API_KEY_GUO, glm-5.3 via JIYUAN {tr_probe['active']}!",
                flush=True,
            )
        else:
            if args.use_reserve_so:
                so_override = tuple(probe["active"])
                print(f"[wp17-s2-collect] Using all {len(probe['active'])} keys {probe['active']} (reserve included).", flush=True)
            else:
                reserve_key = "SO_11" if "SO_11" in probe["active"] else "SO_10"
                non_reserve = [k for k in probe["active"] if k != reserve_key]
                if non_reserve:
                    so_override = tuple(non_reserve)
                    if reserve_key in probe["active"]:
                        print(f"[wp17-s2-collect] Using {len(non_reserve)} keys {non_reserve}; holding {reserve_key} in reserve.", flush=True)
                else:
                    so_override = tuple(probe["active"])
                    print(f"[wp17-s2-collect] ALERT: Earlier keys exhausted — now activating {reserve_key}!", flush=True)
    prov = configure_wp17_providers(
        timeout_s=720.0,
        socket_timeout_s=float(args.socket_timeout),
        use_krag_bu=use_bu,
        so_keys_override=so_override,
        tr_keys_override=tuple(tr_probe["active"]) if tr_probe["active"] else None,
    )
    print(f"[wp17-s2-collect] Providers active: {prov}", flush=True)

    clients: dict[str, _TelemetrySSEClient] = {}
    if soph_active:
        clients.update(
            {
                "ds_soph": _TelemetrySSEClient(model="DeepSeek-V4.1-Flash-1017"),
                "qwen36": _TelemetrySSEClient(model="Qwen3.6-35B-A3B"),
                "qwen3_8": _TelemetrySSEClient(model="qwen3.8-flash"),
                "qwen35": _TelemetrySSEClient(model="Qwen3.5-35B-A3B"),
                "glm53": _TelemetrySSEClient(model="glm-5.3-flash"),
                "minimax31": _TelemetrySSEClient(model="MiniMax-M3.1-Flash"),
            }
        )
    if prov.get("aigcpro"):
        clients["ds_aigc"] = _TelemetrySSEClient(model="deepseek-v4.1-flash")
        clients["glm_aigc"] = _TelemetrySSEClient(model="glm-5.3-flash-aigc")
    if tr_probe["active"]:
        clients["ds_tr"] = _TelemetrySSEClient(model="deepseek-v4.1-tokenrhythm")
        clients["glm_tr"] = _TelemetrySSEClient(model="glm-5.3-tokenrhythm")

    model_names = {
        "ds_soph": "DeepSeek-V4.1-Flash-1017",
        "ds_aigc": "deepseek-v4.1-flash",
        "ds_tr": "deepseek-v4.1-tokenrhythm",
        "qwen36": "Qwen3.6-35B-A3B",
        "qwen3_8": "qwen3.8-flash",
        "qwen35": "Qwen3.5-35B-A3B",
        "glm53": "glm-5.3-flash",
        "glm_aigc": "glm-5.3-flash",
        "glm_tr": "glm-5.3-tokenrhythm",
        "minimax31": "MiniMax-M3.1-Flash",
    }

    prm_client: _SafeHttpPrmClient | None = None
    if not args.skip_prm:
        prm_url, prm_tok = resolve_prm_endpoint()
        prm_client = _SafeHttpPrmClient(prm_url, auth_token=prm_tok, timeout_s=90.0)
        for h_try in range(4):
            try:
                print(f"[wp17-s2-collect] PRM health: {prm_client.check_health().get('gpu')}", flush=True)
                break
            except Exception as exc:
                if h_try == 3:
                    raise
                print(f"  [prm-health retry {h_try+1}] {exc}", flush=True)
                time.sleep(2.0)

    rng = random.Random(42)
    run_names = list(COHORT_SAMPLERS.keys()) if args.cohort == "all" else ([] if args.cohort == "k32" else [args.cohort])
    for ds_name in run_names:
        cfg = COHORT_SAMPLERS[ds_name]
        probs = _load_cohort_problems(manifest["datasets"][ds_name], ds_name, cfg["task_type"])
        c_dir = STAGE2_TRACES_DIR / ds_name
        tr_path = c_dir / "traces_k8.jsonl"
        existing = load_jsonl(tr_path)
        tr_map = {str(r["trace_key"]): r for r in existing}
        done_tks = {str(r["trace_key"]) for r in existing if r.get("ok") and not r.get("is_parse_or_exec_empty")}

        all_jobs = _make_jobs_for_cohort(probs, cfg["mode"], start_s_idx=0, end_s_idx=cfg["k_max"])
        if tr_probe["active"] and args.tr_glm_pct > 0:
            all_jobs = _apply_parallel_tr_glm_split(all_jobs, tr_glm_pct=args.tr_glm_pct)
        max_tok = 12288 if cfg["task_type"] == "open_qa" else (16384 if cfg["task_type"] == "science_mcq" else 28672)
        r_cap = resolve_max_reasoning_chars(max_tok, args.max_reasoning_chars)

        if not done_tks and args.pilot_n > 0 and not args.skip_pilot_gate:
            pilot_probs = probs[: min(int(args.pilot_n), len(probs))]
            pilot_pids = {p.problem_id for p in pilot_probs}
            pilot_jobs = [j for j in all_jobs if j[0].problem_id in pilot_pids and j[3] == 0]
            pilot_traces = _execute_jobs_incremental(
                f"{ds_name}:pilot",
                pilot_jobs,
                task_type=cfg["task_type"],
                tr_path=tr_path,
                tr_map=tr_map,
                clients=clients,
                model_names=model_names,
                workers=args.workers,
                max_tokens=max_tok,
                max_reasoning_chars=r_cap,
            )
            gate = evaluate_pilot_preflight(
                ds_name, cfg["task_type"], pilot_probs, pilot_traces, max_tokens=max_tok,
            )
            print(f"[wp17-s2-pilot:{ds_name}] {json.dumps(gate)}", flush=True)
            if not gate["passed"]:
                raise RuntimeError(f"Pilot preflight gate failed for {ds_name}: {gate['reasons']}")
            done_tks.update(str(r["trace_key"]) for r in pilot_traces if r.get("ok") and not r.get("is_parse_or_exec_empty"))

        pending_jobs = [j for j in all_jobs if f"{j[1]}|{j[0].problem_id}|{j[3]}" not in done_tks]
        rng.shuffle(pending_jobs)
        print(f"[wp17-s2-collect:{ds_name}] Pending={len(pending_jobs)}/{len(all_jobs)} (done={len(done_tks)})", flush=True)
        _execute_jobs_incremental(
            ds_name,
            pending_jobs,
            task_type=cfg["task_type"],
            tr_path=tr_path,
            tr_map=tr_map,
            clients=clients,
            model_names=model_names,
            workers=args.workers,
            max_tokens=max_tok,
            max_reasoning_chars=r_cap,
        )

        if ds_name == "Open_MultiHop_QA_Hotpot":
            score_general_qa_verifier(
                probs,
                clients["ds_soph"],
                workers=args.workers,
                force_rescore=args.rescore_hotpot_verifier,
            )
        elif prm_client is not None:
            score_qwen_prm_for_cohort(ds_name, probs, prm_client)

        if ds_name == "Math_Omni_Disjoint" and args.export_alt_bundle:
            export_alt_prm_bundle(probs)

    if args.cohort in ("all", "k32"):
        k32_ids = set(manifest["k32_extension_ids"]["high_roi_hard_math"]) | set(manifest["k32_extension_ids"]["low_roi_easy_math"])
        m_probs = [p for p in _load_cohort_problems(manifest["datasets"]["Math_Omni_Disjoint"], "Math_Omni_Disjoint", "math") if p.problem_id in k32_ids]
        c_dir = STAGE2_TRACES_DIR / "K32_Extension"
        tr_path = c_dir / "traces_k32.jsonl"
        existing = load_jsonl(tr_path)
        tr_map = {str(r["trace_key"]): r for r in existing}
        done_tks = {str(r["trace_key"]) for r in existing if r.get("ok") and not r.get("is_parse_or_exec_empty")}
        k32_jobs = _make_jobs_for_cohort(m_probs, "het_ds_glm53", start_s_idx=8, end_s_idx=32)
        if tr_probe["active"] and args.tr_glm_pct > 0:
            k32_jobs = _apply_parallel_tr_glm_split(k32_jobs, tr_glm_pct=args.tr_glm_pct)
        pending = [j for j in k32_jobs if f"{j[1]}|{j[0].problem_id}|{j[3]}" not in done_tks]
        rng.shuffle(pending)
        print(f"[wp17-s2-collect:K32_Extension] Pending={len(pending)}/{len(k32_jobs)}", flush=True)
        _execute_jobs_incremental(
            "K32",
            pending,
            task_type="math",
            tr_path=tr_path,
            tr_map=tr_map,
            clients=clients,
            model_names=model_names,
            workers=args.workers,
            max_tokens=28672,
            max_reasoning_chars=resolve_max_reasoning_chars(28672, args.max_reasoning_chars),
        )
        if prm_client is not None:
            score_qwen_prm_for_cohort("K32_Extension", m_probs, prm_client)


if __name__ == "__main__":
    main()
