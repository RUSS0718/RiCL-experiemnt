"""1:1 reproduction of CISC (ACL 2025, taubenfeld/CISC) + shared CoT pool for SC/CISC/RISC."""

from __future__ import annotations

import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..evaluation.answer import extract_final_answer
from .api_client import BaselineChatClient, UsageLedger
from .qwen_tir import _cluster_equivalent_answers

# Exact MATH_COT_PROMPT from mjdddol/agreement-is-not-truth/code/src/llm/prompts.py
MATH_COT_PROMPT = (
    "Solve the following math problem step by step. Put your final answer in \\boxed{{...}}.\n\n"
    "Problem: {question}\n\n"
    "Solution:"
)

# Exact ConfidenceExtractionType.HUNDRED prompt from taubenfeld/CISC/src/confidence_extraction.py
CISC_HUNDRED_PROMPT = (
    "Now I will rate my confidence in the proposed answer on a scale of 0-100.\n"
    "Proposed confidence: ("
)


def build_math_cot_prompt(problem: str) -> str:
    return MATH_COT_PROMPT.format(question=problem.strip())


def parse_verbal_confidence_hundred(text: str | None) -> float | None:
    """Parse 0-100 verbalized confidence without mistaking echoed math answers for the rating."""
    if not text or not text.strip():
        return None
    raw = text.strip()
    # 1. Leading bare number / parens / bold rating on line 1 (e.g., "**95**", "92)", "93/100")
    first_line = raw.splitlines()[0].strip()
    m_lead = re.match(r"^\s*\(?[*_]*(\d{1,3}(?:\.\d+)?)[*_]*\s*(?:/\s*100|\)|%|$)", first_line)
    if m_lead:
        val = float(m_lead.group(1))
        if 0.0 <= val <= 100.0:
            return val
    # 1b. Standalone rating line in first 4 non-empty lines (e.g. "...at:\n\n**92**\n\n...")
    for ln in [s.strip() for s in raw.splitlines() if s.strip()][:4]:
        m_standalone = re.match(r"^\s*\(?[*_]*(\d{1,3}(?:\.\d+)?)[*_]*\s*(?:/\s*100|\)|%|\.)?\s*$", ln)
        if m_standalone:
            val = float(m_standalone.group(1))
            if 0.0 <= val <= 100.0:
                return val
    # 2. Explicit `confidence ...: <num>` or `<num>/100` / `<num>%`
    m_exp = re.search(
        r"(?i)(?:proposed\s+confidence|confidence(?:\s+(?:score|rating|level))?)\s*[:=\-]*\s*\(?[*_]*(\d{1,3}(?:\.\d+)?)[*_]*\s*(?:/\s*100|\)|%)?",
        raw,
    )
    if m_exp:
        val = float(m_exp.group(1))
        if 0.0 <= val <= 100.0:
            return val
    m_frac = re.search(r"(\d{1,3}(?:\.\d+)?)\s*(?:/\s*100|%)", raw)
    if m_frac:
        val = float(m_frac.group(1))
        if 0.0 <= val <= 100.0:
            return val
    # 3. Last number in first line (handles e.g. "...answer of **23** as very high: **95**.")
    nums = [float(x) for x in re.findall(r"\b(\d{1,3}(?:\.\d+)?)\b", first_line)]
    valid_nums = [v for v in nums if 0.0 <= v <= 100.0]
    if valid_nums:
        return valid_nums[-1]
    return None


def sample_cot_pool(
    problem: str,
    client: BaselineChatClient,
    *,
    k: int = 8,
    max_tokens: int = 32768,
    temperature: float = 0.7,
    top_p: float = 0.95,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Generate K independent CoT traces at full max_tokens (shared CRN pool for SC, CISC, and RISC)."""
    prompt = build_math_cot_prompt(problem)

    def _run_one(idx: int) -> tuple[int, UsageLedger, dict[str, Any]]:
        sub_ledger = UsageLedger()
        sub_client = client.fork(ledger=sub_ledger)
        reply = sub_client.complete_messages(
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            action=f"cot_pool_k{idx + 1}",
        )
        text = (reply.text or "").strip()
        truncated = reply.finish_reason == "length"
        ans = None if truncated else extract_final_answer(text)
        if ans is None and text:
            # Allow boxed extraction if finish_reason=='length' happened right after \boxed{...}
            ans = extract_final_answer(text)
        trace = {
            "idx": idx + 1,
            "text": text,
            "answer": ans,
            "truncated": truncated,
            "finish_reason": reply.finish_reason,
            "input_tokens": sub_ledger.input_tokens,
            "output_tokens": sub_ledger.output_tokens,
            "reasoning_tokens": sub_ledger.reasoning_tokens,
            "total_tokens": sub_ledger.total_tokens,
        }
        return idx, sub_ledger, trace

    if concurrency > 1 and k > 1:
        with ThreadPoolExecutor(max_workers=min(concurrency, k)) as ex:
            results = list(ex.map(_run_one, range(k)))
    else:
        results = [_run_one(idx) for idx in range(k)]
    results.sort(key=lambda pair: pair[0])

    traces: list[dict[str, Any]] = []
    for _, sub_ledger, trace in results:
        client.ledger.input_tokens += sub_ledger.input_tokens
        client.ledger.output_tokens += sub_ledger.output_tokens
        client.ledger.reasoning_tokens += sub_ledger.reasoning_tokens
        client.ledger.total_tokens += sub_ledger.total_tokens
        client.ledger.api_calls += sub_ledger.api_calls
        client.ledger.wall_time_s += sub_ledger.wall_time_s
        traces.append(trace)

    return {
        "prompt": prompt,
        "k": k,
        "traces": traces,
        "pool_total_tokens": client.ledger.total_tokens,
        "pool_api_calls": client.ledger.api_calls,
    }


def _softmax(nums: list[float], temp: float) -> list[float]:
    if temp <= 0:
        raise ValueError("Temperature must be positive.")
    scaled = [x / temp for x in nums]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def majority_with_conf(
    answers: list[str | None],
    confidences: list[float | None],
    *,
    norm_type: str = "SOFTMAX",
    temp: float = 0.1,
    only_tie_break: bool = False,
) -> tuple[str | None, float]:
    """Exact 1:1 port of `taubenfeld/CISC/src/post_processing/aggregators.py::majority_with_conf`."""
    if len(answers) != len(confidences):
        raise ValueError("answers and confidences must have equal length")

    _, canon_map = _cluster_equivalent_answers(answers)
    filtered: list[tuple[str, float]] = []
    for ans, conf in zip(answers, confidences):
        if isinstance(ans, str) and ans.strip() and conf is not None and not math.isnan(conf):
            filtered.append((canon_map.get(ans.strip(), ans.strip()), float(conf)))
    if not filtered:
        return None, 0.0

    f_answers = [a for a, _ in filtered]
    f_confs = [c for _, c in filtered]

    if only_tie_break:
        top2 = Counter(f_answers).most_common(2)
        if len(top2) == 1 or top2[0][1] > top2[1][1]:
            return top2[0][0], round(top2[0][1] / len(f_answers), 6)

    # Normalize [0, 100] -> [0, 1] if values are on 0-100 scale so softmax temp=0.1 matches paper scale
    if max(f_confs) > 1.0:
        f_confs = [c / 100.0 for c in f_confs]

    norm_u = norm_type.upper()
    if norm_u == "LINEAR":
        mn = min(f_confs)
        weights = [temp * (c - mn) + 1.0 for c in f_confs]
    elif norm_u == "SOFTMAX":
        weights = _softmax(f_confs, temp)
    elif norm_u == "NONE":
        weights = list(f_confs)
    else:
        raise ValueError(f"Unsupported norm_type: {norm_type}")

    weighted_counts: dict[str, float] = {}
    for a, w in zip(f_answers, weights):
        weighted_counts[a] = weighted_counts.get(a, 0.0) + w
    winner, chosen_w = max(weighted_counts.items(), key=lambda kv: kv[1])
    tot_w = sum(weighted_counts.values())
    agg_conf = round(chosen_w / tot_w, 6) if tot_w > 0 else 0.0
    return winner, agg_conf


def run_cisc_from_pool(
    problem: str,
    pool: dict[str, Any],
    client: BaselineChatClient,
    *,
    conf_max_tokens: int = 4096,
    softmax_temp: float = 0.1,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Run 1:1 CISC (ACL 2025) verbalized confidence extraction + weighted aggregation on a CoT pool."""
    prompt = str(pool.get("prompt") or build_math_cot_prompt(problem))
    traces = list(pool.get("traces") or ())

    # Standard unweighted SC baseline on the exact same pool
    raw_answers = [t.get("answer") for t in traces]
    _, canon_map = _cluster_equivalent_answers(raw_answers)
    valid_canon = [
        canon_map.get(str(a).strip(), str(a).strip())
        for a in raw_answers
        if isinstance(a, str) and a.strip()
    ]
    sc_answer: str | None = None
    sc_conf = 0.0
    if valid_canon:
        sc_answer, top_cnt = Counter(valid_canon).most_common(1)[0]
        sc_conf = round(top_cnt / max(1, len(traces)), 6)

    # Extract 0-100 verbalized confidence for each valid trace
    def _extract_one(pair: tuple[int, dict[str, Any]]) -> tuple[int, UsageLedger | None, float | None, dict[str, Any]]:
        idx, tr = pair
        ans = tr.get("answer")
        tr_text = str(tr.get("text") or "")
        if not isinstance(ans, str) or not ans.strip() or not tr_text:
            return idx, None, None, {"idx": idx + 1, "answer": ans, "verbal_conf": None, "skipped": True}
        sub_ledger = UsageLedger()
        sub_client = client.fork(ledger=sub_ledger)
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": tr_text},
            {"role": "user", "content": CISC_HUNDRED_PROMPT},
        ]
        rep = sub_client.complete_messages(
            messages,
            max_tokens=conf_max_tokens,
            temperature=0.0,
            reasoning_effort="low",
            action=f"cisc_conf_k{idx + 1}",
        )
        v_conf = parse_verbal_confidence_hundred(rep.text)
        client.emit({
            "event": "cisc_conf_extracted",
            "idx": idx + 1,
            "answer": ans,
            "verbal_conf": v_conf,
            "raw_excerpt": (rep.text or "")[:120],
        })
        detail = {
            "idx": idx + 1,
            "answer": ans,
            "verbal_conf": v_conf,
            "raw_excerpt": (rep.text or "")[:120],
            "skipped": False,
        }
        return idx, sub_ledger, v_conf, detail

    if concurrency > 1 and len(traces) > 1:
        with ThreadPoolExecutor(max_workers=min(concurrency, len(traces))) as ex:
            ext_results = list(ex.map(_extract_one, enumerate(traces)))
    else:
        ext_results = [_extract_one((idx, tr)) for idx, tr in enumerate(traces)]
    ext_results.sort(key=lambda item: item[0])

    confidences: list[float | None] = []
    conf_details: list[dict[str, Any]] = []
    for _, sub_ledger, v_conf, detail in ext_results:
        if sub_ledger is not None:
            client.ledger.input_tokens += sub_ledger.input_tokens
            client.ledger.output_tokens += sub_ledger.output_tokens
            client.ledger.reasoning_tokens += sub_ledger.reasoning_tokens
            client.ledger.total_tokens += sub_ledger.total_tokens
            client.ledger.api_calls += sub_ledger.api_calls
            client.ledger.wall_time_s += sub_ledger.wall_time_s
        confidences.append(v_conf)
        conf_details.append(detail)

    cisc_answer, cisc_conf = majority_with_conf(
        raw_answers,
        confidences,
        norm_type="SOFTMAX",
        temp=softmax_temp,
        only_tie_break=False,
    )
    # Fallback to SC if all verbal confidence parses failed
    if cisc_answer is None and sc_answer is not None:
        cisc_answer, cisc_conf = sc_answer, sc_conf

    linear_answer, linear_conf = majority_with_conf(
        raw_answers, confidences, norm_type="LINEAR", temp=1.0, only_tie_break=False,
    )
    flipped_vs_sc = bool(
        cisc_answer is not None and sc_answer is not None and canon_map.get(cisc_answer, cisc_answer) != sc_answer
    )
    valid_conf_cnt = sum(1 for d in conf_details if not d["skipped"] and d["verbal_conf"] is not None)
    attempted_conf_cnt = sum(1 for d in conf_details if not d["skipped"])

    pool_tokens = int(pool.get("pool_total_tokens") or 0)
    pool_calls = int(pool.get("pool_api_calls") or 0)
    return {
        "method": "CISC",
        "final_answer": cisc_answer,
        "confidence": cisc_conf,
        "sc_answer": sc_answer,
        "sc_confidence": sc_conf,
        "linear_answer": linear_answer,
        "linear_confidence": linear_conf,
        "flipped_vs_sc": flipped_vs_sc,
        "valid_conf_count": valid_conf_cnt,
        "attempted_conf_count": attempted_conf_cnt,
        "conf_details": conf_details,
        "aux_tokens": client.ledger.total_tokens,
        "total_tokens": pool_tokens + client.ledger.total_tokens,
        "api_calls": pool_calls + client.ledger.api_calls,
        "wall_time_s": round(client.ledger.wall_time_s, 3),
    }
