"""1:1 reproduction of Qwen2.5-Math TIR-SC (QwenLM/Qwen2.5-Math evaluation/math_eval.py)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..motivation_v5.grading import are_equivalent, normalize_answer_format
from ..track1 import evaluate_output, format_boxed_answer
from .api_client import BaselineChatClient, UsageLedger
from .tora import TORA_GUIDELINES, run_repl_rollout


def build_qwen_tir_prompt(problem: str) -> str:
    """Build exact Qwen2.5-Math `tool-integrated` zero-shot prompt (`num_shots=0`)."""
    return (
        f"{TORA_GUIDELINES}\n"
        "Here are some examples you may refer to:\n\n"
        "---\n\n"
        f"Question: {problem.strip()}\n\n"
        "Solution:"
    )


def _cluster_equivalent_answers(answers: list[str | None]) -> tuple[list[str], dict[str, str]]:
    """Group symbolically equivalent answers using one unified normalization & equivalence rule."""
    canon_list: list[str] = []
    mapping: dict[str, str] = {}
    for raw in answers:
        if not isinstance(raw, str) or not raw.strip():
            continue
        raw_clean = raw.strip()
        clean = normalize_answer_format(raw_clean) or raw_clean
        if clean in mapping:
            mapping.setdefault(raw_clean, mapping[clean])
            continue
        matched: str | None = None
        for rep in canon_list:
            if clean == rep or are_equivalent(clean, rep):
                matched = rep
                break
            try:
                if evaluate_output(format_boxed_answer(clean), rep)["status"] == "correct":
                    matched = rep
                    break
            except (SyntaxError, TypeError, ValueError, ZeroDivisionError):
                continue
        if matched is None:
            canon_list.append(clean)
            mapping[clean] = clean
            mapping[raw_clean] = clean
        else:
            mapping[clean] = matched
            mapping[raw_clean] = matched
    return canon_list, mapping


def run_qwen_tir_sc(
    problem: str,
    client: BaselineChatClient,
    *,
    n_sampling: int = 5,
    max_func_call: int = 4,
    max_tokens: int = 32768,
    temperature: float = 0.6,
    top_p: float = 0.95,
    timeout_s: float = 10.0,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Run 1:1 Qwen2.5-Math multi-turn TIR with Self-Consistency (K rollouts, max_func_call=4)."""
    prompt = build_qwen_tir_prompt(problem)

    def _run_one(idx: int) -> tuple[int, UsageLedger, dict[str, Any]]:
        sub_ledger = UsageLedger()
        sub_client = client.fork(ledger=sub_ledger)
        res = run_repl_rollout(
            prompt,
            sub_client,
            action_prefix=f"qwen_tir_r{idx + 1}",
            max_func_call=max_func_call,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            timeout_s=timeout_s,
        )
        res["rollout_idx"] = idx + 1
        return idx, sub_ledger, res

    if concurrency > 1 and n_sampling > 1:
        with ThreadPoolExecutor(max_workers=min(concurrency, n_sampling)) as ex:
            results = list(ex.map(_run_one, range(n_sampling)))
    else:
        results = [_run_one(idx) for idx in range(n_sampling)]
    results.sort(key=lambda pair: pair[0])

    rollouts: list[dict[str, Any]] = []
    raw_answers: list[str | None] = []
    total_exec = 0
    total_exec_ok = 0
    multi_turn_fixed = 0

    for _, sub_ledger, res in results:
        client.ledger.input_tokens += sub_ledger.input_tokens
        client.ledger.output_tokens += sub_ledger.output_tokens
        client.ledger.reasoning_tokens += sub_ledger.reasoning_tokens
        client.ledger.total_tokens += sub_ledger.total_tokens
        client.ledger.api_calls += sub_ledger.api_calls
        client.ledger.wall_time_s += sub_ledger.wall_time_s
        client.ledger.actions.extend(sub_ledger.actions)

        rollouts.append(res)
        raw_answers.append(res["final_answer"])
        total_exec += int(res["exec_count"])
        total_exec_ok += int(res["exec_ok_count"])
        if res.get("saw_error_then_fixed"):
            multi_turn_fixed += 1

    _, canon_map = _cluster_equivalent_answers(raw_answers)

    # 1. Standard majority vote across valid rollout answers
    sc_counts: dict[str, int] = {}
    exec_counts: dict[str, float] = {}
    n_valid = 0
    for r in rollouts:
        ans = r["final_answer"]
        if not isinstance(ans, str) or not ans.strip():
            continue
        c_ans = canon_map.get(ans.strip(), ans.strip())
        n_valid += 1
        sc_counts[c_ans] = sc_counts.get(c_ans, 0) + 1
        weight = 1.0 if r["exec_ok_count"] > 0 else 0.25
        exec_counts[c_ans] = exec_counts.get(c_ans, 0.0) + weight

    final_answer: str | None = None
    confidence = 0.0
    if sc_counts:
        final_answer, top_cnt = max(sc_counts.items(), key=lambda kv: kv[1])
        confidence = round(top_cnt / max(1, n_sampling), 6)

    exec_weighted_answer: str | None = None
    exec_confidence = 0.0
    if exec_counts:
        exec_weighted_answer, top_w = max(exec_counts.items(), key=lambda kv: kv[1])
        tot_w = sum(exec_counts.values())
        exec_confidence = round(top_w / tot_w, 6) if tot_w > 0 else 0.0

    return {
        "method": "Qwen2.5-Math-TIR-SC",
        "final_answer": final_answer,
        "confidence": confidence,
        "exec_weighted_answer": exec_weighted_answer,
        "exec_confidence": exec_confidence,
        "n_sampling": n_sampling,
        "n_valid": n_valid,
        "total_exec": total_exec,
        "total_exec_ok": total_exec_ok,
        "multi_turn_fixed": multi_turn_fixed,
        "rollouts": rollouts,
        "total_tokens": client.ledger.total_tokens,
        "input_tokens": client.ledger.input_tokens,
        "output_tokens": client.ledger.output_tokens,
        "reasoning_tokens": client.ledger.reasoning_tokens,
        "api_calls": client.ledger.api_calls,
        "wall_time_s": round(client.ledger.wall_time_s, 3),
    }
