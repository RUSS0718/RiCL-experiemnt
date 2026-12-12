"""Golden trajectory pool collector: native 32k K=16 traces + CISC confidence + RISC verifier scores."""

from __future__ import annotations

import json
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ricl_experiment.baselines.cisc import (
    CISC_HUNDRED_PROMPT,
    build_math_cot_prompt,
    parse_verbal_confidence_hundred,
)
from ricl_experiment.baselines.qwen_tir import _cluster_equivalent_answers
from ricl_experiment.baselines.risc import RISC_VERIFY_PROMPT, parse_yes
from ricl_experiment.evaluation.answer import extract_final_answer
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError
from ricl_experiment.motivation_v5.grading import is_answer_correct, normalize_answer_format

from .client_pool import CARE_MODELS, CareSSEClient
from .datasets import CareProblem


def normalize_care_answer(ans: str | None) -> str | None:
    """Clean braced thousands commas, leading single-letter assignments, and trailing LaTeX unit text."""
    if not ans or not str(ans).strip():
        return None
    return normalize_answer_format(str(ans)) or None


def _model_dir(out_dir: Path, model: str) -> Path:
    d = out_dir / "pools" / model.replace(".", "_")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_keyed_jsonl(path: Path, key_fn: Any) -> dict[tuple[Any, ...], dict[str, Any]]:
    data: dict[tuple[Any, ...], dict[str, Any]] = {}
    if not path.exists():
        return data
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                data[key_fn(rec)] = rec
    return data


def collect_traces(
    model: str,
    problems: list[CareProblem],
    out_dir: Path,
    *,
    k: int = 16,
    max_tokens: int = 32768,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_workers: int = 6,
) -> list[dict[str, Any]]:
    """Collect K independent native-thinking 32k traces per problem with atomic JSONL resume."""
    mdir = _model_dir(out_dir, model)
    t_path = mdir / "traces.jsonl"
    existing = _load_keyed_jsonl(t_path, lambda r: (r["problem_id"], int(r["sample_idx"])))

    todo: list[tuple[CareProblem, int]] = [
        (p, s_idx)
        for p in problems
        for s_idx in range(k)
        if (p.problem_id, s_idx) not in existing
    ]
    if not todo:
        return [existing[(p.problem_id, s_idx)] for p in problems for s_idx in range(k) if (p.problem_id, s_idx) in existing]

    client = CareSSEClient(model=model)
    lock = threading.Lock()
    done_cnt = len(problems) * k - len(todo)
    total_cnt = len(problems) * k

    def _one(item: tuple[CareProblem, int]) -> dict[str, Any]:
        prob, s_idx = item
        prompt = build_math_cot_prompt(prob.problem)
        text, r_text, rec = client.complete_messages(
            [{"role": "user", "content": prompt}],
            role=f"care_k{s_idx}",
            max_output_tokens=max_tokens,
            reasoning_effort="high",
            temperature=temperature,
            top_p=top_p,
        )
        ans_raw = extract_final_answer(text if rec.ok and text else None)
        ans = normalize_care_answer(ans_raw) if (ans_raw is not None and rec.ok) else None
        is_trunc = bool(rec.ok and rec.finish_reason == "length")
        is_err = (not rec.ok) or ((not is_trunc) and (ans is None))
        correct = bool(ans and is_answer_correct(prob.problem_id, ans, prob.reference_answer))
        comp_tokens = max(0, int(rec.output_tokens) - int(rec.reasoning_tokens))
        return {
            "problem_id": prob.problem_id,
            "question_group_id": prob.question_group_id,
            "source": prob.source,
            "difficulty_tag": prob.difficulty_tag,
            "split": prob.split,
            "model": model,
            "sample_idx": s_idx,
            "prompt_tokens": int(rec.prompt_tokens),
            "reasoning_tokens": int(rec.reasoning_tokens),
            "output_tokens": int(rec.output_tokens),
            "completion_tokens": comp_tokens,
            "total_tokens": int(rec.total_tokens),
            "finish_reason": rec.finish_reason,
            "is_length_truncated": is_trunc,
            "is_parse_or_exec_empty": is_err,
            "extracted_answer": ans,
            "correct": correct,
            "response_text": text,
            "reasoning_chars": len(r_text),
            "latency_s": rec.latency_s,
            "key_env": rec.key_env,
            "ok": rec.ok,
            "error": rec.error,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_one, it): it for it in todo}
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except AllKeysExhaustedError as exc:
                print(f"[care-traces] {model} halted on key exhaustion: {exc}", flush=True)
                break
            if not rec.get("ok"):
                print(
                    f"[care-traces] {model} SKIP failed {rec['problem_id']} s={rec['sample_idx']} err={rec.get('error')}",
                    flush=True,
                )
                continue
            key = (rec["problem_id"], int(rec["sample_idx"]))
            existing[key] = rec
            with lock:
                done_cnt += 1
                with t_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(
                    f"[care-traces] {model} {done_cnt}/{total_cnt} {rec['problem_id']} "
                    f"s={rec['sample_idx']} fr={rec['finish_reason']} out={rec['output_tokens']} "
                    f"reas={rec['reasoning_tokens']} trunc={rec['is_length_truncated']} "
                    f"err={rec['is_parse_or_exec_empty']} ok={rec['correct']} key={rec['key_env']}",
                    flush=True,
                )

    return [existing[(p.problem_id, s_idx)] for p in problems for s_idx in range(k) if (p.problem_id, s_idx) in existing]


def collect_cisc_conf(
    model: str,
    problems: list[CareProblem],
    out_dir: Path,
    *,
    k: int = 16,
    max_workers: int = 6,
) -> list[dict[str, Any]]:
    """Collect 1:1 CISC 0-100 verbalized confidence for all surviving traces with answers."""
    mdir = _model_dir(out_dir, model)
    t_path = mdir / "traces.jsonl"
    c_path = mdir / "cisc_conf.jsonl"
    traces = _load_keyed_jsonl(t_path, lambda r: (r["problem_id"], int(r["sample_idx"])))
    existing = _load_keyed_jsonl(c_path, lambda r: (r["problem_id"], int(r["sample_idx"])))
    prob_map = {p.problem_id: p for p in problems}

    todo = [
        traces[(p.problem_id, s_idx)]
        for p in problems
        for s_idx in range(k)
        if (p.problem_id, s_idx) in traces
        and not existing.get((p.problem_id, s_idx), {}).get("parsed_ok")
        and traces[(p.problem_id, s_idx)].get("extracted_answer")
        and traces[(p.problem_id, s_idx)].get("response_text")
    ]
    if todo:
        client = CareSSEClient(model=model)
        lock = threading.Lock()
        done_cnt = sum(1 for v in existing.values() if v.get("parsed_ok"))
        total_cnt = done_cnt + len(todo)
        cisc_effort = "low" if model == "glm-5.3-flash" else "none"
        cisc_max_tok = 2048 if model == "glm-5.3-flash" else 1024

        def _one(tr: dict[str, Any]) -> dict[str, Any]:
            prob = prob_map[tr["problem_id"]]
            prompt = build_math_cot_prompt(prob.problem)
            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": str(tr["response_text"])},
                {"role": "user", "content": CISC_HUNDRED_PROMPT},
            ]
            txt, _, rec = client.complete_messages(
                messages,
                role=f"cisc_conf_k{tr['sample_idx']}",
                max_output_tokens=cisc_max_tok,
                reasoning_effort=cisc_effort,
                temperature=0.0,
                top_p=1.0,
            )
            v_conf = parse_verbal_confidence_hundred(txt if rec.ok else None)
            return {
                "problem_id": tr["problem_id"],
                "sample_idx": int(tr["sample_idx"]),
                "model": model,
                "verbal_conf": v_conf,
                "parsed_ok": v_conf is not None,
                "total_tokens": int(rec.total_tokens),
                "raw_excerpt": txt[:160],
                "ok": rec.ok,
            }

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_one, tr): tr for tr in todo}
            for fut in as_completed(futs):
                try:
                    rec = fut.result()
                except AllKeysExhaustedError as exc:
                    print(f"[care-cisc] {model} halted on key exhaustion: {exc}", flush=True)
                    break
                existing[(rec["problem_id"], rec["sample_idx"])] = rec
                with lock:
                    done_cnt += 1
                    with c_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if done_cnt % 10 == 0 or done_cnt == total_cnt:
                        print(f"[care-cisc] {model} {done_cnt}/{total_cnt} conf={rec['verbal_conf']}", flush=True)

    return [existing[(p.problem_id, s_idx)] for p in problems for s_idx in range(k) if (p.problem_id, s_idx) in existing]


def collect_risc_verify(
    model: str,
    verifier_model: str,
    problems: list[CareProblem],
    out_dir: Path,
    *,
    k: int = 16,
    k_v: int = 4,
    label: str = "self",
    max_workers: int = 6,
) -> list[dict[str, Any]]:
    """Collect 1:1 RISC verifier yes/no votes per unique canonical answer cluster."""
    mdir = _model_dir(out_dir, model)
    t_path = mdir / "traces.jsonl"
    r_path = mdir / f"risc_{label}.jsonl"
    traces_map = _load_keyed_jsonl(t_path, lambda r: (r["problem_id"], int(r["sample_idx"])))
    existing = _load_keyed_jsonl(r_path, lambda r: (r["problem_id"], r["canonical_answer"]))

    todo: list[tuple[CareProblem, str, str]] = []
    for prob in problems:
        sub = [traces_map[(prob.problem_id, s)] for s in range(k) if (prob.problem_id, s) in traces_map]
        raw_ans = [normalize_care_answer(t.get("extracted_answer")) for t in sub]
        _, canon_map = _cluster_equivalent_answers(raw_ans)
        # Group representative reasoning (prefer non-truncated longest valid trace) per canonical cluster
        reps: dict[str, tuple[tuple[int, int], str]] = {}
        for t in sub:
            ans = normalize_care_answer(t.get("extracted_answer"))
            if not isinstance(ans, str) or not ans.strip():
                continue
            can = canon_map.get(ans.strip(), ans.strip())
            score = (0 if t.get("is_length_truncated") else 1, len(str(t.get("response_text") or "")))
            if can not in reps or score > reps[can][0]:
                reps[can] = (score, str(t.get("response_text") or ""))
        for can, (_, rep_txt) in reps.items():
            if (prob.problem_id, can) not in existing and rep_txt.strip():
                todo.append((prob, can, rep_txt))

    if todo:
        v_client = CareSSEClient(model=verifier_model)
        lock = threading.Lock()
        done_cnt = len(existing)
        total_cnt = len(existing) + len(todo)

        def _one(item: tuple[CareProblem, str, str]) -> dict[str, Any]:
            prob, can, rep_txt = item
            prompt = RISC_VERIFY_PROMPT.format(
                question=prob.problem.strip(),
                reasoning=rep_txt.strip()[:12000],
                answer=can,
            )
            yes_cnt = 0
            no_cnt = 0
            unparsed = 0
            tok = 0
            for v_idx in range(k_v):
                txt, _, rec = v_client.complete_messages(
                    [{"role": "user", "content": prompt}],
                    role=f"risc_{label}_v{v_idx}",
                    max_output_tokens=4096,
                    reasoning_effort="low",
                    temperature=0.5,
                    top_p=0.95,
                )
                tok += int(rec.total_tokens)
                yn = parse_yes(txt if rec.ok else None)
                if yn is True:
                    yes_cnt += 1
                elif yn is False:
                    no_cnt += 1
                else:
                    unparsed += 1
            return {
                "problem_id": prob.problem_id,
                "canonical_answer": can,
                "model": model,
                "verifier_model": verifier_model,
                "label": label,
                "k_v": k_v,
                "yes_count": yes_cnt,
                "no_count": no_cnt,
                "unparsed": unparsed,
                "p_yes": round(yes_cnt / max(1, k_v), 6),
                "total_tokens": tok,
            }

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_one, it): it for it in todo}
            for fut in as_completed(futs):
                try:
                    rec = fut.result()
                except AllKeysExhaustedError as exc:
                    print(f"[care-risc-{label}] halted on key exhaustion: {exc}", flush=True)
                    break
                existing[(rec["problem_id"], rec["canonical_answer"])] = rec
                with lock:
                    done_cnt += 1
                    with r_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if done_cnt % 10 == 0 or done_cnt == total_cnt:
                        print(
                            f"[care-risc-{label}] {model}->{verifier_model} {done_cnt}/{total_cnt} "
                            f"p_yes={rec['p_yes']} unparsed={rec['unparsed']}",
                            flush=True,
                        )

    return list(existing.values())
