"""MS2: Heterogeneous Repairability across observable failure states S1-S5 (Dual Model Families)."""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binomtest, chi2

from ricl_experiment.evaluation.answer import extract_final_answer
from ricl_experiment.motivation_v4.client import JiyuanGLMClient
from ricl_experiment.motivation_v4.dataset import MathProblem, load_disjoint_dev_pool
from ricl_experiment.runtime.track1_verification import (
    audit_probe_guardrails,
    json_object,
    run_sandbox_probe,
)

from .grading import are_equivalent, cluster_valid_answers, is_answer_correct

MS2_BUDGET_CAP = 16384
SANDBOX_TIMEOUT_S = 2.0
MAX_SCRIPT_CHARS = 4500
MAX_SCRIPT_LINES = 45

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "glm-5.3-flash": {"effort": "low", "max_tokens": 16384},
    "qwen3.8-flash": {"effort": "low", "max_tokens": 16384},
}

_INITIAL_SOLVE_PROMPT = """Solve the following mathematics competition problem rigorously.
Whenever exact calculation, algebraic manipulation, or case enumeration helps, write ONE short self-contained Python verification/computation block (```python ... ``` <= 40 lines using math/sympy/fractions/itertools, printing intermediate results) before concluding. Always finish with your exact final answer inside \\boxed{{...}}.

Problem:
{problem}
"""

_EXTRA_COT_PROMPT = """Continue thinking carefully and re-derive the solution to the following problem. Check all edge cases, algebraic steps, and hidden assumptions. Put your final exact answer inside \\boxed{{...}}.

Problem:
{problem}

Initial Attempt(s):
{context}
"""

_MINIMAL_PATCH_PROMPT = """The Python verification script from an initial attempt failed with the execution error below.
Fix ONLY the bug in the Python script (<= 40 lines, standard library or sympy only, no random/IO) so it executes cleanly and prints the computed mathematical result, AND state the resulting exact final answer in \\boxed{{...}}.

Return strict JSON:
{{"code": "...", "explanation": "..."}}

Problem:
{problem}

Failing Python Script:
```python
{code}
```

Execution Error / Stderr:
{stderr}
"""

_PATCH_FINALIZE_PROMPT = """Using the repaired Python execution output below, complete the final derivation and output the exact final answer inside \\boxed{{...}}.

Problem:
{problem}

Repaired Script Stdout:
{stdout}
"""

_ANSWER_RECOVERY_PROMPT = """An initial attempt hit the token limit mid-derivation before writing the final boxed answer.
Read the partial reasoning trace below carefully. Either extract the exact answer already reached in the trace, or finish the remaining final step concisely. Output your exact answer inside \\boxed{{...}}.

Problem:
{problem}

Truncated Reasoning Trace:
{trace}
"""

_TOOL_REFUTATION_PROMPT = """Write ONE targeted deterministic Python script (<= 40 lines, sympy/math/fractions/itertools only, NO random) to test the disputed or fragile mathematical claim below.
Print `VERDICT: FALSIFIED | <witness>` if a concrete counterexample or calculation contradiction is found, or `VERDICT: CONSISTENT | <value>` otherwise.

Return strict JSON:
{{"code": "...", "target_claim": "..."}}

Problem:
{problem}

Initial Candidate Context:
{context}
"""

_REFUTE_RESOLVE_PROMPT = """A deterministic Python check produced the evidence below against the initial candidate(s).
Fix the error using this evidence and derive the exact final answer inside \\boxed{{...}}.

Problem:
{problem}

Candidate Context:
{context}

Python Check Evidence:
{evidence}
"""

_STRATEGY_SWITCH_PURE_MATH_PROMPT = """The previous attempt relied on a fragile/failing computational approach.
Switch strategy completely: solve the problem using PURE analytical mathematical reasoning (invariants, bounding, algebraic identity, or number-theoretic proof) without relying on brute-force scripting. Put your final exact answer inside \\boxed{{...}}.

Problem:
{problem}
"""

_STRATEGY_SWITCH_CODE_FIRST_PROMPT = """The previous attempt relied on pure text reasoning and stalled/disagreed.
Switch strategy completely: formulate the problem as an exact Python/SymPy computation or small-case structural check, verify your formula on concrete cases in a ```python ... ``` block, and put your exact final answer inside \\boxed{{...}}.

Problem:
{problem}
"""

_REFLECTION_PROMPT = """Critically inspect the candidate solution(s) below for subtle mistakes, edge cases, or unjustified leaps. If valid, confirm the answer; if flawed, fix it. Put your final exact answer inside \\boxed{{...}}.

Problem:
{problem}

Candidate Solution(s):
{context}
"""


def _token_matched_output_cap(prompt: str) -> int:
    """Cap output tokens so prompt + output stays within MS2_BUDGET_CAP."""
    return max(4096, MS2_BUDGET_CAP - max(512, len(prompt) // 3))


def load_ms2_splits() -> tuple[list[MathProblem], list[MathProblem]]:
    """Split 101 disjoint problems into difficulty-balanced MS2 Dev-60 and held-out Confirm-41.

    Dev-60 contains:
    - First 4 diff 9.0-9.5 problems from pilot50_hard (indices 0..3)
    - All 36 diff 7.0-8.5 problems from pilot50_hard (indices 14..49)
    - First 10 omni_math problems from pilot80_disjoint (indices 50..59)
    - First 10 olympiadbench problems from pilot80_disjoint (indices 71..80)
    Confirm-41 contains the remaining 41 strictly disjoint problems.
    """
    pool = load_disjoint_dev_pool()
    hard_90_95 = [p for p in pool if p.pool == "pilot50_hard" and p.difficulty_tag in ("diff_9.5", "diff_9.0")]
    hard_70_85 = [p for p in pool if p.pool == "pilot50_hard" and p.difficulty_tag not in ("diff_9.5", "diff_9.0")]
    p80_omni = [
        p
        for p in pool
        if p.pool == "pilot80_disjoint" and p.source == "omni_math" and p.problem_id != "omnimath__test_01630"
    ]
    p80_olym = [p for p in pool if p.pool == "pilot80_disjoint" and p.source == "olympiadbench"]

    dev60 = hard_90_95[:4] + hard_70_85[:36] + p80_omni[:10] + p80_olym[:10]
    dev_ids = {p.problem_id for p in dev60}
    confirm41 = [p for p in pool if p.problem_id not in dev_ids]
    return dev60, confirm41


def extract_last_python_block(text: str) -> str:
    """Extract the last ```python ... ``` code block if present."""
    if not text:
        return ""
    matches = re.findall(r"```python\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return matches[-1].strip() if matches else ""


def _excerpt(text: str, max_chars: int = 6000) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n...[truncated]...\n" + text[-half:]


def _execute_code_if_present(code: str) -> dict[str, Any]:
    if not code:
        return {"has_code": False, "exec_ok": False, "stdout": "", "error": "", "timed_out": False}
    res = run_sandbox_probe(
        code, timeout_s=SANDBOX_TIMEOUT_S, max_chars=MAX_SCRIPT_CHARS, max_lines=MAX_SCRIPT_LINES
    )
    return {
        "has_code": True,
        "exec_ok": bool(res.get("ok")),
        "stdout": str(res.get("stdout") or "")[:1500],
        "error": str(res.get("error") or "")[:600],
        "timed_out": bool(res.get("timed_out")),
    }


def _solve_initial_route(
    client: JiyuanGLMClient,
    prob: MathProblem,
    route_idx: int,
    max_tokens: int,
    effort: str,
) -> dict[str, Any]:
    text, r_text, rec = client.complete_with_reasoning(
        _INITIAL_SOLVE_PROMPT.format(problem=prob.problem),
        role=f"ms2_init_r{route_idx}",
        max_output_tokens=max_tokens,
        reasoning_effort=effort,
    )
    code = extract_last_python_block(text)
    exec_info = _execute_code_if_present(code)
    ans = extract_final_answer(text if rec.ok else None)
    truncated = rec.finish_reason == "length" or not text.strip()
    correct = is_answer_correct(prob.problem_id, ans, prob.reference_answer) if ans else False
    r_trace = r_text[:10000] if (truncated or not ans) else ""
    return {
        "route": f"R{route_idx}",
        "text": text,
        "reasoning_trace": r_trace,
        "code": code,
        "code_exec": exec_info,
        "extracted_answer": ans,
        "correct": correct,
        "truncated": truncated,
        "usage": rec.to_dict(),
    }


def classify_observable_state(r1: dict[str, Any], r2: dict[str, Any]) -> str:
    """Classify (R1, R2) purely from inference-time observables into S1..S5 (0 ground-truth leakage)."""
    ce1 = r1.get("code_exec") or {}
    ce2 = r2.get("code_exec") or {}
    code_failed = (ce1.get("has_code") and not ce1.get("exec_ok")) or (
        ce2.get("has_code") and not ce2.get("exec_ok")
    )
    if code_failed:
        return "S1_code_failure"

    a1 = r1.get("extracted_answer")
    a2 = r2.get("extracted_answer")
    has_trunc = bool(r1.get("truncated")) or bool(r2.get("truncated")) or not a1 or not a2
    if has_trunc:
        return "S2_truncation"

    if not are_equivalent(a1, a2):
        return "S4_disagreement"

    # Consensus reached cleanly without code errors or truncation: separate fragile (S3) vs reliable (S5).
    tok1 = int((r1.get("usage") or {}).get("total_tokens", 0))
    tok2 = int((r2.get("usage") or {}).get("total_tokens", 0))
    both_verified_code = bool(ce1.get("has_code") and ce1.get("exec_ok")) and bool(
        ce2.get("has_code") and ce2.get("exec_ok")
    )
    if max(tok1, tok2) >= 6000 or not both_verified_code:
        return "S3_fragile_consensus"
    return "S5_seemingly_reliable"


def baseline_outcome(r1: dict[str, Any], r2: dict[str, Any]) -> tuple[str | None, str]:
    """Return (answer, 3-state outcome in {'R','W','U'}) for No-Intervention K=2 baseline."""
    a1 = r1.get("extracted_answer")
    a2 = r2.get("extracted_answer")
    if a1 and a2 and are_equivalent(a1, a2):
        return a1, ("R" if r1.get("correct") else "W")
    return None, "U"


def _outcome_label(pid: str, ans: str | None, ref: str) -> str:
    if not ans or not str(ans).strip():
        return "U"
    return "R" if is_answer_correct(pid, ans, ref) else "W"


def _visible_ctx(r1: dict[str, Any], r2: dict[str, Any]) -> str:
    def _one(rk: dict[str, Any], name: str) -> str:
        body = rk.get("text") or (
            f"[Truncated trace]: {rk.get('reasoning_trace', '')}" if rk.get("reasoning_trace") else "[EMPTY]"
        )
        ce = rk.get("code_exec") or {}
        err_note = f"\nCode Error: {ce.get('error')}" if ce.get("has_code") and not ce.get("exec_ok") else ""
        return f"{name} (ans={rk.get('extracted_answer') or 'NONE'}){err_note}:\n{_excerpt(str(body), 3200)}"

    return _one(r1, "Route 1") + "\n\n" + _one(r2, "Route 2")


def run_ms2_actions_for_problem(
    client: JiyuanGLMClient,
    row: dict[str, Any],
    *,
    effort: str,
) -> dict[str, Any]:
    """Run all applicable isolated intervention actions from frozen K=2 checkpoint."""
    pid = row["problem_id"]
    ref = row["reference_answer"]
    prob_text = row["problem"]
    r1, r2 = row["r1"], row["r2"]
    state = row["obs_state"]
    base_ans, base_out = baseline_outcome(r1, r2)
    ctx = _visible_ctx(r1, r2)

    actions: dict[str, Any] = {
        "no_intervention": {
            "applicable": True,
            "executed": True,
            "exec_success": True,
            "answer": base_ans,
            "outcome": base_out,
            "extra_tokens": 0,
        }
    }

    # 1. Extra CoT (all states)
    cot_prompt = _EXTRA_COT_PROMPT.format(problem=prob_text, context=ctx)
    t_cot, rec_cot = client.complete(
        cot_prompt,
        role="ms2_extra_cot",
        max_output_tokens=_token_matched_output_cap(cot_prompt),
        reasoning_effort=effort,
    )
    a_cot = extract_final_answer(t_cot if rec_cot.ok else None)
    actions["extra_cot"] = {
        "applicable": True,
        "executed": rec_cot.ok,
        "exec_success": bool(a_cot),
        "answer": a_cot,
        "outcome": _outcome_label(pid, a_cot, ref),
        "extra_tokens": rec_cot.total_tokens,
    }

    # 2. Budget-SC (all states: sample R3..R4 within 16,384 extra tokens, vote with R1, R2)
    sc_samples = [r1.get("extracted_answer"), r2.get("extracted_answer")]
    sc_tok = 0
    sc_ok = True
    for idx in (3, 4):
        rem = MS2_BUDGET_CAP - sc_tok
        if rem < 4096:
            break
        t_sc, rec_sc = client.complete(
            _INITIAL_SOLVE_PROMPT.format(problem=prob_text),
            role=f"ms2_budget_sc_r{idx}",
            max_output_tokens=min(MS2_BUDGET_CAP, max(4096, rem)),
            reasoning_effort=effort,
        )
        sc_tok += rec_sc.total_tokens
        sc_ok = sc_ok and rec_sc.ok
        sc_samples.append(extract_final_answer(t_sc if rec_sc.ok else None))
    maj_sc = cluster_valid_answers(sc_samples)["majority_answer"]
    actions["budget_sc"] = {
        "applicable": True,
        "executed": sc_ok,
        "exec_success": bool(maj_sc),
        "answer": maj_sc,
        "outcome": _outcome_label(pid, maj_sc, ref),
        "extra_tokens": sc_tok,
    }

    # 3. Minimal Patch (S1 or any route with failed code; max 2 rounds + rollback)
    failed_route = None
    for rk in (r1, r2):
        ce = rk.get("code_exec") or {}
        if ce.get("has_code") and not ce.get("exec_ok"):
            failed_route = rk
            break
    if failed_route is not None:
        cur_code = failed_route["code"]
        cur_err = (failed_route["code_exec"] or {}).get("error", "")
        patch_tok = 0
        patch_ok = False
        fixed_stdout = ""
        for _ in range(2):
            rem = MS2_BUDGET_CAP - patch_tok
            if rem < 2048:
                break
            raw_p, rec_p = client.complete(
                _MINIMAL_PATCH_PROMPT.format(problem=prob_text, code=cur_code, stderr=cur_err),
                role="ms2_minimal_patch",
                max_output_tokens=min(8192, rem),
                reasoning_effort="low",
                json_mode=True,
            )
            patch_tok += rec_p.total_tokens
            obj_p = json_object(raw_p)
            new_code = str(obj_p.get("code") or "").strip()
            if not new_code:
                continue
            exec_p = _execute_code_if_present(new_code)
            if exec_p["exec_ok"]:
                patch_ok = True
                fixed_stdout = exec_p["stdout"]
                break
            cur_code, cur_err = new_code, exec_p["error"]
        if patch_ok:
            rem = max(4096, MS2_BUDGET_CAP - patch_tok)
            t_pf, rec_pf = client.complete(
                _PATCH_FINALIZE_PROMPT.format(problem=prob_text, stdout=fixed_stdout),
                role="ms2_patch_finalize",
                max_output_tokens=min(8192, rem),
                reasoning_effort=effort,
            )
            patch_tok += rec_pf.total_tokens
            a_patch = extract_final_answer(t_pf if rec_pf.ok else None)
            out_patch = _outcome_label(pid, a_patch, ref)
        else:
            # Automatic rollback to baseline on unfixed code failure
            a_patch, out_patch = base_ans, base_out
        actions["minimal_patch"] = {
            "applicable": True,
            "executed": True,
            "exec_success": patch_ok,
            "answer": a_patch,
            "outcome": out_patch,
            "extra_tokens": patch_tok,
        }
    else:
        actions["minimal_patch"] = {"applicable": False, "executed": False, "exec_success": False, "answer": base_ans, "outcome": base_out, "extra_tokens": 0}

    # 4. Answer Recovery (S2 or any truncated route without answer)
    trunc_route = None
    for rk in (r1, r2):
        if rk.get("truncated") or not rk.get("extracted_answer"):
            trunc_route = rk
            break
    if trunc_route is not None:
        vis_trace = str(trunc_route.get("reasoning_trace") or trunc_route.get("text") or "").strip()
        if vis_trace:
            t_rec, rec_r = client.complete(
                _ANSWER_RECOVERY_PROMPT.format(problem=prob_text, trace=_excerpt(vis_trace, 9000)),
                role="ms2_answer_recovery",
                max_output_tokens=4096,
                reasoning_effort="low",
            )
            a_rec = extract_final_answer(t_rec if rec_r.ok else None)
            actions["answer_recovery"] = {
                "applicable": True,
                "executed": rec_r.ok,
                "exec_success": bool(a_rec),
                "answer": a_rec,
                "outcome": _outcome_label(pid, a_rec, ref),
                "extra_tokens": rec_r.total_tokens,
            }
        else:
            actions["answer_recovery"] = {
                "applicable": True,
                "executed": False,
                "exec_success": False,
                "answer": base_ans,
                "outcome": base_out,
                "extra_tokens": 0,
                "note": "unavailable_no_visible_trace",
            }
    else:
        actions["answer_recovery"] = {"applicable": False, "executed": False, "exec_success": False, "answer": base_ans, "outcome": base_out, "extra_tokens": 0}

    # 5. Tool-Refutation (S3, S4, S5)
    if state in ("S3_fragile_consensus", "S4_disagreement", "S5_seemingly_reliable"):
        raw_tr, rec_tr = client.complete(
            _TOOL_REFUTATION_PROMPT.format(problem=prob_text, context=ctx),
            role="ms2_tool_refutation_code",
            max_output_tokens=8192,
            reasoning_effort="low",
            json_mode=True,
        )
        tr_tok = rec_tr.total_tokens
        obj_tr = json_object(raw_tr)
        code_tr = str(obj_tr.get("code") or "").strip()
        guard = audit_probe_guardrails(code_tr, max_chars=MAX_SCRIPT_CHARS, max_lines=MAX_SCRIPT_LINES) if code_tr else {"ast_valid": False, "can_flip": False}
        ex_tr = _execute_code_if_present(code_tr) if guard.get("ast_valid") else {"exec_ok": False, "stdout": ""}
        stdout_tr = str(ex_tr.get("stdout") or "")
        falsified = bool(ex_tr.get("exec_ok")) and bool(guard.get("can_flip")) and bool(
            re.search(r"(?im)^VERDICT\s*:\s*FALSIFIED\b", stdout_tr)
        )
        if falsified or (state == "S4_disagreement" and ex_tr.get("exec_ok") and stdout_tr.strip()):
            rem = max(4096, MS2_BUDGET_CAP - tr_tok)
            t_fix, rec_fix = client.complete(
                _REFUTE_RESOLVE_PROMPT.format(problem=prob_text, context=ctx, evidence=stdout_tr[:1000]),
                role="ms2_tool_refutation_fix",
                max_output_tokens=min(12288, rem),
                reasoning_effort=effort,
            )
            tr_tok += rec_fix.total_tokens
            a_tr = extract_final_answer(t_fix if rec_fix.ok else None)
            out_tr = _outcome_label(pid, a_tr, ref)
        else:
            a_tr, out_tr = base_ans, base_out
        actions["tool_refutation"] = {
            "applicable": True,
            "executed": bool(ex_tr.get("exec_ok")),
            "exec_success": bool(falsified or (state == "S4_disagreement" and ex_tr.get("exec_ok"))),
            "falsified_triggered": falsified,
            "answer": a_tr,
            "outcome": out_tr,
            "extra_tokens": tr_tok,
        }
    else:
        actions["tool_refutation"] = {"applicable": False, "executed": False, "exec_success": False, "answer": base_ans, "outcome": base_out, "extra_tokens": 0}

    # 6. Strategy Switch (S1, S2, S3, S4)
    if state != "S5_seemingly_reliable":
        had_code = bool((r1.get("code_exec") or {}).get("has_code") or (r2.get("code_exec") or {}).get("has_code"))
        sw_prompt = (
            _STRATEGY_SWITCH_PURE_MATH_PROMPT.format(problem=prob_text)
            if (state == "S1_code_failure" or had_code)
            else _STRATEGY_SWITCH_CODE_FIRST_PROMPT.format(problem=prob_text)
        )
        t_sw, rec_sw = client.complete(
            sw_prompt,
            role="ms2_strategy_switch",
            max_output_tokens=_token_matched_output_cap(sw_prompt),
            reasoning_effort=effort,
        )
        a_sw = extract_final_answer(t_sw if rec_sw.ok else None)
        actions["strategy_switch"] = {
            "applicable": True,
            "executed": rec_sw.ok,
            "exec_success": bool(a_sw),
            "answer": a_sw,
            "outcome": _outcome_label(pid, a_sw, ref),
            "extra_tokens": rec_sw.total_tokens,
        }
    else:
        actions["strategy_switch"] = {"applicable": False, "executed": False, "exec_success": False, "answer": base_ans, "outcome": base_out, "extra_tokens": 0}

    # 7. Reflection (S3, S4, S5 — especially for S5 false-damage test)
    if state in ("S3_fragile_consensus", "S4_disagreement", "S5_seemingly_reliable"):
        ref_prompt = _REFLECTION_PROMPT.format(problem=prob_text, context=ctx)
        t_ref, rec_ref = client.complete(
            ref_prompt,
            role="ms2_reflection",
            max_output_tokens=_token_matched_output_cap(ref_prompt),
            reasoning_effort=effort,
        )
        a_ref = extract_final_answer(t_ref if rec_ref.ok else None)
        actions["reflection"] = {
            "applicable": True,
            "executed": rec_ref.ok,
            "exec_success": bool(a_ref),
            "answer": a_ref,
            "outcome": _outcome_label(pid, a_ref, ref),
            "extra_tokens": rec_ref.total_tokens,
        }
    else:
        actions["reflection"] = {"applicable": False, "executed": False, "exec_success": False, "answer": base_ans, "outcome": base_out, "extra_tokens": 0}

    return {
        "problem_id": pid,
        "model": row["model"],
        "obs_state": state,
        "baseline_outcome": base_out,
        "baseline_answer": base_ans,
        "actions": actions,
    }


def run_ms2_harvest(
    model: str,
    out_dir: Path,
    *,
    n_problems: int = 60,
    problem_indices: list[int] | None = None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Harvest K=2 code-allowed checkpoints on Dev-60 for one solver model."""
    cfg = MODEL_CONFIGS[model]
    model_tag = model.replace(".", "_")
    mdir = out_dir / "ms2" / model_tag
    mdir.mkdir(parents=True, exist_ok=True)
    h_path = mdir / "harvest.jsonl"

    dev60, _ = load_ms2_splits()
    if problem_indices is not None:
        problems = [dev60[i] for i in problem_indices if 0 <= i < len(dev60)]
    else:
        problems = dev60[:n_problems]
    existing: dict[str, dict[str, Any]] = {}
    if h_path.exists():
        for line in h_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[r["problem_id"]] = r

    client = JiyuanGLMClient(model=model, timeout=420.0, max_retries_per_call=1)
    lock = threading.Lock()
    todo = [p for p in problems if p.problem_id not in existing]

    def _one(prob: MathProblem) -> dict[str, Any]:
        with ThreadPoolExecutor(max_workers=2) as pair_ex:
            f1 = pair_ex.submit(_solve_initial_route, client, prob, 1, cfg["max_tokens"], cfg["effort"])
            f2 = pair_ex.submit(_solve_initial_route, client, prob, 2, cfg["max_tokens"], cfg["effort"])
            r1 = f1.result()
            r2 = f2.result()
        obs_state = classify_observable_state(r1, r2)
        base_ans, base_out = baseline_outcome(r1, r2)
        return {
            "problem_id": prob.problem_id,
            "question_group_id": prob.question_group_id,
            "difficulty_tag": prob.difficulty_tag,
            "domain": prob.domain,
            "model": model,
            "problem": prob.problem,
            "reference_answer": prob.reference_answer,
            "obs_state": obs_state,
            "baseline_answer": base_ans,
            "baseline_outcome": base_out,
            "r1": r1,
            "r2": r2,
        }

    if todo:
        done_cnt = len(problems) - len(todo)
        total_cnt = len(problems)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_one, p): p for p in todo}
            for fut in as_completed(futs):
                rec = fut.result()
                existing[rec["problem_id"]] = rec
                with lock:
                    done_cnt += 1
                    with h_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(
                        f"[ms2-harvest] {model} {done_cnt}/{total_cnt} {rec['problem_id']} "
                        f"state={rec['obs_state']} base={rec['baseline_outcome']} "
                        f"exhausted={client.exhausted_keys}",
                        flush=True,
                    )

    ordered = [existing[p.problem_id] for p in problems]
    state_counts = Counter(r["obs_state"] for r in ordered)
    outcome_counts = Counter(r["baseline_outcome"] for r in ordered)
    summary = {
        "model": model,
        "n_problems": len(ordered),
        "state_counts": dict(state_counts),
        "baseline_outcome_counts": dict(outcome_counts),
        "exhausted_keys": client.exhausted_keys,
    }
    (mdir / "harvest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def run_ms2_interventions(
    model: str,
    out_dir: Path,
    *,
    max_workers: int = 4,
) -> list[dict[str, Any]]:
    """Run all applicable MS2 actions on harvested checkpoints for `model`."""
    cfg = MODEL_CONFIGS[model]
    model_tag = model.replace(".", "_")
    mdir = out_dir / "ms2" / model_tag
    h_path = mdir / "harvest.jsonl"
    if not h_path.exists():
        raise FileNotFoundError(f"{h_path} missing; run ms2-harvest first.")
    harvested = [json.loads(l) for l in h_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    r_path = mdir / "repair_results.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if r_path.exists():
        for line in r_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[r["problem_id"]] = r

    client = JiyuanGLMClient(model=model, timeout=420.0, max_retries_per_call=1)
    lock = threading.Lock()
    todo = [r for r in harvested if r["problem_id"] not in existing]
    if todo:
        done_cnt = len(harvested) - len(todo)
        total_cnt = len(harvested)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(run_ms2_actions_for_problem, client, r, effort=cfg["effort"]): r for r in todo}
            for fut in as_completed(futs):
                rec = fut.result()
                existing[rec["problem_id"]] = rec
                with lock:
                    done_cnt += 1
                    with r_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(
                        f"[ms2-run] {model} {done_cnt}/{total_cnt} {rec['problem_id']} "
                        f"state={rec['obs_state']} base={rec['baseline_outcome']} "
                        f"exhausted={client.exhausted_keys}",
                        flush=True,
                    )
    return [existing[r["problem_id"]] for r in harvested]


def summarize_ms2_model(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute 3x3 transition matrices, W->R, U->R, R->W, R->U, NCG_1k per (state, action)."""
    by_state: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_state[r["obs_state"]].append(r)

    action_names = (
        "no_intervention",
        "extra_cot",
        "budget_sc",
        "minimal_patch",
        "answer_recovery",
        "tool_refutation",
        "strategy_switch",
        "reflection",
    )
    table: dict[str, dict[str, Any]] = {}
    for st, sub in sorted(by_state.items()):
        table[st] = {"n": len(sub), "actions": {}}
        for act in action_names:
            app = [r for r in sub if r["actions"].get(act, {}).get("applicable")]
            if not app:
                continue
            trans: Counter[str] = Counter()
            tok = 0
            exec_ok = 0
            for r in app:
                b = r["baseline_outcome"]
                a_obj = r["actions"][act]
                aft = a_obj["outcome"]
                trans[f"{b}->{aft}"] += 1
                tok += int(a_obj.get("extra_tokens", 0))
                if a_obj.get("exec_success"):
                    exec_ok += 1
            n_b_r = sum(1 for r in app if r["baseline_outcome"] == "R")
            n_b_w = sum(1 for r in app if r["baseline_outcome"] == "W")
            n_b_u = sum(1 for r in app if r["baseline_outcome"] == "U")
            n_a_r = sum(1 for r in app if r["actions"][act]["outcome"] == "R")
            net = n_a_r - n_b_r
            ncg_1k = net / (tok / 1000.0) if tok > 0 else 0.0
            table[st]["actions"][act] = {
                "n": len(app),
                "acc_before": round(n_b_r / len(app), 4),
                "acc_after": round(n_a_r / len(app), 4),
                "net_acc_gain_pp": round(100.0 * net / len(app), 2),
                "w_to_r": f"{trans['W->R']}/{n_b_w}",
                "u_to_r": f"{trans['U->R']}/{n_b_u}",
                "r_to_w": f"{trans['R->W']}/{n_b_r}",
                "r_to_u": f"{trans['R->U']}/{n_b_r}",
                "transitions": dict(trans),
                "exec_success_rate": round(exec_ok / len(app), 4),
                "extra_tokens": tok,
                "ncg_1k": round(ncg_1k, 4),
            }
    return table


def _fit_logistic_ll(X: np.ndarray, y: np.ndarray, *, ridge: float = 1e-6) -> float:
    """Return maximized binomial log-likelihood via L-BFGS-B with tiny non-intercept ridge."""
    n, p = X.shape
    if n == 0 or p == 0:
        return 0.0
    p0 = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
    w0 = np.zeros(p, dtype=float)
    w0[0] = math.log(p0 / (1.0 - p0))

    def _obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(X @ w, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-z))
        nll = -float(np.sum(y * np.log(np.clip(prob, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - prob, 1e-12, 1.0))))
        if p > 1 and ridge > 0:
            nll += 0.5 * ridge * float(np.sum(w[1:] ** 2))
        grad = X.T @ (prob - y)
        if p > 1 and ridge > 0:
            grad[1:] += ridge * w[1:]
        return nll, grad

    res = minimize(_obj, w0, jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-10})
    z = np.clip(X @ res.x, -30.0, 30.0)
    prob = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-12, 1.0 - 1e-12)
    return float(np.sum(y * np.log(prob) + (1.0 - y) * np.log(1.0 - prob)))


def _paired_bootstrap_ci(diffs: list[float], *, n_resamples: int = 2000, seed: int = 42) -> list[float]:
    if not diffs:
        return [0.0, 0.0]
    arr = np.asarray(diffs, dtype=float)
    if len(arr) == 1 or np.all(arr == arr[0]):
        val = round(float(arr[0]), 2)
        return [val, val]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def _lrt_state_action(
    rows: list[tuple[str, str, int, int]],
    *,
    include_baseline: bool,
) -> dict[str, Any]:
    """Likelihood-ratio test for State x Action interaction in logistic regression."""
    if not rows:
        return {"valid": False, "reason": "no_rows", "chi2": 0.0, "df": 0, "p_value": 1.0}
    states = sorted({s for s, _, _, _ in rows})
    actions = sorted({a for _, a, _, _ in rows})
    if len(states) < 2 or len(actions) < 2:
        return {
            "valid": False,
            "reason": f"insufficient_levels(states={len(states)},actions={len(actions)})",
            "chi2": 0.0,
            "df": 0,
            "p_value": 1.0,
        }
    st_idx = {s: i for i, s in enumerate(states)}
    ac_idx = {a: i for i, a in enumerate(actions)}

    n = len(rows)
    y = np.array([y_val for _, _, y_val, _ in rows], dtype=float)
    base_cols = 1 + (1 if include_baseline else 0) + (len(states) - 1) + (len(actions) - 1)
    X_add = np.zeros((n, base_cols), dtype=float)
    inter_map: dict[tuple[int, int], int] = {}
    for i in range(1, len(states)):
        for j in range(1, len(actions)):
            inter_map[(i, j)] = len(inter_map)
    X_full = np.zeros((n, base_cols + len(inter_map)), dtype=float)

    for r_i, (st, act, _, base_y) in enumerate(rows):
        col = 0
        X_add[r_i, col] = 1.0
        X_full[r_i, col] = 1.0
        col += 1
        if include_baseline:
            X_add[r_i, col] = float(base_y)
            X_full[r_i, col] = float(base_y)
            col += 1
        si = st_idx[st]
        ai = ac_idx[act]
        if si > 0:
            X_add[r_i, col + si - 1] = 1.0
            X_full[r_i, col + si - 1] = 1.0
        col += len(states) - 1
        if ai > 0:
            X_add[r_i, col + ai - 1] = 1.0
            X_full[r_i, col + ai - 1] = 1.0
        if (si, ai) in inter_map:
            X_full[r_i, base_cols + inter_map[(si, ai)]] = 1.0

    rank_add = int(np.linalg.matrix_rank(X_add))
    rank_full = int(np.linalg.matrix_rank(X_full))
    df = rank_full - rank_add
    if df <= 0:
        return {"valid": False, "reason": "zero_interaction_df", "chi2": 0.0, "df": 0, "p_value": 1.0}

    ll_add = _fit_logistic_ll(X_add, y)
    ll_full = _fit_logistic_ll(X_full, y)
    stat = max(0.0, 2.0 * (ll_full - ll_add))
    pval = float(chi2.sf(stat, df))
    return {
        "valid": True,
        "n_obs": n,
        "states": states,
        "actions": actions,
        "ll_additive": round(ll_add, 4),
        "ll_interaction": round(ll_full, 4),
        "chi2": round(stat, 4),
        "df": df,
        "p_value": pval,
    }


def compute_ms2_interaction_and_tests(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Run State x Action interaction LRT, paired specialist-vs-baseline tests, and MS2 verdict."""
    non_zero_actions = (
        "extra_cot",
        "budget_sc",
        "minimal_patch",
        "answer_recovery",
        "tool_refutation",
        "strategy_switch",
        "reflection",
    )
    specialist_actions = (
        "minimal_patch",
        "answer_recovery",
        "tool_refutation",
        "strategy_switch",
        "reflection",
    )
    lrt_rows: list[tuple[str, str, int, int]] = []
    by_state: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        st = r["obs_state"]
        by_state[st].append(r)
        base_y = 1 if r.get("baseline_outcome") == "R" else 0
        for act in non_zero_actions:
            a_obj = r["actions"].get(act, {})
            if a_obj.get("applicable"):
                y_val = 1 if a_obj.get("outcome") == "R" else 0
                lrt_rows.append((st, act, y_val, base_y))

    unadj_lrt = _lrt_state_action(lrt_rows, include_baseline=False)
    adj_lrt = _lrt_state_action(lrt_rows, include_baseline=True)

    paired_by_state: dict[str, Any] = {}
    qualifying_states: dict[str, list[dict[str, Any]]] = {}
    for st, sub in sorted(by_state.items()):
        paired_by_state[st] = {"n": len(sub), "comparisons": []}
        for spec in specialist_actions:
            app = [r for r in sub if r["actions"].get(spec, {}).get("applicable")]
            if not app:
                continue
            b_r = sum(1 for r in app if r["baseline_outcome"] == "R")
            a_r = sum(1 for r in app if r["actions"][spec]["outcome"] == "R")
            repairs = sum(
                1
                for r in app
                if r["baseline_outcome"] in ("W", "U") and r["actions"][spec]["outcome"] == "R"
            )
            damage = sum(
                1
                for r in app
                if r["baseline_outcome"] == "R" and r["actions"][spec]["outcome"] in ("W", "U")
            )
            net_gain_pp = round(100.0 * (a_r - b_r) / len(app), 2)
            vs_refs: dict[str, Any] = {}
            for ref_act in ("budget_sc", "extra_cot"):
                pairs = [r for r in app if r["actions"].get(ref_act, {}).get("applicable")]
                if not pairs:
                    continue
                y_s = [1 if r["actions"][spec]["outcome"] == "R" else 0 for r in pairs]
                y_r = [1 if r["actions"][ref_act]["outcome"] == "R" else 0 for r in pairs]
                diffs = [100.0 * (a - b) for a, b in zip(y_s, y_r)]
                n10 = sum(1 for a, b in zip(y_s, y_r) if a == 1 and b == 0)
                n01 = sum(1 for a, b in zip(y_s, y_r) if a == 0 and b == 1)
                pval = float(binomtest(min(n10, n01), n=n10 + n01, p=0.5).pvalue) if (n10 + n01) > 0 else 1.0
                tok_s = sum(int(r["actions"][spec].get("extra_tokens", 0)) for r in pairs)
                tok_r = sum(int(r["actions"][ref_act].get("extra_tokens", 0)) for r in pairs)
                tok_sav_pct = round(100.0 * (tok_r - tok_s) / tok_r, 2) if tok_r > 0 else 0.0
                vs_refs[ref_act] = {
                    "n": len(pairs),
                    "diff_pp": round(float(np.mean(diffs)), 2),
                    "bootstrap_95ci": _paired_bootstrap_ci(diffs),
                    "n10": n10,
                    "n01": n01,
                    "mcnemar_p": round(pval, 4),
                    "specialist_tokens": tok_s,
                    "baseline_tokens": tok_r,
                    "token_savings_pct": tok_sav_pct,
                }
            comp_entry = {
                "specialist": spec,
                "n": len(app),
                "net_acc_gain_pp": net_gain_pp,
                "repairs_w_u_to_r": repairs,
                "false_damage_r_to_w_u": damage,
                "damage_covered": repairs >= damage,
                "vs": vs_refs,
            }
            paired_by_state[st]["comparisons"].append(comp_entry)

            # Check qualifying specialist on failure states S1..S4
            if st != "S5_seemingly_reliable" and len(app) >= 5 and "budget_sc" in vs_refs and "extra_cot" in vs_refs:
                v_bsc = vs_refs["budget_sc"]
                v_cot = vs_refs["extra_cot"]
                beats_acc = v_bsc["diff_pp"] >= 5.0 and v_cot["diff_pp"] >= 5.0
                clear_cost_adv = (
                    net_gain_pp > 0.0
                    and v_bsc["diff_pp"] >= -2.0
                    and v_cot["diff_pp"] >= -2.0
                    and v_bsc["token_savings_pct"] >= 30.0
                )
                if (beats_acc or clear_cost_adv) and repairs >= damage:
                    qualifying_states.setdefault(st, []).append(
                        {
                            "specialist": spec,
                            "beats_acc": beats_acc,
                            "clear_cost_adv": clear_cost_adv,
                            "diff_vs_budget_sc": v_bsc["diff_pp"],
                            "net_acc_gain_pp": net_gain_pp,
                        }
                    )

    for st in qualifying_states:
        qualifying_states[st].sort(
            key=lambda x: (x["beats_acc"], x["diff_vs_budget_sc"], x["net_acc_gain_pp"]),
            reverse=True,
        )

    distinct_winners = {
        opts[0]["specialist"]
        for opts in qualifying_states.values()
        if opts
    }
    lrt_sig = bool(adj_lrt.get("valid") and adj_lrt["p_value"] < 0.05)
    # Check if Budget-SC dominates everywhere (no state has a qualifying specialist beating Budget-SC)
    budget_sc_dominates = len(records) >= 20 and len(qualifying_states) == 0

    if lrt_sig and len(qualifying_states) >= 2 and len(distinct_winners) >= 2:
        verdict = "GO"
    elif budget_sc_dominates or (len(records) >= 40 and len(qualifying_states) < 2 and not lrt_sig):
        verdict = "NO-GO"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "n_problems": len(records),
        "state_counts": {st: len(sub) for st, sub in sorted(by_state.items())},
        "interaction_lrt_unadjusted": unadj_lrt,
        "interaction_lrt_baseline_adjusted": adj_lrt,
        "paired_by_state": paired_by_state,
        "qualifying_failure_states": qualifying_states,
        "distinct_winning_specialists": sorted(distinct_winners),
        "budget_sc_dominates": budget_sc_dominates,
        "verdict": verdict,
    }
