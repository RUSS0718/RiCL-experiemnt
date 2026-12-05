"""MS3: Compute-matched intervention value (Extra CoT vs Resampling/Budget-SC vs Executable Probe)."""

from __future__ import annotations

import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ricl_experiment.runtime.track1_verification import (
    audit_probe_guardrails,
    json_object,
    run_sandbox_probe,
)

from .client import JiyuanGLMClient
from .dataset import are_answers_equivalent, grade_output, is_correct_decision
from .harvest import SOLVE_PROMPT_TEMPLATE
from .ms1_probes import (
    MAX_SCRIPT_CHARS,
    MAX_SCRIPT_LINES,
    SANDBOX_TIMEOUT_S,
    _excerpt_text,
    candidate_visible_text,
)

BUDGET_LEVELS = (16384, 32768)

_EXTRA_COT_PROMPT = """Continue thinking deeply and verify your mathematical derivation carefully.
Check whether any hidden assumptions, edge cases, or calculation slips affect the result. You have an extended thinking budget — work through the problem systematically from first principles if needed, and output your final verified answer inside \\boxed{{...}}.

Problem:
{problem}

Initial Attempts:
{initial_summary}
"""

_SF_PROBE_PROMPT = """Two initial solution attempts failed or disagreed on this problem.
Write up to 2 short, deterministic Python scripts (<= 40 lines each, using ONLY `sympy`, `math`, `fractions`, `itertools`, `collections`, `functools`; NO `random`) to compute exact small-scale cases (e.g. N=1,2,3,4), verify candidate values, or resolve the disagreement directly in Python.

Return strict JSON:
{{"probes": [{{"purpose": "...", "code": "..."}}]}}

Problem:
{problem}

Initial Candidate Summary:
{initial_summary}
"""

_SF_SOLVE_WITH_EVIDENCE_PROMPT = """Solve this mathematics competition problem using the verified Python computational evidence below (and avoid repeating any falsified claims). Put your final exact answer inside \\boxed{{...}}.

Problem:
{problem}

Initial Attempts Summary:
{initial_summary}

Verified Python Sandbox Evidence:
{evidence_block}
"""


def initial_state_baseline(row: dict[str, Any]) -> tuple[str | None, bool]:
    """Return the exact K=2 initial consensus answer and correctness (CC=True, WC/SF=False)."""
    if row["state"] == "CC":
        return row["r1"].get("extracted_answer"), True
    if row["state"] == "WC":
        return row["r1"].get("extracted_answer"), False
    return None, False


def majority_vote_answers(answers: list[str | None]) -> str | None:
    """Return majority-voted answer using equivalence classes; ties break by earliest valid."""
    valid = [a for a in answers if a and str(a).strip()]
    if not valid:
        return None
    reps: list[str] = []
    counts: Counter[int] = Counter()
    for ans in valid:
        matched = None
        for idx, rep in enumerate(reps):
            if are_answers_equivalent(ans, rep):
                matched = idx
                break
        if matched is None:
            reps.append(ans)
            counts[len(reps) - 1] = 1
        else:
            counts[matched] += 1
    best_idx = max(range(len(reps)), key=lambda i: (counts[i], -i))
    return reps[best_idx]


def _grade_extracted(ans: str | None, ref: str) -> bool:
    if not ans:
        return False
    dec = grade_output(f"\\boxed{{{ans}}}", ref)
    return is_correct_decision(dec)


def _format_initial_summary(row: dict[str, Any]) -> str:
    r1 = row["r1"]
    r2 = row["r2"]
    return (
        f"Route 1 (answer={r1.get('extracted_answer') or 'NONE'}):\n"
        f"{_excerpt_text(candidate_visible_text(r1), 3500)}\n\n"
        f"Route 2 (answer={r2.get('extracted_answer') or 'NONE'}):\n"
        f"{_excerpt_text(candidate_visible_text(r2), 3500)}"
    )


def _evaluate_within_budget(
    events: list[dict[str, Any]],
    init_ans: str | None,
    init_correct: bool,
    ref: str,
    budget_cap: int,
    *,
    mode: str,
    init_answers: list[str | None],
) -> dict[str, Any]:
    """Replay recorded actions strictly up to `budget_cap` tokens."""
    spent = 0
    accepted_ans = init_ans
    accepted_correct = init_correct
    samples = list(init_answers)

    for ev in events:
        tok = int(ev.get("tokens", 0))
        if spent + tok > budget_cap:
            break
        spent += tok
        if mode == "resampling":
            samples.append(ev.get("answer"))
            voted = majority_vote_answers(samples)
            if voted is not None:
                accepted_ans = voted
                accepted_correct = _grade_extracted(voted, ref)
        else:
            if ev.get("updates_answer") and ev.get("answer"):
                accepted_ans = ev["answer"]
                accepted_correct = bool(ev["correct"])

    return {
        "budget_cap": budget_cap,
        "extra_tokens_used": spent,
        "final_answer": accepted_ans,
        "correct": accepted_correct,
    }


def run_ms3_for_problem(
    client: JiyuanGLMClient,
    row: dict[str, Any],
    ms1_rec: dict[str, Any],
    ms2_rec: dict[str, Any],
    *,
    solve_max_tokens: int = 16384,
) -> dict[str, Any]:
    """Run MS3-A (Extra CoT), MS3-B (Resampling/Budget-SC), MS3-C (Executable Probe) on one problem."""
    prob_text = row["problem"]
    ref = row["reference_answer"]
    init_ans, init_correct = initial_state_baseline(row)
    init_summary = _format_initial_summary(row)
    init_answers = [row["r1"].get("extracted_answer"), row["r2"].get("extracted_answer")]

    # --- MS3-A: Extra CoT (up to 4 pure-text continuation turns within 32k) ---
    events_a: list[dict[str, Any]] = []
    spent_a = 0
    for turn in (1, 2, 3, 4):
        rem = BUDGET_LEVELS[-1] - spent_a
        if rem < 4096:
            break
        call_max = min(solve_max_tokens, max(4096, rem))
        prompt_a = _EXTRA_COT_PROMPT.format(
            problem=prob_text,
            initial_summary=init_summary if turn == 1 else _excerpt_text(events_a[-1]["text"], 5000),
        )
        text_a, rec_a = client.complete(
            prompt_a,
            role=f"ms3_a_extra_cot_t{turn}",
            max_output_tokens=call_max,
            reasoning_effort="low",
        )
        dec_a = grade_output(text_a if rec_a.ok else None, ref)
        spent_a += rec_a.total_tokens
        events_a.append(
            {
                "turn": turn,
                "tokens": rec_a.total_tokens,
                "answer": dec_a.extracted_answer,
                "correct": is_correct_decision(dec_a),
                "updates_answer": bool(dec_a.extracted_answer),
                "text": text_a,
                "usage": rec_a.to_dict(),
            }
        )

    # --- MS3-B: Independent Resampling / Budget-SC (sample R3..R6 within 32k) ---
    events_b: list[dict[str, Any]] = []
    spent_b = 0
    for r_idx in (3, 4, 5, 6):
        rem = BUDGET_LEVELS[-1] - spent_b
        if rem < 4096:
            break
        call_max = min(solve_max_tokens, max(4096, rem))
        text_b, rec_b = client.complete(
            SOLVE_PROMPT_TEMPLATE.format(problem=prob_text),
            role=f"ms3_b_resample_r{r_idx}",
            max_output_tokens=call_max,
            reasoning_effort="low",
        )
        dec_b = grade_output(text_b if rec_b.ok else None, ref)
        spent_b += rec_b.total_tokens
        events_b.append(
            {
                "route": f"R{r_idx}",
                "tokens": rec_b.total_tokens,
                "answer": dec_b.extracted_answer,
                "correct": is_correct_decision(dec_b),
                "usage": rec_b.to_dict(),
            }
        )

    # --- MS3-C: Executable Probe + Targeted Intervention ---
    # Reuses MS1-C probe cost cleanly + MS2-C revision cost when triggered on CC/WC;
    # for SF, runs a dedicated scale/disagreement executable probe + evidence-guided solve.
    events_c: list[dict[str, Any]] = []
    ms1c_tok = int(ms1_rec["ms1_c"].get("extra_tokens", 0))
    events_c.append(
        {
            "step": "ms1_c_active_probe",
            "tokens": ms1c_tok,
            "updates_answer": False,
            "answer": None,
            "correct": init_correct,
        }
    )
    if row["state"] in ("CC", "WC"):
        if ms2_rec.get("ms1_c_audited_triggered"):
            rev_c = ms2_rec["ms2_c_audited"]
            events_c.append(
                {
                    "step": "ms2_c_targeted_fix",
                    "tokens": int(rev_c.get("extra_tokens", 0)),
                    "updates_answer": bool(rev_c.get("extracted_answer")),
                    "answer": rev_c.get("extracted_answer"),
                    "correct": bool(rev_c.get("correct")),
                }
            )
    else:
        # SF: If MS1-C already got an audited falsification + MS2-C fix, use it; otherwise run SF probe + evidence solve.
        if ms2_rec.get("ms1_c_audited_triggered"):
            rev_c = ms2_rec["ms2_c_audited"]
            events_c.append(
                {
                    "step": "ms2_c_sf_fix",
                    "tokens": int(rev_c.get("extra_tokens", 0)),
                    "updates_answer": bool(rev_c.get("extracted_answer")),
                    "answer": rev_c.get("extracted_answer"),
                    "correct": bool(rev_c.get("correct")),
                }
            )
        else:
            raw_sp, rec_sp = client.complete(
                _SF_PROBE_PROMPT.format(problem=prob_text, initial_summary=init_summary),
                role="ms3_c_sf_probe",
                max_output_tokens=12288,
                reasoning_effort="low",
                json_mode=True,
            )
            obj_sp = json_object(raw_sp)
            probes_sp = obj_sp.get("probes") if isinstance(obj_sp.get("probes"), list) else []
            ev_lines: list[str] = []
            for idx, p in enumerate(probes_sp[:2], start=1):
                if not isinstance(p, dict):
                    continue
                code = str(p.get("code") or "").strip()
                if not code:
                    continue
                guard = audit_probe_guardrails(
                    code, max_chars=MAX_SCRIPT_CHARS, max_lines=MAX_SCRIPT_LINES
                )
                if not guard["ast_valid"] or guard["uses_random"]:
                    continue
                res = run_sandbox_probe(
                    code,
                    timeout_s=SANDBOX_TIMEOUT_S,
                    max_chars=MAX_SCRIPT_CHARS,
                    max_lines=MAX_SCRIPT_LINES,
                )
                if res.get("ok") and str(res.get("stdout") or "").strip():
                    ev_lines.append(
                        f"Probe {idx} ({p.get('purpose', '')}):\n{str(res['stdout']).strip()[:600]}"
                    )
            events_c.append(
                {
                    "step": "ms3_c_sf_probe",
                    "tokens": rec_sp.total_tokens,
                    "updates_answer": False,
                    "answer": None,
                    "correct": init_correct,
                }
            )
            evidence_text = "\n\n".join(ev_lines) if ev_lines else "No conclusive probe stdout obtained; solve carefully from first principles."
            rem_c = max(4096, min(solve_max_tokens, BUDGET_LEVELS[-1] - ms1c_tok - rec_sp.total_tokens))
            text_c, rec_c_solve = client.complete(
                _SF_SOLVE_WITH_EVIDENCE_PROMPT.format(
                    problem=prob_text,
                    initial_summary=init_summary,
                    evidence_block=evidence_text,
                ),
                role="ms3_c_sf_solve",
                max_output_tokens=rem_c,
                reasoning_effort="low",
            )
            dec_c = grade_output(text_c if rec_c_solve.ok else None, ref)
            events_c.append(
                {
                    "step": "ms3_c_sf_solve",
                    "tokens": rec_c_solve.total_tokens,
                    "updates_answer": bool(dec_c.extracted_answer),
                    "answer": dec_c.extracted_answer,
                    "correct": is_correct_decision(dec_c),
                    "had_probe_evidence": bool(ev_lines),
                }
            )

    eval_by_budget: dict[str, dict[str, Any]] = {}
    for b in BUDGET_LEVELS:
        eval_by_budget[str(b)] = {
            "ms3_a": _evaluate_within_budget(
                events_a, init_ans, init_correct, ref, b, mode="single", init_answers=init_answers
            ),
            "ms3_b": _evaluate_within_budget(
                events_b, init_ans, init_correct, ref, b, mode="resampling", init_answers=init_answers
            ),
            "ms3_c": _evaluate_within_budget(
                events_c, init_ans, init_correct, ref, b, mode="single", init_answers=init_answers
            ),
        }

    # Also record uncapped (full actual executed events) for Pareto transparency.
    eval_uncapped = {
        "ms3_a": _evaluate_within_budget(
            events_a, init_ans, init_correct, ref, 10**9, mode="single", init_answers=init_answers
        ),
        "ms3_b": _evaluate_within_budget(
            events_b, init_ans, init_correct, ref, 10**9, mode="resampling", init_answers=init_answers
        ),
        "ms3_c": _evaluate_within_budget(
            events_c, init_ans, init_correct, ref, 10**9, mode="single", init_answers=init_answers
        ),
    }

    return {
        "problem_id": row["problem_id"],
        "domain": row["domain"],
        "state": row["state"],
        "substate": row["substate"],
        "reference_answer": ref,
        "initial_answer": init_ans,
        "initial_correct": init_correct,
        "eval_by_budget": eval_by_budget,
        "eval_uncapped": eval_uncapped,
        "events_a": [{k: v for k, v in e.items() if k != "text"} for e in events_a],
        "events_b": events_b,
        "events_c": events_c,
    }


def run_ms3(
    client: JiyuanGLMClient,
    frozen_rows: list[dict[str, Any]],
    ms1_records: list[dict[str, Any]],
    ms2_records: list[dict[str, Any]],
    out_dir: Path,
    *,
    max_workers: int = 4,
    solve_max_tokens: int = 16384,
) -> list[dict[str, Any]]:
    """Run MS3 across all frozen problems with per-problem checkpointing."""
    ms1_map = {r["problem_id"]: r for r in ms1_records}
    ms2_map = {r["problem_id"]: r for r in ms2_records}
    out_path = out_dir / "ms3_results.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing[row["problem_id"]] = row

    lock = threading.Lock()
    todo = [r for r in frozen_rows if r["problem_id"] not in existing]
    if todo:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {
                ex.submit(
                    run_ms3_for_problem,
                    client,
                    r,
                    ms1_map[r["problem_id"]],
                    ms2_map[r["problem_id"]],
                    solve_max_tokens=solve_max_tokens,
                ): r
                for r in todo
            }
            for fut in as_completed(futs):
                rec = fut.result()
                existing[rec["problem_id"]] = rec
                with lock:
                    with out_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return [existing[r["problem_id"]] for r in frozen_rows]
