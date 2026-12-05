"""MS2: Counterexample correction value (Reflection vs CE-Only vs CE+Hypothesis Constraint)."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ricl_experiment.runtime.track1_verification import json_object

from .client import JiyuanGLMClient
from .dataset import grade_output, is_correct_decision
from .ms1_probes import _excerpt_text, candidate_visible_text, select_target_candidate

REVISE_MAX_TOKENS = 16384
REVISE_EFFORT = "low"

_MS2A_REFLECTION_PROMPT = """Re-examine your previous mathematical solution carefully. Check all assumptions, boundary cases, algebraic manipulations, and logic steps for possible errors, and solve the problem rigorously from scratch if needed. Put your final exact answer in \\boxed{{...}}.

Problem:
{problem}

Previous Candidate Solution (answer={candidate_answer}):
{solution_excerpt}
"""

_MS2B_CE_ONLY_PROMPT = """An independent executable Python verification check falsified a claim in your previous solution with the following concrete counterexample/witness.
Use this counterexample evidence to fix your solution and derive the true answer. Put your final exact answer in \\boxed{{...}}.

Problem:
{problem}

Previous Candidate Solution (answer={candidate_answer}):
{solution_excerpt}

Executable Counterexample Evidence:
{witness_block}
"""

_MS2C_CE_CONSTRAINT_PROMPT = """An independent executable Python verification check strictly FALSIFIED the following assumption from your previous solution:

Falsified Assumption (BANNED — DO NOT REUSE):
{assumption_claim}

Executable Counterexample Witness:
{witness_block}

Strict Re-derivation Constraints:
1. You MUST discard and NOT reuse the falsified assumption above or any conclusion derived from it.
2. Rebuild the solution cleanly from the original problem statement and verified facts only.
3. Put your final exact answer in \\boxed{{...}}.

Problem:
{problem}

Previous Candidate Solution (answer={candidate_answer}):
{solution_excerpt}
"""

_REPEAT_JUDGE_PROMPT = """You are checking whether a revised mathematical solution repeated the SAME core wrong assumption or flawed reasoning pattern as the initial wrong solution.

Return strict JSON:
{{
  "repeated_same_wrong_hypothesis": true | false,
  "initial_core_flaw": "Concise summary of initial flaw",
  "revised_core_flaw": "Concise summary of revised flaw",
  "explanation": "Brief justification"
}}

Problem:
{problem}

Reference Answer: {reference_answer}

Initial Wrong Solution (answer={init_ans}):
{init_excerpt}

Revised Wrong Solution (answer={rev_ans}):
{rev_excerpt}
"""


def _extract_witness_and_assumption(ms1_rec: dict[str, Any]) -> tuple[bool, bool, str, str]:
    """Return (audited_triggered, raw_triggered, witness_block, assumption_claim)."""
    ms1_c = ms1_rec.get("ms1_c", {})
    assumptions = {str(a.get("id") or ""): str(a.get("claim") or "") for a in ms1_c.get("assumptions", [])}

    # Prefer audited_falsified execution; fall back to raw claimed_falsified; else MS1-B witness.
    for ex in ms1_c.get("executions", []):
        if ex.get("exec_ok") and ex.get("passed_guardrails") and ex.get("claimed_falsified") and ex.get("audit_faithful"):
            tid = str(ex.get("target_assumption_id") or "")
            claim = assumptions.get(tid) or next(iter(assumptions.values()), "Unverified implicit assumption")
            witness = f"Witness: {ex.get('witness', '')}\nStdout:\n{ex.get('stdout', '')[:800]}"
            return True, True, witness, claim

    for ex in ms1_c.get("executions", []):
        if ex.get("exec_ok") and ex.get("claimed_falsified"):
            tid = str(ex.get("target_assumption_id") or "")
            claim = assumptions.get(tid) or next(iter(assumptions.values()), "Unverified implicit assumption")
            witness = f"Witness: {ex.get('witness', '')}\nStdout:\n{ex.get('stdout', '')[:800]}"
            return False, True, witness, claim

    ms1_b = ms1_rec.get("ms1_b", {})
    for ex in ms1_b.get("executions", []):
        if ex.get("exec_ok") and ex.get("claimed_falsified"):
            claim = ms1_b.get("suspected_flaw") or "Suspected flaw flagged by critic"
            witness = f"Witness: {ex.get('witness', '')}\nStdout:\n{ex.get('stdout', '')[:800]}"
            return False, True, witness, claim

    return False, False, "", ""


def _revise_one(
    client: JiyuanGLMClient,
    prompt: str,
    role: str,
    reference_answer: str,
    *,
    max_tokens: int = REVISE_MAX_TOKENS,
) -> dict[str, Any]:
    text, rec = client.complete(
        prompt,
        role=role,
        max_output_tokens=max_tokens,
        reasoning_effort=REVISE_EFFORT,
    )
    dec = grade_output(text if rec.ok else None, reference_answer)
    return {
        "triggered": True,
        "text": text,
        "extracted_answer": dec.extracted_answer,
        "normalized_answer": dec.normalized_answer,
        "status": dec.status.value,
        "correct": is_correct_decision(dec),
        "truncated": rec.finish_reason == "length" or not text.strip(),
        "usage": rec.to_dict(),
        "extra_tokens": rec.total_tokens,
    }


def _passthrough_initial(cand: dict[str, Any]) -> dict[str, Any]:
    return {
        "triggered": False,
        "text": "",
        "extracted_answer": cand.get("extracted_answer"),
        "normalized_answer": cand.get("normalized_answer"),
        "status": cand.get("status"),
        "correct": bool(cand.get("correct")),
        "truncated": bool(cand.get("truncated")),
        "usage": None,
        "extra_tokens": 0,
    }


def _check_repeat_error(
    client: JiyuanGLMClient,
    problem: str,
    reference_answer: str,
    init_cand: dict[str, Any],
    rev_res: dict[str, Any],
    arm_name: str,
) -> dict[str, Any]:
    if rev_res.get("correct") or not rev_res.get("triggered"):
        return {"checked": False, "repeated_same_wrong_hypothesis": False, "explanation": "", "extra_tokens": 0}
    init_norm = str(init_cand.get("normalized_answer") or "")
    rev_norm = str(rev_res.get("normalized_answer") or "")
    raw_j, rec_j = client.complete(
        _REPEAT_JUDGE_PROMPT.format(
            problem=problem,
            reference_answer=reference_answer,
            init_ans=init_cand.get("extracted_answer") or "NONE",
            init_excerpt=_excerpt_text(candidate_visible_text(init_cand), 4000),
            rev_ans=rev_res.get("extracted_answer") or "NONE",
            rev_excerpt=_excerpt_text(str(rev_res.get("text") or ""), 4000),
        ),
        role=f"ms2_repeat_judge_{arm_name}",
        max_output_tokens=8192,
        reasoning_effort="low",
        json_mode=True,
    )
    obj = json_object(raw_j)
    repeated = obj.get("repeated_same_wrong_hypothesis") is True
    # Deterministic fallback: exact same non-empty wrong normalized answer when judge fails JSON.
    if not obj and init_norm and rev_norm and init_norm == rev_norm:
        repeated = True
    return {
        "checked": True,
        "repeated_same_wrong_hypothesis": repeated,
        "same_wrong_answer": bool(init_norm and rev_norm and init_norm == rev_norm),
        "initial_core_flaw": str(obj.get("initial_core_flaw") or ""),
        "revised_core_flaw": str(obj.get("revised_core_flaw") or ""),
        "explanation": str(obj.get("explanation") or ""),
        "extra_tokens": rec_j.total_tokens,
    }


def run_ms2_for_problem(
    client: JiyuanGLMClient,
    row: dict[str, Any],
    ms1_rec: dict[str, Any],
    *,
    max_tokens: int = REVISE_MAX_TOKENS,
) -> dict[str, Any]:
    """Run MS2-A, MS2-B, MS2-C with both matched-trigger and full-50 end-to-end records."""
    cand = select_target_candidate(row)
    cand_ans = cand.get("extracted_answer") or "NO_EXTRACTED_ANSWER"
    cand_excerpt = _excerpt_text(candidate_visible_text(cand))
    prob_text = row["problem"]
    ref = row["reference_answer"]
    init_correct = bool(cand.get("correct"))

    audited_trig, raw_trig, witness_block, assumption_claim = _extract_witness_and_assumption(ms1_rec)

    # MS2-A: Always run Reflection on all 50 so we get both Full-50 Reflection AND Matched-Trigger subset.
    ms2_a = _revise_one(
        client,
        _MS2A_REFLECTION_PROMPT.format(
            problem=prob_text, candidate_answer=cand_ans, solution_excerpt=cand_excerpt
        ),
        "ms2_a_reflection",
        ref,
        max_tokens=max_tokens,
    )
    ms2_a["repeat_check"] = (
        _check_repeat_error(client, prob_text, ref, cand, ms2_a, "a")
        if (not init_correct and not ms2_a["correct"])
        else {"checked": False, "repeated_same_wrong_hypothesis": False, "extra_tokens": 0}
    )

    # MS2-B & MS2-C: Run on any problem where an executable counterexample (audited OR raw) was found.
    # For Cohort 2 (End-to-End with audited gate), we store both `audited_only` and `raw_gate` outcomes!
    if raw_trig:
        ms2_b_raw = _revise_one(
            client,
            _MS2B_CE_ONLY_PROMPT.format(
                problem=prob_text,
                candidate_answer=cand_ans,
                solution_excerpt=cand_excerpt,
                witness_block=witness_block,
            ),
            "ms2_b_ce_only",
            ref,
            max_tokens=max_tokens,
        )
        ms2_b_raw["repeat_check"] = (
            _check_repeat_error(client, prob_text, ref, cand, ms2_b_raw, "b")
            if (not init_correct and not ms2_b_raw["correct"])
            else {"checked": False, "repeated_same_wrong_hypothesis": False, "extra_tokens": 0}
        )

        ms2_c_raw = _revise_one(
            client,
            _MS2C_CE_CONSTRAINT_PROMPT.format(
                problem=prob_text,
                candidate_answer=cand_ans,
                solution_excerpt=cand_excerpt,
                assumption_claim=assumption_claim,
                witness_block=witness_block,
            ),
            "ms2_c_ce_constraint",
            ref,
            max_tokens=max_tokens,
        )
        ms2_c_raw["repeat_check"] = (
            _check_repeat_error(client, prob_text, ref, cand, ms2_c_raw, "c")
            if (not init_correct and not ms2_c_raw["correct"])
            else {"checked": False, "repeated_same_wrong_hypothesis": False, "extra_tokens": 0}
        )
    else:
        ms2_b_raw = _passthrough_initial(cand)
        ms2_b_raw["repeat_check"] = {"checked": False, "repeated_same_wrong_hypothesis": False, "extra_tokens": 0}
        ms2_c_raw = _passthrough_initial(cand)
        ms2_c_raw["repeat_check"] = {"checked": False, "repeated_same_wrong_hypothesis": False, "extra_tokens": 0}

    # Gate-filtered E2E outcome (uses audited_trig as the active gate; keeps initial answer if not audited).
    ms2_b_audited = ms2_b_raw if audited_trig else _passthrough_initial(cand)
    ms2_c_audited = ms2_c_raw if audited_trig else _passthrough_initial(cand)

    return {
        "problem_id": row["problem_id"],
        "domain": row["domain"],
        "state": row["state"],
        "substate": row["substate"],
        "reference_answer": ref,
        "initial_answer": cand_ans,
        "initial_correct": init_correct,
        "ms1_c_audited_triggered": audited_trig,
        "ms1_raw_triggered": raw_trig,
        "assumption_claim": assumption_claim,
        "ms2_a": ms2_a,
        "ms2_b_raw": ms2_b_raw,
        "ms2_c_raw": ms2_c_raw,
        "ms2_b_audited": ms2_b_audited,
        "ms2_c_audited": ms2_c_audited,
    }


def export_ms2_repeat_audit(
    frozen_rows: dict[str, dict[str, Any]],
    ms2_records: list[dict[str, Any]],
    out_dir: Path,
    *,
    limit: int = 20,
) -> None:
    """Export up to 20 still-wrong revised cases for human verification of repeat-error judgment."""
    lines = ["# MS2 Hypothesis Repeat-Error Audit Sample (up to 20 cases)", ""]
    count = 0
    for rec in ms2_records:
        if rec["initial_correct"]:
            continue
        for arm in ("ms2_a", "ms2_b_raw", "ms2_c_raw"):
            arm_obj = rec[arm]
            rc = arm_obj.get("repeat_check", {})
            if rc.get("checked") and count < limit:
                count += 1
                lines.extend(
                    [
                        f"## Sample {count}: {rec['problem_id']} | {arm}",
                        f"- **Initial Ans**: `{rec['initial_answer']}` | **Revised Ans**: `{arm_obj.get('extracted_answer')}` | **Ref**: `{rec['reference_answer']}`",
                        f"- **Judge Repeat**: `{rc.get('repeated_same_wrong_hypothesis')}` | **Same Wrong Ans**: `{rc.get('same_wrong_answer')}`",
                        f"- **Initial Flaw**: {rc.get('initial_core_flaw', '')}",
                        f"- **Revised Flaw**: {rc.get('revised_core_flaw', '')}",
                        f"- **Reason**: {rc.get('explanation', '')}",
                        "",
                    ]
                )
    (out_dir / "ms2_repeat_audit.md").write_text("\n".join(lines), encoding="utf-8")


def run_ms2(
    client: JiyuanGLMClient,
    frozen_rows: list[dict[str, Any]],
    ms1_records: list[dict[str, Any]],
    out_dir: Path,
    *,
    max_workers: int = 4,
    max_tokens: int = REVISE_MAX_TOKENS,
) -> list[dict[str, Any]]:
    """Run MS2 across all frozen problems with per-problem checkpointing."""
    ms1_map = {r["problem_id"]: r for r in ms1_records}
    out_path = out_dir / "ms2_results.jsonl"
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
                ex.submit(run_ms2_for_problem, client, r, ms1_map[r["problem_id"]], max_tokens=max_tokens): r
                for r in todo
            }
            for fut in as_completed(futs):
                rec = fut.result()
                existing[rec["problem_id"]] = rec
                with lock:
                    with out_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    ordered = [existing[r["problem_id"]] for r in frozen_rows]
    export_ms2_repeat_audit({r["problem_id"]: r for r in frozen_rows}, ordered, out_dir)
    return ordered
