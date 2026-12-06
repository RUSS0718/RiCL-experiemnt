"""Isolated math evaluator with equivalence-aware wrong-answer clustering."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ricl_experiment.evaluation.answer import (
    AnswerStatus,
    answers_equivalent,
    classify_answer,
    extract_final_answer,
    normalize_answer,
)
from ricl_vnext.core.evaluation_contract import EvalResult

EVALUATOR_ID = "math-sympy-isolated-v1"
EVALUATOR_VERSION = "1.0.0"


def _strip_latex_text_wrappers(val: str | None) -> str | None:
    if val is None:
        return None
    s = val.strip()
    s = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\dfrac\b", r"\\frac", s)
    s = re.sub(r"\\tfrac\b", r"\\frac", s)
    return s.strip() or None


def evaluate_math_output(
    *,
    task_id: str,
    arm: str,
    repeat: int,
    output_text: str | None,
    answer_key_dir: Path,
) -> EvalResult:
    """Evaluate a solver terminal output against the isolated math answer key."""
    key_file = answer_key_dir / f"{task_id.replace('/', '_')}.json"
    if not key_file.exists():
        return EvalResult(
            task_id=task_id,
            arm=arm,
            repeat=repeat,
            eval_status="evaluator_error",
            y_true=None,
            evaluator_id=EVALUATOR_ID,
            evaluator_version=EVALUATOR_VERSION,
            reason=f"missing answer key file for {task_id}",
        )
    gold_obj = json.loads(key_file.read_text(encoding="utf-8"))
    gold = _strip_latex_text_wrappers(str(gold_obj.get("answer") or ""))

    if output_text is None or not output_text.strip():
        return EvalResult(
            task_id=task_id,
            arm=arm,
            repeat=repeat,
            eval_status="evaluated",
            y_true=0,
            evaluator_id=EVALUATOR_ID,
            evaluator_version=EVALUATOR_VERSION,
            reason="no_evaluable_output",
            details={"extracted": None, "normalized": None, "status": AnswerStatus.NO_EVALUABLE_OUTPUT.value},
        )

    decision = classify_answer(output_text, gold)
    extracted = _strip_latex_text_wrappers(decision.extracted_answer or extract_final_answer(output_text))
    norm = normalize_answer(extracted)

    if decision.status == AnswerStatus.CORRECT:
        return EvalResult(
            task_id=task_id,
            arm=arm,
            repeat=repeat,
            eval_status="evaluated",
            y_true=1,
            evaluator_id=EVALUATOR_ID,
            evaluator_version=EVALUATOR_VERSION,
            reason="correct",
            details={"extracted": extracted, "normalized": norm},
        )
    if decision.status == AnswerStatus.INCORRECT:
        return EvalResult(
            task_id=task_id,
            arm=arm,
            repeat=repeat,
            eval_status="evaluated",
            y_true=0,
            evaluator_id=EVALUATOR_ID,
            evaluator_version=EVALUATOR_VERSION,
            reason="incorrect",
            details={"extracted": extracted, "normalized": norm},
        )

    # Fallback check on the final extracted answer when multiple intermediate boxes or extra wrappers appear.
    if extracted is not None and gold:
        eq = answers_equivalent(extracted, gold)
        if eq is True:
            return EvalResult(
                task_id=task_id,
                arm=arm,
                repeat=repeat,
                eval_status="evaluated",
                y_true=1,
                evaluator_id=EVALUATOR_ID,
                evaluator_version=EVALUATOR_VERSION,
                reason="correct_final_extracted",
                details={"extracted": extracted, "normalized": norm},
            )
        if eq is False:
            return EvalResult(
                task_id=task_id,
                arm=arm,
                repeat=repeat,
                eval_status="evaluated",
                y_true=0,
                evaluator_id=EVALUATOR_ID,
                evaluator_version=EVALUATOR_VERSION,
                reason="incorrect_final_extracted",
                details={"extracted": extracted, "normalized": norm},
            )
        # Deterministic string fallback for comma-separated tuples / set notation if normalized exactly matches
        norm_g = normalize_answer(gold)
        if norm and norm_g and norm == norm_g:
            return EvalResult(
                task_id=task_id,
                arm=arm,
                repeat=repeat,
                eval_status="evaluated",
                y_true=1,
                evaluator_id=EVALUATOR_ID,
                evaluator_version=EVALUATOR_VERSION,
                reason="correct_exact_norm",
                details={"extracted": extracted, "normalized": norm},
            )
        if norm and norm_g:
            return EvalResult(
                task_id=task_id,
                arm=arm,
                repeat=repeat,
                eval_status="evaluated",
                y_true=0,
                evaluator_id=EVALUATOR_ID,
                evaluator_version=EVALUATOR_VERSION,
                reason=decision.reason or "unequivalent_symbolic",
                details={"extracted": extracted, "normalized": norm},
            )

    return EvalResult(
        task_id=task_id,
        arm=arm,
        repeat=repeat,
        eval_status="eval_unknown",
        y_true=None,
        evaluator_id=EVALUATOR_ID,
        evaluator_version=EVALUATOR_VERSION,
        reason=decision.reason or "unextractable_final_answer",
        details={"extracted": extracted, "normalized": norm},
    )


def cluster_wrong_answers(answers: list[str | None]) -> list[str | None]:
    """Assign equivalence-aware cluster IDs ('W0', 'W1', ...) to non-empty answers.

    Uses `answers_equivalent` so `\frac{1}{2}` and `0.5` share a wrong cluster ID.
    """
    representatives: list[str] = []
    clusters: list[str | None] = []
    for raw in answers:
        cleaned = _strip_latex_text_wrappers(raw)
        norm = normalize_answer(cleaned)
        if not cleaned or not norm:
            clusters.append(None)
            continue
        assigned: str | None = None
        for idx, rep in enumerate(representatives):
            if norm == normalize_answer(rep):
                assigned = f"W{idx}"
                break
            eq = answers_equivalent(cleaned, rep)
            if eq is True:
                assigned = f"W{idx}"
                break
        if assigned is None:
            assigned = f"W{len(representatives)}"
            representatives.append(cleaned)
        clusters.append(assigned)
    return clusters
