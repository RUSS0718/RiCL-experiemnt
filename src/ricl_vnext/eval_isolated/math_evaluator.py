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
    s = re.sub(r"\\(?:displaystyle|textstyle)\b", "", s)
    s = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\dfrac\b", r"\\frac", s)
    s = re.sub(r"\\tfrac\b", r"\\frac", s)
    s = s.replace(r"\$", "")
    s = s.replace("\\ ", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip() or None


def canonicalize_yes_no(val: str | None) -> str | None:
    """Extract canonical 'yes' or 'no' from unambiguous yes/no phrasings."""
    cleaned = _strip_latex_text_wrappers(val)
    if not cleaned:
        return None
    low = cleaned.lower()
    if re.search(r"\byes\s*(?:/|or)\s*no\b", low):
        return None
    stripped_punct = low.rstrip(".!").strip()
    if stripped_punct in {"yes", "no"}:
        return stripped_punct
    m = re.match(r"^(yes|no)(?:$|[\s,.:;—–-])", low)
    if m:
        return m.group(1)
    return None


def vnext_answers_equivalent(left: str | None, right: str | None) -> bool | None:
    """Equivalence check for vNext math answers, extending closed-answer-v1 safely."""
    clean_l = _strip_latex_text_wrappers(left)
    clean_r = _strip_latex_text_wrappers(right)
    if not clean_l or not clean_r:
        return None

    exact_l = clean_l.rstrip(".!").strip().lower() in {"yes", "no"}
    exact_r = clean_r.rstrip(".!").strip().lower() in {"yes", "no"}
    if exact_l or exact_r:
        yn_l = canonicalize_yes_no(clean_l)
        yn_r = canonicalize_yes_no(clean_r)
        if yn_l is not None and yn_r is not None:
            return yn_l == yn_r

    norm_l = normalize_answer(clean_l)
    norm_r = normalize_answer(clean_r)
    if norm_l and norm_r and norm_l == norm_r:
        return True
    return answers_equivalent(clean_l, clean_r)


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
        eq = vnext_answers_equivalent(extracted, gold)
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

    Uses `vnext_answers_equivalent` so `\frac{1}{2}` and `0.5` share a wrong cluster ID.
    """
    representatives: list[str] = []
    clusters: list[str | None] = []
    for raw in answers:
        cleaned = _strip_latex_text_wrappers(raw)
        norm = normalize_answer(cleaned)
        if not cleaned or not norm:
            clusters.append(None)
            continue
        rep_cand = canonicalize_yes_no(cleaned) or cleaned
        assigned: str | None = None
        for idx, rep in enumerate(representatives):
            if vnext_answers_equivalent(rep_cand, rep) is True:
                assigned = f"W{idx}"
                break
        if assigned is None:
            assigned = f"W{len(representatives)}"
            representatives.append(rep_cand)
        clusters.append(assigned)
    return clusters
