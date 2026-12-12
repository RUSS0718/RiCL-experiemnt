"""Independent non-saturated dev dataset loader, grading, and domain tagging."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ricl_experiment.evaluation.answer import (
    AnswerDecision,
    AnswerStatus,
    answers_equivalent,
    classify_answer,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = REPO_ROOT / "data"
FROZEN_200_PATH = REPO_ROOT / "results" / "track2-frozen200" / "dataset" / "problems.jsonl"
HARD_310_PATH = DATA_ROOT / "track3-hard310" / "problems.jsonl"
PILOT50_DIR = DATA_ROOT / "track3-pilot50-hard"
PILOT80_DIR = DATA_ROOT / "track3-pilot80"


@dataclass(frozen=True)
class MathProblem:
    """One math competition problem with reference answer and domain tag."""

    problem_id: str
    source: str
    difficulty_tag: str
    question_group_id: str
    problem: str
    reference_answer: str
    domain: str
    pool: str


_DOMAIN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "geometry",
        re.compile(
            r"\b(?:triangle|circle|polygon|quadrilateral|pentagon|hexagon|tetrahedron|"
            r"sphere|angle|perpendicular|parallel|tangent|circumcircle|incircle|"
            r"centroid|orthocenter|chord|radius|area|perimeter|altitude|bisector|"
            r"collinear|concyclic|euclidean|coordinate)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "number_theory",
        re.compile(
            r"\b(?:prime|divisible|divides|divisor|gcd|lcm|modulo|mod|congruent|"
            r"remainder|integer|integers|coprime|totient|diophantine|digit|digits|"
            r"base\s+\d+|perfect\s+square|perfect\s+cube|power\s+of)\b|\\pmod|\\bmod",
            re.IGNORECASE,
        ),
    ),
    (
        "combinatorics",
        re.compile(
            r"\b(?:how\s+many|ways|subset|subsets|permutation|permutations|combination|"
            r"graph|vertex|vertices|edge|edges|tree|board|grid|chessboard|tile|tiling|"
            r"color|coloring|colour|game|strategy|player|probability|expected|"
            r"sequence\s+of\s+coins|arrange|arrangement|tournament|bijection)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "algebra",
        re.compile(
            r"\b(?:polynomial|polynomials|roots|equation|inequality|real\s+numbers|"
            r"complex\s+numbers|function|functions|sequence|series|limit|matrix|"
            r"determinant|minimum|maximum|minimize|maximize|supremum|infimum|"
            r"logarithm|exponential|trigonometric|sin|cos|tan)\b",
            re.IGNORECASE,
        ),
    ),
]


def classify_math_domain(problem_text: str) -> str:
    """Assign a coarse deterministic math subdomain based on problem wording."""
    scores: dict[str, int] = {}
    for domain, pat in _DOMAIN_PATTERNS:
        hits = len(pat.findall(problem_text))
        if hits > 0:
            scores[domain] = hits
    if not scores:
        return "other"
    return max(scores.items(), key=lambda item: item[1])[0]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_forbidden_problem_ids() -> set[str]:
    """Return problem IDs from frozen/test sets that must have 0 overlap."""
    forbidden: set[str] = set()
    for p in (HARD_310_PATH, DATA_ROOT / "track2-frozen200" / "problems.jsonl", FROZEN_200_PATH):
        if p.exists():
            for row in _load_jsonl(p):
                forbidden.add(str(row["problem_id"]))
    return forbidden


def load_disjoint_dev_pool() -> list[MathProblem]:
    """Load pilot50-hard first, followed by disjoint problems from pilot80."""
    forbidden = load_forbidden_problem_ids()
    seen: set[str] = set()
    pool: list[MathProblem] = []

    for pool_name, folder in (("pilot50_hard", PILOT50_DIR), ("pilot80_disjoint", PILOT80_DIR)):
        probs = _load_jsonl(folder / "problems.jsonl")
        ans_rows = _load_jsonl(folder / "answer_key.jsonl")
        ans_map = {str(r["problem_id"]): str(r["reference_answer"]) for r in ans_rows}
        for row in probs:
            pid = str(row["problem_id"])
            if pid in forbidden:
                raise AssertionError(
                    f"Contamination detected: {pid} from {pool_name} overlaps test/frozen sets!"
                )
            if pid in seen:
                continue
            seen.add(pid)
            text = str(row["problem"])
            pool.append(
                MathProblem(
                    problem_id=pid,
                    source=str(row.get("source", "")),
                    difficulty_tag=str(row.get("difficulty_tag", "unknown")),
                    question_group_id=str(row.get("question_group_id", pid)),
                    problem=text,
                    reference_answer=ans_map[pid],
                    domain=classify_math_domain(text),
                    pool=pool_name,
                )
            )
    return pool


def _clean_latex_answer(value: str | None) -> str:
    """Normalize common LaTeX variants (\\dfrac, \\tfrac, \\%, spacing, var=) safely."""
    if not value:
        return ""
    cleaned = str(value).strip()
    cleaned = re.sub(r"^\\\(|\\\)$", "", cleaned).strip().strip("$").strip()
    cleaned = (
        cleaned.replace(r"\dfrac", r"\frac")
        .replace(r"\tfrac", r"\frac")
        .replace(r"\,", "")
        .replace(r"\;", "")
        .replace(r"\ ", "")
        .replace(r"\%", "")
    )
    cleaned = re.sub(r"^[a-zA-Z]\s*=\s*", "", cleaned)
    cleaned = re.sub(r"\\text\s*\{([^{}]+)\}", r"\1", cleaned)
    cleaned = cleaned.replace(",", "")
    return cleaned.strip()


def grade_output(output: str | None, reference_answer: str) -> AnswerDecision:
    """Grade one response strictly using the repository's frozen evaluator plus safe LaTeX cleanup."""
    decision = classify_answer(output, reference_answer)
    if decision.status == AnswerStatus.BLIND_REVIEW and decision.extracted_answer:
        cleaned = _clean_latex_answer(decision.extracted_answer)
        cleaned_ref = _clean_latex_answer(reference_answer)
        if cleaned and cleaned_ref and cleaned == cleaned_ref:
            return AnswerDecision(
                AnswerStatus.CORRECT,
                decision.extracted_answer,
                cleaned,
                reason="cleaned_exact_match",
            )
        eq = answers_equivalent(cleaned, cleaned_ref)
        if eq is True:
            return AnswerDecision(
                AnswerStatus.CORRECT,
                decision.extracted_answer,
                cleaned,
                reason="cleaned_equivalence_pass",
            )
        if eq is False:
            return AnswerDecision(
                AnswerStatus.INCORRECT,
                decision.extracted_answer,
                cleaned,
                reason="cleaned_equivalence_fail",
            )
    return decision


def is_correct_decision(decision: AnswerDecision) -> bool:
    return decision.status == AnswerStatus.CORRECT


def are_answers_equivalent(ans_a: str | None, ans_b: str | None) -> bool:
    if not ans_a or not ans_b:
        return False
    ca, cb = _clean_latex_answer(ans_a), _clean_latex_answer(ans_b)
    if ca and cb and ca == cb:
        return True
    if ca and cb and answers_equivalent(ca, cb) is True:
        return True
    res = answers_equivalent(ans_a, ans_b)
    if res is True:
        return True
    return ans_a.strip() == ans_b.strip()
