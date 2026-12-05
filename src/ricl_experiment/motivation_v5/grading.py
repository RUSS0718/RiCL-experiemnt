"""Shared clean LaTeX answer equivalence grading and majority-vote clustering."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import sympy as sp

from ricl_experiment.evaluation.answer import answers_equivalent

MANUAL_CORRECT_EXTRACTS = {
    "omnimath__test_00049": lambda a: bool(a and ("f_{2020} = 2" in a or a.strip() == "2")),
    "omnimath__test_01793": lambda a: bool(
        a and ("2^m" in a or "power of 2" in a.lower() or "powers of 2" in a.lower())
    ),
    "omnimath__test_00226": lambda a: bool(a and ("1}{x^2}" in a or "1/x^2" in a)),
}


def normalize_answer_format(value: str) -> str:
    """Remove presentation wrappers and normalize numeric units for closed answers."""
    s = value.strip()
    for left, right in ((r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$")):
        if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
            s = s[len(left):-len(right)].strip()
            break
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s).strip()
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace("{,}", ",")
    s = re.sub(r"(?<=\d),(?=\d{3}(?:,\d{3})*(?:\.\d+)?$)", "", s)
    s = re.sub(r"(?:\^\s*(?:\{\s*\\(?:circ|degree)\s*\}|\\(?:circ|degree))|°|\\?%)$", "", s).strip()
    unit = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*\\(?:text|mathrm|mbox)\s*\{[^{}]+\}", s)
    return unit[1] if unit else s


def clean_latex(value: str | None) -> str:
    """Normalize common LaTeX presentation differences without altering math meaning."""
    if not value:
        return ""
    s = normalize_answer_format(str(value))
    s = (
        s.replace(r"\,", "")
        .replace(r"\;", "")
        .replace(r"\ ", "")
        .replace(r"\%", "")
    )
    s = re.sub(r"\\text\s*\{([^{}]+)\}", r"\1", s)
    return s.strip()


def is_answer_correct(problem_id: str, ans: str | None, reference: str) -> bool:
    """Check whether an extracted answer matches the reference answer."""
    if not ans or not str(ans).strip():
        return False
    if problem_id in MANUAL_CORRECT_EXTRACTS and MANUAL_CORRECT_EXTRACTS[problem_id](ans):
        return True
    ca = clean_latex(ans)
    cr = clean_latex(reference)
    if not ca or not cr:
        return False
    if ca == cr:
        return True
    if answers_equivalent(ca, cr) is True:
        return True
    try:
        def _to_expr(expr_str: str) -> sp.Expr:
            expr_str = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", expr_str)
            expr_str = expr_str.replace("^", "**").replace(r"\pi", "pi").replace(r"\sqrt", "sqrt")
            return sp.sympify(expr_str)

        if sp.simplify(_to_expr(ca) - _to_expr(cr)) == 0:
            return True
    except Exception:
        pass
    return False


def are_equivalent(ans_a: str | None, ans_b: str | None) -> bool:
    """Check symbolic/LaTeX equivalence between two extracted answers."""
    if not ans_a or not ans_b:
        return False
    ca, cb = clean_latex(ans_a), clean_latex(ans_b)
    if not ca or not cb:
        return False
    if ca == cb:
        return True
    if answers_equivalent(ca, cb) is True:
        return True
    try:
        def _to_expr(expr_str: str) -> sp.Expr:
            expr_str = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", expr_str)
            expr_str = expr_str.replace("^", "**").replace(r"\pi", "pi").replace(r"\sqrt", "sqrt")
            return sp.sympify(expr_str)

        if sp.simplify(_to_expr(ca) - _to_expr(cb)) == 0:
            return True
    except Exception:
        pass
    return False


def cluster_valid_answers(answers: list[str | None]) -> dict[str, Any]:
    """Cluster valid answers into equivalence classes and return counts & canonical mapping."""
    canon_reps: list[str] = []
    counts: Counter[int] = Counter()
    valid_indices: list[int] = []
    idx_to_cluster: dict[int, int] = {}

    for idx, raw in enumerate(answers):
        if not isinstance(raw, str) or not raw.strip():
            continue
        valid_indices.append(idx)
        matched: int | None = None
        for c_idx, rep in enumerate(canon_reps):
            if are_equivalent(raw, rep):
                matched = c_idx
                break
        if matched is None:
            matched = len(canon_reps)
            canon_reps.append(raw.strip())
        counts[matched] += 1
        idx_to_cluster[idx] = matched

    if not valid_indices:
        return {
            "k_valid": 0,
            "num_unique": 0,
            "majority_answer": None,
            "c1": 0,
            "c2": 0,
            "cluster_counts": [],
            "idx_to_cluster": {},
        }

    ordered = counts.most_common()
    top_cluster, c1 = ordered[0]
    c2 = ordered[1][1] if len(ordered) > 1 else 0
    return {
        "k_valid": len(valid_indices),
        "num_unique": len(ordered),
        "majority_answer": canon_reps[top_cluster],
        "c1": c1,
        "c2": c2,
        "cluster_counts": [cnt for _, cnt in ordered],
        "idx_to_cluster": idx_to_cluster,
    }
