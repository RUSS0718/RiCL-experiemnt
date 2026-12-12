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


def _strip_outer_math_delimiters(text: str) -> str:
    s = text.strip()
    changed = True
    while changed:
        changed = False
        for left, right in ((r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$")):
            if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
                s = s[len(left):-len(right)].strip()
                changed = True
                break
        m_box = re.fullmatch(r"\\boxed\s*\{(.*)\}", s, re.DOTALL)
        if m_box:
            s = m_box.group(1).strip()
            changed = True
    return s


def _normalize_shorthand_latex(s: str) -> str:
    """Expand shorthand \\frac12, \\frac1{99}, \\frac{a}2, and \\sqrt2 into braced LaTeX."""
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*([0-9A-Za-z])(?![A-Za-z0-9{])", r"\\frac{\1}{\2}", s)
        s = re.sub(r"\\frac\s*([0-9A-Za-z])\s*\{([^{}]+)\}", r"\\frac{\1}{\2}", s)
        s = re.sub(r"\\frac\s*([0-9A-Za-z])\s*([0-9A-Za-z])(?![A-Za-z0-9{])", r"\\frac{\1}{\2}", s)
        s = re.sub(r"\\sqrt\s*([0-9A-Za-z])(?![A-Za-z0-9{])", r"\\sqrt{\1}", s)
    return s


def _scan_top_level(s: str, target_chars: frozenset[str]) -> list[int]:
    """Return indices of characters in `target_chars` at brace/bracket/paren/env depth 0."""
    positions: list[int] = []
    dp = db = dc = env = 0
    i, n = 0, len(s)
    while i < n:
        if s.startswith("\\begin", i):
            env += 1
            i += 6
            continue
        if s.startswith("\\end", i):
            env = max(0, env - 1)
            i += 4
            continue
        ch = s[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "(":
            dp += 1
        elif ch == ")":
            dp = max(0, dp - 1)
        elif ch == "[":
            db += 1
        elif ch == "]":
            db = max(0, db - 1)
        elif ch == "{":
            dc += 1
        elif ch == "}":
            dc = max(0, dc - 1)
        elif ch in target_chars and dp == 0 and db == 0 and dc == 0 and env == 0:
            positions.append(i)
        i += 1
    return positions


def _strip_top_level_lhs(s: str) -> str:
    """Strip assignment/chain LHS (e.g. `I=4`, `f(x)=x-3`, `A=B=C`) when no top-level comma list."""
    if _scan_top_level(s, frozenset({",", ";"})):
        return s
    eq_pos = [
        idx for idx in _scan_top_level(s, frozenset({"="}))
        if (idx == 0 or s[idx - 1] not in "<>!\\") and (idx + 1 >= len(s) or s[idx + 1] != "=")
    ]
    if not eq_pos:
        return s
    rhs = s[eq_pos[-1] + 1 :].strip()
    return rhs if rhs else s


def normalize_answer_format(value: str) -> str:
    """Remove presentation wrappers, thin spaces, LHS labels, shorthand LaTeX, and numeric units."""
    s = _strip_outer_math_delimiters(value)
    s = re.sub(r"\\(?:display|text|script|scriptscript)style\b", "", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac").replace(r"\cfrac", r"\frac")
    s = s.replace(r"\dbinom", r"\binom").replace(r"\tbinom", r"\binom")
    s = (
        s.replace(r"\,", "")
        .replace(r"\;", "")
        .replace(r"\!", "")
        .replace(r"\quad", " ")
        .replace(r"\qquad", " ")
        .replace(r"\ ", " ")
        .replace("~", " ")
    ).strip()
    s = s.replace("{,}", ",")
    s = re.sub(r"(?<=\d)[ ]+(?=\d{3}(?:\b|[ ,]))", "", s)
    s = re.sub(r"(?<=,)[ ]+(?=\d{3})", "", s)
    s = _strip_top_level_lhs(s)
    m_set = re.fullmatch(r"\\\{\s*([^{},;]+?)\s*\\\}", s)
    if m_set and not _scan_top_level(m_set.group(1), frozenset({",", ";"})):
        s = m_set.group(1).strip()
    s = _normalize_shorthand_latex(s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:,\d{3})*(?:\.\d+)?$)", "", s)
    s = re.sub(r"(?:\^\s*(?:\{\s*\\(?:circ|degree)\s*\}|\\(?:circ|degree))|°|\\?%)$", "", s).strip()
    if s.endswith(".") and not re.search(r"\d\.$", s) and not s.endswith(".."):
        s = s[:-1].strip()
    unit = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*\\(?:text|mathrm|mbox)\s*\{[^{}]+\}", s)
    return (unit[1] if unit else s).strip()


def clean_latex(value: str | None) -> str:
    """Normalize common LaTeX presentation differences without altering math meaning."""
    if not value:
        return ""
    s = normalize_answer_format(str(value))
    s = s.replace(r"\%", "")
    s = re.sub(r"\\text\s*\{([^{}]+)\}", r"\1", s)
    return s.strip()


def _latex_to_sympy_expr(expr_str: str) -> sp.Expr:
    """Convert normalized LaTeX math expression cleanly to SymPy for symbolic comparison."""
    s = _normalize_shorthand_latex(expr_str).replace(r"\cdot", "*").replace(r"\times", "*")
    s = s.replace(r"\pi", " pi ").replace(r"\infty", " oo ")
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("^", "**").replace(r"\sqrt", "sqrt")
    s = re.sub(r"(?<=\d)\s+(?=[A-Za-z(])", "*", s)
    s = re.sub(r"(?<=\d)(?=(?:pi|sqrt|oo)\b|[a-zA-Z]\b)", "*", s)
    s = re.sub(r"(?<=\))\s*(?=[0-9A-Za-z(])", "*", s)
    return sp.sympify(s)


def is_answer_correct(problem_id: str, ans: str | None, reference: str) -> bool:
    """Check whether an extracted answer matches the reference answer."""
    if not ans or not str(ans).strip():
        return False
    if problem_id in MANUAL_CORRECT_EXTRACTS and MANUAL_CORRECT_EXTRACTS[problem_id](ans):
        return True
    return are_equivalent(ans, reference)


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
        if sp.simplify(_latex_to_sympy_expr(ca) - _latex_to_sympy_expr(cb)) == 0:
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
