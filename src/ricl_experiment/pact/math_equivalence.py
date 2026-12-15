r"""Dual-track mathematical equivalence: strictly prefix-causal online clustering vs offline grading.

Design invariants:
1. Online clustering (`online_prefix_cluster_answers`) NEVER accesses reference answers,
   problem IDs, or any suffix element at index j > i. Adding/mutating suffix elements
   mathematically cannot alter any prefix cluster assignment.
2. Offline grading (`offline_grade_math_answer`) explicitly emits a tri-state status:
   `CORRECT`, `INCORRECT`, or `NEEDS_AUDIT`. Unparseable or ambiguous expressions (e.g.,
   natural-language statements or `log` vs `ln` base ambiguity) are NEVER silently
   collapsed into `INCORRECT`.
3. `\log` is NEVER globally rewritten to `\ln` (base-10 vs natural log ambiguity must be
   handled explicitly per audited context).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import sympy as sp

from ..motivation_v5.grading import (
    _normalize_shorthand_latex,
    _scan_top_level,
    _strip_outer_math_delimiters,
)

_SAFE_SYMPY_LOCALS: dict[str, Any] = {
    "pi": sp.pi,
    "oo": sp.oo,
    "infty": sp.oo,
    "sqrt": sp.sqrt,
    "ln": sp.log,  # natural log ONLY for explicit \ln
    "log10": lambda x: sp.log(x, 10),
    "log_ambig": sp.Function("log_ambig"),  # opaque symbol so \log != \ln globally
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "sec": sp.sec,
    "csc": sp.csc,
    "exp": sp.exp,
    "abs": sp.Abs,
    "floor": sp.floor,
    "ceiling": sp.ceiling,
    "ceil": sp.ceiling,
    "E": sp.E,
    "e": sp.E,
    "I": sp.I,
    "factorial": sp.factorial,
}

_FUNC_NAMES = ("ln", "log_ambig", "sin", "cos", "tan", "cot", "sec", "csc", "exp", "sqrt", "floor", "ceiling", "abs")


@dataclass(frozen=True)
class OfflineGradeResult:
    """Explicit tri-state offline mathematical grading result."""

    status: str  # "CORRECT" | "INCORRECT" | "NEEDS_AUDIT"
    reason: str
    normalized_extracted: str | None
    normalized_reference: str | None
    audit_source: str = "symbolic_v2"

    @property
    def is_correct(self) -> bool:
        return self.status == "CORRECT"


def _strip_latex_formatting(raw: str) -> str:
    """Remove cosmetic LaTeX wrappers while preserving mathematical semantics."""
    s = _strip_outer_math_delimiters(raw.strip())
    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("\u2264", r"\le").replace("\u2265", r"\ge")
    s = re.sub(r"\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle)\b", "", s)
    s = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr)\b", "", s)
    s = re.sub(r"\\(?:,|;|!|:|quad|qquad|\s)", " ", s)
    s = re.sub(r"\\(?:dfrac|tfrac|cfrac)\b", r"\\frac", s)
    s = re.sub(r"\\(?:mathrm|mathbf|mathit|operatorname)\s*\{([^{}]+)\}", r"\1", s)
    s = re.sub(r"\\(?:cdot|times)\b", "*", s)
    s = re.sub(r"\\(?:equiv)\b", "=", s)
    s = re.sub(r"\\(?:equal)\{\}", "=", s)
    s = re.sub(r"\\(?:plus)\{\}", "+", s)
    s = re.sub(r"\\(?:minus)\{\}", "-", s)
    s = _normalize_shorthand_latex(s)
    # Strip trailing punctuation (period/semicolon) outside math tokens
    s = re.sub(r"[.;]+\s*$", "", s.strip())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _strip_safe_domain_and_quantifier_phrases(s: str) -> str:
    """Strip benign domain/quantifier boilerplate that does not alter the answer object.

    Examples:
      `x^2+1 \\text{ for all } x \\in \\mathbb{R}` -> `x^2+1`
      `\\text{For every } n\\ge 1,\\text{ the set of real solutions is } \\{4\\}` -> `\\{4\\}`
    """
    out = s.strip()
    # Unwrap simple \text{...} segments into plain spacing tokens when inspecting boilerplate
    out_plain = re.sub(r"\\text\s*\{([^{}]*)\}", r" \1 ", out)
    out_plain = re.sub(r"\s+", " ", out_plain).strip()

    # Leading boilerplate for solution sets: "For every n>=1, the set of real solutions is {4}"
    m_lead = re.match(
        r"^(?:for\s+(?:every|all)\s+[^,;:]+[,;:]\s*)?(?:the\s+)?(?:set\s+of\s+)?(?:all\s+)?(?:real\s+)?solutions?\s+(?:is|are)\s+(.+)$",
        out_plain,
        flags=re.IGNORECASE,
    )
    if m_lead:
        out = m_lead.group(1).strip()
        out_plain = out

    # Trailing universal domain qualifier: ", for all x \in \mathbb{R}" / "for all real x" / "\forall x \in \mathbb{R}"
    m_tail = re.match(
        r"^(.+?)(?:\s*,\s*|\s+)(?:for\s+all\s+|\\forall\s*)[a-zA-Z](?:\s*,?\s*[a-zA-Z])*\s*(?:\\in\s*\\mathbb\s*\{?\s*[RZQNC]\s*\}?|in\s+R|real).*$",
        out_plain,
        flags=re.IGNORECASE,
    )
    if m_tail and m_tail.group(1).strip():
        out = m_tail.group(1).strip()

    out = re.sub(r"[,;\s]+$", "", out).strip()
    return out


def _strip_single_assignment_prefix(s: str) -> str:
    """Strip benign LHS assignment `f(x) = expr`, `x = val`, or `(x, y) = (1, 2)` when unambiguous.

    Preserves multi-variable comma-separated assignments like `a = 2, b = -14` (which have >=2 `=`).
    """
    eq_pos = _scan_top_level(s, frozenset("="))
    if len(eq_pos) != 1:
        return s
    lhs = s[: eq_pos[0]].strip()
    rhs = s[eq_pos[0] + 1 :].strip()
    if not rhs:
        return s
    # Single variable `x`, `k`, `N`, `a`, or single function `f(x)`, `p(x)`, `P(x, y)`
    if re.fullmatch(r"[A-Za-z](?:_[0-9A-Za-z]+)?(?:\s*\(\s*[A-Za-z](?:\s*,\s*[A-Za-z])*\s*\))?", lhs):
        return rhs
    # Ordered tuple variable assignment: `(p, q) = (3, 2)` or `(x, y, z) = (2, 1, 2)`
    if re.fullmatch(r"\(\s*[A-Za-z](?:_[0-9A-Za-z]+)?(?:\s*,\s*[A-Za-z](?:_[0-9A-Za-z]+)?)+\s*\)", lhs) and (
        (rhs.startswith("(") and rhs.endswith(")")) or (rhs.startswith(r"\{") and rhs.endswith(r"\}"))
    ):
        return rhs
    return s


def _replace_balanced_latex_cmd(s: str, cmd: str, n_args: int, formatter) -> str:
    """Replace `\\cmd{a}{b}` with balanced brace parsing."""
    needle = "\\" + cmd
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith(needle, i) and (i + len(needle) == n or not s[i + len(needle)].isalpha()):
            j = i + len(needle)
            args: list[str] = []
            ok = True
            for _ in range(n_args):
                while j < n and s[j].isspace():
                    j += 1
                if j >= n or s[j] != "{":
                    ok = False
                    break
                depth = 1
                k = j + 1
                while k < n and depth > 0:
                    if s[k] == "{":
                        depth += 1
                    elif s[k] == "}":
                        depth -= 1
                    k += 1
                if depth != 0:
                    ok = False
                    break
                args.append(s[j + 1 : k - 1])
                j = k
            if ok:
                out.append(formatter(*args))
                i = j
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _replace_power_functions(s: str) -> str:
    """Rewrite `\\ln^3(2)`, `\\ln^{3}(2)`, `\\ln^3 2`, `\\sin^2(x)` -> `(ln(2))**3` etc."""
    # Map \log -> log_ambig (NEVER to ln!), \ln -> ln
    s = re.sub(r"\\ln\b", "ln", s)
    s = re.sub(r"\\log\b", "log_ambig", s)
    for fn in ("sin", "cos", "tan", "cot", "sec", "csc", "exp"):
        s = re.sub(rf"\\{fn}\b", fn, s)

    # Handle fn^{exp}(arg) or fn^d(arg) or fn^{exp} arg or fn^d arg
    fn_pat = "|".join(_FUNC_NAMES)
    # 1. fn^{exp}(arg) / fn^d(arg)
    pat_paren = re.compile(rf"\b({fn_pat})\s*\^\s*(?:\{{([^{{}}]+)\}}|([0-9]+))\s*\(([^()]+)\)")
    prev = None
    while prev != s:
        prev = s
        s = pat_paren.sub(lambda m: f"({m.group(1)}({m.group(4)}))**({m.group(2) or m.group(3)})", s)

    # 2. fn^{exp} token / fn^d token (e.g., ln^3 2)
    pat_tok = re.compile(rf"\b({fn_pat})\s*\^\s*(?:\{{([^{{}}]+)\}}|([0-9]+))\s+([0-9]+(?:\.[0-9]+)?|[A-Za-z])(?![A-Za-z0-9_])")
    prev = None
    while prev != s:
        prev = s
        s = pat_tok.sub(lambda m: f"({m.group(1)}({m.group(4)}))**({m.group(2) or m.group(3)})", s)

    # 3. fn arg without parens, e.g., `ln 2`, `ln (4/3)` -> `ln(2)`
    pat_bare = re.compile(rf"\b({fn_pat})\s+([0-9]+(?:\.[0-9]+)?|[A-Za-z])(?![A-Za-z0-9_(\[])")
    prev = None
    while prev != s:
        prev = s
        s = pat_bare.sub(lambda m: f"{m.group(1)}({m.group(2)})", s)

    # 4. fn (arg) with space before paren
    pat_sp_paren = re.compile(rf"\b({fn_pat})\s+\(")
    s = pat_sp_paren.sub(r"\1(", s)
    return s


def _latex_to_sympy_v2(raw: str) -> sp.Expr | None:
    """Safely parse a single scalar/algebraic LaTeX expression into a SymPy Expr, or None."""
    s = _strip_latex_formatting(raw)
    if not s:
        return None
    # Reject obvious natural-language prose (3+ consecutive English words excluding math ops)
    words = [w for w in re.findall(r"[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+", " ", s)) if w.lower() not in {"ln", "log", "sin", "cos", "tan", "cot", "sec", "csc", "exp", "sqrt", "floor", "ceil", "ceiling", "abs", "pi", "oo", "mod"}]
    if len(words) >= 3:
        return None
    # Reject set/tuple/comma/inequality/disjunction constructs here (handled at structured level)
    if any(tok in s for tok in (r"\{", r"\}", ",", "<", ">", r"\le", r"\ge", r"\neq")):
        return None
    if re.search(r"\b(?:or|and)\b", re.sub(r"\\[A-Za-z]+", " ", s), flags=re.IGNORECASE):
        return None

    # Replace \lfloor ... \rfloor and \lceil ... \rceil
    s = re.sub(r"\\lfloor\s*(.*?)\s*\\rfloor", r"floor(\1)", s)
    s = re.sub(r"\\lceil\s*(.*?)\s*\\rceil", r"ceiling(\1)", s)

    # Balanced \frac{a}{b} and \sqrt[n]{a} / \sqrt{a}
    prev = None
    while prev != s:
        prev = s
        s = _replace_balanced_latex_cmd(s, "frac", 2, lambda a, b: f"(({a})/({b}))")
        s = re.sub(r"\\sqrt\s*\[([^\[\]]+)\]\s*\{([^{}]+)\}", r"((\2)**(1/(\1)))", s)
        s = _replace_balanced_latex_cmd(s, "sqrt", 1, lambda a: f"sqrt({a})")

    s = _replace_power_functions(s)

    # Exponents: a^{b} -> a**(b)
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\^\s*\{([^{}]+)\}", r"**(\1)", s)
    s = s.replace("^", "**")

    # Replace remaining LaTeX symbols
    s = s.replace(r"\pi", "pi").replace(r"\infty", "oo")
    if "\\" in s:
        return None

    # Insert implicit multiplication carefully while protecting function calls like `ln(2)`
    # Protect known function identifiers with placeholders before inserting `*`
    fn_map: dict[str, str] = {}
    for idx, fn in enumerate(sorted(_FUNC_NAMES, key=len, reverse=True)):
        tok = f"__FN{idx}__"
        fn_map[tok] = fn
        s = re.sub(rf"\b{fn}\b", tok, s)

    # Number followed by ( or letter or placeholder: `2(1+...)`, `2x`, `2__FN0__`
    s = re.sub(r"(?<=\d)\s*(?=(?:\(|__FN\d+__|[A-Za-z]))", "*", s)
    # Closing paren followed by (, digit, letter, or placeholder: `(x+4)(x-4)`, `(n-2)2**n`
    s = re.sub(r"(?<=\))\s*(?=(?:\(|\d|__FN\d+__|[A-Za-z]))", "*", s)
    # Single variable letter followed by `(` is ambiguous; only insert `*` when variable followed by placeholder or digit?
    # Keep `x(x+1)` safe: single letter followed by `(` (not a function placeholder!) -> `x*(x+1)`
    s = re.sub(r"(?<![A-Za-z0-9_])([A-Za-z])\s*\(", r"\1*(", s)
    # Two adjacent single letters like `xy`? Do NOT split unknown multi-letter words; keep conservative.
    # Restore function names
    for tok, fn in fn_map.items():
        s = s.replace(tok, fn)

    # Disallow unsafe dunder/attribute syntax or leftover raw braces (avoid Python set-call SyntaxWarning)
    if "__" in s or "import" in s or "lambda" in s or "{" in s or "}" in s:
        return None

    try:
        expr = sp.sympify(s, locals=_SAFE_SYMPY_LOCALS)
    except (sp.SympifyError, SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
        return None
    if not isinstance(expr, sp.Basic):
        return None
    return expr


def _has_huge_exponent(expr: sp.Expr, max_exp: int = 5000) -> bool:
    """Return True if expanding/cancelling `expr` could blow up memory via huge integer powers or factorials."""
    for num in expr.atoms(sp.Integer):
        if abs(int(num)).bit_length() > 80:
            return True
    for rat in expr.atoms(sp.Rational):
        if abs(int(rat.p)).bit_length() > 80 or abs(int(rat.q)).bit_length() > 80:
            return True
    for p in expr.atoms(sp.Pow):
        if p.exp.has(sp.Pow, sp.factorial):
            return True
        if p.exp.is_number:
            try:
                if abs(float(p.exp.evalf(10))) > max_exp:
                    return True
            except (TypeError, ValueError, OverflowError):
                return True
    for f in expr.atoms(sp.factorial):
        arg = f.args[0]
        if arg.is_number:
            try:
                if abs(float(arg.evalf(10))) > 5000:
                    return True
            except (TypeError, ValueError, OverflowError):
                return True
    return False


def _has_unsafe_algebraic_expansion(expr: sp.Expr) -> bool:
    """Return True if symbolic expand/cancel/simplify may hang or blow up RAM.

    Blocks high-degree algebraic field extensions (e.g. fractional exponents with denominator > 12
    such as ``2019**(-1/2019)``), nested power/factorial exponents, large binomial/radical expansions
    like ``(1 + sqrt(2))**2024``, and large factorials.
    """
    for num in expr.atoms(sp.Integer):
        if abs(int(num)).bit_length() > 80:
            return True
    for rat in expr.atoms(sp.Rational):
        if abs(int(rat.p)).bit_length() > 80 or abs(int(rat.q)).bit_length() > 80:
            return True
    for p in expr.atoms(sp.Pow):
        exp_arg = p.exp
        if exp_arg.has(sp.Pow, sp.factorial):
            return True
        if exp_arg.is_Rational and (not exp_arg.is_Integer) and abs(int(exp_arg.q)) > 12:
            return True
        if exp_arg.is_number:
            try:
                ev = abs(float(exp_arg.evalf(10)))
            except (TypeError, ValueError, OverflowError):
                return True
            if ev > 500.0:
                return True
            if ev > 20.0 and (p.base.is_Add or p.base.has(sp.Pow, sp.Add)):
                return True
    for f in expr.atoms(sp.factorial):
        arg = f.args[0]
        if arg.is_number:
            try:
                if abs(float(arg.evalf(10))) > 500.0:
                    return True
            except (TypeError, ValueError, OverflowError):
                return True
    return False


def _has_branch_or_discontinuous_ops(expr: sp.Expr) -> bool:
    """Return True if expr contains Abs, floor/ceiling, or fractional/variable powers with branch cuts."""
    if expr.has(sp.Abs, sp.floor, sp.ceiling, sp.sign, sp.Mod):
        return True
    for num in expr.atoms(sp.Integer):
        if abs(int(num)).bit_length() > 80:
            return True
    for rat in expr.atoms(sp.Rational):
        if abs(int(rat.p)).bit_length() > 80 or abs(int(rat.q)).bit_length() > 80:
            return True
    for p in expr.atoms(sp.Pow):
        exp_arg = p.exp
        if not exp_arg.is_Integer:
            return True
    return False


def _sympy_exprs_equal(e1: sp.Expr, e2: sp.Expr) -> bool | None:
    """Return True ONLY if provably equal, False if provably unequal, None if uncertain.

    Safety invariants:
    - Exact rational / integer expressions NEVER use floating-point tolerances
      (e.g. `10**20` vs `10**20 + 1` is strictly False via exact arithmetic).
    - Expressions with free variables NEVER return True from positive-only numeric probes
      (e.g. `sqrt(x**2)` vs `x` is strictly False via negative probes).
    - Branch-cut / discontinuous symbolic expressions (`sqrt`, `Abs`, `floor`, `ceiling`)
      NEVER return True via numeric probing alone; they require exact symbolic identity.
    """
    try:
        if e1 == e2:
            return True
        diff = e1 - e2
        if e1.is_Rational and e2.is_Rational:
            return bool(e1 == e2)
        if diff.is_Rational:
            return bool(diff == 0)
        if _has_huge_exponent(e1) or _has_huge_exponent(e2):
            # Safe structural power simplification only (never expand huge integer powers into RAM)
            try:
                if sp.powsimp(e1, force=False) == sp.powsimp(e2, force=False):
                    return True
            except (sp.SympifyError, TypeError, ValueError, OverflowError, MemoryError):
                return None
            return None

        # Avoid opaque log_ambig vs ln false verdicts
        f1 = {f.func for f in e1.atoms(sp.Function)}
        f2 = {f.func for f in e2.atoms(sp.Function)}
        log_ambig = _SAFE_SYMPY_LOCALS["log_ambig"]
        if (log_ambig in f1 and sp.log in f2) or (log_ambig in f2 and sp.log in f1):
            return None

        unsafe_alg = _has_unsafe_algebraic_expansion(e1) or _has_unsafe_algebraic_expansion(e2)
        if not unsafe_alg:
            if sp.expand(diff) == 0:
                return True
            # Fast exact rational/integer fast-path (immune to float cancellation at any magnitude)
            if e1.is_rational is True and e2.is_rational is True:
                return bool(sp.together(diff) == 0)

            # Exact algebraic simplification (skip expensive cancel/simplify on huge ASTs to avoid hangs)
            ops = int(diff.count_ops())
            if ops <= 60:
                cancelled = None
                try:
                    cancelled = sp.cancel(diff)
                except (sp.SympifyError, TypeError, ValueError, ZeroDivisionError, MemoryError, OverflowError):
                    cancelled = None
                if cancelled == 0:
                    return True

            simp = diff
            if ops <= 45:
                simp = sp.simplify(diff)
                if simp == 0:
                    return True
                if simp.is_rational is True:
                    return bool(simp == 0)

        syms = sorted(diff.free_symbols, key=lambda sym: sym.name)

        # Constant irrational/transcendental expressions: adaptive arbitrary-precision check
        if not syms:
            if log_ambig in (f1 | f2):
                return False
            try:
                v1 = e1.evalf(30)
                v2 = e2.evalf(30)
                a1 = sp.Abs(v1).evalf(30)
                a2 = sp.Abs(v2).evalf(30)
                d30 = sp.Abs((v1 - v2).evalf(30)).evalf(30)
                if (
                    a1.is_number
                    and a1.is_real
                    and a2.is_number
                    and a2.is_real
                    and d30.is_number
                    and d30.is_real
                    and d30 > sp.Float("1e-10") * (a1 + a2 + sp.Integer(1))
                ):
                    return False
                max_a = sp.Max(a1, a2, sp.Integer(1)) if (a1.is_real and a2.is_real) else sp.Integer(1)
                mag_digits = max(0, int(sp.floor(sp.log(max_a, 10).evalf(15))))
            except (TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
                mag_digits = 0
            prec = min(400, max(80, mag_digits + 60))
            try:
                # Evaluate `diff` directly in SymPy arbitrary precision (never subtract IEEE-754 floats)
                d_val = diff.evalf(prec)
                d_abs = sp.Abs(d_val).evalf(prec)
                if d_abs.is_number and d_abs.is_real:
                    if d_abs > sp.Integer(10) ** (-25):
                        return False
                    zero_thresh = sp.Integer(10) ** (-(prec - mag_digits - 25))
                    if (prec - mag_digits - 25) >= 30 and d_abs <= zero_thresh:
                        return True
                    return None
            except (TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
                return None
            return None

        # Symbolic expressions with free variables:
        # Probe across BOTH negative and positive non-integer rationals to FALSIFY non-identities!
        if log_ambig not in (f1 | f2):
            probe_grid = [
                sp.Rational(-13, 5),
                sp.Rational(-7, 3),
                sp.Rational(-2, 7),
                sp.Rational(2, 11),
                sp.Rational(7, 3),
                sp.Rational(13, 5),
            ]
            probes_ok = 0
            diffs_zero = 0
            for offset in range(len(probe_grid)):
                subs = {sym: probe_grid[(idx + offset) % len(probe_grid)] for idx, sym in enumerate(syms)}
                val_abs = None
                try:
                    val_abs = sp.Abs(diff.subs(subs).evalf(60)).evalf(60)
                except (TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
                    val_abs = None
                if val_abs is not None and val_abs.is_number and val_abs.is_real:
                    probes_ok += 1
                    if val_abs > sp.Integer(10) ** (-20):
                        return False
                    if val_abs <= sp.Integer(10) ** (-40):
                        diffs_zero += 1
            # NEVER return True from probes if branch cuts / discontinuous ops exist
            if _has_branch_or_discontinuous_ops(e1) or _has_branch_or_discontinuous_ops(e2):
                return None if (probes_ok == 0 or diffs_zero == probes_ok) else False
            if probes_ok >= 4 and diffs_zero == probes_ok:
                return True
            if probes_ok > 0:
                return False

        return None
    except (sp.SympifyError, TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError, MemoryError):
        return None


_NON_MATH_WORD_ALLOWLIST = frozenset(
    {
        "ln",
        "log",
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "exp",
        "sqrt",
        "floor",
        "ceil",
        "ceiling",
        "abs",
        "pi",
        "oo",
        "mod",
        "rad",
        "radian",
        "radians",
        "deg",
        "degree",
        "degrees",
    }
)
_CONJ_CMD_RE = re.compile(r"\\(?:text|mathrm|textbf|mbox)\s*\{\s*(?:and|or)\s*\}", flags=re.IGNORECASE)
_CONJ_WORD_RE = re.compile(r"(?:and|or)\b", flags=re.IGNORECASE)


def _split_top_level_collection(s: str, *, allow_conjunctions: bool = True) -> list[str] | None:
    """Split a top-level comma and/or 'and'/'or' solution collection without touching inner tuples/braces."""
    if not s or re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        return None

    spans: list[tuple[int, int]] = []
    dp = db = dc = env = 0
    i, n = 0, len(s)
    saw_conj = False

    while i < n:
        if s.startswith("\\begin", i):
            env += 1
            i += 6
            continue
        if s.startswith("\\end", i):
            env = max(0, env - 1)
            i += 4
            continue
        if dp == 0 and db == 0 and dc == 0 and env == 0:
            if allow_conjunctions:
                m_cmd = _CONJ_CMD_RE.match(s, i)
                if m_cmd:
                    spans.append((i, m_cmd.end()))
                    saw_conj = True
                    i = m_cmd.end()
                    continue
                if (i == 0 or (not s[i - 1].isalnum() and s[i - 1] not in "_\\")) and (
                    m_wd := _CONJ_WORD_RE.match(s, i)
                ):
                    spans.append((i, m_wd.end()))
                    saw_conj = True
                    i = m_wd.end()
                    continue
            if s[i] == ",":
                spans.append((i, i + 1))
                i += 1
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
        i += 1

    if not spans:
        return None

    # Merge adjacent separator spans separated only by whitespace (e.g. `, \text{and}`).
    merged: list[tuple[int, int]] = []
    for st, en in spans:
        if merged and not s[merged[-1][1] : st].strip():
            merged[-1] = (merged[-1][0], en)
        else:
            merged.append((st, en))

    parts: list[str] = []
    last = 0
    for st, en in merged:
        parts.append(s[last:st].strip())
        last = en
    parts.append(s[last:].strip())

    if len(parts) < 2 or any(not p for p in parts):
        return None

    # Guard against splitting natural-language prose on English 'and'/'or'.
    if saw_conj:
        pure_word_segments = 0
        for p in parts:
            stripped_cmds = re.sub(r"\\[A-Za-z]+", " ", p)
            words = [w for w in re.findall(r"[A-Za-z]{2,}", stripped_cmds) if w.lower() not in _NON_MATH_WORD_ALLOWLIST]
            if len(words) >= 3:
                return None
            if words and not re.search(r"[\d=()\[\]{}<>+\-*/^]", p):
                pure_word_segments += 1
        if pure_word_segments == len(parts):
            return None

    return parts


def _extract_structured_form(raw: str) -> tuple[str, list[str]]:
    """Classify answer into ('scalar', [s]), ('set', [items]), ('tuple', [items]), ('list', [items]), or ('text', [s])."""
    s = _strip_latex_formatting(raw)
    s = _strip_safe_domain_and_quantifier_phrases(s)
    s = _strip_single_assignment_prefix(s)
    s = s.strip()
    if not s:
        return "empty", []

    # Explicit set: \{ a, b, c \}
    m_set = re.fullmatch(r"\\\{(.*)\\\}", s)
    if m_set:
        inner = m_set.group(1).strip()
        if not inner:
            return "set", []
        parts = _split_top_level_collection(inner, allow_conjunctions=True)
        if parts is None:
            return "singleton_set", [inner]
        if len(parts) == 1:
            return "singleton_set", parts
        return "set", parts

    # Explicit ordered tuple: (a, b, c) with at least one top-level comma inside outer parens
    if s.startswith("(") and s.endswith(")"):
        # Verify outer parens actually match each other (not `(x+4)(x-4)`)
        depth = 0
        matches_outer = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    matches_outer = False
                    break
        if matches_outer and depth == 0:
            inner = s[1:-1].strip()
            commas = _scan_top_level(inner, frozenset(","))
            if commas:
                parts = []
                last = 0
                for pos in commas:
                    parts.append(inner[last:pos].strip())
                    last = pos + 1
                parts.append(inner[last:].strip())
                return "tuple", parts

    # Standard unspaced thousands-grouped number (e.g. `4,002,001`, NOT spaced list `153, 370, 371, 407`)
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        return "scalar", [s.replace(",", "")]

    # Top-level comma/conjunction-separated list (e.g. `0, 3, 5, 6`, `1 \text{ and } 2`, `(1,1) \text{or} (3,3)`)
    parts = _split_top_level_collection(s, allow_conjunctions=True)
    if parts:
        # Named assignment list: `a=2, b=-14`
        if all(len(_scan_top_level(p, frozenset("="))) == 1 for p in parts):
            return "assign_list", parts
        return "list", parts

    return "scalar", [s]


def _extract_angle_rad_info(raw: str) -> tuple[sp.Expr | None, bool, bool]:
    """Parse angle expression into ``(rad_expr, has_explicit_unit, mentions_pi)``.

    Explicit degree markers convert ``deg * pi / 180``. Bare numbers NEVER convert
    automatically under ``angle_mode='strict'``.
    """
    s = _strip_latex_formatting(raw)
    if not s:
        return None, False, False

    # Handle dual annotation such as `\frac{\pi}{2}\text{ radians }(=90^\circ)`.
    m_dual = re.match(r"^(.+?)\s*(?:\\text\s*\{\s*radians?\s*\})?\s*\(\s*=\s*([^()]+?)\s*\)\s*$", s, flags=re.IGNORECASE)
    if m_dual:
        main_part = m_dual.group(1).strip()
        alt_part = m_dual.group(2).strip()
        rad_main, exp_main, pi_main = _extract_angle_rad_info(main_part)
        rad_alt, exp_alt, _ = _extract_angle_rad_info(alt_part)
        if (
            rad_main is not None
            and rad_alt is not None
            and (exp_main or exp_alt or r"\text{radian" in s.lower())
            and _sympy_exprs_equal(rad_main, rad_alt) is True
        ):
            return rad_main, True, bool(pi_main)

    deg_pats = (
        r"\s*\^\s*\{\s*\\(?:circ|degree)\s*\}\s*$",
        r"\s*\^\s*\\(?:circ|degree)\s*$",
        r"\s*°\s*$",
        r"\s*\\text\s*\{\s*(?:degrees?|deg\.?)\s*\}\s*$",
        r"\s+(?:degrees?|deg\.?)\s*$",
    )
    for pat in deg_pats:
        m_deg = re.search(pat, s, flags=re.IGNORECASE)
        if m_deg:
            core = s[: m_deg.start()].strip()
            e_deg = _latex_to_sympy_v2(core)
            if e_deg is not None and not e_deg.free_symbols:
                return e_deg * sp.pi / sp.Integer(180), True, False

    rad_pats = (
        r"\s*\\text\s*\{\s*(?:radians?|rad\.?)\s*\}\s*$",
        r"\s+(?:radians?|rad\.?)\s*$",
    )
    for pat in rad_pats:
        m_rad = re.search(pat, s, flags=re.IGNORECASE)
        if m_rad:
            core = s[: m_rad.start()].strip()
            e_rad = _latex_to_sympy_v2(core)
            if e_rad is not None and not e_rad.free_symbols:
                return e_rad, True, bool(e_rad.has(sp.pi))

    e_plain = _latex_to_sympy_v2(s)
    if e_plain is None:
        return None, False, False
    return e_plain, False, bool(e_plain.has(sp.pi))


def _items_equivalent(a: str, b: str, *, angle_mode: str = "strict") -> bool | None:
    """Compare two scalar/atomic items; return True, False, or None (uncertain/unparseable)."""
    sa = _strip_latex_formatting(a)
    sb = _strip_latex_formatting(b)
    if not sa or not sb:
        return False
    if sa == sb:
        return True
    if re.sub(r"\s+", "", sa) == re.sub(r"\s+", "", sb):
        return True
    ea = _latex_to_sympy_v2(sa)
    eb = _latex_to_sympy_v2(sb)
    if ea is not None and eb is not None:
        eq = _sympy_exprs_equal(ea, eb)
        if eq is True:
            return True
    else:
        eq = None

    # Explicit angle/unit comparison
    rad_a, exp_a, pi_a = _extract_angle_rad_info(sa)
    rad_b, exp_b, pi_b = _extract_angle_rad_info(sb)
    if rad_a is not None and rad_b is not None:
        if angle_mode == "strict":
            if (exp_a or exp_b) and (exp_a or pi_a) and (exp_b or pi_b):
                ang_eq = _sympy_exprs_equal(rad_a, rad_b)
                if ang_eq is True:
                    return True
                if exp_a and exp_b and ang_eq is False:
                    return False
        elif angle_mode == "permissive_bare_deg":
            # Sensitivity mode: allow bare degree scalar vs explicit radian/pi angle
            if (exp_a or pi_a) and not exp_b and not pi_b and not rad_b.free_symbols and _sympy_exprs_equal(rad_a, rad_b * sp.pi / sp.Integer(180)) is True:
                return True
            if (exp_b or pi_b) and not exp_a and not pi_a and not rad_a.free_symbols and _sympy_exprs_equal(rad_a * sp.pi / sp.Integer(180), rad_b) is True:
                return True
            if (exp_a or exp_b) and _sympy_exprs_equal(rad_a, rad_b) is True:
                return True

    if ea is None or eb is None:
        return None
    return eq


def _is_clean_parsed_scalar(item: str, *, angle_mode: str = "strict") -> bool:
    """Return True if ``item`` parses cleanly into a concrete SymPy scalar/angle."""
    s = _strip_latex_formatting(item)
    if not s:
        return False
    if _latex_to_sympy_v2(s) is not None:
        return True
    rad_e, has_exp, _ = _extract_angle_rad_info(s)
    return bool(has_exp and rad_e is not None)


def _collection_all_clean(items: list[str], *, angle_mode: str = "strict", depth: int = 0) -> bool:
    """Return True if all items in a collection parse into clean structured/scalar forms."""
    for it in items:
        kind, vals = _extract_structured_form(it)
        if kind in ("scalar", "singleton_set"):
            if not vals or not _is_clean_parsed_scalar(vals[0], angle_mode=angle_mode):
                return False
        elif kind in ("tuple", "set", "list"):
            if depth >= 2 or not _collection_all_clean(vals, angle_mode=angle_mode, depth=depth + 1):
                return False
        else:
            return False
    return True


def _compare_unordered_collections(
    xs: list[str],
    ys: list[str],
    *,
    angle_mode: str = "strict",
    depth: int = 0,
) -> bool | None:
    """Bijective element-wise equivalence between two unordered sets/lists (supports tuple items)."""
    if len(xs) != len(ys):
        return False
    used = [False] * len(ys)
    saw_none = False
    for x in xs:
        matched = False
        for j, y in enumerate(ys):
            if used[j]:
                continue
            if depth >= 3:
                eq = _items_equivalent(x, y, angle_mode=angle_mode)
            else:
                eq = _compare_math_answers_impl(x, y, angle_mode=angle_mode, depth=depth + 1)
            if eq is True:
                used[j] = True
                matched = True
                break
            if eq is None:
                saw_none = True
        if not matched:
            return None if saw_none else False
    return True


def _compare_assign_lists(xs: list[str], ys: list[str], *, angle_mode: str = "strict") -> bool | None:
    """Compare named assignment lists like `a=2, b=-14` regardless of spacing or order."""
    def _parse(items: list[str]) -> dict[str, str] | None:
        out: dict[str, str] = {}
        for it in items:
            eqs = _scan_top_level(it, frozenset("="))
            if len(eqs) != 1:
                return None
            k = re.sub(r"\s+", "", it[: eqs[0]].strip())
            v = it[eqs[0] + 1 :].strip()
            out[k] = v
        return out

    pa, pb = _parse(xs), _parse(ys)
    if pa is None or pb is None:
        return None
    if set(pa.keys()) != set(pb.keys()):
        return False
    for k in pa:
        eq = _items_equivalent(pa[k], pb[k], angle_mode=angle_mode)
        if eq is not True:
            return eq
    return True


def _compare_math_answers_impl(
    left: str,
    right: str,
    *,
    angle_mode: str = "strict",
    depth: int = 0,
) -> bool | None:
    kl, vl = _extract_structured_form(left)
    kr, vr = _extract_structured_form(right)
    if kl == "empty" or kr == "empty":
        return False

    # Singleton set {4} is equivalent to scalar 4 (e.g. solution set {4} vs x = 4)
    if kl == "singleton_set" and kr in ("scalar", "singleton_set"):
        return _items_equivalent(vl[0], vr[0], angle_mode=angle_mode)
    if kr == "singleton_set" and kl in ("scalar", "singleton_set"):
        return _items_equivalent(vl[0], vr[0], angle_mode=angle_mode)

    # Unordered set `{0, 3, 5, 6}` and plain comma list `0, 3, 5, 6`
    if kl in ("set", "list") and kr in ("set", "list"):
        return _compare_unordered_collections(vl, vr, angle_mode=angle_mode, depth=depth)

    # Ordered tuples must match in order AND length (never equal to unordered sets)
    if kl == "tuple" and kr == "tuple":
        if len(vl) != len(vr):
            return False
        for a, b in zip(vl, vr, strict=True):
            eq = _items_equivalent(a, b, angle_mode=angle_mode)
            if eq is not True:
                return eq
        return True
    if (kl == "tuple") != (kr == "tuple"):
        # Only return provably False when both sides cleanly parse into distinct structures.
        if kl == "scalar" and not _is_clean_parsed_scalar(vl[0], angle_mode=angle_mode):
            return None
        if kr == "scalar" and not _is_clean_parsed_scalar(vr[0], angle_mode=angle_mode):
            return None
        if kl in ("set", "list", "tuple") and not _collection_all_clean(vl, angle_mode=angle_mode):
            return None
        if kr in ("set", "list", "tuple") and not _collection_all_clean(vr, angle_mode=angle_mode):
            return None
        return False

    if kl == "assign_list" and kr == "assign_list":
        return _compare_assign_lists(vl, vr, angle_mode=angle_mode)
    if (kl == "assign_list") != (kr == "assign_list"):
        if kl == "scalar" and not _is_clean_parsed_scalar(vl[0], angle_mode=angle_mode):
            return None
        if kr == "scalar" and not _is_clean_parsed_scalar(vr[0], angle_mode=angle_mode):
            return None
        return False

    if kl == "scalar" and kr == "scalar":
        return _items_equivalent(vl[0], vr[0], angle_mode=angle_mode)

    # Mismatched scalar vs set/list: NEVER silently mark unparseable scalar text as INCORRECT.
    if kl in ("scalar", "singleton_set") and (not vl or not _is_clean_parsed_scalar(vl[0], angle_mode=angle_mode)):
        return None
    if kr in ("scalar", "singleton_set") and (not vr or not _is_clean_parsed_scalar(vr[0], angle_mode=angle_mode)):
        return None
    if kl in ("set", "list") and not _collection_all_clean(vl, angle_mode=angle_mode):
        return None
    if kr in ("set", "list") and not _collection_all_clean(vr, angle_mode=angle_mode):
        return None
    return False


@lru_cache(maxsize=65536)
def _compare_math_answers_cached(left: str, right: str, angle_mode: str = "strict") -> bool | None:
    return _compare_math_answers_impl(left, right, angle_mode=angle_mode, depth=0)


def compare_math_answers(left: str | None, right: str | None, *, angle_mode: str = "strict") -> bool | None:
    """Tri-state mathematical equivalence: True (provably equal), False (provably unequal), None (uncertain)."""
    if angle_mode not in ("strict", "permissive_bare_deg"):
        raise ValueError(f"Unknown angle_mode: {angle_mode!r}")
    if not left or not right or not str(left).strip() or not str(right).strip():
        return False
    return _compare_math_answers_cached(str(left), str(right), angle_mode)


def are_online_answers_equivalent(left: str | None, right: str | None, *, angle_mode: str = "strict") -> bool:
    """Conservative boolean wrapper for online prefix clustering (merges ONLY on provable `True`)."""
    return compare_math_answers(left, right, angle_mode=angle_mode) is True


def online_prefix_cluster_answers(
    raw_answers: Sequence[str | None],
    *,
    angle_mode: str = "strict",
) -> list[str | None]:
    """Strictly prefix-causal online answer clustering.

    For each index i:
    - Only inspects raw_answers[0..i] (zero access to reference answers or suffix j > i).
    - Merges raw_answers[i] into the earliest existing representative rep for which
      `are_online_answers_equivalent(raw_answers[i], rep, angle_mode=angle_mode)` is True.
    - Guarantees prefix invariance: for every k <= n,
      `online_prefix_cluster_answers(seq[:k]) == online_prefix_cluster_answers(seq)[:k]`.
    """
    reps: list[str] = []
    out: list[str | None] = []
    for raw in raw_answers:
        if not isinstance(raw, str) or not raw.strip():
            out.append(None)
            continue
        cleaned = _strip_latex_formatting(raw)
        if not cleaned:
            out.append(None)
            continue
        matched: str | None = None
        for rep in reps:
            if are_online_answers_equivalent(cleaned, rep, angle_mode=angle_mode):
                matched = rep
                break
        if matched is None:
            reps.append(cleaned)
            out.append(cleaned)
        else:
            out.append(matched)
    return out


def offline_grade_math_answer(
    extracted: str | None,
    reference: str | None,
    *,
    problem_id: str | None = None,
    audit_overrides: Mapping[str, Any] | None = None,
    angle_mode: str = "strict",
) -> OfflineGradeResult:
    """Offline tri-state grading against a reference answer with explicit audit-override support.

    `audit_overrides` (optional) maps `problem_id` -> dict with:
      - `problem_status`: "VALID" | "INCOMPLETE_STATEMENT" | "AMBIGUOUS_MISSING_DIAGRAM" | "BAD_REFERENCE_KEY"
      - `effective_reference`: optional corrected reference string
      - `candidate_verdicts`: optional dict mapping exact raw extracted answer -> "CORRECT" | "INCORRECT" | "NEEDS_AUDIT"
    """
    norm_ext = _strip_latex_formatting(str(extracted)) if extracted and str(extracted).strip() else None
    norm_ref = _strip_latex_formatting(str(reference)) if reference and str(reference).strip() else None

    if audit_overrides and problem_id and problem_id in audit_overrides:
        ov = audit_overrides[problem_id]
        cand_map = ov.get("candidate_verdicts") or {}
        raw_key = str(extracted).strip() if extracted is not None else ""
        if raw_key in cand_map:
            st = str(cand_map[raw_key])
            return OfflineGradeResult(
                status=st,
                reason=f"audited_candidate_verdict:{ov.get('problem_status', 'AUDITED')}",
                normalized_extracted=norm_ext,
                normalized_reference=norm_ref,
                audit_source="manual_audit_v1",
            )
        if ov.get("problem_status") in ("INCOMPLETE_STATEMENT", "AMBIGUOUS_MISSING_DIAGRAM"):
            return OfflineGradeResult(
                status="NEEDS_AUDIT",
                reason=f"problem_flagged:{ov['problem_status']}",
                normalized_extracted=norm_ext,
                normalized_reference=norm_ref,
                audit_source="manual_audit_v1",
            )
        if ov.get("effective_reference"):
            reference = str(ov["effective_reference"])
            norm_ref = _strip_latex_formatting(reference)

    if not norm_ext:
        return OfflineGradeResult("INCORRECT", "empty_extracted_answer", None, norm_ref)
    if not norm_ref:
        return OfflineGradeResult("NEEDS_AUDIT", "missing_reference_answer", norm_ext, None)

    cmp_res = compare_math_answers(extracted, reference, angle_mode=angle_mode)
    if cmp_res is True:
        return OfflineGradeResult("CORRECT", "symbolic_equivalent", norm_ext, norm_ref)
    if cmp_res is False:
        return OfflineGradeResult("INCORRECT", "provably_unequal", norm_ext, norm_ref)
    return OfflineGradeResult("NEEDS_AUDIT", "outside_safe_symbolic_rules", norm_ext, norm_ref)
