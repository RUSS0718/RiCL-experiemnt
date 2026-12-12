"""Evaluate bounded exact assertions and validate coarse dependency graphs."""

import ast
import atexit
import json
import math
import operator
import os
import queue
import re
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from math import comb, factorial, gcd, lcm
from typing import Any

_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.Mod: operator.mod}
_FUNCTIONS = {"choose": comb, "gcd": gcd, "lcm": lcm}
_INEQ_OPS = {
    "<=": operator.le,
    ">=": operator.ge,
    "<": operator.lt,
    ">": operator.gt,
    "!=": operator.ne,
}
_MATH_DELIM_RE = re.compile(
    r"\$\$?|\\\[|\\\]|\\\(|\\\)|\\displaystyle|\\left|\\right|\\(?:,|;|!|quad|qquad)|`|\*\*|__"
)
_FRAC_NORM_RE = re.compile(r"\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_BINOM_NORM_RE = re.compile(r"\\binom\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_MATH_TOKEN_RE = re.compile(r"[a-z0-9]+|[=+\-*/<>^]")
_SQRT_NORM_RE = re.compile(r"\\sqrt\s*\{([^{}]+)\}")
_INLINE_MATH_RE = re.compile(
    r"\$\$(.+?)\$\$|\$([^$]+)\$|\\\[(.+?)\\\]|\\\((.+?)\\\)",
    re.DOTALL,
)
_CHAIN_SPLIT_RE = re.compile(r"\\implies|\\Rightarrow|\\iff|\\Leftrightarrow|\\quad|\\qquad|\\\\|[,;]")
_APPROX_OR_REL_RE = re.compile(
    r"\\approx|\\sim|\\simeq|\\equiv|\\pmod|\\bmod|<=|>=|!=|\\le(?![a-z])|\\ge(?![a-z])|\\neq|\\pm|\\mp|[<>]",
    re.IGNORECASE,
)
_SETUP_META_PREFIX_RE = re.compile(
    r"^(?:[-*•]\s*)?(?:let|set|define|suppose|assume|consider|understand|recognize|"
    r"notice|observe|note|recall|the problem|we need|we want|to find|to maximize|"
    r"to minimize|in the worst[- ]case)\b",
    re.IGNORECASE,
)
_AUTO_ALLOWED_FUNCS = frozenset({
    "pi", "E", "sqrt", "abs", "sin", "cos", "tan", "log", "exp",
    "factorial", "choose", "binomial", "gcd", "lcm", "Rational", "root",
})
_OP_SPACE_RE = re.compile(r"\s*([=+\-*/<>(),])\s*")
_WS_RE = re.compile(r"\s+")
L1_EVIDENCE = "L1-Executable-Verified"
L2_EVIDENCE = "L2-Reviewed"
L2_ISOLATED_EVIDENCE = "L2-Isolated-Reviewed"
L1_PROVED = "PROVED_SYMBOLIC"
L1_FALSIFIED = "FALSIFIED_COUNTEREXAMPLE"
L1_WEAK_PASS = "WEAK_EMPIRICAL_PASS"
L1_UNCHECKABLE = "UNCHECKABLE"
_SANDBOX_ALLOWED_IMPORTS = frozenset({
    "sympy", "math", "fractions", "itertools", "collections", "functools",
    "random", "decimal", "cmath", "statistics", "bisect", "heapq",
})
_SANDBOX_FORBIDDEN_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "dir", "input", "breakpoint", "exit", "quit", "help",
    "os", "sys", "subprocess", "socket", "pathlib", "shutil", "urllib", "http",
    "importlib", "builtins", "ctypes", "pickle", "marshal", "memoryview", "object", "type",
})
_SANDBOX_PROOF_HELPERS = frozenset({
    "simplify", "expand", "factor", "Poly", "Eq", "solve", "solveset",
    "factorint", "isprime", "groebner", "Matrix", "nsimplify", "cancel",
})
_SANDBOX_TIMEOUT_S = 2.0
CHECK_FORMAT = (
    'A check is {"step": 1, "lhs": "choose(10, 2)", "rhs": "45", "at": null} '
    '(or include "op": "<="|">="|"<"|">"|"!="|"mod"|"divides", optional "domain": '
    '"integer"|"positive_int"|"real"|"positive_real", "modulus": int, or bounded <=30-line '
    '"script" using sympy/math/fractions/itertools/collections/functools assigning RESULT). '
    "Use exact arithmetic, %, ** (-12 to 12), abs, sqrt, factorial, pi, sin, cos, choose, gcd, lcm. "
    'For universal claims use "variable":"x" or "variables":["x","y"]; "at":{"x":3} can disprove. '
    "Keep the original claim, including any erroneous side. Use null when uncheckable."
)


@dataclass(frozen=True)
class L1Result:
    """Four-tier L1 verification outcome separated cleanly from weak empirical checks."""

    tier: str
    legacy: str
    witness: str | None = None
    detail: str = ""


def l1_tier_to_legacy(tier: str) -> str:
    """Map canonical 4-tier L1 verdicts to legacy strings without promoting weak passes."""
    if tier == L1_PROVED:
        return "pass"
    if tier == L1_FALSIFIED:
        return "fail"
    if tier == L1_WEAK_PASS:
        return "weak_pass"
    return "uncheckable"


_VAGUE_META_CLAUSE_RE = re.compile(
    r"\b(?:is related to|can be solved (?:by|using)|we (?:apply|use) (?:the )?(?:method|theorem|formula)|"
    r"this problem (?:asks|requires|involves))\b",
    re.IGNORECASE,
)


def is_transferable_fact(claim: str) -> bool:
    """Reject route-local setup/notation/meta prose that cannot transfer standalone."""
    cleaned = claim.strip()
    if len(cleaned) < 8:
        return False
    if _SETUP_META_PREFIX_RE.match(cleaned) is not None:
        return False
    return not (
        _VAGUE_META_CLAUSE_RE.search(cleaned)
        and not any(op in cleaned for op in ("=", "<", ">", "\\equiv", "\\mid"))
    )


def _number(node: ast.AST, bindings: dict[str, int]) -> Fraction:
    """Interpret a small arithmetic grammar with bounded intermediate values."""
    match node:
        case ast.Constant(value=value) if type(value) is int and value.bit_length() <= 128:
            result = Fraction(value)
        case ast.Constant(value=value) if type(value) is float and math.isfinite(value) and len(str(value)) <= 32:
            result = Fraction(str(value))
        case ast.Name(id=name) if name in bindings:
            result = Fraction(bindings[name])
        case ast.UnaryOp(op=ast.UAdd() | ast.USub(), operand=operand):
            result = _number(operand, bindings)
            if isinstance(node.op, ast.USub):
                result = -result
        case ast.BinOp(left=left, op=op, right=right):
            a, b = _number(left, bindings), _number(right, bindings)
            if isinstance(op, ast.Pow):
                if b.denominator != 1 or abs(b) > 12:
                    raise ValueError("unsupported exponent")
                result = a ** int(b)
            else:
                result = _OPERATORS[type(op)](a, b)
        case ast.Call(func=ast.Name(id="abs"), args=[arg], keywords=[]):
            result = abs(_number(arg, bindings))
        case ast.Call(func=ast.Name(id="factorial"), args=[arg], keywords=[]):
            n = _number(arg, bindings)
            if n.denominator != 1 or not 0 <= n <= 64:
                raise ValueError("unsupported factorial argument")
            result = Fraction(factorial(int(n)))
        case ast.Call(func=ast.Name(id=name), args=[left, right], keywords=[]) if name in _FUNCTIONS:
            a, b = _number(left, bindings), _number(right, bindings)
            if any(v.denominator != 1 for v in (a, b)) or (name == "choose" and max(a, b) > 256):
                raise ValueError("unsupported function argument")
            result = Fraction(_FUNCTIONS[name](int(a), int(b)))
        case _:
            raise ValueError("unsupported expression")
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > 512:
        raise ValueError("large intermediate")
    return result


def _sympy_expr(node: ast.AST, bindings: dict[str, int], free_vars: set[str], sp: Any) -> Any:
    """Translate a whitelisted AST into SymPy without calling eval/sympify on strings."""
    match node:
        case ast.Constant(value=value) if type(value) is int and value.bit_length() <= 128:
            return sp.Integer(value)
        case ast.Constant(value=value) if type(value) is float and math.isfinite(value) and len(str(value)) <= 32:
            return sp.Rational(str(value))
        case ast.Name(id=name):
            if name in bindings:
                return sp.Integer(bindings[name])
            if name == "pi":
                return sp.pi
            if name == "E":
                return sp.E
            if name in free_vars:
                return sp.Symbol(name)
            raise ValueError("unsupported symbol")
        case ast.UnaryOp(op=ast.UAdd() | ast.USub(), operand=operand):
            val = _sympy_expr(operand, bindings, free_vars, sp)
            return -val if isinstance(node.op, ast.USub) else val
        case ast.BinOp(left=left, op=op, right=right):
            a = _sympy_expr(left, bindings, free_vars, sp)
            b = _sympy_expr(right, bindings, free_vars, sp)
            if isinstance(op, ast.Add):
                return a + b
            if isinstance(op, ast.Sub):
                return a - b
            if isinstance(op, ast.Mult):
                return a * b
            if isinstance(op, ast.Div):
                if b == 0:
                    raise ValueError("division by zero")
                return a / b
            if isinstance(op, ast.Mod):
                if a.is_Integer and b.is_Integer and b != 0:
                    return a % b
                raise ValueError("unsupported modulo")
            if isinstance(op, ast.Pow):
                if not b.is_Rational or int(b.q) > 6 or abs(b) > 12:
                    raise ValueError("unsupported symbolic exponent")
                return a ** b
            raise ValueError("unsupported binary operator")
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]):
            vals = [_sympy_expr(arg, bindings, free_vars, sp) for arg in args]
            if len(vals) == 1:
                x = vals[0]
                if name == "sqrt":
                    return sp.sqrt(x)
                if name == "abs":
                    return sp.Abs(x)
                if name == "sin":
                    return sp.sin(x)
                if name == "cos":
                    return sp.cos(x)
                if name == "tan":
                    return sp.tan(x)
                if name == "log":
                    return sp.log(x)
                if name == "exp":
                    return sp.exp(x)
                if name == "factorial":
                    if x.is_Integer and 0 <= int(x) <= 64:
                        return sp.factorial(int(x))
                    raise ValueError("unsupported factorial argument")
            if len(vals) == 2:
                a, b = vals
                if name in ("choose", "binomial"):
                    if a.is_Integer and b.is_Integer and max(abs(int(a)), abs(int(b))) <= 256:
                        return sp.binomial(int(a), int(b))
                    raise ValueError("unsupported binomial argument")
                if name in ("gcd", "lcm"):
                    if a.is_Integer and b.is_Integer:
                        return sp.Integer(_FUNCTIONS[name](int(a), int(b)))
                    raise ValueError("unsupported integer function")
                if name == "Rational":
                    if a.is_Integer and b.is_Integer and b != 0:
                        return sp.Rational(int(a), int(b))
                    raise ValueError("unsupported Rational argument")
                if name == "root":
                    if b.is_Integer and 2 <= int(b) <= 6:
                        return sp.root(a, int(b))
                    raise ValueError("unsupported root index")
            raise ValueError("unsupported call")
        case _:
            raise ValueError("unsupported symbolic expression")


def _sandbox_worker_source() -> str:
    """Return isolated worker main loop executed inside python -I subprocess."""
    return """
import io, json, math, itertools, collections, functools, contextlib
import random, decimal, cmath, statistics, bisect, heapq
from fractions import Fraction
import sympy as sp

ALLOWED = {
    "sympy", "math", "fractions", "itertools", "collections", "functools",
    "random", "decimal", "cmath", "statistics", "bisect", "heapq",
}
REAL_IMPORT = __import__
REAL_PRINT = print

def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    top = name.split(".")[0]
    if top not in ALLOWED or level != 0:
        raise ImportError(f"blocked import: {name}")
    return REAL_IMPORT(name, globals, locals, fromlist, level)

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool, "chr": chr,
    "dict": dict, "divmod": divmod, "enumerate": enumerate, "filter": filter,
    "float": float, "frozenset": frozenset, "hex": hex, "int": int,
    "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "ord": ord, "pow": pow, "range": range,
    "reversed": reversed, "round": round, "set": set, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip, "print": lambda *a, **k: None,
    "__import__": safe_import,
}

PROBE_EXCEPTION_BUILTINS = {
    "complex": complex, "repr": repr, "iter": iter, "next": next, "slice": slice,
    "Exception": Exception, "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
    "IndexError": IndexError, "KeyError": KeyError, "TypeError": TypeError,
}

import sys
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    try:
        req = json.loads(raw)
        mode = req.get("mode", "l1")
        buf = io.StringIO()
        if mode == "probe":
            random.seed(0)
            def probe_print(*args, **kwargs):
                kwargs.setdefault("file", buf)
                REAL_PRINT(*args, **kwargs)
            probe_builtins = {**SAFE_BUILTINS, **PROBE_EXCEPTION_BUILTINS, "print": probe_print}
            ns = {
                "__builtins__": probe_builtins,
                "sp": sp, "sympy": sp, "math": math, "Fraction": Fraction,
                "itertools": itertools, "collections": collections, "functools": functools,
                "random": random, "decimal": decimal, "cmath": cmath,
                "statistics": statistics, "bisect": bisect, "heapq": heapq,
                "comb": math.comb, "gcd": math.gcd, "lcm": math.lcm, "factorial": math.factorial,
            }
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(compile(req["script"], "<probe_sandbox>", "exec"), ns, ns)
            out = {"ok": True, "stdout": buf.getvalue()[:2500], "error": "", "timed_out": False}
        else:
            ns = {
                "__builtins__": SAFE_BUILTINS,
                "sp": sp, "sympy": sp, "math": math, "Fraction": Fraction,
                "itertools": itertools, "collections": collections, "functools": functools,
                "comb": math.comb, "gcd": math.gcd, "lcm": math.lcm, "factorial": math.factorial,
                "EXHAUSTIVE_DOMAIN": False, "DOMAIN_SIZE": None, "RESULT": None,
            }
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(compile(req["script"], "<l1_sandbox>", "exec"), ns, ns)
            res = ns.get("RESULT")
            exhaustive = ns.get("EXHAUSTIVE_DOMAIN") is True
            dom_size = ns.get("DOMAIN_SIZE")
            if isinstance(res, (tuple, list)) and len(res) >= 1:
                tier = str(res[0])
                detail = str(res[1]) if len(res) > 1 and res[1] is not None else ""
            elif isinstance(res, str):
                tier, detail = res, ""
            else:
                tier, detail = "UNCHECKABLE", "missing_result"
            out = {
                "ok": True,
                "tier": tier,
                "detail": detail[:240],
                "exhaustive": exhaustive and type(dom_size) is int and 1 <= dom_size <= 1024,
            }
    except Exception as exc:
        if req.get("mode") == "probe":
            out = {
                "ok": False,
                "stdout": buf.getvalue()[:1200] if "buf" in locals() else "",
                "error": f"{type(exc).__name__}: {exc}"[:300],
                "timed_out": False,
            }
        else:
            out = {"ok": False, "tier": "UNCHECKABLE", "detail": type(exc).__name__, "exhaustive": False}
    sys.__stdout__.write(json.dumps(out) + "\\n")
    sys.__stdout__.flush()
""".strip()


class _SandboxWorker:
    """Lazy persistent isolated subprocess worker with hard wall-clock termination on hang."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        atexit.register(self.close)

    def _spawn(self) -> subprocess.Popen[str]:
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
        return subprocess.Popen(
            [sys.executable, "-I", "-u", "-c", _sandbox_worker_source()],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            env=env,
        )

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except OSError:
            pass
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def run(self, script: str, timeout_s: float = _SANDBOX_TIMEOUT_S, *, mode: str = "l1") -> dict[str, Any]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = self._spawn()
            proc = self._proc
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps({"script": script, "mode": mode}) + "\n")
                proc.stdin.flush()
            except OSError:
                self.close()
                return {"ok": False, "tier": L1_UNCHECKABLE, "detail": "worker_write_failed", "stdout": "", "error": "worker_write_failed", "timed_out": False}

            q: queue.Queue[str] = queue.Queue(maxsize=1)

            def _read_line() -> None:
                try:
                    line = proc.stdout.readline()  # type: ignore[union-attr]
                except (OSError, ValueError):
                    line = ""
                q.put(line)

            reader = threading.Thread(target=_read_line, daemon=True)
            reader.start()
            try:
                line = q.get(timeout=timeout_s)
            except queue.Empty:
                self.close()
                return {"ok": False, "tier": L1_UNCHECKABLE, "detail": "sandbox_timeout", "stdout": "", "error": "sandbox_timeout", "timed_out": True}
            if not line:
                self.close()
                return {"ok": False, "tier": L1_UNCHECKABLE, "detail": "worker_eof", "stdout": "", "error": "worker_eof", "timed_out": False}
            try:
                data = json.loads(line)
                return data if isinstance(data, dict) else {"ok": False, "tier": L1_UNCHECKABLE, "stdout": "", "error": "bad_worker_json", "timed_out": False}
            except json.JSONDecodeError:
                self.close()
                return {"ok": False, "tier": L1_UNCHECKABLE, "detail": "bad_worker_json", "stdout": "", "error": "bad_worker_json", "timed_out": False}


_SANDBOX = _SandboxWorker()


def _check_ast_safety(
    script: str, *, max_chars: int, max_lines: int, require_condition_for_falsified: bool,
) -> tuple[bool, bool, bool, str]:
    """Audit AST safety before execution; returns (valid, has_loop, uses_symbolic_proof, reason)."""
    if not isinstance(script, str) or len(script) > max_chars:
        return False, False, False, "script_too_long"
    nonempty = [ln for ln in script.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not 1 <= len(nonempty) <= max_lines:
        return False, False, False, "line_count_exceeded"
    try:
        tree = ast.parse(script, mode="exec")
    except SyntaxError:
        return False, False, False, "syntax_error"

    has_loop = False
    uses_symbolic = False
    has_condition = False
    mentions_falsified = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await,
                             ast.Yield, ast.YieldFrom, ast.ClassDef, ast.With, ast.AsyncWith)):
            return False, has_loop, uses_symbolic, "forbidden_syntax"
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in _SANDBOX_ALLOWED_IMPORTS:
                    return False, has_loop, uses_symbolic, "forbidden_import"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if node.level != 0 or mod not in _SANDBOX_ALLOWED_IMPORTS or any(a.name == "*" for a in node.names):
                return False, has_loop, uses_symbolic, "forbidden_import"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in {
                "gi_frame", "gi_code", "cr_frame", "ag_frame", "f_locals", "f_globals", "f_builtins",
            }:
                return False, has_loop, uses_symbolic, "forbidden_attr"
            if node.attr in _SANDBOX_PROOF_HELPERS:
                uses_symbolic = True
        elif isinstance(node, ast.Name):
            if node.id in _SANDBOX_FORBIDDEN_NAMES or node.id.startswith("__"):
                return False, has_loop, uses_symbolic, "forbidden_name"
            if node.id in _SANDBOX_PROOF_HELPERS:
                uses_symbolic = True
        elif isinstance(node, (ast.For, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            has_loop = True
        elif isinstance(node, (ast.If, ast.IfExp, ast.Compare, ast.Assert)):
            has_condition = True
        elif isinstance(node, ast.Constant) and node.value == "FALSIFIED_COUNTEREXAMPLE":
            mentions_falsified = True
    if require_condition_for_falsified and mentions_falsified and not has_condition:
        return False, has_loop, uses_symbolic, "unconditional_falsification"
    return True, has_loop, uses_symbolic, "ok"


def _validate_sandbox_ast(script: str) -> tuple[bool, bool, bool, str]:
    """Audit AST safety before L1 execution."""
    return _check_ast_safety(
        script, max_chars=2400, max_lines=30, require_condition_for_falsified=True,
    )


def _validate_probe_ast(script: str, *, max_chars: int = 4500, max_lines: int = 60) -> tuple[bool, str]:
    """Audit AST safety before interactive probe execution."""
    valid, _, _, reason = _check_ast_safety(
        script, max_chars=max_chars, max_lines=max_lines, require_condition_for_falsified=False,
    )
    return valid, reason


def run_sandbox_probe(
    script: str, timeout_s: float = 5.0, *, max_chars: int = 4500, max_lines: int = 60,
) -> dict[str, Any]:
    """Execute one bounded computational probe script in isolated mode and capture stdout."""
    valid, reason = _validate_probe_ast(script, max_chars=max_chars, max_lines=max_lines)
    if not valid:
        return {"ok": False, "stdout": "", "error": f"ast_rejected:{reason}", "timed_out": False}
    res = _SANDBOX.run(script, timeout_s=timeout_s, mode="probe")
    return {
        "ok": res.get("ok") is True,
        "stdout": str(res.get("stdout") or ""),
        "error": str(res.get("error") or ""),
        "timed_out": res.get("timed_out") is True,
    }


def _run_l1_script(script: str) -> L1Result:
    """Execute bounded SymPy/math/fractions/itertools verification script with 4-tier anti-inflation."""
    valid, has_loop, uses_symbolic, reason = _validate_sandbox_ast(script)
    if not valid:
        return L1Result(L1_UNCHECKABLE, l1_tier_to_legacy(L1_UNCHECKABLE), detail=reason)
    res = _SANDBOX.run(script)
    tier = res.get("tier")
    detail = str(res.get("detail") or "")
    exhaustive = res.get("exhaustive") is True
    if tier == L1_PROVED:
        if has_loop and not uses_symbolic and not exhaustive:
            return L1Result(
                L1_WEAK_PASS,
                l1_tier_to_legacy(L1_WEAK_PASS),
                detail=detail or "loop_downgraded_to_weak_pass",
            )
        return L1Result(L1_PROVED, l1_tier_to_legacy(L1_PROVED), detail=detail)
    if tier == L1_FALSIFIED:
        return L1Result(L1_FALSIFIED, l1_tier_to_legacy(L1_FALSIFIED), witness=detail or None, detail=detail)
    if tier == L1_WEAK_PASS:
        return L1Result(L1_WEAK_PASS, l1_tier_to_legacy(L1_WEAK_PASS), detail=detail)
    return L1Result(L1_UNCHECKABLE, l1_tier_to_legacy(L1_UNCHECKABLE), detail=detail)


def _domain_points(var_names: list[str], domain: str | None) -> list[dict[str, int | Fraction]]:
    """Build deterministic bounded probe points respecting declared variable domains."""
    dom = (domain or "integer").casefold()
    if dom == "positive_int":
        vals: list[int | Fraction] = [1, 2, 3, 5, 10]
    elif dom == "nonnegative_int":
        vals = [0, 1, 2, 3, 5, 10]
    elif dom == "positive_real":
        vals = [Fraction(1, 3), Fraction(1, 2), 1, 2, 3, 5]
    elif dom == "nonnegative_real":
        vals = [0, Fraction(1, 3), Fraction(1, 2), 1, 2, 3]
    elif dom == "real":
        vals = [-3, -2, -1, Fraction(-1, 2), 0, Fraction(1, 2), 1, 2, 3]
    else:
        vals = [-3, -2, -1, 0, 1, 2, 3, 5]
    if len(var_names) == 1:
        return [{var_names[0]: v} for v in vals]
    if len(var_names) == 2:
        sub = vals[:5]
        return [{var_names[0]: a, var_names[1]: b} for a in sub for b in sub]
    sub = vals[:3]
    return [
        {var_names[0]: a, var_names[1]: b, var_names[2]: c}
        for a in sub for b in sub for c in sub
    ]


def _check_ineq_sympy(
    left: ast.AST,
    right: ast.AST,
    op: str,
    point: dict[str, int] | None,
    var_names: list[str],
    domain: str | None,
) -> L1Result:
    """Verify or falsify bounded inequalities using SymPy + domain counterexample search."""
    try:
        import sympy as sp
    except ImportError:
        return L1Result(L1_UNCHECKABLE, "uncheckable")
    bindings = point or {}
    free_vars = set(var_names)
    cmp_fn = _INEQ_OPS[op]
    try:
        dom = (domain or "").casefold()
        assump = {}
        if "positive" in dom:
            assump["positive"] = True
        elif "nonnegative" in dom:
            assump["nonnegative"] = True
        elif "real" in dom:
            assump["real"] = True
        if "int" in dom:
            assump["integer"] = True

        lhs_sym = _sympy_expr(left, bindings, free_vars, sp)
        rhs_sym = _sympy_expr(right, bindings, free_vars, sp)
        if assump:
            subs_sym = {sp.Symbol(v): sp.Symbol(v, **assump) for v in var_names}
            lhs_sym = lhs_sym.subs(subs_sym)
            rhs_sym = rhs_sym.subs(subs_sym)
        diff = sp.simplify(lhs_sym - rhs_sym)
        if diff.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
            return L1Result(L1_UNCHECKABLE, "uncheckable")

        # 1. Exact closed constant check
        if not diff.free_symbols:
            if op == "!=":
                if diff == 0 or diff.is_zero is True:
                    return L1Result(L1_FALSIFIED, "fail", witness="lhs == rhs")
                if diff.is_nonzero is True or abs(complex(diff.evalf(30))) > 1e-12:
                    return L1Result(L1_PROVED, "pass")
                return L1Result(L1_UNCHECKABLE, "uncheckable")
            val = complex(diff.evalf(30))
            if abs(val.imag) > 1e-12 or not math.isfinite(val.real):
                return L1Result(L1_UNCHECKABLE, "uncheckable")
            if abs(val.real) <= 1e-12 and diff.is_zero is not True:
                return L1Result(L1_UNCHECKABLE, "uncheckable")
            is_zero = diff == 0 or diff.is_zero is True
            holds = cmp_fn(0.0 if is_zero else val.real, 0.0)
            if point is not None:
                return (
                    L1Result(L1_UNCHECKABLE, "uncheckable")
                    if holds
                    else L1Result(L1_FALSIFIED, "fail", witness=json.dumps(point))
                )
            return L1Result(L1_PROVED, "pass") if holds else L1Result(L1_FALSIFIED, "fail", witness=f"diff={val.real}")

        if point is not None or not var_names:
            return L1Result(L1_UNCHECKABLE, "uncheckable")

        # 2. Counterexample search across domain-valid probe points
        probes = _domain_points(var_names, domain)
        tested = 0
        for probe in probes:
            subs = {
                sp.Symbol(k, **assump) if assump else sp.Symbol(k): (
                    sp.Rational(v.numerator, v.denominator) if isinstance(v, Fraction) else sp.Integer(v)
                )
                for k, v in probe.items()
            }
            sample = diff.subs(subs)
            if sample.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
                continue
            val = complex(sample.evalf(30))
            if abs(val.imag) > 1e-12 or not math.isfinite(val.real):
                continue
            tested += 1
            sval = 0.0 if sample.is_zero is True or abs(val.real) <= 1e-12 else val.real
            if not cmp_fn(sval, 0.0):
                witness_str = json.dumps({k: str(v) for k, v in probe.items()})
                return L1Result(L1_FALSIFIED, "fail", witness=witness_str, detail="inequality_counterexample")

        # 3. Symbolic proof via SymPy ask / quadratic-even polynomial structure
        rel_map = {">=": diff >= 0, ">": diff > 0, "<=": diff <= 0, "<": diff < 0, "!=": sp.Ne(diff, 0)}
        try:
            asked = sp.ask(rel_map[op])
            if asked is True:
                return L1Result(L1_PROVED, "pass")
            if asked is False:
                return L1Result(L1_FALSIFIED, "fail", witness="symbolic_contradiction")
        except (TypeError, ValueError, NotImplementedError, RecursionError):
            pass
        if len(var_names) == 1 and op in {">=", "<=", ">"}:
            sym_v = sp.Symbol(var_names[0], **assump) if assump else sp.Symbol(var_names[0])
            norm_diff = diff if op in {">=", ">"} else -diff
            try:
                poly = sp.Poly(sp.expand(norm_diff), sym_v)
                if poly.degree() == 2:
                    a, b, c = [float(coef.evalf()) for coef in poly.all_coeffs()]
                    disc = b * b - 4 * a * c
                    if a > 0 and (disc < -1e-12 if op == ">" else disc <= 1e-12):
                        return L1Result(L1_PROVED, "pass")
                elif poly.degree() == 0:
                    c0 = float(poly.all_coeffs()[0].evalf())
                    if (c0 > 0) if op == ">" else (c0 >= 0):
                        return L1Result(L1_PROVED, "pass")
            except (sp.PolynomialError, TypeError, ValueError, ArithmeticError, RecursionError):
                pass
        if tested >= 3:
            return L1Result(L1_WEAK_PASS, l1_tier_to_legacy(L1_WEAK_PASS), detail=f"sampled_{tested}_points")
        return L1Result(L1_UNCHECKABLE, "uncheckable")
    except (ValueError, TypeError, ArithmeticError, RecursionError):
        return L1Result(L1_UNCHECKABLE, "uncheckable")


def _check_modular(
    left: ast.AST,
    right: ast.AST,
    op: str,
    modulus: int | None,
    point: dict[str, int] | None,
    var_names: list[str],
) -> L1Result:
    """Verify exact modular congruences or divisibility over closed ints or small residue rings."""
    try:
        if op == "divides":
            if point is not None or not var_names:
                a = _number(left, point or {})
                b = _number(right, point or {})
                if a.denominator != 1 or b.denominator != 1 or a == 0:
                    return L1Result(L1_UNCHECKABLE, "uncheckable")
                ok = (int(b) % int(a)) == 0
                if point is not None:
                    return L1Result(L1_UNCHECKABLE, "uncheckable") if ok else L1Result(
                        L1_FALSIFIED, "fail", witness=json.dumps(point)
                    )
                return L1Result(L1_PROVED, "pass") if ok else L1Result(L1_FALSIFIED, "fail", witness=f"{a} !| {b}")
            if len(var_names) == 1:
                var = var_names[0]
                m = _number(left, {})
                if m.denominator == 1 and 2 <= abs(int(m)) <= 256:
                    mod = abs(int(m))
                    deg = _degree(right, var)
                    if deg <= 12:
                        for r in range(mod):
                            val = _number(right, {var: r})
                            if val.denominator != 1 or int(val) % mod != 0:
                                return L1Result(L1_FALSIFIED, "fail", witness=json.dumps({var: r}))
                        return L1Result(L1_PROVED, "pass", detail=f"exhaustive_mod_{mod}")
                for k in range(-12, 13):
                    a = _number(left, {var: k})
                    b = _number(right, {var: k})
                    if a.denominator != 1 or b.denominator != 1 or a == 0:
                        continue
                    if int(b) % int(a) != 0:
                        return L1Result(L1_FALSIFIED, "fail", witness=json.dumps({var: k}))
                return L1Result(L1_WEAK_PASS, l1_tier_to_legacy(L1_WEAK_PASS), detail="sampled_integer_range")
            return L1Result(L1_UNCHECKABLE, "uncheckable")

        # op == "mod"
        if type(modulus) is not int or modulus < 2:
            return L1Result(L1_UNCHECKABLE, "uncheckable")
        if point is not None or not var_names:
            a = _number(left, point or {})
            b = _number(right, point or {})
            if a.denominator != 1 or b.denominator != 1:
                return L1Result(L1_UNCHECKABLE, "uncheckable")
            ok = (int(a) - int(b)) % modulus == 0
            if point is not None:
                return L1Result(L1_UNCHECKABLE, "uncheckable") if ok else L1Result(
                    L1_FALSIFIED, "fail", witness=json.dumps(point)
                )
            return L1Result(L1_PROVED, "pass") if ok else L1Result(L1_FALSIFIED, "fail", witness=f"{a} != {b} (mod {modulus})")
        if len(var_names) == 1 and modulus <= 256:
            var = var_names[0]
            deg = max(_degree(left, var), _degree(right, var))
            if deg <= 12:
                for r in range(modulus):
                    a = _number(left, {var: r})
                    b = _number(right, {var: r})
                    if a.denominator != 1 or b.denominator != 1:
                        return L1Result(L1_UNCHECKABLE, "uncheckable")
                    if (int(a) - int(b)) % modulus != 0:
                        return L1Result(L1_FALSIFIED, "fail", witness=json.dumps({var: r}))
                return L1Result(L1_PROVED, "pass", detail=f"exhaustive_mod_{modulus}")
    except (ValueError, ArithmeticError, KeyError):
        return L1Result(L1_UNCHECKABLE, "uncheckable")
    return L1Result(L1_UNCHECKABLE, "uncheckable")


def _check_sympy_tiered(
    left: ast.AST, right: ast.AST, point: dict[str, int] | None, var_names: list[str],
) -> L1Result:
    """Verify closed symbolic identities or disprove via exact/high-precision witness."""
    try:
        import sympy as sp
    except ImportError:
        return L1Result(L1_UNCHECKABLE, "uncheckable")
    bindings = point or {}
    free_vars = set(var_names)
    try:
        diff = _sympy_expr(left, bindings, free_vars, sp) - _sympy_expr(right, bindings, free_vars, sp)
        if diff.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
            return L1Result(L1_UNCHECKABLE, "uncheckable")
        expanded = sp.expand(diff)
        if expanded == 0:
            return L1Result(L1_PROVED, "pass") if point is None else L1Result(L1_UNCHECKABLE, "uncheckable")
        simplified = sp.simplify(expanded)
        if simplified == 0 or simplified.is_zero is True:
            return L1Result(L1_PROVED, "pass") if point is None else L1Result(L1_UNCHECKABLE, "uncheckable")
        if not simplified.free_symbols:
            if simplified.is_nonzero is True:
                return L1Result(L1_FALSIFIED, "fail", witness=json.dumps(point) if point else "nonzero_constant")
            num = complex(simplified.evalf(30))
            if math.isfinite(num.real) and math.isfinite(num.imag) and abs(num) > 1e-12:
                return L1Result(L1_FALSIFIED, "fail", witness=json.dumps(point) if point else "nonzero_evalf")
            return L1Result(L1_UNCHECKABLE, "uncheckable")
        if point is None and var_names:
            passed_samples = 0
            for base in (2, 3, -2, 5):
                subs = {sp.Symbol(v): base + i for i, v in enumerate(var_names)}
                sample = simplified.subs(subs)
                if sample.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
                    continue
                if sample.is_nonzero is True:
                    return L1Result(L1_FALSIFIED, "fail", witness=json.dumps({v: base + i for i, v in enumerate(var_names)}))
                num = complex(sample.evalf(30))
                if math.isfinite(num.real) and math.isfinite(num.imag):
                    if abs(num) > 1e-12:
                        return L1Result(L1_FALSIFIED, "fail", witness=json.dumps({v: base + i for i, v in enumerate(var_names)}))
                    passed_samples += 1
            if passed_samples >= 3:
                return L1Result(L1_WEAK_PASS, l1_tier_to_legacy(L1_WEAK_PASS), detail="symbolic_unproved_sample_pass")
        return L1Result(L1_UNCHECKABLE, "uncheckable")
    except (ValueError, TypeError, ArithmeticError, RecursionError):
        return L1Result(L1_UNCHECKABLE, "uncheckable")


def _check_sympy(
    left: ast.AST, right: ast.AST, point: dict[str, int] | None, var_names: list[str],
) -> str:
    return _check_sympy_tiered(left, right, point, var_names).legacy


def check_assertion_tiered(check: dict) -> L1Result:
    """Evaluate a structured assertion or bounded script and return its 4-tier L1 verdict."""
    try:
        if not isinstance(check, dict):
            return L1Result(L1_UNCHECKABLE, "uncheckable")
        if isinstance(check.get("script"), str):
            return _run_l1_script(check["script"])

        op = str(check.get("op") or "==").strip()
        if op not in {"==", *tuple(_INEQ_OPS), "mod", "divides"}:
            return L1Result(L1_UNCHECKABLE, "uncheckable")
        domain = check.get("domain")
        if domain is not None and not isinstance(domain, str):
            return L1Result(L1_UNCHECKABLE, "uncheckable")

        point = check.get("at")
        variable = check.get("variable")
        variables = check.get("variables")
        if variable is not None and variables is not None:
            return L1Result(L1_UNCHECKABLE, "uncheckable")
        var_names: list[str] = []
        if variable is not None:
            if (
                point is not None or not isinstance(variable, str)
                or len(variable) > 8 or not variable.isidentifier()
                or variable in ("pi", "E")
            ):
                return L1Result(L1_UNCHECKABLE, "uncheckable")
            var_names = [variable]
        elif variables is not None:
            if (
                point is not None or not isinstance(variables, list)
                or not 1 <= len(variables) <= 3
                or any(
                    not isinstance(v, str) or len(v) > 8 or not v.isidentifier() or v in ("pi", "E")
                    for v in variables
                )
            ):
                return L1Result(L1_UNCHECKABLE, "uncheckable")
            var_names = list(dict.fromkeys(variables))
        if point is not None and (
            not isinstance(point, dict) or not 1 <= len(point) <= 4
            or any(not k.isidentifier() or type(v) is not int or abs(v) > 256
                   for k, v in point.items())
        ):
            return L1Result(L1_UNCHECKABLE, "uncheckable")

        expressions = []
        for expression in (check["lhs"], check["rhs"]):
            if not isinstance(expression, str) or len(expression) > 240:
                return L1Result(L1_UNCHECKABLE, "uncheckable")
            tree = ast.parse(expression, mode="eval")
            if sum(1 for _ in ast.walk(tree)) > 64:
                return L1Result(L1_UNCHECKABLE, "uncheckable")
            expressions.append(tree.body)
        left, right = expressions

        if op in {"mod", "divides"}:
            return _check_modular(left, right, op, check.get("modulus"), point, var_names)

        if op in _INEQ_OPS:
            if not var_names:
                try:
                    a, b = _number(left, point or {}), _number(right, point or {})
                    holds = _INEQ_OPS[op](a, b)
                    if point is not None:
                        return L1Result(L1_UNCHECKABLE, "uncheckable") if holds else L1Result(
                            L1_FALSIFIED, "fail", witness=json.dumps(point)
                        )
                    return L1Result(L1_PROVED, "pass") if holds else L1Result(L1_FALSIFIED, "fail", witness=f"{a} !{op} {b}")
                except (ValueError, ArithmeticError):
                    return _check_ineq_sympy(left, right, op, point, var_names, domain)
            return _check_ineq_sympy(left, right, op, point, var_names, domain)

        # Standard equality (op == "==")
        if len(var_names) <= 1:
            try:
                if var_names:
                    var = var_names[0]
                    degree = max(_degree(expr, var) for expr in expressions)
                    if degree > 12:
                        return L1Result(L1_UNCHECKABLE, "uncheckable")
                    for x in range(degree + 1):
                        if _number(left, {var: x}) != _number(right, {var: x}):
                            return L1Result(L1_FALSIFIED, "fail", witness=json.dumps({var: x}))
                    return L1Result(L1_PROVED, "pass")
                if _number(left, point or {}) != _number(right, point or {}):
                    return L1Result(L1_FALSIFIED, "fail", witness=json.dumps(point) if point else "unequal_values")
                return L1Result(L1_PROVED, "pass") if point is None else L1Result(L1_UNCHECKABLE, "uncheckable")
            except (ValueError, ArithmeticError):
                return _check_sympy_tiered(left, right, point, var_names)
        return _check_sympy_tiered(left, right, point, var_names)
    except (KeyError, ValueError, SyntaxError, TypeError, ArithmeticError):
        return L1Result(L1_UNCHECKABLE, "uncheckable")


def check_assertion(check: dict) -> str:
    """Check an assertion and return its legacy pass/fail/weak_pass/uncheckable string."""
    return check_assertion_tiered(check).legacy


def _degree(node: ast.AST, variable: str) -> int:
    """Bound degree for exact identity testing at enough distinct integer points."""
    match node:
        case ast.Constant(value=value) if type(value) is int:
            return 0
        case ast.Name(id=name) if name == variable:
            return 1
        case ast.UnaryOp(op=ast.UAdd() | ast.USub(), operand=operand):
            return _degree(operand, variable)
        case ast.BinOp(left=left, op=ast.Add() | ast.Sub(), right=right):
            return max(_degree(left, variable), _degree(right, variable))
        case ast.BinOp(left=left, op=ast.Mult(), right=right):
            return _degree(left, variable) + _degree(right, variable)
        case ast.BinOp(left=left, op=ast.Div(), right=right):
            if _number(right, {}) != 0:
                return _degree(left, variable)
        case ast.BinOp(left=left, op=ast.Pow(), right=right):
            exponent = _number(right, {})
            if exponent.denominator == 1 and 0 <= exponent <= 12:
                return _degree(left, variable) * int(exponent)
    raise ValueError("unsupported polynomial term")


def json_object(text: str) -> dict:
    """Read one object from an isolated review or extraction reply."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1][:-3].strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except (ValueError, RecursionError):
        pass
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            value = json.loads(text[start : end + 1])
            if isinstance(value, dict):
                return value
        except (ValueError, RecursionError):
            return {}
    return {}


@dataclass(frozen=True)
class Lemma:
    """Keep a checked proposition and its local dependencies for this run only."""

    id: str
    step: int
    claim: str
    premises: tuple[str, ...]
    check: str
    global_scope: bool
    matches_source: bool
    l1_tier: str = L1_UNCHECKABLE
    l1_witness: str | None = None


@dataclass(frozen=True)
class GraphExtraction:
    """Describe a parsed graph or a redacted validation failure."""

    nodes: tuple[Lemma, ...] = ()
    outcome: str = "not_requested"
    node_count: int | None = None
    rejected_node: int | None = None


def _normalize_math_text(text: str) -> str:
    """Normalize lightweight markdown and LaTeX spacing for source-quote verification."""
    cleaned = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    cleaned = cleaned.replace("\\cdot", "*").replace("\\times", "*")
    cleaned = _MATH_DELIM_RE.sub(" ", cleaned).casefold()
    cleaned = _OP_SPACE_RE.sub(r"\1", cleaned)
    return _WS_RE.sub(" ", cleaned).strip(" .,:;")


def _matches_source(candidate: str, source: str) -> bool:
    """Verify whether a candidate proposition aligns verbatim or after light math normalization."""
    norm_cand = _normalize_math_text(candidate)
    norm_src = _normalize_math_text(source)
    if len(norm_cand) >= 3 and norm_cand in norm_src:
        return True
    if len(norm_cand) < 12:
        return False
    cand_tokens = _MATH_TOKEN_RE.findall(norm_cand)
    src_token_set = set(_MATH_TOKEN_RE.findall(norm_src))
    if len(cand_tokens) < 5:
        return False
    src_digits = set(re.findall(r"\d+", norm_src))
    if not set(re.findall(r"\d+", norm_cand)).issubset(src_digits):
        return False
    overlap = sum(1 for tok in cand_tokens if tok in src_token_set)
    return overlap / len(cand_tokens) >= 0.85


def _norm_eq_expr(text: str) -> str:
    """Canonicalize simple LaTeX and Python equations for claim-to-check grounding."""
    out = text.replace("**", "^").replace("\\cdot", "*").replace("\\times", "*")
    out = _MATH_DELIM_RE.sub("", out)
    for _ in range(2):
        out, n = _FRAC_NORM_RE.subn(r"(\1)/(\2)", out)
        if n == 0:
            break
    out = out.replace("$", "").replace("*", "")
    out = re.sub(r"\s+", "", out).casefold()
    return re.sub(r"\(([a-z0-9]+)\)", r"\1", out)


def _check_matches_claim(claim: str, lhs: str, rhs: str, op: str = "==") -> bool:
    """Verify that an executable check matches the lemma claim without allowing spoofed checks."""
    op_tok = "=" if op == "==" else op
    equality = f"{lhs} {op_tok} {rhs}"
    if "".join(claim.split()) == "".join(equality.split()):
        return True
    norm_claim = _norm_eq_expr(claim.replace("\\le", "<=").replace("\\ge", ">=").replace("\\neq", "!="))
    norm_eq = _norm_eq_expr(equality)
    if bool(norm_eq) and (norm_eq == norm_claim or (len(norm_eq) >= 5 and norm_eq in norm_claim)):
        return True
    if op in {"mod", "divides"}:
        lhs_n, rhs_n = _norm_eq_expr(lhs), _norm_eq_expr(rhs)
        return len(lhs_n) >= 1 and len(rhs_n) >= 1 and lhs_n in norm_claim and rhs_n in norm_claim
    return False


def _claim_side_to_py(side: str) -> str:
    """Translate a simple LaTeX expression side into bounded Python syntax for L1 checking."""
    out = _MATH_DELIM_RE.sub("", side).strip()
    out = out.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
    for _ in range(2):
        out, n1 = _FRAC_NORM_RE.subn(r"((\1)/(\2))", out)
        out, n2 = _SQRT_NORM_RE.subn(r"sqrt(\1)", out)
        out, n3 = _BINOM_NORM_RE.subn(r"choose(\1,\2)", out)
        if n1 == 0 and n2 == 0 and n3 == 0:
            break
    out = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", out).replace("^", "**")
    out = out.replace("{", "(").replace("}", ")")
    out = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", out)
    return re.sub(r"(\))([a-zA-Z0-9(])", r"\1*\2", out).strip()


def _extract_py_vars(lhs_py: str, rhs_py: str) -> list[str] | None:
    """Parse both Python expressions and collect bounded identifier variables."""
    if not lhs_py or not rhs_py or len(lhs_py) > 240 or len(rhs_py) > 240:
        return None
    try:
        ltree = ast.parse(lhs_py, mode="eval")
        rtree = ast.parse(rhs_py, mode="eval")
    except SyntaxError:
        return None
    vars_found: list[str] = []
    for tree in (ltree, rtree):
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id not in _AUTO_ALLOWED_FUNCS:
                if len(node.id) > 8 or not node.id.isidentifier():
                    return None
                if node.id not in vars_found:
                    vars_found.append(node.id)
    return None if len(vars_found) > 3 else vars_found


_MOD_CLAIM_RE = re.compile(
    r"^(.+?)\s*(?:\\equiv|===|==|=)\s*(.+?)\s*(?:\(\s*(?:\\pmod|pmod|mod)\s*\{?\s*(\d+)\s*\}?\s*\)|\\pmod\s*\{(\d+)\})$",
    re.IGNORECASE,
)
_DIVIDES_CLAIM_RE = re.compile(r"^(.+?)\s*(?:\\mid|\|)\s*(.+)$")


def _auto_l1_check(claim: str, step: int) -> L1Result:
    """Promote/refute closed arithmetic, modular, divisibility, and universal identities safely."""
    stripped = (
        claim.strip().strip("$`").strip()
        .replace("\\leq", "<=").replace("\\geq", ">=")
        .replace("\\le", "<=").replace("\\ge", ">=").replace("\\neq", "!=")
    )

    # 1. Modular congruence: A \equiv B (mod m)
    mod_m = _MOD_CLAIM_RE.match(stripped)
    if mod_m:
        lhs_py = _claim_side_to_py(mod_m.group(1))
        rhs_py = _claim_side_to_py(mod_m.group(2))
        mod_val = int(mod_m.group(3) or mod_m.group(4))
        vars_found = _extract_py_vars(lhs_py, rhs_py)
        if vars_found is not None:
            chk: dict[str, Any] = {"step": step, "op": "mod", "lhs": lhs_py, "rhs": rhs_py, "modulus": mod_val}
            if len(vars_found) == 1:
                chk["variable"] = vars_found[0]
            elif vars_found:
                return L1Result(L1_UNCHECKABLE, "uncheckable")
            return check_assertion_tiered(chk)

    # 2. Divisibility: a | b or a \mid b (only when free vars <= 1 and lhs numeric or constant)
    if "\\mid" in stripped or re.search(r"[^|]\|[^|]", stripped):
        div_m = _DIVIDES_CLAIM_RE.match(stripped)
        if div_m and not any(op in stripped for op in ("=", "<", ">")):
            lhs_py = _claim_side_to_py(div_m.group(1))
            rhs_py = _claim_side_to_py(div_m.group(2))
            vars_found = _extract_py_vars(lhs_py, rhs_py)
            if vars_found is not None and not vars_found:
                return check_assertion_tiered({"step": step, "op": "divides", "lhs": lhs_py, "rhs": rhs_py})

    # 3. Inequalities (closed or universal polynomial-style)
    for op in ("<=", ">=", "!=", "<", ">"):
        if stripped.count(op) == 1 and "=" not in stripped.replace(op, ""):
            raw_lhs, raw_rhs = stripped.split(op, 1)
            lhs_py, rhs_py = _claim_side_to_py(raw_lhs), _claim_side_to_py(raw_rhs)
            vars_found = _extract_py_vars(lhs_py, rhs_py)
            if vars_found is not None:
                chk = {"step": step, "op": op, "lhs": lhs_py, "rhs": rhs_py, "domain": "real"}
                if len(vars_found) == 1:
                    chk["variable"] = vars_found[0]
                elif vars_found:
                    chk["variables"] = vars_found
                res = check_assertion_tiered(chk)
                # Preserve 0-false-positive guarantee on context-dependent free-variable inequalities:
                # only emit FALSIFIED automatically for closed (0-var) claims!
                if vars_found and res.tier == L1_FALSIFIED:
                    return L1Result(L1_UNCHECKABLE, "uncheckable")
                return res

    # 4. Closed / universal equalities
    if any(tok in stripped for tok in ("<=", ">=", "!=", "<", ">")):
        return L1Result(L1_UNCHECKABLE, "uncheckable")
    if stripped.count("=") == 1:
        raw_lhs, raw_rhs = stripped.split("=", 1)
        lhs_py, rhs_py = _claim_side_to_py(raw_lhs), _claim_side_to_py(raw_rhs)
        vars_found = _extract_py_vars(lhs_py, rhs_py)
        if vars_found is not None:
            check: dict[str, Any] = {"step": step, "lhs": lhs_py, "rhs": rhs_py, "at": None}
            if len(vars_found) == 1:
                check["variable"] = vars_found[0]
            elif vars_found:
                check["variables"] = vars_found
            res = check_assertion_tiered(check)
            # Never auto-refute contextual equations like "x = 5" or "x + 1 = 6".
            if not (vars_found and res.tier != L1_PROVED):
                return res

    # 5. Inline math equalities (single or chained) embedded in math prose:
    #    - 0-variable closed equalities (including chained exact arithmetic) can promote or refute;
    #    - 1..3-variable universal identities can safely promote to PROVED_SYMBOLIC (never auto-refute!).
    for m in _INLINE_MATH_RE.finditer(claim):
        block = next((g for g in m.groups() if g), "").strip()
        if not block:
            continue
        for seg in _CHAIN_SPLIT_RE.split(block):
            seg = seg.strip()
            if not seg or "=" not in seg or _APPROX_OR_REL_RE.search(seg):
                continue
            parts = [p.strip() for p in seg.split("=")]
            if len(parts) < 2 or any(not p for p in parts):
                continue
            if len(parts) == 2:
                lhs_py, rhs_py = _claim_side_to_py(parts[0]), _claim_side_to_py(parts[1])
                vars_found = _extract_py_vars(lhs_py, rhs_py)
                if vars_found == []:
                    res = check_assertion_tiered({"step": step, "lhs": lhs_py, "rhs": rhs_py, "at": None})
                    if res.tier in (L1_PROVED, L1_FALSIFIED):
                        return res
                elif vars_found is not None and 1 <= len(vars_found) <= 3:
                    chk_id: dict[str, Any] = {"step": step, "lhs": lhs_py, "rhs": rhs_py, "at": None}
                    if len(vars_found) == 1:
                        chk_id["variable"] = vars_found[0]
                    else:
                        chk_id["variables"] = vars_found
                    res = check_assertion_tiered(chk_id)
                    if res.tier == L1_PROVED:
                        return res
            else:
                closed_segs: list[tuple[str, str]] = []
                for raw_part in parts:
                    py_part = _claim_side_to_py(raw_part)
                    if _extract_py_vars(py_part, "0") == []:
                        try:
                            _number(ast.parse(py_part, mode="eval").body, {})
                            closed_segs.append((raw_part, py_part))
                        except (ValueError, SyntaxError, ArithmeticError):
                            pass
                if len(closed_segs) >= 2:
                    raw_a, py_a = closed_segs[0]
                    for raw_b, py_b in closed_segs[1:]:
                        res = check_assertion_tiered({"step": step, "lhs": py_a, "rhs": py_b, "at": None})
                        if res.tier == L1_FALSIFIED:
                            return L1Result(L1_FALSIFIED, "fail", witness=f"{raw_a} != {raw_b}")
    return L1Result(L1_UNCHECKABLE, "uncheckable")


def scan_steps_closed_l1_error(steps: tuple[str, ...]) -> tuple[int, str] | None:
    """Scan numbered solution steps for exact 0-variable closed rational arithmetic errors."""
    for step_idx, step_text in enumerate(steps, 1):
        for m in _INLINE_MATH_RE.finditer(step_text):
            block = next((g for g in m.groups() if g), "").strip()
            if not block:
                continue
            for seg in _CHAIN_SPLIT_RE.split(block):
                seg = seg.strip()
                if not seg or "=" not in seg or _APPROX_OR_REL_RE.search(seg):
                    continue
                parts = [p.strip() for p in seg.split("=")]
                if len(parts) < 2 or any(not p for p in parts):
                    continue
                closed_segs: list[tuple[str, str]] = []
                for raw_part in parts:
                    py_part = _claim_side_to_py(raw_part)
                    if _extract_py_vars(py_part, "0") == []:
                        try:
                            _number(ast.parse(py_part, mode="eval").body, {})
                            closed_segs.append((raw_part, py_part))
                        except (ValueError, SyntaxError, ArithmeticError):
                            pass
                if len(closed_segs) >= 2:
                    raw_a, py_a = closed_segs[0]
                    for raw_b, py_b in closed_segs[1:]:
                        res = check_assertion_tiered({"step": step_idx, "lhs": py_a, "rhs": py_b, "at": None})
                        if res.tier == L1_FALSIFIED:
                            return (step_idx, f"{raw_a} != {raw_b}")
    return None


def lemma_graph(text: str, steps: tuple[str, ...]) -> GraphExtraction:
    """Require topological dependencies and evidence tied to a source step."""
    raw = json_object(text).get("lemmas")
    if not isinstance(raw, list):
        return GraphExtraction(outcome="missing_lemma_array")
    if not 1 <= len(raw) <= 10:
        return GraphExtraction(outcome="node_count", node_count=len(raw))
    graph = []
    for index, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            return GraphExtraction(outcome="node_shape", node_count=len(raw), rejected_node=index)
        step, claim, premises = item.get("step"), item.get("claim"), item.get("premises")
        if item.get("id") != f"L{index}":
            return GraphExtraction(outcome="node_id", node_count=len(raw), rejected_node=index)
        if type(step) is not int or not 1 <= step <= len(steps):
            return GraphExtraction(outcome="source_step", node_count=len(raw), rejected_node=index)
        if not isinstance(claim, str) or not 0 < len(claim.strip()) <= 400:
            return GraphExtraction(outcome="claim_shape", node_count=len(raw), rejected_node=index)
        if (not isinstance(premises, list)
            or any(p not in [node.id for node in graph] for p in premises)
            or len(set(premises)) != len(premises)):
            return GraphExtraction(outcome="premise_shape", node_count=len(raw), rejected_node=index)
        check = item.get("check")
        l1_res = L1Result(L1_UNCHECKABLE, "uncheckable")
        if isinstance(check, dict):
            check_step = check.get("step", step)
            lhs, rhs = check.get("lhs"), check.get("rhs")
            op = str(check.get("op") or "==").strip()
            if isinstance(check.get("script"), str) and type(check_step) is int and check_step == step or (
                type(check_step) is int
                and check_step == step
                and isinstance(lhs, str)
                and isinstance(rhs, str)
                and _check_matches_claim(claim, lhs, rhs, op)
            ):
                l1_res = check_assertion_tiered(check)
        source = steps[step - 1]
        quote = item.get("source_quote")
        if (
            l1_res.tier == L1_UNCHECKABLE
            and isinstance(quote, str)
            and 0 < len(quote.strip()) <= 400
            and _matches_source(quote, source)
        ):
            claim = quote.strip()
        if l1_res.tier == L1_UNCHECKABLE:
            auto_res = _auto_l1_check(claim, step)
            if auto_res.tier != L1_UNCHECKABLE:
                l1_res = auto_res
        graph.append(Lemma(
            f"L{index}", step, claim, tuple(premises), l1_res.legacy,
            item.get("global_scope") is True,
            _matches_source(claim, source),
            l1_tier=l1_res.tier,
            l1_witness=l1_res.witness,
        ))
    return GraphExtraction(tuple(graph), "parsed", len(raw))


def prune_graph_with_candidates(
    graph: tuple[Lemma, ...], first_error: int, reviewed_prefix: int,
) -> tuple[set[str], tuple[tuple[Lemma, str], ...], tuple[Lemma, ...]]:
    """Propagate invalidation, admit prefix/L1 lemmas, and collect unpolluted post-error L2 candidates."""
    invalid: set[str] = set()
    retained: list[tuple[Lemma, str]] = []
    checked: set[str] = set()
    iso_candidates: list[Lemma] = []
    iso_ids: set[str] = set()
    for node in graph:
        is_falsified = node.l1_tier == L1_FALSIFIED or node.check == "fail"
        if first_error == node.step or is_falsified or invalid.intersection(node.premises):
            invalid.add(node.id)
            continue
        if not node.global_scope:
            continue
        is_proved = node.l1_tier == L1_PROVED or (node.l1_tier == L1_UNCHECKABLE and node.check == "pass")
        if checked.issuperset(node.premises):
            if is_proved and (
                node.step <= reviewed_prefix or not node.premises or (first_error > 0 and node.step > first_error)
            ):
                retained.append((node, L1_EVIDENCE))
                checked.add(node.id)
                continue
            if node.matches_source and node.step <= reviewed_prefix and (first_error == 0 or node.step < first_error):
                retained.append((node, L2_EVIDENCE))
                checked.add(node.id)
                continue
        if (
            first_error > 0
            and node.step > first_error
            and not is_proved
            and node.matches_source
            and all(p in checked or p in iso_ids for p in node.premises)
        ):
            iso_candidates.append(node)
            iso_ids.add(node.id)
    return invalid, tuple(retained), tuple(iso_candidates)


def prune_graph(
    graph: tuple[Lemma, ...], first_error: int, reviewed_prefix: int,
) -> tuple[set[str], tuple[tuple[Lemma, str], ...]]:
    """Propagate invalidation and admit independent global lemmas with strict 4-tier evidence."""
    invalid, retained, _ = prune_graph_with_candidates(graph, first_error, reviewed_prefix)
    return invalid, retained


_PROBE_SOLVER_NAMES = frozenset({
    "solve", "nsolve", "simplify", "factor", "expand", "Matrix", "det",
    "integrate", "limit", "summation", "Rational", "Symbol", "symbols", "Eq",
    "product", "permutations", "combinations", "dp", "dfs", "bfs", "Counter",
})
_HIGH_RISK_PROB_RE = re.compile(
    r"(?:how many|number of (?:ways|ordered|pairs|triples|subsets|tuples|solutions|integers|configurations)|"
    r"find the (?:minimum|maximum|least|largest|greatest|smallest|min|max)|"
    r"\b(?:minimum|maximum|minimal|maximal|largest|smallest|least|greatest)\b|"
    r"\b(?:at least|at most|for all|there exists|probability|expected|expectation)\b|"
    r"\b(?:triangle|circle|polygon|grid|board|chessboard|tetrahedron|sequence|recursion|subset|graph|vertex|vertices)\b|"
    r"\\lfloor|\\rfloor|\\lceil|\\rceil|"
    r"\b(?:19\d{2}|20[0-3]\d)\b|"
    r"\bn\s*(?:>=|>|\\ge|\\geq)\s*\d)",
    re.IGNORECASE,
)


def audit_probe_guardrails(script: str, *, max_chars: int = 4500, max_lines: int = 60) -> dict[str, Any]:
    """Run 0-LLM AST and structural sanity guardrails on a candidate probe script."""
    if not script or not script.strip():
        return {
            "ast_valid": False,
            "ast_reason": "missing_script",
            "uses_random": False,
            "is_trivial_echo": True,
            "has_raw_float_eq": False,
            "has_loop": False,
            "uses_solver": False,
            "can_flip": False,
        }

    ast_valid, ast_reason = _validate_probe_ast(script, max_chars=max_chars, max_lines=max_lines)
    uses_random = False
    has_loop = False
    uses_solver = False
    has_cond = False
    has_raw_float_eq = False

    try:
        tree = ast.parse(script, mode="exec")
    except SyntaxError:
        return {
            "ast_valid": False,
            "ast_reason": "syntax_error",
            "uses_random": False,
            "is_trivial_echo": True,
            "has_raw_float_eq": False,
            "has_loop": False,
            "uses_solver": False,
            "can_flip": False,
        }

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "random":
                    uses_random = True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == "random":
                uses_random = True
        elif isinstance(node, ast.Name):
            if node.id in {"random", "randint", "randrange", "uniform", "gauss", "shuffle"}:
                uses_random = True
            if node.id in _PROBE_SOLVER_NAMES:
                uses_solver = True
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "random":
                uses_random = True
            if node.attr in _PROBE_SOLVER_NAMES:
                uses_solver = True
        elif isinstance(node, (ast.For, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            has_loop = True
        elif isinstance(node, (ast.If, ast.IfExp, ast.Assert)):
            has_cond = True
        elif isinstance(node, ast.Compare) and any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops):
            vals = [node.left, *node.comparators]
            if any(isinstance(v, ast.Constant) and isinstance(v.value, float) for v in vals):
                has_raw_float_eq = True

    is_trivial_echo = (not has_loop) and (not uses_solver) and (not has_cond)
    can_flip = ast_valid and (not uses_random) and (not is_trivial_echo)
    return {
        "ast_valid": ast_valid,
        "ast_reason": ast_reason,
        "uses_random": uses_random,
        "is_trivial_echo": is_trivial_echo,
        "has_raw_float_eq": has_raw_float_eq,
        "has_loop": has_loop,
        "uses_solver": uses_solver,
        "can_flip": can_flip,
    }


_RISK_GATE_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "of", "to", "in", "for", "and", "or",
    "on", "at", "by", "with", "from", "as", "it", "this", "that", "these", "those", "we", "us", "our",
    "let", "so", "thus", "hence", "therefore", "then", "if", "when", "where", "which", "who", "what",
    "have", "has", "had", "can", "will", "get", "find", "step", "final", "answer", "since", "because",
    "using", "given", "problem", "solution", "note", "also", "all", "any", "each",
})


def evaluate_consensus_risk_gate(
    problem: str,
    r1_text: str,
    r2_text: str,
    r1_steps: tuple[str, ...] = (),
    r2_steps: tuple[str, ...] = (),
    *,
    r2_sandbox_ok: bool = False,
    strict_cbw_gate: bool = False,
) -> dict[str, Any]:
    """Compute 0-LLM Risk-Gate decision on whether a consensus pair needs M2 probe."""
    r1_toks = {
        tok
        for tok in re.findall(r"[a-zA-Z0-9_]+", (r1_text or "").lower())
        if tok not in _RISK_GATE_STOPWORDS
    }
    r2_toks = {
        tok
        for tok in re.findall(r"[a-zA-Z0-9_]+", (r2_text or "").lower())
        if tok not in _RISK_GATE_STOPWORDS
    }
    union_n = len(r1_toks | r2_toks)
    jaccard = (len(r1_toks & r2_toks) / union_n) if union_n else 1.0
    cue_match = bool(_HIGH_RISK_PROB_RE.search(problem))
    shallow = len(r1_steps) < 3 or (bool(r2_text.strip()) and len(r2_steps) < 3) or not r2_text.strip()
    similar = (min(len(r1_toks), len(r2_toks)) >= 25) and (jaccard >= 0.65)
    r2_sandbox_verified = bool(r2_sandbox_ok and bool(r2_text.strip()) and not shallow)
    enter_m2 = (
        bool(cue_match or similar or shallow)
        if strict_cbw_gate
        else (False if r2_sandbox_verified else (cue_match or similar or shallow))
    )
    return {
        "enter_m2": enter_m2,
        "problem_cue": cue_match,
        "route_jaccard_ge_055": similar,
        "route_jaccard_high": similar,
        "jaccard": round(jaccard, 4),
        "shallow_steps": shallow,
        "r2_sandbox_verified": r2_sandbox_verified,
    }


def dag_causal_prune_dicts(
    nodes: list[dict[str, Any]],
    first_error_step: int,
) -> tuple[list[str], list[str], list[str]]:
    """Compute causal failure propagation closure over coarse dict DAG nodes."""
    if not nodes or first_error_step <= 0:
        ids = [str(n.get("id")) for n in nodes if isinstance(n, dict) and n.get("id")]
        return [], ids, []
    by_id = {str(n.get("id")): n for n in nodes if isinstance(n, dict) and n.get("id")}
    children: dict[str, list[str]] = {nid: [] for nid in by_id}
    for nid, node in by_id.items():
        for prem in (node.get("premises") or []):
            ps = str(prem)
            if ps in children:
                children[ps].append(nid)
    polluted: set[str] = set()
    queue_ids: deque[str] = deque()
    for nid, node in by_id.items():
        step = node.get("step")
        if (
            isinstance(step, int)
            and step >= first_error_step
            and (step == first_error_step or not bool(node.get("global_scope", False)))
        ):
            polluted.add(nid)
            queue_ids.append(nid)
    while queue_ids:
        cur = queue_ids.popleft()
        for ch in children.get(cur, ()):
            if ch not in polluted:
                polluted.add(ch)
                queue_ids.append(ch)
    retained_ids = [nid for nid in by_id if nid not in polluted]
    independent_claims = [
        str(by_id[nid].get("claim") or "")
        for nid in retained_ids
        if isinstance(by_id[nid].get("step"), int)
        and by_id[nid]["step"] > first_error_step
        and bool(by_id[nid].get("global_scope", False))
        and by_id[nid].get("claim")
    ]
    return sorted(polluted), retained_ids, independent_claims
