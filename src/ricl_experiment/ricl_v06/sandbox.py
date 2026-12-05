"""Isolated Python/SymPy sandbox with AST guardrails for RiCL-v0.6 probes and blind checkers."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

MAX_SCRIPT_CHARS = 10000
MAX_SCRIPT_LINES = 120
DEFAULT_TIMEOUT_S = 5.0

_ALLOWED_IMPORTS = frozenset({
    "sympy", "math", "fractions", "itertools", "collections", "functools",
    "decimal", "cmath", "statistics", "bisect", "heapq", "json", "re",
})

_FORBIDDEN_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "dir", "input", "breakpoint", "exit", "quit", "help",
    "os", "sys", "subprocess", "socket", "pathlib", "shutil", "urllib", "requests",
    "http", "importlib", "builtins", "ctypes", "pickle", "marshal", "memoryview",
    "random", "randint", "randrange", "uniform", "gauss", "shuffle", "choice",
})

_COMPUTE_NAMES = frozenset({
    "solve", "nsolve", "solveset", "simplify", "expand", "factor", "Poly", "Eq",
    "Matrix", "det", "integrate", "limit", "summation", "Rational", "Symbol",
    "symbols", "comb", "perm", "factorial", "gcd", "lcm", "isprime", "factorint",
    "divisors", "binomial", "product", "permutations", "combinations", "Counter",
    "defaultdict", "Fraction", "Decimal", "sqrt", "isqrt", "pow", "abs", "sum",
    "all", "any", "min", "max", "range", "enumerate", "zip", "sorted", "len",
})

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_UNCLOSED_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*)$", re.DOTALL | re.IGNORECASE)


def extract_code_from_response(text: str | None) -> str:
    """Extract Python script from JSON payload (`code` key), closed fence, or truncated unclosed fence."""
    if not text or not str(text).strip():
        return ""
    raw = str(text).strip()
    parsed = extract_last_json_object(raw)
    if isinstance(parsed, dict) and isinstance(parsed.get("code"), str) and parsed["code"].strip():
        return parsed["code"].strip()
    blocks = _CODE_BLOCK_RE.findall(raw)
    if blocks:
        return blocks[-1].strip()
    # Recover code when output stopped inside an unclosed ```python ... block (e.g. token limit).
    unclosed_matches = list(re.finditer(r"```(?:python|py)?\s*\n", raw, re.IGNORECASE))
    if unclosed_matches:
        tail = raw[unclosed_matches[-1].end() :]
        m_tail = _UNCLOSED_CODE_BLOCK_RE.search(raw[unclosed_matches[-1].start() :])
        cand = (m_tail.group(1) if m_tail else tail).strip()
        if cand:
            return cand
    if raw.startswith(("import ", "from ", "def ", "assert ", "for ", "x =", "n =")):
        return raw
    return ""


def extract_last_json_object(text: str | None) -> dict[str, Any] | None:
    """Extract the last valid JSON dict from arbitrary LLM text or stdout."""
    if not text:
        return None
    s = str(text).strip()
    for line in reversed(s.splitlines()):
        stripped = line.strip()
        if stripped.startswith("RESULT_JSON:"):
            candidate = stripped[len("RESULT_JSON:") :].strip()
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    best: dict[str, Any] | None = None
    idx = 0
    while idx < len(s):
        pos = s.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end = decoder.raw_decode(s, pos)
            if isinstance(obj, dict):
                best = obj
            idx = max(pos + 1, end)
        except json.JSONDecodeError:
            idx = pos + 1
    return best


def audit_v06_script(
    code: str,
    *,
    max_chars: int = MAX_SCRIPT_CHARS,
    max_lines: int = MAX_SCRIPT_LINES,
    require_computation: bool = True,
    require_assert: bool = False,
) -> dict[str, Any]:
    """Validate AST safety and anti-triviality invariants before subprocess execution."""
    clean = textwrap.dedent(code or "").strip()
    if not clean:
        return {"ok": False, "reason": "empty_code"}
    if len(clean) > max_chars:
        return {"ok": False, "reason": "script_too_long"}
    if len(clean.splitlines()) > max_lines:
        return {"ok": False, "reason": "too_many_lines"}

    try:
        tree = ast.parse(clean, mode="exec")
    except SyntaxError as exc:
        return {"ok": False, "reason": f"syntax_error:{exc.msg}"}

    has_loop = False
    has_compute = False
    has_cond = False
    non_trivial_asserts = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in _ALLOWED_IMPORTS:
                    return {"ok": False, "reason": f"forbidden_import:{root_mod}"}
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in _ALLOWED_IMPORTS:
                return {"ok": False, "reason": f"forbidden_import:{root_mod}"}
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES or node.id.startswith("__"):
                return {"ok": False, "reason": f"forbidden_name:{node.id}"}
            if node.id in _COMPUTE_NAMES:
                has_compute = True
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in _FORBIDDEN_NAMES:
                return {"ok": False, "reason": f"forbidden_attr:{node.attr}"}
            if node.attr in _COMPUTE_NAMES:
                has_compute = True
        elif isinstance(node, (ast.For, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            has_loop = True
        elif isinstance(node, (ast.If, ast.IfExp)):
            has_cond = True
        elif isinstance(node, ast.FunctionDef):
            has_compute = True
        elif isinstance(node, ast.Assert):
            has_cond = True
            # Reject vacuous `assert True` / constant assertions
            if not isinstance(node.test, ast.Constant):
                non_trivial_asserts += 1

    if require_assert and non_trivial_asserts == 0:
        return {"ok": False, "reason": "missing_non_trivial_assert"}
    if require_computation and not (has_loop or has_compute or has_cond):
        return {"ok": False, "reason": "trivial_no_computation"}

    return {
        "ok": True,
        "reason": "ok",
        "has_loop": has_loop,
        "has_compute": has_compute,
        "has_cond": has_cond,
        "non_trivial_asserts": non_trivial_asserts,
    }


def run_v06_sandbox(
    code: str,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    require_computation: bool = True,
    require_assert: bool = False,
    preamble: str = "",
) -> dict[str, Any]:
    """Execute audited math Python code in a clean temporary directory subprocess."""
    clean = textwrap.dedent(code or "").strip()
    audit = audit_v06_script(
        clean,
        require_computation=require_computation,
        require_assert=require_assert,
    )
    if not audit["ok"]:
        return {
            "exec_ok": False,
            "returncode": -1,
            "stdout": "",
            "stderr": "",
            "error": audit["reason"],
            "audit": audit,
            "result_json": None,
        }

    full_code = f"{preamble.rstrip()}\n\n{clean}\n" if preamble.strip() else clean
    with tempfile.TemporaryDirectory(prefix="ricl_v06_exec_") as tmp_dir:
        prog_path = Path(tmp_dir) / "probe.py"
        prog_path.write_text(full_code, encoding="utf-8")
        env = {
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        try:
            proc = subprocess.run(
                [sys.executable, str(prog_path)],
                cwd=tmp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "exec_ok": False,
                "returncode": -2,
                "stdout": "",
                "stderr": "",
                "error": f"timeout_{timeout_s}s",
                "audit": audit,
                "result_json": None,
            }

    ok = proc.returncode == 0
    stdout = (proc.stdout or "")[:8000]
    stderr = (proc.stderr or "")[:3000]
    err_msg = ""
    if not ok:
        lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
        err_msg = lines[-1] if lines else f"exit_{proc.returncode}"
    res_json = extract_last_json_object(stdout) if ok else None
    return {
        "exec_ok": ok,
        "returncode": int(proc.returncode),
        "stdout": stdout,
        "stderr": stderr,
        "error": err_msg,
        "audit": audit,
        "result_json": res_json,
    }
