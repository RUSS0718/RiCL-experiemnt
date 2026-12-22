"""Equal-privilege isolated Python executor matching ToRA, Qwen2.5-Math, and CRITIC semantics."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

_RUNNER_HARNESS = r'''
import ast
import io
import json
import sys
import traceback
from contextlib import redirect_stdout

code_path = sys.argv[1]
mode = sys.argv[2]
with open(code_path, "r", encoding="utf-8") as fh:
    code = fh.read()

ns = {"__name__": "__main__"}
buf = io.StringIO()

try:
    tree = ast.parse(code, mode="exec")
    if mode == "stdout":
        with redirect_stdout(buf):
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                body_prefix = ast.Module(body=tree.body[:-1], type_ignores=[])
                last_expr = ast.Expression(body=tree.body[-1].value)
                ast.fix_missing_locations(body_prefix)
                ast.fix_missing_locations(last_expr)
                exec(compile(body_prefix, "<tir>", "exec"), ns)
                val = eval(compile(last_expr, "<tir>", "eval"), ns)
                out = buf.getvalue()
                if not out.strip() and val is not None:
                    print(repr(val))
            else:
                exec(compile(tree, "<tir>", "exec"), ns)
        print(json.dumps({"ok": True, "stdout": buf.getvalue().strip(), "report": "Done"}))
    else:
        with redirect_stdout(buf):
            exec(compile(tree, "<critic>", "exec"), ns)
        pred = None
        if "answer" in ns and ns["answer"] is not None:
            pred = ns["answer"]
        elif callable(ns.get("solution")):
            with redirect_stdout(buf):
                pred = ns["solution"]()
        else:
            lines = [ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()]
            if lines:
                pred = lines[-1]
        pred_str = None if pred is None else str(pred)
        print(json.dumps({"ok": pred_str is not None, "pred": pred_str, "stdout": buf.getvalue().strip(), "report": "Done"}))
except Exception as exc:
    rep = f"{type(exc).__name__}: {exc}"
    print(json.dumps({"ok": False, "pred": None, "stdout": buf.getvalue().strip(), "report": rep}))
'''


def _run_harness(code: str, *, mode: str, timeout_s: float = 10.0) -> dict[str, object]:
    clean_code = textwrap.dedent(code).strip()
    if not clean_code:
        return {"ok": False, "pred": None, "stdout": "", "report": "SyntaxError: empty code"}
    with tempfile.TemporaryDirectory(prefix="ricl_baseline_exec_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        code_file = tmp_path / "prog.py"
        harness_file = tmp_path / "harness.py"
        code_file.write_text(clean_code, encoding="utf-8")
        harness_file.write_text(_RUNNER_HARNESS, encoding="utf-8")
        env = {
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        try:
            proc = subprocess.run(
                [sys.executable, str(harness_file), str(code_file), mode],
                cwd=tmp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "pred": None, "stdout": "", "report": "Timeout Error"}

        last_line = next(
            (ln.strip() for ln in reversed(proc.stdout.splitlines()) if ln.strip()),
            "",
        )
        if last_line.startswith("{"):
            try:
                import json

                parsed = json.loads(last_line)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                parsed = None
        err_msg = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
        return {"ok": False, "pred": None, "stdout": "", "report": err_msg[:500]}


def execute_stdout(code: str, *, timeout_s: float = 10.0) -> tuple[str, str]:
    """Execute Python code in an isolated subprocess matching ToRA / Qwen2.5-Math stdout semantics.

    Returns `(stdout_text, report)` where `report == "Done"` on clean execution.
    """
    res = _run_harness(code, mode="stdout", timeout_s=timeout_s)
    stdout = str(res.get("stdout") or "").strip()
    report = str(res.get("report") or "Error")
    return stdout, report


def execute_answer_var(code: str, *, timeout_s: float = 10.0) -> tuple[str | None, str]:
    """Execute Python code matching CRITIC `safe_execute` (`answer` variable or `solution()`).

    Returns `(pred_str_or_None, report)` where `report == "Done"` on clean execution.
    """
    res = _run_harness(code, mode="answer_var", timeout_s=timeout_s)
    pred = res.get("pred")
    report = str(res.get("report") or "Error")
    return (str(pred) if pred is not None else None), report
