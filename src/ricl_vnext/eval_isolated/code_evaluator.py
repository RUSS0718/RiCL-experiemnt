"""Isolated subprocess evaluator for BigCodeBench workspaces."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ricl_vnext.core.evaluation_contract import EvalResult

EVALUATOR_ID = "bigcodebench-unittest-isolated-v1"
EVALUATOR_VERSION = "1.0.0"


def evaluate_code_workspace(
    *,
    task_id: str,
    arm: str,
    repeat: int,
    workspace_dir: Path,
    hidden_eval_dir: Path,
    timeout_s: float = 10.0,
) -> EvalResult:
    """Evaluate workspace solution.py against the complete hidden unittest suite in a fresh dir."""
    safe_id = task_id.replace("/", "_")
    eval_file = hidden_eval_dir / f"{safe_id}.json"
    if not eval_file.exists():
        return EvalResult(
            task_id=task_id,
            arm=arm,
            repeat=repeat,
            eval_status="evaluator_error",
            y_true=None,
            evaluator_id=EVALUATOR_ID,
            evaluator_version=EVALUATOR_VERSION,
            reason=f"missing hidden eval spec for {task_id}",
        )

    sol_path = workspace_dir / "solution.py"
    if not sol_path.exists():
        return EvalResult(
            task_id=task_id,
            arm=arm,
            repeat=repeat,
            eval_status="evaluated",
            y_true=0,
            evaluator_id=EVALUATOR_ID,
            evaluator_version=EVALUATOR_VERSION,
            reason="solution.py missing",
        )

    sol_code = sol_path.read_text(encoding="utf-8", errors="replace")
    if not sol_code.strip():
        return EvalResult(
            task_id=task_id,
            arm=arm,
            repeat=repeat,
            eval_status="evaluated",
            y_true=0,
            evaluator_id=EVALUATOR_ID,
            evaluator_version=EVALUATOR_VERSION,
            reason="empty solution.py",
        )

    spec = json.loads(eval_file.read_text(encoding="utf-8"))
    test_src = str(spec["test_src"])
    hidden_methods = list(spec.get("hidden_test_methods") or [])
    all_methods = list(spec.get("all_test_methods") or [])

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"bcb_eval_{safe_id}_"))
    try:
        # Copy auxiliary non-test files from workspace if any (never overwrite test runner)
        for item in workspace_dir.iterdir():
            if item.is_file() and item.name not in {"public_check.py", "_eval_runner.py"}:
                shutil.copy2(item, tmp_dir / item.name)

        runner_script = (
            sol_code
            + "\n\n"
            + test_src
            + "\n\nimport json, unittest\n"
            + "if __name__ == '__main__':\n"
            + "    loader = unittest.TestLoader()\n"
            + "    suite = loader.loadTestsFromTestCase(TestCases)\n"
            + "    res = unittest.TextTestRunner(verbosity=0).run(suite)\n"
            + "    failed = [str(t[0]) for t in res.failures] + [str(t[0]) for t in res.errors]\n"
            + "    print('__EVAL_JSON__' + json.dumps({'run': res.testsRun, 'failures': len(res.failures), 'errors': len(res.errors), 'ok': res.wasSuccessful(), 'failed_tests': failed}))\n"
        )
        runner_path = tmp_dir / "_eval_runner.py"
        runner_path.write_text(runner_script, encoding="utf-8")

        env = dict(os.environ)
        env["MPLBACKEND"] = "Agg"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, str(runner_path)],
            cwd=str(tmp_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        marker_line = ""
        for line in reversed(proc.stdout.splitlines()):
            if "__EVAL_JSON__" in line:
                marker_line = line.split("__EVAL_JSON__", 1)[1].strip()
                break
        if not marker_line:
            err_tail = (proc.stderr or proc.stdout or "")[-400:]
            return EvalResult(
                task_id=task_id,
                arm=arm,
                repeat=repeat,
                eval_status="evaluated",
                y_true=0,
                evaluator_id=EVALUATOR_ID,
                evaluator_version=EVALUATOR_VERSION,
                reason=f"syntax_or_import_error:rc={proc.returncode}",
                details={"stderr_tail": err_tail, "total_tests": len(all_methods)},
            )
        parsed = json.loads(marker_line)
        ok = bool(parsed.get("ok")) and proc.returncode == 0
        return EvalResult(
            task_id=task_id,
            arm=arm,
            repeat=repeat,
            eval_status="evaluated",
            y_true=1 if ok else 0,
            evaluator_id=EVALUATOR_ID,
            evaluator_version=EVALUATOR_VERSION,
            reason="all_tests_passed" if ok else "tests_failed",
            details={
                "tests_run": parsed.get("run"),
                "failures": parsed.get("failures"),
                "errors": parsed.get("errors"),
                "hidden_methods_count": len(hidden_methods),
                "total_methods_count": len(all_methods),
                "failed_tests": (parsed.get("failed_tests") or [])[:10],
            },
        )
    except subprocess.TimeoutExpired:
        return EvalResult(
            task_id=task_id,
            arm=arm,
            repeat=repeat,
            eval_status="evaluated",
            y_true=0,
            evaluator_id=EVALUATOR_ID,
            evaluator_version=EVALUATOR_VERSION,
            reason="eval_timeout",
        )
    except Exception as exc:
        return EvalResult(
            task_id=task_id,
            arm=arm,
            repeat=repeat,
            eval_status="eval_unknown",
            y_true=None,
            evaluator_id=EVALUATOR_ID,
            evaluator_version=EVALUATOR_VERSION,
            reason=f"evaluator_exception:{type(exc).__name__}",
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
