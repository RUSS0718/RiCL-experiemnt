"""MathPoolEnv adapter with optional sandboxed read-only Python calculation tool."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from ricl_vnext.core.runner import Action
from ricl_vnext.core.state import Checkpoint, Observation, stable_hash

# Safe builtin modules allowed in read-only math calc sandbox
_BLOCKED_PATTERNS = (
    "import os",
    "import sys",
    "import subprocess",
    "import socket",
    "import urllib",
    "import http",
    "import pathlib",
    "import shutil",
    "open(",
    "__import__",
)


class MathPoolEnv:
    """Reproducible math problem environment with optional Python computation tool."""

    env_version = "math-pool-env-v1"

    def __init__(self, task_record: dict[str, Any], *, allow_python_tool: bool = False) -> None:
        self.task_record = copy.deepcopy(task_record)
        self.allow_python_tool = allow_python_tool
        self.task_id = str(task_record["task_id"])
        self.seed = 0
        self.step_count = 0
        self.tool_history: list[dict[str, Any]] = []
        self.submitted_answer: str | None = None

    def reset(self, task_id: str, seed: int) -> Observation:
        if task_id != self.task_id:
            raise ValueError(f"Mismatched task_id {task_id} != {self.task_id}")
        self.seed = seed
        self.step_count = 0
        self.tool_history = []
        self.submitted_answer = None
        return Observation(
            step=0,
            actor_id="env",
            action_type="reset",
            action_payload={"task_id": task_id, "seed": seed},
            output=str(self.task_record["problem"]),
            ok=True,
            env_version=0,
        )

    def _run_python_calc(self, code: str) -> tuple[bool, str]:
        if not self.allow_python_tool:
            return False, "Tool disabled in current condition"
        lowered = code.lower()
        for pat in _BLOCKED_PATTERNS:
            if pat in lowered:
                return False, f"Blocked unsafe operation in math calc: {pat}"
        tmp_dir = Path(tempfile.mkdtemp(prefix="math_calc_"))
        try:
            script = tmp_dir / "calc.py"
            script.write_text(code, encoding="utf-8")
            env = {"PATH": os.environ.get("PATH", ""), "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=str(tmp_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            out = (proc.stdout or "")[:2000]
            err = (proc.stderr or "")[:600]
            if proc.returncode != 0:
                return False, f"Exit {proc.returncode}: {err or out}".strip()
            return True, out.strip() or "(no stdout)"
        except subprocess.TimeoutExpired:
            return False, "Calculation timed out (5s)"
        finally:
            import shutil

            shutil.rmtree(tmp_dir, ignore_errors=True)

    def act(self, action: Action) -> Observation:
        self.step_count += 1
        if action.action_type == "run_python_calc":
            code = str(action.payload.get("code") or "")
            ok, out = self._run_python_calc(code)
            rec = {
                "step": self.step_count,
                "action_type": "run_python_calc",
                "code_sha256": stable_hash(code),
                "ok": ok,
                "output_sha256": stable_hash(out),
                "env_version": self.env_version,
            }
            self.tool_history.append(rec)
            return Observation(
                step=self.step_count,
                actor_id=str(action.payload.get("actor_id") or "solver"),
                action_type="run_python_calc",
                action_payload={"code": code},
                output=out,
                ok=ok,
                env_version=self.step_count,
                metadata=rec,
            )
        if action.action_type == "submit_answer":
            ans = str(action.payload.get("text") or "")
            self.submitted_answer = ans
            return Observation(
                step=self.step_count,
                actor_id=str(action.payload.get("actor_id") or "solver"),
                action_type="submit_answer",
                action_payload={},
                output="submitted",
                ok=True,
                env_version=self.step_count,
            )
        return Observation(
            step=self.step_count,
            actor_id=str(action.payload.get("actor_id") or "solver"),
            action_type=action.action_type,
            action_payload=dict(action.payload),
            output=f"invalid_action: {action.action_type}",
            ok=False,
            env_version=self.step_count,
        )

    def fingerprint(self) -> str:
        return stable_hash(
            {
                "env_version": self.env_version,
                "task_id": self.task_id,
                "allow_python_tool": self.allow_python_tool,
                "tool_history": self.tool_history,
                "submitted": self.submitted_answer is not None,
            }
        )

    def checkpoint(self) -> Checkpoint:
        recipe = {
            "task_record": self.task_record,
            "allow_python_tool": self.allow_python_tool,
            "seed": self.seed,
            "step_count": self.step_count,
            "tool_history": copy.deepcopy(self.tool_history),
            "submitted_answer": self.submitted_answer,
        }
        import json

        return Checkpoint(
            checkpoint_id=f"{self.task_id}:step{self.step_count}:{self.fingerprint()[:12]}",
            task_id=self.task_id,
            env_hash=self.fingerprint(),
            public_context_hash=stable_hash(self.task_record),
            env_snapshot_or_replay_recipe=json.dumps(recipe, ensure_ascii=False),
            step=self.step_count,
            remaining_budget={},
        )

    def fork(self, checkpoint: Checkpoint, branch_id: str) -> "MathPoolEnv":
        import json

        recipe = json.loads(checkpoint.env_snapshot_or_replay_recipe)
        clone = MathPoolEnv(
            recipe["task_record"],
            allow_python_tool=bool(recipe["allow_python_tool"]),
        )
        clone.seed = int(recipe["seed"])
        clone.step_count = int(recipe["step_count"])
        clone.tool_history = copy.deepcopy(recipe["tool_history"])
        clone.submitted_answer = recipe["submitted_answer"]
        if clone.fingerprint() != checkpoint.env_hash:
            raise RuntimeError(f"MathPoolEnv fork hash mismatch on branch {branch_id}")
        return clone

    def close(self) -> None:
        return None
