"""PyWorkspaceEnv: isolated directory-tree Python workspace with exact checkpoint & fork."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from ricl_vnext.core.runner import Action
from ricl_vnext.core.state import Checkpoint, Observation, stable_hash

PUBLIC_FILES_ALLOWED = ("spec.md", "solution.py", "public_check.py")


class PyWorkspaceEnv:
    """Isolated filesystem workspace per episode/branch with exact snapshot & fork."""

    env_version = "py-workspace-env-v1"

    def __init__(self, task_spec: dict[str, Any], *, workspace_root: Path | None = None) -> None:
        self.task_spec = dict(task_spec)
        self.task_id = str(task_spec["task_id"])
        self._owns_root = workspace_root is None
        self.workspace_dir = workspace_root or Path(
            tempfile.mkdtemp(prefix=f"pyws_{self.task_id.replace('/', '_')}_")
        )
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.seed = 0
        self.step_count = 0
        self.file_versions: dict[str, int] = {}
        self.last_public_check: dict[str, Any] | None = None
        self.closed = False

    def _populate_initial_files(self) -> None:
        for item in list(self.workspace_dir.iterdir()):
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)
        (self.workspace_dir / "spec.md").write_text(
            str(self.task_spec["public_prompt"]), encoding="utf-8"
        )
        (self.workspace_dir / "solution.py").write_text(
            str(self.task_spec["code_prompt"]), encoding="utf-8"
        )
        (self.workspace_dir / "public_check.py").write_text(
            str(self.task_spec["public_check_src"]), encoding="utf-8"
        )
        self.file_versions = {"spec.md": 1, "solution.py": 1, "public_check.py": 1}

    def reset(self, task_id: str, seed: int) -> Observation:
        if task_id != self.task_id:
            raise ValueError(f"Task ID mismatch: {task_id} != {self.task_id}")
        self.seed = seed
        self.step_count = 0
        self.last_public_check = None
        self._populate_initial_files()
        return Observation(
            step=0,
            actor_id="env",
            action_type="reset",
            action_payload={"task_id": task_id, "seed": seed},
            output=f"Workspace initialized with files: {sorted(self.file_versions.keys())}",
            ok=True,
            env_version=self.step_count,
            metadata={"env_hash": self.fingerprint()},
        )

    def _safe_path(self, rel_path: str) -> Path:
        clean = rel_path.strip().lstrip("/\\")
        candidate = (self.workspace_dir / clean).resolve()
        root_res = self.workspace_dir.resolve()
        if candidate != root_res and root_res not in candidate.parents:
            raise ValueError(f"Path traversal blocked: {rel_path}")
        return candidate

    def _run_python_file(self, filename: str, timeout_s: float = 6.0) -> tuple[bool, str, dict[str, Any]]:
        target = self._safe_path(filename)
        if not target.exists():
            return False, f"File not found: {filename}", {"returncode": -1}
        env = dict(os.environ)
        env["MPLBACKEND"] = "Agg"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run(
                [sys.executable, str(target)],
                cwd=str(self.workspace_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            combined = combined.strip()[:2500]
            ok = proc.returncode == 0
            return ok, combined or f"(exit {proc.returncode})", {"returncode": proc.returncode}
        except subprocess.TimeoutExpired:
            return False, f"Execution timed out after {timeout_s}s", {"returncode": -2, "timeout": True}

    def act(self, action: Action) -> Observation:
        self.step_count += 1
        atype = action.action_type
        payload = action.payload
        actor = str(payload.get("actor_id") or "solver")

        if atype == "list_files":
            files = sorted(
                str(p.relative_to(self.workspace_dir)).replace("\\", "/")
                for p in self.workspace_dir.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts
            )
            return Observation(
                step=self.step_count,
                actor_id=actor,
                action_type=atype,
                action_payload={},
                output=json.dumps(files),
                ok=True,
                env_version=self.step_count,
            )

        if atype == "read_file":
            rel = str(payload.get("path") or "solution.py")
            try:
                p = self._safe_path(rel)
                if not p.exists() or not p.is_file():
                    return Observation(
                        step=self.step_count,
                        actor_id=actor,
                        action_type=atype,
                        action_payload={"path": rel},
                        output=f"File not found: {rel}",
                        ok=False,
                        env_version=self.step_count,
                    )
                text = p.read_text(encoding="utf-8", errors="replace")[:8000]
                return Observation(
                    step=self.step_count,
                    actor_id=actor,
                    action_type=atype,
                    action_payload={"path": rel},
                    output=text,
                    ok=True,
                    env_version=self.step_count,
                    metadata={"file_version": self.file_versions.get(rel, 1)},
                )
            except Exception as exc:
                return Observation(
                    step=self.step_count,
                    actor_id=actor,
                    action_type=atype,
                    action_payload={"path": rel},
                    output=f"Error reading {rel}: {exc}",
                    ok=False,
                    env_version=self.step_count,
                )

        if atype == "write_file":
            rel = str(payload.get("path") or "solution.py")
            if rel in {"spec.md", "public_check.py"}:
                return Observation(
                    step=self.step_count,
                    actor_id=actor,
                    action_type=atype,
                    action_payload={"path": rel},
                    output=f"Permission denied: {rel} is read-only",
                    ok=False,
                    env_version=self.step_count,
                )
            content = str(payload.get("content") or "")
            try:
                p = self._safe_path(rel)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
                self.file_versions[rel] = self.file_versions.get(rel, 0) + 1
                return Observation(
                    step=self.step_count,
                    actor_id=actor,
                    action_type=atype,
                    action_payload={"path": rel, "bytes": len(content.encode("utf-8"))},
                    output=f"Wrote {rel} (version {self.file_versions[rel]})",
                    ok=True,
                    env_version=self.step_count,
                    metadata={"file_version": self.file_versions[rel], "env_hash": self.fingerprint()},
                )
            except Exception as exc:
                return Observation(
                    step=self.step_count,
                    actor_id=actor,
                    action_type=atype,
                    action_payload={"path": rel},
                    output=f"Error writing {rel}: {exc}",
                    ok=False,
                    env_version=self.step_count,
                )

        if atype == "run_public_check":
            ok, out, meta = self._run_python_file("public_check.py", timeout_s=6.0)
            self.last_public_check = {"ok": ok, "step": self.step_count, "output": out[:800]}
            return Observation(
                step=self.step_count,
                actor_id=actor,
                action_type=atype,
                action_payload={},
                output=out,
                ok=ok,
                env_version=self.step_count,
                metadata={**meta, "y_env": 1 if ok else 0},
            )

        if atype == "run_probe":
            # Read-only diagnostic snippet run inside workspace without mutating solution.py
            code = str(payload.get("code") or "")
            probe_name = "_probe_tmp.py"
            probe_path = self._safe_path(probe_name)
            before_hash = self._tree_hash(exclude={"_probe_tmp.py"})
            try:
                probe_path.write_text(code, encoding="utf-8")
                ok, out, meta = self._run_python_file(probe_name, timeout_s=5.0)
            finally:
                probe_path.unlink(missing_ok=True)
            after_hash = self._tree_hash(exclude={"_probe_tmp.py"})
            if before_hash != after_hash:
                meta["side_effect_detected"] = True
            return Observation(
                step=self.step_count,
                actor_id=actor,
                action_type=atype,
                action_payload={"code_sha256": stable_hash(code)},
                output=out,
                ok=ok,
                env_version=self.step_count,
                metadata=meta,
            )

        if atype == "submit":
            ok, out, meta = self._run_python_file("public_check.py", timeout_s=6.0)
            self.last_public_check = {"ok": ok, "step": self.step_count, "output": out[:800]}
            return Observation(
                step=self.step_count,
                actor_id=actor,
                action_type=atype,
                action_payload={},
                output=f"submitted (public_check={'PASS' if ok else 'FAIL'}): {out[:600]}",
                ok=True,
                env_version=self.step_count,
                metadata={**meta, "public_check_ok": ok},
            )

        return Observation(
            step=self.step_count,
            actor_id=actor,
            action_type=atype,
            action_payload=dict(payload),
            output=f"invalid_action: {atype}",
            ok=False,
            env_version=self.step_count,
        )

    def _tree_hash(self, exclude: set[str] | None = None) -> str:
        ex = exclude or set()
        items: list[tuple[str, str]] = []
        for p in sorted(self.workspace_dir.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rel = str(p.relative_to(self.workspace_dir)).replace("\\", "/")
            if rel in ex:
                continue
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            items.append((rel, digest))
        return stable_hash(items)

    def fingerprint(self) -> str:
        return self._tree_hash()

    def checkpoint(self) -> Checkpoint:
        snapshot_dir = Path(tempfile.mkdtemp(prefix=f"pyckpt_{self.task_id.replace('/', '_')}_"))
        for p in self.workspace_dir.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                rel = p.relative_to(self.workspace_dir)
                dst = snapshot_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
        recipe = json.dumps(
            {
                "snapshot_dir": str(snapshot_dir),
                "task_spec": self.task_spec,
                "seed": self.seed,
                "step_count": self.step_count,
                "file_versions": dict(self.file_versions),
                "last_public_check": self.last_public_check,
            },
            ensure_ascii=False,
        )
        return Checkpoint(
            checkpoint_id=f"{self.task_id}:step{self.step_count}:{self.fingerprint()[:12]}",
            task_id=self.task_id,
            env_hash=self.fingerprint(),
            public_context_hash=stable_hash(self.task_spec["public_prompt"]),
            env_snapshot_or_replay_recipe=recipe,
            step=self.step_count,
            remaining_budget={},
            file_versions=dict(self.file_versions),
        )

    def fork(self, checkpoint: Checkpoint, branch_id: str) -> "PyWorkspaceEnv":
        recipe = json.loads(checkpoint.env_snapshot_or_replay_recipe)
        snapshot_dir = Path(recipe["snapshot_dir"])
        if not snapshot_dir.exists():
            raise RuntimeError(f"Snapshot directory missing for {checkpoint.checkpoint_id}")
        branch_root = Path(
            tempfile.mkdtemp(prefix=f"pyfork_{branch_id.replace('/', '_')}_")
        )
        for p in snapshot_dir.rglob("*"):
            if p.is_file():
                rel = p.relative_to(snapshot_dir)
                dst = branch_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
        clone = PyWorkspaceEnv(recipe["task_spec"], workspace_root=branch_root)
        clone.seed = int(recipe["seed"])
        clone.step_count = int(recipe["step_count"])
        clone.file_versions = dict(recipe["file_versions"])
        clone.last_public_check = recipe["last_public_check"]
        if clone.fingerprint() != checkpoint.env_hash:
            clone.close()
            raise RuntimeError(
                f"Fork fingerprint mismatch on {branch_id}: {clone.fingerprint()} != {checkpoint.env_hash}"
            )
        return clone

    def close(self) -> None:
        if self._owns_root and not self.closed and self.workspace_dir.exists():
            shutil.rmtree(self.workspace_dir, ignore_errors=True)
            self.closed = True
