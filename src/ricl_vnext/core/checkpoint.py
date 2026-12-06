"""Immutable checkpoint persistence and hash verification (G0.1 / G0.3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .state import Checkpoint, stable_hash


class CheckpointStore:
    """Persist and verify immutable parent checkpoints on disk."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _meta_path(self, checkpoint_id: str) -> Path:
        safe = checkpoint_id.replace("/", "_").replace(":", "_")
        return self.root_dir / f"{safe}.json"

    def save(self, checkpoint: Checkpoint, extra: dict[str, Any] | None = None) -> Path:
        path = self._meta_path(checkpoint.checkpoint_id)
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing.get("env_hash") != checkpoint.env_hash:
                raise RuntimeError(
                    f"Checkpoint immutability violation for {checkpoint.checkpoint_id}"
                )
            return path
        payload = checkpoint.to_dict()
        if extra is not None:
            payload["extra"] = extra
        payload["record_sha256"] = stable_hash(checkpoint.to_dict())
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def load(self, checkpoint_id: str) -> tuple[Checkpoint, dict[str, Any] | None]:
        path = self._meta_path(checkpoint_id)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_id}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        expected_sha = raw.pop("record_sha256", None)
        extra = raw.pop("extra", None)
        ckpt = Checkpoint(**raw)
        if expected_sha is not None and stable_hash(ckpt.to_dict()) != expected_sha:
            raise RuntimeError(f"Checkpoint tampered or corrupted: {checkpoint_id}")
        return ckpt, extra
