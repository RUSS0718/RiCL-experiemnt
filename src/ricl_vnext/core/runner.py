"""Core runner protocols, standardized trace record (section 7.1), and JSONL storage."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .state import Checkpoint, Observation, utc_now_iso


@dataclass(frozen=True)
class Action:
    action_type: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionSpec:
    action_id: str
    description: str
    reversible: bool = True


@dataclass(frozen=True)
class Decision:
    action_id: str
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)


class TaskEnv(Protocol):
    def reset(self, task_id: str, seed: int) -> Observation: ...
    def act(self, action: Action) -> Observation: ...
    def checkpoint(self) -> Checkpoint: ...
    def fork(self, checkpoint: Checkpoint, branch_id: str) -> "TaskEnv": ...
    def fingerprint(self) -> str: ...
    def close(self) -> None: ...


class Solver(Protocol):
    def step(self, public_view: dict[str, Any], budget: dict[str, Any]) -> Action: ...


class Controller(Protocol):
    def choose(self, observable_state: dict[str, Any], actions: list[ActionSpec]) -> Decision: ...


@dataclass
class TraceRecord:
    """Protocol section 7.1 minimal trace schema."""

    run_id: str
    study_id: str
    task_id: str
    task_family: str
    split: str
    arm: str
    repeat: int
    seed: int
    checkpoint_id: str
    parent_env_hash: str
    context_hash: str
    model: str
    gateway: str
    request_ids: list[str]
    tool_events: list[dict[str, Any]]
    action_or_share_id: str
    intervention_spec_hash: str
    candidate_pool_hash: str
    visibility_policy: str
    feedback_regime: str  # "EVAL_ONLY" | "OBSERVED_ENV_FEEDBACK"
    feedback_observed: bool
    logging_propensity: float | None
    decision_timestamp: str
    feedback_timestamp: str | None
    budget_allocated: dict[str, Any]
    usage_actual: dict[str, Any]
    usage_unknown: bool
    termination: str
    terminal_artifact_ref: str
    evaluator_id: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SafeJsonlWriter:
    """Thread-safe append-only JSONL writer with key-based idempotency."""

    def __init__(self, path: Path, key_fields: tuple[str, ...] = ()) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.key_fields = key_fields
        self._lock = threading.Lock()
        self._seen: set[tuple[Any, ...]] = set()
        if self.path.exists() and self.key_fields:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                self._seen.add(tuple(obj.get(k) for k in self.key_fields))

    def has_key(self, record: dict[str, Any]) -> bool:
        if not self.key_fields:
            return False
        k = tuple(record.get(f) for f in self.key_fields)
        with self._lock:
            return k in self._seen

    def write(self, record: dict[str, Any]) -> bool:
        k = tuple(record.get(f) for f in self.key_fields) if self.key_fields else None
        with self._lock:
            if k is not None and k in self._seen:
                return False
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if k is not None:
                self._seen.add(k)
            return True


def make_trace_base(
    *,
    run_id: str,
    study_id: str,
    task_id: str,
    task_family: str,
    split: str,
    arm: str,
    repeat: int,
    seed: int,
    model: str,
    gateway: str,
    checkpoint_id: str = "root",
    parent_env_hash: str = "",
    context_hash: str = "",
    visibility_policy: str = "independent",
    feedback_regime: str = "EVAL_ONLY",
    evaluator_id: str = "unknown",
) -> TraceRecord:
    return TraceRecord(
        run_id=run_id,
        study_id=study_id,
        task_id=task_id,
        task_family=task_family,
        split=split,
        arm=arm,
        repeat=repeat,
        seed=seed,
        checkpoint_id=checkpoint_id,
        parent_env_hash=parent_env_hash,
        context_hash=context_hash,
        model=model,
        gateway=gateway,
        request_ids=[],
        tool_events=[],
        action_or_share_id="",
        intervention_spec_hash="",
        candidate_pool_hash="",
        visibility_policy=visibility_policy,
        feedback_regime=feedback_regime,
        feedback_observed=False,
        logging_propensity=None,
        decision_timestamp=utc_now_iso(),
        feedback_timestamp=None,
        budget_allocated={},
        usage_actual={},
        usage_unknown=False,
        termination="other",
        terminal_artifact_ref="",
        evaluator_id=evaluator_id,
    )
