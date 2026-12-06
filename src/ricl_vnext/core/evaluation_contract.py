"""Unified evaluation contract, termination categories, and isolated evaluation types."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class TerminationReason(StrEnum):
    """Standardized episode termination categories per protocol section 1.4."""

    SUCCESS = "success"
    TASK_WRONG = "task_wrong"
    INVALID_ACTION = "invalid_action"
    SOLVER_FORMAT = "solver_format"
    TIMEOUT = "timeout"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PROVIDER_ERROR = "provider_error"
    EVAL_UNKNOWN = "eval_unknown"
    STATE_MISMATCH = "state_mismatch"
    OTHER = "other"


@dataclass(frozen=True)
class EvalResult:
    """Output produced solely by the isolated evaluator process."""

    task_id: str
    arm: str
    repeat: int
    eval_status: str  # "evaluated" | "eval_unknown" | "evaluator_error"
    y_true: int | None  # 1, 0, or None when unknown
    evaluator_id: str
    evaluator_version: str
    reason: str = ""
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["Y_true"] = payload.pop("y_true")
        return payload
