"""Feedback regimes, normalized net-utility reward, and delayed/sparse feedback queue (Direction D)."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

ACTIONS_D: tuple[str, ...] = ("CONTINUE", "REPLAN", "RESTART")


def compute_net_utility(
    y: int | float | None,
    tokens: float,
    tool_calls: float,
    *,
    lambda_tok: float = 0.15,
    lambda_tool: float = 0.05,
    tok_scale: float = 6000.0,
    tool_scale: float = 8.0,
) -> float | None:
    if y is None:
        return None
    norm_tok = min(2.0, max(0.0, float(tokens) / max(1.0, tok_scale)))
    norm_tool = min(2.0, max(0.0, float(tool_calls) / max(1.0, tool_scale)))
    return round(float(y) - lambda_tok * norm_tok - lambda_tool * norm_tool, 6)


@dataclass
class PendingFeedback:
    event_id: str
    bucket_key: str
    action: str
    reveal_at_step: int
    observed: bool
    reward: float | None
    y_val: float | None
    tokens: float
    tool_calls: float


class FeedbackScheduleQueue:
    """Deterministic delayed & sparse feedback simulator keyed by event_id."""

    def __init__(self, *, feedback_rate: float, delay_steps: int, seed: int) -> None:
        self.feedback_rate = feedback_rate
        self.delay_steps = delay_steps
        self.rng = random.Random(seed)
        self._queue: deque[PendingFeedback] = deque()

    def enqueue(
        self,
        *,
        event_id: str,
        bucket_key: str,
        action: str,
        current_step: int,
        reward: float | None,
        y_val: float | None,
        tokens: float,
        tool_calls: float,
    ) -> None:
        is_obs = (reward is not None) and (self.rng.random() < self.feedback_rate)
        self._queue.append(
            PendingFeedback(
                event_id=event_id,
                bucket_key=bucket_key,
                action=action,
                reveal_at_step=current_step + (self.delay_steps if self.feedback_rate < 1.0 else 0),
                observed=is_obs,
                reward=reward if is_obs else None,
                y_val=y_val if is_obs else None,
                tokens=tokens,
                tool_calls=tool_calls,
            )
        )

    def pop_ready(self, current_step: int) -> list[PendingFeedback]:
        ready: list[PendingFeedback] = []
        keep: deque[PendingFeedback] = deque()
        while self._queue:
            item = self._queue.popleft()
            if item.reveal_at_step <= current_step:
                ready.append(item)
            else:
                keep.append(item)
        self._queue = keep
        return ready
