"""Thread-safe budget ledger with hard pre-call interception and append-only JSONL persistence."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class BudgetExceededError(RuntimeError):
    """Raised before or during execution when any hard budget cap is reached."""


@dataclass(frozen=True)
class BudgetLimits:
    max_llm_calls: int | None = None
    max_total_tokens: int | None = None
    max_tool_calls: int | None = None
    max_wall_time_s: float | None = None
    max_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LedgerEntry:
    call_id: str
    run_id: str
    study_id: str
    task_id: str
    arm: str
    repeat: int
    role: str
    kind: str  # "llm" | "tool" | "eval" | "snapshot"
    model: str
    gateway: str
    request_id: str
    ok: bool
    is_retry: bool
    prompt_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    usd_cost: float | None
    usage_unknown: bool
    latency_s: float
    error: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BudgetLedger:
    """Thread-safe ledger that persists every LLM/tool/retry event and enforces caps."""

    def __init__(
        self,
        limits: BudgetLimits,
        ledger_path: Path | None = None,
        *,
        started_monotonic: float | None = None,
    ) -> None:
        self.limits = limits
        self.ledger_path = ledger_path
        self._started = started_monotonic if started_monotonic is not None else time.monotonic()
        self._lock = threading.Lock()
        self._seen_call_ids: set[str] = set()
        self._entries: list[LedgerEntry] = []
        self.llm_calls = 0
        self.tool_calls = 0
        self.total_tokens = 0
        self.prompt_tokens = 0
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.total_usd = 0.0
        self.any_usage_unknown = False

        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            if self.ledger_path.exists():
                self._load_existing()

    def _load_existing(self) -> None:
        assert self.ledger_path is not None
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            entry = LedgerEntry(**raw)
            if entry.call_id in self._seen_call_ids:
                continue
            self._ingest_entry(entry)

    def _ingest_entry(self, entry: LedgerEntry) -> None:
        self._seen_call_ids.add(entry.call_id)
        self._entries.append(entry)
        if entry.kind == "llm":
            self.llm_calls += 1
        elif entry.kind == "tool":
            self.tool_calls += 1
        if entry.usage_unknown:
            self.any_usage_unknown = True
        else:
            self.prompt_tokens += int(entry.prompt_tokens or 0)
            self.output_tokens += int(entry.output_tokens or 0)
            self.reasoning_tokens += int(entry.reasoning_tokens or 0)
            self.total_tokens += int(entry.total_tokens or 0)
            self.total_usd += float(entry.usd_cost or 0.0)

    def check_can_proceed(self, *, kind: str = "llm", est_tokens: int = 0, est_usd: float = 0.0) -> None:
        with self._lock:
            elapsed = time.monotonic() - self._started
            if self.limits.max_wall_time_s is not None and elapsed >= self.limits.max_wall_time_s:
                raise BudgetExceededError(
                    f"Wall time limit reached ({elapsed:.1f}s >= {self.limits.max_wall_time_s}s)"
                )
            if kind == "llm" and self.limits.max_llm_calls is not None:
                if self.llm_calls + 1 > self.limits.max_llm_calls:
                    raise BudgetExceededError(
                        f"LLM call cap reached ({self.llm_calls} >= {self.limits.max_llm_calls})"
                    )
            if kind == "tool" and self.limits.max_tool_calls is not None:
                if self.tool_calls + 1 > self.limits.max_tool_calls:
                    raise BudgetExceededError(
                        f"Tool call cap reached ({self.tool_calls} >= {self.limits.max_tool_calls})"
                    )
            if self.limits.max_total_tokens is not None:
                if self.total_tokens + est_tokens > self.limits.max_total_tokens:
                    raise BudgetExceededError(
                        f"Token cap reached ({self.total_tokens}+{est_tokens} > {self.limits.max_total_tokens})"
                    )
            if self.limits.max_usd is not None:
                if self.total_usd + est_usd > self.limits.max_usd:
                    raise BudgetExceededError(
                        f"USD cap reached (${self.total_usd:.4f}+${est_usd:.4f} > ${self.limits.max_usd:.4f})"
                    )

    def record(self, entry: LedgerEntry) -> bool:
        """Record a unique call entry. Returns False if duplicate call_id was skipped."""
        with self._lock:
            if entry.call_id in self._seen_call_ids:
                return False
            self._ingest_entry(entry)
            if self.ledger_path is not None:
                with self.ledger_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
            return True

    def remaining(self) -> dict[str, Any]:
        with self._lock:
            elapsed = time.monotonic() - self._started
            return {
                "llm_calls_used": self.llm_calls,
                "llm_calls_remaining": (
                    None if self.limits.max_llm_calls is None else max(0, self.limits.max_llm_calls - self.llm_calls)
                ),
                "tool_calls_used": self.tool_calls,
                "tool_calls_remaining": (
                    None if self.limits.max_tool_calls is None else max(0, self.limits.max_tool_calls - self.tool_calls)
                ),
                "total_tokens_used": self.total_tokens,
                "tokens_remaining": (
                    None
                    if self.limits.max_total_tokens is None
                    else max(0, self.limits.max_total_tokens - self.total_tokens)
                ),
                "usd_used": round(self.total_usd, 6),
                "usd_remaining": (
                    None if self.limits.max_usd is None else max(0.0, round(self.limits.max_usd - self.total_usd, 6))
                ),
                "elapsed_s": round(elapsed, 2),
                "usage_unknown": self.any_usage_unknown,
            }

    def summary(self) -> dict[str, Any]:
        with self._lock:
            n_retries = sum(1 for e in self._entries if e.is_retry)
            n_errors = sum(1 for e in self._entries if not e.ok)
            return {
                "llm_calls": self.llm_calls,
                "tool_calls": self.tool_calls,
                "retries": n_retries,
                "errors": n_errors,
                "prompt_tokens": self.prompt_tokens,
                "output_tokens": self.output_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "total_tokens": self.total_tokens,
                "total_usd": round(self.total_usd, 6),
                "any_usage_unknown": self.any_usage_unknown,
                "wall_time_s": round(time.monotonic() - self._started, 2),
            }
