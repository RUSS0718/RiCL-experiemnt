"""Multi-turn OpenAI-compatible chat client and usage ledger for 1:1 baseline reproductions."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import urlsplit

from ..runtime.providers.chat_completions import (
    ChatCompletionReply,
    ProviderHTTPError,
    ProviderOutcomeUnknownError,
    ProviderTimeoutError,
    post_chat_completion,
)
from ..runtime.providers.track1 import _get_env_with_win_user_fallback

TOKENRHYTHM_BASE_URL = "https://tokenrhythm.studio/v1"
AIGCPRO_BASE_URL = "https://eo.aigcpro.org/v1"
TOKENRHYTHM_KEY_POOL: tuple[str, ...] = (
    "JIYUAN_1",
    "JIYUAN_5",
    "JIYUAN_6",
    "JIYUAN_7",
    "JIYUAN_8",
    "JIYUAN_9",
    "JIYUAN_2",
    "JIYUAN_3",
    "JIYUAN_4",
)
_KEY_FILE_LOCK = threading.Lock()
_RETRYABLE_HTTP_CODES = frozenset({408, 429, 499, 500, 502, 503, 504})


@dataclass
class UsageLedger:
    """Track cumulative token, request, and wall-time usage across multi-turn/multi-sample calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    api_calls: int = 0
    wall_time_s: float = 0.0
    actions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def record(self, reply: ChatCompletionReply, *, action: str, elapsed_s: float) -> None:
        in_tok = int(reply.input_tokens) if isinstance(reply.input_tokens, int) else 0
        out_tok = int(reply.output_tokens) if isinstance(reply.output_tokens, int) else 0
        rsn_tok = int(reply.reasoning_tokens) if isinstance(reply.reasoning_tokens, int) else 0
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.reasoning_tokens += rsn_tok
        self.total_tokens += in_tok + out_tok
        self.api_calls += 1
        self.wall_time_s += elapsed_s
        self.actions.append(action)
        for w in reply.warnings:
            if w not in self.warnings:
                self.warnings.append(w)


def _endpoints_url(base_url: str) -> str:
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def build_chat_payload(
    *,
    model: str,
    base_url: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    stop: list[str] | None = None,
    reasoning_effort: str | None = "high",
    disable_thinking: bool = False,
) -> dict[str, Any]:
    """Construct provider-compatible chat completion payload preserving reasoning controls."""
    host = (urlsplit(base_url).hostname or "").lower()
    eff = "low" if disable_thinking else (reasoning_effort or "high")
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if stop:
        payload["stop"] = list(stop)

    if host == "tokenrhythm.studio":
        if model == "glm-5.3-flash":
            payload["reasoning_effort"] = eff if eff in ("low", "high", "max") else "high"
        else:
            use_thinking = (not disable_thinking) and eff != "none"
            payload["thinking"] = {"type": "enabled" if use_thinking else "disabled"}
            if use_thinking:
                payload["reasoning_effort"] = eff
    elif host == "eo.aigcpro.org":
        use_thinking = (not disable_thinking) and eff != "none"
        payload["thinking"] = {"type": "enabled" if use_thinking else "disabled"}
        payload["reasoning_effort"] = eff if use_thinking else "none"
    elif host in {"127.0.0.1", "localhost"}:
        payload.pop("stream", None)
        payload.pop("stream_options", None)
    else:
        payload.pop("stream", None)
        payload.pop("stream_options", None)
        if disable_thinking or eff == "none":
            payload["thinking"] = {"type": "disabled"}
            payload["reasoning_effort"] = "none"
        else:
            payload["reasoning_effort"] = eff
    return payload


class BaselineChatClient:
    """Thread-safe OpenAI-compatible multi-turn client with usage ledger and trace emission."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        default_reasoning_effort: str = "high",
        timeout: float = 1800.0,
        max_bytes: int = 33_554_432,
        max_transient_retries: int = 3,
        trace_emit: Callable[[dict[str, Any]], None] | None = None,
        ledger: UsageLedger | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.strip().rstrip("/")
        self.endpoint_url = _endpoints_url(self.base_url)
        self.api_key = api_key
        self.default_reasoning_effort = default_reasoning_effort
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.max_transient_retries = max_transient_retries
        self.trace_emit = trace_emit
        self.ledger = ledger if ledger is not None else UsageLedger()
        self._lock = threading.Lock()

    def fork(
        self,
        *,
        trace_emit: Callable[[dict[str, Any]], None] | None = None,
        ledger: UsageLedger | None = None,
    ) -> BaselineChatClient:
        """Create a view sharing credentials/model with an isolated ledger and trace sink."""
        return BaselineChatClient(
            model=self.model,
            base_url=self.base_url,
            api_key=self.api_key,
            default_reasoning_effort=self.default_reasoning_effort,
            timeout=self.timeout,
            max_bytes=self.max_bytes,
            max_transient_retries=self.max_transient_retries,
            trace_emit=trace_emit if trace_emit is not None else self.trace_emit,
            ledger=ledger if ledger is not None else UsageLedger(),
        )

    def emit(self, event: dict[str, Any]) -> None:
        if self.trace_emit is not None:
            self.trace_emit(event)

    def complete_messages(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 32768,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
        reasoning_effort: str | None = None,
        disable_thinking: bool = False,
        action: str = "chat",
    ) -> ChatCompletionReply:
        """Execute one chat completion request and record token/reasoning usage."""
        eff = self.default_reasoning_effort if reasoning_effort is None else reasoning_effort
        payload = build_chat_payload(
            model=self.model,
            base_url=self.base_url,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            reasoning_effort=eff,
            disable_thinking=disable_thinking,
        )
        with self._lock:
            call_id = self.ledger.api_calls + 1
        self.emit({
            "event": "request_started",
            "call": call_id,
            "action": action,
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "reasoning_effort": eff,
            "disable_thinking": disable_thinking,
            "n_messages": len(messages),
        })
        t0 = monotonic()
        cur_payload = dict(payload)
        attempt = 0
        try:
            while True:
                try:
                    reply = post_chat_completion(
                        self.endpoint_url,
                        api_key=self.api_key,
                        payload=cur_payload,
                        timeout=self.timeout,
                        max_bytes=self.max_bytes,
                        track1_usage=True,
                    )
                    break
                except ProviderHTTPError as exc:
                    # Some reasoning gateways reject `stop` with HTTP 400; retry once without `stop`.
                    if exc.status_code == 400 and "stop" in cur_payload:
                        cur_payload.pop("stop", None)
                        self.emit({
                            "event": "request_retry",
                            "call": call_id,
                            "action": action,
                            "attempt": attempt + 1,
                            "reason": "strip_stop_400",
                        })
                        continue
                    if exc.status_code in _RETRYABLE_HTTP_CODES and attempt < self.max_transient_retries:
                        sleep_s = 2.0 * (2**attempt)
                        attempt += 1
                        self.emit({
                            "event": "request_retry",
                            "call": call_id,
                            "action": action,
                            "attempt": attempt,
                            "reason": f"http_{exc.status_code}",
                            "sleep_s": sleep_s,
                        })
                        time.sleep(sleep_s)
                        continue
                    raise
                except (ProviderOutcomeUnknownError, ProviderTimeoutError) as exc:
                    if attempt < self.max_transient_retries:
                        sleep_s = 2.0 * (2**attempt)
                        attempt += 1
                        self.emit({
                            "event": "request_retry",
                            "call": call_id,
                            "action": action,
                            "attempt": attempt,
                            "reason": f"{type(exc).__name__}:{str(exc)[:120]}",
                            "sleep_s": sleep_s,
                        })
                        time.sleep(sleep_s)
                        continue
                    raise
        except Exception as exc:
            elapsed = monotonic() - t0
            self.emit({
                "event": "request_failed",
                "call": call_id,
                "action": action,
                "error": str(exc)[:240],
                "http_status": getattr(exc, "status_code", None),
                "elapsed_s": round(elapsed, 3),
            })
            raise

        elapsed = monotonic() - t0
        with self._lock:
            self.ledger.record(reply, action=action, elapsed_s=elapsed)
            tot_tokens = self.ledger.total_tokens
        self.emit({
            "event": "request_finished",
            "call": call_id,
            "action": action,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "reasoning_tokens": reply.reasoning_tokens,
            "finish_reason": reply.finish_reason,
            "content_len": len(reply.text or ""),
            "known_total_tokens": tot_tokens,
            "elapsed_s": round(elapsed, 3),
        })
        return reply


def load_exhausted_keys(exhausted_file: Path | None) -> set[str]:
    if exhausted_file is None or not exhausted_file.is_file():
        return set()
    with _KEY_FILE_LOCK:
        try:
            data = json.loads(exhausted_file.read_text(encoding="utf-8"))
            return {str(x) for x in data} if isinstance(data, list) else set()
        except (OSError, ValueError):
            return set()


def mark_exhausted_key(alias: str, exhausted_file: Path | None) -> None:
    if exhausted_file is None:
        return
    with _KEY_FILE_LOCK:
        cur: set[str] = set()
        if exhausted_file.is_file():
            try:
                data = json.loads(exhausted_file.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    cur = {str(x) for x in data}
            except (OSError, ValueError):
                cur = set()
        cur.add(alias)
        exhausted_file.parent.mkdir(parents=True, exist_ok=True)
        exhausted_file.write_text(json.dumps(sorted(cur), indent=2) + "\n", encoding="utf-8")


def probe_tokenrhythm_key(key: str, *, model: str = "glm-5.3-flash") -> int:
    try:
        post_chat_completion(
            _endpoints_url(TOKENRHYTHM_BASE_URL),
            api_key=key,
            payload={
                "model": model,
                "messages": [{"role": "user", "content": "1+1="}],
                "max_tokens": 16,
                "reasoning_effort": "low",
            },
            timeout=30.0,
            max_bytes=1_048_576,
            track1_usage=True,
        )
        return 200
    except ProviderHTTPError as err:
        return err.status_code
    except (OSError, TimeoutError, ValueError):
        return 0


def select_active_tokenrhythm_key(
    *,
    allowed_keys: list[str] | tuple[str, ...] | None = None,
    skip_aliases: set[str] | None = None,
    exhausted_file: Path | None = None,
    probe_model: str = "glm-5.3-flash",
) -> tuple[str, str]:
    """Select the first healthy TokenRhythm key, marking 401/402 keys exhausted."""
    exhausted = load_exhausted_keys(exhausted_file)
    skipped = set(skip_aliases or ())
    candidates = list(allowed_keys) if allowed_keys else list(TOKENRHYTHM_KEY_POOL)
    tentative: tuple[str, str, int] | None = None
    for alias in candidates:
        if alias in exhausted or alias in skipped:
            continue
        val = _get_env_with_win_user_fallback(alias).strip()
        if not val:
            continue
        code = probe_tokenrhythm_key(val, model=probe_model)
        if code == 200:
            return alias, val
        if code in (401, 402):
            mark_exhausted_key(alias, exhausted_file)
            continue
        if tentative is None:
            tentative = (alias, val, code)
    if tentative is not None:
        return tentative[0], tentative[1]
    raise RuntimeError("All candidate TokenRhythm keys are exhausted or unset")


def get_env_secret(name: str) -> str:
    return _get_env_with_win_user_fallback(name).strip()
