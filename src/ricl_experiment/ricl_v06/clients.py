"""Thread-safe model client routing dsflash->API_KEY_GUO and fallback/3rd models->JIYUAN_1..3 or local vLLM."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

from ricl_experiment.motivation_v4.client import AllKeysExhaustedError, read_env_with_hkcu_fallback
from ricl_experiment.runtime.providers.chat_completions import (
    ChatCompletionReply,
    ProviderConfigurationError,
    ProviderHTTPError,
    ProviderOutcomeUnknownError,
    ProviderProtocolError,
    ProviderTimeoutError,
    post_chat_completion,
)
from ricl_experiment.runtime.providers.track1 import AIGCPRO_HOST, TOKENRHYTHM_HOST

DEFAULT_JIYUAN_KEYS: tuple[str, ...] = ("JIYUAN_1", "JIYUAN_2", "JIYUAN_3")


@dataclass(frozen=True)
class V06CallRecord:
    """Normalized usage and status record for a single RiCL-v0.6 model request."""

    role: str
    mode: str
    model: str
    key_env: str
    ok: bool
    prompt_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    finish_reason: str
    latency_s: float
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_v06_payload(
    *,
    model: str,
    host: str,
    messages: list[dict[str, str]],
    mode: str,
    temperature: float | None = None,
    top_p: float = 0.95,
    max_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Construct provider-specific payload for fast/algo/think/high_probe execution modes."""
    is_fast = mode in ("fast", "algo")
    is_high_probe = mode == "high_probe"
    temp = (0.0 if is_fast else (0.3 if is_high_probe else 0.7)) if temperature is None else temperature

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temp,
        "top_p": 1.0 if temp == 0.0 else top_p,
    }

    if host == AIGCPRO_HOST:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
        if mode == "fast":
            payload["max_tokens"] = max_tokens_override or 3072
            payload["thinking"] = {"type": "disabled"}
            payload["reasoning_effort"] = "none"
        elif mode == "algo":
            payload["max_tokens"] = max_tokens_override or 6144
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = "low"
        elif is_high_probe:
            payload["max_tokens"] = max_tokens_override or 16384
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = "high"
        else:
            payload["max_tokens"] = max_tokens_override or 32768
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = "high"
        return payload

    if host == TOKENRHYTHM_HOST:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
        if model == "glm-5.3-flash":
            if mode == "fast":
                payload["max_tokens"] = max_tokens_override or 4096
                payload["reasoning_effort"] = "low"
            elif mode == "algo":
                payload["max_tokens"] = max_tokens_override or 6144
                payload["reasoning_effort"] = "low"
            elif is_high_probe:
                payload["max_tokens"] = max_tokens_override or 16384
                payload["reasoning_effort"] = "high"
            else:
                payload["max_tokens"] = max_tokens_override or 32768
                payload["reasoning_effort"] = "high"
        elif model == "qwen3.8-flash":
            if mode == "fast":
                payload["max_tokens"] = max_tokens_override or 3072
                payload["thinking"] = {"type": "disabled"}
            elif mode == "algo":
                payload["thinking"] = {"type": "enabled"}
                payload["thinking_budget"] = 3072
                payload["max_tokens"] = max_tokens_override or 3072
            elif is_high_probe:
                payload["thinking"] = {"type": "enabled"}
                payload["thinking_budget"] = 12288
                payload["max_tokens"] = max_tokens_override or 4096
            else:
                # TokenRhythm Qwen3.8 caps completion via max_tokens and reasoning via thinking_budget.
                payload["thinking"] = {"type": "enabled"}
                payload["thinking_budget"] = 24576
                payload["max_tokens"] = max_tokens_override or 8192
        else:
            if is_fast:
                payload["max_tokens"] = max_tokens_override or 3072
                payload["thinking"] = {"type": "disabled"}
            else:
                payload["max_tokens"] = max_tokens_override or (16384 if is_high_probe else 32768)
                payload["thinking"] = {"type": "enabled"}
                payload["reasoning_effort"] = "high"
        return payload

    # Local / Colab OpenAI-compatible vLLM endpoint
    if is_fast:
        payload["max_tokens"] = max_tokens_override or (4096 if mode == "algo" else 3072)
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload["max_tokens"] = max_tokens_override or (16384 if is_high_probe else 32768)
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    return payload


class V06ModelClient:
    """Thread-safe model client with explicit API_KEY_GUO / JIYUAN_1..3 / vLLM key routing."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str | None = None,
        key_names: tuple[str, ...] | None = None,
        api_key_override: str | None = None,
        timeout: float = 1800.0,
        max_retries_per_call: int = 3,
    ) -> None:
        self.model = model
        if base_url:
            clean_url = base_url.strip().rstrip("/")
            self.endpoint_url = clean_url if clean_url.endswith("/chat/completions") else (
                f"{clean_url}/chat/completions" if clean_url.endswith("/v1") else f"{clean_url}/v1/chat/completions"
            )
            self.host = (urlsplit(clean_url).hostname or "").lower()
        elif model == "deepseek-v4.1-flash":
            self.host = AIGCPRO_HOST
            self.endpoint_url = f"https://{AIGCPRO_HOST}/v1/chat/completions"
        else:
            self.host = TOKENRHYTHM_HOST
            self.endpoint_url = f"https://{TOKENRHYTHM_HOST}/v1/chat/completions"

        self.timeout = float(timeout)
        self.max_retries_per_call = max_retries_per_call
        self._lock = threading.Lock()
        self._key_pool: list[tuple[str, str]] = []

        if api_key_override:
            self._key_pool.append(("EXPLICIT", api_key_override.strip()))
        elif self.host in {"127.0.0.1", "localhost"} or self.endpoint_url.startswith("http://"):
            self._key_pool.append(("LOCAL_VLLM", os.environ.get("VLLM_API_KEY", "vllm-local-key-9f8e7d6c")))
        else:
            default_keys = ("API_KEY_GUO",) if self.host == AIGCPRO_HOST else DEFAULT_JIYUAN_KEYS
            for env_name in (key_names or default_keys):
                val = str(read_env_with_hkcu_fallback(env_name) or "").strip()
                if val:
                    self._key_pool.append((env_name, val))

        if not self._key_pool:
            raise ProviderConfigurationError(f"No credentials configured for model={model}, host={self.host}")
        self._exhausted: set[str] = set()
        self._active_idx = 0

    def _acquire_key(self) -> tuple[str, str]:
        with self._lock:
            n = len(self._key_pool)
            for offset in range(n):
                idx = (self._active_idx + offset) % n
                env_name, val = self._key_pool[idx]
                if env_name not in self._exhausted:
                    self._active_idx = (idx + 1) % n
                    return env_name, val
            raise AllKeysExhaustedError(f"All configured keys exhausted: {[k for k, _ in self._key_pool]}")

    def _mark_exhausted(self, env_name: str) -> None:
        with self._lock:
            self._exhausted.add(env_name)

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        role: str,
        mode: str = "fast",
        temperature: float | None = None,
        max_tokens_override: int | None = None,
    ) -> tuple[str, V06CallRecord]:
        """Dispatch a single completion call with transient retries and key rotation."""
        payload = build_v06_payload(
            model=self.model,
            host=self.host,
            messages=messages,
            mode=mode,
            temperature=temperature,
            max_tokens_override=max_tokens_override,
        )
        last_err = ""
        attempts = 0
        max_attempts = max(4, self.max_retries_per_call + len(self._key_pool) + 2)
        while attempts < max_attempts:
            attempts += 1
            key_env, api_key = self._acquire_key()
            t0 = time.monotonic()
            try:
                reply: ChatCompletionReply = post_chat_completion(
                    self.endpoint_url,
                    api_key=api_key,
                    payload=payload,
                    timeout=self.timeout,
                    max_bytes=33_554_432,
                    track1_usage=True,
                )
                dt = round(time.monotonic() - t0, 3)
                p_tok = reply.input_tokens if isinstance(reply.input_tokens, int) else 0
                o_tok = reply.output_tokens if isinstance(reply.output_tokens, int) else 0
                r_tok = reply.reasoning_tokens if isinstance(reply.reasoning_tokens, int) else 0
                rec = V06CallRecord(
                    role=role,
                    mode=mode,
                    model=self.model,
                    key_env=key_env,
                    ok=True,
                    prompt_tokens=p_tok,
                    output_tokens=o_tok,
                    reasoning_tokens=r_tok,
                    total_tokens=p_tok + o_tok,
                    finish_reason=str(reply.finish_reason),
                    latency_s=dt,
                )
                return str(reply.text or ""), rec
            except ProviderHTTPError as exc:
                dt = round(time.monotonic() - t0, 3)
                last_err = f"http_{exc.status_code}"
                if exc.status_code in (401, 402, 403):
                    self._mark_exhausted(key_env)
                    continue
                if exc.status_code in (408, 429, 462, 499) or exc.status_code >= 500:
                    time.sleep(min(25.0, 2.0 * (2 ** min(attempts - 1, 3))))
                    continue
                return "", V06CallRecord(
                    role=role, mode=mode, model=self.model, key_env=key_env, ok=False,
                    prompt_tokens=0, output_tokens=0, reasoning_tokens=0, total_tokens=0,
                    finish_reason="error", latency_s=dt, error=last_err,
                )
            except (ProviderTimeoutError, ProviderOutcomeUnknownError, ProviderProtocolError) as exc:
                last_err = f"{type(exc).__name__}:{str(exc)[:120]}"
                time.sleep(min(20.0, 2.5 * attempts))
                continue

        return "", V06CallRecord(
            role=role, mode=mode, model=self.model, key_env="exhausted_or_failed", ok=False,
            prompt_tokens=0, output_tokens=0, reasoning_tokens=0, total_tokens=0,
            finish_reason="error", latency_s=0.0, error=last_err or "max_attempts_exceeded",
        )
