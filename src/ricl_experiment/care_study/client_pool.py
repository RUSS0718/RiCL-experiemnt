"""Thread-safe TokenRhythm SSE client pool sharded across backup keys JIYUAN_BU1..3 (+ JIYUAN_4 reserve)."""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from time import monotonic
from typing import Any

from ricl_experiment.motivation_v4.client import (
    AllKeysExhaustedError,
    CallRecord,
    read_env_with_hkcu_fallback,
)
from ricl_experiment.runtime.providers.chat_completions import (
    ChatCompletionReply,
    ProviderConfigurationError,
    ProviderHTTPError,
    ProviderOutcomeUnknownError,
    ProviderProtocolError,
    ProviderTimeoutError,
    _build_metadata,
    _decode_response,
    _has_usage,
    _nonempty_string,
    _opener_for_url,
)
from ricl_experiment.runtime.providers.track1 import (
    AIGCPRO_HOST,
    AIGCPRO_MODELS,
    TOKENRHYTHM_HOST,
    TOKENRHYTHM_MODELS,
)

BACKUP_KEY_POOL: tuple[str, ...] = ("JIYUAN_8", "JIYUAN_9")
ALL_JIYUAN_KEYS: tuple[str, ...] = (
    "JIYUAN_1",
    "JIYUAN_2",
    "JIYUAN_3",
    "JIYUAN_4",
)

LIVE_CARE_MODELS: tuple[str, ...] = ("glm-5.3-flash", "deepseek-v4.1-flash-1017")

CARE_MODELS: dict[str, dict[str, Any]] = {
    "glm-5.3-flash": {
        "family": "GLM-5.3",
        "key_order": ALL_JIYUAN_KEYS,
        "timeout": 1800.0,
        "socket_timeout": 120.0,
    },
    "qwen3.8-flash": {
        "family": "Qwen3.8-Flash",
        "host": TOKENRHYTHM_HOST,
        "api_model": "qwen3.8-flash",
        "key_order": ALL_JIYUAN_KEYS,
        "timeout": 1800.0,
        "socket_timeout": 120.0,
    },
    "qwen3.8-27b": {
        "family": "Qwen3.8-27B",
        "key_order": ALL_JIYUAN_KEYS,
        "timeout": 1800.0,
        "socket_timeout": 120.0,
    },
    "mimo-v2.6-flash": {
        "family": "MiMo-v2.6-Flash",
        "host": TOKENRHYTHM_HOST,
        "api_model": "mimo-v2.6-flash",
        "key_order": ALL_JIYUAN_KEYS,
        "timeout": 600.0,
        "socket_timeout": 120.0,
    },
    "deepseek-v4.1-flash": {
        "family": "DeepSeek-v4.1",
        "host": AIGCPRO_HOST,
        "api_model": "deepseek-v4.1-flash",
        "key_order": ("API_KEY_GUO",),
        "timeout": 1800.0,
        "socket_timeout": 120.0,
    },
    "deepseek-v4.1-flash-1017": {
        "family": "DeepSeek-v4.1",
        "host": AIGCPRO_HOST,
        "api_model": "deepseek-v4.1-flash",
        "key_order": ("API_KEY_GUO",),
        "timeout": 1800.0,
        "socket_timeout": 120.0,
    },
}


def _post_tokenrhythm_messages_sse(
    *,
    host: str,
    model_name: str,
    api_key: str,
    messages: list[dict[str, str]],
    max_output_tokens: int,
    reasoning_effort: str,
    temperature: float,
    top_p: float,
    timeout: float,
    socket_timeout_cap: float = 240.0,
    max_bytes: int = 33_554_432,
    max_reasoning_chars: int | None = None,
) -> tuple[ChatCompletionReply, str]:
    """Stream TokenRhythm chat completions with optional client-side reasoning cap."""
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_output_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if model_name == "glm-5.3-flash":
        payload["reasoning_effort"] = "low" if reasoning_effort == "none" else reasoning_effort
    else:
        use_thinking = reasoning_effort != "none"
        payload["thinking"] = {"type": "enabled" if use_thinking else "disabled"}
        if use_thinking:
            payload["reasoning_effort"] = reasoning_effort

    url = f"https://{host}/v1/chat/completions"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
        method="POST",
    )

    started = monotonic()
    sock_timeout = min(timeout, socket_timeout_cap)
    total_bytes = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    request_id = "unknown"
    resp_model = "unknown"
    finish_reason = "unknown"
    usage: dict[str, Any] = {}
    saw_choice = False
    saw_done = False
    reasoning_chars = 0

    try:
        opener = _opener_for_url(request.full_url)
        with opener.open(request, timeout=sock_timeout) as response:
            for raw in response:
                if monotonic() - started > timeout:
                    raise ProviderTimeoutError("provider request timed out; remote outcome may be unknown")
                total_bytes += len(raw)
                if total_bytes > max_bytes:
                    raise ProviderProtocolError("provider response exceeded the configured size limit")
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    saw_done = True
                    break
                chunk = _decode_response(payload_str.encode("utf-8"))
                request_id = _nonempty_string(chunk.get("id")) or request_id
                resp_model = _nonempty_string(chunk.get("model")) or resp_model
                chunk_usage = chunk.get("usage")
                if isinstance(chunk_usage, dict) and _has_usage(chunk_usage):
                    usage = chunk_usage
                choices = chunk.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    saw_choice = True
                    choice = choices[0]
                    finish_reason = _nonempty_string(choice.get("finish_reason")) or finish_reason
                    delta = choice.get("delta")
                    if isinstance(delta, dict):
                        piece = delta.get("content")
                        if isinstance(piece, str) and piece:
                            content_parts.append(piece)
                        r_piece = delta.get("reasoning_content")
                        if isinstance(r_piece, str) and r_piece:
                            reasoning_parts.append(r_piece)
                            reasoning_chars += len(r_piece)
                            if (
                                max_reasoning_chars is not None
                                and max_reasoning_chars > 0
                                and not content_parts
                                and reasoning_chars >= max_reasoning_chars
                            ):
                                finish_reason = "reasoning_capped"
                                break
    except (ProviderHTTPError, ProviderProtocolError, ProviderTimeoutError, ProviderOutcomeUnknownError):
        raise
    except urllib.error.HTTPError as error:
        raise ProviderHTTPError(error.code) from None
    except TimeoutError:
        raise ProviderTimeoutError("provider request timed out; remote outcome may be unknown") from None
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise ProviderTimeoutError("provider request timed out; remote outcome may be unknown") from None
        raise ProviderOutcomeUnknownError("provider transport failed; remote outcome is unknown") from None
    except (http.client.HTTPException, OSError):
        raise ProviderOutcomeUnknownError("provider transport failed; remote outcome is unknown") from None

    text = "".join(content_parts)
    reasoning_text = "".join(reasoning_parts)
    if any(isinstance(v, str) and api_key in v for v in (request_id, resp_model, finish_reason, text, reasoning_text)):
        raise ProviderProtocolError("provider response echoed its credential")

    metadata = _build_metadata(
        request_id=request_id,
        model=resp_model,
        finish_reason=finish_reason,
        usage=usage,
        track1_usage=True,
    )
    if not saw_choice:
        raise ProviderProtocolError("provider response did not contain a chat choice", reply=metadata)
    if not saw_done and finish_reason == "unknown" and not _has_usage(usage):
        raise ProviderOutcomeUnknownError("provider SSE stream terminated before completion")
    if finish_reason == "unknown" and not text.strip() and metadata.output_tokens in (0, "unknown"):
        raise ProviderOutcomeUnknownError("provider SSE stream dropped without finish_reason or usage")

    return replace(metadata, text=text), reasoning_text


class CareSSEClient:
    """Thread-safe TokenRhythm SSE client isolated to backup key pool JIYUAN_BU1..3 (+ JIYUAN_4)."""

    def __init__(
        self,
        *,
        model: str,
        key_names: tuple[str, ...] | None = None,
        timeout: float | None = None,
        socket_timeout_cap: float | None = None,
        max_retries_per_call: int = 1,
        max_reasoning_chars: int | None = None,
    ) -> None:
        if model not in CARE_MODELS and model not in TOKENRHYTHM_MODELS and model not in AIGCPRO_MODELS:
            raise ProviderConfigurationError(f"Unsupported CareSSEClient model: {model}")
        cfg = CARE_MODELS.get(model, {})
        self.model = model
        self.host = str(cfg.get("host", TOKENRHYTHM_HOST))
        self.api_model = str(cfg.get("api_model", model))
        self.timeout = float(timeout if timeout is not None else cfg.get("timeout", 1800.0))
        self.socket_timeout_cap = float(socket_timeout_cap if socket_timeout_cap is not None else cfg.get("socket_timeout", 120.0))
        self.max_retries_per_call = max_retries_per_call
        self.max_reasoning_chars: int | None = (
            int(max_reasoning_chars) if max_reasoning_chars is not None and int(max_reasoning_chars) > 0 else None
        )
        keys = key_names or tuple(cfg.get("key_order", BACKUP_KEY_POOL))
        self._lock = threading.Lock()
        self._key_pool: list[tuple[str, str]] = []
        for env_name in keys:
            val = str(read_env_with_hkcu_fallback(env_name) or "").strip()
            if val:
                self._key_pool.append((env_name, val))
        if not self._key_pool:
            raise ProviderConfigurationError(f"No non-empty API keys found in {list(keys)}")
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
            for idx, (name, _) in enumerate(self._key_pool):
                if name not in self._exhausted:
                    self._active_idx = idx
                    break

    @property
    def exhausted_keys(self) -> list[str]:
        with self._lock:
            return sorted(self._exhausted)

    def complete_messages(
        self,
        messages: list[dict[str, str]],
        *,
        role: str,
        max_output_tokens: int = 32768,
        reasoning_effort: str = "high",
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_reasoning_chars: int | None = None,
    ) -> tuple[str, str, CallRecord]:
        """Execute chat completion with rotation across JIYUAN_BU1..3 and return (text, reasoning, CallRecord)."""
        last_err = ""
        rate_limit_hits = 0
        attempts = 0
        max_attempts = max(8, self.max_retries_per_call + len(self._key_pool) + 6)
        cap = max_reasoning_chars if max_reasoning_chars is not None else self.max_reasoning_chars
        sse_kwargs: dict[str, Any] = {"max_reasoning_chars": int(cap)} if cap is not None and int(cap) > 0 else {}
        while attempts < max_attempts:
            attempts += 1
            key_env, api_key = self._acquire_key()
            t0 = time.monotonic()
            try:
                reply, reasoning_text = _post_tokenrhythm_messages_sse(
                    host=self.host,
                    model_name=self.api_model,
                    api_key=api_key,
                    messages=messages,
                    max_output_tokens=max_output_tokens,
                    reasoning_effort=reasoning_effort,
                    temperature=temperature,
                    top_p=top_p,
                    timeout=self.timeout,
                    socket_timeout_cap=self.socket_timeout_cap,
                    **sse_kwargs,
                )
                dt = round(time.monotonic() - t0, 3)
                p_tok = reply.input_tokens if isinstance(reply.input_tokens, int) else 0
                o_tok = reply.output_tokens if isinstance(reply.output_tokens, int) else 0
                r_tok = reply.reasoning_tokens if isinstance(reply.reasoning_tokens, int) else 0
                anomaly = (
                    reply.input_tokens == "unknown"
                    or reply.output_tokens == "unknown"
                    or (r_tok > 0 and o_tok < r_tok)
                )
                rec = CallRecord(
                    role=role,
                    model=self.model,
                    key_env=key_env,
                    ok=True,
                    prompt_tokens=p_tok,
                    output_tokens=o_tok,
                    reasoning_tokens=r_tok,
                    total_tokens=p_tok + o_tok,
                    finish_reason=str(reply.finish_reason),
                    latency_s=dt,
                    token_accounting_anomaly=anomaly,
                )
                return reply.text, reasoning_text, rec
            except ProviderHTTPError as exc:
                dt = round(time.monotonic() - t0, 3)
                last_err = f"http_{exc.status_code}"
                if exc.status_code in (401, 402, 403):
                    self._mark_exhausted(key_env)
                    rate_limit_hits = 0
                    continue
                if exc.status_code in (429, 462):
                    rate_limit_hits += 1
                    with self._lock:
                        if len(self._key_pool) > 1:
                            self._active_idx = (self._active_idx + 1) % len(self._key_pool)
                    time.sleep(min(25.0, 2.5 * (2 ** min(rate_limit_hits - 1, 3))))
                    continue
                if exc.status_code >= 500:
                    time.sleep(min(25.0, 3.0 * attempts))
                    continue
                return "", "", CallRecord(
                    role=role,
                    model=self.model,
                    key_env=key_env,
                    ok=False,
                    prompt_tokens=0,
                    output_tokens=0,
                    reasoning_tokens=0,
                    total_tokens=0,
                    finish_reason="error",
                    latency_s=dt,
                    error=last_err,
                )
            except (ProviderTimeoutError, ProviderOutcomeUnknownError, ProviderProtocolError) as exc:
                dt = round(time.monotonic() - t0, 3)
                last_err = f"{type(exc).__name__}:{exc}"
                time.sleep(min(20.0, 2.5 * attempts))
                continue

        return "", "", CallRecord(
            role=role,
            model=self.model,
            key_env="exhausted_or_failed",
            ok=False,
            prompt_tokens=0,
            output_tokens=0,
            reasoning_tokens=0,
            total_tokens=0,
            finish_reason="error",
            latency_s=0.0,
            error=last_err or "max_attempts_exceeded",
        )
