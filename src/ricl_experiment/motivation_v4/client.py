"""Thread-safe TokenRhythm client for glm-5.3-flash with reasoning_content capture and JIYUAN_2..4 rotation."""

from __future__ import annotations

import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from time import monotonic
from typing import Any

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
    TOKENRHYTHM_HOST,
    TOKENRHYTHM_MODELS,
    Track1Provider,
)

DEFAULT_MODEL = "glm-5.3-flash"
DEFAULT_KEY_ORDER = ("JIYUAN_2", "JIYUAN_3", "JIYUAN_4")


def read_env_with_hkcu_fallback(name: str) -> str:
    """Read fresh Windows registry env var (HKCU then HKLM), falling back to os.environ."""
    if sys.platform == "win32":
        try:
            import winreg

            for root, subkey in (
                (winreg.HKEY_CURRENT_USER, "Environment"),
                (
                    winreg.HKEY_LOCAL_MACHINE,
                    r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
                ),
            ):
                try:
                    with winreg.OpenKey(root, subkey) as reg_key:
                        raw, _ = winreg.QueryValueEx(reg_key, name)
                        if isinstance(raw, str) and raw.strip():
                            return raw.strip()
                except OSError:
                    continue
        except OSError:
            pass
    return os.environ.get(name, "").strip()


def _post_tokenrhythm_sse(
    *,
    host: str,
    model_name: str,
    api_key: str,
    prompt: str,
    max_output_tokens: int,
    reasoning_effort: str,
    json_mode: bool,
    disable_thinking: bool,
    reasoning_effort_override: str | None,
    timeout: float,
    max_bytes: int = 33_554_432,
) -> tuple[ChatCompletionReply, str]:
    """Stream TokenRhythm chat completion capturing BOTH content and reasoning_content."""
    eff = reasoning_effort if reasoning_effort_override is None else reasoning_effort_override
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_output_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if model_name == "glm-5.3-flash":
        if disable_thinking or (json_mode and reasoning_effort_override is None) or eff == "none":
            payload["reasoning_effort"] = "low"
        elif eff in ("low", "high", "max"):
            payload["reasoning_effort"] = eff
        else:
            payload["reasoning_effort"] = reasoning_effort
    else:
        use_thinking = not (disable_thinking or eff == "none" or (json_mode and reasoning_effort_override is None))
        payload["thinking"] = {"type": "enabled" if use_thinking else "disabled"}
        if use_thinking:
            payload["reasoning_effort"] = eff
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    url = f"https://{host}/v1/chat/completions"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )

    started = monotonic()
    socket_timeout = min(timeout, 150.0)
    total_bytes = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    request_id = "unknown"
    resp_model = "unknown"
    finish_reason = "unknown"
    usage: dict[str, Any] = {}
    saw_choice = False
    saw_done = False

    try:
        opener = _opener_for_url(request.full_url)
        with opener.open(request, timeout=socket_timeout) as response:
            for raw in response:
                if monotonic() - started > timeout:
                    raise ProviderTimeoutError(
                        "provider request timed out; remote outcome may be unknown"
                    )
                total_bytes += len(raw)
                if total_bytes > max_bytes:
                    raise ProviderProtocolError(
                        "provider response exceeded the configured size limit"
                    )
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
    if (
        finish_reason == "unknown"
        and not text.strip()
        and not reasoning_text.strip()
        and metadata.output_tokens in (0, "unknown")
    ):
        raise ProviderOutcomeUnknownError("provider SSE stream returned empty response with unknown finish_reason")

    from dataclasses import replace

    return replace(metadata, text=text), reasoning_text


@dataclass(frozen=True)
class CallRecord:
    """Per-request accounting record with full token breakdown (no secret values)."""

    role: str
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
    token_accounting_anomaly: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AllKeysExhaustedError(RuntimeError):
    """Raised when all keys in the allowed JIYUAN pool are exhausted or invalid."""


class JiyuanGLMClient:
    """Stateless-request client rotating solely across JIYUAN_2, JIYUAN_3, JIYUAN_4."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        key_names: tuple[str, ...] = DEFAULT_KEY_ORDER,
        timeout: float = 1800.0,
        max_retries_per_call: int = 3,
        key_lookup: Any = None,
        provider_factory: Any = None,
    ) -> None:
        if model not in TOKENRHYTHM_MODELS:
            raise ProviderConfigurationError(f"Unsupported TokenRhythm model: {model}")
        self.model = model
        self.input_rate, self.output_rate, self.supports_thinking = TOKENRHYTHM_MODELS[model]
        self.timeout = timeout
        self.max_retries_per_call = max_retries_per_call
        self._lookup = key_lookup or read_env_with_hkcu_fallback
        self._custom_provider_factory = provider_factory
        self._provider_factory = provider_factory or self._default_provider_factory
        self._lock = threading.Lock()
        self._key_pool: list[tuple[str, str]] = []
        for env_name in key_names:
            val = str(self._lookup(env_name) or "").strip()
            if val:
                self._key_pool.append((env_name, val))
        if not self._key_pool:
            raise ProviderConfigurationError(
                f"No non-empty API keys found in {list(key_names)}"
            )
        self._exhausted: set[str] = set()
        self._active_idx = 0

    def _default_provider_factory(
        self, api_key: str, max_output_tokens: int, reasoning_effort: str
    ) -> Track1Provider:
        return Track1Provider(
            api_key=api_key,
            max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
            timeout=self.timeout,
            name=self.model,
            host=TOKENRHYTHM_HOST,
            input_rate=self.input_rate,
            output_rate=self.output_rate,
            supports_thinking=self.supports_thinking,
        )

    def _acquire_key(self) -> tuple[str, str]:
        with self._lock:
            n = len(self._key_pool)
            for offset in range(n):
                idx = (self._active_idx + offset) % n
                env_name, val = self._key_pool[idx]
                if env_name not in self._exhausted:
                    self._active_idx = idx
                    return env_name, val
            raise AllKeysExhaustedError(
                f"All configured keys exhausted: {[k for k, _ in self._key_pool]}"
            )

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

    def complete_with_reasoning(
        self,
        prompt: str,
        *,
        role: str,
        max_output_tokens: int = 16384,
        reasoning_effort: str = "low",
        json_mode: bool = False,
        disable_thinking: bool = False,
        reasoning_effort_override: str | None = None,
    ) -> tuple[str, str, CallRecord]:
        """Execute one chat completion returning (content_text, reasoning_text, CallRecord)."""
        last_err = ""
        rate_limit_hits_on_key = 0
        attempts = 0
        max_total_attempts = self.max_retries_per_call + len(self._key_pool) * 2
        while attempts < max_total_attempts:
            attempts += 1
            key_env, api_key = self._acquire_key()
            t0 = time.monotonic()
            try:
                if self._custom_provider_factory is not None:
                    provider = self._custom_provider_factory(api_key, max_output_tokens, reasoning_effort)
                    reply: ChatCompletionReply = provider.complete(
                        prompt,
                        json_mode=json_mode,
                        max_output_tokens=max_output_tokens,
                        disable_thinking=disable_thinking,
                        reasoning_effort_override=reasoning_effort_override,
                    )
                    reasoning_text = ""
                else:
                    reply, reasoning_text = _post_tokenrhythm_sse(
                        host=TOKENRHYTHM_HOST,
                        model_name=self.model,
                        api_key=api_key,
                        prompt=prompt,
                        max_output_tokens=max_output_tokens,
                        reasoning_effort=reasoning_effort,
                        json_mode=json_mode,
                        disable_thinking=disable_thinking,
                        reasoning_effort_override=reasoning_effort_override,
                        timeout=self.timeout,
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
                    rate_limit_hits_on_key = 0
                    continue
                if exc.status_code == 429:
                    rate_limit_hits_on_key += 1
                    if rate_limit_hits_on_key >= 2:
                        self._mark_exhausted(key_env)
                        rate_limit_hits_on_key = 0
                        continue
                    time.sleep(min(8.0, 2.0 * attempts))
                    continue
                if exc.status_code >= 500:
                    time.sleep(min(8.0, 1.5 * attempts))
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
                time.sleep(min(8.0, 1.5 * attempts))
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

    def complete(
        self,
        prompt: str,
        *,
        role: str,
        max_output_tokens: int = 16384,
        reasoning_effort: str = "low",
        json_mode: bool = False,
        disable_thinking: bool = False,
        reasoning_effort_override: str | None = None,
    ) -> tuple[str, CallRecord]:
        """Execute one chat completion returning (content_text, CallRecord)."""
        text, _, rec = self.complete_with_reasoning(
            prompt,
            role=role,
            max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
            json_mode=json_mode,
            disable_thinking=disable_thinking,
            reasoning_effort_override=reasoning_effort_override,
        )
        return text, rec
