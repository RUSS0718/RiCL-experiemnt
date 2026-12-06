"""Thread-safe OpenAI-compatible HTTP client with key-pool rotation, budget caps, and JSONL ledger."""

from __future__ import annotations

import http.client
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import urlsplit

TOKENRHYTHM_BASE_URL = "https://tokenrhythm.studio/v1"
AIGCPRO_BASE_URL = "https://eo.aigcpro.org/v1"
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"

DEFAULT_TOKENRHYTHM_KEYS: tuple[str, ...] = (
    "JIYUAN_1",
    "JIYUAN_2",
    "JIYUAN_3",
    "JIYUAN_4",
    "JIYUAN_5",
    "JIYUAN_6",
    "JIYUAN_7",
    "JIYUAN_8",
    "JIYUAN_9",
    "JIYUAN_BU1",
    "JIYUAN_BU2",
    "JIYUAN_BU3",
)

DEFAULT_SILICONFLOW_KEYS: tuple[str, ...] = (
    "API_KEY_tmx",
    "API_KEY_LWJ",
    "API_KEY_LBR",
    "API_KEY_ZJY",
    "API_KEY",
)

# Conservative USD equivalents per 1M tokens for local budget guardrails.
MODEL_RATES_USD_PER_1M: dict[str, tuple[Decimal, Decimal]] = {
    "glm-5.3-flash": (Decimal("0.12"), Decimal("0.42")),
    "qwen3.8-flash": (Decimal("0.12"), Decimal("0.40")),
    "qwen3.8-27b": (Decimal("0.45"), Decimal("1.75")),
    "mimo-v2.6-flash": (Decimal("0.15"), Decimal("0.30")),
    "mimo-v2.6-pro": (Decimal("0.45"), Decimal("0.90")),
    "minimax-m3.1-flash": (Decimal("0.15"), Decimal("0.60")),
    "deepseek-v4.1-flash": (Decimal("0.30"), Decimal("1.20")),
    "deepseek-v4.1flash": (Decimal("0.30"), Decimal("1.20")),
    "Qwen/Qwen3-8B": (Decimal("0.00"), Decimal("0.00")),
    "Qwen/Qwen3-14B": (Decimal("0.07"), Decimal("0.28")),
}

_RETRYABLE_HTTP_CODES = frozenset({408, 429, 462, 499, 500, 502, 503, 504})
_EXHAUSTED_HTTP_CODES = frozenset({401, 402, 403})
_SHARED_EXHAUSTED_LOCK = threading.Lock()
_SHARED_EXHAUSTED_KEYS: dict[str, set[str]] = {}


class ProviderConfigurationError(ValueError):
    """Raised when endpoint, model, or credentials are missing or invalid."""


class ProviderHTTPError(RuntimeError):
    """HTTP failure with status code only (never exposes keys or raw headers)."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"provider returned HTTP status {status_code}")


class ProviderTimeoutError(TimeoutError):
    """Raised when provider call exceeds timeout."""


class ProviderTransportError(ConnectionError):
    """Raised when HTTP/SSE stream fails mid-flight."""


class BudgetExceededError(RuntimeError):
    """Raised when max_requests or max_cost_usd hard guardrail is reached."""


class AllKeysExhaustedError(RuntimeError):
    """Raised when all candidate API keys are exhausted or unset."""


@dataclass(frozen=True)
class ChatReply:
    """Normalized response from a single LLM request."""

    text: str
    reasoning_text: str = ""
    model: str = "unknown"
    host: str = "unknown"
    key_env: str = "unknown"
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = "unknown"
    latency_s: float = 0.0
    estimated_cost_usd: float = 0.0
    request_id: str = "unknown"
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class LedgerEntry:
    """One serialized JSONL audit record for every API call."""

    call_id: int
    stage: str
    arm: str
    engine: str
    task_id: str
    role: str
    model: str
    key_env: str
    ok: bool
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    latency_s: float
    finish_reason: str
    error: str = ""
    base_url: str = ""
    temperature: float | None = None
    reasoning_effort: str = ""


def read_env_with_windows_fallback(name: str) -> str:
    """Read an environment variable from process env, then Windows HKCU/HKLM registry."""
    val = os.environ.get(name, "").strip()
    if val:
        return val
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
    return ""


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> Decimal:
    """Conservative USD estimate for local budget guardrails."""
    in_rate, out_rate = MODEL_RATES_USD_PER_1M.get(model, (Decimal("0.30"), Decimal("1.20")))
    return (Decimal(input_tokens) * in_rate + Decimal(output_tokens) * out_rate) / Decimal(1_000_000)


class BudgetGuard:
    """Thread-safe cumulative request, token, and USD cost tracker with fail-closed caps."""

    def __init__(
        self,
        *,
        max_requests: int = 6000,
        max_cost_usd: float = 10.0,
        ledger_path: Path | None = None,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if max_cost_usd <= 0:
            raise ValueError("max_cost_usd must be > 0")
        self.max_requests = max_requests
        self.max_cost_usd = Decimal(str(max_cost_usd))
        self.ledger_path = ledger_path
        self._lock = threading.Lock()
        self.requests_used = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.total_tokens = 0
        self.cost_usd = Decimal(0)

    def reserve_call(self) -> int:
        """Fail closed before sending if request or USD budget is exhausted."""
        with self._lock:
            if self.requests_used >= self.max_requests:
                raise BudgetExceededError(
                    f"Request cap reached: {self.requests_used}/{self.max_requests}"
                )
            if self.cost_usd >= self.max_cost_usd:
                raise BudgetExceededError(
                    f"USD cost cap reached: ${self.cost_usd:.4f} >= ${self.max_cost_usd:.4f}"
                )
            self.requests_used += 1
            return self.requests_used

    def record_entry(self, entry: LedgerEntry) -> None:
        """Record completed/failed call usage and append to JSONL ledger."""
        with self._lock:
            self.input_tokens += entry.input_tokens
            self.output_tokens += entry.output_tokens
            self.reasoning_tokens += entry.reasoning_tokens
            self.total_tokens += entry.total_tokens
            self.cost_usd += Decimal(str(entry.estimated_cost_usd))
            if self.ledger_path is not None:
                self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with self.ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "requests_used": self.requests_used,
                "max_requests": self.max_requests,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "total_tokens": self.total_tokens,
                "estimated_cost_usd": round(float(self.cost_usd), 6),
                "max_cost_usd": float(self.max_cost_usd),
            }


def _windows_ie_proxies() -> dict[str, str]:
    if sys.platform != "win32" or os.environ.get("HTTPS_PROXY"):
        return {}
    try:
        import ctypes
        from ctypes import wintypes

        class ProxyConfig(ctypes.Structure):
            _fields_ = [
                ("auto_detect", wintypes.BOOL),
                ("auto_config_url", wintypes.LPWSTR),
                ("proxy", wintypes.LPWSTR),
                ("proxy_bypass", wintypes.LPWSTR),
            ]

        cfg = ProxyConfig()
        if not ctypes.windll.winhttp.WinHttpGetIEProxyConfigForCurrentUser(ctypes.byref(cfg)):
            return {}
        if not cfg.proxy:
            return {}
        proxy_url = cfg.proxy if "://" in cfg.proxy else f"http://{cfg.proxy}"
        bypass = os.environ.get("no_proxy") or cfg.proxy_bypass or ""
        return {"http": proxy_url, "https": proxy_url, "no": bypass}
    except (AttributeError, OSError, TypeError, ValueError):
        return {}


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        del req, fp, msg, headers, newurl
        raise ProviderHTTPError(code)


def _opener_for_url(url: str) -> urllib.request.OpenerDirector:
    host = (urlsplit(url).hostname or "").lower()
    if host in {"127.0.0.1", "localhost"}:
        return urllib.request.build_opener(_RejectRedirects, urllib.request.ProxyHandler({}))
    proxies = urllib.request.getproxies()
    if not any(k in proxies for k in ("http", "https")):
        proxies = _windows_ie_proxies()
    return urllib.request.build_opener(_RejectRedirects, urllib.request.ProxyHandler(proxies))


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
    max_tokens: int = 4096,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
    disable_thinking: bool = False,
    json_mode: bool = False,
) -> dict[str, Any]:
    """Construct provider-specific OpenAI chat completion payload."""
    host = (urlsplit(base_url).hostname or "").lower()
    eff = "low" if disable_thinking else reasoning_effort
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    if host == "tokenrhythm.studio":
        if model == "glm-5.3-flash":
            payload["reasoning_effort"] = eff if eff in ("low", "high", "max") else "low"
        else:
            use_thinking = (not disable_thinking) and eff != "none"
            payload["thinking"] = {"type": "enabled" if use_thinking else "disabled"}
            if use_thinking:
                payload["reasoning_effort"] = eff
    elif host == "eo.aigcpro.org":
        use_thinking = (not disable_thinking) and eff != "none"
        if model == "glm-5.3-flash":
            payload["thinking"] = {"type": "enabled" if use_thinking else "disabled"}
            payload["reasoning_effort"] = eff if use_thinking else "none"
        else:
            payload["thinking"] = {"type": "enabled" if use_thinking else "disabled"}
            payload["reasoning_effort"] = eff if use_thinking else "none"
    elif host == "api.siliconflow.cn":
        use_thinking = (not disable_thinking) and eff != "none"
        payload["enable_thinking"] = use_thinking
        if use_thinking:
            payload["thinking_budget"] = 1024 if eff == "low" else 2048
    elif host in {"127.0.0.1", "localhost"}:
        payload.pop("stream", None)
        payload.pop("stream_options", None)
        if model.startswith("Qwen/Qwen3"):
            payload["chat_template_kwargs"] = {
                "enable_thinking": (not disable_thinking) and eff != "none"
            }
    else:
        payload.pop("stream", None)
        payload.pop("stream_options", None)
    return payload


def _parse_int(val: Any) -> int:
    return val if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else 0


def _post_chat(
    endpoint_url: str,
    *,
    api_key: str,
    payload: dict[str, Any],
    timeout: float,
    max_bytes: int = 33_554_432,
) -> ChatReply:
    req = urllib.request.Request(
        endpoint_url,
        data=json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0",
        },
        method="POST",
    )
    host = (urlsplit(endpoint_url).hostname or "").lower()
    opener = _opener_for_url(endpoint_url)
    t0 = monotonic()

    if payload.get("stream") is not True:
        try:
            with opener.open(req, timeout=timeout) as resp:
                raw = resp.read(max_bytes + 1)
        except urllib.error.HTTPError as err:
            raise ProviderHTTPError(err.code) from None
        except TimeoutError:
            raise ProviderTimeoutError("provider request timed out") from None
        except (urllib.error.URLError, http.client.HTTPException, OSError):
            raise ProviderTransportError("provider transport failed") from None

        if len(raw) > max_bytes:
            raise ProviderTransportError("response exceeded max_bytes")
        data = json.loads(raw.decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            raise ProviderTransportError("response missing choices")
        choice0 = choices[0]
        msg = choice0.get("message") or {}
        text = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or "")
        if api_key and (api_key in text or api_key in reasoning):
            raise ProviderTransportError("response echoed credential")
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        in_tok = _parse_int(usage.get("prompt_tokens"))
        out_tok = _parse_int(usage.get("completion_tokens"))
        rsn_tok = _parse_int(details.get("reasoning_tokens")) if isinstance(details, dict) else 0
        model_name = str(data.get("model") or payload.get("model") or "unknown")
        return ChatReply(
            text=text,
            reasoning_text=reasoning,
            model=model_name,
            host=host,
            input_tokens=in_tok,
            output_tokens=out_tok,
            reasoning_tokens=rsn_tok,
            total_tokens=in_tok + out_tok,
            finish_reason=str(choice0.get("finish_reason") or "unknown"),
            latency_s=round(monotonic() - t0, 3),
            estimated_cost_usd=float(estimate_cost_usd(model_name, in_tok, out_tok)),
            request_id=str(data.get("id") or "unknown"),
        )

    # Streaming SSE
    sock_timeout = min(timeout, 150.0)
    total_bytes = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    request_id = "unknown"
    resp_model = str(payload.get("model") or "unknown")
    finish_reason = "unknown"
    usage: dict[str, Any] = {}
    saw_choice = False
    saw_done = False

    try:
        with opener.open(req, timeout=sock_timeout) as resp:
            for raw_line in resp:
                if monotonic() - t0 > timeout:
                    raise ProviderTimeoutError("provider stream timed out")
                total_bytes += len(raw_line)
                if total_bytes > max_bytes:
                    raise ProviderTransportError("stream exceeded max_bytes")
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                chunk_str = line[5:].strip()
                if chunk_str == "[DONE]":
                    saw_done = True
                    break
                try:
                    chunk = json.loads(chunk_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if isinstance(chunk.get("id"), str) and chunk["id"]:
                    request_id = chunk["id"]
                if isinstance(chunk.get("model"), str) and chunk["model"]:
                    resp_model = chunk["model"]
                if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                    usage = chunk["usage"]
                choices = chunk.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    saw_choice = True
                    ch = choices[0]
                    if isinstance(ch.get("finish_reason"), str) and ch["finish_reason"]:
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta")
                    if isinstance(delta, dict):
                        c_piece = delta.get("content")
                        if isinstance(c_piece, str) and c_piece:
                            content_parts.append(c_piece)
                        r_piece = delta.get("reasoning_content")
                        if isinstance(r_piece, str) and r_piece:
                            reasoning_parts.append(r_piece)
    except (ProviderHTTPError, ProviderTimeoutError, ProviderTransportError):
        raise
    except urllib.error.HTTPError as err:
        raise ProviderHTTPError(err.code) from None
    except TimeoutError:
        raise ProviderTimeoutError("provider request timed out") from None
    except urllib.error.URLError as err:
        if isinstance(err.reason, TimeoutError):
            raise ProviderTimeoutError("provider request timed out") from None
        raise ProviderTransportError("provider transport failed") from None
    except (http.client.HTTPException, OSError):
        raise ProviderTransportError("provider transport failed") from None

    text = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    if api_key and (api_key in text or api_key in reasoning):
        raise ProviderTransportError("provider echoed credential")
    if not saw_choice:
        raise ProviderTransportError("stream contained no choices")
    in_tok = _parse_int(usage.get("prompt_tokens"))
    out_tok = _parse_int(usage.get("completion_tokens"))
    details = usage.get("completion_tokens_details") or {}
    rsn_tok = _parse_int(details.get("reasoning_tokens")) if isinstance(details, dict) else 0
    if not saw_done and finish_reason == "unknown" and out_tok == 0:
        raise ProviderTransportError("SSE stream terminated prematurely")
    warnings: tuple[str, ...] = ()
    if out_tok > 0 and out_tok < rsn_tok <= out_tok + 4:
        warnings = ("usage_subtotal_minor_drift",)

    return ChatReply(
        text=text,
        reasoning_text=reasoning,
        model=resp_model,
        host=host,
        input_tokens=in_tok,
        output_tokens=out_tok,
        reasoning_tokens=rsn_tok,
        total_tokens=in_tok + out_tok,
        finish_reason=finish_reason,
        latency_s=round(monotonic() - t0, 3),
        estimated_cost_usd=float(estimate_cost_usd(resp_model, in_tok, out_tok)),
        request_id=request_id,
        warnings=warnings,
    )


class LLMClient:
    """Thread-safe OpenAI-compatible client with key pool rotation and hard budget guardrails."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = TOKENRHYTHM_BASE_URL,
        key_envs: tuple[str, ...] | None = None,
        explicit_api_key: str | None = None,
        budget: BudgetGuard | None = None,
        timeout: float = 180.0,
        max_retries: int = 8,
        default_reasoning_effort: str = "low",
        default_disable_thinking: bool = False,
    ) -> None:
        self.model = model
        self.base_url = base_url.strip().rstrip("/")
        self.endpoint_url = _endpoints_url(self.base_url)
        self.host = (urlsplit(self.endpoint_url).hostname or "").lower()
        self.budget = budget if budget is not None else BudgetGuard()
        self.timeout = timeout
        self.max_retries = max_retries
        self.default_reasoning_effort = default_reasoning_effort
        self.default_disable_thinking = default_disable_thinking
        self._lock = threading.Lock()
        self._exhausted_cache_path = (
            budget.ledger_path.parent / "exhausted_keys.json"
            if budget is not None and budget.ledger_path is not None
            else None
        )
        with _SHARED_EXHAUSTED_LOCK:
            persisted: set[str] = set()
            if self._exhausted_cache_path and self._exhausted_cache_path.is_file():
                try:
                    raw = json.loads(self._exhausted_cache_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        persisted = set(raw.get(self.host, []))
                except (OSError, ValueError):
                    persisted = set()
            self._exhausted: set[str] = _SHARED_EXHAUSTED_KEYS.setdefault(self.host, set()) | persisted
            _SHARED_EXHAUSTED_KEYS[self.host].update(self._exhausted)
        self._active_idx = 0

        if explicit_api_key:
            self._key_pool: list[tuple[str, str]] = [("EXPLICIT_KEY", explicit_api_key.strip())]
        else:
            if key_envs is not None:
                candidates = key_envs
            elif self.host == "tokenrhythm.studio":
                candidates = DEFAULT_TOKENRHYTHM_KEYS
            elif self.host == "eo.aigcpro.org":
                candidates = ("API_KEY_GUO", "API_KEY")
            elif self.host == "api.siliconflow.cn":
                candidates = DEFAULT_SILICONFLOW_KEYS
            elif self.host in {"127.0.0.1", "localhost"}:
                candidates = ("LOCAL_VLLM",)
            else:
                candidates = ("API_KEY",)

            pool: list[tuple[str, str]] = []
            for env_name in candidates:
                if env_name == "LOCAL_VLLM":
                    pool.append(("LOCAL_VLLM", "local-vllm"))
                    continue
                val = read_env_with_windows_fallback(env_name)
                if val:
                    pool.append((env_name, val))
            if not pool:
                raise ProviderConfigurationError(
                    f"Missing API credentials for host={self.host}; checked {list(candidates)}"
                )
            self._key_pool = pool

    def _acquire_key(self) -> tuple[str, str]:
        with self._lock, _SHARED_EXHAUSTED_LOCK:
            shared_ex = _SHARED_EXHAUSTED_KEYS.get(self.host, set())
            n = len(self._key_pool)
            for offset in range(n):
                idx = (self._active_idx + offset) % n
                env_name, val = self._key_pool[idx]
                if env_name not in self._exhausted and env_name not in shared_ex:
                    self._active_idx = (idx + 1) % n
                    return env_name, val
            raise AllKeysExhaustedError(
                f"All keys exhausted for {self.host}: {[k for k, _ in self._key_pool]}"
            )

    def _mark_exhausted(self, env_name: str) -> None:
        with self._lock, _SHARED_EXHAUSTED_LOCK:
            self._exhausted.add(env_name)
            _SHARED_EXHAUSTED_KEYS.setdefault(self.host, set()).add(env_name)
            if self._exhausted_cache_path is not None:
                try:
                    cur: dict[str, list[str]] = {}
                    if self._exhausted_cache_path.is_file():
                        cur = json.loads(self._exhausted_cache_path.read_text(encoding="utf-8"))
                    cur[self.host] = sorted(_SHARED_EXHAUSTED_KEYS[self.host])
                    self._exhausted_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    self._exhausted_cache_path.write_text(json.dumps(cur, indent=2), encoding="utf-8")
                except (OSError, ValueError):
                    pass

    def complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        disable_thinking: bool | None = None,
        json_mode: bool = False,
        stage: str = "unknown",
        arm: str = "unknown",
        engine: str = "unknown",
        task_id: str = "unknown",
        role: str = "solver",
    ) -> ChatReply:
        """Execute a bounded completion call, rotating exhausted keys and recording ledger."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        eff = self.default_reasoning_effort if reasoning_effort is None else reasoning_effort
        no_think = self.default_disable_thinking if disable_thinking is None else disable_thinking
        payload = build_chat_payload(
            model=self.model,
            base_url=self.base_url,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=eff,
            disable_thinking=no_think,
            json_mode=json_mode,
        )

        last_error = ""
        transient_tries = 0
        key_switches = 0
        max_key_switches = len(self._key_pool) + 2

        while True:
            call_id = self.budget.reserve_call()
            key_env, api_key = self._acquire_key()
            t0 = monotonic()
            try:
                reply = _post_chat(
                    self.endpoint_url,
                    api_key=api_key,
                    payload=payload,
                    timeout=self.timeout,
                )
                reply_with_key = ChatReply(
                    text=reply.text,
                    reasoning_text=reply.reasoning_text,
                    model=reply.model,
                    host=reply.host,
                    key_env=key_env,
                    input_tokens=reply.input_tokens,
                    output_tokens=reply.output_tokens,
                    reasoning_tokens=reply.reasoning_tokens,
                    total_tokens=reply.total_tokens,
                    finish_reason=reply.finish_reason,
                    latency_s=reply.latency_s,
                    estimated_cost_usd=reply.estimated_cost_usd,
                    request_id=reply.request_id,
                    warnings=reply.warnings,
                )
                self.budget.record_entry(
                    LedgerEntry(
                        call_id=call_id,
                        stage=stage,
                        arm=arm,
                        engine=engine,
                        task_id=task_id,
                        role=role,
                        model=self.model,
                        key_env=key_env,
                        ok=True,
                        input_tokens=reply_with_key.input_tokens,
                        output_tokens=reply_with_key.output_tokens,
                        reasoning_tokens=reply_with_key.reasoning_tokens,
                        total_tokens=reply_with_key.total_tokens,
                        estimated_cost_usd=reply_with_key.estimated_cost_usd,
                        latency_s=reply_with_key.latency_s,
                        finish_reason=reply_with_key.finish_reason,
                        base_url=self.base_url,
                        temperature=temperature,
                        reasoning_effort=eff,
                    )
                )
                return reply_with_key
            except ProviderHTTPError as err:
                dt = round(monotonic() - t0, 3)
                last_error = f"http_{err.status_code}"
                self.budget.record_entry(
                    LedgerEntry(
                        call_id=call_id,
                        stage=stage,
                        arm=arm,
                        engine=engine,
                        task_id=task_id,
                        role=role,
                        model=self.model,
                        key_env=key_env,
                        ok=False,
                        input_tokens=0,
                        output_tokens=0,
                        reasoning_tokens=0,
                        total_tokens=0,
                        estimated_cost_usd=0.0,
                        latency_s=dt,
                        finish_reason="error",
                        error=last_error,
                        base_url=self.base_url,
                        temperature=temperature,
                        reasoning_effort=eff,
                    )
                )
                if err.status_code in _EXHAUSTED_HTTP_CODES:
                    self._mark_exhausted(key_env)
                    key_switches += 1
                    if key_switches <= max_key_switches:
                        continue
                    raise AllKeysExhaustedError(f"All keys exhausted: {last_error}") from None
                if err.status_code == 400 and "response_format" in payload:
                    payload = {k: v for k, v in payload.items() if k != "response_format"}
                    transient_tries += 1
                    if transient_tries <= self.max_retries:
                        continue
                if err.status_code in _RETRYABLE_HTTP_CODES and transient_tries < self.max_retries:
                    transient_tries += 1
                    sleep_s = min(35.0, 2.0 * (1.6**transient_tries)) + random.uniform(0.3, 2.0)
                    time.sleep(sleep_s)
                    continue
                raise
            except (ProviderTimeoutError, ProviderTransportError) as err:
                dt = round(monotonic() - t0, 3)
                last_error = f"{type(err).__name__}:{str(err)[:120]}"
                self.budget.record_entry(
                    LedgerEntry(
                        call_id=call_id,
                        stage=stage,
                        arm=arm,
                        engine=engine,
                        task_id=task_id,
                        role=role,
                        model=self.model,
                        key_env=key_env,
                        ok=False,
                        input_tokens=0,
                        output_tokens=0,
                        reasoning_tokens=0,
                        total_tokens=0,
                        estimated_cost_usd=0.0,
                        latency_s=dt,
                        finish_reason="error",
                        error=last_error,
                        base_url=self.base_url,
                        temperature=temperature,
                        reasoning_effort=eff,
                    )
                )
                if transient_tries < self.max_retries:
                    transient_tries += 1
                    time.sleep(min(15.0, 1.5 * transient_tries))
                    continue
                raise
