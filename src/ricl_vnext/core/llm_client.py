"""Thread-safe bounded LLM client for TokenRhythm & AigcPro with zero CoT leakage."""

from __future__ import annotations

import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from .ledger import BudgetExceededError, BudgetLedger, LedgerEntry

TOKENRHYTHM_HOST = "tokenrhythm.studio"
AIGCPRO_HOST = "eo.aigcpro.org"

# Conservative peak USD/1M token rates for budget guardrails.
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "glm-5.3-flash": {
        "host": TOKENRHYTHM_HOST,
        "key_order": (
            "JIYUAN_1",
            "JIYUAN_2",
            "JIYUAN_3",
        ),
        "input_rate": 0.12,
        "output_rate": 0.42,
        "supports_thinking": True,
        "sse": True,
    },
    "qwen3.8-flash": {
        "host": TOKENRHYTHM_HOST,
        "key_order": ("JIYUAN_8", "JIYUAN_9", "JIYUAN_BU1", "JIYUAN_BU2", "JIYUAN_BU3"),
        "input_rate": 0.12,
        "output_rate": 0.40,
        "supports_thinking": True,
        "sse": True,
    },
    "deepseek-v4.1-flash": {
        "host": AIGCPRO_HOST,
        "key_order": ("API_KEY_GUO", "API_KEY"),
        "input_rate": 0.80,
        "output_rate": 3.20,
        "supports_thinking": True,
        "sse": False,
    },
}


def read_env_with_hkcu_fallback(name: str) -> str:
    """Read env var from Windows HKCU/HKLM Environment first (fresh), falling back to os.environ."""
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


def _proxy_handlers() -> list[urllib.request.BaseHandler]:
    proxies = urllib.request.getproxies()
    if not any(k in proxies for k in ("http", "https")) and sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _ProxyConfig(ctypes.Structure):
                _fields_ = [
                    ("auto_detect", wintypes.BOOL),
                    ("auto_config_url", wintypes.LPWSTR),
                    ("proxy", wintypes.LPWSTR),
                    ("proxy_bypass", wintypes.LPWSTR),
                ]

            cfg = _ProxyConfig()
            if ctypes.windll.winhttp.WinHttpGetIEProxyConfigForCurrentUser(ctypes.byref(cfg)):
                if cfg.proxy:
                    proxy_url = cfg.proxy if "://" in cfg.proxy else f"http://{cfg.proxy}"
                    proxies = {
                        "http": proxy_url,
                        "https": proxy_url,
                        "no": os.environ.get("no_proxy") or cfg.proxy_bypass or "",
                    }
        except Exception:
            proxies = {}
    return [urllib.request.ProxyHandler(proxies)]


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"Redirect {code} rejected", headers, fp)


@dataclass(frozen=True)
class LLMResponse:
    """Public-only LLM reply. Hidden reasoning text is intentionally discarded."""

    ok: bool
    content: str
    request_id: str
    model: str
    gateway: str
    finish_reason: str
    prompt_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    usd_cost: float | None
    usage_unknown: bool
    latency_s: float
    error: str = ""
    attempts: int = 1


class LLMClientError(RuntimeError):
    """Raised when provider calls fail or keys are unavailable."""


class BoundedLLMClient:
    """Thread-safe API client with key rotation, retry accounting, and zero hidden-CoT leakage."""

    def __init__(
        self,
        *,
        model: str = "glm-5.3-flash",
        temperature: float = 0.3,
        top_p: float = 0.95,
        max_tokens: int = 4096,
        reasoning_effort: str = "low",
        timeout_s: float = 240.0,
        socket_timeout_s: float = 120.0,
        max_retries: int = 2,
        key_lookup: Callable[[str], str] | None = None,
        mock_fn: Callable[[list[dict[str, str]], dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        if model not in MODEL_SPECS and mock_fn is None:
            raise ValueError(f"Unsupported model: {model}")
        self.model = model
        self.spec = MODEL_SPECS.get(
            model,
            {
                "host": "mock",
                "key_order": ("MOCK_KEY",),
                "input_rate": 0.0,
                "output_rate": 0.0,
                "supports_thinking": False,
                "sse": False,
            },
        )
        self.host = self.spec["host"]
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s
        self.socket_timeout_s = socket_timeout_s
        self.max_retries = max_retries
        self._lookup = key_lookup or read_env_with_hkcu_fallback
        self._mock_fn = mock_fn
        self._lock = threading.Lock()
        self._exhausted: set[str] = set()
        self._idx = 0

        self._keys: list[tuple[str, str]] = []
        if self._mock_fn is not None:
            self._keys = [("MOCK_KEY", "mock-secret")]
        else:
            for env_name in self.spec["key_order"]:
                val = str(self._lookup(env_name) or "").strip()
                if val and "\n" not in val and "\r" not in val:
                    self._keys.append((env_name, val))
            if not self._keys:
                raise LLMClientError(
                    f"No valid API keys found for {model} in {list(self.spec['key_order'])}"
                )

    def available_key_names(self) -> list[str]:
        with self._lock:
            return [name for name, _ in self._keys if name not in self._exhausted]

    def _acquire_key(self) -> tuple[str, str]:
        with self._lock:
            n = len(self._keys)
            for off in range(n):
                idx = (self._idx + off) % n
                name, val = self._keys[idx]
                if name not in self._exhausted:
                    self._idx = (idx + 1) % n
                    return name, val
            raise LLMClientError(f"All API keys exhausted for {self.model}")

    def _mark_exhausted(self, name: str) -> None:
        with self._lock:
            self._exhausted.add(name)
            for idx, (kname, _) in enumerate(self._keys):
                if kname not in self._exhausted:
                    self._idx = idx
                    break

    def _estimate_usd(
        self, prompt_tokens: int | None, output_tokens: int | None
    ) -> float | None:
        if prompt_tokens is None or output_tokens is None:
            return None
        in_rate = float(self.spec["input_rate"])
        out_rate = float(self.spec["output_rate"])
        return (prompt_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0

    def _post_once(
        self,
        *,
        api_key: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        seed: int | None,
    ) -> dict[str, Any]:
        if self._mock_fn is not None:
            return self._mock_fn(
                messages,
                {
                    "model": self.model,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "json_mode": json_mode,
                    "seed": seed,
                },
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": self.top_p,
        }
        if seed is not None:
            payload["seed"] = seed
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.model == "glm-5.3-flash":
            payload["reasoning_effort"] = (
                "low" if self.reasoning_effort == "none" else self.reasoning_effort
            )
        elif self.spec["supports_thinking"]:
            use_thinking = self.reasoning_effort != "none"
            payload["thinking"] = {"type": "enabled" if use_thinking else "disabled"}
            if use_thinking:
                payload["reasoning_effort"] = self.reasoning_effort

        use_sse = bool(self.spec["sse"])
        if use_sse:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        url = f"https://{self.host}/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0",
            },
            method="POST",
        )
        opener = urllib.request.build_opener(_RejectRedirects(), *_proxy_handlers())
        started = time.monotonic()

        if not use_sse:
            with opener.open(req, timeout=self.socket_timeout_s) as resp:
                raw = resp.read(16_777_216)
            data = json.loads(raw.decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("Missing choices in non-stream response")
            msg = choices[0].get("message") or {}
            # Intentionally drop msg.get("reasoning_content")!
            content = str(msg.get("content") or "")
            if api_key in content:
                raise RuntimeError("Credential echoed in response")
            return {
                "content": content,
                "request_id": str(data.get("id") or "unknown"),
                "model": str(data.get("model") or self.model),
                "finish_reason": str(choices[0].get("finish_reason") or "unknown"),
                "usage": data.get("usage") or {},
                "latency_s": time.monotonic() - started,
            }

        content_parts: list[str] = []
        request_id = "unknown"
        resp_model = self.model
        finish_reason = "unknown"
        usage: dict[str, Any] = {}
        saw_choice = False
        saw_done = False

        with opener.open(req, timeout=self.socket_timeout_s) as resp:
            for raw_line in resp:
                if time.monotonic() - started > self.timeout_s:
                    raise TimeoutError("SSE stream exceeded total timeout")
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    saw_done = True
                    break
                chunk = json.loads(body)
                request_id = str(chunk.get("id") or request_id)
                resp_model = str(chunk.get("model") or resp_model)
                if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                    usage = chunk["usage"]
                choices = chunk.get("choices")
                if isinstance(choices, list) and choices:
                    saw_choice = True
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                    delta = c0.get("delta") or {}
                    piece = delta.get("content")
                    if isinstance(piece, str) and piece:
                        content_parts.append(piece)
                    # NOTE: delta.get("reasoning_content") is deliberately ignored and never stored.

        text = "".join(content_parts)
        if api_key in text:
            raise RuntimeError("Credential echoed in response")
        if not saw_choice and not saw_done:
            raise RuntimeError("SSE response contained no choices")
        return {
            "content": text,
            "request_id": request_id,
            "model": resp_model,
            "finish_reason": finish_reason,
            "usage": usage,
            "latency_s": time.monotonic() - started,
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        ledger: BudgetLedger,
        run_id: str,
        study_id: str,
        task_id: str,
        arm: str,
        repeat: int,
        role: str,
        call_prefix: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        seed: int | None = None,
    ) -> LLMResponse:
        """Execute a bounded chat call, recording every attempt/retry in BudgetLedger."""
        eff_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        eff_temp = temperature if temperature is not None else self.temperature

        last_err = ""
        transient_errs = 0
        attempt = 0
        max_total_attempts = self.max_retries + len(self._keys) + 2
        while attempt < max_total_attempts:
            ledger.check_can_proceed(kind="llm", est_tokens=0, est_usd=0.0)
            try:
                key_name, key_val = self._acquire_key()
            except LLMClientError as exc:
                last_err = str(exc)
                break

            call_id = f"{call_prefix}:att{attempt}"
            started = time.monotonic()
            try:
                raw = self._post_once(
                    api_key=key_val,
                    messages=messages,
                    max_tokens=eff_max_tokens,
                    temperature=eff_temp,
                    json_mode=json_mode,
                    seed=seed,
                )
                usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
                p_tok = usage.get("prompt_tokens")
                c_tok = usage.get("completion_tokens")
                t_tok = usage.get("total_tokens")
                cdet = usage.get("completion_tokens_details") or {}
                r_tok = cdet.get("reasoning_tokens") if isinstance(cdet, dict) else None
                usage_unknown = p_tok is None or c_tok is None
                p_int = int(p_tok) if p_tok is not None else None
                c_int = int(c_tok) if c_tok is not None else None
                r_int = int(r_tok) if r_tok is not None else None
                t_int = (
                    int(t_tok)
                    if t_tok is not None
                    else ((p_int + c_int) if (p_int is not None and c_int is not None) else None)
                )
                usd = self._estimate_usd(p_int, c_int)
                lat = float(raw.get("latency_s", time.monotonic() - started))

                ledger.record(
                    LedgerEntry(
                        call_id=call_id,
                        run_id=run_id,
                        study_id=study_id,
                        task_id=task_id,
                        arm=arm,
                        repeat=repeat,
                        role=role,
                        kind="llm",
                        model=self.model,
                        gateway=self.host,
                        request_id=str(raw.get("request_id") or "unknown"),
                        ok=True,
                        is_retry=attempt > 0,
                        prompt_tokens=p_int,
                        output_tokens=c_int,
                        reasoning_tokens=r_int,
                        total_tokens=t_int,
                        usd_cost=usd,
                        usage_unknown=usage_unknown,
                        latency_s=round(lat, 3),
                        error="",
                    )
                )
                return LLMResponse(
                    ok=True,
                    content=str(raw.get("content") or ""),
                    request_id=str(raw.get("request_id") or "unknown"),
                    model=str(raw.get("model") or self.model),
                    gateway=self.host,
                    finish_reason=str(raw.get("finish_reason") or "unknown"),
                    prompt_tokens=p_int,
                    output_tokens=c_int,
                    reasoning_tokens=r_int,
                    total_tokens=t_int,
                    usd_cost=usd,
                    usage_unknown=usage_unknown,
                    latency_s=round(lat, 3),
                    error="",
                    attempts=attempt + 1,
                )
            except BudgetExceededError:
                raise
            except urllib.error.HTTPError as exc:
                lat = time.monotonic() - started
                code = exc.code
                last_err = f"HTTP {code}"
                if code in (401, 402, 403):
                    self._mark_exhausted(key_name)
                ledger.record(
                    LedgerEntry(
                        call_id=call_id,
                        run_id=run_id,
                        study_id=study_id,
                        task_id=task_id,
                        arm=arm,
                        repeat=repeat,
                        role=role,
                        kind="llm",
                        model=self.model,
                        gateway=self.host,
                        request_id="unknown",
                        ok=False,
                        is_retry=attempt > 0,
                        prompt_tokens=None,
                        output_tokens=None,
                        reasoning_tokens=None,
                        total_tokens=None,
                        usd_cost=None,
                        usage_unknown=True,
                        latency_s=round(lat, 3),
                        error=last_err,
                    )
                )
                attempt += 1
                if code in (400, 404, 422):
                    break
                if code in (401, 402, 403):
                    continue
                transient_errs += 1
                if transient_errs > self.max_retries:
                    break
                time.sleep(min(4.0, 0.8 * (2 ** (transient_errs - 1))))
            except (TimeoutError, urllib.error.URLError, http.client.HTTPException, OSError, Exception) as exc:
                lat = time.monotonic() - started
                last_err = f"{type(exc).__name__}: {str(exc)[:120]}"
                ledger.record(
                    LedgerEntry(
                        call_id=call_id,
                        run_id=run_id,
                        study_id=study_id,
                        task_id=task_id,
                        arm=arm,
                        repeat=repeat,
                        role=role,
                        kind="llm",
                        model=self.model,
                        gateway=self.host,
                        request_id="unknown",
                        ok=False,
                        is_retry=attempt > 0,
                        prompt_tokens=None,
                        output_tokens=None,
                        reasoning_tokens=None,
                        total_tokens=None,
                        usd_cost=None,
                        usage_unknown=True,
                        latency_s=round(lat, 3),
                        error=last_err,
                    )
                )
                attempt += 1
                transient_errs += 1
                if transient_errs > self.max_retries:
                    break
                time.sleep(min(4.0, 0.8 * (2 ** (transient_errs - 1))))

        return LLMResponse(
            ok=False,
            content="",
            request_id="unknown",
            model=self.model,
            gateway=self.host,
            finish_reason="error",
            prompt_tokens=None,
            output_tokens=None,
            reasoning_tokens=None,
            total_tokens=None,
            usd_cost=None,
            usage_unknown=True,
            latency_s=0.0,
            error=last_err or "provider_error",
            attempts=self.max_retries + 1,
        )
