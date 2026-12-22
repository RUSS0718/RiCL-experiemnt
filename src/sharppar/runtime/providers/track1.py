"""Bounded Track 1 profiles for explicitly configured providers."""

import os
import sys
from dataclasses import dataclass, field
from decimal import Decimal

from .chat_completions import (
    ChatCompletionReply,
    ProviderConfigurationError,
    post_chat_completion,
    validate_api_key,
    validate_base_url,
    validate_local_vllm_url,
)


def _get_env_with_win_user_fallback(name: str) -> str:
    """Read env var from process environment, falling back to Windows HKCU Environment if unset."""
    if name in os.environ:
        return os.environ[name]
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                val, _ = winreg.QueryValueEx(key, name)
                if isinstance(val, str):
                    return val
        except OSError:
            pass
    return ""

HOST = "cn2.ezaigc.cn"
MODEL = "deepseek-v4.1-flash"
INPUT_RATE = Decimal("0.80")
OUTPUT_RATE = Decimal("3.20")
OUTPUT_LIMIT = 16384
OFFICIAL_HOST = "api.deepseek.com"
SILICONFLOW_HOST = "api.siliconflow.cn"
SILICONFLOW_MODEL = "Qwen/Qwen3-14B"
AIGCPRO_HOST = "eo.aigcpro.org"
AIGCPRO_MODEL = "deepseek-v4.1-flash"
TOKENRHYTHM_HOST = "tokenrhythm.studio"
TOKENRHYTHM_MODEL = "qwen3.8-flash"
# Conservative USD equivalents for local budget guardrails (¥/M / 7.0).
TOKENRHYTHM_MODELS = {
    "qwen3.8-flash": (Decimal("0.12"), Decimal("0.40"), True),
    "qwen3.8-27b": (Decimal("0.45"), Decimal("1.75"), True),
    "glm-5.3-flash": (Decimal("0.12"), Decimal("0.42"), True),
    "glm-5.3-flashx": (Decimal("0.30"), Decimal("1.05"), True),
    "mimo-v2.6-flash": (Decimal("0.15"), Decimal("0.30"), True),
    "mimo-v2.6-pro": (Decimal("0.45"), Decimal("0.90"), True),
    "minimax-m3.1-flash": (Decimal("0.15"), Decimal("0.60"), True),
    "deepseek-v4.1-flash-1017": (Decimal("0.30"), Decimal("1.20"), True),
}
# Conservative rates for local budget guardrails; exact billing follows platform ledger.
AIGCPRO_MODELS = {
    "deepseek-v4.1flash": (Decimal("0.80"), Decimal("3.20"), True),
    "deepseek-v4.1-flash": (Decimal("0.80"), Decimal("3.20"), True),
    "minimax-m3.1-flash": (Decimal("0.80"), Decimal("3.20"), True),
    "mimo-v2.6-pro": (Decimal("0.80"), Decimal("3.20"), True),
}
SILICONFLOW_MODELS = {
    "Qwen/Qwen3-14B": (Decimal("0.07"), Decimal("0.28"), True),
    "Qwen/Qwen3-32B": (Decimal("0.14"), Decimal("0.56"), True),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": (Decimal("0.09"), Decimal("0.30"), False),
    "Qwen/Qwen3.5-35B-A3B": (Decimal("0.24"), Decimal("1.80"), True),
    "deepseek-ai/DeepSeek-V3.2": (Decimal("0.28"), Decimal("0.42"), True),
    "deepseek-ai/DeepSeek-V4-Flash": (Decimal("0.15"), Decimal("0.60"), True),
    "deepseek-ai/DeepSeek-V4.1-Flash": (Decimal("0.15"), Decimal("0.60"), True),
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": (Decimal("0.05"), Decimal("0.20"), True),
}
HOST_MODELS = {
    HOST: {MODEL: (INPUT_RATE, OUTPUT_RATE, True)},
    OFFICIAL_HOST: {"deepseek-flash": (Decimal("0.30"), Decimal("1.20"), True)},
    SILICONFLOW_HOST: SILICONFLOW_MODELS,
    AIGCPRO_HOST: AIGCPRO_MODELS,
    TOKENRHYTHM_HOST: TOKENRHYTHM_MODELS,
}
PROFILES = {
    HOST: (MODEL, INPUT_RATE, OUTPUT_RATE),
    OFFICIAL_HOST: ("deepseek-flash", Decimal("0.30"), Decimal("1.20")),
    SILICONFLOW_HOST: (SILICONFLOW_MODEL, Decimal("0.07"), Decimal("0.28")),
    AIGCPRO_HOST: (AIGCPRO_MODEL, Decimal("0.80"), Decimal("3.20")),
    TOKENRHYTHM_HOST: (TOKENRHYTHM_MODEL, Decimal("0.12"), Decimal("0.40")),
}
LOCAL_VLLM_MODELS = {
    "Qwen/Qwen3-8B": (Decimal(0), Decimal(0), True),
    "Qwen/Qwen3-14B": (Decimal(0), Decimal(0), True),
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": (Decimal(0), Decimal(0), True),
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": (Decimal(0), Decimal(0), True),
    "Qwen/Qwen2.5-Math-PRM-7B": (Decimal(0), Decimal(0), False),
    "Qwen/Qwen2.5-Math-7B-Instruct": (Decimal(0), Decimal(0), False),
}


@dataclass(frozen=True)
class Track1Provider:
    """Send stateless single-message requests with no retries or endpoint fallback."""

    api_key: str = field(repr=False)
    max_output_tokens: int = OUTPUT_LIMIT
    reasoning_effort: str = "high"
    timeout: float = 180
    name: str = MODEL
    host: str = HOST
    input_rate: Decimal = INPUT_RATE
    output_rate: Decimal = OUTPUT_RATE
    supports_thinking: bool = True
    scheme: str = "https"
    port: int | None = None

    def estimated_cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        """Use peak uncached rates as a conservative estimate."""
        return (input_tokens * self.input_rate + output_tokens * self.output_rate) / 1_000_000

    @property
    def thinking(self) -> str:
        """Keep the API thinking switch consistent with the configured effort."""
        return "disabled" if self.reasoning_effort == "none" else "enabled"

    @classmethod
    def from_environment(cls, max_output_tokens: int, reasoning_effort: str) -> "Track1Provider":
        """Require the local credential to have been selected for this gateway."""
        base_url = os.environ.get("BASE_URL", "")
        model = os.environ.get("MODEL", "")
        host = next((h for h in HOST_MODELS if validate_base_url(base_url, h)), None)
        if host == AIGCPRO_HOST:
            key = _get_env_with_win_user_fallback("API_KEY_GUO") or _get_env_with_win_user_fallback("API_KEY")
        elif host == TOKENRHYTHM_HOST:
            key = _get_env_with_win_user_fallback("API_KEY") or _get_env_with_win_user_fallback("JIYUAN_1")
        else:
            key = _get_env_with_win_user_fallback("API_KEY")
        validate_api_key(key)
        if not 8192 <= max_output_tokens <= 32768:
            raise ProviderConfigurationError("Track 1 max_tokens must be between 8192 and 32768")

        if host is not None:
            model_spec = HOST_MODELS[host].get(model)
            if model_spec is None:
                raise ProviderConfigurationError("MODEL must match the selected Track 1 provider")
            input_rate, output_rate, supports_thinking = model_spec
            timeout = (
                1800.0
                if host == TOKENRHYTHM_HOST
                else (900.0 if host in {SILICONFLOW_HOST, AIGCPRO_HOST} else 180.0)
            )
            return cls(
                key,
                max_output_tokens,
                reasoning_effort,
                timeout=timeout,
                name=model,
                host=host,
                input_rate=input_rate,
                output_rate=output_rate,
                supports_thinking=supports_thinking,
            )

        local = validate_local_vllm_url(base_url)
        if local is not None:
            model_spec = LOCAL_VLLM_MODELS.get(model)
            if model_spec is None:
                raise ProviderConfigurationError("MODEL must be in LOCAL_VLLM_MODELS allowlist")
            input_rate, output_rate, supports_thinking = model_spec
            local_host, local_port = local
            return cls(
                key,
                max_output_tokens,
                reasoning_effort,
                timeout=900.0,
                name=model,
                host=local_host,
                input_rate=input_rate,
                output_rate=output_rate,
                supports_thinking=supports_thinking,
                scheme="http",
                port=local_port,
            )

        raise ProviderConfigurationError("BASE_URL must select a supported Track 1 provider")

    @classmethod
    def from_critic_environment(cls) -> "Track1Provider | None":
        """Build optional heterogeneous critic provider from CRITIC_* environment variables."""
        base_url = os.environ.get("CRITIC_BASE_URL", "").strip()
        model = os.environ.get("CRITIC_MODEL", "").strip()
        if not base_url or not model:
            return None
        max_tokens_raw = os.environ.get("CRITIC_MAX_TOKENS", "16384").strip()
        try:
            max_output_tokens = int(max_tokens_raw)
        except ValueError as exc:
            raise ProviderConfigurationError("CRITIC_MAX_TOKENS must be an integer") from exc
        if not 4096 <= max_output_tokens <= 32768:
            raise ProviderConfigurationError("CRITIC_MAX_TOKENS must be between 4096 and 32768")
        reasoning_effort = os.environ.get("CRITIC_REASONING_EFFORT", "low").strip() or "low"
        host = next((h for h in HOST_MODELS if validate_base_url(base_url, h)), None)
        explicit_key = os.environ.get("CRITIC_API_KEY", "").strip()
        explicit_env = os.environ.get("CRITIC_API_KEY_ENV", "").strip()
        if explicit_key:
            key = explicit_key
        elif explicit_env:
            key = _get_env_with_win_user_fallback(explicit_env)
        elif host == AIGCPRO_HOST:
            key = _get_env_with_win_user_fallback("API_KEY_GUO") or _get_env_with_win_user_fallback("API_KEY")
        elif host == TOKENRHYTHM_HOST:
            key = (
                _get_env_with_win_user_fallback("API_KEY")
                or _get_env_with_win_user_fallback("JIYUAN_2")
                or _get_env_with_win_user_fallback("JIYUAN_1")
            )
        else:
            key = _get_env_with_win_user_fallback("API_KEY")
        validate_api_key(key)
        if host is not None:
            model_spec = HOST_MODELS[host].get(model)
            if model_spec is None:
                raise ProviderConfigurationError("CRITIC_MODEL must match the selected critic provider")
            input_rate, output_rate, supports_thinking = model_spec
            timeout = (
                1800.0
                if host == TOKENRHYTHM_HOST
                else (900.0 if host in {SILICONFLOW_HOST, AIGCPRO_HOST} else 180.0)
            )
            return cls(
                key,
                max_output_tokens,
                reasoning_effort,
                timeout=timeout,
                name=model,
                host=host,
                input_rate=input_rate,
                output_rate=output_rate,
                supports_thinking=supports_thinking,
            )
        local = validate_local_vllm_url(base_url)
        if local is not None:
            model_spec = LOCAL_VLLM_MODELS.get(model)
            if model_spec is None:
                raise ProviderConfigurationError("CRITIC_MODEL must be in LOCAL_VLLM_MODELS allowlist")
            input_rate, output_rate, supports_thinking = model_spec
            local_host, local_port = local
            return cls(
                key,
                max_output_tokens,
                reasoning_effort,
                timeout=900.0,
                name=model,
                host=local_host,
                input_rate=input_rate,
                output_rate=output_rate,
                supports_thinking=supports_thinking,
                scheme="http",
                port=local_port,
            )
        raise ProviderConfigurationError("CRITIC_BASE_URL must select a supported Track 1 provider")

    def complete(
        self,
        prompt: str,
        *,
        json_mode: bool = False,
        max_output_tokens: int | None = None,
        disable_thinking: bool = False,
        reasoning_effort_override: str | None = None,
    ) -> ChatCompletionReply:
        """Submit only the public task context for this request."""
        effective_max = self.max_output_tokens if max_output_tokens is None else max_output_tokens
        eff = self.reasoning_effort if reasoning_effort_override is None else reasoning_effort_override
        if self.scheme == "http" and self.port is not None:
            payload = {
                "model": self.name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": effective_max,
                "temperature": 0.0 if json_mode else 0.6,
            }
            if self.supports_thinking and self.name.startswith("Qwen/Qwen3"):
                payload["chat_template_kwargs"] = {
                    "enable_thinking": (
                        eff != "none" and not (json_mode and reasoning_effort_override is None) and not disable_thinking
                    ),
                }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            return post_chat_completion(
                f"http://{self.host}:{self.port}/v1/chat/completions",
                api_key=self.api_key,
                payload=payload,
                timeout=self.timeout,
                max_bytes=33_554_432,
                track1_usage=True,
            )
        if self.host == SILICONFLOW_HOST:
            payload: dict[str, object] = {
                "model": self.name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": effective_max,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if self.supports_thinking:
                enable_thinking = (
                    eff != "none" and not (json_mode and reasoning_effort_override is None) and not disable_thinking
                )
                payload["enable_thinking"] = enable_thinking
                if enable_thinking:
                    if effective_max >= 24576:
                        cap = 4096 if eff == "low" else min(16384, effective_max // 2)
                    elif self.name.startswith("deepseek-ai/"):
                        cap = 4096 if eff == "low" else 8192
                    else:
                        cap = 2048 if eff == "low" else 4096
                    payload["thinking_budget"] = max(1024, min(cap, effective_max - 2048))
        elif self.host == AIGCPRO_HOST:
            use_thinking = (
                self.supports_thinking
                and eff != "none"
                and not (json_mode and reasoning_effort_override is None)
                and not disable_thinking
            )
            payload = {
                "model": self.name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": effective_max,
                "stream": True,
                "stream_options": {"include_usage": True},
                "thinking": {"type": "enabled" if use_thinking else "disabled"},
                "reasoning_effort": eff if use_thinking else "none",
            }
        elif self.host == TOKENRHYTHM_HOST:
            use_thinking = (
                self.supports_thinking
                and eff != "none"
                and not (json_mode and reasoning_effort_override is None)
                and not disable_thinking
            )
            payload = {
                "model": self.name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": effective_max,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if self.name == "glm-5.3-flash":
                if disable_thinking or (json_mode and reasoning_effort_override is None) or eff == "none":
                    payload["reasoning_effort"] = "low"
                elif eff in ("low", "high", "max"):
                    payload["reasoning_effort"] = eff
                else:
                    payload["reasoning_effort"] = self.reasoning_effort
            else:
                payload["thinking"] = {"type": "enabled" if use_thinking else "disabled"}
                if use_thinking:
                    payload["reasoning_effort"] = eff
        else:
            payload = {
                "model": self.name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": effective_max,
                "thinking": {"type": "disabled" if (disable_thinking or eff == "none") else self.thinking},
                "reasoning_effort": "none" if disable_thinking else eff,
            }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        path = "/chat/completions" if self.host == OFFICIAL_HOST else "/v1/chat/completions"
        max_bytes = (
            33_554_432
            if self.host in {SILICONFLOW_HOST, AIGCPRO_HOST, TOKENRHYTHM_HOST}
            else 1_048_576
        )
        return post_chat_completion(
            f"https://{self.host}{path}",
            api_key=self.api_key,
            payload=payload,
            timeout=self.timeout,
            max_bytes=max_bytes,
            track1_usage=True,
        )
