"""Reserve and record the shared token and cost budget for Track 1 calls."""

from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal

from .port import ModelPortFailure
from .providers.chat_completions import ChatCompletionReply
from .providers.track1 import Track1Provider

AUX_OUTPUT_LIMITS = {
    "review": 2048,
    "extract": 4096,
    "review_extract": 4096,
    "isolated_review": 2048,
    "cf_extract": 3072,
    "cf_verify": 6144,
    "cf_probe_code": 10240,
    "cf_probe_fix": 8192,
    "cf_probe_judge": 10240,
    "finalize_answer": 2048,
    "m1_contrastive": 8192,
    "m1_no_dag_audit": 8192,
    "m1_dag_plan": 12288,
    "m1_dag_node_fix": 6144,
    "m2_targeted_code": 10240,
    "m2_targeted_judge": 8192,
    "repair_interpret": 8192,
}
_NON_JSON_AUX_STAGES = {
    "cf_verify", "cf_probe_code", "cf_probe_fix", "cf_probe_judge", "repair_interpret", "m1_dag_node_fix",
}
_PROBE_AUX_STAGES = {"cf_probe_code", "cf_probe_fix", "cf_probe_judge"}
_V04_AUX_STAGES = {
    "m1_contrastive", "m1_no_dag_audit", "m1_dag_plan", "m1_dag_node_fix",
    "m2_targeted_code", "m2_targeted_judge", "repair_interpret",
}


class RunStop(Exception):
    """Signal a bounded or failed stop using a sanitized classification."""

    def __init__(self, status: str, reason: str) -> None:
        self.status = status
        self.reason = reason


@dataclass
class SharedBudget:
    """Count all attempted stages under one Run-level request and token ceiling."""

    provider: Track1Provider
    token_limit: int
    request_limit: int
    cost_limit: Decimal
    emit: Callable[[dict], None]
    tokens: int = 0
    requests: int = 0
    cost: Decimal = Decimal(0)
    reserved_cost: Decimal = Decimal(0)
    usage_unknown: int = 0
    warnings: set[str] = field(default_factory=set)
    actions: list[str] = field(default_factory=list)
    last_solve_text: str = ""
    critic_provider: Track1Provider | None = None

    def complete(self, stage: str, prompt: str, **context: object) -> ChatCompletionReply:
        """Reserve before dispatch and settle with provider totals or a preflight bound."""
        disable_thinking = bool(context.pop("disable_thinking", False))
        use_critic = bool(context.pop("use_critic", False))
        reasoning_effort_override = context.pop("reasoning_effort_override", None)
        if not isinstance(reasoning_effort_override, str):
            reasoning_effort_override = None
        max_output_tokens_override = context.pop("max_output_tokens_override", None)
        active_provider = (
            self.critic_provider
            if (use_critic and self.critic_provider is not None)
            else self.provider
        )
        input_upper = (len(prompt.encode("utf-8")) + 1) // 2 + 512
        output_limit = AUX_OUTPUT_LIMITS.get(stage, active_provider.max_output_tokens)
        if disable_thinking and stage in (_PROBE_AUX_STAGES | _V04_AUX_STAGES):
            output_limit = min(output_limit, 8192 if stage in _V04_AUX_STAGES else 4096)
        elif active_provider.host == "api.siliconflow.cn" and stage in _PROBE_AUX_STAGES:
            output_limit = min(output_limit, 5120)
        elif active_provider.host == "tokenrhythm.studio" and active_provider.name == "glm-5.3-flash" and stage in AUX_OUTPUT_LIMITS:
            if stage in _V04_AUX_STAGES:
                output_limit = max(output_limit, 16384)
                if reasoning_effort_override is None:
                    reasoning_effort_override = "low"
            elif stage == "finalize_answer":
                output_limit = max(output_limit, 8192)
                if reasoning_effort_override is None:
                    reasoning_effort_override = "low"
            else:
                # glm-5.3-flash rejects thinking.type=disabled, so auxiliary JSON calls need extra headroom.
                output_limit = max(output_limit, 4096 if stage in {"review", "isolated_review"} else 6144)
        elif (
            active_provider.host == "tokenrhythm.studio"
            and active_provider.name == "mimo-v2.6-flash"
            and stage in (_V04_AUX_STAGES | {"finalize_answer"})
            and (stage in {"m1_contrastive", "m1_no_dag_audit", "repair_interpret", "finalize_answer"} or not (use_critic and self.critic_provider is not None))
        ):
            disable_thinking = True
            output_limit = min(output_limit, 8192)
        if stage == "m2_targeted_judge":
            if active_provider.name == "mimo-v2.6-flash":
                disable_thinking = True
                output_limit = min(output_limit, 4096)
            elif self.critic_provider is not None and active_provider is self.critic_provider:
                disable_thinking = False
                output_limit = min(output_limit, active_provider.max_output_tokens, 8192)
                if reasoning_effort_override is None:
                    reasoning_effort_override = active_provider.reasoning_effort
            elif active_provider.name != "glm-5.3-flash":
                output_limit = min(output_limit, 8192)
        if (
            self.critic_provider is not None
            and active_provider is self.critic_provider
            and stage in {"m2_targeted_code", "m1_contrastive", "m1_dag_plan", "m1_dag_node_fix"}
        ):
            output_limit = min(output_limit, active_provider.max_output_tokens)
            if not disable_thinking and reasoning_effort_override is None:
                reasoning_effort_override = active_provider.reasoning_effort
        if isinstance(max_output_tokens_override, int) and max_output_tokens_override > 0:
            output_limit = min(output_limit, max_output_tokens_override)

        if stage == "solve" and self.tokens + input_upper + output_limit > self.token_limit:
            reserve_fin = 2048 if self.token_limit >= 8192 else 0
            avail_solve = self.token_limit - reserve_fin - self.tokens - input_upper
            if avail_solve >= 2560:
                output_limit = avail_solve
        elif stage == "finalize_answer" and self.tokens + input_upper + output_limit > self.token_limit:
            avail_fin = self.token_limit - self.tokens - input_upper
            if avail_fin >= 256:
                output_limit = avail_fin
        elif stage in (_PROBE_AUX_STAGES | _V04_AUX_STAGES) and self.tokens + input_upper + output_limit > self.token_limit:
            avail_probe = self.token_limit - self.tokens - input_upper
            if avail_probe >= 2048:
                output_limit = avail_probe
        cost_upper = active_provider.estimated_cost(input_upper, output_limit)
        if self.requests >= self.request_limit:
            raise RunStop("stopped", "request_limit")
        if self.tokens + input_upper + output_limit > self.token_limit:
            raise RunStop("stopped", "token_limit")
        if self.reserved_cost + cost_upper > self.cost_limit:
            raise RunStop("stopped", "cost_limit")
        self.requests += 1
        self.reserved_cost += cost_upper
        if isinstance(action := context.get("action"), str):
            self.actions.append(action)
        start_ev = {
            "event": "request_started", "call": self.requests, "stage": stage,
            "provider_model": active_provider.name,
            "input_upper": input_upper, "output_limit": output_limit,
            "cost_upper_usd": str(cost_upper), **context,
        }
        if disable_thinking:
            start_ev["disable_thinking"] = True
        self.emit(start_ev)
        try:
            complete_kwargs: dict[str, object] = {
                "json_mode": stage in AUX_OUTPUT_LIMITS and stage not in _NON_JSON_AUX_STAGES,
                "max_output_tokens": output_limit,
                "disable_thinking": disable_thinking,
            }
            if reasoning_effort_override is not None:
                complete_kwargs["reasoning_effort_override"] = reasoning_effort_override
            reply = active_provider.complete(prompt, **complete_kwargs)
        except ModelPortFailure as exc:
            reply = getattr(exc, "reply", None)
            self._settle(reply, cost_upper, provider=active_provider)
            reason = exc.failure_status
            http_status = getattr(exc, "status_code", None)
            if http_status == 524:
                reason = "unknown_outcome"
            self.emit({"event": "request_failed", "call": self.requests,
                       "failure": reason, "http_status": http_status,
                       "request_sent": getattr(exc, "request_sent", "unknown"),
                       "input_tokens": getattr(reply, "input_tokens", "unknown"),
                       "output_tokens": getattr(reply, "output_tokens", "unknown")})
            raise RunStop("failed", reason) from None
        self._settle(reply, cost_upper, provider=active_provider)
        self.emit({"event": "request_finished", "call": self.requests,
                   "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
                   "reasoning_tokens": reply.reasoning_tokens,
                   "usage_source": reply.usage_source, "finish_reason": reply.finish_reason,
                   "content_present": bool(reply.text.strip()), "known_total_tokens": self.tokens,
                   "warnings": list(reply.warnings)})
        if self.usage_unknown:
            raise RunStop("failed", "unknown_usage")
        if self.tokens > self.token_limit or self.cost > self.cost_limit:
            raise RunStop("failed", "provider_usage_exceeded_run_budget")
        if reply.input_tokens > input_upper or reply.output_tokens > output_limit:
            self.warnings.add("request_reservation_overage")
            self.emit({
                "event": "request_reservation_overage",
                "call": self.requests,
                "stage": stage,
                "input_tokens": reply.input_tokens,
                "input_upper": input_upper,
                "output_tokens": reply.output_tokens,
                "output_limit": output_limit,
            })
        if not reply.text.strip():
            reason = "empty_content_at_output_limit" if reply.finish_reason == "length" else "empty_content"
            raise RunStop("failed", reason)
        if stage == "solve" and (
            not self.last_solve_text or len(reply.text) >= min(400, len(self.last_solve_text))
        ):
            self.last_solve_text = reply.text
        return reply

    def _settle(
        self,
        reply: ChatCompletionReply | None,
        cost_upper: Decimal,
        *,
        provider: Track1Provider | None = None,
    ) -> None:
        """Keep known subtotal and reserve unknown monetary usage at the upper bound."""
        active_provider = provider or self.provider
        input_tokens = getattr(reply, "input_tokens", "unknown")
        output_tokens = getattr(reply, "output_tokens", "unknown")
        self.tokens += sum(value for value in (input_tokens, output_tokens) if type(value) is int)
        if type(input_tokens) is int and type(output_tokens) is int:
            self.cost += active_provider.estimated_cost(input_tokens, output_tokens)
        else:
            self.usage_unknown += 1
            self.cost += cost_upper
        self.warnings.update(getattr(reply, "warnings", ()))
