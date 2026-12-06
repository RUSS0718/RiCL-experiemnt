"""Interpretable bucketed Beta-Bernoulli & cost-aware controller for Direction D."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any

from .feedback import ACTIONS_D


def extract_observable_features(
    *,
    remaining_budget_ratio: float,
    consec_failures: int,
    repeat_action_ratio: float,
    last_public_check_ok: bool | None,
    has_syntax_or_runtime_error: bool,
    solution_modified: bool,
    valid_assets_count: int,
    task_family: str,
    total_failures: int = 0,
    sol_version: int = 1,
) -> dict[str, Any]:
    """Extract <= 10 strictly online-observable pre-intervention features (no Gold!)."""
    return {
        "rem_budget_ratio": round(float(remaining_budget_ratio), 4),
        "consec_failures": int(consec_failures),
        "total_failures": int(total_failures),
        "repeat_action_ratio": round(float(repeat_action_ratio), 4),
        "last_public_ok": 1 if last_public_check_ok else 0,
        "has_syntax_error": 1 if has_syntax_or_runtime_error else 0,
        "solution_modified": 1 if solution_modified else 0,
        "sol_version": int(sol_version),
        "valid_assets_count": int(valid_assets_count),
        "task_family": str(task_family),
    }


def make_bucket_key(features: dict[str, Any]) -> str:
    """Coarse 2x2x2 interpretable state bucket: error_type x failure_count x modification_depth."""
    err_syn = "Err_Syn" if int(features.get("has_syntax_error", 0)) == 1 else "Err_Logic"
    f_multi = (
        "F_multi"
        if (int(features.get("total_failures", 0)) >= 2 or int(features.get("consec_failures", 0)) >= 2)
        else "F_once"
    )
    mod_heavy = "Mod_Heavy" if int(features.get("sol_version", 1)) >= 3 else "Mod_Light"
    return f"{err_syn}|{f_multi}|{mod_heavy}"


def rule_policy(features: dict[str, Any]) -> str:
    """Frozen lightweight heuristic baseline rule (protocol MSD0/MSD1)."""
    if int(features.get("has_syntax_error", 0)) == 1 and int(features.get("consec_failures", 0)) >= 2:
        return "RESTART"
    if float(features.get("rem_budget_ratio", 1.0)) < 0.35:
        return "CONTINUE"
    if int(features.get("consec_failures", 0)) >= 1 or int(features.get("solution_modified", 0)) == 1:
        return "REPLAN"
    return "CONTINUE"


class BucketedThompsonController:
    """Contextual Beta-Bernoulli + cost moving-average controller with shared prior fallback."""

    def __init__(
        self,
        *,
        actions: tuple[str, ...] = ACTIONS_D,
        lambda_tok: float = 0.15,
        lambda_tool: float = 0.05,
        min_explore_eps: float = 0.08,
        seed: int = 42,
        contextual: bool = True,
    ) -> None:
        self.actions = actions
        self.lambda_tok = lambda_tok
        self.lambda_tool = lambda_tool
        self.min_explore_eps = min_explore_eps
        self.rng = random.Random(seed)
        self.contextual = contextual

        # Global shared prior Beta(alpha, beta) per action
        self.global_alpha: dict[str, float] = {a: 1.5 for a in actions}
        self.global_beta: dict[str, float] = {a: 1.5 for a in actions}
        self.global_cost_ema: dict[str, float] = {a: 0.15 for a in actions}
        self.global_n: dict[str, int] = {a: 0 for a in actions}

        # Per-bucket posterior increments
        self.bucket_alpha: dict[str, dict[str, float]] = defaultdict(lambda: {a: 0.0 for a in actions})
        self.bucket_beta: dict[str, dict[str, float]] = defaultdict(lambda: {a: 0.0 for a in actions})
        self.bucket_n: dict[str, dict[str, int]] = defaultdict(lambda: {a: 0 for a in actions})
        self.frozen = False

    def choose(self, features: dict[str, Any]) -> str:
        # Safety constraint: never pick costly RESTART when remaining budget is critically low (<0.25)
        feasible = [
            a
            for a in self.actions
            if not (a == "RESTART" and float(features.get("rem_budget_ratio", 1.0)) < 0.25)
        ] or list(self.actions)

        if not self.frozen and self.rng.random() < self.min_explore_eps:
            return self.rng.choice(feasible)

        bkey = make_bucket_key(features)
        best_a = feasible[0]
        best_score = -1e9

        for a in feasible:
            if self.contextual and self.bucket_n[bkey][a] >= 1:
                # Shrinkage toward global prior
                alpha = self.global_alpha[a] * 0.5 + self.bucket_alpha[bkey][a]
                beta = self.global_beta[a] * 0.5 + self.bucket_beta[bkey][a]
            else:
                alpha = self.global_alpha[a]
                beta = self.global_beta[a]

            if self.frozen:
                p_hat = alpha / max(1e-6, alpha + beta)
            else:
                # Deterministic UCB-like + Beta variance bonus or Thompson draw
                mean_p = alpha / max(1e-6, alpha + beta)
                std_p = math.sqrt((alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0)))
                p_hat = self.rng.betavariate(max(0.1, alpha), max(0.1, beta)) * 0.7 + (mean_p + 0.5 * std_p) * 0.3

            score = p_hat - self.global_cost_ema[a]
            if score > best_score:
                best_score = score
                best_a = a
        return best_a

    def update(
        self,
        *,
        bucket_key: str,
        action: str,
        y_val: float | None,
        tokens: float,
        tool_calls: float,
    ) -> None:
        if self.frozen or y_val is None or action not in self.actions:
            return
        y_clamped = max(0.0, min(1.0, float(y_val)))
        self.global_alpha[action] += y_clamped
        self.global_beta[action] += 1.0 - y_clamped
        self.global_n[action] += 1

        self.bucket_alpha[bucket_key][action] += y_clamped
        self.bucket_beta[bucket_key][action] += 1.0 - y_clamped
        self.bucket_n[bucket_key][action] += 1

        norm_cost = self.lambda_tok * min(2.0, tokens / 6000.0) + self.lambda_tool * min(2.0, tool_calls / 8.0)
        self.global_cost_ema[action] = 0.8 * self.global_cost_ema[action] + 0.2 * norm_cost
