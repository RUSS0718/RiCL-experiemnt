"""Tri-View Hybrid Verifier and single-trace structural feature extraction for PACT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ricl_experiment.wodag_v2.verifier import (
    STEP_FEATURE_NAMES,
    HybridVerifier,
    HybridVerifierConfig,
    StepTrajectoryFeatures,
    extract_step_features,
    fit_balanced_l2_logreg,
    predict_logreg,
    prior_adjust_prob,
)

# 14-dimensional diagnostic feature subset removing length features (log1p_n_steps, log1p_n_tokens)
STEP_FEATURE_NAMES_NO_LENGTH: tuple[str, ...] = tuple(
    name for name in STEP_FEATURE_NAMES if name not in ("log1p_n_steps", "log1p_n_tokens")
)

_VERIFIER_MODE_ALIASES: dict[str, str] = {
    "zero_shot_terminal_prior": "stage0_last",
    "p_zs": "stage0_last",
    "stage0_last": "stage0_last",
    "trajectory_structural_calibrator": "stage2a",
    "p_stat": "stage2a",
    "stage2a": "stage2a",
    "outcome_adapted_prm_head": "stage2b_ep1",
    "p_adapt": "stage2b_ep1",
    "stage2b_ep1": "stage2b_ep1",
    "dual_zs_adapt": "dual_zs_adapt",
    "dual_zero_param": "dual_zero_param",
    "tri_view_equal": "tri_zero_param",
    "tri_zero_param": "tri_zero_param",
}


def extract_step_features_no_length(
    traces: list[dict[str, Any]],
    scores_by_key: dict[str, dict[str, Any]],
) -> StepTrajectoryFeatures:
    """Build the 14-column length-ablated feature matrix for WP-3 OOD diagnostics."""
    full = extract_step_features(traces, scores_by_key)
    keep_idx = [i for i, n in enumerate(STEP_FEATURE_NAMES) if n in STEP_FEATURE_NAMES_NO_LENGTH]
    mat = full.matrix[:, keep_idx] if full.matrix.shape[0] > 0 else np.zeros((0, len(keep_idx)), dtype=np.float64)
    return StepTrajectoryFeatures(trace_keys=full.trace_keys, matrix=mat)


@dataclass(frozen=True)
class TriViewVerifierConfig:
    """Configuration for PACT's Tri-View Hybrid Verifier."""

    mode: str = "tri_view_equal"
    c_reg: float = 0.2
    weights: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


class TriViewHybridVerifier:
    """Combiner over Zero-Shot Terminal Prior (p_zs), Structural Calibrator (p_stat), and Adapted PRM (p_adapt)."""

    def __init__(self, config: TriViewVerifierConfig | None = None) -> None:
        self.config = config or TriViewVerifierConfig()
        canonical = _VERIFIER_MODE_ALIASES.get(self.config.mode)
        if canonical is None:
            raise ValueError(f"Unsupported TriViewHybridVerifier mode: {self.config.mode!r}")
        self._canonical_mode = canonical
        if canonical != "dual_zs_adapt":
            self._delegate = HybridVerifier(
                HybridVerifierConfig(mode=canonical, c_reg=self.config.c_reg, weights=self.config.weights)
            )
        else:
            self._delegate = None

    def combine_scores(
        self,
        *,
        p_zs: float,
        p_stat: float,
        p_adapt: float,
    ) -> float:
        """Combine the three verifier view probabilities according to ``config.mode``."""
        if self._canonical_mode == "dual_zs_adapt":
            return 0.5 * float(p_zs) + 0.5 * float(p_adapt)
        assert self._delegate is not None
        return self._delegate.combine_scores(
            stage0_last=float(p_zs),
            stage2a=float(p_stat),
            stage2b_ep1=float(p_adapt),
        )

    def score_map(
        self,
        *,
        p_zs_scores: dict[str, dict[str, Any]] | dict[str, float],
        p_stat_probs: dict[str, float],
        p_adapt_probs: dict[str, float],
    ) -> dict[str, float]:
        """Build ``{trace_key: combined_score}`` across all traces present in all score maps."""
        out: dict[str, float] = {}
        for tk, padapt in p_adapt_probs.items():
            if tk not in p_zs_scores or tk not in p_stat_probs:
                continue
            raw_zs = p_zs_scores[tk]
            val_zs = float(raw_zs["prm_last"]) if isinstance(raw_zs, dict) else float(raw_zs)
            out[tk] = self.combine_scores(
                p_zs=val_zs,
                p_stat=float(p_stat_probs[tk]),
                p_adapt=float(padapt),
            )
        return out
