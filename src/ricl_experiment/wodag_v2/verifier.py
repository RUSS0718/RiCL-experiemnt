"""Step-trajectory feature extraction and hybrid process verification for RiCL-woDAG v2."""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

STEP_FEATURE_NAMES: tuple[str, ...] = (
    "prm_last",
    "prm_min",
    "prm_geo",
    "prm_mean",
    "prm_prod",
    "tail3_mean",
    "tail3_min",
    "head3_mean",
    "tail_slope",
    "max_drop",
    "min_pos_frac",
    "frac_low_03",
    "frac_high_08",
    "step_std",
    "log1p_n_steps",
    "log1p_n_tokens",
    "z_prm_last_within_prob",
    "z_prm_geo_within_prob",
)


@dataclass(frozen=True)
class StepTrajectoryFeatures:
    """Extracted step-level feature matrix and aligned trace keys."""

    trace_keys: list[str]
    matrix: np.ndarray


@dataclass(frozen=True)
class HybridVerifierConfig:
    """Configuration for combining Stage 0, Stage 2A, and Stage 2B verifier scores."""

    mode: str = "tri_zero_param"  # tri_zero_param | dual_zero_param | stage2a | stage2b_ep1 | stage0_last
    c_reg: float = 0.2
    weights: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


def prior_adjust_prob(prob: float, pi_train: float) -> float:
    """Undo balanced-sampling log-odds shift using strictly training-split positive rate pi_train."""
    p_c = max(1e-6, min(1.0 - 1e-6, float(prob)))
    pi_c = max(1e-6, min(1.0 - 1e-6, float(pi_train)))
    logit_p = math.log(p_c / (1.0 - p_c)) + math.log(pi_c / (1.0 - pi_c))
    logit_p = max(-40.0, min(40.0, logit_p))
    return 1.0 / (1.0 + math.exp(-logit_p))


def extract_single_trace_vector(
    step_scores: list[float],
    *,
    prm_last: float,
    prm_min: float,
    prm_geo: float,
    prm_mean: float,
    prm_prod: float,
    n_steps: int,
    n_tokens: int,
) -> list[float]:
    """Compute the 16 per-trace trajectory summary features (z-scores filled per problem later)."""
    s = np.asarray(step_scores, dtype=np.float64)
    if len(s) == 0:
        s = np.asarray([float(prm_last)], dtype=np.float64)
    tail3 = s[-3:]
    head3 = s[:3]
    win = min(len(s), 4)
    tail_slope = float((s[-1] - s[-win]) / (win - 1)) if win >= 2 else 0.0
    max_drop = float(max(0.0, np.max(-np.diff(s)))) if len(s) >= 2 else 0.0
    min_pos_frac = float(np.argmin(s) / max(1, len(s) - 1))
    return [
        float(prm_last),
        float(prm_min),
        float(prm_geo),
        float(prm_mean),
        float(prm_prod),
        float(np.mean(tail3)),
        float(np.min(tail3)),
        float(np.mean(head3)),
        tail_slope,
        max_drop,
        min_pos_frac,
        float(np.mean(s < 0.3)),
        float(np.mean(s >= 0.8)),
        float(np.std(s)),
        math.log1p(max(0, int(n_steps))),
        math.log1p(max(0, int(n_tokens))),
        0.0,
        0.0,
    ]


def extract_step_features(
    traces: list[dict[str, Any]],
    scores_by_key: dict[str, dict[str, Any]],
) -> StepTrajectoryFeatures:
    """Build the 18-column feature matrix with test-time causal within-problem z-scores."""
    keys: list[str] = []
    vecs: list[list[float]] = []
    by_prob: dict[tuple[str, str], list[int]] = collections.defaultdict(list)

    for trace in traces:
        if trace.get("skip_prm"):
            continue
        tk = str(trace["trace_key"])
        sc = scores_by_key[tk]
        vec = extract_single_trace_vector(
            sc.get("step_scores") or [],
            prm_last=float(sc["prm_last"]),
            prm_min=float(sc["prm_min"]),
            prm_geo=float(sc["prm_geo"]),
            prm_mean=float(sc["prm_mean"]),
            prm_prod=float(sc["prm_prod"]),
            n_steps=int(sc.get("n_steps", len(sc.get("step_scores") or []))),
            n_tokens=int(sc.get("n_tokens", trace.get("total_tokens", 0))),
        )
        idx = len(keys)
        keys.append(tk)
        vecs.append(vec)
        by_prob[(str(trace.get("cohort", "")), str(trace["problem_id"]))].append(idx)

    X = np.asarray(vecs, dtype=np.float64) if vecs else np.zeros((0, len(STEP_FEATURE_NAMES)), dtype=np.float64)
    for idxs in by_prob.values():
        if len(idxs) <= 1:
            continue
        for src_col, dst_col in ((0, 16), (2, 17)):
            vals = X[idxs, src_col]
            sd = float(np.std(vals))
            X[idxs, dst_col] = (vals - float(np.mean(vals))) / (sd if sd > 1e-6 else 1.0)
    return StepTrajectoryFeatures(trace_keys=keys, matrix=X)


def fit_balanced_l2_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    c_reg: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit standardized balanced L2 logistic regression via exact L-BFGS-B gradient."""
    mu = X_tr.mean(axis=0)
    raw_sd = X_tr.std(axis=0)
    sd = np.where(raw_sd < 1e-6, 1.0, raw_sd)
    Xs = (X_tr - mu) / sd

    n = len(y_tr)
    n_pos = max(1, int(np.sum(y_tr == 1)))
    n_neg = max(1, int(np.sum(y_tr == 0)))
    sw = np.where(y_tr == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
    y_signed = np.where(y_tr == 1, 1.0, -1.0)
    d = Xs.shape[1]

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = y_signed * (Xs @ w + b)
        loss = float(np.sum(sw * np.logaddexp(0.0, -z)) + 0.5 / c_reg * np.dot(w, w))
        sig_neg = 1.0 / (1.0 + np.exp(np.clip(z, -40.0, 40.0)))
        coeff = -sw * y_signed * sig_neg
        gw = Xs.T @ coeff + (1.0 / c_reg) * w
        gb = float(np.sum(coeff))
        return loss, np.concatenate([gw, [gb]])

    res = minimize(
        loss_and_grad,
        np.zeros(d + 1, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-10},
    )
    return mu, sd, res.x[:d], float(res.x[d])


def predict_logreg(
    X: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    w: np.ndarray,
    b: float,
) -> np.ndarray:
    """Predict calibrated probabilities from standardized logistic parameters."""
    logits = np.clip(((X - mu) / sd) @ w + b, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-logits))


class HybridVerifier:
    """Zero-parameter or calibrated combiner over Stage 0, Stage 2A, and Stage 2B PRM scores."""

    def __init__(self, config: HybridVerifierConfig | None = None) -> None:
        self.config = config or HybridVerifierConfig()

    def combine_scores(
        self,
        *,
        stage0_last: float,
        stage2a: float,
        stage2b_ep1: float,
    ) -> float:
        mode = self.config.mode
        if mode == "stage0_last":
            return float(stage0_last)
        if mode == "stage2a":
            return float(stage2a)
        if mode == "stage2b_ep1":
            return float(stage2b_ep1)
        if mode == "dual_zero_param":
            return 0.5 * float(stage2a) + 0.5 * float(stage2b_ep1)
        if mode == "tri_zero_param":
            w0, w2a, w2b = self.config.weights
            denom = w0 + w2a + w2b
            return (w0 * float(stage0_last) + w2a * float(stage2a) + w2b * float(stage2b_ep1)) / denom
        raise ValueError(f"Unsupported HybridVerifier mode: {mode}")

    def score_map(
        self,
        *,
        stage0_scores: dict[str, dict[str, Any]],
        stage2a_probs: dict[str, float],
        stage2b_probs: dict[str, float],
    ) -> dict[str, float]:
        """Build {trace_key: combined_score} across all valid traces."""
        out: dict[str, float] = {}
        for tk, p2b in stage2b_probs.items():
            if tk not in stage0_scores or tk not in stage2a_probs:
                continue
            out[tk] = self.combine_scores(
                stage0_last=float(stage0_scores[tk]["prm_last"]),
                stage2a=float(stage2a_probs[tk]),
                stage2b_ep1=float(p2b),
            )
        return out
