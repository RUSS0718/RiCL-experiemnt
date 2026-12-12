"""Strict monotonic order-preserving post-hoc calibration (Platt & PAVA Isotonic) for PACT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class PlattCalibrator:
    """Monotonic positive-slope logistic calibrator ``sigmoid(slope * s + intercept)``."""

    slope: float
    intercept: float

    def predict(self, scores: np.ndarray | list[float]) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        logits = np.clip(self.slope * s + self.intercept, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-logits))


@dataclass(frozen=True)
class IsotonicCalibrator:
    """Piecewise-constant PAVA isotonic calibrator with tiny slope tie-break to preserve strict ranking."""

    thresholds_x: tuple[float, ...]
    values_y: tuple[float, ...]
    tie_eps: float = 1e-9

    def predict(self, scores: np.ndarray | list[float]) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        xs = np.asarray(self.thresholds_x, dtype=np.float64)
        ys = np.asarray(self.values_y, dtype=np.float64)
        if len(xs) == 0:
            return np.clip(s, 0.0, 1.0)
        idx = np.searchsorted(xs, s, side="right") - 1
        idx = np.clip(idx, 0, len(ys) - 1)
        # Tiny strict-order tie-breaker preserves exact AURC/Risk@Coverage ordering across flat PAVA blocks
        calibrated = ys[idx] + self.tie_eps * (s - 0.5)
        return np.clip(calibrated, 0.0, 1.0)


def fit_platt_calibrator(scores: list[float] | np.ndarray, labels: list[int] | np.ndarray) -> PlattCalibrator:
    """Fit a strictly monotonic positive-slope Platt calibrator on development/OOF scores."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(s) == 0:
        return PlattCalibrator(slope=1.0, intercept=0.0)

    def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        log_a, b = float(params[0]), float(params[1])
        a = float(np.exp(np.clip(log_a, -10.0, 10.0)))
        z = np.clip(a * s + b, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Binary cross-entropy + tiny L2 regularization on intercept
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z) + 1e-6 * (log_a**2 + b**2))
        diff = (p - y) / len(s)
        g_log_a = float(np.sum(diff * s) * a + 2e-6 * log_a)
        g_b = float(np.sum(diff) + 2e-6 * b)
        return loss, np.asarray([g_log_a, g_b], dtype=np.float64)

    res = minimize(
        nll_and_grad,
        np.asarray([0.0, 0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-8.0, 8.0), (-20.0, 20.0)],
    )
    slope = float(np.exp(np.clip(res.x[0], -8.0, 8.0)))
    intercept = float(res.x[1])
    return PlattCalibrator(slope=slope, intercept=intercept)


def apply_platt_calibrator(scores: list[float] | np.ndarray, cal: PlattCalibrator) -> list[float]:
    """Apply fitted Platt calibrator and return calibrated probabilities as floats."""
    return [float(x) for x in cal.predict(scores)]


def fit_isotonic_calibrator(
    scores: list[float] | np.ndarray,
    labels: list[int] | np.ndarray,
    *,
    tie_eps: float = 1e-9,
) -> IsotonicCalibrator:
    """Fit PAVA (Pool Adjacent Violators Algorithm) isotonic calibrator on dev/OOF scores."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(s) == 0:
        return IsotonicCalibrator(thresholds_x=(0.0,), values_y=(0.5,), tie_eps=tie_eps)

    order = np.argsort(s, kind="mergesort")
    sx = s[order]
    sy = y[order]

    # Group identical x-values before PAVA so equal scores receive identical calibrated output
    blocks: list[list[float]] = []  # [min_x, sum_y, count]
    i = 0
    n = len(sx)
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        blocks.append([float(sx[i]), float(np.sum(sy[i:j])), float(j - i)])
        while len(blocks) >= 2:
            mean_prev = blocks[-2][1] / blocks[-2][2]
            mean_curr = blocks[-1][1] / blocks[-1][2]
            if mean_prev <= mean_curr:
                break
            last = blocks.pop()
            blocks[-1][1] += last[1]
            blocks[-1][2] += last[2]
        i = j

    tx = tuple(b[0] for b in blocks)
    vy = tuple(max(1e-6, min(1.0 - 1e-6, b[1] / b[2])) for b in blocks)
    return IsotonicCalibrator(thresholds_x=tx, values_y=vy, tie_eps=tie_eps)


def apply_isotonic_calibrator(scores: list[float] | np.ndarray, cal: IsotonicCalibrator) -> list[float]:
    """Apply fitted PAVA isotonic calibrator and return calibrated probabilities as floats."""
    return [float(x) for x in cal.predict(scores)]


def serialize_calibrator(cal: PlattCalibrator | IsotonicCalibrator) -> dict[str, Any]:
    """Serialize a post-hoc calibrator to JSON-safe dict."""
    if isinstance(cal, PlattCalibrator):
        return {"kind": "platt", "slope": cal.slope, "intercept": cal.intercept}
    return {
        "kind": "isotonic",
        "thresholds_x": list(cal.thresholds_x),
        "values_y": list(cal.values_y),
        "tie_eps": cal.tie_eps,
    }


@dataclass(frozen=True)
class TierConditionedPlattCalibrator:
    """Exit-tier-conditioned positive-slope Platt calibrator aligning Tier 1/2/3 support scales."""

    global_cal: PlattCalibrator
    per_tier: dict[int, PlattCalibrator]

    def predict(
        self,
        scores: list[float] | np.ndarray,
        tiers: list[int] | np.ndarray,
    ) -> list[float]:
        out: list[float] = []
        for s, t in zip(scores, tiers):
            cal = self.per_tier.get(int(t), self.global_cal)
            out.append(float(cal.predict([float(s)])[0]))
        return out


def fit_tier_conditioned_platt(
    scores: list[float] | np.ndarray,
    labels: list[int] | np.ndarray,
    tiers: list[int] | np.ndarray,
    *,
    min_samples_per_tier: int = 10,
) -> TierConditionedPlattCalibrator:
    """Fit positive-slope Platt scaling globally and per exit_tier (falling back to global when sparse)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    t_arr = np.asarray(tiers, dtype=np.int32)
    global_cal = fit_platt_calibrator(s, y)
    per_tier: dict[int, PlattCalibrator] = {}
    for tier_val in sorted({int(x) for x in t_arr}):
        mask = t_arr == tier_val
        if int(np.sum(mask)) >= min_samples_per_tier and len(set(y[mask].tolist())) >= 2:
            per_tier[tier_val] = fit_platt_calibrator(s[mask], y[mask])
        else:
            per_tier[tier_val] = global_cal
    return TierConditionedPlattCalibrator(global_cal=global_cal, per_tier=per_tier)


def apply_tier_conditioned_platt(
    scores: list[float] | np.ndarray,
    tiers: list[int] | np.ndarray,
    cal: TierConditionedPlattCalibrator,
) -> list[float]:
    """Apply fitted TierConditionedPlattCalibrator across tiers."""
    return cal.predict(scores, tiers)
