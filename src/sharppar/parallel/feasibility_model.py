"""Ex-ante zero-leakage feasibility-shift and B* holdout predictive model (WP19 P3).

Estimates joint summary statistics strictly from a disjoint reference sample
``(acc, corr, cost, full_k8_cost)`` of shape ``(T, N_ref)`` / ``(N_ref,)``, and
forecasts out-of-sample finite-sample Clopper-Pearson + budget-cap feasibility via
a correlated multivariate Gaussian CLT over ``(A_t, E_t, C_t, K_8)`` across all
candidate thresholds ``t = 0..T-1``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .certification import (
    LTT_DELTA,
    _require_finite_real,
    _require_strict_int,
    clopper_pearson_upper,
)
from .power_gate import precompute_max_allowed_errors


@dataclass(frozen=True)
class FeasibilityPredictor:
    """Zero-leakage fitted multivariate reference model for LTT feasibility prediction."""

    n_thresholds: int
    n_ref: int
    delta: float
    mean_a: np.ndarray
    mean_err: np.ndarray
    mean_y: np.ndarray
    mean_cost: np.ndarray
    mean_k8: float
    cov_matrix: np.ndarray
    cov_factor: np.ndarray

    def with_mean_cost(self, new_mean_cost: np.ndarray) -> FeasibilityPredictor:
        """Return a shallow copy with shifted ``mean_cost`` preserving risk and covariance."""
        mc = np.asarray(new_mean_cost, dtype=np.float64)
        if mc.shape != (self.n_thresholds,):
            raise ValueError(f"Expected new_mean_cost shape {(self.n_thresholds,)}, got {mc.shape}")
        if not np.all(np.isfinite(mc)) or np.any(mc < 0.0):
            raise ValueError("new_mean_cost must be finite and >= 0.0")
        return replace(self, mean_cost=mc.copy())


def _psd_factor(cov: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Compute real factor ``L`` such that ``L @ L.T == PSD(cov)``."""
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    keep = eigvals > tol
    if not np.any(keep):
        return np.zeros((cov.shape[0], 1), dtype=np.float64)
    return eigvecs[:, keep] * np.sqrt(eigvals[keep])[None, :]


def fit_feasibility_predictor(
    acc: np.ndarray,
    corr: np.ndarray,
    cost: np.ndarray,
    full_k8_cost: np.ndarray,
    *,
    delta: float = LTT_DELTA,
) -> FeasibilityPredictor:
    """Fit a correlated multivariate feasibility predictor strictly from reference ``(T, N_ref)`` data."""
    delta_val = _require_finite_real(delta, "delta")
    if not (0.0 < delta_val < 1.0):
        raise ValueError(f"delta must be strictly in (0, 1), got {delta_val}")

    a_mat = np.asarray(acc, dtype=bool)
    c_mat = np.asarray(corr, dtype=bool)
    cost_mat = np.asarray(cost, dtype=np.float64)
    k8_vec = np.asarray(full_k8_cost, dtype=np.float64)

    if a_mat.ndim != 2:
        raise ValueError(f"acc must be 2D (T, N_ref), got shape {a_mat.shape}")
    n_t, n_ref = a_mat.shape
    if n_t < 1 or n_ref < 2:
        raise ValueError(f"Need T >= 1 and N_ref >= 2, got shape {(n_t, n_ref)}")
    if c_mat.shape != (n_t, n_ref) or cost_mat.shape != (n_t, n_ref):
        raise ValueError(
            f"Shape mismatch: acc={a_mat.shape}, corr={c_mat.shape}, cost={cost_mat.shape}"
        )
    if k8_vec.shape != (n_ref,):
        raise ValueError(f"full_k8_cost shape {k8_vec.shape} != ({n_ref},)")
    if not np.all(np.isfinite(cost_mat)) or np.any(cost_mat < 0.0):
        raise ValueError("cost must contain finite values >= 0.0")
    if not np.all(np.isfinite(k8_vec)) or np.any(k8_vec < 0.0):
        raise ValueError("full_k8_cost must contain finite values >= 0.0")

    a_f = a_mat.astype(np.float64)
    y_f = (a_mat & c_mat).astype(np.float64)
    err_f = (a_mat & (~c_mat)).astype(np.float64)

    mean_a = np.mean(a_f, axis=1)
    mean_err = np.mean(err_f, axis=1)
    mean_y = np.mean(y_f, axis=1)
    mean_cost = np.mean(cost_mat, axis=1)
    mean_k8 = float(np.mean(k8_vec))

    stacked = np.vstack([a_f, err_f, cost_mat, k8_vec[None, :]])
    cov = np.cov(stacked, ddof=1)
    if cov.ndim == 0:
        cov = np.asarray([[float(cov)]], dtype=np.float64)
    factor = _psd_factor(cov)

    return FeasibilityPredictor(
        n_thresholds=int(n_t),
        n_ref=int(n_ref),
        delta=delta_val,
        mean_a=mean_a,
        mean_err=mean_err,
        mean_y=mean_y,
        mean_cost=mean_cost,
        mean_k8=mean_k8,
        cov_matrix=cov,
        cov_factor=factor,
    )


def _draw_latent_means(
    predictor: FeasibilityPredictor,
    sample_size: int,
    n_mc: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample ``n_mc`` correlated sample-mean vectors ``(a_bar, e_bar, c_bar, k8_bar)``."""
    t = predictor.n_thresholds
    rank = predictor.cov_factor.shape[1]
    z = rng.standard_normal(size=(n_mc, rank))
    delta_mu = (z @ predictor.cov_factor.T) / math.sqrt(float(sample_size))

    a_bar = predictor.mean_a[None, :] + delta_mu[:, :t]
    e_bar = predictor.mean_err[None, :] + delta_mu[:, t : 2 * t]
    c_bar = np.maximum(0.0, predictor.mean_cost[None, :] + delta_mu[:, 2 * t : 3 * t])
    k8_bar = np.maximum(1e-12, predictor.mean_k8 + delta_mu[:, 3 * t])
    return a_bar, e_bar, c_bar, k8_bar


def predict_arm_feasibility_ex_ante(
    predictor: FeasibilityPredictor,
    *,
    n_cal: int,
    alpha: float = 0.15,
    n_hypotheses: int = 320,
    budget_frac: float | None = 0.65,
    n_mc_latent: int = 4000,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Predict finite-sample LTT feasibility probability decomposing risk-only, budget-only, and joint."""
    n_cal_i = _require_strict_int(n_cal, "n_cal", min_value=2)
    n_hyp_i = _require_strict_int(n_hypotheses, "n_hypotheses", min_value=1)
    n_mc_i = _require_strict_int(n_mc_latent, "n_mc_latent", min_value=10)
    alpha_val = _require_finite_real(alpha, "alpha")
    if not (0.0 < alpha_val < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha_val}")
    bfrac_val: float | None = None
    if budget_frac is not None:
        bfrac_val = _require_finite_real(budget_frac, "budget_frac")
        if bfrac_val <= 0.0:
            raise ValueError(f"budget_frac must be > 0, got {bfrac_val}")

    lut = precompute_max_allowed_errors(n_cal_i, alpha_val, n_hyp_i, delta=predictor.delta)
    rng = np.random.default_rng(int(seed))
    a_bar, e_bar, c_bar, k8_bar = _draw_latent_means(predictor, n_cal_i, n_mc_i, rng)

    n_a = np.rint(np.clip(float(n_cal_i) * a_bar, 0.0, float(n_cal_i))).astype(np.int32)
    n_e = np.rint(np.clip(float(n_cal_i) * e_bar, 0.0, n_a.astype(np.float64))).astype(np.int32)
    n_y = n_a - n_e

    allowed = lut[n_a]
    risk_ok = (n_a > 0) & (n_e <= allowed)

    if bfrac_val is None:
        budget_ok = np.ones_like(risk_ok, dtype=bool)
        cost_excess = np.zeros_like(c_bar, dtype=np.float64)
    else:
        cost_excess = c_bar - bfrac_val * k8_bar[:, None]
        budget_ok = cost_excess <= 1e-11

    joint_ok = risk_ok & budget_ok
    any_risk = np.any(risk_ok, axis=1)
    any_budget = np.any(budget_ok, axis=1)
    any_joint = np.any(joint_ok, axis=1)

    p_risk = float(np.mean(any_risk))
    p_budget = float(np.mean(any_budget))
    p_joint = float(np.mean(any_joint))
    p_indep = p_risk * p_budget

    # Simulate exact LTT selector outcome on feasible draws
    max_acc = np.where(joint_ok, n_a, -1).max(axis=1)
    elig = joint_ok & (n_a == max_acc[:, None])
    chosen_idx = np.where(elig, c_bar, np.inf).argmin(axis=1)
    rows = np.arange(n_mc_i)
    feas_rows = rows[any_joint]
    if feas_rows.size > 0:
        sel_t = chosen_idx[feas_rows]
        exp_c100 = float(np.mean(100.0 * n_y[feas_rows, sel_t] / float(n_cal_i)))
        exp_frac = float(np.mean(c_bar[feas_rows, sel_t] / k8_bar[feas_rows]))
    else:
        exp_c100 = None
        exp_frac = None

    if p_joint >= 0.90:
        bottleneck = "feasible"
    elif p_risk < p_budget - 0.05:
        bottleneck = "risk_bound"
    elif p_budget < p_risk - 0.05:
        bottleneck = "budget_cap"
    else:
        bottleneck = "joint_tradeoff"

    err_excess_mean = np.mean(
        np.where(n_a > 0, (n_e - np.maximum(0, allowed)).astype(np.float64), float(n_cal_i)),
        axis=0,
    )

    return {
        "n_cal": n_cal_i,
        "alpha": alpha_val,
        "n_hypotheses": n_hyp_i,
        "budget_frac": bfrac_val,
        "delta": predictor.delta,
        "n_mc_latent": n_mc_i,
        "p_risk_only_feasible": p_risk,
        "p_budget_only_feasible": p_budget,
        "p_joint_feasible": p_joint,
        "p_independent_product_approx": p_indep,
        "correlation_gap": p_joint - p_indep,
        "mean_active_feasible_thresholds": float(np.mean(np.sum(joint_ok, axis=1))),
        "expected_c100_given_feasible": exp_c100,
        "expected_frac_k8_given_feasible": exp_frac,
        "bottleneck": bottleneck,
        "per_tau_p_risk": np.mean(risk_ok, axis=0).tolist(),
        "per_tau_p_budget": np.mean(budget_ok, axis=0).tolist(),
        "per_tau_p_joint": np.mean(joint_ok, axis=0).tolist(),
        "per_tau_mean_err_excess": err_excess_mean.tolist(),
        "per_tau_mean_cost_excess": np.mean(cost_excess, axis=0).tolist(),
    }


def predict_lossless_feasibility_shift(
    base_predictor: FeasibilityPredictor,
    cost_delta_by_tau: Sequence[float] | np.ndarray,
    *,
    n_cal: int = 355,
    alpha: float = 0.15,
    n_hypotheses: int = 320,
    budget_frac: float | None = 0.65,
    n_mc_latent: int = 4000,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Forecast how lossless per-threshold savings ``Delta C_t`` shift ``P_feas`` at identical risk."""
    delta_c = np.asarray(cost_delta_by_tau, dtype=np.float64)
    if delta_c.shape != (base_predictor.n_thresholds,):
        raise ValueError(
            f"cost_delta_by_tau shape {delta_c.shape} != ({base_predictor.n_thresholds},)"
        )
    if not np.all(np.isfinite(delta_c)):
        raise ValueError("cost_delta_by_tau must be finite")

    new_mean_cost = np.maximum(0.0, base_predictor.mean_cost - delta_c)
    shifted_predictor = base_predictor.with_mean_cost(new_mean_cost)

    base_pred = predict_arm_feasibility_ex_ante(
        base_predictor,
        n_cal=n_cal,
        alpha=alpha,
        n_hypotheses=n_hypotheses,
        budget_frac=budget_frac,
        n_mc_latent=n_mc_latent,
        seed=seed,
    )
    shifted_pred = predict_arm_feasibility_ex_ante(
        shifted_predictor,
        n_cal=n_cal,
        alpha=alpha,
        n_hypotheses=n_hypotheses,
        budget_frac=budget_frac,
        n_mc_latent=n_mc_latent,
        seed=seed,
    )
    return {
        "base": base_pred,
        "shifted": shifted_pred,
        "delta_p_risk_only": shifted_pred["p_risk_only_feasible"] - base_pred["p_risk_only_feasible"],
        "delta_p_budget_only": shifted_pred["p_budget_only_feasible"] - base_pred["p_budget_only_feasible"],
        "delta_p_joint_feasible": shifted_pred["p_joint_feasible"] - base_pred["p_joint_feasible"],
        "mean_cost_delta": float(np.mean(delta_c)),
    }


def predict_b_star_holdout_probability(
    predictor: FeasibilityPredictor,
    *,
    n_cal: int,
    n_eval: int,
    alpha: float = 0.15,
    gamma: float = 80.0,
    n_hypotheses: int = 320,
    n_mc_latent: int = 4000,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Predict both Cal ``B*`` feasibility and Eval holdout joint success probability."""
    n_cal_i = _require_strict_int(n_cal, "n_cal", min_value=2)
    n_eval_i = _require_strict_int(n_eval, "n_eval", min_value=2)
    n_hyp_i = _require_strict_int(n_hypotheses, "n_hypotheses", min_value=1)
    n_mc_i = _require_strict_int(n_mc_latent, "n_mc_latent", min_value=10)
    alpha_val = _require_finite_real(alpha, "alpha")
    gamma_val = _require_finite_real(gamma, "gamma")
    if not (0.0 < alpha_val < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha_val}")
    if not (0.0 <= gamma_val <= 100.0):
        raise ValueError(f"gamma must be in [0, 100], got {gamma_val}")

    lut = precompute_max_allowed_errors(n_cal_i, alpha_val, n_hyp_i, delta=predictor.delta)
    rng = np.random.default_rng(int(seed))

    ca, ce, cc, ck8 = _draw_latent_means(predictor, n_cal_i, n_mc_i, rng)
    ea, ee, ec, ek8 = _draw_latent_means(predictor, n_eval_i, n_mc_i, rng)

    na_c = np.rint(np.clip(float(n_cal_i) * ca, 0.0, float(n_cal_i))).astype(np.int32)
    ne_c = np.rint(np.clip(float(n_cal_i) * ce, 0.0, na_c.astype(np.float64))).astype(np.int32)
    ny_c = na_c - ne_c
    cal_c100 = 100.0 * ny_c.astype(np.float64) / float(n_cal_i)

    risk_ok_c = (na_c > 0) & (ne_c <= lut[na_c])
    target_ok_c = cal_c100 >= gamma_val - 1e-12
    elig_c = risk_ok_c & target_ok_c

    any_risk_c = np.any(risk_ok_c, axis=1)
    cal_feas = np.any(elig_c, axis=1)

    b_star_idx = np.where(elig_c, cc, np.inf).argmin(axis=1)
    rows = np.arange(n_mc_i)
    feas_rows = rows[cal_feas]

    if feas_rows.size == 0:
        return {
            "n_cal": n_cal_i,
            "n_eval": n_eval_i,
            "alpha": alpha_val,
            "gamma": gamma_val,
            "n_hypotheses": n_hyp_i,
            "n_mc_latent": n_mc_i,
            "p_cal_risk_only_feasible": float(np.mean(any_risk_c)),
            "p_cal_b_star_feasible": 0.0,
            "p_eval_joint_ok": 0.0,
            "p_eval_alpha_gamma_ok": 0.0,
            "p_eval_joint_ok_given_cal_feasible": None,
            "p_eval_meets_alpha_given_cal_feasible": None,
            "p_eval_meets_gamma_given_cal_feasible": None,
            "p_eval_budget_le_cal_given_cal_feasible": None,
            "pred_cal_frac_median": None,
            "pred_cal_frac_iqr": None,
            "pred_cal_frac_ci90": None,
            "pred_eval_frac_median": None,
            "failure_breakdown": {
                "p_cal_risk_uncertified": float(np.mean(~any_risk_c)),
                "p_cal_c100_below_gamma": float(np.mean(any_risk_c & (~cal_feas))),
            },
        }

    sel_t = b_star_idx[feas_rows]
    cal_frac_sel = cc[feas_rows, sel_t] / ck8[feas_rows]

    na_e = np.rint(np.clip(float(n_eval_i) * ea[feas_rows, sel_t], 0.0, float(n_eval_i))).astype(np.int32)
    ne_e = np.rint(np.clip(float(n_eval_i) * ee[feas_rows, sel_t], 0.0, na_e.astype(np.float64))).astype(np.int32)
    ny_e = na_e - ne_e
    ev_c100 = 100.0 * ny_e.astype(np.float64) / float(n_eval_i)
    ev_frac_sel = ec[feas_rows, sel_t] / ek8[feas_rows]

    ev_risk_ok = (na_e > 0) & (ne_e.astype(np.float64) <= alpha_val * na_e.astype(np.float64) + 1e-12)
    ev_gamma_ok = ev_c100 >= gamma_val - 1e-12
    ev_budget_ok = ev_frac_sel <= cal_frac_sel + 1e-6
    ev_ag_ok = ev_risk_ok & ev_gamma_ok
    ev_joint_ok = ev_ag_ok & ev_budget_ok

    return {
        "n_cal": n_cal_i,
        "n_eval": n_eval_i,
        "alpha": alpha_val,
        "gamma": gamma_val,
        "n_hypotheses": n_hyp_i,
        "n_mc_latent": n_mc_i,
        "p_cal_risk_only_feasible": float(np.mean(any_risk_c)),
        "p_cal_b_star_feasible": float(np.mean(cal_feas)),
        "p_eval_joint_ok": float(np.sum(ev_joint_ok)) / float(n_mc_i),
        "p_eval_alpha_gamma_ok": float(np.sum(ev_ag_ok)) / float(n_mc_i),
        "p_eval_joint_ok_given_cal_feasible": float(np.mean(ev_joint_ok)),
        "p_eval_meets_alpha_given_cal_feasible": float(np.mean(ev_risk_ok)),
        "p_eval_meets_gamma_given_cal_feasible": float(np.mean(ev_gamma_ok)),
        "p_eval_budget_le_cal_given_cal_feasible": float(np.mean(ev_budget_ok)),
        "pred_cal_frac_median": float(np.median(cal_frac_sel)),
        "pred_cal_frac_iqr": [float(x) for x in np.percentile(cal_frac_sel, [25, 75])],
        "pred_cal_frac_ci90": [float(x) for x in np.percentile(cal_frac_sel, [5, 95])],
        "pred_eval_frac_median": float(np.median(ev_frac_sel)),
        "failure_breakdown": {
            "p_cal_risk_uncertified": float(np.mean(~any_risk_c)),
            "p_cal_c100_below_gamma": float(np.mean(any_risk_c & (~cal_feas))),
        },
    }


def compute_min_answered_for_errors(
    *,
    alpha: float = 0.15,
    delta: float = LTT_DELTA,
    n_hypotheses: int = 320,
    max_errors: int = 3,
    max_scan_n: int = 2000,
) -> dict[int, int]:
    """Return exact minimum answered count ``n`` needed to certify ``e in 0..max_errors`` errors."""
    alpha_val = _require_finite_real(alpha, "alpha")
    delta_val = _require_finite_real(delta, "delta")
    n_hyp_i = _require_strict_int(n_hypotheses, "n_hypotheses", min_value=1)
    max_err_i = _require_strict_int(max_errors, "max_errors", min_value=0)
    apt = round(max(1e-9, delta_val / float(n_hyp_i)), 12)
    out: dict[int, int] = {}
    for e in range(max_err_i + 1):
        found = None
        for n in range(max(1, e + 1), max_scan_n + 1):
            if clopper_pearson_upper(e, n, apt) <= alpha_val + 1e-15:
                found = n
                break
        if found is None:
            raise ValueError(f"Could not certify e={e} errors within n <= {max_scan_n}")
        out[e] = int(found)
    return out


def make_three_way_group_split(
    gids: Sequence[str],
    seed: int,
    *,
    ratios: tuple[float, float, float] = (211.0 / 711.0, 250.0 / 711.0, 250.0 / 711.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically partition unique GIDs into strictly disjoint ``(ref_idx, cal_idx, eval_idx)``."""
    n_total = len(gids)
    if n_total < 3:
        raise ValueError(f"Need at least 3 items for 3-way split, got {n_total}")
    if len(ratios) != 3 or any(r <= 0.0 for r in ratios):
        raise ValueError(f"ratios must have 3 positive entries, got {ratios}")
    r_sum = float(sum(ratios))
    r_norm = [float(r) / r_sum for r in ratios]

    by_gid: dict[str, list[int]] = {}
    for idx, g in enumerate(gids):
        by_gid.setdefault(str(g), []).append(idx)
    uniq_gids = sorted(by_gid.keys())
    if len(uniq_gids) < 3:
        raise ValueError(f"Need at least 3 unique GIDs for 3-way split, got {len(uniq_gids)}")

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(uniq_gids))
    shuffled = [uniq_gids[int(i)] for i in perm]

    n_g = len(shuffled)
    n_ref_g = max(1, min(n_g - 2, round(r_norm[0] * n_g)))
    n_cal_g = max(1, min(n_g - n_ref_g - 1, round(r_norm[1] * n_g)))

    ref_g = set(shuffled[:n_ref_g])
    cal_g = set(shuffled[n_ref_g : n_ref_g + n_cal_g])
    ev_g = set(shuffled[n_ref_g + n_cal_g :])
    if (ref_g & cal_g) or (ref_g & ev_g) or (cal_g & ev_g) or not ev_g:
        raise AssertionError("Three-way GID partition invariant violated")

    ref_idx = np.asarray(sorted(i for g in ref_g for i in by_gid[g]), dtype=np.int64)
    cal_idx = np.asarray(sorted(i for g in cal_g for i in by_gid[g]), dtype=np.int64)
    ev_idx = np.asarray(sorted(i for g in ev_g for i in by_gid[g]), dtype=np.int64)

    s_ref, s_cal, s_ev = set(ref_idx.tolist()), set(cal_idx.tolist()), set(ev_idx.tolist())
    if (s_ref & s_cal) or (s_ref & s_ev) or (s_cal & s_ev) or len(s_ref | s_cal | s_ev) != n_total:
        raise AssertionError("Three-way index partition invariant violated")
    return ref_idx, cal_idx, ev_idx


def predict_fixed_cap_three_way_eval(
    predictor: FeasibilityPredictor,
    *,
    n_cal: int,
    n_eval: int,
    alpha: float = 0.15,
    n_hypotheses: int = 320,
    budget_frac: float = 0.65,
    n_mc_latent: int = 4000,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Predict fixed-cap Cal feasibility, chosen budget fraction, and Eval joint pass probability."""
    n_cal_i = _require_strict_int(n_cal, "n_cal", min_value=2)
    n_eval_i = _require_strict_int(n_eval, "n_eval", min_value=2)
    n_hyp_i = _require_strict_int(n_hypotheses, "n_hypotheses", min_value=1)
    n_mc_i = _require_strict_int(n_mc_latent, "n_mc_latent", min_value=10)
    alpha_val = _require_finite_real(alpha, "alpha")
    bfrac_val = _require_finite_real(budget_frac, "budget_frac")

    lut = precompute_max_allowed_errors(n_cal_i, alpha_val, n_hyp_i, delta=predictor.delta)
    rng = np.random.default_rng(int(seed))
    ca, ce, cc, ck8 = _draw_latent_means(predictor, n_cal_i, n_mc_i, rng)
    ea, ee, ec, ek8 = _draw_latent_means(predictor, n_eval_i, n_mc_i, rng)

    na_c = np.rint(np.clip(float(n_cal_i) * ca, 0.0, float(n_cal_i))).astype(np.int32)
    ne_c = np.rint(np.clip(float(n_cal_i) * ce, 0.0, na_c.astype(np.float64))).astype(np.int32)
    risk_ok_c = (na_c > 0) & (ne_c <= lut[na_c])
    bud_ok_c = cc <= bfrac_val * ck8[:, None] + 1e-11
    joint_ok_c = risk_ok_c & bud_ok_c
    cal_feas = np.any(joint_ok_c, axis=1)

    max_acc = np.where(joint_ok_c, na_c, -1).max(axis=1)
    elig = joint_ok_c & (na_c == max_acc[:, None])
    sel_t_all = np.where(elig, cc, np.inf).argmin(axis=1)

    feas_rows = np.flatnonzero(cal_feas)
    if feas_rows.size == 0:
        return {
            "n_cal": n_cal_i,
            "n_eval": n_eval_i,
            "budget_frac": bfrac_val,
            "p_cal_feasible": 0.0,
            "p_eval_joint_ok": 0.0,
            "p_eval_joint_ok_given_cal_feasible": None,
            "p_eval_risk_ok_given_cal_feasible": None,
            "p_eval_budget_ok_given_cal_feasible": None,
            "pred_cal_frac_median": None,
            "pred_cal_frac_iqr": None,
            "pred_cal_frac_ci90": None,
            "pred_eval_frac_median": None,
        }

    sel_t = sel_t_all[feas_rows]
    cal_frac_sel = cc[feas_rows, sel_t] / ck8[feas_rows]

    na_e = np.rint(np.clip(float(n_eval_i) * ea[feas_rows, sel_t], 0.0, float(n_eval_i))).astype(np.int32)
    ne_e = np.rint(np.clip(float(n_eval_i) * ee[feas_rows, sel_t], 0.0, na_e.astype(np.float64))).astype(np.int32)
    ev_frac_sel = ec[feas_rows, sel_t] / ek8[feas_rows]

    ev_pos = na_e > 0
    ev_risk = ev_pos & (ne_e.astype(np.float64) <= alpha_val * na_e.astype(np.float64) + 1e-12)
    ev_bud = ev_pos & (ev_frac_sel <= bfrac_val + 1e-6)
    ev_joint = ev_risk & ev_bud

    return {
        "n_cal": n_cal_i,
        "n_eval": n_eval_i,
        "budget_frac": bfrac_val,
        "p_cal_feasible": float(np.mean(cal_feas)),
        "p_eval_joint_ok": float(np.sum(ev_joint)) / float(n_mc_i),
        "p_eval_joint_ok_given_cal_feasible": float(np.mean(ev_joint)),
        "p_eval_risk_ok_given_cal_feasible": float(np.mean(ev_risk)),
        "p_eval_budget_ok_given_cal_feasible": float(np.mean(ev_bud)),
        "pred_cal_frac_median": float(np.median(cal_frac_sel)),
        "pred_cal_frac_iqr": [float(x) for x in np.percentile(cal_frac_sel, [25, 75])],
        "pred_cal_frac_ci90": [float(x) for x in np.percentile(cal_frac_sel, [5, 95])],
        "pred_eval_frac_median": float(np.median(ev_frac_sel)),
    }
