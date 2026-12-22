"""Minimum feasible budget phase diagram B*(Pi, alpha, gamma) and infeasibility analysis (WP19 E5)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .certification import LTT_DELTA, clopper_pearson_upper


def compute_min_feasible_budget_point(
    arm: Mapping[str, Any],
    full_k8_vec: np.ndarray,
    cal_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    alpha: float = 0.15,
    gamma: float = 80.0,
    budget_fracs: Sequence[float | None] = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, None),
    n_hypotheses: int = 320,
    delta: float = LTT_DELTA,
    cost_key: str = "tok",
) -> dict[str, Any]:
    """Compute Issue #87 §4 minimum feasible budget ``B*(Pi, alpha, gamma)`` on Cal and verify on Eval.

    On ``Cal``, filters all threshold indices satisfying:
      1. positive Cal coverage (``na_cal > 0``)
      2. selective risk Clopper-Pearson UCB at ``delta / n_hypotheses <= alpha``
      3. Cal ``C100 >= gamma``
    Among all passing candidates, selects lowest Cal mean cost (ties broken by lowest index),
    and evaluates ONLY that Cal-locked threshold on ``Eval`` without backfilling ``0.0`` cost
    on infeasible points.
    """
    acc = np.asarray(arm["acc"], dtype=bool)
    corr = np.asarray(arm["corr"], dtype=bool)
    cost = np.asarray(arm[cost_key], dtype=np.float64)
    k8 = np.asarray(full_k8_vec, dtype=np.float64)

    n_cal = len(cal_idx)
    n_eval = len(eval_idx)
    apt = round(max(1e-9, float(delta) / max(1, int(n_hypotheses))), 12)

    acc_c = acc[:, cal_idx]
    corr_c = corr[:, cal_idx]
    cost_c = cost[:, cal_idx]
    na_c = np.sum(acc_c, axis=1)
    ny_c = np.sum(acc_c & corr_c, axis=1)
    ne_c = na_c - ny_c
    cal_c100 = 100.0 * ny_c / float(max(1, n_cal))
    cal_mean_cost = np.mean(cost_c, axis=1)
    ucb_c = np.asarray(
        [clopper_pearson_upper(int(ne), int(na), apt) if na > 0 else 1.0 for ne, na in zip(ne_c, na_c, strict=True)],
        dtype=np.float64,
    )

    risk_ok = (na_c > 0) & (ucb_c <= float(alpha))
    target_ok = cal_c100 >= float(gamma) - 1e-12
    uncapped_elig = risk_ok & target_ok

    if not np.any(risk_ok):
        b_star_reason = "risk_uncertified"
        b_star_idx = -1
    elif not np.any(uncapped_elig):
        b_star_reason = "c100_below_gamma_cal"
        b_star_idx = -1
    else:
        elig_ids = np.flatnonzero(uncapped_elig).tolist()
        b_star_idx = min(elig_ids, key=lambda idx: (float(cal_mean_cost[idx]), int(idx)))
        b_star_reason = "feasible"

    cal_k8_mean = max(1e-12, float(np.mean(k8[cal_idx])))
    eval_k8_mean = max(1e-12, float(np.mean(k8[eval_idx])))

    if b_star_idx >= 0:
        ev_acc = acc[b_star_idx, eval_idx]
        ev_corr = corr[b_star_idx, eval_idx]
        ev_cost = cost[b_star_idx, eval_idx]
        n_ev_acc = int(np.sum(ev_acc))
        n_ev_y = int(np.sum(ev_acc & ev_corr))
        ev_c100 = 100.0 * n_ev_y / float(max(1, n_eval))
        ev_risk = float((n_ev_acc - n_ev_y) / n_ev_acc) if n_ev_acc > 0 else None
        ev_mean_cost = float(np.mean(ev_cost))
        cal_frac_k8 = float(cal_mean_cost[b_star_idx] / cal_k8_mean)
        ev_frac_k8 = float(ev_mean_cost / eval_k8_mean)
        ev_meets_gamma = bool(ev_c100 >= float(gamma) - 1e-12)
        ev_meets_alpha = bool(ev_risk is not None and ev_risk <= float(alpha) + 1e-12)
        ev_joint_ok = bool(ev_meets_alpha and ev_meets_gamma and (ev_frac_k8 <= cal_frac_k8 + 1e-6))
        b_star = {
            "feasible": True,
            "reason": "feasible",
            "chosen_idx": int(b_star_idx),
            "cal_mean_cost": float(cal_mean_cost[b_star_idx]),
            "cal_frac_k8": cal_frac_k8,
            "cal_c100": float(cal_c100[b_star_idx]),
            "eval_mean_cost": ev_mean_cost,
            "eval_frac_k8": ev_frac_k8,
            "eval_c100": float(ev_c100),
            "eval_risk": ev_risk,
            "eval_meets_gamma": ev_meets_gamma,
            "eval_meets_alpha": ev_meets_alpha,
            "eval_joint_ok": ev_joint_ok,
        }
    else:
        b_star = {
            "feasible": False,
            "reason": b_star_reason,
            "chosen_idx": -1,
            "cal_mean_cost": None,
            "cal_frac_k8": None,
            "cal_c100": None,
            "eval_mean_cost": None,
            "eval_frac_k8": None,
            "eval_c100": 0.0,
            "eval_risk": None,
            "eval_meets_gamma": False,
            "eval_meets_alpha": False,
            "eval_joint_ok": False,
        }

    # Budget-cap feasibility sweep (checking budget_fracs)
    cap_curve: dict[str, dict[str, Any]] = {}
    for bfrac in budget_fracs:
        key = "uncapped" if bfrac is None else f"{float(bfrac):.2f}x"
        if bfrac is None:
            elig_b = uncapped_elig
            b_cap_cal = None
            b_cap_eval = None
        else:
            b_cap_cal = float(bfrac) * cal_k8_mean
            b_cap_eval = float(bfrac) * eval_k8_mean
            elig_b = uncapped_elig & (cal_mean_cost <= b_cap_cal + 1e-9)

        if not np.any(risk_ok):
            reason = "risk_uncertified"
            c_idx = -1
        elif not np.any(uncapped_elig):
            reason = "c100_below_gamma_cal"
            c_idx = -1
        elif not np.any(elig_b):
            reason = "budget_exceeded_cal"
            c_idx = -1
        else:
            elig_ids = np.flatnonzero(elig_b).tolist()
            c_idx = max(elig_ids, key=lambda idx: (int(ny_c[idx]), -float(cal_mean_cost[idx]), -int(idx)))
            reason = "feasible"

        if c_idx < 0:
            cap_curve[key] = {
                "feasible": False,
                "reason": reason,
                "eval_c100": 0.0,
                "eval_mean_cost": None,
            }
        else:
            ev_acc = acc[c_idx, eval_idx]
            ev_corr = corr[c_idx, eval_idx]
            ev_cost = cost[c_idx, eval_idx]
            n_ev_acc = int(np.sum(ev_acc))
            ev_c = 100.0 * int(np.sum(ev_acc & ev_corr)) / float(max(1, n_eval))
            ev_m = float(np.mean(ev_cost))
            if n_ev_acc == 0:
                ev_reason = "zero_coverage"
                ev_feas = False
            elif b_cap_eval is not None and ev_m > b_cap_eval + 1e-6:
                ev_reason = "budget_exceeded_eval"
                ev_feas = False
            elif ev_c < float(gamma) - 1e-12:
                ev_reason = "c100_below_gamma_eval"
                ev_feas = True  # Cal was feasible, Eval fell below target gamma
            else:
                ev_reason = "feasible"
                ev_feas = True
            cap_curve[key] = {
                "feasible": ev_feas,
                "reason": ev_reason,
                "eval_c100": float(ev_c),
                "eval_mean_cost": ev_m,
            }

    return {"b_star": b_star, "cap_curve": cap_curve}


def compute_pooled_min_feasible_budget(
    arms_map: Mapping[str, Mapping[str, Any]],
    full_k8_vec: np.ndarray,
    cal_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    alpha: float = 0.15,
    gamma: float = 80.0,
    n_hypotheses: int = 320,
    delta: float = LTT_DELTA,
    cost_key: str = "tok",
) -> dict[str, Any]:
    """Compute ``B*(Pi_pool, alpha, gamma)`` over the union of frozen candidate arms."""
    best: dict[str, Any] | None = None
    best_arm_name: str | None = None
    for name, arm in arms_map.items():
        pt = compute_min_feasible_budget_point(
            arm,
            full_k8_vec,
            cal_idx,
            eval_idx,
            alpha=alpha,
            gamma=gamma,
            budget_fracs=(None,),
            n_hypotheses=n_hypotheses,
            delta=delta,
            cost_key=cost_key,
        )["b_star"]
        if not pt["feasible"]:
            continue
        if best is None or (pt["cal_mean_cost"], name) < (best["cal_mean_cost"], best_arm_name or ""):
            best = pt
            best_arm_name = name
    if best is None:
        return {"feasible": False, "chosen_arm": None, "reason": "no_arm_in_pool_feasible", "eval_joint_ok": False}
    return {"feasible": True, "chosen_arm": best_arm_name, **best}
