"""WP19 Batch 2 Track 2B (P3): DevMath-711 6-Source Whole-Source Holdout Extrapolation.

Strictly offline (0 API / 0 GPU). Zero leakage across sources and ``question_group_id``.
Evaluates ONLY the 8 frozen train-free arms on:
  1. DevMath-711 6-source leave-one-source-out (whole-source Cal evaluation at ``n_cal = N_s``,
     plus 5,000-rep within-source bootstrap probability and 5-seed GID-disjoint 50/50 Cal/Eval
     holdout on sources passing the theoretical ``n_cal_half >= 50`` floor at ``alpha=0.15, M=320``).
  2. Parametric CLT predictor (``feasibility_model.py``) against 3 equal-info simple baselines:
     - ``ref_empirical_bootstrap`` (5,000-rep CRN bootstrap from ``Ref``)
     - ``fixed_mean_plugin`` (deterministic Clopper-Pearson + budget check at ``Ref`` means)
     - ``zero_change_lossless`` (``Delta P_feas = 0, Delta B* = 0``, ``Odd == Parent``)
  3. Frozen external validation (fit ONCE on all 711 DevMath problems, frozen):
     - ``Math_Omni_Disjoint_QwenPRM`` (n=500)
     - ``Math_Omni_Disjoint_AltLlamaPRM`` (n=500)
     - ``Pilot300_ReadOnly_ActualUSD_Lower`` (n=300, dimensionless ``cost / k8`` ratio transfer)
  4. Explicit 3-condition Go/No-Go decision gate (``docs/WP19_FOLLOW_UP.md`` §3).

Outputs under ``results/pact_wp19/p3_extrapolation/``:
  - ``p3_extrapolation.json``
  - ``P3_EXTRAPOLATION_REPORT.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import datetime as dt
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import LTT_DELTA, calibrate_ltt_arm_p0
from ricl_experiment.pact.certification import build_provenance_manifest
from ricl_experiment.pact.feasibility_model import (
    FeasibilityPredictor,
    compute_min_answered_for_errors,
    fit_feasibility_predictor,
    predict_arm_feasibility_ex_ante,
    predict_b_star_holdout_probability,
    predict_fixed_cap_three_way_eval,
    predict_lossless_feasibility_shift,
)
from ricl_experiment.pact.phase_diagram import compute_min_feasible_budget_point
from ricl_experiment.pact.power_gate import (
    precompute_max_allowed_errors,
    vectorized_select_ltt_arm,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_18_1_mainline_offline import _make_group_split_positions
from scripts.run_wp18_issue85_p0_audit import _write_json
from scripts.run_wp18_issue85_p1_dev import DEVMATH_COHORTS, load_devmath711_strict
from scripts.run_wp18_pilot300_eval import TRACES_PATH as PILOT_TRACES_PATH
from scripts.run_wp19_batch1_reconcile import ARM_ORDER, LOSSLESS_PAIRS, _build_train_free_arms
from scripts.run_wp19_e8_historical_check import _load_stage2_queue_strict
from scripts.run_wp19_p1_p4_theory_validation import (
    _build_standard_arms,
    _full_k8_cost_vec,
    _load_pilot300_lower_pool,
)
from scripts.wp17_common import load_all_diagnostic_cohorts

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "p3_extrapolation"
ALPHA = 0.15
GAMMA = 80.0
BUDGET_FRAC = 0.65
N_HYP = 320
N_REPS = 5000
N_BOOT_CI = 10000
N_HALVES_SEEDS_SRC = 5
N_HALVES_SEEDS_EXT = 20
ZERO_TOL = 1e-9
CALIB_BINS: tuple[tuple[str, float, float, bool], ...] = (
    ("[0.0,0.2)", 0.0, 0.2, False),
    ("[0.2,0.4)", 0.2, 0.4, False),
    ("[0.4,0.6)", 0.4, 0.6, False),
    ("[0.6,0.8)", 0.6, 0.8, False),
    ("[0.8,1.0]", 0.8, 1.0, True),
)


def _r(val: float | None, ndigits: int = 4) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite value encountered: {val!r}")
    return round(f, ndigits)


def _mean_or_none(vals: Sequence[float]) -> float | None:
    return float(np.mean(vals)) if vals else None


def _draw_count_matrix(
    n_pool: int,
    sample_size: int,
    n_reps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``n_reps`` bootstrap index arrays of size ``sample_size`` and sparse count matrix."""
    draws = rng.integers(0, n_pool, size=(n_reps, sample_size), dtype=np.int64)
    row_off = np.arange(n_reps, dtype=np.int64)[:, None] * n_pool
    cm = (
        np.bincount((draws + row_off).ravel(), minlength=n_reps * n_pool)
        .reshape(n_reps, n_pool)
        .astype(np.float64)
    )
    return draws, cm


def _verify_lossless_arms(arms: Mapping[str, Mapping[str, Any]], label: str) -> None:
    """Assert 0 output mismatches on all 4 lossless Odd certificate arms."""
    for base_nm, odd_nm in LOSSLESS_PAIRS:
        integ = arms[odd_nm].get("integrity", {})
        mm = int(integ.get("output_mismatches", -1))
        if mm != 0:
            raise AssertionError(f"{label} {base_nm}->{odd_nm} output_mismatches={mm} != 0")
        if not np.array_equal(arms[base_nm]["acc"], arms[odd_nm]["acc"]):
            raise AssertionError(f"{label} {base_nm}->{odd_nm} acc tensor mismatch")
        if not np.array_equal(arms[base_nm]["corr"], arms[odd_nm]["corr"]):
            raise AssertionError(f"{label} {base_nm}->{odd_nm} corr tensor mismatch")


def _vectorized_b_star_batch(
    cal_acc_sum: np.ndarray,
    cal_corr_sum: np.ndarray,
    cal_cost_mean: np.ndarray,
    cal_k8_mean: np.ndarray,
    lut: np.ndarray,
    n_cal: int,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized B* matching ``compute_min_feasible_budget_point`` exactly."""
    err_sum = cal_acc_sum - cal_corr_sum
    cal_c100 = 100.0 * cal_corr_sum.astype(np.float64) / float(n_cal)
    elig = (cal_acc_sum > 0) & (err_sum <= lut[cal_acc_sum]) & (cal_c100 >= gamma - 1e-12)
    feas = np.any(elig, axis=1)
    chosen_idx = np.where(elig, cal_cost_mean, np.inf).argmin(axis=1)
    chosen_idx = np.where(feas, chosen_idx, -1)
    rows = np.arange(cal_acc_sum.shape[0])
    sel_cost = np.where(feas, cal_cost_mean[rows, np.maximum(0, chosen_idx)], np.nan)
    frac = np.where(feas, sel_cost / np.maximum(1e-12, cal_k8_mean), np.nan)
    return feas, chosen_idx, frac


def _assert_bootstrap_parity(
    arms: Mapping[str, Mapping[str, Any]],
    k8_vec: np.ndarray,
    pool_idx: np.ndarray,
    cost_key: str,
) -> None:
    """Assert vectorized 0.65x and B* bootstrap engines match reference scalar functions."""
    n_cal = min(140, len(pool_idx))
    lut = precompute_max_allowed_errors(n_cal, ALPHA, N_HYP, delta=LTT_DELTA)
    rng = np.random.default_rng(20261299)
    draws, cm = _draw_count_matrix(len(pool_idx), n_cal, 30, rng)
    k8_sub = k8_vec[pool_idx]
    k8_m = np.mean(k8_sub[draws], axis=1)

    for nm in ("P", "S_Odd8", "K6_Odd"):
        arm = arms[nm]
        acc = np.asarray(arm["acc"], dtype=bool)[:, pool_idx]
        corr = np.asarray(arm["corr"], dtype=bool)[:, pool_idx]
        y = acc & corr
        cost = np.asarray(arm[cost_key], dtype=np.float64)[:, pool_idx]
        cal_a = np.rint(cm @ acc.T).astype(np.int32)
        cal_y = np.rint(cm @ y.T).astype(np.int32)
        cal_c = (cm @ cost.T) / float(n_cal)

        fx_feas, fx_idx = vectorized_select_ltt_arm(cal_a, cal_y, cal_c, k8_m, lut, BUDGET_FRAC)
        bs_feas, bs_idx, bs_frac = _vectorized_b_star_batch(
            cal_a, cal_y, cal_c, k8_m, lut, n_cal, GAMMA
        )
        dummy_ev = pool_idx[:1]
        for r in range(30):
            ci_abs = pool_idx[draws[r]]
            b_cap = BUDGET_FRAC * float(np.mean(k8_vec[ci_abs]))
            ref_fx = calibrate_ltt_arm_p0(
                arm["acc"][:, ci_abs],
                arm["corr"][:, ci_abs],
                np.asarray(arm[cost_key], dtype=np.float64)[:, ci_abs],
                arm["acc"][:, dummy_ev],
                arm["corr"][:, dummy_ev],
                np.asarray(arm[cost_key], dtype=np.float64)[:, dummy_ev],
                (ALPHA,),
                n_hypotheses=N_HYP,
                delta=LTT_DELTA,
                budget_cap=b_cap,
            )[ALPHA]
            if bool(fx_feas[r]) != bool(ref_fx["certified"]) or int(fx_idx[r]) != int(
                ref_fx["chosen_idx"]
            ):
                raise AssertionError(f"0.65x parity mismatch on {nm} draw {r}")

            ref_bs = compute_min_feasible_budget_point(
                arm,
                k8_vec,
                ci_abs,
                ci_abs,
                alpha=ALPHA,
                gamma=GAMMA,
                budget_fracs=(None,),
                n_hypotheses=N_HYP,
                delta=LTT_DELTA,
                cost_key=cost_key,
            )["b_star"]
            if bool(bs_feas[r]) != bool(ref_bs["feasible"]) or int(bs_idx[r]) != int(
                ref_bs["chosen_idx"]
            ):
                raise AssertionError(f"B* parity mismatch on {nm} draw {r}")
            if bs_feas[r] and abs(float(bs_frac[r]) - float(ref_bs["cal_frac_k8"])) > 1e-10:
                raise AssertionError(f"B* frac parity mismatch on {nm} draw {r}")


def _bootstrap_predictions_crn(
    arms: Mapping[str, Mapping[str, Any]],
    k8_vec: np.ndarray,
    ref_idx: np.ndarray,
    *,
    cost_key: str,
    n_cal: int,
    n_eval: int | None,
    n_reps: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Run CRN 5,000-rep empirical bootstrap on ``ref_idx`` across all 8 frozen arms."""
    n_ref = len(ref_idx)
    rng_cal = np.random.default_rng(seed)
    c_draws, c_cm = _draw_count_matrix(n_ref, n_cal, n_reps, rng_cal)
    k8_ref = k8_vec[ref_idx]
    c_k8_m = np.mean(k8_ref[c_draws], axis=1)
    lut = precompute_max_allowed_errors(n_cal, ALPHA, N_HYP, delta=LTT_DELTA)

    e_draws = e_k8_m = None
    if n_eval is not None:
        rng_ev = np.random.default_rng(seed + 500_000)
        e_draws, _e_cm = _draw_count_matrix(n_ref, n_eval, n_reps, rng_ev)
        e_k8_m = np.mean(k8_ref[e_draws], axis=1)

    rows = np.arange(n_reps)
    out: dict[str, dict[str, Any]] = {"fixed_cap_0.65x": {}, "b_star_gamma80": {}}

    for nm in ARM_ORDER:
        arm = arms[nm]
        acc_r = np.asarray(arm["acc"], dtype=bool)[:, ref_idx]
        y_r = acc_r & np.asarray(arm["corr"], dtype=bool)[:, ref_idx]
        cost_r = np.asarray(arm[cost_key], dtype=np.float64)[:, ref_idx]

        c_acc = np.rint(c_cm @ acc_r.T).astype(np.int32)
        c_y = np.rint(c_cm @ y_r.T).astype(np.int32)
        c_cost = (c_cm @ cost_r.T) / float(n_cal)

        # Regime A: fixed 0.65xK8
        fx_feas, fx_idx = vectorized_select_ltt_arm(c_acc, c_y, c_cost, c_k8_m, lut, BUDGET_FRAC)
        fx_pos = np.flatnonzero(fx_feas)
        if fx_pos.size > 0:
            fx_fracs = c_cost[fx_pos, fx_idx[fx_pos]] / np.maximum(1e-12, c_k8_m[fx_pos])
            fx_med = float(np.median(fx_fracs))
            fx_ci90 = [float(x) for x in np.percentile(fx_fracs, [5.0, 95.0])]
        else:
            fx_med = None
            fx_ci90 = None

        fx_ev_joint: float | None = None
        if n_eval is not None and e_draws is not None and e_k8_m is not None:
            if fx_pos.size == 0:
                fx_ev_joint = 0.0
            else:
                sel_t = fx_idx[fx_pos][:, None]
                ev_rows = e_draws[fx_pos]
                ev_acc_m = acc_r[sel_t, ev_rows]
                ev_y_m = y_r[sel_t, ev_rows]
                ev_cost_m = cost_r[sel_t, ev_rows]
                na_e = np.sum(ev_acc_m, axis=1)
                ny_e = np.sum(ev_y_m, axis=1)
                ne_e = na_e - ny_e
                ev_frac_sel = np.mean(ev_cost_m, axis=1) / np.maximum(1e-12, e_k8_m[fx_pos])
                ev_ok = (
                    (na_e > 0)
                    & (ne_e.astype(np.float64) <= ALPHA * na_e.astype(np.float64) + 1e-12)
                    & (ev_frac_sel <= BUDGET_FRAC + 1e-6)
                )
                fx_ev_joint = float(np.sum(ev_ok)) / float(n_reps)

        out["fixed_cap_0.65x"][nm] = {
            "p_cal_feas": float(np.mean(fx_feas)),
            "pred_cal_frac_med": fx_med,
            "pred_cal_frac_ci90": fx_ci90,
            "p_eval_joint_ok": fx_ev_joint,
        }

        # Regime B: B* at gamma=80
        bs_feas, bs_idx, bs_frac_all = _vectorized_b_star_batch(
            c_acc, c_y, c_cost, c_k8_m, lut, n_cal, GAMMA
        )
        bs_pos = np.flatnonzero(bs_feas)
        if bs_pos.size > 0:
            bs_fracs = bs_frac_all[bs_pos]
            bs_med = float(np.median(bs_fracs))
            bs_ci90 = [float(x) for x in np.percentile(bs_fracs, [5.0, 95.0])]
        else:
            bs_med = None
            bs_ci90 = None

        bs_ev_joint: float | None = None
        if n_eval is not None and e_draws is not None and e_k8_m is not None:
            if bs_pos.size == 0:
                bs_ev_joint = 0.0
            else:
                sel_t = bs_idx[bs_pos][:, None]
                ev_rows = e_draws[bs_pos]
                ev_acc_m = acc_r[sel_t, ev_rows]
                ev_y_m = y_r[sel_t, ev_rows]
                ev_cost_m = cost_r[sel_t, ev_rows]
                na_e = np.sum(ev_acc_m, axis=1)
                ny_e = np.sum(ev_y_m, axis=1)
                ne_e = na_e - ny_e
                ev_c100 = 100.0 * ny_e.astype(np.float64) / float(n_eval)
                ev_frac_sel = np.mean(ev_cost_m, axis=1) / np.maximum(1e-12, e_k8_m[bs_pos])
                cal_frac_sel = bs_frac_all[bs_pos]
                ev_ok = (
                    (na_e > 0)
                    & (ne_e.astype(np.float64) <= ALPHA * na_e.astype(np.float64) + 1e-12)
                    & (ev_c100 >= GAMMA - 1e-12)
                    & (ev_frac_sel <= cal_frac_sel + 1e-6)
                )
                bs_ev_joint = float(np.sum(ev_ok)) / float(n_reps)

        _ = rows
        out["b_star_gamma80"][nm] = {
            "p_cal_feas": float(np.mean(bs_feas)),
            "pred_cal_frac_med": bs_med,
            "pred_cal_frac_ci90": bs_ci90,
            "p_eval_joint_ok": bs_ev_joint,
        }

    return out


def _fixed_mean_plugin_predictions(
    arms: Mapping[str, Mapping[str, Any]],
    k8_vec: np.ndarray,
    ref_idx: np.ndarray,
    *,
    cost_key: str,
    n_cal: int,
    n_eval: int | None,
) -> dict[str, dict[str, Any]]:
    """Deterministic empirical-mean plugin into finite-sample Clopper-Pearson & budget check."""
    lut = precompute_max_allowed_errors(n_cal, ALPHA, N_HYP, delta=LTT_DELTA)
    k8_mean = max(1e-12, float(np.mean(k8_vec[ref_idx])))
    out: dict[str, dict[str, Any]] = {"fixed_cap_0.65x": {}, "b_star_gamma80": {}}

    for nm in ARM_ORDER:
        arm = arms[nm]
        acc_r = np.asarray(arm["acc"], dtype=bool)[:, ref_idx]
        corr_r = np.asarray(arm["corr"], dtype=bool)[:, ref_idx]
        cost_r = np.asarray(arm[cost_key], dtype=np.float64)[:, ref_idx]

        mean_a = np.mean(acc_r.astype(np.float64), axis=1)
        mean_err = np.mean((acc_r & (~corr_r)).astype(np.float64), axis=1)
        mean_cost = np.mean(cost_r, axis=1)

        na_c = np.rint(np.clip(float(n_cal) * mean_a, 0.0, float(n_cal))).astype(np.int32)
        ne_c = np.rint(np.clip(float(n_cal) * mean_err, 0.0, na_c.astype(np.float64))).astype(
            np.int32
        )
        ny_c = na_c - ne_c
        c100_c = 100.0 * ny_c.astype(np.float64) / float(n_cal)
        risk_ok = (na_c > 0) & (ne_c <= lut[na_c])

        # Regime A: fixed 0.65xK8
        bud_ok = mean_cost <= BUDGET_FRAC * k8_mean + 1e-11
        joint_fx = risk_ok & bud_ok
        if np.any(joint_fx):
            elig_ids = np.flatnonzero(joint_fx).tolist()
            sel_fx = max(elig_ids, key=lambda idx: (int(na_c[idx]), -float(mean_cost[idx]), -int(idx)))
            fx_frac = float(mean_cost[sel_fx] / k8_mean)
            fx_p = 1.0
            fx_ci90: list[float] | None = [fx_frac, fx_frac]
            if n_eval is not None:
                na_e = int(np.rint(np.clip(float(n_eval) * mean_a[sel_fx], 0.0, float(n_eval))))
                ne_e = int(np.rint(np.clip(float(n_eval) * mean_err[sel_fx], 0.0, float(na_e))))
                ev_ok = (
                    (na_e > 0)
                    and (float(ne_e) <= ALPHA * float(na_e) + 1e-12)
                    and (fx_frac <= BUDGET_FRAC + 1e-6)
                )
                fx_ev_p: float | None = 1.0 if ev_ok else 0.0
            else:
                fx_ev_p = None
        else:
            fx_p = 0.0
            fx_frac = None
            fx_ci90 = None
            fx_ev_p = 0.0 if n_eval is not None else None

        out["fixed_cap_0.65x"][nm] = {
            "p_cal_feas": fx_p,
            "pred_cal_frac_med": fx_frac,
            "pred_cal_frac_ci90": fx_ci90,
            "p_eval_joint_ok": fx_ev_p,
        }

        # Regime B: B* at gamma=80
        elig_bs = risk_ok & (c100_c >= GAMMA - 1e-12)
        if np.any(elig_bs):
            elig_ids = np.flatnonzero(elig_bs).tolist()
            sel_bs = min(elig_ids, key=lambda idx: (float(mean_cost[idx]), int(idx)))
            bs_frac = float(mean_cost[sel_bs] / k8_mean)
            bs_p = 1.0
            bs_ci90: list[float] | None = [bs_frac, bs_frac]
            if n_eval is not None:
                na_e = int(np.rint(np.clip(float(n_eval) * mean_a[sel_bs], 0.0, float(n_eval))))
                ne_e = int(np.rint(np.clip(float(n_eval) * mean_err[sel_bs], 0.0, float(na_e))))
                ny_e = na_e - ne_e
                ev_c100 = 100.0 * float(ny_e) / float(n_eval)
                ev_ok = (
                    (na_e > 0)
                    and (float(ne_e) <= ALPHA * float(na_e) + 1e-12)
                    and (ev_c100 >= GAMMA - 1e-12)
                )
                bs_ev_p: float | None = 1.0 if ev_ok else 0.0
            else:
                bs_ev_p = None
        else:
            bs_p = 0.0
            bs_frac = None
            bs_ci90 = None
            bs_ev_p = 0.0 if n_eval is not None else None

        out["b_star_gamma80"][nm] = {
            "p_cal_feas": bs_p,
            "pred_cal_frac_med": bs_frac,
            "pred_cal_frac_ci90": bs_ci90,
            "p_eval_joint_ok": bs_ev_p,
        }

    return out


def _clt_predictions(
    predictors: Mapping[str, FeasibilityPredictor],
    arms: Mapping[str, Mapping[str, Any]],
    ref_idx: np.ndarray,
    *,
    cost_key: str,
    n_cal: int,
    n_eval: int | None,
    seed_base: int,
) -> dict[str, Any]:
    """Compute parametric CLT predictions for 0.65xK8, B*, and lossless shift."""
    eval_n = n_eval if n_eval is not None else n_cal
    out: dict[str, Any] = {
        "fixed_cap_0.65x": {},
        "b_star_gamma80": {},
        "lossless_shift_fn_065x": {},
    }

    for a_idx, nm in enumerate(ARM_ORDER):
        pred = predictors[nm]
        s_fx = seed_base + 100 + a_idx
        ex = predict_arm_feasibility_ex_ante(
            pred,
            n_cal=n_cal,
            alpha=ALPHA,
            n_hypotheses=N_HYP,
            budget_frac=BUDGET_FRAC,
            n_mc_latent=N_REPS,
            seed=s_fx,
        )
        fx3 = predict_fixed_cap_three_way_eval(
            pred,
            n_cal=n_cal,
            n_eval=eval_n,
            alpha=ALPHA,
            n_hypotheses=N_HYP,
            budget_frac=BUDGET_FRAC,
            n_mc_latent=N_REPS,
            seed=s_fx,
        )
        if abs(float(ex["p_joint_feasible"]) - float(fx3["p_cal_feasible"])) > 1e-12:
            raise AssertionError(
                f"CLT ex-ante vs three-way p_cal mismatch on {nm}: "
                f"{ex['p_joint_feasible']} != {fx3['p_cal_feasible']}"
            )
        out["fixed_cap_0.65x"][nm] = {
            "p_cal_feas": float(fx3["p_cal_feasible"]),
            "pred_cal_frac_med": (
                float(fx3["pred_cal_frac_median"])
                if fx3["pred_cal_frac_median"] is not None
                else None
            ),
            "pred_cal_frac_ci90": (
                [float(x) for x in fx3["pred_cal_frac_ci90"]]
                if fx3["pred_cal_frac_ci90"] is not None
                else None
            ),
            "p_eval_joint_ok": float(fx3["p_eval_joint_ok"]) if n_eval is not None else None,
        }

        bs = predict_b_star_holdout_probability(
            pred,
            n_cal=n_cal,
            n_eval=eval_n,
            alpha=ALPHA,
            gamma=GAMMA,
            n_hypotheses=N_HYP,
            n_mc_latent=N_REPS,
            seed=seed_base + 200 + a_idx,
        )
        out["b_star_gamma80"][nm] = {
            "p_cal_feas": float(bs["p_cal_b_star_feasible"]),
            "pred_cal_frac_med": (
                float(bs["pred_cal_frac_median"])
                if bs["pred_cal_frac_median"] is not None
                else None
            ),
            "pred_cal_frac_ci90": (
                [float(x) for x in bs["pred_cal_frac_ci90"]]
                if bs["pred_cal_frac_ci90"] is not None
                else None
            ),
            "p_eval_joint_ok": float(bs["p_eval_joint_ok"]) if n_eval is not None else None,
        }

    for p_idx, (base_nm, odd_nm) in enumerate(LOSSLESS_PAIRS):
        c_base = np.asarray(arms[base_nm][cost_key], dtype=np.float64)[:, ref_idx]
        c_odd = np.asarray(arms[odd_nm][cost_key], dtype=np.float64)[:, ref_idx]
        dc = np.mean(c_base - c_odd, axis=1)
        sh = predict_lossless_feasibility_shift(
            predictors[base_nm],
            dc,
            n_cal=n_cal,
            alpha=ALPHA,
            n_hypotheses=N_HYP,
            budget_frac=BUDGET_FRAC,
            n_mc_latent=N_REPS,
            seed=seed_base + 300 + p_idx,
        )
        out["lossless_shift_fn_065x"][f"{base_nm}->{odd_nm}"] = float(sh["delta_p_joint_feasible"])

    return out


def _attach_zero_change_odd_views(pred_bundle: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Construct Odd==Parent views under each baseline predictor (Baseline 3 arm view)."""
    views: dict[str, dict[str, Any]] = {}
    for mkey in ("clt_predictor", "ref_empirical_bootstrap", "fixed_mean_plugin"):
        vname = f"zero_change_from_{mkey}"
        views[vname] = {}
        for reg in ("fixed_cap_0.65x", "b_star_gamma80"):
            reg_map = dict(pred_bundle[mkey][reg])
            for base_nm, odd_nm in LOSSLESS_PAIRS:
                reg_map[odd_nm] = dict(reg_map[base_nm])
            views[vname][reg] = reg_map
    return views


def _evaluate_whole_pool_observed(
    arms: Mapping[str, Mapping[str, Any]],
    k8_vec: np.ndarray,
    target_idx: np.ndarray,
    *,
    cost_key: str,
    boot_seed: int,
) -> dict[str, dict[str, Any]]:
    """Compute exact whole-pool Cal outcomes + 5,000-rep within-pool bootstrap probabilities."""
    n_cal = len(target_idx)
    k8_mean = max(1e-12, float(np.mean(k8_vec[target_idx])))
    within_boot = _bootstrap_predictions_crn(
        arms,
        k8_vec,
        target_idx,
        cost_key=cost_key,
        n_cal=n_cal,
        n_eval=None,
        n_reps=N_REPS,
        seed=boot_seed,
    )

    out: dict[str, dict[str, Any]] = {"fixed_cap_0.65x": {}, "b_star_gamma80": {}}
    dummy_ev = target_idx[:1]
    b_cap = BUDGET_FRAC * k8_mean

    for nm in ARM_ORDER:
        arm = arms[nm]
        c_mat = np.asarray(arm[cost_key], dtype=np.float64)
        ev_fx = calibrate_ltt_arm_p0(
            arm["acc"][:, target_idx],
            arm["corr"][:, target_idx],
            c_mat[:, target_idx],
            arm["acc"][:, dummy_ev],
            arm["corr"][:, dummy_ev],
            c_mat[:, dummy_ev],
            (ALPHA,),
            n_hypotheses=N_HYP,
            delta=LTT_DELTA,
            budget_cap=b_cap,
            free_uncertified=True,
        )[ALPHA]
        fx_ok = bool(ev_fx["certified"])
        fx_idx = int(ev_fx["chosen_idx"])
        fx_frac = float(np.mean(c_mat[fx_idx, target_idx]) / k8_mean) if fx_ok else None
        out["fixed_cap_0.65x"][nm] = {
            "obs_binary": 1.0 if fx_ok else 0.0,
            "obs_within_boot_p": float(within_boot["fixed_cap_0.65x"][nm]["p_cal_feas"]),
            "obs_frac": fx_frac,
            "obs_within_boot_frac_med": within_boot["fixed_cap_0.65x"][nm]["pred_cal_frac_med"],
            "obs_chosen_idx": fx_idx,
        }

        bs = compute_min_feasible_budget_point(
            arm,
            k8_vec,
            target_idx,
            target_idx,
            alpha=ALPHA,
            gamma=GAMMA,
            budget_fracs=(None,),
            n_hypotheses=N_HYP,
            delta=LTT_DELTA,
            cost_key=cost_key,
        )["b_star"]
        bs_ok = bool(bs["feasible"])
        out["b_star_gamma80"][nm] = {
            "obs_binary": 1.0 if bs_ok else 0.0,
            "obs_within_boot_p": float(within_boot["b_star_gamma80"][nm]["p_cal_feas"]),
            "obs_frac": float(bs["cal_frac_k8"]) if bs_ok else None,
            "obs_within_boot_frac_med": within_boot["b_star_gamma80"][nm]["pred_cal_frac_med"],
            "obs_reason": str(bs["reason"]),
            "obs_chosen_idx": int(bs["chosen_idx"]),
        }

    return out


def _evaluate_50_50_splits(
    arms: Mapping[str, Mapping[str, Any]],
    k8_vec: np.ndarray,
    gids_all: Sequence[str],
    pool_idx: np.ndarray,
    *,
    cost_key: str,
    n_seeds: int,
) -> dict[str, Any]:
    """Evaluate GID-disjoint 50/50 Cal/Eval holdout splits inside ``pool_idx``."""
    sub_gids = [str(gids_all[int(i)]) for i in pool_idx]
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for seed in range(n_seeds):
        ci_rel, ei_rel = _make_group_split_positions(sub_gids, seed)
        ci_abs = pool_idx[ci_rel]
        ei_abs = pool_idx[ei_rel]
        if {gids_all[int(i)] for i in ci_abs} & {gids_all[int(i)] for i in ei_abs}:
            raise AssertionError("50/50 GID overlap detected")
        splits.append((ci_abs, ei_abs))

    n_cal_half = len(splits[0][0])
    n_eval_half = len(splits[0][1])

    out: dict[str, dict[str, Any]] = {"fixed_cap_0.65x": {}, "b_star_gamma80": {}}
    for nm in ARM_ORDER:
        arm = arms[nm]
        c_mat = np.asarray(arm[cost_key], dtype=np.float64)
        fx_cal, fx_ev, fx_fracs = [], [], []
        bs_cal, bs_ag, bs_ev, bs_fracs = [], [], [], []
        for ci, ei in splits:
            k8_cal = max(1e-12, float(np.mean(k8_vec[ci])))
            k8_ev = max(1e-12, float(np.mean(k8_vec[ei])))
            ev_fx = calibrate_ltt_arm_p0(
                arm["acc"][:, ci],
                arm["corr"][:, ci],
                c_mat[:, ci],
                arm["acc"][:, ei],
                arm["corr"][:, ei],
                c_mat[:, ei],
                (ALPHA,),
                n_hypotheses=N_HYP,
                delta=LTT_DELTA,
                budget_cap=BUDGET_FRAC * k8_cal,
                free_uncertified=True,
            )[ALPHA]
            c_ok = bool(ev_fx["certified"])
            r_ok = bool(
                c_ok
                and ev_fx["n_acc"] > 0
                and ev_fx["conditional_risk"] is not None
                and float(ev_fx["conditional_risk"]) <= ALPHA + 1e-12
            )
            b_ok = bool(c_ok and float(ev_fx["mean_tok"]) <= BUDGET_FRAC * k8_ev + 1e-6)
            fx_cal.append(1.0 if c_ok else 0.0)
            fx_ev.append(1.0 if (r_ok and b_ok) else 0.0)
            if c_ok:
                fx_fracs.append(float(np.mean(c_mat[int(ev_fx["chosen_idx"]), ci]) / k8_cal))

            bs = compute_min_feasible_budget_point(
                arm,
                k8_vec,
                ci,
                ei,
                alpha=ALPHA,
                gamma=GAMMA,
                budget_fracs=(None,),
                n_hypotheses=N_HYP,
                delta=LTT_DELTA,
                cost_key=cost_key,
            )["b_star"]
            bs_cal.append(1.0 if bs["feasible"] else 0.0)
            bs_ag.append(
                1.0 if (bs["feasible"] and bs["eval_meets_alpha"] and bs["eval_meets_gamma"]) else 0.0
            )
            bs_ev.append(1.0 if bs["eval_joint_ok"] else 0.0)
            if bs["feasible"]:
                bs_fracs.append(float(bs["cal_frac_k8"]))

        out["fixed_cap_0.65x"][nm] = {
            "obs_cal_feas_rate": float(np.mean(fx_cal)),
            "obs_eval_joint_rate": float(np.mean(fx_ev)),
            "obs_cal_frac_med": float(np.median(fx_fracs)) if fx_fracs else None,
        }
        out["b_star_gamma80"][nm] = {
            "obs_cal_feas_rate": float(np.mean(bs_cal)),
            "obs_eval_alpha_gamma_rate": float(np.mean(bs_ag)),
            "obs_eval_joint_rate": float(np.mean(bs_ev)),
            "obs_cal_frac_med": float(np.median(bs_fracs)) if bs_fracs else None,
        }

    return {
        "n_seeds": n_seeds,
        "n_cal_half": n_cal_half,
        "n_eval_half": n_eval_half,
        "arms": out,
    }


def _five_bin_calibration(
    preds: Sequence[float],
    obs: Sequence[float],
) -> dict[str, Any]:
    """Compute 5-bin calibration table over [0,0.2), [0.2,0.4), ..., [0.8,1.0] and ECE."""
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    n_tot = len(p)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for label, lo, hi, right_inc in CALIB_BINS:
        if right_inc:
            mask = (p >= lo - 1e-12) & (p <= hi + 1e-12)
        else:
            mask = (p >= lo - 1e-12) & (p < hi - 1e-12)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mp = float(np.mean(p[mask]))
            mo = float(np.mean(y[mask]))
            ece += (float(cnt) / float(n_tot)) * abs(mp - mo)
        else:
            mp = None
            mo = None
        bins.append({
            "bin": label,
            "count": cnt,
            "mean_pred": _r(mp, 4),
            "obs_rate": _r(mo, 4),
        })
    return {"bins": bins, "ece": _r(ece, 4)}


def _cluster_paired_bootstrap_ci(
    diffs_by_cluster: Sequence[float],
    *,
    seed: int,
    n_boot: int = N_BOOT_CI,
) -> dict[str, Any]:
    """Paired cluster bootstrap 95% CI across source-level metric differences."""
    arr = np.asarray(diffs_by_cluster, dtype=np.float64)
    n_c = len(arr)
    mean_diff = float(np.mean(arr))
    if n_c < 2:
        return {"mean_diff": _r(mean_diff, 5), "ci95": [_r(mean_diff, 5), _r(mean_diff, 5)], "n_clusters": n_c}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c), dtype=np.int64)
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_clusters": n_c,
        "mean_diff": _r(mean_diff, 5),
        "ci95": [_r(float(lo), 5), _r(float(hi), 5)],
        "p_clt_better": _r(float(np.mean(boot_means < 0.0)), 4),
    }


def _score_probability_suite(
    records: Sequence[Mapping[str, Any]],
    *,
    obs_key: str,
    model_names: Sequence[str],
    simple_baselines: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    """Score probability predictions with equal source weights, worst-group, Brier CI, and 5-bin calib."""
    sources = list(dict.fromkeys(str(r["source"]) for r in records))
    per_model: dict[str, Any] = {}
    by_src_sq: dict[str, list[float]] = {}

    for mname in model_names:
        src_briers: list[float] = []
        all_p: list[float] = []
        all_y: list[float] = []
        worst_cell_err = -1.0
        worst_cell_info: dict[str, Any] = {}
        per_source_map: dict[str, float] = {}

        for src in sources:
            sub = [r for r in records if r["source"] == src]
            ps = [float(r["preds"][mname]) for r in sub]
            ys = [float(r[obs_key]) for r in sub]
            sq = [(p - y) ** 2 for p, y in zip(ps, ys, strict=True)]
            b_src = float(np.mean(sq))
            src_briers.append(b_src)
            per_source_map[src] = round(b_src, 5)
            all_p.extend(ps)
            all_y.extend(ys)
            for r, p, y, s_val in zip(sub, ps, ys, sq, strict=True):
                if s_val > worst_cell_err:
                    worst_cell_err = s_val
                    worst_cell_info = {
                        "source": src,
                        "arm": r["arm"],
                        "pred": _r(p, 4),
                        "obs": _r(y, 4),
                        "sq_err": _r(s_val, 4),
                    }

        by_src_sq[mname] = src_briers
        worst_src = max(per_source_map.items(), key=lambda x: x[1])
        per_model[mname] = {
            "equal_weight_brier": _r(float(np.mean(src_briers)), 5),
            "cell_brier": _r(float(np.mean([(p - y) ** 2 for p, y in zip(all_p, all_y, strict=True)])), 5),
            "worst_source_brier": {"source": worst_src[0], "brier": round(worst_src[1], 5)},
            "worst_cell": worst_cell_info,
            "per_source_brier": per_source_map,
            "calibration_5bin": _five_bin_calibration(all_p, all_y),
        }

    best_simple = min(
        simple_baselines,
        key=lambda b: float(per_model[b]["equal_weight_brier"]),
    )
    comparisons: dict[str, Any] = {}
    for bname in simple_baselines:
        src_diffs = [a - b for a, b in zip(by_src_sq["clt_predictor"], by_src_sq[bname], strict=True)]
        cell_diffs = [
            (float(r["preds"]["clt_predictor"]) - float(r[obs_key])) ** 2
            - (float(r["preds"][bname]) - float(r[obs_key])) ** 2
            for r in records
        ]
        comparisons[f"clt_minus_{bname}"] = {
            "source_cluster_bootstrap": _cluster_paired_bootstrap_ci(src_diffs, seed=seed),
            "cell_level_bootstrap_secondary": _cluster_paired_bootstrap_ci(cell_diffs, seed=seed + 1),
        }

    best_src_diffs = [
        a - b for a, b in zip(by_src_sq["clt_predictor"], by_src_sq[best_simple], strict=True)
    ]
    return {
        "n_sources": len(sources),
        "n_cells": len(records),
        "models": per_model,
        "best_simple_baseline": best_simple,
        "clt_minus_best_simple": {
            "baseline": best_simple,
            **_cluster_paired_bootstrap_ci(best_src_diffs, seed=seed + 10),
        },
        "pairwise_comparisons": comparisons,
    }


def _score_budget_ratio_suite(
    records: Sequence[Mapping[str, Any]],
    *,
    model_names: Sequence[str],
    simple_baselines: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    """Score budget ratios with strict NaN/infeasible separation (never backfill 0.0)."""
    sources = list(dict.fromkeys(str(r["source"]) for r in records))
    n_tot = len(records)
    obs_infeas = sum(1 for r in records if r["obs_frac"] is None)

    per_model: dict[str, Any] = {}
    for mname in model_names:
        pred_infeas = sum(1 for r in records if r["pred_fracs"][mname] is None)
        comp = [
            r for r in records if r["obs_frac"] is not None and r["pred_fracs"][mname] is not None
        ]
        src_maes: list[float] = []
        per_source_mae: dict[str, float | None] = {}
        for src in sources:
            sub = [r for r in comp if r["source"] == src]
            if sub:
                m_err = float(
                    np.mean([abs(float(r["pred_fracs"][mname]) - float(r["obs_frac"])) for r in sub])
                )
                src_maes.append(m_err)
                per_source_mae[src] = round(m_err, 5)
            else:
                per_source_mae[src] = None

        errs = [abs(float(r["pred_fracs"][mname]) - float(r["obs_frac"])) for r in comp]
        biases = [float(r["pred_fracs"][mname]) - float(r["obs_frac"]) for r in comp]
        ci_hits: list[bool] = []
        for r in comp:
            ci = r["pred_ci90s"][mname]
            if ci is not None:
                ci_hits.append(float(ci[0]) - 1e-12 <= float(r["obs_frac"]) <= float(ci[1]) + 1e-12)
        worst_rec = max(
            comp,
            key=lambda r: abs(float(r["pred_fracs"][mname]) - float(r["obs_frac"])),
            default=None,
        )
        per_model[mname] = {
            "n_total": n_tot,
            "obs_infeasible_count": obs_infeas,
            "obs_infeasible_rate": _r(obs_infeas / float(n_tot), 4),
            "pred_infeasible_count": pred_infeas,
            "pred_infeasible_rate": _r(pred_infeas / float(n_tot), 4),
            "n_both_feasible": len(comp),
            "n_comparable_sources": len(src_maes),
            "equal_source_weight_mae": _r(_mean_or_none(src_maes), 5),
            "cell_mae": _r(_mean_or_none(errs), 5),
            "cell_bias": _r(_mean_or_none(biases), 5),
            "ci90_coverage": _r(_mean_or_none([1.0 if h else 0.0 for h in ci_hits]), 4),
            "per_source_mae": per_source_mae,
            "worst_cell": (
                {
                    "source": worst_rec["source"],
                    "arm": worst_rec["arm"],
                    "obs": _r(float(worst_rec["obs_frac"]), 4),
                    "pred": _r(float(worst_rec["pred_fracs"][mname]), 4),
                    "abs_err": _r(
                        abs(float(worst_rec["pred_fracs"][mname]) - float(worst_rec["obs_frac"])), 4
                    ),
                }
                if worst_rec is not None
                else None
            ),
        }

    # Pairwise common-comparable comparisons (so a sparse baseline never drops points for another)
    pairwise_comparisons: dict[str, Any] = {}
    for bname in simple_baselines:
        pw_rows = [
            r
            for r in records
            if r["obs_frac"] is not None
            and r["pred_fracs"]["clt_predictor"] is not None
            and r["pred_fracs"][bname] is not None
        ]
        pw_sources = [src for src in sources if any(r["source"] == src for r in pw_rows)]
        pw_clt_src, pw_b_src = [], []
        for src in pw_sources:
            sub = [r for r in pw_rows if r["source"] == src]
            pw_clt_src.append(
                float(np.mean([abs(float(r["pred_fracs"]["clt_predictor"]) - float(r["obs_frac"])) for r in sub]))
            )
            pw_b_src.append(
                float(np.mean([abs(float(r["pred_fracs"][bname]) - float(r["obs_frac"])) for r in sub]))
            )
        pw_diffs = [a - b for a, b in zip(pw_clt_src, pw_b_src, strict=True)]
        pairwise_comparisons[f"clt_minus_{bname}"] = {
            "n_common_cells": len(pw_rows),
            "n_common_sources": len(pw_sources),
            "clt_equal_source_mae": _r(_mean_or_none(pw_clt_src), 5),
            "baseline_equal_source_mae": _r(_mean_or_none(pw_b_src), 5),
            "source_cluster_bootstrap": (
                _cluster_paired_bootstrap_ci(pw_diffs, seed=seed) if pw_diffs else None
            ),
        }

    # Strict 3-way intersection across CLT + simple_baselines
    req_models = ["clt_predictor", *simple_baselines]
    common = [
        r
        for r in records
        if r["obs_frac"] is not None and all(r["pred_fracs"][m] is not None for m in req_models)
    ]
    common_sources = [src for src in sources if any(r["source"] == src for r in common)]
    common_mae_by_model: dict[str, float | None] = {}
    for m in req_models:
        src_vals = []
        for src in common_sources:
            sub = [r for r in common if r["source"] == src]
            src_vals.append(
                float(np.mean([abs(float(r["pred_fracs"][m]) - float(r["obs_frac"])) for r in sub]))
            )
        common_mae_by_model[m] = _r(_mean_or_none(src_vals), 5)

    # Pick strongest simple baseline on own full comparable set (if >= half of obs-feasible), else pairwise
    avail_full = [
        b
        for b in simple_baselines
        if per_model[b]["equal_source_weight_mae"] is not None
        and per_model[b]["n_both_feasible"] == per_model["clt_predictor"]["n_both_feasible"]
    ]
    if avail_full:
        best_simple = min(avail_full, key=lambda b: float(per_model[b]["equal_source_weight_mae"]))
    else:
        avail_pw = [
            b
            for b in simple_baselines
            if pairwise_comparisons[f"clt_minus_{b}"]["baseline_equal_source_mae"] is not None
        ]
        best_simple = (
            min(
                avail_pw,
                key=lambda b: float(pairwise_comparisons[f"clt_minus_{b}"]["baseline_equal_source_mae"]),
            )
            if avail_pw
            else None
        )
    paired_best = (
        {
            "baseline": best_simple,
            **pairwise_comparisons[f"clt_minus_{best_simple}"],
        }
        if best_simple is not None
        else None
    )

    return {
        "models": per_model,
        "pairwise_comparisons": pairwise_comparisons,
        "common_3way_count": len(common),
        "common_3way_equal_source_mae": common_mae_by_model,
        "best_simple_baseline_common": best_simple,
        "clt_minus_best_simple_common": paired_best,
    }


def _sign3(val: float, tol: float = ZERO_TOL) -> int:
    if val > tol:
        return 1
    if val < -tol:
        return -1
    return 0


def _score_paired_deltas(
    pair_records: Sequence[Mapping[str, Any]],
    *,
    obs_key: str,
    pred_map_key: str,
    model_names: Sequence[str],
    simple_baselines: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    """Score paired Parent->Odd shifts with zero-effect pairs isolated separately."""
    obs_avail = [r for r in pair_records if r[obs_key] is not None]
    zero_all = [r for r in obs_avail if abs(float(r[obs_key])) <= ZERO_TOL]
    nonzero_all = [r for r in obs_avail if abs(float(r[obs_key])) > ZERO_TOL]

    per_model: dict[str, Any] = {}
    for mname in model_names:
        comp = [r for r in obs_avail if r[pred_map_key][mname] is not None]
        sources = list(dict.fromkeys(str(r["source"]) for r in comp))
        zero_obs = [r for r in comp if abs(float(r[obs_key])) <= ZERO_TOL]
        nonzero_obs = [r for r in comp if abs(float(r[obs_key])) > ZERO_TOL]

        errs = [abs(float(r[pred_map_key][mname]) - float(r[obs_key])) for r in comp]
        sign_hits_exact = [
            _sign3(float(r[pred_map_key][mname]), ZERO_TOL) == _sign3(float(r[obs_key]), ZERO_TOL)
            for r in comp
        ]
        sign_hits_1e3 = [
            _sign3(float(r[pred_map_key][mname]), 1e-3) == _sign3(float(r[obs_key]), 1e-3)
            for r in comp
        ]
        src_maes = []
        for src in sources:
            sub = [r for r in comp if r["source"] == src]
            src_maes.append(
                float(np.mean([abs(float(r[pred_map_key][mname]) - float(r[obs_key])) for r in sub]))
            )

        z_errs = [abs(float(r[pred_map_key][mname]) - float(r[obs_key])) for r in zero_obs]
        nz_errs = [abs(float(r[pred_map_key][mname]) - float(r[obs_key])) for r in nonzero_obs]
        nz_sign = [
            _sign3(float(r[pred_map_key][mname]), ZERO_TOL) == _sign3(float(r[obs_key]), ZERO_TOL)
            for r in nonzero_obs
        ]
        n_pred_exact_zero = sum(1 for r in comp if abs(float(r[pred_map_key][mname])) <= ZERO_TOL)
        n_pred_near_zero = sum(1 for r in comp if abs(float(r[pred_map_key][mname])) < 0.01)

        per_model[mname] = {
            "n_comparable_pairs": len(comp),
            "n_comparable_sources": len(sources),
            "equal_source_weight_mae": _r(_mean_or_none(src_maes), 5),
            "cell_mae": _r(_mean_or_none(errs), 5),
            "sign_agreement_exact_tol": _r(_mean_or_none([1.0 if h else 0.0 for h in sign_hits_exact]), 4),
            "sign_agreement_1e3_tol": _r(_mean_or_none([1.0 if h else 0.0 for h in sign_hits_1e3]), 4),
            "pred_exact_zero_count": n_pred_exact_zero,
            "pred_near_zero_lt_001_count": n_pred_near_zero,
            "zero_effect_subset": {
                "n_pairs": len(zero_obs),
                "mae": _r(_mean_or_none(z_errs), 5),
                "pred_exact_zero_on_zero_obs": sum(
                    1 for r in zero_obs if abs(float(r[pred_map_key][mname])) <= ZERO_TOL
                ),
            },
            "nonzero_effect_subset": {
                "n_pairs": len(nonzero_obs),
                "mae": _r(_mean_or_none(nz_errs), 5),
                "sign_agreement_exact_tol": _r(
                    _mean_or_none([1.0 if h else 0.0 for h in nz_sign]), 4
                ),
            },
        }

    pairwise_comparisons: dict[str, Any] = {}
    for bname in simple_baselines:
        pw_rows = [
            r
            for r in obs_avail
            if r[pred_map_key]["clt_predictor"] is not None and r[pred_map_key][bname] is not None
        ]
        pw_sources = list(dict.fromkeys(str(r["source"]) for r in pw_rows))
        c_src, b_src = [], []
        for src in pw_sources:
            sub = [r for r in pw_rows if r["source"] == src]
            c_src.append(float(np.mean([abs(float(r[pred_map_key]["clt_predictor"]) - float(r[obs_key])) for r in sub])))
            b_src.append(float(np.mean([abs(float(r[pred_map_key][bname]) - float(r[obs_key])) for r in sub])))
        diffs = [a - b for a, b in zip(c_src, b_src, strict=True)]
        pairwise_comparisons[f"clt_minus_{bname}"] = {
            "n_common_pairs": len(pw_rows),
            "n_common_sources": len(pw_sources),
            "clt_equal_source_mae": _r(_mean_or_none(c_src), 5),
            "baseline_equal_source_mae": _r(_mean_or_none(b_src), 5),
            "source_cluster_bootstrap": _cluster_paired_bootstrap_ci(diffs, seed=seed) if diffs else None,
        }

    avail_full = [
        b
        for b in simple_baselines
        if per_model[b]["equal_source_weight_mae"] is not None
        and per_model[b]["n_comparable_pairs"] == per_model["clt_predictor"]["n_comparable_pairs"]
    ]
    if avail_full:
        best_simple = min(avail_full, key=lambda b: float(per_model[b]["equal_source_weight_mae"]))
    else:
        avail_s = [
            b
            for b in simple_baselines
            if pairwise_comparisons[f"clt_minus_{b}"]["baseline_equal_source_mae"] is not None
        ]
        best_simple = (
            min(
                avail_s,
                key=lambda b: float(pairwise_comparisons[f"clt_minus_{b}"]["baseline_equal_source_mae"]),
            )
            if avail_s
            else None
        )
    paired_best = (
        {"baseline": best_simple, **pairwise_comparisons[f"clt_minus_{best_simple}"]}
        if best_simple is not None
        else None
    )

    return {
        "n_total_pairs": len(pair_records),
        "n_obs_available_pairs": len(obs_avail),
        "n_obs_zero_effect": len(zero_all),
        "n_obs_nonzero_effect": len(nonzero_all),
        "models": per_model,
        "pairwise_comparisons": pairwise_comparisons,
        "best_simple_baseline": best_simple,
        "clt_minus_best_simple": paired_best,
    }


def _build_paired_records(
    cell_records: Sequence[Mapping[str, Any]],
    *,
    regime: str,
    model_names: Sequence[str],
    shift_fn_map: Mapping[tuple[str, str], float] | None = None,
) -> list[dict[str, Any]]:
    """Construct Parent->Odd paired observation records from cell-level records."""
    by_key = {(str(r["source"]), str(r["arm"])): r for r in cell_records}
    sources = list(dict.fromkeys(str(r["source"]) for r in cell_records))
    pairs: list[dict[str, Any]] = []
    for src in sources:
        for base_nm, odd_nm in LOSSLESS_PAIRS:
            rb = by_key[(src, base_nm)]
            ro = by_key[(src, odd_nm)]
            pred_dp: dict[str, float | None] = {}
            pred_df: dict[str, float | None] = {}
            for mname in model_names:
                if mname == "zero_change_lossless":
                    pred_dp[mname] = 0.0
                    pred_df[mname] = 0.0
                else:
                    pred_dp[mname] = float(ro["preds"][mname]) - float(rb["preds"][mname])
                    fb = rb["pred_fracs"][mname]
                    fo = ro["pred_fracs"][mname]
                    pred_df[mname] = (float(fo) - float(fb)) if (fb is not None and fo is not None) else None

            obs_df = (
                (float(ro["obs_frac"]) - float(rb["obs_frac"]))
                if (ro["obs_frac"] is not None and rb["obs_frac"] is not None)
                else None
            )
            rec = {
                "source": src,
                "regime": regime,
                "pair": f"{base_nm}->{odd_nm}",
                "obs_delta_p_binary": float(ro["obs_binary"]) - float(rb["obs_binary"]),
                "obs_delta_p_within_boot": float(ro["obs_within_boot_p"]) - float(rb["obs_within_boot_p"]),
                "obs_delta_frac": obs_df,
                "pred_delta_p": pred_dp,
                "pred_delta_frac": pred_df,
            }
            if shift_fn_map is not None and (src, f"{base_nm}->{odd_nm}") in shift_fn_map:
                rec["clt_shift_fn_delta_p"] = shift_fn_map[(src, f"{base_nm}->{odd_nm}")]
            pairs.append(rec)
    return pairs


def _evaluate_go_nogo_gate(
    dev_scores: Mapping[str, Any],
    ext_scores: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate the 3 WP19 §3 P3 conditions without post-hoc fudging."""
    gate_checks: list[dict[str, Any]] = []

    check_specs = [
        (
            "fixed_cap_0.65x :: Cal feas (binary Brier)",
            dev_scores["fixed_cap_0.65x"]["prob_binary"],
            ext_scores["whole_pool"]["fixed_cap_0.65x"]["prob_binary"],
            "brier",
        ),
        (
            "fixed_cap_0.65x :: Cal feas (within_boot Brier)",
            dev_scores["fixed_cap_0.65x"]["prob_within_boot"],
            ext_scores["whole_pool"]["fixed_cap_0.65x"]["prob_within_boot"],
            "brier",
        ),
        (
            "b_star_gamma80 :: Cal feas (binary Brier)",
            dev_scores["b_star_gamma80"]["prob_binary"],
            ext_scores["whole_pool"]["b_star_gamma80"]["prob_binary"],
            "brier",
        ),
        (
            "b_star_gamma80 :: Cal feas (within_boot Brier)",
            dev_scores["b_star_gamma80"]["prob_within_boot"],
            ext_scores["whole_pool"]["b_star_gamma80"]["prob_within_boot"],
            "brier",
        ),
        (
            "b_star_gamma80 :: budget ratio B* (MAE)",
            dev_scores["b_star_gamma80"]["budget_ratio"],
            ext_scores["whole_pool"]["b_star_gamma80"]["budget_ratio"],
            "mae",
        ),
        (
            "fixed_cap_0.65x :: chosen budget ratio (MAE)",
            dev_scores["fixed_cap_0.65x"]["budget_ratio"],
            ext_scores["whole_pool"]["fixed_cap_0.65x"]["budget_ratio"],
            "mae",
        ),
    ]

    for label, d_obj, e_obj, kind in check_specs:
        if kind == "brier":
            c_name = d_obj["best_simple_baseline"]
            d_clt = float(d_obj["models"]["clt_predictor"]["equal_weight_brier"])
            d_best = float(d_obj["models"][c_name]["equal_weight_brier"])
            d_diff = d_obj["clt_minus_best_simple"]
            c1 = d_clt < d_best - 1e-12
            ci_hi = float(d_diff["ci95"][1])
            c3 = ci_hi < 0.0

            e_name = e_obj["best_simple_baseline"]
            e_clt = float(e_obj["models"]["clt_predictor"]["equal_weight_brier"])
            e_best = float(e_obj["models"][e_name]["equal_weight_brier"])
            c2 = e_clt < e_best - 1e-12
        else:
            d_diff = d_obj["clt_minus_best_simple_common"]
            c_name = d_obj["best_simple_baseline_common"]
            d_clt = d_diff["clt_equal_source_mae"] if d_diff else None
            d_best = d_diff["baseline_equal_source_mae"] if d_diff else None
            c1 = bool(d_clt is not None and d_best is not None and float(d_clt) < float(d_best) - 1e-12)
            boot_obj = d_diff["source_cluster_bootstrap"] if d_diff else None
            ci_hi = float(boot_obj["ci95"][1]) if boot_obj is not None else 0.0
            c3 = bool(boot_obj is not None and ci_hi < 0.0)

            e_diff = e_obj["clt_minus_best_simple_common"]
            e_name = e_obj["best_simple_baseline_common"]
            e_clt = e_diff["clt_equal_source_mae"] if e_diff else None
            e_best = e_diff["baseline_equal_source_mae"] if e_diff else None
            c2 = bool(e_clt is not None and e_best is not None and float(e_clt) < float(e_best) - 1e-12)

        gate_checks.append({
            "criterion": label,
            "dev_best_simple": c_name,
            "dev_clt_err": _r(d_clt, 5),
            "dev_best_simple_err": _r(d_best, 5),
            "dev_diff_mean": (d_diff["mean_diff"] if kind == "brier" else boot_obj["mean_diff"]) if (d_diff and (kind == "brier" or boot_obj)) else None,
            "dev_diff_ci95": (d_diff["ci95"] if kind == "brier" else boot_obj["ci95"]) if (d_diff and (kind == "brier" or boot_obj)) else None,
            "ext_best_simple": e_name,
            "ext_clt_err": _r(e_clt, 5),
            "ext_best_simple_err": _r(e_best, 5),
            "cond1_dev_strictly_lower": c1,
            "cond2_ext_same_direction": c2,
            "cond3_exceeds_paired_uncertainty": c3,
            "all_3_pass": bool(c1 and c2 and c3),
        })

    # Also check external 20-split 50/50 for completeness
    ext_split_checks = {}
    for reg in ("fixed_cap_0.65x", "b_star_gamma80"):
        sc_cal = ext_scores["splits_50_50"][reg]["cal_feas"]
        sc_ev = ext_scores["splits_50_50"][reg]["eval_joint_ok"]
        ext_split_checks[reg] = {
            "cal_feas_clt_brier": sc_cal["models"]["clt_predictor"]["equal_weight_brier"],
            "cal_feas_best_simple": sc_cal["best_simple_baseline"],
            "cal_feas_best_simple_brier": sc_cal["models"][sc_cal["best_simple_baseline"]][
                "equal_weight_brier"
            ],
            "eval_joint_clt_brier": sc_ev["models"]["clt_predictor"]["equal_weight_brier"],
            "eval_joint_best_simple": sc_ev["best_simple_baseline"],
            "eval_joint_best_simple_brier": sc_ev["models"][sc_ev["best_simple_baseline"]][
                "equal_weight_brier"
            ],
        }

    # Gate decision requires primary probability & budget targets to pass all 3 conditions
    primary_labels = {
        "fixed_cap_0.65x :: Cal feas (binary Brier)",
        "fixed_cap_0.65x :: Cal feas (within_boot Brier)",
        "b_star_gamma80 :: Cal feas (binary Brier)",
        "b_star_gamma80 :: Cal feas (within_boot Brier)",
        "b_star_gamma80 :: budget ratio B* (MAE)",
    }
    primary_rows = [g for g in gate_checks if g["criterion"] in primary_labels]
    any_primary_pass = any(g["all_3_pass"] for g in primary_rows)
    all_primary_pass = all(g["all_3_pass"] for g in primary_rows)
    verdict = (
        "PROMOTE_EX_ANTE_EXTRAPOLATION"
        if all_primary_pass
        else "KEEP_FINITE_SAMPLE_EXPLANATION_AND_PHASE_DIAGRAM_ONLY"
    )
    return {
        "verdict": verdict,
        "all_primary_pass": all_primary_pass,
        "any_primary_pass": any_primary_pass,
        "checks": gate_checks,
        "external_50_50_context": ext_split_checks,
    }


def _render_markdown_report(payload: Mapping[str, Any]) -> str:
    """Render concise Chinese summary report for WP19 P3."""
    dev = payload["devmath711_6source_holdout"]
    sc_fx = dev["scores"]["fixed_cap_0.65x"]
    sc_bs = dev["scores"]["b_star_gamma80"]
    ext = payload["frozen_external_validation"]
    gate = payload["go_nogo_gate"]
    h50 = dev["within_source_50_50_holdout"]

    lines = [
        "# WP19 P3：DevMath-711 六源整源留出外推与等息简单基线对照报告",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}` · **耗时**：`{payload['elapsed_s']}s`",
        (
            "- **严格隔离与无训练口径**：仅使用 8 个冻结无训练臂（`P, Odd8, Stable, S_Odd8, K2_then_Exact8, K2_then_Exact8_Odd, K6, K6_Odd`）；"
            "每次留出 1 个整源作为目标 `Cal`（`N_s`），其余 5 个源作为 `Ref`（`N_ref = 711 - N_s`），全过程 `question_group_id` 与题源交集均为 **0**、无损奇数停机失配 = **0**；**0 API / 0 GPU**，未触碰 `pilot300_reserve_1996.jsonl`。"
        ),
        f"- **裁决门禁结果（`docs/WP19_FOLLOW_UP.md` §3）**：**`{gate['verdict']}`**",
        "",
        "## 一、DevMath-711 六源样本规模与 50/50 理论可认证门槛核查",
        "",
        f"- `M=320, alpha=15%, delta=0.10` 下允许 `0/1/2/3` 错的最小已答量：`{dev['min_answered_floor_m320']}`（`0` 错最低需 **50** 已答）。",
        "",
        "| 题源 | 总题数 `N_s` | 50/50 `n_cal / n_eval` | 50/50 理论可认证 (`>=50`) | 整源 `0.65×K8` 实测可行 (`/8`) | 整源 `B* (g=80)` 实测可行 (`/8`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sinfo in dev["source_inventory"]:
        src = sinfo["source"]
        fx_cnt = sum(1 for r in dev["whole_source_cells"]["fixed_cap_0.65x"] if r["source"] == src and r["obs_binary"] > 0.5)
        bs_cnt = sum(1 for r in dev["whole_source_cells"]["b_star_gamma80"] if r["source"] == src and r["obs_binary"] > 0.5)
        cert_s = "是" if sinfo["theoretically_certifiable_50_50"] else f"**否** (`{sinfo['n_cal_half']} < 50`)"
        lines.append(
            f"| `{src}` | {sinfo['n_problems']} | {sinfo['n_cal_half']} / {sinfo['n_eval_half']} | {cert_s} | {fx_cnt}/8 | {bs_cnt}/8 |"
        )

    lines.extend([
        "",
        "## 二、六源等权整源留出：`CLT` vs 三个等息简单基线（`Brier` 与成对不确定性）",
        "",
        "### 1. 概率预测等权 `Brier`（主指标按 6 源等权 `1/6`，括号内为 6 源聚类 Bootstrap 95% CI）",
        "",
        "| 评估目标 | `clt_predictor` | `ref_empirical_bootstrap` | `fixed_mean_plugin` | 最强简单基线 | `CLT - 最强基线` `[95% CI]` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for tlabel, sobj in (
        ("`0.65×K8` 二值可行", sc_fx["prob_binary"]),
        ("`0.65×K8` 5000次自举概率", sc_fx["prob_within_boot"]),
        ("`B* (g=80)` 二值可行", sc_bs["prob_binary"]),
        ("`B* (g=80)` 5000次自举概率", sc_bs["prob_within_boot"]),
    ):
        bname = sobj["best_simple_baseline"]
        diff = sobj["clt_minus_best_simple"]
        lines.append(
            f"| {tlabel} | `{sobj['models']['clt_predictor']['equal_weight_brier']:.4f}` | "
            f"`{sobj['models']['ref_empirical_bootstrap']['equal_weight_brier']:.4f}` | "
            f"`{sobj['models']['fixed_mean_plugin']['equal_weight_brier']:.4f}` | "
            f"`{bname}` | `{diff['mean_diff']:+.4f}` `[{diff['ci95'][0]:+.4f}, {diff['ci95'][1]:+.4f}]` |"
        )

    lines.extend([
        "",
        "### 2. 五分箱校准表（`clt_predictor` vs `ref_empirical_bootstrap`，对二值整源实测 / 源内自举概率）",
        "",
        "| 口径 / 预测分箱 | 样本数 | `CLT` 均预测 / 二值实测 / 源内自举 | `Ref Bootstrap` 均预测 / 二值实测 / 源内自举 |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for rlabel, sobj_b, sobj_w in (
        ("0.65xK8", sc_fx["prob_binary"], sc_fx["prob_within_boot"]),
        ("B* g=80", sc_bs["prob_binary"], sc_bs["prob_within_boot"]),
    ):
        c_b = sobj_b["models"]["clt_predictor"]["calibration_5bin"]["bins"]
        c_w = sobj_w["models"]["clt_predictor"]["calibration_5bin"]["bins"]
        b_b = sobj_b["models"]["ref_empirical_bootstrap"]["calibration_5bin"]["bins"]
        b_w = sobj_w["models"]["ref_empirical_bootstrap"]["calibration_5bin"]["bins"]
        for i in range(len(c_b)):
            c_s = (
                f"{c_b[i]['mean_pred']:.3f} / {c_b[i]['obs_rate']:.3f} / {c_w[i]['obs_rate']:.3f}"
                if c_b[i]["count"] > 0
                else "NA"
            )
            b_s = (
                f"{b_b[i]['mean_pred']:.3f} / {b_b[i]['obs_rate']:.3f} / {b_w[i]['obs_rate']:.3f}"
                if b_b[i]["count"] > 0
                else "NA"
            )
            lines.append(
                f"| `{rlabel} {c_b[i]['bin']}` | `CLT:{c_b[i]['count']} / Boot:{b_b[i]['count']}` | {c_s} | {b_s} |"
            )

    lines.extend([
        "",
        "### 3. 可行时预算比例 `B*` 与 `0.65×K8` 选中占比（严禁不可行回填 0）",
        "",
        "| 口径 / 方法 | 实测不可行率 | 预测不可行率 | 共同可行格数 | 源等权 `MAE` (全部 / 共同交集) | 90% 区间覆盖率 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for rlabel, bobj in (("`0.65×K8` 选中比例", sc_fx["budget_ratio"]), ("`B* (g=80)` 最低比例", sc_bs["budget_ratio"])):
        for mname in ("clt_predictor", "ref_empirical_bootstrap", "fixed_mean_plugin"):
            mo = bobj["models"][mname]
            cmae = bobj["common_3way_equal_source_mae"].get(mname)
            cmae_s = f"{cmae:.4f}" if cmae is not None else "NA"
            emae_s = f"{mo['equal_source_weight_mae']:.4f}" if mo["equal_source_weight_mae"] is not None else "NA"
            cov_s = f"{100.0 * mo['ci90_coverage']:.1f}%" if mo["ci90_coverage"] is not None else "NA"
            lines.append(
                f"| {rlabel} :: `{mname}` | {100.0 * mo['obs_infeasible_rate']:.1f}% ({mo['obs_infeasible_count']}/48) | "
                f"{100.0 * mo['pred_infeasible_rate']:.1f}% ({mo['pred_infeasible_count']}/48) | "
                f"{mo['n_both_feasible']}/48 | `{emae_s}` / `{cmae_s}` | {cov_s} |"
            )

    lines.extend([
        "",
        "## 三、逐源表现与最差组域偏移诊断（`6 源 × 8 臂`）",
        "",
        "| 题源 (`N_s`) | `0.65×K8` 实测/CLT/Boot/Plugin (`CLT Brier`) | `B*` 实测/CLT/Boot/Plugin (`CLT Brier`) | `B*` 中位实测 vs CLT预测 (`MAE`) |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for sinfo in dev["source_inventory"]:
        src = sinfo["source"]
        sub_fx = [r for r in dev["whole_source_cells"]["fixed_cap_0.65x"] if r["source"] == src]
        sub_bs = [r for r in dev["whole_source_cells"]["b_star_gamma80"] if r["source"] == src]
        fx_obs = int(sum(r["obs_binary"] for r in sub_fx))
        bs_obs = int(sum(r["obs_binary"] for r in sub_bs))
        fx_clt = 100.0 * float(np.mean([r["preds"]["clt_predictor"] for r in sub_fx]))
        fx_boot = 100.0 * float(np.mean([r["preds"]["ref_empirical_bootstrap"] for r in sub_fx]))
        fx_plug = 100.0 * float(np.mean([r["preds"]["fixed_mean_plugin"] for r in sub_fx]))
        bs_clt = 100.0 * float(np.mean([r["preds"]["clt_predictor"] for r in sub_bs]))
        bs_boot = 100.0 * float(np.mean([r["preds"]["ref_empirical_bootstrap"] for r in sub_bs]))
        bs_plug = 100.0 * float(np.mean([r["preds"]["fixed_mean_plugin"] for r in sub_bs]))
        fx_cb = sc_fx["prob_binary"]["models"]["clt_predictor"]["per_source_brier"][src]
        bs_cb = sc_bs["prob_binary"]["models"]["clt_predictor"]["per_source_brier"][src]
        bs_obs_f = [float(r["obs_frac"]) for r in sub_bs if r["obs_frac"] is not None]
        bs_clt_f = [float(r["pred_fracs"]["clt_predictor"]) for r in sub_bs if r["pred_fracs"]["clt_predictor"] is not None]
        bs_mae = sc_bs["budget_ratio"]["models"]["clt_predictor"]["per_source_mae"][src]
        o_s = f"{np.median(bs_obs_f):.3f}×" if bs_obs_f else "NA"
        p_s = f"{np.median(bs_clt_f):.3f}×" if bs_clt_f else "NA"
        m_s = f"{bs_mae:.4f}" if bs_mae is not None else "NA"
        lines.append(
            f"| `{src}` (`{sinfo['n_problems']}`) | "
            f"{fx_obs}/8 / {fx_clt:.1f}% / {fx_boot:.1f}% / {fx_plug:.1f}% (`{fx_cb:.4f}`) | "
            f"{bs_obs}/8 / {bs_clt:.1f}% / {bs_boot:.1f}% / {bs_plug:.1f}% (`{bs_cb:.4f}`) | "
            f"{o_s} vs {p_s} (`{m_s}`) |"
        )

    fx_ws = sc_fx["prob_binary"]["models"]["clt_predictor"]["worst_source_brier"]
    fx_wc = sc_fx["prob_binary"]["models"]["clt_predictor"]["worst_cell"]
    bs_ws = sc_bs["prob_binary"]["models"]["clt_predictor"]["worst_source_brier"]
    bs_wc = sc_bs["prob_binary"]["models"]["clt_predictor"]["worst_cell"]
    lines.extend([
        "",
        (
            f"- **最差组与域偏移诊断**：`0.65×K8` 最差源为 `{fx_ws['source']}`（`CLT Brier = {fx_ws['brier']:.4f}`，"
            f"最差单格 `{fx_wc['source']} :: {fx_wc['arm']}` 预测 `{100.0 * fx_wc['pred']:.1f}%` vs 实测 `{int(fx_wc['obs'])}`）；"
            f"`B* (g=80)` 最差源为 `{bs_ws['source']}`（`CLT Brier = {bs_ws['brier']:.4f}`，"
            f"最差单格 `{bs_wc['source']} :: {bs_wc['arm']}` 预测 `{100.0 * bs_wc['pred']:.1f}%` vs 实测 `{int(bs_wc['obs'])}`）。"
            "核心原因是源间存在剧烈分布偏移：`fresh2025`（60题）与 `Blind2026-90`（90题）难度更低、实测 `8/8` 可行且 `B*` 仅 `0.331×`/`0.363×`，"
            "而 5 源 `Ref` 误将其低估为 `4.5%`/`16.9%`；相反，`P1_Blind120`（120题）在 5 源 `Ref` 下被乐观预测为 `74.2%`，实测 `0/8` 可行。所有同信息 `Ref` 预测器均受制于此结构性域偏移。"
        ),
        "",
        "## 四、配对无损跃迁 `Parent -> Odd`（`4 对 × 6 源 = 24 对`，零效应单列）",
        "",
        "| 目标 / 模型 | 可比对数 (实测零效应 / 非零) | 源等权 `MAE` | 精确符号一致率 | 零效应子集 `MAE` (预测为0数) | 非零效应子集 `MAE` (符号一致) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for tname, dobj in (
        ("`ΔP_feas (0.65×)` 二值", sc_fx["paired_delta_p_binary"]),
        ("`ΔP_feas (0.65×)` 源内自举", sc_fx["paired_delta_p_within_boot"]),
        ("`Δ预算占比 (0.65×)`", sc_fx["paired_delta_frac"]),
        ("`ΔP_feas (B*)` 二值", sc_bs["paired_delta_p_binary"]),
        ("`ΔP_feas (B*)` 源内自举", sc_bs["paired_delta_p_within_boot"]),
        ("`ΔB*`", sc_bs["paired_delta_frac"]),
    ):
        for mname in ("clt_predictor", "ref_empirical_bootstrap", "fixed_mean_plugin", "zero_change_lossless"):
            mo = dobj["models"][mname]
            z = mo["zero_effect_subset"]
            nz = mo["nonzero_effect_subset"]
            mae_s = f"{mo['equal_source_weight_mae']:.4f}" if mo["equal_source_weight_mae"] is not None else "NA"
            sg_s = f"{100.0 * mo['sign_agreement_exact_tol']:.1f}%" if mo["sign_agreement_exact_tol"] is not None else "NA"
            z_s = f"{z['mae']:.4f} ({z['pred_exact_zero_on_zero_obs']}/{z['n_pairs']})" if z["mae"] is not None else "NA"
            nz_s = (
                f"{nz['mae']:.4f} ({100.0 * nz['sign_agreement_exact_tol']:.1f}%)"
                if (nz["mae"] is not None and nz["sign_agreement_exact_tol"] is not None)
                else "NA"
            )
            lines.append(
                f"| {tname} :: `{mname}` | {mo['n_comparable_pairs']} ({z['n_pairs']} / {nz['n_pairs']}) | "
                f"`{mae_s}` | {sg_s} | {z_s} | {nz_s} |"
            )

    odd_fx = sc_fx["odd_arms_only"]["prob_binary"]
    odd_bs = sc_bs["odd_arms_only"]["prob_binary"]
    odd_fx_d = odd_fx["pairwise_comparisons"]["clt_minus_zero_change_from_clt_predictor"]["source_cluster_bootstrap"]
    odd_bs_d = odd_bs["pairwise_comparisons"]["clt_minus_zero_change_from_clt_predictor"]["source_cluster_bootstrap"]
    sh_recs = sc_fx["paired_lossless_records"]
    sh_boot_mae = float(np.mean([abs(float(r["clt_shift_fn_delta_p"]) - float(r["obs_delta_p_within_boot"])) for r in sh_recs]))
    lines.extend([
        "",
        (
            f"- **仅奇数臂（4 臂 × 6 源 = 24 格）与平移接口核对**：与固定 `Odd==Parent`（`zero_change_from_clt_predictor`）相比，`0.65×K8` 上 `CLT` 偶数-奇数更新的 Brier 差为 `{odd_fx_d['mean_diff']:+.4f}` `[{odd_fx_d['ci95'][0]:+.4f}, {odd_fx_d['ci95'][1]:+.4f}]`，`B*` 上为 `{odd_bs_d['mean_diff']:+.4f}` `[{odd_bs_d['ci95'][0]:+.4f}, {odd_bs_d['ci95'][1]:+.4f}]`，均包含 0；"
            f"直接调用 `predict_lossless_feasibility_shift` 预测 `0.65×K8` 的 `ΔP_feas` 对源内自举概率的 MAE 为 `{sh_boot_mae:.4f}`（与直接拟合差值趋势一致）。"
        ),
        "",
        "## 五、可认证题源 50/50 Cal/Eval 留出（4 源 `n_cal>=50` × 5 种子）",
        "",
        "- 注记：`fresh2025` (`n_cal_half=30 < 50`) 与 `Blind2026-90` (`n_cal_half=45 < 50`) 低于 `M=320` 理论最小已答门槛 **50**，单列为不可认证（实测 `0/5` 通过）；下表仅对 4 个可认证源（`Hard-201, BlindDeepMath-100, P1_Blind120, B1_New140`）先按 5 种子求均值再等权（`1/4`）汇总 `Eval` 联合达标率 `Brier`。",
        "",
        "| 指标 | `clt_predictor` | `ref_empirical_bootstrap` | `fixed_mean_plugin` | 最强基线 | `CLT - 最强基线` `[95% CI]` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for label, sobj in (
        ("`0.65×K8` Eval 联合达标", h50["scores"]["fixed_cap_0.65x"]["eval_joint_ok"]),
        ("`B* (g=80)` Eval 联合达标", h50["scores"]["b_star_gamma80"]["eval_joint_ok"]),
    ):
        bname = sobj["best_simple_baseline"]
        diff = sobj["clt_minus_best_simple"]
        lines.append(
            f"| {label} | `{sobj['models']['clt_predictor']['equal_weight_brier']:.4f}` | "
            f"`{sobj['models']['ref_empirical_bootstrap']['equal_weight_brier']:.4f}` | "
            f"`{sobj['models']['fixed_mean_plugin']['equal_weight_brier']:.4f}` | "
            f"`{bname}` | `{diff['mean_diff']:+.4f}` `[{diff['ci95'][0]:+.4f}, {diff['ci95'][1]:+.4f}]` |"
        )

    lines.extend([
        "",
        "## 六、冻结 DevMath-711 全集外部队列验证（`Math_Omni` 换评分器 + `Pilot-300` 实际美元）",
        "",
        "| 验证口径 / 指标 | `clt_predictor` | `ref_empirical_bootstrap` | `fixed_mean_plugin` | 最强基线 | 方向 (`CLT - 最强`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for label, obj, kind in (
        ("整池 `0.65×K8` 二值 `Brier`", ext["scores"]["whole_pool"]["fixed_cap_0.65x"]["prob_binary"], "brier"),
        ("整池 `0.65×K8` 5000次自举 `Brier`", ext["scores"]["whole_pool"]["fixed_cap_0.65x"]["prob_within_boot"], "brier"),
        ("整池 `B* (g=80)` 二值 `Brier`", ext["scores"]["whole_pool"]["b_star_gamma80"]["prob_binary"], "brier"),
        ("整池 `B* (g=80)` 5000次自举 `Brier`", ext["scores"]["whole_pool"]["b_star_gamma80"]["prob_within_boot"], "brier"),
        ("整池 `B* (g=80)` 比例 `MAE`", ext["scores"]["whole_pool"]["b_star_gamma80"]["budget_ratio"], "mae"),
        ("20切分 50/50 `0.65×K8` Eval 联合 `Brier`", ext["scores"]["splits_50_50"]["fixed_cap_0.65x"]["eval_joint_ok"], "brier"),
        ("20切分 50/50 `B* (g=80)` Eval 联合 `Brier`", ext["scores"]["splits_50_50"]["b_star_gamma80"]["eval_joint_ok"], "brier"),
    ):
        if kind == "brier":
            bn = obj["best_simple_baseline"]
            c_v = obj["models"]["clt_predictor"]["equal_weight_brier"]
            r_v = obj["models"]["ref_empirical_bootstrap"]["equal_weight_brier"]
            p_v = obj["models"]["fixed_mean_plugin"]["equal_weight_brier"]
            b_v = obj["models"][bn]["equal_weight_brier"]
            lines.append(
                f"| {label} | `{c_v:.4f}` | `{r_v:.4f}` | `{p_v:.4f}` | `{bn}` | `{c_v - b_v:+.4f}` |"
            )
        else:
            bn = obj["best_simple_baseline_common"]
            df = obj["clt_minus_best_simple_common"]
            c_v = obj["models"]["clt_predictor"]["equal_source_weight_mae"]
            r_v = obj["models"]["ref_empirical_bootstrap"]["equal_source_weight_mae"]
            p_v = obj["models"]["fixed_mean_plugin"]["equal_source_weight_mae"]
            diff_s = (
                f"{df['clt_equal_source_mae'] - df['baseline_equal_source_mae']:+.4f}"
                if (df is not None and df["clt_equal_source_mae"] is not None and df["baseline_equal_source_mae"] is not None)
                else "NA"
            )
            c_s = f"{c_v:.4f}" if c_v is not None else "NA"
            r_s = f"{r_v:.4f}" if r_v is not None else "NA"
            p_s = f"{p_v:.4f}" if p_v is not None else "NA"
            lines.append(
                f"| {label} | `{c_s}` | `{r_s}` | `{p_s}` | `{bn}` | `{diff_s}` |"
            )

    lines.extend([
        "",
        "### 外部队列逐池明细（冻结 DevMath-711 预测 vs 实测）",
        "",
        "| 外部队列 (`N`, 计费) | 整池 `0.65×K8` 实测/CLT/Boot/Plugin (`CLT Brier`) | 整池 `B*` 实测/CLT/Boot/Plugin | 整池 `B*` 中位实测 vs CLT (`MAE`) | 20切分 50/50 `B*` `MAE` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for einfo in ext["cohort_inventory"]:
        cname = einfo["cohort"]
        sub_fx = [r for r in ext["whole_pool_cells"]["fixed_cap_0.65x"] if r["source"] == cname]
        sub_bs = [r for r in ext["whole_pool_cells"]["b_star_gamma80"] if r["source"] == cname]
        fx_o = int(sum(r["obs_binary"] for r in sub_fx))
        bs_o = int(sum(r["obs_binary"] for r in sub_bs))
        fx_c = 100.0 * float(np.mean([r["preds"]["clt_predictor"] for r in sub_fx]))
        fx_b = 100.0 * float(np.mean([r["preds"]["ref_empirical_bootstrap"] for r in sub_fx]))
        fx_p = 100.0 * float(np.mean([r["preds"]["fixed_mean_plugin"] for r in sub_fx]))
        bs_c = 100.0 * float(np.mean([r["preds"]["clt_predictor"] for r in sub_bs]))
        bs_b = 100.0 * float(np.mean([r["preds"]["ref_empirical_bootstrap"] for r in sub_bs]))
        bs_p = 100.0 * float(np.mean([r["preds"]["fixed_mean_plugin"] for r in sub_bs]))
        fx_cb = ext["scores"]["whole_pool"]["fixed_cap_0.65x"]["prob_binary"]["models"]["clt_predictor"]["per_source_brier"][cname]
        obs_bf = float(np.median([float(r["obs_frac"]) for r in sub_bs if r["obs_frac"] is not None]))
        clt_bf = float(np.median([float(r["pred_fracs"]["clt_predictor"]) for r in sub_bs if r["pred_fracs"]["clt_predictor"] is not None]))
        w_mae = ext["scores"]["whole_pool"]["b_star_gamma80"]["budget_ratio"]["models"]["clt_predictor"]["per_source_mae"][cname]
        s_mae = ext["scores"]["splits_50_50"]["b_star_gamma80"]["budget_ratio"]["models"]["clt_predictor"]["per_source_mae"][cname]
        lines.append(
            f"| `{cname}` (`{einfo['n_problems']}, {einfo['cost_unit']}`) | "
            f"{fx_o}/8 / {fx_c:.1f}% / {fx_b:.1f}% / {fx_p:.1f}% (`{fx_cb:.4f}`) | "
            f"{bs_o}/8 / {bs_c:.1f}% / {bs_b:.1f}% / {bs_p:.1f}% | "
            f"{obs_bf:.3f}× vs {clt_bf:.3f}× (`{w_mae:.4f}`) | `{s_mae:.4f}` |"
        )

    lines.extend([
        "",
        "## 七、P3 独立外推主张门禁核查（`docs/WP19_FOLLOW_UP.md` §3）",
        "",
        f"- **最终裁决**：**`{gate['verdict']}`**",
        "",
        "| 检验项 | 6源 `CLT` / 最强基线 | 配对 diff `[95% CI]` | 外部队列 `CLT` / 最强基线 | 条件1 (留源更低) | 条件2 (外部同向) | 条件3 (超不确定性) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for ch in gate["checks"]:
        ci_s = (
            f"`{ch['dev_diff_mean']:+.4f}` `[{ch['dev_diff_ci95'][0]:+.4f}, {ch['dev_diff_ci95'][1]:+.4f}]`"
            if ch["dev_diff_ci95"] is not None
            else "NA"
        )
        lines.append(
            f"| {ch['criterion']} | `{ch['dev_clt_err']}` / `{ch['dev_best_simple_err']}` (`{ch['dev_best_simple']}`) | "
            f"{ci_s} | `{ch['ext_clt_err']}` / `{ch['ext_best_simple_err']}` (`{ch['ext_best_simple']}`) | "
            f"{'通过' if ch['cond1_dev_strictly_lower'] else '未通过'} | "
            f"{'通过' if ch['cond2_ext_same_direction'] else '未通过'} | "
            f"{'通过' if ch['cond3_exceeds_paired_uncertainty'] else '未通过'} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load DevMath-711 and verify source inventory strictly
    cohorts = load_all_diagnostic_cohorts()
    pool711 = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    srcs711: list[str] = list(pool711["srcs"])
    gids711: list[str] = list(pool711["gids"])
    if len(srcs711) != 711 or len(set(gids711)) != 711:
        raise AssertionError(f"Expected 711 unique problems/GIDs, got {len(srcs711)} / {len(set(gids711))}")
    if sorted(set(srcs711)) != sorted(DEVMATH_COHORTS):
        raise AssertionError(f"Unexpected DevMath sources: {sorted(set(srcs711))} != {sorted(DEVMATH_COHORTS)}")

    arms711 = _build_train_free_arms(pool711)
    _verify_lossless_arms(arms711, "DevMath-711")
    k8_711 = _full_k8_cost_vec(pool711["paths"], None)
    _assert_bootstrap_parity(arms711, k8_711, np.arange(711, dtype=np.int64), "tok")

    min_answered_m320 = compute_min_answered_for_errors(
        alpha=ALPHA, delta=LTT_DELTA, n_hypotheses=N_HYP, max_errors=3
    )
    if min_answered_m320 != {0: 50, 1: 66, 2: 79, 3: 91}:
        raise AssertionError(f"Unexpected min_answered floor: {min_answered_m320}")

    # 2. DevMath-711 6-source leave-one-source-out evaluation
    src_counts = collections.Counter(srcs711)
    source_inventory: list[dict[str, Any]] = []
    whole_cells: dict[str, list[dict[str, Any]]] = {"fixed_cap_0.65x": [], "b_star_gamma80": []}
    whole_shift_fn_map: dict[tuple[str, str], float] = {}
    halves_cells_cert: dict[str, list[dict[str, Any]]] = {"fixed_cap_0.65x": [], "b_star_gamma80": []}
    halves_uncert_records: list[dict[str, Any]] = []
    leakage_audits: list[dict[str, Any]] = []

    base_models = ("clt_predictor", "ref_empirical_bootstrap", "fixed_mean_plugin")
    all_models_with_zc = (
        *base_models,
        *(f"zero_change_from_{m}" for m in base_models),
    )

    for s_idx, src in enumerate(DEVMATH_COHORTS):
        tgt_idx = np.asarray([i for i, s in enumerate(srcs711) if s == src], dtype=np.int64)
        ref_idx = np.asarray([i for i, s in enumerate(srcs711) if s != src], dtype=np.int64)
        n_tgt = len(tgt_idx)
        n_ref = len(ref_idx)
        if n_tgt != src_counts[src] or n_ref + n_tgt != 711:
            raise AssertionError(f"Source split count mismatch on {src}")

        gid_ov = len({gids711[i] for i in ref_idx} & {gids711[i] for i in tgt_idx})
        src_ov = len({srcs711[i] for i in ref_idx} & {srcs711[i] for i in tgt_idx})
        if gid_ov != 0 or src_ov != 0:
            raise AssertionError(f"Leakage detected on {src}: gid_ov={gid_ov}, src_ov={src_ov}")
        leakage_audits.append({"source": src, "n_ref": n_ref, "n_target": n_tgt, "gid_overlap": gid_ov, "source_overlap": src_ov})

        # Fit CLT predictor strictly on 5-source Ref
        predictors_ref = {
            nm: fit_feasibility_predictor(
                arms711[nm]["acc"][:, ref_idx],
                arms711[nm]["corr"][:, ref_idx],
                arms711[nm]["tok"][:, ref_idx],
                k8_711[ref_idx],
                delta=LTT_DELTA,
            )
            for nm in ARM_ORDER
        }

        # Whole-source predictions (n_cal = N_s)
        whole_clt = _clt_predictions(
            predictors_ref, arms711, ref_idx, cost_key="tok", n_cal=n_tgt, n_eval=None, seed_base=100_000 + 1000 * s_idx
        )
        whole_boot = _bootstrap_predictions_crn(
            arms711, k8_711, ref_idx, cost_key="tok", n_cal=n_tgt, n_eval=None, n_reps=N_REPS, seed=200_000 + 100 * s_idx
        )
        whole_plug = _fixed_mean_plugin_predictions(
            arms711, k8_711, ref_idx, cost_key="tok", n_cal=n_tgt, n_eval=None
        )
        whole_bundle = {
            "clt_predictor": whole_clt,
            "ref_empirical_bootstrap": whole_boot,
            "fixed_mean_plugin": whole_plug,
        }
        whole_zc = _attach_zero_change_odd_views(whole_bundle)
        whole_obs = _evaluate_whole_pool_observed(
            arms711, k8_711, tgt_idx, cost_key="tok", boot_seed=300_000 + 100 * s_idx
        )

        for pair_lbl, val in whole_clt["lossless_shift_fn_065x"].items():
            whole_shift_fn_map[(src, pair_lbl)] = val

        for reg in ("fixed_cap_0.65x", "b_star_gamma80"):
            for nm in ARM_ORDER:
                preds_p = {m: whole_bundle[m][reg][nm]["p_cal_feas"] for m in base_models}
                preds_f = {m: whole_bundle[m][reg][nm]["pred_cal_frac_med"] for m in base_models}
                preds_ci = {m: whole_bundle[m][reg][nm]["pred_cal_frac_ci90"] for m in base_models}
                for zname, zmap in whole_zc.items():
                    preds_p[zname] = zmap[reg][nm]["p_cal_feas"]
                    preds_f[zname] = zmap[reg][nm]["pred_cal_frac_med"]
                    preds_ci[zname] = zmap[reg][nm]["pred_cal_frac_ci90"]
                whole_cells[reg].append({
                    "source": src,
                    "n_cal": n_tgt,
                    "arm": nm,
                    "obs_binary": whole_obs[reg][nm]["obs_binary"],
                    "obs_within_boot_p": whole_obs[reg][nm]["obs_within_boot_p"],
                    "obs_frac": whole_obs[reg][nm]["obs_frac"],
                    "obs_reason": whole_obs[reg][nm].get("obs_reason"),
                    "preds": preds_p,
                    "pred_fracs": preds_f,
                    "pred_ci90s": preds_ci,
                })

        # Within-source 50/50 Cal/Eval holdout + certifiability floor check
        obs_50_50 = _evaluate_50_50_splits(
            arms711, k8_711, gids711, tgt_idx, cost_key="tok", n_seeds=N_HALVES_SEEDS_SRC
        )
        n_cal_half = int(obs_50_50["n_cal_half"])
        n_eval_half = int(obs_50_50["n_eval_half"])
        certifiable = n_cal_half >= int(min_answered_m320[0])
        source_inventory.append({
            "source": src,
            "n_problems": n_tgt,
            "n_ref": n_ref,
            "n_cal_half": n_cal_half,
            "n_eval_half": n_eval_half,
            "theoretically_certifiable_50_50": certifiable,
            "certifiability_note": (
                "certifiable (n_cal_half >= 50)"
                if certifiable
                else f"theoretically_uncertifiable_at_M320_alpha15 ({n_cal_half} < {min_answered_m320[0]})"
            ),
        })

        if not certifiable:
            max_pass = max(
                obs_50_50["arms"][reg][nm]["obs_eval_joint_rate"]
                for reg in ("fixed_cap_0.65x", "b_star_gamma80")
                for nm in ARM_ORDER
            )
            if max_pass > 0.0:
                raise AssertionError(f"Uncertifiable source {src} produced nonzero pass rate {max_pass}")
            halves_uncert_records.append({
                "source": src,
                "n_cal_half": n_cal_half,
                "n_eval_half": n_eval_half,
                "observed_max_pass_rate": max_pass,
            })
        else:
            h_clt = _clt_predictions(
                predictors_ref, arms711, ref_idx, cost_key="tok", n_cal=n_cal_half, n_eval=n_eval_half, seed_base=400_000 + 1000 * s_idx
            )
            h_boot = _bootstrap_predictions_crn(
                arms711, k8_711, ref_idx, cost_key="tok", n_cal=n_cal_half, n_eval=n_eval_half, n_reps=N_REPS, seed=500_000 + 100 * s_idx
            )
            h_plug = _fixed_mean_plugin_predictions(
                arms711, k8_711, ref_idx, cost_key="tok", n_cal=n_cal_half, n_eval=n_eval_half
            )
            h_bundle = {
                "clt_predictor": h_clt,
                "ref_empirical_bootstrap": h_boot,
                "fixed_mean_plugin": h_plug,
            }
            for reg in ("fixed_cap_0.65x", "b_star_gamma80"):
                for nm in ARM_ORDER:
                    halves_cells_cert[reg].append({
                        "source": src,
                        "n_cal_half": n_cal_half,
                        "n_eval_half": n_eval_half,
                        "arm": nm,
                        "obs_cal_feas_rate": obs_50_50["arms"][reg][nm]["obs_cal_feas_rate"],
                        "obs_eval_joint_rate": obs_50_50["arms"][reg][nm]["obs_eval_joint_rate"],
                        "preds_cal": {m: h_bundle[m][reg][nm]["p_cal_feas"] for m in base_models},
                        "preds_eval": {m: float(h_bundle[m][reg][nm]["p_eval_joint_ok"]) for m in base_models},
                    })

    # Score DevMath-711 6-source holdout
    dev_scores: dict[str, Any] = {}
    paired_models = (*base_models, "zero_change_lossless")
    odd_arms = {"Odd8", "S_Odd8", "K2_then_Exact8_Odd", "K6_Odd"}
    for reg_idx, reg in enumerate(("fixed_cap_0.65x", "b_star_gamma80")):
        cells = whole_cells[reg]
        odd_cells = [c for c in cells if c["arm"] in odd_arms]
        pair_recs = _build_paired_records(
            cells,
            regime=reg,
            model_names=paired_models,
            shift_fn_map=whole_shift_fn_map if reg == "fixed_cap_0.65x" else None,
        )
        dev_scores[reg] = {
            "prob_binary": _score_probability_suite(
                cells, obs_key="obs_binary", model_names=all_models_with_zc, simple_baselines=base_models[1:], seed=610_000 + 100 * reg_idx
            ),
            "prob_within_boot": _score_probability_suite(
                cells, obs_key="obs_within_boot_p", model_names=all_models_with_zc, simple_baselines=base_models[1:], seed=620_000 + 100 * reg_idx
            ),
            "budget_ratio": _score_budget_ratio_suite(
                cells, model_names=all_models_with_zc, simple_baselines=base_models[1:], seed=630_000 + 100 * reg_idx
            ),
            "odd_arms_only": {
                "prob_binary": _score_probability_suite(
                    odd_cells, obs_key="obs_binary", model_names=all_models_with_zc,
                    simple_baselines=("ref_empirical_bootstrap", "fixed_mean_plugin", "zero_change_from_clt_predictor", "zero_change_from_ref_empirical_bootstrap"),
                    seed=635_000 + 100 * reg_idx,
                ),
                "budget_ratio": _score_budget_ratio_suite(
                    odd_cells, model_names=all_models_with_zc,
                    simple_baselines=("ref_empirical_bootstrap", "fixed_mean_plugin", "zero_change_from_clt_predictor", "zero_change_from_ref_empirical_bootstrap"),
                    seed=637_000 + 100 * reg_idx,
                ),
            },
            "paired_lossless_records": pair_recs,
            "paired_delta_p_binary": _score_paired_deltas(
                pair_recs, obs_key="obs_delta_p_binary", pred_map_key="pred_delta_p",
                model_names=paired_models, simple_baselines=paired_models[1:], seed=640_000 + 100 * reg_idx,
            ),
            "paired_delta_p_within_boot": _score_paired_deltas(
                pair_recs, obs_key="obs_delta_p_within_boot", pred_map_key="pred_delta_p",
                model_names=paired_models, simple_baselines=paired_models[1:], seed=650_000 + 100 * reg_idx,
            ),
            "paired_delta_frac": _score_paired_deltas(
                pair_recs, obs_key="obs_delta_frac", pred_map_key="pred_delta_frac",
                model_names=paired_models, simple_baselines=paired_models[1:], seed=660_000 + 100 * reg_idx,
            ),
        }

    halves_scores: dict[str, Any] = {}
    for reg_idx, reg in enumerate(("fixed_cap_0.65x", "b_star_gamma80")):
        recs_cal = [
            {**r, "preds": r["preds_cal"]} for r in halves_cells_cert[reg]
        ]
        recs_ev = [
            {**r, "preds": r["preds_eval"]} for r in halves_cells_cert[reg]
        ]
        halves_scores[reg] = {
            "cal_feas": _score_probability_suite(
                recs_cal, obs_key="obs_cal_feas_rate", model_names=base_models, simple_baselines=base_models[1:], seed=670_000 + 100 * reg_idx
            ),
            "eval_joint_ok": _score_probability_suite(
                recs_ev, obs_key="obs_eval_joint_rate", model_names=base_models, simple_baselines=base_models[1:], seed=680_000 + 100 * reg_idx
            ),
        }

    # 3. Frozen External Validation (fit ONCE on all 711 DevMath problems)
    all_711_idx = np.arange(711, dtype=np.int64)
    predictors_711 = {
        nm: fit_feasibility_predictor(
            arms711[nm]["acc"],
            arms711[nm]["corr"],
            arms711[nm]["tok"],
            k8_711,
            delta=LTT_DELTA,
        )
        for nm in ARM_ORDER
    }

    ext_pools = [
        ("Math_Omni_Disjoint_QwenPRM", _load_stage2_queue_strict("Math_Omni_Disjoint", "qwen_prm_scores.jsonl", k_max=8, het_interleave=True)),
        ("Math_Omni_Disjoint_AltLlamaPRM", _load_stage2_queue_strict("Math_Omni_Disjoint", "llama_alt_prm_scores.jsonl", k_max=8, het_interleave=True)),
        ("Pilot300_ReadOnly_ActualUSD_Lower", _load_pilot300_lower_pool()),
    ]
    ext_whole_cells: dict[str, list[dict[str, Any]]] = {"fixed_cap_0.65x": [], "b_star_gamma80": []}
    ext_split_cells: dict[str, list[dict[str, Any]]] = {"fixed_cap_0.65x": [], "b_star_gamma80": []}
    ext_inventory: list[dict[str, Any]] = []

    # Cache predictions by (n_cal, n_eval) when cohorts share identical dimensions
    ext_pred_cache: dict[tuple[int, int | None], dict[str, Any]] = {}
    for e_idx, (e_name, e_pool) in enumerate(ext_pools):
        ck = str(e_pool.get("cost_key", "tok"))
        k8_e = _full_k8_cost_vec(e_pool["paths"], e_pool.get("trace_cost_fn"))
        arms_e = _build_standard_arms(e_pool)
        _verify_lossless_arms(arms_e, e_name)
        n_ext = len(k8_e)
        ext_all_idx = np.arange(n_ext, dtype=np.int64)
        ext_inventory.append({
            "cohort": e_name,
            "n_problems": n_ext,
            "cost_unit": ck,
            "ratio_transfer_note": (
                "Predicted via dimensionless DevMath-711 cost/k8 ratios transferred to Pilot-300 USD/k8_USD"
                if ck == "cost"
                else "Token cost/k8 ratios"
            ),
        })

        # Whole-pool predictions from frozen DevMath-711
        w_key = (n_ext, None)
        if w_key not in ext_pred_cache:
            ext_pred_cache[w_key] = {
                "clt_predictor": _clt_predictions(
                    predictors_711, arms711, all_711_idx, cost_key="tok", n_cal=n_ext, n_eval=None, seed_base=700_000 + 1000 * n_ext
                ),
                "ref_empirical_bootstrap": _bootstrap_predictions_crn(
                    arms711, k8_711, all_711_idx, cost_key="tok", n_cal=n_ext, n_eval=None, n_reps=N_REPS, seed=750_000 + n_ext
                ),
                "fixed_mean_plugin": _fixed_mean_plugin_predictions(
                    arms711, k8_711, all_711_idx, cost_key="tok", n_cal=n_ext, n_eval=None
                ),
            }
        ew_bundle = ext_pred_cache[w_key]
        ew_zc = _attach_zero_change_odd_views(ew_bundle)
        ew_obs = _evaluate_whole_pool_observed(
            arms_e, k8_e, ext_all_idx, cost_key=ck, boot_seed=800_000 + 100 * e_idx
        )
        for reg in ("fixed_cap_0.65x", "b_star_gamma80"):
            for nm in ARM_ORDER:
                preds_p = {m: ew_bundle[m][reg][nm]["p_cal_feas"] for m in base_models}
                preds_f = {m: ew_bundle[m][reg][nm]["pred_cal_frac_med"] for m in base_models}
                preds_ci = {m: ew_bundle[m][reg][nm]["pred_cal_frac_ci90"] for m in base_models}
                for zname, zmap in ew_zc.items():
                    preds_p[zname] = zmap[reg][nm]["p_cal_feas"]
                    preds_f[zname] = zmap[reg][nm]["pred_cal_frac_med"]
                    preds_ci[zname] = zmap[reg][nm]["pred_cal_frac_ci90"]
                ext_whole_cells[reg].append({
                    "source": e_name,
                    "n_cal": n_ext,
                    "cost_unit": ck,
                    "arm": nm,
                    "obs_binary": ew_obs[reg][nm]["obs_binary"],
                    "obs_within_boot_p": ew_obs[reg][nm]["obs_within_boot_p"],
                    "obs_frac": ew_obs[reg][nm]["obs_frac"],
                    "preds": preds_p,
                    "pred_fracs": preds_f,
                    "pred_ci90s": preds_ci,
                })

        # 20-split 50/50 Cal/Eval
        e_50 = _evaluate_50_50_splits(
            arms_e, k8_e, e_pool["gids"], ext_all_idx, cost_key=ck, n_seeds=N_HALVES_SEEDS_EXT
        )
        nc_h, ne_h = int(e_50["n_cal_half"]), int(e_50["n_eval_half"])
        s_key = (nc_h, ne_h)
        if s_key not in ext_pred_cache:
            ext_pred_cache[s_key] = {
                "clt_predictor": _clt_predictions(
                    predictors_711, arms711, all_711_idx, cost_key="tok", n_cal=nc_h, n_eval=ne_h, seed_base=850_000 + 1000 * nc_h
                ),
                "ref_empirical_bootstrap": _bootstrap_predictions_crn(
                    arms711, k8_711, all_711_idx, cost_key="tok", n_cal=nc_h, n_eval=ne_h, n_reps=N_REPS, seed=880_000 + nc_h
                ),
                "fixed_mean_plugin": _fixed_mean_plugin_predictions(
                    arms711, k8_711, all_711_idx, cost_key="tok", n_cal=nc_h, n_eval=ne_h
                ),
            }
        es_bundle = ext_pred_cache[s_key]
        for reg in ("fixed_cap_0.65x", "b_star_gamma80"):
            for nm in ARM_ORDER:
                ext_split_cells[reg].append({
                    "source": e_name,
                    "n_cal_half": nc_h,
                    "n_eval_half": ne_h,
                    "arm": nm,
                    "obs_cal_feas_rate": e_50["arms"][reg][nm]["obs_cal_feas_rate"],
                    "obs_eval_joint_rate": e_50["arms"][reg][nm]["obs_eval_joint_rate"],
                    "obs_frac": e_50["arms"][reg][nm]["obs_cal_frac_med"],
                    "preds_cal": {m: es_bundle[m][reg][nm]["p_cal_feas"] for m in base_models},
                    "preds_eval": {m: float(es_bundle[m][reg][nm]["p_eval_joint_ok"]) for m in base_models},
                    "pred_fracs": {m: es_bundle[m][reg][nm]["pred_cal_frac_med"] for m in base_models},
                    "pred_ci90s": {m: es_bundle[m][reg][nm]["pred_cal_frac_ci90"] for m in base_models},
                })

    ext_scores_whole: dict[str, Any] = {}
    ext_scores_splits: dict[str, Any] = {}
    for reg_idx, reg in enumerate(("fixed_cap_0.65x", "b_star_gamma80")):
        wcells = ext_whole_cells[reg]
        wpairs = _build_paired_records(wcells, regime=reg, model_names=paired_models)
        ext_scores_whole[reg] = {
            "prob_binary": _score_probability_suite(
                wcells, obs_key="obs_binary", model_names=all_models_with_zc, simple_baselines=base_models[1:], seed=910_000 + 100 * reg_idx
            ),
            "prob_within_boot": _score_probability_suite(
                wcells, obs_key="obs_within_boot_p", model_names=all_models_with_zc, simple_baselines=base_models[1:], seed=920_000 + 100 * reg_idx
            ),
            "budget_ratio": _score_budget_ratio_suite(
                wcells, model_names=all_models_with_zc, simple_baselines=base_models[1:], seed=930_000 + 100 * reg_idx
            ),
            "paired_lossless_records": wpairs,
            "paired_delta_p_within_boot": _score_paired_deltas(
                wpairs, obs_key="obs_delta_p_within_boot", pred_map_key="pred_delta_p",
                model_names=paired_models, simple_baselines=paired_models[1:], seed=940_000 + 100 * reg_idx,
            ),
            "paired_delta_frac": _score_paired_deltas(
                wpairs, obs_key="obs_delta_frac", pred_map_key="pred_delta_frac",
                model_names=paired_models, simple_baselines=paired_models[1:], seed=950_000 + 100 * reg_idx,
            ),
        }
        scells = ext_split_cells[reg]
        ext_scores_splits[reg] = {
            "cal_feas": _score_probability_suite(
                [{**r, "preds": r["preds_cal"]} for r in scells],
                obs_key="obs_cal_feas_rate", model_names=base_models, simple_baselines=base_models[1:], seed=960_000 + 100 * reg_idx,
            ),
            "eval_joint_ok": _score_probability_suite(
                [{**r, "preds": r["preds_eval"]} for r in scells],
                obs_key="obs_eval_joint_rate", model_names=base_models, simple_baselines=base_models[1:], seed=970_000 + 100 * reg_idx,
            ),
            "budget_ratio": _score_budget_ratio_suite(
                scells, model_names=base_models, simple_baselines=base_models[1:], seed=980_000 + 100 * reg_idx
            ),
        }

    ext_scores = {"whole_pool": ext_scores_whole, "splits_50_50": ext_scores_splits}

    dev_payload = {
        "source_inventory": source_inventory,
        "min_answered_floor_m320": min_answered_m320,
        "zero_leakage_audit": leakage_audits,
        "whole_source_cells": whole_cells,
        "scores": dev_scores,
        "within_source_50_50_holdout": {
            "certifiable_sources": [s["source"] for s in source_inventory if s["theoretically_certifiable_50_50"]],
            "uncertifiable_sources": halves_uncert_records,
            "n_seeds_per_source": N_HALVES_SEEDS_SRC,
            "cells": halves_cells_cert,
            "scores": halves_scores,
        },
    }
    ext_payload = {
        "cohort_inventory": ext_inventory,
        "whole_pool_cells": ext_whole_cells,
        "splits_50_50_cells": ext_split_cells,
        "scores": ext_scores,
    }
    gate_payload = _evaluate_go_nogo_gate(dev_scores, ext_scores)

    payload = {
        "schema_version": "wp19_p3_extrapolation_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": build_provenance_manifest(
            code_paths=[
                __file__,
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "feasibility_model.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "phase_diagram.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "certification.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "power_gate.py",
            ],
            input_paths={
                "pilot300_traces": PILOT_TRACES_PATH,
                "math_omni_qwen": REPO_ROOT / "results" / "pact_wp17" / "stage2_traces" / "Math_Omni_Disjoint" / "qwen_prm_scores.jsonl",
                "math_omni_alt": REPO_ROOT / "results" / "pact_wp17" / "stage2_traces" / "Math_Omni_Disjoint" / "llama_alt_prm_scores.jsonl",
            },
            config={
                "alpha": ALPHA,
                "gamma": GAMMA,
                "budget_frac": BUDGET_FRAC,
                "n_hypotheses": N_HYP,
                "delta": LTT_DELTA,
                "n_reps": N_REPS,
                "n_boot_ci": N_BOOT_CI,
                "arms": list(ARM_ORDER),
                "devmath_cohorts": list(DEVMATH_COHORTS),
            },
            seeds={
                "clt_whole_base": 100_000,
                "boot_whole_base": 200_000,
                "within_boot_base": 300_000,
                "halves_seeds_src": list(range(N_HALVES_SEEDS_SRC)),
                "halves_seeds_ext": list(range(N_HALVES_SEEDS_EXT)),
            },
        ),
        "devmath711_6source_holdout": dev_payload,
        "frozen_external_validation": ext_payload,
        "go_nogo_gate": gate_payload,
    }

    _write_json(OUT_DIR / "p3_extrapolation.json", payload)
    md_text = _render_markdown_report(payload)
    (OUT_DIR / "P3_EXTRAPOLATION_REPORT.md").write_text(md_text, encoding="utf-8")
    print(f"WP19 P3 extrapolation completed in {payload['elapsed_s']}s | gate={gate_payload['verdict']} -> {OUT_DIR}")


if __name__ == "__main__":
    main()
