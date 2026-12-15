"""Vectorized 10,000-rep Layer 4 joint LTT + Tango + bootstrap ratio power engine."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from functools import cache
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from .certification import LTT_DELTA, calibrate_ltt_arm_p0, clopper_pearson_upper

Z_TWOSIDED_05 = 1.959963984540054
Z_ONESIDED_05 = 1.6448536269514722


def _tango_score_z(n: int, n10: int, n01: int, delta: float) -> float:
    """Evaluate Tango (1998) asymptotic score statistic Z(delta) for paired difference p1 - p2 = delta."""
    a_coef = 2.0 * n
    b_coef = (2.0 * n - n10 + n01) * delta - (n10 + n01)
    c_coef = -float(n01) * delta * (1.0 - delta)
    disc = max(0.0, b_coef * b_coef - 4.0 * a_coef * c_coef)
    q21 = (-b_coef + math.sqrt(disc)) / (2.0 * a_coef)
    q21 = min(max(q21, max(0.0, -delta)), 0.5 * (1.0 - delta))
    var_item = max(1e-18, 2.0 * q21 + delta * (1.0 - delta))
    return (float(n10 - n01) - float(n) * delta) / math.sqrt(float(n) * var_item)


def paired_binary_score_ci_tango(
    n11: int,
    n10: int,
    n01: int,
    n00: int,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute Tango (1998) score confidence interval for paired proportion difference ``(n10 - n01) / N``."""
    n = int(n11) + int(n10) + int(n01) + int(n00)
    if n <= 0 or min(n11, n10, n01, n00) < 0:
        raise ValueError(f"Invalid 2x2 paired counts: {(n11, n10, n01, n00)}")
    z = float(norm.ppf(1.0 - alpha / 2.0))
    diff = (float(n10) - float(n01)) / float(n)

    if n10 == 0 and n01 == 0:
        z2 = z * z
        half = z2 / (float(n) + z2)
        lo, hi = -half, half
    else:
        eps = 1e-11
        lo_bound = -1.0 + eps
        hi_bound = 1.0 - eps
        if _tango_score_z(n, n10, n01, lo_bound) <= z:
            lo = -1.0
        else:
            r_pt = min(max(diff, lo_bound + eps), hi_bound - eps)
            if n10 == 0 and n01 == n:
                lo = -1.0
            else:
                if _tango_score_z(n, n10, n01, r_pt) > z:
                    r_pt = hi_bound
                lo = float(brentq(lambda d: _tango_score_z(n, n10, n01, d) - z, lo_bound, r_pt, xtol=1e-10))

        if _tango_score_z(n, n10, n01, hi_bound) >= -z:
            hi = 1.0
        else:
            l_pt = max(min(diff, hi_bound - eps), lo_bound + eps)
            if n10 == n and n01 == 0:
                hi = 1.0
            else:
                if _tango_score_z(n, n10, n01, l_pt) < -z:
                    l_pt = lo_bound
                hi = float(brentq(lambda d: _tango_score_z(n, n10, n01, d) + z, l_pt, hi_bound, xtol=1e-10))

    lo = max(-1.0, min(diff, lo))
    hi = min(1.0, max(diff, hi))
    return {
        "n": n,
        "n11": int(n11),
        "n10": int(n10),
        "n01": int(n01),
        "n00": int(n00),
        "diff": diff,
        "diff_c100": 100.0 * diff,
        "ci_lo": lo,
        "ci_hi": hi,
        "ci_lo_c100": 100.0 * lo,
        "ci_hi_c100": 100.0 * hi,
        "discordant_rate": float(n10 + n01) / float(n),
    }


@cache
def tango_lower_c100_cached(n_eval: int, n10: int, n01: int) -> float:
    """Cached 95% two-sided Tango score lower bound (in percentage points) for ``(n_eval, n10, n01)``."""
    n00 = int(n_eval) - int(n10) - int(n01)
    return float(paired_binary_score_ci_tango(0, int(n10), int(n01), max(0, n00), alpha=0.05)["ci_lo_c100"])


def precompute_max_allowed_errors(
    max_n: int,
    alpha: float,
    n_hypotheses: int,
    delta: float = LTT_DELTA,
) -> np.ndarray:
    """Build exact lookup table mapping ``n_acc`` to maximum ``n_errors`` passing Clopper-Pearson UCB."""
    if max_n < 0:
        raise ValueError(f"max_n must be >= 0, got {max_n}")
    apt = round(max(1e-9, float(delta) / max(1, int(n_hypotheses))), 12)
    max_err = np.full(max_n + 1, -1, dtype=np.int32)
    e_cur = 0
    for n in range(1, max_n + 1):
        while e_cur + 1 <= n and clopper_pearson_upper(e_cur + 1, n, apt) <= float(alpha):
            e_cur += 1
        max_err[n] = e_cur if clopper_pearson_upper(e_cur, n, apt) <= float(alpha) else -1
    return max_err


def vectorized_select_ltt_arm(
    cal_acc_sum: np.ndarray,
    cal_corr_sum: np.ndarray,
    cal_tok_mean: np.ndarray,
    cal_k8_mean: np.ndarray,
    max_err_lut: np.ndarray,
    budget_frac: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized LTT selector matching ``calibrate_ltt_arm_p0`` tie-breaking exactly."""
    err_sum = cal_acc_sum - cal_corr_sum
    allowed = max_err_lut[cal_acc_sum]
    cert_mask = (cal_acc_sum > 0) & (err_sum <= allowed)
    if budget_frac is not None:
        cert_mask = cert_mask & (cal_tok_mean <= (float(budget_frac) * cal_k8_mean[:, None] + 1e-11))

    feasible = np.any(cert_mask, axis=1)
    max_acc = np.where(cert_mask, cal_acc_sum, -1).max(axis=1)
    eligible = cert_mask & (cal_acc_sum == max_acc[:, None])
    chosen_idx = np.where(eligible, cal_tok_mean, np.inf).argmin(axis=1)
    chosen_idx = np.where(feasible, chosen_idx, -1)
    return feasible, chosen_idx


def assert_vectorized_ltt_parity(
    arm_acc: np.ndarray,
    arm_corr: np.ndarray,
    arm_tok: np.ndarray,
    full_k8_vec: np.ndarray,
    *,
    alpha: float = 0.15,
    n_hypotheses: int = 80,
    budget_frac: float | None = 0.65,
    n_cal: int = 200,
    n_checks: int = 50,
    seed: int = 12345,
) -> None:
    """Assert 100% ``(certified, chosen_idx)`` parity between vectorized LTT and ``calibrate_ltt_arm_p0``."""
    acc = np.asarray(arm_acc, dtype=bool)
    corr = np.asarray(arm_corr, dtype=bool)
    tok = np.asarray(arm_tok, dtype=np.float64)
    k8 = np.asarray(full_k8_vec, dtype=np.float64)
    n_pop = k8.shape[0]
    lut = precompute_max_allowed_errors(n_cal, alpha, n_hypotheses, delta=LTT_DELTA)

    rng = np.random.default_rng(seed)
    idx_cal = rng.integers(0, n_pop, size=(n_checks, n_cal), dtype=np.int32)
    row_off = np.arange(n_checks, dtype=np.int64)[:, None] * n_pop
    cm = np.bincount((idx_cal.astype(np.int64) + row_off).ravel(), minlength=n_checks * n_pop).reshape(
        n_checks, n_pop
    ).astype(np.float64)
    cal_k8_mean = np.mean(k8[idx_cal], axis=1)
    v_cert, v_idx = vectorized_select_ltt_arm(
        np.rint(cm @ acc.T).astype(np.int32),
        np.rint(cm @ (acc & corr).T).astype(np.int32),
        (cm @ tok.T) / float(n_cal),
        cal_k8_mean,
        lut,
        budget_frac,
    )

    dummy_eval = np.zeros(1, dtype=np.int32)
    for r_i in range(n_checks):
        ci = idx_cal[r_i]
        b_cap = (float(budget_frac) * float(np.mean(k8[ci]))) if budget_frac is not None else None
        ref = calibrate_ltt_arm_p0(
            acc[:, ci],
            corr[:, ci],
            tok[:, ci],
            acc[:, dummy_eval],
            corr[:, dummy_eval],
            tok[:, dummy_eval],
            (float(alpha),),
            n_hypotheses=n_hypotheses,
            delta=LTT_DELTA,
            budget_cap=b_cap,
            free_uncertified=True,
            risk_mode="selective",
        )[float(alpha)]
        if bool(v_cert[r_i]) != bool(ref["certified"]) or int(v_idx[r_i]) != int(ref["chosen_idx"]):
            raise AssertionError(
                f"Vectorized LTT parity mismatch at draw={r_i}: "
                f"vec=({bool(v_cert[r_i])}, {int(v_idx[r_i])}) != ref=({bool(ref['certified'])}, {int(ref['chosen_idx'])})"
            )


def build_bootstrap_weights(
    n_eval: int,
    *,
    n_boot: int = 2000,
    seed: int = 20261214,
) -> np.ndarray:
    """Build ``(n_boot, n_eval)`` multinomial bootstrap weight matrix (CRN per ``n_eval``)."""
    rng = np.random.default_rng(seed)
    wt = np.empty((n_boot, n_eval), dtype=np.float64)
    chunk = 2000
    row_offsets = np.arange(min(chunk, n_boot), dtype=np.int64)[:, None] * n_eval
    for start in range(0, n_boot, chunk):
        bs = min(chunk, n_boot - start)
        idx = rng.integers(0, n_eval, size=(bs, n_eval), dtype=np.int64)
        counts = np.bincount((idx + row_offsets[:bs]).ravel(), minlength=bs * n_eval)
        wt[start : start + bs] = counts.reshape(bs, n_eval)
    return wt


def _ratio_ci95_threshold_mask(
    a_boot: np.ndarray,
    b_boot: np.ndarray,
    cutoff: float,
    *,
    inclusive: bool,
    boot_thresh: int,
) -> np.ndarray:
    """Return boolean vector checking ``quantile(a_boot / b_boot, 0.975) < (or <=) cutoff``."""
    viol = (a_boot > cutoff * b_boot) if inclusive else (a_boot >= cutoff * b_boot)
    count = np.sum(viol, axis=1)
    ok = count < boot_thresh
    tied = np.flatnonzero(count == boot_thresh)
    for q in tied.tolist():
        denom = np.maximum(1e-12, b_boot[q])
        emp_q975 = float(np.quantile(a_boot[q] / denom, 0.975))
        ok[q] = (emp_q975 <= cutoff) if inclusive else (emp_q975 < cutoff)
    return ok


def run_joint_power_mc_pair(
    arm_a: Mapping[str, Any],
    arm_b: Mapping[str, Any],
    full_k8_vec: np.ndarray,
    max_err_lut: np.ndarray,
    *,
    n_cal: int,
    n_eval: int,
    budget_frac: float = 0.65,
    alpha: float = 0.15,
    sim_reps: int = 10_000,
    sim_chunk: int = 500,
    wt: np.ndarray | None = None,
    seed: int = 20261215,
    validate_boot_fn: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run paired Monte Carlo simulation for joint LTT feasibility, accuracy superiority, and Pareto power."""
    aa = np.asarray(arm_a["acc"], dtype=bool)
    ay = np.asarray(arm_a["acc"], dtype=bool) & np.asarray(arm_a["corr"], dtype=bool)
    at = np.asarray(arm_a["tok"], dtype=np.float64)

    ba = np.asarray(arm_b["acc"], dtype=bool)
    by = np.asarray(arm_b["acc"], dtype=bool) & np.asarray(arm_b["corr"], dtype=bool)
    bt = np.asarray(arm_b["tok"], dtype=np.float64)

    k8 = np.asarray(full_k8_vec, dtype=np.float64)
    n_pop = k8.shape[0]
    if max_err_lut.shape[0] <= n_cal:
        raise ValueError(f"max_err_lut length {max_err_lut.shape[0]} must be > n_cal={n_cal}")

    aa_t, ay_t, at_t = aa.T.astype(np.float64), ay.T.astype(np.float64), at.T.astype(np.float64)
    ba_t, by_t, bt_t = ba.T.astype(np.float64), by.T.astype(np.float64), bt.T.astype(np.float64)

    if wt is None:
        wt = build_bootstrap_weights(n_eval, n_boot=2000, seed=20261214)
    n_boot = wt.shape[0]
    boot_thresh = n_boot // 40
    dummy_gids = [str(i).zfill(5) for i in range(n_eval)]

    outer_rng = np.random.default_rng(seed)

    a_feas_n = 0
    b_feas_n = 0
    j_feas_n = 0
    h_sup_tango_n = 0
    h_sup_mc2_n = 0
    h_sup_mc1_n = 0
    h_pareto_90_n = 0
    h_pareto_95_n = 0
    h_pareto_100_sup_n = 0
    tango_noninf_m2_n = 0
    ratio_lt_090_n = 0
    n_boot_validated = 0

    a_risk_ok_list: list[bool] = []
    b_risk_ok_list: list[bool] = []
    jf_deltas: list[float] = []
    jf_rhos: list[float] = []
    fs_deltas: list[float] = []
    fs_a_gt_b_n = 0

    for start in range(0, sim_reps, sim_chunk):
        bs = min(sim_chunk, sim_reps - start)
        idx_cal = outer_rng.integers(0, n_pop, size=(bs, n_cal), dtype=np.int32)
        idx_ev = outer_rng.integers(0, n_pop, size=(bs, n_eval), dtype=np.int32)

        row_off = np.arange(bs, dtype=np.int64)[:, None] * n_pop
        cm = np.bincount((idx_cal.astype(np.int64) + row_off).ravel(), minlength=bs * n_pop).reshape(
            bs, n_pop
        ).astype(np.float64)
        cal_k8_mean = np.mean(k8[idx_cal], axis=1)
        ev_k8_mean = np.mean(k8[idx_ev], axis=1)

        a_cert, a_idx = vectorized_select_ltt_arm(
            np.rint(cm @ aa_t).astype(np.int32),
            np.rint(cm @ ay_t).astype(np.int32),
            (cm @ at_t) / float(n_cal),
            cal_k8_mean,
            max_err_lut,
            budget_frac,
        )
        b_cert, b_idx = vectorized_select_ltt_arm(
            np.rint(cm @ ba_t).astype(np.int32),
            np.rint(cm @ by_t).astype(np.int32),
            (cm @ bt_t) / float(n_cal),
            cal_k8_mean,
            max_err_lut,
            budget_frac,
        )

        a_sel = np.maximum(0, a_idx)[:, None]
        b_sel = np.maximum(0, b_idx)[:, None]

        a_ev_acc = aa[a_sel, idx_ev]
        a_ev_y = ay[a_sel, idx_ev]
        a_ev_tok = at[a_sel, idx_ev].astype(np.float64)
        a_acc_sum = np.sum(a_ev_acc, axis=1)
        a_y_sum = np.sum(a_ev_y, axis=1)
        a_feas = a_cert & (a_acc_sum > 0) & (np.mean(a_ev_tok, axis=1) <= (budget_frac * ev_k8_mean + 1e-9))
        a_risk_ok = (a_acc_sum - a_y_sum) <= (alpha * a_acc_sum + 1e-12)

        b_ev_acc = ba[b_sel, idx_ev]
        b_ev_y = by[b_sel, idx_ev]
        b_ev_tok = bt[b_sel, idx_ev].astype(np.float64)
        b_acc_sum = np.sum(b_ev_acc, axis=1)
        b_y_sum = np.sum(b_ev_y, axis=1)
        b_feas = b_cert & (b_acc_sum > 0) & (np.mean(b_ev_tok, axis=1) <= (budget_frac * ev_k8_mean + 1e-9))
        b_risk_ok = (b_acc_sum - b_y_sum) <= (alpha * b_acc_sum + 1e-12)

        a_fs_c100 = np.where(a_feas, 100.0 * a_y_sum / float(n_eval), 0.0)
        b_fs_c100 = np.where(b_feas, 100.0 * b_y_sum / float(n_eval), 0.0)
        fs_diff = a_fs_c100 - b_fs_c100
        fs_deltas.extend(fs_diff.tolist())
        fs_a_gt_b_n += int(np.sum(fs_diff > 1e-12))

        both = a_feas & b_feas
        a_feas_n += int(np.sum(a_feas))
        b_feas_n += int(np.sum(b_feas))
        j_feas_n += int(np.sum(both))

        a_risk_ok_list.extend(a_risk_ok[a_feas].tolist())
        b_risk_ok_list.extend(b_risk_ok[b_feas].tolist())

        both_pos = np.flatnonzero(both)
        if len(both_pos) == 0:
            continue

        n10_sub = np.sum(a_ev_y[both_pos] & (~b_ev_y[both_pos]), axis=1, dtype=np.int32)
        n01_sub = np.sum((~a_ev_y[both_pos]) & b_ev_y[both_pos], axis=1, dtype=np.int32)
        dc_sub = 100.0 * (n10_sub - n01_sub) / float(n_eval)

        a_tok_sub = a_ev_tok[both_pos]
        b_tok_sub = b_ev_tok[both_pos]
        rho_sub = np.sum(a_tok_sub, axis=1) / np.maximum(1e-9, np.sum(b_tok_sub, axis=1))
        jf_deltas.extend(dc_sub.tolist())
        jf_rhos.extend(rho_sub.tolist())

        tango_lo_sub = np.array(
            [tango_lower_c100_cached(n_eval, int(n10), int(n01)) for n10, n01 in zip(n10_sub, n01_sub, strict=True)],
            dtype=np.float64,
        )
        disc_sub = n10_sub + n01_sub
        z_mc = np.where(disc_sub > 0, (n10_sub - n01_sub) / np.sqrt(np.maximum(1, disc_sub)), 0.0)
        h_sup_tango_n += int(np.sum(tango_lo_sub > 0.0))
        h_sup_mc2_n += int(np.sum((disc_sub > 0) & (z_mc > Z_TWOSIDED_05)))
        h_sup_mc1_n += int(np.sum((disc_sub > 0) & (z_mc > Z_ONESIDED_05)))
        tango_noninf_m2_n += int(np.sum(tango_lo_sub > -2.0))

        a_boot = a_tok_sub @ wt.T
        b_boot = b_tok_sub @ wt.T

        ok_90 = _ratio_ci95_threshold_mask(a_boot, b_boot, 0.90, inclusive=False, boot_thresh=boot_thresh)
        ok_95 = _ratio_ci95_threshold_mask(a_boot, b_boot, 0.95, inclusive=False, boot_thresh=boot_thresh)
        ok_100 = _ratio_ci95_threshold_mask(a_boot, b_boot, 1.00, inclusive=True, boot_thresh=boot_thresh)

        ratio_lt_090_n += int(np.sum(ok_90))
        h_pareto_90_n += int(np.sum((tango_lo_sub > -2.0) & ok_90))
        h_pareto_95_n += int(np.sum((tango_lo_sub > -1.0) & ok_95))
        h_pareto_100_sup_n += int(np.sum((tango_lo_sub > 0.0) & ok_100))

        if validate_boot_fn is not None and start in (0, sim_reps // 2):
            ge90 = np.sum(a_boot >= 0.90 * b_boot, axis=1)
            q_chk = int(np.argmin(np.abs(ge90 - boot_thresh)))
            ref_b = validate_boot_fn(
                dummy_gids, a_tok_sub[q_chk], b_tok_sub[q_chk], n_boot=n_boot, ci_level=0.95, seed=20261214
            )
            emp_q975 = float(np.quantile(a_boot[q_chk] / np.maximum(1e-12, b_boot[q_chk]), 0.975))
            if abs(float(ref_b["ci_hi"]) - emp_q975) >= 1e-9 or bool(ok_90[q_chk]) != bool(
                float(ref_b["ci_hi"]) < 0.90
            ):
                raise AssertionError(
                    f"Bootstrap boundary parity mismatch at start={start}: ref={ref_b['ci_hi']} vs emp={emp_q975}"
                )
            n_boot_validated += 1

    p_jf = j_feas_n / float(sim_reps)
    p_sup = h_sup_tango_n / float(sim_reps)
    p_p90 = h_pareto_90_n / float(sim_reps)
    p_p95 = h_pareto_95_n / float(sim_reps)
    p_p100 = h_pareto_100_sup_n / float(sim_reps)

    return {
        "n_cal": int(n_cal),
        "n_eval": int(n_eval),
        "n_total": int(n_cal + n_eval),
        "sim_reps": int(sim_reps),
        "n_boot": int(n_boot),
        "p_a_feasible": round(a_feas_n / float(sim_reps), 4),
        "p_b_feasible": round(b_feas_n / float(sim_reps), 4),
        "p_joint_feasible": round(p_jf, 4),
        "p_h_sup_tango_gt0": round(p_sup, 4),
        "p_h_sup_mcnemar_2sided": round(h_sup_mc2_n / float(sim_reps), 4),
        "p_h_sup_mcnemar_1sided": round(h_sup_mc1_n / float(sim_reps), 4),
        "p_tango_noninf_gt_m2": round(tango_noninf_m2_n / float(sim_reps), 4),
        "p_ratio_ci95_lt_090": round(ratio_lt_090_n / float(sim_reps), 4),
        "p_h_pareto_90": round(p_p90, 4),
        "p_h_pareto_95": round(p_p95, 4),
        "p_h_pareto_100_sup": round(p_p100, 4),
        "p_a_eval_risk_le_alpha_given_feas": round(float(np.mean(a_risk_ok_list)), 4) if a_risk_ok_list else None,
        "p_b_eval_risk_le_alpha_given_feas": round(float(np.mean(b_risk_ok_list)), 4) if b_risk_ok_list else None,
        "jf_delta_c100_mean_pp": round(float(np.mean(jf_deltas)), 3) if jf_deltas else None,
        "jf_delta_c100_sd_pp": round(float(np.std(jf_deltas)), 3) if jf_deltas else None,
        "jf_rho_mean": round(float(np.mean(jf_rhos)), 5) if jf_rhos else None,
        "full_service_delta_c100_mean_pp": round(float(np.mean(fs_deltas)), 3),
        "p_full_service_a_gt_b": round(fs_a_gt_b_n / float(sim_reps), 4),
        "feas_gate_pass_90": bool(p_jf >= 0.90),
        "power_gate_h_sup_pass": bool(p_jf >= 0.90 and p_sup >= 0.80),
        "power_gate_h_pareto_90_pass": bool(p_jf >= 0.90 and p_p90 >= 0.80),
        "power_gate_h_pareto_95_pass": bool(p_jf >= 0.90 and p_p95 >= 0.80),
        "power_gate_h_pareto_100_sup_pass": bool(p_jf >= 0.90 and p_p100 >= 0.80),
        "n_boot_boundary_validated": int(n_boot_validated),
    }


def run_wp19_joint_power_gate_pair(
    arm_a: Mapping[str, Any],
    arm_b: Mapping[str, Any],
    full_k8_cost_vec: np.ndarray,
    max_err_lut: np.ndarray,
    *,
    n_cal: int = 600,
    n_eval: int = 1100,
    budget_frac: float = 0.65,
    alpha: float = 0.15,
    sim_reps: int = 10_000,
    sim_chunk: int = 500,
    wt: np.ndarray | None = None,
    seed: int = 20261215,
    cost_key: str = "tok",
    cost_tail_sigma: float = 0.0,
    cost_attenuation_frac: float = 0.0,
    c100_win_attenuation_frac: float = 0.0,
) -> dict[str, Any]:
    """Run WP19 Issue #87 joint G3 power gate (Cal->Eval feasibility, risk, Tango >-2pp & ratio <0.90)."""
    aa = np.asarray(arm_a["acc"], dtype=bool)
    ay = np.asarray(arm_a["acc"], dtype=bool) & np.asarray(arm_a["corr"], dtype=bool)
    at = np.asarray(arm_a[cost_key], dtype=np.float64).copy()

    ba = np.asarray(arm_b["acc"], dtype=bool)
    by = np.asarray(arm_b["acc"], dtype=bool) & np.asarray(arm_b["corr"], dtype=bool)
    bt = np.asarray(arm_b[cost_key], dtype=np.float64).copy()

    k8 = np.asarray(full_k8_cost_vec, dtype=np.float64).copy()
    n_pop = k8.shape[0]
    if max_err_lut.shape[0] <= n_cal:
        raise ValueError(f"max_err_lut length {max_err_lut.shape[0]} must be > n_cal={n_cal}")
    if not (0.0 <= float(cost_attenuation_frac) <= 1.0):
        raise ValueError(f"cost_attenuation_frac must be in [0, 1], got {cost_attenuation_frac}")
    if not (0.0 <= float(c100_win_attenuation_frac) <= 1.0):
        raise ValueError(f"c100_win_attenuation_frac must be in [0, 1], got {c100_win_attenuation_frac}")

    stress_rng = np.random.default_rng(seed + 777)
    if cost_attenuation_frac > 0.0:
        # Shrink positive per-cell savings of A relative to B toward B without artificially inflating B.
        diff_save = bt - at
        at = at + float(cost_attenuation_frac) * np.maximum(0.0, diff_save)
    if c100_win_attenuation_frac > 0.0:
        # Attenuate a random subset of A-only correct hits toward B (or abstain if B abstained).
        a_only_y = ay & (~by)
        drop_mask = a_only_y & (stress_rng.random(ay.shape) < float(c100_win_attenuation_frac))
        ay = ay & (~drop_mask)
        aa = aa & (~(drop_mask & (~ba)))

    aa_t, ay_t, at_t = aa.T.astype(np.float64), ay.T.astype(np.float64), at.T.astype(np.float64)
    ba_t, by_t, bt_t = ba.T.astype(np.float64), by.T.astype(np.float64), bt.T.astype(np.float64)

    if wt is None:
        wt = build_bootstrap_weights(n_eval, n_boot=2000, seed=20261214)
    n_boot = wt.shape[0]
    boot_thresh = n_boot // 40

    # Optional lognormal heavy-tail problem cost dispersion preserving mean 1.0 on K8
    pop_tail_scale = np.ones(n_pop, dtype=np.float64)
    if cost_tail_sigma > 0.0:
        sig = float(cost_tail_sigma)
        pop_tail_scale = np.exp(stress_rng.normal(loc=-0.5 * sig * sig, scale=sig, size=n_pop))
        at_t = at_t * pop_tail_scale[:, None]
        bt_t = bt_t * pop_tail_scale[:, None]
        k8 = k8 * pop_tail_scale
        at = at_t.T
        bt = bt_t.T

    outer_rng = np.random.default_rng(seed)

    a_cal_infeas_n = b_cal_infeas_n = 0
    a_zero_cov_n = b_zero_cov_n = 0
    a_eval_over_n = b_eval_over_n = 0
    a_eval_risk_fail_n = b_eval_risk_fail_n = 0
    a_feas_n = b_feas_n = j_feas_n = a_only_feas_b_infeas_n = 0
    a_cal_cert_n = b_cal_cert_n = j_cal_cert_n = 0
    a_pos_cov_n = b_pos_cov_n = j_pos_cov_n = 0
    a_eval_risk_ok_n = b_eval_risk_ok_n = j_eval_risk_ok_n = 0
    a_all_pass_n = b_all_pass_n = j_all_pass_n = 0

    h_pareto_90_n = 0
    wp19_primary_n = 0
    wp19_secondary_sup_n = 0
    tango_noninf_m2_n = 0
    ratio_lt_090_n = 0
    jf_deltas: list[float] = []
    jf_rhos: list[float] = []
    fs_deltas: list[float] = []

    for start in range(0, sim_reps, sim_chunk):
        bs = min(sim_chunk, sim_reps - start)
        idx_cal = outer_rng.integers(0, n_pop, size=(bs, n_cal), dtype=np.int32)
        idx_ev = outer_rng.integers(0, n_pop, size=(bs, n_eval), dtype=np.int32)

        row_off = np.arange(bs, dtype=np.int64)[:, None] * n_pop
        cm = np.bincount((idx_cal.astype(np.int64) + row_off).ravel(), minlength=bs * n_pop).reshape(
            bs, n_pop
        ).astype(np.float64)
        cal_k8_mean = np.mean(k8[idx_cal], axis=1)
        ev_k8_mean = np.mean(k8[idx_ev], axis=1)

        a_cert, a_idx = vectorized_select_ltt_arm(
            np.rint(cm @ aa_t).astype(np.int32),
            np.rint(cm @ ay_t).astype(np.int32),
            (cm @ at_t) / float(n_cal),
            cal_k8_mean,
            max_err_lut,
            budget_frac,
        )
        b_cert, b_idx = vectorized_select_ltt_arm(
            np.rint(cm @ ba_t).astype(np.int32),
            np.rint(cm @ by_t).astype(np.int32),
            (cm @ bt_t) / float(n_cal),
            cal_k8_mean,
            max_err_lut,
            budget_frac,
        )

        a_sel = np.maximum(0, a_idx)[:, None]
        b_sel = np.maximum(0, b_idx)[:, None]

        a_ev_acc = aa[a_sel, idx_ev]
        a_ev_y = ay[a_sel, idx_ev]
        a_ev_cost = at[a_sel, idx_ev].astype(np.float64)
        a_acc_sum = np.sum(a_ev_acc, axis=1)
        a_y_sum = np.sum(a_ev_y, axis=1)
        a_ev_mean_cost = np.mean(a_ev_cost, axis=1)
        a_within_b = a_ev_mean_cost <= (budget_frac * ev_k8_mean + 1e-9)
        a_feas = a_cert & (a_acc_sum > 0) & a_within_b
        a_risk_ok = np.where(a_acc_sum > 0, (a_acc_sum - a_y_sum) <= (alpha * a_acc_sum + 1e-12), False)

        b_ev_acc = ba[b_sel, idx_ev]
        b_ev_y = by[b_sel, idx_ev]
        b_ev_cost = bt[b_sel, idx_ev].astype(np.float64)
        b_acc_sum = np.sum(b_ev_acc, axis=1)
        b_y_sum = np.sum(b_ev_y, axis=1)
        b_ev_mean_cost = np.mean(b_ev_cost, axis=1)
        b_within_b = b_ev_mean_cost <= (budget_frac * ev_k8_mean + 1e-9)
        b_feas = b_cert & (b_acc_sum > 0) & b_within_b
        b_risk_ok = np.where(b_acc_sum > 0, (b_acc_sum - b_y_sum) <= (alpha * b_acc_sum + 1e-12), False)

        a_cal_infeas_n += int(np.sum(~a_cert))
        b_cal_infeas_n += int(np.sum(~b_cert))
        a_zero_cov_n += int(np.sum(a_cert & (a_acc_sum == 0)))
        b_zero_cov_n += int(np.sum(b_cert & (b_acc_sum == 0)))
        a_eval_over_n += int(np.sum(a_cert & (a_acc_sum > 0) & (~a_within_b)))
        b_eval_over_n += int(np.sum(b_cert & (b_acc_sum > 0) & (~b_within_b)))
        a_eval_risk_fail_n += int(np.sum(a_feas & (~a_risk_ok)))
        b_eval_risk_fail_n += int(np.sum(b_feas & (~b_risk_ok)))

        a_pos_cov = a_cert & (a_acc_sum > 0)
        b_pos_cov = b_cert & (b_acc_sum > 0)
        a_cal_cert_n += int(np.sum(a_cert))
        b_cal_cert_n += int(np.sum(b_cert))
        j_cal_cert_n += int(np.sum(a_cert & b_cert))
        a_pos_cov_n += int(np.sum(a_pos_cov))
        b_pos_cov_n += int(np.sum(b_pos_cov))
        j_pos_cov_n += int(np.sum(a_pos_cov & b_pos_cov))
        a_eval_risk_ok_n += int(np.sum(a_pos_cov & a_risk_ok))
        b_eval_risk_ok_n += int(np.sum(b_pos_cov & b_risk_ok))
        j_eval_risk_ok_n += int(np.sum(a_pos_cov & b_pos_cov & a_risk_ok & b_risk_ok))
        a_all_pass_n += int(np.sum(a_feas & a_risk_ok))
        b_all_pass_n += int(np.sum(b_feas & b_risk_ok))
        j_all_pass_n += int(np.sum(a_feas & b_feas & a_risk_ok & b_risk_ok))

        a_fs_c100 = np.where(a_feas, 100.0 * a_y_sum / float(n_eval), 0.0)
        b_fs_c100 = np.where(b_feas, 100.0 * b_y_sum / float(n_eval), 0.0)
        fs_deltas.extend((a_fs_c100 - b_fs_c100).tolist())

        both = a_feas & b_feas
        a_feas_n += int(np.sum(a_feas))
        b_feas_n += int(np.sum(b_feas))
        j_feas_n += int(np.sum(both))
        a_only_feas_b_infeas_n += int(np.sum(a_feas & (~b_feas)))

        both_pos = np.flatnonzero(both)
        if len(both_pos) == 0:
            continue

        n10_sub = np.sum(a_ev_y[both_pos] & (~b_ev_y[both_pos]), axis=1, dtype=np.int32)
        n01_sub = np.sum((~a_ev_y[both_pos]) & b_ev_y[both_pos], axis=1, dtype=np.int32)
        dc_sub = 100.0 * (n10_sub - n01_sub) / float(n_eval)

        a_cost_sub = a_ev_cost[both_pos]
        b_cost_sub = b_ev_cost[both_pos]
        rho_sub = np.sum(a_cost_sub, axis=1) / np.maximum(1e-9, np.sum(b_cost_sub, axis=1))
        jf_deltas.extend(dc_sub.tolist())
        jf_rhos.extend(rho_sub.tolist())

        tango_lo_sub = np.array(
            [tango_lower_c100_cached(n_eval, int(n10), int(n01)) for n10, n01 in zip(n10_sub, n01_sub, strict=True)],
            dtype=np.float64,
        )
        a_boot = a_cost_sub @ wt.T
        b_boot = b_cost_sub @ wt.T
        ok_90 = _ratio_ci95_threshold_mask(a_boot, b_boot, 0.90, inclusive=False, boot_thresh=boot_thresh)

        both_risk_ok = a_risk_ok[both_pos] & b_risk_ok[both_pos]
        tango_noninf_m2_n += int(np.sum(tango_lo_sub > -2.0))
        ratio_lt_090_n += int(np.sum(ok_90))
        pareto_ok = (tango_lo_sub > -2.0) & ok_90
        h_pareto_90_n += int(np.sum(pareto_ok))
        wp19_primary_n += int(np.sum(pareto_ok & both_risk_ok))
        wp19_secondary_sup_n += int(np.sum((tango_lo_sub > 0.0) & (dc_sub >= 1.0) & both_risk_ok))

    p_jf = j_feas_n / float(sim_reps)
    p_prim = wp19_primary_n / float(sim_reps)
    p_sec = wp19_secondary_sup_n / float(sim_reps)
    return {
        "n_cal": int(n_cal),
        "n_eval": int(n_eval),
        "n_total": int(n_cal + n_eval),
        "sim_reps": int(sim_reps),
        "n_boot": int(n_boot),
        "cost_key": cost_key,
        "cost_tail_sigma": float(cost_tail_sigma),
        "cost_attenuation_frac": float(cost_attenuation_frac),
        "c100_win_attenuation_frac": float(c100_win_attenuation_frac),
        "p_a_feasible": round(a_feas_n / float(sim_reps), 4),
        "p_b_feasible": round(b_feas_n / float(sim_reps), 4),
        "p_joint_feasible": round(p_jf, 4),
        "p_joint_all_conditions_pass": round(j_all_pass_n / float(sim_reps), 4),
        "p_a_only_feasible_b_infeas": round(a_only_feas_b_infeas_n / float(sim_reps), 4),
        "stage_pass_rates": {
            "arm_a": {
                "cal_certified": round(a_cal_cert_n / float(sim_reps), 4),
                "positive_coverage": round(a_pos_cov_n / float(sim_reps), 4),
                "eval_budget_ok": round(a_feas_n / float(sim_reps), 4),
                "eval_risk_ok": round(a_eval_risk_ok_n / float(sim_reps), 4),
                "all_conditions_pass": round(a_all_pass_n / float(sim_reps), 4),
            },
            "arm_b": {
                "cal_certified": round(b_cal_cert_n / float(sim_reps), 4),
                "positive_coverage": round(b_pos_cov_n / float(sim_reps), 4),
                "eval_budget_ok": round(b_feas_n / float(sim_reps), 4),
                "eval_risk_ok": round(b_eval_risk_ok_n / float(sim_reps), 4),
                "all_conditions_pass": round(b_all_pass_n / float(sim_reps), 4),
            },
            "joint": {
                "cal_certified": round(j_cal_cert_n / float(sim_reps), 4),
                "positive_coverage": round(j_pos_cov_n / float(sim_reps), 4),
                "eval_budget_ok": round(p_jf, 4),
                "eval_risk_ok": round(j_eval_risk_ok_n / float(sim_reps), 4),
                "all_conditions_pass": round(j_all_pass_n / float(sim_reps), 4),
            },
        },
        "failure_breakdown": {
            "p_a_cal_infeas": round(a_cal_infeas_n / float(sim_reps), 4),
            "p_b_cal_infeas": round(b_cal_infeas_n / float(sim_reps), 4),
            "p_a_zero_cov": round(a_zero_cov_n / float(sim_reps), 4),
            "p_b_zero_cov": round(b_zero_cov_n / float(sim_reps), 4),
            "p_a_eval_over_budget": round(a_eval_over_n / float(sim_reps), 4),
            "p_b_eval_over_budget": round(b_eval_over_n / float(sim_reps), 4),
            "p_a_eval_risk_gt_alpha": round(a_eval_risk_fail_n / float(sim_reps), 4),
            "p_b_eval_risk_gt_alpha": round(b_eval_risk_fail_n / float(sim_reps), 4),
        },
        "p_tango_noninf_gt_m2": round(tango_noninf_m2_n / float(sim_reps), 4),
        "p_ratio_ci95_lt_090": round(ratio_lt_090_n / float(sim_reps), 4),
        "p_h_pareto_90": round(h_pareto_90_n / float(sim_reps), 4),
        "p_wp19_primary_uncond": round(p_prim, 4),
        "p_wp19_secondary_sup": round(p_sec, 4),
        "jf_delta_c100_mean_pp": round(float(np.mean(jf_deltas)), 3) if jf_deltas else None,
        "jf_rho_mean": round(float(np.mean(jf_rhos)), 5) if jf_rhos else None,
        "full_service_delta_c100_mean_pp": round(float(np.mean(fs_deltas)), 3),
        "g3_feas_gate_pass_90": bool(p_jf >= 0.90),
        "g3_primary_power_gate_pass": bool(p_jf >= 0.90 and p_prim >= 0.80),
        "g3_secondary_sup_pass": bool(p_jf >= 0.90 and p_sec >= 0.80),
    }
