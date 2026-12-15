"""WP-18 Phase 2 Step 3 & Step 4: One-Shot Pilot-300 Screening & Target-Population 10k Power Sizing.

Strictly offline (0 API / 0 GPU) and strictly anti-peeking:
  - Evaluates ONLY the DevMath-711 pre-frozen working points on Pilot-300 (N=300):
      * Full_PACT_H8 (2->4->6->8): idx=18, tau=fixed40_taus(8)[18] (~0.432137)
      * Fixed_K6_ExactStop_H6 (2->4->6): idx=16, tau=fixed40_taus(6)[16] (~0.375165)
  - NEVER re-tunes thresholds on Pilot-300.
  - Verifies 0 Exact-Stop mismatches across all 300 x 40 evaluations for H=8 and H=6.
  - Uses full frozen 18.0 v2_online symbolic strict grading + exact total USD billing
    (generation tokens + carried-forward retry waste + BF16 p_adapt PRM GPU seconds).
  - Runs 10,000-rep x 20,000-boot target-population power simulation (both i.i.d. and
    source-stratified) across candidate (N_cal, N_eval) designs.

Outputs under ``results/pact_wp18/pilot300/``:
  - ``wp18_pilot300_report.json``
  - ``WP18_PILOT300_SCREENING_REPORT.md``
  - ``fig_pilot300_screening.png``
  - ``pilot300_needs_audit.jsonl`` (if any NEEDS_AUDIT traces occur)
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact.math_equivalence import offline_grade_math_answer
from scripts.build_wp18_pilot300_dataset import (
    PILOT300_DIR,
    PILOT_SOURCE_QUOTAS,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp18_18_1_mainline_offline import (
    BOOT_REPS,
    LTT_DELTA,
    SIM_CHUNK,
    SIM_REPS,
    _build_bootstrap_weights,
    _precompute_max_allowed_errors,
    _run_formal_ci_mc_config,
    _tango_lower_c100,
    _vectorized_select_arm,
)
from scripts.run_wp18_round1_eval import compute_call_cost_usd
from scripts.wp16_evaluators import evaluate_5arm_paths
from scripts.wp17_common import load_jsonl, sha256_file, write_jsonl
from scripts.wp18_core import (
    clip01,
    evaluate_sfpg_for_path,
    fixed40_taus,
    paired_binary_score_ci,
    paired_cost_ratio_bootstrap,
    summarize_sfpg_records,
)

LOCK_PATH = PILOT300_DIR / "wp18_pilot300_protocol_lock.json"
TRACES_PATH = PILOT300_DIR / "traces_k8.jsonl"
PRM_DIR = PILOT300_DIR / "prm"

POWER_GRID: tuple[tuple[int, int], ...] = (
    (800, 1200),
    (1000, 1400),
    (1200, 1600),
    (1400, 1600),
    (1600, 1800),
    (1800, 2200),
)


def evaluate_pilot_screening_gates(
    *,
    pact_acc_n: int,
    k6_acc_n: int,
    pact_risk_pct: float | None,
    k6_risk_pct: float | None,
    pact_mean_usd: float,
    k6_mean_usd: float,
    full_k8_mean_usd: float,
    delta_c100_pp: float,
    rho_usd: float,
) -> dict[str, Any]:
    """Check the 5 pre-registered WP-18 Pilot-300 one-shot screening gates."""
    g1 = bool(pact_acc_n > 0 and k6_acc_n > 0)
    g2 = bool(
        pact_risk_pct is not None
        and k6_risk_pct is not None
        and float(pact_risk_pct) <= 10.0 + 1e-12
        and float(k6_risk_pct) <= 10.0 + 1e-12
    )
    budget_cap = 0.65 * float(full_k8_mean_usd)
    g3 = bool(pact_mean_usd <= budget_cap + 1e-12 and k6_mean_usd <= budget_cap + 1e-12)
    g4 = bool(delta_c100_pp > -2.0)
    g5 = bool(rho_usd <= 0.90 + 1e-12)
    gates = {
        "positive_coverage_both_arms": g1,
        "eval_observed_risk_le_10pct": g2,
        "mean_actual_usd_le_065_k8": g3,
        "paired_delta_c100_gt_minus2pp": g4,
        "actual_usd_cost_ratio_le_090": g5,
    }
    return {
        "all_passed": all(gates.values()),
        "gates": gates,
        "budget_cap_usd": round(budget_cap, 6),
    }


def _summarize_pilot_arm(
    arm_name: str,
    acc_vec: np.ndarray,
    corr_vec: np.ndarray,
    cost_vec: np.ndarray,
    tok_vec: np.ndarray,
    exit_k_vec: np.ndarray | None,
    full_k8_mean_usd: float,
    full_k8_mean_tok: float,
) -> dict[str, Any]:
    n = len(acc_vec)
    acc_b = np.asarray(acc_vec, dtype=bool)
    corr_b = acc_b & np.asarray(corr_vec, dtype=bool)
    err_b = acc_b & (~corr_b)

    acc_n = int(np.sum(acc_b))
    y_n = int(np.sum(corr_b))
    w_n = int(np.sum(err_b))
    risk_pct = round(100.0 * w_n / acc_n, 2) if acc_n > 0 else None
    mean_usd = float(np.mean(cost_vec))
    tot_usd = float(np.sum(cost_vec))
    mean_tok = float(np.mean(tok_vec))
    return {
        "arm": arm_name,
        "n": n,
        "accepted_n": acc_n,
        "correct_n": y_n,
        "wrong_n": w_n,
        "abstain_n": n - acc_n,
        "coverage_pct": round(100.0 * acc_n / max(1, n), 2),
        "c100": round(100.0 * y_n / max(1, n), 2),
        "w100": round(100.0 * w_n / max(1, n), 2),
        "risk_pct": risk_pct,
        "mean_usd": round(mean_usd, 6),
        "total_usd": round(tot_usd, 5),
        "usd_frac_of_full_k8": round(mean_usd / max(1e-12, full_k8_mean_usd), 4),
        "mean_tokens": round(mean_tok, 1),
        "tok_frac_of_full_k8": round(mean_tok / max(1e-12, full_k8_mean_tok), 4),
        "mean_stop_k": round(float(np.mean(exit_k_vec)), 3) if exit_k_vec is not None else None,
    }


def _evaluate_paired_comparison(
    gids: list[str],
    y_pact: np.ndarray,
    y_k6: np.ndarray,
    c_pact: np.ndarray,
    c_k6: np.ndarray,
    t_pact: np.ndarray,
    t_k6: np.ndarray,
) -> dict[str, Any]:
    yp = np.asarray(y_pact, dtype=bool)
    yk = np.asarray(y_k6, dtype=bool)
    n11 = int(np.sum(yp & yk))
    n10 = int(np.sum(yp & (~yk)))
    n01 = int(np.sum((~yp) & yk))
    n00 = int(np.sum((~yp) & (~yk)))
    tango = paired_binary_score_ci(n11, n10, n01, n00, alpha=0.05)
    rho_usd = paired_cost_ratio_bootstrap(gids, c_pact, c_k6, n_boot=BOOT_REPS, ci_level=0.95, seed=20261214)
    rho_tok = paired_cost_ratio_bootstrap(gids, t_pact, t_k6, n_boot=BOOT_REPS, ci_level=0.95, seed=20261214)
    mean_usd_diff = float(np.mean(c_pact - c_k6))
    return {
        "n": len(gids),
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "discordant_n": n10 + n01,
        "discordant_rate": round((n10 + n01) / max(1, len(gids)), 4),
        "delta_c100_pp": round(float(tango["diff_c100"]), 2),
        "tango_ci95_c100": [round(float(tango["ci_lo_c100"]), 2), round(float(tango["ci_hi_c100"]), 2)],
        "mean_usd_diff_pact_minus_k6": round(mean_usd_diff, 6),
        "rho_usd": round(float(rho_usd["rho"]), 4) if rho_usd["rho"] is not None else None,
        "rho_usd_boot95_ci": (
            [round(float(rho_usd["ci_lo"]), 4), round(float(rho_usd["ci_hi"]), 4)]
            if rho_usd["ci_lo"] is not None
            else None
        ),
        "rho_tok": round(float(rho_tok["rho"]), 4) if rho_tok["rho"] is not None else None,
        "rho_tok_boot95_ci": (
            [round(float(rho_tok["ci_lo"]), 4), round(float(rho_tok["ci_hi"]), 4)]
            if rho_tok["ci_lo"] is not None
            else None
        ),
    }


def allocate_proportional_with_replacement(weights: dict[str, int], total_n: int) -> dict[str, int]:
    """Allocate integer MC sample counts proportionally across sorted keys via largest remainder."""
    keys = sorted(weights)
    total_w = sum(max(0, int(weights[k])) for k in keys)
    if total_n < 0 or total_w <= 0:
        raise ValueError(f"Invalid total_n={total_n} or weights={weights}")
    if total_n == 0:
        return {k: 0 for k in keys}
    exact = {k: (float(total_n) * float(weights[k])) / float(total_w) for k in keys}
    alloc = {k: int(exact[k]) for k in keys}
    rem = total_n - sum(alloc.values())
    if rem > 0:
        for k in sorted(keys, key=lambda name: (-(exact[name] - alloc[name]), -int(weights[name]), name))[:rem]:
            alloc[k] += 1
    assert sum(alloc.values()) == total_n
    return alloc


def _run_stratified_ci_mc_config(
    pact_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    k6_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    full_k8_vec: np.ndarray,
    stratum_pos_by_src: dict[str, np.ndarray],
    max_err_lut: np.ndarray,
    *,
    n_cal: int,
    n_eval: int,
    budget_frac: float,
    alpha: float,
    outer_rng: np.random.Generator,
    wt: np.ndarray,
) -> dict[str, Any]:
    """Run 10k-rep MC preserving exact target-population source proportions (207:50:43)."""
    pa, py, pt = pact_arrays
    ka, ky, kt = k6_arrays
    n_pop = full_k8_vec.shape[0]
    pa_t, py_t, pt_t = pa.T.astype(np.float64), py.T.astype(np.float64), pt.T.astype(np.float64)
    ka_t, ky_t, kt_t = ka.T.astype(np.float64), ky.T.astype(np.float64), kt.T.astype(np.float64)

    cal_alloc = allocate_proportional_with_replacement(PILOT_SOURCE_QUOTAS, n_cal)
    eval_alloc = allocate_proportional_with_replacement(PILOT_SOURCE_QUOTAS, n_eval)
    srcs_sorted = sorted(PILOT_SOURCE_QUOTAS)
    n_boot = wt.shape[0]
    boot_thresh = n_boot // 40

    p_feas_n = 0
    k_feas_n = 0
    j_feas_n = 0
    point_screen_n = 0
    pass_tango_n = 0
    pass_both_ci_n = 0
    pass_both_risk10_n = 0
    jf_deltas_pp: list[float] = []
    jf_rhos: list[float] = []

    def _draw_strat(bs_n: int, alloc: dict[str, int]) -> np.ndarray:
        parts = []
        for s in srcs_sorted:
            pool_idx = stratum_pos_by_src[s]
            q_s = int(alloc[s])
            parts.append(pool_idx[outer_rng.integers(0, len(pool_idx), size=(bs_n, q_s), dtype=np.int32)])
        return np.concatenate(parts, axis=1)

    for start in range(0, SIM_REPS, SIM_CHUNK):
        bs = min(SIM_CHUNK, SIM_REPS - start)
        idx_cal = _draw_strat(bs, cal_alloc)
        idx_ev = _draw_strat(bs, eval_alloc)

        row_off = np.arange(bs, dtype=np.int64)[:, None] * n_pop
        cm = np.bincount((idx_cal.astype(np.int64) + row_off).ravel(), minlength=bs * n_pop).reshape(bs, n_pop).astype(np.float64)
        cal_k8_mean = np.mean(full_k8_vec[idx_cal], axis=1)
        ev_k8_mean = np.mean(full_k8_vec[idx_ev], axis=1)

        p_cert, p_idx = _vectorized_select_arm(
            np.rint(cm @ pa_t).astype(np.int32),
            np.rint(cm @ py_t).astype(np.int32),
            (cm @ pt_t) / float(n_cal),
            cal_k8_mean,
            max_err_lut,
            budget_frac,
        )
        k_cert, k_idx = _vectorized_select_arm(
            np.rint(cm @ ka_t).astype(np.int32),
            np.rint(cm @ ky_t).astype(np.int32),
            (cm @ kt_t) / float(n_cal),
            cal_k8_mean,
            max_err_lut,
            budget_frac,
        )

        p_sel = np.maximum(0, p_idx)[:, None]
        k_sel = np.maximum(0, k_idx)[:, None]

        p_ev_acc_vec = pa[p_sel, idx_ev]
        p_ev_y_vec = py[p_sel, idx_ev]
        p_ev_tok_vec = pt[p_sel, idx_ev].astype(np.float64)
        p_ev_acc_sum = np.sum(p_ev_acc_vec, axis=1)
        p_ev_y_sum = np.sum(p_ev_y_vec, axis=1)
        p_feas = p_cert & (p_ev_acc_sum > 0) & (np.mean(p_ev_tok_vec, axis=1) <= (budget_frac * ev_k8_mean + 1e-9))
        p_risk_ok = (p_ev_acc_sum - p_ev_y_sum) <= (alpha * p_ev_acc_sum + 1e-12)

        k_ev_acc_vec = ka[k_sel, idx_ev]
        k_ev_y_vec = ky[k_sel, idx_ev]
        k_ev_tok_vec = kt[k_sel, idx_ev].astype(np.float64)
        k_ev_acc_sum = np.sum(k_ev_acc_vec, axis=1)
        k_ev_y_sum = np.sum(k_ev_y_vec, axis=1)
        k_feas = k_cert & (k_ev_acc_sum > 0) & (np.mean(k_ev_tok_vec, axis=1) <= (budget_frac * ev_k8_mean + 1e-9))
        k_risk_ok = (k_ev_acc_sum - k_ev_y_sum) <= (alpha * k_ev_acc_sum + 1e-12)

        both = p_feas & k_feas
        p_feas_n += int(np.sum(p_feas))
        k_feas_n += int(np.sum(k_feas))
        j_feas_n += int(np.sum(both))

        n10_vec = np.sum(p_ev_y_vec & (~k_ev_y_vec), axis=1, dtype=np.int32)
        n01_vec = np.sum((~p_ev_y_vec) & k_ev_y_vec, axis=1, dtype=np.int32)
        dc100_vec = 100.0 * (n10_vec - n01_vec) / float(n_eval)
        rho_vec = np.sum(p_ev_tok_vec, axis=1) / np.maximum(1e-9, np.sum(k_ev_tok_vec, axis=1))
        point_screen_n += int(np.sum(both & (dc100_vec >= -2.0) & (np.sum(p_ev_tok_vec, axis=1) <= 0.9 * np.sum(k_ev_tok_vec, axis=1))))

        for r_i in np.flatnonzero(both):
            jf_deltas_pp.append(float(dc100_vec[r_i]))
            jf_rhos.append(float(rho_vec[r_i]))

        tango_lo = np.array(
            [_tango_lower_c100(n_eval, int(n10_vec[i]), int(n01_vec[i])) if both[i] else -999.0 for i in range(bs)],
            dtype=np.float64,
        )
        need = both & (tango_lo > -2.0)
        pass_tango_n += int(np.sum(need))

        need_idx = np.flatnonzero(need)
        if len(need_idx) > 0:
            p_sub = p_ev_tok_vec[need_idx]
            k_sub = k_ev_tok_vec[need_idx]
            diff_mat = (10.0 * p_sub - 9.0 * k_sub) @ wt.T
            ge_count = np.sum(diff_mat >= 0.0, axis=1)
            ci_ok = ge_count < boot_thresh
            for q in np.flatnonzero(ge_count == boot_thresh):
                boot_ratios = (wt @ p_sub[q]) / (wt @ k_sub[q])
                ci_ok[q] = bool(np.quantile(boot_ratios, 0.975) < 0.90)

            pass_both_ci_n += int(np.sum(ci_ok))
            both_risk = p_risk_ok[need_idx] & k_risk_ok[need_idx]
            pass_both_risk10_n += int(np.sum(ci_ok & both_risk))

    return {
        "sampling": "stratified_207_50_43",
        "n_cal": n_cal,
        "n_eval": n_eval,
        "reps": SIM_REPS,
        "n_boot": n_boot,
        "feasible_count": j_feas_n,
        "point_screen_count": point_screen_n,
        "pass_tango_delta_count": pass_tango_n,
        "pass_both_ci_count": pass_both_ci_n,
        "pass_both_extra_risk10_count": pass_both_risk10_n,
        "p_pact_feasible": round(p_feas_n / float(SIM_REPS), 4),
        "p_k6_feasible": round(k_feas_n / float(SIM_REPS), 4),
        "p_joint_feasible": round(j_feas_n / float(SIM_REPS), 4),
        "p_tango_noninf_gt_m2": round(pass_tango_n / float(SIM_REPS), 4),
        "p_joint_ci_pass": round(pass_both_ci_n / float(SIM_REPS), 4),
        "p_joint_ci_pass_extra_eval_risk_le_10": round(pass_both_risk10_n / float(SIM_REPS), 4),
        "jf_delta_c100_mean_pp": round(float(np.mean(jf_deltas_pp)), 2) if jf_deltas_pp else None,
        "jf_delta_c100_sd_pp": round(float(np.std(jf_deltas_pp)), 2) if jf_deltas_pp else None,
        "jf_delta_c100_p10_p90_pp": (
            [round(float(np.percentile(jf_deltas_pp, 10)), 2), round(float(np.percentile(jf_deltas_pp, 90)), 2)]
            if jf_deltas_pp
            else None
        ),
        "jf_rho_mean": round(float(np.mean(jf_rhos)), 4) if jf_rhos else None,
        "power_uncond_point_noninf_m2pp_and_rho_le_090": round(point_screen_n / float(SIM_REPS), 4),
    }


def _plot_screening_figure(
    out_path: Path,
    *,
    res_pact: dict[str, Any],
    res_k6: dict[str, Any],
    idx_pact: int,
    idx_k6: int,
    full_k8_mean_usd: float,
    source_rows: list[dict[str, Any]],
    sim_strat_rows: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)

    # Panel A: Pilot-300 empirical Pareto frontier (C100 vs USD/K8) + frozen dev points
    ax = axes[0]
    p_x = np.mean(res_pact["pact_cost"], axis=1) / max(1e-12, full_k8_mean_usd)
    p_y = 100.0 * np.mean(res_pact["pact_acc"] & res_pact["pact_corr"], axis=1)
    k_x = np.mean(res_k6["exact_cost"], axis=1) / max(1e-12, full_k8_mean_usd)
    k_y = 100.0 * np.mean(res_k6["exact_acc"] & res_k6["exact_corr"], axis=1)
    ax.plot(p_x, p_y, "-", color="#1f77b4", lw=1.6, alpha=0.85, label="Full-PACT (2->4->6->8)")
    ax.plot(k_x, k_y, "--", color="#d62728", lw=1.6, alpha=0.85, label="Fixed_K6_ExactStop (2->4->6)")
    ax.scatter([p_x[idx_pact]], [p_y[idx_pact]], color="#1f77b4", s=70, zorder=5, edgecolor="black", label=f"PACT idx={idx_pact}")
    ax.scatter([k_x[idx_k6]], [k_y[idx_k6]], color="#d62728", marker="s", s=65, zorder=5, edgecolor="black", label=f"K6 idx={idx_k6}")
    ax.axvline(0.65, color="#555555", ls=":", lw=1.2, label="0.65x K8 cap")
    ax.set_xlabel("Actual Mean USD / Full-K8 USD")
    ax.set_ylabel("C100 (%)")
    ax.set_title("A. Pilot-300 Frontier (Dev-Frozen Points)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: Source-stratified C100 & USD cost ratio
    ax = axes[1]
    labels = [r["source_pool"] for r in source_rows]
    x_pos = np.arange(len(labels))
    w = 0.34
    pact_c = [r["pact_c100"] for r in source_rows]
    k6_c = [r["k6_c100"] for r in source_rows]
    ax.bar(x_pos - w / 2, pact_c, width=w, color="#1f77b4", alpha=0.85, label="Full-PACT C100")
    ax.bar(x_pos + w / 2, k6_c, width=w, color="#d62728", alpha=0.85, label="Fixed_K6 C100")
    for xi, row in enumerate(source_rows):
        ax.text(xi, max(row["pact_c100"], row["k6_c100"]) + 1.5, f"rho={row['rho_usd']:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x_pos, labels)
    ax.set_ylabel("C100 (%)")
    ax.set_title("B. Source-Stratified C100 & USD Ratio")
    ax.set_ylim(0, max([*pact_c, *k6_c, 60]) + 12)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Step 4 10k-rep target-population power curve (stratified)
    ax = axes[2]
    xs = np.arange(len(sim_strat_rows))
    tick_lbls = [f"{r['n_cal']}+{r['n_eval']}" for r in sim_strat_rows]
    feas = [100.0 * r["p_joint_feasible"] for r in sim_strat_rows]
    tango = [100.0 * r["p_tango_noninf_gt_m2"] for r in sim_strat_rows]
    joint_ci = [100.0 * r["p_joint_ci_pass"] for r in sim_strat_rows]
    ax.plot(xs, feas, "o-", color="#2ca02c", lw=1.6, label="Joint Feasible (>=90% gate)")
    ax.plot(xs, tango, "s--", color="#ff7f0e", lw=1.5, label="Tango 95% CI > -2pp")
    ax.plot(xs, joint_ci, "D-", color="#1f77b4", lw=2.0, label="Joint CI Pass (>=80% gate)")
    ax.axhline(90.0, color="#2ca02c", ls=":", lw=1.0)
    ax.axhline(80.0, color="#1f77b4", ls=":", lw=1.0)
    ax.set_xticks(xs, tick_lbls, rotation=20)
    ax.set_ylabel("Pass Rate (%) across 10,000 Reps")
    ax.set_title("C. Target-Pop Power (M=80, alpha=0.10)")
    ax.set_ylim(0, 104)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_pilot300_evaluation() -> dict[str, Any]:
    t0 = time.perf_counter()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    probs_path = Path(lock["dataset"]["problems_path"])
    keys_path = Path(lock["dataset"]["answer_key_path"])
    assert sha256_file(probs_path) == lock["dataset"]["problems_sha256"], "Problems SHA-256 mismatch!"
    assert sha256_file(keys_path) == lock["dataset"]["answer_key_sha256"], "Answer key SHA-256 mismatch!"

    for rel_key, rel_path in (
        ("math_equivalence.py", REPO_ROOT / "src" / "ricl_experiment" / "pact" / "math_equivalence.py"),
        ("wp18_core.py", REPO_ROOT / "scripts" / "wp18_core.py"),
        ("wp16_evaluators.py", REPO_ROOT / "scripts" / "wp16_evaluators.py"),
    ):
        assert sha256_file(rel_path) == lock["code_hashes_sha256"][rel_key], f"Code hash mismatch for {rel_key}"

    lora_path = REPO_ROOT / lock["prm"]["lora_dir"] / "adapter_model.safetensors"
    assert sha256_file(lora_path) == lock["prm"]["lora_sha256"], "LoRA weights SHA-256 mismatch!"

    probs = load_jsonl(probs_path)
    keys = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(keys_path)}
    traces = load_jsonl(TRACES_PATH)
    meta_rows = load_jsonl(PRM_DIR / "pilot300_meta.jsonl")
    s2b_rows = load_jsonl(PRM_DIR / "pilot300_stage2b_scores.jsonl")
    s0_rows = load_jsonl(PRM_DIR / "pilot300_stage0_scores.jsonl")
    timing_summary = json.loads((PRM_DIR / "pilot300_timing_summary.json").read_text(encoding="utf-8"))

    assert len(probs) == 300
    assert len(traces) == 2400, f"Expected 2400 traces, got {len(traces)}"
    assert len(meta_rows) == 2400
    assert timing_summary.get("lora_sha256") == lock["prm"]["lora_sha256"], "PRM timing summary LoRA SHA mismatch!"

    meta_map = {str(r["trace_key"]): r for r in meta_rows}
    s2b_map = {str(r["trace_key"]): r for r in s2b_rows}
    s0_map = {str(r["trace_key"]): r for r in s0_rows}

    expected_scored_n = sum(1 for r in meta_rows if not r.get("skip_prm"))
    assert len(s2b_map) == expected_scored_n, f"stage2b count {len(s2b_map)} != expected {expected_scored_n}"
    assert len(s0_map) == expected_scored_n, f"stage0 count {len(s0_map)} != expected {expected_scored_n}"

    # Verify 0 non-finite PRM values
    for tk, srow in s2b_map.items():
        if not math.isfinite(float(srow["ep1_prob"])):
            raise RuntimeError(f"Non-finite stage2b ep1_prob for {tk}")
    for tk, srow in s0_map.items():
        if not math.isfinite(float(srow["prm_last"])):
            raise RuntimeError(f"Non-finite stage0 prm_last for {tk}")

    # Organize traces into canonical interleaved K=8 paths + grade under 18.0 strict & permissive sensitivity
    by_pid: dict[str, dict[tuple[str, int], dict[str, Any]]] = collections.defaultdict(dict)
    for tr in traces:
        by_pid[str(tr["problem_id"])][(str(tr["side"]), int(tr["sample_idx"]))] = tr

    cost_table = lock["cost_table_usd"]
    paths_strict: list[list[dict[str, Any]]] = []
    paths_perm: list[list[dict[str, Any]]] = []
    gids: list[str] = []
    pids: list[str] = []
    src_pools: list[str] = []
    needs_audit_rows: list[dict[str, Any]] = []
    billing_stats = collections.Counter()
    billing_usd_parts = {"gen_usd": 0.0, "retry_waste_usd": 0.0, "prm_gpu_usd": 0.0, "total_usd": 0.0}
    trunc_by_model: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"n": 0, "trunc": 0})

    for p in probs:
        pid = str(p["problem_id"])
        gid = str(p["question_group_id"])
        src_p = str(p.get("source_pool") or p["source"])
        ref = keys[pid]
        pids.append(pid)
        gids.append(gid)
        src_pools.append(src_p)

        seq_s: list[dict[str, Any]] = []
        seq_p: list[dict[str, Any]] = []
        for si in range(4):
            for sd in ("glm53", "minimax31"):
                raw_tr = by_pid[pid][(sd, si)]
                tk = str(raw_tr["trace_key"])
                m_row = meta_map[tk]
                skip_prm = bool(m_row.get("skip_prm"))
                trunc = bool(is_truncated_trace(raw_tr))
                ext = raw_tr.get("extracted_answer")
                model_key = "GLM-5.3-Flash" if sd == "glm53" else "MiniMax-M3.1-Flash"

                trunc_by_model[model_key]["n"] += 1
                if trunc:
                    trunc_by_model[model_key]["trunc"] += 1
                    billing_stats["truncated_traces"] += 1
                if int(raw_tr.get("total_tokens") or 0) <= 0:
                    billing_stats["zero_usage_traces"] += 1
                tel = raw_tr.get("telemetry") or {}
                if int(tel.get("drop_retries") or 0) > 0:
                    billing_stats["traces_with_retries"] += 1

                s2b_entry = s2b_map.get(tk)
                s0_entry = s0_map.get(tk)
                prm_lat_ms = float(s2b_entry["latency_ms"]) if (not skip_prm and s2b_entry is not None) else 0.0
                p_adapt_val = 0.0 if (skip_prm or trunc or s2b_entry is None) else clip01(s2b_entry["ep1_prob"])
                p_zs_val = 0.0 if (skip_prm or trunc or s0_entry is None) else clip01(s0_entry["prm_last"])

                cost_info = compute_call_cost_usd(raw_tr, model_key, cost_table=cost_table, prm_lat_ms=prm_lat_ms)
                rates = cost_table["models_per_1m_tokens"][model_key]
                w_usd = (
                    int(tel.get("retry_waste_prompt_tokens") or 0) * float(rates["input"])
                    + int(tel.get("retry_waste_output_tokens") or 0) * float(rates["output"])
                ) / 1_000_000.0
                billing_usd_parts["retry_waste_usd"] += w_usd
                billing_usd_parts["gen_usd"] += cost_info["gen_usd"] - w_usd
                billing_usd_parts["prm_gpu_usd"] += cost_info["prm_usd"]
                billing_usd_parts["total_usd"] += cost_info["total_usd"]

                if trunc or ext is None or not str(ext).strip():
                    c_strict = False
                    c_perm = False
                    st_strict = "TRUNCATED_OR_EMPTY"
                else:
                    gs = offline_grade_math_answer(str(ext), ref, problem_id=pid, angle_mode="strict")
                    gp = offline_grade_math_answer(str(ext), ref, problem_id=pid, angle_mode="permissive_bare_deg")
                    st_strict = gs.status
                    c_strict = gs.status == "CORRECT"
                    c_perm = gp.status == "CORRECT"
                    if gs.status == "NEEDS_AUDIT":
                        billing_stats["needs_audit_strict"] += 1
                        needs_audit_rows.append(
                            {
                                "problem_id": pid,
                                "question_group_id": gid,
                                "source_pool": src_p,
                                "trace_key": tk,
                                "problem": p["problem"],
                                "reference_answer": ref,
                                "extracted_answer": str(ext),
                                "reason": gs.reason,
                                "audit_source": gs.audit_source,
                                "permissive_status": gp.status,
                            }
                        )

                base_tr = dict(raw_tr)
                base_tr["skip_prm"] = skip_prm
                base_tr["is_length_truncated"] = trunc
                base_tr["reference_answer"] = ref
                base_tr["_eval_p_adapt"] = p_adapt_val
                base_tr["_eval_p_zs"] = p_zs_val
                base_tr["_eval_total_usd"] = float(cost_info["total_usd"])
                base_tr["_grade_status_strict"] = st_strict

                tr_s = dict(base_tr)
                tr_s["correct"] = bool(c_strict)
                seq_s.append(tr_s)

                tr_p = dict(base_tr)
                tr_p["correct"] = bool(c_perm)
                seq_p.append(tr_p)

        paths_strict.append(seq_s)
        paths_perm.append(seq_p)

    if needs_audit_rows:
        write_jsonl(PILOT300_DIR / "pilot300_needs_audit.jsonl", needs_audit_rows)

    billing_stats["permissive_bare_deg_diff_traces"] = sum(
        1
        for seq_s, seq_p in zip(paths_strict, paths_perm, strict=True)
        for ts, tp in zip(seq_s, seq_p, strict=True)
        if bool(ts["correct"]) != bool(tp["correct"])
    )

    taus_h8 = np.asarray(fixed40_taus(8), dtype=np.float64)
    taus_h6 = np.asarray(fixed40_taus(6), dtype=np.float64)
    idx_pact = int(lock["budget_and_ltt"]["Full_PACT_H8"]["chosen_idx"])
    idx_k6 = int(lock["budget_and_ltt"]["Fixed_K6_ExactStop_H6"]["chosen_idx"])

    # Primary USD-cost & p_adapt evaluation under 18.0 strict
    res_pact = evaluate_5arm_paths(
        paths_strict,
        score_fn=lambda t: float(t["_eval_p_adapt"]),
        checkpoints=(2, 4, 6, 8),
        taus=taus_h8,
        m=1.0,
        het_tier1_agree=True,
        assert_exact=True,
        cluster_mode="v2_online",
        trace_cost_fn=lambda t: float(t["_eval_total_usd"]),
    )
    res_k6 = evaluate_5arm_paths(
        paths_strict,
        score_fn=lambda t: float(t["_eval_p_adapt"]),
        checkpoints=(2, 4, 6),
        taus=taus_h6,
        m=1.0,
        het_tier1_agree=True,
        assert_exact=True,
        cluster_mode="v2_online",
        trace_cost_fn=lambda t: float(t["_eval_total_usd"]),
    )

    assert res_pact["audit"]["exact_acc_mismatch"] == 0 and res_pact["audit"]["exact_corr_mismatch"] == 0
    assert res_k6["audit"]["exact_acc_mismatch"] == 0 and res_k6["audit"]["exact_corr_mismatch"] == 0

    # Secondary sensitivities: p_zs and permissive_bare_deg grading
    res_pact_pzs = evaluate_5arm_paths(
        paths_strict,
        score_fn=lambda t: float(t["_eval_p_zs"]),
        checkpoints=(2, 4, 6, 8),
        taus=taus_h8,
        m=1.0,
        het_tier1_agree=True,
        assert_exact=True,
        cluster_mode="v2_online",
        trace_cost_fn=lambda t: float(t["_eval_total_usd"]),
    )
    res_k6_pzs = evaluate_5arm_paths(
        paths_strict,
        score_fn=lambda t: float(t["_eval_p_zs"]),
        checkpoints=(2, 4, 6),
        taus=taus_h6,
        m=1.0,
        het_tier1_agree=True,
        assert_exact=True,
        cluster_mode="v2_online",
        trace_cost_fn=lambda t: float(t["_eval_total_usd"]),
    )

    full_k8_usd_vec = res_pact["full_cost"][-1]
    full_k8_tok_vec = res_pact["full_tok"][-1]
    full_k8_mean_usd = float(np.mean(full_k8_usd_vec))
    full_k8_mean_tok = float(np.mean(full_k8_tok_vec))

    # Dev-frozen working point slices ONLY
    pact_acc = res_pact["pact_acc"][idx_pact]
    pact_corr = pact_acc & res_pact["pact_corr"][idx_pact]
    pact_usd = res_pact["pact_cost"][idx_pact]
    pact_tok = res_pact["pact_tok"][idx_pact]
    pact_exit = res_pact["pact_exit_k"][idx_pact]

    k6_acc = res_k6["exact_acc"][idx_k6]
    k6_corr = k6_acc & res_k6["exact_corr"][idx_k6]
    k6_usd = res_k6["exact_cost"][idx_k6]
    k6_tok = res_k6["exact_tok"][idx_k6]
    k6_exit = res_k6["exact_exit_k"][idx_k6]

    k8_exact_acc = res_pact["exact_acc"][idx_pact]
    k8_exact_corr = k8_exact_acc & res_pact["exact_corr"][idx_pact]
    k8_exact_usd = res_pact["exact_cost"][idx_pact]
    k8_exact_tok = res_pact["exact_tok"][idx_pact]
    k8_exact_exit = res_pact["exact_exit_k"][idx_pact]

    full_k6_acc = res_k6["full_acc"][idx_k6]
    full_k6_corr = full_k6_acc & res_k6["full_corr"][idx_k6]
    full_k6_usd = res_k6["full_cost"][idx_k6]
    full_k6_tok = res_k6["full_tok"][idx_k6]

    arms_table = [
        _summarize_pilot_arm(
            f"Full_PACT_H8 (idx={idx_pact}, tau={taus_h8[idx_pact]:.6f})",
            pact_acc, pact_corr, pact_usd, pact_tok, pact_exit, full_k8_mean_usd, full_k8_mean_tok
        ),
        _summarize_pilot_arm(
            f"Fixed_K6_ExactStop_H6 (idx={idx_k6}, tau={taus_h6[idx_k6]:.6f})",
            k6_acc, k6_corr, k6_usd, k6_tok, k6_exit, full_k8_mean_usd, full_k8_mean_tok
        ),
        _summarize_pilot_arm(
            f"Fixed_K6_Full (idx={idx_k6})",
            full_k6_acc, full_k6_corr, full_k6_usd, full_k6_tok, None, full_k8_mean_usd, full_k8_mean_tok
        ),
        _summarize_pilot_arm(
            f"Exact_Stop_K8 (idx={idx_pact})",
            k8_exact_acc, k8_exact_corr, k8_exact_usd, k8_exact_tok, k8_exact_exit, full_k8_mean_usd, full_k8_mean_tok
        ),
        _summarize_pilot_arm(
            f"Full_K8_Gated (idx={idx_pact})",
            res_pact["full_acc"][idx_pact], res_pact["full_corr"][idx_pact], full_k8_usd_vec, full_k8_tok_vec, None, full_k8_mean_usd, full_k8_mean_tok
        ),
    ]

    paired_primary = _evaluate_paired_comparison(gids, pact_corr, k6_corr, pact_usd, k6_usd, pact_tok, k6_tok)
    gates = evaluate_pilot_screening_gates(
        pact_acc_n=arms_table[0]["accepted_n"],
        k6_acc_n=arms_table[1]["accepted_n"],
        pact_risk_pct=arms_table[0]["risk_pct"],
        k6_risk_pct=arms_table[1]["risk_pct"],
        pact_mean_usd=float(np.mean(pact_usd)),
        k6_mean_usd=float(np.mean(k6_usd)),
        full_k8_mean_usd=full_k8_mean_usd,
        delta_c100_pp=float(paired_primary["delta_c100_pp"]),
        rho_usd=float(paired_primary["rho_usd"]),
    )

    # Secondary p_zs paired check at exact same frozen indices
    pzs_pact_corr = res_pact_pzs["pact_acc"][idx_pact] & res_pact_pzs["pact_corr"][idx_pact]
    pzs_k6_corr = res_k6_pzs["exact_acc"][idx_k6] & res_k6_pzs["exact_corr"][idx_k6]
    paired_pzs = _evaluate_paired_comparison(
        gids, pzs_pact_corr, pzs_k6_corr, res_pact_pzs["pact_cost"][idx_pact], res_k6_pzs["exact_cost"][idx_k6],
        res_pact_pzs["pact_tok"][idx_pact], res_k6_pzs["exact_tok"][idx_k6],
    )

    # Discordant NEEDS_AUDIT audit
    disc_mask = pact_corr != k6_corr
    discordant_details: list[dict[str, Any]] = []
    discordant_needs_audit_n = 0
    for i in np.flatnonzero(disc_mask):
        na_traces = [tr["trace_key"] for tr in paths_strict[i] if tr["_grade_status_strict"] == "NEEDS_AUDIT"]
        if na_traces:
            discordant_needs_audit_n += 1
        discordant_details.append(
            {
                "problem_id": pids[i],
                "source_pool": src_pools[i],
                "pact_correct": bool(pact_corr[i]),
                "k6_correct": bool(k6_corr[i]),
                "pact_usd": round(float(pact_usd[i]), 5),
                "k6_usd": round(float(k6_usd[i]), 5),
                "needs_audit_traces": na_traces,
            }
        )

    # Source-stratified breakdown
    src_arr = np.asarray(src_pools)
    source_rows: list[dict[str, Any]] = []
    for sp in ("omni_short", "olympiadbench", "math500"):
        mask = src_arr == sp
        idx_s = np.flatnonzero(mask)
        sub_gids = [gids[i] for i in idx_s]
        pair_s = _evaluate_paired_comparison(
            sub_gids, pact_corr[idx_s], k6_corr[idx_s], pact_usd[idx_s], k6_usd[idx_s], pact_tok[idx_s], k6_tok[idx_s]
        )
        p_sub = _summarize_pilot_arm("Full_PACT", pact_acc[idx_s], pact_corr[idx_s], pact_usd[idx_s], pact_tok[idx_s], pact_exit[idx_s], float(np.mean(full_k8_usd_vec[idx_s])), float(np.mean(full_k8_tok_vec[idx_s])))
        k_sub = _summarize_pilot_arm("Fixed_K6", k6_acc[idx_s], k6_corr[idx_s], k6_usd[idx_s], k6_tok[idx_s], k6_exit[idx_s], float(np.mean(full_k8_usd_vec[idx_s])), float(np.mean(full_k8_tok_vec[idx_s])))
        source_rows.append(
            {
                "source_pool": sp,
                "n": len(idx_s),
                "full_k8_mean_usd": round(float(np.mean(full_k8_usd_vec[idx_s])), 6),
                "pact_c100": p_sub["c100"],
                "pact_risk_pct": p_sub["risk_pct"],
                "pact_mean_usd": p_sub["mean_usd"],
                "k6_c100": k_sub["c100"],
                "k6_risk_pct": k_sub["risk_pct"],
                "k6_mean_usd": k_sub["mean_usd"],
                "delta_c100_pp": pair_s["delta_c100_pp"],
                "n10_n01": [pair_s["n10"], pair_s["n01"]],
                "rho_usd": pair_s["rho_usd"],
            }
        )

    # Descriptive 18.2a S/F/P/G diagnostic snapshot (K4->K8, tau=0.40, m=1.0)
    sfpg_recs: list[dict[str, Any]] = []
    dir_a_violations = 0
    for pid, gid, seq in zip(pids, gids, paths_strict, strict=True):
        ws = [float(t["_eval_p_adapt"]) for t in seq]
        ev = evaluate_sfpg_for_path(
            seq, ws, k=4, horizon=8, tau=0.40, m=1.0, cluster_mode="v2_online", angle_mode="strict", assert_identities=True
        )
        if not ev["checks"]["pg_unreachable_ok"]:
            dir_a_violations += 1
        sfpg_recs.append(ev)
    sfpg_summary = summarize_sfpg_records(sfpg_recs)
    sfpg_summary["pg_unreachable_violations"] = dir_a_violations

    # Step 4: 10,000-rep x 20,000-boot target-population power simulation on actual USD tensors
    print("[wp18-p300-eval] Running 10,000-rep x 20,000-boot target-population power simulations...", flush=True)
    pact_arrays = (
        res_pact["pact_acc"],
        res_pact["pact_acc"] & res_pact["pact_corr"],
        res_pact["pact_cost"],
    )
    k6_arrays = (
        res_k6["exact_acc"],
        res_k6["exact_acc"] & res_k6["exact_corr"],
        res_k6["exact_cost"],
    )
    stratum_pos_by_src = {sp: np.flatnonzero(src_arr == sp).astype(np.int32) for sp in PILOT_SOURCE_QUOTAS}

    max_n_cal = max(nc for nc, _ in POWER_GRID)
    max_err_lut_a10 = _precompute_max_allowed_errors(max_n_cal, 0.10, LTT_DELTA / 80.0)
    max_err_lut_a15 = _precompute_max_allowed_errors(max_n_cal, 0.15, LTT_DELTA / 80.0)

    wt_cache: dict[int, np.ndarray] = {}
    for _, ne in POWER_GRID:
        if ne not in wt_cache:
            wt_cache[ne] = _build_bootstrap_weights(ne, n_boot=BOOT_REPS, seed=20261214)

    iid_rows: list[dict[str, Any]] = []
    strat_rows: list[dict[str, Any]] = []
    outer_rng_iid = np.random.default_rng(20261214)
    outer_rng_strat = np.random.default_rng(20261214)

    for nc, ne in POWER_GRID:
        wt_cur = wt_cache[ne]
        r_iid = _run_formal_ci_mc_config(
            pact_arrays, k6_arrays, full_k8_usd_vec, max_err_lut_a10,
            n_cal=nc, n_eval=ne, budget_frac=0.65, alpha=0.10,
            outer_rng=outer_rng_iid, wt=wt_cur, pool_indices=None, validate_boundary=(nc == 1400 and ne == 1600),
        )
        r_iid["sampling"] = "iid_300"
        r_iid["est_full_k8_usd"] = round((nc + ne) * full_k8_mean_usd, 2)
        iid_rows.append(r_iid)

        r_strat = _run_stratified_ci_mc_config(
            pact_arrays, k6_arrays, full_k8_usd_vec, stratum_pos_by_src, max_err_lut_a10,
            n_cal=nc, n_eval=ne, budget_frac=0.65, alpha=0.10,
            outer_rng=outer_rng_strat, wt=wt_cur,
        )
        r_strat["est_full_k8_usd"] = round((nc + ne) * full_k8_mean_usd, 2)
        strat_rows.append(r_strat)
        print(
            f"  [power-sim] ({nc},{ne}) iid: feas={100*r_iid['p_joint_feasible']:.2f}%, jointCI={100*r_iid['p_joint_ci_pass']:.2f}% | "
            f"strat: feas={100*r_strat['p_joint_feasible']:.2f}%, jointCI={100*r_strat['p_joint_ci_pass']:.2f}%",
            flush=True,
        )

    sens_a15_strat = _run_stratified_ci_mc_config(
        pact_arrays, k6_arrays, full_k8_usd_vec, stratum_pos_by_src, max_err_lut_a15,
        n_cal=1400, n_eval=1600, budget_frac=0.65, alpha=0.15,
        outer_rng=np.random.default_rng(20261214), wt=wt_cache[1600],
    )
    sens_a15_strat["est_full_k8_usd"] = round(3000.0 * full_k8_mean_usd, 2)

    elapsed_s = round(time.perf_counter() - t0, 1)
    fig_path = PILOT300_DIR / "fig_pilot300_screening.png"
    _plot_screening_figure(
        fig_path,
        res_pact=res_pact,
        res_k6=res_k6,
        idx_pact=idx_pact,
        idx_k6=idx_k6,
        full_k8_mean_usd=full_k8_mean_usd,
        source_rows=source_rows,
        sim_strat_rows=strat_rows,
    )

    k8_sd_usd = float(np.std(full_k8_usd_vec, ddof=1))
    report = {
        "meta": {
            "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
            "git_head": _git_head(),
            "elapsed_s": elapsed_s,
            "n_problems": 300,
            "n_traces": 2400,
            "anti_peeking_note": "Strictly dev-frozen DevMath-711 thresholds (idx_pact=18, idx_k6=16); NO pilot re-tuning.",
        },
        "exact_stop_audit": {
            "H8_exact_stop_audit": res_pact["audit"],
            "H6_exact_stop_audit": res_k6["audit"],
            "zero_mismatch_verified": True,
        },
        "billing_and_telemetry": {
            "total_actual_usd": round(billing_usd_parts["total_usd"], 5),
            "gen_net_usd": round(billing_usd_parts["gen_usd"], 5),
            "retry_waste_usd": round(billing_usd_parts["retry_waste_usd"], 5),
            "retry_waste_pct_of_total": round(100.0 * billing_usd_parts["retry_waste_usd"] / max(1e-12, billing_usd_parts["total_usd"]), 2),
            "prm_gpu_usd": round(billing_usd_parts["prm_gpu_usd"], 5),
            "prm_gpu_pct_of_total": round(100.0 * billing_usd_parts["prm_gpu_usd"] / max(1e-12, billing_usd_parts["total_usd"]), 2),
            "full_k8_mean_usd_per_prob": round(full_k8_mean_usd, 6),
            "full_k8_sd_usd_per_prob": round(k8_sd_usd, 6),
            "prm_timing_summary": timing_summary,
            "trunc_by_model": dict(trunc_by_model),
            "counts": dict(billing_stats),
        },
        "arms_table_dev_frozen": arms_table,
        "paired_comparison_primary_usd_p_adapt": paired_primary,
        "paired_comparison_secondary_p_zs": paired_pzs,
        "screening_verdict": gates,
        "discordant_cases": discordant_details,
        "discordant_needs_audit_n": discordant_needs_audit_n,
        "source_stratified_breakdown": source_rows,
        "sfpg_diagnostic_tau040": sfpg_summary,
        "step4_target_population_power_M80_a10_065x": {
            "stratified_207_50_43": strat_rows,
            "iid_300": iid_rows,
            "sensitivity_alpha15_1400_1600_strat": sens_a15_strat,
        },
    }
    (PILOT300_DIR / "wp18_pilot300_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Render concise Markdown screening & power sizing report
    md = [
        "# WP-18 Phase 2 · Pilot-300 一次性自然先导筛查与目标总体功效核算报告",
        "",
        f"- **UTC 时间**：`{report['meta']['utc_timestamp']}` · **Git HEAD**：`{report['meta']['git_head']}` · **样本**：`N=300` × `K8 = 2,400` 条迹（`omni_short=207, olympiadbench=50, math500=43`）",
        "- **防偷看约束**：严格使用 `DevMath-711` 预冻结工作点（`Full_PACT_H8`: `idx=18, τ=0.432137`; `Fixed_K6_ExactStop_H6`: `idx=16, τ=0.375165`），未在先导集重选阈值。",
        f"- **Exact-Stop 零失配核验**：H=8 (`{res_pact['audit']['total_path_threshold_pairs']}` 次组合) 与 H=6 (`{res_k6['audit']['total_path_threshold_pairs']}` 次组合) 均 **`0` 失配**。",
        f"- **全成本实际账单**：总计 **`${report['billing_and_telemetry']['total_actual_usd']:.4f}`**（生成净费 `${report['billing_and_telemetry']['gen_net_usd']:.4f}`，重试废耗 `${report['billing_and_telemetry']['retry_waste_usd']:.4f}` [`{report['billing_and_telemetry']['retry_waste_pct_of_total']}%`]，BF16 PRM GPU `${report['billing_and_telemetry']['prm_gpu_usd']:.4f}` [`{report['billing_and_telemetry']['prm_gpu_pct_of_total']}%`]）；Full-K8 单题均费 `${full_k8_mean_usd:.5f}` (`SD={k8_sd_usd:.5f}`)。",
        "",
        "## 1. 先导五项预注册筛查门禁结果",
        "",
        f"- **总筛查结论**：**{'PASS' if gates['all_passed'] else 'FAIL'}**（`ΔC100={paired_primary['delta_c100_pp']:+.2f}pp` [`{paired_primary['tango_ci95_c100']}`], `ρ_usd={paired_primary['rho_usd']}` [`{paired_primary['rho_usd_boot95_ci']}`], 不一致题 `{paired_primary['discordant_n']}/300` = `n10:{paired_primary['n10']} vs n01:{paired_primary['n01']}`）。",
        "",
        "| 门禁项 | 阈值条件 | 状态 |",
        "| :--- | :--- | :---: |",
    ]
    for gname, gok in gates["gates"].items():
        md.append(f"| `{gname}` | pre-registered | `{'PASS' if gok else 'FAIL'}` |")

    md.extend([
        "",
        "## 2. 冻结工作点各臂对比 (`300` 题, 18.0 `v2_online` strict + 全成本 USD)",
        "",
        "| 策略臂 | `Accepted` (`Cov%`) | `C100` | `W100` | `Risk%` | Mean USD (`×K8`) | Mean Stop `K` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for row in arms_table:
        md.append(
            f"| {row['arm']} | `{row['accepted_n']}` (`{row['coverage_pct']}%`) | `{row['c100']}` | `{row['w100']}` | "
            f"`{row['risk_pct']}%` | `${row['mean_usd']:.5f}` (`{100*row['usd_frac_of_full_k8']:.2f}%`) | `{row['mean_stop_k']}` |"
        )

    md.extend([
        "",
        "## 3. 分题源明细分层表现",
        "",
        "| 题源 (`N`) | `Full_PACT C100` (`Risk%`) | `Fixed_K6 C100` (`Risk%`) | `ΔC100 (pp)` (`n10/n01`) | `Full_PACT USD` | `Fixed_K6 USD` | `ρ_usd` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sr in source_rows:
        md.append(
            f"| `{sr['source_pool']}` (`{sr['n']}`) | `{sr['pact_c100']}` (`{sr['pact_risk_pct']}%`) | `{sr['k6_c100']}` (`{sr['k6_risk_pct']}%`) | "
            f"`{sr['delta_c100_pp']:+.2f}` (`{sr['n10_n01'][0]}/{sr['n10_n01'][1]}`) | `${sr['pact_mean_usd']:.5f}` | `${sr['k6_mean_usd']:.5f}` | `{sr['rho_usd']}` |"
        )

    sf_j = sfpg_summary["J"]
    md.extend([
        "",
        "## 4. 描述性 §18.2a `S/F/P/G` 诊断快照 (`K4→K8, τ=0.40, m=1.0`, 零外推)",
        "",
        f"- **Direction A 违规次数**：`{dir_a_violations}` · **`|J|`**：`{sfpg_summary['in_J_n']}/300` (`{sfpg_summary['in_J_pct']}%`)",
        f"- **`J` 内 `S→F→P→G` 正确提交**：`{sf_j['arms']['S']['y_n']} → {sf_j['arms']['F']['y_n']} → {sf_j['arms']['P']['y_n']} → {sf_j['arms']['G']['y_n']}`",
        f"- **全流后缀新答案漏斗 (`n={sfpg_summary['n']}`)**：生成新正解 `{sfpg_summary['all']['funnel_new_answer']['suffix_generated_new_correct_n']}` → 原始聚合赢 `{sfpg_summary['all']['funnel_new_answer']['new_correct_wins_raw_agg_n']}` → 过门槛 `{sfpg_summary['all']['funnel_new_answer']['new_correct_clears_gate_n']}`",
        "",
        "## 5. Step 4 · 目标总体 10,000 次全流程功效核算 (`M=80, α=δ=0.10, 0.65×K8`, `20k Boot`)",
        "",
        "> 准入双门：双方联合可行率 **`≥ 90%`** 且计入失败轮次的联合区间通过率 **`≥ 80%`**。",
        "",
        "| `(N_cal, N_eval)` (`207:50:43` 分层) | 联合可行率 | Tango CI `>-2pp` | **联合 CI 通过率** | 额外 Eval 风险≤10% | 点估计筛选参考 | `i.i.d.` 联合 CI 参考 | 预计 Full-K8 USD 上限 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for rs, ri in zip(strat_rows, iid_rows, strict=True):
        md.append(
            f"| `({rs['n_cal']}, {rs['n_eval']})` | `{100*rs['p_joint_feasible']:.2f}%` | `{100*rs['p_tango_noninf_gt_m2']:.2f}%` | "
            f"**`{100*rs['p_joint_ci_pass']:.2f}%`** | `{100*rs['p_joint_ci_pass_extra_eval_risk_le_10']:.2f}%` | "
            f"`{100*rs['power_uncond_point_noninf_m2pp_and_rho_le_090']:.2f}%` | `{100*ri['p_joint_ci_pass']:.2f}%` | `${rs['est_full_k8_usd']:.2f}` |"
        )
    md.extend([
        "",
        f"- **次要敏感性 (`α=0.15`, `(1400, 1600)` 分层)**：联合可行率 `{100*sens_a15_strat['p_joint_feasible']:.2f}%`，联合 CI 通过率 `{100*sens_a15_strat['p_joint_ci_pass']:.2f}%`。",
    ])

    (PILOT300_DIR / "WP18_PILOT300_SCREENING_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[wp18-p300-eval] COMPLETE in {elapsed_s}s -> {PILOT300_DIR / 'WP18_PILOT300_SCREENING_REPORT.md'}", flush=True)
    return report


def main() -> None:
    run_pilot300_evaluation()


if __name__ == "__main__":
    main()
