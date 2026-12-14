"""WP-17 Direction C: Finite-Sample Certification Boundaries and Method Ranking Reversals.

Implements all four Direction C protocols from Issue #83 (0 API / 0 GPU):
  C1) Single-policy theoretical pass rate E_n[Pr(Bin(n,r) <= b(n,alpha,delta/M))]
      and correlated risk-budget joint resampling simulation.
  C2) Three-factor isolation starting from GPQA (alpha=0.15, M=40/80) & Pooled-Math:
      (1) fixed 40 candidates varying denominator M in {40, 80, 220, 1000};
      (2) fixed M varying threshold shape (NoShrink, Shrink_m1, Shrink_m0.5, Add_SqrtK, Mono_40);
      (3) Bonferroni vs Dev-Fixed-Start FST vs Split-FST accounting for pilot sample overhead.
  C3) Sample-size scaling N in {50, 100, 200, 400, 800, 1600} (real subsampling up to supported N
      + empirical-copula bootstrap up to 1600), predicting held-out pass rates, ranking flips,
      and decomposing P(RiskCert), P(Cert & Budget), jointly-feasible paired dC100, and overall C100.
  C4) Main Figure C (figC_certification_phase.png / .pdf).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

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
from scipy.stats import binom

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_pact_mechanism_suite import _calibrate_3tier_tuples, _eval_3tier_tuples
from scripts.run_pact_p0_frontier import LTT_DELTA, MAX_GRID_POINTS, _data_independent_fixed_grid
from scripts.run_pact_stage0_redteam import _clopper_pearson_upper_cached, _split_group_ids_50_50
from scripts.run_pact_wp16_suite import MATH_SOURCE_COHORTS
from scripts.wp16_evaluators import (
    _clip01,
    calibrate_and_eval_arm,
    eval_modern_baselines_paths,
    evaluate_5arm_paths,
    make_static_ltt_tensors,
)
from scripts.wp16_experiments import _build_pooled_math, _clipped_sfn, _extract_paths_and_gids
from scripts.wp17_common import WP17_OUT_ROOT, load_all_diagnostic_cohorts

DIR_C_OUT = WP17_OUT_ROOT / "dir_c"


def exact_binomial_pass_prob(
    n_cal: int,
    q: float,
    r: float,
    *,
    alpha: float,
    delta: float = LTT_DELTA,
    m_hyp: int = 40,
) -> float:
    """Compute exact E_n[Pr(Bin(n, r) <= b(n, alpha, delta/M))] with n=0 -> pass=0."""
    if n_cal <= 0 or q <= 0.0:
        return 0.0
    n_arr = np.arange(1, n_cal + 1, dtype=np.int64)
    u = float(delta) / float(max(1, m_hyp))
    # Largest b s.t. Clopper-Pearson UCB(b, n, u) <= alpha <-> Bin(n, alpha).cdf(b) <= u
    b_max = binom.ppf(u, n_arr, alpha).astype(np.int64)
    # Guard boundary rounding: if binom.cdf(b_max, n, alpha) > u, step down 1
    over = binom.cdf(b_max, n_arr, alpha) > u + 1e-12
    b_max = np.where(over, b_max - 1, b_max)
    valid = b_max >= 0
    cond_pass = np.where(valid, binom.cdf(np.maximum(0, b_max), n_arr, r), 0.0)
    pmf = binom.pmf(n_arr, n_cal, min(1.0, max(0.0, q)))
    return float(pmf @ cond_pass)


def run_three_factor_isolation(cohorts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Isolate M-penalty, threshold shape, and FST (including pilot sample cost) on GPQA & Pooled-Math."""
    targets = [
        ("GPQA-Diamond", cohorts["GPQA-Diamond"], (0.10, 0.15)),
        ("Pooled-Math-911", cohorts["Pooled-Math-911"], (0.10, 0.15)),
    ]
    dev_paths, _, _ = _extract_paths_and_gids(cohorts["Hard-201"], mode="het", max_per_fam=4)
    dev_sfn = _clipped_sfn(cohorts["Hard-201"]["wmaps"]["p_adapt"])
    g40_desc = _data_independent_fixed_grid(8.0 / 9.0, 40)[::-1].copy()
    dev_res = evaluate_5arm_paths(dev_paths, dev_sfn, (2, 4, 8), g40_desc, m=1.0, assert_exact=True)

    out: dict[str, Any] = {}
    for cname, ds, alphas in targets:
        paths, gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        sfn = _clipped_sfn(ds["wmaps"]["p_adapt"])
        cal_gids, _ = _split_group_ids_50_50(gids)
        cal_set = set(cal_gids)
        cal_pos = np.asarray([i for i, g in enumerate(gids) if g in cal_set], dtype=np.int64)
        eval_pos = np.asarray([i for i, g in enumerate(gids) if g not in cal_set], dtype=np.int64)

        # Precompute 3-tier arrays (2, 4, 8)
        from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers

        n_p = len(paths)
        ext = {f"{k}_{f}": np.zeros(n_p, dtype=(bool if f in ("can", "y") else np.float64)) for k in (2, 4, 8) for f in ("can", "s", "y", "tok")}
        for i, seq in enumerate(paths):
            ws = [0.0 if t.get("skip_prm") else _clip01(sfn(t)) for t in seq[:8]]
            ct = np.cumsum([int(t.get("total_tokens", 0)) for t in seq[:8]], dtype=np.float64)
            for k in (2, 4, 8):
                sub, sw = seq[:k], ws[:k]
                cans = ensure_canonical_answers(sub)
                res, tp = compute_tpcs_support(sub, sw, variant="full_tpcs")
                has = res["majority_answer"] is not None
                if k == 2:
                    ok0 = (not sub[0].get("is_length_truncated")) and (cans[0] is not None) and (not sub[0].get("skip_prm"))
                    ok1 = (not sub[1].get("is_length_truncated")) and (cans[1] is not None) and (not sub[1].get("skip_prm"))
                    ext["2_can"][i] = bool(ok0 and ok1 and cans[0] == cans[1] and has)
                else:
                    ext[f"{k}_can"][i] = has
                ext[f"{k}_s"][i] = float(tp)
                ext[f"{k}_y"][i] = bool(has and res["majority_correct"])
                ext[f"{k}_tok"][i] = float(ct[k - 1])

        g40_m1 = _data_independent_fixed_grid(8.0 / 9.0, 40)
        term_raw = g40_m1 * (9.0 / 8.0)
        g10 = _data_independent_fixed_grid(1.0, 10)
        mono220 = np.asarray([(t1, t2, t3) for i, t3 in enumerate(g10) for j, t2 in enumerate(g10[i:], i) for t1 in g10[j:]], dtype=np.float64)
        idx40 = np.rint(np.linspace(0, len(mono220) - 1, 40)).astype(np.int64)
        shapes = {
            "NoShrink_m0": np.stack([term_raw, term_raw, term_raw], axis=1),
            "Shrink_m1": np.stack([np.minimum(1.0, g40_m1 * 1.5), np.minimum(1.0, g40_m1 * 1.25), term_raw], axis=1),
            "Shrink_m0.5": np.stack([np.minimum(1.0, term_raw * 1.25 * (8.0 / 8.5)), np.minimum(1.0, term_raw * 1.125 * (8.0 / 8.5)), term_raw], axis=1),
            "Add_SqrtK": np.stack(
                [
                    np.minimum(1.0, term_raw + 0.35 * (1.0 / math.sqrt(2.0) - 1.0 / math.sqrt(8.0))),
                    np.minimum(1.0, term_raw + 0.35 * (1.0 / math.sqrt(4.0) - 1.0 / math.sqrt(8.0))),
                    term_raw,
                ],
                axis=1,
            ),
            "Mono_40": mono220[idx40],
        }

        # Factor 1: Fixed 40 candidates (Shrink_m1), vary M in {40, 80, 220, 1000}
        s1 = shapes["Shrink_m1"]
        ac_c, co_c, tk_c = _eval_3tier_tuples(
            ext["2_can"][cal_pos], ext["2_s"][cal_pos], ext["2_y"][cal_pos], ext["2_tok"][cal_pos],
            ext["4_can"][cal_pos], ext["4_s"][cal_pos], ext["4_y"][cal_pos], ext["4_tok"][cal_pos],
            ext["8_can"][cal_pos], ext["8_s"][cal_pos], ext["8_y"][cal_pos], ext["8_tok"][cal_pos],
            s1,
        )
        ac_e, co_e, tk_e = _eval_3tier_tuples(
            ext["2_can"][eval_pos], ext["2_s"][eval_pos], ext["2_y"][eval_pos], ext["2_tok"][eval_pos],
            ext["4_can"][eval_pos], ext["4_s"][eval_pos], ext["4_y"][eval_pos], ext["4_tok"][eval_pos],
            ext["8_can"][eval_pos], ext["8_s"][eval_pos], ext["8_y"][eval_pos], ext["8_tok"][eval_pos],
            s1,
        )
        na_c = np.sum(ac_c, axis=1)
        ne_c = np.sum(ac_c & (~co_c), axis=1)

        f1_mult: dict[str, Any] = {}
        for m_val in (40, 80, 220, 1000):
            apt = round(LTT_DELTA / float(m_val), 12)
            ucbs = np.asarray([_clopper_pearson_upper_cached(int(ne), int(na), apt) if na > 0 else 1.0 for ne, na in zip(ne_c, na_c)])
            row_a: dict[str, Any] = {}
            for a in alphas:
                v = np.flatnonzero((na_c > 0) & (ucbs <= a))
                if len(v) == 0:
                    row_a[f"{a:.2f}"] = {"certified": False, "c100": 0.0, "risk_pct": None}
                else:
                    b = max(v.tolist(), key=lambda i: (int(na_c[i]), -float(np.mean(tk_c[i]))))
                    nae = int(np.sum(ac_e[b]))
                    nce = int(np.sum(ac_e[b] & co_e[b]))
                    row_a[f"{a:.2f}"] = {
                        "certified": True,
                        "c100": round(100.0 * nce / len(eval_pos), 2),
                        "risk_pct": round(100.0 * (nae - nce) / nae, 2) if nae > 0 else None,
                        "mean_tok": round(float(np.mean(tk_e[b])), 1),
                    }
            f1_mult[f"M={m_val}"] = row_a

        # Factor 2: Fixed M=40, vary candidate shape
        f2_shape: dict[str, Any] = {}
        for sname, stup in shapes.items():
            chosen = _calibrate_3tier_tuples(
                ext["2_can"][cal_pos], ext["2_s"][cal_pos], ext["2_y"][cal_pos], ext["2_tok"][cal_pos],
                ext["4_can"][cal_pos], ext["4_s"][cal_pos], ext["4_y"][cal_pos], ext["4_tok"][cal_pos],
                ext["8_can"][cal_pos], ext["8_s"][cal_pos], ext["8_y"][cal_pos], ext["8_tok"][cal_pos],
                stup, alphas, delta=LTT_DELTA,
            )
            row_a = {}
            for a in alphas:
                ae, ce, _te = _eval_3tier_tuples(
                    ext["2_can"][eval_pos], ext["2_s"][eval_pos], ext["2_y"][eval_pos], ext["2_tok"][eval_pos],
                    ext["4_can"][eval_pos], ext["4_s"][eval_pos], ext["4_y"][eval_pos], ext["4_tok"][eval_pos],
                    ext["8_can"][eval_pos], ext["8_s"][eval_pos], ext["8_y"][eval_pos], ext["8_tok"][eval_pos],
                    chosen[a][None, :],
                )
                cert = bool(chosen[a][2] <= 1.0 + 1e-9)
                nae = int(np.sum(ae[0])) if cert else 0
                nce = int(np.sum(ae[0] & ce[0])) if cert else 0
                row_a[f"{a:.2f}"] = {
                    "certified": cert,
                    "c100": round(100.0 * nce / len(eval_pos), 2) if cert else 0.0,
                    "risk_pct": round(100.0 * (nae - nce) / nae, 2) if nae > 0 else None,
                }
            f2_shape[sname] = row_a

        # Factor 3: Fixed Shrink_m1 grid, compare Bonferroni vs Dev-FST vs Split-FST (with 25% pilot deduction)
        from scripts.run_pact_ab_refinement_suite import _split_pilot_test_indices

        split_p, split_t = _split_pilot_test_indices(gids, cal_pos, pilot_frac=0.25)
        tgt_r = evaluate_5arm_paths(paths, sfn, (2, 4, 8), g40_desc, m=1.0, assert_exact=True)
        dev_na = np.sum(dev_res["pact_acc"], axis=1)
        dev_ne = np.sum(dev_res["pact_acc"] & (~dev_res["pact_corr"]), axis=1)
        dev_r = np.where(dev_na > 0, dev_ne / np.maximum(1, dev_na), 1.0)
        cal_na = np.sum(tgt_r["pact_acc"][:, cal_pos], axis=1)
        cal_ne = np.sum(tgt_r["pact_acc"][:, cal_pos] & (~tgt_r["pact_corr"][:, cal_pos]), axis=1)
        bonf_ucb = np.asarray([_clopper_pearson_upper_cached(int(ne), int(na), round(LTT_DELTA / 40, 12)) if na > 0 else 1.0 for ne, na in zip(cal_ne, cal_na)])
        full_ucb = np.asarray([_clopper_pearson_upper_cached(int(ne), int(na), LTT_DELTA) if na > 0 else 1.0 for ne, na in zip(cal_ne, cal_na)])
        sp_na = np.sum(tgt_r["pact_acc"][:, split_p], axis=1)
        sp_ne = np.sum(tgt_r["pact_acc"][:, split_p] & (~tgt_r["pact_corr"][:, split_p]), axis=1)
        sp_r = np.where(sp_na > 0, sp_ne / np.maximum(1, sp_na), 1.0)
        st_na = np.sum(tgt_r["pact_acc"][:, split_t], axis=1)
        st_ne = np.sum(tgt_r["pact_acc"][:, split_t] & (~tgt_r["pact_corr"][:, split_t]), axis=1)
        st_ucb = np.asarray([_clopper_pearson_upper_cached(int(ne), int(na), LTT_DELTA) if na > 0 else 1.0 for ne, na in zip(st_ne, st_na)])

        f3_proto: dict[str, Any] = {}
        for pname in ("Bonf_Fixed40", "Dev_FixedStart_FST", "Split_FST_Fixed40"):
            prow = {}
            for a in alphas:
                chosen_i = -1
                if pname == "Bonf_Fixed40":
                    v = np.flatnonzero((cal_na > 0) & (bonf_ucb <= a))
                    if len(v) > 0:
                        chosen_i = max(v.tolist(), key=lambda i: (int(cal_na[i]), -i))
                elif pname == "Dev_FixedStart_FST":
                    min_z = math.ceil(math.log(LTT_DELTA) / math.log(max(1e-12, 1.0 - a)))
                    need_d = max(2, math.ceil((min_z / max(1, len(cal_pos))) * len(dev_paths)))
                    cs = np.flatnonzero((dev_na >= need_d) & (dev_r <= 0.85 * a))
                    si = int(cs[0]) if len(cs) > 0 else len(g40_desc) - 1
                    bn = -1
                    for idx in range(si, len(g40_desc)):
                        if cal_na[idx] == 0 or full_ucb[idx] > a:
                            break
                        if cal_na[idx] >= bn:
                            bn, chosen_i = int(cal_na[idx]), idx
                else:
                    min_z = math.ceil(math.log(LTT_DELTA) / math.log(max(1e-12, 1.0 - a)))
                    need_s = max(2, math.ceil(min(0.95, (min_z / max(1, len(split_t))) * 1.15) * len(split_p)))
                    cs = np.flatnonzero((sp_na >= need_s) & (sp_r <= 0.85 * a))
                    if len(cs) == 0:
                        cs = np.flatnonzero(sp_na >= need_s)
                    si = int(cs[0]) if len(cs) > 0 else len(g40_desc) - 1
                    bn = -1
                    for idx in range(si, len(g40_desc)):
                        if st_na[idx] == 0 or st_ucb[idx] > a:
                            break
                        if st_na[idx] >= bn:
                            bn, chosen_i = int(st_na[idx]), idx
                cert = chosen_i >= 0
                nae = int(np.sum(tgt_r["pact_acc"][chosen_i, eval_pos])) if cert else 0
                nce = int(np.sum(tgt_r["pact_acc"][chosen_i, eval_pos] & tgt_r["pact_corr"][chosen_i, eval_pos])) if cert else 0
                prow[f"{a:.2f}"] = {
                    "certified": cert,
                    "c100": round(100.0 * nce / len(eval_pos), 2) if cert else 0.0,
                    "effective_cal_n": len(split_t) if pname == "Split_FST_Fixed40" else len(cal_pos),
                    "pilot_overhead_n": len(split_p) if pname == "Split_FST_Fixed40" else 0,
                }
            f3_proto[pname] = prow

        out[cname] = {"factor1_multiplicity": f1_mult, "factor2_shape": f2_shape, "factor3_protocol": f3_proto}
    return out


def _prepare_arm_tensors(ds: dict[str, Any]) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]], np.ndarray]:
    paths, _gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
    sfn = _clipped_sfn(ds["wmaps"]["p_adapt"])
    grid = _data_independent_fixed_grid(8.0 / 9.0, MAX_GRID_POINTS)
    res5 = evaluate_5arm_paths(paths, sfn, (2, 4, 8), grid, m=1.0, het_tier1_agree=True, assert_exact=True)
    mod = eval_modern_baselines_paths(paths, sfn, (2, 4, 8), m=1.0)
    arms: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {
        "Full_PACT": (res5["pact_acc"], res5["pact_corr"], res5["pact_tok"], 40),
        "Exact_Stop": (res5["exact_acc"], res5["exact_corr"], res5["exact_tok"], 40),
    }
    for mk, disp in (("reas", "ReASC_LTT"), ("asc", "ASC_LTT")):
        d = mod[mk]
        am, cm, tm = make_static_ltt_tensors(d["has"], d["corr"], d["conf"], d["tok"], grid)
        arms[disp] = (am, cm, tm, 40)
    dt = mod["dual_thr"]
    arms["DualThr_LTT"] = (dt["acc"], dt["corr"], dt["tok"], len(dt["pairs"]))
    return arms, res5["full_tok"][0]


def run_sample_size_and_ranking_reversal(cohorts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Predict & measure pass rates, ranking flips, and joint/conditional C100 across N in {50..1600}."""
    n_grid = (50, 100, 200, 400, 800, 1600)
    rng = np.random.default_rng(20261212)

    # 1) Grounded theory vs empirical resampling on Math-710 (Dev = Hard-201) & GPQA-Diamond
    math710 = _build_pooled_math(cohorts, tuple(c for c in MATH_SOURCE_COHORTS if c != "Hard-201"))
    dev_arms, _dev_full = _prepare_arm_tensors(cohorts["Hard-201"])
    math_arms, math_full = _prepare_arm_tensors(math710)
    gpqa_arms, gpqa_full = _prepare_arm_tensors(cohorts["GPQA-Diamond"])

    # Use Hard-201 empirical operating point (tau ~ 0.6368) to predict held-out Math-710 theoretical pass curves
    # Estimate (q, r) for Full_PACT and Exact_Stop on Hard-201 at index 26 (tau ~ 0.63)
    dev_ref_idx = 26
    dev_q_pa = float(np.mean(dev_arms["Full_PACT"][0][dev_ref_idx]))
    dev_na_pa = max(1, int(np.sum(dev_arms["Full_PACT"][0][dev_ref_idx])))
    dev_r_pa = float(np.sum(dev_arms["Full_PACT"][0][dev_ref_idx] & (~dev_arms["Full_PACT"][1][dev_ref_idx]))) / dev_na_pa
    dev_q_ex = float(np.mean(dev_arms["Exact_Stop"][0][dev_ref_idx]))
    dev_na_ex = max(1, int(np.sum(dev_arms["Exact_Stop"][0][dev_ref_idx])))
    dev_r_ex = float(np.sum(dev_arms["Exact_Stop"][0][dev_ref_idx] & (~dev_arms["Exact_Stop"][1][dev_ref_idx]))) / dev_na_ex

    # Theoretical phase grid across N x (alpha - r)
    phase_grid: list[dict[str, Any]] = []
    for nc in n_grid:
        for margin in (0.01, 0.02, 0.03, 0.05, 0.08):
            r_sim = max(0.005, 0.10 - margin)
            p40 = exact_binomial_pass_prob(nc, 0.70, r_sim, alpha=0.10, m_hyp=40)
            p80 = exact_binomial_pass_prob(nc, 0.70, r_sim, alpha=0.10, m_hyp=80)
            phase_grid.append({"N": nc, "alpha_minus_r": margin, "p_pass_M40": round(p40, 4), "p_pass_M80": round(p80, 4)})

    # Empirical calibration vector resampling (preserving cross-threshold & risk-cost correlation)
    def _simulate_scaling(
        arms_dict: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]],
        full_tok_vec: np.ndarray,
        *,
        alpha: float,
        budget_frac: float | None,
        n_reps: int = 120,
    ) -> dict[int, dict[str, Any]]:
        n_total = len(full_tok_vec)
        eval_n = min(350, max(90, n_total // 2))
        res_by_n: dict[int, dict[str, Any]] = {}

        for nc in n_grid:
            use_without_replacement = nc <= int(0.65 * n_total)
            arm_names = ("Full_PACT", "Exact_Stop", "ReASC_LTT", "DualThr_LTT")
            rec: dict[str, dict[str, list[Any]]] = {
                a: {"cert_risk": [], "cert_budget": [], "c100_all": []} for a in arm_names
            }
            joint_deltas_pact_ex: list[float] = []
            joint_deltas_pact_reasc: list[float] = []

            for _ in range(n_reps):
                if use_without_replacement:
                    perm = rng.permutation(n_total)
                    cal_i = perm[:nc]
                    ev_i = perm[nc : min(n_total, nc + eval_n)]
                else:
                    # Empirical copula bootstrap preserving correlated candidate vectors & eval split
                    ev_i = rng.choice(n_total, size=eval_n, replace=True)
                    cal_i = rng.choice(n_total, size=nc, replace=True)

                b_cal = None if budget_frac is None else budget_frac * float(np.mean(full_tok_vec[cal_i]))
                b_ev = None if budget_frac is None else budget_frac * float(np.mean(full_tok_vec[ev_i]))

                evs_rep: dict[str, dict[str, Any]] = {}
                feas_rep: dict[str, bool] = {}
                for aname in arm_names:
                    am, cm, tm, nh = arms_dict[aname]
                    ev = calibrate_and_eval_arm(
                        am[:, cal_i], cm[:, cal_i], tm[:, cal_i],
                        am[:, ev_i], cm[:, ev_i], tm[:, ev_i],
                        (alpha,), n_hypotheses=nh, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True,
                    )[alpha]
                    cert_r = bool(ev["certified"])
                    cert_b = bool(cert_r and (b_ev is None or ev["mean_tok"] <= b_ev + 1e-6))
                    rec[aname]["cert_risk"].append(1.0 if cert_r else 0.0)
                    rec[aname]["cert_budget"].append(1.0 if cert_b else 0.0)
                    rec[aname]["c100_all"].append(float(ev["correct_per_100"]) if cert_b else 0.0)
                    evs_rep[aname] = ev
                    feas_rep[aname] = cert_b

                if feas_rep["Full_PACT"] and feas_rep["Exact_Stop"]:
                    joint_deltas_pact_ex.append(float(evs_rep["Full_PACT"]["correct_per_100"] - evs_rep["Exact_Stop"]["correct_per_100"]))
                if feas_rep["Full_PACT"] and feas_rep["ReASC_LTT"]:
                    joint_deltas_pact_reasc.append(float(evs_rep["Full_PACT"]["correct_per_100"] - evs_rep["ReASC_LTT"]["correct_per_100"]))

            # Compute winner rank by overall mean C100
            ranking = sorted(arm_names, key=lambda a: -float(np.mean(rec[a]["c100_all"])))
            res_by_n[nc] = {
                "sampling_mode": "subsampling_disjoint" if use_without_replacement else "copula_bootstrap",
                "ranking_overall_c100": ranking,
                "arms": {
                    a: {
                        "p_risk_cert": round(float(np.mean(rec[a]["cert_risk"])), 3),
                        "p_cert_and_budget": round(float(np.mean(rec[a]["cert_budget"])), 3),
                        "mean_overall_c100": round(float(np.mean(rec[a]["c100_all"])), 2),
                    }
                    for a in arm_names
                },
                "jointly_feasible_n_pact_vs_exact": len(joint_deltas_pact_ex),
                "jointly_feasible_mean_dc100_pact_minus_exact": (
                    round(float(np.mean(joint_deltas_pact_ex)), 2) if joint_deltas_pact_ex else None
                ),
                "jointly_feasible_n_pact_vs_reasc": len(joint_deltas_pact_reasc),
                "jointly_feasible_mean_dc100_pact_minus_reasc": (
                    round(float(np.mean(joint_deltas_pact_reasc)), 2) if joint_deltas_pact_reasc else None
                ),
            }
        return res_by_n

    sim_math_uncon = _simulate_scaling(math_arms, math_full, alpha=0.10, budget_frac=None)
    sim_math_065 = _simulate_scaling(math_arms, math_full, alpha=0.10, budget_frac=0.65)
    sim_gpqa_015 = _simulate_scaling(gpqa_arms, gpqa_full, alpha=0.15, budget_frac=None)

    # Compare Hard-201 theoretical prediction vs Math-710 empirical pass rate (M=40)
    pred_vs_emp = [
        {
            "N": nc,
            "pred_theory_pact_M40": round(exact_binomial_pass_prob(nc, dev_q_pa, dev_r_pa, alpha=0.10, m_hyp=40), 3),
            "emp_math710_pact_uncon": sim_math_uncon[nc]["arms"]["Full_PACT"]["p_risk_cert"],
            "pred_theory_exact_M40": round(exact_binomial_pass_prob(nc, dev_q_ex, dev_r_ex, alpha=0.10, m_hyp=40), 3),
            "emp_math710_exact_uncon": sim_math_uncon[nc]["arms"]["Exact_Stop"]["p_risk_cert"],
        }
        for nc in n_grid
    ]

    return {
        "dev_hard201_operating_point": {
            "q_pact": round(dev_q_pa, 4),
            "r_pact": round(dev_r_pa, 4),
            "q_exact": round(dev_q_ex, 4),
            "r_exact": round(dev_r_ex, 4),
        },
        "theory_phase_grid": phase_grid,
        "dev_theory_vs_heldout_math710": pred_vs_emp,
        "scaling_math710_unconstrained_a010": sim_math_uncon,
        "scaling_math710_budget065_a010": sim_math_065,
        "scaling_gpqa_unconstrained_a015": sim_gpqa_015,
    }


def make_figure_c(scaling: dict[str, Any], isolation: dict[str, Any]) -> list[str]:
    """Generate Main Figure C: Pass-Rate Phase Contours, Ranking Flip Trajectory, and 3-Factor Isolation."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=220)
    n_grid = [50, 100, 200, 400, 800, 1600]

    # Panel 1: Theoretical Phase Contours (N vs alpha - r) + Held-Out Empirical Pass Curve
    ax1 = axes[0]
    margins = [0.01, 0.02, 0.03, 0.05, 0.08]
    mat = np.zeros((len(margins), len(n_grid)), dtype=np.float64)
    for mi, m in enumerate(margins):
        for ni, nc in enumerate(n_grid):
            mat[mi, ni] = 100.0 * exact_binomial_pass_prob(nc, 0.70, max(0.005, 0.10 - m), alpha=0.10, m_hyp=40)
    im = ax1.imshow(mat, aspect="auto", origin="lower", cmap="YlGnBu", vmin=0.0, vmax=100.0)
    for mi in range(len(margins)):
        for ni in range(len(n_grid)):
            val = mat[mi, ni]
            ax1.text(ni, mi, f"{val:.0f}%", ha="center", va="center", color=("white" if val > 55 else "black"), fontsize=8)
    ax1.set_xticks(np.arange(len(n_grid)))
    ax1.set_xticklabels([str(n) for n in n_grid], fontsize=8.5)
    ax1.set_yticks(np.arange(len(margins)))
    ax1.set_yticklabels([f"{m*100:.0f}pp" for m in margins], fontsize=8.5)
    ax1.set_xlabel("Calibration Sample Size N", fontsize=9.5)
    ax1.set_ylabel("Risk Margin (α − r)", fontsize=9.5)
    ax1.set_title("C1. Theoretical Cert Pass Rate (q=0.70, M=40)", fontsize=10.5, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # Panel 2: Overall C100 & Ranking Flips across N (Budget 0.65x vs Unconstrained on Math-710)
    ax2 = axes[1]
    s_065 = scaling["scaling_math710_budget065_a010"]
    s_unc = scaling["scaling_math710_unconstrained_a010"]
    x_pos = np.arange(len(n_grid))
    for aname, col, ls, lbl in (
        ("Full_PACT", "#0072B2", "o-", "Full-PACT (0.65x)"),
        ("ReASC_LTT", "#CC79A7", "s-", "ReASC_LTT (0.65x)"),
        ("DualThr_LTT", "#E69F00", "^-", "DualThr_LTT (0.65x)"),
        ("Exact_Stop", "#009E73", "d--", "Exact-Stop (Uncon)"),
    ):
        src = s_unc if aname == "Exact_Stop" else s_065
        ys = [src[nc]["arms"][aname]["mean_overall_c100"] for nc in n_grid]
        ax2.plot(x_pos, ys, ls, color=col, lw=2.0, markersize=5.5, label=lbl)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([str(n) for n in n_grid], fontsize=8.5)
    ax2.set_xlabel("Calibration Sample Size N", fontsize=9.5)
    ax2.set_ylabel("Expected Overall C100 (w/ Fallback)", fontsize=9.5)
    ax2.set_title("C2. Ranking Evolution & Flips Across N (α=0.10)", fontsize=10.5, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.5, loc="lower right")

    # Panel 3: 3-Factor Isolation on GPQA-Diamond (alpha=0.15) & Pooled-Math (alpha=0.10)
    ax3 = axes[2]
    gpqa_iso = isolation["GPQA-Diamond"]
    math_iso = isolation["Pooled-Math-911"]
    cats = ["M=40\n(m=1)", "M=80\n(m=1)", "M=220\n(m=1)", "NoShrink\n(M=40)", "Mono40\n(M=40)", "SplitFST\n(-25% N)"]
    g_vals = [
        gpqa_iso["factor1_multiplicity"]["M=40"]["0.15"]["c100"],
        gpqa_iso["factor1_multiplicity"]["M=80"]["0.15"]["c100"],
        gpqa_iso["factor1_multiplicity"]["M=220"]["0.15"]["c100"],
        gpqa_iso["factor2_shape"]["NoShrink_m0"]["0.15"]["c100"],
        gpqa_iso["factor2_shape"]["Mono_40"]["0.15"]["c100"],
        gpqa_iso["factor3_protocol"]["Split_FST_Fixed40"]["0.15"]["c100"],
    ]
    m_vals = [
        math_iso["factor1_multiplicity"]["M=40"]["0.10"]["c100"],
        math_iso["factor1_multiplicity"]["M=80"]["0.10"]["c100"],
        math_iso["factor1_multiplicity"]["M=220"]["0.10"]["c100"],
        math_iso["factor2_shape"]["NoShrink_m0"]["0.10"]["c100"],
        math_iso["factor2_shape"]["Mono_40"]["0.10"]["c100"],
        math_iso["factor3_protocol"]["Split_FST_Fixed40"]["0.10"]["c100"],
    ]
    cx = np.arange(len(cats))
    w = 0.36
    ax3.bar(cx - w / 2, g_vals, width=w, color="#009E73", label="GPQA (α=0.15)")
    ax3.bar(cx + w / 2, m_vals, width=w, color="#0072B2", label="Math-911 (α=0.10)")
    ax3.set_xticks(cx)
    ax3.set_xticklabels(cats, fontsize=7.5)
    ax3.set_ylabel("Eval C100", fontsize=9.5)
    ax3.set_title("C3. Multiplicity vs Shape vs Protocol", fontsize=10.5, fontweight="bold")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=8)

    fig.tight_layout()
    out_paths = []
    for ext in ("png", "pdf"):
        p = DIR_C_OUT / f"figC_certification_phase.{ext}"
        fig.savefig(p, bbox_inches="tight")
        out_paths.append(str(p))
    plt.close(fig)
    return out_paths


def main() -> None:
    t0 = time.perf_counter()
    DIR_C_OUT.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()

    iso = run_three_factor_isolation(cohorts)
    scaling = run_sample_size_and_ranking_reversal(cohorts)
    fig_paths = make_figure_c(scaling, iso)

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "three_factor_isolation": iso,
        "sample_size_and_ranking": scaling,
        "figure_c_paths": fig_paths,
    }
    (DIR_C_OUT / "dir_c_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md: list[str] = [
        "# WP-17 Direction C · 有限样本风险认证边界与排名翻转报告",
        "",
        f"- **耗时**：`{payload['elapsed_s']}s`",
        "",
        "## 1. 开发集 (`Hard-201`) 理论预测 vs 留出池 (`Math-710`) 实测通过率 (`M=40, α=0.10`)",
        "",
        "| 校准量 `N` | `Full-PACT` 理论预测 | `Full-PACT` 实测 | `Exact-Stop` 理论预测 | `Exact-Stop` 实测 |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in scaling["dev_theory_vs_heldout_math710"]:
        md.append(
            f"| `{r['N']}` | {r['pred_theory_pact_M40']*100:.1f}% | {r['emp_math710_pact_uncon']*100:.1f}% | "
            f"{r['pred_theory_exact_M40']*100:.1f}% | {r['emp_math710_exact_uncon']*100:.1f}% |"
        )

    md.extend(
        [
            "",
            "## 2. 样本量变化导致的策略排名翻转（`Math-710`, `0.65×` 预算, `α=0.10`）",
            "",
            "| 校准量 `N` | `Full-PACT` 达标率 / C100 | `ReASC_LTT` 达标率 / C100 | `DualThr_LTT` 达标率 / C100 | 总体 C100 排名 |",
            "| :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for nc in (50, 100, 200, 400, 800, 1600):
        row = scaling["scaling_math710_budget065_a010"][nc]
        ar = row["arms"]
        md.append(
            f"| `{nc}` | {ar['Full_PACT']['p_cert_and_budget']*100:.1f}% / {ar['Full_PACT']['mean_overall_c100']:.2f} | "
            f"{ar['ReASC_LTT']['p_cert_and_budget']*100:.1f}% / {ar['ReASC_LTT']['mean_overall_c100']:.2f} | "
            f"{ar['DualThr_LTT']['p_cert_and_budget']*100:.1f}% / {ar['DualThr_LTT']['mean_overall_c100']:.2f} | "
            f"`{' > '.join(row['ranking_overall_c100'])}` |"
        )

    (DIR_C_OUT / "DIR_C_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[wp17-dir-c] COMPLETE in {payload['elapsed_s']}s -> {DIR_C_OUT}", flush=True)


if __name__ == "__main__":
    main()
