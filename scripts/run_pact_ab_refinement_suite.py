"""Experiments A & B: Offline Algorithmic, Calibration, Scope & Queue-Scheduling Refinements (0 API / 0 GPU).

Sections:
  - A1: LTT Calibration Protocol Comparison (Bonf_OS40 vs Bonf_Fixed48 vs FST_Fixed48)
  - A2: Calibration-Internal Multi-Parameter LTT (CertPACT_JointM & CertPACT_JointScoreM) + 0% Pruning Audits
  - B1-Ext: Complete Tri2468_m1.0 Frontier on BlindOmniCert-260 & BlindOmniCert-140-New
  - B2: Homogeneous Single-Model Validation (1->2->4 on DeepSeek-only & Qwen3.8-only) + 0% Pruning Audits
  - B3-Delta: Multi-delta LTT Sensitivity (delta in {0.05, 0.10, 0.20})
  - B4-QueueSim: Discrete-Event Concurrent Queue Scheduling Ablation (Order x Over-Admission x Topology)

Outputs to ``results/pact_ab_refinement/``:
  - ``PACT_AB_REFINEMENT_REPORT.md``
  - ``pact_ab_refinement_report.json``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import hashlib
import heapq
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers
from ricl_experiment.pact.evaluation import _summarize_bootstrap_diff
from scripts.eval_pact_b1_blind260 import B1_ALPHAS, _load_new140_dataset, _merge_blind260
from scripts.eval_pact_p1_blind120 import _load_p1_dataset
from scripts.run_pact_b3_batch_throughput import _load_offline_sim_records
from scripts.run_pact_p0_frontier import (
    ALL_8_DATASETS,
    K_LEVELS,
    MAX_GRID_POINTS,
    _data_independent_fixed_grid,
    _interpolate_isocost_ref,
    _matched_cov_tok_diff,
    _monotone_upper_concave_hull,
)
from scripts.run_pact_stage0_redteam import (
    _clopper_pearson_upper_cached,
    _group_bootstrap_weights_from_gids,
    _load_all_redteam_datasets,
    _split_group_ids_50_50,
)
from scripts.run_pact_tierA_stress_suite import (
    PRUNE_EPS,
    _build_base_permutations,
    _build_primary_specs,
    _build_verifier_cache,
    _clip01,
    _clipped_score_fn,
    _compute_risc_add_ub,
    _eval_policy_batch,
    _evaluate_dataset_tierA,
    _prepare_strategy_tensors,
    _shrink,
    _ub_tpcs_vec,
)

OUT_DIR = REPO_ROOT / "results" / "pact_ab_refinement"
FIXED_GRID_DESC = np.round(np.linspace(0.99, 0.05, 48), 4)
M_JOINT_VALS: tuple[float, ...] = (0.25, 1.0, 2.0)

A1_ALPHA_GRID: dict[str, tuple[float, ...]] = {
    "Hard-201": (0.05, 0.08, 0.10, 0.12, 0.15, 0.20),
    "BeyondAIME-100": (0.10, 0.12, 0.15, 0.20),
    "BlindDeepMath-100": (0.12, 0.15, 0.20),
    "frozen200": (0.05, 0.08, 0.10, 0.15, 0.20),
    "GPQA-Diamond": (0.08, 0.10, 0.15, 0.20),
    "BlindOmniCert-120": (0.20, 0.25, 0.30, 0.35, 0.40),
    "BlindOmniCert-260": (0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35),
    "BlindOmniCert-140-New": (0.12, 0.15, 0.20, 0.25, 0.30, 0.35),
}

A2_ALPHA_GRID: dict[str, tuple[float, ...]] = {
    "Hard-201": (0.10, 0.15, 0.20),
    "BeyondAIME-100": (0.15, 0.20),
    "BlindDeepMath-100": (0.15, 0.20),
    "frozen200": (0.10, 0.15, 0.20),
    "DS_GLM_frozen200": (0.10, 0.15, 0.20),
    "fresh2025": (0.20,),
    "GPQA-Diamond": (0.10, 0.15, 0.20),
    "Blind2026-90": (0.15, 0.20),
    "BlindOmniCert-120": (0.25, 0.30, 0.35, 0.40),
    "BlindOmniCert-260": (0.12, 0.15, 0.20, 0.25, 0.30, 0.35),
    "BlindOmniCert-140-New": (0.15, 0.20, 0.25, 0.30, 0.35),
}


def _fmt_d(dc: dict[str, Any]) -> str:
    sig = "**" if dc["p_value"] < 0.05 else ""
    return f"{sig}{dc['diff_B_minus_A']*100:+.2f}pp{sig} ([{dc['ci_low']*100:+.2f}, {dc['ci_high']*100:+.2f}], {dc['p_value_display']})"


def _split_eval_setup(gids: list[str], *, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cal_gids, _ = _split_group_ids_50_50(gids)
    cal_set = set(cal_gids)
    cal_pos = np.asarray([i for i, g in enumerate(gids) if g in cal_set], dtype=np.int64)
    eval_pos = np.asarray([i for i, g in enumerate(gids) if g not in cal_set], dtype=np.int64)
    _, eval_g2c, w_eval_g = _group_bootstrap_weights_from_gids([gids[i] for i in eval_pos], n_boot=n_boot, seed=seed)
    eval_item_w = w_eval_g[:, np.asarray([eval_g2c[gids[i]] for i in eval_pos], dtype=np.int64)].astype(np.float64)
    eval_tot_w = np.maximum(1.0, np.sum(eval_item_w, axis=1).astype(np.float64))
    return cal_pos, eval_pos, eval_item_w, eval_tot_w


def _order_stat_grid(vals: np.ndarray, max_pts: int) -> np.ndarray:
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.asarray([], dtype=np.float64)
    uniq = np.unique(vals)
    if max_pts > 0 and len(uniq) > max_pts:
        idx = np.rint(np.linspace(0.0, float(len(uniq) - 1), max_pts)).astype(np.int64)
        uniq = np.unique(uniq[idx])
    return uniq


def _split_pilot_test_indices(gids: list[str], cal_pos: np.ndarray, *, pilot_frac: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically partition calibration group IDs into disjoint pilot (ordering) and test (FST) slices."""
    uniq_g = sorted({gids[int(i)] for i in cal_pos})
    scored = sorted(uniq_g, key=lambda g: hashlib.sha256(f"{g}|split_fst_pilot_v1".encode("utf-8")).hexdigest())
    n_pilot_g = max(1, min(len(scored) - 1, int(round(len(scored) * pilot_frac))))
    pilot_set = set(scored[:n_pilot_g])
    pilot_pos = np.asarray([int(i) for i in cal_pos if gids[int(i)] in pilot_set], dtype=np.int64)
    test_pos = np.asarray([int(i) for i in cal_pos if gids[int(i)] not in pilot_set], dtype=np.int64)
    return pilot_pos, test_pos


def _calibrate_protocol(
    pt: dict[str, Any],
    d_i: int,
    cal_pos: np.ndarray,
    alphas: tuple[float, ...],
    *,
    protocol: str,
    delta: float = 0.10,
    pilot_test_split: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[float, float]:
    """Calibrate thresholds under Bonf_Fixed40, Bonf_OS40 (legacy), FST_Naive_NoSkip, or Split_FST_Fixed40."""
    u_max = float(pt.get("score_upper_bound", 1.0))
    if protocol == "Bonf_OS40":
        if pt["mode"] == "static":
            vals = pt["conf"][d_i, cal_pos][pt["has"][d_i, cal_pos]]
        else:
            parts = [sc[d_i, cal_pos][msk[d_i, cal_pos]] for msk, sc in pt["pool_arrs"]]
            nonempty = [p for p in parts if len(p) > 0]
            vals = np.concatenate(nonempty) if nonempty else np.asarray([], dtype=np.float64)
        cands = _order_stat_grid(vals, MAX_GRID_POINTS)
        if len(cands) == 0:
            return {a: 1.01 for a in alphas}
        alpha_per_test = round(max(1e-6, delta / len(cands)), 12)
    elif protocol == "Bonf_Fixed40":
        cands = _data_independent_fixed_grid(u_max, MAX_GRID_POINTS)
        alpha_per_test = round(max(1e-6, delta / len(cands)), 12)
    elif protocol == "FST_Naive_NoSkip":
        # Strictly descending from data-independent grid top; NEVER skips empty cells (illustrates cold-start trap)
        cands = _data_independent_fixed_grid(u_max, MAX_GRID_POINTS)[::-1].copy()
        alpha_per_test = round(max(1e-6, delta), 12)
    elif protocol == "Split_FST_Fixed40":
        # Strictly valid FST: use disjoint pilot slice to pick warm-start ordering, run no-skip FST on independent test slice
        if pilot_test_split is None:
            raise ValueError("Split_FST_Fixed40 requires pilot_test_split=(pilot_pos, test_pos)")
        pilot_pos, test_pos = pilot_test_split
        cands_desc = _data_independent_fixed_grid(u_max, MAX_GRID_POINTS)[::-1].copy()
        # Step 1: pilot-only statistics to determine warm-start index (zero peek at test_pos)
        p_acc, p_corr, _, _, _, _, _ = _eval_policy_batch(pt, d_i, pilot_pos, cands_desc)
        p_na = np.sum(p_acc, axis=1)
        p_ne = np.sum(p_acc & (~p_corr), axis=1)
        p_risk = np.where(p_na > 0, p_ne / np.maximum(1, p_na), 1.0)
        # Step 2: independent test-slice Clopper-Pearson UCB at full level delta (no Bonferroni divisor)
        t_acc, t_corr, _, _, _, _, _ = _eval_policy_batch(pt, d_i, test_pos, cands_desc)
        t_na = np.sum(t_acc, axis=1)
        t_ne = np.sum(t_acc & (~t_corr), axis=1)
        t_ucb = np.asarray(
            [
                _clopper_pearson_upper_cached(int(ne), int(na), delta) if na > 0 else 1.0
                for ne, na in zip(t_ne, t_na)
            ],
            dtype=np.float64,
        )
        n_test = max(1, len(test_pos))
        out_s: dict[float, float] = {}
        for a in alphas:
            # Estimate minimum accepted fraction needed on test_pos so zero-error CP UCB <= a
            min_n_zero = math.ceil(math.log(max(1e-12, delta)) / math.log(max(1e-12, 1.0 - a))) if a < 0.999 else 1
            min_frac = min(0.95, (min_n_zero / float(n_test)) * 1.15)
            min_pilot_na = max(2, int(math.ceil(min_frac * len(pilot_pos))))
            # Find highest threshold (smallest idx in descending grid) with enough pilot mass & safe pilot risk
            safe_warm = np.flatnonzero((p_na >= min_pilot_na) & (p_risk <= 0.85 * a))
            if len(safe_warm) == 0:
                safe_warm = np.flatnonzero(p_na >= min_pilot_na)
            start_idx = int(safe_warm[0]) if len(safe_warm) > 0 else (len(cands_desc) - 1)
            # Fixed sequence determined SOLELY by pilot_pos: start_idx, start_idx+1, ... (strictly no skip on test_pos!)
            best_idx = -1
            best_nacc = -1
            for idx in range(start_idx, len(cands_desc)):
                na_t = int(t_na[idx])
                if na_t == 0 or t_ucb[idx] > a:
                    break
                if na_t >= best_nacc:
                    best_nacc = na_t
                    best_idx = idx
            out_s[a] = 1.01 if best_idx < 0 else float(cands_desc[best_idx])
        return out_s
    else:
        raise ValueError(f"Unknown protocol: {protocol!r}")

    acc_mat, corr_mat, _, _, _, _, _ = _eval_policy_batch(pt, d_i, cal_pos, cands)
    n_acc_vec = np.sum(acc_mat, axis=1)
    n_err_vec = np.sum(acc_mat & (~corr_mat), axis=1)
    ucb_vec = np.asarray(
        [
            _clopper_pearson_upper_cached(int(ne), int(na), alpha_per_test) if na > 0 else 1.0
            for ne, na in zip(n_err_vec, n_acc_vec)
        ],
        dtype=np.float64,
    )

    out: dict[float, float] = {}
    if protocol in ("Bonf_OS40", "Bonf_Fixed40"):
        for a in alphas:
            valid = np.flatnonzero((n_acc_vec > 0) & (ucb_vec <= a))
            out[a] = 1.01 if len(valid) == 0 else float(cands[int(valid[np.argmax(n_acc_vec[valid])])])
        return out

    # FST_Naive_NoSkip: strict fixed sequence from top of grid, stops immediately at first na==0 or ucb>a
    for a in alphas:
        best_idx = -1
        best_nacc = -1
        for idx in range(len(cands)):
            na = int(n_acc_vec[idx])
            if na == 0 or ucb_vec[idx] > a:
                break
            if na >= best_nacc:
                best_nacc = na
                best_idx = idx
        out[a] = 1.01 if best_idx < 0 else float(cands[best_idx])
    return out


# ---------------------------------------------------------------------------
# Section A1: LTT Protocol Comparison (Bonf_Fixed40 vs Bonf_OS40 vs FST_Naive vs Split_FST)
# ---------------------------------------------------------------------------


def _run_a1_protocol_suite(
    caches: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    hull_names = [f"RISC_Add_K{k}" for k in K_LEVELS] + [f"RISC_TPCS_K{k}" for k in K_LEVELS]
    specs = [sp for sp in _build_primary_specs() if sp["name"] in hull_names or sp["name"] == "CertPACT_Tri248_m1.0"]

    out: dict[str, Any] = {}
    zero_boot = np.zeros(n_boot, dtype=np.float64)
    for ds_name, alphas in A1_ALPHA_GRID.items():
        vc = caches[ds_name]
        cal_pos, eval_pos, eval_item_w, eval_tot_w = _split_eval_setup(vc["gids"], n_boot=n_boot, seed=seed)
        pilot_test = _split_pilot_test_indices(vc["gids"], cal_pos, pilot_frac=0.25)
        n_eval = max(1, len(eval_pos))
        tensors = {sp["name"]: _prepare_strategy_tensors(sp, vc) for sp in specs}

        proto_res: dict[str, Any] = {}
        for proto in ("Bonf_Fixed40", "Bonf_OS40", "FST_Naive_NoSkip", "Split_FST_Fixed40"):
            obs_store: dict[float, dict[str, dict[str, Any]]] = {a: {} for a in alphas}
            boot_cov: dict[float, dict[str, np.ndarray]] = {a: {} for a in alphas}
            for sn, pt in tensors.items():
                cov_by_a = {a: [] for a in alphas}
                risk_by_a = {a: [] for a in alphas}
                ctrl_by_a = {a: [] for a in alphas}
                tok_by_a = {a: [] for a in alphas}
                bcov_by_a = {a: np.zeros(n_boot, dtype=np.float64) for a in alphas}
                for d_i in range(n_perms):
                    thr_map = _calibrate_protocol(
                        pt,
                        d_i,
                        cal_pos,
                        alphas,
                        protocol=proto,
                        pilot_test_split=pilot_test,
                    )
                    taus_vec = np.asarray([thr_map[a] for a in alphas], dtype=np.float64)
                    ev_acc, ev_corr, ev_tok, _, _, _, _ = _eval_policy_batch(pt, d_i, eval_pos, taus_vec)
                    n_acc = np.sum(ev_acc, axis=1).astype(np.float64)
                    n_err = np.sum(ev_acc & (~ev_corr), axis=1).astype(np.float64)
                    cov_a = n_acc / n_eval
                    risk_a = np.where(n_acc > 0, n_err / np.maximum(1.0, n_acc), 0.0)
                    tok_a = np.mean(ev_tok, axis=1)
                    bcov_mat = (eval_item_w @ ev_acc.astype(np.float64).T) / eval_tot_w[:, None]
                    for ai, a in enumerate(alphas):
                        cov_by_a[a].append(float(cov_a[ai]))
                        risk_by_a[a].append(float(risk_a[ai]))
                        ctrl_by_a[a].append(bool(risk_a[ai] <= a + 1e-12))
                        tok_by_a[a].append(float(tok_a[ai]))
                        bcov_by_a[a] += bcov_mat[:, ai]
                inv_p = 1.0 / float(n_perms)
                for a in alphas:
                    obs_store[a][sn] = {
                        "mean_coverage": round(float(np.mean(cov_by_a[a])), 5),
                        "mean_emp_risk": round(float(np.mean(risk_by_a[a])), 5),
                        "risk_control_rate": round(float(np.mean(ctrl_by_a[a])), 4),
                        "avg_tok": round(float(np.mean(tok_by_a[a])), 1),
                    }
                    boot_cov[a][sn] = bcov_by_a[a] * inv_p

            by_alpha: dict[str, Any] = {}
            for a in alphas:
                ak = f"{a:.2f}"
                st = obs_store[a]
                cp = st["CertPACT_Tri248_m1.0"]
                comp = {}
                for h_key, members in (
                    ("vs_risc_add_hull", [f"RISC_Add_K{k}" for k in K_LEVELS]),
                    ("vs_risc_tpcs_hull", [f"RISC_TPCS_K{k}" for k in K_LEVELS]),
                ):
                    hull = _monotone_upper_concave_hull([(m_nm, st[m_nm]["avg_tok"], st[m_nm]["mean_coverage"]) for m_nm in members])
                    h_lo, h_hi, h_w, _ = _interpolate_isocost_ref(cp["avg_tok"], hull)
                    c1 = 0.0 if h_lo == "ABSTAIN_0" else st[h_lo]["mean_coverage"]
                    c2 = 0.0 if h_hi == "ABSTAIN_0" else st[h_hi]["mean_coverage"]
                    b1 = zero_boot if h_lo == "ABSTAIN_0" else boot_cov[a][h_lo]
                    b2 = zero_boot if h_hi == "ABSTAIN_0" else boot_cov[a][h_hi]
                    ref_obs = (1.0 - h_w) * c1 + h_w * c2
                    ref_b = (1.0 - h_w) * b1 + h_w * b2
                    comp[h_key] = _summarize_bootstrap_diff(cp["mean_coverage"] - ref_obs, boot_cov[a]["CertPACT_Tri248_m1.0"] - ref_b, n_boot)
                by_alpha[ak] = {"certpact": cp, **comp}
            proto_res[proto] = by_alpha
        out[ds_name] = proto_res
    return out


# ---------------------------------------------------------------------------
# Section A2: Calibration-Internal Multi-Parameter LTT (JointM & JointScoreM)
# ---------------------------------------------------------------------------


def _build_risc_add_ub_matrix(
    base_perms: dict[str, Any],
    wmap: dict[str, float],
    m_vals: tuple[float, ...],
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Compute exact (n_perms, n_prob) algebraic RISC_Add upper bounds for each m in m_vals."""
    n_perms, n_prob = base_perms["n_perms"], base_perms["n_prob"]
    sfn = _clipped_score_fn(wmap)
    ub2_by_m = {m: np.zeros((n_perms, n_prob), dtype=np.float64) for m in m_vals}
    ub4_by_m = {m: np.zeros((n_perms, n_prob), dtype=np.float64) for m in m_vals}
    cbk = base_perms["canons_by_k"]
    pa, pb = base_perms["perms_a"], base_perms["perms_b"]

    for d_i in range(n_perms):
        for p_i in range(n_prob):
            a4, b4 = pa[d_i][p_i], pb[d_i][p_i]
            interleaved = [a4[0], b4[0], a4[1], b4[1], a4[2], b4[2], a4[3], b4[3]]
            for k_cur, fks, ub_map in ((2, (4, 8), ub2_by_m), (4, (8,), ub4_by_m)):
                k_tr = interleaved[:k_cur]
                cans = cbk[k_cur][d_i][p_i]
                cs_map: dict[str, list[float]] = collections.defaultdict(list)
                for tr, c in zip(k_tr, cans):
                    if (not tr.get("is_length_truncated")) and (c is not None) and (not tr.get("skip_prm")):
                        cs_map[str(c)].append(float(sfn(tr)))
                counts_and_sums = [(len(vs), sum(vs)) for vs in cs_map.values()]
                for m in m_vals:
                    ub_map[m][d_i, p_i] = _compute_risc_add_ub(counts_and_sums, k_cur, fks, m)
    return {m: (ub2_by_m[m], ub4_by_m[m]) for m in m_vals}


def _make_joint_branch_tensors(
    vc: dict[str, Any],
    ra_ubs: dict[float, tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[tuple[str, float], dict[str, Any]], dict[tuple[str, float], dict[str, Any]]]:
    """Build pruned and unpruned tensor caches for every (score, m) branch."""
    shape = vc["corr2"].shape
    inf_pos = np.full(shape, 2.0, dtype=np.float64)
    pruned_map: dict[tuple[str, float], dict[str, Any]] = {}
    unpruned_map: dict[tuple[str, float], dict[str, Any]] = {}

    for m in M_JOINT_VALS:
        # TPCS branch
        tp_spec = {"name": f"tpcs_m{m}", "kind": "coupled_248", "m": m, "prune": "cluster"}
        tp_unp_spec = {"name": f"tpcs_unp_m{m}", "kind": "coupled_248", "m": m, "prune": "none"}
        pruned_map[("tpcs", m)] = _prepare_strategy_tensors(tp_spec, vc)
        unpruned_map[("tpcs", m)] = _prepare_strategy_tensors(tp_unp_spec, vc)

        # RISC_Add branch with exact UB for arbitrary m
        can1 = vc["agree_t1"] & vc["ra2_has"]
        can2 = vc["ra4_has"]
        has8 = vc["ra8_has"]
        s2 = _shrink(vc["ra2_conf"], 2, m)
        s4 = _shrink(vc["ra4_conf"], 4, m)
        s8 = _shrink(vc["ra8_conf"], 8, m)
        ub2, ub4 = ra_ubs[m]
        base_ra = {
            "mode": "seq248",
            "score_upper_bound": 8.0 / (8.0 + m),
            "can1": can1,
            "s2": s2,
            "y2": vc["ra2_corr"],
            "tok2": vc["tok2"],
            "lat2": vc["lat_seq2"],
            "prm2": vc["val2"],
            "can2": can2,
            "s4": s4,
            "y4": vc["ra4_corr"],
            "tok4": vc["tok4"],
            "lat4": vc["lat_seq4"],
            "prm4": vc["val4"],
            "has8": has8,
            "s8": s8,
            "y8": vc["ra8_corr"],
            "tok8": vc["tok8"],
            "lat8": vc["lat_seq8_from4"],
            "prm8": vc["val8"],
            "pool_arrs": [(can1, s2), (can2, s4), (has8, s8)],
        }
        pruned_map[("risc_add", m)] = {**base_ra, "ub2": ub2, "ub4": ub4}
        unpruned_map[("risc_add", m)] = {**base_ra, "ub2": inf_pos, "ub4": inf_pos}
    return pruned_map, unpruned_map


def _select_joint_param(
    branches: list[tuple[str, float]],
    branch_tensors: dict[tuple[str, float], dict[str, Any]],
    d_i: int,
    cal_pos: np.ndarray,
    alphas: tuple[float, ...],
    *,
    max_per_branch: int,
    delta: float = 0.10,
) -> dict[float, tuple[str, float, float]]:
    """Jointly certify (score, m, tau) inside calibration slice with strictly data-independent fixed grids."""
    grid_by_b: dict[tuple[str, float], np.ndarray] = {}
    tot_cands = 0
    for br in branches:
        pt = branch_tensors[br]
        u_max = float(pt.get("score_upper_bound", 8.0 / (8.0 + float(br[1]))))
        grid = _data_independent_fixed_grid(u_max, max_per_branch)
        grid_by_b[br] = grid
        tot_cands += len(grid)

    if tot_cands == 0:
        return {a: ("tpcs", 1.0, 1.01) for a in alphas}

    alpha_per_test = round(max(1e-6, delta / tot_cands), 12)
    records_by_b: list[tuple[tuple[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for br in branches:
        cands = grid_by_b[br]
        if len(cands) == 0:
            continue
        acc_m, corr_m, tok_m, _, _, _, _ = _eval_policy_batch(branch_tensors[br], d_i, cal_pos, cands)
        n_acc = np.sum(acc_m, axis=1)
        n_err = np.sum(acc_m & (~corr_m), axis=1)
        mean_tok = np.mean(tok_m, axis=1)
        ucb = np.asarray(
            [
                _clopper_pearson_upper_cached(int(ne), int(na), alpha_per_test) if na > 0 else 1.0
                for ne, na in zip(n_err, n_acc)
            ],
            dtype=np.float64,
        )
        records_by_b.append((br, cands, n_acc, ucb, mean_tok))

    out: dict[float, tuple[str, float, float]] = {}
    for a in alphas:
        best_key: tuple[int, float, int, str, float, float] | None = None
        for br, cands, n_acc, ucb, mean_tok in records_by_b:
            valid = np.flatnonzero((n_acc > 0) & (ucb <= a))
            for idx in valid:
                na_v = int(n_acc[idx])
                tok_v = float(mean_tok[idx])
                sc_nm, m_v = br
                # Tie-break preference: max n_acc -> min cal tokens -> prefer (tpcs, 1.0)
                pref = 1 if (sc_nm == "tpcs" and abs(m_v - 1.0) < 1e-9) else 0
                cand_key = (na_v, -tok_v, pref, sc_nm, m_v, float(cands[idx]))
                if best_key is None or cand_key > best_key:
                    best_key = cand_key
        if best_key is None:
            out[a] = (branches[0][0], 1.0, 1.01)
        else:
            _, _, _, sc_nm, m_v, tau_v = best_key
            out[a] = (sc_nm, float(m_v), float(tau_v))
    return out


def _run_a2_joint_suite(
    base_perms_map: dict[str, dict[str, Any]],
    ds_map: dict[str, dict[str, Any]],
    caches: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    hull_members = [f"RISC_Add_K{k}" for k in K_LEVELS] + [f"RISC_TPCS_K{k}" for k in K_LEVELS] + [f"VecCISC_Short_Add_K{k}" for k in K_LEVELS]
    specs = [sp for sp in _build_primary_specs() if sp["name"] in hull_members or sp["name"] in ("CertPACT_Tri248_m1.0", "CertRISCAdd_Tri248_m1.0")]

    out: dict[str, Any] = {}
    for ds_name, alphas in A2_ALPHA_GRID.items():
        vc = caches[ds_name]
        ra_ubs = _build_risc_add_ub_matrix(base_perms_map[ds_name], ds_map[ds_name]["wmaps"]["p_adapt"], M_JOINT_VALS)
        pruned_map, unpruned_map = _make_joint_branch_tensors(vc, ra_ubs)
        cal_pos, eval_pos, eval_item_w, eval_tot_w = _split_eval_setup(vc["gids"], n_boot=n_boot, seed=seed)
        n_eval = max(1, len(eval_pos))

        # Baseline strategies under exact same calibration split
        tensors = {sp["name"]: _prepare_strategy_tensors(sp, vc) for sp in specs}
        obs_base: dict[float, dict[str, dict[str, Any]]] = {a: {} for a in alphas}
        boot_base: dict[float, dict[str, np.ndarray]] = {a: {} for a in alphas}
        for sn, pt in tensors.items():
            cov_b, risk_b, ctrl_b, tok_b = ({a: [] for a in alphas} for _ in range(4))
            bcov_b = {a: np.zeros(n_boot, dtype=np.float64) for a in alphas}
            for d_i in range(n_perms):
                thr = _calibrate_protocol(pt, d_i, cal_pos, alphas, protocol="Bonf_Fixed40")
                taus_vec = np.asarray([thr[a] for a in alphas], dtype=np.float64)
                ev_acc, ev_corr, ev_tok, _, _, _, _ = _eval_policy_batch(pt, d_i, eval_pos, taus_vec)
                na = np.sum(ev_acc, axis=1).astype(np.float64)
                ne = np.sum(ev_acc & (~ev_corr), axis=1).astype(np.float64)
                bcov_mat = (eval_item_w @ ev_acc.astype(np.float64).T) / eval_tot_w[:, None]
                for ai, a in enumerate(alphas):
                    cov_b[a].append(float(na[ai] / n_eval))
                    risk_b[a].append(float(ne[ai] / max(1.0, na[ai])) if na[ai] > 0 else 0.0)
                    ctrl_b[a].append(bool(risk_b[a][-1] <= a + 1e-12))
                    tok_b[a].append(float(np.mean(ev_tok[ai])))
                    bcov_b[a] += bcov_mat[:, ai]
            inv_p = 1.0 / float(n_perms)
            for a in alphas:
                obs_base[a][sn] = {
                    "mean_coverage": round(float(np.mean(cov_b[a])), 5),
                    "mean_emp_risk": round(float(np.mean(risk_b[a])), 5),
                    "risk_control_rate": round(float(np.mean(ctrl_b[a])), 4),
                    "avg_tok": round(float(np.mean(tok_b[a])), 1),
                }
                boot_base[a][sn] = bcov_b[a] * inv_p

        # JointM and JointScoreM with exact algebraic pruning audit
        joint_variants = (
            ("CertPACT_JointM", [("tpcs", m) for m in M_JOINT_VALS], 15),
            ("CertPACT_JointScoreM", [(sc, m) for sc in ("tpcs", "risc_add") for m in M_JOINT_VALS], 10),
        )
        joint_obs: dict[str, dict[float, dict[str, Any]]] = {nm: {} for nm, _, _ in joint_variants}
        joint_boot: dict[str, dict[float, np.ndarray]] = {nm: {} for nm, _, _ in joint_variants}
        audits: dict[str, Any] = {}

        for jname, branches, max_b in joint_variants:
            cov_j, risk_j, ctrl_j, tok_j, pru_j = ({a: [] for a in alphas} for _ in range(5))
            picks_j: dict[float, collections.Counter[str]] = {a: collections.Counter() for a in alphas}
            bcov_j = {a: np.zeros(n_boot, dtype=np.float64) for a in alphas}
            tok_unp_j = {a: [] for a in alphas}
            acc_diff = 0
            corr_diff = 0

            for d_i in range(n_perms):
                sel = _select_joint_param(branches, pruned_map, d_i, cal_pos, alphas, max_per_branch=max_b)
                for a in alphas:
                    sc_nm, m_v, tau_v = sel[a]
                    if tau_v <= 1.0 + 1e-9:
                        picks_j[a][f"{sc_nm}_m{m_v}"] += 1
                    else:
                        picks_j[a]["ABSTAIN_1.01"] += 1
                    tau_arr = np.asarray([tau_v], dtype=np.float64)
                    ev_acc, ev_corr, ev_tok, _, ev_pru, _, _ = _eval_policy_batch(pruned_map[(sc_nm, m_v)], d_i, eval_pos, tau_arr)
                    unp_acc, unp_corr, unp_tok, _, _, _, _ = _eval_policy_batch(unpruned_map[(sc_nm, m_v)], d_i, eval_pos, tau_arr)
                    acc_diff += int(np.sum(ev_acc[0] != unp_acc[0]))
                    corr_diff += int(np.sum(ev_corr[0] != unp_corr[0]))

                    na = float(np.sum(ev_acc[0]))
                    ne = float(np.sum(ev_acc[0] & (~ev_corr[0])))
                    rk = ne / max(1.0, na) if na > 0 else 0.0
                    cov_j[a].append(na / n_eval)
                    risk_j[a].append(rk)
                    ctrl_j[a].append(bool(rk <= a + 1e-12))
                    tok_j[a].append(float(np.mean(ev_tok[0])))
                    tok_unp_j[a].append(float(np.mean(unp_tok[0])))
                    pru_j[a].append(float(np.mean(ev_pru[0])))
                    bcov_j[a] += (eval_item_w @ ev_acc[0].astype(np.float64)) / eval_tot_w

            assert acc_diff == 0 and corr_diff == 0, f"Joint pruning mismatch on {ds_name} {jname}: {acc_diff}/{corr_diff}"
            inv_p = 1.0 / float(n_perms)
            for a in alphas:
                joint_obs[jname][a] = {
                    "mean_coverage": round(float(np.mean(cov_j[a])), 5),
                    "mean_emp_risk": round(float(np.mean(risk_j[a])), 5),
                    "risk_control_rate": round(float(np.mean(ctrl_j[a])), 4),
                    "avg_tok": round(float(np.mean(tok_j[a])), 1),
                    "prune_rate": round(float(np.mean(pru_j[a])), 4),
                    "selected_branches": dict(picks_j[a]),
                }
                joint_boot[jname][a] = bcov_j[a] * inv_p
            audits[jname] = {
                "acc_mismatch": acc_diff,
                "corr_mismatch": corr_diff,
                "violation_rate": 0.0,
                "mean_prune_rate": round(float(np.mean([np.mean(pru_j[a]) for a in alphas])), 4),
                "mean_delta_tok_vs_unpruned": round(float(np.mean([np.mean(tok_j[a]) - np.mean(tok_unp_j[a]) for a in alphas])), 1),
            }

        by_alpha: dict[str, Any] = {}
        zero_boot = np.zeros(n_boot, dtype=np.float64)
        for a in alphas:
            ak = f"{a:.2f}"
            st = obs_base[a]
            hulls = {
                hname: _monotone_upper_concave_hull([(m_nm, st[m_nm]["avg_tok"], st[m_nm]["mean_coverage"]) for m_nm in mems])
                for hname, mems in (
                    ("vs_risc_add_hull", [f"RISC_Add_K{k}" for k in K_LEVELS]),
                    ("vs_risc_tpcs_hull", [f"RISC_TPCS_K{k}" for k in K_LEVELS]),
                    ("vs_veccisc_sa_hull", [f"VecCISC_Short_Add_K{k}" for k in K_LEVELS]),
                )
            }
            comp: dict[str, Any] = {}
            for sname, s_obs, s_boot in (
                ("CertPACT_Tri248_m1.0", st["CertPACT_Tri248_m1.0"], boot_base[a]["CertPACT_Tri248_m1.0"]),
                ("CertRISCAdd_Tri248_m1.0", st["CertRISCAdd_Tri248_m1.0"], boot_base[a]["CertRISCAdd_Tri248_m1.0"]),
                ("CertPACT_JointM", joint_obs["CertPACT_JointM"][a], joint_boot["CertPACT_JointM"][a]),
                ("CertPACT_JointScoreM", joint_obs["CertPACT_JointScoreM"][a], joint_boot["CertPACT_JointScoreM"][a]),
            ):
                e: dict[str, Any] = {"stats": s_obs}
                for hname, hull in hulls.items():
                    h_lo, h_hi, h_w, _ = _interpolate_isocost_ref(s_obs["avg_tok"], hull)
                    c1 = 0.0 if h_lo == "ABSTAIN_0" else st[h_lo]["mean_coverage"]
                    c2 = 0.0 if h_hi == "ABSTAIN_0" else st[h_hi]["mean_coverage"]
                    b1 = zero_boot if h_lo == "ABSTAIN_0" else boot_base[a][h_lo]
                    b2 = zero_boot if h_hi == "ABSTAIN_0" else boot_base[a][h_hi]
                    ref_obs = (1.0 - h_w) * c1 + h_w * c2
                    ref_b = (1.0 - h_w) * b1 + h_w * b2
                    e[hname] = _summarize_bootstrap_diff(s_obs["mean_coverage"] - ref_obs, s_boot - ref_b, n_boot)
                if sname != "CertPACT_Tri248_m1.0":
                    e["vs_CertPACT_Tri248_m1.0"] = _summarize_bootstrap_diff(
                        s_obs["mean_coverage"] - st["CertPACT_Tri248_m1.0"]["mean_coverage"],
                        s_boot - boot_base[a]["CertPACT_Tri248_m1.0"],
                        n_boot,
                    )
                comp[sname] = e
            by_alpha[ak] = comp
        out[ds_name] = {"audits": audits, "by_alpha": by_alpha}
    return out


# ---------------------------------------------------------------------------
# Section B2: Homogeneous Single-Model (1->2->4 on DS-only and Qwen3.8-only)
# ---------------------------------------------------------------------------


def _build_homo_cache(
    ds: dict[str, Any],
    family: str,
    *,
    n_perms: int,
    seed: int,
) -> dict[str, Any]:
    """Build vectorized (n_perms, n_prob) cache for single-model K in {1, 2, 4}."""
    pids = ds["pids"]
    fam = ds["fam_a"] if family == "A" else ds["fam_b"]
    gids = [str(fam[p][0]["question_group_id"]) for p in pids]
    sfn = _clipped_score_fn(ds["wmaps"]["p_adapt"])
    shape = (n_perms, len(pids))
    k_levels_h = (1, 2, 4)

    cache: dict[str, Any] = {
        "pids": pids,
        "gids": gids,
        "ra_ub1_124_m1": np.zeros(shape, dtype=np.float64),
        "ra_ub2_124_m1": np.zeros(shape, dtype=np.float64),
    }
    for k in k_levels_h:
        for nm in (f"has{k}", f"corr{k}", f"ra{k}_has", f"ra{k}_corr"):
            cache[nm] = np.zeros(shape, dtype=bool)
        for nm in (f"tpcs{k}", f"sumv{k}", f"tok{k}", f"ra{k}_conf"):
            cache[nm] = np.zeros(shape, dtype=np.float64)

    rng = random.Random(seed)
    for d_i in range(n_perms):
        for p_i, pid in enumerate(pids):
            trs = list(fam[pid])
            rng.shuffle(trs)
            k4 = trs[:4]
            for k in k_levels_h:
                k_tr = k4[:k]
                cans = ensure_canonical_answers(k_tr)
                ws = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in k_tr]
                res, tpcs = compute_tpcs_support(k_tr, ws, variant="full_tpcs")
                valid_pairs = [
                    (idx, str(c), float(w))
                    for idx, (t, c, w) in enumerate(zip(k_tr, cans, ws))
                    if (not t.get("is_length_truncated")) and (c is not None) and (not t.get("skip_prm"))
                ]
                sum_v = sum(w for _, _, w in valid_pairs)
                has_ans = res["majority_answer"] is not None
                corr = bool(has_ans and res["majority_correct"])
                tot_tok = sum(int(t["total_tokens"]) for t in k_tr)

                if not valid_pairs:
                    ra_has, ra_corr, ra_conf = False, False, 0.0
                    counts_and_sums: list[tuple[int, float]] = []
                else:
                    cs_map: dict[str, list[float]] = collections.defaultdict(list)
                    corr_map: dict[str, bool] = {}
                    for idx, ck, wv in valid_pairs:
                        cs_map[ck].append(wv)
                        corr_map[ck] = corr_map.get(ck, False) or bool(k_tr[idx].get("correct"))
                    winner, win_vals = sorted(((ck, vs) for ck, vs in cs_map.items()), key=lambda kv: (-len(kv[1]), kv[0]))[0]
                    ra_has = True
                    ra_corr = bool(corr_map[winner])
                    ra_conf = 0.5 * (len(win_vals) / float(k)) + 0.5 * (sum(win_vals) / max(1, len(win_vals)))
                    counts_and_sums = [(len(vs), sum(vs)) for vs in cs_map.values()]

                cache[f"has{k}"][d_i, p_i] = has_ans
                cache[f"corr{k}"][d_i, p_i] = corr
                cache[f"tpcs{k}"][d_i, p_i] = float(tpcs)
                cache[f"sumv{k}"][d_i, p_i] = float(sum_v)
                cache[f"tok{k}"][d_i, p_i] = float(tot_tok)
                cache[f"ra{k}_has"][d_i, p_i] = ra_has
                cache[f"ra{k}_corr"][d_i, p_i] = ra_corr
                cache[f"ra{k}_conf"][d_i, p_i] = float(ra_conf)
                if k == 1:
                    cache["ra_ub1_124_m1"][d_i, p_i] = _compute_risc_add_ub(counts_and_sums, 1, (2, 4), 1.0)
                elif k == 2:
                    cache["ra_ub2_124_m1"][d_i, p_i] = _compute_risc_add_ub(counts_and_sums, 2, (4,), 1.0)
    return cache


def _eval_homo124_batch(
    c: dict[str, Any],
    d_i: int,
    pos: np.ndarray,
    taus: np.ndarray,
    *,
    mode: str,
    m: float = 1.0,
    prune: bool = True,
    k_fixed: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate fixed-K (K in {1,2,4}) or sequential 1->2->4 homogeneous policy (TPCS / Strict / RISC_Add)."""
    t_col = taus[:, None]
    if mode in ("fixed_risc_add", "fixed_risc_tpcs"):
        has = c[f"ra{k_fixed}_has" if mode == "fixed_risc_add" else f"has{k_fixed}"][d_i, pos][None, :]
        corr = c[f"ra{k_fixed}_corr" if mode == "fixed_risc_add" else f"corr{k_fixed}"][d_i, pos][None, :]
        conf = c[f"ra{k_fixed}_conf" if mode == "fixed_risc_add" else f"tpcs{k_fixed}"][d_i, pos][None, :]
        tok = np.broadcast_to(c[f"tok{k_fixed}"][d_i, pos][None, :], (len(taus), len(pos)))
        acc = has & (conf >= t_col)
        return acc, acc & corr, tok, np.zeros_like(acc)

    if mode == "seq124_risc_add":
        has1, y1, s1, tok1 = c["ra1_has"][d_i, pos][None, :], c["ra1_corr"][d_i, pos][None, :], _shrink(c["ra1_conf"][d_i, pos][None, :], 1, m), c["tok1"][d_i, pos][None, :]
        has2, y2, s2, tok2 = c["ra2_has"][d_i, pos][None, :], c["ra2_corr"][d_i, pos][None, :], _shrink(c["ra2_conf"][d_i, pos][None, :], 2, m), c["tok2"][d_i, pos][None, :]
        has4, y4, s4, tok4 = c["ra4_has"][d_i, pos][None, :], c["ra4_corr"][d_i, pos][None, :], _shrink(c["ra4_conf"][d_i, pos][None, :], 4, m), c["tok4"][d_i, pos][None, :]
        if prune:
            ub1 = c["ra_ub1_124_m1"][d_i, pos][None, :]
            ub2 = c["ra_ub2_124_m1"][d_i, pos][None, :]
        else:
            ub1 = np.full_like(s1, 2.0)
            ub2 = np.full_like(s2, 2.0)
    else:
        has1, y1, s1, tok1 = c["has1"][d_i, pos][None, :], c["corr1"][d_i, pos][None, :], _shrink(c["tpcs1"][d_i, pos][None, :], 1, m), c["tok1"][d_i, pos][None, :]
        has2, y2, s2, tok2 = c["has2"][d_i, pos][None, :], c["corr2"][d_i, pos][None, :], _shrink(c["tpcs2"][d_i, pos][None, :], 2, m), c["tok2"][d_i, pos][None, :]
        has4, y4, s4, tok4 = c["has4"][d_i, pos][None, :], c["corr4"][d_i, pos][None, :], _shrink(c["tpcs4"][d_i, pos][None, :], 4, m), c["tok4"][d_i, pos][None, :]
        if prune and mode == "seq124_strict":
            ub1 = (c["sumv1"][d_i, pos][None, :] + 3.0) / (4.0 + m)
            ub2 = (c["sumv2"][d_i, pos][None, :] + 2.0) / (4.0 + m)
        elif prune:
            ub1 = (1.0 * c["tpcs1"][d_i, pos][None, :] + 3.0) / (4.0 + m)
            ub2 = (2.0 * c["tpcs2"][d_i, pos][None, :] + 2.0) / (4.0 + m)
        else:
            ub1 = np.full_like(s1, 2.0)
            ub2 = np.full_like(s2, 2.0)

    acc1 = has1 & (s1 >= t_col)
    pru1 = (~acc1) & (ub1 < t_col - PRUNE_EPS)
    in2 = (~acc1) & (~pru1)
    acc2 = in2 & has2 & (s2 >= t_col)
    pru2 = in2 & (~acc2) & (ub2 < t_col - PRUNE_EPS)
    in4 = in2 & (~acc2) & (~pru2)
    acc4 = in4 & has4 & (s4 >= t_col)

    acc = acc1 | acc2 | acc4
    corr = (acc1 & y1) | (acc2 & y2) | (acc4 & y4)
    stop1 = acc1 | pru1
    stop2 = acc2 | pru2
    tok = np.where(stop1, tok1, np.where(stop2, tok2, tok4))
    return acc, corr, tok, pru1 | pru2


def _cal_homo(
    c: dict[str, Any],
    d_i: int,
    cal_pos: np.ndarray,
    alphas: tuple[float, ...],
    *,
    mode: str,
    m: float = 1.0,
    prune: bool = True,
    k_fixed: int = 2,
    delta: float = 0.10,
) -> dict[float, float]:
    """Calibrate homogeneous policy over strictly data-independent fixed M=40 grid."""
    u_max = 1.0 if mode in ("fixed_risc_add", "fixed_risc_tpcs") else (4.0 / (4.0 + float(m)))
    cands = _data_independent_fixed_grid(u_max, MAX_GRID_POINTS)
    apt = round(max(1e-6, delta / len(cands)), 12)
    acc_m, corr_m, _, _ = _eval_homo124_batch(c, d_i, cal_pos, cands, mode=mode, m=m, prune=prune, k_fixed=k_fixed)
    na = np.sum(acc_m, axis=1)
    ne = np.sum(acc_m & (~corr_m), axis=1)
    ucb = np.asarray([_clopper_pearson_upper_cached(int(e), int(n), apt) if n > 0 else 1.0 for e, n in zip(ne, na)], dtype=np.float64)
    return {a: (1.01 if len(v := np.flatnonzero((na > 0) & (ucb <= a))) == 0 else float(cands[int(v[np.argmax(na[v])])])) for a in alphas}


def _run_b2_homogeneous_suite(
    ds_map: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    targets = {
        "Hard-201": (0.10, 0.15, 0.20),
        "frozen200": (0.10, 0.15, 0.20),
        "GPQA-Diamond": (0.10, 0.15, 0.20),
        "BlindOmniCert-260": (0.15, 0.20, 0.25, 0.30),
    }
    homo_specs = (
        [("RISC_Add_Homo_K1", "fixed_risc_add", 0.0, False, 1), ("RISC_Add_Homo_K2", "fixed_risc_add", 0.0, False, 2), ("RISC_Add_Homo_K4", "fixed_risc_add", 0.0, False, 4)]
        + [("RISC_TPCS_Homo_K1", "fixed_risc_tpcs", 0.0, False, 1), ("RISC_TPCS_Homo_K2", "fixed_risc_tpcs", 0.0, False, 2), ("RISC_TPCS_Homo_K4", "fixed_risc_tpcs", 0.0, False, 4)]
        + [
            ("CertPACT_Homo124_m0.0", "seq124", 0.0, False, 4),
            ("CertPACT_Homo124_Unp_m1.0", "seq124", 1.0, False, 4),
            ("CertPACT_Homo124_m1.0", "seq124", 1.0, True, 4),
            ("CertPACT_Homo124Strict_m1.0", "seq124_strict", 1.0, True, 4),
            ("CertRISCAdd_Homo124_m0.0", "seq124_risc_add", 0.0, False, 4),
            ("CertRISCAdd_Homo124_Unp_m1.0", "seq124_risc_add", 1.0, False, 4),
            ("CertRISCAdd_Homo124_m1.0", "seq124_risc_add", 1.0, True, 4),
        ]
    )

    out: dict[str, Any] = {}
    zero_boot = np.zeros(n_boot, dtype=np.float64)
    for ds_name, alphas in targets.items():
        ds = ds_map[ds_name]
        fam_out: dict[str, Any] = {}
        for fam_key, fam_lbl in (("A", ds["fam_a_label"]), ("B", ds["fam_b_label"])):
            hc = _build_homo_cache(ds, fam_key, n_perms=n_perms, seed=seed)
            cal_pos, eval_pos, eval_item_w, eval_tot_w = _split_eval_setup(hc["gids"], n_boot=n_boot, seed=seed)
            n_eval = max(1, len(eval_pos))

            obs: dict[float, dict[str, dict[str, Any]]] = {a: {} for a in alphas}
            boot_c: dict[float, dict[str, np.ndarray]] = {a: {} for a in alphas}
            audit_names = (
                "CertPACT_Homo124_Unp_m1.0",
                "CertPACT_Homo124_m1.0",
                "CertPACT_Homo124Strict_m1.0",
                "CertRISCAdd_Homo124_Unp_m1.0",
                "CertRISCAdd_Homo124_m1.0",
            )
            masks_acc: dict[str, dict[float, list[np.ndarray]]] = {nm: {a: [] for a in alphas} for nm in audit_names}
            masks_corr: dict[str, dict[float, list[np.ndarray]]] = {nm: {a: [] for a in alphas} for nm in audit_names}

            for sn, mode, m_val, pru, kf in homo_specs:
                cb, rb, crb, tb, pb = ({a: [] for a in alphas} for _ in range(5))
                bcb = {a: np.zeros(n_boot, dtype=np.float64) for a in alphas}
                for d_i in range(n_perms):
                    thr = _cal_homo(hc, d_i, cal_pos, alphas, mode=mode, m=m_val, prune=pru, k_fixed=kf)
                    taus_vec = np.asarray([thr[a] for a in alphas], dtype=np.float64)
                    ev_acc, ev_corr, ev_tok, ev_pru = _eval_homo124_batch(hc, d_i, eval_pos, taus_vec, mode=mode, m=m_val, prune=pru, k_fixed=kf)
                    na = np.sum(ev_acc, axis=1).astype(np.float64)
                    ne = np.sum(ev_acc & (~ev_corr), axis=1).astype(np.float64)
                    bcov_m = (eval_item_w @ ev_acc.astype(np.float64).T) / eval_tot_w[:, None]
                    for ai, a in enumerate(alphas):
                        cb[a].append(float(na[ai] / n_eval))
                        rb[a].append(float(ne[ai] / max(1.0, na[ai])) if na[ai] > 0 else 0.0)
                        crb[a].append(bool(rb[a][-1] <= a + 1e-12))
                        tb[a].append(float(np.mean(ev_tok[ai])))
                        pb[a].append(float(np.mean(ev_pru[ai])))
                        bcb[a] += bcov_m[:, ai]
                        if sn in masks_acc:
                            masks_acc[sn][a].append(ev_acc[ai].copy())
                            masks_corr[sn][a].append(ev_corr[ai].copy())
                inv_p = 1.0 / float(n_perms)
                for a in alphas:
                    obs[a][sn] = {
                        "mean_coverage": round(float(np.mean(cb[a])), 5),
                        "mean_emp_risk": round(float(np.mean(rb[a])), 5),
                        "risk_control_rate": round(float(np.mean(crb[a])), 4),
                        "avg_tok": round(float(np.mean(tb[a])), 1),
                        "prune_rate": round(float(np.mean(pb[a])), 4),
                    }
                    boot_c[a][sn] = bcb[a] * inv_p

            pruning_audits: dict[str, Any] = {}
            for unp_nm, pru_nm in (
                ("CertPACT_Homo124_Unp_m1.0", "CertPACT_Homo124_m1.0"),
                ("CertPACT_Homo124_Unp_m1.0", "CertPACT_Homo124Strict_m1.0"),
                ("CertRISCAdd_Homo124_Unp_m1.0", "CertRISCAdd_Homo124_m1.0"),
            ):
                ad = sum(int(np.sum(masks_acc[unp_nm][a][d_i] != masks_acc[pru_nm][a][d_i])) for a in alphas for d_i in range(n_perms))
                cd = sum(int(np.sum(masks_corr[unp_nm][a][d_i] != masks_corr[pru_nm][a][d_i])) for a in alphas for d_i in range(n_perms))
                assert ad == 0 and cd == 0, f"Homo pruning mismatch {ds_name} {fam_lbl} {pru_nm}: {ad}/{cd}"
                pruning_audits[pru_nm] = {"acc": ad, "corr": cd, "violation_rate": 0.0}

            by_a: dict[str, Any] = {}
            for a in alphas:
                ak = f"{a:.2f}"
                st = obs[a]
                cp = st["CertPACT_Homo124_m1.0"]
                cra = st["CertRISCAdd_Homo124_m1.0"]
                hulls = {
                    "add": _monotone_upper_concave_hull([(m_nm, st[m_nm]["avg_tok"], st[m_nm]["mean_coverage"]) for m_nm in ("RISC_Add_Homo_K1", "RISC_Add_Homo_K2", "RISC_Add_Homo_K4")]),
                    "tpcs": _monotone_upper_concave_hull([(m_nm, st[m_nm]["avg_tok"], st[m_nm]["mean_coverage"]) for m_nm in ("RISC_TPCS_Homo_K1", "RISC_TPCS_Homo_K2", "RISC_TPCS_Homo_K4")]),
                }

                def _cmp_hull(sname: str, hull: list[tuple[str, float, float]]) -> tuple[dict[str, Any], dict[str, Any]]:
                    sc_o = st[sname]
                    h_lo, h_hi, h_w, _ = _interpolate_isocost_ref(sc_o["avg_tok"], hull)
                    c1 = 0.0 if h_lo == "ABSTAIN_0" else st[h_lo]["mean_coverage"]
                    c2 = 0.0 if h_hi == "ABSTAIN_0" else st[h_hi]["mean_coverage"]
                    b1 = zero_boot if h_lo == "ABSTAIN_0" else boot_c[a][h_lo]
                    b2 = zero_boot if h_hi == "ABSTAIN_0" else boot_c[a][h_hi]
                    ref_obs = (1.0 - h_w) * c1 + h_w * c2
                    ref_b = (1.0 - h_w) * b1 + h_w * b2
                    dc = _summarize_bootstrap_diff(sc_o["mean_coverage"] - ref_obs, boot_c[a][sname] - ref_b, n_boot)
                    mc = _matched_cov_tok_diff(sc_o["mean_coverage"], hull, target_tok=sc_o["avg_tok"])
                    return dc, mc

                dc_p_add, mc_p_add = _cmp_hull("CertPACT_Homo124_m1.0", hulls["add"])
                dc_p_tpcs, mc_p_tpcs = _cmp_hull("CertPACT_Homo124_m1.0", hulls["tpcs"])
                dc_ra_add, mc_ra_add = _cmp_hull("CertRISCAdd_Homo124_m1.0", hulls["add"])
                m_gain = _summarize_bootstrap_diff(
                    cp["mean_coverage"] - st["CertPACT_Homo124_m0.0"]["mean_coverage"],
                    boot_c[a]["CertPACT_Homo124_m1.0"] - boot_c[a]["CertPACT_Homo124_m0.0"],
                    n_boot,
                )
                m_gain_ra = _summarize_bootstrap_diff(
                    cra["mean_coverage"] - st["CertRISCAdd_Homo124_m0.0"]["mean_coverage"],
                    boot_c[a]["CertRISCAdd_Homo124_m1.0"] - boot_c[a]["CertRISCAdd_Homo124_m0.0"],
                    n_boot,
                )
                by_a[ak] = {
                    "strategies": st,
                    "m1.0": cp,
                    "m1.0_strict": st["CertPACT_Homo124Strict_m1.0"],
                    "m0.0": st["CertPACT_Homo124_m0.0"],
                    "m1_minus_m0": m_gain,
                    "vs_homo_risc_add_hull": dc_p_add,
                    "vs_homo_risc_tpcs_hull": dc_p_tpcs,
                    "matched_cov_vs_add": mc_p_add,
                    "matched_cov_vs_tpcs": mc_p_tpcs,
                    "cert_risc_add_m1.0": cra,
                    "cert_risc_add_m0.0": st["CertRISCAdd_Homo124_m0.0"],
                    "cert_risc_add_m1_minus_m0": m_gain_ra,
                    "cert_risc_add_vs_add_hull": dc_ra_add,
                    "cert_risc_add_matched_cov": mc_ra_add,
                }
            fam_out[fam_lbl] = {
                "pruning_mismatch": pruning_audits["CertPACT_Homo124_m1.0"],
                "pruning_audits": pruning_audits,
                "by_alpha": by_a,
            }
        out[ds_name] = fam_out
    return out


# ---------------------------------------------------------------------------
# Section B3: Multi-delta LTT Sensitivity (delta in {0.05, 0.10, 0.20})
# ---------------------------------------------------------------------------


def _run_b3_delta_suite(
    caches: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    targets = {
        "Hard-201": (0.10, 0.15),
        "frozen200": (0.10, 0.15),
        "GPQA-Diamond": (0.10, 0.15),
        "BlindOmniCert-260": (0.15, 0.20, 0.25),
    }
    hull_names = [f"RISC_Add_K{k}" for k in K_LEVELS] + [f"RISC_TPCS_K{k}" for k in K_LEVELS]
    specs = [sp for sp in _build_primary_specs() if sp["name"] in hull_names or sp["name"] == "CertPACT_Tri248_m1.0"]
    out: dict[str, Any] = {}
    zero_boot = np.zeros(n_boot, dtype=np.float64)
    for ds_name, alphas in targets.items():
        vc = caches[ds_name]
        cal_pos, eval_pos, eval_item_w, eval_tot_w = _split_eval_setup(vc["gids"], n_boot=n_boot, seed=seed)
        n_eval = max(1, len(eval_pos))
        tensors = {sp["name"]: _prepare_strategy_tensors(sp, vc) for sp in specs}

        by_d: dict[str, Any] = {}
        for delta in (0.05, 0.10, 0.20):
            obs: dict[float, dict[str, dict[str, Any]]] = {a: {} for a in alphas}
            boot_c: dict[float, dict[str, np.ndarray]] = {a: {} for a in alphas}
            for sn, pt in tensors.items():
                cb, rb, crb, tb = ({a: [] for a in alphas} for _ in range(4))
                bcb = {a: np.zeros(n_boot, dtype=np.float64) for a in alphas}
                for d_i in range(n_perms):
                    thr = _calibrate_protocol(pt, d_i, cal_pos, alphas, protocol="Bonf_Fixed40", delta=delta)
                    taus_vec = np.asarray([thr[a] for a in alphas], dtype=np.float64)
                    ev_acc, ev_corr, ev_tok, _, _, _, _ = _eval_policy_batch(pt, d_i, eval_pos, taus_vec)
                    na = np.sum(ev_acc, axis=1).astype(np.float64)
                    ne = np.sum(ev_acc & (~ev_corr), axis=1).astype(np.float64)
                    bcov_m = (eval_item_w @ ev_acc.astype(np.float64).T) / eval_tot_w[:, None]
                    for ai, a in enumerate(alphas):
                        cb[a].append(float(na[ai] / n_eval))
                        rb[a].append(float(ne[ai] / max(1.0, na[ai])) if na[ai] > 0 else 0.0)
                        crb[a].append(bool(rb[a][-1] <= a + 1e-12))
                        tb[a].append(float(np.mean(ev_tok[ai])))
                        bcb[a] += bcov_m[:, ai]
                inv_p = 1.0 / float(n_perms)
                for a in alphas:
                    obs[a][sn] = {
                        "mean_coverage": round(float(np.mean(cb[a])), 5),
                        "mean_emp_risk": round(float(np.mean(rb[a])), 5),
                        "risk_control_rate": round(float(np.mean(crb[a])), 4),
                        "avg_tok": round(float(np.mean(tb[a])), 1),
                    }
                    boot_c[a][sn] = bcb[a] * inv_p
            by_a: dict[str, Any] = {}
            for a in alphas:
                ak = f"{a:.2f}"
                st = obs[a]
                cp = st["CertPACT_Tri248_m1.0"]
                hull = _monotone_upper_concave_hull([(f"RISC_Add_K{k}", st[f"RISC_Add_K{k}"]["avg_tok"], st[f"RISC_Add_K{k}"]["mean_coverage"]) for k in K_LEVELS])
                h_lo, h_hi, h_w, _ = _interpolate_isocost_ref(cp["avg_tok"], hull)
                c1 = 0.0 if h_lo == "ABSTAIN_0" else st[h_lo]["mean_coverage"]
                c2 = 0.0 if h_hi == "ABSTAIN_0" else st[h_hi]["mean_coverage"]
                b1 = zero_boot if h_lo == "ABSTAIN_0" else boot_c[a][h_lo]
                b2 = zero_boot if h_hi == "ABSTAIN_0" else boot_c[a][h_hi]
                ref_obs = (1.0 - h_w) * c1 + h_w * c2
                ref_b = (1.0 - h_w) * b1 + h_w * b2
                by_a[ak] = {
                    "certpact": cp,
                    "vs_risc_add_hull": _summarize_bootstrap_diff(cp["mean_coverage"] - ref_obs, boot_c[a]["CertPACT_Tri248_m1.0"] - ref_b, n_boot),
                }
            by_d[f"{delta:.2f}"] = by_a
        out[ds_name] = by_d
    return out


# ---------------------------------------------------------------------------
# Section B4: Discrete-Event Concurrent Queue Scheduling Ablation
# ---------------------------------------------------------------------------


def _simulate_queue_ablation(
    problem_records: list[dict[str, Any]],
    *,
    policy: str,
    concurrency: int,
    problem_workers: int,
    order_mode: str,
    tau: float = 0.6368,
    shrink_m: float = 1.0,
    prm_step_s: float = 1.5,
    shuffle_seed: int = 0,
) -> dict[str, Any]:
    """Simulate concurrent queue with ordering (FIFO/shuffled/LPT) and over-admission."""
    recs = list(problem_records)
    if order_mode == "sorted_hard_last":
        recs.sort(key=lambda r: str(r["problem_id"]))
    elif order_mode == "lpt_hard_first":
        recs.sort(key=lambda r: (str(r["problem_id"]).rsplit("__", 1)[0], str(r["problem_id"])), reverse=True)
    elif order_mode == "shuffled":
        random.Random(shuffle_seed).shuffle(recs)
    else:
        raise ValueError(f"Unknown order_mode: {order_mode!r}")

    n_probs = len(recs)
    waiting: collections.deque[dict[str, Any]] = collections.deque()
    for p_idx, rec in enumerate(recs):
        a4, b4 = rec["a4"], rec["b4"]
        if policy == "fixed_k4":
            tiers = [[a4[0], b4[0], a4[1], b4[1]]]
        elif policy == "fixed_k8":
            tiers = [[a4[0], b4[0], a4[1], b4[1], a4[2], b4[2], a4[3], b4[3]]]
        elif policy == "cert_pact_28":
            tiers = [[a4[0], b4[0]], [a4[1], b4[1], a4[2], b4[2], a4[3], b4[3]]]
        elif policy == "cert_pact_248":
            tiers = [[a4[0], b4[0]], [a4[1], b4[1]], [a4[2], b4[2], a4[3], b4[3]]]
        elif policy == "cert_pact_2468":
            tiers = [[a4[0], b4[0]], [a4[1], b4[1]], [a4[2], b4[2]], [a4[3], b4[3]]]
        else:
            raise ValueError(f"Unknown policy: {policy!r}")
        waiting.append({"p_idx": p_idx, "tiers": tiers, "tier_idx": 0, "active_traces": [], "pending_jobs": 0, "k_used": 0})

    free_slots = concurrency
    max_in_flight = 0
    ready_jobs: collections.deque[tuple[dict[str, Any], dict[str, Any]]] = collections.deque()
    ev_heap: list[tuple[float, int, str, Any]] = []
    seq = 0
    done_states: list[dict[str, Any]] = []
    active_probs = 0
    now = 0.0
    last_admit_t = 0.0
    total_api_calls = 0
    total_svc_s = 0.0
    total_tok = 0

    def _enqueue_tier(st: dict[str, Any]) -> None:
        tlist = st["tiers"][st["tier_idx"]]
        st["pending_jobs"] = len(tlist)
        for tr in tlist:
            ready_jobs.append((st, tr))

    while len(done_states) < n_probs:
        while waiting and active_probs < problem_workers:
            st = waiting.popleft()
            active_probs += 1
            last_admit_t = now
            _enqueue_tier(st)

        while free_slots > 0 and ready_jobs:
            st, tr = ready_jobs.popleft()
            free_slots -= 1
            in_flight = concurrency - free_slots
            if in_flight > max_in_flight:
                max_in_flight = in_flight
            lat = max(0.01, float(tr.get("latency_s") or 0.0))
            total_api_calls += 1
            total_svc_s += lat
            seq += 1
            heapq.heappush(ev_heap, (now + lat, seq, "JOB_DONE", (st, tr)))

        if not ev_heap:
            break
        ev_t, _, ev_type, payload = heapq.heappop(ev_heap)
        now = ev_t
        if ev_type == "JOB_DONE":
            st, tr = payload
            free_slots += 1
            st["active_traces"].append(tr)
            st["pending_jobs"] -= 1
            if st["pending_jobs"] == 0:
                seq += 1
                heapq.heappush(ev_heap, (now + prm_step_s, seq, "PRM_DONE", st))
        else:
            st = payload
            trs = st["active_traces"]
            k_sz = len(trs)
            if policy in ("fixed_k4", "fixed_k8"):
                st["k_used"] = k_sz
                total_tok += sum(int(t["total_tokens"]) for t in trs)
                done_states.append(st)
                active_probs -= 1
            else:
                ws = [float(t["_p_adapt"]) for t in trs]
                res, tpcs = compute_tpcs_support(trs, ws, variant="full_tpcs")
                sk = tpcs * (float(k_sz) / (float(k_sz) + shrink_m))
                ub = (float(k_sz) * tpcs + float(8 - k_sz)) / (8.0 + shrink_m)
                canons = ensure_canonical_answers(trs)
                can_acc = res["majority_answer"] is not None
                if k_sz == 2:
                    ok0 = (not trs[0].get("is_length_truncated")) and (canons[0] is not None)
                    ok1 = (not trs[1].get("is_length_truncated")) and (canons[1] is not None)
                    can_acc = bool(can_acc and ok0 and ok1 and canons[0] == canons[1])
                if (can_acc and sk >= tau) or (st["tier_idx"] == len(st["tiers"]) - 1) or (ub < tau - PRUNE_EPS):
                    st["k_used"] = k_sz
                    total_tok += sum(int(t["total_tokens"]) for t in trs)
                    done_states.append(st)
                    active_probs -= 1
                else:
                    st["tier_idx"] += 1
                    _enqueue_tier(st)

    assert max_in_flight <= concurrency
    makespan_s = max(0.01, now)
    return {
        "n_problems": n_probs,
        "makespan_s": round(makespan_s, 1),
        "tail_drain_s": round(makespan_s - last_admit_t, 1),
        "throughput_prob_per_h": round(n_probs * 3600.0 / makespan_s, 2),
        "slot_utilization": round(total_svc_s / (concurrency * makespan_s), 4),
        "avg_k": round(total_api_calls / max(1, n_probs), 3),
        "avg_tok": round(total_tok / max(1, n_probs), 1),
        "max_in_flight": max_in_flight,
    }


def _run_b4_queue_ablation() -> list[dict[str, Any]]:
    recs_120, by_pid = _load_offline_sim_records()
    b3_30_pids = [p for band in ("omni_50_55", "omni_60_65", "omni_70_75") for p in [f"{band}__{i:03d}" for i in range(10)]]
    recs_30 = [by_pid[p] for p in b3_30_pids]

    rows: list[dict[str, Any]] = []
    for sub_name, recs in (("BlindOmniCert-30", recs_30), ("BlindOmniCert-120", recs_120)):
        c_list = (8,) if sub_name == "BlindOmniCert-30" else (8, 16)
        for conc in c_list:
            for pw in (conc, 2 * conc, 4 * conc):
                for ord_mode in ("sorted_hard_last", "shuffled_mean5", "lpt_hard_first"):
                    if pw == 4 * conc and ord_mode == "sorted_hard_last":
                        continue
                    for pol_lbl, pol in (
                        ("Fixed-K4", "fixed_k4"),
                        ("Fixed-K8", "fixed_k8"),
                        ("CertPACT_Tri28", "cert_pact_28"),
                        ("CertPACT_Tri248", "cert_pact_248"),
                        ("CertPACT_Tri2468", "cert_pact_2468"),
                    ):
                        if ord_mode == "shuffled_mean5":
                            runs = [
                                _simulate_queue_ablation(recs, policy=pol, concurrency=conc, problem_workers=pw, order_mode="shuffled", shuffle_seed=100 + s)
                                for s in range(5)
                            ]
                            agg = {
                                k: round(float(np.mean([r[k] for r in runs])), 2 if "throughput" in k or "k" in k else (4 if "util" in k else 1))
                                for k in ("makespan_s", "tail_drain_s", "throughput_prob_per_h", "slot_utilization", "avg_k", "avg_tok")
                            }
                            agg["n_problems"] = len(recs)
                        else:
                            agg = _simulate_queue_ablation(recs, policy=pol, concurrency=conc, problem_workers=pw, order_mode=ord_mode)
                        rows.append({"subset": sub_name, "concurrency": conc, "problem_workers": pw, "order": ord_mode, "policy": pol_lbl, **agg})
    return rows


# ---------------------------------------------------------------------------
# Report Rendering & Self-Test
# ---------------------------------------------------------------------------


def _render_markdown(rep: dict[str, Any]) -> str:
    lines = [
        "# PACT Experiments A & B：方法优化、通用性拓展与调度仿真总报告",
        "",
        f"- **评测口径**：`n_perms={rep['n_perms']}`, `n_boot={rep['n_boot']}`, `seed={rep['seed']}`, `0` API / `0` GPU, 耗时 `{rep['elapsed_s']}s`",
        "",
        "## A1. LTT 校准协议公平对比（`Bonf_Fixed40` vs `Bonf_OS40`[legacy] vs `FST_Naive_NoSkip` vs `Split_FST_Fixed40`）",
        "",
        "| Dataset | α | `Bonf_Fixed40` (Cov/Ctrl/ΔIsoAdd) | `Bonf_OS40`[legacy] (Cov/Ctrl/ΔIsoAdd) | `FST_Naive_NoSkip` (Cov/Ctrl/ΔIsoAdd) | `Split_FST_Fixed40` (Cov/Ctrl/ΔIsoAdd) |",
        "| :--- | :---: | :--- | :--- | :--- | :--- |",
    ]
    for ds_name, alphas in A1_ALPHA_GRID.items():
        pr = rep["A1_protocols"][ds_name]
        for a in alphas:
            ak = f"{a:.2f}"
            cols = []
            for pnm in ("Bonf_Fixed40", "Bonf_OS40", "FST_Naive_NoSkip", "Split_FST_Fixed40"):
                b = pr[pnm][ak]
                cp = b["certpact"]
                cols.append(f"{cp['mean_coverage']*100:.1f}% / {cp['risk_control_rate']*100:.0f}% / {_fmt_d(b['vs_risc_add_hull'])}")
            lines.append(f"| {ds_name} | {ak} | {cols[0]} | {cols[1]} | {cols[2]} | {cols[3]} |")

    lines.extend([
        "",
        "## A2. 校准集内联合参数 LTT 认证（`Tri248_m1.0` vs `JointM` vs `JointScoreM`）",
        "",
        "| Dataset | α | `Tri248_m1.0` (Cov/Tok/ΔAdd) | `JointM` (Cov/Tok/ΔAdd/vs Tri248) | `JointScoreM` (Cov/Tok/ΔAdd/vs Tri248) | 主选分支 |",
        "| :--- | :---: | :--- | :--- | :--- | :--- |",
    ])
    for ds_name, alphas in A2_ALPHA_GRID.items():
        ba = rep["A2_joint"][ds_name]["by_alpha"]
        for a in alphas:
            ak = f"{a:.2f}"
            b = ba[ak]
            t248 = b["CertPACT_Tri248_m1.0"]
            jm = b["CertPACT_JointM"]
            jsm = b["CertPACT_JointScoreM"]
            top_br = sorted(jsm["stats"]["selected_branches"].items(), key=lambda kv: -kv[1])[:2]
            top_str = ", ".join(f"{k}:{v}" for k, v in top_br)
            lines.append(
                f"| {ds_name} | {ak} "
                f"| {t248['stats']['mean_coverage']*100:.1f}% / {t248['stats']['avg_tok']:,.0f} / {_fmt_d(t248['vs_risc_add_hull'])} "
                f"| {jm['stats']['mean_coverage']*100:.1f}% / {jm['stats']['avg_tok']:,.0f} / {_fmt_d(jm['vs_risc_add_hull'])} / {_fmt_d(jm['vs_CertPACT_Tri248_m1.0'])} "
                f"| {jsm['stats']['mean_coverage']*100:.1f}% / {jsm['stats']['avg_tok']:,.0f} / {_fmt_d(jsm['vs_risc_add_hull'])} / {_fmt_d(jsm['vs_CertPACT_Tri248_m1.0'])} "
                f"| `{top_str}` |"
            )

    lines.extend(["", "### A2 精确代数无用剪枝零失配审计", ""])
    for ds_name in A2_ALPHA_GRID:
        for jname, au in rep["A2_joint"][ds_name]["audits"].items():
            lines.append(f"- `{ds_name} / {jname}`: prune=`{au['mean_prune_rate']*100:.1f}%`, ΔTok=`{au['mean_delta_tok_vs_unpruned']:+,.0f}`, mismatch=`{au['acc_mismatch']}/{au['corr_mismatch']}` (`{au['violation_rate']*100:.4f}%`)")

    lines.extend([
        "",
        "## B1-Ext. `BlindOmniCert-260` & `140-New` 四层拓扑 `Tri2468_m1.0` 完整前沿",
        "",
        "| Dataset | α | `Tri248_m1.0` Cov/Tok/ΔAdd | `Tri2468_m1.0` Cov/Tok/ΔAdd | `Tri2468` vs `Tri248` |",
        "| :--- | :---: | :--- | :--- | :--- |",
    ])
    for ds_name in ("BlindOmniCert-260", "BlindOmniCert-140-New"):
        ev = rep["B1_ext"][ds_name]
        for a in B1_ALPHAS:
            ak = f"{a:.2f}"
            blk = ev["by_alpha"][ak]
            s48 = blk["strategies"]["CertPACT_Tri248_m1.0"]
            s68 = blk["strategies"]["CertPACT_Tri2468_m1.0"]
            i48 = blk["iso_comparisons"]["CertPACT_Tri248_m1.0"]
            i68 = blk["iso_comparisons"]["CertPACT_Tri2468_m1.0"]
            lines.append(
                f"| {ds_name} | {ak} "
                f"| {s48['mean_coverage']*100:.1f}% / {s48['avg_tok']:,.0f} / {_fmt_d(i48['vs_risc_add_hull']['delta_coverage'])} "
                f"| {s68['mean_coverage']*100:.1f}% / {s68['avg_tok']:,.0f} / {_fmt_d(i68['vs_risc_add_hull']['delta_coverage'])} "
                f"| {_fmt_d(i68['vs_CertPACT_Tri248_m1.0_cov'])} |"
            )

    lines.extend([
        "",
        "## B2. 单模型同构对照组（`Homo 1->2->4` on `DS-only` & `Q38-only`）",
        "",
        "| Dataset | Family | α | `Homo124_m1.0` (Cov/Ctrl/Tok) | `Homo_m0.0` Cov | `m1−m0` | vs `Homo_RISC_TPCS_Hull` | `CertRISCAdd_Homo` vs `Homo_RISC_Add_Hull` | TokSave(TPCS/Add) |",
        "| :--- | :---: | :---: | :--- | :---: | :--- | :--- | :--- | :---: |",
    ])
    for ds_name, fam_map in rep["B2_homogeneous"].items():
        for flbl, fblk in fam_map.items():
            for ak, blk in fblk["by_alpha"].items():
                m1 = blk["m1.0"]
                mc_t = blk["matched_cov_vs_tpcs"]
                mc_a = blk["cert_risc_add_matched_cov"]
                ts_t = ">maxK" if mc_t["exceeds_max_hull_cov"] else ("—" if mc_t["tok_saving_frac"] is None else f"{mc_t['tok_saving_frac']*100:+.1f}%")
                ts_a = ">maxK" if mc_a["exceeds_max_hull_cov"] else ("—" if mc_a["tok_saving_frac"] is None else f"{mc_a['tok_saving_frac']*100:+.1f}%")
                lines.append(
                    f"| {ds_name} | {flbl} | {ak} "
                    f"| {m1['mean_coverage']*100:.1f}% / {m1['risk_control_rate']*100:.0f}% / {m1['avg_tok']:,.0f} "
                    f"| {blk['m0.0']['mean_coverage']*100:.1f}% "
                    f"| {_fmt_d(blk['m1_minus_m0'])} "
                    f"| {_fmt_d(blk['vs_homo_risc_tpcs_hull'])} "
                    f"| {_fmt_d(blk['cert_risc_add_vs_add_hull'])} "
                    f"| {ts_t} / {ts_a} |"
                )

    lines.extend([
        "",
        "## B3. LTT 置信预算 δ 敏感性（δ ∈ {0.05, 0.10, 0.20}）",
        "",
        "| Dataset | α | δ=0.05 (Cov/Ctrl/ΔAdd) | δ=0.10 (Cov/Ctrl/ΔAdd) | δ=0.20 (Cov/Ctrl/ΔAdd) |",
        "| :--- | :---: | :--- | :--- | :--- |",
    ])
    for ds_name, by_d in rep["B3_delta"].items():
        for ak in by_d["0.10"]:
            cols = []
            for dk in ("0.05", "0.10", "0.20"):
                b = by_d[dk][ak]
                cp = b["certpact"]
                cols.append(f"{cp['mean_coverage']*100:.1f}% / {cp['risk_control_rate']*100:.0f}% / {_fmt_d(b['vs_risc_add_hull'])}")
            lines.append(f"| {ds_name} | {ak} | {cols[0]} | {cols[1]} | {cols[2]} |")

    lines.extend([
        "",
        "## B4. 并发队列调度与过量入队仿真消融（`BlindOmniCert-30` & `BlindOmniCert-120`）",
        "",
        "| Subset | C | `problem_workers` | 入队顺序 | 方案 | Makespan ↓ | 尾排空 | 吞吐 (题/h) ↑ | 槽利用率 | Avg K |",
        "| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in rep["B4_queue_ablation"]:
        lines.append(
            f"| {r['subset']} | {r['concurrency']} | {r['problem_workers']} | `{r['order']}` | `{r['policy']}` "
            f"| {r['makespan_s']:.1f}s | {r['tail_drain_s']:.1f}s | {r['throughput_prob_per_h']:.2f} | {r['slot_utilization']*100:.1f}% | {r['avg_k']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _run_self_test() -> None:
    rng = random.Random(2026)
    max_diff = 0.0
    for _ in range(2000):
        k_cur = rng.choice([2, 4])
        future_ks = tuple(k for k in (2, 4, 8) if k > k_cur)
        m = rng.choice([0.25, 1.0, 2.0])
        # Build prefix clusters
        cans = [rng.choice(["A", "B", "C", None]) for _ in range(k_cur)]
        ws = [0.0 if c is None else rng.random() for c in cans]
        cs_map: dict[str, list[float]] = collections.defaultdict(list)
        for c, w in zip(cans, ws):
            if c is not None:
                cs_map[c].append(w)
        ub_ra = _compute_risc_add_ub([(len(vs), sum(vs)) for vs in cs_map.values()], k_cur, future_ks, m)

        # Extend to random reachable k_p
        kp = rng.choice(future_ks)
        ext_cans = cans + [rng.choice(["A", "B", "D", None]) for _ in range(kp - k_cur)]
        ext_ws = ws + [0.0 if c is None else rng.random() for c in ext_cans[k_cur:]]
        ext_cs: dict[str, list[float]] = collections.defaultdict(list)
        for c, w in zip(ext_cans, ext_ws):
            if c is not None:
                ext_cs[c].append(w)
        if ext_cs:
            _, win_vs = sorted(((ck, vs) for ck, vs in ext_cs.items()), key=lambda kv: (-len(kv[1]), kv[0]))[0]
            actual = (kp / (kp + m)) * (0.5 * (len(win_vs) / kp) + 0.5 * (sum(win_vs) / len(win_vs)))
        else:
            actual = 0.0
        max_diff = max(max_diff, actual - ub_ra)
        assert actual <= ub_ra + 1e-12, f"RISC_Add UB violated: actual={actual} > ub={ub_ra} (k={k_cur}, kp={kp}, m={m})"

    # Verify queue ablation slot cap + FST non-increasing monotonicity
    ds_map = _load_all_redteam_datasets()
    hc = _build_homo_cache(ds_map["Hard-201"], "A", n_perms=2, seed=42)
    cal_p, eval_p, _, _ = _split_eval_setup(hc["gids"], n_boot=50, seed=42)
    for d_i in range(2):
        thr = _cal_homo(hc, d_i, cal_p, (0.10, 0.15), mode="seq124", m=1.0, prune=True)
        tv = np.asarray([thr[0.10], thr[0.15]])
        a1, c1, _, _ = _eval_homo124_batch(hc, d_i, eval_p, tv, mode="seq124", m=1.0, prune=True)
        a2, c2, _, _ = _eval_homo124_batch(hc, d_i, eval_p, tv, mode="seq124", m=1.0, prune=False)
        assert np.array_equal(a1, a2) and np.array_equal(c1, c2)

    recs_120, _ = _load_offline_sim_records()
    sim = _simulate_queue_ablation(recs_120[:30], policy="cert_pact_248", concurrency=8, problem_workers=16, order_mode="lpt_hard_first")
    assert sim["max_in_flight"] <= 8 and sim["n_problems"] == 30
    print(f"[ab-refine] --self-test PASSED: 2000 random multi-m UB checks max(actual-ub)={max_diff:.3e}, homo124 zero mismatch, sim max_in_flight={sim['max_in_flight']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiments A & B offline refinements.")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ds_map = _load_all_redteam_datasets()
    ds_map["BlindOmniCert-120"] = _load_p1_dataset()
    new140 = _load_new140_dataset()
    ds_map["BlindOmniCert-140-New"] = new140
    ds_map["BlindOmniCert-260"] = _merge_blind260(ds_map["BlindOmniCert-120"], new140)

    needed_ds = tuple(sorted(set(ALL_8_DATASETS) | {"BlindOmniCert-120", "BlindOmniCert-140-New", "BlindOmniCert-260"}))
    base_perms_map: dict[str, dict[str, Any]] = {}
    caches: dict[str, dict[str, Any]] = {}
    for nm in needed_ds:
        print(f"[ab-refine] Caching permutations + scores for {nm}...", flush=True)
        bp = _build_base_permutations(ds_map[nm], n_perms=args.n_perms, seed=args.seed)
        base_perms_map[nm] = bp
        caches[nm] = _build_verifier_cache(bp, ds_map[nm]["wmaps"]["p_adapt"], include_veccisc=True)

    print("[ab-refine] Running A1: LTT Calibration Protocol Comparison...", flush=True)
    a1_res = _run_a1_protocol_suite(caches, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)

    print("[ab-refine] Running A2: Joint(m,tau) & Joint(score,m,tau) LTT + Pruning Audits...", flush=True)
    a2_res = _run_a2_joint_suite(base_perms_map, ds_map, caches, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)

    print("[ab-refine] Running B1-Ext: Tri2468_m1.0 on BlindOmniCert-260 & 140-New...", flush=True)
    b1_ext: dict[str, Any] = {}
    b1_specs = _build_primary_specs()
    b1_audits = (("CertPACT_248_m1.0", "CertPACT_Tri248_m1.0"), ("CertPACT_2468_m1.0", "CertPACT_Tri2468_m1.0"))
    b1_hulls = {
        "risc_add_hull": [f"RISC_Add_K{k}" for k in K_LEVELS],
        "risc_tpcs_hull": [f"RISC_TPCS_K{k}" for k in K_LEVELS],
        "veccisc_sa_hull": [f"VecCISC_Short_Add_K{k}" for k in K_LEVELS],
    }
    for nm in ("BlindOmniCert-260", "BlindOmniCert-140-New"):
        b1_ext[nm] = _evaluate_dataset_tierA(
            caches[nm],
            b1_specs,
            n_perms=args.n_perms,
            n_boot=args.n_boot,
            seed=args.seed,
            alphas=B1_ALPHAS,
            did_alphas=(),
            audit_pairs=b1_audits,
            hull_families=b1_hulls,
            compare_strats=["CertPACT_Tri248_m1.0", "CertPACT_Tri2468_m1.0"],
        )

    print("[ab-refine] Running B2: Homogeneous Single-Model (1->2->4)...", flush=True)
    b2_res = _run_b2_homogeneous_suite(ds_map, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)

    print("[ab-refine] Running B3: Multi-delta Sensitivity...", flush=True)
    b3_res = _run_b3_delta_suite(caches, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)

    print("[ab-refine] Running B4: Concurrent Queue Scheduling Ablation...", flush=True)
    b4_res = _run_b4_queue_ablation()

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_s": elapsed,
        "A1_protocols": a1_res,
        "A2_joint": a2_res,
        "B1_ext": b1_ext,
        "B2_homogeneous": b2_res,
        "B3_delta": b3_res,
        "B4_queue_ablation": b4_res,
    }
    (OUT_DIR / "pact_ab_refinement_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "PACT_AB_REFINEMENT_REPORT.md").write_text(_render_markdown(report), encoding="utf-8")
    print(f"[ab-refine] COMPLETE in {elapsed}s -> {OUT_DIR / 'PACT_AB_REFINEMENT_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
