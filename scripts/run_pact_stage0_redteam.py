"""Stage 0 offline red-team stress-test suite for PACT (0 API / 0 GPU).

Evaluates current PACT-1Pass across all 7 benchmark datasets (plus Llama_frozen200
for cross-backbone verifier slicing) under four top-venue stress tests:
  - Test 0.1: Head-to-head vs RISC (EMNLP 2026) under group-isolated 50/50 LTT,
              Hard-201->Target LTT transfer, and Matched-Empirical-Risk Coverage.
  - Test 0.2: Within-Question Discrimination (WQD, CISC ACL 2025 Def 6.1) and
              Target-Local Cross-Generator Slicing + Per-Generator Platt control (EMNLP 2026).
  - Test 0.3: BlindDeepMath-100 failure autopsy, K2->K4 vs K4->K8 marginal ROI,
              Prefix-Feasible Oracle headroom, and 7-dataset Scaling Regime Phase Diagram.
  - Test 0.4: Full 5-seed Stop-Loss variance test, MECE cluster 95% CIs, Holm-Bonferroni
              multiplicity correction, and automated training-vs-eval DEDUP_AUDIT.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import gzip
import hashlib
import json
import math
import random
import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import spearmanr

from ricl_experiment.evaluation.trustworthy import (
    TrustworthyItem,
    calibrate_ltt_threshold,
    compute_selective_metrics,
)
from ricl_experiment.motivation_v5.ms1_censored import compute_auroc
from ricl_experiment.pact import (
    PactRoutingConfig,
    analyze_early_stop_mechanism,
    apply_platt_calibrator,
    compute_ece_and_brier,
    compute_false_consensus_early_stop_metrics,
    compute_risk_at_coverage,
    compute_tie_averaged_aurc,
    compute_tpcs_support,
    ensure_canonical_answers,
    evaluate_modelswitch,
    fit_platt_calibrator,
    format_finite_p_value,
    paired_cluster_bootstrap_selective,
    route_2x2_ablation,
    route_prefix_causal,
    serialize_calibrator,
    weighted_tie_averaged_aurc_batch,
)
from ricl_experiment.pact.evaluation import (
    _summarize_bootstrap_diff,
    _weighted_risk_at_cov_batch,
    compute_optimal_aurc,
)
from scripts.eval_wp14_blind import BLIND90_DIR, DM100_DIR, _load_bundle_dataset
from scripts.run_pact_phase3_suite import _has_valid_correct, _load_rf_artifacts, _prefix_traces_for_pact_tier
from scripts.run_pact_upgrade_suite import (
    GATE0A_DIR,
    PHASE4_DIR,
    STAGE2_DIR,
    TRACK2_DIR,
    _load_all_datasets,
    _load_jsonl,
    _run_esc_causal,
    _score_fn_from_map,
    _summarize_selective_draws,
)

OUT_DIR = REPO_ROOT / "results" / "pact_stage0_redteam"
LOCK_PATH = DM100_DIR / "preregistration_lock.json"
HARD310_PROBLEMS_PATH = Path(r"D:\project\RiCL_experiment\data\track3-hard310\problems.jsonl")
ALL_7_DATASETS: tuple[str, ...] = (
    "Hard-201",
    "BeyondAIME-100",
    "BlindDeepMath-100",
    "frozen200",
    "DS_GLM_frozen200",
    "GPQA-Diamond",
    "Blind2026-90",
)
SATURATED_DATASETS = {"Blind2026-90"}
RISK_ALPHAS_LTT: tuple[float, ...] = (0.02, 0.05, 0.08, 0.10, 0.15)
RISK_ALPHAS_TRANSFER: tuple[float, ...] = (0.05, 0.08, 0.10)
RISK_ALPHAS_EMP: tuple[float, ...] = (0.02, 0.05, 0.08, 0.10, 0.12)
RF_KEYS: tuple[str, ...] = ("RF_1.5B_last", "RF_7B_last", "RF_7B_mean")


# ---------------------------------------------------------------------------
# Generic helpers: bootstrap weights, fast LTT, Holm-Bonferroni, correlation
# ---------------------------------------------------------------------------


def _logit(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def _group_bootstrap_weights(ds: dict[str, Any], *, n_boot: int, seed: int) -> tuple[list[str], dict[str, int], np.ndarray]:
    """Sample group-level integer multiplicities (B, G) keyed by question_group_id."""
    gids_unique = sorted({str(ds["fam_a"][pid][0]["question_group_id"]) for pid in ds["pids"]})
    gid_to_idx = {g: i for i, g in enumerate(gids_unique)}
    n_groups = len(gids_unique)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_groups, size=(n_boot, n_groups))
    w_counts = np.zeros((n_boot, n_groups), dtype=np.int64)
    for bi in range(n_boot):
        w_counts[bi] = np.bincount(idx_mat[bi], minlength=n_groups)
    return gids_unique, gid_to_idx, w_counts


def _group_bootstrap_weights_from_gids(gids: list[str], *, n_boot: int, seed: int) -> tuple[list[str], dict[str, int], np.ndarray]:
    """Sample group-level multiplicities for an explicit subset of question_group_ids."""
    gids_unique = sorted(set(gids))
    gid_to_idx = {g: i for i, g in enumerate(gids_unique)}
    n_groups = len(gids_unique)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_groups, size=(n_boot, n_groups))
    w_counts = np.zeros((n_boot, n_groups), dtype=np.int64)
    for bi in range(n_boot):
        w_counts[bi] = np.bincount(idx_mat[bi], minlength=n_groups)
    return gids_unique, gid_to_idx, w_counts


def _ci95_from_boot(arr: np.ndarray, *, digits: int = 4) -> tuple[list[float] | None, float]:
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return None, 0.0
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return [round(float(lo), digits), round(float(hi), digits)], round(float(len(finite) / len(arr)), 4)


@lru_cache(maxsize=65536)
def _clopper_pearson_upper_cached(errors: int, accepted: int, alpha_key: float) -> float:
    if accepted <= 0 or errors >= accepted:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha_key, errors + 1, accepted - errors))


def _calibrate_ltt_fast(
    confs: np.ndarray,
    has_ans: np.ndarray,
    corr: np.ndarray,
    target_risk: float,
    *,
    delta: float = 0.10,
    max_grid_points: int = 40,
) -> dict[str, Any]:
    """Vectorized exact replica of ``calibrate_ltt_threshold`` with cached Clopper-Pearson UCB."""
    valid_confs = confs[has_ans]
    candidates = sorted({round(float(c), 4) for c in valid_confs})
    if not candidates:
        return {"threshold": 1.0, "cal_coverage": 0.0, "cal_ucb": 1.0, "valid_grid_size": 0}
    if max_grid_points > 0 and len(candidates) > max_grid_points:
        qs = np.quantile(candidates, np.linspace(0.0, 1.0, max_grid_points))
        candidates = sorted({round(float(q), 4) for q in qs})
    alpha_per_test = round(max(1e-6, delta / len(candidates)), 12)
    total = max(1, len(confs))
    for thr in candidates:
        acc_mask = has_ans & (confs >= thr)
        accepted = int(np.sum(acc_mask))
        if accepted == 0:
            continue
        errors = int(np.sum(acc_mask & (~corr)))
        ucb = _clopper_pearson_upper_cached(errors, accepted, alpha_per_test)
        if ucb <= target_risk:
            return {
                "threshold": thr,
                "cal_coverage": round(accepted / total, 6),
                "cal_risk": round(errors / accepted, 6),
                "cal_ucb": round(ucb, 6),
                "valid_grid_size": len(candidates),
            }
    return {"threshold": 1.01, "cal_coverage": 0.0, "cal_risk": 0.0, "cal_ucb": 1.0, "valid_grid_size": len(candidates)}


def _holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down adjustment to a dictionary of p-values."""
    if not p_map:
        return {}
    ordered = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, pv) in enumerate(ordered):
        scaled = min(1.0, float(pv) * (m - idx))
        running_max = max(running_max, scaled)
        adj[key] = round(running_max, 5)
    return {k: adj[k] for k in p_map}


def _split_group_ids_50_50(gids: list[str]) -> tuple[list[str], list[str]]:
    """Replicate group-isolated SHA-256 50/50 split from ``trustworthy.py``."""
    ordered = sorted(set(gids), key=lambda g: hashlib.sha256(g.encode("utf-8")).hexdigest())
    mid = max(1, min(len(ordered) - 1, len(ordered) // 2))
    return ordered[:mid], ordered[mid:]


# ---------------------------------------------------------------------------
# Step 1: Unified 7+1 Dataset Loading & Normalization
# ---------------------------------------------------------------------------


def _load_all_redteam_datasets() -> dict[str, dict[str, Any]]:
    """Load all 7 evaluation datasets (plus Llama_frozen200) and attach normalized score maps."""
    datasets = _load_all_datasets()
    datasets["BlindDeepMath-100"] = _load_bundle_dataset(DM100_DIR / "blind_dm100_meta.jsonl", DM100_DIR / "scores", "dm100")
    datasets["Blind2026-90"] = _load_bundle_dataset(BLIND90_DIR / "blind2026_90_meta.jsonl", BLIND90_DIR / "scores", "blind2026_90")

    for ds_name in ("BlindDeepMath-100", "Blind2026-90"):
        datasets[ds_name]["fam_a_label"] = "DS"
        datasets[ds_name]["fam_b_label"] = "Q38"

    rf_art = _load_rf_artifacts()
    for ds_name in ("Hard-201", "BeyondAIME-100", "frozen200"):
        src_key = "Hard-201" if ds_name == "BeyondAIME-100" else ds_name
        if src_key in rf_art["datasets"]:
            for rf_k, rf_map in rf_art["datasets"][src_key]["wmaps"].items():
                datasets[ds_name]["wmaps"][rf_k] = rf_map

    for ds_name, ds in datasets.items():
        wmaps = ds["wmaps"]
        if "Dual" not in wmaps and "Dual_zs_adapt" in wmaps:
            wmaps["Dual"] = wmaps["Dual_zs_adapt"]
        if "Dual_zs_adapt" not in wmaps and "Dual" in wmaps:
            wmaps["Dual_zs_adapt"] = wmaps["Dual"]

    return datasets


# ---------------------------------------------------------------------------
# Shared RISC scoring helper
# ---------------------------------------------------------------------------


def _eval_risc_fixed_k(
    traces: list[dict[str, Any]],
    sfn: Callable[[dict[str, Any]], float],
    *,
    variant: str,
) -> tuple[bool, bool, float, int]:
    """Evaluate fixed-K RISC variants using majority ratio + verifier signal.

    Variants:
      - ``risc_add``: unweighted valid majority selection; score = 0.5 * maj_ratio + 0.5 * mean_v(winner)
      - ``risc_ver_add``: verifier-weighted answer selection; score = 0.5 * maj_ratio + 0.5 * mean_v(winner)
      - ``risc_tpcs``: verifier-weighted selection & TPCS multiplicative score (maj_ratio * mean_v(winner))
    """
    k_total = len(traces)
    tot_tok = sum(int(t["total_tokens"]) for t in traces)
    if variant == "risc_tpcs":
        ws = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in traces]
        res, conf = compute_tpcs_support(traces, ws, variant="full_tpcs")
        return res["majority_answer"] is not None, bool(res["majority_correct"]), float(conf), tot_tok

    canons = ensure_canonical_answers(traces)
    valid_idx = [
        i for i, (t, c) in enumerate(zip(traces, canons)) if (not t.get("is_length_truncated")) and (c is not None) and (not t.get("skip_prm"))
    ]
    if not valid_idx:
        return False, False, 0.0, tot_tok

    if variant == "risc_add":
        counts = collections.Counter(str(canons[i]) for i in valid_idx)
        winner, win_cnt = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        win_indices = [i for i in valid_idx if str(canons[i]) == winner]
        win_corr = any(bool(traces[i].get("correct")) for i in win_indices)
        maj_ratio = win_cnt / max(1, k_total)
        mean_v = sum(max(0.0, min(1.0, float(sfn(traces[i])))) for i in win_indices) / max(1, len(win_indices))
        score = 0.5 * maj_ratio + 0.5 * mean_v
        return True, bool(win_corr), float(score), tot_tok

    if variant == "risc_ver_add":
        ws = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in traces]
        res, _ = compute_tpcs_support(traces, ws, variant="full_tpcs")
        winner = res["majority_answer"]
        if winner is None:
            return False, False, 0.0, tot_tok
        win_indices = [i for i in valid_idx if str(canons[i]) == winner]
        maj_ratio = len(win_indices) / max(1, k_total)
        mean_v = sum(max(0.0, min(1.0, float(sfn(traces[i])))) for i in win_indices) / max(1, len(win_indices))
        score = 0.5 * maj_ratio + 0.5 * mean_v
        return True, bool(res["majority_correct"]), float(score), tot_tok

    raise ValueError(f"Unsupported RISC variant: {variant!r}")


# ---------------------------------------------------------------------------
# Test 0.1: Head-to-Head vs RISC (EMNLP 2026)
# ---------------------------------------------------------------------------


def _collect_test01_items(
    ds: dict[str, Any],
    *,
    n_perms: int,
    seed: int,
) -> dict[str, list[TrustworthyItem]]:
    """Collect per-draw TrustworthyItem lists for PACT and RISC baselines on identical permutations."""
    pids = ds["pids"]
    fam_a, fam_b = ds["fam_a"], ds["fam_b"]
    sfn_adapt = _score_fn_from_map(ds["wmaps"]["p_adapt"])
    sfn_zs = _score_fn_from_map(ds["wmaps"]["p_zs"])

    strategies = [
        "PACT_1Pass_t0.5",
        "PACT_1Pass_t0.3",
        "PACT_1Pass_t0.7",
        "B_NoGate_VerVote",
        "RISC_Add_FixedK2",
        "RISC_Add_FixedK4",
        "RISC_Add_FixedK8",
        "RISC_VerAdd_FixedK4",
        "RISC_TPCS_FixedK2",
        "RISC_TPCS_FixedK4",
        "RISC_TPCS_FixedK8",
        "RISC_p_zs_Add_FixedK4",
    ]
    out: dict[str, list[TrustworthyItem]] = {s: [] for s in strategies}
    cfg_05 = PactRoutingConfig(tier1_tau=0.50, tier2_tau=0.50)
    cfg_03 = PactRoutingConfig(tier1_tau=0.30, tier2_tau=0.30)
    cfg_07 = PactRoutingConfig(tier1_tau=0.70, tier2_tau=0.70)

    rng = random.Random(seed)
    for _ in range(n_perms):
        for pid in pids:
            a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            gid = str(a_k4[0]["question_group_id"])

            for nm, cfg in (("PACT_1Pass_t0.5", cfg_05), ("PACT_1Pass_t0.3", cfg_03), ("PACT_1Pass_t0.7", cfg_07)):
                rp = route_prefix_causal(a_k4, b_k4, sfn_adapt, cfg)
                out[nm].append(TrustworthyItem(pid, gid, nm, rp.has_answer, rp.correct, rp.confidence, rp.total_tokens))

            rb = route_2x2_ablation(a_k4, b_k4, sfn_adapt, use_verifier_gate=False, use_verifier_vote=True, support_variant="full_tpcs")
            out["B_NoGate_VerVote"].append(
                TrustworthyItem(pid, gid, "B_NoGate_VerVote", rb.has_answer, rb.correct, rb.confidence, rb.total_tokens)
            )

            k_pools = {2: a_k4[:1] + b_k4[:1], 4: a_k4[:2] + b_k4[:2], 8: a_k4 + b_k4}
            for k_sz, pool in k_pools.items():
                ha, co, cf, tk = _eval_risc_fixed_k(pool, sfn_adapt, variant="risc_add")
                out[f"RISC_Add_FixedK{k_sz}"].append(TrustworthyItem(pid, gid, f"RISC_Add_FixedK{k_sz}", ha, co, cf, tk))
                ht, ct, ft, tt = _eval_risc_fixed_k(pool, sfn_adapt, variant="risc_tpcs")
                out[f"RISC_TPCS_FixedK{k_sz}"].append(TrustworthyItem(pid, gid, f"RISC_TPCS_FixedK{k_sz}", ht, ct, ft, tt))

            hv, cv, fv, tv = _eval_risc_fixed_k(k_pools[4], sfn_adapt, variant="risc_ver_add")
            out["RISC_VerAdd_FixedK4"].append(TrustworthyItem(pid, gid, "RISC_VerAdd_FixedK4", hv, cv, fv, tv))

            hz, cz, fz, tz = _eval_risc_fixed_k(k_pools[4], sfn_zs, variant="risc_add")
            out["RISC_p_zs_Add_FixedK4"].append(TrustworthyItem(pid, gid, "RISC_p_zs_Add_FixedK4", hz, cz, fz, tz))

    return out


def _max_cov_at_emp_risk_single(
    has_ans: np.ndarray,
    confs: np.ndarray,
    errs: np.ndarray,
    alpha: float,
) -> tuple[float, float]:
    """Return (max_coverage, risk_at_max_cov) along the exact thresholded RC curve."""
    n = len(has_ans)
    if n == 0:
        return 0.0, 0.0
    valid_idx = np.flatnonzero(has_ans)
    if len(valid_idx) == 0:
        return 0.0, 0.0
    # Group by unique confidence descending
    blocks: dict[float, list[float]] = collections.defaultdict(list)
    for idx in valid_idx:
        blocks[float(confs[idx])].append(float(errs[idx]))
    cum_w = 0
    cum_e = 0.0
    best_cov = 0.0
    best_risk = 0.0
    for c_val in sorted(blocks.keys(), reverse=True):
        grp = blocks[c_val]
        cum_w += len(grp)
        cum_e += sum(grp)
        r = cum_e / cum_w
        if r <= alpha + 1e-12:
            best_cov = cum_w / n
            best_risk = r
    return best_cov, best_risk


def _max_cov_at_emp_risk_batch_multi(
    has_ans: np.ndarray,
    confs: np.ndarray,
    errs: np.ndarray,
    item_weights: np.ndarray,
    alphas: tuple[float, ...],
) -> dict[float, np.ndarray]:
    """Vectorized exact maximum thresholded coverage achieving empirical selective risk <= alpha for multiple alphas."""
    n_boot, n_items = item_weights.shape
    if n_items == 0:
        return {a: np.zeros(n_boot, dtype=np.float64) for a in alphas}
    total_W = np.sum(item_weights, axis=1)
    valid_idx = np.flatnonzero(has_ans)
    if len(valid_idx) == 0:
        return {a: np.zeros(n_boot, dtype=np.float64) for a in alphas}

    order = valid_idx[np.argsort(-confs[valid_idx], kind="mergesort")]
    c_ord = confs[order]
    e_ord = errs[order]
    w_ord = item_weights[:, order]
    ew_ord = w_ord.astype(np.float64) * e_ord

    if len(order) == 1:
        W, E = w_ord, ew_ord
    else:
        is_new = np.empty(len(order), dtype=bool)
        is_new[0] = True
        is_new[1:] = c_ord[1:] != c_ord[:-1]
        starts = np.flatnonzero(is_new)
        if len(starts) == len(order):
            W, E = w_ord, ew_ord
        else:
            W = np.add.reduceat(w_ord, starts, axis=1)
            E = np.add.reduceat(ew_ord, starts, axis=1)

    cum_W = np.cumsum(W, axis=1)
    cum_E = np.cumsum(E, axis=1)
    risks = np.where(cum_W > 0, cum_E / np.maximum(1, cum_W), 1.0)
    covs = cum_W / np.maximum(1, total_W[:, None])
    has_pos = cum_W > 0
    return {a: np.max(np.where(has_pos & (risks <= a + 1e-12), covs, 0.0), axis=1) for a in alphas}


def _make_shared_bootstrap_context(
    items_ref: list[TrustworthyItem],
    *,
    n_problems: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Build shared group-bootstrap weight matrix and harmonic table for a dataset."""
    gids_unique = sorted({it.question_group_id for it in items_ref[:n_problems]})
    gid_to_col = {g: idx for idx, g in enumerate(gids_unique)}
    n_groups = len(gids_unique)
    prob_cols = np.asarray([gid_to_col[it.question_group_id] for it in items_ref[:n_problems]], dtype=np.int64)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_groups, size=(n_boot, n_groups))
    w_counts = np.zeros((n_boot, n_groups), dtype=np.int32)
    for bi in range(n_boot):
        w_counts[bi] = np.bincount(idx_mat[bi], minlength=n_groups)
    item_weights = w_counts[:, prob_cols]
    total_W = np.sum(item_weights, axis=1, dtype=np.int64)
    max_total = int(np.max(total_W))
    inv_k = np.zeros(max_total + 1, dtype=np.float64)
    inv_k[1:] = 1.0 / np.arange(1, max_total + 1, dtype=np.float64)
    H_tab = np.cumsum(inv_k)
    return {
        "n_groups": n_groups,
        "n_boot": n_boot,
        "item_weights": item_weights,
        "total_W": total_W,
        "H_tab": H_tab,
    }


def _precompute_bootstrap_curves(
    items: list[TrustworthyItem],
    ctx: dict[str, Any],
    *,
    n_problems: int,
    n_draws: int,
) -> dict[str, Any]:
    """Precompute exact draw-mean observed metrics and bootstrap arrays in a single sort pass per draw."""
    item_weights = ctx["item_weights"]
    total_W = ctx["total_W"]
    total_W_f = np.maximum(1.0, total_W.astype(np.float64))
    H_tab = ctx["H_tab"]
    n_boot = int(ctx["n_boot"])
    k_target = np.maximum(1, np.rint(0.80 * total_W).astype(np.int64))
    rows_idx = np.arange(n_boot)

    corr = np.asarray([1.0 if (x.has_answer and x.correct) else 0.0 for x in items], dtype=np.float64).reshape(n_draws, n_problems)
    err = 1.0 - corr
    has = np.asarray([x.has_answer for x in items], dtype=bool).reshape(n_draws, n_problems)
    conf = np.asarray([float(x.confidence) for x in items], dtype=np.float64).reshape(n_draws, n_problems)
    tok = np.asarray([float(x.total_tokens) for x in items], dtype=np.float64).reshape(n_draws, n_problems)

    w_f = item_weights.astype(np.float64)
    acc_boots = (w_f @ np.mean(corr, axis=0)) / total_W_f
    tok_boots = (w_f @ np.mean(tok, axis=0)) / total_W_f

    aurc_boots = np.zeros(n_boot, dtype=np.float64)
    eaurc_boots = np.zeros(n_boot, dtype=np.float64)
    r80_boots = np.zeros(n_boot, dtype=np.float64)
    obs_aurc = 0.0
    obs_eaurc = 0.0
    obs_r80 = 0.0

    for d_i in range(n_draws):
        sl = items[d_i * n_problems : (d_i + 1) * n_problems]
        au_d = compute_tie_averaged_aurc(sl)
        opt_d = compute_optimal_aurc(sl)
        obs_aurc += au_d
        obs_eaurc += max(0.0, float(au_d - opt_d))
        obs_r80 += compute_risk_at_coverage(sl, coverages=(0.80,))["0.80"]

        h_d = has[d_i]
        c_d = conf[d_i]
        e_d = err[d_i]
        order = np.asarray(
            sorted(range(n_problems), key=lambda idx: (bool(h_d[idx]), float(c_d[idx])), reverse=True),
            dtype=np.int64,
        )
        h_ord = h_d[order]
        c_ord = c_d[order]
        e_ord = e_d[order]
        w_ord = item_weights[:, order]
        ew_ord = w_ord.astype(np.float64) * e_ord

        if n_problems == 1:
            W, E = w_ord, ew_ord
        else:
            is_new = np.empty(n_problems, dtype=bool)
            is_new[0] = True
            is_new[1:] = (h_ord[1:] != h_ord[:-1]) | (c_ord[1:] != c_ord[:-1])
            starts = np.flatnonzero(is_new)
            if len(starts) == n_problems:
                W, E = w_ord, ew_ord
            else:
                W = np.add.reduceat(w_ord, starts, axis=1)
                E = np.add.reduceat(ew_ord, starts, axis=1)

        cum_W = np.cumsum(W, axis=1)
        P = cum_W - W
        cum_E = np.cumsum(E, axis=1)
        E_prev = cum_E - E

        # Exact tie-averaged AURC batch
        e_bar = np.where(W > 0, E / np.maximum(W, 1), 0.0)
        delta_H = H_tab[P + W] - H_tab[P]
        block_contrib = E + (E_prev - P.astype(np.float64) * e_bar) * delta_H
        aurc_d = np.where(total_W > 0, np.sum(block_contrib, axis=1) / total_W_f, 0.0)

        # Exact optimal AURC batch
        n_c = np.rint(w_f @ corr[d_i]).astype(np.int64)
        n_e = total_W - n_c
        opt_d_b = (n_e.astype(np.float64) - n_c.astype(np.float64) * (H_tab[total_W] - H_tab[n_c])) / total_W_f

        # Exact Risk@80% batch
        idx80 = np.argmax(cum_W >= k_target[:, None], axis=1)
        prev_w = np.where(idx80 > 0, cum_W[rows_idx, np.maximum(0, idx80 - 1)], 0)
        prev_e = np.where(idx80 > 0, cum_E[rows_idx, np.maximum(0, idx80 - 1)], 0.0)
        blk_w = W[rows_idx, idx80]
        blk_e = E[rows_idx, idx80]
        frac_in_blk = np.where(blk_w > 0, (k_target - prev_w) / np.maximum(1, blk_w), 0.0)
        r80_d = (prev_e + frac_in_blk * blk_e) / k_target.astype(np.float64)

        aurc_boots += aurc_d
        eaurc_boots += aurc_d - opt_d_b
        r80_boots += r80_d

    inv_d = 1.0 / float(n_draws)
    return {
        "n_groups": ctx["n_groups"],
        "obs_acc": float(np.mean(corr)),
        "obs_tok": float(np.mean(tok)),
        "obs_aurc": obs_aurc * inv_d,
        "obs_eaurc": obs_eaurc * inv_d,
        "obs_r80": obs_r80 * inv_d,
        "acc_boots": acc_boots,
        "tok_boots": tok_boots,
        "aurc_boots": aurc_boots * inv_d,
        "eaurc_boots": eaurc_boots * inv_d,
        "r80_boots": r80_boots * inv_d,
    }


def _paired_diff_from_curves(curve_a: dict[str, Any], curve_b: dict[str, Any], n_boot: int) -> dict[str, Any]:
    """Summarize exact paired difference (B - A) from precomputed bootstrap curve objects."""
    return {
        "n_groups": curve_a["n_groups"],
        "acc": _summarize_bootstrap_diff(curve_b["obs_acc"] - curve_a["obs_acc"], curve_b["acc_boots"] - curve_a["acc_boots"], n_boot),
        "aurc": _summarize_bootstrap_diff(curve_b["obs_aurc"] - curve_a["obs_aurc"], curve_b["aurc_boots"] - curve_a["aurc_boots"], n_boot),
        "tokens": _summarize_bootstrap_diff(curve_b["obs_tok"] - curve_a["obs_tok"], curve_b["tok_boots"] - curve_a["tok_boots"], n_boot),
        "eaurc": _summarize_bootstrap_diff(curve_b["obs_eaurc"] - curve_a["obs_eaurc"], curve_b["eaurc_boots"] - curve_a["eaurc_boots"], n_boot),
        "risk_at_80": _summarize_bootstrap_diff(curve_b["obs_r80"] - curve_a["obs_r80"], curve_b["r80_boots"] - curve_a["r80_boots"], n_boot),
    }


def _run_test01_risc_head_to_head(
    datasets: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Test 0.1: LTT 50/50 certified risk control, Hard-201->Target transfer, and Matched-Empirical-Risk Coverage."""
    items_by_ds: dict[str, dict[str, list[TrustworthyItem]]] = {}
    for ds_name in ALL_7_DATASETS:
        items_by_ds[ds_name] = _collect_test01_items(datasets[ds_name], n_perms=n_perms, seed=seed)

    # Sanity-check fast LTT against reference calibrate_ltt_threshold on one real slice
    sample_its = items_by_ds["Hard-201"]["PACT_1Pass_t0.5"][: len(datasets["Hard-201"]["pids"])]
    ref_cal = calibrate_ltt_threshold(sample_its, 0.08, delta=0.10, max_grid_points=40)
    fast_cal = _calibrate_ltt_fast(
        np.asarray([x.confidence for x in sample_its], dtype=np.float64),
        np.asarray([x.has_answer for x in sample_its], dtype=bool),
        np.asarray([x.correct for x in sample_its], dtype=bool),
        0.08,
        delta=0.10,
        max_grid_points=40,
    )
    if abs(float(ref_cal["threshold"]) - float(fast_cal["threshold"])) > 1e-9:
        raise AssertionError(f"Fast LTT mismatch: ref={ref_cal} vs fast={fast_cal}")

    in_dist_ltt: dict[str, Any] = {}
    matched_emp_cov: dict[str, Any] = {}
    h201_cal_thresholds: dict[str, dict[float, list[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))

    strat_names = list(items_by_ds["Hard-201"].keys())
    pair_specs = (
        ("PACT_1Pass_t0.5_vs_RISC_Add_FixedK4", "RISC_Add_FixedK4", "PACT_1Pass_t0.5"),
        ("PACT_1Pass_t0.5_vs_RISC_TPCS_FixedK4", "RISC_TPCS_FixedK4", "PACT_1Pass_t0.5"),
        ("PACT_1Pass_t0.3_vs_RISC_Add_FixedK4", "RISC_Add_FixedK4", "PACT_1Pass_t0.3"),
    )

    for ds_name in ALL_7_DATASETS:
        ds = datasets[ds_name]
        n_prob = len(ds["pids"])
        ds_items = items_by_ds[ds_name]
        all_gids = [str(ds["fam_a"][p][0]["question_group_id"]) for p in ds["pids"]]
        cal_gids_list, eval_gids_list = _split_group_ids_50_50(all_gids)
        cal_gid_set = set(cal_gids_list)

        cal_pos = [i for i, g in enumerate(all_gids) if g in cal_gid_set]
        eval_pos = [i for i, g in enumerate(all_gids) if g not in cal_gid_set]

        # Eval-half cluster bootstrap weights
        eval_gids_unique, eval_gid_to_col, w_eval_groups = _group_bootstrap_weights_from_gids(
            [all_gids[i] for i in eval_pos], n_boot=n_boot, seed=seed
        )
        eval_prob_cols = np.asarray([eval_gid_to_col[all_gids[i]] for i in eval_pos], dtype=np.int64)
        eval_item_weights = w_eval_groups[:, eval_prob_cols]

        # Full-dataset cluster bootstrap weights
        _, full_gid_to_col, w_full_groups = _group_bootstrap_weights(ds, n_boot=n_boot, seed=seed)
        full_prob_cols = np.asarray([full_gid_to_col[g] for g in all_gids], dtype=np.int64)
        full_item_weights = w_full_groups[:, full_prob_cols]

        # Pre-extract numpy arrays per strategy across draws
        arrays: dict[str, dict[str, np.ndarray]] = {}
        for sn in strat_names:
            its = ds_items[sn]
            arrays[sn] = {
                "has": np.asarray([x.has_answer for x in its], dtype=bool).reshape(n_perms, n_prob),
                "corr": np.asarray([x.has_answer and x.correct for x in its], dtype=bool).reshape(n_perms, n_prob),
                "conf": np.asarray([float(x.confidence) for x in its], dtype=np.float64).reshape(n_perms, n_prob),
                "tok": np.asarray([float(x.total_tokens) for x in its], dtype=np.float64).reshape(n_perms, n_prob),
            }

        # (a) In-Distribution 50/50 Group-Isolated LTT
        ds_ltt: dict[str, Any] = {
            "n_problems": n_prob,
            "n_cal_groups": len(cal_gids_list),
            "n_eval_groups": len(eval_gids_unique),
            "by_alpha": {},
        }
        eval_tot_w = np.sum(eval_item_weights, axis=1).astype(np.float64)

        for alpha in RISK_ALPHAS_LTT:
            a_key = f"{alpha:.2f}"
            strat_rows: dict[str, Any] = {}
            eval_acc_boots_by_s: dict[str, np.ndarray] = {}
            eval_cov_obs_by_s: dict[str, float] = {}
            eval_tok_boots_by_s: dict[str, np.ndarray] = {}
            eval_tok_obs_by_s: dict[str, float] = {}

            for sn in strat_names:
                arr = arrays[sn]
                covs: list[float] = []
                risks: list[float] = []
                ctrl_flags: list[bool] = []
                thrs: list[float] = []
                toks: list[float] = []
                boot_cov_sum = np.zeros(n_boot, dtype=np.float64)
                boot_tok_sum = np.zeros(n_boot, dtype=np.float64)

                for d_i in range(n_perms):
                    cal_res = _calibrate_ltt_fast(
                        arr["conf"][d_i, cal_pos],
                        arr["has"][d_i, cal_pos],
                        arr["corr"][d_i, cal_pos],
                        alpha,
                        delta=0.10,
                        max_grid_points=40,
                    )
                    thr = float(cal_res["threshold"])
                    thrs.append(thr)
                    if ds_name == "Hard-201" and alpha in RISK_ALPHAS_TRANSFER:
                        # For cross-distribution transfer, also compute full-Hard-201 LTT threshold
                        full_cal = _calibrate_ltt_fast(
                            arr["conf"][d_i],
                            arr["has"][d_i],
                            arr["corr"][d_i],
                            alpha,
                            delta=0.10,
                            max_grid_points=40,
                        )
                        h201_cal_thresholds[sn][alpha].append(float(full_cal["threshold"]))

                    ev_has = arr["has"][d_i, eval_pos]
                    ev_corr = arr["corr"][d_i, eval_pos]
                    ev_conf = arr["conf"][d_i, eval_pos]
                    ev_tok = arr["tok"][d_i, eval_pos]
                    acc_vec = (ev_has & (ev_conf >= thr)).astype(np.float64)
                    err_vec = (acc_vec * (1.0 - ev_corr.astype(np.float64)))
                    n_acc = float(np.sum(acc_vec))
                    n_err = float(np.sum(err_vec))
                    cov_d = n_acc / max(1, len(eval_pos))
                    risk_d = (n_err / n_acc) if n_acc > 0 else 0.0
                    covs.append(cov_d)
                    risks.append(risk_d)
                    ctrl_flags.append(risk_d <= alpha + 1e-12)
                    toks.append(float(np.mean(ev_tok)))

                    boot_cov_sum += (eval_item_weights @ acc_vec) / np.maximum(1.0, eval_tot_w)
                    boot_tok_sum += (eval_item_weights @ ev_tok) / np.maximum(1.0, eval_tot_w)

                obs_cov = float(np.mean(covs))
                obs_tok = float(np.mean(toks))
                eval_acc_boots_by_s[sn] = boot_cov_sum / float(n_perms)
                eval_cov_obs_by_s[sn] = obs_cov
                eval_tok_boots_by_s[sn] = boot_tok_sum / float(n_perms)
                eval_tok_obs_by_s[sn] = obs_tok

                strat_rows[sn] = {
                    "mean_threshold": round(float(np.mean(thrs)), 4),
                    "mean_coverage": round(obs_cov, 4),
                    "mean_emp_risk": round(float(np.mean(risks)), 5),
                    "risk_control_rate": round(float(np.mean(ctrl_flags)), 4),
                    "avg_tok": round(obs_tok, 1),
                }

            paired_cov: dict[str, Any] = {}
            for pname, ref_s, foc_s in pair_specs:
                cov_diff = eval_acc_boots_by_s[foc_s] - eval_acc_boots_by_s[ref_s]
                tok_diff = eval_tok_boots_by_s[foc_s] - eval_tok_boots_by_s[ref_s]
                paired_cov[pname] = {
                    "delta_coverage": _summarize_bootstrap_diff(eval_cov_obs_by_s[foc_s] - eval_cov_obs_by_s[ref_s], cov_diff, n_boot),
                    "delta_tokens": _summarize_bootstrap_diff(eval_tok_obs_by_s[foc_s] - eval_tok_obs_by_s[ref_s], tok_diff, n_boot),
                }
            ds_ltt["by_alpha"][a_key] = {"strategies": strat_rows, "paired": paired_cov}

        in_dist_ltt[ds_name] = ds_ltt

        # (c) Matched-Empirical-Risk Coverage (single sort across all alphas, bootstrap on paired strategies)
        ds_emp: dict[str, Any] = {"n_problems": n_prob, "by_alpha": {}}
        full_tot_w = np.sum(full_item_weights, axis=1).astype(np.float64)
        paired_emp_strats = {s for _, ref_s, foc_s in pair_specs for s in (ref_s, foc_s)}
        emp_obs_cov: dict[str, dict[float, list[float]]] = {sn: {a: [] for a in RISK_ALPHAS_EMP} for sn in strat_names}
        emp_obs_risk: dict[str, dict[float, list[float]]] = {sn: {a: [] for a in RISK_ALPHAS_EMP} for sn in strat_names}
        emp_obs_tok: dict[str, list[float]] = {sn: [] for sn in strat_names}
        emp_boot_cov: dict[str, dict[float, np.ndarray]] = {
            sn: {a: np.zeros(n_boot, dtype=np.float64) for a in RISK_ALPHAS_EMP} for sn in paired_emp_strats
        }
        emp_boot_tok: dict[str, np.ndarray] = {sn: np.zeros(n_boot, dtype=np.float64) for sn in paired_emp_strats}

        for sn in strat_names:
            arr = arrays[sn]
            need_boot = sn in paired_emp_strats
            for d_i in range(n_perms):
                errs_d = 1.0 - arr["corr"][d_i].astype(np.float64)
                emp_obs_tok[sn].append(float(np.mean(arr["tok"][d_i])))
                for alpha in RISK_ALPHAS_EMP:
                    mc, mr = _max_cov_at_emp_risk_single(arr["has"][d_i], arr["conf"][d_i], errs_d, alpha)
                    emp_obs_cov[sn][alpha].append(mc)
                    emp_obs_risk[sn][alpha].append(mr)
                if need_boot:
                    emp_boot_tok[sn] += (full_item_weights @ arr["tok"][d_i]) / np.maximum(1.0, full_tot_w)
                    mc_b_map = _max_cov_at_emp_risk_batch_multi(
                        arr["has"][d_i], arr["conf"][d_i], errs_d, full_item_weights, RISK_ALPHAS_EMP
                    )
                    for alpha, mc_b in mc_b_map.items():
                        emp_boot_cov[sn][alpha] += mc_b

        for alpha in RISK_ALPHAS_EMP:
            a_key = f"{alpha:.2f}"
            emp_rows: dict[str, Any] = {}
            for sn in strat_names:
                emp_rows[sn] = {
                    "max_coverage_at_risk": round(float(np.mean(emp_obs_cov[sn][alpha])), 4),
                    "mean_emp_risk": round(float(np.mean(emp_obs_risk[sn][alpha])), 5),
                    "avg_tok": round(float(np.mean(emp_obs_tok[sn])), 1),
                }
            paired_emp: dict[str, Any] = {}
            for pname, ref_s, foc_s in pair_specs:
                paired_emp[pname] = {
                    "delta_coverage": _summarize_bootstrap_diff(
                        float(np.mean(emp_obs_cov[foc_s][alpha]) - np.mean(emp_obs_cov[ref_s][alpha])),
                        (emp_boot_cov[foc_s][alpha] - emp_boot_cov[ref_s][alpha]) / float(n_perms),
                        n_boot,
                    ),
                    "delta_tokens": _summarize_bootstrap_diff(
                        float(np.mean(emp_obs_tok[foc_s]) - np.mean(emp_obs_tok[ref_s])),
                        (emp_boot_tok[foc_s] - emp_boot_tok[ref_s]) / float(n_perms),
                        n_boot,
                    ),
                }
            ds_emp["by_alpha"][a_key] = {"strategies": emp_rows, "paired": paired_emp}
        matched_emp_cov[ds_name] = ds_emp

    # (b) Hard-201 -> Remaining 6 datasets Zero-Tuning LTT Transfer
    transfer_ltt: dict[str, Any] = {}
    for ds_name in ALL_7_DATASETS:
        if ds_name == "Hard-201":
            continue
        ds = datasets[ds_name]
        n_prob = len(ds["pids"])
        ds_items = items_by_ds[ds_name]
        ds_t: dict[str, Any] = {}
        for alpha in RISK_ALPHAS_TRANSFER:
            a_key = f"{alpha:.2f}"
            row_m: dict[str, Any] = {}
            for sn in ("PACT_1Pass_t0.5", "PACT_1Pass_t0.3", "B_NoGate_VerVote", "RISC_Add_FixedK4", "RISC_TPCS_FixedK4", "RISC_Add_FixedK8"):
                its = ds_items[sn]
                thrs = h201_cal_thresholds[sn][alpha]
                covs, risks, ctrls, toks = [], [], [], []
                for d_i in range(n_perms):
                    thr = thrs[d_i]
                    sl = its[d_i * n_prob : (d_i + 1) * n_prob]
                    acc = [1 for x in sl if x.has_answer and x.confidence >= thr]
                    err = [1 for x in sl if x.has_answer and x.confidence >= thr and not x.correct]
                    n_acc = len(acc)
                    cov_d = n_acc / n_prob
                    r_d = (len(err) / n_acc) if n_acc > 0 else 0.0
                    covs.append(cov_d)
                    risks.append(r_d)
                    ctrls.append(r_d <= alpha + 1e-12)
                    toks.append(float(np.mean([x.total_tokens for x in sl])))
                row_m[sn] = {
                    "mean_h201_thr": round(float(np.mean(thrs)), 4),
                    "mean_coverage": round(float(np.mean(covs)), 4),
                    "mean_emp_risk": round(float(np.mean(risks)), 5),
                    "risk_control_rate": round(float(np.mean(ctrls)), 4),
                    "avg_tok": round(float(np.mean(toks)), 1),
                }
            ds_t[a_key] = row_m
        transfer_ltt[ds_name] = ds_t

    # Also store overall selective summary (Acc, AURC, E-AURC, Risk@80%, AvgTok) on each dataset
    overall_selective: dict[str, Any] = {}
    for ds_name in ALL_7_DATASETS:
        n_prob = len(datasets[ds_name]["pids"])
        overall_selective[ds_name] = {
            sn: _summarize_selective_draws(items_by_ds[ds_name][sn], [1] * len(items_by_ds[ds_name][sn]), n_prob, n_perms)
            for sn in ("PACT_1Pass_t0.5", "PACT_1Pass_t0.3", "B_NoGate_VerVote", "RISC_Add_FixedK4", "RISC_TPCS_FixedK4", "RISC_Add_FixedK8", "RISC_TPCS_FixedK8")
        }

    return {
        "in_dist_ltt_50_50": in_dist_ltt,
        "matched_empirical_risk_coverage": matched_emp_cov,
        "hard201_to_target_ltt_transfer": transfer_ltt,
        "overall_selective_summary": overall_selective,
    }


# ---------------------------------------------------------------------------
# Test 0.2: CISC Within-Question Discrimination (WQD) & Target-Local Slicing
# ---------------------------------------------------------------------------


def _compute_wqd_and_global(
    records: list[dict[str, Any]],
    score_map: dict[str, float],
    *,
    w_groups: np.ndarray,
    gid_to_idx: dict[str, int],
) -> dict[str, Any]:
    """Compute exact CISC Def 6.1 micro-WQD, macro-WQD, Top-1 within-Q acc, and global trace AUROC."""
    valid = [
        r
        for r in records
        if (not r.get("is_length_truncated")) and (not r.get("skip_prm")) and str(r.get("trace_key")) in score_map
    ]
    if not valid:
        return {"n_valid": 0, "n_mixed": 0, "micro_wqd": None}

    by_pid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in valid:
        by_pid[str(r["problem_id"])].append(r)

    probs_all = [float(score_map[str(r["trace_key"])]) for r in valid]
    errs_all = [0 if r.get("correct") else 1 for r in valid]
    global_auroc = compute_auroc(probs_all, errs_all)

    n_g = len(gid_to_idx)
    num_strict_g = np.zeros(n_g, dtype=np.float64)
    num_half_g = np.zeros(n_g, dtype=np.float64)
    den_pairs_g = np.zeros(n_g, dtype=np.float64)
    macro_sum_g = np.zeros(n_g, dtype=np.float64)
    top1_sum_g = np.zeros(n_g, dtype=np.float64)
    n_mix_g = np.zeros(n_g, dtype=np.float64)

    n_mixed = 0
    for pid, trs in by_pid.items():
        pos_s = [float(score_map[str(t["trace_key"])]) for t in trs if t.get("correct")]
        neg_s = [float(score_map[str(t["trace_key"])]) for t in trs if not t.get("correct")]
        if not pos_s or not neg_s:
            continue
        n_mixed += 1
        gid = str(trs[0]["question_group_id"])
        gi = gid_to_idx[gid]
        strict_wins = 0.0
        half_wins = 0.0
        pairs = float(len(pos_s) * len(neg_s))
        for sp in pos_s:
            for sn in neg_s:
                if sp > sn:
                    strict_wins += 1.0
                    half_wins += 1.0
                elif sp == sn:
                    half_wins += 0.5
        max_sc = max(float(score_map[str(t["trace_key"])]) for t in trs)
        top_trs = [t for t in trs if float(score_map[str(t["trace_key"])]) == max_sc]
        top_acc = sum(1.0 for t in top_trs if t.get("correct")) / len(top_trs)

        num_strict_g[gi] += strict_wins
        num_half_g[gi] += half_wins
        den_pairs_g[gi] += pairs
        macro_sum_g[gi] += half_wins / pairs
        top1_sum_g[gi] += top_acc
        n_mix_g[gi] += 1.0

    tot_pairs = float(np.sum(den_pairs_g))
    micro_strict = float(np.sum(num_strict_g) / tot_pairs) if tot_pairs > 0 else None
    micro_half = float(np.sum(num_half_g) / tot_pairs) if tot_pairs > 0 else None
    macro_wqd = float(np.sum(macro_sum_g) / n_mixed) if n_mixed > 0 else None
    top1_w = float(np.sum(top1_sum_g) / n_mixed) if n_mixed > 0 else None

    with np.errstate(divide="ignore", invalid="ignore"):
        den_b = w_groups @ den_pairs_g
        micro_boot = np.where(den_b > 0, (w_groups @ num_half_g) / den_b, np.nan)
        mix_b = w_groups @ n_mix_g
        macro_boot = np.where(mix_b > 0, (w_groups @ macro_sum_g) / mix_b, np.nan)

    return {
        "n_valid": len(valid),
        "n_mixed": n_mixed,
        "n_pairs": int(tot_pairs),
        "global_trace_auroc": round(float(global_auroc), 4) if global_auroc is not None else None,
        "micro_wqd_strict": round(micro_strict, 4) if micro_strict is not None else None,
        "micro_wqd_tie_half": round(micro_half, 4) if micro_half is not None else None,
        "micro_wqd_ci95": _ci95_from_boot(micro_boot, digits=4)[0],
        "macro_wqd": round(macro_wqd, 4) if macro_wqd is not None else None,
        "macro_wqd_ci95": _ci95_from_boot(macro_boot, digits=4)[0],
        "within_q_top1_acc": round(top1_w, 4) if top1_w is not None else None,
        "_micro_boot_vec": micro_boot,
        "_num_half_g": num_half_g,
        "_den_pairs_g": den_pairs_g,
        "_macro_boot_vec": macro_boot,
    }


def _slice_family_stats(
    records: list[dict[str, Any]],
    score_map: dict[str, float],
    *,
    w_groups: np.ndarray,
    gid_to_idx: dict[str, int],
) -> dict[str, Any]:
    valid = [
        r
        for r in records
        if (not r.get("is_length_truncated")) and (not r.get("skip_prm")) and str(r.get("trace_key")) in score_map
    ]
    if not valid:
        return {"n_valid": 0}
    probs = [float(score_map[str(r["trace_key"])]) for r in valid]
    corr = [1 if r.get("correct") else 0 for r in valid]
    errs = [1 - c for c in corr]
    auroc = compute_auroc(probs, errs)
    cal = compute_ece_and_brier(probs, corr)
    logits = [_logit(p) for p in probs]
    wqd = _compute_wqd_and_global(valid, score_map, w_groups=w_groups, gid_to_idx=gid_to_idx)
    return {
        "n_valid": len(valid),
        "trace_acc": round(float(np.mean(corr)), 4),
        "trace_auroc": round(float(auroc), 4) if auroc is not None else None,
        "micro_wqd": wqd["micro_wqd_tie_half"],
        "ece": cal["ece"],
        "mean_prob": round(float(np.mean(probs)), 4),
        "mean_logit": round(float(np.mean(logits)), 4),
    }


def _run_test02_wqd_and_target_local(
    datasets: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Test 0.2: CISC WQD evaluation + Target-Local cross-generator slicing + Per-Generator Platt control."""
    wqd_datasets = list(ALL_7_DATASETS) + ["Llama_frozen200"]
    wqd_results: dict[str, Any] = {}
    slice_results: dict[str, Any] = {}

    for ds_name in wqd_datasets:
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        fa_lbl, fb_lbl = ds.get("fam_a_label", "A"), ds.get("fam_b_label", "B")
        records_a = [t for p in pids for t in fam_a[p][:4]]
        records_b = [t for p in pids for t in fam_b[p][:4]]
        records_all = records_a + records_b

        _, gid_to_idx, w_groups = _group_bootstrap_weights(ds, n_boot=n_boot, seed=seed)

        ver_keys = [vk for vk in ("p_zs", "p_adapt", "Dual", "RF_1.5B_last", "RF_7B_last", "RF_7B_mean") if vk in ds["wmaps"]]
        ds_wqd: dict[str, Any] = {}
        raw_wqd_objs: dict[str, dict[str, Any]] = {}
        for vk in ver_keys:
            res = _compute_wqd_and_global(records_all, ds["wmaps"][vk], w_groups=w_groups, gid_to_idx=gid_to_idx)
            raw_wqd_objs[vk] = res
            ds_wqd[vk] = {k: v for k, v in res.items() if not k.startswith("_")}

        paired_wqd: dict[str, Any] = {}
        adapt_obj = raw_wqd_objs["p_adapt"]
        for ref_k in ("p_zs", "RF_7B_mean", "RF_1.5B_last"):
            if ref_k not in raw_wqd_objs:
                continue
            ref_obj = raw_wqd_objs[ref_k]
            if adapt_obj["micro_wqd_tie_half"] is None or ref_obj["micro_wqd_tie_half"] is None:
                continue
            obs_d = float(adapt_obj["micro_wqd_tie_half"] - ref_obj["micro_wqd_tie_half"])
            diff_boot = adapt_obj["_micro_boot_vec"] - ref_obj["_micro_boot_vec"]
            finite = diff_boot[np.isfinite(diff_boot)]
            if len(finite) > 0:
                n_le = int(np.sum(finite <= 0.0))
                n_ge = int(np.sum(finite >= 0.0))
                pv, pdisp = format_finite_p_value(n_le, n_ge, len(finite))
                paired_wqd[f"p_adapt_minus_{ref_k}"] = {
                    "diff": round(obs_d, 4),
                    "ci95": [round(float(np.percentile(finite, 2.5)), 4), round(float(np.percentile(finite, 97.5)), 4)],
                    "p_value": pv,
                    "p_value_display": pdisp,
                }

        wqd_results[ds_name] = {
            "n_problems": len(pids),
            "verifiers": ds_wqd,
            "paired_delta_micro_wqd": paired_wqd,
        }

        # Target-Local per-generator slicing
        fa_adapt = _slice_family_stats(records_a, ds["wmaps"]["p_adapt"], w_groups=w_groups, gid_to_idx=gid_to_idx)
        fb_adapt = _slice_family_stats(records_b, ds["wmaps"]["p_adapt"], w_groups=w_groups, gid_to_idx=gid_to_idx)
        fa_zs = _slice_family_stats(records_a, ds["wmaps"]["p_zs"], w_groups=w_groups, gid_to_idx=gid_to_idx)
        fb_zs = _slice_family_stats(records_b, ds["wmaps"]["p_zs"], w_groups=w_groups, gid_to_idx=gid_to_idx)

        d_logit = (
            round(float(fb_adapt["mean_logit"] - fa_adapt["mean_logit"]), 4)
            if fa_adapt["n_valid"] > 0 and fb_adapt["n_valid"] > 0
            else None
        )
        d_auroc = (
            round(float(fb_adapt["trace_auroc"] - fa_adapt["trace_auroc"]), 4)
            if (fa_adapt.get("trace_auroc") is not None and fb_adapt.get("trace_auroc") is not None)
            else None
        )
        slice_entry: dict[str, Any] = {
            "fam_a_label": fa_lbl,
            "fam_b_label": fb_lbl,
            "p_adapt_fam_a": fa_adapt,
            "p_adapt_fam_b": fb_adapt,
            "p_zs_fam_a": fa_zs,
            "p_zs_fam_b": fb_zs,
            "delta_mean_logit_b_minus_a": d_logit,
            "delta_trace_auroc_b_minus_a": d_auroc,
        }
        if "RF_7B_mean" in ds["wmaps"]:
            slice_entry["RF_7B_mean_fam_a"] = _slice_family_stats(records_a, ds["wmaps"]["RF_7B_mean"], w_groups=w_groups, gid_to_idx=gid_to_idx)
            slice_entry["RF_7B_mean_fam_b"] = _slice_family_stats(records_b, ds["wmaps"]["RF_7B_mean"], w_groups=w_groups, gid_to_idx=gid_to_idx)
        slice_results[ds_name] = slice_entry

    # Per-Generator Platt Calibration control (strictly fitted on Hard-201 OOF / non-BeyondAIME)
    h201 = datasets["Hard-201"]
    ba_pids_set = set(datasets["BeyondAIME-100"]["pids"])
    folds = json.loads((STAGE2_DIR / "folds_5.json").read_text(encoding="utf-8"))

    def _fit_per_gen_platt(pid_list: list[str]) -> tuple[Any, Any]:
        s_a, y_a, s_b, y_b = [], [], [], []
        for p in pid_list:
            for t in h201["fam_a"][p][:4]:
                if not t.get("skip_prm") and not t.get("is_length_truncated"):
                    s_a.append(float(h201["wmaps"]["p_adapt"][str(t["trace_key"])]))
                    y_a.append(1 if t.get("correct") else 0)
            for t in h201["fam_b"][p][:4]:
                if not t.get("skip_prm") and not t.get("is_length_truncated"):
                    s_b.append(float(h201["wmaps"]["p_adapt"][str(t["trace_key"])]))
                    y_b.append(1 if t.get("correct") else 0)
        return fit_platt_calibrator(s_a, y_a), fit_platt_calibrator(s_b, y_b)

    cal_full_a, cal_full_b = _fit_per_gen_platt(h201["pids"])
    cal_noba_a, cal_noba_b = _fit_per_gen_platt([p for p in h201["pids"] if p not in ba_pids_set])

    # 5-fold group-isolated OOF calibrators for Hard-201 itself
    h201_oof_cals: dict[int, tuple[Any, Any]] = {}
    for f in range(5):
        tr_pids = [p for p in h201["pids"] if folds.get(str(h201["fam_a"][p][0]["question_group_id"]), 0) != f]
        h201_oof_cals[f] = _fit_per_gen_platt(tr_pids)

    per_gen_eval: dict[str, Any] = {
        "hard201_full_cal_ds": serialize_calibrator(cal_full_a),
        "hard201_full_cal_q38": serialize_calibrator(cal_full_b),
        "datasets": {},
    }
    for ds_name in ("Hard-201", "BeyondAIME-100", "BlindDeepMath-100", "frozen200", "GPQA-Diamond", "Blind2026-90"):
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        raw_map = ds["wmaps"]["p_adapt"]
        cal_map: dict[str, float] = {}
        for p in pids:
            if ds_name == "Hard-201":
                gid = str(fam_a[p][0]["question_group_id"])
                ca, cb = h201_oof_cals[folds.get(gid, 0)]
            elif ds_name == "BeyondAIME-100":
                ca, cb = cal_noba_a, cal_noba_b
            else:
                ca, cb = cal_full_a, cal_full_b

            for t in fam_a[p][:4]:
                tk = str(t["trace_key"])
                if tk in raw_map:
                    cal_map[tk] = float(ca.predict([raw_map[tk]])[0])
            for t in fam_b[p][:4]:
                tk = str(t["trace_key"])
                if tk in raw_map:
                    cal_map[tk] = float(cb.predict([raw_map[tk]])[0])

        sfn_raw = _score_fn_from_map(raw_map)
        sfn_cal = _score_fn_from_map(cal_map)
        its_raw, ks_raw, its_cal, ks_cal = [], [], [], []
        cfg = PactRoutingConfig()
        rng = random.Random(seed)
        for _ in range(n_perms):
            for p in pids:
                a_tr, b_tr = list(fam_a[p]), list(fam_b[p])
                rng.shuffle(a_tr)
                rng.shuffle(b_tr)
                a_k4, b_k4 = a_tr[:4], b_tr[:4]
                gid = str(a_k4[0]["question_group_id"])
                r0 = route_prefix_causal(a_k4, b_k4, sfn_raw, cfg)
                r1 = route_prefix_causal(a_k4, b_k4, sfn_cal, cfg)
                its_raw.append(TrustworthyItem(p, gid, "Raw", r0.has_answer, r0.correct, r0.confidence, r0.total_tokens))
                ks_raw.append(r0.k_used)
                its_cal.append(TrustworthyItem(p, gid, "PerGenCal", r1.has_answer, r1.correct, r1.confidence, r1.total_tokens))
                ks_cal.append(r1.k_used)

        paired = paired_cluster_bootstrap_selective(
            its_raw, its_cal, n_problems=len(pids), n_draws=n_perms, coverages=(0.80,), n_boot=n_boot, seed=seed
        )
        per_gen_eval["datasets"][ds_name] = {
            "raw": _summarize_selective_draws(its_raw, ks_raw, len(pids), n_perms),
            "per_gen_cal": _summarize_selective_draws(its_cal, ks_cal, len(pids), n_perms),
            "paired_cal_minus_raw": paired,
        }

    return {
        "within_question_discrimination": wqd_results,
        "target_local_family_slices": slice_results,
        "per_generator_platt_control": per_gen_eval,
    }


# ---------------------------------------------------------------------------
# Test 0.3: BlindDeepMath-100 Autopsy & 7-Dataset Scaling Regime Phase Diagram
# ---------------------------------------------------------------------------


def _run_test03_scaling_regime_and_oracle(
    datasets: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Test 0.3: K2->K4 vs K4->K8 marginal flips, Oracle headroom, and 7-dataset Scaling Phase Diagram."""
    per_ds: dict[str, Any] = {}
    phase_rows: list[dict[str, Any]] = []

    for ds_name in ALL_7_DATASETS:
        ds = datasets[ds_name]
        pids = ds["pids"]
        n_prob = len(pids)
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        sfn = _score_fn_from_map(ds["wmaps"]["p_adapt"])
        gids_unique, gid_to_idx, w_counts = _group_bootstrap_weights(ds, n_boot=n_boot, seed=seed)
        n_groups = len(gids_unique)
        tot_w = np.sum(w_counts, axis=1).astype(np.float64)

        items: dict[str, list[TrustworthyItem]] = collections.defaultdict(list)
        ks: dict[str, list[int]] = collections.defaultdict(list)

        # Group sums for transition decomposition: K2->K4 and K4->K8
        def _empty_jump_acc() -> dict[str, np.ndarray]:
            return {
                "n": np.zeros(n_groups, dtype=np.float64),
                "wr": np.zeros(n_groups, dtype=np.float64),
                "rw": np.zeros(n_groups, dtype=np.float64),
                "dtok": np.zeros(n_groups, dtype=np.float64),
            }

        j1_acc = _empty_jump_acc()
        j2_acc = _empty_jump_acc()
        pact_vs_k4_acc = _empty_jump_acc()
        ora_n_g = np.zeros(n_groups, dtype=np.float64)
        ora24_corr_g = np.zeros(n_groups, dtype=np.float64)
        ora248_corr_g = np.zeros(n_groups, dtype=np.float64)
        ora248_tok_g = np.zeros(n_groups, dtype=np.float64)
        k4_tok_g = np.zeros(n_groups, dtype=np.float64)
        raw_rec_4to8_g = np.zeros(n_groups, dtype=np.float64)
        raw_harm_4to8_g = np.zeros(n_groups, dtype=np.float64)

        rng = random.Random(seed)
        cfg_05 = PactRoutingConfig(tier1_tau=0.50, tier2_tau=0.50)
        cfg_03 = PactRoutingConfig(tier1_tau=0.30, tier2_tau=0.30)

        for _ in range(n_perms):
            for pid in pids:
                a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                rng.shuffle(a_tr)
                rng.shuffle(b_tr)
                a_k4, b_k4 = a_tr[:4], b_tr[:4]
                gid = str(a_k4[0]["question_group_id"])
                gi = gid_to_idx[gid]

                pools = {
                    "Fixed_K2_p_adapt": a_k4[:1] + b_k4[:1],
                    "Fixed_K4_p_adapt": a_k4[:2] + b_k4[:2],
                    "Fixed_K8_p_adapt": a_k4 + b_k4,
                }
                res_k: dict[str, tuple[bool, bool, float, int]] = {}
                for lbl, pool in pools.items():
                    ws = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in pool]
                    rf, cf = compute_tpcs_support(pool, ws, variant="full_tpcs")
                    ha = rf["majority_answer"] is not None
                    co = bool(ha and rf["majority_correct"])
                    tk = sum(int(t["total_tokens"]) for t in pool)
                    res_k[lbl] = (ha, co, float(cf), tk)
                    items[lbl].append(TrustworthyItem(pid, gid, lbl, ha, co, float(cf), tk))
                    ks[lbl].append(len(pool))

                # PACT 1Pass (0.5 and 0.3)
                for lbl, cfg in (("PACT_1Pass_t0.5", cfg_05), ("PACT_1Pass_t0.3", cfg_03)):
                    rp = route_prefix_causal(a_k4, b_k4, sfn, cfg)
                    items[lbl].append(TrustworthyItem(pid, gid, lbl, rp.has_answer, rp.correct, rp.confidence, rp.total_tokens))
                    ks[lbl].append(rp.k_used)

                # Consensus K2 accept / K4 stop (no K8)
                pair = a_k4[:1] + b_k4[:1]
                c0, c1 = ensure_canonical_answers(pair)
                ok0 = (not pair[0].get("is_length_truncated")) and (c0 is not None) and (not pair[0].get("skip_prm"))
                ok1 = (not pair[1].get("is_length_truncated")) and (c1 is not None) and (not pair[1].get("skip_prm"))
                used_c24 = pair if (ok0 and ok1 and c0 == c1) else (a_k4[:2] + b_k4[:2])
                ws_c = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in used_c24]
                rc24, cc24 = compute_tpcs_support(used_c24, ws_c, variant="full_tpcs")
                items["Consensus_K2Accept_K4Stop_p_adapt"].append(
                    TrustworthyItem(
                        pid,
                        gid,
                        "Consensus_K2Accept_K4Stop_p_adapt",
                        rc24["majority_answer"] is not None,
                        bool(rc24["majority_correct"]),
                        float(cc24),
                        sum(int(t["total_tokens"]) for t in used_c24),
                    )
                )
                ks["Consensus_K2Accept_K4Stop_p_adapt"].append(len(used_c24))

                # Jump accounting
                _, y2, _, t2 = res_k["Fixed_K2_p_adapt"]
                _, y4, _, t4 = res_k["Fixed_K4_p_adapt"]
                _, y8, _, t8 = res_k["Fixed_K8_p_adapt"]
                y2i, y4i, y8i = int(y2), int(y4), int(y8)

                j1_acc["n"][gi] += 1.0
                j1_acc["wr"][gi] += float(y2i == 0 and y4i == 1)
                j1_acc["rw"][gi] += float(y2i == 1 and y4i == 0)
                j1_acc["dtok"][gi] += float(t4 - t2)

                j2_acc["n"][gi] += 1.0
                j2_acc["wr"][gi] += float(y4i == 0 and y8i == 1)
                j2_acc["rw"][gi] += float(y4i == 1 and y8i == 0)
                j2_acc["dtok"][gi] += float(t8 - t4)

                p_it = items["PACT_1Pass_t0.5"][-1]
                yp = int(p_it.has_answer and p_it.correct)
                pact_vs_k4_acc["n"][gi] += 1.0
                pact_vs_k4_acc["wr"][gi] += float(y4i == 0 and yp == 1)
                pact_vs_k4_acc["rw"][gi] += float(y4i == 1 and yp == 0)
                pact_vs_k4_acc["dtok"][gi] += float(p_it.total_tokens - t4)

                # Prefix-Feasible Oracle Upper Bounds
                ora_n_g[gi] += 1.0
                k4_tok_g[gi] += float(t4)
                ora24_c = 1.0 if y2i == 1 else float(y4i)
                ora248_c = 1.0 if (y2i == 1 or y4i == 1 or y8i == 1) else 0.0
                if y2i == 1:
                    ora248_t = float(t2)
                elif y4i == 1 or y8i == 0:
                    ora248_t = float(t4)
                else:
                    ora248_t = float(t8)
                ora24_corr_g[gi] += ora24_c
                ora248_corr_g[gi] += ora248_c
                ora248_tok_g[gi] += ora248_t
                raw_rec_4to8_g[gi] += float(y4i == 0 and y8i == 1)
                raw_harm_4to8_g[gi] += float(y4i == 1 and y8i == 0)

        def _summarize_jump(jacc: dict[str, np.ndarray]) -> dict[str, Any]:
            n_all = float(np.sum(jacc["n"]))
            p_wr = float(np.sum(jacc["wr"]) / n_all)
            p_rw = float(np.sum(jacc["rw"]) / n_all)
            net_f = p_wr - p_rw
            dtok = float(np.sum(jacc["dtok"]) / n_all)
            denom = w_counts @ jacc["n"]
            wr_b = (w_counts @ jacc["wr"]) / np.maximum(1.0, denom)
            rw_b = (w_counts @ jacc["rw"]) / np.maximum(1.0, denom)
            net_b = wr_b - rw_b
            n_le = int(np.sum(net_b <= 0.0))
            n_ge = int(np.sum(net_b >= 0.0))
            pv, pdisp = format_finite_p_value(n_le, n_ge, n_boot)
            return {
                "p_w_to_r": round(p_wr, 4),
                "p_r_to_w": round(p_rw, 4),
                "net_flip": round(net_f, 4),
                "net_flip_ci95": _ci95_from_boot(net_b, digits=4)[0],
                "net_flip_p_val": pv,
                "net_flip_p_disp": pdisp,
                "delta_tok": round(dtok, 1),
                "tokens_per_net_flip": round(dtok / net_f, 1) if net_f > 1e-5 else "Negative_or_Zero_ROI",
            }

        summary = {lbl: _summarize_selective_draws(items[lbl], ks[lbl], n_prob, n_perms) for lbl in items}
        boot_ctx = _make_shared_bootstrap_context(items["Fixed_K4_p_adapt"], n_problems=n_prob, n_boot=n_boot, seed=seed)
        curves_03 = {
            lbl: _precompute_bootstrap_curves(items[lbl], boot_ctx, n_problems=n_prob, n_draws=n_perms)
            for lbl in ("Fixed_K2_p_adapt", "Fixed_K4_p_adapt", "Fixed_K8_p_adapt", "PACT_1Pass_t0.5", "Consensus_K2Accept_K4Stop_p_adapt")
        }
        pair_k2_to_k4 = _paired_diff_from_curves(curves_03["Fixed_K2_p_adapt"], curves_03["Fixed_K4_p_adapt"], n_boot)
        pair_k4_to_k8 = _paired_diff_from_curves(curves_03["Fixed_K4_p_adapt"], curves_03["Fixed_K8_p_adapt"], n_boot)
        pair_pact_vs_k4 = _paired_diff_from_curves(curves_03["Fixed_K4_p_adapt"], curves_03["PACT_1Pass_t0.5"], n_boot)
        pair_c24_vs_k4 = _paired_diff_from_curves(curves_03["Fixed_K4_p_adapt"], curves_03["Consensus_K2Accept_K4Stop_p_adapt"], n_boot)
        if ds_name == "Hard-201":
            ref_p = paired_cluster_bootstrap_selective(
                items["Fixed_K4_p_adapt"], items["PACT_1Pass_t0.5"], n_problems=n_prob, n_draws=n_perms, coverages=(0.80,), n_boot=n_boot, seed=seed
            )
            for mk in ("acc", "aurc", "eaurc", "risk_at_80", "tokens"):
                if abs(float(pair_pact_vs_k4[mk]["diff_B_minus_A"]) - float(ref_p[mk]["diff_B_minus_A"])) > 1e-6 or abs(
                    float(pair_pact_vs_k4[mk]["ci_low"]) - float(ref_p[mk]["ci_low"])
                ) > 1e-6:
                    raise AssertionError(f"Fast curve bootstrap mismatch on {mk}: fast={pair_pact_vs_k4[mk]} vs ref={ref_p[mk]}")

        # Oracle stats
        n_ora = float(np.sum(ora_n_g))
        acc_24 = float(np.sum(ora24_corr_g) / n_ora)
        acc_248 = float(np.sum(ora248_corr_g) / n_ora)
        headroom_4to8 = acc_248 - acc_24
        # Re-normalize oracle denominator properly by w_counts @ ora_n_g
        ora_den_b = w_counts @ ora_n_g
        headroom_b = (w_counts @ (ora248_corr_g - ora24_corr_g)) / np.maximum(1.0, ora_den_b)
        tok_saved_vs_k4 = float(np.sum(k4_tok_g - ora248_tok_g) / n_ora)

        j1_sum = _summarize_jump(j1_acc)
        j2_sum = _summarize_jump(j2_acc)
        pk4_sum = _summarize_jump(pact_vs_k4_acc)

        per_ds[ds_name] = {
            "n_problems": n_prob,
            "summary": summary,
            "jump1_k2_to_k4": {**j1_sum, "paired_bootstrap": pair_k2_to_k4},
            "jump2_k4_to_k8": {**j2_sum, "paired_bootstrap": pair_k4_to_k8},
            "pact_1pass_vs_fixed_k4": {**pk4_sum, "paired_bootstrap": pair_pact_vs_k4},
            "consensus_k2_k4_vs_fixed_k4": pair_c24_vs_k4,
            "oracle_prefix_feasible": {
                "oracle_2to4_acc": round(acc_24, 4),
                "oracle_2to4to8_acc": round(acc_248, 4),
                "oracle_headroom_4to8": round(headroom_4to8, 4),
                "oracle_headroom_4to8_ci95": _ci95_from_boot(headroom_b, digits=4)[0],
                "raw_recovery_4to8": round(float(np.sum(raw_rec_4to8_g) / n_ora), 4),
                "raw_harm_4to8": round(float(np.sum(raw_harm_4to8_g) / n_ora), 4),
                "oracle_2to4to8_avg_tok": round(float(np.sum(ora248_tok_g) / n_ora), 1),
                "oracle_tok_saved_vs_fixed_k4": round(tok_saved_vs_k4, 1),
            },
        }

        phase_rows.append(
            {
                "dataset": ds_name,
                "k2_acc": summary["Fixed_K2_p_adapt"]["acc"],
                "k4_acc": summary["Fixed_K4_p_adapt"]["acc"],
                "k8_acc": summary["Fixed_K8_p_adapt"]["acc"],
                "k4_risk80": summary["Fixed_K4_p_adapt"]["risk_at_coverage"]["0.80"],
                "k8_risk80": summary["Fixed_K8_p_adapt"]["risk_at_coverage"]["0.80"],
                "jump1_net_flip": j1_sum["net_flip"],
                "jump2_net_flip": j2_sum["net_flip"],
                "jump2_net_flip_ci95": j2_sum["net_flip_ci95"],
                "oracle_headroom_4to8": round(headroom_4to8, 4),
                "pact_minus_k4_dtok": pair_pact_vs_k4["tokens"]["diff_B_minus_A"],
                "pact_minus_k4_daurc": pair_pact_vs_k4["aurc"]["diff_B_minus_A"],
                "pact_minus_k4_dr80": pair_pact_vs_k4["risk_at_80"]["diff_B_minus_A"],
                "pact_minus_k4_dr80_p": pair_pact_vs_k4["risk_at_80"]["p_value_display"],
                "c24_minus_k4_dtok": pair_c24_vs_k4["tokens"]["diff_B_minus_A"],
                "c24_minus_k4_dr80": pair_c24_vs_k4["risk_at_80"]["diff_B_minus_A"],
            }
        )

    phase_rows.sort(key=lambda r: r["jump2_net_flip"], reverse=True)
    j2_vals = [r["jump2_net_flip"] for r in phase_rows]
    dr80_vals = [r["pact_minus_k4_dr80"] for r in phase_rows]
    daurc_vals = [r["pact_minus_k4_daurc"] for r in phase_rows]
    dacc_vals = [per_ds[r["dataset"]]["jump2_k4_to_k8"]["paired_bootstrap"]["acc"]["diff_B_minus_A"] for r in phase_rows]
    pact_dacc_vals = [per_ds[r["dataset"]]["pact_1pass_vs_fixed_k4"]["paired_bootstrap"]["acc"]["diff_B_minus_A"] for r in phase_rows]

    sp_r80 = spearmanr(j2_vals, dr80_vals)
    sp_aurc = spearmanr(j2_vals, daurc_vals)
    sp_acc = spearmanr(dacc_vals, pact_dacc_vals)

    return {
        "per_dataset": per_ds,
        "scaling_phase_diagram": phase_rows,
        "cross_dataset_correlations": {
            "spearman_jump2_netflip_vs_pact_minus_k4_dr80": {
                "rho": round(float(sp_r80.statistic), 4) if math.isfinite(sp_r80.statistic) else None,
                "p_value": round(float(sp_r80.pvalue), 4) if math.isfinite(sp_r80.pvalue) else None,
            },
            "spearman_jump2_netflip_vs_pact_minus_k4_daurc": {
                "rho": round(float(sp_aurc.statistic), 4) if math.isfinite(sp_aurc.statistic) else None,
                "p_value": round(float(sp_aurc.pvalue), 4) if math.isfinite(sp_aurc.pvalue) else None,
            },
            "spearman_jump2_dacc_vs_pact_minus_k4_dacc": {
                "rho": round(float(sp_acc.statistic), 4) if math.isfinite(sp_acc.statistic) else None,
                "p_value": round(float(sp_acc.pvalue), 4) if math.isfinite(sp_acc.pvalue) else None,
            },
        },
    }


# ---------------------------------------------------------------------------
# Test 0.4: 5-Seed Full Variance + MECE Cluster CIs + Holm-Bonferroni + Dedup
# ---------------------------------------------------------------------------


def _pooled_5seed_stoploss_bootstrap(
    sl_curve: dict[str, Any],
    rand_curves: list[dict[str, Any]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute exact pooled 5-seed cluster bootstrap for Stop-Loss minus Random Stop-Loss using precomputed curves."""
    n_seeds = len(rand_curves)
    rng = np.random.default_rng(seed)

    seed_acc_boots = np.stack([c["acc_boots"] for c in rand_curves], axis=0)
    seed_tok_boots = np.stack([c["tok_boots"] for c in rand_curves], axis=0)
    seed_aurc_boots = np.stack([c["aurc_boots"] for c in rand_curves], axis=0)
    seed_r80_boots = np.stack([c["r80_boots"] for c in rand_curves], axis=0)

    seed_obs_dacc = [sl_curve["obs_acc"] - c["obs_acc"] for c in rand_curves]
    seed_obs_dtok = [sl_curve["obs_tok"] - c["obs_tok"] for c in rand_curves]
    seed_obs_daurc = [sl_curve["obs_aurc"] - c["obs_aurc"] for c in rand_curves]
    seed_obs_dr80 = [sl_curve["obs_r80"] - c["obs_r80"] for c in rand_curves]

    per_seed_pvals = {
        "acc": [_summarize_bootstrap_diff(seed_obs_dacc[i], sl_curve["acc_boots"] - seed_acc_boots[i], n_boot)["p_value"] for i in range(n_seeds)],
        "aurc": [_summarize_bootstrap_diff(seed_obs_daurc[i], sl_curve["aurc_boots"] - seed_aurc_boots[i], n_boot)["p_value"] for i in range(n_seeds)],
        "risk_at_80": [_summarize_bootstrap_diff(seed_obs_dr80[i], sl_curve["r80_boots"] - seed_r80_boots[i], n_boot)["p_value"] for i in range(n_seeds)],
    }

    diff_mean_acc = sl_curve["acc_boots"] - np.mean(seed_acc_boots, axis=0)
    diff_mean_tok = sl_curve["tok_boots"] - np.mean(seed_tok_boots, axis=0)
    diff_mean_aurc = sl_curve["aurc_boots"] - np.mean(seed_aurc_boots, axis=0)
    diff_mean_r80 = sl_curve["r80_boots"] - np.mean(seed_r80_boots, axis=0)

    seed_choice = rng.integers(0, n_seeds, size=n_boot)
    b_idx = np.arange(n_boot)
    diff_var_acc = sl_curve["acc_boots"] - seed_acc_boots[seed_choice, b_idx]
    diff_var_aurc = sl_curve["aurc_boots"] - seed_aurc_boots[seed_choice, b_idx]
    diff_var_r80 = sl_curve["r80_boots"] - seed_r80_boots[seed_choice, b_idx]

    return {
        "sl_minus_5seed_mean": {
            "acc": _summarize_bootstrap_diff(float(np.mean(seed_obs_dacc)), diff_mean_acc, n_boot),
            "tokens": _summarize_bootstrap_diff(float(np.mean(seed_obs_dtok)), diff_mean_tok, n_boot),
            "aurc": _summarize_bootstrap_diff(float(np.mean(seed_obs_daurc)), diff_mean_aurc, n_boot),
            "risk_at_80": _summarize_bootstrap_diff(float(np.mean(seed_obs_dr80)), diff_mean_r80, n_boot),
        },
        "sl_minus_random_seed_with_seed_var": {
            "acc": _summarize_bootstrap_diff(float(np.mean(seed_obs_dacc)), diff_var_acc, n_boot),
            "aurc": _summarize_bootstrap_diff(float(np.mean(seed_obs_daurc)), diff_var_aurc, n_boot),
            "risk_at_80": _summarize_bootstrap_diff(float(np.mean(seed_obs_dr80)), diff_var_r80, n_boot),
        },
        "per_seed_p_range": {k: [round(min(vs), 5), round(max(vs), 5)] for k, vs in per_seed_pvals.items()},
    }


def _run_test04_stats_and_5seed(
    datasets: dict[str, dict[str, Any]],
    ms_w: tuple[float, float],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Test 0.4a: 5-seed Stop-Loss full variance, MECE cluster 95% CIs, and Holm-Bonferroni correction."""
    sl_seeds = [seed + 101 + i for i in range(5)]
    out_5seed: dict[str, Any] = {}
    out_mece_ci: dict[str, Any] = {}
    out_holm: dict[str, Any] = {}

    cfg_1p = PactRoutingConfig()
    cfg_sl = PactRoutingConfig(tier2_abort_tau=0.50)

    for ds_name in ALL_7_DATASETS:
        ds = datasets[ds_name]
        pids = ds["pids"]
        n_prob = len(pids)
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        sfn_adapt = _score_fn_from_map(ds["wmaps"]["p_adapt"])
        gids_unique, gid_to_idx, w_counts = _group_bootstrap_weights(ds, n_boot=n_boot, seed=seed)
        n_groups = len(gids_unique)
        tot_w = np.sum(w_counts, axis=1).astype(np.float64)

        # Pass 1: compute conditional stop probability q_cond among Tier-2 escalated draws
        rng_q = random.Random(seed)
        n_t2_esc = 0
        n_t2_sl = 0
        for _ in range(n_perms):
            for pid in pids:
                a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                rng_q.shuffle(a_tr)
                rng_q.shuffle(b_tr)
                r1 = route_prefix_causal(a_tr[:4], b_tr[:4], sfn_adapt, cfg_1p)
                r2 = route_prefix_causal(a_tr[:4], b_tr[:4], sfn_adapt, cfg_sl)
                if r1.exit_tier == 3:
                    n_t2_esc += 1
                    if r2.exit_state == "stoploss_t2":
                        n_t2_sl += 1
        q_cond = n_t2_sl / max(1, n_t2_esc)

        # Pass 2: collect all items for 5-seed SL + MECE + Holm-Bonferroni family
        names = [
            "PACT_1Pass_t0.5",
            "PACT_StopLoss_T2_lo0.50",
            "A_Ungated_SC",
            "B_NoGate_VerVote",
            "Fixed_K4_p_adapt",
            "RISC_Add_FixedK4",
            "ESC_W2_Hetero",
            "MS_Weighted_k2+4",
        ] + [f"Random_SL_s{i}" for i in range(5)]
        items: dict[str, list[TrustworthyItem]] = {k: [] for k in names}
        sl_rngs = [random.Random(s) for s in sl_seeds]

        # MECE group vectors (D vs B and D vs A)
        mece_recs_b: list[dict[str, Any]] = []
        mece_recs_a: list[dict[str, Any]] = []
        fc_d_g = np.zeros(n_groups, dtype=np.float64)
        fc_b_g = np.zeros(n_groups, dtype=np.float64)
        fc_a_g = np.zeros(n_groups, dtype=np.float64)
        rec_g = np.zeros(n_groups, dtype=np.float64)
        rec_int_g = np.zeros(n_groups, dtype=np.float64)
        rec_flip_g = np.zeros(n_groups, dtype=np.float64)
        tc_g = np.zeros(n_groups, dtype=np.float64)
        tc_int_g = np.zeros(n_groups, dtype=np.float64)
        n_g = np.zeros(n_groups, dtype=np.float64)
        extra_tok_g = np.zeros(n_groups, dtype=np.float64)
        net_flip_all_g = np.zeros(n_groups, dtype=np.float64)

        rng = random.Random(seed)
        dummy_sfn = lambda _t: 1.0
        for _ in range(n_perms):
            for pid in pids:
                a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                rng.shuffle(a_tr)
                rng.shuffle(b_tr)
                a_k4, b_k4 = a_tr[:4], b_tr[:4]
                gid = str(a_k4[0]["question_group_id"])
                gi = gid_to_idx[gid]
                interleaved = [x for pair in zip(a_k4, b_k4) for x in pair]
                full_ok = _has_valid_correct(a_k4 + b_k4)

                res_d = route_prefix_causal(a_k4, b_k4, sfn_adapt, cfg_1p)
                res_b = route_2x2_ablation(a_k4, b_k4, sfn_adapt, use_verifier_gate=False, use_verifier_vote=True, support_variant="full_tpcs")
                res_a = route_2x2_ablation(a_k4, b_k4, dummy_sfn, use_verifier_gate=False, use_verifier_vote=False, support_variant="filter_unweighted_k")
                res_sl = route_prefix_causal(a_k4, b_k4, sfn_adapt, cfg_sl)

                items["PACT_1Pass_t0.5"].append(TrustworthyItem(pid, gid, "1P", res_d.has_answer, res_d.correct, res_d.confidence, res_d.total_tokens))
                items["PACT_StopLoss_T2_lo0.50"].append(TrustworthyItem(pid, gid, "SL", res_sl.has_answer, res_sl.correct, res_sl.confidence, res_sl.total_tokens))
                items["B_NoGate_VerVote"].append(TrustworthyItem(pid, gid, "B", res_b.has_answer, res_b.correct, res_b.confidence, res_b.total_tokens))
                items["A_Ungated_SC"].append(TrustworthyItem(pid, gid, "A", res_a.has_answer, res_a.correct, res_a.confidence, res_a.total_tokens))

                # 5-seed Random Stop-Loss
                for s_i, srng in enumerate(sl_rngs):
                    if res_d.exit_tier == 3 and srng.random() < q_cond:
                        u4 = a_k4[:2] + b_k4[:2]
                        ws4 = [0.0 if t.get("skip_prm") else float(sfn_adapt(t)) for t in u4]
                        rf4, cf4 = compute_tpcs_support(u4, ws4, variant="full_tpcs")
                        items[f"Random_SL_s{s_i}"].append(
                            TrustworthyItem(
                                pid,
                                gid,
                                f"Rand{s_i}",
                                rf4["majority_answer"] is not None,
                                bool(rf4["majority_correct"]),
                                float(cf4),
                                sum(int(t["total_tokens"]) for t in u4),
                            )
                        )
                    else:
                        items[f"Random_SL_s{s_i}"].append(
                            TrustworthyItem(pid, gid, f"Rand{s_i}", res_d.has_answer, res_d.correct, res_d.confidence, res_d.total_tokens)
                        )

                # Fixed K4 + RISC K4 + ESC + MS
                u4 = a_k4[:2] + b_k4[:2]
                ws4 = [0.0 if t.get("skip_prm") else float(sfn_adapt(t)) for t in u4]
                rf4, cf4 = compute_tpcs_support(u4, ws4, variant="full_tpcs")
                items["Fixed_K4_p_adapt"].append(
                    TrustworthyItem(
                        pid, gid, "K4", rf4["majority_answer"] is not None, bool(rf4["majority_correct"]), float(cf4), sum(int(t["total_tokens"]) for t in u4)
                    )
                )
                hr, cr, fr, tr = _eval_risc_fixed_k(u4, sfn_adapt, variant="risc_add")
                items["RISC_Add_FixedK4"].append(TrustworthyItem(pid, gid, "RISC4", hr, cr, fr, tr))

                used_esc = _run_esc_causal(interleaved, window=2)
                re_esc, ce_esc = compute_tpcs_support(used_esc, None, variant="filter_unweighted_k")
                items["ESC_W2_Hetero"].append(
                    TrustworthyItem(
                        pid, gid, "ESC", re_esc["majority_answer"] is not None, bool(re_esc["majority_correct"]), float(ce_esc), sum(int(t["total_tokens"]) for t in used_esc)
                    )
                )

                mr = evaluate_modelswitch(a_k4, b_k4, consistency_threshold=0.75, k_first=2, k_second=4, order="a_then_b", aggregation="weighted_ms", external_weights=ms_w)
                items["MS_Weighted_k2+4"].append(
                    TrustworthyItem(pid, gid, "MS", mr["has_answer"], mr["correct"], mr["confidence"], mr["total_tokens"])
                )

                # MECE records & group accumulators
                pref_b = _prefix_traces_for_pact_tier(a_k4, b_k4, res_b.exit_tier)
                pref_a = _prefix_traces_for_pact_tier(a_k4, b_k4, res_a.exit_tier)
                d_es = res_d.exit_tier < 3
                d_ok = bool(res_d.has_answer and res_d.correct)
                b_es = res_b.exit_tier < 3
                b_ok = bool(res_b.has_answer and res_b.correct)
                a_es = res_a.exit_tier < 3
                a_ok = bool(res_a.has_answer and res_a.correct)

                mece_recs_b.append(
                    {
                        "ungated_early_stopped": b_es,
                        "ungated_correct": b_ok,
                        "ungated_exit_tier": res_b.exit_tier,
                        "ungated_k_used": res_b.k_used,
                        "ungated_tokens": res_b.total_tokens,
                        "gated_early_stopped": d_es,
                        "gated_correct": d_ok,
                        "gated_exit_tier": res_d.exit_tier,
                        "gated_k_used": res_d.k_used,
                        "gated_tokens": res_d.total_tokens,
                        "prefix_has_valid_correct": _has_valid_correct(pref_b),
                        "full_has_valid_correct": full_ok,
                    }
                )
                mece_recs_a.append(
                    {
                        "ungated_early_stopped": a_es,
                        "ungated_correct": a_ok,
                        "ungated_exit_tier": res_a.exit_tier,
                        "ungated_k_used": res_a.k_used,
                        "ungated_tokens": res_a.total_tokens,
                        "gated_early_stopped": d_es,
                        "gated_correct": d_ok,
                        "gated_exit_tier": res_d.exit_tier,
                        "gated_k_used": res_d.k_used,
                        "gated_tokens": res_d.total_tokens,
                        "prefix_has_valid_correct": _has_valid_correct(pref_a),
                        "full_has_valid_correct": full_ok,
                    }
                )

                n_g[gi] += 1.0
                if d_es and not d_ok:
                    fc_d_g[gi] += 1.0
                if b_es and not b_ok:
                    fc_b_g[gi] += 1.0
                if a_es and not a_ok:
                    fc_a_g[gi] += 1.0
                extra_tok_g[gi] += float(max(0, res_d.total_tokens - res_b.total_tokens))
                net_flip_all_g[gi] += float(int(d_ok) - int(b_ok))

                if b_es:
                    intercepted = res_d.k_used > res_b.k_used
                    if b_ok:
                        tc_g[gi] += 1.0
                        if intercepted:
                            tc_int_g[gi] += 1.0
                    elif (not _has_valid_correct(pref_b)) and full_ok:
                        rec_g[gi] += 1.0
                        if intercepted:
                            rec_int_g[gi] += 1.0
                            if d_ok:
                                rec_flip_g[gi] += 1.0

        # Shared bootstrap curve precomputation across all 13 strategies (computed once each)
        boot_ctx = _make_shared_bootstrap_context(items["PACT_1Pass_t0.5"], n_problems=n_prob, n_boot=n_boot, seed=seed)
        curves_04 = {
            nm: _precompute_bootstrap_curves(items[nm], boot_ctx, n_problems=n_prob, n_draws=n_perms)
            for nm in names
        }

        # 5-seed Stop-Loss full variance test
        out_5seed[ds_name] = {
            "q_cond": round(q_cond, 4),
            **_pooled_5seed_stoploss_bootstrap(
                curves_04["PACT_StopLoss_T2_lo0.50"],
                [curves_04[f"Random_SL_s{i}"] for i in range(5)],
                n_boot=n_boot,
                seed=seed,
            ),
        }

        # MECE cluster 95% CIs
        mece_b = analyze_early_stop_mechanism(mece_recs_b)
        mece_a = analyze_early_stop_mechanism(mece_recs_a)
        den_all = np.maximum(1.0, w_counts @ n_g)
        fc_d_b = (w_counts @ fc_d_g) / den_all
        fc_b_b = (w_counts @ fc_b_g) / den_all
        fc_a_b = (w_counts @ fc_a_g) / den_all
        dfcesr_b = fc_d_b - fc_b_b
        dfcesr_a = fc_d_b - fc_a_b

        with np.errstate(divide="ignore", invalid="ignore"):
            rec_den_b = w_counts @ rec_g
            rec_int_b = np.where(rec_den_b > 0, (w_counts @ rec_int_g) / rec_den_b, np.nan)
            rec_flip_b = np.where(rec_den_b > 0, (w_counts @ rec_flip_g) / rec_den_b, np.nan)
            tc_den_b = w_counts @ tc_g
            tc_int_b = np.where(tc_den_b > 0, (w_counts @ tc_int_g) / tc_den_b, np.nan)

        obs_tok_sum = float(np.sum(extra_tok_g))
        obs_net_flips = float(np.sum(net_flip_all_g))
        out_mece_ci[ds_name] = {
            "over_B_NoGate_VerVote": mece_b,
            "over_A_Ungated_SC": mece_a,
            "cluster_ci95": {
                "gated_fc_esr_ci95": _ci95_from_boot(fc_d_b, digits=5)[0],
                "ungated_B_fc_esr_ci95": _ci95_from_boot(fc_b_b, digits=5)[0],
                "delta_fc_esr_over_B": _summarize_bootstrap_diff(
                    float(mece_b["gated_fc_esr"] - mece_b["ungated_fc_esr"]), dfcesr_b, n_boot
                ),
                "delta_fc_esr_over_A": _summarize_bootstrap_diff(
                    float(mece_a["gated_fc_esr"] - mece_a["ungated_fc_esr"]), dfcesr_a, n_boot
                ),
                "rec_interception_ci95": _ci95_from_boot(rec_int_b, digits=4)[0],
                "rec_true_flip_ci95": _ci95_from_boot(rec_flip_b, digits=4)[0],
                "true_con_false_interception_ci95": _ci95_from_boot(tc_int_b, digits=4)[0],
                "extra_tok_per_net_flip_over_B": round(obs_tok_sum / obs_net_flips, 1) if obs_net_flips > 1e-6 else "Negative_or_Zero",
            },
        }

        # Holm-Bonferroni across core comparators vs PACT_1Pass_t0.5
        comparators = ("A_Ungated_SC", "B_NoGate_VerVote", "Fixed_K4_p_adapt", "RISC_Add_FixedK4", "ESC_W2_Hetero", "MS_Weighted_k2+4")
        raw_paired: dict[str, Any] = {}
        p_by_metric: dict[str, dict[str, float]] = {"acc": {}, "aurc": {}, "eaurc": {}, "risk_at_80": {}}
        for comp in comparators:
            res_p = _paired_diff_from_curves(curves_04[comp], curves_04["PACT_1Pass_t0.5"], n_boot)
            raw_paired[comp] = res_p
            for mk in p_by_metric:
                p_by_metric[mk][comp] = float(res_p[mk]["p_value"])
        holm = {mk: _holm_bonferroni(pm) for mk, pm in p_by_metric.items()}
        out_holm[ds_name] = {"paired_raw": raw_paired, "holm_adjusted_p": holm}

    return {
        "five_seed_stoploss_full_variance": out_5seed,
        "mece_cluster_ci95": out_mece_ci,
        "holm_bonferroni_comparators": out_holm,
    }


def _norm_ws_lower(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _norm_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _char_ngrams(s: str, n: int = 5) -> set[str]:
    norm = _norm_ws_lower(s)
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _run_test04_dedup_audit() -> dict[str, Any]:
    """Audit zero overlap between each checkpoint's actual training pool and external eval splits."""
    inputs_gz = GATE0A_DIR / "gate0a_inputs.json.gz"
    meta_p = GATE0A_DIR / "gate0a_meta.jsonl"
    with gzip.open(inputs_gz, "rt", encoding="utf-8") as fh:
        raw_in = json.load(fh)
    train_p_map: dict[str, str] = {str(k): str(v) for k, v in raw_in["p"].items()}
    meta_rows = _load_jsonl(meta_p)
    pid_to_source = {str(r["problem_id"]): str(r.get("source", "")) for r in meta_rows}
    pid_to_gid = {str(r["problem_id"]): str(r["question_group_id"]) for r in meta_rows}
    train_gids_full = set(pid_to_gid.values())
    hard310_pids = {str(r["problem_id"]): str(r["problem"]) for r in _load_jsonl(HARD310_PROBLEMS_PATH)}

    def _build_train_index(pid_subset: set[str]) -> dict[str, Any]:
        p_sub = {pid: train_p_map[pid] for pid in pid_subset}
        ws_sub = {pid: _norm_ws_lower(txt) for pid, txt in p_sub.items()}
        al_sub = {pid: _norm_alnum(txt) for pid, txt in p_sub.items()}
        return {
            "p_map": p_sub,
            "gids": {pid_to_gid[pid] for pid in pid_subset if pid in pid_to_gid},
            "ws_inv": {v: k for k, v in ws_sub.items()},
            "alnum_inv": {v: k for k, v in al_sub.items()},
            "5g_map": {pid: _char_ngrams(txt, 5) for pid, txt in p_sub.items()},
        }

    idx_full310 = _build_train_index(set(train_p_map.keys()))
    idx_no_a25 = _build_train_index({pid for pid in train_p_map if pid_to_source.get(pid) != "aime_2025"})

    eval_files = {
        "frozen200": (REPO_ROOT / "results" / "track2-frozen200" / "dataset" / "problems.jsonl", "lora_full310_ep1", idx_full310),
        "DS_GLM_frozen200": (REPO_ROOT / "results" / "track2-frozen200" / "dataset" / "problems.jsonl", "lora_full310_ep1", idx_full310),
        "fresh2025": (PHASE4_DIR / "fresh2025" / "dataset" / "problems.jsonl", "lora_no_a25_ep1", idx_no_a25),
        "GPQA-Diamond": (PHASE4_DIR / "gpqa_diamond" / "dataset" / "problems.jsonl", "lora_full310_ep1", idx_full310),
        "BlindDeepMath-100": (DM100_DIR / "dataset" / "problems.jsonl", "lora_full310_ep1", idx_full310),
        "Blind2026-90": (BLIND90_DIR / "dataset" / "problems.jsonl", "lora_full310_ep1", idx_full310),
    }

    eval_audits: dict[str, Any] = {}
    for ds_name, (p_path, ckpt_name, tr_idx) in eval_files.items():
        rows = _load_jsonl(p_path)
        pid_hits: list[str] = []
        gid_hits: list[str] = []
        exact_ws_hits: list[dict[str, str]] = []
        exact_alnum_hits: list[dict[str, str]] = []
        near_5g_hits: list[dict[str, Any]] = []
        max_jacc = 0.0

        for r in rows:
            pid = str(r["problem_id"])
            gid = str(r.get("question_group_id", ""))
            txt = str(r["problem"])
            if pid in tr_idx["p_map"]:
                pid_hits.append(pid)
            if gid and gid in tr_idx["gids"]:
                gid_hits.append(gid)

            ws = _norm_ws_lower(txt)
            al = _norm_alnum(txt)
            if ws in tr_idx["ws_inv"]:
                exact_ws_hits.append({"eval_pid": pid, "train_pid": tr_idx["ws_inv"][ws]})
            if al and al in tr_idx["alnum_inv"]:
                exact_alnum_hits.append({"eval_pid": pid, "train_pid": tr_idx["alnum_inv"][al]})

            g5 = _char_ngrams(txt, 5)
            if g5:
                la = len(g5)
                for tpid, tg5 in tr_idx["5g_map"].items():
                    lb = len(tg5)
                    # Necessary upper bound on Jaccard: min(|A|,|B|) / max(|A|,|B|) >= 0.85
                    if min(la, lb) < 0.85 * max(la, lb):
                        continue
                    inter = len(g5 & tg5)
                    jacc = inter / max(1, la + lb - inter)
                    if jacc > max_jacc:
                        max_jacc = jacc
                    if jacc >= 0.85:
                        near_5g_hits.append({"eval_pid": pid, "train_pid": tpid, "jaccard_5gram": round(jacc, 4)})

        eval_audits[ds_name] = {
            "problems_file": str(p_path),
            "n_eval_problems": len(rows),
            "scoring_checkpoint": ckpt_name,
            "n_train_problems_for_ckpt": len(tr_idx["p_map"]),
            "overlap_problem_ids": len(pid_hits),
            "overlap_question_group_ids": len(gid_hits),
            "exact_ws_text_matches": len(exact_ws_hits),
            "exact_alnum_text_matches": len(exact_alnum_hits),
            "near_dup_5gram_ge_085": len(near_5g_hits),
            "max_char5gram_jaccard": round(max_jacc, 4),
            "hits_detail": {
                "pid_hits": pid_hits,
                "gid_hits": gid_hits,
                "exact_ws": exact_ws_hits,
                "exact_alnum": exact_alnum_hits,
                "near_5g": near_5g_hits,
            },
            "clean_zero_overlap": (
                len(pid_hits) == 0 and len(gid_hits) == 0 and len(exact_ws_hits) == 0 and len(exact_alnum_hits) == 0 and len(near_5g_hits) == 0
            ),
        }

    # Verify Track-1 internal split hygiene
    t1_eval_notes = {
        "Hard-201": "Scored with 5-fold group-isolated OOF (stage2b_oof5_scores.jsonl), 201 problems subset of 310 Track-1 pool.",
        "BeyondAIME-100": "Scored with Protocol 1 exclude-beyondaime checkpoint (stage2b_protocol1_scores.jsonl, Train!=beyondaime).",
    }

    return {
        "lora_full310_ep1_train_pool": {
            "inputs_file": str(inputs_gz),
            "n_train_problems": len(train_p_map),
            "n_train_traces": len(raw_in["i"]),
            "n_train_question_groups": len(train_gids_full),
            "matches_hard310_pids_exact": set(train_p_map.keys()) == set(hard310_pids.keys()),
        },
        "internal_track1_eval_notes": t1_eval_notes,
        "external_eval_overlap_audit": eval_audits,
        "all_external_clean_zero_overlap": all(v["clean_zero_overlap"] for v in eval_audits.values()),
    }


# ---------------------------------------------------------------------------
# Hard Gate Assessment & Report Rendering
# ---------------------------------------------------------------------------


def _evaluate_stage0_gates(report: dict[str, Any]) -> dict[str, Any]:
    """Compute strict PASS / WARNING / FAIL gate verdicts for Stage 0."""
    t01 = report["test01_risc_head_to_head"]
    t02 = report["test02_wqd_and_target_local"]
    t03 = report["test03_scaling_regime"]
    t04 = report["test04_stats_and_5seed"]
    dedup = report["dedup_audit"]

    # Gate 1: PACT vs RISC
    # Check both In-Dist LTT (best alpha in {0.05, 0.08, 0.10}) and Matched-Empirical-Risk (alpha=0.05/0.08/0.10)
    risc_wins_emp: list[str] = []
    risc_wins_ltt: list[str] = []
    for ds_name in ("Hard-201", "BeyondAIME-100", "GPQA-Diamond", "BlindDeepMath-100", "frozen200", "DS_GLM_frozen200"):
        emp_a = t01["matched_empirical_risk_coverage"][ds_name]["by_alpha"]
        for ak in ("0.05", "0.08", "0.10"):
            dc = emp_a[ak]["paired"]["PACT_1Pass_t0.5_vs_RISC_Add_FixedK4"]["delta_coverage"]
            if dc["diff_B_minus_A"] >= 0.03 and dc["p_value"] < 0.05:
                risc_wins_emp.append(f"{ds_name}@{ak}({dc['diff_B_minus_A']*100:+.1f}pp,p={dc['p_value_display']})")
        ltt_a = t01["in_dist_ltt_50_50"][ds_name]["by_alpha"]
        for ak in ("0.05", "0.08", "0.10"):
            dc = ltt_a[ak]["paired"]["PACT_1Pass_t0.5_vs_RISC_Add_FixedK4"]["delta_coverage"]
            if dc["diff_B_minus_A"] >= 0.03 and dc["p_value"] < 0.05:
                risc_wins_ltt.append(f"{ds_name}@{ak}({dc['diff_B_minus_A']*100:+.1f}pp,p={dc['p_value_display']})")

    dm_emp_010 = t01["matched_empirical_risk_coverage"]["BlindDeepMath-100"]["by_alpha"]["0.10"]["paired"]["PACT_1Pass_t0.5_vs_RISC_Add_FixedK4"]["delta_coverage"]
    has_h201 = any(x.startswith("Hard-201") for x in risc_wins_emp + risc_wins_ltt)
    has_ba100 = any(x.startswith("BeyondAIME-100") for x in risc_wins_emp + risc_wins_ltt)
    other_wins = [x for x in risc_wins_emp + risc_wins_ltt if not x.startswith(("Hard-201", "BeyondAIME-100"))]
    if has_h201 and has_ba100 and other_wins and dm_emp_010["diff_B_minus_A"] >= -0.02:
        g1_status = "PASS"
    elif has_h201 or has_ba100 or other_wins:
        g1_status = "WARNING"
    else:
        g1_status = "FAIL"

    # Gate 2: WQD & Target-Local
    wqd_res = t02["within_question_discrimination"]
    n_wqd_win_zs = sum(
        1
        for ds_name in ALL_7_DATASETS
        if wqd_res[ds_name]["paired_delta_micro_wqd"].get("p_adapt_minus_p_zs", {}).get("diff", 0.0) > 0
        and wqd_res[ds_name]["paired_delta_micro_wqd"].get("p_adapt_minus_p_zs", {}).get("p_value", 1.0) < 0.05
    )
    dm_wqd_ok = wqd_res["BlindDeepMath-100"]["paired_delta_micro_wqd"].get("p_adapt_minus_p_zs", {}).get("diff", 0.0) > 0
    rf_sets = [d for d in ALL_7_DATASETS if "RF_7B_mean" in wqd_res[d]["verifiers"]]
    n_wqd_win_rf = sum(
        1
        for d in rf_sets
        if (wqd_res[d]["verifiers"]["p_adapt"]["micro_wqd_tie_half"] or 0.0)
        >= (wqd_res[d]["verifiers"]["RF_7B_mean"]["micro_wqd_tie_half"] or 0.0)
    )
    g2_status = "PASS" if (n_wqd_win_zs >= 5 and dm_wqd_ok and n_wqd_win_rf == len(rf_sets)) else ("WARNING" if n_wqd_win_zs >= 4 else "FAIL")

    # Gate 3: BlindDeepMath autopsy & Scaling Phase Diagram
    dm_j2 = t03["per_dataset"]["BlindDeepMath-100"]["jump2_k4_to_k8"]
    h201_j2 = t03["per_dataset"]["Hard-201"]["jump2_k4_to_k8"]
    sp_r80 = t03["cross_dataset_correlations"]["spearman_jump2_netflip_vs_pact_minus_k4_dr80"]["rho"]
    g3_status = "PASS" if (dm_j2["net_flip"] <= 0.005 and h201_j2["net_flip"] >= 0.01) else "WARNING"

    # Gate 4a: 5-seed Stop-Loss verdict
    sl_sig_wins = []
    for ds_name, obj in t04["five_seed_stoploss_full_variance"].items():
        m = obj["sl_minus_5seed_mean"]
        if (m["acc"]["diff_B_minus_A"] > 0 and m["acc"]["p_value"] < 0.05) or (
            m["risk_at_80"]["diff_B_minus_A"] < 0 and m["risk_at_80"]["p_value"] < 0.05
        ):
            sl_sig_wins.append(ds_name)
    g4a_verdict = f"RETIRE_STOPLOSS_FROM_MAIN (sig_wins={len(sl_sig_wins)}/7)" if len(sl_sig_wins) == 0 else f"KEEP_SELECTIVE ({sl_sig_wins})"

    # Gate 4b: Dedup Audit
    g4b_status = "PASS" if dedup["all_external_clean_zero_overlap"] else "FAIL"

    return {
        "Gate_0_1_RISC_Head_to_Head": {
            "status": g1_status,
            "ltt_50_50_sig_wins": risc_wins_ltt,
            "matched_emp_risk_sig_wins": risc_wins_emp,
            "blind_dm100_emp_alpha010_dcov": dm_emp_010,
        },
        "Gate_0_2_WQD_and_Target_Local": {
            "status": g2_status,
            "n_datasets_p_adapt_sig_beats_p_zs_wqd": f"{n_wqd_win_zs}/7",
            "blind_dm100_wqd_beats_p_zs": dm_wqd_ok,
            "rf_datasets_p_adapt_beats_rf7b_mean_wqd": f"{n_wqd_win_rf}/{len(rf_sets)}",
        },
        "Gate_0_3_Scaling_Saturation_Law": {
            "status": g3_status,
            "hard201_jump2_net_flip": h201_j2["net_flip"],
            "blind_dm100_jump2_net_flip": dm_j2["net_flip"],
            "spearman_jump2_vs_pact_minus_k4_dr80": sp_r80,
        },
        "Gate_0_4a_5Seed_StopLoss_Audit": {
            "status": "CONFIRMED_RETIRE" if not sl_sig_wins else "MIXED",
            "verdict": g4a_verdict,
        },
        "Gate_0_4b_Leakage_Dedup_Audit": {
            "status": g4b_status,
            "all_external_clean_zero_overlap": dedup["all_external_clean_zero_overlap"],
        },
    }


def _fmt_num(val: float | None, fmt: str = ".4f", default: str = "—") -> str:
    return format(float(val), fmt) if val is not None else default


def _fmt_ci(ci: list[float] | None, scale: float = 100.0, fmt: str = ".1f") -> str:
    if ci is None:
        return "[—]"
    return f"[{format(ci[0] * scale, fmt)}, {format(ci[1] * scale, fmt)}]"


def _render_markdown(report: dict[str, Any]) -> str:
    gates = report["stage0_gates"]
    lines = [
        "# PACT Stage 0 离线红队压力测试总成绩单（0 API / 0 GPU）",
        "",
        f"- **评测口径**：`n_perms={report['n_perms']}` × 簇 Bootstrap `n_boot={report['n_boot']}`（`seed={report['seed']}`）· 总耗时 `{report['elapsed_s']}s`",
        f"- **基线保护**：`results/track2-frozen200/` 只读未改 · `0` API 费用 · `0` GPU 小时",
        "",
        "## 0. Stage 0 硬门禁总成绩单（Pass / Warning / Fail）",
        "",
        "| 门禁项目 | 判定 | 核心实测结果摘要 |",
        "| :--- | :---: | :--- |",
        f"| **Test 0.1 · 正面迎战 RISC (EMNLP 2026)** | **{gates['Gate_0_1_RISC_Head_to_Head']['status']}** | 实证等风险胜场：`{len(gates['Gate_0_1_RISC_Head_to_Head']['matched_emp_risk_sig_wins'])}`；50/50 LTT 胜场：`{len(gates['Gate_0_1_RISC_Head_to_Head']['ltt_50_50_sig_wins'])}`；BlindDM-100 `α=0.10` ΔCov=`{gates['Gate_0_1_RISC_Head_to_Head']['blind_dm100_emp_alpha010_dcov']['diff_B_minus_A']*100:+.1f}pp` (`p={gates['Gate_0_1_RISC_Head_to_Head']['blind_dm100_emp_alpha010_dcov']['p_value_display']}`) |",
        f"| **Test 0.2 · CISC 题内 WQD 与 Target-Local** | **{gates['Gate_0_2_WQD_and_Target_Local']['status']}** | `p_adapt > p_zs` (p<0.05)：`{gates['Gate_0_2_WQD_and_Target_Local']['n_datasets_p_adapt_sig_beats_p_zs_wqd']}` 集；`p_adapt ≥ RF_7B_mean`：`{gates['Gate_0_2_WQD_and_Target_Local']['rf_datasets_p_adapt_beats_rf7b_mean_wqd']}` 集 |",
        f"| **Test 0.3 · BlindDM 反例尸检与 Scaling 相图** | **{gates['Gate_0_3_Scaling_Saturation_Law']['status']}** | Hard-201 `K4→K8` NetFlip=`{gates['Gate_0_3_Scaling_Saturation_Law']['hard201_jump2_net_flip']*100:+.2f}pp` vs BlindDM-100 `{gates['Gate_0_3_Scaling_Saturation_Law']['blind_dm100_jump2_net_flip']*100:+.2f}pp`；跨集 Spearman ρ=`{gates['Gate_0_3_Scaling_Saturation_Law']['spearman_jump2_vs_pact_minus_k4_dr80']}` |",
        f"| **Test 0.4a · 5-Seed Stop-Loss 全方差判决** | **{gates['Gate_0_4a_5Seed_StopLoss_Audit']['status']}** | `{gates['Gate_0_4a_5Seed_StopLoss_Audit']['verdict']}` |",
        f"| **Test 0.4b · LoRA 训练集 vs 盲测去重审计** | **{gates['Gate_0_4b_Leakage_Dedup_Audit']['status']}** | `all_external_clean_zero_overlap = {gates['Gate_0_4b_Leakage_Dedup_Audit']['all_external_clean_zero_overlap']}`（详见 `DEDUP_AUDIT.json`） |",
        "",
        "---",
        "",
        "## 1. Test 0.1 · 正面迎战 RISC（EMNLP 2026）：Escalate-before-Abstain",
        "",
        "### 1A. 总体选择性风险基线对比（`PACT-1Pass` vs `RISC-Fixed-K4/K8`）",
        "",
        "| Dataset | PACT-1Pass t0.5 (Acc / Tok / AURC / R@80) | RISC_Add_K4 (Acc / Tok / AURC / R@80) | RISC_TPCS_K4 (Acc / Tok / AURC / R@80) | RISC_Add_K8 (Acc / Tok / AURC / R@80) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    ov = report["test01_risc_head_to_head"]["overall_selective_summary"]
    for ds_name in ALL_7_DATASETS:
        p1 = ov[ds_name]["PACT_1Pass_t0.5"]
        ra4 = ov[ds_name]["RISC_Add_FixedK4"]
        rt4 = ov[ds_name]["RISC_TPCS_FixedK4"]
        ra8 = ov[ds_name]["RISC_Add_FixedK8"]
        lines.append(
            f"| {ds_name} | {p1['acc']*100:.2f}% / {p1['avg_tok']:,.0f} / {p1['aurc']:.5f} / {p1['risk_at_coverage']['0.80']*100:.2f}% "
            f"| {ra4['acc']*100:.2f}% / {ra4['avg_tok']:,.0f} / {ra4['aurc']:.5f} / {ra4['risk_at_coverage']['0.80']*100:.2f}% "
            f"| {rt4['acc']*100:.2f}% / {rt4['avg_tok']:,.0f} / {rt4['aurc']:.5f} / {rt4['risk_at_coverage']['0.80']*100:.2f}% "
            f"| {ra8['acc']*100:.2f}% / {ra8['avg_tok']:,.0f} / {ra8['aurc']:.5f} / {ra8['risk_at_coverage']['0.80']*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "### 1B. 同分布 50/50 题组隔离 LTT（`δ=0.10`, `α=0.05 / 0.08 / 0.10`）",
            "",
            "| Dataset | α | PACT_t0.5 Cov (Risk / Ctrl% / Tok) | RISC_Add_K4 Cov (Risk / Ctrl% / Tok) | RISC_TPCS_K4 Cov (Risk / Tok) | ΔCov vs RISC_Add_K4 (95% CI, p) | ΔCov vs RISC_TPCS_K4 (p) |",
            "| :--- | :---: | :---: | :---: | :---: | :--- | :--- |",
        ]
    )
    ltt = report["test01_risc_head_to_head"]["in_dist_ltt_50_50"]
    for ds_name in ALL_7_DATASETS:
        for ak in ("0.05", "0.08", "0.10"):
            blk = ltt[ds_name]["by_alpha"][ak]
            s = blk["strategies"]
            p1, r4, t4 = s["PACT_1Pass_t0.5"], s["RISC_Add_FixedK4"], s["RISC_TPCS_FixedK4"]
            d_add = blk["paired"]["PACT_1Pass_t0.5_vs_RISC_Add_FixedK4"]["delta_coverage"]
            d_tpcs = blk["paired"]["PACT_1Pass_t0.5_vs_RISC_TPCS_FixedK4"]["delta_coverage"]
            lines.append(
                f"| {ds_name} | {ak} | {p1['mean_coverage']*100:.1f}% ({p1['mean_emp_risk']*100:.1f}% / {p1['risk_control_rate']*100:.0f}% / {p1['avg_tok']:,.0f}) "
                f"| {r4['mean_coverage']*100:.1f}% ({r4['mean_emp_risk']*100:.1f}% / {r4['risk_control_rate']*100:.0f}% / {r4['avg_tok']:,.0f}) "
                f"| {t4['mean_coverage']*100:.1f}% ({t4['mean_emp_risk']*100:.1f}% / {t4['avg_tok']:,.0f}) "
                f"| **{d_add['diff_B_minus_A']*100:+.1f}pp** [{d_add['ci_low']*100:+.1f}, {d_add['ci_high']*100:+.1f}] ({d_add['p_value_display']}) "
                f"| {d_tpcs['diff_B_minus_A']*100:+.1f}pp ({d_tpcs['p_value_display']}) |"
            )

    lines.extend(
        [
            "",
            "### 1C. 实证匹配风险最大覆盖率（Matched-Empirical-Risk Coverage, `α=0.05 / 0.08 / 0.10`）",
            "",
            "| Dataset | α | PACT_t0.5 MaxCov (Tok) | RISC_Add_K4 MaxCov (Tok) | RISC_TPCS_K4 MaxCov (Tok) | ΔCov vs RISC_Add_K4 (95% CI, p) | ΔCov vs RISC_TPCS_K4 (p) |",
            "| :--- | :---: | :---: | :---: | :---: | :--- | :--- |",
        ]
    )
    emp = report["test01_risc_head_to_head"]["matched_empirical_risk_coverage"]
    for ds_name in ALL_7_DATASETS:
        for ak in ("0.05", "0.08", "0.10"):
            blk = emp[ds_name]["by_alpha"][ak]
            s = blk["strategies"]
            p1, r4, t4 = s["PACT_1Pass_t0.5"], s["RISC_Add_FixedK4"], s["RISC_TPCS_FixedK4"]
            d_add = blk["paired"]["PACT_1Pass_t0.5_vs_RISC_Add_FixedK4"]["delta_coverage"]
            d_tpcs = blk["paired"]["PACT_1Pass_t0.5_vs_RISC_TPCS_FixedK4"]["delta_coverage"]
            lines.append(
                f"| {ds_name} | {ak} | {p1['max_coverage_at_risk']*100:.1f}% ({p1['avg_tok']:,.0f}) "
                f"| {r4['max_coverage_at_risk']*100:.1f}% ({r4['avg_tok']:,.0f}) "
                f"| {t4['max_coverage_at_risk']*100:.1f}% ({t4['avg_tok']:,.0f}) "
                f"| **{d_add['diff_B_minus_A']*100:+.1f}pp** [{d_add['ci_low']*100:+.1f}, {d_add['ci_high']*100:+.1f}] ({d_add['p_value_display']}) "
                f"| {d_tpcs['diff_B_minus_A']*100:+.1f}pp ({d_tpcs['p_value_display']}) |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Test 0.2 · CISC 题内判别力（WQD）与 Target-Local 跨生成器审计",
            "",
            "### 2A. Within-Question Discrimination (CISC Def 6.1) vs 全局 Trace AUROC",
            "",
            "| Dataset | MixedQ | `p_adapt` MicroWQD [CI] / Top1 / GlobalAUC | `p_zs` MicroWQD / GlobalAUC | `RF_7B_mean` MicroWQD / GlobalAUC | ΔWQD (`p_adapt − p_zs`, p) |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    wqd = report["test02_wqd_and_target_local"]["within_question_discrimination"]
    for ds_name in list(ALL_7_DATASETS) + ["Llama_frozen200"]:
        obj = wqd[ds_name]
        vs = obj["verifiers"]
        pa = vs["p_adapt"]
        pz = vs["p_zs"]
        rf = vs.get("RF_7B_mean")
        rf_s = f"{_fmt_num(rf['micro_wqd_tie_half'])} / {_fmt_num(rf['global_trace_auroc'])}" if rf else "—"
        dpz = obj["paired_delta_micro_wqd"].get("p_adapt_minus_p_zs")
        dpz_s = f"**{dpz['diff']:+.4f}** ({dpz['p_value_display']})" if dpz else "—"
        ci_s = _fmt_ci(pa["micro_wqd_ci95"], scale=1.0, fmt=".3f") if pa["micro_wqd_ci95"] else ""
        lines.append(
            f"| {ds_name} | {pa['n_mixed']}/{obj['n_problems']} | **{_fmt_num(pa['micro_wqd_tie_half'])}** {ci_s} / {_fmt_num(pa['within_q_top1_acc'], '.3f')} / {_fmt_num(pa['global_trace_auroc'])} "
            f"| {_fmt_num(pz['micro_wqd_tie_half'])} / {_fmt_num(pz['global_trace_auroc'])} | {rf_s} | {dpz_s} |"
        )

    lines.extend(
        [
            "",
            "### 2B. Target-Local 跨生成器切片与 Per-Generator Platt 校准对照",
            "",
            "| Dataset | Fam A (`p_adapt` Acc / AUC / WQD / Logit) | Fam B (`p_adapt` Acc / AUC / WQD / Logit) | ΔLogit (B−A) | ΔAUC (B−A) | PerGenCal ΔRisk@80% (p) / ΔAURC (p) |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    slices = report["test02_wqd_and_target_local"]["target_local_family_slices"]
    pg_ds = report["test02_wqd_and_target_local"]["per_generator_platt_control"]["datasets"]
    for ds_name in list(ALL_7_DATASETS) + ["Llama_frozen200"]:
        sl = slices[ds_name]
        fa, fb = sl["p_adapt_fam_a"], sl["p_adapt_fam_b"]
        pg = pg_ds.get(ds_name)
        if pg:
            pr = pg["paired_cal_minus_raw"]
            pg_s = f"{pr['risk_at_80']['diff_B_minus_A']*100:+.2f}pp ({pr['risk_at_80']['p_value_display']}) / {pr['aurc']['diff_B_minus_A']:+.5f} ({pr['aurc']['p_value_display']})"
        else:
            pg_s = "—"
        lines.append(
            f"| {ds_name} | {sl['fam_a_label']}: {fa['trace_acc']*100:.1f}% / {_fmt_num(fa.get('trace_auroc'), '.3f')} / {_fmt_num(fa.get('micro_wqd'), '.3f')} / {_fmt_num(fa.get('mean_logit'), '+.2f')} "
            f"| {sl['fam_b_label']}: {fb['trace_acc']*100:.1f}% / {_fmt_num(fb.get('trace_auroc'), '.3f')} / {_fmt_num(fb.get('micro_wqd'), '.3f')} / {_fmt_num(fb.get('mean_logit'), '+.2f')} "
            f"| {_fmt_num(sl['delta_mean_logit_b_minus_a'], '+.3f')} | {_fmt_num(sl['delta_trace_auroc_b_minus_a'], '+.3f')} | {pg_s} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Test 0.3 · BlindDeepMath 反例尸检与 7 集 Scaling Regime 相图",
            "",
            "### 3A. 7 集 Scaling Regime 相图（按 `Jump2: K4→K8 NetFlip` 降序）",
            "",
            "| Dataset | K2 / K4 / K8 Acc | Jump1 K2→K4 NetFlip | Jump2 K4→K8 NetFlip [CI] | Oracle 4→8 Headroom | PACT−K4 ΔTok / ΔAURC / ΔR@80 (p) | C24−K4 ΔTok / ΔR@80 |",
            "| :--- | :---: | :---: | :---: | :---: | :--- | :--- |",
        ]
    )
    for row in report["test03_scaling_regime"]["scaling_phase_diagram"]:
        ci = row["jump2_net_flip_ci95"]
        ci_s = f"[{ci[0]*100:+.1f}, {ci[1]*100:+.1f}]" if ci else ""
        lines.append(
            f"| {row['dataset']} | {row['k2_acc']*100:.1f}% / {row['k4_acc']*100:.1f}% / {row['k8_acc']*100:.1f}% "
            f"| {row['jump1_net_flip']*100:+.2f}pp | **{row['jump2_net_flip']*100:+.2f}pp** {ci_s} "
            f"| {row['oracle_headroom_4to8']*100:+.2f}pp | {row['pact_minus_k4_dtok']:+,.0f} / {row['pact_minus_k4_daurc']:+.5f} / {row['pact_minus_k4_dr80']*100:+.2f}pp ({row['pact_minus_k4_dr80_p']}) "
            f"| {row['c24_minus_k4_dtok']:+,.0f} / {row['c24_minus_k4_dr80']*100:+.2f}pp |"
        )
    corr = report["test03_scaling_regime"]["cross_dataset_correlations"]
    lines.extend(
        [
            "",
            f"- 跨集 Spearman 检验：`Jump2_NetFlip` vs `PACT−K4 ΔRisk@80%` ρ = `{corr['spearman_jump2_netflip_vs_pact_minus_k4_dr80']['rho']}` (`p={corr['spearman_jump2_netflip_vs_pact_minus_k4_dr80']['p_value']}`); "
            f"`Jump2_NetFlip` vs `PACT−K4 ΔAURC` ρ = `{corr['spearman_jump2_netflip_vs_pact_minus_k4_daurc']['rho']}` (`p={corr['spearman_jump2_netflip_vs_pact_minus_k4_daurc']['p_value']}`).",
            "",
            "---",
            "",
            "## 4. Test 0.4 · 5-Seed Stop-Loss 全方差、MECE 置信区间与 Holm-Bonferroni 校正",
            "",
            "### 4A. Stop-Loss vs 5-Seed Random Budget Control 全方差检验",
            "",
            "| Dataset | q_cond | ΔAcc vs 5-Seed Mean [CI] (p) | ΔRisk@80% vs 5-Seed Mean [CI] (p) | ΔAcc (含种子方差 p) | 单种子 p 范围 (Acc / R@80) |",
            "| :--- | :---: | :--- | :--- | :---: | :---: |",
        ]
    )
    for ds_name in ALL_7_DATASETS:
        o = report["test04_stats_and_5seed"]["five_seed_stoploss_full_variance"][ds_name]
        m = o["sl_minus_5seed_mean"]
        v = o["sl_minus_random_seed_with_seed_var"]
        pr = o["per_seed_p_range"]
        lines.append(
            f"| {ds_name} | {o['q_cond']*100:.1f}% "
            f"| {m['acc']['diff_B_minus_A']*100:+.2f}pp [{m['acc']['ci_low']*100:+.2f}, {m['acc']['ci_high']*100:+.2f}] ({m['acc']['p_value_display']}) "
            f"| {m['risk_at_80']['diff_B_minus_A']*100:+.2f}pp [{m['risk_at_80']['ci_low']*100:+.2f}, {m['risk_at_80']['ci_high']*100:+.2f}] ({m['risk_at_80']['p_value_display']}) "
            f"| {v['acc']['diff_B_minus_A']*100:+.2f}pp ({v['acc']['p_value_display']}) "
            f"| [{pr['acc'][0]:.4f}, {pr['acc'][1]:.4f}] / [{pr['risk_at_80'][0]:.4f}, {pr['risk_at_80'][1]:.4f}] |"
        )

    lines.extend(
        [
            "",
            "### 4B. MECE 错误早停与翻盘指标题组 95% 置信区间（`PACT-1Pass` vs `B_NoGate_VerVote`）",
            "",
            "| Dataset | Gated FC-ESR [CI] | ΔFC-ESR over B [CI] (p) | RecInt% [CI] | RecTrueFlip% [CI] | TrueConFIR% [CI] | ExtraTok / NetFlip |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for ds_name in ALL_7_DATASETS:
        mc = report["test04_stats_and_5seed"]["mece_cluster_ci95"][ds_name]
        ob = mc["over_B_NoGate_VerVote"]
        ci = mc["cluster_ci95"]
        ir = ob["interception_and_recovery"]
        tc = ob["true_consensus_cost"]
        db = ci["delta_fc_esr_over_B"]
        lines.append(
            f"| {ds_name} | {ob['gated_fc_esr']*100:.2f}% {_fmt_ci(ci['gated_fc_esr_ci95'], 100.0, '.2f')} "
            f"| {db['diff_B_minus_A']*100:+.2f}pp [{db['ci_low']*100:+.2f}, {db['ci_high']*100:+.2f}] ({db['p_value_display']}) "
            f"| {ir['recoverable_interception_rate']*100:.1f}% {_fmt_ci(ci['rec_interception_ci95'], 100.0, '.1f')} "
            f"| {ir['recoverable_true_flip_rate']*100:.1f}% {_fmt_ci(ci['rec_true_flip_ci95'], 100.0, '.1f')} "
            f"| {tc['false_interception_rate']*100:.1f}% {_fmt_ci(ci['true_con_false_interception_ci95'], 100.0, '.1f')} "
            f"| {ci['extra_tok_per_net_flip_over_B']} |"
        )

    lines.extend(
        [
            "",
            "### 4C. Holm-Bonferroni 多重比较校正后 p 值（`PACT_1Pass_t0.5` vs 6 核心基线族）",
            "",
            "| Dataset | 指标 | vs `A_Ungated_SC` | vs `B_NoGate` | vs `Fixed_K4` | vs `RISC_Add_K4` | vs `ESC_W2` | vs `MS_Weighted` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    holm_all = report["test04_stats_and_5seed"]["holm_bonferroni_comparators"]
    for ds_name in ("Hard-201", "BeyondAIME-100", "BlindDeepMath-100", "frozen200", "GPQA-Diamond"):
        h = holm_all[ds_name]["holm_adjusted_p"]
        for mk, mlbl in (("aurc", "AURC"), ("eaurc", "E-AURC"), ("risk_at_80", "Risk@80%")):
            hm = h[mk]
            lines.append(
                f"| {ds_name} | {mlbl} | {hm['A_Ungated_SC']:.4f} | {hm['B_NoGate_VerVote']:.4f} | {hm['Fixed_K4_p_adapt']:.4f} "
                f"| {hm['RISC_Add_FixedK4']:.4f} | {hm['ESC_W2_Hetero']:.4f} | {hm['MS_Weighted_k2+4']:.4f} |"
            )

    lines.extend(
        [
            "",
            "### 4D. 完整 LoRA 训练集（`310` 题 / `2,761` 轨）vs 外部评测集去重审计",
            "",
            "| Eval Dataset | N_eval | Scoring Checkpoint | PID Overlap | GID Overlap | Exact Text / Alnum | 5-gram ≥ 0.85 | Max 5-gram Jaccard | Clean |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for ds_name, da in report["dedup_audit"]["external_eval_overlap_audit"].items():
        lines.append(
            f"| {ds_name} | {da['n_eval_problems']} | `{da['scoring_checkpoint']}` | {da['overlap_problem_ids']} "
            f"| {da['overlap_question_group_ids']} | {da['exact_ws_text_matches']} / {da['exact_alnum_text_matches']} "
            f"| {da['near_dup_5gram_ge_085']} | {da['max_char5gram_jaccard']:.4f} | **{da['clean_zero_overlap']}** |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 0 offline red-team stress-test suite for PACT.")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    ms_w = (float(lock["modelswitch_external_weights_hard201"]["DS"]), float(lock["modelswitch_external_weights_hard201"]["Q38"]))

    print("[stage0-redteam] Loading 7+1 datasets & RF artifacts...", flush=True)
    datasets = _load_all_redteam_datasets()

    print("[stage0-redteam] Running Test 0.1 (RISC head-to-head)...", flush=True)
    t01 = _run_test01_risc_head_to_head(datasets, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[stage0-redteam] Test 0.1 done ({time.time() - t0:.1f}s)", flush=True)

    print("[stage0-redteam] Running Test 0.2 (CISC WQD & Target-Local slicing)...", flush=True)
    t02 = _run_test02_wqd_and_target_local(datasets, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[stage0-redteam] Test 0.2 done ({time.time() - t0:.1f}s)", flush=True)

    print("[stage0-redteam] Running Test 0.3 (Scaling Regime Phase Diagram & Oracle)...", flush=True)
    t03 = _run_test03_scaling_regime_and_oracle(datasets, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[stage0-redteam] Test 0.3 done ({time.time() - t0:.1f}s)", flush=True)

    print("[stage0-redteam] Running Test 0.4a (5-seed Stop-Loss, MECE CI95, Holm-Bonferroni)...", flush=True)
    t04 = _run_test04_stats_and_5seed(datasets, ms_w, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[stage0-redteam] Test 0.4a done ({time.time() - t0:.1f}s)", flush=True)

    print("[stage0-redteam] Running Test 0.4b (Training vs Eval Dedup Audit)...", flush=True)
    dedup = _run_test04_dedup_audit()

    report: dict[str, Any] = {
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 2),
        "test01_risc_head_to_head": t01,
        "test02_wqd_and_target_local": t02,
        "test03_scaling_regime": t03,
        "test04_stats_and_5seed": t04,
        "dedup_audit": dedup,
    }
    report["stage0_gates"] = _evaluate_stage0_gates(report)
    report["elapsed_s"] = round(time.time() - t0, 2)

    (OUT_DIR / "DEDUP_AUDIT.json").write_text(json.dumps(dedup, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "pact_stage0_redteam_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "PACT_STAGE0_REDTEAM_REPORT.md").write_text(_render_markdown(report), encoding="utf-8")
    print(f"[stage0-redteam] COMPLETE in {report['elapsed_s']}s -> {OUT_DIR / 'PACT_STAGE0_REDTEAM_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
