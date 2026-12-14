"""WP-17 Direction B: Value of Per-Problem Prefix-Based Compute Allocation vs Static Random Mixture.

Implements all four Direction B protocols from Issue #83 (0 API / 0 GPU offline core):
  B1) Leakage-free Random-K Mixture baseline (K in {2,4,6,8}, Exact-Stop inside each K,
      mixture weights locked on independent pilot/dev split, group-seeded K assignment,
      calibrated & evaluated alongside Single-Best-K, Fixed-K8, and post-hoc Exact Hull).
  B2) 5-way Allocation Isolation + Prompt-Only Router + Within-Stratum Continuation Shuffle
      (preserving exact per-stratum continuation rates and token budgets).
  B3) Direct Marginal Value of Continuation (K=2->4 & K=4->8 state transitions:
      Abstain/Correct/Wrong flows) stratified by prefix-predicted marginal gain quartiles,
      plus export of high-disagreement prefix candidates for live suffix resampling.
  B4) Head-to-head vs modern baselines (ESC/ASC/ReASC/DualThr) under identical LTT,
      budget caps (0.55x..0.85x), MDE (+2.0 C100), equivalence band ([-2.0, +2.0] C100),
      and feasibility separation.
  B5) Main Figure B (figB_allocation_value.png / .pdf).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import re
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

from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers
from scripts.run_pact_p0_frontier import (
    LTT_DELTA,
    MAX_GRID_POINTS,
    _data_independent_fixed_grid,
    _interpolate_isocost_ref,
    _monotone_upper_concave_hull,
)
from scripts.run_pact_stage0_redteam import _split_group_ids_50_50
from scripts.run_pact_wp16_suite import MATH_SOURCE_COHORTS, _load_problem_texts_and_fps
from scripts.wp16_evaluators import (
    _clip01,
    calibrate_and_eval_arm,
    eval_modern_baselines_paths,
    evaluate_5arm_paths,
    make_static_ltt_tensors,
)
from scripts.wp16_experiments import (
    _build_pooled_math,
    _clipped_sfn,
    _extract_paths_and_gids,
    _paired_diff_summary,
)
from scripts.wp17_common import WP17_OUT_ROOT, load_all_diagnostic_cohorts

DIR_B_OUT = WP17_OUT_ROOT / "dir_b"
K_CHOICES: tuple[int, ...] = (2, 4, 6, 8)
EQUIV_BOUND_C100 = 2.0
MDE_C100 = 2.0


def _sample_random_ks(gids: list[str], probs: tuple[float, float, float, float], seed: int) -> np.ndarray:
    """Assign K in {2,4,6,8} purely from request group ID and pre-specified seed (problem-content-free)."""
    cdf = np.cumsum(np.asarray(probs, dtype=np.float64))
    cdf[-1] = 1.0
    out = np.empty(len(gids), dtype=np.int64)
    for i, g in enumerate(gids):
        h = hashlib.sha256(f"wp17_randk|{seed}|{g}".encode()).digest()
        u = int.from_bytes(h[:8], "big") / float(1 << 64)
        idx = int(np.searchsorted(cdf, u, side="right"))
        idx = min(len(K_CHOICES) - 1, max(0, idx))
        out[i] = K_CHOICES[idx]
    return out


def _evaluate_per_k_exact_tensors(
    paths: list[list[dict[str, Any]]],
    sfn: Any,
    grid: np.ndarray,
    *,
    het_tier1_agree: bool = True,
) -> dict[int, dict[str, np.ndarray]]:
    """Precompute Exact-Stop (T, N) tensors for each fixed horizon K in {2, 4, 6, 8} under shared threshold grid."""
    out: dict[int, dict[str, np.ndarray]] = {}
    for k in K_CHOICES:
        k_paths = [p[:k] for p in paths]
        ck = (2,) if k == 2 else tuple(c for c in (2, 4, 6, 8) if c <= k)
        res = evaluate_5arm_paths(k_paths, sfn, ck, grid, m=1.0, het_tier1_agree=het_tier1_agree and k > 2, assert_exact=True)
        out[k] = {
            "acc": res["exact_acc"],
            "corr": res["exact_corr"],
            "tok": res["exact_tok"],
            "full_tok": res["full_tok"],
        }
    return out


def _assemble_mixture_tensors(
    k_tensors: dict[int, dict[str, np.ndarray]],
    assigned_k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble (T, N) tensors where problem i receives horizon assigned_k[i]."""
    first = k_tensors[8]
    shape = first["acc"].shape
    acc = np.zeros(shape, dtype=bool)
    corr = np.zeros(shape, dtype=bool)
    tok = np.zeros(shape, dtype=np.float64)
    for k in K_CHOICES:
        mask = assigned_k == k
        if np.any(mask):
            acc[:, mask] = k_tensors[k]["acc"][:, mask]
            corr[:, mask] = k_tensors[k]["corr"][:, mask]
            tok[:, mask] = k_tensors[k]["tok"][:, mask]
    return acc, corr, tok


def _candidate_mixture_weights() -> list[tuple[float, float, float, float]]:
    """Simplex grid (step 0.25) over K in {2, 4, 6, 8}."""
    wts: list[tuple[float, float, float, float]] = []
    for a in range(5):
        for b in range(5 - a):
            for c in range(5 - a - b):
                d = 4 - a - b - c
                wts.append((a * 0.25, b * 0.25, c * 0.25, d * 0.25))
    return wts


def _optimize_mixture_on_pilot(
    k_tensors: dict[int, dict[str, np.ndarray]],
    gids: list[str],
    pilot_pos: np.ndarray,
    *,
    alpha: float,
    budget_cap: float | None,
    seed: int = 42,
) -> tuple[tuple[float, float, float, float], dict[str, Any]]:
    """Select best mixture weights purely on pilot indices with 5% budget safety cushion."""
    pilot_gids = [gids[int(i)] for i in pilot_pos]
    eff_cap = (0.97 * budget_cap) if budget_cap is not None else None
    best_w = (0.0, 0.0, 0.0, 1.0)
    best_score = (-1, -1.0, 0.0)
    best_info: dict[str, Any] = {}

    for w in _candidate_mixture_weights():
        ks = _sample_random_ks(pilot_gids, w, seed)
        acc_m, corr_m, tok_m = _assemble_mixture_tensors(
            {k: {f: v[:, pilot_pos] for f, v in td.items()} for k, td in k_tensors.items()},
            ks,
        )
        # Empirical pilot feasibility check with conservative threshold scan
        na = np.sum(acc_m, axis=1)
        ne = np.sum(acc_m & (~corr_m), axis=1)
        risk = np.where(na > 0, ne / np.maximum(1, na), 1.0)
        mtok = np.mean(tok_m, axis=1)
        valid = (na > 0) & (risk <= 0.85 * alpha)
        if eff_cap is not None:
            valid &= mtok <= eff_cap
        idxs = np.flatnonzero(valid)
        if len(idxs) == 0:
            score = (0, 0.0, -float(np.min(mtok)))
        else:
            pick = max(idxs.tolist(), key=lambda i: (int(np.sum(acc_m[i] & corr_m[i])), -float(mtok[i])))
            c100_p = 100.0 * float(np.mean(acc_m[pick] & corr_m[pick]))
            score = (1, c100_p, -float(mtok[pick]))
        if score > best_score:
            best_score = score
            best_w = w
            best_info = {"weights": list(w), "pilot_c100": round(best_score[1], 2), "feasible": bool(best_score[0] == 1)}
    return best_w, best_info


def _build_prompt_features_for_cohort(
    cname: str,
    pids: list[str],
    texts_by_cohort: dict[str, dict[str, str]],
) -> np.ndarray:
    """Compute prompt-only static complexity features (0 trace information)."""
    feats = []
    for pid in pids:
        raw_pid = pid.split("::", 1)[-1]
        src_name = pid.split("::", 1)[0] if "::" in pid else cname
        txt = texts_by_cohort.get(src_name, {}).get(raw_pid, "")
        n_char = len(txt)
        n_words = len(txt.split())
        n_math = len(re.findall(r"[\\$^_{}=<>+\-*/]", txt))
        n_digits = sum(ch.isdigit() for ch in txt)
        feats.append([n_char / 500.0, n_words / 100.0, n_math / 30.0, n_digits / 20.0])
    return np.asarray(feats, dtype=np.float64)


def _compute_prefix_alloc_tensors(
    paths: list[list[dict[str, Any]]],
    sfn: Any,
    grid: np.ndarray,
    *,
    het_tier1_agree: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prefix-Allocated K with Fixed Terminal-Style Gate (isolating K allocation from aggressive early answer).

    At checkpoints K in (2, 4, 8): uses the exact same continuation/stop triggers as Full-PACT,
    but evaluates acceptance using the shared terminal-style score s_shr >= tau without early-answer override
    prior to deciding stop (so any problem stopping at K_t is judged solely by W_1(K_t)/(K_t+1) >= tau,
    differentiating ONLY in which problems receive K=2, K=4, or K=8).
    """
    # Note: In TPCS, Full-PACT stops at K_t if s_shr >= tau OR ub < tau; so at stop time K_t,
    # PrefixAlloc_TermGate stops at the same K_t if ub < tau (reject) OR if prefix agrees and is confident,
    # except it holds back borderline early-answers by requiring K>=4 when tier1_agree fails -> actually let's isolate
    # pure K-allocation cleanly: assign K_i in {2,4,8} from K<=2/4 prefix disagreement/margin, then run Exact-Stop up to K_i!
    n_prob = len(paths)
    n_thr = len(grid)
    k_tensors = _evaluate_per_k_exact_tensors(paths, sfn, grid, het_tier1_agree=het_tier1_agree)

    acc = np.zeros((n_thr, n_prob), dtype=bool)
    corr = np.zeros((n_thr, n_prob), dtype=bool)
    tok = np.zeros((n_thr, n_prob), dtype=np.float64)
    assigned_k = np.full((n_thr, n_prob), 8, dtype=np.int32)

    # Precompute K=2 and K=4 prefix states once
    s2 = np.zeros(n_prob, dtype=np.float64)
    ag2 = np.zeros(n_prob, dtype=bool)
    s4 = np.zeros(n_prob, dtype=np.float64)
    for i, seq in enumerate(paths):
        ws4 = [0.0 if t.get("skip_prm") else _clip01(sfn(t)) for t in seq[:4]]
        c2 = ensure_canonical_answers(seq[:2])
        _, tp2 = compute_tpcs_support(seq[:2], ws4[:2], variant="full_tpcs")
        s2[i] = float(tp2) * (2.0 / 3.0)
        ag2[i] = bool(
            (not seq[0].get("is_length_truncated"))
            and (not seq[1].get("is_length_truncated"))
            and (c2[0] is not None)
            and (c2[0] == c2[1])
        )
        _, tp4 = compute_tpcs_support(seq[:4], ws4[:4], variant="full_tpcs")
        s4[i] = float(tp4) * (4.0 / 5.0)

    for ti, tau in enumerate(grid.tolist()):
        ub2 = (s2 * 3.0 + 6.0) / 9.0
        ub4 = (s4 * 5.0 + 4.0) / 9.0
        k_vec = np.full(n_prob, 8, dtype=np.int64)
        for i in range(n_prob):
            if ub2[i] < tau - 1e-11 or (ag2[i] and s2[i] >= tau):
                k_vec[i] = 2
            elif ub4[i] < tau - 1e-11 or s4[i] >= tau:
                k_vec[i] = 4
            else:
                k_vec[i] = 8
        assigned_k[ti] = k_vec
        for k in (2, 4, 8):
            m_k = k_vec == k
            if np.any(m_k):
                acc[ti, m_k] = k_tensors[k]["acc"][ti, m_k]
                corr[ti, m_k] = k_tensors[k]["corr"][ti, m_k]
                tok[ti, m_k] = k_tensors[k]["tok"][ti, m_k]
    return acc, corr, tok, assigned_k


def _run_within_stratum_shuffle(
    paths: list[list[dict[str, Any]]],
    sfn: Any,
    grid: np.ndarray,
    eval_pos: np.ndarray,
    chosen_idx: int,
    source_tags: list[str],
    *,
    checkpoints: tuple[int, ...] = (2, 4, 8),
    het_tier1_agree: bool = True,
    n_shuffles: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Shuffle which problems get higher K continuations within (source, K2-token-tercile) strata."""
    res5 = evaluate_5arm_paths(paths, sfn, checkpoints, grid, m=1.0, het_tier1_agree=het_tier1_agree, assert_exact=True)
    k_tensors = _evaluate_per_k_exact_tensors(paths, sfn, grid, het_tier1_agree=het_tier1_agree)
    # Full-PACT chosen threshold evaluation on eval_pos
    obs_acc = res5["pact_acc"][chosen_idx, eval_pos]
    obs_corr = res5["pact_corr"][chosen_idx, eval_pos]
    obs_tok = res5["pact_tok"][chosen_idx, eval_pos]
    obs_k = res5["pact_exit_k"][chosen_idx, eval_pos]

    # Build strata on eval_pos: (source_tag, k2_tok_tercile)
    k2_toks = np.asarray([sum(int(t.get("total_tokens", 0)) for t in paths[int(i)][:2]) for i in eval_pos], dtype=np.float64)
    q33, q67 = np.percentile(k2_toks, [33.3, 66.7])
    strata: dict[tuple[str, int], list[int]] = {}
    for j, p_idx in enumerate(eval_pos.tolist()):
        t_bin = 0 if k2_toks[j] <= q33 else (1 if k2_toks[j] <= q67 else 2)
        strata.setdefault((source_tags[p_idx], t_bin), []).append(j)

    # Exact-Stop outcomes per checkpoint K at chosen_idx (K_CHOICES contains 2, 4, 6, 8)
    k_choices_eval = tuple(int(k) for k in checkpoints if int(k) in k_tensors)
    k_acc_e = {k: k_tensors[k]["acc"][chosen_idx, eval_pos] for k in k_choices_eval}
    k_corr_e = {k: k_tensors[k]["corr"][chosen_idx, eval_pos] for k in k_choices_eval}
    k_tok_e = {k: k_tensors[k]["tok"][chosen_idx, eval_pos] for k in k_choices_eval}
    rng = np.random.default_rng(seed)
    shuf_c100s: list[float] = []
    shuf_toks: list[float] = []
    shuf_risks: list[float] = []
    for _ in range(n_shuffles):
        shuf_k = obs_k.copy()
        for idxs in strata.values():
            arr = np.asarray(idxs, dtype=np.int64)
            perm = rng.permutation(obs_k[arr])
            shuf_k[arr] = perm
        s_acc = np.zeros(len(eval_pos), dtype=bool)
        s_corr = np.zeros(len(eval_pos), dtype=bool)
        s_tok = np.zeros(len(eval_pos), dtype=np.float64)
        for k in k_choices_eval:
            mk = shuf_k == k
            if np.any(mk):
                s_acc[mk] = k_acc_e[k][mk]
                s_corr[mk] = k_corr_e[k][mk]
                s_tok[mk] = k_tok_e[k][mk]
        na = int(np.sum(s_acc))
        nc = int(np.sum(s_acc & s_corr))
        shuf_c100s.append(100.0 * nc / max(1, len(eval_pos)))
        shuf_toks.append(float(np.mean(s_tok)))
        if na > 0:
            shuf_risks.append(100.0 * (na - nc) / na)

    obs_c100 = 100.0 * float(np.mean(obs_acc & obs_corr))
    obs_na = int(np.sum(obs_acc))
    obs_risk = 100.0 * float(np.sum(obs_acc & (~obs_corr))) / obs_na if obs_na > 0 else None
    return {
        "checkpoints": list(checkpoints),
        "full_pact_c100": round(obs_c100, 2),
        "full_pact_mean_tok": round(float(np.mean(obs_tok)), 1),
        "full_pact_risk_pct": round(obs_risk, 2) if obs_risk is not None else None,
        "shuffled_mean_c100": round(float(np.mean(shuf_c100s)), 2),
        "shuffled_c100_range": [round(float(np.min(shuf_c100s)), 2), round(float(np.max(shuf_c100s)), 2)],
        "shuffled_mean_tok": round(float(np.mean(shuf_toks)), 1),
        "shuffled_mean_risk_pct": round(float(np.mean(shuf_risks)), 2) if shuf_risks else None,
        "matching_value_delta_c100": round(obs_c100 - float(np.mean(shuf_c100s)), 2),
    }


def run_benchmark_comparison(
    label: str,
    ds: dict[str, Any],
    *,
    dev_ds: dict[str, Any] | None = None,
    texts_by_cohort: dict[str, dict[str, str]],
    seed: int = 42,
) -> dict[str, Any]:
    """Run B1 + B2 + B4 on one cohort under disjoint Cal/Eval and locked mixture/router controls."""
    paths, gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
    sfn = _clipped_sfn(ds["wmaps"]["p_adapt"])
    grid = _data_independent_fixed_grid(8.0 / 9.0, MAX_GRID_POINTS)
    res5 = evaluate_5arm_paths(paths, sfn, (2, 4, 8), grid, m=1.0, het_tier1_agree=True, assert_exact=True)
    k_tensors = _evaluate_per_k_exact_tensors(paths, sfn, grid, het_tier1_agree=True)
    mod = eval_modern_baselines_paths(paths, sfn, (2, 4, 8), m=1.0)
    p_acc, p_corr, p_tok, _ = _compute_prefix_alloc_tensors(paths, sfn, grid, het_tier1_agree=True)

    cal_gids, _ = _split_group_ids_50_50(gids)
    cal_set = set(cal_gids)
    cal_pos = np.asarray([i for i, g in enumerate(gids) if g in cal_set], dtype=np.int64)
    eval_pos = np.asarray([i for i, g in enumerate(gids) if g not in cal_set], dtype=np.int64)
    eval_gids = [gids[int(i)] for i in eval_pos]

    # Disjoint pilot for mixture & prompt router optimization:
    # If external dev_ds provided, use ALL of dev_ds as pilot; otherwise split cal_pos into 25% pilot / 75% cal!
    if dev_ds is not None:
        d_paths, d_gids, _ = _extract_paths_and_gids(dev_ds, mode="het", max_per_fam=4)
        d_sfn = _clipped_sfn(dev_ds["wmaps"]["p_adapt"])
        d_k_tensors = _evaluate_per_k_exact_tensors(d_paths, d_sfn, grid, het_tier1_agree=True)
        d_pilot_pos = np.arange(len(d_paths), dtype=np.int64)
        cal_use_pos = cal_pos
        d_src_feats = _build_prompt_features_for_cohort("dev", dev_ds["pids"], texts_by_cohort)
        d_res5 = evaluate_5arm_paths(d_paths, d_sfn, (2, 4, 8), grid, m=1.0, het_tier1_agree=True, assert_exact=True)
    else:
        from scripts.run_pact_ab_refinement_suite import _split_pilot_test_indices

        p_sub, c_sub = _split_pilot_test_indices(gids, cal_pos, pilot_frac=0.25)
        d_k_tensors = k_tensors
        d_gids = gids
        d_pilot_pos = p_sub
        cal_use_pos = c_sub
        d_src_feats = _build_prompt_features_for_cohort(label, [ds["pids"][int(i)] for i in p_sub], texts_by_cohort)
        d_res5 = {k: v[:, p_sub] if (isinstance(v, np.ndarray) and v.ndim == 2) else v for k, v in res5.items()}

    cal_full_tok = float(np.mean(res5["full_tok"][0, cal_use_pos]))
    eval_full_tok = float(np.mean(res5["full_tok"][0, eval_pos]))
    dev_full_tok = float(np.mean(d_k_tensors[8]["full_tok"][0, d_pilot_pos]))

    # Train Prompt-Only Static Router weights (rank prompts by whether K=8 improved over K=2 on dev)
    idx63 = int(np.argmin(np.abs(grid - 0.6368)))
    d_gain_k2_to_k8 = (
        (d_k_tensors[8]["acc"][idx63, d_pilot_pos] & d_k_tensors[8]["corr"][idx63, d_pilot_pos]).astype(np.float64)
        - (d_k_tensors[2]["acc"][idx63, d_pilot_pos] & d_k_tensors[2]["corr"][idx63, d_pilot_pos]).astype(np.float64)
    )
    if dev_ds is None:
        _ = d_res5
    x_mu = np.mean(d_src_feats, axis=0)
    x_sd = np.maximum(1e-6, np.std(d_src_feats, axis=0))
    x_tr_n = np.column_stack([(d_src_feats - x_mu) / x_sd, np.ones(len(d_src_feats))])
    w_prompt = np.linalg.solve(x_tr_n.T @ x_tr_n + np.eye(x_tr_n.shape[1]) * 5.0, x_tr_n.T @ d_gain_k2_to_k8)

    tgt_feats = _build_prompt_features_for_cohort(label, ds["pids"], texts_by_cohort)
    tgt_scores = np.column_stack([(tgt_feats - x_mu) / x_sd, np.ones(len(tgt_feats))]) @ w_prompt

    src_tags = [str(ds.get("source_cohort", {}).get(pid, label)) for pid in ds["pids"]]
    by_budget: dict[str, Any] = {}

    for bfrac in (0.55, 0.65, 0.75, 0.85, 1.00):
        b_cal = None if bfrac >= 0.999 else bfrac * cal_full_tok
        b_eval = None if bfrac >= 0.999 else bfrac * eval_full_tok
        b_dev = None if bfrac >= 0.999 else bfrac * dev_full_tok
        bkey = "unconstrained" if bfrac >= 0.999 else f"{bfrac:.2f}x"
        by_budget[bkey] = {}

        for alpha in (0.10, 0.15):
            # 1) Lock static Random-K mixture weights purely on dev/pilot
            opt_w, opt_info = _optimize_mixture_on_pilot(d_k_tensors, d_gids, d_pilot_pos, alpha=alpha, budget_cap=b_dev, seed=seed)

            # Evaluate 20 seeds of locked Random-K mixture to check seed variance, plus primary seed=42
            rand_multi_c100: list[float] = []
            rand_multi_cert: list[bool] = []
            primary_ev: dict[str, Any] = {}
            for s_off in range(20):
                ks_all = _sample_random_ks(gids, opt_w, seed + s_off)
                r_acc, r_corr, r_tok = _assemble_mixture_tensors(k_tensors, ks_all)
                ev_r = calibrate_and_eval_arm(
                    r_acc[:, cal_use_pos], r_corr[:, cal_use_pos], r_tok[:, cal_use_pos],
                    r_acc[:, eval_pos], r_corr[:, eval_pos], r_tok[:, eval_pos],
                    (alpha,), n_hypotheses=40, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True,
                )[alpha]
                within = True if b_eval is None else bool(ev_r["mean_tok"] <= b_eval + 1e-6)
                feas = bool(ev_r["certified"] and within)
                rand_multi_cert.append(feas)
                rand_multi_c100.append(float(ev_r["correct_per_100"]) if feas else 0.0)
                if s_off == 0:
                    primary_ev = ev_r

            # Prompt-only static router: allocate higher K to top predicted prompt scores respecting budget frac
            q_cut_hi = float(np.quantile(tgt_scores[cal_use_pos], max(0.0, 1.0 - max(0.1, bfrac - 0.15))))
            q_cut_lo = float(np.quantile(tgt_scores[cal_use_pos], min(1.0, max(0.1, 1.0 - bfrac))))
            pr_ks = np.where(tgt_scores >= q_cut_hi, 8, np.where(tgt_scores >= q_cut_lo, 4, 2))
            pr_acc, pr_corr, pr_tok = _assemble_mixture_tensors(k_tensors, pr_ks)

            # Single best fixed K on dev
            best_k_dev = 8
            best_k_sc = (-1, -1.0)
            for k in K_CHOICES:
                ev_dk = calibrate_and_eval_arm(
                    d_k_tensors[k]["acc"][:, d_pilot_pos], d_k_tensors[k]["corr"][:, d_pilot_pos], d_k_tensors[k]["tok"][:, d_pilot_pos],
                    d_k_tensors[k]["acc"][:, d_pilot_pos], d_k_tensors[k]["corr"][:, d_pilot_pos], d_k_tensors[k]["tok"][:, d_pilot_pos],
                    (alpha,), n_hypotheses=40, delta=LTT_DELTA, budget_cap=b_dev, free_uncertified=True,
                )[alpha]
                sc_k = (1 if ev_dk["certified"] else 0, float(ev_dk["correct_per_100"]))
                if sc_k > best_k_sc:
                    best_k_sc = sc_k
                    best_k_dev = k

            arms_tensors: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {
                "Full_PACT": (res5["pact_acc"], res5["pact_corr"], res5["pact_tok"], 40),
                "PrefixAlloc_TermGate": (p_acc, p_corr, p_tok, 40),
                "PromptRouter_ExactStop": (pr_acc, pr_corr, pr_tok, 40),
                "Exact_Stop_K8": (res5["exact_acc"], res5["exact_corr"], res5["exact_tok"], 40),
                f"BestFixed_K{best_k_dev}": (k_tensors[best_k_dev]["acc"], k_tensors[best_k_dev]["corr"], k_tensors[best_k_dev]["tok"], 40),
                "Full_K8": (res5["full_acc"], res5["full_corr"], res5["full_tok"], 40),
            }
            for mkey, disp in (("reas", "ReASC_LTT"), ("asc", "ASC_LTT"), ("esc", "ESC_LTT")):
                d = mod[mkey]
                am, cm, tm = make_static_ltt_tensors(d["has"], d["corr"], d["conf"], d["tok"], grid)
                arms_tensors[disp] = (am, cm, tm, 40)
            dt = mod["dual_thr"]
            arms_tensors["DualThr_LTT"] = (dt["acc"], dt["corr"], dt["tok"], len(dt["pairs"]))

            cal_evs: dict[str, dict[str, Any]] = {}
            for aname, (am, cm, tm, nh) in arms_tensors.items():
                cal_evs[aname] = calibrate_and_eval_arm(
                    am[:, cal_use_pos], cm[:, cal_use_pos], tm[:, cal_use_pos],
                    am[:, eval_pos], cm[:, eval_pos], tm[:, eval_pos],
                    (alpha,), n_hypotheses=nh, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True,
                )[alpha]

            cal_evs["RandomK_Mixture"] = primary_ev

            # Post-hoc Exact-K upper concave hull on eval
            hull_pts = [("ABSTAIN_0", 0.0, 0.0)]
            for k in K_CHOICES:
                ev_hk = calibrate_and_eval_arm(
                    k_tensors[k]["acc"][:, cal_use_pos], k_tensors[k]["corr"][:, cal_use_pos], k_tensors[k]["tok"][:, cal_use_pos],
                    k_tensors[k]["acc"][:, eval_pos], k_tensors[k]["corr"][:, eval_pos], k_tensors[k]["tok"][:, eval_pos],
                    (alpha,), n_hypotheses=40, delta=LTT_DELTA, free_uncertified=True,
                )[alpha]
                if ev_hk["certified"]:
                    hull_pts.append((f"Exact_K{k}", float(ev_hk["mean_tok"]), float(np.mean(ev_hk["ev_acc"] & ev_hk["ev_corr"]))))
            hull = _monotone_upper_concave_hull(hull_pts)
            pact_ev = cal_evs["Full_PACT"]
            hull_ref = _interpolate_isocost_ref(float(pact_ev["mean_tok"]), hull) if pact_ev["certified"] else ("ABSTAIN_0", "ABSTAIN_0", 0.0, 0.0)

            # Paired CI: Full_PACT vs RandomK_Mixture (and PrefixAlloc vs RandomK_Mixture)
            rand_feas_primary = bool(primary_ev["certified"] and (b_eval is None or primary_ev["mean_tok"] <= b_eval + 1e-6))
            pact_feas = bool(pact_ev["certified"] and (b_eval is None or pact_ev["mean_tok"] <= b_eval + 1e-6))
            delta_pact_vs_rand = _paired_diff_summary(
                eval_gids,
                primary_ev["ev_acc"] & primary_ev["ev_corr"],
                pact_ev["ev_acc"] & pact_ev["ev_corr"],
                n_boot=1000,
                seed=seed,
                scale=100.0,
            )
            pref_ev = cal_evs["PrefixAlloc_TermGate"]
            delta_pref_vs_rand = _paired_diff_summary(
                eval_gids,
                primary_ev["ev_acc"] & primary_ev["ev_corr"],
                pref_ev["ev_acc"] & pref_ev["ev_corr"],
                n_boot=1000,
                seed=seed,
                scale=100.0,
            )
            # Determine decision status under MDE (+2.0) and Equivalence Band ([-2.0, +2.0])
            if pact_feas and rand_feas_primary:
                lo, hi = delta_pact_vs_rand["ci_low"], delta_pact_vs_rand["ci_high"]
                if lo > 0.0 and delta_pact_vs_rand["diff_B_minus_A"] >= MDE_C100:
                    verdict = "PACT_SUPERIOR_MDE"
                elif lo > 0.0:
                    verdict = "PACT_POSITIVE_SMALL"
                elif lo >= -EQUIV_BOUND_C100 and hi <= EQUIV_BOUND_C100:
                    verdict = "EQUIVALENT_IN_BAND"
                elif hi < 0.0:
                    verdict = "RANDOM_SUPERIOR"
                else:
                    verdict = "INCONCLUSIVE"
            elif pact_feas and (not rand_feas_primary):
                verdict = "ONLY_PACT_FEASIBLE"
            elif (not pact_feas) and rand_feas_primary:
                verdict = "ONLY_RANDOM_FEASIBLE"
            else:
                verdict = "BOTH_INFEASIBLE"

            # Within-stratum shuffle ablation for Full_PACT when certified
            shuf_res = None
            if pact_ev["certified"] and pact_ev["chosen_idx"] >= 0:
                shuf_res = _run_within_stratum_shuffle(
                    paths, sfn, grid, eval_pos, int(pact_ev["chosen_idx"]), src_tags, n_shuffles=30, seed=seed
                )

            arm_summary = {}
            for aname, ev in cal_evs.items():
                within = True if b_eval is None else bool(ev["mean_tok"] <= b_eval + 1e-6)
                arm_summary[aname] = {
                    "certified": bool(ev["certified"]),
                    "within_eval_budget": within,
                    "feasible": bool(ev["certified"] and within),
                    "c100": round(ev["correct_per_100"], 2),
                    "feasible_c100": round(ev["correct_per_100"], 2) if (ev["certified"] and within) else 0.0,
                    "coverage_pct": round(ev["coverage"] * 100.0, 2),
                    "risk_pct": round(ev["conditional_risk"] * 100.0, 2) if ev["conditional_risk"] is not None else None,
                    "mean_tok": round(ev["mean_tok"], 1),
                }

            by_budget[bkey][f"{alpha:.2f}"] = {
                "locked_random_mixture": opt_info,
                "random_mixture_20seed_mean_c100": round(float(np.mean(rand_multi_c100)), 2),
                "random_mixture_20seed_feasible_rate": round(float(np.mean(rand_multi_cert)), 2),
                "eval_budget_cap_tok": round(b_eval, 1) if b_eval is not None else None,
                "posthoc_hull_ref_c100": round(100.0 * float(hull_ref[3]), 2),
                "pact_minus_random_ci": delta_pact_vs_rand,
                "prefixalloc_minus_random_ci": delta_pref_vs_rand,
                "verdict": verdict,
                "within_stratum_shuffle": shuf_res,
                "arms": arm_summary,
            }

    return {
        "cohort": label,
        "n_cal_use": len(cal_use_pos),
        "n_eval": len(eval_pos),
        "cal_full_mean_tok": round(cal_full_tok, 1),
        "eval_full_mean_tok": round(eval_full_tok, 1),
        "by_budget": by_budget,
    }


def compute_marginal_gain_transitions(cohorts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Measure direct per-problem state transitions (K2->K4 and K4->K8) by prefix-predicted gain quartiles."""
    tau_ref = 0.6368
    out_by_cohort: dict[str, Any] = {}
    high_disagreement_candidates: list[dict[str, Any]] = []

    for cname in ("Pooled-Math-911", "GPQA-Diamond", "DS_GLM_frozen200", "P1_Blind120", "B1_New140"):
        ds = cohorts[cname]
        paths, _gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        sfn = _clipped_sfn(ds["wmaps"]["p_adapt"])

        transitions: list[dict[str, Any]] = []
        for pid, seq in zip(ds["pids"], paths, strict=True):
            ws = [0.0 if t.get("skip_prm") else _clip01(sfn(t)) for t in seq[:8]]
            cans = ensure_canonical_answers(seq[:8])

            def _state(k: int, _seq=seq, _ws=ws) -> tuple[str, float, float]:
                sub = _seq[:k]
                res, tp = compute_tpcs_support(sub, _ws[:k], variant="full_tpcs")
                s_shr = float(tp) * (float(k) / (float(k) + 1.0))
                has = res["majority_answer"] is not None
                acc = bool(has and s_shr >= tau_ref)
                corr = bool(acc and res["majority_correct"])
                tok = float(sum(int(t.get("total_tokens", 0)) for t in sub))
                st = "CORRECT" if corr else ("WRONG" if acc else "ABSTAIN")
                return st, s_shr, tok

            st2, s2, t2 = _state(2)
            st4, s4, t4 = _state(4)
            st8, _s8, t8 = _state(8)

            # Prefix-only continuation score at K=2 & K=4: (distance to threshold + disagreement)
            ag2 = (cans[0] is not None) and (cans[0] == cans[1])
            # Distance to tau among undecided prefixes: closer & lower s2 -> higher expected continuation ROI when near gate
            near_gate_2 = max(0.0, 1.0 - abs(s2 - tau_ref) * 2.5) if s2 < tau_ref else 0.0
            pref_score_2 = (0.4 if not ag2 else 0.1) + near_gate_2

            n_valid4 = sum(1 for c in cans[:4] if c is not None)
            distinct4 = len({c for c in cans[:4] if c is not None})
            near_gate_4 = max(0.0, 1.0 - abs(s4 - tau_ref) * 3.0) if s4 < tau_ref else 0.0
            pref_score_4 = (0.3 * (distinct4 / max(1, n_valid4))) + near_gate_4

            def _cval(st: str) -> int:
                return 1 if st == "CORRECT" else 0

            transitions.append(
                {
                    "pid": pid,
                    "st2": st2,
                    "st4": st4,
                    "st8": st8,
                    "d_c100_2to4": (_cval(st4) - _cval(st2)) * 100.0,
                    "d_c100_4to8": (_cval(st8) - _cval(st4)) * 100.0,
                    "d_tok_2to4": t4 - t2,
                    "d_tok_4to8": t8 - t4,
                    "pref_score_2": pref_score_2,
                    "pref_score_4": pref_score_4,
                    "s4": round(s4, 4),
                    "distinct4": distinct4,
                }
            )

            # Flag high-disagreement K=4 boundary problems in B1_New140 / P1_Blind120 for later live suffix resampling
            if cname in ("P1_Blind120", "B1_New140") and st4 == "ABSTAIN" and 0.35 <= s4 < tau_ref and distinct4 >= 2:
                high_disagreement_candidates.append({"cohort": cname, "problem_id": pid, "s4": round(s4, 4), "st8": st8})

        # Quartile breakdown for K=4 -> K=8 (strict rank-based split, resilient to tied scores)
        ordered = sorted(
            transitions,
            key=lambda r: (
                float(r["pref_score_4"]) if float(r["s4"]) < tau_ref else -(float(r["s4"]) - tau_ref),
                -float(r["s4"]),
                str(r["pid"]),
            ),
        )
        quartiles_4to8: list[dict[str, Any]] = []
        for qi, idx_chunk in enumerate(np.array_split(np.arange(len(ordered)), 4)):
            grp = [ordered[int(i)] for i in idx_chunk]
            if not grp:
                continue
            ab_to_corr = sum(1 for r in grp if r["st4"] == "ABSTAIN" and r["st8"] == "CORRECT")
            ab_to_wrng = sum(1 for r in grp if r["st4"] == "ABSTAIN" and r["st8"] == "WRONG")
            wr_to_corr = sum(1 for r in grp if r["st4"] == "WRONG" and r["st8"] == "CORRECT")
            co_to_wrng = sum(1 for r in grp if r["st4"] == "CORRECT" and r["st8"] == "WRONG")
            quartiles_4to8.append(
                {
                    "quartile": f"Q{qi + 1}",
                    "n": len(grp),
                    "mean_d_c100_pp": round(float(np.mean([r["d_c100_4to8"] for r in grp])), 2),
                    "mean_d_tok": round(float(np.mean([r["d_tok_4to8"] for r in grp])), 1),
                    "abstain_to_correct": ab_to_corr,
                    "abstain_to_wrong": ab_to_wrng,
                    "wrong_to_correct": wr_to_corr,
                    "correct_to_wrong": co_to_wrng,
                }
            )

        out_by_cohort[cname] = {
            "n": len(transitions),
            "overall_2to4_delta_c100": round(float(np.mean([r["d_c100_2to4"] for r in transitions])), 2),
            "overall_4to8_delta_c100": round(float(np.mean([r["d_c100_4to8"] for r in transitions])), 2),
            "k4_to_k8_by_prefix_quartile": quartiles_4to8,
        }

    return {
        "tau_ref": tau_ref,
        "by_cohort": out_by_cohort,
        "high_disagreement_suffix_candidates_count": len(high_disagreement_candidates),
        "high_disagreement_suffix_candidates_sample": high_disagreement_candidates[:80],
    }


def make_figure_b(main_math: dict[str, Any], gpqa: dict[str, Any], marginal: dict[str, Any]) -> list[str]:
    """Generate Main Figure B: Budget-Constrained C100, Allocation Isolation/Shuffle, and Marginal Gain Quartiles."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=220)

    # Panel 1: Math-710 (Dev=Hard-201) Budget vs Feasible C100 at alpha=0.10
    ax1 = axes[0]
    caps = ["0.55x", "0.65x", "0.75x", "0.85x"]
    xs = [55, 65, 75, 85]
    arm_styles = [
        ("Full_PACT", "#0072B2", "o-", "Full-PACT"),
        ("PrefixAlloc_TermGate", "#56B4E9", "s--", "PrefixAlloc (TermGate)"),
        ("RandomK_Mixture", "#D55E00", "^-", "Random-K Mixture"),
        ("Exact_Stop_K8", "#009E73", "d:", "Exact-Stop (K8)"),
        ("ReASC_LTT", "#CC79A7", "v-.", "ReASC-LTT"),
    ]
    for aname, col, fmt, disp in arm_styles:
        ys = [main_math["by_budget"][c]["0.10"]["arms"][aname]["feasible_c100"] for c in caps]
        ax1.plot(xs, ys, fmt, color=col, lw=2.0, markersize=6, label=disp)
    ax1.set_title("B1. Feasible C100 vs Budget Cap (α=0.10)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Token Budget Cap (% of Full K=8)", fontsize=9.5)
    ax1.set_ylabel("Feasible C100 (0 = Overrun/NoCert)", fontsize=9.5)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.5, loc="lower right")

    # Panel 2: Allocation Isolation + Within-Stratum Shuffle at 0.65x / 0.75x (Math-710 & GPQA)
    ax2 = axes[1]
    b_m = main_math["by_budget"]["0.65x"]["0.10"]
    sh_m = b_m["within_stratum_shuffle"] or {}
    labels_b2 = ["Random-K\nMixture", "Prompt\nRouter", "Within-Stratum\nShuffle", "Prefix\nAlloc", "Full\nPACT"]
    vals_b2 = [
        b_m["arms"]["RandomK_Mixture"]["feasible_c100"],
        b_m["arms"]["PromptRouter_ExactStop"]["feasible_c100"],
        sh_m.get("shuffled_mean_c100", 0.0),
        b_m["arms"]["PrefixAlloc_TermGate"]["feasible_c100"],
        b_m["arms"]["Full_PACT"]["feasible_c100"],
    ]
    cols_b2 = ["#D55E00", "#E69F00", "#999999", "#56B4E9", "#0072B2"]
    bars = ax2.bar(np.arange(len(labels_b2)), vals_b2, color=cols_b2, width=0.58)
    for bar, val in zip(bars, vals_b2, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(np.arange(len(labels_b2)))
    ax2.set_xticklabels(labels_b2, fontsize=8)
    ax2.set_ylim(0, max(vals_b2 + [60.0]) + 10)
    ax2.set_title("B2. Allocation Isolation & Shuffle (0.65x, α=0.10)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Eval C100", fontsize=9.5)
    ax2.grid(axis="y", alpha=0.25)

    # Panel 3: Marginal ΔC100 (K4->K8) by Prefix-Predicted Gain Quartile
    ax3 = axes[2]
    q_math = marginal["by_cohort"]["Pooled-Math-911"]["k4_to_k8_by_prefix_quartile"]
    q_gpqa = marginal["by_cohort"]["GPQA-Diamond"]["k4_to_k8_by_prefix_quartile"]
    qx = np.arange(4)
    w = 0.35
    ax3.bar(qx - w / 2, [r["mean_d_c100_pp"] for r in q_math], width=w, color="#0072B2", label="Pooled-Math-911")
    ax3.bar(qx + w / 2, [r["mean_d_c100_pp"] for r in q_gpqa], width=w, color="#009E73", label="GPQA-Diamond")
    ax3.set_xticks(qx)
    ax3.set_xticklabels(["Q1 (Low)", "Q2", "Q3", "Q4 (High)"], fontsize=8.5)
    ax3.set_title("B3. Realized ΔC100 (K4→K8) by Prefix Quartile", fontsize=10.5, fontweight="bold")
    ax3.set_ylabel("Mean ΔC100 Gain (pp)", fontsize=9.5)
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=8)

    fig.tight_layout()
    out_paths = []
    for ext in ("png", "pdf"):
        p = DIR_B_OUT / f"figB_allocation_value.{ext}"
        fig.savefig(p, bbox_inches="tight")
        out_paths.append(str(p))
    plt.close(fig)
    return out_paths


def main() -> None:
    t0 = time.perf_counter()
    DIR_B_OUT.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()
    texts_by_cohort, _, _ = _load_problem_texts_and_fps()

    # Build strict disjoint Math-710 = Pooled-Math-911 \ Hard-201 so Hard-201 is 100% independent Dev
    math710 = _build_pooled_math(cohorts, tuple(c for c in MATH_SOURCE_COHORTS if c != "Hard-201"))

    res_math710 = run_benchmark_comparison("Math-710 (Dev=Hard-201)", math710, dev_ds=cohorts["Hard-201"], texts_by_cohort=texts_by_cohort)
    res_math911 = run_benchmark_comparison("Pooled-Math-911 (InCal-Pilot)", cohorts["Pooled-Math-911"], dev_ds=None, texts_by_cohort=texts_by_cohort)
    res_gpqa = run_benchmark_comparison("GPQA-Diamond (InCal-Pilot)", cohorts["GPQA-Diamond"], dev_ds=None, texts_by_cohort=texts_by_cohort)
    res_ds_glm = run_benchmark_comparison("DS_GLM_frozen200 (Dev=Hard-201)", cohorts["DS_GLM_frozen200"], dev_ds=cohorts["Hard-201"], texts_by_cohort=texts_by_cohort)

    marginal = compute_marginal_gain_transitions(cohorts)
    fig_paths = make_figure_b(res_math710, res_gpqa, marginal)

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mde_c100": MDE_C100,
        "equivalence_band_c100": [-EQUIV_BOUND_C100, EQUIV_BOUND_C100],
        "benchmarks": {
            "Math-710_DevHard201": res_math710,
            "Pooled-Math-911": res_math911,
            "GPQA-Diamond": res_gpqa,
            "DS_GLM_frozen200": res_ds_glm,
        },
        "marginal_continuation_gain": marginal,
        "figure_b_paths": fig_paths,
    }
    (DIR_B_OUT / "dir_b_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Render concise report
    md: list[str] = [
        "# WP-17 Direction B · 按题分配计算价值判别实验报告",
        "",
        f"- **耗时**：`{payload['elapsed_s']}s` · **预设判据**：最小有意义增益 `MDE = +{MDE_C100:.1f} C100`，等效界 `[-{EQUIV_BOUND_C100:.1f}, +{EQUIV_BOUND_C100:.1f}] C100`",
        "",
        "## 1. 同风险同预算头对头：`Full-PACT` vs 冻结 `Random-K Mixture` vs `ReASC_LTT`",
        "",
        "| 队列 & 预算 (`α`) | `Full-PACT` C100 (Tok) | `Random-K` C100 (20-Seed Mean) | `PrefixAlloc` C100 | `PromptRouter` C100 | `ReASC_LTT` C100 | `PACT − RandomK` [95% CI] | 判定 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for bname, bres in payload["benchmarks"].items():
        for bkey in ("0.55x", "0.65x", "0.75x", "0.85x", "unconstrained"):
            for ak in ("0.10", "0.15"):
                cell = bres["by_budget"][bkey][ak]
                arms = cell["arms"]
                ci = cell["pact_minus_random_ci"]
                md.append(
                    f"| `{bname}` @ {bkey} (`α={ak}`) | {arms['Full_PACT']['feasible_c100']:.2f} ({arms['Full_PACT']['mean_tok']/1000:.1f}k) | "
                    f"{arms['RandomK_Mixture']['feasible_c100']:.2f} ({cell['random_mixture_20seed_mean_c100']:.2f}) | "
                    f"{arms['PrefixAlloc_TermGate']['feasible_c100']:.2f} | {arms['PromptRouter_ExactStop']['feasible_c100']:.2f} | "
                    f"{arms['ReASC_LTT']['feasible_c100']:.2f} | **{ci['diff_B_minus_A']:+.2f}** [{ci['ci_low']:+.1f},{ci['ci_high']:+.1f}] | `{cell['verdict']}` |"
                )

    md.extend(
        [
            "",
            "## 2. 同分层内续算打乱消融 (`Within-Stratum Shuffle`, `α=0.10` / `0.15`)",
            "",
            "| 队列 & 预算 (`α`) | `Full-PACT` C100 | 分层打乱后均值 C100 [区间] | 题目-算力精准匹配贡献 (`ΔC100`) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for bname, bres in payload["benchmarks"].items():
        for bkey in ("0.65x", "0.75x", "unconstrained"):
            for ak in ("0.10", "0.15"):
                sh = bres["by_budget"][bkey][ak]["within_stratum_shuffle"]
                if sh:
                    md.append(
                        f"| `{bname}` @ {bkey} (`α={ak}`) | {sh['full_pact_c100']:.2f} | "
                        f"{sh['shuffled_mean_c100']:.2f} [{sh['shuffled_c100_range'][0]:.1f},{sh['shuffled_c100_range'][1]:.1f}] | "
                        f"**{sh['matching_value_delta_c100']:+.2f}** |"
                    )

    md.extend(
        [
            "",
            "## 3. 续算收益按前缀预测分位 (`K=4 → K=8`, `τ=0.6368`)",
            "",
            "| 队列 | Q1 (低预期) ΔC100 / ΔTok | Q2 ΔC100 / ΔTok | Q3 ΔC100 / ΔTok | Q4 (高预期) ΔC100 / ΔTok |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for cname, mrow in marginal["by_cohort"].items():
        qs = mrow["k4_to_k8_by_prefix_quartile"]
        if len(qs) == 4:
            cells = [f"{q['mean_d_c100_pp']:+.2f}pp / {q['mean_d_tok']/1000:.1f}k" for q in qs]
            md.append(f"| `{cname}` | " + " | ".join(cells) + " |")

    (DIR_B_OUT / "DIR_B_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[wp17-dir-b] COMPLETE in {payload['elapsed_s']}s -> {DIR_B_OUT}", flush=True)


if __name__ == "__main__":
    main()
