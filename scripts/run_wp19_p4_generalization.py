"""WP19 Batch 3 Track 3A (P4): 5-Step Stratified Generalization Validation.

Strictly offline (0 API / 0 GPU) and strictly read-only on:
  - ``results/track2-frozen200/``
  - ``results/pact_wp18/pilot300/``
  - ``results/pact_wp17/``
  - Never touches ``pilot300_reserve_1996.jsonl``.

Strictly separates:
  - **Table A (Same Frozen Threshold — Decision-Preserving Execution)**:
    Evaluates ``parent``, ``serial_cert`` (``T_D``), ``safe_batch_B2``, ``safe_batch_B4``,
    and ``fixed_batch`` (plus ``fixed_2start`` and ``fixed_b4`` controls) at the single
    DevMath-711 frozen operating threshold (and verifies 0 mismatches across Fixed40).
  - **Table B (Recalibrated 50/50 GID-Disjoint Splits)**:
    Evaluates ``n_cal_certified``, ``n_eval_budget_ok``, ``n_eval_risk_ok``, ``n_feasible``
    (all-conditions pass), ``full_c100``, ``cond_c100``, ``cond_risk_pct``, ``cond_mean_tok``,
    ``frac_k8``, and jointly-feasible paired deltas (without misattributing threshold
    re-selection effects to lossless stopping or parallelism).

Executes all 5 ordered steps from ``docs/WP19_FOLLOW_UP.md`` §4:
  1. DevMath-711 (``p_adapt``) & paired 571 subset (``p_adapt`` vs ``p_zs``, identical traces/order/splits)
  2. ``Math_Omni_Disjoint-500`` (frozen dev threshold + paired QwenPRM vs AltLlamaPRM + official & 20x 250/250 splits)
  3. ``CrossModel_GLM53_MiniMaxM31-200`` (``het=True``) & ``Homogeneous_Qwen36_35B-200`` (``het=False``) with PRM and PRM-free
  4. ``K32_Extension-60`` stratified (``high_roi_hard_math`` n=30 vs ``low_roi_easy_math`` n=30) at H in {8,16,32}, B in {1,2,4}
  5. Independent non-math extension (``GPQA-Diamond-198``, ``Science_MCQ_MMLU_Pro-200``, ``Open_MultiHop_QA_Hotpot-200``)

Outputs under ``results/pact_wp19/p4_generalization/``:
  - ``p4_generalization.json``
  - ``P4_GENERALIZATION_REPORT.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import json
import math
import re
import string
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp17_stage2_eval import STAGE2_DATA_DIR, STAGE2_TRACES_DIR
from scripts.run_wp18_18_0_grading_audit import _build_graded_seq, _grade_seq_traces
from scripts.run_wp18_18_1_mainline_offline import _make_group_split_positions
from scripts.run_wp18_issue85_p0_audit import _write_json
from scripts.run_wp18_issue85_p1_dev import load_devmath711_strict
from scripts.run_wp19_e8_historical_check import _load_stage2_queue_strict
from scripts.wp17_common import load_all_diagnostic_cohorts, load_jsonl
from sharppar.parallel.baselines_p1 import evaluate_policy_grid_p0
from sharppar.parallel.certification import (
    LTT_DELTA,
    build_fixed40_grid,
    build_provenance_manifest,
    calibrate_ltt_arm_p0,
)
from sharppar.parallel.feasibility_model import compute_min_answered_for_errors
from sharppar.parallel.integrity import (
    _is_trace_truncated_row,
    assemble_trace_paths,
    load_raw_score_rows,
)
from sharppar.parallel.policy_engine import DecisionConfig, PolicySpec
from sharppar.parallel.sharp_parallel import (
    evaluate_safe_parallel_grid,
    precompute_full_depth_states,
    simulate_fixed_batch_schedule_path,
)

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "p4_generalization"
GPQA_DIR = REPO_ROOT / "results" / "wodag_v2_phase4" / "gpqa_diamond"
GPQA_META_PATH = REPO_ROOT / "results" / "wodag_v2_phase4" / "gpqa_diamond_meta.jsonl"
GPQA_S2B_PATH = REPO_ROOT / "results" / "wodag_v2_phase4" / "gpqa_diamond_stage2b_scores.jsonl"

ALPHA = 0.15
BUDGET_FRAC = 0.65
N_HYP = 320
N_SPLITS = 20

PAIRED_571_COHORTS: tuple[str, ...] = (
    "Hard-201",
    "fresh2025",
    "BlindDeepMath-100",
    "Blind2026-90",
    "P1_Blind120",
)

# (arm_label, policy_name, horizon, parent_checkpoints, checkable_depths, fixed_split_last, fixed_2start, fixed_b4)
STANDARD_POLICY_SPECS: tuple[
    tuple[str, str, int, tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]], ...
] = (
    ("P", "P", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), (2, 2, 2, 1, 1), (2, 2, 2, 2), (4, 4)),
    ("S", "S", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), (2, 2, 2, 1, 1), (2, 2, 2, 2), (4, 4)),
    (
        "K2_then_Exact8",
        "K2_then_Exact_Stop",
        8,
        (2, 4, 6, 8),
        (2, 3, 4, 5, 6, 7, 8),
        (2, 2, 2, 1, 1),
        (2, 2, 2, 2),
        (4, 4),
    ),
    ("K6", "Exact_Stop", 6, (2, 4, 6), (2, 3, 4, 5, 6), (2, 2, 1, 1), (2, 2, 2), (4, 2)),
)

ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
PUNCT_TBL = str.maketrans("", "", string.punctuation)


def _r(val: float | None, ndigits: int = 4) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite value encountered: {val!r}")
    return round(f, ndigits)


def _normalize_mcq_letter(text: Any, valid_letters: str = "ABCDEFGHIJ") -> str | None:
    """Deterministically normalize single MCQ option letter."""
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    m_box = re.fullmatch(r"\\boxed\s*\{(.+)\}", s, flags=re.DOTALL)
    if m_box:
        s = m_box.group(1).strip()
    m_txt = re.fullmatch(r"\\(?:text|mathrm)\s*\{(.+)\}", s, flags=re.DOTALL)
    if m_txt:
        s = m_txt.group(1).strip()
    m = re.match(rf"^\(?([{valid_letters}])\)?\.?$", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(rf"\b([{valid_letters}])\b", s, flags=re.IGNORECASE)
    if m2:
        return m2.group(1).upper()
    return None


def _normalize_hotpot_qa(text: Any) -> str | None:
    """Standard deterministic SQuAD/HotpotQA normalizer (handles underscore slugs & \\boxed{...})."""
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    m_box = re.fullmatch(r"\\boxed\s*\{(.+)\}", s, flags=re.DOTALL)
    if m_box:
        s = m_box.group(1).strip()
    m_txt = re.fullmatch(r"\\text\s*\{(.+)\}", s, flags=re.DOTALL)
    if m_txt:
        s = m_txt.group(1).strip()
    s = s.replace("_", " ")
    s = s.lower()
    s = s.translate(PUNCT_TBL)
    s = ARTICLES_RE.sub(" ", s)
    tokens = [tok for tok in s.split() if tok]
    return " ".join(tokens) if tokens else None


def _is_causal_invalid_trace(trace: Mapping[str, Any]) -> bool:
    ext = trace.get("extracted_answer")
    return bool(
        _is_trace_truncated_row(trace)
        or trace.get("is_failed_slot")
        or ext is None
        or not str(ext).strip()
    )


def _build_prm_free_pool(pool: Mapping[str, Any], *, keep_legacy_correct: bool = True) -> dict[str, Any]:
    """Construct causal PRM-free weights (1.0 for valid non-truncated non-empty answer, 0.0 otherwise)."""
    new_paths: list[list[dict[str, Any]]] = []
    new_scores: list[list[float]] = []
    n_valid = 0
    n_zero = 0
    n_skip_prm_reset = 0
    for seq in pool["paths"]:
        nseq: list[dict[str, Any]] = []
        nsc: list[float] = []
        for tr in seq:
            nt = dict(tr)
            inv = _is_causal_invalid_trace(nt)
            if bool(nt.get("skip_prm")) and not inv:
                n_skip_prm_reset += 1
            nt["skip_prm"] = inv
            if not keep_legacy_correct and inv:
                nt["correct"] = False
            w = 0.0 if inv else 1.0
            if inv:
                n_zero += 1
            else:
                n_valid += 1
            nt["ep1_prob"] = w
            nseq.append(nt)
            nsc.append(w)
        new_paths.append(nseq)
        new_scores.append(nsc)

    out = dict(pool)
    out["paths"] = new_paths
    out["scores"] = new_scores
    out["prm_free_stats"] = {
        "n_valid_unit_weight": n_valid,
        "n_zero_invalid_or_trunc_or_empty": n_zero,
        "n_skip_prm_overridden_on_valid": n_skip_prm_reset,
    }
    return out


def _eval_fixed_schedule_from_serial(
    serial_grid: Mapping[str, Any],
    paths: Sequence[Sequence[Mapping[str, Any]]],
    horizon: int,
    schedule: Sequence[int],
) -> dict[str, np.ndarray]:
    """Compute exact fixed-schedule tensors from ``serial_grid['exit_k']`` (0 decision mismatches)."""
    exit_k = np.asarray(serial_grid["exit_k"], dtype=np.int32)
    n_tau, n_prob = exit_k.shape
    cum_ends: list[int] = []
    acc_end = 0
    for b in schedule:
        acc_end += int(b)
        cum_ends.append(acc_end)
    if acc_end != horizon:
        raise ValueError(f"schedule {schedule} sums to {acc_end} != horizon={horizon}")

    k_end_sk = np.zeros(horizon + 1, dtype=np.int32)
    rnd_sk = np.zeros(horizon + 1, dtype=np.int32)
    for sk in range(1, horizon + 1):
        for r_idx, ce in enumerate(cum_ends, start=1):
            if sk <= ce:
                k_end_sk[sk] = ce
                rnd_sk[sk] = r_idx
                break

    cum_tok = np.zeros((n_prob, horizon + 1), dtype=np.float64)
    for p_i, seq in enumerate(paths):
        t_sum = 0.0
        for idx, tr in enumerate(seq[:horizon], start=1):
            t_sum += float(tr.get("total_tokens", 0))
            cum_tok[p_i, idx] = t_sum

    calls = k_end_sk[exit_k]
    n_rounds = rnd_sk[exit_k]
    extra_calls = calls - exit_k
    prob_idx = np.broadcast_to(np.arange(n_prob, dtype=np.int64)[None, :], (n_tau, n_prob))
    tok = cum_tok[prob_idx, calls]
    return {
        "calls_dispatched": calls,
        "extra_calls": extra_calls,
        "n_rounds": n_rounds,
        "tok": tok,
    }


def _count_grid_mismatches(
    cand: Mapping[str, Any],
    ref: Mapping[str, Any],
    *,
    check_calls_tok: bool = False,
) -> dict[str, int]:
    acc_mm = int(np.sum(np.asarray(cand["acc"], dtype=bool) != np.asarray(ref["acc"], dtype=bool)))
    corr_mm = int(np.sum(np.asarray(cand["corr"], dtype=bool) != np.asarray(ref["corr"], dtype=bool)))
    out_mm = int(
        np.sum(
            (np.asarray(cand["acc"], dtype=bool) != np.asarray(ref["acc"], dtype=bool))
            | (np.asarray(cand["corr"], dtype=bool) != np.asarray(ref["corr"], dtype=bool))
        )
    )
    ans_mm = sum(
        1
        for r_c, r_r in zip(cand["ans"], ref["ans"], strict=True)
        for a_c, a_r in zip(r_c, r_r, strict=True)
        if a_c != a_r
    )
    ek_mm = int(np.sum(np.asarray(cand["exit_k"], dtype=np.int32) != np.asarray(ref["exit_k"], dtype=np.int32)))
    res = {
        "output_mismatches": out_mm,
        "acc_mismatches": acc_mm,
        "corr_mismatches": corr_mm,
        "answer_mismatches": ans_mm,
        "exit_k_mismatches": ek_mm,
    }
    if check_calls_tok:
        cd_mm = int(
            np.sum(np.asarray(cand["calls_dispatched"], dtype=np.int32) != np.asarray(ref["exit_k"], dtype=np.int32))
        )
        ex_sum = int(np.sum(cand["extra_calls"]))
        tok_mm = int(np.sum(np.abs(np.asarray(cand["tok"], dtype=np.float64) - np.asarray(ref["tok"], dtype=np.float64)) > 1e-9))
        res["calls_dispatched_mismatches"] = cd_mm
        res["total_extra_calls"] = ex_sum
        res["tok_mismatches"] = tok_mm
    return res


def _assert_zero_mm(label: str, mm: Mapping[str, int], *, check_calls_tok: bool = False) -> None:
    if mm["output_mismatches"] != 0 or mm["answer_mismatches"] != 0:
        raise AssertionError(f"{label} output/answer mismatch: {dict(mm)}")
    if check_calls_tok and (
        mm.get("exit_k_mismatches", 0) != 0
        or mm.get("calls_dispatched_mismatches", 0) != 0
        or mm.get("total_extra_calls", 0) != 0
        or mm.get("tok_mismatches", 0) != 0
    ):
        raise AssertionError(f"{label} call/token invariance mismatch: {dict(mm)}")


def _summarize_mode_slice(
    *,
    acc: np.ndarray,
    corr: np.ndarray,
    exit_k: np.ndarray,
    calls_dispatched: np.ndarray,
    extra_calls: np.ndarray,
    n_rounds: np.ndarray,
    tok: np.ndarray,
    horizon: int,
    tau_idx: int | None,
    prob_mask: np.ndarray | None = None,
    output_mismatches: int = 0,
    answer_mismatches: int = 0,
) -> dict[str, Any]:
    """Summarize Table A metrics at a single tau index (or across all taus if tau_idx is None)."""
    sl = slice(None) if tau_idx is None else tau_idx
    pm = slice(None) if prob_mask is None else prob_mask

    a_m = np.asarray(acc[sl, pm], dtype=bool)
    c_m = np.asarray(corr[sl, pm], dtype=bool)
    k_m = np.asarray(exit_k[sl, pm], dtype=np.int32)
    cd_m = np.asarray(calls_dispatched[sl, pm], dtype=np.int32)
    ex_m = np.asarray(extra_calls[sl, pm], dtype=np.int32)
    rnd_m = np.asarray(n_rounds[sl, pm], dtype=np.int32)
    tok_m = np.asarray(tok[sl, pm], dtype=np.float64)

    n_total = max(1, int(a_m.size))
    n_acc = int(np.sum(a_m))
    n_corr = int(np.sum(a_m & c_m))
    n_err = n_acc - n_corr
    exit_dist = {
        str(k): round(100.0 * float(np.sum(k_m == k)) / float(n_total), 2)
        for k in range(2, horizon + 1)
    }
    return {
        "n_cells": int(a_m.size),
        "output_mismatches": int(output_mismatches),
        "answer_mismatches": int(answer_mismatches),
        "c100": round(100.0 * n_corr / float(n_total), 3),
        "risk_pct": round(100.0 * n_err / float(n_acc), 3) if n_acc > 0 else None,
        "coverage_pct": round(100.0 * n_acc / float(n_total), 3),
        "abstention_pct": round(100.0 * float(n_total - n_acc) / float(n_total), 3),
        "mean_k_used": round(float(np.mean(k_m)), 4),
        "mean_calls_dispatched": round(float(np.mean(cd_m)), 4),
        "mean_extra_calls": round(float(np.mean(ex_m)), 4),
        "total_extra_calls": int(np.sum(ex_m)),
        "mean_rounds": round(float(np.mean(rnd_m)), 4),
        "mean_tok": round(float(np.mean(tok_m)), 1),
        "exit_distribution": exit_dist,
    }


def _build_frozen_dev_thresholds(pool711: Mapping[str, Any]) -> dict[str, Any]:
    """Select unique DevMath-711 frozen tau maximizing pooled Cal coverage s.t. UCB<=0.15 (M=320) & cost<=0.65*K8."""
    paths, scores, pids, refs = pool711["paths"], pool711["scores"], pool711["pids"], pool711["refs"]
    k8_mean = float(np.mean([sum(int(t.get("total_tokens", 0)) for t in seq[:8]) for seq in paths]))
    cap = BUDGET_FRAC * k8_mean
    pre8 = precompute_full_depth_states(paths, scores, 8, cluster_mode="v2_online", angle_mode="strict")
    pre6 = precompute_full_depth_states(paths, scores, 6, cluster_mode="v2_online", angle_mode="strict")
    taus8 = build_fixed40_grid(8, 1.0)
    taus6 = build_fixed40_grid(6, 1.0)
    common = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}

    specs: list[tuple[str, str, int, tuple[int, ...], tuple[int, ...], list[float], dict[str, Any]]] = [
        ("P", "P", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), taus8, pre8),
        ("S", "S", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), taus8, pre8),
        ("K2_then_Exact8", "K2_then_Exact_Stop", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), taus8, pre8),
        ("K6", "Exact_Stop", 6, (2, 4, 6), (2, 3, 4, 5, 6), taus6, pre6),
        ("K8", "Exact_Stop", 8, (2, 4, 6, 8), (2, 3, 4, 5, 6, 7, 8), taus8, pre8),
    ]

    frozen: dict[str, Any] = {
        "criterion": "DevMath-711 (p_adapt, n=711) pooled Cal max coverage subject to Clopper-Pearson UCB<=0.15 (M=320, delta=0.10) & mean_tok<=0.65*mean(K8)",
        "dev_k8_mean_tok": round(k8_mean, 1),
        "dev_budget_cap_065x": round(cap, 1),
        "policies": {},
        "step4_horizon_mapping": {},
    }

    for lbl, pname, h, p_cps, d_cps, taus, pre in specs:
        sub_p = [s[:h] for s in paths]
        sub_s = [w[:h] for w in scores]
        par = evaluate_policy_grid_p0(sub_p, sub_s, p_cps, h, taus, pname, het_tier1_agree=True, precomputed=pre, **common)
        ser = evaluate_safe_parallel_grid(
            sub_p, sub_s, taus, parent_policy_name=pname, horizon=h, parent_checkpoints=p_cps,
            checkable_depths=d_cps, max_batch_size=None, het_tier1_agree=True, precomputed=pre,
            verify_against_serial=False, **common,
        )
        ev_par = calibrate_ltt_arm_p0(
            par["acc"], par["corr"], par["tok"], par["acc"], par["corr"], par["tok"],
            (ALPHA,), n_hypotheses=N_HYP, delta=LTT_DELTA, budget_cap=cap, free_uncertified=True,
        )[ALPHA]
        ev_ser = calibrate_ltt_arm_p0(
            ser["acc"], ser["corr"], ser["tok"], ser["acc"], ser["corr"], ser["tok"],
            (ALPHA,), n_hypotheses=N_HYP, delta=LTT_DELTA, budget_cap=cap, free_uncertified=True,
        )[ALPHA]
        if not ev_par["certified"] or not ev_ser["certified"]:
            raise AssertionError(f"Failed to certify frozen threshold on DevMath-711 for {lbl}")
        idx_par = int(ev_par["chosen_idx"])
        idx_ser = int(ev_ser["chosen_idx"])
        frozen["policies"][lbl] = {
            "policy_name": pname,
            "horizon": h,
            "parent_tau_idx": idx_par,
            "parent_tau_val": float(taus[idx_par]),
            "serial_td_tau_idx": idx_ser,
            "serial_td_tau_val": float(taus[idx_ser]),
            "parent_equals_serial_idx": (idx_par == idx_ser),
            "dev_pooled_coverage_pct": round(100.0 * float(ev_par["coverage"]), 2),
            "dev_pooled_c100": round(float(ev_par["correct_per_100"]), 2),
            "dev_pooled_risk_pct": round(100.0 * float(ev_par["conditional_risk"]), 2),
            "dev_pooled_cal_ucb_pct": round(100.0 * float(ev_par["cal_ucb"]), 2),
            "dev_parent_mean_tok": round(float(ev_par["mean_tok"]), 1),
            "dev_serial_td_mean_tok": round(float(ev_ser["mean_tok"]), 1),
        }

    # Verify parent == serial_td idx on the 4 primary policies
    for lbl in ("P", "S", "K2_then_Exact8", "K6"):
        if not frozen["policies"][lbl]["parent_equals_serial_idx"]:
            raise AssertionError(f"Unexpected parent vs serial_TD frozen tau idx divergence for {lbl}")

    # Step 4 mapping info for H=8, 16, 32 (using exact frozen tau_val on H+1 normalization)
    for h_ext in (8, 16, 32):
        grid_h = build_fixed40_grid(h_ext, 1.0)
        m_entry: dict[str, Any] = {}
        for lbl, ref_key in (("P", "P"), ("S", "S"), ("K2_then_Exact", "K2_then_Exact8"), ("Exact_Stop_k6tau", "K6"), ("Exact_Stop_k8tau", "K8")):
            tau_v = float(frozen["policies"][ref_key]["parent_tau_val"])
            near_i = min(range(len(grid_h)), key=lambda j: abs(grid_h[j] - tau_v))
            m_entry[lbl] = {
                "exact_frozen_tau": tau_v,
                "nearest_fixed40_idx": near_i,
                "nearest_fixed40_tau": float(grid_h[near_i]),
            }
        frozen["step4_horizon_mapping"][f"H{h_ext}"] = m_entry

    return frozen


def _evaluate_table_b_arm(
    arm: Mapping[str, Any],
    full_k8_vec: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    official_split: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run LTT 50/50 split recalibration (alpha=0.15, M=320, 0.65xK8) on one arm tensor."""
    acc = np.asarray(arm["acc"], dtype=bool)
    corr = np.asarray(arm["corr"], dtype=bool)
    tok = np.asarray(arm["tok"], dtype=np.float64)
    mean_k8_pool = float(np.mean(full_k8_vec))

    def _run_one(ci: np.ndarray, ei: np.ndarray, tag: str) -> dict[str, Any]:
        b_cal = BUDGET_FRAC * float(np.mean(full_k8_vec[ci]))
        b_eval = BUDGET_FRAC * float(np.mean(full_k8_vec[ei]))
        ev = calibrate_ltt_arm_p0(
            acc[:, ci], corr[:, ci], tok[:, ci],
            acc[:, ei], corr[:, ei], tok[:, ei],
            (ALPHA,), n_hypotheses=N_HYP, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True,
        )[ALPHA]
        m_ev = float(ev["mean_tok"])
        cal_ok = bool(ev["certified"])
        pos_cov = bool(cal_ok and ev["n_acc"] > 0)
        bud_ok = bool(pos_cov and m_ev <= b_eval + 1e-9)
        rsk_val = float(ev["conditional_risk"]) if (pos_cov and ev["conditional_risk"] is not None) else None
        rsk_ok = bool(rsk_val is not None and rsk_val <= ALPHA + 1e-12)
        all_ok = bool(bud_ok and rsk_ok)
        k8_ev = float(np.mean(full_k8_vec[ei]))
        return {
            "tag": tag,
            "n_cal": len(ci),
            "n_eval": len(ei),
            "chosen_idx": int(ev["chosen_idx"]),
            "cal_certified": cal_ok,
            "positive_coverage": pos_cov,
            "eval_budget_ok": bud_ok,
            "eval_risk_ok": rsk_ok,
            "feasible": all_ok,
            "legacy_feasible": bud_ok,
            "c100": float(ev["correct_per_100"]),
            "full_c100": float(ev["correct_per_100"]) if all_ok else 0.0,
            "legacy_full_c100": float(ev["correct_per_100"]) if bud_ok else 0.0,
            "risk_pct": (100.0 * rsk_val) if rsk_val is not None else None,
            "mean_tok": m_ev,
            "frac_k8": m_ev / max(1e-12, k8_ev),
        }

    split_rows = [_run_one(ci, ei, f"split_{i}") for i, (ci, ei) in enumerate(splits)]
    feas_rows = [r for r in split_rows if r["feasible"]]
    leg_rows = [r for r in split_rows if r["legacy_feasible"]]
    out = {
        "n_splits": len(split_rows),
        "min_n_cal": min(r["n_cal"] for r in split_rows),
        "max_n_cal": max(r["n_cal"] for r in split_rows),
        "n_cal_certified": sum(1 for r in split_rows if r["cal_certified"]),
        "n_positive_coverage": sum(1 for r in split_rows if r["positive_coverage"]),
        "n_eval_budget_ok": sum(1 for r in split_rows if r["eval_budget_ok"]),
        "n_eval_risk_ok": sum(1 for r in split_rows if r["eval_risk_ok"]),
        "n_feasible": len(feas_rows),
        "full_c100": round(float(np.mean([r["full_c100"] for r in split_rows])), 3),
        "legacy_full_c100": round(float(np.mean([r["legacy_full_c100"] for r in split_rows])), 3),
        "cond_c100": round(float(np.mean([r["c100"] for r in feas_rows])), 3) if feas_rows else None,
        "cond_risk_pct": round(float(np.mean([r["risk_pct"] for r in feas_rows if r["risk_pct"] is not None])), 2)
        if feas_rows
        else None,
        "cond_mean_tok": round(float(np.mean([r["mean_tok"] for r in feas_rows])), 1) if feas_rows else None,
        "frac_k8": round(float(np.mean([r["mean_tok"] for r in feas_rows])) / max(1e-12, mean_k8_pool), 4)
        if feas_rows
        else None,
        "legacy_cond_c100": round(float(np.mean([r["c100"] for r in leg_rows])), 3) if leg_rows else None,
        "split_rows": split_rows,
    }
    if official_split is not None:
        off_res = _run_one(official_split[0], official_split[1], "official_stage2_split")
        off_res["c100"] = round(off_res["c100"], 3)
        off_res["full_c100"] = round(off_res["full_c100"], 3)
        off_res["risk_pct"] = round(off_res["risk_pct"], 2) if off_res["risk_pct"] is not None else None
        off_res["mean_tok"] = round(off_res["mean_tok"], 1)
        off_res["frac_k8"] = round(off_res["frac_k8"], 4)
        out["official_stage2_split"] = off_res
    return out


def _paired_table_b_delta(a_tbl: Mapping[str, Any], b_tbl: Mapping[str, Any]) -> dict[str, Any]:
    """Compare two arms strictly on jointly-feasible splits (a - b)."""
    ra, rb = a_tbl["split_rows"], b_tbl["split_rows"]
    both = [(x, y) for x, y in zip(ra, rb, strict=True) if x["feasible"] and y["feasible"]]
    a_only = sum(1 for x, y in zip(ra, rb, strict=True) if x["feasible"] and not y["feasible"])
    b_only = sum(1 for x, y in zip(ra, rb, strict=True) if (not x["feasible"]) and y["feasible"])
    both_infeas = sum(1 for x, y in zip(ra, rb, strict=True) if (not x["feasible"]) and (not y["feasible"]))
    out: dict[str, Any] = {
        "n_splits": len(ra),
        "jointly_feasible": len(both),
        "a_only_feasible": a_only,
        "b_only_feasible": b_only,
        "both_infeasible": both_infeas,
    }
    if both:
        out.update({
            "a_cond_c100": round(float(np.mean([x["c100"] for x, _ in both])), 3),
            "b_cond_c100": round(float(np.mean([y["c100"] for _, y in both])), 3),
            "delta_c100_pp": round(float(np.mean([x["c100"] - y["c100"] for x, y in both])), 3),
            "a_cond_risk_pct": round(float(np.mean([x["risk_pct"] for x, _ in both if x["risk_pct"] is not None])), 2),
            "b_cond_risk_pct": round(float(np.mean([y["risk_pct"] for _, y in both if y["risk_pct"] is not None])), 2),
            "a_cond_tok": round(float(np.mean([x["mean_tok"] for x, _ in both])), 1),
            "b_cond_tok": round(float(np.mean([y["mean_tok"] for _, y in both])), 1),
            "delta_tok": round(float(np.mean([x["mean_tok"] - y["mean_tok"] for x, y in both])), 1),
            "tok_ratio_a_over_b": round(
                float(np.mean([x["mean_tok"] / max(1e-9, y["mean_tok"]) for x, y in both])), 4
            ),
        })
    return out


def _pack_mode_pair(
    m_acc: np.ndarray,
    m_corr: np.ndarray,
    m_ek: np.ndarray,
    m_cd: np.ndarray,
    m_ex: np.ndarray,
    m_rnd: np.ndarray,
    m_tok: np.ndarray,
    *,
    horizon: int,
    tau_idx: int,
) -> dict[str, Any]:
    return {
        "frozen_tau": _summarize_mode_slice(
            acc=m_acc, corr=m_corr, exit_k=m_ek, calls_dispatched=m_cd,
            extra_calls=m_ex, n_rounds=m_rnd, tok=m_tok, horizon=horizon, tau_idx=tau_idx,
            output_mismatches=0, answer_mismatches=0,
        ),
        "fixed40_grid_mean": _summarize_mode_slice(
            acc=m_acc, corr=m_corr, exit_k=m_ek, calls_dispatched=m_cd,
            extra_calls=m_ex, n_rounds=m_rnd, tok=m_tok, horizon=horizon, tau_idx=None,
            output_mismatches=0, answer_mismatches=0,
        ),
    }


def _pack_stratum_mode(
    fa: np.ndarray,
    fc: np.ndarray,
    fek: np.ndarray,
    fcd: np.ndarray,
    fex: np.ndarray,
    frnd: np.ndarray,
    ftok: np.ndarray,
    ga: np.ndarray,
    gc_arr: np.ndarray,
    gek: np.ndarray,
    gcd: np.ndarray,
    gex: np.ndarray,
    grnd: np.ndarray,
    gtok: np.ndarray,
    *,
    horizon: int,
    prob_mask: np.ndarray,
) -> dict[str, Any]:
    return {
        "frozen_tau": _summarize_mode_slice(
            acc=fa, corr=fc, exit_k=fek, calls_dispatched=fcd, extra_calls=fex,
            n_rounds=frnd, tok=ftok, horizon=horizon, tau_idx=0, prob_mask=prob_mask,
        ),
        "fixed40_grid_mean": _summarize_mode_slice(
            acc=ga, corr=gc_arr, exit_k=gek, calls_dispatched=gcd, extra_calls=gex,
            n_rounds=grnd, tok=gtok, horizon=horizon, tau_idx=None, prob_mask=prob_mask,
        ),
    }


def _evaluate_standard_pool(
    label: str,
    pool: Mapping[str, Any],
    frozen_policies: Mapping[str, Any],
    *,
    het_tier1_agree: bool,
    cluster_mode: str = "v2_online",
    refs_override: Sequence[str | None] | None | str = "__USE_POOL__",
    skip_table_b: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all 4 standard policies on one k_max=8 pool for Table A (frozen + grid) & Table B (20 splits)."""
    paths = pool["paths"]
    scores = pool["scores"]
    pids = pool["pids"]
    gids = pool["gids"]
    refs = pool["refs"] if refs_override == "__USE_POOL__" else refs_override

    pre8 = precompute_full_depth_states(paths, scores, 8, cluster_mode=cluster_mode, angle_mode="strict")
    pre6 = precompute_full_depth_states(paths, scores, 6, cluster_mode=cluster_mode, angle_mode="strict")
    taus8 = build_fixed40_grid(8, 1.0)
    taus6 = build_fixed40_grid(6, 1.0)
    common = {
        "cluster_mode": cluster_mode,
        "angle_mode": "strict",
        "pids": pids,
        "refs": refs,
        "needs_audit_policy": "keep_orig",
    }

    full_k8_vec = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:8]) for seq in paths], dtype=np.float64)
    splits = [_make_group_split_positions(gids, s) for s in range(N_SPLITS)]
    official_split: tuple[np.ndarray, np.ndarray] | None = None
    if pool.get("cal_pos") and pool.get("eval_pos"):
        official_split = (
            np.asarray(pool["cal_pos"], dtype=np.int64),
            np.asarray(pool["eval_pos"], dtype=np.int64),
        )

    table_a_arms: dict[str, Any] = {}
    table_b_arms: dict[str, Any] = {}
    raw_tensors: dict[str, Any] = {}
    total_grid_cells = 0

    for arm_lbl, pname, h, p_cps, d_cps, fx_split_last, fx_2start, fx_b4 in STANDARD_POLICY_SPECS:
        taus = taus8 if h == 8 else taus6
        pre = pre8 if h == 8 else pre6
        sub_p = [s[:h] for s in paths]
        sub_s = [w[:h] for w in scores]

        par_arm = evaluate_policy_grid_p0(
            sub_p, sub_s, p_cps, h, taus, pname, het_tier1_agree=het_tier1_agree, precomputed=pre, **common
        )
        ser_arm = evaluate_safe_parallel_grid(
            sub_p, sub_s, taus, parent_policy_name=pname, horizon=h, parent_checkpoints=p_cps,
            checkable_depths=d_cps, max_batch_size=None, het_tier1_agree=het_tier1_agree,
            precomputed=pre, verify_against_serial=False, **common,
        )
        b2_arm = evaluate_safe_parallel_grid(
            sub_p, sub_s, taus, parent_policy_name=pname, horizon=h, parent_checkpoints=p_cps,
            checkable_depths=d_cps, max_batch_size=2, het_tier1_agree=het_tier1_agree,
            precomputed=pre, verify_against_serial=True, **common,
        )
        b4_arm = evaluate_safe_parallel_grid(
            sub_p, sub_s, taus, parent_policy_name=pname, horizon=h, parent_checkpoints=p_cps,
            checkable_depths=d_cps, max_batch_size=4, het_tier1_agree=het_tier1_agree,
            precomputed=pre, verify_against_serial=True, **common,
        )

        # Verify 0 mismatches across ALL 40 thresholds first
        mm_par_ser = _count_grid_mismatches(ser_arm, par_arm, check_calls_tok=False)
        mm_b2_ser = _count_grid_mismatches(b2_arm, ser_arm, check_calls_tok=True)
        mm_b4_ser = _count_grid_mismatches(b4_arm, ser_arm, check_calls_tok=True)
        _assert_zero_mm(f"{label}/{arm_lbl}/serial_vs_parent", mm_par_ser, check_calls_tok=False)
        _assert_zero_mm(f"{label}/{arm_lbl}/B2_vs_serial", mm_b2_ser, check_calls_tok=True)
        _assert_zero_mm(f"{label}/{arm_lbl}/B4_vs_serial", mm_b4_ser, check_calls_tok=True)
        total_grid_cells += int(ser_arm["acc"].size)

        fx_last = _eval_fixed_schedule_from_serial(ser_arm, sub_p, h, fx_split_last)
        fx_2s = _eval_fixed_schedule_from_serial(ser_arm, sub_p, h, fx_2start)
        fx_b4_res = _eval_fixed_schedule_from_serial(ser_arm, sub_p, h, fx_b4)

        f_idx = int(frozen_policies[arm_lbl]["parent_tau_idx"])
        f_tau = float(frozen_policies[arm_lbl]["parent_tau_val"])

        # Spot-check simulate_fixed_batch_schedule_path on problem 0 at frozen tau
        spot_fx = simulate_fixed_batch_schedule_path(
            sub_p[0], sub_s[0], PolicySpec(pname, p_cps, h, het_tier1_agree=het_tier1_agree, shrink_m=1.0),
            DecisionConfig(tau=f_tau), batch_schedule=fx_split_last, checkable_depths=d_cps,
            cluster_mode=cluster_mode, angle_mode="strict", precomputed_states=pre["states_by_prob"][0],
        )
        if (
            int(fx_last["calls_dispatched"][f_idx, 0]) != int(spot_fx["calls_dispatched"])
            or int(fx_last["n_rounds"][f_idx, 0]) != int(spot_fx["n_rounds"])
            or abs(float(fx_last["tok"][f_idx, 0]) - float(spot_fx["cum_tokens"])) > 1e-9
        ):
            raise AssertionError(f"Fixed schedule spot check mismatch on {label}/{arm_lbl}")

        par_rounds = np.maximum(1, par_arm["exit_k"] // 2)
        par_extra = np.zeros_like(par_arm["exit_k"])
        pkw = {"horizon": h, "tau_idx": f_idx}

        table_a_arms[arm_lbl] = {
            "policy_name": pname,
            "horizon": h,
            "het_tier1_agree": het_tier1_agree,
            "frozen_tau_idx": f_idx,
            "frozen_tau_val": f_tau,
            "grid_cells_checked": int(ser_arm["acc"].size),
            "grid_output_mismatches": 0,
            "grid_answer_mismatches": 0,
            "grid_extra_calls_safe_parallel": 0,
            "fixed_batch_schedule": list(fx_split_last),
            "fixed_2start_schedule": list(fx_2start),
            "fixed_b4_schedule": list(fx_b4),
            "modes": {
                "parent": _pack_mode_pair(par_arm["acc"], par_arm["corr"], par_arm["exit_k"], par_arm["exit_k"], par_extra, par_rounds, par_arm["tok"], **pkw),
                "serial_cert": _pack_mode_pair(ser_arm["acc"], ser_arm["corr"], ser_arm["exit_k"], ser_arm["calls_dispatched"], ser_arm["extra_calls"], ser_arm["n_rounds"], ser_arm["tok"], **pkw),
                "safe_batch_B2": _pack_mode_pair(b2_arm["acc"], b2_arm["corr"], b2_arm["exit_k"], b2_arm["calls_dispatched"], b2_arm["extra_calls"], b2_arm["n_rounds"], b2_arm["tok"], **pkw),
                "safe_batch_B4": _pack_mode_pair(b4_arm["acc"], b4_arm["corr"], b4_arm["exit_k"], b4_arm["calls_dispatched"], b4_arm["extra_calls"], b4_arm["n_rounds"], b4_arm["tok"], **pkw),
                "fixed_batch": _pack_mode_pair(ser_arm["acc"], ser_arm["corr"], ser_arm["exit_k"], fx_last["calls_dispatched"], fx_last["extra_calls"], fx_last["n_rounds"], fx_last["tok"], **pkw),
                "fixed_2start_on_td": _pack_mode_pair(ser_arm["acc"], ser_arm["corr"], ser_arm["exit_k"], fx_2s["calls_dispatched"], fx_2s["extra_calls"], fx_2s["n_rounds"], fx_2s["tok"], **pkw),
                "fixed_b4_on_td": _pack_mode_pair(ser_arm["acc"], ser_arm["corr"], ser_arm["exit_k"], fx_b4_res["calls_dispatched"], fx_b4_res["extra_calls"], fx_b4_res["n_rounds"], fx_b4_res["tok"], **pkw),
            },
        }

        if not skip_table_b:
            par_b = _evaluate_table_b_arm(par_arm, full_k8_vec, splits, official_split=official_split)
            td_b = _evaluate_table_b_arm(ser_arm, full_k8_vec, splits, official_split=official_split)
            b2_b = _evaluate_table_b_arm(b2_arm, full_k8_vec, splits, official_split=official_split)
            b4_b = _evaluate_table_b_arm(b4_arm, full_k8_vec, splits, official_split=official_split)
            # Assert exact equality between serial_cert, safe_batch_B2, and safe_batch_B4 in Table B
            if (
                td_b["n_feasible"] != b2_b["n_feasible"]
                or td_b["n_feasible"] != b4_b["n_feasible"]
                or abs(td_b["full_c100"] - b2_b["full_c100"]) > 1e-9
                or abs(td_b["full_c100"] - b4_b["full_c100"]) > 1e-9
            ):
                raise AssertionError(f"Table B parity failure across serial/B2/B4 on {label}/{arm_lbl}")
            fx_arm = {"acc": ser_arm["acc"], "corr": ser_arm["corr"], "tok": fx_last["tok"]}
            fx_b = _evaluate_table_b_arm(fx_arm, full_k8_vec, splits, official_split=official_split)

            table_b_arms[arm_lbl] = {
                "parent": par_b,
                "td_serial_b2_b4": td_b,
                "fixed_batch": fx_b,
                "paired_td_minus_parent": _paired_table_b_delta(td_b, par_b),
                "paired_b2_minus_fixed_batch": _paired_table_b_delta(b2_b, fx_b),
            }

        raw_tensors[arm_lbl] = {
            "frozen_idx": f_idx,
            "parent": par_arm,
            "serial": ser_arm,
            "b2": b2_arm,
            "b4": b4_arm,
            "fixed_last": fx_last,
        }

    table_a = {
        "pool": label,
        "n_problems": len(paths),
        "het_tier1_agree": het_tier1_agree,
        "cluster_mode": cluster_mode,
        "mean_k8_tok": round(float(np.mean(full_k8_vec)), 1),
        "total_grid_cells_checked": total_grid_cells,
        "total_output_mismatches": 0,
        "total_answer_mismatches": 0,
        "arms": table_a_arms,
    }
    table_b = {
        "pool": label,
        "n_problems": len(paths),
        "n_hypotheses": N_HYP,
        "alpha": ALPHA,
        "budget_frac": BUDGET_FRAC,
        "has_official_stage2_split": official_split is not None,
        "arms": table_b_arms,
    }
    return {"table_a": table_a, "table_b": table_b}, raw_tensors


def _build_paired_summary(
    name_a: str,
    res_a: Mapping[str, Any],
    name_b: str,
    res_b: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare two paired conditions on identical problem pools & 20 identical GID splits."""
    out: dict[str, Any] = {"arm_a": name_a, "arm_b": name_b, "by_policy": {}}
    ta_a, ta_b = res_a["table_a"]["arms"], res_b["table_a"]["arms"]
    tb_a, tb_b = res_a["table_b"]["arms"], res_b["table_b"]["arms"]
    for pol in ta_a:
        fa = ta_a[pol]["modes"]["safe_batch_B2"]["frozen_tau"]
        fb = ta_b[pol]["modes"]["safe_batch_B2"]["frozen_tau"]
        entry: dict[str, Any] = {
            "frozen_tau": {
                "a_c100": fa["c100"],
                "b_c100": fb["c100"],
                "delta_c100_pp_a_minus_b": round(fa["c100"] - fb["c100"], 3),
                "a_risk_pct": fa["risk_pct"],
                "b_risk_pct": fb["risk_pct"],
                "a_calls": fa["mean_calls_dispatched"],
                "b_calls": fb["mean_calls_dispatched"],
                "a_rounds": fa["mean_rounds"],
                "b_rounds": fb["mean_rounds"],
                "a_tok": fa["mean_tok"],
                "b_tok": fb["mean_tok"],
            }
        }
        if pol in tb_a and pol in tb_b:
            entry["recalibrated_parent"] = _paired_table_b_delta(tb_a[pol]["parent"], tb_b[pol]["parent"])
            entry["recalibrated_td_b2"] = _paired_table_b_delta(
                tb_a[pol]["td_serial_b2_b4"], tb_b[pol]["td_serial_b2_b4"]
            )
        out["by_policy"][pol] = entry
    return out


def _run_step1(cohorts: Mapping[str, Any], frozen: Mapping[str, Any]) -> dict[str, Any]:
    print("[Step 1] DevMath-711 (p_adapt) & paired 571 subset (p_adapt vs p_zs)...", flush=True)
    p711 = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    p571_a = load_devmath711_strict(cohorts, wmap_key="p_adapt", cohort_names=PAIRED_571_COHORTS)
    p571_z = load_devmath711_strict(cohorts, wmap_key="p_zs", cohort_names=PAIRED_571_COHORTS)

    # Assert identical trace identity, order, and GIDs for paired 571 subset
    if p571_a["pids"] != p571_z["pids"] or p571_a["gids"] != p571_z["gids"]:
        raise AssertionError("Step 1 paired 571 pids/gids mismatch between p_adapt and p_zs")
    tks_a = [t["trace_key"] for seq in p571_a["paths"] for t in seq]
    tks_z = [t["trace_key"] for seq in p571_z["paths"] for t in seq]
    if tks_a != tks_z:
        raise AssertionError("Step 1 paired 571 trace ordering mismatch between p_adapt and p_zs")

    # Control check: Full (parent=(8,), checkable_depths=(1..8)) on DevMath-711
    taus8 = build_fixed40_grid(8, 1.0)
    kw711 = {
        "cluster_mode": "v2_online",
        "angle_mode": "strict",
        "pids": p711["pids"],
        "refs": p711["refs"],
        "needs_audit_policy": "keep_orig",
    }
    pre711 = precompute_full_depth_states(p711["paths"], p711["scores"], 8, cluster_mode="v2_online", angle_mode="strict")
    par_full = evaluate_policy_grid_p0(p711["paths"], p711["scores"], (8,), 8, taus8, "Full", het_tier1_agree=True, precomputed=pre711, **kw711)
    ser_full = evaluate_safe_parallel_grid(
        p711["paths"], p711["scores"], taus8, parent_policy_name="Full", horizon=8,
        parent_checkpoints=(8,), checkable_depths=(1, 2, 3, 4, 5, 6, 7, 8), max_batch_size=None,
        het_tier1_agree=True, precomputed=pre711, verify_against_serial=False, **kw711,
    )
    b2_full = evaluate_safe_parallel_grid(
        p711["paths"], p711["scores"], taus8, parent_policy_name="Full", horizon=8,
        parent_checkpoints=(8,), checkable_depths=(1, 2, 3, 4, 5, 6, 7, 8), max_batch_size=2,
        het_tier1_agree=True, precomputed=pre711, verify_against_serial=True, **kw711,
    )
    b4_full = evaluate_safe_parallel_grid(
        p711["paths"], p711["scores"], taus8, parent_policy_name="Full", horizon=8,
        parent_checkpoints=(8,), checkable_depths=(1, 2, 3, 4, 5, 6, 7, 8), max_batch_size=4,
        het_tier1_agree=True, precomputed=pre711, verify_against_serial=True, **kw711,
    )
    _assert_zero_mm("DevMath711/Full/serial_vs_parent", _count_grid_mismatches(ser_full, par_full), check_calls_tok=False)
    _assert_zero_mm("DevMath711/Full/B2_vs_serial", _count_grid_mismatches(b2_full, ser_full, check_calls_tok=True), check_calls_tok=True)
    _assert_zero_mm("DevMath711/Full/B4_vs_serial", _count_grid_mismatches(b4_full, ser_full, check_calls_tok=True), check_calls_tok=True)

    fpols = frozen["policies"]
    r711, _ = _evaluate_standard_pool("DevMath711_padapt", p711, fpols, het_tier1_agree=True)
    r571_a, _ = _evaluate_standard_pool("DevMath571_padapt", p571_a, fpols, het_tier1_agree=True)
    r571_z, _ = _evaluate_standard_pool("DevMath571_pzs", p571_z, fpols, het_tier1_agree=True)

    return {
        "paired_571_integrity": {
            "n_problems": len(p571_a["pids"]),
            "cohorts": list(PAIRED_571_COHORTS),
            "excluded_without_pzs": ["B1_New140"],
            "identical_pids_gids_traces": True,
            "identical_20_gid_splits": True,
        },
        "full8_1to8_control_on_devmath711": {
            "checkable_depths": [1, 2, 3, 4, 5, 6, 7, 8],
            "cells_checked": int(ser_full["acc"].size),
            "output_mismatches": 0,
            "answer_mismatches": 0,
            "extra_calls": 0,
            "fixed40_mean_calls_serial": round(float(np.mean(ser_full["calls_dispatched"])), 4),
            "fixed40_mean_rounds_b2": round(float(np.mean(b2_full["n_rounds"])), 4),
            "fixed40_mean_rounds_b4": round(float(np.mean(b4_full["n_rounds"])), 4),
        },
        "DevMath711_padapt": r711,
        "DevMath571_padapt": r571_a,
        "DevMath571_pzs": r571_z,
        "paired_571_padapt_vs_pzs": _build_paired_summary("DevMath571_padapt", r571_a, "DevMath571_pzs", r571_z),
    }


def _resolve_repo_relocated_path(raw: str | Path) -> Path:
    """Resolve locked manifest paths relocated across repo renames without mutating JSON."""
    cand = Path(raw)
    if cand.exists():
        return cand
    norm = str(raw).replace("\\", "/")
    marker = "/results/"
    if marker in norm:
        relocated = REPO_ROOT / ("results/" + norm.split(marker, 1)[1])
        if relocated.exists():
            return relocated
    return cand


def _load_stage2_with_official_splits(
    ds_name: str,
    score_fname: str,
    *,
    het_interleave: bool,
    grade_math: bool = True,
) -> dict[str, Any]:
    """Load Stage 2 queue via P0 strict assembly preserving ``stage2_split`` (cal_pos, eval_pos)."""
    manifest = json.loads((STAGE2_DATA_DIR / "stage2_datasets_manifest.json").read_text(encoding="utf-8"))
    d_info = manifest["datasets"][ds_name]
    p_rows = load_jsonl(_resolve_repo_relocated_path(d_info["problems_path"]))
    k_rows = {
        str(r["problem_id"]): str(r.get("reference_answer") or r.get("answer") or "")
        for r in load_jsonl(_resolve_repo_relocated_path(d_info["answer_key_path"]))
    }
    trs = load_jsonl(STAGE2_TRACES_DIR / ds_name / "traces_k8.jsonl")
    sc_rows = load_jsonl(STAGE2_TRACES_DIR / ds_name / score_fname)
    raw_s_map, skip_k, pre_v = load_raw_score_rows(sc_rows)
    bun = assemble_trace_paths(
        p_rows,
        trs,
        raw_s_map,
        k_max=8,
        mode="strict",
        het_interleave=het_interleave,
        require_splits=True,
        pre_violations=pre_v,
        skipped_score_keys=skip_k,
    )
    paths: list[list[dict[str, Any]]] = []
    scores: list[list[float]] = []
    refs: list[str | None] = []
    for pid, seq in zip(bun.pids, bun.paths, strict=True):
        ref = k_rows.get(str(pid)) or seq[0].get("reference_answer")
        if grade_math:
            hits, _, _ = _grade_seq_traces(str(pid), seq, ref, angle_mode="strict", needs_audit_policy="keep_orig")
            gseq = _build_graded_seq(seq, hits)
        else:
            gseq = [dict(t) for t in seq]
        paths.append(gseq)
        scores.append([float(t["ep1_prob"]) for t in gseq])
        refs.append(ref)
    return {
        "pids": list(bun.pids),
        "gids": list(bun.gids),
        "paths": paths,
        "scores": scores,
        "refs": refs,
        "cal_pos": list(bun.cal_pos),
        "eval_pos": list(bun.eval_pos),
        "integrity": dict(bun.stats),
    }


def _run_step2(frozen: Mapping[str, Any]) -> dict[str, Any]:
    print("[Step 2] Math_Omni_Disjoint-500 (QwenPRM vs AltLlamaPRM + official 250/250)...", flush=True)
    # Cross-check against _load_stage2_queue_strict for P0 consistency
    q_ref_qwen = _load_stage2_queue_strict("Math_Omni_Disjoint", "qwen_prm_scores.jsonl", k_max=8, het_interleave=True)
    q_qwen = _load_stage2_with_official_splits("Math_Omni_Disjoint", "qwen_prm_scores.jsonl", het_interleave=True, grade_math=True)
    q_alt = _load_stage2_with_official_splits("Math_Omni_Disjoint", "llama_alt_prm_scores.jsonl", het_interleave=True, grade_math=True)

    if q_ref_qwen["pids"] != q_qwen["pids"] or q_qwen["pids"] != q_alt["pids"] or q_qwen["gids"] != q_alt["gids"]:
        raise AssertionError("Step 2 Math_Omni pids/gids mismatch")
    if [t["trace_key"] for s in q_qwen["paths"] for t in s] != [t["trace_key"] for s in q_alt["paths"] for t in s]:
        raise AssertionError("Step 2 Math_Omni trace ordering mismatch between QwenPRM and AltLlamaPRM")

    fpols = frozen["policies"]
    r_qwen, _ = _evaluate_standard_pool("Math_Omni_Disjoint_QwenPRM", q_qwen, fpols, het_tier1_agree=True)
    r_alt, _ = _evaluate_standard_pool("Math_Omni_Disjoint_AltLlamaPRM", q_alt, fpols, het_tier1_agree=True)

    return {
        "historical_external_verification_note": (
            "Math_Omni_Disjoint (n=500) is an external disjoint Omni-MATH test cohort with an official "
            "frozen stage2_split (250 cal / 250 eval, 0 GID overlap). Both frozen DevMath-711 threshold "
            "transfer (no target tuning) and 20x/official 250/250 recalibrations are reported."
        ),
        "official_stage2_split_counts": {"n_cal": len(q_qwen["cal_pos"]), "n_eval": len(q_qwen["eval_pos"])},
        "Math_Omni_Disjoint_QwenPRM": r_qwen,
        "Math_Omni_Disjoint_AltLlamaPRM": r_alt,
        "paired_qwen_vs_altllama": _build_paired_summary("Math_Omni_Disjoint_QwenPRM", r_qwen, "Math_Omni_Disjoint_AltLlamaPRM", r_alt),
    }


def _run_step3(frozen: Mapping[str, Any]) -> dict[str, Any]:
    print("[Step 3] CrossModel (het=True) & Homogeneous (het=False), with PRM & PRM-free...", flush=True)
    fpols = frozen["policies"]

    q_cm_ref = _load_stage2_queue_strict("CrossModel_GLM53_MiniMaxM31", "qwen_prm_scores.jsonl", k_max=8, het_interleave=True)
    q_cm_prm = _load_stage2_with_official_splits("CrossModel_GLM53_MiniMaxM31", "qwen_prm_scores.jsonl", het_interleave=True, grade_math=True)
    if q_cm_ref["pids"] != q_cm_prm["pids"]:
        raise AssertionError("CrossModel pids mismatch")
    q_cm_free = _build_prm_free_pool(q_cm_prm)

    q_ho_ref = _load_stage2_queue_strict("Homogeneous_Qwen36_35B", "qwen_prm_scores.jsonl", k_max=8, het_interleave=False)
    q_ho_prm = _load_stage2_with_official_splits("Homogeneous_Qwen36_35B", "qwen_prm_scores.jsonl", het_interleave=False, grade_math=True)
    if q_ho_ref["pids"] != q_ho_prm["pids"]:
        raise AssertionError("Homogeneous pids mismatch")
    q_ho_free = _build_prm_free_pool(q_ho_prm)

    r_cm_prm, _ = _evaluate_standard_pool("CrossModel_PRM", q_cm_prm, fpols, het_tier1_agree=True)
    r_cm_free, _ = _evaluate_standard_pool("CrossModel_PRMfree", q_cm_free, fpols, het_tier1_agree=True)
    r_ho_prm, _ = _evaluate_standard_pool("Homogeneous_PRM", q_ho_prm, fpols, het_tier1_agree=False)
    r_ho_free, _ = _evaluate_standard_pool("Homogeneous_PRMfree", q_ho_free, fpols, het_tier1_agree=False)

    return {
        "no_cross_pool_causal_attribution_note": (
            "CrossModel_GLM53_MiniMaxM31 (n=200) and Homogeneous_Qwen36_35B (n=200) are distinct problem pools; "
            "PRM vs PRM-free comparisons are paired strictly within each identical trace pool."
        ),
        "prm_free_masks": {
            "CrossModel": q_cm_free["prm_free_stats"],
            "Homogeneous": q_ho_free["prm_free_stats"],
        },
        "CrossModel_PRM": r_cm_prm,
        "CrossModel_PRMfree": r_cm_free,
        "Homogeneous_PRM": r_ho_prm,
        "Homogeneous_PRMfree": r_ho_free,
        "paired_within_crossmodel_prm_vs_free": _build_paired_summary("CrossModel_PRM", r_cm_prm, "CrossModel_PRMfree", r_cm_free),
        "paired_within_homogeneous_prm_vs_free": _build_paired_summary("Homogeneous_PRM", r_ho_prm, "Homogeneous_PRMfree", r_ho_free),
    }


def _run_step4(frozen: Mapping[str, Any]) -> dict[str, Any]:
    print("[Step 4] K32_Extension-60 stratified (H in {8,16,32}, B in {1,2,4})...", flush=True)
    s2_man = json.loads((STAGE2_DATA_DIR / "stage2_datasets_manifest.json").read_text(encoding="utf-8"))
    hi_ids = set(s2_man["k32_extension_ids"]["high_roi_hard_math"])
    lo_ids = set(s2_man["k32_extension_ids"]["low_roi_easy_math"])
    all_ids = hi_ids | lo_ids

    q_k32 = _load_stage2_queue_strict(
        "Math_Omni_Disjoint",
        "qwen_prm_scores.jsonl",
        k_max=32,
        het_interleave=True,
        prob_subset=all_ids,
        extra_trace_path=STAGE2_TRACES_DIR / "K32_Extension" / "traces_k32.jsonl",
        extra_score_path=STAGE2_TRACES_DIR / "K32_Extension" / "qwen_prm_scores.jsonl",
    )
    if len(q_k32["paths"]) != 60 or int(q_k32["integrity"].get("n_violations", -1)) != 0:
        raise AssertionError(f"Unexpected K32_Extension state: n={len(q_k32['paths'])}, integrity={q_k32['integrity']}")

    pids = q_k32["pids"]
    gids = q_k32["gids"]
    refs = q_k32["refs"]
    hi_mask = np.asarray([pid in hi_ids for pid in pids], dtype=bool)
    lo_mask = np.asarray([pid in lo_ids for pid in pids], dtype=bool)
    all_mask = np.ones(len(pids), dtype=bool)
    if int(np.sum(hi_mask)) != 30 or int(np.sum(lo_mask)) != 30:
        raise AssertionError("Expected 30 high_roi_hard_math and 30 low_roi_easy_math problems")

    min_ans = compute_min_answered_for_errors(alpha=ALPHA, delta=LTT_DELTA, n_hypotheses=N_HYP, max_errors=3)
    if min_ans[0] != 50:
        raise AssertionError(f"Unexpected min_answered[0]={min_ans[0]} != 50")

    fpols = frozen["policies"]
    # Evaluate P, S, K2_then_Exact, Exact_Stop (using frozen K6 tau=0.209011 and also K8 tau=0.755214) across H=8, 16, 32
    step4_policy_specs = [
        ("P", "P", float(fpols["P"]["parent_tau_val"])),
        ("S", "S", float(fpols["S"]["parent_tau_val"])),
        ("K2_then_Exact", "K2_then_Exact_Stop", float(fpols["K2_then_Exact8"]["parent_tau_val"])),
        ("Exact_Stop_k6tau", "Exact_Stop", float(fpols["K6"]["parent_tau_val"])),
        ("Exact_Stop_k8tau", "Exact_Stop", float(fpols["K8"]["parent_tau_val"])),
    ]

    by_horizon: dict[str, Any] = {}
    splits_60 = [_make_group_split_positions(gids, s) for s in range(N_SPLITS)]
    table_b_uncertifiable_check: dict[str, Any] = {}

    for h in (8, 16, 32):
        sub_p = [seq[:h] for seq in q_k32["paths"]]
        sub_s = [sc[:h] for sc in q_k32["scores"]]
        pre_h = precompute_full_depth_states(sub_p, sub_s, h, cluster_mode="v2_online", angle_mode="strict")
        taus_h = build_fixed40_grid(h, 1.0)
        p_cps = tuple(range(2, h + 1, 2))
        d_cps = tuple(range(2, h + 1))
        fx_split_last = (2,) * ((h - 2) // 2) + (1, 1)
        fx_2start = (2,) * (h // 2)
        fx_b4 = (4,) * (h // 4)
        common = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}

        # Cache full Fixed40 runs per unique policy_name so Exact_Stop isn't duplicated
        grid_cache: dict[str, dict[str, Any]] = {}
        for p_lbl, pname, _ in step4_policy_specs:
            if pname in grid_cache:
                continue
            par_g = evaluate_policy_grid_p0(sub_p, sub_s, p_cps, h, taus_h, pname, het_tier1_agree=True, precomputed=pre_h, **common)
            ser_g = evaluate_safe_parallel_grid(
                sub_p, sub_s, taus_h, parent_policy_name=pname, horizon=h, parent_checkpoints=p_cps,
                checkable_depths=d_cps, max_batch_size=None, het_tier1_agree=True, precomputed=pre_h,
                verify_against_serial=False, **common,
            )
            b2_g = evaluate_safe_parallel_grid(
                sub_p, sub_s, taus_h, parent_policy_name=pname, horizon=h, parent_checkpoints=p_cps,
                checkable_depths=d_cps, max_batch_size=2, het_tier1_agree=True, precomputed=pre_h,
                verify_against_serial=True, **common,
            )
            b4_g = evaluate_safe_parallel_grid(
                sub_p, sub_s, taus_h, parent_policy_name=pname, horizon=h, parent_checkpoints=p_cps,
                checkable_depths=d_cps, max_batch_size=4, het_tier1_agree=True, precomputed=pre_h,
                verify_against_serial=True, **common,
            )
            _assert_zero_mm(f"K32_H{h}/{pname}/serial_vs_parent", _count_grid_mismatches(ser_g, par_g), check_calls_tok=False)
            _assert_zero_mm(f"K32_H{h}/{pname}/B2_vs_serial", _count_grid_mismatches(b2_g, ser_g, check_calls_tok=True), check_calls_tok=True)
            _assert_zero_mm(f"K32_H{h}/{pname}/B4_vs_serial", _count_grid_mismatches(b4_g, ser_g, check_calls_tok=True), check_calls_tok=True)
            grid_cache[pname] = {
                "par": par_g,
                "ser": ser_g,
                "b2": b2_g,
                "b4": b4_g,
                "fx_last": _eval_fixed_schedule_from_serial(ser_g, sub_p, h, fx_split_last),
                "fx_2s": _eval_fixed_schedule_from_serial(ser_g, sub_p, h, fx_2start),
                "fx_b4": _eval_fixed_schedule_from_serial(ser_g, sub_p, h, fx_b4),
            }

            # Verify 50/50 split (n_cal=30) yields 0/20 Cal certifications
            full_kh = np.asarray([sum(int(t.get("total_tokens", 0)) for t in s[:h]) for s in sub_p], dtype=np.float64)
            n_cert_30 = 0
            for ci, ei in splits_60:
                ev = calibrate_ltt_arm_p0(
                    ser_g["acc"][:, ci], ser_g["corr"][:, ci], ser_g["tok"][:, ci],
                    ser_g["acc"][:, ei], ser_g["corr"][:, ei], ser_g["tok"][:, ei],
                    (ALPHA,), n_hypotheses=N_HYP, delta=LTT_DELTA, budget_cap=BUDGET_FRAC * float(np.mean(full_kh[ci])),
                )[ALPHA]
                if ev["certified"]:
                    n_cert_30 += 1
            table_b_uncertifiable_check[f"H{h}_{pname}"] = {
                "n_cal_per_split": len(splits_60[0][0]),
                "min_answered_for_e0": int(min_ans[0]),
                "n_cal_certified_out_of_20": n_cert_30,
                "theoretically_certifiable": False,
            }
            if n_cert_30 != 0:
                raise AssertionError(f"Expected 0/20 certifications at n_cal=30 < 50, got {n_cert_30}")

        arms_out: dict[str, Any] = {}
        for p_lbl, pname, tau_f in step4_policy_specs:
            # Exact frozen threshold evaluation [tau_f]
            par_f = evaluate_policy_grid_p0(sub_p, sub_s, p_cps, h, [tau_f], pname, het_tier1_agree=True, precomputed=pre_h, **common)
            ser_f = evaluate_safe_parallel_grid(
                sub_p, sub_s, [tau_f], parent_policy_name=pname, horizon=h, parent_checkpoints=p_cps,
                checkable_depths=d_cps, max_batch_size=None, het_tier1_agree=True, precomputed=pre_h,
                verify_against_serial=False, **common,
            )
            b2_f = evaluate_safe_parallel_grid(
                sub_p, sub_s, [tau_f], parent_policy_name=pname, horizon=h, parent_checkpoints=p_cps,
                checkable_depths=d_cps, max_batch_size=2, het_tier1_agree=True, precomputed=pre_h,
                verify_against_serial=True, **common,
            )
            b4_f = evaluate_safe_parallel_grid(
                sub_p, sub_s, [tau_f], parent_policy_name=pname, horizon=h, parent_checkpoints=p_cps,
                checkable_depths=d_cps, max_batch_size=4, het_tier1_agree=True, precomputed=pre_h,
                verify_against_serial=True, **common,
            )
            _assert_zero_mm(f"K32_H{h}/{p_lbl}/frozen_serial_vs_parent", _count_grid_mismatches(ser_f, par_f), check_calls_tok=False)
            _assert_zero_mm(f"K32_H{h}/{p_lbl}/frozen_B2_vs_serial", _count_grid_mismatches(b2_f, ser_f, check_calls_tok=True), check_calls_tok=True)
            _assert_zero_mm(f"K32_H{h}/{p_lbl}/frozen_B4_vs_serial", _count_grid_mismatches(b4_f, ser_f, check_calls_tok=True), check_calls_tok=True)

            fx_last_f = _eval_fixed_schedule_from_serial(ser_f, sub_p, h, fx_split_last)
            fx_2s_f = _eval_fixed_schedule_from_serial(ser_f, sub_p, h, fx_2start)
            fx_b4_f = _eval_fixed_schedule_from_serial(ser_f, sub_p, h, fx_b4)

            gc = grid_cache[pname]
            strat_out: dict[str, Any] = {}
            for s_name, mask in (("combined_60", all_mask), ("high_roi_hard_30", hi_mask), ("low_roi_easy_30", lo_mask)):
                par_rnd = np.maximum(1, par_f["exit_k"] // 2)
                par_ex = np.zeros_like(par_f["exit_k"])
                par_g_rnd = np.maximum(1, gc["par"]["exit_k"] // 2)
                par_g_ex = np.zeros_like(gc["par"]["exit_k"])
                skw = {"horizon": h, "prob_mask": mask}

                strat_out[s_name] = {
                    "n_problems": int(np.sum(mask)),
                    "modes": {
                        "parent": _pack_stratum_mode(
                            par_f["acc"], par_f["corr"], par_f["exit_k"], par_f["exit_k"], par_ex, par_rnd, par_f["tok"],
                            gc["par"]["acc"], gc["par"]["corr"], gc["par"]["exit_k"], gc["par"]["exit_k"], par_g_ex, par_g_rnd, gc["par"]["tok"], **skw,
                        ),
                        "serial_cert": _pack_stratum_mode(
                            ser_f["acc"], ser_f["corr"], ser_f["exit_k"], ser_f["calls_dispatched"], ser_f["extra_calls"], ser_f["n_rounds"], ser_f["tok"],
                            gc["ser"]["acc"], gc["ser"]["corr"], gc["ser"]["exit_k"], gc["ser"]["calls_dispatched"], gc["ser"]["extra_calls"], gc["ser"]["n_rounds"], gc["ser"]["tok"], **skw,
                        ),
                        "safe_batch_B2": _pack_stratum_mode(
                            b2_f["acc"], b2_f["corr"], b2_f["exit_k"], b2_f["calls_dispatched"], b2_f["extra_calls"], b2_f["n_rounds"], b2_f["tok"],
                            gc["b2"]["acc"], gc["b2"]["corr"], gc["b2"]["exit_k"], gc["b2"]["calls_dispatched"], gc["b2"]["extra_calls"], gc["b2"]["n_rounds"], gc["b2"]["tok"], **skw,
                        ),
                        "safe_batch_B4": _pack_stratum_mode(
                            b4_f["acc"], b4_f["corr"], b4_f["exit_k"], b4_f["calls_dispatched"], b4_f["extra_calls"], b4_f["n_rounds"], b4_f["tok"],
                            gc["b4"]["acc"], gc["b4"]["corr"], gc["b4"]["exit_k"], gc["b4"]["calls_dispatched"], gc["b4"]["extra_calls"], gc["b4"]["n_rounds"], gc["b4"]["tok"], **skw,
                        ),
                        "fixed_batch": _pack_stratum_mode(
                            ser_f["acc"], ser_f["corr"], ser_f["exit_k"], fx_last_f["calls_dispatched"], fx_last_f["extra_calls"], fx_last_f["n_rounds"], fx_last_f["tok"],
                            gc["ser"]["acc"], gc["ser"]["corr"], gc["ser"]["exit_k"], gc["fx_last"]["calls_dispatched"], gc["fx_last"]["extra_calls"], gc["fx_last"]["n_rounds"], gc["fx_last"]["tok"], **skw,
                        ),
                        "fixed_2start_on_td": _pack_stratum_mode(
                            ser_f["acc"], ser_f["corr"], ser_f["exit_k"], fx_2s_f["calls_dispatched"], fx_2s_f["extra_calls"], fx_2s_f["n_rounds"], fx_2s_f["tok"],
                            gc["ser"]["acc"], gc["ser"]["corr"], gc["ser"]["exit_k"], gc["fx_2s"]["calls_dispatched"], gc["fx_2s"]["extra_calls"], gc["fx_2s"]["n_rounds"], gc["fx_2s"]["tok"], **skw,
                        ),
                        "fixed_b4_on_td": _pack_stratum_mode(
                            ser_f["acc"], ser_f["corr"], ser_f["exit_k"], fx_b4_f["calls_dispatched"], fx_b4_f["extra_calls"], fx_b4_f["n_rounds"], fx_b4_f["tok"],
                            gc["ser"]["acc"], gc["ser"]["corr"], gc["ser"]["exit_k"], gc["fx_b4"]["calls_dispatched"], gc["fx_b4"]["extra_calls"], gc["fx_b4"]["n_rounds"], gc["fx_b4"]["tok"], **skw,
                        ),
                    },
                }

            arms_out[p_lbl] = {
                "policy_name": pname,
                "frozen_tau_val": tau_f,
                "grid_cells_checked": int(gc["ser"]["acc"].size),
                "output_mismatches": 0,
                "answer_mismatches": 0,
                "fixed_batch_schedule": list(fx_split_last),
                "fixed_2start_schedule": list(fx_2start),
                "fixed_b4_schedule": list(fx_b4),
                "strata": strat_out,
            }

        by_horizon[f"H{h}"] = {
            "horizon": h,
            "full_horizon_mean_tok": {
                "combined_60": round(float(np.mean([sum(int(t.get("total_tokens", 0)) for t in s[:h]) for s in sub_p])), 1),
                "high_roi_hard_30": round(float(np.mean([sum(int(t.get("total_tokens", 0)) for t in s[:h]) for s, m in zip(sub_p, hi_mask, strict=True) if m])), 1),
                "low_roi_easy_30": round(float(np.mean([sum(int(t.get("total_tokens", 0)) for t in s[:h]) for s, m in zip(sub_p, lo_mask, strict=True) if m])), 1),
            },
            "arms": arms_out,
        }

    return {
        "n_problems": 60,
        "strata_counts": {"high_roi_hard_math": 30, "low_roi_easy_math": 30},
        "table_b_certifiability_floor": {
            "alpha": ALPHA,
            "delta": LTT_DELTA,
            "n_hypotheses": N_HYP,
            "min_answered_for_errors": min_ans,
            "n_cal_in_50_50_split": 30,
            "verdict": "THEORETICALLY_UNCERTIFIABLE (n_cal=30 < 50; even 0 errors exceeds alpha=0.15 Clopper-Pearson UCB at M=320)",
            "empirical_zero_cert_checks": table_b_uncertifiable_check,
        },
        "by_horizon": by_horizon,
    }


def _build_canonical_nonmath_pool(
    name: str,
    bun: Any,
    key_map: Mapping[str, str],
    norm_fn: Callable[[Any], str | None],
) -> dict[str, Any]:
    """Build strictly causal canonical non-math pool with grader integrity audit."""
    paths: list[list[dict[str, Any]]] = []
    scores: list[list[float]] = []
    norm_refs: list[str | None] = []
    audit_matches = 0
    audit_total = 0
    n_truncated_or_empty = 0
    n_valid = 0
    audit_diffs: list[dict[str, Any]] = []

    for pid, seq in zip(bun.pids, bun.paths, strict=True):
        raw_ref = key_map.get(str(pid)) or seq[0].get("reference_answer")
        ref_n = norm_fn(raw_ref)
        norm_refs.append(ref_n)
        cseq: list[dict[str, Any]] = []
        sc: list[float] = []
        for tr in seq:
            nt = dict(tr)
            orig_corr = bool(tr.get("correct"))
            raw_ext = tr.get("extracted_answer")
            inv = _is_causal_invalid_trace(tr)
            ca = None if inv else norm_fn(raw_ext)
            if ca is None:
                n_truncated_or_empty += 1
                nt["extracted_answer"] = None
                nt["skip_prm"] = True
                nt["correct"] = False
                w = 0.0
            else:
                n_valid += 1
                nt["extracted_answer"] = ca
                nt["correct"] = bool(ref_n is not None and ca == ref_n)
                w = float(tr["ep1_prob"])
            audit_total += 1
            if nt["correct"] == orig_corr:
                audit_matches += 1
            elif len(audit_diffs) < 20:
                audit_diffs.append({
                    "trace_key": tr.get("trace_key"),
                    "raw_extracted": raw_ext,
                    "canonical_extracted": ca,
                    "raw_ref": raw_ref,
                    "norm_ref": ref_n,
                    "orig_correct": orig_corr,
                    "audited_correct": nt["correct"],
                })
            cseq.append(nt)
            sc.append(w)
        paths.append(cseq)
        scores.append(sc)

    return {
        "pids": list(bun.pids),
        "gids": list(bun.gids),
        "paths": paths,
        "scores": scores,
        "refs": norm_refs,
        "cal_pos": list(bun.cal_pos),
        "eval_pos": list(bun.eval_pos),
        "integrity": dict(bun.stats),
        "grader_audit": {
            "task": name,
            "n_problems": len(bun.pids),
            "n_traces_total": audit_total,
            "n_valid_canonical": n_valid,
            "n_invalid_or_empty_set_none": n_truncated_or_empty,
            "orig_correct_matches": audit_matches,
            "orig_correct_match_rate": round(audit_matches / max(1, audit_total), 6),
            "audit_diffs": audit_diffs,
        },
    }


def _run_step5(frozen: Mapping[str, Any]) -> dict[str, Any]:
    print("[Step 5] Independent non-math extension (GPQA-198, MMLU-Pro-200, HotpotQA-200)...", flush=True)
    fpols = frozen["policies"]

    # 1. GPQA-Diamond-198
    gp_p = load_jsonl(GPQA_DIR / "dataset" / "problems.jsonl")
    gp_k = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(GPQA_DIR / "dataset" / "answer_key.jsonl")}
    gp_m = load_jsonl(GPQA_META_PATH)
    gp_s = load_jsonl(GPQA_S2B_PATH)
    rs_gp, sk_gp, pv_gp = load_raw_score_rows(gp_s)
    bun_gp = assemble_trace_paths(
        gp_p, gp_m, rs_gp, k_max=8, mode="strict", het_interleave=True,
        pre_violations=pv_gp, skipped_score_keys=sk_gp,
    )
    if len(bun_gp.pids) != 198 or int(bun_gp.stats["n_violations"]) != 0:
        raise AssertionError(f"Unexpected GPQA assembly: {bun_gp.stats}")
    pool_gp_prm = _build_canonical_nonmath_pool("GPQA-Diamond-198", bun_gp, gp_k, lambda x: _normalize_mcq_letter(x, "ABCD"))

    # 2. Science_MCQ_MMLU_Pro-200
    mp_p = load_jsonl(STAGE2_DATA_DIR / "Science_MCQ_MMLU_Pro" / "problems.jsonl")
    mp_k = {
        str(r["problem_id"]): str(r.get("reference_answer") or r.get("answer") or "")
        for r in load_jsonl(STAGE2_DATA_DIR / "Science_MCQ_MMLU_Pro" / "answer_key.jsonl")
    }
    mp_t = load_jsonl(STAGE2_TRACES_DIR / "Science_MCQ_MMLU_Pro" / "traces_k8.jsonl")
    mp_s = load_jsonl(STAGE2_TRACES_DIR / "Science_MCQ_MMLU_Pro" / "qwen_prm_scores.jsonl")
    rs_mp, sk_mp, pv_mp = load_raw_score_rows(mp_s)
    bun_mp = assemble_trace_paths(
        mp_p, mp_t, rs_mp, k_max=8, mode="strict", het_interleave=True, require_splits=True,
        pre_violations=pv_mp, skipped_score_keys=sk_mp,
    )
    if len(bun_mp.pids) != 200 or int(bun_mp.stats["n_violations"]) != 0:
        raise AssertionError(f"Unexpected MMLU-Pro assembly: {bun_mp.stats}")
    pool_mp_prm = _build_canonical_nonmath_pool("Science_MCQ_MMLU_Pro-200", bun_mp, mp_k, lambda x: _normalize_mcq_letter(x, "ABCDEFGHIJ"))

    # 3. Open_MultiHop_QA_Hotpot-200
    hp_p = load_jsonl(STAGE2_DATA_DIR / "Open_MultiHop_QA_Hotpot" / "problems.jsonl")
    hp_k = {
        str(r["problem_id"]): str(r.get("reference_answer") or r.get("answer") or "")
        for r in load_jsonl(STAGE2_DATA_DIR / "Open_MultiHop_QA_Hotpot" / "answer_key.jsonl")
    }
    hp_t = load_jsonl(STAGE2_TRACES_DIR / "Open_MultiHop_QA_Hotpot" / "traces_k8.jsonl")
    hp_s = load_jsonl(STAGE2_TRACES_DIR / "Open_MultiHop_QA_Hotpot" / "general_verifier_scores.jsonl")
    rs_hp, sk_hp, pv_hp = load_raw_score_rows(hp_s)
    bun_hp = assemble_trace_paths(
        hp_p, hp_t, rs_hp, k_max=8, mode="strict", het_interleave=True, require_splits=True,
        pre_violations=pv_hp, skipped_score_keys=sk_hp,
    )
    if len(bun_hp.pids) != 200 or int(bun_hp.stats["n_violations"]) != 0:
        raise AssertionError(f"Unexpected HotpotQA assembly: {bun_hp.stats}")
    pool_hp_ver = _build_canonical_nonmath_pool("Open_MultiHop_QA_Hotpot-200", bun_hp, hp_k, _normalize_hotpot_qa)

    tasks_out: dict[str, Any] = {}
    for task_key, scorer_lbl, pool_scored in (
        ("GPQA_Diamond_198", "Stage2B_PRM", pool_gp_prm),
        ("Science_MCQ_MMLU_Pro_200", "QwenPRM", pool_mp_prm),
        ("Open_MultiHop_QA_Hotpot_200", "GeneralVerifier", pool_hp_ver),
    ):
        pool_free = _build_prm_free_pool(pool_scored, keep_legacy_correct=True)
        # Verify refs=None uses exact normalized canonical_answer == norm_ref without calling math SymPy grader
        res_scored, _ = _evaluate_standard_pool(
            f"{task_key}__{scorer_lbl}", pool_scored, fpols, het_tier1_agree=True,
            cluster_mode="legacy", refs_override=None,
        )
        res_free, _ = _evaluate_standard_pool(
            f"{task_key}__PRMfree", pool_free, fpols, het_tier1_agree=True,
            cluster_mode="legacy", refs_override=None,
        )
        tasks_out[task_key] = {
            "n_problems": len(pool_scored["pids"]),
            "n_cal_per_50_50_split": len(pool_scored["pids"]) // 2,
            "cluster_mode": "legacy",
            "grader_audit": pool_scored["grader_audit"],
            "prm_free_stats": pool_free["prm_free_stats"],
            "with_verifier": res_scored,
            "prm_free": res_free,
            "paired_verifier_vs_free": _build_paired_summary(
                f"{task_key}__{scorer_lbl}", res_scored, f"{task_key}__PRMfree", res_free
            ),
        }

    return {
        "isolation_note": "Strictly isolated from math main pool; zero pooling across GPQA, MMLU-Pro, and HotpotQA.",
        "tasks": tasks_out,
    }


def _fmt_exit_dist(ed: Mapping[str, float]) -> str:
    return ", ".join(f"k={k}:{v:.1f}%" for k, v in ed.items() if v > 0.0)


def _append_table_a_md(lines: list[str], title: str, ta: Mapping[str, Any]) -> None:
    lines.extend([
        f"#### {title} (`n={ta['n_problems']}`, `het={ta['het_tier1_agree']}`, `cluster={ta['cluster_mode']}`, 全网格 `{ta['total_grid_cells_checked']:,}` 格失配=`{ta['total_output_mismatches']}`)",
        "",
        "| 策略 (`tau`) | 执行方式 | 失配(输出/答案) | `C100` | 风险(%) | 拒答(%) | 均调用 | 额外调用 | 均轮次 | 均 Token | 退出深度分布 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for arm_lbl, a in ta["arms"].items():
        for m_lbl, m_key in (
            ("parent", "parent"),
            ("serial_cert (`T_D`)", "serial_cert"),
            ("safe_batch (`B=2`)", "safe_batch_B2"),
            ("safe_batch (`B=4`)", "safe_batch_B4"),
            (f"fixed_batch (`{','.join(map(str, a['fixed_batch_schedule']))}`)", "fixed_batch"),
        ):
            r = a["modes"][m_key]["frozen_tau"]
            rsk_s = f"{r['risk_pct']:.2f}" if r["risk_pct"] is not None else "NA"
            lines.append(
                f"| `{arm_lbl}` (`{a['frozen_tau_val']:.4f}`) | {m_lbl} | {r['output_mismatches']}/{r['answer_mismatches']} | "
                f"{r['c100']:.2f} | {rsk_s} | {r['abstention_pct']:.2f} | "
                f"{r['mean_calls_dispatched']:.3f} | {r['mean_extra_calls']:.3f} | {r['mean_rounds']:.2f} | "
                f"{r['mean_tok']:.0f} | {_fmt_exit_dist(r['exit_distribution'])} |"
            )
    lines.append("")


def _append_table_b_md(lines: list[str], title: str, tb: Mapping[str, Any]) -> None:
    lines.extend([
        f"#### {title} (`20× 50/50 GID-Disjoint`, `α=15%, M=320, ≤0.65×K8`)",
        "",
        "| 策略 | 执行方式 | Cal认证 | Eval预算 | Eval风险 | 全达标 (`/20`) | `full_c100` | `cond_c100` | `cond_risk(%)` | `cond_mean_tok` | `frac_k8` | 官方 `stage2_split` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for arm_lbl, a in tb["arms"].items():
        for m_lbl, m_key in (("parent", "parent"), ("T_D (serial/B2/B4)", "td_serial_b2_b4"), ("fixed_batch", "fixed_batch")):
            r = a[m_key]
            cc_s = f"{r['cond_c100']:.2f}" if r["cond_c100"] is not None else "NA"
            rk_s = f"{r['cond_risk_pct']:.2f}" if r["cond_risk_pct"] is not None else "NA"
            tk_s = f"{r['cond_mean_tok']:.0f}" if r["cond_mean_tok"] is not None else "NA"
            fk_s = f"{r['frac_k8']:.4f}" if r["frac_k8"] is not None else "NA"
            off = r.get("official_stage2_split")
            if off is not None:
                o_rsk = f"{off['risk_pct']:.2f}%" if off["risk_pct"] is not None else "NA"
                off_s = f"{'PASS' if off['feasible'] else 'FAIL'} (`C100={off['c100']:.1f}`, `risk={o_rsk}`, `frac={off['frac_k8']:.3f}`)"
            else:
                off_s = "-"
            lines.append(
                f"| `{arm_lbl}` | {m_lbl} | {r['n_cal_certified']}/20 | {r['n_eval_budget_ok']}/20 | {r['n_eval_risk_ok']}/20 | "
                f"**{r['n_feasible']}/20** | {r['full_c100']:.2f} | {cc_s} | {rk_s} | {tk_s} | {fk_s} | {off_s} |"
            )
    lines.append("")


def _append_paired_md(lines: list[str], title: str, pair: Mapping[str, Any]) -> None:
    lines.extend([
        f"#### {title}（配对比较：`{pair['arm_a']}` vs `{pair['arm_b']}`）",
        "",
        "| 策略 | 同冻结门槛 `C100` (`A / B / Δ`) | 同门槛风险 (`A / B`) | 同门槛调用 (`A / B`) | 重新校准 `T_D` 共同可行 (`/20`) | 共同可行 `ΔC100` | 共同可行 `tok` 比 (`A/B`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pol, d in pair["by_policy"].items():
        ft = d["frozen_tau"]
        ra = f"{ft['a_risk_pct']:.2f}%" if ft["a_risk_pct"] is not None else "NA"
        rb = f"{ft['b_risk_pct']:.2f}%" if ft["b_risk_pct"] is not None else "NA"
        rc = d.get("recalibrated_td_b2", {})
        jf = rc.get("jointly_feasible", 0)
        dc = f"{rc['delta_c100_pp']:+.2f}" if "delta_c100_pp" in rc else "NA"
        tr = f"{rc['tok_ratio_a_over_b']:.4f}×" if "tok_ratio_a_over_b" in rc else "NA"
        lines.append(
            f"| `{pol}` | {ft['a_c100']:.2f} / {ft['b_c100']:.2f} (`{ft['delta_c100_pp_a_minus_b']:+.2f}`) | "
            f"{ra} / {rb} | {ft['a_calls']:.2f} / {ft['b_calls']:.2f} | **{jf}/20** | {dc} | {tr} |"
        )
    lines.append("")


def _write_p4_report(payload: Mapping[str, Any]) -> None:
    fr = payload["frozen_devmath711_thresholds"]
    s1 = payload["step1_devmath711_and_paired571"]
    s2 = payload["step2_math_omni_disjoint"]
    s3 = payload["step3_crossmodel_and_homogeneous"]
    s4 = payload["step4_k32_extension_stratified"]
    s5 = payload["step5_nonmath_extension"]

    lines: list[str] = [
        "# WP19 P4：五步分层泛化与失败边界验证报告",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}` · **耗时**：`{payload['elapsed_s']}s`",
        "- **严格纪律**：全程 `0 API / 0 GPU`；不修改任何基准只读目录；严格分离 **Table A（同冻结门槛·决策保持执行）** 与 **Table B（重新校准 50/50 GID-disjoint 划分）**；如实保留全部零收益与负结果。",
        "",
        "## 0. DevMath-711 唯一冻结工作点锁定（`p_adapt, M=320, α=0.15, ≤0.65×K8`）",
        "",
        f"- 规则：{fr['criterion']}（DevMath-711 `K8` 均值 = `{fr['dev_k8_mean_tok']:.1f}` token，`0.65×K8` 上限 = `{fr['dev_budget_cap_065x']:.1f}`）。",
        "",
        "| 策略 | `parent` 索引 (`τ`) | `serial_TD` 索引 (`τ`) | 一致性 | Dev 覆盖率 | Dev `C100` | Dev 风险 | Dev UCB | `parent` 均 Token | `serial_TD` 均 Token |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lbl, p in fr["policies"].items():
        lines.append(
            f"| `{lbl}` | `idx={p['parent_tau_idx']}` (`{p['parent_tau_val']:.6f}`) | "
            f"`idx={p['serial_td_tau_idx']}` (`{p['serial_td_tau_val']:.6f}`) | "
            f"{'相同' if p['parent_equals_serial_idx'] else '不同'} | {p['dev_pooled_coverage_pct']:.2f}% | "
            f"{p['dev_pooled_c100']:.2f} | {p['dev_pooled_risk_pct']:.2f}% | {p['dev_pooled_cal_ucb_pct']:.2f}% | "
            f"{p['dev_parent_mean_tok']:.0f} | {p['dev_serial_td_mean_tok']:.0f} |"
        )
    lines.append("")

    # Step 1
    lines.extend(["## 第一步：DevMath-711 (`p_adapt`) 与配对 571 子集 (`p_adapt` vs `p_zs`)", ""])
    lines.append(
        f"- 配对 571 子集（不含无 `p_zs` 的 `B1_New140`）：`identical_pids_gids_traces={s1['paired_571_integrity']['identical_pids_gids_traces']}`，共享相同 20 组 GID-disjoint 划分。"
    )
    fc = s1["full8_1to8_control_on_devmath711"]
    lines.append(
        f"- `Full8` (`parent=(8,)`, `D=(1..8)`) 对照：`{fc['cells_checked']:,}` 格失配=`{fc['output_mismatches']}`，额外调用=`{fc['extra_calls']}`，Fixed40 均值调用=`{fc['fixed40_mean_calls_serial']:.3f}`，轮次 `B2={fc['fixed40_mean_rounds_b2']:.2f}` / `B4={fc['fixed40_mean_rounds_b4']:.2f}`。"
    )
    lines.append("")
    _append_table_a_md(lines, "Step 1 Table A-1 · DevMath-711 (`p_adapt`)", s1["DevMath711_padapt"]["table_a"])
    _append_table_b_md(lines, "Step 1 Table B-1 · DevMath-711 (`p_adapt`)", s1["DevMath711_padapt"]["table_b"])
    _append_table_a_md(lines, "Step 1 Table A-2 · Paired DevMath-571 (`p_adapt`)", s1["DevMath571_padapt"]["table_a"])
    _append_table_a_md(lines, "Step 1 Table A-3 · Paired DevMath-571 (`p_zs`)", s1["DevMath571_pzs"]["table_a"])
    _append_table_b_md(lines, "Step 1 Table B-2 · Paired DevMath-571 (`p_adapt`)", s1["DevMath571_padapt"]["table_b"])
    _append_table_b_md(lines, "Step 1 Table B-3 · Paired DevMath-571 (`p_zs`)", s1["DevMath571_pzs"]["table_b"])
    _append_paired_md(lines, "Step 1 配对比较 · DevMath-571 `p_adapt` vs `p_zs`", s1["paired_571_padapt_vs_pzs"])

    # Step 2
    lines.extend(["## 第二步：`Math_Omni_Disjoint-500`（历史外部验证 · 同题换评分器 `QwenPRM` vs `AltLlamaPRM`）", ""])
    lines.append(f"- 说明：{s2['historical_external_verification_note']}")
    lines.append("")
    _append_table_a_md(lines, "Step 2 Table A-1 · `Math_Omni_Disjoint` (`QwenPRM`, 冻结 Dev 门槛迁移)", s2["Math_Omni_Disjoint_QwenPRM"]["table_a"])
    _append_table_a_md(lines, "Step 2 Table A-2 · `Math_Omni_Disjoint` (`AltLlamaPRM`, 冻结 Dev 门槛迁移)", s2["Math_Omni_Disjoint_AltLlamaPRM"]["table_a"])
    _append_table_b_md(lines, "Step 2 Table B-1 · `Math_Omni_Disjoint` (`QwenPRM`, 20× & 官方 250/250)", s2["Math_Omni_Disjoint_QwenPRM"]["table_b"])
    _append_table_b_md(lines, "Step 2 Table B-2 · `Math_Omni_Disjoint` (`AltLlamaPRM`, 20× & 官方 250/250)", s2["Math_Omni_Disjoint_AltLlamaPRM"]["table_b"])
    _append_paired_md(lines, "Step 2 配对比较 · `QwenPRM` vs `AltLlamaPRM`", s2["paired_qwen_vs_altllama"])

    # Step 3
    lines.extend(["## 第三步：异构 `CrossModel-200` (`het=True`) 与同构 `Homogeneous-200` (`het=False`) · 有 PRM 与无 PRM", ""])
    lines.append(f"- 边界纪律：{s3['no_cross_pool_causal_attribution_note']}")
    lines.append(f"- 无 PRM 因果掩码统计：`CrossModel` = `{s3['prm_free_masks']['CrossModel']}`；`Homogeneous` = `{s3['prm_free_masks']['Homogeneous']}`。")
    lines.append("")
    _append_table_a_md(lines, "Step 3 Table A-1 · `CrossModel_GLM53_MiniMaxM31` (有 PRM)", s3["CrossModel_PRM"]["table_a"])
    _append_table_a_md(lines, "Step 3 Table A-2 · `CrossModel_GLM53_MiniMaxM31` (无 PRM)", s3["CrossModel_PRMfree"]["table_a"])
    _append_table_b_md(lines, "Step 3 Table B-1 · `CrossModel_GLM53_MiniMaxM31` (有 PRM)", s3["CrossModel_PRM"]["table_b"])
    _append_table_b_md(lines, "Step 3 Table B-2 · `CrossModel_GLM53_MiniMaxM31` (无 PRM)", s3["CrossModel_PRMfree"]["table_b"])
    _append_paired_md(lines, "Step 3 配对比较 · `CrossModel` 有 PRM vs 无 PRM", s3["paired_within_crossmodel_prm_vs_free"])
    _append_table_a_md(lines, "Step 3 Table A-3 · `Homogeneous_Qwen36_35B` (`het=False`, 有 PRM)", s3["Homogeneous_PRM"]["table_a"])
    _append_table_a_md(lines, "Step 3 Table A-4 · `Homogeneous_Qwen36_35B` (`het=False`, 无 PRM)", s3["Homogeneous_PRMfree"]["table_a"])
    _append_table_b_md(lines, "Step 3 Table B-3 · `Homogeneous_Qwen36_35B` (`het=False`, 有 PRM)", s3["Homogeneous_PRM"]["table_b"])
    _append_table_b_md(lines, "Step 3 Table B-4 · `Homogeneous_Qwen36_35B` (`het=False`, 无 PRM)", s3["Homogeneous_PRMfree"]["table_b"])
    _append_paired_md(lines, "Step 3 配对比较 · `Homogeneous` 有 PRM vs 无 PRM", s3["paired_within_homogeneous_prm_vs_free"])

    # Step 4
    lines.extend(["## 第四步：`K32_Extension-60` 分层扩展 (`H ∈ {8, 16, 32}`, `B ∈ {1, 2, 4}`)", ""])
    tb_floor = s4["table_b_certifiability_floor"]
    lines.append(
        f"- **Table B 理论不可认证声明**：`α=15%, δ=10%, M=320` 下 0/1/2/3 个错误至少需 `{tb_floor['min_answered_for_errors']}` 个已答样本；"
        f"60 题作 50/50 划分仅得 `n_cal = {tb_floor['n_cal_in_50_50_split']} < 50`，实测所有配置 20/20 次划分 Cal 认证均 = **0/20**（{tb_floor['verdict']}）。因此不在 30 题 Cal 上虚构重校准通过率，仅以 Table A 固定工作点与全网格检验无损节省、并行轮次压缩及额外调用。"
    )
    lines.append("")
    for h_key in ("H8", "H16", "H32"):
        hb = s4["by_horizon"][h_key]
        lines.extend([
            f"### `K32_Extension` · `{h_key}`（全 {hb['horizon']} 轮均 Token：合计 `{hb['full_horizon_mean_tok']['combined_60']:.0f}` / Hard30 `{hb['full_horizon_mean_tok']['high_roi_hard_30']:.0f}` / Easy30 `{hb['full_horizon_mean_tok']['low_roi_easy_30']:.0f}`）",
            "",
            "| 策略 (`τ`) | 分层 (`n`) | 执行方式 | 失配 | `C100` | 风险(%) | 均调用 | 额外调用 | 均轮次 | 均 Token |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for p_lbl, a in hb["arms"].items():
            for s_lbl, s_key in (("Combined (60)", "combined_60"), ("high_roi_hard (30)", "high_roi_hard_30"), ("low_roi_easy (30)", "low_roi_easy_30")):
                st = a["strata"][s_key]["modes"]
                for m_lbl, m_key in (
                    ("parent", "parent"),
                    ("serial `T_D`", "serial_cert"),
                    ("safe `B=2`", "safe_batch_B2"),
                    ("safe `B=4`", "safe_batch_B4"),
                    (f"fixed `{','.join(map(str, a['fixed_batch_schedule']))}`", "fixed_batch"),
                    (f"fixed_B4 `{','.join(map(str, a['fixed_b4_schedule']))}`", "fixed_b4_on_td"),
                ):
                    r = st[m_key]["frozen_tau"]
                    rsk_s = f"{r['risk_pct']:.2f}" if r["risk_pct"] is not None else "NA"
                    lines.append(
                        f"| `{p_lbl}` (`{a['frozen_tau_val']:.4f}`) | {s_lbl} | {m_lbl} | {r['output_mismatches']}/{r['answer_mismatches']} | "
                        f"{r['c100']:.2f} | {rsk_s} | {r['mean_calls_dispatched']:.2f} | {r['mean_extra_calls']:.2f} | "
                        f"{r['mean_rounds']:.2f} | {r['mean_tok']:.0f} |"
                    )
        lines.append("")

    # Step 5
    lines.extend(["## 第五步：独立非数学任务扩展（`GPQA-Diamond-198` · `MMLU-Pro-200` · `HotpotQA-200`）", ""])
    lines.append(f"- 严格隔离：{s5['isolation_note']} 全部使用任务专用规范化器 + `cluster_mode='legacy'` + 严格等值评分 `canonical_answer == normalized_ref`。")
    lines.append("")
    for t_key, tb_data in s5["tasks"].items():
        ga = tb_data["grader_audit"]
        lines.extend([
            f"### 任务：`{t_key}` (`n={tb_data['n_problems']}`, `n_cal={tb_data['n_cal_per_50_50_split']} >= 50`)",
            "",
            f"- 评分一致性审计：与原始 `tr['correct']` 一致率 = **`{ga['orig_correct_matches']}/{ga['n_traces_total']}`** (`{100.0 * ga['orig_correct_match_rate']:.3f}%`)；有效规范轨迹 = `{ga['n_valid_canonical']}`，截断/空答案置 `None` = `{ga['n_invalid_or_empty_set_none']}`；无 PRM 统计 = `{tb_data['prm_free_stats']}`。",
        ])
        if ga["audit_diffs"]:
            lines.append(f"- 审计差异样本：`{ga['audit_diffs'][0]}`")
        lines.append("")
        _append_table_a_md(lines, f"Step 5 Table A · `{t_key}` (有评分器)", tb_data["with_verifier"]["table_a"])
        _append_table_a_md(lines, f"Step 5 Table A · `{t_key}` (无 PRM `1.0/0.0`)", tb_data["prm_free"]["table_a"])
        _append_table_b_md(lines, f"Step 5 Table B · `{t_key}` (有评分器)", tb_data["with_verifier"]["table_b"])
        _append_table_b_md(lines, f"Step 5 Table B · `{t_key}` (无 PRM `1.0/0.0`)", tb_data["prm_free"]["table_b"])
        _append_paired_md(lines, f"Step 5 配对比较 · `{t_key}` 有评分器 vs 无 PRM", tb_data["paired_verifier_vs_free"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "P4_GENERALIZATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cohorts = load_all_diagnostic_cohorts()
    pool711 = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    frozen = _build_frozen_dev_thresholds(pool711)

    step1 = _run_step1(cohorts, frozen)
    step2 = _run_step2(frozen)
    step3 = _run_step3(frozen)
    step4 = _run_step4(frozen)
    step5 = _run_step5(frozen)

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload: dict[str, Any] = {
        "schema_version": "wp19_p4_generalization_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": elapsed_s,
        "provenance": build_provenance_manifest(
            code_paths=[
                __file__,
                REPO_ROOT / "src" / "sharppar" / "parallel" / "sharp_parallel.py",
                REPO_ROOT / "src" / "sharppar" / "parallel" / "baselines_p1.py",
                REPO_ROOT / "src" / "sharppar" / "parallel" / "certification.py",
                REPO_ROOT / "src" / "sharppar" / "parallel" / "integrity.py",
                REPO_ROOT / "src" / "sharppar" / "parallel" / "policy_engine.py",
                REPO_ROOT / "src" / "sharppar" / "parallel" / "stopping_theory.py",
            ],
            input_paths={
                "stage2_manifest": STAGE2_DATA_DIR / "stage2_datasets_manifest.json",
                "math_omni_qwen": STAGE2_TRACES_DIR / "Math_Omni_Disjoint" / "qwen_prm_scores.jsonl",
                "math_omni_alt": STAGE2_TRACES_DIR / "Math_Omni_Disjoint" / "llama_alt_prm_scores.jsonl",
                "crossmodel_qwen": STAGE2_TRACES_DIR / "CrossModel_GLM53_MiniMaxM31" / "qwen_prm_scores.jsonl",
                "homogeneous_qwen": STAGE2_TRACES_DIR / "Homogeneous_Qwen36_35B" / "qwen_prm_scores.jsonl",
                "k32_traces": STAGE2_TRACES_DIR / "K32_Extension" / "traces_k32.jsonl",
                "gpqa_problems": GPQA_DIR / "dataset" / "problems.jsonl",
                "gpqa_meta": GPQA_META_PATH,
                "gpqa_s2b": GPQA_S2B_PATH,
                "mmlu_pro_qwen": STAGE2_TRACES_DIR / "Science_MCQ_MMLU_Pro" / "qwen_prm_scores.jsonl",
                "hotpot_verifier": STAGE2_TRACES_DIR / "Open_MultiHop_QA_Hotpot" / "general_verifier_scores.jsonl",
            },
            config={
                "alpha": ALPHA,
                "budget_frac": BUDGET_FRAC,
                "n_hypotheses": N_HYP,
                "n_splits": N_SPLITS,
                "delta": LTT_DELTA,
            },
            seeds={"split_seeds": list(range(N_SPLITS))},
        ),
        "frozen_devmath711_thresholds": frozen,
        "step1_devmath711_and_paired571": step1,
        "step2_math_omni_disjoint": step2,
        "step3_crossmodel_and_homogeneous": step3,
        "step4_k32_extension_stratified": step4,
        "step5_nonmath_extension": step5,
    }

    _write_json(OUT_DIR / "p4_generalization.json", payload)
    _write_p4_report(payload)
    print(f"WP19 P4 generalization completed in {elapsed_s}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
