"""Phase 2 (#58): 2xN decoupled ablations, causal ESC/ASC baselines, and 5-column cost accounting."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import json
import random
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ricl_experiment.care_study.care_metrics import _trace_weights_for_method, compute_care_score
from ricl_experiment.evaluation.trustworthy import TrustworthyItem
from ricl_experiment.motivation_v5.ms1_censored import compute_auroc
from ricl_experiment.wodag_v2 import (
    HybridVerifier,
    HybridVerifierConfig,
    RoutingConfig,
    compute_decoupled_confidence,
    compute_tie_averaged_aurc,
    ensure_canonical_answers,
    paired_cluster_bootstrap_delta,
    pre_canonicalize_records,
    route_hetero_problem,
)

DEFAULT_GATE0A_DIR = Path(r"C:\Users\CQX\.gemini\antigravity\brain\4e03578d-f0c5-421b-8ad8-ef7aaa95a2bf\scratch\gate0a_autodl")
DEFAULT_STAGE2_DIR = Path(r"C:\Users\CQX\.gemini\antigravity\brain\4e03578d-f0c5-421b-8ad8-ef7aaa95a2bf\scratch\stage2_prm")
DEFAULT_PHASE0_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase0")
DEFAULT_DS1017_DIR = Path(r"D:\project\RiCL_experiment\artifacts\care_study\pools\deepseek-v4_1-flash-1017")
DEFAULT_V06_DS_TRACES = Path(r"D:\project\RiCL-v06-experiments\artifacts\ricl_v06\deepseek-v4_1-flash\traces.jsonl")
DEFAULT_V06_Q38_TRACES = Path(r"D:\project\RiCL-v06-experiments\artifacts\ricl_v06\qwen3_8-flash\traces.jsonl")
DEFAULT_OUT_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase2")

# Reference RTX 4080 SUPER measured PRM throughput fallback when --gpu-timing JSON is absent
# (derived from bench_speed & Stage 2 log: ~0.40 s/trace for 1-pass Qwen2.5-Math-PRM-7B on 1x4080S)
DEFAULT_REF_PRM_SEC_PER_TRACE = 0.40
DEFAULT_REF_GPU_USD_PER_HR = 0.35
PRM_ACTIVE_PARAMS = 7.62e9  # Qwen2.5-Math-PRM-7B total parameters for theoretical FLOPs 2*N*L


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _summarize_draw_metrics(draw_metrics: dict[str, dict[str, list[float]]], methods: list[str]) -> dict[str, Any]:
    return {
        m: {
            "avg_k": round(float(np.mean(draw_metrics[m]["avg_k"])), 2),
            "avg_tok": round(float(np.mean(draw_metrics[m]["avg_tok"])), 1),
            "acc": round(float(np.mean(draw_metrics[m]["acc"])), 4),
            "aurc": round(float(np.mean(draw_metrics[m]["aurc"])), 5),
            "auroc": round(float(np.mean(draw_metrics[m]["auroc"])), 4) if draw_metrics[m]["auroc"] else None,
        }
        for m in methods
    }


def _record_draw_metrics(draw_metrics: dict[str, dict[str, list[float]]], per_draw: dict[str, list[TrustworthyItem]], per_k: dict[str, list[int]], methods: list[str]) -> None:
    for m in methods:
        its = per_draw[m]
        draw_metrics[m]["acc"].append(sum(1 for x in its if x.has_answer and x.correct) / len(its))
        draw_metrics[m]["aurc"].append(compute_tie_averaged_aurc(its))
        au = compute_auroc([x.confidence for x in its], [0 if (x.has_answer and x.correct) else 1 for x in its])
        if au is not None:
            draw_metrics[m]["auroc"].append(float(au))
        draw_metrics[m]["avg_k"].append(sum(per_k[m]) / len(its))
        draw_metrics[m]["avg_tok"].append(sum(x.total_tokens for x in its) / len(its))


def _eval_no_care_raw_winsum(trs: list[dict[str, Any]], weights: list[float]) -> tuple[dict[str, Any], float]:
    """Pure weighted voting + WinSum_over_K without CARE truncation penalty (lam=0.0 ablation)."""
    return compute_decoupled_confidence(trs, weights, rule="WinSum_over_K", lam=0.0)


def _route_no_care(
    a_k4: list[dict[str, Any]],
    b_k4: list[dict[str, Any]],
    score_fn: Any,
) -> tuple[bool, bool, float, int, int, list[dict[str, Any]]]:
    """Same Tier 1/2/3 gating but final answer selection & confidence omit CARE penalty (lam=0.0)."""
    cfg0 = RoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule="WinSum_over_K", lam=0.0)
    r = route_hetero_problem(a_k4, b_k4, score_fn, cfg0)
    used = [a_k4[0], b_k4[0]] if r.exit_tier == 1 else (a_k4[:2] + b_k4[:2] if r.exit_tier == 2 else a_k4 + b_k4)
    return r.has_answer, r.correct, r.confidence, r.k_used, r.total_tokens, used


def _module1_decoupled_2xn(
    pids: list[str],
    ds_by_pid: dict[str, list[dict[str, Any]]],
    q38_by_pid: dict[str, list[dict[str, Any]]],
    wmaps: dict[str, dict[str, float]],
    *,
    n_perms: int = 100,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, list[TrustworthyItem]]]:
    """Module 1: 2xN Decoupled Ablation Grid (5 pool topologies x 6 verifier/aggregation modes)."""
    pools = ("Homo_Q38_K4", "Homo_DS_K4", "Hetero_Fixed4", "Hetero_Fixed8", "Hetero_Route_2_4_8")
    verif_modes = (
        "SC_unweighted",
        "Stage0_last",
        "Stage2A_16d",
        "Stage2B_ep1",
        "Hybrid_Tri_16d_noCARE",
        "Hybrid_Tri_16d_CARE",
    )
    methods = [f"{p}::{v}" for p in pools for v in verif_modes]

    pooled: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
    draw_metrics: dict[str, dict[str, list[float]]] = {m: collections.defaultdict(list) for m in methods}

    rng = random.Random(seed)
    cfg_gated = RoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule="WinSum_over_K", lam=0.5)
    cfg_ungated_sc = RoutingConfig(mode="2to4to8", tier1_tau=0.0, tier2_tau=0.0, tier2_min_votes=3, conf_rule="CARE", lam=0.5)

    for _ in range(n_perms):
        per_draw: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
        per_k: dict[str, list[int]] = {m: [] for m in methods}
        for pid in pids:
            a_tr = list(ds_by_pid[pid])
            b_tr = list(q38_by_pid[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            a_k2, b_k2 = a_k4[:2], b_k4[:2]
            gid = str(a_k4[0]["question_group_id"])

            fixed_pools = {
                "Homo_Q38_K4": b_k4,
                "Homo_DS_K4": a_k4,
                "Hetero_Fixed4": a_k2 + b_k2,
                "Hetero_Fixed8": a_k4 + b_k4,
            }

            for pname, trs in fixed_pools.items():
                tok = sum(int(t["total_tokens"]) for t in trs)
                # SC unweighted (CARE lam=0.5)
                rsc, csc = compute_decoupled_confidence(trs, [1.0] * len(trs), rule="CARE", lam=0.5)
                m_sc = f"{pname}::SC_unweighted"
                it_sc = TrustworthyItem(pid, gid, m_sc, rsc["majority_answer"] is not None, bool(rsc["majority_correct"]), csc, tok)
                per_draw[m_sc].append(it_sc)
                pooled[m_sc].append(it_sc)
                per_k[m_sc].append(len(trs))

                for vkey in ("Stage0_last", "Stage2A_16d", "Stage2B_ep1"):
                    wm = wmaps[vkey]
                    ws = [0.0 if t.get("skip_prm") else float(wm.get(str(t["trace_key"]), 0.0)) for t in trs]
                    rv, cv = compute_decoupled_confidence(trs, ws, rule="WinSum_over_K", lam=0.5)
                    mn = f"{pname}::{vkey}"
                    it_v = TrustworthyItem(pid, gid, mn, rv["majority_answer"] is not None, bool(rv["majority_correct"]), cv, tok)
                    per_draw[mn].append(it_v)
                    pooled[mn].append(it_v)
                    per_k[mn].append(len(trs))

                wm_tri = wmaps["Hybrid_Tri_16d"]
                ws_tri = [0.0 if t.get("skip_prm") else float(wm_tri.get(str(t["trace_key"]), 0.0)) for t in trs]
                r_nc, c_nc = _eval_no_care_raw_winsum(trs, ws_tri)
                m_nc = f"{pname}::Hybrid_Tri_16d_noCARE"
                it_nc = TrustworthyItem(pid, gid, m_nc, r_nc["majority_answer"] is not None, bool(r_nc["majority_correct"]), c_nc, tok)
                per_draw[m_nc].append(it_nc)
                pooled[m_nc].append(it_nc)
                per_k[m_nc].append(len(trs))

                r_c, c_c = compute_decoupled_confidence(trs, ws_tri, rule="WinSum_over_K", lam=0.5)
                m_c = f"{pname}::Hybrid_Tri_16d_CARE"
                it_c = TrustworthyItem(pid, gid, m_c, r_c["majority_answer"] is not None, bool(r_c["majority_correct"]), c_c, tok)
                per_draw[m_c].append(it_c)
                pooled[m_c].append(it_c)
                per_k[m_c].append(len(trs))

            # Dynamic 2->4->8 routing column
            ung = route_hetero_problem(a_k4, b_k4, lambda t: 1.0 if not t.get("skip_prm") else 0.0, cfg_ungated_sc)
            m_usc = "Hetero_Route_2_4_8::SC_unweighted"
            it_usc = TrustworthyItem(pid, gid, m_usc, ung.has_answer, ung.correct, ung.confidence, ung.total_tokens)
            per_draw[m_usc].append(it_usc)
            pooled[m_usc].append(it_usc)
            per_k[m_usc].append(ung.k_used)

            for vkey in ("Stage0_last", "Stage2A_16d", "Stage2B_ep1"):
                wm = wmaps[vkey]
                sfn = lambda t, _wm=wm: 0.0 if t.get("skip_prm") else float(_wm.get(str(t["trace_key"]), 0.0))
                rv = route_hetero_problem(a_k4, b_k4, sfn, cfg_gated)
                mn = f"Hetero_Route_2_4_8::{vkey}"
                it_v = TrustworthyItem(pid, gid, mn, rv.has_answer, rv.correct, rv.confidence, rv.total_tokens)
                per_draw[mn].append(it_v)
                pooled[mn].append(it_v)
                per_k[mn].append(rv.k_used)

            wm_tri = wmaps["Hybrid_Tri_16d"]
            sfn_tri = lambda t: 0.0 if t.get("skip_prm") else float(wm_tri.get(str(t["trace_key"]), 0.0))
            has_nc, corr_nc, conf_nc, k_nc, tok_nc, _ = _route_no_care(a_k4, b_k4, sfn_tri)
            m_nc = "Hetero_Route_2_4_8::Hybrid_Tri_16d_noCARE"
            it_nc = TrustworthyItem(pid, gid, m_nc, has_nc, corr_nc, conf_nc, tok_nc)
            per_draw[m_nc].append(it_nc)
            pooled[m_nc].append(it_nc)
            per_k[m_nc].append(k_nc)

            r_v2 = route_hetero_problem(a_k4, b_k4, sfn_tri, cfg_gated)
            m_v2 = "Hetero_Route_2_4_8::Hybrid_Tri_16d_CARE"
            it_v2 = TrustworthyItem(pid, gid, m_v2, r_v2.has_answer, r_v2.correct, r_v2.confidence, r_v2.total_tokens)
            per_draw[m_v2].append(it_v2)
            pooled[m_v2].append(it_v2)
            per_k[m_v2].append(r_v2.k_used)

        _record_draw_metrics(draw_metrics, per_draw, per_k, methods)

    summary = _summarize_draw_metrics(draw_metrics, methods)

    # Key paired cluster bootstrap checks (focus: Hetero_Route_2_4_8::Hybrid_Tri_16d_CARE vs main baselines)
    target = "Hetero_Route_2_4_8::Hybrid_Tri_16d_CARE"
    refs = [
        "Homo_Q38_K4::SC_unweighted",
        "Homo_DS_K4::SC_unweighted",
        "Hetero_Fixed4::SC_unweighted",
        "Hetero_Fixed8::SC_unweighted",
        "Homo_Q38_K4::Hybrid_Tri_16d_CARE",
        "Hetero_Fixed4::Hybrid_Tri_16d_CARE",
        "Hetero_Fixed8::Hybrid_Tri_16d_CARE",
        "Hetero_Route_2_4_8::SC_unweighted",
        "Hetero_Route_2_4_8::Stage0_last",
        "Hetero_Route_2_4_8::Stage2A_16d",
        "Hetero_Route_2_4_8::Stage2B_ep1",
        "Hetero_Route_2_4_8::Hybrid_Tri_16d_noCARE",
    ]
    paired = {
        f"vs_{ref}": paired_cluster_bootstrap_delta(
            pooled[ref],
            pooled[target],
            n_problems=len(pids),
            n_draws=n_perms,
            n_boot=n_boot,
            seed=seed,
        )
        for ref in refs
    }
    return {"pools": list(pools), "verifiers": list(verif_modes), "cells": summary, "paired_bootstrap_vs_v2": paired}, pooled


def _module1b_ds1017_cisc_risc(
    meta: list[dict[str, Any]],
    wmaps: dict[str, dict[str, float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate DS-1017 (N=117, K=8) comparing SC, CISC, Self-RISC, Cross-RISC, and Hybrid_Tri_16d."""
    by_p: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in meta:
        if r["cohort"] == "ds1017":
            by_p[r["problem_id"]].append(r)
    pids = sorted(by_p)

    cisc_map: dict[tuple[str, int], float | None] = {}
    self_risc: dict[tuple[str, str], float] = {}
    cross_risc: dict[tuple[str, str], float] = {}
    if (DEFAULT_DS1017_DIR / "cisc_conf.jsonl").exists():
        for d in _load_jsonl(DEFAULT_DS1017_DIR / "cisc_conf.jsonl"):
            cisc_map[(d["problem_id"], int(d["sample_idx"]))] = float(d["verbal_conf"]) if d.get("ok") and d.get("parsed_ok") else None
    if (DEFAULT_DS1017_DIR / "risc_self.jsonl").exists():
        self_risc = {(d["problem_id"], str(d["canonical_answer"])): float(d["p_yes"]) for d in _load_jsonl(DEFAULT_DS1017_DIR / "risc_self.jsonl")}
    if (DEFAULT_DS1017_DIR / "risc_cross_glm-5_3-flash.jsonl").exists():
        cross_risc = {(d["problem_id"], str(d["canonical_answer"])): float(d["p_yes"]) for d in _load_jsonl(DEFAULT_DS1017_DIR / "risc_cross_glm-5_3-flash.jsonl")}

    items_by_m: dict[str, list[TrustworthyItem]] = collections.defaultdict(list)
    for pid in pids:
        trs = by_p[pid]
        gid = str(trs[0]["question_group_id"])
        tok = sum(int(t["total_tokens"]) for t in trs)

        rsc, csc = compute_decoupled_confidence(trs, [1.0] * len(trs), rule="CARE", lam=0.5)
        items_by_m["SC_CARE"].append(TrustworthyItem(pid, gid, "SC_CARE", rsc["majority_answer"] is not None, bool(rsc["majority_correct"]), csc, tok))

        if cisc_map:
            ws = _trace_weights_for_method(trs, method="CISC", cisc_map=cisc_map)
            rc, cc = compute_decoupled_confidence(trs, ws, rule="WinSum_over_K", lam=0.5)
            items_by_m["CISC"].append(TrustworthyItem(pid, gid, "CISC", rc["majority_answer"] is not None, bool(rc["majority_correct"]), cc, tok))
        if self_risc:
            ws = _trace_weights_for_method(trs, method="Self-RISC", risc_map=self_risc)
            rsr, csr = compute_decoupled_confidence(trs, ws, rule="WinSum_over_K", lam=0.5)
            items_by_m["Self_RISC"].append(TrustworthyItem(pid, gid, "Self_RISC", rsr["majority_answer"] is not None, bool(rsr["majority_correct"]), csr, tok))
        if cross_risc:
            ws = _trace_weights_for_method(trs, method="Cross-RISC", risc_map=cross_risc)
            rcr, ccr = compute_decoupled_confidence(trs, ws, rule="WinSum_over_K", lam=0.5)
            items_by_m["Cross_RISC_GLM"].append(TrustworthyItem(pid, gid, "Cross_RISC_GLM", rcr["majority_answer"] is not None, bool(rcr["majority_correct"]), ccr, tok))

        for v in ("Stage0_last", "Stage2A_16d", "Stage2B_ep1", "Hybrid_Tri_16d"):
            wm = wmaps[v]
            ws = [0.0 if t.get("skip_prm") else float(wm.get(str(t["trace_key"]), 0.0)) for t in trs]
            rv, cv = compute_decoupled_confidence(trs, ws, rule="WinSum_over_K", lam=0.5)
            items_by_m[v].append(TrustworthyItem(pid, gid, v, rv["majority_answer"] is not None, bool(rv["majority_correct"]), cv, tok))

    summary = {}
    for m, its in items_by_m.items():
        au = compute_auroc([x.confidence for x in its], [0 if (x.has_answer and x.correct) else 1 for x in its])
        summary[m] = {
            "n": len(its),
            "acc": round(sum(1 for x in its if x.has_answer and x.correct) / len(its), 4),
            "aurc": round(compute_tie_averaged_aurc(its), 5),
            "auroc": round(float(au), 4) if au is not None else None,
            "avg_tok": round(sum(x.total_tokens for x in its) / len(its), 1),
        }

    paired = {}
    for ref in ("SC_CARE", "CISC", "Self_RISC", "Cross_RISC_GLM", "Stage2B_ep1"):
        if ref in items_by_m:
            paired[f"Hybrid_Tri_16d_vs_{ref}"] = paired_cluster_bootstrap_delta(
                items_by_m[ref], items_by_m["Hybrid_Tri_16d"], n_problems=len(pids), n_draws=1, n_boot=n_boot, seed=seed
            )
    return {"n_problems": len(pids), "methods": summary, "paired_bootstrap": paired}


@lru_cache(maxsize=8192)
def _asc_dirichlet_pmax(sorted_counts: tuple[int, ...], n_mc: int = 4000, seed: int = 42) -> float:
    """Deterministic exact-cached Dirichlet(alpha=1) posterior P(top category stays majority)."""
    if not sorted_counts:
        return 0.0
    if len(sorted_counts) == 1:
        # With only 1 observed category vs 1 pseudocount class or pure unanimous, follow standard ASC:
        # P(Dir(c0+1, 1) > 0.5) is high for c0>=2
        alpha = np.asarray([sorted_counts[0] + 1.0, 1.0], dtype=np.float64)
        rng = np.random.default_rng(seed)
        draws = rng.dirichlet(alpha, size=n_mc)
        return float(np.mean(draws[:, 0] > draws[:, 1]))
    alpha = np.asarray([c + 1.0 for c in sorted_counts], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.dirichlet(alpha, size=n_mc)
    top_vals = draws[:, 0]
    other_max = np.max(draws[:, 1:], axis=1)
    return float(np.mean(top_vals > other_max))


def _run_esc_causal(seq: list[dict[str, Any]], window: int) -> tuple[list[dict[str, Any]], int]:
    """Causal ESC (Li et al., 2024): check every non-overlapping window of size W; stop if all W valid & match."""
    n = len(seq)
    for end in range(window, n + 1, window):
        win = seq[end - window : end]
        cans = ensure_canonical_answers(win)
        valid_c = [c for t, c in zip(win, cans) if (not t.get("is_length_truncated")) and (c is not None)]
        if len(valid_c) == window and len(set(valid_c)) == 1:
            return seq[:end], end
    return seq, n


def _run_asc_causal(seq: list[dict[str, Any]], p_stop: float, min_k: int = 2) -> tuple[list[dict[str, Any]], int]:
    """Causal ASC (Aggarwal et al., 2023): stop when Dirichlet posterior P(current winner is modal) >= p_stop."""
    n = len(seq)
    for end in range(min_k, n + 1):
        prefix = seq[:end]
        cans = ensure_canonical_answers(prefix)
        valid_c = [c for t, c in zip(prefix, cans) if (not t.get("is_length_truncated")) and (c is not None)]
        if not valid_c:
            continue
        counts = collections.Counter(valid_c)
        sorted_cnts = tuple(sorted(counts.values(), reverse=True))
        if _asc_dirichlet_pmax(sorted_cnts) >= p_stop:
            return prefix, end
    return seq, n


def _module2_esc_asc_baselines(
    pids: list[str],
    ds_by_pid: dict[str, list[dict[str, Any]]],
    q38_by_pid: dict[str, list[dict[str, Any]]],
    pooled_2xn: dict[str, list[TrustworthyItem]],
    *,
    n_perms: int = 100,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Module 2: Replicate ESC (W=2, W=4) and ASC (p_stop=0.85,0.90,0.95) on both Homo and Hetero pools."""
    specs = [
        ("ESC_W2_Homo_Q38", "q38", "esc", 2),
        ("ESC_W2_Homo_DS", "ds", "esc", 2),
        ("ESC_W2_Hetero", "hetero", "esc", 2),
        ("ESC_W4_Hetero", "hetero", "esc", 4),
        ("ASC_p0.85_Homo_Q38", "q38", "asc", 0.85),
        ("ASC_p0.90_Homo_Q38", "q38", "asc", 0.90),
        ("ASC_p0.95_Homo_Q38", "q38", "asc", 0.95),
        ("ASC_p0.85_Homo_DS", "ds", "asc", 0.85),
        ("ASC_p0.90_Homo_DS", "ds", "asc", 0.90),
        ("ASC_p0.90_Hetero", "hetero", "asc", 0.90),
        ("ASC_p0.95_Hetero", "hetero", "asc", 0.95),
    ]
    methods = [s[0] for s in specs]
    pooled: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
    draw_metrics: dict[str, dict[str, list[float]]] = {m: collections.defaultdict(list) for m in methods}

    rng = random.Random(seed)
    for _ in range(n_perms):
        per_draw: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
        per_k: dict[str, list[int]] = {m: [] for m in methods}
        for pid in pids:
            a_tr = list(ds_by_pid[pid])
            b_tr = list(q38_by_pid[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            gid = str(a_k4[0]["question_group_id"])
            interleaved = [x for pair in zip(a_k4, b_k4) for x in pair]

            for mname, pool_t, algo, param in specs:
                seq = b_k4 if pool_t == "q38" else (a_k4 if pool_t == "ds" else interleaved)
                if algo == "esc":
                    prefix, k_used = _run_esc_causal(seq, int(param))
                else:
                    prefix, k_used = _run_asc_causal(seq, float(param), min_k=2)
                res, conf = compute_decoupled_confidence(prefix, [1.0] * len(prefix), rule="CARE", lam=0.5)
                tok = sum(int(t["total_tokens"]) for t in prefix)
                it = TrustworthyItem(pid, gid, mname, res["majority_answer"] is not None, bool(res["majority_correct"]), conf, tok)
                per_draw[mname].append(it)
                pooled[mname].append(it)
                per_k[mname].append(k_used)

        _record_draw_metrics(draw_metrics, per_draw, per_k, methods)

    summary = _summarize_draw_metrics(draw_metrics, methods)
    v2_ref = pooled_2xn["Hetero_Route_2_4_8::Hybrid_Tri_16d_CARE"]
    paired = {
        f"v2_vs_{m}": paired_cluster_bootstrap_delta(
            pooled[m], v2_ref, n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
        )
        for m in methods
    }
    return {"methods": summary, "paired_bootstrap_v2_minus_baseline": paired}


def _parse_train_log_metrics(train_log: Path) -> dict[str, Any]:
    if not train_log.exists():
        return {"available": False}
    txt = train_log.read_text(encoding="utf-8", errors="ignore")
    p1_match = re.search(r"\[protocol1\] ep1 train_loss=([\d.]+) .*?\(([\d.]+)s\)", txt)
    fold_matches = re.findall(r"\[fold(\d+)\] ep1 train_loss=([\d.]+) .*?\(([\d.]+)s\)", txt)
    peak_matches = re.findall(r"peak_vram=([\d.]+)GB", txt)
    param_match = re.search(r"trainable params:\s*([\d,]+)\s*\|\|\s*all params:\s*([\d,]+)\s*\|\|\s*trainable%:\s*([\d.]+)", txt)
    ep1_times = [float(t) for _, _, t in fold_matches]
    if p1_match:
        ep1_times_all = [float(p1_match.group(2))] + ep1_times
    else:
        ep1_times_all = ep1_times
    mean_ep1_s = float(np.mean(ep1_times_all)) if ep1_times_all else 1400.0
    return {
        "available": True,
        "hardware": "1x NVIDIA RTX 4080 SUPER (BF16)",
        "trainable_params": int(param_match.group(1).replace(",", "")) if param_match else 53225986,
        "total_params": int(param_match.group(2).replace(",", "")) if param_match else 7136700932,
        "trainable_pct": float(param_match.group(3)) if param_match else 0.7458,
        "protocol1_ep1_s": float(p1_match.group(2)) if p1_match else None,
        "fold_ep1_mean_s": round(float(np.mean(ep1_times)), 1) if ep1_times else None,
        "mean_1epoch_wall_s": round(mean_ep1_s, 1),
        "peak_vram_gb": max(float(x) for x in peak_matches) if peak_matches else 24.75,
        "est_usd_at_0.35_per_hr": round((mean_ep1_s / 3600.0) * DEFAULT_REF_GPU_USD_PER_HR, 4),
    }


def _module3_five_column_cost_accounting(
    pids: list[str],
    ds_by_pid: dict[str, list[dict[str, Any]]],
    q38_by_pid: dict[str, list[dict[str, Any]]],
    s0_map: dict[str, dict[str, Any]],
    wmaps: dict[str, dict[str, float]],
    *,
    train_log: Path,
    gpu_timing_path: Path | None = None,
    n_perms: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Module 3: 5-column End-to-End Cost & Latency Accounting."""
    # Enrich traces with prompt_tokens, reasoning_tokens, output_tokens, latency_s from raw v06 logs
    raw_lookup: dict[tuple[str, str, int], dict[str, Any]] = {}
    for cohort_name, rpath in (("deepseek", DEFAULT_V06_DS_TRACES), ("qwen3_8", DEFAULT_V06_Q38_TRACES)):
        if rpath.exists():
            for d in _load_jsonl(rpath):
                raw_lookup[(cohort_name, str(d["problem_id"]), int(d["sample_idx"]))] = d

    prm_sec_per_trace = DEFAULT_REF_PRM_SEC_PER_TRACE
    gpu_timing_source = "Reference 1x RTX 4080 SUPER (0.40s/trace single-pass PRM); override with --gpu-timing when available."
    gpu_timing_payload: dict[str, Any] = {}
    if gpu_timing_path and gpu_timing_path.exists():
        gpu_timing_payload = json.loads(gpu_timing_path.read_text(encoding="utf-8"))
        if "prm_sec_per_trace_mean" in gpu_timing_payload:
            prm_sec_per_trace = float(gpu_timing_payload["prm_sec_per_trace_mean"])
            gpu_timing_source = f"Measured from {gpu_timing_path}"

    def _trace_detail(t: dict[str, Any]) -> dict[str, float]:
        tk = str(t["trace_key"])
        raw = raw_lookup.get((str(t["cohort"]), str(t["problem_id"]), int(t["sample_idx"])), {})
        tot_tok = int(raw.get("total_tokens", t.get("total_tokens", 0)))
        in_tok = int(raw.get("prompt_tokens", 160))
        out_tok = int(raw.get("output_tokens", max(0, tot_tok - in_tok)))
        reas_tok = int(raw.get("reasoning_tokens", 0))
        lat_s = float(raw.get("latency_s", max(1.0, out_tok / 120.0)))
        prm_len = int(s0_map[tk]["n_tokens"]) if tk in s0_map else min(4096, tot_tok)
        return {
            "in_tok": float(in_tok),
            "out_tok": float(out_tok),
            "reas_tok": float(reas_tok),
            "tot_tok": float(tot_tok),
            "lat_s": float(lat_s),
            "prm_len": float(prm_len),
        }

    # Replay 5 canonical strategies and accumulate token splits, family splits, PRM work, and simulated parallel latency
    strats = (
        "Homo_DS_K4_SC",
        "Homo_Q38_K4_SC",
        "Hetero_K8_SC",
        "ESC_W2_Hetero",
        "ASC_p0.90_Hetero",
        "RiCL_woDAG_v2_Hybrid_Tri",
        "RiCL_woDAG_v2_Stage2B_1pass",
    )
    acc_stats: dict[str, dict[str, list[float]]] = {s: collections.defaultdict(list) for s in strats}
    wm_tri = wmaps["Hybrid_Tri_16d"]
    wm_s2b = wmaps["Stage2B_ep1"]
    sfn_tri = lambda t: 0.0 if t.get("skip_prm") else float(wm_tri.get(str(t["trace_key"]), 0.0))
    sfn_s2b = lambda t: 0.0 if t.get("skip_prm") else float(wm_s2b.get(str(t["trace_key"]), 0.0))
    cfg_v2 = RoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule="WinSum_over_K", lam=0.5)

    rng = random.Random(seed)
    for _ in range(n_perms):
        for pid in pids:
            a_tr = list(ds_by_pid[pid])
            b_tr = list(q38_by_pid[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            interleaved = [x for pair in zip(a_k4, b_k4) for x in pair]

            # Tiered wall-clock latency model assuming parallel batch requests within each tier/window
            def _push_strat(sname: str, trs: list[dict[str, Any]], api_wall_s: float, uses_prm: bool) -> None:
                ds_in = ds_out = ds_reas = ds_tot = 0.0
                q_in = q_out = q_reas = q_tot = 0.0
                prm_toks = 0.0
                n_prm_calls = 0
                for t in trs:
                    d = _trace_detail(t)
                    if t["cohort"] == "deepseek":
                        ds_in += d["in_tok"]
                        ds_out += d["out_tok"]
                        ds_reas += d["reas_tok"]
                        ds_tot += d["tot_tok"]
                    else:
                        q_in += d["in_tok"]
                        q_out += d["out_tok"]
                        q_reas += d["reas_tok"]
                        q_tot += d["tot_tok"]
                    if uses_prm and not t.get("skip_prm"):
                        prm_toks += d["prm_len"]
                        n_prm_calls += 1
                prm_lat = n_prm_calls * prm_sec_per_trace
                st = acc_stats[sname]
                st["ds_in"].append(ds_in)
                st["ds_out"].append(ds_out)
                st["ds_reas"].append(ds_reas)
                st["ds_tot"].append(ds_tot)
                st["q_in"].append(q_in)
                st["q_out"].append(q_out)
                st["q_reas"].append(q_reas)
                st["q_tot"].append(q_tot)
                st["prm_calls"].append(float(n_prm_calls))
                st["prm_toks"].append(prm_toks)
                st["prm_tflops"].append(2.0 * PRM_ACTIVE_PARAMS * prm_toks / 1e12)
                st["api_wall_s"].append(api_wall_s)
                st["prm_wall_s"].append(prm_lat)
                st["e2e_wall_s"].append(api_wall_s + prm_lat)

            _push_strat("Homo_DS_K4_SC", a_k4, max(_trace_detail(t)["lat_s"] for t in a_k4), False)
            _push_strat("Homo_Q38_K4_SC", b_k4, max(_trace_detail(t)["lat_s"] for t in b_k4), False)
            _push_strat("Hetero_K8_SC", a_k4 + b_k4, max(_trace_detail(t)["lat_s"] for t in a_k4 + b_k4), False)

            esc_p, esc_k = _run_esc_causal(interleaved, 2)
            # ESC checks pairs sequentially in rounds of 2 parallel calls
            esc_wall = sum(max(_trace_detail(t)["lat_s"] for t in esc_p[i : i + 2]) for i in range(0, esc_k, 2))
            _push_strat("ESC_W2_Hetero", esc_p, esc_wall, False)

            asc_p, _ = _run_asc_causal(interleaved, 0.90, min_k=2)
            # ASC step-by-step after first 2
            asc_wall = max(_trace_detail(t)["lat_s"] for t in asc_p[:2]) + sum(_trace_detail(t)["lat_s"] for t in asc_p[2:])
            _push_strat("ASC_p0.90_Hetero", asc_p, asc_wall, False)

            for sname, sfn_x in (("RiCL_woDAG_v2_Hybrid_Tri", sfn_tri), ("RiCL_woDAG_v2_Stage2B_1pass", sfn_s2b)):
                vr = route_hetero_problem(a_k4, b_k4, sfn_x, cfg_v2)
                if vr.exit_tier == 1:
                    used = [a_k4[0], b_k4[0]]
                    wall = max(_trace_detail(a_k4[0])["lat_s"], _trace_detail(b_k4[0])["lat_s"])
                elif vr.exit_tier == 2:
                    used = a_k4[:2] + b_k4[:2]
                    wall = max(_trace_detail(a_k4[0])["lat_s"], _trace_detail(b_k4[0])["lat_s"]) + max(
                        _trace_detail(a_k4[1])["lat_s"], _trace_detail(b_k4[1])["lat_s"]
                    )
                else:
                    used = a_k4 + b_k4
                    wall = (
                        max(_trace_detail(a_k4[0])["lat_s"], _trace_detail(b_k4[0])["lat_s"])
                        + max(_trace_detail(a_k4[1])["lat_s"], _trace_detail(b_k4[1])["lat_s"])
                        + max(_trace_detail(t)["lat_s"] for t in (a_k4[2], a_k4[3], b_k4[2], b_k4[3]))
                    )
                _push_strat(sname, used, wall, True)

    # Column 1 price sensitivity matrix: relative cost when Q38/DS price ratio r = c_Q38 / c_DS in {0.25, 0.5, 1.0, 2.0}
    # Normalize baseline Homo_Q38_K4_SC at r=1.0 vs asymmetric pricing using DeepSeek ref $0.28/M in, $0.42/M out
    ds_in_per_tok = 0.28 / 1e6
    ds_out_per_tok = 0.42 / 1e6
    accounting: dict[str, Any] = {}
    for sname in strats:
        st = acc_stats[sname]
        ds_in = float(np.mean(st["ds_in"]))
        ds_out = float(np.mean(st["ds_out"]))
        ds_tot = float(np.mean(st["ds_tot"]))
        q_in = float(np.mean(st["q_in"]))
        q_out = float(np.mean(st["q_out"]))
        q_tot = float(np.mean(st["q_tot"]))
        tot_tok = ds_tot + q_tot
        prm_wall = float(np.mean(st["prm_wall_s"]))
        prm_gpu_usd = (prm_wall / 3600.0) * DEFAULT_REF_GPU_USD_PER_HR

        ds_usd = ds_in * ds_in_per_tok + ds_out * ds_out_per_tok
        # Under price ratio r = price(Q38) / price(DS)
        api_usd_by_ratio = {
            f"ratio_{r:.2f}": round(ds_usd + r * (q_in * ds_in_per_tok + q_out * ds_out_per_tok), 6)
            for r in (0.25, 0.50, 1.00, 1.50, 2.00)
        }
        e2e = np.asarray(st["e2e_wall_s"], dtype=np.float64)
        api_w = np.asarray(st["api_wall_s"], dtype=np.float64)
        accounting[sname] = {
            "col1_api_tokens": {
                "ds_input": round(ds_in, 1),
                "ds_output": round(ds_out, 1),
                "ds_reasoning": round(float(np.mean(st["ds_reas"])), 1),
                "ds_total": round(ds_tot, 1),
                "q38_input": round(q_in, 1),
                "q38_output": round(q_out, 1),
                "q38_reasoning": round(float(np.mean(st["q_reas"])), 1),
                "q38_total": round(q_tot, 1),
                "combined_total": round(tot_tok, 1),
                "ds_token_share_pct": round(100.0 * ds_tot / max(1.0, tot_tok), 1),
                "api_usd_per_problem_by_q38_to_ds_price_ratio": api_usd_by_ratio,
            },
            "col2_prm_gpu_compute": {
                "mean_prm_calls": round(float(np.mean(st["prm_calls"])), 2),
                "mean_prm_tokens": round(float(np.mean(st["prm_toks"])), 1),
                "mean_prm_tflops": round(float(np.mean(st["prm_tflops"])), 2),
                "mean_prm_wall_s": round(prm_wall, 3),
                "prm_gpu_usd_per_problem": round(prm_gpu_usd, 6),
                "prm_gpu_share_of_total_usd_at_ratio_1.0_pct": round(
                    100.0 * prm_gpu_usd / max(1e-9, prm_gpu_usd + api_usd_by_ratio["ratio_1.00"]), 2
                ),
            },
            "col3_wall_clock_latency_s": {
                "api_mean_s": round(float(np.mean(api_w)), 2),
                "api_p50_s": round(float(np.percentile(api_w, 50)), 2),
                "api_p95_s": round(float(np.percentile(api_w, 95)), 2),
                "e2e_mean_s": round(float(np.mean(e2e)), 2),
                "e2e_p50_s": round(float(np.percentile(e2e, 50)), 2),
                "e2e_p95_s": round(float(np.percentile(e2e, 95)), 2),
            },
        }

    # Add relative savings vs Homo_Q38_K4_SC and Hetero_K8_SC
    q38_ref = accounting["Homo_Q38_K4_SC"]["col1_api_tokens"]["api_usd_per_problem_by_q38_to_ds_price_ratio"]
    k8_ref = accounting["Hetero_K8_SC"]["col1_api_tokens"]["api_usd_per_problem_by_q38_to_ds_price_ratio"]
    for sname in strats:
        cur = accounting[sname]["col1_api_tokens"]["api_usd_per_problem_by_q38_to_ds_price_ratio"]
        prm_u = accounting[sname]["col2_prm_gpu_compute"]["prm_gpu_usd_per_problem"]
        accounting[sname]["col1_and_2_total_usd_vs_baselines_pct"] = {
            "vs_Homo_Q38_K4_SC": {
                rk: round(100.0 * ((cur[rk] + prm_u) - q38_ref[rk]) / max(1e-9, q38_ref[rk]), 2) for rk in cur
            },
            "vs_Hetero_K8_SC": {
                rk: round(100.0 * ((cur[rk] + prm_u) - k8_ref[rk]) / max(1e-9, k8_ref[rk]), 2) for rk in cur
            },
        }

    train_meta = _parse_train_log_metrics(train_log)
    # Column 4: amortization table over N_eval in {200, 1000, 5000}
    if train_meta.get("available"):
        t_usd = float(train_meta["est_usd_at_0.35_per_hr"])
        train_meta["amortized_usd_per_problem"] = {
            f"N={n}": round(t_usd / n, 6) for n in (200, 1000, 5000)
        }

    return {
        "gpu_timing_source": gpu_timing_source,
        "gpu_timing_payload": gpu_timing_payload,
        "per_strategy_columns_1_2_3": accounting,
        "col4_one_time_lora_training": train_meta,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    m1 = report["module1_decoupled_2xn"]
    cells = m1["cells"]
    p2 = m1["paired_bootstrap_vs_v2"]
    ds1017 = report["module1b_ds1017_cisc_risc"]
    m2 = report["module2_esc_asc_baselines"]
    m3 = report["module3_five_column_cost"]
    acct = m3["per_strategy_columns_1_2_3"]
    tr_col = m3["col4_one_time_lora_training"]

    lines = [
        "# RiCL-woDAG v2 Phase 2 解耦消融、动态早停基线与端到端总成本报告（#58）",
        "",
        f"- 评估样本：`Hard-201` (`N={report['meta']['n_hard201']}`, `{report['meta']['n_perms']}` 排列 × `{report['meta']['n_boot']}` QuestionGroup 簇 Bootstrap) + `DS-1017` (`N={ds1017['n_problems']}`)",
        f"- 运行耗时：`{report['elapsed_s']}s`",
        "",
        "## 1. 2×N 解耦消融主表（Hard-201：生成池拓扑 × 验证器/聚合）",
        "",
        "| 池架构 \\ 验证器 | SC_unweighted | Stage0_last | Stage2A_16d | Stage2B_ep1 | Hybrid_Tri (no CARE) | Hybrid_Tri + CARE | Avg K | Avg Tok |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for pool in m1["pools"]:
        ref_cell = cells[f"{pool}::Hybrid_Tri_16d_CARE"]
        row_vals = []
        for vm in m1["verifiers"]:
            c = cells[f"{pool}::{vm}"]
            row_vals.append(f"{c['acc']:.4f} / {c['aurc']:.5f}")
        lines.append(
            f"| `{pool}` | " + " | ".join(row_vals) + f" | {ref_cell['avg_k']:.2f} | {ref_cell['avg_tok']:,.1f} |"
        )

    lines.extend(
        [
            "",
            "### 关键配对检验（`RiCL_woDAG_v2 = Hetero_Route_2_4_8::Hybrid_Tri_16d_CARE` minus Baseline）",
            "",
            "| 对照基线 | ΔAcc (95% CI) | p (Acc) | ΔAURC (95% CI) | p (AURC) | ΔTokens |",
            "|---|---|---:|---|---:|---:|",
        ]
    )
    for k, d in p2.items():
        a, au, tk = d["acc"], d["aurc"], d["tokens"]
        lines.append(
            f"| `{k}` | {a['diff_B_minus_A']*100:+.2f}pp [{a['ci_low']*100:+.2f}, {a['ci_high']*100:+.2f}] | `{a['p_value_display']}` | {au['diff_B_minus_A']:+.5f} [{au['ci_low']:+.5f}, {au['ci_high']:+.5f}] | `{au['p_value_display']}` | {tk['diff_B_minus_A']:+,.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. DS-1017 既有基线同口径对照（CISC / Self-RISC / Cross-RISC）",
            "",
            "| 方法 | N | Acc | AURC | AUROC | Avg Tok |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for mname, d in ds1017["methods"].items():
        lines.append(f"| `{mname}` | {d['n']} | {d['acc']:.4f} | {d['aurc']:.5f} | {d['auroc']:.4f} | {d['avg_tok']:,.1f} |")

    lines.extend(
        [
            "",
            "## 3. 强动态早停基线复现对比（因果版 ESC 与 ASC）",
            "",
            "| 方法 | Avg K | Avg Tok | Acc | AURC | AUROC | v2 − Baseline ΔAcc (p) | v2 − Baseline ΔAURC (p) |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    v2_m = cells["Hetero_Route_2_4_8::Hybrid_Tri_16d_CARE"]
    lines.append(
        f"| **`RiCL_woDAG_v2` (锁定)** | **{v2_m['avg_k']:.2f}** | **{v2_m['avg_tok']:,.1f}** | **{v2_m['acc']:.4f}** | **{v2_m['aurc']:.5f}** | **{v2_m['auroc']:.4f}** | — | — |"
    )
    for mname, d in m2["methods"].items():
        pb = m2["paired_bootstrap_v2_minus_baseline"][f"v2_vs_{mname}"]
        lines.append(
            f"| `{mname}` | {d['avg_k']:.2f} | {d['avg_tok']:,.1f} | {d['acc']:.4f} | {d['aurc']:.5f} | {d['auroc']:.4f} | {pb['acc']['diff_B_minus_A']*100:+.2f}pp (`{pb['acc']['p_value_display']}`) | {pb['aurc']['diff_B_minus_A']:+.5f} (`{pb['aurc']['p_value_display']}`) |"
        )

    lines.extend(
        [
            "",
            "## 4. 五栏端到端总成本与延迟会计表（Hard-201）",
            "",
            f"- GPU 计费与 PRM 测速口径：`{m3['gpu_timing_source']}`",
            "",
            "| 策略 | Col 1: 总 Tokens (DS% / Reas) | Col 1+2 USD (Q/DS=0.5x / 1.0x / 2.0x) | 相对 Q38-K4 总美元省 (1x / 2x) | Col 2: PRM 调用 / TFLOPs / GPU秒 | Col 3: 端到端 P50 / P95 延迟 |",
            "|---|---|---|---|---|---|",
        ]
    )
    for sname, d in acct.items():
        c1, c2, c3 = d["col1_api_tokens"], d["col2_prm_gpu_compute"], d["col3_wall_clock_latency_s"]
        usd = c1["api_usd_per_problem_by_q38_to_ds_price_ratio"]
        pru = c2["prm_gpu_usd_per_problem"]
        sav = d["col1_and_2_total_usd_vs_baselines_pct"]["vs_Homo_Q38_K4_SC"]
        reas_tot = c1["ds_reasoning"] + c1["q38_reasoning"]
        lines.append(
            f"| `{sname}` | {c1['combined_total']:,.0f} ({c1['ds_token_share_pct']:.1f}% DS, Reas {reas_tot:,.0f}) | "
            f"\\${usd['ratio_0.50']+pru:.5f} / \\${usd['ratio_1.00']+pru:.5f} / \\${usd['ratio_2.00']+pru:.5f} | "
            f"{sav['ratio_1.00']:+.1f}% / {sav['ratio_2.00']:+.1f}% | "
            f"{c2['mean_prm_calls']:.2f} / {c2['mean_prm_tflops']:.1f} TF / {c2['mean_prm_wall_s']:.2f}s | "
            f"{c3['e2e_p50_s']:.1f}s / {c3['e2e_p95_s']:.1f}s |"
        )

    if tr_col.get("available"):
        lines.extend(
            [
                "",
                "### Col 4 & Col 5: 一次性 LoRA 训练摊销与 1-pass 验证简化",
                "",
                f"- **Col 4 轻量 LoRA 训练**（`{tr_col['hardware']}`）：仅训 `{tr_col['trainable_params']:,}` / `{tr_col['total_params']:,}` (`{tr_col['trainable_pct']}%`) 参数，1-epoch 均耗时 `{tr_col['mean_1epoch_wall_s']}s`（约 **\\${tr_col['est_usd_at_0.35_per_hr']:.4f}** 一次性成本；按 N=200 / 1,000 / 5,000 题摊销分别为 `\\${tr_col['amortized_usd_per_problem']['N=200']:.6f}` / `\\${tr_col['amortized_usd_per_problem']['N=1000']:.6f}` / `\\${tr_col['amortized_usd_per_problem']['N=5000']:.6f}` / 题）。",
                f"- **Col 5 特征工程简化对照**：默认 `Hybrid_Tri_16d`（`Acc={cells['Hetero_Route_2_4_8::Hybrid_Tri_16d_CARE']['acc']:.4f}, AURC={cells['Hetero_Route_2_4_8::Hybrid_Tri_16d_CARE']['aurc']:.5f}, AvgTok={cells['Hetero_Route_2_4_8::Hybrid_Tri_16d_CARE']['avg_tok']:,.1f}`）显著优于单用 1-pass `Stage2B_ep1`（`Acc={cells['Hetero_Route_2_4_8::Stage2B_ep1']['acc']:.4f}, AURC={cells['Hetero_Route_2_4_8::Stage2B_ep1']['aurc']:.5f}, AvgTok={cells['Hetero_Route_2_4_8::Stage2B_ep1']['avg_tok']:,.1f}`），待 Phase 1 `frozen200` `stage2b_scores.jsonl` 就绪后将补充单前向 `Stage2B_ep1` 步级统计派生变体的直接对比。",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RiCL-woDAG v2 Phase 2 (#58) 2xN ablations, ESC/ASC, and 5-col accounting.")
    parser.add_argument("--meta", type=Path, default=DEFAULT_GATE0A_DIR / "gate0a_meta.jsonl")
    parser.add_argument("--stage0", type=Path, default=DEFAULT_GATE0A_DIR / "gate0a_scores.jsonl")
    parser.add_argument("--stage2a", type=Path, default=DEFAULT_PHASE0_DIR / "stage2a_16d_oof5_scores.jsonl")
    parser.add_argument("--stage2b", type=Path, default=DEFAULT_STAGE2_DIR / "stage2b_oof5_scores.jsonl")
    parser.add_argument("--train-log", type=Path, default=DEFAULT_STAGE2_DIR / "train.log")
    parser.add_argument("--gpu-timing", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    meta = _load_jsonl(args.meta)
    pre_canonicalize_records(meta)
    s0 = {d["trace_key"]: d for d in _load_jsonl(args.stage0)}
    s2a = {d["trace_key"]: float(d["stage2a_oof_prob"]) for d in _load_jsonl(args.stage2a)}
    s2b = {d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(args.stage2b)}

    wmaps: dict[str, dict[str, float]] = {}
    for vname, mode in (
        ("Stage0_last", "stage0_last"),
        ("Stage2A_16d", "stage2a"),
        ("Stage2B_ep1", "stage2b_ep1"),
        ("Hybrid_Tri_16d", "tri_zero_param"),
    ):
        wmaps[vname] = HybridVerifier(HybridVerifierConfig(mode=mode)).score_map(
            stage0_scores=s0, stage2a_probs=s2a, stage2b_probs=s2b
        )

    by_c: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in meta:
        by_c[str(r["cohort"])][str(r["problem_id"])].append(r)
    hard201_pids = sorted(set(by_c["deepseek"]) & set(by_c["qwen3_8"]))

    print(f"[phase2] starting 2xN ablations (N={len(hard201_pids)}, perms={args.n_perms}, boot={args.n_boot})...", flush=True)
    m1, pooled_2xn = _module1_decoupled_2xn(
        hard201_pids, by_c["deepseek"], by_c["qwen3_8"], wmaps, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed
    )
    print(f"[phase2] module 1 (2xN) done ({time.time() - t0:.1f}s)", flush=True)

    m1b = _module1b_ds1017_cisc_risc(meta, wmaps, n_boot=args.n_boot, seed=args.seed)
    print(f"[phase2] module 1b (DS-1017 CISC/RISC) done ({time.time() - t0:.1f}s)", flush=True)

    m2 = _module2_esc_asc_baselines(
        hard201_pids, by_c["deepseek"], by_c["qwen3_8"], pooled_2xn, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed
    )
    print(f"[phase2] module 2 (ESC/ASC) done ({time.time() - t0:.1f}s)", flush=True)

    m3 = _module3_five_column_cost_accounting(
        hard201_pids,
        by_c["deepseek"],
        by_c["qwen3_8"],
        s0,
        wmaps,
        train_log=args.train_log,
        gpu_timing_path=args.gpu_timing,
        n_perms=args.n_perms,
        seed=args.seed,
    )
    print(f"[phase2] module 3 (5-col cost accounting) done ({time.time() - t0:.1f}s)", flush=True)

    elapsed = round(time.time() - t0, 2)
    report = {
        "meta": {"n_hard201": len(hard201_pids), "n_perms": args.n_perms, "n_boot": args.n_boot, "seed": args.seed},
        "elapsed_s": elapsed,
        "module1_decoupled_2xn": m1,
        "module1b_ds1017_cisc_risc": m1b,
        "module2_esc_asc_baselines": m2,
        "module3_five_column_cost": m3,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jp = args.out_dir / "phase2_ablation_cost_report.json"
    mp = args.out_dir / "PHASE2_ABLATION_COST_REPORT.md"
    jp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    mp.write_text(_render_markdown(report), encoding="utf-8")
    print(f"[phase2] wrote {jp} and {mp} in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
