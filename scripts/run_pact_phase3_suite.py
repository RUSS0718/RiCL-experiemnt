"""PACT Phase 3 comprehensive evaluation suite (WP-11 through WP-13).

Modules:
  - Module 1 (WP-11): MECE 3-way early-stop error decomposition (selection vs recoverable vs unrecoverable),
                      gate interception & true flip-to-correct recovery rate, true-consensus false interception,
                      100% conservation of gate extra tokens, and Tier-1/Tier-2 consensus AUROC.
  - Module 2 (WP-12): Faithful ModelSwitch (W_alpha * W_beta), ModelSwitch+p_adapt (VoteOnly & GateVote),
                      Fixed K4/K8 + {p_adapt, Dual, Tri, RF-1.5B, RF-7B}, B_NoGate_VerVote, and threshold-swept
                      ReasonFlux-PRM-1.5B/7B unified under Cost-at-Matched-Risk@80% with full E2E latency & USD breakdown.
  - Module 3 (WP-13): Locked single default method (PACT-1Pass) summary across all 7 configs + Global Platt confirmation.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from ricl_experiment.evaluation.trustworthy import TrustworthyItem
from ricl_experiment.motivation_v5.ms1_censored import compute_auroc
from ricl_experiment.pact import (
    PactRoutingConfig,
    analyze_early_stop_mechanism,
    apply_platt_calibrator,
    apply_tier_conditioned_platt,
    compute_cost_at_matched_risk,
    compute_false_consensus_early_stop_metrics,
    compute_tpcs_support,
    ensure_canonical_answers,
    evaluate_llm_jury,
    evaluate_modelswitch,
    fit_platt_calibrator,
    fit_tier_conditioned_platt,
    paired_cluster_bootstrap_selective,
    route_2x2_ablation,
    route_prefix_causal,
)
from scripts.run_pact_upgrade_suite import (
    _load_all_datasets,
    _load_jsonl,
    _run_asc_causal,
    _run_esc_causal,
    _score_fn_from_map,
    _summarize_selective_draws,
)

OUT_DIR = REPO_ROOT / "results" / "pact_phase3"
RF_DIR = REPO_ROOT / "results" / "pact_phase2" / "reasonflux_prm"
F2_TIMING_PATH = REPO_ROOT / "results" / "wodag_v2_track2" / "prm" / "frozen200_gpu_timing.json"

GEN_USD_PER_1M_REF = 0.50
GEN_USD_PER_1M_LOW = 0.15
GEN_USD_PER_1M_HIGH = 2.00
GPU_USD_PER_HOUR = 0.35


def _has_valid_correct(traces: list[dict[str, Any]]) -> bool:
    return any(
        (not t.get("is_length_truncated")) and (not t.get("skip_prm")) and bool(t.get("correct"))
        for t in traces
    )


def _prefix_traces_for_pact_tier(a_k4: list[dict[str, Any]], b_k4: list[dict[str, Any]], exit_tier: int) -> list[dict[str, Any]]:
    if exit_tier == 1:
        return [a_k4[0], b_k4[0]]
    if exit_tier == 2:
        return a_k4[:2] + b_k4[:2]
    return a_k4 + b_k4


def _load_rf_artifacts() -> dict[str, Any]:
    bench_p = RF_DIR / "same_gpu_latency_benchmark.json"
    bench = json.loads(bench_p.read_text(encoding="utf-8")) if bench_p.exists() else {}
    out: dict[str, Any] = {"bench": bench, "datasets": {}}
    pairs = (
        ("frozen200", RF_DIR / "rf15b_frozen200.jsonl", RF_DIR / "rf7b_frozen200.jsonl"),
        ("Hard-201", RF_DIR / "rf15b_hard201.jsonl", RF_DIR / "rf7b_hard201.jsonl"),
    )
    for ds_name, p15, p7 in pairs:
        if p15.exists() and p7.exists():
            r15 = {str(d["trace_key"]): d for d in _load_jsonl(p15)}
            r7 = {str(d["trace_key"]): d for d in _load_jsonl(p7)}
            out["datasets"][ds_name] = {
                "wmaps": {
                    "RF_1.5B_last": {tk: float(d["prm_last"]) for tk, d in r15.items()},
                    "RF_7B_last": {tk: float(d["prm_last"]) for tk, d in r7.items()},
                    "RF_7B_mean": {tk: float(d["prm_mean"]) for tk, d in r7.items()},
                },
                "lat_ms": {
                    "RF_1.5B_last": {tk: float(d["latency_ms"]) for tk, d in r15.items()},
                    "RF_7B_last": {tk: float(d["latency_ms"]) for tk, d in r7.items()},
                    "RF_7B_mean": {tk: float(d["latency_ms"]) for tk, d in r7.items()},
                },
            }
    return out


def _timing_constants(rf_bench: dict[str, Any]) -> dict[str, float]:
    f2_t = json.loads(F2_TIMING_PATH.read_text(encoding="utf-8")) if F2_TIMING_PATH.exists() else {}
    s0_f2 = float(f2_t.get("stage0_full", {}).get("mean_ms", 103.46))
    s2b_f2 = float(f2_t.get("stage2b_ep1_full", {}).get("mean_ms", 140.58))
    rf7_h201 = float(rf_bench.get("rf7b_hard201", {}).get("mean_ms", 177.60))
    rf7_64 = float(rf_bench.get("rf7b_64", {}).get("mean_ms", 68.19))
    q7_64 = float(rf_bench.get("qwen7b_64", {}).get("mean_ms", 69.46))

    adapt_ratio = s2b_f2 / max(1e-6, s0_f2)
    h201_base_ms = rf7_h201 * (q7_64 / max(1e-6, rf7_64))
    return {
        "qwen_zs_frozen200_ms": s0_f2,
        "qwen_adapt_unmerged_frozen200_ms": s2b_f2,
        "qwen_adapt_merged_frozen200_ms": s0_f2,
        "qwen_dual_frozen200_ms": s0_f2 + s2b_f2,
        "qwen_zs_hard201_ms": h201_base_ms,
        "qwen_adapt_unmerged_hard201_ms": h201_base_ms * adapt_ratio,
        "qwen_adapt_merged_hard201_ms": h201_base_ms,
        "qwen_dual_hard201_ms": h201_base_ms * (1.0 + adapt_ratio),
    }


def _ver_latency_per_trace_ms(ds_name: str, ver_kind: str, tc: dict[str, float]) -> float:
    is_h201 = ds_name == "Hard-201"
    if ver_kind == "p_adapt":
        return tc["qwen_adapt_unmerged_hard201_ms"] if is_h201 else tc["qwen_adapt_unmerged_frozen200_ms"]
    if ver_kind in ("dual", "tri"):
        return tc["qwen_dual_hard201_ms"] if is_h201 else tc["qwen_dual_frozen200_ms"]
    return 0.0


def _compute_e2e_fields(
    *,
    avg_tok: float,
    prompt_toks: list[int],
    output_toks: list[int],
    gen_serial_list: list[float],
    gen_parallel_list: list[float],
    ver_scored_counts: list[int],
    ver_gpu_ms_list: list[float],
    ver_passes_per_trace: int,
    has_gen_latency: bool,
) -> dict[str, Any]:
    mean_ver_ms = float(np.mean(ver_gpu_ms_list)) if ver_gpu_ms_list else 0.0
    mean_scored = float(np.mean(ver_scored_counts)) if ver_scored_counts else 0.0
    gen_usd_1k = float(avg_tok) * GEN_USD_PER_1M_REF / 1000.0
    ver_usd_1k = mean_ver_ms * 1000.0 * (GPU_USD_PER_HOUR / 3_600_000.0)
    e2e_usd_1k = gen_usd_1k + ver_usd_1k

    e2e_usd_low = float(avg_tok) * GEN_USD_PER_1M_LOW / 1000.0 + ver_usd_1k
    e2e_usd_high = float(avg_tok) * GEN_USD_PER_1M_HIGH / 1000.0 + ver_usd_1k

    if has_gen_latency and gen_parallel_list:
        mean_gen_ser = float(np.mean(gen_serial_list))
        mean_gen_par = float(np.mean(gen_parallel_list))
        e2e_par = mean_gen_par + mean_ver_ms / 1000.0
        ver_lat_share = 100.0 * (mean_ver_ms / 1000.0) / max(1e-9, e2e_par)
        gen_ser_out: float | None = round(mean_gen_ser, 3)
        gen_par_out: float | None = round(mean_gen_par, 3)
        e2e_par_out: float | None = round(e2e_par, 3)
        ver_share_out: float | None = round(ver_lat_share, 2)
        p_tok_out: float | None = round(float(np.mean(prompt_toks)), 1) if prompt_toks else None
        o_tok_out: float | None = round(float(np.mean(output_toks)), 1) if output_toks else None
    else:
        gen_ser_out = None
        gen_par_out = None
        e2e_par_out = None
        ver_share_out = None
        p_tok_out = None
        o_tok_out = None

    return {
        "avg_prompt_tok": p_tok_out,
        "avg_output_tok": o_tok_out,
        "gen_serial_s": gen_ser_out,
        "gen_parallel_s": gen_par_out,
        "avg_ver_scored_traces": round(mean_scored, 2),
        "ver_passes_per_trace": int(ver_passes_per_trace),
        "ver_gpu_ms": round(mean_ver_ms, 2),
        "e2e_parallel_s": e2e_par_out,
        "ver_latency_share_pct": ver_share_out,
        "gen_usd_per_1k": round(gen_usd_1k, 4),
        "ver_usd_per_1k": round(ver_usd_1k, 4),
        "e2e_cost_usd_per_1k": round(e2e_usd_1k, 4),
        "e2e_cost_usd_per_1k_low_api": round(e2e_usd_low, 4),
        "e2e_cost_usd_per_1k_high_api": round(e2e_usd_high, 4),
    }


def _gen_par_pact(used: list[dict[str, Any]], a_k4: list[dict[str, Any]], b_k4: list[dict[str, Any]]) -> float:
    t1 = max(float(a_k4[0]["latency_s"]), float(b_k4[0]["latency_s"]))
    if len(used) <= 2:
        return t1
    t2 = max(float(a_k4[1]["latency_s"]), float(b_k4[1]["latency_s"]))
    if len(used) <= 4:
        return t1 + t2
    t3 = max(float(t["latency_s"]) for t in (a_k4[2:4] + b_k4[2:4]))
    return t1 + t2 + t3


def _gen_par_esc(used: list[dict[str, Any]], window: int) -> float:
    return sum(max(float(t["latency_s"]) for t in used[i : i + window]) for i in range(0, len(used), window))


def _gen_par_asc(used: list[dict[str, Any]], min_k: int = 2) -> float:
    head = max(float(t["latency_s"]) for t in used[:min_k])
    tail = sum(float(t["latency_s"]) for t in used[min_k:])
    return head + tail


def _gen_par_modelswitch(a_k4: list[dict[str, Any]], b_k4: list[dict[str, Any]], order: str, s1: int, s2: int) -> float:
    first_p, second_p = (a_k4, b_k4) if order == "a_then_b" else (b_k4, a_k4)
    l1 = max(float(t["latency_s"]) for t in first_p[:s1])
    if s2 <= 0:
        return l1
    l2 = max(float(t["latency_s"]) for t in second_p[:s2])
    return l1 + l2


def _run_module1_early_stop_mechanism(
    datasets: dict[str, dict[str, Any]],
    rf_art: dict[str, Any],
    *,
    n_perms: int,
    seed: int,
) -> dict[str, Any]:
    """WP-11: Three-way MECE early-stop decomposition, gate recovery/harm, and consensus AUROC."""
    target_ds = ("Hard-201", "frozen200", "GPQA-Diamond", "BeyondAIME-100", "DS_GLM_frozen200")
    out: dict[str, Any] = {}

    for ds_name in target_ds:
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]

        ver_maps: dict[str, dict[str, float]] = {
            "PACT_1Pass_p_adapt": ds["wmaps"]["p_adapt"],
            "PACT_Dual": ds["wmaps"]["Dual_zs_adapt"],
            "PACT_TriView": ds["wmaps"]["Tri_View"],
        }
        if ds_name in rf_art["datasets"]:
            ver_maps.update(rf_art["datasets"][ds_name]["wmaps"])

        ds_res: dict[str, Any] = {}
        for vname, vm in ver_maps.items():
            sfn = _score_fn_from_map(vm)
            recs_gate_over_vervote: list[dict[str, Any]] = []
            recs_full_over_ungated_sc: list[dict[str, Any]] = []
            t1_scores: list[float] = []
            t1_errs: list[int] = []
            t2_scores: list[float] = []
            t2_errs: list[int] = []

            rng = random.Random(seed)
            for _ in range(n_perms):
                for pid in pids:
                    a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                    rng.shuffle(a_tr)
                    rng.shuffle(b_tr)
                    a_k4, b_k4 = a_tr[:4], b_tr[:4]
                    full_ok = _has_valid_correct(a_k4 + b_k4)

                    res_a = route_2x2_ablation(a_k4, b_k4, sfn, use_verifier_gate=False, use_verifier_vote=False, support_variant="full_tpcs")
                    res_b = route_2x2_ablation(a_k4, b_k4, sfn, use_verifier_gate=False, use_verifier_vote=True, support_variant="full_tpcs")
                    res_d = route_2x2_ablation(a_k4, b_k4, sfn, use_verifier_gate=True, use_verifier_vote=True, support_variant="full_tpcs")

                    pref_a = _prefix_traces_for_pact_tier(a_k4, b_k4, res_a.exit_tier)
                    pref_b = _prefix_traces_for_pact_tier(a_k4, b_k4, res_b.exit_tier)

                    recs_gate_over_vervote.append(
                        {
                            "ungated_early_stopped": res_b.exit_tier < 3,
                            "ungated_correct": res_b.has_answer and res_b.correct,
                            "ungated_exit_tier": res_b.exit_tier,
                            "ungated_k_used": res_b.k_used,
                            "ungated_tokens": res_b.total_tokens,
                            "gated_early_stopped": res_d.exit_tier < 3,
                            "gated_correct": res_d.has_answer and res_d.correct,
                            "gated_exit_tier": res_d.exit_tier,
                            "gated_k_used": res_d.k_used,
                            "gated_tokens": res_d.total_tokens,
                            "prefix_has_valid_correct": _has_valid_correct(pref_b),
                            "full_has_valid_correct": full_ok,
                        }
                    )
                    recs_full_over_ungated_sc.append(
                        {
                            "ungated_early_stopped": res_a.exit_tier < 3,
                            "ungated_correct": res_a.has_answer and res_a.correct,
                            "ungated_exit_tier": res_a.exit_tier,
                            "ungated_k_used": res_a.k_used,
                            "ungated_tokens": res_a.total_tokens,
                            "gated_early_stopped": res_d.exit_tier < 3,
                            "gated_correct": res_d.has_answer and res_d.correct,
                            "gated_exit_tier": res_d.exit_tier,
                            "gated_k_used": res_d.k_used,
                            "gated_tokens": res_d.total_tokens,
                            "prefix_has_valid_correct": _has_valid_correct(pref_a),
                            "full_has_valid_correct": full_ok,
                        }
                    )

                    # Consensus-pair AUROC diagnostics (strict prefix causality)
                    pair = [a_k4[0], b_k4[0]]
                    c0, c1 = ensure_canonical_answers(pair)
                    t1_v0 = (not pair[0].get("is_length_truncated")) and (c0 is not None) and (not pair[0].get("skip_prm"))
                    t1_v1 = (not pair[1].get("is_length_truncated")) and (c1 is not None) and (not pair[1].get("skip_prm"))
                    agree_t1 = t1_v0 and t1_v1 and (c0 == c1)
                    if agree_t1:
                        pair_corr = bool(pair[0].get("correct") or pair[1].get("correct"))
                        t1_scores.append(min(sfn(pair[0]), sfn(pair[1])))
                        t1_errs.append(0 if pair_corr else 1)
                    else:
                        k4_pool = a_k4[:2] + b_k4[:2]
                        k4_cans = ensure_canonical_answers(k4_pool)
                        val_cans = [
                            c for t, c in zip(k4_pool, k4_cans)
                            if (not t.get("is_length_truncated")) and (c is not None) and (not t.get("skip_prm"))
                        ]
                        if val_cans:
                            top_ans, top_cnt = collections.Counter(val_cans).most_common(1)[0]
                            if top_cnt >= 3:
                                win_tr = [
                                    t for t, c in zip(k4_pool, k4_cans)
                                    if (not t.get("is_length_truncated")) and (c == top_ans) and (not t.get("skip_prm"))
                                ]
                                win_corr = any(bool(t.get("correct")) for t in win_tr)
                                t2_scores.append(sum(sfn(t) for t in win_tr) / len(win_tr))
                                t2_errs.append(0 if win_corr else 1)

            au1 = compute_auroc(t1_scores, t1_errs) if (len(set(t1_errs)) > 1) else None
            au2 = compute_auroc(t2_scores, t2_errs) if (len(set(t2_errs)) > 1) else None
            ds_res[vname] = {
                "gate_over_vervote": analyze_early_stop_mechanism(recs_gate_over_vervote),
                "full_pact_over_ungated_sc": analyze_early_stop_mechanism(recs_full_over_ungated_sc),
                "consensus_discriminability": {
                    "tier1_n": len(t1_scores),
                    "tier1_err": sum(t1_errs),
                    "tier1_err_rate": round(sum(t1_errs) / len(t1_errs), 5) if t1_errs else 0.0,
                    "tier1_auroc": round(float(au1), 4) if au1 is not None else None,
                    "tier2_n": len(t2_scores),
                    "tier2_err": sum(t2_errs),
                    "tier2_err_rate": round(sum(t2_errs) / len(t2_errs), 5) if t2_errs else 0.0,
                    "tier2_auroc": round(float(au2), 4) if au2 is not None else None,
                },
            }
        out[ds_name] = ds_res
    return out


def _compute_dev_external_weights(hard201_ds: dict[str, Any]) -> tuple[float, float]:
    """Compute ModelSwitch external weights W_beta strictly on Hard-201 dev traces."""
    pids = set(hard201_ds["pids"])
    ds_tr = [t for pid in pids for t in hard201_ds["fam_a"][pid][:4]]
    q_tr = [t for pid in pids for t in hard201_ds["fam_b"][pid][:4]]
    w_ds = sum(1 for t in ds_tr if (not t.get("is_length_truncated")) and t.get("correct")) / max(1, len(ds_tr))
    w_q38 = sum(1 for t in q_tr if (not t.get("is_length_truncated")) and t.get("correct")) / max(1, len(q_tr))
    return round(w_ds, 4), round(w_q38, 4)


def _run_module2_complete_frontier_and_e2e(
    datasets: dict[str, dict[str, Any]],
    rf_art: dict[str, Any],
    tc: dict[str, float],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """WP-12: Full fair Cost-at-Matched-Risk frontier + faithful ModelSwitch + E2E cost/latency breakdown."""
    w_ds_dev, w_q38_dev = _compute_dev_external_weights(datasets["Hard-201"])
    out: dict[str, Any] = {
        "pricing_assumptions": {
            "gen_usd_per_1m_ref": GEN_USD_PER_1M_REF,
            "gen_usd_per_1m_low": GEN_USD_PER_1M_LOW,
            "gen_usd_per_1m_high": GEN_USD_PER_1M_HIGH,
            "gpu_usd_per_hour_rtx4080s": GPU_USD_PER_HOUR,
            "timing_constants_ms": tc,
        },
        "modelswitch_dev_external_weights_hard201": {"w_beta_DS": w_ds_dev, "w_beta_Q38": w_q38_dev},
        "datasets": {},
    }

    for ds_name in ("Hard-201", "frozen200", "GPQA-Diamond"):
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        sample_tr = fam_a[pids[0]][0]
        has_gen_lat = "latency_s" in sample_tr and sample_tr["latency_s"] is not None

        sfn_adapt = _score_fn_from_map(ds["wmaps"]["p_adapt"])
        sfn_dual = _score_fn_from_map(ds["wmaps"]["Dual_zs_adapt"])
        sfn_tri = _score_fn_from_map(ds["wmaps"]["Tri_View"])

        rf_ds = rf_art["datasets"].get(ds_name)

        # Define strategy evaluators cleanly in a uniform list of specs
        specs: list[dict[str, Any]] = []

        # 1. PACT families (PACT_1Pass, PACT_Dual, PACT_TriView) across tau in {0.3..0.7}
        for fam_lbl, ver_kind, sfn, passes in (
            ("PACT_1Pass", "p_adapt", sfn_adapt, 1),
            ("PACT_Dual", "dual", sfn_dual, 2),
            ("PACT_TriView", "tri", sfn_tri, 2),
        ):
            for tau in (0.30, 0.40, 0.50, 0.60, 0.70):
                specs.append(
                    {
                        "kind": "pact",
                        "family": fam_lbl,
                        "config": f"{fam_lbl}_t{tau:.1f}_TPCS",
                        "sfn": sfn,
                        "cfg": PactRoutingConfig(mode="2to4to8", tier1_tau=tau, tier2_tau=tau, support_variant="full_tpcs"),
                        "ver_kind": ver_kind,
                        "passes": passes,
                    }
                )
            specs.append(
                {
                    "kind": "pact",
                    "family": fam_lbl,
                    "config": f"{fam_lbl}_t0.5_Kvalid",
                    "sfn": sfn,
                    "cfg": PactRoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, support_variant="filter_only_kvalid"),
                    "ver_kind": ver_kind,
                    "passes": passes,
                }
            )
            specs.append(
                {
                    "kind": "ungated_vervote",
                    "family": "Ungated_VerVote",
                    "config": f"B_NoGate_VerVote_{ver_kind}",
                    "sfn": sfn,
                    "ver_kind": ver_kind,
                    "passes": passes,
                }
            )

        # 2. Fixed K4 / K8 with p_adapt, Dual, Tri
        for ver_kind, sfn, passes in (("p_adapt", sfn_adapt, 1), ("Dual", sfn_dual, 2), ("Tri", sfn_tri, 2)):
            vk_l = ver_kind.lower() if ver_kind != "Tri" else "tri"
            for k_sz in (4, 8):
                specs.append(
                    {
                        "kind": "fixed",
                        "family": "Fixed_Verifier",
                        "config": f"Fixed_Hetero_K{k_sz}_{ver_kind}",
                        "k_sz": k_sz,
                        "sfn": sfn,
                        "ver_kind": vk_l,
                        "passes": passes,
                    }
                )

        # 3. Faithful ModelSwitch_Weighted + VoteOnly + GateVote (using dev W_beta)
        for order_lbl, order_arg, w_pair in (
            ("DS2Q38", "a_then_b", (w_ds_dev, w_q38_dev)),
            ("Q38toDS", "b_then_a", (w_q38_dev, w_ds_dev)),
        ):
            for kf, ks_2, gamma in ((2, 2, 1.00), (2, 4, 1.00), (4, 4, 0.75), (4, 4, 1.00)):
                specs.append(
                    {
                        "kind": "modelswitch",
                        "family": "ModelSwitch_Weighted",
                        "config": f"MS_Weighted_{order_lbl}_k{kf}+{ks_2}_g{gamma:.2f}",
                        "order": order_arg,
                        "kf": kf,
                        "ks2": ks_2,
                        "gamma": gamma,
                        "agg": "weighted_ms",
                        "w_pair": w_pair,
                        "sfn": None,
                        "gate_tau": None,
                        "ver_kind": "none",
                        "passes": 0,
                    }
                )
                specs.append(
                    {
                        "kind": "modelswitch",
                        "family": "ModelSwitch+p_adapt_VoteOnly",
                        "config": f"MS_Vote_{order_lbl}_k{kf}+{ks_2}_g{gamma:.2f}+p_adapt",
                        "order": order_arg,
                        "kf": kf,
                        "ks2": ks_2,
                        "gamma": gamma,
                        "agg": "unweighted",
                        "w_pair": w_pair,
                        "sfn": sfn_adapt,
                        "gate_tau": None,
                        "ver_kind": "p_adapt",
                        "passes": 1,
                    }
                )
            for kf, ks_2 in ((2, 2), (2, 4)):
                for gtau in (0.30, 0.50, 0.70):
                    specs.append(
                        {
                            "kind": "modelswitch",
                            "family": "ModelSwitch+p_adapt_GateVote",
                            "config": f"MS_Gate_{order_lbl}_k{kf}+{ks_2}_gt{gtau:.1f}+p_adapt",
                            "order": order_arg,
                            "kf": kf,
                            "ks2": ks_2,
                            "gamma": 1.00,
                            "agg": "unweighted",
                            "w_pair": w_pair,
                            "sfn": sfn_adapt,
                            "gate_tau": gtau,
                            "ver_kind": "p_adapt",
                            "passes": 1,
                        }
                    )

        # 4. ReasonFlux-PRM-1.5B & 7B swept across tau in {0.3..0.7} + Fixed K4/K8 (on Hard-201 & frozen200)
        if rf_ds is not None:
            for rf_fam, rf_key in (("ReasonFlux_1.5B", "RF_1.5B_last"), ("ReasonFlux_7B", "RF_7B_last"), ("ReasonFlux_7B", "RF_7B_mean")):
                rf_sfn = _score_fn_from_map(rf_ds["wmaps"][rf_key])
                rf_lat = rf_ds["lat_ms"][rf_key]
                for tau in (0.30, 0.40, 0.50, 0.60, 0.70):
                    specs.append(
                        {
                            "kind": "pact",
                            "family": rf_fam,
                            "config": f"{rf_key}_t{tau:.1f}_TPCS",
                            "sfn": rf_sfn,
                            "cfg": PactRoutingConfig(mode="2to4to8", tier1_tau=tau, tier2_tau=tau, support_variant="full_tpcs"),
                            "ver_kind": "rf",
                            "rf_lat_map": rf_lat,
                            "passes": 1,
                        }
                    )
            for rf_key, rf_lbl in (("RF_1.5B_last", "RF15B"), ("RF_7B_mean", "RF7B_mean")):
                rf_sfn = _score_fn_from_map(rf_ds["wmaps"][rf_key])
                rf_lat = rf_ds["lat_ms"][rf_key]
                for k_sz in (4, 8):
                    specs.append(
                        {
                            "kind": "fixed",
                            "family": "Fixed_Verifier",
                            "config": f"Fixed_Hetero_K{k_sz}_{rf_lbl}",
                            "k_sz": k_sz,
                            "sfn": rf_sfn,
                            "ver_kind": "rf",
                            "rf_lat_map": rf_lat,
                            "passes": 1,
                        }
                    )

        # 5. ESC, ASC, Ungated_SC, LLM_Jury
        for w in (2, 4):
            specs.append({"kind": "esc", "family": "ESC", "config": f"ESC_W{w}_Hetero", "window": w, "ver_kind": "none", "passes": 0})
        for p_stop in (0.85, 0.90, 0.95):
            specs.append({"kind": "asc", "family": "ASC", "config": f"ASC_p{p_stop:.2f}_Hetero", "p_stop": p_stop, "ver_kind": "none", "passes": 0})
        specs.append({"kind": "ungated_sc", "family": "Ungated_SC", "config": "Adap_Ungated_SC", "ver_kind": "none", "passes": 0})
        if ds_name == "frozen200":
            for jlbl, k_each, n_fams in (("Jury_2Fam_K4", 2, 2), ("Jury_2Fam_K8", 4, 2), ("Jury_3Fam_K6", 2, 3), ("Jury_3Fam_K12", 4, 3)):
                specs.append({"kind": "jury", "family": "LLM_Jury", "config": jlbl, "k_each": k_each, "n_fams": n_fams, "ver_kind": "none", "passes": 0})

        # Accumulators
        n_sp = len(specs)
        acc_items: list[list[TrustworthyItem]] = [[] for _ in range(n_sp)]
        acc_ks: list[list[int]] = [[] for _ in range(n_sp)]
        acc_es: list[list[bool]] = [[] for _ in range(n_sp)]
        acc_ptok: list[list[int]] = [[] for _ in range(n_sp)]
        acc_otok: list[list[int]] = [[] for _ in range(n_sp)]
        acc_gser: list[list[float]] = [[] for _ in range(n_sp)]
        acc_gpar: list[list[float]] = [[] for _ in range(n_sp)]
        acc_vsc: list[list[int]] = [[] for _ in range(n_sp)]
        acc_vms: list[list[float]] = [[] for _ in range(n_sp)]

        glm_by_pid = datasets["DS_GLM_frozen200"]["glm_only_by_pid"] if ds_name == "frozen200" else None
        rng = random.Random(seed)
        dummy_sfn = lambda _t: 1.0

        for _ in range(n_perms):
            for pid in pids:
                a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                rng.shuffle(a_tr)
                rng.shuffle(b_tr)
                a_k4, b_k4 = a_tr[:4], b_tr[:4]
                gid = str(a_k4[0]["question_group_id"])
                interleaved = [x for pair in zip(a_k4, b_k4) for x in pair]
                c_k4 = None
                if glm_by_pid is not None:
                    c_tr = list(glm_by_pid[pid])
                    rng.shuffle(c_tr)
                    c_k4 = c_tr[:4]

                for idx, sp in enumerate(specs):
                    skind = sp["kind"]
                    used: list[dict[str, Any]]
                    if skind == "pact":
                        pr = route_prefix_causal(a_k4, b_k4, sp["sfn"], sp["cfg"])
                        used = _prefix_traces_for_pact_tier(a_k4, b_k4, pr.exit_tier)
                        has_a, corr, conf, k_u, tot_t, es_f = pr.has_answer, pr.correct, pr.confidence, pr.k_used, pr.total_tokens, (pr.exit_tier < 3)
                        g_par = _gen_par_pact(used, a_k4, b_k4) if has_gen_lat else 0.0
                    elif skind == "ungated_vervote":
                        pr = route_2x2_ablation(a_k4, b_k4, sp["sfn"], use_verifier_gate=False, use_verifier_vote=True, support_variant="full_tpcs")
                        used = _prefix_traces_for_pact_tier(a_k4, b_k4, pr.exit_tier)
                        has_a, corr, conf, k_u, tot_t, es_f = pr.has_answer, pr.correct, pr.confidence, pr.k_used, pr.total_tokens, (pr.exit_tier < 3)
                        g_par = _gen_par_pact(used, a_k4, b_k4) if has_gen_lat else 0.0
                    elif skind == "ungated_sc":
                        pr = route_prefix_causal(a_k4, b_k4, dummy_sfn, PactRoutingConfig(mode="2to4to8", tier1_tau=0.0, tier2_tau=0.0, support_variant="filter_unweighted_k"))
                        used = _prefix_traces_for_pact_tier(a_k4, b_k4, pr.exit_tier)
                        has_a, corr, conf, k_u, tot_t, es_f = pr.has_answer, pr.correct, pr.confidence, pr.k_used, pr.total_tokens, (pr.exit_tier < 3)
                        g_par = _gen_par_pact(used, a_k4, b_k4) if has_gen_lat else 0.0
                    elif skind == "fixed":
                        k_half = sp["k_sz"] // 2
                        used = a_k4[:k_half] + b_k4[:k_half]
                        ws = [0.0 if t.get("skip_prm") else float(sp["sfn"](t)) for t in used]
                        rf, cf = compute_tpcs_support(used, ws, variant="full_tpcs")
                        has_a, corr, conf, k_u, tot_t, es_f = (rf["majority_answer"] is not None), bool(rf["majority_correct"]), float(cf), len(used), sum(int(t["total_tokens"]) for t in used), False
                        g_par = max(float(t["latency_s"]) for t in used) if has_gen_lat else 0.0
                    elif skind == "modelswitch":
                        mr = evaluate_modelswitch(
                            a_k4,
                            b_k4,
                            consistency_threshold=sp["gamma"],
                            k_first=sp["kf"],
                            k_second=sp["ks2"],
                            order=sp["order"],
                            score_fn=sp["sfn"],
                            aggregation=sp["agg"],
                            external_weights=sp["w_pair"],
                            verifier_gate_tau=sp["gate_tau"],
                        )
                        s1, s2 = mr["stage_sizes"]
                        p1_tr, p2_tr = (a_k4, b_k4) if sp["order"] == "a_then_b" else (b_k4, a_k4)
                        used = p1_tr[:s1] + (p2_tr[:s2] if s2 > 0 else [])
                        has_a, corr, conf, k_u, tot_t, es_f = mr["has_answer"], mr["correct"], mr["confidence"], mr["k_used"], mr["total_tokens"], mr["early_stopped"]
                        g_par = _gen_par_modelswitch(a_k4, b_k4, sp["order"], s1, s2) if has_gen_lat else 0.0
                    elif skind == "esc":
                        used = _run_esc_causal(interleaved, window=sp["window"])
                        rb, cb = compute_tpcs_support(used, None, variant="filter_unweighted_k")
                        has_a, corr, conf, k_u, tot_t, es_f = (rb["majority_answer"] is not None), bool(rb["majority_correct"]), float(cb), len(used), sum(int(t["total_tokens"]) for t in used), (len(used) < 8)
                        g_par = _gen_par_esc(used, sp["window"]) if has_gen_lat else 0.0
                    elif skind == "asc":
                        used = _run_asc_causal(interleaved, p_stop=sp["p_stop"], min_k=2)
                        rb, cb = compute_tpcs_support(used, None, variant="filter_unweighted_k")
                        has_a, corr, conf, k_u, tot_t, es_f = (rb["majority_answer"] is not None), bool(rb["majority_correct"]), float(cb), len(used), sum(int(t["total_tokens"]) for t in used), (len(used) < 8)
                        g_par = _gen_par_asc(used, min_k=2) if has_gen_lat else 0.0
                    elif skind == "jury":
                        ke = sp["k_each"]
                        fams = [a_k4[:ke], b_k4[:ke]] if sp["n_fams"] == 2 else [a_k4[:ke], b_k4[:ke], c_k4[:ke]]
                        used = [t for fp in fams for t in fp]
                        jr = evaluate_llm_jury(fams, mode="equal_family")
                        has_a, corr, conf, k_u, tot_t, es_f = jr["has_answer"], jr["correct"], jr["confidence"], jr["k_used"], jr["total_tokens"], False
                        g_par = max(float(t["latency_s"]) for t in used) if has_gen_lat else 0.0
                    else:
                        raise ValueError(f"Unknown spec kind: {skind}")

                    acc_items[idx].append(TrustworthyItem(pid, gid, sp["config"], has_a, corr, conf, tot_t))
                    acc_ks[idx].append(k_u)
                    acc_es[idx].append(es_f)

                    if has_gen_lat:
                        acc_ptok[idx].append(sum(int(t.get("prompt_tokens", 0)) for t in used))
                        acc_otok[idx].append(sum(int(t.get("output_tokens", 0)) for t in used))
                        acc_gser[idx].append(sum(float(t["latency_s"]) for t in used))
                        acc_gpar[idx].append(g_par)

                    vk = sp["ver_kind"]
                    if vk == "none":
                        acc_vsc[idx].append(0)
                        acc_vms[idx].append(0.0)
                    elif vk == "rf":
                        lat_m = sp["rf_lat_map"]
                        sc_tr = [t for t in used if not t.get("skip_prm")]
                        acc_vsc[idx].append(len(sc_tr))
                        acc_vms[idx].append(sum(float(lat_m.get(str(t["trace_key"]), 0.0)) for t in sc_tr))
                    else:
                        sc_cnt = sum(1 for t in used if not t.get("skip_prm"))
                        acc_vsc[idx].append(sc_cnt)
                        acc_vms[idx].append(sc_cnt * _ver_latency_per_trace_ms(ds_name, vk, tc))

        # Summarize all strategy rows
        rows: list[dict[str, Any]] = []
        by_cfg: dict[str, dict[str, Any]] = {}
        items_by_cfg: dict[str, list[TrustworthyItem]] = {}
        for idx, sp in enumerate(specs):
            s = _summarize_selective_draws(acc_items[idx], acc_ks[idx], len(pids), n_perms)
            s.update(compute_false_consensus_early_stop_metrics(acc_items[idx], acc_es[idx]))
            s.update(
                _compute_e2e_fields(
                    avg_tok=s["avg_tok"],
                    prompt_toks=acc_ptok[idx],
                    output_toks=acc_otok[idx],
                    gen_serial_list=acc_gser[idx],
                    gen_parallel_list=acc_gpar[idx],
                    ver_scored_counts=acc_vsc[idx],
                    ver_gpu_ms_list=acc_vms[idx],
                    ver_passes_per_trace=sp["passes"],
                    has_gen_latency=has_gen_lat,
                )
            )
            s["family"] = sp["family"]
            s["config"] = sp["config"]
            rows.append(s)
            by_cfg[sp["config"]] = s
            items_by_cfg[sp["config"]] = acc_items[idx]

        # Cost-at-Matched-Risk@80% by avg_tok, e2e_cost_usd_per_1k, and e2e_parallel_s
        if ds_name == "Hard-201":
            r_targets, min_acc = (0.060, 0.065, 0.075, 0.085), 0.85
        elif ds_name == "frozen200":
            r_targets, min_acc = (0.005, 0.010, 0.015, 0.020), 0.94
        else:
            r_targets, min_acc = (0.030, 0.035, 0.040, 0.050), 0.90

        frontier_tok = compute_cost_at_matched_risk(rows, coverage_key="0.80", risk_targets=r_targets, min_acc=min_acc, cost_key="avg_tok")
        frontier_usd = compute_cost_at_matched_risk(rows, coverage_key="0.80", risk_targets=r_targets, min_acc=min_acc, cost_key="e2e_cost_usd_per_1k")
        frontier_lat = (
            compute_cost_at_matched_risk(rows, coverage_key="0.80", risk_targets=r_targets, min_acc=min_acc, cost_key="e2e_parallel_s")
            if has_gen_lat
            else None
        )

        # Key paired cluster bootstrap comparisons vs PACT_1Pass_t0.5_TPCS
        anchor = "PACT_1Pass_t0.5_TPCS"
        comp_targets = [
            "MS_Weighted_Q38toDS_k2+4_g1.00",
            "MS_Weighted_DS2Q38_k2+4_g1.00",
            "MS_Vote_Q38toDS_k2+4_g1.00+p_adapt",
            "MS_Gate_Q38toDS_k2+4_gt0.5+p_adapt",
            "B_NoGate_VerVote_p_adapt",
            "Fixed_Hetero_K4_p_adapt",
            "Fixed_Hetero_K8_p_adapt",
        ]
        if rf_ds is not None:
            comp_targets.extend(["RF_1.5B_last_t0.5_TPCS", "RF_7B_last_t0.5_TPCS", "RF_7B_mean_t0.5_TPCS"])

        paired = {
            f"{anchor}_vs_{tgt}": paired_cluster_bootstrap_selective(
                items_by_cfg[tgt], items_by_cfg[anchor], n_problems=len(pids), n_draws=n_perms, coverages=(0.80,), n_boot=n_boot, seed=seed
            )
            for tgt in comp_targets
            if tgt in items_by_cfg
        }

        out["datasets"][ds_name] = {
            "has_gen_latency": has_gen_lat,
            "min_acc_floor": min_acc,
            "risk_targets": list(r_targets),
            "all_points": rows,
            "frontier_avg_tok": frontier_tok,
            "frontier_e2e_usd_per_1k": frontier_usd,
            "frontier_e2e_parallel_s": frontier_lat,
            "paired_vs_PACT_1Pass": paired,
        }

    return out


def _run_module3_pact_1pass_lockin(
    datasets: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    seed: int,
) -> dict[str, Any]:
    """WP-13: Consolidated single-default PACT-1Pass evaluation across all 7 configs + Global vs Tier Platt."""
    candidates = (
        ("PACT_1Pass_TPCS", "p_adapt", "full_tpcs"),
        ("PACT_1Pass_Kvalid", "p_adapt", "filter_only_kvalid"),
        ("PACT_Dual_TPCS", "Dual_zs_adapt", "full_tpcs"),
        ("PACT_TriView_TPCS", "Tri_View", "full_tpcs"),
    )
    table_7: dict[str, Any] = {}
    h201_items: dict[str, tuple[list[TrustworthyItem], list[int]]] = {}
    f200_items: dict[str, tuple[list[TrustworthyItem], list[int]]] = {}
    cfg_default = PactRoutingConfig()

    for ds_name, ds in datasets.items():
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        ds_res: dict[str, Any] = {"kind": ds["kind"], "n_problems": len(pids), "methods": {}}
        for mlbl, vkey, var in candidates:
            sfn = _score_fn_from_map(ds["wmaps"][vkey])
            its: list[TrustworthyItem] = []
            ks: list[int] = []
            es_flags: list[bool] = []
            tiers: list[int] = []
            rng = random.Random(seed)
            for _ in range(n_perms):
                for pid in pids:
                    a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                    rng.shuffle(a_tr)
                    rng.shuffle(b_tr)
                    res = route_prefix_causal(a_tr[:4], b_tr[:4], sfn, PactRoutingConfig(support_variant=var))
                    its.append(TrustworthyItem(pid, res.question_group_id, mlbl, res.has_answer, res.correct, res.confidence, res.total_tokens))
                    ks.append(res.k_used)
                    es_flags.append(res.exit_tier < 3)
                    tiers.append(res.exit_tier)
            s = _summarize_selective_draws(its, ks, len(pids), n_perms)
            s.update(compute_false_consensus_early_stop_metrics(its, es_flags))
            ds_res["methods"][mlbl] = s
            if ds_name == "Hard-201":
                h201_items[mlbl] = (its, tiers)
            elif ds_name == "frozen200":
                f200_items[mlbl] = (its, tiers)
        table_7[ds_name] = ds_res

    calib_cmp: dict[str, Any] = {}
    n_f = len(datasets["frozen200"]["pids"])
    for mlbl in ("PACT_1Pass_TPCS", "PACT_Dual_TPCS", "PACT_TriView_TPCS"):
        h_its, h_tiers = h201_items[mlbl]
        f_its, f_tiers = f200_items[mlbl]
        h_s = [float(x.confidence) if x.has_answer else 0.0 for x in h_its]
        h_y = [1 if (x.has_answer and x.correct) else 0 for x in h_its]
        f_s = [float(x.confidence) if x.has_answer else 0.0 for x in f_its]

        pl_g = fit_platt_calibrator(h_s, h_y)
        pl_t = fit_tier_conditioned_platt(h_s, h_y, h_tiers, min_samples_per_tier=20)
        fg_p = apply_platt_calibrator(f_s, pl_g)
        ft_p = apply_tier_conditioned_platt(f_s, f_tiers, pl_t)

        def _swap(its: list[TrustworthyItem], ps: list[float], tag: str) -> list[TrustworthyItem]:
            return [
                TrustworthyItem(x.problem_id, x.question_group_id, tag, x.has_answer, x.correct, float(p) if x.has_answer else 0.0, x.total_tokens)
                for x, p in zip(its, ps)
            ]

        calib_cmp[mlbl] = {
            "raw": _summarize_selective_draws(f_its, [1] * len(f_its), n_f, n_perms),
            "global_platt": _summarize_selective_draws(_swap(f_its, fg_p, "g"), [1] * len(f_its), n_f, n_perms),
            "tier_conditioned_platt": _summarize_selective_draws(_swap(f_its, ft_p, "t"), [1] * len(f_its), n_f, n_perms),
        }

    return {"seven_configs": table_7, "global_vs_tier_platt_frozen200": calib_cmp}


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# PACT Phase 3 深度因果与完整前沿评测报告（WP-11 ~ WP-13）",
        "",
        f"- 排列：`{report['n_perms']}` × 簇 Bootstrap：`{report['n_boot']}`（按 `question_group_id` 聚簇）",
        f"- 耗时：`{report['elapsed_s']}s` · `results/track2-frozen200/` 只读未改 · 零新增 API/GPU 费用",
        "",
        "---",
        "",
        "## Module 1 (WP-11)：错误早停因果机理三分拆解与门控恢复审计",
        "",
    ]
    m1 = report["module1_early_stop_mechanism"]
    for ds_name, ver_dict in m1.items():
        lines.extend([f"### {ds_name}", ""])
        for mode_lbl, mode_key in (
            ("Gate over VerVote (D vs B)", "gate_over_vervote"),
            ("Full PACT over Ungated SC (D vs A)", "full_pact_over_ungated_sc"),
        ):
            lines.extend(
                [
                    f"#### {mode_lbl}",
                    "| 验证器 | Ungated ES% | Ungated FC-ESR | Gated FC-ESR | SelShare | RecShare | UnrecShare | RecInt% | RecFlip\\|Int% | TrueConFIR% | ExtraTok/Q | ProdRec% | UnrecWaste% |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for vn, vd in ver_dict.items():
                r = vd[mode_key]
                sh = r["fc_shares_within_fc"]
                ir = r["interception_and_recovery"]
                tc_c = r["true_consensus_cost"]
                etc = r["extra_token_conservation"]
                lines.append(
                    f"| `{vn}` | {r['ungated_es_rate']:.2%} | {r['ungated_fc_esr']:.4f} | {r['gated_fc_esr']:.4f} | "
                    f"{sh['selection_error']:.1%} | {sh['recoverable_error']:.1%} | {sh['unrecoverable_error']:.1%} | "
                    f"{ir['recoverable_interception_rate']:.1%} | {ir['recoverable_flip_given_intercepted']:.1%} | "
                    f"{tc_c['false_interception_rate']:.2%} | {etc['extra_tok_per_problem']:.1f} | "
                    f"{etc['share_productive_recovery']:.1%} | {etc['share_unrecoverable_waste']:.1%} |"
                )
            lines.append("")

        lines.extend(["#### 发生共识前缀子集上的判别力 AUROC", "| 验证器 | Tier-1 N | Tier-1 Err% | Tier-1 AUROC | Tier-2 N | Tier-2 Err% | Tier-2 AUROC |", "|---|---:|---:|---:|---:|---:|---:|"])
        for vn, vd in ver_dict.items():
            cd = vd["consensus_discriminability"]
            lines.append(
                f"| `{vn}` | {cd['tier1_n']} | {cd['tier1_err_rate']:.3%} | {cd['tier1_auroc']} | "
                f"{cd['tier2_n']} | {cd['tier2_err_rate']:.3%} | {cd['tier2_auroc']} |"
            )
        lines.append("")

    lines.extend(["---", "", "## Module 2 (WP-12)：完整公平 Cost-at-Matched-Risk@80% 前沿与端到端延迟开销分解", ""])
    m2 = report["module2_complete_frontier"]
    w_info = m2["modelswitch_dev_external_weights_hard201"]
    lines.append(f"- **ModelSwitch 开发集外部权重（`Hard-201` 单轨准确率）**：`W_beta(DS)={w_info['w_beta_DS']}`, `W_beta(Q38)={w_info['w_beta_Q38']}`")
    lines.append("")

    for ds_name, dd in m2["datasets"].items():
        lines.extend([f"### {ds_name}（Min Acc ≥ `{dd['min_acc_floor']:.2f}`）", ""])
        lines.append("#### A. Cost-at-Matched-Risk@80% 按 Avg Tok 最小可行配置")
        for a_k, fams in dd["frontier_avg_tok"].items():
            lines.append(f"- **Risk@80% ≤ `{a_k}`**:")
            for fam, fd in sorted(fams.items()):
                if fd["feasible"]:
                    lines.append(f"  - `{fam}`: min AvgTok=`{fd['min_avg_tok']:,.1f}` (`{fd['config']}`, Acc=`{fd['acc']:.4f}`, Risk@80%=`{fd['risk']:.5f}`, E-AURC=`{fd['eaurc']:.5f}`)")
                else:
                    lines.append(f"  - `{fam}`: *Infeasible*")
        lines.append("")
        lines.append("#### B. Cost-at-Matched-Risk@80% 按 E2E USD / 1k 查询最小可行配置")
        for a_k, fams in dd["frontier_e2e_usd_per_1k"].items():
            lines.append(f"- **Risk@80% ≤ `{a_k}`**:")
            for fam, fd in sorted(fams.items()):
                if fd["feasible"]:
                    lines.append(f"  - `{fam}`: min USD/1k=`${fd['min_cost']:.4f}` (`{fd['config']}`, AvgTok=`{fd['min_avg_tok']:,.1f}`, Risk@80%=`{fd['risk']:.5f}`)")
                else:
                    lines.append(f"  - `{fam}`: *Infeasible*")
        if dd["frontier_e2e_parallel_s"] is not None:
            lines.append("")
            lines.append("#### C. Cost-at-Matched-Risk@80% 按端到端并行关键路径延迟（s/query）")
            for a_k, fams in dd["frontier_e2e_parallel_s"].items():
                lines.append(f"- **Risk@80% ≤ `{a_k}`**:")
                for fam, fd in sorted(fams.items()):
                    if fd["feasible"]:
                        lines.append(f"  - `{fam}`: min E2E_Lat=`{fd['min_cost']:.3f}s` (`{fd['config']}`, Risk@80%=`{fd['risk']:.5f}`)")
                    else:
                        lines.append(f"  - `{fam}`: *Infeasible*")

        lines.extend(["", "#### D. 代表性策略端到端开销与延迟分解（含验证器前向 & GPU 折算成本）", "| 策略 | AvgTok | Acc | AURC | Risk@80% | GenPar(s) | VerScored | VerGPU(ms) | E2E_Par(s) | VerLat% | GenUSD/1k | VerUSD/1k | E2E_USD/1k |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        show_prefixes = (
            "PACT_1Pass_t0.5_TPCS", "PACT_1Pass_t0.3_TPCS", "PACT_Dual_t0.5_TPCS", "PACT_TriView_t0.5_TPCS",
            "B_NoGate_VerVote_p_adapt", "Fixed_Hetero_K4_p_adapt", "Fixed_Hetero_K8_p_adapt", "Fixed_Hetero_K8_Tri",
            "MS_Weighted_Q38toDS_k2+4_g1.00", "MS_Weighted_DS2Q38_k2+4_g1.00",
            "MS_Vote_Q38toDS_k2+4_g1.00+p_adapt", "MS_Gate_Q38toDS_k2+4_gt0.5+p_adapt",
            "RF_1.5B_last_t0.5_TPCS", "RF_7B_last_t0.5_TPCS", "RF_7B_mean_t0.5_TPCS",
            "ESC_W2_Hetero", "ASC_p0.90_Hetero", "Adap_Ungated_SC", "Jury_3Fam_K6",
        )
        for r in dd["all_points"]:
            if r["config"] in show_prefixes:
                gp = f"{r['gen_parallel_s']:.2f}" if r["gen_parallel_s"] is not None else "N/A"
                ep = f"{r['e2e_parallel_s']:.2f}" if r["e2e_parallel_s"] is not None else "N/A"
                vs = f"{r['ver_latency_share_pct']:.2f}%" if r["ver_latency_share_pct"] is not None else "N/A"
                lines.append(
                    f"| `{r['config']}` | {r['avg_tok']:,.1f} | {r['acc']:.4f} | {r['aurc']:.5f} | {r['risk_at_coverage']['0.80']:.5f} | "
                    f"{gp} | {r['avg_ver_scored_traces']:.2f} | {r['ver_gpu_ms']:.1f} | {ep} | {vs} | "
                    f"${r['gen_usd_per_1k']:.2f} | ${r['ver_usd_per_1k']:.4f} | ${r['e2e_cost_usd_per_1k']:.2f} |"
                )
        lines.append("")

    lines.extend(["---", "", "## Module 3 (WP-13)：唯一默认主方法 `PACT-1Pass` 全景锁定汇总", ""])
    m3 = report["module3_pact_1pass_lockin"]
    lines.extend(["| 数据集 | 方案 | Avg Tok | Acc | AURC | E-AURC | Risk@80% | FC-ESR |", "|---|---|---:|---:|---:|---:|---:|---:|"])
    for ds_name, dd in m3["seven_configs"].items():
        for mlbl, cs in dd["methods"].items():
            lines.append(
                f"| `{ds_name}` | `{mlbl}` | {cs['avg_tok']:,.1f} | {cs['acc']:.4f} | {cs['aurc']:.5f} | {cs['eaurc']:.5f} | {cs['risk_at_coverage']['0.80']:.5f} | {cs['fc_esr']:.4f} |"
            )
    lines.extend(["", "### Global Platt vs Tier-Conditioned Platt（`Hard-201` 拟合 → `frozen200`）", "", "| 方案 | 校准模式 | AURC | E-AURC | Risk@80% | ECE | Brier |", "|---|---|---:|---:|---:|---:|---:|"])
    for mlbl, cd in m3["global_vs_tier_platt_frozen200"].items():
        for mk in ("raw", "global_platt", "tier_conditioned_platt"):
            cs = cd[mk]
            lines.append(f"| `{mlbl}` | `{mk}` | {cs['aurc']:.5f} | {cs['eaurc']:.5f} | {cs['risk_at_coverage']['0.80']:.5f} | {cs['ece']:.5f} | {cs['brier']:.5f} |")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PACT Phase 3 evaluation suite (WP-11..WP-13).")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = _load_all_datasets()
    rf_art = _load_rf_artifacts()
    tc = _timing_constants(rf_art["bench"])
    print(f"[pact-p3] loaded datasets & RF artifacts ({time.time() - t0:.1f}s)", flush=True)

    m1 = _run_module1_early_stop_mechanism(datasets, rf_art, n_perms=args.n_perms, seed=args.seed)
    print(f"[pact-p3] Module 1 (WP-11 early-stop mechanism) done ({time.time() - t0:.1f}s)", flush=True)

    m2 = _run_module2_complete_frontier_and_e2e(datasets, rf_art, tc, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[pact-p3] Module 2 (WP-12 complete frontier & E2E) done ({time.time() - t0:.1f}s)", flush=True)

    m3 = _run_module3_pact_1pass_lockin(datasets, n_perms=args.n_perms, seed=args.seed)
    print(f"[pact-p3] Module 3 (WP-13 PACT-1Pass lock-in) done ({time.time() - t0:.1f}s)", flush=True)

    report = {
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 2),
        "module1_early_stop_mechanism": m1,
        "module2_complete_frontier": m2,
        "module3_pact_1pass_lockin": m3,
    }
    (OUT_DIR / "pact_phase3_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "PACT_PHASE3_REPORT.md").write_text(_render_markdown(report), encoding="utf-8")
    print(f"[pact-p3] wrote {OUT_DIR / 'PACT_PHASE3_REPORT.md'} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
