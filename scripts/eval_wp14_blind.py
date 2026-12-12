"""WP-14 Step 2 pre-registered zero-tuning blind evaluation for BlindDeepMath-100 and Blind2026-90."""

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
    PlattCalibrator,
    analyze_early_stop_mechanism,
    apply_platt_calibrator,
    compute_cost_at_matched_risk,
    compute_ece_and_brier,
    compute_false_consensus_early_stop_metrics,
    compute_tpcs_support,
    evaluate_modelswitch,
    paired_cluster_bootstrap_selective,
    route_2x2_ablation,
    route_prefix_causal,
)
from ricl_experiment.wodag_v2.evaluation import pre_canonicalize_records
from scripts.run_pact_phase3_suite import (
    GEN_USD_PER_1M_REF,
    GPU_USD_PER_HOUR,
    _compute_e2e_fields,
    _gen_par_asc,
    _gen_par_esc,
    _gen_par_modelswitch,
    _gen_par_pact,
    _has_valid_correct,
    _prefix_traces_for_pact_tier,
)
from scripts.run_pact_upgrade_suite import _load_jsonl, _run_asc_causal, _run_esc_causal, _summarize_selective_draws

DM100_DIR = REPO_ROOT / "results" / "pact_wp14_deepmath100"
BLIND90_DIR = REPO_ROOT / "results" / "pact_wp14_blind"
LOCK_PATH = DM100_DIR / "preregistration_lock.json"


def _load_bundle_dataset(meta_path: Path, scores_dir: Path, prefix: str) -> dict[str, Any]:
    meta = _load_jsonl(meta_path)
    pre_canonicalize_records(meta)

    s0 = {str(d["trace_key"]): d for d in _load_jsonl(scores_dir / f"{prefix}_stage0_scores.jsonl")}
    s2b = {str(d["trace_key"]): d for d in _load_jsonl(scores_dir / f"{prefix}_stage2b_scores.jsonl")}
    rf15 = {str(d["trace_key"]): d for d in _load_jsonl(scores_dir / f"{prefix}_rf15b_scores.jsonl")}
    rf7 = {str(d["trace_key"]): d for d in _load_jsonl(scores_dir / f"{prefix}_rf7b_scores.jsonl")}

    fam_a: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    fam_b: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in meta:
        pid = str(r["problem_id"])
        cohort = str(r["cohort"])
        if cohort == "deepseek":
            fam_a[pid].append(r)
        elif cohort in ("qwen3_8", "qwen3.8"):
            fam_b[pid].append(r)

    pids = sorted(pid for pid in fam_a if len(fam_a[pid]) >= 4 and len(fam_b.get(pid, [])) >= 4)
    for pid in pids:
        fam_a[pid].sort(key=lambda x: int(x["sample_idx"]))
        fam_b[pid].sort(key=lambda x: int(x["sample_idx"]))

    wmaps: dict[str, dict[str, float]] = {
        "p_zs": {},
        "p_adapt": {},
        "Dual": {},
        "RF_1.5B_last": {},
        "RF_7B_last": {},
        "RF_7B_mean": {},
    }
    lat_ms: dict[str, dict[str, float]] = {
        "p_zs": {},
        "p_adapt": {},
        "Dual": {},
        "RF_1.5B_last": {},
        "RF_7B_last": {},
        "RF_7B_mean": {},
    }
    valid_meta: list[dict[str, Any]] = []
    for r in meta:
        if r.get("skip_prm") or r.get("is_length_truncated"):
            continue
        tk = str(r["trace_key"])
        valid_meta.append(r)
        z0 = float(s0[tk]["prm_last"])
        za = float(s2b[tk]["ep1_prob"])
        wmaps["p_zs"][tk] = z0
        wmaps["p_adapt"][tk] = za
        wmaps["Dual"][tk] = 0.5 * (z0 + za)
        wmaps["RF_1.5B_last"][tk] = float(rf15[tk]["prm_last"])
        wmaps["RF_7B_last"][tk] = float(rf7[tk]["prm_last"])
        wmaps["RF_7B_mean"][tk] = float(rf7[tk]["prm_mean"])

        l0 = float(s0[tk]["latency_ms"])
        la = float(s2b[tk]["latency_ms"])
        lat_ms["p_zs"][tk] = l0
        lat_ms["p_adapt"][tk] = la
        lat_ms["Dual"][tk] = l0 + la
        lat_ms["RF_1.5B_last"][tk] = float(rf15[tk]["latency_ms"])
        lat_ms["RF_7B_last"][tk] = float(rf7[tk]["latency_ms"])
        lat_ms["RF_7B_mean"][tk] = float(rf7[tk]["latency_ms"])

    return {
        "pids": pids,
        "meta": meta,
        "valid_meta": valid_meta,
        "fam_a": fam_a,
        "fam_b": fam_b,
        "wmaps": wmaps,
        "lat_ms": lat_ms,
    }


def _trace_level_metrics(valid_meta: list[dict[str, Any]], wmaps: dict[str, dict[str, float]], lat_ms: dict[str, dict[str, float]]) -> dict[str, Any]:
    labels_corr = [1 if r.get("correct") else 0 for r in valid_meta]
    labels_err = [0 if c == 1 else 1 for c in labels_corr]
    out: dict[str, Any] = {}
    for vname in ("p_zs", "p_adapt", "Dual", "RF_1.5B_last", "RF_7B_last", "RF_7B_mean"):
        ps = [wmaps[vname][str(r["trace_key"])] for r in valid_meta]
        ls = [lat_ms[vname][str(r["trace_key"])] for r in valid_meta]
        au = compute_auroc(ps, labels_err)
        cal = compute_ece_and_brier(ps, labels_corr)
        out[vname] = {
            "n_scored": len(valid_meta),
            "trace_auroc": round(float(au), 4) if au is not None else None,
            "trace_ece": cal["ece"],
            "trace_brier": cal["brier"],
            "mean_latency_ms": round(float(np.mean(ls)), 2) if ls else 0.0,
        }
    return out


def _sfn(wmap: dict[str, float]) -> Callable[[dict[str, Any]], float]:
    return lambda tr: float(wmap.get(str(tr["trace_key"]), 0.0))


def _evaluate_one_dataset(
    ds_label: str,
    ds: dict[str, Any],
    lock: dict[str, Any],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
    risk_targets: tuple[float, ...],
    min_acc_floor: float | None,
) -> dict[str, Any]:
    pids = ds["pids"]
    fam_a, fam_b = ds["fam_a"], ds["fam_b"]
    wmaps, lat_ms = ds["wmaps"], ds["lat_ms"]
    platt_locked = PlattCalibrator(
        slope=float(lock["global_platt_hard201"]["slope"]),
        intercept=float(lock["global_platt_hard201"]["intercept"]),
    )
    ms_w = (
        float(lock["modelswitch_external_weights_hard201"]["DS"]),
        float(lock["modelswitch_external_weights_hard201"]["Q38"]),
    )

    sfn_adapt = _sfn(wmaps["p_adapt"])
    sfn_zs = _sfn(wmaps["p_zs"])
    sfn_dual = _sfn(wmaps["Dual"])
    sfn_rf15 = _sfn(wmaps["RF_1.5B_last"])
    sfn_rf7_last = _sfn(wmaps["RF_7B_last"])
    sfn_rf7_mean = _sfn(wmaps["RF_7B_mean"])
    dummy_sfn = lambda _t: 1.0

    specs: list[dict[str, Any]] = [
        # Locked primary + pre-registered secondary cost point
        {"kind": "pact", "family": "PACT_1Pass", "config": "PACT_1Pass_t0.5", "sfn": sfn_adapt, "cfg": PactRoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, support_variant="full_tpcs"), "lkey": "p_adapt", "passes": 1},
        {"kind": "pact", "family": "PACT_1Pass", "config": "PACT_1Pass_t0.3", "sfn": sfn_adapt, "cfg": PactRoutingConfig(mode="2to4to8", tier1_tau=0.30, tier2_tau=0.30, support_variant="full_tpcs"), "lkey": "p_adapt", "passes": 1},
        # Dual & ZS variants
        {"kind": "pact", "family": "PACT_Dual", "config": "PACT_Dual_t0.5", "sfn": sfn_dual, "cfg": PactRoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, support_variant="full_tpcs"), "lkey": "Dual", "passes": 2},
        {"kind": "pact", "family": "PACT_Dual", "config": "PACT_Dual_t0.3", "sfn": sfn_dual, "cfg": PactRoutingConfig(mode="2to4to8", tier1_tau=0.30, tier2_tau=0.30, support_variant="full_tpcs"), "lkey": "Dual", "passes": 2},
        {"kind": "pact", "family": "PACT_p_zs", "config": "PACT_p_zs_t0.5", "sfn": sfn_zs, "cfg": PactRoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, support_variant="full_tpcs"), "lkey": "p_zs", "passes": 1},
        # 2x2 Factorial Ablation (p_adapt, tau=0.50)
        {"kind": "ablate_2x2", "family": "Ungated_SC", "config": "A_Ungated_SC", "sfn": sfn_adapt, "gate": False, "vote": False, "lkey": None, "passes": 0},
        {"kind": "ablate_2x2", "family": "B_NoGate_VerVote", "config": "B_NoGate_VerVote_p_adapt", "sfn": sfn_adapt, "gate": False, "vote": True, "lkey": "p_adapt", "passes": 1},
        {"kind": "ablate_2x2", "family": "C_Gate_Unweighted", "config": "C_Gate_Unweighted_p_adapt", "sfn": sfn_adapt, "gate": True, "vote": False, "lkey": "p_adapt", "passes": 1},
        # Fixed-K baselines
        {"kind": "fixed", "family": "Fixed_p_adapt", "config": "Fixed_Hetero_K4_p_adapt", "k_sz": 4, "sfn": sfn_adapt, "lkey": "p_adapt", "passes": 1},
        {"kind": "fixed", "family": "Fixed_p_adapt", "config": "Fixed_Hetero_K8_p_adapt", "k_sz": 8, "sfn": sfn_adapt, "lkey": "p_adapt", "passes": 1},
        {"kind": "fixed", "family": "Fixed_Dual", "config": "Fixed_Hetero_K4_Dual", "k_sz": 4, "sfn": sfn_dual, "lkey": "Dual", "passes": 2},
        {"kind": "fixed", "family": "Fixed_Dual", "config": "Fixed_Hetero_K8_Dual", "k_sz": 8, "sfn": sfn_dual, "lkey": "Dual", "passes": 2},
        {"kind": "fixed", "family": "ReasonFlux_1.5B", "config": "Fixed_Hetero_K4_RF15B", "k_sz": 4, "sfn": sfn_rf15, "lkey": "RF_1.5B_last", "passes": 1},
        {"kind": "fixed", "family": "ReasonFlux_1.5B", "config": "Fixed_Hetero_K8_RF15B", "k_sz": 8, "sfn": sfn_rf15, "lkey": "RF_1.5B_last", "passes": 1},
        {"kind": "fixed", "family": "ReasonFlux_7B", "config": "Fixed_Hetero_K4_RF7B_mean", "k_sz": 4, "sfn": sfn_rf7_mean, "lkey": "RF_7B_mean", "passes": 1},
        {"kind": "fixed", "family": "ReasonFlux_7B", "config": "Fixed_Hetero_K8_RF7B_mean", "k_sz": 8, "sfn": sfn_rf7_mean, "lkey": "RF_7B_mean", "passes": 1},
    ]

    for tau in (0.30, 0.50, 0.70):
        specs.append({"kind": "pact", "family": "ReasonFlux_1.5B", "config": f"RF_1.5B_t{tau:.1f}", "sfn": sfn_rf15, "cfg": PactRoutingConfig(mode="2to4to8", tier1_tau=tau, tier2_tau=tau, support_variant="full_tpcs"), "lkey": "RF_1.5B_last", "passes": 1})
        specs.append({"kind": "pact", "family": "ReasonFlux_7B", "config": f"RF_7B_last_t{tau:.1f}", "sfn": sfn_rf7_last, "cfg": PactRoutingConfig(mode="2to4to8", tier1_tau=tau, tier2_tau=tau, support_variant="full_tpcs"), "lkey": "RF_7B_last", "passes": 1})
        specs.append({"kind": "pact", "family": "ReasonFlux_7B", "config": f"RF_7B_mean_t{tau:.1f}", "sfn": sfn_rf7_mean, "cfg": PactRoutingConfig(mode="2to4to8", tier1_tau=tau, tier2_tau=tau, support_variant="full_tpcs"), "lkey": "RF_7B_mean", "passes": 1})

    # Faithful ModelSwitch + ModelSwitch+p_adapt
    specs.extend([
        {"kind": "modelswitch", "family": "ModelSwitch_Weighted", "config": "MS_Weighted_k2+4", "kf": 2, "ks2": 4, "agg": "weighted_ms", "sfn": None, "gtau": None, "lkey": None, "passes": 0},
        {"kind": "modelswitch", "family": "ModelSwitch_Weighted", "config": "MS_Weighted_k4+4", "kf": 4, "ks2": 4, "agg": "weighted_ms", "sfn": None, "gtau": None, "lkey": None, "passes": 0},
        {"kind": "modelswitch", "family": "ModelSwitch+p_adapt_VoteOnly", "config": "MS_VoteOnly_k2+4+p_adapt", "kf": 2, "ks2": 4, "agg": "unweighted", "sfn": sfn_adapt, "gtau": None, "lkey": "p_adapt", "passes": 1},
        {"kind": "modelswitch", "family": "ModelSwitch+p_adapt_GateVote", "config": "MS_GateVote_k2+4_gt0.5+p_adapt", "kf": 2, "ks2": 4, "agg": "unweighted", "sfn": sfn_adapt, "gtau": 0.50, "lkey": "p_adapt", "passes": 1},
        {"kind": "modelswitch", "family": "ModelSwitch+p_adapt_GateVote", "config": "MS_GateVote_k2+4_gt0.3+p_adapt", "kf": 2, "ks2": 4, "agg": "unweighted", "sfn": sfn_adapt, "gtau": 0.30, "lkey": "p_adapt", "passes": 1},
        # Verifier-free baselines
        {"kind": "esc", "family": "ESC", "config": "ESC_W2_Hetero", "window": 2, "lkey": None, "passes": 0},
        {"kind": "asc", "family": "ASC", "config": "ASC_p0.90_Hetero", "p_stop": 0.90, "lkey": None, "passes": 0},
        {"kind": "homo", "family": "Homo_SC", "config": "Homo_DS_K4_SC", "cohort": "a", "lkey": None, "passes": 0},
        {"kind": "homo", "family": "Homo_SC", "config": "Homo_Q38_K4_SC", "cohort": "b", "lkey": None, "passes": 0},
        {"kind": "pact", "family": "Ungated_SC", "config": "Ungated_Hetero_K8_SC", "sfn": dummy_sfn, "cfg": PactRoutingConfig(mode="always_k8", support_variant="filter_unweighted_k"), "lkey": None, "passes": 0},
    ])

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

    # MECE 3-way records
    mech_1pass_over_ungated: list[dict[str, Any]] = []
    mech_1pass_over_vervote: list[dict[str, Any]] = []
    mech_dual_over_ungated: list[dict[str, Any]] = []
    mech_dual_over_vervote: list[dict[str, Any]] = []

    rng = random.Random(seed)
    for _ in range(n_perms):
        for pid in pids:
            a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            gid = str(a_k4[0]["question_group_id"])
            interleaved = [x for pair in zip(a_k4, b_k4) for x in pair]
            full_ok = _has_valid_correct(a_k4 + b_k4)

            # Shared MECE decomposition tracking
            res_a = route_2x2_ablation(a_k4, b_k4, sfn_adapt, use_verifier_gate=False, use_verifier_vote=False, support_variant="full_tpcs")
            res_b1 = route_2x2_ablation(a_k4, b_k4, sfn_adapt, use_verifier_gate=False, use_verifier_vote=True, support_variant="full_tpcs")
            res_d1 = route_prefix_causal(a_k4, b_k4, sfn_adapt, PactRoutingConfig())
            res_b2 = route_2x2_ablation(a_k4, b_k4, sfn_dual, use_verifier_gate=False, use_verifier_vote=True, support_variant="full_tpcs")
            res_d2 = route_prefix_causal(a_k4, b_k4, sfn_dual, PactRoutingConfig())
            pref_a = _prefix_traces_for_pact_tier(a_k4, b_k4, res_a.exit_tier)
            pref_b1 = _prefix_traces_for_pact_tier(a_k4, b_k4, res_b1.exit_tier)
            pref_b2 = _prefix_traces_for_pact_tier(a_k4, b_k4, res_b2.exit_tier)

            def _rec(u_r: Any, g_r: Any, u_pref: list[dict[str, Any]]) -> dict[str, Any]:
                return {
                    "ungated_early_stopped": u_r.exit_tier < 3,
                    "ungated_correct": u_r.has_answer and u_r.correct,
                    "ungated_exit_tier": u_r.exit_tier,
                    "ungated_k_used": u_r.k_used,
                    "ungated_tokens": u_r.total_tokens,
                    "gated_early_stopped": g_r.exit_tier < 3,
                    "gated_correct": g_r.has_answer and g_r.correct,
                    "gated_exit_tier": g_r.exit_tier,
                    "gated_k_used": g_r.k_used,
                    "gated_tokens": g_r.total_tokens,
                    "prefix_has_valid_correct": _has_valid_correct(u_pref),
                    "full_has_valid_correct": full_ok,
                }

            mech_1pass_over_ungated.append(_rec(res_a, res_d1, pref_a))
            mech_1pass_over_vervote.append(_rec(res_b1, res_d1, pref_b1))
            mech_dual_over_ungated.append(_rec(res_a, res_d2, pref_a))
            mech_dual_over_vervote.append(_rec(res_b2, res_d2, pref_b2))

            for idx, sp in enumerate(specs):
                sk = sp["kind"]
                if sk == "pact":
                    pr = route_prefix_causal(a_k4, b_k4, sp["sfn"], sp["cfg"])
                    used = _prefix_traces_for_pact_tier(a_k4, b_k4, pr.exit_tier)
                    has_a, corr, conf, k_u, tot_t, es_f = pr.has_answer, pr.correct, pr.confidence, pr.k_used, pr.total_tokens, (pr.exit_tier < 3)
                    g_par = _gen_par_pact(used, a_k4, b_k4)
                elif sk == "ablate_2x2":
                    pr = route_2x2_ablation(a_k4, b_k4, sp["sfn"], use_verifier_gate=sp["gate"], use_verifier_vote=sp["vote"], support_variant="full_tpcs")
                    used = _prefix_traces_for_pact_tier(a_k4, b_k4, pr.exit_tier)
                    has_a, corr, conf, k_u, tot_t, es_f = pr.has_answer, pr.correct, pr.confidence, pr.k_used, pr.total_tokens, (pr.exit_tier < 3)
                    g_par = _gen_par_pact(used, a_k4, b_k4)
                elif sk == "fixed":
                    k_half = sp["k_sz"] // 2
                    used = a_k4[:k_half] + b_k4[:k_half]
                    ws = [0.0 if t.get("skip_prm") else float(sp["sfn"](t)) for t in used]
                    rf, cf = compute_tpcs_support(used, ws, variant="full_tpcs")
                    has_a, corr, conf, k_u, tot_t, es_f = (rf["majority_answer"] is not None), bool(rf["majority_correct"]), float(cf), len(used), sum(int(t["total_tokens"]) for t in used), False
                    g_par = max(float(t["latency_s"]) for t in used)
                elif sk == "modelswitch":
                    mr = evaluate_modelswitch(
                        a_k4,
                        b_k4,
                        consistency_threshold=0.75,
                        k_first=sp["kf"],
                        k_second=sp["ks2"],
                        order="a_then_b",
                        score_fn=sp["sfn"],
                        aggregation=sp["agg"],
                        external_weights=ms_w,
                        verifier_gate_tau=sp["gtau"],
                    )
                    s1, s2 = mr["stage_sizes"]
                    used = a_k4[:s1] + (b_k4[:s2] if s2 > 0 else [])
                    has_a, corr, conf, k_u, tot_t, es_f = mr["has_answer"], mr["correct"], mr["confidence"], mr["k_used"], mr["total_tokens"], mr["early_stopped"]
                    g_par = _gen_par_modelswitch(a_k4, b_k4, "a_then_b", s1, s2)
                elif sk == "esc":
                    used = _run_esc_causal(interleaved, window=sp["window"])
                    rb, cb = compute_tpcs_support(used, None, variant="filter_unweighted_k")
                    has_a, corr, conf, k_u, tot_t, es_f = (rb["majority_answer"] is not None), bool(rb["majority_correct"]), float(cb), len(used), sum(int(t["total_tokens"]) for t in used), (len(used) < 8)
                    g_par = _gen_par_esc(used, sp["window"])
                elif sk == "asc":
                    used = _run_asc_causal(interleaved, p_stop=sp["p_stop"], min_k=2)
                    rb, cb = compute_tpcs_support(used, None, variant="filter_unweighted_k")
                    has_a, corr, conf, k_u, tot_t, es_f = (rb["majority_answer"] is not None), bool(rb["majority_correct"]), float(cb), len(used), sum(int(t["total_tokens"]) for t in used), (len(used) < 8)
                    g_par = _gen_par_asc(used, min_k=2)
                elif sk == "homo":
                    used = list(a_k4 if sp["cohort"] == "a" else b_k4)
                    rb, cb = compute_tpcs_support(used, None, variant="filter_unweighted_k")
                    has_a, corr, conf, k_u, tot_t, es_f = (rb["majority_answer"] is not None), bool(rb["majority_correct"]), float(cb), len(used), sum(int(t["total_tokens"]) for t in used), False
                    g_par = max(float(t["latency_s"]) for t in used)
                else:
                    raise ValueError(f"Unknown kind: {sk}")

                acc_items[idx].append(TrustworthyItem(pid, gid, sp["config"], has_a, corr, conf, tot_t))
                acc_ks[idx].append(k_u)
                acc_es[idx].append(es_f)
                acc_ptok[idx].append(sum(int(t.get("prompt_tokens", 0)) for t in used))
                acc_otok[idx].append(sum(int(t.get("output_tokens", 0)) for t in used))
                acc_gser[idx].append(sum(float(t.get("latency_s", 0.0)) for t in used))
                acc_gpar[idx].append(g_par)

                lk = sp["lkey"]
                if lk is None:
                    acc_vsc[idx].append(0)
                    acc_vms[idx].append(0.0)
                else:
                    lm = lat_ms[lk]
                    sc_tr = [t for t in used if not t.get("skip_prm") and not t.get("is_length_truncated")]
                    acc_vsc[idx].append(len(sc_tr))
                    acc_vms[idx].append(sum(float(lm.get(str(t["trace_key"]), 0.0)) for t in sc_tr))

    rows: list[dict[str, Any]] = []
    items_by_cfg: dict[str, list[TrustworthyItem]] = {}
    for idx, sp in enumerate(specs):
        its = acc_items[idx]
        s = _summarize_selective_draws(its, acc_ks[idx], len(pids), n_perms)
        s.update(compute_false_consensus_early_stop_metrics(its, acc_es[idx]))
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
                has_gen_latency=True,
            )
        )
        raw_c = [float(x.confidence) if x.has_answer else 0.0 for x in its]
        y_corr = [1 if (x.has_answer and x.correct) else 0 for x in its]
        cal_p = apply_platt_calibrator(raw_c, platt_locked)
        s["ece_raw"] = s["ece"]
        s["ece_global_platt"] = compute_ece_and_brier([float(p) if x.has_answer else 0.0 for p, x in zip(cal_p, its)], y_corr)["ece"]
        s["brier_global_platt"] = compute_ece_and_brier([float(p) if x.has_answer else 0.0 for p, x in zip(cal_p, its)], y_corr)["brier"]
        s["family"] = sp["family"]
        s["config"] = sp["config"]
        rows.append(s)
        items_by_cfg[sp["config"]] = its

    anchor = "PACT_1Pass_t0.5"
    comp_targets = [
        "ESC_W2_Hetero",
        "A_Ungated_SC",
        "MS_Weighted_k2+4",
        "MS_GateVote_k2+4_gt0.5+p_adapt",
        "B_NoGate_VerVote_p_adapt",
        "Fixed_Hetero_K4_p_adapt",
        "RF_1.5B_t0.5",
        "RF_7B_mean_t0.5",
        "Homo_Q38_K4_SC",
        "Ungated_Hetero_K8_SC",
    ]
    paired = {
        f"{anchor}_vs_{tgt}": paired_cluster_bootstrap_selective(
            items_by_cfg[tgt], items_by_cfg[anchor], n_problems=len(pids), n_draws=n_perms, coverages=(0.80, 0.90), n_boot=n_boot, seed=seed
        )
        for tgt in comp_targets
        if tgt in items_by_cfg
    }

    frontiers = {
        "unconstrained_min_acc": {
            "avg_tok": compute_cost_at_matched_risk(rows, coverage_key="0.80", risk_targets=risk_targets, min_acc=None, cost_key="avg_tok"),
            "e2e_cost_usd_per_1k": compute_cost_at_matched_risk(rows, coverage_key="0.80", risk_targets=risk_targets, min_acc=None, cost_key="e2e_cost_usd_per_1k"),
            "e2e_parallel_s": compute_cost_at_matched_risk(rows, coverage_key="0.80", risk_targets=risk_targets, min_acc=None, cost_key="e2e_parallel_s"),
        },
    }
    if min_acc_floor is not None:
        frontiers[f"min_acc_{min_acc_floor:.2f}"] = {
            "avg_tok": compute_cost_at_matched_risk(rows, coverage_key="0.80", risk_targets=risk_targets, min_acc=min_acc_floor, cost_key="avg_tok"),
            "e2e_cost_usd_per_1k": compute_cost_at_matched_risk(rows, coverage_key="0.80", risk_targets=risk_targets, min_acc=min_acc_floor, cost_key="e2e_cost_usd_per_1k"),
            "e2e_parallel_s": compute_cost_at_matched_risk(rows, coverage_key="0.80", risk_targets=risk_targets, min_acc=min_acc_floor, cost_key="e2e_parallel_s"),
        }

    return {
        "dataset": ds_label,
        "n_problems": len(pids),
        "n_valid_traces_scored": len(ds["valid_meta"]),
        "trace_level": _trace_level_metrics(ds["valid_meta"], wmaps, lat_ms),
        "strategies": rows,
        "paired_vs_PACT_1Pass": paired,
        "early_stop_decomposition": {
            "PACT_1Pass_over_A_Ungated_SC": analyze_early_stop_mechanism(mech_1pass_over_ungated),
            "PACT_1Pass_over_B_NoGate_VerVote": analyze_early_stop_mechanism(mech_1pass_over_vervote),
            "PACT_Dual_over_A_Ungated_SC": analyze_early_stop_mechanism(mech_dual_over_ungated),
            "PACT_Dual_over_B_NoGate_VerVote": analyze_early_stop_mechanism(mech_dual_over_vervote),
        },
        "frontiers": frontiers,
    }


def _render_md(rep: dict[str, Any]) -> str:
    dm = rep["datasets"]["BlindDeepMath-100"]
    b90 = rep["datasets"]["Blind2026-90"]
    lines = [
        "# WP-14 Pre-Registered Zero-Tuning Blind Evaluation Report",
        "",
        f"- **GPU**: `{rep['gpu_timing'].get('gpu_name')}` (`{rep['gpu_timing'].get('dtype')}`, `{rep['gpu_timing'].get('attn_impl')}`)",
        f"- **LoRA SHA256 verified**: `{rep['gpu_timing'].get('lora_adapter_sha256')}`",
        f"- **Post-hoc tuning**: **ZERO** (threshold `0.50`/`0.30`, Hard-201 Platt `slope={rep['lock']['global_platt_hard201']['slope']}`, Hard-201 ModelSwitch weights `DS={rep['lock']['modelswitch_external_weights_hard201']['DS']}, Q38={rep['lock']['modelswitch_external_weights_hard201']['Q38']}` strictly locked prior to trace collection).",
        "",
        "## 1. Trace-Level Verifier Discrimination & Calibration (AutoDL Same-GPU BF16)",
        "",
        "| Dataset | Verifier | n_scored | Trace AUROC ↑ | Trace ECE ↓ | Mean GPU ms/trace |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for ds_key, sub in (("BlindDeepMath-100", dm), ("Blind2026-90", b90)):
        for vn, vm in sub["trace_level"].items():
            lines.append(f"| {ds_key} | `{vn}` | {vm['n_scored']} | {vm['trace_auroc']:.4f} | {vm['trace_ece']:.5f} | {vm['mean_latency_ms']:.2f} ms |")

    for ds_key, sub in (("BlindDeepMath-100 (Primary, n=100)", dm), ("Blind2026-90 (Companion High-Ceiling, n=90)", b90)):
        lines.extend([
            "",
            f"## 2. Main Strategy & Baseline Comparison — {ds_key}",
            "",
            "| Config | Acc ↑ | AvgTok ↓ | AURC ↓ | E-AURC ↓ | Risk@80% ↓ | ECE_raw | ECE_Platt | FC-ESR | USD/1k | E2E Par(s) | Ver ms |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in sub["strategies"]:
            lines.append(
                f"| `{r['config']}` | {r['acc']*100:.2f}% | {r['avg_tok']:,.0f} | {r['aurc']:.5f} | {r['eaurc']:.5f} | {r['risk_at_coverage']['0.80']*100:.2f}% | {r['ece_raw']:.5f} | {r['ece_global_platt']:.5f} | {r['fc_esr']*100:.2f}% | ${r['e2e_cost_usd_per_1k']:.3f} | {r['e2e_parallel_s']:.1f}s | {r['ver_gpu_ms']:.0f} |"
            )

        lines.extend([
            "",
            f"### Paired Cluster Bootstrap (`n_boot=2000`, PACT_1Pass_t0.5 - Baseline) — {ds_key}",
            "",
            "| Comparison | ΔAcc | ΔTokens | ΔAURC (p-val) | ΔE-AURC (p-val) | ΔRisk@80% (p-val) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for k, v in sub["paired_vs_PACT_1Pass"].items():
            lines.append(
                f"| `{k}` | {v['acc']['diff_B_minus_A']:+.4f} ({v['acc']['p_value_display']}) | {v['tokens']['diff_B_minus_A']:+.1f} | {v['aurc']['diff_B_minus_A']:+.5f} ({v['aurc']['p_value_display']}) | {v['eaurc']['diff_B_minus_A']:+.5f} ({v['eaurc']['p_value_display']}) | {v['risk_at_80']['diff_B_minus_A']:+.5f} ({v['risk_at_80']['p_value_display']}) |"
            )

        lines.extend(["", f"### MECE 3-Way Early-Stop Decomposition — {ds_key}", ""])
        for mk, mv in sub["early_stop_decomposition"].items():
            fc = mv["fc_counts"]
            ir = mv["interception_and_recovery"]
            tc = mv["true_consensus_cost"]
            lines.append(
                f"- **`{mk}`**: ungated FC-ESR `{mv['ungated_fc_esr']*100:.2f}%` -> gated `{mv['gated_fc_esr']*100:.2f}%` | sel={fc['selection_error']}, rec={fc['recoverable_error']}, unrec={fc['unrecoverable_error']} (over 100 perms) | rec_intercept={ir['recoverable_interception_rate']*100:.1f}%, rec_true_flip={ir['recoverable_true_flip_rate']*100:.1f}%, TC_false_int={tc['false_interception_rate']*100:.1f}%, TC_harm={tc['harm_rate_over_tc']*100:.3f}%"
            )

        lines.extend(["", f"### Cost-at-Matched-Risk@80% Frontier — {ds_key}", ""])
        for f_name, f_obj in sub["frontiers"].items():
            lines.append(f"#### `{f_name}`")
            tok_tbl = f_obj["avg_tok"]
            usd_tbl = f_obj["e2e_cost_usd_per_1k"]
            lat_tbl = f_obj["e2e_parallel_s"]
            for alpha_k, fam_map in tok_tbl.items():
                feasible_items = [
                    f"{fam}: `{info['config']}` ({info['min_cost']:,.1f} tok, ${usd_tbl[alpha_k][fam]['min_cost']:.2f}/1k, {lat_tbl[alpha_k][fam]['min_cost']:.1f}s, acc={info['acc']*100:.2f}%, risk={info['risk']*100:.2f}%)"
                    for fam, info in fam_map.items()
                    if info.get("feasible")
                ]
                infeasible_fams = [fam for fam, info in fam_map.items() if not info.get("feasible")]
                lines.append(f"- **Risk@80% <= {alpha_k}**: " + ("; ".join(feasible_items) if feasible_items else "none") + (f" | infeasible: {', '.join(infeasible_fams)}" if infeasible_fams else ""))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-tuning WP-14 blind evaluation on BlindDeepMath-100 & Blind2026-90.")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render-only", action="store_true", help="Re-render markdown from saved wp14_blind_report.json")
    args = parser.parse_args()

    if args.render_only:
        rep = json.loads((DM100_DIR / "wp14_blind_report.json").read_text(encoding="utf-8"))
        (DM100_DIR / "WP14_BLIND_REPORT.md").write_text(_render_md(rep), encoding="utf-8")
        print(f"[wp14-eval] Re-rendered {DM100_DIR / 'WP14_BLIND_REPORT.md'}", flush=True)
        return

    t0 = time.time()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    gpu_timing = json.loads((DM100_DIR / "scores" / "wp14_gpu_timing.json").read_text(encoding="utf-8"))

    dm_ds = _load_bundle_dataset(DM100_DIR / "blind_dm100_meta.jsonl", DM100_DIR / "scores", "dm100")
    b90_ds = _load_bundle_dataset(BLIND90_DIR / "blind2026_90_meta.jsonl", BLIND90_DIR / "scores", "blind2026_90")

    report = {
        "elapsed_s": 0.0,
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "lock": lock,
        "gpu_timing": gpu_timing,
        "datasets": {
            "BlindDeepMath-100": _evaluate_one_dataset(
                "BlindDeepMath-100",
                dm_ds,
                lock,
                n_perms=args.n_perms,
                n_boot=args.n_boot,
                seed=args.seed,
                risk_targets=(0.05, 0.08, 0.10, 0.12),
                min_acc_floor=0.73,
            ),
            "Blind2026-90": _evaluate_one_dataset(
                "Blind2026-90",
                b90_ds,
                lock,
                n_perms=args.n_perms,
                n_boot=args.n_boot,
                seed=args.seed,
                risk_targets=(0.005, 0.010, 0.020),
                min_acc_floor=0.98,
            ),
        },
    }
    report["elapsed_s"] = round(time.time() - t0, 2)
    (DM100_DIR / "wp14_blind_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (DM100_DIR / "WP14_BLIND_REPORT.md").write_text(_render_md(report), encoding="utf-8")
    print(f"[wp14-eval] DONE in {report['elapsed_s']}s -> {DM100_DIR / 'WP14_BLIND_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
