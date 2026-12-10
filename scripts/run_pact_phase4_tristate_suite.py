"""Phase 4 offline study (0 GPU / 0 API): Tri-State (Accept/Escalate/Abstain) gating & unlabeled OOD alignment."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import hashlib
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

from ricl_experiment.evaluation.trustworthy import TrustworthyItem
from ricl_experiment.pact import (
    PactRoutingConfig,
    analyze_early_stop_mechanism,
    compute_false_consensus_early_stop_metrics,
    compute_tpcs_support,
    ensure_canonical_answers,
    evaluate_modelswitch,
    paired_cluster_bootstrap_selective,
    route_2x2_ablation,
    route_prefix_causal,
)
from scripts.eval_wp14_blind import BLIND90_DIR, DM100_DIR, _load_bundle_dataset
from scripts.run_pact_phase3_suite import (
    RF_DIR,
    _compute_e2e_fields,
    _gen_par_esc,
    _gen_par_modelswitch,
    _gen_par_pact,
    _has_valid_correct,
    _load_rf_artifacts,
    _prefix_traces_for_pact_tier,
    _timing_constants,
)
from scripts.run_pact_upgrade_suite import _load_all_datasets, _run_esc_causal, _score_fn_from_map, _summarize_selective_draws

OUT_DIR = REPO_ROOT / "results" / "pact_phase4_tristate"
LOCK_PATH = DM100_DIR / "preregistration_lock.json"


def _logit(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    zc = max(-40.0, min(40.0, float(z)))
    return 1.0 / (1.0 + math.exp(-zc))


def _valid_trace_scores(ds: dict[str, Any]) -> list[tuple[str, float]]:
    """Return list of (question_group_id, p_adapt_score) for all non-truncated, scored traces."""
    smap = ds["wmaps"]["p_adapt"]
    out: list[tuple[str, float]] = []
    seen: set[str] = set()
    for cohort_map in (ds["fam_a"], ds["fam_b"]):
        for pid in ds["pids"]:
            for t in cohort_map[pid][:4]:
                tk = str(t["trace_key"])
                if tk in seen or t.get("skip_prm") or t.get("is_length_truncated"):
                    continue
                seen.add(tk)
                out.append((str(t["question_group_id"]), float(smap.get(tk, 0.0))))
    return out


def _distribution_moments(scores: list[float]) -> dict[str, Any]:
    arr = np.asarray(scores, dtype=np.float64)
    logits = np.asarray([_logit(x) for x in scores], dtype=np.float64)
    return {
        "n_valid_traces": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "frac_ge_050": round(float(np.mean(arr >= 0.50)), 4),
        "logit_mean": round(float(np.mean(logits)), 4),
        "logit_std": round(float(np.std(logits)), 4),
    }


def _module1_voi_curve(datasets: dict[str, dict[str, Any]], *, n_perms: int, seed: int) -> dict[str, Any]:
    """Bin Tier-2-unresolved (escalated to Tier 3 under PACT_1Pass_t0.5) draws by max_v4."""
    target = ("Hard-201", "BlindDeepMath-100", "BeyondAIME-100", "GPQA-Diamond")
    bins = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.00001))
    out: dict[str, Any] = {}

    for ds_name in target:
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        sfn = _score_fn_from_map(ds["wmaps"]["p_adapt"])
        rng = random.Random(seed)
        records: list[dict[str, Any]] = []

        for _ in range(n_perms):
            for pid in pids:
                a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                rng.shuffle(a_tr)
                rng.shuffle(b_tr)
                a_k4, b_k4 = a_tr[:4], b_tr[:4]
                res_base = route_prefix_causal(a_k4, b_k4, sfn, PactRoutingConfig())
                if res_base.exit_tier < 3:
                    continue

                k4_pool = a_k4[:2] + b_k4[:2]
                k4_canons = ensure_canonical_answers(k4_pool)
                valid_sc = [
                    float(sfn(t))
                    for t, c in zip(k4_pool, k4_canons)
                    if (not t.get("is_length_truncated")) and (not t.get("skip_prm")) and (c is not None)
                ]
                max_v4 = max(valid_sc) if valid_sc else 0.0
                ws4 = [0.0 if (t.get("skip_prm") or t.get("is_length_truncated")) else float(sfn(t)) for t in k4_pool]
                r_k4, _ = compute_tpcs_support(k4_pool, ws4, variant="full_tpcs")
                k4_corr = int(bool(r_k4["majority_answer"] is not None and r_k4["majority_correct"]))
                k8_corr = int(bool(res_base.has_answer and res_base.correct))
                irrec = 0 if _has_valid_correct(a_k4 + b_k4) else 1
                extra_tok = sum(int(t["total_tokens"]) for t in (a_k4[2:4] + b_k4[2:4]))
                records.append(
                    {
                        "max_v4": max_v4,
                        "k4_corr": k4_corr,
                        "k8_corr": k8_corr,
                        "irrec": irrec,
                        "extra_tok": extra_tok,
                    }
                )

        n_esc = len(records)
        rows: list[dict[str, Any]] = []
        for lo, hi in bins:
            sub = [r for r in records if lo <= r["max_v4"] < hi]
            n_b = len(sub)
            lbl = f"[{lo:.1f},{min(1.0, hi):.1f}]" if hi > 1.0 else f"[{lo:.1f},{hi:.1f})"
            if n_b == 0:
                rows.append({"bin": lbl, "n_draws": 0})
                continue
            k4_acc = sum(r["k4_corr"] for r in sub) / n_b
            k8_acc = sum(r["k8_corr"] for r in sub) / n_b
            net_flip = k8_acc - k4_acc
            ex_tok = sum(r["extra_tok"] for r in sub) / n_b
            rows.append(
                {
                    "bin": lbl,
                    "n_draws": n_b,
                    "share_of_escalated": round(n_b / max(1, n_esc), 4),
                    "irrecoverable_rate": round(sum(r["irrec"] for r in sub) / n_b, 4),
                    "k4_acc": round(k4_acc, 4),
                    "k8_acc": round(k8_acc, 4),
                    "net_flip_rate": round(net_flip, 4),
                    "extra_tok_per_draw": round(ex_tok, 1),
                    "extra_tok_per_net_flip": round(ex_tok / net_flip, 1) if net_flip > 1e-6 else None,
                }
            )
        out[ds_name] = {"n_escalated_draws": n_esc, "bins": rows}
    return out


def _eval_specs_on_dataset(
    ds_name: str,
    ds: dict[str, Any],
    specs: list[dict[str, Any]],
    *,
    ver_ms_per_trace: float,
    ms_w: tuple[float, float],
    n_perms: int,
    seed: int,
    threshold_fn_factory: Callable[[dict[str, Any], str], dict[str, PactRoutingConfig]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[TrustworthyItem]]]:
    pids = ds["pids"]
    fam_a, fam_b = ds["fam_a"], ds["fam_b"]
    sfn_adapt = _score_fn_from_map(ds["wmaps"]["p_adapt"])
    has_gen_lat = all("latency_s" in t for p in pids for t in (fam_a[p][:4] + fam_b[p][:4]))

    n_sp = len(specs)
    acc_items: list[list[TrustworthyItem]] = [[] for _ in range(n_sp)]
    acc_ks: list[list[int]] = [[] for _ in range(n_sp)]
    acc_es: list[list[bool]] = [[] for _ in range(n_sp)]
    acc_states: list[list[str]] = [[] for _ in range(n_sp)]
    acc_ptok: list[list[int]] = [[] for _ in range(n_sp)]
    acc_otok: list[list[int]] = [[] for _ in range(n_sp)]
    acc_gser: list[list[float]] = [[] for _ in range(n_sp)]
    acc_gpar: list[list[float]] = [[] for _ in range(n_sp)]
    acc_vsc: list[list[int]] = [[] for _ in range(n_sp)]
    acc_vms: list[list[float]] = [[] for _ in range(n_sp)]

    rng = random.Random(seed)
    for _ in range(n_perms):
        for pid in pids:
            a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            gid = str(a_k4[0]["question_group_id"])
            interleaved = [x for pair in zip(a_k4, b_k4) for x in pair]
            dyn_cfgs = threshold_fn_factory(ds, pid) if threshold_fn_factory is not None else {}

            for idx, sp in enumerate(specs):
                sk = sp["kind"]
                if sk == "pact":
                    cfg = dyn_cfgs.get(sp["config"], sp["cfg"])
                    pr = route_prefix_causal(a_k4, b_k4, sfn_adapt, cfg)
                    used = _prefix_traces_for_pact_tier(a_k4, b_k4, pr.exit_tier)
                    has_a, corr, conf, k_u, tot_t, es_f, st_s = pr.has_answer, pr.correct, pr.confidence, pr.k_used, pr.total_tokens, (pr.exit_tier < 3), pr.exit_state
                    g_par = _gen_par_pact(used, a_k4, b_k4) if has_gen_lat else 0.0
                elif sk == "ablate_b":
                    pr = route_2x2_ablation(a_k4, b_k4, sfn_adapt, use_verifier_gate=False, use_verifier_vote=True, support_variant="full_tpcs")
                    used = _prefix_traces_for_pact_tier(a_k4, b_k4, pr.exit_tier)
                    has_a, corr, conf, k_u, tot_t, es_f, st_s = pr.has_answer, pr.correct, pr.confidence, pr.k_used, pr.total_tokens, (pr.exit_tier < 3), pr.exit_state
                    g_par = _gen_par_pact(used, a_k4, b_k4) if has_gen_lat else 0.0
                elif sk == "fixed_k4":
                    used = a_k4[:2] + b_k4[:2]
                    ws = [0.0 if t.get("skip_prm") else float(sfn_adapt(t)) for t in used]
                    rf, cf = compute_tpcs_support(used, ws, variant="full_tpcs")
                    has_a, corr, conf, k_u, tot_t, es_f, st_s = (rf["majority_answer"] is not None), bool(rf["majority_correct"]), float(cf), len(used), sum(int(t["total_tokens"]) for t in used), False, "fixed_k4"
                    g_par = max(float(t["latency_s"]) for t in used) if has_gen_lat else 0.0
                elif sk == "esc":
                    used = _run_esc_causal(interleaved, window=2)
                    rb, cb = compute_tpcs_support(used, None, variant="filter_unweighted_k")
                    has_a, corr, conf, k_u, tot_t, es_f, st_s = (rb["majority_answer"] is not None), bool(rb["majority_correct"]), float(cb), len(used), sum(int(t["total_tokens"]) for t in used), (len(used) < 8), "esc"
                    g_par = _gen_par_esc(used, 2) if has_gen_lat else 0.0
                elif sk == "ms_weighted":
                    mr = evaluate_modelswitch(a_k4, b_k4, consistency_threshold=0.75, k_first=2, k_second=4, order="a_then_b", aggregation="weighted_ms", external_weights=ms_w)
                    s1, s2 = mr["stage_sizes"]
                    used = a_k4[:s1] + (b_k4[:s2] if s2 > 0 else [])
                    has_a, corr, conf, k_u, tot_t, es_f, st_s = mr["has_answer"], mr["correct"], mr["confidence"], mr["k_used"], mr["total_tokens"], mr["early_stopped"], "ms"
                    g_par = _gen_par_modelswitch(a_k4, b_k4, "a_then_b", s1, s2) if has_gen_lat else 0.0
                else:
                    raise ValueError(f"Unknown spec kind {sk!r}")

                acc_items[idx].append(TrustworthyItem(pid, gid, sp["config"], has_a, corr, conf, tot_t))
                acc_ks[idx].append(k_u)
                acc_es[idx].append(es_f)
                acc_states[idx].append(st_s)
                if has_gen_lat:
                    acc_ptok[idx].append(sum(int(t.get("prompt_tokens", 0)) for t in used))
                    acc_otok[idx].append(sum(int(t.get("output_tokens", 0)) for t in used))
                    acc_gser[idx].append(sum(float(t["latency_s"]) for t in used))
                    acc_gpar[idx].append(g_par)
                if sp["passes"] == 0:
                    acc_vsc[idx].append(0)
                    acc_vms[idx].append(0.0)
                else:
                    sc_cnt = sum(1 for t in used if not t.get("skip_prm") and not t.get("is_length_truncated"))
                    acc_vsc[idx].append(sc_cnt)
                    acc_vms[idx].append(sc_cnt * ver_ms_per_trace)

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
                has_gen_latency=has_gen_lat,
            )
        )
        st_cnt = collections.Counter(acc_states[idx])
        tot_n = max(1, len(acc_states[idx]))
        s["exit_state_rates"] = {k: round(st_cnt.get(k, 0) / tot_n, 4) for k in ("accept_t1", "abstain_t1", "accept_t2", "abstain_t2", "full_t3")}
        s["family"] = sp["family"]
        s["config"] = sp["config"]
        rows.append(s)
        items_by_cfg[sp["config"]] = its
    return rows, items_by_cfg


def _module2_tristate_selection_and_eval(
    datasets: dict[str, dict[str, Any]],
    ver_ms_map: dict[str, float],
    ms_w: tuple[float, float],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Select Tri-State policies strictly on Hard-201, freeze, and evaluate across all 7 datasets."""
    candidates: dict[str, list[tuple[str, PactRoutingConfig]]] = {
        "PACT_3State_T2Abort": [
            (f"T2Abort_lo{lo:.2f}", PactRoutingConfig(tier2_abort_tau=lo))
            for lo in (0.20, 0.30, 0.40, 0.50)
        ],
        "PACT_3State_T1T2Abort": [
            (f"T1T2Abort_{lo1:.2f}_{lo2:.2f}", PactRoutingConfig(tier1_abort_tau=lo1, tier2_abort_tau=lo2))
            for lo1, lo2 in ((0.20, 0.30), (0.20, 0.40), (0.30, 0.40), (0.30, 0.50))
        ],
        "PACT_3State_SoftAcc": [
            (f"SoftAcc_lo{lo:.2f}_tpcs{hi2:.2f}", PactRoutingConfig(tier2_abort_tau=lo, tier2_accept_tpcs_tau=hi2))
            for lo, hi2 in ((0.30, 0.35), (0.30, 0.40), (0.40, 0.35), (0.40, 0.40), (0.40, 0.45))
        ],
    }

    dev_specs: list[dict[str, Any]] = [
        {"kind": "pact", "family": fam, "config": cname, "cfg": cfg, "passes": 1}
        for fam, pairs in candidates.items()
        for cname, cfg in pairs
    ]
    dev_rows, _ = _eval_specs_on_dataset(
        "Hard-201", datasets["Hard-201"], dev_specs, ver_ms_per_trace=ver_ms_map["Hard-201"], ms_w=ms_w, n_perms=n_perms, seed=seed
    )
    dev_by_cfg = {r["config"]: r for r in dev_rows}

    selected: dict[str, dict[str, Any]] = {}
    for fam, pairs in candidates.items():
        fam_rows = [dev_by_cfg[cname] for cname, _ in pairs]
        feasible = [r for r in fam_rows if r["risk_at_coverage"]["0.80"] <= 0.0605 and r["acc"] >= 0.850]
        if feasible:
            win = min(feasible, key=lambda r: (r["avg_tok"], r["risk_at_coverage"]["0.80"]))
        else:
            win = min(fam_rows, key=lambda r: (r["risk_at_coverage"]["0.80"], r["avg_tok"]))
        win_cfg = next(cfg for cname, cfg in pairs if cname == win["config"])
        selected[fam] = {
            "chosen_grid_config": win["config"],
            "fallback_used": not bool(feasible),
            "hard201_acc": win["acc"],
            "hard201_avg_tok": win["avg_tok"],
            "hard201_risk_at_80": win["risk_at_coverage"]["0.80"],
            "cfg": win_cfg,
        }

    eval_specs: list[dict[str, Any]] = [
        {"kind": "pact", "family": "PACT_1Pass", "config": "PACT_1Pass_t0.5", "cfg": PactRoutingConfig(), "passes": 1},
        {"kind": "pact", "family": "PACT_3State_T2Abort", "config": "PACT_3State_T2Abort", "cfg": selected["PACT_3State_T2Abort"]["cfg"], "passes": 1},
        {"kind": "pact", "family": "PACT_3State_T1T2Abort", "config": "PACT_3State_T1T2Abort", "cfg": selected["PACT_3State_T1T2Abort"]["cfg"], "passes": 1},
        {"kind": "pact", "family": "PACT_3State_SoftAcc", "config": "PACT_3State_SoftAcc", "cfg": selected["PACT_3State_SoftAcc"]["cfg"], "passes": 1},
        {"kind": "fixed_k4", "family": "Fixed_K4_p_adapt", "config": "Fixed_Hetero_K4_p_adapt", "passes": 1},
        {"kind": "ablate_b", "family": "B_NoGate_VerVote", "config": "B_NoGate_VerVote_p_adapt", "passes": 1},
        {"kind": "esc", "family": "ESC", "config": "ESC_W2_Hetero", "passes": 0},
        {"kind": "ms_weighted", "family": "ModelSwitch_Weighted", "config": "MS_Weighted_k2+4", "passes": 0},
    ]

    all_ds_order = ("Hard-201", "BlindDeepMath-100", "BeyondAIME-100", "frozen200", "DS_GLM_frozen200", "GPQA-Diamond", "Blind2026-90")
    ds_results: dict[str, Any] = {}
    for ds_name in all_ds_order:
        ds = datasets[ds_name]
        rows, items_by_cfg = _eval_specs_on_dataset(
            ds_name, ds, eval_specs, ver_ms_per_trace=ver_ms_map[ds_name], ms_w=ms_w, n_perms=n_perms, seed=seed
        )
        n_p = len(ds["pids"])
        paired: dict[str, Any] = {}
        for fam in ("PACT_3State_T2Abort", "PACT_3State_T1T2Abort", "PACT_3State_SoftAcc"):
            for base_cfg in ("PACT_1Pass_t0.5", "Fixed_Hetero_K4_p_adapt"):
                paired[f"{fam}_vs_{base_cfg}"] = paired_cluster_bootstrap_selective(
                    items_by_cfg[base_cfg], items_by_cfg[fam], n_problems=n_p, n_draws=n_perms, coverages=(0.80,), n_boot=n_boot, seed=seed
                )
        ds_results[ds_name] = {"n_problems": n_p, "strategies": rows, "paired_bootstrap": paired}

    sel_serializable = {
        k: {sk: sv for sk, sv in v.items() if sk != "cfg"}
        | {
            "tier1_tau": v["cfg"].tier1_tau,
            "tier1_abort_tau": v["cfg"].tier1_abort_tau,
            "tier2_tau": v["cfg"].tier2_tau,
            "tier2_abort_tau": v["cfg"].tier2_abort_tau,
            "tier2_accept_tpcs_tau": v["cfg"].tier2_accept_tpcs_tau,
        }
        for k, v in selected.items()
    }
    return {"hard201_grid_rows": dev_rows, "dev_selected_policies": sel_serializable, "selected_cfgs": {k: v["cfg"] for k, v in selected.items()}, "datasets": ds_results}


def _map_tau_logitz(tau: float, mu_s: float, sd_s: float, mu_t: float, sd_t: float) -> float:
    z = mu_t + (sd_t / max(1e-6, sd_s)) * (_logit(tau) - mu_s)
    return max(1e-4, min(1.0 - 1e-4, _sigmoid(z)))


def _map_tau_quantile(tau: float, src_arr: np.ndarray, tgt_arr: np.ndarray) -> float:
    if len(tgt_arr) == 0:
        return float(tau)
    q = float(np.mean(src_arr <= tau))
    return float(max(1e-4, min(1.0 - 1e-4, np.quantile(tgt_arr, q))))


def _adapt_cfg(cfg: PactRoutingConfig, map_fn: Callable[[float], float]) -> PactRoutingConfig:
    return PactRoutingConfig(
        mode=cfg.mode,
        tier1_tau=map_fn(cfg.tier1_tau),
        tier2_tau=map_fn(cfg.tier2_tau),
        tier2_min_votes=cfg.tier2_min_votes,
        support_variant=cfg.support_variant,
        tier1_abort_tau=map_fn(cfg.tier1_abort_tau) if cfg.tier1_abort_tau is not None else None,
        tier2_abort_tau=map_fn(cfg.tier2_abort_tau) if cfg.tier2_abort_tau is not None else None,
        tier2_accept_tpcs_tau=cfg.tier2_accept_tpcs_tau,
    )


def _eval_mece_against_baselines(
    ds: dict[str, Any],
    cfg: PactRoutingConfig | None,
    *,
    pid_cfg_map: dict[str, PactRoutingConfig] | None,
    n_perms: int,
    seed: int,
) -> dict[str, Any]:
    pids = ds["pids"]
    fam_a, fam_b = ds["fam_a"], ds["fam_b"]
    sfn = _score_fn_from_map(ds["wmaps"]["p_adapt"])
    recs_a: list[dict[str, Any]] = []
    recs_b: list[dict[str, Any]] = []
    rng = random.Random(seed)

    for _ in range(n_perms):
        for pid in pids:
            a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            full_ok = _has_valid_correct(a_k4 + b_k4)
            c_use = pid_cfg_map[pid] if pid_cfg_map is not None else (cfg or PactRoutingConfig())
            ra = route_2x2_ablation(a_k4, b_k4, sfn, use_verifier_gate=False, use_verifier_vote=False, support_variant="full_tpcs")
            rb = route_2x2_ablation(a_k4, b_k4, sfn, use_verifier_gate=False, use_verifier_vote=True, support_variant="full_tpcs")
            rd = route_prefix_causal(a_k4, b_k4, sfn, c_use)
            pa = _prefix_traces_for_pact_tier(a_k4, b_k4, ra.exit_tier)
            pb = _prefix_traces_for_pact_tier(a_k4, b_k4, rb.exit_tier)

            def _mk(u: Any, g: Any, pref: list[dict[str, Any]]) -> dict[str, Any]:
                return {
                    "ungated_early_stopped": u.exit_tier < 3,
                    "ungated_correct": u.has_answer and u.correct,
                    "ungated_exit_tier": u.exit_tier,
                    "ungated_k_used": u.k_used,
                    "ungated_tokens": u.total_tokens,
                    "gated_early_stopped": g.exit_tier < 3,
                    "gated_correct": g.has_answer and g.correct,
                    "gated_exit_tier": g.exit_tier,
                    "gated_k_used": g.k_used,
                    "gated_tokens": g.total_tokens,
                    "prefix_has_valid_correct": _has_valid_correct(pref),
                    "full_has_valid_correct": full_ok,
                }

            recs_a.append(_mk(ra, rd, pa))
            recs_b.append(_mk(rb, rd, pb))
    return {"over_A_Ungated_SC": analyze_early_stop_mechanism(recs_a), "over_B_NoGate_VerVote": analyze_early_stop_mechanism(recs_b)}


def _module3_ood_alignment(
    datasets: dict[str, dict[str, Any]],
    selected_cfgs: dict[str, PactRoutingConfig],
    ver_ms_map: dict[str, float],
    ms_w: tuple[float, float],
    *,
    n_perms: int,
    seed: int,
) -> dict[str, Any]:
    """Measure score shift across all 7 datasets & evaluate strictly unlabeled LogitZ & Quantile alignment."""
    all_ds_order = ("Hard-201", "BlindDeepMath-100", "BeyondAIME-100", "frozen200", "DS_GLM_frozen200", "GPQA-Diamond", "Blind2026-90")
    score_moments = {
        ds_name: _distribution_moments([sc for _, sc in _valid_trace_scores(datasets[ds_name])])
        for ds_name in all_ds_order
    }

    src_scores = np.asarray([sc for _, sc in _valid_trace_scores(datasets["Hard-201"])], dtype=np.float64)
    src_logits = np.asarray([_logit(float(sc)) for sc in src_scores], dtype=np.float64)
    mu_s, sd_s = float(np.mean(src_logits)), float(np.std(src_logits))

    eval_targets = ("GPQA-Diamond", "frozen200", "BlindDeepMath-100")
    pol_map = {
        "PACT_1Pass_t0.5": PactRoutingConfig(),
        "PACT_3State_T2Abort": selected_cfgs["PACT_3State_T2Abort"],
        "PACT_3State_T1T2Abort": selected_cfgs["PACT_3State_T1T2Abort"],
    }

    alignment_eval: dict[str, Any] = {}
    for ds_name in eval_targets:
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        smap = ds["wmaps"]["p_adapt"]

        # Precompute 2-fold out-of-fold unlabeled target pools (zero self-leakage, zero labels)
        fold_of_pid: dict[str, int] = {}
        fold_scores: dict[int, list[float]] = {0: [], 1: []}
        for pid in pids:
            gid = str(fam_a[pid][0]["question_group_id"])
            f = int(hashlib.sha256(gid.encode("utf-8")).hexdigest(), 16) % 2
            fold_of_pid[pid] = f
            for t in (fam_a[pid][:4] + fam_b[pid][:4]):
                if not t.get("skip_prm") and not t.get("is_length_truncated"):
                    fold_scores[f].append(float(smap.get(str(t["trace_key"]), 0.0)))

        fold_stats: dict[int, tuple[np.ndarray, float, float]] = {}
        for f in (0, 1):
            other = np.asarray(fold_scores[1 - f], dtype=np.float64)
            ol = np.asarray([_logit(float(x)) for x in other], dtype=np.float64)
            fold_stats[f] = (other, float(np.mean(ol)), float(np.std(ol)))

        # Online causal streaming thresholds over canonical sorted pid order (using only prior problems)
        stream_buf: list[float] = []
        stream_logitz_cfgs: dict[str, dict[str, PactRoutingConfig]] = {p: {} for p in pol_map}
        for pid in pids:
            if len(stream_buf) >= 40:
                sl = np.asarray([_logit(float(x)) for x in stream_buf], dtype=np.float64)
                mu_cur, sd_cur = float(np.mean(sl)), float(np.std(sl))
                for pname, pcfg in pol_map.items():
                    stream_logitz_cfgs[pname][pid] = _adapt_cfg(pcfg, lambda t, mc=mu_cur, sc_=sd_cur: _map_tau_logitz(t, mu_s, sd_s, mc, sc_))
            else:
                for pname, pcfg in pol_map.items():
                    stream_logitz_cfgs[pname][pid] = pcfg
            for t in (fam_a[pid][:4] + fam_b[pid][:4]):
                if not t.get("skip_prm") and not t.get("is_length_truncated"):
                    stream_buf.append(float(smap.get(str(t["trace_key"]), 0.0)))

        specs: list[dict[str, Any]] = []
        pid_cfg_lookup: dict[str, dict[str, PactRoutingConfig]] = {}
        for pname, pcfg in pol_map.items():
            specs.append({"kind": "pact", "family": pname, "config": f"{pname}_Raw", "cfg": pcfg, "passes": 1})
            specs.append({"kind": "pact", "family": f"{pname}_LogitZ", "config": f"{pname}_2FoldLogitZ", "cfg": pcfg, "passes": 1})
            specs.append({"kind": "pact", "family": f"{pname}_Quantile", "config": f"{pname}_2FoldQuantile", "cfg": pcfg, "passes": 1})
            specs.append({"kind": "pact", "family": f"{pname}_StreamLogitZ", "config": f"{pname}_StreamLogitZ", "cfg": pcfg, "passes": 1})

            pid_cfg_lookup[f"{pname}_2FoldLogitZ"] = {}
            pid_cfg_lookup[f"{pname}_2FoldQuantile"] = {}
            pid_cfg_lookup[f"{pname}_StreamLogitZ"] = stream_logitz_cfgs[pname]
            for pid in pids:
                other_arr, mu_t, sd_t = fold_stats[fold_of_pid[pid]]
                pid_cfg_lookup[f"{pname}_2FoldLogitZ"][pid] = _adapt_cfg(pcfg, lambda t, mt=mu_t, st=sd_t: _map_tau_logitz(t, mu_s, sd_s, mt, st))
                pid_cfg_lookup[f"{pname}_2FoldQuantile"][pid] = _adapt_cfg(pcfg, lambda t, oa=other_arr: _map_tau_quantile(t, src_scores, oa))

        def _factory(_ds: dict[str, Any], pid: str) -> dict[str, PactRoutingConfig]:
            return {cname: cmap[pid] for cname, cmap in pid_cfg_lookup.items()}

        rows, _ = _eval_specs_on_dataset(
            ds_name, ds, specs, ver_ms_per_trace=ver_ms_map[ds_name], ms_w=ms_w, n_perms=n_perms, seed=seed, threshold_fn_factory=_factory
        )

        # Record example mapped thresholds across folds and MECE on GPQA
        sample_mapped = {
            f"{pname}_fold0": {
                "LogitZ_tau1": round(_map_tau_logitz(pcfg.tier1_tau, mu_s, sd_s, fold_stats[0][1], fold_stats[0][2]), 4),
                "Quantile_tau1": round(_map_tau_quantile(pcfg.tier1_tau, src_scores, fold_stats[0][0]), 4),
                "LogitZ_t2abort": round(_map_tau_logitz(pcfg.tier2_abort_tau, mu_s, sd_s, fold_stats[0][1], fold_stats[0][2]), 4) if pcfg.tier2_abort_tau is not None else None,
            }
            for pname, pcfg in pol_map.items()
        }
        mece_details = {
            "PACT_1Pass_Raw": _eval_mece_against_baselines(ds, pol_map["PACT_1Pass_t0.5"], pid_cfg_map=None, n_perms=n_perms, seed=seed),
            "PACT_1Pass_2FoldLogitZ": _eval_mece_against_baselines(ds, None, pid_cfg_map=pid_cfg_lookup["PACT_1Pass_t0.5_2FoldLogitZ"], n_perms=n_perms, seed=seed),
            "PACT_1Pass_2FoldQuantile": _eval_mece_against_baselines(ds, None, pid_cfg_map=pid_cfg_lookup["PACT_1Pass_t0.5_2FoldQuantile"], n_perms=n_perms, seed=seed),
            "PACT_3State_T1T2Abort_2FoldLogitZ": _eval_mece_against_baselines(ds, None, pid_cfg_map=pid_cfg_lookup["PACT_3State_T1T2Abort_2FoldLogitZ"], n_perms=n_perms, seed=seed),
        }
        alignment_eval[ds_name] = {
            "mapped_thresholds_preview": sample_mapped,
            "strategies": rows,
            "mece": mece_details,
        }

    return {"score_moments": score_moments, "alignment_eval": alignment_eval}


def _render_md(rep: dict[str, Any]) -> str:
    m1 = rep["module1_voi_curve"]
    m2 = rep["module2_tristate"]
    m3 = rep["module3_ood_alignment"]
    lines = [
        "# PACT Phase 4 Offline Study: Tri-State Gating (Accept / Escalate / Abstain) & Unlabeled OOD Alignment",
        "",
        "- **Compute cost**: `0` API calls, `0` GPU hours (strictly offline cache + locked Hard-201 selection).",
        f"- **Eval setup**: `n_perms={rep['n_perms']}`, `n_boot={rep['n_boot']}`, `seed={rep['seed']}`.",
        "",
        "## Module 1: Empirical VoI & Irrecoverability Curve (Escalated Tier-2 Draws Binned by max_v4)",
        "",
    ]
    for ds_name, obj in m1.items():
        lines.extend([
            f"### {ds_name} (`n_escalated_draws={obj['n_escalated_draws']}`)",
            "",
            "| max_v4 Bin | Share | Irrec Rate | K4 Acc | K8 Acc | Net Flip | ExtraTok/Draw | ExtraTok/Flip |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for b in obj["bins"]:
            if b["n_draws"] == 0:
                lines.append(f"| `{b['bin']}` | 0.0% | — | — | — | — | — | — |")
            else:
                etf = f"{b['extra_tok_per_net_flip']:,.0f}" if b["extra_tok_per_net_flip"] is not None else "∞ (<=0)"
                lines.append(
                    f"| `{b['bin']}` | {b['share_of_escalated']*100:.1f}% | {b['irrecoverable_rate']*100:.1f}% | {b['k4_acc']*100:.2f}% | {b['k8_acc']*100:.2f}% | {b['net_flip_rate']*100:+.2f}pp | {b['extra_tok_per_draw']:,.0f} | {etf} |"
                )
        lines.append("")

    lines.extend([
        "## Module 2: Strictly Hard-201-Locked Tri-State Policies Across All 7 Datasets",
        "",
        "### Dev-Selected Policies (Selected Exclusively on `Hard-201`)",
        "",
    ])
    for fam, info in m2["dev_selected_policies"].items():
        lines.append(
            f"- **`{fam}`** -> `{info['chosen_grid_config']}` (`t1_tau={info['tier1_tau']}, t1_abort={info['tier1_abort_tau']}, t2_tau={info['tier2_tau']}, t2_abort={info['tier2_abort_tau']}, t2_soft_tpcs={info['tier2_accept_tpcs_tau']}`) | Hard-201 Acc `{info['hard201_acc']*100:.2f}%`, Tok `{info['hard201_avg_tok']:,.1f}`, Risk@80% `{info['hard201_risk_at_80']*100:.2f}%`"
        )

    for ds_name, obj in m2["datasets"].items():
        lines.extend([
            "",
            f"### {ds_name} (`n={obj['n_problems']}`)",
            "",
            "| Config | Acc ↑ | AvgTok ↓ | AURC ↓ | E-AURC ↓ | Risk@80% ↓ | FC-ESR | USD/1k | Exit States (Acc1 / Abst1 / Acc2 / Abst2 / Full3) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for r in obj["strategies"]:
            es = r["exit_state_rates"]
            es_str = f"{es['accept_t1']*100:.1f}% / {es['abstain_t1']*100:.1f}% / {es['accept_t2']*100:.1f}% / {es['abstain_t2']*100:.1f}% / {es['full_t3']*100:.1f}%"
            lines.append(
                f"| `{r['config']}` | {r['acc']*100:.2f}% | {r['avg_tok']:,.0f} | {r['aurc']:.5f} | {r['eaurc']:.5f} | {r['risk_at_coverage']['0.80']*100:.2f}% | {r['fc_esr']*100:.2f}% | ${r['e2e_cost_usd_per_1k']:.2f} | {es_str} |"
            )
        lines.extend(["", "**Paired Cluster Bootstrap (`n_boot=2000`)**", ""])
        for k, v in obj["paired_bootstrap"].items():
            lines.append(
                f"- `{k}`: ΔAcc `{v['acc']['diff_B_minus_A']:+.4f}` ({v['acc']['p_value_display']}), ΔTok `{v['tokens']['diff_B_minus_A']:+.1f}`, ΔAURC `{v['aurc']['diff_B_minus_A']:+.5f}` ({v['aurc']['p_value_display']}), ΔRisk@80% `{v['risk_at_80']['diff_B_minus_A']:+.5f}` ({v['risk_at_80']['p_value_display']})"
            )

    lines.extend([
        "",
        "## Module 3: OOD Score-Distribution Moments & Strictly Unlabeled Alignment",
        "",
        "| Dataset | n_valid | Mean | Std | p25 / p50 / p75 | frac >= 0.50 | Logit Mean (Std) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for ds_name, mm in m3["score_moments"].items():
        lines.append(
            f"| {ds_name} | {mm['n_valid_traces']} | {mm['mean']:.4f} | {mm['std']:.4f} | {mm['p25']:.3f} / {mm['p50']:.3f} / {mm['p75']:.3f} | {mm['frac_ge_050']*100:.1f}% | {mm['logit_mean']:+.3f} ({mm['logit_std']:.3f}) |"
        )

    for ds_name, obj in m3["alignment_eval"].items():
        lines.extend([
            "",
            f"### Zero-Label Alignment Evaluation — {ds_name}",
            "",
            "| Config | Acc ↑ | AvgTok ↓ | AURC ↓ | E-AURC ↓ | Risk@80% ↓ | FC-ESR | Exit (Acc1/Abst1/Acc2/Abst2/T3) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for r in obj["strategies"]:
            es = r["exit_state_rates"]
            es_str = f"{es['accept_t1']*100:.1f}% / {es['abstain_t1']*100:.1f}% / {es['accept_t2']*100:.1f}% / {es['abstain_t2']*100:.1f}% / {es['full_t3']*100:.1f}%"
            lines.append(
                f"| `{r['config']}` | {r['acc']*100:.2f}% | {r['avg_tok']:,.0f} | {r['aurc']:.5f} | {r['eaurc']:.5f} | {r['risk_at_coverage']['0.80']*100:.2f}% | {r['fc_esr']*100:.2f}% | {es_str} |"
            )
        lines.append("")
        for mk, mv in obj["mece"].items():
            ov = mv["over_A_Ungated_SC"]
            lines.append(
                f"- MECE `{mk}` vs `A_Ungated_SC`: FC-ESR `{ov['ungated_fc_esr']*100:.2f}% -> {ov['gated_fc_esr']*100:.2f}%`, rec_intercept `{ov['interception_and_recovery']['recoverable_interception_rate']*100:.1f}%`, rec_true_flip `{ov['interception_and_recovery']['recoverable_true_flip_rate']*100:.1f}%`, TC_false_int **`{ov['true_consensus_cost']['false_interception_rate']*100:.1f}%`**, TC_harm `{ov['true_consensus_cost']['harm_rate_over_tc']*100:.3f}%`, extra_tok `{ov['extra_token_conservation']['extra_tok_per_problem']:+.1f}`"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PACT Phase 4 Tri-State & Unlabeled OOD Alignment Study.")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    ms_w = (float(lock["modelswitch_external_weights_hard201"]["DS"]), float(lock["modelswitch_external_weights_hard201"]["Q38"]))

    datasets = _load_all_datasets()
    datasets["BlindDeepMath-100"] = _load_bundle_dataset(DM100_DIR / "blind_dm100_meta.jsonl", DM100_DIR / "scores", "dm100")
    datasets["Blind2026-90"] = _load_bundle_dataset(BLIND90_DIR / "blind2026_90_meta.jsonl", BLIND90_DIR / "scores", "blind2026_90")

    rf_art = _load_rf_artifacts()
    tc = _timing_constants(rf_art["bench"])
    dm_timing = json.loads((DM100_DIR / "scores" / "wp14_gpu_timing.json").read_text(encoding="utf-8"))["bundles"]
    ver_ms_map = {
        "Hard-201": float(tc["qwen_adapt_unmerged_hard201_ms"]),
        "BeyondAIME-100": float(tc["qwen_adapt_unmerged_hard201_ms"]),
        "frozen200": float(tc["qwen_adapt_unmerged_frozen200_ms"]),
        "DS_GLM_frozen200": float(tc["qwen_adapt_unmerged_frozen200_ms"]),
        "GPQA-Diamond": float(tc["qwen_adapt_unmerged_frozen200_ms"]),
        "BlindDeepMath-100": float(dm_timing["dm100"]["stage2b_p_adapt"]["mean_ms"]),
        "Blind2026-90": float(dm_timing["blind2026_90"]["stage2b_p_adapt"]["mean_ms"]),
    }

    m1 = _module1_voi_curve(datasets, n_perms=args.n_perms, seed=args.seed)
    m2 = _module2_tristate_selection_and_eval(datasets, ver_ms_map, ms_w, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    m3 = _module3_ood_alignment(datasets, m2["selected_cfgs"], ver_ms_map, ms_w, n_perms=args.n_perms, seed=args.seed)

    report = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "module1_voi_curve": m1,
        "module2_tristate": {k: v for k, v in m2.items() if k != "selected_cfgs"},
        "module3_ood_alignment": m3,
    }
    (OUT_DIR / "pact_phase4_tristate_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "PACT_PHASE4_TRISTATE_REPORT.md").write_text(_render_md(report), encoding="utf-8")
    print(f"[phase4-tristate] COMPLETE in {report['elapsed_s']}s -> {OUT_DIR / 'PACT_PHASE4_TRISTATE_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
