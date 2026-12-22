"""WP21 Stage 4.5 Offline Suite (0 API / 0 GPU): 2024-2026 Baselines, 5 Ablations, and 5 Formal Pillars.

Strictly read-only on historical evaluated archives; never reads reserve_80,
pilot300_reserve_1996, or track2-frozen200. Writes compact structured JSON/TSV
outputs under ``results/pact_wp21/stage4_5_offline/``.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import datetime as dt
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.run_wp19_p1_advantage_laws import _load_all_pools
from scripts.run_wp19_p2_live_confirm import _slot_wall_latency
from scripts.run_wp20_offline_suite import WP19_P2_OUT_DIR, _load_main100_hard_data
from scripts.run_wp21_stage1_lattice import (
    _get_static_base,
    _grade_submission,
    _paired_gid_bootstrap_ci,
    _zero_lat,
)
from scripts.wp17_common import load_jsonl
from sharppar.parallel import (
    DecisionConfig,
    PolicySpec,
    audit_compiler_non_monotonicity_boundaries,
    build_cisc_non_monotonicity_witness,
    build_prefix_state,
    calibrate_alpha_risk_table,
    compute_asc_dirichlet_max_safe_batch,
    compute_cisc_conservative_safe_batch,
    compute_cisc_exact_safe_batch,
    compute_heterogeneous_order_stat_bounds,
    compute_level1b_minimax_leader_only_batch,
    compute_max_safe_batch_from_state,
    compute_pona_analytical_bounds,
    compute_protocol_safe_static_schedule,
    compute_reas_cluster_mean_safe_batch,
    compute_reas_max_safe_batch,
    compute_votelock_max_safe_batch,
    evaluate_alpha_risk_spectrum,
    evaluate_cisc_prefix,
    evaluate_deepconf_offline_and_bstar,
    evaluate_reas_cluster_mean_prefix,
    simulate_asc_dirichlet_path,
    simulate_cisc_path,
    simulate_dsc_difficulty_budget,
    simulate_information_lattice_path,
    simulate_rasc_path,
    simulate_speculative_fixed_batch,
    verify_analytical_phase_transition_on_states,
    verify_asc_dirichlet_h_le_6_oracle,
    verify_pathwise_round_dominance,
    verify_pona_lower_bound_vs_dp,
)

OUT_DIR = REPO_ROOT / "results" / "pact_wp21" / "stage4_5_offline"
SPARSE_32: tuple[int, ...] = (2, 4, 6, 12, 18, 24, 32)
SPARSE_8: tuple[int, ...] = (2, 4, 6, 8)
SEED = 20261217


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_tsv_atomic(path: Path, rows: Sequence[Mapping[str, Any]], cols: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})
    os.replace(tmp, path)


def _load_gate_b_latencies() -> tuple[list[float], list[float]]:
    gb_path = REPO_ROOT / "results" / "pact_wp20" / "frontier_live" / "gate_b_60_traces.jsonl"
    trs = load_jsonl(gb_path)
    fast: list[float] = []
    slow: list[float] = []
    for tr in trs:
        lat = float(tr.get("latency_s") or tr.get("telemetry", {}).get("service_s") or 0.0)
        if lat <= 0.0:
            continue
        side = str(tr.get("side") or "").lower()
        if "deepseek" in side:
            fast.append(lat)
        elif "glm" in side:
            slow.append(lat)
    if not fast or not slow:
        raise RuntimeError(f"Expected non-empty Gate B latencies, got fast={len(fast)}, slow={len(slow)}")
    return fast, slow


def _run_baselines_section(
    pools_meta: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dominance_audits: list[dict[str, Any]] = []

    for pinfo in pools_meta:
        pname = str(pinfo["name"])
        paths = pinfo["paths"]
        scores = pinfo["scores"]
        gids = pinfo["gids"]
        refs = pinfo["refs"]
        h = int(pinfo["horizon"])
        b_cap = int(pinfo["b_cap"])
        cm = str(pinfo["cluster_mode"])
        lfn = pinfo["lat_fn"]
        is_binary = bool(pinfo["is_binary"])
        n = len(paths)
        d_cps = SPARSE_32 if h == 32 else SPARSE_8

        # 1. ASC_Dirichlet (ICLR 2024) on binary / verifier pools
        if is_binary:
            for p_thr in (0.90, 0.95):
                asc_runs: list[dict[str, Any]] = []
                acc_f: list[bool] = []
                corr_f: list[bool] = []
                for i in range(n):
                    res = simulate_asc_dirichlet_path(
                        paths[i], h, conf_thresh=p_thr, checkable_depths=d_cps, max_batch_size=b_cap, cluster_mode=cm, latency_fn=lfn
                    )
                    asc_runs.append(res)
                    ser = res["serial"]
                    accepted = ser["leader"] is not None and ser["decision_key"].startswith("accept:")
                    acc_f.append(accepted)
                    ref_i = refs[i] if refs is not None else None
                    corr_f.append(_grade_submission(paths[i], ser["k_used"], accepted, ser["leader"], ref=ref_i, cluster_mode=cm))
                dom = verify_pathwise_round_dominance(asc_runs)
                if not dom["pathwise_dominant_all"]:
                    raise AssertionError(f"ASC_Dirichlet dominance violation on {pname} p={p_thr}: {dom}")
                dominance_audits.append({"pool": pname, "algo": f"ASC_p{p_thr}", **dom})
                r_ser = np.asarray([float(r["serial"]["n_rounds"]) for r in asc_runs])
                r_stat = np.asarray([float(r["protocol_safe_static"]["n_rounds"]) for r in asc_runs])
                r_l1b = np.asarray([float(r["level1b_leader_only"]["n_rounds"]) for r in asc_runs])
                r_b = np.asarray([float(r["bstar"]["n_rounds"]) for r in asc_runs])
                w_stat = np.asarray([float(r["protocol_safe_static"]["batch_wait_s"]) for r in asc_runs])
                w_b = np.asarray([float(r["bstar"]["batch_wait_s"]) for r in asc_runs])
                n_acc = sum(1 for a in acc_f if a)
                n_corr = sum(1 for a, c in zip(acc_f, corr_f, strict=True) if a and c)
                ci_r = _paired_gid_bootstrap_ci(gids, r_stat - r_b, n_boot=2000)
                rows.append(
                    {
                        "pool": pname,
                        "horizon": h,
                        "B": b_cap,
                        "algorithm": "ASC_Dirichlet",
                        "variant": f"p={p_thr}",
                        "cov_pct": round(100.0 * n_acc / n, 2),
                        "c100_pct": round(100.0 * n_corr / n, 2),
                        "selective_risk_pct": round(100.0 * (n_acc - n_corr) / n_acc, 2) if n_acc > 0 else None,
                        "mean_calls": round(float(np.mean([r["bstar"]["calls_dispatched"] for r in asc_runs])), 3),
                        "rounds_serial": round(float(np.mean(r_ser)), 3),
                        "rounds_static": round(float(np.mean(r_stat)), 3),
                        "rounds_alt": round(float(np.mean(r_l1b)), 3),
                        "rounds_bstar": round(float(np.mean(r_b)), 3),
                        "delta_r_static_minus_bstar": round(float(np.mean(r_stat - r_b)), 3),
                        "ci95_dr_lo": ci_r[0],
                        "ci95_dr_hi": ci_r[1],
                        "wait_static_s": round(float(np.mean(w_stat)), 2),
                        "wait_bstar_s": round(float(np.mean(w_b)), 2),
                        "overshoot_violations": int(dom["bstar_overshoot_count"]),
                        "decision_mismatches": int(dom["bstar_mismatch_count"]),
                    }
                )

            # 1b. Native published ASC Beta(1,1) with per-sample dense checkpoints D=1..H
            dense_cps = tuple(range(1, h + 1))
            asc_nat_runs: list[dict[str, Any]] = []
            nat_acc_f: list[bool] = []
            nat_corr_f: list[bool] = []
            for i in range(n):
                res = simulate_asc_dirichlet_path(
                    paths[i],
                    h,
                    conf_thresh=0.95,
                    alpha=1.0,
                    checkable_depths=dense_cps,
                    max_batch_size=b_cap,
                    cluster_mode=cm,
                    latency_fn=lfn,
                )
                asc_nat_runs.append(res)
                ser = res["serial"]
                accepted = ser["leader"] is not None and ser["decision_key"].startswith("accept:")
                nat_acc_f.append(accepted)
                ref_i = refs[i] if refs is not None else None
                nat_corr_f.append(_grade_submission(paths[i], ser["k_used"], accepted, ser["leader"], ref=ref_i, cluster_mode=cm))
            dom_nat = verify_pathwise_round_dominance(asc_nat_runs)
            if not dom_nat["pathwise_dominant_all"]:
                raise AssertionError(f"ASC_Dirichlet_Native_Beta1 dominance violation on {pname}: {dom_nat}")
            dominance_audits.append({"pool": pname, "algo": "ASC_Native_Beta1_p0.95", **dom_nat})
            r_ser_n = np.asarray([float(r["serial"]["n_rounds"]) for r in asc_nat_runs])
            r_stat_n = np.asarray([float(r["protocol_safe_static"]["n_rounds"]) for r in asc_nat_runs])
            r_l1b_n = np.asarray([float(r["level1b_leader_only"]["n_rounds"]) for r in asc_nat_runs])
            r_b_n = np.asarray([float(r["bstar"]["n_rounds"]) for r in asc_nat_runs])
            w_stat_n = np.asarray([float(r["protocol_safe_static"]["batch_wait_s"]) for r in asc_nat_runs])
            w_l1b_n = np.asarray([float(r["level1b_leader_only"]["batch_wait_s"]) for r in asc_nat_runs])
            w_b_n = np.asarray([float(r["bstar"]["batch_wait_s"]) for r in asc_nat_runs])
            n_acc_n = sum(1 for a in nat_acc_f if a)
            n_corr_n = sum(1 for a, c in zip(nat_acc_f, nat_corr_f, strict=True) if a and c)
            ci_rn = _paired_gid_bootstrap_ci(gids, r_stat_n - r_b_n, n_boot=2000)
            ci_ln = _paired_gid_bootstrap_ci(gids, r_l1b_n - r_b_n, n_boot=2000)
            rows.append(
                {
                    "pool": pname,
                    "horizon": h,
                    "B": b_cap,
                    "algorithm": "ASC_Dirichlet_Native_Beta1",
                    "variant": "p=0.95,alpha=1.0,D=1..H",
                    "cov_pct": round(100.0 * n_acc_n / n, 2),
                    "c100_pct": round(100.0 * n_corr_n / n, 2),
                    "selective_risk_pct": round(100.0 * (n_acc_n - n_corr_n) / n_acc_n, 2) if n_acc_n > 0 else None,
                    "mean_calls": round(float(np.mean([r["bstar"]["calls_dispatched"] for r in asc_nat_runs])), 3),
                    "rounds_serial": round(float(np.mean(r_ser_n)), 3),
                    "rounds_static": round(float(np.mean(r_stat_n)), 3),
                    "rounds_alt": round(float(np.mean(r_l1b_n)), 3),
                    "rounds_bstar": round(float(np.mean(r_b_n)), 3),
                    "delta_r_static_minus_bstar": round(float(np.mean(r_stat_n - r_b_n)), 3),
                    "ci95_dr_lo": ci_rn[0],
                    "ci95_dr_hi": ci_rn[1],
                    "wait_static_s": round(float(np.mean(w_stat_n)), 2),
                    "wait_bstar_s": round(float(np.mean(w_b_n)), 2),
                    "overshoot_violations": int(dom_nat["bstar_overshoot_count"]),
                    "decision_mismatches": int(dom_nat["bstar_mismatch_count"]),
                    "delta_r_leader_minus_bstar": round(float(np.mean(r_l1b_n - r_b_n)), 3),
                    "ci95_dr_l1b_lo": ci_ln[0],
                    "ci95_dr_l1b_hi": ci_ln[1],
                    "wait_leader_s": round(float(np.mean(w_l1b_n)), 2),
                }
            )

        # 2. CISC_Normalized, RASC_EarlyStop, DSC, DeepConf on PRM / Verif / continuous pools
        if not is_binary or pname in ("Pilot300", "GPQA_Verif", "MMLU_Pro_Verif"):
            for norm_m in ("raw_softmax", "minmax_softmax"):
                cisc_runs = [
                    simulate_cisc_path(
                        paths[i],
                        scores[i],
                        h,
                        tau_cisc=0.75,
                        temp=0.2,
                        norm_mode=norm_m,
                        checkable_depths=d_cps,
                        max_batch_size=b_cap,
                        cluster_mode=cm,
                        latency_fn=lfn,
                    )
                    for i in range(n)
                ]
                over_c = sum(int(r["conservative"]["extra_calls"] > 0) + int(r["exact"]["extra_calls"] > 0) for r in cisc_runs)
                mis_c = sum(
                    int(r["conservative"]["decision_key"] != r["serial"]["decision_key"])
                    + int(r["exact"]["decision_key"] != r["serial"]["decision_key"])
                    for r in cisc_runs
                )
                if over_c != 0 or mis_c != 0:
                    raise AssertionError(f"CISC {norm_m} safety violation on {pname}: over={over_c}, mis={mis_c}")
                c_acc = []
                c_corr = []
                for i, r in enumerate(cisc_runs):
                    ser = r["serial"]
                    acc_b = ser["leader"] is not None and ser["decision_key"].startswith("accept:")
                    c_acc.append(acc_b)
                    ref_i = refs[i] if refs is not None else None
                    c_corr.append(_grade_submission(paths[i], ser["k_used"], acc_b, ser["leader"], ref=ref_i, cluster_mode=cm))
                n_acc = sum(1 for a in c_acc if a)
                n_corr = sum(1 for a, c in zip(c_acc, c_corr, strict=True) if a and c)
                r_ser = np.asarray([float(r["serial"]["n_rounds"]) for r in cisc_runs])
                r_stat = np.asarray([float(r["protocol_safe_static"]["n_rounds"]) for r in cisc_runs])
                r_cons = np.asarray([float(r["conservative"]["n_rounds"]) for r in cisc_runs])
                r_ex = np.asarray([float(r["exact"]["n_rounds"]) for r in cisc_runs])
                w_stat = np.asarray([float(r["protocol_safe_static"]["batch_wait_s"]) for r in cisc_runs])
                w_ex = np.asarray([float(r["exact"]["batch_wait_s"]) for r in cisc_runs])
                ci_r = _paired_gid_bootstrap_ci(gids, r_stat - r_ex, n_boot=2000)
                rows.append(
                    {
                        "pool": pname,
                        "horizon": h,
                        "B": b_cap,
                        "algorithm": "CISC_Normalized",
                        "variant": norm_m,
                        "cov_pct": round(100.0 * n_acc / n, 2),
                        "c100_pct": round(100.0 * n_corr / n, 2),
                        "selective_risk_pct": round(100.0 * (n_acc - n_corr) / n_acc, 2) if n_acc > 0 else None,
                        "mean_calls": round(float(np.mean([r["exact"]["calls_dispatched"] for r in cisc_runs])), 3),
                        "rounds_serial": round(float(np.mean(r_ser)), 3),
                        "rounds_static": round(float(np.mean(r_stat)), 3),
                        "rounds_alt": round(float(np.mean(r_cons)), 3),
                        "rounds_bstar": round(float(np.mean(r_ex)), 3),
                        "delta_r_static_minus_bstar": round(float(np.mean(r_stat - r_ex)), 3),
                        "ci95_dr_lo": ci_r[0],
                        "ci95_dr_hi": ci_r[1],
                        "wait_static_s": round(float(np.mean(w_stat)), 2),
                        "wait_bstar_s": round(float(np.mean(w_ex)), 2),
                        "overshoot_violations": over_c,
                        "decision_mismatches": mis_c,
                    }
                )

            # RASC_EarlyStop
            rasc_runs = [
                simulate_rasc_path(
                    paths[i],
                    scores[i],
                    h,
                    checkable_depths=d_cps,
                    max_batch_size=b_cap,
                    cluster_mode=cm,
                    latency_fn=lfn,
                )
                for i in range(n)
            ]
            over_r = sum(int(r["bstar"]["extra_calls"] > 0) for r in rasc_runs)
            mis_r = sum(int(r["bstar"]["decision_key"] != r["serial"]["decision_key"]) for r in rasc_runs)
            if over_r != 0 or mis_r != 0:
                raise AssertionError(f"RASC safety violation on {pname}: over={over_r}, mis={mis_r}")
            r_acc = []
            r_corr = []
            for i, r in enumerate(rasc_runs):
                ser = r["serial"]
                acc_b = ser["leader"] is not None and ser["decision_key"].startswith("accept:")
                r_acc.append(acc_b)
                ref_i = refs[i] if refs is not None else None
                r_corr.append(_grade_submission(paths[i], ser["k_used"], acc_b, ser["leader"], ref=ref_i, cluster_mode=cm))
            n_acc = sum(1 for a in r_acc if a)
            n_corr = sum(1 for a, c in zip(r_acc, r_corr, strict=True) if a and c)
            r_ser = np.asarray([float(r["serial"]["n_rounds"]) for r in rasc_runs])
            r_stat = np.asarray([float(r["protocol_safe_static"]["n_rounds"]) for r in rasc_runs])
            r_b = np.asarray([float(r["bstar"]["n_rounds"]) for r in rasc_runs])
            w_stat = np.asarray([float(r["protocol_safe_static"]["batch_wait_s"]) for r in rasc_runs])
            w_b = np.asarray([float(r["bstar"]["batch_wait_s"]) for r in rasc_runs])
            ci_r = _paired_gid_bootstrap_ci(gids, r_stat - r_b, n_boot=2000)
            rows.append(
                {
                    "pool": pname,
                    "horizon": h,
                    "B": b_cap,
                    "algorithm": "RASC_EarlyStop",
                    "variant": "agree>=0.5,qual>=0.45",
                    "cov_pct": round(100.0 * n_acc / n, 2),
                    "c100_pct": round(100.0 * n_corr / n, 2),
                    "selective_risk_pct": round(100.0 * (n_acc - n_corr) / n_acc, 2) if n_acc > 0 else None,
                    "mean_calls": round(float(np.mean([r["bstar"]["calls_dispatched"] for r in rasc_runs])), 3),
                    "rounds_serial": round(float(np.mean(r_ser)), 3),
                    "rounds_static": round(float(np.mean(r_stat)), 3),
                    "rounds_alt": None,
                    "rounds_bstar": round(float(np.mean(r_b)), 3),
                    "delta_r_static_minus_bstar": round(float(np.mean(r_stat - r_b)), 3),
                    "ci95_dr_lo": ci_r[0],
                    "ci95_dr_hi": ci_r[1],
                    "wait_static_s": round(float(np.mean(w_stat)), 2),
                    "wait_bstar_s": round(float(np.mean(w_b)), 2),
                    "overshoot_violations": over_r,
                    "decision_mismatches": mis_r,
                }
            )

            # DeepConf-Offline + Online + b*
            dc_res = evaluate_deepconf_offline_and_bstar(
                paths,
                scores,
                horizon=h,
                keep_ratio=0.50,
                tau=0.45 if h == 32 else 0.35,
                checkable_depths=d_cps,
                max_batch_size=b_cap,
                warmup_n=16 if h == 32 else 4,
                eta_keep=0.90,
                refs=refs,
                cluster_mode=cm,
                latency_fn=lfn,
            )
            onl = dc_res["online_plus_bstar"]
            off = dc_res["offline"]
            rows.append(
                {
                    "pool": pname,
                    "horizon": h,
                    "B": b_cap,
                    "algorithm": "DeepConf_Offline",
                    "variant": "keep_top50",
                    "cov_pct": off["coverage_pct"],
                    "c100_pct": off["accuracy_pct"],
                    "selective_risk_pct": off["selective_risk_pct"],
                    "mean_calls": float(h),
                    "rounds_serial": float(h),
                    "rounds_static": round(float(h) / b_cap, 3),
                    "rounds_alt": None,
                    "rounds_bstar": round(float(h) / b_cap, 3),
                    "delta_r_static_minus_bstar": 0.0,
                    "ci95_dr_lo": 0.0,
                    "ci95_dr_hi": 0.0,
                    "wait_static_s": None,
                    "wait_bstar_s": None,
                    "overshoot_violations": 0,
                    "decision_mismatches": 0,
                }
            )
            rows.append(
                {
                    "pool": pname,
                    "horizon": h,
                    "B": b_cap,
                    "algorithm": "DeepConf_Online_Plus_bstar",
                    "variant": f"prune={onl['prune_rate_pct']}%",
                    "cov_pct": onl["coverage_pct"],
                    "c100_pct": onl["accuracy_pct"],
                    "selective_risk_pct": onl["selective_risk_pct"],
                    "mean_calls": onl["mean_calls"],
                    "rounds_serial": onl["mean_calls"],
                    "rounds_static": None,
                    "rounds_alt": None,
                    "rounds_bstar": onl["mean_rounds"],
                    "delta_r_static_minus_bstar": None,
                    "ci95_dr_lo": None,
                    "ci95_dr_hi": None,
                    "wait_static_s": None,
                    "wait_bstar_s": onl["mean_wait_s"],
                    "overshoot_violations": int(onl["extra_calls_total"]),
                    "decision_mismatches": int(onl["decision_mismatches"]),
                }
            )

        # 3. DSC Difficulty Budget & Speculative Fixed-Batch Abort (all pools)
        diff_proxy = [float(paths[i][0].get("total_tokens", 1000)) for i in range(n)]
        dsc_res = simulate_dsc_difficulty_budget(
            paths,
            scores,
            difficulty_scores=diff_proxy,
            easy_k=4 if h == 32 else 2,
            hard_k=16 if h == 32 else 8,
            max_batch_size=b_cap,
            refs=refs,
            cluster_mode=cm,
            latency_fn=lfn,
        )
        rows.append(
            {
                "pool": pname,
                "horizon": h,
                "B": b_cap,
                "algorithm": "DSC_DifficultyBudget",
                "variant": f"{dsc_res['easy_k']}/{dsc_res['hard_k']}",
                "cov_pct": dsc_res["coverage_pct"],
                "c100_pct": dsc_res["accuracy_pct"],
                "selective_risk_pct": round(100.0 - float(dsc_res["accuracy_pct"]), 2),
                "mean_calls": dsc_res["mean_calls"],
                "rounds_serial": dsc_res["mean_calls"],
                "rounds_static": dsc_res["mean_rounds"],
                "rounds_alt": None,
                "rounds_bstar": dsc_res["mean_rounds"],
                "delta_r_static_minus_bstar": 0.0,
                "ci95_dr_lo": 0.0,
                "ci95_dr_hi": 0.0,
                "wait_static_s": dsc_res["mean_wait_s"],
                "wait_bstar_s": dsc_res["mean_wait_s"],
                "overshoot_violations": 0,
                "decision_mismatches": 0,
            }
        )

        # Speculative Fixed-Batch Abort paired against PACT S(tau) serial exit_k
        pol_s = PolicySpec("S", d_cps, h, het_tier1_agree=True, shrink_m=1.0)
        cfg_s = DecisionConfig(tau=0.45 if h == 32 else 0.35)
        st_b_s = _get_static_base(h, pol_s, cfg_s, d_cps)
        spec_extra = []
        spec_over = []
        spec_rds = []
        spec_waits = []
        pact_rds = []
        pact_waits = []
        for i in range(n):
            p_res = simulate_information_lattice_path(
                paths[i],
                scores[i],
                pol_s,
                cfg_s,
                checkable_depths=d_cps,
                max_batch_size=b_cap,
                cluster_mode=cm,
                trace_latency_fn=lfn,
                static_base_info=st_b_s,
            )
            b3_out = p_res["outcomes"]["level3_bstar"]
            k_ser = int(p_res["serial"]["k_used"])
            lats = [float(lfn(t)) for t in paths[i][:h]]
            sp = simulate_speculative_fixed_batch(k_ser, h, b_cap, lats)
            spec_extra.append(int(sp["extra_calls"]))
            spec_over.append(int(sp["overshoot_violated"]))
            spec_rds.append(float(sp["n_rounds"]))
            spec_waits.append(float(sp["batch_wait_s"]))
            pact_rds.append(float(b3_out["n_rounds"]))
            pact_waits.append(float(b3_out["batch_wait_s"]))
        rows.append(
            {
                "pool": pname,
                "horizon": h,
                "B": b_cap,
                "algorithm": "Speculative_FixedBatch_Abort",
                "variant": f"vs_S(tau={cfg_s.tau})_over={round(100*float(np.mean(spec_over)),1)}%",
                "cov_pct": None,
                "c100_pct": None,
                "selective_risk_pct": None,
                "mean_calls": round(float(np.mean([float(np.mean(spec_extra))])), 3),
                "rounds_serial": None,
                "rounds_static": round(float(np.mean(spec_rds)), 3),
                "rounds_alt": round(float(np.mean(pact_rds)), 3),
                "rounds_bstar": round(float(np.mean(spec_rds)), 3),
                "delta_r_static_minus_bstar": None,
                "ci95_dr_lo": None,
                "ci95_dr_hi": None,
                "wait_static_s": round(float(np.mean(spec_waits)), 2),
                "wait_bstar_s": round(float(np.mean(pact_waits)), 2),
                "overshoot_violations": int(sum(spec_extra)),
                "decision_mismatches": 0,
            }
        )

    return rows, {"asc_dominance_audits": dominance_audits}


def _run_ablations_section(
    pools_h32: list[dict[str, Any]],
    fast_lats: Sequence[float],
    slow_lats: Sequence[float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    h = 32
    b_cap = 8
    cfg = DecisionConfig(tau=0.45)

    # Ablation 1: Hyperparameter sensitivity (het_tier1_agree x shrink_m)
    for pinfo in pools_h32:
        pname = str(pinfo["name"])
        paths, scores, cm, lfn = pinfo["paths"], pinfo["scores"], str(pinfo["cluster_mode"]), pinfo["lat_fn"]
        n = len(paths)
        for het in (True, False):
            for m_val in (0.0, 0.5, 1.0, 2.0):
                pol = PolicySpec("S", SPARSE_32, h, het_tier1_agree=het, shrink_m=m_val)
                st_b_m = compute_protocol_safe_static_schedule(
                    h, pol, cfg, checkable_depths=SPARSE_32, max_batch_size=h, slot2_distinct_family=het
                )
                l0_r, l1b_r, b_r, l0_w, b_w = [], [], [], [], []
                sep_cnt = 0
                over_cnt = 0
                for i in range(n):
                    res = simulate_information_lattice_path(
                        paths[i],
                        scores[i],
                        pol,
                        cfg,
                        checkable_depths=SPARSE_32,
                        max_batch_size=b_cap,
                        cluster_mode=cm,
                        trace_latency_fn=lfn,
                        static_base_info=st_b_m,
                    )
                    outs = res["outcomes"]
                    o0 = outs["level0_static"]
                    o1b = outs["level1b_leader_only"]
                    o3 = outs["level3_bstar"]
                    l0_r.append(float(o0["n_rounds"]))
                    l1b_r.append(float(o1b["n_rounds"]))
                    b_r.append(float(o3["n_rounds"]))
                    l0_w.append(float(o0["batch_wait_s"]))
                    b_w.append(float(o3["batch_wait_s"]))
                    if int(o3["n_rounds"]) < int(o1b["n_rounds"]):
                        sep_cnt += 1
                    over_cnt += int(o0["extra_calls"]) + int(o1b["extra_calls"]) + int(o3["extra_calls"])
                if over_cnt != 0:
                    raise AssertionError(f"Ablation 1 overshoot on {pname}: {over_cnt}")
                rows.append(
                    {
                        "ablation": "1_hyperparam_sensitivity",
                        "pool": pname,
                        "config": f"het={het},m={m_val}",
                        "rounds_l0": round(float(np.mean(l0_r)), 4),
                        "rounds_l1b": round(float(np.mean(l1b_r)), 4),
                        "rounds_bstar": round(float(np.mean(b_r)), 4),
                        "delta_r_l0_bstar": round(float(np.mean(l0_r) - np.mean(b_r)), 4),
                        "delta_r_l1b_bstar": round(float(np.mean(l1b_r) - np.mean(b_r)), 4),
                        "wait_l0_s": round(float(np.mean(l0_w)), 2),
                        "wait_bstar_s": round(float(np.mean(b_w)), 2),
                        "aux_metric": round(100.0 * sep_cnt / n, 2),
                        "overshoot_violations": over_cnt,
                    }
                )

    # Ablation 2: Checkpoint topology density phase transition
    topo_defs: list[tuple[str, tuple[int, ...]]] = [
        ("Dense_1..32", tuple(range(1, 33))),
        ("Even_2..32", tuple(range(2, 33, 2))),
        ("Sparse_flagship", SPARSE_32),
        ("Exponential_4_8_16_32", (4, 8, 16, 32)),
    ]
    for pinfo in pools_h32:
        pname = str(pinfo["name"])
        paths, scores, cm, lfn = pinfo["paths"], pinfo["scores"], str(pinfo["cluster_mode"]), pinfo["lat_fn"]
        n = len(paths)
        for tname, d_cps in topo_defs:
            pol = PolicySpec("S", d_cps, h, het_tier1_agree=True, shrink_m=1.0)
            st_b = _get_static_base(h, pol, cfg, d_cps)
            l0_r, b_r, l0_w, b_w, over_cnt = [], [], [], [], 0
            for i in range(n):
                res = simulate_information_lattice_path(
                    paths[i],
                    scores[i],
                    pol,
                    cfg,
                    checkable_depths=d_cps,
                    max_batch_size=b_cap,
                    cluster_mode=cm,
                    trace_latency_fn=lfn,
                    static_base_info=st_b,
                )
                outs = res["outcomes"]
                o0 = outs["level0_static"]
                o3 = outs["level3_bstar"]
                l0_r.append(float(o0["n_rounds"]))
                b_r.append(float(o3["n_rounds"]))
                l0_w.append(float(o0["batch_wait_s"]))
                b_w.append(float(o3["batch_wait_s"]))
                over_cnt += int(o0["extra_calls"]) + int(o3["extra_calls"])
            speedup = float(np.mean(l0_w)) / max(1e-9, float(np.mean(b_w)))
            rows.append(
                {
                    "ablation": "2_checkpoint_topology",
                    "pool": pname,
                    "config": tname,
                    "rounds_l0": round(float(np.mean(l0_r)), 4),
                    "rounds_l1b": None,
                    "rounds_bstar": round(float(np.mean(b_r)), 4),
                    "delta_r_l0_bstar": round(float(np.mean(l0_r) - np.mean(b_r)), 4),
                    "delta_r_l1b_bstar": None,
                    "wait_l0_s": round(float(np.mean(l0_w)), 2),
                    "wait_bstar_s": round(float(np.mean(b_w)), 2),
                    "aux_metric": round(speedup, 4),
                    "overshoot_violations": over_cnt,
                }
            )

    # Ablation 3: Latency skew (1:1 homo vs 1:3 real het) x API slot failure rate p_fail in {0, 5%, 10%, 20%}
    rng = np.random.default_rng(SEED)
    pooled_lats = list(fast_lats) + list(slow_lats)
    pol_s = PolicySpec("S", SPARSE_32, h, het_tier1_agree=True, shrink_m=1.0)
    st_b_s = _get_static_base(h, pol_s, cfg, SPARSE_32)

    for pinfo in pools_h32:
        pname = str(pinfo["name"])
        paths, scores, cm = pinfo["paths"], pinfo["scores"], str(pinfo["cluster_mode"])
        n = len(paths)
        # Pre-draw latency matrices (N x H) for reproducible comparison
        lat_homo = rng.choice(pooled_lats, size=(n, h), replace=True)
        lat_het = np.empty((n, h), dtype=np.float64)
        for slot in range(h):
            src = fast_lats if slot % 2 == 0 else slow_lats
            lat_het[:, slot] = rng.choice(src, size=n, replace=True)

        for lat_mode, lat_mat in (("homo_1to1", lat_homo), ("het_1to3_real", lat_het)):
            for p_fail in (0.0, 0.05, 0.10, 0.20):
                fail_mask = rng.random((n, h)) < p_fail
                l0_r, b_r, l0_w, b_w = [], [], [], []
                over_cnt = 0
                mis_cnt = 0
                for i in range(n):
                    seq_mod: list[dict[str, Any]] = []
                    sc_mod: list[float] = []
                    for s_idx in range(h):
                        tr_c = dict(paths[i][s_idx])
                        tr_c["latency_s"] = float(lat_mat[i, s_idx])
                        if fail_mask[i, s_idx]:
                            tr_c["is_failed_slot"] = True
                            tr_c["extracted_answer"] = None
                            sc_mod.append(0.0)
                        else:
                            sc_mod.append(float(scores[i][s_idx]))
                        seq_mod.append(tr_c)
                    res = simulate_information_lattice_path(
                        seq_mod,
                        sc_mod,
                        pol_s,
                        cfg,
                        checkable_depths=SPARSE_32,
                        max_batch_size=b_cap,
                        cluster_mode=cm,
                        trace_latency_fn=lambda tr: float(tr["latency_s"]),
                        static_base_info=st_b_s,
                    )
                    outs = res["outcomes"]
                    o0 = outs["level0_static"]
                    o3 = outs["level3_bstar"]
                    ser = res["serial"]
                    l0_r.append(float(o0["n_rounds"]))
                    b_r.append(float(o3["n_rounds"]))
                    l0_w.append(float(o0["batch_wait_s"]))
                    b_w.append(float(o3["batch_wait_s"]))
                    over_cnt += int(o3["extra_calls"])
                    if (
                        bool(o3["accepted"]) != bool(ser["accepted"])
                        or o3["canonical_answer"] != ser["canonical_answer"]
                        or int(o3["k_used"]) != int(ser["k_used"])
                    ):
                        mis_cnt += 1
                if over_cnt != 0 or mis_cnt != 0:
                    raise AssertionError(f"Ablation 3 violation {pname}/{lat_mode}/p={p_fail}: over={over_cnt}, mis={mis_cnt}")
                rows.append(
                    {
                        "ablation": "3_latency_skew_and_fail_rate",
                        "pool": pname,
                        "config": f"{lat_mode},p_fail={p_fail:.2f}",
                        "rounds_l0": round(float(np.mean(l0_r)), 4),
                        "rounds_l1b": None,
                        "rounds_bstar": round(float(np.mean(b_r)), 4),
                        "delta_r_l0_bstar": round(float(np.mean(l0_r) - np.mean(b_r)), 4),
                        "delta_r_l1b_bstar": None,
                        "wait_l0_s": round(float(np.mean(l0_w)), 2),
                        "wait_bstar_s": round(float(np.mean(b_w)), 2),
                        "aux_metric": round(100.0 * (float(np.mean(l0_w)) - float(np.mean(b_w))) / max(1e-9, float(np.mean(l0_w))), 2),
                        "overshoot_violations": over_cnt,
                    }
                )

    # Ablation 4: Non-monotone conservative relaxation tightness penalty (CISC & ReASC-ClusterMean)
    for pinfo in pools_h32:
        pname = str(pinfo["name"])
        paths, scores, cm, lfn = pinfo["paths"], pinfo["scores"], str(pinfo["cluster_mode"]), pinfo["lat_fn"]
        n = len(paths)
        for nm in ("raw_softmax", "minmax_softmax"):
            c_cons_r, c_ex_r, c_cons_b, c_ex_b = [], [], [], []
            over_c = 0
            for i in range(n):
                sim = simulate_cisc_path(
                    paths[i], scores[i], h, tau_cisc=0.75, temp=0.2, norm_mode=nm, checkable_depths=SPARSE_32, max_batch_size=b_cap, cluster_mode=cm, latency_fn=lfn
                )
                c_cons_r.append(float(sim["conservative"]["n_rounds"]))
                c_ex_r.append(float(sim["exact"]["n_rounds"]))
                over_c += int(sim["conservative"]["extra_calls"]) + int(sim["exact"]["extra_calls"])
                # Inspect prefix batch size diff at k=4
                st4 = evaluate_cisc_prefix(paths[i][:4], scores[i][:4], h, tau_cisc=0.75, temp=0.2, norm_mode=nm, checkable_depths=SPARSE_32, cluster_mode=cm)
                if not st4["halted"]:
                    bc = compute_cisc_conservative_safe_batch(st4, h, tau_cisc=0.75, temp=0.2, norm_mode=nm, checkable_depths=SPARSE_32, max_batch_size=b_cap)["b_star"]
                    be = compute_cisc_exact_safe_batch(st4, h, tau_cisc=0.75, temp=0.2, norm_mode=nm, checkable_depths=SPARSE_32, max_batch_size=b_cap)["b_star"]
                    c_cons_b.append(float(bc))
                    c_ex_b.append(float(be))
            rows.append(
                {
                    "ablation": "4_nonmonotone_tightness_cost",
                    "pool": pname,
                    "config": f"CISC_{nm}",
                    "rounds_l0": round(float(np.mean(c_cons_r)), 4),
                    "rounds_l1b": round(float(np.mean(c_cons_b)), 4) if c_cons_b else None,
                    "rounds_bstar": round(float(np.mean(c_ex_r)), 4),
                    "delta_r_l0_bstar": round(float(np.mean(c_cons_r) - np.mean(c_ex_r)), 4),
                    "delta_r_l1b_bstar": round(float(np.mean(c_ex_b) - np.mean(c_cons_b)), 4) if c_ex_b else None,
                    "wait_l0_s": None,
                    "wait_bstar_s": None,
                    "aux_metric": round(100.0 * (float(np.mean(c_cons_r)) - float(np.mean(c_ex_r))) / max(1e-9, float(np.mean(c_ex_r))), 2),
                    "overshoot_violations": over_c,
                }
            )

        # ReASC-ClusterMean: Monotone Safe Relaxation (drop non-monotone cmean) vs Exact Multi-Candidate
        cm_cons_r, cm_ex_r, over_cm = [], [], 0
        for i in range(n):
            seq_h, ws_h = paths[i][:h], scores[i][:h]
            k_true = h
            for d in range(2, h + 1):
                if evaluate_reas_cluster_mean_prefix(seq_h[:d], ws_h[:d], h, cluster_mode=cm)["halted"]:
                    k_true = d
                    break

            def _sim_cm(
                exact_multi: bool,
                _seq_h: Sequence[Mapping[str, Any]] = seq_h,
                _ws_h: Sequence[float] = ws_h,
                _cm: str = cm,
                _kt: int = k_true,
            ) -> tuple[int, int]:
                k_c = 0
                rds = 0
                ov = 0
                while k_c < h:
                    if k_c == 0:
                        b = min(b_cap, 2)
                    else:
                        ev = evaluate_reas_cluster_mean_prefix(_seq_h[:k_c], _ws_h[:k_c], h, cluster_mode=_cm)
                        if exact_multi:
                            b = int(
                                compute_reas_cluster_mean_safe_batch(
                                    ev["masses"], ev["counts"], ev["w_tot"], k_c, h, max_batch_size=b_cap
                                )["b_star"]
                            )
                        else:
                            w1 = max(ev["masses"].values(), default=0.0)
                            b = int(
                                compute_reas_max_safe_batch(
                                    k_c, w1, ev["w_tot"], 0, h, allow_k1=False, checkable_depths=tuple(range(2, h + 1)), max_batch_size=b_cap
                                )["b_star"]
                            )
                    rds += 1
                    nxt = min(h, k_c + max(1, b))
                    if nxt >= _kt:
                        if nxt > _kt:
                            ov += nxt - _kt
                        break
                    k_c = nxt
                return rds, ov

            rc_i, oc_i = _sim_cm(False)
            re_i, oe_i = _sim_cm(True)
            cm_cons_r.append(float(rc_i))
            cm_ex_r.append(float(re_i))
            over_cm += oc_i + oe_i
        if over_cm != 0:
            raise AssertionError(f"Ablation 4 ReASC overshoot on {pname}: {over_cm}")
        rows.append(
            {
                "ablation": "4_nonmonotone_tightness_cost",
                "pool": pname,
                "config": "ReASC_ClusterMean_Conservative_vs_Exact",
                "rounds_l0": round(float(np.mean(cm_cons_r)), 4),
                "rounds_l1b": None,
                "rounds_bstar": round(float(np.mean(cm_ex_r)), 4),
                "delta_r_l0_bstar": round(float(np.mean(cm_cons_r) - np.mean(cm_ex_r)), 4),
                "delta_r_l1b_bstar": None,
                "wait_l0_s": None,
                "wait_bstar_s": None,
                "aux_metric": round(100.0 * (float(np.mean(cm_cons_r)) - float(np.mean(cm_ex_r))) / max(1e-9, float(np.mean(cm_ex_r))), 2),
                "overshoot_violations": over_cm,
            }
        )

    # Ablation 5: Scheduler computational latency microbenchmark (H in {8, 16, 32, 64, 128})
    micro_rows: list[dict[str, Any]] = []
    n_iters = 1000
    for hh in (8, 16, 32, 64, 128):
        d_bench = tuple(sorted({2, 4, 6, *(range(12, hh + 1, 6)), hh}))
        pol_b = PolicySpec("S", d_bench, hh, het_tier1_agree=True, shrink_m=1.0)
        cfg_b = DecisionConfig(tau=0.45)
        k_half = max(2, hh // 2)
        pref_tr = [{"extracted_answer": ("1" if j % 2 == 0 else "2"), "side": ("deepseek" if j % 2 == 0 else "glm")} for j in range(k_half)]
        pref_st = build_prefix_state(pref_tr, [1.0] * k_half, horizon=hh, k=k_half, cluster_mode="legacy")

        bench_specs: list[tuple[str, Callable[[], Any]]] = [
            (
                "b_star_S",
                lambda _st=pref_st, _h=hh, _p=pol_b, _c=cfg_b, _d=d_bench: compute_max_safe_batch_from_state(
                    _st, _h, _p, _c, checkable_depths=_d, max_batch_size=8, include_witness=False
                ),
            ),
            (
                "level1b_S",
                lambda _k=k_half, _w1=pref_st.w1, _h=hh, _p=pol_b, _c=cfg_b, _d=d_bench: compute_level1b_minimax_leader_only_batch(
                    _k, _w1, _h, _p, _c, checkable_depths=_d, max_batch_size=8
                ),
            ),
            (
                "b_star_VoteLock",
                lambda _st=pref_st, _h=hh: compute_votelock_max_safe_batch(
                    _st, _h, checkable_depths=tuple(range(1, _h + 1)), max_batch_size=8, include_witness=False
                ),
            ),
            (
                "b_star_ASC",
                lambda _k=k_half, _w1=int(pref_st.w1), _w2=int(pref_st.w2), _h=hh, _d=d_bench: compute_asc_dirichlet_max_safe_batch(
                    _k, _w1, _w2, _h, checkable_depths=_d, max_batch_size=8
                ),
            ),
        ]
        for fn_name, fn in bench_specs:
            # Warmup
            for _ in range(20):
                fn()
            durs_us = np.empty(n_iters, dtype=np.float64)
            for it in range(n_iters):
                t0 = time.perf_counter_ns()
                fn()
                durs_us[it] = (time.perf_counter_ns() - t0) / 1000.0
            p50, p95, p99 = np.percentile(durs_us, [50.0, 95.0, 99.0])
            micro_rows.append(
                {
                    "horizon": hh,
                    "scheduler": fn_name,
                    "n_iters": n_iters,
                    "p50_us": round(float(p50), 2),
                    "p95_us": round(float(p95), 2),
                    "p99_us": round(float(p99), 2),
                }
            )
            rows.append(
                {
                    "ablation": "5_microbenchmark_us",
                    "pool": f"H={hh}",
                    "config": fn_name,
                    "rounds_l0": None,
                    "rounds_l1b": round(float(p50), 2),
                    "rounds_bstar": round(float(p99), 2),
                    "delta_r_l0_bstar": None,
                    "delta_r_l1b_bstar": None,
                    "wait_l0_s": None,
                    "wait_bstar_s": round(float(p95), 2),
                    "aux_metric": round(float(p99) / 1000.0, 4),  # p99 in ms
                    "overshoot_violations": 0,
                }
            )

    return rows, {"microbenchmark_us": micro_rows}


def _run_formal_pillars_section(
    pools_base: Mapping[str, Any],
    m100: Mapping[str, Any],
    fast_lats: Sequence[float],
    slow_lats: Sequence[float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Pillar 1: Oracles & non-monotonicity boundaries
    asc_ora = verify_asc_dirichlet_h_le_6_oracle(max_horizon=6)
    cisc_wit = build_cisc_non_monotonicity_witness()
    ext_bnd = audit_compiler_non_monotonicity_boundaries()
    if not (asc_ora["all_zero"] and cisc_wit["witness_valid"]):
        raise AssertionError("Pillar 1 witness/oracle verification failed")
    rows.append(
        {
            "pillar": "1_extremal_closure_and_boundaries",
            "case": "ASC_H6_Oracle+CISC_Witness+ReASC_Boundaries",
            "metric_1": f"checked={asc_ora['checked_prefixes']}",
            "metric_2": f"mismatches={asc_ora['bstar_oracle_mismatches']}",
            "metric_3": f"cisc_int_share={cisc_wit['interior_c070_share']}",
            "metric_4": f"cisc_ext_share={cisc_wit['endpoint_cmax_share']}",
            "passed": True,
        }
    )

    # Pillar 2: Analytical phase transition verification on empirical prefix states
    k32 = pools_base["K32_Combined_60"]
    k32_bin = [[0.0 if (t.get("is_length_truncated") or not t.get("extracted_answer")) else 1.0 for t in seq[:32]] for seq in k32["paths"]]
    pillar2_results: list[dict[str, Any]] = []
    for pname, paths, scs, cm in (
        ("K32_Combined_60_Binary", k32["paths"], k32_bin, "v2_online"),
        ("main100_hard_Binary", m100["f8_paths"], m100["f8_bin_scores"], "v2_online"),
    ):
        states: list[Any] = [None]
        for seq, ws in zip(paths, scs, strict=True):
            for k in (1, 2, 4, 6, 12, 18, 24):
                states.append(build_prefix_state(seq[:k], ws[:k], horizon=32, k=k, cluster_mode=cm))
        for pol_name, tau_val in (("S", 0.45), ("S", 0.25), ("Exact_Stop", 0.35)):
            pol = PolicySpec(pol_name, SPARSE_32, 32, het_tier1_agree=(pol_name == "S"), shrink_m=1.0)
            res = verify_analytical_phase_transition_on_states(
                states, horizon=32, parent_policy=pol, config=DecisionConfig(tau=tau_val), checkable_depths=SPARSE_32, max_batch_size=8
            )
            if res["exact_pair_match_rate"] != 1.0 or res["sep_match_rate"] != 1.0:
                raise AssertionError(f"Pillar 2 analytical mismatch on {pname}/{pol_name}(tau={tau_val}): {res}")
            rec = {"pool": pname, "policy": f"{pol_name}(tau={tau_val})", **res}
            pillar2_results.append(rec)
            rows.append(
                {
                    "pillar": "2_analytical_phase_transition",
                    "case": f"{pname}|{pol_name}(tau={tau_val})",
                    "metric_1": f"n_states={res['n_checked']}",
                    "metric_2": f"sep_match={res['sep_match_rate']}",
                    "metric_3": f"pair_match={res['exact_pair_match_rate']}",
                    "metric_4": f"mismatches={res['n_mismatches']}",
                    "passed": True,
                }
            )

    # Pillar 3: Heterogeneous order-stat bounds on Gate B real latency distributions
    het_os = compute_heterogeneous_order_stat_bounds(fast_samples=fast_lats, slow_samples=slow_lats, max_b=8, n_mc=5000, seed=SEED)
    homo_os = compute_heterogeneous_order_stat_bounds(fast_samples=slow_lats, slow_samples=slow_lats, max_b=8, n_mc=5000, seed=SEED)
    for item in het_os["free_rider_even_batches"]:
        rows.append(
            {
                "pillar": "3_order_stat_free_rider",
                "case": f"GateB_Het_B={item['b_even']}(slow={item['n_slow']},fast={item['n_fast_free_riders']})",
                "metric_1": f"slow_only={item['slow_only_wait_s']}s",
                "metric_2": f"het_wait={item['het_combined_wait_s']}s",
                "metric_3": f"overhead={item['free_rider_marginal_overhead_pct']}%",
                "metric_4": f"skew={het_os['skew_ratio_slow_over_fast']}",
                "passed": True,
            }
        )

    # Pillar 4: PoNA analytical bounds vs exact DP across bimodal mixtures
    pona_audits: list[dict[str, Any]] = []
    for q_hard in (0.15, 0.25, 0.40):
        for kl in (12, 16, 24):
            ana_p = compute_pona_analytical_bounds(
                q_hard=q_hard, k_early=2, k_late=kl, horizon=32, b_cap=8, checkable_depths=SPARSE_32
            )
            dp_v = verify_pona_lower_bound_vs_dp(q_hard=q_hard, k_early=2, k_late=kl, horizon=kl, b_cap=8)
            if not dp_v["lb_valid_all"]:
                raise AssertionError(f"Pillar 4 LB violated on q={q_hard}, kl={kl}: {dp_v}")
            pona_audits.append({"q_hard": q_hard, "k_late": kl, "analytical": ana_p, "dp_check": dp_v})
            rows.append(
                {
                    "pillar": "4_analytical_pona_vs_dp",
                    "case": f"q={q_hard},ke=2,kl={kl}",
                    "metric_1": f"pona_r={round(ana_p['pona_r_no_overshoot'], 3)}",
                    "metric_2": f"n_dp_pts={dp_v['n_improved_points']}",
                    "metric_3": f"r_dp0={round(dp_v['r_dp_zero_overshoot'], 3)}",
                    "metric_4": f"lb_valid={dp_v['lb_valid_all']}",
                    "passed": bool(dp_v["lb_valid_all"]),
                }
            )

    # Pillar 5: Alpha-risk spectrum across cross-distribution shifts (H=8 & H=32)
    alpha_audits: list[dict[str, Any]] = []
    pol_h8 = PolicySpec("S", SPARSE_8, 8, het_tier1_agree=True, shrink_m=1.0)
    cfg_h8 = DecisionConfig(tau=0.35)
    dev_tbl_h8 = calibrate_alpha_risk_table(
        [s[:8] for s in pools_base["DevMath711_padapt"]["paths"]],
        [w[:8] for w in pools_base["DevMath711_padapt"]["scores"]],
        parent_policy=pol_h8,
        config=cfg_h8,
        checkable_depths=SPARSE_8,
        horizon=8,
        max_batch_size=4,
        cluster_mode="v2_online",
    )
    for ev_name, cm_ev, lfn_ev in (
        ("Pilot300", "v2_online", lambda t: float(t.get("latency_s") or 0.0)),
        ("GPQA_Verif", "legacy", _zero_lat),
        ("MMLU_Pro_Verif", "legacy", _zero_lat),
    ):
        sp_rows = evaluate_alpha_risk_spectrum(
            [s[:8] for s in pools_base[ev_name]["paths"]],
            [w[:8] for w in pools_base[ev_name]["scores"]],
            dev_table=dev_tbl_h8,
            parent_policy=pol_h8,
            config=cfg_h8,
            checkable_depths=SPARSE_8,
            horizon=8,
            max_batch_size=4,
            alphas=(0.0, 0.01, 0.05, 0.10),
            cluster_mode=cm_ev,
            latency_fn=lfn_ev,
        )
        a0 = next(r for r in sp_rows if r["alpha"] == 0.0)
        if a0["overshoot_problems"] != 0 or a0["serial_decision_mismatches"] != 0:
            raise AssertionError(f"Alpha=0 safety violation on DevMath->{ev_name}: {a0}")
        alpha_audits.append({"transfer": f"DevMath711->{ev_name}_H8", "spectrum": sp_rows})
        for r in sp_rows:
            rows.append(
                {
                    "pillar": "5_alpha_risk_spectrum",
                    "case": f"DevMath711->{ev_name}_H8|alpha={r['alpha']}",
                    "metric_1": f"over_rate={r['overshoot_problem_rate_pct']}%",
                    "metric_2": f"extra_pct={r['extra_call_pct']}%",
                    "metric_3": f"rounds={r['mean_rounds']}",
                    "metric_4": f"mismatch={r['serial_decision_mismatches']}",
                    "passed": True,
                }
            )

    pol_h32 = PolicySpec("S", SPARSE_32, 32, het_tier1_agree=True, shrink_m=1.0)
    cfg_h32 = DecisionConfig(tau=0.45)
    dev_tbl_h32 = calibrate_alpha_risk_table(
        m100["f8_paths"],
        m100["f8_bin_scores"],
        parent_policy=pol_h32,
        config=cfg_h32,
        checkable_depths=SPARSE_32,
        horizon=32,
        max_batch_size=8,
        cluster_mode="v2_online",
    )
    sp32_rows = evaluate_alpha_risk_spectrum(
        k32["paths"],
        k32_bin,
        dev_table=dev_tbl_h32,
        parent_policy=pol_h32,
        config=cfg_h32,
        checkable_depths=SPARSE_32,
        horizon=32,
        max_batch_size=8,
        alphas=(0.0, 0.01, 0.05, 0.10),
        cluster_mode="v2_online",
        latency_fn=lambda t: float(t.get("latency_s") or 0.0),
    )
    a0_32 = next(r for r in sp32_rows if r["alpha"] == 0.0)
    if a0_32["overshoot_problems"] != 0 or a0_32["serial_decision_mismatches"] != 0:
        raise AssertionError(f"Alpha=0 safety violation on main100->K32_H32: {a0_32}")
    alpha_audits.append({"transfer": "main100_hard->K32_Combined_60_H32", "spectrum": sp32_rows})
    for r in sp32_rows:
        rows.append(
            {
                "pillar": "5_alpha_risk_spectrum",
                "case": f"main100->K32_H32|alpha={r['alpha']}",
                "metric_1": f"over_rate={r['overshoot_problem_rate_pct']}%",
                "metric_2": f"extra_pct={r['extra_call_pct']}%",
                "metric_3": f"rounds={r['mean_rounds']}",
                "metric_4": f"mismatch={r['serial_decision_mismatches']}",
                "passed": True,
            }
        )

    summary = {
        "pillar1_oracles_and_witnesses": {"asc_oracle": asc_ora, "cisc_witness": cisc_wit, "reas_boundaries": ext_bnd},
        "pillar2_analytical_phase_transition": pillar2_results,
        "pillar3_order_stat_bounds": {"het_1to3": het_os, "homo_slow": homo_os},
        "pillar4_pona_vs_dp": pona_audits,
        "pillar5_alpha_risk_oos": alpha_audits,
    }
    return rows, summary


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[Stage4.5] Loading read-only historical pools & Gate B latency samples...", flush=True)

    pools_base = _load_all_pools()
    m100 = _load_main100_hard_data(include_prm=True)
    m100_probs = load_jsonl(WP19_P2_OUT_DIR / "dataset" / "p2_main100_hard_problems.jsonl")
    m100_gid_map = {str(r["problem_id"]): str(r["question_group_id"]) for r in m100_probs}
    m100_gids = [m100_gid_map[pid] for pid in m100["pids"]]
    fast_lats, slow_lats = _load_gate_b_latencies()

    k32 = pools_base["K32_Combined_60"]
    k32_bin = [
        [0.0 if (t.get("is_length_truncated") or t.get("skip_prm") or not t.get("extracted_answer")) else 1.0 for t in seq[:32]]
        for seq in k32["paths"]
    ]
    k32_lat_fn: Callable[[Mapping[str, Any]], float] = lambda tr: float(tr.get("latency_s") or 0.0)

    pools_meta: list[dict[str, Any]] = [
        {
            "name": "K32_Combined_60_Binary",
            "paths": [s[:32] for s in k32["paths"]],
            "scores": k32_bin,
            "gids": k32["gids"],
            "refs": None,
            "horizon": 32,
            "b_cap": 8,
            "cluster_mode": "v2_online",
            "lat_fn": k32_lat_fn,
            "is_binary": True,
        },
        {
            "name": "K32_Combined_60_PRM",
            "paths": [s[:32] for s in k32["paths"]],
            "scores": [w[:32] for w in k32["scores"]],
            "gids": k32["gids"],
            "refs": None,
            "horizon": 32,
            "b_cap": 8,
            "cluster_mode": "v2_online",
            "lat_fn": k32_lat_fn,
            "is_binary": False,
        },
        {
            "name": "main100_hard_Binary",
            "paths": m100["f8_paths"],
            "scores": m100["f8_bin_scores"],
            "gids": m100_gids,
            "refs": m100["refs"],
            "horizon": 32,
            "b_cap": 8,
            "cluster_mode": "v2_online",
            "lat_fn": _slot_wall_latency,
            "is_binary": True,
        },
        {
            "name": "main100_hard_Stage0PRM",
            "paths": m100["f8_paths"],
            "scores": m100["prm_scores"]["stage0_pzs"],
            "gids": m100_gids,
            "refs": m100["refs"],
            "horizon": 32,
            "b_cap": 8,
            "cluster_mode": "v2_online",
            "lat_fn": _slot_wall_latency,
            "is_binary": False,
        },
        {
            "name": "Pilot300",
            "paths": [s[:8] for s in pools_base["Pilot300"]["paths"]],
            "scores": [w[:8] for w in pools_base["Pilot300"]["scores"]],
            "gids": pools_base["Pilot300"]["gids"],
            "refs": None,
            "horizon": 8,
            "b_cap": 4,
            "cluster_mode": "v2_online",
            "lat_fn": k32_lat_fn,
            "is_binary": True,
        },
        {
            "name": "GPQA_Verif",
            "paths": [s[:8] for s in pools_base["GPQA_Verif"]["paths"]],
            "scores": [w[:8] for w in pools_base["GPQA_Verif"]["scores"]],
            "gids": pools_base["GPQA_Verif"]["gids"],
            "refs": None,
            "horizon": 8,
            "b_cap": 4,
            "cluster_mode": "legacy",
            "lat_fn": k32_lat_fn,
            "is_binary": True,
        },
        {
            "name": "MMLU_Pro_Verif",
            "paths": [s[:8] for s in pools_base["MMLU_Pro_Verif"]["paths"]],
            "scores": [w[:8] for w in pools_base["MMLU_Pro_Verif"]["scores"]],
            "gids": pools_base["MMLU_Pro_Verif"]["gids"],
            "refs": None,
            "horizon": 8,
            "b_cap": 4,
            "cluster_mode": "legacy",
            "lat_fn": k32_lat_fn,
            "is_binary": True,
        },
    ]

    print("[Stage4.5] 1/3 Running 2024-2026 top-venue baselines...", flush=True)
    baseline_rows, baseline_extra = _run_baselines_section(pools_meta)
    baseline_cols = list(dict.fromkeys(k for row in baseline_rows for k in row))
    _write_tsv_atomic(OUT_DIR / "wp21_stage4_5_baselines.tsv", baseline_rows, baseline_cols)

    print("[Stage4.5] 2/3 Running 5 ablation suites + microbenchmark...", flush=True)
    pools_h32_ab = [
        next(p for p in pools_meta if p["name"] == "K32_Combined_60_PRM"),
        next(p for p in pools_meta if p["name"] == "main100_hard_Binary"),
    ]
    ablation_rows, ablation_extra = _run_ablations_section(pools_h32_ab, fast_lats, slow_lats)
    _write_tsv_atomic(OUT_DIR / "wp21_stage4_5_ablations.tsv", ablation_rows, list(ablation_rows[0].keys()))

    print("[Stage4.5] 3/3 Running 5 formal-theory pillars verification...", flush=True)
    pillar_rows, pillar_extra = _run_formal_pillars_section(pools_base, m100, fast_lats, slow_lats)
    _write_tsv_atomic(OUT_DIR / "wp21_stage4_5_formal_pillars.tsv", pillar_rows, list(pillar_rows[0].keys()))

    master = {
        "schema_version": "wp21_stage4_5_offline_summary_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "blind_reserves_untouched": True,
        "api_cost_usd": 0.0,
        "n_baseline_rows": len(baseline_rows),
        "n_ablation_rows": len(ablation_rows),
        "n_formal_pillar_rows": len(pillar_rows),
        "all_pillars_passed": all(bool(r["passed"]) for r in pillar_rows),
        "baseline_highlights": baseline_extra,
        "ablation_highlights": ablation_extra,
        "formal_pillars": pillar_extra,
    }
    _write_json_atomic(OUT_DIR / "wp21_stage4_5_summary.json", master)
    print(f"[Stage4.5] ALL DONE in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
