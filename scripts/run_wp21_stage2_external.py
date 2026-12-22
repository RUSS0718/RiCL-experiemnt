"""WP21 Stage 2: External Adaptive Algorithm Migration & Boundary Audit (0 API / 0 GPU).

Strictly read-only on historical archives; never touches reserve_80 or pilot300_reserve_1996.
Writes compact structured outputs under ``results/pact_wp21/stage2_external/``.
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
from scripts.run_wp21_stage1_lattice import _grade_submission, _paired_gid_bootstrap_ci, _zero_lat
from scripts.wp17_common import load_jsonl
from sharppar.parallel import (
    audit_compiler_non_monotonicity_boundaries,
    compute_reas_cluster_mean_safe_batch,
    compute_reas_max_safe_batch,
    compute_votelock_protocol_safe_static_schedule,
    evaluate_reas_cluster_mean_prefix,
    precompute_full_depth_states,
    simulate_esc_path,
    simulate_f2r_path,
    simulate_reas_path,
    simulate_votelock_path,
    verify_f2r_esc_h_le_6_oracle,
    verify_reas_h_le_6_oracle,
    verify_votelock_h_le_6_oracle,
)

OUT_DIR = REPO_ROOT / "results" / "pact_wp21" / "stage2_external"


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


def _summarize_external_runs(
    *,
    algo: str,
    param_label: str,
    pool_name: str,
    horizon: int,
    b_cap: int,
    gids: Sequence[str],
    runs: Sequence[Mapping[str, Any]],
    acc_flags: Sequence[bool],
    corr_flags: Sequence[bool],
    arm_keys: tuple[str, ...],
) -> dict[str, Any]:
    n = len(runs)
    n_acc = int(sum(1 for a in acc_flags if a))
    n_corr = int(sum(1 for a, c in zip(acc_flags, corr_flags, strict=True) if a and c))
    risk_pct = round(100.0 * (n_acc - n_corr) / n_acc, 3) if n_acc > 0 else None

    bstar_key = "bstar" if "bstar" in arm_keys else "level3_bstar"
    stat_key = "protocol_safe_static" if "protocol_safe_static" in arm_keys else "level0_static"

    rounds = {k: np.asarray([float(r[k]["n_rounds"]) for r in runs], dtype=np.float64) for k in arm_keys}
    waits = {k: np.asarray([float(r[k]["batch_wait_s"]) for r in runs], dtype=np.float64) for k in arm_keys}
    extra = {k: np.asarray([int(r[k]["extra_calls"]) for r in runs], dtype=np.int32) for k in arm_keys}
    k_used = np.asarray([int(r["serial"]["k_used"]) for r in runs], dtype=np.int32)
    pad_cnt = sum(1 for r in runs if r[bstar_key]["padded_slot_accessed"])

    dr_stat = rounds[stat_key] - rounds[bstar_key]
    dw_stat = waits[stat_key] - waits[bstar_key]
    ci_r_stat = _paired_gid_bootstrap_ci(gids, dr_stat)
    ci_w_stat = _paired_gid_bootstrap_ci(gids, dw_stat)

    row: dict[str, Any] = {
        "pool": pool_name,
        "n_problems": n,
        "horizon": horizon,
        "B": b_cap,
        "algorithm": algo,
        "param": param_label,
        "cov_pct": round(100.0 * n_acc / n, 3),
        "c100_pct": round(100.0 * n_corr / n, 3),
        "selective_risk_pct": risk_pct,
        "mean_k_used": round(float(np.mean(k_used)), 4),
        "padded_slot_accessed_problems": pad_cnt,
        "rounds_serial": round(float(np.mean(rounds["serial"])), 4),
        "rounds_fixed_B": round(float(np.mean(rounds["fixed_batch"])), 4),
        "fixed_B_overshoot_prob_rate": round(float(np.mean(extra["fixed_batch"] > 0)), 4),
        "fixed_B_mean_extra_calls": round(float(np.mean(extra["fixed_batch"])), 4),
        "rounds_l0_static": round(float(np.mean(rounds[stat_key])), 4),
        "rounds_l1b_leader": round(float(np.mean(rounds["level1b_leader_only"])), 4) if "level1b_leader_only" in rounds else None,
        "rounds_bstar": round(float(np.mean(rounds[bstar_key])), 4),
        "delta_r_stat_minus_bstar": round(float(np.mean(dr_stat)), 4),
        "ci95_dr_stat_lo": ci_r_stat[0],
        "ci95_dr_stat_hi": ci_r_stat[1],
        "delta_r_l1b_minus_bstar": round(float(np.mean(rounds["level1b_leader_only"] - rounds[bstar_key])), 4) if "level1b_leader_only" in rounds else None,
        "ci95_dr_l1b_lo": _paired_gid_bootstrap_ci(gids, rounds["level1b_leader_only"] - rounds[bstar_key])[0] if "level1b_leader_only" in rounds else None,
        "ci95_dr_l1b_hi": _paired_gid_bootstrap_ci(gids, rounds["level1b_leader_only"] - rounds[bstar_key])[1] if "level1b_leader_only" in rounds else None,
        "wait_serial_s": round(float(np.mean(waits["serial"])), 2),
        "wait_l0_static_s": round(float(np.mean(waits[stat_key])), 2),
        "wait_l1b_s": round(float(np.mean(waits["level1b_leader_only"])), 2) if "level1b_leader_only" in waits else None,
        "wait_bstar_s": round(float(np.mean(waits[bstar_key])), 2),
        "delta_w_stat_minus_bstar_s": round(float(np.mean(dw_stat)), 2),
        "ci95_dw_stat_lo": ci_w_stat[0],
        "ci95_dw_stat_hi": ci_w_stat[1],
        "safe_overshoot_violations": sum(
            int(np.sum(extra[k])) for k in arm_keys if k != "fixed_batch"
        ),
    }
    if row["safe_overshoot_violations"] != 0:
        raise AssertionError(f"Zero-overshoot violation in {pool_name}/{algo}/{param_label}: {row['safe_overshoot_violations']}")
    return row


def _eval_reas_cluster_mean_empirical(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores: Sequence[Sequence[float]],
    horizon: int,
    b_cap: int,
    cluster_mode: str,
) -> dict[str, Any]:
    """Compare single-leader extremal vs multi-candidate exact b* on ReASC-ClusterMean empirical trajectories."""
    single_overshoots = 0
    single_extra_calls = 0
    multi_overshoots = 0
    multi_extra_calls = 0
    n = len(paths)
    for seq, ws in zip(paths, scores, strict=True):
        seq_h = seq[:horizon]
        ws_h = ws[:horizon]
        # Find true serial halt depth
        k_true = horizon
        for d in range(2, horizon + 1):
            ev = evaluate_reas_cluster_mean_prefix(seq_h[:d], ws_h[:d], horizon, cluster_mode=cluster_mode)
            if ev["halted"]:
                k_true = d
                break

        # 1) Single-leader extremal (erroneously ignores non-leader high-mean cluster)
        k = 0
        while k < horizon:
            if k == 0:
                b = min(b_cap, 2)
            else:
                ev = evaluate_reas_cluster_mean_prefix(seq_h[:k], ws_h[:k], horizon, cluster_mode=cluster_mode)
                w1 = max(ev["masses"].values(), default=0.0)
                n1 = ev["counts"][ev["leader"]] if ev["leader"] is not None else 0
                b = compute_reas_max_safe_batch(
                    k, w1, ev["w_tot"], n1, horizon, allow_k1=False,
                    checkable_depths=tuple(range(2, horizon + 1)), max_batch_size=b_cap,
                )["b_star"]
            k_next = min(horizon, k + b)
            if k_next >= k_true:
                if k_next > k_true:
                    single_overshoots += 1
                    single_extra_calls += (k_next - k_true)
                break
            k = k_next

        # 2) Multi-candidate exact O(k) compiler
        k = 0
        while k < horizon:
            if k == 0:
                b = min(b_cap, 2)
            else:
                ev = evaluate_reas_cluster_mean_prefix(seq_h[:k], ws_h[:k], horizon, cluster_mode=cluster_mode)
                b = compute_reas_cluster_mean_safe_batch(
                    ev["masses"], ev["counts"], ev["w_tot"], k, horizon, max_batch_size=b_cap
                )["b_star"]
            k_next = min(horizon, k + b)
            if k_next >= k_true:
                if k_next > k_true:
                    multi_overshoots += 1
                    multi_extra_calls += (k_next - k_true)
                break
            k = k_next

    if multi_overshoots != 0:
        raise AssertionError(f"Multi-candidate ClusterMean overshot {multi_overshoots} times")
    return {
        "n_problems": n,
        "horizon": horizon,
        "B": b_cap,
        "single_leader_overshoot_problems": single_overshoots,
        "single_leader_extra_calls": single_extra_calls,
        "multi_candidate_exact_overshoot_problems": multi_overshoots,
        "multi_candidate_exact_extra_calls": multi_extra_calls,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Oracles & non-monotonicity boundaries
    vl_ora = verify_votelock_h_le_6_oracle(max_horizon=6)
    f2r_ora = verify_f2r_esc_h_le_6_oracle(max_horizon=6)
    reas_ora = verify_reas_h_le_6_oracle(max_horizon=6)
    bnd_audit = audit_compiler_non_monotonicity_boundaries()

    # 2. Load trace pools
    pools_base = _load_all_pools()
    m100 = _load_main100_hard_data(include_prm=True)
    m100_probs = load_jsonl(WP19_P2_OUT_DIR / "dataset" / "p2_main100_hard_problems.jsonl")
    m100_gid_map = {str(r["problem_id"]): str(r["question_group_id"]) for r in m100_probs}
    m100_gids = [m100_gid_map[pid] for pid in m100["pids"]]

    k32 = pools_base["K32_Combined_60"]
    k32_bin_scores = [
        [0.0 if (t.get("is_length_truncated") or t.get("skip_prm") or not t.get("extracted_answer")) else 1.0 for t in seq]
        for seq in k32["paths"]
    ]

    pool_specs: list[tuple[str, Sequence[Sequence[Mapping[str, Any]]], Sequence[Sequence[float]], Sequence[str], Sequence[str | None] | None, str, Callable[[Mapping[str, Any]], float], Sequence[int]]] = [
        ("K32_Combined_60_PRM", k32["paths"], k32["scores"], k32["gids"], None, "v2_online", lambda tr: float(tr.get("latency_s") or 0.0), (8, 16, 32)),
        ("K32_Combined_60_Binary", k32["paths"], k32_bin_scores, k32["gids"], None, "v2_online", lambda tr: float(tr.get("latency_s") or 0.0), (8, 16, 32)),
        ("main100_hard_Binary", m100["f8_paths"], m100["f8_bin_scores"], m100_gids, m100["refs"], "v2_online", _slot_wall_latency, (8, 16, 32)),
        ("main100_hard_Stage0PRM", m100["f8_paths"], m100["prm_scores"]["stage0_pzs"], m100_gids, m100["refs"], "v2_online", _slot_wall_latency, (8, 16, 32)),
        ("DevMath711_padapt", pools_base["DevMath711_padapt"]["paths"], pools_base["DevMath711_padapt"]["scores"], pools_base["DevMath711_padapt"]["gids"], None, "v2_online", _zero_lat, (8,)),
        ("Pilot300", pools_base["Pilot300"]["paths"], pools_base["Pilot300"]["scores"], pools_base["Pilot300"]["gids"], None, "v2_online", lambda tr: float(tr.get("latency_s") or 0.0), (8,)),
        ("GPQA_Verif", pools_base["GPQA_Verif"]["paths"], pools_base["GPQA_Verif"]["scores"], pools_base["GPQA_Verif"]["gids"], None, "legacy", lambda tr: float(tr.get("latency_s") or 0.0), (8,)),
        ("GPQA_PRMfree", pools_base["GPQA_PRMfree"]["paths"], pools_base["GPQA_PRMfree"]["scores"], pools_base["GPQA_PRMfree"]["gids"], None, "legacy", lambda tr: float(tr.get("latency_s") or 0.0), (8,)),
        ("MMLU_Pro_Verif", pools_base["MMLU_Pro_Verif"]["paths"], pools_base["MMLU_Pro_Verif"]["scores"], pools_base["MMLU_Pro_Verif"]["gids"], None, "legacy", lambda tr: float(tr.get("latency_s") or 0.0), (8,)),
        ("MMLU_Pro_PRMfree", pools_base["MMLU_Pro_PRMfree"]["paths"], pools_base["MMLU_Pro_PRMfree"]["scores"], pools_base["MMLU_Pro_PRMfree"]["gids"], None, "legacy", lambda tr: float(tr.get("latency_s") or 0.0), (8,)),
    ]

    replay_rows: list[dict[str, Any]] = []
    cluster_mean_emp_audits: list[dict[str, Any]] = []

    for pname, paths, scores, gids, refs, cm, lfn, horizons in pool_specs:
        for h in horizons:
            sub_p = [s[:h] for s in paths]
            sub_s = [w[:h] for w in scores]
            pre = precompute_full_depth_states(sub_p, sub_s, h, cluster_mode=cm, angle_mode="strict")
            st_maps = pre["states_by_prob"]
            b_caps = (2, 4, 8) if h in (16, 32) else (2, 4)
            d_vl = tuple(range(1, h + 1))

            # 2A. Exact VoteLock
            for b_cap in b_caps:
                st_vl = compute_votelock_protocol_safe_static_schedule(h, checkable_depths=d_vl, max_batch_size=b_cap)
                vl_runs: list[dict[str, Any]] = []
                acc_f: list[bool] = []
                corr_f: list[bool] = []
                for i in range(len(sub_p)):
                    res = simulate_votelock_path(
                        sub_p[i], sub_s[i], h,
                        checkable_depths=d_vl, max_batch_size=b_cap, cluster_mode=cm,
                        trace_latency_fn=lfn, precomputed_states=st_maps[i], static_info=st_vl,
                    )
                    vl_runs.append(res)
                    ser = res["serial"]
                    ref_i = refs[i] if refs is not None else None
                    acc_f.append(bool(ser["accepted"]))
                    corr_f.append(_grade_submission(sub_p[i], ser["k_used"], ser["accepted"], ser["canonical_answer"], ref=ref_i, cluster_mode=cm))
                replay_rows.append(
                    _summarize_external_runs(
                        algo="Exact_VoteLock",
                        param_label=f"D=1..{h}",
                        pool_name=f"{pname}_H{h}",
                        horizon=h,
                        b_cap=b_cap,
                        gids=gids,
                        runs=vl_runs,
                        acc_flags=acc_f,
                        corr_flags=corr_f,
                        arm_keys=("serial", "fixed_batch", "level0_static", "level1b_leader_only", "level3_bstar"),
                    )
                )

            # 2B. F2R (binary/canonical answer repetition)
            m_reps = (2, 3) if h == 8 else (2, 3, 4, 6)
            if pname in ("K32_Combined_60_Binary", "main100_hard_Binary", "DevMath711_padapt", "Pilot300", "GPQA_PRMfree", "MMLU_Pro_PRMfree"):
                for m_rep in m_reps:
                    for b_cap in b_caps:
                        f2r_runs: list[dict[str, Any]] = []
                        acc_f = []
                        corr_f = []
                        for i in range(len(sub_p)):
                            res = simulate_f2r_path(
                                sub_p[i], h, m_repeat=m_rep, max_batch_size=b_cap, cluster_mode=cm, trace_latency_fn=lfn
                            )
                            f2r_runs.append(res)
                            ser = res["serial"]
                            ref_i = refs[i] if refs is not None else None
                            acc_f.append(bool(ser["accepted"]))
                            corr_f.append(_grade_submission(sub_p[i], ser["k_used"], ser["accepted"], ser["canonical_answer"], ref=ref_i, cluster_mode=cm))
                        replay_rows.append(
                            _summarize_external_runs(
                                algo="F2R",
                                param_label=f"m={m_rep}",
                                pool_name=f"{pname}_H{h}",
                                horizon=h,
                                b_cap=b_cap,
                                gids=gids,
                                runs=f2r_runs,
                                acc_flags=acc_f,
                                corr_flags=corr_f,
                                arm_keys=("serial", "fixed_batch", "protocol_safe_static", "bstar"),
                            )
                        )

                # 2C. Sliding-ESC & Block-ESC
                ws_list = (2, 3) if h == 8 else (2, 3, 4)
                for w_sz in ws_list:
                    for esc_mode in ("sliding", "block"):
                        for b_cap in b_caps:
                            esc_runs: list[dict[str, Any]] = []
                            acc_f = []
                            corr_f = []
                            for i in range(len(sub_p)):
                                res = simulate_esc_path(
                                    sub_p[i], h, window_size=w_sz, max_batch_size=b_cap, mode=esc_mode, cluster_mode=cm, trace_latency_fn=lfn
                                )
                                esc_runs.append(res)
                                ser = res["serial"]
                                ref_i = refs[i] if refs is not None else None
                                acc_f.append(bool(ser["accepted"]))
                                corr_f.append(_grade_submission(sub_p[i], ser["k_used"], ser["accepted"], ser["canonical_answer"], ref=ref_i, cluster_mode=cm))
                            replay_rows.append(
                                _summarize_external_runs(
                                    algo=f"ESC_{esc_mode}",
                                    param_label=f"w={w_sz}",
                                    pool_name=f"{pname}_H{h}",
                                    horizon=h,
                                    b_cap=b_cap,
                                    gids=gids,
                                    runs=esc_runs,
                                    acc_flags=acc_f,
                                    corr_flags=corr_f,
                                    arm_keys=("serial", "fixed_batch", "protocol_safe_static", "bstar"),
                                )
                            )

            # 2D. ReASC (allow_k1=True native vs allow_k1=False LTT)
            for allow_k1, algo_nm in ((True, "ReASC_native_k1"), (False, "ReASC_LTT")):
                for b_cap in b_caps:
                    reas_runs: list[dict[str, Any]] = []
                    acc_f = []
                    corr_f = []
                    for i in range(len(sub_p)):
                        res = simulate_reas_path(
                            sub_p[i], sub_s[i], h, allow_k1=allow_k1, max_batch_size=b_cap, cluster_mode=cm, trace_latency_fn=lfn
                        )
                        reas_runs.append(res)
                        ser = res["serial"]
                        ref_i = refs[i] if refs is not None else None
                        acc_f.append(bool(ser["accepted"]))
                        corr_f.append(_grade_submission(sub_p[i], ser["k_used"], ser["accepted"], ser["canonical_answer"], ref=ref_i, cluster_mode=cm))
                    replay_rows.append(
                        _summarize_external_runs(
                            algo=algo_nm,
                            param_label="k1=0.90,reas=0.72" if allow_k1 else "reas=0.72",
                            pool_name=f"{pname}_H{h}",
                            horizon=h,
                            b_cap=b_cap,
                            gids=gids,
                            runs=reas_runs,
                            acc_flags=acc_f,
                            corr_flags=corr_f,
                            arm_keys=("serial", "fixed_batch", "protocol_safe_static", "level1b_leader_only", "bstar"),
                        )
                    )

            # 2E. Empirical ClusterMean boundary check on continuous PRM pools
            if "PRM" in pname or "Verif" in pname or pname in ("Pilot300", "DevMath711_padapt"):
                cm_res = _eval_reas_cluster_mean_empirical(sub_p, sub_s, h, b_caps[-1], cm)
                cm_res["pool"] = f"{pname}_H{h}"
                cluster_mean_emp_audits.append(cm_res)

        print(f"[Stage2] Finished {pname} ({time.perf_counter() - t0:.1f}s)", flush=True)

    oracle_doc = {
        "schema_version": "wp21_stage2_oracle_and_boundaries_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "votelock_oracle": vl_ora,
        "f2r_esc_oracle": f2r_ora,
        "reas_oracle": reas_ora,
        "non_monotonicity_boundaries": bnd_audit,
        "empirical_cluster_mean_audits": cluster_mean_emp_audits,
    }
    _write_json_atomic(OUT_DIR / "stage2_oracle_and_boundaries.json", oracle_doc)

    cols = list(replay_rows[0].keys())
    _write_tsv_atomic(OUT_DIR / "stage2_external_replay.tsv", replay_rows, cols)

    vl_h32 = [r for r in replay_rows if r["algorithm"] == "Exact_VoteLock" and r["horizon"] == 32 and r["B"] == 8]
    summary = {
        "schema_version": "wp21_stage2_summary_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_replay_rows": len(replay_rows),
        "safe_overshoot_violations_total": sum(int(r["safe_overshoot_violations"]) for r in replay_rows),
        "oracles_all_zero_mismatch": (
            vl_ora["oracle_mismatches"] == 0
            and vl_ora["tightness_witness_failures"] == 0
            and f2r_ora["oracle_mismatches"] == 0
            and reas_ora["oracle_mismatches"] == 0
        ),
        "votelock_h32_b8_highlights": vl_h32,
        "empirical_cluster_mean_single_leader_overshoots_total": sum(
            int(x["single_leader_overshoot_problems"]) for x in cluster_mean_emp_audits
        ),
        "empirical_cluster_mean_multi_exact_overshoots_total": sum(
            int(x["multi_candidate_exact_overshoot_problems"]) for x in cluster_mean_emp_audits
        ),
    }
    _write_json_atomic(OUT_DIR / "stage2_summary.json", summary)
    print(f"[Stage2] ALL DONE in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
