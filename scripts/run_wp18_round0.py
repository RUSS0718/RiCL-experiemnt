"""WP-18 Round 0: Offline Mechanism Diagnostics, p_zs vs p_adapt, and Statistical Verification.

Strictly offline (0 API / 0 GPU). Reuses WP-16 / WP-17 cached diagnostic cohorts and
B3+D3 suffix resampling logs while strictly protecting ``results/track2-frozen200/`` and
keeping WP-17 Stage 2 / T9 blind sets strictly excluded from any fitting or selection
(read-only GID/fingerprint inclusion in the 18.0 deduplication blocklist ONLY).

Outputs under ``results/pact_wp18/round0/``:
  - ``wp18_round0_report.json``
  - ``WP18_ROUND0_DIAGNOSTIC_REPORT.md``
  - ``fig0_wp18_round0_mechanism.png``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.datasets.manifest import normalize_problem, problem_fingerprint
from scripts.run_pact_stage0_redteam import _split_group_ids_50_50
from scripts.run_pact_wp16_suite import (
    MATH_SOURCE_COHORTS,
    SOURCE_COHORTS,
    _git_head,
    _load_problem_texts_and_fps,
)
from scripts.run_wp17_live_b3d3_resample import load_b3d3_targets_and_cache
from scripts.wp16_evaluators import calibrate_and_eval_arm, evaluate_5arm_paths
from scripts.wp16_experiments import _clipped_sfn, _extract_paths_and_gids
from scripts.wp17_common import (
    RESULTS_ROOT,
    WP17_OUT_ROOT,
    count_remaining_omni_math_candidates,
    load_all_diagnostic_cohorts,
    load_jsonl,
)
from scripts.wp18_core import (
    CAUSAL_NUMERIC_FEATURE_KEYS,
    DEFAULT_DIAG_TAU,
    DEPLOY_REF_TAU,
    HIST_REF_TAU,
    WP18_OUT_ROOT,
    clip01,
    evaluate_sfg_for_path,
    exact_binomial_cert_pass_prob,
    fixed40_taus,
    paired_binary_score_ci,
    stratified_paired_interaction_bootstrap,
    summarize_sfg_records,
)

ROUND0_DIR = WP18_OUT_ROOT / "round0"
LEGACY_DATA_DIR = Path(r"D:\project\RiCL_experiment\data")
STAGE2_DATA_DIR = WP17_OUT_ROOT / "stage2_datasets"
B3D3_TRACES_PATH = WP17_OUT_ROOT / "live_b3d3_resample" / "suffix_traces.jsonl"
B3D3_SCORES_PATH = WP17_OUT_ROOT / "live_b3d3_resample" / "suffix_scores.jsonl"

MATH_PZS_COHORTS: tuple[str, ...] = (
    "Hard-201",
    "frozen200",
    "fresh2025",
    "BlindDeepMath-100",
    "Blind2026-90",
    "P1_Blind120",
)


def _record_problem_row(row: dict[str, Any], gids: set[str], fps: set[str]) -> None:
    gid = str(row.get("question_group_id") or "").strip()
    if gid:
        gids.add(gid)
    txt = str(row.get("problem") or row.get("question") or "").strip()
    if txt:
        norm = normalize_problem(txt)
        if norm:
            fps.add(problem_fingerprint(norm))


def module_1_dedup_inventory(cohorts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Module 1 (18.0): Build read-only dedup blocklist across WP-16, WP-17 T9, and legacy training/pilot pools."""
    _, fps_by_cohort, _ = _load_problem_texts_and_fps()

    wp16_gids: set[str] = set()
    wp16_fps: set[str] = set()
    for cname in SOURCE_COHORTS:
        ds = cohorts[cname]
        for pid in ds["pids"]:
            wp16_gids.add(str(ds["fam_a"][pid][0]["question_group_id"]))
        wp16_fps.update(fps_by_cohort.get(cname, {}).values())

    stage2_gids: set[str] = set()
    stage2_fps: set[str] = set()
    stage2_counts: dict[str, int] = {}
    if STAGE2_DATA_DIR.is_dir():
        for pfile in sorted(STAGE2_DATA_DIR.glob("*/problems.jsonl")):
            rows = load_jsonl(pfile)
            stage2_counts[pfile.parent.name] = len(rows)
            for r in rows:
                _record_problem_row(r, stage2_gids, stage2_fps)

    legacy_gids: set[str] = set()
    legacy_fps: set[str] = set()
    legacy_counts: dict[str, int] = {}
    legacy_dirs = (
        "track1-dev30",
        "track1-dev30-v2",
        "track2-frozen200",
        "track3-hard310",
        "track3-pilot50-hard",
        "track3-pilot80",
    )
    for dname in legacy_dirs:
        pfile = LEGACY_DATA_DIR / dname / "problems.jsonl"
        if pfile.is_file():
            rows = load_jsonl(pfile)
            legacy_counts[dname] = len(rows)
            for r in rows:
                _record_problem_row(r, legacy_gids, legacy_fps)

    # Also protect ProcessBench and MATH-500 snapshots if tracked in legacy inventory.
    extra_sources_counts: dict[str, Any] = {}
    all_used_gids = wp16_gids | stage2_gids | legacy_gids
    all_used_fps = wp16_fps | stage2_fps | legacy_fps

    omni_after_wp17 = count_remaining_omni_math_candidates(wp16_fps | stage2_fps, wp16_gids | stage2_gids)
    omni_after_all = count_remaining_omni_math_candidates(all_used_fps, all_used_gids)

    src_dir = LEGACY_DATA_DIR / "track1-sources"
    if src_dir.is_dir():
        try:
            import pyarrow.parquet as pq

            for pq_path in sorted(src_dir.glob("*.parquet")):
                tbl = pq.read_table(pq_path)
                cols = tbl.column_names
                raw_rows = tbl.to_pylist()
                clean_rem = 0
                seen_local: set[str] = set()
                for rec in raw_rows:
                    q = str(rec.get("problem") or rec.get("question") or "").strip()
                    if not q:
                        continue
                    fp = problem_fingerprint(normalize_problem(q))
                    gid = str(rec.get("question_group_id") or "").strip()
                    if fp in all_used_fps or fp in seen_local or (gid and gid in all_used_gids):
                        continue
                    seen_local.add(fp)
                    clean_rem += 1
                extra_sources_counts[pq_path.name] = {
                    "rows": len(raw_rows),
                    "disjoint_nonempty": clean_rem,
                    "columns": cols[:8],
                }
        except Exception as exc:  # noqa: BLE001
            extra_sources_counts["parquet_error"] = f"{type(exc).__name__}:{exc}"

    math500_path = LEGACY_DATA_DIR / "snapshots" / "math500-test.json"
    if math500_path.is_file():
        m5 = json.loads(math500_path.read_text(encoding="utf-8"))
        recs = m5.get("records", m5 if isinstance(m5, list) else [])
        clean_m5 = 0
        for rec in recs:
            q = str(rec.get("problem") or "").strip()
            if not q:
                continue
            fp = problem_fingerprint(normalize_problem(q))
            gid = str(rec.get("question_group_id") or "").strip()
            if fp not in all_used_fps and not (gid and gid in all_used_gids):
                clean_m5 += 1
        extra_sources_counts["math500-test.json"] = {"rows": len(recs), "disjoint_nonempty": clean_m5}

    # Capacity vs Issue #84 demand
    omni_rem = int(omni_after_all.get("remaining_clean_disjoint_total", 0))
    wp18_max_need = 400 + 2400  # up to 400 dev + up to 2,400 heldout+enrich
    wp19_main_need = 1400 + 1600  # 1,400 cal + 1,600 eval
    total_need_max = wp18_max_need + wp19_main_need

    return {
        "blocklist_counts": {
            "wp16_8cohorts_gids": len(wp16_gids),
            "wp16_8cohorts_fps": len(wp16_fps),
            "wp17_stage2_gids": len(stage2_gids),
            "wp17_stage2_fps": len(stage2_fps),
            "wp17_stage2_by_cohort": stage2_counts,
            "legacy_gids": len(legacy_gids),
            "legacy_fps": len(legacy_fps),
            "legacy_by_dir": legacy_counts,
            "combined_unique_gids": len(all_used_gids),
            "combined_unique_fps": len(all_used_fps),
        },
        "omni_math_after_wp17_only": omni_after_wp17,
        "omni_math_after_full_blocklist": omni_after_all,
        "local_auxiliary_sources": extra_sources_counts,
        "capacity_gap_analysis": {
            "omni_remaining_clean": omni_rem,
            "wp18_needed_range": [1200, wp18_max_need],
            "wp19_main_needed": wp19_main_need,
            "combined_needed_range": [1200 + wp19_main_need, total_need_max],
            "omni_shortfall_at_full_scale": max(0, total_need_max - omni_rem),
            "needs_external_math_source_expansion": omni_rem < total_need_max,
        },
    }


def _evaluate_cohort_sfg(
    ds: dict[str, Any],
    wmap_name: str,
    *,
    k: int,
    horizon: int,
    tau: float,
    m: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    paths, gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=horizon // 2)
    sfn = _clipped_sfn(ds["wmaps"][wmap_name])
    scores_list = [[clip01(sfn(t)) for t in seq[:horizon]] for seq in paths]

    # Exact-Stop cross-check on 2->4->6->8 for k=4 (or 2->4->8 for k=2)
    ckpts = (2, 4, 6, 8) if k == 4 else (2, 4, 8)
    es = evaluate_5arm_paths(
        paths,
        sfn,
        ckpts,
        np.asarray([tau], dtype=np.float64),
        m=m,
        het_tier1_agree=True,
        assert_exact=True,
    )
    es_audit = es["audit"]
    exact_stop_mismatches = (
        int(es_audit["exact_acc_mismatch"])
        + int(es_audit["exact_ans_mismatch"])
        + int(es_audit["exact_corr_mismatch"])
        + int(es_audit["pact_pruned_vs_unpruned_mismatch"])
    )

    records: list[dict[str, Any]] = []
    id_viol = 0
    unr_viol = 0
    lo_viol = 0
    l1_viol = 0
    for idx, (pid, gid, seq, sc) in enumerate(zip(ds["pids"], gids, paths, scores_list, strict=True)):
        rec = evaluate_sfg_for_path(seq, sc, k=k, horizon=horizon, tau=tau, m=m, assert_identities=True)
        rec["problem_id"] = str(pid)
        rec["question_group_id"] = str(gid)
        rec["source_cohort"] = str(ds.get("source_cohort", {}).get(pid, ""))
        rec["row_idx"] = idx
        chk = rec["checks"]
        if not chk["identity_ok"]:
            id_viol += 1
        if not chk["unreachable_ok"]:
            unr_viol += 1
        if not chk["leader_only_ok"]:
            lo_viol += 1
        if not chk["lemma1_ok"]:
            l1_viol += 1
        records.append(rec)

    summary = summarize_sfg_records(records)
    summary["violations"] = {
        "exact_stop_mismatches": exact_stop_mismatches,
        "identity_violations": id_viol,
        "unreachable_violations": unr_viol,
        "leader_only_fg_mismatches": lo_viol,
        "lemma1_violations": l1_viol,
    }
    return records, summary


def module_2_sfg_theory_audit(cohorts: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Module 2 (18.1): Audit SFG telescoping identity, partition rates, and retention across all 1,109 items."""
    primary_k4: dict[str, Any] = {}
    secondary_k2: dict[str, Any] = {}
    pooled_records_by_tau: dict[str, list[dict[str, Any]]] = {}

    tot_viol = collections.Counter()

    targets = [*SOURCE_COHORTS, "Pooled-Math-911"]
    for cname in targets:
        ds = cohorts[cname]
        primary_k4[cname] = {}
        for tau in (DEFAULT_DIAG_TAU, DEPLOY_REF_TAU, HIST_REF_TAU):
            tkey = f"{tau:.4f}".rstrip("0").rstrip(".")
            recs, summ = _evaluate_cohort_sfg(ds, "p_adapt", k=4, horizon=8, tau=tau, m=1.0)
            primary_k4[cname][tkey] = summ
            if cname in SOURCE_COHORTS:
                for vk, vv in summ["violations"].items():
                    tot_viol[vk] += int(vv)
            if cname == "Pooled-Math-911":
                pooled_records_by_tau[tkey] = recs

        secondary_k2[cname] = {}
        for tau in (DEFAULT_DIAG_TAU, HIST_REF_TAU):
            tkey = f"{tau:.4f}".rstrip("0").rstrip(".")
            _, summ_k2 = _evaluate_cohort_sfg(ds, "p_adapt", k=2, horizon=8, tau=tau, m=1.0)
            secondary_k2[cname][tkey] = summ_k2
            if cname in SOURCE_COHORTS:
                for vk, vv in summ_k2["violations"].items():
                    tot_viol[vk] += int(vv)

    return {
        "total_source_problems_audited": sum(len(cohorts[c]["pids"]) for c in SOURCE_COHORTS),
        "total_violations_all_source_runs": dict(tot_viol),
        "all_zero_violations": all(v == 0 for v in tot_viol.values()),
        "primary_k4_h8": primary_k4,
        "secondary_k2_h8": secondary_k2,
    }, pooled_records_by_tau


def _build_math_pzs_pool(cohorts: dict[str, dict[str, Any]], cohort_names: tuple[str, ...]) -> dict[str, Any]:
    """Pool cohorts that carry both p_adapt and p_zs."""
    pids: list[str] = []
    fam_a: dict[str, list[dict[str, Any]]] = {}
    fam_b: dict[str, list[dict[str, Any]]] = {}
    w_adapt: dict[str, float] = {}
    w_zs: dict[str, float] = {}
    src_tag: dict[str, str] = {}
    for cname in cohort_names:
        ds = cohorts[cname]
        wa = ds["wmaps"]["p_adapt"]
        wz = ds["wmaps"]["p_zs"]
        for p in ds["pids"]:
            npid = f"{cname}::{p}"
            pids.append(npid)
            src_tag[npid] = cname
            for f_src, f_dst in ((ds["fam_a"], fam_a), (ds["fam_b"], fam_b)):
                cloned = []
                for tr in f_src[p]:
                    tc = dict(tr)
                    otk = str(tc["trace_key"])
                    ntk = f"{cname}::{otk}"
                    tc["problem_id"] = npid
                    tc["question_group_id"] = f"{cname}::{tc['question_group_id']}"
                    tc["trace_key"] = ntk
                    if otk in wa:
                        w_adapt[ntk] = clip01(wa[otk])
                    if otk in wz:
                        w_zs[ntk] = clip01(wz[otk])
                    cloned.append(tc)
                f_dst[npid] = cloned
    return {
        "pids": pids,
        "fam_a": fam_a,
        "fam_b": fam_b,
        "wmaps": {"p_adapt": w_adapt, "p_zs": w_zs},
        "source_cohort": src_tag,
    }


def _eval_prm_cert_pair(ds: dict[str, Any], wmap_name: str) -> dict[str, Any]:
    paths, gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
    sfn = _clipped_sfn(ds["wmaps"][wmap_name])
    cal_gids, _ = _split_group_ids_50_50(gids)
    cal_set = set(cal_gids)
    cal_pos = np.asarray([i for i, g in enumerate(gids) if g in cal_set], dtype=np.int64)
    eval_pos = np.asarray([i for i, g in enumerate(gids) if g not in cal_set], dtype=np.int64)

    taus_k8 = np.asarray(fixed40_taus(horizon=8, m=1.0), dtype=np.float64)
    taus_k6 = np.asarray(fixed40_taus(horizon=6, m=1.0), dtype=np.float64)

    res8 = evaluate_5arm_paths(paths, sfn, (2, 4, 6, 8), taus_k8, m=1.0, het_tier1_agree=True, assert_exact=True)
    res6 = evaluate_5arm_paths(paths, sfn, (2, 4, 6), taus_k6, m=1.0, het_tier1_agree=True, assert_exact=True)

    full8_tok_cal = float(np.mean(res8["full_tok"][0, cal_pos]))
    cap65_cal = 0.65 * full8_tok_cal
    full8_tok_eval = float(np.mean(res8["full_tok"][0, eval_pos]))

    arms = {
        "Full_PACT_K8": (res8["pact_acc"], res8["pact_corr"], res8["pact_tok"], taus_k8),
        "ExactStop_K6": (res6["exact_acc"], res6["exact_corr"], res6["exact_tok"], taus_k6),
    }

    summary: dict[str, Any] = {
        "n_cal": len(cal_pos),
        "n_eval": len(eval_pos),
        "full_k8_cal_mean_tok": round(full8_tok_cal, 1),
        "budget_cap_065_cal_tok": round(cap65_cal, 1),
        "full_k8_eval_mean_tok": round(full8_tok_eval, 1),
        "arms": {},
    }
    for arm_name, (acc, corr, tok, grid) in arms.items():
        arm_out: dict[str, Any] = {}
        for btag, bcap in (("0.65x_K8", cap65_cal), ("unconstrained", None)):
            ev = calibrate_and_eval_arm(
                acc[:, cal_pos],
                corr[:, cal_pos],
                tok[:, cal_pos],
                acc[:, eval_pos],
                corr[:, eval_pos],
                tok[:, eval_pos],
                alphas=(0.10, 0.15),
                n_hypotheses=80,
                delta=0.10,
                budget_cap=bcap,
                free_uncertified=True,
            )
            arm_out[btag] = {}
            for a_val, r in ev.items():
                idx = int(r["chosen_idx"])
                arm_out[btag][f"alpha_{a_val:.2f}"] = {
                    "certified": bool(r["certified"]),
                    "tau": (float(grid[idx]) if idx >= 0 else None),
                    "cal_ucb": (round(float(r["cal_ucb"]), 4) if r["cal_ucb"] is not None else None),
                    "n_acc": int(r["n_acc"]),
                    "n_err": int(r["n_err"]),
                    "coverage_pct": round(100.0 * float(r["coverage"]), 2),
                    "c100": round(float(r["correct_per_100"]), 2),
                    "cond_risk_pct": (round(100.0 * float(r["conditional_risk"]), 2) if r["conditional_risk"] is not None else None),
                    "eval_mean_tok": round(float(r["mean_tok"]), 1),
                    "eval_tok_ratio_vs_k8": round(float(r["mean_tok"]) / max(1.0, full8_tok_eval), 4),
                }
        summary["arms"][arm_name] = arm_out
    return summary


def module_3_pzs_vs_padapt(cohorts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Module 3: Head-to-head comparison of zero-shot p_zs vs fine-tuned p_adapt."""
    pools = {
        "Math_With_Pzs_771": _build_math_pzs_pool(cohorts, MATH_PZS_COHORTS),
        "DevMath_With_Pzs_571": _build_math_pzs_pool(cohorts, tuple(c for c in MATH_PZS_COHORTS if c != "frozen200")),
        "GPQA-Diamond": cohorts["GPQA-Diamond"],
    }
    out: dict[str, Any] = {}
    for pname, ds in pools.items():
        out[pname] = {}
        for wname in ("p_adapt", "p_zs"):
            _, sfg_040 = _evaluate_cohort_sfg(ds, wname, k=4, horizon=8, tau=DEFAULT_DIAG_TAU, m=1.0)
            _, sfg_6368 = _evaluate_cohort_sfg(ds, wname, k=4, horizon=8, tau=HIST_REF_TAU, m=1.0)
            cert_res = _eval_prm_cert_pair(ds, wname)
            out[pname][wname] = {
                "mechanism_tau_0.40": sfg_040,
                "mechanism_tau_0.6368": sfg_6368,
                "certification": cert_res,
            }
    return out


def module_4_b3d3_independent_suffixes() -> dict[str, Any]:
    """Module 4: Evaluate S/F/G across cached (rep0) and independent live suffixes (rep1, rep2) on 42 B3+D3 targets."""
    bundle = load_b3d3_targets_and_cache()
    fresh_traces = load_jsonl(B3D3_TRACES_PATH)
    fresh_scores = load_jsonl(B3D3_SCORES_PATH)

    sc_uid = {
        str(sr["trace_key"]): (0.0 if sr.get("skipped") else clip01(sr.get("ep1_prob", 0.0)))
        for sr in fresh_scores
    }
    tr_by_key = {
        (str(tr["cohort_name"]), str(tr["problem_id"]), int(tr["rep_idx"]), str(tr["side"]), int(tr["sample_idx"])): tr
        for tr in fresh_traces
    }

    targets: list[tuple[str, str]] = bundle["targets"]
    b3_set: set[tuple[str, str]] = bundle["b3_set"]
    rep_records: dict[float, dict[int, list[dict[str, Any]]]] = {
        DEFAULT_DIAG_TAU: {0: [], 1: [], 2: []},
        HIST_REF_TAU: {0: [], 1: [], 2: []},
    }
    viol = collections.Counter()

    for coh, pid in targets:
        pref = bundle["cached_prefix"][(coh, pid)]
        sc_cache = bundle["cached_scores"][(coh, pid)]
        pref_ws = [sc_cache["deepseek|0"], sc_cache["qwen3_8|0"], sc_cache["deepseek|1"], sc_cache["qwen3_8|1"]]
        suf0 = bundle["cached_suf0"][(coh, pid)]
        suf0_ws = [sc_cache["deepseek|2"], sc_cache["qwen3_8|2"], sc_cache["deepseek|3"], sc_cache["qwen3_8|3"]]

        rep_paths: dict[int, tuple[list[dict[str, Any]], list[float]]] = {
            0: ([*pref, *suf0], [*pref_ws, *suf0_ws]),
        }
        for r_idx in (1, 2):
            suf_r: list[dict[str, Any]] = []
            suf_ws_r: list[float] = []
            ok_rep = True
            for si in (2, 3):
                for side in ("deepseek", "qwen3_8"):
                    t_item = tr_by_key.get((coh, pid, r_idx, side, si))
                    if t_item is None:
                        ok_rep = False
                        break
                    uid = f"{coh}|{pid}|r{r_idx}|{side}|{si}"
                    suf_r.append(t_item)
                    suf_ws_r.append(0.0 if t_item.get("is_length_truncated") or t_item.get("skip_prm") else sc_uid.get(uid, 0.0))
                if not ok_rep:
                    break
            if ok_rep and len(suf_r) == 4:
                rep_paths[r_idx] = ([*pref, *suf_r], [*pref_ws, *suf_ws_r])

        for tau in (DEFAULT_DIAG_TAU, HIST_REF_TAU):
            for r_idx, (seq_r, ws_r) in rep_paths.items():
                rec = evaluate_sfg_for_path(seq_r, ws_r, k=4, horizon=8, tau=tau, m=1.0, assert_identities=True)
                rec["cohort"] = coh
                rec["problem_id"] = pid
                rec["is_b3_boundary"] = (coh, pid) in b3_set
                rec["rep_idx"] = r_idx
                for vk, vv in rec["checks"].items():
                    if not vv:
                        viol[vk] += 1
                rep_records[tau][r_idx].append(rec)

    out: dict[str, Any] = {
        "n_targets": len(targets),
        "n_b3_boundary": len(b3_set),
        "violations": dict(viol),
        "by_tau": {},
    }
    for tau in (DEFAULT_DIAG_TAU, HIST_REF_TAU):
        tkey = f"{tau:.4f}".rstrip("0").rstrip(".")
        tau_doc: dict[str, Any] = {}
        for r_idx in (0, 1, 2):
            recs = rep_records[tau][r_idx]
            b3_recs = [r for r in recs if r["is_b3_boundary"]]
            tau_doc[f"rep{r_idx}"] = {
                "all_42": summarize_sfg_records(recs),
                "b3_boundary_30": summarize_sfg_records(b3_recs),
            }
        # Agreement between rep1 and rep2 on J and on all 42
        r1_map = {(r["cohort"], r["problem_id"]): r for r in rep_records[tau][1]}
        r2_map = {(r["cohort"], r["problem_id"]): r for r in rep_records[tau][2]}
        common = sorted(set(r1_map) & set(r2_map))
        y_g_agree = sum(1 for k in common if r1_map[k]["y_g"] == r2_map[k]["y_g"])
        y_f_agree = sum(1 for k in common if r1_map[k]["y_f"] == r2_map[k]["y_f"])
        tau_doc["rep1_vs_rep2_consistency"] = {
            "n_common": len(common),
            "y_g_agreement_pct": round(100.0 * y_g_agree / max(1, len(common)), 2),
            "y_f_agreement_pct": round(100.0 * y_f_agree / max(1, len(common)), 2),
        }
        out["by_tau"][tkey] = tau_doc
    return out


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(s, method="average")
    sum_pos = float(np.sum(ranks[y == 1]))
    u = sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _fit_l2_logreg(x_train: np.ndarray, y_train: np.ndarray, *, l2_reg: float = 1.0) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit L2 logistic regression with fold-internal standardization (intercept unpenalized)."""
    mu = np.mean(x_train, axis=0)
    sd = np.std(x_train, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    xz = (x_train - mu) / sd
    n, d = xz.shape
    y = np.asarray(y_train, dtype=np.float64)

    def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        logits = xz @ w + b
        loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
        reg_term = 0.5 * (l2_reg / max(1, n)) * float(np.sum(w * w))
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))
        diff = (probs - y) / max(1, n)
        grad_w = xz.T @ diff + (l2_reg / max(1, n)) * w
        grad_b = float(np.sum(diff))
        grad = np.concatenate([grad_w, np.asarray([grad_b])])
        return loss + reg_term, grad

    res = minimize(_obj, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    return res.x[:d], float(res.x[d]), mu, sd


def _predict_l2_logreg(x_val: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    xz = (x_val - mu) / sd
    logits = xz @ w + b
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))


def _oof_logreg_scores(
    records: list[dict[str, Any]],
    feature_keys: tuple[str, ...],
    target_vec: np.ndarray,
    *,
    n_folds: int = 5,
    l2_reg: float = 2.0,
) -> np.ndarray:
    """Deterministic question_group_id-grouped 5-fold OOF predicted probabilities."""
    x_mat = np.asarray([[float(r["features"][k]) for k in feature_keys] for r in records], dtype=np.float64)
    gids = [str(r["question_group_id"]) for r in records]
    uniq_gids = sorted(set(gids), key=lambda g: hashlib.sha256(g.encode("utf-8")).hexdigest())
    fold_of_gid = {g: idx % n_folds for idx, g in enumerate(uniq_gids)}
    folds = np.asarray([fold_of_gid[g] for g in gids], dtype=np.int64)

    oof = np.full(len(records), float(np.mean(target_vec)), dtype=np.float64)
    for f_id in range(n_folds):
        tr_mask = folds != f_id
        va_mask = folds == f_id
        if not np.any(va_mask):
            continue
        y_tr = target_vec[tr_mask]
        if len(np.unique(y_tr)) < 2:
            oof[va_mask] = float(np.mean(y_tr))
            continue
        w, b, mu, sd = _fit_l2_logreg(x_mat[tr_mask], y_tr, l2_reg=l2_reg)
        oof[va_mask] = _predict_l2_logreg(x_mat[va_mask], w, b, mu, sd)
    return oof


def _eval_split_and_proxy_v(
    records: list[dict[str, Any]],
    priority_scores: np.ndarray,
    *,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Split J into H (top half of priority_scores) and L (bottom half), evaluate G stats and TPR/FPR grid."""
    n = len(records)
    if n < 10:
        return {"n_J": n, "status": "too_few_samples"}

    # Deterministic tie-break using question_group_id hash before taking median cutpoint
    order = sorted(
        range(n),
        key=lambda i: (-float(priority_scores[i]), hashlib.sha256(records[i]["question_group_id"].encode("utf-8")).hexdigest()),
    )
    half = n // 2
    h_idx = order[:half]
    l_idx = order[half:]

    def _group_stats(idxs: list[int]) -> dict[str, Any]:
        sub = [records[i] for i in idxs]
        m = len(sub)
        yg = sum(r["y_g"] for r in sub)
        wg = sum(r["w_g"] for r in sub)
        yf = sum(r["y_f"] for r in sub)
        oc = sum(int(r["orig_leader_correct"]) for r in sub)
        return {
            "n": m,
            "orig_leader_correct_pct": round(100.0 * oc / m, 2),
            "g_c100": round(100.0 * yg / m, 2),
            "g_w100": round(100.0 * wg / m, 2),
            "f_c100": round(100.0 * yf / m, 2),
            "flip_gain_pp": round(100.0 * (yg - yf) / m, 2),
        }

    proxy_grid: list[dict[str, Any]] = []
    gids_h = [records[i]["question_group_id"] for i in h_idx]
    gids_l = [records[i]["question_group_id"] for i in l_idx]

    yg_h = np.asarray([float(records[i]["y_g"]) for i in h_idx], dtype=np.float64)
    wg_h = np.asarray([float(records[i]["w_g"]) for i in h_idx], dtype=np.float64)
    oc_h = np.asarray([1.0 if records[i]["orig_leader_correct"] else 0.0 for i in h_idx], dtype=np.float64)

    yg_l = np.asarray([float(records[i]["y_g"]) for i in l_idx], dtype=np.float64)
    wg_l = np.asarray([float(records[i]["w_g"]) for i in l_idx], dtype=np.float64)
    oc_l = np.asarray([1.0 if records[i]["orig_leader_correct"] else 0.0 for i in l_idx], dtype=np.float64)

    for tpr in (0.85, 0.90, 0.95):
        for fpr in (0.02, 0.05, 0.10, 0.15, 0.20):
            yv_h = oc_h * tpr
            wv_h = (1.0 - oc_h) * fpr
            yv_l = oc_l * tpr
            wv_l = (1.0 - oc_l) * fpr

            diff_h = yg_h - yv_h
            diff_l = yg_l - yv_l
            boot_i = stratified_paired_interaction_bootstrap(
                gids_h,
                diff_h,
                gids_l,
                diff_l,
                n_boot=2000,
                ci_level=0.90,
                seed=seed,
            )
            l_dc100 = 100.0 * float(np.mean(yv_l - yg_l))
            l_dw100 = 100.0 * float(np.mean(wv_l - wg_l))
            h_gv_dc100 = 100.0 * float(np.mean(diff_h))
            l_gv_dc100 = 100.0 * float(np.mean(diff_l))
            i_val = float(boot_i["I_pp"])
            ci_lo = float(boot_i["ci_lo_pp"])
            ci_hi = float(boot_i["ci_hi_pp"])
            pass_i = (i_val >= 5.0) and (ci_lo > 0.0)
            pass_l = (l_dc100 >= -2.0) and (l_dw100 <= 1.0)
            proxy_grid.append(
                {
                    "tpr_v": tpr,
                    "fpr_v": fpr,
                    "I_pp": round(i_val, 2),
                    "I_ci90_pp": [round(ci_lo, 2), round(ci_hi, 2)],
                    "H_mean_YG_minus_YV_pp": round(h_gv_dc100, 2),
                    "L_mean_YG_minus_YV_pp": round(l_gv_dc100, 2),
                    "L_YV_minus_YG_c100": round(l_dc100, 2),
                    "L_WV_minus_WG_c100": round(l_dw100, 2),
                    "H_WV_minus_WG_c100": round(100.0 * float(np.mean(wv_h - wg_h)), 2),
                    "passes_I_screen": pass_i,
                    "passes_L_subst_screen": pass_l,
                    "passes_both_screens": pass_i and pass_l,
                }
            )

    return {
        "n_J": n,
        "H_stats": _group_stats(h_idx),
        "L_stats": _group_stats(l_idx),
        "proxy_v_sensitivity_grid": proxy_grid,
    }


def _analyze_pool_predictability(records_all: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """Run 5-fold GID-grouped OOF causal prefix prediction on J subset."""
    j_recs = [r for r in records_all if r["in_J"]]
    if len(j_recs) < 20:
        return {"pool": label, "n_all": len(records_all), "n_J": len(j_recs), "status": "insufficient_J"}

    y_orig = np.asarray([1 if r["orig_leader_correct"] else 0 for r in j_recs], dtype=np.int64)
    y_flip = np.asarray([1 if r["dy_g_f"] == 1 else 0 for r in j_recs], dtype=np.int64)
    y_gain_s = np.asarray([1 if r["dy_g_s"] == 1 else 0 for r in j_recs], dtype=np.int64)

    p_orig_causal = _oof_logreg_scores(j_recs, CAUSAL_NUMERIC_FEATURE_KEYS, y_orig)
    p_orig_len = _oof_logreg_scores(j_recs, ("prefix_log_tok",), y_orig)

    p_flip_causal = _oof_logreg_scores(j_recs, CAUSAL_NUMERIC_FEATURE_KEYS, y_flip)
    p_flip_len = _oof_logreg_scores(j_recs, ("prefix_log_tok",), y_flip)

    p_gain_causal = _oof_logreg_scores(j_recs, CAUSAL_NUMERIC_FEATURE_KEYS, y_gain_s)

    # Rule A: Priority to recompute = 1 - P_oof(orig_leader_correct)  (low orig accuracy -> H)
    rule_anti_orig = _eval_split_and_proxy_v(j_recs, 1.0 - p_orig_causal, seed=20261214)
    # Rule B: Priority to recompute = P_oof(flip_gain)
    rule_flip = _eval_split_and_proxy_v(j_recs, p_flip_causal, seed=20261215)
    # Rule C: Joint heuristic priority = P_oof(flip_gain) - 0.5 * P_oof(orig_leader_correct)
    rule_joint = _eval_split_and_proxy_v(j_recs, p_flip_causal - 0.5 * p_orig_causal, seed=20261216)
    # Negative control: Length-only (longer prefix -> H, or lower P_len(orig) -> H)
    rule_len_only = _eval_split_and_proxy_v(j_recs, 1.0 - p_orig_len, seed=20261217)

    # Feature correlations with orig_leader_correct and flip_gain
    corrs: dict[str, dict[str, float]] = {}
    for fk in CAUSAL_NUMERIC_FEATURE_KEYS:
        vals = np.asarray([float(r["features"][fk]) for r in j_recs], dtype=np.float64)
        if np.std(vals) < 1e-12:
            c_orig = c_flip = 0.0
        else:
            c_orig = float(np.corrcoef(vals, y_orig)[0, 1]) if np.std(y_orig) > 0 else 0.0
            c_flip = float(np.corrcoef(vals, y_flip)[0, 1]) if np.std(y_flip) > 0 else 0.0
        corrs[fk] = {"r_orig_leader_correct": round(c_orig, 4), "r_flip_gain": round(c_flip, 4)}

    return {
        "pool": label,
        "n_all": len(records_all),
        "n_J": len(j_recs),
        "base_rates_in_J_pct": {
            "orig_leader_correct": round(100.0 * float(np.mean(y_orig)), 2),
            "flip_gain_dy_gf_eq_1": round(100.0 * float(np.mean(y_flip)), 2),
            "total_gain_dy_gs_eq_1": round(100.0 * float(np.mean(y_gain_s)), 2),
        },
        "oof_auroc": {
            "orig_leader_correct_causal_19f": round(_auroc(y_orig, p_orig_causal) or 0.5, 4),
            "orig_leader_correct_length_only": round(_auroc(y_orig, p_orig_len) or 0.5, 4),
            "flip_gain_causal_19f": round(_auroc(y_flip, p_flip_causal) or 0.5, 4),
            "flip_gain_length_only": round(_auroc(y_flip, p_flip_len) or 0.5, 4),
            "total_gain_causal_19f": round(_auroc(y_gain_s, p_gain_causal) or 0.5, 4),
        },
        "feature_correlations_in_J": corrs,
        "rules": {
            "A_anti_orig_correct": rule_anti_orig,
            "B_flip_gain_score": rule_flip,
            "C_joint_priority": rule_joint,
            "neg_ctrl_length_only": rule_len_only,
        },
    }


def module_5_prefix_predictability(cohorts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Module 5 (18.2): Run strictly non-leaking OOF causal prefix prediction on compliant dev pools."""
    dev_math_names = tuple(c for c in MATH_SOURCE_COHORTS if c != "frozen200")
    dev_recs_040: list[dict[str, Any]] = []
    dev_recs_055: list[dict[str, Any]] = []
    all_recs_040: list[dict[str, Any]] = []
    all_recs_055: list[dict[str, Any]] = []

    for cname in MATH_SOURCE_COHORTS:
        ds = cohorts[cname]
        r040, _ = _evaluate_cohort_sfg(ds, "p_adapt", k=4, horizon=8, tau=DEFAULT_DIAG_TAU, m=1.0)
        r055, _ = _evaluate_cohort_sfg(ds, "p_adapt", k=4, horizon=8, tau=DEPLOY_REF_TAU, m=1.0)
        # Prefix cohort to question_group_id so pooled OOF grouping stays unambiguous
        for rec in r040:
            rec["question_group_id"] = f"{cname}::{rec['question_group_id']}"
        for rec in r055:
            rec["question_group_id"] = f"{cname}::{rec['question_group_id']}"
        all_recs_040.extend(r040)
        all_recs_055.extend(r055)
        if cname in dev_math_names:
            dev_recs_040.extend(r040)
            dev_recs_055.extend(r055)

    return {
        "DevMath_711_tau_0.40": _analyze_pool_predictability(dev_recs_040, "DevMath-711 (excl. frozen200) @ tau=0.40"),
        "DevMath_711_tau_0.55": _analyze_pool_predictability(dev_recs_055, "DevMath-711 (excl. frozen200) @ tau=0.55"),
        "PooledMath_911_ref_tau_0.40": _analyze_pool_predictability(all_recs_040, "Pooled-Math-911 (ref) @ tau=0.40"),
        "PooledMath_911_ref_tau_0.55": _analyze_pool_predictability(all_recs_055, "Pooled-Math-911 (ref) @ tau=0.55"),
    }


def module_6_statistical_validation() -> dict[str, Any]:
    """Module 6: Replicate §19.0 binomial pass tables and validate CI coverage via Monte Carlo."""
    # 1) §19.0 official benchmark replication
    sec19_checks = [
        {"name": "q46_r5_N900", "n_cal": 900, "q": 0.46, "r": 0.05, "expected_pct": 74.93},
        {"name": "q46_r5_N1200", "n_cal": 1200, "q": 0.46, "r": 0.05, "expected_pct": 90.83},
        {"name": "q46_r5_N1400", "n_cal": 1400, "q": 0.46, "r": 0.05, "expected_pct": 95.74},
        {"name": "q46_r6_N1400", "n_cal": 1400, "q": 0.46, "r": 0.06, "expected_pct": 71.86},
    ]
    max_abs_err = 0.0
    for item in sec19_checks:
        got_pct = 100.0 * exact_binomial_cert_pass_prob(item["n_cal"], item["q"], item["r"], alpha=0.10, delta=0.10, m_hyp=80)
        err = abs(round(got_pct, 2) - item["expected_pct"])
        item["computed_pct"] = round(got_pct, 4)
        item["abs_err_pp"] = round(got_pct - item["expected_pct"], 4)
        max_abs_err = max(max_abs_err, err)

    # 2) Monte Carlo coverage for Tango (1998) paired binary score 95% CI
    rng = np.random.default_rng(20261214)
    mc_tango: dict[str, Any] = {}
    for label, probs, n_obs in (
        ("asymmetric_N200", (0.60, 0.08, 0.04, 0.28), 200),
        ("symmetric_N400", (0.70, 0.05, 0.05, 0.20), 400),
    ):
        true_diff = probs[1] - probs[2]
        n_rep = 1000
        draws = rng.multinomial(n_obs, probs, size=n_rep)
        cov_cnt = 0
        widths: list[float] = []
        for n11, n10, n01, n00 in draws:
            ci = paired_binary_score_ci(int(n11), int(n10), int(n01), int(n00), alpha=0.05)
            if ci["ci_lo"] - 1e-12 <= true_diff <= ci["ci_hi"] + 1e-12:
                cov_cnt += 1
            widths.append((ci["ci_hi"] - ci["ci_lo"]) * 100.0)
        mc_tango[label] = {
            "n_rep": n_rep,
            "n_obs": n_obs,
            "true_diff_c100": round(100.0 * true_diff, 2),
            "empirical_95_coverage": round(cov_cnt / n_rep, 4),
            "mean_width_c100": round(float(np.mean(widths)), 2),
        }

    # 3) Monte Carlo coverage for stratified group interaction 90% bootstrap CI
    n_boot_reps = 400
    nh_mc, nl_mc = 200, 200
    gids_h = [f"H{i}" for i in range(nh_mc)]
    gids_l = [f"L{i}" for i in range(nl_mc)]
    true_mu_h, true_mu_l = 0.08, -0.02
    true_i_pp = (true_mu_h - true_mu_l) * 100.0
    p_h = np.asarray([0.20, 0.12, 0.68])  # +1, -1, 0
    p_l = np.asarray([0.08, 0.10, 0.82])
    vals = np.asarray([1.0, -1.0, 0.0])
    cov_i = 0
    for r_i in range(n_boot_reps):
        dh = rng.choice(vals, size=nh_mc, p=p_h)
        dl = rng.choice(vals, size=nl_mc, p=p_l)
        res_b = stratified_paired_interaction_bootstrap(
            gids_h,
            dh,
            gids_l,
            dl,
            n_boot=1000,
            ci_level=0.90,
            seed=50000 + r_i,
        )
        if float(res_b["ci_lo_pp"]) <= true_i_pp <= float(res_b["ci_hi_pp"]):
            cov_i += 1

    return {
        "sec19_0_checks": sec19_checks,
        "sec19_0_exact_match": max_abs_err <= 0.02,
        "tango_paired_95ci_mc": mc_tango,
        "stratified_interaction_90ci_mc": {
            "n_rep": n_boot_reps,
            "nh": nh_mc,
            "nl": nl_mc,
            "true_I_pp": round(true_i_pp, 2),
            "empirical_90_coverage": round(cov_i / n_boot_reps, 4),
        },
    }


def make_figure_round0(report: dict[str, Any]) -> Path:
    """Create 3-panel WP-18 Round 0 diagnostic figure."""
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.6), dpi=220)

    # Panel A: Prefix Partition Breakdown on Pooled-Math-911 across taus
    ax1 = axes[0]
    pm = report["module_2_sfg_theory_audit"]["primary_k4_h8"]["Pooled-Math-911"]
    tau_keys = ["0.4", "0.55", "0.6368"]
    tau_labels = ["τ=0.40\n(Diag)", "τ=0.55\n(Deploy)", "τ=0.6368\n(Hist)"]
    regions = [
        ("prefix_committed", "Prefix Committed (S)", "#009E73"),
        ("open_competition", "Open Competition (J-pool)", "#0072B2"),
        ("leader_only", "Leader-Only (F≡G)", "#E69F00"),
        ("unreachable", "Unreachable (Prune)", "#CC79A7"),
        ("no_valid_candidate", "No Valid Candidate", "#999999"),
    ]
    x1 = np.arange(len(tau_keys))
    bottom = np.zeros(len(tau_keys), dtype=np.float64)
    for rkey, rlabel, col in regions:
        vals = np.asarray([pm[tk]["regions"][rkey]["pct"] for tk in tau_keys], dtype=np.float64)
        ax1.bar(x1, vals, bottom=bottom, width=0.52, color=col, label=rlabel)
        bottom += vals
    ax1.set_xticks(x1)
    ax1.set_xticklabels(tau_labels, fontsize=9)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Share of Natural Math Stream (%)", fontsize=9.5)
    ax1.set_title("A. K=4 Prefix Partition (Pooled-Math-911)", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=7.3, loc="upper right", framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Mechanism Decomposition inside J (tau=0.40) across key cohorts
    ax2 = axes[1]
    show_cohorts = ["Pooled-Math-911", "Hard-201", "frozen200", "BlindDeepMath-100", "GPQA-Diamond"]
    short_names = ["Pooled\nMath-911", "Hard\n201", "frozen\n200", "DeepMath\n100", "GPQA\nDiamond"]
    k4_res = report["module_2_sfg_theory_audit"]["primary_k4_h8"]
    dy_fs = [k4_res[c]["0.4"]["J"]["dy_f_s_pp"] for c in show_cohorts]
    dy_gf = [k4_res[c]["0.4"]["J"]["dy_g_f_pp"] for c in show_cohorts]
    keep_pct = [k4_res[c]["0.4"]["J"]["newly_added_keep_orig_pct"] or 0.0 for c in show_cohorts]
    x2 = np.arange(len(show_cohorts))
    w = 0.28
    ax2.bar(x2 - w, dy_fs, width=w, color="#009E73", label="Retain Leader: Δ(F−S) (pp)")
    ax2.bar(x2, dy_gf, width=w, color="#0072B2", label="Switch Answer: Δ(G−F) (pp)")
    ax2.axhline(0.0, color="#333333", lw=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(short_names, fontsize=8.5)
    ax2.set_ylabel("Correct Submissions ΔC100 in J (pp)", fontsize=9.5)
    ax2.set_title("B. S→F→G Gains in J (τ=0.40, K4→K8)", fontsize=10.5, fontweight="bold")
    ax2_r = ax2.twinx()
    ax2_r.plot(x2 + w * 0.4, keep_pct, color="#D55E00", marker="o", lw=1.6, label="Keep-Orig Share of New Y (%)")
    ax2_r.axhline(50.0, color="#D55E00", ls="--", lw=0.9, alpha=0.7)
    ax2_r.set_ylim(0, 105)
    ax2_r.set_ylabel("Keep-Orig Share (%)", fontsize=8.8, color="#D55E00")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=7.0, loc="upper right", framealpha=0.9)
    ax2.grid(axis="y", alpha=0.25)

    # Panel C: Proxy V Sensitivity on DevMath-711 (Rule C Joint Priority)
    ax3 = axes[2]
    grid_rows = report["module_5_prefix_predictability"]["DevMath_711_tau_0.40"]["rules"]["C_joint_priority"]["proxy_v_sensitivity_grid"]
    tprs = sorted({r["tpr_v"] for r in grid_rows})
    fprs = sorted({r["fpr_v"] for r in grid_rows})
    mat_i = np.zeros((len(tprs), len(fprs)), dtype=np.float64)
    mat_dw = np.zeros((len(tprs), len(fprs)), dtype=np.float64)
    mat_dy = np.zeros((len(tprs), len(fprs)), dtype=np.float64)
    for row in grid_rows:
        ti = tprs.index(row["tpr_v"])
        fi = fprs.index(row["fpr_v"])
        mat_i[ti, fi] = row["I_pp"]
        mat_dw[ti, fi] = row["L_WV_minus_WG_c100"]
        mat_dy[ti, fi] = row["L_YV_minus_YG_c100"]

    im = ax3.imshow(mat_i, cmap="RdYlGn", aspect="auto", vmin=-5.0, vmax=15.0)
    ax3.set_xticks(range(len(fprs)))
    ax3.set_xticklabels([f"{round(f * 100)}%" for f in fprs], fontsize=8.5)
    ax3.set_yticks(range(len(tprs)))
    ax3.set_yticklabels([f"{round(t * 100)}%" for t in tprs], fontsize=8.5)
    ax3.set_xlabel("Verifier Blind Confirmation Rate FPR_V", fontsize=9)
    ax3.set_ylabel("Verifier Recall TPR_V", fontsize=9)
    ax3.set_title("C. DevMath-711 J: Proxy V Sensitivity (I / ΔW_L)", fontsize=10.2, fontweight="bold")
    for ti in range(len(tprs)):
        for fi in range(len(fprs)):
            ax3.text(
                fi,
                ti,
                f"I={mat_i[ti, fi]:+.1f}\nΔY={mat_dy[ti, fi]:+.1f}\nΔW={mat_dw[ti, fi]:+.1f}",
                ha="center",
                va="center",
                fontsize=6.8,
                color="#111111",
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04, label="I (pp)")

    fig.tight_layout()
    fig_path = ROUND0_DIR / "fig0_wp18_round0_mechanism.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    return fig_path


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render concise Markdown report for WP-18 Round 0."""
    m1 = report["module_1_dedup_inventory"]
    m2 = report["module_2_sfg_theory_audit"]
    m3 = report["module_3_pzs_vs_padapt"]
    m4 = report["module_4_b3d3_independent_suffixes"]
    m5 = report["module_5_prefix_predictability"]
    m6 = report["module_6_statistical_validation"]

    pm_040 = m2["primary_k4_h8"]["Pooled-Math-911"]["0.4"]
    pm_055 = m2["primary_k4_h8"]["Pooled-Math-911"]["0.55"]
    pm_6368 = m2["primary_k4_h8"]["Pooled-Math-911"]["0.6368"]
    omni_all = m1["omni_math_after_full_blocklist"]
    omni_bands = omni_all.get("by_difficulty_band", {})
    cap = m1["capacity_gap_analysis"]

    lines: list[str] = [
        "# WP-18 Round 0 · 历史轨迹机制诊断、p_zs 评估与统计实现审计报告",
        "",
        f"- **UTC 时间**：`{report['meta']['utc_timestamp']}` · **Git HEAD**：`{report['meta']['git_head']}`",
        f"- **审计规模**：Track 1 全量 `{m2['total_source_problems_audited']}` 题（8 源池）+ B3+D3 `{m4['n_targets']}` 题 × `3` 套后缀；`0` 新增生成、`0` GPU、`0` API",
        f"- **理论与统计门禁状态**：`all_zero_violations = {m2['all_zero_violations']}` · `sec19_0_exact_match = {m6['sec19_0_exact_match']}`",
        "",
        "## 1. 18.0 隔离去重与题库容量盘点",
        "",
        f"- **黑名单覆盖**：WP-16 8 源池（`{m1['blocklist_counts']['wp16_8cohorts_gids']}` GID） + WP-17 Stage 2（`{m1['blocklist_counts']['wp17_stage2_gids']}` GID，仅读问题与 ID 未读标签/轨迹） + 历史 pilot/微调集（含 `hard310`/`pilot80`/`pilot50`/`dev30` 共 `{m1['blocklist_counts']['legacy_gids']}` GID） → 合计独立 `{m1['blocklist_counts']['combined_unique_gids']}` GID / `{m1['blocklist_counts']['combined_unique_fps']}` 指纹。",
        f"- **本地 `Omni-MATH` 干净余量**：仅扣 WP-16+WP-17 余 `{m1['omni_math_after_wp17_only'].get('remaining_clean_disjoint_total')}` 题；完整扣除 `hard310` 与历史 pilot 后余 **`{omni_all.get('remaining_clean_disjoint_total')}`** 题（`<4.5: {omni_bands.get('<4.5', 0)}`, `4.5-5.5: {omni_bands.get('4.5-5.5', 0)}`, `5.5-6.5: {omni_bands.get('5.5-6.5', 0)}`, `>=6.5: {omni_bands.get('>=6.5', 0)}`）。",
        f"- **缺口结论**：WP-18 需求 `{cap['wp18_needed_range'][0]}–{cap['wp18_needed_range'][1]}` 题 + WP-19 主任务 `3,000` 题，**`needs_external_math_source_expansion = {cap['needs_external_math_source_expansion']}`**（高难 `5.5-6.5` 仅余 `{omni_bands.get('5.5-6.5', 0)}` 题，WP-18 必须扩充同判分协议开源数学题源，例如 `DeepMath-103K` / `Big-Math-RL-Verified` / `OlympiadBench`）。",
        "",
        "## 2. 18.1 理论恒等式、前缀分区与答案保留比例 (`Pooled-Math-911`, K4→K8)",
        "",
        f"- **四项理论零违例校验**：`{m2['total_violations_all_source_runs']}`（`Exact-Stop`、`Y_G−Y_S = (Y_F−Y_S)+(Y_G−Y_F)`、`unreachable` 零提交、`leader_only` `F≡G` 全部 **0 违例**）。",
        "",
        "| 门槛 `τ` | Prefix Committed (%) | Open Comp (%) | Leader-Only (%) | Unreachable (%) | `J` 占比 (`n/911`) | `J` 内原候选正确率 | `J` 内 `Δ(F−S)` | `J` 内 `Δ(G−F)` | `J` 新增正确保留原答案 (%) [95% Wilson] |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for lbl, blk in (("0.40 (Diag)", pm_040), ("0.55 (Deploy)", pm_055), ("0.6368 (Hist)", pm_6368)):
        reg = blk["regions"]
        j = blk["J"]
        wci = j.get("newly_added_keep_orig_wilson95_pct") or ["NA", "NA"]
        lines.append(
            f"| `{lbl}` | {reg['prefix_committed']['pct']:.2f}% | {reg['open_competition']['pct']:.2f}% | "
            f"{reg['leader_only']['pct']:.2f}% | {reg['unreachable']['pct']:.2f}% | "
            f"{blk['in_J_pct']:.2f}% (`{blk['in_J_n']}`) | {j['orig_leader_correct_pct']:.2f}% | "
            f"{j['dy_f_s_pp']:+.2f}pp | {j['dy_g_f_pp']:+.2f}pp | "
            f"**{j['newly_added_keep_orig_pct']}%** `[{wci[0]}%, {wci[1]}%]` (`{j['newly_added_keep_orig_n']}/{j['newly_added_correct_n']}`) |"
        )

    lines.extend([
        "",
        "### 各队列在 `τ_m = 0.40` 下的 `J` 人群分解",
        "",
        "| 队列 (`N`) | `J` 占比 (`n`) | `J` 原候选对 (%) | `J` `Δ(F−S)` (pp) | `J` `Δ(G−F)` (pp) | `J` `ΔW(G−S)` (pp) | 保留原答案比例 (`k/n`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cname in [*SOURCE_COHORTS, "Pooled-Math-911"]:
        blk = m2["primary_k4_h8"][cname]["0.4"]
        j = blk["J"]
        if j["n"] == 0:
            lines.append(f"| `{cname}` ({blk['n']}) | 0.00% (`0`) | - | - | - | - | - |")
            continue
        lines.append(
            f"| `{cname}` ({blk['n']}) | {blk['in_J_pct']:.2f}% (`{j['n']}`) | {j['orig_leader_correct_pct']:.2f}% | "
            f"{j['dy_f_s_pp']:+.2f} | {j['dy_g_f_pp']:+.2f} | {j['dw_g_s_pp']:+.2f} | "
            f"{j['newly_added_keep_orig_pct']}% (`{j['newly_added_keep_orig_n']}/{j['newly_added_correct_n']}`) |"
        )

    lines.extend(["", "## 3. `p_adapt` vs `p_zs`（零样本 Qwen2.5-Math-PRM-7B）对比", ""])
    lines.append("| 池 (`N_cal / N_eval`) | 评分器 | `J@0.40` 占比 | `0.65x α=0.10` Full-PACT C100 (风险%) | `0.65x α=0.10` K6 Exact C100 (风险%) | `0.65x α=0.15` Full-PACT / K6 C100 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for pname in ("Math_With_Pzs_771", "DevMath_With_Pzs_571", "GPQA-Diamond"):
        for wname in ("p_adapt", "p_zs"):
            sub = m3[pname][wname]
            cert = sub["certification"]
            fp_10 = cert["arms"]["Full_PACT_K8"]["0.65x_K8"]["alpha_0.10"]
            k6_10 = cert["arms"]["ExactStop_K6"]["0.65x_K8"]["alpha_0.10"]
            fp_15 = cert["arms"]["Full_PACT_K8"]["0.65x_K8"]["alpha_0.15"]
            k6_15 = cert["arms"]["ExactStop_K6"]["0.65x_K8"]["alpha_0.15"]
            lines.append(
                f"| `{pname}` ({cert['n_cal']}/{cert['n_eval']}) | `{wname}` | "
                f"{sub['mechanism_tau_0.40']['in_J_pct']:.2f}% | "
                f"{fp_10['c100']} ({fp_10['cond_risk_pct']}%) | "
                f"{k6_10['c100']} ({k6_10['cond_risk_pct']}%) | "
                f"{fp_15['c100']} / {k6_15['c100']} |"
            )

    lines.extend(["", "## 4. B3+D3 独立后缀验证（42 题 × 3 套后缀）", ""])
    for tkey in ("0.4", "0.6368"):
        td = m4["by_tau"][tkey]
        lines.append(f"- **`τ = {tkey}`** (`rep1 vs rep2` `Y_G` 一致率 `{td['rep1_vs_rep2_consistency']['y_g_agreement_pct']}%`):")
        for rkey in ("rep0", "rep1", "rep2"):
            a = td[rkey]["all_42"]["all"]
            j = td[rkey]["all_42"]["J"]
            lines.append(
                f"  - `{rkey}` 全42题: `S={a['s_c100']} -> F={a['f_c100']} -> G={a['g_c100']}` "
                f"(`Δ(F−S)={a['dy_f_s_pp']:+.2f}pp, Δ(G−F)={a['dy_g_f_pp']:+.2f}pp`) | "
                f"`J(n={j['n']})`: `Δ(F−S)={j.get('dy_f_s_pp', 0):+.2f}pp, Δ(G−F)={j.get('dy_g_f_pp', 0):+.2f}pp, keep={j.get('newly_added_keep_orig_pct')}%`"
            )

    dm = m5["DevMath_711_tau_0.40"]
    dm55 = m5["DevMath_711_tau_0.55"]
    lines.extend([
        "",
        "## 5. 18.2 合规开发池 (`DevMath-711`, 排除 `frozen200`) 前缀 OOF 可预测性与 Proxy `V` 敏感性",
        "",
        f"- **`τ_m = 0.40` (`n_J = {dm['n_J']}`)**：K≤4 因果特征 5-fold GID OOF AUROC 预测 `orig_leader_correct` = **`{dm['oof_auroc']['orig_leader_correct_causal_19f']}`**（vs 仅长度 `{dm['oof_auroc']['orig_leader_correct_length_only']}`），预测 `flip_gain` = **`{dm['oof_auroc']['flip_gain_causal_19f']}`**（vs 仅长度 `{dm['oof_auroc']['flip_gain_length_only']}`）。",
        f"- **`τ = 0.55` (`n_J = {dm55['n_J']}`)**：OOF AUROC `orig_leader_correct` = **`{dm55['oof_auroc']['orig_leader_correct_causal_19f']}`**（vs 仅长度 `{dm55['oof_auroc']['orig_leader_correct_length_only']}`），`flip_gain` = **`{dm55['oof_auroc']['flip_gain_causal_19f']}`**。",
        "",
        "### Proxy `V` 灵敏度矩阵（`DevMath-711 @ τ=0.40`, Rule C 联合得分中位数切分 H/L）",
        "",
        "| `TPR_V` | `FPR_V` (盲目确认错题率) | `I` (pp) `[90% CI]` | `L` 组 `ΔC100(V−G)` | `L` 组 `ΔW100(V−G)` | 通过 18.2 初筛 (`I≥5 & CI>0 & ΔY≥-2 & ΔW≤+1`) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for row in dm["rules"]["C_joint_priority"]["proxy_v_sensitivity_grid"]:
        if row["tpr_v"] in (0.90, 0.95):
            lines.append(
                f"| {row['tpr_v']:.2f} | {row['fpr_v']:.2f} | "
                f"{row['I_pp']:+.2f} `[{row['I_ci90_pp'][0]:+.2f}, {row['I_ci90_pp'][1]:+.2f}]` | "
                f"{row['L_YV_minus_YG_c100']:+.2f} | {row['L_WV_minus_WG_c100']:+.2f} | "
                f"**{row['passes_both_screens']}** |"
            )

    lines.extend(["", "## 6. 统计实现回归验证 (§19.0 + Monte Carlo 覆盖率)", ""])
    for chk in m6["sec19_0_checks"]:
        lines.append(
            f"- `§19.0 {chk['name']}`: 计算 **`{chk['computed_pct']:.2f}%`** vs 基准 `{chk['expected_pct']:.2f}%`（误差 `{chk['abs_err_pp']:+.4f}pp`）"
        )
    for lbl, mc in m6["tango_paired_95ci_mc"].items():
        lines.append(
            f"- `Tango 95% CI ({lbl})`: {mc['n_rep']} 次抽样经验覆盖率 **`{mc['empirical_95_coverage']:.4f}`**（平均宽度 `{mc['mean_width_c100']} C100`）"
        )
    si = m6["stratified_interaction_90ci_mc"]
    lines.append(
        f"- `分层组 Bootstrap 90% CI`: {si['n_rep']} 次抽样（`H={si['nh']}, L={si['nl']}`）经验覆盖率 **`{si['empirical_90_coverage']:.4f}`**"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.time()
    ROUND0_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()

    print("[wp18-round0] Running Module 1: 18.0 deduplication inventory...", flush=True)
    m1 = module_1_dedup_inventory(cohorts)

    print("[wp18-round0] Running Module 2: 18.1 SFG theory audit on 1,109 problems...", flush=True)
    m2, _ = module_2_sfg_theory_audit(cohorts)
    assert m2["all_zero_violations"], f"Violations found in Module 2: {m2['total_violations_all_source_runs']}"

    print("[wp18-round0] Running Module 3: p_zs vs p_adapt comparison...", flush=True)
    m3 = module_3_pzs_vs_padapt(cohorts)

    print("[wp18-round0] Running Module 4: B3+D3 independent suffix analysis...", flush=True)
    m4 = module_4_b3d3_independent_suffixes()
    assert all(v == 0 for v in m4["violations"].values()), f"Violations in Module 4: {m4['violations']}"

    print("[wp18-round0] Running Module 5: 18.2 prefix predictability & proxy V sensitivity...", flush=True)
    m5 = module_5_prefix_predictability(cohorts)

    print("[wp18-round0] Running Module 6: statistical regression & Monte Carlo coverage...", flush=True)
    m6 = module_6_statistical_validation()
    assert m6["sec19_0_exact_match"], f"§19.0 checks mismatch: {m6['sec19_0_checks']}"

    report: dict[str, Any] = {
        "meta": {
            "stage": "WP-18 Round 0",
            "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
            "git_head": _git_head(),
            "runtime_s": round(time.time() - t0, 2),
        },
        "module_1_dedup_inventory": m1,
        "module_2_sfg_theory_audit": m2,
        "module_3_pzs_vs_padapt": m3,
        "module_4_b3d3_independent_suffixes": m4,
        "module_5_prefix_predictability": m5,
        "module_6_statistical_validation": m6,
    }

    fig_path = make_figure_round0(report)
    report["meta"]["figure_path"] = str(fig_path.relative_to(RESULTS_ROOT.parent)).replace("\\", "/")

    json_path = ROUND0_DIR / "wp18_round0_report.json"
    md_path = ROUND0_DIR / "WP18_ROUND0_DIAGNOSTIC_REPORT.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"[wp18-round0] Done in {time.time() - t0:.2f}s -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
