"""WP-18 §18.2a Offline S/F/P/G Mechanism Decomposition, Funnel & Direction-A Reachability Audit.

Strictly offline (0 API / 0 GPU) and strictly read-only on historical baselines.
Reuses 18.0 unified v2_online clustering + symbolic v2 grading (with full Hard-201 refs).
Strictly separates overlapping cohorts (DevMath-711 vs Pooled-Math-911 vs frozen200 vs Round1_Clean73).

Outputs under ``results/pact_wp18/stage18_2_sfpg_offline/``:
  - ``stage18_2_sfpg_report.json``
  - ``STAGE18_2_SFPG_REPORT.md``
  - ``sfpg_per_problem_transitions.jsonl``
  - ``fig_18_2_sfpg_reachability.png``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_wp18_round1_dataset import ROUND1_DIR
from scripts.run_pact_wp16_suite import MATH_SOURCE_COHORTS, _git_head
from scripts.run_wp17_live_b3d3_resample import load_b3d3_targets_and_cache
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp17_stage2_eval import _cohort_to_paths_and_splits, _load_score_map
from scripts.run_wp18_18_0_grading_audit import _grade_seq_traces, _load_full_ref_map
from scripts.run_wp18_round0 import B3D3_SCORES_PATH, B3D3_TRACES_PATH
from scripts.run_wp18_round1_1_p0_audit import (
    AUDIT_OVERRIDES,
    BAD_REF_PIDS,
    INCOMPLETE_OR_AMBIG_PIDS,
)
from scripts.run_wp18_round1_collect import PRM_DIR as R1_PRM_DIR
from scripts.run_wp18_round1_collect import TRACES_PATH as R1_TRACES_PATH
from scripts.wp16_experiments import _clipped_sfn, _extract_paths_and_gids
from scripts.wp17_common import (
    WP17_OUT_ROOT,
    load_all_diagnostic_cohorts,
    load_jsonl,
    sha256_file,
    write_jsonl,
)
from scripts.wp18_core import (
    WP18_OUT_ROOT,
    clip01,
    evaluate_sfpg_for_path,
    summarize_sfpg_records,
)

OUT_DIR = WP18_OUT_ROOT / "stage18_2_sfpg_offline"
STAGE2_DATA_DIR = WP17_OUT_ROOT / "stage2_datasets"
STAGE2_TRACES_DIR = WP17_OUT_ROOT / "stage2_traces"


def _prepare_graded_math_pool(
    cohorts: dict[str, dict[str, Any]],
    cohort_names: tuple[str, ...],
    *,
    angle_mode: str = "strict",
) -> tuple[list[str], list[str], list[list[dict[str, Any]]], list[list[float]], list[str]]:
    """Load and grade math problems under 18.0 symbolic v2 without mixing overlapping cohorts."""
    pids: list[str] = []
    gids: list[str] = []
    paths: list[list[dict[str, Any]]] = []
    scores: list[list[float]] = []
    src_cohorts: list[str] = []

    for cname in cohort_names:
        ds = cohorts[cname]
        raw_paths, raw_gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        sfn = _clipped_sfn(ds["wmaps"]["p_adapt"])
        ref_map = _load_full_ref_map(cname)
        for pid, gid, seq in zip(ds["pids"], raw_gids, raw_paths, strict=True):
            pid_s = str(pid)
            seq8 = [dict(t) for t in seq[:8]]
            ws = [0.0 if (t.get("skip_prm") or is_truncated_trace(t)) else clip01(sfn(t)) for t in seq8]
            ref = seq8[0].get("reference_answer") or ref_map.get(pid_s)
            corr_v2, _, _ = _grade_seq_traces(pid_s, seq8, ref, angle_mode=angle_mode, audit_overrides=None)
            graded_seq = []
            for t, nc in zip(seq8, corr_v2, strict=True):
                nt = dict(t)
                nt["correct"] = bool(nc)
                graded_seq.append(nt)
            pids.append(pid_s)
            gids.append(str(gid))
            paths.append(graded_seq)
            scores.append(ws)
            src_cohorts.append(cname)
    return pids, gids, paths, scores, src_cohorts


def _load_round1_dev_pools(subset: str) -> tuple[list[str], list[str], list[list[dict[str, Any]]], list[list[float]], list[str]]:
    r1_probs = load_jsonl(ROUND1_DIR / "dataset" / "round1_dev80_problems.jsonl")
    r1_ak = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(ROUND1_DIR / "dataset" / "round1_dev80_answer_key.jsonl")}
    r1_traces = load_jsonl(R1_TRACES_PATH)
    r1_prm = {str(r["trace_key"]): float(r["ep1_prob"]) for r in load_jsonl(R1_PRM_DIR / "round1_stage2b_scores.jsonl")}
    by_pid: dict[str, dict[tuple[str, int], dict[str, Any]]] = collections.defaultdict(dict)
    for t in r1_traces:
        by_pid[str(t["problem_id"])][(str(t["side"]), int(t["sample_idx"]))] = t

    pids: list[str] = []
    gids: list[str] = []
    paths: list[list[dict[str, Any]]] = []
    scores: list[list[float]] = []
    srcs: list[str] = []
    for p in r1_probs:
        pid = str(p["problem_id"])
        if subset == "Clean_73" and (pid in INCOMPLETE_OR_AMBIG_PIDS or pid in BAD_REF_PIDS):
            continue
        if subset == "SelfContained_76" and pid in INCOMPLETE_OR_AMBIG_PIDS:
            continue
        d = by_pid[pid]
        seq = [
            d[("glm53", 0)],
            d[("minimax31", 0)],
            d[("glm53", 1)],
            d[("minimax31", 1)],
            d[("glm53", 2)],
            d[("minimax31", 2)],
            d[("glm53", 3)],
            d[("minimax31", 3)],
        ]
        ws = [0.0 if (t.get("skip_prm") or is_truncated_trace(t)) else clip01(r1_prm.get(str(t["trace_key"]), 0.0)) for t in seq]
        corr_v2, _, _ = _grade_seq_traces(pid, seq, r1_ak.get(pid), angle_mode="strict", audit_overrides=AUDIT_OVERRIDES)
        gseq = []
        for t, nc in zip(seq, corr_v2, strict=True):
            nt = dict(t)
            nt["correct"] = bool(nc)
            gseq.append(nt)
        pids.append(pid)
        gids.append(str(p["question_group_id"]))
        paths.append(gseq)
        scores.append(ws)
        srcs.append(f"Round1_{subset}")
    return pids, gids, paths, scores, srcs


def _eval_sfpg_pool(
    pids: list[str],
    gids: list[str],
    paths: list[list[dict[str, Any]]],
    scores: list[list[float]],
    src_cohorts: list[str],
    *,
    k: int = 4,
    horizon: int = 8,
    tau: float = 0.40,
    m: float = 1.0,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    pg_unreachable_viol = 0
    for pid, gid, seq, ws, src in zip(pids, gids, paths, scores, src_cohorts, strict=True):
        ev = evaluate_sfpg_for_path(
            seq,
            ws,
            k=k,
            horizon=horizon,
            tau=tau,
            m=m,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            assert_identities=True,
        )
        if not ev["checks"]["pg_unreachable_ok"]:
            pg_unreachable_viol += 1
        ev["problem_id"] = pid
        ev["question_group_id"] = gid
        ev["source_cohort"] = src
        recs.append(ev)
    summary = summarize_sfpg_records(recs)
    summary["k"] = k
    summary["horizon"] = horizon
    summary["tau"] = tau
    summary["m"] = m
    summary["cluster_mode"] = cluster_mode
    summary["pg_unreachable_violations"] = pg_unreachable_viol
    return recs, summary


def _eval_b3d3_sfpg(cohorts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate S/F/P/G on the 42 B3+D3 problems across all 3 independent suffixes under 18.0 v2_online."""
    tmap = load_b3d3_targets_and_cache()
    targets = tmap["targets"]
    raw_traces = load_jsonl(B3D3_TRACES_PATH)
    raw_scores = load_jsonl(B3D3_SCORES_PATH)
    s_map = {str(r["trace_key"]): 0.0 if r.get("skipped") else clip01(r.get("ep1_prob", 0.0)) for r in raw_scores}
    by_target_rep: dict[tuple[str, str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in raw_traces:
        coh_key = str(r.get("cohort_name") or r.get("cohort") or "")
        by_target_rep[(coh_key, str(r["problem_id"]), int(r["rep_idx"]))].append(r)

    rep_recs_040: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    rep_recs_6368: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    for tgt in targets:
        coh, pid = str(tgt[0]), str(tgt[1])
        ds = cohorts[coh]
        p_idx = ds["pids"].index(pid)
        raw_paths, _, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        sfn = _clipped_sfn(ds["wmaps"]["p_adapt"])
        ref_map = _load_full_ref_map(coh)
        ref = raw_paths[p_idx][0].get("reference_answer") or ref_map.get(pid)
        pref_raw = [dict(t) for t in raw_paths[p_idx][:4]]
        pref_ws = [0.0 if (t.get("skip_prm") or is_truncated_trace(t)) else clip01(sfn(t)) for t in pref_raw]

        # Rep 0 (original cached suffix) + Rep 1, 2 (independent live suffixes)
        rep_candidates: dict[int, tuple[list[dict[str, Any]], list[float]]] = {}
        suf0 = [dict(t) for t in raw_paths[p_idx][4:8]]
        suf0_ws = [0.0 if (t.get("skip_prm") or is_truncated_trace(t)) else clip01(sfn(t)) for t in suf0]
        rep_candidates[0] = (pref_raw + suf0, pref_ws + suf0_ws)

        for r_idx in (1, 2):
            trs = sorted(by_target_rep.get((coh, pid, r_idx), []), key=lambda x: int(x.get("sample_idx", 0)))[:4]
            if len(trs) == 4:
                ws_r = [
                    0.0 if (t.get("skip_prm") or is_truncated_trace(t)) else clip01(s_map.get(str(t.get("trace_key")), 0.0))
                    for t in trs
                ]
                rep_candidates[r_idx] = (pref_raw + [dict(t) for t in trs], pref_ws + ws_r)

        for r_idx, (seq_r, ws_r) in rep_candidates.items():
            corr_r, _, _ = _grade_seq_traces(pid, seq_r, ref, angle_mode="strict", audit_overrides=None)
            gseq = []
            for t, nc in zip(seq_r, corr_r, strict=True):
                nt = dict(t)
                nt["correct"] = bool(nc)
                gseq.append(nt)
            for tau_val, bucket in ((0.40, rep_recs_040), (0.6368, rep_recs_6368)):
                ev = evaluate_sfpg_for_path(
                    gseq, ws_r, k=4, horizon=8, tau=tau_val, m=1.0, cluster_mode="v2_online", assert_identities=True
                )
                ev["cohort"] = coh
                ev["problem_id"] = pid
                bucket[r_idx].append(ev)

    return {
        **{f"rep{r_idx}": summarize_sfpg_records(rep_recs_040[r_idx]) for r_idx in (0, 1, 2)},
        "tau_06368": {f"rep{r_idx}": summarize_sfpg_records(rep_recs_6368[r_idx]) for r_idx in (0, 1, 2)},
    }


def _eval_k32_sfpg_conditional() -> dict[str, Any]:
    """Conditional K4 -> {K8, K16, K32} S/F/P/G analysis on WP-17 Batch 6 K32_Extension."""
    manifest_p = STAGE2_DATA_DIR / "stage2_datasets_manifest.json"
    if not manifest_p.is_file():
        return {"available": False}
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    k32_ids = manifest["k32_extension_ids"]
    k32_tr_p = STAGE2_TRACES_DIR / "K32_Extension" / "traces_k32.jsonl"
    k32_sc_p = STAGE2_TRACES_DIR / "K32_Extension" / "qwen_prm_scores.jsonl"
    if not (k32_tr_p.is_file() and k32_sc_p.is_file()):
        return {"available": False}
    m_info = manifest["datasets"]["Math_Omni_Disjoint"]
    m_probs = {r["problem_id"]: r for r in load_jsonl(Path(m_info["problems_path"]))}
    m_keys = load_jsonl(Path(m_info["answer_key_path"]))
    refs = {str(r["problem_id"]): str(r["reference_answer"]) for r in m_keys}
    comb_trs = [
        r
        for r in [*load_jsonl(STAGE2_TRACES_DIR / "Math_Omni_Disjoint" / "traces_k8.jsonl"), *load_jsonl(k32_tr_p)]
        if r["problem_id"] in (set(k32_ids["high_roi_hard_math"]) | set(k32_ids["low_roi_easy_math"]))
    ]
    sc_m = {
        **_load_score_map(STAGE2_TRACES_DIR / "Math_Omni_Disjoint" / "qwen_prm_scores.jsonl"),
        **_load_score_map(k32_sc_p),
    }

    out: dict[str, Any] = {"available": True, "note": "Enriched High-ROI/Low-ROI conditional subsets (do not extrapolate to natural pool)."}
    for grp_name, id_key in (("High_ROI_HardMath", "high_roi_hard_math"), ("Low_ROI_EasyMath", "low_roi_easy_math")):
        sub_probs = [m_probs[pid] for pid in k32_ids[id_key] if pid in m_probs]
        bun = _cohort_to_paths_and_splits(sub_probs, m_keys, comb_trs, sc_m, k_max=32, het_interleave=True)
        grp_out: dict[str, Any] = {}
        for hor in (8, 16, 32):
            recs: list[dict[str, Any]] = []
            for pid, seq in zip(bun["pids"], bun["paths"], strict=True):
                if len(seq) < hor:
                    continue
                seq_h = [dict(t) for t in seq[:hor]]
                ws_h = [0.0 if (t.get("skip_prm") or is_truncated_trace(t)) else clip01(t.get("ep1_prob", 0.0)) for t in seq_h]
                corr_v2, _, _ = _grade_seq_traces(pid, seq_h, refs.get(pid), angle_mode="strict", audit_overrides=None)
                for t, nc in zip(seq_h, corr_v2, strict=True):
                    t["correct"] = bool(nc)
                ev = evaluate_sfpg_for_path(
                    seq_h, ws_h, k=4, horizon=hor, tau=0.40, m=1.0, cluster_mode="v2_online", assert_identities=True
                )
                recs.append(ev)
            grp_out[f"K4_to_K{hor}"] = summarize_sfpg_records(recs)
        out[grp_name] = grp_out
    return out


def _sample_size_for_60_events(p_event: float) -> dict[str, Any]:
    """Compute required independent natural problems for >= 60 J-correct events."""
    if p_event <= 0.0:
        return {"p_event": 0.0, "n_expected_60": None}
    n_exp = int(np.ceil(60.0 / p_event))
    n_80 = n_exp
    while n_80 < 5000 and (1.0 - float(binom.cdf(59, n_80, p_event))) < 0.80:
        n_80 += 1
    n_90 = n_80
    while n_90 < 5000 and (1.0 - float(binom.cdf(59, n_90, p_event))) < 0.90:
        n_90 += 1
    return {
        "p_event": round(p_event, 4),
        "n_expected_60": n_exp,
        "n_80pct_prob_ge60": n_80,
        "n_90pct_prob_ge60": n_90,
    }


def _make_figure(
    dev_main: dict[str, Any],
    r1_main: dict[str, Any],
    reach_scan: list[dict[str, Any]],
    sched_scan: dict[str, Any],
) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=220)

    # Panel 1: S -> F -> P -> G C100 inside J (DevMath-711 vs Round1_Clean73)
    ax1 = axes[0]
    arms = ("S", "F", "P", "G")
    x = np.arange(len(arms))
    w = 0.34
    y_dev = [dev_main["J"]["arms"][a]["c100"] for a in arms]
    y_r1 = [r1_main["J"]["arms"][a]["c100"] for a in arms]
    ax1.bar(x - w / 2, y_dev, width=w, color="#0072B2", label=f"DevMath-711 J (n={dev_main['in_J_n']})")
    ax1.bar(x + w / 2, y_r1, width=w, color="#E69F00", label=f"Round1 Clean73 J (n={r1_main['in_J_n']})")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["S\n(K4 Stop)", "F\n(Freeze Lead)", "P\n(K4 Cands)", "G\n(Open K8)"])
    ax1.set_ylabel("C100 inside J (%)")
    ax1.set_title("18.2a-1. S→F→P→G Decomposition in J (τ=0.40)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Direction A zero-effect boundary tau scan on DevMath-711
    ax2 = axes[1]
    taus_s = [r["tau"] for r in reach_scan]
    gp_all = [r["summary"]["all"]["deltas_Y"]["G_minus_P"]["net_pp"] for r in reach_scan]
    pf_all = [r["summary"]["all"]["deltas_Y"]["P_minus_F"]["net_pp"] for r in reach_scan]
    fs_all = [r["summary"]["all"]["deltas_Y"]["F_minus_S"]["net_pp"] for r in reach_scan]
    ax2.plot(taus_s, fs_all, "o-", color="#009E73", lw=2.0, label="F−S (Accumulate Lead)")
    ax2.plot(taus_s, pf_all, "s--", color="#0072B2", lw=2.0, label="P−F (Prefix Runner-up)")
    ax2.plot(taus_s, gp_all, "^-", color="#D55E00", lw=2.0, label="G−P (New Suffix Cand)")
    ax2.axvline(4.0 / 9.0, color="#CC79A7", ls=":", lw=1.6, label="τ = 4/9 (P≡G Boundary)")
    ax2.axhline(0.0, color="#333333", lw=0.9)
    ax2.set_xlabel("Threshold τ (K4→K8, m=1)")
    ax2.set_ylabel("Full-Pool Net ΔC100 (pp)")
    ax2.set_title("18.2a-2. Reachability Boundary (τ > 4/9 ⇒ G−P = 0)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.3)
    ax2.grid(alpha=0.25)

    # Panel 3: Generation -> Ranking -> Acceptance funnel across K2/K4/K6 -> K8 (DevMath-711)
    ax3 = axes[2]
    sks = ["K2_to_K8", "K4_to_K8", "K6_to_K8"]
    xk = np.arange(len(sks))
    w3 = 0.25
    gen_pct = [sched_scan[k]["all"]["funnel_new_answer"]["suffix_generated_pct"] for k in sks]
    win_pct = [sched_scan[k]["all"]["funnel_new_answer"]["new_correct_wins_raw_agg_pct"] for k in sks]
    gate_pct = [sched_scan[k]["all"]["funnel_new_answer"]["new_correct_clears_gate_pct"] for k in sks]
    ax3.bar(xk - w3, gen_pct, width=w3, color="#56B4E9", label="Suffix Generates New Correct")
    ax3.bar(xk, win_pct, width=w3, color="#0072B2", label="New Correct Wins Raw Agg")
    ax3.bar(xk + w3, gate_pct, width=w3, color="#D55E00", label="New Correct Clears τ=0.40")
    ax3.set_xticks(xk)
    ax3.set_xticklabels(["K2→K8\n(R=6)", "K4→K8\n(R=4)", "K6→K8\n(R=2; Unreach)"])
    ax3.set_ylabel("Share of All DevMath-711 (%)")
    ax3.set_title("18.2a-3. New-Answer Funnel vs Horizon Remaining", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=7.3)
    ax3.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_p = OUT_DIR / "fig_18_2_sfpg_reachability.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return str(out_p)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()

    # Strictly separate compliant development pools vs overlapping historical read-only pools
    dev_names = tuple(c for c in MATH_SOURCE_COHORTS if c != "frozen200")
    dev_pids, dev_gids, dev_paths, dev_scores, dev_srcs = _prepare_graded_math_pool(cohorts, dev_names, angle_mode="strict")
    dev_perm_pids, dev_perm_gids, dev_perm_paths, dev_perm_scores, dev_perm_srcs = _prepare_graded_math_pool(
        cohorts, dev_names, angle_mode="permissive_bare_deg"
    )
    f200_pids, f200_gids, f200_paths, f200_scores, f200_srcs = _prepare_graded_math_pool(cohorts, ("frozen200",), angle_mode="strict")
    pool_pids, pool_gids, pool_paths, pool_scores, pool_srcs = _prepare_graded_math_pool(cohorts, MATH_SOURCE_COHORTS, angle_mode="strict")

    r1_clean_pids, r1_clean_gids, r1_clean_paths, r1_clean_scores, r1_clean_srcs = _load_round1_dev_pools("Clean_73")
    r1_sc_pids, r1_sc_gids, r1_sc_paths, r1_sc_scores, r1_sc_srcs = _load_round1_dev_pools("SelfContained_76")

    # GPQA-Diamond (development science MCQ comparison)
    gpqa_ds = cohorts["GPQA-Diamond"]
    gpqa_raw, gpqa_gids, _ = _extract_paths_and_gids(gpqa_ds, mode="het", max_per_fam=4)
    gpqa_sfn = _clipped_sfn(gpqa_ds["wmaps"]["p_adapt"])
    gpqa_ws = [[0.0 if (t.get("skip_prm") or is_truncated_trace(t)) else clip01(gpqa_sfn(t)) for t in seq[:8]] for seq in gpqa_raw]
    gpqa_pids = [str(p) for p in gpqa_ds["pids"]]
    gpqa_srcs = ["GPQA-Diamond"] * len(gpqa_pids)

    # 1. Primary S/F/P/G runs at K4->K8, m=1, tau=0.40
    dev_recs, dev_sum = _eval_sfpg_pool(dev_pids, dev_gids, dev_paths, dev_scores, dev_srcs, tau=0.40, cluster_mode="v2_online")
    _, dev_orig_sum = _eval_sfpg_pool(
        dev_pids,
        dev_gids,
        [list(_extract_paths_and_gids(cohorts[c], mode="het", max_per_fam=4)[0])[i][:8] for c in dev_names for i in range(len(cohorts[c]["pids"]))],
        dev_scores,
        dev_srcs,
        tau=0.40,
        cluster_mode="legacy",
    )
    _, dev_perm_sum = _eval_sfpg_pool(
        dev_perm_pids, dev_perm_gids, dev_perm_paths, dev_perm_scores, dev_perm_srcs,
        tau=0.40, cluster_mode="v2_online", angle_mode="permissive_bare_deg",
    )

    r1_clean_recs, r1_clean_sum = _eval_sfpg_pool(r1_clean_pids, r1_clean_gids, r1_clean_paths, r1_clean_scores, r1_clean_srcs, tau=0.40, cluster_mode="v2_online")
    _, r1_sc_sum = _eval_sfpg_pool(r1_sc_pids, r1_sc_gids, r1_sc_paths, r1_sc_scores, r1_sc_srcs, tau=0.40, cluster_mode="v2_online")
    _, gpqa_sum = _eval_sfpg_pool(gpqa_pids, [str(g) for g in gpqa_gids], [p[:8] for p in gpqa_raw], gpqa_ws, gpqa_srcs, tau=0.40, cluster_mode="v2_online")
    _, f200_sum = _eval_sfpg_pool(f200_pids, f200_gids, f200_paths, f200_scores, f200_srcs, tau=0.40, cluster_mode="v2_online")
    _, pool_sum = _eval_sfpg_pool(pool_pids, pool_gids, pool_paths, pool_scores, pool_srcs, tau=0.40, cluster_mode="v2_online")

    # 2. Direction A reachability scan across tau in {0.0, 0.25, 0.30, 0.40, 0.445, 0.50, 0.55, 0.6368}
    reach_taus = (0.0, 0.25, 0.30, 0.40, 0.445, 0.50, 0.55, 0.6368)
    reach_dev: list[dict[str, Any]] = []
    reach_r1: list[dict[str, Any]] = []
    for tau_v in reach_taus:
        _, s_d = _eval_sfpg_pool(dev_pids, dev_gids, dev_paths, dev_scores, dev_srcs, tau=tau_v, cluster_mode="v2_online")
        _, s_r = _eval_sfpg_pool(r1_clean_pids, r1_clean_gids, r1_clean_paths, r1_clean_scores, r1_clean_srcs, tau=tau_v, cluster_mode="v2_online")
        zone = "ungated" if tau_v == 0.0 else ("unreachable" if 9.0 * tau_v > 4.0 + 1e-11 else ("tight_reachable" if tau_v >= 0.35 else "wide_reachable"))
        reach_dev.append({"tau": tau_v, "zone": zone, "min_new_cand_mass": round(9.0 * tau_v, 4), "summary": s_d})
        reach_r1.append({"tau": tau_v, "zone": zone, "min_new_cand_mass": round(9.0 * tau_v, 4), "summary": s_r})

    # 3. Prefix horizon schedules: K2->K8, K4->K8, K6->K8 on DevMath-711 & Round1_Clean73
    sched_dev: dict[str, Any] = {}
    sched_r1: dict[str, Any] = {}
    for k_pref in (2, 4, 6):
        _, sd = _eval_sfpg_pool(dev_pids, dev_gids, dev_paths, dev_scores, dev_srcs, k=k_pref, horizon=8, tau=0.40, cluster_mode="v2_online")
        _, sr = _eval_sfpg_pool(r1_clean_pids, r1_clean_gids, r1_clean_paths, r1_clean_scores, r1_clean_srcs, k=k_pref, horizon=8, tau=0.40, cluster_mode="v2_online")
        sched_dev[f"K{k_pref}_to_K8"] = sd
        sched_r1[f"K{k_pref}_to_K8"] = sr

    # 4. B3+D3 3-suffix replication + K32_Extension conditional effects
    b3d3_sfpg = _eval_b3d3_sfpg(cohorts)
    k32_sfpg = _eval_k32_sfpg_conditional()

    # 5. Sample-size calculation for 18.2b (>=60 independent J & Y_G=1 events)
    p_dev_ev = dev_sum["J"]["arms"]["G"]["y_n"] / max(1, dev_sum["n"])
    p_r1_ev = r1_clean_sum["J"]["arms"]["G"]["y_n"] / max(1, r1_clean_sum["n"])
    sample_sizing = {
        "DevMath-711_rate": _sample_size_for_60_events(p_dev_ev),
        "Round1_Clean73_rate": _sample_size_for_60_events(p_r1_ev),
        "Pooled_Math_911_ref_rate": _sample_size_for_60_events(pool_sum["J"]["arms"]["G"]["y_n"] / max(1, pool_sum["n"])),
    }

    # Save per-problem transitions (DevMath-711 + Round1_Clean73)
    per_prob_rows = [
        {
            "pool": "DevMath-711",
            "source_cohort": r["source_cohort"],
            "problem_id": r["problem_id"],
            "question_group_id": r["question_group_id"],
            "region": r["region"],
            "in_J": r["in_J"],
            "prefix_has_correct": r["prefix_has_correct"],
            "orig_leader_correct": r["orig_leader_correct"],
            "y_s": r["y_s"],
            "y_f": r["y_f"],
            "y_p": r["y_p"],
            "y_g": r["y_g"],
            "w_s": r["w_s"],
            "w_f": r["w_f_err"],
            "w_p": r["w_p_err"],
            "w_g": r["w_g"],
            "suffix_has_new_correct": r["suffix_has_new_correct"],
            "new_correct_wins_raw_agg": r["new_correct_wins_raw_agg"],
            "new_correct_clears_gate": r["new_correct_clears_gate"],
        }
        for r in [*dev_recs, *r1_clean_recs]
    ]
    write_jsonl(OUT_DIR / "sfpg_per_problem_transitions.jsonl", per_prob_rows)

    fig_path = _make_figure(dev_sum, r1_clean_sum, reach_dev, sched_dev)

    hashes = {
        "math_equivalence.py": sha256_file(REPO_ROOT / "src" / "ricl_experiment" / "pact" / "math_equivalence.py"),
        "wp18_core.py": sha256_file(REPO_ROOT / "scripts" / "wp18_core.py"),
        "wp16_evaluators.py": sha256_file(REPO_ROOT / "scripts" / "wp16_evaluators.py"),
        "run_wp18_18_2_sfpg_offline.py": sha256_file(Path(__file__).resolve()),
    }

    payload = {
        "meta": {
            "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
            "git_head": _git_head(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "hashes_sha256": hashes,
            "overlap_guard": "DevMath-711 (N=711, excl. frozen200) and Round1_Clean73 (N=73) are strictly disjoint; Pooled-Math-911 overlaps DevMath-711 and is listed separately.",
            "all_pg_unreachable_violations": sum(r["summary"]["pg_unreachable_violations"] for r in [*reach_dev, *reach_r1]),
        },
        "primary_k4_to_k8_tau040": {
            "DevMath-711_v2_strict": dev_sum,
            "DevMath-711_orig_legacy": dev_orig_sum,
            "DevMath-711_v2_perm_angle": dev_perm_sum,
            "Round1_Clean73_v2_strict": r1_clean_sum,
            "Round1_SelfContained76_v2_strict": r1_sc_sum,
            "GPQA-Diamond_v2_online": gpqa_sum,
            "frozen200_readonly": f200_sum,
            "Pooled-Math-911_historical_overlaps_dev": pool_sum,
        },
        "reachability_boundary_scan": {
            "DevMath-711": reach_dev,
            "Round1_Clean73": reach_r1,
        },
        "horizon_schedule_comparison": {
            "DevMath-711": sched_dev,
            "Round1_Clean73": sched_r1,
        },
        "b3d3_3suffix_sfpg": b3d3_sfpg,
        "k32_conditional_sfpg": k32_sfpg,
        "sample_sizing_18_2b_60_events": sample_sizing,
        "figure_path": fig_path,
    }
    (OUT_DIR / "stage18_2_sfpg_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build Markdown Report
    def _fmt_delta(d: dict[str, Any]) -> str:
        if d.get("n", 0) == 0:
            return "—"
        return f"{d['net_pp']:+.2f}pp (`+{d['n_pos']}/-{d['n_neg']}`, 95% CI `[{d['ci95_pp'][0]:+.2f}, {d['ci95_pp'][1]:+.2f}]`)"

    lines = [
        "# WP-18 §18.2a `S / F / P / G` 同题转移分解、生成–提交漏斗与可达性边界报告",
        "",
        f"- **UTC 时间**：`{payload['meta']['utc_timestamp']}` · **Git HEAD**：`{payload['meta']['git_head']}`",
        f"- **核心哈希（SHA-256）**：`math_equivalence.py` = `{hashes['math_equivalence.py'][:12]}`｜`wp18_core.py` = `{hashes['wp18_core.py'][:12]}`｜`wp16_evaluators.py` = `{hashes['wp16_evaluators.py'][:12]}`｜`run_wp18_18_2_sfpg_offline.py` = `{hashes['run_wp18_18_2_sfpg_offline.py'][:12]}`",
        "- **主图**：[`fig_18_2_sfpg_reachability.png`](fig_18_2_sfpg_reachability.png) · **逐题转移表**：[`sfpg_per_problem_transitions.jsonl`](sfpg_per_problem_transitions.jsonl)",
        f"- **零违例核验**：所有 `G−S = (F−S) + (P−F) + (G−P)` 恒等式、`unreachable`、`leader_only` 及不可达区 `(H+1)τ > H-k` 下 `P ≡ G` 断言违例数严格为 **`{payload['meta']['all_pg_unreachable_violations']}`**。",
        "- **严格防混叠声明**：`DevMath-711`（`N=711`）、`Round1_Clean73`（`N=73`）与 `GPQA-Diamond`（`N=198`）互不重叠；`Pooled-Math-911` 与 `DevMath-711` 重叠（`frozen200` 只读单列），禁止合并计数。",
        "",
        "## 1. 主诊断 `K4→K8, m=1, τ=0.40` 全队列 `S / F / P / G` 转移汇总",
        "",
        "| 队列（口径） | `N` | `J` (`n`, %) | `J` 原领先对 | `J` `S→F→P→G` 正确数 | `J` 内 `F−S` / `P−F` / `G−P` (Y 净增) | `J` 内 `W` (`F-S/P-F/G-P`) | `J` 保留原答案 (`k/n` [95% Wilson]) |",
        "| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |",
    ]
    for lbl, sm in (
        ("DevMath-711 (`18.0 strict`)", dev_sum),
        ("DevMath-711 (`orig legacy`)", dev_orig_sum),
        ("DevMath-711 (`angle-perm`)", dev_perm_sum),
        ("Round1_Clean73 (`18.0 strict`)", r1_clean_sum),
        ("Round1_SelfContained76", r1_sc_sum),
        ("GPQA-Diamond (科学对照)", gpqa_sum),
        ("frozen200 (只读)", f200_sum),
        ("Pooled-Math-911 (含 DevMath 重叠)", pool_sum),
    ):
        j = sm["J"]
        if j["n"] == 0:
            continue
        arms_str = f"`{j['arms']['S']['y_n']}→{j['arms']['F']['y_n']}→{j['arms']['P']['y_n']}→{j['arms']['G']['y_n']}`"
        dy = j["deltas_Y"]
        dw = j["deltas_W"]
        dy_str = f"`{dy['F_minus_S']['net_n']:+d}` / `{dy['P_minus_F']['net_n']:+d}` / `{dy['G_minus_P']['net_n']:+d}`"
        dw_str = f"`{dw['F_minus_S']['net_n']:+d}` / `{dw['P_minus_F']['net_n']:+d}` / `{dw['G_minus_P']['net_n']:+d}`"
        wci = j["newly_added_keep_orig_wilson95_pct"]
        keep_str = f"`{j['newly_added_keep_orig_n']}/{j['newly_added_correct_n']}` ({j['newly_added_keep_orig_pct']}% `[{wci[0]}, {wci[1]}]`)" if wci else "—"
        lines.append(
            f"| {lbl} | {sm['n']} | `{sm['in_J_n']}` ({sm['in_J_pct']}%) | {j['orig_leader_correct_pct']}% | "
            f"{arms_str} | {dy_str} | {dw_str} | {keep_str} |"
        )

    lines.extend([
        "",
        "### `DevMath-711 (N=711)` 全流与 `J` 配对差及 95% Tango 区间",
        "",
        (
            f"- **全流 (`N=711`, `C100`: S={dev_sum['all']['arms']['S']['c100']} → F={dev_sum['all']['arms']['F']['c100']} → P={dev_sum['all']['arms']['P']['c100']} → G={dev_sum['all']['arms']['G']['c100']})**："
            f"`F−S(Y)` {_fmt_delta(dev_sum['all']['deltas_Y']['F_minus_S'])}；"
            f"`P−F(Y)` {_fmt_delta(dev_sum['all']['deltas_Y']['P_minus_F'])}；"
            f"`G−P(Y)` {_fmt_delta(dev_sum['all']['deltas_Y']['G_minus_P'])}；"
            f"`G−S(Y)` {_fmt_delta(dev_sum['all']['deltas_Y']['G_minus_S'])}。"
        ),
        f"- **`J` 人群 (`n={dev_sum['in_J_n']}`) 细粒度转移**：保留原正确 `{dev_sum['J']['transitions']['keep_orig_correct']}`、原错→对(`P−F`) `{dev_sum['J']['transitions']['true_err_to_corr_pf']}`、原错→对(`G−P`) `{dev_sum['J']['transitions']['true_err_to_corr_gp']}`、对→错 `{dev_sum['J']['transitions']['correct_to_wrong']}`、拒答→错 `{dev_sum['J']['transitions']['abstain_to_wrong']}`；"
        + (
            f"`no_valid_candidate` (`n={dev_sum['no_valid_candidate']['n']}`): 无候选→对 `{dev_sum['no_valid_candidate']['transitions']['no_ans_to_correct']}`、无候选转错 `{dev_sum['no_valid_candidate']['arms']['G']['w_n']}`。"
            if dev_sum["no_valid_candidate"]["n"] > 0
            else "`no_valid_candidate` (`n=0`；全体均有 K4 非截断候选)。"
        ),
        "",
        "## 2. 生成能力 vs. 提交门槛三层漏斗（按 K4 前缀是否已含正确候选拆分）",
        "",
        "| 队列 / 切片 | 题数 | 后缀生成新正解 | 赢得原始加权聚合 | 最终跨过 `τ=0.40` 门槛 | 无门控原始聚合 `S→F→P→G C100` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for lbl, sub in (
        ("DevMath-711 · 全体", dev_sum["all"]),
        ("DevMath-711 · 前缀无正解 (`K4` 未见正解)", dev_sum["prefix_has_correct_0"]),
        ("DevMath-711 · 前缀已有正解", dev_sum["prefix_has_correct_1"]),
        ("DevMath-711 · `J` 且前缀无正解", dev_sum["J_prefix_has_correct_0"]),
        ("DevMath-711 · `J` 且前缀已有正解", dev_sum["J_prefix_has_correct_1"]),
        ("Round1_Clean73 · 全体", r1_clean_sum["all"]),
        ("Round1_Clean73 · 前缀无正解", r1_clean_sum["prefix_has_correct_0"]),
    ):
        if sub.get("n", 0) == 0:
            continue
        fn = sub["funnel_new_answer"]
        rw = sub["raw_ungated"]
        lines.append(
            f"| {lbl} | {sub['n']} | `{fn['suffix_generated_new_correct_n']}` ({fn['suffix_generated_pct']}%) | "
            f"`{fn['new_correct_wins_raw_agg_n']}` ({fn['new_correct_wins_raw_agg_pct']}%) | "
            f"`{fn['new_correct_clears_gate_n']}` ({fn['new_correct_clears_gate_pct']}%) | "
            f"`{rw['S_c100']}→{rw['F_c100']}→{rw['P_c100']}→{rw['G_c100']}` |"
        )

    lines.extend([
        "",
        "## 3. Direction A 零效应边界扫描（`DevMath-711`, `K4→K8, m=1`）",
        "",
        "| 门槛 `τ` | 可达性区域 | 新答案最低所需总权 `9τ` (`H-k=4`) | `J` (`n`, %) | `J` 原候选对 | 全流 `F−S` / `P−F` / `G−P` (pp) | `J` 新增保留原答案 (`k/n`, %) | 新正解赢聚合→过门 | 不可达反例数 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for row in reach_dev:
        sm = row["summary"]
        dy = sm["all"]["deltas_Y"]
        j = sm["J"]
        fn = sm["all"]["funnel_new_answer"]
        keep_s = f"`{j['newly_added_keep_orig_n']}/{j['newly_added_correct_n']}` ({j['newly_added_keep_orig_pct']}%)" if j.get("n", 0) > 0 and j.get("newly_added_correct_n") else "—"
        orig_c_j = f"{j['orig_leader_correct_pct']}%" if j.get("n", 0) > 0 else "—"
        lines.append(
            f"| `{row['tau']}` | `{row['zone']}` | `{row['min_new_cand_mass']}` | `{sm['in_J_n']}` ({sm['in_J_pct']}%) | {orig_c_j} | "
            f"`{dy['F_minus_S']['net_pp']:+.2f}` / `{dy['P_minus_F']['net_pp']:+.2f}` / `{dy['G_minus_P']['net_pp']:+.2f}` | "
            f"{keep_s} | `{fn['new_correct_wins_raw_agg_n']}→{fn['new_correct_clears_gate_n']}` | **`{sm['pg_unreachable_violations']}`** |"
        )

    lines.extend([
        "",
        "## 4. 前缀深度调度对比（`K2 / K4 / K6 → K8`, `τ=0.40`）与 `B3+D3` / `K32` 条件对照",
        "",
        "| 队列 · 调度 | 剩余预算 `R=H-k` | 可达区判定 (`T=3.6`) | `J` (`n`) | 全流 `S→F→P→G C100` | `J` 保留原答案 | 后缀生成新正解 → 赢聚合 → 过门 |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
    ])
    for pool_lbl, sc_dict in (("DevMath-711", sched_dev), ("Round1_Clean73", sched_r1)):
        for k_pref, skey in ((2, "K2_to_K8"), (4, "K4_to_K8"), (6, "K6_to_K8")):
            sm = sc_dict[skey]
            arms_a = sm["all"]["arms"]
            fn = sm["all"]["funnel_new_answer"]
            j = sm["J"]
            zone = "Unreachable (3.6>2; P≡G)" if k_pref == 6 else ("Tight Reachable (3.6<=4)" if k_pref == 4 else "Wide Reachable (3.6<=6)")
            keep_s = f"`{j['newly_added_keep_orig_n']}/{j['newly_added_correct_n']}` ({j['newly_added_keep_orig_pct']}%)" if j.get("newly_added_correct_n") else "—"
            lines.append(
                f"| {pool_lbl} · `K{k_pref}→K8` | `{8 - k_pref}` | {zone} | `{sm['in_J_n']}` | "
                f"`{arms_a['S']['c100']}→{arms_a['F']['c100']}→{arms_a['P']['c100']}→{arms_a['G']['c100']}` | "
                f"{keep_s} | `{fn['suffix_generated_new_correct_n']} → {fn['new_correct_wins_raw_agg_n']} → {fn['new_correct_clears_gate_n']}` |"
            )

    def _fmt_b3d3_rep(rs: dict[str, Any], rk: str) -> str:
        if rs.get("n", 0) == 0 or rs.get("J", {}).get("n", 0) == 0:
            return f"`{rk}` N/A (n={rs.get('n', 0)})"
        j = rs["J"]
        dy = j["deltas_Y"]
        pc = rs.get("prefix_committed", {}).get("n", 0)
        return (
            f"`{rk}` prefix_committed=`{pc}/{rs['n']}`, J=`{rs['in_J_n']}` (`F−S={dy['F_minus_S']['net_n']:+d}, P−F={dy['P_minus_F']['net_n']:+d}, "
            f"G−P={dy['G_minus_P']['net_n']:+d}`, keep=`{j['newly_added_keep_orig_n']}/{j['newly_added_correct_n']}`)"
        )

    lines.extend([
        "",
        "- **`B3+D3` 42 题 × 3 套后缀 (`τ=0.40`, `18.0 v2_online`；原选样条件为 `0.35 ≤ s4 < 0.6368`，故多数已在 `τ=0.40` 前缀提交)**：" + "；".join(_fmt_b3d3_rep(b3d3_sfpg[rk], rk) for rk in ("rep0", "rep1", "rep2")) + "。",
        "- **`B3+D3` 42 题 × 3 套后缀 (`τ=0.6368`, `18.0 v2_online` 原始选样门槛对照)**：" + "；".join(_fmt_b3d3_rep(b3d3_sfpg["tau_06368"][rk], rk) for rk in ("rep0", "rep1", "rep2")) + "。",
    ])
    if k32_sfpg.get("available"):
        for gkey in ("High_ROI_HardMath", "Low_ROI_EasyMath"):
            gdata = k32_sfpg[gkey]
            parts = []
            for hk in ("K4_to_K8", "K4_to_K16", "K4_to_K32"):
                sm = gdata[hk]
                parts.append(
                    f"`{hk}`: J={sm['in_J_n']}, S/F/P/G={sm['all']['arms']['S']['y_n']}/{sm['all']['arms']['F']['y_n']}/{sm['all']['arms']['P']['y_n']}/{sm['all']['arms']['G']['y_n']}"
                )
            lines.append(f"- **`K32_Extension` 条件子集 · `{gkey}`**：{' ｜ '.join(parts)}。")

    lines.extend([
        "",
        "## 5. 18.2b 独立自然题流采集规模核算（目标：≥ 60 个 `J` 内 `G` 正确提交事件）",
        "",
        f"- 按 `DevMath-711` 事件率 (`p = {sample_sizing['DevMath-711_rate']['p_event']}`)：期望需 **`{sample_sizing['DevMath-711_rate']['n_expected_60']}`** 题，80% 把握需 **`{sample_sizing['DevMath-711_rate']['n_80pct_prob_ge60']}`** 题，90% 把握需 **`{sample_sizing['DevMath-711_rate']['n_90pct_prob_ge60']}`** 题。",
        f"- 按新采双族 `Round1_Clean73` 事件率 (`p = {sample_sizing['Round1_Clean73_rate']['p_event']}`)：期望需 **`{sample_sizing['Round1_Clean73_rate']['n_expected_60']}`** 题，80% 把握需 **`{sample_sizing['Round1_Clean73_rate']['n_80pct_prob_ge60']}`** 题，90% 把握需 **`{sample_sizing['Round1_Clean73_rate']['n_90pct_prob_ge60']}`** 题。",
        "",
        "## 6. 一键离线复现命令",
        "",
        "```powershell",
        r"Set-Location D:\project\RiCL-woDAG-v2",
        r".\.venv\Scripts\python.exe -B scripts\run_wp18_18_2_sfpg_offline.py",
        "```",
    ])

    (OUT_DIR / "STAGE18_2_SFPG_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[stage18.2a] COMPLETE in {payload['meta']['elapsed_s']}s -> {OUT_DIR / 'STAGE18_2_SFPG_REPORT.md'}", flush=True)
    print(json.dumps({"DevMath-711_J": dev_sum["J"], "Round1_Clean73_J": r1_clean_sum["J"], "sample_sizing": sample_sizing}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
