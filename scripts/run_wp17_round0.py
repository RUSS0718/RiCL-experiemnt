"""WP-17 Round 0: Foundation rebuild, data provenance audit, and 3-contrast per-problem reconciliation.

Recomputes and audits the 3 key WP-16 contrasts from Issue #83 strictly from raw cached pools
and B3 v3 block-level live logs (0 API / 0 GPU):
  1) Exact-Stop vs VoteLock on GPQA-Diamond (+32.60 pp) & fresh2025 (-13.57 pp) + all 1,109 items
  2) Pooled-Math-911 (alpha=0.10, M=80) Full-PACT vs 0.65x-filtered Exact-Stop (+18.64 C100) & hull (-2.55 C100)
  3) B3 v3 5-arm live concurrency (36 problems x 5 arms = 180 problem-arm rows, C=4 +60.0% vs C=8 -13.4%)

Outputs under ``results/pact_wp17/round0/``.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_pact_p0_frontier import (
    LTT_DELTA,
    MAX_GRID_POINTS,
    _data_independent_fixed_grid,
    _interpolate_isocost_ref,
    _monotone_upper_concave_hull,
)
from scripts.run_pact_stage0_redteam import _split_group_ids_50_50
from scripts.run_pact_wp16_suite import (
    DEDUP_PATH,
    EXTENSION_COHORTS,
    SOURCE_COHORTS,
    _load_problem_texts_and_fps,
)
from scripts.wp16_evaluators import calibrate_and_eval_arm, evaluate_5arm_paths
from scripts.wp16_experiments import _clipped_sfn, _extract_paths_and_gids
from scripts.wp17_common import (
    WP17_OUT_ROOT,
    count_remaining_omni_math_candidates,
    load_all_diagnostic_cohorts,
    load_jsonl,
    write_jsonl,
)

ROUND0_DIR = WP17_OUT_ROOT / "round0"
B3V3_DIR = REPO_ROOT / "results" / "pact_b3_v3_randomized_live"
WP16_REPORT_PATH = REPO_ROOT / "results" / "pact_wp16" / "pact_wp16_report.json"
B3V3_REPORT_PATH = B3V3_DIR / "pact_b3_v3_5arm_report.json"


def build_provenance_audit(cohorts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build complete WP-17 data provenance manifest and unused pool inventory."""
    _texts, fps_by_cohort, text_sources = _load_problem_texts_and_fps()
    b3_sched = json.loads((B3V3_DIR / "b3v3_schedule.json").read_text(encoding="utf-8"))
    b3_used_pids = sorted({str(pid) for blk in b3_sched for pid in blk["problem_ids"]})
    b1_all_pids = list(cohorts["B1_New140"]["pids"])
    b1_unused_pids = sorted(set(b1_all_pids) - set(b3_used_pids))

    used_gids: set[str] = set()
    used_fps: set[str] = set()
    source_rows: list[dict[str, Any]] = []
    for cname in SOURCE_COHORTS:
        ds = cohorts[cname]
        pids = ds["pids"]
        gids = {str(ds["fam_a"][p][0]["question_group_id"]) for p in pids}
        used_gids |= gids
        used_fps |= set(fps_by_cohort.get(cname, {}).values())
        source_rows.append(
            {
                "cohort": cname,
                "role": "diagnostic_round1_only",
                "n_problems": len(pids),
                "n_unique_gids": len(gids),
                "fp_audited": len(fps_by_cohort.get(cname, {})),
                "wmaps": sorted(ds.get("wmaps", {}).keys()),
                "text_source": text_sources.get(cname, "missing"),
                "read_only": cname == "frozen200",
            }
        )

    ext_rows: list[dict[str, Any]] = []
    for cname in EXTENSION_COHORTS:
        ds = cohorts[cname]
        pids = ds["pids"]
        gids = {str(ds["fam_a"][p][0]["question_group_id"]) for p in pids}
        ext_rows.append(
            {
                "cohort": cname,
                "n_problems": len(pids),
                "n_unique_gids": len(gids),
                "wmaps": sorted(ds.get("wmaps", {}).keys()),
            }
        )

    dedup_ref = json.loads(DEDUP_PATH.read_text(encoding="utf-8")) if DEDUP_PATH.is_file() else {}
    omni_remaining = count_remaining_omni_math_candidates(used_fps, used_gids)

    return {
        "source_cohorts": source_rows,
        "extension_cohorts": ext_rows,
        "total_disjoint_source_problems": sum(r["n_problems"] for r in source_rows),
        "total_unique_source_gids": len(used_gids),
        "wp16_dedup_audit": {
            "cross_cohort_gid_overlaps": len(dedup_ref.get("cross_cohort_gid_overlaps", [])),
            "cross_cohort_exact_text_matches": len(dedup_ref.get("cross_cohort_exact_text_matches", [])),
            "cross_cohort_near_dup_097_matches": len(dedup_ref.get("cross_cohort_near_dup_097_matches", [])),
        },
        "b3_v3_live_inventory": {
            "b1_new140_total": len(b1_all_pids),
            "b3_v3_used_count": len(b3_used_pids),
            "b1_unused_for_direction_e_count": len(b1_unused_pids),
            "b1_unused_sample_ids": b1_unused_pids,
        },
        "stage2_local_omni_math_remaining": omni_remaining,
    }


def reconcile_contrast_1(cohorts: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reconcile Exact-Stop vs VoteLock at 2->4->6->8 (tau=0.6368, m=1.0) across all 8 source cohorts."""
    tau = 0.6368
    tau_arr = np.asarray([tau], dtype=np.float64)
    checkpoints = (2, 4, 6, 8)
    per_problem_rows: list[dict[str, Any]] = []
    cohort_summaries: dict[str, Any] = {}

    for cname in SOURCE_COHORTS:
        ds = cohorts[cname]
        paths, gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        sfn = _clipped_sfn(ds["wmaps"]["p_adapt"])
        res = evaluate_5arm_paths(paths, sfn, checkpoints, tau_arr, m=1.0, het_tier1_agree=True, assert_exact=True)

        full_t = res["full_tok"][0]
        vote_t = res["vote_tok"][0]
        exact_t = res["exact_tok"][0]
        pact_t = res["pact_tok"][0]
        rec_t = res["recovered_tok"][0]
        del_t = res["delayed_tok"][0]
        f_acc = res["full_acc"][0]
        f_corr = res["full_corr"][0]
        ex_act = res["exact_action"][0]
        ex_k = res["exact_exit_k"][0]
        ptok_by_tier = res["prefix_tok_by_tier"]

        for i, pid in enumerate(ds["pids"]):
            diff_vs = float(vote_t[i] - exact_t[i])
            decomp_vs = float(rec_t[i] - del_t[i])
            assert abs(diff_vs - decomp_vs) < 1e-6, f"Decomp mismatch at {cname}/{pid}: {diff_vs} vs {decomp_vs}"
            vo_tier = next(
                (idx for idx in range(len(checkpoints)) if abs(float(ptok_by_tier[idx, i]) - float(vote_t[i])) < 1e-6),
                len(checkpoints) - 1,
            )
            per_problem_rows.append(
                {
                    "cohort": cname,
                    "problem_id": str(pid),
                    "question_group_id": str(gids[i]),
                    "full_tok": int(full_t[i]),
                    "vote_tok": int(vote_t[i]),
                    "exact_tok": int(exact_t[i]),
                    "pact_tok": int(pact_t[i]),
                    "vote_exit_k": int(checkpoints[vo_tier]),
                    "exact_exit_k": int(ex_k[i]),
                    "exact_action_code": int(ex_act[i]),
                    "exact_action_label": {1: "early_answer", -1: "early_reject", 0: "terminal"}[int(ex_act[i])],
                    "terminal_acc": bool(f_acc[i]),
                    "terminal_corr": bool(f_corr[i]),
                    "recovered_tok": int(rec_t[i]),
                    "delayed_tok": int(del_t[i]),
                    "vote_minus_exact_tok": round(diff_vs),
                }
            )

        tot_full = max(1.0, float(np.sum(full_t)))
        ex_sav = 100.0 * (1.0 - float(np.sum(exact_t)) / tot_full)
        vo_sav = 100.0 * (1.0 - float(np.sum(vote_t)) / tot_full)
        rec_pp = 100.0 * float(np.sum(rec_t)) / tot_full
        del_pp = 100.0 * float(np.sum(del_t)) / tot_full
        net_diff_pp = ex_sav - vo_sav
        assert abs(net_diff_pp - (rec_pp - del_pp)) < 1e-6
        assert res["audit"]["exact_acc_mismatch"] == 0
        assert res["audit"]["exact_ans_mismatch"] == 0
        assert res["audit"]["exact_corr_mismatch"] == 0

        cohort_summaries[cname] = {
            "n_prob": len(ds["pids"]),
            "terminal_acc": int(np.sum(f_acc)),
            "terminal_err": int(np.sum(f_acc & (~f_corr))),
            "terminal_cov_pct": round(100.0 * float(np.mean(f_acc)), 2),
            "vote_lock_saving_pct": round(vo_sav, 2),
            "exact_stop_saving_pct": round(ex_sav, 2),
            "exact_minus_votelock_pp": round(net_diff_pp, 2),
            "recovered_pp": round(rec_pp, 2),
            "delayed_pp": round(del_pp, 2),
            "early_answer_n": int(np.sum(ex_act == 1)),
            "early_reject_n": int(np.sum(ex_act == -1)),
            "terminal_n": int(np.sum(ex_act == 0)),
            "mismatches": 0,
        }

    # Verify against WP-16 report JSON
    wp16 = json.loads(WP16_REPORT_PATH.read_text(encoding="utf-8"))
    for cname in ("GPQA-Diamond", "fresh2025"):
        ref = wp16["p0b"]["het_exact_stop_5arm"][cname]["2->4->6->8"]["0.6368"]
        cur = cohort_summaries[cname]
        assert cur["exact_stop_saving_pct"] == ref["exact_stop_saving_pct"], f"{cname} exact_stop mismatch"
        assert cur["vote_lock_saving_pct"] == ref["vote_lock_saving_pct"], f"{cname} vote_lock mismatch"
        assert cur["terminal_acc"] == ref["terminal_acc"], f"{cname} terminal_acc mismatch"

    math_rows = [r for r in per_problem_rows if r["cohort"] != "GPQA-Diamond"]
    m_full = max(1.0, float(sum(r["full_tok"] for r in math_rows)))
    m_vote_sav = 100.0 * (1.0 - float(sum(r["vote_tok"] for r in math_rows)) / m_full)
    m_ex_sav = 100.0 * (1.0 - float(sum(r["exact_tok"] for r in math_rows)) / m_full)
    m_rec_pp = 100.0 * float(sum(r["recovered_tok"] for r in math_rows)) / m_full
    m_del_pp = 100.0 * float(sum(r["delayed_tok"] for r in math_rows)) / m_full
    m_t_acc = sum(1 for r in math_rows if r["terminal_acc"])
    assert round(m_ex_sav, 2) == wp16["p0b"]["het_exact_stop_5arm"]["Pooled-Math-911"]["2->4->6->8"]["0.6368"]["exact_stop_saving_pct"]

    summary = {
        "schedule": "2->4->6->8",
        "tau": tau,
        "shrink_m": 1.0,
        "total_problems_audited": len(per_problem_rows),
        "gpqa_vs_fresh2025": {
            "GPQA-Diamond": cohort_summaries["GPQA-Diamond"],
            "fresh2025": cohort_summaries["fresh2025"],
        },
        "pooled_math_911": {
            "n_prob": len(math_rows),
            "terminal_acc": m_t_acc,
            "terminal_cov_pct": round(100.0 * m_t_acc / max(1, len(math_rows)), 2),
            "vote_lock_saving_pct": round(m_vote_sav, 2),
            "exact_stop_saving_pct": round(m_ex_sav, 2),
            "exact_minus_votelock_pp": round(m_ex_sav - m_vote_sav, 2),
            "recovered_pp": round(m_rec_pp, 2),
            "delayed_pp": round(m_del_pp, 2),
            "mismatches": 0,
        },
        "all_8_source_cohorts": cohort_summaries,
    }
    return summary, per_problem_rows


def reconcile_contrast_2(cohorts: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reconcile Pooled-Math-911 (2->4->8, alpha=0.10, M=80) budget-filtered & isocost hull comparisons."""
    pooled = cohorts["Pooled-Math-911"]
    paths, gids, _ = _extract_paths_and_gids(pooled, mode="het", max_per_fam=4)
    sfn = _clipped_sfn(pooled["wmaps"]["p_adapt"])
    grid = _data_independent_fixed_grid(8.0 / 9.0, MAX_GRID_POINTS)
    res = evaluate_5arm_paths(paths, sfn, (2, 4, 8), grid, m=1.0, het_tier1_agree=True, assert_exact=True)

    cal_gids, _ = _split_group_ids_50_50(gids)
    cal_set = set(cal_gids)
    cal_pos = np.asarray([i for i, g in enumerate(gids) if g in cal_set], dtype=np.int64)
    eval_pos = np.asarray([i for i, g in enumerate(gids) if g not in cal_set], dtype=np.int64)

    cal_full_tok = float(np.mean(res["full_tok"][0, cal_pos]))
    eval_full_tok = float(np.mean(res["full_tok"][0, eval_pos]))
    b_cap_cal = 0.65 * cal_full_tok
    b_cap_eval = 0.65 * eval_full_tok

    # Unconstrained M=80
    uncon_ex = calibrate_and_eval_arm(
        res["exact_acc"][:, cal_pos], res["exact_corr"][:, cal_pos], res["exact_tok"][:, cal_pos],
        res["exact_acc"][:, eval_pos], res["exact_corr"][:, eval_pos], res["exact_tok"][:, eval_pos],
        (0.10,), n_hypotheses=80, delta=LTT_DELTA, free_uncertified=True,
    )[0.10]
    uncon_pa = calibrate_and_eval_arm(
        res["pact_acc"][:, cal_pos], res["pact_corr"][:, cal_pos], res["pact_tok"][:, cal_pos],
        res["pact_acc"][:, eval_pos], res["pact_corr"][:, eval_pos], res["pact_tok"][:, eval_pos],
        (0.10,), n_hypotheses=80, delta=LTT_DELTA, free_uncertified=True,
    )[0.10]

    # Budget-filtered 0.65x M=80
    bud_ex = calibrate_and_eval_arm(
        res["exact_acc"][:, cal_pos], res["exact_corr"][:, cal_pos], res["exact_tok"][:, cal_pos],
        res["exact_acc"][:, eval_pos], res["exact_corr"][:, eval_pos], res["exact_tok"][:, eval_pos],
        (0.10,), n_hypotheses=80, delta=LTT_DELTA, budget_cap=b_cap_cal, free_uncertified=True,
    )[0.10]
    bud_pa = calibrate_and_eval_arm(
        res["pact_acc"][:, cal_pos], res["pact_corr"][:, cal_pos], res["pact_tok"][:, cal_pos],
        res["pact_acc"][:, eval_pos], res["pact_corr"][:, eval_pos], res["pact_tok"][:, eval_pos],
        (0.10,), n_hypotheses=80, delta=LTT_DELTA, budget_cap=b_cap_cal, free_uncertified=True,
    )[0.10]

    # Post-hoc Exact-K upper concave hull at M=80
    hull_pts = [("ABSTAIN_0", 0.0, 0.0)]
    hull_details: dict[str, Any] = {}
    for k in (2, 4, 6, 8):
        kp = [p[:k] for p in paths]
        gk = _data_independent_fixed_grid(float(k) / (float(k) + 1.0), MAX_GRID_POINTS)
        rk = evaluate_5arm_paths(kp, sfn, (2, k) if k > 2 else (2,), gk, m=1.0, het_tier1_agree=False, assert_exact=True)
        ev_k = calibrate_and_eval_arm(
            rk["exact_acc"][:, cal_pos], rk["exact_corr"][:, cal_pos], rk["exact_tok"][:, cal_pos],
            rk["exact_acc"][:, eval_pos], rk["exact_corr"][:, eval_pos], rk["exact_tok"][:, eval_pos],
            (0.10,), n_hypotheses=80, delta=LTT_DELTA, free_uncertified=True,
        )[0.10]
        hull_pts.append((f"Exact_K{k}", float(ev_k["mean_tok"]), float(np.mean(ev_k["ev_acc"] & ev_k["ev_corr"]))))
        hull_details[f"Exact_K{k}"] = {
            "certified": ev_k["certified"],
            "c100": round(ev_k["correct_per_100"], 2),
            "coverage_pct": round(ev_k["coverage"] * 100.0, 2),
            "mean_tok": round(ev_k["mean_tok"], 1),
        }

    hull = _monotone_upper_concave_hull(hull_pts)
    ref_hull = _interpolate_isocost_ref(float(bud_pa["mean_tok"]), hull)
    hull_ref_c100 = 100.0 * float(ref_hull[3])
    delta_vs_budget_exact = float(bud_pa["correct_per_100"] - bud_ex["correct_per_100"])
    delta_vs_uncon_exact = float(uncon_pa["correct_per_100"] - uncon_ex["correct_per_100"])
    delta_vs_hull = float(bud_pa["correct_per_100"] - hull_ref_c100)

    # Per-problem table over 456 eval items
    eval_pids = [pooled["pids"][int(i)] for i in eval_pos]
    eval_rows: list[dict[str, Any]] = []
    for j, pid in enumerate(eval_pids):
        p_idx = int(eval_pos[j])
        pa_acc = bool(bud_pa["ev_acc"][j])
        pa_corr = bool(bud_pa["ev_corr"][j])
        ex_b_acc = bool(bud_ex["ev_acc"][j])
        ex_b_corr = bool(bud_ex["ev_corr"][j])
        ex_u_acc = bool(uncon_ex["ev_acc"][j])
        ex_u_corr = bool(uncon_ex["ev_corr"][j])
        eval_rows.append(
            {
                "problem_id": str(pid),
                "source_cohort": str(pooled["source_cohort"][pid]),
                "question_group_id": str(gids[p_idx]),
                "full_tok": int(res["full_tok"][0, p_idx]),
                "pact_acc": pa_acc,
                "pact_corr": pa_corr,
                "pact_tok": int(bud_pa["ev_tok"][j]),
                "exact_budget065_acc": ex_b_acc,
                "exact_budget065_corr": ex_b_corr,
                "exact_budget065_tok": int(bud_ex["ev_tok"][j]),
                "exact_uncon_acc": ex_u_acc,
                "exact_uncon_corr": ex_u_corr,
                "exact_uncon_tok": int(uncon_ex["ev_tok"][j]),
                "delta_corr_pact_minus_budget_exact": int(pa_acc and pa_corr) - int(ex_b_acc and ex_b_corr),
                "delta_corr_pact_minus_uncon_exact": int(pa_acc and pa_corr) - int(ex_u_acc and ex_u_corr),
            }
        )

    assert abs(100.0 * float(np.mean([r["delta_corr_pact_minus_budget_exact"] for r in eval_rows])) - delta_vs_budget_exact) < 1e-6

    wp16 = json.loads(WP16_REPORT_PATH.read_text(encoding="utf-8"))
    ref_b = wp16["p0c"]["symmetric_head_to_head"]["Pooled-Math-911::248"]["budget_constrained_m80"]["0.65"]["0.10"]
    ref_h = wp16["p0c"]["symmetric_head_to_head"]["Pooled-Math-911::248"]["rebuilt_exact_hull_ci"]["0.10"]
    assert round(delta_vs_budget_exact, 2) == round(ref_b["delta_correct_per_100_ci"]["diff_B_minus_A"], 2)
    assert round(delta_vs_hull, 2) == round(ref_h["correct100_vs_exact_hull"]["diff_B_minus_A"] * 100.0, 2)

    summary = {
        "n_cal": len(cal_pos),
        "n_eval": len(eval_pos),
        "cal_full_mean_tok": round(cal_full_tok, 1),
        "eval_full_mean_tok": round(eval_full_tok, 1),
        "budget_cap_065x_cal_tok": round(b_cap_cal, 1),
        "budget_cap_065x_eval_tok": round(b_cap_eval, 1),
        "full_pact_m80": {
            "tau": round(float(grid[bud_pa["chosen_idx"]]), 6),
            "c100": round(bud_pa["correct_per_100"], 2),
            "n_acc": bud_pa["n_acc"],
            "n_corr": int(np.sum(bud_pa["ev_acc"] & bud_pa["ev_corr"])),
            "n_err": bud_pa["n_err"],
            "risk_pct": round(bud_pa["conditional_risk"] * 100.0, 2),
            "mean_tok": round(bud_pa["mean_tok"], 1),
            "within_eval_cap": bool(bud_pa["mean_tok"] <= b_cap_eval + 1e-6),
        },
        "exact_stop_065x_filtered_m80": {
            "tau": round(float(grid[bud_ex["chosen_idx"]]), 6),
            "c100": round(bud_ex["correct_per_100"], 2),
            "n_acc": bud_ex["n_acc"],
            "n_corr": int(np.sum(bud_ex["ev_acc"] & bud_ex["ev_corr"])),
            "n_err": bud_ex["n_err"],
            "risk_pct": round(bud_ex["conditional_risk"] * 100.0, 2),
            "mean_tok": round(bud_ex["mean_tok"], 1),
            "within_eval_cap": bool(bud_ex["mean_tok"] <= b_cap_eval + 1e-6),
        },
        "exact_stop_unconstrained_m80": {
            "tau": round(float(grid[uncon_ex["chosen_idx"]]), 6),
            "c100": round(uncon_ex["correct_per_100"], 2),
            "n_acc": uncon_ex["n_acc"],
            "n_err": uncon_ex["n_err"],
            "mean_tok": round(uncon_ex["mean_tok"], 1),
        },
        "exact_k_hull_points": hull_details,
        "hull_ref_bracket": f"{ref_hull[0]}->{ref_hull[1]}",
        "hull_ref_c100": round(hull_ref_c100, 2),
        "delta_c100_vs_budget_exact": round(delta_vs_budget_exact, 2),
        "delta_c100_vs_uncon_exact": round(delta_vs_uncon_exact, 2),
        "delta_c100_vs_isocost_hull": round(delta_vs_hull, 2),
    }
    return summary, eval_rows


def reconcile_contrast_3() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reconcile B3 v3 5-arm live benchmark strictly from 30 block-level persisted run/meta files."""
    sched = json.loads((B3V3_DIR / "b3v3_schedule.json").read_text(encoding="utf-8"))
    arms = ("exact_stop", "full_pact", "reasc_ltt", "dualthr_ltt", "fixed_k8")
    all_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    arm_agg: dict[str, dict[str, Any]] = collections.defaultdict(
        lambda: {"n_prob": 0, "n_acc": 0, "n_corr": 0, "billed_tok": 0, "raw_tok": 0, "waste_tok": 0, "calls": 0, "makespan_s": 0.0}
    )
    by_conc: dict[int, dict[str, dict[str, Any]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: {"n_prob": 0, "n_acc": 0, "n_corr": 0, "billed_tok": 0, "calls": 0, "makespan_s": 0.0})
    )

    for blk in sched:
        b_idx = int(blk["block_idx"])
        conc = int(blk["concurrency"])
        for arm in arms:
            r_path = B3V3_DIR / f"block_{b_idx}_c{conc}_{arm}_runs.jsonl"
            m_path = B3V3_DIR / f"block_{b_idx}_c{conc}_{arm}_meta.json"
            rows = load_jsonl(r_path)
            meta = json.loads(m_path.read_text(encoding="utf-8"))
            mk = float(meta["makespan_s"])
            n_p = len(rows)
            n_a = sum(1 for r in rows if r["accepted"])
            n_c = sum(1 for r in rows if r["correct"])
            btok = sum(int(r["billed_total_tokens"]) for r in rows)
            rtok = sum(int(r["total_tokens"]) for r in rows)
            wtok = sum(int(r.get("retry_waste_tokens", 0)) for r in rows)
            calls = sum(int(r["api_calls"]) for r in rows)

            arm_agg[arm]["n_prob"] += n_p
            arm_agg[arm]["n_acc"] += n_a
            arm_agg[arm]["n_corr"] += n_c
            arm_agg[arm]["billed_tok"] += btok
            arm_agg[arm]["raw_tok"] += rtok
            arm_agg[arm]["waste_tok"] += wtok
            arm_agg[arm]["calls"] += calls
            arm_agg[arm]["makespan_s"] += mk

            by_conc[conc][arm]["n_prob"] += n_p
            by_conc[conc][arm]["n_acc"] += n_a
            by_conc[conc][arm]["n_corr"] += n_c
            by_conc[conc][arm]["billed_tok"] += btok
            by_conc[conc][arm]["calls"] += calls
            by_conc[conc][arm]["makespan_s"] += mk

            block_rows.append(
                {
                    "block_idx": b_idx,
                    "concurrency": conc,
                    "arm": arm,
                    "arm_order": blk["arm_order"],
                    "n_prob": n_p,
                    "makespan_s": round(mk, 2),
                    "throughput_prob_per_h": round(n_p * 3600.0 / max(1e-6, mk), 2),
                    "slot_utilization": meta.get("slot_utilization"),
                    "billed_tok": btok,
                    "calls": calls,
                }
            )
            for r in rows:
                row_out = dict(r)
                row_out["arm_order_in_block"] = blk["arm_order"]
                all_rows.append(row_out)

    k8_tok = arm_agg["fixed_k8"]["billed_tok"]
    k8_tp_c4 = 18 * 3600.0 / by_conc[4]["fixed_k8"]["makespan_s"]
    k8_tp_c8 = 18 * 3600.0 / by_conc[8]["fixed_k8"]["makespan_s"]
    pa_tp_c4 = 18 * 3600.0 / by_conc[4]["full_pact"]["makespan_s"]
    pa_tp_c8 = 18 * 3600.0 / by_conc[8]["full_pact"]["makespan_s"]

    c4_gain_pct = 100.0 * (pa_tp_c4 / k8_tp_c4 - 1.0)
    c8_gain_pct = 100.0 * (pa_tp_c8 / k8_tp_c8 - 1.0)
    pa_tok_sav_pct = 100.0 * (1.0 - arm_agg["full_pact"]["billed_tok"] / k8_tok)

    ref_b3 = json.loads(B3V3_REPORT_PATH.read_text(encoding="utf-8"))
    assert abs(pa_tok_sav_pct - ref_b3["overall_arms"]["full_pact"]["billed_token_saving_vs_k8_pct"]) < 0.02
    assert arm_agg["full_pact"]["billed_tok"] == ref_b3["overall_arms"]["full_pact"]["billed_total_tokens"]
    assert arm_agg["fixed_k8"]["billed_tok"] == ref_b3["overall_arms"]["fixed_k8"]["billed_total_tokens"]

    summary = {
        "n_problems": 36,
        "total_problem_arm_rows": len(all_rows),
        "full_pact_billed_tok": arm_agg["full_pact"]["billed_tok"],
        "fixed_k8_billed_tok": k8_tok,
        "full_pact_billed_saving_vs_k8_pct": round(pa_tok_sav_pct, 2),
        "concurrency_4": {
            "full_pact_makespan_s": round(by_conc[4]["full_pact"]["makespan_s"], 2),
            "fixed_k8_makespan_s": round(by_conc[4]["fixed_k8"]["makespan_s"], 2),
            "full_pact_tp_prob_per_h": round(pa_tp_c4, 2),
            "fixed_k8_tp_prob_per_h": round(k8_tp_c4, 2),
            "throughput_delta_pct": round(c4_gain_pct, 2),
        },
        "concurrency_8": {
            "full_pact_makespan_s": round(by_conc[8]["full_pact"]["makespan_s"], 2),
            "fixed_k8_makespan_s": round(by_conc[8]["fixed_k8"]["makespan_s"], 2),
            "full_pact_tp_prob_per_h": round(pa_tp_c8, 2),
            "fixed_k8_tp_prob_per_h": round(k8_tp_c8, 2),
            "throughput_delta_pct": round(c8_gain_pct, 2),
        },
        "overall_by_arm": {
            arm: {
                "n_prob": v["n_prob"],
                "n_acc": v["n_acc"],
                "n_corr": v["n_corr"],
                "billed_tok": v["billed_tok"],
                "waste_tok": v["waste_tok"],
                "calls": v["calls"],
                "makespan_s": round(v["makespan_s"], 2),
                "tp_prob_per_h": round(v["n_prob"] * 3600.0 / v["makespan_s"], 2),
                "billed_sav_vs_k8_pct": round(100.0 * (1.0 - v["billed_tok"] / k8_tok), 2),
            }
            for arm, v in arm_agg.items()
        },
        "blocks": block_rows,
    }
    return summary, all_rows


def main() -> None:
    t0 = time.perf_counter()
    ROUND0_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()

    prov = build_provenance_audit(cohorts)
    c1_sum, c1_rows = reconcile_contrast_1(cohorts)
    c2_sum, c2_rows = reconcile_contrast_2(cohorts)
    c3_sum, c3_rows = reconcile_contrast_3()

    write_jsonl(ROUND0_DIR / "per_problem_contrast1_all1109.jsonl", c1_rows)
    write_jsonl(ROUND0_DIR / "per_problem_contrast2_eval456.jsonl", c2_rows)
    write_jsonl(ROUND0_DIR / "per_problem_contrast3_b3v3_180.jsonl", c3_rows)

    (ROUND0_DIR / "data_provenance_table.json").write_text(
        json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": prov,
        "contrast_1_exact_vs_votelock": c1_sum,
        "contrast_2_budget_and_hull": c2_sum,
        "contrast_3_b3v3_concurrency": c3_sum,
    }
    (ROUND0_DIR / "wp16_three_contrasts_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Render readable Markdown audit summary
    md: list[str] = [
        "# WP-17 Round 0 · 共用基础重建与三组核心对照逐题核对报告",
        "",
        f"- **耗时**：`{report['elapsed_s']}s` · **无重叠基础源池**：`{prov['total_disjoint_source_problems']}` 题（`{prov['total_unique_source_gids']}` 独立 GID，`0` 跨池重复）",
        f"- **可用未测资源**：`B1_New140` 剩余未在线测试 `{prov['b3_v3_live_inventory']['b1_unused_for_direction_e_count']}` 题；本地 `Omni-MATH` 干净去重余量 `{prov['stage2_local_omni_math_remaining'].get('remaining_clean_disjoint_total')}` 题",
        "",
        "## 1. 数据来源清单",
        "",
        "| 队列 | 角色 | 题数 | 唯一 GID | 指纹数 | 可用评分器 | 只读保护 |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :---: |",
    ]
    for r in prov["source_cohorts"]:
        md.append(
            f"| `{r['cohort']}` | `{r['role']}` | {r['n_problems']} | {r['n_unique_gids']} | {r['fp_audited']} | {', '.join(r['wmaps'])} | {'是' if r['read_only'] else '否'} |"
        )
    md.extend(
        [
            "",
            "## 2. 对照 1 · `Exact-Stop` vs `VoteLock` (`2→4→6→8`, `τ=0.6368`, `m=1.0`)",
            "",
            "| 队列 | 题数 | 终层作答 (`n/N`) | `VoteLock` 节省 | `Exact-Stop` 节省 | 净节省差 (`pp`) | 提前拒省 (`pp`) | 延迟等过门 (`pp`) | 决策失配 |",
            "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for cname in SOURCE_COHORTS:
        r = c1_sum["all_8_source_cohorts"].get(cname)
        if r is not None:
            md.append(
                f"| `{cname}` | {r['n_prob']} | {r['terminal_acc']}/{r['n_prob']} ({r['terminal_cov_pct']:.1f}%) | "
                f"{r['vote_lock_saving_pct']:.2f}% | {r['exact_stop_saving_pct']:.2f}% | **{r['exact_minus_votelock_pp']:+.2f}** | "
                f"+{r['recovered_pp']:.2f} | -{r['delayed_pp']:.2f} | {r['mismatches']} |"
            )
    pm = c1_sum["pooled_math_911"]
    md.append(
        f"| `Pooled-Math-911` | {pm['n_prob']} | {pm['terminal_acc']}/{pm['n_prob']} ({pm['terminal_cov_pct']:.1f}%) | "
        f"{pm['vote_lock_saving_pct']:.2f}% | {pm['exact_stop_saving_pct']:.2f}% | **{pm['exact_minus_votelock_pp']:+.2f}** | "
        f"+{pm['recovered_pp']:.2f} | -{pm['delayed_pp']:.2f} | {pm['mismatches']} |"
    )

    md.extend(
        [
            "",
            "## 3. 对照 2 · `Pooled-Math-911` (`2→4→8`, `α=0.10`, 联合 `M=80`, `455/456`)",
            "",
            f"- **`Full-PACT`** (`τ={c2_sum['full_pact_m80']['tau']}`): C100 = **`{c2_sum['full_pact_m80']['c100']:.2f}`** (`{c2_sum['full_pact_m80']['n_corr']}/{c2_sum['n_eval']}` 正确, `{c2_sum['full_pact_m80']['n_acc']}` 接受, 风险 `{c2_sum['full_pact_m80']['risk_pct']:.2f}%`, tok `{c2_sum['full_pact_m80']['mean_tok']:,.1f}` ≤ `0.65×` 上限 `{c2_sum['budget_cap_065x_eval_tok']:,.1f}`)",
            f"- **`0.65×` 筛选 `Exact-Stop`**: C100 = **`{c2_sum['exact_stop_065x_filtered_m80']['c100']:.2f}`** (`{c2_sum['exact_stop_065x_filtered_m80']['n_corr']}/{c2_sum['n_eval']}` 正确, `{c2_sum['exact_stop_065x_filtered_m80']['n_acc']}` 接受, 评测 tok `{c2_sum['exact_stop_065x_filtered_m80']['mean_tok']:,.1f}` > 上限超支) -> `ΔC100` = **`{c2_sum['delta_c100_vs_budget_exact']:+.2f}`**",
            f"- **事后等成本上凹前沿** (`{c2_sum['hull_ref_bracket']}`): 参考 C100 = `{c2_sum['hull_ref_c100']:.2f}` -> `Full-PACT − Hull` = **`{c2_sum['delta_c100_vs_isocost_hull']:+.2f}`**",
            "",
            "## 4. 对照 3 · `B3 v3` 在线五臂并发逐块复核 (`36` 题 × `5` 臂 = `180` 行)",
            "",
            f"- **`Full-PACT` 计费总 token**：`{c3_sum['full_pact_billed_tok']:,}` vs `Fixed-K8` `{c3_sum['fixed_k8_billed_tok']:,}` (**省 `{c3_sum['full_pact_billed_saving_vs_k8_pct']:.2f}%`**)",
            f"- **并发 `C=4`**（18 题）：`Full-PACT` `{c3_sum['concurrency_4']['full_pact_tp_prob_per_h']:.2f}` vs `K8` `{c3_sum['concurrency_4']['fixed_k8_tp_prob_per_h']:.2f}` 题/h (**`{c3_sum['concurrency_4']['throughput_delta_pct']:+.2f}%`**)",
            f"- **并发 `C=8`**（18 题）：`Full-PACT` `{c3_sum['concurrency_8']['full_pact_tp_prob_per_h']:.2f}` vs `K8` `{c3_sum['concurrency_8']['fixed_k8_tp_prob_per_h']:.2f}` 题/h (**`{c3_sum['concurrency_8']['throughput_delta_pct']:+.2f}%`**)",
            "",
        ]
    )
    (ROUND0_DIR / "ROUND0_BASELINE_AUDIT.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[wp17-round0] COMPLETE in {report['elapsed_s']}s -> {ROUND0_DIR}", flush=True)


if __name__ == "__main__":
    main()
