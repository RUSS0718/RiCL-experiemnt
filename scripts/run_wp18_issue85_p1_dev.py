"""Layer 2: DevMath-711 baseline reproduction, prototype attribution, LOSO, ablations & P1.5 Odd8.

Strictly offline (0 API / 0 GPU) and strictly read-only on:
  - ``results/track2-frozen200/``
  - ``results/pact_wp18/pilot300/``
  - Local prototype reference directory ``FullPACT-baselines/``

Outputs under ``results/pact_wp18/issue85_p1_dev/``:
  - ``dev_baselines_repro_diff.json``
  - ``loso_extrapolation.json``
  - ``ablations_and_10pct_diagnosis.json``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import datetime as dt
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    PRUNE_EPS,
    STABLE_GAP_EPS,
    assemble_trace_paths,
    audit_cluster_label_conflicts,
    build_fixed40_grid,
    evaluate_f2r_p0,
    evaluate_modern_baselines_p0,
    evaluate_odd_layer_certificate_p0,
    evaluate_policy_grid_p0,
    load_raw_score_rows,
    precompute_prefix_grid_states,
)
from ricl_experiment.pact.math_equivalence import online_prefix_cluster_answers
from scripts.run_pact_wp16_suite import MATH_SOURCE_COHORTS, _git_head
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp18_18_0_grading_audit import (
    _build_graded_seq,
    _grade_seq_traces,
    _load_full_ref_map,
)
from scripts.run_wp18_18_1_mainline_offline import (
    _arm_status_eval,
    _assemble_k_tensors,
    _make_group_split_positions,
    _sample_random_ks_by_gid,
    _uniform_mixture_for_budget,
)
from scripts.run_wp18_issue85_p0_audit import (
    EXPECTED_PROTOTYPE_PREFIXES,
    PROTOTYPE_DIR,
    _build_devmath_prob_and_trace_rows,
    _write_json,
)
from scripts.wp17_common import load_all_diagnostic_cohorts, sha256_file
from scripts.wp18_core import WP18_OUT_ROOT

OUT_DIR = WP18_OUT_ROOT / "issue85_p1_dev"
DEVMATH_COHORTS: tuple[str, ...] = tuple(c for c in MATH_SOURCE_COHORTS if c != "frozen200")
MAIN_COMPARE_ARMS: tuple[str, ...] = (
    "Stable",
    "P",
    "K2_then_Exact8",
    "K6",
    "ReASC_LTT",
    "DualThr_LTT",
    "K2_then_Exact6",
    "K4",
    "K8",
    "ASC_LTT",
    "ESC_LTT",
    "F2R2_LTT",
    "F2R3_LTT",
    "Random_K_mixture",
)


def load_devmath711_strict(
    cohorts: dict[str, dict[str, Any]] | None = None,
    *,
    wmap_key: str = "p_adapt",
    cohort_names: tuple[str, ...] = DEVMATH_COHORTS,
) -> dict[str, Any]:
    """Load and grade DevMath cohorts strictly via raw score validation and P0 assembly."""
    all_cohorts = cohorts if cohorts is not None else load_all_diagnostic_cohorts()
    pids: list[str] = []
    full_pids: list[str] = []
    gids: list[str] = []
    paths: list[list[dict[str, Any]]] = []
    scores: list[list[float]] = []
    refs: list[str | None] = []
    srcs: list[str] = []
    missing_wmap_cohorts: list[str] = []
    or_conflict_clusters = 0

    for cname in cohort_names:
        ds = all_cohorts[cname]
        if wmap_key not in ds["wmaps"]:
            missing_wmap_cohorts.append(cname)
            continue
        p_rows, t_rows = _build_devmath_prob_and_trace_rows(cname, ds)
        raw_rows = [{"trace_key": str(k), "ep1_prob": v} for k, v in ds["wmaps"][wmap_key].items()]
        raw_s_map, skip_k, pre_v = load_raw_score_rows(raw_rows)
        bun = assemble_trace_paths(
            p_rows,
            t_rows,
            raw_s_map,
            k_max=8,
            mode="strict",
            het_interleave=True,
            allow_extra_score_keys=(cname == "Hard-201"),
            pre_violations=pre_v,
            skipped_score_keys=skip_k,
        )
        ref_map = _load_full_ref_map(cname)
        for pid, gid, seq in zip(bun.pids, bun.gids, bun.paths, strict=True):
            ref = seq[0].get("reference_answer") or ref_map.get(str(pid))
            hits, _, _ = _grade_seq_traces(str(pid), seq, ref, angle_mode="strict", needs_audit_policy="keep_orig")
            gseq = _build_graded_seq(seq, hits)
            ws = [float(t["ep1_prob"]) for t in gseq]
            raws = [
                None if (is_truncated_trace(t) or t.get("skip_prm") or not t.get("extracted_answer")) else str(t["extracted_answer"])
                for t in gseq
            ]
            can8 = online_prefix_cluster_answers(raws, angle_mode="strict")
            or_conflict_clusters += int(audit_cluster_label_conflicts(gseq, can8)["n_conflicted_clusters"])
            pids.append(str(pid))
            full_pids.append(f"{cname}::{pid}")
            gids.append(str(gid))
            paths.append(gseq)
            scores.append(ws)
            refs.append(ref)
            srcs.append(cname)

    if len(set(gids)) != len(gids):
        raise AssertionError(f"Duplicate question_group_id in loaded pool: {len(set(gids))} != {len(gids)}")

    return {
        "pids": pids,
        "full_pids": full_pids,
        "gids": gids,
        "paths": paths,
        "scores": scores,
        "refs": refs,
        "srcs": srcs,
        "or_conflict_clusters": or_conflict_clusters,
        "missing_wmap_cohorts": missing_wmap_cohorts,
    }


def build_p0_arm_suite(
    pool: dict[str, Any],
    *,
    include_shadow_1e10: bool = False,
) -> dict[str, Any]:
    """Build P0-repaired (T, N) tensors for all 14 Layer-2 arms on a loaded pool."""
    paths = pool["paths"]
    gids = pool["gids"]
    scores = pool["scores"]
    pids = pool["pids"]
    refs = pool["refs"]

    taus_h8 = build_fixed40_grid(8, 1.0)
    taus_h6 = build_fixed40_grid(6, 1.0)
    taus_h4 = build_fixed40_grid(4, 1.0)
    taus_h2 = build_fixed40_grid(2, 1.0)

    pre_h8 = precompute_prefix_grid_states(paths, scores, (2, 4, 6, 8), 8, cluster_mode="v2_online", angle_mode="strict")
    pre_h6 = precompute_prefix_grid_states(paths, scores, (2, 4, 6), 6, cluster_mode="v2_online", angle_mode="strict")
    pre_h4 = precompute_prefix_grid_states(paths, scores, (2, 4), 4, cluster_mode="v2_online", angle_mode="strict")

    common_kw = {
        "cluster_mode": "v2_online",
        "angle_mode": "strict",
        "pids": pids,
        "refs": refs,
        "needs_audit_policy": "keep_orig",
    }

    arms: dict[str, dict[str, Any]] = {
        "Stable": evaluate_policy_grid_p0(
            paths, scores, (2, 4, 6, 8), 8, taus_h8, "S", het_tier1_agree=True, precomputed=pre_h8, **common_kw
        ),
        "P": evaluate_policy_grid_p0(
            paths, scores, (2, 4, 6, 8), 8, taus_h8, "P", het_tier1_agree=True, precomputed=pre_h8, **common_kw
        ),
        "K2_then_Exact8": evaluate_policy_grid_p0(
            paths, scores, (2, 4, 6, 8), 8, taus_h8, "K2_then_Exact_Stop", het_tier1_agree=True, precomputed=pre_h8, **common_kw
        ),
        "K8": evaluate_policy_grid_p0(
            paths, scores, (2, 4, 6, 8), 8, taus_h8, "Exact_Stop", het_tier1_agree=True, precomputed=pre_h8, **common_kw
        ),
        "Full8": evaluate_policy_grid_p0(
            paths, scores, (2, 4, 6, 8), 8, taus_h8, "Full", het_tier1_agree=True, precomputed=pre_h8, **common_kw
        ),
        "K6": evaluate_policy_grid_p0(
            paths, scores, (2, 4, 6), 6, taus_h6, "Exact_Stop", het_tier1_agree=True, precomputed=pre_h6, **common_kw
        ),
        "K2_then_Exact6": evaluate_policy_grid_p0(
            paths, scores, (2, 4, 6), 6, taus_h6, "K2_then_Exact_Stop", het_tier1_agree=True, precomputed=pre_h6, **common_kw
        ),
        "K4": evaluate_policy_grid_p0(
            paths, scores, (2, 4), 4, taus_h4, "Exact_Stop", het_tier1_agree=True, precomputed=pre_h4, **common_kw
        ),
        "F2R2_LTT": evaluate_f2r_p0(paths, gids, scores, taus_h8, m_repeat=2, horizon=8, batch_size=2, **common_kw),
        "F2R3_LTT": evaluate_f2r_p0(paths, gids, scores, taus_h8, m_repeat=3, horizon=8, batch_size=2, **common_kw),
    }

    modern = evaluate_modern_baselines_p0(paths, scores, (2, 4, 6, 8), taus_h8, horizon=8, **common_kw)
    arms["ASC_LTT"] = modern["ASC_LTT"]
    arms["ESC_LTT"] = modern["ESC_LTT"]
    arms["ReASC_LTT"] = modern["ReASC_LTT"]
    arms["DualThr_LTT"] = modern["DualThr_LTT"]

    # Fixed-budget Random_K tensors at horizon=8 grid
    k_tensors_h8: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        8: (arms["K8"]["acc"], arms["K8"]["corr"], arms["K8"]["tok"])
    }
    for k_hor in (2, 4, 6):
        rk = evaluate_policy_grid_p0(
            paths,
            scores,
            tuple(range(2, k_hor + 1, 2)),
            k_hor,
            taus_h8,
            "Exact_Stop",
            het_tier1_agree=True,
            **common_kw,
        )
        k_tensors_h8[k_hor] = (rk["acc"], rk["corr"], rk["tok"])

    extra: dict[str, Any] = {}
    if include_shadow_1e10:
        extra["Stable_shadow_1e10"] = evaluate_policy_grid_p0(
            paths,
            scores,
            (2, 4, 6, 8),
            8,
            taus_h8,
            "S",
            het_tier1_agree=True,
            gap_eps=1e-10,
            denom_eps=1e-10,
            precomputed=pre_h8,
            **common_kw,
        )

    return {
        "arms": arms,
        "k_tensors_h8": k_tensors_h8,
        "full_k8_tok_vec": arms["Full8"]["tok"][0],
        "taus_h8": np.asarray(taus_h8, dtype=np.float64),
        "taus_h6": np.asarray(taus_h6, dtype=np.float64),
        "taus_h4": np.asarray(taus_h4, dtype=np.float64),
        "taus_h2": np.asarray(taus_h2, dtype=np.float64),
        "pre_h8": pre_h8,
        "pre_h6": pre_h6,
        "common_kw": common_kw,
        **extra,
    }


def _evaluate_cell_20splits(
    suite: dict[str, Any],
    gids: list[str],
    *,
    alpha: float,
    cap: float | None,
    n_hypotheses: int,
    arm_names: Sequence[str] = MAIN_COMPARE_ARMS,
    ref_arm: str = "Stable",
    dual_use_cell_m: bool = True,
) -> dict[str, Any]:
    """Evaluate selected arms over the exact 20 GID splits matching dev_baselines.py."""
    arms = suite["arms"]
    k_tensors_h8 = suite["k_tensors_h8"]
    full_k8_vec = suite["full_k8_tok_vec"]

    rows: list[dict[str, dict[str, Any]]] = []
    for seed in range(20):
        ci, ei = _make_group_split_positions(gids, seed)
        b_cal = None if cap is None else float(cap) * float(np.mean(full_k8_vec[ci]))
        b_eval = None if cap is None else float(cap) * float(np.mean(full_k8_vec[ei]))
        ks = _sample_random_ks_by_gid(gids, _uniform_mixture_for_budget(cap), 1000 + seed)
        rand_tensors = _assemble_k_tensors(k_tensors_h8, ks)

        row: dict[str, dict[str, Any]] = {}
        for aname in arm_names:
            if aname == "Random_K_mixture":
                acc_m, corr_m, tok_m = rand_tensors
                nh = n_hypotheses
            else:
                arm_d = arms[aname]
                acc_m, corr_m, tok_m = arm_d["acc"], arm_d["corr"], arm_d["tok"]
                nh = n_hypotheses if (dual_use_cell_m or aname != "DualThr_LTT") else int(arm_d["n_hypotheses"])
            ev = _arm_status_eval(
                acc_m,
                corr_m,
                tok_m,
                ci,
                ei,
                alpha,
                n_hypotheses=nh,
                b_cal=b_cal,
                b_eval=b_eval,
            )
            row[aname] = {
                k: ev[k]
                for k in ("status", "chosen_idx", "c100", "mean_tok", "risk_pct", "coverage_pct")
            }
        rows.append(row)

    available = {nm: sum(r[nm]["status"] == "FEASIBLE" for r in rows) for nm in arm_names}
    fail_breakdown = {
        nm: dict(collections.Counter(r[nm]["status"] for r in rows if r[nm]["status"] != "FEASIBLE"))
        for nm in arm_names
    }
    paired: dict[str, Any] = {}
    for nm in arm_names:
        both = [
            (r[ref_arm], r[nm])
            for r in rows
            if r[ref_arm]["status"] == "FEASIBLE" and r[nm]["status"] == "FEASIBLE"
        ]
        if not both:
            continue
        vals = np.asarray(
            [
                [a["c100"], b["c100"], a["risk_pct"], b["risk_pct"], a["mean_tok"] / max(1e-12, b["mean_tok"])]
                for a, b in both
            ],
            dtype=np.float64,
        )
        means = vals.mean(axis=0).round(5).tolist()
        paired[nm] = {
            "jointly_feasible": len(both),
            "ref_c100": means[0],
            "other_c100": means[1],
            "delta_c100_pp": round(means[0] - means[1], 4),
            "ref_risk_pct": means[2],
            "other_risk_pct": means[3],
            "mean_ref_over_other_token_ratio": means[4],
            "ref_more_correct_splits": int(np.sum(vals[:, 0] > vals[:, 1])),
        }

    return {
        "alpha": alpha,
        "cap": cap,
        "n_hypotheses": n_hypotheses,
        "available": available,
        "failure_breakdown": fail_breakdown,
        "paired": paired,
        "splits": rows,
    }


def _check_prototype_directory(proto_dir: Path) -> dict[str, Any]:
    if not proto_dir.is_dir():
        return {"present": False, "all_matched": False, "files": {}}
    files_info: dict[str, Any] = {}
    all_ok = True
    for fname, exp_prefix in EXPECTED_PROTOTYPE_PREFIXES.items():
        fp = proto_dir / fname
        if not fp.is_file():
            files_info[fname] = {"exists": False, "matched": False}
            all_ok = False
            continue
        digest = sha256_file(fp)
        matched = digest.startswith(exp_prefix)
        all_ok = all_ok and matched
        files_info[fname] = {"exists": True, "sha256": digest, "expected_prefix": exp_prefix, "matched": matched}
    if not all_ok:
        raise AssertionError(f"Prototype SHA-256 mismatch detected under {proto_dir}: {files_info}")
    return {"present": True, "all_matched": True, "files": files_info}


def _compare_against_prototype_json(
    pool: dict[str, Any],
    suite: dict[str, Any],
    p0_cells: dict[str, Any],
    proto_dir: Path,
) -> dict[str, Any]:
    proto_hash_info = _check_prototype_directory(proto_dir)
    if not proto_hash_info["present"]:
        return {"prototype_hashes": proto_hash_info, "prototype_present": False}

    proto_json = json.loads((proto_dir / "dev_baselines.json").read_text(encoding="utf-8"))
    f2r_diff = {
        nm: {
            "official_p0": suite["arms"][nm]["meta"],
            "prototype_reference": proto_json["F2R"][nm],
        }
        for nm in ("F2R2_LTT", "F2R3_LTT")
    }

    # Item-level S attribution: P0 frozen (1e-11, 0.0) vs shadow (1e-10, 1e-10) + OR-merge trace labels
    s_p0 = suite["arms"]["Stable"]
    s_1e10 = suite["Stable_shadow_1e10"]
    tol_item_diffs: list[dict[str, Any]] = []
    n_tau, n_prob = s_p0["acc"].shape
    taus = suite["taus_h8"]
    for t_i in range(n_tau):
        for p_i in range(n_prob):
            a0, c0, k0, ans0 = bool(s_p0["acc"][t_i, p_i]), bool(s_p0["corr"][t_i, p_i]), int(s_p0["exit_k"][t_i, p_i]), s_p0["ans"][t_i][p_i]
            a1, c1, k1, ans1 = bool(s_1e10["acc"][t_i, p_i]), bool(s_1e10["corr"][t_i, p_i]), int(s_1e10["exit_k"][t_i, p_i]), s_1e10["ans"][t_i][p_i]
            if (a0, c0, k0, ans0) != (a1, c1, k1, ans1):
                tol_item_diffs.append(
                    {
                        "tau_idx": t_i,
                        "tau": float(taus[t_i]),
                        "problem_idx": p_i,
                        "full_pid": pool["full_pids"][p_i],
                        "gid": pool["gids"][p_i],
                        "p0_1e11": {"acc": a0, "corr": c0, "exit_k": k0, "ans": ans0},
                        "shadow_1e10": {"acc": a1, "corr": c1, "exit_k": k1, "ans": ans1},
                    }
                )

    # Cell & split diff against dev_baselines.json
    split_diffs_by_cell: dict[str, Any] = {}
    paired_side_by_side: dict[str, Any] = {}
    for tag in ("a0.15_cap0.65_m80", "a0.15_cap0.65_m320", "a0.1_cap0.65_m80", "a0.1_cap0.65_m320"):
        p0_cell = p0_cells[tag]
        old_cell = proto_json["cells"][tag]
        arm_diff_list: list[dict[str, Any]] = []
        for sp_idx, (r_new, r_old) in enumerate(zip(p0_cell["splits"], old_cell["splits"], strict=True)):
            for aname in MAIN_COMPARE_ARMS:
                dn = r_new[aname]
                do = r_old[aname]
                changed = [
                    k
                    for k in ("status", "chosen_idx", "c100", "coverage_pct", "risk_pct", "mean_tok")
                    if dn[k] != do[k]
                ]
                if changed:
                    arm_diff_list.append(
                        {
                            "split_idx": sp_idx,
                            "arm": aname,
                            "changed_fields": changed,
                            "official_p0": dn,
                            "prototype_reference": do,
                        }
                    )
        split_diffs_by_cell[tag] = {
            "n_arm_split_diffs": len(arm_diff_list),
            "counts_by_arm": dict(collections.Counter(d["arm"] for d in arm_diff_list)),
            "diffs": arm_diff_list,
        }
        paired_side_by_side[tag] = {
            "official_p0_available": p0_cell["available"],
            "prototype_available": old_cell["available"],
            "official_p0_paired": p0_cell["paired"],
            "prototype_paired": old_cell["paired"],
        }

    # Verify canonical-vs-OR-merge diffs on DevMath-711 paths (explanation of any baseline diff)
    or_vs_canon_by_arm: dict[str, int] = {}
    for aname in ("Stable", "P", "K6", "ReASC_LTT", "F2R2_LTT", "F2R3_LTT"):
        arm_d = suite["arms"][aname]
        acc_m, corr_m, exit_m, ans_m = arm_d["acc"], arm_d["corr"], arm_d["exit_k"], arm_d["ans"]
        or_diff_cnt = 0
        for p_i, seq in enumerate(pool["paths"]):
            can8 = online_prefix_cluster_answers(
                [None if (is_truncated_trace(t) or t.get("skip_prm") or not t.get("extracted_answer")) else str(t["extracted_answer"]) for t in seq],
                angle_mode="strict",
            )
            for t_i in range(acc_m.shape[0]):
                if not acc_m[t_i, p_i] or ans_m[t_i][p_i] is None:
                    continue
                ku = int(exit_m[t_i, p_i])
                or_ok = any(bool(t["correct"]) for t, c in zip(seq[:ku], can8[:ku], strict=True) if c == ans_m[t_i][p_i])
                if bool(corr_m[t_i, p_i]) != bool(or_ok):
                    or_diff_cnt += 1
        or_vs_canon_by_arm[aname] = or_diff_cnt

    return {
        "prototype_hashes": proto_hash_info,
        "prototype_present": True,
        "f2r_unfiltered_comparison": f2r_diff,
        "stable_1e11_vs_1e10_item_diffs_count": len(tol_item_diffs),
        "stable_1e11_vs_1e10_item_diffs_sample": tol_item_diffs[:30],
        "canonical_vs_or_merge_diffs_by_arm": or_vs_canon_by_arm,
        "split_diffs_by_cell": split_diffs_by_cell,
        "paired_side_by_side": paired_side_by_side,
    }


def _run_loso_and_pzs(
    cohorts: dict[str, dict[str, Any]],
    pool_adapt: dict[str, Any],
    suite_adapt: dict[str, Any],
) -> dict[str, Any]:
    """Run 6-fold Leave-One-Source-Out (LOSO) extrapolation + p_zs sensitivity."""
    loso_arms = (
        "Stable",
        "P",
        "K2_then_Exact8",
        "K6",
        "ReASC_LTT",
        "DualThr_LTT",
        "F2R2_LTT",
        "F2R3_LTT",
        "K4",
        "K8",
        "Random_K_mixture",
    )
    srcs = pool_adapt["srcs"]
    gids = pool_adapt["gids"]
    full_k8_vec = suite_adapt["full_k8_tok_vec"]

    cells_out: dict[str, Any] = {}
    for alpha, m_hyp in ((0.15, 80), (0.15, 320), (0.10, 80), (0.10, 320)):
        folds: dict[str, dict[str, Any]] = {}
        for fold_idx, holdout in enumerate(DEVMATH_COHORTS):
            eval_pos = np.asarray([i for i, s in enumerate(srcs) if s == holdout], dtype=np.int64)
            cal_pos = np.asarray([i for i, s in enumerate(srcs) if s != holdout], dtype=np.int64)
            if not {gids[i] for i in cal_pos}.isdisjoint(gids[i] for i in eval_pos):
                raise AssertionError(f"LOSO GID leakage in fold={holdout}")

            b_cal = 0.65 * float(np.mean(full_k8_vec[cal_pos]))
            b_eval = 0.65 * float(np.mean(full_k8_vec[eval_pos]))
            ks = _sample_random_ks_by_gid(gids, _uniform_mixture_for_budget(0.65), 4000 + fold_idx)
            rand_t = _assemble_k_tensors(suite_adapt["k_tensors_h8"], ks)

            fold_arms: dict[str, Any] = {}
            for aname in loso_arms:
                if aname == "Random_K_mixture":
                    acc_m, corr_m, tok_m = rand_t
                else:
                    arm_d = suite_adapt["arms"][aname]
                    acc_m, corr_m, tok_m = arm_d["acc"], arm_d["corr"], arm_d["tok"]
                ev = _arm_status_eval(
                    acc_m, corr_m, tok_m, cal_pos, eval_pos, alpha, n_hypotheses=m_hyp, b_cal=b_cal, b_eval=b_eval
                )
                fold_arms[aname] = {
                    k: ev[k]
                    for k in ("status", "chosen_idx", "c100", "coverage_pct", "risk_pct", "mean_tok")
                }
            folds[holdout] = {"n_cal": len(cal_pos), "n_eval": len(eval_pos), "arms": fold_arms}

        summary_by_arm: dict[str, Any] = {}
        for aname in loso_arms:
            feas_rows = [(cname, folds[cname]["arms"][aname]) for cname in DEVMATH_COHORTS if folds[cname]["arms"][aname]["status"] == "FEASIBLE"]
            fails = {cname: folds[cname]["arms"][aname]["status"] for cname in DEVMATH_COHORTS if folds[cname]["arms"][aname]["status"] != "FEASIBLE"}
            summary_by_arm[aname] = {
                "n_feasible_folds": len(feas_rows),
                "failures_by_cohort": fails,
                "mean_feasible_c100": round(float(np.mean([r["c100"] for _, r in feas_rows])), 3) if feas_rows else None,
                "mean_feasible_risk_pct": round(float(np.mean([r["risk_pct"] for _, r in feas_rows if r["risk_pct"] is not None])), 3) if feas_rows else None,
                "mean_feasible_tok": round(float(np.mean([r["mean_tok"] for _, r in feas_rows])), 1) if feas_rows else None,
                "worst_group_feasible": min(
                    ({"cohort": c, "c100": r["c100"], "risk_pct": r["risk_pct"]} for c, r in feas_rows),
                    key=lambda x: x["c100"],
                    default=None,
                ),
            }
        cells_out[f"a{alpha}_cap0.65_m{m_hyp}"] = {"folds": folds, "summary_by_arm": summary_by_arm}

    # p_zs sensitivity on cohorts with p_zs available
    pzs_cohorts = tuple(c for c in DEVMATH_COHORTS if "p_zs" in cohorts[c]["wmaps"])
    missing_pzs = [c for c in DEVMATH_COHORTS if "p_zs" not in cohorts[c]["wmaps"]]
    pool_pzs = load_devmath711_strict(cohorts, wmap_key="p_zs", cohort_names=pzs_cohorts)
    suite_pzs = build_p0_arm_suite(pool_pzs)
    pzs_arms = ("Stable", "P", "K2_then_Exact8", "K6", "ReASC_LTT", "F2R2_LTT", "F2R3_LTT")
    pzs_20splits = {
        f"a0.15_cap0.65_m{m_hyp}": _evaluate_cell_20splits(
            suite_pzs,
            pool_pzs["gids"],
            alpha=0.15,
            cap=0.65,
            n_hypotheses=m_hyp,
            arm_names=pzs_arms,
        )
        for m_hyp in (80, 320)
    }
    for cell_v in pzs_20splits.values():
        cell_v.pop("splits", None)

    return {
        "loso_cohorts": list(DEVMATH_COHORTS),
        "loso_cells": cells_out,
        "p_zs_sensitivity": {
            "available_cohorts": list(pzs_cohorts),
            "missing_cohorts": missing_pzs,
            "n_problems": len(pool_pzs["paths"]),
            "or_conflict_clusters": pool_pzs["or_conflict_clusters"],
            "cells_20splits": pzs_20splits,
        },
    }


def _make_within_stratum_shuffled_pool(pool: dict[str, Any], seed: int = 20261215) -> tuple[list[list[dict[str, Any]]], list[list[float]]]:
    """Shuffle trace arrival order strictly within each (A_j, B_j) arrival stratum."""
    rng = np.random.default_rng(seed)
    shuf_paths: list[list[dict[str, Any]]] = []
    shuf_scores: list[list[float]] = []
    for seq, ws in zip(pool["paths"], pool["scores"], strict=True):
        n_tr = []
        n_ws = []
        for idx in range(0, len(seq), 2):
            if idx + 1 < len(seq) and bool(rng.integers(0, 2)):
                n_tr.extend([seq[idx + 1], seq[idx]])
                n_ws.extend([ws[idx + 1], ws[idx]])
            else:
                n_tr.extend(seq[idx : idx + 2])
                n_ws.extend(ws[idx : idx + 2])
        shuf_paths.append(n_tr)
        shuf_scores.append(n_ws)
    return shuf_paths, shuf_scores


def _run_ablations_and_10pct_and_odd8(
    pool: dict[str, Any],
    suite: dict[str, Any],
    p0_cells: dict[str, Any],
) -> dict[str, Any]:
    """Run P1.2 structural ablations, fixed-tau & LTT grids, 10% diagnosis & P1.5 Odd8 savings."""
    paths = pool["paths"]
    scores = pool["scores"]
    gids = pool["gids"]
    pre_h8 = suite["pre_h8"]
    pre_h6 = suite["pre_h6"]
    common_kw = suite["common_kw"]
    taus_h8 = suite["taus_h8"]
    taus_h6 = suite["taus_h6"]
    full_k8_vec = suite["full_k8_tok_vec"]

    # Odd8 certificate + parity assertion
    odd8_res = evaluate_odd_layer_certificate_p0(paths, scores, taus_h8, horizon=8, het_tier1_agree=True, **common_kw)

    # Structural variants at H=8
    variant_specs_h8: tuple[tuple[str, str, bool], ...] = (
        ("P", "P", True),
        ("S", "S", True),
        ("S_lead_gap_only", "S_lead_gap_only", True),
        ("S_denom_only", "S_denom_only", True),
        ("S_het_k2_off", "S", False),
        ("P_het_k2_off", "P", False),
        ("P_no_early_reject", "P_no_early_reject", True),
        ("Reject_Only", "Reject_Only", True),
        ("Exact_Stop_H8", "Exact_Stop", True),
        ("Full_H8", "Full", True),
    )
    h8_variants: dict[str, dict[str, Any]] = {}
    for vname, pol_name, het_k2 in variant_specs_h8:
        h8_variants[vname] = evaluate_policy_grid_p0(
            paths, scores, (2, 4, 6, 8), 8, taus_h8, pol_name, het_tier1_agree=het_k2, precomputed=pre_h8, **common_kw
        )
    h8_variants["Odd8"] = odd8_res

    shuf_paths, shuf_scores = _make_within_stratum_shuffled_pool(pool, seed=20261215)
    h8_variants["WithinStratumShuffle_S"] = evaluate_policy_grid_p0(
        shuf_paths, shuf_scores, (2, 4, 6, 8), 8, taus_h8, "S", het_tier1_agree=True, **common_kw
    )

    h6_variants: dict[str, dict[str, Any]] = {}
    for vname, pol_name, het_k2 in (
        ("P_H6", "P", True),
        ("S_H6", "S", True),
        ("K2_then_Exact_H6", "K2_then_Exact_Stop", True),
        ("Exact_Stop_H6", "Exact_Stop", True),
        ("Full_H6", "Full", True),
    ):
        h6_variants[vname] = evaluate_policy_grid_p0(
            paths, scores, (2, 4, 6), 6, taus_h6, pol_name, het_tier1_agree=het_k2, precomputed=pre_h6, **common_kw
        )

    # 1. Fixed-threshold summary across pooled 711 problems
    fixed_tau_summary: dict[str, Any] = {}
    for tau_target in (0.40, 0.50, 0.60):
        idx = int(np.argmin(np.abs(taus_h8 - tau_target)))
        tau_val = float(taus_h8[idx])
        per_v: dict[str, Any] = {}
        for vname, vd in h8_variants.items():
            acc_v = vd["acc"][idx]
            corr_v = acc_v & vd["corr"][idx]
            tok_v = vd["tok"][idx]
            n_acc = int(np.sum(acc_v))
            n_corr = int(np.sum(corr_v))
            per_v[vname] = {
                "c100": round(100.0 * n_corr / len(paths), 3),
                "w100": round(100.0 * (n_acc - n_corr) / len(paths), 3),
                "risk_pct": round(100.0 * (n_acc - n_corr) / n_acc, 3) if n_acc > 0 else None,
                "coverage_pct": round(100.0 * n_acc / len(paths), 3),
                "mean_tok": round(float(np.mean(tok_v)), 1),
            }
        fixed_tau_summary[f"tau_nearest_{tau_target:.2f} (idx={idx}, tau={tau_val:.6f})"] = per_v

    # Fixed-tP replay across 20 splits (15% / 0.65x, M=80 & M=320)
    fixed_tp_replays: dict[str, Any] = {}
    for m_hyp in (80, 320):
        p_splits = p0_cells[f"a0.15_cap0.65_m{m_hyp}"]["splits"]
        compare_arms = ("P", "S", "S_lead_gap_only", "S_denom_only", "S_het_k2_off", "Odd8")
        per_arm_rows: dict[str, list[dict[str, float]]] = collections.defaultdict(list)
        for sp_i in range(20):
            _, ei = _make_group_split_positions(gids, sp_i)
            idx_p = int(p_splits[sp_i]["P"]["chosen_idx"])
            if idx_p < 0:
                continue
            for vname in compare_arms:
                vd = h8_variants[vname]
                acc_v = vd["acc"][idx_p, ei]
                corr_v = acc_v & vd["corr"][idx_p, ei]
                tok_v = vd["tok"][idx_p, ei]
                n_acc = int(np.sum(acc_v))
                n_corr = int(np.sum(corr_v))
                n_eval = len(ei)
                per_arm_rows[vname].append(
                    {
                        "c100": 100.0 * n_corr / n_eval,
                        "w100": 100.0 * (n_acc - n_corr) / n_eval,
                        "risk_pct": (100.0 * (n_acc - n_corr) / n_acc) if n_acc > 0 else 0.0,
                        "mean_tok": float(np.mean(tok_v)),
                    }
                )
        fixed_tp_replays[f"a0.15_cap0.65_m{m_hyp}"] = {
            vname: {
                k: round(float(np.mean([r[k] for r in rows])), 4)
                for k in ("c100", "w100", "risk_pct", "mean_tok")
            }
            for vname, rows in per_arm_rows.items()
        }

    # 2. Full LTT ablation grid: H in {6,8}, alpha in {0.10, 0.15}, cap in {0.55, 0.65, 0.75, 0.85, None}, M in {12, 40, 80, 320}
    ltt_grid_summary: dict[str, Any] = {}
    grid_h8_names = ("S", "P", "S_lead_gap_only", "S_denom_only", "S_het_k2_off", "Odd8", "WithinStratumShuffle_S")
    grid_h6_names = ("S_H6", "P_H6", "K2_then_Exact_H6", "Exact_Stop_H6")
    for alpha in (0.15, 0.10):
        for cap in (0.55, 0.65, 0.75, 0.85, None):
            cap_lbl = "unconstrained" if cap is None else f"{cap:.2f}x"
            for m_hyp in (12, 40, 80, 320):
                cell_stats: dict[str, Any] = {}
                for grp_lbl, src_dict in (("H8", {k: h8_variants[k] for k in grid_h8_names}), ("H6", {k: h6_variants[k] for k in grid_h6_names})):
                    _ = grp_lbl
                    for vname, vd in src_dict.items():
                        feas_c100: list[float] = []
                        feas_risk: list[float] = []
                        feas_tok: list[float] = []
                        fail_c: collections.Counter[str] = collections.Counter()
                        for seed in range(20):
                            ci, ei = _make_group_split_positions(gids, seed)
                            b_cal = None if cap is None else float(cap) * float(np.mean(full_k8_vec[ci]))
                            b_eval = None if cap is None else float(cap) * float(np.mean(full_k8_vec[ei]))
                            ev = _arm_status_eval(
                                vd["acc"], vd["corr"], vd["tok"], ci, ei, alpha, n_hypotheses=m_hyp, b_cal=b_cal, b_eval=b_eval
                            )
                            if ev["status"] == "FEASIBLE":
                                feas_c100.append(float(ev["c100"]))
                                if ev["risk_pct"] is not None:
                                    feas_risk.append(float(ev["risk_pct"]))
                                feas_tok.append(float(ev["mean_tok"]))
                            else:
                                fail_c[ev["status"]] += 1
                        cell_stats[vname] = {
                            "n_feasible": len(feas_c100),
                            "mean_c100": round(float(np.mean(feas_c100)), 3) if feas_c100 else None,
                            "mean_risk_pct": round(float(np.mean(feas_risk)), 3) if feas_risk else None,
                            "mean_tok": round(float(np.mean(feas_tok)), 1) if feas_tok else None,
                            "failures": dict(fail_c),
                        }
                ltt_grid_summary[f"a{alpha}_{cap_lbl}_m{m_hyp}"] = cell_stats

    # 3. 10% / 0.65x per-split failure diagnosis (M=80 and M=320)
    ten_pct_diag: dict[str, Any] = {}
    for m_hyp in (80, 320):
        cell = p0_cells[f"a0.1_cap0.65_m{m_hyp}"]
        per_arm_splits = {
            aname: [sp[aname]["status"] for sp in cell["splits"]]
            for aname in ("Stable", "P", "K2_then_Exact8", "K6", "ReASC_LTT", "F2R3_LTT", "DualThr_LTT")
        }
        ten_pct_diag[f"a0.1_cap0.65_m{m_hyp}"] = {
            "failure_counts_by_arm": {k: dict(collections.Counter(s for s in v if s != "FEASIBLE")) for k, v in per_arm_splits.items()},
            "per_split_statuses": per_arm_splits,
        }

    # 4. P1.5 Odd8 savings across calibrated P working points
    odd8_savings_summary: dict[str, Any] = {}
    p_base = odd8_res["base_p"]
    for alpha in (0.15, 0.10):
        for cap in (0.65, 0.55):
            for m_hyp in (80, 320):
                sav_list: list[float] = []
                for seed in range(20):
                    ci, ei = _make_group_split_positions(gids, seed)
                    b_cal = float(cap) * float(np.mean(full_k8_vec[ci]))
                    b_eval = float(cap) * float(np.mean(full_k8_vec[ei]))
                    ev = _arm_status_eval(
                        p_base["acc"], p_base["corr"], p_base["tok"], ci, ei, alpha, n_hypotheses=m_hyp, b_cal=b_cal, b_eval=b_eval
                    )
                    if ev["status"] == "FEASIBLE":
                        j = int(ev["chosen_idx"])
                        p_sum = float(np.sum(p_base["tok"][j, ei]))
                        o_sum = float(np.sum(odd8_res["tok"][j, ei]))
                        sav_list.append(100.0 * (1.0 - o_sum / max(1e-12, p_sum)))
                odd8_savings_summary[f"a{alpha}_cap{cap}_m{m_hyp}"] = {
                    "n_feasible_p": len(sav_list),
                    "min_savings_pct": round(float(np.min(sav_list)), 4) if sav_list else None,
                    "mean_savings_pct": round(float(np.mean(sav_list)), 4) if sav_list else None,
                    "max_savings_pct": round(float(np.max(sav_list)), 4) if sav_list else None,
                }

    return {
        "fixed_tau_summary": fixed_tau_summary,
        "fixed_tp_ablation_20splits": fixed_tp_replays,
        "ltt_ablation_grid": ltt_grid_summary,
        "ten_pct_failure_diagnosis": ten_pct_diag,
        "p15_odd8": {
            "global_integrity": odd8_res["integrity"],
            "savings_at_p_working_points": odd8_savings_summary,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Layer 2 DevMath-711 offline reproduction & ablations.")
    parser.add_argument("--prototype-dir", type=Path, default=PROTOTYPE_DIR, help="Read-only prototype folder.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()
    pool = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    suite = build_p0_arm_suite(pool, include_shadow_1e10=True)

    cells_spec = ((0.15, 0.65, 80), (0.15, 0.65, 320), (0.10, 0.65, 80), (0.10, 0.65, 320))
    p0_cells = {
        f"a{a}_cap{cap}_m{m}": _evaluate_cell_20splits(
            suite, pool["gids"], alpha=a, cap=cap, n_hypotheses=m, dual_use_cell_m=True
        )
        for a, cap, m in cells_spec
    }

    repro_diff = _compare_against_prototype_json(pool, suite, p0_cells, args.prototype_dir)
    _write_json(
        args.out_dir / "dev_baselines_repro_diff.json",
        {
            "git_head": _git_head(),
            "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
            "n_problems": len(pool["paths"]),
            "n_unique_gids": len(set(pool["gids"])),
            "or_conflict_clusters": pool["or_conflict_clusters"],
            "official_p0_tolerances": {"gap_eps": STABLE_GAP_EPS, "denom_eps": 0.0, "prune_eps": PRUNE_EPS},
            **repro_diff,
        },
    )

    loso_payload = _run_loso_and_pzs(cohorts, pool, suite)
    _write_json(args.out_dir / "loso_extrapolation.json", loso_payload)

    ablations_payload = _run_ablations_and_10pct_and_odd8(pool, suite, p0_cells)
    _write_json(args.out_dir / "ablations_and_10pct_diagnosis.json", ablations_payload)

    print(
        f"[layer2-p1-dev] COMPLETE in {time.perf_counter() - t0:.2f}s -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
