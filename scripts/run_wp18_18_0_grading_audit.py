"""WP-18 §18.0 Unified Mathematical Grading Audit, Version Diff Table, Prefix Invariance, and Billing Ledger.

Strictly offline (0 API / 0 GPU) and strictly read-only on:
  - ``results/track2-frozen200/``
  - ``results/pact_wp17/`` (including ``stage2_*``)
  - ``results/pact_wp17_grading_audit/``
  - ``results/pact_wp18/round1/``

Writes exclusively to ``results/pact_wp18/stage18_0_audit/``:
  - ``stage18_0_audit_report.json``
  - ``STAGE18_0_AUDIT_REPORT.md``
  - ``grading_version_diff_table.jsonl``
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

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact.math_equivalence import (
    offline_grade_math_answer,
    online_prefix_cluster_answers,
)
from scripts.build_wp18_round1_dataset import FROZEN_COST_RATES_USD, ROUND1_DIR
from scripts.run_pact_wp16_suite import MATH_SOURCE_COHORTS, _git_head, _load_problem_texts_and_fps
from scripts.run_wp17_math_grading_audit import ANSWER_KEY_PATHS
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp17_stage2_eval import _cohort_to_paths_and_splits
from scripts.run_wp18_round1_1_p0_audit import (
    AUDIT_OVERRIDES,
    BAD_REF_PIDS,
    INCOMPLETE_OR_AMBIG_PIDS,
)
from scripts.run_wp18_round1_collect import (
    BLIND_SOLVE_PATH,
    PRM_DIR,
    TRACES_PATH,
    VERIFY_PRIMARY_PATH,
    WRONG_CTRL_PATH,
)
from scripts.run_wp18_round1_eval import compute_call_cost_usd
from scripts.wp16_evaluators import evaluate_5arm_paths
from scripts.wp16_experiments import _clipped_sfn, _extract_paths_and_gids
from scripts.wp17_common import (
    WP17_OUT_ROOT,
    load_all_diagnostic_cohorts,
    load_jsonl,
    sha256_file,
    write_jsonl,
)
from scripts.wp18_core import WP18_OUT_ROOT, clip01, evaluate_sfpg_for_path, fixed40_taus

OUT_DIR = WP18_OUT_ROOT / "stage18_0_audit"
OLD_AUDIT_JSON = REPO_ROOT / "results" / "pact_wp17_grading_audit" / "wp17_math_grading_audit.json"
OLD_STAGE2_AUDIT_JSON = REPO_ROOT / "results" / "pact_wp17_grading_audit" / "wp17_stage2_math_audit.json"
MATH_EQ_PATH = REPO_ROOT / "src" / "ricl_experiment" / "pact" / "math_equivalence.py"
HARD310_KEY_PATH = Path(r"D:\project\RiCL_experiment\data\track3-hard310\answer_key.jsonl")

STAGE2_DATA_DIR = WP17_OUT_ROOT / "stage2_datasets"
STAGE2_TRACES_DIR = WP17_OUT_ROOT / "stage2_traces"

MANUAL_DISPUTE_NOTES: dict[tuple[str, str], dict[str, str]] = {
    ("Hard-201", "omnimath__test_03219"): {
        "category": "angle_bare_number_vs_radian",
        "math_verification": (
            "In triangle ABC with IG || AB and beta = 2*arctan(1/3), tan(beta/2)=1/3 => sin(beta)=3/5, cos(beta)=4/5. "
            "IG || AB implies r = h_c / 3 = (a sin beta)/3 = 2*Area/(a+b+c), yielding c = (a+b)/2 and alpha = 90 degrees = pi/2 radians."
        ),
        "strict_rule_behavior": (
            r"Under angle_mode='strict', '\frac{\pi}{2}\text{ radians }(=90^\circ)' merges with '\frac{\pi}{2}', "
            r"while bare '90' remains separate (no implicit bare-number degree unit conversion). "
            r"Thus K4 has two competing clusters ('90' vs '\pi/2') -> enters J and flips in G."
        ),
        "permissive_rule_behavior": (
            "Under angle_mode='permissive_bare_deg', bare '90' merges with '\\pi/2', collapsing K4 into one unanimous cluster "
            "so the problem commits immediately at S and exits J."
        ),
    },
    ("P1_Blind120", "omni_70_75__008"): {
        "category": "solution_set_and_conjunction",
        "math_verification": (
            "Powers-of-2 arithmetic-difference colouring Ramsey bound: for k=1 and k=2 colors, any colouring of Z "
            "forces arbitrarily long monochromatic arithmetic progressions whose consecutive differences are powers of 2; "
            "for k>=3, valid colourings exist that avoid a 2023-term monochromatic progression, so the exact solution set is {1, 2} ('1 \\text{ and } 2')."
        ),
        "strict_rule_behavior": (
            r"Previously '1 \text{ and } 2' was not split on top-level '\text{and}', falsely grading 'k=1,2', '\{1,2\}', '1,2' as INCORRECT "
            r"and '2 (i.e. k in {1,2})' as INCORRECT. Fixed in v2: 'k=1,2', '\{1,2\}', '1,2' -> CORRECT; ambiguous explanatory text -> NEEDS_AUDIT."
        ),
        "permissive_rule_behavior": "Identical to strict.",
    },
    ("B1_New140", "b260_omni_50_55__037"): {
        "category": "tuple_disjunction_equivalence",
        "math_verification": (
            "m^2 = 1! + ... + n! over positive integers: n=1 -> 1=1^2; n=2 -> 3 (no); n=3 -> 9=3^2; "
            "n=4 -> 33 (no); n>=5 -> last digit is 3 (since 5! divides tail => ends in 3 mod 10, impossible for squares). "
            "Exact solution set of ordered pairs is {(1,1), (3,3)}."
        ),
        "strict_rule_behavior": (
            r"Previously '(1,1) \text{or} (3,3)' was NOT split on top-level '\text{or}' and unordered collection comparator did not recurse into tuples, "
            r"creating a spurious cluster split against '(m,n)=(1,1),(3,3)' and '(1,1), (3,3)' and producing a false J and false G-F flip. "
            r"Fixed in v2: all '(1,1), (3,3)' variants cluster together and grade CORRECT; problem commits at S with 0 false flip."
        ),
        "permissive_rule_behavior": "Identical to strict.",
    },
    ("Math_Omni_Disjoint", "Math_Omni_Disjoint__0474"): {
        "category": "legacy_comma_list_stripping_bug",
        "math_verification": (
            "Reference answer is the 4-element unordered list of 3-digit Armstrong numbers '153, 370, 371, 407'. "
            "Traces recorded extracted_answer='153370371407' (a single 12-digit concatenation produced by legacy comma stripping)."
        ),
        "strict_rule_behavior": (
            "Legacy grader stripped list commas and marked '153370371407' == '153, 370, 371, 407' as True (7 traces). "
            "Symbolic v2 strictly distinguishes spaced lists from unspaced thousands-grouped numbers and classifies '153370371407' vs '153, 370, 371, 407' as INCORRECT (provably_unequal)."
        ),
        "permissive_rule_behavior": "Identical to strict.",
    },
}


def _load_full_ref_map(cname: str) -> dict[str, str]:
    if cname == "Hard-201":
        if HARD310_KEY_PATH.is_file():
            return {
                str(r["problem_id"]): str(r["reference_answer"])
                for r in load_jsonl(HARD310_KEY_PATH)
                if r.get("problem_id") is not None and r.get("reference_answer") is not None
            }
        return {}
    p = ANSWER_KEY_PATHS.get(cname)
    if p is None or not p.is_file():
        return {}
    return {
        str(r["problem_id"]): str(r["reference_answer"])
        for r in load_jsonl(p)
        if r.get("problem_id") is not None and r.get("reference_answer") is not None
    }


def _grade_seq_traces(
    pid: str,
    seq: list[dict[str, Any]],
    ref: str | None,
    *,
    angle_mode: str = "strict",
    audit_overrides: dict[str, Any] | None = None,
    needs_audit_policy: str = "keep_orig",
) -> tuple[list[bool], list[str], dict[str, int]]:
    """Grade 8 traces under symbolic v2 with explicit NEEDS_AUDIT boundary handling."""
    out_corr: list[bool] = []
    statuses: list[str] = []
    counts = {"f2t": 0, "t2f": 0, "f2na": 0, "t2na": 0, "valid": 0, "valid_with_ref": 0}
    for t in seq:
        orig_c = bool(t.get("correct"))
        ext = t.get("extracted_answer")
        if is_truncated_trace(t) or not ext or not str(ext).strip():
            out_corr.append(False)
            statuses.append("TRUNCATED_OR_EMPTY")
            continue
        counts["valid"] += 1
        eff_ref = t.get("reference_answer") or ref
        if eff_ref is None or not str(eff_ref).strip():
            out_corr.append(orig_c)
            statuses.append("NO_REF")
            continue
        counts["valid_with_ref"] += 1
        gres = offline_grade_math_answer(
            str(ext),
            str(eff_ref),
            problem_id=pid,
            audit_overrides=audit_overrides,
            angle_mode=angle_mode,
        )
        statuses.append(gres.status)
        if gres.status == "CORRECT":
            new_c = True
            if not orig_c:
                counts["f2t"] += 1
        elif gres.status == "INCORRECT":
            new_c = False
            if orig_c:
                counts["t2f"] += 1
        else:
            if not orig_c:
                counts["f2na"] += 1
            else:
                counts["t2na"] += 1
            if needs_audit_policy == "keep_orig":
                new_c = orig_c
            elif needs_audit_policy == "optimistic":
                new_c = True
            elif needs_audit_policy == "conservative":
                new_c = False
            else:
                raise ValueError(f"Unknown needs_audit_policy: {needs_audit_policy!r}")
        out_corr.append(new_c)
    return out_corr, statuses, counts


def _build_graded_seq(seq: list[dict[str, Any]], corr_list: list[bool]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t, nc in zip(seq, corr_list, strict=True):
        nt = dict(t)
        nt["correct"] = bool(nc)
        out.append(nt)
    return out


def _audit_cohort_versions(
    cname: str,
    pids: list[str],
    gids: list[str],
    paths: list[list[dict[str, Any]]],
    scores_list: list[list[float]],
    ref_map: dict[str, str],
    text_map: dict[str, str],
    old_cohort_snapshot: dict[str, Any] | None,
    *,
    het_tier1_agree: bool = True,
    audit_overrides: dict[str, Any] | None = None,
    tau_diag: float = 0.40,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run full version comparison, Exact-Stop K4/K6/K8 invariance checks, and problem-level diff extraction."""
    old_j_set = set((old_cohort_snapshot or {}).get("v2_cluster_and_sym_grade", {}).get("J_pids", []))
    old_gf_set = set((old_cohort_snapshot or {}).get("v2_cluster_and_sym_grade", {}).get("g_minus_f_pos_pids", []))

    seq_orig_all: list[list[dict[str, Any]]] = []
    seq_v2_strict_all: list[list[dict[str, Any]]] = []
    seq_v2_perm_all: list[list[dict[str, Any]]] = []

    diff_rows: list[dict[str, Any]] = []
    trace_totals = collections.Counter()
    mixed_cluster_pids: list[dict[str, Any]] = []
    t2f_examples: list[dict[str, Any]] = []
    f2t_examples: list[dict[str, Any]] = []
    permissive_flip_pids: list[str] = []

    sfpg_orig_recs: list[dict[str, Any]] = []
    sfpg_v2_recs: list[dict[str, Any]] = []
    sfpg_perm_recs: list[dict[str, Any]] = []
    sfpg_opt_recs: list[dict[str, Any]] = []
    sfpg_cons_recs: list[dict[str, Any]] = []

    for pid, gid, seq_full, ws in zip(pids, gids, paths, scores_list, strict=True):
        seq = [dict(t) for t in seq_full[:8]]
        ref = seq[0].get("reference_answer") or ref_map.get(pid)
        raw_ans = [
            None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"])
            for t in seq
        ]
        cl_v2 = online_prefix_cluster_answers(raw_ans)
        for k_chk in range(1, len(raw_ans) + 1):
            assert online_prefix_cluster_answers(raw_ans[:k_chk]) == cl_v2[:k_chk], (
                f"Lemma 1 prefix invariance violation on {cname}/{pid}@{k_chk}"
            )

        corr_strict, st_strict, cnt_s = _grade_seq_traces(
            pid, seq, ref, angle_mode="strict", audit_overrides=audit_overrides, needs_audit_policy="keep_orig"
        )
        corr_perm, st_perm, _cnt_p = _grade_seq_traces(
            pid, seq, ref, angle_mode="permissive_bare_deg", audit_overrides=audit_overrides, needs_audit_policy="keep_orig"
        )
        corr_opt, _, _ = _grade_seq_traces(
            pid, seq, ref, angle_mode="strict", audit_overrides=audit_overrides, needs_audit_policy="optimistic"
        )
        corr_cons, _, _ = _grade_seq_traces(
            pid, seq, ref, angle_mode="strict", audit_overrides=audit_overrides, needs_audit_policy="conservative"
        )
        for k, v in cnt_s.items():
            trace_totals[k] += v

        for idx_t, (tr, st_s) in enumerate(zip(seq, st_strict, strict=True)):
            if not bool(tr.get("correct")) and st_s == "CORRECT" and len(f2t_examples) < 25:
                f2t_examples.append({"pid": pid, "idx": idx_t, "raw": tr.get("extracted_answer"), "ref": ref})
            if bool(tr.get("correct")) and st_s == "INCORRECT":
                t2f_examples.append({"pid": pid, "idx": idx_t, "raw": tr.get("extracted_answer"), "ref": ref})

        seq_v2 = _build_graded_seq(seq, corr_strict)
        # For permissive_bare_deg sensitivity, pre-cluster with permissive equivalence
        if corr_perm != corr_strict or any(
            st_perm[i] != st_strict[i] for i in range(len(seq))
        ):
            permissive_flip_pids.append(pid)

        # Build permissive cluster representatives if any bare-degree matches occurred
        from ricl_experiment.pact.math_equivalence import compare_math_answers

        cl_perm: list[str | None] = []
        reps_p: list[str] = []
        for ra in raw_ans:
            if ra is None:
                cl_perm.append(None)
                continue
            hit = next((rep for rep in reps_p if compare_math_answers(ra, rep, angle_mode="permissive_bare_deg") is True), None)
            if hit is None:
                reps_p.append(ra)
                cl_perm.append(ra)
            else:
                cl_perm.append(hit)
        seq_perm = []
        for t, nc, clp in zip(seq, corr_perm, cl_perm, strict=True):
            nt = dict(t)
            nt["correct"] = bool(nc)
            if clp is not None:
                nt["extracted_answer"] = clp
            seq_perm.append(nt)

        ev_orig = evaluate_sfpg_for_path(
            seq, ws, k=4, horizon=8, tau=tau_diag, m=1.0, cluster_mode="legacy", assert_identities=True
        )
        ev_v2 = evaluate_sfpg_for_path(
            seq_v2, ws, k=4, horizon=8, tau=tau_diag, m=1.0, cluster_mode="v2_online", assert_identities=True
        )
        # Permissive clustering already applied in cl_perm; keep legacy wrapper? No, compare exact representatives via pre-clustered v2_online!
        ev_perm = evaluate_sfpg_for_path(
            seq_perm, ws, k=4, horizon=8, tau=tau_diag, m=1.0, cluster_mode="v2_online", assert_identities=True
        )
        ev_opt = evaluate_sfpg_for_path(
            _build_graded_seq(seq, corr_opt), ws, k=4, horizon=8, tau=tau_diag, m=1.0, cluster_mode="v2_online", assert_identities=True
        )
        ev_cons = evaluate_sfpg_for_path(
            _build_graded_seq(seq, corr_cons), ws, k=4, horizon=8, tau=tau_diag, m=1.0, cluster_mode="v2_online", assert_identities=True
        )

        if ev_v2["mixed_corr_clusters_h"] > 0:
            mixed_cluster_pids.append({"pid": pid, "mixed_h": ev_v2["mixed_corr_clusters_h"], "ref": ref})

        sfpg_orig_recs.append(ev_orig)
        sfpg_v2_recs.append(ev_v2)
        sfpg_perm_recs.append(ev_perm)
        sfpg_opt_recs.append(ev_opt)
        sfpg_cons_recs.append(ev_cons)

        seq_orig_all.append(seq)
        seq_v2_strict_all.append(seq_v2)
        seq_v2_perm_all.append(seq_perm)

        # Record problem-level diff row whenever ANY property shifts across versions
        changed_tags: list[str] = []
        if ev_orig["in_J"] != ev_v2["in_J"]:
            changed_tags.append("J_orig_vs_v2")
        if old_cohort_snapshot is not None and ((pid in old_j_set) != ev_v2["in_J"]):
            changed_tags.append("J_old_audit_vs_v2")
        if ev_v2["in_J"] != ev_perm["in_J"]:
            changed_tags.append("J_v2_vs_perm_angle")
        if abs(ev_orig["w1_k"] - ev_v2["w1_k"]) > 1e-6 or abs(ev_orig["w1_h"] - ev_v2["w1_h"]) > 1e-6:
            changed_tags.append("support_changed")
        if (ev_orig["y_g"], ev_orig["w_g"], ev_orig["acc_g"]) != (ev_v2["y_g"], ev_v2["w_g"], ev_v2["acc_g"]):
            changed_tags.append("G_outcome_changed")
        if (ev_orig["y_g"] - ev_orig["y_f"]) != (ev_v2["y_g"] - ev_v2["y_f"]) or (
            old_cohort_snapshot is not None and ((pid in old_gf_set) != (ev_v2["y_g"] > ev_v2["y_f"]))
        ):
            changed_tags.append("GF_flip_changed")
        if corr_strict != [bool(t.get("correct")) for t in seq]:
            changed_tags.append("trace_label_changed")
        if cl_v2 != cl_perm:
            changed_tags.append("perm_angle_cluster_changed")

        if changed_tags:
            diff_rows.append(
                {
                    "cohort": cname,
                    "problem_id": pid,
                    "question_group_id": gid,
                    "problem_excerpt": (text_map.get(pid) or "")[:220],
                    "reference_answer": ref,
                    "changed_tags": changed_tags,
                    "dispute_note": MANUAL_DISPUTE_NOTES.get((cname, pid)),
                    "orig": {
                        "in_J": ev_orig["in_J"],
                        "region": ev_orig["region"],
                        "w1_k4": round(ev_orig["w1_k"], 4),
                        "w1_k8": round(ev_orig["w1_h"], 4),
                        "s_y": ev_orig["y_s"],
                        "f_y": ev_orig["y_f"],
                        "p_y": ev_orig["y_p"],
                        "g_y": ev_orig["y_g"],
                        "g_w": ev_orig["w_g"],
                    },
                    "old_audit_014c427f9d37": {
                        "in_J": (pid in old_j_set) if old_cohort_snapshot is not None else None,
                        "g_minus_f_pos": (pid in old_gf_set) if old_cohort_snapshot is not None else None,
                    },
                    "v2_strict": {
                        "in_J": ev_v2["in_J"],
                        "region": ev_v2["region"],
                        "w1_k4": round(ev_v2["w1_k"], 4),
                        "w1_k8": round(ev_v2["w1_h"], 4),
                        "s_y": ev_v2["y_s"],
                        "f_y": ev_v2["y_f"],
                        "p_y": ev_v2["y_p"],
                        "g_y": ev_v2["y_g"],
                        "g_w": ev_v2["w_g"],
                    },
                    "v2_permissive_angle": {
                        "in_J": ev_perm["in_J"],
                        "region": ev_perm["region"],
                        "w1_k4": round(ev_perm["w1_k"], 4),
                        "w1_k8": round(ev_perm["w1_h"], 4),
                        "g_y": ev_perm["y_g"],
                    },
                    "traces": [
                        {
                            "idx": idx_t,
                            "w": round(ws[idx_t], 4),
                            "trunc": is_truncated_trace(seq[idx_t]),
                            "raw": raw_ans[idx_t],
                            "cl_v2": cl_v2[idx_t],
                            "cl_perm": cl_perm[idx_t],
                            "orig_c": bool(seq[idx_t].get("correct")),
                            "v2_status": st_strict[idx_t],
                            "v2_c": corr_strict[idx_t],
                            "perm_c": corr_perm[idx_t],
                        }
                        for idx_t in range(8)
                    ],
                }
            )

    # Verify Exact-Stop across K4 (2->4), K6 (2->4->6), and K8 (2->4->6->8) under v2_online clustering!
    score_lookup = {
        id(tr): w
        for seq, ws in zip(seq_v2_strict_all, scores_list, strict=True)
        for tr, w in zip(seq, ws, strict=True)
    }
    sfn_v2 = lambda t: score_lookup.get(id(t), 0.0)

    exact_stop_checks: dict[str, Any] = {}
    for k_h, ck in ((4, (2, 4)), (6, (2, 4, 6)), (8, (2, 4, 6, 8))):
        taus_chk = np.asarray(sorted(set(fixed40_taus(k_h, 1.0) + [0.40, 0.55, 0.6368])), dtype=np.float64)
        taus_chk = taus_chk[taus_chk <= (float(k_h) / (float(k_h) + 1.0)) + 1e-9]
        sub_paths = [p[:k_h] for p in seq_v2_strict_all]
        es = evaluate_5arm_paths(
            sub_paths,
            sfn_v2,
            ck,
            taus_chk,
            m=1.0,
            het_tier1_agree=het_tier1_agree and k_h > 2,
            assert_exact=True,
            cluster_mode="v2_online",
        )
        aud = es["audit"]
        total_mis = (
            int(aud["exact_acc_mismatch"])
            + int(aud["exact_ans_mismatch"])
            + int(aud["exact_corr_mismatch"])
            + int(aud["pact_pruned_vs_unpruned_mismatch"])
        )
        assert total_mis == 0, f"Exact-Stop mismatch in {cname}@{ck}: {aud}"
        exact_stop_checks[f"K{k_h}"] = {
            "checkpoints": list(ck),
            "path_threshold_pairs": int(aud["total_path_threshold_pairs"]),
            "mismatch_total": total_mis,
        }

    def _brief(recs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(recs)
        j_recs = [r for r in recs if r["in_J"]]
        yg_sum = sum(r["y_g"] for r in recs)
        wg_sum = sum(r["w_g"] for r in recs)
        accg_sum = sum(int(r["acc_g"]) for r in recs)
        new_corr_j = [r for r in j_recs if r["y_s"] == 0 and r["y_g"] == 1]
        keep_j = sum(r["newly_added_keep_orig_correct"] for r in new_corr_j)
        return {
            "n": n,
            "n_J": len(j_recs),
            "J_pct": round(100.0 * len(j_recs) / max(1, n), 2),
            "g_c100": round(100.0 * yg_sum / max(1, n), 2),
            "g_risk_pct": round(100.0 * wg_sum / accg_sum, 2) if accg_sum else None,
            "j_f_minus_s_y": sum(r["y_f"] - r["y_s"] for r in j_recs),
            "j_p_minus_f_y": sum(r["y_p"] - r["y_f"] for r in j_recs),
            "j_g_minus_p_y": sum(r["y_g"] - r["y_p"] for r in j_recs),
            "j_g_minus_f_y": sum(r["y_g"] - r["y_f"] for r in j_recs),
            "j_new_corr_n": len(new_corr_j),
            "j_keep_orig_n": keep_j,
        }

    summary = {
        "cohort": cname,
        "n_problems": len(pids),
        "n_problems_with_ref": sum(1 for pid, s in zip(pids, paths, strict=True) if (s[0].get("reference_answer") or ref_map.get(pid))),
        "trace_counts": dict(trace_totals),
        "mixed_corr_clusters_n": len(mixed_cluster_pids),
        "mixed_corr_clusters_details": mixed_cluster_pids[:15],
        "permissive_angle_affected_pids": permissive_flip_pids,
        "f2t_examples": f2t_examples[:12],
        "t2f_examples": t2f_examples[:12],
        "exact_stop_k4_k6_k8_checks": exact_stop_checks,
        "versions_tau040": {
            "orig": _brief(sfpg_orig_recs),
            "old_audit_014c427f9d37": {
                "n_J": (old_cohort_snapshot or {}).get("v2_cluster_and_sym_grade", {}).get("n_J"),
                "j_g_minus_f_pos_n": (old_cohort_snapshot or {}).get("v2_cluster_and_sym_grade", {}).get("n_g_minus_f_pos"),
                "resolve_c100": (old_cohort_snapshot or {}).get("v2_cluster_and_sym_grade", {}).get("resolve_c100"),
                "orig_false_to_sym_true": (old_cohort_snapshot or {}).get("trace_grade_audit", {}).get("orig_false_to_sym_true"),
            }
            if old_cohort_snapshot is not None
            else None,
            "v2_strict": _brief(sfpg_v2_recs),
            "v2_permissive_bare_deg": _brief(sfpg_perm_recs),
            "v2_needs_audit_optimistic": _brief(sfpg_opt_recs),
            "v2_needs_audit_conservative": _brief(sfpg_cons_recs),
        },
        "n_problem_diffs": len(diff_rows),
    }
    return summary, diff_rows


def _compute_billing_ledger(cohorts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Audit unified billing coverage, missing usage, retries, and PRM GPU seconds across cohorts."""
    ledger: dict[str, Any] = {"frozen_rates": FROZEN_COST_RATES_USD, "cohorts": {}}

    # 1. Round 1 Dev-80 full billing ledger (with prompt/output, retries, PRM GPU, Phase 5 zero_usage bounds)
    r1_traces = load_jsonl(TRACES_PATH)
    r1_prm = {str(r["trace_key"]): r for r in load_jsonl(PRM_DIR / "round1_stage2b_scores.jsonl")}
    r1_gen_usd = 0.0
    r1_prm_usd = 0.0
    r1_prm_s = 0.0
    r1_retry_waste_tok = 0
    r1_trunc_n = 0
    r1_zero_gen = 0
    for tr in r1_traces:
        mkey = "GLM-5.3-Flash" if tr.get("side") == "glm53" else "MiniMax-M3.1-Flash"
        prm_row = r1_prm.get(str(tr["trace_key"])) or {}
        lat_ms = prm_row.get("latency_ms")
        c = compute_call_cost_usd(tr, mkey, FROZEN_COST_RATES_USD, prm_lat_ms=lat_ms)
        r1_gen_usd += c["gen_usd"]
        r1_prm_usd += c["prm_usd"]
        r1_prm_s += c["prm_s"]
        tel = tr.get("telemetry") or {}
        r1_retry_waste_tok += int(tel.get("retry_waste_prompt_tokens") or 0) + int(tel.get("retry_waste_output_tokens") or 0)
        if is_truncated_trace(tr):
            r1_trunc_n += 1
        if int(tr.get("total_tokens") or 0) <= 0:
            r1_zero_gen += 1

    # Phase 5 calls (V, wrong ctrl, blind short solve)
    p5_rows = load_jsonl(VERIFY_PRIMARY_PATH) + load_jsonl(WRONG_CTRL_PATH) + load_jsonl(BLIND_SOLVE_PATH)
    p5_billed_usd = 0.0
    p5_upper_usd = 0.0
    p5_zero_usage = 0
    ds_rates = FROZEN_COST_RATES_USD["models_per_1m_tokens"]["DeepSeek-V4.1-Flash"]
    for r in p5_rows:
        c_row = compute_call_cost_usd(r, "DeepSeek-V4.1-Flash", FROZEN_COST_RATES_USD)["total_usd"]
        p5_billed_usd += c_row
        if int(r.get("total_tokens") or 0) <= 0:
            p5_zero_usage += 1
            est_out = max(1, (len(str(r.get("reasoning_text") or "")) + len(str(r.get("response_text") or ""))) // 4)
            est_in = 650
            p5_upper_usd += (est_in * float(ds_rates["input"]) + est_out * float(ds_rates["output"])) / 1_000_000.0
        else:
            p5_upper_usd += c_row

    ledger["cohorts"]["Round1_Dev80"] = {
        "n_problems": 80,
        "n_traces": len(r1_traces),
        "billing_completeness": "FULL_EXACT_MEASURED",
        "gen_usd": round(r1_gen_usd, 5),
        "prm_gpu_seconds": round(r1_prm_s, 3),
        "prm_gpu_usd": round(r1_prm_usd, 5),
        "main_k8_total_usd": round(r1_gen_usd + r1_prm_usd, 5),
        "retry_waste_tokens": r1_retry_waste_tok,
        "truncated_traces": r1_trunc_n,
        "main_zero_usage": r1_zero_gen,
        "phase5_calls": len(p5_rows),
        "phase5_zero_usage": p5_zero_usage,
        "phase5_billed_lower_usd": round(p5_billed_usd, 5),
        "phase5_upper_usd": round(p5_upper_usd, 5),
        "phase5_zero_usage_gap_usd": round(p5_upper_usd - p5_billed_usd, 5),
    }

    # 2. WP-16/17 DevMath-711 + frozen200 token/field availability audit
    for cname in MATH_SOURCE_COHORTS:
        ds = cohorts[cname]
        paths, _, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        trs = [t for seq in paths for t in seq[:8]]
        has_prompt = sum(1 for t in trs if t.get("prompt_tokens") is not None)
        has_out = sum(1 for t in trs if t.get("output_tokens") is not None)
        has_lat = sum(1 for t in trs if t.get("latency_s") is not None)
        has_tel = sum(1 for t in trs if t.get("telemetry") is not None)
        tot_tok = sum(int(t.get("total_tokens") or 0) for t in trs)
        trunc_cnt = sum(1 for t in trs if is_truncated_trace(t))
        ledger["cohorts"][cname] = {
            "n_problems": len(paths),
            "n_traces": len(trs),
            "billing_completeness": (
                "TOKENS_SPLIT_NO_PRM_LAT" if (has_prompt == len(trs) and has_out == len(trs)) else "TOTAL_TOKENS_ONLY"
            ),
            "total_tokens": tot_tok,
            "mean_tokens_per_problem_k8": round(tot_tok / max(1, len(paths)), 1),
            "truncated_traces": trunc_cnt,
            "prompt_tokens_present": has_prompt,
            "output_tokens_present": has_out,
            "latency_s_present": has_lat,
            "telemetry_present": has_tel,
            "note": (
                "Legacy historical cohort lacks per-trace telemetry/GPU PRM ms; use token budget denominator with RTX4080S 187.5ms/trace sensitivity."
                if has_tel < len(trs)
                else "Complete."
            ),
        }

    # 3. Stage 2 Math cohorts read-only billing inventory
    for cname, m_a, m_b in (
        ("Math_Omni_Disjoint", "DeepSeek-V4.1-Flash", "GLM-5.3-Flash"),
        ("Homogeneous_Qwen36_35B", "GLM-5.3-Flash", "GLM-5.3-Flash"),
        ("CrossModel_GLM53_MiniMaxM31", "GLM-5.3-Flash", "MiniMax-M3.1-Flash"),
    ):
        t_path = STAGE2_TRACES_DIR / cname / "traces_k8.jsonl"
        if not t_path.is_file():
            continue
        trs = load_jsonl(t_path)
        gen_usd = 0.0
        in_tok = 0
        out_tok = 0
        waste_tok = 0
        zero_u = 0
        for tr in trs:
            side = str(tr.get("side") or "").lower()
            mkey = m_a if ("ds" in side or "fam_a" in side or "glm" in side and m_a.startswith("GLM")) else m_b
            if cname == "Math_Omni_Disjoint":
                mkey = "DeepSeek-V4.1-Flash" if "ds" in side or side == "a" else "GLM-5.3-Flash"
            elif cname == "CrossModel_GLM53_MiniMaxM31":
                mkey = "GLM-5.3-Flash" if "glm" in side or side == "a" else "MiniMax-M3.1-Flash"
            else:
                mkey = "GLM-5.3-Flash"
            c = compute_call_cost_usd(tr, mkey, FROZEN_COST_RATES_USD)
            gen_usd += c["gen_usd"]
            in_tok += int(c["in_tokens"])
            out_tok += int(c["out_tokens"])
            tel = tr.get("telemetry") or {}
            waste_tok += int(tel.get("retry_waste_prompt_tokens") or 0) + int(tel.get("retry_waste_output_tokens") or 0)
            if int(tr.get("total_tokens") or 0) <= 0:
                zero_u += 1
        ledger["cohorts"][f"Stage2::{cname}"] = {
            "n_traces": len(trs),
            "billing_completeness": "FULL_TRACE_TOKENS_READONLY",
            "in_tokens_incl_retry": in_tok,
            "out_tokens_incl_retry": out_tok,
            "retry_waste_tokens": waste_tok,
            "zero_usage": zero_u,
            "est_gen_usd_at_frozen_rates": round(gen_usd, 4),
        }

    return ledger


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    old_audit = json.loads(OLD_AUDIT_JSON.read_text(encoding="utf-8"))
    old_by_cohort = {r["cohort"]: r for r in old_audit["per_cohort"]}
    old_s2 = json.loads(OLD_STAGE2_AUDIT_JSON.read_text(encoding="utf-8"))

    cohorts = load_all_diagnostic_cohorts()
    texts_by_cohort, _, _ = _load_problem_texts_and_fps()

    all_diff_rows: list[dict[str, Any]] = []
    cohort_summaries: list[dict[str, Any]] = []

    # 1. Pooled-Math-911 (7 component cohorts)
    for cname in MATH_SOURCE_COHORTS:
        t_c = time.perf_counter()
        ds = cohorts[cname]
        paths, gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        sfn = _clipped_sfn(ds["wmaps"]["p_adapt"])
        scores_list = [[clip01(sfn(t)) for t in seq[:8]] for seq in paths]
        ref_map = _load_full_ref_map(cname)
        summary, diffs = _audit_cohort_versions(
            cname,
            [str(p) for p in ds["pids"]],
            [str(g) for g in gids],
            paths,
            scores_list,
            ref_map,
            texts_by_cohort.get(cname, {}),
            old_by_cohort.get(cname),
            het_tier1_agree=True,
            audit_overrides=None,
            tau_diag=0.40,
        )
        cohort_summaries.append(summary)
        all_diff_rows.extend(diffs)
        print(f"[stage18.0] Audited {cname} (N={len(paths)}) in {time.perf_counter() - t_c:.2f}s", flush=True)

    # 2. Aggregate DevMath-711 (excl. frozen200), frozen200, and Pooled-Math-911 (note overlap explicitly!)
    def _agg_math_group(sub: list[dict[str, Any]], label: str) -> dict[str, Any]:
        out: dict[str, Any] = {
            "group": label,
            "n_problems": sum(r["n_problems"] for r in sub),
            "n_problems_with_ref": sum(r["n_problems_with_ref"] for r in sub),
            "exact_stop_mismatch_total": sum(
                sum(v["mismatch_total"] for v in r["exact_stop_k4_k6_k8_checks"].values()) for r in sub
            ),
            "mixed_corr_clusters_n": sum(r["mixed_corr_clusters_n"] for r in sub),
            "n_problem_diffs": sum(r["n_problem_diffs"] for r in sub),
        }
        for ver in ("orig", "v2_strict", "v2_permissive_bare_deg", "v2_needs_audit_optimistic", "v2_needs_audit_conservative"):
            n_tot = sum(r["versions_tau040"][ver]["n"] for r in sub)
            n_j = sum(r["versions_tau040"][ver]["n_J"] for r in sub)
            g_y = sum(round(r["versions_tau040"][ver]["g_c100"] * r["versions_tau040"][ver]["n"] / 100.0) for r in sub)
            out[ver] = {
                "n": n_tot,
                "n_J": n_j,
                "J_pct": round(100.0 * n_j / max(1, n_tot), 2),
                "g_c100": round(100.0 * g_y / max(1, n_tot), 2),
                "j_f_minus_s_y": sum(r["versions_tau040"][ver]["j_f_minus_s_y"] for r in sub),
                "j_p_minus_f_y": sum(r["versions_tau040"][ver]["j_p_minus_f_y"] for r in sub),
                "j_g_minus_p_y": sum(r["versions_tau040"][ver]["j_g_minus_p_y"] for r in sub),
                "j_g_minus_f_y": sum(r["versions_tau040"][ver]["j_g_minus_f_y"] for r in sub),
                "j_new_corr_n": sum(r["versions_tau040"][ver]["j_new_corr_n"] for r in sub),
                "j_keep_orig_n": sum(r["versions_tau040"][ver]["j_keep_orig_n"] for r in sub),
            }
        return out

    agg_dev = _agg_math_group([r for r in cohort_summaries if r["cohort"] != "frozen200"], "DevMath-711 (excl. frozen200)")
    agg_f200 = _agg_math_group([r for r in cohort_summaries if r["cohort"] == "frozen200"], "frozen200 (read-only)")
    agg_pooled = _agg_math_group(cohort_summaries, "Pooled-Math-911 (historical; overlaps DevMath-711)")

    # 3. Round 1 Dev-80 (All_80, SelfContained_76, Clean_73)
    r1_probs = load_jsonl(ROUND1_DIR / "dataset" / "round1_dev80_problems.jsonl")
    r1_ak = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(ROUND1_DIR / "dataset" / "round1_dev80_answer_key.jsonl")}
    r1_traces = load_jsonl(TRACES_PATH)
    r1_prm = {str(r["trace_key"]): float(r["ep1_prob"]) for r in load_jsonl(PRM_DIR / "round1_stage2b_scores.jsonl")}

    by_pid_r1: dict[str, dict[tuple[str, int], dict[str, Any]]] = collections.defaultdict(dict)
    for t in r1_traces:
        by_pid_r1[str(t["problem_id"])][(str(t["side"]), int(t["sample_idx"]))] = t

    r1_paths: list[list[dict[str, Any]]] = []
    r1_pids: list[str] = []
    r1_gids: list[str] = []
    r1_scores: list[list[float]] = []
    r1_texts: dict[str, str] = {}
    for p in r1_probs:
        pid = str(p["problem_id"])
        d = by_pid_r1[pid]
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
        r1_paths.append(seq)
        r1_pids.append(pid)
        r1_gids.append(str(p["question_group_id"]))
        r1_texts[pid] = str(p["problem"])
        r1_scores.append([0.0 if is_truncated_trace(t) else clip01(r1_prm.get(str(t["trace_key"]), 0.0)) for t in seq])

    r1_all_sum, r1_diffs = _audit_cohort_versions(
        "Round1_Dev80_All",
        r1_pids,
        r1_gids,
        r1_paths,
        r1_scores,
        r1_ak,
        r1_texts,
        None,
        het_tier1_agree=True,
        audit_overrides=AUDIT_OVERRIDES,
        tau_diag=0.40,
    )
    all_diff_rows.extend(r1_diffs)
    print(f"[stage18.0] Audited Round1_Dev80 in {time.perf_counter() - t0:.2f}s cumulative", flush=True)

    # Also evaluate Clean_73 & SelfContained_76 views cleanly
    clean_idx = [i for i, pid in enumerate(r1_pids) if pid not in INCOMPLETE_OR_AMBIG_PIDS and pid not in BAD_REF_PIDS]
    sc_idx = [i for i, pid in enumerate(r1_pids) if pid not in INCOMPLETE_OR_AMBIG_PIDS]
    r1_clean_sum, _ = _audit_cohort_versions(
        "Round1_Clean73",
        [r1_pids[i] for i in clean_idx],
        [r1_gids[i] for i in clean_idx],
        [r1_paths[i] for i in clean_idx],
        [r1_scores[i] for i in clean_idx],
        r1_ak,
        r1_texts,
        None,
        het_tier1_agree=True,
        audit_overrides=AUDIT_OVERRIDES,
        tau_diag=0.40,
    )
    r1_sc_sum, _ = _audit_cohort_versions(
        "Round1_SelfContained76",
        [r1_pids[i] for i in sc_idx],
        [r1_gids[i] for i in sc_idx],
        [r1_paths[i] for i in sc_idx],
        [r1_scores[i] for i in sc_idx],
        r1_ak,
        r1_texts,
        None,
        het_tier1_agree=True,
        audit_overrides=AUDIT_OVERRIDES,
        tau_diag=0.40,
    )

    # 4. Stage 2 read-only math grading & Exact-Stop audit (NEVER mixed into dev/selection)
    stage2_summaries: list[dict[str, Any]] = []
    for cname, het_flag in (
        ("Math_Omni_Disjoint", True),
        ("Homogeneous_Qwen36_35B", False),
        ("CrossModel_GLM53_MiniMaxM31", True),
    ):
        t_c = time.perf_counter()
        p_rows = load_jsonl(STAGE2_DATA_DIR / cname / "problems.jsonl")
        k_rows = load_jsonl(STAGE2_DATA_DIR / cname / "answer_key.jsonl")
        t_rows = load_jsonl(STAGE2_TRACES_DIR / cname / "traces_k8.jsonl")
        s_rows = load_jsonl(STAGE2_TRACES_DIR / cname / "qwen_prm_scores.jsonl")
        s_map = {str(r["trace_key"]): float(r["ep1_prob"]) for r in s_rows if r.get("trace_key")}
        bun = _cohort_to_paths_and_splits(p_rows, k_rows, t_rows, s_map, k_max=8, het_interleave=het_flag)
        ref_map_s2 = {str(r["problem_id"]): str(r["reference_answer"]) for r in k_rows}
        txt_map_s2 = {str(r["problem_id"]): str(r.get("problem") or "") for r in p_rows}
        ws_list = [[clip01(t.get("ep1_prob", 0.0)) for t in seq[:8]] for seq in bun["paths"]]
        s2_sum, s2_diffs = _audit_cohort_versions(
            cname,
            bun["pids"],
            bun["gids"],
            bun["paths"],
            ws_list,
            ref_map_s2,
            txt_map_s2,
            None,
            het_tier1_agree=het_flag,
            audit_overrides=None,
            tau_diag=0.40,
        )
        stage2_summaries.append(s2_sum)
        all_diff_rows.extend(s2_diffs)
        print(f"[stage18.0] Audited Stage2::{cname} (N={len(bun['pids'])}) in {time.perf_counter() - t_c:.2f}s", flush=True)

    billing = _compute_billing_ledger(cohorts)

    hashes = {
        "math_equivalence.py": sha256_file(MATH_EQ_PATH),
        "old_wp17_math_grading_audit.json": sha256_file(OLD_AUDIT_JSON),
        "old_wp17_stage2_math_audit.json": sha256_file(OLD_STAGE2_AUDIT_JSON),
        "wp18_core.py": sha256_file(REPO_ROOT / "scripts" / "wp18_core.py"),
        "wp16_evaluators.py": sha256_file(REPO_ROOT / "scripts" / "wp16_evaluators.py"),
        "run_wp18_18_0_grading_audit.py": sha256_file(Path(__file__).resolve()),
        "round1_dev80_problems.jsonl": sha256_file(ROUND1_DIR / "dataset" / "round1_dev80_problems.jsonl"),
        "round1_dev80_answer_key.jsonl": sha256_file(ROUND1_DIR / "dataset" / "round1_dev80_answer_key.jsonl"),
    }

    frozen_rules = {
        "units_and_angles": (
            "angle_mode='strict' converts explicit degree annotations (deg, degree(s), ^\\circ) to radians only when "
            "compared against explicit angle/pi expressions; bare numbers (e.g. '90' vs '\\pi/2') remain unequal (False/None). "
            "angle_mode='permissive_bare_deg' is retained strictly as an explicit sensitivity column."
        ),
        "unordered_solution_sets": (
            "Top-level '{a, b}', comma-separated lists 'a, b', and top-level conjunction lists ('a and b', 'a \\text{or} b') "
            "are compared bijectively with recursive structural support for tuple elements such as '(1,1), (3,3)'. "
            "Unspaced thousands-grouped numerals ('4,002,001') are never split; spaced lists ('153, 370, 371, 407') are never merged into integers."
        ),
        "multi_solution_and_ambiguous_text": (
            "Ordered tuples '(a, b)' stay order-sensitive and distinct from sets. Named assignments ('a=2, b=-14') match key-by-key. "
            "Unparseable prose or mismatched text+math wrappers route conservatively to NEEDS_AUDIT (None), NEVER silent INCORRECT."
        ),
        "bad_reference_keys": (
            "Audited bad reference keys (Round 1: 0010 -> 5/8, 0021 -> unbounded, 0057 -> 63) are corrected via explicit "
            "problem-blinded AUDIT_OVERRIDES; incomplete/missing-diagram items (0039, 0043, 0048, 0052) are excluded from Clean73/SelfContained76."
        ),
        "truncation_rule": (
            "Traces with is_length_truncated=True or finish_reason in {'length', 'reasoning_capped'} or empty answer or skip_prm=True "
            "contribute 0.0 answer support while remaining in denominator K and full token/USD billing."
        ),
        "tie_breaking_rule": (
            "Strictly causal prefix insertion order (earliest appearance wins exact ties in cluster weight sum), matching compute_tpcs_support."
        ),
    }

    write_jsonl(OUT_DIR / "grading_version_diff_table.jsonl", all_diff_rows)

    payload = {
        "meta": {
            "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
            "git_head": _git_head(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "read_only_guarantee": "track2-frozen200, pact_wp17, pact_wp17_grading_audit, and round1 left untouched.",
            "hashes_sha256": hashes,
            "diff_table_path": str(OUT_DIR / "grading_version_diff_table.jsonl"),
            "diff_table_rows": len(all_diff_rows),
        },
        "frozen_rules": frozen_rules,
        "aggregates": {
            "DevMath-711": agg_dev,
            "frozen200": agg_f200,
            "Pooled-Math-911": agg_pooled,
        },
        "per_cohort_wp16_17": cohort_summaries,
        "round1_dev80": {
            "All_80": r1_all_sum,
            "SelfContained_76": r1_sc_sum,
            "Clean_73": r1_clean_sum,
        },
        "stage2_readonly_audit": stage2_summaries,
        "old_stage2_snapshot": [
            {"label": r["label"], "trace_stats": r["trace_stats"]} for r in old_s2
        ],
        "manual_dispute_reviews": [
            {"cohort": c, "problem_id": p, **info} for (c, p), info in MANUAL_DISPUTE_NOTES.items()
        ],
        "billing_ledger": billing,
    }
    (OUT_DIR / "stage18_0_audit_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render concise Markdown report
    lines = [
        "# WP-18 §18.0 统一判分差异、前置不变性与计费审计报告",
        "",
        f"- **UTC 时间**：`{payload['meta']['utc_timestamp']}` · **Git HEAD**：`{payload['meta']['git_head']}`",
        f"- **核心哈希（SHA-256）**：`math_equivalence.py` = `{hashes['math_equivalence.py'][:12]}`｜旧审计 JSON = `{hashes['old_wp17_math_grading_audit.json'][:12]}`｜`wp18_core.py` = `{hashes['wp18_core.py'][:12]}`｜`wp16_evaluators.py` = `{hashes['wp16_evaluators.py'][:12]}`",
        f"- **逐题差异明细**：[`grading_version_diff_table.jsonl`](grading_version_diff_table.jsonl)（共 **`{len(all_diff_rows)}`** 道任一版本间发生状态/簇/支持度/标签变化题）",
        "- **只读与零违例状态**：`track2-frozen200`、`pact_wp17`、`pact_wp17_grading_audit` 与 `round1` 零修改；全量 `Lemma 1` 逐前缀（`k=1..8`）0 违例；`Exact-Stop` 在 `K4 / K6 / K8` 全检查点 **0 失配**。",
        "",
        "## 1. 冻结数学判分与聚类规则（18.0 标准）",
        "",
    ]
    for rk, rv in frozen_rules.items():
        lines.append(f"- **`{rk}`**：{rv}")

    lines.extend([
        "",
        "## 2. 跨版本总体对比（`K4→K8, τ=0.40, m=1, p_adapt`）",
        "",
        "| 队列（严格区分重叠边界） | 题数 (有Ref) | `orig` `J` / `G_C100` / `J:F-S,P-F,G-P` | `18.0 Strict` `J` / `G_C100` / `J:F-S,P-F,G-P` | `18.0 Angle-Perm` `J` / `G_C100` | `J` 保留原答案 (`v2_strict`) | K4/K6/K8 `Exact-Stop` 失配 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for agg in (agg_dev, agg_f200, agg_pooled):
        o = agg["orig"]
        s = agg["v2_strict"]
        pm = agg["v2_permissive_bare_deg"]
        lines.append(
            f"| **{agg['group']}** | {agg['n_problems']} ({agg['n_problems_with_ref']}) | "
            f"`{o['n_J']}` / `{o['g_c100']}` / `{o['j_f_minus_s_y']},{o['j_p_minus_f_y']},{o['j_g_minus_p_y']}` | "
            f"`{s['n_J']}` / `{s['g_c100']}` / `{s['j_f_minus_s_y']},{s['j_p_minus_f_y']},{s['j_g_minus_p_y']}` | "
            f"`{pm['n_J']}` / `{pm['g_c100']}` | "
            f"`{s['j_keep_orig_n']}/{s['j_new_corr_n']}` | **`{agg['exact_stop_mismatch_total']}`** |"
        )
    for r1_lbl, r1_d in (("Round1_Clean73", r1_clean_sum), ("Round1_SelfContained76", r1_sc_sum), ("Round1_Dev80_All", r1_all_sum)):
        o = r1_d["versions_tau040"]["orig"]
        s = r1_d["versions_tau040"]["v2_strict"]
        pm = r1_d["versions_tau040"]["v2_permissive_bare_deg"]
        mis = sum(v["mismatch_total"] for v in r1_d["exact_stop_k4_k6_k8_checks"].values())
        lines.append(
            f"| **{r1_lbl}** | {r1_d['n_problems']} ({r1_d['n_problems_with_ref']}) | "
            f"`{o['n_J']}` / `{o['g_c100']}` / `{o['j_f_minus_s_y']},{o['j_p_minus_f_y']},{o['j_g_minus_p_y']}` | "
            f"`{s['n_J']}` / `{s['g_c100']}` / `{s['j_f_minus_s_y']},{s['j_p_minus_f_y']},{s['j_g_minus_p_y']}` | "
            f"`{pm['n_J']}` / `{pm['g_c100']}` | "
            f"`{s['j_keep_orig_n']}/{s['j_new_corr_n']}` | **`{mis}`** |"
        )

    lines.extend([
        "",
        f"## 3. 旧审计 (`014c427f9d37`) vs 当前 18.0 (`{hashes['math_equivalence.py'][:12]}`) 分队列核对",
        "",
        "| 队列 | `N` (Ref) | 冤杀 `F→T` / 待审 `NA` / `T→F` | 旧审计 `J` / `G-F>0` | `18.0 Strict` `J` / `P-F` / `G-P` | 簇内正误矛盾 `mixed` | Exact-Stop 失配 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in cohort_summaries + stage2_summaries:
        tc = r["trace_counts"]
        s = r["versions_tau040"]["v2_strict"]
        oa = r["versions_tau040"]["old_audit_014c427f9d37"]
        oa_str = f"`{oa['n_J']}` / `{oa['j_g_minus_f_pos_n']}`" if oa else "—"
        mis = sum(v["mismatch_total"] for v in r["exact_stop_k4_k6_k8_checks"].values())
        lines.append(
            f"| `{r['cohort']}` | {r['n_problems']} ({r['n_problems_with_ref']}) | "
            f"`{tc['f2t']}` / `{tc['f2na']}` / `{tc['t2f']}` | {oa_str} | "
            f"`{s['n_J']}` / `{s['j_p_minus_f_y']}` / `{s['j_g_minus_p_y']}` | `{r['mixed_corr_clusters_n']}` | **`{mis}`** |"
        )

    lines.extend([
        "",
        "## 4. 关键争议案例与结论变动独立数学复核",
        "",
    ])
    for (c, pid), info in MANUAL_DISPUTE_NOTES.items():
        lines.extend([
            f"### `{c} :: {pid}`（`{info['category']}`）",
            f"- **数学证明**：{info['math_verification']}",
            f"- **18.0 严格规则**：{info['strict_rule_behavior']}",
            f"- **敏感性规则**：{info['permissive_rule_behavior']}",
            "",
        ])

    lines.extend([
        "## 5. 统一计费与账单核验摘要",
        "",
        f"- **Round 1 Dev-80（实测全账单）**：K8 主生成 `${billing['cohorts']['Round1_Dev80']['gen_usd']:.5f}` + PRM GPU (`{billing['cohorts']['Round1_Dev80']['prm_gpu_seconds']}s`) `${billing['cohorts']['Round1_Dev80']['prm_gpu_usd']:.5f}` = **`${billing['cohorts']['Round1_Dev80']['main_k8_total_usd']:.5f}`**（重试浪费 `{billing['cohorts']['Round1_Dev80']['retry_waste_tokens']}` tok，截断 `{billing['cohorts']['Round1_Dev80']['truncated_traces']}` 条，`main_zero_usage = {billing['cohorts']['Round1_Dev80']['main_zero_usage']}`）；Phase 5 (`zero_usage = {billing['cohorts']['Round1_Dev80']['phase5_zero_usage']}`) 已计费下界 `${billing['cohorts']['Round1_Dev80']['phase5_billed_lower_usd']:.5f}` vs 补计上界 `${billing['cohorts']['Round1_Dev80']['phase5_upper_usd']:.5f}`（最大差额 `+${billing['cohorts']['Round1_Dev80']['phase5_zero_usage_gap_usd']:.5f}`）。",
        "- **WP-16/17 历史数学队列字段完整性**：`frozen200 / fresh2025 / BlindDeepMath-100 / Blind2026-90 / P1_Blind120 / B1_New140` 具备完整 `prompt_tokens / output_tokens / total_tokens / latency_s`（缺 PRM 毫秒与 `telemetry` 重试字段），`Hard-201` 仅含 `total_tokens`；历史队列预算对照默认以同批题 `K8 total_tokens` 为分母，Round 1 与新采集全程按冻结总成本 USD 核算。",
        "",
        "## 6. 一键离线复现命令",
        "",
        "```powershell",
        r"Set-Location D:\project\RiCL-woDAG-v2",
        r".\.venv\Scripts\python.exe -B scripts\run_wp18_18_0_grading_audit.py",
        "```",
    ])

    (OUT_DIR / "STAGE18_0_AUDIT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[stage18.0] COMPLETE in {payload['meta']['elapsed_s']}s -> {OUT_DIR / 'STAGE18_0_AUDIT_REPORT.md'}", flush=True)
    print(json.dumps({"DevMath-711": agg_dev, "Pooled-Math-911": agg_pooled, "Round1_Clean73": r1_clean_sum["versions_tau040"]["v2_strict"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
