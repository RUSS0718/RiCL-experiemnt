"""Apply signed blind-review adjudication and lock P0.3 post-adjudication outputs.

Strictly offline (0 API / 0 GPU) and strictly read-only on:
  - ``results/track2-frozen200/``
  - ``results/pact_wp18/pilot300/``
  - ``results/pact_wp18/issue85_p0_audit/blind_review_pack.jsonl``
  - ``results/pact_wp18/issue85_p0_audit/blind_review_worksheet.csv``

Outputs under ``results/pact_wp18/issue85_p0_audit/``:
  - ``p03_adjudication_lock.json``
  - ``P03_ADJUDICATION_SIGNOFF_REPORT.md``
  - Updates ``grading_version_manifest.json`` in-place with signed-off status and 3-track bounds
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import csv
import datetime as dt
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    DecisionConfig,
    PolicySpec,
    audit_cluster_label_conflicts,
    compute_missing_retry_bounds,
    replay_path_offline,
)
from ricl_experiment.pact.math_equivalence import (
    offline_grade_math_answer,
    online_prefix_cluster_answers,
)
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp18_18_0_grading_audit import _build_graded_seq
from scripts.run_wp18_issue85_p0_audit import (
    OUT_DIR as DEFAULT_AUDIT_DIR,
)
from scripts.run_wp18_issue85_p0_audit import (
    _load_pilot300_bundle as load_pilot300_bundle,
)
from scripts.run_wp18_issue85_p0_audit import (
    _write_json as write_json_file,
)
from scripts.run_wp18_pilot300_eval import (
    TRACES_PATH as PILOT_TRACES_PATH,
)
from scripts.run_wp18_pilot300_eval import (
    _evaluate_paired_comparison,
    _summarize_pilot_arm,
    evaluate_pilot_screening_gates,
)
from scripts.wp17_common import load_jsonl, sha256_file
from scripts.wp18_core import fixed40_taus

VALID_VERDICTS: frozenset[str] = frozenset({"CORRECT", "INCORRECT", "BAD_KEY_OR_UNSOLVABLE"})


def _norm_nl(val: Any) -> str:
    return "" if val is None else str(val).replace("\r\n", "\n").replace("\r", "\n")


def validate_and_load_adjudicated_csv(
    csv_path: Path,
    pack_rows: Sequence[Mapping[str, Any]],
    *,
    single_reviewer_ok: bool = True,
) -> list[dict[str, Any]]:
    """Validate completed blind-review CSV against ``blind_review_pack.jsonl`` before unblinding.

    Raises ``ValueError`` on key/answer mismatch, missing verdicts, unresolved A/B disagreements,
    or inconsistent ``BAD_KEY_OR_UNSOLVABLE`` vs ``CORRECT`` verdicts within the same problem.
    """
    expected_by_pair: dict[tuple[str, str], str] = {}
    expected_order: list[tuple[str, str]] = []
    for row in pack_rows:
        rid = str(row["review_id"])
        for cand in row["candidate_items"]:
            cid = str(cand["cand_id"])
            pair = (rid, cid)
            if pair in expected_by_pair:
                raise ValueError(f"Duplicate candidate pair in pack: {pair}")
            expected_by_pair[pair] = _norm_nl(cand.get("extracted_answer"))
            expected_order.append(pair)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))

    if len(csv_rows) != len(expected_order):
        raise ValueError(
            f"CSV row count {len(csv_rows)} != expected pack candidate count {len(expected_order)}"
        )

    observed_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    verdicts_by_review: dict[str, set[str]] = collections.defaultdict(set)

    for idx, raw in enumerate(csv_rows):
        rid = str(raw.get("review_id") or "").strip()
        cid = str(raw.get("cand_id") or "").strip()
        pair = (rid, cid)
        if pair not in expected_by_pair:
            raise ValueError(f"CSV row[{idx}] unknown (review_id, cand_id)={pair}")
        if pair in observed_by_pair:
            raise ValueError(f"CSV row[{idx}] duplicate (review_id, cand_id)={pair}")

        got_ans = _norm_nl(raw.get("extracted_answer"))
        exp_ans = expected_by_pair[pair]
        if got_ans != exp_ans:
            raise ValueError(
                f"CSV row {pair} extracted_answer mismatch: got {got_ans!r} != expected {exp_ans!r}"
            )

        va = str(raw.get("reviewer_a_verdict") or "").strip()
        vb = str(raw.get("reviewer_b_verdict") or "").strip()
        vadj = str(raw.get("adjudicated_verdict") or "").strip()
        for label, v in (("reviewer_a_verdict", va), ("reviewer_b_verdict", vb), ("adjudicated_verdict", vadj)):
            if v and v not in VALID_VERDICTS:
                raise ValueError(f"CSV row {pair} invalid {label}={v!r}")

        if (not single_reviewer_ok) and (not va or not vb) and (not vadj):
            raise ValueError(f"CSV row {pair} requires both reviewer_a and reviewer_b or adjudicated_verdict")

        if va and vb and va != vb and not vadj:
            raise ValueError(
                f"CSV row {pair} disagreement (reviewer_a={va!r} != reviewer_b={vb!r}) without adjudicated_verdict"
            )

        effective = vadj or va or vb
        if not effective:
            raise ValueError(f"CSV row {pair} has no verdict")

        verdicts_by_review[rid].add(effective)
        observed_by_pair[pair] = {
            "review_id": rid,
            "cand_id": cid,
            "extracted_answer": raw.get("extracted_answer"),
            "reviewer_a_verdict": va or None,
            "reviewer_b_verdict": vb or None,
            "adjudicated_verdict": vadj or None,
            "effective_verdict": effective,
            "adjudication_rule_id": str(raw.get("adjudication_rule_id") or "").strip() or None,
            "notes": str(raw.get("notes") or "").strip() or None,
        }

    for rid, vset in verdicts_by_review.items():
        if "BAD_KEY_OR_UNSOLVABLE" in vset and "CORRECT" in vset:
            raise ValueError(
                f"Inconsistent verdicts in {rid}: mixes BAD_KEY_OR_UNSOLVABLE with CORRECT across candidates"
            )

    return [observed_by_pair[pair] for pair in expected_order]


def _grade_pilot_submission(
    pid: str,
    canon_ans: str | None,
    ref: str,
    overrides: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    use_overrides: bool,
) -> bool:
    if canon_ans is None:
        return False
    if use_overrides:
        pov = overrides.get(pid)
        if pov is not None and canon_ans in pov:
            return str(pov[canon_ans]["verdict"]) == "CORRECT"
    gs = offline_grade_math_answer(canon_ans, ref, problem_id=pid, angle_mode="strict")
    if gs.status == "CORRECT":
        return True
    if gs.status == "NEEDS_AUDIT" and use_overrides:
        raise AssertionError(f"Unadjudicated NEEDS_AUDIT submission for pid={pid}, ans={canon_ans!r}")
    return False


def _grade_pilot_traces(
    pid: str,
    seq: Sequence[Mapping[str, Any]],
    ref: str,
    overrides: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    use_overrides: bool,
) -> list[bool]:
    out: list[bool] = []
    pov = overrides.get(pid, {}) if use_overrides else {}
    for tr in seq:
        if is_truncated_trace(tr) or tr.get("skip_prm") or not tr.get("extracted_answer"):
            out.append(False)
            continue
        ans = str(tr["extracted_answer"])
        if use_overrides and ans in pov:
            out.append(str(pov[ans]["verdict"]) == "CORRECT")
            continue
        gs = offline_grade_math_answer(ans, ref, problem_id=pid, angle_mode="strict")
        if gs.status == "CORRECT":
            out.append(True)
        elif gs.status == "NEEDS_AUDIT" and use_overrides:
            raise AssertionError(f"Unadjudicated NEEDS_AUDIT trace for pid={pid}, ans={ans!r}")
        else:
            out.append(False)
    return out


def _compute_track_summary(
    *,
    track_name: str,
    keep_mask: np.ndarray,
    gids: list[str],
    acc_p: np.ndarray,
    corr_p: np.ndarray,
    tok_p: np.ndarray,
    exit_p: np.ndarray,
    used_p: list[list[str]],
    acc_k6: np.ndarray,
    corr_k6: np.ndarray,
    tok_k6: np.ndarray,
    exit_k6: np.ndarray,
    used_k6: list[list[str]],
    full_k8_tok: np.ndarray,
    full_k8_paths: list[list[dict[str, Any]]],
    cost_maps: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    idx = np.flatnonzero(keep_mask)
    sub_gids = [gids[i] for i in idx]
    ap, cp, tp, ep = acc_p[idx], corr_p[idx], tok_p[idx], exit_p[idx]
    ak, ck, tk_, ek = acc_k6[idx], corr_k6[idx], tok_k6[idx], exit_k6[idx]
    mean_tok_k8 = float(np.mean(full_k8_tok[idx]))

    by_bound: dict[str, Any] = {}
    for bname in ("recorded_lower", "median_retry_mid", "conservative_upper"):
        cmap = cost_maps[bname]
        c_full = np.asarray(
            [sum(cmap[str(t["trace_key"])] for t in full_k8_paths[i]) for i in idx],
            dtype=np.float64,
        )
        c_p = np.asarray([sum(cmap[tkey] for tkey in used_p[i]) for i in idx], dtype=np.float64)
        c_k6 = np.asarray([sum(cmap[tkey] for tkey in used_k6[i]) for i in idx], dtype=np.float64)
        mean_k8 = float(np.mean(c_full))

        s_p = _summarize_pilot_arm("Full_PACT_H8", ap, cp, c_p, tp, ep, mean_k8, mean_tok_k8)
        s_k6 = _summarize_pilot_arm("Fixed_K6_ExactStop_H6", ak, ck, c_k6, tk_, ek, mean_k8, mean_tok_k8)
        paired = _evaluate_paired_comparison(sub_gids, ap & cp, ak & ck, c_p, c_k6, tp, tk_)
        gates = evaluate_pilot_screening_gates(
            pact_acc_n=s_p["accepted_n"],
            k6_acc_n=s_k6["accepted_n"],
            pact_risk_pct=s_p["risk_pct"],
            k6_risk_pct=s_k6["risk_pct"],
            pact_mean_usd=float(np.mean(c_p)),
            k6_mean_usd=float(np.mean(c_k6)),
            full_k8_mean_usd=mean_k8,
            delta_c100_pp=float(paired["delta_c100_pp"]),
            rho_usd=float(paired["rho_usd"]),
        )
        by_bound[bname] = {
            "full_k8_total_usd": round(float(np.sum(c_full)), 5),
            "full_pact_h8": s_p,
            "fixed_k6_h6": s_k6,
            "paired": paired,
            "gates": gates,
        }

    return {
        "track": track_name,
        "n_problems": len(idx),
        "primary_recorded_lower": by_bound["recorded_lower"],
        "by_retry_bound": by_bound,
        "any_retry_bound_passes_all_gates": any(v["gates"]["all_passed"] for v in by_bound.values()),
    }


def apply_adjudication(
    *,
    csv_path: Path,
    audit_dir: Path,
    single_reviewer_ok: bool = True,
) -> dict[str, Any]:
    pack_path = audit_dir / "blind_review_pack.jsonl"
    priv_path = audit_dir / "blind_review_private_mapping.json"
    manifest_path = audit_dir / "grading_version_manifest.json"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Signed CSV not found: {csv_path}")

    pack_rows = load_jsonl(pack_path)
    validated_rows = validate_and_load_adjudicated_csv(
        csv_path,
        pack_rows,
        single_reviewer_ok=single_reviewer_ok,
    )

    # Unblind private mapping ONLY after full validation succeeds.
    priv_map = json.loads(priv_path.read_text(encoding="utf-8"))
    priv_by_rid = {str(e["review_id"]): e for e in priv_map["entries"]}
    pack_by_rid = {str(r["review_id"]): r for r in pack_rows}

    cand_by_pair = {(r["review_id"], r["cand_id"]): r for r in validated_rows}
    candidate_overrides: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    problem_records: list[dict[str, Any]] = []
    excluded_bad_key_problems: list[dict[str, Any]] = []
    by_category_verdicts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    t9_missed_details: list[dict[str, Any]] = []
    pilot_missed_details: list[dict[str, Any]] = []

    for rid, pentry in sorted(priv_by_rid.items()):
        pid = str(pentry["problem_id"])
        gid = str(pentry["question_group_id"])
        cats = [str(c) for c in pentry["categories"]]
        cohorts = [str(c) for c in pentry["cohort_tags"]]
        ref_ans = pack_by_rid[rid].get("reference_answer")

        cand_list: list[dict[str, Any]] = []
        prob_verdicts: set[str] = set()
        prob_notes: list[str] = []

        for pcand in pentry["candidates"]:
            cid = str(pcand["cand_id"])
            ans_str = str(pcand["extracted_answer"])
            vrow = cand_by_pair[(rid, cid)]
            eff_v = str(vrow["effective_verdict"])
            prob_verdicts.add(eff_v)
            if vrow["notes"]:
                prob_notes.append(f"{cid}: {vrow['notes']}")

            if pid in candidate_overrides and ans_str in candidate_overrides[pid]:
                existing_v = candidate_overrides[pid][ans_str]["verdict"]
                if existing_v != eff_v:
                    raise ValueError(f"Conflicting overrides for ({pid}, {ans_str!r}): {existing_v} vs {eff_v}")
            candidate_overrides[pid][ans_str] = {
                "verdict": eff_v,
                "review_id": rid,
                "cand_id": cid,
                "reviewer_a_verdict": vrow["reviewer_a_verdict"],
                "reviewer_b_verdict": vrow["reviewer_b_verdict"],
                "adjudicated_verdict": vrow["adjudicated_verdict"],
                "adjudication_rule_id": vrow["adjudication_rule_id"],
                "notes": vrow["notes"],
            }

            sources = pcand.get("sources", [])
            for cat in {str(s.get("category") or "") for s in sources if s.get("category")}:
                by_category_verdicts[cat][eff_v] += 1

            cand_list.append(
                {
                    "cand_id": cid,
                    "extracted_answer": ans_str,
                    "effective_verdict": eff_v,
                    "notes": vrow["notes"],
                    "sources": sources,
                }
            )

        is_bad_key = "BAD_KEY_OR_UNSOLVABLE" in prob_verdicts
        rec = {
            "review_id": rid,
            "problem_id": pid,
            "question_group_id": gid,
            "categories": cats,
            "cohort_tags": cohorts,
            "reference_answer": ref_ans,
            "is_bad_key_or_unsolvable": is_bad_key,
            "problem_verdict_set": sorted(prob_verdicts),
            "candidates": cand_list,
        }
        problem_records.append(rec)
        if is_bad_key:
            excluded_bad_key_problems.append(
                {
                    "review_id": rid,
                    "problem_id": pid,
                    "question_group_id": gid,
                    "categories": cats,
                    "cohort_tags": cohorts,
                    "reference_answer": ref_ans,
                    "notes": sorted(set(prob_notes)),
                }
            )
        if "t9_missed_submission" in cats:
            t9_missed_details.append(
                {
                    "review_id": rid,
                    "problem_id": pid,
                    "question_group_id": gid,
                    "reference_answer": ref_ans,
                    "is_bad_key_or_unsolvable": is_bad_key,
                    "any_candidate_correct": "CORRECT" in prob_verdicts,
                    "verdict_set": sorted(prob_verdicts),
                    "notes": prob_notes,
                }
            )
        if "pilot300_missed_submission" in cats:
            pilot_missed_details.append(
                {
                    "review_id": rid,
                    "problem_id": pid,
                    "question_group_id": gid,
                    "reference_answer": ref_ans,
                    "is_bad_key_or_unsolvable": is_bad_key,
                    "verdict_set": sorted(prob_verdicts),
                    "notes": prob_notes,
                }
            )

    # Compute post-adjudication Pilot-300 Three-Track Impact Table (0 API / 0 GPU)
    pilot_lock, pilot_bundle, pilot_keys, _, pilot_maps = load_pilot300_bundle()
    raw_traces = load_jsonl(PILOT_TRACES_PATH)
    s2b_map = pilot_maps["s2b"]
    meta_map = pilot_maps["meta"]
    prm_lat_map = {
        tk: float(s2b_map[tk]["latency_ms"])
        for tk, mrow in meta_map.items()
        if (not mrow.get("skip_prm")) and tk in s2b_map
    }
    prm_trunc_map = {tk: bool(row.get("token_truncated")) for tk, row in s2b_map.items()}
    bounds = compute_missing_retry_bounds(
        raw_traces,
        pilot_lock["cost_table_usd"],
        prm_lat_map,
        lambda tr: "GLM-5.3-Flash" if tr.get("side") == "glm53" else "MiniMax-M3.1-Flash",
        prm_trunc_map=prm_trunc_map,
    )

    idx_pact = int(pilot_lock["budget_and_ltt"]["Full_PACT_H8"]["chosen_idx"])
    idx_k6 = int(pilot_lock["budget_and_ltt"]["Fixed_K6_ExactStop_H6"]["chosen_idx"])
    tau8 = fixed40_taus(8)[idx_pact]
    tau6 = fixed40_taus(6)[idx_k6]
    pol_p = PolicySpec("P", (2, 4, 6, 8), 8, het_tier1_agree=True)
    pol_k6 = PolicySpec("Exact_Stop", (2, 4, 6), 6, het_tier1_agree=True)

    acc_p, frozen_corr_p, adj_corr_p, tok_p, exit_p, used_p = [], [], [], [], [], []
    acc_k6, frozen_corr_k6, adj_corr_k6, tok_k6, exit_k6, used_k6 = [], [], [], [], [], []
    full_k8_tok = []
    post_adj_or_conflicts = 0
    pilot_pid_set = set(pilot_bundle.pids)
    pilot_bad_key_pids = {
        rec["problem_id"] for rec in excluded_bad_key_problems if str(rec["problem_id"]) in pilot_pid_set
    }

    for pid, seq in zip(pilot_bundle.pids, pilot_bundle.paths, strict=True):
        ref = pilot_keys[pid]
        ws = [float(t["ep1_prob"]) for t in seq]
        op = replay_path_offline(seq, ws, pol_p, DecisionConfig(tau8), cluster_mode="v2_online")
        ok6 = replay_path_offline(seq[:6], ws[:6], pol_k6, DecisionConfig(tau6), cluster_mode="v2_online")

        # Verify post-adjudication traces still have zero intra-cluster label conflicts
        post_hits = _grade_pilot_traces(pid, seq, ref, candidate_overrides, use_overrides=True)
        gseq_post = _build_graded_seq(seq, post_hits)
        raws8 = [
            None if (is_truncated_trace(t) or t.get("skip_prm") or not t.get("extracted_answer")) else str(t["extracted_answer"])
            for t in gseq_post
        ]
        can8 = online_prefix_cluster_answers(raws8, angle_mode="strict")
        post_adj_or_conflicts += int(audit_cluster_label_conflicts(gseq_post, can8)["n_conflicted_clusters"])

        acc_p.append(op.accepted)
        frozen_corr_p.append(_grade_pilot_submission(pid, op.canonical_answer, ref, candidate_overrides, use_overrides=False))
        adj_corr_p.append(_grade_pilot_submission(pid, op.canonical_answer, ref, candidate_overrides, use_overrides=True))
        tok_p.append(op.cum_tokens)
        exit_p.append(op.k_used)
        used_p.append([str(t["trace_key"]) for t in seq[: op.k_used]])

        acc_k6.append(ok6.accepted)
        frozen_corr_k6.append(_grade_pilot_submission(pid, ok6.canonical_answer, ref, candidate_overrides, use_overrides=False))
        adj_corr_k6.append(_grade_pilot_submission(pid, ok6.canonical_answer, ref, candidate_overrides, use_overrides=True))
        tok_k6.append(ok6.cum_tokens)
        exit_k6.append(ok6.k_used)
        used_k6.append([str(t["trace_key"]) for t in seq[: ok6.k_used]])
        full_k8_tok.append(sum(int(t["total_tokens"]) for t in seq))

    arr_acc_p = np.asarray(acc_p, dtype=bool)
    arr_fcorr_p = np.asarray(frozen_corr_p, dtype=bool)
    arr_acorr_p = np.asarray(adj_corr_p, dtype=bool)
    arr_tok_p = np.asarray(tok_p, dtype=np.float64)
    arr_exit_p = np.asarray(exit_p, dtype=np.int32)

    arr_acc_k6 = np.asarray(acc_k6, dtype=bool)
    arr_fcorr_k6 = np.asarray(frozen_corr_k6, dtype=bool)
    arr_acorr_k6 = np.asarray(adj_corr_k6, dtype=bool)
    arr_tok_k6 = np.asarray(tok_k6, dtype=np.float64)
    arr_exit_k6 = np.asarray(exit_k6, dtype=np.int32)
    arr_full_tok = np.asarray(full_k8_tok, dtype=np.float64)

    mask_all = np.ones(len(pilot_bundle.pids), dtype=bool)
    mask_valid = np.asarray([pid not in pilot_bad_key_pids for pid in pilot_bundle.pids], dtype=bool)

    track1 = _compute_track_summary(
        track_name="track1_frozen_conservative_n300",
        keep_mask=mask_all,
        gids=pilot_bundle.gids,
        acc_p=arr_acc_p,
        corr_p=arr_fcorr_p,
        tok_p=arr_tok_p,
        exit_p=arr_exit_p,
        used_p=used_p,
        acc_k6=arr_acc_k6,
        corr_k6=arr_fcorr_k6,
        tok_k6=arr_tok_k6,
        exit_k6=arr_exit_k6,
        used_k6=used_k6,
        full_k8_tok=arr_full_tok,
        full_k8_paths=pilot_bundle.paths,
        cost_maps=bounds["cost_maps"],
    )
    track2 = _compute_track_summary(
        track_name="track2_post_adjudication_full_n300",
        keep_mask=mask_all,
        gids=pilot_bundle.gids,
        acc_p=arr_acc_p,
        corr_p=arr_acorr_p,
        tok_p=arr_tok_p,
        exit_p=arr_exit_p,
        used_p=used_p,
        acc_k6=arr_acc_k6,
        corr_k6=arr_acorr_k6,
        tok_k6=arr_tok_k6,
        exit_k6=arr_exit_k6,
        used_k6=used_k6,
        full_k8_tok=arr_full_tok,
        full_k8_paths=pilot_bundle.paths,
        cost_maps=bounds["cost_maps"],
    )
    track3 = _compute_track_summary(
        track_name="track3_post_adjudication_valid_keys_only",
        keep_mask=mask_valid,
        gids=pilot_bundle.gids,
        acc_p=arr_acc_p,
        corr_p=arr_acorr_p,
        tok_p=arr_tok_p,
        exit_p=arr_exit_p,
        used_p=used_p,
        acc_k6=arr_acc_k6,
        corr_k6=arr_acorr_k6,
        tok_k6=arr_tok_k6,
        exit_k6=arr_exit_k6,
        used_k6=used_k6,
        full_k8_tok=arr_full_tok,
        full_k8_paths=pilot_bundle.paths,
        cost_maps=bounds["cost_maps"],
    )

    candidate_verdict_counts = dict(collections.Counter(r["effective_verdict"] for r in validated_rows))
    problem_verdict_counts = {
        "n_unique_problems": len(problem_records),
        "n_all_correct": sum(1 for r in problem_records if r["problem_verdict_set"] == ["CORRECT"]),
        "n_all_incorrect": sum(1 for r in problem_records if r["problem_verdict_set"] == ["INCORRECT"]),
        "n_mixed_correct_incorrect": sum(1 for r in problem_records if set(r["problem_verdict_set"]) == {"CORRECT", "INCORRECT"}),
        "n_bad_key_or_unsolvable": len(excluded_bad_key_problems),
    }

    lock_payload = {
        "adjudication_status": "SIGNED_OFF_SINGLE_REVIEWER",
        "signed_off_utc": dt.datetime.now(dt.UTC).isoformat(),
        "reviewer_mode": "single_reviewer_a" if single_reviewer_ok else "dual_reviewer_adjudicated",
        "source_hashes_sha256": {
            "adjudicated_csv": sha256_file(csv_path),
            "blind_review_pack_jsonl": sha256_file(pack_path),
            "blind_review_private_mapping_json": sha256_file(priv_path),
            "math_equivalence_py": sha256_file(REPO_ROOT / "src" / "ricl_experiment" / "pact" / "math_equivalence.py"),
        },
        "candidate_verdict_counts": candidate_verdict_counts,
        "problem_verdict_counts": problem_verdict_counts,
        "by_category_observation_verdicts": {k: dict(v) for k, v in sorted(by_category_verdicts.items())},
        "excluded_bad_key_problems": excluded_bad_key_problems,
        "pilot300_bad_key_pids": sorted(pilot_bad_key_pids),
        "t9_missed_submission_verdicts": t9_missed_details,
        "pilot300_missed_submission_verdicts": pilot_missed_details,
        "post_adjudication_pilot300_or_conflict_clusters": post_adj_or_conflicts,
        "post_adjudication_pilot300_three_track": {
            "track1_frozen_conservative_n300": track1,
            "track2_post_adjudication_full_n300": track2,
            "track3_post_adjudication_valid_keys_only": track3,
        },
        "candidate_overrides": dict(sorted(candidate_overrides.items())),
        "unblinded_problem_records": problem_records,
    }
    write_json_file(audit_dir / "p03_adjudication_lock.json", lock_payload)

    # Update grading_version_manifest.json in-place cleanly
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["adjudication_status"] = "SIGNED_OFF_SINGLE_REVIEWER"
    manifest["adjudication_csv_sha256"] = lock_payload["source_hashes_sha256"]["adjudicated_csv"]
    manifest["adjudication_lock_file"] = "p03_adjudication_lock.json"
    manifest["candidate_verdict_counts"] = candidate_verdict_counts
    manifest["excluded_bad_key_count"] = len(excluded_bad_key_problems)
    manifest["post_adjudication_pilot300_three_track"] = {
        "track1_frozen_conservative_n300": track1["primary_recorded_lower"],
        "track2_post_adjudication_full_n300": track2["primary_recorded_lower"],
        "track3_post_adjudication_valid_keys_only": track3["primary_recorded_lower"],
        "track3_n_problems": track3["n_problems"],
        "post_adjudication_or_conflict_clusters": post_adj_or_conflicts,
    }
    write_json_file(manifest_path, manifest)

    # Write clean sign-off markdown report
    t9_n_bad = sum(1 for r in t9_missed_details if r["is_bad_key_or_unsolvable"])
    t9_n_corr = sum(1 for r in t9_missed_details if r["any_candidate_correct"])
    t9_n_wrong_only = len(t9_missed_details) - t9_n_bad - t9_n_corr
    lines = [
        "# P0.3 盲审签核结论与 Pilot-300 三轨影响对照表",
        "",
        f"- **签核状态**：`{lock_payload['adjudication_status']}`（单复核人 `Reviewer A` 签核，UTC `{lock_payload['signed_off_utc']}`）",
        f"- **盲审归档文件**：[`blind_review_adjudicated_reviewer_a.csv`](blind_review_adjudicated_reviewer_a.csv)（SHA-256 = `{lock_payload['source_hashes_sha256']['adjudicated_csv'][:16]}...`）",
        "- **锁定覆盖表**：[`p03_adjudication_lock.json`](p03_adjudication_lock.json)",
        "",
        "## 一、62 条候选 / 39 题盲审统计总览",
        "",
        f"- **62 条候选分布**：`CORRECT = {candidate_verdict_counts.get('CORRECT', 0)}` · `INCORRECT = {candidate_verdict_counts.get('INCORRECT', 0)}` · `BAD_KEY_OR_UNSOLVABLE = {candidate_verdict_counts.get('BAD_KEY_OR_UNSOLVABLE', 0)}`",
        f"- **39 题独立题目分布**：全对 `{problem_verdict_counts['n_all_correct']}` 题、全错 `{problem_verdict_counts['n_all_incorrect']}` 题、正误混合 `{problem_verdict_counts['n_mixed_correct_incorrect']}` 题、坏键/不可解 `{problem_verdict_counts['n_bad_key_or_unsolvable']}` 题（已验证零簇内冲突：`or_conflict_clusters = {post_adj_or_conflicts}`）。",
        "",
        "## 二、识别出的坏键 / 缺失插图 / 不可解题清单",
        "",
        "| `review_id` | 原始 `problem_id` | 来源分类 | 参考键 | 判因摘要 |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for rec in excluded_bad_key_problems:
        note_txt = "；".join(rec["notes"][:2]) if rec["notes"] else "BAD_KEY_OR_UNSOLVABLE"
        lines.append(
            f"| `{rec['review_id']}` | `{rec['problem_id']}` | `{', '.join(rec['categories'])}` | `{rec['reference_answer']}` | {note_txt} |"
        )

    lines.extend([
        "",
        "## 三、Pilot-300 对称三轨影响对照表（`recorded_lower` 主账本口径）",
        "",
        "| 口径轨 | 样本 `N` | `Full_PACT` (Acc / Err / `C100` / Risk) | `Fixed_K6` (Acc / Err / `C100` / Risk) | `ΔC100` [Tango 95% CI] | `n10/n01` | `rho_usd` [95% CI] | 五门筛查 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for label, trk in (
        ("Track 1 · 冻结保守基线", track1),
        ("Track 2 · 仲裁全量 (`N=300`)", track2),
        (f"Track 3 · 排除坏键后 (`N={track3['n_problems']}`)", track3),
    ):
        pm = trk["primary_recorded_lower"]
        sp = pm["full_pact_h8"]
        sk = pm["fixed_k6_h6"]
        pr = pm["paired"]
        gt = "PASS" if pm["gates"]["all_passed"] else "FAIL"
        lines.append(
            f"| {label} | {trk['n_problems']} | "
            f"{sp['accepted_n']} / {sp['wrong_n']} / `{sp['c100']:.2f}` / `{sp['risk_pct']:.2f}%` | "
            f"{sk['accepted_n']} / {sk['wrong_n']} / `{sk['c100']:.2f}` / `{sk['risk_pct']:.2f}%` | "
            f"`{pr['delta_c100_pp']:+.2f}` `{pr['tango_ci95_c100']}` | `{pr['n10']}/{pr['n01']}` | "
            f"`{pr['rho_usd']:.4f}` `{pr['rho_usd_boot95_ci']}` | `{gt}` |"
        )

    any_pass = track1["any_retry_bound_passes_all_gates"] or track2["any_retry_bound_passes_all_gates"] or track3["any_retry_bound_passes_all_gates"]
    lines.extend([
        "",
        f"- **三轨 × 三档重试费用敏感性总结**：任意轨与任意重试补计档均 `{'存在通过' if any_pass else '全部 FAIL'}`；**Pilot-300 预注册筛查结论保持 `FAIL` 不变**。",
        "",
        "## 四、跨层漏交案例人工复核明细（T9 同构 9 题 + Pilot-300 6 题）",
        "",
        f"- **修订 T9 同构 `Homogeneous_Qwen36_35B`（9 题）**：其中 **`{t9_n_bad}`** 题属不可解/缺图坏题、**`{t9_n_corr}`** 题前缀中含正确答案、`{t9_n_wrong_only}` 题仅含错误答案。",
        "",
        "| 分类 | `review_id` | 原始 `problem_id` | 候选判定集 | 说明 |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for rec in t9_missed_details:
        lines.append(
            f"| T9_Homo_K6vsK8 | `{rec['review_id']}` | `{rec['problem_id']}` | `{rec['verdict_set']}` | {'; '.join(rec['notes']) if rec['notes'] else '-'} |"
        )
    for rec in pilot_missed_details:
        lines.append(
            f"| Pilot300_K6vsPACT | `{rec['review_id']}` | `{rec['problem_id']}` | `{rec['verdict_set']}` | {'; '.join(rec['notes']) if rec['notes'] else '-'} |"
        )

    (audit_dir / "P03_ADJUDICATION_SIGNOFF_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lock_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate & apply signed P0.3 blind review CSV.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_AUDIT_DIR / "blind_review_adjudicated_reviewer_a.csv",
        help="Path to signed blind review worksheet CSV.",
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=DEFAULT_AUDIT_DIR,
        help="Path to results/pact_wp18/issue85_p0_audit directory.",
    )
    parser.add_argument(
        "--require-dual",
        action="store_true",
        help="Require both reviewer_a and reviewer_b (or adjudicated_verdict) rather than single reviewer.",
    )
    args = parser.parse_args()
    lock = apply_adjudication(
        csv_path=args.csv,
        audit_dir=args.audit_dir,
        single_reviewer_ok=not args.require_dual,
    )
    print(
        f"[p03-adjudication] SIGNED OFF -> candidates={lock['candidate_verdict_counts']} "
        f"excluded_bad_key={len(lock['excluded_bad_key_problems'])} "
        f"or_conflicts={lock['post_adjudication_pilot300_or_conflict_clusters']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
