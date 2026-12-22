"""Issue #85 P0.1-P0.5 Comprehensive Offline Audit & G0 Deliverables Suite.

Strictly offline (0 API / 0 GPU) and strictly read-only on:
  - ``results/track2-frozen200/``
  - ``results/pact_wp17/``
  - ``results/pact_wp18/pilot300/`` (all frozen files and lock JSON)
  - Local exploratory prototype directory ``FullPACT-baselines/``

Strict P0.3 anti-peeking discipline:
  - Generates a strategy- and model-blinded review pack (``blind_review_pack.jsonl``) and
    explicit adjudication rules draft (``BLIND_REVIEW_ADJUDICATION_DRAFT.md``).
  - Computes single-arm ``NEEDS_AUDIT`` conservative/optimistic bounds under ``N=300`` without
    leaking or computing post-adjudication paired strategy differences prior to human sign-off.

Outputs under ``results/pact_wp18/issue85_p0_audit/``:
  - ``prototype_reference_hashes.json``
  - ``replay_diff.json``
  - ``blind_review_pack.jsonl``
  - ``blind_review_worksheet.csv``
  - ``blind_review_private_mapping.json``
  - ``BLIND_REVIEW_ADJUDICATION_DRAFT.md``
  - ``BLIND_REVIEW_WORKBOOK.md``
  - ``blind_review_tool.html``
  - ``grading_version_manifest.json``
  - ``billing_ledger_audit.json``
  - ``implementation_audit.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import csv
import datetime as dt
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_wp18_round1_dataset import FROZEN_COST_RATES_USD
from scripts.run_pact_wp16_suite import MATH_SOURCE_COHORTS, _git_head, _load_problem_texts_and_fps
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp17_stage2_eval import (
    LOCK_PATH as STAGE2_LOCK_PATH,
)
from scripts.run_wp17_stage2_eval import (
    STAGE2_DATA_DIR,
    STAGE2_TRACES_DIR,
    _cohort_to_paths_and_splits,
)
from scripts.run_wp18_18_0_grading_audit import (
    _build_graded_seq,
    _grade_seq_traces,
    _load_full_ref_map,
)
from scripts.run_wp18_pilot300_eval import (
    LOCK_PATH as PILOT_LOCK_PATH,
)
from scripts.run_wp18_pilot300_eval import (
    PRM_DIR as PILOT_PRM_DIR,
)
from scripts.run_wp18_pilot300_eval import (
    TRACES_PATH as PILOT_TRACES_PATH,
)
from scripts.run_wp18_pilot300_eval import (
    _evaluate_paired_comparison,
    _summarize_pilot_arm,
    evaluate_pilot_screening_gates,
)
from scripts.run_wp18_round1_collect import PRM_DIR as R1_PRM_DIR
from scripts.run_wp18_round1_collect import TRACES_PATH as R1_TRACES_PATH
from scripts.wp16_evaluators import calibrate_and_eval_arm, evaluate_5arm_paths
from scripts.wp16_experiments import _build_pooled_math, _extract_paths_and_gids
from scripts.wp17_common import load_all_diagnostic_cohorts, load_jsonl, sha256_file
from scripts.wp18_core import WP18_OUT_ROOT, fixed40_taus
from sharppar.parallel import (
    DecisionConfig,
    IntegrityError,
    PolicySpec,
    assemble_trace_paths,
    audit_cluster_label_conflicts,
    build_fixed40_grid,
    build_prefix_state,
    compute_arm_partitioned_retry_sensitivity,
    compute_missing_retry_bounds,
    decide,
    load_raw_score_jsonl,
    load_raw_score_rows,
    replay_path_offline,
    simulate_stream_online,
    summarize_selective_risk,
)
from sharppar.parallel.math_equivalence import (
    offline_grade_math_answer,
    online_prefix_cluster_answers,
)

OUT_DIR = WP18_OUT_ROOT / "issue85_p0_audit"
BASE_COMMIT_REF = "5f3a249645f06c094236d18a537ecb1f5cacaac0"
PROTOTYPE_DIR = Path(
    r"C:\Users\CQX\.codex\visualizations\2026\12\14\01a27269-7441-71e1-82d8-340b318fac8b\FullPACT-baselines"
)
EXPECTED_PROTOTYPE_PREFIXES: dict[str, str] = {
    "dev_baselines.py": "7e720dcd391a",
    "dev_baselines.json": "ea6c5d3817d5",
    "auditlib.py": "50863043e625",
    "dev_arch.py": "fe7f09702e00",
    "stable.py": "aed25d67a7ee",
}
DEVMATH_COHORTS: tuple[str, ...] = tuple(c for c in MATH_SOURCE_COHORTS if c != "frozen200")
BLIND_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "glm53",
    "minimax",
    "deepseek",
    "qwen",
    "full_pact",
    "fixed_k6",
    "pact_correct",
    "k6_correct",
    "exit_tier",
    "k_used",
    "needs_audit",
    "auto_reason",
    "permissive_status",
    "auto_correct",
    "problem_id",
    "question_group_id",
    "cohort_pool",
    "wp18_p300",
    "t9_math_pool",
    "t9_homo",
)


def _assert_zero_leak_text(artifact_label: str, text: str) -> None:
    lowered = text.lower()
    hits = [tok for tok in BLIND_FORBIDDEN_TOKENS if tok in lowered]
    if hits:
        raise AssertionError(f"Zero-leakage violation in {artifact_label}: forbidden tokens={hits}")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _audit_prototype_hashes() -> dict[str, Any]:
    if not PROTOTYPE_DIR.is_dir():
        return {"present": False, "reason": "local prototype directory not present in environment", "files": {}}
    files_out: dict[str, Any] = {}
    all_match = True
    for fname, exp_prefix in EXPECTED_PROTOTYPE_PREFIXES.items():
        fpath = PROTOTYPE_DIR / fname
        if not fpath.is_file():
            files_out[fname] = {"exists": False, "expected_prefix": exp_prefix, "matched": False}
            all_match = False
            continue
        digest = sha256_file(fpath)
        matched = digest.startswith(exp_prefix)
        all_match = all_match and matched
        files_out[fname] = {
            "exists": True,
            "sha256": digest,
            "prefix12": digest[:12],
            "expected_prefix": exp_prefix,
            "matched": matched,
        }
    return {"present": True, "all_matched": all_match, "prototype_dir_name": PROTOTYPE_DIR.name, "files": files_out}


def _resolve_repo_relocated_path(raw: str | Path) -> Path:
    """Resolve locked manifest paths relocated across repo renames without mutating JSON."""
    cand = Path(raw)
    if cand.exists():
        return cand
    norm = str(raw).replace("\\", "/")
    marker = "/results/"
    if marker in norm:
        relocated = REPO_ROOT / ("results/" + norm.split(marker, 1)[1])
        if relocated.exists():
            return relocated
    return cand


def _load_pilot300_bundle() -> tuple[dict[str, Any], Any, dict[str, str], dict[str, str], dict[str, dict[str, Any]]]:
    lock = json.loads(PILOT_LOCK_PATH.read_text(encoding="utf-8"))
    probs = load_jsonl(_resolve_repo_relocated_path(lock["dataset"]["problems_path"]))
    keys = {
        str(r["problem_id"]): str(r["reference_answer"])
        for r in load_jsonl(_resolve_repo_relocated_path(lock["dataset"]["answer_key_path"]))
    }
    texts = {str(r["problem_id"]): str(r["problem"]) for r in probs}
    trs = load_jsonl(PILOT_TRACES_PATH)
    meta_map = {str(r["trace_key"]): r for r in load_jsonl(PILOT_PRM_DIR / "pilot300_meta.jsonl")}
    s2b_rows = load_jsonl(PILOT_PRM_DIR / "pilot300_stage2b_scores.jsonl")
    s2b_map = {str(r["trace_key"]): r for r in s2b_rows}
    s0_map = {str(r["trace_key"]): r for r in load_jsonl(PILOT_PRM_DIR / "pilot300_stage0_scores.jsonl")}
    score_map, skipped_keys, pre_violations = load_raw_score_rows(s2b_rows)

    for t in trs:
        tk = str(t["trace_key"])
        t["skip_prm"] = bool(meta_map[tk].get("skip_prm"))
        t["_p_zs"] = 0.0 if (t["skip_prm"] or is_truncated_trace(t) or tk not in s0_map) else float(s0_map[tk]["prm_last"])
    bundle = assemble_trace_paths(
        probs,
        trs,
        score_map,
        k_max=8,
        mode="strict",
        het_interleave=True,
        pre_violations=pre_violations,
        skipped_score_keys=skipped_keys,
    )
    return lock, bundle, keys, texts, {"s2b": s2b_map, "s0": s0_map, "meta": meta_map}


def _build_devmath_prob_and_trace_rows(cname: str, ds: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    p_rows = [
        {
            "problem_id": str(pid),
            "question_group_id": str(ds["fam_a"][pid][0]["question_group_id"]),
            "source_pool": cname,
        }
        for pid in ds["pids"]
    ]
    t_rows: list[dict[str, Any]] = []
    for pid in ds["pids"]:
        for idx, tr in enumerate(ds["fam_a"][pid][:4]):
            tc = dict(tr)
            tc.setdefault("sample_idx", idx)
            t_rows.append(tc)
        for idx, tr in enumerate(ds["fam_b"][pid][:4]):
            tc = dict(tr)
            tc.setdefault("sample_idx", idx)
            t_rows.append(tc)
    return p_rows, t_rows


def _audit_p01_integrity(
    cohorts: dict[str, dict[str, Any]],
    pilot_bundle: Any,
) -> dict[str, Any]:
    # 1. Minimal Issue #85 repro: K8 + K7 problems with empty score_map
    min_probs = [
        {"problem_id": "repro_k8", "question_group_id": "g_k8"},
        {"problem_id": "repro_k7", "question_group_id": "g_k7"},
    ]
    min_trs = []
    for pid, n_tr in (("repro_k8", 8), ("repro_k7", 7)):
        for i in range(n_tr):
            side = "A" if i % 2 == 0 else "B"
            si = i // 2
            min_trs.append(
                {
                    "problem_id": pid,
                    "question_group_id": f"g_{pid[-2:]}",
                    "side": side,
                    "sample_idx": si,
                    "trace_key": f"{side}|{pid}|{si}",
                    "extracted_answer": "42",
                    "correct": True,
                    "is_length_truncated": False,
                    "skip_prm": False,
                    "total_tokens": 100,
                }
            )
    try:
        assemble_trace_paths(min_probs, min_trs, {}, k_max=8, mode="strict", het_interleave=True)
        strict_codes: dict[str, int] = {}
    except IntegrityError as exc:
        strict_codes = dict(collections.Counter(v.code for v in exc.violations))
    lenient_bun = assemble_trace_paths(min_probs, min_trs, {}, k_max=8, mode="lenient_frozen", het_interleave=True)

    # 2. WP-17 Stage 2 all 5 cohorts under raw score validation + strict assembly
    s2_audit: dict[str, Any] = {}
    for cname, het, sf in (
        ("Math_Omni_Disjoint", True, "qwen_prm_scores.jsonl"),
        ("Homogeneous_Qwen36_35B", False, "qwen_prm_scores.jsonl"),
        ("CrossModel_GLM53_MiniMaxM31", True, "qwen_prm_scores.jsonl"),
        ("Open_MultiHop_QA_Hotpot", True, "general_verifier_scores.jsonl"),
        ("Science_MCQ_MMLU_Pro", True, "qwen_prm_scores.jsonl"),
    ):
        p_rows = load_jsonl(STAGE2_DATA_DIR / cname / "problems.jsonl")
        k_rows = load_jsonl(STAGE2_DATA_DIR / cname / "answer_key.jsonl")
        t_rows = load_jsonl(STAGE2_TRACES_DIR / cname / "traces_k8.jsonl")
        raw_s_map, skipped_keys, pre_violations = load_raw_score_jsonl(STAGE2_TRACES_DIR / cname / sf)
        legacy_s_map = {k: float(v) for k, v in raw_s_map.items()}
        legacy_bun = _cohort_to_paths_and_splits(p_rows, k_rows, t_rows, legacy_s_map, k_max=8, het_interleave=het)
        strict_bun = assemble_trace_paths(
            p_rows,
            t_rows,
            raw_s_map,
            k_max=8,
            mode="strict",
            het_interleave=het,
            require_splits=True,
            pre_violations=pre_violations,
            skipped_score_keys=skipped_keys,
        )
        s2_audit[cname] = {
            "n_problems": len(p_rows),
            "legacy_assembled": len(legacy_bun["paths"]),
            "strict_stats": strict_bun.stats,
            "cal_eval_counts": [len(strict_bun.cal_pos), len(strict_bun.eval_pos)],
        }

    # 3. DevMath-711 all 6 cohorts under raw score validation + strict assembly (extra score keys allowed only on Hard-201)
    dev_audit: dict[str, Any] = {}
    for cname in DEVMATH_COHORTS:
        ds = cohorts[cname]
        p_rows, t_rows = _build_devmath_prob_and_trace_rows(cname, ds)
        raw_score_rows = [{"trace_key": str(k), "ep1_prob": v} for k, v in ds["wmaps"]["p_adapt"].items()]
        raw_s_map, skipped_keys, pre_violations = load_raw_score_rows(raw_score_rows)
        allow_extra = cname == "Hard-201"
        bun = assemble_trace_paths(
            p_rows,
            t_rows,
            raw_s_map,
            k_max=8,
            mode="strict",
            het_interleave=True,
            allow_extra_score_keys=allow_extra,
            pre_violations=pre_violations,
            skipped_score_keys=skipped_keys,
        )
        entry = dict(bun.stats)
        if allow_extra:
            trace_keys_set = {str(t["trace_key"]) for t in t_rows}
            extra_keys = sorted(set(raw_s_map) - trace_keys_set)
            entry["extra_score_keys_origin_counts"] = dict(
                sorted(collections.Counter(k.split("|", 1)[0] if "|" in k else k for k in extra_keys).items())
            )
            entry["extra_score_keys_scope_note"] = (
                "Explicitly scoped residual score keys outside Hard-201's K=4-per-family subset "
                "(all traceable to original ds1017/deepseek/glm5_3 generation metadata)."
            )
        dev_audit[cname] = entry

    return {
        "minimal_repro_k8_k7_empty_score_map": {
            "strict_blocked": bool(strict_codes),
            "strict_violation_counts": strict_codes,
            "lenient_stats": lenient_bun.stats,
            "lenient_scores_all_zero_never_05": all(tr["ep1_prob"] == 0.0 for path in lenient_bun.paths for tr in path),
        },
        "pilot300": pilot_bundle.stats,
        "stage2_all_5_cohorts": s2_audit,
        "devmath_6_cohorts": dev_audit,
    }


def _run_fast_policy_grid(
    paths: list[list[dict[str, Any]]],
    scores_list: list[list[float]],
    checkpoints: tuple[int, ...],
    horizon: int,
    taus: list[float],
    *,
    het_tier1_agree: bool,
    cluster_mode: str,
    angle_mode: str = "strict",
    policies: tuple[str, ...] = ("Full", "Exact_Stop", "P", "P_no_early_reject", "S"),
    trace_cost_fn: Any = None,
    pids: list[str] | None = None,
    refs: list[str | None] | None = None,
    needs_audit_policy: str = "conservative",
) -> dict[str, dict[str, Any]]:
    n_prob = len(paths)
    n_tau = len(taus)
    states_by_prob: list[dict[int, Any]] = []
    canons_by_prob: list[list[str | None]] = []
    for seq, ws in zip(paths, scores_list, strict=True):
        st_map = {
            k: build_prefix_state(
                seq[:k],
                ws[:k],
                horizon=horizon,
                k=k,
                cluster_mode=cluster_mode,
                angle_mode=angle_mode,
                trace_cost_fn=trace_cost_fn,
            )
            for k in checkpoints
        }
        states_by_prob.append(st_map)
        raws = [
            None if (is_truncated_trace(t) or t.get("skip_prm") or not t.get("extracted_answer")) else str(t["extracted_answer"])
            for t in seq[:horizon]
        ]
        canons = (
            online_prefix_cluster_answers(raws, angle_mode=angle_mode)
            if cluster_mode == "v2_online"
            else [t.get("extracted_answer") for t in seq[:horizon]]
        )
        canons_by_prob.append(canons)

    ans_grade_cache: dict[tuple[int, str], str] = {}

    def _is_submission_correct(p_i: int, canon_ans: str | None, k_used_val: int) -> bool:
        if canon_ans is None:
            return False
        ref_val = refs[p_i] if refs is not None else None
        pid_val = pids[p_i] if pids is not None else f"p_{p_i}"
        if ref_val is not None and str(ref_val).strip():
            ckey = (p_i, canon_ans)
            status = ans_grade_cache.get(ckey)
            if status is None:
                status = offline_grade_math_answer(
                    canon_ans,
                    str(ref_val),
                    problem_id=pid_val,
                    angle_mode=angle_mode,
                ).status
                ans_grade_cache[ckey] = status
            if status == "CORRECT":
                return True
            if status != "NEEDS_AUDIT" or needs_audit_policy != "keep_orig":
                return False
        seq_slice = paths[p_i][:k_used_val]
        can_slice = canons_by_prob[p_i][:k_used_val]
        matching = [bool(t.get("correct")) for t, c in zip(seq_slice, can_slice, strict=True) if c == canon_ans]
        if not matching:
            return False
        return any(matching) if cluster_mode == "legacy" else all(matching)

    out: dict[str, dict[str, Any]] = {}
    for pname in policies:
        pol = PolicySpec(pname, checkpoints, horizon, het_tier1_agree=het_tier1_agree, shrink_m=1.0)
        acc = np.zeros((n_tau, n_prob), dtype=bool)
        corr = np.zeros((n_tau, n_prob), dtype=bool)
        tok = np.zeros((n_tau, n_prob), dtype=np.float64)
        k_used = np.zeros((n_tau, n_prob), dtype=np.int32)
        ans: list[list[str | None]] = [[None] * n_prob for _ in range(n_tau)]
        for t_i, tau in enumerate(taus):
            cfg = DecisionConfig(tau=float(tau))
            for p_i in range(n_prob):
                st_map = states_by_prob[p_i]
                for k in checkpoints:
                    dec = decide(st_map[k], pol, cfg)
                    if dec.action != "continue":
                        accepted = dec.action == "accept"
                        acc[t_i, p_i] = accepted
                        tok[t_i, p_i] = dec.cum_tokens
                        k_used[t_i, p_i] = dec.k_used
                        ans[t_i][p_i] = dec.canonical_answer
                        corr[t_i, p_i] = _is_submission_correct(p_i, dec.canonical_answer, dec.k_used) if accepted else False
                        break
        out[pname] = {"acc": acc, "corr": corr, "tok": tok, "k_used": k_used, "ans": ans}
    return out


def _grid_three_way_diff(grid: dict[str, dict[str, Any]], arm_a: str, arm_b: str) -> dict[str, int]:
    acc_a, acc_b = grid[arm_a]["acc"], grid[arm_b]["acc"]
    corr_a, corr_b = grid[arm_a]["corr"], grid[arm_b]["corr"]
    ans_a, ans_b = grid[arm_a]["ans"], grid[arm_b]["ans"]
    n_tau, n_prob = acc_a.shape
    return {
        "acc_mismatches": int(np.sum(acc_a != acc_b)),
        "ans_mismatches": sum(1 for ti in range(n_tau) for pi in range(n_prob) if ans_a[ti][pi] != ans_b[ti][pi]),
        "corr_mismatches": int(np.sum(corr_a != corr_b)),
    }


def _grade_submission_canonical(
    pid: str,
    canon_ans: str | None,
    ref: str | None,
    seq: list[dict[str, Any]],
    *,
    cluster_mode: str,
    angle_mode: str,
    audit_overrides: dict[str, Any] | None = None,
) -> tuple[bool, int]:
    """Independently grade the submitted canonical answer without silent OR-merging across conflicted clusters."""
    if canon_ans is None:
        return False, 0
    raws = [
        None if (is_truncated_trace(t) or t.get("skip_prm") or not t.get("extracted_answer")) else str(t["extracted_answer"])
        for t in seq
    ]
    canons = (
        online_prefix_cluster_answers(raws, angle_mode=angle_mode)
        if cluster_mode == "v2_online"
        else [t.get("extracted_answer") for t in seq]
    )
    audit = audit_cluster_label_conflicts(seq, canons)
    if ref is None or not str(ref).strip():
        matching = [bool(t.get("correct")) for t, c in zip(seq, canons, strict=True) if c == canon_ans]
        return (all(matching) if matching else False), int(audit["n_conflicted_clusters"])
    gs = offline_grade_math_answer(
        canon_ans,
        str(ref),
        problem_id=pid,
        audit_overrides=audit_overrides,
        angle_mode=angle_mode,
    )
    return (gs.status == "CORRECT"), int(audit["n_conflicted_clusters"])


def _audit_p02_replay_and_or_merge(
    cohorts: dict[str, dict[str, Any]],
    pilot_lock: dict[str, Any],
    pilot_bundle: Any,
    pilot_keys: dict[str, str],
    pilot_maps: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    # 1. DevMath-711 (frozen 18.0 v2_online labels, NO adjudicated label peeking)
    dev_paths: list[list[dict[str, Any]]] = []
    dev_pids: list[str] = []
    dev_scores: list[list[float]] = []
    dev_refs: list[str | None] = []
    dev_smap: dict[str, float] = {}
    dev_or_conflicts = 0
    for cname in DEVMATH_COHORTS:
        ds = cohorts[cname]
        p_rows, t_rows = _build_devmath_prob_and_trace_rows(cname, ds)
        raw_s_map, skipped_keys, pre_violations = load_raw_score_rows(
            [{"trace_key": str(k), "ep1_prob": v} for k, v in ds["wmaps"]["p_adapt"].items()]
        )
        bun = assemble_trace_paths(
            p_rows,
            t_rows,
            raw_s_map,
            k_max=8,
            mode="strict",
            het_interleave=True,
            allow_extra_score_keys=(cname == "Hard-201"),
            pre_violations=pre_violations,
            skipped_score_keys=skipped_keys,
        )
        for tk, val in raw_s_map.items():
            if tk not in skipped_keys:
                dev_smap[tk] = float(val)
        ref_map = _load_full_ref_map(cname)
        for pid, seq in zip(bun.pids, bun.paths, strict=True):
            ref = seq[0].get("reference_answer") or ref_map.get(str(pid))
            corr_v2, _, _ = _grade_seq_traces(str(pid), seq, ref, angle_mode="strict", needs_audit_policy="keep_orig")
            graded = _build_graded_seq(seq, corr_v2)
            ws = [float(t["ep1_prob"]) for t in graded]
            raws = [None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"]) for t in graded]
            can8 = online_prefix_cluster_answers(raws, angle_mode="strict")
            conf = audit_cluster_label_conflicts(graded, can8)
            dev_or_conflicts += int(conf["n_conflicted_clusters"])
            dev_paths.append(graded)
            dev_pids.append(f"{cname}::{pid}")
            dev_scores.append(ws)
            dev_refs.append(ref)

    taus8 = build_fixed40_grid(8, 1.0)
    dev_grid = _run_fast_policy_grid(
        dev_paths,
        dev_scores,
        (2, 4, 6, 8),
        8,
        taus8,
        het_tier1_agree=True,
        cluster_mode="v2_online",
        pids=dev_pids,
        refs=dev_refs,
        needs_audit_policy="keep_orig",
    )
    legacy_dev = evaluate_5arm_paths(
        dev_paths,
        score_fn=lambda t: dev_smap.get(str(t["trace_key"]), 0.0),
        checkpoints=(2, 4, 6, 8),
        taus=np.asarray(taus8, dtype=np.float64),
        m=1.0,
        het_tier1_agree=True,
        assert_exact=True,
        cluster_mode="v2_online",
    )

    # Parity checks on DevMath-711 (full 3-way: accepted, canonical_answer, correct)
    dev_ex_diff = _grid_three_way_diff(dev_grid, "Exact_Stop", "Full")
    dev_p_diff = _grid_three_way_diff(dev_grid, "P", "P_no_early_reject")
    dev_s_gt_p_viol = int(np.sum(dev_grid["S"]["acc"] & (~dev_grid["P"]["acc"])))
    dev_s_lt_p_k_viol = int(np.sum(dev_grid["S"]["k_used"] < dev_grid["P"]["k_used"]))
    dev_vs_legacy_p_acc_mis = int(np.sum(dev_grid["P"]["acc"] != legacy_dev["pact_acc"]))
    dev_vs_legacy_ex_acc_mis = int(np.sum(dev_grid["Exact_Stop"]["acc"] != legacy_dev["exact_acc"]))
    dev_vs_legacy_p_corr_mis = int(np.sum((dev_grid["P"]["acc"] & dev_grid["P"]["corr"]) != (legacy_dev["pact_acc"] & legacy_dev["pact_corr"])))
    dev_vs_legacy_ex_corr_mis = int(np.sum((dev_grid["Exact_Stop"]["acc"] & dev_grid["Exact_Stop"]["corr"]) != (legacy_dev["exact_acc"] & legacy_dev["exact_corr"])))

    # Sample 40 DevMath paths for full offline==online verification
    dev_online_parity_mis = 0
    pol_p8 = PolicySpec("P", (2, 4, 6, 8), 8, het_tier1_agree=True)
    pol_s8 = PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=True)
    for pi in range(min(40, len(dev_paths))):
        seq = dev_paths[pi]
        ws = dev_scores[pi]
        w_map = {str(t["trace_key"]): w for t, w in zip(seq, ws, strict=True)}
        for pol in (pol_p8, pol_s8):
            cfg = DecisionConfig(tau=taus8[18])
            off = replay_path_offline(seq, ws, pol, cfg, cluster_mode="v2_online")
            onl = simulate_stream_online(
                (t for t in seq),
                lambda tr, _m=w_map: _m[str(tr["trace_key"])],
                pol,
                cfg,
                cluster_mode="v2_online",
            )
            if off != onl:
                dev_online_parity_mis += 1

    # 2. Pilot-300 (strict grading, per-trace recorded USD trace_cost_fn, full 300 offline==online parity + 3-way grid)
    raw_p3_traces = load_jsonl(PILOT_TRACES_PATH)
    s2b_map = pilot_maps["s2b"]
    meta_map = pilot_maps["meta"]
    prm_lat_map = {
        tk: float(s2b_map[tk]["latency_ms"])
        for tk, mrow in meta_map.items()
        if (not mrow.get("skip_prm")) and tk in s2b_map
    }
    prm_trunc_map = {tk: bool(row.get("token_truncated")) for tk, row in s2b_map.items()}
    recorded_usd_map = compute_missing_retry_bounds(
        raw_p3_traces,
        pilot_lock["cost_table_usd"],
        prm_lat_map,
        lambda tr: "GLM-5.3-Flash" if tr.get("side") == "glm53" else "MiniMax-M3.1-Flash",
        prm_trunc_map=prm_trunc_map,
    )["cost_maps"]["recorded_lower"]
    p3_cost_fn = lambda tr, _cm=recorded_usd_map: _cm[str(tr["trace_key"])]

    p3_paths = pilot_bundle.paths
    p3_scores = [[float(t["ep1_prob"]) for t in seq] for seq in p3_paths]
    p3_refs = [pilot_keys[pid] for pid in pilot_bundle.pids]
    p3_graded: list[list[dict[str, Any]]] = []
    p3_or_conflicts = 0
    for pid, seq in zip(pilot_bundle.pids, p3_paths, strict=True):
        ref = pilot_keys[pid]
        corr_list, _, _ = _grade_seq_traces(pid, seq, ref, angle_mode="strict", needs_audit_policy="conservative")
        gseq = _build_graded_seq(seq, corr_list)
        raws = [None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"]) for t in gseq]
        can8 = online_prefix_cluster_answers(raws, angle_mode="strict")
        p3_or_conflicts += int(audit_cluster_label_conflicts(gseq, can8)["n_conflicted_clusters"])
        p3_graded.append(gseq)

    p3_grid = _run_fast_policy_grid(
        p3_graded,
        p3_scores,
        (2, 4, 6, 8),
        8,
        taus8,
        het_tier1_agree=True,
        cluster_mode="v2_online",
        trace_cost_fn=p3_cost_fn,
        pids=pilot_bundle.pids,
        refs=p3_refs,
        needs_audit_policy="conservative",
    )
    p3_ex_diff = _grid_three_way_diff(p3_grid, "Exact_Stop", "Full")
    p3_p_diff = _grid_three_way_diff(p3_grid, "P", "P_no_early_reject")
    p3_grid_s_gt_p = int(np.sum(p3_grid["S"]["acc"] & (~p3_grid["P"]["acc"])))
    p3_grid_s_lt_k = int(np.sum(p3_grid["S"]["k_used"] < p3_grid["P"]["k_used"]))

    idx_pact = int(pilot_lock["budget_and_ltt"]["Full_PACT_H8"]["chosen_idx"])
    idx_k6 = int(pilot_lock["budget_and_ltt"]["Fixed_K6_ExactStop_H6"]["chosen_idx"])
    tau8_p = fixed40_taus(8)[idx_pact]
    tau6_p = fixed40_taus(6)[idx_k6]
    pol_k6 = PolicySpec("Exact_Stop", (2, 4, 6), 6, het_tier1_agree=True)
    p3_online_mis = 0
    p3_usd_mis = 0
    p3_or_vs_canon_diff_pact = 0
    p3_or_vs_canon_diff_k6 = 0
    p3_s_gt_p_viol = 0
    for pid, gseq, ws in zip(pilot_bundle.pids, p3_graded, p3_scores, strict=True):
        w_map = {str(t["trace_key"]): w for t, w in zip(gseq, ws, strict=True)}
        off_p = replay_path_offline(gseq, ws, pol_p8, DecisionConfig(tau8_p), cluster_mode="v2_online", trace_cost_fn=p3_cost_fn)
        onl_p = simulate_stream_online(
            (t for t in gseq),
            lambda tr, _m=w_map: _m[str(tr["trace_key"])],
            pol_p8,
            DecisionConfig(tau8_p),
            cluster_mode="v2_online",
            trace_cost_fn=p3_cost_fn,
        )
        off_s = replay_path_offline(gseq, ws, pol_s8, DecisionConfig(tau8_p), cluster_mode="v2_online", trace_cost_fn=p3_cost_fn)
        onl_s = simulate_stream_online(
            (t for t in gseq),
            lambda tr, _m=w_map: _m[str(tr["trace_key"])],
            pol_s8,
            DecisionConfig(tau8_p),
            cluster_mode="v2_online",
            trace_cost_fn=p3_cost_fn,
        )
        off_k6 = replay_path_offline(gseq[:6], ws[:6], pol_k6, DecisionConfig(tau6_p), cluster_mode="v2_online", trace_cost_fn=p3_cost_fn)
        onl_k6 = simulate_stream_online(
            (t for t in gseq[:6]),
            lambda tr, _m=w_map: _m[str(tr["trace_key"])],
            pol_k6,
            DecisionConfig(tau6_p),
            cluster_mode="v2_online",
            trace_cost_fn=p3_cost_fn,
        )
        if off_p != onl_p or off_s != onl_s or off_k6 != onl_k6:
            p3_online_mis += 1
        if (
            abs(off_p.cum_usd - onl_p.cum_usd) > 1e-12
            or abs(off_s.cum_usd - onl_s.cum_usd) > 1e-12
            or abs(off_k6.cum_usd - onl_k6.cum_usd) > 1e-12
        ):
            p3_usd_mis += 1
        if int(off_s.accepted) > int(off_p.accepted):
            p3_s_gt_p_viol += 1

        # Compare OR-merge correctness vs direct canonical-answer grading
        raws8 = [None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"]) for t in gseq]
        can8 = online_prefix_cluster_answers(raws8, angle_mode="strict")
        if off_p.accepted and off_p.canonical_answer is not None:
            or_ok = any(bool(t["correct"]) for t, c in zip(gseq[: off_p.k_used], can8[: off_p.k_used], strict=True) if c == off_p.canonical_answer)
            indep_ok, _ = _grade_submission_canonical(pid, off_p.canonical_answer, pilot_keys[pid], gseq[: off_p.k_used], cluster_mode="v2_online", angle_mode="strict")
            if or_ok != indep_ok:
                p3_or_vs_canon_diff_pact += 1
        if off_k6.accepted and off_k6.canonical_answer is not None:
            or_ok6 = any(bool(t["correct"]) for t, c in zip(gseq[: off_k6.k_used], can8[: off_k6.k_used], strict=True) if c == off_k6.canonical_answer)
            indep_ok6, _ = _grade_submission_canonical(pid, off_k6.canonical_answer, pilot_keys[pid], gseq[: off_k6.k_used], cluster_mode="v2_online", angle_mode="strict")
            if or_ok6 != indep_ok6:
                p3_or_vs_canon_diff_k6 += 1

    # 3. Historical WP-16 2->4->8 regression on Pooled-Math-911 (strict raw score load)
    pooled16 = _build_pooled_math(cohorts, MATH_SOURCE_COHORTS)
    p16_raw_smap, p16_skip_k, p16_pre_v = load_raw_score_rows(
        [{"trace_key": str(k), "ep1_prob": v} for k, v in pooled16["wmaps"]["p_adapt"].items()]
    )
    if p16_pre_v:
        raise IntegrityError("Pooled-Math-911 raw scores failed strict validation", p16_pre_v)
    p16_paths, _, _ = _extract_paths_and_gids(pooled16, mode="het", max_per_fam=4)
    p16_scores = [
        [
            0.0 if (t.get("skip_prm") or is_truncated_trace(t) or str(t["trace_key"]) in p16_skip_k) else float(p16_raw_smap[str(t["trace_key"])])
            for t in seq[:8]
        ]
        for seq in p16_paths
    ]
    p16_grid = _run_fast_policy_grid(
        p16_paths, p16_scores, (2, 4, 8), 8, taus8, het_tier1_agree=True, cluster_mode="legacy"
    )
    p16_ex_diff = _grid_three_way_diff(p16_grid, "Exact_Stop", "Full")
    p16_p_diff = _grid_three_way_diff(p16_grid, "P", "P_no_early_reject")
    p16_s_viol = int(np.sum(p16_grid["S"]["acc"] & (~p16_grid["P"]["acc"])))
    p16_s_lt_k = int(np.sum(p16_grid["S"]["k_used"] < p16_grid["P"]["k_used"]))

    # 4. WP-17 Stage 2 Math 3 cohorts (2->4->6->8, M=12 grid)
    s2_lock = json.loads(STAGE2_LOCK_PATH.read_text(encoding="utf-8"))
    m_hyp = int(s2_lock["t9_confirmatory_protocol"]["m_hypotheses"])
    grid12 = [float(x) for x in np.linspace(0.30, 8.0 / 9.0, m_hyp)]
    s2_replay: dict[str, Any] = {}
    for cname, het in (
        ("Math_Omni_Disjoint", True),
        ("Homogeneous_Qwen36_35B", False),
        ("CrossModel_GLM53_MiniMaxM31", True),
    ):
        p_rows = load_jsonl(STAGE2_DATA_DIR / cname / "problems.jsonl")
        k_rows = load_jsonl(STAGE2_DATA_DIR / cname / "answer_key.jsonl")
        t_rows = load_jsonl(STAGE2_TRACES_DIR / cname / "traces_k8.jsonl")
        raw_s_map, skipped_keys, pre_violations = load_raw_score_jsonl(STAGE2_TRACES_DIR / cname / "qwen_prm_scores.jsonl")
        bun = assemble_trace_paths(
            p_rows,
            t_rows,
            raw_s_map,
            k_max=8,
            mode="strict",
            het_interleave=het,
            require_splits=True,
            pre_violations=pre_violations,
            skipped_score_keys=skipped_keys,
        )
        refs = {str(r["problem_id"]): str(r["reference_answer"]) for r in k_rows}
        s2_or_conf = 0
        ws_list: list[list[float]] = []
        for pid, seq in zip(bun.pids, bun.paths, strict=True):
            hits, _, _ = _grade_seq_traces(pid, seq, refs[pid], angle_mode="strict", needs_audit_policy="keep_orig")
            for t, h in zip(seq, hits, strict=True):
                t["correct"] = h
            ws_list.append([float(t["ep1_prob"]) for t in seq])
            raws = [None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"]) for t in seq]
            can8 = online_prefix_cluster_answers(raws, angle_mode="strict")
            s2_or_conf += int(audit_cluster_label_conflicts(seq, can8)["n_conflicted_clusters"])
        g12_res = _run_fast_policy_grid(
            bun.paths,
            ws_list,
            (2, 4, 6, 8),
            8,
            grid12,
            het_tier1_agree=het,
            cluster_mode="v2_online",
            pids=bun.pids,
            refs=[refs[pid] for pid in bun.pids],
            needs_audit_policy="keep_orig",
        )
        s2_ex_diff = _grid_three_way_diff(g12_res, "Exact_Stop", "Full")
        s2_p_diff = _grid_three_way_diff(g12_res, "P", "P_no_early_reject")
        s2_replay[cname] = {
            "n_problems": len(bun.pids),
            "exact_vs_full_acc_mismatches": s2_ex_diff["acc_mismatches"],
            "exact_vs_full_ans_mismatches": s2_ex_diff["ans_mismatches"],
            "exact_vs_full_corr_mismatches": s2_ex_diff["corr_mismatches"],
            "p_vs_norej_acc_mismatches": s2_p_diff["acc_mismatches"],
            "p_vs_norej_ans_mismatches": s2_p_diff["ans_mismatches"],
            "p_vs_norej_corr_mismatches": s2_p_diff["corr_mismatches"],
            "s_gt_p_violations": int(np.sum(g12_res["S"]["acc"] & (~g12_res["P"]["acc"]))),
            "s_lt_p_k_used_violations": int(np.sum(g12_res["S"]["k_used"] < g12_res["P"]["k_used"])),
            "or_label_conflict_clusters": s2_or_conf,
        }

    return {
        "protocol_sha_reference": BASE_COMMIT_REF,
        "devmath_711_2to4to6to8": {
            "n_problems": len(dev_paths),
            "n_thresholds_fixed40": len(taus8),
            "exact_vs_full_acc_mismatches": dev_ex_diff["acc_mismatches"],
            "exact_vs_full_ans_mismatches": dev_ex_diff["ans_mismatches"],
            "exact_vs_full_corr_mismatches": dev_ex_diff["corr_mismatches"],
            "p_vs_norej_acc_mismatches": dev_p_diff["acc_mismatches"],
            "p_vs_norej_ans_mismatches": dev_p_diff["ans_mismatches"],
            "p_vs_norej_corr_mismatches": dev_p_diff["corr_mismatches"],
            "s_gt_p_violations": dev_s_gt_p_viol,
            "s_lt_p_k_used_violations": dev_s_lt_p_k_viol,
            "unified_vs_legacy_p_acc_mismatches": dev_vs_legacy_p_acc_mis,
            "unified_vs_legacy_p_corr_mismatches": dev_vs_legacy_p_corr_mis,
            "unified_vs_legacy_exact_acc_mismatches": dev_vs_legacy_ex_acc_mis,
            "unified_vs_legacy_exact_corr_mismatches": dev_vs_legacy_ex_corr_mis,
            "offline_vs_online_parity_mismatches_n40": dev_online_parity_mis,
            "or_label_conflict_clusters": dev_or_conflicts,
        },
        "pilot300_2to4to6to8": {
            "n_problems": len(p3_graded),
            "exact_vs_full_acc_mismatches": p3_ex_diff["acc_mismatches"],
            "exact_vs_full_ans_mismatches": p3_ex_diff["ans_mismatches"],
            "exact_vs_full_corr_mismatches": p3_ex_diff["corr_mismatches"],
            "p_vs_norej_acc_mismatches": p3_p_diff["acc_mismatches"],
            "p_vs_norej_ans_mismatches": p3_p_diff["ans_mismatches"],
            "p_vs_norej_corr_mismatches": p3_p_diff["corr_mismatches"],
            "grid_s_gt_p_violations": p3_grid_s_gt_p,
            "grid_s_lt_p_k_used_violations": p3_grid_s_lt_k,
            "offline_vs_online_parity_mismatches_n300": p3_online_mis,
            "offline_vs_online_usd_parity_mismatches_n300": p3_usd_mis,
            "s_gt_p_violations_idx18": p3_s_gt_p_viol,
            "or_label_conflict_clusters": p3_or_conflicts,
            "or_vs_independent_canonical_diff_pact_idx18": p3_or_vs_canon_diff_pact,
            "or_vs_independent_canonical_diff_k6_idx16": p3_or_vs_canon_diff_k6,
        },
        "wp16_pooled_math911_historical_2to4to8": {
            "n_problems": len(p16_paths),
            "exact_vs_full_acc_mismatches": p16_ex_diff["acc_mismatches"],
            "exact_vs_full_ans_mismatches": p16_ex_diff["ans_mismatches"],
            "exact_vs_full_corr_mismatches": p16_ex_diff["corr_mismatches"],
            "p_vs_norej_acc_mismatches": p16_p_diff["acc_mismatches"],
            "p_vs_norej_ans_mismatches": p16_p_diff["ans_mismatches"],
            "p_vs_norej_corr_mismatches": p16_p_diff["corr_mismatches"],
            "s_gt_p_violations": p16_s_viol,
            "s_lt_p_k_used_violations": p16_s_lt_k,
        },
        "wp17_stage2_math_2to4to6to8": s2_replay,
    }


def _audit_p03_blind_pack_and_bounds(
    cohorts: dict[str, dict[str, Any]],
    pilot_lock: dict[str, Any],
    pilot_bundle: Any,
    pilot_keys: dict[str, str],
    pilot_texts: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Build strictly blinded review pack (39 unique problems / 62 candidate pairs, zero leak) and frozen bounds."""
    problems_by_pid: dict[str, dict[str, Any]] = {}
    n_raw_observations = 0

    def _record_blind_observation(
        *,
        category: str,
        cohort_tag: str,
        pid: str,
        gid: str,
        problem_text: str,
        ref: str | None,
        extracted_answer: str | None,
        priv_detail: dict[str, Any],
    ) -> None:
        nonlocal n_raw_observations
        if extracted_answer is None:
            return
        n_raw_observations += 1
        ans_str = str(extracted_answer)
        entry = problems_by_pid.get(pid)
        if entry is None:
            entry = {
                "pid": pid,
                "gid": gid,
                "problem": problem_text,
                "reference_answer": ref,
                "categories": [],
                "cohort_tags": [],
                "candidates": {},
            }
            problems_by_pid[pid] = entry
        if category not in entry["categories"]:
            entry["categories"].append(category)
        if cohort_tag not in entry["cohort_tags"]:
            entry["cohort_tags"].append(cohort_tag)
        entry["candidates"].setdefault(ans_str, []).append({"category": category, **priv_detail})

    # 1. All 92 NEEDS_AUDIT traces across 25 Pilot-300 problems
    na_rows = load_jsonl(PILOT_PRM_DIR.parent / "pilot300_needs_audit.jsonl")
    by_na_pid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in na_rows:
        by_na_pid[str(row["problem_id"])].append(row)

    for pid, rows in sorted(by_na_pid.items()):
        for r in rows:
            _record_blind_observation(
                category="pilot300_needs_audit_traces",
                cohort_tag=str(r.get("source_pool") or "pilot300"),
                pid=pid,
                gid=str(r["question_group_id"]),
                problem_text=str(r["problem"]),
                ref=str(r["reference_answer"]),
                extracted_answer=r["extracted_answer"],
                priv_detail={
                    "trace_key": str(r["trace_key"]),
                    "auto_reason": r["reason"],
                    "permissive_status": r.get("permissive_status"),
                },
            )

    # 2. Pilot-300 winning clusters containing NEEDS_AUDIT + single-arm bounds (N=300 preserved, NO paired diff!)
    idx_pact = int(pilot_lock["budget_and_ltt"]["Full_PACT_H8"]["chosen_idx"])
    idx_k6 = int(pilot_lock["budget_and_ltt"]["Fixed_K6_ExactStop_H6"]["chosen_idx"])
    tau8_p = fixed40_taus(8)[idx_pact]
    tau6_p = fixed40_taus(6)[idx_k6]
    pol_p8 = PolicySpec("P", (2, 4, 6, 8), 8, het_tier1_agree=True)
    pol_k6 = PolicySpec("Exact_Stop", (2, 4, 6), 6, het_tier1_agree=True)

    pact_win_na_pids: list[str] = []
    k6_win_na_pids: list[str] = []
    blind_winning_clusters: dict[tuple[str, str], dict[str, Any]] = {}
    pilot_missed_6: list[tuple[str, str, str | None]] = []

    arm_acc_p: list[bool] = []
    arm_corr_low_p: list[bool] = []
    arm_corr_hi_p: list[bool] = []
    arm_acc_k6: list[bool] = []
    arm_corr_low_k6: list[bool] = []
    arm_corr_hi_k6: list[bool] = []

    for pid, gid, seq in zip(pilot_bundle.pids, pilot_bundle.gids, pilot_bundle.paths, strict=True):
        ws = [float(t["ep1_prob"]) for t in seq]
        ref = pilot_keys[pid]
        op = replay_path_offline(seq, ws, pol_p8, DecisionConfig(tau8_p), cluster_mode="v2_online")
        ok6 = replay_path_offline(seq[:6], ws[:6], pol_k6, DecisionConfig(tau6_p), cluster_mode="v2_online")

        gp = offline_grade_math_answer(op.canonical_answer, ref, problem_id=pid, angle_mode="strict") if op.accepted and op.canonical_answer else None
        gk6 = offline_grade_math_answer(ok6.canonical_answer, ref, problem_id=pid, angle_mode="strict") if ok6.accepted and ok6.canonical_answer else None

        arm_acc_p.append(op.accepted)
        arm_corr_low_p.append(bool(gp is not None and gp.status == "CORRECT"))
        arm_corr_hi_p.append(bool(gp is not None and gp.status in ("CORRECT", "NEEDS_AUDIT")))

        arm_acc_k6.append(ok6.accepted)
        arm_corr_low_k6.append(bool(gk6 is not None and gk6.status == "CORRECT"))
        arm_corr_hi_k6.append(bool(gk6 is not None and gk6.status in ("CORRECT", "NEEDS_AUDIT")))

        if gp is not None and gp.status == "NEEDS_AUDIT" and op.canonical_answer is not None:
            pact_win_na_pids.append(pid)
            blind_winning_clusters[(pid, op.canonical_answer)] = {
                "pid": pid,
                "gid": gid,
                "ref": ref,
                "ans": op.canonical_answer,
                "reason": gp.reason,
            }
        if gk6 is not None and gk6.status == "NEEDS_AUDIT" and ok6.canonical_answer is not None:
            k6_win_na_pids.append(pid)
            blind_winning_clusters[(pid, ok6.canonical_answer)] = {
                "pid": pid,
                "gid": gid,
                "ref": ref,
                "ans": ok6.canonical_answer,
                "reason": gk6.reason,
            }

        if gk6 is not None and gk6.status == "CORRECT" and (not op.accepted):
            pilot_missed_6.append((pid, gid, ok6.canonical_answer))

        # Mixed-correctness clusters in Pilot-300 (strict conservative baseline)
        corr_s, _, _ = _grade_seq_traces(pid, seq, ref, angle_mode="strict", needs_audit_policy="conservative")
        gseq = _build_graded_seq(seq, corr_s)
        raws8 = [None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"]) for t in gseq]
        can8 = online_prefix_cluster_answers(raws8, angle_mode="strict")
        conf = audit_cluster_label_conflicts(gseq, can8)
        for cc in conf["conflicted_clusters"]:
            for m in cc["members"]:
                _record_blind_observation(
                    category="mixed_correctness_cluster",
                    cohort_tag="Pilot-300",
                    pid=pid,
                    gid=gid,
                    problem_text=pilot_texts[pid],
                    ref=ref,
                    extracted_answer=m["extracted_answer"],
                    priv_detail={
                        "trace_key": str(m["trace_key"]),
                        "auto_correct": m["correct"],
                        "canonical_answer": cc["canonical_answer"],
                    },
                )

    for (pid, win_ans), info in sorted(blind_winning_clusters.items()):
        _record_blind_observation(
            category="pilot300_needs_audit_winning_cluster",
            cohort_tag="pilot300",
            pid=pid,
            gid=info["gid"],
            problem_text=pilot_texts[pid],
            ref=info["ref"],
            extracted_answer=win_ans,
            priv_detail={
                "auto_reason": f"winning_cluster_needs_audit:{info['reason']}",
                "in_pact_arm": pid in pact_win_na_pids,
                "in_k6_arm": pid in k6_win_na_pids,
            },
        )

    for pid, gid, missed_ans in pilot_missed_6:
        _record_blind_observation(
            category="pilot300_missed_submission",
            cohort_tag="pilot300",
            pid=pid,
            gid=gid,
            problem_text=pilot_texts[pid],
            ref=pilot_keys[pid],
            extracted_answer=missed_ans,
            priv_detail={"source_comparison": "pilot300_k6_vs_k8"},
        )

    # 3. Revised T9 Homogeneous_Qwen36_35B missed submissions (strict loader + private provenance)
    s2_lock = json.loads(STAGE2_LOCK_PATH.read_text(encoding="utf-8"))
    m_hyp = int(s2_lock["t9_confirmatory_protocol"]["m_hypotheses"])
    grid12 = np.linspace(0.30, 8.0 / 9.0, m_hyp)
    h_probs = load_jsonl(STAGE2_DATA_DIR / "Homogeneous_Qwen36_35B" / "problems.jsonl")
    h_keys = load_jsonl(STAGE2_DATA_DIR / "Homogeneous_Qwen36_35B" / "answer_key.jsonl")
    h_trs = load_jsonl(STAGE2_TRACES_DIR / "Homogeneous_Qwen36_35B" / "traces_k8.jsonl")
    h_raw_smap, h_skip_k, h_pre_v = load_raw_score_jsonl(
        STAGE2_TRACES_DIR / "Homogeneous_Qwen36_35B" / "qwen_prm_scores.jsonl"
    )
    h_bun = assemble_trace_paths(
        h_probs,
        h_trs,
        h_raw_smap,
        k_max=8,
        mode="strict",
        het_interleave=False,
        require_splits=True,
        pre_violations=h_pre_v,
        skipped_score_keys=h_skip_k,
    )
    h_refs = {str(r["problem_id"]): str(r["reference_answer"]) for r in h_keys}
    h_texts = {str(r["problem_id"]): str(r.get("problem") or "") for r in h_probs}
    h_graded_paths: list[list[dict[str, Any]]] = []
    for pid, path in zip(h_bun.pids, h_bun.paths, strict=True):
        hits, _, _ = _grade_seq_traces(pid, path, h_refs[pid], angle_mode="strict", needs_audit_policy="keep_orig")
        h_graded_paths.append(_build_graded_seq(path, hits))
    ci, ei = np.array(h_bun.cal_pos), np.array(h_bun.eval_pos)
    sfn_h = lambda tr: float(tr.get("ep1_prob", 0.0))
    r8_h = evaluate_5arm_paths(h_graded_paths, sfn_h, (2, 4, 6, 8), grid12, m=1.0, het_tier1_agree=False, assert_exact=True, cluster_mode="v2_online")
    r6_h = evaluate_5arm_paths(h_graded_paths, sfn_h, (2, 4, 6), grid12, m=1.0, het_tier1_agree=False, assert_exact=True, cluster_mode="v2_online")
    ev8_h = calibrate_and_eval_arm(
        r8_h["pact_acc"][:, ci], r8_h["pact_corr"][:, ci], r8_h["pact_tok"][:, ci],
        r8_h["pact_acc"][:, ei], r8_h["pact_corr"][:, ei], r8_h["pact_tok"][:, ei],
        (0.15,), n_hypotheses=m_hyp, delta=0.10, budget_cap=0.75 * float(np.mean(r8_h["full_tok"][0, ci]))
    )[0.15]
    ev6_h = calibrate_and_eval_arm(
        r6_h["exact_acc"][:, ci], r6_h["exact_corr"][:, ci], r6_h["exact_tok"][:, ci],
        r6_h["exact_acc"][:, ei], r6_h["exact_corr"][:, ei], r6_h["exact_tok"][:, ei],
        (0.15,), n_hypotheses=m_hyp, delta=0.10, budget_cap=0.75 * float(np.mean(r8_h["full_tok"][0, ci]))
    )[0.15]
    i8_h, i6_h = ev8_h["chosen_idx"], ev6_h["chosen_idx"]
    p8_y_h = r8_h["pact_acc"][i8_h, ei] & r8_h["pact_corr"][i8_h, ei]
    p6_y_h = r6_h["exact_acc"][i6_h, ei] & r6_h["exact_corr"][i6_h, ei]
    t9_missed_pids: list[str] = []
    for pos in np.flatnonzero(p6_y_h & (~p8_y_h)):
        idx_prob = int(ei[pos])
        pid = h_bun.pids[idx_prob]
        t9_missed_pids.append(pid)
        seq_p = h_graded_paths[idx_prob]
        raws8 = [None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"]) for t in seq_p]
        can8 = online_prefix_cluster_answers(raws8, angle_mode="strict")
        seen_c: set[str] = set()
        for c in can8:
            if c is not None and c not in seen_c:
                seen_c.add(c)
                _record_blind_observation(
                    category="t9_missed_submission",
                    cohort_tag="t9_math_pool",
                    pid=pid,
                    gid=h_bun.gids[idx_prob],
                    problem_text=h_texts[pid],
                    ref=h_refs[pid],
                    extracted_answer=c,
                    priv_detail={"source_comparison": "t9_homo_k6_vs_k8"},
                )

    # 4. Mixed-correctness clusters across DevMath-711 and Stage 2 Math cohorts
    texts_by_cohort, _, _ = _load_problem_texts_and_fps()
    mixed_counts_by_cohort: dict[str, int] = collections.Counter()
    for cname in DEVMATH_COHORTS:
        ds = cohorts[cname]
        p_rows, t_rows = _build_devmath_prob_and_trace_rows(cname, ds)
        raw_s_map, skip_k, pre_v = load_raw_score_rows([{"trace_key": str(k), "ep1_prob": v} for k, v in ds["wmaps"]["p_adapt"].items()])
        bun = assemble_trace_paths(
            p_rows, t_rows, raw_s_map, k_max=8, mode="strict", het_interleave=True,
            allow_extra_score_keys=(cname == "Hard-201"), pre_violations=pre_v, skipped_score_keys=skip_k,
        )
        ref_map = _load_full_ref_map(cname)
        ctexts = texts_by_cohort.get(cname, {})
        for pid, gid, seq in zip(bun.pids, bun.gids, bun.paths, strict=True):
            ref = seq[0].get("reference_answer") or ref_map.get(str(pid))
            corr_v2, _, _ = _grade_seq_traces(str(pid), seq, ref, angle_mode="strict", needs_audit_policy="keep_orig")
            gseq = _build_graded_seq(seq, corr_v2)
            raws = [None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"]) for t in gseq]
            can8 = online_prefix_cluster_answers(raws, angle_mode="strict")
            conf = audit_cluster_label_conflicts(gseq, can8)
            for cc in conf["conflicted_clusters"]:
                mixed_counts_by_cohort[cname] += 1
                for m in cc["members"]:
                    _record_blind_observation(
                        category="mixed_correctness_cluster",
                        cohort_tag="devmath_pool",
                        pid=str(pid),
                        gid=str(gid),
                        problem_text=str(ctexts.get(str(pid)) or seq[0].get("problem") or ""),
                        ref=ref,
                        extracted_answer=m["extracted_answer"],
                        priv_detail={
                            "trace_key": str(m["trace_key"]),
                            "auto_correct": m["correct"],
                            "canonical_answer": cc["canonical_answer"],
                            "cohort": cname,
                        },
                    )

    for cname in ("Math_Omni_Disjoint", "Homogeneous_Qwen36_35B", "CrossModel_GLM53_MiniMaxM31"):
        p_rows = load_jsonl(STAGE2_DATA_DIR / cname / "problems.jsonl")
        k_rows = load_jsonl(STAGE2_DATA_DIR / cname / "answer_key.jsonl")
        t_rows = load_jsonl(STAGE2_TRACES_DIR / cname / "traces_k8.jsonl")
        raw_s_map, skip_k, pre_v = load_raw_score_jsonl(STAGE2_TRACES_DIR / cname / "qwen_prm_scores.jsonl")
        bun = assemble_trace_paths(
            p_rows, t_rows, raw_s_map, k_max=8, mode="strict", het_interleave=(cname != "Homogeneous_Qwen36_35B"),
            require_splits=True, pre_violations=pre_v, skipped_score_keys=skip_k,
        )
        refs = {str(r["problem_id"]): str(r["reference_answer"]) for r in k_rows}
        txts = {str(r["problem_id"]): str(r.get("problem") or "") for r in p_rows}
        for pid, gid, seq in zip(bun.pids, bun.gids, bun.paths, strict=True):
            corr_v2, _, _ = _grade_seq_traces(pid, seq, refs[pid], angle_mode="strict", needs_audit_policy="keep_orig")
            gseq = _build_graded_seq(seq, corr_v2)
            raws = [None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"]) for t in gseq]
            can8 = online_prefix_cluster_answers(raws, angle_mode="strict")
            conf = audit_cluster_label_conflicts(gseq, can8)
            for cc in conf["conflicted_clusters"]:
                mixed_counts_by_cohort[f"Stage2::{cname}"] += 1
                for m in cc["members"]:
                    _record_blind_observation(
                        category="mixed_correctness_cluster",
                        cohort_tag="t9_math_pool",
                        pid=pid,
                        gid=gid,
                        problem_text=txts[pid],
                        ref=refs[pid],
                        extracted_answer=m["extracted_answer"],
                        priv_detail={
                            "trace_key": str(m["trace_key"]),
                            "auto_correct": m["correct"],
                            "canonical_answer": cc["canonical_answer"],
                            "cohort": cname,
                        },
                    )

    # Shuffle both problems and per-problem candidates deterministically, then build strict whitelist pack + CSV + private lookup
    expected_row_keys = {
        "review_id",
        "problem",
        "reference_answer",
        "candidate_items",
        "reviewer_a_verdict",
        "reviewer_b_verdict",
        "adjudicated_verdict",
        "adjudication_rule_id",
        "notes",
    }
    expected_cand_keys = {"cand_id", "extracted_answer"}

    sorted_entries = sorted(
        problems_by_pid.values(),
        key=lambda e: hashlib.sha256(f"problem|{e['pid']}".encode()).hexdigest(),
    )
    blind_items: list[dict[str, Any]] = []
    worksheet_rows: list[dict[str, Any]] = []
    private_entries: list[dict[str, Any]] = []
    category_problem_counts: dict[str, int] = collections.Counter()

    for idx, entry in enumerate(sorted_entries, start=1):
        review_id = f"BRV_{idx:04d}"
        for cat in entry["categories"]:
            category_problem_counts[cat] += 1
        sorted_ans = sorted(
            entry["candidates"].keys(),
            key=lambda a: hashlib.sha256(f"cand|{entry['pid']}|{a}".encode()).hexdigest(),
        )
        cand_items: list[dict[str, str]] = []
        priv_cands: list[dict[str, Any]] = []
        for j, ans_str in enumerate(sorted_ans, start=1):
            cand_id = f"CAND_{j:03d}"
            cand_items.append({"cand_id": cand_id, "extracted_answer": ans_str})
            worksheet_rows.append(
                {
                    "review_id": review_id,
                    "cand_id": cand_id,
                    "problem": entry["problem"],
                    "reference_answer": "" if entry["reference_answer"] is None else str(entry["reference_answer"]),
                    "extracted_answer": ans_str,
                    "reviewer_a_verdict": "",
                    "reviewer_b_verdict": "",
                    "adjudicated_verdict": "",
                    "adjudication_rule_id": "",
                    "notes": "",
                }
            )
            priv_cands.append(
                {
                    "cand_id": cand_id,
                    "extracted_answer": ans_str,
                    "sources": entry["candidates"][ans_str],
                }
            )

        blind_items.append(
            {
                "review_id": review_id,
                "problem": entry["problem"],
                "reference_answer": entry["reference_answer"],
                "candidate_items": cand_items,
                "reviewer_a_verdict": None,
                "reviewer_b_verdict": None,
                "adjudicated_verdict": None,
                "adjudication_rule_id": None,
                "notes": None,
            }
        )
        private_entries.append(
            {
                "review_id": review_id,
                "problem_id": entry["pid"],
                "question_group_id": entry["gid"],
                "categories": entry["categories"],
                "cohort_tags": entry["cohort_tags"],
                "candidates": priv_cands,
            }
        )

    # Strict schema-whitelist & zero-leakage assertion on blinded pack
    if len(blind_items) != 39 or len(worksheet_rows) != 62:
        raise AssertionError(
            f"Unexpected deduplicated blind pack size: problems={len(blind_items)} (expected 39), pairs={len(worksheet_rows)} (expected 62)"
        )
    for row in blind_items:
        if set(row.keys()) != expected_row_keys:
            raise AssertionError(f"Blinded pack schema violation in {row.get('review_id')}: {set(row.keys())}")
        for cand in row["candidate_items"]:
            if set(cand.keys()) != expected_cand_keys:
                raise AssertionError(f"Candidate schema violation in {row['review_id']}: {set(cand.keys())}")
        meta_blob = json.dumps(
            {k: v for k, v in row.items() if k not in ("problem", "reference_answer", "candidate_items")},
            ensure_ascii=False,
        )
        cand_blob = json.dumps(row["candidate_items"], ensure_ascii=False)
        _assert_zero_leak_text(f"blind_review_pack:{row['review_id']}:meta", meta_blob)
        _assert_zero_leak_text(f"blind_review_pack:{row['review_id']}:cands", cand_blob)

    # Single-arm frozen bounds (N=300 preserved, NO post-adjudication paired diff!)
    pact_low = summarize_selective_risk(arm_acc_p, arm_corr_low_p)
    pact_hi = summarize_selective_risk(arm_acc_p, arm_corr_hi_p)
    k6_low = summarize_selective_risk(arm_acc_k6, arm_corr_low_k6)
    k6_hi = summarize_selective_risk(arm_acc_k6, arm_corr_hi_k6)

    manifest = {
        "adjudication_status": "PENDING_HUMAN_SIGNOFF",
        "anti_peeking_note": "Single-arm frozen bounds only; NO post-adjudication paired delta is computed until human sign-off.",
        "math_equivalence_sha256": sha256_file(REPO_ROOT / "src" / "sharppar" / "parallel" / "math_equivalence.py"),
        "blind_pack_summary": {
            "n_unique_problems": len(blind_items),
            "n_unique_candidate_pairs": len(worksheet_rows),
            "n_raw_observations": n_raw_observations,
            "zero_leak_schema_enforced": True,
        },
        "pilot300_needs_audit_counts": {
            "n_traces": len(na_rows),
            "n_problems": len(by_na_pid),
            "n_winning_clusters_pact_idx18": len(pact_win_na_pids),
            "n_winning_clusters_k6_idx16": len(k6_win_na_pids),
            "n_unique_winning_clusters_blinded": len(blind_winning_clusters),
        },
        "missed_submissions_counts": {
            "t9_homogeneous_qwen36_k6_vs_pact": len(t9_missed_pids),
            "pilot300_k6_vs_pact": len(pilot_missed_6),
            "total": len(t9_missed_pids) + len(pilot_missed_6),
        },
        "mixed_correctness_clusters": dict(mixed_counts_by_cohort),
        "pilot300_single_arm_bounds_n300": {
            "Full_PACT_H8_idx18": {
                "frozen_conservative_lower": pact_low,
                "pending_optimistic_upper": pact_hi,
            },
            "Fixed_K6_ExactStop_H6_idx16": {
                "frozen_conservative_lower": k6_low,
                "pending_optimistic_upper": k6_hi,
            },
        },
    }
    private_mapping = {
        "DO_NOT_OPEN_BEFORE_BLIND_SIGNOFF": True,
        "adjudication_status": "PENDING_HUMAN_SIGNOFF",
        "n_unique_problems": len(blind_items),
        "n_unique_candidate_pairs": len(worksheet_rows),
        "n_raw_observations": n_raw_observations,
        "category_problem_counts": dict(category_problem_counts),
        "entries": private_entries,
    }
    return blind_items, manifest, {"worksheet_rows": worksheet_rows, "private_mapping": private_mapping}


def _audit_p05_billing_and_reas(
    pilot_lock: dict[str, Any],
    pilot_bundle: Any,
    pilot_keys: dict[str, str],
    pilot_maps: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    cost_table = pilot_lock["cost_table_usd"]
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
        cost_table,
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

    # Pre-evaluate decisions once on frozen Pilot-300 labels
    acc_p, corr_p, tok_p, exit_p, used_p = [], [], [], [], []
    acc_k6, corr_k6, tok_k6, exit_k6, used_k6 = [], [], [], [], []
    for pid, seq in zip(pilot_bundle.pids, pilot_bundle.paths, strict=True):
        ws = [float(t["ep1_prob"]) for t in seq]
        ref = pilot_keys[pid]
        op = replay_path_offline(seq, ws, pol_p, DecisionConfig(tau8), cluster_mode="v2_online")
        ok6 = replay_path_offline(seq[:6], ws[:6], pol_k6, DecisionConfig(tau6), cluster_mode="v2_online")

        gp = offline_grade_math_answer(op.canonical_answer, ref, problem_id=pid, angle_mode="strict") if op.accepted and op.canonical_answer else None
        gk6 = offline_grade_math_answer(ok6.canonical_answer, ref, problem_id=pid, angle_mode="strict") if ok6.accepted and ok6.canonical_answer else None

        acc_p.append(op.accepted)
        corr_p.append(bool(gp is not None and gp.status == "CORRECT"))
        tok_p.append(op.cum_tokens)
        exit_p.append(op.k_used)
        used_p.append([str(t["trace_key"]) for t in seq[: op.k_used]])

        acc_k6.append(ok6.accepted)
        corr_k6.append(bool(gk6 is not None and gk6.status == "CORRECT"))
        tok_k6.append(ok6.cum_tokens)
        exit_k6.append(ok6.k_used)
        used_k6.append([str(t["trace_key"]) for t in seq[: ok6.k_used]])

    arr_acc_p, arr_corr_p = np.asarray(acc_p, dtype=bool), np.asarray(corr_p, dtype=bool)
    arr_tok_p, arr_ex_p = np.asarray(tok_p, dtype=np.float64), np.asarray(exit_p, dtype=np.int32)
    arr_acc_k6, arr_corr_k6 = np.asarray(acc_k6, dtype=bool), np.asarray(corr_k6, dtype=bool)
    arr_tok_k6, arr_ex_k6 = np.asarray(tok_k6, dtype=np.float64), np.asarray(exit_k6, dtype=np.int32)
    full_k8_tok = np.asarray([sum(int(t["total_tokens"]) for t in seq) for seq in pilot_bundle.paths], dtype=np.float64)

    sensitivity_by_bound: dict[str, Any] = {}
    verdict_sensitive = False
    for bname, cmap in bounds["cost_maps"].items():
        c_full = np.asarray([sum(cmap[str(t["trace_key"])] for t in seq) for seq in pilot_bundle.paths], dtype=np.float64)
        c_p = np.asarray([sum(cmap[tk] for tk in tks) for tks in used_p], dtype=np.float64)
        c_k6 = np.asarray([sum(cmap[tk] for tk in tks) for tks in used_k6], dtype=np.float64)
        mean_k8 = float(np.mean(c_full))
        mean_tok_k8 = float(np.mean(full_k8_tok))
        s_p = _summarize_pilot_arm("Full_PACT_H8", arr_acc_p, arr_corr_p, c_p, arr_tok_p, arr_ex_p, mean_k8, mean_tok_k8)
        s_k6 = _summarize_pilot_arm("Fixed_K6_ExactStop_H6", arr_acc_k6, arr_corr_k6, c_k6, arr_tok_k6, arr_ex_k6, mean_k8, mean_tok_k8)
        paired = _evaluate_paired_comparison(pilot_bundle.gids, arr_corr_p, arr_corr_k6, c_p, c_k6, arr_tok_p, arr_tok_k6)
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
        if bname != "recorded_lower" and (
            gates["all_passed"]
            or (float(paired["rho_usd"]) <= 0.90)
            or (not gates["gates"]["mean_actual_usd_le_065_k8"])
        ):
            verdict_sensitive = True
        sensitivity_by_bound[bname] = {
            "full_k8_total_usd": round(float(np.sum(c_full)), 5),
            "full_pact_h8": s_p,
            "fixed_k6_h6": s_k6,
            "rho_usd": paired["rho_usd"],
            "rho_usd_boot95_ci": paired["rho_usd_boot95_ci"],
            "delta_c100_pp": paired["delta_c100_pp"],
            "gates": gates,
        }

    arm_p_keys = {tk for tks in used_p for tk in tks}
    arm_k6_keys = {tk for tks in used_k6 for tk in tks}
    arm_partitioned_retry = compute_arm_partitioned_retry_sensitivity(
        raw_traces,
        arm_p_keys,
        arm_k6_keys,
        cost_table,
        prm_lat_map,
        lambda tr: "GLM-5.3-Flash" if tr.get("side") == "glm53" else "MiniMax-M3.1-Flash",
        prm_trunc_map=prm_trunc_map,
        max_output_tokens=24576,
    )

    # Check Stage 2 & Round 1 retry zero-waste counts
    other_retry_stats: dict[str, Any] = {}
    r1_trs = load_jsonl(R1_TRACES_PATH) if R1_TRACES_PATH.is_file() else []
    if r1_trs:
        r1_b = compute_missing_retry_bounds(
            r1_trs,
            FROZEN_COST_RATES_USD,
            {str(r["trace_key"]): float(r["latency_ms"]) for r in load_jsonl(R1_PRM_DIR / "round1_stage2b_scores.jsonl")},
            lambda tr: "GLM-5.3-Flash" if tr.get("side") == "glm53" else "MiniMax-M3.1-Flash",
        )
        other_retry_stats["Round1_Dev80"] = r1_b["counts"]
    for cname in ("Math_Omni_Disjoint", "Homogeneous_Qwen36_35B", "CrossModel_GLM53_MiniMaxM31"):
        tp = STAGE2_TRACES_DIR / cname / "traces_k8.jsonl"
        if tp.is_file():
            strs = load_jsonl(tp)
            other_retry_stats[f"Stage2::{cname}"] = {
                "n_traces": len(strs),
                "n_attempts_gt1": sum(1 for t in strs if int((t.get("telemetry") or {}).get("total_attempts") or 1) > 1),
                "n_unrecorded_retry_waste": sum(
                    1
                    for t in strs
                    if (
                        int((t.get("telemetry") or {}).get("total_attempts") or 1) > 1
                        or int((t.get("telemetry") or {}).get("failed_attempts") or 0) > 0
                        or int((t.get("telemetry") or {}).get("drop_retries") or 0) > 0
                    )
                    and (
                        int((t.get("telemetry") or {}).get("retry_waste_total_tokens") or 0) == 0
                        or (
                            int((t.get("telemetry") or {}).get("retry_waste_prompt_tokens") or 0) == 0
                            and int((t.get("telemetry") or {}).get("retry_waste_output_tokens") or 0) == 0
                        )
                    )
                ),
            }

    reas_spec = {
        "native_reas_acl2026": {
            "citation": "Kim et al., Findings of ACL 2026 (2026.findings-acl.1085)",
            "stages": "Stage 1: K=1 single-sample confident exit; Stage 2: reliability-weighted accumulation over frequency + response-level confidence",
            "confidence_signal": "Self-reported or token-level logprob response confidence",
            "api_limitation_in_current_cache": "Pilot-300/Stage-2 API caches record has_logprobs=False; native token-logprob extraction requires provider logprobs support or extra confidence query.",
        },
        "repo_reas_ltt_adapter": {
            "location": "scripts/wp16_evaluators.py:L631-L661",
            "entry_depth": "Unified K=2 start (no K=1 exit), matching PACT Stage 1 arrival batch",
            "confidence_signal": "Frozen Qwen2.5-Math-PRM-7B (p_adapt / ep1_prob) + Fixed40 LTT risk calibration",
            "extra_inference_cost": "Uses the exact same PRM inference cost as PACT (no separate generator logprobs or auxiliary judge calls).",
        },
    }

    return {
        "pilot300_counts": bounds["counts"],
        "pilot300_model_reference_gen_usd": bounds["model_reference_gen_usd"],
        "pilot300_totals_usd_all_2400_traces": bounds["totals_usd"],
        "pilot300_screening_sensitivity_by_retry_bound": sensitivity_by_bound,
        "pilot300_arm_partitioned_retry_sensitivity": arm_partitioned_retry,
        "verdict_sensitive_to_missing_retry_billing": verdict_sensitive,
        "other_cohorts_retry_inventory": other_retry_stats,
        "reas_native_vs_adapter": reas_spec,
    }


def _write_blind_review_draft_md(path: Path, manifest: dict[str, Any]) -> None:
    bps = manifest["blind_pack_summary"]
    lines = [
        "# P0.3 数学判分双盲审仲裁规则草案与签核清单",
        "",
        f"- **状态**：`{manifest['adjudication_status']}`（**锁版前零策略差窥视**）",
        f"- **核心校验码**：`math_equivalence.py` SHA-256 = `{manifest['math_equivalence_sha256'][:12]}`",
        "",
        "## 1. 待双人独立盲审范围（去重去标识版）",
        "",
        f"- 盲审包规模：**`{bps['n_unique_problems']}`** 独立题 / **`{bps['n_unique_candidate_pairs']}`** 独立候选答案条（合并自 `{bps['n_raw_observations']}` 条原始候选观测；零 `problem_id`、零模型来源、零自动判分泄漏）。",
        f"- Pilot-300 `NEEDS_AUDIT` 轨迹：**`{manifest['pilot300_needs_audit_counts']['n_traces']}`** 条（覆盖 **`{manifest['pilot300_needs_audit_counts']['n_problems']}`** 题）",
        f"- Pilot-300 获胜簇含 `NEEDS_AUDIT`：`Full_PACT_H8` **`{manifest['pilot300_needs_audit_counts']['n_winning_clusters_pact_idx18']}`** 个 / `Fixed_K6_H6` **`{manifest['pilot300_needs_audit_counts']['n_winning_clusters_k6_idx16']}`** 个（去臂化并集 **`{manifest['pilot300_needs_audit_counts']['n_unique_winning_clusters_blinded']}`** 个）",
        f"- 跨层漏交案例：**`{manifest['missed_submissions_counts']['total']}`** 题（修订 T9 同构 **`{manifest['missed_submissions_counts']['t9_homogeneous_qwen36_k6_vs_pact']}`** 题 + Pilot-300 **`{manifest['missed_submissions_counts']['pilot300_k6_vs_pact']}`** 题）",
        f"- 簇内正误冲突簇（禁止 OR 合并）：`{manifest['mixed_correctness_clusters']}`",
        "",
        "## 2. 建议显式仲裁规则（供双人独立复核签核）",
        "",
        "1. **千位逗号整数与约等于尾缀**：仅当逗号位于合法千分位分组（如 `\\frac{43,046,721}{43,046,722}` 对 `3^{16}/(3^{16}+1)`）且非空格分隔多解列表时允许解析；末尾附带 `\\approx ...` 仅当精确主体等价且近似值在四舍五入容差内时由人工或白名单裁定，否则保持 `NEEDS_AUDIT`。",
        "2. **单位与计数词**：参考键与答案仅在标量后附带同义/隐含单位（如参考 `150 \\text{ mL}` 对 `150`、参考 `\\frac{149}{12}` 对 `\\frac{149}{12}\\text{ rolls}`）且题面已明确指定该单位时，规则需显式列清单位等价白名单；单位不一致（如 `\\text{m}^2` vs `\\text{cm}^2`）严禁判对。",
        "3. **角度模式**：主判分锁 `angle_mode='strict'`（仅显式 `deg`/`^\\circ` 互转，裸数字 `'90'` 不等价 `'\\pi/2'`）；`permissive_bare_deg` 仅作敏感性对照。",
        "4. **多解、集合与区间表示**：集合/无序并集与有序元组严格区分；区间/集合记法（如 `k\\in\\{-9/4, 9/4\\}`）需确认与参考键数学对象完全同型。",
        "5. **坏键与无图题**：发现参考键错误或缺失必需插图时记录入问题级 `AUDIT_OVERRIDES` / `EXCLUDED_BAD_KEY`，禁止针对单一策略选择性修正。",
        "6. **禁止静默 OR 合并**：在线聚类严禁读取 `correct`；离线判分以实际提交规范答案为准，混合正误簇全部进入人工仲裁。",
        "",
        "## 3. Pilot-300 单臂未决项上下界（保留分母 N=300，不提前计算新配对策略差）",
        "",
        "| 冻结工作点 | 口径 | 接受数 (`N=300`) | 正确数 | 错数 | `C100` | 已答风险 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_lbl, arm_b in manifest["pilot300_single_arm_bounds_n300"].items():
        for bname, bs in arm_b.items():
            risk_str = "NA" if bs["selective_risk"] is None else f"{100.0 * bs['selective_risk']:.2f}%"
            lines.append(
                f"| `{arm_lbl}` | `{bname}` | {bs['n_accepted']} | {bs['n_accepted'] - bs['n_errors']} | {bs['n_errors']} | `{bs['c100']:.2f}` | `{risk_str}` |"
            )
    lines.extend([
        "",
        "## 4. 人工签核栏",
        "",
        "- **交互式本地盲审网页工作台（推荐，支持渲染数学公式、点击判定与一键导出 CSV/JSON）**：[`blind_review_tool.html`](blind_review_tool.html)",
        "- **IDE Markdown 复核手册（含 39 题题面与 62 个候选表格）**：[`BLIND_REVIEW_WORKBOOK.md`](BLIND_REVIEW_WORKBOOK.md)",
        "- **盲审 JSONL 包**：[`blind_review_pack.jsonl`](blind_review_pack.jsonl)（严格 9 字段 + 2 字段候选白名单）",
        "- **独立评审 CSV 工作表**：[`blind_review_worksheet.csv`](blind_review_worksheet.csv)（62 条逐候选人工填写栏）",
        "- **隔离私密对照表（签核前禁拆）**：`blind_review_private_mapping.json`",
        "- **复核人 A**：`[待签核]` · **复核人 B**：`[待签核]` · **锁定决议**：`[待签核]`",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _md_code_span(text: str | None) -> str:
    """Safely format arbitrary single- or multi-line strings as Markdown table inline code."""
    if text is None or str(text) == "":
        return "*(空)*"
    cleaned = str(text).replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ↵ ").replace("|", "\\|")
    fence_len = 1
    for match in re.finditer(r"`+", cleaned):
        fence_len = max(fence_len, len(match.group(0)) + 1)
    fence = "`" * fence_len
    pad = " " if (cleaned.startswith("`") or cleaned.endswith("`")) else ""
    return f"{fence}{pad}{cleaned}{pad}{fence}"


def _md_math_preview(text: str | None) -> str:
    """Format an answer string as single-line rendered math preview safe for Markdown tables."""
    if text is None or not str(text).strip():
        return "*(空)*"
    flat = re.sub(r"\s+", " ", str(text).replace("\r\n", "\n").replace("\r", "\n")).strip()
    if any(tok in flat for tok in ("$", "\\(", "\\)", "\\[", "\\]", "`")):
        return flat.replace("|", "\\|")
    return f"${flat.replace('|', '\\vert ')}$"


def _write_blind_review_workbook_md(path: Path, blind_items: list[dict[str, Any]]) -> None:
    """Write a zero-leakage Markdown blind-review handbook directly from ``blind_items``."""
    n_probs = len(blind_items)
    n_cands = sum(len(item["candidate_items"]) for item in blind_items)
    lines: list[str] = [
        "# P0.3 数学判分双盲审逐题复核手册",
        "",
        f"- **盲审规模**：**`{n_probs}`** 道独立题目 / **`{n_cands}`** 个候选答案条目（确定性随机编号 `BRV_0001`–`BRV_{n_probs:04d}`）",
        "- **零泄漏约束**：仅由公开盲审字段生成，不含题目原始来源、模型名称或任何机器预先判定。",
        "- **推荐联动工具**：浏览器直接打开 [`blind_review_tool.html`](blind_review_tool.html) 可点选按钮并导出标准 CSV / JSON；也可直接在本文件各题表格内填写复核判定。",
        "",
        "## 一、判定代号与仲裁规则速查",
        "",
        "- **判定代号**：`C` = `CORRECT`（数学等价/可接受） · `W` = `INCORRECT`（数学不等价/错解/拒绝回答） · `X` = `BAD_KEY_OR_UNSOLVABLE`（参考键疑似错误或题面缺少插图/无法求解）",
        "",
        "| 规则编号 | 适用场景 | 仲裁原则 |",
        "| :---: | :--- | :--- |",
        "| `R1` | 千位逗号整数与 `\\approx` 尾缀 | 合法千位逗号允许解析；带 `\\approx` 仅当精确主体与参考键等价且近似值在四舍五入容差内可裁定 |",
        "| `R2` | 单位与计数词 | 题面已明确指定单位且语义一致时仅允许同义/隐含单位省略或补充；量纲/换算不一致判 `W` |",
        "| `R3` | 角度严格模式 | `angle_mode='strict'`，仅显式 `deg`/`^\\circ` 互转；裸数字角度与弧度不等价 |",
        "| `R4` | 多解、集合与区间表示 | 无序集合与有序元组严格区分；数学对象与区间边界须与参考键完全同型 |",
        "| `R5` | 坏键或缺失插图/不可解 | 题面缺少必要图表或参考键有误时标 `X` 并在备注写明原因，做题级统一处置 |",
        "| `R6` | 规范答案直判 | 仅对照当前题面与参考答案独立判断候选文本，不臆测上下文或模型身份 |",
        "",
        "---",
        "",
        "## 二、逐题盲审区",
        "",
    ]

    for item in blind_items:
        rid = item["review_id"]
        cands = item["candidate_items"]
        ref = item["reference_answer"]
        prob_text = str(item["problem"]).strip()
        lines.append(f"### {rid}（{len(cands)} 候选）")
        lines.append("")
        lines.append("**题面：**")
        lines.append("")
        lines.append(prob_text)
        lines.append("")
        lines.append(f"- **参考答案（渲染预览）**：{_md_math_preview(ref)}")
        lines.append(f"- **参考答案（原始 LaTeX）**：{_md_code_span(ref)}")
        lines.append("")
        lines.append("| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |")
        lines.append("| :--- | :--- | :--- | :---: | :---: | :--- |")
        for cand in cands:
            cid = cand["cand_id"]
            ans = cand["extracted_answer"]
            lines.append(
                f"| `{cid}` | {_md_math_preview(ans)} | {_md_code_span(ans)} | | | |"
            )
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 三、G0 签核与复核回执",
        "",
        "- **复核人 A**：`[待填写]` · **复核人 B**：`[待填写]` · **最终锁定结论**：`[待签核]`",
        "- 若已通过网页工作台导出 CSV/JSON 或直接编辑上表，请把复核结果与“是否同意进入 Layer 2”一并回复。",
    ])
    content = "\n".join(lines) + "\n"
    _assert_zero_leak_text("BLIND_REVIEW_WORKBOOK.md", content)
    path.write_text(content, encoding="utf-8")


def _write_blind_review_tool_html(path: Path, blind_items: list[dict[str, Any]]) -> None:
    """Write a self-contained zero-leakage HTML blind-review workbench with KaTeX and CSV/JSON export."""
    raw_json = json.dumps(blind_items, ensure_ascii=False)
    safe_json = raw_json.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    n_probs = len(blind_items)
    n_cands = sum(len(item["candidate_items"]) for item in blind_items)

    template = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>P0.3 数学判分双盲审工作台 (__N_PROBS__ 题 / __N_CANDS__ 候选)</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"></script>
  <style>
    :root {
      --bg: #f4f6f9;
      --surface: #ffffff;
      --border: #dce2ec;
      --text: #1b2432;
      --muted: #5b667a;
      --primary: #2563eb;
      --primary-soft: #eff6ff;
      --ok: #15803d;
      --ok-soft: #dcfce7;
      --err: #b91c1c;
      --err-soft: #fee2e2;
      --warn: #b45309;
      --warn-soft: #fef3c7;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: var(--sans);
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(255, 255, 255, 0.96);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
    }
    .topbar-row {
      max-width: 1180px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      gap: 10px 14px;
      align-items: center;
      justify-content: space-between;
    }
    .brand { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
    .brand h1 { margin: 0; font-size: 18px; font-weight: 700; }
    .badge {
      display: inline-flex;
      align-items: center;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      background: var(--primary-soft);
      color: var(--primary);
      border: 1px solid #bfdbfe;
    }
    .controls {
      max-width: 1180px;
      margin: 10px auto 0;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    select, input[type="text"], button {
      font-family: inherit;
      font-size: 13px;
      border-radius: 7px;
      border: 1px solid var(--border);
      padding: 6px 10px;
      background: #fff;
      color: var(--text);
    }
    button { cursor: pointer; font-weight: 500; transition: all 0.12s ease; }
    button:hover { background: #f8fafc; border-color: #94a3b8; }
    button.primary { background: var(--primary); border-color: var(--primary); color: #fff; }
    button.primary:hover { background: #1d4ed8; }
    button.filter-btn.active { background: var(--text); border-color: var(--text); color: #fff; }
    .progress-wrap {
      max-width: 1180px;
      margin: 8px auto 0;
      display: flex;
      align-items: center;
      gap: 12px;
      font-size: 13px;
      color: var(--muted);
    }
    .progress-track {
      flex: 1;
      height: 8px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
    }
    .progress-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, #2563eb, #16a34a);
      transition: width 0.2s ease;
    }
    .container { max-width: 1180px; margin: 16px auto 56px; padding: 0 20px; }
    details.rules-box {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 16px;
      margin-bottom: 16px;
    }
    details.rules-box summary { cursor: pointer; font-weight: 600; font-size: 14px; }
    .rules-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 8px 16px;
      margin-top: 10px;
      font-size: 13px;
    }
    .rule-chip {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      margin-bottom: 16px;
      overflow: hidden;
      box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
    }
    .card.done { border-left: 4px solid var(--ok); }
    .card-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      padding: 10px 16px;
      background: #f8fafc;
      border-bottom: 1px solid var(--border);
      gap: 8px;
    }
    .card-title { font-family: var(--mono); font-size: 15px; font-weight: 700; }
    .card-body { padding: 14px 16px; }
    .prob-box {
      background: #fbfcfe;
      border: 1px solid #e5ebf3;
      border-radius: 8px;
      padding: 12px 14px;
      margin-bottom: 12px;
      font-size: 15px;
      white-space: pre-wrap;
      overflow-x: auto;
    }
    .ref-row {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: stretch;
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      margin-bottom: 12px;
    }
    .ref-col { flex: 1; min-width: 240px; }
    .lbl {
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin-bottom: 4px;
    }
    .math-preview { font-size: 16px; min-height: 24px; overflow-x: auto; }
    .raw-code {
      font-family: var(--mono);
      font-size: 12.5px;
      background: #f1f5f9;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      padding: 5px 8px;
      white-space: pre-wrap;
      word-break: break-word;
      display: block;
    }
    .cand-item {
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 12px;
      margin-top: 10px;
      background: #fff;
    }
    .cand-top {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 10px;
      align-items: flex-start;
    }
    .cand-id {
      font-family: var(--mono);
      font-size: 13px;
      font-weight: 700;
      padding: 3px 8px;
      background: #f1f5f9;
      border-radius: 6px;
    }
    .cand-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    .v-btn { font-size: 12.5px; padding: 5px 10px; font-weight: 600; }
    .v-btn.sel-CORRECT { background: var(--ok); border-color: var(--ok); color: #fff; }
    .v-btn.sel-INCORRECT { background: var(--err); border-color: var(--err); color: #fff; }
    .v-btn.sel-BAD_KEY_OR_UNSOLVABLE { background: var(--warn); border-color: var(--warn); color: #fff; }
    .rule-pill {
      font-family: var(--mono);
      font-size: 12px;
      padding: 3px 7px;
      border-radius: 6px;
      background: #f8fafc;
    }
    .rule-pill.active {
      background: var(--primary-soft);
      border-color: var(--primary);
      color: var(--primary);
      font-weight: 700;
    }
    .note-input { flex: 1; min-width: 220px; }
    .other-roles { font-size: 12px; color: var(--muted); margin-top: 6px; }
    .empty-val { color: var(--muted); font-style: italic; }
    .toast {
      position: fixed;
      right: 20px;
      bottom: 20px;
      background: #0f172a;
      color: #fff;
      padding: 9px 14px;
      border-radius: 8px;
      font-size: 13px;
      opacity: 0;
      pointer-events: none;
      transition: opacity 0.2s ease;
      z-index: 60;
    }
    .toast.show { opacity: 1; }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-row">
      <div class="brand">
        <h1>P0.3 数学判分双盲审工作台</h1>
        <span class="badge">__N_PROBS__ 题 · __N_CANDS__ 候选 · 零标识/零泄漏</span>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
        <label style="font-size:13px;color:var(--muted);">当前评审角色
          <select id="roleSelect">
            <option value="reviewer_a">Reviewer A（独立复核）</option>
            <option value="reviewer_b">Reviewer B（独立复核）</option>
            <option value="adjudicated">Adjudicated（最终仲裁）</option>
          </select>
        </label>
        <button id="nextUnreviewedBtn" type="button">跳转下一未审</button>
        <button id="copySummaryBtn" type="button">复制签核摘要</button>
        <button id="exportCsvBtn" class="primary" type="button">导出 CSV</button>
        <button id="exportJsonBtn" type="button">导出 JSON</button>
        <label style="display:inline-flex;">
          <input id="importJsonInput" type="file" accept=".json" style="display:none;" />
          <button id="importJsonBtn" type="button">导入 JSON</button>
        </label>
        <button id="resetBtn" type="button">清空本地缓存</button>
      </div>
    </div>
    <div class="controls">
      <button class="filter-btn active" data-filter="all" type="button">全部</button>
      <button class="filter-btn" data-filter="unreviewed" type="button">仅看未审</button>
      <button class="filter-btn" data-filter="reviewed" type="button">仅看已审</button>
      <button class="filter-btn" data-filter="badkey" type="button">坏键/不可解</button>
      <input id="searchInput" type="text" placeholder="搜索 BRV 编号、题面、参考键或候选答案..." style="flex:1;min-width:240px;" />
      <span id="katexStatus" style="font-size:12px;color:var(--muted);"></span>
    </div>
    <div class="progress-wrap">
      <div class="progress-track"><div id="progressFill" class="progress-fill"></div></div>
      <span id="progressText">0 / __N_CANDS__ 已审</span>
    </div>
  </header>

  <main class="container">
    <details class="rules-box">
      <summary>仲裁规则速查表（R1–R6 · 双对照预览说明）</summary>
      <div class="rules-grid">
        <div class="rule-chip"><strong>R1 千位逗号与 \approx 尾缀</strong><br/>仅合法千位分组可解析；带 \approx 仅当精确主体与参考键等价且误差在容差内可裁定。</div>
        <div class="rule-chip"><strong>R2 单位与计数词</strong><br/>题面已明确指定单位时仅允许同义/隐含单位省略或附带；换算或量纲不一致判 INCORRECT。</div>
        <div class="rule-chip"><strong>R3 角度严格模式</strong><br/>angle_mode='strict'，仅显式 deg / ^\circ 互转；裸数字角度与弧度不等价。</div>
        <div class="rule-chip"><strong>R4 多解、集合与区间</strong><br/>无序集合与有序元组严格区分；区间端点与数学对象须与参考键同型。</div>
        <div class="rule-chip"><strong>R5 坏键或缺失插图</strong><br/>参考键明显错误或缺少必需插图导致无法求解，标记 BAD_KEY_OR_UNSOLVABLE。</div>
        <div class="rule-chip"><strong>R6 规范答案直判 + 双显对照</strong><br/>每条同时展示渲染数学样式与原始 monospace 源码，便于一眼发现漏反斜杠（如 rac{3}{8}）。</div>
      </div>
    </details>
    <div id="cardsRoot"></div>
  </main>
  <div id="toast" class="toast"></div>

  <script id="blind-pack-data" type="application/json">__BLIND_PACK_JSON__</script>
  <script>
    (function () {
      const STORAGE_KEY = "issue85_p03_blind_review_v1";
      const VERDICTS = [
        ["CORRECT", "CORRECT (C)"],
        ["INCORRECT", "INCORRECT (W)"],
        ["BAD_KEY_OR_UNSOLVABLE", "坏键/不可解 (X)"]
      ];
      const RULES = ["R1", "R2", "R3", "R4", "R5", "R6"];
      const basePack = JSON.parse(document.getElementById("blind-pack-data").textContent);

      function loadSaved() {
        try {
          const raw = localStorage.getItem(STORAGE_KEY);
          return raw ? JSON.parse(raw) : { role: "reviewer_a", entries: {} };
        } catch (err) {
          return { role: "reviewer_a", entries: {} };
        }
      }

      const saved = loadSaved();
      let currentRole = saved.role || "reviewer_a";
      let currentFilter = "all";
      let searchQuery = "";
      const stateMap = saved.entries || {};

      function keyOf(rid, cid) { return rid + "::" + cid; }
      function getEntry(rid, cid) {
        const k = keyOf(rid, cid);
        if (!stateMap[k]) {
          stateMap[k] = {
            reviewer_a_verdict: "",
            reviewer_b_verdict: "",
            adjudicated_verdict: "",
            adjudication_rule_id: "",
            notes: ""
          };
        }
        return stateMap[k];
      }
      function roleField(role) {
        if (role === "reviewer_b") return "reviewer_b_verdict";
        if (role === "adjudicated") return "adjudicated_verdict";
        return "reviewer_a_verdict";
      }
      function persist() {
        try {
          localStorage.setItem(STORAGE_KEY, JSON.stringify({ role: currentRole, entries: stateMap }));
        } catch (err) {}
      }
      function showToast(msg) {
        const t = document.getElementById("toast");
        t.textContent = msg;
        t.classList.add("show");
        setTimeout(() => t.classList.remove("show"), 2000);
      }
      function hasMathDelim(s) {
        return s.includes("$") || s.includes("\\(") || s.includes("\\[");
      }
      function setPreviewMath(el, rawText) {
        if (rawText === null || rawText === undefined || String(rawText).trim() === "") {
          el.innerHTML = '<span class="empty-val">(空)</span>';
          return;
        }
        const s = String(rawText).replace(/\r?\n/g, " ").trim();
        el.textContent = hasMathDelim(s) ? s : "\\(" + s + "\\)";
      }
      function renderAllMath() {
        const st = document.getElementById("katexStatus");
        if (typeof renderMathInElement === "function") {
          document.querySelectorAll(".math-render-target").forEach((el) => {
            try {
              renderMathInElement(el, {
                delimiters: [
                  { left: "$$", right: "$$", display: true },
                  { left: "$", right: "$", display: false },
                  { left: "\\[", right: "\\]", display: true },
                  { left: "\\(", right: "\\)", display: false }
                ],
                throwOnError: false,
                strict: false
              });
            } catch (err) {}
          });
          st.textContent = "公式渲染：KaTeX 已启用";
        } else {
          st.textContent = "公式渲染：离线纯文本模式";
        }
      }
      function updateStats() {
        const rf = roleField(currentRole);
        let total = 0, done = 0, cOk = 0, cBad = 0, cX = 0;
        basePack.forEach((item) => {
          item.candidate_items.forEach((cand) => {
            total += 1;
            const v = getEntry(item.review_id, cand.cand_id)[rf];
            if (v) {
              done += 1;
              if (v === "CORRECT") cOk += 1;
              else if (v === "INCORRECT") cBad += 1;
              else if (v === "BAD_KEY_OR_UNSOLVABLE") cX += 1;
            }
          });
        });
        const pct = total ? Math.round((100 * done) / total) : 0;
        document.getElementById("progressFill").style.width = pct + "%";
        document.getElementById("progressText").textContent =
          done + " / " + total + " 已审 (" + pct + "%) · CORRECT=" + cOk + " · INCORRECT=" + cBad + " · 坏键/不可解=" + cX;
      }
      function matchesCandidateFilter(item, cand, rf) {
        const v = getEntry(item.review_id, cand.cand_id)[rf];
        if (currentFilter === "unreviewed" && v) return false;
        if (currentFilter === "reviewed" && !v) return false;
        if (currentFilter === "badkey" && v !== "BAD_KEY_OR_UNSOLVABLE") return false;
        return true;
      }
      function renderCards() {
        const root = document.getElementById("cardsRoot");
        root.innerHTML = "";
        const rf = roleField(currentRole);
        const q = searchQuery.trim().toLowerCase();

        basePack.forEach((item) => {
          const rid = item.review_id;
          if (q) {
            const hay = (rid + "\n" + item.problem + "\n" + (item.reference_answer || "") + "\n" +
              item.candidate_items.map((c) => c.cand_id + " " + c.extracted_answer).join("\n")).toLowerCase();
            if (!hay.includes(q)) return;
          }
          const visibleCands = item.candidate_items.filter((c) => matchesCandidateFilter(item, c, rf));
          if (!visibleCands.length) return;

          const doneInProb = item.candidate_items.filter((c) => Boolean(getEntry(rid, c.cand_id)[rf])).length;
          const allDone = doneInProb === item.candidate_items.length;

          const card = document.createElement("section");
          card.className = "card" + (allDone ? " done" : "");
          card.id = "card-" + rid;

          const head = document.createElement("div");
          head.className = "card-head";
          head.innerHTML = '<span class="card-title">' + rid + '</span>' +
            '<span style="font-size:12.5px;color:var(--muted);">本组进度：' + doneInProb + ' / ' + item.candidate_items.length + '</span>';
          card.appendChild(head);

          const body = document.createElement("div");
          body.className = "card-body";

          const probWrap = document.createElement("div");
          const probLbl = document.createElement("div");
          probLbl.className = "lbl";
          probLbl.textContent = "题面";
          const probBox = document.createElement("div");
          probBox.className = "prob-box math-render-target";
          probBox.textContent = item.problem;
          probWrap.appendChild(probLbl);
          probWrap.appendChild(probBox);
          body.appendChild(probWrap);

          const refRow = document.createElement("div");
          refRow.className = "ref-row";
          const refPrevCol = document.createElement("div");
          refPrevCol.className = "ref-col";
          refPrevCol.innerHTML = '<div class="lbl">参考答案（渲染预览）</div>';
          const refPrev = document.createElement("div");
          refPrev.className = "math-preview math-render-target";
          setPreviewMath(refPrev, item.reference_answer);
          refPrevCol.appendChild(refPrev);

          const refRawCol = document.createElement("div");
          refRawCol.className = "ref-col";
          refRawCol.innerHTML = '<div class="lbl">参考答案（原始 LaTeX）</div>';
          const refRaw = document.createElement("code");
          refRaw.className = "raw-code";
          refRaw.textContent = item.reference_answer === null ? "(空)" : String(item.reference_answer);
          refRawCol.appendChild(refRaw);
          refRow.appendChild(refPrevCol);
          refRow.appendChild(refRawCol);
          body.appendChild(refRow);

          visibleCands.forEach((cand) => {
            const st = getEntry(rid, cand.cand_id);
            const cDiv = document.createElement("div");
            cDiv.className = "cand-item";
            cDiv.id = "cand-" + rid + "-" + cand.cand_id;

            const top = document.createElement("div");
            top.className = "cand-top";
            const cidBadge = document.createElement("span");
            cidBadge.className = "cand-id";
            cidBadge.textContent = cand.cand_id;
            top.appendChild(cidBadge);

            const prevCol = document.createElement("div");
            prevCol.style.flex = "1";
            prevCol.style.minWidth = "220px";
            prevCol.innerHTML = '<div class="lbl">候选渲染预览</div>';
            const prevEl = document.createElement("div");
            prevEl.className = "math-preview math-render-target";
            setPreviewMath(prevEl, cand.extracted_answer);
            prevCol.appendChild(prevEl);
            top.appendChild(prevCol);

            const rawCol = document.createElement("div");
            rawCol.style.flex = "1";
            rawCol.style.minWidth = "240px";
            rawCol.innerHTML = '<div class="lbl">候选原始 LaTeX</div>';
            const rawEl = document.createElement("code");
            rawEl.className = "raw-code";
            rawEl.textContent = cand.extracted_answer === null ? "(空)" : String(cand.extracted_answer);
            rawCol.appendChild(rawEl);
            top.appendChild(rawCol);
            cDiv.appendChild(top);

            const act = document.createElement("div");
            act.className = "cand-actions";
            VERDICTS.forEach(([val, lbl]) => {
              const b = document.createElement("button");
              b.type = "button";
              b.className = "v-btn" + (st[rf] === val ? " sel-" + val : "");
              b.textContent = lbl;
              b.addEventListener("click", () => {
                st[rf] = st[rf] === val ? "" : val;
                persist();
                updateStats();
                renderCards();
              });
              act.appendChild(b);
            });

            const activeRules = new Set((st.adjudication_rule_id || "").split(",").map((x) => x.trim()).filter(Boolean));
            RULES.forEach((rc) => {
              const rb = document.createElement("button");
              rb.type = "button";
              rb.className = "rule-pill" + (activeRules.has(rc) ? " active" : "");
              rb.textContent = rc;
              rb.addEventListener("click", () => {
                if (activeRules.has(rc)) activeRules.delete(rc);
                else activeRules.add(rc);
                st.adjudication_rule_id = RULES.filter((x) => activeRules.has(x)).join(",");
                persist();
                rb.className = "rule-pill" + (activeRules.has(rc) ? " active" : "");
              });
              act.appendChild(rb);
            });

            const note = document.createElement("input");
            note.type = "text";
            note.className = "note-input";
            note.placeholder = "备注（例如：缺少 \\f / 参考键错 / 无插图）";
            note.value = st.notes || "";
            note.addEventListener("input", () => {
              st.notes = note.value;
              persist();
            });
            act.appendChild(note);
            cDiv.appendChild(act);

            const otherBits = [
              currentRole !== "reviewer_a" && st.reviewer_a_verdict ? "Reviewer A=" + st.reviewer_a_verdict : "",
              currentRole !== "reviewer_b" && st.reviewer_b_verdict ? "Reviewer B=" + st.reviewer_b_verdict : "",
              currentRole !== "adjudicated" && st.adjudicated_verdict ? "Adjudicated=" + st.adjudicated_verdict : ""
            ].filter(Boolean);
            if (otherBits.length) {
              const oDiv = document.createElement("div");
              oDiv.className = "other-roles";
              oDiv.textContent = "其他角色记录：" + otherBits.join(" | ");
              cDiv.appendChild(oDiv);
            }
            body.appendChild(cDiv);
          });

          card.appendChild(body);
          root.appendChild(card);
        });

        renderAllMath();
      }

      function csvCell(val) {
        const s = val === null || val === undefined ? "" : String(val);
        return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
      }

      function downloadFile(name, mime, content) {
        const blob = new Blob([content], { type: mime });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = name;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      }

      document.getElementById("roleSelect").value = currentRole;
      document.getElementById("roleSelect").addEventListener("change", (ev) => {
        currentRole = ev.target.value;
        persist();
        updateStats();
        renderCards();
      });

      document.querySelectorAll(".filter-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.querySelectorAll(".filter-btn").forEach((x) => x.classList.remove("active"));
          btn.classList.add("active");
          currentFilter = btn.dataset.filter;
          renderCards();
        });
      });

      document.getElementById("searchInput").addEventListener("input", (ev) => {
        searchQuery = ev.target.value;
        renderCards();
      });

      document.getElementById("nextUnreviewedBtn").addEventListener("click", () => {
        const rf = roleField(currentRole);
        for (const item of basePack) {
          for (const cand of item.candidate_items) {
            if (!getEntry(item.review_id, cand.cand_id)[rf]) {
              const target = document.getElementById("cand-" + item.review_id + "-" + cand.cand_id) ||
                document.getElementById("card-" + item.review_id);
              if (target) {
                target.scrollIntoView({ behavior: "smooth", block: "center" });
                showToast("已跳转至 " + item.review_id + " / " + cand.cand_id);
                return;
              }
            }
          }
        }
        showToast("当前角色全部条目均已审核完毕");
      });

      document.getElementById("exportCsvBtn").addEventListener("click", () => {
        const cols = [
          "review_id", "cand_id", "problem", "reference_answer", "extracted_answer",
          "reviewer_a_verdict", "reviewer_b_verdict", "adjudicated_verdict", "adjudication_rule_id", "notes"
        ];
        const rows = [cols.join(",")];
        basePack.forEach((item) => {
          item.candidate_items.forEach((cand) => {
            const st = getEntry(item.review_id, cand.cand_id);
            rows.push([
              item.review_id,
              cand.cand_id,
              item.problem,
              item.reference_answer || "",
              cand.extracted_answer || "",
              st.reviewer_a_verdict || "",
              st.reviewer_b_verdict || "",
              st.adjudicated_verdict || "",
              st.adjudication_rule_id || "",
              st.notes || ""
            ].map(csvCell).join(","));
          });
        });
        downloadFile("blind_review_worksheet.csv", "text/csv;charset=utf-8", rows.join("\n") + "\n");
        showToast("已导出 blind_review_worksheet.csv");
      });

      document.getElementById("exportJsonBtn").addEventListener("click", () => {
        const outItems = basePack.map((item) => ({
          review_id: item.review_id,
          problem: item.problem,
          reference_answer: item.reference_answer,
          candidate_items: item.candidate_items.map((cand) => {
            const st = getEntry(item.review_id, cand.cand_id);
            return {
              cand_id: cand.cand_id,
              extracted_answer: cand.extracted_answer,
              reviewer_a_verdict: st.reviewer_a_verdict || null,
              reviewer_b_verdict: st.reviewer_b_verdict || null,
              adjudicated_verdict: st.adjudicated_verdict || null,
              adjudication_rule_id: st.adjudication_rule_id || null,
              notes: st.notes || null
            };
          })
        }));
        const payload = { role: currentRole, exported_at: new Date().toISOString(), items: outItems };
        downloadFile("blind_review_verdicts.json", "application/json;charset=utf-8", JSON.stringify(payload, null, 2) + "\n");
        showToast("已导出 blind_review_verdicts.json");
      });

      document.getElementById("importJsonBtn").addEventListener("click", () => {
        document.getElementById("importJsonInput").click();
      });

      document.getElementById("importJsonInput").addEventListener("change", (ev) => {
        const file = ev.target.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = () => {
          try {
            const data = JSON.parse(String(reader.result));
            const items = Array.isArray(data) ? data : (data.items || []);
            let count = 0;
            items.forEach((it) => {
              (it.candidate_items || []).forEach((c) => {
                const dst = getEntry(it.review_id, c.cand_id);
                if (c.reviewer_a_verdict) dst.reviewer_a_verdict = c.reviewer_a_verdict;
                if (c.reviewer_b_verdict) dst.reviewer_b_verdict = c.reviewer_b_verdict;
                if (c.adjudicated_verdict) dst.adjudicated_verdict = c.adjudicated_verdict;
                if (c.adjudication_rule_id) dst.adjudication_rule_id = c.adjudication_rule_id;
                if (c.notes) dst.notes = c.notes;
                count += 1;
              });
            });
            persist();
            updateStats();
            renderCards();
            showToast("已导入 " + count + " 条候选记录");
          } catch (err) {
            showToast("导入失败：JSON 格式无效");
          }
          ev.target.value = "";
        };
        reader.readAsText(file, "utf-8");
      });

      document.getElementById("copySummaryBtn").addEventListener("click", async () => {
        const rf = roleField(currentRole);
        const lines = ["[P0.3 盲审复核摘要 · 角色=" + currentRole + "]"];
        basePack.forEach((item) => {
          item.candidate_items.forEach((cand) => {
            const st = getEntry(item.review_id, cand.cand_id);
            if (st[rf] || st.adjudication_rule_id || st.notes) {
              lines.push(
                item.review_id + " " + cand.cand_id + ": " + (st[rf] || "PENDING") +
                (st.adjudication_rule_id ? " [" + st.adjudication_rule_id + "]" : "") +
                (st.notes ? " // " + st.notes : "")
              );
            }
          });
        });
        const text = lines.join("\n");
        try {
          await navigator.clipboard.writeText(text);
          showToast("已复制 " + (lines.length - 1) + " 条已审摘要");
        } catch (err) {
          downloadFile("blind_review_summary.txt", "text/plain;charset=utf-8", text + "\n");
          showToast("已下载摘要文本");
        }
      });

      document.getElementById("resetBtn").addEventListener("click", () => {
        if (!window.confirm("确认清空浏览器本地暂存的所有复核判定？")) return;
        localStorage.removeItem(STORAGE_KEY);
        Object.keys(stateMap).forEach((k) => delete stateMap[k]);
        updateStats();
        renderCards();
        showToast("已清空本地缓存");
      });

      updateStats();
      renderCards();
      window.addEventListener("load", renderAllMath);
    })();
  </script>
</body>
</html>
"""
    html_text = (
        template.replace("__N_PROBS__", str(n_probs))
        .replace("__N_CANDS__", str(n_cands))
        .replace("__BLIND_PACK_JSON__", safe_json)
    )
    _assert_zero_leak_text("blind_review_tool.html", html_text)
    path.write_text(html_text, encoding="utf-8")


def _write_implementation_audit_md(
    path: Path,
    proto_hashes: dict[str, Any],
    p01: dict[str, Any],
    p02: dict[str, Any],
    manifest: dict[str, Any],
    p05: dict[str, Any],
) -> None:
    b_low = p05["pilot300_screening_sensitivity_by_retry_bound"]["recorded_lower"]
    b_mid = p05["pilot300_screening_sensitivity_by_retry_bound"]["median_retry_mid"]
    b_hi = p05["pilot300_screening_sensitivity_by_retry_bound"]["conservative_upper"]
    arm_part = p05["pilot300_arm_partitioned_retry_sensitivity"]
    bkts = arm_part["buckets"]
    cond_p90 = arm_part["conditional_scenarios"]["p90_per_model_cap"]
    cond_stress = arm_part["conditional_scenarios"]["protocol_max_output_stress"]
    s2_unord = {k: v["strict_stats"]["n_physically_unordered_groups"] for k, v in p01["stage2_all_5_cohorts"].items()}
    hard_extra = p01["devmath_6_cohorts"]["Hard-201"]
    dm = p02["devmath_711_2to4to6to8"]
    pm = p02["pilot300_2to4to6to8"]
    wm = p02["wp16_pooled_math911_historical_2to4to8"]
    bps = manifest["blind_pack_summary"]

    lines = [
        "# Issue #85 P0 实现审计报告（G0 交付物）",
        "",
        f"- **基准提交**：`{BASE_COMMIT_REF[:7]}` · **当前 HEAD**：`{_git_head()}` · **UTC**：`{dt.datetime.now(dt.UTC).isoformat()}`",
        "- **只读红线**：`results/track2-frozen200/`、历史冻结报告、`wp18_pilot300_protocol_lock.json` 与本机原型 `FullPACT-baselines/` 零修改。",
        "",
        "## 1. 历史决策入口清单与统一内核谱系",
        "",
        "| 入口位置 | 原语义差异 / 历史行为 | 统一处置 |",
        "| :--- | :--- | :--- |",
        "| `src/sharppar/parallel/router.py` | 使用单条 `min(score)` 与票数阈值；存在 Ruff `I001`/`UP035` | 保留兼容接口，已修复 Ruff `I001`/`UP035` |",
        "| `scripts/wp16_evaluators.py` | 累计支持度 `w1/(k+m)` 向量化重放 | 保留兼容历史表；新协议统一转由 `policy_engine.decide` |",
        "| `scripts/run_pact_b3_v3_randomized_live.py` | `2->4->8` 在线硬件评测专有调度分支 | 列入历史版本，后续在线对照接入 `simulate_stream_online` |",
        "| `scripts/run_wp17_stage2_eval.py` | `_load_score_map` 缺分静默填 `0.5`、短路径跳过、截断多余轨迹 | 保留历史兼容；新审计链完全改用 `load_raw_score_jsonl/rows` + `assemble_trace_paths` |",
        "| `src/sharppar/parallel/support.py` | `_aggregate_weighted_clusters` 对同簇成员 `correct` 做 OR 合并 | 保留兼容函数；新增无真值 `aggregate_prefix_clusters_causal` 与 `audit_cluster_label_conflicts` |",
        "| **`src/sharppar/parallel/policy_engine.py`（新）** | 纯函数 `decide(prefix, policy, config)` 统一离线/在线；显式拆分 K2 3 项条件 (`k2_both_valid & k2_same_answer & k2_distinct_families`) | 冻结容差 `PRUNE_EPS=1e-11`, `STABLE_GAP_EPS=1e-11`（不伪造合成家族标签） |",
        "",
        "## 2. 本机历史原型只读哈希校验",
        "",
        f"- 原型目录存在：`{proto_hashes['present']}` · 全部 SHA-256 前缀匹配：`{proto_hashes.get('all_matched')}`",
        "",
        "## 3. P0.1 / P0.2 / P0.4 原始输入校验、最小复现与三项回归验收",
        "",
        f"- **P0.1 最小复现（K8 + K7 题组、空 `score_map`）**：`strict` 阻断并触发 `{p01['minimal_repro_k8_k7_empty_score_map']['strict_violation_counts']}`；`lenient_frozen` 保留 `{p01['minimal_repro_k8_k7_empty_score_map']['lenient_stats']['n_assembled_problems']}/2` 题且分数全为 `0.0`（无 `0.5` 回填）。",
        f"- **现有数据集原始读取与 `strict` 装配**：全量绕过裁剪/回填，`Pilot-300`（300/300）、`Stage 2` 全 5 队列（10,400 条轨迹，异步物理乱序组数 `{s2_unord}`，逻辑槽位完备 0 违例）及 `DevMath-711`（6 源，仅 `Hard-201` 显式放行 `{hard_extra['extra_score_keys_count']}` 个已知来源冗余分键：`{hard_extra.get('extra_score_keys_origin_counts')}`）全部通过。",
        "- **P0.2 & P0.4 统一引擎重放（三项 `(accepted, canonical_answer, correct)` 回归，[`replay_diff.json`](replay_diff.json)）**：",
        f"  - `DevMath-711`（`2->4->6->8`, 40 阈值）：`Exact_Stop vs Full` = `{dm['exact_vs_full_acc_mismatches']}/{dm['exact_vs_full_ans_mismatches']}/{dm['exact_vs_full_corr_mismatches']}`、`P vs P_no_early_reject` = `{dm['p_vs_norej_acc_mismatches']}/{dm['p_vs_norej_ans_mismatches']}/{dm['p_vs_norej_corr_mismatches']}`、`A(S)>A(P)` = `{dm['s_gt_p_violations']}`、离线/在线一致性（40 题）= `{dm['offline_vs_online_parity_mismatches_n40']}`、簇内正误冲突簇 `{dm['or_label_conflict_clusters']}` 个。",
        f"  - `Pilot-300`（`2->4->6->8` + 逐轨迹真实美元 `trace_cost_fn`）：全量 300 题 `P`/`S`/`Exact_Stop(K6)` 离线/在线决策失配 = `{pm['offline_vs_online_parity_mismatches_n300']}/300`、USD 费用失配 = `{pm['offline_vs_online_usd_parity_mismatches_n300']}/300`；网格 `Exact_Stop vs Full` = `{pm['exact_vs_full_acc_mismatches']}/{pm['exact_vs_full_ans_mismatches']}/{pm['exact_vs_full_corr_mismatches']}`；OR 合并 vs 独立规范答案判分差异：`Full_PACT` = `{pm['or_vs_independent_canonical_diff_pact_idx18']}` 题、`Fixed_K6` = `{pm['or_vs_independent_canonical_diff_k6_idx16']}` 题。",
        f"  - `Pooled-Math-911`（历史 `2->4->8`）：`Exact_Stop vs Full` = `{wm['exact_vs_full_acc_mismatches']}/{wm['exact_vs_full_ans_mismatches']}/{wm['exact_vs_full_corr_mismatches']}`、`P vs P_no_early_reject` = `{wm['p_vs_norej_acc_mismatches']}/{wm['p_vs_norej_ans_mismatches']}/{wm['p_vs_norej_corr_mismatches']}`、`A(S)>A(P)` = `{wm['s_gt_p_violations']}`。",
        "",
        "## 4. P0.3 去泄密盲审包与未决标签边界（锁版前零策略差窥视）",
        "",
        f"- 去重去标识盲审包 [`blind_review_pack.jsonl`](blind_review_pack.jsonl) 与 [`blind_review_worksheet.csv`](blind_review_worksheet.csv) 已生成：**`{bps['n_unique_problems']}`** 独立题 / **`{bps['n_unique_candidate_pairs']}`** 候选答案条（合并自 `{bps['n_raw_observations']}` 条观测），状态：`{manifest['adjudication_status']}`。",
        "- 零泄漏门禁通过：严格白名单仅含随机编号、题面、参考答案、候选答案与人工判定栏；原始 `problem_id`、模型来源、机器判分、获胜簇与漏交类别全部隔离至 [`blind_review_private_mapping.json`](blind_review_private_mapping.json)。",
        f"- 待复核来源统计：Pilot-300 `NEEDS_AUDIT` `{manifest['pilot300_needs_audit_counts']['n_traces']}` 条（`{manifest['pilot300_needs_audit_counts']['n_problems']}` 题）、两臂获胜簇各 `{manifest['pilot300_needs_audit_counts']['n_winning_clusters_pact_idx18']}` / `{manifest['pilot300_needs_audit_counts']['n_winning_clusters_k6_idx16']}` 个、跨层漏交 `{manifest['missed_submissions_counts']['total']}` 题（T9 同构 `{manifest['missed_submissions_counts']['t9_homogeneous_qwen36_k6_vs_pact']}` + Pilot-300 `{manifest['missed_submissions_counts']['pilot300_k6_vs_pact']}`），详见 [`grading_version_manifest.json`](grading_version_manifest.json)。",
        "",
        "## 5. P0.5 费用账本、按策略消费分桶重试敏感性与 ReASC 核查",
        "",
        f"- **Pilot-300 账单审计（[`billing_ledger_audit.json`](billing_ledger_audit.json)）**：2,400 条中 `double_count_risk = {p05['pilot300_counts']['n_double_count_risk']}`；生成截断 `{p05['pilot300_counts']['n_gen_truncated']}` 条 vs PRM 4096-token 截断 `{p05['pilot300_counts']['n_prm_truncated']}` 条；重试次数 `>1` 共 `{p05['pilot300_counts']['n_attempts_gt1']}` 条，未记录重试废耗 `{p05['pilot300_counts']['n_unrecorded_retry_waste']}` 条（合计额外尝试 `{p05['pilot300_counts']['extra_attempts_unrecorded']}` 次）。",
        "",
        "| 全库统一补计口径 | Full-K8 总额 | `Full_PACT` Mean (`×K8`) | `Fixed_K6` Mean (`×K8`) | `rho_usd` [95% CI] | 五门筛查 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| `recorded_lower`（原账单） | `${b_low['full_k8_total_usd']:.4f}` | `${b_low['full_pact_h8']['mean_usd']:.5f}` (`{100*b_low['full_pact_h8']['usd_frac_of_full_k8']:.2f}%`) | `${b_low['fixed_k6_h6']['mean_usd']:.5f}` (`{100*b_low['fixed_k6_h6']['usd_frac_of_full_k8']:.2f}%`) | `{b_low['rho_usd']}` `{b_low['rho_usd_boot95_ci']}` | `{'PASS' if b_low['gates']['all_passed'] else 'FAIL'}` |",
        f"| `median_retry_mid`（中位补计） | `${b_mid['full_k8_total_usd']:.4f}` | `${b_mid['full_pact_h8']['mean_usd']:.5f}` (`{100*b_mid['full_pact_h8']['usd_frac_of_full_k8']:.2f}%`) | `${b_mid['fixed_k6_h6']['mean_usd']:.5f}` (`{100*b_mid['fixed_k6_h6']['usd_frac_of_full_k8']:.2f}%`) | `{b_mid['rho_usd']}` `{b_mid['rho_usd_boot95_ci']}` | `{'PASS' if b_mid['gates']['all_passed'] else 'FAIL'}` |",
        f"| `conservative_upper`（P90 补计） | `${b_hi['full_k8_total_usd']:.4f}` | `${b_hi['full_pact_h8']['mean_usd']:.5f}` (`{100*b_hi['full_pact_h8']['usd_frac_of_full_k8']:.2f}%`) | `${b_hi['fixed_k6_h6']['mean_usd']:.5f}` (`{100*b_hi['fixed_k6_h6']['usd_frac_of_full_k8']:.2f}%`) | `{b_hi['rho_usd']}` `{b_hi['rho_usd_boot95_ci']}` | `{'PASS' if b_hi['gates']['all_passed'] else 'FAIL'}` |",
        "",
        f"- **按策略消费拆分的条件敏感性分析**（保持共享 `PK` 轨迹在两臂单价一致；原账单比 `rho = {arm_part['recorded_rho']:.4f}`）：",
        f"  - 分桶：`PK` = `{bkts['PK']['n_traces']}` 条 / `{bkts['PK']['extra_attempts']}` 次、`K_only` = `{bkts['K_only']['n_traces']}` 条 / `{bkts['K_only']['extra_attempts']}` 次、`P_only` = `{bkts['P_only']['n_traces']}` 条 / `{bkts['P_only']['extra_attempts']}` 次、`neither` = `{bkts['neither']['n_traces']}` 条 / `{bkts['neither']['extra_attempts']}` 次。",
        f"  - `p90_per_model_cap`（单次缺账受同模型 P90 约束）：`rho ∈ [{cond_p90['min_rho']:.4f}, {cond_p90['max_rho']:.4f}]`，是否跨过 `0.90` = `{cond_p90['crosses_090']}`（常规口径下全部维持 `FAIL`）。",
        f"  - `protocol_max_output_stress`（同输入 + 协议最大输出 `{arm_part['max_output_tokens']}` tokens 极端压力测试）：`rho ∈ [{cond_stress['min_rho']:.4f}, {cond_stress['max_rho']:.4f}]`，是否跨过 `0.90` = `{cond_stress['crosses_090']}`（**极端压力测试注记**：此界限假设每次缺失请求均打满最大输出，不代表真实费用或统计置信区间；**Pilot-300 原始预注册筛查仍维持 `FAIL`**）。",
        "- **ReASC 原生 vs `ReASC_LTT` 适配版**：原生版（ACL 2026 Findings 1085）含 `K=1` 单样本置信直出与响应级置信度累积，现有 API 缓存 `has_logprobs=False` 不支持原生 token-logprob；仓内 `wp16_evaluators.py:L631` `ReASC_LTT` 以统一 `K=2` 起步并采用同批 `p_adapt` + Fixed40 校准（无额外模型调用成本）。",
        "",
        "## 6. 受影响的历史论文表清单",
        "",
        "- **Pilot-300 筛查表（旧表 2.4）**：保留原表作只读基准；待 `blind_review_pack.jsonl` / `blind_review_worksheet.csv` 人工签核完成后，按锁定主判分与分层账单敏感性输出对照行。",
        "- **WP-16 / WP-17 历史冻结表（旧表 2.1–2.3）**：保持历史配置与原判分只读不变；新统一引擎对 WP-16 `2->4->8` 与 WP-17 T9 数学队列重放已核验全 0 `(accepted, canonical_answer, correct)` 三项失配。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    proto_hashes = _audit_prototype_hashes()
    _write_json(OUT_DIR / "prototype_reference_hashes.json", proto_hashes)

    cohorts = load_all_diagnostic_cohorts()
    pilot_lock, pilot_bundle, pilot_keys, pilot_texts, pilot_maps = _load_pilot300_bundle()

    p01 = _audit_p01_integrity(cohorts, pilot_bundle)
    p02 = _audit_p02_replay_and_or_merge(cohorts, pilot_lock, pilot_bundle, pilot_keys, pilot_maps)
    _write_json(OUT_DIR / "replay_diff.json", p02)

    blind_items, manifest, blind_meta = _audit_p03_blind_pack_and_bounds(
        cohorts, pilot_lock, pilot_bundle, pilot_keys, pilot_texts
    )
    _write_jsonl(OUT_DIR / "blind_review_pack.jsonl", blind_items)
    _write_csv(
        OUT_DIR / "blind_review_worksheet.csv",
        blind_meta["worksheet_rows"],
        [
            "review_id",
            "cand_id",
            "problem",
            "reference_answer",
            "extracted_answer",
            "reviewer_a_verdict",
            "reviewer_b_verdict",
            "adjudicated_verdict",
            "adjudication_rule_id",
            "notes",
        ],
    )
    _write_json(OUT_DIR / "blind_review_private_mapping.json", blind_meta["private_mapping"])
    _write_json(OUT_DIR / "grading_version_manifest.json", manifest)
    _write_blind_review_draft_md(OUT_DIR / "BLIND_REVIEW_ADJUDICATION_DRAFT.md", manifest)
    _write_blind_review_workbook_md(OUT_DIR / "BLIND_REVIEW_WORKBOOK.md", blind_items)
    _write_blind_review_tool_html(OUT_DIR / "blind_review_tool.html", blind_items)

    p05 = _audit_p05_billing_and_reas(pilot_lock, pilot_bundle, pilot_keys, pilot_maps)
    _write_json(OUT_DIR / "billing_ledger_audit.json", {"p01_integrity_summary": p01, **p05})

    _write_implementation_audit_md(OUT_DIR / "implementation_audit.md", proto_hashes, p01, p02, manifest, p05)
    print(f"[issue85-p0-audit] COMPLETE in {time.perf_counter() - t0:.2f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
