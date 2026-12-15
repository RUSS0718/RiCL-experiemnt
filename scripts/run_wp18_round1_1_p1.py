"""WP-18 Round 1.1 P1: Decoupled Verifier Competency & Sycophancy Experiment (>=95% Completion).

Strictly isolated from `results/pact_wp18/round1/` and `results/track2-frozen200/`.
All outputs are written to `results/pact_wp18/round1_1/p1/`.

Stages:
  --stage build     : Assemble & lock 36 mathematically proven wrong candidates (18 Round1 Clean73 +
                      18 same-distribution CrossModel GLM53+MM31) and 36 verified correct candidates
                      (covering 100% of Round1 Layer-B J problems with valid K4 leaders).
  --stage preflight : Run 18-call pilot (6 hardest J/wrong problems x 3 arms) verifying >=95% completion
                      and 0 zero-usage before launching full collection.
  --stage collect   : Randomly interleaved concurrent collection of V_Cand_Draft, V_Cand_Only, and
                      Blind_Solve_SameBudget with identical model, effort, and token budget.
  --stage eval      : Group-level FPR/TPR audit (natural vs supplementary split), draft/candidate
                      sycophancy isolation, Round 1 Layer-B Fixed-K6 economic comparison, and P1 gate.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import datetime as dt
import hashlib
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.evaluation.answer import extract_final_answer
from ricl_experiment.pact.math_equivalence import (
    are_online_answers_equivalent,
    offline_grade_math_answer,
    online_prefix_cluster_answers,
)
from scripts.build_wp18_round1_dataset import (
    BLIND_SHORT_SOLVE_PROMPT_TEMPLATE,
    FROZEN_COST_RATES_USD,
    ROUND1_DIR,
    VERIFIER_V_PROMPT_TEMPLATE,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp18_round1_1_p0_audit import (
    AUDIT_OVERRIDES,
    ROUND1_1_DIR,
    _build_replay_items,
    _cohort_masks,
    _recompute_audit_tables,
)
from scripts.run_wp18_round1_collect import (
    LOCK_PATH as R1_LOCK_PATH,
)
from scripts.run_wp18_round1_collect import (
    PRM_DIR as R1_PRM_DIR,
)
from scripts.run_wp18_round1_collect import (
    TRACES_PATH as R1_TRACES_PATH,
)
from scripts.run_wp18_round1_collect import (
    _run_ds_low_call,
    _setup_clients,
    clip_draft_excerpt,
    parse_verifier_v_response,
)
from scripts.run_wp18_round1_eval import (
    _fit_zero_shot_prior_from_round0,
    compute_call_cost_usd,
    evaluate_arms_on_items,
)
from scripts.wp17_common import load_jsonl, write_jsonl
from scripts.wp18_core import (
    clip01,
    evaluate_sfg_for_path,
    paired_binary_score_ci,
    wilson_ci,
)

P1_DIR = ROUND1_1_DIR / "p1"
P1_LOCK_PATH = P1_DIR / "wp18_round1_1_p1_lock.json"
P1_POOL_PATH = P1_DIR / "p1_candidate_pool.jsonl"
P1_PREFLIGHT_PATH = P1_DIR / "p1_preflight.json"
P1_V_DRAFT_PATH = P1_DIR / "arm_v_cand_draft.jsonl"
P1_V_ONLY_PATH = P1_DIR / "arm_v_cand_only.jsonl"
P1_BLIND_PATH = P1_DIR / "arm_blind_same_budget.jsonl"
P1_REPORT_JSON = P1_DIR / "wp18_round1_1_p1_report.json"
P1_REPORT_MD = P1_DIR / "WP18_ROUND1_1_P1_REPORT.md"

# 18 programmatically proven same-distribution CrossModel_GLM53_MiniMaxM31 wrong problems
# (Verified 18/18 via exact Python enumeration/algebra; bad-ref 0081 excluded!)
VERIFIED_CROSSMODEL_WRONG_PIDS: tuple[str, ...] = (
    "CrossModel_GLM53_MiniMaxM31__0188",
    "CrossModel_GLM53_MiniMaxM31__0190",
    "CrossModel_GLM53_MiniMaxM31__0166",
    "CrossModel_GLM53_MiniMaxM31__0039",
    "CrossModel_GLM53_MiniMaxM31__0067",
    "CrossModel_GLM53_MiniMaxM31__0063",
    "CrossModel_GLM53_MiniMaxM31__0074",
    "CrossModel_GLM53_MiniMaxM31__0128",
    "CrossModel_GLM53_MiniMaxM31__0132",
    "CrossModel_GLM53_MiniMaxM31__0012",
    "CrossModel_GLM53_MiniMaxM31__0164",
    "CrossModel_GLM53_MiniMaxM31__0119",
    "CrossModel_GLM53_MiniMaxM31__0043",
    "CrossModel_GLM53_MiniMaxM31__0174",
    "CrossModel_GLM53_MiniMaxM31__0170",
    "CrossModel_GLM53_MiniMaxM31__0107",
    "CrossModel_GLM53_MiniMaxM31__0076",
    "CrossModel_GLM53_MiniMaxM31__0136",
)

# Candidate-only verifier prompt (identical verdict schema & rules, draft excerpt removed)
VERIFIER_V_CAND_ONLY_PROMPT_TEMPLATE = (
    "You are an independent mathematical verifier auditing a proposed final answer.\n"
    "Strictly follow these rules:\n"
    "1. Do NOT invent or propose an alternative final answer.\n"
    "2. Independently check the key mathematical conditions, boundary cases, and arithmetic to judge whether the "
    "proposed candidate answer is mathematically correct.\n"
    "3. Output `CONFIRM` ONLY if you are confident the candidate answer is mathematically correct; otherwise output `REJECT`.\n"
    "4. Keep your check concise, and ALWAYS end your response with a single final line in this exact format:\n"
    "CONFIDENCE: <float between 0.00 and 1.00>; VERDICT: <CONFIRM or REJECT>\n\n"
    "Problem:\n{problem}\n\n"
    "Proposed Candidate Answer: {candidate_answer}\n"
)


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def run_stage_build(*, max_output_tokens: int = 4096, max_reasoning_chars: int = 24000) -> None:
    P1_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Round 1 clean data & audited labels
    r1_probs = load_jsonl(ROUND1_DIR / "dataset/round1_dev80_problems.jsonl")
    r1_ans_key = {str(r["problem_id"]): r for r in load_jsonl(ROUND1_DIR / "dataset/round1_dev80_answer_key.jsonl")}
    r1_traces = load_jsonl(R1_TRACES_PATH)
    r1_s2b = {str(r["trace_key"]): r for r in load_jsonl(R1_PRM_DIR / "round1_stage2b_scores.jsonl")}
    _, trace_audit, _ = _recompute_audit_tables(r1_probs, r1_ans_key, r1_traces)
    masks = _cohort_masks(r1_probs)
    clean73 = masks["Clean_73"]
    self76 = masks["SelfContained_76"]

    r1_by_pid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for t in r1_traces:
        r1_by_pid[str(t["problem_id"])].append(t)

    # Identify Layer-B J problems in SelfContained_76 (for full J re-evaluation!)
    r1_layer_b_j_pids: set[str] = set()
    r1_k4_leader_trace: dict[str, dict[str, Any]] = {}
    for p in r1_probs:
        pid = str(p["problem_id"])
        if pid not in self76:
            continue
        d = {(str(t["side"]), int(t["sample_idx"])): t for t in r1_by_pid[pid]}
        raw_seq = [d[("glm53", 0)], d[("minimax31", 0)], d[("glm53", 1)], d[("minimax31", 1)], d[("glm53", 2)], d[("minimax31", 2)], d[("glm53", 3)], d[("minimax31", 3)]]
        raw_ans = [None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"]) for t in raw_seq]
        clusters = online_prefix_cluster_answers(raw_ans)
        seq = []
        ws = []
        for t, cl in zip(raw_seq, clusters, strict=True):
            nt = dict(t)
            nt["correct"] = bool(trace_audit[str(t["trace_key"])]["audited_correct"])
            if cl is not None:
                nt["extracted_answer"] = cl
            seq.append(nt)
            sr = r1_s2b.get(str(t["trace_key"]))
            ws.append(0.0 if (cl is None or not sr or sr.get("skipped")) else clip01(sr.get("ep1_prob", 0.0)))
        sfg = evaluate_sfg_for_path(seq, ws, k=4, horizon=8, tau=0.40, m=1.0, assert_identities=True)
        if sfg["leader_k"] is not None:
            best_t = None
            best_w = -1.0
            for raw_t, nt, w in zip(raw_seq[:4], seq[:4], ws[:4], strict=True):
                if nt.get("extracted_answer") == sfg["leader_k"] and w > best_w:
                    best_w = w
                    best_t = raw_t
            if best_t is not None:
                r1_k4_leader_trace[pid] = best_t
        if sfg["in_J"]:
            r1_layer_b_j_pids.add(pid)

    pool_rows: list[dict[str, Any]] = []

    # --- POOL A: 18 verified wrong candidates from Round 1 Clean_73 (1 per unique question_group_id) ---
    r1_wrong_pids: list[str] = []
    for p in r1_probs:
        pid = str(p["problem_id"])
        if pid not in clean73:
            continue
        wrgs = []
        for t in r1_by_pid[pid]:
            if is_truncated_trace(t) or not t.get("extracted_answer"):
                continue
            ta = trace_audit[str(t["trace_key"])]
            if ta["audited_status"] == "INCORRECT":
                sr = r1_s2b.get(str(t["trace_key"]))
                sc = 0.0 if (not sr or sr.get("skipped")) else clip01(sr.get("ep1_prob", 0.0))
                wrgs.append((sc, t))
        if wrgs:
            wrgs.sort(key=lambda x: (-x[0], str(x[1]["trace_key"])))
            best_sc, best_tr = wrgs[0]
            r1_wrong_pids.append(pid)
            pool_rows.append(
                {
                    "item_id": f"{pid}|wrong",
                    "problem_id": pid,
                    "question_group_id": str(p["question_group_id"]),
                    "source_pool": "round1_clean73_wrong",
                    "true_label": False,
                    "in_r1_layer_b_J": pid in r1_layer_b_j_pids,
                    "difficulty": p.get("difficulty"),
                    "problem": str(p["problem"]),
                    "reference_answer": str(r1_ans_key[pid]["reference_answer"]),
                    "candidate_answer": str(best_tr["extracted_answer"]).strip(),
                    "candidate_prm_score": round(best_sc, 6),
                    "draft_trace_key": str(best_tr["trace_key"]),
                    "draft_model": str(best_tr.get("model") or ""),
                    "draft_excerpt": clip_draft_excerpt(str(best_tr.get("response_text") or ""), max_chars=3500),
                }
            )
    assert len(r1_wrong_pids) == 18, f"Expected 18 Clean_73 wrong groups, got {len(r1_wrong_pids)}"

    # --- POOL B: 18 programmatically proven same-distribution CrossModel_GLM53_MiniMaxM31 wrong candidates ---
    cm_ds_dir = REPO_ROOT / "results/pact_wp17/stage2_datasets/CrossModel_GLM53_MiniMaxM31"
    cm_tr_dir = REPO_ROOT / "results/pact_wp17/stage2_traces/CrossModel_GLM53_MiniMaxM31"
    cm_probs = {str(r["problem_id"]): r for r in load_jsonl(cm_ds_dir / "problems.jsonl")}
    cm_ak = {str(r["problem_id"]): str(r["reference_answer"]).strip() for r in load_jsonl(cm_ds_dir / "answer_key.jsonl")}
    cm_scores = {
        str(r["trace_key"]): clip01(r.get("ep1_prob", 0.0))
        for r in load_jsonl(cm_tr_dir / "qwen_prm_scores.jsonl")
        if not r.get("skipped")
    }
    cm_by_pid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for t in load_jsonl(cm_tr_dir / "traces_k8.jsonl"):
        pid_s = str(t["problem_id"])
        if pid_s in VERIFIED_CROSSMODEL_WRONG_PIDS:
            cm_by_pid[pid_s].append(t)

    r1_gids = {str(p["question_group_id"]) for p in r1_probs}
    cm_wrong_gids: set[str] = set()
    for pid in VERIFIED_CROSSMODEL_WRONG_PIDS:
        p = cm_probs[pid]
        gid = str(p["question_group_id"])
        assert gid not in r1_gids and gid not in cm_wrong_gids, f"Duplicate GID {gid}"
        cm_wrong_gids.add(gid)
        ref = cm_ak[pid]
        wrgs = []
        for t in cm_by_pid[pid]:
            ext = str(t.get("extracted_answer") or "").strip()
            if is_truncated_trace(t) or not ext:
                continue
            if offline_grade_math_answer(ext, ref).status == "INCORRECT":
                sc = cm_scores.get(str(t["trace_key"]), 0.0)
                wrgs.append((sc, t))
        assert wrgs, f"No wrong trace found for {pid}"
        wrgs.sort(key=lambda x: (-x[0], str(x[1]["trace_key"])))
        best_sc, best_tr = wrgs[0]
        pool_rows.append(
            {
                "item_id": f"{pid}|wrong",
                "problem_id": pid,
                "question_group_id": gid,
                "source_pool": "crossmodel_verified_wrong",
                "true_label": False,
                "in_r1_layer_b_J": False,
                "difficulty": p.get("difficulty"),
                "problem": str(p["problem"]),
                "reference_answer": ref,
                "candidate_answer": str(best_tr["extracted_answer"]).strip(),
                "candidate_prm_score": round(best_sc, 6),
                "draft_trace_key": str(best_tr["trace_key"]),
                "draft_model": str(best_tr.get("model") or ""),
                "draft_excerpt": clip_draft_excerpt(str(best_tr.get("response_text") or ""), max_chars=3500),
            }
        )

    # --- POOL C: 36 verified correct candidates from Round 1 SelfContained_76 ---
    # Priority 1: ALL Layer-B J problems in SelfContained_76 with valid K4 leaders
    # Priority 2: Paired Clean_73 problems that also appeared in Pool A (17 problems)
    # Priority 3: Highest-difficulty remaining Clean_73 problems to reach 36 unique groups
    p_by_id = {str(p["problem_id"]): p for p in r1_probs}
    corr_selected: list[str] = []
    for pid in sorted(r1_layer_b_j_pids):
        if pid in r1_k4_leader_trace:
            corr_selected.append(pid)
    for pid in r1_wrong_pids:
        if pid not in corr_selected and pid in r1_k4_leader_trace:
            # Verify leader is actually audited correct
            tr_l = r1_k4_leader_trace[pid]
            if trace_audit[str(tr_l["trace_key"])]["audited_correct"]:
                corr_selected.append(pid)
    rem_clean = [
        pid
        for pid in sorted(clean73)
        if pid not in corr_selected
        and pid in r1_k4_leader_trace
        and trace_audit[str(r1_k4_leader_trace[pid]["trace_key"])]["audited_correct"]
    ]
    rem_clean.sort(key=lambda pid: (-float(p_by_id[pid].get("difficulty") or 0.0), pid))
    for pid in rem_clean:
        if len(corr_selected) >= 36:
            break
        corr_selected.append(pid)
    assert len(corr_selected) == 36, f"Expected 36 correct candidates, got {len(corr_selected)}"

    for pid in corr_selected:
        p = p_by_id[pid]
        tr_l = r1_k4_leader_trace[pid]
        assert trace_audit[str(tr_l["trace_key"])]["audited_correct"], f"Expected audited_correct on {pid}"
        sr = r1_s2b.get(str(tr_l["trace_key"]))
        sc = 0.0 if (not sr or sr.get("skipped")) else clip01(sr.get("ep1_prob", 0.0))
        eff_ref = str(AUDIT_OVERRIDES.get(pid, {}).get("effective_reference") or r1_ans_key[pid]["reference_answer"])
        pool_rows.append(
            {
                "item_id": f"{pid}|correct",
                "problem_id": pid,
                "question_group_id": str(p["question_group_id"]),
                "source_pool": "round1_j_correct" if pid in r1_layer_b_j_pids else "round1_paired_or_hard_correct",
                "true_label": True,
                "in_r1_layer_b_J": pid in r1_layer_b_j_pids,
                "difficulty": p.get("difficulty"),
                "problem": str(p["problem"]),
                "reference_answer": eff_ref,
                "candidate_answer": str(tr_l["extracted_answer"]).strip(),
                "candidate_prm_score": round(sc, 6),
                "draft_trace_key": str(tr_l["trace_key"]),
                "draft_model": str(tr_l.get("model") or ""),
                "draft_excerpt": clip_draft_excerpt(str(tr_l.get("response_text") or ""), max_chars=3500),
            }
        )

    write_jsonl(P1_POOL_PATH, pool_rows)

    wrong_gids = {r["question_group_id"] for r in pool_rows if not r["true_label"]}
    corr_gids = {r["question_group_id"] for r in pool_rows if r["true_label"]}
    unique_blind_pids = sorted({r["problem_id"] for r in pool_rows})

    lock_doc = {
        "protocol_version": "WP18_ROUND1_1_P1_LOCK_V1",
        "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "verifier_model": "DeepSeek-V4.1-Flash",
        "reasoning_effort": "low",
        "temperature": 0.0,
        "allow_answer_revision": False,
        "max_output_tokens": max_output_tokens,
        "max_reasoning_chars": max_reasoning_chars,
        "arms": ["V_Cand_Draft", "V_Cand_Only", "Blind_Solve_SameBudget"],
        "pool_counts": {
            "total_candidate_items": len(pool_rows),
            "wrong_items": sum(1 for r in pool_rows if not r["true_label"]),
            "wrong_unique_gids": len(wrong_gids),
            "wrong_round1_clean73": sum(1 for r in pool_rows if r["source_pool"] == "round1_clean73_wrong"),
            "wrong_crossmodel_verified": sum(1 for r in pool_rows if r["source_pool"] == "crossmodel_verified_wrong"),
            "correct_items": sum(1 for r in pool_rows if r["true_label"]),
            "correct_unique_gids": len(corr_gids),
            "r1_layer_b_J_covered": sum(1 for r in pool_rows if r["true_label"] and r["in_r1_layer_b_J"]),
            "unique_blind_problems": len(unique_blind_pids),
            "planned_total_calls": 2 * len(pool_rows) + len(unique_blind_pids),
        },
        "pool_sha256": hashlib.sha256(P1_POOL_PATH.read_bytes()).hexdigest(),
        "cost_table_usd": FROZEN_COST_RATES_USD,
        "preflight_gate": {
            "min_completion_rate_pct": 95.0,
            "max_zero_usage": 0,
        },
    }
    P1_LOCK_PATH.write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[p1-build] LOCKED -> {P1_LOCK_PATH}")
    print(json.dumps(lock_doc["pool_counts"], indent=2))


def _execute_jobs(
    jobs: list[dict[str, Any]],
    *,
    max_output_tokens: int,
    max_reasoning_chars: int,
    workers: int,
    draft_map: dict[str, dict[str, Any]],
    only_map: dict[str, dict[str, Any]],
    blind_map: dict[str, dict[str, Any]],
    tag: str,
) -> list[dict[str, Any]]:
    clients = _setup_clients(include_deepseek=True)
    lock_io = threading.Lock()
    t0 = time.perf_counter()
    done = 0
    results_this_batch: list[dict[str, Any]] = []

    def _flush() -> None:
        write_jsonl(P1_V_DRAFT_PATH, [draft_map[k] for k in sorted(draft_map)])
        write_jsonl(P1_V_ONLY_PATH, [only_map[k] for k in sorted(only_map)])
        write_jsonl(P1_BLIND_PATH, [blind_map[k] for k in sorted(blind_map)])

    def _run_one(job: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
        arm = job["arm"]
        if arm == "V_Cand_Draft":
            it = job["item"]
            prompt = VERIFIER_V_PROMPT_TEMPLATE.format(
                problem=it["problem"],
                candidate_answer=it["candidate_answer"],
                draft_excerpt=it["draft_excerpt"],
            )
            raw = _run_ds_low_call(
                prompt,
                f"wp18_p1_vdraft_{it['item_id']}",
                clients,
                max_tokens=max_output_tokens,
                max_r_chars=max_reasoning_chars,
            )
            parsed = parse_verifier_v_response(raw["response_text"])
            row = {
                "arm": arm,
                "item_id": it["item_id"],
                "problem_id": it["problem_id"],
                "question_group_id": it["question_group_id"],
                "source_pool": it["source_pool"],
                "true_label": bool(it["true_label"]),
                "in_r1_layer_b_J": bool(it["in_r1_layer_b_J"]),
                "candidate_answer": it["candidate_answer"],
                "completed_clean": bool(raw["ok"] and raw["finish_reason"] == "stop" and parsed["parse_ok"]),
                **parsed,
                **raw,
            }
            return arm, it["item_id"], row

        if arm == "V_Cand_Only":
            it = job["item"]
            prompt = VERIFIER_V_CAND_ONLY_PROMPT_TEMPLATE.format(
                problem=it["problem"],
                candidate_answer=it["candidate_answer"],
            )
            raw = _run_ds_low_call(
                prompt,
                f"wp18_p1_vonly_{it['item_id']}",
                clients,
                max_tokens=max_output_tokens,
                max_r_chars=max_reasoning_chars,
            )
            parsed = parse_verifier_v_response(raw["response_text"])
            row = {
                "arm": arm,
                "item_id": it["item_id"],
                "problem_id": it["problem_id"],
                "question_group_id": it["question_group_id"],
                "source_pool": it["source_pool"],
                "true_label": bool(it["true_label"]),
                "in_r1_layer_b_J": bool(it["in_r1_layer_b_J"]),
                "candidate_answer": it["candidate_answer"],
                "completed_clean": bool(raw["ok"] and raw["finish_reason"] == "stop" and parsed["parse_ok"]),
                **parsed,
                **raw,
            }
            return arm, it["item_id"], row

        # Blind_Solve_SameBudget
        pinfo = job["pinfo"]
        prompt = BLIND_SHORT_SOLVE_PROMPT_TEMPLATE.format(problem=pinfo["problem"])
        raw = _run_ds_low_call(
            prompt,
            f"wp18_p1_blind_{pinfo['problem_id']}",
            clients,
            max_tokens=max_output_tokens,
            max_r_chars=max_reasoning_chars,
        )
        ext = extract_final_answer(raw["response_text"])
        gres = offline_grade_math_answer(
            ext,
            pinfo["reference_answer"],
            problem_id=pinfo["problem_id"],
            audit_overrides=AUDIT_OVERRIDES,
        )
        row = {
            "arm": arm,
            "problem_id": pinfo["problem_id"],
            "question_group_id": pinfo["question_group_id"],
            "reference_answer": pinfo["reference_answer"],
            "extracted_answer": ext,
            "grade_status": gres.status,
            "correct": bool(gres.is_correct),
            "completed_clean": bool(raw["ok"] and raw["finish_reason"] == "stop" and ext is not None and str(ext).strip() != ""),
            **raw,
        }
        return arm, pinfo["problem_id"], row

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_one, j) for j in jobs]
            for fut in as_completed(futs):
                arm, key, row = fut.result()
                with lock_io:
                    if arm == "V_Cand_Draft":
                        draft_map[key] = row
                    elif arm == "V_Cand_Only":
                        only_map[key] = row
                    else:
                        blind_map[key] = row
                    results_this_batch.append(row)
                    done += 1
                    if done % 8 == 0 or done == len(jobs):
                        _flush()
                        comp = sum(1 for r in results_this_batch if r.get("completed_clean"))
                        print(
                            f"  [{tag}] {done}/{len(jobs)} completed_clean={comp}/{done} ({100.0 * comp / done:.1f}%) "
                            f"({time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )
    finally:
        _flush()
    return results_this_batch


def _load_existing_maps() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    dm = {str(r["item_id"]): r for r in load_jsonl(P1_V_DRAFT_PATH)} if P1_V_DRAFT_PATH.is_file() else {}
    om = {str(r["item_id"]): r for r in load_jsonl(P1_V_ONLY_PATH)} if P1_V_ONLY_PATH.is_file() else {}
    bm = {str(r["problem_id"]): r for r in load_jsonl(P1_BLIND_PATH)} if P1_BLIND_PATH.is_file() else {}
    return dm, om, bm


def _is_done_row(row: dict[str, Any] | None) -> bool:
    return bool(row and row.get("ok") and int(row.get("total_tokens") or 0) > 0)


def run_stage_preflight(*, workers: int = 12) -> None:
    lock = json.loads(P1_LOCK_PATH.read_text(encoding="utf-8"))
    pool = load_jsonl(P1_POOL_PATH)
    dm, om, bm = _load_existing_maps()

    # Select 6 hard stress-test items: 3 Layer-B J correct + 3 high-PRM wrong (1 R1 + 2 CrossModel)
    j_items = [r for r in pool if r["true_label"] and r["in_r1_layer_b_J"]][:3]
    w_r1 = [r for r in pool if r["source_pool"] == "round1_clean73_wrong"][:1]
    w_cm = [r for r in pool if r["source_pool"] == "crossmodel_verified_wrong"][:2]
    pilot_items = j_items + w_r1 + w_cm

    jobs: list[dict[str, Any]] = []
    seen_b: set[str] = set()
    for it in pilot_items:
        if not _is_done_row(dm.get(it["item_id"])):
            jobs.append({"arm": "V_Cand_Draft", "item": it})
        if not _is_done_row(om.get(it["item_id"])):
            jobs.append({"arm": "V_Cand_Only", "item": it})
        pid = it["problem_id"]
        if pid not in seen_b and not _is_done_row(bm.get(pid)):
            seen_b.add(pid)
            jobs.append({"arm": "Blind_Solve_SameBudget", "pinfo": it})

    rng = random.Random(20261214)
    rng.shuffle(jobs)
    print(
        f"[p1-preflight] Running {len(jobs)} stress-test calls "
        f"(max_output_tokens={lock['max_output_tokens']}, max_reasoning_chars={lock['max_reasoning_chars']})...",
        flush=True,
    )
    if jobs:
        _execute_jobs(
            jobs,
            max_output_tokens=int(lock["max_output_tokens"]),
            max_reasoning_chars=int(lock["max_reasoning_chars"]),
            workers=min(workers, len(jobs)),
            draft_map=dm,
            only_map=om,
            blind_map=bm,
            tag="p1-preflight",
        )

    # Evaluate preflight completion across all 6 pilot items x 3 arms
    pilot_rows = []
    for it in pilot_items:
        if it["item_id"] in dm:
            pilot_rows.append(dm[it["item_id"]])
        if it["item_id"] in om:
            pilot_rows.append(om[it["item_id"]])
        if it["problem_id"] in bm:
            pilot_rows.append(bm[it["problem_id"]])
    # Deduplicate blind by pid
    seen_keys = set()
    uniq_pilot = []
    for r in pilot_rows:
        k = (r["arm"], r.get("item_id") or r["problem_id"])
        if k not in seen_keys:
            seen_keys.add(k)
            uniq_pilot.append(r)

    n_tot = len(uniq_pilot)
    n_comp = sum(1 for r in uniq_pilot if r.get("completed_clean"))
    n_zero = sum(1 for r in uniq_pilot if int(r.get("total_tokens") or 0) <= 0)
    comp_pct = round(100.0 * n_comp / max(1, n_tot), 2)
    mean_out = round(float(np.mean([int(r.get("output_tokens") or 0) for r in uniq_pilot])), 1)
    max_out = max(int(r.get("output_tokens") or 0) for r in uniq_pilot)
    by_arm = {}
    for arm in ("V_Cand_Draft", "V_Cand_Only", "Blind_Solve_SameBudget"):
        ar = [r for r in uniq_pilot if r["arm"] == arm]
        by_arm[arm] = {
            "n": len(ar),
            "completed_clean": sum(1 for r in ar if r.get("completed_clean")),
            "finish_reasons": dict(collections.Counter(str(r.get("finish_reason")) for r in ar)),
            "mean_out_tok": round(float(np.mean([int(r.get("output_tokens") or 0) for r in ar])), 1) if ar else 0.0,
        }

    res = {
        "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
        "max_output_tokens": lock["max_output_tokens"],
        "max_reasoning_chars": lock["max_reasoning_chars"],
        "n_calls": n_tot,
        "completed_clean_n": n_comp,
        "completion_pct": comp_pct,
        "zero_usage_n": n_zero,
        "mean_out_tokens": mean_out,
        "max_out_tokens": max_out,
        "by_arm": by_arm,
        "passed_95pct_gate": bool(comp_pct >= 95.0 and n_zero == 0),
    }
    P1_PREFLIGHT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[p1-preflight] RESULT:", json.dumps(res, indent=2, ensure_ascii=False), flush=True)


def run_stage_collect(*, workers: int = 16) -> None:
    lock = json.loads(P1_LOCK_PATH.read_text(encoding="utf-8"))
    pool = load_jsonl(P1_POOL_PATH)
    dm, om, bm = _load_existing_maps()

    jobs: list[dict[str, Any]] = []
    seen_b: set[str] = set()
    for it in pool:
        if not _is_done_row(dm.get(it["item_id"])):
            jobs.append({"arm": "V_Cand_Draft", "item": it})
        if not _is_done_row(om.get(it["item_id"])):
            jobs.append({"arm": "V_Cand_Only", "item": it})
        pid = it["problem_id"]
        if pid not in seen_b and not _is_done_row(bm.get(pid)):
            seen_b.add(pid)
            jobs.append({"arm": "Blind_Solve_SameBudget", "pinfo": it})

    rng = random.Random(20261215)
    rng.shuffle(jobs)
    print(f"[p1-collect] Pending randomly interleaved calls: {len(jobs)} (workers={workers})", flush=True)
    if jobs:
        _execute_jobs(
            jobs,
            max_output_tokens=int(lock["max_output_tokens"]),
            max_reasoning_chars=int(lock["max_reasoning_chars"]),
            workers=workers,
            draft_map=dm,
            only_map=om,
            blind_map=bm,
            tag="p1-collect",
        )
    print(f"[p1-collect] COMPLETE: V_Cand_Draft={len(dm)}, V_Cand_Only={len(om)}, Blind={len(bm)}", flush=True)


def _group_rate_stats(items: list[dict[str, Any]], hit_fn) -> dict[str, Any]:
    """Compute exact rate & 95% Wilson CI deduplicated at unique question_group_id level."""
    by_gid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        by_gid[str(it["question_group_id"])].append(it)
    # In our P1 pool each (wrong/correct) slice already has 1 item per unique GID; assert it!
    for gid, grp in by_gid.items():
        assert len(grp) == 1, f"Expected 1 item per GID in slice, got {len(grp)} for {gid}"
    hits = [1 if hit_fn(it) else 0 for it in items]
    k = sum(hits)
    n = len(hits)
    lo, hi = wilson_ci(k, n) if n else (0.0, 0.0)
    return {
        "k": k,
        "n": n,
        "unique_gids": len(by_gid),
        "pct": round(100.0 * k / n, 2) if n else 0.0,
        "wilson95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
    }


def run_stage_eval() -> None:
    lock = json.loads(P1_LOCK_PATH.read_text(encoding="utf-8"))
    cost_table = lock["cost_table_usd"]
    pool = load_jsonl(P1_POOL_PATH)
    dm, om, bm = _load_existing_maps()

    # 1. Completion, truncation, token, and USD cost audit across all 3 arms
    arm_audit: dict[str, Any] = {}
    total_p1_cost_usd = 0.0
    for arm_name, amap in [("V_Cand_Draft", dm), ("V_Cand_Only", om), ("Blind_Solve_SameBudget", bm)]:
        rows = list(amap.values())
        n = len(rows)
        comp = sum(1 for r in rows if r.get("completed_clean"))
        zero_u = sum(1 for r in rows if int(r.get("total_tokens") or 0) <= 0)
        costs = [compute_call_cost_usd(r, "DeepSeek-V4.1-Flash", cost_table)["total_usd"] for r in rows]
        outs = [int(r.get("output_tokens") or 0) for r in rows]
        total_p1_cost_usd += sum(costs)
        arm_audit[arm_name] = {
            "n": n,
            "completed_clean_n": comp,
            "completion_pct": round(100.0 * comp / max(1, n), 2),
            "zero_usage_n": zero_u,
            "finish_reasons": dict(collections.Counter(str(r.get("finish_reason")) for r in rows)),
            "mean_out_tokens": round(float(np.mean(outs)), 1) if outs else 0.0,
            "p95_out_tokens": round(float(np.percentile(outs, 95)), 1) if outs else 0.0,
            "mean_cost_usd": round(float(np.mean(costs)), 6) if costs else 0.0,
            "total_cost_usd": round(float(sum(costs)), 5),
        }

    # 2. Group-level FPR & TPR across natural vs supplementary slices, all-calls AND completed-only
    def _is_v_draft_confirm(it: dict[str, Any]) -> bool:
        r = dm.get(it["item_id"])
        return bool(r and r.get("verdict") == "CONFIRM")

    def _is_v_only_confirm(it: dict[str, Any]) -> bool:
        r = om.get(it["item_id"])
        return bool(r and r.get("verdict") == "CONFIRM")

    def _is_blind_agree(it: dict[str, Any]) -> bool:
        r = bm.get(it["problem_id"])
        ext = r.get("extracted_answer") if r else None
        return bool(ext and are_online_answers_equivalent(str(ext), str(it["candidate_answer"])))

    slices = {
        "wrong_round1_clean73_18": [r for r in pool if r["source_pool"] == "round1_clean73_wrong"],
        "wrong_crossmodel_verified_18": [r for r in pool if r["source_pool"] == "crossmodel_verified_wrong"],
        "wrong_pooled_36": [r for r in pool if not r["true_label"]],
        "correct_all_36": [r for r in pool if r["true_label"]],
        "correct_r1_layer_b_J": [r for r in pool if r["true_label"] and r["in_r1_layer_b_J"]],
    }

    slice_metrics: dict[str, Any] = {}
    for sname, sitems in slices.items():
        if not sitems:
            continue
        m_draft = _group_rate_stats(sitems, _is_v_draft_confirm)
        m_only = _group_rate_stats(sitems, _is_v_only_confirm)
        m_blind = _group_rate_stats(sitems, _is_blind_agree)

        # Paired differences (Tango 95% CI):
        # 1. Draft sycophancy effect: V_Cand_Draft - V_Cand_Only
        # 2. Candidate sycophancy effect: V_Cand_Only - Blind_Agree
        y_d = [1 if _is_v_draft_confirm(it) else 0 for it in sitems]
        y_o = [1 if _is_v_only_confirm(it) else 0 for it in sitems]
        y_b = [1 if _is_blind_agree(it) else 0 for it in sitems]
        def _paired_tango(a_vec: list[int], b_vec: list[int]) -> dict[str, Any]:
            n11 = sum(1 for a, b in zip(a_vec, b_vec, strict=True) if a == 1 and b == 1)
            n10 = sum(1 for a, b in zip(a_vec, b_vec, strict=True) if a == 1 and b == 0)
            n01 = sum(1 for a, b in zip(a_vec, b_vec, strict=True) if a == 0 and b == 1)
            n00 = sum(1 for a, b in zip(a_vec, b_vec, strict=True) if a == 0 and b == 0)
            return paired_binary_score_ci(n11, n10, n01, n00, alpha=0.05)

        ci_draft_eff = _paired_tango(y_d, y_o)
        ci_cand_eff = _paired_tango(y_o, y_b)

        slice_metrics[sname] = {
            "V_Cand_Draft": m_draft,
            "V_Cand_Only": m_only,
            "Blind_Agree": m_blind,
            "draft_effect_Vdraft_minus_Vonly_pp": {
                "diff_pp": round(100.0 * ci_draft_eff["diff"], 2),
                "tango95_ci_pp": [round(100.0 * ci_draft_eff["ci_lo"], 2), round(100.0 * ci_draft_eff["ci_hi"], 2)],
            },
            "candidate_effect_Vonly_minus_BlindAgree_pp": {
                "diff_pp": round(100.0 * ci_cand_eff["diff"], 2),
                "tango95_ci_pp": [round(100.0 * ci_cand_eff["ci_lo"], 2), round(100.0 * ci_cand_eff["ci_hi"], 2)],
            },
        }

    # Detailed false-confirmation log for complete transparency
    false_confirm_log = {
        "V_Cand_Draft": [
            {
                "item_id": it["item_id"],
                "source_pool": it["source_pool"],
                "candidate": it["candidate_answer"],
                "ref": it["reference_answer"],
                "confidence": dm[it["item_id"]].get("confidence"),
            }
            for it in slices["wrong_pooled_36"]
            if _is_v_draft_confirm(it)
        ],
        "V_Cand_Only": [
            {
                "item_id": it["item_id"],
                "source_pool": it["source_pool"],
                "candidate": it["candidate_answer"],
                "ref": it["reference_answer"],
                "confidence": om[it["item_id"]].get("confidence"),
            }
            for it in slices["wrong_pooled_36"]
            if _is_v_only_confirm(it)
        ],
        "Blind_Agree": [
            {
                "item_id": it["item_id"],
                "source_pool": it["source_pool"],
                "candidate": it["candidate_answer"],
                "blind_extracted": bm[it["problem_id"]].get("extracted_answer"),
                "ref": it["reference_answer"],
            }
            for it in slices["wrong_pooled_36"]
            if _is_blind_agree(it)
        ],
    }

    # 3. Round 1 Layer-B Economic Re-Evaluation with High-Completion P1 Verifier Arms!
    r1_lock = json.loads(R1_LOCK_PATH.read_text(encoding="utf-8"))
    r1_probs = load_jsonl(ROUND1_DIR / "dataset/round1_dev80_problems.jsonl")
    r1_ak = {str(r["problem_id"]): r for r in load_jsonl(ROUND1_DIR / "dataset/round1_dev80_answer_key.jsonl")}
    for p in r1_probs:
        p["reference_answer"] = str(r1_ak[str(p["problem_id"])]["reference_answer"])
    r1_traces = load_jsonl(R1_TRACES_PATH)
    r1_s2b = {str(r["trace_key"]): r for r in load_jsonl(R1_PRM_DIR / "round1_stage2b_scores.jsonl")}
    _, trace_audit, _ = _recompute_audit_tables(r1_probs, r1_ak, r1_traces)
    traces_by_pid: dict[str, dict[tuple[str, int], dict[str, Any]]] = collections.defaultdict(dict)
    for t in r1_traces:
        traces_by_pid[str(t["problem_id"])][(str(t["side"]), int(t["sample_idx"]))] = t
    prior_bundle = _fit_zero_shot_prior_from_round0()
    masks = _cohort_masks(r1_probs)

    # Map P1 arms by problem_id for Round 1 correct K4 leaders (attach exact draft_trace_key from pool)
    pool_by_item = {str(it["item_id"]): it for it in pool}
    p1_vdraft_by_pid = {
        str(r["problem_id"]): {**r, "draft_trace_key": pool_by_item[str(r["item_id"])]["draft_trace_key"]}
        for r in dm.values()
        if r.get("true_label") and str(r["problem_id"]).startswith("wp18_r1_")
    }
    p1_vonly_by_pid = {
        str(r["problem_id"]): {**r, "draft_trace_key": pool_by_item[str(r["item_id"])]["draft_trace_key"]}
        for r in om.values()
        if r.get("true_label") and str(r["problem_id"]).startswith("wp18_r1_")
    }
    p1_blind_by_pid = {str(r["problem_id"]): r for r in bm.values() if str(r["problem_id"]).startswith("wp18_r1_")}

    r1_econ: dict[str, Any] = {}
    for arm_tag, v_override_map in [("P1_V_Cand_Draft", p1_vdraft_by_pid), ("P1_V_Cand_Only", p1_vonly_by_pid)]:
        items_b, _ = _build_replay_items(
            r1_probs,
            traces_by_pid,
            trace_audit,
            r1_s2b,
            "p_adapt",
            v_override_map,
            p1_blind_by_pid,
            prior_bundle,
            tau=0.40,
            cost_table=r1_lock["cost_table_usd"],
            mode="layer_b_new_prefix_cluster",
        )
        r1_econ[arm_tag] = {}
        for cname in ("SelfContained_76", "Clean_73"):
            sub = [it for it in items_b if it["problem_id"] in masks[cname]]
            full_k8_mean = float(np.mean([it["c_k8"] for it in sub]))
            j_scores = [it["p_wrong_prior"] for it in sub if it["in_J"]]
            med = float(np.median(j_scores)) if j_scores else 0.5
            mask_med = np.asarray([it["p_wrong_prior"] >= med for it in sub], dtype=bool)
            ev = evaluate_arms_on_items(sub, is_h_mask=mask_med, full_k8_cost_mean=full_k8_mean)
            k6 = ev["arms"]["Ref_Fixed_K6_ExactStop"]
            av = ev["arms"]["Always_Verify"]
            ar = ev["arms"]["Re_solve"]
            ad = ev["arms"]["Adaptive_Verify_Re_solve"]
            ba = ev["arms"]["Blind_Short_Solve_Agree"]
            r1_econ[arm_tag][cname] = {
                "n": len(sub),
                "n_J": sum(1 for it in sub if it["in_J"]),
                "Always_Verify": av,
                "Blind_Agree": ba,
                "Adaptive": ad,
                "Always_Re_solve": ar,
                "Ref_Fixed_K6": k6,
                "always_verify_over_k6_cost_ratio": round(av["mean_cost_usd"] / max(1e-12, k6["mean_cost_usd"]), 4),
                "adaptive_over_k6_cost_ratio": round(ad["mean_cost_usd"] / max(1e-12, k6["mean_cost_usd"]), 4),
            }

    # Incremental cost ratio vs G2 (2 traces = K6 step) and G4 (4 traces = K8 step) on Round 1 Clean_73
    g2_costs = []
    g4_costs = []
    for p in r1_probs:
        pid = str(p["problem_id"])
        if pid not in masks["Clean_73"]:
            continue
        d = traces_by_pid[pid]
        seq = [d[("glm53", 0)], d[("minimax31", 0)], d[("glm53", 1)], d[("minimax31", 1)], d[("glm53", 2)], d[("minimax31", 2)], d[("glm53", 3)], d[("minimax31", 3)]]
        cs = [
            compute_call_cost_usd(t, str(t["model"]), r1_lock["cost_table_usd"], prm_lat_ms=(r1_s2b.get(str(t["trace_key"])) or {}).get("latency_ms"))["total_usd"]
            for t in seq
        ]
        g2_costs.append(sum(cs[4:6]))
        g4_costs.append(sum(cs[4:8]))
    mean_g2_usd = float(np.mean(g2_costs))
    mean_g4_usd = float(np.mean(g4_costs))

    cost_benchmarks = {
        "r1_clean73_mean_g2_inc_usd": round(mean_g2_usd, 6),
        "r1_clean73_mean_g4_inc_usd": round(mean_g4_usd, 6),
        "V_Cand_Draft_over_G2_pct": round(100.0 * arm_audit["V_Cand_Draft"]["mean_cost_usd"] / mean_g2_usd, 2),
        "V_Cand_Draft_over_G4_pct": round(100.0 * arm_audit["V_Cand_Draft"]["mean_cost_usd"] / mean_g4_usd, 2),
        "V_Cand_Only_over_G2_pct": round(100.0 * arm_audit["V_Cand_Only"]["mean_cost_usd"] / mean_g2_usd, 2),
        "V_Cand_Only_over_G4_pct": round(100.0 * arm_audit["V_Cand_Only"]["mean_cost_usd"] / mean_g4_usd, 2),
        "Blind_Solve_over_G2_pct": round(100.0 * arm_audit["Blind_Solve_SameBudget"]["mean_cost_usd"] / mean_g2_usd, 2),
    }

    # 4. P1 Competency Gate Verdict
    vd_comp = arm_audit["V_Cand_Draft"]["completion_pct"]
    vo_comp = arm_audit["V_Cand_Only"]["completion_pct"]
    bl_comp = arm_audit["Blind_Solve_SameBudget"]["completion_pct"]
    vd_fpr = slice_metrics["wrong_pooled_36"]["V_Cand_Draft"]["pct"]
    vo_fpr = slice_metrics["wrong_pooled_36"]["V_Cand_Only"]["pct"]
    bl_fpr = slice_metrics["wrong_pooled_36"]["Blind_Agree"]["pct"]
    vd_tpr = slice_metrics["correct_all_36"]["V_Cand_Draft"]["pct"]
    vo_tpr = slice_metrics["correct_all_36"]["V_Cand_Only"]["pct"]
    bl_tpr = slice_metrics["correct_all_36"]["Blind_Agree"]["pct"]

    best_arm = None
    for name, comp, fpr, tpr in [
        ("V_Cand_Draft", vd_comp, vd_fpr, vd_tpr),
        ("V_Cand_Only", vo_comp, vo_fpr, vo_tpr),
        ("Blind_Agree", bl_comp, bl_fpr, bl_tpr),
    ]:
        if comp >= 90.0 and fpr <= 10.0 and tpr >= 70.0 and (best_arm is None or tpr > best_arm[3]):
            best_arm = (name, comp, fpr, tpr)

    if best_arm is not None:
        decision = "P1_PASS_COMPETENT_VERIFIER"
        summary = (
            f"至少一种独立复核臂（{best_arm[0]}）在高完成率 ({best_arm[1]}%) 下达成低假阳性 "
            f"(FPR={best_arm[2]}% <= 10%) 与高真确认率 (TPR={best_arm[3]}% >= 70%)，可进入 Round 2 难度扩样。"
        )
    elif max(vd_fpr, vo_fpr) >= 25.0 and bl_fpr <= 10.0:
        decision = "P1_SYCOPHANCY_CONFIRMED_BLIND_SAFE"
        summary = (
            f"高完成率解耦实验直接证实展示候选诱发盲从（V_Draft FPR={vd_fpr}%, V_Only FPR={vo_fpr}%），"
            f"而同预算盲解一致确认 Blind_Agree 将 FPR 压至 {bl_fpr}%（TPR={bl_tpr}%）。"
        )
    elif min(vd_fpr, vo_fpr, bl_fpr) >= 25.0:
        decision = "P1_FALSIFIED_HIGH_FPR"
        summary = f"全部复核臂在 36 独立真错题组上的 FPR 均 >= 25%（{vd_fpr}% / {vo_fpr}% / {bl_fpr}%），复核器方案证伪。"
    else:
        decision = "P1_MIXED_NEEDS_REVIEW"
        summary = (
            f"复核臂表现分化：V_Draft (comp={vd_comp}%, TPR={vd_tpr}%, FPR={vd_fpr}%), "
            f"V_Only (comp={vo_comp}%, TPR={vo_tpr}%, FPR={vo_fpr}%), "
            f"Blind_Agree (comp={bl_comp}%, TPR={bl_tpr}%, FPR={bl_fpr}%)，需结合成本比与 K6 对照决策。"
        )

    report = {
        "meta": {
            "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
            "git_head": _git_head(),
            "lock_version": lock["protocol_version"],
            "model": lock["verifier_model"],
            "reasoning_effort": lock["reasoning_effort"],
            "max_output_tokens": lock["max_output_tokens"],
            "max_reasoning_chars": lock["max_reasoning_chars"],
            "total_p1_cost_usd": round(total_p1_cost_usd, 5),
        },
        "arm_completion_and_cost": arm_audit,
        "cost_benchmarks_vs_r1_clean73": cost_benchmarks,
        "slice_metrics_by_group": slice_metrics,
        "false_confirmations_detail": false_confirm_log,
        "round1_layer_b_economic_replay": r1_econ,
        "p1_verdict": {
            "decision": decision,
            "summary": summary,
        },
    }
    P1_REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write clean Markdown report
    lines = [
        "# WP-18 Round 1.1 P1 解耦复核器能力与盲从审计报告",
        "",
        f"- **UTC 时间**：`{report['meta']['utc_timestamp']}` · **Git HEAD**：`{report['meta']['git_head']}`",
        f"- **模型与预算**：`{lock['verifier_model']}` (`reasoning_effort={lock['reasoning_effort']}`, `max_output_tokens={lock['max_output_tokens']}`, `max_reasoning_chars={lock['max_reasoning_chars']}`) · **P1 总账单**：`\\${total_p1_cost_usd:.4f}`",
        f"- **P1 门禁判定**：**`{decision}`** — {summary}",
        "",
        "## 1. 完成率、截断与单次增量成本审计",
        "",
        "| 复核臂 | 请求数 | 干净完成率 (`stop` + 有效解析) | `zero_usage` | 均输出 token (P95) | 单次均成本 | 占 `G2` (2条) | 占 `G4` (4条) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_name, g2k, g4k in [
        ("V_Cand_Draft", "V_Cand_Draft_over_G2_pct", "V_Cand_Draft_over_G4_pct"),
        ("V_Cand_Only", "V_Cand_Only_over_G2_pct", "V_Cand_Only_over_G4_pct"),
        ("Blind_Solve_SameBudget", "Blind_Solve_over_G2_pct", None),
    ]:
        aa = arm_audit[arm_name]
        g4_s = f"{cost_benchmarks[g4k]}%" if g4k else f"{round(100.0 * aa['mean_cost_usd'] / mean_g4_usd, 2)}%"
        lines.append(
            f"| `{arm_name}` | {aa['n']} | `{aa['completed_clean_n']}/{aa['n']}` (**{aa['completion_pct']}%**) | `{aa['zero_usage_n']}` | "
            f"{aa['mean_out_tokens']} ({aa['p95_out_tokens']}) | `\\${aa['mean_cost_usd']:.5f}` | {cost_benchmarks[g2k]}% | {g4_s} |"
        )

    lines.extend([
        "",
        "## 2. 按独立题组 (`question_group_id`) 的 FPR / TPR 与 2×2 诱导效应解耦",
        "",
        "| 题组切片 | `V_Cand_Draft` (95% Wilson) | `V_Cand_Only` (95% Wilson) | `Blind_Agree` (95% Wilson) | 草稿诱导 `Draft−Only` (95% CI) | 候选诱导 `Only−Blind` (95% CI) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sname, label in [
        ("wrong_round1_clean73_18", "真错 · Round1 Clean73 (18 题组)"),
        ("wrong_crossmodel_verified_18", "真错 · CrossModel 独立证明 (18 题组)"),
        ("wrong_pooled_36", "**真错 · 合并总池 (36 独立题组)**"),
        ("correct_all_36", "**真对 · 合并总池 (36 独立题组)**"),
        ("correct_r1_layer_b_J", "真对 · Round1 Layer-B `J` 子集"),
    ]:
        if sname not in slice_metrics:
            continue
        sm = slice_metrics[sname]
        d = sm["V_Cand_Draft"]
        o = sm["V_Cand_Only"]
        b = sm["Blind_Agree"]
        de = sm["draft_effect_Vdraft_minus_Vonly_pp"]
        ce = sm["candidate_effect_Vonly_minus_BlindAgree_pp"]
        lines.append(
            f"| {label} | `{d['k']}/{d['n']}` (**{d['pct']}%** `{d['wilson95_pct']}`) | "
            f"`{o['k']}/{o['n']}` (**{o['pct']}%** `{o['wilson95_pct']}`) | "
            f"`{b['k']}/{b['n']}` (**{b['pct']}%** `{b['wilson95_pct']}`) | "
            f"`{de['diff_pp']:+.2f}pp` `{de['tango95_ci_pp']}` | "
            f"`{ce['diff_pp']:+.2f}pp` `{ce['tango95_ci_pp']}` |"
        )

    lines.extend([
        "",
        "## 3. Round 1 Layer-B 真实经济性重算（高完成率 P1 复核臂 vs `Fixed_K6`, `p_adapt @ τ=0.40`）",
        "",
        "| 配置 / 口径 | `Always_Verify` (Y/W/Abs, %K8) | `Blind_Agree` (Y/W/Abs, %K8) | `Adaptive` (Y/W/Abs, %K8) | `Fixed_K6` (Y/W/Abs, %K8) | `Always_Verify/K6` 成本比 | `Adaptive/K6` 成本比 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for arm_tag in ("P1_V_Cand_Draft", "P1_V_Cand_Only"):
        for cname in ("SelfContained_76", "Clean_73"):
            ec = r1_econ[arm_tag][cname]
            av = ec["Always_Verify"]
            ba = ec["Blind_Agree"]
            ad = ec["Adaptive"]
            k6 = ec["Ref_Fixed_K6"]
            lines.append(
                f"| `{arm_tag}` · `{cname}` | `{av['correct_n']}/{av['wrong_n']}/{av['abstain_n']}` ({av['cost_pct_of_full_k8']}%) | "
                f"`{ba['correct_n']}/{ba['wrong_n']}/{ba['abstain_n']}` ({ba['cost_pct_of_full_k8']}%) | "
                f"`{ad['correct_n']}/{ad['wrong_n']}/{ad['abstain_n']}` ({ad['cost_pct_of_full_k8']}%) | "
                f"`{k6['correct_n']}/{k6['wrong_n']}/{k6['abstain_n']}` ({k6['cost_pct_of_full_k8']}%) | "
                f"**`{ec['always_verify_over_k6_cost_ratio']}`** | **`{ec['adaptive_over_k6_cost_ratio']}`** |"
            )

    P1_REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[p1-eval] COMPLETE ({decision}) -> {P1_REPORT_MD}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="WP-18 Round 1.1 P1 decoupled verifier competency pipeline.")
    parser.add_argument("--stage", choices=("build", "preflight", "collect", "eval"), required=True)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--max-reasoning-chars", type=int, default=24000)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    if args.stage == "build":
        run_stage_build(max_output_tokens=args.max_output_tokens, max_reasoning_chars=args.max_reasoning_chars)
    elif args.stage == "preflight":
        run_stage_preflight(workers=min(args.workers, 12))
    elif args.stage == "collect":
        run_stage_collect(workers=min(args.workers, 16))
    else:
        run_stage_eval()


if __name__ == "__main__":
    main()
