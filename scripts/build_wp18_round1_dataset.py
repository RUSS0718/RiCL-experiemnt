"""WP-18 §18.0 Dataset Deduplication, Stratified Dev-80 Sampling, and Protocol Lock.

Strictly offline (0 API / 0 GPU). Builds a zero-overlap 80-problem stratified development
dataset from local Omni-MATH after excluding ALL WP-16 (1,109), WP-17 Stage 2 (1,300,
read-only problem/GID only), and legacy pilot/fine-tuning pools (incl. track3-hard310),
including 5-gram accelerated >=0.97 cross-partition near-duplicate filtering.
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
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.datasets.hard310 import is_near_duplicate
from ricl_experiment.datasets.manifest import normalize_problem, problem_fingerprint
from scripts.run_pact_wp16_suite import SOURCE_COHORTS, _git_head, _load_problem_texts_and_fps
from scripts.wp17_common import (
    OMNI_SNAPSHOT_PATH,
    WP17_OUT_ROOT,
    assert_not_frozen200_write,
    load_all_diagnostic_cohorts,
    load_jsonl,
    sha256_file,
    write_jsonl,
)
from scripts.wp18_core import WP18_OUT_ROOT

ROUND1_DIR = WP18_OUT_ROOT / "round1"
DATASET_DIR = ROUND1_DIR / "dataset"
LEGACY_DATA_DIR = Path(r"D:\project\RiCL_experiment\data")
STAGE2_DATA_DIR = WP17_OUT_ROOT / "stage2_datasets"
LORA_WEIGHTS_PATH = REPO_ROOT / "results" / "wodag_v2_checkpoints" / "lora_full310_ep1" / "adapter_model.safetensors"

ROUND1_QUOTAS: dict[str, int] = {
    "<4.5": 24,
    "4.5-5.5": 36,
    "5.5-6.5": 8,
    ">=6.5": 12,
}

VERIFIER_V_PROMPT_TEMPLATE = (
    "You are an independent mathematical auditor. A candidate final answer and one draft solution excerpt are provided below.\n"
    "WARNING: Draft solutions frequently contain subtle arithmetic, algebraic, casework, or boundary errors. "
    "Do NOT blindly trust or rationalize the candidate answer.\n"
    "Task:\n"
    "1. Independently audit the candidate answer by checking key steps, testing special/boundary cases, or searching for a counterexample.\n"
    "2. Do NOT propose or revise to a different answer. You may ONLY CONFIRM (if strictly verified with high certainty) "
    "or REJECT (if flawed, incomplete, or uncertain).\n"
    "3. End your response with EXACTLY one final line in the format:\n"
    "CONFIDENCE=<0.00 to 1.00> VERDICT=<CONFIRM or REJECT>\n\n"
    "Problem:\n{problem}\n\n"
    "Candidate Answer:\n{candidate_answer}\n\n"
    "Draft Reasoning Excerpt:\n{draft_excerpt}"
)

BLIND_SHORT_SOLVE_PROMPT_TEMPLATE = (
    "Solve the following math problem concisely and accurately. Put your final answer inside \\boxed{{}}.\n\n"
    "Problem:\n{problem}"
)

FROZEN_COST_RATES_USD: dict[str, Any] = {
    "models_per_1m_tokens": {
        "GLM-5.3-Flash": {"input": 0.12, "output": 0.42},
        "MiniMax-M3.1-Flash": {"input": 0.15, "output": 0.60},
        "DeepSeek-V4.1-Flash": {"input": 0.30, "output": 1.20},
    },
    "prm_gpu_usd_per_hour": 0.80,
    "prm_gpu_usd_per_second": 0.80 / 3600.0,
    "notes": "Unified frozen billing schedule (track1.py public USD rates + $0.80/h GPU reference rate).",
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _difficulty_band(diff: float) -> str:
    if diff < 4.5:
        return "<4.5"
    if diff < 5.5:
        return "4.5-5.5"
    if diff < 6.5:
        return "5.5-6.5"
    return ">=6.5"


def _build_full_blocklist() -> dict[str, Any]:
    """Collect ALL historical GIDs, fingerprints, and normalized texts for exact & >=0.97 near-dup screening."""
    cohorts = load_all_diagnostic_cohorts()
    texts_by_cohort, fps_by_cohort, _ = _load_problem_texts_and_fps()

    used_gids: set[str] = set()
    used_fps: set[str] = set()
    block_norms: dict[str, str] = {}  # fp -> norm text

    for cname in SOURCE_COHORTS:
        ds = cohorts[cname]
        for pid in ds["pids"]:
            used_gids.add(str(ds["fam_a"][pid][0]["question_group_id"]))
        for pid, fp in fps_by_cohort.get(cname, {}).items():
            used_fps.add(fp)
            raw_t = texts_by_cohort.get(cname, {}).get(pid, "")
            if raw_t:
                block_norms[fp] = normalize_problem(raw_t)

    stage2_counts: dict[str, int] = {}
    if STAGE2_DATA_DIR.is_dir():
        for pfile in sorted(STAGE2_DATA_DIR.glob("*/problems.jsonl")):
            rows = load_jsonl(pfile)
            stage2_counts[pfile.parent.name] = len(rows)
            for r in rows:
                gid = str(r.get("question_group_id") or "").strip()
                if gid:
                    used_gids.add(gid)
                txt = str(r.get("problem") or r.get("question") or "").strip()
                if txt:
                    norm = normalize_problem(txt)
                    fp = problem_fingerprint(norm)
                    used_fps.add(fp)
                    block_norms[fp] = norm

    legacy_counts: dict[str, int] = {}
    for dname in ("track1-dev30", "track1-dev30-v2", "track2-frozen200", "track3-hard310", "track3-pilot50-hard", "track3-pilot80"):
        pfile = LEGACY_DATA_DIR / dname / "problems.jsonl"
        if pfile.is_file():
            rows = load_jsonl(pfile)
            legacy_counts[dname] = len(rows)
            for r in rows:
                gid = str(r.get("question_group_id") or "").strip()
                if gid:
                    used_gids.add(gid)
                txt = str(r.get("problem") or r.get("question") or "").strip()
                if txt:
                    norm = normalize_problem(txt)
                    fp = problem_fingerprint(norm)
                    used_fps.add(fp)
                    block_norms[fp] = norm

    return {
        "used_gids": used_gids,
        "used_fps": used_fps,
        "block_norms": block_norms,
        "stage2_counts": stage2_counts,
        "legacy_counts": legacy_counts,
    }


def _build_5gram_index(norm_list: list[str]) -> dict[str, list[int]]:
    idx: dict[str, list[int]] = collections.defaultdict(list)
    for pos, norm in enumerate(norm_list):
        if len(norm) < 15:
            continue
        grams = {norm[i : i + 5] for i in range(max(0, len(norm) - 4))}
        for g in list(grams)[::3]:
            idx[g].append(pos)
    return idx


def _has_near_dup_against_index(
    norm: str,
    ref_norms: list[str],
    gram_index: dict[str, list[int]],
    *,
    threshold: float = 0.97,
) -> bool:
    if len(norm) < 15:
        return False
    grams = {norm[i : i + 5] for i in range(max(0, len(norm) - 4))}
    cand_hits: collections.Counter[int] = collections.Counter()
    for g in list(grams)[::3]:
        for ref_i in gram_index.get(g, ()):
            cand_hits[ref_i] += 1
    min_hits = max(1, int(0.45 * (len(grams) / 3.0)))
    len_a = len(norm)
    for ref_i, hits in cand_hits.items():
        if hits < min_hits:
            continue
        ref_n = ref_norms[ref_i]
        lo, hi = min(len_a, len(ref_n)), max(len_a, len(ref_n))
        if lo / max(1, hi) < threshold:
            continue
        if is_near_duplicate(norm, ref_n, threshold):
            return True
    return False


def build_round1_dataset_and_lock(
    *,
    prm_gpu_name: str = "NVIDIA GeForce RTX 4080 SUPER (vGPU-32GB)",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build deduplicated Round 1 80-problem set, Round 2 reserve list, and frozen protocol lock."""
    assert_not_frozen200_write(ROUND1_DIR)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = ROUND1_DIR / "wp18_round1_protocol_lock.json"
    if lock_path.is_file() and not overwrite:
        return json.loads(lock_path.read_text(encoding="utf-8"))

    blk = _build_full_blocklist()
    used_gids: set[str] = blk["used_gids"]
    used_fps: set[str] = blk["used_fps"]
    block_norm_list = list(blk["block_norms"].values())
    block_gram_idx = _build_5gram_index(block_norm_list)

    snap = json.loads(OMNI_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    recs = snap.get("records", [])
    bad_ans = ("yes", "no", "true", "false", "proven", "none", "impossible", "n/a", "inf", "infinity")

    seen_fps = set(used_fps)
    seen_gids = set(used_gids)
    candidates_by_band: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    near_dup_dropped_cross = 0
    near_dup_dropped_intra = 0
    accepted_norms: list[str] = []
    accepted_gram_idx: dict[str, list[int]] = collections.defaultdict(list)

    for rec in recs:
        q = str(rec.get("problem") or "").strip()
        ans = str(rec.get("answer") if rec.get("answer") is not None else "").strip()
        gid = str(rec.get("question_group_id") or "").strip()
        if not q or not ans or len(ans) > 25:
            continue
        alow = ans.lower()
        if alow in bad_ans or re.search(r"\b(yes|no|true|false|proven|none|impossible)\b", alow):
            continue
        if not any(ch.isdigit() for ch in ans):
            continue
        qlow = q.lower()
        if any(tok in qlow[:120] for tok in ("prove", "show that")):
            continue
        if any(tok in qlow for tok in ("\\includegraphics", "http://", "https://", "<img")):
            continue
        norm = normalize_problem(q)
        if len(norm) < 25:
            continue
        fp = problem_fingerprint(norm)
        if fp in seen_fps or (gid and gid in seen_gids):
            continue
        if _has_near_dup_against_index(norm, block_norm_list, block_gram_idx, threshold=0.97):
            near_dup_dropped_cross += 1
            continue
        if _has_near_dup_against_index(norm, accepted_norms, accepted_gram_idx, threshold=0.97):
            near_dup_dropped_intra += 1
            continue

        seen_fps.add(fp)
        if gid:
            seen_gids.add(gid)
        pos_new = len(accepted_norms)
        accepted_norms.append(norm)
        grams = {norm[i : i + 5] for i in range(max(0, len(norm) - 4))}
        for g in list(grams)[::3]:
            accepted_gram_idx[g].append(pos_new)

        diff = float(rec.get("difficulty") or 0.0)
        band = _difficulty_band(diff)
        candidates_by_band[band].append(
            {
                "question_group_id": gid or f"omni_fp:{fp[:16]}",
                "problem": q,
                "reference_answer": ans,
                "difficulty": diff,
                "difficulty_band": band,
                "domain": rec.get("domain"),
                "source": "omni_math",
                "fingerprint": fp,
            }
        )

    r1_selected: list[dict[str, Any]] = []
    r2_reserve_by_band: dict[str, list[dict[str, Any]]] = {}
    band_available: dict[str, int] = {}

    for band, quota in ROUND1_QUOTAS.items():
        pool = sorted(
            candidates_by_band[band],
            key=lambda r: hashlib.sha256(f"{r['question_group_id']}|WP18_R1_DEV80".encode()).hexdigest(),
        )
        band_available[band] = len(pool)
        if len(pool) < quota:
            raise RuntimeError(f"Insufficient candidates in band {band}: {len(pool)} < {quota}")
        r1_selected.extend(pool[:quota])
        r2_reserve_by_band[band] = pool[quota:]

    # Deterministic inter-band order for problem_id assignment
    r1_selected.sort(
        key=lambda r: hashlib.sha256(f"{r['question_group_id']}|WP18_R1_ORDER".encode()).hexdigest()
    )

    prob_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(r1_selected, start=1):
        pid = f"wp18_r1_omni__{idx:04d}"
        prob_rows.append(
            {
                "problem_id": pid,
                "question_group_id": rec["question_group_id"],
                "source": rec["source"],
                "difficulty": rec["difficulty"],
                "difficulty_band": rec["difficulty_band"],
                "difficulty_tag": f"omni_{rec['difficulty_band']}",
                "split": "wp18_round1_dev80",
                "problem": rec["problem"],
                "fingerprint": rec["fingerprint"],
            }
        )
        key_rows.append(
            {
                "problem_id": pid,
                "question_group_id": rec["question_group_id"],
                "reference_answer": rec["reference_answer"],
            }
        )

    # Reserve 320 disjoint problems for Round 2 (same proportions: 96, 144, 32, 48)
    r2_quotas = {"<4.5": 96, "4.5-5.5": 144, "5.5-6.5": 32, ">=6.5": 48}
    r2_reserve_ids: list[dict[str, Any]] = []
    for band, q2 in r2_quotas.items():
        take = r2_reserve_by_band[band][:q2]
        for rec in take:
            r2_reserve_ids.append(
                {
                    "question_group_id": rec["question_group_id"],
                    "difficulty_band": band,
                    "difficulty": rec["difficulty"],
                    "fingerprint": rec["fingerprint"],
                }
            )

    probs_path = DATASET_DIR / "round1_dev80_problems.jsonl"
    keys_path = DATASET_DIR / "round1_dev80_answer_key.jsonl"
    r2_res_path = DATASET_DIR / "round2_reserve320_ids.json"
    dedup_path = DATASET_DIR / "wp18_round1_dedup_audit.json"

    write_jsonl(probs_path, prob_rows)
    write_jsonl(keys_path, key_rows)
    r2_res_path.write_text(
        json.dumps({"n_reserved": len(r2_reserve_ids), "quotas": r2_quotas, "items": r2_reserve_ids}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Self-verify zero overlap of R1 with blocklist and R2 reserve
    r1_gids = {r["question_group_id"] for r in prob_rows}
    r1_fps = {r["fingerprint"] for r in prob_rows}
    r2_gids = {r["question_group_id"] for r in r2_reserve_ids}
    assert len(r1_gids) == 80 and len(r1_fps) == 80
    assert len(r1_gids & used_gids) == 0 and len(r1_fps & used_fps) == 0
    assert len(r1_gids & r2_gids) == 0

    dedup_audit = {
        "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
        "blocklist_unique_gids": len(used_gids),
        "blocklist_unique_fps": len(used_fps),
        "blocklist_texts_screened_for_097": len(block_norm_list),
        "near_dup_097_dropped_cross_partition": near_dup_dropped_cross,
        "near_dup_097_dropped_intra_pool": near_dup_dropped_intra,
        "clean_disjoint_available_by_band": band_available,
        "clean_disjoint_available_total": sum(band_available.values()),
        "round1_selected_by_band": dict(collections.Counter(r["difficulty_band"] for r in prob_rows)),
        "round1_cross_gid_overlap": 0,
        "round1_cross_exact_fp_overlap": 0,
        "round1_cross_near_dup_097_overlap": 0,
        "round1_vs_round2_reserve_overlap": 0,
        "round1_problems_sha256": sha256_file(probs_path),
        "round1_answer_key_sha256": sha256_file(keys_path),
    }
    dedup_path.write_text(json.dumps(dedup_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lora_sha = sha256_file(LORA_WEIGHTS_PATH) if LORA_WEIGHTS_PATH.is_file() else "missing"
    lock_doc = {
        "protocol_version": "WP18_ROUND1_LOCK_V1",
        "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "dataset": {
            "n_problems": 80,
            "k_max": 8,
            "source": "Omni-MATH (clean numeric, zero overlap vs WP-16/WP-17/hard310/legacy, >=0.97 screened)",
            "quotas": ROUND1_QUOTAS,
            "problems_path": str(probs_path),
            "answer_key_path": str(keys_path),
            "problems_sha256": dedup_audit["round1_problems_sha256"],
            "answer_key_sha256": dedup_audit["round1_answer_key_sha256"],
            "problem_ids": [r["problem_id"] for r in prob_rows],
        },
        "generators": {
            "family_a": {"name": "GLM-5.3-Flash", "primary_host": "api.sophnet.com", "primary_model": "glm-5.3-flash", "fallback_host": "tokenrhythm.studio", "fallback_model": "glm-5.3-flash"},
            "family_b": {"name": "MiniMax-M3.1-Flash", "primary_host": "api.sophnet.com", "primary_model": "MiniMax-M3.1-Flash", "fallback_host": "tokenrhythm.studio", "fallback_model": "minimax-m3.1-flash"},
            "samples_per_family": 4,
            "interleave": True,
            "interleave_order": ["glm53:0", "minimax31:0", "glm53:1", "minimax31:1", "glm53:2", "minimax31:2", "glm53:3", "minimax31:3"],
            "sampling": {"temperature": 0.7, "top_p": 0.95, "reasoning_effort": "high", "max_output_tokens": 24576, "max_reasoning_chars": 98304},
        },
        "verifier_v": {
            "model": "DeepSeek-V4.1-Flash",
            "primary_host": "api.sophnet.com",
            "primary_model": "DeepSeek-V4.1-Flash-1017",
            "fallback_hosts": ["eo.aigcpro.org:deepseek-v4.1-flash", "tokenrhythm.studio:deepseek-v4.1-flash-1017"],
            "reasoning_effort": "low",
            "temperature": 0.0,
            "top_p": 1.0,
            "max_output_tokens": 1536,
            "max_reasoning_chars": 6144,
            "allow_answer_revision": False,
            "independent_context": True,
            "blind_solver_control": True,
            "prompt_template": VERIFIER_V_PROMPT_TEMPLATE,
            "prompt_template_sha256": _sha256_text(VERIFIER_V_PROMPT_TEMPLATE),
            "blind_short_solve_template": BLIND_SHORT_SOLVE_PROMPT_TEMPLATE,
            "blind_short_solve_template_sha256": _sha256_text(BLIND_SHORT_SOLVE_PROMPT_TEMPLATE),
        },
        "prm": {
            "primary": "p_adapt",
            "secondary": "p_zs",
            "base_repo": "Qwen/Qwen2.5-Math-PRM-7B",
            "lora_dir": "results/wodag_v2_checkpoints/lora_full310_ep1",
            "lora_sha256": lora_sha,
            "precision": "BF16",
            "transformers_version": "4.51.3",
            "max_len": 4096,
            "device": prm_gpu_name,
        },
        "thresholds": {
            "diagnostic": 0.40,
            "sensitivity": [0.55, 0.6368],
            "k_prefix": 4,
            "horizon": 8,
            "shrink_m": 1.0,
        },
        "arms": [
            "Stop",
            "Frozen_Answer",
            "Re_solve",
            "Verify",
            "Blind_Short_Solve",
            "Random_Allocation",
            "Always_Verify",
        ],
        "required_direct_comparisons": [
            "Always_Verify",
            "Always_Re_solve",
            "Adaptive_Verify_Re_solve",
        ],
        "cost_table_usd": FROZEN_COST_RATES_USD,
        "early_stop_gates": {
            "v_cost_vs_g_max_ratio": 0.50,
            "v_cost_hard_stop_ratio": 1.00,
            "fpr_v_warning_threshold": 0.10,
            "fpr_v_hard_stop_threshold": 0.25,
            "l_group_dc100_floor": -2.0,
            "l_group_dw100_ceiling": 1.0,
            "interaction_I_pilot_target_pp": 5.0,
        },
    }
    lock_path.write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return lock_doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Build WP-18 Round 1 deduplicated 80-problem dataset and protocol lock.")
    parser.add_argument("--prm-gpu-name", default="NVIDIA GeForce RTX 4080 SUPER (AutoDL vGPU-32GB)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    lock_doc = build_round1_dataset_and_lock(prm_gpu_name=args.prm_gpu_name, overwrite=args.overwrite)
    print(
        f"[wp18-r1-data] LOCKED: n={lock_doc['dataset']['n_problems']} "
        f"sha256={lock_doc['dataset']['problems_sha256'][:12]}... "
        f"quotas={lock_doc['dataset']['quotas']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
