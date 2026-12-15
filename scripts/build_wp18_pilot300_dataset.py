"""WP-18 Phase 2 Step 3: Build & Lock 300-Problem Disjoint Natural Pilot + Protocol Lock.

Strictly offline (0 API / 0 GPU). Draws a clean, stratified 300-problem natural pilot
strictly from ``TIER1_GOLD_SCALAR`` (2,296 items) in exact target-population source/stratum
proportions, leaving a disjoint 1,996-item reserve for potential formal WP-19 sizing.

Freezes:
  - Target population proportions (omni_short: 207, olympiadbench: 50, math500: 43)
  - DevMath-711 frozen working points (NO threshold tuning on pilot):
      * Full_PACT_H8: idx=18, tau=fixed40_taus(8)[18] (~0.432137), schedule=(2,4,6,8)
      * Fixed_K6_ExactStop_H6: idx=16, tau=fixed40_taus(6)[16] (~0.375165), schedule=(2,4,6)
  - Model pair, sampling params, interleaved generation order, BF16 p_adapt PRM, USD rates
  - Five pre-registered one-shot pilot screening gates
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
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.baselines.cisc import MATH_COT_PROMPT, build_math_cot_prompt
from ricl_experiment.datasets.manifest import normalize_problem, problem_fingerprint
from ricl_experiment.pact.math_equivalence import compare_math_answers
from scripts.build_wp18_19_master_pool import (
    DeterministicNearDupIndex,
    _build_combined_blocklist,
    _collect_open_math_candidates_and_inventory,
    audit_math_candidate_quality,
)
from scripts.build_wp18_round1_dataset import FROZEN_COST_RATES_USD, LORA_WEIGHTS_PATH
from scripts.run_pact_wp16_suite import _git_head
from scripts.wp17_common import assert_not_frozen200_write, sha256_file, write_jsonl
from scripts.wp18_core import WP18_OUT_ROOT, fixed40_taus

PILOT300_DIR = WP18_OUT_ROOT / "pilot300"
DATASET_DIR = PILOT300_DIR / "dataset"

MATH_EQ_PATH = REPO_ROOT / "src" / "ricl_experiment" / "pact" / "math_equivalence.py"
WP18_CORE_PATH = REPO_ROOT / "scripts" / "wp18_core.py"
WP16_EVAL_PATH = REPO_ROOT / "scripts" / "wp16_evaluators.py"
EXPECTED_LORA_SHA256 = "af8239b2ecc60aee9db3d2d2b6accc97cdc9f08a263f72f8011637d2cd8c9687"

SRC_SHORT_TAG: dict[str, str] = {
    "omni_short": "omni",
    "olympiadbench": "oly",
    "math500": "m500",
}

PILOT_SOURCE_QUOTAS: dict[str, int] = {
    "omni_short": 207,
    "olympiadbench": 50,
    "math500": 43,
}

INTERLEAVE_ORDER: tuple[str, ...] = (
    "glm53:0",
    "minimax31:0",
    "glm53:1",
    "minimax31:1",
    "glm53:2",
    "minimax31:2",
    "glm53:3",
    "minimax31:3",
)

PILOT_SCREENING_GATES: dict[str, Any] = {
    "positive_coverage_both_arms": True,
    "eval_observed_risk_le_pct": 10.0,
    "mean_actual_usd_cost_le_frac_k8": 0.65,
    "paired_delta_c100_gt_pp": -2.0,
    "actual_usd_cost_ratio_le": 0.90,
    "anti_peeking_rule": "One-shot screening only; DO NOT re-tune thresholds from pilot.",
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stratum_of_record(rec: dict[str, Any]) -> str:
    src = str(rec["source_pool"])
    if src == "omni_short":
        return str(rec["band"])
    if src == "olympiadbench":
        return str(rec["subfield"])
    if src == "math500":
        return str(rec["level"])
    raise ValueError(f"Unexpected TIER1 source_pool: {src!r}")


def largest_remainder_allocate(counts: dict[str, int], total_quota: int) -> dict[str, int]:
    """Deterministically allocate integer quotas across sorted keys via largest remainder."""
    keys = sorted(counts)
    total_avail = sum(int(counts[k]) for k in keys)
    if total_quota < 0 or total_quota > total_avail:
        raise ValueError(f"Invalid total_quota={total_quota} for total_avail={total_avail}")
    if total_quota == 0:
        return {k: 0 for k in keys}

    exact = {k: (float(total_quota) * float(counts[k])) / float(total_avail) for k in keys}
    alloc = {k: min(int(counts[k]), int(exact[k])) for k in keys}
    rem_needed = total_quota - sum(alloc.values())
    if rem_needed > 0:
        ranked = sorted(
            keys,
            key=lambda k: (-(exact[k] - alloc[k]), -int(counts[k]), k),
        )
        for k in ranked:
            if rem_needed <= 0:
                break
            if alloc[k] < int(counts[k]):
                alloc[k] += 1
                rem_needed -= 1
    assert sum(alloc.values()) == total_quota
    return alloc


def _build_pilot_cost_table() -> dict[str, Any]:
    rates = FROZEN_COST_RATES_USD["models_per_1m_tokens"]
    return {
        "models_per_1m_tokens": {
            "GLM-5.3-Flash": dict(rates["GLM-5.3-Flash"]),
            "MiniMax-M3.1-Flash": dict(rates["MiniMax-M3.1-Flash"]),
        },
        "prm_gpu_usd_per_hour": float(FROZEN_COST_RATES_USD["prm_gpu_usd_per_hour"]),
        "prm_gpu_usd_per_second": float(FROZEN_COST_RATES_USD["prm_gpu_usd_per_second"]),
        "notes": "Frozen WP-18 Pilot-300 billing schedule (NO DeepSeek/Verifier V; includes retries + BF16 PRM GPU s).",
    }


def select_pilot300_and_reserve(tier1_records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Deterministically stratify 300 Pilot items and 1,996 Reserve items from TIER1_GOLD_SCALAR."""
    assert len(tier1_records) == 2296, f"Expected 2296 TIER1 records, got {len(tier1_records)}"
    src_counts = collections.Counter(str(r["source_pool"]) for r in tier1_records)
    assert dict(src_counts) == {"omni_short": 1582, "olympiadbench": 385, "math500": 329}, (
        f"Unexpected TIER1 source breakdown: {dict(src_counts)}"
    )

    computed_src_alloc = largest_remainder_allocate(dict(src_counts), 300)
    assert computed_src_alloc == PILOT_SOURCE_QUOTAS, f"{computed_src_alloc} != {PILOT_SOURCE_QUOTAS}"

    by_src_stratum: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    stratum_avail_by_src: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    for rec in tier1_records:
        src = str(rec["source_pool"])
        st = _stratum_of_record(rec)
        rec_copy = dict(rec)
        rec_copy["stratum"] = st
        by_src_stratum[(src, st)].append(rec_copy)
        stratum_avail_by_src[src][st] += 1

    stratum_quotas_by_src: dict[str, dict[str, int]] = {}
    selected: list[dict[str, Any]] = []
    reserve: list[dict[str, Any]] = []

    for src in sorted(PILOT_SOURCE_QUOTAS):
        s_avail = dict(stratum_avail_by_src[src])
        s_alloc = largest_remainder_allocate(s_avail, PILOT_SOURCE_QUOTAS[src])
        stratum_quotas_by_src[src] = s_alloc
        for st in sorted(s_avail):
            bucket = sorted(
                by_src_stratum[(src, st)],
                key=lambda r: hashlib.sha256(
                    f"WP18_PILOT300_V1|{src}|{st}|{r['fp']}|{r['gid']}".encode()
                ).hexdigest(),
            )
            q_n = int(s_alloc[st])
            selected.extend(bucket[:q_n])
            reserve.extend(bucket[q_n:])

    selected.sort(
        key=lambda r: hashlib.sha256(
            f"WP18_PILOT300_ORDER|{r['source_pool']}|{r['fp']}|{r['gid']}".encode()
        ).hexdigest()
    )
    reserve.sort(key=lambda r: (str(r["source_pool"]), str(r["stratum"]), str(r["fp"]), str(r["gid"])))

    quota_summary = {
        "tier1_available_by_source": dict(sorted(src_counts.items())),
        "pilot_source_quotas": dict(sorted(PILOT_SOURCE_QUOTAS.items())),
        "pilot_stratum_quotas": stratum_quotas_by_src,
        "tier1_stratum_available": {src: dict(sorted(cnt.items())) for src, cnt in sorted(stratum_avail_by_src.items())},
    }
    return selected, reserve, quota_summary


def build_pilot300_dataset_and_lock(
    *,
    prm_gpu_name: str = "Colab NVIDIA L4 (BF16)",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build deduplicated Pilot-300 dataset from TIER1_GOLD_SCALAR, run pre-lock audits, and freeze lock."""
    assert_not_frozen200_write(PILOT300_DIR)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = PILOT300_DIR / "wp18_pilot300_protocol_lock.json"
    if lock_path.is_file() and not overwrite:
        return json.loads(lock_path.read_text(encoding="utf-8"))

    # 1. Load deterministically deduplicated open-math candidates and restrict strictly to TIER1_GOLD_SCALAR
    _inv, all_kept = _collect_open_math_candidates_and_inventory(include_dev_18_3=False)
    tier1_records: list[dict[str, Any]] = []
    for rec in all_kept:
        qa = audit_math_candidate_quality(rec)
        if qa["qa_tier"] == "TIER1_GOLD_SCALAR":
            tier1_records.append(rec)

    selected, reserve, quota_summary = select_pilot300_and_reserve(tier1_records)
    assert len(selected) == 300 and len(reserve) == 1996 and (len(selected) + len(reserve) == 2296)

    # 2. Hard Pre-Lock Audits (blocklist zero overlap, internal >=0.97 zero overlap, reserve zero overlap, self-equiv)
    used_gids, used_fps, block_norms, _r1_n = _build_combined_blocklist()
    block_deduper = DeterministicNearDupIndex(block_norms, threshold=0.97)
    pilot_internal_deduper = DeterministicNearDupIndex(None, threshold=0.97)

    pilot_fps: set[str] = set()
    pilot_gids: set[str] = set()
    blocklist_overlap_fp_gid = 0
    blocklist_overlap_097 = 0
    pilot_pairwise_overlap_097 = 0
    self_equiv_failures = 0
    non_tier1_count = 0

    for rec in selected:
        q = str(rec["problem"])
        ans = str(rec["reference_answer"])
        norm = str(rec.get("norm") or normalize_problem(q))
        fp = str(rec.get("fp") or problem_fingerprint(norm))
        gid = str(rec["gid"])

        if fp in used_fps or (gid and gid in used_gids):
            blocklist_overlap_fp_gid += 1
        if block_deduper.overlaps(norm):
            blocklist_overlap_097 += 1
        if pilot_internal_deduper.overlaps(norm):
            pilot_pairwise_overlap_097 += 1
        pilot_internal_deduper.add(norm)

        if compare_math_answers(ans, ans, angle_mode="strict") is not True:
            self_equiv_failures += 1
        if audit_math_candidate_quality(rec)["qa_tier"] != "TIER1_GOLD_SCALAR":
            non_tier1_count += 1

        pilot_fps.add(fp)
        pilot_gids.add(gid)

    reserve_fps = {str(r["fp"]) for r in reserve}
    reserve_gids = {str(r["gid"]) for r in reserve}
    reserve_overlap_fp = len(pilot_fps & reserve_fps)
    reserve_overlap_gid = len(pilot_gids & reserve_gids)

    assert len(pilot_fps) == 300 and len(pilot_gids) == 300
    assert blocklist_overlap_fp_gid == 0, f"Blocklist fp/gid overlap: {blocklist_overlap_fp_gid}"
    assert blocklist_overlap_097 == 0, f"Blocklist >=0.97 overlap: {blocklist_overlap_097}"
    assert pilot_pairwise_overlap_097 == 0, f"Internal >=0.97 overlap: {pilot_pairwise_overlap_097}"
    assert reserve_overlap_fp == 0 and reserve_overlap_gid == 0
    assert self_equiv_failures == 0, f"Self-equivalence failures: {self_equiv_failures}"
    assert non_tier1_count == 0, f"Non-TIER1 items: {non_tier1_count}"

    # Verify frozen LoRA weights and DevMath-711 thresholds before writing
    if not LORA_WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Missing LoRA weights: {LORA_WEIGHTS_PATH}")
    lora_sha = sha256_file(LORA_WEIGHTS_PATH)
    assert lora_sha == EXPECTED_LORA_SHA256, f"LoRA SHA mismatch: {lora_sha} != {EXPECTED_LORA_SHA256}"

    tau_pact = float(fixed40_taus(8)[18])
    tau_k6 = float(fixed40_taus(6)[16])
    assert round(tau_pact, 6) == 0.432137, f"Unexpected Full-PACT H=8 idx=18 tau: {tau_pact}"
    assert round(tau_k6, 6) == 0.375165, f"Unexpected Fixed_K6 H=6 idx=16 tau: {tau_k6}"

    # 3. Assign clean IDs and write blind problems, answer key, and reserve manifest
    prob_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(selected, start=1):
        src = str(rec["source_pool"])
        src_short = SRC_SHORT_TAG[src]
        pid = f"wp18_p300_{src_short}__{idx:04d}"
        st = str(rec["stratum"])
        prob_rows.append(
            {
                "problem_id": pid,
                "question_group_id": str(rec["gid"]),
                "source": src,
                "source_pool": src,
                "stratum": st,
                "difficulty_tag": f"{src}:{st}",
                "split": "wp18_pilot300",
                "problem": str(rec["problem"]),
                "fingerprint": str(rec["fp"]),
            }
        )
        key_rows.append(
            {
                "problem_id": pid,
                "question_group_id": str(rec["gid"]),
                "source_pool": src,
                "stratum": st,
                "reference_answer": str(rec["reference_answer"]),
                "fingerprint": str(rec["fp"]),
            }
        )

    reserve_rows: list[dict[str, Any]] = [
        {
            "question_group_id": str(rec["gid"]),
            "source_pool": str(rec["source_pool"]),
            "stratum": str(rec["stratum"]),
            "fingerprint": str(rec["fp"]),
        }
        for rec in reserve
    ]

    probs_path = DATASET_DIR / "pilot300_problems.jsonl"
    keys_path = DATASET_DIR / "pilot300_answer_key.jsonl"
    reserve_path = DATASET_DIR / "pilot300_reserve_1996.jsonl"
    dedup_path = DATASET_DIR / "wp18_pilot300_dedup_audit.json"

    write_jsonl(probs_path, prob_rows)
    write_jsonl(keys_path, key_rows)
    write_jsonl(reserve_path, reserve_rows)

    dedup_audit = {
        "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
        "tier1_gold_scalar_total": len(tier1_records),
        "pilot_n": len(prob_rows),
        "reserve_n": len(reserve_rows),
        "blocklist_unique_gids": len(used_gids),
        "blocklist_unique_fps": len(used_fps),
        "blocklist_indexed_norms": len(block_norms),
        "pilot_blocklist_fp_gid_overlap": blocklist_overlap_fp_gid,
        "pilot_blocklist_near_dup_097_overlap": blocklist_overlap_097,
        "pilot_internal_near_dup_097_overlap": pilot_pairwise_overlap_097,
        "pilot_vs_reserve_fp_overlap": reserve_overlap_fp,
        "pilot_vs_reserve_gid_overlap": reserve_overlap_gid,
        "pilot_self_equiv_failures": self_equiv_failures,
        "pilot_non_tier1_count": non_tier1_count,
        "quota_summary": quota_summary,
        "pilot_problems_sha256": sha256_file(probs_path),
        "pilot_answer_key_sha256": sha256_file(keys_path),
        "pilot_reserve_sha256": sha256_file(reserve_path),
    }
    dedup_path.write_text(json.dumps(dedup_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Sanity-check build_math_cot_prompt matches Round 1 prompt formatting
    assert build_math_cot_prompt("Test?") == MATH_COT_PROMPT.format(question="Test?")

    lock_doc = {
        "protocol_version": "WP18_PILOT300_LOCK_V1",
        "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "scope_declaration": {
            "purpose": "WP-18 Phase 2 Step 3: one-shot independent natural screening pilot (N=300)",
            "anti_peeking_rule": "Dev-frozen working points from DevMath-711 ONLY; NEVER tune/re-select thresholds on pilot.",
            "verifier_v_enabled": False,
            "wp19_locked": False,
            "external_downloads": False,
        },
        "dataset": {
            "n_problems": 300,
            "k_max": 8,
            "total_traces_cap": 2400,
            "reserve_n": 1996,
            "source_tier": "TIER1_GOLD_SCALAR",
            "target_proportions": {
                "omni_short": 207 / 300.0,
                "olympiadbench": 50 / 300.0,
                "math500": 43 / 300.0,
            },
            "source_quotas": PILOT_SOURCE_QUOTAS,
            "stratum_quotas": quota_summary["pilot_stratum_quotas"],
            "problems_path": str(probs_path),
            "answer_key_path": str(keys_path),
            "reserve_path": str(reserve_path),
            "dedup_audit_path": str(dedup_path),
            "problems_sha256": dedup_audit["pilot_problems_sha256"],
            "answer_key_sha256": dedup_audit["pilot_answer_key_sha256"],
            "reserve_sha256": dedup_audit["pilot_reserve_sha256"],
            "problem_ids": [r["problem_id"] for r in prob_rows],
        },
        "code_hashes_sha256": {
            "math_equivalence.py": sha256_file(MATH_EQ_PATH),
            "wp18_core.py": sha256_file(WP18_CORE_PATH),
            "wp16_evaluators.py": sha256_file(WP16_EVAL_PATH),
        },
        "generators": {
            "family_a": {
                "name": "GLM-5.3-Flash",
                "primary_host": "api.sophnet.com",
                "primary_model": "glm-5.3-flash",
                "fallback_host": "tokenrhythm.studio",
                "fallback_model": "glm-5.3-flash",
            },
            "family_b": {
                "name": "MiniMax-M3.1-Flash",
                "primary_host": "api.sophnet.com",
                "primary_model": "MiniMax-M3.1-Flash",
                "fallback_host": "tokenrhythm.studio",
                "fallback_model": "minimax-m3.1-flash",
            },
            "samples_per_family": 4,
            "interleave": True,
            "interleave_order": list(INTERLEAVE_ORDER),
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.95,
                "reasoning_effort": "high",
                "max_output_tokens": 24576,
                "max_reasoning_chars": 98304,
            },
            "prompt_template": MATH_COT_PROMPT,
            "prompt_template_sha256": _sha256_text(MATH_COT_PROMPT),
        },
        "prm": {
            "primary": "p_adapt",
            "primary_score_field": "ep1_prob",
            "secondary": "p_zs",
            "base_repo": "Qwen/Qwen2.5-Math-PRM-7B",
            "lora_dir": "results/wodag_v2_checkpoints/lora_full310_ep1",
            "lora_sha256": lora_sha,
            "precision": "BF16",
            "transformers_version": "4.51.3",
            "max_len": 4096,
            "device": prm_gpu_name,
        },
        "cost_table_usd": _build_pilot_cost_table(),
        "budget_and_ltt": {
            "M": 80,
            "alpha": 0.10,
            "delta": 0.10,
            "budget_frac_of_k8": 0.65,
            "dev_working_points_source": "DevMath-711 (strictly pre-pilot frozen)",
            "Full_PACT_H8": {
                "horizon": 8,
                "schedule": [2, 4, 6, 8],
                "shrink_m": 1.0,
                "cluster_mode": "v2_online",
                "angle_mode": "strict",
                "chosen_idx": 18,
                "tau": tau_pact,
            },
            "Fixed_K6_ExactStop_H6": {
                "horizon": 6,
                "schedule": [2, 4, 6],
                "shrink_m": 1.0,
                "cluster_mode": "v2_online",
                "angle_mode": "strict",
                "chosen_idx": 16,
                "tau": tau_k6,
            },
        },
        "pilot_screening_gates": PILOT_SCREENING_GATES,
    }
    lock_path.write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return lock_doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Build WP-18 Phase 2 Pilot-300 disjoint dataset and protocol lock.")
    parser.add_argument("--prm-gpu-name", default="Colab NVIDIA L4 (BF16)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    lock_doc = build_pilot300_dataset_and_lock(prm_gpu_name=args.prm_gpu_name, overwrite=args.overwrite)
    ds = lock_doc["dataset"]
    wp = lock_doc["budget_and_ltt"]
    print(
        f"[wp18-pilot300-data] LOCKED: n={ds['n_problems']}, reserve={ds['reserve_n']}, "
        f"sources={ds['source_quotas']}, problems_sha256={ds['problems_sha256'][:12]}..., "
        f"Full_PACT_tau={wp['Full_PACT_H8']['tau']}, Fixed_K6_tau={wp['Fixed_K6_ExactStop_H6']['tau']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
