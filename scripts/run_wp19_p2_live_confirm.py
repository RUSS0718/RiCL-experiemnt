"""WP19 P2: High-Budget Randomized Live Online Confirmation (H=32, B=8, Exact_Stop, tau=0.35, PRM-Free).

Strictly compares three paired concurrent execution arms in balanced 3x3 Latin-square
blocks over disjoint reserve questions from ``pilot300_reserve_1996.jsonl``:
  - ``p2_safe_b8``: Adaptive maximal safe parallelism ``b*(h_k) <= 8`` (0 extra calls)
  - ``protocol_safe_static_b8``: Protocol-safe static schedule ``[8, 8] + [1]*16`` (0 extra calls)
  - ``full_batch_8x4``: Full-batch static ``[8, 8, 8, 8]`` (same B=8 upper bound)

Model & provider routing (strict, no silent fallback to Sophnet):
  - Even slots (slot_idx % 2 == 0): ``deepseek-v4.1-flash`` via ``eo.aigcpro.org`` (``API_KEY_GUO``)
  - Odd slots (slot_idx % 2 == 1): ``glm-5.3-flash`` via ``tokenrhythm.studio`` (active ``JIYUAN_*``)

Guardrails:
  - Read-only on ``results/track2-frozen200/``, ``results/pact_wp18/pilot300/``,
    ``results/pact_wp17/``, and ``docs/WP19_FOLLOW_UP.md``.
  - ``--stage main100`` requires explicit ``--confirm-main100`` and a clean ``smoke10_summary.json``.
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
import math
import random
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import sharppar.care_study.client_pool as _client_pool_mod
from scripts.build_wp18_19_master_pool import (
    _collect_open_math_candidates_and_inventory,
    audit_math_candidate_quality,
)
from scripts.build_wp18_pilot300_dataset import (
    DATASET_DIR as PILOT300_DATASET_DIR,
)
from scripts.build_wp18_pilot300_dataset import (
    largest_remainder_allocate,
    select_pilot300_and_reserve,
)
from scripts.run_pact_b3_batch_throughput import _SlotController
from scripts.run_pact_b3_v3_randomized_live import _random_latin_square_3, _TelemetrySSEClient
from scripts.run_pact_p1_online_router import (
    _build_trace_dict,
    _is_valid_trace_record,
    _refresh_hkcu_keys,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp17_stage2_collect import resolve_max_reasoning_chars
from scripts.run_wp19_p1_advantage_laws import _paired_power_stats
from scripts.run_wp19_p4_generalization import _is_causal_invalid_trace
from scripts.wp17_common import _probe_openai_keys, load_jsonl, sha256_file, write_jsonl
from sharppar.baselines.cisc import build_math_cot_prompt
from sharppar.care_study.client_pool import CARE_MODELS
from sharppar.care_study.datasets import CareProblem
from sharppar.motivation_v4.client import AllKeysExhaustedError, CallRecord
from sharppar.parallel.adaptive_parallel_laws import compute_protocol_safe_static_schedule
from sharppar.parallel.baselines_p1 import _prefix_canons
from sharppar.parallel.certification import build_provenance_manifest
from sharppar.parallel.math_equivalence import compare_math_answers
from sharppar.parallel.policy_engine import (
    DecisionConfig,
    PolicySpec,
    build_prefix_state,
    sanitize_prefix_traces,
)
from sharppar.parallel.sharp_parallel import (
    compute_max_safe_batch_size,
    evaluate_certified_depth_decision,
    simulate_fixed_batch_schedule_path,
    simulate_safe_parallel_path,
    simulate_serial_certified_path,
)
from sharppar.runtime.providers.chat_completions import (
    ProviderHTTPError,
    ProviderOutcomeUnknownError,
    ProviderProtocolError,
    ProviderTimeoutError,
)

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "p2_live_confirm"
DATASET_DIR = OUT_DIR / "dataset"
LOCK_PATH = DATASET_DIR / "p2_live_protocol_lock.json"
PLANB_LOCK_PATH = DATASET_DIR / "p2_planb_hard100_lock.json"

PILOT300_PROBS_PATH = PILOT300_DATASET_DIR / "pilot300_problems.jsonl"
PILOT300_RESERVE_PATH = PILOT300_DATASET_DIR / "pilot300_reserve_1996.jsonl"

ARMS: tuple[str, str, str] = ("p2_safe_b8", "protocol_safe_static_b8", "full_batch_8x4")
HORIZON = 32
MAX_BATCH_SIZE = 8
TAU = 0.35
PLANB_TAU = 0.55
SHRINK_M = 1.0
MAX_OUTPUT_TOKENS = 28672
MAX_REASONING_CHARS = resolve_max_reasoning_chars(MAX_OUTPUT_TOKENS)
TIMEOUT_S = 720.0
SOCKET_TIMEOUT_S = 240.0
MAIN100_SOURCE_QUOTAS: dict[str, int] = {"omni_short": 69, "olympiadbench": 17, "math500": 14}
SMOKE10_SOURCE_QUOTAS: dict[str, int] = {"omni_short": 7, "olympiadbench": 2, "math500": 1}
PLANB_SOURCE_QUOTAS: dict[str, int] = {"omni_short": 54, "olympiadbench": 41, "math500": 5}
HARD_V2_OMNI_STRATA: frozenset[str] = frozenset({"5.0-5.5", "5.5-6.5", "6.5-7.5", ">=7.5"})

AIGC_HOST = "eo.aigcpro.org"
AIGC_MODEL = "deepseek-v4.1-flash"
AIGC_GLM_ALIAS = "glm-5.3-flash-aigc"
AIGC_KEY_ENVS: tuple[str, ...] = ("API_KEY_GUO",)

TR_HOST = "tokenrhythm.studio"
TR_MODEL = "glm-5.3-flash"
JIYUAN_CANDIDATE_KEYS: tuple[str, ...] = ("JIYUAN_1", "JIYUAN_2", "JIYUAN_3", "JIYUAN_4", "JIYUAN_8", "JIYUAN_9")

HOST_USD_RATES: dict[str, dict[str, float]] = {
    AIGC_HOST: {"input_per_1m": 0.80, "output_per_1m": 3.20},
    TR_HOST: {"input_per_1m": 0.12, "output_per_1m": 0.42},
}
CONSERVATIVE_USD_RATES: dict[str, dict[str, float]] = {
    AIGC_MODEL: {"input_per_1m": 0.80, "output_per_1m": 3.20, "host": AIGC_HOST, "family": "DeepSeek-v4.1"},
    TR_MODEL: {"input_per_1m": 0.12, "output_per_1m": 0.42, "host": TR_HOST, "family": "GLM-5.3"},
}

POLICY_SPEC = PolicySpec(
    name="Exact_Stop",
    checkpoints=tuple(range(2, HORIZON + 1, 2)),
    horizon=HORIZON,
    het_tier1_agree=True,
    shrink_m=SHRINK_M,
)
DECISION_CFG = DecisionConfig(tau=TAU)
CHECKABLE_DEPTHS: tuple[int, ...] = tuple(range(2, HORIZON + 1))


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _rf(x: float | None, digits: int = 4) -> float | None:
    if x is None or not math.isfinite(float(x)):
        return None
    return round(float(x), digits)


def _compute_trace_usd(
    model: str,
    prompt_tok: int,
    out_tok: int,
    waste_in: int,
    waste_out: int,
    *,
    host: str | None = None,
) -> float:
    rates = HOST_USD_RATES[host] if (host is not None and host in HOST_USD_RATES) else CONSERVATIVE_USD_RATES[model]
    in_tot = max(0, int(prompt_tok)) + max(0, int(waste_in))
    out_tot = max(0, int(out_tok)) + max(0, int(waste_out))
    return (in_tot * rates["input_per_1m"] + out_tot * rates["output_per_1m"]) / 1_000_000.0


def _verify_and_load_reserve() -> list[dict[str, Any]]:
    """Reconstruct TIER1 reserve offline and verify 1,996/1,996 parity with manifest."""
    _inv, all_kept = _collect_open_math_candidates_and_inventory(include_dev_18_3=False)
    tier1 = [r for r in all_kept if audit_math_candidate_quality(r)["qa_tier"] == "TIER1_GOLD_SCALAR"]
    _sel300, reserve, _qs = select_pilot300_and_reserve(tier1)

    res_rows = load_jsonl(PILOT300_RESERVE_PATH)
    by_gid = {str(r["gid"]): r for r in reserve}
    if len(res_rows) != 1996 or len(reserve) != 1996:
        raise AssertionError(f"Expected 1996 reserve records, got manifest={len(res_rows)} pool={len(reserve)}")
    for r in res_rows:
        gid = str(r["question_group_id"])
        if gid not in by_gid or str(by_gid[gid]["fp"]) != str(r["fingerprint"]):
            raise AssertionError(f"Reserve integrity mismatch at gid={gid}")
    return reserve


def is_hard_v2_reserve_item(rec: dict[str, Any]) -> bool:
    """Return True if reserve record belongs to HARD_V2 (omni>=5.0, olympiadbench, or math500 level 5)."""
    src = str(rec["source_pool"])
    st = str(rec["stratum"])
    if src == "omni_short":
        return st in HARD_V2_OMNI_STRATA
    if src == "olympiadbench":
        return True
    if src == "math500":
        return st == "5"
    return False


def _stratified_draw(
    records: list[dict[str, Any]],
    source_quotas: dict[str, int],
    *,
    tag: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically draw stratified sample matching exact source and stratum proportions."""
    by_src_stratum: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    avail_by_src: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    for rec in records:
        src = str(rec["source_pool"])
        st = str(rec["stratum"])
        by_src_stratum[(src, st)].append(rec)
        avail_by_src[src][st] += 1

    chosen: list[dict[str, Any]] = []
    chosen_gids: set[str] = set()
    for src in sorted(source_quotas):
        s_avail = dict(avail_by_src[src])
        alloc = largest_remainder_allocate(s_avail, int(source_quotas[src]))
        for st in sorted(alloc):
            bucket = sorted(
                by_src_stratum[(src, st)],
                key=lambda r: hashlib.sha256(f"{tag}|{src}|{st}|{r['fp']}|{r['gid']}".encode()).hexdigest(),
            )
            take = bucket[: int(alloc[st])]
            chosen.extend(take)
            chosen_gids.update(str(r["gid"]) for r in take)

    chosen.sort(
        key=lambda r: hashlib.sha256(f"{tag}_ORDER|{r['source_pool']}|{r['fp']}|{r['gid']}".encode()).hexdigest()
    )
    remaining = [r for r in records if str(r["gid"]) not in chosen_gids]
    return chosen, remaining


def _records_to_jsonl_pair(
    records: list[dict[str, Any]],
    *,
    prefix: str,
    split_name: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prob_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    short_tag = {"omni_short": "omni", "olympiadbench": "oly", "math500": "m500"}
    for idx, rec in enumerate(records, start=1):
        src = str(rec["source_pool"])
        st = str(rec["stratum"])
        pid = f"{prefix}_{short_tag[src]}__{idx:04d}"
        prob_rows.append(
            {
                "problem_id": pid,
                "question_group_id": str(rec["gid"]),
                "source": src,
                "source_pool": src,
                "stratum": st,
                "difficulty_tag": f"{src}:{st}",
                "split": split_name,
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
    return prob_rows, key_rows


def build_p2_live_dataset(*, overwrite: bool = False) -> dict[str, Any]:
    """Reconstruct reserve pool offline, verify 1,996/1,996 parity, and lock main100 & smoke10 splits."""
    if LOCK_PATH.is_file() and not overwrite:
        return json.loads(LOCK_PATH.read_text(encoding="utf-8"))

    psafe_info = compute_protocol_safe_static_schedule(
        HORIZON,
        POLICY_SPEC,
        DECISION_CFG,
        checkable_depths=CHECKABLE_DEPTHS,
        max_batch_size=MAX_BATCH_SIZE,
        slot2_distinct_family=True,
    )
    expected_psafe = [8, 8] + [1] * 16
    if list(psafe_info["schedule"]) != expected_psafe:
        raise AssertionError(f"Expected protocol-safe static {expected_psafe}, got {psafe_info['schedule']}")

    reserve = _verify_and_load_reserve()

    main100_recs, rem_after_main = _stratified_draw(reserve, MAIN100_SOURCE_QUOTAS, tag="WP19_P2_LIVE_V1")
    smoke10_recs, _ = _stratified_draw(rem_after_main, SMOKE10_SOURCE_QUOTAS, tag="WP19_P2_LIVE_SMOKE10_V1")
    if len(main100_recs) != 100 or len(smoke10_recs) != 10:
        raise AssertionError(f"Unexpected split counts: main100={len(main100_recs)}, smoke10={len(smoke10_recs)}")

    pilot_rows = load_jsonl(PILOT300_PROBS_PATH)
    p3_gids = {str(r["question_group_id"]) for r in pilot_rows}
    p3_fps = {str(r["fingerprint"]) for r in pilot_rows}
    m_gids = {str(r["gid"]) for r in main100_recs}
    m_fps = {str(r["fp"]) for r in main100_recs}
    s_gids = {str(r["gid"]) for r in smoke10_recs}
    s_fps = {str(r["fp"]) for r in smoke10_recs}

    if (p3_gids & m_gids) or (p3_gids & s_gids) or (m_gids & s_gids):
        raise AssertionError("Non-zero GID overlap across pilot300 / main100 / smoke10")
    if (p3_fps & m_fps) or (p3_fps & s_fps) or (m_fps & s_fps):
        raise AssertionError("Non-zero fingerprint overlap across pilot300 / main100 / smoke10")

    main_p_rows, main_k_rows = _records_to_jsonl_pair(main100_recs, prefix="wp19_p2_m100", split_name="wp19_p2_main100")
    smoke_p_rows, smoke_k_rows = _records_to_jsonl_pair(
        smoke10_recs, prefix="wp19_p2_s10", split_name="wp19_p2_smoke10"
    )

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    main_p_path = DATASET_DIR / "p2_main100_problems.jsonl"
    main_k_path = DATASET_DIR / "p2_main100_answer_key.jsonl"
    smoke_p_path = DATASET_DIR / "p2_smoke10_problems.jsonl"
    smoke_k_path = DATASET_DIR / "p2_smoke10_answer_key.jsonl"
    write_jsonl(main_p_path, main_p_rows)
    write_jsonl(main_k_path, main_k_rows)
    write_jsonl(smoke_p_path, smoke_p_rows)
    write_jsonl(smoke_k_path, smoke_k_rows)

    lock_payload: dict[str, Any] = {
        "schema_version": "wp19_p2_live_protocol_lock_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "policy": {
            "name": POLICY_SPEC.name,
            "horizon": HORIZON,
            "checkpoints": list(POLICY_SPEC.checkpoints),
            "checkable_depths": list(CHECKABLE_DEPTHS),
            "max_batch_size": MAX_BATCH_SIZE,
            "tau": TAU,
            "shrink_m": SHRINK_M,
            "het_tier1_agree": True,
            "slot2_distinct_family": True,
            "cluster_mode": "v2_online",
            "angle_mode": "strict",
            "scoring_mode": "PRM_FREE",
        },
        "arms": list(ARMS),
        "protocol_safe_static_schedule": list(psafe_info["schedule"]),
        "full_batch_schedule": [MAX_BATCH_SIZE] * (HORIZON // MAX_BATCH_SIZE),
        "generation": {
            "even_slot_model": AIGC_MODEL,
            "even_slot_host": AIGC_HOST,
            "odd_slot_model": TR_MODEL,
            "odd_slot_host": TR_HOST,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "max_reasoning_chars": MAX_REASONING_CHARS,
            "reasoning_effort": "high",
            "temperature": 0.7,
            "top_p": 0.95,
            "timeout_s": TIMEOUT_S,
            "socket_timeout_s": SOCKET_TIMEOUT_S,
            "max_drop_retries": 1,
        },
        "conservative_usd_rates": CONSERVATIVE_USD_RATES,
        "dataset": {
            "reserve_verified_n": len(reserve),
            "main100_n": len(main_p_rows),
            "smoke10_n": len(smoke_p_rows),
            "main100_source_counts": dict(sorted(collections.Counter(r["source"] for r in main_p_rows).items())),
            "smoke10_source_counts": dict(sorted(collections.Counter(r["source"] for r in smoke_p_rows).items())),
            "overlap_checks": {
                "pilot300_vs_main100_gid": len(p3_gids & m_gids),
                "pilot300_vs_smoke10_gid": len(p3_gids & s_gids),
                "main100_vs_smoke10_gid": len(m_gids & s_gids),
                "pilot300_vs_main100_fp": len(p3_fps & m_fps),
                "pilot300_vs_smoke10_fp": len(p3_fps & s_fps),
                "main100_vs_smoke10_fp": len(m_fps & s_fps),
            },
            "paths": {
                "main100_problems": str(main_p_path),
                "main100_answer_key": str(main_k_path),
                "smoke10_problems": str(smoke_p_path),
                "smoke10_answer_key": str(smoke_k_path),
            },
            "sha256": {
                "pilot300_reserve_1996": sha256_file(PILOT300_RESERVE_PATH),
                "main100_problems": sha256_file(main_p_path),
                "main100_answer_key": sha256_file(main_k_path),
                "smoke10_problems": sha256_file(smoke_p_path),
                "smoke10_answer_key": sha256_file(smoke_k_path),
            },
        },
    }
    _write_json_atomic(LOCK_PATH, lock_payload)
    return lock_payload


def build_planb_hard100_dataset(*, overwrite: bool = False) -> dict[str, Any]:
    """Build HARD_V2 N=100 split disjoint from pilot300 and smoke10 at tau=0.55."""
    if PLANB_LOCK_PATH.is_file() and not overwrite:
        return json.loads(PLANB_LOCK_PATH.read_text(encoding="utf-8"))

    planb_cfg = DecisionConfig(tau=PLANB_TAU)
    psafe_info = compute_protocol_safe_static_schedule(
        HORIZON,
        POLICY_SPEC,
        planb_cfg,
        checkable_depths=CHECKABLE_DEPTHS,
        max_batch_size=MAX_BATCH_SIZE,
        slot2_distinct_family=True,
    )
    expected_psafe = [8, 6] + [1] * 18
    if list(psafe_info["schedule"]) != expected_psafe:
        raise AssertionError(f"Expected tau={PLANB_TAU} static {expected_psafe}, got {psafe_info['schedule']}")

    plan_a_lock = build_p2_live_dataset(overwrite=False)
    smoke_p_rows = load_jsonl(_resolve_locked_repo_path(plan_a_lock["dataset"]["paths"]["smoke10_problems"]))
    smoke_gids = {str(r["question_group_id"]) for r in smoke_p_rows}
    smoke_fps = {str(r["fingerprint"]) for r in smoke_p_rows}
    pilot_rows = load_jsonl(PILOT300_PROBS_PATH)
    p3_gids = {str(r["question_group_id"]) for r in pilot_rows}
    p3_fps = {str(r["fingerprint"]) for r in pilot_rows}

    reserve = _verify_and_load_reserve()
    rem = [r for r in reserve if str(r["gid"]) not in smoke_gids]
    hard_v2 = [r for r in rem if is_hard_v2_reserve_item(r)]
    if len(hard_v2) != 822:
        raise AssertionError(f"Expected 822 HARD_V2 reserve candidates excluding smoke10, got {len(hard_v2)}")

    hard100_recs, _ = _stratified_draw(hard_v2, PLANB_SOURCE_QUOTAS, tag="WP19_P2_PLANB_HARD100_V1")
    if len(hard100_recs) != 100:
        raise AssertionError(f"Expected 100 HARD_V2 problems, got {len(hard100_recs)}")

    h_gids = {str(r["gid"]) for r in hard100_recs}
    h_fps = {str(r["fp"]) for r in hard100_recs}
    if (p3_gids & h_gids) or (smoke_gids & h_gids):
        raise AssertionError("Non-zero GID overlap across pilot300 / smoke10 / main100_hard")
    if (p3_fps & h_fps) or (smoke_fps & h_fps):
        raise AssertionError("Non-zero fingerprint overlap across pilot300 / smoke10 / main100_hard")

    hard_p_rows, hard_k_rows = _records_to_jsonl_pair(
        hard100_recs, prefix="wp19_p2_h100", split_name="wp19_p2_main100_hard"
    )
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    hard_p_path = DATASET_DIR / "p2_main100_hard_problems.jsonl"
    hard_k_path = DATASET_DIR / "p2_main100_hard_answer_key.jsonl"
    write_jsonl(hard_p_path, hard_p_rows)
    write_jsonl(hard_k_path, hard_k_rows)

    lock_payload: dict[str, Any] = {
        "schema_version": "wp19_p2_planb_hard100_lock_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "policy": {
            "name": POLICY_SPEC.name,
            "horizon": HORIZON,
            "checkpoints": list(POLICY_SPEC.checkpoints),
            "checkable_depths": list(CHECKABLE_DEPTHS),
            "max_batch_size": MAX_BATCH_SIZE,
            "tau": PLANB_TAU,
            "shrink_m": SHRINK_M,
            "het_tier1_agree": True,
            "slot2_distinct_family": True,
            "cluster_mode": "v2_online",
            "angle_mode": "strict",
            "scoring_mode": "PRM_FREE",
        },
        "arms": list(ARMS),
        "protocol_safe_static_schedule": list(psafe_info["schedule"]),
        "full_batch_schedule": [MAX_BATCH_SIZE] * (HORIZON // MAX_BATCH_SIZE),
        "host_usd_rates": HOST_USD_RATES,
        "dataset": {
            "reserve_verified_n": len(reserve),
            "hard_v2_pool_n": len(hard_v2),
            "main100_hard_n": len(hard_p_rows),
            "main100_hard_source_counts": dict(sorted(collections.Counter(r["source"] for r in hard_p_rows).items())),
            "overlap_checks": {
                "pilot300_vs_main100_hard_gid": len(p3_gids & h_gids),
                "smoke10_vs_main100_hard_gid": len(smoke_gids & h_gids),
                "pilot300_vs_main100_hard_fp": len(p3_fps & h_fps),
                "smoke10_vs_main100_hard_fp": len(smoke_fps & h_fps),
            },
            "paths": {
                "main100_hard_problems": str(hard_p_path),
                "main100_hard_answer_key": str(hard_k_path),
            },
            "sha256": {
                "pilot300_reserve_1996": sha256_file(PILOT300_RESERVE_PATH),
                "main100_hard_problems": sha256_file(hard_p_path),
                "main100_hard_answer_key": sha256_file(hard_k_path),
            },
        },
    }
    _write_json_atomic(PLANB_LOCK_PATH, lock_payload)
    return lock_payload


def _resolve_locked_repo_path(raw: str | Path) -> Path:
    """Resolve locked manifest paths relocated across repo renames without mutating JSON."""
    cand = Path(raw)
    if cand.exists():
        return cand
    norm = str(raw).replace("\\", "/")
    marker = "/results/"
    if marker in norm:
        rel = "results/" + norm.split(marker, 1)[1]
        relocated = REPO_ROOT / rel
        if relocated.exists():
            return relocated
    return cand


def _matches_frozen_sha256(path: Path, expected_sha: str) -> bool:
    """Match frozen SHA-256 across Windows (CRLF) and Linux (LF) git checkouts."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected_sha:
        return True
    crlf = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(crlf).hexdigest() == expected_sha


def load_split_problems(split_name: str, *, limit: int | None = None) -> list[CareProblem]:
    """Load stratified problem rows and reference answers for ``smoke10``, ``main100``, or ``main100_hard``."""
    if split_name == "main100_hard":
        lock = build_planb_hard100_dataset(overwrite=False)
    elif split_name in ("smoke10", "main100"):
        lock = build_p2_live_dataset(overwrite=False)
    else:
        raise ValueError(f"Unsupported split: {split_name!r}")
    ds = lock["dataset"]
    p_path = _resolve_locked_repo_path(ds["paths"][f"{split_name}_problems"])
    k_path = _resolve_locked_repo_path(ds["paths"][f"{split_name}_answer_key"])
    if not _matches_frozen_sha256(p_path, ds["sha256"][f"{split_name}_problems"]):
        raise AssertionError(f"SHA-256 mismatch on {p_path}")
    if not _matches_frozen_sha256(k_path, ds["sha256"][f"{split_name}_answer_key"]):
        raise AssertionError(f"SHA-256 mismatch on {k_path}")
    kmap = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(k_path)}
    out: list[CareProblem] = []
    for r in load_jsonl(p_path):
        pid = str(r["problem_id"])
        out.append(
            CareProblem(
                problem_id=pid,
                question_group_id=str(r["question_group_id"]),
                source=str(r["source"]),
                difficulty_tag=str(r.get("difficulty_tag") or r["source"]),
                split=str(r.get("split") or split_name),
                problem=str(r["problem"]),
                reference_answer=kmap[pid],
            )
        )
    return out[:limit] if limit is not None else out


def build_balanced_latin_schedule(
    problem_ids: list[str],
    arms: tuple[str, str, str] = ARMS,
    *,
    seed: int = 20261215,
) -> list[dict[str, Any]]:
    """Assign (block, wave, problem) pairs in balanced 3x3 Latin squares ordered by wave time."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    n = len(problem_ids)
    for b_idx, start in enumerate(range(0, n, 3)):
        chunk = problem_ids[start : start + 3]
        sq = _random_latin_square_3(arms, rng)
        for wave in range(3):
            for r_idx, pid in enumerate(chunk):
                items.append(
                    {
                        "block_idx": b_idx,
                        "wave": wave,
                        "row_in_block": r_idx,
                        "problem_id": pid,
                        "arm": sq[r_idx][wave],
                    }
                )
    return items


class _P2TrackedSSEClient(_TelemetrySSEClient):
    """SSE client tracking HTTP 429 hits and attempt telemetry without fallback to other hosts."""

    def complete_messages_tracked(
        self,
        messages: list[dict[str, str]],
        *,
        role: str,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
        reasoning_effort: str = "high",
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_reasoning_chars: int | None = MAX_REASONING_CHARS,
    ) -> tuple[str, str, CallRecord, dict[str, Any]]:
        last_err = ""
        rate_limit_hits = 0
        auth_transient_hits = 0
        http_429_count = 0
        attempts = 0
        max_attempts = 8
        failed_attempts = 0
        timeout_count = 0
        exhausted = False
        cap = max_reasoning_chars if max_reasoning_chars is not None else getattr(self, "max_reasoning_chars", None)
        sse_kwargs: dict[str, Any] = {"max_reasoning_chars": int(cap)} if cap is not None and int(cap) > 0 else {}

        while attempts < max_attempts:
            attempts += 1
            try:
                key_env, api_key = self._acquire_key()
            except AllKeysExhaustedError as exc:
                exhausted = True
                last_err = last_err or f"AllKeysExhaustedError:{exc}"
                return "", "", CallRecord(
                    role=role,
                    model=self.api_model,
                    key_env="exhausted_or_failed",
                    ok=False,
                    prompt_tokens=0,
                    output_tokens=0,
                    reasoning_tokens=0,
                    total_tokens=0,
                    finish_reason="error",
                    latency_s=0.0,
                    error=last_err,
                ), {
                    "attempts": attempts,
                    "failed_attempts": failed_attempts,
                    "timeout_count": timeout_count,
                    "http_429_count": http_429_count,
                    "exhausted": True,
                    "host": self.host,
                    "api_model": self.api_model,
                }

            t0 = time.monotonic()
            try:
                reply, reasoning_text = _client_pool_mod._post_tokenrhythm_messages_sse(
                    host=self.host,
                    model_name=self.api_model,
                    api_key=api_key,
                    messages=messages,
                    max_output_tokens=max_output_tokens,
                    reasoning_effort=reasoning_effort,
                    temperature=temperature,
                    top_p=top_p,
                    timeout=self.timeout,
                    socket_timeout_cap=self.socket_timeout_cap,
                    **sse_kwargs,
                )
                dt_s = round(time.monotonic() - t0, 3)
                p_tok = reply.input_tokens if isinstance(reply.input_tokens, int) else 0
                o_tok = reply.output_tokens if isinstance(reply.output_tokens, int) else 0
                r_tok = reply.reasoning_tokens if isinstance(reply.reasoning_tokens, int) else 0
                anomaly = (
                    reply.input_tokens == "unknown"
                    or reply.output_tokens == "unknown"
                    or (r_tok > 0 and o_tok < r_tok)
                )
                rec = CallRecord(
                    role=role,
                    model=self.api_model,
                    key_env=key_env,
                    ok=True,
                    prompt_tokens=p_tok,
                    output_tokens=o_tok,
                    reasoning_tokens=r_tok,
                    total_tokens=p_tok + o_tok,
                    finish_reason=str(reply.finish_reason),
                    latency_s=dt_s,
                    token_accounting_anomaly=anomaly,
                )
                return reply.text, reasoning_text, rec, {
                    "attempts": attempts,
                    "failed_attempts": failed_attempts,
                    "timeout_count": timeout_count,
                    "http_429_count": http_429_count,
                    "exhausted": False,
                    "host": self.host,
                    "api_model": self.api_model,
                }
            except ProviderHTTPError as exc:
                dt_s = round(time.monotonic() - t0, 3)
                failed_attempts += 1
                last_err = f"http_{exc.status_code}"
                if exc.status_code in (401, 402, 403):
                    print(
                        f"[p2-live:http-{exc.status_code}] host={self.host} model={self.api_model} "
                        f"key={key_env} attempt={attempts}",
                        flush=True,
                    )
                    if exc.status_code != 402 and len(self._key_pool) == 1 and auth_transient_hits < 3:
                        auth_transient_hits += 1
                        time.sleep(min(15.0, 2.5 * (2 ** (auth_transient_hits - 1))))
                        continue
                    self._mark_exhausted(key_env)
                    rate_limit_hits = 0
                    continue
                if exc.status_code in (429, 462):
                    rate_limit_hits += 1
                    http_429_count += 1
                    print(
                        f"[p2-live:http-{exc.status_code}] host={self.host} model={self.api_model} "
                        f"key={key_env} attempt={attempts} hits={rate_limit_hits}",
                        flush=True,
                    )
                    with self._lock:
                        if len(self._key_pool) > 1:
                            self._active_idx = (self._active_idx + 1) % len(self._key_pool)
                    time.sleep(min(25.0, 2.5 * (2 ** min(rate_limit_hits - 1, 3))))
                    continue
                if exc.status_code >= 500:
                    time.sleep(min(25.0, 3.0 * attempts))
                    continue
                return "", "", CallRecord(
                    role=role,
                    model=self.api_model,
                    key_env=key_env,
                    ok=False,
                    prompt_tokens=0,
                    output_tokens=0,
                    reasoning_tokens=0,
                    total_tokens=0,
                    finish_reason="error",
                    latency_s=dt_s,
                    error=last_err,
                ), {
                    "attempts": attempts,
                    "failed_attempts": failed_attempts,
                    "timeout_count": timeout_count,
                    "http_429_count": http_429_count,
                    "exhausted": False,
                    "host": self.host,
                    "api_model": self.api_model,
                }
            except ProviderTimeoutError as exc:
                dt_s = round(time.monotonic() - t0, 3)
                failed_attempts += 1
                timeout_count += 1
                return "", "", CallRecord(
                    role=role,
                    model=self.api_model,
                    key_env=key_env,
                    ok=False,
                    prompt_tokens=0,
                    output_tokens=0,
                    reasoning_tokens=0,
                    total_tokens=0,
                    finish_reason="error",
                    latency_s=dt_s,
                    error=f"ProviderTimeoutError:{exc}",
                ), {
                    "attempts": attempts,
                    "failed_attempts": failed_attempts,
                    "timeout_count": timeout_count,
                    "http_429_count": http_429_count,
                    "exhausted": False,
                    "host": self.host,
                    "api_model": self.api_model,
                }
            except (ProviderOutcomeUnknownError, ProviderProtocolError) as exc:
                failed_attempts += 1
                last_err = f"{type(exc).__name__}:{exc}"
                time.sleep(min(20.0, 2.5 * attempts))
                continue

        return "", "", CallRecord(
            role=role,
            model=self.api_model,
            key_env="exhausted_or_failed",
            ok=False,
            prompt_tokens=0,
            output_tokens=0,
            reasoning_tokens=0,
            total_tokens=0,
            finish_reason="error",
            latency_s=0.0,
            error=last_err or "max_attempts_exceeded",
        ), {
            "attempts": attempts,
            "failed_attempts": failed_attempts,
            "timeout_count": timeout_count,
            "http_429_count": http_429_count,
            "exhausted": exhausted,
            "host": self.host,
            "api_model": self.api_model,
        }


class FallbackGLMClient:
    """Thread-safe GLM-5.3 router: primary JIYUAN (tokenrhythm) with permanent failover to AigcPro API_KEY_GUO."""

    def __init__(self, primary: Any | None, fallback: Any, *, model: str = TR_MODEL) -> None:
        self.primary = primary
        self.fallback = fallback
        self.model = model
        self._lock = threading.Lock()
        self._use_fallback = primary is None
        self.failover_events = 0

    @property
    def using_fallback(self) -> bool:
        with self._lock:
            return bool(self._use_fallback)

    def complete_messages_tracked(
        self,
        messages: list[dict[str, str]],
        *,
        role: str,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
        reasoning_effort: str = "high",
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_reasoning_chars: int | None = MAX_REASONING_CHARS,
    ) -> tuple[str, str, CallRecord, dict[str, Any]]:
        with self._lock:
            use_fb = self._use_fallback or self.primary is None

        if not use_fb and self.primary is not None:
            switch_reason: str | None = None
            try:
                text, r_text, rec, meta = self.primary.complete_messages_tracked(
                    messages,
                    role=role,
                    max_output_tokens=max_output_tokens,
                    reasoning_effort=reasoning_effort,
                    temperature=temperature,
                    top_p=top_p,
                    max_reasoning_chars=max_reasoning_chars,
                )
                err_s = str(rec.error or "")
                is_auth_or_exhausted = bool(
                    meta.get("exhausted")
                    or (
                        not rec.ok
                        and (rec.key_env == "exhausted_or_failed" or err_s in ("http_401", "http_402", "http_403"))
                    )
                )
                if not is_auth_or_exhausted:
                    meta.setdefault("host", getattr(self.primary, "host", TR_HOST))
                    meta.setdefault("api_model", self.model)
                    meta.setdefault("failover_triggered", False)
                    return text, r_text, rec, meta
                switch_reason = err_s or str(rec.key_env)
            except AllKeysExhaustedError as exc:
                switch_reason = f"AllKeysExhaustedError:{exc}"

            with self._lock:
                first_flip = not self._use_fallback
                self._use_fallback = True
                self.failover_events += 1
            if first_flip:
                print(
                    f"[p2-live:failover] GLM JIYUAN primary exhausted ({switch_reason}); "
                    f"switching permanently to {AIGC_HOST} ({AIGC_KEY_ENVS[0]})",
                    flush=True,
                )

        text_fb, r_text_fb, rec_fb, meta_fb = self.fallback.complete_messages_tracked(
            messages,
            role=role,
            max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            top_p=top_p,
            max_reasoning_chars=max_reasoning_chars,
        )
        meta_fb["host"] = getattr(self.fallback, "host", AIGC_HOST)
        meta_fb["api_model"] = self.model
        meta_fb["failover_triggered"] = True
        return text_fb, r_text_fb, rec_fb, meta_fb


class MockP2Client:
    """Deterministic mock client for offline dry-run verification covering halts, invalid traces, and drop retries."""

    def __init__(self, model: str, host: str) -> None:
        self.model = model
        self.host = host
        self._seen_attempts: set[tuple[str, int]] = set()
        self._lock = threading.Lock()

    def complete_messages_tracked(
        self,
        messages: list[dict[str, str]],
        *,
        role: str,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
        reasoning_effort: str = "high",
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_reasoning_chars: int | None = None,
    ) -> tuple[str, str, CallRecord, dict[str, int]]:
        del messages, max_output_tokens, reasoning_effort, temperature, top_p, max_reasoning_chars
        # role encoded as p2|<arm>|<prob_idx>|<slot_idx>
        parts = role.split("|")
        prob_idx = int(parts[2])
        slot_idx = int(parts[3])
        key = (role, slot_idx)

        with self._lock:
            first_try = key not in self._seen_attempts
            self._seen_attempts.add(key)

        time.sleep(0.002 + 0.001 * (slot_idx % 4))
        # Scenario 1 (prob_idx % 3 == 0): triggers a drop-retry on slot 3 (first try unknown finish) + early halt ~14/16
        if prob_idx % 3 == 0 and slot_idx == 3 and first_try:
            rec = CallRecord(
                role=role,
                model=self.model,
                key_env="mock_key",
                ok=True,
                prompt_tokens=120,
                output_tokens=400,
                reasoning_tokens=300,
                total_tokens=520,
                finish_reason="unknown",
                latency_s=0.01,
            )
            return "", "dropped partial", rec, {"attempts": 1, "failed_attempts": 0, "timeout_count": 0, "http_429_count": 0}

        scenario = prob_idx % 3
        if scenario == 0:
            # 1 truncated slot + early agreement reaching Exact_Stop around k=16
            if slot_idx == 4:
                text, fr, o_tok = "", "length", 28672
            else:
                ans = "99" if slot_idx in (2, 5) else "42"
                text, fr, o_tok = f"Solution: \\boxed{{{ans}}}", "stop", 3200 + slot_idx * 100
        elif scenario == 1:
            # Mid-depth halt (~k=21): noisy prefix until slot 9, then consistent "42"
            if slot_idx in (1, 6):
                text, fr, o_tok = "", "length", 28672
            elif slot_idx in (2, 4, 7):
                text, fr, o_tok = "Solution: \\boxed{7}", "stop", 3500
            elif slot_idx in (3, 5, 8):
                text, fr, o_tok = "Solution: \\boxed{13}", "stop", 3800
            else:
                text, fr, o_tok = "Solution: \\boxed{42}", "stop", 4100 + slot_idx * 50
        else:
            # Late / mixed halt (~k=28 or H=32)
            ans_list = ["42", "99", "17", "42", "55", "42", "17", "99"]
            ans = "42" if slot_idx >= 16 else ans_list[slot_idx % len(ans_list)]
            text, fr, o_tok = f"Solution: \\boxed{{{ans}}}", "stop", 4500 + slot_idx * 40

        lat = 0.015 if self.model == AIGC_MODEL else (0.045 + 0.005 * (slot_idx % 5))
        rec = CallRecord(
            role=role,
            model=self.model,
            key_env="mock_key",
            ok=True,
            prompt_tokens=130,
            output_tokens=o_tok,
            reasoning_tokens=max(0, o_tok - 200),
            total_tokens=130 + o_tok,
            finish_reason=fr,
            latency_s=lat,
        )
        return text, "mock reasoning", rec, {"attempts": 1, "failed_attempts": 0, "timeout_count": 0, "http_429_count": 0}


def configure_p2_live_clients(
    *, dry_run: bool = False, allow_glm_aigc_fallback: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Probe and configure DeepSeek-V4.1 (AigcPro) + GLM-5.3 (JIYUAN primary, optional AigcPro fallback)."""
    if dry_run:
        clients = {
            "deepseek": MockP2Client(AIGC_MODEL, AIGC_HOST),
            "glm53": MockP2Client(TR_MODEL, TR_HOST),
        }
        probe_info = {
            "mode": "dry_run_mock",
            "aigcpro_active": ["mock_aigc"],
            "jiyuan_active": ["mock_jiyuan"],
            "glm_fallback_ready": allow_glm_aigc_fallback,
        }
        return clients, probe_info

    _refresh_hkcu_keys(list(AIGC_KEY_ENVS) + list(JIYUAN_CANDIDATE_KEYS))
    aigc_probe = _probe_openai_keys(f"https://{AIGC_HOST}/v1/chat/completions", AIGC_MODEL, AIGC_KEY_ENVS)
    jy_probe = _probe_openai_keys(f"https://{TR_HOST}/v1/chat/completions", TR_MODEL, JIYUAN_CANDIDATE_KEYS)

    if not aigc_probe["active"]:
        raise RuntimeError(f"AigcPro API_KEY_GUO failed HTTP-200 probe: {aigc_probe}")
    if not allow_glm_aigc_fallback and not jy_probe["active"]:
        raise RuntimeError(f"All JIYUAN keys failed HTTP-200 probe: {jy_probe}")

    glm_aigc_probe = (
        _probe_openai_keys(f"https://{AIGC_HOST}/v1/chat/completions", TR_MODEL, AIGC_KEY_ENVS)
        if allow_glm_aigc_fallback
        else {"active": [], "details": []}
    )
    if allow_glm_aigc_fallback and not glm_aigc_probe["active"]:
        raise RuntimeError(f"AigcPro glm-5.3-flash fallback failed HTTP-200 probe: {glm_aigc_probe}")

    CARE_MODELS[AIGC_MODEL] = {
        "family": "DeepSeek-v4.1",
        "host": AIGC_HOST,
        "api_model": AIGC_MODEL,
        "key_order": tuple(aigc_probe["active"]),
        "timeout": TIMEOUT_S,
        "socket_timeout": SOCKET_TIMEOUT_S,
    }
    if jy_probe["active"]:
        CARE_MODELS[TR_MODEL] = {
            "family": "GLM-5.3",
            "host": TR_HOST,
            "api_model": TR_MODEL,
            "key_order": tuple(jy_probe["active"]),
            "timeout": TIMEOUT_S,
            "socket_timeout": SOCKET_TIMEOUT_S,
        }
    if allow_glm_aigc_fallback:
        CARE_MODELS[AIGC_GLM_ALIAS] = {
            "family": "GLM-5.3",
            "host": AIGC_HOST,
            "api_model": TR_MODEL,
            "key_order": tuple(glm_aigc_probe["active"]),
            "timeout": TIMEOUT_S,
            "socket_timeout": SOCKET_TIMEOUT_S,
        }

    ds_client = _P2TrackedSSEClient(
        model=AIGC_MODEL,
        key_names=tuple(aigc_probe["active"]),
        timeout=TIMEOUT_S,
        socket_timeout_cap=SOCKET_TIMEOUT_S,
        max_reasoning_chars=MAX_REASONING_CHARS,
    )
    jy_client = (
        _P2TrackedSSEClient(
            model=TR_MODEL,
            key_names=tuple(jy_probe["active"]),
            timeout=TIMEOUT_S,
            socket_timeout_cap=SOCKET_TIMEOUT_S,
            max_reasoning_chars=MAX_REASONING_CHARS,
        )
        if jy_probe["active"]
        else None
    )
    if allow_glm_aigc_fallback:
        fb_client = _P2TrackedSSEClient(
            model=AIGC_GLM_ALIAS,
            key_names=tuple(glm_aigc_probe["active"]),
            timeout=TIMEOUT_S,
            socket_timeout_cap=SOCKET_TIMEOUT_S,
            max_reasoning_chars=MAX_REASONING_CHARS,
        )
        glm_client: Any = FallbackGLMClient(jy_client, fb_client, model=TR_MODEL)
    else:
        assert jy_client is not None
        glm_client = jy_client

    clients = {"deepseek": ds_client, "glm53": glm_client}
    probe_info = {
        "mode": "live",
        "aigcpro_active": list(aigc_probe["active"]),
        "aigcpro_details": list(aigc_probe["details"]),
        "jiyuan_active": list(jy_probe["active"]),
        "jiyuan_details": list(jy_probe["details"]),
        "glm_aigc_fallback_active": list(glm_aigc_probe["active"]),
        "glm_aigc_fallback_details": list(glm_aigc_probe["details"]),
    }
    return clients, probe_info


def _generate_p2_tracked_trace(
    prob: CareProblem,
    prob_idx: int,
    arm: str,
    slot_idx: int,
    client: Any,
    *,
    max_drop_retries: int = 1,
) -> dict[str, Any]:
    """Execute one model slot with drop-retry recovery and full P0/PRM-Free/cost enrichment."""
    side = "deepseek" if slot_idx % 2 == 0 else "glm53"
    model = AIGC_MODEL if side == "deepseek" else TR_MODEL
    family = CONSERVATIVE_USD_RATES[model]["family"]
    default_host = CONSERVATIVE_USD_RATES[model]["host"]
    actual_host = default_host
    failover_triggered = False
    prompt = build_math_cot_prompt(prob.problem)

    drop_retries = 0
    failed_attempts = 0
    timeout_count = 0
    http_429_count = 0
    total_attempts = 0
    waste_in = 0
    waste_out = 0
    waste_tot = 0
    last_tr: dict[str, Any] | None = None
    last_rec: CallRecord | None = None

    for attempt in range(max_drop_retries + 1):
        if attempt > 0:
            drop_retries += 1
        role = f"p2|{arm}|{prob_idx}|{slot_idx}"
        text, r_text, rec, meta = client.complete_messages_tracked(
            [{"role": "user", "content": prompt}],
            role=role,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            reasoning_effort="high",
            temperature=0.7,
            top_p=0.95,
            max_reasoning_chars=MAX_REASONING_CHARS,
        )
        total_attempts += int(meta.get("attempts", 1))
        failed_attempts += int(meta.get("failed_attempts", 0))
        timeout_count += int(meta.get("timeout_count", 0))
        http_429_count += int(meta.get("http_429_count", 0))
        actual_host = str(meta.get("host") or actual_host)
        failover_triggered = failover_triggered or bool(meta.get("failover_triggered", False))
        if bool(meta.get("exhausted")) or (
            not rec.ok
            and str(rec.key_env) == "exhausted_or_failed"
            and "AllKeysExhaustedError" in str(rec.error or "")
        ):
            raise AllKeysExhaustedError(
                f"Active client exhausted on {actual_host}/{model} ({prob.problem_id}, {arm}, slot={slot_idx}): {rec.error}"
            )

        tr = _build_trace_dict(prob, model, slot_idx, text, r_text, rec)
        last_tr = tr
        last_rec = rec
        if _is_valid_trace_record(tr):
            break

        waste_in += int(tr.get("prompt_tokens") or 0)
        waste_out += int(tr.get("output_tokens") or 0)
        waste_tot += int(tr.get("total_tokens") or 0)

    if last_tr is None or last_rec is None:
        last_rec = CallRecord(role=f"p2|{arm}|{prob_idx}|{slot_idx}", model=model, key_env="none", ok=False, error="empty")
        last_tr = _build_trace_dict(prob, model, slot_idx, "", "", last_rec)

    last_tr["side"] = side
    last_tr["family"] = family
    last_tr["slot_idx"] = int(slot_idx)
    last_tr["arm"] = arm
    last_tr["trace_key"] = f"{arm}|{prob.problem_id}|slot{slot_idx:02d}"
    last_tr["is_failed_slot"] = not bool(last_tr.get("ok"))

    is_inv = _is_causal_invalid_trace(last_tr)
    last_tr["skip_prm"] = is_inv
    last_tr["ep1_prob"] = 0.0 if is_inv else 1.0
    last_tr["correct"] = (
        False
        if is_inv
        else bool(compare_math_answers(last_tr.get("extracted_answer"), prob.reference_answer, angle_mode="strict") is True)
    )
    last_tr["token_accounting_anomaly"] = bool(last_rec.token_accounting_anomaly)

    usd_all_in = _compute_trace_usd(
        model,
        int(last_tr.get("prompt_tokens") or 0),
        int(last_tr.get("output_tokens") or 0),
        waste_in,
        waste_out,
        host=actual_host,
    )
    last_tr["telemetry"] = {
        "total_attempts": total_attempts,
        "failed_attempts": failed_attempts,
        "timeout_count": timeout_count,
        "http_429_count": http_429_count,
        "drop_retries": drop_retries,
        "retry_waste_prompt_tokens": waste_in,
        "retry_waste_output_tokens": waste_out,
        "retry_waste_total_tokens": waste_tot,
        "key_env": str(last_tr.get("key_env") or "unknown"),
        "host": actual_host,
        "api_model": model,
        "failover_triggered": failover_triggered,
        "usd_all_in": round(usd_all_in, 8),
    }
    return last_tr


def _execute_problem_arm(
    prob: CareProblem,
    prob_idx: int,
    arm: str,
    clients: dict[str, Any],
    slots: _SlotController,
    *,
    decision_cfg: DecisionConfig,
    psafe_schedule: list[int],
    full_schedule: list[int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one (problem, arm) run concurrently with online stopping and serial parity checks."""
    t_prob0 = time.perf_counter()
    traces: list[dict[str, Any]] = []
    weights: list[float] = []
    batch_sizes: list[int] = []
    batch_waits: list[float] = []

    k_now = 0
    k_serial_halt: int | None = None
    final_dec: dict[str, Any] | None = None
    zero_overshoot_violations = 0
    batch_idx = 0

    while k_now < HORIZON:
        if arm == "p2_safe_b8":
            prefix_traces = traces[:k_now] if k_now > 0 else []
            prefix_weights = weights[:k_now] if k_now > 0 else []
            b_info = compute_max_safe_batch_size(
                prefix_traces,
                prefix_weights,
                HORIZON,
                POLICY_SPEC,
                decision_cfg,
                checkable_depths=CHECKABLE_DEPTHS,
                max_batch_size=MAX_BATCH_SIZE,
                slot2_distinct_family=True,
                cluster_mode="v2_online",
                angle_mode="strict",
                include_witness=False,
            )
            b = int(b_info["b_star"])
        elif arm == "protocol_safe_static_b8":
            b = int(psafe_schedule[batch_idx])
        elif arm == "full_batch_8x4":
            b = int(full_schedule[batch_idx])
        else:
            raise ValueError(f"Unknown arm: {arm!r}")

        b = min(b, HORIZON - k_now)
        batch_sizes.append(b)
        slot_indices = list(range(k_now, k_now + b))
        tb0 = time.perf_counter()

        with ThreadPoolExecutor(max_workers=b) as ex:
            futs = []
            for s_idx in slot_indices:
                cli_key = "deepseek" if s_idx % 2 == 0 else "glm53"
                futs.append(
                    (
                        s_idx,
                        ex.submit(
                            slots.run_in_slot,
                            lambda si=s_idx, ck=cli_key: _generate_p2_tracked_trace(
                                prob, prob_idx, arm, si, clients[ck], max_drop_retries=1
                            ),
                        ),
                    )
                )
            batch_traces: list[dict[str, Any]] = []
            batch_slot_walls: list[float] = []
            for _, fut in futs:
                tr, ws, ss, _, _ = fut.result()
                tel = tr["telemetry"]
                tel["queue_wait_s"] = round(float(ws), 4)
                tel["service_s"] = round(float(ss), 4)
                tel["slot_wall_s"] = round(float(ws) + float(ss), 4)
                batch_traces.append(tr)
                batch_slot_walls.append(float(ws) + float(ss))

        batch_waits.append(max(batch_slot_walls) if batch_slot_walls else round(time.perf_counter() - tb0, 4))
        traces.extend(batch_traces)
        weights.extend(float(tr["ep1_prob"]) for tr in batch_traces)

        k_prev = k_now
        k_now += b
        batch_idx += 1

        for check_k in range(k_prev + 1, k_now + 1):
            if check_k not in CHECKABLE_DEPTHS:
                continue
            st = build_prefix_state(
                sanitize_prefix_traces(traces, check_k),
                weights[:check_k],
                horizon=HORIZON,
                k=check_k,
                cluster_mode="v2_online",
                angle_mode="strict",
            )
            dec = evaluate_certified_depth_decision(
                st,
                POLICY_SPEC,
                decision_cfg,
                checkable_depths=CHECKABLE_DEPTHS,
            )
            if dec["action"] != "continue":
                k_serial_halt = int(check_k)
                final_dec = dec
                if arm in ("p2_safe_b8", "protocol_safe_static_b8") and check_k < k_now:
                    zero_overshoot_violations += 1
                break

        if k_serial_halt is not None:
            break

    if k_serial_halt is None or final_dec is None:
        raise AssertionError(f"Arm {arm} on {prob.problem_id} did not halt at horizon={HORIZON}")

    prob_wall_s = round(time.perf_counter() - t_prob0, 4)
    calls_dispatched = len(traces)
    extra_calls = calls_dispatched - int(k_serial_halt)

    # Mandatory serial parity verification (pad unreachable suffix only after k_now for H=32 contract)
    pad_n = HORIZON - calls_dispatched
    pad_trace = {"extracted_answer": None, "skip_prm": True, "is_failed_slot": True, "latency_s": 0.0, "total_tokens": 0}
    ser_traces = traces + [dict(pad_trace) for _ in range(pad_n)]
    ser_weights = weights + [0.0] * pad_n
    ser_res = simulate_serial_certified_path(
        ser_traces,
        ser_weights,
        POLICY_SPEC,
        decision_cfg,
        checkable_depths=CHECKABLE_DEPTHS,
        cluster_mode="v2_online",
        angle_mode="strict",
    )
    ser_action = "accept" if ser_res["accepted"] else "reject"
    serial_mismatch = int(
        int(ser_res["k_used"]) != int(k_serial_halt)
        or ser_action != str(final_dec["action"])
        or ser_res["canonical_answer"] != final_dec["canonical_answer"]
    )

    accepted = bool(final_dec["action"] == "accept")
    correct = False
    winner_extracted: str | None = None
    if accepted and final_dec["canonical_answer"] is not None:
        san = sanitize_prefix_traces(traces, k_serial_halt)
        canons = _prefix_canons(san, cluster_mode="v2_online", angle_mode="strict")
        for tr_i, can in zip(san, canons, strict=True):
            if can == final_dec["canonical_answer"]:
                winner_extracted = tr_i.get("extracted_answer")
                break
        if winner_extracted is None:
            winner_extracted = str(final_dec["canonical_answer"])
        correct = bool(compare_math_answers(winner_extracted, prob.reference_answer, angle_mode="strict") is True)

    dispatched_tok = sum(int(tr.get("total_tokens") or 0) for tr in traces)
    waste_tok = sum(int(tr["telemetry"]["retry_waste_total_tokens"]) for tr in traces)
    tok_serial = sum(int(tr.get("total_tokens") or 0) for tr in traces[:k_serial_halt])
    usd_all_in = sum(float(tr["telemetry"]["usd_all_in"]) for tr in traces)
    usd_serial = sum(float(tr["telemetry"]["usd_all_in"]) for tr in traces[:k_serial_halt])

    run_record: dict[str, Any] = {
        "problem_id": prob.problem_id,
        "question_group_id": prob.question_group_id,
        "source": prob.source,
        "difficulty_tag": prob.difficulty_tag,
        "arm": arm,
        "k_serial": int(k_serial_halt),
        "calls_dispatched": int(calls_dispatched),
        "extra_calls": int(extra_calls),
        "n_rounds": len(batch_sizes),
        "batch_sizes": batch_sizes,
        "problem_wall_s": prob_wall_s,
        "batch_wait_sum_s": round(float(sum(batch_waits)), 4),
        "accepted": accepted,
        "correct": correct,
        "final_action": str(final_dec["action"]),
        "exit_reason": str(final_dec["exit_reason"]),
        "canonical_answer": final_dec["canonical_answer"],
        "winner_extracted": winner_extracted,
        "zero_overshoot_violations": int(zero_overshoot_violations),
        "serial_decision_mismatches": int(serial_mismatch),
        "tokens_dispatched": int(dispatched_tok),
        "retry_waste_tokens": int(waste_tok),
        "tokens_all_in": int(dispatched_tok + waste_tok),
        "tokens_overshoot": int(dispatched_tok - tok_serial),
        "usd_all_in": round(float(usd_all_in), 8),
        "usd_overshoot": round(float(max(0.0, usd_all_in - usd_serial)), 8),
        "http_429_count": sum(int(tr["telemetry"]["http_429_count"]) for tr in traces),
        "drop_retries": sum(int(tr["telemetry"]["drop_retries"]) for tr in traces),
        "timeout_count": sum(int(tr["telemetry"]["timeout_count"]) for tr in traces),
        "failed_slot_count": sum(1 for tr in traces if tr.get("is_failed_slot")),
        "token_accounting_anomalies": sum(1 for tr in traces if tr.get("token_accounting_anomaly")),
        "total_attempts": sum(int(tr["telemetry"]["total_attempts"]) for tr in traces),
    }
    return run_record, traces


def _paired_stats(a_minus_b: np.ndarray, *, seed: int = 42, n_boot: int = 2000) -> dict[str, Any]:
    arr = np.asarray(a_minus_b, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0}
    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    p_t: float | None = None
    if n > 1 and sd_d > 1e-12:
        t_stat = mean_d / (sd_d / math.sqrt(n))
        p_t = float(2.0 * student_t.sf(abs(t_stat), df=n - 1))
    p_wilcox: float | None = None
    if n > 0 and np.any(np.abs(arr) > 1e-12):
        try:
            _, pw = wilcoxon(arr)
            p_wilcox = float(pw)
        except ValueError:
            p_wilcox = None

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "mean_diff": _rf(mean_d, 4),
        "sd_diff": _rf(sd_d, 4),
        "ci95": [_rf(float(ci_lo), 4), _rf(float(ci_hi), 4)],
        "p_paired_t": float(f"{p_t:.4e}") if p_t is not None else None,
        "p_wilcoxon": float(f"{p_wilcox:.4e}") if p_wilcox is not None else None,
    }


def _pad_traces_for_replay(seq: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[float]]:
    pad_n = HORIZON - len(seq)
    pad_tr = {"extracted_answer": None, "skip_prm": True, "is_failed_slot": True, "latency_s": 0.0, "total_tokens": 0}
    padded = list(seq) + [dict(pad_tr) for _ in range(max(0, pad_n))]
    weights = [float(tr.get("ep1_prob") or 0.0) for tr in seq] + [0.0] * max(0, pad_n)
    return padded, weights


def _slot_wall_latency(tr: dict[str, Any]) -> float:
    tel = tr.get("telemetry") or {}
    return float(tel.get("slot_wall_s") if tel.get("slot_wall_s") is not None else (tr.get("latency_s") or 0.0))


def compute_coupled_same_stream_replay(
    run_rows: list[dict[str, Any]],
    trace_rows: list[dict[str, Any]],
    *,
    tau: float,
) -> dict[str, Any]:
    """Counterfactual zero-extra-API replay on the exact realized per-problem live trace streams."""
    cfg = DecisionConfig(tau=float(tau))
    psafe_sched = [
        int(x)
        for x in compute_protocol_safe_static_schedule(
            HORIZON,
            POLICY_SPEC,
            cfg,
            checkable_depths=CHECKABLE_DEPTHS,
            max_batch_size=MAX_BATCH_SIZE,
            slot2_distinct_family=True,
        )["schedule"]
    ]
    traces_by_pa: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for tr in trace_rows:
        traces_by_pa[(str(tr["problem_id"]), str(tr["arm"]))].append(tr)
    for pa_key in list(traces_by_pa):
        traces_by_pa[pa_key].sort(key=lambda x: int(x["slot_idx"]))

    out: dict[str, Any] = {"tau": float(tau), "protocol_safe_static_schedule": psafe_sched}

    # A. On p2_safe_b8 live traces: evaluate exact protocol_safe_static_b8 wait & rounds on the same stream
    safe_runs = sorted([r for r in run_rows if str(r["arm"]) == "p2_safe_b8"], key=lambda x: str(x["problem_id"]))
    w_diff_safe_stream: list[float] = []
    r_diff_safe_stream: list[float] = []
    mismatches_a = 0
    for r in safe_runs:
        pid = str(r["problem_id"])
        seq = traces_by_pa.get((pid, "p2_safe_b8"), [])
        if len(seq) < int(r["k_serial"]):
            continue
        padded, ws = _pad_traces_for_replay(seq)
        res_ps = simulate_fixed_batch_schedule_path(
            padded,
            ws,
            POLICY_SPEC,
            cfg,
            batch_schedule=psafe_sched,
            checkable_depths=CHECKABLE_DEPTHS,
            cluster_mode="v2_online",
            angle_mode="strict",
            trace_latency_fn=_slot_wall_latency,
        )
        if int(res_ps["k_used"]) != int(r["k_serial"]) or int(res_ps["extra_calls"]) != 0:
            mismatches_a += 1
        w_diff_safe_stream.append(float(res_ps["batch_wait_s"]) - float(r["batch_wait_sum_s"]))
        r_diff_safe_stream.append(float(res_ps["n_rounds"]) - float(r["n_rounds"]))

    if w_diff_safe_stream:
        wd_a = np.asarray(w_diff_safe_stream, dtype=np.float64)
        rd_a = np.asarray(r_diff_safe_stream, dtype=np.float64)
        out["on_p2_safe_b8_traces"] = {
            "n_problems": int(wd_a.size),
            "replay_mismatches": mismatches_a,
            "wait_saved_vs_psafe_s": {**_paired_stats(wd_a), **_paired_power_stats(wd_a)},
            "rounds_saved_vs_psafe": {**_paired_stats(rd_a), **_paired_power_stats(rd_a)},
        }

    # B. On full_batch_8x4 live traces: compare p2_safe_b8, protocol_safe_static_b8, and full_batch_8x4 on same traces
    full_runs = sorted([r for r in run_rows if str(r["arm"]) == "full_batch_8x4"], key=lambda x: str(x["problem_id"]))
    w_diff_fb: list[float] = []
    r_diff_fb: list[float] = []
    calls_diff_fb: list[float] = []
    tok_diff_fb: list[float] = []
    usd_diff_fb: list[float] = []
    mismatches_b = 0
    for r in full_runs:
        pid = str(r["problem_id"])
        seq = traces_by_pa.get((pid, "full_batch_8x4"), [])
        if len(seq) < int(r["k_serial"]):
            continue
        padded, ws = _pad_traces_for_replay(seq)
        res_p2 = simulate_safe_parallel_path(
            padded,
            ws,
            POLICY_SPEC,
            cfg,
            checkable_depths=CHECKABLE_DEPTHS,
            max_batch_size=MAX_BATCH_SIZE,
            slot2_distinct_family=True,
            cluster_mode="v2_online",
            angle_mode="strict",
            trace_latency_fn=_slot_wall_latency,
            verify_against_serial=False,
        )
        res_ps = simulate_fixed_batch_schedule_path(
            padded,
            ws,
            POLICY_SPEC,
            cfg,
            batch_schedule=psafe_sched,
            checkable_depths=CHECKABLE_DEPTHS,
            cluster_mode="v2_online",
            angle_mode="strict",
            trace_latency_fn=_slot_wall_latency,
        )
        k_ser = int(r["k_serial"])
        if (
            int(res_p2["k_used"]) != k_ser
            or int(res_ps["k_used"]) != k_ser
            or int(res_p2["extra_calls"]) != 0
            or int(res_ps["extra_calls"]) != 0
        ):
            mismatches_b += 1
        w_diff_fb.append(float(res_ps["batch_wait_s"]) - float(res_p2["batch_wait_s"]))
        r_diff_fb.append(float(res_ps["n_rounds"]) - float(res_p2["n_rounds"]))
        calls_diff_fb.append(float(len(seq) - k_ser))
        tok_all_full = sum(int(tr.get("total_tokens") or 0) + int((tr.get("telemetry") or {}).get("retry_waste_total_tokens") or 0) for tr in seq)
        tok_all_p2 = sum(int(tr.get("total_tokens") or 0) + int((tr.get("telemetry") or {}).get("retry_waste_total_tokens") or 0) for tr in seq[:k_ser])
        usd_all_full = sum(float((tr.get("telemetry") or {}).get("usd_all_in") or 0.0) for tr in seq)
        usd_all_p2 = sum(float((tr.get("telemetry") or {}).get("usd_all_in") or 0.0) for tr in seq[:k_ser])
        tok_diff_fb.append(float(tok_all_full - tok_all_p2))
        usd_diff_fb.append(float(usd_all_full - usd_all_p2))

    if w_diff_fb:
        wd_b = np.asarray(w_diff_fb, dtype=np.float64)
        rd_b = np.asarray(r_diff_fb, dtype=np.float64)
        cd_b = np.asarray(calls_diff_fb, dtype=np.float64)
        td_b = np.asarray(tok_diff_fb, dtype=np.float64)
        ud_b = np.asarray(usd_diff_fb, dtype=np.float64)
        out["on_full_batch_8x4_traces"] = {
            "n_problems": int(wd_b.size),
            "replay_mismatches": mismatches_b,
            "p2_wait_saved_vs_psafe_s": {**_paired_stats(wd_b), **_paired_power_stats(wd_b)},
            "p2_rounds_saved_vs_psafe": {**_paired_stats(rd_b), **_paired_power_stats(rd_b)},
            "p2_calls_saved_vs_full_batch": {**_paired_stats(cd_b), **_paired_power_stats(cd_b)},
            "p2_tokens_saved_vs_full_batch": {**_paired_stats(td_b), **_paired_power_stats(td_b)},
            "p2_usd_saved_vs_full_batch": {**_paired_stats(ud_b), **_paired_power_stats(ud_b)},
        }

    return out


def summarize_split(
    split_name: str,
    *,
    out_dir: Path = OUT_DIR,
    tau: float | None = None,
) -> dict[str, Any]:
    """Aggregate live metrics, coupled counterfactual replay, provider/host health, TSV, and projection."""
    eff_tau = float(tau if tau is not None else (PLANB_TAU if split_name in ("main100_hard", "dry_run_planb") else TAU))
    runs_path = out_dir / f"{split_name}_runs.jsonl"
    traces_path = out_dir / f"{split_name}_traces.jsonl"
    if not runs_path.is_file():
        raise FileNotFoundError(f"Missing runs JSONL: {runs_path}")

    run_rows = load_jsonl(runs_path)
    trace_rows = load_jsonl(traces_path) if traces_path.is_file() else []
    by_arm: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in run_rows:
        by_arm[str(r["arm"])].append(r)

    arm_summaries: dict[str, Any] = {}
    for arm in ARMS:
        rows = sorted(by_arm.get(arm, []), key=lambda x: str(x["problem_id"]))
        n_arm = len(rows)
        if n_arm == 0:
            arm_summaries[arm] = {"n_problems": 0}
            continue
        walls = np.asarray([float(r["problem_wall_s"]) for r in rows], dtype=np.float64)
        bwaits = np.asarray([float(r["batch_wait_sum_s"]) for r in rows], dtype=np.float64)
        n_acc = sum(1 for r in rows if r["accepted"])
        n_cor = sum(1 for r in rows if r["accepted"] and r["correct"])
        arm_summaries[arm] = {
            "n_problems": n_arm,
            "mean_k_serial": _rf(float(np.mean([r["k_serial"] for r in rows])), 3),
            "mean_calls_dispatched": _rf(float(np.mean([r["calls_dispatched"] for r in rows])), 3),
            "mean_extra_calls": _rf(float(np.mean([r["extra_calls"] for r in rows])), 3),
            "mean_rounds": _rf(float(np.mean([r["n_rounds"] for r in rows])), 3),
            "problem_wall_mean_s": _rf(float(np.mean(walls)), 3),
            "problem_wall_p95_s": _rf(float(np.percentile(walls, 95)), 3),
            "batch_wait_sum_mean_s": _rf(float(np.mean(bwaits)), 3),
            "batch_wait_sum_p95_s": _rf(float(np.percentile(bwaits, 95)), 3),
            "mean_tokens_dispatched": _rf(float(np.mean([r["tokens_dispatched"] for r in rows])), 1),
            "mean_retry_waste_tokens": _rf(float(np.mean([r["retry_waste_tokens"] for r in rows])), 1),
            "mean_total_tokens_incl_retry": _rf(float(np.mean([r["tokens_all_in"] for r in rows])), 1),
            "mean_usd_all_in": _rf(float(np.mean([r["usd_all_in"] for r in rows])), 6),
            "total_usd_all_in": _rf(float(np.sum([r["usd_all_in"] for r in rows])), 4),
            "cov_pct": _rf(100.0 * n_acc / n_arm, 2),
            "risk_pct": _rf(100.0 * (n_acc - n_cor) / n_acc, 2) if n_acc > 0 else 0.0,
            "c100_pct": _rf(100.0 * n_cor / n_arm, 2),
            "zero_overshoot_violations": sum(int(r["zero_overshoot_violations"]) for r in rows),
            "serial_decision_mismatches": sum(int(r["serial_decision_mismatches"]) for r in rows),
        }

    # Paired comparisons on problems where both compared arms finished
    by_pid_arm = {(str(r["problem_id"]), str(r["arm"])): r for r in run_rows}
    all_pids = sorted({str(r["problem_id"]) for r in run_rows})
    p_safe_vs_static = [pid for pid in all_pids if (pid, "p2_safe_b8") in by_pid_arm and (pid, "protocol_safe_static_b8") in by_pid_arm]
    p_safe_vs_full = [pid for pid in all_pids if (pid, "p2_safe_b8") in by_pid_arm and (pid, "full_batch_8x4") in by_pid_arm]

    paired = {
        "p2_safe_b8_vs_protocol_safe_static_b8": {
            "batch_wait_sum_saved_s": _paired_stats(
                np.asarray([by_pid_arm[(p, "protocol_safe_static_b8")]["batch_wait_sum_s"] - by_pid_arm[(p, "p2_safe_b8")]["batch_wait_sum_s"] for p in p_safe_vs_static])
            ),
            "problem_wall_saved_s": _paired_stats(
                np.asarray([by_pid_arm[(p, "protocol_safe_static_b8")]["problem_wall_s"] - by_pid_arm[(p, "p2_safe_b8")]["problem_wall_s"] for p in p_safe_vs_static])
            ),
            "rounds_saved": _paired_stats(
                np.asarray([by_pid_arm[(p, "protocol_safe_static_b8")]["n_rounds"] - by_pid_arm[(p, "p2_safe_b8")]["n_rounds"] for p in p_safe_vs_static])
            ),
            "extra_calls_diff": _paired_stats(
                np.asarray([by_pid_arm[(p, "p2_safe_b8")]["extra_calls"] - by_pid_arm[(p, "protocol_safe_static_b8")]["extra_calls"] for p in p_safe_vs_static])
            ),
        },
        "p2_safe_b8_vs_full_batch_8x4": {
            "tokens_all_in_saved": _paired_stats(
                np.asarray([by_pid_arm[(p, "full_batch_8x4")]["tokens_all_in"] - by_pid_arm[(p, "p2_safe_b8")]["tokens_all_in"] for p in p_safe_vs_full])
            ),
            "usd_all_in_saved": _paired_stats(
                np.asarray([by_pid_arm[(p, "full_batch_8x4")]["usd_all_in"] - by_pid_arm[(p, "p2_safe_b8")]["usd_all_in"] for p in p_safe_vs_full])
            ),
            "calls_dispatched_saved": _paired_stats(
                np.asarray([by_pid_arm[(p, "full_batch_8x4")]["calls_dispatched"] - by_pid_arm[(p, "p2_safe_b8")]["calls_dispatched"] for p in p_safe_vs_full])
            ),
            "batch_wait_sum_saved_s": _paired_stats(
                np.asarray([by_pid_arm[(p, "full_batch_8x4")]["batch_wait_sum_s"] - by_pid_arm[(p, "p2_safe_b8")]["batch_wait_sum_s"] for p in p_safe_vs_full])
            ),
        },
    }

    coupled = compute_coupled_same_stream_replay(run_rows, trace_rows, tau=eff_tau)

    # Provider and host operational telemetry
    tot_attempts = sum(int(r.get("total_attempts", 0)) for r in run_rows)
    tot_calls = sum(int(r["calls_dispatched"]) for r in run_rows)
    by_model: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_host: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for tr in trace_rows:
        by_model[str(tr.get("model"))].append(tr)
        by_host[str((tr.get("telemetry") or {}).get("host") or "unknown")].append(tr)

    def _agg_trace_group(grp: list[dict[str, Any]]) -> dict[str, Any]:
        lats = np.asarray([float(tr.get("latency_s") or 0.0) for tr in grp], dtype=np.float64)
        out_toks = np.asarray([float(tr.get("output_tokens") or 0.0) for tr in grp], dtype=np.float64)
        return {
            "n_traces": len(grp),
            "mean_latency_s": _rf(float(np.mean(lats)), 2),
            "p95_latency_s": _rf(float(np.percentile(lats, 95)), 2),
            "mean_output_tokens": _rf(float(np.mean(out_toks)), 1),
            "trunc_count": sum(1 for tr in grp if tr.get("is_length_truncated")),
            "failed_count": sum(1 for tr in grp if tr.get("is_failed_slot")),
            "http_429_count": sum(int((tr.get("telemetry") or {}).get("http_429_count", 0)) for tr in grp),
            "drop_retries": sum(int((tr.get("telemetry") or {}).get("drop_retries", 0)) for tr in grp),
            "total_usd": _rf(sum(float((tr.get("telemetry") or {}).get("usd_all_in", 0.0)) for tr in grp), 4),
        }

    provider_stats = {mdl: _agg_trace_group(trs) for mdl, trs in sorted(by_model.items())}
    host_stats = {hst: _agg_trace_group(trs) for hst, trs in sorted(by_host.items())}

    op_health = {
        "total_calls_dispatched": tot_calls,
        "total_attempts": tot_attempts,
        "http_429_count": sum(int(r.get("http_429_count", 0)) for r in run_rows),
        "http_429_rate_per_call": _rf(sum(int(r.get("http_429_count", 0)) for r in run_rows) / max(1, tot_calls), 4),
        "drop_retries": sum(int(r.get("drop_retries", 0)) for r in run_rows),
        "timeout_count": sum(int(r.get("timeout_count", 0)) for r in run_rows),
        "failed_slot_count": sum(int(r.get("failed_slot_count", 0)) for r in run_rows),
        "token_accounting_anomalies": sum(int(r.get("token_accounting_anomalies", 0)) for r in run_rows),
        "failover_triggered_count": sum(1 for tr in trace_rows if (tr.get("telemetry") or {}).get("failover_triggered")),
        "zero_overshoot_violations": sum(int(r["zero_overshoot_violations"]) for r in run_rows),
        "serial_decision_mismatches": sum(int(r["serial_decision_mismatches"]) for r in run_rows),
        "per_model": provider_stats,
        "per_host": host_stats,
    }

    # Projection to N=100 from observed per-problem means
    per_prob_usd_3arms = sum(float(arm_summaries[a].get("mean_usd_all_in") or 0.0) for a in ARMS)
    per_prob_wall_3arms = sum(float(arm_summaries[a].get("problem_wall_mean_s") or 0.0) for a in ARMS)
    projection = {
        "n_problems": 100,
        "projected_3arm_usd_all_in_conservative": _rf(100.0 * per_prob_usd_3arms, 2),
        "projected_3arm_wall_hours_w1": _rf((100.0 * per_prob_wall_3arms) / 3600.0, 2),
        "projected_3arm_wall_hours_w2": _rf((100.0 * per_prob_wall_3arms) / 7200.0, 2),
        "projected_3arm_wall_hours_w3": _rf((100.0 * per_prob_wall_3arms) / 10800.0, 2),
    }

    lock_ref = PLANB_LOCK_PATH if (split_name in ("main100_hard", "dry_run_planb") and PLANB_LOCK_PATH.is_file()) else LOCK_PATH
    summary = {
        "schema_version": "wp19_p2_live_summary_v2",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "split": split_name,
        "provenance": build_provenance_manifest(
            code_paths=[__file__],
            input_paths={"protocol_lock": lock_ref, "runs": runs_path},
            config={"split": split_name, "tau": eff_tau, "horizon": HORIZON, "max_batch_size": MAX_BATCH_SIZE},
        ),
        "arm_summaries": arm_summaries,
        "paired_comparisons": paired,
        "coupled_same_stream_replay": coupled,
        "operational_health": op_health,
        "main100_projection": projection,
    }
    _write_json_atomic(out_dir / f"{split_name}_summary.json", summary)

    # Compact TSV export
    tsv_cols = [
        "problem_id",
        "source",
        "arm",
        "k_serial",
        "calls_dispatched",
        "extra_calls",
        "n_rounds",
        "problem_wall_s",
        "batch_wait_sum_s",
        "accepted",
        "correct",
        "tokens_all_in",
        "usd_all_in",
        "zero_overshoot_violations",
        "serial_decision_mismatches",
        "http_429_count",
        "failed_slot_count",
    ]
    tsv_lines = ["\t".join(tsv_cols)]
    for r in sorted(run_rows, key=lambda x: (str(x["problem_id"]), str(x["arm"]))):
        tsv_lines.append("\t".join(str(r.get(c, "")) for c in tsv_cols))
    _write_text_atomic(out_dir / f"{split_name}_runs.tsv", "\n".join(tsv_lines) + "\n")
    return summary


def run_schedule_stage(
    *,
    split_name: str,
    problems: list[CareProblem],
    clients: dict[str, Any],
    probe_info: dict[str, Any],
    out_dir: Path,
    problem_workers: int,
    max_api_concurrency: int,
    resume: bool,
    overwrite: bool = False,
    tau: float | None = None,
) -> dict[str, Any]:
    """Run paired 3-arm balanced Latin-square schedule with atomic per-(problem, arm) checkpointing."""
    eff_tau = float(tau if tau is not None else (PLANB_TAU if split_name in ("main100_hard", "dry_run_planb") else TAU))
    decision_cfg = DecisionConfig(tau=eff_tau)
    psafe_info = compute_protocol_safe_static_schedule(
        HORIZON,
        POLICY_SPEC,
        decision_cfg,
        checkable_depths=CHECKABLE_DEPTHS,
        max_batch_size=MAX_BATCH_SIZE,
        slot2_distinct_family=True,
    )
    psafe_schedule = [int(x) for x in psafe_info["schedule"]]
    full_schedule = [MAX_BATCH_SIZE] * (HORIZON // MAX_BATCH_SIZE)

    runs_path = out_dir / f"{split_name}_runs.jsonl"
    traces_path = out_dir / f"{split_name}_traces.jsonl"
    status_path = out_dir / f"{split_name}_status.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_runs: list[dict[str, Any]] = []
    existing_traces: list[dict[str, Any]] = []
    if runs_path.is_file():
        if resume:
            existing_runs = load_jsonl(runs_path)
            existing_traces = load_jsonl(traces_path) if traces_path.is_file() else []
        elif overwrite:
            runs_path.unlink()
            if traces_path.is_file():
                traces_path.unlink()
        else:
            raise FileExistsError(f"Refusing to overwrite {runs_path} without --resume")

    prob_by_id = {p.problem_id: p for p in problems}
    prob_idx_by_id = {p.problem_id: idx for idx, p in enumerate(problems)}
    schedule = build_balanced_latin_schedule([p.problem_id for p in problems], ARMS)

    done_pairs = {(str(r["problem_id"]), str(r["arm"])) for r in existing_runs}
    pending = [item for item in schedule if (item["problem_id"], item["arm"]) not in done_pairs]
    print(
        f"[p2-live:{split_name}] total_pairs={len(schedule)} cached={len(done_pairs)} pending={len(pending)} "
        f"workers={problem_workers} max_api_conc={max_api_concurrency} probe={probe_info}",
        flush=True,
    )

    slots = _SlotController(max_api_concurrency)
    io_lock = threading.Lock()
    runs_list = list(existing_runs)
    traces_list = list(existing_traces)

    if pending:
        # Continuous Latin-square sliding pool: never wait on straggler wave barriers while guaranteeing
        # <= 1 active arm per problem_id and strict Latin-square priority dispatch order.
        remaining = sorted(
            pending,
            key=lambda it: (int(it["block_idx"]), int(it["wave"]), int(it["row_in_block"])),
        )
        max_workers = max(1, min(int(problem_workers), len(remaining)))

        def _run_one(item: dict[str, Any]) -> None:
            pid = str(item["problem_id"])
            arm = str(item["arm"])
            run_rec, trs = _execute_problem_arm(
                prob_by_id[pid],
                prob_idx_by_id[pid],
                arm,
                clients,
                slots,
                decision_cfg=decision_cfg,
                psafe_schedule=psafe_schedule,
                full_schedule=full_schedule,
            )
            run_rec["block_idx"] = int(item["block_idx"])
            run_rec["wave"] = int(item["wave"])
            with io_lock:
                runs_list.append(run_rec)
                traces_list.extend(trs)
                write_jsonl(runs_path, runs_list)
                write_jsonl(traces_path, traces_list)
                n_done = len(runs_list)
                _write_json_atomic(
                    status_path,
                    {
                        "split": split_name,
                        "updated_utc": dt.datetime.now(dt.UTC).isoformat(),
                        "completed_pairs": n_done,
                        "target_pairs": len(schedule),
                        "probe": probe_info,
                    },
                )
            print(
                f"  [done {n_done}/{len(schedule)}] {pid} | {arm:24s} | k={run_rec['k_serial']:2d} "
                f"calls={run_rec['calls_dispatched']:2d} ex={run_rec['extra_calls']:2d} r={run_rec['n_rounds']:2d} "
                f"wall={run_rec['problem_wall_s']:.2f}s wait={run_rec['batch_wait_sum_s']:.2f}s "
                f"tok={run_rec['tokens_all_in']} usd=${run_rec['usd_all_in']:.4f} 429={run_rec['http_429_count']}",
                flush=True,
            )

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            in_flight: dict[Future[None], str] = {}
            active_pids: set[str] = set()
            while remaining or in_flight:
                while remaining and len(in_flight) < max_workers:
                    next_idx = next(
                        (i for i, it in enumerate(remaining) if str(it["problem_id"]) not in active_pids),
                        None,
                    )
                    if next_idx is None:
                        break
                    it = remaining.pop(next_idx)
                    pid = str(it["problem_id"])
                    active_pids.add(pid)
                    in_flight[ex.submit(_run_one, it)] = pid
                if not in_flight:
                    break
                done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    pid_done = in_flight.pop(fut)
                    active_pids.discard(pid_done)
                    try:
                        fut.result()
                    except AllKeysExhaustedError:
                        remaining.clear()
                        for pending_fut in list(in_flight):
                            pending_fut.cancel()
                        raise

    return summarize_split(split_name, out_dir=out_dir, tau=eff_tau)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WP19 P2 randomized live confirmation runner")
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "build-dataset",
            "build-planb-dataset",
            "dry-run-mock",
            "dry-run-planb",
            "smoke-live",
            "main100",
            "main100-hard",
            "summarize",
        ),
    )
    parser.add_argument("--split", choices=("smoke10", "main100", "main100_hard", "dry_run_mock", "dry_run_planb"), default=None)
    parser.add_argument("--limit", type=int, default=None, help="Optional problem limit")
    parser.add_argument("--problem-workers", type=int, default=1)
    parser.add_argument("--max-api-concurrency", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite-dry-run", action="store_true")
    parser.add_argument("--confirm-main100", action="store_true")
    parser.add_argument("--confirm-planb", action="store_true")
    args = parser.parse_args(argv)

    if args.stage == "build-dataset":
        lock = build_p2_live_dataset(overwrite=True)
        print(json.dumps(lock["dataset"], indent=2, ensure_ascii=False))
        return 0

    if args.stage == "build-planb-dataset":
        lock = build_planb_hard100_dataset(overwrite=True)
        print(json.dumps(lock["dataset"], indent=2, ensure_ascii=False))
        return 0

    if args.stage == "summarize":
        sp = args.split or "smoke10"
        summary = summarize_split(sp)
        print(json.dumps(summary["arm_summaries"], indent=2, ensure_ascii=False))
        return 0

    if args.stage == "dry-run-mock":
        problems = load_split_problems("smoke10", limit=args.limit or 6)
        clients, probe_info = configure_p2_live_clients(dry_run=True)
        summary = run_schedule_stage(
            split_name="dry_run_mock",
            problems=problems,
            clients=clients,
            probe_info=probe_info,
            out_dir=OUT_DIR,
            problem_workers=max(1, args.problem_workers),
            max_api_concurrency=max(8, args.max_api_concurrency),
            resume=args.resume,
            overwrite=True if not args.resume else args.overwrite_dry_run,
            tau=TAU,
        )
        print(json.dumps(summary["arm_summaries"], indent=2, ensure_ascii=False))
        return 0

    if args.stage == "dry-run-planb":
        problems = load_split_problems("main100_hard", limit=args.limit or 6)
        clients, probe_info = configure_p2_live_clients(dry_run=True, allow_glm_aigc_fallback=True)
        summary = run_schedule_stage(
            split_name="dry_run_planb",
            problems=problems,
            clients=clients,
            probe_info=probe_info,
            out_dir=OUT_DIR,
            problem_workers=max(1, args.problem_workers),
            max_api_concurrency=max(8, args.max_api_concurrency),
            resume=args.resume,
            overwrite=True if not args.resume else args.overwrite_dry_run,
            tau=PLANB_TAU,
        )
        print(json.dumps(summary["arm_summaries"], indent=2, ensure_ascii=False))
        return 0

    if args.stage == "smoke-live":
        problems = load_split_problems("smoke10", limit=args.limit)
        clients, probe_info = configure_p2_live_clients(dry_run=False)
        summary = run_schedule_stage(
            split_name="smoke10",
            problems=problems,
            clients=clients,
            probe_info=probe_info,
            out_dir=OUT_DIR,
            problem_workers=max(1, args.problem_workers),
            max_api_concurrency=max(8, args.max_api_concurrency),
            resume=args.resume,
            overwrite=False,
            tau=TAU,
        )
        print(json.dumps(summary["arm_summaries"], indent=2, ensure_ascii=False))
        return 0

    if args.stage == "main100":
        if not args.confirm_main100:
            raise SystemExit("Refusing --stage main100 without explicit --confirm-main100 gate.")
        smoke_sum_path = OUT_DIR / "smoke10_summary.json"
        if not smoke_sum_path.is_file():
            raise SystemExit(f"Missing required preflight summary: {smoke_sum_path}")
        smoke_sum = json.loads(smoke_sum_path.read_text(encoding="utf-8"))
        op = smoke_sum.get("operational_health", {})
        if int(op.get("zero_overshoot_violations", 1)) != 0 or int(op.get("serial_decision_mismatches", 1)) != 0:
            raise SystemExit(f"Refusing main100: smoke10 failed invariance gate: {op}")
        problems = load_split_problems("main100", limit=args.limit)
        clients, probe_info = configure_p2_live_clients(dry_run=False)
        summary = run_schedule_stage(
            split_name="main100",
            problems=problems,
            clients=clients,
            probe_info=probe_info,
            out_dir=OUT_DIR,
            problem_workers=max(1, args.problem_workers),
            max_api_concurrency=max(8, args.max_api_concurrency),
            resume=args.resume,
            overwrite=False,
            tau=TAU,
        )
        print(json.dumps(summary["arm_summaries"], indent=2, ensure_ascii=False))
        return 0

    if args.stage == "main100-hard":
        if not args.confirm_planb:
            raise SystemExit("Refusing --stage main100-hard without explicit --confirm-planb gate.")
        problems = load_split_problems("main100_hard", limit=args.limit)
        clients, probe_info = configure_p2_live_clients(dry_run=False, allow_glm_aigc_fallback=True)
        summary = run_schedule_stage(
            split_name="main100_hard",
            problems=problems,
            clients=clients,
            probe_info=probe_info,
            out_dir=OUT_DIR,
            problem_workers=max(1, args.problem_workers),
            max_api_concurrency=max(8, args.max_api_concurrency),
            resume=args.resume,
            overwrite=False,
            tau=PLANB_TAU,
        )
        print(json.dumps(summary["arm_summaries"], indent=2, ensure_ascii=False))
        return 0

    raise ValueError(f"Unhandled stage: {args.stage}")


if __name__ == "__main__":
    raise SystemExit(main())
