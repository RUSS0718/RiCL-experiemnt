"""WP20 Phase 2: Frontier Non-Saturated Live Evaluation (BeyondAIME + AIME24 + AIME25).

Balanced 4x4 Latin-square 4-arm comparison under locked flagship multi-checkpoint PACT:
  1. ``p2_safe_b8_multickpt``: Adaptive maximal safe parallelism ``b*(h_k) <= 8`` (0 extra calls)
  2. ``protocol_safe_static_multickpt``: Locked flagship protocol-safe static schedule (0 extra calls)
  3. ``full_batch_8x4_multickpt``: Full-batch static ``[8, 8, 8, 8]`` under flagship stopping rule
  4. ``fixed_k8_selective``: Matched-tau ``Exact_Stop((2, 4, 6, 8), H=8)`` via ``b*(h_k) <= 8``

Strict routing:
  - Even slots (slot_idx % 2 == 0): ``deepseek-v4.1-flash`` via ``eo.aigcpro.org`` (``API_KEY_GUO``)
  - Odd slots (slot_idx % 2 == 1): ``glm-5.3-flash`` via ``tokenrhythm.studio`` (``JIYUAN_1..3``)
  - Never falls back to Sophnet.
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
import random
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ricl_experiment.baselines.cisc import build_math_cot_prompt
from ricl_experiment.care_study.client_pool import CARE_MODELS
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.datasets.manifest import normalize_problem, problem_fingerprint
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError, CallRecord
from ricl_experiment.pact.baselines_p1 import _prefix_canons
from ricl_experiment.pact.certification import build_provenance_manifest
from ricl_experiment.pact.fixed_resource import (
    audit_naive_counting_vs_bstar,
    compute_naive_binary_counting_batch,
    evaluate_fixed_resource_productivity,
)
from ricl_experiment.pact.math_equivalence import compare_math_answers
from ricl_experiment.pact.policy_engine import (
    DecisionConfig,
    PolicySpec,
    build_prefix_state,
    sanitize_prefix_traces,
)
from ricl_experiment.pact.safe_parallel import (
    compute_max_safe_batch_size,
    evaluate_certified_depth_decision,
    simulate_serial_certified_path,
)
from scripts.run_pact_b3_batch_throughput import _SlotController
from scripts.run_pact_p1_online_router import (
    _build_trace_dict,
    _is_valid_trace_record,
    _refresh_hkcu_keys,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp17_stage2_collect import resolve_max_reasoning_chars
from scripts.run_wp19_p2_live_confirm import (
    AIGC_HOST,
    AIGC_KEY_ENVS,
    AIGC_MODEL,
    HOST_USD_RATES,
    MAX_OUTPUT_TOKENS,
    SOCKET_TIMEOUT_S,
    TIMEOUT_S,
    TR_HOST,
    TR_MODEL,
    _compute_trace_usd,
    _P2TrackedSSEClient,
    _pad_traces_for_replay,
    _paired_stats,
    _rf,
    _slot_wall_latency,
    _write_json_atomic,
    _write_text_atomic,
)
from scripts.run_wp19_p4_generalization import _is_causal_invalid_trace
from scripts.wp17_common import _probe_openai_keys, load_jsonl, sha256_file, write_jsonl

TRACK1_SOURCES_DIR = Path(r"D:\project\RiCL_experiment\data\track1-sources")
BEYOND_AIME_PARQUET = TRACK1_SOURCES_DIR / "beyondaime.parquet"
AIME24_PARQUET = TRACK1_SOURCES_DIR / "aime2024.parquet"
AIME25_PARQUET = TRACK1_SOURCES_DIR / "aime2025.parquet"

OUT_DIR = REPO_ROOT / "results" / "pact_wp20" / "frontier_live"
DATASET_DIR = OUT_DIR / "dataset"
LOCK_PATH = DATASET_DIR / "wp20_frontier_protocol_lock.json"
FLAGSHIP_SELECTION_PATH = REPO_ROOT / "results" / "pact_wp20" / "wp20_flagship_selection.json"

MAX_REASONING_CHARS = resolve_max_reasoning_chars(MAX_OUTPUT_TOKENS)
MAX_BATCH_SIZE = 8
JIYUAN_ACTIVE_KEYS: tuple[str, ...] = ("JIYUAN_1", "JIYUAN_2", "JIYUAN_3")
ARMS: tuple[str, str, str, str] = (
    "p2_safe_b8_multickpt",
    "protocol_safe_static_multickpt",
    "full_batch_8x4_multickpt",
    "fixed_k8_selective",
)
SPLIT_QUOTAS: dict[str, dict[str, int]] = {
    "gate_a_20": {"beyondaime": 14, "aime2024": 3, "aime2025": 3},
    "gate_b_60": {"beyondaime": 42, "aime2024": 9, "aime2025": 9},
    "reserve_80": {"beyondaime": 44, "aime2024": 18, "aime2025": 18},
}


def load_flagship_config(flagship_path: Path = FLAGSHIP_SELECTION_PATH) -> dict[str, Any]:
    """Load the locked Phase 1 non-degenerate flagship policy specification."""
    if not flagship_path.is_file():
        raise FileNotFoundError(f"Missing WP20 flagship selection JSON: {flagship_path}")
    raw = json.loads(flagship_path.read_text(encoding="utf-8"))
    sel = raw["selected"]
    h = int(sel["horizon"])
    m = float(sel["shrink_m"])
    tau = float(sel["tau"])
    flagship_policy = PolicySpec(
        str(sel["policy_name"]),
        tuple(int(c) for c in sel["checkpoints"]),
        h,
        het_tier1_agree=bool(sel["het_tier1_agree"]),
        shrink_m=m,
    )
    k8_policy = PolicySpec("Exact_Stop", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=m)
    return {
        "raw": sel,
        "flagship_policy": flagship_policy,
        "flagship_checkable_depths": tuple(range(2, h + 1)),
        "flagship_tau": tau,
        "psafe_schedule": [int(x) for x in sel["protocol_safe_static_schedule"]],
        "k8_policy": k8_policy,
        "k8_checkable_depths": tuple(range(2, 9)),
    }


def _collect_existing_evaluated_fingerprints() -> dict[str, set[str]]:
    """Collect normalized problem fingerprints across existing evaluated project pools."""
    sources: dict[str, list[Path]] = {
        "pilot300": [REPO_ROOT / "results" / "pact_wp18" / "pilot300" / "dataset" / "pilot300_problems.jsonl"],
        "pilot300_reserve": [REPO_ROOT / "results" / "pact_wp18" / "pilot300" / "dataset" / "pilot300_reserve_1996.jsonl"],
        "wp19_main100_hard": [
            REPO_ROOT / "results" / "pact_wp19" / "p2_live_confirm" / "dataset" / "p2_main100_hard_problems.jsonl",
            REPO_ROOT / "results" / "pact_wp19" / "p2_live_confirm" / "dataset" / "p2_main100_problems.jsonl",
            REPO_ROOT / "results" / "pact_wp19" / "p2_live_confirm" / "dataset" / "p2_smoke10_problems.jsonl",
        ],
        "track2_frozen200": [REPO_ROOT / "results" / "track2-frozen200" / "dataset" / "problems.jsonl"],
        "wp17_stage2": list((REPO_ROOT / "results" / "pact_wp17" / "stage2_datasets").glob("*/problems.jsonl"))
        + list((REPO_ROOT / "results" / "pact_wp17" / "dir_e" / "live_crossover_runs").glob("*_problems.jsonl")),
    }
    fps_by_pool: dict[str, set[str]] = {}
    for pool_name, paths in sources.items():
        fps: set[str] = set()
        for path in paths:
            if not path.is_file():
                continue
            for row in load_jsonl(path):
                prob = row.get("problem") or row.get("question") or ""
                fp = str(row.get("fingerprint") or "").strip()
                if not fp and prob:
                    fp = problem_fingerprint(normalize_problem(prob))
                if fp:
                    fps.add(fp)
        fps_by_pool[pool_name] = fps
    return fps_by_pool


def _load_frontier_parquet_records() -> dict[str, list[dict[str, Any]]]:
    """Read BeyondAIME (100), AIME24 (30), and AIME25 (30) parquets into canonical records."""
    specs = (
        ("beyondaime", BEYOND_AIME_PARQUET),
        ("aime2024", AIME24_PARQUET),
        ("aime2025", AIME25_PARQUET),
    )
    existing = _collect_existing_evaluated_fingerprints()
    all_existing_fps: set[str] = set().union(*existing.values()) if existing else set()

    out: dict[str, list[dict[str, Any]]] = {}
    seen_frontier_fps: set[str] = set()
    for src_name, ppath in specs:
        if not ppath.is_file():
            raise FileNotFoundError(f"Missing frontier source parquet: {ppath}")
        rows = pq.read_table(ppath).to_pylist()
        recs: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            prob = str(row["problem"])
            ans = str(row["answer"])
            norm = normalize_problem(prob)
            fp = problem_fingerprint(norm)
            if fp in all_existing_fps:
                raise AssertionError(f"Frontier overlap detected for {src_name}[{idx}] fp={fp}")
            if fp in seen_frontier_fps:
                raise AssertionError(f"Duplicate internal frontier question {src_name}[{idx}] fp={fp}")
            seen_frontier_fps.add(fp)
            raw_id = str(row.get("id") or f"{idx + 1:04d}")
            recs.append(
                {
                    "source": src_name,
                    "source_pool": src_name,
                    "stratum": src_name,
                    "question_group_id": f"{src_name}:{raw_id}",
                    "problem": prob,
                    "reference_answer": ans,
                    "fingerprint": fp,
                }
            )
        out[src_name] = recs
    return out


def build_frontier_dataset(
    *,
    dataset_dir: Path = DATASET_DIR,
    flagship_path: Path = FLAGSHIP_SELECTION_PATH,
    overwrite: bool = False,
    seed: int = 20260420,
) -> dict[str, Any]:
    """Deterministically stratify BeyondAIME+AIME24+AIME25 into Gate A (20), Gate B (60), Reserve (80)."""
    lock_path = dataset_dir / "wp20_frontier_protocol_lock.json"
    if lock_path.is_file() and not overwrite:
        return json.loads(lock_path.read_text(encoding="utf-8"))

    flagship = load_flagship_config(flagship_path)
    by_src = _load_frontier_parquet_records()
    rng = random.Random(seed)
    shuffled: dict[str, list[dict[str, Any]]] = {}
    for src, recs in by_src.items():
        lst = list(recs)
        rng.shuffle(lst)
        shuffled[src] = lst

    cursors = {src: 0 for src in shuffled}
    split_prefix = {"gate_a_20": "wp20_ga", "gate_b_60": "wp20_gb", "reserve_80": "wp20_res"}
    short_tag = {"beyondaime": "baime", "aime2024": "aime24", "aime2025": "aime25"}
    dataset_dir.mkdir(parents=True, exist_ok=True)
    split_manifests: dict[str, Any] = {}

    for split_name, quotas in SPLIT_QUOTAS.items():
        selected: list[dict[str, Any]] = []
        for src, cnt in quotas.items():
            start = cursors[src]
            end = start + int(cnt)
            if end > len(shuffled[src]):
                raise ValueError(f"Insufficient items in {src} for {split_name}: {end} > {len(shuffled[src])}")
            selected.extend(shuffled[src][start:end])
            cursors[src] = end
        rng.shuffle(selected)

        prob_rows: list[dict[str, Any]] = []
        key_rows: list[dict[str, Any]] = []
        pref = split_prefix[split_name]
        for idx, rec in enumerate(selected, start=1):
            src = str(rec["source"])
            pid = f"{pref}_{short_tag[src]}__{idx:04d}"
            prob_rows.append(
                {
                    "problem_id": pid,
                    "question_group_id": str(rec["question_group_id"]),
                    "source": src,
                    "source_pool": src,
                    "stratum": src,
                    "difficulty_tag": src,
                    "split": split_name,
                    "problem": str(rec["problem"]),
                    "fingerprint": str(rec["fingerprint"]),
                }
            )
            key_rows.append(
                {
                    "problem_id": pid,
                    "question_group_id": str(rec["question_group_id"]),
                    "source_pool": src,
                    "stratum": src,
                    "reference_answer": str(rec["reference_answer"]),
                    "fingerprint": str(rec["fingerprint"]),
                }
            )
        p_path = dataset_dir / f"{split_name}_problems.jsonl"
        k_path = dataset_dir / f"{split_name}_answer_key.jsonl"
        write_jsonl(p_path, prob_rows)
        write_jsonl(k_path, key_rows)
        split_manifests[split_name] = {
            "n_problems": len(prob_rows),
            "quotas": dict(quotas),
            "problems_sha256": sha256_file(p_path),
            "answer_key_sha256": sha256_file(k_path),
        }

    lock_obj = {
        "schema_version": "wp20_frontier_protocol_lock_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "seed": seed,
        "arms": list(ARMS),
        "flagship_locked": flagship["raw"],
        "splits": split_manifests,
        "overlap_vs_historical_evaluated": 0,
    }
    _write_json_atomic(lock_path, lock_obj)
    return lock_obj


def load_frontier_problems(split_name: str, *, dataset_dir: Path = DATASET_DIR, limit: int | None = None) -> list[CareProblem]:
    """Load split problems and exact reference answers into ``CareProblem`` records."""
    p_path = dataset_dir / f"{split_name}_problems.jsonl"
    k_path = dataset_dir / f"{split_name}_answer_key.jsonl"
    if not p_path.is_file() or not k_path.is_file():
        raise FileNotFoundError(f"Missing frontier split files for {split_name} under {dataset_dir}")
    prob_rows = load_jsonl(p_path)
    key_map = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(k_path)}
    out: list[CareProblem] = []
    for r in prob_rows:
        pid = str(r["problem_id"])
        out.append(
            CareProblem(
                problem_id=pid,
                question_group_id=str(r["question_group_id"]),
                source=str(r["source"]),
                difficulty_tag=str(r.get("difficulty_tag") or r["source"]),
                split=str(r.get("split") or split_name),
                problem=str(r["problem"]),
                reference_answer=key_map[pid],
            )
        )
    return out[:limit] if limit is not None else out


def _random_latin_square_4(arms: tuple[str, str, str, str], rng: random.Random) -> list[list[str]]:
    row_perm = list(range(4))
    col_perm = list(range(4))
    sym_perm = list(arms)
    rng.shuffle(row_perm)
    rng.shuffle(col_perm)
    rng.shuffle(sym_perm)
    return [[sym_perm[(r + c) % 4] for c in col_perm] for r in row_perm]


def build_balanced_latin_schedule_4x4(
    problem_ids: list[str],
    arms: tuple[str, str, str, str] = ARMS,
    *,
    seed: int = 20261216,
) -> list[dict[str, Any]]:
    """Assign 4-arm balanced 4x4 Latin-square blocks ordered by wave time."""
    if len(problem_ids) % 4 != 0:
        raise ValueError(f"Expected multiple of 4 problems for 4x4 Latin square, got {len(problem_ids)}")
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for b_idx, start in enumerate(range(0, len(problem_ids), 4)):
        chunk = problem_ids[start : start + 4]
        sq = _random_latin_square_4(arms, rng)
        for wave in range(4):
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


class MockFrontierClient:
    """Deterministic mock client covering multi-ckpt P/S gain over K=8, non-degeneracy, and retries."""

    def __init__(self, model: str, host: str) -> None:
        self.model = model
        self.host = host
        self._seen: set[tuple[str, int]] = set()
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
    ) -> tuple[str, str, CallRecord, dict[str, Any]]:
        del messages, max_output_tokens, reasoning_effort, temperature, top_p, max_reasoning_chars
        parts = role.split("|")
        prob_idx = int(parts[2])
        slot_idx = int(parts[3])
        key = (role, slot_idx)
        with self._lock:
            first_try = key not in self._seen
            self._seen.add(key)

        time.sleep(0.002 + 0.001 * (slot_idx % 4))
        if prob_idx % 4 == 0 and slot_idx == 2 and first_try:
            rec = CallRecord(
                role=role,
                model=self.model,
                key_env="mock_key",
                ok=True,
                prompt_tokens=150,
                output_tokens=300,
                reasoning_tokens=200,
                total_tokens=450,
                finish_reason="unknown",
                latency_s=0.01,
            )
            return "", "dropped partial", rec, {"attempts": 1, "failed_attempts": 0, "timeout_count": 0, "http_429_count": 0}

        scenario = prob_idx % 4
        if scenario == 0:
            # Immediate agreement: P(4,8,16,32) halts at k=4, while naive rule sends b=8 (overshoots & mismatches!)
            text, fr, o_tok = "Solution: \\boxed{42}", "stop", 2600 + slot_idx * 40
        elif scenario == 1:
            # High-scaling ROI: noisy prefix k=0..7 (K=8 abstains), resolves to 42 by k=16!
            if slot_idx in (0, 2, 4):
                text, fr, o_tok = "Solution: \\boxed{7}", "stop", 3200
            elif slot_idx in (1, 3, 5):
                text, fr, o_tok = "Solution: \\boxed{13}", "stop", 3400
            elif slot_idx in (6, 7):
                text, fr, o_tok = "", "length", 28672
            else:
                text, fr, o_tok = "Solution: \\boxed{42}", "stop", 4100 + slot_idx * 40
        elif scenario == 2:
            # Resolves cleanly around k=16 with mixed early slots -> adaptive batches beat static [3,1,3,1,...]
            early = ("99", "42", "17", "42", "99", "42", "17", "42")
            ans = "42" if slot_idx >= 8 else early[slot_idx]
            text, fr, o_tok = f"Solution: \\boxed{{{ans}}}", "stop", 3800 + slot_idx * 35
        else:
            # Hard frontier late consensus around k=24..32 (K=8 abstains, H=32 solves!)
            early = ("5", "11", "19", "42", "5", "11", "42", "19")
            ans = "42" if slot_idx >= 8 else early[slot_idx]
            text, fr, o_tok = f"Solution: \\boxed{{{ans}}}", "stop", 4400 + slot_idx * 30

        lat = 0.015 if self.model == AIGC_MODEL else (0.040 + 0.004 * (slot_idx % 5))
        rec = CallRecord(
            role=role,
            model=self.model,
            key_env="mock_key",
            ok=True,
            prompt_tokens=140,
            output_tokens=o_tok,
            reasoning_tokens=max(0, o_tok - 200),
            total_tokens=140 + o_tok,
            finish_reason=fr,
            latency_s=lat,
        )
        return text, "mock reasoning", rec, {"attempts": 1, "failed_attempts": 0, "timeout_count": 0, "http_429_count": 0, "host": self.host}


def configure_wp20_live_clients(*, dry_run: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Configure dual-family routing: DeepSeek-v4.1 via eo.aigcpro.org, GLM-5.3 via tokenrhythm.studio (JIYUAN_1-3)."""
    if dry_run:
        return (
            {
                "deepseek": MockFrontierClient(AIGC_MODEL, AIGC_HOST),
                "glm53": MockFrontierClient(TR_MODEL, TR_HOST),
            },
            {
                "mode": "dry_run_mock",
                "hosts": {"deepseek": AIGC_HOST, "glm53": TR_HOST},
                "aigcpro_active": ["mock_aigc"],
                "jiyuan_active": ["mock_jiyuan"],
                "models": [AIGC_MODEL, TR_MODEL],
            },
        )

    _refresh_hkcu_keys(list(AIGC_KEY_ENVS) + list(JIYUAN_ACTIVE_KEYS))
    ds_probe = _probe_openai_keys(f"https://{AIGC_HOST}/v1/chat/completions", AIGC_MODEL, AIGC_KEY_ENVS)
    if not ds_probe["active"]:
        raise RuntimeError(f"AigcPro {AIGC_MODEL} failed HTTP-200 probe: {ds_probe}")
    glm_probe = _probe_openai_keys(f"https://{TR_HOST}/v1/chat/completions", TR_MODEL, JIYUAN_ACTIVE_KEYS)
    if not glm_probe["active"]:
        raise RuntimeError(f"TokenRhythm {TR_MODEL} failed HTTP-200 probe: {glm_probe}")

    CARE_MODELS[AIGC_MODEL] = {
        "family": "DeepSeek-v4.1",
        "host": AIGC_HOST,
        "api_model": AIGC_MODEL,
        "key_order": tuple(ds_probe["active"]),
        "timeout": TIMEOUT_S,
        "socket_timeout": SOCKET_TIMEOUT_S,
    }
    CARE_MODELS[TR_MODEL] = {
        "family": "GLM-5.3",
        "host": TR_HOST,
        "api_model": TR_MODEL,
        "key_order": tuple(glm_probe["active"]),
        "timeout": TIMEOUT_S,
        "socket_timeout": SOCKET_TIMEOUT_S,
    }
    ds_client = _P2TrackedSSEClient(
        model=AIGC_MODEL,
        key_names=tuple(ds_probe["active"]),
        timeout=TIMEOUT_S,
        socket_timeout_cap=SOCKET_TIMEOUT_S,
        max_reasoning_chars=MAX_REASONING_CHARS,
    )
    glm_client = _P2TrackedSSEClient(
        model=TR_MODEL,
        key_names=tuple(glm_probe["active"]),
        timeout=TIMEOUT_S,
        socket_timeout_cap=SOCKET_TIMEOUT_S,
        max_reasoning_chars=MAX_REASONING_CHARS,
    )
    return (
        {"deepseek": ds_client, "glm53": glm_client},
        {
            "mode": "live",
            "deepseek_host": AIGC_HOST,
            "glm53_host": TR_HOST,
            "deepseek_probe": ds_probe,
            "glm53_probe": glm_probe,
        },
    )


def _generate_wp20_trace(
    prob: CareProblem,
    prob_idx: int,
    arm: str,
    slot_idx: int,
    client: Any,
    *,
    max_drop_retries: int = 1,
) -> dict[str, Any]:
    side = "deepseek" if slot_idx % 2 == 0 else "glm53"
    model = AIGC_MODEL if side == "deepseek" else TR_MODEL
    family = "DeepSeek-v4.1" if side == "deepseek" else "GLM-5.3"
    default_host = AIGC_HOST if side == "deepseek" else TR_HOST
    actual_host = default_host
    prompt = build_math_cot_prompt(prob.problem)

    drop_retries = failed_attempts = timeout_count = http_429_count = total_attempts = 0
    waste_in = waste_out = waste_tot = 0
    last_tr: dict[str, Any] | None = None
    last_rec: CallRecord | None = None

    for attempt in range(max_drop_retries + 1):
        if attempt > 0:
            drop_retries += 1
        role = f"wp20|{arm}|{prob_idx}|{slot_idx}"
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
        if bool(meta.get("exhausted")) or (
            not rec.ok and str(rec.key_env) == "exhausted_or_failed" and "AllKeysExhaustedError" in str(rec.error or "")
        ):
            raise AllKeysExhaustedError(
                f"Active keys exhausted on {actual_host}/{model} ({prob.problem_id}, {arm}, slot={slot_idx}): {rec.error}"
            )
        tr = _build_trace_dict(prob, model, slot_idx, text, r_text, rec)
        last_tr = tr
        last_rec = rec
        if _is_valid_trace_record(tr):
            break
        waste_in += int(tr.get("prompt_tokens") or 0)
        waste_out += int(tr.get("output_tokens") or 0)
        waste_tot += int(tr.get("total_tokens") or 0)

    assert last_tr is not None and last_rec is not None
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
        "usd_all_in": round(usd_all_in, 8),
        "host": actual_host,
        "api_model": TR_MODEL if side == "glm53" else AIGC_MODEL,
        "failover_triggered": False,
    }
    return last_tr


def _execute_problem_arm(
    prob: CareProblem,
    prob_idx: int,
    arm: str,
    clients: dict[str, Any],
    slots: _SlotController,
    *,
    flagship: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t_prob0 = time.perf_counter()
    if arm == "fixed_k8_selective":
        pol: PolicySpec = flagship["k8_policy"]
        cdepths: tuple[int, ...] = flagship["k8_checkable_depths"]
    else:
        pol = flagship["flagship_policy"]
        cdepths = flagship["flagship_checkable_depths"]
    horizon = int(pol.horizon)
    decision_cfg = DecisionConfig(tau=float(flagship["flagship_tau"]))
    psafe_schedule: list[int] = flagship["psafe_schedule"]
    full_schedule = [MAX_BATCH_SIZE] * (horizon // MAX_BATCH_SIZE)

    traces: list[dict[str, Any]] = []
    weights: list[float] = []
    batch_sizes: list[int] = []
    batch_waits: list[float] = []
    naive_step_log: list[tuple[int, int, int]] = []

    k_now = 0
    k_serial_halt: int | None = None
    final_dec: dict[str, Any] | None = None
    zero_overshoot_violations = 0
    batch_idx = 0

    while k_now < horizon:
        if arm in ("p2_safe_b8_multickpt", "fixed_k8_selective"):
            prefix_traces = traces[:k_now] if k_now > 0 else []
            prefix_weights = weights[:k_now] if k_now > 0 else []
            b_info = compute_max_safe_batch_size(
                prefix_traces,
                prefix_weights,
                horizon,
                pol,
                decision_cfg,
                checkable_depths=cdepths,
                max_batch_size=MAX_BATCH_SIZE,
                slot2_distinct_family=True,
                cluster_mode="v2_online",
                angle_mode="strict",
                include_witness=False,
            )
            b = int(b_info["b_star"])
            if arm == "p2_safe_b8_multickpt":
                if k_now == 0:
                    w1 = 0.0
                else:
                    st_nv = build_prefix_state(
                        sanitize_prefix_traces(prefix_traces, k_now),
                        prefix_weights,
                        horizon=horizon,
                        k=k_now,
                        cluster_mode="v2_online",
                        angle_mode="strict",
                    )
                    w1 = float(st_nv.w1)
                b_naive = compute_naive_binary_counting_batch(
                    k_now,
                    w1,
                    horizon=horizon,
                    tau=decision_cfg.tau,
                    max_batch_size=MAX_BATCH_SIZE,
                    shrink_m=pol.shrink_m,
                )
                naive_step_log.append((k_now, min(b, horizon - k_now), min(b_naive, horizon - k_now)))
        elif arm == "protocol_safe_static_multickpt":
            b = int(psafe_schedule[batch_idx])
        elif arm == "full_batch_8x4_multickpt":
            b = int(full_schedule[batch_idx])
        else:
            raise ValueError(f"Unknown arm: {arm!r}")

        b = min(b, horizon - k_now)
        batch_sizes.append(b)
        slot_indices = list(range(k_now, k_now + b))
        tb0 = time.perf_counter()

        with ThreadPoolExecutor(max_workers=b) as ex:
            futs = [
                ex.submit(
                    slots.run_in_slot,
                    lambda si=s_idx, ck=("deepseek" if s_idx % 2 == 0 else "glm53"): _generate_wp20_trace(
                        prob, prob_idx, arm, si, clients[ck], max_drop_retries=1
                    ),
                )
                for s_idx in slot_indices
            ]
            batch_traces: list[dict[str, Any]] = []
            batch_slot_walls: list[float] = []
            for fut in futs:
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
            if check_k not in cdepths:
                continue
            st = build_prefix_state(
                sanitize_prefix_traces(traces, check_k),
                weights[:check_k],
                horizon=horizon,
                k=check_k,
                cluster_mode="v2_online",
                angle_mode="strict",
            )
            dec = evaluate_certified_depth_decision(st, pol, decision_cfg, checkable_depths=cdepths)
            if dec["action"] != "continue":
                k_serial_halt = int(check_k)
                final_dec = dec
                if arm in ("p2_safe_b8_multickpt", "protocol_safe_static_multickpt", "fixed_k8_selective") and check_k < k_now:
                    zero_overshoot_violations += 1
                break
        if k_serial_halt is not None:
            break

    if k_serial_halt is None or final_dec is None:
        raise AssertionError(f"Arm {arm} on {prob.problem_id} did not halt at horizon={horizon}")

    prob_wall_s = round(time.perf_counter() - t_prob0, 4)
    calls_dispatched = len(traces)
    extra_calls = calls_dispatched - int(k_serial_halt)

    pad_n = horizon - calls_dispatched
    pad_tr = {"extracted_answer": None, "skip_prm": True, "is_failed_slot": True, "latency_s": 0.0, "total_tokens": 0}
    ser_traces = traces + [dict(pad_tr) for _ in range(pad_n)]
    ser_weights = weights + [0.0] * pad_n
    ser_res = simulate_serial_certified_path(
        ser_traces,
        ser_weights,
        pol,
        decision_cfg,
        checkable_depths=cdepths,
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

    naive_mismatch_batches = sum(1 for _k, br, bnv in naive_step_log if br != bnv)
    naive_overshoot_violations = sum(1 for kc, _br, bnv in naive_step_log if kc + bnv > k_serial_halt)

    run_record: dict[str, Any] = {
        "problem_id": prob.problem_id,
        "question_group_id": prob.question_group_id,
        "source": prob.source,
        "difficulty_tag": prob.difficulty_tag,
        "arm": arm,
        "horizon": horizon,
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
        "naive_counting_total_batches": len(naive_step_log),
        "naive_counting_mismatch_batches": naive_mismatch_batches,
        "naive_counting_overshoot_violations": naive_overshoot_violations,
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


def evaluate_gate_a_criteria(
    *,
    arm_summaries: dict[str, Any],
    fixed_resource: dict[str, Any],
    empirical_pass1: float,
    live_naive_audit: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate the 3 pre-registered Gate A (N=20) progression criteria."""
    p2 = arm_summaries["p2_safe_b8_multickpt"]
    ps = arm_summaries["protocol_safe_static_multickpt"]
    k8 = arm_summaries["fixed_k8_selective"]

    fr_p2 = fixed_resource["p2_safe_b8_multickpt"]
    fr_full = fixed_resource["full_batch_8x4_multickpt"]

    c1_k8_non_sat = float(k8["c100_pct"]) <= 80.0 or float(empirical_pass1) <= 0.75
    c2_roi_c100 = float(p2["c100_pct"]) >= float(k8["c100_pct"])
    c2_risk = float(p2["risk_pct"]) <= 5.0 or float(p2["risk_pct"]) <= float(k8["risk_pct"])
    c3_zero_err = int(p2["zero_overshoot_violations"]) == 0 and int(p2["serial_decision_mismatches"]) == 0
    c3_non_deg = float(live_naive_audit["batch_mismatch_rate"]) >= 0.50
    c3_speed = float(p2["batch_wait_sum_mean_s"]) < float(ps["batch_wait_sum_mean_s"])
    c3_eff = float(fr_p2["efficiency_rates"]["correct_per_1m_tokens"]) > float(fr_full["efficiency_rates"]["correct_per_1m_tokens"])

    all_passed = bool(c1_k8_non_sat and c2_roi_c100 and c2_risk and c3_zero_err and c3_non_deg and c3_speed and c3_eff)
    return {
        "criterion_1_non_saturation": {
            "pass": bool(c1_k8_non_sat),
            "fixed_k8_c100_pct": k8["c100_pct"],
            "empirical_pass_at_1": round(float(empirical_pass1), 4),
        },
        "criterion_2_high_budget_roi": {
            "pass": bool(c2_roi_c100 and c2_risk),
            "p2_c100_pct": p2["c100_pct"],
            "fixed_k8_c100_pct": k8["c100_pct"],
            "delta_c100_pp": round(float(p2["c100_pct"]) - float(k8["c100_pct"]), 2),
            "p2_risk_pct": p2["risk_pct"],
            "fixed_k8_risk_pct": k8["risk_pct"],
        },
        "criterion_3_non_degeneracy_and_efficiency": {
            "pass": bool(c3_zero_err and c3_non_deg and c3_speed and c3_eff),
            "bstar_overshoot": p2["zero_overshoot_violations"],
            "bstar_serial_mismatches": p2["serial_decision_mismatches"],
            "live_naive_mismatch_rate": live_naive_audit["batch_mismatch_rate"],
            "p2_wait_s": p2["batch_wait_sum_mean_s"],
            "static_wait_s": ps["batch_wait_sum_mean_s"],
            "p2_cor_per_1m_tok": fr_p2["efficiency_rates"]["correct_per_1m_tokens"],
            "full_cor_per_1m_tok": fr_full["efficiency_rates"]["correct_per_1m_tokens"],
        },
        "gate_a_pass": all_passed,
    }


def summarize_frontier_split(
    split_name: str,
    *,
    out_dir: Path = OUT_DIR,
    flagship_path: Path = FLAGSHIP_SELECTION_PATH,
) -> dict[str, Any]:
    """Summarize 4-arm frontier live results, fixed-resource metrics, non-degeneracy audit, and Gate A verdict."""
    flagship = load_flagship_config(flagship_path)
    runs_path = out_dir / f"{split_name}_runs.jsonl"
    traces_path = out_dir / f"{split_name}_traces.jsonl"
    if not runs_path.is_file():
        raise FileNotFoundError(f"Missing runs JSONL: {runs_path}")
    run_rows = load_jsonl(runs_path)
    trace_rows = load_jsonl(traces_path) if traces_path.is_file() else []

    by_arm: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in run_rows:
        by_arm[str(r["arm"])].append(r)

    tr_by_pa: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for t in trace_rows:
        tr_by_pa[(str(t["problem_id"]), str(t["arm"]))].append(t)
    for seq in tr_by_pa.values():
        seq.sort(key=lambda x: int(x["slot_idx"]))

    arm_summaries: dict[str, Any] = {}
    fr_arm_records: dict[str, list[dict[str, Any]]] = {}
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
            "mean_total_tokens_incl_retry": _rf(float(np.mean([r["tokens_all_in"] for r in rows])), 1),
            "mean_usd_all_in": _rf(float(np.mean([r["usd_all_in"] for r in rows])), 6),
            "total_usd_all_in": _rf(float(np.sum([r["usd_all_in"] for r in rows])), 4),
            "cov_pct": _rf(100.0 * n_acc / n_arm, 2),
            "risk_pct": _rf(100.0 * (n_acc - n_cor) / n_acc, 2) if n_acc > 0 else 0.0,
            "c100_pct": _rf(100.0 * n_cor / n_arm, 2),
            "zero_overshoot_violations": sum(int(r["zero_overshoot_violations"]) for r in rows),
            "serial_decision_mismatches": sum(int(r["serial_decision_mismatches"]) for r in rows),
        }
        fr_arm_records[arm] = [
            {
                "problem_id": str(r["problem_id"]),
                "accepted": bool(r["accepted"]),
                "correct": bool(r["correct"]),
                "tokens_all_in": int(r["tokens_all_in"]),
                "usd_actual": float(r["usd_all_in"]),
                "usd_uniform": sum(
                    _compute_trace_usd(
                        str(t["model"]),
                        int(t.get("prompt_tokens") or 0),
                        int(t.get("output_tokens") or 0),
                        int((t.get("telemetry") or {}).get("retry_waste_prompt_tokens") or 0),
                        int((t.get("telemetry") or {}).get("retry_waste_output_tokens") or 0),
                        host=AIGC_HOST,
                    )
                    for t in tr_by_pa[(str(r["problem_id"]), arm)]
                ),
                "wall_s": float(r["problem_wall_s"]),
                "batch_sizes": [int(x) for x in r["batch_sizes"]],
                "slot_latencies": [_slot_wall_latency(t) for t in tr_by_pa[(str(r["problem_id"]), arm)]],
            }
            for r in rows
        ]

    # Live non-degeneracy stats on p2_safe_b8_multickpt + offline audit on padded full_batch_8x4 streams
    p2_rows = by_arm.get("p2_safe_b8_multickpt", [])
    tot_b = sum(int(r.get("naive_counting_total_batches", 0)) for r in p2_rows)
    mis_b = sum(int(r.get("naive_counting_mismatch_batches", 0)) for r in p2_rows)
    ov_prob = sum(1 for r in p2_rows if int(r.get("naive_counting_overshoot_violations", 0)) > 0)
    live_naive_audit = {
        "n_problems": len(p2_rows),
        "total_batches": tot_b,
        "batch_mismatch_count": mis_b,
        "batch_mismatch_rate": round(mis_b / max(1, tot_b), 4),
        "naive_overshoot_problems": ov_prob,
        "bstar_overshoot_violations": sum(int(r["zero_overshoot_violations"]) for r in p2_rows),
        "bstar_serial_mismatches": sum(int(r["serial_decision_mismatches"]) for r in p2_rows),
    }

    full_rows = sorted(by_arm.get("full_batch_8x4_multickpt", []), key=lambda x: str(x["problem_id"]))
    f8_traces_flat = [t for r in full_rows for t in tr_by_pa[(str(r["problem_id"]), "full_batch_8x4_multickpt")]]
    emp_pass1 = sum(1 for t in f8_traces_flat if t.get("correct")) / max(1, len(f8_traces_flat))

    stream_nd_audit: dict[str, Any] = {}
    if full_rows:
        padded_paths: list[list[dict[str, Any]]] = []
        padded_scores: list[list[float]] = []
        for r in full_rows:
            p_seq, w_seq = _pad_traces_for_replay(tr_by_pa[(str(r["problem_id"]), "full_batch_8x4_multickpt")])
            padded_paths.append(p_seq)
            padded_scores.append(w_seq)
        stream_nd_audit = audit_naive_counting_vs_bstar(
            padded_paths,
            padded_scores,
            flagship["flagship_policy"],
            DecisionConfig(tau=float(flagship["flagship_tau"])),
            checkable_depths=flagship["flagship_checkable_depths"],
            max_batch_size=MAX_BATCH_SIZE,
        )

    fixed_resource = evaluate_fixed_resource_productivity(fr_arm_records, n_perms=400, n_queue_perms=100) if len(fr_arm_records) == 4 else {}

    by_pid_arm = {(str(r["problem_id"]), str(r["arm"])): r for r in run_rows}
    all_pids = sorted({str(r["problem_id"]) for r in run_rows})
    p_p2_ps = [p for p in all_pids if (p, "p2_safe_b8_multickpt") in by_pid_arm and (p, "protocol_safe_static_multickpt") in by_pid_arm]
    p_p2_full = [p for p in all_pids if (p, "p2_safe_b8_multickpt") in by_pid_arm and (p, "full_batch_8x4_multickpt") in by_pid_arm]
    paired = {
        "p2_vs_static": {
            "batch_wait_saved_s": _paired_stats(
                np.asarray([by_pid_arm[(p, "protocol_safe_static_multickpt")]["batch_wait_sum_s"] - by_pid_arm[(p, "p2_safe_b8_multickpt")]["batch_wait_sum_s"] for p in p_p2_ps])
            ),
            "wall_saved_s": _paired_stats(
                np.asarray([by_pid_arm[(p, "protocol_safe_static_multickpt")]["problem_wall_s"] - by_pid_arm[(p, "p2_safe_b8_multickpt")]["problem_wall_s"] for p in p_p2_ps])
            ),
        },
        "p2_vs_full": {
            "tokens_saved": _paired_stats(
                np.asarray([by_pid_arm[(p, "full_batch_8x4_multickpt")]["tokens_all_in"] - by_pid_arm[(p, "p2_safe_b8_multickpt")]["tokens_all_in"] for p in p_p2_full])
            ),
            "usd_saved": _paired_stats(
                np.asarray([by_pid_arm[(p, "full_batch_8x4_multickpt")]["usd_all_in"] - by_pid_arm[(p, "p2_safe_b8_multickpt")]["usd_all_in"] for p in p_p2_full])
            ),
        },
    }

    gate_eval = (
        evaluate_gate_a_criteria(
            arm_summaries=arm_summaries,
            fixed_resource=fixed_resource,
            empirical_pass1=emp_pass1,
            live_naive_audit=live_naive_audit,
        )
        if all(arm in arm_summaries and arm_summaries[arm]["n_problems"] > 0 for arm in ARMS) and fixed_resource
        else {}
    )

    summary = {
        "schema_version": "wp20_frontier_live_summary_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "split": split_name,
        "flagship_locked": flagship["raw"],
        "provenance": build_provenance_manifest(
            code_paths=[__file__],
            input_paths={"runs": runs_path},
            config={"split": split_name, "tau": flagship["flagship_tau"], "policy": flagship["flagship_policy"].name},
        ),
        "empirical_pass_at_1_full_batch": round(emp_pass1, 4),
        "arm_summaries": arm_summaries,
        "fixed_resource_productivity": fixed_resource,
        "live_naive_audit": live_naive_audit,
        "full_stream_non_degeneracy_audit": stream_nd_audit,
        "paired_comparisons": paired,
        "gate_a_evaluation": gate_eval,
        "host_usd_rates": HOST_USD_RATES,
    }
    _write_json_atomic(out_dir / f"{split_name}_summary.json", summary)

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
        "naive_counting_mismatch_batches",
        "naive_counting_overshoot_violations",
    ]
    lines = ["\t".join(tsv_cols)] + [
        "\t".join(str(r.get(c, "")) for c in tsv_cols)
        for r in sorted(run_rows, key=lambda x: (str(x["problem_id"]), str(x["arm"])))
    ]
    _write_text_atomic(out_dir / f"{split_name}_runs.tsv", "\n".join(lines) + "\n")
    return summary


def run_frontier_schedule_stage(
    *,
    split_name: str,
    run_tag: str | None = None,
    problems: list[CareProblem],
    clients: dict[str, Any],
    probe_info: dict[str, Any],
    out_dir: Path = OUT_DIR,
    flagship_path: Path = FLAGSHIP_SELECTION_PATH,
    problem_workers: int = 4,
    max_api_concurrency: int = 16,
    resume: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run paired 4-arm balanced 4x4 Latin-square evaluation with atomic per-run checkpointing."""
    eff_tag = run_tag or split_name
    flagship = load_flagship_config(flagship_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / f"{eff_tag}_runs.jsonl"
    traces_path = out_dir / f"{eff_tag}_traces.jsonl"
    status_path = out_dir / f"{eff_tag}_status.json"

    existing_runs: list[dict[str, Any]] = []
    if runs_path.is_file():
        if resume:
            existing_runs = load_jsonl(runs_path)
        elif overwrite:
            runs_path.unlink()
            if traces_path.is_file():
                traces_path.unlink()
        else:
            raise FileExistsError(f"Refusing to overwrite {runs_path} without --resume or --overwrite")

    prob_by_id = {p.problem_id: p for p in problems}
    prob_idx_by_id = {p.problem_id: idx for idx, p in enumerate(problems)}
    schedule = build_balanced_latin_schedule_4x4([p.problem_id for p in problems], ARMS)
    done_pairs = {(str(r["problem_id"]), str(r["arm"])) for r in existing_runs}
    pending = [it for it in schedule if (it["problem_id"], it["arm"]) not in done_pairs]

    slots = _SlotController(max_api_concurrency)
    io_lock = threading.Lock()
    runs_list = list(existing_runs)

    if pending:
        remaining = sorted(pending, key=lambda it: (int(it["block_idx"]), int(it["wave"]), int(it["row_in_block"])))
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
                flagship=flagship,
            )
            run_rec["block_idx"] = int(item["block_idx"])
            run_rec["wave"] = int(item["wave"])
            with io_lock:
                runs_list.append(run_rec)
                with runs_path.open("a", encoding="utf-8") as r_fh:
                    r_fh.write(json.dumps(run_rec, ensure_ascii=False) + "\n")
                    r_fh.flush()
                if trs:
                    with traces_path.open("a", encoding="utf-8") as t_fh:
                        for tr in trs:
                            t_fh.write(json.dumps(tr, ensure_ascii=False) + "\n")
                        t_fh.flush()
                _write_json_atomic(
                    status_path,
                    {
                        "split": eff_tag,
                        "updated_utc": dt.datetime.now(dt.UTC).isoformat(),
                        "completed_pairs": len(runs_list),
                        "target_pairs": len(schedule),
                        "probe": probe_info,
                    },
                )
            print(
                f"  [wp20:{len(runs_list)}/{len(schedule)}] {pid} | {arm:30s} | k={run_rec['k_serial']:2d} "
                f"calls={run_rec['calls_dispatched']:2d} ex={run_rec['extra_calls']:2d} wait={run_rec['batch_wait_sum_s']:.2f}s "
                f"nv_mis={run_rec['naive_counting_mismatch_batches']}/{run_rec['naive_counting_total_batches']} "
                f"usd=${run_rec['usd_all_in']:.4f}",
                flush=True,
            )

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            in_flight: dict[Future[None], str] = {}
            active_pids: set[str] = set()
            while remaining or in_flight:
                while remaining and len(in_flight) < max_workers:
                    nxt_i = next((i for i, it in enumerate(remaining) if str(it["problem_id"]) not in active_pids), None)
                    if nxt_i is None:
                        break
                    it = remaining.pop(nxt_i)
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
                        for pf in list(in_flight):
                            pf.cancel()
                        raise

    return summarize_frontier_split(eff_tag, out_dir=out_dir, flagship_path=flagship_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WP20 Phase 2 frontier non-saturated 4-arm evaluation")
    parser.add_argument(
        "--stage",
        required=True,
        choices=("build-dataset", "dry-run-mock", "gate-a-20", "gate-b-60", "summarize"),
    )
    parser.add_argument("--split", default="gate_a_20")
    parser.add_argument("--flagship-path", type=Path, default=FLAGSHIP_SELECTION_PATH)
    parser.add_argument("--problem-workers", type=int, default=4)
    parser.add_argument("--max-api-concurrency", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--confirm-gate-a", action="store_true")
    parser.add_argument("--confirm-gate-b", action="store_true")
    parser.add_argument("--allow-tuned-gate-b", action="store_true")
    args = parser.parse_args(argv)

    flagship_path: Path = args.flagship_path

    if args.stage == "build-dataset":
        lock = build_frontier_dataset(flagship_path=flagship_path, overwrite=bool(args.overwrite))
        print(json.dumps({"ok": True, "splits": lock["splits"], "overlap": lock["overlap_vs_historical_evaluated"]}, indent=2))
        return 0

    if args.stage == "summarize":
        summary = summarize_frontier_split(args.split, flagship_path=flagship_path)
        print(json.dumps({"ok": True, "split": args.split, "gate_a_evaluation": summary.get("gate_a_evaluation")}, indent=2))
        return 0

    if args.stage == "dry-run-mock":
        build_frontier_dataset(flagship_path=flagship_path, overwrite=False)
        probs = load_frontier_problems("gate_a_20", limit=8)
        clients, probe = configure_wp20_live_clients(dry_run=True)
        summary = run_frontier_schedule_stage(
            split_name="gate_a_20",
            run_tag="dry_run_mock",
            problems=probs,
            clients=clients,
            probe_info=probe,
            flagship_path=flagship_path,
            problem_workers=4,
            max_api_concurrency=16,
            overwrite=True,
        )
        print(json.dumps({"ok": True, "gate_a_mock": summary["gate_a_evaluation"], "live_naive_audit": summary["live_naive_audit"]}, indent=2))
        return 0

    if args.stage == "gate-a-20":
        if not args.confirm_gate_a:
            raise PermissionError("--stage gate-a-20 requires explicit --confirm-gate-a")
        build_frontier_dataset(flagship_path=flagship_path, overwrite=False)
        probs = load_frontier_problems("gate_a_20")
        clients, probe = configure_wp20_live_clients(dry_run=False)
        summary = run_frontier_schedule_stage(
            split_name="gate_a_20",
            problems=probs,
            clients=clients,
            probe_info=probe,
            flagship_path=flagship_path,
            problem_workers=args.problem_workers,
            max_api_concurrency=args.max_api_concurrency,
            resume=bool(args.resume),
            overwrite=bool(args.overwrite),
        )
        print(json.dumps({"ok": True, "gate_a_evaluation": summary["gate_a_evaluation"]}, indent=2))
        return 0

    if args.stage == "gate-b-60":
        if not args.confirm_gate_b:
            raise PermissionError("--stage gate-b-60 requires explicit --confirm-gate-b")
        ga_sum = OUT_DIR / "gate_a_20_summary.json"
        if not ga_sum.is_file():
            raise RuntimeError(f"Refusing gate-b-60 before Gate A completes: missing {ga_sum}")
        ga_obj = json.loads(ga_sum.read_text(encoding="utf-8"))
        if (not ga_obj.get("gate_a_evaluation", {}).get("gate_a_pass")) and (not args.allow_tuned_gate_b):
            raise RuntimeError("Refusing gate-b-60 because gate_a_pass is False (pass --allow-tuned-gate-b after Gate A protocol refinement)")
        probs = load_frontier_problems("gate_b_60")
        clients, probe = configure_wp20_live_clients(dry_run=False)
        summary = run_frontier_schedule_stage(
            split_name="gate_b_60",
            problems=probs,
            clients=clients,
            probe_info=probe,
            flagship_path=flagship_path,
            problem_workers=args.problem_workers,
            max_api_concurrency=args.max_api_concurrency,
            resume=bool(args.resume),
            overwrite=bool(args.overwrite),
        )
        print(json.dumps({"ok": True, "split": "gate_b_60", "arm_summaries": summary["arm_summaries"]}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
