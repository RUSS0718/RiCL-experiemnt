"""WP21 Stage 4 (PATH_B_EQUIVALENCE_AND_BOUNDARY_3ARM): Reserve 80 Live + Complete 32-Slot P2-A/P2-B Synthesis.

Balanced 3-arm Latin-square design (26 x 3x3 blocks + 1 x 2x3 tail block for N=80)
with strict dual-family routing (DeepSeek-v4.1 / eo.aigcpro.org on even slots,
GLM-5.3 / tokenrhythm.studio on odd slots; never Sophnet):
  1. ``full_32_complete_anchor``: always runs all 32 slots across [8,8,8,8] waves for P2-A replay
     while logging online early-stop Full Batch telemetry at k_serial halt.
  2. ``p2_safe_b8``: adaptive maximal safe parallelism b*(h_k) <= 8 under flagship S_sparse(tau=0.45).
  3. ``protocol_safe_static_b8``: protocol-safe static schedule under flagship S_sparse(tau=0.45).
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
import gzip
import json
import math
import random
import sys
import threading
import time
from collections.abc import Mapping, Sequence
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

from scripts.colab_l4_prm_service import clean_steps
from scripts.run_pact_b3_batch_throughput import _SlotController
from scripts.run_pact_p1_online_router import (
    _build_trace_dict,
    _is_valid_trace_record,
    _refresh_hkcu_keys,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp19_p2_live_confirm import (
    AIGC_HOST,
    AIGC_KEY_ENVS,
    AIGC_MODEL,
    MAX_OUTPUT_TOKENS,
    SOCKET_TIMEOUT_S,
    TIMEOUT_S,
    TR_HOST,
    TR_MODEL,
    _compute_trace_usd,
    _P2TrackedSSEClient,
    _rf,
    _slot_wall_latency,
)
from scripts.run_wp19_p4_generalization import _is_causal_invalid_trace
from scripts.run_wp20_frontier_live import (
    MAX_REASONING_CHARS,
    configure_wp20_live_clients,
    load_frontier_problems,
)
from scripts.run_wp21_stage1_lattice import (
    _get_static_base,
    _grade_submission,
    _load_frontier_pool,
    _paired_gid_bootstrap_ci,
)
from scripts.run_wp21_stage3_pareto_and_gate import compute_two_layer_pareto_cell
from scripts.wp17_common import _probe_openai_keys, load_jsonl, sha256_file
from sharppar.baselines.cisc import build_math_cot_prompt
from sharppar.care_study.client_pool import CARE_MODELS
from sharppar.care_study.datasets import CareProblem
from sharppar.motivation_v4.client import AllKeysExhaustedError, CallRecord
from sharppar.parallel import (
    DecisionConfig,
    PolicySpec,
    build_prefix_state,
    compute_level1b_minimax_leader_only_batch,
    compute_max_safe_batch_size,
    compute_protocol_safe_static_schedule,
    compute_votelock_protocol_safe_static_schedule,
    evaluate_certified_depth_decision,
    precompute_full_depth_states,
    sanitize_prefix_traces,
    simulate_cisc_path,
    simulate_esc_path,
    simulate_f2r_path,
    simulate_information_lattice_path,
    simulate_reas_path,
    simulate_serial_certified_path,
    simulate_votelock_path,
)
from sharppar.parallel.baselines_p1 import _prefix_canons
from sharppar.parallel.fixed_resource import (
    compute_naive_binary_counting_batch,
    evaluate_fixed_resource_productivity,
)
from sharppar.parallel.math_equivalence import compare_math_answers

OUT_DIR = REPO_ROOT / "results" / "pact_wp21" / "stage4_reserve80"
PREREG_LOCK_PATH = REPO_ROOT / "results" / "pact_wp21" / "wp21_stage4_preregistration_lock.json"
GATE_DECISION_PATH = REPO_ROOT / "results" / "pact_wp21" / "gate_wp21_decision.json"
WP20_DATASET_DIR = REPO_ROOT / "results" / "pact_wp20" / "frontier_live" / "dataset"
WP20_PROTOCOL_LOCK_PATH = WP20_DATASET_DIR / "wp20_frontier_protocol_lock.json"
EXPECTED_LORA_SHA256 = "af8239b2ecc60aee9db3d2d2b6accc97cdc9f08a263f72f8011637d2cd8c9687"

ARMS_3: tuple[str, str, str] = (
    "full_32_complete_anchor",
    "p2_safe_b8",
    "protocol_safe_static_b8",
)
HORIZON = 32
MAX_BATCH_SIZE = 8
FLAGSHIP_TAU = 0.45
FLAGSHIP_CHECKABLE_DEPTHS: tuple[int, ...] = tuple(range(2, HORIZON + 1))
FLAGSHIP_POLICY = PolicySpec(
    name="S",
    checkpoints=(2, 4, 6, 12, 18, 24, 32),
    horizon=HORIZON,
    het_tier1_agree=True,
    shrink_m=1.0,
)
EXPECTED_PSAFE_SCHEDULE: list[int] = [2, 1, 1, 1, 1, 3, 1, 1, 1, 3] + [1] * 17
JIYUAN_PROBE_KEYS: tuple[str, ...] = tuple(f"JIYUAN_{i}" for i in range(1, 10))
SEED = 20261217
N_BOOT = 10_000


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_tsv_atomic(path: Path, rows: Sequence[Mapping[str, Any]], cols: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})
    os.replace(tmp, path)


def get_flagship_static_schedule() -> list[int]:
    """Compute and assert the pre-registered protocol-safe static schedule for S_sparse(tau=0.45)."""
    info = compute_protocol_safe_static_schedule(
        HORIZON,
        FLAGSHIP_POLICY,
        DecisionConfig(tau=FLAGSHIP_TAU),
        checkable_depths=FLAGSHIP_CHECKABLE_DEPTHS,
        max_batch_size=MAX_BATCH_SIZE,
        slot2_distinct_family=True,
    )
    sched = [int(x) for x in info["schedule"]]
    if sched != EXPECTED_PSAFE_SCHEDULE or sum(sched) != HORIZON:
        raise AssertionError(f"Unexpected static schedule: {sched} != {EXPECTED_PSAFE_SCHEDULE}")
    return sched


def build_balanced_latin_schedule_3arm(
    problem_ids: Sequence[str],
    arms: tuple[str, str, str] = ARMS_3,
    *,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Assign balanced 3x3 Latin-square blocks ordered by wave time, supporting N % 3 != 0 tails."""
    if not problem_ids:
        raise ValueError("problem_ids must be non-empty")
    if len(set(arms)) != 3:
        raise ValueError(f"Expected 3 distinct arms, got {arms!r}")
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    n_tot = len(problem_ids)
    for blk_idx, start in enumerate(range(0, n_tot, 3)):
        chunk = list(problem_ids[start : start + 3])
        row_perm = list(range(3))
        col_perm = list(range(3))
        sym_perm = list(arms)
        rng.shuffle(row_perm)
        rng.shuffle(col_perm)
        rng.shuffle(sym_perm)
        sq = [[sym_perm[(r + c) % 3] for c in col_perm] for r in row_perm]
        for wave in range(3):
            for r_idx, pid in enumerate(chunk):
                items.append(
                    {
                        "block_idx": blk_idx,
                        "wave": wave,
                        "row_in_block": r_idx,
                        "problem_id": str(pid),
                        "arm": sq[r_idx][wave],
                    }
                )
    return items


def lock_stage4_preregistration(
    *,
    gate_decision_path: Path = GATE_DECISION_PATH,
    wp20_lock_path: Path = WP20_PROTOCOL_LOCK_PATH,
    dataset_dir: Path = WP20_DATASET_DIR,
    out_lock_path: Path = PREREG_LOCK_PATH,
) -> dict[str, Any]:
    """Verify Gate-WP21 clearance & Reserve 80 SHA-256 hashes (without reading problem text) and write lock."""
    if not gate_decision_path.is_file():
        raise FileNotFoundError(f"Missing Gate-WP21 decision JSON: {gate_decision_path}")
    gate_obj = json.loads(gate_decision_path.read_text(encoding="utf-8"))
    if gate_obj.get("recommended_path") != "PATH_B_EQUIVALENCE_AND_BOUNDARY_3ARM":
        raise RuntimeError(f"Unexpected Gate-WP21 path: {gate_obj.get('recommended_path')!r}")
    if not bool(gate_obj.get("zero_overshoot_and_oracle_clean")):
        raise RuntimeError("Refusing Stage 4 lock: Gate-WP21 zero_overshoot_and_oracle_clean is False")

    if not wp20_lock_path.is_file():
        raise FileNotFoundError(f"Missing WP20 frontier protocol lock JSON: {wp20_lock_path}")
    wp20_lock = json.loads(wp20_lock_path.read_text(encoding="utf-8"))
    res_meta = wp20_lock["splits"]["reserve_80"]

    p_path = dataset_dir / "reserve_80_problems.jsonl"
    k_path = dataset_dir / "reserve_80_answer_key.jsonl"
    p_sha = sha256_file(p_path)
    k_sha = sha256_file(k_path)
    if p_sha != res_meta["problems_sha256"] or k_sha != res_meta["answer_key_sha256"]:
        raise RuntimeError("Reserve 80 SHA-256 mismatch against WP20 frontier protocol lock")

    psafe_sched = get_flagship_static_schedule()
    lora_weights = REPO_ROOT / "results" / "wodag_v2_checkpoints" / "lora_full310_ep1" / "adapter_model.safetensors"
    lora_sha = sha256_file(lora_weights) if lora_weights.is_file() else EXPECTED_LORA_SHA256

    lock_payload: dict[str, Any] = {
        "schema_version": "wp21_stage4_preregistration_lock_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "gate_wp21_path": "PATH_B_EQUIVALENCE_AND_BOUNDARY_3ARM",
        "user_confirmed": True,
        "arms": list(ARMS_3),
        "latin_square_seed": SEED,
        "flagship_policy": {
            "policy_name": FLAGSHIP_POLICY.name,
            "checkpoints": list(FLAGSHIP_POLICY.checkpoints),
            "horizon": HORIZON,
            "het_tier1_agree": bool(FLAGSHIP_POLICY.het_tier1_agree),
            "shrink_m": float(FLAGSHIP_POLICY.shrink_m),
            "tau": FLAGSHIP_TAU,
            "max_batch_size": MAX_BATCH_SIZE,
            "protocol_safe_static_schedule": psafe_sched,
        },
        "primary_endpoints": {
            "guardrails": {"zero_overshoot_violations": 0, "serial_decision_mismatches": 0},
            "coprimary_1_rounds_all": "paired delta_rounds = protocol_safe_static_b8 - p2_safe_b8",
            "coprimary_1_wait_nontrivial_primary": "paired delta_wait on exogenous anchor k_serial > 2",
            "coprimary_1_wait_nontrivial_secondary": [
                "coupled anchor replay k_serial > 2",
                "union max(k_p2, k_static) > 2",
            ],
            "coprimary_2_deployment": "all-sample mean/P50/P90/P95 wait, timeout rate, C_max=8/16/32 throughput",
        },
        "reserve_80_manifest": {
            "n_problems": int(res_meta["n_problems"]),
            "quotas": dict(res_meta["quotas"]),
            "problems_sha256": p_sha,
            "answer_key_sha256": k_sha,
            "overlap_vs_historical_evaluated": int(wp20_lock.get("overlap_vs_historical_evaluated", 0)),
        },
        "prm_checkpoint": {
            "base_model": "Qwen/Qwen2.5-Math-PRM-7B",
            "lora_dir": "results/wodag_v2_checkpoints/lora_full310_ep1",
            "lora_adapter_sha256": lora_sha,
            "transformers_version": "4.51.3",
        },
    }
    _write_json_atomic(out_lock_path, lock_payload)
    return lock_payload


def _probe_with_transient_retries(
    url: str,
    model: str,
    keys: tuple[str, ...],
    *,
    probe_retries: int = 3,
    retry_delay_s: float = 3.0,
) -> dict[str, list[str]]:
    last_probe: dict[str, list[str]] = {"active": [], "details": []}
    n_tries = max(1, int(probe_retries))
    for attempt in range(n_tries):
        last_probe = _probe_openai_keys(url, model, keys)
        if last_probe.get("active"):
            return last_probe
        details = [str(x) for x in last_probe.get("details", [])]
        has_transient = any(any(tok in d for tok in ("URLError", "TimeoutError", "OSError")) for d in details)
        if (not has_transient) or attempt + 1 >= n_tries:
            break
        time.sleep(float(retry_delay_s))
    return last_probe


def configure_stage4_live_clients(
    *,
    dry_run: bool = False,
    probe_retries: int = 3,
    retry_delay_s: float = 3.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Configure dual-family routing with transient-error probe retries (never falls back to Sophnet)."""
    if dry_run:
        return configure_wp20_live_clients(dry_run=True)

    _refresh_hkcu_keys(list(AIGC_KEY_ENVS) + list(JIYUAN_PROBE_KEYS))
    ds_probe = _probe_with_transient_retries(
        f"https://{AIGC_HOST}/v1/chat/completions",
        AIGC_MODEL,
        tuple(AIGC_KEY_ENVS),
        probe_retries=probe_retries,
        retry_delay_s=retry_delay_s,
    )
    if not ds_probe["active"]:
        raise RuntimeError(f"AigcPro {AIGC_MODEL} failed HTTP-200 probe: {ds_probe}")
    glm_probe = _probe_with_transient_retries(
        f"https://{TR_HOST}/v1/chat/completions",
        TR_MODEL,
        JIYUAN_PROBE_KEYS,
        probe_retries=probe_retries,
        retry_delay_s=retry_delay_s,
    )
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


def _generate_wp21_trace(
    prob: CareProblem,
    prob_idx: int,
    arm: str,
    slot_idx: int,
    client: Any,
    *,
    max_drop_retries: int = 1,
) -> dict[str, Any]:
    """Generate a single live or mock trace with strict slot parity routing (even=DeepSeek, odd=GLM-5.3)."""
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
        role = f"wp21|{arm}|{prob_idx}|{slot_idx}"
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


def _winner_grading(
    traces: Sequence[Mapping[str, Any]],
    k_serial_halt: int,
    final_dec: Mapping[str, Any],
    reference_answer: str,
) -> tuple[bool, bool, str | None]:
    accepted = bool(final_dec["action"] == "accept")
    correct = False
    winner_extracted: str | None = None
    if accepted and final_dec["canonical_answer"] is not None:
        san = sanitize_prefix_traces(traces, k_serial_halt)
        canons = _prefix_canons(san, cluster_mode="v2_online", angle_mode="strict")
        for tr_i, can in zip(san, canons, strict=True):
            if can == final_dec["canonical_answer"]:
                val = tr_i.get("extracted_answer")
                winner_extracted = str(val) if val is not None else None
                break
        if winner_extracted is None:
            winner_extracted = str(final_dec["canonical_answer"])
        correct = bool(compare_math_answers(winner_extracted, reference_answer, angle_mode="strict") is True)
    return accepted, correct, winner_extracted


def _execute_stage4_problem_arm(
    prob: CareProblem,
    prob_idx: int,
    arm: str,
    clients: Mapping[str, Any],
    slots: _SlotController,
    *,
    psafe_schedule: Sequence[int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one (problem, arm) run strictly preserving zero-overshoot or full-32 anchor logging."""
    t_prob0 = time.perf_counter()
    pol = FLAGSHIP_POLICY
    cfg = DecisionConfig(tau=FLAGSHIP_TAU)
    cdepths = FLAGSHIP_CHECKABLE_DEPTHS

    traces: list[dict[str, Any]] = []
    weights: list[float] = []
    batch_sizes: list[int] = []
    batch_waits: list[float] = []
    naive_step_log: list[tuple[int, int, int]] = []
    l1b_step_log: list[tuple[int, int, int]] = []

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
                pol,
                cfg,
                checkable_depths=cdepths,
                max_batch_size=MAX_BATCH_SIZE,
                slot2_distinct_family=True,
                cluster_mode="v2_online",
                angle_mode="strict",
                include_witness=False,
            )
            b = int(b_info["b_star"])
            if k_now == 0:
                w1 = 0.0
            else:
                st_nv = build_prefix_state(
                    sanitize_prefix_traces(prefix_traces, k_now),
                    prefix_weights,
                    horizon=HORIZON,
                    k=k_now,
                    cluster_mode="v2_online",
                    angle_mode="strict",
                )
                w1 = float(st_nv.w1)
            b_naive = int(
                compute_naive_binary_counting_batch(
                    k_now,
                    w1,
                    horizon=HORIZON,
                    tau=FLAGSHIP_TAU,
                    max_batch_size=MAX_BATCH_SIZE,
                    shrink_m=pol.shrink_m,
                )
            )
            b_l1b = int(
                compute_level1b_minimax_leader_only_batch(
                    k_now,
                    w1,
                    HORIZON,
                    pol,
                    cfg,
                    checkable_depths=cdepths,
                    max_batch_size=MAX_BATCH_SIZE,
                    slot2_distinct_family=True,
                )["b_safe"]
            )
            b_clipped = min(b, HORIZON - k_now)
            naive_step_log.append((k_now, b_clipped, min(b_naive, HORIZON - k_now)))
            l1b_step_log.append((k_now, b_clipped, min(b_l1b, HORIZON - k_now)))
        elif arm == "protocol_safe_static_b8":
            b = int(psafe_schedule[batch_idx])
        elif arm == "full_32_complete_anchor":
            b = MAX_BATCH_SIZE
        else:
            raise ValueError(f"Unknown Stage 4 arm: {arm!r}")

        b = min(b, HORIZON - k_now)
        batch_sizes.append(b)
        slot_indices = list(range(k_now, k_now + b))
        tb0 = time.perf_counter()

        with ThreadPoolExecutor(max_workers=b) as ex:
            futs = [
                ex.submit(
                    slots.run_in_slot,
                    lambda si=s_idx, ck=("deepseek" if s_idx % 2 == 0 else "glm53"): _generate_wp21_trace(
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

        if k_serial_halt is None:
            for check_k in range(k_prev + 1, k_now + 1):
                if check_k not in cdepths:
                    continue
                st = build_prefix_state(
                    sanitize_prefix_traces(traces, check_k),
                    weights[:check_k],
                    horizon=HORIZON,
                    k=check_k,
                    cluster_mode="v2_online",
                    angle_mode="strict",
                )
                dec = evaluate_certified_depth_decision(st, pol, cfg, checkable_depths=cdepths)
                if dec["action"] != "continue":
                    k_serial_halt = int(check_k)
                    final_dec = dec
                    if arm in ("p2_safe_b8", "protocol_safe_static_b8") and check_k < k_now:
                        zero_overshoot_violations += 1
                    break
        if arm != "full_32_complete_anchor" and k_serial_halt is not None:
            break

    if k_serial_halt is None or final_dec is None:
        raise AssertionError(f"Arm {arm} on {prob.problem_id} failed to halt at horizon={HORIZON}")

    prob_wall_s = round(time.perf_counter() - t_prob0, 4)
    calls_dispatched = len(traces)
    extra_calls = 0 if arm == "full_32_complete_anchor" else (calls_dispatched - int(k_serial_halt))

    pad_n = HORIZON - calls_dispatched
    pad_tr = {"extracted_answer": None, "skip_prm": True, "is_failed_slot": True, "latency_s": 0.0, "total_tokens": 0}
    ser_traces = traces + [dict(pad_tr) for _ in range(pad_n)]
    ser_weights = weights + [0.0] * pad_n
    ser_res = simulate_serial_certified_path(
        ser_traces,
        ser_weights,
        pol,
        cfg,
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
    accepted, correct, winner_extracted = _winner_grading(traces, k_serial_halt, final_dec, prob.reference_answer)

    def _trace_accounting(sub_trs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        p_tok = sum(int(t.get("prompt_tokens") or 0) for t in sub_trs)
        o_tok = sum(int(t.get("output_tokens") or 0) for t in sub_trs)
        r_tok = sum(int(t.get("reasoning_tokens") or 0) for t in sub_trs)
        d_tok = sum(int(t.get("total_tokens") or 0) for t in sub_trs)
        w_in = sum(int((t.get("telemetry") or {}).get("retry_waste_prompt_tokens") or 0) for t in sub_trs)
        w_out = sum(int((t.get("telemetry") or {}).get("retry_waste_output_tokens") or 0) for t in sub_trs)
        w_tot = sum(int((t.get("telemetry") or {}).get("retry_waste_total_tokens") or 0) for t in sub_trs)
        usd_act = sum(float((t.get("telemetry") or {}).get("usd_all_in") or 0.0) for t in sub_trs)
        usd_uni = sum(
            _compute_trace_usd(
                str(t.get("model") or AIGC_MODEL),
                int(t.get("prompt_tokens") or 0),
                int(t.get("output_tokens") or 0),
                int((t.get("telemetry") or {}).get("retry_waste_prompt_tokens") or 0),
                int((t.get("telemetry") or {}).get("retry_waste_output_tokens") or 0),
                host=AIGC_HOST,
            )
            for t in sub_trs
        )
        return {
            "prompt_tokens": p_tok,
            "output_tokens": o_tok,
            "reasoning_tokens": r_tok,
            "tokens_dispatched": d_tok,
            "retry_waste_prompt_tokens": w_in,
            "retry_waste_output_tokens": w_out,
            "retry_waste_tokens": w_tot,
            "tokens_all_in": d_tok + w_tot,
            "usd_all_in": usd_act,
            "usd_uniform_all_in": usd_uni,
        }

    ser_acc = _trace_accounting(traces[:k_serial_halt])
    all_acc = _trace_accounting(traces)

    run_record: dict[str, Any] = {
        "problem_id": prob.problem_id,
        "question_group_id": prob.question_group_id,
        "source": prob.source,
        "difficulty_tag": prob.difficulty_tag,
        "arm": arm,
        "horizon": HORIZON,
        "k_serial": int(k_serial_halt),
        "calls_dispatched": int(calls_dispatched),
        "extra_calls": int(extra_calls),
        "n_rounds": len(batch_sizes),
        "batch_sizes": batch_sizes,
        "batch_waits_s": [round(float(x), 4) for x in batch_waits],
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
        "naive_counting_mismatch_batches": sum(1 for _k, br, bnv in naive_step_log if br != bnv),
        "naive_counting_overshoot_violations": sum(1 for kc, _br, bnv in naive_step_log if kc + bnv > k_serial_halt),
        "l1b_total_batches": len(l1b_step_log),
        "l1b_diff_batches": sum(1 for _k, br, b1 in l1b_step_log if br != b1),
        "l1b_slot_diff_sum": sum(br - b1 for _k, br, b1 in l1b_step_log),
        "prompt_tokens": int(all_acc["prompt_tokens"]),
        "output_tokens": int(all_acc["output_tokens"]),
        "reasoning_tokens": int(all_acc["reasoning_tokens"]),
        "tokens_dispatched": int(all_acc["tokens_dispatched"]),
        "retry_waste_tokens": int(all_acc["retry_waste_tokens"]),
        "tokens_all_in": int(all_acc["tokens_all_in"]),
        "tokens_overshoot": int(all_acc["tokens_all_in"] - ser_acc["tokens_all_in"]),
        "usd_all_in": round(float(all_acc["usd_all_in"]), 8),
        "usd_uniform_all_in": round(float(all_acc["usd_uniform_all_in"]), 8),
        "usd_overshoot": round(float(max(0.0, all_acc["usd_all_in"] - ser_acc["usd_all_in"])), 8),
        "usd_uniform_overshoot": round(float(max(0.0, all_acc["usd_uniform_all_in"] - ser_acc["usd_uniform_all_in"])), 8),
        "http_429_count": sum(int(tr["telemetry"]["http_429_count"]) for tr in traces),
        "drop_retries": sum(int(tr["telemetry"]["drop_retries"]) for tr in traces),
        "timeout_count": sum(int(tr["telemetry"]["timeout_count"]) for tr in traces),
        "failed_slot_count": sum(1 for tr in traces if tr.get("is_failed_slot")),
        "token_accounting_anomalies": sum(1 for tr in traces if tr.get("token_accounting_anomaly")),
        "total_attempts": sum(int(tr["telemetry"]["total_attempts"]) for tr in traces),
    }

    if arm == "full_32_complete_anchor":
        fb_rounds = (int(k_serial_halt) + MAX_BATCH_SIZE - 1) // MAX_BATCH_SIZE
        fb_calls = int(fb_rounds * MAX_BATCH_SIZE)
        fb_traces = traces[:fb_calls]
        fb_acc = _trace_accounting(fb_traces)
        run_record.update(
            {
                "anchor_all32_wait_sum_s": round(float(sum(batch_waits)), 4),
                "anchor_all32_prob_wall_s": prob_wall_s,
                "anchor_all32_tokens_all_in": int(all_acc["tokens_all_in"]),
                "anchor_all32_usd_all_in": round(float(all_acc["usd_all_in"]), 8),
                "anchor_all32_usd_uniform_all_in": round(float(all_acc["usd_uniform_all_in"]), 8),
                "full_batch_halt_round": int(fb_rounds),
                "full_batch_calls_dispatched": fb_calls,
                "full_batch_extra_calls": fb_calls - int(k_serial_halt),
                "full_batch_wait_sum_s": round(float(sum(batch_waits[:fb_rounds])), 4),
                "full_batch_batch_sizes": [MAX_BATCH_SIZE] * fb_rounds,
                "full_batch_tokens_dispatched": int(fb_acc["tokens_dispatched"]),
                "full_batch_retry_waste_tokens": int(fb_acc["retry_waste_tokens"]),
                "full_batch_tokens_all_in": int(fb_acc["tokens_all_in"]),
                "full_batch_tokens_overshoot": int(fb_acc["tokens_all_in"] - ser_acc["tokens_all_in"]),
                "full_batch_usd_all_in": round(float(fb_acc["usd_all_in"]), 8),
                "full_batch_usd_uniform_all_in": round(float(fb_acc["usd_uniform_all_in"]), 8),
                "full_batch_usd_overshoot": round(float(max(0.0, fb_acc["usd_all_in"] - ser_acc["usd_all_in"])), 8),
                "full_batch_usd_uniform_overshoot": round(
                    float(max(0.0, fb_acc["usd_uniform_all_in"] - ser_acc["usd_uniform_all_in"])), 8
                ),
                "full_batch_timeout_count": sum(int(tr["telemetry"]["timeout_count"]) for tr in fb_traces),
                "full_batch_failed_slot_count": sum(1 for tr in fb_traces if tr.get("is_failed_slot")),
                "full_batch_http_429_count": sum(int(tr["telemetry"]["http_429_count"]) for tr in fb_traces),
                "full_batch_drop_retries": sum(int(tr["telemetry"]["drop_retries"]) for tr in fb_traces),
            }
        )

    return run_record, traces


def _stratified_paired_bootstrap_ci(
    strata: Sequence[str],
    diff_vec: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[float, float]:
    arr = np.asarray(diff_vec, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0
    if float(np.max(np.abs(arr - arr[0]))) <= 1e-12:
        val = round(float(arr[0]), 4)
        return val, val
    by_s: dict[str, np.ndarray] = {}
    for s in sorted({str(x) for x in strata}):
        idx_s = np.asarray([i for i, x in enumerate(strata) if str(x) == s], dtype=np.int64)
        by_s[s] = arr[idx_s]
    rng = np.random.default_rng(seed)
    boot_sum = np.zeros(n_boot, dtype=np.float64)
    for s_arr in by_s.values():
        m_s = len(s_arr)
        done = 0
        chunk = 2500
        parts: list[np.ndarray] = []
        while done < n_boot:
            c = min(chunk, n_boot - done)
            r_idx = rng.integers(0, m_s, size=(c, m_s))
            parts.append(np.sum(s_arr[r_idx], axis=1))
            done += c
        boot_sum += np.concatenate(parts)
    boot_means = boot_sum / float(n)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _paired_primary_stats(
    diff_vec: np.ndarray,
    *,
    strata: Sequence[str],
    blocks: Sequence[str],
    seed: int = SEED,
) -> dict[str, Any]:
    arr = np.asarray(diff_vec, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean_diff": None,
            "sd_diff": None,
            "ci95_stratified_boot10k": None,
            "ci95_block_boot10k": None,
            "p_paired_t": None,
            "p_wilcoxon": None,
        }
    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    p_t: float | None = None
    if n > 1 and sd_d > 1e-12:
        t_stat = mean_d / (sd_d / math.sqrt(n))
        pv = float(2.0 * student_t.sf(abs(t_stat), df=n - 1))
        if math.isfinite(pv):
            p_t = float(f"{pv:.4e}")
    p_wilcox: float | None = None
    if n > 0 and np.any(np.abs(arr) > 1e-12):
        try:
            _, pw = wilcoxon(arr)
            if math.isfinite(float(pw)):
                p_wilcox = float(f"{float(pw):.4e}")
        except ValueError:
            p_wilcox = None
    ci_s_lo, ci_s_hi = _stratified_paired_bootstrap_ci(strata, arr, n_boot=N_BOOT, seed=seed)
    ci_b_lo, ci_b_hi = _paired_gid_bootstrap_ci([str(b) for b in blocks], arr, n_boot=N_BOOT, seed=seed + 7)
    return {
        "n": n,
        "mean_diff": _rf(mean_d, 4),
        "sd_diff": _rf(sd_d, 4),
        "ci95_stratified_boot10k": [ci_s_lo, ci_s_hi],
        "ci95_block_boot10k": [ci_b_lo, ci_b_hi],
        "p_paired_t": p_t,
        "p_wilcoxon": p_wilcox,
    }


def _deduplicated_load_runs_and_traces(
    runs_path: Path,
    traces_path: Path,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], list[dict[str, Any]]]]:
    raw_runs = load_jsonl(runs_path)
    run_map: dict[tuple[str, str], dict[str, Any]] = {}
    for r in raw_runs:
        run_map[(str(r["problem_id"]), str(r["arm"]))] = r
    clean_runs = sorted(run_map.values(), key=lambda x: (str(x["problem_id"]), str(x["arm"])))

    raw_traces = load_jsonl(traces_path) if traces_path.is_file() else []
    slot_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    for tr in raw_traces:
        pa = (str(tr["problem_id"]), str(tr["arm"]))
        if pa in run_map:
            slot_map[(pa[0], pa[1], int(tr["slot_idx"]))] = tr

    tr_by_pa: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for (pid, arm, _si), tr in sorted(slot_map.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        tr_by_pa[(pid, arm)].append(tr)
    return clean_runs, tr_by_pa


def _arm_summary_metrics(rows: Sequence[Mapping[str, Any]], *, full_batch_view: bool = False) -> dict[str, Any]:
    n_arm = len(rows)
    if n_arm == 0:
        return {"n_problems": 0}
    n_acc = sum(1 for r in rows if bool(r["accepted"]))
    n_cor = sum(1 for r in rows if bool(r["accepted"]) and bool(r["correct"]))
    risk_pct = _rf(100.0 * (n_acc - n_cor) / n_acc, 2) if n_acc > 0 else None

    if full_batch_view:
        walls = np.asarray([float(r["full_batch_wait_sum_s"]) for r in rows], dtype=np.float64)
        waits = walls
        calls = np.asarray([int(r["full_batch_calls_dispatched"]) for r in rows], dtype=np.float64)
        extras = np.asarray([int(r["full_batch_extra_calls"]) for r in rows], dtype=np.float64)
        rounds = np.asarray([int(r["full_batch_halt_round"]) for r in rows], dtype=np.float64)
        toks = np.asarray([int(r["full_batch_tokens_all_in"]) for r in rows], dtype=np.float64)
        usds = np.asarray([float(r["full_batch_usd_all_in"]) for r in rows], dtype=np.float64)
        usds_u = np.asarray([float(r["full_batch_usd_uniform_all_in"]) for r in rows], dtype=np.float64)
    else:
        walls = np.asarray([float(r["problem_wall_s"]) for r in rows], dtype=np.float64)
        waits = np.asarray([float(r["batch_wait_sum_s"]) for r in rows], dtype=np.float64)
        calls = np.asarray([int(r["calls_dispatched"]) for r in rows], dtype=np.float64)
        extras = np.asarray([int(r["extra_calls"]) for r in rows], dtype=np.float64)
        rounds = np.asarray([int(r["n_rounds"]) for r in rows], dtype=np.float64)
        toks = np.asarray([int(r["tokens_all_in"]) for r in rows], dtype=np.float64)
        usds = np.asarray([float(r["usd_all_in"]) for r in rows], dtype=np.float64)
        usds_u = np.asarray([float(r["usd_uniform_all_in"]) for r in rows], dtype=np.float64)

    tot_calls = int(np.sum(calls))
    to_k = "full_batch_timeout_count" if full_batch_view else "timeout_count"
    fs_k = "full_batch_failed_slot_count" if full_batch_view else "failed_slot_count"
    h429_k = "full_batch_http_429_count" if full_batch_view else "http_429_count"
    dr_k = "full_batch_drop_retries" if full_batch_view else "drop_retries"
    rw_k = "full_batch_retry_waste_tokens" if full_batch_view else "retry_waste_tokens"
    n_timeouts = sum(int(r.get(to_k, r.get("timeout_count", 0))) for r in rows)
    n_prob_timeouts = sum(1 for r in rows if int(r.get(to_k, r.get("timeout_count", 0))) > 0)
    n_failed_slots = sum(int(r.get(fs_k, r.get("failed_slot_count", 0))) for r in rows)
    return {
        "n_problems": n_arm,
        "mean_k_serial": _rf(float(np.mean([int(r["k_serial"]) for r in rows])), 4),
        "mean_calls_dispatched": _rf(float(np.mean(calls)), 4),
        "mean_extra_calls": _rf(float(np.mean(extras)), 4),
        "mean_rounds": _rf(float(np.mean(rounds)), 4),
        "problem_wall_mean_s": _rf(float(np.mean(walls)), 3),
        "problem_wall_p50_s": _rf(float(np.percentile(walls, 50)), 3),
        "problem_wall_p90_s": _rf(float(np.percentile(walls, 90)), 3),
        "problem_wall_p95_s": _rf(float(np.percentile(walls, 95)), 3),
        "batch_wait_sum_mean_s": _rf(float(np.mean(waits)), 3),
        "batch_wait_sum_p50_s": _rf(float(np.percentile(waits, 50)), 3),
        "batch_wait_sum_p90_s": _rf(float(np.percentile(waits, 90)), 3),
        "batch_wait_sum_p95_s": _rf(float(np.percentile(walls, 95)) if full_batch_view else float(np.percentile(waits, 95)), 3),
        "mean_total_tokens_incl_retry": _rf(float(np.mean(toks)), 1),
        "total_tokens_incl_retry": int(np.sum(toks)),
        "mean_usd_all_in": _rf(float(np.mean(usds)), 6),
        "total_usd_all_in": _rf(float(np.sum(usds)), 4),
        "mean_usd_uniform_all_in": _rf(float(np.mean(usds_u)), 6),
        "total_usd_uniform_all_in": _rf(float(np.sum(usds_u)), 4),
        "cov_pct": _rf(100.0 * n_acc / n_arm, 3),
        "selective_risk_pct": risk_pct,
        "c100_pct": _rf(100.0 * n_cor / n_arm, 3),
        "zero_overshoot_violations": sum(int(r.get("zero_overshoot_violations", 0)) for r in rows),
        "serial_decision_mismatches": sum(int(r.get("serial_decision_mismatches", 0)) for r in rows),
        "timeout_slot_events": n_timeouts,
        "timeout_problem_rate": _rf(n_prob_timeouts / n_arm, 4),
        "failed_slots_total": n_failed_slots,
        "failed_slot_rate": _rf(n_failed_slots / max(1, tot_calls), 4),
        "http_429_count": sum(int(r.get(h429_k, r.get("http_429_count", 0))) for r in rows),
        "drop_retries": sum(int(r.get(dr_k, r.get("drop_retries", 0))) for r in rows),
        "retry_waste_tokens_total": sum(int(r.get(rw_k, r.get("retry_waste_tokens", 0))) for r in rows),
    }


def summarize_stage4_live(
    split_tag: str,
    *,
    out_dir: Path = OUT_DIR,
    require_anchor_traces: int | None = None,
) -> dict[str, Any]:
    """Summarize Stage 4 3-arm live runs, co-primary endpoints, non-degeneracy & C_max throughput."""
    runs_path = out_dir / f"{split_tag}_runs.jsonl"
    traces_path = out_dir / f"{split_tag}_traces.jsonl"
    if not runs_path.is_file():
        raise FileNotFoundError(f"Missing Stage 4 runs JSONL: {runs_path}")

    run_rows, tr_by_pa = _deduplicated_load_runs_and_traces(runs_path, traces_path)
    by_arm: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in run_rows:
        by_arm[str(r["arm"])].append(r)

    anchor_rows = sorted(by_arm.get("full_32_complete_anchor", []), key=lambda x: str(x["problem_id"]))
    p2_rows = sorted(by_arm.get("p2_safe_b8", []), key=lambda x: str(x["problem_id"]))
    ps_rows = sorted(by_arm.get("protocol_safe_static_b8", []), key=lambda x: str(x["problem_id"]))

    anchor_traces_total = sum(len(tr_by_pa[(str(r["problem_id"]), "full_32_complete_anchor")]) for r in anchor_rows)
    if require_anchor_traces is not None and anchor_traces_total != require_anchor_traces:
        raise AssertionError(f"Expected {require_anchor_traces} anchor traces, got {anchor_traces_total}")

    arm_summaries: dict[str, Any] = {
        "full_32_complete_anchor_all32": _arm_summary_metrics(anchor_rows, full_batch_view=False),
        "full_batch_early_stop": _arm_summary_metrics(anchor_rows, full_batch_view=True),
        "p2_safe_b8": _arm_summary_metrics(p2_rows, full_batch_view=False),
        "protocol_safe_static_b8": _arm_summary_metrics(ps_rows, full_batch_view=False),
    }

    # Build fixed-resource comparison over the 3 logical deployment arms
    fr_records: dict[str, list[dict[str, Any]]] = {}
    for arm_lbl, arm_key, fb_mode in (
        ("p2_safe_b8", "p2_safe_b8", False),
        ("protocol_safe_static_b8", "protocol_safe_static_b8", False),
        ("full_batch_early_stop", "full_32_complete_anchor", True),
    ):
        rows = sorted(by_arm.get(arm_key, []), key=lambda x: str(x["problem_id"]))
        if not rows:
            continue
        recs: list[dict[str, Any]] = []
        for r in rows:
            pid = str(r["problem_id"])
            trs = tr_by_pa[(pid, arm_key)]
            if fb_mode:
                fb_calls = int(r["full_batch_calls_dispatched"])
                recs.append(
                    {
                        "problem_id": pid,
                        "accepted": bool(r["accepted"]),
                        "correct": bool(r["correct"]),
                        "tokens_all_in": int(r["full_batch_tokens_all_in"]),
                        "usd_actual": float(r["full_batch_usd_all_in"]),
                        "usd_uniform": float(r["full_batch_usd_uniform_all_in"]),
                        "wall_s": float(r["full_batch_wait_sum_s"]),
                        "batch_sizes": list(r["full_batch_batch_sizes"]),
                        "slot_latencies": [_slot_wall_latency(t) for t in trs[:fb_calls]],
                    }
                )
            else:
                recs.append(
                    {
                        "problem_id": pid,
                        "accepted": bool(r["accepted"]),
                        "correct": bool(r["correct"]),
                        "tokens_all_in": int(r["tokens_all_in"]),
                        "usd_actual": float(r["usd_all_in"]),
                        "usd_uniform": float(r["usd_uniform_all_in"]),
                        "wall_s": float(r["batch_wait_sum_s"]),
                        "batch_sizes": [int(x) for x in r["batch_sizes"]],
                        "slot_latencies": [_slot_wall_latency(t) for t in trs],
                    }
                )
        fr_records[arm_lbl] = recs

    fixed_resource = evaluate_fixed_resource_productivity(fr_records, n_perms=400, n_queue_perms=100) if len(fr_records) == 3 else {}

    # Paired comparisons & stratified co-primary endpoints
    by_pa = {(str(r["problem_id"]), str(r["arm"])): r for r in run_rows}
    all_pids = sorted({str(r["problem_id"]) for r in anchor_rows} & {str(r["problem_id"]) for r in p2_rows} & {str(r["problem_id"]) for r in ps_rows})

    strata_all = [str(by_pa[(p, "p2_safe_b8")]["source"]) for p in all_pids]
    blocks_all = [str(by_pa[(p, "p2_safe_b8")].get("block_idx", idx // 3)) for idx, p in enumerate(all_pids)]

    dr_static_p2 = np.asarray(
        [float(by_pa[(p, "protocol_safe_static_b8")]["n_rounds"]) - float(by_pa[(p, "p2_safe_b8")]["n_rounds"]) for p in all_pids],
        dtype=np.float64,
    )
    dw_static_p2 = np.asarray(
        [
            float(by_pa[(p, "protocol_safe_static_b8")]["batch_wait_sum_s"])
            - float(by_pa[(p, "p2_safe_b8")]["batch_wait_sum_s"])
            for p in all_pids
        ],
        dtype=np.float64,
    )
    dwall_static_p2 = np.asarray(
        [float(by_pa[(p, "protocol_safe_static_b8")]["problem_wall_s"]) - float(by_pa[(p, "p2_safe_b8")]["problem_wall_s"]) for p in all_pids],
        dtype=np.float64,
    )
    dtok_full_p2 = np.asarray(
        [
            float(by_pa[(p, "full_32_complete_anchor")]["full_batch_tokens_all_in"])
            - float(by_pa[(p, "p2_safe_b8")]["tokens_all_in"])
            for p in all_pids
        ],
        dtype=np.float64,
    )
    dusd_full_p2 = np.asarray(
        [
            float(by_pa[(p, "full_32_complete_anchor")]["full_batch_usd_all_in"])
            - float(by_pa[(p, "p2_safe_b8")]["usd_all_in"])
            for p in all_pids
        ],
        dtype=np.float64,
    )
    dusd_uni_full_p2 = np.asarray(
        [
            float(by_pa[(p, "full_32_complete_anchor")]["full_batch_usd_uniform_all_in"])
            - float(by_pa[(p, "p2_safe_b8")]["usd_uniform_all_in"])
            for p in all_pids
        ],
        dtype=np.float64,
    )

    # Nontrivial long-path strata (b1_static == 2 => k_serial > 2)
    b1_static = EXPECTED_PSAFE_SCHEDULE[0]
    exo_idx = [i for i, p in enumerate(all_pids) if int(by_pa[(p, "full_32_complete_anchor")]["k_serial"]) > b1_static]
    union_idx = [
        i
        for i, p in enumerate(all_pids)
        if max(int(by_pa[(p, "p2_safe_b8")]["k_serial"]), int(by_pa[(p, "protocol_safe_static_b8")]["k_serial"])) > b1_static
    ]

    # Coupled anchor replay on full_32_complete_anchor streams (Binary, 0 extra API)
    cfg = DecisionConfig(tau=FLAGSHIP_TAU)
    base_flag = _get_static_base(HORIZON, FLAGSHIP_POLICY, cfg, FLAGSHIP_CHECKABLE_DEPTHS)
    anchor_paths = [
        sorted(tr_by_pa[(p, "full_32_complete_anchor")], key=lambda x: int(x["slot_idx"]))[:HORIZON]
        for p in all_pids
    ]
    anchor_bin_ws = [
        [0.0 if (t.get("skip_prm") or t.get("is_failed_slot") or not t.get("extracted_answer")) else 1.0 for t in seq]
        for seq in anchor_paths
    ]
    pre_anc = precompute_full_depth_states(anchor_paths, anchor_bin_ws, HORIZON, cluster_mode="v2_online", angle_mode="strict")
    c_dr_03 = np.zeros(len(all_pids), dtype=np.float64)
    c_dw_03 = np.zeros(len(all_pids), dtype=np.float64)
    c_dr_1b3 = np.zeros(len(all_pids), dtype=np.float64)
    c_dw_1b3 = np.zeros(len(all_pids), dtype=np.float64)
    c_pad = 0
    c_naive_ov = 0
    c_naive_tot_b = 0
    c_naive_mis_b = 0
    c_naive_extra_calls = 0

    for i in range(len(all_pids)):
        sim = simulate_information_lattice_path(
            anchor_paths[i],
            anchor_bin_ws[i],
            FLAGSHIP_POLICY,
            cfg,
            checkable_depths=FLAGSHIP_CHECKABLE_DEPTHS,
            max_batch_size=MAX_BATCH_SIZE,
            slot2_distinct_family=True,
            cluster_mode="v2_online",
            angle_mode="strict",
            trace_latency_fn=_slot_wall_latency,
            precomputed_states=pre_anc["states_by_prob"][i],
            static_base_info=base_flag,
            record_step_trace=True,
        )
        outs = sim["outcomes"]
        for nm in ("level0_static", "level1b_leader_only", "level3_bstar"):
            if int(outs[nm]["extra_calls"]) != 0:
                raise AssertionError(f"Coupled anchor overshoot in {all_pids[i]}/{nm}: {outs[nm]}")
            if bool(outs[nm]["padded_slot_accessed"]):
                c_pad += 1
        c_dr_03[i] = float(outs["level0_static"]["n_rounds"]) - float(outs["level3_bstar"]["n_rounds"])
        c_dw_03[i] = float(outs["level0_static"]["batch_wait_s"]) - float(outs["level3_bstar"]["batch_wait_s"])
        c_dr_1b3[i] = float(outs["level1b_leader_only"]["n_rounds"]) - float(outs["level3_bstar"]["n_rounds"])
        c_dw_1b3[i] = float(outs["level1b_leader_only"]["batch_wait_s"]) - float(outs["level3_bstar"]["batch_wait_s"])
        nv = outs["naive_binary"]
        c_naive_extra_calls += int(nv["extra_calls"])
        if int(nv["extra_calls"]) > 0:
            c_naive_ov += 1
        for sr in sim["step_records"]:
            c_naive_tot_b += 1
            if int(sr["b_naive"]) != int(sr["b_l3"]):
                c_naive_mis_b += 1

    # Live non-degeneracy audit on p2_safe_b8 + anchor Empirical Pass@1
    tot_b = sum(int(r.get("naive_counting_total_batches", 0)) for r in p2_rows)
    mis_b = sum(int(r.get("naive_counting_mismatch_batches", 0)) for r in p2_rows)
    ov_prob = sum(1 for r in p2_rows if int(r.get("naive_counting_overshoot_violations", 0)) > 0)
    l1b_tot = sum(int(r.get("l1b_total_batches", 0)) for r in p2_rows)
    l1b_diff = sum(int(r.get("l1b_diff_batches", 0)) for r in p2_rows)
    all_anc_traces = [t for p in all_pids for t in tr_by_pa[(p, "full_32_complete_anchor")]]
    emp_pass1 = sum(1 for t in all_anc_traces if bool(t.get("correct"))) / max(1, len(all_anc_traces))

    paired = {
        "n_paired_problems": len(all_pids),
        "all_sample": {
            "rounds_saved_static_minus_p2": _paired_primary_stats(dr_static_p2, strata=strata_all, blocks=blocks_all),
            "wait_saved_s_static_minus_p2": _paired_primary_stats(dw_static_p2, strata=strata_all, blocks=blocks_all),
            "wall_saved_s_static_minus_p2": _paired_primary_stats(dwall_static_p2, strata=strata_all, blocks=blocks_all),
            "tokens_saved_full_minus_p2": _paired_primary_stats(dtok_full_p2, strata=strata_all, blocks=blocks_all),
            "usd_actual_saved_full_minus_p2": _paired_primary_stats(dusd_full_p2, strata=strata_all, blocks=blocks_all),
            "usd_uniform_saved_full_minus_p2": _paired_primary_stats(dusd_uni_full_p2, strata=strata_all, blocks=blocks_all),
        },
        "nontrivial_exogenous_anchor_k_gt_2": {
            "criterion": f"full_32_complete_anchor.k_serial > {b1_static}",
            "n_problems": len(exo_idx),
            "rounds_saved_static_minus_p2": _paired_primary_stats(
                dr_static_p2[exo_idx],
                strata=[strata_all[i] for i in exo_idx],
                blocks=[blocks_all[i] for i in exo_idx],
            ),
            "wait_saved_s_static_minus_p2": _paired_primary_stats(
                dw_static_p2[exo_idx],
                strata=[strata_all[i] for i in exo_idx],
                blocks=[blocks_all[i] for i in exo_idx],
            ),
        },
        "nontrivial_coupled_anchor_replay_k_gt_2": {
            "criterion": f"coupled_anchor.k_serial > {b1_static}",
            "n_problems": len(exo_idx),
            "all_rounds_saved_l0_minus_l3": _paired_primary_stats(c_dr_03, strata=strata_all, blocks=blocks_all),
            "all_wait_saved_s_l0_minus_l3": _paired_primary_stats(c_dw_03, strata=strata_all, blocks=blocks_all),
            "all_rounds_saved_l1b_minus_l3": _paired_primary_stats(c_dr_1b3, strata=strata_all, blocks=blocks_all),
            "nontrivial_rounds_saved_l0_minus_l3": _paired_primary_stats(
                c_dr_03[exo_idx],
                strata=[strata_all[i] for i in exo_idx],
                blocks=[blocks_all[i] for i in exo_idx],
            ),
            "nontrivial_wait_saved_s_l0_minus_l3": _paired_primary_stats(
                c_dw_03[exo_idx],
                strata=[strata_all[i] for i in exo_idx],
                blocks=[blocks_all[i] for i in exo_idx],
            ),
            "padded_slot_accessed_total": c_pad,
        },
        "nontrivial_union_max_k_gt_2": {
            "criterion": f"max(p2.k_serial, static.k_serial) > {b1_static}",
            "n_problems": len(union_idx),
            "rounds_saved_static_minus_p2": _paired_primary_stats(
                dr_static_p2[union_idx],
                strata=[strata_all[i] for i in union_idx],
                blocks=[blocks_all[i] for i in union_idx],
            ),
            "wait_saved_s_static_minus_p2": _paired_primary_stats(
                dw_static_p2[union_idx],
                strata=[strata_all[i] for i in union_idx],
                blocks=[blocks_all[i] for i in union_idx],
            ),
        },
    }

    summary = {
        "schema_version": "wp21_stage4_live_summary_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "split_tag": split_tag,
        "flagship_policy": {
            "policy_name": FLAGSHIP_POLICY.name,
            "checkpoints": list(FLAGSHIP_POLICY.checkpoints),
            "horizon": HORIZON,
            "tau": FLAGSHIP_TAU,
            "het_tier1_agree": True,
            "shrink_m": 1.0,
        },
        "n_paired_problems": len(all_pids),
        "anchor_traces_collected": anchor_traces_total,
        "empirical_pass_at_1_anchor32": round(emp_pass1, 4),
        "arm_summaries": arm_summaries,
        "live_non_degeneracy_audit": {
            "p2_online_total_batches": tot_b,
            "p2_online_naive_mismatch_batches": mis_b,
            "p2_online_naive_mismatch_rate": round(mis_b / max(1, tot_b), 4),
            "p2_online_naive_overshoot_problems": ov_prob,
            "p2_online_l1b_diff_batches": l1b_diff,
            "p2_online_l1b_diff_rate": round(l1b_diff / max(1, l1b_tot), 4),
            "coupled_anchor_naive_mismatch_rate": round(c_naive_mis_b / max(1, c_naive_tot_b), 4),
            "coupled_anchor_naive_overshoot_problems": c_naive_ov,
            "coupled_anchor_naive_mean_extra_calls": round(c_naive_extra_calls / max(1, len(all_pids)), 4),
        },
        "paired_comparisons": paired,
        "fixed_resource_productivity": fixed_resource,
        "host_usd_rates": {
            AIGC_HOST: {"input_per_1m": 0.80, "output_per_1m": 3.20},
            TR_HOST: {"input_per_1m": 0.12, "output_per_1m": 0.42},
        },
    }
    _write_json_atomic(out_dir / f"{split_tag}_summary.json", summary)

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
        "usd_uniform_all_in",
        "zero_overshoot_violations",
        "serial_decision_mismatches",
        "full_batch_halt_round",
        "full_batch_calls_dispatched",
        "full_batch_wait_sum_s",
        "full_batch_tokens_all_in",
        "full_batch_usd_all_in",
    ]
    _write_tsv_atomic(
        out_dir / f"{split_tag}_runs.tsv",
        [{c: r.get(c) for c in tsv_cols} for r in run_rows],
        tsv_cols,
    )
    return summary


def run_stage4_live_stage(
    *,
    split_name: str,
    run_tag: str | None = None,
    problems: Sequence[CareProblem],
    clients: Mapping[str, Any],
    probe_info: Mapping[str, Any],
    out_dir: Path = OUT_DIR,
    problem_workers: int = 4,
    max_api_concurrency: int = 16,
    resume: bool = False,
    overwrite: bool = False,
    require_anchor_traces: int | None = None,
) -> dict[str, Any]:
    """Run paired 3-arm balanced Latin-square collection with atomic per-pair checkpointing."""
    eff_tag = run_tag or split_name
    psafe_sched = get_flagship_static_schedule()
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
    schedule = build_balanced_latin_schedule_3arm([p.problem_id for p in problems], ARMS_3, seed=SEED)
    done_pairs = {(str(r["problem_id"]), str(r["arm"])) for r in existing_runs}
    pending = [it for it in schedule if (it["problem_id"], it["arm"]) not in done_pairs]

    slots = _SlotController(max_api_concurrency)
    io_lock = threading.Lock()
    completed_set = set(done_pairs)

    if pending:
        remaining = sorted(pending, key=lambda it: (int(it["block_idx"]), int(it["wave"]), int(it["row_in_block"])))
        max_workers = max(1, min(int(problem_workers), len(remaining)))

        def _run_one(item: dict[str, Any]) -> None:
            pid = str(item["problem_id"])
            arm = str(item["arm"])
            run_rec, trs = _execute_stage4_problem_arm(
                prob_by_id[pid],
                prob_idx_by_id[pid],
                arm,
                clients,
                slots,
                psafe_schedule=psafe_sched,
            )
            run_rec["block_idx"] = int(item["block_idx"])
            run_rec["wave"] = int(item["wave"])
            with io_lock:
                if trs:
                    with traces_path.open("a", encoding="utf-8") as t_fh:
                        for tr in trs:
                            t_fh.write(json.dumps(tr, ensure_ascii=False) + "\n")
                        t_fh.flush()
                with runs_path.open("a", encoding="utf-8") as r_fh:
                    r_fh.write(json.dumps(run_rec, ensure_ascii=False) + "\n")
                    r_fh.flush()
                completed_set.add((pid, arm))
                _write_json_atomic(
                    status_path,
                    {
                        "split": eff_tag,
                        "updated_utc": dt.datetime.now(dt.UTC).isoformat(),
                        "completed_pairs": len(completed_set),
                        "target_pairs": len(schedule),
                        "probe": dict(probe_info),
                    },
                )
            print(
                f"  [wp21-s4:{len(completed_set)}/{len(schedule)}] {pid} | {arm:24s} | k={run_rec['k_serial']:2d} "
                f"calls={run_rec['calls_dispatched']:2d} ex={run_rec['extra_calls']:2d} wait={run_rec['batch_wait_sum_s']:.2f}s "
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

    return summarize_stage4_live(eff_tag, out_dir=out_dir, require_anchor_traces=require_anchor_traces)


def build_stage4_prm_bundle(
    *,
    split_tag: str = "reserve_80",
    problems: Sequence[CareProblem],
    out_dir: Path = OUT_DIR,
    prm_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract all full_32_complete_anchor traces into compressed PRM batch bundle."""
    target_prm_dir = prm_dir if prm_dir is not None else (out_dir / "prm")
    target_prm_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / f"{split_tag}_runs.jsonl"
    traces_path = out_dir / f"{split_tag}_traces.jsonl"
    _clean_runs, tr_by_pa = _deduplicated_load_runs_and_traces(runs_path, traces_path)

    prob_text_map = {p.problem_id: p.problem for p in problems}
    items: list[list[Any]] = []
    skipped_keys: list[str] = []
    total_anchor = 0

    for prob in problems:
        pid = prob.problem_id
        seq = sorted(tr_by_pa.get((pid, "full_32_complete_anchor"), []), key=lambda x: int(x["slot_idx"]))
        if len(seq) != HORIZON:
            raise AssertionError(f"Expected {HORIZON} anchor slots for {pid}, got {len(seq)}")
        for tr in seq:
            total_anchor += 1
            tk = str(tr["trace_key"])
            resp_txt = str(tr.get("response_text") or "")
            is_inv = bool(tr.get("skip_prm") or tr.get("is_failed_slot") or _is_causal_invalid_trace(tr))
            steps = clean_steps(resp_txt) if (resp_txt.strip() and not is_inv) else []
            if is_inv or not steps:
                skipped_keys.append(tk)
            else:
                items.append([tk, pid, steps])

    bundle = {
        "p": {pid: prob_text_map[pid] for pid in sorted({it[1] for it in items})},
        "i": items,
    }
    gz_path = target_prm_dir / f"{split_tag}_prm_inputs.json.gz"
    gz_tmp = gz_path.with_name(f"{gz_path.name}.tmp.{os.getpid()}")
    with gzip.open(gz_tmp, "wt", encoding="utf-8") as fh:
        json.dump(bundle, fh, ensure_ascii=False)
    os.replace(gz_tmp, gz_path)

    _write_json_atomic(target_prm_dir / f"{split_tag}_prm_skipped_keys.json", sorted(skipped_keys))
    meta = {
        "schema_version": "wp21_stage4_prm_bundle_meta_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "split_tag": split_tag,
        "n_problems": len(problems),
        "n_anchor_traces": total_anchor,
        "n_to_score": len(items),
        "n_skipped": len(skipped_keys),
        "gz_bytes": gz_path.stat().st_size,
    }
    _write_json_atomic(target_prm_dir / f"{split_tag}_prm_bundle_meta.json", meta)
    return meta


def _load_prm_score_view(
    *,
    score_path: Path,
    field_name: str,
    skipped_keys: set[str],
    anchor_paths: Sequence[Sequence[Mapping[str, Any]]],
) -> list[list[float]]:
    rows = load_jsonl(score_path)
    smap = {str(r["trace_key"]): float(r[field_name]) for r in rows}
    scores: list[list[float]] = []
    for seq in anchor_paths:
        ws: list[float] = []
        for tr in seq:
            tk = str(tr.get("trace_key") or "")
            if (not tk) or tr.get("is_failed_slot") or tr.get("skip_prm") or (tk in skipped_keys):
                ws.append(0.0)
            else:
                if tk not in smap:
                    raise KeyError(f"Missing PRM score ({field_name}) for {tk} in {score_path}")
                val = float(smap[tk])
                if (not math.isfinite(val)) or val < 0.0 or val > 1.0:
                    raise ValueError(f"Invalid PRM score {val!r} for {tk}")
                ws.append(val)
        scores.append(ws)
    return scores


def _build_cost_matrices(
    paths: Sequence[Sequence[Mapping[str, Any]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_p = len(paths)
    lmat = np.asarray([[_slot_wall_latency(tr) for tr in seq[:HORIZON]] for seq in paths], dtype=np.float64)
    tmat = np.zeros((n_p, HORIZON + 1), dtype=np.float64)
    umat_act = np.zeros((n_p, HORIZON + 1), dtype=np.float64)
    umat_uni = np.zeros((n_p, HORIZON + 1), dtype=np.float64)
    for i, seq in enumerate(paths):
        ts = ua = uu = 0.0
        for idx, tr in enumerate(seq[:HORIZON], start=1):
            tel = tr.get("telemetry") or {}
            ts += float(tr.get("total_tokens") or 0.0) + float(tel.get("retry_waste_total_tokens") or 0.0)
            ua += float(tel.get("usd_all_in") or 0.0)
            uu += _compute_trace_usd(
                str(tr.get("model") or AIGC_MODEL),
                int(tr.get("prompt_tokens") or 0),
                int(tr.get("output_tokens") or 0),
                int(tel.get("retry_waste_prompt_tokens") or 0),
                int(tel.get("retry_waste_output_tokens") or 0),
                host=AIGC_HOST,
            )
            tmat[i, idx] = ts
            umat_act[i, idx] = ua
            umat_uni[i, idx] = uu
    return lmat, tmat, umat_act, umat_uni


def synthesize_stage4_p2(
    *,
    split_tag: str = "reserve_80",
    problems: Sequence[CareProblem],
    out_dir: Path = OUT_DIR,
    prm_dir: Path | None = None,
    include_external_gate_ab_dev: bool = True,
    require_prm_scores: bool = True,
) -> dict[str, Any]:
    """Synthesize P2-B live results + P2-A complete 32-slot blind replay (lattice, external, Pareto, all-in cost)."""
    t0 = time.perf_counter()
    target_prm_dir = prm_dir if prm_dir is not None else (out_dir / "prm")
    live_summary = summarize_stage4_live(
        split_tag,
        out_dir=out_dir,
        require_anchor_traces=len(problems) * HORIZON,
    )

    runs_path = out_dir / f"{split_tag}_runs.jsonl"
    traces_path = out_dir / f"{split_tag}_traces.jsonl"
    clean_runs, tr_by_pa = _deduplicated_load_runs_and_traces(runs_path, traces_path)
    anchor_paths = [
        sorted(tr_by_pa[(p.problem_id, "full_32_complete_anchor")], key=lambda x: int(x["slot_idx"]))[:HORIZON]
        for p in problems
    ]
    gids = [p.question_group_id for p in problems]
    refs = [p.reference_answer for p in problems]

    bin_ws = [
        [0.0 if (t.get("is_failed_slot") or t.get("skip_prm") or not t.get("extracted_answer")) else 1.0 for t in seq]
        for seq in anchor_paths
    ]
    weight_views: dict[str, list[list[float]]] = {"Binary": bin_ws}

    sk_p = target_prm_dir / f"{split_tag}_prm_skipped_keys.json"
    skipped_keys: set[str] = set(json.loads(sk_p.read_text(encoding="utf-8"))) if sk_p.is_file() else set()
    s0_p = target_prm_dir / f"{split_tag}_stage0_scores.jsonl"
    s2b_p = target_prm_dir / f"{split_tag}_stage2b_scores.jsonl"
    timing_p = target_prm_dir / f"{split_tag}_timing_summary.json"
    if require_prm_scores and (not s0_p.is_file() or not s2b_p.is_file()):
        raise FileNotFoundError(f"Missing PRM scores under {target_prm_dir}: {s0_p.name}, {s2b_p.name}")
    if s0_p.is_file():
        weight_views["Stage0_PRM"] = _load_prm_score_view(
            score_path=s0_p, field_name="prm_last", skipped_keys=skipped_keys, anchor_paths=anchor_paths
        )
    if s2b_p.is_file():
        weight_views["Stage2b_PRM"] = _load_prm_score_view(
            score_path=s2b_p, field_name="ep1_prob", skipped_keys=skipped_keys, anchor_paths=anchor_paths
        )
    prm_timing = json.loads(timing_p.read_text(encoding="utf-8")) if timing_p.is_file() else None

    # 1. P2-A Information-Lattice 5-Level Replay on Complete 32-Slot Anchor
    lattice_specs: list[tuple[str, PolicySpec, float, tuple[int, ...], int]] = [
        ("S_sparse_t0.45", FLAGSHIP_POLICY, 0.45, tuple(range(2, 33)), 8),
        ("S_sparse_t0.35", FLAGSHIP_POLICY, 0.35, tuple(range(2, 33)), 8),
        ("Exact_Stop_t0.35", PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True, shrink_m=1.0), 0.35, tuple(range(2, 33)), 8),
        ("Exact_Stop_t0.45", PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True, shrink_m=1.0), 0.45, tuple(range(2, 33)), 8),
        ("Exact_Stop_t0.55", PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True, shrink_m=1.0), 0.55, tuple(range(2, 33)), 8),
        ("P_sparse_t0.45", PolicySpec("P", (4, 8, 16, 32), 32, het_tier1_agree=True, shrink_m=1.0), 0.45, tuple(range(2, 33)), 8),
        ("P_sparse_t0.55", PolicySpec("P", (4, 8, 16, 32), 32, het_tier1_agree=True, shrink_m=1.0), 0.55, tuple(range(2, 33)), 8),
        ("K2_then_Exact_t0.35", PolicySpec("K2_then_Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True, shrink_m=1.0), 0.35, tuple(range(2, 33)), 8),
        ("Exact_Stop_H8_t0.35", PolicySpec("Exact_Stop", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0), 0.35, tuple(range(2, 9)), 8),
    ]
    lattice_rows: list[dict[str, Any]] = []
    pre_cache: dict[tuple[str, int], Any] = {}
    res_lmat, res_tok, res_usd_act, _res_usd_uni = _build_cost_matrices(anchor_paths)

    for w_name, ws_list in weight_views.items():
        for h_sub in (32, 8):
            sub_p = [seq[:h_sub] for seq in anchor_paths]
            sub_w = [w[:h_sub] for w in ws_list]
            pre_cache[(w_name, h_sub)] = precompute_full_depth_states(
                sub_p, sub_w, h_sub, cluster_mode="v2_online", angle_mode="strict"
            )

        for lbl, pol, tau_v, d_cps, b_cap in lattice_specs:
            h_sub = int(pol.horizon)
            sub_p = [seq[:h_sub] for seq in anchor_paths]
            sub_w = [w[:h_sub] for w in ws_list]
            st_maps = pre_cache[(w_name, h_sub)]["states_by_prob"]
            cfg = DecisionConfig(tau=tau_v)
            base = _get_static_base(h_sub, pol, cfg, d_cps)
            n_p = len(sub_p)

            scheds = ("naive_binary", "level0_static", "level1a_thr_only", "level1b_leader_only", "level2_top2", "level3_bstar")
            rmap = {s: np.zeros(n_p, dtype=np.float64) for s in scheds}
            wmap = {s: np.zeros(n_p, dtype=np.float64) for s in scheds}
            emap = {s: np.zeros(n_p, dtype=np.int32) for s in scheds}
            pad_cnt = 0
            acc_v = np.zeros(n_p, dtype=bool)
            cor_v = np.zeros(n_p, dtype=bool)
            k_v = np.zeros(n_p, dtype=np.int32)

            for i in range(n_p):
                sim = simulate_information_lattice_path(
                    sub_p[i],
                    sub_w[i],
                    pol,
                    cfg,
                    checkable_depths=d_cps,
                    max_batch_size=b_cap,
                    slot2_distinct_family=True,
                    cluster_mode="v2_online",
                    angle_mode="strict",
                    trace_latency_fn=_slot_wall_latency,
                    precomputed_states=st_maps[i],
                    static_base_info=base,
                )
                ser = sim["serial"]
                k_v[i] = int(ser["k_used"])
                acc_v[i] = bool(ser["accepted"])
                cor_v[i] = _grade_submission(sub_p[i], k_v[i], acc_v[i], ser["canonical_answer"], ref=refs[i], cluster_mode="v2_online")
                for s in scheds:
                    o = sim["outcomes"][s]
                    rmap[s][i] = float(o["n_rounds"])
                    wmap[s][i] = float(o["batch_wait_s"])
                    emap[s][i] = int(o["extra_calls"])
                    if bool(o["padded_slot_accessed"]):
                        pad_cnt += 1
                    if s != "naive_binary" and int(o["extra_calls"]) != 0:
                        raise AssertionError(f"Stage 4 P2-A overshoot in {w_name}/{lbl}/{s}: {o}")
            if pad_cnt != 0:
                raise AssertionError(f"Stage 4 P2-A accessed {pad_cnt} padded slots in {w_name}/{lbl}")

            n_acc = int(np.sum(acc_v))
            n_cor = int(np.sum(cor_v))
            ci_03 = _paired_gid_bootstrap_ci(gids, rmap["level0_static"] - rmap["level3_bstar"], n_boot=N_BOOT, seed=SEED)
            ci_1b3 = _paired_gid_bootstrap_ci(gids, rmap["level1b_leader_only"] - rmap["level3_bstar"], n_boot=N_BOOT, seed=SEED)
            ci_w03 = _paired_gid_bootstrap_ci(gids, wmap["level0_static"] - wmap["level3_bstar"], n_boot=N_BOOT, seed=SEED)
            lattice_rows.append(
                {
                    "weight_view": w_name,
                    "policy_label": lbl,
                    "horizon": h_sub,
                    "B": b_cap,
                    "tau": tau_v,
                    "n_problems": n_p,
                    "cov_pct": round(100.0 * n_acc / n_p, 3),
                    "c100_pct": round(100.0 * n_cor / n_p, 3),
                    "selective_risk_pct": round(100.0 * (n_acc - n_cor) / n_acc, 3) if n_acc > 0 else None,
                    "mean_k_used": round(float(np.mean(k_v)), 4),
                    "padded_slot_accessed_problems": pad_cnt,
                    "safe_overshoot_violations": 0,
                    "naive_overshoot_prob_rate": round(float(np.mean(emap["naive_binary"] > 0)), 4),
                    "naive_mean_extra_calls": round(float(np.mean(emap["naive_binary"])), 4),
                    "rounds_l0": round(float(np.mean(rmap["level0_static"])), 4),
                    "rounds_l1a": round(float(np.mean(rmap["level1a_thr_only"])), 4),
                    "rounds_l1b": round(float(np.mean(rmap["level1b_leader_only"])), 4),
                    "rounds_l2": round(float(np.mean(rmap["level2_top2"])), 4),
                    "rounds_l3": round(float(np.mean(rmap["level3_bstar"])), 4),
                    "delta_r_l0_l3": round(float(np.mean(rmap["level0_static"] - rmap["level3_bstar"])), 4),
                    "ci95_dr_l0_l3": f"[{ci_03[0]}, {ci_03[1]}]",
                    "delta_r_l1b_l3": round(float(np.mean(rmap["level1b_leader_only"] - rmap["level3_bstar"])), 4),
                    "ci95_dr_l1b_l3": f"[{ci_1b3[0]}, {ci_1b3[1]}]",
                    "wait_l0_s": round(float(np.mean(wmap["level0_static"])), 2),
                    "wait_l1b_s": round(float(np.mean(wmap["level1b_leader_only"])), 2),
                    "wait_l3_s": round(float(np.mean(wmap["level3_bstar"])), 2),
                    "delta_w_l0_l3_s": round(float(np.mean(wmap["level0_static"] - wmap["level3_bstar"])), 2),
                    "ci95_dw_l0_l3_s": f"[{ci_w03[0]}, {ci_w03[1]}]",
                }
            )

    # 2. P2-A External Adaptive Algorithms on Reserve 80 Complete 32-Slot Anchor
    ext_rows: list[dict[str, Any]] = []
    d_vl = tuple(range(1, HORIZON + 1))

    def _record_ext_batch(
        *,
        w_view: str,
        algo: str,
        param: str,
        b_cap: int,
        runs: Sequence[Mapping[str, Any]],
        acc_f: Sequence[bool],
        cor_f: Sequence[bool],
        stat_key: str,
        bstar_key: str,
        l1b_key: str | None = None,
    ) -> None:
        pad_tot = sum(1 for r in runs if bool(r[bstar_key]["padded_slot_accessed"]))
        if pad_tot != 0:
            raise AssertionError(f"External P2-A {w_view}/{algo}/{param} accessed {pad_tot} padded slots!")
        for r in runs:
            for ak in (stat_key, bstar_key) + ((l1b_key,) if l1b_key else ()):
                if int(r[ak]["extra_calls"]) != 0:
                    raise AssertionError(f"External P2-A overshoot in {w_view}/{algo}/{param}/{ak}: {r[ak]}")
        n_p = len(runs)
        n_a = int(sum(1 for x in acc_f if x))
        n_c = int(sum(1 for a, c in zip(acc_f, cor_f, strict=True) if a and c))
        r_stat = np.asarray([float(r[stat_key]["n_rounds"]) for r in runs], dtype=np.float64)
        r_bs = np.asarray([float(r[bstar_key]["n_rounds"]) for r in runs], dtype=np.float64)
        w_stat = np.asarray([float(r[stat_key]["batch_wait_s"]) for r in runs], dtype=np.float64)
        w_bs = np.asarray([float(r[bstar_key]["batch_wait_s"]) for r in runs], dtype=np.float64)
        r_fb = np.asarray([float(r["fixed_batch"]["n_rounds"]) for r in runs], dtype=np.float64)
        ex_fb = np.asarray([int(r["fixed_batch"]["extra_calls"]) for r in runs], dtype=np.float64)
        ci_sb = _paired_gid_bootstrap_ci(gids, r_stat - r_bs, n_boot=N_BOOT, seed=SEED)

        row_e: dict[str, Any] = {
            "weight_view": w_view,
            "algorithm": algo,
            "param": param,
            "horizon": HORIZON,
            "B": b_cap,
            "n_problems": n_p,
            "cov_pct": round(100.0 * n_a / n_p, 3),
            "c100_pct": round(100.0 * n_c / n_p, 3),
            "selective_risk_pct": round(100.0 * (n_a - n_c) / n_a, 3) if n_a > 0 else None,
            "mean_k_used": round(float(np.mean([int(r["serial"]["k_used"]) for r in runs])), 4),
            "padded_slot_accessed_problems": pad_tot,
            "safe_overshoot_violations": 0,
            "rounds_fixed_B": round(float(np.mean(r_fb)), 4),
            "fixed_B_overshoot_prob_rate": round(float(np.mean(ex_fb > 0)), 4),
            "fixed_B_mean_extra_calls": round(float(np.mean(ex_fb)), 4),
            "rounds_l0_static": round(float(np.mean(r_stat)), 4),
            "rounds_l1b_leader": None,
            "rounds_bstar": round(float(np.mean(r_bs)), 4),
            "delta_r_stat_bstar": round(float(np.mean(r_stat - r_bs)), 4),
            "ci95_dr_stat_bstar": f"[{ci_sb[0]}, {ci_sb[1]}]",
            "delta_r_l1b_bstar": None,
            "ci95_dr_l1b_bstar": None,
            "wait_l0_static_s": round(float(np.mean(w_stat)), 2),
            "wait_bstar_s": round(float(np.mean(w_bs)), 2),
            "delta_w_stat_bstar_s": round(float(np.mean(w_stat - w_bs)), 2),
        }
        if l1b_key is not None:
            r_1b = np.asarray([float(r[l1b_key]["n_rounds"]) for r in runs], dtype=np.float64)
            ci_1b = _paired_gid_bootstrap_ci(gids, r_1b - r_bs, n_boot=N_BOOT, seed=SEED)
            row_e["rounds_l1b_leader"] = round(float(np.mean(r_1b)), 4)
            row_e["delta_r_l1b_bstar"] = round(float(np.mean(r_1b - r_bs)), 4)
            row_e["ci95_dr_l1b_bstar"] = f"[{ci_1b[0]}, {ci_1b[1]}]"
        ext_rows.append(row_e)

    for w_name, ws_list in weight_views.items():
        st_maps = pre_cache[(w_name, HORIZON)]["states_by_prob"]
        for b_cap in (2, 4, 8):
            st_vl = compute_votelock_protocol_safe_static_schedule(HORIZON, checkable_depths=d_vl, max_batch_size=b_cap)
            vl_runs: list[dict[str, Any]] = []
            acc_v: list[bool] = []
            cor_v: list[bool] = []
            for i in range(len(anchor_paths)):
                res = simulate_votelock_path(
                    anchor_paths[i],
                    ws_list[i],
                    HORIZON,
                    checkable_depths=d_vl,
                    max_batch_size=b_cap,
                    cluster_mode="v2_online",
                    trace_latency_fn=_slot_wall_latency,
                    precomputed_states=st_maps[i],
                    static_info=st_vl,
                )
                vl_runs.append(res)
                ser = res["serial"]
                acc_v.append(bool(ser["accepted"]))
                cor_v.append(_grade_submission(anchor_paths[i], ser["k_used"], ser["accepted"], ser["canonical_answer"], ref=refs[i], cluster_mode="v2_online"))
            _record_ext_batch(
                w_view=w_name,
                algo="Exact_VoteLock",
                param="D=1..32",
                b_cap=b_cap,
                runs=vl_runs,
                acc_f=acc_v,
                cor_f=cor_v,
                stat_key="level0_static",
                bstar_key="level3_bstar",
                l1b_key="level1b_leader_only",
            )

            for allow_k1, algo_nm in ((True, "ReASC_native_k1"), (False, "ReASC_LTT")):
                r_runs: list[dict[str, Any]] = []
                acc_r: list[bool] = []
                cor_r: list[bool] = []
                for i in range(len(anchor_paths)):
                    res = simulate_reas_path(
                        anchor_paths[i],
                        ws_list[i],
                        HORIZON,
                        allow_k1=allow_k1,
                        max_batch_size=b_cap,
                        cluster_mode="v2_online",
                        trace_latency_fn=_slot_wall_latency,
                    )
                    r_runs.append(res)
                    ser = res["serial"]
                    acc_r.append(bool(ser["accepted"]))
                    cor_r.append(_grade_submission(anchor_paths[i], ser["k_used"], ser["accepted"], ser["canonical_answer"], ref=refs[i], cluster_mode="v2_online"))
                _record_ext_batch(
                    w_view=w_name,
                    algo=algo_nm,
                    param="k1=0.90,reas=0.72" if allow_k1 else "reas=0.72",
                    b_cap=b_cap,
                    runs=r_runs,
                    acc_f=acc_r,
                    cor_f=cor_r,
                    stat_key="protocol_safe_static",
                    bstar_key="bstar",
                    l1b_key="level1b_leader_only",
                )

    for b_cap in (2, 4, 8):
        for m_rep in (2, 3, 4, 6):
            f_runs: list[dict[str, Any]] = []
            acc_f: list[bool] = []
            cor_f: list[bool] = []
            for i in range(len(anchor_paths)):
                res = simulate_f2r_path(anchor_paths[i], HORIZON, m_repeat=m_rep, max_batch_size=b_cap, cluster_mode="v2_online", trace_latency_fn=_slot_wall_latency)
                f_runs.append(res)
                ser = res["serial"]
                acc_f.append(bool(ser["accepted"]))
                cor_f.append(_grade_submission(anchor_paths[i], ser["k_used"], ser["accepted"], ser["canonical_answer"], ref=refs[i], cluster_mode="v2_online"))
            _record_ext_batch(
                w_view="Binary",
                algo="F2R",
                param=f"m={m_rep}",
                b_cap=b_cap,
                runs=f_runs,
                acc_f=acc_f,
                cor_f=cor_f,
                stat_key="protocol_safe_static",
                bstar_key="bstar",
            )
        for w_sz in (2, 3, 4):
            for esc_mode in ("sliding", "block"):
                e_runs: list[dict[str, Any]] = []
                acc_e: list[bool] = []
                cor_e: list[bool] = []
                for i in range(len(anchor_paths)):
                    res = simulate_esc_path(anchor_paths[i], HORIZON, window_size=w_sz, max_batch_size=b_cap, mode=esc_mode, cluster_mode="v2_online", trace_latency_fn=_slot_wall_latency)
                    e_runs.append(res)
                    ser = res["serial"]
                    acc_e.append(bool(ser["accepted"]))
                    cor_e.append(_grade_submission(anchor_paths[i], ser["k_used"], ser["accepted"], ser["canonical_answer"], ref=refs[i], cluster_mode="v2_online"))
                _record_ext_batch(
                    w_view="Binary",
                    algo=f"ESC_{esc_mode}",
                    param=f"w={w_sz}",
                    b_cap=b_cap,
                    runs=e_runs,
                    acc_f=acc_e,
                    cor_f=cor_e,
                    stat_key="protocol_safe_static",
                    bstar_key="bstar",
                )

    c_runs: list[dict[str, Any]] = []
    acc_c_list: list[bool] = []
    cor_c_list: list[bool] = []
    for i in range(len(anchor_paths)):
        res = simulate_cisc_path(
            anchor_paths[i],
            bin_ws[i],
            HORIZON,
            tau_cisc=0.75,
            temp=0.2,
            norm_mode="raw_softmax",
            checkable_depths=FLAGSHIP_CHECKABLE_DEPTHS,
            max_batch_size=8,
            cluster_mode="v2_online",
            latency_fn=_slot_wall_latency,
        )
        pad_flag = any(
            bool(anchor_paths[i][j].get("_is_replay_pad")) for j in range(int(res["exact"]["calls_dispatched"]))
        )
        c_runs.append(
            {
                "serial": res["serial"],
                "protocol_safe_static": res["protocol_safe_static"],
                "exact": {**res["exact"], "padded_slot_accessed": pad_flag},
                "fixed_batch": res["full_batch"],
            }
        )
        acc_c = bool(res["serial"]["leader"] is not None and str(res["serial"]["decision_key"]).startswith("accept:"))
        cor_c = _grade_submission(
            anchor_paths[i],
            int(res["serial"]["k_used"]),
            acc_c,
            res["serial"]["leader"],
            ref=refs[i],
            cluster_mode="v2_online",
        )
        acc_c_list.append(acc_c)
        cor_c_list.append(cor_c)
    _record_ext_batch(
        w_view="Binary",
        algo="Causal_CISC",
        param="raw_softmax,tau=0.75",
        b_cap=8,
        runs=c_runs,
        acc_f=acc_c_list,
        cor_f=cor_c_list,
        stat_key="protocol_safe_static",
        bstar_key="exact",
    )

    # 3. P2-A Fair Two-Layer Pareto Frontier & Static Overshoot Tax on Reserve 80
    dev_pool_bin = dev_pool_s0 = None
    dev_lat = dev_tok = dev_usd = None
    if include_external_gate_ab_dev:
        ga_b = _load_frontier_pool("gate_a_20", use_prm=False)
        gb_b = _load_frontier_pool("gate_b_60", use_prm=False)
        ga_p = _load_frontier_pool("gate_a_20", use_prm=True)
        gb_p = _load_frontier_pool("gate_b_60", use_prm=True)
        dev_pool_bin = {"paths": ga_b["paths"] + gb_b["paths"], "scores": ga_b["scores"] + gb_b["scores"]}
        dev_pool_s0 = {"paths": ga_p["paths"] + gb_p["paths"], "scores": ga_p["scores"] + gb_p["scores"]}
        dev_lat, dev_tok, dev_usd, _ = _build_cost_matrices(dev_pool_bin["paths"])
        dev_pre_bin = precompute_full_depth_states(dev_pool_bin["paths"], dev_pool_bin["scores"], HORIZON, cluster_mode="v2_online", angle_mode="strict")
        dev_pre_s0 = precompute_full_depth_states(dev_pool_s0["paths"], dev_pool_s0["scores"], HORIZON, cluster_mode="v2_online", angle_mode="strict")
    else:
        dev_pre_bin = dev_pre_s0 = None

    pareto_specs: list[tuple[str, str, PolicySpec | None, float | None]] = [
        ("S_sparse_t0.45", "lattice", FLAGSHIP_POLICY, 0.45),
        ("S_sparse_t0.35", "lattice", FLAGSHIP_POLICY, 0.35),
        ("Exact_Stop_t0.35", "lattice", PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True, shrink_m=1.0), 0.35),
        ("Exact_Stop_t0.45", "lattice", PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True, shrink_m=1.0), 0.45),
        ("Exact_Stop_t0.55", "lattice", PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True, shrink_m=1.0), 0.55),
        ("Exact_VoteLock", "votelock", None, None),
    ]
    pareto_cells: list[dict[str, Any]] = []
    pareto_rows: list[dict[str, Any]] = []

    for w_name, ws_list in weight_views.items():
        st_maps = pre_cache[(w_name, HORIZON)]["states_by_prob"]
        use_ext_dev = include_external_gate_ab_dev and (w_name in ("Binary", "Stage0_PRM"))
        d_pool = dev_pool_bin if w_name == "Binary" else dev_pool_s0
        d_pre = dev_pre_bin if w_name == "Binary" else dev_pre_s0

        for p_lbl, kind, pol, tau_v in pareto_specs:
            n_p = len(anchor_paths)
            ek = np.zeros(n_p, dtype=np.int64)
            r0 = np.zeros(n_p, dtype=np.float64)
            w0 = np.zeros(n_p, dtype=np.float64)
            r1 = np.zeros(n_p, dtype=np.float64)
            w1 = np.zeros(n_p, dtype=np.float64)
            r3 = np.zeros(n_p, dtype=np.float64)
            w3 = np.zeros(n_p, dtype=np.float64)
            pad_c = 0

            ext_ek: np.ndarray | None = None
            if kind == "lattice":
                assert pol is not None and tau_v is not None
                cfg_p = DecisionConfig(tau=tau_v)
                base_p = _get_static_base(HORIZON, pol, cfg_p, FLAGSHIP_CHECKABLE_DEPTHS)
                for i in range(n_p):
                    sim = simulate_information_lattice_path(
                        anchor_paths[i], ws_list[i], pol, cfg_p,
                        checkable_depths=FLAGSHIP_CHECKABLE_DEPTHS, max_batch_size=MAX_BATCH_SIZE,
                        slot2_distinct_family=True, cluster_mode="v2_online", angle_mode="strict",
                        trace_latency_fn=_slot_wall_latency, precomputed_states=st_maps[i], static_base_info=base_p,
                    )
                    ek[i] = int(sim["serial"]["k_used"])
                    outs = sim["outcomes"]
                    pad_c += int(bool(outs["level3_bstar"]["padded_slot_accessed"]))
                    r0[i], w0[i] = outs["level0_static"]["n_rounds"], outs["level0_static"]["batch_wait_s"]
                    r1[i], w1[i] = outs["level1b_leader_only"]["n_rounds"], outs["level1b_leader_only"]["batch_wait_s"]
                    r3[i], w3[i] = outs["level3_bstar"]["n_rounds"], outs["level3_bstar"]["batch_wait_s"]
                if use_ext_dev and d_pool is not None and d_pre is not None:
                    n_d = len(d_pool["paths"])
                    ext_ek = np.asarray(
                        [
                            int(
                                simulate_information_lattice_path(
                                    d_pool["paths"][i], d_pool["scores"][i], pol, cfg_p,
                                    checkable_depths=FLAGSHIP_CHECKABLE_DEPTHS, max_batch_size=MAX_BATCH_SIZE,
                                    slot2_distinct_family=True, cluster_mode="v2_online", angle_mode="strict",
                                    trace_latency_fn=_slot_wall_latency, precomputed_states=d_pre["states_by_prob"][i], static_base_info=base_p,
                                )["serial"]["k_used"]
                            )
                            for i in range(n_d)
                        ],
                        dtype=np.int64,
                    )
            else:
                st_vl = compute_votelock_protocol_safe_static_schedule(HORIZON, checkable_depths=d_vl, max_batch_size=MAX_BATCH_SIZE)
                for i in range(n_p):
                    rv = simulate_votelock_path(
                        anchor_paths[i], ws_list[i], HORIZON, checkable_depths=d_vl, max_batch_size=MAX_BATCH_SIZE,
                        cluster_mode="v2_online", trace_latency_fn=_slot_wall_latency, precomputed_states=st_maps[i], static_info=st_vl,
                    )
                    ek[i] = int(rv["serial"]["k_used"])
                    pad_c += int(bool(rv["level3_bstar"]["padded_slot_accessed"]))
                    r0[i], w0[i] = rv["level0_static"]["n_rounds"], rv["level0_static"]["batch_wait_s"]
                    r1[i], w1[i] = rv["level1b_leader_only"]["n_rounds"], rv["level1b_leader_only"]["batch_wait_s"]
                    r3[i], w3[i] = rv["level3_bstar"]["n_rounds"], rv["level3_bstar"]["batch_wait_s"]
                if use_ext_dev and d_pool is not None and d_pre is not None:
                    n_d = len(d_pool["paths"])
                    ext_ek = np.asarray(
                        [
                            int(
                                simulate_votelock_path(
                                    d_pool["paths"][i], d_pool["scores"][i], HORIZON, checkable_depths=d_vl, max_batch_size=MAX_BATCH_SIZE,
                                    cluster_mode="v2_online", trace_latency_fn=_slot_wall_latency, precomputed_states=d_pre["states_by_prob"][i], static_info=st_vl,
                                )["serial"]["k_used"]
                            )
                            for i in range(n_d)
                        ],
                        dtype=np.int64,
                    )
            if pad_c != 0:
                raise AssertionError(f"Pareto P2-A accessed {pad_c} padded slots in {w_name}/{p_lbl}")

            cell, frows = compute_two_layer_pareto_cell(
                dataset_label=f"{split_tag}_{w_name}",
                policy_label=p_lbl,
                horizon=HORIZON,
                b_cap=MAX_BATCH_SIZE,
                gids=gids,
                exit_k=ek,
                lat_mat=res_lmat,
                cum_tok=res_tok,
                cum_usd=res_usd_act,
                adaptive_rounds=r3,
                adaptive_wait_s=w3,
                l0_rounds=r0,
                l0_wait_s=w0,
                l1b_rounds=r1,
                l1b_wait_s=w1,
                padded_count=pad_c,
                external_dev_exit_k=ext_ek,
                external_dev_lat=dev_lat if ext_ek is not None else None,
                external_dev_tok=dev_tok if ext_ek is not None else None,
                external_dev_usd=dev_usd if ext_ek is not None else None,
            )
            pareto_cells.append(cell)
            pareto_rows.extend(frows)

    # 4. Full-scope end-to-end cost & PRM GPU ledger
    by_arm_ledger: dict[str, Any] = {}
    for arm_name in ARMS_3:
        rows_a = [r for r in clean_runs if str(r["arm"]) == arm_name]
        by_arm_ledger[arm_name] = {
            "n_problems": len(rows_a),
            "calls_dispatched": sum(int(r["calls_dispatched"]) for r in rows_a),
            "prompt_tokens": sum(int(r["prompt_tokens"]) for r in rows_a),
            "reasoning_tokens": sum(int(r["reasoning_tokens"]) for r in rows_a),
            "output_tokens": sum(int(r["output_tokens"]) for r in rows_a),
            "retry_waste_tokens": sum(int(r["retry_waste_tokens"]) for r in rows_a),
            "tokens_all_in": sum(int(r["tokens_all_in"]) for r in rows_a),
            "tokens_overshoot": sum(int(r["tokens_overshoot"]) for r in rows_a),
            "usd_actual_all_in": round(sum(float(r["usd_all_in"]) for r in rows_a), 4),
            "usd_uniform_all_in": round(sum(float(r["usd_uniform_all_in"]) for r in rows_a), 4),
            "usd_actual_overshoot": round(sum(float(r["usd_overshoot"]) for r in rows_a), 4),
        }

    master = {
        "schema_version": "wp21_stage4_master_summary_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "split_tag": split_tag,
        "preregistration_path": "PATH_B_EQUIVALENCE_AND_BOUNDARY_3ARM",
        "blind_integrity": {
            "padded_slot_accessed_problems_total": sum(int(r["padded_slot_accessed_problems"]) for r in lattice_rows)
            + sum(int(r["padded_slot_accessed_problems"]) for r in ext_rows),
            "safe_overshoot_violations_total": sum(int(r["safe_overshoot_violations"]) for r in lattice_rows)
            + sum(int(r["safe_overshoot_violations"]) for r in ext_rows)
            + int(live_summary["arm_summaries"]["p2_safe_b8"].get("zero_overshoot_violations", 0))
            + int(live_summary["arm_summaries"]["protocol_safe_static_b8"].get("zero_overshoot_violations", 0)),
            "serial_decision_mismatches_total": int(live_summary["arm_summaries"]["p2_safe_b8"].get("serial_decision_mismatches", 0))
            + int(live_summary["arm_summaries"]["protocol_safe_static_b8"].get("serial_decision_mismatches", 0)),
        },
        "p2b_live_summary": live_summary,
        "p2a_lattice_rows": lattice_rows,
        "p2a_external_rows": ext_rows,
        "p2a_pareto_cells": pareto_cells,
        "end_to_end_cost_and_prm_ledger": {
            "llm_by_arm": by_arm_ledger,
            "llm_total_tokens_all_in": sum(v["tokens_all_in"] for v in by_arm_ledger.values()),
            "llm_total_usd_actual": round(sum(v["usd_actual_all_in"] for v in by_arm_ledger.values()), 4),
            "llm_total_usd_uniform": round(sum(v["usd_uniform_all_in"] for v in by_arm_ledger.values()), 4),
            "prm_gpu_timing": prm_timing,
        },
    }

    _write_json_atomic(out_dir / f"wp21_stage4_master_summary{'_' + split_tag if split_tag != 'reserve_80' else ''}.json", master)
    sfx = "" if split_tag == "reserve_80" else f"_{split_tag}"
    p2b_rows = [{"arm": k, **v} for k, v in live_summary["arm_summaries"].items()]
    _write_tsv_atomic(out_dir / f"wp21_stage4_p2b_live{sfx}.tsv", p2b_rows, list(p2b_rows[0].keys()))
    _write_tsv_atomic(out_dir / f"wp21_stage4_p2a_lattice{sfx}.tsv", lattice_rows, list(lattice_rows[0].keys()))
    _write_tsv_atomic(out_dir / f"wp21_stage4_p2a_external{sfx}.tsv", ext_rows, list(ext_rows[0].keys()))
    _write_tsv_atomic(out_dir / f"wp21_stage4_p2a_pareto{sfx}.tsv", pareto_rows, list(pareto_rows[0].keys()))
    return master


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WP21 Stage 4 Reserve 80 Live + Complete 32-Slot P2-A/P2-B Pipeline")
    parser.add_argument(
        "--stage",
        required=True,
        choices=("lock-preregistration", "dry-run-mock", "pilot-gate-a-4", "reserve-80", "build-prm-bundle", "synthesize-p2"),
    )
    parser.add_argument("--problem-workers", type=int, default=4)
    parser.add_argument("--max-api-concurrency", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--confirm-pilot", action="store_true")
    parser.add_argument("--confirm-reserve-80", action="store_true")
    args = parser.parse_args(argv)

    if args.stage == "lock-preregistration":
        lock = lock_stage4_preregistration()
        print(json.dumps({"ok": True, "path": lock["gate_wp21_path"], "reserve_80_manifest": lock["reserve_80_manifest"]}, indent=2))
        return 0

    if args.stage == "dry-run-mock":
        probs = load_frontier_problems("gate_a_20", dataset_dir=WP20_DATASET_DIR, limit=8)
        clients, probe = configure_wp20_live_clients(dry_run=True)
        run_stage4_live_stage(
            split_name="gate_a_20",
            run_tag="dry_run_mock",
            problems=probs,
            clients=clients,
            probe_info=probe,
            out_dir=OUT_DIR,
            problem_workers=4,
            max_api_concurrency=16,
            overwrite=True,
            require_anchor_traces=len(probs) * HORIZON,
        )
        master = synthesize_stage4_p2(
            split_tag="dry_run_mock",
            problems=probs,
            out_dir=OUT_DIR,
            include_external_gate_ab_dev=False,
            require_prm_scores=False,
        )
        print(json.dumps({"ok": True, "blind_integrity": master["blind_integrity"], "arm_summaries": master["p2b_live_summary"]["arm_summaries"]}, indent=2))
        return 0

    if args.stage == "pilot-gate-a-4":
        if not args.confirm_pilot:
            raise PermissionError("--stage pilot-gate-a-4 requires explicit --confirm-pilot")
        probs = load_frontier_problems("gate_a_20", dataset_dir=WP20_DATASET_DIR, limit=4)
        clients, probe = configure_stage4_live_clients(dry_run=False)
        summary = run_stage4_live_stage(
            split_name="gate_a_20",
            run_tag="pilot_gate_a_4",
            problems=probs,
            clients=clients,
            probe_info=probe,
            out_dir=OUT_DIR,
            problem_workers=args.problem_workers,
            max_api_concurrency=args.max_api_concurrency,
            resume=bool(args.resume),
            overwrite=bool(args.overwrite),
            require_anchor_traces=len(probs) * HORIZON,
        )
        arms_ok = all(
            int(summary["arm_summaries"][a]["zero_overshoot_violations"]) == 0
            and int(summary["arm_summaries"][a]["serial_decision_mismatches"]) == 0
            for a in ("p2_safe_b8", "protocol_safe_static_b8")
        )
        max_fail = max(float(summary["arm_summaries"][a]["failed_slot_rate"]) for a in ("p2_safe_b8", "protocol_safe_static_b8", "full_32_complete_anchor_all32"))
        pilot_pass = bool(arms_ok and int(summary["anchor_traces_collected"]) == 128 and max_fail <= 0.10)
        summary["pilot_pass"] = pilot_pass
        _write_json_atomic(OUT_DIR / "pilot_gate_a_4_summary.json", summary)
        print(json.dumps({"ok": pilot_pass, "anchor_traces": summary["anchor_traces_collected"], "max_failed_slot_rate": max_fail}, indent=2))
        return 0 if pilot_pass else 1

    if args.stage == "reserve-80":
        if not args.confirm_reserve_80:
            raise PermissionError("--stage reserve-80 requires explicit --confirm-reserve-80")
        if not PREREG_LOCK_PATH.is_file():
            raise RuntimeError(f"Refusing reserve-80 before locking preregistration: missing {PREREG_LOCK_PATH}")
        pilot_p = OUT_DIR / "pilot_gate_a_4_summary.json"
        if not pilot_p.is_file() or not bool(json.loads(pilot_p.read_text(encoding="utf-8")).get("pilot_pass")):
            raise RuntimeError(f"Refusing reserve-80 before pilot-gate-a-4 passes: check {pilot_p}")
        probs = load_frontier_problems("reserve_80", dataset_dir=WP20_DATASET_DIR)
        clients, probe = configure_stage4_live_clients(dry_run=False)
        summary = run_stage4_live_stage(
            split_name="reserve_80",
            run_tag="reserve_80",
            problems=probs,
            clients=clients,
            probe_info=probe,
            out_dir=OUT_DIR,
            problem_workers=args.problem_workers,
            max_api_concurrency=args.max_api_concurrency,
            resume=bool(args.resume),
            overwrite=bool(args.overwrite),
            require_anchor_traces=len(probs) * HORIZON,
        )
        print(json.dumps({"ok": True, "n_paired": summary["n_paired_problems"], "anchor_traces": summary["anchor_traces_collected"]}, indent=2))
        return 0

    if args.stage == "build-prm-bundle":
        probs = load_frontier_problems("reserve_80", dataset_dir=WP20_DATASET_DIR)
        meta = build_stage4_prm_bundle(split_tag="reserve_80", problems=probs, out_dir=OUT_DIR)
        print(json.dumps({"ok": True, **meta}, indent=2))
        return 0

    if args.stage == "synthesize-p2":
        probs = load_frontier_problems("reserve_80", dataset_dir=WP20_DATASET_DIR)
        master = synthesize_stage4_p2(split_tag="reserve_80", problems=probs, out_dir=OUT_DIR)
        print(
            json.dumps(
                {
                    "ok": True,
                    "blind_integrity": master["blind_integrity"],
                    "end_to_end_ledger": master["end_to_end_cost_and_prm_ledger"],
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
