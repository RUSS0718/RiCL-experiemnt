"""WP21 Stage 4.7 (P1): Empirical Rigor, Competition Intervention & Fixed-Concurrency Queue Tradeoffs.

Strictly offline (0 API / 0 GPU) and strictly read-only on historical logs.
Never touches ``results/track2-frozen200/``, ``pilot300_reserve_1996.jsonl``,
or ``results/pact_wp20/frontier_live/dataset/*``.

Writes compact structured artifacts under ``results/pact_wp21/stage4_7_p1_rigor/``:
  - ``wp21_p1_rigor_summary.json``
  - ``p1_1_zero_padding_reaggregate.tsv``
  - ``p1_2a_controlled_synthetic_intervention.tsv``
  - ``p1_2b_matched_empirical_intervention.tsv``
  - ``p1_3_fixed_concurrency_tradeoff.tsv``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import csv
import datetime as dt
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp17_stage2_eval import STAGE2_DATA_DIR, STAGE2_TRACES_DIR
from scripts.run_wp19_e8_historical_check import _load_stage2_queue_strict
from scripts.run_wp19_p5_cost_latency import _audit_pilot300_2400_traces
from scripts.wp17_common import load_jsonl
from sharppar.parallel.policy_engine import PolicySpec
from sharppar.parallel.wp21_p1_rigor_analysis import (
    reaggregate_zero_padding_regimes,
    run_controlled_synthetic_competition_sweep,
    run_fixed_concurrency_tradeoff_suite,
    run_matched_empirical_competition_intervention,
)

WP21_ROOT = REPO_ROOT / "results" / "pact_wp21"
OUT_DIR = WP21_ROOT / "stage4_7_p1_rigor"
STAGE4_DIR = WP21_ROOT / "stage4_reserve80"


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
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


def _load_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _strip_trace_text(tr: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only structured telemetry/answer fields without holding raw response prose."""
    return {
        "problem_id": tr.get("problem_id"),
        "question_group_id": tr.get("question_group_id"),
        "arm": tr.get("arm"),
        "slot_idx": tr.get("slot_idx"),
        "side": tr.get("side"),
        "model": tr.get("model"),
        "trace_key": tr.get("trace_key"),
        "correct": tr.get("correct"),
        "extracted_answer": tr.get("extracted_answer"),
        "finish_reason": tr.get("finish_reason"),
        "is_failed_slot": tr.get("is_failed_slot"),
        "is_length_truncated": tr.get("is_length_truncated"),
        "skip_prm": tr.get("skip_prm"),
        "latency_s": tr.get("latency_s"),
        "total_tokens": tr.get("total_tokens"),
        "telemetry": tr.get("telemetry"),
    }


def load_reserve80_anchor_bundle() -> dict[str, Any]:
    """Load Reserve-80 complete 32-slot anchor traces & Stage2b PRM scores without touching dataset text."""
    raw_traces = load_jsonl(STAGE4_DIR / "reserve_80_traces.jsonl")
    by_pid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for tr in raw_traces:
        if tr.get("arm") == "full_32_complete_anchor":
            by_pid[str(tr["problem_id"])].append(_strip_trace_text(tr))

    pids = sorted(by_pid.keys())
    paths = [sorted(by_pid[pid], key=lambda x: int(x["slot_idx"]))[:32] for pid in pids]
    if len(paths) != 80 or any(len(seq) != 32 for seq in paths):
        raise AssertionError(f"Expected 80x32 Reserve_80 anchor traces, got {len(paths)}")

    gids = [str(seq[0]["question_group_id"]) for seq in paths]
    bin_ws = [
        [
            0.0 if (t.get("is_failed_slot") or t.get("skip_prm") or not t.get("extracted_answer")) else 1.0
            for t in seq
        ]
        for seq in paths
    ]

    s2b_rows = load_jsonl(STAGE4_DIR / "prm" / "reserve_80_stage2b_scores.jsonl")
    s2b_map = {str(r["trace_key"]): float(r["ep1_prob"]) for r in s2b_rows}
    sk_set = set(
        json.loads((STAGE4_DIR / "prm" / "reserve_80_prm_skipped_keys.json").read_text(encoding="utf-8"))
    )
    s2b_ws = [
        [
            0.0
            if (
                not t.get("trace_key")
                or t.get("is_failed_slot")
                or t.get("skip_prm")
                or str(t["trace_key"]) in sk_set
            )
            else float(s2b_map[str(t["trace_key"])])
            for t in seq
        ]
        for seq in paths
    ]

    return {
        "pids": pids,
        "gids": gids,
        "paths": paths,
        "binary_scores": bin_ws,
        "stage2b_scores": s2b_ws,
    }


def load_k32_combined_60_bundle() -> dict[str, Any]:
    """Load complete K32_Combined_60 (60x32) traces and Binary/PRM scores directly."""
    s2_man = json.loads((STAGE2_DATA_DIR / "stage2_datasets_manifest.json").read_text(encoding="utf-8"))
    all_ids = set(s2_man["k32_extension_ids"]["high_roi_hard_math"]) | set(
        s2_man["k32_extension_ids"]["low_roi_easy_math"]
    )
    q_k32 = _load_stage2_queue_strict(
        "Math_Omni_Disjoint",
        "qwen_prm_scores.jsonl",
        k_max=32,
        het_interleave=True,
        prob_subset=all_ids,
        extra_trace_path=STAGE2_TRACES_DIR / "K32_Extension" / "traces_k32.jsonl",
        extra_score_path=STAGE2_TRACES_DIR / "K32_Extension" / "qwen_prm_scores.jsonl",
    )
    if len(q_k32["paths"]) != 60 or any(len(s) < 32 for s in q_k32["paths"]):
        raise AssertionError(f"Expected 60x32 K32_Combined_60 traces, got {len(q_k32['paths'])}")
    bin_ws = [
        [
            0.0 if (t.get("is_length_truncated") or t.get("skip_prm") or not t.get("extracted_answer")) else 1.0
            for t in seq[:32]
        ]
        for seq in q_k32["paths"]
    ]
    return {
        "pids": list(q_k32["pids"]),
        "gids": list(q_k32["gids"]),
        "paths": [seq[:32] for seq in q_k32["paths"]],
        "binary_scores": bin_ws,
        "prm_scores": [ws[:32] for ws in q_k32["scores"]],
    }


def _reserve80_service_s(tr: Mapping[str, Any]) -> float:
    tel = tr.get("telemetry") or {}
    if tel.get("service_s") is not None:
        return float(tel["service_s"])
    return float(tr.get("latency_s") or 0.0)


def _reserve80_tokens(tr: Mapping[str, Any]) -> float:
    tel = tr.get("telemetry") or {}
    return float(tr.get("total_tokens") or 0.0) + float(tel.get("retry_waste_total_tokens") or 0.0)


def _reserve80_usd(tr: Mapping[str, Any]) -> float:
    tel = tr.get("telemetry") or {}
    return float(tel.get("usd_all_in") or 0.0)


def main() -> int:
    """Execute P1-1, P1-2, and P1-3 analyses and write compact JSON/TSV artifacts."""
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # P1-1: Zero-Padding Filtered Re-Aggregation
    # ------------------------------------------------------------------
    s3_summary = json.loads((WP21_ROOT / "stage3_pareto" / "stage3_summary.json").read_text(encoding="utf-8"))
    p1_1_res = reaggregate_zero_padding_regimes(
        stage1_main_rows=_load_tsv(WP21_ROOT / "stage1_lattice" / "stage1_main_grid.tsv"),
        stage1_fixed40_rows=_load_tsv(WP21_ROOT / "stage1_lattice" / "stage1_fixed40_summary.tsv"),
        stage2_external_rows=_load_tsv(WP21_ROOT / "stage2_external" / "stage2_external_replay.tsv"),
        stage3_frontier_rows=_load_tsv(WP21_ROOT / "stage3_pareto" / "stage3_pareto_frontiers.tsv"),
        stage3_summary_cells=s3_summary["pareto_cells"],
        stage4_lattice_rows=_load_tsv(STAGE4_DIR / "wp21_stage4_p2a_lattice.tsv"),
        stage4_external_rows=_load_tsv(STAGE4_DIR / "wp21_stage4_p2a_external.tsv"),
    )
    p1_1_rows = p1_1_res["reaggregate_rows"]
    _write_tsv_atomic(OUT_DIR / "p1_1_zero_padding_reaggregate.tsv", p1_1_rows, list(p1_1_rows[0].keys()))
    print(f"[P1-1] Zero-padding audit & re-aggregation complete in {time.perf_counter() - t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # P1-2 Part A: Controlled Synthetic Competition Intervention
    # ------------------------------------------------------------------
    p1_2a_res = run_controlled_synthetic_competition_sweep()
    p1_2a_rows = p1_2a_res["rows"]
    _write_tsv_atomic(
        OUT_DIR / "p1_2a_controlled_synthetic_intervention.tsv",
        p1_2a_rows,
        list(p1_2a_rows[0].keys()),
    )
    print(
        f"[P1-2A] Synthetic causal intervention ({len(p1_2a_rows)} rows, "
        f"{p1_2a_res['summary']['n_strict_boost_slices']} strict-boost slices) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # P1-2 Part B: Matched-Stratum Empirical Intervention (Reserve_80 + K32_60)
    # ------------------------------------------------------------------
    res80 = load_reserve80_anchor_bundle()
    k32 = load_k32_combined_60_bundle()

    emp_datasets = [
        {
            "dataset_label": "Reserve80_plus_K32_60",
            "weight_view": "Binary",
            "paths": res80["paths"] + k32["paths"],
            "scores": res80["binary_scores"] + k32["binary_scores"],
            "gids": res80["gids"] + k32["gids"],
            "lat_fn": _reserve80_service_s,
        },
        {
            "dataset_label": "Reserve80_plus_K32_60",
            "weight_view": "Stage2b_and_QwenPRM",
            "paths": res80["paths"] + k32["paths"],
            "scores": res80["stage2b_scores"] + k32["prm_scores"],
            "gids": res80["gids"] + k32["gids"],
            "lat_fn": _reserve80_service_s,
        },
        {
            "dataset_label": "Reserve_80",
            "weight_view": "Stage2b_PRM",
            "paths": res80["paths"],
            "scores": res80["stage2b_scores"],
            "gids": res80["gids"],
            "lat_fn": _reserve80_service_s,
        },
        {
            "dataset_label": "Reserve_80",
            "weight_view": "Binary",
            "paths": res80["paths"],
            "scores": res80["binary_scores"],
            "gids": res80["gids"],
            "lat_fn": _reserve80_service_s,
        },
        {
            "dataset_label": "K32_Combined_60",
            "weight_view": "Binary",
            "paths": k32["paths"],
            "scores": k32["binary_scores"],
            "gids": k32["gids"],
            "lat_fn": _reserve80_service_s,
        },
    ]
    p1_2b_res = run_matched_empirical_competition_intervention(emp_datasets)
    p1_2b_rows = p1_2b_res["rows"]
    all_cols_2b: list[str] = []
    for r in p1_2b_rows:
        for k in r:
            if k not in all_cols_2b:
                all_cols_2b.append(k)
    _write_tsv_atomic(OUT_DIR / "p1_2b_matched_empirical_intervention.tsv", p1_2b_rows, all_cols_2b)
    print(f"[P1-2B] Matched empirical intervention ({len(p1_2b_rows)} rows) in {time.perf_counter() - t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # P1-3: Fixed Global Concurrency Latency vs Throughput Tradeoff
    # ------------------------------------------------------------------
    _, p3_pool = _audit_pilot300_2400_traces()
    p3_lower_map = p3_pool["lower_map"]

    p3_scenarios = [
        {
            "scenario_label": "Reserve_80_Binary_S_t0.45",
            "paths": res80["paths"],
            "scores": res80["binary_scores"],
            "refs": None,
            "policy": PolicySpec("S", (2, 4, 6, 12, 18, 24, 32), 32, het_tier1_agree=True, shrink_m=1.0),
            "tau": 0.45,
            "max_batch_size": 8,
            "lat_fn": _reserve80_service_s,
            "tok_fn": _reserve80_tokens,
            "usd_fn": _reserve80_usd,
        },
        {
            "scenario_label": "Pilot300_Stage2bPRM_S_t0.45",
            "paths": p3_pool["paths"],
            "scores": p3_pool["scores"],
            "refs": p3_pool["refs"],
            "policy": PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0),
            "tau": 0.45,
            "max_batch_size": 8,
            "lat_fn": lambda tr: float(tr.get("latency_s") or 0.0),
            "tok_fn": lambda tr: float(tr.get("total_tokens") or 0.0),
            "usd_fn": lambda tr, lm=p3_lower_map: float(lm[str(tr["trace_key"])]),
        },
        {
            "scenario_label": "Pilot300_Stage2bPRM_ExactStop_t0.35",
            "paths": p3_pool["paths"],
            "scores": p3_pool["scores"],
            "refs": p3_pool["refs"],
            "policy": PolicySpec("Exact_Stop", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0),
            "tau": 0.35,
            "max_batch_size": 8,
            "lat_fn": lambda tr: float(tr.get("latency_s") or 0.0),
            "tok_fn": lambda tr: float(tr.get("total_tokens") or 0.0),
            "usd_fn": lambda tr, lm=p3_lower_map: float(lm[str(tr["trace_key"])]),
        },
    ]
    p1_3_res = run_fixed_concurrency_tradeoff_suite(p3_scenarios)
    p1_3_rows = p1_3_res["rows"]
    _write_tsv_atomic(OUT_DIR / "p1_3_fixed_concurrency_tradeoff.tsv", p1_3_rows, list(p1_3_rows[0].keys()))
    print(f"[P1-3] Fixed concurrency queue sweep ({len(p1_3_rows)} rows) in {time.perf_counter() - t0:.1f}s", flush=True)

    summary_payload = {
        "schema_version": "wp21_p1_rigor_summary_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "p1_1_zero_padding": {
            "audit": p1_1_res["audit"],
            "all_headline_separations_invariant": p1_1_res["all_headline_separations_invariant"],
            "total_safe_overshoot_violations_complete_pools": p1_1_res["total_safe_overshoot_violations_complete_pools"],
            "n_reaggregate_rows": len(p1_1_rows),
        },
        "p1_2a_synthetic_intervention": {
            "summary": p1_2a_res["summary"],
            "top_boost_slices": sorted(
                p1_2a_res["slice_summaries"],
                key=lambda x: (-int(x["max_delta_b_vs_l1b"]), str(x["policy_label"]), int(x["k"])),
            )[:15],
        },
        "p1_2b_empirical_intervention": {
            "summary": p1_2b_res["summary"],
            "rows": p1_2b_rows,
        },
        "p1_3_fixed_concurrency_tradeoff": {
            "scenario_summaries": p1_3_res["scenario_summaries"],
            "n_tradeoff_rows": len(p1_3_rows),
        },
    }
    _write_json_atomic(OUT_DIR / "wp21_p1_rigor_summary.json", summary_payload)
    print(f"[P1-ALL] Finished cleanly in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
