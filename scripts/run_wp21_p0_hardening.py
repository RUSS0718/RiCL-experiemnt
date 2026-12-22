"""WP21 Stage 4.6: P0 Formal-Theory Hardening Runner (0 API / 0 GPU).

Executes P0-1..P0-4 verification suites on exhaustive prefix DAGs and historical/blind-anchor
complete trace pools without printing raw problem texts, writing compact structured artifacts
under ``results/pact_wp21/stage4_6_p0_hardening/``.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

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

from scripts.run_wp19_p1_advantage_laws import _load_all_pools
from scripts.run_wp19_p2_live_confirm import _slot_wall_latency
from scripts.run_wp20_frontier_live import load_frontier_problems
from scripts.run_wp20_offline_suite import WP19_P2_OUT_DIR, _load_main100_hard_data
from scripts.run_wp21_stage1_lattice import _grade_submission, _zero_lat
from scripts.run_wp21_stage4_reserve80 import (
    OUT_DIR as S4_OUT_DIR,
)
from scripts.run_wp21_stage4_reserve80 import (
    WP20_DATASET_DIR,
    _deduplicated_load_runs_and_traces,
    _load_prm_score_view,
)
from scripts.wp17_common import load_jsonl
from sharppar.parallel.sharp_parallel import precompute_full_depth_states
from sharppar.parallel.wp21_p0_theory_hardening import (
    PrefixDAG,
    build_p0_3_explicit_counterexamples,
    evaluate_p0_1_empirical_delta,
    evaluate_p0_3_empirical_l2_l2plus_l3,
    evaluate_p0_4_empirical_votelock_replay,
    run_p0_1_l1b_history_oracle_audit,
    run_p0_2_d_supset_c_verification,
    verify_l2_sufficiency_dichotomy_oracle,
    verify_votelock_all_modes_oracle,
)

OUT_DIR = REPO_ROOT / "results" / "pact_wp21" / "stage4_6_p0_hardening"


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_tsv_atomic(path: Path, rows: Sequence[Mapping[str, Any]], cols: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: ("" if row.get(c) is None else row.get(c)) for c in cols})
    os.replace(tmp, path)


def _load_p0_datasets() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load complete zero-padding pools and precompute PrefixStates once per pool."""
    pools_base = _load_all_pools()
    k32 = pools_base["K32_Combined_60"]
    k32_paths = [s[:32] for s in k32["paths"]]
    k32_bin = [
        [0.0 if (t.get("is_length_truncated") or t.get("skip_prm") or not t.get("extracted_answer")) else 1.0 for t in seq]
        for seq in k32_paths
    ]
    k32_prm = [w[:32] for w in k32["scores"]]

    def _k32_lat(tr: Mapping[str, Any]) -> float:
        return float(tr.get("latency_s") or 0.0)

    probs_r80 = load_frontier_problems("reserve_80", dataset_dir=WP20_DATASET_DIR)
    _, tr_by_pa = _deduplicated_load_runs_and_traces(
        S4_OUT_DIR / "reserve_80_runs.jsonl",
        S4_OUT_DIR / "reserve_80_traces.jsonl",
    )
    r80_paths = [
        sorted(tr_by_pa[(p.problem_id, "full_32_complete_anchor")], key=lambda x: int(x["slot_idx"]))[:32]
        for p in probs_r80
    ]
    r80_refs = [p.reference_answer for p in probs_r80]
    r80_bin = [
        [0.0 if (t.get("is_failed_slot") or t.get("skip_prm") or not t.get("extracted_answer")) else 1.0 for t in seq]
        for seq in r80_paths
    ]
    prm_dir = S4_OUT_DIR / "prm"
    sk_p = prm_dir / "reserve_80_prm_skipped_keys.json"
    skipped = set(json.loads(sk_p.read_text(encoding="utf-8"))) if sk_p.is_file() else set()
    r80_s0 = _load_prm_score_view(
        score_path=prm_dir / "reserve_80_stage0_scores.jsonl",
        field_name="prm_last",
        skipped_keys=skipped,
        anchor_paths=r80_paths,
    )
    r80_s2b = _load_prm_score_view(
        score_path=prm_dir / "reserve_80_stage2b_scores.jsonl",
        field_name="ep1_prob",
        skipped_keys=skipped,
        anchor_paths=r80_paths,
    )

    h32_datasets: list[dict[str, Any]] = []
    for name, paths, scores, refs, lat_fn in (
        ("Reserve_80_Binary", r80_paths, r80_bin, r80_refs, _slot_wall_latency),
        ("Reserve_80_Stage0_PRM", r80_paths, r80_s0, r80_refs, _slot_wall_latency),
        ("Reserve_80_Stage2b_PRM", r80_paths, r80_s2b, r80_refs, _slot_wall_latency),
        ("K32_Combined_60_Binary", k32_paths, k32_bin, None, _k32_lat),
        ("K32_Combined_60_PRM", k32_paths, k32_prm, None, _k32_lat),
    ):
        pre = precompute_full_depth_states(paths, scores, 32, cluster_mode="v2_online", angle_mode="strict")
        h32_datasets.append(
            {
                "name": name,
                "paths": paths,
                "scores": scores,
                "refs": refs,
                "horizon": 32,
                "cluster_mode": "v2_online",
                "lat_fn": lat_fn,
                "precomputed_states": pre["states_by_prob"],
            }
        )

    m100 = _load_main100_hard_data(include_prm=True)
    _ = load_jsonl(WP19_P2_OUT_DIR / "dataset" / "p2_main100_hard_problems.jsonl")
    m100_paths = [s[:16] for s in m100["f8_paths"]]
    m100_scores = [w[:16] for w in m100["f8_bin_scores"]]
    m100_pre = precompute_full_depth_states(m100_paths, m100_scores, 16, cluster_mode="v2_online", angle_mode="strict")

    extra_votelock_pools: list[dict[str, Any]] = [
        {
            "name": "main100_hard_H16",
            "paths": m100_paths,
            "scores": m100_scores,
            "refs": m100["refs"],
            "horizon": 16,
            "cluster_mode": "v2_online",
            "lat_fn": _slot_wall_latency,
            "precomputed_states": m100_pre["states_by_prob"],
        }
    ]
    for pool_key, out_name, lfn in (
        ("DevMath711_padapt", "DevMath711_padapt_H8", _zero_lat),
        ("GPQA_Verif", "GPQA_Verif_H8", lambda tr: float(tr.get("latency_s") or 0.0)),
        ("MMLU_Pro_Verif", "MMLU_Pro_Verif_H8", lambda tr: float(tr.get("latency_s") or 0.0)),
    ):
        pl = pools_base[pool_key]
        sub_p = [s[:8] for s in pl["paths"]]
        sub_s = [w[:8] for w in pl["scores"]]
        cm = str(pl["cluster_mode"])
        pre = precompute_full_depth_states(sub_p, sub_s, 8, cluster_mode=cm, angle_mode="strict")
        extra_votelock_pools.append(
            {
                "name": out_name,
                "paths": sub_p,
                "scores": sub_s,
                "refs": None,
                "horizon": 8,
                "cluster_mode": cm,
                "lat_fn": lfn,
                "precomputed_states": pre["states_by_prob"],
            }
        )

    return h32_datasets, h32_datasets + extra_votelock_pools


def _grade_wrapper(
    seq: Sequence[Mapping[str, Any]],
    k_used: int,
    accepted: bool,
    canon: str | None,
    ref: str | None,
    cluster_mode: str,
) -> bool:
    return _grade_submission(seq, k_used, accepted, canon, ref=ref, cluster_mode=cluster_mode)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dag_cache: dict[tuple[int, tuple[float, ...], bool], PrefixDAG] = {}

    print("[P0-Hardening] Loading complete trace pools & precomputing PrefixStates...", flush=True)
    h32_datasets, votelock_pools = _load_p0_datasets()
    print(f"[P0-Hardening] Pools ready in {time.perf_counter() - t0:.1f}s", flush=True)

    # P0-1: History-Reachable L1b Oracle & Empirical Delta
    p01_ora = run_p0_1_l1b_history_oracle_audit(dag_cache=dag_cache)
    p01_emp = evaluate_p0_1_empirical_delta(h32_datasets)
    print(
        f"[P0-1] cells={p01_ora['n_cells']}, kw1_pairs={p01_ora['total_kw1_pairs']}, "
        f"new_ov={p01_ora['new_l1b_safety_violations']}, tree_mism={p01_ora['tree_oracle_mismatches']}, "
        f"emp_diff={p01_emp['total_old_vs_new_diff_states']}/{p01_emp['total_states']} "
        f"({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # P0-2: Complete D >= C Analytical Discriminator
    p02_res = run_p0_2_d_supset_c_verification(h32_datasets, dag_cache=dag_cache)
    print(
        f"[P0-2] exh_states={p02_res['exhaustive_states_checked']}, emp_states={p02_res['empirical_states_checked']}, "
        f"mismatches={p02_res['total_mismatches']} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # P0-3: L2 Sufficiency Dichotomy, 4 Counterexamples, & Empirical L2/L2+/L3 Gaps
    p03_ora = verify_l2_sufficiency_dichotomy_oracle(dag_cache=dag_cache)
    p03_cex = build_p0_3_explicit_counterexamples()
    p03_emp = evaluate_p0_3_empirical_l2_l2plus_l3(h32_datasets)
    print(
        f"[P0-3] pos_gaps={p03_ora['positive_theorem_k_ge_2_gaps']}/{p03_ora['positive_theorem_cells_checked']}, "
        f"i2p_exact_gaps={p03_ora['i2plus_exact_tie_k_ge_2_gaps']}/{p03_ora['i2plus_exact_tie_cells_checked']}, "
        f"cex={p03_cex['n_counterexamples']} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # P0-4: Strict Tie-Semantic VoteLock Oracle & Full Empirical Replay
    p04_ora = verify_votelock_all_modes_oracle(dag_cache=dag_cache)
    p04_emp = evaluate_p0_4_empirical_votelock_replay(votelock_pools, grade_fn=_grade_wrapper)
    print(
        f"[P0-4] oracle_states={p04_ora['total_states_checked']}, wit_checks={p04_ora['total_witness_checks']}, "
        f"emp_cells={p04_emp['n_cells']}, ov={p04_emp['total_overshoots']}, mism={p04_emp['total_mismatches']} "
        f"({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # Write TSV artifacts
    _write_tsv_atomic(OUT_DIR / "p0_1_l1b_history_oracle.tsv", p01_ora["rows"], list(p01_ora["rows"][0].keys()))
    _write_tsv_atomic(OUT_DIR / "p0_2_d_supset_c_verification.tsv", p02_res["rows"], list(p02_res["rows"][0].keys()))
    _write_tsv_atomic(OUT_DIR / "p0_3_l2_sufficiency_boundaries.tsv", p03_ora["rows"], list(p03_ora["rows"][0].keys()))
    _write_tsv_atomic(OUT_DIR / "p0_4_votelock_strict_tie.tsv", p04_emp["rows"], list(p04_emp["rows"][0].keys()))

    summary = {
        "schema_version": "wp21_p0_hardening_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "p0_1_l1b_history_oracle": {k: v for k, v in p01_ora.items() if k != "rows"},
        "p0_1_empirical_delta": {
            "total_states": p01_emp["total_states"],
            "total_old_overshoots": p01_emp["total_old_overshoots"],
            "total_new_overshoots": p01_emp["total_new_overshoots"],
            "total_old_vs_new_diff_states": p01_emp["total_old_vs_new_diff_states"],
            "rows": p01_emp["rows"],
        },
        "p0_2_d_supset_c_verification": {k: v for k, v in p02_res.items() if k != "rows"},
        "p0_3_l2_sufficiency_oracle": {k: v for k, v in p03_ora.items() if k != "rows"},
        "p0_3_counterexamples": p03_cex,
        "p0_3_empirical_l2_l2plus_l3": p03_emp,
        "p0_4_votelock_oracle": p04_ora,
        "p0_4_votelock_empirical_summary": {
            "n_cells": p04_emp["n_cells"],
            "total_overshoots": p04_emp["total_overshoots"],
            "total_mismatches": p04_emp["total_mismatches"],
            "total_padded_slots": p04_emp["total_padded_slots"],
        },
    }
    _write_json_atomic(OUT_DIR / "wp21_p0_hardening_summary.json", summary)
    print(f"[P0-Hardening] ALL DONE in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
