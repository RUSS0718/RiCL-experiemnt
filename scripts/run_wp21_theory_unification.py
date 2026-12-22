"""WP21 Stage 4.8: Formal Theory Unification & Literature Positioning Runner (0 API / 0 GPU).

Executes P0-A (Unified History-Reachable L1b & Analytical Discriminator), P0-B (Three-Layer
Sufficiency / Recursive Congruence / Coordinate Minimality Distinction), and P1-C (Li & Li
VoteLock & BayesStop_L3_Proxy [ICML-2026-inspired finite-horizon proxy] Differentiation) on
exhaustive prefix DAGs and zero-padding H=32 pools (Reserve_80 + K32_Combined_60), plus
exports the three-tier external baseline taxonomy under
``results/pact_wp21/stage4_8_theory_unification/``.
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

from scripts.run_wp17_stage2_eval import STAGE2_DATA_DIR, STAGE2_TRACES_DIR
from scripts.run_wp19_e8_historical_check import _load_stage2_queue_strict
from scripts.run_wp19_p2_live_confirm import _slot_wall_latency
from scripts.run_wp21_stage1_lattice import _grade_submission
from scripts.run_wp21_stage4_reserve80 import (
    OUT_DIR as S4_OUT_DIR,
)
from scripts.run_wp21_stage4_reserve80 import (
    _deduplicated_load_runs_and_traces,
    _load_prm_score_view,
)
from sharppar.parallel.sharp_parallel import precompute_full_depth_states
from sharppar.parallel.wp21_external_taxonomy import export_external_taxonomy_tables
from sharppar.parallel.wp21_p0_theory_hardening import PrefixDAG
from sharppar.parallel.wp21_theory_unification import (
    build_p1c_positioning_matrix,
    build_top_l_recursive_ambush_counterexamples,
    run_p0a_unified_l1b_analytical_audit,
    run_p0b_readout_sufficiency_and_minimality_audit,
    run_p1c_bayes_l3_vs_bstar,
    run_p1c_votelock_cross_failure_and_inclusion,
    verify_arbitrary_l_labeled_ambush_separation,
    verify_recursive_right_congruence_and_cardinalities,
)

OUT_DIR = REPO_ROOT / "results" / "pact_wp21" / "stage4_8_theory_unification"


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


def _load_h32_complete_pools() -> list[dict[str, Any]]:
    """Load ONLY Reserve_80 (3 views) and K32_Combined_60 (2 views) without touching blind datasets."""
    # 1. Reserve_80 directly from stage4_reserve80 runs/traces + PRM score views
    _, tr_by_pa = _deduplicated_load_runs_and_traces(
        S4_OUT_DIR / "reserve_80_runs.jsonl",
        S4_OUT_DIR / "reserve_80_traces.jsonl",
    )
    anchor_pids = sorted(pid for pid, arm in tr_by_pa if arm == "full_32_complete_anchor")
    if len(anchor_pids) != 80:
        raise AssertionError(f"Expected 80 Reserve_80 full_32_complete_anchor problems, got {len(anchor_pids)}")
    r80_paths = [
        sorted(tr_by_pa[(pid, "full_32_complete_anchor")], key=lambda x: int(x["slot_idx"]))[:32]
        for pid in anchor_pids
    ]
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

    # 2. K32_Combined_60 directly from WP17 stage2_datasets / stage2_traces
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
    k32_paths = [s[:32] for s in q_k32["paths"]]
    if len(k32_paths) != 60:
        raise AssertionError(f"Expected 60 K32_Combined_60 problems, got {len(k32_paths)}")
    k32_bin = [
        [0.0 if (t.get("is_length_truncated") or t.get("skip_prm") or not t.get("extracted_answer")) else 1.0 for t in seq]
        for seq in k32_paths
    ]
    k32_prm = [w[:32] for w in q_k32["scores"]]

    def _k32_lat(tr: Mapping[str, Any]) -> float:
        return float(tr.get("latency_s") or 0.0)

    datasets: list[dict[str, Any]] = []
    for name, paths, scores, lat_fn in (
        ("Reserve_80_Binary", r80_paths, r80_bin, _slot_wall_latency),
        ("Reserve_80_Stage0_PRM", r80_paths, r80_s0, _slot_wall_latency),
        ("Reserve_80_Stage2b_PRM", r80_paths, r80_s2b, _slot_wall_latency),
        ("K32_Combined_60_Binary", k32_paths, k32_bin, _k32_lat),
        ("K32_Combined_60_PRM", k32_paths, k32_prm, _k32_lat),
    ):
        pre = precompute_full_depth_states(paths, scores, 32, cluster_mode="v2_online", angle_mode="strict")
        datasets.append(
            {
                "name": name,
                "paths": paths,
                "scores": scores,
                "refs": None,
                "horizon": 32,
                "cluster_mode": "v2_online",
                "lat_fn": lat_fn,
                "precomputed_states": pre["states_by_prob"],
            }
        )
    return datasets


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

    print("[Stage4.8] Loading Reserve_80 (3 views) & K32_Combined_60 (2 views)...", flush=True)
    datasets = _load_h32_complete_pools()
    print(f"[Stage4.8] Pools ready in {time.perf_counter() - t0:.1f}s", flush=True)

    # P0-A: Unified history-reachable L1b & analytical discriminator (PACT + VoteLock)
    p0a = run_p0a_unified_l1b_analytical_audit(datasets, dag_cache=dag_cache)
    print(
        f"[P0-A] exh={p0a['exhaustive_states_checked']} emp={p0a['empirical_states_checked']} "
        f"mism={p0a['total_unified_mismatches']} emp_diffs={p0a['empirical_old_vs_new_diff_states']} "
        f"s_sparse_035_diffs={p0a['s_sparse_035_default_diff_count']} "
        f"spur_elim={p0a['s_sparse_035_default_spurious_sep_eliminated']} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # P0-B: Three-layer distinction (Readout sufficiency, Recursive congruence, Minimality)
    p0b_readout = run_p0b_readout_sufficiency_and_minimality_audit(dag_cache=dag_cache)
    p0b_ambush = build_top_l_recursive_ambush_counterexamples(ls=(1, 2, 3, 4))
    p0b_arb_ambush = verify_arbitrary_l_labeled_ambush_separation(
        ls=(1, 2, 3, 4, 5, 8, 13, 25, 50), max_batch_size=8
    )
    p0b_congruence = verify_recursive_right_congruence_and_cardinalities(dag_cache=dag_cache)
    print(
        f"[P0-B] cells={p0b_readout['n_cells']} i2p1_coll={p0b_readout['i2plus_1_all_k_collisions']} "
        f"vl_1d_strict={p0b_readout['votelock_strict_no_tie_1d_gap_collisions']} "
        f"ambush_L={p0b_ambush['n_ls_verified']} arb_ambush_L={p0b_arb_ambush['n_ls_verified']} "
        f"q_rec_rc={p0b_congruence['q_recursive_exact_rc_collisions']} "
        f"top3_rc={p0b_congruence['top3_with_ids_rc_collisions']} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # P1-C: VoteLock cross-application failure & inclusion + BayesStop_L3 vs b* & L=3 truncation risk
    p1c_vl = run_p1c_votelock_cross_failure_and_inclusion(datasets, grade_fn=_grade_wrapper)
    p1c_bayes = run_p1c_bayes_l3_vs_bstar(datasets, grade_fn=_grade_wrapper, dag_cache=dag_cache)
    p1c_matrix = build_p1c_positioning_matrix(
        p0a_summary=p0a,
        p0b_readout=p0b_readout,
        p0b_ambush=p0b_ambush,
        p0b_arbitrary_l_ambush=p0b_arb_ambush,
        p0b_congruence=p0b_congruence,
        p1c_votelock=p1c_vl,
        p1c_bayes=p1c_bayes,
    )
    print(
        f"[P1-C] vl_cross_max_ov={p1c_vl['max_votelock_overshoot_prob_rate']:.4f} "
        f"vl_max_tok_waste={p1c_vl['max_votelock_extra_token_waste_pct']}% "
        f"bayes_ora_mism={p1c_bayes['h_le_6_oracle']['total_mismatches']}/{p1c_bayes['h_le_6_oracle']['total_states_checked']} "
        f"ge4_140={p1c_bayes['pooled_140_binary_summary']['ge_4_clusters_probs']}/140 "
        f"l3_dec_mism={p1c_bayes['l3_truncation_total_decision_mismatch_probs']} "
        f"({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # Write 5 TSV tables + 1 unified JSON summary
    _write_tsv_atomic(OUT_DIR / "p0a_unified_l1b_analytical.tsv", p0a["rows"], list(p0a["rows"][0].keys()))
    _write_tsv_atomic(
        OUT_DIR / "p0b_sufficiency_minimality_audit.tsv",
        p0b_readout["rows"],
        list(p0b_readout["rows"][0].keys()),
    )
    _write_tsv_atomic(
        OUT_DIR / "p1c_votelock_cross_failure.tsv",
        p1c_vl["cross_rows"],
        list(p1c_vl["cross_rows"][0].keys()),
    )
    _write_tsv_atomic(
        OUT_DIR / "p1c_bayes_l3_vs_bstar.tsv",
        p1c_bayes["orthogonality_rows"],
        list(p1c_bayes["orthogonality_rows"][0].keys()),
    )
    _write_tsv_atomic(
        OUT_DIR / "p1c_positioning_matrix.tsv",
        p1c_matrix,
        list(p1c_matrix[0].keys()),
    )

    tax_out = export_external_taxonomy_tables(OUT_DIR)
    print(
        f"[Taxonomy] Exported {tax_out['validation']['n_methods']} methods "
        f"({tax_out['validation']['counts_by_tier']}) -> {OUT_DIR}",
        flush=True,
    )

    summary = {
        "schema_version": "wp21_stage4_8_theory_unification_v2",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "p0a_unified_l1b_analytical": {k: v for k, v in p0a.items() if k != "rows"},
        "p0b_three_layer_distinction": {
            "layer1_and_layer3_readout_minimality": {k: v for k, v in p0b_readout.items() if k != "rows"},
            "layer2_negative_ambush_counterexamples": p0b_ambush,
            "layer2_arbitrary_l_labeled_ambush": p0b_arb_ambush,
            "layer2_positive_right_congruence_and_cardinalities": p0b_congruence,
        },
        "p1c_votelock_differentiation": {
            "n_cross_cells": p1c_vl["n_cross_cells"],
            "n_inclusion_cells": p1c_vl["n_inclusion_cells"],
            "mean_votelock_overshoot_prob_rate_across_all": p1c_vl["mean_votelock_overshoot_prob_rate_across_all"],
            "max_votelock_overshoot_prob_rate": p1c_vl["max_votelock_overshoot_prob_rate"],
            "max_votelock_extra_token_waste_pct": p1c_vl["max_votelock_extra_token_waste_pct"],
            "total_bstar_overshoots": p1c_vl["total_bstar_overshoots"],
            "inclusion_rows": p1c_vl["inclusion_rows"],
        },
        "p1c_bayes_l3_differentiation": p1c_bayes,
        "p1c_positioning_matrix": p1c_matrix,
        "external_method_taxonomy_validation": tax_out["validation"],
    }
    _write_json_atomic(OUT_DIR / "wp21_theory_unification_summary.json", summary)
    print(f"[Stage4.8] ALL DONE in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
