"""Offline unit tests verifying WP21 P0/P1 rigor audit fixes.

Covers:
  1. White-box strictly causal weights (``causal_geo_prob`` and ``causal_oof_sigmoid``)
     prefix invariance (bit-identical prefix weights under arbitrary future trace perturbations),
     strict cross-split and 2-fold problem-level OOF statistics, removal of lookahead ``conf_norm``,
     explicit isolation of ``offline_fixed_w16_minmax``, and H=16 / single-year CLI compatibility.
  2. External baseline provenance taxonomy (three-tier coverage, real symbol importability,
     ``BayesStop_L3_Proxy`` classification, positioning matrix provenance annotations, and export).
  3. Stage 4.7 (``wp21_p1_rigor_analysis.py``) static AST ban on legacy single-depth L1b calls
     and runtime verification of ``l1b_definition == "history_reachable_stage4_6_4_8"``.
"""

from __future__ import annotations

import ast
import copy
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_wp21_whitebox_deepconf_eval import (
    _aggregate_chunk_wall_s,
    _build_deepconf_online_stream,
    compute_causal_oof_conf_stats,
    get_weight_evaluation_regime,
    load_whitebox_problems,
    run_evaluation,
)
from sharppar.parallel.wp21_external_taxonomy import (
    EXTERNAL_METHOD_TAXONOMY,
    PROVENANCE_TIERS,
    export_external_taxonomy_tables,
    get_external_method_taxonomy,
    validate_external_method_taxonomy,
)
from sharppar.parallel.wp21_p1_rigor_analysis import (
    run_controlled_synthetic_competition_sweep,
    run_matched_empirical_competition_intervention,
)
from sharppar.parallel.wp21_theory_unification import (
    BayesStopConfig,
    build_p1c_positioning_matrix,
    verify_bayes_stop_h_le_6_oracle,
)


def _make_wb_trace(
    *,
    problem_id: str,
    source: str,
    problem_index: int,
    slot_idx: int,
    ans: str | None,
    gold: str = "42",
    conf_w2048: float = 18.0,
    conf_w512: float = 15.0,
    top1_lp: float = -0.08,
    output_tokens: int = 512,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    is_trunc = finish_reason == "length"
    curve = [conf_w2048 + 3.0, conf_w2048 + 2.0, conf_w2048 + 1.0, conf_w2048]
    return {
        "model": "mock-open-weight-8b",
        "problem_id": problem_id,
        "orig_id": problem_id,
        "source": source,
        "problem_index": problem_index,
        "slot_idx": slot_idx,
        "side": "A",
        "gold_answer": gold,
        "extracted_answer": None if is_trunc else ans,
        "correct": (not is_trunc) and (ans == gold),
        "finish_reason": finish_reason,
        "is_length_truncated": is_trunc,
        "is_failed_slot": False,
        "skip_prm": False,
        "prompt_tokens": 128,
        "output_tokens": output_tokens,
        "total_tokens": 128 + output_tokens,
        "prob_wall_s": 120.0,
        "trace_avg_conf": conf_w2048 + 1.5,
        "tail_conf_2048": conf_w2048,
        "lowest_group_conf_w2048": conf_w2048,
        "lowest_group_conf_w512": conf_w512,
        "lowest_group_conf_w128": conf_w512 - 1.0,
        "bottom10_group_conf_w2048": conf_w2048 + 0.5,
        "top1_logprob_mean": top1_lp,
        "curve_stride_tokens": 64,
        "conf_min_curve_w2048_s64": curve,
        "conf_min_curve_w512_s64": [x - 2.0 for x in curve],
    }


def _make_wb_problem_pool(
    *,
    sources: tuple[str, ...],
    n_per_source: int,
    horizon: int,
    all_invalid: bool = False,
) -> list[dict[str, Any]]:
    rng = random.Random(20261218)
    problems: list[dict[str, Any]] = []
    p_idx = 0
    for src_i, src in enumerate(sources):
        base_conf = 16.0 + 4.0 * src_i
        for j in range(n_per_source):
            pid = f"{src}__{j:02d}"
            traces: list[dict[str, Any]] = []
            for s in range(horizon):
                if all_invalid:
                    ans = None
                    fr = "length"
                else:
                    ans = "42" if (s % 3 != 0) else str(10 + (s % 4))
                    fr = "stop"
                c2048 = base_conf + rng.uniform(-3.0, 3.0)
                lp = -rng.uniform(0.02, 0.35)
                traces.append(
                    _make_wb_trace(
                        problem_id=pid,
                        source=src,
                        problem_index=p_idx,
                        slot_idx=s,
                        ans=ans,
                        conf_w2048=c2048,
                        conf_w512=c2048 - 2.5,
                        top1_lp=lp,
                        output_tokens=320 + 16 * s,
                        finish_reason=fr,
                    )
                )
            problems.append(
                {
                    "problem_id": pid,
                    "problem_index": p_idx,
                    "source": src,
                    "model": "mock-open-weight-8b",
                    "gold_answer": "42",
                    "prob_wall_s": 120.0,
                    "horizon": horizon,
                    "traces": traces,
                }
            )
            p_idx += 1
    return problems


# ---------------------------------------------------------------------------
# Fix 1 Tests: White-Box Strictly Causal Prefix Invariance & OOF & CLI Compat
# ---------------------------------------------------------------------------


def test_whitebox_causal_weights_strict_prefix_invariance_and_leakage_rejection() -> None:
    problems = _make_wb_problem_pool(sources=("aime2024", "aime2025"), n_per_source=4, horizon=32)
    oof_orig = compute_causal_oof_conf_stats(problems, conf_key="lowest_group_conf_w2048")

    # Verify cross-split isolation: AIME24 uses ONLY AIME25 stats, AIME25 uses ONLY AIME24 stats.
    assert oof_orig["aime2024__00"]["oof_scheme"] == "cross_split_leave_one_source_out"
    assert oof_orig["aime2024__00"]["ref_group"] == "aime2025"
    assert oof_orig["aime2025__00"]["ref_group"] == "aime2024"
    assert oof_orig["aime2024__00"]["mu_ref"] != oof_orig["aime2025__00"]["mu_ref"]

    # Legacy lookahead weight mode 'conf_norm' is permanently removed.
    with pytest.raises(ValueError):
        get_weight_evaluation_regime("conf_norm")
    with pytest.raises(ValueError):
        _build_deepconf_online_stream(
            problems[0]["traces"],
            conf_key="lowest_group_conf_w2048",
            curve_key="conf_min_curve_w2048_s64",
            warmup_n=16,
            eta_keep=1.0,
            stream_tok_s=35.0,
            weight_mode="conf_norm",
        )

    # Offline fixed-weight control is rejected unless allow_offline_replay=True.
    assert get_weight_evaluation_regime("offline_fixed_w16_minmax") == "offline_fixed_weight_replay"
    with pytest.raises(ValueError):
        _build_deepconf_online_stream(
            problems[0]["traces"],
            conf_key="lowest_group_conf_w2048",
            curve_key="conf_min_curve_w2048_s64",
            warmup_n=16,
            eta_keep=1.0,
            stream_tok_s=35.0,
            weight_mode="offline_fixed_w16_minmax",
        )

    # Perturb every field of idx >= k for target problem 0 and assert bit-identical prefix weights 0..k-1.
    target_pid = problems[0]["problem_id"]
    for k in (1, 2, 4, 6, 12, 15, 16, 20):
        pert_problems = copy.deepcopy(problems)
        for j in range(k, 32):
            tr_j = pert_problems[0]["traces"][j]
            tr_j["lowest_group_conf_w2048"] = 999.0 if j % 2 == 0 else -500.0
            tr_j["lowest_group_conf_w512"] = -250.0
            tr_j["top1_logprob_mean"] = -12.5 if j % 2 == 0 else -0.0001
            tr_j["conf_min_curve_w2048_s64"] = [-100.0, -200.0, -300.0, -400.0]
            tr_j["extracted_answer"] = "99999"
            tr_j["output_tokens"] = 9999
            tr_j["finish_reason"] = "length"
            tr_j["is_length_truncated"] = True

        # Recompute OOF stats on perturbed pool: target problem's OOF stats must remain bit-identical!
        oof_pert = compute_causal_oof_conf_stats(pert_problems, conf_key="lowest_group_conf_w2048")
        assert oof_pert[target_pid]["mu_ref"] == oof_orig[target_pid]["mu_ref"]
        assert oof_pert[target_pid]["sigma_ref"] == oof_orig[target_pid]["sigma_ref"]

        for eta in (1.0, 0.50):
            for wmode in ("binary", "causal_geo_prob", "causal_oof_sigmoid"):
                assert get_weight_evaluation_regime(wmode) == "strictly_causal_online"
                _, w_orig, tok_orig, lat_orig, _, _ = _build_deepconf_online_stream(
                    problems[0]["traces"],
                    conf_key="lowest_group_conf_w2048",
                    curve_key="conf_min_curve_w2048_s64",
                    warmup_n=16,
                    eta_keep=eta,
                    stream_tok_s=35.0,
                    weight_mode=wmode,
                    oof_mu=oof_orig[target_pid]["mu_ref"],
                    oof_sigma=oof_orig[target_pid]["sigma_ref"],
                )
                _, w_pert, tok_pert, lat_pert, _, _ = _build_deepconf_online_stream(
                    pert_problems[0]["traces"],
                    conf_key="lowest_group_conf_w2048",
                    curve_key="conf_min_curve_w2048_s64",
                    warmup_n=16,
                    eta_keep=eta,
                    stream_tok_s=35.0,
                    weight_mode=wmode,
                    oof_mu=oof_pert[target_pid]["mu_ref"],
                    oof_sigma=oof_pert[target_pid]["sigma_ref"],
                )
                # Strict bit-identical prefix invariance across 0..k-1
                assert w_orig[:k] == w_pert[:k], f"Prefix weight leakage at k={k}, eta={eta}, mode={wmode}"
                assert tok_orig[:k] == tok_pert[:k]
                assert lat_orig[:k] == lat_pert[:k]
                if wmode == "causal_geo_prob":
                    for wi in w_orig:
                        assert wi == 0.0 or (1e-6 <= wi <= 1.0)
                if wmode == "causal_oof_sigmoid":
                    for wi in w_orig:
                        assert wi == 0.0 or (0.0 < wi < 1.0)

    # Confirm the isolated offline control genuinely depends on future warmup traces when k < 16.
    pert_small_k = copy.deepcopy(problems[0]["traces"])
    pert_small_k[10]["lowest_group_conf_w2048"] = 5000.0
    _, w_off_a, _, _, _, _ = _build_deepconf_online_stream(
        problems[0]["traces"],
        conf_key="lowest_group_conf_w2048",
        curve_key="conf_min_curve_w2048_s64",
        warmup_n=16,
        eta_keep=1.0,
        stream_tok_s=35.0,
        weight_mode="offline_fixed_w16_minmax",
        allow_offline_replay=True,
    )
    _, w_off_b, _, _, _, _ = _build_deepconf_online_stream(
        pert_small_k,
        conf_key="lowest_group_conf_w2048",
        curve_key="conf_min_curve_w2048_s64",
        warmup_n=16,
        eta_keep=1.0,
        stream_tok_s=35.0,
        weight_mode="offline_fixed_w16_minmax",
        allow_offline_replay=True,
    )
    assert w_off_a[:4] != w_off_b[:4]


def test_whitebox_single_year_2fold_oof_h16_autodetect_and_empty_risk(tmp_path: Path) -> None:
    # Single-year H=16 pool (Wave-1A shape): auto-detects H=16, uses unlabeled 2-fold problem OOF.
    pool_16 = _make_wb_problem_pool(sources=("aime2024",), n_per_source=4, horizon=16)
    oof_single = compute_causal_oof_conf_stats(pool_16)
    assert oof_single["aime2024__00"]["oof_scheme"] == "unlabeled_2fold_problem_oof"
    assert oof_single["aime2024__00"]["ref_group"] == "aime2024_fold1"
    assert oof_single["aime2024__01"]["ref_group"] == "aime2024_fold0"

    # Perturbing all traces of problem 0 must NOT alter problem 0's own 2-fold OOF reference stats.
    pool_16_pert = copy.deepcopy(pool_16)
    for tr in pool_16_pert[0]["traces"]:
        tr["lowest_group_conf_w2048"] = -9999.0
    oof_single_pert = compute_causal_oof_conf_stats(pool_16_pert)
    assert oof_single_pert["aime2024__00"]["mu_ref"] == oof_single["aime2024__00"]["mu_ref"]
    assert oof_single_pert["aime2024__00"]["sigma_ref"] == oof_single["aime2024__00"]["sigma_ref"]

    # End-to-end run_evaluation on H=16 single-year directory with auto-detected horizon
    run_dir = tmp_path / "wave1a_h16"
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for p in pool_16:
            for tr in p["traces"]:
                fh.write(json.dumps(tr, allow_nan=False) + "\n")

    loaded = load_whitebox_problems(run_dir / "traces.jsonl")
    assert len(loaded) == 4 and loaded[0]["horizon"] == 16
    summary = run_evaluation(run_dir)
    assert summary["horizon"] == 16
    assert summary["combined_split"] == "AIME24_4"
    assert summary["invariants"]["official_grid_total_extra_calls"] == 0
    assert summary["invariants"]["orthogonal_matrix_total_bstar_overshoots"] == 0
    assert summary["invariants"]["weighted_matrix_total_bstar_overshoots"] == 0
    assert summary["invariants"]["weighted_strictly_causal_online_cells"] > 0
    assert summary["invariants"]["weighted_offline_fixed_replay_cells"] > 0
    json.dumps(summary, allow_nan=False)

    # All-invalid pool -> n_accepted == 0 -> selective_risk_pct MUST be None (not NaN / 0.0)
    empty_dir = tmp_path / "empty_acc_h16"
    empty_dir.mkdir(parents=True, exist_ok=True)
    pool_empty = _make_wb_problem_pool(sources=("aime2024",), n_per_source=2, horizon=16, all_invalid=True)
    with (empty_dir / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for p in pool_empty:
            for tr in p["traces"]:
                fh.write(json.dumps(tr, allow_nan=False) + "\n")
    empty_sum = run_evaluation(empty_dir, horizon=16)
    for row in empty_sum["headline_combined_weighted_strictly_causal"]:
        assert row["cov_pct"] == 0.0
        assert row["selective_risk_pct"] is None
    json.dumps(empty_sum, allow_nan=False)


# ---------------------------------------------------------------------------
# Fix 2 Tests: External Method Provenance Taxonomy & Positioning Matrix Clarity
# ---------------------------------------------------------------------------


def test_external_method_taxonomy_complete_importable_and_proxy_classified(tmp_path: Path) -> None:
    val = validate_external_method_taxonomy(check_imports=True)
    assert val["imports_checked"] is True
    assert val["n_methods"] == len(EXTERNAL_METHOD_TAXONOMY) == 15
    assert val["n_symbols_verified"] >= 30
    for tier in PROVENANCE_TIERS:
        assert val["counts_by_tier"][tier] >= 2

    records = get_external_method_taxonomy()
    by_id = {r["canonical_id"]: r for r in records}

    # Verify required canonical IDs in all 3 tiers
    for fid in (
        "Exact_VoteLock",
        "ASC_Dirichlet",
        "ESC_block",
        "CISC_raw_softmax",
        "DeepConf_Offline",
        "DeepConf_Online",
    ):
        assert by_id[fid]["provenance_tier"] == "faithful_original"

    for aid in (
        "ESC_sliding_adapted",
        "ReASC_LTT_adapted",
        "ReASC_native_k1_adapted",
        "ReASC_ClusterMean_adapted",
        "F2R_prefix_adapted",
        "RASC_monotone_adapted",
        "CISC_conservative_bstar_adapted",
    ):
        assert by_id[aid]["provenance_tier"] == "protocol_adapted"

    assert by_id["BayesStop_L3_Proxy"]["provenance_tier"] == "custom_proxy_baseline"
    assert by_id["DSC_Offline_Difficulty_Proxy"]["provenance_tier"] == "custom_proxy_baseline"

    # Verify export writes valid JSON (allow_nan=False) and TSV
    out = export_external_taxonomy_tables(tmp_path)
    jpath = Path(out["json_path"])
    tpath = Path(out["tsv_path"])
    assert jpath.is_file() and tpath.is_file()
    loaded_json = json.loads(jpath.read_text(encoding="utf-8"))
    assert len(loaded_json["methods"]) == 15
    json.dumps(loaded_json, allow_nan=False)
    with tpath.open("r", encoding="utf-8") as fh:
        tsv_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(tsv_rows) == 15
    assert any(r["canonical_id"] == "BayesStop_L3_Proxy" and r["provenance_tier"] == "custom_proxy_baseline" for r in tsv_rows)


def test_theory_unification_proxy_naming_and_positioning_provenance() -> None:
    cfg = BayesStopConfig("BayesStop_L3_Proxy_test")
    assert "BayesStop_L3_Proxy" in cfg.display_label
    assert cfg.provenance_tier == "custom_proxy_baseline"

    ora = verify_bayes_stop_h_le_6_oracle()
    assert ora["total_mismatches"] == 0
    assert all(r["provenance_tier"] == "custom_proxy_baseline" for r in ora["rows"])
    assert all("BayesStop_L3_Proxy" in r["display_label"] for r in ora["rows"])

    mat = build_p1c_positioning_matrix(
        p0a_summary={"total_states_checked": 100, "total_unified_mismatches": 0},
        p0b_readout={
            "pact_threshold_1d_gap_plus_ru_collisions_by_policy": {"P": 1, "S": 2},
            "votelock_strict_no_tie_1d_gap_collisions": 0,
        },
        p0b_ambush={"n_ls_verified": 4},
        p0b_congruence={"top3_with_ids_rc_collisions": 10},
        p1c_votelock={
            "n_inclusion_cells": 15,
            "n_cross_cells": 50,
            "max_votelock_overshoot_prob_rate": 0.9,
            "max_votelock_extra_token_waste_pct": 120.0,
        },
        p1c_bayes={
            "orthogonality_rows": [{"fixed_B8_overshoot_prob_rate": 0.85}],
            "h_le_6_oracle": {"total_states_checked": 420},
            "pooled_140_binary_summary": {"ge_4_clusters_probs": 52},
            "l3_truncation_total_decision_mismatch_probs": 3,
        },
    )
    assert len(mat) == 8
    for row in mat:
        assert "ICML_2026_BayesStop_L3" not in row
        assert "BayesStop_L3_Proxy (ICML-2026-inspired finite-horizon proxy)" in row["BayesStop_L3_Proxy"]
        assert row["Li_Li_2026_VoteLock_provenance_tier"] == "faithful_original"
        assert row["BayesStop_L3_Proxy_provenance_tier"] == "custom_proxy_baseline"
        assert row["ASC_ICLR_2024_provenance_tier"] == "faithful_original"
        assert "protocol_adapted" in row["ESC_ReASC_CISC_provenance_tier"]
        assert row["Our_Framework_PACT_bstar_provenance_tier"] == "primary_framework"
    json.dumps(mat, allow_nan=False)


# ---------------------------------------------------------------------------
# Fix 3 Tests: Stage 4.7 Unified History-Reachable L1b (Static AST + Runtime)
# ---------------------------------------------------------------------------


def test_stage4_7_ast_has_zero_legacy_single_depth_l1b_and_runtime_outputs_tag() -> None:
    target_path = REPO_ROOT / "src" / "sharppar" / "parallel" / "wp21_p1_rigor_analysis.py"
    src_text = target_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    banned = {
        "compute_level1b_minimax_leader_only_batch",
        "compute_votelock_minimax_l1b_batch",
    }
    required = {
        "compute_level1b_history_reachable_batch",
        "compute_votelock_history_reachable_l1b_batch",
    }

    imported_names: set[str] = set()
    called_names: set[str] = set()
    referenced_names: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            for alias in node.names:
                imported_names.add(alias.name)
                referenced_names.add(alias.name)
        elif isinstance(node, ast.Name):
            referenced_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            referenced_names.add(node.attr)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called_names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called_names.add(node.func.attr)

    assert not (banned & referenced_names), f"Legacy single-depth L1b still referenced: {banned & referenced_names}"
    assert required <= imported_names, f"Missing required history-reachable imports: {required - imported_names}"
    assert required <= called_names, f"Missing required history-reachable calls: {required - called_names}"

    # Runtime verification on Part A (synthetic sweep) & Part B (matched empirical intervention)
    part_a = run_controlled_synthetic_competition_sweep(horizon=32, max_batch_size=8, depths=(8, 16))
    assert part_a["summary"]["l1b_definition"] == "history_reachable_stage4_6_4_8"
    assert part_a["summary"]["monotonicity_violations"] == 0
    assert part_a["summary"]["tightness_failures"] == 0
    assert part_a["summary"]["lattice_order_violations"] == 0
    assert part_a["summary"]["history_unreachable_realizable_violations"] == 0

    rng = random.Random(77)
    paths: list[list[dict[str, Any]]] = []
    scores: list[list[float]] = []
    gids: list[str] = []
    for i in range(12):
        rival = "7" if i % 2 == 0 else None
        seq = []
        for s in range(32):
            ans = "42" if s % 2 == 0 else (rival if rival else str(100 + s))
            if s >= 12:
                ans = rng.choice(["42", "7", "13"])
            seq.append(
                {
                    "extracted_answer": ans,
                    "is_length_truncated": False,
                    "skip_prm": False,
                    "is_failed_slot": False,
                    "side": "DS" if s % 2 == 0 else "GLM",
                    "latency_s": 8.0 + 0.25 * s,
                    "total_tokens": 200,
                    "correct": ans == "42",
                }
            )
        paths.append(seq)
        scores.append([1.0] * 32)
        gids.append(f"g{i}")

    part_b = run_matched_empirical_competition_intervention(
        [
            {
                "dataset_label": "Mini_H32",
                "weight_view": "Binary",
                "paths": paths,
                "scores": scores,
                "gids": gids,
                "lat_fn": lambda tr: float(tr["latency_s"]),
            }
        ],
        n_boot=100,
        seed=123,
    )
    assert part_b["summary"]["l1b_definition"] == "history_reachable_stage4_6_4_8"
    assert part_b["summary"]["lattice_order_violations"] == 0
    assert part_b["summary"]["history_unreachable_alive_violations"] == 0
    assert math.isfinite(part_b["summary"]["n_rows"])
    json.dumps({"a": part_a["summary"], "b": part_b["summary"]}, allow_nan=False)


def test_whitebox_multi_wave_chunk_wall_time_aggregation(tmp_path: Path) -> None:
    single_chunk = [{"prob_wall_s": 785.636} for _ in range(32)]
    assert math.isclose(_aggregate_chunk_wall_s(single_chunk), 785.636, rel_tol=0.0, abs_tol=1e-9)

    two_waves = [{"prob_wall_s": 749.904} for _ in range(16)] + [{"prob_wall_s": 728.196} for _ in range(16)]
    assert math.isclose(_aggregate_chunk_wall_s(two_waves), 749.904 + 728.196, rel_tol=0.0, abs_tol=1e-9)

    # Verify load_whitebox_problems aggregates Wave H=16 + Wave H=32 wall times cleanly on disk
    pool = _make_wb_problem_pool(sources=("math500_l5",), n_per_source=2, horizon=32)
    for p in pool:
        for tr in p["traces"]:
            tr["prob_wall_s"] = 500.25 if int(tr["slot_idx"]) < 16 else 480.75
    tpath = tmp_path / "traces.jsonl"
    with tpath.open("w", encoding="utf-8") as fh:
        for p in pool:
            for tr in p["traces"]:
                fh.write(json.dumps(tr, allow_nan=False) + "\n")

    loaded_16 = load_whitebox_problems(tpath, horizon=16)
    assert math.isclose(loaded_16[0]["prob_wall_s"], 500.25, rel_tol=0.0, abs_tol=1e-9)
    loaded_32 = load_whitebox_problems(tpath, horizon=32)
    assert math.isclose(loaded_32[0]["prob_wall_s"], 981.0, rel_tol=0.0, abs_tol=1e-9)
