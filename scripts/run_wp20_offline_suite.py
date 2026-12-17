"""WP20 Offline Suite: Fixed-Resource Productivity, Non-Degeneracy Ablation, and Phase Map.

Consumes strictly read-only historical archives (plus optional Phase 0c Colab PRM scores
on ``main100_hard``) and writes compact structured artifacts under ``results/pact_wp20/``:
  - ``wp20_fixed_resource_summary.json`` / ``wp20_fixed_resource_table.tsv``
  - ``wp20_non_degeneracy_ablation.json`` / ``wp20_non_degeneracy_table.tsv``
  - ``wp20_pass1_horizon_regime.json``
  - ``wp20_flagship_selection.json``
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ricl_experiment.pact.adaptive_parallel_laws import compute_protocol_safe_static_schedule
from ricl_experiment.pact.baselines_p1 import _prefix_canons
from ricl_experiment.pact.fixed_resource import (
    audit_naive_counting_vs_bstar,
    compute_pass1_horizon_regime_map,
    evaluate_fixed_resource_productivity,
)
from ricl_experiment.pact.math_equivalence import compare_math_answers
from ricl_experiment.pact.policy_engine import DecisionConfig, PolicySpec, sanitize_prefix_traces
from ricl_experiment.pact.safe_parallel import (
    simulate_fixed_batch_schedule_path,
    simulate_safe_parallel_path,
)
from scripts.run_wp19_p1_advantage_laws import _load_all_pools
from scripts.run_wp19_p2_live_confirm import (
    OUT_DIR as WP19_P2_OUT_DIR,
)
from scripts.run_wp19_p2_live_confirm import (
    _compute_trace_usd,
    _pad_traces_for_replay,
    _slot_wall_latency,
)
from scripts.wp17_common import load_jsonl

OUT_DIR = REPO_ROOT / "results" / "pact_wp20"
PRM_MAIN100_DIR = OUT_DIR / "prm_main100_hard"
MAX_BATCH_SIZE = 8


def _write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_tsv_atomic(path: Path, rows: list[dict[str, Any]], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    lines = ["\t".join(cols)]
    for r in rows:
        lines.append("\t".join(str(r.get(c, "")) for c in cols))
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _grade_path_outcome(
    seq: list[dict[str, Any]],
    k_used: int,
    accepted: bool,
    canon: str | None,
    *,
    ref: str | None,
    cluster_mode: str,
    angle_mode: str,
) -> bool:
    if not accepted or canon is None:
        return False
    san = sanitize_prefix_traces(seq, k_used)
    canons = _prefix_canons(san, cluster_mode=cluster_mode, angle_mode=angle_mode)
    if ref is not None:
        if cluster_mode == "legacy":
            return str(canon) == str(ref)
        w_ext = next(
            (tr_i.get("extracted_answer") for tr_i, c in zip(san, canons, strict=True) if c == canon),
            canon,
        )
        return bool(compare_math_answers(w_ext, ref, angle_mode=angle_mode) is True)
    # Pools with pre-graded trace['correct'] (e.g., Pilot300, K32_Hard_30)
    for tr_i, c in zip(seq[:k_used], canons, strict=True):
        if c == canon:
            return bool(tr_i.get("correct", False))
    return False


def _grade_forced_mv(
    seq: list[dict[str, Any]],
    k_limit: int,
    *,
    ref: str | None,
    cluster_mode: str,
    angle_mode: str,
) -> tuple[bool, bool]:
    san = sanitize_prefix_traces(seq, k_limit)
    canons = _prefix_canons(san, cluster_mode=cluster_mode, angle_mode=angle_mode)
    counts: collections.Counter[str] = collections.Counter()
    for c in canons:
        if c is not None:
            counts[str(c)] += 1
    if not counts:
        return False, False
    win = counts.most_common(1)[0][0]
    ok = _grade_path_outcome(seq, k_limit, True, win, ref=ref, cluster_mode=cluster_mode, angle_mode=angle_mode)
    return True, ok


def _build_arm_records_for_pool(
    pids: list[str],
    paths: list[list[dict[str, Any]]],
    scores: list[list[float]],
    refs: list[str | None] | None,
    *,
    pol: PolicySpec,
    tau: float,
    checkable_depths: tuple[int, ...],
    mode: str,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    slot2_distinct_family: bool = True,
    lat_fn: Any = None,
    usd_uniform_rate: tuple[float, float] = (0.80, 3.20),
) -> list[dict[str, Any]]:
    """Simulate a single arm ('p2', 'psafe', 'full', or 'mv') across problems into fixed_resource records."""
    h = int(pol.horizon)
    cfg = DecisionConfig(tau=float(tau))
    use_lat = lat_fn or (lambda tr: float(tr.get("latency_s") or 0.0))
    psafe_sched: list[int] | None = None
    if mode == "psafe":
        psafe_sched = [
            int(x)
            for x in compute_protocol_safe_static_schedule(
                h,
                pol,
                cfg,
                checkable_depths=checkable_depths,
                max_batch_size=MAX_BATCH_SIZE,
                slot2_distinct_family=slot2_distinct_family,
            )["schedule"]
        ]
    elif mode == "full":
        psafe_sched = [MAX_BATCH_SIZE] * (h // MAX_BATCH_SIZE)

    records: list[dict[str, Any]] = []
    r_in, r_out = usd_uniform_rate
    for i, pid in enumerate(pids):
        seq = paths[i][:h]
        ws = scores[i][:h]
        ref = refs[i] if refs is not None else None
        if mode == "mv":
            b_sched = [MAX_BATCH_SIZE] * (h // MAX_BATCH_SIZE) if h >= MAX_BATCH_SIZE else [h]
            acc, cor = _grade_forced_mv(seq, h, ref=ref, cluster_mode=cluster_mode, angle_mode=angle_mode)
            dispatched = h
            batch_sizes = b_sched
            slot_lats = [use_lat(tr) for tr in seq]
            wall_s = sum(max(slot_lats[s : s + b]) for s, b in zip([sum(b_sched[:idx]) for idx in range(len(b_sched))], b_sched))
        elif mode == "p2":
            res = simulate_safe_parallel_path(
                seq,
                ws,
                pol,
                cfg,
                checkable_depths=checkable_depths,
                max_batch_size=MAX_BATCH_SIZE,
                slot2_distinct_family=slot2_distinct_family,
                cluster_mode=cluster_mode,
                angle_mode=angle_mode,
                trace_latency_fn=use_lat,
                verify_against_serial=False,
            )
            dispatched = int(res["k_used"])
            batch_sizes = [int(x) for x in res["batch_sizes"]]
            slot_lats = [use_lat(tr) for tr in seq[:dispatched]]
            wall_s = float(res["batch_wait_s"])
            acc = bool(res["accepted"])
            cor = _grade_path_outcome(
                seq, dispatched, acc, res["canonical_answer"], ref=ref, cluster_mode=cluster_mode, angle_mode=angle_mode
            )
        else:
            assert psafe_sched is not None
            res = simulate_fixed_batch_schedule_path(
                seq,
                ws,
                pol,
                cfg,
                batch_schedule=psafe_sched,
                checkable_depths=checkable_depths,
                cluster_mode=cluster_mode,
                angle_mode=angle_mode,
                trace_latency_fn=use_lat,
            )
            dispatched = int(res["calls_dispatched"])
            batch_sizes = [int(x) for x in res["batch_sizes"]]
            slot_lats = [use_lat(tr) for tr in seq[:dispatched]]
            wall_s = float(res["batch_wait_s"])
            acc = bool(res["accepted"])
            cor = _grade_path_outcome(
                seq, int(res["k_used"]), acc, res["canonical_answer"], ref=ref, cluster_mode=cluster_mode, angle_mode=angle_mode
            )

        used_trs = seq[:dispatched]
        padded_slot_accessed = any(bool(t.get("_is_replay_pad")) for t in used_trs)
        tok_all = sum(
            int(t.get("total_tokens") or 0) + int((t.get("telemetry") or {}).get("retry_waste_total_tokens") or 0)
            for t in used_trs
        )
        usd_uni = sum(
            (
                (int(t.get("prompt_tokens") or 0) + int((t.get("telemetry") or {}).get("retry_waste_prompt_tokens") or 0))
                * r_in
                + (int(t.get("output_tokens") or 0) + int((t.get("telemetry") or {}).get("retry_waste_output_tokens") or 0))
                * r_out
            )
            / 1e6
            for t in used_trs
        )
        usd_act = sum(float((t.get("telemetry") or {}).get("usd_all_in") or 0.0) for t in used_trs)
        if usd_act <= 0.0:
            usd_act = usd_uni
        records.append(
            {
                "problem_id": pid,
                "accepted": acc,
                "correct": cor,
                "tokens_all_in": tok_all,
                "usd_actual": usd_act,
                "usd_uniform": usd_uni,
                "wall_s": wall_s,
                "batch_sizes": batch_sizes,
                "slot_latencies": slot_lats,
                "padded_slot_accessed": padded_slot_accessed,
            }
        )
    return records


def _load_main100_hard_data(*, include_prm: bool = False) -> dict[str, Any]:
    runs = load_jsonl(WP19_P2_OUT_DIR / "main100_hard_runs.jsonl")
    traces = load_jsonl(WP19_P2_OUT_DIR / "main100_hard_traces.jsonl")
    prob_rows = load_jsonl(WP19_P2_OUT_DIR / "dataset" / "p2_main100_hard_problems.jsonl")
    refs_map = {str(r["problem_id"]): str(r.get("reference_answer") or "") for r in load_jsonl(WP19_P2_OUT_DIR / "dataset" / "p2_main100_hard_answer_key.jsonl")}
    pids = sorted(str(r["problem_id"]) for r in prob_rows)
    refs = [refs_map[pid] for pid in pids]

    tr_by_pa: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for t in traces:
        tr_by_pa[(str(t["problem_id"]), str(t["arm"]))].append(t)
    for seq in tr_by_pa.values():
        seq.sort(key=lambda x: int(x["slot_idx"]))

    by_arm: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in runs:
        by_arm[str(r["arm"])][str(r["problem_id"])] = r

    # Live 3-arm records (direct realized streams)
    live_arm_records: dict[str, list[dict[str, Any]]] = {}
    for arm in ("p2_safe_b8", "protocol_safe_static_b8", "full_batch_8x4"):
        recs: list[dict[str, Any]] = []
        for pid in pids:
            r = by_arm[arm][pid]
            trs = tr_by_pa[(pid, arm)]
            usd_uni = sum(
                _compute_trace_usd(
                    str(t["model"]),
                    int(t.get("prompt_tokens") or 0),
                    int(t.get("output_tokens") or 0),
                    int((t.get("telemetry") or {}).get("retry_waste_prompt_tokens") or 0),
                    int((t.get("telemetry") or {}).get("retry_waste_output_tokens") or 0),
                    host="eo.aigcpro.org",
                )
                for t in trs
            )
            recs.append(
                {
                    "problem_id": pid,
                    "accepted": bool(r["accepted"]),
                    "correct": bool(r["correct"]),
                    "tokens_all_in": int(r["tokens_all_in"]),
                    "usd_actual": float(r["usd_all_in"]),
                    "usd_uniform": usd_uni,
                    "wall_s": float(r["problem_wall_s"]),
                    "batch_sizes": [int(x) for x in r["batch_sizes"]],
                    "slot_latencies": [_slot_wall_latency(t) for t in trs],
                }
            )
        live_arm_records[arm] = recs

    # Coupled H=32 streams built from full_batch_8x4
    f8_paths: list[list[dict[str, Any]]] = []
    f8_bin_scores: list[list[float]] = []
    for pid in pids:
        raw_seq = tr_by_pa[(pid, "full_batch_8x4")]
        padded, ws = _pad_traces_for_replay(raw_seq)
        tagged = [{**dict(tr), "_is_replay_pad": (idx >= len(raw_seq))} for idx, tr in enumerate(padded)]
        f8_paths.append(tagged)
        f8_bin_scores.append(ws)

    prm_scores: dict[str, list[list[float]]] = {}
    if include_prm:
        s0_p = PRM_MAIN100_DIR / "main100_hard_stage0_scores.jsonl"
        s2b_p = PRM_MAIN100_DIR / "main100_hard_stage2b_scores.jsonl"
        skip_p = PRM_MAIN100_DIR / "main100_hard_prm_skipped_keys.json"
        skipped = set(json.loads(skip_p.read_text(encoding="utf-8"))) if skip_p.is_file() else set()
        for lbl, score_path, use_prob_key in (
            ("stage2b_padapt", s2b_p, "ep1_prob"),
            ("stage0_pzs", s0_p, "prm_last"),
        ):
            if not score_path.is_file():
                continue
            smap = {str(r["trace_key"]): r for r in load_jsonl(score_path)}
            mat: list[list[float]] = []
            for _pid, padded in zip(pids, f8_paths, strict=True):
                ws_p: list[float] = []
                for tr in padded:
                    tk = tr.get("trace_key")
                    if not tk or tr.get("is_failed_slot") or tr.get("skip_prm") or str(tk) in skipped:
                        ws_p.append(0.0)
                    elif str(tk) in smap:
                        row = smap[str(tk)]
                        if use_prob_key in row:
                            ws_p.append(float(row[use_prob_key]))
                        else:
                            ws_p.append(float(row.get("prm_last", 0.0)))
                    else:
                        raise KeyError(f"Missing PRM score for non-skipped {tk} in {lbl}")
                mat.append(ws_p)
            prm_scores[lbl] = mat

    return {
        "pids": pids,
        "refs": refs,
        "live_arm_records": live_arm_records,
        "f8_paths": f8_paths,
        "f8_bin_scores": f8_bin_scores,
        "prm_scores": prm_scores,
    }


def _select_flagship_policy(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the unique multi-checkpoint flagship policy maximizing speed & C100 under non-degeneracy & risk guards."""
    eligible = [
        c
        for c in candidates
        if c["bstar_overshoot_total"] == 0
        and c["bstar_mismatch_total"] == 0
        and c["min_naive_mismatch_rate"] >= 0.60
        and c["main100_risk_pct"] <= 5.0
        and c["hard30_risk_pct"] <= c["hard30_h8_risk_pct"] + 2.0
    ]
    if not eligible:
        eligible = sorted(
            candidates,
            key=lambda c: (-c["min_naive_mismatch_rate"], c["main100_risk_pct"], c["hard30_risk_pct"]),
        )
    # Rank by K32_Hard_30 C100 gain vs matched-tau Exact_H8, lower main100 risk, and adaptive wait speedup vs protocol_safe_static
    winner = max(
        eligible,
        key=lambda c: (
            c["hard30_c100_gain_vs_h8_pp"],
            -c["main100_risk_pct"],
            c["main100_wait_saved_pct_vs_static"],
            c["min_naive_mismatch_rate"],
        ),
    )
    return {
        "selected": winner,
        "candidates": candidates,
        "selection_criteria": {
            "bstar_overshoot_total": 0,
            "bstar_mismatch_total": 0,
            "min_naive_mismatch_rate": ">= 0.60 across binary & PRM multi-checkpoint regimes",
            "main100_risk_pct": "<= 5.0%",
            "hard30_risk_guard": "<= matched-tau Exact_H8 risk + 2.0pp",
        },
    }


def _extract_fixed_resource_table_rows(dataset_label: str, fr: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm, d in fr.items():
        eff = d["efficiency_rates"]
        rows.append(
            {
                "dataset": dataset_label,
                "arm": arm,
                "n_problems": d["n_problems"],
                "correct": d["correct_count"],
                "wrong": d["wrong_count"],
                "abstain": d["abstain_count"],
                "risk_pct": d["sla_coverage"]["risk_pct"],
                "cov_pct": d["sla_coverage"]["cov_pct"],
                "c100_pct": d["sla_coverage"]["c100_pct"],
                "mean_wall_s": d["sla_coverage"]["mean_wall_s"],
                "p95_wall_s": d["sla_coverage"]["p95_wall_s"],
                "cor_per_1m_tok": eff["correct_per_1m_tokens"],
                "cor_per_10usd_unif": eff["correct_per_10usd_uniform"],
                "cor_5m_tok": d["fixed_token_budgets"]["5e+06"]["correct_mean"],
                "cor_20usd_unif": d["fixed_usd_uniform_budgets"]["20"]["correct_mean"],
                "cor_1h_w1": d["fixed_window_workers"]["1"]["correct_mean"],
                "cor_1h_w4": d["fixed_window_workers"]["4"]["correct_mean"],
                "cor_1h_cmax16": d["fixed_max_concurrency"]["16"]["correct_per_hour_mean"],
                "sla_feasible_cells": f"{d['sla_coverage']['feasible_cells']}/{d['sla_coverage']['total_cells']}",
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WP20 offline fixed-resource, non-degeneracy, and phase suite")
    parser.add_argument("--stage", choices=("all",), default="all")
    parser.add_argument("--include-main100-prm", action="store_true")
    args = parser.parse_args(argv)
    del args.stage

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m100 = _load_main100_hard_data(include_prm=bool(args.include_main100_prm))
    pools = _load_all_pools()

    fixed_res_summary: dict[str, Any] = {}
    fixed_res_rows: list[dict[str, Any]] = []
    nd_results: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # 1. Fixed-Resource Productivity on main100_hard Live 3 Arms + Coupled Multi-Ckpt
    # -----------------------------------------------------------------------
    fr_live = evaluate_fixed_resource_productivity(m100["live_arm_records"])
    fixed_res_summary["main100_hard_live_3arms"] = fr_live
    fixed_res_rows.extend(_extract_fixed_resource_table_rows("main100_hard_live_3arms", fr_live))

    coupled_specs = [
        ("Exact_H8_t0.55", PolicySpec("Exact_Stop", (2, 4, 6, 8), 8, het_tier1_agree=True), 0.55, tuple(range(2, 9)), "p2"),
        ("Exact_H16_t0.55", PolicySpec("Exact_Stop", tuple(range(2, 17, 2)), 16, het_tier1_agree=True), 0.55, tuple(range(2, 17)), "p2"),
        ("Exact_H32_t0.55", PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True), 0.55, tuple(range(2, 33)), "p2"),
        ("P_4_8_16_32_t0.55", PolicySpec("P", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.55, tuple(range(2, 33)), "p2"),
        ("S_4_8_16_32_t0.55", PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.55, tuple(range(2, 33)), "p2"),
        ("S_2_4_8_16_32_t0.55", PolicySpec("S", (2, 4, 8, 16, 32), 32, het_tier1_agree=True), 0.55, tuple(range(2, 33)), "p2"),
        ("S_4_8_16_32_t0.45", PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.45, tuple(range(2, 33)), "p2"),
        ("P_4_8_16_32_t0.45", PolicySpec("P", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.45, tuple(range(2, 33)), "p2"),
        ("S_4_8_16_32_t0.55_static", PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.55, tuple(range(2, 33)), "psafe"),
        ("Forced_MV_K8", PolicySpec("Full", (8,), 8), 0.0, (8,), "mv"),
        ("Forced_MV_H32", PolicySpec("Full", (32,), 32), 0.0, (32,), "mv"),
    ]
    coupled_records: dict[str, list[dict[str, Any]]] = {}
    for lbl, pol, tau, cdepths, mode in coupled_specs:
        coupled_records[lbl] = _build_arm_records_for_pool(
            m100["pids"],
            m100["f8_paths"],
            m100["f8_bin_scores"],
            m100["refs"],
            pol=pol,
            tau=tau,
            checkable_depths=cdepths,
            mode=mode,
            lat_fn=_slot_wall_latency,
        )
    fr_coupled = evaluate_fixed_resource_productivity(coupled_records)
    for arm_name, arm_stats in fr_coupled.items():
        arm_stats["padded_problems_count"] = sum(
            1 for r in coupled_records[arm_name] if r.get("padded_slot_accessed")
        )
    fixed_res_summary["main100_hard_coupled_policies"] = fr_coupled
    fixed_res_rows.extend(_extract_fixed_resource_table_rows("main100_hard_coupled", fr_coupled))

    # Optional continuous PRM on main100_hard (Phase 0c Colab L4)
    for prm_lbl, prm_scores in m100["prm_scores"].items():
        prm_arm_recs: dict[str, list[dict[str, Any]]] = {}
        for lbl, pol, tau, cdepths, mode in [
            ("Exact_H8_t0.35_PRM", PolicySpec("Exact_Stop", (2, 4, 6, 8), 8, het_tier1_agree=True), 0.35, tuple(range(2, 9)), "p2"),
            ("Exact_H32_t0.35_PRM", PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True), 0.35, tuple(range(2, 33)), "p2"),
            ("Exact_H32_t0.55_PRM", PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True), 0.55, tuple(range(2, 33)), "p2"),
            ("S_4_8_16_32_t0.45_PRM", PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.45, tuple(range(2, 33)), "p2"),
            ("S_4_8_16_32_t0.55_PRM", PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.55, tuple(range(2, 33)), "p2"),
            ("S_4_8_16_32_t0.55_PRM_static", PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.55, tuple(range(2, 33)), "psafe"),
        ]:
            prm_arm_recs[lbl] = _build_arm_records_for_pool(
                m100["pids"],
                m100["f8_paths"],
                prm_scores,
                m100["refs"],
                pol=pol,
                tau=tau,
                checkable_depths=cdepths,
                mode=mode,
                lat_fn=_slot_wall_latency,
            )
            audit = audit_naive_counting_vs_bstar(
                m100["f8_paths"],
                prm_scores,
                pol,
                DecisionConfig(tau=tau),
                checkable_depths=cdepths,
                max_batch_size=MAX_BATCH_SIZE,
            )
            audit["dataset"] = f"main100_hard_{prm_lbl}"
            audit["regime"] = f"continuous_prm_{pol.name}"
            nd_results.append(audit)
        fr_prm = evaluate_fixed_resource_productivity(prm_arm_recs)
        for arm_name, arm_stats in fr_prm.items():
            arm_stats["padded_problems_count"] = sum(
                1 for r in prm_arm_recs[arm_name] if r.get("padded_slot_accessed")
            )
        fixed_res_summary[f"main100_hard_{prm_lbl}"] = fr_prm
        fixed_res_rows.extend(_extract_fixed_resource_table_rows(f"main100_hard_{prm_lbl}", fr_prm))

    # -----------------------------------------------------------------------
    # 2. Fixed-Resource Productivity on K32_Hard_30 & K32_Combined_60 (Continuous PRM)
    # -----------------------------------------------------------------------
    for k32_name in ("K32_Combined_60", "K32_Hard_30"):
        kp = pools[k32_name]
        k32_recs: dict[str, list[dict[str, Any]]] = {}
        k_specs = [
            ("Exact_H8_t0.35_PRM", PolicySpec("Exact_Stop", (2, 4, 6, 8), 8, het_tier1_agree=True), 0.35, tuple(range(2, 9)), "p2"),
            ("Exact_H32_t0.35_PRM", PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True), 0.35, tuple(range(2, 33)), "p2"),
            ("Exact_H32_t0.45_PRM", PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True), 0.45, tuple(range(2, 33)), "p2"),
            ("S_4_8_16_32_t0.45_PRM", PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.45, tuple(range(2, 33)), "p2"),
            ("S_4_8_16_32_t0.55_PRM", PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.55, tuple(range(2, 33)), "p2"),
            ("S_4_8_16_32_t0.45_static", PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.45, tuple(range(2, 33)), "psafe"),
            ("Full_8x4_S_t0.45", PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.45, tuple(range(2, 33)), "full"),
            ("Forced_MV_K8", PolicySpec("Full", (8,), 8), 0.0, (8,), "mv"),
            ("Forced_MV_H32", PolicySpec("Full", (32,), 32), 0.0, (32,), "mv"),
        ]
        for lbl, pol, tau, cdepths, mode in k_specs:
            k32_recs[lbl] = _build_arm_records_for_pool(
                kp["pids"],
                kp["paths"],
                kp["scores"],
                kp.get("refs"),
                pol=pol,
                tau=tau,
                checkable_depths=cdepths,
                mode=mode,
            )
        fr_k32 = evaluate_fixed_resource_productivity(k32_recs)
        fixed_res_summary[k32_name] = fr_k32
        fixed_res_rows.extend(_extract_fixed_resource_table_rows(k32_name, fr_k32))

    # -----------------------------------------------------------------------
    # 3. Complete Non-Degeneracy Audit (Binary Single-Ckpt vs PRM vs Multi-Ckpt)
    # -----------------------------------------------------------------------
    # 3a. Degenerate binary Exact_H32 on main100_hard (Proposition witness: 0% mismatch)
    nd_deg = audit_naive_counting_vs_bstar(
        m100["f8_paths"],
        m100["f8_bin_scores"],
        PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True),
        DecisionConfig(tau=0.55),
        checkable_depths=tuple(range(2, 33)),
        max_batch_size=MAX_BATCH_SIZE,
    )
    nd_deg["dataset"] = "main100_hard_binary"
    nd_deg["regime"] = "degenerate_binary_single_horizon"
    nd_results.append(nd_deg)

    # 3b. Multi-checkpoint binary on main100_hard
    for pol_obj, tau in (
        (PolicySpec("P", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.55),
        (PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.55),
        (PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.45),
        (PolicySpec("S", (2, 4, 8, 16, 32), 32, het_tier1_agree=True), 0.55),
        (PolicySpec("K2_then_Exact_Stop", (2, 4, 8, 16, 32), 32, het_tier1_agree=True), 0.55),
    ):
        aud = audit_naive_counting_vs_bstar(
            m100["f8_paths"],
            m100["f8_bin_scores"],
            pol_obj,
            DecisionConfig(tau=tau),
            checkable_depths=tuple(range(2, 33)),
            max_batch_size=MAX_BATCH_SIZE,
        )
        aud["dataset"] = "main100_hard_binary"
        aud["regime"] = f"binary_multi_ckpt_{pol_obj.name}"
        nd_results.append(aud)

    # 3c. Continuous PRM on K32_Combined_60 & K32_Hard_30 (H=32)
    for k32_name in ("K32_Combined_60", "K32_Hard_30"):
        kp = pools[k32_name]
        for pol_obj, tau in (
            (PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True), 0.35),
            (PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True), 0.45),
            (PolicySpec("P", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.35),
            (PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.35),
            (PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.45),
            (PolicySpec("S", (4, 8, 16, 32), 32, het_tier1_agree=False), 0.55),
        ):
            aud = audit_naive_counting_vs_bstar(
                kp["paths"],
                kp["scores"],
                pol_obj,
                DecisionConfig(tau=tau),
                checkable_depths=tuple(range(2, 33)),
                max_batch_size=MAX_BATCH_SIZE,
            )
            aud["dataset"] = k32_name
            aud["regime"] = f"continuous_prm_{pol_obj.name}"
            nd_results.append(aud)

    # 3d. Continuous PRM / Verifier on H=8 Stage2 + Pilot300 + DevMath711 pools
    h8_pools = [
        ("Pilot300", 0.35, "v2_online"),
        ("Math_Omni_Disjoint_QwenPRM", 0.35, "v2_online"),
        ("CrossModel_PRM", 0.35, "v2_online"),
        ("Homogeneous_PRM", 0.35, "v2_online"),
        ("DevMath711_padapt", 0.259829, "v2_online"),
        ("GPQA_Verif", 0.35, "legacy"),
        ("MMLU_Pro_Verif", 0.35, "legacy"),
        ("HotpotQA_Verif", 0.35, "legacy"),
    ]
    for pname, tau_val, cmode in h8_pools:
        pp = pools[pname]
        amode = "strict" if cmode == "v2_online" else "legacy"
        for pol_obj in (
            PolicySpec("Exact_Stop", (2, 4, 6, 8), 8, het_tier1_agree=pp["het"]),
            PolicySpec("S", (2, 4, 6, 8), 8, het_tier1_agree=pp["het"]),
            PolicySpec("P", (2, 4, 6, 8), 8, het_tier1_agree=pp["het"]),
        ):
            aud = audit_naive_counting_vs_bstar(
                pp["paths"],
                pp["scores"],
                pol_obj,
                DecisionConfig(tau=tau_val),
                checkable_depths=tuple(range(2, 9)),
                max_batch_size=4,
                slot2_distinct_family=pp["het"],
                cluster_mode=cmode,
                angle_mode=amode,
            )
            aud["dataset"] = pname
            aud["regime"] = f"h8_continuous_{pol_obj.name}"
            nd_results.append(aud)

    # -----------------------------------------------------------------------
    # 4. Pass@1 x H Phase Diagram & Flagship Policy Selection for Phase 2
    # -----------------------------------------------------------------------
    phase_map = compute_pass1_horizon_regime_map(
        p_grid=(0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90),
        taus=(0.35, 0.45, 0.55),
    )

    # Evaluate candidate non-degenerate multi-checkpoint H=32 policies for Gate A
    kp_hard = pools["K32_Hard_30"]
    h8_ref_hard_by_tau: dict[float, dict[str, float]] = {}
    for tau_ref in (0.45, 0.55):
        h8_ref_hard = _build_arm_records_for_pool(
            kp_hard["pids"],
            kp_hard["paths"],
            kp_hard["scores"],
            kp_hard.get("refs"),
            pol=PolicySpec("Exact_Stop", (2, 4, 6, 8), 8, het_tier1_agree=True),
            tau=tau_ref,
            checkable_depths=tuple(range(2, 9)),
            mode="p2",
        )
        h8_ans = sum(1 for r in h8_ref_hard if r["accepted"])
        h8_cor = sum(1 for r in h8_ref_hard if r["accepted"] and r["correct"])
        h8_ref_hard_by_tau[tau_ref] = {
            "c100_pct": round(100.0 * h8_cor / len(h8_ref_hard), 2),
            "risk_pct": round(100.0 * (h8_ans - h8_cor) / max(1, h8_ans), 2),
        }

    flagship_cands: list[dict[str, Any]] = []
    for pname, cps, het, tau_val in (
        ("S", (4, 8, 16, 32), False, 0.55),
        ("S", (4, 8, 16, 32), False, 0.45),
        ("P", (4, 8, 16, 32), False, 0.55),
        ("S", (2, 4, 8, 16, 32), True, 0.55),
    ):
        pol_c = PolicySpec(pname, cps, 32, het_tier1_agree=het)
        # Main100 binary evaluation
        aud_m = audit_naive_counting_vs_bstar(
            m100["f8_paths"],
            m100["f8_bin_scores"],
            pol_c,
            DecisionConfig(tau=tau_val),
            checkable_depths=tuple(range(2, 33)),
            max_batch_size=MAX_BATCH_SIZE,
        )
        rec_m_p2 = _build_arm_records_for_pool(
            m100["pids"],
            m100["f8_paths"],
            m100["f8_bin_scores"],
            m100["refs"],
            pol=pol_c,
            tau=tau_val,
            checkable_depths=tuple(range(2, 33)),
            mode="p2",
            lat_fn=_slot_wall_latency,
        )
        rec_m_ps = _build_arm_records_for_pool(
            m100["pids"],
            m100["f8_paths"],
            m100["f8_bin_scores"],
            m100["refs"],
            pol=pol_c,
            tau=tau_val,
            checkable_depths=tuple(range(2, 33)),
            mode="psafe",
            lat_fn=_slot_wall_latency,
        )
        m_ans = sum(1 for r in rec_m_p2 if r["accepted"])
        m_cor = sum(1 for r in rec_m_p2 if r["accepted"] and r["correct"])
        m_risk = 100.0 * (m_ans - m_cor) / max(1, m_ans)
        w_p2 = float(np.mean([r["wall_s"] for r in rec_m_p2]))
        w_ps = float(np.mean([r["wall_s"] for r in rec_m_ps]))

        # K32_Hard_30 PRM evaluation
        aud_h = audit_naive_counting_vs_bstar(
            kp_hard["paths"],
            kp_hard["scores"],
            pol_c,
            DecisionConfig(tau=tau_val),
            checkable_depths=tuple(range(2, 33)),
            max_batch_size=MAX_BATCH_SIZE,
        )
        rec_h_p2 = _build_arm_records_for_pool(
            kp_hard["pids"],
            kp_hard["paths"],
            kp_hard["scores"],
            kp_hard.get("refs"),
            pol=pol_c,
            tau=tau_val,
            checkable_depths=tuple(range(2, 33)),
            mode="p2",
        )
        h_ans = sum(1 for r in rec_h_p2 if r["accepted"])
        h_cor = sum(1 for r in rec_h_p2 if r["accepted"] and r["correct"])
        h_c100 = 100.0 * h_cor / len(rec_h_p2)
        h_risk = 100.0 * (h_ans - h_cor) / max(1, h_ans)
        h8_ref = h8_ref_hard_by_tau[tau_val]

        flagship_cands.append(
            {
                "policy_name": pname,
                "checkpoints": list(cps),
                "horizon": 32,
                "het_tier1_agree": het,
                "shrink_m": 1.0,
                "tau": tau_val,
                "protocol_safe_static_schedule": [
                    int(x)
                    for x in compute_protocol_safe_static_schedule(
                        32,
                        pol_c,
                        DecisionConfig(tau=tau_val),
                        checkable_depths=tuple(range(2, 33)),
                        max_batch_size=MAX_BATCH_SIZE,
                        slot2_distinct_family=True,
                    )["schedule"]
                ],
                "main100_c100_pct": round(100.0 * m_cor / len(rec_m_p2), 2),
                "main100_risk_pct": round(m_risk, 2),
                "main100_mean_k": aud_m["bstar_mean_k"],
                "main100_wait_saved_pct_vs_static": round(100.0 * (w_ps - w_p2) / max(1e-9, w_ps), 2),
                "main100_naive_mismatch_rate": aud_m["batch_mismatch_rate"],
                "main100_naive_overshoot_probs": aud_m["naive_overshoot_problems"],
                "hard30_h8_c100_pct": h8_ref["c100_pct"],
                "hard30_h8_risk_pct": h8_ref["risk_pct"],
                "hard30_c100_pct": round(h_c100, 2),
                "hard30_risk_pct": round(h_risk, 2),
                "hard30_c100_gain_vs_h8_pp": round(h_c100 - h8_ref["c100_pct"], 2),
                "hard30_naive_mismatch_rate": aud_h["batch_mismatch_rate"],
                "min_naive_mismatch_rate": min(aud_m["batch_mismatch_rate"], aud_h["batch_mismatch_rate"]),
                "max_risk_pct": round(max(m_risk, h_risk), 2),
                "bstar_overshoot_total": aud_m["bstar_overshoot_violations"] + aud_h["bstar_overshoot_violations"],
                "bstar_mismatch_total": aud_m["bstar_serial_mismatches"] + aud_h["bstar_serial_mismatches"],
            }
        )

    flagship_sel = _select_flagship_policy(flagship_cands)

    # Persist all structured outputs
    _write_json_atomic(
        OUT_DIR / "wp20_fixed_resource_summary.json",
        {
            "schema_version": "wp20_fixed_resource_v1",
            "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
            "datasets": fixed_res_summary,
        },
    )
    fr_cols = [
        "dataset",
        "arm",
        "n_problems",
        "correct",
        "wrong",
        "abstain",
        "risk_pct",
        "cov_pct",
        "c100_pct",
        "mean_wall_s",
        "p95_wall_s",
        "cor_per_1m_tok",
        "cor_per_10usd_unif",
        "cor_5m_tok",
        "cor_20usd_unif",
        "cor_1h_w1",
        "cor_1h_w4",
        "cor_1h_cmax16",
        "sla_feasible_cells",
    ]
    _write_tsv_atomic(OUT_DIR / "wp20_fixed_resource_table.tsv", fixed_res_rows, fr_cols)

    _write_json_atomic(
        OUT_DIR / "wp20_non_degeneracy_ablation.json",
        {
            "schema_version": "wp20_non_degeneracy_v1",
            "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
            "rows": nd_results,
        },
    )
    nd_cols = [
        "dataset",
        "regime",
        "policy",
        "checkpoints",
        "horizon",
        "tau",
        "n_problems",
        "total_batches",
        "batch_mismatch_count",
        "batch_mismatch_rate",
        "bstar_overshoot_violations",
        "bstar_serial_mismatches",
        "naive_overshoot_problems",
        "naive_overshoot_problem_rate",
        "naive_mean_extra_calls",
    ]
    _write_tsv_atomic(OUT_DIR / "wp20_non_degeneracy_table.tsv", nd_results, nd_cols)

    _write_json_atomic(
        OUT_DIR / "wp20_pass1_horizon_regime.json",
        {
            "schema_version": "wp20_pass1_horizon_regime_v1",
            "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
            "rows": phase_map,
        },
    )
    _write_json_atomic(
        OUT_DIR / "wp20_flagship_selection.json",
        {
            "schema_version": "wp20_flagship_selection_v1",
            "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
            **flagship_sel,
        },
    )

    print("[wp20-offline] Selected flagship:", json.dumps(flagship_sel["selected"], ensure_ascii=False))
    print("[wp20-offline] Complete. Fixed-resource rows:", len(fixed_res_rows), "Non-degeneracy rows:", len(nd_results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
