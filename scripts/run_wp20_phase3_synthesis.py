"""WP20 Phase 3 Master Synthesis: Cross-Regime Fixed-Resource, Non-Degeneracy, and Scaling Laws."""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ricl_experiment.pact.fixed_resource import (
    audit_naive_counting_vs_bstar,
    evaluate_fixed_resource_productivity,
)
from ricl_experiment.pact.policy_engine import DecisionConfig, PolicySpec
from scripts.diagnose_wp20_gate_a import _simulate_pool_arm
from scripts.run_wp19_p2_live_confirm import _pad_traces_for_replay
from scripts.run_wp20_frontier_live import (
    MAX_BATCH_SIZE,
    load_flagship_config,
    load_frontier_problems,
)
from scripts.run_wp20_offline_suite import OUT_DIR as WP20_OUT_DIR
from scripts.run_wp20_offline_suite import _extract_fixed_resource_table_rows
from scripts.wp17_common import load_jsonl

FRONTIER_DIR = WP20_OUT_DIR / "frontier_live"
FRONTIER_PRM_DIR = WP20_OUT_DIR / "prm_frontier"


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_tsv_atomic(path: Path, rows: list[dict[str, Any]], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    lines = ["\t".join(cols)] + ["\t".join(str(r.get(c, "")) for c in cols) for r in rows]
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def evaluate_frontier_prm_replay(
    *,
    split_names: tuple[str, ...] = ("gate_b_60",),
    frontier_dir: Path = FRONTIER_DIR,
    prm_dir: Path = FRONTIER_PRM_DIR,
    flagship_path: Path | None = None,
) -> dict[str, Any] | None:
    """Replay continuous stage0 PRM scores collected on frontier full_batch_8x4 streams."""
    score_path = prm_dir / "frontier_stage0_scores.jsonl"
    if not score_path.is_file():
        return None
    smap = {str(r["trace_key"]): float(r["prm_last"]) for r in load_jsonl(score_path)}
    skip_p = prm_dir / "frontier_prm_skipped_keys.json"
    skipped = set(json.loads(skip_p.read_text(encoding="utf-8"))) if skip_p.is_file() else set()

    flagship_cfg = load_flagship_config(flagship_path) if flagship_path else load_flagship_config()
    f_pol: PolicySpec = flagship_cfg["flagship_policy"]

    pids: list[str] = []
    refs: list[str] = []
    f8_paths: list[list[dict[str, Any]]] = []
    prm_scores: list[list[float]] = []

    for split_name in split_names:
        traces_p = frontier_dir / f"{split_name}_traces.jsonl"
        if not traces_p.is_file():
            continue
        probs = load_frontier_problems(split_name, dataset_dir=frontier_dir / "dataset")
        by_pid_tr: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for tr in load_jsonl(traces_p):
            if str(tr.get("arm")) == "full_batch_8x4_multickpt":
                by_pid_tr[str(tr["problem_id"])].append(tr)
        for prob in probs:
            raw_seq = sorted(by_pid_tr.get(prob.problem_id, []), key=lambda x: int(x["slot_idx"]))
            if not raw_seq:
                continue
            padded, _ = _pad_traces_for_replay(raw_seq)
            ws: list[float] = []
            for tr in padded:
                tk = tr.get("trace_key")
                if not tk or tr.get("is_failed_slot") or tr.get("skip_prm") or str(tk) in skipped:
                    ws.append(0.0)
                elif str(tk) in smap:
                    ws.append(float(smap[str(tk)]))
                else:
                    raise KeyError(f"Missing frontier PRM score for {tk}")
            pids.append(prob.problem_id)
            refs.append(prob.reference_answer)
            f8_paths.append(padded)
            prm_scores.append(ws)

    if not pids:
        return None

    alt_name = "P" if f_pol.name == "S" else "S"
    alt_pol = PolicySpec(alt_name, f_pol.checkpoints, f_pol.horizon, het_tier1_agree=f_pol.het_tier1_agree, shrink_m=f_pol.shrink_m)
    k8_pol = PolicySpec("Exact_Stop", (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=f_pol.shrink_m)
    h32_pol = PolicySpec("Exact_Stop", tuple(range(2, 33, 2)), 32, het_tier1_agree=True, shrink_m=f_pol.shrink_m)

    arm_recs: dict[str, list[dict[str, Any]]] = {}
    nd_rows: list[dict[str, Any]] = []
    specs = [
        ("Exact_H8_t0.35_PRM", k8_pol, 0.35, tuple(range(2, 9)), "p2"),
        ("Exact_H32_t0.35_PRM", h32_pol, 0.35, tuple(range(2, 33)), "p2"),
        (f"{f_pol.name}_multickpt_t0.35_PRM", f_pol, 0.35, tuple(range(2, 33)), "p2"),
        (f"{f_pol.name}_multickpt_t0.45_PRM", f_pol, 0.45, tuple(range(2, 33)), "p2"),
        (f"{alt_name}_multickpt_t0.45_PRM", alt_pol, 0.45, tuple(range(2, 33)), "p2"),
        (f"{f_pol.name}_multickpt_t0.45_PRM_static", f_pol, 0.45, tuple(range(2, 33)), "psafe"),
    ]
    for lbl, pol, tau_val, cdepths, mode in specs:
        arm_recs[lbl] = _simulate_pool_arm(pids, f8_paths, prm_scores, refs, pol=pol, tau=tau_val, mode=mode)
        if mode != "psafe":
            aud = audit_naive_counting_vs_bstar(
                f8_paths,
                prm_scores,
                pol,
                DecisionConfig(tau=tau_val),
                checkable_depths=cdepths,
                max_batch_size=MAX_BATCH_SIZE,
            )
            aud["dataset"] = f"frontier_{'+'.join(split_names)}_stage0_pzs"
            aud["regime"] = f"frontier_continuous_prm_{pol.name}"
            nd_rows.append(aud)

    fr = evaluate_fixed_resource_productivity(arm_recs, n_perms=400, n_queue_perms=100)
    out = {
        "schema_version": "wp20_frontier_prm_summary_v1",
        "splits": list(split_names),
        "n_problems": len(pids),
        "fixed_resource": fr,
        "non_degeneracy_rows": nd_rows,
    }
    _write_json_atomic(prm_dir / "frontier_prm_summary.json", out)
    return out


def synthesize_phase3(
    *,
    out_dir: Path = WP20_OUT_DIR,
    frontier_dir: Path = FRONTIER_DIR,
    prm_dir: Path = FRONTIER_PRM_DIR,
    flagship_path: Path | None = None,
) -> dict[str, Any]:
    """Build consolidated Phase 3 master tables & cross-experiment verification summary."""
    fr_sum_path = out_dir / "wp20_fixed_resource_summary.json"
    nd_sum_path = out_dir / "wp20_non_degeneracy_ablation.json"
    pm_sum_path = out_dir / "wp20_pass1_horizon_regime.json"

    fr_sum = json.loads(fr_sum_path.read_text(encoding="utf-8")) if fr_sum_path.is_file() else {"datasets": {}}
    nd_sum = json.loads(nd_sum_path.read_text(encoding="utf-8")) if nd_sum_path.is_file() else {"rows": []}
    pm_sum = json.loads(pm_sum_path.read_text(encoding="utf-8")) if pm_sum_path.is_file() else {"rows": []}

    master_fr_rows: list[dict[str, Any]] = []
    for ds_lbl, fr_map in fr_sum.get("datasets", {}).items():
        master_fr_rows.extend(_extract_fixed_resource_table_rows(ds_lbl, fr_map))

    master_nd_rows: list[dict[str, Any]] = list(nd_sum.get("rows", []))

    live_splits_meta: dict[str, Any] = {}
    for split_name in ("gate_a_20", "gate_b_60"):
        s_path = frontier_dir / f"{split_name}_summary.json"
        if not s_path.is_file():
            continue
        s_obj = json.loads(s_path.read_text(encoding="utf-8"))
        fr_live = s_obj.get("fixed_resource_productivity", {})
        if fr_live:
            master_fr_rows.extend(_extract_fixed_resource_table_rows(f"frontier_{split_name}_live", fr_live))
        live_nd = s_obj.get("live_naive_audit")
        if live_nd:
            pol_info = s_obj.get("flagship_locked", {})
            master_nd_rows.append(
                {
                    "dataset": f"frontier_{split_name}_live",
                    "regime": f"live_{pol_info.get('policy_name', 'P')}",
                    "policy": pol_info.get("policy_name", "P"),
                    "checkpoints": pol_info.get("checkpoints", []),
                    "horizon": pol_info.get("horizon", 32),
                    "tau": pol_info.get("tau", 0.55),
                    "n_problems": live_nd["n_problems"],
                    "total_batches": live_nd["total_batches"],
                    "batch_mismatch_count": live_nd["batch_mismatch_count"],
                    "batch_mismatch_rate": live_nd["batch_mismatch_rate"],
                    "bstar_overshoot_violations": live_nd["bstar_overshoot_violations"],
                    "bstar_serial_mismatches": live_nd["bstar_serial_mismatches"],
                    "naive_overshoot_problems": live_nd["naive_overshoot_problems"],
                    "naive_overshoot_problem_rate": round(live_nd["naive_overshoot_problems"] / max(1, live_nd["n_problems"]), 4),
                    "naive_mean_extra_calls": "",
                }
            )
        stream_nd = s_obj.get("full_stream_non_degeneracy_audit")
        if stream_nd:
            master_nd_rows.append(
                {
                    "dataset": f"frontier_{split_name}_full_stream",
                    "regime": f"stream_{stream_nd.get('policy', 'P')}",
                    **stream_nd,
                }
            )
        live_splits_meta[split_name] = {
            "empirical_pass_at_1_full_batch": s_obj.get("empirical_pass_at_1_full_batch"),
            "arm_summaries": s_obj.get("arm_summaries"),
            "paired_comparisons": s_obj.get("paired_comparisons"),
            "gate_a_evaluation": s_obj.get("gate_a_evaluation"),
        }

    # Optional Frontier Stage0 PRM replay
    available_splits = tuple(sp for sp in ("gate_b_60", "gate_a_20") if (frontier_dir / f"{sp}_traces.jsonl").is_file())
    prm_frontier = (
        evaluate_frontier_prm_replay(
            split_names=available_splits,
            frontier_dir=frontier_dir,
            prm_dir=prm_dir,
            flagship_path=flagship_path,
        )
        if available_splits
        else None
    )
    if prm_frontier is not None:
        master_fr_rows.extend(
            _extract_fixed_resource_table_rows(f"frontier_{'+'.join(available_splits)}_stage0_pzs", prm_frontier["fixed_resource"])
        )
        master_nd_rows.extend(prm_frontier["non_degeneracy_rows"])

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
    _write_tsv_atomic(out_dir / "wp20_phase3_fixed_resource_master.tsv", master_fr_rows, fr_cols)
    _write_tsv_atomic(out_dir / "wp20_phase3_non_degeneracy_master.tsv", master_nd_rows, nd_cols)

    # Flatten Pass@1 x H master TSV
    pm_flat: list[dict[str, Any]] = []
    for r in pm_sum.get("rows", []):
        pm_flat.append(
            {
                "wrong_concentration": r.get("wrong_concentration"),
                "tau": r.get("tau"),
                "pass_at_1": r.get("pass_at_1"),
                "regime": r.get("regime"),
                "Exact_H8_c100": r["Exact_H8"]["c100_pct"],
                "Exact_H8_risk": r["Exact_H8"]["risk_pct"],
                "Exact_H32_c100": r["Exact_H32"]["c100_pct"],
                "Exact_H32_risk": r["Exact_H32"]["risk_pct"],
                "P32_c100": r["P_4_8_16_32"]["c100_pct"],
                "P32_risk": r["P_4_8_16_32"]["risk_pct"],
                "S32_c100": r["S_4_8_16_32"]["c100_pct"],
                "S32_risk": r["S_4_8_16_32"]["risk_pct"],
                "delta_P32_vs_Exact8_pp": r["delta_c100_P32_vs_Exact8_pp"],
                "delta_S32_vs_Exact8_pp": r["delta_c100_S32_vs_Exact8_pp"],
            }
        )
    pm_cols = [
        "wrong_concentration",
        "tau",
        "pass_at_1",
        "regime",
        "Exact_H8_c100",
        "Exact_H8_risk",
        "Exact_H32_c100",
        "Exact_H32_risk",
        "P32_c100",
        "P32_risk",
        "S32_c100",
        "S32_risk",
        "delta_P32_vs_Exact8_pp",
        "delta_S32_vs_Exact8_pp",
    ]
    _write_tsv_atomic(out_dir / "wp20_phase3_pass1_horizon_master.tsv", pm_flat, pm_cols)

    total_bstar_ov = sum(int(r.get("bstar_overshoot_violations", 0)) for r in master_nd_rows)
    total_bstar_mis = sum(int(r.get("bstar_serial_mismatches", 0)) for r in master_nd_rows)
    non_deg_rows = [r for r in master_nd_rows if "degenerate" not in str(r.get("regime", ""))]
    min_non_deg_mis = min((float(r["batch_mismatch_rate"]) for r in non_deg_rows), default=0.0)
    max_non_deg_mis = max((float(r["batch_mismatch_rate"]) for r in non_deg_rows), default=0.0)

    ga_diag_p = frontier_dir / "gate_a_20_diagnostic.json"
    ga_diag = json.loads(ga_diag_p.read_text(encoding="utf-8")) if ga_diag_p.is_file() else None
    gb_lock_p = frontier_dir / "wp20_gate_b_flagship_lock.json"
    gb_lock = json.loads(gb_lock_p.read_text(encoding="utf-8")) if gb_lock_p.is_file() else None

    master_summary = {
        "schema_version": "wp20_phase3_master_summary_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "global_invariants": {
            "total_non_degeneracy_regimes": len(master_nd_rows),
            "bstar_overshoot_violations_total": total_bstar_ov,
            "bstar_serial_mismatches_total": total_bstar_mis,
            "naive_batch_mismatch_rate_range_non_degenerate": [min_non_deg_mis, max_non_deg_mis],
            "fixed_resource_table_rows": len(master_fr_rows),
        },
        "frontier_live_splits": live_splits_meta,
        "gate_a_diagnostic_summary": (
            {
                "live_strong": ga_diag.get("live_strong"),
                "switch_recommended": ga_diag.get("switch_recommended"),
                "extraction_audit": {k: v for k, v in (ga_diag.get("extraction_audit") or {}).items() if not k.endswith("_sample")},
                "model_audit": ga_diag.get("model_audit"),
                "gate_b_locked_config": ga_diag.get("gate_b_locked_config"),
            }
            if ga_diag
            else None
        ),
        "gate_b_protocol_lock": gb_lock,
        "frontier_continuous_prm": prm_frontier,
    }
    _write_json_atomic(out_dir / "wp20_phase3_master_summary.json", master_summary)
    return master_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthesize WP20 Phase 3 master tables & summary")
    parser.add_argument("--flagship-path", type=Path, default=None)
    args = parser.parse_args(argv)
    res = synthesize_phase3(flagship_path=args.flagship_path)
    print(json.dumps({"ok": True, "global_invariants": res["global_invariants"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
