"""WP20 Gate A Deep Diagnostic & Confirmatory Protocol Calibration (Milestone 3.3)."""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import re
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
    evaluate_fixed_resource_productivity,
)
from ricl_experiment.pact.math_equivalence import compare_math_answers
from ricl_experiment.pact.policy_engine import DecisionConfig, PolicySpec, sanitize_prefix_traces
from ricl_experiment.pact.safe_parallel import (
    simulate_fixed_batch_schedule_path,
    simulate_safe_parallel_path,
)
from scripts.run_wp19_p2_live_confirm import (
    HOST_USD_RATES,
    _pad_traces_for_replay,
    _slot_wall_latency,
)
from scripts.run_wp20_frontier_live import (
    FLAGSHIP_SELECTION_PATH,
    MAX_BATCH_SIZE,
    OUT_DIR,
    _write_json_atomic,
    load_flagship_config,
    load_frontier_problems,
)
from scripts.wp17_common import load_jsonl


def _strip_leading_zero_int(ans: str | None) -> str | None:
    if ans is None:
        return None
    s = str(ans).strip()
    if re.fullmatch(r"0+[1-9]\d*", s):
        return s.lstrip("0")
    if re.fullmatch(r"0+", s):
        return "0"
    return s


def _audit_answer_extraction(
    run_rows: list[dict[str, Any]],
    trace_rows: list[dict[str, Any]],
    refs_by_pid: dict[str, str],
) -> dict[str, Any]:
    """Audit wrong/abstained runs and trace-level leading-zero or extraction anomalies."""
    leading_zero_mismatches = 0
    empty_extracted_non_trunc = 0
    wrong_runs: list[dict[str, Any]] = []
    abstain_runs: list[dict[str, Any]] = []

    for tr in trace_rows:
        if tr.get("is_failed_slot") or tr.get("is_length_truncated"):
            continue
        ext = tr.get("extracted_answer")
        if ext is None or not str(ext).strip():
            empty_extracted_non_trunc += 1
            continue
        ref = refs_by_pid.get(str(tr["problem_id"]), "")
        cur_ok = bool(compare_math_answers(ext, ref, angle_mode="strict") is True)
        stripped = _strip_leading_zero_int(str(ext))
        if (not cur_ok) and stripped != str(ext) and compare_math_answers(stripped, ref, angle_mode="strict") is True:
            leading_zero_mismatches += 1

    for r in run_rows:
        pid = str(r["problem_id"])
        item = {
            "problem_id": pid,
            "arm": str(r["arm"]),
            "k_serial": int(r["k_serial"]),
            "winner_extracted": r.get("winner_extracted"),
            "reference_answer": refs_by_pid.get(pid, ""),
        }
        if r.get("accepted") and (not r.get("correct")):
            wrong_runs.append(item)
        elif not r.get("accepted"):
            abstain_runs.append(item)

    return {
        "leading_zero_mismatches": leading_zero_mismatches,
        "empty_extracted_non_truncated": empty_extracted_non_trunc,
        "wrong_runs_count": len(wrong_runs),
        "abstain_runs_count": len(abstain_runs),
        "wrong_runs_sample": wrong_runs[:12],
        "abstain_runs_sample": abstain_runs[:12],
    }


def _audit_model_latency_and_pass1(trace_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_model: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for tr in trace_rows:
        by_model[str(tr.get("model") or "unknown")].append(tr)
    stats: dict[str, Any] = {}
    for mdl, grp in sorted(by_model.items()):
        lats = np.asarray([float(t.get("latency_s") or 0.0) for t in grp], dtype=np.float64)
        out_toks = np.asarray([float(t.get("output_tokens") or 0.0) for t in grp], dtype=np.float64)
        n = len(grp)
        stats[mdl] = {
            "n_traces": n,
            "pass_at_1": round(sum(1 for t in grp if t.get("correct")) / max(1, n), 4),
            "mean_latency_s": round(float(np.mean(lats)), 2) if n else 0.0,
            "p95_latency_s": round(float(np.percentile(lats, 95)), 2) if n else 0.0,
            "mean_output_tokens": round(float(np.mean(out_toks)), 1) if n else 0.0,
            "trunc_rate": round(sum(1 for t in grp if t.get("is_length_truncated")) / max(1, n), 4),
            "failed_rate": round(sum(1 for t in grp if t.get("is_failed_slot")) / max(1, n), 4),
            "http_429_total": sum(int((t.get("telemetry") or {}).get("http_429_count", 0)) for t in grp),
            "drop_retries_total": sum(int((t.get("telemetry") or {}).get("drop_retries", 0)) for t in grp),
        }
    return stats


def _simulate_pool_arm(
    pids: list[str],
    paths: list[list[dict[str, Any]]],
    scores: list[list[float]],
    refs: list[str],
    *,
    pol: PolicySpec,
    tau: float,
    mode: str,
) -> list[dict[str, Any]]:
    h = int(pol.horizon)
    cfg = DecisionConfig(tau=float(tau))
    cdepths = tuple(range(2, h + 1))
    sched: list[int] | None = None
    if mode == "psafe":
        sched = [
            int(x)
            for x in compute_protocol_safe_static_schedule(
                h,
                pol,
                cfg,
                checkable_depths=cdepths,
                max_batch_size=MAX_BATCH_SIZE,
                slot2_distinct_family=True,
            )["schedule"]
        ]
    elif mode == "full":
        sched = [MAX_BATCH_SIZE] * (h // MAX_BATCH_SIZE)

    r_in = HOST_USD_RATES["eo.aigcpro.org"]["input_per_1m"]
    r_out = HOST_USD_RATES["eo.aigcpro.org"]["output_per_1m"]
    recs: list[dict[str, Any]] = []
    for idx, _pid in enumerate(pids):
        seq = paths[idx][:h]
        ws = scores[idx][:h]
        if mode == "p2":
            res = simulate_safe_parallel_path(
                seq,
                ws,
                pol,
                cfg,
                checkable_depths=cdepths,
                max_batch_size=MAX_BATCH_SIZE,
                slot2_distinct_family=True,
                cluster_mode="v2_online",
                angle_mode="strict",
                trace_latency_fn=_slot_wall_latency,
                verify_against_serial=False,
            )
            dispatched = int(res["k_used"])
        else:
            assert sched is not None
            res = simulate_fixed_batch_schedule_path(
                seq,
                ws,
                pol,
                cfg,
                batch_schedule=sched,
                checkable_depths=cdepths,
                cluster_mode="v2_online",
                angle_mode="strict",
                trace_latency_fn=_slot_wall_latency,
            )
            dispatched = int(res["calls_dispatched"])
        acc = bool(res["accepted"])
        cor = False
        if acc and res["canonical_answer"] is not None:
            san = sanitize_prefix_traces(seq, int(res["k_used"]))
            canons = _prefix_canons(san, cluster_mode="v2_online", angle_mode="strict")
            w_ext = next((t.get("extracted_answer") for t, c in zip(san, canons, strict=True) if c == res["canonical_answer"]), res["canonical_answer"])
            cor = bool(compare_math_answers(w_ext, refs[idx], angle_mode="strict") is True)
        used = seq[:dispatched]
        tok = sum(int(t.get("total_tokens") or 0) + int((t.get("telemetry") or {}).get("retry_waste_total_tokens") or 0) for t in used)
        usd_uni = sum(
            (
                (int(t.get("prompt_tokens") or 0) + int((t.get("telemetry") or {}).get("retry_waste_prompt_tokens") or 0)) * r_in
                + (int(t.get("output_tokens") or 0) + int((t.get("telemetry") or {}).get("retry_waste_output_tokens") or 0)) * r_out
            )
            / 1e6
            for t in used
        )
        usd_act = sum(float((t.get("telemetry") or {}).get("usd_all_in") or 0.0) for t in used)
        if usd_act <= 0.0:
            usd_act = usd_uni
        recs.append(
            {
                "problem_id": _pid,
                "accepted": acc,
                "correct": cor,
                "tokens_all_in": tok,
                "usd_actual": usd_act,
                "usd_uniform": usd_uni,
                "wall_s": float(res["batch_wait_s"]),
                "batch_sizes": [int(x) for x in res["batch_sizes"]],
                "slot_latencies": [_slot_wall_latency(t) for t in used],
            }
        )
    return recs


def diagnose_gate_a(
    *,
    split_name: str = "gate_a_20",
    out_dir: Path = OUT_DIR,
    flagship_path: Path = FLAGSHIP_SELECTION_PATH,
    lock_gate_b: bool = False,
) -> dict[str, Any]:
    """Run Gate A unfavorable-factor diagnosis and optional Gate B lock generation."""
    probs = load_frontier_problems(split_name)
    refs_by_pid = {p.problem_id: p.reference_answer for p in probs}
    run_rows = load_jsonl(out_dir / f"{split_name}_runs.jsonl")
    trace_rows = load_jsonl(out_dir / f"{split_name}_traces.jsonl")
    cur_flagship = load_flagship_config(flagship_path)["raw"]

    extraction_audit = _audit_answer_extraction(run_rows, trace_rows, refs_by_pid)
    model_audit = _audit_model_latency_and_pass1(trace_rows)

    tr_by_pa: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for t in trace_rows:
        tr_by_pa[(str(t["problem_id"]), str(t["arm"]))].append(t)
    for seq in tr_by_pa.values():
        seq.sort(key=lambda x: int(x["slot_idx"]))

    pids = [p.problem_id for p in probs]
    refs = [p.reference_answer for p in probs]
    f8_paths: list[list[dict[str, Any]]] = []
    f8_scores: list[list[float]] = []
    for pid in pids:
        p_seq, w_seq = _pad_traces_for_replay(tr_by_pa[(pid, "full_batch_8x4_multickpt")])
        f8_paths.append(p_seq)
        f8_scores.append(w_seq)

    # Baseline matched-tau Exact_H8 sweep + policy/tau grid on coupled full_batch streams
    h8_by_tau: dict[float, dict[str, float]] = {}
    taus = (0.35, 0.40, 0.45, 0.50, 0.55)
    for tv in taus:
        r_h8 = _simulate_pool_arm(
            pids, f8_paths, f8_scores, refs, pol=PolicySpec("Exact_Stop", (2, 4, 6, 8), 8, het_tier1_agree=True), tau=tv, mode="p2"
        )
        ans = sum(1 for r in r_h8 if r["accepted"])
        cor = sum(1 for r in r_h8 if r["accepted"] and r["correct"])
        h8_by_tau[tv] = {
            "c100_pct": round(100.0 * cor / len(r_h8), 2),
            "risk_pct": round(100.0 * (ans - cor) / max(1, ans), 2),
            "cov_pct": round(100.0 * ans / len(r_h8), 2),
        }

    sweep_rows: list[dict[str, Any]] = []
    ckpt_grid = ((4, 8, 16, 32), (4, 8, 12, 16, 24, 32), (6, 12, 24, 32), (2, 4, 8, 16, 32))
    for pname in ("P", "S"):
        for cps in ckpt_grid:
            het = cps[0] == 2
            for tv in taus:
                pol = PolicySpec(pname, cps, 32, het_tier1_agree=het, shrink_m=1.0)
                r_p2 = _simulate_pool_arm(pids, f8_paths, f8_scores, refs, pol=pol, tau=tv, mode="p2")
                r_ps = _simulate_pool_arm(pids, f8_paths, f8_scores, refs, pol=pol, tau=tv, mode="psafe")
                r_fu = _simulate_pool_arm(pids, f8_paths, f8_scores, refs, pol=pol, tau=tv, mode="full")
                nd = audit_naive_counting_vs_bstar(
                    f8_paths, f8_scores, pol, DecisionConfig(tau=tv), checkable_depths=tuple(range(2, 33)), max_batch_size=MAX_BATCH_SIZE
                )
                fr = evaluate_fixed_resource_productivity({"p2": r_p2, "psafe": r_ps, "full": r_fu}, n_perms=200, n_queue_perms=60)
                ans = sum(1 for r in r_p2 if r["accepted"])
                cor = sum(1 for r in r_p2 if r["accepted"] and r["correct"])
                c100 = round(100.0 * cor / len(r_p2), 2)
                risk = round(100.0 * (ans - cor) / max(1, ans), 2)
                w_p2 = float(np.mean([r["wall_s"] for r in r_p2]))
                w_ps = float(np.mean([r["wall_s"] for r in r_ps]))
                tok_p2 = float(np.mean([r["tokens_all_in"] for r in r_p2]))
                tok_fu = float(np.mean([r["tokens_all_in"] for r in r_fu]))
                h8 = h8_by_tau[tv]
                psafe_sched = [
                    int(x)
                    for x in compute_protocol_safe_static_schedule(
                        32, pol, DecisionConfig(tau=tv), checkable_depths=tuple(range(2, 33)), max_batch_size=MAX_BATCH_SIZE, slot2_distinct_family=True
                    )["schedule"]
                ]
                sweep_rows.append(
                    {
                        "policy_name": pname,
                        "checkpoints": list(cps),
                        "horizon": 32,
                        "het_tier1_agree": het,
                        "shrink_m": 1.0,
                        "tau": tv,
                        "protocol_safe_static_schedule": psafe_sched,
                        "c100_pct": c100,
                        "risk_pct": risk,
                        "cov_pct": round(100.0 * ans / len(r_p2), 2),
                        "h8_c100_pct": h8["c100_pct"],
                        "h8_risk_pct": h8["risk_pct"],
                        "delta_c100_vs_h8_pp": round(c100 - h8["c100_pct"], 2),
                        "wait_saved_pct_vs_static": round(100.0 * (w_ps - w_p2) / max(1e-9, w_ps), 2),
                        "tokens_saved_pct_vs_full": round(100.0 * (tok_fu - tok_p2) / max(1e-9, tok_fu), 2),
                        "p2_cor_per_1m_tok": fr["p2"]["efficiency_rates"]["correct_per_1m_tokens"],
                        "full_cor_per_1m_tok": fr["full"]["efficiency_rates"]["correct_per_1m_tokens"],
                        "naive_mismatch_rate": nd["batch_mismatch_rate"],
                        "bstar_overshoot": nd["bstar_overshoot_violations"],
                        "bstar_serial_mismatches": nd["bstar_serial_mismatches"],
                    }
                )

    cur_row = next(
        r
        for r in sweep_rows
        if r["policy_name"] == cur_flagship["policy_name"]
        and r["checkpoints"] == cur_flagship["checkpoints"]
        and abs(float(r["tau"]) - float(cur_flagship["tau"])) < 1e-9
    )

    # Check whether Gate A live summary already clears all Gate A criteria comfortably
    ga_sum_path = out_dir / f"{split_name}_summary.json"
    ga_sum = json.loads(ga_sum_path.read_text(encoding="utf-8")) if ga_sum_path.is_file() else {}
    ga_eval = ga_sum.get("gate_a_evaluation", {})
    ga_c2 = ga_eval.get("criterion_2_high_budget_roi", {})
    ga_c3 = ga_eval.get("criterion_3_non_degeneracy_and_efficiency", {})
    live_strong = bool(
        ga_eval.get("gate_a_pass")
        and float(ga_c2.get("delta_c100_pp", 0.0)) >= 5.0
        and float(ga_c2.get("p2_risk_pct", 100.0)) <= 5.0
        and float(ga_c3.get("static_wait_s", 0.0)) > 0.0
        and (float(ga_c3.get("static_wait_s", 1.0)) - float(ga_c3.get("p2_wait_s", 1.0))) / float(ga_c3.get("static_wait_s", 1.0)) >= 0.15
    )

    eligible = [
        r
        for r in sweep_rows
        if r["bstar_overshoot"] == 0
        and r["bstar_serial_mismatches"] == 0
        and r["naive_mismatch_rate"] >= 0.60
        and (r["risk_pct"] <= 5.0 or r["risk_pct"] <= cur_row["risk_pct"])
        and r["wait_saved_pct_vs_static"] > 10.0
        and r["tokens_saved_pct_vs_full"] > 5.0
    ]
    if not eligible:
        eligible = [cur_row]
    best = max(
        eligible,
        key=lambda r: (
            r["delta_c100_vs_h8_pp"],
            r["c100_pct"],
            -r["risk_pct"],
            r["tokens_saved_pct_vs_full"],
            r["wait_saved_pct_vs_static"],
        ),
    )

    # Only switch away from current flagship if live is NOT already strongly passing AND best clearly dominates
    switch_recommended = (not live_strong) and (
        (best["delta_c100_vs_h8_pp"] > cur_row["delta_c100_vs_h8_pp"] + 2.5)
        or (cur_row["risk_pct"] > 5.0 and best["risk_pct"] <= 5.0 and best["c100_pct"] >= cur_row["c100_pct"] - 2.5)
    )
    selected_cfg = dict(cur_flagship)
    if switch_recommended:
        selected_cfg.update(
            {
                "policy_name": best["policy_name"],
                "checkpoints": best["checkpoints"],
                "horizon": best["horizon"],
                "het_tier1_agree": best["het_tier1_agree"],
                "shrink_m": best["shrink_m"],
                "tau": best["tau"],
                "protocol_safe_static_schedule": best["protocol_safe_static_schedule"],
            }
        )

    diag = {
        "schema_version": "wp20_gate_a_diagnostic_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "split": split_name,
        "extraction_audit": extraction_audit,
        "model_audit": model_audit,
        "h8_by_tau": {str(k): v for k, v in h8_by_tau.items()},
        "current_flagship_coupled": cur_row,
        "best_coupled_candidate": best,
        "live_strong": live_strong,
        "switch_recommended": switch_recommended,
        "gate_b_locked_config": selected_cfg,
        "sweep_rows": sweep_rows,
    }
    _write_json_atomic(out_dir / f"{split_name}_diagnostic.json", diag)
    if lock_gate_b:
        lock_path = out_dir / "wp20_gate_b_flagship_lock.json"
        _write_json_atomic(
            lock_path,
            {
                "schema_version": "wp20_gate_b_flagship_lock_v1",
                "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
                "source_diagnostic": str(out_dir / f"{split_name}_diagnostic.json"),
                "switch_applied": switch_recommended,
                "selected": selected_cfg,
            },
        )
    return diag


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose WP20 Gate A traces and lock Gate B protocol")
    parser.add_argument("--split", default="gate_a_20")
    parser.add_argument("--lock-gate-b", action="store_true")
    args = parser.parse_args(argv)
    diag = diagnose_gate_a(split_name=args.split, lock_gate_b=bool(args.lock_gate_b))
    print(
        json.dumps(
            {
                "ok": True,
                "live_strong": diag["live_strong"],
                "switch_recommended": diag["switch_recommended"],
                "current": {
                    k: diag["current_flagship_coupled"][k]
                    for k in ("policy_name", "checkpoints", "tau", "c100_pct", "risk_pct", "delta_c100_vs_h8_pp", "tokens_saved_pct_vs_full", "wait_saved_pct_vs_static")
                },
                "best": {
                    k: diag["best_coupled_candidate"][k]
                    for k in ("policy_name", "checkpoints", "tau", "c100_pct", "risk_pct", "delta_c100_vs_h8_pp", "tokens_saved_pct_vs_full", "wait_saved_pct_vs_static")
                },
                "model_audit": diag["model_audit"],
                "extraction_audit": {k: v for k, v in diag["extraction_audit"].items() if not k.endswith("_sample")},
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
