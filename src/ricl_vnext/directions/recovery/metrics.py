"""Offline metrics & gate decision for Direction B (MSB1/MSB2/MSB3)."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ricl_vnext.analysis.paired_stats import exact_mcnemar_binary, paired_bootstrap_ci


def compute_recovery_metrics(
    *,
    run_dir: Path,
    study_id: str,
    cfg: dict[str, Any],
    manifest_hash: str,
    config_hash: str,
    git_commit: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    traces = [
        json.loads(line)
        for line in (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    evals = [
        json.loads(line)
        for line in (run_dir / "eval_results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_map = {(e["task_id"], e["arm"], int(e["repeat"])): e for e in evals}

    prefix_path = run_dir / "prefix_checkpoints.jsonl"
    prefix_rows = (
        [json.loads(line) for line in prefix_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if prefix_path.exists()
        else []
    )
    ledger_path = run_dir / "ledger.jsonl"
    ledger_rows = (
        [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if ledger_path.exists()
        else []
    )

    by_arm_task: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    arms_order: list[str] = []
    all_tasks: set[str] = set()

    for tr in traces:
        tid = tr["task_id"]
        arm = tr["arm"]
        rep = int(tr["repeat"])
        all_tasks.add(tid)
        if arm not in arms_order:
            arms_order.append(arm)
        ev = eval_map.get((tid, arm, rep), {})
        usage = tr.get("usage_actual") or {}
        by_arm_task[arm][tid].append(
            {
                "repeat": rep,
                "y_true": ev.get("Y_true"),
                "y_env": ev.get("Y_env"),
                "tokens": float(usage.get("total_tokens") or 0),
                "tool_calls": float(usage.get("tool_calls") or 0),
                "usd": float(usage.get("usd_cost") or 0.0),
                "asset_audit": (tr.get("extra") or {}).get("asset_audit") or {},
            }
        )

    arm_summaries: dict[str, dict[str, Any]] = {}
    task_level: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for arm in arms_order:
        ys, toks, tools, usds = [], [], [], []
        for tid, rows in sorted(by_arm_task[arm].items()):
            valid = [r for r in rows if r["y_true"] in (0, 1)]
            ym = sum(r["y_true"] for r in valid) / len(valid) if valid else float("nan")
            tm = sum(r["tokens"] for r in rows) / len(rows)
            tlm = sum(r["tool_calls"] for r in rows) / len(rows)
            um = sum(r["usd"] for r in rows) / len(rows)
            if not math.isnan(ym):
                ys.append(ym)
            toks.append(tm)
            tools.append(tlm)
            usds.append(um)
            task_level[arm][tid] = {"y": ym, "tokens": tm, "tools": tlm}
        arm_summaries[arm] = {
            "n_tasks": len(by_arm_task[arm]),
            "recovery_success_rate": round(sum(ys) / len(ys), 4) if ys else None,
            "mean_tokens": round(sum(toks) / len(toks), 1) if toks else None,
            "mean_tool_calls": round(sum(tools) / len(tools), 2) if tools else None,
            "mean_usd": round(sum(usds) / len(usds), 5) if usds else None,
        }

    sorted_tasks = sorted(all_tasks)
    primary: dict[str, Any] = {}
    secondary: dict[str, Any] = {}
    decision: dict[str, Any] = {"status": "INCONCLUSIVE", "threshold": "", "achieved": "", "next_action": ""}

    if study_id == "MSB1":
        # Check heterogeneity & split-half R1/R2 oracle debiased estimate
        best_counts: Counter[str] = Counter()
        best_gains: list[float] = []
        r1_select_r2_eval: list[float] = []
        r1_c_eval: list[float] = []
        for tid in sorted_tasks:
            c_y = task_level.get("B1-C", {}).get(tid, {}).get("y", float("nan"))
            arm_ys = {a: task_level.get(a, {}).get(tid, {}).get("y", -1.0) for a in arms_order}
            best_a = max(arms_order, key=lambda a: (arm_ys[a], -task_level.get(a, {}).get(tid, {}).get("tokens", 1e9)))
            if arm_ys[best_a] > c_y:
                best_counts[best_a] += 1
                best_gains.append(arm_ys[best_a] - c_y)

            # Split-half repeat check on core tasks with >=2 repeats
            has_r2 = all(len(by_arm_task[a].get(tid, [])) >= 2 for a in arms_order)
            if has_r2:
                r1_scores = {a: by_arm_task[a][tid][0]["y_true"] or 0 for a in arms_order}
                sel_a = max(arms_order, key=lambda a: r1_scores[a])
                r1_select_r2_eval.append(float(by_arm_task[sel_a][tid][1]["y_true"] or 0))
                r1_c_eval.append(float(by_arm_task["B1-C"][tid][1]["y_true"] or 0))

        contrasts: dict[str, Any] = {}
        max_gain_pp = 0.0
        max_cost_drop_pct = 0.0
        c_tok_list = [task_level["B1-C"][t]["tokens"] for t in sorted_tasks if t in task_level.get("B1-C", {})]
        for a in arms_order:
            if a == "B1-C":
                continue
            ay = [task_level[a][t]["y"] for t in sorted_tasks if t in task_level[a] and t in task_level.get("B1-C", {})]
            cy = [task_level["B1-C"][t]["y"] for t in sorted_tasks if t in task_level[a] and t in task_level.get("B1-C", {})]
            boot = paired_bootstrap_ci(ay, cy, seed=42)
            contrasts[f"{a}_minus_B1-C"] = boot
            if not math.isnan(boot["diff"]):
                max_gain_pp = max(max_gain_pp, boot["diff"] * 100.0)
            at = [task_level[a][t]["tokens"] for t in sorted_tasks if t in task_level[a] and t in task_level.get("B1-C", {})]
            if c_tok_list and at and sum(c_tok_list) > 0:
                drop_pct = (1.0 - sum(at) / sum(c_tok_list)) * 100.0
                max_cost_drop_pct = max(max_cost_drop_pct, drop_pct)

        debiased_oracle = paired_bootstrap_ci(r1_select_r2_eval, r1_c_eval, seed=42)
        debiased_pp = (debiased_oracle["diff"] * 100.0) if not math.isnan(debiased_oracle["diff"]) else 0.0
        n_trig = len(sorted_tasks)
        n_collect = len(prefix_rows) if prefix_rows else n_trig
        n_distinct_winners = sum(1 for a in arms_order if any(task_level[a].get(t, {}).get("y", 0) > task_level.get("B1-C", {}).get(t, {}).get("y", 0) for t in sorted_tasks))

        primary = {
            "paired_vs_continue": contrasts,
            "debiased_r1_select_r2_eval_vs_C": debiased_oracle,
            "heterogeneity_best_counts": dict(best_counts),
        }
        secondary = {
            "prefix_collected": n_collect,
            "trigger_rate": round(n_trig / max(1, n_collect), 4),
            "n_arms_beating_continue_somewhere": n_distinct_winners,
            "max_cost_drop_pct": round(max_cost_drop_pct, 2),
        }
        passed = n_trig >= 10 and n_distinct_winners >= 2 and (max_gain_pp >= 5.0 or debiased_pp >= 5.0 or max_cost_drop_pct >= 15.0)
        decision = {
            "status": "PASS" if passed else ("INCONCLUSIVE" if n_trig < 15 else "FAIL"),
            "threshold": ">=10 triggers, >=2 distinct beneficial recovery scopes, >=5pp gain or >=15% cost drop",
            "achieved": f"triggers={n_trig}, beneficial_scopes={n_distinct_winners}, max_arm_gain={max_gain_pp:+.2f}pp, debiased_oracle={debiased_pp:+.2f}pp, max_cost_drop={max_cost_drop_pct:.1f}%",
            "next_action": "Eligible for MSB2." if passed else "Stop Direction B.",
        }

    elif study_id == "MSB2" and "B2-Sel" in task_level:
        baselines = [b for b in ("B2-0", "B2-Recent", "B2-Rand", "B2-All") if b in task_level]
        strongest = max(baselines, key=lambda b: arm_summaries[b]["recovery_success_rate"] or 0.0) if baselines else "B2-0"
        sy = [task_level["B2-Sel"][t]["y"] for t in sorted_tasks if t in task_level["B2-Sel"] and t in task_level.get(strongest, {})]
        by = [task_level[strongest][t]["y"] for t in sorted_tasks if t in task_level["B2-Sel"] and t in task_level.get(strongest, {})]
        boot = paired_bootstrap_ci(sy, by, seed=42)
        st = sum(task_level["B2-Sel"][t]["tokens"] for t in sorted_tasks if t in task_level["B2-Sel"])
        bt = sum(task_level[strongest][t]["tokens"] for t in sorted_tasks if t in task_level.get(strongest, {}))
        tok_drop_pct = (1.0 - st / bt) * 100.0 if bt > 0 else 0.0
        sel_audits = [by_arm_task["B2-Sel"][t][0]["asset_audit"] for t in sorted_tasks if t in by_arm_task["B2-Sel"]]
        n_diff_sel = sum(1 for a in sel_audits if a.get("stale", 0) > 0 and a.get("selected", 0) < a.get("available", 0))
        used_total = sum(a.get("actually_used", 0) for a in sel_audits)

        primary = {"strongest_baseline": strongest, "B2_Sel_minus_strongest": boot, "token_drop_pct": round(tok_drop_pct, 2)}
        secondary = {"n_checkpoints_filtered_stale": n_diff_sel, "total_assets_actually_used": used_total}
        gain_pp = (boot["diff"] * 100.0) if not math.isnan(boot["diff"]) else 0.0
        passed = n_diff_sel >= 10 and used_total > 0 and (gain_pp >= 5.0 or (tok_drop_pct >= 15.0 and gain_pp >= -3.0))
        decision = {
            "status": "PASS" if passed else "FAIL",
            "threshold": "B2-Sel vs strongest >= +5pp OR >=15% cost drop (acc >= -3pp), >=10 filtered ckpts",
            "achieved": f"vs {strongest}: {gain_pp:+.2f}pp, tok_drop={tok_drop_pct:.1f}%, filtered_ckpts={n_diff_sel}, used={used_total}",
            "next_action": "Eligible for MSB3." if passed else "Stop Direction B.",
        }

    elif study_id == "MSB3" and "B3-Adaptive" in task_level:
        baselines = [b for b in ("B3-ReAct", "B3-BestFixed", "B3-Rule") if b in task_level]
        strongest = max(baselines, key=lambda b: arm_summaries[b]["recovery_success_rate"] or 0.0) if baselines else "B3-ReAct"
        ay = [task_level["B3-Adaptive"][t]["y"] for t in sorted_tasks if t in task_level["B3-Adaptive"] and t in task_level.get(strongest, {})]
        by = [task_level[strongest][t]["y"] for t in sorted_tasks if t in task_level["B3-Adaptive"] and t in task_level.get(strongest, {})]
        boot = paired_bootstrap_ci(ay, by, seed=42)
        mcn = exact_mcnemar_binary([int(round(x)) for x in ay if not math.isnan(x)], [int(round(y)) for y in by if not math.isnan(y)])
        at = sum(task_level["B3-Adaptive"][t]["tokens"] for t in sorted_tasks if t in task_level["B3-Adaptive"])
        bt = sum(task_level[strongest][t]["tokens"] for t in sorted_tasks if t in task_level.get(strongest, {}))
        tok_drop_pct = (1.0 - at / bt) * 100.0 if bt > 0 else 0.0
        primary = {"strongest_baseline": strongest, "Adaptive_minus_strongest": boot, "mcnemar": mcn, "token_drop_pct": round(tok_drop_pct, 2)}
        gain_pp = (boot["diff"] * 100.0) if not math.isnan(boot["diff"]) else 0.0
        passed = gain_pp >= 5.0 or (tok_drop_pct >= 15.0 and gain_pp >= -2.0)
        decision = {
            "status": "PASS" if passed else "FAIL",
            "threshold": "Adaptive vs strongest >= +5pp OR >=15% cost drop",
            "achieved": f"vs {strongest}: {gain_pp:+.2f}pp, tok_drop={tok_drop_pct:.1f}%",
            "next_action": "Direction B GO." if passed else "Archive Direction B.",
        }

    costs = {
        "llm_calls": sum(1 for r in ledger_rows if r.get("kind") == "llm"),
        "retries": sum(1 for r in ledger_rows if r.get("is_retry")),
        "tool_calls": sum(1 for r in ledger_rows if r.get("kind") == "tool"),
        "total_tokens": sum(int(r.get("total_tokens") or 0) for r in ledger_rows if not r.get("usage_unknown")),
        "total_usd": round(sum(float(r.get("usd_cost") or 0.0) for r in ledger_rows if not r.get("usage_unknown")), 5),
        "any_usage_unknown": any(bool(r.get("usage_unknown")) for r in ledger_rows),
    }

    metrics = {
        "study_id": study_id,
        "meta": {
            "run_id": run_dir.name,
            "git_commit": git_commit,
            "config_hash": config_hash,
            "manifest_hash": manifest_hash,
            "hypothesis": "Recovery scope heterogeneity & provenance-gated asset reuse improve post-failure recovery.",
            "estimand": "paired post-checkpoint Y_true difference and token cost reduction",
            "unit": "independent coding checkpoint / task",
            "environment": "PyWorkspaceEnv (BigCodeBench-Hard + BigCodeBench, isolated hidden tests)",
            "model": cfg.get("model", "glm-5.3-flash"),
            "gateway": "tokenrhythm.studio",
            "split": cfg.get(study_id.lower(), {}).get("split", "B_pilot_dev"),
            "arms_desc": ", ".join(arms_order),
            "budget_cap": cfg.get(study_id.lower(), {}),
            "limitations": "Python workspace recovery only (ALFWorld/SWE-bench Docker blocked on host).",
            "repro_cmd": f"uv run python scripts/run_vnext_ms.py analyze --run-id {run_dir.name} --offline",
        },
        "counts": {
            "sampled": len(prefix_rows) if prefix_rows else len(all_tasks),
            "started": len(prefix_rows) if prefix_rows else len(all_tasks),
            "evaluable": len(all_tasks),
            "triggered": len(all_tasks),
            "independent_clusters": len({tr.get("task_family") for tr in traces}),
        },
        "arms": arm_summaries,
        "primary_paired": primary,
        "secondary": secondary,
        "costs": costs,
    }
    return metrics, decision
