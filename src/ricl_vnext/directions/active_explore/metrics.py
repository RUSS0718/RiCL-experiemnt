"""Offline metrics & gate decision for Direction C (MSC1/MSC2/MSC3)."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from ricl_vnext.analysis.paired_stats import paired_bootstrap_ci


def compute_active_explore_metrics(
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

    pool_path = run_dir / "candidate_pools.jsonl"
    pool_rows = (
        [json.loads(line) for line in pool_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if pool_path.exists()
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
        extra = tr.get("extra") or {}
        by_arm_task[arm][tid].append(
            {
                "y_true": ev.get("Y_true"),
                "tokens": float(usage.get("total_tokens") or 0),
                "tool_calls": float(usage.get("tool_calls") or 0),
                "invalid_attempts": float(usage.get("invalid_attempts") or 0),
                "usd": float(usage.get("usd_cost") or 0.0),
                "action_family": str(tr.get("action_or_share_id") or ""),
                "probe_bin": str(extra.get("probe_bin") or ""),
            }
        )

    arm_summaries: dict[str, dict[str, Any]] = {}
    task_level: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for arm in arms_order:
        ys, toks, invs, usds = [], [], [], []
        for tid, rows in sorted(by_arm_task[arm].items()):
            valid = [r for r in rows if r["y_true"] in (0, 1)]
            ym = sum(r["y_true"] for r in valid) / len(valid) if valid else float("nan")
            tm = sum(r["tokens"] for r in rows) / len(rows)
            im = sum(r["invalid_attempts"] for r in rows) / len(rows)
            um = sum(r["usd"] for r in rows) / len(rows)
            if not math.isnan(ym):
                ys.append(ym)
            toks.append(tm)
            invs.append(im)
            usds.append(um)
            task_level[arm][tid] = {
                "y": ym,
                "tokens": tm,
                "invalid": im,
                "action_family": rows[0]["action_family"],
                "probe_bin": rows[0]["probe_bin"],
            }
        arm_summaries[arm] = {
            "n_tasks": len(by_arm_task[arm]),
            "success_rate": round(sum(ys) / len(ys), 4) if ys else None,
            "mean_tokens": round(sum(toks) / len(toks), 1) if toks else None,
            "mean_invalid_attempts": round(sum(invs) / len(invs), 3) if invs else None,
            "mean_usd": round(sum(usds) / len(usds), 5) if usds else None,
        }

    sorted_tasks = sorted(all_tasks)
    primary: dict[str, Any] = {}
    secondary: dict[str, Any] = {}
    decision: dict[str, Any] = {"status": "INCONCLUSIVE", "threshold": "", "achieved": "", "next_action": ""}

    if study_id == "MSC1" and "C1-Probe" in task_level and "C1-Direct" in task_level:
        py = [task_level["C1-Probe"][t]["y"] for t in sorted_tasks if t in task_level["C1-Probe"] and t in task_level["C1-Direct"]]
        dy = [task_level["C1-Direct"][t]["y"] for t in sorted_tasks if t in task_level["C1-Probe"] and t in task_level["C1-Direct"]]
        my = [task_level["C1-Masked"][t]["y"] for t in sorted_tasks if t in task_level["C1-Probe"] and t in task_level.get("C1-Masked", {})]
        py_m = [task_level["C1-Probe"][t]["y"] for t in sorted_tasks if t in task_level["C1-Probe"] and t in task_level.get("C1-Masked", {})]

        boot_pd = paired_bootstrap_ci(py, dy, seed=42)
        boot_pm = paired_bootstrap_ci(py_m, my, seed=42)
        pi_inv = [task_level["C1-Probe"][t]["invalid"] for t in sorted_tasks if t in task_level["C1-Probe"] and t in task_level["C1-Direct"]]
        di_inv = [task_level["C1-Direct"][t]["invalid"] for t in sorted_tasks if t in task_level["C1-Probe"] and t in task_level["C1-Direct"]]
        inv_drop_pct = (1.0 - sum(pi_inv) / sum(di_inv)) * 100.0 if sum(di_inv) > 0 else 0.0

        # Action change rate vs Direct and vs Masked
        chg_vs_direct = sum(
            1
            for t in sorted_tasks
            if t in task_level["C1-Probe"]
            and t in task_level["C1-Direct"]
            and task_level["C1-Probe"][t]["action_family"] != task_level["C1-Direct"][t]["action_family"]
        )
        chg_vs_masked = sum(
            1
            for t in sorted_tasks
            if t in task_level["C1-Probe"]
            and t in task_level.get("C1-Masked", {})
            and task_level["C1-Probe"][t]["action_family"] != task_level["C1-Masked"][t]["action_family"]
        )
        n_trig = sum(1 for p in pool_rows if p.get("triggered")) if pool_rows else len(sorted_tasks)
        n_valid = sum(1 for p in pool_rows if p.get("pool_valid")) if pool_rows else len(sorted_tasks)
        valid_rate = n_valid / max(1, n_trig)
        unk_rate = sum(
            1 for t in sorted_tasks if task_level["C1-Probe"].get(t, {}).get("probe_bin") == "unknown"
        ) / max(1, len(sorted_tasks))

        primary = {
            "Y_probe_minus_Y_direct": boot_pd,
            "Y_probe_minus_Y_masked": boot_pm,
            "invalid_attempt_drop_pct": round(inv_drop_pct, 2),
        }
        secondary = {
            "triggered_count": n_trig,
            "valid_discriminative_pool_count": n_valid,
            "valid_pool_rate": round(valid_rate, 4),
            "action_change_vs_direct_rate": round(chg_vs_direct / max(1, len(sorted_tasks)), 4),
            "action_change_vs_masked_rate": round(chg_vs_masked / max(1, len(sorted_tasks)), 4),
            "probe_unknown_rate": round(unk_rate, 4),
        }
        pd_pp = (boot_pd["diff"] * 100.0) if not math.isnan(boot_pd["diff"]) else 0.0
        pm_pp = (boot_pm["diff"] * 100.0) if not math.isnan(boot_pm["diff"]) else 0.0
        passed = valid_rate >= 0.30 and len(sorted_tasks) >= 10 and (chg_vs_direct > 0) and (pd_pp >= 5.0 or inv_drop_pct >= 15.0)
        decision = {
            "status": "PASS" if passed else ("INCONCLUSIVE" if len(sorted_tasks) < 12 else "FAIL"),
            "threshold": "valid_rate >= 30%, N >= 10, action change > 0, Y_probe-Y_direct >= +5pp OR invalid drop >= 15%",
            "achieved": f"valid_rate={valid_rate:.2f}, N={len(sorted_tasks)}, P-D={pd_pp:+.2f}pp, P-M={pm_pp:+.2f}pp, inv_drop={inv_drop_pct:.1f}%, act_chg={chg_vs_direct}/{len(sorted_tasks)}",
            "next_action": "Eligible for MSC2." if passed else "Stop Direction C.",
        }

    elif study_id == "MSC2" and "C2-IG" in task_level:
        baselines = [b for b in ("C2-Greedy", "C2-Rand", "C2-ReAct", "C2-Direct") if b in task_level]
        strongest = max(baselines, key=lambda b: arm_summaries[b]["success_rate"] or 0.0) if baselines else "C2-Greedy"
        iy = [task_level["C2-IG"][t]["y"] for t in sorted_tasks if t in task_level["C2-IG"] and t in task_level.get(strongest, {})]
        by = [task_level[strongest][t]["y"] for t in sorted_tasks if t in task_level["C2-IG"] and t in task_level.get(strongest, {})]
        boot_is = paired_bootstrap_ci(iy, by, seed=42)
        gy = [task_level["C2-Greedy"][t]["y"] for t in sorted_tasks if t in task_level["C2-IG"] and t in task_level.get("C2-Greedy", {})]
        iy_g = [task_level["C2-IG"][t]["y"] for t in sorted_tasks if t in task_level["C2-IG"] and t in task_level.get("C2-Greedy", {})]
        boot_ig = paired_bootstrap_ci(iy_g, gy, seed=42)
        it = sum(task_level["C2-IG"][t]["tokens"] for t in sorted_tasks if t in task_level["C2-IG"])
        bt = sum(task_level[strongest][t]["tokens"] for t in sorted_tasks if t in task_level.get(strongest, {}))
        tok_drop_pct = (1.0 - it / bt) * 100.0 if bt > 0 else 0.0
        primary = {"strongest_baseline": strongest, "IG_minus_strongest": boot_is, "IG_minus_Greedy": boot_ig, "token_drop_pct": round(tok_drop_pct, 2)}
        gain_pp = (boot_is["diff"] * 100.0) if not math.isnan(boot_is["diff"]) else 0.0
        passed = gain_pp >= 5.0 or (tok_drop_pct >= 15.0 and gain_pp >= -3.0)
        decision = {
            "status": "PASS" if passed else "FAIL",
            "threshold": "IG vs strongest >= +5pp OR >=15% cost drop (acc >= -3pp)",
            "achieved": f"vs {strongest}: {gain_pp:+.2f}pp, tok_drop={tok_drop_pct:.1f}%",
            "next_action": "Eligible for MSC3." if passed else "Stop Direction C.",
        }

    elif study_id == "MSC3" and "C3-IGAdaptive" in task_level:
        baselines = [b for b in ("C3-StrongBaseline", "C3-Fixed1Probe", "C3-HypEntropy") if b in task_level]
        strongest = max(baselines, key=lambda b: arm_summaries[b]["success_rate"] or 0.0) if baselines else "C3-StrongBaseline"
        ay = [task_level["C3-IGAdaptive"][t]["y"] for t in sorted_tasks if t in task_level["C3-IGAdaptive"] and t in task_level.get(strongest, {})]
        by = [task_level[strongest][t]["y"] for t in sorted_tasks if t in task_level["C3-IGAdaptive"] and t in task_level.get(strongest, {})]
        boot = paired_bootstrap_ci(ay, by, seed=42)
        primary = {"strongest_baseline": strongest, "IGAdaptive_minus_strongest": boot}
        gain_pp = (boot["diff"] * 100.0) if not math.isnan(boot["diff"]) else 0.0
        passed = gain_pp >= 3.0
        decision = {
            "status": "PASS" if passed else "FAIL",
            "threshold": "IGAdaptive vs strongest >= +3pp on fresh dev_recheck",
            "achieved": f"vs {strongest}: {gain_pp:+.2f}pp",
            "next_action": "Direction C GO." if passed else "Archive Direction C.",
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
            "hypothesis": "Discriminative read-only probes alter committed action families and outperform blind commits.",
            "estimand": "paired post-probe Y_true difference and action-family switch rate",
            "unit": "independent coding checkpoint / task",
            "environment": "PyWorkspaceEnv (BigCodeBench-Hard + BigCodeBench, isolated hidden tests)",
            "model": cfg.get("model", "glm-5.3-flash"),
            "gateway": "tokenrhythm.studio",
            "split": cfg.get(study_id.lower(), {}).get("split", "C_pilot_dev"),
            "arms_desc": ", ".join(arms_order),
            "budget_cap": cfg.get(study_id.lower(), {}),
            "limitations": "Read-only Python probes only; masked arm is mechanistic control.",
            "repro_cmd": f"uv run python scripts/run_vnext_ms.py analyze --run-id {run_dir.name} --offline",
        },
        "counts": {
            "sampled": len(pool_rows) if pool_rows else len(all_tasks),
            "started": len(pool_rows) if pool_rows else len(all_tasks),
            "evaluable": len(all_tasks),
            "triggered": sum(1 for p in pool_rows if p.get("triggered")) if pool_rows else len(all_tasks),
            "independent_clusters": len({tr.get("task_family") for tr in traces}),
        },
        "arms": arm_summaries,
        "primary_paired": primary,
        "secondary": secondary,
        "costs": costs,
    }
    return metrics, decision
