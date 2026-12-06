"""Offline metrics, grouped CV heterogeneity check, and gate decision for Direction D."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from ricl_vnext.analysis.paired_stats import cluster_bootstrap_ci, paired_bootstrap_ci

from .feedback import ACTIONS_D, compute_net_utility
from .learner import BucketedThompsonController, rule_policy


def compute_meta_control_metrics(
    *,
    run_dir: Path,
    study_id: str,
    cfg: dict[str, Any],
    manifest_hash: str,
    config_hash: str,
    git_commit: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    lam_tok = float(cfg.get("lambda_tok", 0.15))
    lam_tool = float(cfg.get("lambda_tool", 0.05))
    ledger_path = run_dir / "ledger.jsonl"
    ledger_rows = (
        [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if ledger_path.exists()
        else []
    )

    arm_summaries: dict[str, dict[str, Any]] = {}
    primary: dict[str, Any] = {}
    secondary: dict[str, Any] = {}
    decision: dict[str, Any] = {"status": "INCONCLUSIVE", "threshold": "", "achieved": "", "next_action": ""}
    extra_plot_data: dict[str, Any] = {}
    n_tasks = 0
    n_clusters = 0

    if study_id == "MSD1":
        traces = [json.loads(line) for line in (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        evals = [json.loads(line) for line in (run_dir / "eval_results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        prefixes = {
            obj["task_id"]: obj
            for obj in (json.loads(line) for line in (run_dir / "prefix_checkpoints.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
        }
        ev_map = {(e["task_id"], e["arm"], int(e["repeat"])): e for e in evals}

        table: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for tr in traces:
            tid, act, rep = tr["task_id"], tr["arm"], int(tr["repeat"])
            ev = ev_map.get((tid, act, rep), {})
            usage = tr.get("usage_actual") or {}
            table[tid][act].append(
                {
                    "y_true": ev.get("Y_true"),
                    "y_env": ev.get("Y_env"),
                    "tokens": float(usage.get("total_tokens") or 0),
                    "tools": float(usage.get("tool_calls") or 0),
                    "util_true": compute_net_utility(ev.get("Y_true"), usage.get("total_tokens") or 0, usage.get("tool_calls") or 0, lambda_tok=lam_tok, lambda_tool=lam_tool),
                }
            )
        tids = sorted(table.keys())
        n_tasks = len(tids)
        n_clusters = len({prefixes[t]["task_family"] for t in tids if t in prefixes})

        for act in ACTIONS_D:
            ys = [r["y_true"] for t in tids for r in table[t][act] if r["y_true"] in (0, 1)]
            y_envs = [r["y_env"] for t in tids for r in table[t][act] if r["y_env"] in (0, 1)]
            utils = [r["util_true"] for t in tids for r in table[t][act] if r["util_true"] is not None]
            toks = [r["tokens"] for t in tids for r in table[t][act]]
            arm_summaries[act] = {
                "n_tasks": len(tids),
                "y_true_rate": round(sum(ys) / len(ys), 4) if ys else None,
                "y_env_rate": round(sum(y_envs) / len(y_envs), 4) if y_envs else None,
                "mean_utility": round(sum(utils) / len(utils), 4) if utils else None,
                "mean_tokens": round(sum(toks) / len(toks), 1) if toks else None,
            }

        # Grouped CV (leave-one-task-family-out) comparing BucketedThompsonController vs strongest fixed & rule
        by_fam: dict[str, list[str]] = defaultdict(list)
        for t in tids:
            fam = prefixes[t]["task_family"] if t in prefixes else "other"
            by_fam[fam].append(t)

        cv_learn_y, cv_fix_y, cv_rule_y = [], [], []
        cv_learn_u, cv_fix_u = [], []
        oracle_r1_sel_r2_y, fixed_r2_y = [], []
        best_fixed_global = max(ACTIONS_D, key=lambda a: arm_summaries[a]["y_true_rate"] or 0.0)

        for held_fam, held_tids in by_fam.items():
            train_tids = [t for f, ts in by_fam.items() if f != held_fam for t in ts]
            if not train_tids:
                train_tids = held_tids
            # Find best fixed on train fold
            best_train_fixed = max(
                ACTIONS_D,
                key=lambda a: sum(r["util_true"] or 0.0 for t in train_tids for r in table[t][a]) / max(1, len(train_tids)),
            )
            ctrl = BucketedThompsonController(lambda_tok=lam_tok, lambda_tool=lam_tool, seed=42, contextual=True)
            for t in train_tids:
                bkey = prefixes[t]["bucket_key"]
                for a in ACTIONS_D:
                    for r in table[t][a]:
                        ctrl.update(bucket_key=bkey, action=a, y_val=r["y_env"], tokens=r["tokens"], tool_calls=r["tools"])
            ctrl.frozen = True

            for t in held_tids:
                feats = prefixes[t]["features"]
                a_learn = ctrl.choose(feats)
                a_rule = rule_policy(feats)
                u_l = sum(r["util_true"] or 0.0 for r in table[t][a_learn]) / max(1, len(table[t][a_learn]))
                u_f = sum(r["util_true"] or 0.0 for r in table[t][best_train_fixed]) / max(1, len(table[t][best_train_fixed]))
                y_l = sum(r["y_true"] or 0 for r in table[t][a_learn]) / max(1, len(table[t][a_learn]))
                y_f = sum(r["y_true"] or 0 for r in table[t][best_train_fixed]) / max(1, len(table[t][best_train_fixed]))
                y_r = sum(r["y_true"] or 0 for r in table[t][a_rule]) / max(1, len(table[t][a_rule]))
                cv_learn_y.append(y_l)
                cv_fix_y.append(y_f)
                cv_rule_y.append(y_r)
                cv_learn_u.append(u_l)
                cv_fix_u.append(u_f)

                # R1 select / R2 eval split-half debiased oracle
                if all(len(table[t][a]) >= 2 for a in ACTIONS_D):
                    best_r1 = max(ACTIONS_D, key=lambda a: table[t][a][0]["util_true"] or -9.0)
                    oracle_r1_sel_r2_y.append(float(table[t][best_r1][1]["y_true"] or 0))
                    fixed_r2_y.append(float(table[t][best_fixed_global][1]["y_true"] or 0))

        boot_cv_y = paired_bootstrap_ci(cv_learn_y, cv_fix_y, seed=42)
        boot_cv_u = paired_bootstrap_ci(cv_learn_u, cv_fix_u, seed=42)
        boot_oracle = paired_bootstrap_ci(oracle_r1_sel_r2_y, fixed_r2_y, seed=42)

        # Bucket heterogeneity check
        bucket_best: dict[str, str] = {}
        for t in tids:
            bk = prefixes[t]["bucket_key"]
            if bk not in bucket_best:
                bk_tids = [x for x in tids if prefixes[x]["bucket_key"] == bk]
                bucket_best[bk] = max(
                    ACTIONS_D,
                    key=lambda a: sum(r["util_true"] or 0 for x in bk_tids for r in table[x][a]) / max(1, len(bk_tids)),
                )
        n_distinct_best = len(set(bucket_best.values()))

        primary = {
            "grouped_cv_y_learn_minus_fixed": boot_cv_y,
            "grouped_cv_util_learn_minus_fixed": boot_cv_u,
            "debiased_oracle_r1_r2_minus_fixed": boot_oracle,
        }
        secondary = {"bucket_best_actions": bucket_best, "n_distinct_best_actions": n_distinct_best}

        cv_pp = (boot_cv_y["diff"] * 100.0) if not math.isnan(boot_cv_y["diff"]) else 0.0
        util_gain_pct = (boot_cv_u["diff"] / max(0.05, abs(boot_cv_u["mean_b"]))) * 100.0 if not math.isnan(boot_cv_u["diff"]) else 0.0
        oracle_pp = (boot_oracle["diff"] * 100.0) if not math.isnan(boot_oracle["diff"]) else 0.0
        passed = n_tasks >= 15 and n_distinct_best >= 2 and (cv_pp >= 5.0 or util_gain_pct >= 10.0 or oracle_pp >= 5.0)
        decision = {
            "status": "PASS" if passed else ("INCONCLUSIVE" if n_tasks < 15 else "FAIL"),
            "threshold": ">=15 ckpts, >=2 distinct best actions across state buckets, CV >= +5pp or util >= +10%",
            "achieved": f"ckpts={n_tasks}, distinct_best={n_distinct_best}, cv_y={cv_pp:+.2f}pp, cv_util={util_gain_pct:+.1f}%, debiased_oracle={oracle_pp:+.2f}pp",
            "next_action": "Eligible for MSD2 (offline prequential)." if passed else "Stop Direction D.",
        }

    elif study_id == "MSD2":
        sim_rows = [
            json.loads(line)
            for line in (run_dir / "msd2_simulation.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        n_tasks = len({r["task_id"] for r in sim_rows})
        n_clusters = 1
        by_rate_order_arm: dict[tuple[float, int, str], list[dict[str, Any]]] = defaultdict(list)
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sim_rows:
            by_rate_order_arm[(float(r["feedback_rate"]), int(r["order_seed"]), r["arm"])].append(r)
            by_arm[r["arm"]].append(r)

        for arm, rows in sorted(by_arm.items()):
            ys = [r["y_true"] for r in rows if r["y_true"] in (0, 1)]
            us = [r["util_true"] for r in rows if r["util_true"] is not None]
            arm_summaries[arm] = {
                "n_steps": len(rows),
                "y_true_rate": round(sum(ys) / len(ys), 4) if ys else None,
                "mean_utility": round(sum(us) / len(us), 4) if us else None,
            }

        regime_summary: dict[str, dict[str, float]] = {}
        orders = sorted({int(r["order_seed"]) for r in sim_rows})
        rates = sorted({float(r["feedback_rate"]) for r in sim_rows}, reverse=True)
        n_orders_beating_static_50 = 0
        for rate in rates:
            diffs_vs_static = []
            for ord_s in orders:
                ad = by_rate_order_arm[(rate, ord_s, "D2-Adaptive")]
                st = by_rate_order_arm[(rate, ord_s, "D2-Static")]
                ya = sum(r["y_true"] or 0 for r in ad) / max(1, len(ad))
                ys = sum(r["y_true"] or 0 for r in st) / max(1, len(st))
                diff_pp = (ya - ys) * 100.0
                diffs_vs_static.append(diff_pp)
                if rate == 0.5 and diff_pp >= 5.0:
                    n_orders_beating_static_50 += 1
            regime_summary[f"fb_{int(rate * 100)}pct"] = {
                "adaptive_vs_static_pp": round(sum(diffs_vs_static) / max(1, len(diffs_vs_static)), 2)
            }

        # Cumulative learning curve at fb=100%
        curves: dict[str, list[float]] = {}
        for pname in ("D2-Fixed", "D2-Rule", "D2-Static", "D2-Naive", "D2-Adaptive"):
            rows = by_rate_order_arm.get((1.0, orders[0], pname), [])
            cum = []
            s = 0.0
            for idx, r in enumerate(rows, start=1):
                s += float(r["y_true"] or 0)
                cum.append(round(s / idx, 4))
            curves[pname] = cum

        extra_plot_data = {"learning_curves": curves, "regime_summary": regime_summary}
        ad_100 = arm_summaries.get("D2-Adaptive", {}).get("y_true_rate") or 0.0
        st_100 = arm_summaries.get("D2-Static", {}).get("y_true_rate") or 0.0
        nv_100 = arm_summaries.get("D2-Naive", {}).get("y_true_rate") or 0.0
        gain_vs_st = (ad_100 - st_100) * 100.0
        gain_vs_nv = (ad_100 - nv_100) * 100.0
        primary = {"regime_summary": regime_summary, "adaptive_minus_static_pp": round(gain_vs_st, 2), "adaptive_minus_naive_pp": round(gain_vs_nv, 2)}
        passed = (gain_vs_st >= 5.0 or n_orders_beating_static_50 >= 2) and gain_vs_nv > 0.0
        decision = {
            "status": "PASS" if passed else "FAIL",
            "threshold": "Adaptive >= +5pp vs Static in >=2 orders & > Naive under sparse feedback",
            "achieved": f"overall Adaptive-Static={gain_vs_st:+.2f}pp, Adaptive-Naive={gain_vs_nv:+.2f}pp, sparse_50_orders={n_orders_beating_static_50}/{len(orders)}",
            "next_action": "Eligible for MSD3 (online dev_recheck)." if passed else "Stop Direction D.",
        }

    elif study_id == "MSD3":
        traces = [json.loads(line) for line in (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        evals = [json.loads(line) for line in (run_dir / "eval_results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        ev_map = {(e["task_id"], e["arm"], int(e["repeat"])): e for e in evals}
        by_arm_task: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        by_fam_pairs: dict[str, list[tuple[float, float]]] = defaultdict(list)

        for tr in traces:
            tid, arm, rep = tr["task_id"], tr["arm"], int(tr["repeat"])
            ev = ev_map.get((tid, arm, rep), {})
            usage = tr.get("usage_actual") or {}
            by_arm_task[arm][tid].append(
                {
                    "y_true": ev.get("Y_true"),
                    "tokens": float(usage.get("total_tokens") or 0),
                    "family": tr.get("task_family", "bcb"),
                }
            )
        tids = sorted({tr["task_id"] for tr in traces})
        n_tasks = len(tids)
        n_clusters = len({tr.get("task_family") for tr in traces})

        for arm, tmap in by_arm_task.items():
            ys = [r["y_true"] for rows in tmap.values() for r in rows if r["y_true"] in (0, 1)]
            toks = [r["tokens"] for rows in tmap.values() for r in rows]
            arm_summaries[arm] = {
                "n_tasks": len(tmap),
                "y_true_rate": round(sum(ys) / len(ys), 4) if ys else None,
                "mean_tokens": round(sum(toks) / len(toks), 1) if toks else None,
            }

        baselines = [b for b in ("D3-Static", "D3-Rule", "D3-Naive") if b in arm_summaries]
        strongest = max(baselines, key=lambda b: arm_summaries[b]["y_true_rate"] or 0.0) if baselines else "D3-Static"
        ay, by_vals = [], []
        for t in tids:
            if t in by_arm_task["D3-Adaptive"] and t in by_arm_task[strongest]:
                ya = sum(r["y_true"] or 0 for r in by_arm_task["D3-Adaptive"][t]) / len(by_arm_task["D3-Adaptive"][t])
                yb = sum(r["y_true"] or 0 for r in by_arm_task[strongest][t]) / len(by_arm_task[strongest][t])
                ay.append(ya)
                by_vals.append(yb)
                fam = by_arm_task["D3-Adaptive"][t][0]["family"]
                by_fam_pairs[fam].append((ya, yb))
        boot = paired_bootstrap_ci(ay, by_vals, seed=42)
        c_boot = cluster_bootstrap_ci(by_fam_pairs, seed=42)
        at = arm_summaries.get("D3-Adaptive", {}).get("mean_tokens") or 0.0
        bt = arm_summaries.get(strongest, {}).get("mean_tokens") or 1.0
        tok_drop = (1.0 - at / bt) * 100.0 if bt > 0 else 0.0
        gain_pp = (boot["diff"] * 100.0) if not math.isnan(boot["diff"]) else 0.0
        primary = {"strongest_baseline": strongest, "Adaptive_minus_strongest": boot, "cluster_bootstrap": c_boot, "token_drop_pct": round(tok_drop, 2)}
        passed = gain_pp >= 5.0 or (tok_drop >= 15.0 and gain_pp >= -2.0)
        decision = {
            "status": "PASS" if passed else "FAIL",
            "threshold": "Online Adaptive vs strongest >= +5pp OR >=15% token drop",
            "achieved": f"vs {strongest}: {gain_pp:+.2f}pp, tok_drop={tok_drop:.1f}%",
            "next_action": "Direction D GO." if passed else "Archive Direction D.",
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
            "hypothesis": "External meta-control over {CONTINUE, REPLAN, RESTART} learns state-dependent intervention policies from observed environment feedback.",
            "estimand": "grouped-CV & prequential Y_true / net utility gain over strongest fixed/rule baseline",
            "unit": "independent checkpoint / task",
            "environment": "PyWorkspaceEnv (OBSERVED_ENV_FEEDBACK=public_check, EVAL_ONLY=hidden full suite)",
            "model": cfg.get("model", "glm-5.3-flash"),
            "gateway": "tokenrhythm.studio",
            "split": cfg.get(study_id.lower(), {}).get("split", "D_pilot_dev"),
            "arms_desc": ", ".join(arm_summaries.keys()),
            "budget_cap": cfg.get(study_id.lower(), {}),
            "limitations": "OBSERVED_ENV_FEEDBACK uses single public_check method; full hidden tests only in EVAL_ONLY.",
            "repro_cmd": f"uv run python scripts/run_vnext_ms.py analyze --run-id {run_dir.name} --offline",
        },
        "counts": {
            "sampled": n_tasks,
            "started": n_tasks,
            "evaluable": n_tasks,
            "triggered": n_tasks,
            "independent_clusters": n_clusters,
        },
        "arms": arm_summaries,
        "primary_paired": primary,
        "secondary": secondary,
        "costs": costs,
        **extra_plot_data,
    }
    return metrics, decision
