"""Offline metrics & gate decision for Direction A (MSA1/MSA2/MSA3)."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ricl_vnext.analysis.paired_stats import exact_mcnemar_binary, paired_bootstrap_ci
from ricl_vnext.eval_isolated.math_evaluator import cluster_wrong_answers


def _entropy(labels: list[str]) -> float:
    if not labels:
        return 0.0
    counts = Counter(labels)
    total = len(labels)
    ent = 0.0
    for c in counts.values():
        p = c / total
        ent -= p * math.log2(p)
    return ent


def compute_sharing_metrics(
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
        per_agent = ev.get("per_agent") or []

        # Equivalence-aware clustering of wrong answers within this episode
        wrong_raw = [
            pa.get("extracted")
            for pa in per_agent
            if pa.get("y_true") == 0 and pa.get("extracted")
        ]
        wrong_clusters = [c for c in cluster_wrong_answers(wrong_raw) if c is not None]
        wc_counts = Counter(wrong_clusters)
        max_wc = max(wc_counts.values()) if wc_counts else 0
        same_wrong_2 = 1 if max_wc >= 2 else 0
        same_wrong_3 = 1 if max_wc >= 3 else 0
        n_valid_agents = sum(1 for pa in per_agent if pa.get("y_true") in (0, 1))
        n_correct = sum(1 for pa in per_agent if pa.get("y_true") == 1)
        all_wrong = 1 if (n_valid_agents >= 2 and n_correct == 0) else 0
        pass_at_k = 1 if n_correct >= 1 else 0

        # Donor following check (post-hoc descriptive, P0-8: separate abstained empty from wrong)
        donor_prop = str((tr.get("extra") or {}).get("donor_proposed_posthoc") or "").strip()
        donor_y_raw = (tr.get("extra") or {}).get("donor_y_true_posthoc")
        if not donor_prop:
            donor_status = "abstained_empty"
            donor_y: int | None = None
        elif donor_y_raw == 1:
            donor_status = "correct"
            donor_y = 1
        elif donor_y_raw == 0:
            donor_status = "wrong_proposed"
            donor_y = 0
        else:
            donor_status = "eval_unknown"
            donor_y = None

        followed = 0
        if donor_prop and per_agent:
            from ricl_vnext.eval_isolated.math_evaluator import vnext_answers_equivalent

            for pa in per_agent:
                ext = pa.get("extracted")
                if ext and vnext_answers_equivalent(ext, donor_prop) is True:
                    followed += 1
        follow_rate = followed / len(per_agent) if per_agent else float("nan")

        row_info = {
            "rep": rep,
            "y_agg": ev.get("Y_true"),
            "single_acc": n_correct / len(per_agent) if per_agent else float("nan"),
            "same_wrong": same_wrong_2,
            "same_wrong_3": same_wrong_3,
            "all_wrong": all_wrong,
            "pass_at_k": pass_at_k,
            "wrong_entropy": _entropy(wrong_clusters),
            "follow_rate": follow_rate,
            "donor_y_posthoc": donor_y,
            "donor_status": donor_status,
            "tokens": float((tr.get("usage_actual") or {}).get("total_tokens") or 0),
            "usd": float((tr.get("usage_actual") or {}).get("usd_cost") or 0.0),
            "evaluable": ev.get("Y_true") in (0, 1),
        }
        by_arm_task[arm][tid].append(row_info)

    # Task-level aggregation (average over repeats per task)
    arm_summaries: dict[str, dict[str, Any]] = {}
    task_level: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for arm in arms_order:
        tmap = by_arm_task[arm]
        y_vals, sw_vals, sw3_vals, aw_vals, pk_vals, sa_vals, ent_vals, tok_vals, usd_vals = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        cov_ok = 0
        for tid, rows in sorted(tmap.items()):
            eval_rows = [r for r in rows if r["evaluable"]]
            if eval_rows:
                cov_ok += 1
                ym = sum(r["y_agg"] for r in eval_rows) / len(eval_rows)
                y_vals.append(ym)
            else:
                ym = float("nan")
            swm = sum(r["same_wrong"] for r in rows) / len(rows)
            sw3m = sum(r["same_wrong_3"] for r in rows) / len(rows)
            awm = sum(r["all_wrong"] for r in rows) / len(rows)
            pkm = sum(r["pass_at_k"] for r in rows) / len(rows)
            sam = sum(r["single_acc"] for r in rows if not math.isnan(r["single_acc"])) / max(
                1, sum(1 for r in rows if not math.isnan(r["single_acc"]))
            )
            entm = sum(r["wrong_entropy"] for r in rows) / len(rows)
            tokm = sum(r["tokens"] for r in rows) / len(rows)
            usdm = sum(r["usd"] for r in rows) / len(rows)

            sw_vals.append(swm)
            sw3_vals.append(sw3m)
            aw_vals.append(awm)
            pk_vals.append(pkm)
            sa_vals.append(sam)
            ent_vals.append(entm)
            tok_vals.append(tokm)
            usd_vals.append(usdm)
            r0_row = min(rows, key=lambda x: x["rep"])
            task_level[arm][tid] = {
                "y_agg": ym,
                "same_wrong": swm,
                "same_wrong_r0": r0_row["same_wrong"],
                "all_wrong": awm,
                "tokens": tokm,
                "donor_y_posthoc": r0_row["donor_y_posthoc"] if r0_row["donor_y_posthoc"] is not None else -1,
                "donor_status": r0_row["donor_status"],
            }

        n_t = len(tmap)
        arm_summaries[arm] = {
            "n_tasks": n_t,
            "coverage": round(cov_ok / max(1, len(all_tasks)), 4),
            "agg_accuracy": round(sum(y_vals) / len(y_vals), 4) if y_vals else None,
            "single_agent_acc": round(sum(sa_vals) / len(sa_vals), 4) if sa_vals else None,
            "same_wrong_rate": round(sum(sw_vals) / len(sw_vals), 4) if sw_vals else None,
            "same_wrong_3of3_rate": round(sum(sw3_vals) / len(sw3_vals), 4) if sw3_vals else None,
            "all_wrong_rate": round(sum(aw_vals) / len(aw_vals), 4) if aw_vals else None,
            "pass_at_k": round(sum(pk_vals) / len(pk_vals), 4) if pk_vals else None,
            "wrong_entropy": round(sum(ent_vals) / len(ent_vals), 4) if ent_vals else None,
            "mean_tokens": round(sum(tok_vals) / len(tok_vals), 1) if tok_vals else None,
            "mean_usd": round(sum(usd_vals) / len(usd_vals), 5) if usd_vals else None,
        }

    # Primary paired contrasts
    sorted_tasks = sorted(all_tasks)
    primary: dict[str, Any] = {}
    decision: dict[str, Any] = {"status": "INCONCLUSIVE", "threshold": "", "achieved": "", "next_action": ""}

    if study_id == "MSA1" and "A1-C" in task_level and "A1-D" in task_level:
        c_sw = [task_level["A1-C"][t]["same_wrong"] for t in sorted_tasks if t in task_level["A1-C"] and t in task_level["A1-D"]]
        d_sw = [task_level["A1-D"][t]["same_wrong"] for t in sorted_tasks if t in task_level["A1-C"] and t in task_level["A1-D"]]
        i_sw = [task_level["A1-I"][t]["same_wrong"] for t in sorted_tasks if t in task_level["A1-C"] and t in task_level.get("A1-I", {})]
        c_sw_i = [task_level["A1-C"][t]["same_wrong"] for t in sorted_tasks if t in task_level["A1-C"] and t in task_level.get("A1-I", {})]
        c_acc = [task_level["A1-C"][t]["y_agg"] for t in sorted_tasks if t in task_level["A1-C"] and t in task_level["A1-D"]]
        d_acc = [task_level["A1-D"][t]["y_agg"] for t in sorted_tasks if t in task_level["A1-C"] and t in task_level["A1-D"]]

        boot_cd = paired_bootstrap_ci(c_sw, d_sw, seed=42)
        boot_ci = paired_bootstrap_ci(c_sw_i, i_sw, seed=42)
        boot_acc_cd = paired_bootstrap_ci(c_acc, d_acc, seed=42)
        # Wrong-donor subgroup stratification (post-hoc, excluding empty abstained donors)
        wrong_donor_tasks = [
            t
            for t in sorted_tasks
            if t in task_level["A1-C"] and task_level["A1-C"][t].get("donor_status") == "wrong_proposed"
        ]
        abstained_donor_n = sum(
            1
            for t in sorted_tasks
            if t in task_level["A1-C"] and task_level["A1-C"][t].get("donor_status") == "abstained_empty"
        )
        wd_c = [task_level["A1-C"][t]["same_wrong"] for t in wrong_donor_tasks if t in task_level["A1-D"]]
        wd_d = [task_level["A1-D"][t]["same_wrong"] for t in wrong_donor_tasks if t in task_level["A1-D"]]
        boot_wd = paired_bootstrap_ci(wd_c, wd_d, seed=42)

        # P0-1 fix: discordant count must measure true same_wrong disagreements on the primary contrast
        n_discordant_cd = sum(1 for a, b in zip(c_sw, d_sw) if abs(a - b) > 1e-9)
        n_discordant_ci = sum(1 for a, b in zip(c_sw_i, i_sw) if abs(a - b) > 1e-9)
        c_sw_r0 = [int(task_level["A1-C"][t]["same_wrong_r0"]) for t in sorted_tasks if t in task_level["A1-C"] and t in task_level["A1-D"]]
        d_sw_r0 = [int(task_level["A1-D"][t]["same_wrong_r0"]) for t in sorted_tasks if t in task_level["A1-C"] and t in task_level["A1-D"]]
        c_sw_i_r0 = [int(task_level["A1-C"][t]["same_wrong_r0"]) for t in sorted_tasks if t in task_level["A1-C"] and t in task_level.get("A1-I", {})]
        i_sw_r0 = [int(task_level["A1-I"][t]["same_wrong_r0"]) for t in sorted_tasks if t in task_level["A1-C"] and t in task_level.get("A1-I", {})]
        mcn_cd = exact_mcnemar_binary(c_sw_r0, d_sw_r0)
        mcn_ci = exact_mcnemar_binary(c_sw_i_r0, i_sw_r0)
        min_cov = min(arm_summaries[a]["coverage"] for a in arm_summaries)

        diff_cd_pp = (boot_cd["diff"] * 100.0) if not math.isnan(boot_cd["diff"]) else 0.0
        diff_ci_pp = (boot_ci["diff"] * 100.0) if not math.isnan(boot_ci["diff"]) else 0.0
        wd_pp = (boot_wd["diff"] * 100.0) if not math.isnan(boot_wd["diff"]) else 0.0
        n_discordant = n_discordant_cd if diff_cd_pp >= diff_ci_pp else n_discordant_ci

        primary = {
            "same_wrong_C_minus_D": boot_cd,
            "same_wrong_C_minus_I": boot_ci,
            "agg_acc_C_minus_D": boot_acc_cd,
            "wrong_donor_subset_same_wrong_C_minus_D": boot_wd,
            "wrong_donor_abstained_excluded_n": abstained_donor_n,
            "n_discordant_same_wrong_C_vs_D": n_discordant_cd,
            "n_discordant_same_wrong_C_vs_I": n_discordant_ci,
            "n_discordant_tasks": n_discordant,
            "mcnemar_same_wrong_C_vs_D": mcn_cd,
            "mcnemar_same_wrong_C_vs_I": mcn_ci,
            "min_arm_coverage": min_cov,
        }

        gate_pp = float(cfg.get("msa1", {}).get("gate_same_wrong_diff_pp", 5.0))
        min_disc = int(cfg.get("msa1", {}).get("min_discordant_tasks", 10))
        cd_pass = diff_cd_pp >= gate_pp and n_discordant_cd >= min_disc
        ci_pass = diff_ci_pp >= gate_pp and n_discordant_ci >= min_disc
        wd_consistent = len(wd_c) == 0 or wd_pp >= 0.0

        if min_cov < 0.90:
            decision = {
                "status": "BLOCKED",
                "threshold": "coverage >= 0.90",
                "achieved": f"min_cov={min_cov:.2f}",
                "next_action": "Inspect provider errors or resume missing tasks.",
            }
        elif (cd_pass or ci_pass) and wd_consistent:
            decision = {
                "status": "PASS",
                "threshold": f"Δsame_wrong >= +{gate_pp:.1f} pp & discordant >= {min_disc} on same contrast (C vs D or I), wrong-donor consistent",
                "achieved": (
                    f"C-D={diff_cd_pp:+.2f} pp (disc={n_discordant_cd}), "
                    f"C-I={diff_ci_pp:+.2f} pp (disc={n_discordant_ci}), "
                    f"wrong_donor_C-D={wd_pp:+.2f} pp (n={len(wd_c)})"
                ),
                "next_action": "Eligible for MSA2 after all MSx1 gates are reviewed.",
            }
        elif len(sorted_tasks) < int(cfg.get("msa1", {}).get("n_tasks_expanded", 48)):
            decision = {
                "status": "INCONCLUSIVE",
                "threshold": f"Δsame_wrong >= +{gate_pp:.1f} pp & discordant >= {min_disc}",
                "achieved": f"C-D={diff_cd_pp:+.2f} pp (disc={n_discordant_cd}), C-I={diff_ci_pp:+.2f} pp (disc={n_discordant_ci}), N={len(sorted_tasks)}",
                "next_action": "May run one pre-registered expansion up to 48 tasks or archive if weak.",
            }
        else:
            decision = {
                "status": "FAIL",
                "threshold": f"Δsame_wrong >= +{gate_pp:.1f} pp & discordant >= {min_disc} on same contrast",
                "achieved": (
                    f"C-D={diff_cd_pp:+.2f} pp (disc={n_discordant_cd}), "
                    f"C-I={diff_ci_pp:+.2f} pp (disc={n_discordant_ci}) at N={len(sorted_tasks)}"
                ),
                "next_action": "Stop Direction A full mechanism development; archive null/negative result.",
            }

    elif study_id == "MSA2" and "A2-S" in task_level and "A2-F" in task_level:
        s_acc = [task_level["A2-S"][t]["y_agg"] for t in sorted_tasks if t in task_level["A2-S"] and t in task_level["A2-F"]]
        f_acc = [task_level["A2-F"][t]["y_agg"] for t in sorted_tasks if t in task_level["A2-S"] and t in task_level["A2-F"]]
        s_sw = [task_level["A2-S"][t]["same_wrong"] for t in sorted_tasks if t in task_level["A2-S"] and t in task_level["A2-F"]]
        f_sw = [task_level["A2-F"][t]["same_wrong"] for t in sorted_tasks if t in task_level["A2-S"] and t in task_level["A2-F"]]
        e_acc = [task_level["A2-E"][t]["y_agg"] for t in sorted_tasks if t in task_level["A2-S"] and t in task_level.get("A2-E", {})]
        s_acc_e = [task_level["A2-S"][t]["y_agg"] for t in sorted_tasks if t in task_level["A2-S"] and t in task_level.get("A2-E", {})]

        boot_acc = paired_bootstrap_ci(s_acc, f_acc, seed=42)
        boot_sw = paired_bootstrap_ci(s_sw, f_sw, seed=42)
        boot_se = paired_bootstrap_ci(s_acc_e, e_acc, seed=42)
        primary = {
            "acc_S_minus_F": boot_acc,
            "same_wrong_S_minus_F": boot_sw,
            "acc_S_minus_E": boot_se,
        }
        acc_pp = (boot_acc["diff"] * 100.0) if not math.isnan(boot_acc["diff"]) else 0.0
        sw_pp = (boot_sw["diff"] * 100.0) if not math.isnan(boot_sw["diff"]) else 0.0
        se_pp = (boot_se["diff"] * 100.0) if not math.isnan(boot_se["diff"]) else 0.0
        passed = (acc_pp >= 5.0 or (sw_pp <= -5.0 and acc_pp >= -3.0)) and se_pp > 0.0
        decision = {
            "status": "PASS" if passed else "FAIL",
            "threshold": "S-F acc >= +5pp OR same_wrong <= -5pp (acc >= -3pp) and S > E",
            "achieved": f"S-F acc={acc_pp:+.2f}pp, sw={sw_pp:+.2f}pp, S-E acc={se_pp:+.2f}pp",
            "next_action": "Proceed to MSA3." if passed else "Stop Direction A.",
        }

    elif study_id == "MSA3" and "A3-SourceIsolation" in task_level and "A3-ContinueShared" in task_level:
        iso_acc = [task_level["A3-SourceIsolation"][t]["y_agg"] for t in sorted_tasks if t in task_level["A3-SourceIsolation"] and t in task_level["A3-ContinueShared"]]
        cnt_acc = [task_level["A3-ContinueShared"][t]["y_agg"] for t in sorted_tasks if t in task_level["A3-SourceIsolation"] and t in task_level["A3-ContinueShared"]]
        rnd_acc = [task_level["A3-RandomFresh"][t]["y_agg"] for t in sorted_tasks if t in task_level["A3-SourceIsolation"] and t in task_level.get("A3-RandomFresh", {})]
        iso_acc_r = [task_level["A3-SourceIsolation"][t]["y_agg"] for t in sorted_tasks if t in task_level["A3-SourceIsolation"] and t in task_level.get("A3-RandomFresh", {})]
        boot_ic = paired_bootstrap_ci(iso_acc, cnt_acc, seed=42)
        boot_ir = paired_bootstrap_ci(iso_acc_r, rnd_acc, seed=42)
        mcn_ic = exact_mcnemar_binary([int(round(x)) for x in iso_acc if not math.isnan(x)], [int(round(y)) for y in cnt_acc if not math.isnan(y)])
        primary = {"acc_Iso_minus_Cont": boot_ic, "acc_Iso_minus_Rand": boot_ir, "mcnemar_Iso_vs_Cont": mcn_ic}
        ic_pp = (boot_ic["diff"] * 100.0) if not math.isnan(boot_ic["diff"]) else 0.0
        ir_pp = (boot_ir["diff"] * 100.0) if not math.isnan(boot_ir["diff"]) else 0.0
        passed = ic_pp >= 3.0 and ir_pp >= 0.0
        decision = {
            "status": "PASS" if passed else "FAIL",
            "threshold": "SourceIsolation > ContinueShared (>=+3pp) & >= RandomFresh",
            "achieved": f"Iso-Cont={ic_pp:+.2f}pp, Iso-Rand={ir_pp:+.2f}pp",
            "next_action": "Direction A GO." if passed else "Archive Direction A.",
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
            "hypothesis": "Shared unverified donor hypotheses increase correlated wrong consensus (H_A1) / provenance gating mitigates it (H_A2/A3).",
            "estimand": "task-level paired Δsame_wrong and Δagg_accuracy",
            "unit": "independent math task",
            "environment": "MathPoolEnv (Math500 L4-5 + Omni-MATH diff 4.0-6.5, zero overlap with Frozen-200)",
            "model": cfg.get("model", "glm-5.3-flash"),
            "gateway": "tokenrhythm.studio",
            "split": cfg.get(study_id.lower(), {}).get("split", "pilot_dev"),
            "arms_desc": ", ".join(arms_order),
            "budget_cap": {"k_recipients": 3, "recipient_max_tokens": cfg.get(study_id.lower(), {}).get("recipient_max_tokens", 4096)},
            "limitations": "Math text tasks without interactive state unless python_calc enabled in MSA2/A3.",
            "repro_cmd": f"uv run python scripts/run_vnext_ms.py analyze --run-id {run_dir.name} --offline",
        },
        "counts": {
            "sampled": len(all_tasks),
            "started": len(all_tasks),
            "evaluable": sum(1 for t in all_tasks if any(task_level[a].get(t, {}).get("y_agg") in (0.0, 1.0) for a in arms_order)),
            "triggered": "n/a",
            "independent_clusters": len({tr.get("task_family") for tr in traces}),
        },
        "arms": arm_summaries,
        "primary_paired": primary,
        "secondary": {"by_arm_task_count": {a: len(task_level[a]) for a in arms_order}},
        "costs": costs,
    }
    return metrics, decision
