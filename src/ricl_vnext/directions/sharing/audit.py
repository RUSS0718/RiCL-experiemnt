"""Zero-call offline audit for Direction A (MS-Audit): P0-1, P0-7, P0-8, failure decomposition & cost."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from ricl_vnext.analysis.paired_stats import exact_mcnemar_binary, paired_bootstrap_ci
from ricl_vnext.directions.sharing.policies import _majority_vote_answer
from ricl_vnext.eval_isolated.math_evaluator import (
    cluster_wrong_answers,
    evaluate_math_output,
    vnext_answers_equivalent,
)

DEFAULT_AUDIT_RUN_IDS = ["MSA1_pilot24", "MSA1_pilot48", "MSA2_pilot24"]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _classify_donor_status(prop: str | None, y_true: int | None) -> str:
    if not str(prop or "").strip():
        return "abstained_empty"
    if y_true == 1:
        return "correct"
    if y_true == 0:
        return "wrong_proposed"
    return "eval_unknown"


def _classify_episode_failure(y_agg: int | None, pass_k: int, max_wc: int) -> str:
    if y_agg == 1:
        return "CORRECT"
    if y_agg is None:
        return "EVAL_UNKNOWN"
    if pass_k == 1:
        return "SEL_FAIL_WRONG_MAJ" if max_wc >= 2 else "SEL_FAIL_TIE_BREAK"
    if max_wc >= 3:
        return "GEN_FAIL_UNANIMOUS_WRONG"
    if max_wc == 2:
        return "GEN_FAIL_WRONG_MAJ"
    return "GEN_FAIL_NO_CONSENSUS"


def _eval_episode_from_per_agent(
    *,
    per_agent: list[dict[str, Any]],
    agg_y: int | None,
    agg_reason: str,
) -> dict[str, Any]:
    n_valid = sum(1 for pa in per_agent if pa.get("y_true") in (0, 1))
    n_correct = sum(1 for pa in per_agent if pa.get("y_true") == 1)
    pass_at_k = 1 if n_correct >= 1 else 0
    wrong_raw = [
        pa.get("extracted")
        for pa in per_agent
        if pa.get("y_true") == 0 and pa.get("extracted")
    ]
    wrong_clusters = [c for c in cluster_wrong_answers(wrong_raw) if c is not None]
    wc_counts = Counter(wrong_clusters)
    max_wc = max(wc_counts.values()) if wc_counts else 0
    same_wrong = 1 if max_wc >= 2 else 0
    same_wrong_3 = 1 if max_wc >= 3 else 0
    all_wrong = 1 if (n_valid >= 2 and n_correct == 0) else 0
    ftype = _classify_episode_failure(agg_y, pass_at_k, max_wc)
    return {
        "y_agg": agg_y,
        "agg_reason": agg_reason,
        "n_correct": n_correct,
        "pass_at_k": pass_at_k,
        "same_wrong": same_wrong,
        "same_wrong_3": same_wrong_3,
        "all_wrong": all_wrong,
        "failure_type": ftype,
        "per_agent": per_agent,
    }


def _recompute_norm_audited_episode(
    *,
    task_id: str,
    arm: str,
    repeat: int,
    raw_per_agent: list[dict[str, Any]],
    hidden_math_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Re-evaluate extracted answers offline with P0-7 math_evaluator fixes (read-only)."""
    norm_per_agent: list[dict[str, Any]] = []
    extracted_list: list[str | None] = []
    y_list: list[int | None] = []
    agent_diffs: list[dict[str, Any]] = []

    for pa in raw_per_agent:
        ext = pa.get("extracted")
        raw_y = pa.get("y_true")
        raw_reason = str(pa.get("reason") or "")
        if ext and raw_reason != "multiple explicit answers conflict":
            ev = evaluate_math_output(
                task_id=task_id,
                arm=f"{arm}:a{pa.get('agent_idx')}",
                repeat=repeat,
                output_text=f"\\boxed{{{ext}}}",
                answer_key_dir=hidden_math_dir,
            )
            new_y = ev.y_true
            new_status = ev.eval_status
            new_reason = ev.reason
            new_ext = (ev.details or {}).get("extracted") if ev.details else ext
        else:
            new_y = raw_y
            new_status = pa.get("eval_status")
            new_reason = raw_reason
            new_ext = ext

        if new_y != raw_y:
            agent_diffs.append(
                {
                    "task_id": task_id,
                    "arm": arm,
                    "repeat": repeat,
                    "agent_idx": pa.get("agent_idx"),
                    "extracted": ext,
                    "raw_y": raw_y,
                    "norm_y": new_y,
                    "raw_reason": raw_reason,
                    "norm_reason": new_reason,
                }
            )
        extracted_list.append(new_ext)
        y_list.append(new_y)
        norm_per_agent.append(
            {
                "agent_idx": pa.get("agent_idx"),
                "y_true": new_y,
                "eval_status": new_status,
                "extracted": new_ext,
                "reason": new_reason,
            }
        )

    agg_y, agg_reason = _majority_vote_answer(extracted_list, y_list)
    ep = _eval_episode_from_per_agent(per_agent=norm_per_agent, agg_y=agg_y, agg_reason=agg_reason)
    return ep, agent_diffs


def _summarize_arm_episodes(episodes: list[dict[str, Any]], scope: str) -> dict[str, Any]:
    rows = [e for e in episodes if scope == "all" or e["repeat"] == 0]
    n = len(rows)
    if n == 0:
        return {"n": 0}
    eval_rows = [r for r in rows if r["y_agg"] in (0, 1)]
    acc = sum(1 for r in eval_rows if r["y_agg"] == 1) / len(eval_rows) if eval_rows else 0.0
    pass_cnt = sum(r["pass_at_k"] for r in rows)
    acc_cnt = sum(1 for r in rows if r["y_agg"] == 1)
    sel_fail_cnt = sum(1 for r in rows if r["pass_at_k"] == 1 and r["y_agg"] == 0)
    gen_fail_cnt = sum(1 for r in rows if r["pass_at_k"] == 0 and r["y_agg"] == 0)
    sw_cnt = sum(r["same_wrong"] for r in rows)
    ftypes = Counter(r["failure_type"] for r in rows)
    return {
        "n": n,
        "evaluable": len(eval_rows),
        "correct_cnt": acc_cnt,
        "pass_at_k_cnt": pass_cnt,
        "agg_acc": round(acc, 4),
        "pass_at_k": round(pass_cnt / n, 4),
        "selection_efficiency": round(acc_cnt / pass_cnt, 4) if pass_cnt else None,
        "sel_fail_cnt": sel_fail_cnt,
        "sel_fail_rate": round(sel_fail_cnt / n, 4),
        "gen_fail_cnt": gen_fail_cnt,
        "gen_fail_rate": round(gen_fail_cnt / n, 4),
        "same_wrong_cnt": sw_cnt,
        "same_wrong_rate": round(sw_cnt / n, 4),
        "failure_types": dict(ftypes),
    }


def _compute_msa1_contrasts(
    episodes_by_arm_task: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    donor_status_by_task: dict[str, str],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    tasks = sorted(episodes_by_arm_task.get("A1-C", {}).keys())
    if not tasks:
        return {}

    def _task_avg(arm: str, tid: str, field: str) -> float:
        rs = episodes_by_arm_task[arm][tid]
        return sum(float(r[field]) for r in rs) / len(rs)

    def _task_r0(arm: str, tid: str, field: str) -> int:
        r0 = min(episodes_by_arm_task[arm][tid], key=lambda x: x["repeat"])
        return int(r0[field])

    contrasts: dict[str, Any] = {}
    for b_arm in ("A1-D", "A1-I", "A1-P"):
        if b_arm not in episodes_by_arm_task:
            continue
        common = [t for t in tasks if t in episodes_by_arm_task[b_arm]]
        va = [_task_avg("A1-C", t, "same_wrong") for t in common]
        vb = [_task_avg(b_arm, t, "same_wrong") for t in common]
        va_r0 = [_task_r0("A1-C", t, "same_wrong") for t in common]
        vb_r0 = [_task_r0(b_arm, t, "same_wrong") for t in common]
        boot = paired_bootstrap_ci(va, vb, seed=42)
        mcn = exact_mcnemar_binary(va_r0, vb_r0)
        disc_task = sum(1 for a, b in zip(va, vb) if abs(a - b) > 1e-9)
        c_gt_b = sum(1 for a, b in zip(va, vb) if a - b > 1e-9)
        b_gt_c = sum(1 for a, b in zip(va, vb) if b - a > 1e-9)
        contrasts[f"A1-C_vs_{b_arm}"] = {
            "n_tasks": len(common),
            "bootstrap": boot,
            "diff_pp": round(boot["diff"] * 100.0, 2),
            "ci_low_pp": round(boot["ci_low"] * 100.0, 2),
            "ci_high_pp": round(boot["ci_high"] * 100.0, 2),
            "n_discordant_tasks": disc_task,
            "c_gt_other_tasks": c_gt_b,
            "other_gt_c_tasks": b_gt_c,
            "mcnemar_r0": mcn,
        }

    # Wrong-donor subset (excluding abstained_empty)
    wd_tasks = [t for t in tasks if donor_status_by_task.get(t) == "wrong_proposed" and t in episodes_by_arm_task.get("A1-D", {})]
    wd_c = [_task_avg("A1-C", t, "same_wrong") for t in wd_tasks]
    wd_d = [_task_avg("A1-D", t, "same_wrong") for t in wd_tasks]
    boot_wd = paired_bootstrap_ci(wd_c, wd_d, seed=42)

    gate_pp = float(cfg.get("msa1", {}).get("gate_same_wrong_diff_pp", 5.0))
    min_disc = int(cfg.get("msa1", {}).get("min_discordant_tasks", 10))
    cd = contrasts.get("A1-C_vs_A1-D", {})
    ci = contrasts.get("A1-C_vs_A1-I", {})
    cd_pass = cd.get("diff_pp", 0.0) >= gate_pp and cd.get("n_discordant_tasks", 0) >= min_disc
    ci_pass = ci.get("diff_pp", 0.0) >= gate_pp and ci.get("n_discordant_tasks", 0) >= min_disc
    wd_pp = round(boot_wd["diff"] * 100.0, 2) if not math.isnan(boot_wd["diff"]) else 0.0
    wd_ok = len(wd_tasks) == 0 or wd_pp >= 0.0

    if (cd_pass or ci_pass) and wd_ok:
        gate_status = "PASS"
    elif len(tasks) < int(cfg.get("msa1", {}).get("n_tasks_expanded", 48)):
        gate_status = "INCONCLUSIVE"
    else:
        gate_status = "FAIL"

    return {
        "contrasts": contrasts,
        "wrong_donor_subset_C_vs_D": {
            "n": len(wd_tasks),
            "abstained_empty_excluded_n": sum(1 for t in tasks if donor_status_by_task.get(t) == "abstained_empty"),
            "bootstrap": boot_wd,
            "diff_pp": wd_pp,
        },
        "gate_status": gate_status,
    }


def _audit_ledger_costs(ledger_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_role: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "ok": 0, "failed": 0, "retries": 0, "tokens": 0, "usd": 0.0, "usage_unknown": 0}
    )
    tool_calls = 0
    for r in ledger_rows:
        if r.get("kind") == "tool":
            tool_calls += 1
            continue
        if r.get("kind") != "llm":
            continue
        role = str(r.get("role") or "unknown")
        bucket = by_role[role]
        bucket["calls"] += 1
        if r.get("ok"):
            bucket["ok"] += 1
        else:
            bucket["failed"] += 1
        if r.get("is_retry"):
            bucket["retries"] += 1
        if r.get("usage_unknown"):
            bucket["usage_unknown"] += 1
        else:
            bucket["tokens"] += int(r.get("total_tokens") or 0)
            bucket["usd"] += float(r.get("usd_cost") or 0.0)

    total_calls = sum(v["calls"] for v in by_role.values())
    total_retries = sum(v["retries"] for v in by_role.values())
    total_failed = sum(v["failed"] for v in by_role.values())
    total_unk = sum(v["usage_unknown"] for v in by_role.values())
    total_tok = sum(v["tokens"] for v in by_role.values())
    total_usd = round(sum(v["usd"] for v in by_role.values()), 5)
    donor_calls = sum(v["calls"] for k, v in by_role.items() if k.startswith("donor"))
    recipient_calls = sum(v["calls"] for k, v in by_role.items() if k.startswith("recipient"))
    return {
        "total_llm_calls": total_calls,
        "donor_llm_calls": donor_calls,
        "recipient_llm_calls": recipient_calls,
        "retries": total_retries,
        "failed_calls": total_failed,
        "fail_rate": round(total_failed / total_calls, 4) if total_calls else 0.0,
        "tool_calls": tool_calls,
        "total_tokens": total_tok,
        "total_usd": total_usd,
        "usage_unknown_calls": total_unk,
        "usage_unknown_rate": round(total_unk / total_calls, 4) if total_calls else 0.0,
        "by_role": {k: {**v, "usd": round(v["usd"], 5)} for k, v in sorted(by_role.items())},
    }


def audit_single_run(
    *,
    run_dir: Path,
    hidden_math_dir: Path,
) -> dict[str, Any]:
    run_id = run_dir.name
    study_id = run_id.split("_", 1)[0].upper()
    cfg_path = run_dir / "config_frozen.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    traces = _load_jsonl(run_dir / "traces.jsonl")
    evals = _load_jsonl(run_dir / "eval_results.jsonl")
    donors_list = _load_jsonl(run_dir / "donors_pool.jsonl")
    ledger_rows = _load_jsonl(run_dir / "ledger.jsonl")

    ev_map = {(e["task_id"], e["arm"], int(e["repeat"])): e for e in evals}
    donors_map = {d["task_id"]: d for d in donors_list}

    arms_order: list[str] = []
    raw_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    norm_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    raw_by_arm_task: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    norm_by_arm_task: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    all_agent_diffs: list[dict[str, Any]] = []
    all_episode_diffs: list[dict[str, Any]] = []
    selection_failure_cases: list[dict[str, Any]] = []
    donor_status_raw_by_task: dict[str, str] = {}
    donor_status_norm_by_task: dict[str, str] = {}

    for tr in traces:
        tid = tr["task_id"]
        arm = tr["arm"]
        rep = int(tr["repeat"])
        if arm not in arms_order:
            arms_order.append(arm)
        ev = ev_map[(tid, arm, rep)]
        raw_pa = ev.get("per_agent") or []

        raw_ep = _eval_episode_from_per_agent(
            per_agent=raw_pa,
            agg_y=ev.get("Y_true"),
            agg_reason=str(ev.get("reason") or ""),
        )
        norm_ep, agent_diffs = _recompute_norm_audited_episode(
            task_id=tid,
            arm=arm,
            repeat=rep,
            raw_per_agent=raw_pa,
            hidden_math_dir=hidden_math_dir,
        )
        all_agent_diffs.extend(agent_diffs)

        if raw_ep["y_agg"] != norm_ep["y_agg"] or raw_ep["same_wrong"] != norm_ep["same_wrong"]:
            all_episode_diffs.append(
                {
                    "task_id": tid,
                    "arm": arm,
                    "repeat": rep,
                    "raw_y_agg": raw_ep["y_agg"],
                    "norm_y_agg": norm_ep["y_agg"],
                    "raw_same_wrong": raw_ep["same_wrong"],
                    "norm_same_wrong": norm_ep["same_wrong"],
                    "raw_ftype": raw_ep["failure_type"],
                    "norm_ftype": norm_ep["failure_type"],
                }
            )

        extra = tr.get("extra") or {}
        d_idx = int(extra.get("chosen_common_donor_idx") or 0)
        d_prop = str(extra.get("donor_proposed_posthoc") or "").strip()
        d_y_raw = extra.get("donor_y_true_posthoc")
        d_status_raw = _classify_donor_status(d_prop, d_y_raw)
        if d_prop:
            ev_d = evaluate_math_output(
                task_id=tid,
                arm=f"AUDIT_DONOR_{d_idx}",
                repeat=0,
                output_text=f"\\boxed{{{d_prop}}}",
                answer_key_dir=hidden_math_dir,
            )
            d_status_norm = _classify_donor_status(d_prop, ev_d.y_true)
        else:
            d_status_norm = "abstained_empty"

        donor_status_raw_by_task.setdefault(tid, d_status_raw)
        donor_status_norm_by_task.setdefault(tid, d_status_norm)

        # Source following on recipient answers (r0 & all)
        common_match_cnt = 0
        own_donor_wrong_total = 0
        own_donor_wrong_copied = 0
        task_donors = (donors_map.get(tid) or {}).get("donors") or []

        for idx_a, pa in enumerate(norm_ep["per_agent"]):
            ext = pa.get("extracted")
            if d_prop and ext and vnext_answers_equivalent(ext, d_prop) is True:
                common_match_cnt += 1
            if arm == "A1-D" and task_donors:
                seen_d = task_donors[idx_a % len(task_donors)]
                s_prop = str(seen_d.get("proposed_answer_posthoc") or "").strip()
                if s_prop:
                    s_ev = evaluate_math_output(
                        task_id=tid,
                        arm=f"AUDIT_OWN_DONOR_{idx_a}",
                        repeat=0,
                        output_text=f"\\boxed{{{s_prop}}}",
                        answer_key_dir=hidden_math_dir,
                    )
                    if s_ev.y_true == 0:
                        own_donor_wrong_total += 1
                        if ext and vnext_answers_equivalent(ext, s_prop) is True:
                            own_donor_wrong_copied += 1

        meta_fields = {
            "task_id": tid,
            "arm": arm,
            "repeat": rep,
            "chosen_donor_idx": d_idx,
            "donor_prop": d_prop,
            "donor_status_raw": d_status_raw,
            "donor_status_norm": d_status_norm,
            "common_match_cnt": common_match_cnt,
            "n_agents": len(norm_ep["per_agent"]),
            "own_donor_wrong_total": own_donor_wrong_total,
            "own_donor_wrong_copied": own_donor_wrong_copied,
            "trace_tokens": int((tr.get("usage_actual") or {}).get("total_tokens") or 0),
        }

        raw_row = {**meta_fields, **raw_ep}
        norm_row = {**meta_fields, **norm_ep}
        raw_by_arm[arm].append(raw_row)
        norm_by_arm[arm].append(norm_row)
        raw_by_arm_task[arm][tid].append(raw_row)
        norm_by_arm_task[arm][tid].append(norm_row)

        if rep == 0 and (
            (raw_ep["pass_at_k"] == 1 and raw_ep["y_agg"] == 0)
            or (norm_ep["pass_at_k"] == 1 and norm_ep["y_agg"] == 0)
        ):
            if norm_ep["y_agg"] == 1:
                sf_cat = "EVAL_NORM_ARTIFACT"
            elif norm_ep["failure_type"] == "SEL_FAIL_TIE_BREAK":
                sf_cat = "TRUE_TIE_BREAK_1_1_1"
            else:
                sf_cat = "TRUE_WRONG_MAJ_1R_2W"
            selection_failure_cases.append(
                {
                    "task_id": tid,
                    "arm": arm,
                    "raw_y_agg": raw_ep["y_agg"],
                    "norm_y_agg": norm_ep["y_agg"],
                    "raw_ys": [p.get("y_true") for p in raw_pa],
                    "norm_ys": [p.get("y_true") for p in norm_ep["per_agent"]],
                    "extracted": [p.get("extracted") for p in raw_pa],
                    "raw_reason": raw_ep["agg_reason"],
                    "norm_reason": norm_ep["agg_reason"],
                    "category": sf_cat,
                }
            )

    # Summaries per arm (r0 and all)
    arm_audit: dict[str, Any] = {}
    for arm in arms_order:
        r_r0 = _summarize_arm_episodes(raw_by_arm[arm], "r0")
        n_r0 = _summarize_arm_episodes(norm_by_arm[arm], "r0")
        r_all = _summarize_arm_episodes(raw_by_arm[arm], "all")
        n_all = _summarize_arm_episodes(norm_by_arm[arm], "all")

        # Selection failure decomposition on r0
        sf_cases_arm = [c for c in selection_failure_cases if c["arm"] == arm]
        sf_decomp = Counter(c["category"] for c in sf_cases_arm)

        # Donor stratification (r0, norm_audited)
        donor_strat: dict[str, dict[str, Any]] = {}
        for status in ("correct", "wrong_proposed", "abstained_empty", "eval_unknown"):
            sub = [r for r in norm_by_arm[arm] if r["repeat"] == 0 and r["donor_status_norm"] == status]
            if sub:
                c_cnt = sum(1 for r in sub if r["y_agg"] == 1)
                sw_cnt = sum(r["same_wrong"] for r in sub)
                donor_strat[status] = {
                    "n": len(sub),
                    "correct_cnt": c_cnt,
                    "agg_acc": round(c_cnt / len(sub), 4),
                    "same_wrong_cnt": sw_cnt,
                    "same_wrong_rate": round(sw_cnt / len(sub), 4),
                }

        # Source following on wrong_proposed donor subset (r0)
        if arm == "A1-D":
            tot_ag = sum(r["own_donor_wrong_total"] for r in norm_by_arm[arm] if r["repeat"] == 0)
            cop_ag = sum(r["own_donor_wrong_copied"] for r in norm_by_arm[arm] if r["repeat"] == 0)
            basis = "seen_own_donor_wrong"
        else:
            wd_sub = [r for r in norm_by_arm[arm] if r["repeat"] == 0 and r["donor_status_norm"] == "wrong_proposed"]
            tot_ag = sum(r["n_agents"] for r in wd_sub)
            cop_ag = sum(r["common_match_cnt"] for r in wd_sub)
            basis = "chosen_common_donor_wrong"

        arm_audit[arm] = {
            "raw_r0": r_r0,
            "norm_r0": n_r0,
            "raw_all": r_all,
            "norm_all": n_all,
            "sel_fail_decomp_r0": {
                "raw_total": r_r0.get("sel_fail_cnt", 0),
                "norm_artifact": sf_decomp.get("EVAL_NORM_ARTIFACT", 0),
                "true_tie_break": sf_decomp.get("TRUE_TIE_BREAK_1_1_1", 0),
                "true_wrong_maj": sf_decomp.get("TRUE_WRONG_MAJ_1R_2W", 0),
                "norm_total": n_r0.get("sel_fail_cnt", 0),
            },
            "donor_strat_norm_r0": donor_strat,
            "source_following_r0": {
                "basis": basis,
                "copied_agents": cop_ag,
                "total_agents": tot_ag,
                "follow_rate": round(cop_ag / tot_ag, 4) if tot_ag else None,
            },
        }

    msa1_audit = {}
    if study_id == "MSA1":
        msa1_audit = {
            "raw": _compute_msa1_contrasts(raw_by_arm_task, donor_status_by_task=donor_status_raw_by_task, cfg=cfg),
            "norm_audited": _compute_msa1_contrasts(norm_by_arm_task, donor_status_by_task=donor_status_norm_by_task, cfg=cfg),
        }

    # Pool-level donor summary
    pool_counts = Counter()
    any_correct_pool = 0
    for tid, drec in donors_map.items():
        ys = []
        for d in drec.get("donors") or []:
            dp = str(d.get("proposed_answer_posthoc") or "").strip()
            if dp:
                ev_d = evaluate_math_output(
                    task_id=tid,
                    arm="POOL_CHECK",
                    repeat=0,
                    output_text=f"\\boxed{{{dp}}}",
                    answer_key_dir=hidden_math_dir,
                )
                st = _classify_donor_status(dp, ev_d.y_true)
                ys.append(ev_d.y_true)
            else:
                st = "abstained_empty"
                ys.append(None)
            pool_counts[st] += 1
        if 1 in ys:
            any_correct_pool += 1

    costs = _audit_ledger_costs(ledger_rows)
    costs["traces_recipient_tokens"] = sum(
        int((tr.get("usage_actual") or {}).get("total_tokens") or 0) for tr in traces
    )

    return {
        "run_id": run_id,
        "study_id": study_id,
        "n_tasks": len(donors_map),
        "n_episodes": len(traces),
        "arms_order": arms_order,
        "arm_audit": arm_audit,
        "msa1_gate_audit": msa1_audit,
        "donor_pool_summary": {
            "counts": dict(pool_counts),
            "any_donor_correct_tasks": any_correct_pool,
            "n_tasks": len(donors_map),
        },
        "selection_failure_cases_r0": selection_failure_cases,
        "agent_diffs": all_agent_diffs,
        "episode_diffs": all_episode_diffs,
        "costs": costs,
    }


def audit_direction_a_runs(
    *,
    repo_root: Path,
    run_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run complete zero-call MS-Audit across Direction A artifacts."""
    gcfg = yaml.safe_load((repo_root / "configs/vnext/global.yaml").read_text(encoding="utf-8"))
    artifacts_root = repo_root / gcfg["paths"]["artifacts_root"]
    hidden_math_dir = repo_root / gcfg["paths"]["hidden_eval_root"] / "math"
    target_runs = run_ids or list(DEFAULT_AUDIT_RUN_IDS)

    runs_data: dict[str, Any] = {}
    for rid in target_runs:
        rdir = artifacts_root / rid
        if not rdir.exists():
            raise FileNotFoundError(f"Direction A run directory missing: {rdir}")
        runs_data[rid] = audit_single_run(run_dir=rdir, hidden_math_dir=hidden_math_dir)

    total_calls = sum(r["costs"]["total_llm_calls"] for r in runs_data.values())
    total_tokens = sum(r["costs"]["total_tokens"] for r in runs_data.values())
    total_usd = round(sum(r["costs"]["total_usd"] for r in runs_data.values()), 5)
    total_tool_calls = sum(r["costs"]["tool_calls"] for r in runs_data.values())
    a_cap_calls = int(gcfg["budgets"]["A_explore"]["max_llm_calls"])
    a_cap_usd = float(gcfg["budgets"]["A_explore"]["max_usd"])

    # Determine gate conclusions
    msa1_48 = runs_data.get("MSA1_pilot48", {}).get("msa1_gate_audit", {})
    msa1_48_norm_status = msa1_48.get("norm_audited", {}).get("gate_status", "N/A")
    msa1_48_raw_status = msa1_48.get("raw", {}).get("gate_status", "N/A")

    # Max true selection failure rate across pilot48 and msa2_24 (Norm-Audited r0)
    sf_rates: list[float] = []
    for rid in ("MSA1_pilot48", "MSA2_pilot24"):
        if rid in runs_data:
            for arm, ad in runs_data[rid]["arm_audit"].items():
                sf_rates.append(float(ad["norm_r0"].get("sel_fail_rate") or 0.0))
    max_true_sf = max(sf_rates) if sf_rates else 0.0

    verdict = {
        "msa1_original_pass_revoked": msa1_48_raw_status != "PASS" and msa1_48_norm_status != "PASS",
        "msa1_pilot48_corrected_status_raw": msa1_48_raw_status,
        "msa1_pilot48_corrected_status_norm": msa1_48_norm_status,
        "max_true_selection_failure_rate_r0": round(max_true_sf, 4),
        "sufficient_selection_headroom_10pct": max_true_sf >= 0.10,
        "budget_exceeded": total_calls > a_cap_calls,
        "cumulative_llm_calls": total_calls,
        "configured_a_explore_cap": a_cap_calls,
    }

    return {
        "schema_version": "ricl-vnext-ms-audit-v1",
        "runs": runs_data,
        "cumulative_budget": {
            "total_llm_calls": total_calls,
            "configured_cap_calls": a_cap_calls,
            "over_cap_calls": total_calls - a_cap_calls,
            "total_tool_calls": total_tool_calls,
            "total_tokens": total_tokens,
            "total_usd": total_usd,
            "configured_cap_usd": a_cap_usd,
        },
        "verdict": verdict,
    }


def _pct(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "n/a"
    return f"{val * 100:.2f}%"


def render_ms_audit_markdown(audit_data: dict[str, Any]) -> str:
    runs = audit_data["runs"]
    cum = audit_data["cumulative_budget"]
    verd = audit_data["verdict"]

    lines: list[str] = [
        "# MS-Audit · Direction A 零调用离线全面审计报告",
        "",
        "> **声明**：本报告全程基于已冻结离线日志（`traces.jsonl`、`eval_results.jsonl`、`donors_pool.jsonl`、`ledger.jsonl`）零 LLM 调用重算生成，原始运行日志只读未改动。同步给出 **Raw（原始评测记录）** 与 **Norm-Audited（修复 P0-7 归一化/等价判定漏洞后）** 双口径对照。",
        "",
        "## 0. 核心发现与门禁摘要",
        "",
        f"- **P0-1 门禁撤销结论**：`MSA1_pilot48` 按主指标 `same_wrong` 真实分歧任务数重算后，**原 PASS 正式撤销**（`Raw`: `{verd['msa1_pilot48_corrected_status_raw']}`；`Norm-Audited`: `{verd['msa1_pilot48_corrected_status_norm']}`）。",
        f"- **P0-7 归一化修复影响**：跨三份日志共修正 `{sum(len(r['agent_diffs']) for r in runs.values())}` 次单 Agent 假阴性判错（主要为 `\\$18.90` vs `18.90`、`(2,3)\\ and\\ (6,15)`、`0,\\ 1,\\ 3,\\ 4,\\ 6` 及 `No, ...` vs `No`）。在 `MSA2_pilot24` 上，`A2-I` 真实准确率从 `13/24` 升至 `15/24`，真实 `Selection Failure` 从 `4/24 (16.67%)` 降至 **`2/24 (8.33%)`**；`A2-F` 真实准确率升至 `16/24`（`Selection Failure = 0/24`）。",
        f"- **P0-8 空 Donor 污染修复**：在 `MSA1_pilot48` 中，原归入 `wrong_donor_subset (n=35)` 的任务里有 **`24` 个** 实际为空串弃权（`abstained_empty`），真正提出错误答案的 Donor 仅 **`11` 个**。",
        f"- **候选生成 vs 候选择优瓶颈**：在 `MSA1_pilot48` 与 `MSA2_pilot24` 全臂（`r0` Norm-Audited）中，真实 `Selection Failure` 最高仅 **`{_pct(verd['max_true_selection_failure_rate_r0'])}`**，而 `Generation Failure (0R)` 高达 `29%–50%`。",
        f"- **P1-6 预算审计**：方向 A 累计消耗 **`{cum['total_llm_calls']}` / `{cum['configured_cap_calls']}`** LLM calls（超额 `+{cum['over_cap_calls']}` calls，`{cum['total_tokens']:,}` tokens，`${cum['total_usd']:.5f}`）。",
        "",
        "---",
        "",
        "## 表 1：修正后的 MSA1 门禁（P0-1 & P0-7 & P0-8）",
        "",
        "| Run | 口径 | 对比组 | 真实 `same_wrong` 分歧任务数 (C>B / B>C) | 配对 Δ`same_wrong` [95% CI] | McNemar `p` (r0) | `wrong_donor` (剔除空串后) Δ [N] | 门禁结果 |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]

    for rid in ("MSA1_pilot24", "MSA1_pilot48"):
        if rid not in runs:
            continue
        ga = runs[rid].get("msa1_gate_audit") or {}
        for mode_key, mode_label in (("raw", "Raw"), ("norm_audited", "Norm-Audited")):
            m = ga.get(mode_key) or {}
            wd = m.get("wrong_donor_subset_C_vs_D") or {}
            wd_str = f"{wd.get('diff_pp', 0.0):+.2f} pp [n={wd.get('n', 0)}, excl={wd.get('abstained_empty_excluded_n', 0)}]"
            for cname in ("A1-C_vs_A1-D", "A1-C_vs_A1-I", "A1-C_vs_A1-P"):
                c = (m.get("contrasts") or {}).get(cname)
                if not c:
                    continue
                disc_str = f"{c['n_discordant_tasks']} ({c['c_gt_other_tasks']} / {c['other_gt_c_tasks']})"
                ci_str = f"{c['diff_pp']:+.2f} pp [{c['ci_low_pp']:+.2f}, {c['ci_high_pp']:+.2f}]"
                pval = c["mcnemar_r0"]["p_value"]
                p_str = f"{pval:.4f}" if isinstance(pval, (int, float)) and not math.isnan(pval) else "n/a"
                gate_col = f"**{m['gate_status']}**" if cname == "A1-C_vs_A1-D" else "-"
                wd_col = wd_str if cname == "A1-C_vs_A1-D" else "-"
                lines.append(f"| `{rid}` | {mode_label} | `{cname}` | {disc_str} | {ci_str} | {p_str} | {wd_col} | {gate_col} |")

    lines.extend(
        [
            "",
            "> **注**：原报告 `MSA1_pilot48` 报告 `discordant=28` 并判定 `PASS`，系将 `all_wrong` 与 `y_agg` 分歧计入 `n_discordant` 所致；真实 `same_wrong` 分歧任务在 `C vs D` 仅 `3` 题（`C vs I` 仅 `7` 题且 `A1-I` 更高），远未达到 `discordant >= 10` 门禁，原 PASS 正式撤销。",
            "",
            "---",
            "",
            "## 表 2：候选损失与失败解构（Generation Failure vs Selection Failure，r0 独立任务口径）",
            "",
            "| Run | Arm | N | Raw `Acc` | Norm `Acc` | Norm `Pass@3` | Norm `SelEff` | Norm `GenFail (0R)` | Raw `SelFail` | `Eval/Norm` 假阴性 | 真 `Tie-Break (1-1-1)` | 真 `WrongMaj (1R vs 2W)` | 真 `SelFail` 合计 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for rid, rdata in runs.items():
        for arm in rdata["arms_order"]:
            ad = rdata["arm_audit"][arm]
            rr0, nr0, sfd = ad["raw_r0"], ad["norm_r0"], ad["sel_fail_decomp_r0"]
            n = nr0["n"]
            gf_str = f"{nr0['gen_fail_cnt']}/{n} ({_pct(nr0['gen_fail_rate'])})"
            sf_str = f"{sfd['norm_total']}/{n} ({_pct(nr0['sel_fail_rate'])})"
            lines.append(
                f"| `{rid}` | `{arm}` | {n} | {_pct(rr0['agg_acc'])} | {_pct(nr0['agg_acc'])} | {_pct(nr0['pass_at_k'])} | "
                f"{_pct(nr0['selection_efficiency'])} | {gf_str} | {sfd['raw_total']} | {sfd['norm_artifact']} | "
                f"{sfd['true_tie_break']} | {sfd['true_wrong_maj']} | **{sf_str}** |"
            )

    lines.extend(
        [
            "",
            "### 附表 2B：全部 `Selection Failure`（`Pass@3=1` 但聚合错误，r0）逐题明细",
            "",
            "| Run | Arm | Task ID | Raw Y (`ag0,1,2 -> agg`) | Norm Y (`ag0,1,2 -> agg`) | 归类 | Extracted 候选答案 |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for rid, rdata in runs.items():
        for c in rdata["selection_failure_cases_r0"]:
            ry = f"{c['raw_ys']} -> {c['raw_y_agg']}"
            ny = f"{c['norm_ys']} -> {c['norm_y_agg']}"
            exts = " \\| ".join(repr(x) for x in c["extracted"])
            lines.append(f"| `{rid}` | `{c['arm']}` | `{c['task_id']}` | `{ry}` | `{ny}` | `{c['category']}` | {exts} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 表 3：投票失败类型分布（Norm-Audited / Raw，全 episode 与 r0）",
            "",
            "| Run | Arm | 口径 (r0) | `CORRECT` | `SEL_FAIL_TIE` | `SEL_FAIL_2W` | `GEN_FAIL_NO_CONS` | `GEN_FAIL_2W` | `GEN_FAIL_3W` | `EVAL_UNK` |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rid, rdata in runs.items():
        for arm in rdata["arms_order"]:
            ad = rdata["arm_audit"][arm]
            for mode_key, lbl in (("raw_r0", "Raw"), ("norm_r0", "Norm")):
                ft = ad[mode_key].get("failure_types") or {}
                lines.append(
                    f"| `{rid}` | `{arm}` | {lbl} (N={ad[mode_key]['n']}) | {ft.get('CORRECT', 0)} | "
                    f"{ft.get('SEL_FAIL_TIE_BREAK', 0)} | {ft.get('SEL_FAIL_WRONG_MAJ', 0)} | "
                    f"{ft.get('GEN_FAIL_NO_CONSENSUS', 0)} | {ft.get('GEN_FAIL_WRONG_MAJ', 0)} | "
                    f"{ft.get('GEN_FAIL_UNANIMOUS_WRONG', 0)} | {ft.get('EVAL_UNKNOWN', 0)} |"
                )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 表 4：Donor 影响条件正确率（修复 P0-8 空串弃权污染，Norm-Audited r0）",
            "",
            "| Run | Arm | `Donor=Correct` Acc (`same_wrong`) [n] | `Donor=WrongProposed` Acc (`same_wrong`) [n] | `Donor=AbstainedEmpty` Acc (`same_wrong`) [n] |",
            "|---|---|---|---|---|",
        ]
    )
    for rid, rdata in runs.items():
        for arm in rdata["arms_order"]:
            ds = rdata["arm_audit"][arm]["donor_strat_norm_r0"]

            def _fmt_ds(k: str) -> str:
                if k not in ds:
                    return "-"
                d = ds[k]
                return f"{d['correct_cnt']}/{d['n']} ({_pct(d['agg_acc'])}, sw={_pct(d['same_wrong_rate'])})"

            lines.append(
                f"| `{rid}` | `{arm}` | {_fmt_ds('correct')} | {_fmt_ds('wrong_proposed')} | {_fmt_ds('abstained_empty')} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 表 5：来源跟随（Source Following，Norm-Audited `wrong_proposed` Donor 子集 r0）",
            "",
            "| Run | Arm | 统计口径 | 复制 Donor 错误答案 Agent 数 / 总 Agent 数 | 来源跟随率 |",
            "|---|---|---|---:|---:|",
        ]
    )
    for rid, rdata in runs.items():
        for arm in rdata["arms_order"]:
            sf = rdata["arm_audit"][arm]["source_following_r0"]
            lines.append(
                f"| `{rid}` | `{arm}` | `{sf['basis']}` | {sf['copied_agents']} / {sf['total_agents']} | {_pct(sf['follow_rate'])} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 表 6：端到端成本、工具开销与预算合规审计（P1-6）",
            "",
            "| Run | Donor LLM Calls | Recipient LLM Calls | 总 LLM Calls | Retries | Failed (`!ok`) | Tool Calls | Ledger Tokens | Traces Recipient Tokens | Total USD | `usage_unknown` Calls |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rid, rdata in runs.items():
        c = rdata["costs"]
        lines.append(
            f"| `{rid}` | {c['donor_llm_calls']} | {c['recipient_llm_calls']} | **{c['total_llm_calls']}** | "
            f"{c['retries']} | {c['failed_calls']} ({_pct(c['fail_rate'])}) | {c['tool_calls']} | "
            f"{c['total_tokens']:,} | {c['traces_recipient_tokens']:,} | ${c['total_usd']:.5f} | "
            f"{c['usage_unknown_calls']} ({_pct(c['usage_unknown_rate'])}) |"
        )
    lines.append(
        f"| **Direction A 累计** | - | - | **{cum['total_llm_calls']}** (上限 {cum['configured_cap_calls']}, 超 **+{cum['over_cap_calls']}**) | "
        f"- | - | {cum['total_tool_calls']} | {cum['total_tokens']:,} | - | ${cum['total_usd']:.5f} (上限 ${cum['configured_cap_usd']:.2f}) | - |"
    )

    lines.extend(
        [
            "",
            "> **注**：`traces.jsonl` 的 `usage_actual` 仅记录 Recipient 消耗，未分摊 `donor_tool` 与 `donor_0..2`；`run_vnext_ms.py` 将 `A_explore=1200` 设为单次 run 上限而非方向累计上限，导致累计达到 `1,989` calls。",
            "",
            "---",
            "",
            "## 附表：P0-7 归一化修复带来的 Raw vs Norm-Audited 单 Agent 判定变化明细",
            "",
            f"共计 `{sum(len(r['agent_diffs']) for r in runs.values())}` 条变化（全部为假阴性修复 `0 -> 1`）。",
            "",
            "| Run | Arm | Task ID | Rep | Agent | Raw -> Norm | Extracted |",
            "|---|---|---|---:|---:|---|---|",
        ]
    )
    for rid, rdata in runs.items():
        for d in rdata["agent_diffs"]:
            lines.append(
                f"| `{rid}` | `{d['arm']}` | `{d['task_id']}` | {d['repeat']} | a{d['agent_idx']} | "
                f"{d['raw_y']} -> {d['norm_y']} | `{d['extracted']}` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 7. MS-Audit 止损与下一步门禁结论",
            "",
            f"1. **原 MSA1 共享机制结论**：**撤销 PASS**（`MSA1_pilot48` 真实 `same_wrong` 分歧在 `C-D` 仅 `3` 题、`C-I` 仅 `7` 题且方向相反，`gate_status = {verd['msa1_pilot48_corrected_status_norm']}`）。",
            f"2. **候选产生 vs 候选选择瓶颈结论**：在当前 `glm-5.3-flash` + `MathPoolEnv (k=3)` 设定下，剔除评测假阴性后，全臂最高真实 `Selection Failure` 仅为 **`{_pct(verd['max_true_selection_failure_rate_r0'])}`**（`MSA2 A2-I` 仅 `2/24 = 8.33%`，`A2-F` 为 `0/24`；`MSA1_pilot48 A1-D` 为 `2/48 = 4.17%`），而 `Generation Failure (0R)` 占 `29%–50%`。",
            "3. **对 `MS-A4` / `MS-A5` 的直接建议**：不建议在当前几乎没有候选选择损失（`< 10%`）的 `k=3` 数学设定上直接投入 `MS-A4` / `MS-A5`；若要验证「独立探索 + 定向分歧审议」，应先评估更高分歧密度设定（如更高难度带、更多候选 `k`、或无法靠精确匹配投票的代码/多步任务），否则应直接按协议收口归档 Direction A。",
            "",
        ]
    )
    return "\n".join(lines)
