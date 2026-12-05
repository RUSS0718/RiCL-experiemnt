"""Evaluation metrics, paired statistical tests, and Phase 1 Go/No-Go gate checks for RiCL-v0.6."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest

from ricl_experiment.evaluation.trustworthy import (
    TrustworthyItem,
    compute_risk_coverage_curve,
    paired_group_bootstrap_ci,
)
from ricl_experiment.motivation_v5.ms1_censored import compute_auroc


def _probe_call_tokens(rec: Mapping[str, Any]) -> list[int]:
    out: list[int] = []
    for c in rec.get("calls") or ():
        role = str(c.get("role") or "")
        if role.startswith(("probe_2a", "probe_2b", "blind_check")):
            out.append(int(c.get("total_tokens") or 0))
    return out


def evaluate_v06_records(
    records: Sequence[Mapping[str, Any]],
    *,
    group_key_map: Mapping[str, str] | None = None,
    initial_pools: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    k0: int = 4,
) -> dict[str, Any]:
    """Compute Accuracy, Tokens, NCG/1k, AURC, AUROC, Risk@80%, R->W, and probe stats."""
    n = len(records)
    if n == 0:
        return {"n": 0}

    gmap = group_key_map or {}
    items: list[TrustworthyItem] = []
    confs: list[float] = []
    errs: list[int] = []
    toks: list[int] = []
    extra_toks: list[int] = []
    probe_call_toks: list[int] = []
    exec_attempts = 0
    exec_successes = 0
    r_to_w = 0
    w_to_r = 0
    had_good_route = 0
    good_route_lost = 0
    by_reg: dict[str, list[Mapping[str, Any]]] = defaultdict(list)

    for rec in records:
        pid = str(rec["problem_id"])
        qgid = str(gmap.get(pid) or rec.get("question_group_id") or pid)
        ans = rec.get("final_answer")
        has_ans = isinstance(ans, str) and bool(ans.strip())
        corr = bool(rec.get("final_correct") if "final_correct" in rec else rec.get("correct"))
        conf = float(rec.get("final_confidence") if "final_confidence" in rec else rec.get("confidence", 0.0))
        tot_t = int(rec.get("total_tokens") or 0)
        ext_t = int(rec.get("extra_tokens") or 0)
        items.append(TrustworthyItem(pid, qgid, str(rec.get("condition") or "RiCL_v0.6"), has_ans, corr, conf, tot_t))
        confs.append(conf)
        errs.append(0 if corr else 1)
        toks.append(tot_t)
        extra_toks.append(ext_t)
        exec_attempts += int(rec.get("probe_exec_attempts") or 0)
        exec_successes += int(rec.get("probe_exec_successes") or 0)
        probe_call_toks.extend(_probe_call_tokens(rec))
        if rec.get("r_to_w"):
            r_to_w += 1
        if rec.get("w_to_r"):
            w_to_r += 1
        if initial_pools and pid in initial_pools:
            init_sub = initial_pools[pid][:k0]
            if any(bool(t.get("correct")) for t in init_sub):
                had_good_route += 1
                if not corr:
                    good_route_lost += 1
        by_reg[str(rec.get("regime") or "unknown")].append(rec)

    curve = compute_risk_coverage_curve(items, coverage_grid=(0.80,))
    auroc = compute_auroc(confs, errs)
    n_corr = sum(1 for e in errs if e == 0)
    init_corr = sum(1 for r in records if r.get("initial_majority_correct"))
    tot_tok_sum = sum(toks)
    ext_tok_sum = sum(extra_toks)
    acc = n_corr / n
    init_acc = init_corr / n

    regime_summary: dict[str, dict[str, Any]] = {}
    for reg, rows in sorted(by_reg.items()):
        rn = len(rows)
        rc = sum(1 for r in rows if (r.get("final_correct") if "final_correct" in r else r.get("correct")))
        ri = sum(1 for r in rows if r.get("initial_majority_correct"))
        regime_summary[reg] = {
            "n": rn,
            "init_acc": round(ri / rn, 4),
            "final_acc": round(rc / rn, 4),
            "r_to_w": sum(1 for r in rows if r.get("r_to_w")),
            "w_to_r": sum(1 for r in rows if r.get("w_to_r")),
            "mean_tokens": round(sum(int(r.get("total_tokens") or 0) for r in rows) / rn, 1),
        }

    return {
        "n": n,
        "correct_count": n_corr,
        "init_accuracy": round(init_acc, 4),
        "accuracy": round(acc, 4),
        "net_gain_pp": round(100.0 * (acc - init_acc), 2),
        "mean_tokens": round(tot_tok_sum / n, 1),
        "median_tokens": round(float(np.median(toks)), 1),
        "mean_extra_tokens": round(ext_tok_sum / n, 1),
        "ncg_1k": round(n_corr / (tot_tok_sum / 1000.0), 5) if tot_tok_sum > 0 else 0.0,
        "net_gain_per_1k_extra": round(
            (n_corr - init_corr) / (ext_tok_sum / 1000.0), 5
        ) if ext_tok_sum > 0 else 0.0,
        "aurc": round(float(curve["aurc"]), 5),
        "e_aurc": round(float(curve["e_aurc"]), 5),
        "auroc": round(float(auroc), 4) if auroc is not None else None,
        "risk_at_80": curve["grid"].get("0.80", {}).get("selective_risk"),
        "r_to_w_count": r_to_w,
        "r_to_w_rate": round(r_to_w / n, 4),
        "w_to_r_count": w_to_r,
        "had_good_route_count": had_good_route,
        "good_route_lost": good_route_lost,
        "probe_exec_attempts": exec_attempts,
        "probe_exec_successes": exec_successes,
        "probe_exec_ok_rate": round(exec_successes / exec_attempts, 4) if exec_attempts > 0 else None,
        "median_probe_tokens": round(float(np.median(probe_call_toks)), 1) if probe_call_toks else None,
        "mean_probe_tokens": round(float(np.mean(probe_call_toks)), 1) if probe_call_toks else None,
        "by_regime": regime_summary,
    }


def compare_paired_v06(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    *,
    group_key_map: Mapping[str, str] | None = None,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Paired accuracy & token comparison (A minus B) using question_group_id bootstrap + McNemar."""
    gmap = group_key_map or {}
    map_a = {str(r["problem_id"]): r for r in records_a}
    map_b = {str(r["problem_id"]): r for r in records_b}
    shared = sorted(set(map_a) & set(map_b))
    if not shared:
        return {"n_shared": 0}

    def _to_item(r: Mapping[str, Any], cond: str) -> TrustworthyItem:
        pid = str(r["problem_id"])
        ans = r.get("final_answer")
        corr = bool(r.get("final_correct") if "final_correct" in r else r.get("correct"))
        conf = float(r.get("final_confidence") if "final_confidence" in r else r.get("confidence", 0.0))
        return TrustworthyItem(
            pid, str(gmap.get(pid) or pid), cond, isinstance(ans, str) and bool(ans.strip()),
            corr, conf, int(r.get("total_tokens") or 0),
        )

    items_a = [_to_item(map_a[p], "A") for p in shared]
    items_b = [_to_item(map_b[p], "B") for p in shared]
    boot = paired_group_bootstrap_ci(
        items_a,
        items_b,
        lambda seq: 100.0 * sum(1 for x in seq if x.correct) / max(1, len(seq)),
        n_boot=n_boot,
    )
    n10 = sum(1 for ia, ib in zip(items_a, items_b) if ia.correct and not ib.correct)
    n01 = sum(1 for ia, ib in zip(items_a, items_b) if (not ia.correct) and ib.correct)
    mcn_p = float(binomtest(min(n10, n01), n=n10 + n01, p=0.5).pvalue) if (n10 + n01) > 0 else 1.0
    mean_tok_a = sum(it.total_tokens for it in items_a) / len(shared)
    mean_tok_b = sum(it.total_tokens for it in items_b) / len(shared)
    return {
        "n_shared": len(shared),
        "acc_a": round(sum(1 for x in items_a if x.correct) / len(shared), 4),
        "acc_b": round(sum(1 for x in items_b if x.correct) / len(shared), 4),
        "diff_pp": round(float(boot["diff"]), 2),
        "ci95_pp": [round(float(boot["ci_low"]), 2), round(float(boot["ci_high"]), 2)],
        "bootstrap_p": round(float(boot["p_value"]), 4),
        "mcnemar_n10": n10,
        "mcnemar_n01": n01,
        "mcnemar_p": round(mcn_p, 4),
        "mean_tokens_a": round(mean_tok_a, 1),
        "mean_tokens_b": round(mean_tok_b, 1),
        "token_diff": round(mean_tok_a - mean_tok_b, 1),
    }


def evaluate_phase1_gates(
    v06_records: Sequence[Mapping[str, Any]],
    slice_buckets: Mapping[str, str],
    *,
    resample_records: Sequence[Mapping[str, Any]] = (),
    cross_risc_records: Sequence[Mapping[str, Any]] = (),
    canaries: tuple[str, ...] = ("beyondaime__011", "omnimath__test_03687"),
    require_canary_triggered: bool = True,
) -> dict[str, Any]:
    """Evaluate strict Phase 1 Go/No-Go gates forbidding missing baselines, untriggered controls/canaries, or mixed 2B/2C."""
    overall = evaluate_v06_records(v06_records)
    by_pid = {str(r["problem_id"]): r for r in v06_records}

    ctrl_recs = [r for r in v06_records if slice_buckets.get(str(r["problem_id"])) == "Control"]
    s2a_recs = [r for r in v06_records if slice_buckets.get(str(r["problem_id"])) == "2A-Wrong"]
    s2b_recs = [r for r in v06_records if slice_buckets.get(str(r["problem_id"])) == "2B-Wrong"]
    s2c_recs = [r for r in v06_records if slice_buckets.get(str(r["problem_id"])) == "2C-Deadlock"]

    exec_attempts = int(overall.get("probe_exec_attempts") or 0)
    exec_ok_rate = float(overall.get("probe_exec_ok_rate") or 0.0)
    med_probe_tok = float(overall.get("median_probe_tokens") or 0.0)
    gate1 = (exec_attempts > 0) and (exec_ok_rate >= 0.85) and (0.0 < med_probe_tok <= 3000.0)

    def _triggered(rec: Mapping[str, Any]) -> bool:
        return (str(rec.get("regime")) != "clean") and (int(rec.get("probe_exec_attempts") or 0) > 0)

    ctrl_triggered = sum(1 for r in ctrl_recs if _triggered(r))
    ctrl_r2w = sum(1 for r in ctrl_recs if r.get("r_to_w"))
    canary_present = {cid: (cid in by_pid) for cid in canaries}
    canary_triggered = {cid: (_triggered(by_pid[cid]) if cid in by_pid else False) for cid in canaries}
    canary_r2w = {
        cid: (bool(by_pid[cid].get("r_to_w")) if cid in by_pid else None) for cid in canaries
    }
    canaries_ok = all(canary_present.values()) and (
        not require_canary_triggered or all(canary_triggered.values())
    )
    gate2 = (
        (len(ctrl_recs) > 0)
        and (ctrl_triggered == len(ctrl_recs))
        and (ctrl_r2w == 0)
        and canaries_ok
        and not any(v is True for v in canary_r2w.values())
    )

    s2a_ids = {str(r["problem_id"]) for r in s2a_recs}
    res_2a = [r for r in resample_records if str(r["problem_id"]) in s2a_ids]
    cr_2a = [r for r in cross_risc_records if str(r["problem_id"]) in s2a_ids]
    vs_res = compare_paired_v06(s2a_recs, res_2a) if res_2a else {"n_shared": 0}
    vs_cr = compare_paired_v06(s2a_recs, cr_2a) if cr_2a else {"n_shared": 0}
    acc_2a = sum(1 for r in s2a_recs if r.get("final_correct")) / max(1, len(s2a_recs))
    has_full_res = bool(res_2a) and int(vs_res.get("n_shared", 0)) == len(s2a_recs)
    has_full_cr = bool(cr_2a) and int(vs_cr.get("n_shared", 0)) == len(s2a_recs)
    gate3 = (
        len(s2a_recs) > 0
        and has_full_res
        and has_full_cr
        and float(vs_res.get("diff_pp", 0.0)) > 0.0
        and float(vs_cr.get("diff_pp", 0.0)) > 0.0
    )

    conv_2b = sum(1 for r in s2b_recs if r.get("w_to_r")) - sum(1 for r in s2b_recs if r.get("r_to_w"))
    conv_2c = sum(1 for r in s2c_recs if r.get("w_to_r")) - sum(1 for r in s2c_recs if r.get("r_to_w"))
    conv_2b2c = conv_2b + conv_2c
    overall_ncg = float(overall.get("net_gain_per_1k_extra", 0.0))
    gate4_2b_ok = len(s2b_recs) > 0 and conv_2b > 0
    gate4_2c_ok = len(s2c_recs) > 0 and conv_2c > 0
    gate4 = (
        gate4_2b_ok
        and gate4_2c_ok
        and (float(overall.get("net_gain_pp", 0.0)) > 0.0)
        and (overall_ncg > 0.0)
    )

    return {
        "all_gates_green": bool(gate1 and gate2 and gate3 and gate4),
        "gate1_probe_exec": {
            "passed": gate1,
            "exec_attempts": exec_attempts,
            "exec_ok_rate": exec_ok_rate,
            "median_probe_tokens": med_probe_tok,
        },
        "gate2_zero_r_to_w": {
            "passed": gate2,
            "n_controls": len(ctrl_recs),
            "ctrl_triggered_count": ctrl_triggered,
            "control_r_to_w": ctrl_r2w,
            "canary_present": canary_present,
            "canary_triggered": canary_triggered,
            "canary_r_to_w": canary_r2w,
        },
        "gate3_2a_arbitration": {
            "passed": gate3,
            "n_2a_wrong": len(s2a_recs),
            "has_full_resample_baseline": has_full_res,
            "has_full_cross_risc_baseline": has_full_cr,
            "acc_2a": round(acc_2a, 4),
            "vs_resample": vs_res,
            "vs_cross_risc": vs_cr,
        },
        "gate4_2b2c_ncg": {
            "passed": gate4,
            "n_2b": len(s2b_recs),
            "net_conversions_2b": conv_2b,
            "passed_2b": gate4_2b_ok,
            "n_2c": len(s2c_recs),
            "net_conversions_2c": conv_2c,
            "passed_2c": gate4_2c_ok,
            "n_2b_2c": len(s2b_recs) + len(s2c_recs),
            "net_conversions_2b2c": conv_2b2c,
            "overall_net_gain_pp": overall.get("net_gain_pp"),
            "overall_net_gain_per_1k_extra": overall_ncg,
        },
        "overall": overall,
    }
