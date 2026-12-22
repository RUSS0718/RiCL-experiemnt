"""MS3: Risk-Repairability Decoupling & Utility-Driven Budget Allocation (Zero-API Offline Replay)."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from .grading import cluster_valid_answers
from .ms2_repair import MODEL_CONFIGS

NON_ZERO_ACTIONS = (
    "extra_cot",
    "budget_sc",
    "minimal_patch",
    "answer_recovery",
    "tool_refutation",
    "strategy_switch",
    "reflection",
)

BUDGET_TIERS_K = (8, 16, 32)


def compute_arm_f_k2_risk(record: dict[str, Any]) -> dict[str, Any]:
    """Compute zero-parameter Arm F risk score strictly from K=2 observable checkpoint."""
    r1, r2 = record["r1"], record["r2"]
    answers = [r1.get("extracted_answer"), r2.get("extracted_answer")]
    clust = cluster_valid_answers(answers)
    c1 = int(clust["c1"])
    c2 = int(clust["c2"])
    has_answer = clust["majority_answer"] is not None

    n_censored = 0
    n_trunc_len = 0
    k2_tokens = 0
    for rk in (r1, r2):
        u = rk.get("usage") or {}
        k2_tokens += int(u.get("total_tokens", 0))
        fr = str(u.get("finish_reason") or "")
        trunc = bool(rk.get("truncated")) or fr == "length"
        ans = rk.get("extracted_answer")
        no_ans = not (isinstance(ans, str) and ans.strip())
        if trunc:
            n_trunc_len += 1
        if trunc or no_ans:
            n_censored += 1

    conf_f = (
        max(0.0, min(1.0, 0.5 + 0.5 * ((c1 - c2 - n_censored) / 2.0)))
        if has_answer
        else 0.0
    )
    risk_f = 1.0 - conf_f
    return {
        "conf_f": round(conf_f, 4),
        "risk_f": round(risk_f, 4),
        "trunc_ratio": round(n_censored / 2.0, 4),
        "trunc_len_ratio": round(n_trunc_len / 2.0, 4),
        "k2_tokens": k2_tokens,
    }


def _group_fold(group_id: str, n_folds: int = 5) -> int:
    h = hashlib.sha256(group_id.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") % n_folds


def _enrich_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for rec in records:
        rf = compute_arm_f_k2_risk(rec)
        base_r = 1 if rec.get("baseline_outcome") == "R" else 0
        best_net = 0
        best_ncg = 0.0
        for act in NON_ZERO_ACTIONS:
            a = rec["actions"].get(act, {})
            if not a.get("applicable"):
                continue
            aft_r = 1 if a.get("outcome") == "R" else 0
            net = aft_r - base_r
            tok = int(a.get("extra_tokens", 0))
            ncg = net / (tok / 1000.0) if tok > 0 else 0.0
            if net > best_net:
                best_net = net
            if ncg > best_ncg:
                best_ncg = ncg
        bsc = rec["actions"].get("budget_sc", {})
        bsc_net = (1 if bsc.get("outcome") == "R" else 0) - base_r
        bsc_tok = int(bsc.get("extra_tokens", 0))
        bsc_ncg = bsc_net / (bsc_tok / 1000.0) if bsc_tok > 0 else 0.0
        enriched.append({
            **rec,
            **rf,
            "base_r": base_r,
            "bsc_net": bsc_net,
            "bsc_ncg_1k": bsc_ncg,
            "best_net": best_net,
            "best_ncg_1k": best_ncg,
        })
    return enriched


def compute_risk_quintiles(enriched: list[dict[str, Any]]) -> dict[str, Any]:
    """Slice problems into 5 risk-sorted groups and test risk vs repair-utility decoupling."""
    if not enriched:
        return {"quintiles": [], "spearman_risk_vs_bsc_net": {}, "spearman_risk_vs_best_ncg": {}}

    # Sort by Arm F risk ascending, tie-breaking by truncation ratio and K=2 tokens
    order = sorted(
        range(len(enriched)),
        key=lambda i: (enriched[i]["risk_f"], enriched[i]["trunc_ratio"], enriched[i]["k2_tokens"]),
    )
    chunks = np.array_split(np.array(order, dtype=int), 5)
    quintiles: list[dict[str, Any]] = []
    for q_idx, idxs in enumerate(chunks, start=1):
        if len(idxs) == 0:
            continue
        sub = [enriched[int(i)] for i in idxs]
        n = len(sub)
        err_rate = sum(1 - r["base_r"] for r in sub) / n
        bsc_gain = 100.0 * sum(r["bsc_net"] for r in sub) / n
        bsc_damage = sum(
            1 for r in sub if r["base_r"] == 1 and r["actions"].get("budget_sc", {}).get("outcome") != "R"
        ) / n
        bsc_tok = sum(int(r["actions"].get("budget_sc", {}).get("extra_tokens", 0)) for r in sub)
        bsc_ncg = sum(r["bsc_net"] for r in sub) / (bsc_tok / 1000.0) if bsc_tok > 0 else 0.0
        best_gain = 100.0 * sum(r["best_net"] for r in sub) / n
        mean_best_ncg = float(np.mean([r["best_ncg_1k"] for r in sub]))
        quintiles.append({
            "quintile": f"Q{q_idx}",
            "n": n,
            "mean_risk_f": round(float(np.mean([r["risk_f"] for r in sub])), 4),
            "error_rate": round(err_rate, 4),
            "bsc_net_gain_pp": round(bsc_gain, 2),
            "bsc_false_damage_rate": round(bsc_damage, 4),
            "bsc_ncg_1k": round(bsc_ncg, 4),
            "oracle_best_gain_pp": round(best_gain, 2),
            "mean_best_ncg_1k": round(mean_best_ncg, 4),
        })

    risks = [r["risk_f"] for r in enriched]
    bsc_nets = [r["bsc_net"] for r in enriched]
    best_ncgs = [r["best_ncg_1k"] for r in enriched]
    rho_bsc, p_bsc = spearmanr(risks, bsc_nets) if len(set(risks)) > 1 and len(set(bsc_nets)) > 1 else (0.0, 1.0)
    rho_best, p_best = spearmanr(risks, best_ncgs) if len(set(risks)) > 1 and len(set(best_ncgs)) > 1 else (0.0, 1.0)

    return {
        "quintiles": quintiles,
        "spearman_risk_vs_bsc_net": {
            "rho": round(float(0.0 if np.isnan(rho_bsc) else rho_bsc), 4),
            "p_value": round(float(1.0 if np.isnan(p_bsc) else p_bsc), 4),
        },
        "spearman_risk_vs_best_ncg": {
            "rho": round(float(0.0 if np.isnan(rho_best) else rho_best), 4),
            "p_value": round(float(1.0 if np.isnan(p_best) else p_best), 4),
        },
    }


def _estimate_oof_utilities(
    enriched: list[dict[str, Any]],
    *,
    prior_strength: float = 3.0,
) -> list[dict[str, dict[str, float]]]:
    """Grouped 5-fold OOF utility estimator using observable (obs_state, action) only.

    Utility(s, a) = E[W->R + U->R - R->W|U | s, a] / E[extra_tokens_k | s, a]
    """
    folds = [_group_fold(str(r.get("question_group_id") or r["problem_id"]), 5) for r in enriched]
    oof_preds: list[dict[str, dict[str, float]]] = [{} for _ in enriched]

    for idx, rec in enumerate(enriched):
        test_fold = folds[idx]
        train = [enriched[j] for j in range(len(enriched)) if folds[j] != test_fold]
        if not train:
            train = [enriched[j] for j in range(len(enriched)) if j != idx] or enriched

        # Empirical-Bayes action priors across all states in train
        act_stats: dict[str, list[tuple[int, int]]] = defaultdict(list)
        st_act_stats: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
        for tr in train:
            st_tr = tr["obs_state"]
            base_tr = tr["base_r"]
            for act in NON_ZERO_ACTIONS:
                ao = tr["actions"].get(act, {})
                if not ao.get("applicable"):
                    continue
                net_tr = (1 if ao.get("outcome") == "R" else 0) - base_tr
                tok_tr = max(1, int(ao.get("extra_tokens", 0)))
                act_stats[act].append((net_tr, tok_tr))
                st_act_stats[(st_tr, act)].append((net_tr, tok_tr))

        st_i = rec["obs_state"]
        for act in NON_ZERO_ACTIONS:
            if not rec["actions"].get(act, {}).get("applicable"):
                continue
            g_rows = act_stats.get(act, [])
            g_net = float(np.mean([x[0] for x in g_rows])) if g_rows else 0.0
            g_tok = float(np.mean([x[1] for x in g_rows])) if g_rows else 8000.0
            c_rows = st_act_stats.get((st_i, act), [])
            n_c = len(c_rows)
            sum_net = sum(x[0] for x in c_rows)
            sum_tok = sum(x[1] for x in c_rows)
            exp_delta = (sum_net + prior_strength * g_net) / (n_c + prior_strength)
            exp_tok = (sum_tok + prior_strength * g_tok) / (n_c + prior_strength)
            exp_tok_k = max(0.5, exp_tok / 1000.0)
            oof_preds[idx][act] = {
                "exp_delta": float(exp_delta),
                "exp_tokens": float(exp_tok),
                "utility_1k": float(exp_delta / exp_tok_k),
            }
    return oof_preds


def _pick_single_action_within_budget(
    enriched: list[dict[str, Any]],
    priorities: list[tuple[int, str]],
    budget_tokens: int,
) -> dict[str, Any]:
    """Execute one-step greedy allocation from `(idx, action)` priority pairs within global budget."""
    chosen: dict[int, str] = {}
    spent = 0
    for idx, act in priorities:
        if idx in chosen:
            continue
        a_obj = enriched[idx]["actions"].get(act, {})
        if not a_obj.get("applicable"):
            continue
        cost = int(a_obj.get("extra_tokens", 0))
        if spent + cost <= budget_tokens:
            chosen[idx] = act
            spent += cost

    n = len(enriched)
    n_correct = 0
    n_base_correct = 0
    for idx, rec in enumerate(enriched):
        n_base_correct += rec["base_r"]
        if idx in chosen:
            act = chosen[idx]
            n_correct += 1 if rec["actions"][act]["outcome"] == "R" else 0
        else:
            n_correct += rec["base_r"]

    acc = n_correct / n if n else 0.0
    base_acc = n_base_correct / n if n else 0.0
    net_gain = n_correct - n_base_correct
    ncg_1k = net_gain / (spent / 1000.0) if spent > 0 else 0.0
    return {
        "n": n,
        "n_intervened": len(chosen),
        "acc_after": round(acc, 4),
        "acc_before": round(base_acc, 4),
        "net_gain_pp": round(100.0 * (acc - base_acc), 2),
        "extra_tokens_total": spent,
        "mean_extra_tokens": round(spent / n, 1) if n else 0.0,
        "budget_utilization": round(spent / budget_tokens, 4) if budget_tokens > 0 else 0.0,
        "ncg_1k": round(ncg_1k, 4),
    }


def run_ms3_replay_for_model(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Run MS3 quintile decoupling + OOF Utility-First replay at +8k/+16k/+32k budgets."""
    enriched = _enrich_records(records)
    n = len(enriched)
    quintile_info = compute_risk_quintiles(enriched)
    oof_utils = _estimate_oof_utilities(enriched)

    # Identify Best Static Action among universal actions (applicable to all problems)
    universal_actions = ("extra_cot", "budget_sc")
    static_scores: dict[str, float] = {}
    for act in universal_actions:
        nets = []
        for rec in enriched:
            ao = rec["actions"].get(act, {})
            if ao.get("applicable"):
                nets.append((1 if ao.get("outcome") == "R" else 0) - rec["base_r"])
            else:
                nets.append(0)
        static_scores[act] = float(np.mean(nets)) if nets else 0.0
    best_static_act = max(static_scores, key=lambda a: static_scores[a])

    tier_results: dict[str, Any] = {}
    utility_wins_tiers = 0
    for b_k in BUDGET_TIERS_K:
        total_budget = b_k * 1000 * n

        # Arm A: Uniform — give every problem an equal-budget universal intervention (extra_cot if <= per_cap, else budget_sc/extra_cot in canonical order)
        per_cap = b_k * 1000
        arm_a_order = []
        for idx, rec in enumerate(enriched):
            cot_tok = int(rec["actions"].get("extra_cot", {}).get("extra_tokens", 10**9))
            bsc_tok = int(rec["actions"].get("budget_sc", {}).get("extra_tokens", 10**9))
            if cot_tok <= per_cap:
                arm_a_order.append((idx, "extra_cot"))
            elif bsc_tok <= per_cap:
                arm_a_order.append((idx, "budget_sc"))
            else:
                arm_a_order.append((idx, "extra_cot"))
        arm_a = _pick_single_action_within_budget(enriched, arm_a_order, total_budget)

        # Arm B: Random (200 seeds: random problem permutation, random applicable non-zero action)
        rng = random.Random(42)
        b_accs, b_toks, b_ncgs, b_ints = [], [], [], []
        for _ in range(200):
            idxs = list(range(n))
            rng.shuffle(idxs)
            r_pairs = []
            for idx in idxs:
                app_acts = [a for a in NON_ZERO_ACTIONS if enriched[idx]["actions"].get(a, {}).get("applicable")]
                if app_acts:
                    r_pairs.append((idx, rng.choice(app_acts)))
            rb = _pick_single_action_within_budget(enriched, r_pairs, total_budget)
            b_accs.append(rb["acc_after"])
            b_toks.append(rb["extra_tokens_total"])
            b_ncgs.append(rb["ncg_1k"])
            b_ints.append(rb["n_intervened"])
        arm_b = {
            "n": n,
            "n_intervened": round(float(np.mean(b_ints)), 1),
            "acc_after": round(float(np.mean(b_accs)), 4),
            "acc_before": arm_a["acc_before"],
            "net_gain_pp": round(100.0 * (float(np.mean(b_accs)) - arm_a["acc_before"]), 2),
            "extra_tokens_total": int(round(float(np.mean(b_toks)))),
            "mean_extra_tokens": round(float(np.mean(b_toks)) / n, 1) if n else 0.0,
            "budget_utilization": round(float(np.mean(b_toks)) / total_budget, 4) if total_budget > 0 else 0.0,
            "ncg_1k": round(float(np.mean(b_ncgs)), 4),
        }

        # Arm C: Risk-First (Arm F risk descending -> budget_sc)
        risk_idx = sorted(range(n), key=lambda i: (-enriched[i]["risk_f"], -enriched[i]["trunc_ratio"], i))
        arm_c = _pick_single_action_within_budget(enriched, [(i, "budget_sc") for i in risk_idx], total_budget)

        # Arm D: Truncation-First (trunc_ratio descending -> budget_sc)
        trunc_idx = sorted(range(n), key=lambda i: (-enriched[i]["trunc_ratio"], -enriched[i]["trunc_len_ratio"], i))
        arm_d = _pick_single_action_within_budget(enriched, [(i, "budget_sc") for i in trunc_idx], total_budget)

        # Arm E: Best Static Action (canonical order)
        arm_e = _pick_single_action_within_budget(enriched, [(i, best_static_act) for i in range(n)], total_budget)

        # Arm F: Utility-First (strictly OOF estimated Utility = E[delta]/E[tok_k] descending, only E[delta] > 0)
        util_pairs: list[tuple[float, int, str]] = []
        for idx in range(n):
            for act, pred in oof_utils[idx].items():
                if pred["exp_delta"] > 0.0:
                    util_pairs.append((pred["utility_1k"], idx, act))
        util_pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
        arm_f = _pick_single_action_within_budget(enriched, [(i, a) for _, i, a in util_pairs], total_budget)

        # Arm G: Oracle (hindsight positive repairs sorted by lowest extra tokens first)
        oracle_pairs: list[tuple[float, int, str]] = []
        for idx, rec in enumerate(enriched):
            for act in NON_ZERO_ACTIONS:
                ao = rec["actions"].get(act, {})
                if not ao.get("applicable"):
                    continue
                net = (1 if ao.get("outcome") == "R" else 0) - rec["base_r"]
                if net > 0:
                    tok_k = max(0.25, int(ao.get("extra_tokens", 0)) / 1000.0)
                    oracle_pairs.append((net / tok_k, idx, act))
        oracle_pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
        arm_g = _pick_single_action_within_budget(enriched, [(i, a) for _, i, a in oracle_pairs], total_budget)

        non_oracle = {"A_Uniform": arm_a, "B_Random": arm_b, "C_RiskFirst": arm_c, "D_TruncFirst": arm_d, "E_BestStatic": arm_e}
        strongest_name = max(non_oracle, key=lambda k: non_oracle[k]["acc_after"])
        strongest_acc = non_oracle[strongest_name]["acc_after"]
        strongest_tok = non_oracle[strongest_name]["extra_tokens_total"]
        diff_vs_strongest_pp = round(100.0 * (arm_f["acc_after"] - strongest_acc), 2)
        tok_savings_vs_strongest_pct = (
            round(100.0 * (strongest_tok - arm_f["extra_tokens_total"]) / strongest_tok, 2)
            if strongest_tok > 0
            else 0.0
        )
        beats_acc = diff_vs_strongest_pp >= 3.0
        beats_cost = (arm_f["acc_after"] >= strongest_acc - 0.005) and (tok_savings_vs_strongest_pct >= 15.0)
        tier_pass = beats_acc or beats_cost
        if tier_pass:
            utility_wins_tiers += 1

        tier_results[f"+{b_k}k"] = {
            "total_budget_tokens": total_budget,
            "arms": {
                **non_oracle,
                "F_UtilityFirst": arm_f,
                "G_Oracle": arm_g,
            },
            "strongest_non_oracle": strongest_name,
            "diff_vs_strongest_pp": diff_vs_strongest_pp,
            "tok_savings_vs_strongest_pct": tok_savings_vs_strongest_pct,
            "oracle_gap_pp": round(100.0 * (arm_g["acc_after"] - arm_f["acc_after"]), 2),
            "utility_first_passes_tier": tier_pass,
        }

    # Check decoupling: Spearman <= 0.3 or Q5 gain < best quintile gain
    qs = quintile_info["quintiles"]
    q_gains = [q["bsc_net_gain_pp"] for q in qs] if qs else [0.0]
    decoupled = bool(qs and qs[-1]["bsc_net_gain_pp"] < max(q_gains))
    verdict = "GO" if utility_wins_tiers >= 2 else "NO-GO"

    return {
        "n_problems": n,
        "best_static_action": best_static_act,
        "decoupling": quintile_info,
        "risk_repair_decoupled_in_quintiles": decoupled,
        "tiers": tier_results,
        "tiers_won_by_utility_first": utility_wins_tiers,
        "verdict": verdict,
    }


def run_ms3_offline(out_dir: Path, models: list[str] | None = None) -> dict[str, Any]:
    """Run MS3 offline allocation replay across completed MS2 models and emit MS3_REPORT.md."""
    ms2_root = out_dir / "ms2"
    ms3_root = out_dir / "ms3"
    ms3_root.mkdir(parents=True, exist_ok=True)
    target_models = models or list(MODEL_CONFIGS.keys())

    per_model: dict[str, Any] = {}
    pooled_recs: list[dict[str, Any]] = []
    lines = ["# MS3 Report: Risk-Repairability Decoupling & Allocation Replay", ""]

    for model in target_models:
        tag = model.replace(".", "_")
        r_path = ms2_root / tag / "repair_results.jsonl"
        h_path = ms2_root / tag / "harvest.jsonl"
        if not r_path.exists():
            continue
        harvest_map: dict[str, dict[str, Any]] = {}
        if h_path.exists():
            for line in h_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    hr = json.loads(line)
                    harvest_map[hr["problem_id"]] = hr
        recs = []
        for line in r_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rr = json.loads(line)
            hr = harvest_map.get(rr["problem_id"], {})
            if "r1" not in rr and "r1" in hr:
                rr["r1"] = hr["r1"]
            if "r2" not in rr and "r2" in hr:
                rr["r2"] = hr["r2"]
            if "question_group_id" not in rr and "question_group_id" in hr:
                rr["question_group_id"] = hr["question_group_id"]
            recs.append(rr)
        if not recs:
            continue
        pooled_recs.extend(recs)
        res = run_ms3_replay_for_model(recs)
        per_model[model] = res
        lines.extend([
            f"## Model: `{model}` (`n={res['n_problems']}`, Best Static: `{res['best_static_action']}`, Verdict: **`{res['verdict']}`**)",
            "",
            f"- Risk vs Budget-SC Net Gain Spearman rho = `{res['decoupling']['spearman_risk_vs_bsc_net'].get('rho')}` (p=`{res['decoupling']['spearman_risk_vs_bsc_net'].get('p_value')}`)",
            f"- Risk vs Best NCG_1k Spearman rho = `{res['decoupling']['spearman_risk_vs_best_ncg'].get('rho')}` (p=`{res['decoupling']['spearman_risk_vs_best_ncg'].get('p_value')}`)",
            "",
            "| Quintile | n | Mean Risk | Err Rate | Budget-SC Gain (pp) | False Damage | Budget-SC NCG_1k | Oracle Gain (pp) | Mean Best NCG_1k |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for q in res["decoupling"]["quintiles"]:
            lines.append(
                f"| {q['quintile']} | {q['n']} | {q['mean_risk_f']:.3f} | {100*q['error_rate']:.1f}% | "
                f"{q['bsc_net_gain_pp']:+.1f} | {100*q['bsc_false_damage_rate']:.1f}% | {q['bsc_ncg_1k']:.3f} | "
                f"{q['oracle_best_gain_pp']:+.1f} | {q['mean_best_ncg_1k']:.3f} |"
            )
        lines.append("")
        for tier_name, td in res["tiers"].items():
            lines.extend([
                f"### Budget Tier `{tier_name}` (Global Cap: {td['total_budget_tokens']:,} extra tokens)",
                f"- Strongest non-Oracle: `{td['strongest_non_oracle']}` | Utility-First diff: `{td['diff_vs_strongest_pp']:+.1f} pp` | Token savings: `{td['tok_savings_vs_strongest_pct']:+.1f}%` | Tier Pass: `{td['utility_first_passes_tier']}`",
                "",
                "| Arm | Intervened | Acc Before -> After | Net Gain (pp) | Extra Tokens (Total / Mean) | Budget Util | NCG_1k |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for arm_name, ad in td["arms"].items():
                lines.append(
                    f"| `{arm_name}` | {ad['n_intervened']}/{ad['n']} | {100*ad['acc_before']:.1f}% -> {100*ad['acc_after']:.1f}% | "
                    f"{ad['net_gain_pp']:+.1f} | {ad['extra_tokens_total']:,} / {ad['mean_extra_tokens']:.0f} | "
                    f"{100*ad['budget_utilization']:.1f}% | {ad['ncg_1k']:.3f} |"
                )
            lines.append("")

    pooled_res = run_ms3_replay_for_model(pooled_recs) if pooled_recs else None
    if pooled_res:
        lines.extend([
            f"## Pooled Cross-Model (`n={pooled_res['n_problems']}`, Verdict: **`{pooled_res['verdict']}`**, Tiers Won: `{pooled_res['tiers_won_by_utility_first']}/3`)",
            "",
        ])

    summary = {"per_model": per_model, "pooled": pooled_res}
    (ms3_root / "MS3_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    (ms3_root / "ms3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
