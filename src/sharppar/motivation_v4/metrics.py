"""Metrics, statistical tests (Clopper-Pearson, McNemar, Bootstrap), and GO/ARCHIVE verdict."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1-alpha) Clopper-Pearson binomial upper confidence bound."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (alpha ** (1.0 / n))

    def binom_cdf(p: float) -> float:
        total = 0.0
        for i in range(k + 1):
            total += math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))
        return total

    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = (lo + hi) / 2.0
        if binom_cdf(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def mcnemar_exact_p(a_vec: list[bool], b_vec: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    b_only = sum(1 for a, b in zip(a_vec, b_vec, strict=True) if a and not b)
    c_only = sum(1 for a, b in zip(a_vec, b_vec, strict=True) if not a and b)
    m = b_only + c_only
    if m == 0:
        return {"a_only": b_only, "b_only": c_only, "p_value": 1.0}
    k = min(b_only, c_only)
    p_one = sum(math.comb(m, i) * (0.5 ** m) for i in range(k + 1))
    return {"a_only": b_only, "b_only": c_only, "p_value": min(1.0, 2.0 * p_one)}


def paired_bootstrap_ci(
    a_vals: list[float],
    b_vals: list[float],
    *,
    n_resamples: int = 10000,
    seed: int = 20261203,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(a_vals - b_vals)."""
    n = len(a_vals)
    if n == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = [a - b for a, b in zip(a_vals, b_vals, strict=True)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_resamples):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += diffs[rng.randrange(n)]
        boots.append(sample_sum / n)
    boots.sort()
    return {
        "mean_diff": obs,
        "ci_low": boots[int(0.025 * n_resamples)],
        "ci_high": boots[int(0.975 * n_resamples)],
    }


def _rate_str(k: int, n: int, *, include_cp: bool = False) -> str:
    if n == 0:
        return "0/0 (N/A)"
    pct = 100.0 * k / n
    base = f"{k}/{n} ({pct:.1f}%)"
    if include_cp and k == 0:
        cp = 100.0 * clopper_pearson_upper(k, n)
        return f"{base} [95% CP upper <= {cp:.1f}%]"
    return base


def compute_ms1_metrics(
    ms1_records: list[dict[str, Any]],
    manual_overrides: dict[tuple[str, str, int], str] | None = None,
) -> dict[str, Any]:
    """Compute MS1 probe discovery, false refutation, executability, and faithfulness metrics."""
    overrides = manual_overrides or {}
    wrong_recs = [r for r in ms1_records if r["state"] in ("WC", "SF")]
    wc_recs = [r for r in ms1_records if r["state"] == "WC"]
    sf_recs = [r for r in ms1_records if r["state"] == "SF"]
    cc_recs = [r for r in ms1_records if r["state"] == "CC"]

    def _is_true_ce(rec: dict[str, Any], arm: str) -> bool:
        """Check claimed falsification adjusted by manual override if provided."""
        if arm == "ms1_c":
            execs = rec["ms1_c"].get("executions", [])
            for idx, ex in enumerate(execs, start=1):
                if ex.get("exec_ok") and ex.get("passed_guardrails") and ex.get("claimed_falsified") and ex.get("audit_faithful"):
                    ov = overrides.get((rec["problem_id"], arm, idx))
                    if ov is None or ov == "TRUE":
                        return True
            return False
        execs = rec[arm].get("executions", [])
        for idx, ex in enumerate(execs, start=1):
            if ex.get("exec_ok") and ex.get("claimed_falsified"):
                ov = overrides.get((rec["problem_id"], arm, idx))
                if ov is None or ov == "TRUE":
                    return True
        return False

    arms_out: dict[str, Any] = {}
    for arm in ("ms1_a", "ms1_b", "ms1_c"):
        n_all = len(ms1_records)
        ast_ok = sum(1 for r in ms1_records if r[arm].get("any_ast_valid"))
        exec_ok = sum(1 for r in ms1_records if r[arm].get("any_exec_ok"))
        wrong_true = sum(1 for r in wrong_recs if _is_true_ce(r, arm))
        wc_true = sum(1 for r in wc_recs if _is_true_ce(r, arm))
        sf_true = sum(1 for r in sf_recs if _is_true_ce(r, arm))
        cc_false_ref = sum(1 for r in cc_recs if _is_true_ce(r, arm))

        # Raw claimed vs audited/manual invalid rate.
        claimed_key = "raw_claimed_falsified" if arm == "ms1_c" else "claimed_falsified"
        raw_claimed_wrong = sum(1 for r in wrong_recs if r[arm].get(claimed_key))
        raw_claimed_cc = sum(1 for r in cc_recs if r[arm].get(claimed_key))
        raw_claimed_total = raw_claimed_wrong + raw_claimed_cc
        invalid_claims = raw_claimed_cc + max(0, raw_claimed_wrong - wrong_true)

        domain_breakdown: dict[str, dict[str, int]] = {}
        for r in wrong_recs:
            dom = r["domain"]
            d = domain_breakdown.setdefault(dom, {"n_wrong": 0, "true_ce": 0})
            d["n_wrong"] += 1
            if _is_true_ce(r, arm):
                d["true_ce"] += 1

        arm_stats: dict[str, Any] = {
            "n_all": n_all,
            "ast_valid_n": ast_ok,
            "exec_ok_n": exec_ok,
            "wrong_total": len(wrong_recs),
            "wrong_true_ce_n": wrong_true,
            "wrong_true_ce_rate": wrong_true / len(wrong_recs) if wrong_recs else 0.0,
            "wc_true_ce_n": wc_true,
            "wc_total": len(wc_recs),
            "sf_true_ce_n": sf_true,
            "sf_total": len(sf_recs),
            "cc_false_ref_n": cc_false_ref,
            "cc_total": len(cc_recs),
            "cc_false_ref_rate": cc_false_ref / len(cc_recs) if cc_recs else 0.0,
            "cc_false_ref_cp95_upper": clopper_pearson_upper(cc_false_ref, len(cc_recs)),
            "raw_claimed_total": raw_claimed_total,
            "raw_claimed_cc": raw_claimed_cc,
            "invalid_claims_n": invalid_claims,
            "invalid_claim_rate": invalid_claims / raw_claimed_total if raw_claimed_total else 0.0,
            "total_extra_tokens": sum(int(r[arm].get("extra_tokens", 0)) for r in ms1_records),
            "domain_breakdown": domain_breakdown,
        }
        if arm == "ms1_b":
            arm_stats["critic_raw_flagged_wrong"] = sum(
                1 for r in wrong_recs if r["ms1_b"].get("critic_raw_flagged")
            )
            arm_stats["critic_raw_flagged_cc"] = sum(
                1 for r in cc_recs if r["ms1_b"].get("critic_raw_flagged")
            )
        if arm == "ms1_c":
            guard_ok = sum(1 for r in ms1_records if r["ms1_c"].get("any_guardrails_ok"))
            audit_ran = sum(
                1
                for r in ms1_records
                for ex in r["ms1_c"].get("executions", [])
                if ex.get("audit_ran")
            )
            audit_pass = sum(
                1
                for r in ms1_records
                for ex in r["ms1_c"].get("executions", [])
                if ex.get("audit_ran") and ex.get("audit_faithful")
            )
            arm_stats["guardrails_ok_n"] = guard_ok
            arm_stats["audit_ran_n"] = audit_ran
            arm_stats["audit_faithful_n"] = audit_pass
            arm_stats["audit_pass_rate"] = audit_pass / audit_ran if audit_ran else 0.0

        arms_out[arm] = arm_stats

    # Paired bootstrap MS1-C vs MS1-B and MS1-C vs MS1-A on wrong problems.
    c_vec = [1.0 if _is_true_ce(r, "ms1_c") else 0.0 for r in wrong_recs]
    b_vec = [1.0 if _is_true_ce(r, "ms1_b") else 0.0 for r in wrong_recs]
    a_vec = [1.0 if _is_true_ce(r, "ms1_a") else 0.0 for r in wrong_recs]

    return {
        "arms": arms_out,
        "paired_tests_wrong": {
            "c_vs_b_bootstrap": paired_bootstrap_ci(c_vec, b_vec),
            "c_vs_b_mcnemar": mcnemar_exact_p([bool(x) for x in c_vec], [bool(x) for x in b_vec]),
            "c_vs_a_bootstrap": paired_bootstrap_ci(c_vec, a_vec),
            "c_vs_a_mcnemar": mcnemar_exact_p([bool(x) for x in c_vec], [bool(x) for x in a_vec]),
        },
    }


def _summarize_ms2_cohort(records: list[dict[str, Any]], arm_keys: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    wrong = [r for r in records if not r["initial_correct"]]
    right = [r for r in records if r["initial_correct"]]
    wc = [r for r in wrong if r["state"] == "WC"]
    sf = [r for r in wrong if r["state"] == "SF"]

    for arm in arm_keys:
        w2r = sum(1 for r in wrong if r[arm]["correct"])
        w2r_wc = sum(1 for r in wc if r[arm]["correct"])
        w2r_sf = sum(1 for r in sf if r[arm]["correct"])
        r2w = sum(1 for r in right if not r[arm]["correct"])
        r2w_ids = [r["problem_id"] for r in right if not r[arm]["correct"]]

        still_wrong = [r for r in wrong if not r[arm]["correct"] and r[arm].get("triggered")]
        repeat_n = sum(
            1
            for r in still_wrong
            if r[arm].get("repeat_check", {}).get("repeated_same_wrong_hypothesis")
        )

        rev_tok = sum(int(r[arm].get("extra_tokens", 0)) for r in records)
        rep_tok = sum(
            int(r[arm].get("repeat_check", {}).get("extra_tokens", 0)) for r in records
        )
        net_gain = w2r - r2w
        ncg_1k = net_gain / (rev_tok / 1000.0) if rev_tok > 0 else 0.0
        final_acc = sum(1 for r in records if r[arm]["correct"]) / len(records) if records else 0.0
        init_acc = len(right) / len(records) if records else 0.0

        out[arm] = {
            "n_total": len(records),
            "n_wrong": len(wrong),
            "n_right": len(right),
            "w2r_n": w2r,
            "w2r_rate": w2r / len(wrong) if wrong else 0.0,
            "w2r_wc_n": w2r_wc,
            "w2r_wc_total": len(wc),
            "w2r_sf_n": w2r_sf,
            "w2r_sf_total": len(sf),
            "r2w_n": r2w,
            "r2w_rate": r2w / len(right) if right else 0.0,
            "r2w_cp95_upper": clopper_pearson_upper(r2w, len(right)),
            "r2w_problem_ids": r2w_ids,
            "still_wrong_triggered_n": len(still_wrong),
            "repeat_error_n": repeat_n,
            "repeat_rate_among_still_wrong": repeat_n / len(still_wrong) if still_wrong else 0.0,
            "repeat_rate_among_init_wrong": repeat_n / len(wrong) if wrong else 0.0,
            "net_correct_gain": net_gain,
            "delta_acc": final_acc - init_acc,
            "final_acc": final_acc,
            "extra_tokens_revision": rev_tok,
            "extra_tokens_repeat_judge": rep_tok,
            "ncg_per_1k_tokens": ncg_1k,
        }
    return out


def compute_ms2_metrics(ms2_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute MS2 dual-cohort metrics (Matched-Trigger Pure Feedback + Full-50 E2E)."""
    audited_triggered = [r for r in ms2_records if r.get("ms1_c_audited_triggered")]
    raw_triggered = [r for r in ms2_records if r.get("ms1_raw_triggered")]

    matched_audited = _summarize_ms2_cohort(
        audited_triggered, ("ms2_a", "ms2_b_raw", "ms2_c_raw")
    )
    matched_raw = _summarize_ms2_cohort(
        raw_triggered, ("ms2_a", "ms2_b_raw", "ms2_c_raw")
    )
    full50_e2e = _summarize_ms2_cohort(
        ms2_records, ("ms2_a", "ms2_b_audited", "ms2_c_audited", "ms2_b_raw", "ms2_c_raw")
    )

    # Paired bootstrap on matched raw-triggered wrong items (MS2-C vs MS2-A).
    wrong_trig = [r for r in raw_triggered if not r["initial_correct"]]
    c_vec = [1.0 if r["ms2_c_raw"]["correct"] else 0.0 for r in wrong_trig]
    a_vec = [1.0 if r["ms2_a"]["correct"] else 0.0 for r in wrong_trig]
    b_vec = [1.0 if r["ms2_b_raw"]["correct"] else 0.0 for r in wrong_trig]

    return {
        "matched_audited_subset": matched_audited,
        "matched_raw_subset": matched_raw,
        "full50_e2e": full50_e2e,
        "paired_tests_matched_raw_wrong": {
            "n": len(wrong_trig),
            "c_vs_a_bootstrap": paired_bootstrap_ci(c_vec, a_vec),
            "c_vs_a_mcnemar": mcnemar_exact_p([bool(x) for x in c_vec], [bool(x) for x in a_vec]),
            "c_vs_b_bootstrap": paired_bootstrap_ci(c_vec, b_vec),
            "c_vs_b_mcnemar": mcnemar_exact_p([bool(x) for x in c_vec], [bool(x) for x in b_vec]),
        },
    }


def compute_ms3_metrics(ms3_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute MS3 compute-matched accuracy and NCG_1k across budget caps and uncapped."""
    n = len(ms3_records)
    init_correct = sum(1 for r in ms3_records if r["initial_correct"])
    budgets = ["16384", "32768", "uncapped"]
    summary: dict[str, Any] = {
        "n_total": n,
        "initial_correct_n": init_correct,
        "initial_acc": init_correct / n if n else 0.0,
        "by_budget": {},
    }

    for b in budgets:
        arms: dict[str, Any] = {}
        for arm in ("ms3_a", "ms3_b", "ms3_c"):
            res_list = [
                (r["eval_uncapped"][arm] if b == "uncapped" else r["eval_by_budget"][b][arm])
                for r in ms3_records
            ]
            corr = sum(1 for x in res_list if x["correct"])
            w2r = sum(
                1
                for r, x in zip(ms3_records, res_list, strict=True)
                if not r["initial_correct"] and x["correct"]
            )
            r2w = sum(
                1
                for r, x in zip(ms3_records, res_list, strict=True)
                if r["initial_correct"] and not x["correct"]
            )
            w2r_wc = sum(
                1
                for r, x in zip(ms3_records, res_list, strict=True)
                if r["state"] == "WC" and x["correct"]
            )
            w2r_sf = sum(
                1
                for r, x in zip(ms3_records, res_list, strict=True)
                if r["state"] == "SF" and x["correct"]
            )
            tok = sum(int(x.get("extra_tokens_used", 0)) for x in res_list)
            net = w2r - r2w
            ncg_1k = net / (tok / 1000.0) if tok > 0 else 0.0
            arms[arm] = {
                "correct_n": corr,
                "acc": corr / n if n else 0.0,
                "delta_acc": (corr - init_correct) / n if n else 0.0,
                "w2r_n": w2r,
                "w2r_wc_n": w2r_wc,
                "w2r_sf_n": w2r_sf,
                "r2w_n": r2w,
                "net_gain": net,
                "extra_tokens": tok,
                "mean_extra_tokens": tok / n if n else 0.0,
                "ncg_per_1k_tokens": ncg_1k,
            }

        c_vec = [
            1.0
            if (r["eval_uncapped"]["ms3_c"] if b == "uncapped" else r["eval_by_budget"][b]["ms3_c"])["correct"]
            else 0.0
            for r in ms3_records
        ]
        b_vec = [
            1.0
            if (r["eval_uncapped"]["ms3_b"] if b == "uncapped" else r["eval_by_budget"][b]["ms3_b"])["correct"]
            else 0.0
            for r in ms3_records
        ]
        a_vec = [
            1.0
            if (r["eval_uncapped"]["ms3_a"] if b == "uncapped" else r["eval_by_budget"][b]["ms3_a"])["correct"]
            else 0.0
            for r in ms3_records
        ]
        summary["by_budget"][b] = {
            "arms": arms,
            "paired_tests": {
                "c_vs_b_bootstrap": paired_bootstrap_ci(c_vec, b_vec),
                "c_vs_b_mcnemar": mcnemar_exact_p([bool(x) for x in c_vec], [bool(x) for x in b_vec]),
                "c_vs_a_bootstrap": paired_bootstrap_ci(c_vec, a_vec),
                "c_vs_a_mcnemar": mcnemar_exact_p([bool(x) for x in c_vec], [bool(x) for x in a_vec]),
            },
        }
    return summary


def evaluate_pre_registered_verdict(
    ms1: dict[str, Any] | None,
    ms2: dict[str, Any] | None,
    ms3: dict[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate strict GO / HOLD / ARCHIVE decisions against pre-registered thresholds."""
    verdicts: dict[str, str] = {}
    reasons: dict[str, list[str]] = {"MS1": [], "MS2": [], "MS3": []}

    if ms1 is not None:
        a = ms1["arms"]["ms1_a"]
        b = ms1["arms"]["ms1_b"]
        c = ms1["arms"]["ms1_c"]
        ce_c = c["wrong_true_ce_rate"]
        ce_best_base = max(a["wrong_true_ce_rate"], b["wrong_true_ce_rate"])
        lead_pp = 100.0 * (ce_c - ce_best_base)
        cc_fpr = c["cc_false_ref_rate"]
        reasons["MS1"].append(
            f"WC+SF true CE={100*ce_c:.1f}%, lead over best baseline={lead_pp:+.1f}pp, CC FPR={100*cc_fpr:.1f}%"
        )
        if ce_c < 0.15 or lead_pp < 5.0 or cc_fpr > 0.15:
            verdicts["MS1"] = "ARCHIVE"
        elif ce_c >= 0.25 and lead_pp >= 10.0 and cc_fpr <= 0.05:
            verdicts["MS1"] = "GO"
        else:
            verdicts["MS1"] = "HOLD"

    if ms2 is not None:
        # Check matched raw-triggered cohort (pure feedback comparison on wrong items).
        cohort = ms2["matched_raw_subset"]
        if cohort["ms2_c_raw"]["n_wrong"] > 0:
            w2r_c = cohort["ms2_c_raw"]["w2r_rate"]
            w2r_a = cohort["ms2_a"]["w2r_rate"]
            lead_pp = 100.0 * (w2r_c - w2r_a)
            rep_drop_pp = 100.0 * (
                cohort["ms2_a"]["repeat_rate_among_init_wrong"]
                - cohort["ms2_c_raw"]["repeat_rate_among_init_wrong"]
            )
            e2e = ms2["full50_e2e"]["ms2_c_audited"]
            r2w_e2e = e2e["r2w_rate"]
            reasons["MS2"].append(
                f"Matched wrong W->R: C={100*w2r_c:.1f}% vs A={100*w2r_a:.1f}% ({lead_pp:+.1f}pp), "
                f"repeat drop={rep_drop_pp:+.1f}pp, E2E R->W={100*r2w_e2e:.1f}%"
            )
            if lead_pp <= 4.0 or r2w_e2e >= e2e["w2r_rate"] or rep_drop_pp <= 0.0:
                verdicts["MS2"] = "ARCHIVE"
            elif lead_pp >= 12.0 and r2w_e2e <= 0.05 and rep_drop_pp >= 20.0:
                verdicts["MS2"] = "GO"
            else:
                verdicts["MS2"] = "HOLD"
        else:
            verdicts["MS2"] = "ARCHIVE"
            reasons["MS2"].append("0 triggered wrong items in MS2 matched cohort.")

    if ms3 is not None:
        b32 = ms3["by_budget"]["32768"]["arms"]
        acc_c = b32["ms3_c"]["acc"]
        acc_b = b32["ms3_b"]["acc"]
        acc_a = b32["ms3_a"]["acc"]
        best_base = max(acc_a, acc_b)
        lead_pp = 100.0 * (acc_c - best_base)
        ncg_c = b32["ms3_c"]["ncg_per_1k_tokens"]
        ncg_b = b32["ms3_b"]["ncg_per_1k_tokens"]
        ncg_a = b32["ms3_a"]["ncg_per_1k_tokens"]
        reasons["MS3"].append(
            f"@32k Acc: C={100*acc_c:.1f}% vs B(SC)={100*acc_b:.1f}% vs A(CoT)={100*acc_a:.1f}% ({lead_pp:+.1f}pp); "
            f"NCG_1k: C={ncg_c:.3f}, B={ncg_b:.3f}, A={ncg_a:.3f}"
        )
        if lead_pp < -2.0 or ncg_c < max(ncg_a, ncg_b):
            verdicts["MS3"] = "ARCHIVE"
        elif lead_pp >= 4.0 and ncg_c >= max(ncg_a, ncg_b):
            verdicts["MS3"] = "GO"
        else:
            verdicts["MS3"] = "HOLD"

    if any(v == "ARCHIVE" for v in verdicts.values()):
        overall = "ARCHIVE (Kill-Switch Triggered)"
    elif verdicts and all(v == "GO" for v in verdicts.values()):
        overall = "GO"
    else:
        overall = "HOLD"

    return {"per_study": verdicts, "reasons": reasons, "overall": overall}


def generate_report(
    out_dir: Path,
    harvest_summary: dict[str, Any] | None = None,
    ms1_records: list[dict[str, Any]] | None = None,
    ms2_records: list[dict[str, Any]] | None = None,
    ms3_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute all metrics and write brutally honest REPORT.md + summary.json."""
    ms1_m = compute_ms1_metrics(ms1_records) if ms1_records else None
    ms2_m = compute_ms2_metrics(ms2_records) if ms2_records else None
    ms3_m = compute_ms3_metrics(ms3_records) if ms3_records else None
    verdict = evaluate_pre_registered_verdict(ms1_m, ms2_m, ms3_m)

    summary = {
        "harvest": harvest_summary,
        "ms1": ms1_m,
        "ms2": ms2_m,
        "ms3": ms3_m,
        "verdict": verdict,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Motivation Study v4 Report (`glm-5.3-flash`)",
        "",
        f"## Overall Pre-Registered Verdict: **{verdict['overall']}**",
        "",
    ]
    for k, v in verdict["per_study"].items():
        lines.append(f"- **{k}**: **{v}** — {'; '.join(verdict['reasons'][k])}")
    lines.append("")

    if harvest_summary:
        nd = harvest_summary.get("natural_distribution", {})
        fc = harvest_summary.get("frozen_50_counts", {})
        lines.extend(
            [
                "## Phase 0: Harvest & Frozen Dev Set",
                f"- Harvested pool total: `{nd.get('harvested_total')}` "
                f"(CC=`{nd.get('CC')}`, WC=`{nd.get('WC')}`, SF=`{nd.get('SF')}` "
                f"[Disagree=`{nd.get('SF-Disagree')}`, Deadlock=`{nd.get('SF-Deadlock')}`])",
                f"- Frozen stratified dev set: `{fc.get('total')}` "
                f"(CC=`{fc.get('CC')}`, WC=`{fc.get('WC')}`, SF=`{fc.get('SF')}`)",
                "",
            ]
        )

    if ms1_m:
        lines.extend(["## MS1: Probe Discriminative Value", ""])
        lines.append(
            "| Arm | AST Valid | Exec OK | WC+SF True CE | WC CE | SF CE | CC False Ref | Invalid Claim Rate | Extra Tokens |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for arm in ("ms1_a", "ms1_b", "ms1_c"):
            s = ms1_m["arms"][arm]
            lines.append(
                f"| `{arm}` | {_rate_str(s['ast_valid_n'], s['n_all'])} | "
                f"{_rate_str(s['exec_ok_n'], s['n_all'])} | "
                f"{_rate_str(s['wrong_true_ce_n'], s['wrong_total'])} | "
                f"{_rate_str(s['wc_true_ce_n'], s['wc_total'])} | "
                f"{_rate_str(s['sf_true_ce_n'], s['sf_total'])} | "
                f"{_rate_str(s['cc_false_ref_n'], s['cc_total'], include_cp=True)} | "
                f"{_rate_str(s['invalid_claims_n'], s['raw_claimed_total'])} | "
                f"{s['total_extra_tokens']:,} |"
            )
        lines.append("")
        c_stats = ms1_m["arms"]["ms1_c"]
        lines.append(
            f"- `MS1-C` Guardrails pass: {_rate_str(c_stats['guardrails_ok_n'], c_stats['n_all'])}; "
            f"Faithfulness Audit pass: {_rate_str(c_stats['audit_faithful_n'], c_stats['audit_ran_n'])}"
        )
        pt = ms1_m["paired_tests_wrong"]
        lines.append(
            f"- Paired `MS1-C` vs `MS1-B` (wrong items): diff={100*pt['c_vs_b_bootstrap']['mean_diff']:+.1f}pp "
            f"(95% CI [{100*pt['c_vs_b_bootstrap']['ci_low']:+.1f}, {100*pt['c_vs_b_bootstrap']['ci_high']:+.1f}]pp), "
            f"McNemar p={pt['c_vs_b_mcnemar']['p_value']:.4f}"
        )
        lines.append(
            f"- Paired `MS1-C` vs `MS1-A` (wrong items): diff={100*pt['c_vs_a_bootstrap']['mean_diff']:+.1f}pp "
            f"(95% CI [{100*pt['c_vs_a_bootstrap']['ci_low']:+.1f}, {100*pt['c_vs_a_bootstrap']['ci_high']:+.1f}]pp), "
            f"McNemar p={pt['c_vs_a_mcnemar']['p_value']:.4f}"
        )
        lines.append("")
        lines.append("### MS1 Domain Breakdown (WC+SF)")
        for dom in sorted(c_stats["domain_breakdown"].keys()):
            d_c = c_stats["domain_breakdown"][dom]
            d_b = ms1_m["arms"]["ms1_b"]["domain_breakdown"].get(dom, {"true_ce": 0})
            d_a = ms1_m["arms"]["ms1_a"]["domain_breakdown"].get(dom, {"true_ce": 0})
            lines.append(
                f"- `{dom}` (n={d_c['n_wrong']}): MS1-A={d_a['true_ce']}, MS1-B={d_b['true_ce']}, MS1-C={d_c['true_ce']}"
            )
        lines.append("")

    if ms2_m:
        lines.extend(["## MS2: Counterexample Correction Value", ""])
        for title, cohort_key, keys in (
            ("Cohort 1a: Matched Audited-Triggered Subset", "matched_audited_subset", ("ms2_a", "ms2_b_raw", "ms2_c_raw")),
            ("Cohort 1b: Matched Raw-Triggered Subset", "matched_raw_subset", ("ms2_a", "ms2_b_raw", "ms2_c_raw")),
            ("Cohort 2: Full-50 End-to-End", "full50_e2e", ("ms2_a", "ms2_b_audited", "ms2_c_audited", "ms2_b_raw", "ms2_c_raw")),
        ):
            lines.append(f"### {title}")
            lines.append("| Arm | W->R (All) | W->R (WC / SF) | R->W | Repeat Err (Still Wrong) | Net Gain | NCG_1k |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            c_data = ms2_m[cohort_key]
            for arm in keys:
                s = c_data[arm]
                lines.append(
                    f"| `{arm}` | {_rate_str(s['w2r_n'], s['n_wrong'])} | "
                    f"{s['w2r_wc_n']}/{s['w2r_wc_total']} · {s['w2r_sf_n']}/{s['w2r_sf_total']} | "
                    f"{_rate_str(s['r2w_n'], s['n_right'], include_cp=True)} | "
                    f"{_rate_str(s['repeat_error_n'], s['still_wrong_triggered_n'])} | "
                    f"{s['net_correct_gain']:+d} | {s['ncg_per_1k_tokens']:.3f} |"
                )
            lines.append("")

    if ms3_m:
        lines.extend(["## MS3: Compute-Matched Intervention Value", ""])
        lines.append(f"- Initial K=2 Baseline Accuracy: {_rate_str(ms3_m['initial_correct_n'], ms3_m['n_total'])}")
        for b in ("16384", "32768", "uncapped"):
            b_data = ms3_m["by_budget"][b]
            lines.append(f"### Budget Cap = `{b}`")
            lines.append("| Arm | Acc | ΔAcc | W->R (WC/SF) | R->W | Net Gain | Extra Tokens | NCG_1k |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for arm in ("ms3_a", "ms3_b", "ms3_c"):
                s = b_data["arms"][arm]
                lines.append(
                    f"| `{arm}` | {_rate_str(s['correct_n'], ms3_m['n_total'])} | "
                    f"{100*s['delta_acc']:+.1f}pp | {s['w2r_n']} ({s['w2r_wc_n']}/{s['w2r_sf_n']}) | "
                    f"{s['r2w_n']} | {s['net_gain']:+d} | {s['extra_tokens']:,} | {s['ncg_per_1k_tokens']:.3f} |"
                )
            pt = b_data["paired_tests"]
            lines.append(
                f"- `MS3-C` vs `MS3-B` (Budget-SC): {100*pt['c_vs_b_bootstrap']['mean_diff']:+.1f}pp "
                f"(95% CI [{100*pt['c_vs_b_bootstrap']['ci_low']:+.1f}, {100*pt['c_vs_b_bootstrap']['ci_high']:+.1f}]pp), "
                f"McNemar p={pt['c_vs_b_mcnemar']['p_value']:.4f}"
            )
            lines.append("")

    # Mandatory negative / failure summary section
    lines.extend(["## Failures, False Positives & Archival Evidence", ""])
    if ms1_records:
        cc_raw_fp = [
            (r["problem_id"], arm, ex.get("witness", ""))
            for r in ms1_records
            if r["state"] == "CC"
            for arm in ("ms1_a", "ms1_b", "ms1_c")
            for ex in r[arm].get("executions", [])
            if ex.get("claimed_falsified")
        ]
        lines.append(f"- Raw claimed falsifications on **Correct Consensus (CC)** problems: `{len(cc_raw_fp)}` cases")
        for pid, arm, w in cc_raw_fp[:15]:
            lines.append(f"  - `{pid}` (`{arm}`): `{w[:140]}`")
    if ms2_records:
        r2w_e2e = ms2_m["full50_e2e"]["ms2_c_audited"]["r2w_problem_ids"] if ms2_m else []
        lines.append(f"- `MS2-C` (audited gate) `R->W` regressions: `{r2w_e2e}`")
    lines.append("")

    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
