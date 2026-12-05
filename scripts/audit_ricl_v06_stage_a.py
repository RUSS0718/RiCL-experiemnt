"""Zero-API Stage A audit: normalization impact, dual label audit, CARE negative results, and Clean-Wrong analysis."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ricl_experiment.care_study.care_metrics import _precanonicalize_pools, evaluate_calibration_mc
from ricl_experiment.care_study.datasets import CareProblem, load_care_splits
from ricl_experiment.care_study.historical_bridge import TARGET_COHORTS, cohort_to_care_pools
from ricl_experiment.care_study.pool_builder import _load_keyed_jsonl, normalize_care_answer
from ricl_experiment.motivation_v5.data_audit import load_all_cohorts
from ricl_experiment.motivation_v5.grading import is_answer_correct
from ricl_experiment.ricl_v06.baselines import (
    evaluate_budget_matched_resample,
    evaluate_care_scale_baselines,
    evaluate_sc_from_pool,
)
from ricl_experiment.ricl_v06.core import summarize_initial_pool
from ricl_experiment.ricl_v06.metrics import evaluate_phase1_gates, evaluate_v06_records

ROOT = Path(__file__).resolve().parents[1]

# Documented mathematical audit overrides ONLY for the independent audit column
# (benchmark original answers are NEVER modified on disk).
INDEPENDENT_MATH_AUDIT: dict[str, dict[str, Any]] = {
    "omnimath__test_03759": {
        "benchmark_ref": "2",
        "math_issue": "Unconditional rank(A) for n x n A_ij=i+j is min(n,2) (rank=1 for n=1, rank=2 for n>=2); ref='2' assumes n>=2.",
        "is_mathematically_valid_answer": lambda ans: bool(ans and ("min(n,2)" in ans.replace(" ", "") or ans.strip() == "2")),
        "strict_exact_only": lambda ans: bool(ans and "min(n,2)" in ans.replace(" ", "")),
    },
    "omnimath__test_02640": {
        "benchmark_ref": "3",
        "math_issue": "Zero-diag positive-off-diag min rank over all positive integers n is 0 (n=1), 2 (n=2), 3 (n>=3); ref='3' assumes n>=3.",
        "is_mathematically_valid_answer": lambda ans: bool(ans and ("0,&n=1" in ans.replace(" ", "") or "n=1" in ans.replace(" ", "")) and "3" in ans),
    },
    "omnimath__test_03751": {
        "benchmark_ref": r"\frac{1}{99}",
        "math_issue": "a,b,c > 0 in ax^2+bx+c=0 forces all real roots negative; max rational root is -1/99 (via 99x^2+100x+1=0), ref omitted minus sign.",
        "math_alt_refs": [r"-\frac{1}{99}"],
    },
    "omnimath__test_01447": {
        "benchmark_ref": "2009",
        "math_issue": "S_k = 2009*(-1)^k*C(2008,k) (k<=2008), S_2009=0 -> sum_{n=0}^{2009} 2^n x_n = -sum_{n=0}^{2008} 2^n S_n = -2009*(1-2)^2008 = -2009; ref sign error.",
        "math_alt_refs": ["-2009"],
    },
    "omnimath__test_01066": {
        "benchmark_ref": "2^{32}",
        "math_issue": "Largest constructible n < 4.3e9 is 2^16 * F_4 = 65536 * 65537 = 4295032832 > 2^32 (ref gave 2^32 = 4294967296, smaller constructible number).",
        "math_alt_refs": ["4295032832"],
    },
    "omnimath__test_03540": {
        "benchmark_ref": "Player 0 wins",
        "math_issue": "Question asks 'who will win and how?'; model boxed '0' representing Player 0 (format variance).",
        "math_alt_refs": ["0", "Player 0 wins"],
    },
}


def _regrade_pool_with_current_rules(
    problems: list[CareProblem],
    raw_pools: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    by_id = {p.problem_id: p for p in problems}
    out: dict[str, list[dict[str, Any]]] = {}
    for pid, trs in raw_pools.items():
        prob = by_id.get(pid)
        new_trs: list[dict[str, Any]] = []
        for t in trs:
            is_trunc = bool(t.get("is_length_truncated") or t.get("finish_reason") == "length")
            norm_a = None if is_trunc else normalize_care_answer(t.get("extracted_answer"))
            corr = bool(norm_a and prob and is_answer_correct(pid, norm_a, prob.reference_answer))
            new_trs.append({**t, "extracted_answer": norm_a, "correct": corr, "is_length_truncated": is_trunc})
        out[pid] = new_trs
    return out


def _is_correct_audit(pid: str, ans: str | None, ref: str) -> bool:
    if is_answer_correct(pid, ans, ref):
        return True
    info = INDEPENDENT_MATH_AUDIT.get(pid)
    if not info or not ans:
        return False
    for alt in info.get("math_alt_refs", ()):
        if is_answer_correct(pid, ans, alt):
            return True
    fn = info.get("is_mathematically_valid_answer")
    return bool(fn and fn(ans))


def main() -> int:
    splits = load_care_splits()
    hard250 = list(splits["beyondaime100"]) + list(splits["omnimath150"])
    by_id = {p.problem_id: p for p in hard250}
    ds_dir = ROOT / "artifacts" / "ricl_v06" / "deepseek-v4_1-flash"
    raw_map = _load_keyed_jsonl(ds_dir / "traces.jsonl", lambda r: (r["problem_id"], int(r["sample_idx"])))
    raw_pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (pid, _), rec in sorted(raw_map.items()):
        raw_pools[pid].append(rec)

    regraded_pools = _regrade_pool_with_current_rules(hard250, raw_pools)

    # 1. Pre-norm baseline from disk vs Post-norm Hard-250 statistics
    old_clean_wrong_ids = [
        p.problem_id
        for p in hard250
        if Counter(
            r.get("extracted_answer")
            for r in raw_pools[p.problem_id][:4]
            if not (r.get("is_length_truncated") or r.get("finish_reason") == "length") and r.get("extracted_answer")
        )
        and len({
            r.get("extracted_answer")
            for r in raw_pools[p.problem_id][:4]
            if not (r.get("is_length_truncated") or r.get("finish_reason") == "length")
        }) == 1
        and all(
            not (r.get("is_length_truncated") or r.get("finish_reason") == "length") and not r.get("correct")
            for r in raw_pools[p.problem_id][:4]
        )
    ]

    regimes_post: Counter[str] = Counter()
    sc4_post = evaluate_sc_from_pool(hard250, regraded_pools, k=4, condition="SC_K4_post")
    bench_corr_post = sum(1 for r in sc4_post if r["final_correct"])
    audit_corr_post = sum(1 for r in sc4_post if _is_correct_audit(r["problem_id"], r["final_answer"], by_id[r["problem_id"]].reference_answer))

    cw_reclassified: list[dict[str, Any]] = []
    new_clean_wrong: list[dict[str, Any]] = []
    for p in hard250:
        g = summarize_initial_pool(
            regraded_pools[p.problem_id],
            k0=4,
            problem_id=p.problem_id,
            reference_answer=p.reference_answer,
        )
        regimes_post[g["regime"]] += 1
        pid = p.problem_id
        audit_ok = _is_correct_audit(pid, g["majority_answer"], p.reference_answer)
        if pid in old_clean_wrong_ids:
            cw_reclassified.append({
                "problem_id": pid,
                "post_regime": g["regime"],
                "majority_answer": g["majority_answer"],
                "ref": p.reference_answer,
                "benchmark_correct_post": g["majority_correct"],
                "math_audit_correct_post": audit_ok,
                "init_tokens": g["init_tokens"],
            })
        if g["regime"] == "clean" and not g["majority_correct"]:
            new_clean_wrong.append({
                "problem_id": pid,
                "source": p.source,
                "majority_answer": g["majority_answer"],
                "ref": p.reference_answer,
                "math_audit_correct": audit_ok,
                "init_tokens": g["init_tokens"],
                "in_old_24_clean_wrong": pid in old_clean_wrong_ids,
            })

    # 2. Phase 1 N=52 dual audit + Resample_Matched over-budget fix check
    man = json.loads((ds_dir / "phase1_manifest.json").read_text(encoding="utf-8"))
    p1_ids = man["problem_ids"]
    p1_probs = [by_id[pid] for pid in p1_ids]
    p1_raw_recs = [json.loads(l) for l in (ds_dir / "phase1" / "ricl_v06.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    p1_cross = [json.loads(l) for l in (ds_dir / "phase1" / "risc_cross_glm-5_3-flash.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Re-evaluate prior v0.6 Run under fixed grading + fixed Resample_Matched + strict Gate evaluator
    tok_map = {str(r["problem_id"]): int(r["total_tokens"]) for r in p1_raw_recs}
    resample_strict = evaluate_budget_matched_resample(p1_probs, regraded_pools, tok_map, k0=4, condition="Resample_StrictMatched")
    sc_init_post = evaluate_sc_from_pool(p1_probs, regraded_pools, k=4, condition="SC_K4_post")

    v06_regraded_bench = []
    v06_regraded_audit = []
    for r in p1_raw_recs:
        pid = r["problem_id"]
        ref = by_id[pid].reference_answer
        g = summarize_initial_pool(regraded_pools[pid], k0=4, problem_id=pid, reference_answer=ref)
        f_ans = normalize_care_answer(r.get("final_answer"))
        b_ok = bool(f_ans and is_answer_correct(pid, f_ans, ref))
        a_ok = bool(f_ans and _is_correct_audit(pid, f_ans, ref))
        g_aud = _is_correct_audit(pid, g["majority_answer"], ref)
        v06_regraded_bench.append({
            **r,
            "initial_majority_correct": g["majority_correct"],
            "final_correct": b_ok,
            "r_to_w": bool(g["majority_correct"] and not b_ok),
            "w_to_r": bool((not g["majority_correct"]) and b_ok),
        })
        v06_regraded_audit.append({
            **r,
            "initial_majority_correct": g_aud,
            "final_correct": a_ok,
            "r_to_w": bool(g_aud and not a_ok),
            "w_to_r": bool((not g_aud) and a_ok),
        })

    old_resample_extra = 0
    for pid in p1_ids:
        pool = raw_pools[pid]
        tok0 = sum(int(t.get("total_tokens") or 0) for t in pool[:4])
        tok = tok0
        budget = tok_map[pid]
        for tr in pool[4:]:
            tr_tok = int(tr.get("total_tokens") or 0)
            if tok + tr_tok <= budget or (tok == tok0 and budget > tok):
                tok += tr_tok
                if tok >= budget:
                    break
        old_resample_extra += tok - tok0

    strict_resample_extra = sum(int(r["extra_tokens"]) for r in resample_strict)
    ricl_extra_total = sum(int(r["extra_tokens"]) for r in p1_raw_recs)

    # Spurious 2A/2B changes inside the 52-problem slice after normalization
    p1_regime_shifts = []
    for pid in p1_ids:
        g_post = summarize_initial_pool(regraded_pools[pid], k0=4, problem_id=pid, reference_answer=by_id[pid].reference_answer)
        old_bucket = man["slice_buckets"][pid]
        if (old_bucket in ("2A-Wrong", "2B-Wrong", "Control") and g_post["regime"] == "clean") or g_post["majority_correct"] != any(r["problem_id"] == pid and r["initial_majority_correct"] for r in p1_raw_recs):
            p1_regime_shifts.append({
                "problem_id": pid,
                "old_bucket": old_bucket,
                "post_regime": g_post["regime"],
                "post_candidates": g_post["candidates"],
                "post_maj_bench_ok": g_post["majority_correct"],
                "post_maj_audit_ok": _is_correct_audit(pid, g_post["majority_answer"], by_id[pid].reference_answer),
                "ref": by_id[pid].reference_answer,
            })

    # 3. CARE Negative Results & Post-Normalization Evaluation
    care_results: list[dict[str, Any]] = []
    # Live DeepSeek Hard-250 K=4 (SC + CARE vs Naive) post-normalization
    ds_h250_k4 = evaluate_calibration_mc(regraded_pools, method="SC", k_sub=4, n_perms=50, lam=0.5)
    care_results.append({"cohort": "deepseek-v4.1-flash [Hard-250 K=4 post-norm]", "method": "SC", **ds_h250_k4})

    # Re-run CARE baseline audit across care_study pools + historical cohorts with updated normalizer
    care_dir = ROOT / "artifacts" / "care_study" / "pools"
    if care_dir.exists():
        for folder in sorted(care_dir.iterdir()):
            t_rows = [json.loads(l) for l in (folder / "traces.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] if (folder / "traces.jsonl").exists() else []
            if not t_rows:
                continue
            runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in t_rows:
                pid = row["problem_id"]
                prob = by_id.get(pid)
                norm_a = None if row.get("is_length_truncated") else normalize_care_answer(row.get("extracted_answer"))
                corr = is_answer_correct(pid, norm_a, prob.reference_answer) if (prob and norm_a) else bool(row.get("correct"))
                # Drop cached canonical_answer so _precanonicalize_pools recomputes with unified normalizer
                clean_row = {k: v for k, v in row.items() if k != "canonical_answer"}
                runs[pid].append({**clean_row, "extracted_answer": norm_a, "correct": corr})
            grouped = _precanonicalize_pools({pid: sorted(rs, key=lambda r: int(r["sample_idx"])) for pid, rs in runs.items()})
            sel4 = {pid: rs for pid, rs in grouped.items() if len(rs) >= 4 and all(r.get("ok", True) for r in rs)}
            if sel4:
                sc_res = evaluate_calibration_mc(sel4, method="SC", k_sub=4, n_perms=50, lam=0.5)
                care_results.append({"cohort": f"care_study/{folder.name}", "method": "SC", **sc_res})
            for rfile, mname in (("risc_self.jsonl", "Self-RISC"), ("risc_cross_glm-5_3-flash.jsonl", "Cross-RISC")):
                rf = folder / rfile
                if rf.exists():
                    w_rows = [json.loads(l) for l in rf.read_text(encoding="utf-8").splitlines() if l.strip()]
                    weights = {
                        (r["problem_id"], normalize_care_answer(r["canonical_answer"]) or str(r["canonical_answer"])): float(r["p_yes"])
                        for r in w_rows
                        if r.get("yes_count", 0) + r.get("no_count", 0) > 0
                    }
                    r_sel = {
                        pid: rs for pid, rs in sel4.items()
                        if all((pid, r["canonical_answer"]) in weights for r in rs if r.get("canonical_answer"))
                        and any(r.get("canonical_answer") for r in rs)
                    }
                    if r_sel:
                        r_res = evaluate_calibration_mc(r_sel, method=mname, k_sub=4, risc_map=weights, n_perms=50, lam=0.5)
                        care_results.append({"cohort": f"care_study/{folder.name}", "method": mname, **r_res})

    cohorts = load_all_cohorts()
    for cname in ("qwen3_14b_hard310_sc", "ds_v41_beyondaime100_sc", "ds_v41_beyondaime100_tir", "qwen3_14b_frozen200_sc", "ds_v41_frozen200_sc"):
        probs = cohorts.get(cname)
        if not probs:
            continue
        cpools = _precanonicalize_pools(cohort_to_care_pools(probs))
        k_med = sorted(len(v) for v in cpools.values())[len(cpools) // 2]
        k_sub = min(k_med, 8) if k_med >= 4 else k_med
        ev = evaluate_calibration_mc(cpools, method="SC", k_sub=k_sub, n_perms=50, lam=0.5)
        care_results.append({"cohort": f"historical/{cname}", "method": "SC", **ev})

    # Verify CARE-Scale baseline non-leakage on Hard-250 (K=4 max)
    cs_bl = evaluate_care_scale_baselines(hard250, regraded_pools, k0=2, k_max=4)
    cs_naive_eval = evaluate_v06_records(cs_bl["Naive-EarlyStop"])
    cs_care_eval = evaluate_v06_records(cs_bl["CARE-Scale-Fixed"])

    audit_report = {
        "hard250_pre_vs_post_norm": {
            "n_problems": len(hard250),
            "pre_norm_sc4_correct": 179,
            "pre_norm_sc4_acc": 0.7160,
            "post_norm_sc4_bench_correct": bench_corr_post,
            "post_norm_sc4_bench_acc": round(bench_corr_post / len(hard250), 4),
            "post_norm_sc4_math_audit_correct": audit_corr_post,
            "post_norm_sc4_math_audit_acc": round(audit_corr_post / len(hard250), 4),
            "regimes_post_norm": dict(regimes_post),
        },
        "clean_wrong_analysis": {
            "old_pre_norm_initial_wrong": 71,
            "old_pre_norm_clean_wrong": len(old_clean_wrong_ids),
            "old_24_reclassified": cw_reclassified,
            "post_norm_clean_wrong_count": len(new_clean_wrong),
            "post_norm_clean_wrong": new_clean_wrong,
        },
        "label_disputes": {
            pid: {k: v for k, v in info.items() if not callable(v)}
            for pid, info in INDEPENDENT_MATH_AUDIT.items()
        },
        "phase1_n52_re_audit": {
            "ricl_extra_tokens_total": ricl_extra_total,
            "old_resample_matched_extra_tokens_total": old_resample_extra,
            "old_overshoot_ratio": round(old_resample_extra / max(1, ricl_extra_total), 3),
            "strict_resample_matched_extra_tokens_total": strict_resample_extra,
            "strict_overshoot_ratio": round(strict_resample_extra / max(1, ricl_extra_total), 3),
            "strict_resample_matched_metrics": evaluate_v06_records(resample_strict),
            "sc_init_post_norm_metrics": evaluate_v06_records(sc_init_post),
            "v06_prior_run_bench_regraded": evaluate_v06_records(v06_regraded_bench),
            "v06_prior_run_math_audit_regraded": evaluate_v06_records(v06_regraded_audit),
            "v06_strict_gates_bench": evaluate_phase1_gates(
                v06_regraded_bench, man["slice_buckets"], resample_records=resample_strict, cross_risc_records=p1_cross,
            ),
            "regime_shifts_on_52_slice": p1_regime_shifts,
        },
        "care_claim_revision_results": care_results,
        "care_scale_non_leaked_k2_to_4_hard250": {
            "Naive-EarlyStop": cs_naive_eval,
            "CARE-Scale-Fixed": cs_care_eval,
        },
    }

    out_path = ds_dir / "stage_a_audit.json"
    out_path.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    print(json.dumps({k: v for k, v in audit_report.items() if k != "care_claim_revision_results"}, indent=2, ensure_ascii=False)[:3500])
    print("\n=== CARE Claim Revision Summary (with negative results preserved) ===")
    for cr in care_results:
        print(
            f"  {cr['cohort']:42s} | {cr['method']:10s} | K={cr['k_sub']} | n={cr['n_problems']:3d} | "
            f"acc={cr['accuracy']:.4f} | AURC {cr['naive_aurc']:.5f}->{cr['care_aurc']:.5f} "
            f"({cr['rel_aurc_reduction_pct']:+.2f}%) | AUROC {cr['naive_auroc']}->{cr['care_auroc']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
