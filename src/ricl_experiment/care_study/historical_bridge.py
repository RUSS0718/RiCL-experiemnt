"""Zero-API bridge converting frozen historical multi-sample cohorts to CARE & CARE-Scale evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ricl_experiment.motivation_v5.data_audit import CohortProblem, load_all_cohorts

from .care_metrics import evaluate_calibration_mc
from .care_scale import compute_quintile_budget_flow, evaluate_care_scale_mc

TARGET_COHORTS = (
    "qwen3_14b_hard310_sc",
    "ds_v41_beyondaime100_sc",
    "ds_v41_beyondaime100_tir",
    "qwen3_14b_frozen200_sc",
    "ds_v41_frozen200_sc",
)


def cohort_to_care_pools(probs: list[CohortProblem]) -> dict[str, list[dict[str, Any]]]:
    """Convert CohortProblem list into CARE traces_by_prob dict."""
    pools: dict[str, list[dict[str, Any]]] = {}
    for p in probs:
        rows: list[dict[str, Any]] = []
        for idx, r in enumerate(p.routes):
            tot = int(r.total_tokens)
            reas = tot if r.truncated_length else int(0.85 * tot)
            rows.append({
                "problem_id": p.problem_id,
                "question_group_id": p.question_group_id,
                "source": p.dataset,
                "difficulty_tag": p.difficulty_tag,
                "split": p.cohort,
                "model": p.model_family,
                "sample_idx": idx,
                "prompt_tokens": 0,
                "reasoning_tokens": reas,
                "output_tokens": tot,
                "completion_tokens": max(0, tot - reas),
                "total_tokens": tot,
                "finish_reason": "length" if r.truncated_length else r.stop_reason,
                "is_length_truncated": bool(r.truncated_length),
                "is_parse_or_exec_empty": bool(r.no_answer and not r.truncated_length),
                "extracted_answer": r.extracted_answer,
                "correct": bool(r.correct),
                "response_text": "",
                "ok": True,
            })
        if rows:
            pools[p.problem_id] = rows
    return pools


def run_historical_care_eval(out_dir: Path, *, n_perms: int = 100) -> dict[str, Any]:
    """Evaluate CARE (lambda in 0, 0.5, 1) and CARE-Scale across frozen historical cohorts (0 API cost)."""
    cohorts = load_all_cohorts()
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    lines = [
        "# Historical Multi-Family CARE + CARE-Scale Evaluation (Zero API Cost)",
        "",
        "Evaluated across existing frozen cohorts (`Qwen3-14B hard310`, `DeepSeek-v4.1 beyondaime100`, `frozen200`).",
        "",
        "| Cohort (Model · N) | K_sub | Acc | SC AURC | CARE(λ=0.0) | CARE(λ=0.5) | CARE(λ=1.0) | Δ% (λ=0.5) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cname in TARGET_COHORTS:
        probs = cohorts.get(cname)
        if not probs:
            continue
        pools = cohort_to_care_pools(probs)
        k_vals = [len(v) for v in pools.values()]
        min_k = min(k_vals)
        med_k = sorted(k_vals)[len(k_vals) // 2]
        k_sub = min(med_k, 8) if med_k >= 4 else min_k

        lam_evals: dict[str, Any] = {}
        for lam in (0.0, 0.5, 1.0):
            lam_evals[str(lam)] = evaluate_calibration_mc(
                pools,
                method="SC",
                k_sub=k_sub,
                n_perms=n_perms,
                lam=lam,
            )

        scale_eval = (
            evaluate_care_scale_mc(pools, tau_stop=0.50, k_0=2, k_max=k_sub, n_perms=min(n_perms, 50))
            if k_sub >= 4
            else {}
        )
        flow_eval = compute_quintile_budget_flow(pools, tau_stop=0.50, k_0=2, k_max=k_sub) if k_sub >= 4 else {}

        results[cname] = {
            "model_family": probs[0].model_family,
            "n_problems": len(pools),
            "k_sub": k_sub,
            "calibration_by_lambda": lam_evals,
            "care_scale": scale_eval,
            "quintile_flow": flow_eval,
        }

        e0, e05, e1 = lam_evals["0.0"], lam_evals["0.5"], lam_evals["1.0"]
        lines.append(
            f"| `{cname}` ({probs[0].model_family} · {len(pools)}) | {k_sub} | {100*e05['accuracy']:.1f}% | "
            f"{e05['naive_aurc']:.5f} | {e0['care_aurc']:.5f} | **{e05['care_aurc']:.5f}** | "
            f"{e1['care_aurc']:.5f} | **{e05['rel_aurc_reduction_pct']:+.2f}%** |"
        )

    lines.extend(["", "## CARE-Scale Dynamic Policies on Multi-Sample Historical Cohorts (`K >= 4`)", ""])
    for cname, cd in results.items():
        sc = cd.get("care_scale") or {}
        if not sc:
            continue
        lines.extend([
            f"### `{cname}` (`{cd['model_family']}`, `n={cd['n_problems']}`, `K_max={cd['k_sub']}`)",
            "| Policy | Accuracy | Mean Tokens |",
            "| :--- | :---: | :---: |",
        ])
        for pname, pd in sc.items():
            lines.append(f"| `{pname}` | {100*pd['accuracy']:.1f}% | {pd['mean_tokens']:,.0f} |")
        lines.append("")

    (tables_dir / "HISTORICAL_CARE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    (tables_dir / "historical_care_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return results
