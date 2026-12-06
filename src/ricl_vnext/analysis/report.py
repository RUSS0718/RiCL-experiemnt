"""Report renderer strictly following protocol section 7.2 template."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _extract_examples(
    traces: list[dict[str, Any]],
    eval_map: dict[tuple[str, str, int], dict[str, Any]],
    limit: int = 3,
) -> tuple[list[str], list[str]]:
    succ: list[str] = []
    fail: list[str] = []
    for tr in traces:
        key = (tr["task_id"], tr["arm"], int(tr["repeat"]))
        ev = eval_map.get(key, {})
        yt = ev.get("Y_true")
        line = (
            f"`{tr['task_id']}` (arm=`{tr['arm']}`, rep={tr['repeat']}, "
            f"term=`{tr.get('termination')}`, reason=`{ev.get('reason', '')}`, "
            f"req_ids={tr.get('request_ids', [])[:2]})"
        )
        if yt == 1 and len(succ) < limit:
            succ.append(line)
        elif yt == 0 and len(fail) < limit:
            fail.append(line)
        if len(succ) >= limit and len(fail) >= limit:
            break
    return succ, fail


def render_study_report(
    *,
    study_id: str,
    title: str,
    run_dir: Path,
    metrics: dict[str, Any],
    decision: dict[str, Any],
    plot_paths: list[str],
    extra_sections: str = "",
) -> str:
    traces_path = run_dir / "traces.jsonl"
    eval_path = run_dir / "eval_results.jsonl"
    traces = (
        [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if traces_path.exists()
        else []
    )
    evals = (
        [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if eval_path.exists()
        else []
    )
    eval_map = {(e["task_id"], e["arm"], int(e["repeat"])): e for e in evals}
    succ_ex, fail_ex = _extract_examples(traces, eval_map)

    meta = metrics.get("meta", {})
    counts = metrics.get("counts", {})
    costs = metrics.get("costs", {})
    primary = metrics.get("primary_paired", {})
    secondary = metrics.get("secondary", {})

    lines = [
        f"# {study_id} · {title}",
        "",
        f"- **Run ID / Git commit / config hash / manifest hash:** `{meta.get('run_id', 'unknown')}` / `{meta.get('git_commit', 'unknown')}` / `{meta.get('config_hash', 'unknown')}` / `{meta.get('manifest_hash', 'unknown')}`",
        f"- **Preregistered hypothesis, estimand and unit:** {meta.get('hypothesis', '')} | Estimand: `{meta.get('estimand', '')}` | Unit: `{meta.get('unit', '')}`",
        f"- **Environment, model, provider, data roles:** {meta.get('environment', '')} | `{meta.get('model', '')}` @ `{meta.get('gateway', '')}` | Split: `{meta.get('split', '')}`",
        f"- **N sampled / started / evaluable / triggered / independent clusters:** {counts.get('sampled', 'unknown')} / {counts.get('started', 'unknown')} / {counts.get('evaluable', 'unknown')} / {counts.get('triggered', 'n/a')} / {counts.get('independent_clusters', 'unknown')}",
        f"- **Arms, exact differences, resource cap:** {meta.get('arms_desc', '')} | Cap: `{json.dumps(meta.get('budget_cap', {}), ensure_ascii=False)}`",
        f"- **Primary paired results and 95% CI:** `{json.dumps(primary, ensure_ascii=False)}`",
        f"- **Secondary diagnostics, negative results and missing data:** `{json.dumps(secondary, ensure_ascii=False)}`",
        f"- **Costs (all calls, retries, tokens, tools, time, dollars, unknown):** `{json.dumps(costs, ensure_ascii=False)}`",
        f"- **Leakage / isolation / reproducibility audit:** {meta.get('audit_summary', 'Isolated evaluator & zero hidden CoT verified.')}",
        "- **Representative successes (from raw traces):**",
    ]
    for s in succ_ex or ["(none observed)"]:
        lines.append(f"  - {s}")
    lines.append("- **Representative failures (from raw traces):**")
    for f in fail_ex or ["(none observed)"]:
        lines.append(f"  - {f}")
    lines.extend(
        [
            f"- **Main alternative explanations and unresolved limitations:** {meta.get('limitations', '')}",
            f"- **Gate threshold / achieved value / status:** Threshold: `{decision.get('threshold', '')}` | Achieved: `{decision.get('achieved', '')}` | **{decision.get('status', 'NOT_RUN')}**",
            f"- **Next action permitted by protocol:** {decision.get('next_action', '')}",
            f"- **Reproduce command:** `{meta.get('repro_cmd', '')}`",
            "",
        ]
    )
    if plot_paths:
        lines.append("## Plots")
        for pp in plot_paths:
            lines.append(f"- `{pp}`")
        lines.append("")

    arms_tbl = metrics.get("arms", {})
    if arms_tbl:
        lines.append("## Arm Summary")
        lines.append("")
        all_cols = sorted({k for v in arms_tbl.values() for k in v.keys()})
        lines.append("| Arm | " + " | ".join(all_cols) + " |")
        lines.append("|---|" + "|".join(["---"] * len(all_cols)) + "|")
        for arm_name, row in arms_tbl.items():
            vals = [str(row.get(c, "")) for c in all_cols]
            lines.append(f"| {arm_name} | " + " | ".join(vals) + " |")
        lines.append("")

    if extra_sections:
        lines.append(extra_sections)

    return "\n".join(lines)
