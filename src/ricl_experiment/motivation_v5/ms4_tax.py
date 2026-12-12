"""MS4-A: Verification Tax vs Evidence Value Causal Decomposition (Full vs Reduced vs Verify+Solver)."""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

from ricl_experiment.evaluation.answer import extract_final_answer
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError, JiyuanGLMClient
from ricl_experiment.runtime.track1_verification import json_object, run_sandbox_probe

from .grading import is_answer_correct
from .ms2_repair import (
    _EXTRA_COT_PROMPT,
    _REFUTE_RESOLVE_PROMPT,
    _TOOL_REFUTATION_PROMPT,
    MAX_SCRIPT_CHARS,
    MAX_SCRIPT_LINES,
    MODEL_CONFIGS,
    SANDBOX_TIMEOUT_S,
    _paired_bootstrap_ci,
    _visible_ctx,
    extract_last_python_block,
)

MS4_FULL_BUDGET = 8192
MS4_VERIFY_CAP = 2048
MS4_REDUCED_BUDGET = 6144


def _cap_for_budget(prompt: str, total_budget: int) -> int:
    return max(2048, total_budget - max(512, len(prompt) // 3))


def select_ms4_problems(harvested: list[dict[str, Any]], *, n_per_model: int = 20) -> list[dict[str, Any]]:
    """Select up to 20 unsolved non-S5 checkpoints: all unsolved S3 & S4, then fill from S1."""
    unsolved = [r for r in harvested if r.get("baseline_outcome") != "R" and r.get("obs_state") != "S5_seemingly_reliable"]
    s3 = [r for r in unsolved if r.get("obs_state") == "S3_fragile_consensus"]
    s4 = [r for r in unsolved if r.get("obs_state") == "S4_disagreement"]
    s1 = [r for r in unsolved if r.get("obs_state") == "S1_code_failure"]
    selected = (s3 + s4 + s1)[:n_per_model]
    return selected


def run_ms4a_for_problem(
    client: JiyuanGLMClient,
    row: dict[str, Any],
    *,
    effort: str,
) -> dict[str, Any]:
    """Run Arm A (Full 8k Solver), Arm B (Reduced 6k Solver), and Arm C (2k Verify + 6k Solver)."""
    pid = row["problem_id"]
    ref = row["reference_answer"]
    prob_text = row["problem"]
    r1, r2 = row["r1"], row["r2"]
    ctx = _visible_ctx(r1, r2)

    # Arm A: Full Solver (8,192 budget)
    p_a = _EXTRA_COT_PROMPT.format(problem=prob_text, context=ctx)
    t_a, rec_a = client.complete(
        p_a,
        role="ms4_arm_a_full",
        max_output_tokens=_cap_for_budget(p_a, MS4_FULL_BUDGET),
        reasoning_effort=effort,
    )
    ans_a = extract_final_answer(t_a if rec_a.ok else None)
    ok_a = bool(ans_a and is_answer_correct(pid, ans_a, ref))

    # Arm B: Reduced Solver (6,144 budget, no verification evidence)
    p_b = _EXTRA_COT_PROMPT.format(problem=prob_text, context=ctx)
    t_b, rec_b = client.complete(
        p_b,
        role="ms4_arm_b_reduced",
        max_output_tokens=_cap_for_budget(p_b, MS4_REDUCED_BUDGET),
        reasoning_effort=effort,
    )
    ans_b = extract_final_answer(t_b if rec_b.ok else None)
    ok_b = bool(ans_b and is_answer_correct(pid, ans_b, ref))

    # Arm C: Verify (up to 2,048) + Solver (6,144 budget with sandbox evidence)
    t_v, rec_v = client.complete(
        _TOOL_REFUTATION_PROMPT.format(problem=prob_text, context=ctx),
        role="ms4_arm_c_verify",
        max_output_tokens=MS4_VERIFY_CAP,
        reasoning_effort="low",
        json_mode=True,
    )
    parsed_v = json_object(t_v) if rec_v.ok else {}
    code_v = str(parsed_v.get("code") or "") or extract_last_python_block(t_v)
    if code_v:
        ex_v = run_sandbox_probe(
            code_v,
            timeout_s=SANDBOX_TIMEOUT_S,
            max_chars=MAX_SCRIPT_CHARS,
            max_lines=MAX_SCRIPT_LINES,
        )
    else:
        ex_v = {"exec_ok": False, "stdout": "", "error": "no_code_generated"}

    stdout_v = str(ex_v.get("stdout") or "").strip()
    if ex_v.get("exec_ok") and stdout_v:
        evidence = stdout_v[:1000]
    else:
        evidence = f"Verification execution did not produce output (exec_ok={ex_v.get('exec_ok')}, error={ex_v.get('error') or 'empty_stdout'})."

    p_c = _REFUTE_RESOLVE_PROMPT.format(problem=prob_text, context=ctx, evidence=evidence)
    t_c, rec_c = client.complete(
        p_c,
        role="ms4_arm_c_resolve",
        max_output_tokens=_cap_for_budget(p_c, MS4_REDUCED_BUDGET),
        reasoning_effort=effort,
    )
    ans_c = extract_final_answer(t_c if rec_c.ok else None)
    ok_c = bool(ans_c and is_answer_correct(pid, ans_c, ref))

    return {
        "problem_id": pid,
        "question_group_id": row.get("question_group_id", pid),
        "model": row["model"],
        "obs_state": row["obs_state"],
        "state_bucket": "S3+S4" if row["obs_state"] in ("S3_fragile_consensus", "S4_disagreement") else "S1",
        "baseline_outcome": row["baseline_outcome"],
        "arm_a_full": {"ok": ok_a, "answer": ans_a, "tokens": rec_a.total_tokens, "call_ok": rec_a.ok},
        "arm_b_reduced": {"ok": ok_b, "answer": ans_b, "tokens": rec_b.total_tokens, "call_ok": rec_b.ok},
        "arm_c_verify": {
            "ok": ok_c,
            "answer": ans_c,
            "verify_tokens": rec_v.total_tokens,
            "resolve_tokens": rec_c.total_tokens,
            "tokens": rec_v.total_tokens + rec_c.total_tokens,
            "verify_exec_ok": bool(ex_v.get("exec_ok")),
            "call_ok": rec_v.ok and rec_c.ok,
        },
    }


def _paired_acc_stats(ys_1: list[int], ys_0: list[int]) -> dict[str, Any]:
    diffs = [100.0 * (a - b) for a, b in zip(ys_1, ys_0)]
    n10 = sum(1 for a, b in zip(ys_1, ys_0) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(ys_1, ys_0) if a == 0 and b == 1)
    pval = float(binomtest(min(n10, n01), n=n10 + n01, p=0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {
        "diff_pp": round(float(np.mean(diffs)), 2) if diffs else 0.0,
        "bootstrap_95ci": _paired_bootstrap_ci(diffs),
        "n10": n10,
        "n01": n01,
        "mcnemar_p": round(pval, 4),
    }


def summarize_ms4_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Opportunity Cost (A-B), Evidence Gain (C-B), Net Gain (C-A), and MS4-B Gate."""
    if not records:
        return {"n": 0}
    n = len(records)
    ya = [1 if r["arm_a_full"]["ok"] else 0 for r in records]
    yb = [1 if r["arm_b_reduced"]["ok"] else 0 for r in records]
    yc = [1 if r["arm_c_verify"]["ok"] else 0 for r in records]
    tok_a = sum(int(r["arm_a_full"]["tokens"]) for r in records)
    tok_b = sum(int(r["arm_b_reduced"]["tokens"]) for r in records)
    tok_c = sum(int(r["arm_c_verify"]["tokens"]) for r in records)
    exec_c = sum(1 for r in records if r["arm_c_verify"].get("verify_exec_ok"))

    acc_a = sum(ya) / n
    acc_b = sum(yb) / n
    acc_c = sum(yc) / n
    opp_cost = 100.0 * (acc_a - acc_b)
    ev_gain = 100.0 * (acc_c - acc_b)
    net_gain = 100.0 * (acc_c - acc_a)
    return {
        "n": n,
        "acc_a": round(acc_a, 4),
        "acc_b": round(acc_b, 4),
        "acc_c": round(acc_c, 4),
        "opportunity_cost_pp": round(opp_cost, 2),
        "evidence_gain_pp": round(ev_gain, 2),
        "net_gain_c_minus_a_pp": round(net_gain, 2),
        "c_vs_a": _paired_acc_stats(yc, ya),
        "c_vs_b": _paired_acc_stats(yc, yb),
        "mean_tokens_a": round(tok_a / n, 1),
        "mean_tokens_b": round(tok_b / n, 1),
        "mean_tokens_c": round(tok_c / n, 1),
        "verify_exec_ok_rate": round(exec_c / n, 4),
        "ncg_1k_a": round(sum(ya) / (tok_a / 1000.0), 4) if tok_a > 0 else 0.0,
        "ncg_1k_c": round(sum(yc) / (tok_c / 1000.0), 4) if tok_c > 0 else 0.0,
        "ms4b_gate_pass": bool(net_gain > 0.0 and ev_gain > opp_cost),
    }


def run_ms4a(
    model: str,
    out_dir: Path,
    *,
    n_per_model: int = 20,
    max_workers: int = 4,
) -> list[dict[str, Any]]:
    """Run MS4-A on selected unsolved Dev-60 checkpoints for one model."""
    cfg = MODEL_CONFIGS[model]
    model_tag = model.replace(".", "_")
    h_path = out_dir / "ms2" / model_tag / "harvest.jsonl"
    if not h_path.exists():
        raise FileNotFoundError(f"{h_path} missing; run ms2-harvest first.")
    harvested = [json.loads(l) for l in h_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    selected = select_ms4_problems(harvested, n_per_model=n_per_model)

    ms4_mdir = out_dir / "ms4" / model_tag
    ms4_mdir.mkdir(parents=True, exist_ok=True)
    res_path = ms4_mdir / "ms4a_results.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if res_path.exists():
        for line in res_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[r["problem_id"]] = r

    client = JiyuanGLMClient(model=model, timeout=300.0, max_retries_per_call=1)
    lock = threading.Lock()
    todo = [r for r in selected if r["problem_id"] not in existing]
    if todo:
        done_cnt = len(selected) - len(todo)
        total_cnt = len(selected)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(run_ms4a_for_problem, client, r, effort=cfg["effort"]): r for r in todo}
            for fut in as_completed(futs):
                try:
                    rec = fut.result()
                except AllKeysExhaustedError as exc:
                    print(f"[ms4-run] {model} halted cleanly on key exhaustion: {exc}", flush=True)
                    break
                existing[rec["problem_id"]] = rec
                with lock:
                    done_cnt += 1
                    with res_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(
                        f"[ms4-run] {model} {done_cnt}/{total_cnt} {rec['problem_id']} "
                        f"state={rec['state_bucket']} A={rec['arm_a_full']['ok']} "
                        f"B={rec['arm_b_reduced']['ok']} C={rec['arm_c_verify']['ok']} "
                        f"exhausted={client.exhausted_keys}",
                        flush=True,
                    )
    return [existing[r["problem_id"]] for r in selected if r["problem_id"] in existing]


def generate_ms4_report(out_dir: Path, models: list[str] | None = None) -> dict[str, Any]:
    """Aggregate MS4-A results across models and state buckets, emit MS4_REPORT.md & ms4_summary.json."""
    ms4_root = out_dir / "ms4"
    ms4_root.mkdir(parents=True, exist_ok=True)
    target_models = models or list(MODEL_CONFIGS.keys())

    per_model: dict[str, Any] = {}
    pooled: list[dict[str, Any]] = []
    lines = ["# MS4 Report: Verification Tax vs Evidence Value (MS4-A Decomposition)", ""]

    for model in target_models:
        tag = model.replace(".", "_")
        r_path = ms4_root / tag / "ms4a_results.jsonl"
        if not r_path.exists():
            continue
        recs = [json.loads(l) for l in r_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not recs:
            continue
        pooled.extend(recs)
        overall = summarize_ms4_records(recs)
        by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            by_bucket[r["state_bucket"]].append(r)
        bucket_sum = {b: summarize_ms4_records(sub) for b, sub in sorted(by_bucket.items())}
        per_model[model] = {"overall": overall, "by_bucket": bucket_sum}

    pooled_overall = summarize_ms4_records(pooled) if pooled else {"n": 0}
    pooled_by_bucket: dict[str, Any] = {}
    if pooled:
        pb: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in pooled:
            pb[r["state_bucket"]].append(r)
        pooled_by_bucket = {b: summarize_ms4_records(sub) for b, sub in sorted(pb.items())}

    ms4b_gate = bool(
        pooled_overall.get("ms4b_gate_pass")
        or any(v["overall"].get("ms4b_gate_pass") for v in per_model.values())
    )
    verdict = "GO (Proceed to MS4-B)" if (pooled_overall.get("net_gain_c_minus_a_pp", 0.0) >= 3.0 and ms4b_gate) else "NO-GO (Skip MS4-B & Archive Counterfactual Verification)"

    lines.append(f"- **Overall MS4 Verdict**: **`{verdict}`**")
    lines.append("")
    lines.append("| Scope / Bucket | n | Acc(A Full) | Acc(B Reduced) | Acc(C Verify+Solver) | Opp Cost (A-B) | Evidence Gain (C-B) | Net Gain (C-A, 95% CI, McNemar p) | Verify Exec OK | Tok A / B / C |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |")

    def _add_row(label: str, s: dict[str, Any]) -> None:
        if not s or s.get("n", 0) == 0:
            return
        ca = s["c_vs_a"]
        lines.append(
            f"| {label} | {s['n']} | {100*s['acc_a']:.1f}% | {100*s['acc_b']:.1f}% | {100*s['acc_c']:.1f}% | "
            f"{s['opportunity_cost_pp']:+.1f} pp | {s['evidence_gain_pp']:+.1f} pp | "
            f"**{s['net_gain_c_minus_a_pp']:+.1f} pp** `{ca['bootstrap_95ci']}` p={ca['mcnemar_p']:.3f} | "
            f"{100*s['verify_exec_ok_rate']:.0f}% | {s['mean_tokens_a']:.0f} / {s['mean_tokens_b']:.0f} / {s['mean_tokens_c']:.0f} |"
        )

    for model, md in per_model.items():
        _add_row(f"`{model}` (All)", md["overall"])
        for b, bs in md["by_bucket"].items():
            _add_row(f"`{model}` ({b})", bs)
    _add_row("**Pooled (All)**", pooled_overall)
    for b, bs in pooled_by_bucket.items():
        _add_row(f"**Pooled ({b})**", bs)
    lines.append("")

    summary = {
        "per_model": per_model,
        "pooled": {"overall": pooled_overall, "by_bucket": pooled_by_bucket},
        "ms4b_gate": ms4b_gate,
        "verdict": verdict,
    }
    (ms4_root / "MS4_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    (ms4_root / "ms4_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
