"""Pillar 2: Clean native 32k equal-budget 3-arm intervention audit with relaxed safe sandbox."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

from ricl_experiment.baselines.cisc import build_math_cot_prompt
from ricl_experiment.evaluation.answer import extract_final_answer
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError
from ricl_experiment.motivation_v5.grading import is_answer_correct
from ricl_experiment.motivation_v5.ms2_repair import (
    _MINIMAL_PATCH_PROMPT,
    _REFUTE_RESOLVE_PROMPT,
    _TOOL_REFUTATION_PROMPT,
    _paired_bootstrap_ci,
    _visible_ctx,
    extract_last_python_block,
)
from ricl_experiment.runtime.track1_verification import json_object

from .client_pool import CARE_MODELS, CareSSEClient
from .pool_builder import normalize_care_answer

RELAXED_MAX_CHARS = 12000
RELAXED_MAX_LINES = 120
_FORBIDDEN_SANDBOX_PATTERNS = (
    r"\bimport\s+(?:os|subprocess|shutil|socket|urllib|requests|http|pathlib|ctypes)\b",
    r"\bfrom\s+(?:os|subprocess|shutil|socket|urllib|requests|http|pathlib|ctypes)\s+import\b",
    r"\b(?:os\.system|os\.popen|eval|exec|__import__|open)\s*\(",
)


def run_relaxed_python(code: str, *, timeout_s: float = 3.0) -> dict[str, Any]:
    """Run math verification Python allowing `from sympy import *` and up to 120 lines in isolated subprocess."""
    if not code or not code.strip():
        return {"exec_ok": False, "stdout": "", "stderr": "", "error": "empty_code"}
    clean = code.strip()
    if len(clean) > RELAXED_MAX_CHARS or len(clean.splitlines()) > RELAXED_MAX_LINES:
        return {"exec_ok": False, "stdout": "", "stderr": "", "error": "relaxed_limit_exceeded"}
    for pat in _FORBIDDEN_SANDBOX_PATTERNS:
        if re.search(pat, clean):
            return {"exec_ok": False, "stdout": "", "stderr": "", "error": "forbidden_io_or_sys_call"}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", clean],
            timeout=timeout_s,
            capture_output=True,
            text=True,
        )
        ok = proc.returncode == 0
        err = "" if ok else (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"exit_{proc.returncode}")
        return {
            "exec_ok": ok,
            "stdout": proc.stdout[:3000],
            "stderr": proc.stderr[:1500],
            "error": err,
        }
    except subprocess.TimeoutExpired:
        return {"exec_ok": False, "stdout": "", "stderr": "", "error": f"timeout_{timeout_s}s"}
    except Exception as exc:
        return {"exec_ok": False, "stdout": "", "stderr": "", "error": str(exc)[:120]}


def select_pillar2_problems(harvest_rows: list[dict[str, Any]], *, max_n: int = 30) -> list[dict[str, Any]]:
    """Select up to `max_n` unsolved non-S5 checkpoints prioritized by S4 -> S1 -> S2."""
    unsolved = [
        r
        for r in harvest_rows
        if r.get("baseline_outcome") != "R" and r.get("obs_state") != "S5_seemingly_reliable"
    ]
    s34 = [r for r in unsolved if r.get("obs_state") in ("S3_fragile_consensus", "S4_disagreement")]
    s1 = [r for r in unsolved if r.get("obs_state") == "S1_code_failure"]
    s2 = [r for r in unsolved if r.get("obs_state") == "S2_truncation"]
    return (s34 + s1 + s2)[:max_n]


def run_pillar2_for_problem(client: CareSSEClient, row: dict[str, Any]) -> dict[str, Any]:
    """Run clean native 32k 3-arm comparison: Arm A Resample vs Arm B Patch vs Arm C Verify16k+Resolve16k."""
    pid = row["problem_id"]
    ref = row["reference_answer"]
    prob_text = row["problem"]
    r1, r2 = row["r1"], row["r2"]
    ctx = _visible_ctx(r1, r2)

    had_correct_route = bool(r1.get("correct") or r2.get("correct"))
    init_wrong_answers = {
        normalize_care_answer(r.get("extracted_answer"))
        for r in (r1, r2)
        if not r.get("correct") and normalize_care_answer(r.get("extracted_answer"))
    }

    # Arm A: Fresh native 32k resample
    t_a, _, rec_a = client.complete_messages(
        [{"role": "user", "content": build_math_cot_prompt(prob_text)}],
        role="p2_arm_a_resample_32k",
        max_output_tokens=32768,
        reasoning_effort="high",
        temperature=0.7,
        top_p=0.95,
    )
    ans_a = normalize_care_answer(extract_final_answer(t_a if rec_a.ok else None))
    ok_a = bool(ans_a and is_answer_correct(pid, ans_a, ref))

    # Arm B: Minimal Patch 32k (real traceback if S1 code error, else candidate review context)
    err_codes: list[str] = []
    err_msgs: list[str] = []
    for rk in (r1, r2):
        ce = rk.get("code_exec") or {}
        if ce.get("has_code") and not ce.get("exec_ok"):
            err_codes.append(f"# Route {rk.get('route')}\n{rk.get('code', '')}")
            err_msgs.append(f"Route {rk.get('route')}: {ce.get('error', '')}")
    patch_prompt = (
        _MINIMAL_PATCH_PROMPT.format(
            problem=prob_text,
            code="\n\n".join(err_codes),
            stderr="\n".join(err_msgs),
        )
        if err_codes
        else _MINIMAL_PATCH_PROMPT.format(
            problem=prob_text,
            code="# (no failing Python script in initial attempts)",
            stderr=f"Initial attempts (no code errors):\n{ctx}",
        )
    )
    t_b, _, rec_b = client.complete_messages(
        [{"role": "user", "content": patch_prompt}],
        role="p2_arm_b_patch_32k",
        max_output_tokens=32768,
        reasoning_effort="high",
        temperature=0.3,
        top_p=0.95,
    )
    ans_b = normalize_care_answer(extract_final_answer(t_b if rec_b.ok else None))
    ok_b = bool(ans_b and is_answer_correct(pid, ans_b, ref))

    # Arm C: Verify (16k native) + Resolve (16k native) using relaxed safe sandbox
    t_v, _, rec_v = client.complete_messages(
        [{"role": "user", "content": _TOOL_REFUTATION_PROMPT.format(problem=prob_text, context=ctx)}],
        role="p2_arm_c_verify_16k",
        max_output_tokens=16384,
        reasoning_effort="high",
        temperature=0.3,
        top_p=0.95,
    )
    parsed_v = json_object(t_v) if rec_v.ok else {}
    code_v = str(parsed_v.get("code") or "") or extract_last_python_block(t_v)
    ex_v = run_relaxed_python(code_v, timeout_s=3.0)
    stdout_v = str(ex_v.get("stdout") or "").strip()
    ev = (
        stdout_v[:1500]
        if ex_v.get("exec_ok") and stdout_v
        else f"exec_ok={ex_v.get('exec_ok')} error={ex_v.get('error') or 'empty_stdout'}"
    )

    t_c, _, rec_c = client.complete_messages(
        [{"role": "user", "content": _REFUTE_RESOLVE_PROMPT.format(problem=prob_text, context=ctx, evidence=ev)}],
        role="p2_arm_c_resolve_16k",
        max_output_tokens=16384,
        reasoning_effort="high",
        temperature=0.3,
        top_p=0.95,
    )
    ans_c = normalize_care_answer(extract_final_answer(t_c if rec_c.ok else None))
    ok_c = bool(ans_c and is_answer_correct(pid, ans_c, ref))

    def _anchored(ans: str | None, ok: bool) -> bool:
        return bool((not ok) and ans and ans in init_wrong_answers)

    return {
        "problem_id": pid,
        "model": row["model"],
        "obs_state": row["obs_state"],
        "baseline_outcome": row["baseline_outcome"],
        "had_correct_route": had_correct_route,
        "arm_a_resample_32k": {
            "ok": ok_a,
            "answer": ans_a,
            "tokens": rec_a.total_tokens,
            "call_ok": rec_a.ok,
            "anchored_bad": _anchored(ans_a, ok_a),
        },
        "arm_b_patch_32k": {
            "ok": ok_b,
            "answer": ans_b,
            "tokens": rec_b.total_tokens,
            "call_ok": rec_b.ok,
            "anchored_bad": _anchored(ans_b, ok_b),
        },
        "arm_c_verify16_resolve16": {
            "ok": ok_c,
            "answer": ans_c,
            "verify_tokens": rec_v.total_tokens,
            "resolve_tokens": rec_c.total_tokens,
            "tokens": rec_v.total_tokens + rec_c.total_tokens,
            "verify_exec_ok": bool(ex_v.get("exec_ok")),
            "verify_error": ex_v.get("error", ""),
            "call_ok": rec_v.ok and rec_c.ok,
            "anchored_bad": _anchored(ans_c, ok_c),
        },
    }


def summarize_pillar2(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize Arm A/B/C accuracy, paired tests, probe execution rate, anchoring, and NCG_1k."""
    if not records:
        return {"n": 0}
    n = len(records)
    ya = [1 if r["arm_a_resample_32k"]["ok"] else 0 for r in records]
    yb = [1 if r["arm_b_patch_32k"]["ok"] else 0 for r in records]
    yc = [1 if r["arm_c_verify16_resolve16"]["ok"] else 0 for r in records]

    def _vs(y1: list[int], y0: list[int]) -> dict[str, Any]:
        diffs = [100.0 * (a - b) for a, b in zip(y1, y0)]
        n10 = sum(1 for a, b in zip(y1, y0) if a == 1 and b == 0)
        n01 = sum(1 for a, b in zip(y1, y0) if a == 0 and b == 1)
        p = float(binomtest(min(n10, n01), n=n10 + n01, p=0.5).pvalue) if (n10 + n01) > 0 else 1.0
        return {
            "diff_pp": round(float(np.mean(diffs)), 2),
            "ci95": _paired_bootstrap_ci(diffs),
            "n10": n10,
            "n01": n01,
            "mcnemar_p": round(p, 4),
        }

    tok_a = sum(int(r["arm_a_resample_32k"]["tokens"]) for r in records)
    tok_b = sum(int(r["arm_b_patch_32k"]["tokens"]) for r in records)
    tok_c = sum(int(r["arm_c_verify16_resolve16"]["tokens"]) for r in records)
    v_exec = sum(1 for r in records if r["arm_c_verify16_resolve16"].get("verify_exec_ok"))
    had_good = [r for r in records if r.get("had_correct_route")]

    return {
        "n": n,
        "acc_a_resample_32k": round(sum(ya) / n, 4),
        "acc_b_patch_32k": round(sum(yb) / n, 4),
        "acc_c_verify16_resolve16": round(sum(yc) / n, 4),
        "b_vs_a": _vs(yb, ya),
        "c_vs_a": _vs(yc, ya),
        "verify_exec_ok_rate": round(v_exec / n, 4),
        "mean_tokens_a": round(tok_a / n, 1),
        "mean_tokens_b": round(tok_b / n, 1),
        "mean_tokens_c": round(tok_c / n, 1),
        "ncg_1k_a": round(sum(ya) / (tok_a / 1000.0), 4) if tok_a > 0 else 0.0,
        "ncg_1k_b": round(sum(yb) / (tok_b / 1000.0), 4) if tok_b > 0 else 0.0,
        "ncg_1k_c": round(sum(yc) / (tok_c / 1000.0), 4) if tok_c > 0 else 0.0,
        "anchored_bad_rate": {
            "A": round(sum(1 for r in records if r["arm_a_resample_32k"].get("anchored_bad")) / n, 4),
            "B": round(sum(1 for r in records if r["arm_b_patch_32k"].get("anchored_bad")) / n, 4),
            "C": round(sum(1 for r in records if r["arm_c_verify16_resolve16"].get("anchored_bad")) / n, 4),
        },
        "good_route_lost_count": {
            "n_had_good": len(had_good),
            "A": sum(1 for r in had_good if not r["arm_a_resample_32k"]["ok"]),
            "B": sum(1 for r in had_good if not r["arm_b_patch_32k"]["ok"]),
            "C": sum(1 for r in had_good if not r["arm_c_verify16_resolve16"]["ok"]),
        },
    }


def run_pillar2_audit(
    model: str,
    out_dir: Path,
    *,
    max_n: int = 30,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    """Run clean 32k Pillar 2 3-arm audit on Dev-60 harvest checkpoints."""
    repo_root = Path(__file__).resolve().parents[3]
    tag = model.replace(".", "_")
    h_path = repo_root / "artifacts" / "motivation_v5" / "ms2" / tag / "harvest.jsonl"
    if not h_path.exists():
        raise FileNotFoundError(f"{h_path} missing; Dev-60 MS2 harvest required.")
    harvested = [json.loads(l) for l in h_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    selected = select_pillar2_problems(harvested, max_n=max_n)

    p2_dir = out_dir / "pillar2" / tag
    p2_dir.mkdir(parents=True, exist_ok=True)
    res_path = p2_dir / "pillar2_32k.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if res_path.exists():
        for l in res_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                existing[r["problem_id"]] = r

    client = CareSSEClient(model=model)
    lock = threading.Lock()
    todo = [r for r in selected if r["problem_id"] not in existing]
    if todo:
        done_cnt = len(selected) - len(todo)
        total_cnt = len(selected)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(run_pillar2_for_problem, client, r): r for r in todo}
            for fut in as_completed(futs):
                try:
                    rec = fut.result()
                except AllKeysExhaustedError as exc:
                    print(f"[pillar2] {model} halted on key exhaustion: {exc}", flush=True)
                    break
                existing[rec["problem_id"]] = rec
                with lock:
                    done_cnt += 1
                    with res_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(
                        f"[pillar2] {model} {done_cnt}/{total_cnt} {rec['problem_id']} "
                        f"A={rec['arm_a_resample_32k']['ok']} B={rec['arm_b_patch_32k']['ok']} "
                        f"C={rec['arm_c_verify16_resolve16']['ok']} v_exec={rec['arm_c_verify16_resolve16']['verify_exec_ok']}",
                        flush=True,
                    )

    return [existing[r["problem_id"]] for r in selected if r["problem_id"] in existing]


def generate_pillar2_report(out_dir: Path, models: list[str] | None = None) -> dict[str, Any]:
    p2_root = out_dir / "pillar2"
    p2_root.mkdir(parents=True, exist_ok=True)
    target_models = models or list(CARE_MODELS.keys())
    per_model: dict[str, Any] = {}
    pooled: list[dict[str, Any]] = []
    lines = ["# Pillar 2 Report: Native 32k Equal-Budget Intervention Falsification", ""]

    for model in target_models:
        tag = model.replace(".", "_")
        r_path = p2_root / tag / "pillar2_32k.jsonl"
        if not r_path.exists():
            continue
        recs = [json.loads(l) for l in r_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not recs:
            continue
        pooled.extend(recs)
        overall = summarize_pillar2(recs)
        by_st: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            by_st[r["obs_state"]].append(r)
        per_model[model] = {"overall": overall, "by_state": {k: summarize_pillar2(v) for k, v in sorted(by_st.items())}}

    pooled_sum = summarize_pillar2(pooled) if pooled else {"n": 0}
    lines.append("| Scope | n | Arm A (Resample 32k) | Arm B (Patch 32k) | Arm C (Verify16+Resolve16) | B vs A (95% CI, p) | C vs A (95% CI, p) | Probe Exec OK | Tok (A / B / C) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :---: |")

    def _add(lbl: str, s: dict[str, Any]) -> None:
        if not s or s.get("n", 0) == 0:
            return
        ba, ca = s["b_vs_a"], s["c_vs_a"]
        lines.append(
            f"| {lbl} | {s['n']} | {100*s['acc_a_resample_32k']:.1f}% | {100*s['acc_b_patch_32k']:.1f}% | "
            f"{100*s['acc_c_verify16_resolve16']:.1f}% | {ba['diff_pp']:+.1f} `{ba['ci95']}` p={ba['mcnemar_p']:.3f} | "
            f"{ca['diff_pp']:+.1f} `{ca['ci95']}` p={ca['mcnemar_p']:.3f} | {100*s['verify_exec_ok_rate']:.0f}% | "
            f"{s['mean_tokens_a']:.0f} / {s['mean_tokens_b']:.0f} / {s['mean_tokens_c']:.0f} |"
        )

    for m, md in per_model.items():
        _add(f"`{m}` (All)", md["overall"])
        for st, sd in md["by_state"].items():
            _add(f"`{m}` ({st})", sd)
    if len(per_model) > 1:
        _add("**Pooled**", pooled_sum)
    lines.append("")

    summary = {"per_model": per_model, "pooled": pooled_sum}
    (p2_root / "PILLAR2_32K_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    (p2_root / "pillar2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
