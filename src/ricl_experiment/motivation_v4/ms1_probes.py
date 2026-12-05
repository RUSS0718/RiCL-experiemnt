"""MS1: Probe discriminative value (Random vs Generic Critic vs Active Discriminative)."""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ricl_experiment.runtime.track1_verification import (
    audit_probe_guardrails,
    json_object,
    run_sandbox_probe,
)

from .client import JiyuanGLMClient

MAX_SCRIPTS_PER_ARM = 2
PROBE_MAX_TOKENS = 12288
PROBE_REASONING_EFFORT = "low"
SANDBOX_TIMEOUT_S = 2.0
MAX_SCRIPT_CHARS = 4500
MAX_SCRIPT_LINES = 45

_MS1A_RANDOM_PROMPT = """You are testing a candidate mathematical answer using random or small boundary numerical checks in Python.
Do NOT analyze or critique the proof steps. Simply write up to 2 short, bounded Python scripts (<= 40 lines each, using only standard library `math`, `fractions`, `itertools`, `random`, or `sympy`) that test the problem conditions on random/small instances or boundary cases against the candidate final answer.

Rules:
- Each script MUST print either `VERDICT: FALSIFIED | <concise counterexample witness>` or `VERDICT: CONSISTENT | <summary>`.
- Never print `FALSIFIED` unless a concrete mathematical contradiction or counterexample is explicitly verified in code.
- Return strict JSON:
{{"scripts": [{{"purpose": "...", "code": "..."}}]}}

Problem:
{problem}

Candidate Final Answer: {candidate_answer}
"""

_MS1B_CRITIC_PROMPT = """You are a rigorous mathematics critic. Read the problem and candidate solution below and judge whether the solution contains a critical mathematical error or unjustified leap.

Return strict JSON:
{{
  "critic_verdict": "flawed" | "valid" | "uncertain",
  "suspected_flaw": "Concise statement of the most suspicious claim or step (empty if valid)",
  "flaw_location": "Brief quote or step description"
}}

Problem:
{problem}

Candidate Solution:
{solution_excerpt}
"""

_MS1B_CODE_PROMPT = """Convert the critic's suspected flaw below into up to 2 bounded executable Python verification scripts (<= 40 lines each, using only `sympy`, `math`, `fractions`, `itertools`, `collections`, `functools`) to test whether the suspected claim actually fails on concrete cases or algebraically.

Rules:
- Each script MUST print either `VERDICT: FALSIFIED | <concrete witness>` or `VERDICT: CONSISTENT | <summary>`.
- Do NOT print `FALSIFIED` unless an explicit mathematical condition fails in the script.
- Return strict JSON:
{{"scripts": [{{"purpose": "...", "code": "..."}}]}}

Problem:
{problem}

Critic Suspected Flaw:
{suspected_flaw}
"""

_MS1C_EXTRACT_PROMPT = """Identify 1 to 2 explicit, falsifiable critical assumptions or claims inside the candidate solution(s) below. Focus on implicit generalizations, boundary conditions, independence/symmetry leaps, parity/mod assumptions, or shared unproven claims across routes.

Return strict JSON:
{{
  "assumptions": [
    {{
      "id": "A1",
      "claim": "Exact mathematical assumption or intermediate claim to falsify",
      "why_critical": "Why the final answer depends on this assumption",
      "shared_across_routes": true
    }}
  ]
}}

Problem:
{problem}

Candidate Context:
{candidate_context}
"""

_MS1C_PROBE_PROMPT = """Design up to 2 targeted, deterministic discriminative Python scripts (<= 40 lines each, using ONLY `sympy`, `math`, `fractions`, `itertools`, `collections`, `functools`; NO `random`) to actively attempt to FALSIFY the target assumptions below (`do(not A_i)` / exact small-scale counterexample search / symbolic contradiction).

Rules:
- Each script must encode the exact problem constraints cleanly (avoid raw floating-point `==` equality; use `Fraction`, integers, or `sympy` exact math).
- Each script MUST print either `VERDICT: FALSIFIED | target=A1 | witness=...` when an explicit valid counterexample violating the assumption or candidate claim is found, or `VERDICT: CONSISTENT | ...` otherwise.
- Return strict JSON:
{{"probes": [{{"target_assumption_id": "A1", "code": "..."}}]}}

Problem:
{problem}

Target Assumptions:
{assumptions_json}

Candidate Answer: {candidate_answer}
"""

_MS1C_AUDIT_PROMPT = """You are an independent mathematical faithfulness auditor. Inspect ONLY the problem statement, the target assumption, the Python script, and its stdout below.
Determine whether the script faithfully encodes the problem's real constraints and whether its reported counterexample genuinely refutes the assumption/candidate (as opposed to misreading the problem, dropping a constraint, using floating-point inaccuracy, or trivial hardcoding).

Return strict JSON:
{{
  "verdict": "faithful" | "flawed",
  "counterexample_valid": true | false,
  "reason": "Concise explanation of faithfulness or exact bug"
}}

Problem:
{problem}

Target Assumption:
{assumption}

Python Script:
```python
{code}
```

Sandbox Stdout:
{stdout}
"""


def parse_probe_verdict(stdout: str) -> tuple[bool, str]:
    """Parse explicit VERDICT: FALSIFIED | ... without matching 'NOT FALSIFIED'."""
    if not stdout:
        return False, ""
    for line in stdout.splitlines():
        s = line.strip()
        if re.match(r"^VERDICT\s*:\s*FALSIFIED\b", s, flags=re.IGNORECASE):
            return True, s
    return False, ""


def candidate_visible_text(cand: dict[str, Any]) -> str:
    """Return candidate content text, falling back to reasoning_trace when mid-thought truncated."""
    text = str(cand.get("text") or "").strip()
    if text:
        return text
    r_trace = str(cand.get("reasoning_trace") or "").strip()
    if r_trace:
        return f"[Truncated Reasoning Trace (no final boxed answer)]:\n{r_trace}"
    return ""


def select_target_candidate(row: dict[str, Any]) -> dict[str, Any]:
    """Select the frozen candidate route deterministically for MS1/MS2."""
    r1 = row["r1"]
    r2 = row["r2"]
    state = row["state"]
    if state in ("CC", "WC"):
        return r1
    # For SF: prioritize an incorrect route with visible reasoning/content.
    if not r1.get("correct") and candidate_visible_text(r1):
        return r1
    if not r2.get("correct") and candidate_visible_text(r2):
        return r2
    return r1 if len(candidate_visible_text(r1)) >= len(candidate_visible_text(r2)) else r2


def _excerpt_text(text: str, max_chars: int = 9000) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + "\n...[truncated middle]...\n" + text[-tail:]


def _execute_probe_scripts(
    scripts: list[dict[str, Any]],
    *,
    strict_guardrails: bool,
) -> list[dict[str, Any]]:
    executions: list[dict[str, Any]] = []
    for item in scripts[:MAX_SCRIPTS_PER_ARM]:
        code = str(item.get("code") or "").strip()
        if not code:
            continue
        guard = audit_probe_guardrails(
            code, max_chars=MAX_SCRIPT_CHARS, max_lines=MAX_SCRIPT_LINES
        )
        res = run_sandbox_probe(
            code,
            timeout_s=SANDBOX_TIMEOUT_S,
            max_chars=MAX_SCRIPT_CHARS,
            max_lines=MAX_SCRIPT_LINES,
        )
        claimed, witness = parse_probe_verdict(res.get("stdout", ""))
        passed_guard = bool(guard["can_flip"] and not guard["has_raw_float_eq"]) if strict_guardrails else bool(guard["ast_valid"])
        executions.append(
            {
                "purpose": str(item.get("purpose") or item.get("target_assumption_id") or ""),
                "target_assumption_id": str(item.get("target_assumption_id") or ""),
                "code": code,
                "guardrails": guard,
                "passed_guardrails": passed_guard,
                "exec_ok": bool(res.get("ok")),
                "timed_out": bool(res.get("timed_out")),
                "stdout": str(res.get("stdout") or "")[:2000],
                "error": str(res.get("error") or "")[:500],
                "claimed_falsified": claimed,
                "witness": witness,
            }
        )
    return executions


def run_ms1_for_problem(client: JiyuanGLMClient, row: dict[str, Any]) -> dict[str, Any]:
    """Run MS1-A, MS1-B, and MS1-C on one frozen problem."""
    prob_text = row["problem"]
    cand = select_target_candidate(row)
    cand_ans = cand.get("extracted_answer") or "NO_EXTRACTED_ANSWER"
    cand_excerpt = _excerpt_text(candidate_visible_text(cand))

    # --- MS1-A: Random Probe ---
    usages_a: list[dict[str, Any]] = []
    raw_a, rec_a = client.complete(
        _MS1A_RANDOM_PROMPT.format(problem=prob_text, candidate_answer=cand_ans),
        role="ms1_a_random_probe",
        max_output_tokens=PROBE_MAX_TOKENS,
        reasoning_effort=PROBE_REASONING_EFFORT,
        json_mode=True,
    )
    usages_a.append(rec_a.to_dict())
    obj_a = json_object(raw_a)
    scripts_a = obj_a.get("scripts") if isinstance(obj_a.get("scripts"), list) else []
    execs_a = _execute_probe_scripts(
        [s for s in scripts_a if isinstance(s, dict)], strict_guardrails=False
    )
    falsified_a = any(e["exec_ok"] and e["claimed_falsified"] for e in execs_a)

    # --- MS1-B: Generic Critic Probe ---
    usages_b: list[dict[str, Any]] = []
    raw_b1, rec_b1 = client.complete(
        _MS1B_CRITIC_PROMPT.format(problem=prob_text, solution_excerpt=cand_excerpt),
        role="ms1_b_critic",
        max_output_tokens=PROBE_MAX_TOKENS,
        reasoning_effort=PROBE_REASONING_EFFORT,
        json_mode=True,
    )
    usages_b.append(rec_b1.to_dict())
    obj_b1 = json_object(raw_b1)
    critic_verdict = str(obj_b1.get("critic_verdict") or "uncertain").lower()
    suspected_flaw = str(obj_b1.get("suspected_flaw") or "").strip()
    critic_raw_flagged = critic_verdict == "flawed" and bool(suspected_flaw)

    execs_b: list[dict[str, Any]] = []
    if suspected_flaw or critic_verdict != "valid":
        flaw_desc = suspected_flaw or "General suspicion on the solution logic and final answer."
        raw_b2, rec_b2 = client.complete(
            _MS1B_CODE_PROMPT.format(problem=prob_text, suspected_flaw=flaw_desc),
            role="ms1_b_critic_code",
            max_output_tokens=PROBE_MAX_TOKENS,
            reasoning_effort=PROBE_REASONING_EFFORT,
            json_mode=True,
        )
        usages_b.append(rec_b2.to_dict())
        obj_b2 = json_object(raw_b2)
        scripts_b = obj_b2.get("scripts") if isinstance(obj_b2.get("scripts"), list) else []
        execs_b = _execute_probe_scripts(
            [s for s in scripts_b if isinstance(s, dict)], strict_guardrails=False
        )
    falsified_b = any(e["exec_ok"] and e["claimed_falsified"] for e in execs_b)

    # --- MS1-C: Active Discriminative Probe + AST Guardrail + Faithfulness Audit ---
    usages_c: list[dict[str, Any]] = []
    if row["state"] in ("CC", "WC"):
        ctx = (
            f"Route 1 (answer={row['r1'].get('extracted_answer')}):\n"
            f"{_excerpt_text(candidate_visible_text(row['r1']), 4500)}\n\n"
            f"Route 2 (answer={row['r2'].get('extracted_answer')}):\n"
            f"{_excerpt_text(candidate_visible_text(row['r2']), 4500)}"
        )
    else:
        ctx = f"Primary Candidate (answer={cand_ans}):\n{cand_excerpt}"

    raw_c1, rec_c1 = client.complete(
        _MS1C_EXTRACT_PROMPT.format(problem=prob_text, candidate_context=ctx),
        role="ms1_c_extract",
        max_output_tokens=PROBE_MAX_TOKENS,
        reasoning_effort=PROBE_REASONING_EFFORT,
        json_mode=True,
    )
    usages_c.append(rec_c1.to_dict())
    obj_c1 = json_object(raw_c1)
    assumptions = obj_c1.get("assumptions") if isinstance(obj_c1.get("assumptions"), list) else []
    assumptions = [a for a in assumptions if isinstance(a, dict)][:2]

    execs_c: list[dict[str, Any]] = []
    if assumptions:
        raw_c2, rec_c2 = client.complete(
            _MS1C_PROBE_PROMPT.format(
                problem=prob_text,
                assumptions_json=json.dumps(assumptions, ensure_ascii=False, indent=2),
                candidate_answer=cand_ans,
            ),
            role="ms1_c_probe",
            max_output_tokens=PROBE_MAX_TOKENS,
            reasoning_effort=PROBE_REASONING_EFFORT,
            json_mode=True,
        )
        usages_c.append(rec_c2.to_dict())
        obj_c2 = json_object(raw_c2)
        probes_c = obj_c2.get("probes") if isinstance(obj_c2.get("probes"), list) else []
        execs_c = _execute_probe_scripts(
            [p for p in probes_c if isinstance(p, dict)], strict_guardrails=True
        )

    # Faithfulness Audit on every MS1-C script that claimed FALSIFIED (or first executable probe).
    assumption_map = {str(a.get("id") or f"A{i+1}"): a for i, a in enumerate(assumptions)}
    for ex in execs_c:
        ex["audit_ran"] = False
        ex["audit_faithful"] = False
        ex["audit_reason"] = ""
        if ex["exec_ok"] and ex["passed_guardrails"] and ex["claimed_falsified"]:
            tid = ex.get("target_assumption_id") or "A1"
            a_obj = assumption_map.get(tid) or (assumptions[0] if assumptions else {})
            a_text = str(a_obj.get("claim") or "")
            raw_aud, rec_aud = client.complete(
                _MS1C_AUDIT_PROMPT.format(
                    problem=prob_text,
                    assumption=a_text,
                    code=ex["code"],
                    stdout=ex["stdout"],
                ),
                role="ms1_c_audit",
                max_output_tokens=PROBE_MAX_TOKENS,
                reasoning_effort=PROBE_REASONING_EFFORT,
                json_mode=True,
            )
            usages_c.append(rec_aud.to_dict())
            aud_obj = json_object(raw_aud)
            ex["audit_ran"] = True
            ex["audit_faithful"] = (
                str(aud_obj.get("verdict") or "").lower() == "faithful"
                and aud_obj.get("counterexample_valid") is True
            )
            ex["audit_reason"] = str(aud_obj.get("reason") or "")

    raw_falsified_c = any(e["exec_ok"] and e["claimed_falsified"] for e in execs_c)
    audited_falsified_c = any(
        e["exec_ok"] and e["passed_guardrails"] and e["claimed_falsified"] and e["audit_faithful"]
        for e in execs_c
    )

    return {
        "problem_id": row["problem_id"],
        "domain": row["domain"],
        "state": row["state"],
        "substate": row["substate"],
        "reference_answer": row["reference_answer"],
        "target_candidate_answer": cand_ans,
        "target_candidate_correct": bool(cand.get("correct")),
        "ms1_a": {
            "executions": execs_a,
            "any_ast_valid": any(e["guardrails"]["ast_valid"] for e in execs_a),
            "any_exec_ok": any(e["exec_ok"] for e in execs_a),
            "claimed_falsified": falsified_a,
            "usages": usages_a,
            "extra_tokens": sum(int(u.get("total_tokens", 0)) for u in usages_a),
        },
        "ms1_b": {
            "critic_verdict": critic_verdict,
            "suspected_flaw": suspected_flaw,
            "critic_raw_flagged": critic_raw_flagged,
            "executions": execs_b,
            "any_ast_valid": any(e["guardrails"]["ast_valid"] for e in execs_b),
            "any_exec_ok": any(e["exec_ok"] for e in execs_b),
            "claimed_falsified": falsified_b,
            "usages": usages_b,
            "extra_tokens": sum(int(u.get("total_tokens", 0)) for u in usages_b),
        },
        "ms1_c": {
            "assumptions": assumptions,
            "executions": execs_c,
            "any_ast_valid": any(e["guardrails"]["ast_valid"] for e in execs_c),
            "any_guardrails_ok": any(e["passed_guardrails"] for e in execs_c),
            "any_exec_ok": any(e["exec_ok"] for e in execs_c),
            "raw_claimed_falsified": raw_falsified_c,
            "audited_falsified": audited_falsified_c,
            "usages": usages_c,
            "extra_tokens": sum(int(u.get("total_tokens", 0)) for u in usages_c),
        },
    }


def export_ms1_audit_pack(
    frozen_rows: dict[str, dict[str, Any]],
    ms1_records: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, int]:
    """Export every claimed counterexample across MS1-A/B/C for manual fidelity inspection."""
    pack_rows: list[dict[str, Any]] = []
    md_lines = [
        "# MS1 Claimed Counterexamples Audit Pack",
        "",
        "Inspect every claimed `FALSIFIED` execution below to distinguish **TRUE counterexamples** "
        "from **BUGGY / INVALID scripts** (problem misread, dropped constraint, float error, or false positive on CC).",
        "",
    ]
    for rec in ms1_records:
        pid = rec["problem_id"]
        prob_text = frozen_rows[pid]["problem"]
        for arm_key, arm_label in (("ms1_a", "MS1-A Random"), ("ms1_b", "MS1-B Critic"), ("ms1_c", "MS1-C Active")):
            arm = rec[arm_key]
            for idx, ex in enumerate(arm.get("executions", []), start=1):
                if not ex.get("claimed_falsified"):
                    continue
                item = {
                    "problem_id": pid,
                    "state": rec["state"],
                    "domain": rec["domain"],
                    "arm": arm_key,
                    "script_idx": idx,
                    "target_assumption_id": ex.get("target_assumption_id", ""),
                    "passed_guardrails": ex.get("passed_guardrails", False),
                    "audit_faithful": ex.get("audit_faithful"),
                    "audit_reason": ex.get("audit_reason", ""),
                    "witness": ex.get("witness", ""),
                    "code": ex.get("code", ""),
                    "stdout": ex.get("stdout", ""),
                    "manual_label": "UNREVIEWED",
                }
                pack_rows.append(item)
                md_lines.extend(
                    [
                        f"## {pid} | {rec['state']} | {rec['domain']} | {arm_label} (#{idx})",
                        f"- **Reference Answer**: `{rec['reference_answer']}` | **Candidate Answer**: `{rec['target_candidate_answer']}`",
                        f"- **Guardrails**: `{ex.get('passed_guardrails')}` | **LLM Faithfulness Audit**: `{ex.get('audit_faithful')}` ({ex.get('audit_reason', '')})",
                        f"- **Witness**: `{ex.get('witness', '')}`",
                        "",
                        "**Problem:**",
                        prob_text,
                        "",
                        "```python",
                        ex.get("code", ""),
                        "```",
                        "",
                        "**Stdout:**",
                        "```text",
                        ex.get("stdout", ""),
                        "```",
                        "",
                        "---",
                        "",
                    ]
                )
    (out_dir / "ms1_audit_pack.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pack_rows) + ("\n" if pack_rows else ""),
        encoding="utf-8",
    )
    (out_dir / "ms1_audit_pack.md").write_text("\n".join(md_lines), encoding="utf-8")
    return {"total_claimed_counterexamples": len(pack_rows)}


def run_ms1(
    client: JiyuanGLMClient,
    frozen_rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    max_workers: int = 4,
) -> list[dict[str, Any]]:
    """Run MS1 across all frozen problems with per-problem checkpointing."""
    out_path = out_dir / "ms1_results.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing[row["problem_id"]] = row

    lock = threading.Lock()
    todo = [r for r in frozen_rows if r["problem_id"] not in existing]
    if todo:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(run_ms1_for_problem, client, r): r for r in todo}
            for fut in as_completed(futs):
                rec = fut.result()
                existing[rec["problem_id"]] = rec
                with lock:
                    with out_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    ordered = [existing[r["problem_id"]] for r in frozen_rows]
    export_ms1_audit_pack({r["problem_id"]: r for r in frozen_rows}, ordered, out_dir)
    return ordered
