"""Role-isolated prompts for BIRD Text-to-SQL solving, Proxy-Judge, skill evolution, and BASM boundaries."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .benchmarks import PublicTask
    from .skill_bank import PlaybookBullet, Skill
    from .sql_sandbox import SqlExecResult


def format_skills_block(skills: list[Skill], *, soft_boundaries: dict[str, str] | None = None) -> str:
    """Format retrieved modular skills for prompt injection."""
    if not skills:
        return ""
    lines = ["### Retrieved Reusable SQL Skills"]
    for idx, sk in enumerate(skills, start=1):
        lines.append(f"{idx}. [{sk.skill_id}] {sk.title} (scope: {sk.domain_scope})")
        lines.append(f"   - Trigger: {sk.trigger_condition}")
        lines.append(f"   - Guidance: {sk.instruction}")
        if sk.anti_pattern:
            lines.append(f"   - Pitfall to avoid: {sk.anti_pattern}")
        if soft_boundaries and sk.skill_id in soft_boundaries:
            lines.append(f"   - APPLICABILITY & EXCLUSION BOUNDARY: {soft_boundaries[sk.skill_id]}")
    return "\n".join(lines)


def format_playbook_block(bullets: list[PlaybookBullet]) -> str:
    """Format curated ACE/DC-style playbook rules for prompt injection."""
    if not bullets:
        return ""
    lines = ["### Curated SQL Playbook Rules"]
    for b in bullets:
        lines.append(f"- [{b.bullet_id} | {b.section} | scope={b.domain_scope}] {b.text}")
    return "\n".join(lines)


def build_solver_prompt(
    task: PublicTask,
    *,
    skills: list[Skill] | None = None,
    playbook_bullets: list[PlaybookBullet] | None = None,
    soft_boundaries: dict[str, str] | None = None,
) -> str:
    """Build SQL generation prompt from public task fields and optional skill memory."""
    sections = [
        "You are an expert SQLite data analyst. Write a single read-only SQLite query that accurately answers the user's question based strictly on the provided schema and evidence.",
        "",
        "### Database Schema",
        task.schema_prompt,
        "",
        "### Question",
        task.question,
    ]
    if task.evidence.strip():
        sections.extend(["", "### Domain Evidence / Formula Hint", task.evidence.strip()])
    if skills:
        sections.extend(["", format_skills_block(skills, soft_boundaries=soft_boundaries)])
    if playbook_bullets:
        sections.extend(["", format_playbook_block(playbook_bullets)])
    sections.extend(
        [
            "",
            "### Output Requirements",
            "- Return ONE valid SQLite SELECT or WITH query wrapped inside ```sql ... ```.",
            "- Pay close attention to join cardinality, DISTINCT vs GROUP BY, NULL handling, and floating-point division (use 1.0 * or CAST AS REAL for ratios/rates/percentages).",
            "- Do not include explanatory prose inside the SQL fence.",
        ]
    )
    return "\n".join(sections)


def _format_exec_preview(exec_res: SqlExecResult) -> str:
    if not exec_res.ok:
        return f"EXECUTION FAILED: {exec_res.error}"
    preview = json.dumps([list(r) for r in exec_res.preview_rows], ensure_ascii=False, default=str)
    return (
        f"EXECUTED OK | row_count={exec_res.row_count} | columns={list(exec_res.columns)} | "
        f"first_5_rows={preview}"
    )


def build_proxy_judge_prompt(
    task: PublicTask,
    *,
    generated_sql: str,
    exec_res: SqlExecResult,
) -> str:
    """Build same-family LLM Proxy-Judge prompt (strictly zero gold SQL access)."""
    return "\n".join(
        [
            "You are an independent SQL semantic reviewer. Without access to any reference answer, judge whether the candidate SQLite query faithfully answers the user's question.",
            "",
            "### Database Schema",
            task.schema_prompt,
            "",
            "### Question",
            task.question,
            f"Evidence: {task.evidence.strip() or 'None'}",
            "",
            "### Candidate SQL",
            f"```sql\n{generated_sql}\n```",
            "",
            "### Observed SQLite Execution Output",
            _format_exec_preview(exec_res),
            "",
            "### Audit Checklist",
            "Check for silent semantic bugs even if the SQL executed: wrong join key or missing DISTINCT/GROUP BY fan-out, unhandled NULLs or COALESCE distorting averages/counts, integer division truncation, wrong filter predicate/date window, wrong aggregation level, or wrong output columns/ordering.",
            "",
            'Output ONLY valid JSON: {"verdict": "correct" | "incorrect", "confidence": <int 1..5>, "reason": "<concise 1-sentence justification>"}',
        ]
    )


def build_skill_reflector_prompt(
    task: PublicTask,
    *,
    attempted_sql: str,
    feedback_summary: str,
    is_failure: bool,
) -> str:
    """Build reflection prompt to distill a reusable SQL skill (no gold leakage unless Oracle arm sets feedback_summary)."""
    mode_desc = (
        "The attempted SQL FAILED verification. Diagnose the root cause from the feedback below, distill ONE generalizable SQL skill to prevent this mistake in future tasks, AND provide a corrected SQL query for this task."
        if is_failure
        else "The attempted SQL SUCCEEDED on a non-trivial query. Distill ONE concise, reusable SQL skill capturing the key reasoning/SQL pattern so future tasks benefit."
    )
    extra_field = (
        ', "repaired_sql": "<complete corrected SQLite query>"'
        if is_failure
        else ""
    )
    return "\n".join(
        [
            mode_desc,
            "",
            "### Database Schema",
            task.schema_prompt,
            "",
            "### Question",
            task.question,
            f"Evidence: {task.evidence.strip() or 'None'}",
            "",
            "### Attempted SQL",
            f"```sql\n{attempted_sql}\n```",
            "",
            "### Verification Feedback",
            feedback_summary,
            "",
            "### Output JSON Schema",
            f'Return ONLY valid JSON: {{"title": "<short 4-8 word skill title>", "domain_scope": "general" or "{task.db_id}", "trigger_condition": "<when to apply this skill>", "instruction": "<concrete 1-3 sentence SQLite rule/pattern>", "anti_pattern": "<what mistake to avoid>", "keywords": ["kw1", "kw2", "kw3", "kw4"]{extra_field}}}',
        ]
    )


def build_playbook_curator_prompt(
    task: PublicTask,
    *,
    current_bullets: list[PlaybookBullet],
    attempted_sql: str,
    feedback_summary: str,
    is_failure: bool,
) -> str:
    """Build ACE/Dynamic-Cheatsheet style incremental delta curator prompt."""
    bullet_lines = [
        f"- {b.bullet_id} [{b.section} | scope={b.domain_scope}]: {b.text}"
        for b in current_bullets
    ]
    playbook_str = "\n".join(bullet_lines) if bullet_lines else "(empty playbook)"
    return "\n".join(
        [
            "You are curating a concise SQLite Playbook (max 24 bullets). Based on the latest task execution feedback, propose 0 to 2 minimal delta edits (ADD, UPDATE, or REMOVE) to improve future performance.",
            "",
            "### Current Playbook",
            playbook_str,
            "",
            "### Latest Task",
            f"DB: {task.db_id} | Question: {task.question}",
            f"Evidence: {task.evidence.strip() or 'None'}",
            f"Outcome: {'FAILED' if is_failure else 'PASSED'}",
            f"SQL:\n```sql\n{attempted_sql}\n```",
            f"Feedback: {feedback_summary}",
            "",
            "### Sections allowed",
            '"Joins & Cardinality", "Nulls & Edge Cases", "Aggregation & Filtering", "SQLite Functions & Types"',
            "",
            "### Output Format",
            'Return ONLY valid JSON: {"edits": [{"op": "ADD" | "UPDATE" | "REMOVE", "bullet_id": "<existing id for UPDATE/REMOVE or empty>", "section": "<one of allowed sections>", "domain_scope": "general" or "'
            + task.db_id
            + '", "text": "<concise actionable rule <= 220 chars>"}]}',
        ]
    )
