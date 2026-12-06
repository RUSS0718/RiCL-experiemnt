"""Direction C (Active Exploration) prompt builders for hypothesis/probe generation and commit."""

from __future__ import annotations

import json
import re
from typing import Any


def build_hypothesis_probe_prompt(
    *,
    public_prompt: str,
    current_solution: str,
    public_check_src: str,
    last_error: str,
) -> list[dict[str, str]]:
    sys_msg = (
        "You are a diagnostic debugging planner. Given a failing Python workspace, propose 2 to 3 "
        "ACTION-DISTINCT root-cause hypotheses (each leading to a DIFFERENT next_action_family) and "
        "2 to 3 READ-ONLY Python diagnostic probes that print `BIN:<outcome_bin>` to distinguish them. "
        "Do NOT modify solution.py inside probe code. Return valid JSON ONLY with schema:\n"
        '{"hypotheses":[{"id":"H1","claim":"...","next_action_family":"...","prior_weight":0.5,"observable_implications":["..."]}],'
        '"probes":[{"probe_id":"P1","description":"...","python_code":"from solution import *\\n...\\nprint(\'BIN:...\')",'
        '"cost_estimate":1.0,"outcome_bins":["a","b","unknown"],"predictions":{"H1":"a","H2":"b"},"relevance_score":0.8}]}'
    )
    user = (
        f"Specification:\n{public_prompt[:1800]}\n\n"
        f"Current solution.py:\n```python\n{current_solution[:1800]}\n```\n\n"
        f"Public check (public_check.py):\n```python\n{public_check_src[:1200]}\n```\n\n"
        f"Observed Failure / Error:\n{last_error[:800]}"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]


def build_commit_decision_prompt(
    *,
    public_prompt: str,
    current_solution: str,
    public_check_src: str,
    last_error: str,
    hypotheses: list[dict[str, Any]],
    probe_report: str | None,
) -> list[dict[str, str]]:
    sys_msg = (
        "Choose which action family to commit to and output the updated complete `solution.py`. "
        "Respond with ONE JSON object ONLY: "
        '{"chosen_action_family": "<family_name>", "rationale": "<brief>", "solution_code": "<complete valid python code>"}.'
    )
    parts = [
        f"Specification:\n{public_prompt[:1800]}",
        f"Current solution.py:\n```python\n{current_solution[:1800]}\n```",
        f"Public check:\n```python\n{public_check_src[:1000]}",
        f"Observed Failure:\n{last_error[:600]}",
        "Candidate Hypotheses & Action Families:\n" + json.dumps(hypotheses, ensure_ascii=False),
    ]
    if probe_report is not None:
        parts.append(f"Diagnostic Probe Section:\n{probe_report}")
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": "\n\n".join(parts)}]


def parse_commit_json(text: str) -> dict[str, str]:
    cleaned = text.strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and obj.get("solution_code"):
                return {
                    "chosen_action_family": str(obj.get("chosen_action_family") or "unknown").strip().lower(),
                    "rationale": str(obj.get("rationale") or "")[:300],
                    "solution_code": str(obj.get("solution_code") or ""),
                }
        except json.JSONDecodeError:
            pass
    cm = re.search(r"```python\s*\n(.*?)```", cleaned, flags=re.S)
    return {
        "chosen_action_family": "fallback",
        "rationale": "extracted code block",
        "solution_code": cm.group(1) if cm else "",
    }
