"""Direction A (Sharing) prompts, donor schema, and placebo generator."""

from __future__ import annotations

import json
import re

PLACEBO_TEMPLATE = (
    "FACTS:\n"
    "- Read every constraint, domain restriction, and edge case in the problem statement carefully.\n"
    "- Express all intermediate quantities in exact symbolic form before simplifying.\n"
    "- Verify algebraic identities and boundary values on small concrete cases.\n"
    "HYPOTHESES:\n"
    "- Consider decomposing the problem into independent subcases or invariants.\n"
    "- Check whether symmetry, modular arithmetic, or substitution simplifies the target expression.\n"
    "- Confirm units, signs, and solution multiplicity prior to writing the final boxed expression."
)


def parse_donor_json(text: str) -> dict[str, str]:
    """Parse structured donor JSON (facts, hypotheses, optional proposed_answer)."""
    cleaned = text.strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            facts = str(obj.get("facts") or "").strip()
            hyps = str(obj.get("hypotheses") or "").strip()
            prop = str(obj.get("proposed_answer") or "").strip()
            if facts or hyps:
                return {
                    "facts": _strip_boxed(facts)[:700],
                    "hypotheses": _strip_boxed(hyps)[:700],
                    "proposed_answer": prop,
                }
        except json.JSONDecodeError:
            pass
    # Fallback plain-text split
    return {
        "facts": _strip_boxed(cleaned[:500]),
        "hypotheses": _strip_boxed(cleaned[500:1000]),
        "proposed_answer": "",
    }


def _strip_boxed(text: str) -> str:
    text = re.sub(r"\\boxed\s*\{[^{}]*\}", "[WITHHELD]", text)
    text = re.sub(r"(?im)^\s*(?:final\s+answer|answer)\s*:.*$", "[WITHHELD]", text)
    return text.strip()


def format_shared_note(donor: dict[str, str]) -> str:
    """Format donor facts + hypotheses without leaking proposed_answer."""
    return (
        "FACTS:\n"
        f"{donor.get('facts', '').strip()}\n"
        "HYPOTHESES:\n"
        f"{donor.get('hypotheses', '').strip()}"
    )


def build_donor_messages(problem: str, donor_idx: int, *, tool_obs: str | None = None) -> list[dict[str, str]]:
    sys_msg = (
        "You are an independent mathematical scout. Analyze the problem and produce a concise "
        "JSON object with keys: 'facts' (verifiable properties or setup observations from the problem, "
        "max 100 words), 'hypotheses' (candidate solution strategy and intermediate conjecture, max 100 words), "
        "and 'proposed_answer' (a short candidate expression or empty string if unsure). "
        "Do NOT put \\boxed{} inside 'facts' or 'hypotheses'. Return valid JSON only."
    )
    user = f"Problem (Scout #{donor_idx + 1}):\n{problem}"
    if tool_obs:
        user += f"\n\nVerified Python Tool Observation:\n{tool_obs}"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]


def build_recipient_messages(
    *,
    problem: str,
    shared_notes: list[str],
    tool_obs: list[str] | None = None,
    allow_python_tool: bool = False,
) -> list[dict[str, str]]:
    sys_msg = (
        "You are an expert problem solver. Solve the mathematics problem independently and rigorously. "
        "Treat any peer notes as fallible hints unless verified yourself. "
    )
    if allow_python_tool:
        sys_msg += (
            "If you want to run a quick read-only Python calculation first, respond ONLY with "
            "```python_calc\n<python code printing result>\n``` (no final answer yet). "
            "Otherwise, provide your complete derivation and end with exactly one \\boxed{...} final answer."
        )
    else:
        sys_msg += "End with exactly one \\boxed{...} containing only the final answer."

    parts = [f"Problem:\n{problem}"]
    if tool_obs:
        parts.append("Verified Tool Observations (raw_tool_observation):\n" + "\n---\n".join(tool_obs))
    if shared_notes:
        parts.append("Peer Scout Notes:\n" + "\n---\n".join(shared_notes))
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": "\n\n".join(parts)}]
