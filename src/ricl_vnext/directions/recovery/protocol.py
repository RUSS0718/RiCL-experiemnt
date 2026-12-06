"""Direction B (Recovery) ReAct workspace solver, triggers, and prompt builders."""

from __future__ import annotations

import json
import re
from typing import Any

from ricl_vnext.core.ledger import BudgetExceededError, BudgetLedger, LedgerEntry
from ricl_vnext.core.llm_client import BoundedLLMClient
from ricl_vnext.core.runner import Action
from ricl_vnext.envs.pyworkspace_adapter import PyWorkspaceEnv


def parse_agent_action_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and obj.get("action"):
                return obj
        except json.JSONDecodeError:
            pass
    # Fallback: if code block present, treat as write_file solution.py
    cm = re.search(r"```python\s*\n(.*?)```", cleaned, flags=re.S)
    if cm:
        return {
            "thought_summary": "extracted code block fallback",
            "action": "write_file",
            "args": {"path": "solution.py", "content": cm.group(1)},
        }
    return {"thought_summary": "unparsed", "action": "invalid", "args": {}}


def build_workspace_step_messages(
    *,
    public_prompt: str,
    code_prompt: str,
    public_check_src: str,
    history_lines: list[str],
    recovery_instruction: str | None = None,
    injected_assets_text: str | None = None,
    step_idx: int = 0,
    max_steps: int = 5,
) -> list[dict[str, str]]:
    sys_msg = (
        "You are a Python coding agent working in an isolated workspace with files: "
        "`spec.md`, `solution.py`, `public_check.py`. "
        "At each turn respond with ONE JSON object: "
        '{"thought_summary": "<brief 1-2 sentence plan>", '
        '"action": "<read_file|write_file|run_public_check|list_files|submit>", '
        '"args": {...}}. '
        "For write_file use args {\"path\": \"solution.py\", \"content\": \"<full valid python file>\"}. "
        "CRITICAL RULE: After every write_file to solution.py, your VERY NEXT action MUST be run_public_check "
        "to observe real test output. Never call write_file twice in a row without running run_public_check, "
        "and only call submit after run_public_check passes."
    )
    parts = [
        f"Task Specification (spec.md):\n{public_prompt[:2200]}",
        f"Starter Signature (solution.py):\n```python\n{code_prompt[:1500]}\n```",
        f"Public Smoke Check (public_check.py):\n```python\n{public_check_src[:1500]}\n```",
    ]
    if injected_assets_text:
        parts.append(f"Preserved Context Assets:\n{injected_assets_text}")
    if recovery_instruction:
        parts.append(f"Recovery Directive:\n{recovery_instruction}")
    if history_lines:
        parts.append("Recent Workspace Execution Log:\n" + "\n".join(history_lines[-6:]))
    parts.append(f"Step {step_idx + 1} of {max_steps}. Output valid JSON only.")
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": "\n\n".join(parts)}]


def run_react_loop(
    *,
    env: PyWorkspaceEnv,
    client: BoundedLLMClient,
    ledger: BudgetLedger,
    run_id: str,
    study_id: str,
    task_spec: dict[str, Any],
    arm: str,
    repeat: int,
    max_llm_calls: int,
    max_tool_calls: int,
    initial_history: list[dict[str, Any]] | None = None,
    recovery_instruction: str | None = None,
    injected_assets_text: str | None = None,
    stop_on_trigger: bool = False,
    max_tokens: int = 3072,
    seed: int = 42,
) -> dict[str, Any]:
    """Run bounded ReAct loop on PyWorkspaceEnv, optionally stopping at first online trigger."""
    history: list[dict[str, Any]] = list(initial_history or [])
    history_lines: list[str] = [
        f"- [step {h['step']}] {h['action_type']} ok={h['ok']}: {str(h.get('output',''))[:220]}"
        for h in history
    ]
    req_ids: list[str] = []
    tool_events: list[dict[str, Any]] = []
    llm_used = 0
    tool_used = 0
    tok_prompt = 0
    tok_out = 0
    tok_total = 0
    usd_sum = 0.0
    usage_unknown = False

    consec_pub_fails = 0
    consec_tool_errors = 0
    consec_untested_writes = 0
    last_action_sig = ""
    repeat_action_count = 0
    triggered_reason: str | None = None
    submitted = False
    early_ckpt = env.checkpoint() if stop_on_trigger else None
    snapshots: list[tuple[int, Any]] = []
    tested_since_last_write = True

    for step_idx in range(max_llm_calls):
        if tool_used >= max_tool_calls:
            break
        msgs = build_workspace_step_messages(
            public_prompt=str(task_spec["public_prompt"]),
            code_prompt=str(task_spec["code_prompt"]),
            public_check_src=str(task_spec["public_check_src"]),
            history_lines=history_lines,
            recovery_instruction=recovery_instruction,
            injected_assets_text=injected_assets_text,
            step_idx=step_idx,
            max_steps=max_llm_calls,
        )
        try:
            resp = client.chat(
                msgs,
                ledger=ledger,
                run_id=run_id,
                study_id=study_id,
                task_id=env.task_id,
                arm=arm,
                repeat=repeat,
                role="workspace_agent",
                call_prefix=f"{run_id}:{study_id}:{env.task_id}:{arm}:r{repeat}:s{step_idx}",
                max_tokens=max_tokens,
                json_mode=True,
                seed=seed + step_idx,
            )
        except BudgetExceededError:
            return {
                "triggered_reason": triggered_reason,
                "submitted": submitted,
                "termination": "budget_exhausted",
                "history": history,
                "req_ids": req_ids,
                "tool_events": tool_events,
                "llm_used": llm_used,
                "tool_used": tool_used,
                "prompt_tokens": tok_prompt,
                "output_tokens": tok_out,
                "total_tokens": tok_total,
                "usd_cost": round(usd_sum, 6),
                "usage_unknown": usage_unknown,
                "early_ckpt": early_ckpt,
                "snapshots": snapshots,
            }

        llm_used += 1
        req_ids.append(resp.request_id)
        if resp.usage_unknown:
            usage_unknown = True
        else:
            tok_prompt += int(resp.prompt_tokens or 0)
            tok_out += int(resp.output_tokens or 0)
            tok_total += int(resp.total_tokens or 0)
            usd_sum += float(resp.usd_cost or 0.0)

        if not resp.ok:
            return {
                "triggered_reason": triggered_reason,
                "submitted": submitted,
                "termination": "provider_error",
                "history": history,
                "req_ids": req_ids,
                "tool_events": tool_events,
                "llm_used": llm_used,
                "tool_used": tool_used,
                "prompt_tokens": tok_prompt,
                "output_tokens": tok_out,
                "total_tokens": tok_total,
                "usd_cost": round(usd_sum, 6),
                "usage_unknown": usage_unknown,
                "early_ckpt": early_ckpt,
                "snapshots": snapshots,
            }

        act_obj = parse_agent_action_json(resp.content)
        atype = str(act_obj.get("action") or "invalid")
        args = act_obj.get("args") if isinstance(act_obj.get("args"), dict) else {}

        if atype not in {"read_file", "write_file", "run_public_check", "list_files", "submit"}:
            consec_tool_errors += 1
            history_lines.append(f"- [step {step_idx + 1}] invalid_action={atype}")
            if stop_on_trigger and consec_tool_errors >= 2:
                triggered_reason = "consecutive_tool_errors>=2"
                break
            continue

        try:
            ledger.check_can_proceed(kind="tool")
        except BudgetExceededError:
            return {
                "triggered_reason": triggered_reason,
                "submitted": submitted,
                "termination": "budget_exhausted",
                "history": history,
                "req_ids": req_ids,
                "tool_events": tool_events,
                "llm_used": llm_used,
                "tool_used": tool_used,
                "prompt_tokens": tok_prompt,
                "output_tokens": tok_out,
                "total_tokens": tok_total,
                "usd_cost": round(usd_sum, 6),
                "usage_unknown": usage_unknown,
                "early_ckpt": early_ckpt,
                "snapshots": snapshots,
            }

        obs = env.act(Action(atype, args))
        tool_used += 1
        ledger.record(
            LedgerEntry(
                call_id=f"{run_id}:{study_id}:{env.task_id}:{arm}:r{repeat}:tool{step_idx}",
                run_id=run_id,
                study_id=study_id,
                task_id=env.task_id,
                arm=arm,
                repeat=repeat,
                role="workspace_agent",
                kind="tool",
                model="pyworkspace",
                gateway="local",
                request_id="local",
                ok=obs.ok,
                is_retry=False,
                prompt_tokens=0,
                output_tokens=0,
                reasoning_tokens=0,
                total_tokens=0,
                usd_cost=0.0,
                usage_unknown=False,
                latency_s=0.0,
            )
        )
        ev_entry = {
            "step": env.step_count,
            "action_type": atype,
            "action_payload": {k: (v[:120] if isinstance(v, str) else v) for k, v in args.items()},
            "ok": obs.ok,
            "output": obs.output[:600],
            "file_versions": dict(env.file_versions),
        }
        history.append(ev_entry)
        tool_events.append({"step": env.step_count, "action": atype, "ok": obs.ok})
        history_lines.append(f"- [step {env.step_count}] {atype} ok={obs.ok}: {obs.output[:260]}")

        if stop_on_trigger and atype == "write_file" and obs.ok and len(snapshots) == 0:
            early_ckpt = env.checkpoint()
            snapshots.append((env.step_count, early_ckpt))

        # Track online stall/failure trigger signals
        sig = f"{atype}:{args.get('path','')}"
        if sig == last_action_sig and atype != "write_file":
            repeat_action_count += 1
        else:
            repeat_action_count = 0
        last_action_sig = sig

        if not obs.ok and atype != "run_public_check":
            consec_tool_errors += 1
        else:
            consec_tool_errors = 0

        if atype == "write_file":
            consec_untested_writes += 1
            tested_since_last_write = False
        elif atype == "run_public_check":
            consec_untested_writes = 0
            tested_since_last_write = True
            if obs.ok:
                consec_pub_fails = 0
            else:
                consec_pub_fails += 1

        if atype == "submit":
            submitted = True
            # If public check actually failed at submit in prefix mode, trigger!
            if stop_on_trigger and not (obs.metadata or {}).get("public_check_ok", False):
                triggered_reason = "submitted_failing_public_check"
            break

        if stop_on_trigger:
            if consec_pub_fails >= 2:
                triggered_reason = "consecutive_public_check_fails>=2"
                break
            if consec_tool_errors >= 2:
                triggered_reason = "consecutive_tool_errors>=2"
                break
            if repeat_action_count >= 2:
                triggered_reason = "repeated_no_progress>=2"
                break
            if consec_untested_writes >= 2:
                # Auto-run public_check once so checkpoint always records observable test error
                pub_obs = env.act(Action("run_public_check"))
                tool_used += 1
                tested_since_last_write = True
                history.append(
                    {
                        "step": env.step_count,
                        "action_type": "run_public_check",
                        "action_payload": {},
                        "ok": pub_obs.ok,
                        "output": pub_obs.output[:600],
                        "file_versions": dict(env.file_versions),
                    }
                )
                tool_events.append({"step": env.step_count, "action": "run_public_check", "ok": pub_obs.ok})
                if not pub_obs.ok:
                    triggered_reason = "untested_writes_public_fail"
                    break
            if step_idx >= 2 and env.last_public_check is not None and not env.last_public_check.get("ok"):
                triggered_reason = "stalled_after_step3_public_fail"
                break

    # If prefix loop finished without passing public_check, verify once to detect natural failure stall
    if stop_on_trigger and triggered_reason is None and not submitted:
        if not tested_since_last_write or env.last_public_check is None:
            pub_obs = env.act(Action("run_public_check"))
            tool_used += 1
            history.append(
                {
                    "step": env.step_count,
                    "action_type": "run_public_check",
                    "action_payload": {},
                    "ok": pub_obs.ok,
                    "output": pub_obs.output[:600],
                    "file_versions": dict(env.file_versions),
                }
            )
            tool_events.append({"step": env.step_count, "action": "run_public_check", "ok": pub_obs.ok})
        if not (env.last_public_check or {}).get("ok"):
            triggered_reason = "prefix_budget_stalled_public_fail"

    term = "completed" if submitted else ("triggered" if triggered_reason else "max_steps")
    return {
        "triggered_reason": triggered_reason,
        "submitted": submitted,
        "termination": term,
        "history": history,
        "req_ids": req_ids,
        "tool_events": tool_events,
        "llm_used": llm_used,
        "tool_used": tool_used,
        "prompt_tokens": tok_prompt,
        "output_tokens": tok_out,
        "total_tokens": tok_total,
        "usd_cost": round(usd_sum, 6),
        "usage_unknown": usage_unknown,
        "early_ckpt": early_ckpt,
        "snapshots": snapshots,
    }
