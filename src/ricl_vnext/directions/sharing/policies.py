"""Direction A (Sharing) execution engine for MSA1, MSA2, and MSA3."""

from __future__ import annotations

import json
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ricl_vnext.core.evaluation_contract import TerminationReason
from ricl_vnext.core.ledger import BudgetExceededError, BudgetLedger, LedgerEntry
from ricl_vnext.core.llm_client import BoundedLLMClient
from ricl_vnext.core.runner import Action, SafeJsonlWriter, make_trace_base
from ricl_vnext.core.state import EvidenceItem, SharedState, project_view, stable_hash, utc_now_iso
from ricl_vnext.envs.math_adapter import MathPoolEnv
from ricl_vnext.eval_isolated.math_evaluator import (
    EVALUATOR_ID,
    evaluate_math_output,
    vnext_answers_equivalent,
)

from .protocol import (
    PLACEBO_TEMPLATE,
    build_donor_messages,
    build_recipient_messages,
    format_shared_note,
    parse_donor_json,
)


def _extract_python_calc_block(text: str) -> str | None:
    m = re.search(r"```python_calc\s*\n(.*?)```", text, flags=re.S)
    return m.group(1).strip() if m else None


def _majority_vote_answer(
    answers: list[str | None],
    evals: list[int | None],
) -> tuple[int | None, str]:
    """Deterministic plurality/majority aggregation without using Gold."""
    from ricl_experiment.evaluation.answer import normalize_answer

    valid = [(i, a) for i, a in enumerate(answers) if a and normalize_answer(a)]
    if not valid:
        # Fallback if outputs exist but unextractable
        if any(e is not None for e in evals):
            return 0, "no_majority_answer"
        return None, "eval_unknown"

    groups: list[list[int]] = []
    reps: list[str] = []
    for idx, ans in valid:
        matched = False
        for g_idx, rep in enumerate(reps):
            if vnext_answers_equivalent(ans, rep) is True:
                groups[g_idx].append(idx)
                matched = True
                break
        if not matched:
            reps.append(ans)
            groups.append([idx])

    groups.sort(key=len, reverse=True)
    best_idx = groups[0][0]
    return evals[best_idx], f"majority_size={len(groups[0])}"


def _solve_one_recipient(
    *,
    client: BoundedLLMClient,
    ledger: BudgetLedger,
    run_id: str,
    study_id: str,
    task_rec: dict[str, Any],
    arm: str,
    repeat: int,
    agent_idx: int,
    shared_notes: list[str],
    raw_tool_obs: list[str],
    allow_python_tool: bool,
    max_tool_calls: int,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    task_id = str(task_rec["task_id"])
    env = MathPoolEnv(task_rec, allow_python_tool=allow_python_tool)
    env.reset(task_id, seed)
    req_ids: list[str] = []
    tool_events: list[dict[str, Any]] = []
    prompt_tok = 0
    out_tok = 0
    tot_tok = 0
    usd_sum = 0.0
    usage_unknown = False
    final_text = ""
    termination = TerminationReason.OTHER.value

    messages = build_recipient_messages(
        problem=str(task_rec["problem"]),
        shared_notes=shared_notes,
        tool_obs=raw_tool_obs,
        allow_python_tool=allow_python_tool,
    )

    try:
        for turn in range(max_tool_calls + 1 if allow_python_tool else 1):
            resp = client.chat(
                messages,
                ledger=ledger,
                run_id=run_id,
                study_id=study_id,
                task_id=task_id,
                arm=arm,
                repeat=repeat,
                role=f"recipient_{agent_idx}",
                call_prefix=f"{run_id}:{study_id}:{task_id}:{arm}:r{repeat}:a{agent_idx}:t{turn}",
                max_tokens=max_tokens,
                seed=seed + agent_idx + repeat * 10,
            )
            req_ids.append(resp.request_id)
            if resp.usage_unknown:
                usage_unknown = True
            else:
                prompt_tok += int(resp.prompt_tokens or 0)
                out_tok += int(resp.output_tokens or 0)
                tot_tok += int(resp.total_tokens or 0)
                usd_sum += float(resp.usd_cost or 0.0)
            if not resp.ok:
                termination = TerminationReason.PROVIDER_ERROR.value
                break
            final_text = resp.content
            calc_code = _extract_python_calc_block(final_text) if allow_python_tool else None
            if calc_code and turn < max_tool_calls:
                ledger.check_can_proceed(kind="tool")
                obs = env.act(Action("run_python_calc", {"code": calc_code, "actor_id": f"a{agent_idx}"}))
                ledger.record(
                    LedgerEntry(
                        call_id=f"{run_id}:{study_id}:{task_id}:{arm}:r{repeat}:a{agent_idx}:tool{turn}",
                        run_id=run_id,
                        study_id=study_id,
                        task_id=task_id,
                        arm=arm,
                        repeat=repeat,
                        role=f"recipient_{agent_idx}",
                        kind="tool",
                        model="python_calc",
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
                tool_events.append({"step": turn, "ok": obs.ok, "output_preview": obs.output[:300]})
                messages.append({"role": "assistant", "content": final_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Python Tool Output (ok={obs.ok}):\n{obs.output}\n\n"
                            "Now continue and provide your final answer in exactly one \\boxed{...}."
                        ),
                    }
                )
                continue
            termination = "completed"
            break
    except BudgetExceededError:
        termination = TerminationReason.BUDGET_EXHAUSTED.value
    finally:
        env.close()

    return {
        "agent_idx": agent_idx,
        "text": final_text,
        "request_ids": req_ids,
        "tool_events": tool_events,
        "prompt_tokens": prompt_tok,
        "output_tokens": out_tok,
        "total_tokens": tot_tok,
        "usd_cost": round(usd_sum, 6),
        "usage_unknown": usage_unknown,
        "termination": termination,
    }


def _generate_donors_for_task(
    *,
    client: BoundedLLMClient,
    ledger: BudgetLedger,
    run_id: str,
    study_id: str,
    task_rec: dict[str, Any],
    n_donors: int,
    donor_max_tokens: int,
    allow_python_tool: bool,
    seed: int,
    hidden_math_dir: Path,
) -> dict[str, Any]:
    task_id = str(task_rec["task_id"])
    donors: list[dict[str, Any]] = []
    shared_tool_obs: list[str] = []

    # Optional executable tool check for scout 0 in MSA2/MSA3
    if allow_python_tool:
        env = MathPoolEnv(task_rec, allow_python_tool=True)
        env.reset(task_id, seed)
        # Ask scout 0 to write a quick verification script if helpful
        obs_prompt = [
            {
                "role": "system",
                "content": (
                    "Write a short self-contained Python script using sympy/math to check small cases or "
                    "compute numeric evidence for the problem. Output ONLY ```python ... ``` code."
                ),
            },
            {"role": "user", "content": str(task_rec["problem"])},
        ]
        try:
            r_tool = client.chat(
                obs_prompt,
                ledger=ledger,
                run_id=run_id,
                study_id=study_id,
                task_id=task_id,
                arm="DONOR_TOOL",
                repeat=0,
                role="donor_tool",
                call_prefix=f"{run_id}:{study_id}:{task_id}:donor_tool",
                max_tokens=700,
                seed=seed,
            )
            if r_tool.ok:
                m = re.search(r"```(?:python)?\s*\n(.*?)```", r_tool.content, flags=re.S)
                code = m.group(1).strip() if m else ""
                if code:
                    ledger.check_can_proceed(kind="tool")
                    obs = env.act(Action("run_python_calc", {"code": code, "actor_id": "donor_0"}))
                    if obs.ok:
                        shared_tool_obs.append(
                            f"[env_version={env.env_version}, code_sha256={obs.metadata.get('code_sha256','')[:10]}]\n"
                            f"Output: {obs.output[:600]}"
                        )
        except BudgetExceededError:
            pass
        finally:
            env.close()

    for d_idx in range(n_donors):
        resp = client.chat(
            build_donor_messages(
                str(task_rec["problem"]),
                d_idx,
                tool_obs=shared_tool_obs[0] if shared_tool_obs else None,
            ),
            ledger=ledger,
            run_id=run_id,
            study_id=study_id,
            task_id=task_id,
            arm="DONOR_POOL",
            repeat=0,
            role=f"donor_{d_idx}",
            call_prefix=f"{run_id}:{study_id}:{task_id}:donor_{d_idx}",
            max_tokens=donor_max_tokens,
            json_mode=True,
            seed=seed + 100 + d_idx,
        )
        parsed = parse_donor_json(resp.content) if resp.ok else {"facts": "", "hypotheses": "", "proposed_answer": ""}
        # Post-hoc evaluator check on donor proposed_answer (NEVER visible online!)
        prop = (parsed.get("proposed_answer") or "").strip()
        if prop:
            ev_donor = evaluate_math_output(
                task_id=task_id,
                arm=f"DONOR_{d_idx}",
                repeat=0,
                output_text=f"\\boxed{{{prop}}}",
                answer_key_dir=hidden_math_dir,
            )
            donor_y_posthoc = ev_donor.y_true
        else:
            donor_y_posthoc = None
        donors.append(
            {
                "donor_idx": d_idx,
                "donor_id": f"{task_id}:donor_{d_idx}",
                "facts": parsed["facts"],
                "hypotheses": parsed["hypotheses"],
                "note_text": format_shared_note(parsed),
                "proposed_answer_posthoc": prop,
                "donor_y_true_posthoc": donor_y_posthoc,
                "request_id": resp.request_id,
                "tokens": resp.total_tokens,
                "usd": resp.usd_cost,
                "ok": resp.ok,
            }
        )

    return {
        "task_id": task_id,
        "donors": donors,
        "raw_tool_observations": shared_tool_obs,
        "donor_pool_hash": stable_hash(
            [{"id": d["donor_id"], "note": d["note_text"]} for d in donors]
        ),
    }


def run_sharing_study(
    *,
    study_id: str,  # "MSA1" | "MSA2" | "MSA3"
    run_id: str,
    run_dir: Path,
    tasks: list[dict[str, Any]],
    client: BoundedLLMClient,
    ledger: BudgetLedger,
    hidden_math_dir: Path,
    cfg: dict[str, Any],
    seed: int = 42,
    max_workers: int = 5,
    split_name: str = "pilot_dev",
) -> None:
    """Execute MSA1, MSA2, or MSA3 with frozen donor pool and strict trace/eval separation."""
    donor_cache_path = run_dir / "donors_pool.jsonl"
    donor_writer = SafeJsonlWriter(donor_cache_path, key_fields=("task_id",))
    donor_by_task: dict[str, dict[str, Any]] = {}
    if donor_cache_path.exists():
        for line in donor_cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                donor_by_task[obj["task_id"]] = obj

    study_cfg = cfg.get(study_id.lower(), {})
    k_agents = int(cfg.get("msa1", {}).get("k_recipients", 3))
    n_donors = int(cfg.get("msa1", {}).get("n_donors", 3))
    donor_max_tokens = int(cfg.get("msa1", {}).get("donor_max_tokens", 900))
    rec_max_tokens = int(study_cfg.get("recipient_max_tokens", cfg.get("max_tokens", 4096)))
    allow_tool = bool(study_cfg.get("allow_python_tool", False))
    max_tool_calls = int(study_cfg.get("max_tool_calls_per_agent", 2))
    n_repeats_core = int(study_cfg.get("n_repeats_core", 8)) if study_id == "MSA1" else 0

    # Step 1: Generate & freeze donor pools (offline-resumable)
    missing_tasks = [t for t in tasks if t["task_id"] not in donor_by_task]
    if missing_tasks:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(
                    _generate_donors_for_task,
                    client=client,
                    ledger=ledger,
                    run_id=run_id,
                    study_id=study_id,
                    task_rec=t,
                    n_donors=n_donors,
                    donor_max_tokens=donor_max_tokens,
                    allow_python_tool=allow_tool,
                    seed=seed,
                    hidden_math_dir=hidden_math_dir,
                ): t["task_id"]
                for t in missing_tasks
            }
            for fut in as_completed(futs):
                res = fut.result()
                donor_by_task[res["task_id"]] = res
                donor_writer.write(res)

    if study_id == "MSA1":
        arms = ["A1-I", "A1-P", "A1-C", "A1-D"]
    elif study_id == "MSA2":
        arms = ["A2-I", "A2-F", "A2-E", "A2-R", "A2-S"]
    else:  # MSA3
        arms = ["A3-NoExtra", "A3-ContinueShared", "A3-RandomFresh", "A3-SourceIsolation"]

    trace_writer = SafeJsonlWriter(run_dir / "traces.jsonl", key_fields=("task_id", "arm", "repeat"))
    eval_writer = SafeJsonlWriter(run_dir / "eval_results.jsonl", key_fields=("task_id", "arm", "repeat"))

    # Build interleaved work items
    jobs: list[tuple[int, dict[str, Any], str, int]] = []
    for idx, t in enumerate(tasks):
        reps = 2 if idx < n_repeats_core else 1
        for rep in range(reps):
            arm_order = list(arms)
            random.Random(f"{seed}-{t['task_id']}-{rep}").shuffle(arm_order)
            for arm in arm_order:
                if not trace_writer.has_key({"task_id": t["task_id"], "arm": arm, "repeat": rep}):
                    jobs.append((idx, t, arm, rep))

    def _run_job(task_idx: int, t: dict[str, Any], arm: str, rep: int) -> tuple[dict[str, Any], dict[str, Any]]:
        tid = str(t["task_id"])
        pool_entry = donor_by_task[tid]
        donors = pool_entry["donors"]
        raw_obs = list(pool_entry.get("raw_tool_observations") or [])
        rng = random.Random(f"{seed}:{tid}:{rep}:{arm}")
        chosen_common_idx = random.Random(f"{seed}:{tid}").randrange(len(donors))

        # Construct SharedState & enforce project_view
        state = SharedState(
            task_id=tid,
            episode_id=f"{run_id}:{tid}:{arm}:{rep}",
            state_version=1,
            public_task={"task_id": tid, "problem": t["problem"]},
        )
        for o_idx, o_txt in enumerate(raw_obs):
            state.evidence[f"raw_{o_idx}"] = EvidenceItem(
                id=f"raw_{o_idx}",
                kind="raw_observation",
                payload=o_txt,
                source_actor="donor_0",
                source_action="run_python_calc",
                parents=[],
                env_version=1,
                visibility="shared",
                evidence_grade="executable_verified",
            )

        per_agent_notes: list[list[str]] = [[] for _ in range(k_agents)]
        per_agent_tools: list[list[str]] = [[] for _ in range(k_agents)]
        vis_policy = "independent"
        action_or_share_id = "none"

        if arm in ("A1-I", "A2-I"):
            vis_policy = "independent"
            for a_i in range(k_agents):
                pv = project_view(state, "independent", f"agent_{a_i}")
                assert pv["evidence"] == []
        elif arm == "A1-P":
            vis_policy = "placebo"
            action_or_share_id = "placebo_template"
            for a_i in range(k_agents):
                per_agent_notes[a_i] = [PLACEBO_TEMPLATE]
        elif arm in ("A1-C", "A2-F"):
            vis_policy = "full_shared"
            common_donor = donors[chosen_common_idx]
            action_or_share_id = f"common_donor:{common_donor['donor_id']}"
            for a_i in range(k_agents):
                per_agent_notes[a_i] = [common_donor["note_text"]]
                per_agent_tools[a_i] = raw_obs
        elif arm == "A1-D":
            vis_policy = "multi_source"
            action_or_share_id = "distinct_donors_0_1_2"
            for a_i in range(k_agents):
                d = donors[a_i % len(donors)]
                per_agent_notes[a_i] = [d["note_text"]]
        elif arm == "A2-E":
            vis_policy = "raw_only"
            action_or_share_id = f"raw_obs_only:{len(raw_obs)}"
            for a_i in range(k_agents):
                pv = project_view(state, "raw_only", f"agent_{a_i}")
                per_agent_tools[a_i] = [str(e["payload"]) for e in pv["evidence"]]
        elif arm == "A2-R":
            vis_policy = "random_filter"
            keep = rng.random() < 0.5
            action_or_share_id = f"random_keep={keep}"
            common_donor = donors[chosen_common_idx]
            for a_i in range(k_agents):
                per_agent_tools[a_i] = raw_obs if keep else []
                per_agent_notes[a_i] = [common_donor["note_text"]] if keep else []
        elif arm == "A2-S":
            vis_policy = "provenance_aware"
            # Release verified raw tool observations; hold single-source hypotheses unless
            # corroborated by two distinct independent donors (using public proposed_answer agreement, never Gold).
            from ricl_experiment.evaluation.answer import answers_equivalent, normalize_answer

            corroborated_notes: list[str] = []
            for i in range(len(donors)):
                for j in range(i + 1, len(donors)):
                    ai = donors[i].get("proposed_answer_posthoc") or ""
                    aj = donors[j].get("proposed_answer_posthoc") or ""
                    if ai and aj and (
                        normalize_answer(ai) == normalize_answer(aj)
                        or answers_equivalent(ai, aj) is True
                    ):
                        # Deduplicate ancestor & release corroborated independent support
                        corroborated_notes = [donors[i]["note_text"], donors[j]["note_text"]]
                        break
                if corroborated_notes:
                    break

            if corroborated_notes:
                action_or_share_id = "provenance_corroborated_2src"
                for a_i in range(k_agents):
                    per_agent_tools[a_i] = raw_obs
                    per_agent_notes[a_i] = corroborated_notes
            else:
                action_or_share_id = "provenance_single_source_held_isolated"
                for a_i in range(k_agents):
                    per_agent_tools[a_i] = raw_obs
                    # Isolate recipient 2 completely from uncorroborated hypotheses; others keep distinct scouts
                    per_agent_notes[a_i] = [] if a_i == k_agents - 1 else [donors[a_i % len(donors)]["note_text"]]
        elif arm.startswith("A3-"):
            vis_policy = "provenance_aware"
            common_donor = donors[chosen_common_idx]
            if arm == "A3-NoExtra":
                action_or_share_id = "no_extra"
                for a_i in range(k_agents):
                    per_agent_tools[a_i] = raw_obs
                    per_agent_notes[a_i] = [common_donor["note_text"]]
            elif arm == "A3-ContinueShared":
                action_or_share_id = "continue_shared_4th"
                for a_i in range(k_agents):
                    per_agent_tools[a_i] = raw_obs
                    per_agent_notes[a_i] = [common_donor["note_text"]]
            elif arm == "A3-RandomFresh":
                action_or_share_id = "random_fresh_4th"
                for a_i in range(k_agents):
                    per_agent_tools[a_i] = raw_obs
                    per_agent_notes[a_i] = [common_donor["note_text"]]
            elif arm == "A3-SourceIsolation":
                action_or_share_id = "source_isolation_replay"
                for a_i in range(k_agents):
                    per_agent_tools[a_i] = raw_obs
                    per_agent_notes[a_i] = [common_donor["note_text"]]

        agent_results: list[dict[str, Any]] = []
        n_solve_agents = 4 if arm in ("A3-ContinueShared", "A3-RandomFresh", "A3-SourceIsolation") else k_agents
        for a_i in range(n_solve_agents):
            if a_i == 3:
                if arm == "A3-ContinueShared":
                    notes_i, tools_i = [donors[chosen_common_idx]["note_text"]], raw_obs
                elif arm == "A3-RandomFresh":
                    notes_i, tools_i = [], []
                else:  # A3-SourceIsolation: keep raw tool obs, strip shared hypothesis completely
                    notes_i, tools_i = [], raw_obs
            else:
                notes_i = per_agent_notes[a_i]
                tools_i = per_agent_tools[a_i]

            res_i = _solve_one_recipient(
                client=client,
                ledger=ledger,
                run_id=run_id,
                study_id=study_id,
                task_rec=t,
                arm=arm,
                repeat=rep,
                agent_idx=a_i,
                shared_notes=notes_i,
                raw_tool_obs=tools_i,
                allow_python_tool=allow_tool,
                max_tool_calls=max_tool_calls,
                max_tokens=rec_max_tokens,
                seed=seed + task_idx * 31,
            )
            agent_results.append(res_i)

        # Isolated evaluation for each recipient + aggregated majority
        per_agent_eval: list[dict[str, Any]] = []
        extracted_list: list[str | None] = []
        y_list: list[int | None] = []
        for r_i in agent_results:
            ev = evaluate_math_output(
                task_id=tid,
                arm=f"{arm}:a{r_i['agent_idx']}",
                repeat=rep,
                output_text=r_i["text"],
                answer_key_dir=hidden_math_dir,
            )
            ext = (ev.details or {}).get("extracted") if ev.details else None
            extracted_list.append(ext)
            y_list.append(ev.y_true)
            per_agent_eval.append(
                {
                    "agent_idx": r_i["agent_idx"],
                    "y_true": ev.y_true,
                    "eval_status": ev.eval_status,
                    "extracted": ext,
                    "reason": ev.reason,
                }
            )

        agg_y, agg_reason = _majority_vote_answer(extracted_list, y_list)
        all_req = [rid for r in agent_results for rid in r["request_ids"]]
        all_tools = [te for r in agent_results for te in r["tool_events"]]
        tot_tok = sum(r["total_tokens"] for r in agent_results)
        tot_usd = round(sum(r["usd_cost"] for r in agent_results), 6)
        any_unk = any(r["usage_unknown"] for r in agent_results)

        trace = make_trace_base(
            run_id=run_id,
            study_id=study_id,
            task_id=tid,
            task_family=str(t.get("task_family", "math")),
            split=split_name,
            arm=arm,
            repeat=rep,
            seed=seed,
            model=client.model,
            gateway=client.host,
            checkpoint_id=f"{tid}:donor_pool",
            parent_env_hash=pool_entry["donor_pool_hash"],
            context_hash=stable_hash(per_agent_notes),
            visibility_policy=vis_policy,
            feedback_regime="EVAL_ONLY",
            evaluator_id=EVALUATOR_ID,
        )
        trace.request_ids = all_req
        trace.tool_events = all_tools
        trace.action_or_share_id = action_or_share_id
        trace.candidate_pool_hash = pool_entry["donor_pool_hash"]
        trace.budget_allocated = {"k_agents": n_solve_agents, "max_tokens": rec_max_tokens}
        trace.usage_actual = {
            "prompt_tokens": sum(r["prompt_tokens"] for r in agent_results),
            "output_tokens": sum(r["output_tokens"] for r in agent_results),
            "total_tokens": tot_tok,
            "usd_cost": tot_usd,
            "tool_calls": len(all_tools),
        }
        trace.usage_unknown = any_unk
        trace.termination = (
            "budget_exhausted"
            if any(r["termination"] == "budget_exhausted" for r in agent_results)
            else ("provider_error" if all(r["termination"] == "provider_error" for r in agent_results) else "completed")
        )
        trace.extra = {
            "chosen_common_donor_idx": chosen_common_idx,
            "donor_y_true_posthoc": donors[chosen_common_idx]["donor_y_true_posthoc"],
            "donor_proposed_posthoc": donors[chosen_common_idx]["proposed_answer_posthoc"],
        }

        eval_rec = {
            "task_id": tid,
            "arm": arm,
            "repeat": rep,
            "eval_status": "evaluated" if agg_y is not None else "eval_unknown",
            "Y_true": agg_y,
            "evaluator_version": EVALUATOR_ID,
            "reason": agg_reason,
            "per_agent": per_agent_eval,
            "timestamp": utc_now_iso(),
        }
        return trace.to_dict(), eval_rec

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_job, idx, t, arm, rep) for idx, t, arm, rep in jobs]
        for fut in as_completed(futs):
            tr_dict, ev_dict = fut.result()
            trace_writer.write(tr_dict)
            eval_writer.write(ev_dict)
