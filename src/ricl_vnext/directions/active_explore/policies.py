"""Direction C (Active Exploration) execution engine for MSC1, MSC2, and MSC3."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ricl_vnext.core.checkpoint import CheckpointStore
from ricl_vnext.core.ledger import BudgetLedger, LedgerEntry
from ricl_vnext.core.llm_client import BoundedLLMClient
from ricl_vnext.core.runner import Action, SafeJsonlWriter, make_trace_base
from ricl_vnext.core.state import stable_hash, utc_now_iso
from ricl_vnext.directions.recovery.protocol import run_react_loop
from ricl_vnext.envs.pyworkspace_adapter import PyWorkspaceEnv
from ricl_vnext.eval_isolated.code_evaluator import EVALUATOR_ID, evaluate_code_workspace

from .probes import compute_ig_decision, map_probe_output_to_bin, parse_hypothesis_probe_pool
from .protocol import build_commit_decision_prompt, build_hypothesis_probe_prompt, parse_commit_json

MASKED_PLACEHOLDER = (
    "[PROBE EXECUTED; OUTPUT MASKED BY CONTROL PROTOCOL — "
    "No diagnostic observation is revealed. Proceed using the candidate hypotheses above.]"
)


def _collect_c_checkpoint_and_pool(
    *,
    task_spec: dict[str, Any],
    client: BoundedLLMClient,
    ledger: BudgetLedger,
    ckpt_store: CheckpointStore,
    run_id: str,
    study_id: str,
    prefix_max_llm: int,
    prefix_max_tool: int,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    env = PyWorkspaceEnv(task_spec)
    try:
        env.reset(task_spec["task_id"], seed)
        pre = run_react_loop(
            env=env,
            client=client,
            ledger=ledger,
            run_id=run_id,
            study_id=study_id,
            task_spec=task_spec,
            arm="C_PREFIX",
            repeat=0,
            max_llm_calls=prefix_max_llm,
            max_tool_calls=prefix_max_tool,
            stop_on_trigger=True,
            max_tokens=max_tokens,
            seed=seed,
        )
        ckpt = env.checkpoint()
        ckpt_store.save(ckpt)
        sol_code = (env.workspace_dir / "solution.py").read_text(encoding="utf-8", errors="replace")
        last_err = (env.last_public_check or {}).get("output") or (
            pre["history"][-1]["output"] if pre["history"] else "No public_check run yet."
        )

        triggered = pre["triggered_reason"] is not None
        pool_obj = {"hypotheses": [], "probes": [], "parse_ok": False}
        pool_tokens = 0
        pool_usd = 0.0
        if triggered:
            msgs = build_hypothesis_probe_prompt(
                public_prompt=str(task_spec["public_prompt"]),
                current_solution=sol_code,
                public_check_src=str(task_spec["public_check_src"]),
                last_error=str(last_err),
            )
            resp = client.chat(
                msgs,
                ledger=ledger,
                run_id=run_id,
                study_id=study_id,
                task_id=env.task_id,
                arm="C_POOL",
                repeat=0,
                role="probe_planner",
                call_prefix=f"{run_id}:{study_id}:{env.task_id}:pool",
                max_tokens=min(2400, max_tokens),
                json_mode=True,
                seed=seed,
            )
            pool_tokens = int(resp.total_tokens or 0)
            pool_usd = float(resp.usd_cost or 0.0)
            if resp.ok:
                pool_obj = parse_hypothesis_probe_pool(resp.content)

        return {
            "task_id": env.task_id,
            "task_family": task_spec.get("task_family", "bcb"),
            "triggered": triggered,
            "triggered_reason": pre["triggered_reason"] or "not_triggered",
            "ckpt_id": ckpt.checkpoint_id,
            "last_error": str(last_err)[:1000],
            "history": pre["history"],
            "pool": pool_obj,
            "pool_valid": bool(pool_obj.get("parse_ok")),
            "candidate_pool_hash": stable_hash(pool_obj),
            "prefix_tokens": pre["total_tokens"] + pool_tokens,
            "prefix_usd": round(pre["usd_cost"] + pool_usd, 6),
        }
    finally:
        env.close()


def run_active_explore_study(
    *,
    study_id: str,  # "MSC1" | "MSC2" | "MSC3"
    run_id: str,
    run_dir: Path,
    tasks: list[dict[str, Any]],
    client: BoundedLLMClient,
    ledger: BudgetLedger,
    hidden_code_dir: Path,
    cfg: dict[str, Any],
    seed: int = 42,
    max_workers: int = 5,
    split_name: str = "C_pilot_dev",
    pilot_pool_path: Path | None = None,
) -> None:
    ckpt_store = CheckpointStore(run_dir / "checkpoints")
    pool_path = pilot_pool_path or (run_dir / "candidate_pools.jsonl")
    pool_writer = SafeJsonlWriter(pool_path, key_fields=("task_id",))
    pools_by_task: dict[str, dict[str, Any]] = {}
    if pool_path.exists():
        for line in pool_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                pools_by_task[obj["task_id"]] = obj

    task_map = {t["task_id"]: t for t in tasks}
    c1_cfg = cfg.get("msc1", {})
    max_tokens = int(cfg.get("max_tokens", 3072))
    target_ckpts = int(c1_cfg.get("target_checkpoints", 24))

    if study_id in ("MSC1", "MSC2"):
        missing = [t for t in tasks if t["task_id"] not in pools_by_task]
        if missing and sum(1 for v in pools_by_task.values() if v.get("pool_valid")) < target_ckpts:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [
                    pool.submit(
                        _collect_c_checkpoint_and_pool,
                        task_spec=t,
                        client=client,
                        ledger=ledger,
                        ckpt_store=ckpt_store,
                        run_id=run_id,
                        study_id=study_id,
                        prefix_max_llm=int(c1_cfg.get("prefix_max_llm_calls", 4)),
                        prefix_max_tool=int(c1_cfg.get("prefix_max_tool_calls", 8)),
                        max_tokens=max_tokens,
                        seed=seed,
                    )
                    for t in missing
                ]
                for fut in as_completed(futs):
                    rec = fut.result()
                    pools_by_task[rec["task_id"]] = rec
                    pool_writer.write(rec)

        valid_items = [
            v for v in pools_by_task.values() if v.get("pool_valid") and v["task_id"] in task_map
        ][:target_ckpts]
    else:
        # MSC3 runs end-to-end on fresh C_dev_recheck tasks
        valid_items = []

    trace_writer = SafeJsonlWriter(run_dir / "traces.jsonl", key_fields=("task_id", "arm", "repeat"))
    eval_writer = SafeJsonlWriter(run_dir / "eval_results.jsonl", key_fields=("task_id", "arm", "repeat"))

    if study_id == "MSC1":
        arms = ["C1-Direct", "C1-Probe", "C1-Masked"]
        n_rep_core = int(c1_cfg.get("n_repeats_core", 8))
        commit_llm = int(c1_cfg.get("commit_max_llm_calls", 4))
        commit_tool = int(c1_cfg.get("commit_max_tool_calls", 6))
        jobs = []
        for idx, item in enumerate(valid_items):
            reps = 2 if idx < n_rep_core else 1
            for rep in range(reps):
                order = list(arms)
                random.Random(f"{seed}:{item['task_id']}:{rep}").shuffle(order)
                for arm in order:
                    if not trace_writer.has_key({"task_id": item["task_id"], "arm": arm, "repeat": rep}):
                        jobs.append((item, arm, rep))

        def _run_c1(item: dict[str, Any], arm: str, rep: int) -> tuple[dict[str, Any], dict[str, Any]]:
            tid = item["task_id"]
            tspec = task_map[tid]
            ckpt, _ = ckpt_store.load(item["ckpt_id"])
            tmp_parent = PyWorkspaceEnv(tspec)
            branch = tmp_parent.fork(ckpt, f"{tid}_{arm}_{rep}")
            try:
                pool_data = item["pool"]
                hyps = pool_data["hypotheses"]
                probes = pool_data["probes"]
                # Select highest IG_decision probe from frozen pool (without running it yet)
                scored = sorted(
                    probes,
                    key=lambda p: compute_ig_decision(hyps, p)["score"],
                    reverse=True,
                )
                chosen_probe = scored[0]
                probe_report: str | None = None
                probe_bin = "none"
                probe_ok = False
                extra_tok = 0
                extra_usd = 0.0
                extra_tools = 0
                req_ids: list[str] = []

                if arm in ("C1-Probe", "C1-Masked"):
                    # Run probe inside an isolated disposable fork so branch workspace stays untouched
                    probe_fork = branch.fork(ckpt, f"{tid}_{arm}_{rep}_probe")
                    try:
                        ledger.check_can_proceed(kind="tool")
                        p_obs = probe_fork.act(
                            Action("run_probe", {"code": chosen_probe["python_code"], "actor_id": "probe"})
                        )
                        extra_tools += 1
                        ledger.record(
                            LedgerEntry(
                                call_id=f"{run_id}:{study_id}:{tid}:{arm}:r{rep}:probe",
                                run_id=run_id,
                                study_id=study_id,
                                task_id=tid,
                                arm=arm,
                                repeat=rep,
                                role="probe_runner",
                                kind="tool",
                                model="pyworkspace",
                                gateway="local",
                                request_id="local",
                                ok=p_obs.ok,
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
                        probe_ok = p_obs.ok
                        probe_bin = map_probe_output_to_bin(chosen_probe, p_obs.output, p_obs.ok)
                        if arm == "C1-Probe":
                            probe_report = (
                                f"Executed probe {chosen_probe['probe_id']} ({chosen_probe['description']}):\n"
                                f"Observed Outcome Bin: {probe_bin}\n"
                                f"Raw Output (ok={p_obs.ok}):\n{p_obs.output[:700]}"
                            )
                        else:
                            probe_report = MASKED_PLACEHOLDER
                    finally:
                        probe_fork.close()

                sol_code = (branch.workspace_dir / "solution.py").read_text(encoding="utf-8", errors="replace")
                commit_msgs = build_commit_decision_prompt(
                    public_prompt=str(tspec["public_prompt"]),
                    current_solution=sol_code,
                    public_check_src=str(tspec["public_check_src"]),
                    last_error=item["last_error"],
                    hypotheses=hyps,
                    probe_report=probe_report,
                )
                c_resp = client.chat(
                    commit_msgs,
                    ledger=ledger,
                    run_id=run_id,
                    study_id=study_id,
                    task_id=tid,
                    arm=arm,
                    repeat=rep,
                    role="commit_decider",
                    call_prefix=f"{run_id}:{study_id}:{tid}:{arm}:r{rep}:commit",
                    max_tokens=max_tokens,
                    json_mode=True,
                    seed=seed + rep * 13,
                )
                req_ids.append(c_resp.request_id)
                extra_tok += int(c_resp.total_tokens or 0)
                extra_usd += float(c_resp.usd_cost or 0.0)
                parsed_c = parse_commit_json(c_resp.content) if c_resp.ok else {"chosen_action_family": "error", "solution_code": ""}
                chosen_fam = parsed_c["chosen_action_family"]
                if parsed_c["solution_code"].strip():
                    branch.act(Action("write_file", {"path": "solution.py", "content": parsed_c["solution_code"]}))
                    extra_tools += 1
                branch.act(Action("run_public_check"))
                extra_tools += 1

                # Allow remaining recovery budget if public_check still fails
                invalid_attempts = 0
                if not (branch.last_public_check or {}).get("ok") and commit_llm > 1:
                    invalid_attempts += 1
                    rem_res = run_react_loop(
                        env=branch,
                        client=client,
                        ledger=ledger,
                        run_id=run_id,
                        study_id=study_id,
                        task_spec=tspec,
                        arm=arm,
                        repeat=rep,
                        max_llm_calls=commit_llm - 1,
                        max_tool_calls=max(1, commit_tool - extra_tools),
                        recovery_instruction=f"Committed action family `{chosen_fam}`. Finish repairing and pass public_check.",
                        stop_on_trigger=False,
                        max_tokens=max_tokens,
                        seed=seed + rep * 29,
                    )
                    req_ids.extend(rem_res["req_ids"])
                    extra_tok += rem_res["total_tokens"]
                    extra_usd += rem_res["usd_cost"]
                    extra_tools += rem_res["tool_used"]
                    invalid_attempts += sum(
                        1 for te in rem_res["tool_events"] if te.get("action") == "run_public_check" and not te.get("ok")
                    )

                ev = evaluate_code_workspace(
                    task_id=tid,
                    arm=arm,
                    repeat=rep,
                    workspace_dir=branch.workspace_dir,
                    hidden_eval_dir=hidden_code_dir,
                )
                tr = make_trace_base(
                    run_id=run_id,
                    study_id=study_id,
                    task_id=tid,
                    task_family=str(tspec.get("task_family", "bcb")),
                    split=split_name,
                    arm=arm,
                    repeat=rep,
                    seed=seed,
                    model=client.model,
                    gateway=client.host,
                    checkpoint_id=ckpt.checkpoint_id,
                    parent_env_hash=ckpt.env_hash,
                    context_hash=stable_hash(probe_report or "direct"),
                    visibility_policy=arm,
                    feedback_regime="OBSERVED_ENV_FEEDBACK",
                    evaluator_id=EVALUATOR_ID,
                )
                tr.request_ids = req_ids
                tr.action_or_share_id = chosen_fam
                tr.candidate_pool_hash = item["candidate_pool_hash"]
                tr.usage_actual = {
                    "total_tokens": extra_tok,
                    "usd_cost": round(extra_usd, 6),
                    "tool_calls": extra_tools,
                    "invalid_attempts": invalid_attempts,
                }
                tr.termination = "completed" if c_resp.ok else "provider_error"
                tr.extra = {
                    "chosen_probe_id": chosen_probe["probe_id"],
                    "probe_bin": probe_bin,
                    "probe_ok": probe_ok,
                    "chosen_action_family": chosen_fam,
                    "ig_decision": compute_ig_decision(hyps, chosen_probe)["ig_decision"],
                }
                ev_rec = {
                    "task_id": tid,
                    "arm": arm,
                    "repeat": rep,
                    "eval_status": ev.eval_status,
                    "Y_true": ev.y_true,
                    "evaluator_version": EVALUATOR_ID,
                    "reason": ev.reason,
                    "timestamp": utc_now_iso(),
                }
                return tr.to_dict(), ev_rec
            finally:
                branch.close()
                tmp_parent.close()

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_c1, item, arm, rep) for item, arm, rep in jobs]
            for fut in as_completed(futs):
                tr_d, ev_d = fut.result()
                trace_writer.write(tr_d)
                eval_writer.write(ev_d)

    elif study_id == "MSC2":
        arms = ["C2-Direct", "C2-ReAct", "C2-Rand", "C2-Greedy", "C2-IG"]
        commit_llm = int(cfg.get("msc2", {}).get("commit_max_llm_calls", 4))
        commit_tool = int(cfg.get("msc2", {}).get("commit_max_tool_calls", 6))
        jobs = [
            (item, arm)
            for item in valid_items
            for arm in arms
            if not trace_writer.has_key({"task_id": item["task_id"], "arm": arm, "repeat": 0})
        ]

        def _run_c2(item: dict[str, Any], arm: str) -> tuple[dict[str, Any], dict[str, Any]]:
            tid = item["task_id"]
            tspec = task_map[tid]
            ckpt, _ = ckpt_store.load(item["ckpt_id"])
            tmp_parent = PyWorkspaceEnv(tspec)
            branch = tmp_parent.fork(ckpt, f"{tid}_{arm}")
            try:
                hyps = item["pool"]["hypotheses"]
                probes = item["pool"]["probes"]
                if arm == "C2-ReAct":
                    res = run_react_loop(
                        env=branch,
                        client=client,
                        ledger=ledger,
                        run_id=run_id,
                        study_id=study_id,
                        task_spec=tspec,
                        arm=arm,
                        repeat=0,
                        max_llm_calls=commit_llm,
                        max_tool_calls=commit_tool,
                        recovery_instruction="Continue diagnosing and fixing freely.",
                        stop_on_trigger=False,
                        max_tokens=max_tokens,
                        seed=seed,
                    )
                    tot_tok, tot_usd, tot_tools, req_ids = res["total_tokens"], res["usd_cost"], res["tool_used"], res["req_ids"]
                    chosen_fam = "react_free"
                    probe_bin = "n/a"
                    ig_val = 0.0
                    inv_att = sum(1 for te in res["tool_events"] if te.get("action") == "run_public_check" and not te.get("ok"))
                else:
                    probe_report = None
                    chosen_probe = None
                    ig_val = 0.0
                    probe_bin = "none"
                    tot_tok, tot_usd, tot_tools = 0, 0.0, 0
                    req_ids = []
                    if arm == "C2-Rand":
                        chosen_probe = random.Random(f"{seed}:{tid}:rand").choice(probes)
                    elif arm == "C2-Greedy":
                        chosen_probe = max(probes, key=lambda p: float(p.get("greedy_relevance") or 0.0))
                    elif arm == "C2-IG":
                        best_p = max(probes, key=lambda p: compute_ig_decision(hyps, p)["score"])
                        ig_info = compute_ig_decision(hyps, best_p)
                        ig_val = ig_info["ig_decision"]
                        if ig_info["score"] > 0.05:
                            chosen_probe = best_p

                    if chosen_probe is not None:
                        pf = branch.fork(ckpt, f"{tid}_{arm}_p")
                        try:
                            p_obs = pf.act(Action("run_probe", {"code": chosen_probe["python_code"]}))
                            tot_tools += 1
                            probe_bin = map_probe_output_to_bin(chosen_probe, p_obs.output, p_obs.ok)
                            probe_report = f"Probe {chosen_probe['probe_id']} bin={probe_bin}:\n{p_obs.output[:700]}"
                        finally:
                            pf.close()

                    sol_code = (branch.workspace_dir / "solution.py").read_text(encoding="utf-8", errors="replace")
                    c_resp = client.chat(
                        build_commit_decision_prompt(
                            public_prompt=str(tspec["public_prompt"]),
                            current_solution=sol_code,
                            public_check_src=str(tspec["public_check_src"]),
                            last_error=item["last_error"],
                            hypotheses=hyps,
                            probe_report=probe_report,
                        ),
                        ledger=ledger,
                        run_id=run_id,
                        study_id=study_id,
                        task_id=tid,
                        arm=arm,
                        repeat=0,
                        role="commit_decider",
                        call_prefix=f"{run_id}:{study_id}:{tid}:{arm}:commit",
                        max_tokens=max_tokens,
                        json_mode=True,
                        seed=seed,
                    )
                    req_ids.append(c_resp.request_id)
                    tot_tok += int(c_resp.total_tokens or 0)
                    tot_usd += float(c_resp.usd_cost or 0.0)
                    pc = parse_commit_json(c_resp.content) if c_resp.ok else {"chosen_action_family": "err", "solution_code": ""}
                    chosen_fam = pc["chosen_action_family"]
                    if pc["solution_code"].strip():
                        branch.act(Action("write_file", {"path": "solution.py", "content": pc["solution_code"]}))
                        tot_tools += 1
                    branch.act(Action("run_public_check"))
                    tot_tools += 1
                    inv_att = 0 if (branch.last_public_check or {}).get("ok") else 1
                    if inv_att and commit_llm > 1:
                        rem_res = run_react_loop(
                            env=branch,
                            client=client,
                            ledger=ledger,
                            run_id=run_id,
                            study_id=study_id,
                            task_spec=tspec,
                            arm=arm,
                            repeat=0,
                            max_llm_calls=commit_llm - 1,
                            max_tool_calls=max(1, commit_tool - tot_tools),
                            stop_on_trigger=False,
                            max_tokens=max_tokens,
                            seed=seed + 31,
                        )
                        req_ids.extend(rem_res["req_ids"])
                        tot_tok += rem_res["total_tokens"]
                        tot_usd += rem_res["usd_cost"]
                        tot_tools += rem_res["tool_used"]
                        inv_att += sum(1 for te in rem_res["tool_events"] if te.get("action") == "run_public_check" and not te.get("ok"))

                ev = evaluate_code_workspace(
                    task_id=tid,
                    arm=arm,
                    repeat=0,
                    workspace_dir=branch.workspace_dir,
                    hidden_eval_dir=hidden_code_dir,
                )
                tr = make_trace_base(
                    run_id=run_id,
                    study_id=study_id,
                    task_id=tid,
                    task_family=str(tspec.get("task_family", "bcb")),
                    split=split_name,
                    arm=arm,
                    repeat=0,
                    seed=seed,
                    model=client.model,
                    gateway=client.host,
                    checkpoint_id=ckpt.checkpoint_id,
                    parent_env_hash=ckpt.env_hash,
                    visibility_policy=arm,
                    feedback_regime="OBSERVED_ENV_FEEDBACK",
                    evaluator_id=EVALUATOR_ID,
                )
                tr.request_ids = req_ids
                tr.action_or_share_id = chosen_fam
                tr.candidate_pool_hash = item["candidate_pool_hash"]
                tr.usage_actual = {
                    "total_tokens": tot_tok,
                    "usd_cost": round(tot_usd, 6),
                    "tool_calls": tot_tools,
                    "invalid_attempts": inv_att,
                }
                tr.termination = "completed"
                tr.extra = {"probe_bin": probe_bin, "ig_decision": ig_val}
                ev_rec = {
                    "task_id": tid,
                    "arm": arm,
                    "repeat": 0,
                    "eval_status": ev.eval_status,
                    "Y_true": ev.y_true,
                    "evaluator_version": EVALUATOR_ID,
                    "reason": ev.reason,
                    "timestamp": utc_now_iso(),
                }
                return tr.to_dict(), ev_rec
            finally:
                branch.close()
                tmp_parent.close()

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_c2, item, arm) for item, arm in jobs]
            for fut in as_completed(futs):
                tr_d, ev_d = fut.result()
                trace_writer.write(tr_d)
                eval_writer.write(ev_d)

    elif study_id == "MSC3":
        # End-to-end validation on fresh C_dev_recheck including Hypothesis-Entropy ablation
        arms = ["C3-StrongBaseline", "C3-Fixed1Probe", "C3-HypEntropy", "C3-IGAdaptive"]
        prefix_llm = int(c1_cfg.get("prefix_max_llm_calls", 4))
        prefix_tool = int(c1_cfg.get("prefix_max_tool_calls", 8))
        commit_llm = int(c1_cfg.get("commit_max_llm_calls", 4))
        commit_tool = int(c1_cfg.get("commit_max_tool_calls", 6))
        jobs = [
            (t, arm)
            for t in tasks
            for arm in arms
            if not trace_writer.has_key({"task_id": t["task_id"], "arm": arm, "repeat": 0})
        ]

        def _run_c3(tspec: dict[str, Any], arm: str) -> tuple[dict[str, Any], dict[str, Any]]:
            tid = tspec["task_id"]
            env = PyWorkspaceEnv(tspec)
            try:
                env.reset(tid, seed)
                pre = run_react_loop(
                    env=env,
                    client=client,
                    ledger=ledger,
                    run_id=run_id,
                    study_id=study_id,
                    task_spec=tspec,
                    arm=arm,
                    repeat=0,
                    max_llm_calls=prefix_llm,
                    max_tool_calls=prefix_tool,
                    stop_on_trigger=True,
                    max_tokens=max_tokens,
                    seed=seed,
                )
                tot_tok = pre["total_tokens"]
                tot_usd = pre["usd_cost"]
                tot_tools = pre["tool_used"]
                req_ids = list(pre["req_ids"])
                inv_att = 0

                if pre["triggered_reason"] is not None:
                    ckpt = env.checkpoint()
                    sol_code = (env.workspace_dir / "solution.py").read_text(encoding="utf-8", errors="replace")
                    last_err = (env.last_public_check or {}).get("output") or "Public check failed"
                    if arm == "C3-StrongBaseline":
                        rem = run_react_loop(
                            env=env,
                            client=client,
                            ledger=ledger,
                            run_id=run_id,
                            study_id=study_id,
                            task_spec=tspec,
                            arm=arm,
                            repeat=0,
                            max_llm_calls=commit_llm,
                            max_tool_calls=commit_tool,
                            stop_on_trigger=False,
                            max_tokens=max_tokens,
                            seed=seed + 7,
                        )
                        tot_tok += rem["total_tokens"]
                        tot_usd += rem["usd_cost"]
                        tot_tools += rem["tool_used"]
                        req_ids.extend(rem["req_ids"])
                        inv_att += sum(1 for te in rem["tool_events"] if te.get("action") == "run_public_check" and not te.get("ok"))
                    else:
                        p_resp = client.chat(
                            build_hypothesis_probe_prompt(
                                public_prompt=str(tspec["public_prompt"]),
                                current_solution=sol_code,
                                public_check_src=str(tspec["public_check_src"]),
                                last_error=str(last_err),
                            ),
                            ledger=ledger,
                            run_id=run_id,
                            study_id=study_id,
                            task_id=tid,
                            arm=arm,
                            repeat=0,
                            role="probe_planner",
                            call_prefix=f"{run_id}:{study_id}:{tid}:{arm}:pool",
                            max_tokens=min(2400, max_tokens),
                            json_mode=True,
                            seed=seed,
                        )
                        tot_tok += int(p_resp.total_tokens or 0)
                        tot_usd += float(p_resp.usd_cost or 0.0)
                        req_ids.append(p_resp.request_id)
                        pool_obj = parse_hypothesis_probe_pool(p_resp.content) if p_resp.ok else {"hypotheses": [], "probes": []}
                        hyps = pool_obj.get("hypotheses") or []
                        probes = pool_obj.get("probes") or []
                        probe_report = None
                        if probes:
                            if arm == "C3-Fixed1Probe":
                                chosen = max(probes, key=lambda p: float(p.get("greedy_relevance") or 0.0))
                            elif arm == "C3-HypEntropy":
                                chosen = max(probes, key=lambda p: compute_ig_decision(hyps, p)["score_hyp_only"])
                            else:
                                best_p = max(probes, key=lambda p: compute_ig_decision(hyps, p)["score"])
                                chosen = best_p if compute_ig_decision(hyps, best_p)["score"] > 0.05 else None
                            if chosen is not None:
                                pf = env.fork(ckpt, f"{tid}_{arm}_p")
                                try:
                                    p_obs = pf.act(Action("run_probe", {"code": chosen["python_code"]}))
                                    tot_tools += 1
                                    pbin = map_probe_output_to_bin(chosen, p_obs.output, p_obs.ok)
                                    probe_report = f"Probe {chosen['probe_id']} bin={pbin}:\n{p_obs.output[:600]}"
                                finally:
                                    pf.close()
                        c_resp = client.chat(
                            build_commit_decision_prompt(
                                public_prompt=str(tspec["public_prompt"]),
                                current_solution=sol_code,
                                public_check_src=str(tspec["public_check_src"]),
                                last_error=str(last_err),
                                hypotheses=hyps,
                                probe_report=probe_report,
                            ),
                            ledger=ledger,
                            run_id=run_id,
                            study_id=study_id,
                            task_id=tid,
                            arm=arm,
                            repeat=0,
                            role="commit_decider",
                            call_prefix=f"{run_id}:{study_id}:{tid}:{arm}:commit",
                            max_tokens=max_tokens,
                            json_mode=True,
                            seed=seed + 19,
                        )
                        tot_tok += int(c_resp.total_tokens or 0)
                        tot_usd += float(c_resp.usd_cost or 0.0)
                        req_ids.append(c_resp.request_id)
                        pc = parse_commit_json(c_resp.content) if c_resp.ok else {"solution_code": ""}
                        if pc["solution_code"].strip():
                            env.act(Action("write_file", {"path": "solution.py", "content": pc["solution_code"]}))
                            tot_tools += 1
                        env.act(Action("run_public_check"))
                        tot_tools += 1
                        if not (env.last_public_check or {}).get("ok"):
                            inv_att += 1
                            rem = run_react_loop(
                                env=env,
                                client=client,
                                ledger=ledger,
                                run_id=run_id,
                                study_id=study_id,
                                task_spec=tspec,
                                arm=arm,
                                repeat=0,
                                max_llm_calls=max(1, commit_llm - 2),
                                max_tool_calls=max(1, commit_tool - 2),
                                stop_on_trigger=False,
                                max_tokens=max_tokens,
                                seed=seed + 37,
                            )
                            tot_tok += rem["total_tokens"]
                            tot_usd += rem["usd_cost"]
                            tot_tools += rem["tool_used"]
                            req_ids.extend(rem["req_ids"])
                            inv_att += sum(1 for te in rem["tool_events"] if te.get("action") == "run_public_check" and not te.get("ok"))

                ev = evaluate_code_workspace(
                    task_id=tid,
                    arm=arm,
                    repeat=0,
                    workspace_dir=env.workspace_dir,
                    hidden_eval_dir=hidden_code_dir,
                )
                tr = make_trace_base(
                    run_id=run_id,
                    study_id=study_id,
                    task_id=tid,
                    task_family=str(tspec.get("task_family", "bcb")),
                    split=split_name,
                    arm=arm,
                    repeat=0,
                    seed=seed,
                    model=client.model,
                    gateway=client.host,
                    visibility_policy=arm,
                    feedback_regime="OBSERVED_ENV_FEEDBACK",
                    evaluator_id=EVALUATOR_ID,
                )
                tr.request_ids = req_ids
                tr.action_or_share_id = arm
                tr.usage_actual = {
                    "total_tokens": tot_tok,
                    "usd_cost": round(tot_usd, 6),
                    "tool_calls": tot_tools,
                    "invalid_attempts": inv_att,
                }
                tr.termination = "completed"
                ev_rec = {
                    "task_id": tid,
                    "arm": arm,
                    "repeat": 0,
                    "eval_status": ev.eval_status,
                    "Y_true": ev.y_true,
                    "evaluator_version": EVALUATOR_ID,
                    "reason": ev.reason,
                    "timestamp": utc_now_iso(),
                }
                return tr.to_dict(), ev_rec
            finally:
                env.close()

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_c3, t, a) for t, a in jobs]
            for fut in as_completed(futs):
                tr_d, ev_d = fut.result()
                trace_writer.write(tr_d)
                eval_writer.write(ev_d)
