"""Direction B (Recovery) execution engine for MSB1, MSB2, and MSB3."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ricl_vnext.core.checkpoint import CheckpointStore
from ricl_vnext.core.ledger import BudgetLedger
from ricl_vnext.core.llm_client import BoundedLLMClient
from ricl_vnext.core.runner import SafeJsonlWriter, make_trace_base
from ricl_vnext.core.state import Checkpoint, stable_hash, utc_now_iso
from ricl_vnext.envs.pyworkspace_adapter import PyWorkspaceEnv
from ricl_vnext.eval_isolated.code_evaluator import EVALUATOR_ID, evaluate_code_workspace

from .assets import extract_assets_from_history, select_assets_for_arm
from .protocol import run_react_loop


def _collect_prefix_checkpoint(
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
    hidden_code_dir: Path,
) -> dict[str, Any]:
    env = PyWorkspaceEnv(task_spec)
    try:
        env.reset(task_spec["task_id"], seed)
        init_ckpt = env.checkpoint()
        ckpt_store.save(init_ckpt)

        res = run_react_loop(
            env=env,
            client=client,
            ledger=ledger,
            run_id=run_id,
            study_id=study_id,
            task_spec=task_spec,
            arm="PREFIX_COLLECT",
            repeat=0,
            max_llm_calls=prefix_max_llm,
            max_tool_calls=prefix_max_tool,
            stop_on_trigger=True,
            max_tokens=max_tokens,
            seed=seed,
        )
        trig_ckpt = env.checkpoint()
        ckpt_store.save(trig_ckpt)
        early_ckpt: Checkpoint = res["early_ckpt"] or init_ckpt
        if early_ckpt.checkpoint_id != init_ckpt.checkpoint_id:
            ckpt_store.save(early_ckpt)

        # Evaluate natural prefix terminal state (hidden evaluator, offline only)
        ev_prefix = evaluate_code_workspace(
            task_id=env.task_id,
            arm="PREFIX_COLLECT",
            repeat=0,
            workspace_dir=env.workspace_dir,
            hidden_eval_dir=hidden_code_dir,
        )
        return {
            "task_id": env.task_id,
            "task_family": task_spec.get("task_family", "bcb"),
            "triggered": bool(res["triggered_reason"] is not None),
            "triggered_reason": res["triggered_reason"] or "not_triggered",
            "prefix_y_true": ev_prefix.y_true,
            "prefix_y_env": 1 if (env.last_public_check or {}).get("ok") else 0,
            "init_ckpt_id": init_ckpt.checkpoint_id,
            "early_ckpt_id": early_ckpt.checkpoint_id,
            "trig_ckpt_id": trig_ckpt.checkpoint_id,
            "history": res["history"],
            "prefix_tokens": res["total_tokens"],
            "prefix_usd": res["usd_cost"],
            "prefix_llm_used": res["llm_used"],
            "prefix_tool_used": res["tool_used"],
        }
    finally:
        env.close()


def run_recovery_study(
    *,
    study_id: str,  # "MSB1" | "MSB2" | "MSB3"
    run_id: str,
    run_dir: Path,
    tasks: list[dict[str, Any]],
    client: BoundedLLMClient,
    ledger: BudgetLedger,
    hidden_code_dir: Path,
    cfg: dict[str, Any],
    seed: int = 42,
    max_workers: int = 5,
    split_name: str = "B_pilot_dev",
    pilot_prefix_path: Path | None = None,
    best_fixed_arm: str = "B1-R",
) -> None:
    ckpt_store = CheckpointStore(run_dir / "checkpoints")
    prefix_path = pilot_prefix_path or (run_dir / "prefix_checkpoints.jsonl")
    prefix_writer = SafeJsonlWriter(prefix_path, key_fields=("task_id",))
    prefix_by_task: dict[str, dict[str, Any]] = {}
    if prefix_path.exists():
        for line in prefix_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                prefix_by_task[obj["task_id"]] = obj

    task_map = {t["task_id"]: t for t in tasks}
    b1_cfg = cfg.get("msb1", {})
    b2_cfg = cfg.get("msb2", {})
    max_tokens = int(cfg.get("max_tokens", 3072))

    if study_id in ("MSB1", "MSB2"):
        target_ckpts = int(b1_cfg.get("target_checkpoints", 24))
        missing = [t for t in tasks if t["task_id"] not in prefix_by_task]
        if missing and sum(1 for v in prefix_by_task.values() if v.get("triggered")) < target_ckpts:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [
                    pool.submit(
                        _collect_prefix_checkpoint,
                        task_spec=t,
                        client=client,
                        ledger=ledger,
                        ckpt_store=ckpt_store,
                        run_id=run_id,
                        study_id=study_id,
                        prefix_max_llm=int(b1_cfg.get("prefix_max_llm_calls", 4)),
                        prefix_max_tool=int(b1_cfg.get("prefix_max_tool_calls", 8)),
                        max_tokens=max_tokens,
                        seed=seed,
                        hidden_code_dir=hidden_code_dir,
                    )
                    for t in missing
                ]
                for fut in as_completed(futs):
                    rec = fut.result()
                    prefix_by_task[rec["task_id"]] = rec
                    prefix_writer.write(rec)

        triggered_items = [
            v for v in prefix_by_task.values() if v.get("triggered") and v["task_id"] in task_map
        ][:target_ckpts]
    else:
        triggered_items = []

    trace_writer = SafeJsonlWriter(run_dir / "traces.jsonl", key_fields=("task_id", "arm", "repeat"))
    eval_writer = SafeJsonlWriter(run_dir / "eval_results.jsonl", key_fields=("task_id", "arm", "repeat"))

    if study_id == "MSB1":
        arms = ["B1-C", "B1-R", "B1-E", "B1-F"]
        rec_llm = int(b1_cfg.get("recovery_max_llm_calls", 5))
        rec_tool = int(b1_cfg.get("recovery_max_tool_calls", 10))
        n_rep_core = int(b1_cfg.get("n_repeats_core", 8))
        jobs = []
        for idx, pinfo in enumerate(triggered_items):
            reps = 2 if idx < n_rep_core else 1
            for rep in range(reps):
                order = list(arms)
                random.Random(f"{seed}:{pinfo['task_id']}:{rep}").shuffle(order)
                for arm in order:
                    if not trace_writer.has_key({"task_id": pinfo["task_id"], "arm": arm, "repeat": rep}):
                        jobs.append((pinfo, arm, rep))

        def _run_b1(pinfo: dict[str, Any], arm: str, rep: int) -> tuple[dict[str, Any], dict[str, Any]]:
            tid = pinfo["task_id"]
            tspec = task_map[tid]
            if arm in ("B1-C", "B1-R"):
                ckpt_id = pinfo["trig_ckpt_id"]
            elif arm == "B1-E":
                ckpt_id = pinfo["early_ckpt_id"]
            else:
                ckpt_id = pinfo["init_ckpt_id"]
            ckpt, _ = ckpt_store.load(ckpt_id)

            # Fork clean isolated branch from selected checkpoint
            tmp_parent = PyWorkspaceEnv(tspec)
            branch = tmp_parent.fork(ckpt, f"{tid}_{arm}_{rep}")
            try:
                hist_in = pinfo["history"] if arm == "B1-C" else None
                instr = (
                    "Continue from the current workspace and resolve the remaining issues."
                    if arm == "B1-C"
                    else (
                        "Reset your previous failed plan. Inspect the current workspace state and formulate a fresh repair plan."
                        if arm == "B1-R"
                        else (
                            "Workspace rolled back to an earlier clean intermediate state. Rebuild cleanly and verify."
                            if arm == "B1-E"
                            else "Workspace restarted from scratch. Solve cleanly and verify."
                        )
                    )
                )
                assets_txt = None
                if arm in ("B1-R", "B1-E"):
                    assets = extract_assets_from_history(pinfo["history"])
                    sel, _ = select_assets_for_arm(
                        arm="B2-Sel",
                        assets=assets,
                        target_file_versions=branch.file_versions,
                        seed=seed,
                    )
                    if sel:
                        assets_txt = "\n".join(f"- {a.summary}" for a in sel)

                res = run_react_loop(
                    env=branch,
                    client=client,
                    ledger=ledger,
                    run_id=run_id,
                    study_id=study_id,
                    task_spec=tspec,
                    arm=arm,
                    repeat=rep,
                    max_llm_calls=rec_llm,
                    max_tool_calls=rec_tool,
                    initial_history=hist_in,
                    recovery_instruction=instr,
                    injected_assets_text=assets_txt,
                    stop_on_trigger=False,
                    max_tokens=max_tokens,
                    seed=seed + rep * 17,
                )
                ev = evaluate_code_workspace(
                    task_id=tid,
                    arm=arm,
                    repeat=rep,
                    workspace_dir=branch.workspace_dir,
                    hidden_eval_dir=hidden_code_dir,
                )
                y_env = 1 if (branch.last_public_check or {}).get("ok") else 0
                redundant_reads = sum(
                    1 for te in res["tool_events"] if te.get("action") == "read_file"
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
                    context_hash=stable_hash({"instr": instr, "assets": assets_txt}),
                    visibility_policy=arm,
                    feedback_regime="OBSERVED_ENV_FEEDBACK",
                    evaluator_id=EVALUATOR_ID,
                )
                tr.request_ids = res["req_ids"]
                tr.tool_events = res["tool_events"]
                tr.action_or_share_id = arm
                tr.feedback_observed = True
                tr.budget_allocated = {"max_llm": rec_llm, "max_tool": rec_tool}
                tr.usage_actual = {
                    "prompt_tokens": res["prompt_tokens"],
                    "output_tokens": res["output_tokens"],
                    "total_tokens": res["total_tokens"],
                    "usd_cost": res["usd_cost"],
                    "tool_calls": res["tool_used"],
                    "redundant_reads": redundant_reads,
                }
                tr.usage_unknown = res["usage_unknown"]
                tr.termination = res["termination"]
                tr.extra = {
                    "y_env": y_env,
                    "triggered_reason": pinfo["triggered_reason"],
                    "prefix_tokens": pinfo["prefix_tokens"],
                }
                ev_rec = {
                    "task_id": tid,
                    "arm": arm,
                    "repeat": rep,
                    "eval_status": ev.eval_status,
                    "Y_true": ev.y_true,
                    "Y_env": y_env,
                    "evaluator_version": EVALUATOR_ID,
                    "reason": ev.reason,
                    "timestamp": utc_now_iso(),
                }
                return tr.to_dict(), ev_rec
            finally:
                branch.close()
                tmp_parent.close()

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_b1, p, a, r) for p, a, r in jobs]
            for fut in as_completed(futs):
                tr_d, ev_d = fut.result()
                trace_writer.write(tr_d)
                eval_writer.write(ev_d)

    elif study_id == "MSB2":
        arms = ["B2-0", "B2-All", "B2-Rand", "B2-Recent", "B2-Sel"]
        rec_llm = int(b2_cfg.get("recovery_max_llm_calls", 5))
        rec_tool = int(b2_cfg.get("recovery_max_tool_calls", 10))
        jobs = []
        for pinfo in triggered_items:
            order = list(arms)
            random.Random(f"{seed}:{pinfo['task_id']}").shuffle(order)
            for arm in order:
                if not trace_writer.has_key({"task_id": pinfo["task_id"], "arm": arm, "repeat": 0}):
                    jobs.append((pinfo, arm))

        def _run_b2(pinfo: dict[str, Any], arm: str) -> tuple[dict[str, Any], dict[str, Any]]:
            tid = pinfo["task_id"]
            tspec = task_map[tid]
            # Fix identical recovery point (trig_ckpt) and identical action directive across all 5 arms
            ckpt, _ = ckpt_store.load(pinfo["trig_ckpt_id"])
            tmp_parent = PyWorkspaceEnv(tspec)
            branch = tmp_parent.fork(ckpt, f"{tid}_{arm}")
            try:
                assets = extract_assets_from_history(pinfo["history"])
                sel, audit = select_assets_for_arm(
                    arm=arm,
                    assets=assets,
                    target_file_versions=branch.file_versions,
                    seed=seed,
                )
                assets_txt = "\n".join(f"- {a.summary}" for a in sel) if sel else None
                instr = "Formulate a fresh plan from the current workspace and fix the code to pass all tests."
                res = run_react_loop(
                    env=branch,
                    client=client,
                    ledger=ledger,
                    run_id=run_id,
                    study_id=study_id,
                    task_spec=tspec,
                    arm=arm,
                    repeat=0,
                    max_llm_calls=rec_llm,
                    max_tool_calls=rec_tool,
                    initial_history=None,
                    recovery_instruction=instr,
                    injected_assets_text=assets_txt,
                    stop_on_trigger=False,
                    max_tokens=max_tokens,
                    seed=seed,
                )
                ev = evaluate_code_workspace(
                    task_id=tid,
                    arm=arm,
                    repeat=0,
                    workspace_dir=branch.workspace_dir,
                    hidden_eval_dir=hidden_code_dir,
                )
                y_env = 1 if (branch.last_public_check or {}).get("ok") else 0
                redundant_reads = sum(
                    1 for te in res["tool_events"] if te.get("action") == "read_file"
                )
                audit["redundant_reexecution"] = redundant_reads
                audit["actually_used"] = max(0, len(sel) - redundant_reads) if sel else 0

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
                    context_hash=stable_hash(assets_txt or ""),
                    visibility_policy=arm,
                    feedback_regime="OBSERVED_ENV_FEEDBACK",
                    evaluator_id=EVALUATOR_ID,
                )
                tr.request_ids = res["req_ids"]
                tr.tool_events = res["tool_events"]
                tr.action_or_share_id = arm
                tr.budget_allocated = {"max_llm": rec_llm, "max_tool": rec_tool}
                tr.usage_actual = {
                    "prompt_tokens": res["prompt_tokens"],
                    "output_tokens": res["output_tokens"],
                    "total_tokens": res["total_tokens"],
                    "usd_cost": res["usd_cost"],
                    "tool_calls": res["tool_used"],
                }
                tr.usage_unknown = res["usage_unknown"]
                tr.termination = res["termination"]
                tr.extra = {"asset_audit": audit, "y_env": y_env}
                ev_rec = {
                    "task_id": tid,
                    "arm": arm,
                    "repeat": 0,
                    "eval_status": ev.eval_status,
                    "Y_true": ev.y_true,
                    "Y_env": y_env,
                    "evaluator_version": EVALUATOR_ID,
                    "reason": ev.reason,
                    "timestamp": utc_now_iso(),
                }
                return tr.to_dict(), ev_rec
            finally:
                branch.close()
                tmp_parent.close()

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_b2, p, a) for p, a in jobs]
            for fut in as_completed(futs):
                tr_d, ev_d = fut.result()
                trace_writer.write(tr_d)
                eval_writer.write(ev_d)

    elif study_id == "MSB3":
        # End-to-end validation on fresh B_dev_recheck tasks
        arms = ["B3-ReAct", "B3-BestFixed", "B3-Rule", "B3-Adaptive"]
        prefix_llm = int(b1_cfg.get("prefix_max_llm_calls", 4))
        prefix_tool = int(b1_cfg.get("prefix_max_tool_calls", 8))
        rec_llm = int(b1_cfg.get("recovery_max_llm_calls", 5))
        rec_tool = int(b1_cfg.get("recovery_max_tool_calls", 10))
        jobs = [
            (t, arm)
            for t in tasks
            for arm in arms
            if not trace_writer.has_key({"task_id": t["task_id"], "arm": arm, "repeat": 0})
        ]

        def _run_b3(tspec: dict[str, Any], arm: str) -> tuple[dict[str, Any], dict[str, Any]]:
            tid = tspec["task_id"]
            env = PyWorkspaceEnv(tspec)
            try:
                env.reset(tid, seed)
                init_ckpt = env.checkpoint()
                if arm == "B3-ReAct":
                    res = run_react_loop(
                        env=env,
                        client=client,
                        ledger=ledger,
                        run_id=run_id,
                        study_id=study_id,
                        task_spec=tspec,
                        arm=arm,
                        repeat=0,
                        max_llm_calls=prefix_llm + rec_llm,
                        max_tool_calls=prefix_tool + rec_tool,
                        stop_on_trigger=False,
                        max_tokens=max_tokens,
                        seed=seed,
                    )
                    chosen_action = "none"
                    tot_tok = res["total_tokens"]
                    tot_usd = res["usd_cost"]
                    tot_tools = res["tool_used"]
                    req_ids = res["req_ids"]
                    term = res["termination"]
                    unk = res["usage_unknown"]
                    tool_evs = res["tool_events"]
                    final_env = env
                else:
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
                    if pre["triggered_reason"] is None:
                        chosen_action = "no_trigger"
                        tot_tok = pre["total_tokens"]
                        tot_usd = pre["usd_cost"]
                        tot_tools = pre["tool_used"]
                        req_ids = pre["req_ids"]
                        term = pre["termination"]
                        unk = pre["usage_unknown"]
                        tool_evs = pre["tool_events"]
                        final_env = env
                    else:
                        trig_ckpt = env.checkpoint()
                        early_ckpt = pre["early_ckpt"] or init_ckpt
                        if arm == "B3-BestFixed":
                            chosen_action = best_fixed_arm
                        elif arm == "B3-Rule":
                            chosen_action = "B1-R" if env.last_public_check else "B1-F"
                        else:  # B3-Adaptive (frozen rule using assets & budget & state)
                            assets = extract_assets_from_history(pre["history"])
                            sel, _ = select_assets_for_arm(
                                arm="B2-Sel",
                                assets=assets,
                                target_file_versions=env.file_versions,
                                seed=seed,
                            )
                            if len(sel) >= 2 and "syntax" not in (pre["triggered_reason"] or ""):
                                chosen_action = "B1-R"
                            elif early_ckpt.checkpoint_id != init_ckpt.checkpoint_id:
                                chosen_action = "B1-E"
                            else:
                                chosen_action = "B1-F"

                        use_ckpt = (
                            trig_ckpt
                            if chosen_action in ("B1-C", "B1-R")
                            else (early_ckpt if chosen_action == "B1-E" else init_ckpt)
                        )
                        branch = env.fork(use_ckpt, f"{tid}_{arm}")
                        assets_txt = None
                        if chosen_action in ("B1-R", "B1-E"):
                            assets = extract_assets_from_history(pre["history"])
                            sel, _ = select_assets_for_arm(
                                arm="B2-Sel",
                                assets=assets,
                                target_file_versions=branch.file_versions,
                                seed=seed,
                            )
                            if sel:
                                assets_txt = "\n".join(f"- {a.summary}" for a in sel)
                        rec_res = run_react_loop(
                            env=branch,
                            client=client,
                            ledger=ledger,
                            run_id=run_id,
                            study_id=study_id,
                            task_spec=tspec,
                            arm=arm,
                            repeat=0,
                            max_llm_calls=rec_llm,
                            max_tool_calls=rec_tool,
                            initial_history=pre["history"] if chosen_action == "B1-C" else None,
                            recovery_instruction="Recover cleanly and pass all tests.",
                            injected_assets_text=assets_txt,
                            stop_on_trigger=False,
                            max_tokens=max_tokens,
                            seed=seed + 99,
                        )
                        tot_tok = pre["total_tokens"] + rec_res["total_tokens"]
                        tot_usd = round(pre["usd_cost"] + rec_res["usd_cost"], 6)
                        tot_tools = pre["tool_used"] + rec_res["tool_used"]
                        req_ids = pre["req_ids"] + rec_res["req_ids"]
                        term = rec_res["termination"]
                        unk = pre["usage_unknown"] or rec_res["usage_unknown"]
                        tool_evs = pre["tool_events"] + rec_res["tool_events"]
                        final_env = branch

                ev = evaluate_code_workspace(
                    task_id=tid,
                    arm=arm,
                    repeat=0,
                    workspace_dir=final_env.workspace_dir,
                    hidden_eval_dir=hidden_code_dir,
                )
                if final_env is not env:
                    final_env.close()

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
                tr.tool_events = tool_evs
                tr.action_or_share_id = chosen_action
                tr.usage_actual = {"total_tokens": tot_tok, "usd_cost": tot_usd, "tool_calls": tot_tools}
                tr.usage_unknown = unk
                tr.termination = term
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
            futs = [pool.submit(_run_b3, t, a) for t, a in jobs]
            for fut in as_completed(futs):
                tr_d, ev_d = fut.result()
                trace_writer.write(tr_d)
                eval_writer.write(ev_d)
