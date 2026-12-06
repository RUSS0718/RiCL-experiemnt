"""Direction D (Meta-Control) execution engine for MSD1, MSD2 (offline prequential), and MSD3."""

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
from ricl_vnext.core.state import utc_now_iso
from ricl_vnext.directions.recovery.assets import extract_assets_from_history, select_assets_for_arm
from ricl_vnext.directions.recovery.protocol import run_react_loop
from ricl_vnext.envs.pyworkspace_adapter import PyWorkspaceEnv
from ricl_vnext.eval_isolated.code_evaluator import EVALUATOR_ID, evaluate_code_workspace

from .feedback import ACTIONS_D, FeedbackScheduleQueue, compute_net_utility
from .learner import (
    BucketedThompsonController,
    extract_observable_features,
    make_bucket_key,
    rule_policy,
)


def _collect_d_checkpoint(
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
        init_ckpt = env.checkpoint()
        ckpt_store.save(init_ckpt)
        pre = run_react_loop(
            env=env,
            client=client,
            ledger=ledger,
            run_id=run_id,
            study_id=study_id,
            task_spec=task_spec,
            arm="D_PREFIX",
            repeat=0,
            max_llm_calls=prefix_max_llm,
            max_tool_calls=prefix_max_tool,
            stop_on_trigger=True,
            max_tokens=max_tokens,
            seed=seed,
        )
        trig_ckpt = env.checkpoint()
        ckpt_store.save(trig_ckpt)

        hist = pre["history"]
        assets = extract_assets_from_history(hist)
        sel_assets, _ = select_assets_for_arm(
            arm="B2-Sel",
            assets=assets,
            target_file_versions=env.file_versions,
            seed=seed,
        )
        consec_fail = 0
        for h in reversed(hist):
            if not h.get("ok"):
                consec_fail += 1
            else:
                break
        total_fail = sum(1 for h in hist if not h.get("ok"))
        last_out = str((env.last_public_check or {}).get("output") or "")
        has_syn = any(t in last_out for t in ("SyntaxError", "IndentationError", "NameError", "ImportError", "TypeError"))
        feats = extract_observable_features(
            remaining_budget_ratio=max(0.0, 1.0 - pre["llm_used"] / max(1, prefix_max_llm + 4)),
            consec_failures=consec_fail,
            repeat_action_ratio=0.0 if len(hist) <= 1 else (1.0 - len({h["action_type"] for h in hist}) / len(hist)),
            last_public_check_ok=(env.last_public_check or {}).get("ok"),
            has_syntax_or_runtime_error=has_syn,
            solution_modified=env.file_versions.get("solution.py", 1) > 1,
            valid_assets_count=len(sel_assets),
            task_family=str(task_spec.get("task_family", "bcb")),
            total_failures=total_fail,
            sol_version=int(env.file_versions.get("solution.py", 1)),
        )
        return {
            "task_id": env.task_id,
            "task_family": str(task_spec.get("task_family", "bcb")),
            "triggered": pre["triggered_reason"] is not None,
            "triggered_reason": pre["triggered_reason"] or "not_triggered",
            "init_ckpt_id": init_ckpt.checkpoint_id,
            "trig_ckpt_id": trig_ckpt.checkpoint_id,
            "history": hist,
            "features": feats,
            "bucket_key": make_bucket_key(feats),
            "prefix_tokens": pre["total_tokens"],
            "prefix_usd": pre["usd_cost"],
        }
    finally:
        env.close()


def _execute_d_action(
    *,
    tspec: dict[str, Any],
    action: str,
    ckpt_store: CheckpointStore,
    init_ckpt_id: str,
    trig_ckpt_id: str,
    history: list[dict[str, Any]],
    client: BoundedLLMClient,
    ledger: BudgetLedger,
    run_id: str,
    study_id: str,
    arm: str,
    rep: int,
    rec_llm: int,
    rec_tool: int,
    max_tokens: int,
    seed: int,
    hidden_code_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tid = tspec["task_id"]
    use_ckpt_id = init_ckpt_id if action == "RESTART" else trig_ckpt_id
    ckpt, _ = ckpt_store.load(use_ckpt_id)
    tmp_parent = PyWorkspaceEnv(tspec)
    branch = tmp_parent.fork(ckpt, f"{tid}_{arm}_{action}_{rep}")
    try:
        assets_txt = None
        if action == "REPLAN":
            assets = extract_assets_from_history(history)
            sel, _ = select_assets_for_arm(
                arm="B2-Sel",
                assets=assets,
                target_file_versions=branch.file_versions,
                seed=seed,
            )
            if sel:
                assets_txt = "\n".join(f"- {a.summary}" for a in sel)
        instr = (
            "Continue from the current workspace and resolve the remaining issues."
            if action == "CONTINUE"
            else (
                "Reset the failed plan, inspect the current state, and formulate a fresh repair plan."
                if action == "REPLAN"
                else "Restart from the clean initial workspace and solve cleanly."
            )
        )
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
            initial_history=history if action == "CONTINUE" else None,
            recovery_instruction=instr,
            injected_assets_text=assets_txt,
            stop_on_trigger=False,
            max_tokens=max_tokens,
            seed=seed + rep * 23,
        )
        ev = evaluate_code_workspace(
            task_id=tid,
            arm=arm,
            repeat=rep,
            workspace_dir=branch.workspace_dir,
            hidden_eval_dir=hidden_code_dir,
        )
        y_env = 1 if (branch.last_public_check or {}).get("ok") else 0
        tr = make_trace_base(
            run_id=run_id,
            study_id=study_id,
            task_id=tid,
            task_family=str(tspec.get("task_family", "bcb")),
            split="pilot_dev",
            arm=arm,
            repeat=rep,
            seed=seed,
            model=client.model,
            gateway=client.host,
            checkpoint_id=ckpt.checkpoint_id,
            parent_env_hash=ckpt.env_hash,
            visibility_policy=action,
            feedback_regime="OBSERVED_ENV_FEEDBACK",
            evaluator_id=EVALUATOR_ID,
        )
        tr.request_ids = res["req_ids"]
        tr.tool_events = res["tool_events"]
        tr.action_or_share_id = action
        tr.feedback_observed = True
        tr.feedback_timestamp = utc_now_iso()
        tr.usage_actual = {
            "total_tokens": res["total_tokens"],
            "usd_cost": res["usd_cost"],
            "tool_calls": res["tool_used"],
        }
        tr.usage_unknown = res["usage_unknown"]
        tr.termination = res["termination"]
        tr.extra = {"y_env": y_env}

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


def run_meta_control_study(
    *,
    study_id: str,  # "MSD1" | "MSD2" | "MSD3"
    run_id: str,
    run_dir: Path,
    tasks: list[dict[str, Any]],
    client: BoundedLLMClient,
    ledger: BudgetLedger,
    hidden_code_dir: Path,
    cfg: dict[str, Any],
    seed: int = 42,
    max_workers: int = 5,
    split_name: str = "D_pilot_dev",
    msd1_run_dir: Path | None = None,
) -> None:
    d1_cfg = cfg.get("msd1", {})
    max_tokens = int(cfg.get("max_tokens", 3072))
    lam_tok = float(cfg.get("lambda_tok", 0.15))
    lam_tool = float(cfg.get("lambda_tool", 0.05))

    if study_id == "MSD1":
        ckpt_store = CheckpointStore(run_dir / "checkpoints")
        prefix_path = run_dir / "prefix_checkpoints.jsonl"
        prefix_writer = SafeJsonlWriter(prefix_path, key_fields=("task_id",))
        prefix_by_task: dict[str, dict[str, Any]] = {}
        if prefix_path.exists():
            for line in prefix_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    prefix_by_task[obj["task_id"]] = obj

        target_ckpts = int(d1_cfg.get("target_checkpoints", 26))
        missing = [t for t in tasks if t["task_id"] not in prefix_by_task]
        if missing and sum(1 for v in prefix_by_task.values() if v.get("triggered")) < target_ckpts:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [
                    pool.submit(
                        _collect_d_checkpoint,
                        task_spec=t,
                        client=client,
                        ledger=ledger,
                        ckpt_store=ckpt_store,
                        run_id=run_id,
                        study_id=study_id,
                        prefix_max_llm=int(d1_cfg.get("prefix_max_llm_calls", 4)),
                        prefix_max_tool=int(d1_cfg.get("prefix_max_tool_calls", 8)),
                        max_tokens=max_tokens,
                        seed=seed,
                    )
                    for t in missing
                ]
                for fut in as_completed(futs):
                    rec = fut.result()
                    prefix_by_task[rec["task_id"]] = rec
                    prefix_writer.write(rec)

        task_map = {t["task_id"]: t for t in tasks}
        triggered_items = [
            v for v in prefix_by_task.values() if v.get("triggered") and v["task_id"] in task_map
        ][:target_ckpts]

        trace_writer = SafeJsonlWriter(run_dir / "traces.jsonl", key_fields=("task_id", "arm", "repeat"))
        eval_writer = SafeJsonlWriter(run_dir / "eval_results.jsonl", key_fields=("task_id", "arm", "repeat"))
        n_reps = int(d1_cfg.get("n_repeats_per_action", 2))
        rec_llm = int(d1_cfg.get("recovery_max_llm_calls", 4))
        rec_tool = int(d1_cfg.get("recovery_max_tool_calls", 8))

        jobs = []
        for item in triggered_items:
            for rep in range(n_reps):
                order = list(ACTIONS_D)
                random.Random(f"{seed}:{item['task_id']}:{rep}").shuffle(order)
                for action in order:
                    if not trace_writer.has_key({"task_id": item["task_id"], "arm": action, "repeat": rep}):
                        jobs.append((item, action, rep))

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(
                    _execute_d_action,
                    tspec=task_map[item["task_id"]],
                    action=action,
                    ckpt_store=ckpt_store,
                    init_ckpt_id=item["init_ckpt_id"],
                    trig_ckpt_id=item["trig_ckpt_id"],
                    history=item["history"],
                    client=client,
                    ledger=ledger,
                    run_id=run_id,
                    study_id=study_id,
                    arm=action,
                    rep=rep,
                    rec_llm=rec_llm,
                    rec_tool=rec_tool,
                    max_tokens=max_tokens,
                    seed=seed,
                    hidden_code_dir=hidden_code_dir,
                )
                for item, action, rep in jobs
            ]
            for fut in as_completed(futs):
                tr_d, ev_d = fut.result()
                tr_d["split"] = split_name
                trace_writer.write(tr_d)
                eval_writer.write(ev_d)

    elif study_id == "MSD2":
        # Strictly offline streaming prequential simulation from MSD1 pre-collected action table (0 API!)
        if msd1_run_dir is None or not (msd1_run_dir / "traces.jsonl").exists():
            raise FileNotFoundError("MSD2 requires an existing MSD1 run directory.")
        d1_traces = [json.loads(line) for line in (msd1_run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        d1_evals = [json.loads(line) for line in (msd1_run_dir / "eval_results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        d1_prefixes = {
            obj["task_id"]: obj
            for obj in (json.loads(line) for line in (msd1_run_dir / "prefix_checkpoints.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
        }
        ev_map = {(e["task_id"], e["arm"], int(e["repeat"])): e for e in d1_evals}
        table: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for tr in d1_traces:
            tid, act, rep = tr["task_id"], tr["arm"], int(tr["repeat"])
            ev = ev_map.get((tid, act, rep), {})
            usage = tr.get("usage_actual") or {}
            table.setdefault(tid, {}).setdefault(act, []).append(
                {
                    "y_true": ev.get("Y_true"),
                    "y_env": ev.get("Y_env"),
                    "tokens": float(usage.get("total_tokens") or 0),
                    "tools": float(usage.get("tool_calls") or 0),
                    "util_true": compute_net_utility(ev.get("Y_true"), usage.get("total_tokens") or 0, usage.get("tool_calls") or 0, lambda_tok=lam_tok, lambda_tool=lam_tool),
                    "util_env": compute_net_utility(ev.get("Y_env"), usage.get("total_tokens") or 0, usage.get("tool_calls") or 0, lambda_tok=lam_tok, lambda_tool=lam_tool),
                }
            )
        task_ids = sorted(table.keys())
        # Select best fixed action on first half (or pilot fold)
        action_means = {
            a: sum(r["y_true"] or 0 for tid in task_ids[: max(1, len(task_ids) // 2)] for r in table[tid].get(a, []))
            for a in ACTIONS_D
        }
        best_fixed = max(ACTIONS_D, key=lambda a: action_means[a])

        d2_cfg = cfg.get("msd2", {})
        feedback_rates = list(d2_cfg.get("feedback_rates", [1.0, 0.5, 0.2]))
        delay_steps = int(d2_cfg.get("feedback_delay", 2))
        orders = list(d2_cfg.get("orders", [42, 2026, 777]))

        sim_records: list[dict[str, Any]] = []
        for fb_rate in feedback_rates:
            for ord_seed in orders:
                perm = list(task_ids)
                random.Random(ord_seed).shuffle(perm)
                # Pre-fit Static learner on first 6 tasks only, then freeze
                init_slice = perm[:6]
                stream_slice = perm[6:] if len(perm) > 10 else perm

                # Build policies
                ctrl_static = BucketedThompsonController(lambda_tok=lam_tok, lambda_tool=lam_tool, seed=ord_seed, contextual=True)
                for tid in init_slice:
                    feats = d1_prefixes[tid]["features"]
                    bkey = make_bucket_key(feats)
                    act_0 = rule_policy(feats)
                    row = table[tid][act_0][0]
                    ctrl_static.update(bucket_key=bkey, action=act_0, y_val=row["y_env"], tokens=row["tokens"], tool_calls=row["tools"])
                ctrl_static.frozen = True

                ctrl_naive = BucketedThompsonController(lambda_tok=lam_tok, lambda_tool=lam_tool, seed=ord_seed, contextual=False)
                ctrl_adapt = BucketedThompsonController(lambda_tok=lam_tok, lambda_tool=lam_tool, seed=ord_seed, contextual=True)
                for tid in init_slice:
                    feats = d1_prefixes[tid]["features"]
                    bkey = make_bucket_key(feats)
                    act_0 = rule_policy(feats)
                    row = table[tid][act_0][0]
                    ctrl_naive.update(bucket_key=bkey, action=act_0, y_val=row["y_env"], tokens=row["tokens"], tool_calls=row["tools"])
                    ctrl_adapt.update(bucket_key=bkey, action=act_0, y_val=row["y_env"], tokens=row["tokens"], tool_calls=row["tools"])

                policy_names = ["D2-Fixed", "D2-Rule", "D2-Static", "D2-Naive", "D2-Rand", "D2-Adaptive", "D2-Oracle"]
                queues = {p: FeedbackScheduleQueue(feedback_rate=float(fb_rate), delay_steps=delay_steps, seed=ord_seed + 99) for p in policy_names}
                rng_draw = {p: random.Random(ord_seed + idx * 13) for idx, p in enumerate(policy_names)}

                for step_idx, tid in enumerate(stream_slice):
                    feats = d1_prefixes[tid]["features"]
                    bkey = make_bucket_key(feats)
                    # Oracle picks best action in expectation (EVAL_ONLY upper bound)
                    oracle_act = max(ACTIONS_D, key=lambda a: sum(r["util_true"] or -9 for r in table[tid][a]) / max(1, len(table[tid][a])))
                    choices = {
                        "D2-Fixed": best_fixed,
                        "D2-Rule": rule_policy(feats),
                        "D2-Static": ctrl_static.choose(feats),
                        "D2-Naive": ctrl_naive.choose(feats),
                        "D2-Rand": rng_draw["D2-Rand"].choice(ACTIONS_D),
                        "D2-Adaptive": ctrl_adapt.choose(feats),
                        "D2-Oracle": oracle_act,
                    }
                    for pname, act in choices.items():
                        rows_a = table[tid][act]
                        chosen_row = rows_a[rng_draw[pname].randrange(len(rows_a))]
                        # Only observed env feedback enters online queue
                        queues[pname].enqueue(
                            event_id=f"{ord_seed}:{fb_rate}:{step_idx}:{pname}",
                            bucket_key=bkey,
                            action=act,
                            current_step=step_idx,
                            reward=chosen_row["util_env"],
                            y_val=chosen_row["y_env"],
                            tokens=chosen_row["tokens"],
                            tool_calls=chosen_row["tools"],
                        )
                        for ready in queues[pname].pop_ready(step_idx):
                            if ready.observed:
                                if pname == "D2-Naive":
                                    ctrl_naive.update(bucket_key=ready.bucket_key, action=ready.action, y_val=ready.y_val, tokens=ready.tokens, tool_calls=ready.tool_calls)
                                elif pname == "D2-Adaptive":
                                    ctrl_adapt.update(bucket_key=ready.bucket_key, action=ready.action, y_val=ready.y_val, tokens=ready.tokens, tool_calls=ready.tool_calls)

                        sim_records.append(
                            {
                                "feedback_rate": fb_rate,
                                "order_seed": ord_seed,
                                "step": step_idx,
                                "task_id": tid,
                                "arm": pname,
                                "action": act,
                                "y_true": chosen_row["y_true"],
                                "y_env": chosen_row["y_env"],
                                "util_true": chosen_row["util_true"],
                                "tokens": chosen_row["tokens"],
                            }
                        )

        (run_dir / "msd2_simulation.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in sim_records) + "\n",
            encoding="utf-8",
        )
        # Also write minimal placeholder traces/evals so report renderer works uniformly
        SafeJsonlWriter(run_dir / "traces.jsonl").write(
            {
                "task_id": "MSD2_SIM",
                "arm": "D2-Adaptive",
                "repeat": 0,
                "task_family": "offline_prequential",
                "termination": "completed",
                "request_ids": [],
            }
        )
        SafeJsonlWriter(run_dir / "eval_results.jsonl").write(
            {"task_id": "MSD2_SIM", "arm": "D2-Adaptive", "repeat": 0, "Y_true": 1, "reason": "offline_sim"}
        )

    elif study_id == "MSD3":
        # Online end-to-end prequential validation on fresh D_dev_recheck tasks
        if msd1_run_dir is None or not (msd1_run_dir / "traces.jsonl").exists():
            raise FileNotFoundError("MSD3 requires MSD1 training history to initialize controllers.")
        d1_traces = [json.loads(line) for line in (msd1_run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        d1_evals = [json.loads(line) for line in (msd1_run_dir / "eval_results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        d1_prefixes = {
            obj["task_id"]: obj
            for obj in (json.loads(line) for line in (msd1_run_dir / "prefix_checkpoints.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
        }
        ev_map = {(e["task_id"], e["arm"], int(e["repeat"])): e for e in d1_evals}

        def _make_pretrained_controller(contextual: bool, freeze: bool) -> BucketedThompsonController:
            ctrl = BucketedThompsonController(lambda_tok=lam_tok, lambda_tool=lam_tool, seed=seed, contextual=contextual)
            for tr in d1_traces:
                tid = tr["task_id"]
                if tid not in d1_prefixes:
                    continue
                ev = ev_map.get((tid, tr["arm"], int(tr["repeat"])), {})
                usage = tr.get("usage_actual") or {}
                ctrl.update(
                    bucket_key=d1_prefixes[tid]["bucket_key"],
                    action=tr["arm"],
                    y_val=ev.get("Y_env"),
                    tokens=float(usage.get("total_tokens") or 0),
                    tool_calls=float(usage.get("tool_calls") or 0),
                )
            ctrl.frozen = freeze
            return ctrl

        d3_cfg = cfg.get("msd3", {})
        orders = list(d3_cfg.get("orders", [42, 2026]))
        prefix_llm = int(d1_cfg.get("prefix_max_llm_calls", 4))
        prefix_tool = int(d1_cfg.get("prefix_max_tool_calls", 8))
        rec_llm = int(d1_cfg.get("recovery_max_llm_calls", 4))
        rec_tool = int(d1_cfg.get("recovery_max_tool_calls", 8))

        trace_writer = SafeJsonlWriter(run_dir / "traces.jsonl", key_fields=("task_id", "arm", "repeat"))
        eval_writer = SafeJsonlWriter(run_dir / "eval_results.jsonl", key_fields=("task_id", "arm", "repeat"))
        ckpt_store = CheckpointStore(run_dir / "checkpoints")
        arms = ["D3-Rule", "D3-Static", "D3-Naive", "D3-Adaptive"]

        for rep_idx, ord_seed in enumerate(orders):
            perm = list(tasks)
            random.Random(ord_seed).shuffle(perm)
            ctrls = {
                "D3-Static": _make_pretrained_controller(contextual=True, freeze=True),
                "D3-Naive": _make_pretrained_controller(contextual=False, freeze=False),
                "D3-Adaptive": _make_pretrained_controller(contextual=True, freeze=False),
            }
            for step_idx, tspec in enumerate(perm):
                tid = tspec["task_id"]
                for arm in arms:
                    if trace_writer.has_key({"task_id": tid, "arm": arm, "repeat": rep_idx}):
                        continue
                    env = PyWorkspaceEnv(tspec)
                    try:
                        env.reset(tid, seed + ord_seed)
                        init_ckpt = env.checkpoint()
                        pre = run_react_loop(
                            env=env,
                            client=client,
                            ledger=ledger,
                            run_id=run_id,
                            study_id=study_id,
                            task_spec=tspec,
                            arm=arm,
                            repeat=rep_idx,
                            max_llm_calls=prefix_llm,
                            max_tool_calls=prefix_tool,
                            stop_on_trigger=True,
                            max_tokens=max_tokens,
                            seed=seed + step_idx,
                        )
                        tot_tok = pre["total_tokens"]
                        tot_usd = pre["usd_cost"]
                        tot_tools = pre["tool_used"]
                        req_ids = list(pre["req_ids"])
                        chosen_action = "NO_TRIGGER"
                        final_env = env

                        if pre["triggered_reason"] is not None:
                            trig_ckpt = env.checkpoint()
                            ckpt_store.save(init_ckpt)
                            ckpt_store.save(trig_ckpt)
                            last_out = str((env.last_public_check or {}).get("output") or "")
                            has_syn = any(
                                t in last_out
                                for t in ("SyntaxError", "IndentationError", "NameError", "ImportError", "TypeError")
                            )
                            total_fail = sum(1 for h in pre["history"] if not h.get("ok"))
                            feats = extract_observable_features(
                                remaining_budget_ratio=0.5,
                                consec_failures=1,
                                repeat_action_ratio=0.0,
                                last_public_check_ok=(env.last_public_check or {}).get("ok"),
                                has_syntax_or_runtime_error=has_syn,
                                solution_modified=env.file_versions.get("solution.py", 1) > 1,
                                valid_assets_count=len(extract_assets_from_history(pre["history"])),
                                task_family=str(tspec.get("task_family", "bcb")),
                                total_failures=total_fail,
                                sol_version=int(env.file_versions.get("solution.py", 1)),
                            )
                            bkey = make_bucket_key(feats)
                            if arm == "D3-Rule":
                                chosen_action = rule_policy(feats)
                            else:
                                chosen_action = ctrls[arm].choose(feats)

                            use_ckpt = init_ckpt if chosen_action == "RESTART" else trig_ckpt
                            branch = env.fork(use_ckpt, f"{tid}_{arm}_{rep_idx}")
                            assets_txt = None
                            if chosen_action == "REPLAN":
                                sel, _ = select_assets_for_arm(
                                    arm="B2-Sel",
                                    assets=extract_assets_from_history(pre["history"]),
                                    target_file_versions=branch.file_versions,
                                    seed=seed,
                                )
                                if sel:
                                    assets_txt = "\n".join(f"- {a.summary}" for a in sel)
                            rec = run_react_loop(
                                env=branch,
                                client=client,
                                ledger=ledger,
                                run_id=run_id,
                                study_id=study_id,
                                task_spec=tspec,
                                arm=arm,
                                repeat=rep_idx,
                                max_llm_calls=rec_llm,
                                max_tool_calls=rec_tool,
                                initial_history=pre["history"] if chosen_action == "CONTINUE" else None,
                                recovery_instruction="Recover and pass all tests.",
                                injected_assets_text=assets_txt,
                                stop_on_trigger=False,
                                max_tokens=max_tokens,
                                seed=seed + step_idx + 17,
                            )
                            tot_tok += rec["total_tokens"]
                            tot_usd += rec["usd_cost"]
                            tot_tools += rec["tool_used"]
                            req_ids.extend(rec["req_ids"])
                            final_env = branch

                            y_env = 1 if (branch.last_public_check or {}).get("ok") else 0
                            if arm in ctrls and not ctrls[arm].frozen:
                                ctrls[arm].update(
                                    bucket_key=bkey,
                                    action=chosen_action,
                                    y_val=y_env,
                                    tokens=rec["total_tokens"],
                                    tool_calls=rec["tool_used"],
                                )

                        ev = evaluate_code_workspace(
                            task_id=tid,
                            arm=arm,
                            repeat=rep_idx,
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
                            repeat=rep_idx,
                            seed=ord_seed,
                            model=client.model,
                            gateway=client.host,
                            visibility_policy=arm,
                            feedback_regime="OBSERVED_ENV_FEEDBACK",
                            evaluator_id=EVALUATOR_ID,
                        )
                        tr.request_ids = req_ids
                        tr.action_or_share_id = chosen_action
                        tr.usage_actual = {"total_tokens": tot_tok, "usd_cost": round(tot_usd, 6), "tool_calls": tot_tools}
                        tr.termination = "completed"
                        tr.extra = {"order_step": step_idx, "y_env": 1 if (final_env.last_public_check or {}).get("ok") else 0}
                        trace_writer.write(tr.to_dict())
                        eval_writer.write(
                            {
                                "task_id": tid,
                                "arm": arm,
                                "repeat": rep_idx,
                                "eval_status": ev.eval_status,
                                "Y_true": ev.y_true,
                                "evaluator_version": EVALUATOR_ID,
                                "reason": ev.reason,
                                "timestamp": utc_now_iso(),
                            }
                        )
                    finally:
                        env.close()
