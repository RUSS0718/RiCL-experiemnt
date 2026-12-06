"""Streaming MS1 evolution runner, MS2 causal mediation runner, and MS3 baseline collector."""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .benchmarks import GoldRecord, PublicTask
from .prompts import (
    build_playbook_curator_prompt,
    build_proxy_judge_prompt,
    build_skill_reflector_prompt,
    build_solver_prompt,
)
from .providers import ChatReply, LLMClient
from .skill_bank import PlaybookBank, Skill, SkillBank
from .sql_sandbox import SqlExecResult, evaluate_execution_match, execute_sql_readonly, extract_sql

_NONTRIVIAL_SQL_RE = re.compile(
    r"\b(?:JOIN|GROUP\s+BY|HAVING|CASE\s+WHEN|NULLIF|COALESCE|EXISTS|WITH|UNION|INTERSECT|EXCEPT)\b",
    re.IGNORECASE,
)


def _parse_json_lenient(text: str) -> dict[str, Any]:
    """Extract first JSON object from model reply cleanly."""
    if not text:
        return {}
    clean = text.strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", clean, re.IGNORECASE | re.DOTALL)
    if fence:
        clean = fence.group(1).strip()
    try:
        val = json.loads(clean)
        return val if isinstance(val, dict) else {}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", clean, re.DOTALL)
        if m:
            try:
                val = json.loads(m.group(0))
                return val if isinstance(val, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


def _run_proxy_judge(
    client: LLMClient,
    task: PublicTask,
    *,
    sql: str,
    exec_res: SqlExecResult,
    stage: str,
    arm: str,
    engine: str,
) -> tuple[int, int, str, ChatReply | None]:
    """Run same-family Proxy-Judge (zero gold access). Rejects failed or 0-row queries."""
    if not exec_res.ok or not exec_res.non_empty:
        return 0, 5, "Execution failed or returned 0 rows (strict proxy rejection)", None
    prompt = build_proxy_judge_prompt(task, generated_sql=sql, exec_res=exec_res)
    reply = client.complete(
        prompt,
        max_tokens=1024,
        temperature=0.0,
        disable_thinking=True,
        json_mode=True,
        stage=stage,
        arm=arm,
        engine=engine,
        task_id=task.task_id,
        role="proxy_judge",
    )
    parsed = _parse_json_lenient(reply.text)
    verdict = str(parsed.get("verdict") or "").strip().lower()
    conf_raw = parsed.get("confidence", 3)
    conf = int(conf_raw) if isinstance(conf_raw, int) and 1 <= conf_raw <= 5 else 3
    reason = str(parsed.get("reason") or reply.text[:180]).strip()
    y_hat = 1 if verdict == "correct" else 0
    return y_hat, conf, reason, reply


def run_ms1_arm(
    *,
    client: LLMClient,
    tasks: list[PublicTask],
    gold_by_id: dict[str, GoldRecord],
    arm: str,  # "zero_shot" | "oracle" | "proxy_exec" | "proxy_judge"
    engine: str,  # "q_utility" | "playbook"
    out_dir: Path,
    resume: bool = True,
    zero_shot_cache: dict[str, dict[str, Any]] | None = None,
    oracle_mode: str = "reference_sql",  # "reference_sql" | "label_only"
) -> dict[str, Any]:
    """Run one controlled arm over Dev-Stream-120 with exact step-level checkpoint resume."""
    if arm not in {"zero_shot", "oracle", "proxy_exec", "proxy_judge"}:
        raise ValueError(f"Unsupported MS1 arm: {arm}")
    if engine not in {"q_utility", "playbook"}:
        raise ValueError(f"Unsupported MS1 engine: {engine}")
    if arm == "oracle" and oracle_mode not in {"reference_sql", "label_only"}:
        raise ValueError(f"Unsupported oracle_mode: {oracle_mode}")

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"{engine}__{arm}__trace.jsonl"
    summary_path = out_dir / f"{engine}__{arm}__summary.json"

    existing: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if resume and trace_path.is_file():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            existing.append(rec)
            done_ids.add(rec["task_id"])

    # Restore bank state from last checkpoint
    q_bank = SkillBank()
    pb_bank = PlaybookBank()
    if existing:
        last_snap = existing[-1].get("bank_snapshot")
        if last_snap:
            if engine == "q_utility":
                q_bank = SkillBank.from_snapshot(last_snap)
            else:
                pb_bank = PlaybookBank.from_snapshot(last_snap)

    gold_exec_cache: dict[str, SqlExecResult] = {}

    def _gold_eval(t: PublicTask, pred_exec: SqlExecResult) -> int:
        if t.task_id not in gold_exec_cache:
            g = gold_by_id[t.task_id]
            gold_exec_cache[t.task_id] = execute_sql_readonly(Path(t.db_path), g.gold_sql)
        return 1 if evaluate_execution_match(pred_exec, gold_exec_cache[t.task_id]) else 0

    for step_idx, task in enumerate(tasks, start=1):
        if task.task_id in done_ids:
            continue

        # 0. Optional shared Zero-Shot reuse across engines for identical (model, task)
        if arm == "zero_shot" and zero_shot_cache and task.task_id in zero_shot_cache:
            cached = dict(zero_shot_cache[task.task_id])
            cached["engine"] = engine
            cached["step"] = step_idx
            with trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(cached, ensure_ascii=False) + "\n")
            existing.append(cached)
            continue

        # 1. Retrieval (Zero-Shot retrieves nothing; strictly zero gold access)
        retrieved_ids: list[str] = []
        retrieved_skills: list[Skill] = []
        pb_bullets = []
        if arm != "zero_shot":
            if engine == "q_utility":
                retrieved_skills = q_bank.retrieve(task, top_k=3)
                retrieved_ids = [s.skill_id for s in retrieved_skills]
            else:
                pb_bullets = pb_bank.active_bullets(task.db_id)[:16]
                retrieved_ids = [b.bullet_id for b in pb_bullets]

        # 2. Primary inference on unseen task t (using L_{t-1})
        solver_prompt = build_solver_prompt(
            task,
            skills=retrieved_skills if engine == "q_utility" else None,
            playbook_bullets=pb_bullets if engine == "playbook" else None,
        )
        reply = client.complete(
            solver_prompt,
            max_tokens=4096,
            temperature=0.0,
            stage="ms1",
            arm=arm,
            engine=engine,
            task_id=task.task_id,
            role="solver",
        )
        pred_sql = extract_sql(reply.text)
        exec_res = execute_sql_readonly(Path(task.db_path), pred_sql)
        v_exec = exec_res.v_exec
        y_true = _gold_eval(task, exec_res)

        # 3. Arm-specific observable feedback signal R_t (strictly zero gold for proxy arms!)
        judge_hat: int | None = None
        judge_conf: int | None = None
        judge_reason = ""
        judge_tokens = 0
        if arm == "zero_shot":
            feedback_signal = 0
        elif arm == "oracle":
            feedback_signal = y_true
        elif arm == "proxy_exec":
            feedback_signal = v_exec
        else:  # proxy_judge
            j_hat, j_conf, j_reason, j_reply = _run_proxy_judge(
                client, task, sql=pred_sql, exec_res=exec_res, stage="ms1", arm=arm, engine=engine
            )
            judge_hat = j_hat
            judge_conf = j_conf
            judge_reason = j_reason
            judge_tokens = j_reply.total_tokens if j_reply else 0
            feedback_signal = j_hat

        # 4. Update memory L_{t-1} -> L_t for future tasks
        admitted_ids: list[str] = []
        pruned_ids: list[str] = []
        reflect_tokens = 0
        verify_tokens = 0

        if arm != "zero_shot":
            if arm == "oracle":
                if y_true == 1:
                    fb_summary = "Verification PASSED (oracle check)."
                elif not exec_res.ok or not exec_res.non_empty:
                    fb_summary = f"Execution FAILED: {exec_res.error}"
                elif oracle_mode == "label_only":
                    fb_summary = (
                        f"Execution succeeded ({exec_res.row_count} rows) but FAILED semantic verification "
                        "against oracle correctness label (label-only feedback; no reference SQL)."
                    )
                else:
                    fb_summary = (
                        f"Execution succeeded ({exec_res.row_count} rows) but FAILED semantic verification against target output; "
                        f"target reference SQL for diagnosis: {gold_by_id[task.task_id].gold_sql}"
                    )
            elif arm == "proxy_exec":
                fb_summary = (
                    f"Execution PASSED ({exec_res.row_count} rows, cols={list(exec_res.columns)})."
                    if v_exec == 1
                    else f"Execution FAILED: {exec_res.error}"
                )
            else:  # proxy_judge
                if v_exec == 0:
                    fb_summary = f"Execution FAILED: {exec_res.error}"
                elif judge_hat == 1:
                    fb_summary = f"Semantic Judge PASSED (conf={judge_conf}): {judge_reason}"
                else:
                    fb_summary = f"Semantic Judge REJECTED (conf={judge_conf}): {judge_reason}"

            if engine == "q_utility":
                # Q-update and pruning
                pruned_ids = q_bank.update_from_outcome(retrieved_ids, feedback_signal, step=step_idx)

                # Skill distillation & admission
                should_reflect_fail = feedback_signal == 0
                should_distill_succ = (
                    feedback_signal == 1
                    and q_bank.max_similarity(task) < 0.50
                    and bool(_NONTRIVIAL_SQL_RE.search(pred_sql))
                )
                if should_reflect_fail or should_distill_succ:
                    ref_prompt = build_skill_reflector_prompt(
                        task,
                        attempted_sql=pred_sql,
                        feedback_summary=fb_summary,
                        is_failure=should_reflect_fail,
                    )
                    ref_reply = client.complete(
                        ref_prompt,
                        max_tokens=1536,
                        temperature=0.0,
                        disable_thinking=True,
                        json_mode=True,
                        stage="ms1",
                        arm=arm,
                        engine=engine,
                        task_id=task.task_id,
                        role="reflector",
                    )
                    reflect_tokens += ref_reply.total_tokens
                    parsed = _parse_json_lenient(ref_reply.text)
                    title = str(parsed.get("title") or "").strip()
                    instr = str(parsed.get("instruction") or "").strip()
                    trig = str(parsed.get("trigger_condition") or "").strip()
                    scope = str(parsed.get("domain_scope") or "general").strip()
                    if scope not in {"general", task.db_id}:
                        scope = "general"
                    anti = str(parsed.get("anti_pattern") or "").strip()
                    kws = [str(k).strip() for k in (parsed.get("keywords") or []) if str(k).strip()][:6]

                    if title and instr:
                        cand_id = q_bank.next_skill_id()
                        cand_skill = Skill(
                            skill_id=cand_id,
                            title=title[:120],
                            domain_scope=scope,
                            trigger_condition=trig[:240] or f"When solving {task.db_id} SQL queries",
                            instruction=instr[:500],
                            anti_pattern=anti[:260],
                            keywords=kws,
                            q_value=0.55 if should_reflect_fail else 0.60,
                            uses=0,
                            status="active",
                            created_at_step=step_idx,
                            source_task_id=task.task_id,
                            source_arm=arm,
                            origin_type="failure_repair" if should_reflect_fail else "success_distill",
                            last_updated_step=step_idx,
                        )
                        admit_ok = False
                        if should_distill_succ:
                            admit_ok = True
                        else:
                            # Pre-commit verification on task t under the arm's verification signal!
                            rep_sql = extract_sql(str(parsed.get("repaired_sql") or ""))
                            if not rep_sql:
                                # Re-run solver with candidate skill attached
                                ver_prompt = build_solver_prompt(task, skills=[cand_skill])
                                ver_reply = client.complete(
                                    ver_prompt,
                                    max_tokens=4096,
                                    temperature=0.0,
                                    stage="ms1",
                                    arm=arm,
                                    engine=engine,
                                    task_id=task.task_id,
                                    role="precommit_verify",
                                )
                                verify_tokens += ver_reply.total_tokens
                                rep_sql = extract_sql(ver_reply.text)
                            rep_exec = execute_sql_readonly(Path(task.db_path), rep_sql)
                            if arm == "oracle":
                                admit_ok = _gold_eval(task, rep_exec) == 1
                            elif arm == "proxy_exec":
                                admit_ok = rep_exec.v_exec == 1
                            else:  # proxy_judge
                                if rep_exec.v_exec == 1:
                                    jv, _, _, jr = _run_proxy_judge(
                                        client,
                                        task,
                                        sql=rep_sql,
                                        exec_res=rep_exec,
                                        stage="ms1",
                                        arm=arm,
                                        engine=engine,
                                    )
                                    verify_tokens += jr.total_tokens if jr else 0
                                    admit_ok = jv == 1
                        if admit_ok:
                            ok, _ = q_bank.admit(cand_skill)
                            if ok:
                                admitted_ids.append(cand_id)
            else:
                # Playbook (ACE/DC) delta update on failures or every 2nd non-trivial success
                should_update_pb = feedback_signal == 0 or (
                    feedback_signal == 1 and step_idx % 2 == 0 and bool(_NONTRIVIAL_SQL_RE.search(pred_sql))
                )
                if should_update_pb:
                    cur_prompt = build_playbook_curator_prompt(
                        task,
                        current_bullets=pb_bank.active_bullets(),
                        attempted_sql=pred_sql,
                        feedback_summary=fb_summary,
                        is_failure=(feedback_signal == 0),
                    )
                    cur_reply = client.complete(
                        cur_prompt,
                        max_tokens=1536,
                        temperature=0.0,
                        disable_thinking=True,
                        json_mode=True,
                        stage="ms1",
                        arm=arm,
                        engine=engine,
                        task_id=task.task_id,
                        role="curator",
                    )
                    reflect_tokens += cur_reply.total_tokens
                    parsed = _parse_json_lenient(cur_reply.text)
                    edits = parsed.get("edits") if isinstance(parsed.get("edits"), list) else []
                    pb_bank.apply_edits(edits, step=step_idx)

        snap = q_bank.snapshot() if engine == "q_utility" else pb_bank.snapshot()
        rec: dict[str, Any] = {
            "step": step_idx,
            "task_id": task.task_id,
            "question_id": task.question_id,
            "db_id": task.db_id,
            "difficulty": task.difficulty,
            "arm": arm,
            "oracle_mode": oracle_mode if arm == "oracle" else None,
            "engine": engine,
            "model": client.model,
            "base_url": getattr(client, "base_url", ""),
            "key_env": reply.key_env,
            "sql": pred_sql,
            "exec_ok": exec_res.ok,
            "non_empty": exec_res.non_empty,
            "v_exec": v_exec,
            "y_true": y_true,
            "row_count": exec_res.row_count,
            "exec_error": exec_res.error,
            "exec_ms": exec_res.elapsed_ms,
            "judge_hat": judge_hat,
            "judge_conf": judge_conf,
            "judge_reason": judge_reason,
            "retrieved_ids": retrieved_ids,
            "admitted_ids": admitted_ids,
            "pruned_ids": pruned_ids,
            "active_memory_size": len(q_bank.active_skills()) if engine == "q_utility" else len(pb_bank.active_bullets()),
            "total_admitted": q_bank.total_admitted if engine == "q_utility" else pb_bank.total_added,
            "total_pruned": q_bank.total_pruned if engine == "q_utility" else pb_bank.total_removed,
            "solver_tokens": reply.total_tokens,
            "solver_input_tokens": reply.input_tokens,
            "solver_output_tokens": reply.output_tokens,
            "solver_reasoning_tokens": reply.reasoning_tokens,
            "judge_tokens": judge_tokens,
            "reflect_tokens": reflect_tokens,
            "verify_tokens": verify_tokens,
            "bank_snapshot": snap,
        }
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        existing.append(rec)

    summary = {
        "arm": arm,
        "oracle_mode": oracle_mode if arm == "oracle" else None,
        "engine": engine,
        "model": client.model,
        "n_tasks": len(existing),
        "exec_ok_rate": round(sum(1 for r in existing if r.get("exec_ok", True)) / max(1, len(existing)), 4),
        "non_empty_rate": round(
            sum(1 for r in existing if r.get("non_empty", r.get("v_exec", 0) == 1)) / max(1, len(existing)), 4
        ),
        "v_exec_rate": round(sum(r["v_exec"] for r in existing) / max(1, len(existing)), 4),
        "y_true_rate": round(sum(r["y_true"] for r in existing) / max(1, len(existing)), 4),
        "total_admitted": existing[-1]["total_admitted"] if existing else 0,
        "total_pruned": existing[-1]["total_pruned"] if existing else 0,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_ms2_interventions(
    *,
    client: LLMClient,
    anchor_tasks: list[PublicTask],
    all_tasks_by_id: dict[str, PublicTask],
    gold_by_id: dict[str, GoldRecord],
    candidate_skills: list[Skill],
    zero_shot_outcomes: dict[str, tuple[int, int]],  # task_id -> (v0, y0)
    out_dir: Path,
    resume: bool = True,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run clean modular paired interventions do(S_k=1) vs do(S_k=0) on anchor set + trigger tasks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"ms2_{client.model.replace('/', '_')}_trace.jsonl"

    done: set[tuple[str, str]] = set()
    records: list[dict[str, Any]] = []
    if resume and trace_path.is_file():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            records.append(rec)
            s_uid = str(rec.get("skill_uid") or f"{rec.get('source_arm', '')}:{rec['skill_id']}")
            done.add((s_uid, rec["task_id"]))
            done.add((str(rec["skill_id"]), rec["task_id"]))

    cache_lock = threading.Lock()
    write_lock = threading.Lock()
    gold_exec_cache: dict[str, SqlExecResult] = {}

    def _gold_res(t: PublicTask) -> SqlExecResult:
        with cache_lock:
            cached = gold_exec_cache.get(t.task_id)
        if cached is None:
            res = execute_sql_readonly(Path(t.db_path), gold_by_id[t.task_id].gold_sql)
            with cache_lock:
                gold_exec_cache[t.task_id] = res
            return res
        return cached

    def _eval_pair(sk: Skill, task: PublicTask, is_anchor: bool) -> dict[str, Any]:
        with cache_lock:
            base_vy = zero_shot_outcomes.get(task.task_id)
        if base_vy is not None:
            v0, y0 = base_vy
        else:
            p0 = build_solver_prompt(task, skills=None)
            r0 = client.complete(
                p0,
                max_tokens=4096,
                temperature=0.0,
                stage="ms2",
                arm="do_s0",
                engine="q_utility",
                task_id=task.task_id,
                role="solver",
            )
            ex0 = execute_sql_readonly(Path(task.db_path), extract_sql(r0.text))
            v0 = ex0.v_exec
            y0 = 1 if evaluate_execution_match(ex0, _gold_res(task)) else 0
            with cache_lock:
                zero_shot_outcomes[task.task_id] = (v0, y0)

        p1 = build_solver_prompt(task, skills=[sk])
        r1 = client.complete(
            p1,
            max_tokens=4096,
            temperature=0.0,
            stage="ms2",
            arm="do_s1",
            engine="q_utility",
            task_id=task.task_id,
            role="solver",
        )
        sql1 = extract_sql(r1.text)
        ex1 = execute_sql_readonly(Path(task.db_path), sql1)
        v1 = ex1.v_exec
        y1 = 1 if evaluate_execution_match(ex1, _gold_res(task)) else 0

        if v0 == 0 and y0 == 0 and v1 == 1 and y1 == 0:
            flip_type = "crash_masking"
        elif v0 == 1 and y0 == 1 and v1 == 1 and y1 == 0:
            flip_type = "silent_corruption"
        elif y0 == 0 and y1 == 1:
            flip_type = "true_rescue"
        elif y0 == 1 and y1 == 0:
            flip_type = "crash_regression"
        else:
            flip_type = "unchanged_y"

        rec = {
            "skill_id": sk.skill_id,
            "skill_uid": f"{sk.source_arm}:{sk.skill_id}",
            "skill_title": sk.title,
            "source_arm": sk.source_arm,
            "domain_scope": sk.domain_scope,
            "task_id": task.task_id,
            "db_id": task.db_id,
            "difficulty": task.difficulty,
            "is_anchor": is_anchor,
            "base_url": getattr(client, "base_url", ""),
            "v0": v0,
            "y0": y0,
            "exec_ok1": int(ex1.ok),
            "non_empty1": int(ex1.non_empty),
            "v1": v1,
            "y1": y1,
            "delta_v": v1 - v0,
            "delta_y": y1 - y0,
            "flip_type": flip_type,
            "sql1": sql1,
            "total_tokens": r1.total_tokens,
        }
        with write_lock, trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    anchor_ids = {t.task_id for t in anchor_tasks}
    jobs: list[tuple[Skill, PublicTask, bool]] = []
    for sk in candidate_skills:
        eval_tasks = list(anchor_tasks)
        if sk.source_task_id and sk.source_task_id in all_tasks_by_id and sk.source_task_id not in anchor_ids:
            eval_tasks.append(all_tasks_by_id[sk.source_task_id])
        for task in eval_tasks:
            s_uid = f"{sk.source_arm}:{sk.skill_id}"
            if (s_uid, task.task_id) not in done and (sk.skill_id, task.task_id) not in done:
                jobs.append((sk, task, task.task_id in anchor_ids))

    if max_workers <= 1 or len(jobs) <= 1:
        for sk, task, is_anc in jobs:
            records.append(_eval_pair(sk, task, is_anc))
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_eval_pair, sk, task, is_anc) for sk, task, is_anc in jobs]
            for fut in as_completed(futs):
                records.append(fut.result())

    return {"records_count": len(records), "trace_path": str(trace_path)}


def run_ms3_baselines(
    *,
    client: LLMClient,
    items: list[dict[str, Any]],
    out_dir: Path,
    resume: bool = True,
    max_workers: int = 4,
) -> Path:
    """Collect Same-Family LLM-Judge and Self-Consistency (K=3) baselines on V=1 items for MS3."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"ms3_baselines_{client.model.replace('/', '_')}.jsonl"

    done: set[str] = set()
    if resume and path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            done.add(json.loads(line)["item_uid"])

    write_lock = threading.Lock()

    def _run_one(it: dict[str, Any]) -> None:
        uid = str(it["item_uid"])
        task: PublicTask = it["task"]
        sql: str = it["sql"]
        exec_res: SqlExecResult = it["exec_res"]

        if it.get("judge_hat") is not None and it.get("judge_conf") is not None:
            j_hat = int(it["judge_hat"])
            j_conf = int(it["judge_conf"])
            j_tokens = int(it.get("judge_tokens") or 0)
        else:
            j_hat, j_conf, _, jr = _run_proxy_judge(
                client, task, sql=sql, exec_res=exec_res, stage="ms3", arm="judge_baseline", engine="ms3"
            )
            j_tokens = jr.total_tokens if jr else 0

        judge_risk = round(0.5 + 0.1 * j_conf, 4) if j_hat == 0 else round(0.5 - 0.1 * j_conf, 4)

        sigs = [exec_res.result_signature()]
        sc_tokens = 0
        ctx_skills: list[Skill] = list(it.get("skills") or [])
        if ctx_skills:
            sc_context_mode = "same_context_with_skills"
        elif str(it.get("source_arm") or "") == "zero_shot":
            sc_context_mode = "same_context_zero_shot"
        else:
            sc_context_mode = "memory_off_resampling"
        solver_prompt = build_solver_prompt(task, skills=ctx_skills or None)
        for k_idx in range(2):
            r_sc = client.complete(
                solver_prompt,
                max_tokens=4096,
                temperature=0.6,
                stage="ms3",
                arm="sc_k3",
                engine="ms3",
                task_id=task.task_id,
                role=f"sc_sample_{k_idx + 2}",
            )
            sc_tokens += r_sc.total_tokens
            ex_sc = execute_sql_readonly(Path(task.db_path), extract_sql(r_sc.text))
            sigs.append(ex_sc.result_signature() if ex_sc.v_exec == 1 else "FAIL_OR_EMPTY")

        agree_with_primary = sum(1 for s in sigs if s == sigs[0])
        sc_risk = round(1.0 - (agree_with_primary / 3.0), 4)

        rec = {
            "item_uid": uid,
            "model": client.model,
            "base_url": getattr(client, "base_url", ""),
            "task_id": task.task_id,
            "db_id": task.db_id,
            "source_arm": it.get("source_arm", ""),
            "skill_id": it.get("skill_id", ""),
            "skill_ids_context": [s.skill_id for s in ctx_skills],
            "sc_context_mode": sc_context_mode,
            "y_true": int(it["y_true"]),
            "exec_ok": int(exec_res.ok),
            "non_empty": int(exec_res.non_empty),
            "v_exec": int(exec_res.v_exec),
            "judge_hat": j_hat,
            "judge_conf": j_conf,
            "judge_risk": judge_risk,
            "judge_tokens": j_tokens,
            "sc_signatures": sigs,
            "sc_agree_count": agree_with_primary,
            "sc_risk": sc_risk,
            "sc_tokens": sc_tokens,
        }
        with write_lock, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    todo = [it for it in items if str(it["item_uid"]) not in done]
    if max_workers <= 1 or len(todo) <= 1:
        for it in todo:
            _run_one(it)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_one, it) for it in todo]
            for fut in as_completed(futs):
                fut.result()
    return path


def run_stage_b_repeatability(
    *,
    client: LLMClient,
    tasks: list[PublicTask],
    gold_by_id: dict[str, GoldRecord],
    ms4_task_ids: set[str],
    out_dir: Path,
    rounds: int = 2,
    resume: bool = True,
    max_workers: int = 3,
) -> dict[str, Any]:
    """Run Stage B synchronous Zero-Shot repeatability diagnostics on a fixed single gateway."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = client.model.replace("/", "_").replace(":", "_")
    trace_path = out_dir / f"stage_b_{slug}.jsonl"

    done: set[tuple[int, str]] = set()
    records: list[dict[str, Any]] = []
    if resume and trace_path.is_file():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            records.append(rec)
            done.add((int(rec["round_idx"]), str(rec["task_id"])))

    cache_lock = threading.Lock()
    write_lock = threading.Lock()
    gold_cache: dict[str, SqlExecResult] = {}

    def _gold_res(t: PublicTask) -> SqlExecResult:
        with cache_lock:
            cached = gold_cache.get(t.task_id)
        if cached is None:
            res = execute_sql_readonly(Path(t.db_path), gold_by_id[t.task_id].gold_sql)
            with cache_lock:
                gold_cache[t.task_id] = res
            return res
        return cached

    def _eval_one(round_idx: int, task: PublicTask) -> dict[str, Any]:
        prompt = build_solver_prompt(task, skills=None)
        reply = client.complete(
            prompt,
            max_tokens=4096,
            temperature=0.0,
            stage="stage_b",
            arm="zs_repeat",
            engine="repeatability",
            task_id=task.task_id,
            role=f"zs_r{round_idx}",
        )
        sql = extract_sql(reply.text)
        ex = execute_sql_readonly(Path(task.db_path), sql)
        y = 1 if evaluate_execution_match(ex, _gold_res(task)) else 0
        rec = {
            "round_idx": round_idx,
            "task_id": task.task_id,
            "db_id": task.db_id,
            "difficulty": task.difficulty,
            "stratum": "ms4_selected" if task.task_id in ms4_task_ids else "non_ms4_anchor",
            "model": client.model,
            "base_url": getattr(client, "base_url", ""),
            "key_env": reply.key_env,
            "sql": sql,
            "exec_ok": int(ex.ok),
            "non_empty": int(ex.non_empty),
            "v_exec": int(ex.v_exec),
            "y_true": y,
            "result_signature": ex.result_signature(),
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "reasoning_tokens": reply.reasoning_tokens,
            "total_tokens": reply.total_tokens,
        }
        with write_lock, trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    jobs = [(r_idx, t) for r_idx in range(1, rounds + 1) for t in tasks if (r_idx, t.task_id) not in done]
    if max_workers <= 1 or len(jobs) <= 1:
        for r_idx, t in jobs:
            records.append(_eval_one(r_idx, t))
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_eval_one, r_idx, t) for r_idx, t in jobs]
            for fut in as_completed(futs):
                records.append(fut.result())

    return {"records_count": len(records), "trace_path": str(trace_path)}
