"""Phase C & Budget-SC runner via bundled ricl_experiment.runtime.track1_cli (or external checkout)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import urlsplit

from .track1 import (
    evaluate_curves,
    evaluate_output,
    format_boxed_answer,
    load_problem_split,
    load_unified_runs,
    majority_vote_answers,
    write_curves_and_plot,
)

PHASE_C_CONDITIONS: tuple[str, ...] = ("B1", "B2", "B3", "B4", "RiCL_v0.2")
PHASE_C_TOKEN_CAPS: tuple[int, ...] = (2048, 4096, 8192, 12288, 16384, 24576, 32768)


def _read_user_env(name: str, *, required: bool = True) -> str:
    """Read fresh User-level env var on Windows, falling back to process env without logging."""
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as reg_key:
                val, _ = winreg.QueryValueEx(reg_key, name)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        except OSError:
            pass
    val = os.environ.get(name, "").strip()
    if required and not val:
        raise RuntimeError(f"User or process {name} environment variable is not set")
    return val


def _resolve_api_key(base_url: str, *, api_key_env: str | None = None) -> str:
    """Select API_KEY_GUO automatically for eo.aigcpro.org unless overridden."""
    env_name = api_key_env
    if not env_name:
        host = (urlsplit(base_url).hostname or "").lower()
        env_name = "API_KEY_GUO" if host == "eo.aigcpro.org" else "API_KEY"
    val = os.environ.get(env_name, "").strip()
    return val if val else _read_user_env(env_name)


def _runtime_cli_module(runtime_dir: Path) -> tuple[str, str]:
    """Return (cli_module, pythonpath_entry) preferring bundled runtime inside RiCL_experiment."""
    if (runtime_dir / "ricl_runtime").is_dir():
        return ("ricl_runtime.track1_cli", str(runtime_dir))
    return ("ricl_experiment.runtime.track1_cli", str(runtime_dir / "src"))


def _resolve_runtime_rev(runtime_dir: Path) -> str:
    """Resolve 40-char runtime commit SHA from git or fallback metadata (for Colab tarballs)."""
    if (runtime_dir / ".git").exists():
        rev = subprocess.check_output(
            ["git", "-C", str(runtime_dir), "rev-parse", "HEAD"], text=True
        ).strip()
    else:
        rev_file = runtime_dir / "RUNTIME_REV"
        rev = (
            os.environ.get("RICL_RUNTIME_REV", "").strip()
            or (rev_file.read_text(encoding="utf-8").strip() if rev_file.is_file() else "")
        )
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        raise RuntimeError(
            "Unable to resolve 40-char runtime revision; set RICL_RUNTIME_REV or include RUNTIME_REV"
        )
    return rev


_NON_RETRYABLE_FAILED_REASONS = {
    "empty_content_at_output_limit",
    "token_limit",
    "request_limit",
    "cost_limit",
    "provider_usage_exceeded_run_budget",
}


def _is_provider_error_run(data: Mapping[str, Any]) -> bool:
    """Return True for transport/provider failures eligible for post-batch retry."""
    if not data:
        return True
    if data.get("status") != "failed":
        return False
    stop_reason = str(data.get("stop_reason") or "")
    return stop_reason not in _NON_RETRYABLE_FAILED_REASONS


def _classify_run(run_data: Mapping[str, Any], ref_answer: str) -> tuple[str, str | None]:
    if _is_provider_error_run(run_data):
        return "provider_error", None
    final_ans = run_data.get("final_answer")
    status = run_data.get("status")
    stop_reason = run_data.get("stop_reason")
    if status == "failed" and not (isinstance(final_ans, str) and final_ans.strip()):
        if stop_reason == "empty_content_at_output_limit":
            return "technical_truncation", None
        return "provider_error", None
    if not isinstance(final_ans, str) or not final_ans.strip():
        return (
            "technical_truncation" if stop_reason in {"token_limit", "empty_content_at_output_limit"} else "no_evaluable_output",
            None,
        )
    ev = evaluate_output(format_boxed_answer(final_ans), ref_answer)
    bucket = "math_wrong" if ev["status"] == "incorrect" else (
        "math_correct" if ev["status"] == "correct" else ev["status"]
    )
    return bucket, ev["extracted_answer"]


def run_phase_c(
    runtime_dir: Path,
    devset_dir: Path,
    b1_sc_unified_path: Path | None,
    output_dir: Path,
    *,
    base_url: str | None = None,
    model: str | None = None,
    conditions: Sequence[str] = PHASE_C_CONDITIONS,
    problem_ids: Sequence[str] | None = None,
    token_limit: int = 32768,
    request_limit: int = 8,
    cost_limit_usd: str = "0.25",
    max_tokens: int = 8192,
    reasoning_effort: str = "none",
    token_caps: Sequence[int] | None = None,
    max_requests: int | None = None,
    max_estimated_usd: Decimal = Decimal("5.50"),
    max_workers: int = 4,
    resume: bool = True,
    max_wall_seconds: float | None = None,
    provider_retry_passes: int = 2,
    retry_missing_answers: bool = False,
    api_key_env: str | None = None,
    v04_seed_root: Path | None = None,
) -> dict[str, Any]:
    """Run matched Track 1 conditions via Challenge-Cup-2026 track1_cli."""
    runtime_dir = runtime_dir.resolve()
    output_dir = output_dir.resolve()
    devset_dir = devset_dir.resolve()
    rev = _resolve_runtime_rev(runtime_dir)
    cli_module, pp_dir = _runtime_cli_module(runtime_dir)
    deadline = (monotonic() + max_wall_seconds) if max_wall_seconds is not None else None

    runtime_py = runtime_dir / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python_exe = str(runtime_py) if runtime_py.is_file() else sys.executable

    resolved_base_url = (base_url or _read_user_env("BASE_URL")).strip()
    resolved_model = (model or _read_user_env("MODEL")).strip()
    api_key = _resolve_api_key(resolved_base_url, api_key_env=api_key_env)
    base_env = dict(os.environ)
    existing_pp = base_env.get("PYTHONPATH", "")
    base_env["PYTHONPATH"] = (
        f"{pp_dir}{os.pathsep}{existing_pp}" if existing_pp else pp_dir
    )
    base_env["BASE_URL"] = resolved_base_url
    base_env["MODEL"] = resolved_model
    base_env["API_KEY"] = api_key
    if (urlsplit(resolved_base_url).hostname or "").lower() == "eo.aigcpro.org" or api_key_env == "API_KEY_GUO":
        base_env["API_KEY_GUO"] = api_key

    all_problems = {p.problem_id: p for p in load_problem_split(devset_dir)}
    selected_ids = list(problem_ids) if problem_ids else list(all_problems.keys())
    for pid in selected_ids:
        if pid not in all_problems:
            raise KeyError(f"Unknown problem_id in devset: {pid}")

    output_dir.mkdir(parents=True, exist_ok=True)
    runs_root = output_dir / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"

    queue: list[tuple[str, str]] = [
        (pid, cond) for cond in conditions for pid in selected_ids
    ]
    effective_max_requests = (
        max_requests if max_requests is not None else len(queue) * request_limit
    )

    lock = threading.Lock()
    requests_used = 0
    usd_used = Decimal(0)
    records_by_key: dict[tuple[str, str], dict[str, Any]] = {}

    def _summarize_run(pid: str, cond: str, run_dir: Path, exit_code: int, stderr: str = "") -> dict[str, Any]:
        run_file = run_dir / "run.json"
        trace_file = run_dir / "trace.jsonl"
        prob = all_problems[pid]
        if not run_file.is_file():
            return {
                "problem_id": pid,
                "condition": cond,
                "status": "runner_failed",
                "stop_reason": "missing_run_json",
                "exit_code": exit_code,
                "api_calls": 0,
                "known_total_tokens": 0,
                "estimated_or_reserved_usd": "0",
                "outcome_bucket": "provider_error",
                "extracted_answer": None,
                "reference_answer": prob.reference_answer,
                "action_sequence": [],
                "nonempty_salvage_dispatches": 0,
                "warnings": [],
                "stderr_tail": stderr[-300:],
            }
        run_data = json.loads(run_file.read_text(encoding="utf-8"))
        events = (
            [json.loads(l) for l in trace_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            if trace_file.is_file()
            else []
        )
        nonempty_salvage = sum(
            1
            for e in events
            if e.get("event") == "request_started"
            and e.get("stage") == "solve"
            and bool(e.get("lemmas_supplied"))
        )
        cited_count = sum(len(e.get("cited") or []) for e in events if e.get("event") == "lemma_reuse")
        bucket, ext = _classify_run(run_data, prob.reference_answer)
        return {
            "problem_id": pid,
            "condition": cond,
            "status": run_data.get("status"),
            "stop_reason": run_data.get("stop_reason"),
            "exit_code": exit_code,
            "api_calls": int(run_data.get("api_calls") or 0),
            "known_total_tokens": int(run_data.get("known_total_tokens") or 0),
            "total_tokens": run_data.get("total_tokens"),
            "estimated_or_reserved_usd": str(run_data.get("estimated_or_reserved_usd") or "0"),
            "cost_preflight_upper_usd": str(run_data.get("cost_preflight_upper_usd") or "0"),
            "wall_time_s": float(run_data.get("wall_time_s") or 0.0),
            "outcome_bucket": bucket,
            "final_answer": run_data.get("final_answer"),
            "extracted_answer": ext,
            "reference_answer": prob.reference_answer,
            "action_sequence": list(run_data.get("action_sequence") or []),
            "nonempty_salvage_dispatches": nonempty_salvage,
            "cited_lemmas_count": cited_count,
            "warnings": list(run_data.get("warnings") or []),
            "question_group_id": prob.question_group_id,
            "confidence": run_data.get("confidence"),
            "risk_score": run_data.get("risk_score"),
            "decision": run_data.get("decision"),
            "cf_summary": run_data.get("cf_summary"),
            "l1_tier_counts": run_data.get("l1_tier_counts"),
            "post_error_l2_stats": run_data.get("post_error_l2_stats"),
            "run_json": str(run_file),
        }

    pending: list[tuple[str, str]] = []
    for pid, cond in queue:
        run_dir = runs_root / cond / pid
        if resume and (run_dir / "run.json").is_file():
            rec = _summarize_run(pid, cond, run_dir, 0)
            records_by_key[(pid, cond)] = rec
            requests_used += rec["api_calls"]
            usd_used += Decimal(rec["estimated_or_reserved_usd"])
        else:
            pending.append((pid, cond))

    def _run_one(pid: str, cond: str) -> None:
        nonlocal requests_used, usd_used
        with lock:
            if deadline is not None and monotonic() >= deadline:
                return
            if requests_used + request_limit > effective_max_requests or usd_used >= max_estimated_usd:
                return
            per_run_req = request_limit
            requests_used += per_run_req  # Reserve worst-case; reconcile after completion

        run_dir = runs_root / cond / pid
        if run_dir.exists():
            # Clean incomplete directory lacking run.json
            for child in run_dir.iterdir():
                child.unlink()
            run_dir.rmdir()
        run_dir.parent.mkdir(parents=True, exist_ok=True)

        prob = all_problems[pid]
        tmp_problem = output_dir / f"_tmp_{cond}_{pid}.txt"
        tmp_problem.write_text(prob.problem, encoding="utf-8")
        try:
            cli_cmd = [
                python_exe,
                "-m",
                cli_module,
                "--problem-file",
                str(tmp_problem),
                "--problem-id",
                pid,
                "--condition",
                cond,
                "--source-revision",
                rev,
                "--output-dir",
                str(run_dir),
                "--token-limit",
                str(token_limit),
                "--request-limit",
                str(per_run_req),
                "--cost-limit-usd",
                str(cost_limit_usd),
                "--max-tokens",
                str(max_tokens),
                "--reasoning-effort",
                reasoning_effort,
            ]
            if v04_seed_root is not None and cond in ("RiCL_v0.4", "RiCL_v0.4_wo_DAG", "RiCL_v0.4_wo_CF", "RiCL_v0.5", "RiCL_v0.5a", "RiCL_v0.5b"):
                seed_file = v04_seed_root / pid / "v04_seed.json"
                if seed_file.is_file():
                    cli_cmd.extend(["--v04-seed-file", str(seed_file)])
            proc = subprocess.run(
                cli_cmd,
                cwd=str(runtime_dir),
                env=base_env,
                capture_output=True,
                text=True,
                check=False,
            )
        finally:
            if tmp_problem.exists():
                tmp_problem.unlink()

        rec = _summarize_run(pid, cond, run_dir, proc.returncode, proc.stderr)
        with lock:
            requests_used = requests_used - per_run_req + rec["api_calls"]
            usd_used += Decimal(rec["estimated_or_reserved_usd"])
            records_by_key[(pid, cond)] = rec
            with records_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if not resume and records_path.exists():
        records_path.unlink()

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futures = [pool.submit(_run_one, pid, cond) for pid, cond in pending]
            for fut in as_completed(futures):
                fut.result()

    ordered_records = [records_by_key[k] for k in queue if k in records_by_key]
    with records_path.open("w", encoding="utf-8") as fh:
        for rec in ordered_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Symmetric, audited post-batch auto-retry for genuine provider_error runs only
    retry_history: list[dict[str, Any]] = []
    initial_pe_count = sum(1 for rec in ordered_records if rec["outcome_bucket"] == "provider_error")
    for pass_idx in range(1, max(0, provider_retry_passes) + 1):
        retry_keys = [
            k for k in queue
            if k in records_by_key
            and (
                records_by_key[k]["outcome_bucket"] == "provider_error"
                or (
                    retry_missing_answers
                    and not (
                        isinstance(records_by_key[k].get("final_answer"), str)
                        and records_by_key[k]["final_answer"].strip()
                    )
                )
            )
        ]
        if not retry_keys or (deadline is not None and monotonic() >= deadline):
            break
        backup_dir = output_dir / f"pre_provider_retry_pass{pass_idx}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(records_path, backup_dir / "records.jsonl")
        for pid, cond in retry_keys:
            src_run = runs_root / cond / pid
            if src_run.exists():
                dst_run = backup_dir / "runs" / cond / pid
                dst_run.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src_run, dst_run, dirs_exist_ok=True)
                shutil.rmtree(src_run)
        if max_requests is None:
            effective_max_requests += len(retry_keys) * request_limit
        retry_workers = max(1, min(2, max_workers // 2 if max_workers > 1 else 1))
        with ThreadPoolExecutor(max_workers=retry_workers) as pool:
            futures = [pool.submit(_run_one, pid, cond) for pid, cond in retry_keys]
            for fut in as_completed(futures):
                fut.result()
        ordered_records = [records_by_key[k] for k in queue if k in records_by_key]
        with records_path.open("w", encoding="utf-8") as fh:
            for rec in ordered_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        after_pe = sum(1 for rec in ordered_records if rec["outcome_bucket"] == "provider_error")
        retry_history.append({
            "pass": pass_idx,
            "attempted": len(retry_keys),
            "retry_workers": retry_workers,
            "remaining_provider_errors": after_pe,
            "backup_dir": str(backup_dir),
        })
    final_pe_count = sum(1 for rec in ordered_records if rec["outcome_bucket"] == "provider_error")
    retry_audit = {
        "passes_configured": max(0, provider_retry_passes),
        "passes_executed": len(retry_history),
        "before_provider_errors": initial_pe_count,
        "after_provider_errors": final_pe_count,
        "history": retry_history,
    }

    # Offline curve evaluation + plot across runtime runs (+ optional B1-SC reference)
    eval_dir = output_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_ak_path = eval_dir / "answer_key_subset.jsonl"
    with eval_ak_path.open("w", encoding="utf-8") as fh:
        for pid in selected_ids:
            fh.write(
                json.dumps(
                    {"problem_id": pid, "reference_answer": all_problems[pid].reference_answer},
                    ensure_ascii=False,
                )
                + "\n"
            )

    unified_records = [
        rec
        for rec in load_unified_runs([runs_root])
        if rec["problem_id"] in set(selected_ids) and rec["condition"] in set(conditions)
    ]
    if b1_sc_unified_path is not None and b1_sc_unified_path.is_file() and len(selected_ids) == len(all_problems):
        for rec in load_unified_runs([b1_sc_unified_path]):
            rec_copy = dict(rec)
            rec_copy["condition"] = "B1-SC"
            unified_records.append(rec_copy)

    effective_caps = (
        list(token_caps)
        if token_caps is not None
        else (list(PHASE_C_TOKEN_CAPS) + ([token_limit] if token_limit > PHASE_C_TOKEN_CAPS[-1] else []))
    )
    curves_report = evaluate_curves(
        unified_records,
        eval_ak_path,
        token_caps=effective_caps,
    )
    plot_paths = write_curves_and_plot(curves_report, eval_dir)

    by_condition: dict[str, dict[str, Any]] = {}
    for cond in conditions:
        sub = [r for r in ordered_records if r["condition"] == cond]
        buckets = Counter(r["outcome_bucket"] for r in sub)
        statuses = Counter(r["status"] for r in sub)
        actions = Counter(a for r in sub for a in r.get("action_sequence", []))
        warnings_count = sum(len(r.get("warnings") or []) for r in sub)
        by_condition[cond] = {
            "completed_runs": len(sub),
            "math_correct": buckets["math_correct"],
            "accuracy": (buckets["math_correct"] / len(selected_ids)) if selected_ids else 0.0,
            "outcomes": dict(buckets),
            "statuses": dict(statuses),
            "api_calls": sum(r["api_calls"] for r in sub),
            "known_total_tokens": sum(r["known_total_tokens"] for r in sub),
            "estimated_usd": str(
                sum((Decimal(r["estimated_or_reserved_usd"]) for r in sub), Decimal(0))
            ),
            "nonempty_salvage_runs": sum(1 for r in sub if r["nonempty_salvage_dispatches"] > 0),
            "total_cited_lemmas": sum(r.get("cited_lemmas_count", 0) for r in sub),
            "warning_count": warnings_count,
            "action_counts": dict(actions),
        }

    summary = {
        "stage": "phase_c",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "runtime_dir": str(runtime_dir),
        "runtime_revision": rev,
        "endpoint": resolved_base_url,
        "model": resolved_model,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "token_limit": token_limit,
        "token_caps": effective_caps,
        "request_limit": request_limit,
        "max_requests": effective_max_requests,
        "cost_limit_usd": cost_limit_usd,
        "n_problems": len(selected_ids),
        "conditions": list(conditions),
        "planned_runs": len(queue),
        "executed_runs": len(ordered_records),
        "total_api_calls": sum(r["api_calls"] for r in ordered_records),
        "total_known_tokens": sum(r["known_total_tokens"] for r in ordered_records),
        "total_estimated_usd": str(
            sum((Decimal(r["estimated_or_reserved_usd"]) for r in ordered_records), Decimal(0))
        ),
        "by_condition": by_condition,
        "provider_retry_audit": retry_audit,
        "eval_conditions": curves_report["conditions"],
        "eval_outputs": {k: str(v) for k, v in plot_paths.items()},
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def run_b1_sc_runtime(
    runtime_dir: Path,
    devset_dir: Path,
    output_dir: Path,
    *,
    base_url: str | None = None,
    model: str | None = None,
    n_rollouts: int = 3,
    max_tokens: int = 16384,
    reasoning_effort: str = "low",
    token_limit: int = 49152,
    cost_limit_usd: str = "0.25",
    max_workers: int = 4,
    resume: bool = True,
    max_wall_seconds: float | None = None,
    provider_retry_passes: int = 2,
    api_key_env: str | None = None,
) -> dict[str, Any]:
    """Run N independent --screen B1 rollouts via track1_cli and aggregate majority-vote checkpoints."""
    runtime_dir = runtime_dir.resolve()
    devset_dir = devset_dir.resolve()
    output_dir = output_dir.resolve()
    rev = _resolve_runtime_rev(runtime_dir)
    cli_module, pp_dir = _runtime_cli_module(runtime_dir)
    deadline = (monotonic() + max_wall_seconds) if max_wall_seconds is not None else None

    runtime_py = runtime_dir / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python_exe = str(runtime_py) if runtime_py.is_file() else sys.executable

    resolved_base_url = (base_url or _read_user_env("BASE_URL")).strip()
    resolved_model = (model or _read_user_env("MODEL")).strip()
    api_key = _resolve_api_key(resolved_base_url, api_key_env=api_key_env)
    base_env = dict(os.environ)
    existing_pp = base_env.get("PYTHONPATH", "")
    base_env["PYTHONPATH"] = (
        f"{pp_dir}{os.pathsep}{existing_pp}" if existing_pp else pp_dir
    )
    base_env["BASE_URL"] = resolved_base_url
    base_env["MODEL"] = resolved_model
    base_env["API_KEY"] = api_key
    if (urlsplit(resolved_base_url).hostname or "").lower() == "eo.aigcpro.org" or api_key_env == "API_KEY_GUO":
        base_env["API_KEY_GUO"] = api_key

    problems = load_problem_split(devset_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_root = output_dir / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[Any, int]] = [
        (prob, r_idx) for prob in problems for r_idx in range(1, n_rollouts + 1)
    ]

    def _run_rollout(prob: Any, r_idx: int) -> dict[str, Any]:
        run_dir = runs_root / prob.problem_id / f"r{r_idx}"
        run_file = run_dir / "run.json"
        if not (resume and run_file.is_file()):
            if deadline is not None and monotonic() >= deadline:
                return {
                    "problem_id": prob.problem_id,
                    "rollout_index": r_idx,
                    "status": "deferred",
                    "stop_reason": "max_wall_seconds",
                    "total_tokens": 0,
                    "wall_time_s": 0.0,
                    "estimated_usd": "0",
                    "final_answer": None,
                    "extracted_answer": None,
                    "correct": False,
                    "warnings": [],
                }
            if run_dir.exists():
                for child in run_dir.iterdir():
                    child.unlink()
                run_dir.rmdir()
            run_dir.parent.mkdir(parents=True, exist_ok=True)
            tmp_prob = output_dir / f"_tmp_b1sc_{prob.problem_id}_r{r_idx}.txt"
            tmp_prob.write_text(prob.problem, encoding="utf-8")
            try:
                subprocess.run(
                    [
                        python_exe,
                        "-m",
                        cli_module,
                        "--problem-file",
                        str(tmp_prob),
                        "--problem-id",
                        prob.problem_id,
                        "--condition",
                        "B1",
                        "--screen",
                        "--source-revision",
                        rev,
                        "--output-dir",
                        str(run_dir),
                        "--token-limit",
                        str(token_limit),
                        "--request-limit",
                        "1",
                        "--cost-limit-usd",
                        str(cost_limit_usd),
                        "--max-tokens",
                        str(max_tokens),
                        "--reasoning-effort",
                        reasoning_effort,
                    ],
                    cwd=str(runtime_dir),
                    env=base_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
            finally:
                if tmp_prob.exists():
                    tmp_prob.unlink()
        data = json.loads(run_file.read_text(encoding="utf-8")) if run_file.is_file() else {}
        ans = data.get("final_answer")
        ev = evaluate_output(format_boxed_answer(ans), prob.reference_answer) if isinstance(ans, str) and ans.strip() else {"status": "no_evaluable_output", "extracted_answer": None}
        return {
            "problem_id": prob.problem_id,
            "rollout_index": r_idx,
            "status": data.get("status", "failed"),
            "stop_reason": data.get("stop_reason", "missing_run_json"),
            "total_tokens": int(data.get("known_total_tokens") or 0),
            "wall_time_s": float(data.get("wall_time_s") or 0.0),
            "estimated_usd": str(data.get("estimated_or_reserved_usd") or "0"),
            "final_answer": ans,
            "extracted_answer": ev["extracted_answer"],
            "correct": ev["status"] == "correct",
            "provider_error": _is_provider_error_run(data),
            "warnings": list(data.get("warnings") or []),
        }

    rollout_map: dict[tuple[str, int], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = {pool.submit(_run_rollout, prob, r_idx): (prob.problem_id, r_idx) for prob, r_idx in tasks}
        for fut in as_completed(futs):
            row = fut.result()
            rollout_map[(row["problem_id"], row["rollout_index"])] = row

    prob_by_id = {p.problem_id: p for p in problems}
    b1_retry_history: list[dict[str, Any]] = []
    initial_b1_pe = sum(
        1 for r in rollout_map.values() if r.get("provider_error") and r.get("status") != "deferred"
    )
    for pass_idx in range(1, max(0, provider_retry_passes) + 1):
        retry_tasks = [
            (prob_by_id[pid], r_idx)
            for (pid, r_idx), r in rollout_map.items()
            if r.get("provider_error") and r.get("status") != "deferred"
        ]
        if not retry_tasks or (deadline is not None and monotonic() >= deadline):
            break
        backup_dir = output_dir / f"pre_provider_retry_pass{pass_idx}"
        for prob, r_idx in retry_tasks:
            src_dir = runs_root / prob.problem_id / f"r{r_idx}"
            if src_dir.exists():
                dst_dir = backup_dir / "runs" / prob.problem_id / f"r{r_idx}"
                dst_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
                shutil.rmtree(src_dir)
        retry_workers = max(1, min(2, max_workers // 2 if max_workers > 1 else 1))
        with ThreadPoolExecutor(max_workers=retry_workers) as pool:
            futs = [pool.submit(_run_rollout, prob, r_idx) for prob, r_idx in retry_tasks]
            for fut in as_completed(futs):
                row = fut.result()
                rollout_map[(row["problem_id"], row["rollout_index"])] = row
        rem_b1_pe = sum(
            1 for r in rollout_map.values() if r.get("provider_error") and r.get("status") != "deferred"
        )
        b1_retry_history.append({
            "pass": pass_idx,
            "attempted": len(retry_tasks),
            "retry_workers": retry_workers,
            "remaining_provider_errors": rem_b1_pe,
            "backup_dir": str(backup_dir),
        })
    final_b1_pe = sum(
        1 for r in rollout_map.values() if r.get("provider_error") and r.get("status") != "deferred"
    )

    unified_rows: list[dict[str, Any]] = []
    pass1_ok = maj_ok = oracle_ok = trunc_cnt = err_cnt = 0
    for prob in problems:
        seq = [rollout_map[(prob.problem_id, r_idx)] for r_idx in range(1, n_rollouts + 1)]
        if seq[0]["correct"]:
            pass1_ok += 1
        if any(item["correct"] for item in seq):
            oracle_ok += 1
        trunc_cnt += sum(1 for item in seq if item["final_answer"] is None)
        err_cnt += sum(1 for item in seq if item["status"] == "failed")
        cum_tokens = 0
        cum_wall = 0.0
        voted: list[str | None] = []
        warnings_all: list[str] = []
        checkpoints: list[dict[str, Any]] = []
        for item in seq:
            cum_tokens += item["total_tokens"]
            cum_wall += item["wall_time_s"]
            voted.append(item["extracted_answer"] or item["final_answer"])
            warnings_all.extend(item["warnings"])
            winner = majority_vote_answers(voted)
            checkpoints.append(
                {
                    "step": item["rollout_index"],
                    "total_tokens": cum_tokens,
                    "final_answer": winner,
                    "independent_eval_ready_text": format_boxed_answer(winner) if winner else None,
                    "rollout_extracted_answer": item["extracted_answer"],
                }
            )
        final_winner = checkpoints[-1]["final_answer"] if checkpoints else None
        if final_winner and evaluate_output(format_boxed_answer(final_winner), prob.reference_answer)["status"] == "correct":
            maj_ok += 1
        unified_rows.append(
            {
                "schema_version": "track1-unified-v0.2",
                "condition": "B1",
                "problem_id": prob.problem_id,
                "source": prob.source,
                "total_tokens": cum_tokens,
                "api_calls": len(seq),
                "wall_time_s": round(cum_wall, 3),
                "final_answer": final_winner,
                "independent_eval_ready_text": format_boxed_answer(final_winner) if final_winner else None,
                "actions": ["sample"] * len(seq),
                "lemma_stats": {"extracted_count": 0, "l1_verified_count": 0, "pruned_count": 0, "salvaged_reused_count": 0},
                "warnings": warnings_all,
                "checkpoints": checkpoints,
            }
        )

    unified_path = output_dir / "unified_b1_sc.jsonl"
    with unified_path.open("w", encoding="utf-8") as fh:
        for row in unified_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_probs = max(1, len(problems))
    total_tokens = sum(r["total_tokens"] for r in rollout_map.values())
    total_usd = sum((Decimal(r["estimated_usd"]) for r in rollout_map.values()), Decimal(0))
    summary = {
        "stage": "phase_c_b1sc",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "endpoint": resolved_base_url,
        "model": resolved_model,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "n_problems": len(problems),
        "n_rollouts": n_rollouts,
        "pass_at_1": pass1_ok / n_probs,
        "maj_at_n": maj_ok / n_probs,
        "oracle_pass_at_n": oracle_ok / n_probs,
        "pass1_correct": pass1_ok,
        "maj_correct": maj_ok,
        "oracle_correct": oracle_ok,
        "missing_answer_rollouts": trunc_cnt,
        "failed_rollouts": err_cnt,
        "total_tokens": total_tokens,
        "total_estimated_usd": str(total_usd),
        "provider_retry_audit": {
            "passes_configured": max(0, provider_retry_passes),
            "passes_executed": len(b1_retry_history),
            "before_provider_errors": initial_b1_pe,
            "after_provider_errors": final_b1_pe,
            "history": b1_retry_history,
        },
        "unified_b1_sc": str(unified_path),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def run_budget_matched_sc(
    runtime_dir: Path,
    devset_dir: Path,
    output_dir: Path,
    *,
    base_url: str | None = None,
    model: str | None = None,
    problem_ids: Sequence[str] | None = None,
    max_rollouts: int = 8,
    max_tokens: int = 8192,
    reasoning_effort: str = "high",
    token_limit: int = 32768,
    cost_limit_usd: str = "0.25",
    max_workers: int = 4,
    resume: bool = True,
    max_wall_seconds: float | None = None,
    provider_retry_passes: int = 2,
    retry_missing_answers: bool = False,
    api_key_env: str | None = None,
    rollout_condition: str = "B1",
) -> dict[str, Any]:
    """Run dynamic Budget-Matched Self-Consistency (and RISC vote confidence) per problem."""
    runtime_dir = runtime_dir.resolve()
    devset_dir = devset_dir.resolve()
    output_dir = output_dir.resolve()
    rev = _resolve_runtime_rev(runtime_dir)
    cli_module, pp_dir = _runtime_cli_module(runtime_dir)
    deadline = (monotonic() + max_wall_seconds) if max_wall_seconds is not None else None

    runtime_py = runtime_dir / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python_exe = str(runtime_py) if runtime_py.is_file() else sys.executable

    resolved_base_url = (base_url or _read_user_env("BASE_URL")).strip()
    resolved_model = (model or _read_user_env("MODEL")).strip()
    api_key = _resolve_api_key(resolved_base_url, api_key_env=api_key_env)
    base_env = dict(os.environ)
    existing_pp = base_env.get("PYTHONPATH", "")
    base_env["PYTHONPATH"] = (
        f"{pp_dir}{os.pathsep}{existing_pp}" if existing_pp else pp_dir
    )
    base_env["BASE_URL"] = resolved_base_url
    base_env["MODEL"] = resolved_model
    base_env["API_KEY"] = api_key
    if (urlsplit(resolved_base_url).hostname or "").lower() == "eo.aigcpro.org" or api_key_env == "API_KEY_GUO":
        base_env["API_KEY_GUO"] = api_key

    all_problems_list = load_problem_split(devset_dir)
    if problem_ids:
        prob_by_id = {p.problem_id: p for p in all_problems_list}
        problems = []
        for pid in problem_ids:
            if pid not in prob_by_id:
                raise KeyError(f"Unknown problem_id in devset: {pid}")
            problems.append(prob_by_id[pid])
    else:
        problems = all_problems_list
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_root = output_dir / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    def _run_problem_budget_sc(prob: Any) -> dict[str, Any]:
        cum_tokens = 0
        cum_wall = 0.0
        voted: list[str | None] = []
        warnings_all: list[str] = []
        checkpoints: list[dict[str, Any]] = []
        rollout_tokens: list[int] = []
        hit_deadline = False
        for r_idx in range(1, max_rollouts + 1):
            run_dir = runs_root / prob.problem_id / f"r{r_idx}"
            run_file = run_dir / "run.json"
            if not (resume and run_file.is_file()):
                if r_idx > 1:
                    avg_tok = (cum_tokens // max(1, len(rollout_tokens))) if rollout_tokens else max_tokens
                    if cum_tokens >= token_limit or (cum_tokens + max(512, avg_tok // 2)) > token_limit:
                        break
                if deadline is not None and monotonic() >= deadline:
                    hit_deadline = True
                    break
                if run_dir.exists():
                    for child in run_dir.iterdir():
                        child.unlink()
                    run_dir.rmdir()
                run_dir.parent.mkdir(parents=True, exist_ok=True)
                tmp_prob = output_dir / f"_tmp_bsc_{prob.problem_id}_r{r_idx}.txt"
                tmp_prob.write_text(prob.problem, encoding="utf-8")
                try:
                    per_tok_cap = max(2048, token_limit - cum_tokens) if r_idx > 1 else token_limit
                    cli_cmd = [
                        python_exe,
                        "-m",
                        cli_module,
                        "--problem-file",
                        str(tmp_prob),
                        "--problem-id",
                        prob.problem_id,
                        "--condition",
                        rollout_condition,
                        *([] if rollout_condition == "TIR_1" else ["--screen"]),
                        "--source-revision",
                        rev,
                        "--output-dir",
                        str(run_dir),
                        "--token-limit",
                        str(per_tok_cap),
                        "--request-limit",
                        "3" if rollout_condition == "TIR_1" else "2",
                        "--cost-limit-usd",
                        str(cost_limit_usd),
                        "--max-tokens",
                        str(max_tokens),
                        "--reasoning-effort",
                        reasoning_effort,
                    ]
                    subprocess.run(
                        cli_cmd,
                        cwd=str(runtime_dir),
                        env=base_env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                finally:
                    if tmp_prob.exists():
                        tmp_prob.unlink()
            if not run_file.is_file():
                break
            data = json.loads(run_file.read_text(encoding="utf-8"))
            tok = int(data.get("known_total_tokens") or 0)
            if r_idx > 1 and cum_tokens + tok > token_limit:
                break
            cum_tokens += tok
            rollout_tokens.append(tok)
            cum_wall += float(data.get("wall_time_s") or 0.0)
            ans = data.get("final_answer")
            ev = (
                evaluate_output(format_boxed_answer(ans), prob.reference_answer)
                if isinstance(ans, str) and ans.strip()
                else {"status": "no_evaluable_output", "extracted_answer": None}
            )
            voted.append(ev["extracted_answer"] or ans)
            warnings_all.extend(list(data.get("warnings") or []))
            winner = majority_vote_answers(voted)
            checkpoints.append(
                {
                    "step": r_idx,
                    "total_tokens": cum_tokens,
                    "final_answer": winner,
                    "independent_eval_ready_text": format_boxed_answer(winner) if winner else None,
                    "rollout_extracted_answer": ev["extracted_answer"],
                }
            )

        final_winner = checkpoints[-1]["final_answer"] if checkpoints else None
        nonempty_votes = [v for v in voted if v is not None]
        top_votes = nonempty_votes.count(final_winner) if final_winner is not None else 0
        vote_conf = round((top_votes / len(voted)) if voted and final_winner is not None else 0.0, 4)
        correct = bool(
            final_winner
            and evaluate_output(format_boxed_answer(final_winner), prob.reference_answer)["status"] == "correct"
        )
        cond_label = "TIR-SC" if rollout_condition == "TIR_1" else "Budget-SC"
        action_label = "tir_sample" if rollout_condition == "TIR_1" else "sample"
        return {
            "schema_version": "track1-unified-v0.3",
            "condition": cond_label,
            "problem_id": prob.problem_id,
            "question_group_id": prob.question_group_id,
            "source": prob.source,
            "total_tokens": cum_tokens,
            "known_total_tokens": cum_tokens,
            "api_calls": len(checkpoints),
            "wall_time_s": round(cum_wall, 3),
            "final_answer": final_winner,
            "confidence": vote_conf,
            "vote_confidence": vote_conf,
            "risk_score": round(1.0 - vote_conf, 4),
            "decision": "accepted" if final_winner else "abstained",
            "outcome_bucket": "math_correct" if correct else ("math_wrong" if final_winner else "no_evaluable_output"),
            "independent_eval_ready_text": format_boxed_answer(final_winner) if final_winner else None,
            "actions": [action_label] * len(checkpoints),
            "warnings": warnings_all,
            "deferred": hit_deadline,
            "checkpoints": checkpoints,
        }

    rows_by_pid: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_run_problem_budget_sc, prob) for prob in problems]
        for fut in as_completed(futs):
            res = fut.result()
            rows_by_pid[res["problem_id"]] = res

    def _failed_rollout_dirs(pid: str) -> list[Path]:
        pdir = runs_root / pid
        if not pdir.is_dir():
            return []
        row_ans = rows_by_pid.get(pid, {}).get("final_answer")
        missing_prob_ans = retry_missing_answers and not (isinstance(row_ans, str) and row_ans.strip())
        bad: list[Path] = []
        for rdir in sorted(pdir.glob("r*")):
            rfile = rdir / "run.json"
            if not rfile.is_file():
                bad.append(rdir)
                continue
            rdata = json.loads(rfile.read_text(encoding="utf-8"))
            rans = rdata.get("final_answer")
            if _is_provider_error_run(rdata) or (
                missing_prob_ans and not (isinstance(rans, str) and rans.strip())
            ):
                bad.append(rdir)
        return bad

    prob_map = {p.problem_id: p for p in problems}
    bsc_retry_history: list[dict[str, Any]] = []
    initial_bsc_pe = sum(len(_failed_rollout_dirs(p.problem_id)) for p in problems)
    for pass_idx in range(1, max(0, provider_retry_passes) + 1):
        to_retry = [p for p in problems if _failed_rollout_dirs(p.problem_id)]
        if not to_retry or (deadline is not None and monotonic() >= deadline):
            break
        backup_dir = output_dir / f"pre_provider_retry_pass{pass_idx}"
        attempted_rollouts = 0
        for p in to_retry:
            for src_r in _failed_rollout_dirs(p.problem_id):
                attempted_rollouts += 1
                dst_r = backup_dir / "runs" / p.problem_id / src_r.name
                dst_r.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src_r, dst_r, dirs_exist_ok=True)
                shutil.rmtree(src_r)
        retry_workers = max(1, min(2, max_workers // 2 if max_workers > 1 else 1))
        with ThreadPoolExecutor(max_workers=retry_workers) as pool:
            futs = [pool.submit(_run_problem_budget_sc, prob_map[p.problem_id]) for p in to_retry]
            for fut in as_completed(futs):
                res = fut.result()
                rows_by_pid[res["problem_id"]] = res
        rem_pe = sum(len(_failed_rollout_dirs(p.problem_id)) for p in problems)
        bsc_retry_history.append({
            "pass": pass_idx,
            "attempted_rollouts": attempted_rollouts,
            "retry_workers": retry_workers,
            "remaining_provider_errors": rem_pe,
            "backup_dir": str(backup_dir),
        })
    final_bsc_pe = sum(len(_failed_rollout_dirs(p.problem_id)) for p in problems)

    rows = [rows_by_pid[p.problem_id] for p in problems if p.problem_id in rows_by_pid]
    unified_path = output_dir / "unified_budget_sc.jsonl"
    with unified_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_probs = max(1, len(rows))
    correct_cnt = sum(1 for r in rows if r["outcome_bucket"] == "math_correct")
    summary = {
        "stage": "budget_matched_tir_sc" if rollout_condition == "TIR_1" else "budget_matched_sc",
        "rollout_condition": rollout_condition,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "endpoint": resolved_base_url,
        "model": resolved_model,
        "token_limit": token_limit,
        "max_rollouts": max_rollouts,
        "n_problems": len(rows),
        "deferred": sum(1 for r in rows if r.get("deferred")),
        "math_correct": correct_cnt,
        "accuracy": correct_cnt / n_probs,
        "mean_rollouts": sum(r["api_calls"] for r in rows) / n_probs,
        "total_tokens": sum(r["total_tokens"] for r in rows),
        "provider_retry_audit": {
            "passes_configured": max(0, provider_retry_passes),
            "passes_executed": len(bsc_retry_history),
            "before_provider_errors": initial_bsc_pe,
            "after_provider_errors": final_bsc_pe,
            "history": bsc_retry_history,
        },
        "unified_budget_sc": str(unified_path),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary
