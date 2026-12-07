"""Unified CLI for RiCL vNext Motivation Study (G0 + Directions A, B, C, D)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ricl_vnext.analysis.plots import (
    plot_direction_a,
    plot_direction_b,
    plot_direction_c,
    plot_direction_d,
)
from ricl_vnext.analysis.report import render_study_report
from ricl_vnext.core.ledger import BudgetLedger, BudgetLimits
from ricl_vnext.core.llm_client import BoundedLLMClient
from ricl_vnext.core.manifests import build_math_manifests
from ricl_vnext.core.runner import Action
from ricl_vnext.core.state import stable_hash
from ricl_vnext.directions.active_explore.metrics import compute_active_explore_metrics
from ricl_vnext.directions.active_explore.policies import run_active_explore_study
from ricl_vnext.directions.meta_control.metrics import compute_meta_control_metrics
from ricl_vnext.directions.meta_control.protocol import run_meta_control_study
from ricl_vnext.directions.recovery.metrics import compute_recovery_metrics
from ricl_vnext.directions.recovery.policies import run_recovery_study
from ricl_vnext.directions.sharing.audit import audit_direction_a_runs, render_ms_audit_markdown
from ricl_vnext.directions.sharing.metrics import compute_sharing_metrics
from ricl_vnext.directions.sharing.policies import run_sharing_study
from ricl_vnext.envs.math_adapter import MathPoolEnv
from ricl_vnext.envs.pyworkspace_adapter import PyWorkspaceEnv
from ricl_vnext.eval_isolated.code_evaluator import evaluate_code_workspace
from ricl_vnext.eval_isolated.math_evaluator import evaluate_math_output


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _load_tasks(kind: str, split: str, limit: int | None = None) -> tuple[list[dict[str, Any]], str]:
    man_file = REPO_ROOT / f"manifests/vnext/{kind}_splits.json"
    if not man_file.exists():
        raise FileNotFoundError(f"Manifest missing: {man_file}. Run manifest build first.")
    man = json.loads(man_file.read_text(encoding="utf-8"))
    items = man["splits"].get(split) or []
    if limit is not None:
        items = items[:limit]
    pub_dir = REPO_ROOT / f"data/vnext/public_tasks/{kind}"
    tasks: list[dict[str, Any]] = []
    for meta in items:
        safe_id = str(meta["task_id"]).replace("/", "_")
        fp = pub_dir / f"{safe_id}.json"
        if not fp.exists():
            raise FileNotFoundError(f"Missing public task file: {fp}")
        tasks.append(json.loads(fp.read_text(encoding="utf-8")))
    return tasks, str(man.get("manifest_hash", ""))


def _global_spent_totals(artifacts_root: Path) -> tuple[int, float]:
    calls = 0
    usd = 0.0
    if not artifacts_root.exists():
        return 0, 0.0
    for led in artifacts_root.glob("*/ledger.jsonl"):
        for line in led.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") == "llm":
                calls += 1
            if not r.get("usage_unknown"):
                usd += float(r.get("usd_cost") or 0.0)
    return calls, round(usd, 6)


def _find_latest_decision(artifacts_root: Path, study_id: str) -> tuple[Path | None, dict[str, Any] | None]:
    candidates = sorted(
        artifacts_root.glob(f"{study_id}_*/decision.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for p in candidates:
        dec = json.loads(p.read_text(encoding="utf-8"))
        return p.parent, dec
    return None, None


def cmd_preflight(args: argparse.Namespace) -> int:
    gcfg = _load_yaml(REPO_ROOT / args.config)
    math_man = REPO_ROOT / "manifests/vnext/math_splits.json"
    code_man = REPO_ROOT / "manifests/vnext/code_splits.json"
    if not math_man.exists():
        build_math_manifests(repo_root=REPO_ROOT, hist_data_root=Path("D:/project/RiCL_experiment"))
    m_obj = json.loads(math_man.read_text(encoding="utf-8"))
    c_obj = json.loads(code_man.read_text(encoding="utf-8")) if code_man.exists() else {}

    model_name = gcfg["model"]["name"]
    client = BoundedLLMClient(
        model=model_name,
        max_tokens=int(gcfg["model"]["max_tokens"]),
        reasoning_effort=str(gcfg["model"]["reasoning_effort"]),
    )
    avail_keys = client.available_key_names()
    spent_calls, spent_usd = _global_spent_totals(REPO_ROOT / gcfg["paths"]["artifacts_root"])
    out = {
        "status": "OK",
        "git_commit": _git_commit(),
        "model": model_name,
        "gateway": client.host,
        "available_key_count": len(avail_keys),
        "available_key_names": avail_keys,
        "math_manifest_hash": m_obj.get("manifest_hash"),
        "math_splits": {k: len(v) for k, v in m_obj.get("splits", {}).items()},
        "code_manifest_hash": c_obj.get("manifest_hash"),
        "code_splits": {k: len(v) for k, v in c_obj.get("splits", {}).items()},
        "global_spent_calls": spent_calls,
        "global_spent_usd": spent_usd,
        "global_caps": gcfg["budgets"]["global_total"],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    gcfg = _load_yaml(REPO_ROOT / "configs/vnext/global.yaml")
    run_id = "G0_smoke"
    run_dir = REPO_ROOT / gcfg["paths"]["artifacts_root"] / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    max_calls = min(int(args.max_calls), int(gcfg["budgets"]["G0"]["max_llm_calls"]))
    max_usd = float(gcfg["budgets"]["G0"]["max_usd"])
    ledger = BudgetLedger(
        BudgetLimits(max_llm_calls=max_calls, max_usd=max_usd),
        ledger_path=run_dir / "ledger.jsonl",
    )
    client = BoundedLLMClient(
        model=gcfg["model"]["name"],
        temperature=float(gcfg["model"]["temperature"]),
        top_p=float(gcfg["model"]["top_p"]),
        max_tokens=int(gcfg["model"]["max_tokens"]),
        reasoning_effort=str(gcfg["model"]["reasoning_effort"]),
    )

    math_tasks, m_hash = _load_tasks("math", "smoke", limit=2)
    code_tasks, c_hash = _load_tasks("code", "smoke", limit=2)
    hidden_math = REPO_ROOT / "data/vnext/hidden_eval/math"
    hidden_code = REPO_ROOT / "data/vnext/hidden_eval/code"

    smoke_results: list[dict[str, Any]] = []
    # 1. Math live smoke (Direction A)
    for t in math_tasks:
        env = MathPoolEnv(t, allow_python_tool=True)
        env.reset(t["task_id"], 42)
        resp = client.chat(
            [
                {"role": "system", "content": "Solve concisely and end with \\boxed{...}."},
                {"role": "user", "content": t["problem"]},
            ],
            ledger=ledger,
            run_id=run_id,
            study_id="G0",
            task_id=t["task_id"],
            arm="smoke_math",
            repeat=0,
            role="smoke_solver",
            call_prefix=f"{run_id}:math:{t['task_id']}",
            max_tokens=int(gcfg["model"]["max_tokens"]),
            seed=42,
        )
        ev = evaluate_math_output(
            task_id=t["task_id"],
            arm="smoke_math",
            repeat=0,
            output_text=resp.content,
            answer_key_dir=hidden_math,
        )
        smoke_results.append(
            {
                "env": "MathPoolEnv",
                "task_id": t["task_id"],
                "ok": resp.ok,
                "finish_reason": resp.finish_reason,
                "y_true": ev.y_true,
                "tokens": resp.total_tokens,
                "usd": resp.usd_cost,
                "latency_s": resp.latency_s,
            }
        )
        env.close()

    # 2. Code live smoke (Directions B/C/D)
    for t in code_tasks:
        env = PyWorkspaceEnv(t)
        try:
            env.reset(t["task_id"], 42)
            ckpt = env.checkpoint()
            b1 = env.fork(ckpt, "smoke_b1")
            b2 = env.fork(ckpt, "smoke_b2")
            try:
                assert b1.fingerprint() == ckpt.env_hash and b2.fingerprint() == ckpt.env_hash
                resp = client.chat(
                    [
                        {
                            "role": "system",
                            "content": "Write complete Python solution.py for the specification. Return ONLY ```python ... ```.",
                        },
                        {
                            "role": "user",
                            "content": f"{t['public_prompt']}\n\nStarter:\n{t['code_prompt']}\n\nPublic check:\n{t['public_check_src']}",
                        },
                    ],
                    ledger=ledger,
                    run_id=run_id,
                    study_id="G0",
                    task_id=t["task_id"],
                    arm="smoke_code",
                    repeat=0,
                    role="smoke_coder",
                    call_prefix=f"{run_id}:code:{t['task_id']}",
                    max_tokens=3072,
                    seed=42,
                )
                import re

                m = re.search(r"```python\s*\n(.*?)```", resp.content, flags=re.S)
                code = m.group(1) if m else resp.content
                b1.act(Action("write_file", {"path": "solution.py", "content": code}))
                pub = b1.act(Action("run_public_check"))
                ev = evaluate_code_workspace(
                    task_id=t["task_id"],
                    arm="smoke_code",
                    repeat=0,
                    workspace_dir=b1.workspace_dir,
                    hidden_eval_dir=hidden_code,
                )
                assert b2.fingerprint() == ckpt.env_hash  # verify zero cross-branch pollution
                smoke_results.append(
                    {
                        "env": "PyWorkspaceEnv",
                        "task_id": t["task_id"],
                        "ok": resp.ok,
                        "finish_reason": resp.finish_reason,
                        "y_env": 1 if pub.ok else 0,
                        "y_true": ev.y_true,
                        "tokens": resp.total_tokens,
                        "usd": resp.usd_cost,
                        "latency_s": resp.latency_s,
                    }
                )
            finally:
                b1.close()
                b2.close()
        finally:
            env.close()

    summary = ledger.summary()
    avg_tok = summary["total_tokens"] / max(1, summary["llm_calls"])
    avg_usd = summary["total_usd"] / max(1, summary["llm_calls"])
    budget_plan = {
        "schema_version": "ricl-vnext-budget-plan-v1",
        "model": gcfg["model"]["name"],
        "measured_avg_tokens_per_call": round(avg_tok, 1),
        "measured_avg_usd_per_call": round(avg_usd, 6),
        "projected_stage_costs_usd": {
            "MSA1_24tasks": round(avg_usd * (24 * 3 + 32 * 4 * 3), 4),
            "MSB1_24ckpts": round(avg_usd * (40 * 4 + 32 * 4 * 4.5), 4),
            "MSC1_24ckpts": round(avg_usd * (40 * 4 + 24 + 32 * 3 * 2.5), 4),
            "MSD1_26ckpts": round(avg_usd * (45 * 4 + 26 * 3 * 2 * 3.5), 4),
        },
        "caps": gcfg["budgets"],
    }
    (run_dir / "budget_plan.json").write_text(
        json.dumps(budget_plan, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (run_dir / "smoke_results.json").write_text(
        json.dumps({"results": smoke_results, "ledger": summary, "m_hash": m_hash, "c_hash": c_hash}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"smoke_results": smoke_results, "ledger": summary, "budget_plan": budget_plan}, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    gcfg = _load_yaml(REPO_ROOT / "configs/vnext/global.yaml")
    dcfg = _load_yaml(REPO_ROOT / args.config)
    study_id = args.study.upper()
    direction = args.direction.upper()
    artifacts_root = REPO_ROOT / gcfg["paths"]["artifacts_root"]

    # Enforce global budget cap before starting
    g_calls, g_usd = _global_spent_totals(artifacts_root)
    g_max_calls = int(gcfg["budgets"]["global_total"]["max_llm_calls"])
    g_max_usd = float(gcfg["budgets"]["global_total"]["max_usd"])
    if g_calls >= g_max_calls or g_usd >= g_max_usd:
        raise RuntimeError(f"BLOCKED/BUDGET: Global limit reached ({g_calls}/{g_max_calls}, ${g_usd:.2f}/${g_max_usd})")

    # Enforce prerequisite gate checks (never allow skipping data/gate locks)
    prereqs = {
        "MSA2": "MSA1",
        "MSA3": "MSA2",
        "MSB2": "MSB1",
        "MSB3": "MSB2",
        "MSC2": "MSC1",
        "MSC3": "MSC2",
        "MSD2": "MSD1",
        "MSD3": "MSD2",
    }
    prereq_hash = "none"
    prereq_dir = None
    if study_id in prereqs:
        p_id = prereqs[study_id]
        p_dir, p_dec = _find_latest_decision(artifacts_root, p_id)
        if p_dec is None:
            raise RuntimeError(f"Prerequisite {p_id} has not been analyzed/decided yet.")
        if p_dec.get("status") not in ("PASS",):
            raise RuntimeError(f"Gate lock: {p_id} status is {p_dec.get('status')}, cannot unlock {study_id}.")
        prereq_dir = p_dir
        prereq_hash = stable_hash(p_dec)

    run_id = args.run_id or f"{study_id}_run1"
    run_dir = artifacts_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    frozen_cfg_path = run_dir / "config_frozen.yaml"
    if frozen_cfg_path.exists():
        # Resume check: parameters must match frozen config
        prev_cfg = yaml.safe_load(frozen_cfg_path.read_text(encoding="utf-8"))
        if stable_hash(prev_cfg) != stable_hash(dcfg) and not args.resume:
            raise RuntimeError(f"Run {run_id} already exists with different config; pass new --run-id or --resume.")
    else:
        frozen_cfg_path.write_text(yaml.safe_dump(dcfg, sort_keys=False), encoding="utf-8")

    # Determine stage budget cap (bounded by remaining global headroom)
    if study_id.endswith("3"):
        stage_b = gcfg["budgets"]["MSx3_per_direction"]
    else:
        stage_b = gcfg["budgets"][f"{direction}_explore"]
    rem_g_calls = max(0, g_max_calls - g_calls)
    rem_g_usd = max(0.0, g_max_usd - g_usd)
    cap_calls = min(int(stage_b["max_llm_calls"]), rem_g_calls)
    cap_usd = min(float(stage_b["max_usd"]), rem_g_usd)

    ledger = BudgetLedger(
        BudgetLimits(max_llm_calls=cap_calls, max_usd=cap_usd),
        ledger_path=run_dir / "ledger.jsonl",
    )
    client = BoundedLLMClient(
        model=gcfg["model"]["name"],
        temperature=float(dcfg.get("temperature", gcfg["model"]["temperature"])),
        top_p=float(gcfg["model"]["top_p"]),
        max_tokens=int(dcfg.get("max_tokens", gcfg["model"]["max_tokens"])),
        reasoning_effort=str(gcfg["model"]["reasoning_effort"]),
        timeout_s=float(gcfg["model"]["timeout_s"]),
        socket_timeout_s=float(gcfg["model"]["socket_timeout_s"]),
        max_retries=int(gcfg["model"]["max_retries"]),
    )
    max_workers = int(gcfg.get("concurrency", {}).get("max_workers", 5))
    hidden_math = REPO_ROOT / gcfg["paths"]["hidden_eval_root"] / "math"
    hidden_code = REPO_ROOT / gcfg["paths"]["hidden_eval_root"] / "code"

    if direction == "A":
        scfg = dcfg.get(study_id.lower(), {})
        split = str(scfg.get("split", "pilot_dev"))
        limit = int(args.n_tasks or scfg.get("n_tasks_initial") or scfg.get("n_tasks") or 24)
        tasks, man_hash = _load_tasks("math", split, limit=limit)
        (run_dir / "manifest.json").write_text(
            json.dumps({"manifest_hash": man_hash, "split": split, "n_tasks": len(tasks), "prereq_decision_hash": prereq_hash}, indent=2),
            encoding="utf-8",
        )
        run_sharing_study(
            study_id=study_id,
            run_id=run_id,
            run_dir=run_dir,
            tasks=tasks,
            client=client,
            ledger=ledger,
            hidden_math_dir=hidden_math,
            cfg=dcfg,
            seed=42,
            max_workers=max_workers,
            split_name=split,
        )
    elif direction == "B":
        scfg = dcfg.get(study_id.lower(), {})
        split = str(scfg.get("split", "B_pilot_dev"))
        tasks, man_hash = _load_tasks("code", split, limit=args.n_tasks)
        (run_dir / "manifest.json").write_text(
            json.dumps({"manifest_hash": man_hash, "split": split, "n_tasks": len(tasks), "prereq_decision_hash": prereq_hash}, indent=2),
            encoding="utf-8",
        )
        # If MSB2, reuse MSB1 prefix checkpoints & ckpt store
        pilot_prefix = None
        if study_id == "MSB2" and prereq_dir is not None:
            pilot_prefix = prereq_dir / "prefix_checkpoints.jsonl"
            # Share checkpoints dir symlink/copy
            src_ck = prereq_dir / "checkpoints"
            dst_ck = run_dir / "checkpoints"
            if src_ck.exists() and not dst_ck.exists():
                import shutil

                shutil.copytree(src_ck, dst_ck)
        run_recovery_study(
            study_id=study_id,
            run_id=run_id,
            run_dir=run_dir,
            tasks=tasks,
            client=client,
            ledger=ledger,
            hidden_code_dir=hidden_code,
            cfg=dcfg,
            seed=42,
            max_workers=max_workers,
            split_name=split,
            pilot_prefix_path=pilot_prefix,
        )
    elif direction == "C":
        scfg = dcfg.get(study_id.lower(), {})
        split = str(scfg.get("split", "C_pilot_dev"))
        tasks, man_hash = _load_tasks("code", split, limit=args.n_tasks)
        (run_dir / "manifest.json").write_text(
            json.dumps({"manifest_hash": man_hash, "split": split, "n_tasks": len(tasks), "prereq_decision_hash": prereq_hash}, indent=2),
            encoding="utf-8",
        )
        pilot_pool = None
        if study_id == "MSC2" and prereq_dir is not None:
            pilot_pool = prereq_dir / "candidate_pools.jsonl"
            src_ck = prereq_dir / "checkpoints"
            dst_ck = run_dir / "checkpoints"
            if src_ck.exists() and not dst_ck.exists():
                import shutil

                shutil.copytree(src_ck, dst_ck)
        run_active_explore_study(
            study_id=study_id,
            run_id=run_id,
            run_dir=run_dir,
            tasks=tasks,
            client=client,
            ledger=ledger,
            hidden_code_dir=hidden_code,
            cfg=dcfg,
            seed=42,
            max_workers=max_workers,
            split_name=split,
            pilot_pool_path=pilot_pool,
        )
    elif direction == "D":
        scfg = dcfg.get(study_id.lower(), {})
        split = str(scfg.get("split", "D_pilot_dev"))
        tasks, man_hash = _load_tasks("code", split, limit=args.n_tasks)
        (run_dir / "manifest.json").write_text(
            json.dumps({"manifest_hash": man_hash, "split": split, "n_tasks": len(tasks), "prereq_decision_hash": prereq_hash}, indent=2),
            encoding="utf-8",
        )
        d1_dir, _ = _find_latest_decision(artifacts_root, "MSD1")
        run_meta_control_study(
            study_id=study_id,
            run_id=run_id,
            run_dir=run_dir,
            tasks=tasks,
            client=client,
            ledger=ledger,
            hidden_code_dir=hidden_code,
            cfg=dcfg,
            seed=42,
            max_workers=max_workers,
            split_name=split,
            msd1_run_dir=d1_dir,
        )
    else:
        raise ValueError(f"Unknown direction: {direction}")

    print(f"Completed {study_id} ({run_id}). Ledger summary: {json.dumps(ledger.summary())}")
    return cmd_analyze(argparse.Namespace(run_id=run_id, offline=True))


def cmd_analyze(args: argparse.Namespace) -> int:
    gcfg = _load_yaml(REPO_ROOT / "configs/vnext/global.yaml")
    run_dir = REPO_ROOT / gcfg["paths"]["artifacts_root"] / args.run_id
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    cfg = _load_yaml(run_dir / "config_frozen.yaml")
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    study_id = args.run_id.split("_", 1)[0].upper()
    direction = cfg["direction"].upper()
    c_hash = stable_hash(cfg)[:12]
    m_hash = str(man.get("manifest_hash", ""))[:12]
    git_sha = _git_commit()

    plots_dir = run_dir / "plots"
    if direction == "A":
        metrics, decision = compute_sharing_metrics(
            run_dir=run_dir, study_id=study_id, cfg=cfg, manifest_hash=m_hash, config_hash=c_hash, git_commit=git_sha
        )
        plot_paths = plot_direction_a(metrics, plots_dir)
        title = "Provenance-Aware Selective Sharing"
    elif direction == "B":
        metrics, decision = compute_recovery_metrics(
            run_dir=run_dir, study_id=study_id, cfg=cfg, manifest_hash=m_hash, config_hash=c_hash, git_commit=git_sha
        )
        plot_paths = plot_direction_b(metrics, plots_dir)
        title = "Recoverability-Aware Agentic Execution"
    elif direction == "C":
        metrics, decision = compute_active_explore_metrics(
            run_dir=run_dir, study_id=study_id, cfg=cfg, manifest_hash=m_hash, config_hash=c_hash, git_commit=git_sha
        )
        plot_paths = plot_direction_c(metrics, plots_dir)
        title = "Hypothesis-Discriminative Active Exploration"
    else:
        metrics, decision = compute_meta_control_metrics(
            run_dir=run_dir, study_id=study_id, cfg=cfg, manifest_hash=m_hash, config_hash=c_hash, git_commit=git_sha
        )
        plot_paths = plot_direction_d(metrics, plots_dir)
        title = "Self-Evolving Intervention Policies"

    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_study_report(
        study_id=study_id,
        title=title,
        run_dir=run_dir,
        metrics=metrics,
        decision=decision,
        plot_paths=plot_paths,
    )
    (run_dir / "REPORT.md").write_text(md, encoding="utf-8")
    print(json.dumps({"run_id": args.run_id, "study_id": study_id, "decision": decision, "costs": metrics["costs"]}, indent=2))
    return 0


def cmd_decide(args: argparse.Namespace) -> int:
    gcfg = _load_yaml(REPO_ROOT / "configs/vnext/global.yaml")
    artifacts_root = REPO_ROOT / gcfg["paths"]["artifacts_root"]
    reports_root = REPO_ROOT / gcfg["paths"]["reports_root"]
    reports_root.mkdir(parents=True, exist_ok=True)

    matrix: dict[str, dict[str, Any]] = {}
    for d, prefix in (("A", "MSA"), ("B", "MSB"), ("C", "MSC"), ("D", "MSD")):
        stages: dict[str, str] = {}
        total_usd = 0.0
        total_calls = 0
        total_tokens = 0
        dir_md_parts = [f"# {prefix} · Direction {d} Consolidated Motivation Study Report", ""]
        for s_num in ("1", "2", "3"):
            sid = f"{prefix}{s_num}"
            all_runs = sorted(
                artifacts_root.glob(f"{sid}_*/decision.json"),
                key=lambda p: p.stat().st_mtime,
            )
            if not all_runs:
                stages[sid] = "NOT_RUN"
            else:
                latest_dec = json.loads(all_runs[-1].read_text(encoding="utf-8"))
                stages[sid] = str(latest_dec.get("status", "UNKNOWN"))
                for p in all_runs:
                    rdir = p.parent
                    m = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
                    total_usd += float(m["costs"].get("total_usd") or 0.0)
                    total_calls += int(m["costs"].get("llm_calls") or 0)
                    total_tokens += int(m["costs"].get("total_tokens") or 0)
                    dir_md_parts.append((rdir / "REPORT.md").read_text(encoding="utf-8"))
                    dir_md_parts.append("---")
        if len(dir_md_parts) > 2:
            (reports_root / f"{prefix}_REPORT.md").write_text("\n\n".join(dir_md_parts), encoding="utf-8")
        matrix[d] = {
            "stages": stages,
            "total_calls": total_calls,
            "total_tokens": total_tokens,
            "total_usd": round(total_usd, 4),
        }

    g_calls, g_usd = _global_spent_totals(artifacts_root)
    matrix["_GLOBAL_TOTAL"] = {"total_calls": g_calls, "total_usd": round(g_usd, 4)}

    print(json.dumps(matrix, indent=2, ensure_ascii=False))
    return 0


def cmd_audit_a(args: argparse.Namespace) -> int:
    audit_data = audit_direction_a_runs(repo_root=REPO_ROOT)
    md = render_ms_audit_markdown(audit_data)

    out_report = REPO_ROOT / args.out_report
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(md, encoding="utf-8")

    out_json = REPO_ROOT / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(audit_data, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        json.dumps(
            {
                "report_path": str(out_report),
                "json_path": str(out_json),
                "verdict": audit_data["verdict"],
                "cumulative_budget": audit_data["cumulative_budget"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="RiCL vNext Motivation Study Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--config", default="configs/vnext/global.yaml")

    p_smk = sub.add_parser("smoke")
    p_smk.add_argument("--direction", default="all")
    p_smk.add_argument("--max-calls", type=int, default=100)

    p_run = sub.add_parser("run")
    p_run.add_argument("--direction", required=True, choices=["A", "B", "C", "D"])
    p_run.add_argument("--study", required=True)
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--n-tasks", type=int, default=None)
    p_run.add_argument("--resume", action="store_true")

    p_ana = sub.add_parser("analyze")
    p_ana.add_argument("--run-id", required=True)
    p_ana.add_argument("--offline", action="store_true")

    p_dec = sub.add_parser("decide")
    p_dec.add_argument("--all", action="store_true")
    p_dec.add_argument("--offline", action="store_true")

    p_aud = sub.add_parser("audit-a")
    p_aud.add_argument("--offline", action="store_true")
    p_aud.add_argument("--out-report", default="reports/vnext/MS_AUDIT_REPORT.md")
    p_aud.add_argument("--out-json", default="artifacts/vnext/MS_AUDIT_direction_a/audit_summary.json")

    args = parser.parse_args()
    if args.cmd == "preflight":
        return cmd_preflight(args)
    if args.cmd == "smoke":
        return cmd_smoke(args)
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "analyze":
        return cmd_analyze(args)
    if args.cmd == "decide":
        return cmd_decide(args)
    if args.cmd == "audit-a":
        return cmd_audit_a(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
