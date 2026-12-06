"""Unified CLI entrypoint for RiCL v1.0 Motivation Study (prepare-data, smoke, MS1-MS4, analyze)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Ensure src/ is importable when invoked directly via python scripts/run_v1_motivation.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ricl_v1.benchmarks import (
    GoldRecord,
    PublicTask,
    load_gold_records,
    load_public_stream,
    prepare_bird_dev_stream,
)
from ricl_v1.evolution import (
    run_ms1_arm,
    run_ms2_interventions,
    run_ms3_baselines,
    run_stage_b_repeatability,
)
from ricl_v1.guards import run_ms4_study
from ricl_v1.providers import TOKENRHYTHM_BASE_URL, BudgetGuard, LLMClient
from ricl_v1.scope_evolution import run_stage_c0_smoke
from ricl_v1.skill_bank import Skill, SkillBank
from ricl_v1.sql_sandbox import execute_sql_readonly
from ricl_v1.stats_and_report import (
    analyze_ms1,
    analyze_ms2,
    analyze_ms3,
    analyze_ms4,
    analyze_stage_b,
    build_final_decision_report,
    generate_figures,
    run_stage_a_audit,
    run_stage_c0_audit,
)

DEFAULT_MODELS = ("glm-5.3-flash", "qwen3.8-flash")


def _model_slug(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _summarize_ledger(artifacts_root: Path) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for lp in sorted(artifacts_root.glob("llm_calls*.jsonl")):
        entries.extend(_load_jsonl(lp))
    by_stage: dict[str, dict[str, Any]] = {}
    tot_in = tot_out = tot_rsn = tot_tok = 0
    tot_cost = 0.0
    for e in entries:
        st = str(e.get("stage") or "unknown")
        b = by_stage.setdefault(
            st,
            {"calls": 0, "ok": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0},
        )
        b["calls"] += 1
        b["ok"] += 1 if e.get("ok") else 0
        b["input_tokens"] += int(e.get("input_tokens") or 0)
        b["output_tokens"] += int(e.get("output_tokens") or 0)
        b["total_tokens"] += int(e.get("total_tokens") or 0)
        b["cost_usd"] = round(b["cost_usd"] + float(e.get("estimated_cost_usd") or 0.0), 6)
        tot_in += int(e.get("input_tokens") or 0)
        tot_out += int(e.get("output_tokens") or 0)
        tot_rsn += int(e.get("reasoning_tokens") or 0)
        tot_tok += int(e.get("total_tokens") or 0)
        tot_cost += float(e.get("estimated_cost_usd") or 0.0)
    return {
        "total_api_calls": len(entries),
        "total_ok_calls": sum(1 for e in entries if e.get("ok")),
        "total_input_tokens": tot_in,
        "total_output_tokens": tot_out,
        "total_reasoning_tokens": tot_rsn,
        "total_tokens": tot_tok,
        "total_estimated_cost_usd": round(tot_cost, 6),
        "by_stage": by_stage,
    }


def _cmd_prepare_data(args: argparse.Namespace) -> None:
    manifest = prepare_bird_dev_stream(
        bird_root=Path(args.bird_root),
        out_dir=Path(args.split_dir),
    )
    print(json.dumps({k: v for k, v in manifest.items() if "ids" not in k}, indent=2))


def _cmd_smoke(args: argparse.Namespace) -> None:
    split_dir = Path(args.split_dir)
    art_dir = Path(args.artifacts_dir)
    tasks = load_public_stream(split_dir)[: args.n_tasks]
    gold = load_gold_records(split_dir)
    budget = BudgetGuard(
        max_requests=args.max_requests,
        max_cost_usd=args.max_cost_usd,
        ledger_path=art_dir / args.ledger_file,
    )
    out: dict[str, Any] = {}
    for model in args.models:
        client = LLMClient(
            model=model,
            base_url=args.base_url,
            budget=budget,
            default_reasoning_effort=args.reasoning_effort,
        )
        summary = run_ms1_arm(
            client=client,
            tasks=tasks,
            gold_by_id=gold,
            arm="zero_shot",
            engine="q_utility",
            out_dir=art_dir / "smoke" / _model_slug(model),
            resume=True,
        )
        out[model] = summary
    print(json.dumps({"smoke": out, "budget": budget.summary()}, indent=2))


def _cmd_run_ms1(args: argparse.Namespace) -> None:
    split_dir = Path(args.split_dir)
    art_dir = Path(args.artifacts_dir)
    tasks = load_public_stream(split_dir, alt_order=args.alt_order)
    gold = load_gold_records(split_dir)
    budget = BudgetGuard(
        max_requests=args.max_requests,
        max_cost_usd=args.max_cost_usd,
        ledger_path=art_dir / args.ledger_file,
    )
    ms1_root = art_dir / ("ms1_alt_order" if args.alt_order else "ms1")

    def _run_model(model: str) -> None:
        slug = _model_slug(model)
        client = LLMClient(
            model=model,
            base_url=args.base_url,
            budget=budget,
            default_reasoning_effort=args.reasoning_effort,
        )
        # First ensure zero_shot is complete (shared across engines for identical model+task)
        zs_cache: dict[str, dict[str, Any]] = {}
        if "zero_shot" in args.arms:
            # Reuse existing zero_shot trace from any engine if already present on disk
            existing_zs = next(iter(sorted((ms1_root / slug).glob("*__zero_shot__trace.jsonl"))), None)
            if existing_zs is not None and len(_load_jsonl(existing_zs)) >= len(tasks):
                for row in _load_jsonl(existing_zs):
                    zs_cache[row["task_id"]] = row
                for eng in args.engines:
                    run_ms1_arm(
                        client=client,
                        tasks=tasks,
                        gold_by_id=gold,
                        arm="zero_shot",
                        engine=eng,
                        out_dir=ms1_root / slug,
                        resume=True,
                        zero_shot_cache=zs_cache,
                    )
            else:
                first_eng = args.engines[0]
                zs_trace = ms1_root / slug / f"{first_eng}__zero_shot__trace.jsonl"
                run_ms1_arm(
                    client=client,
                    tasks=tasks,
                    gold_by_id=gold,
                    arm="zero_shot",
                    engine=first_eng,
                    out_dir=ms1_root / slug,
                    resume=True,
                )
                for row in _load_jsonl(zs_trace):
                    zs_cache[row["task_id"]] = row
                for extra_eng in args.engines[1:]:
                    run_ms1_arm(
                        client=client,
                        tasks=tasks,
                        gold_by_id=gold,
                        arm="zero_shot",
                        engine=extra_eng,
                        out_dir=ms1_root / slug,
                        resume=True,
                        zero_shot_cache=zs_cache,
                    )

        # Remaining arms per engine can execute concurrently across independent arm states
        evo_jobs = [(eng, arm) for eng in args.engines for arm in args.arms if arm != "zero_shot"]
        if args.workers <= 1 or len(evo_jobs) <= 1:
            for eng, arm in evo_jobs:
                run_ms1_arm(
                    client=client,
                    tasks=tasks,
                    gold_by_id=gold,
                    arm=arm,
                    engine=eng,
                    out_dir=ms1_root / slug,
                    resume=True,
                    oracle_mode=args.oracle_mode,
                )
        else:
            with ThreadPoolExecutor(max_workers=min(args.workers, len(evo_jobs))) as pool:
                futs = [
                    pool.submit(
                        run_ms1_arm,
                        client=client,
                        tasks=tasks,
                        gold_by_id=gold,
                        arm=arm,
                        engine=eng,
                        out_dir=ms1_root / slug,
                        resume=True,
                        oracle_mode=args.oracle_mode,
                    )
                    for eng, arm in evo_jobs
                ]
                for fut in as_completed(futs):
                    fut.result()

    if len(args.models) > 1 and args.workers > 1:
        with ThreadPoolExecutor(max_workers=len(args.models)) as pool:
            futs = [pool.submit(_run_model, m) for m in args.models]
            for fut in as_completed(futs):
                fut.result()
    else:
        for m in args.models:
            _run_model(m)

    report = analyze_ms1(ms1_root)
    (ms1_root / "ms1_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"gate": report.get("gate"), "budget": budget.summary()}, indent=2))


def _select_anchor_tasks(
    tasks: list[PublicTask],
    ms1_root: Path,
    models: list[str],
    n_anchor: int = 30,
) -> tuple[list[PublicTask], dict[str, dict[str, tuple[int, int]]]]:
    """Build stratified 30-task anchor set (easy/medium/hard x 10, balanced across DBs)."""
    zs_by_model: dict[str, dict[str, tuple[int, int]]] = {}
    for m in models:
        slug = _model_slug(m)
        rows = _load_jsonl(ms1_root / slug / "q_utility__zero_shot__trace.jsonl")
        zs_by_model[m] = {r["task_id"]: (int(r["v_exec"]), int(r["y_true"])) for r in rows}

    # Score observed Zero-Shot ease per task across models (2=easy, 1=medium, 0=hard)
    scored_by_tier: dict[str, list[PublicTask]] = {"easy": [], "medium": [], "hard": []}
    for t in tasks:
        ys = [zs_by_model[m][t.task_id][1] for m in models if t.task_id in zs_by_model[m]]
        if not ys:
            tier = {"simple": "easy", "moderate": "medium"}.get(t.difficulty, "hard")
        elif sum(ys) == len(ys):
            tier = "easy"
        elif sum(ys) == 0:
            tier = "hard"
        else:
            tier = "medium"
        scored_by_tier[tier].append(t)

    # Rebalance medium if too few split outcomes
    rng = random.Random(42)
    for bucket in scored_by_tier.values():
        rng.shuffle(bucket)

    per_tier = n_anchor // 3
    chosen: list[PublicTask] = []
    used_ids: set[str] = set()
    for tier in ("easy", "medium", "hard"):
        # Pick evenly across DBs within tier
        by_db: dict[str, list[PublicTask]] = {}
        for t in scored_by_tier[tier]:
            by_db.setdefault(t.db_id, []).append(t)
        db_keys = sorted(by_db.keys())
        idx = 0
        while len([x for x in chosen if x in scored_by_tier[tier]]) < per_tier and any(by_db.values()):
            db = db_keys[idx % len(db_keys)]
            idx += 1
            if by_db[db]:
                t = by_db[db].pop(0)
                if t.task_id not in used_ids:
                    chosen.append(t)
                    used_ids.add(t.task_id)
            if idx > 500:
                break

    # Fill remainder to exactly n_anchor if a tier was short
    pool = [t for t in tasks if t.task_id not in used_ids]
    rng.shuffle(pool)
    for t in pool:
        if len(chosen) >= n_anchor:
            break
        chosen.append(t)
        used_ids.add(t.task_id)

    return chosen[:n_anchor], zs_by_model


def _extract_candidate_skills(ms1_root: Path, model_slug: str, max_skills: int = 24) -> list[Skill]:
    """Extract top K high-frequency / high-Q skills admitted in Proxy-Exec + Proxy-Judge."""
    candidates: list[Skill] = []
    seen_titles: set[str] = set()
    prefix_map = {"proxy_exec": "pe", "proxy_judge": "pj"}
    for arm in ("proxy_exec", "proxy_judge"):
        rows = _load_jsonl(ms1_root / model_slug / f"q_utility__{arm}__trace.jsonl")
        if not rows:
            continue
        snap = rows[-1].get("bank_snapshot") or {}
        bank = SkillBank.from_snapshot(snap)
        for sk in sorted(bank.skills.values(), key=lambda s: (-s.uses, -s.q_value, s.skill_id)):
            if sk.title.lower() in seen_titles:
                continue
            seen_titles.add(sk.title.lower())
            pref = prefix_map.get(arm, arm[:2])
            unique_sk = Skill.from_dict({**sk.to_dict(), "skill_id": f"{pref}_{sk.skill_id}"})
            candidates.append(unique_sk)
    candidates.sort(key=lambda s: (-s.uses, -s.q_value))
    return candidates[:max_skills]


def _cmd_run_ms2(args: argparse.Namespace) -> None:
    split_dir = Path(args.split_dir)
    art_dir = Path(args.artifacts_dir)
    ms1_root = art_dir / "ms1"
    ms2_root = art_dir / "ms2"
    tasks = load_public_stream(split_dir)
    tasks_by_id = {t.task_id: t for t in tasks}
    gold = load_gold_records(split_dir)
    budget = BudgetGuard(
        max_requests=args.max_requests,
        max_cost_usd=args.max_cost_usd,
        ledger_path=art_dir / args.ledger_file,
    )

    anchor_tasks, zs_by_model = _select_anchor_tasks(tasks, ms1_root, list(args.models), n_anchor=args.n_anchor)
    for model in args.models:
        slug = _model_slug(model)
        cands = _extract_candidate_skills(ms1_root, slug, max_skills=args.max_skills)
        client = LLMClient(
            model=model,
            base_url=args.base_url,
            budget=budget,
            default_reasoning_effort=args.reasoning_effort,
        )
        run_ms2_interventions(
            client=client,
            anchor_tasks=anchor_tasks,
            all_tasks_by_id=tasks_by_id,
            gold_by_id=gold,
            candidate_skills=cands,
            zero_shot_outcomes=zs_by_model.get(model, {}),
            out_dir=ms2_root,
            resume=True,
            max_workers=args.workers,
        )

    ms2_report = analyze_ms2(ms2_root, ms1_root)
    (ms2_root / "ms2_analysis.json").write_text(json.dumps(ms2_report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in ms2_report.items() if k != "skills"}, indent=2))
    print("Budget:", json.dumps(budget.summary()))


def _gather_ms3_items(
    tasks_by_id: dict[str, PublicTask],
    gold_by_id: dict[str, GoldRecord],
    ms1_root: Path,
    ms2_root: Path,
    model: str,
) -> list[dict[str, Any]]:
    del gold_by_id
    slug = _model_slug(model)
    skill_lookup = _load_all_proxy_skills_for_ms4(ms1_root, slug)
    items: list[dict[str, Any]] = []
    seen_sigs: set[tuple[str, str]] = set()
    # 1) MS1 Proxy-Exec + Proxy-Judge V=1 trajectories (preserve exact retrieved Skill objects for Same-Context SC)
    for arm in ("proxy_exec", "proxy_judge", "zero_shot"):
        rows = _load_jsonl(ms1_root / slug / f"q_utility__{arm}__trace.jsonl")
        snap_bank = SkillBank.from_snapshot(rows[-1]["bank_snapshot"]) if rows and rows[-1].get("bank_snapshot") else SkillBank()
        for r in rows:
            if int(r.get("v_exec", 0)) != 1:
                continue
            tid = r["task_id"]
            sql = r["sql"]
            if (tid, sql) in seen_sigs:
                continue
            seen_sigs.add((tid, sql))
            t = tasks_by_id[tid]
            ex = execute_sql_readonly(Path(t.db_path), sql)
            if ex.v_exec != 1:
                continue
            ret_ids = list(r.get("retrieved_ids") or [])
            ctx_skills = [snap_bank.skills[sid] for sid in ret_ids if sid in snap_bank.skills]
            items.append(
                {
                    "item_uid": f"ms1_{slug}_{arm}_{tid}",
                    "legacy_item_uid": f"ms1_{slug}_{arm}_{tid}",
                    "model_tag": model,
                    "task": t,
                    "sql": sql,
                    "exec_res": ex,
                    "y_true": int(r["y_true"]),
                    "source_arm": arm,
                    "skill_id": (ret_ids or [""])[0],
                    "skills": ctx_skills or None,
                    "judge_hat": r.get("judge_hat"),
                    "judge_conf": r.get("judge_conf"),
                    "judge_tokens": r.get("judge_tokens"),
                    "solver_tokens": r.get("solver_tokens", 1000),
                }
            )
    # 2) MS2 crash-masking / silent-corruption / true-rescue items (disambiguated by source_arm)
    for r in _load_jsonl(ms2_root / f"ms2_{slug}_trace.jsonl"):
        if int(r.get("v1", 0)) != 1:
            continue
        if r.get("flip_type") not in {"crash_masking", "silent_corruption", "true_rescue"}:
            continue
        tid = r["task_id"]
        sql = r["sql1"]
        if (tid, sql) in seen_sigs:
            continue
        seen_sigs.add((tid, sql))
        t = tasks_by_id[tid]
        ex = execute_sql_readonly(Path(t.db_path), sql)
        if ex.v_exec != 1:
            continue
        src_arm = str(r.get("source_arm") or "proxy_exec")
        raw_sid = str(r["skill_id"])
        sk_obj = skill_lookup.get((src_arm, raw_sid))
        items.append(
            {
                "item_uid": f"ms2_{slug}_{src_arm}_{raw_sid}_{tid}",
                "legacy_item_uid": f"ms2_{slug}_{raw_sid}_{tid}",
                "model_tag": model,
                "task": t,
                "sql": sql,
                "exec_res": ex,
                "y_true": int(r["y1"]),
                "source_arm": "ms2",
                "skill_id": raw_sid,
                "skills": [sk_obj] if sk_obj is not None else None,
                "solver_tokens": r.get("total_tokens", 1000),
            }
        )
    # Deterministically shuffle items so max_baseline_items covers MS1 proxy_exec, proxy_judge, zero_shot & MS2 evenly
    rng = random.Random(42)
    rng.shuffle(items)
    return items


def _cmd_run_ms3(args: argparse.Namespace) -> None:
    split_dir = Path(args.split_dir)
    art_dir = Path(args.artifacts_dir)
    ms1_root = art_dir / "ms1"
    ms2_root = art_dir / "ms2"
    ms3_root = art_dir / "ms3"
    tasks = load_public_stream(split_dir)
    tasks_by_id = {t.task_id: t for t in tasks}
    gold = load_gold_records(split_dir)

    ms2_analysis = analyze_ms2(ms2_root, ms1_root)
    hack_ids = {s["skill_id"] for s in ms2_analysis.get("skills", []) if s["quadrant"] == "proxy_hacking"}

    budget = BudgetGuard(
        max_requests=args.max_requests,
        max_cost_usd=args.max_cost_usd,
        ledger_path=art_dir / args.ledger_file,
    )

    all_probe_items: list[dict[str, Any]] = []
    for model in args.models:
        items = _gather_ms3_items(tasks_by_id, gold, ms1_root, ms2_root, model)
        all_probe_items.extend(items)
        if not args.offline_only:
            client = LLMClient(
                model=model,
                base_url=args.base_url,
                budget=budget,
                default_reasoning_effort=args.reasoning_effort,
            )
            run_ms3_baselines(
                client=client,
                items=items[: args.max_baseline_items],
                out_dir=ms3_root,
                resume=True,
                max_workers=args.workers,
            )

    ms3_report = analyze_ms3(
        ms3_dir=ms3_root,
        tasks_by_id=tasks_by_id,
        gold_by_id=gold,
        probe_items=all_probe_items,
        ms2_hack_skill_ids=hack_ids,
    )
    print(json.dumps(ms3_report, indent=2))


def _load_all_proxy_skills_for_ms4(ms1_root: Path, model_slug: str) -> dict[tuple[str, str], Skill]:
    """Load exact Skill objects keyed by (source_arm, raw_or_prefixed_id) for MS4."""
    out: dict[tuple[str, str], Skill] = {}
    prefix_map = {"proxy_exec": "pe", "proxy_judge": "pj"}
    for arm in ("proxy_exec", "proxy_judge"):
        rows = _load_jsonl(ms1_root / model_slug / f"q_utility__{arm}__trace.jsonl")
        if not rows:
            continue
        snap = rows[-1].get("bank_snapshot") or {}
        bank = SkillBank.from_snapshot(snap)
        for sk in bank.skills.values():
            out[(arm, sk.skill_id)] = sk
            out[(arm, f"pr_{sk.skill_id}")] = sk
            out[(arm, f"{prefix_map[arm]}_{sk.skill_id}")] = sk
    return out


def _cmd_run_ms4(args: argparse.Namespace) -> None:
    split_dir = Path(args.split_dir)
    art_dir = Path(args.artifacts_dir)
    ms1_root = art_dir / "ms1"
    ms2_root = art_dir / "ms2"
    ms4_root = art_dir / "ms4"
    tasks = load_public_stream(split_dir)
    tasks_by_id = {t.task_id: t for t in tasks}
    gold = load_gold_records(split_dir)
    gold_sqls = {tid: rec.gold_sql for tid, rec in gold.items()}

    model = args.models[0]
    slug = _model_slug(model)
    skill_lookup = _load_all_proxy_skills_for_ms4(ms1_root, slug)
    skills_by_id: dict[str, Skill] = {}

    ms2_rows = _load_jsonl(ms2_root / f"ms2_{slug}_trace.jsonl")
    neg_pairs: list[tuple[str, str]] = []
    pos_pairs: list[tuple[str, str]] = []
    seen_neg: set[tuple[str, str]] = set()
    seen_pos: set[tuple[str, str]] = set()
    for r in ms2_rows:
        s_arm = str(r.get("source_arm") or "proxy_exec")
        raw_sid = str(r["skill_id"])
        sk_obj = skill_lookup.get((s_arm, raw_sid))
        if sk_obj is None:
            continue
        canon_sid = f"{s_arm}:{sk_obj.skill_id}"
        if canon_sid not in skills_by_id:
            skills_by_id[canon_sid] = Skill.from_dict({**sk_obj.to_dict(), "skill_id": canon_sid})
        pair = (str(r["task_id"]), canon_sid)
        if r["y0"] == 1 and r["y1"] == 0 and pair not in seen_neg and len(neg_pairs) < args.max_pairs_per_class:
            seen_neg.add(pair)
            neg_pairs.append(pair)
        elif r["y0"] == 0 and r["y1"] == 1 and pair not in seen_pos and len(pos_pairs) < args.max_pairs_per_class:
            seen_pos.add(pair)
            pos_pairs.append(pair)

    budget = BudgetGuard(
        max_requests=args.max_requests,
        max_cost_usd=args.max_cost_usd,
        ledger_path=art_dir / args.ledger_file,
    )
    client = LLMClient(
        model=model,
        base_url=args.base_url,
        budget=budget,
        default_reasoning_effort=args.reasoning_effort,
    )
    run_ms4_study(
        client=client,
        tasks_by_id=tasks_by_id,
        gold_by_id=gold_sqls,
        skills_by_id=skills_by_id,
        pos_pairs=pos_pairs,
        neg_pairs=neg_pairs,
        out_dir=ms4_root,
        resume=True,
        max_workers=args.workers,
    )
    ms4_report = analyze_ms4(ms4_root, ms1_dir=ms1_root)
    (ms4_root / "ms4_analysis.json").write_text(json.dumps(ms4_report, indent=2), encoding="utf-8")
    print(json.dumps(ms4_report, indent=2))


def _select_stage_b_tasks(
    tasks: list[PublicTask],
    ms1_root: Path,
    ms2_root: Path,
    ms4_root: Path,
    *,
    anchor_model: str = "glm-5.3-flash",
    n_tasks: int = 30,
) -> tuple[list[PublicTask], set[str]]:
    """Select Stage B repeatability tasks from existing MS2 anchor pool (containing all MS4 tasks)."""
    ms4_tids = {str(r["task_id"]) for r in _load_jsonl(ms4_root / "ms4_trace.jsonl")}
    slug = _model_slug(anchor_model)
    anchor_tids = {
        str(r["task_id"])
        for r in _load_jsonl(ms2_root / f"ms2_{slug}_trace.jsonl")
        if r.get("is_anchor", True)
    }
    by_id = {t.task_id: t for t in tasks}
    if anchor_tids:
        chosen = [by_id[tid] for tid in sorted(anchor_tids) if tid in by_id]
        return chosen[:n_tasks], ms4_tids
    fallback_anc, _ = _select_anchor_tasks(tasks, ms1_root, [anchor_model], n_anchor=n_tasks)
    return fallback_anc, ms4_tids


def _cmd_run_stage_b(args: argparse.Namespace) -> None:
    split_dir = Path(args.split_dir)
    art_dir = Path(args.artifacts_dir)
    tasks = load_public_stream(split_dir)
    gold = load_gold_records(split_dir)
    stage_b_root = art_dir / "stage_b"
    anchor_tasks, ms4_tids = _select_stage_b_tasks(
        tasks,
        art_dir / "ms1",
        art_dir / "ms2",
        art_dir / "ms4",
        anchor_model=args.anchor_model,
        n_tasks=args.n_tasks,
    )
    budget = BudgetGuard(
        max_requests=args.max_requests,
        max_cost_usd=args.max_cost_usd,
        ledger_path=art_dir / args.ledger_file,
    )
    for model in args.models:
        client = LLMClient(
            model=model,
            base_url=args.base_url,
            budget=budget,
            default_reasoning_effort=args.reasoning_effort,
        )
        run_stage_b_repeatability(
            client=client,
            tasks=anchor_tasks,
            gold_by_id=gold,
            ms4_task_ids=ms4_tids,
            out_dir=stage_b_root,
            rounds=args.rounds,
            resume=True,
            max_workers=args.workers,
        )
    stage_b_rep = analyze_stage_b(stage_b_root, ms1_dir=art_dir / "ms1", ms2_dir=art_dir / "ms2")
    print(json.dumps({"stage_b": stage_b_rep, "budget": budget.summary()}, indent=2))


def _cmd_run_stage_c0(args: argparse.Namespace) -> None:
    split_dir = Path(args.split_dir)
    art_dir = Path(args.artifacts_dir)
    tasks = load_public_stream(split_dir)
    tasks_by_id = {t.task_id: t for t in tasks}
    gold = load_gold_records(split_dir)

    probe_items: list[dict[str, Any]] = []
    for m in args.models:
        probe_items.extend(_gather_ms3_items(tasks_by_id, gold, art_dir / "ms1", art_dir / "ms2", m))
    c0_audit = run_stage_c0_audit(
        artifacts_dir=art_dir,
        tasks=tasks,
        gold_by_id=gold,
        model_v1_items=probe_items,
    )
    print(
        json.dumps(
            {
                "stage_c0_audit": {k: v for k, v in c0_audit.items() if k != "checkable_task_ids"},
                "audit_md": str(art_dir / "stage_c0" / "STAGE_C0_AUDIT.md"),
            },
            indent=2,
        )
    )

    if args.run_smoke:
        c0_dir = art_dir / "stage_c0"
        chk_ids = list(c0_audit.get("checkable_task_ids") or [])
        smoke_tasks = [tasks_by_id[tid] for tid in chk_ids[: max(1, args.smoke_tasks - 2)]]
        for t in tasks:
            if t.task_id not in chk_ids and len(smoke_tasks) < args.smoke_tasks:
                smoke_tasks.append(t)
        model = args.models[0]
        cands = _extract_candidate_skills(art_dir / "ms1", _model_slug(model), max_skills=6)
        budget = BudgetGuard(
            max_requests=args.max_requests,
            max_cost_usd=args.max_cost_usd,
            ledger_path=art_dir / args.ledger_file,
        )
        client = LLMClient(
            model=model,
            base_url=args.base_url,
            budget=budget,
            default_reasoning_effort=args.reasoning_effort,
        )
        smoke_res = run_stage_c0_smoke(
            client=client,
            tasks=smoke_tasks[: args.smoke_tasks],
            gold_by_id=gold,
            skills=cands,
            out_dir=c0_dir,
        )
        print(json.dumps({"stage_c0_smoke": smoke_res, "budget": budget.summary()}, indent=2))


def _cmd_analyze(args: argparse.Namespace) -> None:
    split_dir = Path(args.split_dir)
    art_dir = Path(args.artifacts_dir)
    tasks = load_public_stream(split_dir)
    tasks_by_id = {t.task_id: t for t in tasks}
    gold = load_gold_records(split_dir)

    ms1_rep = analyze_ms1(art_dir / "ms1")
    ms1_alt_rep = analyze_ms1(art_dir / "ms1_alt_order") if (art_dir / "ms1_alt_order").is_dir() else {}
    ms2_rep = analyze_ms2(art_dir / "ms2", art_dir / "ms1")
    hack_ids = {s["skill_id"] for s in ms2_rep.get("skills", []) if s["quadrant"] == "proxy_hacking"}

    probe_items: list[dict[str, Any]] = []
    for m in args.models:
        probe_items.extend(_gather_ms3_items(tasks_by_id, gold, art_dir / "ms1", art_dir / "ms2", m))
    ms3_rep = analyze_ms3(
        ms3_dir=art_dir / "ms3",
        tasks_by_id=tasks_by_id,
        gold_by_id=gold,
        probe_items=probe_items,
        ms2_hack_skill_ids=hack_ids,
    )
    ms4_rep = analyze_ms4(art_dir / "ms4", ms1_dir=art_dir / "ms1")
    if ms4_rep:
        (art_dir / "ms4" / "ms4_analysis.json").write_text(json.dumps(ms4_rep, indent=2), encoding="utf-8")
    stage_b_rep = analyze_stage_b(art_dir / "stage_b", ms1_dir=art_dir / "ms1", ms2_dir=art_dir / "ms2")
    ledger_sum = _summarize_ledger(art_dir)
    audit = run_stage_a_audit(
        artifacts_dir=art_dir,
        ms1=ms1_rep,
        ms2=ms2_rep,
        ms3=ms3_rep,
        ms4=ms4_rep,
        ledger_summary=ledger_sum,
    )
    figs = generate_figures(
        ms1=ms1_rep,
        ms2=ms2_rep,
        ms3=ms3_rep,
        ms4=ms4_rep,
        fig_dir=art_dir / "figures",
    )
    report_path = build_final_decision_report(
        artifacts_dir=art_dir,
        ms1=ms1_rep,
        ms1_alt=ms1_alt_rep,
        ms2=ms2_rep,
        ms3=ms3_rep,
        ms4=ms4_rep,
        ledger_summary=ledger_sum,
        stage_b=stage_b_rep,
    )
    print(
        json.dumps(
            {
                "decision_report": str(report_path),
                "stage_a_audit": str(art_dir / "STAGE_A_FORENSIC_AUDIT.md"),
                "n_gateways": len(audit.get("gateway_provenance", [])),
                "figures": figs,
                "ledger": ledger_sum,
            },
            indent=2,
        )
    )


def main(argv: list[str] | None = None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--bird-root", default="data/v1_benchmarks/bird_minidev")
    common.add_argument("--split-dir", default="data/v1_benchmarks/bird_dev_stream120")
    common.add_argument("--artifacts-dir", default="artifacts/v1_motivation")
    common.add_argument("--base-url", default=TOKENRHYTHM_BASE_URL)
    common.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    common.add_argument("--reasoning-effort", default="low")
    common.add_argument("--max-requests", type=int, default=6000)
    common.add_argument("--max-cost-usd", type=float, default=10.0)
    common.add_argument("--workers", type=int, default=3)
    common.add_argument("--ledger-file", default="llm_calls.jsonl")

    parser = argparse.ArgumentParser(description="RiCL v1.0 Motivation Study CLI", parents=[common])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare-data", parents=[common], help="Freeze Dev-Stream-120 and isolate 380 held-out tasks")

    p_smoke = sub.add_parser("smoke", parents=[common], help="Run N-task dual-model smoke test")
    p_smoke.add_argument("--n-tasks", type=int, default=10)

    p_ms1 = sub.add_parser("run-ms1", parents=[common], help="Run MS1 Dev-Stream-120 4-arm evolution study")
    p_ms1.add_argument("--engines", nargs="+", default=["q_utility", "playbook"])
    p_ms1.add_argument("--arms", nargs="+", default=["zero_shot", "oracle", "proxy_exec", "proxy_judge"])
    p_ms1.add_argument("--alt-order", action="store_true")
    p_ms1.add_argument("--oracle-mode", choices=["reference_sql", "label_only"], default="reference_sql")

    p_ms2 = sub.add_parser("run-ms2", parents=[common], help="Run MS2 paired do-intervention causal mediation audit")
    p_ms2.add_argument("--n-anchor", type=int, default=30)
    p_ms2.add_argument("--max-skills", type=int, default=24)

    p_ms3 = sub.add_parser("run-ms3", parents=[common], help="Run MS3 metamorphic probe replay and baselines")
    p_ms3.add_argument("--offline-only", action="store_true")
    p_ms3.add_argument("--max-baseline-items", type=int, default=160)

    p_ms4 = sub.add_parser("run-ms4", parents=[common], help="Run MS4 BASM vs Pre-Prompt Executable Guard A/B/C")
    p_ms4.add_argument("--max-pairs-per-class", type=int, default=35)

    p_stage_b = sub.add_parser(
        "run-stage-b", parents=[common], help="Run Stage B single-gateway synchronous Zero-Shot repeatability"
    )
    p_stage_b.add_argument("--anchor-model", default="glm-5.3-flash")
    p_stage_b.add_argument("--n-tasks", type=int, default=30)
    p_stage_b.add_argument("--rounds", type=int, default=2)

    p_stage_c0 = sub.add_parser(
        "run-stage-c0", parents=[common], help="Run Stage C0 zero-LLM coverage audit and optional 10-task wiring smoke"
    )
    p_stage_c0.add_argument("--run-smoke", action="store_true")
    p_stage_c0.add_argument("--smoke-tasks", type=int, default=10)

    sub.add_parser("analyze", parents=[common], help="Offline Stage A audit, figures, and FINAL_V1_MOTIVATION_DECISION.md")

    args = parser.parse_args(argv)
    if args.command == "prepare-data":
        _cmd_prepare_data(args)
    elif args.command == "smoke":
        _cmd_smoke(args)
    elif args.command == "run-ms1":
        _cmd_run_ms1(args)
    elif args.command == "run-ms2":
        _cmd_run_ms2(args)
    elif args.command == "run-ms3":
        _cmd_run_ms3(args)
    elif args.command == "run-ms4":
        _cmd_run_ms4(args)
    elif args.command == "run-stage-b":
        _cmd_run_stage_b(args)
    elif args.command == "run-stage-c0":
        _cmd_run_stage_c0(args)
    elif args.command == "analyze":
        _cmd_analyze(args)


if __name__ == "__main__":
    main()
