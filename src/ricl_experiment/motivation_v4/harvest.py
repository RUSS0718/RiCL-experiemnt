"""Phase 0 frozen initial candidate harvester and three-state stratifier."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .client import JiyuanGLMClient
from .dataset import (
    MathProblem,
    are_answers_equivalent,
    grade_output,
    is_correct_decision,
    load_disjoint_dev_pool,
)

SOLVE_PROMPT_TEMPLATE = (
    "Solve the following mathematics competition problem carefully and rigorously. "
    "Show your complete step-by-step reasoning, verify edge cases, and put your final "
    "exact answer inside \\boxed{{...}} at the very end.\n\n"
    "Problem:\n{problem}\n"
)


def _solve_one_candidate(
    client: JiyuanGLMClient,
    problem: MathProblem,
    route_idx: int,
    max_tokens: int,
    effort: str,
) -> dict[str, Any]:
    prompt = SOLVE_PROMPT_TEMPLATE.format(problem=problem.problem)
    text, reasoning_text, rec = client.complete_with_reasoning(
        prompt,
        role=f"harvest_r{route_idx}",
        max_output_tokens=max_tokens,
        reasoning_effort=effort,
    )
    decision = grade_output(text if rec.ok else None, problem.reference_answer)
    truncated = rec.finish_reason == "length" or not text.strip()
    reasoning_trace = reasoning_text[:12000] if (truncated or not text.strip()) else ""
    return {
        "route": f"R{route_idx}",
        "text": text,
        "reasoning_trace": reasoning_trace,
        "extracted_answer": decision.extracted_answer,
        "normalized_answer": decision.normalized_answer,
        "status": decision.status.value,
        "correct": is_correct_decision(decision),
        "reason": decision.reason or "",
        "truncated": truncated,
        "usage": rec.to_dict(),
    }


def classify_pair_state(r1: dict[str, Any], r2: dict[str, Any]) -> tuple[str, str]:
    """Classify (R1, R2) into CC, WC, or SF (SF-Disagree / SF-Deadlock)."""
    a1 = r1.get("extracted_answer")
    a2 = r2.get("extracted_answer")
    c1 = bool(r1.get("correct"))
    c2 = bool(r2.get("correct"))
    has_consensus = bool(a1 and a2 and are_answers_equivalent(a1, a2))
    if has_consensus and c1 and c2:
        return "CC", "CC"
    if has_consensus and not c1 and not c2:
        return "WC", "WC"
    if r1.get("truncated") or r2.get("truncated") or not a1 or not a2:
        return "SF", "SF-Deadlock"
    return "SF", "SF-Disagree"


def _load_existing_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                records[str(row["problem_id"])] = row
    return records


def _append_jsonl_locked(path: Path, lock: threading.Lock, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def harvest_problem(
    client: JiyuanGLMClient,
    prob: MathProblem,
    *,
    max_tokens: int = 16384,
    effort: str = "low",
) -> dict[str, Any]:
    """Generate K=2 independent frozen initial trajectories concurrently for one problem."""
    with ThreadPoolExecutor(max_workers=2) as pair_ex:
        f1 = pair_ex.submit(_solve_one_candidate, client, prob, 1, max_tokens, effort)
        f2 = pair_ex.submit(_solve_one_candidate, client, prob, 2, max_tokens, effort)
        r1 = f1.result()
        r2 = f2.result()
    state, substate = classify_pair_state(r1, r2)
    return {
        "problem_id": prob.problem_id,
        "source": prob.source,
        "difficulty_tag": prob.difficulty_tag,
        "question_group_id": prob.question_group_id,
        "domain": prob.domain,
        "pool": prob.pool,
        "problem": prob.problem,
        "reference_answer": prob.reference_answer,
        "state": state,
        "substate": substate,
        "r1": r1,
        "r2": r2,
    }


def run_smoke_harvest(
    client: JiyuanGLMClient,
    out_dir: Path,
    *,
    n_problems: int = 5,
    max_tokens: int = 16384,
    effort: str = "low",
) -> list[dict[str, Any]]:
    """Run a difficulty-stratified 5-problem smoke harvest."""
    all_pool = [p for p in load_disjoint_dev_pool() if p.pool == "pilot50_hard"]
    indices = [0, 12, 24, 36, 48] if len(all_pool) >= 49 and n_problems == 5 else list(range(min(n_problems, len(all_pool))))
    pool = [all_pool[i] for i in indices]
    smoke_path = out_dir / "smoke_harvest.jsonl"
    existing = _load_existing_jsonl(smoke_path)
    lock = threading.Lock()
    results: list[dict[str, Any]] = []
    todo = [p for p in pool if p.problem_id not in existing]
    if todo:
        with ThreadPoolExecutor(max_workers=min(5, len(todo))) as ex:
            futs = {ex.submit(harvest_problem, client, p, max_tokens=max_tokens, effort=effort): p for p in todo}
            for fut in as_completed(futs):
                rec = fut.result()
                existing[rec["problem_id"]] = rec
                _append_jsonl_locked(smoke_path, lock, rec)
    for p in pool:
        results.append(existing[p.problem_id])
    return results


def select_stratified_50(
    records: list[dict[str, Any]],
    *,
    target_cc: int = 15,
    target_wc: int = 15,
    target_sf: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select stratified N=50 (or maximal available up to 50) deterministically."""
    cc = [r for r in records if r["state"] == "CC"]
    wc = [r for r in records if r["state"] == "WC"]
    sf_dis = [r for r in records if r["substate"] == "SF-Disagree"]
    sf_dead = [r for r in records if r["substate"] == "SF-Deadlock"]

    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    def _take(items: list[dict[str, Any]], k: int) -> None:
        for item in items:
            if len([x for x in selected if x["problem_id"] == item["problem_id"]]) > 0:
                continue
            if k <= 0:
                break
            selected.append(item)
            used_ids.add(item["problem_id"])
            k -= 1

    _take(wc, target_wc)
    # Balance SF-Disagree and SF-Deadlock cleanly (up to half each, topping up if one is short).
    half_sf = target_sf // 2
    _take(sf_dis, half_sf)
    _take(sf_dead, target_sf - half_sf)
    sf_interleaved: list[dict[str, Any]] = sf_dis + sf_dead
    rem_sf = target_sf - sum(1 for r in selected if r["state"] == "SF")
    if rem_sf > 0:
        _take([r for r in sf_interleaved if r["problem_id"] not in used_ids], rem_sf)
    _take(cc, target_cc)

    # Top up remaining slots up to 50 prioritizing WC -> SF -> CC.
    if len(selected) < 50:
        for bucket in (wc, sf_interleaved, cc):
            for item in bucket:
                if len(selected) >= 50:
                    break
                if item["problem_id"] not in used_ids:
                    selected.append(item)
                    used_ids.add(item["problem_id"])

    counts = {
        "total": len(selected),
        "CC": sum(1 for r in selected if r["state"] == "CC"),
        "WC": sum(1 for r in selected if r["state"] == "WC"),
        "SF": sum(1 for r in selected if r["state"] == "SF"),
        "SF-Disagree": sum(1 for r in selected if r["substate"] == "SF-Disagree"),
        "SF-Deadlock": sum(1 for r in selected if r["substate"] == "SF-Deadlock"),
    }
    return selected, counts


def run_harvest_phase0(
    client: JiyuanGLMClient,
    out_dir: Path,
    *,
    max_tokens: int = 16384,
    max_workers: int = 4,
    target_wc: int = 15,
    target_sf: int = 20,
) -> dict[str, Any]:
    """Harvest pilot50-hard, top up from pilot80_disjoint if WC/SF insufficient, and freeze 50."""
    pool = load_disjoint_dev_pool()
    pool_path = out_dir / "harvest_pool.jsonl"
    existing = _load_existing_jsonl(pool_path)
    lock = threading.Lock()

    pilot50 = [p for p in pool if p.pool == "pilot50_hard"]
    pilot80_extra = [p for p in pool if p.pool == "pilot80_disjoint"]

    def _run_batch(items: list[MathProblem]) -> None:
        todo = [p for p in items if p.problem_id not in existing]
        if not todo:
            return
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(harvest_problem, client, p, max_tokens=max_tokens): p for p in todo}
            for fut in as_completed(futs):
                rec = fut.result()
                existing[rec["problem_id"]] = rec
                _append_jsonl_locked(pool_path, lock, rec)

    _run_batch(pilot50)
    ordered_recs = [existing[p.problem_id] for p in pilot50 if p.problem_id in existing]
    wc_count = sum(1 for r in ordered_recs if r["state"] == "WC")
    cc_count = sum(1 for r in ordered_recs if r["state"] == "CC")
    sf_dis_count = sum(1 for r in ordered_recs if r["substate"] == "SF-Disagree")

    # Top up sequentially in chunks of 15 from pilot80_disjoint if WC < 12 or CC < 12 or SF-Disagree < 8.
    idx = 0
    while (wc_count < 12 or cc_count < 12 or sf_dis_count < 8) and idx < len(pilot80_extra):
        chunk = pilot80_extra[idx : idx + 15]
        idx += 15
        _run_batch(chunk)
        ordered_recs = [existing[p.problem_id] for p in pool if p.problem_id in existing]
        wc_count = sum(1 for r in ordered_recs if r["state"] == "WC")
        cc_count = sum(1 for r in ordered_recs if r["state"] == "CC")
        sf_dis_count = sum(1 for r in ordered_recs if r["substate"] == "SF-Disagree")

    all_harvested = [existing[p.problem_id] for p in pool if p.problem_id in existing]
    frozen_50, frozen_counts = select_stratified_50(
        all_harvested, target_cc=15, target_wc=target_wc, target_sf=target_sf
    )

    frozen_path = out_dir / "frozen_dev50.jsonl"
    with frozen_path.open("w", encoding="utf-8") as fh:
        for row in frozen_50:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    natural_counts = {
        "harvested_total": len(all_harvested),
        "CC": sum(1 for r in all_harvested if r["state"] == "CC"),
        "WC": sum(1 for r in all_harvested if r["state"] == "WC"),
        "SF": sum(1 for r in all_harvested if r["state"] == "SF"),
        "SF-Disagree": sum(1 for r in all_harvested if r["substate"] == "SF-Disagree"),
        "SF-Deadlock": sum(1 for r in all_harvested if r["substate"] == "SF-Deadlock"),
        "r1_truncations": sum(1 for r in all_harvested if r["r1"]["truncated"]),
        "r2_truncations": sum(1 for r in all_harvested if r["r2"]["truncated"]),
    }
    summary = {
        "model": client.model,
        "max_tokens": max_tokens,
        "natural_distribution": natural_counts,
        "frozen_50_counts": frozen_counts,
        "exhausted_keys": client.exhausted_keys,
    }
    (out_dir / "harvest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
