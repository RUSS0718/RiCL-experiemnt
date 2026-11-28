"""A5 Offline Same-Checkpoint Controlled Causal Replay (CCL-Consensus & CCL-Failure) + Pilot split."""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import urlsplit

import pandas as pd

from .datasets.manifest import normalize_problem, problem_fingerprint
from .evaluation.trustworthy import (
    TrustworthyItem,
    compute_risk_coverage_curve,
    compute_selective_metrics,
    paired_group_bootstrap_ci,
)
from .track1 import (
    CandidateProblem,
    _stable_hash,
    evaluate_output,
    format_boxed_answer,
    load_competition_candidates,
    load_problem_split,
)
from .track1_phase_c import _resolve_api_key, run_budget_matched_sc, run_phase_c


def _import_runtime(runtime_dir: Path) -> dict[str, Any]:
    del runtime_dir
    from .runtime.port import ModelPortFailure
    from .runtime.providers.track1 import Track1Provider
    from .runtime.track1 import (
        SOLVE_FORMAT,
        _answers_equivalent,
        _isolated_l2_review,
        _parse_review_payload,
        _parse_steps,
        _public_answer,
        _review_and_extract,
        _strip_thinking,
    )
    from .runtime.track1_budget import RunStop, SharedBudget
    from .runtime.track1_scheduler import Track1SharedState
    from .runtime.track1_verification import (
        CHECK_FORMAT,
        L1_EVIDENCE,
        L1_FALSIFIED,
        L1_PROVED,
        L1_UNCHECKABLE,
        L2_EVIDENCE,
        L2_ISOLATED_EVIDENCE,
        L1Result,
        Lemma,
        _auto_l1_check,
        check_assertion_tiered,
        is_transferable_fact,
        json_object,
        lemma_graph,
        prune_graph_with_candidates,
    )

    return {
        "Track1Provider": Track1Provider,
        "RunStop": RunStop,
        "ModelPortFailure": ModelPortFailure,
        "SharedBudget": SharedBudget,
        "Track1SharedState": Track1SharedState,
        "SOLVE_FORMAT": SOLVE_FORMAT,
        "CHECK_FORMAT": CHECK_FORMAT,
        "L1_EVIDENCE": L1_EVIDENCE,
        "L1_PROVED": L1_PROVED,
        "L1_FALSIFIED": L1_FALSIFIED,
        "L1_UNCHECKABLE": L1_UNCHECKABLE,
        "L2_EVIDENCE": L2_EVIDENCE,
        "L2_ISOLATED_EVIDENCE": L2_ISOLATED_EVIDENCE,
        "L1Result": L1Result,
        "Lemma": Lemma,
        "_answers_equivalent": _answers_equivalent,
        "_isolated_l2_review": _isolated_l2_review,
        "_parse_review_payload": _parse_review_payload,
        "_parse_steps": _parse_steps,
        "_public_answer": _public_answer,
        "_review_and_extract": _review_and_extract,
        "_strip_thinking": _strip_thinking,
        "_auto_l1_check": _auto_l1_check,
        "check_assertion_tiered": check_assertion_tiered,
        "is_transferable_fact": is_transferable_fact,
        "json_object": json_object,
        "lemma_graph": lemma_graph,
        "prune_graph_with_candidates": prune_graph_with_candidates,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_pilot_dev_split(
    repo_root: Path,
    output_dir: Path,
    *,
    omni_quota: int = 50,
    olympiad_quota: int = 30,
    e2e_count: int = 30,
    seed: str = "track3-pilot80-v1",
) -> dict[str, Any]:
    """Build disjoint 80-problem pilot set strictly preserving all 100 BeyondAIME problems for T7."""
    repo_root = repo_root.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    excluded_fps: set[str] = set()
    excluded_ids: set[str] = set()
    for hist_dir in (
        repo_root / "results/track2-frozen200/dataset",
        repo_root / "data/track1-dev30-v2",
        repo_root / "data/track1-dev30",
    ):
        if (hist_dir / "problems.jsonl").is_file():
            for p in load_problem_split(hist_dir):
                excluded_ids.add(p.problem_id)
                excluded_fps.add(problem_fingerprint(normalize_problem(p.problem)))

    ba_path = repo_root / "data/track1-sources/beyondaime.parquet"
    beyondaime_fps: set[str] = set()
    if ba_path.is_file():
        ba_df = pd.read_parquet(ba_path)
        for text in ba_df["problem"].tolist():
            beyondaime_fps.add(problem_fingerprint(normalize_problem(str(text))))
    all_forbidden_fps = excluded_fps | beyondaime_fps

    pools = load_competition_candidates(repo_root, math500_level=5, omnimath_min_difficulty=6.0)
    omni_cand = sorted(
        (
            p
            for p in pools["omni_math"]
            if p.problem_id not in excluded_ids
            and problem_fingerprint(normalize_problem(p.problem)) not in all_forbidden_fps
        ),
        key=lambda p: _stable_hash(seed, p.problem_id),
    )
    oly_cand = sorted(
        (
            p
            for p in pools["olympiadbench"]
            if p.problem_id not in excluded_ids
            and problem_fingerprint(normalize_problem(p.problem)) not in all_forbidden_fps
        ),
        key=lambda p: _stable_hash(seed, p.problem_id),
    )
    if len(omni_cand) < omni_quota or len(oly_cand) < olympiad_quota:
        raise RuntimeError(
            f"Insufficient disjoint pilot pool: omni={len(omni_cand)}<{omni_quota}, oly={len(oly_cand)}<{olympiad_quota}"
        )

    selected: list[CandidateProblem] = []
    seen_qgids: set[str] = set()
    for pool, quota in ((omni_cand, omni_quota), (oly_cand, olympiad_quota)):
        cnt = 0
        for p in pool:
            if p.question_group_id in seen_qgids:
                continue
            seen_qgids.add(p.question_group_id)
            selected.append(p)
            cnt += 1
            if cnt >= quota:
                break

    probs_path = output_dir / "problems.jsonl"
    ak_path = output_dir / "answer_key.jsonl"
    probs_path.write_text(
        "\n".join(json.dumps(p.public_dict(), ensure_ascii=False) for p in selected) + "\n",
        encoding="utf-8",
    )
    ak_path.write_text(
        "\n".join(json.dumps(p.answer_key_dict(), ensure_ascii=False) for p in selected) + "\n",
        encoding="utf-8",
    )

    e2e_omni_n = min(omni_quota, round(e2e_count * 2 / 3))
    e2e_oly_n = max(0, e2e_count - e2e_omni_n)
    omni_sel = [p for p in selected if p.source == "omni_math"][:e2e_omni_n]
    oly_sel = [p for p in selected if p.source == "olympiadbench"][:e2e_oly_n]
    e2e_ids = [p.problem_id for p in omni_sel + oly_sel]

    manifest = {
        "schema_version": "track3-pilot80-v1",
        "seed": seed,
        "n_problems": len(selected),
        "source_counts": dict(Counter(p.source for p in selected)),
        "excluded_historical_ids": len(excluded_ids),
        "reserved_beyondaime_fps": len(beyondaime_fps),
        "e2e30_problem_ids": e2e_ids,
        "problems_sha256": _sha256_file(probs_path),
        "answer_key_sha256": _sha256_file(ak_path),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _is_retryable_a5_error(marker: str) -> bool:
    """Retry cached A5 rows that stopped on transient provider/transport failures."""
    text = str(marker or "").strip()
    if text.startswith("error:"):
        text = text[len("error:"):].strip()
    if not text:
        return False
    if text.startswith("Provider") or text == "RunStop":
        return True
    return text.startswith((
        "RunStop:timeout",
        "RunStop:unknown_outcome",
        "RunStop:protocol_failed",
        "RunStop:unknown_usage",
        "RunStop:preflight_rejected",
    ))


def _format_a5_exc(exc: Exception) -> str:
    reason = getattr(exc, "reason", None)
    return f"{type(exc).__name__}:{reason}" if reason else f"{type(exc).__name__}: {exc}"


def _make_provider(rt: dict[str, Any], base_url: str, model: str, max_tokens: int, reasoning_effort: str) -> Any:
    api_key = _resolve_api_key(base_url)
    old_env = {k: os.environ.get(k) for k in ("BASE_URL", "MODEL", "API_KEY", "API_KEY_GUO")}
    os.environ["BASE_URL"] = base_url
    os.environ["MODEL"] = model
    os.environ["API_KEY"] = api_key
    if (urlsplit(base_url).hostname or "").lower() == "eo.aigcpro.org":
        os.environ["API_KEY_GUO"] = api_key
    try:
        return rt["Track1Provider"].from_environment(max_tokens, reasoning_effort)
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def harvest_checkpoints(
    runtime_dir: Path,
    dataset_dir: Path,
    output_dir: Path,
    *,
    base_url: str,
    model: str,
    max_tokens: int = 8192,
    reasoning_effort: str = "high",
    max_workers: int = 8,
    resume: bool = True,
    max_wall_seconds: float | None = None,
    target_consensus: int = 40,
    target_failure: int = 30,
) -> dict[str, Any]:
    """Harvest frozen Consensus (CBW + correct) and Failure checkpoints from 2 initial routes."""
    rt = _import_runtime(runtime_dir)
    provider = _make_provider(rt, base_url, model, max_tokens, reasoning_effort)
    problems = load_problem_split(dataset_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    deadline = (monotonic() + max_wall_seconds) if max_wall_seconds is not None else None

    def _harvest_one(prob: CandidateProblem) -> dict[str, Any]:
        ckpt_file = raw_dir / f"{prob.problem_id}.json"
        if resume and ckpt_file.is_file():
            cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
            if not _is_retryable_a5_error(cached.get("error", "")):
                return cached
        if deadline is not None and monotonic() >= deadline:
            return {"problem_id": prob.problem_id, "deferred": True}

        events: list[dict[str, Any]] = []
        harvest_token_limit = max(32768, max_tokens * 3)
        budget = rt["SharedBudget"](provider, harvest_token_limit, 6, Decimal("0.50"), events.append)
        row: dict[str, Any] = {
            "problem_id": prob.problem_id,
            "question_group_id": prob.question_group_id,
            "source": prob.source,
            "deferred": False,
        }
        try:
            rep1 = budget.complete("solve", f"Solve this contest problem.\n{rt['SOLVE_FORMAT']}\n\nProblem:\n{prob.problem}")
            clean1 = rt["_strip_thinking"](rep1.text)
            ans1 = None if rep1.finish_reason == "length" else rt["_public_answer"](clean1)
            steps1 = list(rt["_parse_steps"](clean1))
            c1_ok = bool(ans1 and evaluate_output(format_boxed_answer(ans1), prob.reference_answer)["status"] == "correct")

            rep2 = budget.complete(
                "solve",
                f"Solve this contest problem independently using a different, concise mathematical method.\n{rt['SOLVE_FORMAT']}\n\nProblem:\n{prob.problem}",
            )
            clean2 = rt["_strip_thinking"](rep2.text)
            ans2 = None if rep2.finish_reason == "length" else rt["_public_answer"](clean2)
            steps2 = list(rt["_parse_steps"](clean2))
            c2_ok = bool(ans2 and evaluate_output(format_boxed_answer(ans2), prob.reference_answer)["status"] == "correct")

            consensus = bool(ans1 and ans2 and rt["_answers_equivalent"](ans1, ans2))
            row.update({
                "r1_text": clean1,
                "r1_answer": ans1,
                "r1_correct": c1_ok,
                "r1_steps": steps1,
                "r2_text": clean2,
                "r2_answer": ans2,
                "r2_correct": c2_ok,
                "r2_steps": steps2,
                "consensus": consensus,
                "is_cbw": bool(consensus and not c1_ok),
                "prep_tokens_routes": budget.tokens,
            })

            if not consensus and not c1_ok and steps1:
                srs = rt["Track1SharedState"]()
                l1_tier_counts: dict[str, int] = {}
                post_error_l2_stats = {"candidates": 0, "admitted": 0}
                cand, ext, l1_cnt, l2_cnt = rt["_review_and_extract"](
                    prob.problem, clean1, rep1.finish_reason == "length", budget, srs, "R1",
                    enable_isolated_l2=True, use_dag=True,
                    l1_tier_counts=l1_tier_counts,
                    post_error_l2_stats=post_error_l2_stats,
                )
                row.update({
                    "r1_verdict": cand.verdict,
                    "r1_first_error": cand.first_error,
                    "r1_valid_prefix": cand.prefix,
                    "r1_error_constraint": cand.error_constraint,
                    "r1_graph_outcome": ext.outcome,
                    "r1_l1_cnt": l1_cnt,
                    "r1_l2_cnt": l2_cnt,
                    "r1_l1_tier_counts": l1_tier_counts,
                    "r1_post_error_l2_stats": post_error_l2_stats,
                    "r1_salvaged_pool": srs.active_pool(),
                    "r1_failed_constraints": list(srs.failed_constraints),
                    "r1_graph_nodes": [
                        {"id": n.id, "step": n.step, "claim": n.claim, "premises": list(n.premises),
                         "l1_tier": n.l1_tier, "global_scope": n.global_scope, "matches_source": n.matches_source}
                        for n in ext.nodes
                    ],
                    "prep_tokens_full": budget.tokens,
                })
        except (rt["RunStop"], rt["ModelPortFailure"], ValueError, KeyError, json.JSONDecodeError) as exc:
            row["error"] = _format_a5_exc(exc)
        ckpt_file.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return row

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_harvest_one, p) for p in problems]
        for fut in as_completed(futs):
            rows.append(fut.result())

    completed = [r for r in rows if not r.get("deferred") and "error" not in r]
    cbw = [r for r in completed if r.get("consensus") and r.get("is_cbw")]
    corr_cons = sorted(
        [r for r in completed if r.get("consensus") and not r.get("is_cbw")],
        key=lambda r: _stable_hash("cons", r["problem_id"]),
    )
    cons_selected = (cbw + corr_cons)[:target_consensus]

    failures = [
        r for r in completed
        if not r.get("consensus") and not r.get("r1_correct") and r.get("r1_verdict") == "fail" and int(r.get("r1_first_error") or 0) >= 1
    ]
    fail_selected = failures[:target_failure]

    (output_dir / "frozen_consensus.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cons_selected) + ("\n" if cons_selected else ""),
        encoding="utf-8",
    )
    (output_dir / "frozen_failure.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in fail_selected) + ("\n" if fail_selected else ""),
        encoding="utf-8",
    )
    summary = {
        "stage": "a5_harvest",
        "completed": len(completed),
        "deferred": sum(1 for r in rows if r.get("deferred")),
        "consensus_total": len([r for r in completed if r.get("consensus")]),
        "cbw_count": len(cbw),
        "frozen_consensus_count": len(cons_selected),
        "failure_candidates": len(failures),
        "frozen_failure_count": len(fail_selected),
    }
    (output_dir / "harvest_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _matched_random_prune_steps(steps: Sequence[str], valid_prefix: int, seed_key: str) -> list[str]:
    """Delete the same char/token budget as truncating post-error suffix, but randomly across steps."""
    if not steps or valid_prefix <= 0 or valid_prefix >= len(steps):
        return list(steps)
    target_keep_chars = sum(len(s) for s in steps[:valid_prefix])
    rng = random.Random(_stable_hash("T1-rand-prune", seed_key))
    indices = list(range(len(steps)))
    rng.shuffle(indices)
    kept_idx: list[int] = []
    cur_chars = 0
    for idx in indices:
        if cur_chars + len(steps[idx]) <= target_keep_chars or not kept_idx:
            kept_idx.append(idx)
            cur_chars += len(steps[idx])
    return [f"Step {i + 1}: {steps[i]}" for i in sorted(kept_idx)]


def run_ccl_consensus(
    runtime_dir: Path,
    dataset_dir: Path,
    checkpoints_path: Path,
    output_dir: Path,
    *,
    base_url: str,
    model: str,
    arms: Sequence[str] = ("C0", "C1", "C2", "C3"),
    repeats: int = 1,
    max_tokens: int = 8192,
    cont_token_limit: int = 16384,
    reasoning_effort: str = "high",
    max_workers: int = 8,
    resume: bool = True,
    max_wall_seconds: float | None = None,
) -> dict[str, Any]:
    """Run controlled CCL-Consensus replay across C0-C3 from identical frozen consensus checkpoints."""
    rt = _import_runtime(runtime_dir)
    provider = _make_provider(rt, base_url, model, max_tokens, reasoning_effort)
    probs = {p.problem_id: p for p in load_problem_split(dataset_dir)}
    ckpts = [json.loads(l) for l in checkpoints_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    deadline = (monotonic() + max_wall_seconds) if max_wall_seconds is not None else None
    lock = threading.Lock()

    def _run_arm(ckpt: dict[str, Any], arm: str, rep: int) -> dict[str, Any]:
        pid = ckpt["problem_id"]
        prob = probs[pid]
        ans0 = str(ckpt["r1_answer"])
        run_file = runs_dir / arm / f"{pid}__k{rep}.json"
        if resume and run_file.is_file():
            cached = json.loads(run_file.read_text(encoding="utf-8"))
            if not _is_retryable_a5_error(cached.get("outcome", "")):
                return cached
        if deadline is not None and monotonic() >= deadline:
            return {"problem_id": pid, "arm": arm, "rep": rep, "deferred": True}

        budget = rt["SharedBudget"](provider, cont_token_limit, 4, Decimal("0.50"), [].append)
        final_ans = ans0
        conf = 0.90
        outcome = "accepted"
        try:
            if arm == "C0":
                outcome = "c0_direct_accept"
            elif arm == "C1":
                rep_aud = budget.complete(
                    "review",
                    "Audit whether this shared solution contains any mathematical error. "
                    'JSON only: {"verdict":"pass|fail","error_reason":""}.\n\n'
                    f"Problem:\n{prob.problem}\n\nRoute 1:\n{ckpt['r1_text']}\n\nRoute 2:\n{ckpt['r2_text']}",
                )
                aud = rt["json_object"](rep_aud.text)
                if aud.get("verdict") == "fail" and budget.requests + 1 <= budget.request_limit:
                    conf = 0.45
                    rep_fix = budget.complete(
                        "solve",
                        f"Earlier consensus attempt had an error ({aud.get('error_reason', '')}). Re-solve carefully.\n{rt['SOLVE_FORMAT']}\n\nProblem:\n{prob.problem}",
                    )
                    new_ans = None if rep_fix.finish_reason == "length" else rt["_public_answer"](rt["_strip_thinking"](rep_fix.text))
                    if new_ans:
                        final_ans = new_ans
                    outcome = "c1_repaired"
                else:
                    outcome = "c1_passed"
            elif arm == "C2":
                rng = random.Random(_stable_hash(f"C2-k{rep}", pid))
                steps = list(ckpt.get("r1_steps") or [])
                pick = rng.choice(steps) if steps else ckpt["r1_text"][:400]
                rep_rnd = budget.complete(
                    "cf_verify",
                    "Check whether this randomly selected step is mathematically valid under the problem. "
                    'JSON only: {"verdict":"supported|soft_doubt|hard_contradiction","counterexample_check":null}.\n\n'
                    f"Problem:\n{prob.problem}\n\nSelected step:\n{pick}",
                )
                rj = rt["json_object"](rep_rnd.text)
                if rj.get("verdict") in ("soft_doubt", "hard_contradiction"):
                    conf = 0.55
                    if budget.requests + 1 <= budget.request_limit:
                        rep_fix = budget.complete(
                            "solve",
                            f"Re-derive carefully verifying step: {pick[:200]}\n{rt['SOLVE_FORMAT']}\n\nProblem:\n{prob.problem}",
                        )
                        new_ans = None if rep_fix.finish_reason == "length" else rt["_public_answer"](rt["_strip_thinking"](rep_fix.text))
                        if new_ans:
                            final_ans = new_ans
                    outcome = "c2_random_intervened"
                else:
                    outcome = "c2_supported"
            elif arm == "C3":
                from .runtime.track1 import RiclConfig, _counterfactual_consensus_check
                from .runtime.track1_scheduler import RouteState

                srs = rt["Track1SharedState"]()
                r1_cand = type("Cand", (), {"text": ckpt["r1_text"], "answer": ans0, "verdict": "unreviewed", "first_error": 0, "prefix": 0, "steps": tuple(ckpt.get("r1_steps") or ()), "l1": "uncheckable", "error_constraint": ""})()
                r2_cand = type("Cand", (), {"text": ckpt["r2_text"], "answer": ans0, "verdict": "unreviewed", "first_error": 0, "prefix": 0, "steps": tuple(ckpt.get("r2_steps") or ()), "l1": "uncheckable", "error_constraint": ""})()
                r1_s = RouteState("R1", "initial", r1_cand)
                r2_s = RouteState("R2", "scout", r2_cand)
                cf_out, cf_conf, _, _ = _counterfactual_consensus_check(
                    prob.problem, r1_s, r2_s, budget, srs, cfg=RiclConfig(), l1_tier_counts={},
                )
                conf = cf_conf
                outcome = f"c3_{cf_out}"
                if cf_out == "refuted" and budget.requests + 1 <= budget.request_limit:
                    reuse = srs.format_pool()
                    cons = "\n".join(f"- {c}" for c in srs.failed_constraints)
                    prompt = f"A shared assumption in prior attempts was disproved by counterexample. Re-solve cleanly.\n{reuse}\n{cons}\n{rt['SOLVE_FORMAT']}\n\nProblem:\n{prob.problem}"
                    rep_fix = budget.complete("solve", prompt)
                    new_ans = None if rep_fix.finish_reason == "length" else rt["_public_answer"](rt["_strip_thinking"](rep_fix.text))
                    if new_ans:
                        conf = 0.62 if new_ans != ans0 else 0.35
                        final_ans = new_ans
        except (rt["RunStop"], rt["ModelPortFailure"], ValueError, KeyError, json.JSONDecodeError) as exc:
            outcome = f"error:{_format_a5_exc(exc)}"

        ev = evaluate_output(format_boxed_answer(final_ans), prob.reference_answer)
        rec = {
            "problem_id": pid,
            "question_group_id": prob.question_group_id,
            "condition": arm,
            "arm": arm,
            "rep": rep,
            "initial_is_cbw": bool(ckpt.get("is_cbw")),
            "initial_correct": bool(ckpt.get("r1_correct")),
            "final_answer": final_ans,
            "correct": ev["status"] == "correct",
            "confidence": conf,
            "extra_tokens": budget.tokens,
            "prep_tokens_routes": int(ckpt.get("prep_tokens_routes") or 0),
            "outcome": outcome,
        }
        with lock:
            run_file.parent.mkdir(parents=True, exist_ok=True)
            run_file.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return rec

    tasks = [(c, a, k) for c in ckpts for a in arms for k in range(1, repeats + 1)]
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_run_arm, c, a, k) for c, a, k in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())

    done_rows = [r for r in rows if not r.get("deferred")]
    by_arm: dict[str, Any] = {}
    tw_by_arm: dict[str, list[TrustworthyItem]] = {}
    for arm in arms:
        sub = [r for r in done_rows if r["arm"] == arm]
        cbw_sub = [r for r in sub if r["initial_is_cbw"]]
        corr_sub = [r for r in sub if not r["initial_is_cbw"]]
        tw = [
            TrustworthyItem(f"{r['problem_id']}__k{r['rep']}", r["question_group_id"], arm, bool(r["final_answer"]), bool(r["correct"]), float(r["confidence"]), int(r["extra_tokens"]))
            for r in sub
        ]
        tw_by_arm[arm] = tw
        curve = compute_risk_coverage_curve(tw)
        full_m = compute_selective_metrics(tw, threshold=None)
        by_arm[arm] = {
            "n": len(sub),
            "accuracy": full_m["end_to_end_accuracy"],
            "cbw_n": len(cbw_sub),
            "cbw_corrected_rate": round(sum(1 for r in cbw_sub if r["correct"]) / max(1, len(cbw_sub)), 4),
            "correct_flip_wrong_rate": round(sum(1 for r in corr_sub if not r["correct"]) / max(1, len(corr_sub)), 4),
            "silent_error_rate": full_m["silent_error_rate"],
            "aurc": curve["aurc"],
            "mean_extra_tokens": round(sum(r["extra_tokens"] for r in sub) / max(1, len(sub)), 1),
        }

    contrasts: dict[str, Any] = {}
    for a, b in (("C1", "C0"), ("C3", "C1"), ("C3", "C2")):
        if a in tw_by_arm and b in tw_by_arm and tw_by_arm[a] and tw_by_arm[b]:
            contrasts[f"{a}_minus_{b}_acc"] = paired_group_bootstrap_ci(
                tw_by_arm[a], tw_by_arm[b], lambda s: float(compute_selective_metrics(s)["end_to_end_accuracy"]), seed=42,
            )
            contrasts[f"{a}_minus_{b}_aurc"] = paired_group_bootstrap_ci(
                tw_by_arm[a], tw_by_arm[b], lambda s: float(compute_risk_coverage_curve(s)["aurc"]), seed=42,
            )

    summary = {"stage": "ccl_consensus", "arms": by_arm, "contrasts": contrasts, "deferred": len(rows) - len(done_rows)}
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def run_ccl_failure(
    runtime_dir: Path,
    dataset_dir: Path,
    checkpoints_path: Path,
    output_dir: Path,
    *,
    base_url: str,
    model: str,
    arms: Sequence[str] = ("T1", "T2", "T3", "T5"),
    repeats: int = 1,
    max_tokens: int = 8192,
    cont_token_limit: int = 16384,
    reasoning_effort: str = "high",
    max_workers: int = 8,
    resume: bool = True,
    max_wall_seconds: float | None = None,
) -> dict[str, Any]:
    """Run controlled CCL-Failure replay across T0-T5 from identical frozen failure checkpoints."""
    rt = _import_runtime(runtime_dir)
    provider = _make_provider(rt, base_url, model, max_tokens, reasoning_effort)
    probs = {p.problem_id: p for p in load_problem_split(dataset_dir)}
    ckpts = [json.loads(l) for l in checkpoints_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    deadline = (monotonic() + max_wall_seconds) if max_wall_seconds is not None else None
    lock = threading.Lock()

    def _run_arm(ckpt: dict[str, Any], arm: str, rep: int) -> dict[str, Any]:
        pid = ckpt["problem_id"]
        prob = probs[pid]
        run_file = runs_dir / arm / f"{pid}__k{rep}.json"
        if resume and run_file.is_file():
            cached = json.loads(run_file.read_text(encoding="utf-8"))
            if not _is_retryable_a5_error(cached.get("error", "")):
                return cached
        if deadline is not None and monotonic() >= deadline:
            return {"problem_id": pid, "arm": arm, "rep": rep, "deferred": True}

        steps = list(ckpt.get("r1_steps") or [])
        prefix_n = int(ckpt.get("r1_valid_prefix") or 0)
        first_err = int(ckpt.get("r1_first_error") or 1)
        err_cons = str(ckpt.get("r1_error_constraint") or "")
        raw_pool = dict(ckpt.get("r1_salvaged_pool") or {})
        is_fact = rt["is_transferable_fact"]
        filtered_pool = {
            k: (cl, ev) for k, (cl, ev) in raw_pool.items()
            if ev == rt["L1_EVIDENCE"] or is_fact(str(cl))
        }
        constraints = list(ckpt.get("r1_failed_constraints") or [])
        pool_txt = "\n".join(f"[{k}] [{ev}] {cl}" for k, (cl, ev) in filtered_pool.items())
        cons_txt = "\n".join(f"- {c}" for c in constraints)
        concise_hint = "Keep intermediate steps concise without long repetitive trial loops, and end cleanly with Final answer: <value>."

        if arm == "T0":
            prefix_txt = "\n".join(f"Step {i}: {s}" for i, s in enumerate(steps[:prefix_n], 1))
            prompt = f"Continue repairing from Step {prefix_n} (Step {first_err} failed: {err_cons}).\n{prefix_txt}\n{concise_hint}\n{rt['SOLVE_FORMAT']}\n\nProblem:\n{prob.problem}"
        elif arm == "T1":
            kept_steps = _matched_random_prune_steps(steps, prefix_n, f"{pid}:{rep}")
            prompt = f"Re-derive cleanly using only these randomly retained steps ({err_cons}):\n" + "\n".join(kept_steps) + f"\n{concise_hint}\n{rt['SOLVE_FORMAT']}\n\nProblem:\n{prob.problem}"
        elif arm == "T2":
            prefix_txt = "\n".join(f"Step {i}: {s}" for i, s in enumerate(steps[:prefix_n], 1))
            pool_sec = f"\nRetained verified lemmas:\n{pool_txt}" if pool_txt else ""
            prompt = f"Re-derive locally from verified prefix (Steps 1–{prefix_n}). Error at Step {first_err}: {err_cons}.\n{prefix_txt}{pool_sec}\n{concise_hint}\n{rt['SOLVE_FORMAT']}\n\nProblem:\n{prob.problem}"
        elif arm == "T3":
            prompt = f"Start a mathematically distinct route from the problem's original assumptions.\n{concise_hint}\n{rt['SOLVE_FORMAT']}\n\nProblem:\n{prob.problem}"
        elif arm == "T4":
            # Flat candidate pool without DAG pruning or isolated L2 filtering
            flat = [n["claim"] for n in ckpt.get("r1_graph_nodes") or [] if n.get("global_scope")]
            flat_txt = "\n".join(f"- {c}" for c in flat[:5])
            prompt = f"Start a fresh route using prior candidate notes:\n{flat_txt}\n{cons_txt}\n{concise_hint}\n{rt['SOLVE_FORMAT']}\n\nProblem:\n{prob.problem}"
        elif arm == "T5":
            opt_block = (
                f"Optional verified facts (use ONLY if helpful for your new approach; do NOT copy Route 1's variable framing):\n{pool_txt}\n"
                if pool_txt
                else ""
            )
            cons_block = f"Failed-route constraints to avoid:\n{cons_txt}\n" if cons_txt else ""
            prompt = f"Start a mathematically distinct route from the problem's original assumptions.\n{opt_block}{cons_block}{concise_hint}\n{rt['SOLVE_FORMAT']}\n\nProblem:\n{prob.problem}"
        else:
            raise ValueError(f"Unknown CCL-Failure arm: {arm}")

        budget = rt["SharedBudget"](provider, cont_token_limit, 2, Decimal("0.50"), [].append)
        ans: str | None = None
        err_msg = ""
        try:
            rep_sol = budget.complete("solve", prompt, action=arm)
            ans = None if rep_sol.finish_reason == "length" else rt["_public_answer"](rt["_strip_thinking"](rep_sol.text))
        except (rt["RunStop"], rt["ModelPortFailure"], ValueError, KeyError, json.JSONDecodeError) as exc:
            err_msg = _format_a5_exc(exc)

        ev = evaluate_output(format_boxed_answer(ans), prob.reference_answer) if ans else {"status": "no_evaluable_output"}
        prep_tok = 0 if arm in ("T0", "T1", "T3") else int(ckpt.get("prep_tokens_full") or 0) - int(ckpt.get("prep_tokens_routes") or 0)
        rec = {
            "problem_id": pid,
            "question_group_id": prob.question_group_id,
            "condition": arm,
            "arm": arm,
            "rep": rep,
            "final_answer": ans,
            "correct": ev["status"] == "correct",
            "continuation_tokens": budget.tokens,
            "prep_tokens": max(0, prep_tok),
            "full_cost_tokens": int(ckpt.get("prep_tokens_routes") or 0) + max(0, prep_tok) + budget.tokens,
            "error": err_msg,
        }
        with lock:
            run_file.parent.mkdir(parents=True, exist_ok=True)
            run_file.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return rec

    tasks = [(c, a, k) for c in ckpts for a in arms for k in range(1, repeats + 1)]
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_run_arm, c, a, k) for c, a, k in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())

    done = [r for r in rows if not r.get("deferred")]
    by_arm: dict[str, Any] = {}
    tw_by_arm: dict[str, list[TrustworthyItem]] = {}
    for arm in arms:
        sub = [r for r in done if r["arm"] == arm]
        tw = [TrustworthyItem(f"{r['problem_id']}__k{r['rep']}", r["question_group_id"], arm, bool(r["final_answer"]), bool(r["correct"]), 1.0 if r["correct"] else 0.0, int(r["continuation_tokens"])) for r in sub]
        tw_by_arm[arm] = tw
        by_arm[arm] = {
            "n": len(sub),
            "correct": sum(1 for r in sub if r["correct"]),
            "recovery_rate": round(sum(1 for r in sub if r["correct"]) / max(1, len(sub)), 4),
            "mean_continuation_tokens": round(sum(r["continuation_tokens"] for r in sub) / max(1, len(sub)), 1),
            "mean_full_cost_tokens": round(sum(r["full_cost_tokens"] for r in sub) / max(1, len(sub)), 1),
        }

    ates: dict[str, Any] = {}
    for name, a, b in (("ATE_prune", "T2", "T1"), ("ATE_salvage", "T5", "T3"), ("ATE_structure", "T5", "T4")):
        if a in tw_by_arm and b in tw_by_arm and tw_by_arm[a] and tw_by_arm[b]:
            ates[name] = paired_group_bootstrap_ci(
                tw_by_arm[a], tw_by_arm[b], lambda s: float(compute_selective_metrics(s)["end_to_end_accuracy"]), seed=42,
            )

    summary = {"stage": "ccl_failure", "arms": by_arm, "ates": ates, "deferred": len(rows) - len(done)}
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def run_a5_colab_stage(
    *,
    runtime_dir: Path,
    dataset_dir: Path,
    output_dir: Path,
    base_url: str,
    model: str,
    stage: str,
    max_tokens: int = 16384,
    token_limit: int = 49152,
    request_limit: int = 8,
    reasoning_effort: str = "high",
    arms: Sequence[str] | None = None,
    repeats: int = 1,
    max_workers: int = 8,
    max_wall_seconds: float | None = 450.0,
) -> dict[str, Any]:
    """Unified stage dispatcher invoked by colab_vllm_runner.py for T5 Pilot or T6 Full A5."""
    harvest_dir = output_dir / "harvest"
    cont_limit = max(16384, max_tokens * 2)
    if stage == "harvest":
        return harvest_checkpoints(
            runtime_dir, dataset_dir, harvest_dir, base_url=base_url, model=model,
            max_tokens=max_tokens, reasoning_effort=reasoning_effort,
            max_workers=max_workers, max_wall_seconds=max_wall_seconds,
        )
    if stage == "ccl_consensus":
        return run_ccl_consensus(
            runtime_dir, dataset_dir, harvest_dir / "frozen_consensus.jsonl", output_dir / "ccl_consensus",
            base_url=base_url, model=model,
            arms=tuple(arms) if arms else ("C0", "C1", "C2", "C3"),
            repeats=repeats, max_tokens=max_tokens, cont_token_limit=cont_limit,
            reasoning_effort=reasoning_effort, max_workers=max_workers, max_wall_seconds=max_wall_seconds,
        )
    if stage == "ccl_failure":
        return run_ccl_failure(
            runtime_dir, dataset_dir, harvest_dir / "frozen_failure.jsonl", output_dir / "ccl_failure",
            base_url=base_url, model=model,
            arms=tuple(arms) if arms else ("T1", "T2", "T3", "T5"),
            repeats=repeats, max_tokens=max_tokens, cont_token_limit=cont_limit,
            reasoning_effort=reasoning_effort, max_workers=max_workers, max_wall_seconds=max_wall_seconds,
        )
    if stage in ("e2e_pilot", "e2e_budget_sc", "e2e_ricl"):
        manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
        e2e_ids = list(manifest["e2e30_problem_ids"])
        e2e_dir = output_dir / "e2e30"
        out: dict[str, Any] = {"stage": stage}
        if stage in ("e2e_pilot", "e2e_budget_sc"):
            bsc = run_budget_matched_sc(
                runtime_dir, dataset_dir, e2e_dir / "budget_sc", base_url=base_url, model=model,
                problem_ids=e2e_ids, max_tokens=max_tokens, token_limit=token_limit,
                reasoning_effort=reasoning_effort, max_workers=max_workers, max_wall_seconds=max_wall_seconds,
            )
            out["budget_sc"] = bsc
        if stage in ("e2e_pilot", "e2e_ricl"):
            pc = run_phase_c(
                runtime_dir, dataset_dir, None, e2e_dir / "ricl_compare", base_url=base_url, model=model,
                conditions=("RiCL_wo_DAG", "RiCL_v0.3"), problem_ids=e2e_ids,
                token_limit=token_limit, request_limit=request_limit, max_tokens=max_tokens,
                reasoning_effort=reasoning_effort, max_workers=max_workers, max_wall_seconds=max_wall_seconds,
            )
            out["ricl_compare"] = pc
        return out
    raise ValueError(f"Unsupported A5 stage: {stage}")
