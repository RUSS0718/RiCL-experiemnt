"""Pool collection and Phase 1/2 baseline adapters (SC, CISC, RISC, TIR-SC, Resample, CARE-Scale)."""

from __future__ import annotations

import json
import threading
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ricl_experiment.baselines.cisc import (
    CISC_HUNDRED_PROMPT,
    build_math_cot_prompt,
    parse_verbal_confidence_hundred,
)
from ricl_experiment.baselines.executor import execute_stdout
from ricl_experiment.baselines.qwen_tir import _cluster_equivalent_answers, build_qwen_tir_prompt
from ricl_experiment.baselines.risc import RISC_VERIFY_PROMPT, parse_yes
from ricl_experiment.baselines.tora import _split_first_python_block, compose_cumulative_program
from ricl_experiment.care_study.care_metrics import compute_care_score
from ricl_experiment.care_study.care_scale import (
    _select_care_scale_fixed_prefix,
    _select_naive_early_stop_prefix,
)
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.care_study.pool_builder import _load_keyed_jsonl, normalize_care_answer
from ricl_experiment.evaluation.answer import extract_final_answer
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError
from ricl_experiment.motivation_v5.grading import is_answer_correct

from .clients import V06ModelClient


def collect_v06_traces(
    client: V06ModelClient,
    problems: Sequence[CareProblem],
    traces_path: Path,
    *,
    k: int = 4,
    max_workers: int = 8,
) -> dict[str, list[dict[str, Any]]]:
    """Collect K native 32k CoT traces per problem with atomic JSONL resume."""
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_keyed_jsonl(traces_path, lambda r: (r["problem_id"], int(r["sample_idx"])))
    todo = [
        (p, s_idx)
        for p in problems
        for s_idx in range(k)
        if not existing.get((p.problem_id, s_idx), {}).get("ok")
    ]
    if todo:
        lock = threading.Lock()
        done = sum(1 for v in existing.values() if v.get("ok"))
        total = len(problems) * k

        def _one(item: tuple[CareProblem, int]) -> dict[str, Any]:
            prob, s_idx = item
            prompt = build_math_cot_prompt(prob.problem)
            text, rec = client.complete([{"role": "user", "content": prompt}], role=f"cot_k{s_idx}", mode="think")
            is_trunc = bool(rec.ok and rec.finish_reason == "length")
            ans_raw = extract_final_answer(text if rec.ok and text and not is_trunc else None)
            ans = normalize_care_answer(ans_raw) if ans_raw else None
            is_err = (not rec.ok) or ((not is_trunc) and (ans is None))
            corr = bool(ans and is_answer_correct(prob.problem_id, ans, prob.reference_answer))
            return {
                "problem_id": prob.problem_id,
                "question_group_id": prob.question_group_id,
                "source": prob.source,
                "difficulty_tag": prob.difficulty_tag,
                "split": prob.split,
                "model": client.model,
                "sample_idx": s_idx,
                "prompt_tokens": int(rec.prompt_tokens),
                "reasoning_tokens": int(rec.reasoning_tokens),
                "output_tokens": int(rec.output_tokens),
                "total_tokens": int(rec.total_tokens),
                "finish_reason": rec.finish_reason,
                "is_length_truncated": is_trunc,
                "is_parse_or_exec_empty": is_err,
                "extracted_answer": ans,
                "correct": corr,
                "response_text": text,
                "latency_s": rec.latency_s,
                "key_env": rec.key_env,
                "ok": rec.ok,
                "error": rec.error,
            }

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_one, it): it for it in todo}
            for fut in as_completed(futs):
                try:
                    row = fut.result()
                except AllKeysExhaustedError as exc:
                    print(f"[v06-pool] halted on key exhaustion: {exc}", flush=True)
                    break
                if not row.get("ok"):
                    print(f"[v06-pool] SKIP {row['problem_id']} s={row['sample_idx']} err={row.get('error')}", flush=True)
                    continue
                existing[(row["problem_id"], int(row["sample_idx"]))] = row
                with lock:
                    done += 1
                    with traces_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if done % 10 == 0 or done == total:
                        print(
                            f"[v06-pool] {client.model} {done}/{total} {row['problem_id']} "
                            f"s={row['sample_idx']} fr={row['finish_reason']} out={row['output_tokens']} "
                            f"ans={row['extracted_answer']} ok={row['correct']}",
                            flush=True,
                        )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in problems:
        for s_idx in range(k):
            rec = existing.get((p.problem_id, s_idx))
            if rec:
                grouped[p.problem_id].append(rec)
    return dict(grouped)


def evaluate_sc_from_pool(
    problems: Sequence[CareProblem],
    pools: Mapping[str, list[dict[str, Any]]],
    *,
    k: int,
    condition: str,
) -> list[dict[str, Any]]:
    """Evaluate unweighted SC (or Resample) over the first `k` pool traces per problem."""
    rows: list[dict[str, Any]] = []
    for prob in problems:
        sub = pools.get(prob.problem_id, [])[:k]
        cs = compute_care_score(sub, lam=0.5)
        ans = cs["majority_answer"]
        corr = bool(ans and is_answer_correct(prob.problem_id, ans, prob.reference_answer))
        tot = sum(int(t.get("total_tokens") or 0) for t in sub)
        rows.append({
            "problem_id": prob.problem_id,
            "question_group_id": prob.question_group_id,
            "condition": condition,
            "final_answer": ans,
            "final_correct": corr,
            "final_confidence": float(cs["naive_score"]),
            "care_confidence": float(cs["care_conf"]),
            "total_tokens": tot,
        })
    return rows


def evaluate_budget_matched_resample(
    problems: Sequence[CareProblem],
    pools: Mapping[str, list[dict[str, Any]]],
    target_tokens_by_pid: Mapping[str, int],
    *,
    k0: int = 4,
    condition: str = "Resample_BudgetMatched",
) -> list[dict[str, Any]]:
    """Draw additional CoT traces beyond `k0` strictly within `target_tokens_by_pid` budget (no forced overshoot)."""
    rows: list[dict[str, Any]] = []
    for prob in problems:
        pool = pools.get(prob.problem_id, [])
        sub = list(pool[:k0])
        tok0 = sum(int(t.get("total_tokens") or 0) for t in sub)
        tok = tok0
        budget = int(target_tokens_by_pid.get(prob.problem_id, tok0))
        for tr in pool[k0:]:
            tr_tok = int(tr.get("total_tokens") or 0)
            if tok + tr_tok <= budget:
                sub.append(tr)
                tok += tr_tok
                if tok >= budget:
                    break
        cs = compute_care_score(sub, lam=0.5)
        ans = cs["majority_answer"]
        corr = bool(ans and is_answer_correct(prob.problem_id, ans, prob.reference_answer))
        rows.append({
            "problem_id": prob.problem_id,
            "question_group_id": prob.question_group_id,
            "condition": condition,
            "final_answer": ans,
            "final_correct": corr,
            "final_confidence": float(cs["naive_score"]),
            "care_confidence": float(cs["care_conf"]),
            "budget_target": budget,
            "extra_tokens": tok - tok0,
            "total_tokens": tok,
            "n_rollouts_used": len(sub),
        })
    return rows


def evaluate_care_scale_baselines(
    problems: Sequence[CareProblem],
    pools: Mapping[str, list[dict[str, Any]]],
    *,
    k0: int = 2,
    k_max: int = 8,
    tau_stop: float = 0.50,
) -> dict[str, list[dict[str, Any]]]:
    """Evaluate Naive-EarlyStop and CARE-Scale-Fixed over frozen `pools` without ground-truth confidence leakage."""
    naive_rows: list[dict[str, Any]] = []
    care_rows: list[dict[str, Any]] = []
    for prob in problems:
        pool = pools.get(prob.problem_id, [])
        if not pool:
            continue
        used_n = _select_naive_early_stop_prefix(pool, k_min=k0, k_max=min(k_max, len(pool)))
        cs_n = compute_care_score(used_n, lam=0.5)
        ans_n = cs_n["majority_answer"]
        ok_n = bool(ans_n and is_answer_correct(prob.problem_id, ans_n, prob.reference_answer))
        tok_n = sum(int(t.get("total_tokens") or 0) for t in used_n)

        used_c = _select_care_scale_fixed_prefix(pool, tau_stop=tau_stop, k_0=k0, k_max=min(k_max, len(pool)))
        cs_c = compute_care_score(used_c, lam=0.5)
        ans_c = cs_c["majority_answer"]
        ok_c = bool(ans_c and is_answer_correct(prob.problem_id, ans_c, prob.reference_answer))
        tok_c = sum(int(t.get("total_tokens") or 0) for t in used_c)

        naive_rows.append({
            "problem_id": prob.problem_id, "question_group_id": prob.question_group_id,
            "condition": "Naive-EarlyStop", "final_answer": ans_n,
            "final_correct": ok_n, "final_confidence": float(cs_n["naive_score"]),
            "total_tokens": tok_n, "n_rollouts_used": len(used_n),
        })
        care_rows.append({
            "problem_id": prob.problem_id, "question_group_id": prob.question_group_id,
            "condition": "CARE-Scale-Fixed", "final_answer": ans_c,
            "final_correct": ok_c, "final_confidence": float(cs_c["care_conf"]),
            "total_tokens": tok_c, "n_rollouts_used": len(used_c),
        })
    return {"Naive-EarlyStop": naive_rows, "CARE-Scale-Fixed": care_rows}


def run_cisc_on_pool(
    client: V06ModelClient,
    problems: Sequence[CareProblem],
    pools: Mapping[str, list[dict[str, Any]]],
    out_path: Path,
    *,
    k: int = 8,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    """Collect CISC 0-100 verbal confidence on existing pool traces and aggregate with native weights."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_keyed_jsonl(out_path, lambda r: (r["problem_id"], int(r["sample_idx"])))
    prob_map = {p.problem_id: p for p in problems}
    todo = [
        tr
        for p in problems
        for tr in pools.get(p.problem_id, [])[:k]
        if tr.get("extracted_answer")
        and tr.get("response_text")
        and not existing.get((p.problem_id, int(tr["sample_idx"])), {}).get("parsed_ok")
    ]
    if todo:
        lock = threading.Lock()

        def _one(tr: dict[str, Any]) -> dict[str, Any]:
            prob = prob_map[tr["problem_id"]]
            msgs = [
                {"role": "user", "content": build_math_cot_prompt(prob.problem)},
                {"role": "assistant", "content": str(tr["response_text"])},
                {"role": "user", "content": CISC_HUNDRED_PROMPT},
            ]
            txt, rec = client.complete(msgs, role=f"cisc_k{tr['sample_idx']}", mode="fast", max_tokens_override=1024)
            vc = parse_verbal_confidence_hundred(txt if rec.ok else None)
            return {
                "problem_id": tr["problem_id"],
                "sample_idx": int(tr["sample_idx"]),
                "verbal_conf": vc,
                "parsed_ok": vc is not None,
                "total_tokens": int(rec.total_tokens),
                "ok": rec.ok,
            }

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for fut in as_completed([ex.submit(_one, t) for t in todo]):
                rec = fut.result()
                existing[(rec["problem_id"], rec["sample_idx"])] = rec
                with lock:
                    with out_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    results: list[dict[str, Any]] = []
    for prob in problems:
        sub = pools.get(prob.problem_id, [])[:k]
        ws: list[float] = []
        aux_tok = 0
        for tr in sub:
            c_rec = existing.get((prob.problem_id, int(tr["sample_idx"])))
            if c_rec:
                aux_tok += int(c_rec.get("total_tokens") or 0)
            vc = c_rec.get("verbal_conf") if c_rec else None
            ws.append(float(vc) / 100.0 if isinstance(vc, (int, float)) else 0.5)
        cs = compute_care_score(sub, weights=ws, lam=0.5)
        ans = cs["majority_answer"]
        corr = bool(ans and is_answer_correct(prob.problem_id, ans, prob.reference_answer))
        tot = sum(int(t.get("total_tokens") or 0) for t in sub) + aux_tok
        results.append({
            "problem_id": prob.problem_id,
            "question_group_id": prob.question_group_id,
            "condition": "CISC",
            "final_answer": ans,
            "final_correct": corr,
            "final_confidence": float(cs["naive_score"]),
            "care_confidence": float(cs["care_conf"]),
            "total_tokens": tot,
        })
    return results


def run_risc_on_pool(
    verifier_client: V06ModelClient,
    problems: Sequence[CareProblem],
    pools: Mapping[str, list[dict[str, Any]]],
    out_path: Path,
    *,
    condition: str,
    k: int = 8,
    k_v: int = 4,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    """Run Self-RISC or Cross-RISC verifier scores per unique answer cluster using native scale."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_keyed_jsonl(out_path, lambda r: (r["problem_id"], r["canonical_answer"]))

    todo: list[tuple[CareProblem, str, str]] = []
    canon_maps: dict[str, dict[str, str]] = {}
    for prob in problems:
        sub = pools.get(prob.problem_id, [])[:k]
        norm_ans = [normalize_care_answer(t.get("extracted_answer")) for t in sub]
        _, cmap = _cluster_equivalent_answers(norm_ans)
        canon_maps[prob.problem_id] = cmap
        reps: dict[str, tuple[tuple[int, int], str]] = {}
        for idx, tr in enumerate(sub):
            ans = norm_ans[idx]
            if not isinstance(ans, str) or not ans.strip():
                continue
            can = cmap.get(ans.strip(), ans.strip())
            score = (0 if tr.get("is_length_truncated") else 1, len(str(tr.get("response_text") or "")))
            if can not in reps or score > reps[can][0]:
                reps[can] = (score, str(tr.get("response_text") or ""))
        for can, (_, rep_txt) in reps.items():
            if (prob.problem_id, can) not in existing and rep_txt.strip():
                todo.append((prob, can, rep_txt))

    if todo:
        lock = threading.Lock()

        def _one(item: tuple[CareProblem, str, str]) -> dict[str, Any]:
            prob, can, rep_txt = item
            prompt = RISC_VERIFY_PROMPT.format(
                question=prob.problem.strip(),
                reasoning=rep_txt.strip()[:12000],
                answer=can,
            )
            yes_cnt = 0
            no_cnt = 0
            tok = 0
            for v_idx in range(k_v):
                txt, rec = verifier_client.complete(
                    [{"role": "user", "content": prompt}],
                    role=f"risc_{condition}_v{v_idx}",
                    mode="fast",
                    temperature=0.5,
                    max_tokens_override=1024,
                )
                tok += int(rec.total_tokens)
                yn = parse_yes(txt if rec.ok else None)
                if yn is True:
                    yes_cnt += 1
                elif yn is False:
                    no_cnt += 1
            return {
                "problem_id": prob.problem_id,
                "canonical_answer": can,
                "yes_count": yes_cnt,
                "no_count": no_cnt,
                "p_yes": round(yes_cnt / max(1, k_v), 6),
                "total_tokens": tok,
            }

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for fut in as_completed([ex.submit(_one, it) for it in todo]):
                rec = fut.result()
                existing[(rec["problem_id"], rec["canonical_answer"])] = rec
                with lock:
                    with out_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    results: list[dict[str, Any]] = []
    for prob in problems:
        sub = pools.get(prob.problem_id, [])[:k]
        cmap = canon_maps[prob.problem_id]
        ws: list[float] = []
        seen_clusters: set[str] = set()
        aux_tok = 0
        for tr in sub:
            ans = normalize_care_answer(tr.get("extracted_answer"))
            if isinstance(ans, str) and ans.strip():
                can = cmap.get(ans.strip(), ans.strip())
                r_rec = existing.get((prob.problem_id, can))
                if r_rec and can not in seen_clusters:
                    aux_tok += int(r_rec.get("total_tokens") or 0)
                    seen_clusters.add(can)
                ws.append(float(r_rec.get("p_yes", 0.5)) if r_rec else 0.5)
            else:
                ws.append(1.0)
        cs = compute_care_score(sub, weights=ws, lam=0.5)
        ans = cs["majority_answer"]
        corr = bool(ans and is_answer_correct(prob.problem_id, ans, prob.reference_answer))
        tot = sum(int(t.get("total_tokens") or 0) for t in sub) + aux_tok
        results.append({
            "problem_id": prob.problem_id,
            "question_group_id": prob.question_group_id,
            "condition": condition,
            "final_answer": ans,
            "final_correct": corr,
            "final_confidence": float(cs["naive_score"]),
            "care_confidence": float(cs["care_conf"]),
            "total_tokens": tot,
        })
    return results


def run_tir_sc_baseline(
    client: V06ModelClient,
    problems: Sequence[CareProblem],
    out_path: Path,
    *,
    k: int = 8,
    max_func_call: int = 4,
    max_workers: int = 6,
) -> list[dict[str, Any]]:
    """Run multi-turn TIR-SC (Qwen2.5-Math / ToRA style) using V06ModelClient."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_keyed_jsonl(out_path, lambda r: (r["problem_id"],))
    todo = [p for p in problems if p.problem_id not in existing]
    if todo:
        lock = threading.Lock()

        def _one_rollout(prob: CareProblem, s_idx: int) -> tuple[str | None, int]:
            msgs: list[dict[str, str]] = [{"role": "user", "content": build_qwen_tir_prompt(prob.problem)}]
            history: list[tuple[str, bool]] = []
            tok = 0
            final_ans: str | None = None
            for turn in range(max_func_call + 1):
                txt, rec = client.complete(msgs, role=f"tir_k{s_idx}_t{turn}", mode="think", temperature=0.6)
                tok += int(rec.total_tokens)
                if not rec.ok:
                    break
                split = _split_first_python_block(txt)
                if split is not None:
                    truncated_txt, code = split
                    full_prog = compose_cumulative_program(history, code)
                    stdout_txt, report = execute_stdout(full_prog, timeout_s=8.0)
                    ok = report == "Done"
                    if not ok and full_prog != code:
                        stdout_s, report_s = execute_stdout(code, timeout_s=8.0)
                        if report_s == "Done":
                            stdout_txt, report, ok = stdout_s, report_s, True
                    history.append((code, ok))
                    obs = f"```output\n{stdout_txt if (ok and stdout_txt) else report}\n```"
                    msgs.append({"role": "assistant", "content": truncated_txt})
                    msgs.append({"role": "user", "content": obs})
                    continue
                final_ans = normalize_care_answer(extract_final_answer(txt))
                break
            return final_ans, tok

        def _one_prob(prob: CareProblem) -> dict[str, Any]:
            ans_list: list[str | None] = []
            tot = 0
            for s_idx in range(k):
                a, t = _one_rollout(prob, s_idx)
                ans_list.append(a)
                tot += t
            _, cmap = _cluster_equivalent_answers(ans_list)
            valid = [cmap.get(a.strip(), a.strip()) for a in ans_list if isinstance(a, str) and a.strip()]
            winner, cnt = Counter(valid).most_common(1)[0] if valid else (None, 0)
            corr = bool(winner and is_answer_correct(prob.problem_id, winner, prob.reference_answer))
            return {
                "problem_id": prob.problem_id,
                "question_group_id": prob.question_group_id,
                "condition": "TIR-SC",
                "final_answer": winner,
                "final_correct": corr,
                "final_confidence": round(cnt / max(1, k), 6),
                "total_tokens": tot,
            }

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for fut in as_completed([ex.submit(_one_prob, p) for p in todo]):
                rec = fut.result()
                existing[(rec["problem_id"],)] = rec
                with lock:
                    with out_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return [existing[(p.problem_id,)] for p in problems if (p.problem_id,) in existing]
