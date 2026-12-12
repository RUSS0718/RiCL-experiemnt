"""Stage B modular framework: Budgeted 2A arms B0-B5, full token ledger, and cross-family blind check."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ricl_experiment.baselines.cisc import build_math_cot_prompt
from ricl_experiment.baselines.qwen_tir import _cluster_equivalent_answers
from ricl_experiment.care_study.care_metrics import compute_care_score
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.care_study.pool_builder import normalize_care_answer
from ricl_experiment.evaluation.answer import extract_final_answer
from ricl_experiment.motivation_v5.grading import is_answer_correct

from .core import (
    VERDICT_REFUTED,
    VERDICT_UNKNOWN,
    VERDICT_VERIFIED,
    CompletionPort,
    V06Config,
    _run_blind_checker,
    _run_script_with_fix,
    parse_three_valued_verdict,
    sanitize_witness_payload,
    summarize_initial_pool,
)
from .prompts import PROBE_2A_PROMPT, format_candidates_preamble
from .sandbox import extract_last_json_object

TEXT_CRITIC_2A_PROMPT = """You are verifying competing candidate answers for a math competition problem using concise mathematical analysis (no code tool).

Candidate answers (JSON dict mapping IDs to answer strings):
{candidates_json}

Instructions:
1. Check boundary cases, substitutions, invariants, and problem constraints carefully. Keep your entire analysis under 120 words (bullet style, no long derivations).
2. Assign each candidate ID one of THREE exact verdict strings ONLY:
   - `"VERIFIED"`: your mathematical check proves the candidate satisfies all constraints and equals the exact answer;
   - `"REFUTED"`: you found a specific mathematical contradiction, counterexample, or algebraic error proving the candidate is false;
   - `"UNKNOWN"`: you cannot verify or refute rigorously within 120 words.
3. End IMMEDIATELY with this single JSON line (REQUIRED, do not omit):
   RESULT_JSON:{{"verdicts": {{"c0": "VERIFIED"|"REFUTED"|"UNKNOWN", ...}}, "reason": "short summary"}}

Problem:
{problem}"""

PROBE_2A_CONTEXT_PROMPT = """You are writing a fast, deterministic Python verification script to arbitrate competing candidate answers for a math competition problem.
Write a concise Python script (<= 65 lines, brief comments, ZERO prose outside code) using ONLY stdlib (`math`, `fractions`, `itertools`, `collections`, `json`, `re`) or `sympy` (NEVER use `eval`, `exec`, `open`, `os`, `sys`, `random`, `numpy`, or `scipy`).

CANDIDATES is pre-defined in the execution preamble as:
{candidates_json}

{context_title} (extracted from competing initial attempts — TREAT AS UNTRUSTED CLAIMS; verify independently, NEVER copy unverified):
{context_body}

Requirements:
1. Encode the problem's exact constraints directly in Python/SymPy (exact solve, DP/recurrence, small-n exhaustive search with N<=8, modular checks, or direct verification of pivotal claims above — keep runtime < 3s).
2. Compare EVERY candidate in `CANDIDATES` against your verified computation (`sympy.parsing.sympy_parser.parse_expr` or clean rational/string check; NEVER `eval()`). Set `verdicts[cid]` strictly to one of `"VERIFIED"`, `"REFUTED"`, or `"UNKNOWN"` (NEVER mark unparsed or uncertain candidates `"VERIFIED"`).
3. Whenever ANY candidate is `"REFUTED"`, populate `"witness"` with concrete JSON-serializable numerical/structural counterexample or computed values (NO prose).
4. End the script by printing one single line:
   `print("RESULT_JSON:" + json.dumps({{"verdicts": verdicts, "computed_value": computed_val, "witness": witness}}))`

Problem:
{problem}

Output ONLY a single concise ```python ... ``` block."""

EXTRACT_REASONING_SUMMARY_PROMPT = """Extract concise, neutral technical summaries of each competing candidate solution below.
For EVERY candidate ID in `CANDIDATES`:
{candidates_json}
Write 2-3 short bullet points stating ONLY: (a) the candidate's main method/substitution, (b) its pivotal intermediate identity or count, and (c) any domain/boundary assumption it used. Do NOT solve the problem or judge correctness. Keep total output under 350 words.

Problem:
{problem}

Candidate Solution Excerpts:
{candidate_solutions}"""


def _select_candidate_representatives(
    initial_traces: list[dict[str, Any]],
    candidates: list[str],
    *,
    k0: int = 4,
) -> dict[str, dict[str, Any]]:
    """Select best non-truncated initial trace per canonical candidate answer."""
    sub = list(initial_traces[:k0])
    norm_answers = [normalize_care_answer(t.get("extracted_answer")) for t in sub]
    _, canon_map = _cluster_equivalent_answers(norm_answers)

    reps: dict[str, dict[str, Any]] = {}
    for idx, t in enumerate(sub):
        is_trunc = bool(t.get("is_length_truncated") or t.get("finish_reason") == "length")
        ans = norm_answers[idx]
        if is_trunc or not (isinstance(ans, str) and ans.strip()):
            continue
        can = canon_map.get(ans.strip(), ans.strip())
        txt = str(t.get("response_text") or "")
        if can not in reps or (len(txt) > 0 and (len(reps[can]["text"]) == 0 or len(txt) < len(reps[can]["text"]) + 500)):
            reps[can] = {"sample_idx": idx, "text": txt, "canonical_answer": can}
    return reps


def extract_key_math_expressions(
    initial_traces: list[dict[str, Any]],
    cmap: dict[str, str],
    vote_counts: dict[str, int],
    *,
    k0: int = 4,
    max_chars_per_cand: int = 700,
) -> str:
    """Deterministically extract displayed math blocks and key equations per candidate (`B4`, 0 API cost)."""
    reps = _select_candidate_representatives(initial_traces, list(cmap.values()), k0=k0)
    sections: list[str] = []
    math_block_re = re.compile(r"(\\\[.*?\\\]|\$\$.*?\$\$)", re.DOTALL)
    for cid, can in cmap.items():
        txt = (reps.get(can) or {}).get("text", "")
        exprs: list[str] = []
        seen: set[str] = set()
        for blk in math_block_re.findall(txt):
            cleaned = re.sub(r"\s+", " ", blk).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                exprs.append(cleaned)
        if len("\n".join(exprs)) < max_chars_per_cand // 2:
            for line in txt.splitlines():
                ln = line.strip()
                if not ln or len(ln) > 200:
                    continue
                if any(op in ln for op in ("=", r"\equiv", r"\le", r"\ge", r"\binom", r"\sum", r"\prod")) and ln not in seen:
                    seen.add(ln)
                    exprs.append(ln)
        joined = "\n  ".join(exprs)[:max_chars_per_cand] if exprs else "(no displayed equations)"
        sections.append(f"[{cid} | votes={vote_counts.get(can, 0)} | ans={can}]\n  {joined}")
    return "\n".join(sections)


def extract_reasoning_summary_llm(
    client: CompletionPort,
    problem_text: str,
    initial_traces: list[dict[str, Any]],
    cmap: dict[str, str],
    vote_counts: dict[str, int],
    *,
    k0: int = 4,
    extract_mode: str = "fast",
    max_tokens_override: int = 1024,
) -> tuple[str, dict[str, Any], int]:
    """Use budgeted LLM call to summarize candidate reasoning traces (`B5`), billing 100% of tokens."""
    reps = _select_candidate_representatives(initial_traces, list(cmap.values()), k0=k0)
    cand_blocks: list[str] = []
    per_cand_chars = max(1200, min(3500, 9000 // max(1, len(cmap))))
    for cid, can in cmap.items():
        txt = (reps.get(can) or {}).get("text", "")
        excerpt = txt[:per_cand_chars]
        if len(txt) > per_cand_chars:
            excerpt = excerpt + "\n...[truncated]..."
        cand_blocks.append(f"=== {cid} (votes={vote_counts.get(can, 0)}, final={can}) ===\n{excerpt}")

    prompt = EXTRACT_REASONING_SUMMARY_PROMPT.format(
        candidates_json=json.dumps(cmap, ensure_ascii=False),
        problem=problem_text.strip(),
        candidate_solutions="\n\n".join(cand_blocks),
    )
    txt, rec = client.complete(
        [{"role": "user", "content": prompt}],
        role="extract_b5_summary",
        mode=extract_mode,
        max_tokens_override=max_tokens_override,
    )
    rec_dict = rec.to_dict()
    summary = (txt or "").strip() if rec.ok else ""
    if not summary:
        summary = extract_key_math_expressions(initial_traces, cmap, vote_counts, k0=k0, max_chars_per_cand=500)
    return summary, rec_dict, int(rec.total_tokens)


def _adjudicate_2a_verdicts(
    *,
    problem_id: str,
    problem_text: str,
    reference_answer: str,
    gate: dict[str, Any],
    cmap: dict[str, str],
    raw_verdicts: dict[str, Any] | None,
    rj: dict[str, Any] | None,
    probe_mode: str,
    blind_client: CompletionPort | None,
    exec_ok: bool,
    cfg: V06Config,
) -> dict[str, Any]:
    """Unified 3-valued 2A candidate adjudication with optional blind witness verification."""
    candidates = gate["candidates"]
    vote_counts = gate["vote_counts"]
    maj_ans = gate["majority_answer"]

    final_ans = maj_ans
    action = "2a_exec_fail_fallback"
    overall_verdict = VERDICT_UNKNOWN
    blind_checked = False
    blind_passed = False
    witness_used = None
    checker_calls: list[dict[str, Any]] = []
    checker_tokens = 0
    checker_attempts = 0
    checker_clean = 0

    if not exec_ok or not isinstance(raw_verdicts, dict):
        cand_verdicts = {cid: VERDICT_UNKNOWN for cid in cmap}
    else:
        cand_verdicts = {cid: parse_three_valued_verdict(raw_verdicts.get(cid)) for cid in cmap}
        verdict_by_ans = {cmap[cid]: cand_verdicts[cid] for cid in cmap}
        verified = [cmap[cid] for cid in cmap if cand_verdicts[cid] == VERDICT_VERIFIED]
        refuted = [cmap[cid] for cid in cmap if cand_verdicts[cid] == VERDICT_REFUTED]

        if 1 <= len(verified) < len(candidates):
            survivor = max(verified, key=lambda a: (vote_counts.get(a, 0), a == maj_ans))
            if maj_ans is None or maj_ans in verified or survivor == maj_ans:
                final_ans = survivor
                action = "2a_direct_arbitration"
                overall_verdict = VERDICT_VERIFIED
            elif verdict_by_ans.get(maj_ans) != VERDICT_REFUTED:
                action = "2a_maj_unverified_retain_maj"
                overall_verdict = VERDICT_UNKNOWN
            elif blind_client is None or cfg.abl_no_blind_checker:
                final_ans = survivor
                action = "2a_direct_arbitration"
                overall_verdict = VERDICT_VERIFIED
            else:
                w2a = sanitize_witness_payload(rj)
                if w2a is None:
                    action = "2a_no_witness_retain_maj"
                    overall_verdict = VERDICT_UNKNOWN
                else:
                    blind_checked = True
                    passed, chk_res, c_chk, tok_chk = _run_blind_checker(
                        blind_client,
                        problem=problem_text,
                        candidate_answer=maj_ans,
                        witness=w2a,
                        mode_kind="refute",
                        probe_mode=probe_mode,
                        cfg=cfg,
                    )
                    checker_calls.extend(c_chk)
                    checker_tokens += tok_chk
                    err_s = str(chk_res.get("error") or "")
                    checker_attempts = 1
                    checker_clean = 1 if (chk_res.get("exec_ok") or err_s.startswith("AssertionError")) else 0
                    blind_passed = passed
                    if passed:
                        witness_used = w2a
                        final_ans = survivor
                        action = "2a_direct_arbitration"
                        overall_verdict = VERDICT_VERIFIED
                    else:
                        action = "2a_blind_rejected_retain_maj"
                        overall_verdict = VERDICT_UNKNOWN
        elif len(verified) == 0 and len(refuted) == len(candidates) and candidates:
            overall_verdict = VERDICT_REFUTED
            action = "2a_all_refuted_retain_maj"
        elif len(verified) == 0:
            overall_verdict = VERDICT_UNKNOWN
            action = "2a_unknown_retain_maj"
        else:
            overall_verdict = VERDICT_UNKNOWN
            action = "2a_indiscriminate_fallback"

    return {
        "action": action,
        "verdict": overall_verdict,
        "cand_verdicts": cand_verdicts,
        "final_answer": final_ans,
        "blind_checked": blind_checked,
        "blind_passed": blind_passed,
        "witness_used": witness_used,
        "checker_calls": checker_calls,
        "checker_tokens": checker_tokens,
        "checker_attempts": checker_attempts,
        "checker_clean": checker_clean,
    }


def _build_token_ledger(
    calls: list[dict[str, Any]],
    *,
    extraction_tokens: int = 0,
    checker_tokens: int = 0,
) -> dict[str, int]:
    prompt_tok = sum(int(c.get("prompt_tokens") or 0) for c in calls if not str(c.get("role", "")).startswith(("extract_", "blind_check")))
    reas_tok = sum(int(c.get("reasoning_tokens") or 0) for c in calls if not str(c.get("role", "")).startswith(("extract_", "blind_check")))
    comp_tok = sum(max(0, int(c.get("output_tokens") or 0) - int(c.get("reasoning_tokens") or 0)) for c in calls if not str(c.get("role", "")).startswith(("extract_", "blind_check")))
    fix_tok = sum(int(c.get("total_tokens") or 0) for c in calls if str(c.get("role", "")).endswith("_fix"))
    probe_main_tok = sum(int(c.get("total_tokens") or 0) for c in calls if not str(c.get("role", "")).startswith(("extract_", "blind_check")) and not str(c.get("role", "")).endswith("_fix"))
    total_extra = sum(int(c.get("total_tokens") or 0) for c in calls)
    return {
        "extraction_tokens": extraction_tokens,
        "probe_prompt_tokens": prompt_tok,
        "probe_reasoning_tokens": reas_tok,
        "probe_completion_tokens": comp_tok,
        "probe_main_tokens": probe_main_tok,
        "repair_tokens": fix_tok,
        "checker_tokens": checker_tokens,
        "total_extra_tokens": total_extra,
    }


def run_stage_b_arm_problem(
    arm: str,
    prob: CareProblem,
    initial_traces: list[dict[str, Any]],
    client: CompletionPort,
    *,
    k0: int = 4,
    probe_mode: str = "fast",
    max_tokens_override: int | None = None,
    blind_client: CompletionPort | None = None,
    max_fix: int = 1,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Run one Stage B arm (`B0`, `B1_capped`, `B2`, `B2_summary`, `B3`, `B4`, `B5`) on one `2A` problem with full ledger."""
    pid = prob.problem_id
    gate = summarize_initial_pool(
        initial_traces, k0=k0, problem_id=pid, reference_answer=prob.reference_answer,
    )
    maj_ans = gate["majority_answer"]
    maj_corr = bool(gate["majority_correct"])
    cands = gate["candidates"]
    votes = gate["vote_counts"]
    init_tok = int(gate["init_tokens"])
    cmap, preamble = format_candidates_preamble(cands)
    true_cids = [cid for cid, a in cmap.items() if is_answer_correct(pid, a, prob.reference_answer)]
    wrong_cids = [cid for cid in cmap if cid not in true_cids]

    calls: list[dict[str, Any]] = []
    extraction_tokens = 0
    checker_tokens = 0
    exec_attempts = 0
    exec_successes = 0
    action = "no_intervention"
    verdict = VERDICT_UNKNOWN
    cand_verdicts: dict[str, str] = {}
    final_ans = maj_ans
    blind_checked = False
    blind_passed = False
    witness_used = None
    probe_code = ""
    probe_err = ""
    probe_rj: dict[str, Any] | None = None
    response_excerpt = ""
    extracted_context = ""

    if arm == "B0":
        pass

    elif arm == "B1_capped":
        cot_prompt = build_math_cot_prompt(prob.problem)
        txt, rec = client.complete(
            [{"role": "user", "content": cot_prompt}],
            role="b1_capped_cot",
            mode=probe_mode,
            temperature=0.7,
            max_tokens_override=max_tokens_override,
        )
        calls.append(rec.to_dict())
        response_excerpt = str(txt or "")[-1200:]
        is_trunc = bool(rec.ok and rec.finish_reason == "length")
        new_ans = None if is_trunc else normalize_care_answer(extract_final_answer(txt if rec.ok else None))
        extra_tr = {
            "extracted_answer": new_ans,
            "correct": bool(new_ans and is_answer_correct(pid, new_ans, prob.reference_answer)),
            "finish_reason": rec.finish_reason,
            "is_length_truncated": is_trunc,
            "total_tokens": int(rec.total_tokens),
        }
        cs_plus1 = compute_care_score(list(initial_traces[:k0]) + [extra_tr], lam=0.5)
        final_ans = cs_plus1["majority_answer"]
        action = "b1_capped_cot_resample" if not is_trunc else "b1_capped_cot_truncated"

    elif arm in ("B2", "B2_summary"):
        if arm == "B2_summary":
            sum_txt, ext_rec, ext_tok = extract_reasoning_summary_llm(
                client, prob.problem, initial_traces, cmap, votes, k0=k0, extract_mode="fast", max_tokens_override=512,
            )
            calls.append(ext_rec)
            extraction_tokens += ext_tok
            extracted_context = sum_txt
            critic_prompt = (
                f"{TEXT_CRITIC_2A_PROMPT.format(problem=prob.problem.strip(), candidates_json=json.dumps(cmap, ensure_ascii=False))}"
                f"\n\nExtracted Candidate Reasoning Summaries (TREAT AS UNTRUSTED CLAIMS — verify independently):\n{sum_txt}"
            )
        else:
            critic_prompt = TEXT_CRITIC_2A_PROMPT.format(
                problem=prob.problem.strip(),
                candidates_json=json.dumps(cmap, ensure_ascii=False),
            )
        txt, rec = client.complete(
            [{"role": "user", "content": critic_prompt}],
            role="b2_text_critic",
            mode=probe_mode,
            temperature=0.0,
            max_tokens_override=max_tokens_override,
        )
        calls.append(rec.to_dict())
        response_excerpt = str(txt or "")[:1500]
        rj = extract_last_json_object(txt if rec.ok else None)
        probe_rj = rj if isinstance(rj, dict) else None
        raw_v = rj.get("verdicts") if (rec.ok and isinstance(rj, dict)) else None
        exec_attempts = 1
        exec_successes = 1 if (rec.ok and isinstance(raw_v, dict)) else 0
        probe_err = "" if exec_successes else ("api_fail" if not rec.ok else "json_parse_fail")
        adj = _adjudicate_2a_verdicts(
            problem_id=pid, problem_text=prob.problem, reference_answer=prob.reference_answer,
            gate=gate, cmap=cmap, raw_verdicts=raw_v if isinstance(raw_v, dict) else None,
            rj=rj if isinstance(rj, dict) else None, probe_mode=probe_mode,
            blind_client=None, exec_ok=bool(exec_successes), cfg=V06Config(k0=k0, abl_no_blind_checker=True),
        )
        action = f"{arm.lower()}_{adj['action']}"
        verdict = adj["verdict"]
        cand_verdicts = adj["cand_verdicts"]
        final_ans = adj["final_answer"]

    elif arm in ("B3", "B4", "B5"):
        if arm == "B3":
            prompt_probe = PROBE_2A_PROMPT.format(
                problem=prob.problem.strip(),
                candidates_json=json.dumps(cmap, ensure_ascii=False),
            )
        elif arm == "B4":
            expr_ctx = extract_key_math_expressions(initial_traces, cmap, votes, k0=k0)
            extracted_context = expr_ctx
            prompt_probe = PROBE_2A_CONTEXT_PROMPT.format(
                problem=prob.problem.strip(),
                candidates_json=json.dumps(cmap, ensure_ascii=False),
                context_title="Extracted Candidate Key Mathematical Expressions",
                context_body=expr_ctx,
            )
        else:  # B5
            sum_txt, ext_rec, ext_tok = extract_reasoning_summary_llm(
                client, prob.problem, initial_traces, cmap, votes, k0=k0, extract_mode="fast", max_tokens_override=512,
            )
            calls.append(ext_rec)
            extraction_tokens += ext_tok
            extracted_context = sum_txt
            prompt_probe = PROBE_2A_CONTEXT_PROMPT.format(
                problem=prob.problem.strip(),
                candidates_json=json.dumps(cmap, ensure_ascii=False),
                context_title="Extracted Candidate Reasoning Summaries",
                context_body=sum_txt,
            )

        # Dispatch with optional max_tokens_override cleanly via thin adapter
        class _CappedPort:
            def complete(self, messages, *, role, mode="fast", temperature=None, max_tokens_override=None):
                eff = max_tokens_override if max_tokens_override is not None else outer_cap
                return client.complete(messages, role=role, mode=probe_mode if mode == probe_mode else mode, temperature=temperature, max_tokens_override=eff)

        outer_cap = max_tokens_override
        res_p, c_p, _ = _run_script_with_fix(
            _CappedPort(),
            problem=prob.problem,
            prompt=prompt_probe,
            role=f"probe_{arm.lower()}",
            probe_mode=probe_mode,
            preamble=preamble,
            require_computation=True,
            require_assert=False,
            max_fix=max_fix,
            timeout_s=timeout_s,
        )
        calls.extend(c_p)
        exec_attempts = 1
        exec_successes = 1 if res_p.get("exec_ok") else 0
        probe_code = str(res_p.get("code") or "")
        probe_err = str(res_p.get("error") or "")
        rj = res_p.get("result_json") or {}
        probe_rj = rj if isinstance(rj, dict) else None
        raw_v = rj.get("verdicts") if (res_p.get("exec_ok") and isinstance(rj, dict)) else None
        adj = _adjudicate_2a_verdicts(
            problem_id=pid,
            problem_text=prob.problem,
            reference_answer=prob.reference_answer,
            gate=gate,
            cmap=cmap,
            raw_verdicts=raw_v if isinstance(raw_v, dict) else None,
            rj=rj if isinstance(rj, dict) else None,
            probe_mode="fast",
            blind_client=blind_client,
            exec_ok=bool(res_p.get("exec_ok")),
            cfg=V06Config(k0=k0, max_probe_fix=max_fix, sandbox_timeout_s=timeout_s, abl_no_blind_checker=(blind_client is None)),
        )
        calls.extend(adj["checker_calls"])
        checker_tokens += adj["checker_tokens"]
        exec_attempts += adj["checker_attempts"]
        exec_successes += adj["checker_clean"]
        blind_checked = adj["blind_checked"]
        blind_passed = adj["blind_passed"]
        witness_used = adj["witness_used"]
        action = f"{arm.lower()}_{adj['action']}"
        verdict = adj["verdict"]
        cand_verdicts = adj["cand_verdicts"]
        final_ans = adj["final_answer"]
    else:
        raise ValueError(f"Unknown Stage B arm: {arm}")

    final_corr = bool(final_ans and is_answer_correct(pid, final_ans, prob.reference_answer))
    ledger = _build_token_ledger(calls, extraction_tokens=extraction_tokens, checker_tokens=checker_tokens)
    verified_true = bool(true_cids and any(cand_verdicts.get(c) == VERDICT_VERIFIED for c in true_cids))
    refuted_wrong_cnt = sum(1 for c in wrong_cids if cand_verdicts.get(c) == VERDICT_REFUTED)
    refuted_true_cnt = sum(1 for c in true_cids if cand_verdicts.get(c) == VERDICT_REFUTED)

    return {
        "problem_id": pid,
        "question_group_id": prob.question_group_id,
        "condition": arm,
        "regime": "2A",
        "action": action,
        "verdict": verdict,
        "candidates_map": cmap,
        "cand_verdicts": cand_verdicts,
        "true_cids": true_cids,
        "wrong_cids": wrong_cids,
        "verified_true": verified_true,
        "refuted_wrong_cnt": refuted_wrong_cnt,
        "refuted_true_cnt": refuted_true_cnt,
        "initial_majority_answer": maj_ans,
        "initial_majority_correct": maj_corr,
        "final_answer": final_ans,
        "final_correct": final_corr,
        "final_confidence": float(gate["care_conf"]),
        "r_to_w": bool(maj_corr and not final_corr),
        "w_to_r": bool((not maj_corr) and final_corr),
        "probe_exec_attempts": exec_attempts,
        "probe_exec_successes": exec_successes,
        "probe_error": probe_err[:150],
        "probe_code_excerpt": probe_code[:4000],
        "probe_result_json": probe_rj,
        "extracted_context": extracted_context[:2500],
        "response_excerpt": response_excerpt,
        "blind_checked": blind_checked,
        "blind_passed": blind_passed,
        "witness_used": witness_used,
        "init_tokens": init_tok,
        "extra_tokens": ledger["total_extra_tokens"],
        "total_tokens": init_tok + ledger["total_extra_tokens"],
        "ledger": ledger,
        "calls": calls,
    }
