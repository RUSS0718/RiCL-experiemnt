"""Core RiCL-v0.6 state machine: Pure Statistical Gate + 2A/2B/2C Asymmetric Executable Falsification."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Protocol

from ricl_experiment.baselines.cisc import build_math_cot_prompt
from ricl_experiment.baselines.qwen_tir import _cluster_equivalent_answers
from ricl_experiment.care_study.care_metrics import compute_care_score
from ricl_experiment.care_study.pool_builder import normalize_care_answer
from ricl_experiment.evaluation.answer import extract_final_answer
from ricl_experiment.motivation_v5.grading import is_answer_correct

from .clients import V06CallRecord
from .prompts import (
    BLIND_CHECKER_CONFIRM_PROMPT,
    BLIND_CHECKER_REFUTE_PROMPT,
    EMPTY_CODE_RETRY_PROMPT,
    FIX_TRACEBACK_PROMPT,
    GROUNDED_RESOLVE_PROMPT,
    PROBE_2A_PROMPT,
    PROBE_2B_COUNTEREXAMPLE_PROMPT,
    SOLVE_2C_ALGORITHMIC_PROMPT,
    format_blind_preamble,
    format_candidates_preamble,
)
from .sandbox import extract_code_from_response, run_v06_sandbox

VERDICT_VERIFIED = "VERIFIED"
VERDICT_REFUTED = "REFUTED"
VERDICT_UNKNOWN = "UNKNOWN"

_STRIP_WITNESS_KEYS = frozenset({
    "found", "refuted", "covers_all", "verdict", "is_valid", "pass", "passed",
    "explanation", "reason", "reasoning", "analysis", "message", "summary",
})


def parse_three_valued_verdict(raw: Any) -> str:
    """Strictly parse 3-valued verdict; missing, invalid, or boolean defaults to UNKNOWN."""
    if not isinstance(raw, str):
        return VERDICT_UNKNOWN
    norm = raw.strip().upper()
    if norm == VERDICT_VERIFIED:
        return VERDICT_VERIFIED
    if norm == VERDICT_REFUTED:
        return VERDICT_REFUTED
    return VERDICT_UNKNOWN


class CompletionPort(Protocol):
    """Minimal completion interface implemented by V06ModelClient and unit-test mocks."""

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        role: str,
        mode: str = "fast",
        temperature: float | None = None,
        max_tokens_override: int | None = None,
    ) -> tuple[str, V06CallRecord]: ...


@dataclass(frozen=True)
class V06Config:
    """Configuration and ablation switches for RiCL-v0.6."""

    k0: int = 4
    lam: float = 0.5
    max_probe_fix: int = 1
    sandbox_timeout_s: float = 5.0
    abl_no_gate: bool = False               # Ablation 1 / PROVE-style: also verify Clean Consensus
    abl_high_effort_probe: bool = False     # Ablation 2: restore high-thinking probes (16k)
    abl_no_blind_checker: bool = False      # Ablation 3: trust probe witness directly w/o blind checker
    abl_no_2a_escalation: bool = False      # Ablation 4: skip 2B escalation when 2A falsifies all
    abl_no_2c_escalation: bool = False      # Ablation 5: skip 2C algorithmic solve (abstain on deadlock)


def sanitize_witness_payload(raw_obj: Any) -> dict[str, Any] | None:
    """Strip prose/self-judging boolean flags from probe output, leaving only concrete witness data."""
    if not isinstance(raw_obj, dict):
        return None
    inner = raw_obj.get("witness")
    base = dict(inner) if isinstance(inner, dict) else {
        k: v for k, v in raw_obj.items() if k not in _STRIP_WITNESS_KEYS
    }
    if "computed_value" in raw_obj and "computed_value" not in base and raw_obj["computed_value"] is not None:
        base["computed_value"] = raw_obj["computed_value"]
    cleaned = {k: v for k, v in base.items() if k not in _STRIP_WITNESS_KEYS and v is not None}
    return cleaned or None


def summarize_initial_pool(
    traces: list[dict[str, Any]],
    *,
    k0: int = 4,
    lam: float = 0.5,
    problem_id: str | None = None,
    reference_answer: str | None = None,
) -> dict[str, Any]:
    """Compute canonical answer clusters and pure statistical gate features on initial `k0` rollouts."""
    sub = list(traces[:k0])
    k_total = len(sub)
    norm_answers = [normalize_care_answer(t.get("extracted_answer")) for t in sub]
    _, canon_map = _cluster_equivalent_answers(norm_answers)

    canon_votes: Counter[str] = Counter()
    canon_corr: dict[str, bool] = {}
    m_trunc = 0
    m_err = 0
    init_tokens = 0
    for idx, t in enumerate(sub):
        init_tokens += int(t.get("total_tokens") or 0)
        ans = norm_answers[idx]
        is_trunc = bool(t.get("is_length_truncated") or t.get("finish_reason") == "length")
        if isinstance(ans, str) and ans.strip() and not is_trunc:
            can = canon_map.get(ans.strip(), ans.strip())
            canon_votes[can] += 1
            if can not in canon_corr:
                if reference_answer is not None:
                    canon_corr[can] = bool(is_answer_correct(problem_id or "", can, reference_answer))
                else:
                    canon_corr[can] = bool(t.get("correct"))
            elif reference_answer is None:
                canon_corr[can] = canon_corr[can] or bool(t.get("correct"))
        elif is_trunc:
            m_trunc += 1
        else:
            m_err += 1

    ordered = canon_votes.most_common()
    candidates = [ans for ans, _ in ordered]
    majority_answer = candidates[0] if candidates else None
    care_stats = compute_care_score(
        [
            {
                **t,
                "extracted_answer": None if bool(t.get("is_length_truncated") or t.get("finish_reason") == "length") else t.get("extracted_answer"),
                "is_length_truncated": bool(t.get("is_length_truncated") or t.get("finish_reason") == "length"),
            }
            for t in sub
        ],
        lam=lam,
    )

    if len(candidates) == 1 and m_trunc == 0 and m_err == 0:
        regime = "clean"
    elif len(candidates) >= 2:
        regime = "2A"
    elif len(candidates) == 1:
        regime = "2B"
    elif m_trunc == k_total and k_total > 0:
        regime = "2C"
    else:
        regime = "2C_other"

    return {
        "regime": regime,
        "k0": k_total,
        "candidates": candidates,
        "vote_counts": dict(canon_votes),
        "majority_answer": majority_answer,
        "majority_correct": bool(majority_answer and canon_corr.get(majority_answer, False)),
        "m_trunc": m_trunc,
        "m_err": m_err,
        "init_tokens": init_tokens,
        "care_conf": float(care_stats["care_conf"]),
        "care_delta": float(care_stats["care_delta"]),
    }


def _run_script_with_fix(
    client: CompletionPort,
    *,
    problem: str,
    prompt: str,
    role: str,
    probe_mode: str,
    preamble: str,
    require_computation: bool,
    require_assert: bool,
    max_fix: int,
    timeout_s: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    """Generate a Python script via Mechanism 1 and allow at most `max_fix` traceback repair."""
    calls: list[dict[str, Any]] = []
    probe_tokens = 0

    text, rec = client.complete([{"role": "user", "content": prompt}], role=role, mode=probe_mode)
    calls.append(rec.to_dict())
    probe_tokens += int(rec.total_tokens)
    code = extract_code_from_response(text) if rec.ok else ""

    exec_res = run_v06_sandbox(
        code,
        timeout_s=timeout_s,
        require_computation=require_computation,
        require_assert=require_assert,
        preamble=preamble,
    )
    err_str = str(exec_res.get("error") or "")
    non_fixable = err_str.startswith(("AssertionError", "timeout_"))
    if not exec_res["exec_ok"] and max_fix > 0 and not non_fixable:
        fix_prompt = (
            FIX_TRACEBACK_PROMPT.format(
                problem=problem.strip(),
                code=code,
                error=exec_res.get("error") or exec_res.get("stderr") or "execution failed",
            )
            if code
            else EMPTY_CODE_RETRY_PROMPT.format(original_prompt=prompt.strip())
        )
        fix_text, fix_rec = client.complete(
            [{"role": "user", "content": fix_prompt}],
            role=f"{role}_fix",
            mode=probe_mode,
        )
        calls.append(fix_rec.to_dict())
        probe_tokens += int(fix_rec.total_tokens)
        fixed_code = extract_code_from_response(fix_text) if fix_rec.ok else ""
        if fixed_code:
            code = fixed_code
            exec_res = run_v06_sandbox(
                code,
                timeout_s=timeout_s,
                require_computation=require_computation,
                require_assert=require_assert,
                preamble=preamble,
            )

    return {**exec_res, "code": code}, calls, probe_tokens


def _run_blind_checker(
    client: CompletionPort,
    *,
    problem: str,
    candidate_answer: str,
    witness: dict[str, Any],
    mode_kind: str,
    probe_mode: str,
    cfg: V06Config,
) -> tuple[bool, dict[str, Any], list[dict[str, Any]], int]:
    """Execute context-isolated blind primitive witness checker with mandatory `assert` gate."""
    wjson = json.dumps(witness, ensure_ascii=False)
    cjson = json.dumps(candidate_answer, ensure_ascii=False)
    template = BLIND_CHECKER_REFUTE_PROMPT if mode_kind == "refute" else BLIND_CHECKER_CONFIRM_PROMPT
    prompt = template.format(
        problem=problem.strip(),
        candidate_answer=candidate_answer,
        candidate_json=cjson,
        witness_json=wjson,
    )
    preamble = format_blind_preamble(candidate_answer, witness)
    res, calls, tokens = _run_script_with_fix(
        client,
        problem=problem,
        prompt=prompt,
        role=f"blind_check_{mode_kind}",
        probe_mode=probe_mode,
        preamble=preamble,
        require_computation=True,
        require_assert=True,
        max_fix=cfg.max_probe_fix,
        timeout_s=cfg.sandbox_timeout_s,
    )
    return bool(res.get("exec_ok")), res, calls, tokens


def _run_grounded_resolve(
    client: CompletionPort,
    *,
    problem: str,
    problem_id: str,
    ref_answer: str,
    falsified_answer: str,
    witness: dict[str, Any],
) -> tuple[str | None, bool, dict[str, Any], int]:
    """Run 1x Grounded 32k Single Re-Solve injecting verified counterexample witness."""
    prompt = GROUNDED_RESOLVE_PROMPT.format(
        problem=problem.strip(),
        falsified_answer=falsified_answer,
        witness_json=json.dumps(witness, ensure_ascii=False, indent=2),
    )
    text, rec = client.complete([{"role": "user", "content": prompt}], role="resolve_32k", mode="think")
    is_trunc = rec.finish_reason == "length"
    ans = normalize_care_answer(extract_final_answer(text if rec.ok and not is_trunc else None))
    corr = bool(ans and is_answer_correct(problem_id, ans, ref_answer))
    return ans, corr, rec.to_dict(), int(rec.total_tokens)


def solve_problem_v06(
    problem_id: str,
    problem_text: str,
    reference_answer: str,
    initial_traces: list[dict[str, Any]],
    client: CompletionPort,
    *,
    config: V06Config = V06Config(),
) -> dict[str, Any]:
    """Run complete RiCL-v0.6 gating, asymmetric falsification, blind checking, and 32k re-solve."""
    gate = summarize_initial_pool(
        initial_traces,
        k0=config.k0,
        lam=config.lam,
        problem_id=problem_id,
        reference_answer=reference_answer,
    )
    regime = gate["regime"]
    maj_ans = gate["majority_answer"]
    maj_corr = gate["majority_correct"]
    candidates = gate["candidates"]
    vote_counts = gate["vote_counts"]
    probe_mode = "high_probe" if config.abl_high_effort_probe else "fast"

    calls: list[dict[str, Any]] = []
    probe_log: list[dict[str, Any]] = []
    probe_exec_attempts = 0
    probe_exec_successes = 0
    probe_tokens = 0
    extra_tokens = 0
    action = "pass_through"
    final_ans = maj_ans
    blind_checked = False
    blind_passed = False
    witness_used: dict[str, Any] | None = None
    final_conf = float(gate["care_conf"])
    overall_verdict = VERDICT_UNKNOWN
    cand_verdicts: dict[str, str] = {}

    def _log_exec(exec_role: str, res: dict[str, Any], *, is_blind: bool = False) -> None:
        nonlocal probe_exec_attempts, probe_exec_successes
        err_msg = str(res.get("error") or "")
        ran_cleanly = bool(res.get("exec_ok")) or (is_blind and err_msg.startswith("AssertionError"))
        probe_exec_attempts += 1
        if ran_cleanly:
            probe_exec_successes += 1
        probe_log.append({
            "role": exec_role,
            "exec_ok": bool(res.get("exec_ok")),
            "ran_cleanly": ran_cleanly,
            "error": err_msg[:200],
            "result_json": res.get("result_json"),
            "stdout": str(res.get("stdout") or "")[:250],
        })

    def _run_2b_breakout(target_ans: str, pre_witness: dict[str, Any] | None = None) -> None:
        nonlocal action, final_ans, blind_checked, blind_passed, witness_used
        nonlocal probe_exec_attempts, probe_exec_successes, probe_tokens, extra_tokens, final_conf

        witness = pre_witness
        if witness is None:
            prompt_2b = PROBE_2B_COUNTEREXAMPLE_PROMPT.format(
                problem=problem_text.strip(),
                candidate_answer=target_ans,
                candidate_json=json.dumps(target_ans, ensure_ascii=False),
            )
            res_2b, c_2b, tok_2b = _run_script_with_fix(
                client,
                problem=problem_text,
                prompt=prompt_2b,
                role="probe_2b_search",
                probe_mode=probe_mode,
                preamble="",
                require_computation=True,
                require_assert=False,
                max_fix=config.max_probe_fix,
                timeout_s=config.sandbox_timeout_s,
            )
            calls.extend(c_2b)
            probe_tokens += tok_2b
            extra_tokens += tok_2b
            _log_exec("probe_2b_search", res_2b)
            rj = res_2b.get("result_json") or {}
            if not (res_2b.get("exec_ok") and isinstance(rj, dict) and rj.get("found") is True):
                action = "2b_retain_no_witness"
                return
            witness = sanitize_witness_payload(rj)
            if witness is None:
                action = "2b_retain_empty_witness"
                return

        if config.abl_no_blind_checker:
            blind_checked = False
            blind_passed = True
        else:
            blind_checked = True
            passed, chk_res, c_chk, tok_chk = _run_blind_checker(
                client,
                problem=problem_text,
                candidate_answer=target_ans,
                witness=witness,
                mode_kind="refute",
                probe_mode=probe_mode,
                cfg=config,
            )
            calls.extend(c_chk)
            probe_tokens += tok_chk
            extra_tokens += tok_chk
            _log_exec("blind_check_refute", chk_res, is_blind=True)
            blind_passed = passed
            if not passed:
                action = "2b_retain_blind_rejected"
                return

        witness_used = witness
        ans_new, corr_new, r_rec, tok_res = _run_grounded_resolve(
            client,
            problem=problem_text,
            problem_id=problem_id,
            ref_answer=reference_answer,
            falsified_answer=target_ans,
            witness=witness,
        )
        calls.append(r_rec)
        extra_tokens += tok_res
        if ans_new:
            final_ans = ans_new
            final_conf = float(gate["care_conf"])
            action = "2b_resolved"
        else:
            action = "2b_resolve_truncated_retain"

    if regime == "clean":
        if config.abl_no_gate and maj_ans is not None:
            _run_2b_breakout(maj_ans)
        else:
            action = "clean_pass_through"

    elif regime == "2A":
        cmap, preamble = format_candidates_preamble(candidates)
        prompt_2a = PROBE_2A_PROMPT.format(
            problem=problem_text.strip(),
            candidates_json=json.dumps(cmap, ensure_ascii=False),
        )
        res_2a, c_2a, tok_2a = _run_script_with_fix(
            client,
            problem=problem_text,
            prompt=prompt_2a,
            role="probe_2a",
            probe_mode=probe_mode,
            preamble=preamble,
            require_computation=True,
            require_assert=False,
            max_fix=config.max_probe_fix,
            timeout_s=config.sandbox_timeout_s,
        )
        calls.extend(c_2a)
        probe_tokens += tok_2a
        extra_tokens += tok_2a
        _log_exec("probe_2a", res_2a)

        rj = res_2a.get("result_json") or {}
        raw_verdicts = rj.get("verdicts") if (res_2a.get("exec_ok") and isinstance(rj, dict)) else None
        if not (res_2a.get("exec_ok") and isinstance(raw_verdicts, dict)):
            cand_verdicts = {cid: VERDICT_UNKNOWN for cid in cmap}
            overall_verdict = VERDICT_UNKNOWN
            action = "2a_exec_fail_fallback"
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
                    final_conf = float(gate["care_conf"])
                    overall_verdict = VERDICT_VERIFIED
                elif verdict_by_ans.get(maj_ans) != VERDICT_REFUTED:
                    # Majority was UNKNOWN rather than explicitly REFUTED: forbid unverified override.
                    action = "2a_maj_unverified_retain_maj"
                    overall_verdict = VERDICT_UNKNOWN
                elif config.abl_no_blind_checker:
                    final_ans = survivor
                    action = "2a_direct_arbitration"
                    final_conf = float(gate["care_conf"])
                    overall_verdict = VERDICT_VERIFIED
                else:
                    w2a = sanitize_witness_payload(rj)
                    if w2a is None:
                        action = "2a_no_witness_retain_maj"
                        overall_verdict = VERDICT_UNKNOWN
                    else:
                        blind_checked = True
                        passed, chk_res, c_chk, tok_chk = _run_blind_checker(
                            client,
                            problem=problem_text,
                            candidate_answer=maj_ans,
                            witness=w2a,
                            mode_kind="refute",
                            probe_mode=probe_mode,
                            cfg=config,
                        )
                        calls.extend(c_chk)
                        probe_tokens += tok_chk
                        extra_tokens += tok_chk
                        _log_exec("blind_check_2a_override", chk_res, is_blind=True)
                        blind_passed = passed
                        if passed:
                            witness_used = w2a
                            final_ans = survivor
                            action = "2a_direct_arbitration"
                            final_conf = float(gate["care_conf"])
                            overall_verdict = VERDICT_VERIFIED
                        else:
                            action = "2a_blind_rejected_retain_maj"
                            overall_verdict = VERDICT_UNKNOWN
            elif len(verified) == 0 and len(refuted) == len(candidates) and candidates:
                overall_verdict = VERDICT_REFUTED
                if not config.abl_no_2a_escalation and maj_ans is not None:
                    pre_w = sanitize_witness_payload(rj)
                    _run_2b_breakout(maj_ans, pre_witness=pre_w)
                    if action.startswith("2b_"):
                        action = f"2a_allfail_{action}"
                else:
                    action = "2a_allfail_fallback"
            elif len(verified) == 0:
                # Non-refuted candidates are UNKNOWN; never treat parse failure or UNKNOWN as VERIFIED.
                overall_verdict = VERDICT_UNKNOWN
                action = "2a_unknown_retain_maj"
            else:
                overall_verdict = VERDICT_UNKNOWN
                action = "2a_indiscriminate_fallback"

    elif regime == "2B":
        if maj_ans is not None:
            _run_2b_breakout(maj_ans)
            overall_verdict = VERDICT_REFUTED if blind_passed else VERDICT_UNKNOWN
        else:
            action = "2b_no_majority"

    else:  # regime == "2C" or "2C_other"
        if config.abl_no_2c_escalation:
            action = "2c_abstained_no_escalation"
            final_ans = None
            final_conf = 0.0
        else:
            algo_mode = "high_probe" if config.abl_high_effort_probe else "algo"
            prompt_2c = SOLVE_2C_ALGORITHMIC_PROMPT.format(problem=problem_text.strip())
            res_2c, c_2c, tok_2c = _run_script_with_fix(
                client,
                problem=problem_text,
                prompt=prompt_2c,
                role="probe_2c_algo",
                probe_mode=algo_mode,
                preamble="",
                require_computation=True,
                require_assert=False,
                max_fix=config.max_probe_fix,
                timeout_s=max(config.sandbox_timeout_s, 8.0),
            )
            calls.extend(c_2c)
            probe_tokens += tok_2c
            extra_tokens += tok_2c
            _log_exec("probe_2c_algo", res_2c)

            rj = res_2c.get("result_json") or {}
            cand_raw = str(rj.get("answer") or "").strip() if (res_2c.get("exec_ok") and isinstance(rj, dict)) else ""
            cand_ans = normalize_care_answer(cand_raw)
            witness_2c = sanitize_witness_payload(rj) if isinstance(rj, dict) else None
            if cand_ans:
                if config.abl_no_blind_checker:
                    final_ans = cand_ans
                    final_conf = float(gate["care_conf"])
                    action = "2c_algo_unverified"
                    overall_verdict = VERDICT_UNKNOWN
                elif witness_2c is None:
                    final_ans = None
                    final_conf = 0.0
                    action = "2c_algo_no_witness_abstain"
                    overall_verdict = VERDICT_UNKNOWN
                else:
                    blind_checked = True
                    passed, chk_res, c_chk, tok_chk = _run_blind_checker(
                        client,
                        problem=problem_text,
                        candidate_answer=cand_ans,
                        witness=witness_2c,
                        mode_kind="confirm",
                        probe_mode=probe_mode,
                        cfg=config,
                    )
                    calls.extend(c_chk)
                    probe_tokens += tok_chk
                    extra_tokens += tok_chk
                    _log_exec("blind_check_confirm", chk_res, is_blind=True)
                    blind_passed = passed
                    if passed:
                        witness_used = witness_2c
                        final_ans = cand_ans
                        final_conf = float(gate["care_conf"])
                        action = "2c_algo_blind_verified"
                        overall_verdict = VERDICT_VERIFIED
                    else:
                        witness_used = None
                        final_ans = None
                        final_conf = 0.0
                        action = "2c_algo_blind_rejected_abstain"
                        overall_verdict = VERDICT_REFUTED
            else:
                final_ans = None
                final_conf = 0.0
                action = "2c_algo_failed"
                overall_verdict = VERDICT_UNKNOWN

    final_correct = bool(final_ans and is_answer_correct(problem_id, final_ans, reference_answer))
    r_to_w = bool(maj_corr and not final_correct)
    w_to_r = bool((not maj_corr) and final_correct)
    total_tokens = int(gate["init_tokens"]) + extra_tokens

    return {
        "problem_id": problem_id,
        "regime": regime,
        "action": action,
        "verdict": overall_verdict,
        "cand_verdicts": cand_verdicts,
        "initial_majority_answer": maj_ans,
        "initial_majority_correct": maj_corr,
        "final_answer": final_ans,
        "final_correct": final_correct,
        "final_confidence": round(float(final_conf), 6),
        "r_to_w": r_to_w,
        "w_to_r": w_to_r,
        "m_trunc_k0": gate["m_trunc"],
        "n_candidates_k0": len(candidates),
        "init_tokens": int(gate["init_tokens"]),
        "probe_tokens": probe_tokens,
        "extra_tokens": extra_tokens,
        "total_tokens": total_tokens,
        "probe_exec_attempts": probe_exec_attempts,
        "probe_exec_successes": probe_exec_successes,
        "blind_checked": blind_checked,
        "blind_passed": blind_passed,
        "witness_used": witness_used,
        "probe_log": probe_log,
        "calls": calls,
    }
