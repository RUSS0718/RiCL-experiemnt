"""Unit tests for RiCL-v0.6 core gating, asymmetric falsification, blind checker, and ablations."""

from __future__ import annotations

import json

from ricl_experiment.ricl_v06 import (
    VERDICT_REFUTED,
    VERDICT_UNKNOWN,
    VERDICT_VERIFIED,
    V06CallRecord,
    V06Config,
    audit_v06_script,
    extract_code_from_response,
    parse_three_valued_verdict,
    run_v06_sandbox,
    sanitize_witness_payload,
    solve_problem_v06,
    summarize_initial_pool,
)
from ricl_experiment.ricl_v06.metrics import evaluate_phase1_gates, evaluate_v06_records


class _MockPort:
    """Deterministic scripted port capturing prompts and modes for offline unit verification."""

    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[dict] = []

    def complete(self, messages, *, role, mode="fast", temperature=None, max_tokens_override=None):
        prompt = messages[-1]["content"]
        self.calls.append({"role": role, "mode": mode, "prompt": prompt})
        text, tok = self.handler(role, mode, prompt, len(self.calls))
        return text, V06CallRecord(
            role=role, mode=mode, model="mock", key_env="MOCK", ok=True,
            prompt_tokens=100, output_tokens=tok, reasoning_tokens=0,
            total_tokens=100 + tok, finish_reason="stop", latency_s=0.1,
        )


def _trace(ans: str | None, corr: bool, *, trunc: bool = False, tok: int = 4000) -> dict:
    return {
        "extracted_answer": ans,
        "correct": corr,
        "finish_reason": "length" if trunc else "stop",
        "is_length_truncated": trunc,
        "total_tokens": tok,
        "response_text": f"\\boxed{{{ans}}}" if ans else "",
    }


def test_sandbox_ast_guardrails_and_witness_sanitization() -> None:
    # Reject trivial pass-through and missing assert in blind checker mode
    assert audit_v06_script("print('ok')")["ok"] is False
    assert audit_v06_script("x = 2 + 2\nprint(x)", require_assert=True)["ok"] is False
    assert audit_v06_script("assert True", require_assert=True)["ok"] is False
    assert audit_v06_script("import os\nfor i in range(3): pass")["ok"] is False
    assert audit_v06_script("for i in range(3):\n    assert i < 5", require_assert=True)["ok"] is True

    res = run_v06_sandbox("import math\nassert math.comb(5, 2) == 10\nprint('ok')", require_assert=True)
    assert res["exec_ok"] is True

    raw = {"found": True, "covers_all": True, "explanation": "bad", "witness": {"n": 3, "exact": 10}, "computed_value": 10}
    san = sanitize_witness_payload(raw)
    assert san == {"n": 3, "exact": 10, "computed_value": 10}
    assert "covers_all" not in san and "explanation" not in san and "found" not in san


def test_clean_consensus_zero_cost_vs_ungated_ablation() -> None:
    traces = [_trace("42", True) for _ in range(4)]
    port = _MockPort(lambda *_: ("", 10))
    res = solve_problem_v06("p_clean", "Find 6*7.", "42", traces, port)
    assert res["regime"] == "clean"
    assert res["action"] == "clean_pass_through"
    assert res["final_answer"] == "42" and res["final_correct"] is True
    assert res["extra_tokens"] == 0 and len(port.calls) == 0


def test_2a_direct_arbitration_and_allfail_escalation() -> None:
    # 3 votes for wrong "10", 1 vote for right "12"
    traces = [_trace("10", False), _trace("10", False), _trace("10", False), _trace("12", True)]

    def handler(role, mode, prompt, idx):
        assert mode == "fast"
        if role == "probe_2a":
            return (
                "```python\nimport json\n"
                "exact = 3 * 4\n"
                "verdicts = {cid: ('VERIFIED' if str(val) == str(exact) else 'REFUTED') for cid, val in CANDIDATES.items()}\n"
                "print('RESULT_JSON:' + json.dumps({'verdicts': verdicts, 'computed_value': exact, 'witness': {'exact': exact}}))\n"
                "```",
                200,
            )
        if role == "blind_check_refute":
            return (
                "```python\nassert WITNESS['exact'] == 3 * 4\nassert str(WITNESS['exact']) != str(CANDIDATE)\n```",
                140,
            )
        raise AssertionError(f"Unexpected call {role}")

    port = _MockPort(handler)
    res = solve_problem_v06("p_2a", "Compute 3 * 4.", "12", traces, port)
    assert res["regime"] == "2A"
    assert res["action"] == "2a_direct_arbitration"
    assert res["verdict"] == VERDICT_VERIFIED
    assert res["final_answer"] == "12" and res["final_correct"] is True
    assert res["w_to_r"] is True
    assert all(c["role"] != "resolve_32k" for c in port.calls)  # 0 re-solve

    # Bogus 2A override (majority "12" is RIGHT, wrong minority "10" survived) blocked by blind checker!
    traces_ctrl_2a = [_trace("12", True), _trace("12", True), _trace("10", False), _trace("12", True)]

    def handler_bad_2a(role, mode, prompt, idx):
        if role == "probe_2a":
            return (
                "```python\nimport json\n"
                "exact = sum(range(1, 5))\n"
                "verdicts = {'c0': 'REFUTED', 'c1': 'VERIFIED'}\n"
                "print('RESULT_JSON:' + json.dumps({'verdicts': verdicts, 'computed_value': exact, 'witness': {'claimed': exact}}))\n"
                "```",
                180,
            )
        if role == "blind_check_refute":
            return ("```python\nassert WITNESS['claimed'] == 3 * 4\n```", 120)
        raise AssertionError(f"Unexpected call {role}")

    res_blocked = solve_problem_v06("p_2a_ctrl", "Compute 3 * 4.", "12", traces_ctrl_2a, _MockPort(handler_bad_2a))
    assert res_blocked["action"] == "2a_blind_rejected_retain_maj"
    assert res_blocked["final_answer"] == "12" and res_blocked["r_to_w"] is False

    # 2A all-fail -> blind witness checker -> 32k re-solve
    traces_all_wrong = [_trace("10", False), _trace("10", False), _trace("11", False)]

    def handler_esc(role, mode, prompt, idx):
        if role == "probe_2a":
            return (
                "```python\nimport json\n"
                "exact = 3 * 4\n"
                "verdicts = {cid: 'REFUTED' for cid in CANDIDATES}\n"
                "print('RESULT_JSON:' + json.dumps({'verdicts': verdicts, 'witness': {'exact': exact}}))\n"
                "```",
                200,
            )
        if role == "blind_check_refute":
            assert "CANDIDATES" not in prompt
            return (
                "```python\nassert WITNESS['exact'] == 3 * 4\nassert str(WITNESS['exact']) != str(CANDIDATE)\n```",
                180,
            )
        if role == "resolve_32k":
            assert mode == "think"
            return "Correct derivation: \\boxed{12}", 1500
        raise AssertionError(role)

    port_esc = _MockPort(handler_esc)
    res_esc = solve_problem_v06("p_2a_esc", "Compute 3 * 4.", "12", traces_all_wrong, port_esc)
    assert res_esc["action"] == "2a_allfail_2b_resolved"
    assert res_esc["final_answer"] == "12" and res_esc["final_correct"] is True


def test_2b_blind_checker_blocks_r_to_w_and_allows_true_refutation() -> None:
    # Candidate "24" is actually RIGHT, probe falsely claims witness refutes it -> blind checker rejects!
    traces_right = [_trace("24", True), _trace("24", True), _trace(None, False, trunc=True)]

    def handler_false_probe(role, mode, prompt, idx):
        if role == "probe_2b_search":
            return (
                "```python\nimport json\n"
                "val = sum(i for i in range(1, 7)) - 1\n"
                "w = {'n': 4, 'claimed_count': val}\n"
                "print('RESULT_JSON:' + json.dumps({'found': True, 'witness': w}))\n"
                "```",
                200,
            )
        if role == "blind_check_refute":
            # Blind checker checks real constraint 4! == 24 and fails assertion against fake witness!
            return (
                "```python\nimport math\nassert WITNESS['claimed_count'] == math.factorial(WITNESS['n'])\n```",
                180,
            )
        raise AssertionError("Re-solve should NOT run when blind checker fails!")

    res_ctrl = solve_problem_v06("p_ctrl", "Compute 4!.", "24", traces_right, _MockPort(handler_false_probe))
    assert res_ctrl["action"] == "2b_retain_blind_rejected"
    assert res_ctrl["final_answer"] == "24" and res_ctrl["r_to_w"] is False
    assert res_ctrl["probe_exec_successes"] == 2  # Sound AssertionError counts as clean sandbox execution

    # Same setup with ablation w/o Blind Primitive Checker -> triggers R->W!
    def handler_abl(role, mode, prompt, idx):
        if role == "probe_2b_search":
            return (
                "```python\nimport json\n"
                "val = sum(i for i in range(1, 7)) - 1\n"
                "w = {'n': 4, 'claimed_count': val}\n"
                "print('RESULT_JSON:' + json.dumps({'found': True, 'witness': w}))\n"
                "```",
                200,
            )
        if role == "resolve_32k":
            return "Anchored on witness: \\boxed{20}", 1200
        raise AssertionError(role)

    res_abl = solve_problem_v06(
        "p_ctrl", "Compute 4!.", "24", traces_right, _MockPort(handler_abl),
        config=V06Config(abl_no_blind_checker=True),
    )
    assert res_abl["r_to_w"] is True


def test_2c_deadlock_algorithmic_escalation_and_phase1_gates() -> None:
    traces_2c = [_trace(None, False, trunc=True, tok=32000) for _ in range(4)]

    def handler_2c(role, mode, prompt, idx):
        if role == "probe_2c_algo":
            return (
                "```python\nimport json, math\nans = math.comb(6, 3)\n"
                "print('RESULT_JSON:' + json.dumps({'answer': str(ans), 'witness': {'n': 6, 'k': 3, 'val': ans}}))\n"
                "```",
                300,
            )
        if role == "blind_check_confirm":
            return (
                "```python\nimport math\nassert math.comb(WITNESS['n'], WITNESS['k']) == int(CANDIDATE)\n```",
                150,
            )
        raise AssertionError(role)

    res_2c = solve_problem_v06("p_2c", "Compute C(6, 3).", "20", traces_2c, _MockPort(handler_2c))
    assert res_2c["regime"] == "2C"
    assert res_2c["action"] == "2c_algo_blind_verified"
    assert res_2c["final_answer"] == "20" and res_2c["final_correct"] is True

    # Verify metrics & gate evaluator run cleanly
    ev = evaluate_v06_records([res_2c])
    assert ev["accuracy"] == 1.0 and ev["probe_exec_ok_rate"] == 1.0
    gates = evaluate_phase1_gates([res_2c], {"p_2c": "2C-Deadlock"})
    assert "gate1_probe_exec" in gates and "gate4_2b2c_ncg" in gates


def test_all_prompts_format_and_ablation_modes(monkeypatch) -> None:
    import ricl_experiment.ricl_v06.baselines as _v06_baselines  # noqa: F401
    from ricl_experiment.ricl_v06.clients import build_v06_payload
    from ricl_experiment.ricl_v06.prompts import (
        BLIND_CHECKER_CONFIRM_PROMPT,
        BLIND_CHECKER_REFUTE_PROMPT,
        FIX_TRACEBACK_PROMPT,
        GROUNDED_RESOLVE_PROMPT,
        PROBE_2A_PROMPT,
        PROBE_2B_COUNTEREXAMPLE_PROMPT,
        SOLVE_2C_ALGORITHMIC_PROMPT,
    )

    assert "p" in PROBE_2A_PROMPT.format(problem="p", candidates_json="{}")
    assert "p" in PROBE_2B_COUNTEREXAMPLE_PROMPT.format(problem="p", candidate_answer="1", candidate_json='"1"')
    assert "p" in BLIND_CHECKER_REFUTE_PROMPT.format(problem="p", candidate_answer="1", candidate_json='"1"', witness_json="{}")
    assert "p" in BLIND_CHECKER_CONFIRM_PROMPT.format(problem="p", candidate_answer="1", candidate_json='"1"', witness_json="{}")
    assert "p" in SOLVE_2C_ALGORITHMIC_PROMPT.format(problem="p")
    assert "p" in FIX_TRACEBACK_PROMPT.format(problem="p", code="x=1", error="err")
    assert "p" in GROUNDED_RESOLVE_PROMPT.format(problem="p", falsified_answer="1", witness_json="{}")

    # Payload checks for DeepSeek (disabled), Qwen3.8 (thinking_budget), GLM (low)
    p_ds = build_v06_payload(model="deepseek-v4.1-flash", host="eo.aigcpro.org", messages=[{"role": "user", "content": "hi"}], mode="fast")
    assert p_ds["thinking"] == {"type": "disabled"} and p_ds["max_tokens"] == 3072
    p_qw = build_v06_payload(model="qwen3.8-flash", host="tokenrhythm.studio", messages=[{"role": "user", "content": "hi"}], mode="think")
    assert p_qw["thinking_budget"] == 24576 and p_qw["max_tokens"] == 8192
    p_glm = build_v06_payload(model="glm-5.3-flash", host="tokenrhythm.studio", messages=[{"role": "user", "content": "hi"}], mode="fast")
    assert p_glm["reasoning_effort"] == "low"

    # Ablation w/o 2C escalation abstains cleanly
    traces_2c = [_trace(None, False, trunc=True, tok=32000) for _ in range(4)]
    res_no2c = solve_problem_v06("p_no2c", "Find x", "5", traces_2c, _MockPort(lambda *_: ("", 0)), config=V06Config(abl_no_2c_escalation=True))
    assert res_no2c["action"] == "2c_abstained_no_escalation" and res_no2c["final_answer"] is None

    # Ablation w/o Censoring Gate forces clean consensus through probe
    clean_traces = [_trace("42", True) for _ in range(4)]
    called = []
    def h_nogate(role, mode, prompt, idx):
        called.append(role)
        return ("```python\nimport json\nexact = sum(range(1, 5))\nprint('RESULT_JSON:' + json.dumps({'found': False, 'witness': None}))\n```", 150)
    res_nogate = solve_problem_v06("p_clean", "Find x", "42", clean_traces, _MockPort(h_nogate), config=V06Config(abl_no_gate=True))
    assert res_nogate["action"] == "2b_retain_no_witness" and called == ["probe_2b_search"]


def test_stage_a_engineering_and_audit_fixes() -> None:
    from ricl_experiment.care_study.datasets import CareProblem
    from ricl_experiment.ricl_v06.baselines import (
        evaluate_budget_matched_resample,
        evaluate_care_scale_baselines,
        evaluate_sc_from_pool,
    )
    from ricl_experiment.ricl_v06.prompts import EMPTY_CODE_RETRY_PROMPT

    assert "original_prompt" in EMPTY_CODE_RETRY_PROMPT

    # 1. Unclosed code-block extraction + single empty_code retry
    unclosed = "```python\nimport math\nx = math.factorial(4)\nprint(x)"
    assert "math.factorial(4)" in extract_code_from_response(unclosed)

    calls_seen = []

    def handler_empty_retry(role, mode, prompt, idx):
        calls_seen.append(role)
        if role == "probe_2a":
            return "Here is my prose without a code block.", 120
        if role == "probe_2a_fix":
            return (
                "```python\nimport json\n"
                "val = sum(3 for _ in range(4))\n"
                "verdicts = {'c0': 'REFUTED', 'c1': 'VERIFIED'}\n"
                "print('RESULT_JSON:' + json.dumps({'verdicts': verdicts, 'computed_value': val, 'witness': {'exact': val}}))\n"
                "```",
                140,
            )
        if role == "blind_check_refute":
            return "```python\nassert WITNESS['exact'] == 3 * 4 and str(CANDIDATE) != '12'\n```", 100
        raise AssertionError(role)

    traces_2a = [_trace("10", False), _trace("10", False), _trace("12", True)]
    res_retry = solve_problem_v06("p_retry", "Compute 3*4.", "12", traces_2a, _MockPort(handler_empty_retry))
    assert calls_seen == ["probe_2a", "probe_2a_fix", "blind_check_refute"]
    assert res_retry["final_answer"] == "12" and res_retry["w_to_r"] is True
    # No uncalibrated 0.80 / 0.85 boost (gate care_conf for 2/3 vs 1/3 is 0.5 + 0.5*(1/3) = 0.666667)
    assert res_retry["final_confidence"] < 0.75

    # 2. Three-valued verdicts: forbid UNKNOWN / booleans / missing / partial keys from passing as VERIFIED
    assert parse_three_valued_verdict("VERIFIED") == VERDICT_VERIFIED
    assert parse_three_valued_verdict("REFUTED") == VERDICT_REFUTED
    for raw_v in (True, False, None, "", "unknown", "unable_to_refute", "error"):
        assert parse_three_valued_verdict(raw_v) == VERDICT_UNKNOWN

    def handler_unknown(role, mode, prompt, idx):
        if role == "probe_2a":
            return (
                "```python\nimport json\n"
                "x = sum([1, 1])\n"
                "print('RESULT_JSON:' + json.dumps({'verdicts': {'c0': 'REFUTED', 'c1': True}, 'witness': {'x': x}}))\n"
                "```",
                120,
            )
        raise AssertionError(f"Should not call blind checker/resolve on UNKNOWN verdict: {role}")

    res_unk = solve_problem_v06("p_unk", "Compute 3*4.", "12", traces_2a, _MockPort(handler_unknown))
    assert res_unk["verdict"] == VERDICT_UNKNOWN
    assert res_unk["action"] == "2a_unknown_retain_maj"
    assert res_unk["final_answer"] == "10"

    # 3. 2C blind-check failure and missing witness must abstain cleanly (no accepting unverified candidate)
    traces_2c = [_trace(None, False, trunc=True, tok=32000) for _ in range(4)]

    def handler_2c_reject(role, mode, prompt, idx):
        if role == "probe_2c_algo":
            return (
                "```python\nimport json, math\nx = math.factorial(3)\n"
                "print('RESULT_JSON:' + json.dumps({'answer': '99', 'witness': {'x': x}}))\n```",
                150,
            )
        if role == "blind_check_confirm":
            return "```python\nassert WITNESS['x'] == int(CANDIDATE)\n```", 100
        raise AssertionError(role)

    res_2c_rej = solve_problem_v06("p_2c_rej", "Compute 2+2.", "4", traces_2c, _MockPort(handler_2c_reject))
    assert res_2c_rej["action"] == "2c_algo_blind_rejected_abstain"
    assert res_2c_rej["verdict"] == VERDICT_REFUTED
    assert res_2c_rej["final_answer"] is None and res_2c_rej["final_confidence"] == 0.0 and res_2c_rej["witness_used"] is None

    # 4. Unified answer normalization & clustering across SC and summarize_initial_pool
    prob = CareProblem("p_norm", "p_norm", "omni_math", "diff_7", "test", "Find x", r"\frac{1}{4}")
    norm_pool = {
        "p_norm": [
            _trace(r"\frac14", False, tok=1000),  # stale False on disk must not corrupt unified grading
            _trace(r"\displaystyle \frac{2}{8}", True, tok=1000),
            _trace(r"f(x) = \frac{1}{4}", False, tok=1000),
            _trace(r"\frac14", False, tok=1000),
        ]
    }
    g_norm = summarize_initial_pool(norm_pool["p_norm"], k0=4, problem_id="p_norm", reference_answer=r"\frac{1}{4}")
    assert g_norm["regime"] == "clean" and g_norm["majority_correct"] is True
    sc_norm = evaluate_sc_from_pool([prob], norm_pool, k=4, condition="SC_K4")
    assert sc_norm[0]["final_correct"] is True

    # 5. Strict equal-budget Resample_Matched (no forced overshoot) + zero label leakage in CARE-Scale
    prob_b = CareProblem("p_b", "p_b", "beyondaime", "h", "test", "Find x", "42")
    pool_b = {
        "p_b": [
            {**_trace("10", False, tok=2000), "sample_idx": 0},
            {**_trace("10", False, tok=2000), "sample_idx": 1},
            {**_trace("10", False, tok=2000), "sample_idx": 2},
            {**_trace("10", False, tok=2000), "sample_idx": 3},
            {**_trace("42", True, tok=25000), "sample_idx": 4},
        ]
    }
    # Budget allows only +2000 extra tokens (total 10000); 25000 trace must NOT be force-appended!
    res_matched = evaluate_budget_matched_resample([prob_b], pool_b, {"p_b": 10000}, k0=4)
    assert res_matched[0]["total_tokens"] == 8000 and res_matched[0]["n_rollouts_used"] == 4

    care_bl = evaluate_care_scale_baselines([prob_b], pool_b, k0=2, k_max=5)
    naive_r = care_bl["Naive-EarlyStop"][0]
    care_r = care_bl["CARE-Scale-Fixed"][0]
    assert naive_r["final_correct"] is False and naive_r["final_answer"] == "10" and naive_r["final_confidence"] == 1.0
    assert care_r["final_correct"] is False and care_r["final_answer"] == "10" and care_r["final_confidence"] == 1.0

    # 6. Strict Phase 1 gates reject missing baselines, untriggered canaries, or missing 2C slice
    rec_base = {
        "problem_id": "p_2b", "regime": "2B", "w_to_r": True, "r_to_w": False,
        "final_correct": True, "probe_exec_attempts": 1, "probe_exec_successes": 1,
        "calls": [{"role": "probe_2b_search", "total_tokens": 1200}], "total_tokens": 5000, "extra_tokens": 1200,
        "initial_majority_correct": False, "final_confidence": 0.6,
    }
    gates_incomplete = evaluate_phase1_gates([rec_base], {"p_2b": "2B-Wrong"})
    assert gates_incomplete["all_gates_green"] is False
    assert gates_incomplete["gate2_zero_r_to_w"]["passed"] is False
    assert gates_incomplete["gate3_2a_arbitration"]["passed"] is False
    assert gates_incomplete["gate4_2b2c_ncg"]["passed_2c"] is False and gates_incomplete["gate4_2b2c_ncg"]["passed"] is False


def test_stage_b_arms_and_ledger() -> None:
    from ricl_experiment.care_study.datasets import CareProblem
    from ricl_experiment.ricl_v06.stage_b import run_stage_b_arm_problem

    prob = CareProblem("p_sb", "p_sb", "beyondaime", "h", "test", "Compute 3 * 4.", "12")
    traces_2a = [
        {**_trace("10", False, tok=1000), "response_text": "Claim 2*5=10.\\boxed{10}"},
        {**_trace("12", True, tok=4000), "response_text": "Since 3*4=12.\\boxed{12}"},
        {**_trace("13", False, tok=4000), "response_text": "Claim 13.\\boxed{13}"},
        {**_trace(None, False, trunc=True, tok=32000), "response_text": ""},
    ]

    # B0: zero intervention, zero API calls
    b0 = run_stage_b_arm_problem("B0", prob, traces_2a, _MockPort(lambda *a: ("", 0)), k0=4)
    assert b0["extra_tokens"] == 0 and b0["final_answer"] == "10" and b0["final_correct"] is False

    # B1_capped: new CoT breaks majority only when valid; length truncation ignored
    b1_ok = run_stage_b_arm_problem(
        "B1_capped", prob, traces_2a,
        _MockPort(lambda role, *a: ("3*4=12. \\boxed{12}", 250)), k0=4,
    )
    assert b1_ok["extra_tokens"] == 350 and b1_ok["w_to_r"] is True

    # B2 & B2_summary: ledger bills extraction_tokens + text critic, 3-valued verdict required
    def handler_b2(role, mode, prompt, idx):
        if role == "extract_b5_summary":
            return "- c0 claims 2*5\n- c1 claims 3*4=12", 180
        return 'Check 3*4=12.\nRESULT_JSON:{"verdicts": {"c0": "REFUTED", "c1": "VERIFIED"}, "reason": "exact"}', 90

    b2s = run_stage_b_arm_problem("B2_summary", prob, traces_2a, _MockPort(handler_b2), k0=4)
    assert b2s["w_to_r"] is True and b2s["verdict"] == VERDICT_VERIFIED
    assert b2s["ledger"]["extraction_tokens"] == 280
    assert b2s["extra_tokens"] == 280 + 190

    # B5 + blind checker rejection must retain initial majority and account checker_tokens
    def handler_b5(role, mode, prompt, idx):
        if role == "extract_b5_summary":
            return "- c0: 10\n- c1: 12", 150
        if role == "probe_b5":
            return (
                "```python\nimport json\nval = sum(3 for _ in range(4))\n"
                "verdicts = {'c0': 'REFUTED', 'c1': 'VERIFIED'}\n"
                "print('RESULT_JSON:' + json.dumps({'verdicts': verdicts, 'computed_value': val, 'witness': {'val': val}}))\n"
                "```",
                200,
            )
        raise AssertionError(role)

    b5_ok = run_stage_b_arm_problem("B5", prob, traces_2a, _MockPort(handler_b5), k0=4)
    assert b5_ok["w_to_r"] is True and b5_ok["ledger"]["extraction_tokens"] == 250
    assert b5_ok["extra_tokens"] == 250 + 300

    b5_rej = run_stage_b_arm_problem(
        "B5", prob, traces_2a, _MockPort(handler_b5), k0=4,
        blind_client=_MockPort(lambda *a: ("```python\nx = sum(range(3))\nassert x == 999, 'reject'\n```", 80)),
    )
    assert b5_rej["action"] == "b5_2a_blind_rejected_retain_maj"
    assert b5_rej["final_answer"] == "10" and b5_rej["final_correct"] is False
    assert b5_rej["blind_checked"] is True and b5_rej["blind_passed"] is False
    assert b5_rej["ledger"]["checker_tokens"] == 180


def test_v07_audit_deconfounding_and_cea() -> None:
    from ricl_experiment.care_study.datasets import CareProblem
    from ricl_experiment.ricl_v06.v07_audit import (
        build_2a_problem_pack,
        extract_frozen_blind_summary,
        extract_structured_excerpt,
        render_cea_evidence_block,
        run_cea_variant_problem,
        run_genselect_problem,
        run_math_src_problem,
        summarize_cea_sensitivity,
    )

    # 1. Head + highest-math-density middle + tail keeps late proof equations instead of prefix truncation
    long_text = ("Intro words. " * 140) + " KEY FORMULA: x^2 + y^2 = 25 and z = 5. " + ("Tail check x=3, y=4 \\boxed{12}.")
    ex, st = extract_structured_excerpt(long_text, max_chars=400)
    assert st["truncated"] == 1 and "KEY FORMULA" in ex and "\\boxed{12}" in ex

    # 2. Candidate shuffling breaks majority-first (`c0`) ordering confound deterministically
    prob = CareProblem("p_v07_001", "p_v07_001", "beyondaime", "h", "test", "Find 3*4.", "12")
    traces = [
        {**_trace("10", False, tok=1000), "sample_idx": 0, "response_text": "Claim 2*5=10. \\boxed{10}"},
        {**_trace("10", False, tok=1000), "sample_idx": 1, "response_text": "Same wrong claim 2*5=10. \\boxed{10}"},
        {**_trace("10", False, tok=1000), "sample_idx": 2, "response_text": "Also 10. \\boxed{10}"},
        {**_trace("12", True, tok=1500), "sample_idx": 3, "response_text": "Check: 3*4 = 12, boundary n=3 valid. \\boxed{12}"},
    ]
    pack = build_2a_problem_pack(prob, traces, k0=4)
    assert pack is not None and pack.vote_bucket == "3_1" and pack.is_minright is True
    assert pack.maj_ans == "10" and len(pack.true_cids) == 1

    # 3. Frozen blind summary + length-bounded Placebo vs Evidence mask + vote/order counterfactuals
    def _mock_handler(role, mode, prompt, idx):
        if role == "v07_freeze_summary":
            assert "votes=" not in prompt
            cdict = {
                cid: {
                    "method": f"Method overview text for {cid} solving the competition problem via algebraic framing.",
                    "pivotal_math": "Exact product 3 * 4 = 12." if cid in pack.true_cids else "Wrong claim 2 * 5 = 10.",
                    "boundary_check": "Verified integers 3 and 4 directly." if cid in pack.true_cids else "Fails factor check 3*4.",
                }
                for cid in pack.blind_cids
            }
            return json.dumps({"candidates": cdict, "divergence_point": "Disagreement on 3*4 vs 2*5."}), 120
        if role.startswith("cea_"):
            win = pack.true_cids[0]
            if "votes=" in prompt and f"{pack.maj_cid} | votes=3/4" in prompt:
                # Simulate bandwagon flip under majority vote bias
                verdicts = {c: ("VERIFIED" if c == pack.maj_cid else "REFUTED") for c in pack.blind_cids}
                return f'Follow maj\nRESULT_JSON:{{"verdicts": {json.dumps(verdicts)}, "best_cid": "{pack.maj_cid}", "flaw_cite": "", "reason": "maj"}}', 80
            verdicts = {c: ("VERIFIED" if c == win else "REFUTED") for c in pack.blind_cids}
            return f'Math wins\nRESULT_JSON:{{"verdicts": {json.dumps(verdicts)}, "best_cid": "{win}", "flaw_cite": "2*5 != 3*4", "reason": "math"}}', 80
        if role.startswith("genselect_"):
            win = pack.true_cids[0]
            verdicts = {c: ("VERIFIED" if c == win else "REFUTED") for c in pack.blind_cids}
            return f'RESULT_JSON:{{"verdicts": {json.dumps(verdicts)}, "best_cid": "{win}", "flaw_cite": "wrong prod", "reason": "ok"}}', 150
        if role == "src_see":
            return "1. Check arithmetic product. 2. Check integer inputs.", 60
        if role == "src_compare":
            win = pack.true_cids[0]
            return f'RESULT_JSON:{{"winner": "{win}", "loser_refuted": true, "flaw_cite": "2*5!=12", "reason": "sound"}}', 70
        raise AssertionError(role)

    port = _MockPort(_mock_handler)
    frozen = extract_frozen_blind_summary(pack, port)
    assert frozen["parse_ok"] is True

    txt_base, ord_base, vt_base = render_cea_evidence_block(frozen, pack, "CEA_Base")
    txt_swap, ord_swap, _ = render_cea_evidence_block(frozen, pack, "CEA_OrderSwap")
    txt_evid, _, _ = render_cea_evidence_block(frozen, pack, "CEA_EvidenceMask")
    txt_plac, _, _ = render_cea_evidence_block(frozen, pack, "CEA_PlaceboMask")
    _, _, vt_maj = render_cea_evidence_block(frozen, pack, "CEA_Vote_MajBoost")
    _, _, vt_alt = render_cea_evidence_block(frozen, pack, "CEA_Vote_AltBoost")

    assert vt_base is None and "votes=" not in txt_base and len(txt_swap) == len(txt_base)
    assert ord_swap == list(reversed(ord_base))
    assert vt_maj[pack.maj_cid] == 3 and vt_alt[pack.true_cids[0]] == 3
    assert len(txt_plac) <= len(txt_evid) < len(txt_base)
    assert "Exact product 3 * 4 = 12." in txt_plac and "Exact product 3 * 4 = 12." not in txt_evid
    assert "Disagreement on 3*4 vs 2*5." not in txt_evid

    r_base = run_cea_variant_problem("CEA_Base", pack, frozen, port)
    r_maj = run_cea_variant_problem("CEA_Vote_MajBoost", pack, frozen, port)
    assert r_base["w_to_r"] is True and r_maj["final_correct"] is False
    assert r_base["eldgr_w_to_r"] is True
    sens = summarize_cea_sensitivity([r_base], [r_maj], name="MajBoost vs Base")
    assert sens["cid_flips"] == 1 and sens["flip_rate"] == 1.0

    r_gs = run_genselect_problem(pack, port, mode="fast")
    r_src = run_math_src_problem(pack, frozen, port)
    assert r_gs["w_to_r"] is True and r_src["w_to_r"] is True

    # 4. Unparseable Math_SRC output must fall back to majority-vote candidate rather than blind_cids[0]
    bad_src_port = _MockPort(lambda role, *a: ("1. check", 20) if role == "src_see" else ("truncated no json", 40))
    r_src_bad = run_math_src_problem(pack, frozen, bad_src_port)
    assert r_src_bad["parse_ok"] is False and r_src_bad["final_answer"] == pack.maj_ans


