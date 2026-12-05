"""Unit tests for RiCL-v0.6 core gating, asymmetric falsification, blind checker, and ablations."""

from __future__ import annotations

import json

from ricl_experiment.ricl_v06 import (
    V06CallRecord,
    V06Config,
    audit_v06_script,
    run_v06_sandbox,
    sanitize_witness_payload,
    solve_problem_v06,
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
                "verdicts = {cid: (str(val) == str(exact)) for cid, val in CANDIDATES.items()}\n"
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
                "verdicts = {'c0': False, 'c1': True}\n"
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
                "verdicts = {cid: False for cid in CANDIDATES}\n"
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
