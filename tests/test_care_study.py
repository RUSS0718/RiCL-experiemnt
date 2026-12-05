"""Unit tests for isolated CARE + CARE-Scale package."""

from __future__ import annotations

from ricl_experiment.care_study.care_metrics import (
    _trace_weights_for_method,
    compute_care_score,
    evaluate_calibration_mc,
    simulate_trace_at_cap,
)
from ricl_experiment.care_study.care_scale import (
    _run_problem_care_scale_escalation,
    _run_problem_care_scale_fixed,
    _run_problem_entropy_dynamic,
    _run_problem_naive_early_stop,
    evaluate_care_scale_mc,
)
from ricl_experiment.care_study.datasets import load_care_splits
from ricl_experiment.care_study.pool_builder import normalize_care_answer
from ricl_experiment.motivation_v5.grading import is_answer_correct


def test_normalize_care_answer() -> None:
    assert normalize_care_answer(r"204\text{ minutes}") == "204"
    assert normalize_care_answer("I=4") == "4"
    assert normalize_care_answer("2{,}036{,}216{,}432") == "2036216432"
    assert normalize_care_answer(r"\text{impossible}") == r"\text{impossible}"
    assert normalize_care_answer("") is None
    for raw, expected in ((r"336^{\circ}", "336"), (r"17.5\%", "17.5"), (r"\(n = 3\)", "3"),
                          (r"\dfrac{1}{2}", r"\frac{1}{2}")):
        assert normalize_care_answer(raw) == expected
        assert is_answer_correct("fixture", raw, expected)


def test_care_splits_zero_leakage() -> None:
    splits = load_care_splits()
    assert len(splits["dev60"]) == 60
    assert len(splits["aime60"]) == 60
    assert len(splits["beyondaime100"]) == 100
    assert len(splits["omnimath150"]) == 150
    assert len(splits["hard310"]) == 310
    assert len(splits["all370"]) == 370
    assert len(splits["smoke6"]) == 6

    dev_ids = {p.problem_id for p in splits["dev60"]}
    hard_ids = {p.problem_id for p in splits["hard310"]}
    dev_gids = {p.question_group_id for p in splits["dev60"]}
    hard_gids = {p.question_group_id for p in splits["hard310"]}
    assert len(dev_ids & hard_ids) == 0
    assert len(dev_gids & hard_gids) == 0


def test_prefix_simulator_8k_16k_32k() -> None:
    full = {
        "problem_id": "aime_2024__1",
        "prompt_tokens": 100,
        "reasoning_tokens": 12000,
        "output_tokens": 18000,
        "completion_tokens": 6000,
        "total_tokens": 18100,
        "is_length_truncated": False,
        "is_parse_or_exec_empty": False,
        "extracted_answer": "42",
        "correct": True,
        "response_text": "Step 1: derive X. " * 200 + "Therefore \\boxed{42}.",
    }
    sim_16k = simulate_trace_at_cap(full, 16384)
    assert sim_16k["is_length_truncated"] is True
    assert sim_16k["output_tokens"] == 16384
    assert sim_16k["extracted_answer"] is None

    sim_32k = simulate_trace_at_cap(full, 32768)
    assert sim_32k["is_length_truncated"] is False
    assert sim_32k["extracted_answer"] == "42"
    assert sim_32k["correct"] is True


def test_care_score_unweighted_and_weighted_bounds() -> None:
    traces = [
        {"extracted_answer": "10", "correct": True, "is_length_truncated": False, "is_parse_or_exec_empty": False},
        {"extracted_answer": "10", "correct": True, "is_length_truncated": False, "is_parse_or_exec_empty": False},
        {"extracted_answer": "20", "correct": False, "is_length_truncated": False, "is_parse_or_exec_empty": False},
        {"extracted_answer": None, "correct": False, "is_length_truncated": True, "is_parse_or_exec_empty": False},
    ]
    sc = compute_care_score(traces, lam=0.5)
    assert sc["k_total"] == 4 and sc["k_valid"] == 3 and sc["m_trunc"] == 1 and sc["m_err"] == 0
    assert abs(sc["upper_margin"] - 0.25) < 1e-6  # (2 - 1)/4
    assert abs(sc["lower_margin"] - 0.0) < 1e-6   # (2 - 1 - 1)/4
    assert abs(sc["care_delta"] - 0.125) < 1e-6   # (2 - 1 - 0.5)/4
    assert abs(sc["naive_score"] - 2.0 / 3.0) < 1e-5

    weighted = compute_care_score(traces, weights=[0.9, 0.9, 0.2, 1.0], lam=0.5)
    assert weighted["upper_margin"] == 0.4
    assert weighted["care_delta"] == 0.275
    assert compute_care_score(traces[:2], weights=[0.0, 0.4])["naive_score"] == 0.2


def test_confidence_weights_keep_native_zero_and_single_cluster_scale() -> None:
    traces = [{"problem_id": "p", "sample_idx": 0, "extracted_answer": "3"}]
    cisc = _trace_weights_for_method(traces, method="CISC", cisc_map={("p", 0): 23})
    risc = _trace_weights_for_method(traces, method="Cross-RISC", risc_map={("p", "3"): 0.0})
    assert cisc == [0.23]
    assert risc == [0.0]
    assert compute_care_score(traces, weights=cisc)["naive_score"] == 0.23
    assert compute_care_score(traces, weights=risc)["naive_score"] == 0.0


def test_care_scale_left_tail_and_right_tail_gates() -> None:
    # 1-survivor wrong consensus + 1 truncation followed by 6 correct answers -> Naive Early-Stop falls into trap!
    trap_pool = [
        {"problem_id": "p_trap", "sample_idx": 0, "question_group_id": "p_trap", "extracted_answer": "99", "correct": False, "is_length_truncated": False, "is_parse_or_exec_empty": False, "output_tokens": 3000, "reasoning_tokens": 2000, "total_tokens": 3100, "response_text": "\\boxed{99}"},
        {"problem_id": "p_trap", "sample_idx": 1, "question_group_id": "p_trap", "extracted_answer": None, "correct": False, "is_length_truncated": True, "is_parse_or_exec_empty": False, "output_tokens": 16384, "reasoning_tokens": 16384, "total_tokens": 16484, "response_text": ""},
    ] + [
        {"problem_id": "p_trap", "sample_idx": i, "question_group_id": "p_trap", "extracted_answer": "42", "correct": True, "is_length_truncated": False, "is_parse_or_exec_empty": False, "output_tokens": 4000, "reasoning_tokens": 3000, "total_tokens": 4100, "response_text": "\\boxed{42}"}
        for i in range(2, 10)
    ]
    ok_naive, tok_naive = _run_problem_naive_early_stop(trap_pool, tau_naive=0.85, k_min=2, k_max=10)
    ok_care, tok_care = _run_problem_care_scale_fixed(trap_pool, tau_stop=0.5, k_0=2, k_max=10)
    assert ok_naive is False and tok_naive == 19584  # Naive stopped wrongly at k=2!
    assert ok_care is True and tok_care > tok_naive   # CARE-Scale kept sampling and recovered "42"!

    # Right-tail Q5 quagmire: initial k_0=2 traces truncated at 16k; vertical escalation rescues via 32k!
    q5_pool = [
        {"problem_id": "p_q5", "sample_idx": 0, "question_group_id": "p_q5", "extracted_answer": None, "correct": False, "is_length_truncated": True, "is_parse_or_exec_empty": False, "output_tokens": 32768, "reasoning_tokens": 32768, "total_tokens": 32868, "response_text": ""},
        {"problem_id": "p_q5", "sample_idx": 1, "question_group_id": "p_q5", "extracted_answer": None, "correct": False, "is_length_truncated": True, "is_parse_or_exec_empty": False, "output_tokens": 32768, "reasoning_tokens": 32768, "total_tokens": 32868, "response_text": ""},
    ] + [
        {"problem_id": "p_q5", "sample_idx": i, "question_group_id": "p_q5", "extracted_answer": "7", "correct": True, "is_length_truncated": False, "is_parse_or_exec_empty": False, "output_tokens": 22000, "reasoning_tokens": 18000, "total_tokens": 22100, "response_text": "\\boxed{7}"}
        for i in range(2, 10)
    ]
    _, tok_ent = _run_problem_entropy_dynamic(q5_pool, k_0=2, k_max=10)
    _, tok_care_fixed = _run_problem_care_scale_fixed(q5_pool, tau_stop=0.5, k_0=2, k_max=10)
    ok_esc, _ = _run_problem_care_scale_escalation(q5_pool, tau_stop=0.5, k_0=2, k_max=10, base_cap=16384, escalate_k=2)
    assert tok_care_fixed < tok_ent  # CARE-Scale Fixed saves tokens vs Entropy dumping k_max into Q5
    assert ok_esc is True            # Vertical escalation solves at 32k even though 16k truncated

    # Smoke test MC evaluators run cleanly
    pools = {"p_trap": trap_pool[:8], "p_q5": q5_pool[:8]}
    cal_m = evaluate_calibration_mc(pools, method="SC", k_sub=4, n_perms=5)
    sc_m = evaluate_care_scale_mc(pools, k_max=8, n_perms=5)
    assert "care_aurc" in cal_m and "CARE-Scale-Escalation" in sc_m


def test_quintile_flow_and_pillar2_relaxed_sandbox() -> None:
    from ricl_experiment.care_study.care_scale import compute_quintile_budget_flow
    from ricl_experiment.care_study.intervention_32k import run_relaxed_python, summarize_pillar2

    res_ok = run_relaxed_python("from sympy import *\nx = Symbol('x')\nprint(solve(x**2 - 9, x))")
    assert res_ok["exec_ok"] is True and "-3" in res_ok["stdout"]

    res_bad = run_relaxed_python("import os\nprint(os.listdir('.'))")
    assert res_bad["exec_ok"] is False and res_bad["error"] == "forbidden_io_or_sys_call"

    pools = {}
    for i in range(10):
        trunc = i >= 6
        pools[f"p_{i}"] = [
            {
                "problem_id": f"p_{i}",
                "sample_idx": s,
                "question_group_id": f"p_{i}",
                "extracted_answer": None if trunc else "1",
                "correct": not trunc,
                "is_length_truncated": trunc,
                "is_parse_or_exec_empty": False,
                "output_tokens": 32768 if trunc else 2000,
                "reasoning_tokens": 32768 if trunc else 1500,
                "total_tokens": 32868 if trunc else 2100,
                "response_text": "" if trunc else "\\boxed{1}",
            }
            for s in range(8)
        ]
    flow = compute_quintile_budget_flow(pools, tau_stop=0.5, k_0=2, k_max=8)
    assert len(flow["quintiles"]) == 5
    # In Q5 (truncated), Entropy-Dynamic allocates much higher share than CARE-Scale-Fixed
    q5 = flow["quintiles"][-1]["policies"]
    assert q5["Entropy-Dynamic"]["tokens"] > q5["CARE-Scale-Fixed"]["tokens"]

    p2_sum = summarize_pillar2([
        {
            "problem_id": "x1",
            "obs_state": "S1_code_failure",
            "had_correct_route": True,
            "arm_a_resample_32k": {"ok": True, "tokens": 5000, "anchored_bad": False},
            "arm_b_patch_32k": {"ok": False, "tokens": 6000, "anchored_bad": True},
            "arm_c_verify16_resolve16": {"ok": False, "tokens": 8000, "verify_exec_ok": True, "anchored_bad": False},
        }
    ])
    assert p2_sum["verify_exec_ok_rate"] == 1.0
    assert p2_sum["good_route_lost_count"]["B"] == 1


def test_care_client_round_robin_key_rotation(monkeypatch) -> None:
    from ricl_experiment.care_study.client_pool import CareSSEClient

    monkeypatch.setenv("TEST_K1", "val1")
    monkeypatch.setenv("TEST_K2", "val2")
    monkeypatch.setenv("TEST_K3", "val3")
    client = CareSSEClient(model="glm-5.3-flash", key_names=("TEST_K1", "TEST_K2", "TEST_K3"))
    seq = [client._acquire_key()[0] for _ in range(4)]
    assert seq == ["TEST_K1", "TEST_K2", "TEST_K3", "TEST_K1"]
