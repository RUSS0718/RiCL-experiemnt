"""Cover the Track 1 salvage handoff and its shared request reservation."""

import json
import os
import unittest
from decimal import Decimal
from typing import Self
from unittest.mock import patch

from ricl_experiment.runtime.providers.chat_completions import (
    ChatCompletionReply,
    ProviderConfigurationError,
    ProviderProtocolError,
    _opener_for_url,
    post_chat_completion,
    validate_local_vllm_url,
)
from ricl_experiment.runtime.providers.track1 import Track1Provider
from ricl_experiment.runtime.track1 import (
    Candidate,
    _answers_equivalent,
    _parse_review_payload,
    _public_answer,
    _review_and_extract,
    _selection,
    solve,
)
from ricl_experiment.runtime.track1_budget import SharedBudget
from ricl_experiment.runtime.track1_scheduler import (
    RouteState,
    Track1SharedState,
    select_aprs_action,
)
from ricl_experiment.runtime.track1_verification import (
    L1_EVIDENCE,
    L1_FALSIFIED,
    L1_PROVED,
    L1_UNCHECKABLE,
    L1_WEAK_PASS,
    Lemma,
    check_assertion,
    check_assertion_tiered,
    is_transferable_fact,
    json_object,
    l1_tier_to_legacy,
    lemma_graph,
    prune_graph,
)


class Track1Tests(unittest.TestCase):
    def test_l2_salvage_uses_source_quote_instead_of_extractor_paraphrase(self):
        source = "The sum of the two residues is even."
        node = {"id": "L1", "step": 1, "claim": "Both residues are even.",
                "source_quote": source, "premises": [], "global_scope": True}
        graph = lemma_graph(json.dumps({"lemmas": [node]}), (source,))
        self.assertEqual(graph.nodes[0].claim, source)
        self.assertTrue(graph.nodes[0].matches_source)
        graph = lemma_graph(json.dumps({"lemmas": [node | {"source_quote": "Both are even."}]}),
                            (source,))
        self.assertFalse(graph.nodes[0].matches_source)

    def test_extraction_accepts_a_sparse_graph_and_reports_redacted_shape_errors(self):
        lemma = {"id": "L1", "step": 1, "claim": "Private fixture claim.", "premises": []}
        steps = (lemma["claim"],)
        parsed = lemma_graph(json.dumps({"lemmas": [lemma]}), steps)
        self.assertEqual((parsed.outcome, parsed.node_count, len(parsed.nodes)), ("parsed", 1, 1))
        for changes, expected in (
            ({"id": "unexpected"}, "node_id"),
            ({"step": 2}, "source_step"),
            ({"premises": ["L9"]}, "premise_shape"),
        ):
            with self.subTest(expected=expected):
                rejected = lemma_graph(json.dumps({"lemmas": [lemma | changes]}), steps)
                self.assertEqual((rejected.outcome, rejected.node_count, rejected.rejected_node),
                                 (expected, 1, 1))
                self.assertEqual(rejected.nodes, ())
                self.assertNotIn(lemma["claim"], repr(rejected))

    def test_official_profile_pins_destination_model_and_rates(self):
        with (
            patch.dict(os.environ, {
                "BASE_URL": "https://api.deepseek.com", "MODEL": "deepseek-flash", "API_KEY": "fixture",
            }),
        ):
            provider = Track1Provider.from_environment(16384, "none")
            with patch.dict(os.environ, {"MODEL": "deepseek-v4.1-flash"}), self.assertRaises(ProviderConfigurationError):
                Track1Provider.from_environment(16384, "none")
        with patch("ricl_experiment.runtime.providers.track1.post_chat_completion") as post:
            provider.complete("fixture", json_mode=True, max_output_tokens=2048)
        self.assertEqual(post.call_args.args[0], "https://api.deepseek.com/chat/completions")
        self.assertEqual(post.call_args.kwargs["payload"]["model"], "deepseek-flash")
        self.assertEqual(provider.estimated_cost(1000, 1000), Decimal("0.0015"))

    def test_salvage_injects_labeled_independent_lemmas_under_auxiliary_caps(self):
        initial = (
            "**Step 1:** We compute lcm(6, 8) = 24.\n"
            "### Step 2: Every solution lies in a single residue class.\n"
            "Step 3: The route assumes an odd parameter.\n"
            "Step 4: The two counts are equal.\n"
            "Step 5: We divide by zero.\n"
            "Step 6: There are exactly three solutions.\nFinal answer: 3"
        )
        fused_review = {
            "verdict": "fail",
            "first_error": 5,
            "valid_prefix": 4,
            "lemmas": [
                {"id": "L1", "step": 1, "claim": "lcm(6, 8) = 24", "premises": [],
                 "global_scope": True, "check": {"step": 1, "lhs": "lcm(6, 8)", "rhs": "24"}},
                {"id": "L2", "step": 2, "claim": "Every solution lies in a single residue class.",
                 "premises": [], "global_scope": True},
                {"id": "L3", "step": 3, "claim": "The route assumes an odd parameter.",
                 "premises": [], "global_scope": False},
                {"id": "L4", "step": 4, "claim": "The two counts are equal.",
                 "premises": ["L3"], "global_scope": True},
                {"id": "L5", "step": 6, "claim": "There are exactly three solutions.",
                 "premises": [], "global_scope": True},
                {"id": "L6", "step": 2, "claim": "There is exactly one solution.",
                 "premises": [], "global_scope": True},
                {"id": "L7", "step": 3, "claim": "2 + 2 = 5", "premises": [],
                 "global_scope": True, "check": {"step": 3, "lhs": "2 + 2", "rhs": "5"}},
                {"id": "L8", "step": 4, "claim": "The two counts are equal.",
                 "premises": ["L7"], "global_scope": True},
                {"id": "L9", "step": 5, "claim": "We divide by zero.",
                 "premises": [], "global_scope": False},
            ],
        }
        replies = [initial, json.dumps(fused_review), initial, json.dumps(fused_review), ""]
        events = []
        budget = SharedBudget(Track1Provider("fixture"), 24000, 6, Decimal("0.20"), events.append)

        def respond(url, *, payload, **kwargs):
            text = replies.pop(0)
            if not text:
                supplied = events[-1]["lemmas_supplied"]
                if supplied:
                    text = f"Step 1: Apply [{supplied[-1]}].\nFinal answer: 2"
            return ChatCompletionReply(text, input_tokens=30, output_tokens=40, finish_reason="stop")

        with patch("ricl_experiment.runtime.providers.track1.post_chat_completion", side_effect=respond) as post:
            result = solve("Problem", "RiCL_v0.2", budget, stop_after_salvage_dispatch=True)

        started = [event for event in events if event["event"] == "request_started"]
        payloads = [call.kwargs["payload"] for call in post.call_args_list]
        self.assertEqual(result["stop_reason"], "nonempty_salvage_dispatched")
        self.assertEqual([p["max_tokens"] for p in payloads], [16384, 4096, 16384, 4096, 16384])
        self.assertEqual([p["max_tokens"] for p in payloads], [e["output_limit"] for e in started])
        self.assertEqual(["response_format" in p for p in payloads], [False, True, False, True, False])
        self.assertEqual(budget.reserved_cost, sum(
            budget.provider.estimated_cost(e["input_upper"], e["output_limit"]) for e in started
        ))
        graph_event, _ = [event for event in events if event["event"] == "lemma_graph"]
        self.assertTrue(graph_event["fused"])
        self.assertEqual(graph_event["eligible"], ["L1", "L2"])
        self.assertEqual(graph_event["pruned"], ["L7", "L8", "L9"])
        repair, switch = started[2], started[4]
        self.assertEqual(repair["action"], "pruned_repair")
        self.assertEqual(switch["action"], "salvage_switch")
        self.assertEqual(switch["lemmas_supplied"], repair["lemmas_supplied"])
        exact, reviewed = switch["lemmas_supplied"]
        prompt = payloads[4]["messages"][0]["content"]
        self.assertIn(f"[{exact}] [L1-Executable-Verified] lcm(6, 8) = 24", prompt)
        self.assertIn(f"[{reviewed}] [L2-Reviewed] Every solution lies in a single residue class.", prompt)
        self.assertEqual(graph_event["pool_evidence"], {
            exact: "L1-Executable-Verified", reviewed: "L2-Reviewed",
        })
        reuse = next(event for event in events if event["event"] == "lemma_reuse" and event["call"] == 5)
        self.assertEqual(reuse["cited"], [reviewed])

    def test_l1_checks_exact_algebra_number_theory_and_substitution(self):
        for check in (
            {"lhs": "(x+1)**2", "rhs": "x**2+2*x+1", "variable": "x"},
            {"lhs": "lcm(6,8)", "rhs": "24"},
            {"lhs": "gcd(2025,2026)", "rhs": "1"},
            {"lhs": "2*3+1", "rhs": "7"},
        ):
            with self.subTest(check=check):
                self.assertEqual(check_assertion(check), "pass")
        self.assertEqual(check_assertion({"lhs": "x**2", "rhs": "x", "at": {"x": 1}}), "uncheckable")
        self.assertEqual(check_assertion({"lhs": "x**2", "rhs": "x", "at": {"x": 2}}), "fail")

    def test_b2_truncates_trajectory_to_verified_prefix_on_fail(self):
        initial = (
            "Step 1: Keep this valid step.\n"
            "Step 2: Also valid.\n"
            "Step 3: Bad step to discard.\n"
            "Step 4: Downstream polluted step.\nFinal answer: 99"
        )
        review1 = '{"verdict":"fail","first_error":3,"valid_prefix":2,"error_constraint":"Avoid division by zero."}'
        repaired = "Step 1: Keep this valid step.\nStep 2: Also valid.\nStep 3: Fixed step.\nFinal answer: 4"
        review2 = '{"verdict":"pass","first_error":0,"valid_prefix":3}'
        replies = [initial, review1, repaired, review2]
        events = []
        budget = SharedBudget(Track1Provider("fixture"), 40000, 6, Decimal("0.50"), events.append)
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies.pop(0), input_tokens=20, output_tokens=30, finish_reason="stop"
            ),
        ) as post:
            result = solve("Problem", "B2", budget)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_answer"], "4")
        self.assertEqual(result["action_sequence"], ["initial", "within_route_prefix_repair"])
        repair_prompt = post.call_args_list[2].kwargs["payload"]["messages"][0]["content"]
        self.assertIn("Step 1: Keep this valid step.", repair_prompt)
        self.assertIn("Step 2: Also valid.", repair_prompt)
        self.assertNotIn("Bad step to discard", repair_prompt)
        self.assertNotIn("Downstream polluted step", repair_prompt)
        self.assertIn("Avoid division by zero.", repair_prompt)

    def test_b3_rse_uses_same_l1_l2_verifier_without_dag_pruning(self):
        initial = "Step 1: 2 + 2 = 4.\nStep 2: Bad step.\nFinal answer: 5"
        review1 = '{"verdict":"fail","first_error":2,"valid_prefix":1}'
        rse_extract = json.dumps({
            "positive_lemmas": [
                {"claim": "2 + 2 = 4", "check": {"step": 1, "lhs": "2 + 2", "rhs": "4"}},
                {"claim": "2 + 2 = 5", "check": {"step": 1, "lhs": "2 + 2", "rhs": "5"}},
                {"claim": "Even parity holds.", "check": None},
            ],
            "negative_lessons": ["Do not skip parity check."],
        })
        rse_verify = '{"valid_lemma_indices":[2],"valid_lesson_indices":[0]}'
        retry_solve = "Step 1: Reuse lemma.\nFinal answer: 4"
        review2 = '{"verdict":"pass","first_error":0,"valid_prefix":1}'
        replies = [initial, review1, rse_extract, rse_verify, retry_solve, review2]
        events = []
        budget = SharedBudget(Track1Provider("fixture"), 48000, 8, Decimal("0.50"), events.append)

        def respond(url, *, payload, **kwargs):
            text = replies.pop(0)
            if text == retry_solve:
                supplied = events[-1]["lemmas_supplied"]
                text = f"Step 1: Apply [{supplied[0]}].\nFinal answer: 4"
            return ChatCompletionReply(text, input_tokens=20, output_tokens=30, finish_reason="stop")

        with patch("ricl_experiment.runtime.providers.track1.post_chat_completion", side_effect=respond) as post:
            result = solve("Problem", "B3", budget)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_answer"], "4")
        self.assertEqual(result["action_sequence"], ["initial", "rse_retry"])
        payloads = [c.kwargs["payload"] for c in post.call_args_list]
        self.assertEqual([p["max_tokens"] for p in payloads], [16384, 2048, 4096, 2048, 16384, 2048])
        retry_prompt = payloads[4]["messages"][0]["content"]
        self.assertIn("[L1-Executable-Verified] 2 + 2 = 4", retry_prompt)
        self.assertIn("[L2-Reviewed] Even parity holds.", retry_prompt)
        self.assertNotIn("2 + 2 = 5", retry_prompt)
        self.assertIn("Do not skip parity check.", retry_prompt)
        bank_event = next(e for e in events if e["event"] == "rse_bank_updated")
        self.assertEqual(bank_event["l1_failed"], 1)
        self.assertEqual(bank_event["bank_size"], 2)
        self.assertEqual(bank_event["lessons_size"], 1)
        reuse_event = next(e for e in events if e["event"] == "lemma_reuse")
        self.assertEqual(len(reuse_event["cited"]), 1)

    def test_b4_switches_route_without_extract_or_lemmas(self):
        initial = "Step 1: Wrong start.\nFinal answer: 1"
        review1 = '{"verdict":"fail","first_error":1,"valid_prefix":0}'
        switched = "Step 1: Fresh distinct route.\nFinal answer: 4"
        review2 = '{"verdict":"pass","first_error":0,"valid_prefix":1}'
        replies = [initial, review1, switched, review2]
        events = []
        budget = SharedBudget(Track1Provider("fixture"), 40000, 6, Decimal("0.50"), events.append)
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies.pop(0), input_tokens=20, output_tokens=30, finish_reason="stop"
            ),
        ):
            result = solve("Problem", "B4", budget)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_answer"], "4")
        self.assertEqual(result["action_sequence"], ["initial", "switch_no_salvage"])
        started = [e for e in events if e["event"] == "request_started"]
        self.assertEqual([e["stage"] for e in started], ["solve", "review", "solve", "review"])
        self.assertFalse(any(e.get("lemmas_supplied") for e in started))

    def test_public_answer_and_selection_preserve_valid_answers_and_consensus(self):
        nested_inline = "Step 1: Compute.\nTherefore, the exact value is $\\boxed{\\frac{1}{2}}$."
        self.assertEqual(_public_answer(nested_inline), "\\frac{1}{2}")
        repeated = "Step 1: x=4.\nFinal answer: 4\nSummary:\nFinal answer: $4$."
        self.assertEqual(_public_answer(repeated), "4")
        conflicting = "Final answer: 4\nFinal answer: 5"
        self.assertIsNone(_public_answer(conflicting))

        c_first = Candidate("s1", "60", "fail", 8, 7, (), "uncheckable", "err1")
        c_longer_none = Candidate("s2", None, "fail", 18, 17, (), "uncheckable", "err2")
        c_consensus = Candidate("s3", "60", "fail", 4, 3, (), "uncheckable", "err3")
        self.assertEqual(_selection([c_first, c_longer_none], "RiCL_v0.2").answer, "60")
        c_alt = Candidate("s4", "99", "fail", 12, 11, (), "uncheckable", "err4")
        self.assertEqual(_selection([c_first, c_alt, c_consensus], "RiCL_v0.2").answer, "60")

    def test_sympy_l1_and_normalized_prune_graph_admission(self):
        for check, expected in (
            ({"lhs": "sqrt(8)", "rhs": "2*sqrt(2)"}, "pass"),
            ({"lhs": "sqrt(2)+sqrt(3)", "rhs": "sqrt(5)"}, "fail"),
            ({"lhs": "(x+y)**2", "rhs": "x**2+2*x*y+y**2", "variables": ["x", "y"]}, "pass"),
            ({"lhs": "sqrt(x**2)", "rhs": "x", "variable": "x"}, "fail"),
        ):
            with self.subTest(check=check):
                self.assertEqual(check_assertion(check), expected)

        source = ("We find that $a + b = 10$.", "Independent fact: gcd(12, 18) = 6.")
        nodes = {"lemmas": [
            {"id": "L1", "step": 1, "claim": "a+b=10", "source_quote": "**$a + b = 10$**",
             "premises": [], "global_scope": True},
            {"id": "L2", "step": 2, "claim": "gcd(12, 18) = 6", "premises": [], "global_scope": True,
             "check": {"step": 2, "lhs": "gcd(12, 18)", "rhs": "6"}},
        ]}
        graph = lemma_graph(json.dumps(nodes), source)
        self.assertTrue(graph.nodes[0].matches_source)
        self.assertEqual(graph.nodes[1].check, "pass")

        _, retained_unknown = prune_graph(graph.nodes, first_error=0, reviewed_prefix=0)
        self.assertEqual([(n.id, ev) for n, ev in retained_unknown], [("L2", "L1-Executable-Verified")])

        _, retained_incomplete = prune_graph(graph.nodes, first_error=0, reviewed_prefix=1)
        self.assertEqual(
            [(n.id, ev) for n, ev in retained_incomplete],
            [("L1", "L2-Reviewed"), ("L2", "L1-Executable-Verified")],
        )

    def test_ricl_v022_retains_prefix_post_error_l1_constraints_and_half_byte_budget(self):
        long_problem = "Find n. " + ("condition " * 1800)  # ~18 KB prompt
        initial = (
            "Step 1: Valid base setup.\n"
            "Step 2: Bad division.\n"
            "Step 3: Independent check 3*4 = 12.\n"
            "Final answer: 10"
        )
        repair_sol = "Step 1: Still missing tail.\nFinal answer: 11"
        switch_sol = "Step 1: Resolved cleanly.\nFinal answer: 12"
        review_pass = '{"verdict":"pass","first_error":0,"valid_prefix":1}'

        # 1) Half-byte budget check avoids false token_limit on long prompts + skips continue on l2="unknown"
        budget_extract = SharedBudget(
            Track1Provider("fixture", max_output_tokens=8192),
            32768, 4, Decimal("1.00"), [].append, tokens=14000,
        )
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            return_value=ChatCompletionReply("{}", input_tokens=5000, output_tokens=100, finish_reason="stop"),
        ) as direct_post:
            budget_extract.complete("review_extract", "x" * 20000)
        self.assertEqual(direct_post.call_count, 1)

        lemmas = [
            {"id": "L1", "step": 1, "claim": "Valid base setup.", "premises": [], "global_scope": True},
            {"id": "L2", "step": 2, "claim": "Bad division.", "premises": [], "global_scope": False},
            {"id": "L3", "step": 3, "claim": "3*4 = 12", "premises": [], "global_scope": True,
             "check": {"step": 3, "lhs": "3*4", "rhs": "12"}},
        ]
        # Disagreed scout -> R1 fails with l2=unknown (not JSON), R2 audited -> fail -> R2 repair -> pass
        fused_fail1 = json.dumps({
            "verdict": "fail", "first_error": 2, "valid_prefix": 1,
            "error_constraint": "Avoid d=0.", "lemmas": lemmas,
        })
        fused_fail2 = json.dumps({
            "verdict": "fail", "first_error": 1, "valid_prefix": 0,
            "error_constraint": "Check parity.", "lemmas": lemmas,
        })
        replies1 = [
            "Step 1: Setup only.\nFinal answer: 9",
            initial,
            fused_fail1,
            "not json",
            repair_sol,
            fused_fail2,
            switch_sol,
            review_pass,
        ]
        events1 = []
        budget1 = SharedBudget(
            Track1Provider("fixture", max_output_tokens=8192), 49152, 10, Decimal("1.00"), events1.append,
        )
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies1.pop(0), input_tokens=1500, output_tokens=300, finish_reason="stop"
            ),
        ) as post1:
            result1 = solve(long_problem, "RiCL_v0.2", budget1)

        self.assertEqual(result1["status"], "completed")
        self.assertEqual(result1["final_answer"], "12")
        self.assertNotIn("continue", result1["action_sequence"])
        self.assertEqual(
            result1["action_sequence"],
            ["initial", "scout_route", "pruned_repair", "salvage_switch"],
        )
        payloads = [c.kwargs["payload"]["messages"][0]["content"] for c in post1.call_args_list]
        repair_prompt = payloads[4]
        self.assertIn("Step 1: Valid base setup.", repair_prompt)
        self.assertIn("[L1-Executable-Verified] 3*4 = 12", repair_prompt)
        self.assertIn("Avoid d=0.", repair_prompt)
        switch_prompt = payloads[6]
        self.assertIn("[L1-Executable-Verified] 3*4 = 12", switch_prompt)
        self.assertIn("Avoid d=0.", switch_prompt)
        self.assertIn("Check parity.", switch_prompt)

        # 2) Genuine incomplete (no scout when first draft has no public answer) dispatches continue at most once
        fused_inc = json.dumps({
            "verdict": "incomplete", "first_error": 0, "valid_prefix": 1, "lemmas": lemmas,
        })
        replies2 = [
            "Step 1: Valid start.\nStep 2: Unfinished.",
            fused_inc,
            "Step 1: Valid start.\nStep 2: Still unfinished.",
            fused_inc,
            switch_sol,
            json.dumps({"verdict": "pass", "first_error": 0, "valid_prefix": 1, "lemmas": []}),
        ]
        events2 = []
        budget2 = SharedBudget(Track1Provider("fixture"), 32768, 12, Decimal("1.00"), events2.append)
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies2.pop(0), input_tokens=30, output_tokens=40, finish_reason="stop"
            ),
        ):
            result2 = solve("Problem", "RiCL_v0.2", budget2)

        self.assertEqual(result2["status"], "completed")
        self.assertEqual(result2["action_sequence"], ["initial", "continue", "salvage_switch"])

    def test_siliconflow_profile_configures_thinking_budget_and_json_no_thinking(self):
        with patch.dict(os.environ, {
            "BASE_URL": "https://api.siliconflow.cn/v1",
            "MODEL": "Qwen/Qwen3-14B",
            "API_KEY": "fixture",
        }):
            provider_high = Track1Provider.from_environment(16384, "high")
            provider_low = Track1Provider.from_environment(16384, "low")
        self.assertEqual(provider_high.timeout, 300.0)
        with patch("ricl_experiment.runtime.providers.track1.post_chat_completion") as post:
            provider_high.complete("solve", json_mode=False)
            provider_low.complete("solve-low", json_mode=False)
            provider_high.complete("audit", json_mode=True, max_output_tokens=4096)
        solve_high = post.call_args_list[0].kwargs["payload"]
        solve_low = post.call_args_list[1].kwargs["payload"]
        json_payload = post.call_args_list[2].kwargs["payload"]
        self.assertEqual(
            post.call_args_list[0].args[0], "https://api.siliconflow.cn/v1/chat/completions"
        )
        self.assertNotIn("thinking", solve_high)
        self.assertNotIn("reasoning_effort", solve_high)
        self.assertTrue(solve_high["enable_thinking"])
        self.assertTrue(solve_high["stream"])
        self.assertEqual(solve_high["stream_options"], {"include_usage": True})
        self.assertEqual(solve_high["thinking_budget"], 4096)
        self.assertEqual(solve_low["thinking_budget"], 2048)
        self.assertFalse(json_payload["enable_thinking"])
        self.assertTrue(json_payload["stream"])
        self.assertNotIn("thinking_budget", json_payload)
        self.assertEqual(json_payload["response_format"], {"type": "json_object"})
        self.assertEqual(provider_high.estimated_cost(1_000_000, 1_000_000), Decimal("0.35"))

        with patch.dict(os.environ, {
            "BASE_URL": "https://api.siliconflow.cn/v1",
            "MODEL": "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "API_KEY": "fixture",
        }):
            inst = Track1Provider.from_environment(16384, "low")
        with patch("ricl_experiment.runtime.providers.track1.post_chat_completion") as post_inst:
            inst.complete("solve", json_mode=False)
        inst_payload = post_inst.call_args.kwargs["payload"]
        self.assertNotIn("enable_thinking", inst_payload)
        self.assertNotIn("thinking_budget", inst_payload)
        self.assertEqual(inst.estimated_cost(1_000_000, 1_000_000), Decimal("0.39"))

        with patch.dict(os.environ, {
            "BASE_URL": "https://api.siliconflow.cn/v1",
            "MODEL": "Qwen/unlisted-model",
            "API_KEY": "fixture",
        }), self.assertRaises(ProviderConfigurationError):
            Track1Provider.from_environment(16384, "low")

    def test_disagreement_gate_exits_in_two_calls_on_consensus(self):
        replies = [
            "Step 1: Compute ratio.\nFinal answer: \\frac{1}{2}",
            "Step 1: Alternate proof.\nFinal answer: 1/2",
        ]
        events = []
        budget = SharedBudget(Track1Provider("fixture"), 32768, 8, Decimal("1.00"), events.append)
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies.pop(0), input_tokens=40, output_tokens=50, finish_reason="stop"
            ),
        ):
            result = solve("Problem", "RiCL_v0.2", budget)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["stop_reason"], "consensus_passed")
        self.assertEqual(result["api_calls"], 2)
        self.assertEqual(result["action_sequence"], ["initial", "scout_route"])
        self.assertEqual(result["verification"]["l2"], "consensus_pass")

    def test_aprs_multi_route_scheduler_and_srs_invalidation(self):
        srs = Track1SharedState()
        bad_l2 = (
            Lemma("L1", 1, "x = 5", (), "uncheckable", True, True),
            Lemma("L2", 2, "x + 1 = 6", ("L1",), "uncheckable", True, True),
        )
        admitted = srs.admit_pruned(bad_l2, ((bad_l2[0], "L2-Reviewed"), (bad_l2[1], "L2-Reviewed")), "R1")
        self.assertEqual(len(admitted), 2)
        self.assertEqual(len(srs.active_pool()), 2)
        srs.invalidate_claim("x = 5")
        self.assertEqual(srs.active_pool(), {})

        r1 = RouteState("R1", "initial", Candidate("s1", "10", "fail", 3, 1, ("a", "b", "c"), "uncheckable", "err1"), reviewed=True, spent_tokens=4000, l1_lemmas=0, l2_lemmas=1)
        r2 = RouteState("R2", "scout", Candidate("s2", "11", "fail", 3, 2, ("a", "b", "c"), "uncheckable", "err2"), reviewed=True, spent_tokens=1500, l1_lemmas=2, l2_lemmas=0)
        rid, act, trace = select_aprs_action([r1, r2], srs)
        self.assertEqual((rid, act), ("R2", "pruned_repair"))
        self.assertEqual(trace["priority_order"], ["R2", "R1"])

    def test_strip_thinking_tags_before_step_and_answer_parsing(self):
        text = "<think>Step 1: wrong scratch.\nFinal answer: 999</think>\nStep 1: Clean proof.\nFinal answer: 42"
        self.assertEqual(_public_answer(text), "42")

    def test_sse_chat_completion_assembles_content_usage_and_discards_reasoning_content(self):
        chunks = [
            b'data: {"id":"req_sse","model":"Qwen/Qwen3.5-35B-A3B","choices":[{"delta":{"reasoning_content":"secret-cot"}}]}\n',
            b'data: {"id":"req_sse","model":"Qwen/Qwen3.5-35B-A3B","choices":[{"delta":{"content":"Step 1: x = 4.\\n"}}]}\n',
            b'data: {"id":"req_sse","model":"Qwen/Qwen3.5-35B-A3B","choices":[{"delta":{"content":"Final answer: 4"},"finish_reason":"stop"}]}\n',
            b'data: {"id":"req_sse","model":"Qwen/Qwen3.5-35B-A3B","choices":[],"usage":{"prompt_tokens":20,"completion_tokens":35,"completion_tokens_details":{"reasoning_tokens":30}}}\n',
            b"data: [DONE]\n",
        ]

        class _FakeResponse:
            def __init__(self, lines: list[bytes]) -> None:
                self._lines = lines

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def __iter__(self):
                return iter(self._lines)

        class _FakeOpener:
            def __init__(self, lines: list[bytes]) -> None:
                self._lines = lines

            def open(self, request, timeout: float = 0):
                return _FakeResponse(self._lines)

        with patch(
            "ricl_experiment.runtime.providers.chat_completions.urllib.request.build_opener",
            return_value=_FakeOpener(chunks),
        ):
            reply = post_chat_completion(
                "https://api.siliconflow.cn/v1/chat/completions",
                api_key="sk-secret",
                payload={"model": "Qwen/Qwen3.5-35B-A3B", "messages": [], "stream": True},
                timeout=300.0,
                max_bytes=65536,
                track1_usage=True,
            )
        self.assertEqual(reply.text, "Step 1: x = 4.\nFinal answer: 4")
        self.assertNotIn("secret-cot", reply.text)
        self.assertEqual((reply.input_tokens, reply.output_tokens, reply.reasoning_tokens), (20, 35, 30))
        self.assertEqual((reply.finish_reason, reply.usage_source, reply.model), ("stop", "provider", "Qwen/Qwen3.5-35B-A3B"))

        with patch(
            "ricl_experiment.runtime.providers.chat_completions.urllib.request.build_opener",
            return_value=_FakeOpener([chunks[1]]),
        ), self.assertRaises(ProviderProtocolError):
            post_chat_completion(
                "https://api.siliconflow.cn/v1/chat/completions",
                api_key="sk-secret",
                payload={"model": "Qwen/Qwen3.5-35B-A3B", "messages": [], "stream": True},
                timeout=300.0,
                max_bytes=20,
                track1_usage=True,
            )

        leak_chunk = b'data: {"id":"req","model":"m","choices":[{"delta":{"content":"sk-secret"}}]}\n'
        with patch(
            "ricl_experiment.runtime.providers.chat_completions.urllib.request.build_opener",
            return_value=_FakeOpener([leak_chunk, b"data: [DONE]\n"]),
        ), self.assertRaises(ProviderProtocolError):
            post_chat_completion(
                "https://api.siliconflow.cn/v1/chat/completions",
                api_key="sk-secret",
                payload={"model": "m", "messages": [], "stream": True},
                timeout=300.0,
                max_bytes=65536,
                track1_usage=True,
            )

    def test_14b_review_clamping_json_extraction_and_placeholder_guard(self):
        self.assertIsNone(_public_answer("Step 1: x.\nFinal answer: <exact_answer>"))
        self.assertIsNone(_public_answer("Step 1: x.\nFinal answer: <answer>"))
        self.assertEqual(json_object("Here is the JSON:\n{\"verdict\": \"pass\"}\nDone."), {"verdict": "pass"})
        self.assertEqual(json_object("not json"), {})

        steps = ("s1", "s2", "s3", "s4")
        sol = "Step 1: s1\nStep 2: s2\nStep 3: s3\nStep 4: s4\nFinal answer: 42"
        verdict, error, prefix, *_ = _parse_review_payload(
            '{"verdict":"fail","first_error":3,"valid_prefix":3}', "stop", sol, steps, False,
        )
        self.assertEqual((verdict, error, prefix), ("fail", 3, 2))
        verdict_p, err_p, pref_p, *_ = _parse_review_payload(
            '{"verdict":"pass","first_error":0,"valid_prefix":0}', "stop", sol, steps, False,
        )
        self.assertEqual((verdict_p, err_p, pref_p), ("pass", 0, 4))

    def test_boxed_unwrap_with_trailing_period_and_siliconflow_deepseek_allowlist(self):
        self.assertEqual(_public_answer("Final answer: \\boxed{\\dfrac{2}{1005}}."), "\\dfrac{2}{1005}")
        self.assertEqual(_public_answer("Final answer: $\\boxed{\\boxed{\\dfrac{2}{1005}}}$."), "\\dfrac{2}{1005}")
        self.assertTrue(_answers_equivalent("\\dfrac{2}{1005}", "\\tfrac{2}{1005}"))

        for model_name in ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseek-ai/DeepSeek-V3.2"):
            with patch.dict(os.environ, {
                "BASE_URL": "https://api.siliconflow.cn/v1",
                "MODEL": model_name,
                "API_KEY": "fixture",
            }):
                provider = Track1Provider.from_environment(16384, "low")
                provider_high = Track1Provider.from_environment(16384, "high")
            self.assertEqual(provider.name, model_name)
            self.assertTrue(provider.supports_thinking)
            with patch("ricl_experiment.runtime.providers.track1.post_chat_completion") as post_ds:
                provider.complete("solve", json_mode=False)
                provider_high.complete("solve-high", json_mode=False)
            self.assertEqual(post_ds.call_args_list[0].kwargs["payload"]["thinking_budget"], 4096)
            self.assertEqual(post_ds.call_args_list[1].kwargs["payload"]["thinking_budget"], 8192)

    def test_empty_draft_skips_remote_review_and_does_not_burn_interventions(self):
        replies = [
            "Hmm.",
            "<think>long chain</think>\nWait.",
            "Step 1: x = 4.\nFinal answer: 4",
            json.dumps({"verdict": "pass", "first_error": 0, "valid_prefix": 1, "lemmas": []}),
        ]
        events = []
        budget = SharedBudget(Track1Provider("fixture"), 32768, 8, Decimal("1.00"), events.append)
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies.pop(0), input_tokens=40, output_tokens=2053, reasoning_tokens=2049, finish_reason="stop"
            ),
        ):
            result = solve("Problem", "RiCL_v0.2", budget)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_answer"], "4")
        self.assertEqual(result["api_calls"], 4)
        self.assertEqual(sum(1 for e in events if e.get("local_empty_skip")), 2)

    def test_lemma_grounding_latex_overlap_and_l1_check_matching(self):
        steps = ("First, \\frac{a+b}{2} * c = 12 holds.", "Identity x^2 - 1 = (x-1)(x+1).")
        payload = json.dumps({
            "lemmas": [
                {
                    "id": "L1", "step": 1, "claim": "paraphrase",
                    "source_quote": "\\dfrac{a + b}{2} \\cdot c = 12",
                    "premises": [], "global_scope": True, "check": None,
                },
                {
                    "id": "L2", "step": 1, "claim": "bad digits",
                    "source_quote": "\\dfrac{a + b}{2} \\cdot c = 13",
                    "premises": [], "global_scope": True, "check": None,
                },
                {
                    "id": "L3", "step": 2, "claim": "x^2 - 1 = (x-1)(x+1)",
                    "source_quote": None, "premises": [], "global_scope": True,
                    "check": {"step": 2, "lhs": "x**2 - 1", "rhs": "(x-1)*(x+1)", "variable": "x"},
                },
                {
                    "id": "L4", "step": 2, "claim": "x = 5",
                    "source_quote": None, "premises": [], "global_scope": True,
                    "check": {"step": 2, "lhs": "1+1", "rhs": "2"},
                },
            ]
        })
        graph = lemma_graph(payload, steps)
        self.assertEqual(graph.outcome, "parsed")
        self.assertTrue(graph.nodes[0].matches_source)
        self.assertFalse(graph.nodes[1].matches_source)
        self.assertEqual(graph.nodes[2].check, "pass")
        self.assertEqual(graph.nodes[3].check, "uncheckable")

    def test_empty_repair_preserves_route_answer_and_auto_l1_extraction(self):
        # Empty draft on pruned_repair keeps previous non-empty candidate answer intact
        replies_preserve = [
            "Step 1: Good.\nStep 2: Slip.\nFinal answer: 6",
            "Step 1: Alt.\nStep 2: Bad.\nFinal answer: 9",
            json.dumps({"verdict": "fail", "first_error": 2, "valid_prefix": 1, "error_constraint": "fix step 2", "lemmas": []}),
            json.dumps({"verdict": "fail", "first_error": 2, "valid_prefix": 1, "error_constraint": "fix step 2", "lemmas": []}),
            "Hmm.",
            "Still nothing.",
        ]
        events: list[dict] = []
        budget = SharedBudget(Track1Provider("fixture"), 32768, 6, Decimal("1.00"), events.append)
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies_preserve.pop(0), input_tokens=40, output_tokens=100, finish_reason="stop"
            ),
        ):
            res = solve("Problem", "RiCL_v0.2", budget)
        self.assertEqual(res["final_answer"], "6")
        checkpoints = [e for e in events if e.get("event") == "checkpoint"]
        self.assertTrue(all(cp["final_answer"] is not None for cp in checkpoints))

        # 0-token auto-L1 promotion without false fail on assignments
        auto_steps = ("Compute 3*4 + 2 = 14.", "Use (x-1)*(x+1) = x^2 - 1.", "Let x = 5.")
        auto_payload = json.dumps({
            "lemmas": [
                {"id": "L1", "step": 1, "claim": "3*4 + 2 = 14", "premises": [], "global_scope": True, "check": None},
                {"id": "L2", "step": 2, "claim": "(x-1)*(x+1) = x^2 - 1", "premises": [], "global_scope": True, "check": None},
                {"id": "L3", "step": 3, "claim": "x = 5", "premises": [], "global_scope": True, "check": None},
            ]
        })
        auto_graph = lemma_graph(auto_payload, auto_steps)
        self.assertEqual([n.check for n in auto_graph.nodes], ["pass", "pass", "uncheckable"])

    def test_local_vllm_provider_loopback_validation_proxy_bypass_and_payload(self):
        self.assertEqual(validate_local_vllm_url("http://127.0.0.1:8000/v1"), ("127.0.0.1", 8000))
        self.assertEqual(validate_local_vllm_url("http://localhost:8080"), ("localhost", 8080))
        self.assertIsNone(validate_local_vllm_url("http://192.168.1.2:8000/v1"))
        self.assertIsNone(validate_local_vllm_url("http://127.0.0.1:80/v1"))
        self.assertIsNone(validate_local_vllm_url("http://127.0.0.1:8000/v2"))

        with patch("ricl_experiment.runtime.providers.chat_completions.urllib.request.build_opener") as build:
            _opener_for_url("http://127.0.0.1:8000/v1/chat/completions")
            handlers = build.call_args.args[1:]
            self.assertEqual(len(handlers), 1)
            self.assertEqual(handlers[0].proxies, {})

        with patch.dict(os.environ, {
            "BASE_URL": "http://127.0.0.1:8000/v1",
            "MODEL": "Qwen/Qwen3-8B",
            "API_KEY": "vllm-local-key-9f8e7d6c",
        }):
            provider = Track1Provider.from_environment(16384, "high")
        self.assertEqual((provider.scheme, provider.host, provider.port), ("http", "127.0.0.1", 8000))
        self.assertEqual(provider.estimated_cost(100_000, 100_000), Decimal(0))
        with patch("ricl_experiment.runtime.providers.track1.post_chat_completion") as post:
            provider.complete("solve", json_mode=False)
            provider.complete("audit", json_mode=True, max_output_tokens=2048)
        self.assertEqual(post.call_args_list[0].args[0], "http://127.0.0.1:8000/v1/chat/completions")
        solve_p = post.call_args_list[0].kwargs["payload"]
        json_p = post.call_args_list[1].kwargs["payload"]
        self.assertEqual(solve_p["temperature"], 0.6)
        self.assertEqual(solve_p["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(json_p["temperature"], 0.0)
        self.assertEqual(json_p["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(json_p["response_format"], {"type": "json_object"})

        with patch.dict(os.environ, {
            "BASE_URL": "http://127.0.0.1:8000/v1",
            "MODEL": "unknown/model",
            "API_KEY": "vllm-local-key-9f8e7d6c",
        }), self.assertRaises(ProviderConfigurationError):
            Track1Provider.from_environment(16384, "none")

    def test_aigcpro_profile_uses_api_key_guo_and_supported_models(self):
        for model_name in ("deepseek-v4.1flash", "minimax-m3.1-flash", "mimo-v2.6-pro"):
            with self.subTest(model=model_name):
                with patch.dict(os.environ, {
                    "BASE_URL": "https://eo.aigcpro.org/v1",
                    "MODEL": model_name,
                    "API_KEY_GUO": "guo-test-credential",
                    "API_KEY": "stale-other-key",
                }):
                    provider = Track1Provider.from_environment(16384, "high")
                self.assertEqual((provider.host, provider.name), ("eo.aigcpro.org", model_name))
                self.assertEqual(provider.api_key, "guo-test-credential")
                with patch("ricl_experiment.runtime.providers.track1.post_chat_completion") as post:
                    provider.complete("solve", json_mode=False)
                self.assertEqual(post.call_args.args[0], "https://eo.aigcpro.org/v1/chat/completions")
                self.assertEqual(post.call_args.kwargs["api_key"], "guo-test-credential")
                self.assertEqual(post.call_args.kwargs["payload"]["model"], model_name)

        with patch.dict(os.environ, {
            "BASE_URL": "https://eo.aigcpro.org",
            "MODEL": "unsupported-model",
            "API_KEY_GUO": "guo-test-credential",
        }), self.assertRaises(ProviderConfigurationError):
            Track1Provider.from_environment(16384, "none")

    def test_t1_four_tier_l1_sandbox_ineq_modular_and_global_repair_cap(self):
        self.assertEqual(l1_tier_to_legacy(L1_WEAK_PASS), "weak_pass")
        self.assertNotEqual(l1_tier_to_legacy(L1_WEAK_PASS), "pass")

        # Inequalities & modular arithmetic
        r_ineq_ok = check_assertion_tiered({"op": ">=", "lhs": "(x-1)**2", "rhs": "0", "variable": "x", "domain": "real"})
        self.assertEqual(r_ineq_ok.tier, L1_PROVED)
        r_ineq_bad = check_assertion_tiered({"op": ">", "lhs": "x**2", "rhs": "x", "variable": "x", "domain": "real"})
        self.assertEqual(r_ineq_bad.tier, L1_FALSIFIED)
        self.assertIsNotNone(r_ineq_bad.witness)
        r_ineq_weak = check_assertion_tiered({"op": ">", "lhs": "exp(x)", "rhs": "x", "variable": "x", "domain": "real"})
        self.assertIn(r_ineq_weak.tier, (L1_PROVED, L1_WEAK_PASS))

        r_mod_ok = check_assertion_tiered({"op": "mod", "lhs": "n*(n+1)", "rhs": "0", "modulus": 2, "variable": "n"})
        self.assertEqual(r_mod_ok.tier, L1_PROVED)
        r_mod_bad = check_assertion_tiered({"op": "mod", "lhs": "n**2", "rhs": "1", "modulus": 4, "variable": "n"})
        self.assertEqual(r_mod_bad.tier, L1_FALSIFIED)
        r_div_ok = check_assertion_tiered({"op": "divides", "lhs": "6", "rhs": "n*(n+1)*(n+2)", "variable": "n"})
        self.assertEqual(r_div_ok.tier, L1_PROVED)

        # Sandbox AST symbolic proof, anti-inflation downgrade, escape block, and timeout recovery
        r_script_ok = check_assertion_tiered({
            "script": "x = sp.Symbol('x')\ndiff = sp.expand((x + 1)**3 - (x**3 + 3*x**2 + 3*x + 1))\nRESULT = ('PROVED_SYMBOLIC', 'ok') if diff == 0 else ('FALSIFIED_COUNTEREXAMPLE', 'neq')"
        })
        self.assertEqual(r_script_ok.tier, L1_PROVED)

        r_loop_inflated = check_assertion_tiered({
            "script": "ok = all((k*k + k) % 2 == 0 for k in range(10))\nRESULT = ('PROVED_SYMBOLIC', 'sampled_only') if ok else ('FALSIFIED_COUNTEREXAMPLE', 'k')"
        })
        self.assertEqual(r_loop_inflated.tier, L1_WEAK_PASS)

        for unsafe_script in (
            "import os\nRESULT = ('PROVED_SYMBOLIC', 'pwn')",
            "open('secret.txt').read()\nRESULT = ('PROVED_SYMBOLIC', 'pwn')",
            "x = (1).__class__\nRESULT = ('PROVED_SYMBOLIC', 'pwn')",
            "\n".join(f"a{i} = {i}" for i in range(16)) + "\nRESULT = 'PROVED_SYMBOLIC'",
        ):
            self.assertEqual(check_assertion_tiered({"script": unsafe_script}).tier, L1_UNCHECKABLE)

        r_timeout = check_assertion_tiered({"script": "while True:\n    pass"})
        self.assertEqual(r_timeout.tier, L1_UNCHECKABLE)
        self.assertEqual(r_timeout.detail, "sandbox_timeout")
        # Worker respawns cleanly after kill
        r_after = check_assertion_tiered({"script": "RESULT = ('PROVED_SYMBOLIC', str(comb(6, 2) == 15)) if comb(6, 2) == 15 else 'FALSIFIED_COUNTEREXAMPLE'"})
        self.assertEqual(r_after.tier, L1_PROVED)

        # WEAK_EMPIRICAL_PASS must never be admitted as L1-Executable-Verified
        weak_node = Lemma("L1", 1, "x > 0", (), "weak_pass", True, False, l1_tier=L1_WEAK_PASS)
        proved_node = Lemma("L2", 2, "6 | 18", (), "pass", True, True, l1_tier=L1_PROVED)
        _, retained = prune_graph((weak_node, proved_node), first_error=0, reviewed_prefix=0)
        self.assertEqual([(n.id, ev) for n, ev in retained], [("L2", L1_EVIDENCE)])

        # Auto L1 promotes closed inequality/mod/divides without false refutation on assignments
        auto = lemma_graph(json.dumps({"lemmas": [
            {"id": "L1", "step": 1, "claim": "7 <= 10", "premises": [], "global_scope": True},
            {"id": "L2", "step": 2, "claim": "n^2 \\equiv 1 \\pmod{2}", "premises": [], "global_scope": True},
            {"id": "L3", "step": 3, "claim": "3 \\mid 21", "premises": [], "global_scope": True},
            {"id": "L4", "step": 4, "claim": "x > 0", "premises": [], "global_scope": True},
        ]}), ("7 <= 10", "n^2 \\equiv 1 \\pmod{2}", "3 \\mid 21", "x > 0"))
        self.assertEqual([n.l1_tier for n in auto.nodes], [L1_PROVED, L1_FALSIFIED, L1_PROVED, L1_UNCHECKABLE])

        # Global repair cap: R1 already used 1 repair -> failed R2 switches to salvage_switch immediately
        srs = Track1SharedState()
        r1 = RouteState("R1", "initial", Candidate("s1", "10", "fail", 2, 1, ("a", "b"), "uncheckable", "e1"), reviewed=True, spent_tokens=2000, repair_attempts=1, exhausted=True)
        r2 = RouteState("R2", "scout", Candidate("s2", "11", "fail", 2, 1, ("a", "b"), "uncheckable", "e2"), reviewed=True, spent_tokens=1500, repair_attempts=0)
        rid, act, trace = select_aprs_action([r1, r2], srs, max_global_repairs=1)
        self.assertEqual((rid, act), (None, "salvage_switch"))
        self.assertEqual((trace["total_repairs"], trace["max_global_repairs"]), (1, 1))

    def test_t2_post_error_isolated_l2_admission_and_strict_context_isolation(self):
        solution = (
            "Step 1: Initial setup.\n"
            "Step 2: ERRONEOUS_SECRET_STEP dividing by x-1.\n"
            "Step 3: Polluted downstream conclusion.\n"
            "Step 4: Independent symmetry lemma.\n"
            "Step 5: Corollary of symmetry.\n"
            "Step 6: Unclear conjecture.\n"
            "Final answer: 7"
        )
        fused = json.dumps({
            "verdict": "fail",
            "first_error": 2,
            "valid_prefix": 1,
            "error_constraint": "Do not divide by x-1.",
            "lemmas": [
                {"id": "L1", "step": 1, "claim": "Initial setup.", "premises": [], "global_scope": True},
                {"id": "L2", "step": 2, "claim": "ERRONEOUS_SECRET_STEP dividing by x-1.", "premises": [], "global_scope": True},
                {"id": "L3", "step": 3, "claim": "Polluted downstream conclusion.", "premises": ["L2"], "global_scope": True},
                {"id": "L4", "step": 4, "claim": "Independent symmetry lemma.", "premises": ["L1"], "global_scope": True},
                {"id": "L5", "step": 5, "claim": "Corollary of symmetry.", "premises": ["L4"], "global_scope": True},
                {"id": "L6", "step": 6, "claim": "Unclear conjecture.", "premises": [], "global_scope": True},
            ],
        })
        iso_review = json.dumps({
            "results": [
                {"id": "L4", "independent_of_error": True, "mathematically_valid": True, "global_scope": True, "verdict": "admit"},
                {"id": "L5", "independent_of_error": True, "mathematically_valid": True, "global_scope": True, "verdict": "admit"},
                {"id": "L6", "independent_of_error": True, "mathematically_valid": False, "global_scope": True, "verdict": "unknown"},
            ]
        })
        replies = [fused, iso_review]
        events: list[dict] = []
        srs = Track1SharedState()
        budget = SharedBudget(Track1Provider("fixture"), 32768, 6, Decimal("1.00"), events.append)
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies.pop(0), input_tokens=40, output_tokens=50, finish_reason="stop"
            ),
        ) as post:
            _, extraction, _, l2_cnt = _review_and_extract(
                "Prove exact count.", solution, False, budget, srs, "R1", enable_isolated_l2=True,
            )

        self.assertEqual(extraction.outcome, "parsed")
        self.assertEqual(l2_cnt, 3)  # L1 + L4 + L5
        iso_prompt = post.call_args_list[1].kwargs["payload"]["messages"][0]["content"]
        self.assertNotIn("ERRONEOUS_SECRET_STEP", iso_prompt)
        self.assertNotIn("Polluted downstream conclusion", iso_prompt)
        self.assertIn("Independent symmetry lemma.", iso_prompt)
        pool = srs.active_pool()
        self.assertEqual(sorted(ev for _, ev in pool.values()), ["L2-Isolated-Reviewed", "L2-Isolated-Reviewed", "L2-Reviewed"])
        self.assertTrue(any("Unclear conjecture." == c for c, _ in pool.values()) is False)
        graph_ev = next(e for e in events if e.get("event") == "lemma_graph")
        self.assertEqual(graph_ev["post_error_l2_candidates"], ["L4", "L5", "L6"])
        self.assertEqual(graph_ev["post_error_l2_admitted"], ["L4", "L5"])

        # Topological rejection cascade: if L4 is rejected, L5 depending on L4 cannot be admitted
        replies_cascade = [
            fused,
            json.dumps({
                "results": [
                    {"id": "L4", "independent_of_error": False, "mathematically_valid": False, "global_scope": True, "verdict": "reject"},
                    {"id": "L5", "independent_of_error": True, "mathematically_valid": True, "global_scope": True, "verdict": "admit"},
                    {"id": "L6", "independent_of_error": True, "mathematically_valid": True, "global_scope": True, "verdict": "unknown"},
                ]
            }),
        ]
        srs2 = Track1SharedState()
        budget2 = SharedBudget(Track1Provider("fixture"), 32768, 6, Decimal("1.00"), [].append)
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies_cascade.pop(0), input_tokens=40, output_tokens=50, finish_reason="stop"
            ),
        ):
            _, _, _, l2_cnt2 = _review_and_extract(
                "Prove exact count.", solution, False, budget2, srs2, "R1", enable_isolated_l2=True,
            )
        self.assertEqual(l2_cnt2, 1)  # Only L1 admitted; L5 blocked topologically; L6 blocked as unknown
        self.assertEqual(len(srs2.active_pool()), 1)

    def test_t3_m2_dual_track_counterfactual_falsification_and_six_ablations(self):
        bad_r1 = "Step 1: gcd(6, 9) = 3.\nStep 2: SECRET_CONSENSUS_TRACE assumes n^2 = n (false).\nFinal answer: 10"
        bad_r2 = "Step 1: Same wrong claim n^2 = n.\nFinal answer: 10"
        cf_extract_hard = json.dumps({
            "routes_structurally_independent": False,
            "shared_unverified_assumption": True,
            "nodes": [
                {"id": "N1", "claim": "gcd(6, 9) = 3", "shared_across_routes": False, "depends_on": [], "impact": "low", "evidence_strength": "high", "global_scope": True, "check": {"step": 1, "lhs": "gcd(6, 9)", "rhs": "3"}},
                {"id": "N2", "claim": "n^2 = n", "shared_across_routes": True, "depends_on": [], "impact": "high", "evidence_strength": "low", "global_scope": True, "check": {"step": 1, "lhs": "n**2", "rhs": "n", "variable": "n"}},
            ],
        })
        cf_verify_hard = json.dumps({
            "results": [
                {"id": "N2", "verdict": "hard_contradiction", "doubt_score": 0.95, "reason": "n=2 gives 4 != 2", "counterexample_check": {"step": 1, "lhs": "n**2", "rhs": "n", "variable": "n"}},
            ]
        })
        res_switch = "Step 1: Correct derivation.\nFinal answer: 42"
        rev_pass = '{"verdict":"pass","first_error":0,"valid_prefix":1,"lemmas":[]}'
        replies_hard = [bad_r1, bad_r2, cf_extract_hard, cf_verify_hard, res_switch, rev_pass]
        events_hard: list[dict] = []
        budget_hard = SharedBudget(Track1Provider("fixture"), 49152, 8, Decimal("1.00"), events_hard.append)
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies_hard.pop(0), input_tokens=40, output_tokens=60, finish_reason="stop"
            ),
        ) as post_hard:
            out_hard = solve("Problem", "RiCL_v0.3", budget_hard)
        self.assertEqual(out_hard["status"], "completed")
        self.assertEqual(out_hard["final_answer"], "42")
        self.assertEqual(out_hard["cf_summary"]["outcome"], "hard_refutation")
        self.assertIn("salvage_switch", out_hard["action_sequence"])
        switch_msg = post_hard.call_args_list[4].kwargs["payload"]["messages"][0]["content"]
        self.assertIn("gcd(6, 9) = 3", switch_msg)
        self.assertIn("Refuted consensus assumption", switch_msg)

        cf_extract_soft = json.dumps({
            "routes_structurally_independent": False,
            "shared_unverified_assumption": True,
            "nodes": [
                {"id": "N1", "claim": "SECRET_SHARED_HYPOTHESIS is assumed", "shared_across_routes": True, "depends_on": [], "impact": "high", "evidence_strength": "low", "global_scope": True, "check": None},
            ],
        })
        cf_verify_soft = json.dumps({
            "results": [
                {"id": "N1", "verdict": "soft_doubt", "doubt_score": 0.75, "reason": "Unproved claim", "counterexample_check": None},
            ]
        })
        replies_soft = ["Step 1: TRACE_SECRET_ONE\nFinal answer: 99", "Step 1: TRACE_SECRET_TWO\nFinal answer: 99", cf_extract_soft, cf_verify_soft]
        budget_soft = SharedBudget(Track1Provider("fixture"), 49152, 8, Decimal("1.00"), [].append)
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies_soft.pop(0), input_tokens=40, output_tokens=60, finish_reason="stop"
            ),
        ) as post_soft:
            out_soft = solve("Problem", "RiCL_v0.3", budget_soft, abstain_threshold=0.70)
        self.assertEqual(out_soft["final_answer"], "99")
        self.assertEqual(out_soft["cf_summary"]["outcome"], "soft_doubt")
        self.assertLess(out_soft["confidence"], 0.70)
        self.assertEqual(out_soft["decision"], "abstained")
        cf_verify_prompt = post_soft.call_args_list[3].kwargs["payload"]["messages"][0]["content"]
        self.assertNotIn("TRACE_SECRET_ONE", cf_verify_prompt)
        self.assertNotIn("TRACE_SECRET_TWO", cf_verify_prompt)

        replies_wocf = ["Step 1: A\nFinal answer: 5", "Step 1: B\nFinal answer: 5"]
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies_wocf.pop(0), input_tokens=20, output_tokens=20, finish_reason="stop"
            ),
        ):
            out_wocf = solve("P", "RiCL_wo_CF", SharedBudget(Track1Provider("fixture"), 32768, 8, Decimal("1.00"), [].append))
        self.assertEqual(out_wocf["api_calls"], 2)
        self.assertEqual(out_wocf["stop_reason"], "consensus_passed")

        replies_nogate = [
            "Step 1: A\nFinal answer: 5",
            '{"verdict":"pass","first_error":0,"valid_prefix":1,"lemmas":[]}',
        ]
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies_nogate.pop(0), input_tokens=20, output_tokens=20, finish_reason="stop"
            ),
        ):
            out_nogate = solve("P", "RiCL_wo_ConsensusGate", SharedBudget(Track1Provider("fixture"), 32768, 8, Decimal("1.00"), [].append))
        self.assertEqual(out_nogate["stop_reason"], "review_passed")
        self.assertNotIn("scout_route", out_nogate["action_sequence"])

        fail_rev = '{"verdict":"fail","first_error":2,"valid_prefix":1,"error_constraint":"fix step 2","lemmas":[{"id":"L1","step":1,"claim":"Valid step.","premises":[],"global_scope":true}]}'
        for cond, seq_replies, expected_absent in (
            ("RiCL_wo_PrunedRepair", ["Step 1: Valid step.\nStep 2: Bad.\nFinal answer: 1", "Step 1: Diff.\nFinal answer: 2", fail_rev, fail_rev, "Step 1: Switch.\nFinal answer: 3", rev_pass], "pruned_repair"),
            ("RiCL_wo_Salvage", ["Step 1: Valid step.\nStep 2: Bad.\nFinal answer: 1", "Step 1: Diff.\nFinal answer: 2", fail_rev, fail_rev, "Step 1: Re-derive.\nFinal answer: 3", rev_pass], "salvage_switch"),
            ("RiCL_wo_DAG", ["Step 1: Valid step.\nStep 2: Bad.\nFinal answer: 1", "Step 1: Diff.\nFinal answer: 2", fail_rev, fail_rev, "Step 1: Rep.\nFinal answer: 3", rev_pass], "continue"),
            ("RiCL_wo_APRS", ["Step 1: Valid step.\nStep 2: Bad.\nFinal answer: 1", "Step 1: Diff.\nFinal answer: 2", fail_rev, fail_rev, "Step 1: Rep.\nFinal answer: 3", rev_pass], "continue"),
        ):
            seq = list(seq_replies)
            with patch(
                "ricl_experiment.runtime.providers.track1.post_chat_completion",
                side_effect=lambda *a, _seq=seq, **kw: ChatCompletionReply(
                    _seq.pop(0), input_tokens=20, output_tokens=20, finish_reason="stop"
                ),
            ):
                out_c = solve("P", cond, SharedBudget(Track1Provider("fixture"), 32768, 8, Decimal("1.00"), [].append))
            self.assertNotIn(expected_absent, out_c["action_sequence"], msg=cond)

    def test_m1_transferable_fact_filter_inline_l1_and_no_unconditioned_cf_refutation(self):
        self.assertFalse(is_transferable_fact("Let A = xy and B = 1 - x."))
        self.assertFalse(is_transferable_fact("Consider the normalized case p=q=r=s=1."))
        self.assertFalse(is_transferable_fact("Understand the problem conditions."))
        self.assertTrue(is_transferable_fact("Total edges in K_9 is choose(9, 2) = 36"))
        self.assertTrue(is_transferable_fact("x^2 + y^2 >= 2*x*y"))

        self.assertEqual(
            check_assertion_tiered({"step": 1, "lhs": "choose(9, 2)", "rhs": "36"}).tier,
            L1_PROVED,
        )
        # Closed 0-var inline math in prose promotes cleanly; contextual equations stay UNCHECKABLE
        from ricl_experiment.runtime.track1_verification import _auto_l1_check
        self.assertEqual(
            _auto_l1_check("Total edges in $K_9$ is $\\binom{9}{2} = 36$.", 1).tier,
            L1_PROVED,
        )
        self.assertEqual(
            _auto_l1_check("For valid configurations we have $2^6 = 64$.", 1).tier,
            L1_PROVED,
        )
        self.assertEqual(
            _auto_l1_check("Here $x + 1 = 5$ in our case.", 1).tier,
            L1_UNCHECKABLE,
        )

        # Unconditioned falsified check in cf_extract must NOT hard-refute when isolated cf_verify supports it
        cf_extract = json.dumps({
            "routes_structurally_independent": False,
            "shared_unverified_assumption": False,
            "nodes": [
                {"id": "N1", "claim": "p = 3", "shared_across_routes": True, "depends_on": [], "impact": "high", "evidence_strength": "high", "global_scope": True, "check": {"step": 1, "lhs": "p", "rhs": "3", "variable": "p"}},
            ],
        })
        cf_verify_ok = json.dumps({
            "results": [{"id": "N1", "verdict": "supported", "doubt_score": 0.05, "reason": "Holds under preconditions", "counterexample_check": None}],
        })
        replies = ["Step 1: p=3.\nFinal answer: 3", "Step 1: Also p=3.\nFinal answer: 3", cf_extract, cf_verify_ok]
        with patch(
            "ricl_experiment.runtime.providers.track1.post_chat_completion",
            side_effect=lambda *a, **kw: ChatCompletionReply(
                replies.pop(0), input_tokens=20, output_tokens=20, finish_reason="stop"
            ),
        ):
            out = solve("Find prime p.", "RiCL_v0.3", SharedBudget(Track1Provider("fixture"), 32768, 8, Decimal("1.00"), [].append))
        self.assertEqual(out["cf_summary"]["outcome"], "corroborated")
        self.assertEqual(out["final_answer"], "3")
        self.assertGreaterEqual(out["confidence"], 0.80)
