"""G0.3 verification tests: isolation, permissions, evaluators, ledger, and stats."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ricl_vnext.analysis.paired_stats import (
    cluster_bootstrap_ci,
    exact_mcnemar_binary,
    holm_bonferroni,
    paired_bootstrap_ci,
)
from ricl_vnext.core.checkpoint import CheckpointStore
from ricl_vnext.core.ledger import BudgetExceededError, BudgetLedger, BudgetLimits, LedgerEntry
from ricl_vnext.core.llm_client import BoundedLLMClient
from ricl_vnext.core.runner import Action
from ricl_vnext.core.state import EvidenceItem, Observation, SharedState, project_view
from ricl_vnext.envs.math_adapter import MathPoolEnv
from ricl_vnext.envs.pyworkspace_adapter import PyWorkspaceEnv
from ricl_vnext.eval_isolated.code_evaluator import evaluate_code_workspace
from ricl_vnext.eval_isolated.math_evaluator import cluster_wrong_answers, evaluate_math_output


def test_pyworkspace_isolation_and_replay_five_tasks(tmp_path: Path) -> None:
    """G0.3: Verify 5 distinct workspace checkpoints fork cleanly with zero cross-branch pollution."""
    for i in range(5):
        spec = {
            "task_id": f"Synthetic/Test_{i}",
            "public_prompt": f"Return x + {i}",
            "code_prompt": f"def fn(x):\n    return x + {i}\n",
            "public_check_src": (
                "import unittest\nfrom solution import fn\n"
                f"class TestCases(unittest.TestCase):\n    def test_1(self):\n        self.assertEqual(fn(1), {1 + i})\n"
                "if __name__ == '__main__':\n    unittest.main()\n"
            ),
        }
        env = PyWorkspaceEnv(spec)
        try:
            env.reset(spec["task_id"], seed=42)
            r0 = env.act(Action("run_public_check"))
            assert r0.ok is True
            env.act(Action("write_file", {"path": "solution.py", "content": f"def fn(x):\n    return x + {i}  # v2\n"}))
            ckpt = env.checkpoint()
            parent_fp = env.fingerprint()
            assert ckpt.env_hash == parent_fp

            store = CheckpointStore(tmp_path / "ckpts")
            store.save(ckpt)
            loaded_ckpt, _ = store.load(ckpt.checkpoint_id)
            assert loaded_ckpt.env_hash == parent_fp

            b1 = env.fork(ckpt, f"b1_{i}")
            b2 = env.fork(ckpt, f"b2_{i}")
            try:
                assert b1.fingerprint() == parent_fp
                assert b2.fingerprint() == parent_fp
                b1.act(Action("write_file", {"path": "solution.py", "content": "def fn(x):\n    return -999\n"}))
                assert b1.fingerprint() != parent_fp
                assert b2.fingerprint() == parent_fp
                assert env.fingerprint() == parent_fp
                # Re-verify public check on b2 remains passing while b1 fails
                assert b2.act(Action("run_public_check")).ok is True
                assert b1.act(Action("run_public_check")).ok is False
            finally:
                b1.close()
                b2.close()
        finally:
            env.close()


def test_shared_state_permissions_and_stale_invalidation() -> None:
    """G0.3: Independent policy cannot read peer messages; file writes mark old evidence stale."""
    state = SharedState(
        task_id="T1",
        episode_id="ep1",
        state_version=1,
        public_task={"prompt": "solve", "gold": "SECRET_MUST_BE_STRIPPED"},
    )
    state.evidence["e_raw"] = EvidenceItem(
        id="e_raw",
        kind="raw_observation",
        payload="solution.py line 1 ok",
        source_actor="donor_0",
        source_action="read_file",
        parents=[],
        env_version=1,
        visibility="shared",
        validity="current",
        evidence_grade="env_observed",
        applicable_files=["solution.py"],
    )
    state.evidence["e_hyp"] = EvidenceItem(
        id="e_hyp",
        kind="hypothesis",
        payload="maybe off-by-one",
        source_actor="donor_0",
        source_action="propose",
        parents=["e_raw"],
        env_version=1,
        visibility="shared",
        validity="current",
        evidence_grade="model_proposed",
        ancestor_group_id="anc_1",
    )
    state.evidence["e_hyp_dup"] = EvidenceItem(
        id="e_hyp_dup",
        kind="hypothesis",
        payload="paraphrase of off-by-one",
        source_actor="donor_1",
        source_action="propose",
        parents=["e_hyp"],
        env_version=1,
        visibility="shared",
        validity="current",
        evidence_grade="model_proposed",
        ancestor_group_id="anc_1",
    )
    state.observation_log.append(
        Observation(step=1, actor_id="donor_0", action_type="read_file", action_payload={}, output="ok", ok=True, env_version=1)
    )

    v_ind = project_view(state, "independent", "agent_1")
    assert "gold" not in v_ind["public_task"]
    assert v_ind["evidence"] == []
    assert v_ind["observations"] == []

    v_raw = project_view(state, "raw_only", "agent_1")
    assert [e["id"] for e in v_raw["evidence"]] == ["e_raw"]

    v_prov = project_view(state, "provenance_aware", "agent_1")
    assert [e["id"] for e in v_prov["evidence"]] == ["e_raw", "e_hyp"]

    state.mark_file_modified("solution.py")
    assert state.evidence["e_raw"].validity == "stale"


def test_llm_client_strips_reasoning_content_and_enforces_ledger(tmp_path: Path) -> None:
    """Verify hidden reasoning_content is dropped and BudgetLedger stops before cap."""
    def fake_post(messages, params):
        return {
            "content": "Final Answer: \\boxed{42}",
            "reasoning_content": "SECRET_HIDDEN_COT_NEVER_STORE",
            "request_id": "req_123",
            "model": "glm-5.3-flash",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            "latency_s": 0.1,
        }

    client = BoundedLLMClient(model="glm-5.3-flash", mock_fn=fake_post)
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = BudgetLedger(BudgetLimits(max_llm_calls=1, max_usd=1.0), ledger_path=ledger_path)

    resp = client.chat(
        [{"role": "user", "content": "hi"}],
        ledger=ledger,
        run_id="r1",
        study_id="G0",
        task_id="t1",
        arm="smoke",
        repeat=0,
        role="solver",
        call_prefix="r1:t1:0",
    )
    assert resp.ok is True
    assert "SECRET_HIDDEN_COT" not in resp.content
    assert ledger.llm_calls == 1

    # Duplicate call_id is idempotent
    dup_ok = ledger.record(
        LedgerEntry(
            call_id="r1:t1:0:att0",
            run_id="r1",
            study_id="G0",
            task_id="t1",
            arm="smoke",
            repeat=0,
            role="solver",
            kind="llm",
            model="glm-5.3-flash",
            gateway="mock",
            request_id="req_123",
            ok=True,
            is_retry=False,
            prompt_tokens=100,
            output_tokens=50,
            reasoning_tokens=None,
            total_tokens=150,
            usd_cost=0.0,
            usage_unknown=False,
            latency_s=0.1,
        )
    )
    assert dup_ok is False
    assert ledger.llm_calls == 1

    with pytest.raises(BudgetExceededError):
        client.chat(
            [{"role": "user", "content": "second"}],
            ledger=ledger,
            run_id="r1",
            study_id="G0",
            task_id="t2",
            arm="smoke",
            repeat=0,
            role="solver",
            call_prefix="r1:t2:0",
        )


def test_evaluators_never_mark_empty_or_crash_as_correct(tmp_path: Path) -> None:
    math_dir = tmp_path / "hidden_math"
    math_dir.mkdir()
    (math_dir / "M1.json").write_text(json.dumps({"task_id": "M1", "answer": "\\frac{1}{2}"}), encoding="utf-8")

    r_ok = evaluate_math_output(task_id="M1", arm="a", repeat=0, output_text="Thus \\boxed{0.5}", answer_key_dir=math_dir)
    assert r_ok.y_true == 1

    r_wrong = evaluate_math_output(task_id="M1", arm="a", repeat=0, output_text="\\boxed{2/3}", answer_key_dir=math_dir)
    assert r_wrong.y_true == 0

    r_empty = evaluate_math_output(task_id="M1", arm="a", repeat=0, output_text="   ", answer_key_dir=math_dir)
    assert r_empty.y_true == 0

    r_unk = evaluate_math_output(task_id="M1", arm="a", repeat=0, output_text="Maybe around a half or so.", answer_key_dir=math_dir)
    assert r_unk.y_true is None and r_unk.eval_status == "eval_unknown"

    clusters = cluster_wrong_answers(["\\frac{2}{4}", "0.5", "0.75", None])
    assert clusters[0] == clusters[1]
    assert clusters[2] != clusters[0]
    assert clusters[3] is None

    # Isolated code evaluator test
    code_dir = tmp_path / "hidden_code"
    code_dir.mkdir()
    (code_dir / "C1.json").write_text(
        json.dumps(
            {
                "task_id": "C1",
                "all_test_methods": ["test_1", "test_2"],
                "hidden_test_methods": ["test_2"],
                "test_src": (
                    "import unittest\n"
                    "class TestCases(unittest.TestCase):\n"
                    "    def test_1(self):\n        self.assertEqual(add(1, 2), 3)\n"
                    "    def test_2(self):\n        self.assertEqual(add(-1, 1), 0)\n"
                ),
            }
        ),
        encoding="utf-8",
    )
    ws = tmp_path / "ws"
    ws.mkdir()
    # Passes public test_1 only, fails hidden test_2
    (ws / "solution.py").write_text("def add(a, b):\n    return 3\n", encoding="utf-8")
    ev_fail = evaluate_code_workspace(task_id="C1", arm="a", repeat=0, workspace_dir=ws, hidden_eval_dir=code_dir)
    assert ev_fail.y_true == 0
    (ws / "solution.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    ev_pass = evaluate_code_workspace(task_id="C1", arm="a", repeat=0, workspace_dir=ws, hidden_eval_dir=code_dir)
    assert ev_pass.y_true == 1


def test_math_env_calc_sandbox_and_stats() -> None:
    env = MathPoolEnv({"task_id": "M1", "problem": "What is 2+2?"}, allow_python_tool=True)
    env.reset("M1", 42)
    obs = env.act(Action("run_python_calc", {"code": "print(2 + 2)"}))
    assert obs.ok is True and obs.output == "4"
    obs_bad = env.act(Action("run_python_calc", {"code": "import os; print(os.listdir('.'))"}))
    assert obs_bad.ok is False

    boot = paired_bootstrap_ci([1, 1, 0, 1, 0, 1], [0, 1, 0, 0, 0, 1], n_boot=500, seed=42)
    assert boot["n"] == 6 and boot["diff"] > 0
    mc = exact_mcnemar_binary([1, 1, 0, 1], [0, 1, 0, 0])
    assert mc["w_to_r"] == 2 and mc["r_to_w"] == 0
    cl = cluster_bootstrap_ci({"f1": [(1, 0), (1, 1)], "f2": [(0, 0)]}, n_boot=300)
    assert cl["n_clusters"] == 2
    adj = holm_bonferroni([0.01, 0.04, float("nan")])
    assert adj[0] == 0.02 and adj[1] == 0.04
