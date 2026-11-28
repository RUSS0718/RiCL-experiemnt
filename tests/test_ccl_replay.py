"""Offline tests for A5 controlled causal replay (C0-C3, T1-T5) and track3-pilot80 hygiene."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ricl_experiment.ccl_replay import (
    _matched_random_prune_steps,
    build_pilot_dev_split,
    harvest_checkpoints,
    run_ccl_consensus,
    run_ccl_failure,
)
from ricl_experiment.datasets.manifest import normalize_problem, problem_fingerprint
from ricl_experiment.runtime.providers.chat_completions import ChatCompletionReply
from ricl_experiment.track1 import CandidateProblem, load_problem_split

EXP_ROOT = Path(__file__).resolve().parents[1]


def test_pilot80_zero_overlap_with_historical_sets_and_beyondaime(tmp_path: Path) -> None:
    repo_root = EXP_ROOT
    out_dir = tmp_path / "pilot80"
    manifest = build_pilot_dev_split(repo_root, out_dir, omni_quota=50, olympiad_quota=30, e2e_count=30)
    assert manifest["n_problems"] == 80
    assert len(manifest["e2e30_problem_ids"]) == 30

    pilot_probs = load_problem_split(out_dir)
    pilot_fps = {problem_fingerprint(normalize_problem(p.problem)) for p in pilot_probs}

    for hist in (
        repo_root / "results/track2-frozen200/dataset",
        repo_root / "data/track1-dev30-v2",
        repo_root / "data/track1-dev30",
    ):
        hist_fps = {problem_fingerprint(normalize_problem(p.problem)) for p in load_problem_split(hist)}
        assert pilot_fps.isdisjoint(hist_fps)

    ba_df = pd.read_parquet(repo_root / "data/track1-sources/beyondaime.parquet")
    ba_fps = {problem_fingerprint(normalize_problem(str(t))) for t in ba_df["problem"].tolist()}
    assert pilot_fps.isdisjoint(ba_fps)


def test_ccl_consensus_and_failure_replay_offline(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    probs = [
        CandidateProblem("p_cbw", "omni_math", "diff_7", "g1", "Solve x^2=x", "2"),
        CandidateProblem("p_ok", "omni_math", "diff_7", "g2", "Compute 3+4", "7"),
    ]
    (ds_dir / "problems.jsonl").write_text(
        "\n".join(json.dumps(p.public_dict()) for p in probs) + "\n", encoding="utf-8"
    )
    (ds_dir / "answer_key.jsonl").write_text(
        "\n".join(json.dumps(p.answer_key_dict()) for p in probs) + "\n", encoding="utf-8"
    )

    cons_ckpts = [
        {
            "problem_id": "p_cbw", "question_group_id": "g1", "is_cbw": True, "r1_correct": False,
            "r1_text": "Step 1: x^2=x for all x.\nFinal answer: 1", "r1_answer": "1", "r1_steps": ["x^2=x for all x."],
            "r2_text": "Step 1: Same x^2=x.\nFinal answer: 1", "r2_answer": "1", "r2_steps": ["Same x^2=x."],
            "prep_tokens_routes": 200,
        },
        {
            "problem_id": "p_ok", "question_group_id": "g2", "is_cbw": False, "r1_correct": True,
            "r1_text": "Step 1: Sum is 7.\nFinal answer: 7", "r1_answer": "7", "r1_steps": ["Sum is 7."],
            "r2_text": "Step 1: Count equals 7.\nFinal answer: 7", "r2_answer": "7", "r2_steps": ["Count equals 7."],
            "prep_tokens_routes": 200,
        },
    ]
    cons_path = tmp_path / "frozen_consensus.jsonl"
    cons_path.write_text("\n".join(json.dumps(c) for c in cons_ckpts) + "\n", encoding="utf-8")

    # Random prune matches char budget approximately
    kept = _matched_random_prune_steps(["aaaa", "bbbb", "cccc"], 1, "seed1")
    assert 1 <= len(kept) <= 2

    def _mock_post(url, *, payload, **kwargs):
        txt = payload["messages"][0]["content"]
        if "Solve x^2=x" in txt and "disproved by counterexample" in txt:
            return ChatCompletionReply("Step 1: Fixed.\nFinal answer: 2", input_tokens=20, output_tokens=20, finish_reason="stop")
        if "Inspect whether they are genuinely independent" in txt:
            if "Solve x^2=x" in txt:
                return ChatCompletionReply(json.dumps({
                    "routes_structurally_independent": False, "shared_unverified_assumption": True,
                    "nodes": [{"id": "N1", "claim": "n^2 = n", "shared_across_routes": True, "depends_on": [], "impact": "high", "evidence_strength": "low", "global_scope": True, "check": {"step": 1, "lhs": "n**2", "rhs": "n", "variable": "n"}}],
                }), input_tokens=20, output_tokens=20, finish_reason="stop")
            return ChatCompletionReply(json.dumps({
                "routes_structurally_independent": False, "shared_unverified_assumption": True,
                "nodes": [{"id": "N1", "claim": "Shared unproven guess", "shared_across_routes": True, "depends_on": [], "impact": "high", "evidence_strength": "low", "global_scope": True, "check": None}],
            }), input_tokens=20, output_tokens=20, finish_reason="stop")
        if "Falsification audit in strict isolation" in txt:
            if "Final answer: 1" in txt or "Solve x^2=x" in txt:
                return ChatCompletionReply(json.dumps({"results": [{"id": "N1", "verdict": "hard_contradiction", "doubt_score": 0.95, "counterexample_check": {"step": 1, "lhs": "n**2", "rhs": "n", "variable": "n"}}]}), input_tokens=20, output_tokens=20, finish_reason="stop")
            return ChatCompletionReply(json.dumps({"results": [{"id": "N1", "verdict": "soft_doubt", "doubt_score": 0.65}]}), input_tokens=20, output_tokens=20, finish_reason="stop")
        return ChatCompletionReply('{"verdict":"pass","error_reason":""}', input_tokens=20, output_tokens=20, finish_reason="stop")

    with (
        patch.dict("os.environ", {"API_KEY": "vllm-local-key-9f8e7d6c"}),
        patch("ricl_experiment.runtime.providers.track1.post_chat_completion", side_effect=_mock_post),
    ):
        csum = run_ccl_consensus(
            EXP_ROOT, ds_dir, cons_path, tmp_path / "ccl_cons_out",
            base_url="http://127.0.0.1:8000/v1", model="Qwen/Qwen3-8B",
            arms=("C0", "C3"), max_workers=1,
        )
    # C3 fixed CBW p_cbw -> 2 AND preserved correct consensus p_ok -> 7!
    assert csum["arms"]["C3"]["cbw_corrected_rate"] == 1.0
    assert csum["arms"]["C3"]["correct_flip_wrong_rate"] == 0.0

    # Test T1/T2/T3/T5 failure replay
    fail_ckpts = [
        {
            "problem_id": "p_cbw", "question_group_id": "g1", "r1_correct": False,
            "r1_steps": ["Good step 1.", "Bad step 2.", "Independent step 3."],
            "r1_valid_prefix": 1, "r1_first_error": 2, "r1_error_constraint": "Avoid division.",
            "r1_salvaged_pool": {"L1": ["Good step 1.", "L2-Reviewed"], "L3": ["Independent step 3.", "L2-Isolated-Reviewed"]},
            "r1_failed_constraints": ["Avoid division."],
            "r1_graph_nodes": [{"id": "L1", "step": 1, "claim": "Good step 1.", "global_scope": True}],
            "prep_tokens_routes": 200, "prep_tokens_full": 320,
        }
    ]
    fail_path = tmp_path / "frozen_failure.jsonl"
    fail_path.write_text(json.dumps(fail_ckpts[0]) + "\n", encoding="utf-8")

    def _mock_fail(url, *, payload, **kwargs):
        txt = payload["messages"][0]["content"]
        ans = "2" if "Independent step 3" in txt else "9"
        return ChatCompletionReply(f"Step 1: Derived.\nFinal answer: {ans}", input_tokens=20, output_tokens=20, finish_reason="stop")

    with (
        patch.dict("os.environ", {"API_KEY": "vllm-local-key-9f8e7d6c"}),
        patch("ricl_experiment.runtime.providers.track1.post_chat_completion", side_effect=_mock_fail),
    ):
        fsum = run_ccl_failure(
            EXP_ROOT, ds_dir, fail_path, tmp_path / "ccl_fail_out",
            base_url="http://127.0.0.1:8000/v1", model="Qwen/Qwen3-8B",
            arms=("T1", "T2", "T3", "T5"), max_workers=1,
        )
    assert fsum["arms"]["T5"]["recovery_rate"] == 1.0
    assert fsum["arms"]["T3"]["recovery_rate"] == 0.0


def test_harvest_checkpoints_runs_review_and_extract_on_failure(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds_harvest"
    ds_dir.mkdir()
    prob = CandidateProblem("p_fail", "omni_math", "diff_7", "g1", "Find x^2+1 when x=2.", "5")
    (ds_dir / "problems.jsonl").write_text(json.dumps(prob.public_dict()) + "\n", encoding="utf-8")
    (ds_dir / "answer_key.jsonl").write_text(json.dumps(prob.answer_key_dict()) + "\n", encoding="utf-8")

    def _mock_post(url, *, payload, **kwargs):
        txt = payload["messages"][0]["content"]
        if "Audit this solution against the problem" in txt:
            return ChatCompletionReply(json.dumps({
                "verdict": "fail",
                "first_error": 2,
                "valid_prefix": 1,
                "error_constraint": "Do not drop the constant 1.",
                "check": None,
                "lemmas": [
                    {
                        "id": "L1", "step": 1, "claim": "2^2 = 4.",
                        "source_quote": "We have 2^2 = 4.", "premises": [], "global_scope": True,
                        "check": {"step": 1, "lhs": "2**2", "rhs": "4", "at": None},
                    }
                ],
            }), input_tokens=30, output_tokens=30, finish_reason="stop")
        if "different, concise mathematical method" in txt:
            return ChatCompletionReply("Step 1: Evaluate directly.\nFinal answer: 6", input_tokens=20, output_tokens=20, finish_reason="stop")
        return ChatCompletionReply("Step 1: We have 2^2 = 4.\nStep 2: Drop constant 1.\nFinal answer: 4", input_tokens=20, output_tokens=20, finish_reason="stop")

    out_dir = tmp_path / "harvest_out"
    with (
        patch.dict("os.environ", {"API_KEY": "vllm-local-key-9f8e7d6c"}),
        patch("ricl_experiment.runtime.providers.track1.post_chat_completion", side_effect=_mock_post),
    ):
        hsum = harvest_checkpoints(
            EXP_ROOT, ds_dir, out_dir,
            base_url="http://127.0.0.1:8000/v1", model="Qwen/Qwen3-8B",
            max_workers=1,
        )
    assert hsum["completed"] == 1
    assert hsum["frozen_failure_count"] == 1
    frozen = [json.loads(l) for l in (out_dir / "frozen_failure.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert frozen[0]["r1_verdict"] == "fail"
    assert list(frozen[0]["r1_salvaged_pool"].values()) == [["2^2 = 4.", "L1-Executable-Verified"]]
