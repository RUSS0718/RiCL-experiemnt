"""Tests for audited, symmetric post-batch auto-retry of provider_error runs."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from ricl_experiment.track1 import CandidateProblem
from ricl_experiment.track1_phase_c import _resolve_api_key, run_b1_sc_runtime, run_phase_c


def _write_ds(ds_dir: Path, probs: list[CandidateProblem]) -> None:
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "problems.jsonl").write_text(
        "\n".join(json.dumps(p.public_dict()) for p in probs) + "\n", encoding="utf-8"
    )
    (ds_dir / "answer_key.jsonl").write_text(
        "\n".join(json.dumps(p.answer_key_dict()) for p in probs) + "\n", encoding="utf-8"
    )


def test_phase_c_retries_only_provider_errors_symmetrically_with_backup(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    probs = [
        CandidateProblem("p_err", "omni_math", "diff_7", "g1", "1+1", "2"),
        CandidateProblem("p_wrong", "omni_math", "diff_7", "g2", "2+2", "4"),
        CandidateProblem("p_trunc", "omni_math", "diff_7", "g3", "3+3", "6"),
    ]
    _write_ds(ds_dir, probs)

    attempts: dict[tuple[str, str], int] = {}

    def _fake_sub(cmd, **kwargs):
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        pid = cmd[cmd.index("--problem-id") + 1]
        cond = cmd[cmd.index("--condition") + 1]
        out_dir.mkdir(parents=True, exist_ok=True)
        n = attempts.get((pid, cond), 0) + 1
        attempts[(pid, cond)] = n

        if pid == "p_err" and n == 1:
            payload = {
                "condition": cond, "status": "failed", "stop_reason": "timeout",
                "final_answer": None, "known_total_tokens": 500, "api_calls": 1,
                "estimated_or_reserved_usd": "0.001", "wall_time_s": 1.0,
            }
        elif pid == "p_trunc":
            payload = {
                "condition": cond, "status": "failed", "stop_reason": "empty_content_at_output_limit",
                "final_answer": None, "known_total_tokens": 8192, "api_calls": 1,
                "estimated_or_reserved_usd": "0.001", "wall_time_s": 1.0,
            }
        elif pid == "p_wrong":
            payload = {
                "condition": cond, "status": "completed", "stop_reason": "review_passed",
                "final_answer": "99", "known_total_tokens": 800, "api_calls": 2,
                "estimated_or_reserved_usd": "0.001", "wall_time_s": 1.0,
            }
        else:
            payload = {
                "condition": cond, "status": "completed", "stop_reason": "consensus_passed",
                "final_answer": "2", "known_total_tokens": 900, "api_calls": 2,
                "estimated_or_reserved_usd": "0.001", "wall_time_s": 1.0,
            }
        payload["problem_id"] = pid
        (out_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")
        return type("Proc", (), {"returncode": 0 if payload["status"] == "completed" else 1, "stderr": ""})()

    out_dir = tmp_path / "phase_c_out"
    with (
        patch.dict("os.environ", {"BASE_URL": "https://api.siliconflow.cn/v1", "MODEL": "deepseek-ai/DeepSeek-V4.1-Flash", "API_KEY": "sk-test", "RICL_RUNTIME_REV": "a" * 40}),
        patch("ricl_experiment.track1_phase_c.load_problem_split", return_value=probs),
        patch("ricl_experiment.track1_phase_c.subprocess.run", side_effect=_fake_sub),
    ):
        summary = run_phase_c(
            tmp_path,
            ds_dir,
            None,
            out_dir,
            conditions=("B2", "RiCL_v0.3"),
            max_workers=4,
            provider_retry_passes=2,
        )

    assert attempts[("p_err", "B2")] == 2
    assert attempts[("p_err", "RiCL_v0.3")] == 2
    assert attempts[("p_wrong", "B2")] == 1
    assert attempts[("p_trunc", "RiCL_v0.3")] == 1
    assert summary["provider_retry_audit"]["before_provider_errors"] == 2
    assert summary["provider_retry_audit"]["after_provider_errors"] == 0
    assert summary["provider_retry_audit"]["passes_executed"] == 1
    assert (out_dir / "pre_provider_retry_pass1" / "records.jsonl").is_file()
    assert (out_dir / "pre_provider_retry_pass1" / "runs" / "B2" / "p_err" / "run.json").is_file()


def test_b1_sc_retries_provider_error_rollout_after_batch(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds_sc"
    probs = [CandidateProblem("p1", "omni_math", "diff_7", "g1", "1+1", "2")]
    _write_ds(ds_dir, probs)

    seen_calls: dict[str, int] = {}

    def _fake_sub(cmd, **kwargs):
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        r_name = out_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        seen_calls[r_name] = seen_calls.get(r_name, 0) + 1
        if r_name == "r2" and seen_calls[r_name] == 1:
            payload = {"status": "failed", "stop_reason": "timeout", "final_answer": None, "known_total_tokens": 100}
        else:
            payload = {"status": "completed", "stop_reason": "pass_at_1_sampled", "final_answer": "2", "known_total_tokens": 500}
        (out_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")
        return type("Proc", (), {"returncode": 0, "stderr": ""})()

    out_dir = tmp_path / "b1sc_out"
    with (
        patch.dict("os.environ", {"BASE_URL": "https://api.siliconflow.cn/v1", "MODEL": "deepseek-ai/DeepSeek-V4.1-Flash", "API_KEY": "sk-test", "RICL_RUNTIME_REV": "a" * 40}),
        patch("ricl_experiment.track1_phase_c.load_problem_split", return_value=probs),
        patch("ricl_experiment.track1_phase_c.subprocess.run", side_effect=_fake_sub),
    ):
        summary = run_b1_sc_runtime(
            tmp_path,
            ds_dir,
            out_dir,
            n_rollouts=3,
            max_workers=3,
            provider_retry_passes=2,
        )

    assert seen_calls == {"r1": 1, "r2": 2, "r3": 1}
    assert summary["failed_rollouts"] == 0
    assert summary["provider_retry_audit"]["before_provider_errors"] == 1
    assert summary["provider_retry_audit"]["after_provider_errors"] == 0
    assert (out_dir / "pre_provider_retry_pass1" / "runs" / "p1" / "r2" / "run.json").is_file()


def test_resolve_api_key_prefers_api_key_guo_for_aigcpro() -> None:
    with patch.dict("os.environ", {"API_KEY": "sk-default", "API_KEY_GUO": "sk-guo"}):
        assert _resolve_api_key("https://eo.aigcpro.org/v1") == "sk-guo"
        assert _resolve_api_key("https://eo.aigcpro.org") == "sk-guo"
        assert _resolve_api_key("https://api.siliconflow.cn/v1") == "sk-default"
        assert _resolve_api_key("https://eo.aigcpro.org", api_key_env="API_KEY") == "sk-default"
