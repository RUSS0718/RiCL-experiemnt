"""Offline unit tests for WP19 P2 randomized live confirmation runner (0 API / 0 GPU)."""

from __future__ import annotations

import collections
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import scripts.run_wp19_p2_live_confirm as p2_live
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError, CallRecord
from ricl_experiment.runtime.providers.chat_completions import (
    ChatCompletionReply,
    ProviderHTTPError,
)


def test_reserve_resolution_and_disjoint_stratified_splits() -> None:
    lock = p2_live.build_p2_live_dataset(overwrite=False)
    ds = lock["dataset"]
    assert ds["reserve_verified_n"] == 1996
    assert ds["main100_n"] == 100
    assert ds["smoke10_n"] == 10
    assert ds["main100_source_counts"] == {"math500": 14, "olympiadbench": 17, "omni_short": 69}
    assert ds["smoke10_source_counts"] == {"math500": 1, "olympiadbench": 2, "omni_short": 7}
    assert all(v == 0 for v in ds["overlap_checks"].values())
    assert lock["protocol_safe_static_schedule"] == [8, 8] + [1] * 16


@pytest.mark.parametrize("n_probs", [10, 100])
def test_balanced_latin_square_schedules_n10_and_n100(n_probs: int) -> None:
    pids = [f"prob_{i:03d}" for i in range(n_probs)]
    sched = p2_live.build_balanced_latin_schedule(pids, p2_live.ARMS)
    assert len(sched) == n_probs * 3

    arms_by_pid: dict[str, set[str]] = collections.defaultdict(set)
    arms_by_wave: dict[tuple[int, int], list[str]] = collections.defaultdict(list)
    for item in sched:
        arms_by_pid[item["problem_id"]].add(item["arm"])
        arms_by_wave[(item["block_idx"], item["wave"])].append(item["arm"])

    assert all(arms_by_pid[pid] == set(p2_live.ARMS) for pid in pids)
    full_blocks = n_probs // 3
    for b in range(full_blocks):
        for w in range(3):
            assert sorted(arms_by_wave[(b, w)]) == sorted(p2_live.ARMS)


def test_dry_run_mock_end_to_end_and_idempotent_resume(tmp_path: Path) -> None:
    problems = p2_live.load_split_problems("smoke10", limit=6)
    clients, probe_info = p2_live.configure_p2_live_clients(dry_run=True)

    summary = p2_live.run_schedule_stage(
        split_name="dry_run_mock",
        problems=problems,
        clients=clients,
        probe_info=probe_info,
        out_dir=tmp_path,
        problem_workers=2,
        max_api_concurrency=12,
        resume=False,
        overwrite=True,
    )
    op = summary["operational_health"]
    assert op["zero_overshoot_violations"] == 0
    assert op["serial_decision_mismatches"] == 0

    arms = summary["arm_summaries"]
    assert arms["p2_safe_b8"]["n_problems"] == 6
    assert arms["protocol_safe_static_b8"]["n_problems"] == 6
    assert arms["full_batch_8x4"]["n_problems"] == 6
    assert arms["p2_safe_b8"]["mean_extra_calls"] == 0.0
    assert arms["protocol_safe_static_b8"]["mean_extra_calls"] == 0.0
    assert arms["full_batch_8x4"]["mean_extra_calls"] > 0.0
    assert arms["p2_safe_b8"]["mean_retry_waste_tokens"] > 0.0

    # Verify idempotent resume does not duplicate completed pairs
    resumed = p2_live.run_schedule_stage(
        split_name="dry_run_mock",
        problems=problems,
        clients=clients,
        probe_info=probe_info,
        out_dir=tmp_path,
        problem_workers=2,
        max_api_concurrency=12,
        resume=True,
        overwrite=False,
    )
    assert resumed["arm_summaries"]["p2_safe_b8"]["n_problems"] == 6
    runs_lines = (tmp_path / "dry_run_mock_runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(runs_lines) == 18


def test_main100_safety_gate_blocks_without_confirm_and_smoke10(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit):
        p2_live.main(["--stage", "main100"])

    monkeypatch.setattr(p2_live, "OUT_DIR", tmp_path)
    with pytest.raises(SystemExit):
        p2_live.main(["--stage", "main100", "--confirm-main100"])

    bad_summary = tmp_path / "smoke10_summary.json"
    bad_summary.write_text(
        json.dumps({"operational_health": {"zero_overshoot_violations": 1, "serial_decision_mismatches": 0}}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        p2_live.main(["--stage", "main100", "--confirm-main100"])

    with pytest.raises(SystemExit):
        p2_live.main(["--stage", "main100-hard"])


def test_planb_hard100_dataset_lock_and_disjointness() -> None:
    lock = p2_live.build_planb_hard100_dataset(overwrite=False)
    ds = lock["dataset"]
    assert ds["reserve_verified_n"] == 1996
    assert ds["hard_v2_pool_n"] == 822
    assert ds["main100_hard_n"] == 100
    assert ds["main100_hard_source_counts"] == {"math500": 5, "olympiadbench": 41, "omni_short": 54}
    assert all(v == 0 for v in ds["overlap_checks"].values())
    assert lock["protocol_safe_static_schedule"] == [8, 6] + [1] * 18


def test_fallback_glm_client_switches_on_jiyuan_exhaustion() -> None:
    class _ExhaustingPrimary:
        host = p2_live.TR_HOST
        api_model = p2_live.TR_MODEL

        def __init__(self) -> None:
            self.calls = 0

        def complete_messages_tracked(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[Any, ...]:
            del messages, kwargs
            self.calls += 1
            if self.calls == 1:
                rec = CallRecord(
                    role="r0",
                    model=p2_live.TR_MODEL,
                    key_env="JIYUAN_1",
                    ok=True,
                    prompt_tokens=100,
                    output_tokens=1000,
                    reasoning_tokens=800,
                    total_tokens=1100,
                    finish_reason="stop",
                    latency_s=1.5,
                )
                return r"\boxed{42}", "think", rec, {"attempts": 1, "failed_attempts": 0, "timeout_count": 0, "http_429_count": 0, "exhausted": False}
            if self.calls == 2:
                raise AllKeysExhaustedError("JIYUAN_1/2 HTTP 402")
            raise AssertionError("Primary should not be called after permanent failover")

    class _FallbackAigc:
        host = p2_live.AIGC_HOST
        api_model = p2_live.TR_MODEL

        def complete_messages_tracked(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[Any, ...]:
            del messages, kwargs
            rec = CallRecord(
                role="r1",
                model=p2_live.TR_MODEL,
                key_env="API_KEY_GUO",
                ok=True,
                prompt_tokens=100,
                output_tokens=1000,
                reasoning_tokens=800,
                total_tokens=1100,
                finish_reason="stop",
                latency_s=1.2,
            )
            return r"\boxed{42}", "think", rec, {"attempts": 1, "failed_attempts": 0, "timeout_count": 0, "http_429_count": 0, "exhausted": False}

    prob = CareProblem(
        problem_id="wp19_p2_h100_test__0001",
        question_group_id="test:1",
        source="omni_short",
        difficulty_tag="omni_short:5.0-5.5",
        split="test",
        problem="What is 6*7?",
        reference_answer="42",
    )
    glm_router = p2_live.FallbackGLMClient(_ExhaustingPrimary(), _FallbackAigc())

    tr_pri = p2_live._generate_p2_tracked_trace(prob, 0, "p2_safe_b8", 1, glm_router)
    assert tr_pri["telemetry"]["host"] == p2_live.TR_HOST
    assert tr_pri["telemetry"]["usd_all_in"] == pytest.approx((100 * 0.12 + 1000 * 0.42) / 1e6)
    assert not glm_router.using_fallback

    tr_fb1 = p2_live._generate_p2_tracked_trace(prob, 0, "p2_safe_b8", 3, glm_router)
    assert tr_fb1["telemetry"]["host"] == p2_live.AIGC_HOST
    assert tr_fb1["telemetry"]["key_env"] == "API_KEY_GUO"
    assert tr_fb1["telemetry"]["failover_triggered"] is True
    assert tr_fb1["telemetry"]["usd_all_in"] == pytest.approx((100 * 0.80 + 1000 * 3.20) / 1e6)
    assert glm_router.using_fallback and glm_router.failover_events == 1

    tr_fb2 = p2_live._generate_p2_tracked_trace(prob, 0, "p2_safe_b8", 5, glm_router)
    assert tr_fb2["telemetry"]["host"] == p2_live.AIGC_HOST


def test_dry_run_planb_tau055_and_coupled_replay(tmp_path: Path) -> None:
    problems = p2_live.load_split_problems("main100_hard", limit=6)
    clients, probe_info = p2_live.configure_p2_live_clients(dry_run=True, allow_glm_aigc_fallback=True)
    summary = p2_live.run_schedule_stage(
        split_name="dry_run_planb",
        problems=problems,
        clients=clients,
        probe_info=probe_info,
        out_dir=tmp_path,
        problem_workers=2,
        max_api_concurrency=12,
        resume=False,
        overwrite=True,
        tau=p2_live.PLANB_TAU,
    )
    op = summary["operational_health"]
    assert op["zero_overshoot_violations"] == 0
    assert op["serial_decision_mismatches"] == 0

    arms = summary["arm_summaries"]
    assert arms["p2_safe_b8"]["mean_extra_calls"] == 0.0
    assert arms["protocol_safe_static_b8"]["mean_extra_calls"] == 0.0
    assert arms["full_batch_8x4"]["mean_extra_calls"] > 0.0
    assert arms["p2_safe_b8"]["mean_rounds"] < arms["protocol_safe_static_b8"]["mean_rounds"]

    coupled = summary["coupled_same_stream_replay"]
    assert coupled["protocol_safe_static_schedule"] == [8, 6] + [1] * 18
    assert coupled["on_p2_safe_b8_traces"]["replay_mismatches"] == 0
    assert coupled["on_p2_safe_b8_traces"]["rounds_saved_vs_psafe"]["mean_diff"] > 0.0
    assert coupled["on_p2_safe_b8_traces"]["wait_saved_vs_psafe_s"]["mean_diff"] > 0.0
    assert coupled["on_full_batch_8x4_traces"]["replay_mismatches"] == 0
    assert coupled["on_full_batch_8x4_traces"]["p2_calls_saved_vs_full_batch"]["mean_diff"] > 0.0


def test_continuous_sliding_pool_no_same_pid_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problems = p2_live.load_split_problems("main100_hard", limit=6)
    clients, probe_info = p2_live.configure_p2_live_clients(dry_run=True, allow_glm_aigc_fallback=True)
    orig_exec = p2_live._execute_problem_arm
    lock = threading.Lock()
    in_flight_by_pid: collections.Counter[str] = collections.Counter()
    max_same_pid = 0
    max_total_in_flight = 0

    def _wrapped_exec(*args: Any, **kwargs: Any) -> Any:
        nonlocal max_same_pid, max_total_in_flight
        prob = args[0]
        with lock:
            in_flight_by_pid[prob.problem_id] += 1
            max_same_pid = max(max_same_pid, in_flight_by_pid[prob.problem_id])
            max_total_in_flight = max(max_total_in_flight, sum(in_flight_by_pid.values()))
        time.sleep(0.01)
        try:
            return orig_exec(*args, **kwargs)
        finally:
            with lock:
                in_flight_by_pid[prob.problem_id] -= 1

    monkeypatch.setattr(p2_live, "_execute_problem_arm", _wrapped_exec)
    summary = p2_live.run_schedule_stage(
        split_name="dry_run_planb",
        problems=problems,
        clients=clients,
        probe_info=probe_info,
        out_dir=tmp_path,
        problem_workers=4,
        max_api_concurrency=24,
        resume=False,
        overwrite=True,
        tau=p2_live.PLANB_TAU,
    )
    op = summary["operational_health"]
    assert op["zero_overshoot_violations"] == 0
    assert op["serial_decision_mismatches"] == 0
    assert max_same_pid == 1
    assert max_total_in_flight == 4

    run_rows = [json.loads(l) for l in (tmp_path / "dry_run_planb_runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(run_rows) == 18
    assert len({(r["problem_id"], r["arm"]) for r in run_rows}) == 18


def test_exhausted_client_aborts_without_poisoned_runs(tmp_path: Path) -> None:
    problems = p2_live.load_split_problems("main100_hard", limit=2)

    class _ExhaustedMockClient:
        host = p2_live.AIGC_HOST
        api_model = p2_live.AIGC_MODEL

        def complete_messages_tracked(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[Any, ...]:
            del messages, kwargs
            rec = CallRecord(
                role="r",
                model=self.api_model,
                key_env="exhausted_or_failed",
                ok=False,
                prompt_tokens=0,
                output_tokens=0,
                reasoning_tokens=0,
                total_tokens=0,
                finish_reason="error",
                latency_s=0.0,
                error="AllKeysExhaustedError:All configured keys exhausted: ['API_KEY_GUO']",
            )
            return "", "", rec, {"attempts": 1, "failed_attempts": 0, "timeout_count": 0, "http_429_count": 0, "exhausted": True, "host": self.host}

    clients = {"deepseek": _ExhaustedMockClient(), "glm53": _ExhaustedMockClient()}
    with pytest.raises(AllKeysExhaustedError):
        p2_live.run_schedule_stage(
            split_name="dry_run_planb",
            problems=problems,
            clients=clients,
            probe_info={"mode": "test_exhausted"},
            out_dir=tmp_path,
            problem_workers=2,
            max_api_concurrency=8,
            resume=False,
            overwrite=True,
            tau=p2_live.PLANB_TAU,
        )

    runs_path = tmp_path / "dry_run_planb_runs.jsonl"
    assert not runs_path.exists() or runs_path.read_text(encoding="utf-8").strip() == ""


def test_single_key_transient_403_retries_while_402_marks_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_KEY_GUO", "dummy-test-key")
    monkeypatch.setattr(p2_live.time, "sleep", lambda _s: None)
    client = p2_live._P2TrackedSSEClient(model=p2_live.AIGC_MODEL, key_names=("API_KEY_GUO",))

    events: list[Any] = [
        ProviderHTTPError(403),
        (
            ChatCompletionReply(
                text=r"\boxed{42}",
                model=p2_live.AIGC_MODEL,
                input_tokens=50,
                output_tokens=100,
                reasoning_tokens=40,
                finish_reason="stop",
            ),
            "ok",
        ),
        ProviderHTTPError(402),
    ]

    def _fake_sse(**kwargs: Any) -> tuple[ChatCompletionReply, str]:
        del kwargs
        ev = events.pop(0)
        if isinstance(ev, Exception):
            raise ev
        return ev

    monkeypatch.setattr(p2_live._client_pool_mod, "_post_tokenrhythm_messages_sse", _fake_sse)

    text, _, rec1, meta1 = client.complete_messages_tracked([{"role": "user", "content": "hi"}], role="t1")
    assert rec1.ok is True
    assert r"\boxed{42}" in text
    assert meta1["exhausted"] is False
    assert "API_KEY_GUO" not in client._exhausted

    _, _, rec2, meta2 = client.complete_messages_tracked([{"role": "user", "content": "hi"}], role="t2")
    assert rec2.ok is False
    assert meta2["exhausted"] is True
    assert "API_KEY_GUO" in client._exhausted
