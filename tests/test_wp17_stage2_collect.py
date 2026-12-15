"""Unit tests for Stage 2 job builder and general verifier score parser."""

from __future__ import annotations

import json
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import ricl_experiment.care_study.client_pool as _client_pool_mod
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError, CallRecord
from scripts.run_pact_p1_online_router import _build_trace_dict, _is_valid_trace_record
from scripts.run_wp17_stage2_collect import (
    _apply_parallel_tr_glm_split,
    _make_jobs_for_cohort,
    _run_trace_with_fallback,
    build_qa_verifier_excerpt,
    evaluate_pilot_preflight,
    parse_general_verifier_score,
)


def test_parse_general_verifier_score() -> None:
    assert abs(parse_general_verifier_score("SCORE=0.87 VERDICT=VALID") - 0.87) < 1e-6
    assert abs(parse_general_verifier_score("SCORE=8.5 VERDICT=VALID") - 0.85) < 1e-6
    assert parse_general_verifier_score("VERDICT=INVALID") <= 0.25


def test_build_qa_verifier_excerpt_preserves_question() -> None:
    long_passages = "Passages:\n" + ("Some background fact about science and history. " * 220)
    full_prompt = f"{long_passages}\n\nQuestion: Who directed the 2010 film Inception?"
    excerpt = build_qa_verifier_excerpt(full_prompt, max_passages_chars=3000)
    assert excerpt.startswith("Question: Who directed the 2010 film Inception?")
    assert "Inception" in excerpt
    assert "truncated" in excerpt
    unclipped = build_qa_verifier_excerpt(full_prompt)
    assert "truncated" not in unclipped and "Who directed the 2010 film Inception?" in unclipped


def test_make_jobs_counts() -> None:
    p = CareProblem("p0", "g0", "omni", "hard", "s2", "Solve x=1", "1")
    j8 = _make_jobs_for_cohort([p], "het_ds_qwen36", start_s_idx=0, end_s_idx=8)
    assert len(j8) == 8
    assert sum(1 for _, sd, _, _ in j8 if sd == "deepseek") == 4
    assert sum(1 for _, sd, _, _ in j8 if sd == "qwen36") == 4
    j32 = _make_jobs_for_cohort([p], "het_ds_qwen36", start_s_idx=8, end_s_idx=32)
    assert len(j32) == 24
    assert sorted(s for pr, _, _, s in j32 if pr == p)[:2] == [4, 4]
    jh = _make_jobs_for_cohort([p], "homo_qwen36", start_s_idx=0, end_s_idx=8)
    assert len(jh) == 8
    assert all(sd == "qwen36" for _, sd, _, _ in jh)


def test_run_trace_fallback_on_exhausted_aigc() -> None:
    class _DeadClient:
        def complete_messages_tracked(self, *args, **kwargs):
            raise AllKeysExhaustedError("All configured keys exhausted: ['API_KEY_GUO']")

    class _OkClient:
        def complete_messages_tracked(self, *args, **kwargs):
            rec = CallRecord("s2", "DeepSeek-V4.1-Flash-1017", "SO_1", True, 10, 20, 5, 30, "stop", 0.5)
            return "Answer: \\boxed{42}", "", rec, {"attempts": 1, "failed_attempts": 0, "timeout_count": 0}

    p = CareProblem("p1", "g1", "omni", "hard", "s2", "Find x", "42")
    tr = _run_trace_with_fallback(
        p,
        "math",
        "deepseek",
        "ds_aigc",
        0,
        {"ds_aigc": _DeadClient(), "ds_soph": _OkClient()},
        {"ds_aigc": "deepseek-v4.1-flash", "ds_soph": "DeepSeek-V4.1-Flash-1017"},
        max_tokens=1024,
        max_drop_retries=1,
    )
    assert tr["ok"] is True
    assert tr["correct"] is True
    assert tr["model"] == "DeepSeek-V4.1-Flash-1017"


def test_run_trace_fallback_to_tokenrhythm_when_sophnet_exhausted() -> None:
    class _DeadClient:
        def complete_messages_tracked(self, *args, **kwargs):
            raise AllKeysExhaustedError("All configured keys exhausted: ['SO_11']")

    class _TrClient:
        def complete_messages_tracked(self, *args, **kwargs):
            rec = CallRecord("s2", "glm-5.3-tokenrhythm", "JIYUAN_1", True, 10, 20, 5, 30, "stop", 0.4)
            return "Answer: \\boxed{7}", "", rec, {"attempts": 1, "failed_attempts": 0, "timeout_count": 0}

    p = CareProblem("p2", "g2", "omni", "hard", "s2", "Find y", "7")
    tr = _run_trace_with_fallback(
        p,
        "math",
        "glm53",
        "glm53",
        1,
        {"glm53": _DeadClient(), "glm_tr": _TrClient()},
        {"glm53": "glm-5.3-flash", "glm_tr": "glm-5.3-tokenrhythm"},
        max_tokens=1024,
        max_drop_retries=1,
    )
    assert tr["ok"] is True
    assert tr["correct"] is True
    assert tr["key_env"] == "JIYUAN_1"


def test_post_so_split_routing_ds_to_guo_and_glm_to_jiyuan() -> None:
    class _StubClient:
        def __init__(self, model: str, key_env: str, ans: str, *, fail_exhausted: bool = False) -> None:
            self.model = model
            self.key_env = key_env
            self.ans = ans
            self.fail_exhausted = fail_exhausted

        def complete_messages_tracked(self, *args, **kwargs):
            if self.fail_exhausted:
                raise AllKeysExhaustedError(f"All configured keys exhausted: [{self.key_env}]")
            rec = CallRecord("s2", self.model, self.key_env, True, 10, 20, 5, 30, "stop", 0.4)
            return f"Answer: \\boxed{{{self.ans}}}", "", rec, {"attempts": 1, "failed_attempts": 0, "timeout_count": 0}

    p = CareProblem("p3", "g3", "omni", "hard", "s2", "Find z", "9")
    # Post-SO startup (no Sophnet clients): glm_aigc job routes glm53 -> JIYUAN first, skipping GUO;
    # ds_soph job routes DeepSeek -> API_KEY_GUO first, skipping JIYUAN.
    clients_post_so = {
        "ds_aigc": _StubClient("deepseek-v4.1-flash", "API_KEY_GUO", "9"),
        "glm_aigc": _StubClient("glm-5.3-flash", "API_KEY_GUO", "9"),
        "ds_tr": _StubClient("deepseek-v4.1-tokenrhythm", "JIYUAN_1", "9"),
        "glm_tr": _StubClient("glm-5.3-tokenrhythm", "JIYUAN_1", "9"),
    }
    models = {
        "ds_aigc": "deepseek-v4.1-flash",
        "glm_aigc": "glm-5.3-flash",
        "ds_tr": "deepseek-v4.1-tokenrhythm",
        "glm_tr": "glm-5.3-tokenrhythm",
        "ds_soph": "DeepSeek-V4.1-Flash-1017",
        "glm53": "glm-5.3-flash",
    }
    tr_ds = _run_trace_with_fallback(p, "math", "deepseek", "ds_soph", 0, clients_post_so, models, max_tokens=1024)
    tr_glm = _run_trace_with_fallback(p, "math", "glm53", "glm_aigc", 0, clients_post_so, models, max_tokens=1024)
    assert tr_ds["ok"] and tr_ds["key_env"] == "API_KEY_GUO"
    assert tr_glm["ok"] and tr_glm["key_env"] == "JIYUAN_1"

    # Mid-run SO exhaustion on ds_soph routes to API_KEY_GUO before JIYUAN.
    clients_mid = {**clients_post_so, "ds_soph": _StubClient("DeepSeek-V4.1-Flash-1017", "SO_11", "9", fail_exhausted=True)}
    tr_mid = _run_trace_with_fallback(p, "math", "deepseek", "ds_soph", 1, clients_mid, models, max_tokens=1024)
    assert tr_mid["ok"] and tr_mid["key_env"] == "API_KEY_GUO"

    # Plan B parallel TokenRhythm glm_tr split falls back to Sophnet glm53 on transient JIYUAN error.
    jobs = _make_jobs_for_cohort([p], "het_ds_glm53", start_s_idx=0, end_s_idx=8)
    split_jobs = _apply_parallel_tr_glm_split(jobs, tr_glm_pct=50)
    assert len(split_jobs) == len(jobs)
    assert any(ck == "glm_tr" for _, _, ck, _ in split_jobs)
    clients_tr_fb = {
        "glm_tr": _StubClient("glm-5.3-tokenrhythm", "JIYUAN_1", "9", fail_exhausted=True),
        "glm53": _StubClient("glm-5.3-flash", "SO_1", "9"),
    }
    tr_fb = _run_trace_with_fallback(p, "math", "glm53", "glm_tr", 0, clients_tr_fb, models, max_tokens=1024)
    assert tr_fb["ok"] and tr_fb["key_env"] == "SO_1"


def test_sse_reasoning_cap_stops_runaway_stream_early() -> None:
    chunks_sent = 0

    class _SSEHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal chunks_sent
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for _ in range(30):
                    evt = {"id": "r1", "model": "Qwen3.6-35B-A3B", "choices": [{"delta": {"reasoning_content": "X" * 50}}]}
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode())
                    self.wfile.flush()
                    chunks_sent += 1
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SSEHandler)
    t = Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"127.0.0.1:{server.server_address[1]}"

        class _PlainOpener:
            def open(self, req, timeout=10.0):
                plain_req = urllib.request.Request(
                    req.full_url.replace("https://", "http://"),
                    data=req.data,
                    headers=dict(req.header_items()),
                    method="POST",
                )
                return urllib.request.urlopen(plain_req, timeout=timeout)

        with patch.object(_client_pool_mod, "_opener_for_url", return_value=_PlainOpener()):
            reply, r_txt = _client_pool_mod._post_tokenrhythm_messages_sse(
                host=base_url,
                model_name="Qwen3.6-35B-A3B",
                api_key="sk-local-test",
                messages=[{"role": "user", "content": "hi"}],
                max_output_tokens=2048,
                reasoning_effort="high",
                temperature=0.7,
                top_p=0.95,
                timeout=10.0,
                max_reasoning_chars=120,
            )
    finally:
        server.shutdown()
        server.server_close()

    assert reply.finish_reason == "reasoning_capped"
    assert len(r_txt) >= 120 and len(r_txt) < 1500
    assert chunks_sent < 30

    rec = CallRecord("s2", "Qwen3.6-35B-A3B", "SO_1", True, 10, 0, 0, 0, reply.finish_reason, 0.1)
    tr = _build_trace_dict(CareProblem("p0", "g0", "omni", "hard", "s2", "1+1?", "2"), "Qwen3.6-35B-A3B", 0, reply.text, r_txt, rec)
    assert tr["is_length_truncated"] is True
    assert tr["is_parse_or_exec_empty"] is False
    assert _is_valid_trace_record(tr) is True


def test_pilot_preflight_catches_bloat_truncation_clipping_and_flat_judge() -> None:
    probs = [
        CareProblem(f"p{i}", f"g{i}", "omni", "hard", "s2", f"Passages:\n{'A'*100}\n\nQuestion: Q{i}?", "1")
        for i in range(6)
    ]
    good_trs = [
        {"trace_key": f"s|p{i}|0", "ok": True, "is_length_truncated": False, "finish_reason": "stop", "total_tokens": 1800, "correct": i % 2 == 0}
        for i in range(6)
    ]
    ok_gate = evaluate_pilot_preflight(
        "Demo", "open_qa", probs, good_trs, max_tokens=4000,
        judge_scores={f"s|p{i}|0": (0.90 if i % 2 == 0 else 0.30) for i in range(6)},
    )
    assert ok_gate["passed"] is True and ok_gate["reasons"] == []

    # High truncation + provider max_tokens non-compliance + flat judge spread
    bad_trs = [
        {"trace_key": f"s|p{i}|0", "ok": True, "is_length_truncated": (i < 2), "finish_reason": ("reasoning_capped" if i == 0 else "stop"), "total_tokens": 6000, "correct": i % 2 == 0}
        for i in range(6)
    ]
    bad_gate = evaluate_pilot_preflight(
        "Demo", "open_qa", probs, bad_trs, max_tokens=4000,
        judge_scores={f"s|p{i}|0": 0.85 for i in range(6)},
    )
    assert bad_gate["passed"] is False
    assert any("high_trunc_rate" in r for r in bad_gate["reasons"])
    assert any("mean_tokens_over_budget" in r for r in bad_gate["reasons"])
    assert any("provider_max_tokens_ignored" in r for r in bad_gate["reasons"])
    assert any("flat_judge_separation" in r for r in bad_gate["reasons"])

    # Clipped Question on open_qa fails immediately
    clipped = [CareProblem("px", "gx", "hotpot", "hard", "s2", "Passages only without marker " * 300, "ans")]
    clip_gate = evaluate_pilot_preflight("Hotpot", "open_qa", clipped, good_trs[:1], max_tokens=4000)
    assert clip_gate["passed"] is False
    assert any("qa_question_clipped" in r for r in clip_gate["reasons"])
