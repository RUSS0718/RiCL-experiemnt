"""Offline unit tests for Direction A/B/C/D mechanisms, metrics, and CLI gates."""

from __future__ import annotations

import json
from pathlib import Path

from ricl_vnext.core.ledger import BudgetLedger, BudgetLimits
from ricl_vnext.core.llm_client import BoundedLLMClient
from ricl_vnext.directions.active_explore.probes import (
    compute_ig_decision,
    map_probe_output_to_bin,
    parse_hypothesis_probe_pool,
)
from ricl_vnext.directions.meta_control.feedback import FeedbackScheduleQueue, compute_net_utility
from ricl_vnext.directions.meta_control.learner import (
    BucketedThompsonController,
    extract_observable_features,
    make_bucket_key,
)
from ricl_vnext.directions.meta_control.metrics import compute_meta_control_metrics
from ricl_vnext.directions.meta_control.protocol import run_meta_control_study
from ricl_vnext.directions.recovery.assets import (
    audit_assets_against_versions,
    extract_assets_from_history,
    select_assets_for_arm,
)
from ricl_vnext.directions.sharing.metrics import compute_sharing_metrics
from ricl_vnext.directions.sharing.policies import run_sharing_study


def test_direction_a_offline_pipeline(tmp_path: Path) -> None:
    hidden_math = tmp_path / "hidden_math"
    hidden_math.mkdir()
    tasks = []
    for i in range(4):
        tid = f"M_{i}"
        tasks.append({"task_id": tid, "task_family": "alg", "problem": f"Compute {i}+1"})
        (hidden_math / f"{tid}.json").write_text(json.dumps({"task_id": tid, "answer": str(i + 1)}), encoding="utf-8")

    def fake_llm(messages, params):
        txt = "\n".join(m["content"] for m in messages)
        if "Scout #" in txt:
            return {
                "content": json.dumps({"facts": "Simple addition", "hypotheses": "Wrong guess: 999", "proposed_answer": "999"}),
                "request_id": "req_d",
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80},
                "latency_s": 0.01,
            }
        # Recipients follow shared wrong note if present, else solve correctly
        ans = "999" if "Wrong guess: 999" in txt else str(int(txt.split("+1")[0].split()[-1]) + 1)
        return {
            "content": f"Result is \\boxed{{{ans}}}",
            "request_id": "req_r",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 60, "completion_tokens": 20, "total_tokens": 80},
            "latency_s": 0.01,
        }

    client = BoundedLLMClient(model="glm-5.3-flash", mock_fn=fake_llm)
    run_dir = tmp_path / "MSA1_test"
    run_dir.mkdir()
    ledger = BudgetLedger(BudgetLimits(max_llm_calls=200, max_usd=5.0), ledger_path=run_dir / "ledger.jsonl")
    cfg = {"direction": "A", "model": "glm-5.3-flash", "msa1": {"k_recipients": 3, "n_donors": 3, "n_repeats_core": 0}}
    run_sharing_study(
        study_id="MSA1",
        run_id="MSA1_test",
        run_dir=run_dir,
        tasks=tasks,
        client=client,
        ledger=ledger,
        hidden_math_dir=hidden_math,
        cfg=cfg,
        max_workers=2,
    )
    metrics, decision = compute_sharing_metrics(
        run_dir=run_dir, study_id="MSA1", cfg=cfg, manifest_hash="mh", config_hash="ch", git_commit="abc"
    )
    assert metrics["arms"]["A1-I"]["agg_accuracy"] == 1.0
    assert metrics["arms"]["A1-C"]["same_wrong_rate"] == 1.0
    assert decision["status"] in ("INCONCLUSIVE", "PASS")  # n_discordant=4 < 10


def test_direction_b_asset_staleness_and_selection() -> None:
    hist = [
        {"step": 1, "action_type": "read_file", "action_payload": {"path": "solution.py"}, "ok": True, "output": "def f(): pass", "file_versions": {"solution.py": 1}},
        {"step": 2, "action_type": "write_file", "action_payload": {"path": "solution.py"}, "ok": True, "output": "wrote v2", "file_versions": {"solution.py": 2}},
        {"step": 3, "action_type": "run_public_check", "action_payload": {}, "ok": False, "output": "AssertionError: 1 != 2", "file_versions": {"solution.py": 2, "public_check.py": 1}},
    ]
    assets = extract_assets_from_history(hist)
    audited = audit_assets_against_versions(assets, {"solution.py": 2, "public_check.py": 1})
    assert audited[0].validity == "stale"  # old solution.py v1 read is stale
    assert audited[2].validity == "current"  # public_check at v2 is current
    sel, stats = select_assets_for_arm(
        arm="B2-Sel", assets=assets, target_file_versions={"solution.py": 2, "public_check.py": 1}, seed=42
    )
    assert stats["selected_stale_count"] == 0
    assert len(sel) == 2 and all(a.validity == "current" for a in sel)
    assert any(a.kind == "error_trace" for a in sel)


def test_direction_c_ig_decision_merges_action_equivalent_hypotheses() -> None:
    raw = json.dumps(
        {
            "hypotheses": [
                {"id": "H1", "claim": "cause A1", "next_action_family": "fix_parse", "prior_weight": 0.4},
                {"id": "H2", "claim": "cause A2", "next_action_family": "fix_parse", "prior_weight": 0.4},
                {"id": "H3", "claim": "cause B", "next_action_family": "fix_math", "prior_weight": 0.2},
            ],
            "probes": [
                {
                    "probe_id": "P_good",
                    "python_code": "print('BIN:b')",
                    "cost_estimate": 1.0,
                    "outcome_bins": ["a", "b", "unknown"],
                    "predictions": {"H1": "a", "H3": "b"},
                },
                {
                    "probe_id": "P_useless",
                    "python_code": "print('BIN:a')",
                    "cost_estimate": 1.0,
                    "outcome_bins": ["a", "b", "unknown"],
                    "predictions": {"H1": "a", "H3": "a"},
                },
            ],
        }
    )
    pool = parse_hypothesis_probe_pool(raw)
    assert len(pool["hypotheses"]) == 2  # H1 & H2 merged!
    ig_good = compute_ig_decision(pool["hypotheses"], pool["probes"][0])
    ig_bad = compute_ig_decision(pool["hypotheses"], pool["probes"][1])
    assert ig_good["ig_decision"] > 0.9 and ig_bad["ig_decision"] == 0.0
    assert map_probe_output_to_bin(pool["probes"][0], "BIN:b", True) == "b"


def test_direction_d_feedback_masking_and_msd2_offline(tmp_path: Path) -> None:
    feats = extract_observable_features(
        remaining_budget_ratio=0.7,
        consec_failures=2,
        repeat_action_ratio=0.0,
        last_public_check_ok=False,
        has_syntax_or_runtime_error=True,
        solution_modified=True,
        valid_assets_count=2,
        task_family="bcb:math",
        total_failures=2,
        sol_version=3,
    )
    bkey = make_bucket_key(feats)
    assert bkey == "Err_Syn|F_multi|Mod_Heavy"

    q = FeedbackScheduleQueue(feedback_rate=0.5, delay_steps=2, seed=42)
    q.enqueue(event_id="e1", bucket_key=bkey, action="REPLAN", current_step=0, reward=0.8, y_val=1.0, tokens=1000, tool_calls=2)
    assert q.pop_ready(1) == []  # delayed until step 2
    ready = q.pop_ready(2)
    assert len(ready) == 1

    # Synthetic MSD1 run dir -> run offline MSD2 simulation
    d1_dir = tmp_path / "MSD1_synth"
    d1_dir.mkdir()
    prefixes, traces, evals = [], [], []
    for i in range(18):
        tid = f"T_{i}"
        syntax = i % 2 == 0
        f_i = extract_observable_features(
            remaining_budget_ratio=0.7,
            consec_failures=2 if syntax else 0,
            repeat_action_ratio=0.0,
            last_public_check_ok=False,
            has_syntax_or_runtime_error=syntax,
            solution_modified=True,
            valid_assets_count=2,
            task_family="fam_a" if syntax else "fam_b",
        )
        prefixes.append({"task_id": tid, "task_family": f_i["task_family"], "features": f_i, "bucket_key": make_bucket_key(f_i)})
        for act in ("CONTINUE", "REPLAN", "RESTART"):
            best = "CONTINUE" if syntax else "RESTART"
            y = 1 if act == best else 0
            for rep in (0, 1):
                traces.append({"task_id": tid, "arm": act, "repeat": rep, "usage_actual": {"total_tokens": 1200, "tool_calls": 2}})
                evals.append({"task_id": tid, "arm": act, "repeat": rep, "Y_true": y, "Y_env": y})
    (d1_dir / "prefix_checkpoints.jsonl").write_text("\n".join(json.dumps(x) for x in prefixes), encoding="utf-8")
    (d1_dir / "traces.jsonl").write_text("\n".join(json.dumps(x) for x in traces), encoding="utf-8")
    (d1_dir / "eval_results.jsonl").write_text("\n".join(json.dumps(x) for x in evals), encoding="utf-8")

    d2_dir = tmp_path / "MSD2_synth"
    d2_dir.mkdir()
    ledger = BudgetLedger(BudgetLimits(max_llm_calls=10, max_usd=1.0), ledger_path=d2_dir / "ledger.jsonl")
    client = BoundedLLMClient(model="glm-5.3-flash", mock_fn=lambda m, p: {})
    cfg = {"direction": "D", "model": "glm-5.3-flash", "lambda_tok": 0.15, "lambda_tool": 0.05, "msd2": {"feedback_rates": [1.0, 0.5, 0.2], "orders": [42, 2026]}}
    run_meta_control_study(
        study_id="MSD2",
        run_id="MSD2_synth",
        run_dir=d2_dir,
        tasks=[],
        client=client,
        ledger=ledger,
        hidden_code_dir=tmp_path,
        cfg=cfg,
        msd1_run_dir=d1_dir,
    )
    m2, dec2 = compute_meta_control_metrics(
        run_dir=d2_dir, study_id="MSD2", cfg=cfg, manifest_hash="mh", config_hash="ch", git_commit="abc"
    )
    assert m2["arms"]["D2-Adaptive"]["y_true_rate"] > m2["arms"]["D2-Static"]["y_true_rate"]
    assert compute_net_utility(1, 3000, 4) > 0.5
    assert dec2["status"] in ("PASS", "FAIL")
    ctrl = BucketedThompsonController()
    assert ctrl.choose(feats) in ("CONTINUE", "REPLAN", "RESTART")
