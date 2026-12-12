"""Unit tests for v0.3 trustworthy metrics, AURC, LTT/RISC calibration, and paired Bootstrap CI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from ricl_experiment.evaluation.trustworthy import (
    TrustworthyItem,
    calibrate_ltt_threshold,
    compute_risk_coverage_curve,
    compute_selective_metrics,
    evaluate_calibrated_selective,
    evaluate_risc,
    evaluate_trustworthy_report,
    paired_group_bootstrap_ci,
)
from ricl_experiment.track1 import CandidateProblem
from ricl_experiment.track1_phase_c import run_budget_matched_sc


def _items_fixture() -> list[TrustworthyItem]:
    rows = [
        ("p1", "g1", True, True, 0.95),
        ("p2", "g1", True, True, 0.92),
        ("p3", "g2", True, True, 0.90),
        ("p4", "g2", True, True, 0.88),
        ("p5", "g3", True, True, 0.85),
        ("p6", "g3", True, False, 0.78),
        ("p7", "g4", True, True, 0.70),
        ("p8", "g4", True, False, 0.55),
        ("p9", "g5", True, False, 0.40),
        ("p10", "g5", False, False, 0.0),
    ]
    return [
        TrustworthyItem(pid, qgid, "RiCL_v0.3", has_ans, corr, conf, 5000, abstained=not has_ans)
        for pid, qgid, has_ans, corr, conf in rows
    ]


def test_selective_metrics_and_aurc_bounds() -> None:
    items = _items_fixture()
    full = compute_selective_metrics(items, threshold=None)
    assert full["total"] == 10
    assert full["accepted"] == 9
    assert full["correct_accepted"] == 6
    assert full["wrong_accepted"] == 3
    assert full["coverage"] == 0.9
    assert round(float(full["selective_risk"]), 4) == round(3 / 9, 4)
    assert round(float(full["selective_accuracy"]), 4) == round(6 / 9, 4)
    assert full["silent_error_rate"] == 0.3

    strict = compute_selective_metrics(items, threshold=0.80)
    assert strict["accepted"] == 5
    assert strict["selective_risk"] == 0.0
    assert strict["silent_error_rate"] == 0.0
    assert round(float(strict["false_rejection_rate"]), 4) == round(1 / 6, 4)

    curve = compute_risk_coverage_curve(items)
    assert 0.0 <= curve["oracle_aurc"] <= curve["aurc"] <= 1.0
    assert curve["e_aurc"] >= 0.0
    assert "0.80" in curve["grid"]


def test_constant_confidence_aurc_equals_error_rate_no_label_leak() -> None:
    items = [
        TrustworthyItem(f"p{i}", f"g{i}", "C0", True, i < 7, 0.90, 1000)
        for i in range(10)
    ]
    curve = compute_risk_coverage_curve(items)
    assert abs(float(curve["aurc"]) - 0.30) < 1e-6
    assert float(curve["oracle_aurc"]) < 0.10


def test_ltt_calibration_and_group_isolation() -> None:
    cal = [
        TrustworthyItem(f"c{i}", f"cg{i // 2}", "C", True, i < 36 or i >= 40, 0.90 if i < 36 else 0.30, 1000)
        for i in range(40)
    ]
    res_tight = calibrate_ltt_threshold(cal, target_risk=0.15, delta=0.10)
    res_loose = calibrate_ltt_threshold(cal, target_risk=0.40, delta=0.10)
    assert res_tight["threshold"] >= res_loose["threshold"]

    items = [
        TrustworthyItem(f"p{i}", f"g{i // 2}", "C", True, i < 18, 0.92 if i < 18 else 0.35, 1000)
        for i in range(24)
    ]
    ltt = evaluate_calibrated_selective(items, target_risks=(0.15, 0.25), delta=0.10)
    assert ltt["n_groups_cal"] + ltt["n_groups_eval"] == 12
    assert len(ltt["targets"]) == 2


def test_paired_bootstrap_ci_and_offline_report(tmp_path: Path) -> None:
    a = _items_fixture()
    b = [
        TrustworthyItem(it.problem_id, it.question_group_id, "Base", it.has_answer, False if it.problem_id in {"p5", "p7"} else it.correct, it.confidence, 5000)
        for it in a
    ]
    ci = paired_group_bootstrap_ci(
        a,
        b,
        lambda sub: float(compute_selective_metrics(sub)["end_to_end_accuracy"]),
        n_boot=200,
        seed=7,
    )
    assert ci["n_shared"] == 10
    assert ci["n_groups"] == 5
    assert ci["diff"] > 0

    ak_path = tmp_path / "ak.jsonl"
    ak_path.write_text(
        "\n".join(
            json.dumps({"problem_id": f"p{i}", "question_group_id": f"g{(i-1)//2}", "reference_answer": str(i)})
            for i in range(1, 5)
        ) + "\n",
        encoding="utf-8",
    )
    recs = [
        {"problem_id": "p1", "condition": "RiCL_v0.3", "outcome_bucket": "math_correct", "final_answer": "1", "confidence": 0.95, "known_total_tokens": 1000},
        {"problem_id": "p2", "condition": "RiCL_v0.3", "outcome_bucket": "math_wrong", "final_answer": "9", "confidence": 0.35, "known_total_tokens": 1000},
        {"problem_id": "p3", "condition": "RiCL_v0.3", "outcome_bucket": "math_correct", "final_answer": "3", "confidence": 0.90, "known_total_tokens": 1000},
        {"problem_id": "p4", "condition": "RiCL_v0.3", "outcome_bucket": "math_correct", "final_answer": "4", "confidence": 0.85, "known_total_tokens": 1000},
    ]
    rep = evaluate_trustworthy_report(recs, ak_path, tmp_path / "out")
    assert Path(rep["risk_coverage_png"]).is_file()
    risc = evaluate_risc(recs, ak_path)
    assert risc["condition"] == "RISC"


def test_budget_matched_sc_respects_token_limit(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    probs = [CandidateProblem("p1", "omni_math", "diff_7", "g1", "Compute 1+1.", "2")]
    (ds_dir / "problems.jsonl").write_text(
        json.dumps(probs[0].public_dict()) + "\n", encoding="utf-8"
    )
    (ds_dir / "answer_key.jsonl").write_text(
        json.dumps(probs[0].answer_key_dict()) + "\n", encoding="utf-8"
    )

    calls = 0

    def _fake_sub(*args, **kwargs):
        nonlocal calls
        calls += 1
        cmd = args[0]
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "run.json").write_text(
            json.dumps({
                "status": "completed",
                "stop_reason": "pass_at_1_sampled",
                "final_answer": "2",
                "known_total_tokens": 12000,
                "wall_time_s": 1.0,
                "warnings": [],
            }),
            encoding="utf-8",
        )
        return type("Proc", (), {"returncode": 0, "stderr": ""})()

    with (
        patch.dict("os.environ", {"BASE_URL": "http://127.0.0.1:8000/v1", "MODEL": "Qwen/Qwen3-8B", "API_KEY": "vllm-local-key-9f8e7d6c", "RICL_RUNTIME_REV": "a" * 40}),
        patch("ricl_experiment.track1_phase_c.load_problem_split", return_value=probs),
        patch("ricl_experiment.track1_phase_c.subprocess.run", side_effect=_fake_sub),
    ):
        summary = run_budget_matched_sc(
            tmp_path,
            ds_dir,
            tmp_path / "bsc_out",
            max_rollouts=8,
            token_limit=30000,
            max_workers=1,
        )
    assert calls <= 3
    assert summary["math_correct"] == 1
    assert summary["total_tokens"] <= 30000
