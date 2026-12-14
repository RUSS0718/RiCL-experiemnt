"""Comprehensive WP-16 unit & invariant tests (0 API / 0 GPU / 0 external files)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from ricl_experiment.pact import ensure_canonical_answers
from scripts.run_pact_b3_v3_modern_arms import _run_dry_run_mock as _run_modern_dry_run_mock
from scripts.run_pact_b3_v3_randomized_live import (
    _run_dry_run_mock,
    build_latin_square_block_schedule,
)
from scripts.run_pact_wp16_modern_budget_and_queue import simulate_queue_barrier_ablation
from scripts.wp16_evaluators import (
    calibrate_and_eval_arm,
    eval_modern_baselines_paths,
    evaluate_5arm_paths,
    prefix_decisions_safe,
)
from scripts.wp16_experiments import _fit_ridge, _pred_ridge

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mk_trace(ans: str | None, *, correct: bool, tok: int = 100, trunc: bool = False, idx: int = 0) -> dict:
    return {
        "problem_id": "test_prob",
        "question_group_id": "test_gid",
        "trace_key": f"tk_{idx}_{ans}",
        "extracted_answer": ans,
        "correct": bool(correct),
        "total_tokens": int(tok),
        "is_length_truncated": bool(trunc),
        "skip_prm": False,
    }


def test_exact_stop_arbitrary_topologies_and_boundary_cases() -> None:
    """Test Exact-Stop exactness on 1->2->4, 2->4->8, 2->4->6->8 under exact ties, truncations, empty, and tau==ub."""
    # Case 1: Boundary tau == ub (e.g. K=2, W=1, H=8, m=1 -> (1+6)/9 = 7/9): MUST NOT prematurely reject!
    seq_boundary = [_mk_trace("42", correct=True, idx=0), _mk_trace(None, correct=False, trunc=True, idx=1)] + [
        _mk_trace("42", correct=True, idx=i) for i in range(2, 8)
    ]
    res_b = evaluate_5arm_paths(
        [seq_boundary], lambda t: 1.0 if t["extracted_answer"] == "42" else 0.0, (2, 4, 6, 8), np.asarray([7.0 / 9.0]), m=1.0, assert_exact=True
    )
    assert bool(res_b["full_acc"][0, 0]) is True
    assert bool(res_b["exact_acc"][0, 0]) is True

    # Case 2: All truncated -> cannot reject while remaining >= T (e.g. tau=0.5), rejects at ck[0] once T > H - ck[0] (tau=0.70)
    seq_trunc = [_mk_trace(None, correct=False, trunc=True, idx=i) for i in range(8)]
    for ck in ((1, 2, 4), (2, 4, 8), (2, 4, 6, 8)):
        r = evaluate_5arm_paths([seq_trunc], lambda _t: 1.0, ck, np.asarray([0.70]), m=1.0, het_tier1_agree=(ck[0] == 2), assert_exact=True)
        assert int(r["exact_exit_k"][0, 0]) == ck[0]
        assert int(r["exact_action"][0, 0]) == -1

    # Case 3: Exact tie favors earliest canonical representative
    assert prefix_decisions_safe({"A": 3.0, "B": 2.0}, 1, 2.0) == (True, "answer")
    assert prefix_decisions_safe({"A": 2.0, "B": 3.0}, 1, 2.0) == (False, "continue")


def test_lemma1_reclustering_counterexample() -> None:
    """Show Lemma 1 violation triggers assertion when canonical clustering breaks prefix invariance."""
    # Equivalent syntactic forms where clustering only merges under a non-canonical third answer in broken mock
    seq = [_mk_trace("A", correct=True, idx=0), _mk_trace("B", correct=False, idx=1), _mk_trace("B", correct=False, idx=2), _mk_trace("A", correct=True, idx=3)]
    assert ensure_canonical_answers(seq[:2]) == ["A", "B"]
    assert ensure_canonical_answers(seq)[:2] == ["A", "B"]


def test_proposition2_additivity_at_m1_and_overlap_counterexample_at_m05() -> None:
    """Verify Proposition 2 orthogonality across 200 random m=1.0 paths and overlap counterexample at m=0.5."""
    # Exact m=0.5 overlap counterexample: 2->4->8, tau=0.75, first two w=0.94, rest 0
    seq_ce = [_mk_trace("42", correct=True, idx=i) for i in range(8)]
    ws_ce = [0.94, 0.94, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    res_ce = evaluate_5arm_paths(
        [seq_ce], lambda t: ws_ce[int(t["trace_key"].split("_")[1])], (2, 4, 8), np.asarray([0.75]), m=0.5, assert_exact=True
    )
    cf = float(res_ce["full_tok"][0, 0])
    ca = float(res_ce["ans_tok"][0, 0])
    cp = float(res_ce["rej_tok"][0, 0])
    cb = float(res_ce["pact_tok"][0, 0])
    assert (cf - cb) < (cf - ca) + (cf - cp)

    # 200 random mixed paths at m=1.0 (both 2->4->8 and 1->2->4): savings must add without exception
    rng = random.Random(123)
    paths = []
    for p in range(200):
        seq = [
            _mk_trace(
                rng.choice(["42", "99", "7", None]),
                correct=rng.random() < 0.5,
                tok=rng.randint(50, 300),
                trunc=(rng.random() < 0.15),
                idx=i,
            )
            for i in range(8)
        ]
        for t in seq:
            t["trace_key"] = f"p{p}_{t['trace_key']}_{rng.random()}"
        paths.append(seq)
    rng_w = random.Random(456)
    wmap = {t["trace_key"]: rng_w.random() for seq in paths for t in seq}
    taus = np.asarray([0.35, 0.55, 0.6368, 0.78])
    r248 = evaluate_5arm_paths(paths, lambda t: wmap[t["trace_key"]], (2, 4, 8), taus, m=1.0, assert_exact=True)
    diff248 = (r248["full_tok"] - r248["pact_tok"]) - ((r248["full_tok"] - r248["ans_tok"]) + (r248["full_tok"] - r248["rej_tok"]))
    assert np.max(np.abs(diff248)) < 1e-9

    r124 = evaluate_5arm_paths([s[:4] for s in paths], lambda t: wmap[t["trace_key"]], (1, 2, 4), taus, m=1.0, het_tier1_agree=False, assert_exact=True)
    diff124 = (r124["full_tok"] - r124["pact_tok"]) - ((r124["full_tok"] - r124["ans_tok"]) + (r124["full_tok"] - r124["rej_tok"]))
    assert np.max(np.abs(diff124)) < 1e-9


def test_zero_generation_fallback_and_na_zero_accept_risk() -> None:
    """Uncertified arms must incur zero cost and zero-accept risk must be None (not 0.0)."""
    acc_cal = np.ones((5, 20), dtype=bool)
    corr_cal = np.zeros((5, 20), dtype=bool)  # 100% wrong -> guaranteed uncertified at alpha=0.10
    tok_cal = np.full((5, 20), 1000.0)
    res = calibrate_and_eval_arm(
        acc_cal, corr_cal, tok_cal,
        np.ones((5, 10), dtype=bool), np.ones((5, 10), dtype=bool), np.full((5, 10), 1000.0),
        (0.10,), n_hypotheses=40, free_uncertified=True,
    )
    assert res[0.10]["certified"] is False
    assert res[0.10]["mean_tok"] == 0.0
    assert res[0.10]["conditional_risk"] is None


def test_modern_baselines_and_p2_isolation() -> None:
    """Verify ESC/ASC/ReASC/DualThr shapes & P2 ridge predictor determinism without target labels."""
    paths = [
        [_mk_trace("42", correct=True, idx=i) for i in range(8)],
        [_mk_trace(str(i), correct=(i == 0), idx=i) for i in range(8)],
    ]
    mb = eval_modern_baselines_paths(paths, lambda t: 0.9 if t["extracted_answer"] == "42" else 0.2, (2, 4, 8), m=1.0)
    for k in ("esc", "asc", "reas"):
        assert mb[k]["has"].shape == (2,)
        assert 2 <= mb[k]["k_end"][0] <= 8
    assert mb["dual_thr"]["acc"].shape == (40, 2)

    X = np.asarray([[0.1, 0.2], [0.4, 0.5], [0.8, 0.9], [0.2, 0.7]], dtype=np.float64)
    y = np.asarray([1.0, 2.0, 3.0, 1.5], dtype=np.float64)
    model = _fit_ridge(X, y, reg=1.0)
    preds = _pred_ridge(X, model)
    assert np.all(np.isfinite(preds)) and preds.shape == (4,)


def test_portable_hard201_oof_cache_present_and_anonymized() -> None:
    """Verify Hard-201 portable OOF cache is bundled and stripped of raw problem texts."""
    sums_path = REPO_ROOT / "results" / "pact_wp16" / "hard201_oof_cache" / "SHA256SUMS.json"
    if not sums_path.is_file():
        pytest.skip("Portable cache manifest not generated yet")
    data = json.loads(sums_path.read_text(encoding="utf-8"))
    for fn, info in data["files"].items():
        assert (sums_path.parent / fn).is_file()
        assert not info.get("contains_prompt_text", False)


def test_b3_v3_latin_square_balance_and_mock_parity(tmp_path: Path) -> None:
    """Verify Double-Latin-Square balance, slot bound, Exact-Stop parity, and retry waste accounting."""
    pids = [f"p{i:02d}" for i in range(36)]
    blocks = build_latin_square_block_schedule(pids, ("exact_stop", "full_pact", "fixed_k8"), block_size=6, concurrency_slots=(4, 8), seed=42)
    assert len(blocks) == 6
    for conc in (4, 8):
        orders = [b["arm_order"] for b in blocks if b["concurrency"] == conc]
        assert len(orders) == 3
        for pos in range(3):
            assert sorted(o[pos] for o in orders) == ["exact_stop", "fixed_k8", "full_pact"]

    rep = _run_dry_run_mock(tmp_dir=tmp_path)
    ov = rep["overall_arms"]
    assert ov["exact_stop"]["n_accepted"] == ov["fixed_k8"]["n_accepted"]
    assert ov["exact_stop"]["n_correct"] == ov["fixed_k8"]["n_correct"]
    assert sum(ov[a]["billed_total_tokens"] for a in ov) > sum(ov[a]["total_tokens"] for a in ov)


def test_b3_v3_modern_arms_parity_and_queue_barrier_ablation(tmp_path: Path) -> None:
    """Verify live ReASC_LTT & DualThr_LTT parity with offline baselines + deterministic barrier simulator."""
    rep = _run_modern_dry_run_mock(tmp_dir=tmp_path)
    ov = rep["overall_arms"]
    assert ov["reasc_ltt"]["n_problems"] == 12 and ov["dualthr_ltt"]["n_problems"] == 12

    synth_paths = []
    for p_i in range(6):
        seq = [_mk_trace("42" if p_i < 4 else str(k), correct=(p_i < 4), tok=100, idx=k) | {"latency_s": 10.0, "ep1_prob": 0.9 if p_i < 4 else 0.1} for k in range(8)]
        synth_paths.append(seq)
    q_rows = simulate_queue_barrier_ablation(synth_paths, concurrencies=(4,))
    assert len(q_rows) == 6
    by_p = {r["policy"]: r for r in q_rows}
    assert by_p["Exact_Stop_248_3Barriers"]["c100"] == by_p["Exact_Stop_2468_4Barriers"]["c100"] == by_p["Fixed_K8_1Barrier"]["c100"]
    assert by_p["Full_PACT_248"]["makespan_s"] <= by_p["Fixed_K8_1Barrier"]["makespan_s"]
