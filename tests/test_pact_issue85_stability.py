"""Offline unit tests for 1-step stability S, 2-step flip counterexample, P1.5 Odd8, and causal F2R."""

from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    DecisionConfig,
    PolicySpec,
    build_fixed40_grid,
    build_prefix_state,
    build_two_step_flip_counterexample,
    decide,
    evaluate_f2r_p0,
    evaluate_odd_layer_certificate_p0,
    verify_one_step_stability_prefix,
)


def _mk_trace(
    pid: str,
    side: str,
    sample_idx: int,
    ans: str | None,
    *,
    correct: bool = False,
    trunc: bool = False,
    skip_prm: bool = False,
    tok: int = 100,
) -> dict:
    return {
        "problem_id": pid,
        "question_group_id": f"gid:{pid}",
        "side": side,
        "sample_idx": sample_idx,
        "trace_key": f"{side}|{pid}|{sample_idx}",
        "extracted_answer": ans,
        "correct": correct,
        "is_length_truncated": trunc,
        "skip_prm": skip_prm,
        "total_tokens": tok,
    }


def _mk_seq(pid: str, answers: list[str | None], *, correct_ans: str = "42") -> list[dict]:
    out = []
    for i, ans in enumerate(answers):
        side = "A" if i % 2 == 0 else "B"
        si = i // 2
        out.append(_mk_trace(pid, side, si, ans, correct=(ans == correct_ans), tok=100 + 10 * i))
    return out


def test_p1_one_step_stability_and_boundary_invariance() -> None:
    """Whenever S early-accepts at k < H, ANY single added trace preserves winner and >= tau."""
    taus = build_fixed40_grid(8, 1.0)
    rng = random.Random(20261215)

    # Boundary prefixes (exact threshold, empty runner_up, earlier vs later rival tie-break)
    ans_pool = ["42", "99", "17", None]
    w_pool = [0.0, 0.5, 0.75, 0.999999, 1.0]
    for horizon, cps in ((4, (2, 4)), (6, (2, 4, 6)), (8, (2, 4, 6, 8))):
        h_taus = build_fixed40_grid(horizon, 1.0)[::3]
        for idx in range(60):
            ans_seq = [rng.choice(ans_pool) for _ in range(horizon)]
            w_seq = [0.0 if a is None else rng.choice(w_pool) for a in ans_seq]
            seq = _mk_seq(f"st_{horizon}_{idx}", ans_seq)
            for k in cps[:-1]:
                st = build_prefix_state(seq[:k], w_seq[:k], horizon=horizon, k=k)
                for tau in h_taus:
                    chk = verify_one_step_stability_prefix(st, tau)
                    assert chk["stable"] is True, f"Violation at k={k}, tau={tau}: {chk}"

    # Exhaustive check over discrete H=4 (k=2) space
    for ans_k2, w_k2 in itertools.product(
        itertools.product(["42", "99", None], repeat=2),
        itertools.product([0.0, 0.5, 1.0], repeat=2),
    ):
        clean_w = [0.0 if a is None else w for a, w in zip(ans_k2, w_k2, strict=True)]
        seq = _mk_seq("exh_s", list(ans_k2) + ["99", "99"])[:2]
        st = build_prefix_state(seq, clean_w, horizon=4, k=2)
        for tau in taus[::4]:
            chk = verify_one_step_stability_prefix(st, tau)
            assert chk["stable"] is True


def test_p1_two_step_adversarial_flip_counterexample() -> None:
    """Explicit counterexample: S holds after 1 adversarial addition but flips after 2 additions."""
    ce = build_two_step_flip_counterexample()
    assert ce["s_k2_decision"].action == "accept"
    assert ce["s_k2_decision"].canonical_answer == "42"
    # After 1 adversarial step ("99", w=1.0), leader "42" still holds strictly (1.90 vs 1.00)
    assert ce["k3_leader_after_1_step"] == "42"
    # After 2 adversarial steps ("99", w=1.0 each), winner flips to "99" (2.00 > 1.90)
    assert ce["k4_leader_after_2_steps"] == "99"
    assert ce["full_k4_decision"].action == "accept"
    assert ce["full_k4_decision"].canonical_answer == "99"


def test_p15_odd_layer_certificate_lossless_parity() -> None:
    """Odd8 early-accept/reject at k in {3,5,7} matches P bit-for-bit on outcomes and saves tokens."""
    # Construct paths specifically exercising both odd early-accept and odd early-reject
    paths = [
        # k=2: ("42",0.6), ("99",0.1) -> no k2 agree; k=3: ("42",0.9) -> w1=1.5 > 0.1+1.0, 1.5/5=0.30
        _mk_seq("odd_acc", ["42", "99", "42", "99", "99", "99", "99", "99"]),
        # k=2: (1.0, 0.9) keeps (1.0+6)/9=0.778 >= 0.75; k=3 adds ("17", 0.0) -> (1.0+5)/9=0.667 < 0.75
        _mk_seq("odd_rej", ["42", "99", "17", "42", "42", "42", "42", "42"]),
        # truncated slot in odd prefix
        _mk_seq("odd_trunc", ["42", None, "42", "42", "17", "17", "99", "99"]),
    ]
    paths[2][1]["is_length_truncated"] = True
    scores = [
        [0.6, 0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.9, 0.0, 0.9, 0.9, 0.9, 0.9, 0.9],
        [0.9, 0.0, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1],
    ]
    taus = [0.25, 0.30, 0.50, 0.75]
    res = evaluate_odd_layer_certificate_p0(paths, scores, taus, horizon=8, het_tier1_agree=True)
    integ = res["integrity"]
    assert integ["output_mismatches"] == 0
    assert integ["odd_accept_exits"] >= 1
    assert integ["odd_reject_exits"] >= 1
    assert integ["saved_calls"] > 0
    assert np.all(res["tok"] <= res["base_p"]["tok"])
    # Check direct equality against P's arrays
    assert np.array_equal(res["acc"], res["base_p"]["acc"])
    assert np.array_equal(res["corr"], res["base_p"]["corr"])
    assert res["ans"] == res["base_p"]["ans"]


def test_p1_f2r_odd_stop_batch_billing_tiebreak_and_mixed_labels() -> None:
    """Verify F2R odd-k repeat, batch-2 billing isolation, truncated skip, deterministic tiebreak, and mixed label audit."""
    seq_odd = _mk_seq("f_odd", ["99", "42", "42", "99", "99", "99", "99", "99"])
    # Even though trace 3 ("99") is charged under batch_size=2, trace 3 must NOT alter F2R2 decision ("42")
    w_odd = [0.9, 0.8, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0]

    # Truncated slot at idx=1 must be skipped cleanly; hits at k=3 on ["42", None, "42", ...]
    seq_tr = _mk_seq("f_tr", ["42", "42", "42", "99", "99", "99", "99", "99"])
    seq_tr[1]["is_length_truncated"] = True
    w_tr = [0.7, 0.99, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1]

    # Mixed label conflict inside F2R2 cluster (trace 0 correct=False, trace 2 correct=True)
    seq_mix = _mk_seq("f_mix", ["42", "99", "42", "99", "99", "99", "99", "99"])
    seq_mix[0]["correct"] = False
    w_mix = [0.9, 0.2, 0.9, 0.2, 0.2, 0.2, 0.2, 0.2]

    # Cap without repeat at H=8 -> deterministic sha256 tiebreak among distinct answers
    seq_tie = _mk_seq("f_tie", [f"a{i}" for i in range(8)])
    w_tie = [0.8] * 8

    paths = [seq_odd, seq_tr, seq_mix, seq_tie]
    gids = ["g_odd", "g_tr", "g_mix", "g_tie"]
    scores = [w_odd, w_tr, w_mix, w_tie]

    res_b2 = evaluate_f2r_p0(paths, gids, scores, [0.0, 0.40], m_repeat=2, batch_size=2)
    res_b1 = evaluate_f2r_p0(paths, gids, scores, [0.0, 0.40], m_repeat=2, batch_size=1)

    assert res_b2["decision_k"].tolist() == [3, 3, 3, 8]
    assert res_b2["exit_k"][0].tolist() == [4, 4, 4, 8]
    assert res_b1["exit_k"][0].tolist() == [3, 3, 3, 8]
    assert res_b2["ans"][0][0] == "42"
    assert res_b2["ans"][0][1] == "42"
    # Mixed winning cluster flagged and NOT silently marked correct by OR-merge
    assert res_b2["meta"]["mixed_winning_labels"] == 1
    assert bool(res_b2["corr"][0, 2]) is False
    assert res_b2["meta"]["cap_without_repeat"] == 1
    assert res_b2["meta"]["odd_hit_count"] == 3
    # Score on seq_odd: (0.8 + 0.9) / (3 + 1) = 0.425 >= 0.40 -> accepted at tau=0.40
    assert bool(res_b2["acc"][1, 0]) is True
    # Dummy smoke check for Decide policy P at k=2 so lint keeps PolicySpec imported
    st0 = build_prefix_state(seq_odd[:2], w_odd[:2], horizon=8, k=2)
    assert decide(st0, PolicySpec("P", (2, 4, 6, 8), 8), DecisionConfig(tau=0.5)).action in ("accept", "reject", "continue")
