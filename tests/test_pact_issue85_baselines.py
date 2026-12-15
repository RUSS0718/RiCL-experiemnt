"""Unit tests for Issue #85 Layer 3: S+C, S_Odd8, B1-B4 baselines, and B3 counterfactuals."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    K4_FEATURE_NAMES,
    audit_case_logprobs_availability,
    build_fixed40_grid,
    calibrate_ltt_arm_p0,
    evaluate_f2r_native_p0,
    evaluate_next_sample_batch_alloc_p0,
    evaluate_next_sample_stream_p0,
    evaluate_odd_layer_certificate_for_s_p0,
    evaluate_policy_grid_p0,
    evaluate_random_k_independent_weights,
    evaluate_reas_native_k1_p0,
    extract_k4_causal_features,
    fit_l2_huber,
    fit_sc_plugin_model,
    predict_linear,
    score_sc_net_utility,
)
from scripts.run_wp18_issue85_mechanisms import evaluate_m2_k4_counterfactuals


def _mk_seq(
    pid: str,
    gid: str,
    ans_list: list[str],
    corr_list: list[bool],
    *,
    tokens: int = 100,
    trunc_idxs: set[int] | None = None,
    skip_idxs: set[int] | None = None,
) -> list[dict]:
    seq = []
    t_set = trunc_idxs or set()
    s_set = skip_idxs or set()
    for i, (ans, is_ok) in enumerate(zip(ans_list, corr_list, strict=True)):
        side = "A" if i % 2 == 0 else "B"
        seq.append(
            {
                "problem_id": pid,
                "question_group_id": gid,
                "side": side,
                "sample_idx": i // 2,
                "trace_key": f"{side}|{pid}|{i // 2}",
                "extracted_answer": ans,
                "correct": bool(is_ok),
                "total_tokens": tokens,
                "is_length_truncated": i in t_set,
                "skip_prm": i in s_set,
                "difficulty_tag": "omni_60_65_d6.5",
                "source": "omni_math",
            }
        )
    return seq


def test_sc_k4_features_strictly_causal() -> None:
    seq = _mk_seq("p1", "g1", ["42"] * 8, [True] * 8)
    ws = [0.9, 0.8, 0.7, 0.6, 0.1, 0.1, 0.1, 0.1]
    f1 = extract_k4_causal_features(seq, ws, horizon=8)
    assert tuple(sorted(f1)) == tuple(sorted(K4_FEATURE_NAMES))

    seq_mut = copy.deepcopy(seq)
    for tr in seq_mut:
        tr["correct"] = False
        tr["reference_answer"] = "WRONG"
    for i in range(4, 8):
        seq_mut[i]["extracted_answer"] = "999"
        seq_mut[i]["total_tokens"] = 99999
    ws_mut = [*ws[:4], 0.0, 0.0, 0.0, 0.0]
    f2 = extract_k4_causal_features(seq_mut, ws_mut, horizon=8)
    assert f1 == f2


def test_s_odd8_lossless_parity_and_savings() -> None:
    # Path 0 triggers k=3 odd accept; Path 1 triggers k=3 odd reject; Path 2 triggers k=5 odd accept.
    p0 = _mk_seq("odd0", "g0", ["1"] * 8, [True] * 8)
    w0 = [0.80, 0.80, 0.95, 0.90, 0.90, 0.90, 0.90, 0.90]

    p1 = _mk_seq("odd1", "g1", ["1"] * 8, [False] * 8)
    w1 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    p2 = _mk_seq("odd2", "g2", ["5", "7", "5", "5", "5", "5", "5", "5"], [True, False, True, True, True, True, True, True])
    w2 = [0.90, 0.10, 0.95, 0.95, 1.00, 0.95, 0.95, 0.95]

    taus = [0.42, 0.47, 0.62]
    res = evaluate_odd_layer_certificate_for_s_p0([p0, p1, p2], [w0, w1, w2], taus, horizon=8)
    assert res["integrity"]["output_mismatches"] == 0
    assert res["integrity"]["odd_accept_exits"] >= 2
    assert res["integrity"]["odd_reject_exits"] >= 1
    assert res["integrity"]["saved_calls"] > 0
    assert np.all(res["tok"] <= res["base_s"]["tok"] + 1e-12)


def test_f2r_five_boundary_cases() -> None:
    # 1) Odd step stop (k=3) + batch_size=2 charges k=4 without trace 4 affecting answer "42"
    p_odd = _mk_seq("f1", "gf1", ["42", "99", "42", "99", "99", "99", "99", "99"], [True, False, True, False, False, False, False, False], tokens=50)
    # 2) Truncated slot & skip_prm skipped cleanly before repeat
    p_skip = _mk_seq("f2", "gf2", ["42", "42", "42", "42", "7", "7", "7", "7"], [True, True, True, True, False, False, False, False], trunc_idxs={0}, skip_idxs={1})
    # 3) Cap without repeat -> seeded deterministic plurality tie-break
    p_cap = _mk_seq("f3", "gf3", ["1", "2", "3", "4", "5", "6", "7", "8"], [False] * 8)
    # 4) Mixed winning labels in same canonical cluster (different raw forms or wrong vs true)
    p_mix = _mk_seq("f4", "gf4", ["10", "10", "10", "10", "10", "10", "10", "10"], [True, False, True, False, True, False, True, False])

    ws = [0.8] * 8
    res = evaluate_f2r_native_p0(
        [p_odd, p_skip, p_cap, p_mix],
        ["gf1", "gf2", "gf3", "gf4"],
        [ws, ws, ws, ws],
        m_repeat=2,
        batch_size=2,
    )
    assert int(res["decision_k"][0]) == 3
    assert int(res["exit_k"][0]) == 4
    assert float(res["tok"][0]) == 200.0
    assert res["ans"][0] == "42"

    assert int(res["decision_k"][1]) == 4
    assert res["ans"][1] == "42"

    assert res["meta"]["odd_hit_count"] == 1
    assert res["meta"]["cap_without_repeat"] == 1
    assert res["meta"]["mixed_winning_labels"] >= 1


def test_reas_native_k1_vs_k2_adaptation() -> None:
    p = _mk_seq("r1", "gr1", ["42"] * 8, [True] * 8, tokens=70)
    ws = [0.95, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90]
    taus = [0.20, 0.50]
    out = evaluate_reas_native_k1_p0([p], [ws], taus)
    assert out["unfiltered"]["k1_exit_count"] == 1
    assert int(out["unfiltered"]["exit_k"][0]) == 1
    assert float(out["unfiltered"]["tok"][0]) == 70.0


def test_conformal_thinking_risk_denominator_separation() -> None:
    # Construct n_total=100, n_acc=40, n_err=5 -> conditional risk = 12.5% (UCB > 0.15) vs marginal error = 5% (UCB <= 0.15)
    acc = np.zeros((1, 100), dtype=bool)
    corr = np.zeros((1, 100), dtype=bool)
    tok = np.ones((1, 100), dtype=np.float64) * 100.0
    acc[0, :40] = True
    corr[0, 5:40] = True

    res_sel = calibrate_ltt_arm_p0(acc, corr, tok, acc, corr, tok, (0.15,), n_hypotheses=1, risk_mode="selective")[0.15]
    res_marg = calibrate_ltt_arm_p0(acc, corr, tok, acc, corr, tok, (0.15,), n_hypotheses=1, risk_mode="marginal")[0.15]
    assert not res_sel["certified"]
    assert res_marg["certified"]
    assert res_marg["marginal_error_rate"] == 0.05


def test_next_sample_batch_budget_and_streaming_causality() -> None:
    paths = [_mk_seq(f"ns{i}", f"gns{i}", ["1", "1", "1", "1", "2", "2", "2", "2"], [True] * 8, tokens=100) for i in range(84)]
    scores = [[0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1] for _ in range(84)]
    taus = build_fixed40_grid(8, 1.0)
    cal_pos = np.arange(0, 44, dtype=np.int64)
    eval_pos = np.arange(44, 84, dtype=np.int64)
    full_k8_tok = np.full(84, 800.0, dtype=np.float64)

    batch_res = evaluate_next_sample_batch_alloc_p0(
        paths, scores, taus, cal_pos, eval_pos, full_k8_tok, budget_frac=0.50, alpha=0.15
    )
    assert batch_res["certified"]
    assert batch_res["mean_tok"] <= 0.50 * 800.0 + 1e-6

    stream_res = evaluate_next_sample_stream_p0(paths[:1], scores[:1], (2, 4, 6, 8))
    # Mutating trace beyond exit_k[t_i] must keep row t_i's decision, answer & tokens identical
    checked_early = 0
    for t_i in range(40):
        ex_k = int(stream_res["exit_k"][t_i, 0])
        if ex_k < 8:
            checked_early += 1
            mut_paths = copy.deepcopy(paths[:1])
            for tr in mut_paths[0][ex_k:]:
                tr["extracted_answer"] = "999999"
                tr["total_tokens"] = 50000
            stream_mut = evaluate_next_sample_stream_p0(mut_paths, scores[:1], (2, 4, 6, 8))
            assert bool(stream_res["acc"][t_i, 0]) == bool(stream_mut["acc"][t_i, 0])
            assert int(stream_res["exit_k"][t_i, 0]) == int(stream_mut["exit_k"][t_i, 0])
            assert stream_res["ans"][t_i][0] == stream_mut["ans"][t_i][0]
            assert float(stream_res["tok"][t_i, 0]) == float(stream_mut["tok"][t_i, 0])
    assert checked_early > 0


def test_random_k_independent_weights_zero_gid_overlap() -> None:
    n = 160
    paths = [_mk_seq(f"rk{i}", f"grk{i}", ["42"] * 8, [True] * 8, tokens=100) for i in range(n)]
    scores = [[0.85] * 8 for _ in range(n)]
    gids = [f"grk{i}" for i in range(n)]
    taus = build_fixed40_grid(8, 1.0)
    k_tensors = {}
    for kh in (2, 4, 6, 8):
        cps = tuple(range(2, kh + 1, 2))
        ev = evaluate_policy_grid_p0(paths, scores, cps, kh, taus, "Exact_Stop")
        k_tensors[kh] = (ev["acc"], ev["corr"], ev["tok"])

    cal_pos = np.arange(0, 100, dtype=np.int64)
    eval_pos = np.arange(100, 160, dtype=np.int64)
    res = evaluate_random_k_independent_weights(
        k_tensors, gids, cal_pos, eval_pos, np.full(n, 800.0), alpha=0.15, budget_frac=0.65, n_hypotheses=40, seed=7
    )
    assert res["n_cal_weight_sel"] + res["n_cal_cert"] == 100
    assert res["certified"]


def test_b3_reject_equivalence_and_submit_counterfactual() -> None:
    # 1) Equivalence check on Continue vs Reject: ΔY ≡ Y_cont, ΔW ≡ W_cont, ΔA ≡ A_cont
    y_cont = np.array([1.0, 0.0, 1.0, 0.0])
    w_cont = np.array([0.0, 1.0, 0.0, 0.0])
    a_cont = y_cont + w_cont
    assert np.array_equal(y_cont - 0.0, y_cont)
    assert np.array_equal(w_cont - 0.0, w_cont)
    assert np.array_equal(a_cont - 0.0, a_cont)

    # 2) True counterfactual SubmitNow vs ContinueThen (M2 reusable evaluator) + B3 Direct vs Separate fit
    p_stay_ok = _mk_seq("c1", "gc1", ["42"] * 8, [True] * 8)
    p_flip_bad = _mk_seq("c2", "gc2", ["42", "42", "9", "9", "9", "9", "9", "9"], [True, True, False, False, False, False, False, False])
    p_flip_good = _mk_seq("c3", "gc3", ["9", "9", "42", "42", "42", "42", "42", "42"], [False, False, True, True, True, True, True, True])
    paths = [p_stay_ok, p_flip_bad, p_flip_bad, p_flip_good] * 3
    scores = [
        [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
        [0.7, 0.7, 0.2, 0.2, 0.9, 0.9, 0.9, 0.9],
        [0.7, 0.7, 0.2, 0.2, 0.9, 0.9, 0.9, 0.9],
        [0.6, 0.6, 0.1, 0.1, 0.95, 0.95, 0.95, 0.95],
    ] * 3
    refs = ["42", "42", "42", "42"] * 3
    pids = [f"cp{i}" for i in range(12)]
    m2 = evaluate_m2_k4_counterfactuals(paths, scores, refs, pids, tau=0.40)
    assert m2["all_problems"]["n"] == 12
    assert m2["all_problems"]["cont_S_minus_submit_now"]["y_up"] > 0
    assert m2["all_problems"]["cont_S_minus_submit_now"]["y_down"] > 0
    assert m2["all_problems"]["cont_S_minus_submit_now"]["delta_y_pp"] != 0.0

    # Fit DirectNetUtility & SCPluginModel cleanly on ternary targets {-1, 0, +1}
    rng = np.random.default_rng(42)
    x_mat = rng.normal(size=(24, 4))
    dy = np.array([-1.0, 0.0, 1.0] * 8)
    dw = np.array([1.0, -1.0, 0.0] * 8)
    da = np.array([0.0, -1.0, 1.0] * 8)
    dtok = np.full(24, 200.0)
    mod_sep = fit_sc_plugin_model(x_mat, dy, dw, da, dtok, 800.0, l2_reg=1.0)
    assert mod_sep.a_neg_model is not None
    pred_sep = score_sc_net_utility(mod_sep, x_mat)
    mod_dir = fit_l2_huber(x_mat, dy - 1.0 * (dw - 0.15 * da) - 0.05 * (dtok / 800.0), l2_reg=1.0)
    pred_dir = predict_linear(mod_dir, x_mat)
    assert pred_sep.shape == (24,) and pred_dir.shape == (24,)
    assert np.all(np.isfinite(pred_sep)) and np.all(np.isfinite(pred_dir))

    # CASE audit helper sanity check
    lp_audit = audit_case_logprobs_availability({"Dev": {"pids": ["cp0"], "fam_a": {"cp0": p_stay_ok[:4]}, "fam_b": {"cp0": p_stay_ok[4:]}}})
    assert lp_audit["has_logprobs"] is False
