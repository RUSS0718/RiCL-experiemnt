"""Unit tests for WP19 E3 metadata-free question/prefix features and strict 4-way GID learning."""

from __future__ import annotations

import numpy as np

from ricl_experiment.pact.baselines_p1 import evaluate_policy_grid_p0
from ricl_experiment.pact.cost_aware import (
    evaluate_odd_layer_certificate_for_s_p0,
    extract_k4_feature_matrix,
)
from ricl_experiment.pact.wp19_learn import (
    QUESTION_TEXT_FEATURE_NAMES,
    build_strict_four_way_gid_split,
    build_strict_oof_k4_learn_arm,
    extract_question_text_feature_matrix,
    extract_question_text_features,
    run_strict_4way_k4_learn_split,
)


def test_e3_zero_metadata_leakage_invariance() -> None:
    q1 = "How many integers n between 1 and 100 satisfy $n^2 \\equiv 1 \\pmod{8}$?"
    q2 = "Let triangle $ABC$ have side lengths $3, 4, 5$. Find the area of circle $O$."
    f1 = extract_question_text_features(q1)
    assert set(f1.keys()) == set(QUESTION_TEXT_FEATURE_NAMES)
    assert f1["n_math_spans"] >= 1.0
    assert f1["latex_cmd_count"] >= 1.0
    assert f1["has_extremal_or_count"] == 1.0
    assert f1["has_nt_or_comb"] == 1.0
    assert f1["has_geometry"] == 0.0

    mat = extract_question_text_feature_matrix([q1, q2])
    assert mat.shape == (2, len(QUESTION_TEXT_FEATURE_NAMES))
    assert np.all(np.isfinite(mat))

    # Build two synthetic 4-trace prefixes identical in content/scores/tokens but mutated metadata & truth
    def _seq(src: str, diff: str, corr: bool) -> list[dict]:
        return [
            {
                "extracted_answer": "42",
                "is_length_truncated": False,
                "skip_prm": False,
                "side": "A" if i % 2 == 0 else "B",
                "total_tokens": 120 + i,
                "source": src,
                "difficulty_tag": diff,
                "problem_id": f"{src}__{i}",
                "question_group_id": f"gid_{src}",
                "correct": corr,
                "reference_answer": "42" if corr else "99",
            }
            for i in range(4)
        ]

    x_a = extract_k4_feature_matrix([_seq("Omni-MATH", "8.5", True)], [[0.9, 0.8, 0.85, 0.7]])
    x_b = extract_k4_feature_matrix([_seq("MATH-500", "Level 1", False)], [[0.9, 0.8, 0.85, 0.7]])
    assert np.array_equal(x_a, x_b)


def test_e3_strict_four_way_gid_isolation_and_oof_execution() -> None:
    rng = np.random.default_rng(2026)
    n_prob = 64
    gids = [f"g_{i // 2}" for i in range(n_prob)]  # 32 groups of size 2
    all_idx = np.arange(n_prob, dtype=np.int64)
    non_eval = all_idx[:44]
    eval_pos = all_idx[44:]

    sp_s0 = build_strict_four_way_gid_split(gids, non_eval, eval_pos, seed=3, learn_seed_offset=0)
    sp_s1 = build_strict_four_way_gid_split(gids, non_eval, eval_pos, seed=3, learn_seed_offset=1)

    # Identical Cal and Eval across different learner seeds
    assert np.array_equal(sp_s0["cal_pos"], sp_s1["cal_pos"])
    assert np.array_equal(sp_s0["eval_pos"], sp_s1["eval_pos"])
    # Strict pairwise GID disjointness
    for sp in (sp_s0, sp_s1):
        sets = [{gids[i] for i in sp[k].tolist()} for k in ("train_pos", "tune_pos", "cal_pos", "eval_pos")]
        for i in range(4):
            assert len(sets[i]) > 0
            for j in range(i + 1, 4):
                assert sets[i].isdisjoint(sets[j])

    # Run strict 4-way learn split & outer OOF on synthetic paths
    paths = []
    scores = []
    qtexts = []
    for i in range(n_prob):
        good = (i % 3) != 0
        qtexts.append(
            f"Find $x_{i}$ modulo 7 such that $x^2 + {i} = 1$."
            if good
            else "Very long intractable olympiad geometry configuration $ABCDE$ with angle bisector."
        )
        seq = []
        ws = []
        for s_i in range(8):
            ans = "5" if (good and s_i < 6) else ("5" if s_i == 0 else str(s_i + 10))
            seq.append(
                {
                    "extracted_answer": ans,
                    "is_length_truncated": False,
                    "skip_prm": False,
                    "side": "A" if s_i % 2 == 0 else "B",
                    "total_tokens": 200,
                    "correct": ans == "5",
                }
            )
            ws.append(0.8 if (good and s_i < 4) else 0.35)
        paths.append(seq)
        scores.append(ws)

    taus = [0.25, 0.45, 0.65]
    refs = ["5"] * n_prob
    pids = [f"p_{i}" for i in range(n_prob)]
    s_arm = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus, "S", pids=pids, refs=refs)
    so8 = evaluate_odd_layer_certificate_for_s_p0(paths, scores, taus, horizon=8, pids=pids, refs=refs, base_s_arm=s_arm)
    x_q = extract_question_text_feature_matrix(qtexts)
    st4 = np.asarray([sum(t["total_tokens"] for t in seq[:4]) for seq in paths], dtype=np.float64)
    k8 = np.asarray([sum(t["total_tokens"] for t in seq[:8]) for seq in paths], dtype=np.float64)

    res = run_strict_4way_k4_learn_split(
        x_q + 1e-6 * rng.normal(size=x_q.shape),
        gids,
        so8,
        st4,
        k8,
        sp_s0["train_pos"],
        sp_s0["tune_pos"],
        sp_s0["cal_pos"],
        sp_s0["eval_pos"],
        n_hypotheses=6,
        l2_grid=(1.0, 10.0),
        lam_grid=(0.5, 1.0),
        mu_grid=(0.0, 0.1),
        basis="poly2",
        policy_name="S_Odd8_Q_poly2",
    )
    assert res["n_train"] + res["n_tune"] + res["n_cal"] + res["n_eval"] == n_prob
    assert res["infer_ms_per_problem"] >= 0.0

    oof = build_strict_oof_k4_learn_arm(
        x_q,
        gids,
        so8,
        st4,
        k8,
        n_hypotheses=6,
        n_outer_folds=4,
        l2_grid=(1.0, 10.0),
        lam_grid=(0.5, 1.0),
        mu_grid=(0.0, 0.1),
        basis="linear",
        policy_name="S_Odd8_Q_OOF",
    )
    assert oof["acc"].shape == so8["acc"].shape
    assert np.all(oof["tok"] <= so8["tok"] + 1e-12)
