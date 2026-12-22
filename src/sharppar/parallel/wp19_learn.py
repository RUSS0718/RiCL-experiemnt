"""Metadata-free Question/Prefix feature extraction & strict 4-way GID-isolated PACT-Learn (WP19 E3/E4).

Enforces:
  - Zero access to dataset metadata (``source``, ``difficulty_tag``, ``problem_id``,
    ``question_group_id``) or ground-truth labels inside ``Question-only``,
    ``Prefix-only``, and ``Joint`` feature spaces.
  - Strict 4-way ``question_group_id`` disjoint isolation across ``Train / Tune / Cal / Eval``
    so neither model weights nor hyperparameters ever touch ``Cal`` or ``Eval`` labels.
  - Identical hypothesis-tuning budget across feature sets (``Question-only``, ``Prefix-only``,
    ``Joint``) and model families (L2 linear vs L2 poly2).
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .certification import LTT_DELTA, calibrate_ltt_arm_p0
from .cost_aware import (
    SCPluginModel,
    _group_cal_tau_signatures,
    evaluate_s_plus_c_from_k4_reject_mask,
    fit_sc_plugin_model,
    make_gid_cv_folds,
    predict_linear,
    predict_proba_logistic,
    score_sc_net_utility,
)

QUESTION_TEXT_FEATURE_NAMES: tuple[str, ...] = (
    "log_char_len",
    "log_word_len",
    "n_sentences",
    "n_newlines",
    "avg_word_len",
    "n_math_spans",
    "latex_cmd_count",
    "math_symbol_density",
    "n_digit_tokens",
    "max_number_log10",
    "has_extremal_or_count",
    "has_nt_or_comb",
    "has_geometry",
    "has_algebra_calc",
)

_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
_DOLLAR_SPAN_RE = re.compile(r"\$\$[\s\S]*?\$\$|\$[^$\n]+?\$|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]")
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_DIGIT_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_MATH_SYM_CHARS = set("=<>+-*/^_{}[]()|\\∑∏∫√≤≥≠≈∈∉⊆⊂∪∩≡±×÷")

_RE_EXTREMAL = re.compile(
    r"\b(how many|find the number of|minimum|maximum|smallest|largest|greatest|least|most|distinct|ways|arrange)\b",
    re.IGNORECASE,
)
_RE_NT_COMB = re.compile(
    r"\b(prime|divisor|divisible|remainder|modulo|mod|integer|integers|gcd|lcm|digit|digits|permutation|combination|probability|expected)\b",
    re.IGNORECASE,
)
_RE_GEOM = re.compile(
    r"\b(triangle|circle|radius|diameter|angle|area|perimeter|polygon|tangent|perpendicular|parallel|sphere|cube|tetrahedron|coordinate|vertex)\b",
    re.IGNORECASE,
)
_RE_ALG_CALC = re.compile(
    r"\b(polynomial|equation|root|roots|sequence|series|function|derivative|integral|limit|matrix|determinant|inequality|complex|real numbers)\b",
    re.IGNORECASE,
)


def extract_question_text_features(question_text: str) -> dict[str, float]:
    """Extract 14 strictly metadata-free surface/mathematical-text features from raw text only."""
    if not isinstance(question_text, str):
        raise TypeError(f"question_text must be a str, got {type(question_text).__name__}")
    txt = question_text.strip()
    n_chars = len(txt)
    words = txt.split()
    n_words = len(words)
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(txt) if s.strip()]
    n_lines = txt.count("\n") + (1 if n_chars > 0 else 0)
    avg_word_len = (sum(len(w) for w in words) / float(n_words)) if n_words > 0 else 0.0

    math_spans = _DOLLAR_SPAN_RE.findall(txt)
    latex_cmds = _LATEX_CMD_RE.findall(txt)
    sym_count = sum(1 for ch in txt if ch in _MATH_SYM_CHARS)
    math_sym_density = float(sym_count) / max(1.0, float(n_chars))

    digit_toks = _DIGIT_TOKEN_RE.findall(txt)
    max_num_log10 = 0.0
    for tok in digit_toks:
        try:
            v = abs(float(tok))
            if v > 0.0 and math.isfinite(v):
                max_num_log10 = max(max_num_log10, math.log10(1.0 + v))
        except ValueError:
            continue

    return {
        "log_char_len": math.log1p(float(n_chars)),
        "log_word_len": math.log1p(float(n_words)),
        "n_sentences": float(len(sentences)),
        "n_newlines": float(n_lines),
        "avg_word_len": float(avg_word_len),
        "n_math_spans": float(len(math_spans)),
        "latex_cmd_count": float(len(latex_cmds)),
        "math_symbol_density": float(math_sym_density),
        "n_digit_tokens": float(len(digit_toks)),
        "max_number_log10": float(max_num_log10),
        "has_extremal_or_count": 1.0 if _RE_EXTREMAL.search(txt) else 0.0,
        "has_nt_or_comb": 1.0 if _RE_NT_COMB.search(txt) else 0.0,
        "has_geometry": 1.0 if _RE_GEOM.search(txt) else 0.0,
        "has_algebra_calc": 1.0 if _RE_ALG_CALC.search(txt) else 0.0,
    }


def extract_question_text_feature_matrix(question_texts: Sequence[str]) -> np.ndarray:
    """Build ``(N, 14)`` metadata-free feature matrix solely from question text strings."""
    rows = []
    for txt in question_texts:
        f = extract_question_text_features(txt)
        rows.append([f[nm] for nm in QUESTION_TEXT_FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float64)


def partition_positions_by_gid(
    gids: Sequence[str],
    positions: np.ndarray,
    *,
    first_frac: float,
    seed: int,
    salt: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically partition ``positions`` into two GID-disjoint subsets."""
    if not (0.0 < float(first_frac) < 1.0):
        raise ValueError(f"first_frac must be in (0, 1), got {first_frac}")
    pos_by_gid: dict[str, list[int]] = {}
    for pos in positions.tolist():
        gid = str(gids[pos]).strip()
        if not gid:
            raise ValueError(f"Empty question_group_id at pos={pos}")
        pos_by_gid.setdefault(gid, []).append(int(pos))
    if len(pos_by_gid) < 2:
        raise ValueError(f"Need >= 2 GIDs to partition, got {len(pos_by_gid)}")
    ordered_gids = sorted(
        pos_by_gid,
        key=lambda g: (hashlib.sha256(f"{seed}|{salt}|{g}".encode()).hexdigest(), g),
    )
    n_first = max(1, min(len(ordered_gids) - 1, round(len(ordered_gids) * float(first_frac))))
    first_pos: list[int] = []
    second_pos: list[int] = []
    for g in ordered_gids[:n_first]:
        first_pos.extend(pos_by_gid[g])
    for g in ordered_gids[n_first:]:
        second_pos.extend(pos_by_gid[g])
    return np.asarray(sorted(first_pos), dtype=np.int64), np.asarray(sorted(second_pos), dtype=np.int64)


def build_strict_four_way_gid_split(
    gids: Sequence[str],
    non_eval_pos: np.ndarray,
    eval_pos: np.ndarray,
    *,
    seed: int,
    cal_frac_of_non_eval: float = 0.62,
    tune_frac_of_learn: float = 0.34,
    learn_seed_offset: int = 0,
) -> dict[str, np.ndarray]:
    """Partition ``non_eval_pos`` strictly by ``question_group_id`` into ``(train, tune, cal)``.

    ``cal_pos`` and ``eval_pos`` depend ONLY on ``seed`` and ``cal_frac_of_non_eval`` so that
    changing ``learn_seed_offset`` varies ``train``/``tune`` while holding ``Cal`` and ``Eval``
    identical across all learning seeds and free baselines.
    """
    cal_pos, learn_pos = partition_positions_by_gid(
        gids,
        non_eval_pos,
        first_frac=cal_frac_of_non_eval,
        seed=seed,
        salt="wp19_cal_vs_learn",
    )
    tune_pos, train_pos = partition_positions_by_gid(
        gids,
        learn_pos,
        first_frac=tune_frac_of_learn,
        seed=seed + 1000 * int(learn_seed_offset),
        salt="wp19_tune_vs_train",
    )

    gid_sets = {
        nm: {str(gids[p]) for p in arr.tolist()}
        for nm, arr in (
            ("train", train_pos),
            ("tune", tune_pos),
            ("cal", cal_pos),
            ("eval", eval_pos),
        )
    }
    names = list(gid_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = gid_sets[names[i]] & gid_sets[names[j]]
            if overlap:
                raise AssertionError(f"GID leakage between {names[i]} and {names[j]}: {sorted(overlap)[:5]}")

    return {
        "train_pos": train_pos,
        "tune_pos": tune_pos,
        "cal_pos": cal_pos,
        "eval_pos": eval_pos,
    }


def _select_frozen_k4_config_on_tune(
    *,
    acc_base: np.ndarray,
    corr_base: np.ndarray,
    tok_base: np.ndarray,
    active_all: np.ndarray,
    st4_tok_vec: np.ndarray,
    full_k8_tok_vec: np.ndarray,
    tune_pos: np.ndarray,
    candidates: list[tuple[tuple[float, float, float], np.ndarray]],
    alpha: float,
    budget_frac: float,
    n_hypotheses: int,
) -> tuple[float, float, float]:
    """Select ``(l2, lam, mu)`` strictly using ``tune_pos`` labels without touching ``Cal``."""
    tune_full_k8 = max(1.0, float(np.mean(full_k8_tok_vec[tune_pos])))
    b_tune = float(budget_frac) * tune_full_k8
    tune_act = active_all[:, tune_pos]
    a_t_base = acc_base[:, tune_pos]
    y_t_base = a_t_base & corr_base[:, tune_pos]
    t_t_base = tok_base[:, tune_pos]
    st4_t_b = np.broadcast_to(st4_tok_vec[tune_pos][None, :], a_t_base.shape)

    best_key = candidates[0][0]
    best_obj = (-1e18, -1e18)

    for key, rej_tune_raw in candidates:
        rej_t = tune_act & rej_tune_raw
        c_acc = a_t_base & (~rej_t)
        c_corr = y_t_base & (~rej_t)
        c_tok = np.where(rej_t, st4_t_b, t_t_base)

        # Evaluate empirical net utility across feasible/best threshold on Tune only
        na = np.sum(c_acc, axis=1)
        ny = np.sum(c_acc & c_corr, axis=1)
        nw = na - ny
        mean_tok = np.mean(c_tok, axis=1)
        risk = np.where(na > 0, nw / np.maximum(1, na), 1.0)
        c100 = 100.0 * ny / float(max(1, len(tune_pos)))

        # Use LTT reference on Tune only, falling back cleanly if Tune is small
        ltt_ref = calibrate_ltt_arm_p0(
            c_acc,
            c_corr,
            c_tok,
            c_acc,
            c_corr,
            c_tok,
            (alpha,),
            n_hypotheses=min(n_hypotheses, max(10, len(tune_pos))),
            delta=LTT_DELTA,
            budget_cap=b_tune,
            free_uncertified=True,
        )[alpha]

        feas_mask = (na > 0) & (risk <= float(alpha) + 0.01) & (mean_tok <= b_tune)
        if np.any(feas_mask):
            idx_c = np.flatnonzero(feas_mask)
            bi = int(idx_c[np.argmax(c100[idx_c] - 0.05 * (mean_tok[idx_c] / tune_full_k8) * 100.0)])
            score = float(c100[bi]) - 0.15 * float(mean_tok[bi] / tune_full_k8) * 100.0
            bonus = 1000.0 if ltt_ref["certified"] else 500.0
            obj = (bonus + score, -float(mean_tok[bi]))
        else:
            pos_mask = na > 0
            if np.any(pos_mask):
                pen = (
                    c100[pos_mask]
                    - 250.0 * np.maximum(0.0, risk[pos_mask] - float(alpha))
                    - 120.0 * np.maximum(0.0, mean_tok[pos_mask] / tune_full_k8 - float(budget_frac))
                    - 0.15 * (mean_tok[pos_mask] / tune_full_k8) * 100.0
                )
                obj = (float(np.max(pen)), -float(np.min(mean_tok[pos_mask])))
            else:
                obj = (-1e9, -1e9)
        if obj > best_obj:
            best_obj = obj
            best_key = key
    return best_key


def _assert_gid_splits_disjoint(gids: Sequence[str], named_splits: Sequence[tuple[str, np.ndarray]]) -> None:
    gid_sets = {nm: {str(gids[p]) for p in pos.tolist()} for nm, pos in named_splits}
    names = [nm for nm, _ in named_splits]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = gid_sets[names[i]] & gid_sets[names[j]]
            if overlap:
                raise AssertionError(f"GID leakage between {names[i]} and {names[j]}: {sorted(overlap)[:5]}")


def _fit_and_predict_frozen_k4_mask(
    x_feat: np.ndarray,
    base_arm: Mapping[str, Any],
    st4_tok_vec: np.ndarray,
    full_k8_tok_vec: np.ndarray,
    train_pos: np.ndarray,
    tune_pos: np.ndarray,
    target_pos: np.ndarray,
    *,
    alpha: float,
    budget_frac: float,
    n_hypotheses: int,
    l2_grid: tuple[float, ...],
    lam_grid: tuple[float, ...],
    mu_grid: tuple[float, ...],
    basis: str,
) -> dict[str, Any]:
    """Fit on ``train_pos``, select hyperparameters on ``tune_pos``, refit on ``train+tune``, predict ``target_pos``."""
    t_train0 = time.perf_counter()
    acc_all = np.asarray(base_arm["acc"], dtype=bool)
    corr_all = np.asarray(base_arm["corr"], dtype=bool)
    tok_all = np.asarray(base_arm["tok"], dtype=np.float64)
    exit_all = np.asarray(base_arm["exit_k"], dtype=np.int32)
    n_tau, _ = acc_all.shape

    dy_all = (acc_all & corr_all).astype(np.float64)
    dw_all = (acc_all & (~corr_all)).astype(np.float64)
    da_all = acc_all.astype(np.float64)
    dtok_all = np.maximum(0.0, tok_all - st4_tok_vec[None, :])
    active_all = exit_all > 4

    tr_full_k8 = max(1.0, float(np.mean(full_k8_tok_vec[train_pos])))
    sig_to_taus_tr = _group_cal_tau_signatures(active_all, dy_all, dw_all, tok_all, train_pos)

    tune_preds_by_l2: dict[float, dict[str, np.ndarray]] = {}
    n_tune = len(tune_pos)
    for l2 in l2_grid:
        t_dy = np.ones((n_tau, n_tune), dtype=np.float64)
        t_dw = np.zeros((n_tau, n_tune), dtype=np.float64)
        t_da = np.ones((n_tau, n_tune), dtype=np.float64)
        t_dtok = np.zeros((n_tau, n_tune), dtype=np.float64)
        for t_list in sig_to_taus_tr.values():
            t0 = t_list[0]
            tr_act = train_pos[active_all[t0, train_pos]]
            if len(tr_act) < 8:
                continue
            mod = fit_sc_plugin_model(
                x_feat[tr_act],
                dy_all[t0, tr_act],
                dw_all[t0, tr_act],
                da_all[t0, tr_act],
                dtok_all[t0, tr_act],
                tr_full_k8,
                l2_reg=float(l2),
                basis=basis,
            )
            py = predict_proba_logistic(mod.y_pos_model, x_feat[tune_pos])
            if mod.y_neg_model is not None:
                py = py - predict_proba_logistic(mod.y_neg_model, x_feat[tune_pos])
            pw = predict_proba_logistic(mod.w_pos_model, x_feat[tune_pos])
            if mod.w_neg_model is not None:
                pw = pw - predict_proba_logistic(mod.w_neg_model, x_feat[tune_pos])
            pa = predict_proba_logistic(mod.a_model, x_feat[tune_pos])
            if mod.a_neg_model is not None:
                pa = pa - predict_proba_logistic(mod.a_neg_model, x_feat[tune_pos])
            ptok = predict_linear(mod.tok_model, x_feat[tune_pos])
            for ti in t_list:
                t_dy[ti, :] = py
                t_dw[ti, :] = pw
                t_da[ti, :] = pa
                t_dtok[ti, :] = ptok
        tune_preds_by_l2[float(l2)] = {"dy": t_dy, "dw": t_dw, "da": t_da, "dtok": t_dtok}

    tune_act = active_all[:, tune_pos]
    candidates: list[tuple[tuple[float, float, float], np.ndarray]] = []
    for l2 in l2_grid:
        tp = tune_preds_by_l2[float(l2)]
        for lam in lam_grid:
            for mu in mu_grid:
                util = (
                    tp["dy"]
                    - float(lam) * (tp["dw"] - float(alpha) * tp["da"])
                    - float(mu) * (tp["dtok"] / tr_full_k8)
                )
                candidates.append(((float(l2), float(lam), float(mu)), tune_act & (util <= 0.0)))

    opt_l2, opt_lam, opt_mu = _select_frozen_k4_config_on_tune(
        acc_base=acc_all,
        corr_base=corr_all,
        tok_base=tok_all,
        active_all=active_all,
        st4_tok_vec=st4_tok_vec,
        full_k8_tok_vec=full_k8_tok_vec,
        tune_pos=tune_pos,
        candidates=candidates,
        alpha=alpha,
        budget_frac=budget_frac,
        n_hypotheses=n_hypotheses,
    )

    learn_pos = np.sort(np.concatenate([train_pos, tune_pos]))
    learn_full_k8 = max(1.0, float(np.mean(full_k8_tok_vec[learn_pos])))
    sig_to_taus_learn = _group_cal_tau_signatures(active_all, dy_all, dw_all, tok_all, learn_pos)
    frozen_mods: list[tuple[list[int], SCPluginModel]] = []
    for t_list in sig_to_taus_learn.values():
        t0 = t_list[0]
        l_act = learn_pos[active_all[t0, learn_pos]]
        if len(l_act) < 8:
            continue
        mod = fit_sc_plugin_model(
            x_feat[l_act],
            dy_all[t0, l_act],
            dw_all[t0, l_act],
            da_all[t0, l_act],
            dtok_all[t0, l_act],
            learn_full_k8,
            l2_reg=opt_l2,
            basis=basis,
        )
        frozen_mods.append((t_list, mod))
    train_ms = (time.perf_counter() - t_train0) * 1000.0

    t_inf0 = time.perf_counter()
    target_rej = np.zeros((n_tau, len(target_pos)), dtype=bool)
    target_act = active_all[:, target_pos]
    for t_list, mod in frozen_mods:
        util_t = score_sc_net_utility(mod, x_feat[target_pos], alpha=alpha, lam=opt_lam, mu=opt_mu)
        raw_rej = util_t <= 0.0
        for ti in t_list:
            target_rej[ti, :] = target_act[ti, :] & raw_rej
    infer_ms = (time.perf_counter() - t_inf0) * 1000.0

    return {
        "target_rej": target_rej,
        "selected_hyperparams": {"l2_reg": opt_l2, "lam": opt_lam, "mu": opt_mu},
        "train_time_ms": round(train_ms, 2),
        "infer_time_ms": round(infer_ms, 3),
        "infer_ms_per_problem": round(infer_ms / float(max(1, len(target_pos))), 5),
        "n_candidate_configs": len(candidates),
    }


def _eval_ltt_for_frozen_arm(
    arm: Mapping[str, Any],
    full_rej_mask: np.ndarray,
    full_k8_tok_vec: np.ndarray,
    cal_pos: np.ndarray,
    eval_pos: np.ndarray,
    *,
    alpha: float,
    budget_frac: float,
    n_hypotheses: int,
    fit_out: Mapping[str, Any],
    n_train: int,
    n_tune: int,
    policy_name: str,
    basis: str,
) -> dict[str, Any]:
    b_cal = float(budget_frac) * float(np.mean(full_k8_tok_vec[cal_pos]))
    ltt_res = calibrate_ltt_arm_p0(
        arm["acc"][:, cal_pos],
        arm["corr"][:, cal_pos],
        arm["tok"][:, cal_pos],
        arm["acc"][:, eval_pos],
        arm["corr"][:, eval_pos],
        arm["tok"][:, eval_pos],
        (alpha,),
        n_hypotheses=n_hypotheses,
        delta=LTT_DELTA,
        budget_cap=b_cal,
        free_uncertified=True,
    )[alpha]

    eval_mean_tok = float(ltt_res["mean_tok"])
    b_eval = float(budget_frac) * float(np.mean(full_k8_tok_vec[eval_pos]))
    feasible = bool(ltt_res["certified"] and ltt_res["n_acc"] > 0 and eval_mean_tok <= b_eval + 1e-6)
    status = "feasible"
    if not ltt_res["certified"]:
        status = "cal_infeasible"
    elif ltt_res["n_acc"] == 0:
        status = "zero_coverage"
    elif eval_mean_tok > b_eval + 1e-6:
        status = "eval_over_budget"

    eval_risk = ltt_res["conditional_risk"]
    eval_risk_ok = bool(eval_risk is not None and float(eval_risk) <= float(alpha) + 1e-12)
    return {
        "policy": policy_name,
        "basis": basis,
        "n_hypotheses": int(n_hypotheses),
        "feasible": feasible,
        "status": status,
        "eval_risk_ok": eval_risk_ok,
        "chosen_idx": int(ltt_res["chosen_idx"]),
        "full_service_c100": float(ltt_res["correct_per_100"]) if feasible else 0.0,
        "full_service_tok": float(eval_mean_tok) if ltt_res["certified"] else 0.0,
        "cond_c100": float(ltt_res["correct_per_100"]),
        "cond_risk_pct": (100.0 * float(eval_risk)) if eval_risk is not None else None,
        "cond_w100": 100.0 * float(ltt_res["n_err"]) / float(max(1, len(eval_pos))),
        "cond_cov_pct": 100.0 * float(ltt_res["coverage"]),
        "mean_tok": float(eval_mean_tok),
        "selected_hyperparams": fit_out["selected_hyperparams"],
        "train_time_ms": fit_out["train_time_ms"],
        "infer_time_ms": fit_out["infer_time_ms"],
        "infer_ms_per_problem": fit_out["infer_ms_per_problem"],
        "n_candidate_configs": fit_out["n_candidate_configs"],
        "n_train": int(n_train),
        "n_tune": int(n_tune),
        "n_cal": len(cal_pos),
        "n_eval": len(eval_pos),
        "n_eval_k4_rejected_at_chosen": (
            int(np.sum(full_rej_mask[int(ltt_res["chosen_idx"]), eval_pos])) if feasible else 0
        ),
    }


def run_strict_4way_k4_learn_split_multi_m(
    x_feat: np.ndarray,
    gids: Sequence[str],
    base_arm: Mapping[str, Any],
    st4_tok_vec: np.ndarray,
    full_k8_tok_vec: np.ndarray,
    train_pos: np.ndarray,
    tune_pos: np.ndarray,
    cal_pos: np.ndarray,
    eval_pos: np.ndarray,
    *,
    alpha: float = 0.15,
    budget_frac: float = 0.65,
    m_list: tuple[int, ...] = (80, 320),
    l2_grid: tuple[float, ...] = (0.5, 2.5, 12.5),
    lam_grid: tuple[float, ...] = (0.5, 1.0, 2.0),
    mu_grid: tuple[float, ...] = (0.0, 0.10, 0.25),
    basis: str = "linear",
    policy_name: str = "WP19_Learn",
    st4_cost_vec: np.ndarray | None = None,
) -> dict[int, dict[str, Any]]:
    """Train/tune once on ``(train_pos, tune_pos)`` and evaluate across all ``M`` in ``m_list``."""
    _assert_gid_splits_disjoint(
        gids,
        [("train", train_pos), ("tune", tune_pos), ("cal", cal_pos), ("eval", eval_pos)],
    )
    ce_pos = np.concatenate([cal_pos, eval_pos])
    fit_out = _fit_and_predict_frozen_k4_mask(
        x_feat,
        base_arm,
        st4_tok_vec,
        full_k8_tok_vec,
        train_pos,
        tune_pos,
        ce_pos,
        alpha=alpha,
        budget_frac=budget_frac,
        n_hypotheses=m_list[0],
        l2_grid=l2_grid,
        lam_grid=lam_grid,
        mu_grid=mu_grid,
        basis=basis,
    )
    ce_rej = fit_out["target_rej"]
    full_rej_mask = np.zeros_like(np.asarray(base_arm["acc"], dtype=bool), dtype=bool)
    full_rej_mask[:, cal_pos] = ce_rej[:, : len(cal_pos)]
    full_rej_mask[:, eval_pos] = ce_rej[:, len(cal_pos) :]
    arm = evaluate_s_plus_c_from_k4_reject_mask(
        base_arm, st4_tok_vec, full_rej_mask, st4_cost_vec=st4_cost_vec, policy_name=policy_name
    )
    return {
        int(m_hyp): _eval_ltt_for_frozen_arm(
            arm,
            full_rej_mask,
            full_k8_tok_vec,
            cal_pos,
            eval_pos,
            alpha=alpha,
            budget_frac=budget_frac,
            n_hypotheses=int(m_hyp),
            fit_out=fit_out,
            n_train=len(train_pos),
            n_tune=len(tune_pos),
            policy_name=policy_name,
            basis=basis,
        )
        for m_hyp in m_list
    }


def run_strict_4way_k4_learn_split(
    x_feat: np.ndarray,
    gids: Sequence[str],
    base_arm: Mapping[str, Any],
    st4_tok_vec: np.ndarray,
    full_k8_tok_vec: np.ndarray,
    train_pos: np.ndarray,
    tune_pos: np.ndarray,
    cal_pos: np.ndarray,
    eval_pos: np.ndarray,
    *,
    alpha: float = 0.15,
    budget_frac: float = 0.65,
    n_hypotheses: int = 80,
    l2_grid: tuple[float, ...] = (0.5, 2.5, 12.5),
    lam_grid: tuple[float, ...] = (0.5, 1.0, 2.0),
    mu_grid: tuple[float, ...] = (0.0, 0.10, 0.25),
    basis: str = "linear",
    policy_name: str = "WP19_Learn",
    st4_cost_vec: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit on ``train_pos``, select hyperparameters on ``tune_pos``, freeze, and certify on ``cal_pos -> eval_pos``."""
    _assert_gid_splits_disjoint(
        gids,
        [("train", train_pos), ("tune", tune_pos), ("cal", cal_pos), ("eval", eval_pos)],
    )
    ce_pos = np.concatenate([cal_pos, eval_pos])
    fit_out = _fit_and_predict_frozen_k4_mask(
        x_feat,
        base_arm,
        st4_tok_vec,
        full_k8_tok_vec,
        train_pos,
        tune_pos,
        ce_pos,
        alpha=alpha,
        budget_frac=budget_frac,
        n_hypotheses=n_hypotheses,
        l2_grid=l2_grid,
        lam_grid=lam_grid,
        mu_grid=mu_grid,
        basis=basis,
    )
    ce_rej = fit_out["target_rej"]
    full_rej_mask = np.zeros_like(np.asarray(base_arm["acc"], dtype=bool), dtype=bool)
    full_rej_mask[:, cal_pos] = ce_rej[:, : len(cal_pos)]
    full_rej_mask[:, eval_pos] = ce_rej[:, len(cal_pos) :]
    arm = evaluate_s_plus_c_from_k4_reject_mask(
        base_arm, st4_tok_vec, full_rej_mask, st4_cost_vec=st4_cost_vec, policy_name=policy_name
    )
    row = _eval_ltt_for_frozen_arm(
        arm,
        full_rej_mask,
        full_k8_tok_vec,
        cal_pos,
        eval_pos,
        alpha=alpha,
        budget_frac=budget_frac,
        n_hypotheses=n_hypotheses,
        fit_out=fit_out,
        n_train=len(train_pos),
        n_tune=len(tune_pos),
        policy_name=policy_name,
        basis=basis,
    )
    row["arm_tensors_on_cal_eval"] = arm
    return row


def build_strict_oof_k4_learn_arm(
    x_feat: np.ndarray,
    gids: Sequence[str],
    base_arm: Mapping[str, Any],
    st4_tok_vec: np.ndarray,
    full_k8_tok_vec: np.ndarray,
    *,
    alpha: float = 0.15,
    budget_frac: float = 0.65,
    n_hypotheses: int = 80,
    n_outer_folds: int = 5,
    l2_grid: tuple[float, ...] = (0.5, 2.5, 12.5),
    lam_grid: tuple[float, ...] = (0.5, 1.0, 2.0),
    mu_grid: tuple[float, ...] = (0.0, 0.10, 0.25),
    basis: str = "linear",
    seed: int = 2026500,
    policy_name: str = "WP19_StrictOOF_Learn",
    st4_cost_vec: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build 5-fold GID-disjoint outer OOF frozen tensors using strict Train/Tune isolation (zero Cal leakage)."""
    acc_all = np.asarray(base_arm["acc"], dtype=bool)
    n_tau, n_prob = acc_all.shape
    all_idx = np.arange(n_prob, dtype=np.int64)
    outer_folds = make_gid_cv_folds(gids, all_idx, n_folds=n_outer_folds, seed=seed)
    oof_rej_mask = np.zeros((n_tau, n_prob), dtype=bool)
    fold_hps: list[dict[str, Any]] = []
    train_ms_list: list[float] = []
    infer_ms_list: list[float] = []

    for f_i, val_pos in enumerate(outer_folds):
        val_set = set(val_pos.tolist())
        non_val = np.asarray([p for p in all_idx.tolist() if p not in val_set], dtype=np.int64)
        tune_pos, train_pos = partition_positions_by_gid(
            gids,
            non_val,
            first_frac=0.33,
            seed=seed + f_i,
            salt="wp19_outer_oof_tune",
        )
        _assert_gid_splits_disjoint(gids, [("train", train_pos), ("tune", tune_pos), ("val", val_pos)])
        fit_out = _fit_and_predict_frozen_k4_mask(
            x_feat,
            base_arm,
            st4_tok_vec,
            full_k8_tok_vec,
            train_pos,
            tune_pos,
            val_pos,
            alpha=alpha,
            budget_frac=budget_frac,
            n_hypotheses=n_hypotheses,
            l2_grid=l2_grid,
            lam_grid=lam_grid,
            mu_grid=mu_grid,
            basis=basis,
        )
        oof_rej_mask[:, val_pos] = fit_out["target_rej"]
        fold_hps.append(dict(fit_out["selected_hyperparams"]))
        train_ms_list.append(float(fit_out["train_time_ms"]))
        infer_ms_list.append(float(fit_out["infer_ms_per_problem"]))

    arm = evaluate_s_plus_c_from_k4_reject_mask(
        base_arm, st4_tok_vec, oof_rej_mask, st4_cost_vec=st4_cost_vec, policy_name=policy_name
    )
    arm["k4_reject_mask"] = oof_rej_mask
    arm["oof_meta"] = {
        "n_outer_folds": len(outer_folds),
        "fold_sizes": [len(f) for f in outer_folds],
        "fold_hyperparams": fold_hps,
        "mean_train_ms": round(float(np.mean(train_ms_list)), 2),
        "mean_infer_ms_per_problem": round(float(np.mean(infer_ms_list)), 5),
        "seed": int(seed),
        "basis": basis,
    }
    return arm
